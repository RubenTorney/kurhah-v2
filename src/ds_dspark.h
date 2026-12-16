// Kurhah: the DSpark drafter of DeepSeek-V4.1-Flash (GGUF arch "dflash", 3 blocks, hyper_connection.single_pass = true),
// proposing up to block_size (5) tokens per verify window, with a per-position acceptance confidence.
//
// Reference: llama.cpp PR #30817 tree (scratchpad ds41-llamacpp, MIT, Copyright (c) 2023-2026 The ggml authors)
// src/models/dflash.cpp graph_dsv41 (l.1291-1534) and build_dspark_markov_head (l.379-490), common/speculative.cpp
// draft-dflash (l.982-1400); DeepInfer (deepseek-ai, Apache-2.0) deepinfer/model_executor/models/mtp/dflash.py. Read, not
// copied: the code below is Kurhah's own except the MXFP4 dequantisation table (ggml-common.h kvalues_fp4 and
// ggml-impl.h ggml_e8m0_to_fp32_half, MIT, see ds_dspark.cu).
//
// Settled facts (2026-10-20, from those sources and the GGUF):
//   - no hc_head: the checkpoint is "single pass" (DeepInfer hc_shifted): the 4 streams collapse with the last FFN pre-mix,
//     exactly as the main deepseek41 graph; every block also lags its attention pre-mix one sublayer (ds_hc.h).
//   - target features of a main position = concat over target layers 37, 38, 39 of mean_h(R_h) of that layer's INPUT
//     (deepseek41.cpp:850 build_hc_mean) -> fc (Q8_0 15360 -> 5120) -> rms_norm * enc.output_norm = main_x; per drafter layer
//     K = rope(rms_norm(wkv . main_x) * kv_norm) at the main position, written to the layer's window ring.
//   - draft block at anchor position p: tokens [golden, mask x 4] at p .. p+4 (mask = tokenizer.ggml.mask_token_id), embedded
//     with the TARGET's token_embd on the 4 streams; non-causal attention: every block query sees ring positions p-128 .. p-1
//     plus all 5 block keys (llama.cpp: n_swa + 1 window of the first query, repeated mask row), sinks, K = V, de-rope,
//     grouped output LoRA; MoE 128 experts top-3 MXFP4 (sqrt-softplus, bias selects, norm, x1.5, SwiGLU clamp 10) + shared.
//   - sample_from_anchor: block slot i predicts position p + i + 1. logits_i = target head(output_norm(h_i)) +
//     markov_w2 . markov_w1[prev_i] with prev_0 = golden, prev_{i+1} = argmax(logits_i) (greedy chain);
//     confidence c_i = sigmoid(conf_proj . [h_i ; markov_w1[prev_i]]) with h_i the un-normed collapsed state (temperature 1).
//
// Exactness: the drafter never touches the main state; it only proposes tokens that the main window verifies. Its own
// arithmetic is NOT the reference's (plain fp32 kernels): drafts may differ from llama.cpp's, never the verified output.
//
// Memory: dense tensors (~0.75 GB) in one device block; the routed experts (128 x 3 layers x 18.8 MB = 7.2 GB MXFP4) in
// page-locked host memory, allocated at construction (so build the drafter BEFORE DsModel::load_experts: the RAM budget then
// sees it), with `vram_slots` per layer cached in VRAM (LRU), misses copied over PCIe before their product.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "model.h"   // DTensor

namespace kurhah {

class DsModel;

struct DsDrafterOptions {
    int vram_slots = 16;       // routed experts cached in VRAM per drafter layer (LRU); the rest are copied per use
    int max_obs_rows = 8;      // rows per observe() call
    int resident_only = 0;     // 1: the drafter's products use only its VRAM-resident experts (a missed expert's weight is 0) and the
                               // draft never waits for the host; the missed experts are copied in after the draft, at most `land` per
                               // draft (drafts only: the verified output never depends on it)
    int land = 2;
    int block_rows = 0;        // rows of the draft block (golden + masks): 0 = the checkpoint's block_size (5); fewer rows = fewer
                               // drafter experts and less work, at the price of the masks the block was trained with (drafts only)
};

struct DsDraft {
    int n = 0;                 // drafts proposed (block_size)
    int32_t tok[8] = {};
    float conf[8] = {};
    double ms = 0;             // host wall time of draft()
    int expert_misses = 0;     // drafter experts copied this draft
};

class DsDrafter {
public:
    DsDrafter(const std::string& gguf_path, const DsModel& target, const DsDrafterOptions& o = DsDrafterOptions{});
    ~DsDrafter();
    DsDrafter(const DsDrafter&) = delete;
    DsDrafter& operator=(const DsDrafter&) = delete;

    // device bytes a drafter with these options will take, from the GGUF header (reserve it before the target's VRAM plan)
    static uint64_t device_estimate(const std::string& gguf_path, const DsDrafterOptions& o);
    const std::vector<int>& target_layers() const { return target_layers_; }
    int block() const { return block_; }
    int64_t feature_width() const { return (int64_t) target_layers_.size() * N_; }   // floats per row of observe()
    uint64_t device_bytes() const { return dev_bytes_; }
    uint64_t host_bytes() const { return host_bytes_; }

    void reset();
    // features: device [n][feature_width()] of the main rows at positions pos0 .. pos0+n-1 (committed rows only), on stream s.
    void observe(const float* features, int n, int64_t pos0, cudaStream_t s);
    // the drafts that follow `golden` placed at position `pos` (the ring must hold pos-128 .. pos-1 where they exist)
    DsDraft draft(int32_t golden, int64_t pos);

    int64_t misses_total = 0, lookups_total = 0;
    // cumulative GPU time per phase of draft() since the last call (cudaEvent intervals; host waits included), as a JSON object
    std::string prof_json();

private:
    struct Layer {
        DTensor attn_norm, sinks, q_a, q_a_norm, q_b, kv, kv_norm, out_a, out_b;
        DTensor hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
        DTensor ffn_norm, router, probs_bias, sh_gate, sh_up, sh_down;
        float clamp = 10.f, clamp_sh = 10.f;
        uint8_t* host_experts = nullptr;   // [128][gate | up | down] page-locked
    };
    void layer(int l, int T, cudaStream_t s);
    void experts(int l, int T, cudaStream_t s);
    void mmv(const DTensor& w, const float* x, float* y, int n_in, int n_out, int cols, cudaStream_t s);

    const DsModel& m_;
    DsDrafterOptions o_;
    std::vector<int> target_layers_;
    int block_ = 5, NL_ = 3, mask_id_ = 0;
    int64_t N_ = 0, V_ = 0, H_ = 64, D_ = 512, Q_ = 1280, G_ = 8, OL_ = 1024, NE_ = 128, K_ = 3, FF_ = 2304, R_RANK_ = 256, window_ = 128;
    int n_rot_ = 64;
    float rope_base_ = 10000.f, eps_ = 1e-20f, hc_eps_ = 1e-6f, weights_scale_ = 1.5f;
    int hc_iters_ = 20;
    bool weights_norm_ = true;
    uint64_t gate_bytes_ = 0, down_bytes_ = 0, blob_ = 0;   // per expert
    int exp_gu_type_ = 39, exp_d_type_ = 39;                // ggml types of gate/up and down; 39 = MXFP4 (own kernels), else the main model's (glm_expert_grouped)
    uint8_t* gx_q8_ = nullptr;                              // q8_1 of the experts' input rows (glm path)
    uint8_t* gx_scratch_ = nullptr;                         // glm_expert_grouped scratch
    unsigned long long* gx_ptr_ = nullptr;                  // one group per (row, expert) entry: blob address
    int32_t* gx_int_ = nullptr;                             // [n_groups | start | dst | tok]
    void experts_glm(int T, int l, float clamp, cudaStream_t cs);
    std::vector<Layer> L_;
    DTensor fc_, enc_norm_, out_norm_, markov_w1_, markov_w2_, conf_;
    void* dev_ = nullptr;
    uint64_t dev_bytes_ = 0, host_bytes_ = 0;
    // VRAM expert slots, LRU per layer
    uint8_t* slots_ = nullptr;
    std::vector<std::vector<int>> slot_of_;        // [layer][expert] -> slot or -1
    std::vector<std::vector<int>> slot_owner_;     // [layer][slot] -> expert or -1
    std::vector<std::vector<int64_t>> slot_used_;  // [layer][slot] -> last use tick
    int64_t tick_ = 0;
    // resident_only: the device table [layer][expert] -> slot pointer (null: not resident), its pinned host mirror, the draft's ids
    const uint8_t** slot_ptr_dev_ = nullptr;
    const uint8_t** h_slot_ptr_ = nullptr;
    int32_t* ids_log_ = nullptr;                   // device [layer][MT*K]
    int32_t* h_ids_log_ = nullptr;                 // pinned
    void land_after_draft(int T);
    cudaEvent_t ev_obs_ = nullptr, ev_obs2_ = nullptr;
    // state
    float* ring_ = nullptr;                        // [layers][window][D]
    int64_t valid_lo_ = 0;                         // ring positions below this were never observed (prompt prefill)
    int64_t observed_hi_ = 0;                      // one past the last observed position
    // buffers (device)
    float *R_, *x_, *xn_, *bo_, *pre_a_, *post_a_, *comb_a_, *pre_f_, *post_f_, *comb_f_, *qa_, *qr_, *q_, *kb_, *att_, *att_split_,
        *oa_p_, *oa_, *logits_r_, *w_, *gate_, *up_, *down_, *shg_, *shu_, *shd_, *h_, *hn_, *logits_, *bias_, *w1row_, *conf_out_,
        *main_x_, *kvtmp_;
    int32_t *tok_, *ids_, *argmax_;
    uint8_t *q8_, *hc_scratch_, *q6_scratch_;
    const uint8_t** eptr_ = nullptr;               // device [T*K][3] expert matrix pointers (gate, up, down)
    const uint8_t** h_eptr_ = nullptr;             // pinned host copy
    int32_t* h_ids_ = nullptr;
    float* h_conf_ = nullptr;
    int32_t* h_tok_ = nullptr;
    int32_t* h_argmax_ = nullptr;
    int32_t* pos_dev_ = nullptr;
    uint8_t* buf_ = nullptr;                       // the buffers' block
    int64_t cur_pos_ = 0, cur_lo_ = 0, cur_hi_ = 0;   // the draft in progress: anchor position, ring range [lo, hi)
    cudaStream_t cs_ = nullptr;
    static constexpr int kPh = 6;                 // embed, attention, router + shared, experts (ids, copies, products), head, markov
    cudaEvent_t ev_[2 + 3 * 8] = {};
    double ph_ms_[kPh] = {};
    int64_t ph_n_ = 0;
};

// tools/ds_dspark_check.cpp: both MXFP4 product kernels on random blocks against a host fp64 dequantisation (max relative error)
double ds_mxfp4_selftest(int n_in, int n_out, int entries, uint32_t seed);

// mean over the 4 hc streams of R [T][4][n_embd] into out[t * out_stride + j] (DSpark target features)
void ds_hc_mean_strided(const float* R, float* out, int n_embd, int n_rows, int64_t out_stride, cudaStream_t s);

}  // namespace kurhah
