// DeepSeek V4.1 Flash routed experts for the PROMPT path (batches of more than 8 rows per expert): Kurhah's own code over
// llama.cpp's MMQ (ggml-cuda mmq.cuh, int8 tensor cores, vendored unmodified) for the UD-IQ1_M expert types
// IQ1_S 19, IQ2_XXS 16, IQ2_XS 17, IQ2_S 22, IQ3_XXS 18, Q2_K 10 (gate/up and down, any pair; n_embd 5120, n_ff 2304).
// IQ1_M 29 has no MMQ (llama.cpp mmq.cuh): it runs in Mode Exact only (pf_mmq_supported is false for it).
//
// What it computes, per routed (token, k) entry, exactly llama.cpp's DeepSeek4 MoE graph for a batch > 8 tokens
// (MUL_MAT_ID -> MMQ):  q = q8_1_mmq(x[token]);  g, u = W_gate . q, W_up . q;  h = swiglu_clamp(g, u, 10);
// out[dst] = W_down . q8_1_mmq(h)   (the router weights, the shared expert and the combine are applied by the caller).
//
// Arithmetic contract
//   Mode Mmq    the integer MMA products and the per-k-block float accumulation of llama.cpp's mul_mat_q kernel (same
//               template, same tile code), the activations rounded to q8_1_mmq as llama.cpp's quantize_mmq_q8_1, the clamped
//               SwiGLU as llama.cpp CUDA's (silu = __fdividef(g, 1 + __expf(-g)), then * clamped up, rounded on its own).
//               Summation order FIXED: one block per output tile, the whole K loop in order (ds_pf_mmq.cuh explains how and
//               why llama.cpp's stream-k split is not used). Consequence, tested (tools/ds_prefill_experts_check.cu): a row's
//               bits do not depend on the batch size, the other rows, the tile width, the grouping of experts into runs,
//               the order of the runs, the SM count or the run-to-run schedule. Bit-identical to llama.cpp's own MMQ launch
//               whenever that launch has no stream-k fixup (checked against the real ggml-cuda library, README of
//               reports/measurements/2026-10-19-ds-prefill-experts).
//   Mode Exact  every expert through the decode kernels (glm_expert_grouped, MmvqOrder::Moe, the order the T = 1..8 window
//               and the verify rows use): the prompt rows are then bit for bit what the window computes for the same
//               token (slow: the weights are re-read per entry). For window == prompt bit identity.
//
// Weights are read IN PLACE: a run is `n_slots` expert blobs [gate rows | up rows | down rows] (the layout of
// GlmExpertLayout) at base + s * stride, wherever the caller keeps them: consecutive slots of the VRAM pool of a layer, or of
// a staging ring (the GLM prefill ring of glm_prefill.cpp: slots of a ring are consecutive allocations; give each run the
// slots that arrived together). pf_split_runs() turns any list of blob addresses into the fewest runs the kernel can take
// (equal strides that are a multiple of both block sizes); a lone blob is a run of one slot (5 small launches). Nothing is
// copied: unlike the GLM gather, no group buffer is needed.
//
// Memory: the caller provides ONE workspace (pf_workspace_bytes, sized by the most rows one run may carry; count it in the
// buffers borrowed from the pool tail, not as expert residency). Everything runs on the given stream; no allocation, no
// synchronization.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "glm_experts.h"

namespace kurhah::ds {

using glm::GlmExpertLayout;

enum class PfMode { Mmq = 0, Exact = 1 };

// Types and shapes the MMQ mode takes: gate/up and down in {19, 16, 17, 22, 18, 10}; n_embd and n_ff multiples of 256 and
// the weight row counts 2 * n_ff and n_embd multiples of 128 (the MMQ tile; llama.cpp's "fallback" tile is not instantiated).
bool pf_mmq_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;

struct PfConfig {
    GlmExpertLayout L;        // glm::glm_expert_layout(gu_type, d_type, n_embd, n_ff)
    float clamp = 10.0f;      // swiglu_clamp_exp of V4.1 (limit on gate and up)
    PfMode mode = PfMode::Mmq;
    int64_t cap_rows = 0;     // the most (token, k) entries one run() may carry
    int cap_slots = 64;       // the most expert slots one run() may carry (Exact mode's group table)
    int tile_j = 0;           // 0: automatic (llama.cpp's rule over {8,16,32,64,128}); else force the MMQ tile width J
};

// Bytes of the workspace PfExperts needs (256-byte aligned parts); Mmq: activations in q8_1_mmq, gate|up fp32, h fp32, h in
// q8_1_mmq, identity map; Exact: glm_expert_scratch_bytes + group table.
size_t pf_workspace_bytes(const PfConfig& c);
// Bytes of the q8_1 copy of `tokens` activation rows of n_embd (Exact mode's x_q8_1; 36 bytes per 32 values).
size_t pf_q8_1_bytes(int64_t tokens, int64_t n_embd);
// Quantize x [tokens][n_embd] fp32 into `xq` exactly as llama.cpp's quantize_q8_1 does (Exact mode's x_q8_1).
void pf_quantize_q8_1(const float* x, int64_t tokens, int64_t n_embd, void* xq, cudaStream_t s);

struct PfRun {
    const uint8_t* base = nullptr;      // blob of slot 0 (device); slot s at base + s * stride
    size_t stride = 0;
    int n_slots = 0;
    int64_t rows = 0;                   // entries of the run (<= cap_rows), grouped by slot
    int64_t max_rows = 0;               // the most entries one slot has (the launch grid; an upper bound is fine)
    const int32_t* bounds = nullptr;    // device, n_slots + 1: slot s owns rows [bounds[s], bounds[s+1]); bounds[0] = 0
    const int32_t* row_tok = nullptr;   // device, rows: the row of `x` read by entry r
    const int32_t* row_dst = nullptr;   // device, rows: the row of `out` (n_embd floats) entry r writes
    const float* x = nullptr;           // [tokens][n_embd] fp32 (the post-norm activations)
    int stage_limit = 0;                // 0: everything; 1: through the gate/up product; 2: + SwiGLU; 3: + h's quantization (profiling only)
    const void* x_q8_1 = nullptr;       // Exact mode only: pf_quantize_q8_1(x)
    float* out = nullptr;               // not weighted
};

// slot s of `blobs` -> runs: consecutive slots whose addresses differ by one stride that both block sizes divide
struct PfSlotRun {
    int first = 0, n = 0;
    size_t stride = 0;
};
// The smallest slot stride >= L.bytes that makes consecutive slots one run (a multiple of both block sizes and of 16): what a
// pool or ring that wants multi-slot launches should use between the slots of a layer.
size_t pf_slot_stride(const GlmExpertLayout& L);
std::vector<PfSlotRun> pf_split_runs(const std::vector<const uint8_t*>& blobs, const GlmExpertLayout& L, int max_slots = 64);

class PfExperts {
public:
    PfExperts(const PfConfig& c, void* workspace, size_t workspace_bytes);
    ~PfExperts();
    PfExperts(const PfExperts&) = delete;
    PfExperts& operator=(const PfExperts&) = delete;

    void run(const PfRun& r, cudaStream_t s);

    // Diagnostics: stage buffers of the last run (Mmq: gu [rows][2 n_ff] = gate | up, h [rows][n_ff]). Exact: gate / up /
    // none (glm_expert_scratch layout: gate fp32, up fp32, h in q8_1).
    const float* gate_up() const { return gu_; }
    const float* hidden() const { return h_; }
    const void* hidden_q8() const { return hq_; }   // h in q8_1_mmq (the down product's activations)
    const void* x_q8() const { return xq_; }        // the gathered activations in q8_1_mmq
    int last_tile_j() const { return last_j_; }
    const PfConfig& config() const { return c_; }

private:
    PfConfig c_;
    uint8_t* ws_ = nullptr;
    void *xq_ = nullptr, *hq_ = nullptr;
    float *gu_ = nullptr, *h_ = nullptr;
    int32_t* iota_ = nullptr;
    void* scratch_ = nullptr;
    unsigned long long* grp_ptr_ = nullptr;
    int32_t* n_groups_ = nullptr;
    int last_j_ = 0;
};

}  // namespace kurhah::ds
