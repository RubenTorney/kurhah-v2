// Kurhah: one conversation's state and its decode window for DeepSeek-V4.1-Flash (deepseek41), recorded once per window
// size T (1..8) as a CUDA graph and replayed per window. The DeepSeek twin of Window (window.h) and GlmWindow (the GLM
// branch): the same public surface where the server and the checks use it, the same CPU service protocol (doorbell, flag,
// CpuPool), the same ExpertCache (expert_cache.h), a different layer sequence (docs/DEEPSEEK-V41-PLAN.fr.md section 6,
// the deepseek41.cpp graph): embedding broadcast over the 4 mHC streams, then per layer
//     [Engram (layers 1 and 14)]  mHC mixes -> hc_pre (layer 0: stream 0, else the previous layer's FFN pre-mix)
//     -> norm -> CSA attention (q-LoRA, shared-latent MQA, compressor, indexer, window ring) -> grouped output LoRA
//     -> hc_post -> mHC mixes -> hc_pre (this layer's attention pre-mix) -> norm -> router (sqrt-softplus, top-6) +
//     shared expert + 6 routed experts -> combine -> hc_post,
// then the head (non-fused hc_pre with the last FFN pre-mix, result norm, Q6_K output, greedy argmax).
// All arithmetic is in the piece kernels (ds_*.h, native_mmvq, glm_experts for the six expert types); this class owns the
// buffers, the state, the launch order, the graphs and the host's expert service.
//
// State of a conversation (all position-addressed: no rollback for rejected verify rows, ds_attn.h): per layer a 256-slot
// raw ring of F16 latents, per KV-owner layer (2, 8, 14 ratio 2; 20 ratio 1) the compressed rows with their index keys and
// the compressor state, and the token history the Engram hash needs. Every kernel reads the position of row 0 from device
// memory, so ONE captured graph per T serves every position (no node patching).
//
// Two indexings, never mixed as in GlmWindow: the MODEL layer l and the ARENA layer la; here every layer is MoE so la == l.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "conv_state.h"
#include "cpu_pool.h"
#include "disk_tier.h"
#include "ds_attn.h"
#include "ds_engram.h"
#include "ds_hc.h"
#include "ds_model.h"
#include "expert_cache.h"
#include "glm_experts.h"
#include "kernels.h"
#include "ds_sampler.h"
#include "tarkh_router_steer.h"
#include "tarkh_tvq.h"

namespace kurhah {

class DsPrefill;

struct DsWindowOptions {
    int64_t max_cells = 65536;     // context the KV / compressed caches are sized for (backed up front)
    int stage_rows = 8;            // rows of a window the miss staging is sized for (rows x k x max_blob bytes)
    bool trace_ids = true;         // copy every layer's routed expert ids to host memory (adapt() and the server need them)
    // The routing trace (routing_trace.h): per layer and row, the class, the router weight and the output norm of every
    // routed entry, in mapped host memory (traced_classes / traced_weights / traced_norms). Off: no extra kernel, no extra
    // memory, the same graphs as without the field. On: one small kernel per layer, the CPU lane's norms on the host.
    bool trace_routing = false;
    int trace_topn = 0;            // with trace_routing: the router's top-N record (ids, selection scores, probabilities), 0 = none
    std::string profile;           // Kurhah expert profile "CHRP" (docs/PROFIL-EXPERTS.fr.md, tools/ds_profile_seed.py): the VRAM cache holds its top-ranked experts
    std::string cache_quota;       // optional: n_layers integers, the slots each layer may take
    // left free after the cache fill: -1 derived from what the window allocates later (vram_budget.h: the graphs of the other
    // window sizes, the prompt path's kernels and its cuBLAS handle, a floor); >= 0 this many MiB (--reserve-mib)
    int64_t vram_reserve_mib = -1;
    bool prompt_path = true;       // the prompt path (ds_prefill.h) runs on this window: its kernels are in the reserve
    bool fast_prompt = false;      // ... its fast mode: the cuBLAS handle it creates on first use too
    int64_t cache_max_slots = -1;  // cap on cached experts (-1: as many as fit)
    int adapt_swaps = 32;          // per window: hot missed experts copied in
    int spare_per_layer = 2;       // D-DS6: 2 spares + 2 landing slots per layer
    int land_per_layer = 2;        // free slots per layer a missed expert's fetch lands in (adopted without a copy)
    // Prediction / prefetch (wave 3): the router of layer l+1 run on layer l's FFN input (a guess, never used for the
    // arithmetic), its best `prefetch` experts not in the VRAM copied ahead into the landing slots of l+1 on their own
    // stream while layer l's experts and layer l+1's attention run; plan_split then finds them resident (or waits for the
    // copy in flight: KURHAH_PF_LAND). With a prefetch the misses land in `land_misses` slots of their own (as Window).
    // Placement only: every window row stays bit for bit the one-token path.
    int prefetch = 0;              // 0: off; S > 0: predicted experts per layer (land_per_layer becomes S)
    bool predict = false;          // forced on by prefetch > 0
    bool predict_stats = false;    // the prediction's recall counters (pred_hit / pred_all) via adapt()
    int land_misses = 2;           // with a prefetch: landing slots per layer for the misses
    bool pf_abort = true;          // a guess the layer does not route stops copying at its plan and is not adopted (KURHAH_PF_ABORT=0, KURHAH_PF_ADOPT_USED=0: off)
    bool publish_on_device = false;   // as WindowOptions: the swaps are published between windows (true: not reproducible)
    int cpu_share256 = 0;          // share of missed experts computed on the CPU, out of 256 (256: all of them)
    int cpu_workers = 5;
    int cpu_count_rule = 0;        // > 0: balanced split (n <= 2 missed: all CPU; else n * rule / 100 to the CPU); 0: off (exactness runs)
    std::string cpu_table;         // "n:k,n:k"
    int adapt_policy = 1;
    float adapt_decay = 0.97f;
    int tail_skip = 0;             // refused when non-zero (the rank skip of the Qwen engine; DeepSeek has the miss skip below)
    // Miss skip (opt-in, NOT exact, decided in the plan): a missed expert e (not VRAM-resident, not in flight) of layer l at a
    // row whose router weight w_e x norm(l, e) is below tau_l = miss_skip_tau x factor_l is neither fetched nor computed:
    // its part is zero in that row. An expert all of whose entries are below is not fetched at all (its bytes stay off the
    // link); a VRAM hit is never skipped. norm(l, e) comes from miss_skip_table (tools/expert_map/make_skip_table.py); no
    // table: norm 1 (weight only). miss_skip_renorm: the row's remaining weights are scaled to the row's total.
    // The first miss_skip_exact_first generated tokens of a request stay exact: set_miss_skip_from(prompt + N).
    float miss_skip_tau = 0;       // 0: off (the reference graphs, bit for bit)
    std::string miss_skip_table;
    int miss_skip_exact_first = 1;
    bool miss_skip_renorm = false;
    // Miss skip v2 (opt-in, NOT exact; replaces the threshold when > 0): per row, the missed experts of layers >= miss_skip_min_layer
    // are skipped in ascending order of their score share (w x norm over the row's six) while the skipped shares sum to <= cap.
    float miss_skip_cap = 0;
    int miss_skip_min_layer = 6;
    // Land-later (opt-in, with the miss skip; placement only, the skip rule is unchanged): the experts a window skipped (every
    // entry of theirs skipped, so not fetched) are swap candidates of adapt() AFTER the real misses, at most miss_skip_land per
    // adapt() call (one per window). 0: off, they compete with the misses by heat (ExpertCache::adapt, as before).
    int miss_skip_land = 0;
    // Never-skip list (opt-in): "layer expert" pairs, one per line ('#' comments), that are never skip candidates (the experts
    // with heavy-tailed output norms, tools/expert_map/make_skip_keep.py). "": none.
    std::string miss_skip_keep;
    // Resident substitution (opt-in, NOT exact): the per-layer margins (one float per layer, text file; "" = off), the layers
    // that never substitute ("0-5,15,36-39"), the weight factor of the substitute (1: transfer, 0.5: half, 0: zero-weight control)
    // and renorm (the six weights recomputed as the router does). Ds: ds_win_ops.cu subst_kernel.
    std::string subst_table;
    std::string subst_forbid;
    float subst_w = 1.0f;
    bool subst_renorm = false;
    bool eng_direct = true;        // Engram rows: O_DIRECT preads (false: madvise + memcpy from the page cache)
    int eng_threads = 8;
    // TARKH001 Tail-Locked Router Steering (opt-in, NOT exact; ~3x lower KL than miss-skip zeroing!)
    float router_steer_alpha = 0.0f;
    int router_steer_pin = 2;
    float router_steer_ent_lo = 0.65f;
    float router_steer_ent_hi = 0.85f;
    int router_steer_min_layer = 2;
};

class DsWindow {
public:
    DsWindow(const DsModel& m, const DsWindowOptions& o);
    ~DsWindow();
    DsWindow(const DsWindow&) = delete;
    DsWindow& operator=(const DsWindow&) = delete;

    static constexpr int kMaxWindow = 8;

    // ---- the Window surface (window.h) ----
    void reset();                                              // position 0
    // The conversation state (conv_state.h), between requests: the raw window rings, the compressed rows (K/V and indexer keys)
    // up to the position, the compressors' states; the committed tokens (Engram hash) come with ConvState::tokens.
    void save_state(StatePart& p);
    void load_state(const StatePart& p, int64_t pos, const std::vector<int32_t>& tokens);
    int32_t step(int32_t token);                               // one-token window + commit(1)
    void window(const int32_t* tokens, int T, int32_t* out);   // verify window of T <= 8 tokens at pos..; out[t] = greedy next token
    void commit(int n_keep);                                   // keep the first n_keep rows
    void sample(const ds::SamplerParams& sp, const int32_t* history, int n_history, int32_t* out,
                bool window_is_generated = true);
    const float* rows_R() const { return gpu1_ ? gpu1_->R_ : R_; }
    const float* head_logits() const { return gpu1_ ? gpu1_->head_logits_ : head_logits_; }
    cudaStream_t stream() const { return cs_; }
    cudaStream_t stream_gpu(int g) const { return (g == 1 && gpu1_) ? gpu1_->cs_ : cs_; }
    int32_t* pos_table_for(int g) const { return (g == 1 && gpu1_) ? gpu1_->pos_table_ : pos_table_; }
    bool is_split() const { return split_layer_ > 0; }
    int split_layer() const { return split_layer_; }
    int head_dev() const { return is_split() ? 1 : 0; }
    void adapt();
    bool save_profile(const std::string& path) const { return ec_.save_profile(path); }
    int64_t position() const { return pos_; }
    const int32_t* traced_ids() const { return h_trace_; }     // layer l, row t at [l * 8 * k + t * k]
    // The routing trace (trace_routing), the same layout as traced_ids(): class byte, normalized weight and output norm of
    // every entry of the last window (valid until the next window()). Null unless trace_routing.
    bool routing_trace() const { return o_.trace_routing; }
    // The router's top-N record (trace_topn > 0): layer l, row t, rank r at [(l * 8 + t) * N + r] (8 = kMaxWindow). Valid
    // until the next window(). Null unless trace_topn.
    int trace_topn() const { return o_.trace_topn; }
    const int32_t* traced_topn_ids() const { return h_tki_; }
    const float* traced_topn_sel() const { return h_tks_; }
    const float* traced_topn_prob() const { return h_tkp_; }
    const uint8_t* traced_classes() const { return h_tc_; }
    const float* traced_weights() const { return h_tw_; }
    const float* traced_norms() const { return h_tn_; }
    uint64_t device_bytes() const { return dev_bytes_ + (gpu1_ ? gpu1_->dev_bytes_ : 0); }
    ExpertCache& cache() { return ec_; }
    const ExpertCache& cache() const { return ec_; }
    ExpertCache& cache_gpu(int g) { return (g == 1 && gpu1_) ? *gpu1_->ec_ : ec_; }
    const ExpertCache& cache_gpu(int g) const { return (g == 1 && gpu1_) ? *gpu1_->ec_ : ec_; }
    ExpertCache& cache_for(int64_t la) { return cache_gpu(m_.layer_dev(la)); }
    const ExpertCache& cache_for(int64_t la) const { return cache_gpu(m_.layer_dev(la)); }
    int64_t cache_slots() const { return ec_.cache_slots() + (gpu1_ ? gpu1_->ec_->cache_slots() : 0); }
    uint64_t cache_bytes() const { return ec_.cache_bytes() + (gpu1_ ? gpu1_->ec_->cache_bytes() : 0); }
    uint64_t cache_bytes_gpu(int g) const { return cache_gpu(g).cache_bytes(); }
    bool resident(int64_t la, int32_t e) const { return cache_for(la).resident(la, e); }
    uint8_t* lend_cache(uint64_t bytes) { return ec_.lend_cache(bytes); }
    uint8_t* lend_cache_gpu(int g, uint64_t bytes) { return cache_gpu(g).lend_cache(bytes); }
    void refill_cache() { ec_.refill_cache(); if (gpu1_) gpu1_->ec_->refill_cache(); }
    void refill_cache_gpu(int g) { cache_gpu(g).refill_cache(); }
    void refill_cache_async(cudaEvent_t after) { ec_.refill_cache_async(after); }
    void refill_cache_async_gpu(int g, cudaEvent_t after) { cache_gpu(g).refill_cache_async(after); }
    void ensure_context(int64_t cells);                        // checks cells <= max_cells (the caches are backed up front)
    void set_peer_backing(std::function<int64_t(int64_t)>) {}  // no drafter
    int stage_rows() const { return o_.stage_rows; }
    int64_t backed_cells() const { return o_.max_cells; }
    void set_adapt(int swaps, float decay, int policy) { ec_.set_adapt(swaps, decay, policy); if (gpu1_) gpu1_->ec_->set_adapt(swaps, decay, policy); }
    void set_tail_skip(int rank);                              // 0 only
    int tail_skip() const { return 0; }
    // miss skip: the threshold is on for the windows that start at position `pos` or later (see DsWindowOptions)
    void set_miss_skip_from(int64_t pos) { miss_from_ = pos; }
    bool miss_skip() const { return miss_on_; }
    bool subst() const { return subst_on_; }
    // entries of the miss skip (plan_split's stats[2]: the routed entries of skipped experts, not fetched nor computed); with the
    // miss skip off it stays 0. device_misses() counts the missed entries that are fetched or computed (not skipped).
    uint64_t device_skipped() const { return dstats(2); }
    uint64_t device_misses() const { return dstats(0); }
    uint64_t device_lookups() const { return dstats(1); }
    void pf_stats_report();                                    // the disk tier's counters of the request
    // counters of the cache, kept for the call sites of the server
    int64_t &adopted_total = ec_.adopted_total, &swaps_total = ec_.swaps_total;
    int64_t &pred_cand = ec_.pred_cand, &pred_cand_used = ec_.pred_cand_used, &pred_layers = ec_.pred_layers,
            &pred_hit = ec_.pred_hit, &pred_all = ec_.pred_all, &pred_miss_hit = ec_.pred_miss_hit, &pred_miss_all = ec_.pred_miss_all;
    uint64_t& swap_bytes_last = ec_.swap_bytes_last;
    double cpu_ms_last = 0;
    int cpu_experts_last = 0;
    uint64_t cpu_bytes_last = 0;
    double ple_ms_total = 0;           // the Engram gather time of the request is printed in this slot's place (see eng_ms_total)
    double eng_ms_total = 0;           // host time of the Engram rows (windows): the reads and the dequantization, on their thread
    double eng_join_ms_total = 0;      // of which the window waited for at its end: the part the GPU did not hide
    int64_t n_windows = 0;
    const DiskTier* disk_tier() const { return tier_; }   // the disk tier (null: every expert is in RAM), for the per-request counters
    int cold_experts_last = 0, cold_layers_last = 0;
    int64_t cold_experts_total = 0, cold_layers_total = 0, cold_windows_total = 0;
    double cold_wait_ms_last = 0;

    // ---- DeepSeek additions ----
    const DsModel& model() const { return m_; }
    const DsDesc& desc() const { return d_; }
    // Position bookkeeping for a prompt path that fills the state itself (DsPrefill): the caches then hold `pos` tokens;
    // `tokens` are those positions' token ids (the Engram hash looks back three tokens).
    void set_position(int64_t pos) { pos_ = pos; toks_.resize((size_t) pos); }
    void note_tokens(int64_t pos0, const int32_t* tokens, int64_t n);
    // The Engram rows of the next window are read from the NVMe as soon as its token is known (the server calls this
    // right after sampling, before adapt()); window() then finds them ready. `token` is the first token of the next window.
    void prefetch_next(int32_t token);
    // DSpark target features (ds_dspark.h): from now on every window writes, for each of its rows t, the mean over the 4
    // streams of the input of each listed layer into features()[t][k * n_embd ..] (k = index in `layers`). The recorded
    // graphs are dropped and re-recorded with the extra kernels (no effect on any other output). Returns the device buffer.
    const float* enable_features(const std::vector<int>& layers);
    const float* features() const { return feat_; }

    // Taps (checks): with taps enabled the next window() runs its layer sequence live (no graph) and copies the tensors named
    // like the llama.cpp traces (hc_init, engram_out, hc_attn_pre, attn_norm, qr_norm, q, kv, attn_derope, attn_wo_a,
    // attn_out, hc_attn_post, hc_ffn_pre, ffn_norm, ffn_moe_logits, ffn_moe_out, ffn_shexp, ffn_out, l_out, hc_out,
    // result_norm, result_output) to host memory. One entry per (name, model layer) of the last window, rows contiguous;
    // valid until the next window().
    struct Tap { std::string name; int layer; int rows; int width; std::vector<float> data; };
    void enable_taps(bool on);
    const std::vector<Tap>& taps() const { return taps_; }
    size_t graph_nodes(int T) const { return graph_nodes_[T]; }
    // Layer-local checks (live path only, taps enabled): the trace's own tensors replace ours at three points of every layer, so
    // what a tap shows downstream of one is that layer's arithmetic on the reference's inputs. Per layer (page-locked host
    // floats of the window's rows, null = keep ours): r_entry = the 4 streams entering the layer (before the Engram), x_attn =
    // hc_attn_pre (the attention input before its norm), r_mid = the streams after the attention's hc_post (the FFN half's input).
    struct Inject { std::vector<const float*> r_entry, x_attn, r_mid; };
    void set_inject(const Inject* inj) { inj_ = inj; }
    // debug / checks: the compressed cache of KV-owner layer l, the raw ring of layer l (device pointers)
    const ds::CompCache* comp_cache(int l) const { return comp_idx_[(size_t) l] >= 0 ? &comp_[(size_t) comp_idx_[(size_t) l]] : nullptr; }
    uint16_t* ring(int l) const { return ring_[(size_t) l]; }

    friend class DsPrefill;

private:
    struct Bump;
    struct Gpu1State {
        std::unique_ptr<ExpertCache> ec_;
        void* dev_ = nullptr;
        uint64_t dev_bytes_ = 0;
        cudaStream_t cs_ = nullptr, side_ = nullptr, br_ = nullptr, pf_ = nullptr;
        cudaStream_t pk_ = nullptr, cb_side_ = nullptr, cb_main_ = nullptr, hm_ = nullptr;
        cudaEvent_t ev_hm_fork_ = nullptr, ev_hm_join_ = nullptr;
        cudaEvent_t ev_br_fork_ = nullptr, ev_br_join_ = nullptr, ev_fork_ = nullptr, ev_join_ = nullptr;
        cudaEvent_t ev_pf_fork_ = nullptr, ev_pf_join_ = nullptr, ev_pred_fork_ = nullptr, ev_pred_done_ = nullptr;
        cudaEvent_t ev_mid_ = nullptr;
        std::vector<cudaEvent_t> ev_pick_;
        cudaGraph_t graph_[9] = {};
        cudaGraphExec_t exec_[9] = {};
        size_t graph_nodes_[9] = {};
        int32_t *tok_ = nullptr, *pos_dev_ = nullptr, *ids_ = nullptr, *plan_ = nullptr, *plan2_ = nullptr;
        int32_t *plan2b_ = nullptr, *half_ = nullptr, *cpu_list_dev_ = nullptr, *cpu_list_ = nullptr, *nc_dev_ = nullptr;
        int32_t *samp_out_ = nullptr, *hist_dev_ = nullptr, *pos_table_ = nullptr;
        unsigned* d_dstats_ = nullptr;
        uint8_t* d_tcls_ = nullptr;
        float *d_miss_norm_ = nullptr, *d_miss_tau_ = nullptr, *d_wc_ = nullptr;
        uint32_t* d_skip_ = nullptr;
        float *d_subst_delta_ = nullptr, *d_steer_alpha_ = nullptr;
        int8_t* tarkh_xq_ = nullptr;
        float* tarkh_xs_ = nullptr;
        uint8_t* d_tarkh_rht_ = nullptr;
        float *R_ = nullptr, *x_ = nullptr, *xn_ = nullptr, *bo_ = nullptr;
        float *pre_a_ = nullptr, *post_a_ = nullptr, *comb_a_ = nullptr;
        float *pre_f_ = nullptr, *post_f_ = nullptr, *comb_f_ = nullptr, *head_logits_ = nullptr;
        float *qa_ = nullptr, *qr_ = nullptr, *q_ = nullptr, *kvraw_ = nullptr, *ckv_ = nullptr, *cgate_ = nullptr;
        float *iq_ = nullptr, *iw_ = nullptr, *att_ = nullptr, *att_split_ = nullptr, *oa_p_ = nullptr, *oa_ = nullptr;
        float *gate_s_ = nullptr, *up_s_ = nullptr, *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr;
        uint16_t* cur_ = nullptr;
        uint8_t *qsl_[5] = {}, *qnat_[5] = {};
        uint8_t *nat_xq_ = nullptr, *hit_scratch_ = nullptr, *hc_scratch_ = nullptr, *head_scratch_ = nullptr, *eng_scratch_ = nullptr;
        uint8_t* staging_ = nullptr;
        ds::Scratch sc_{};
    };
    void swap_gpu1();
    struct SwapGpu1Guard {
        DsWindow& w;
        explicit SwapGpu1Guard(DsWindow& ww) : w(ww) { w.swap_gpu1(); }
        ~SwapGpu1Guard() { w.swap_gpu1(); }
    };
    void record(int T);
    void layers(int T, bool capture);
    void layers_part(int T, bool capture, int l_begin, int l_end, bool do_embed, bool do_head);
    void tap(const char* name, int l, const float* dev, int rows, int width);
    void serve_cpu(int T);                                     // the host loop of window(): the CPU experts of each layer
    // The Engram rows of a window (host side, see window()): engram_plan() gives the ids of every table and tells whether the
    // read of prefetch_next() is the first table's; engram_fetch(T, e, pending) reads table e and dequantizes it into the mapped buffer.
    bool engram_plan(int T, const int32_t* tokens);
    void engram_fetch(int T, int e, bool pending);
    void engram_rows(int T, const int32_t* tokens);            // all tables, synchronously (the prompt path)
    // The prompt path: the Engram rows of positions [pos0, pos0 + n) (tokens already noted) for every Engram layer, read in a few
    // large submissions and dequantized on host threads into out[e][t][eng_in_] (the same rows and floats engram_rows gives).
    // layer = -1: every Engram layer, out[e][t][eng_in_]; else that Engram layer only, out[t][eng_in_].
    void engram_bulk(int64_t pos0, int64_t n, std::vector<float>& out, int layer = -1);
    void attention(int l, int T, bool capture);                // one layer's attention half: xn_ -> bo_
    void ffn(int l, int T, bool capture, int l_begin, int l_end);  // one layer's FFN half: xn_ -> bo_

    const DsModel& m_;
    const DsDesc& d_;
    DsWindowOptions o_;
    int split_layer_ = 0;
    ExpertCache ec_;
    ExpertCache* active_ec_ = &ec_;
    std::unique_ptr<Gpu1State> gpu1_;
    float *h_xfer_R_ = nullptr, *m_xfer_R_ = nullptr;
    float *h_xfer_preF_ = nullptr, *m_xfer_preF_ = nullptr;
    cudaEvent_t ev_split_done_ = nullptr;
    CpuPool* pool() { return pool_.get(); }
    std::unique_ptr<CpuPool> pool_;
    DiskTier* tier_ = nullptr;
    bool cpu_on_ = false;
    bool taps_on_ = false;
    const Inject* inj_ = nullptr;
    std::vector<Tap> taps_;
    std::vector<float*> tap_pinned_;
    float* tap_arena_ = nullptr;
    size_t tap_arena_floats_ = 0, tap_used_ = 0;

    // geometry
    int64_t N_ = 0, V_ = 0, K_ = 0, NE_ = 0, NL_ = 0, H_ = 0, D_ = 0, Q_ = 0, G_ = 0, OL_ = 0, IH_ = 0, FFS_ = 0, GIN_ = 0;
    std::vector<glm::GlmExpertLayout> xl_;                     // per layer (GGUF)
    bool tarkh_experts_ = false;
    bool tarkh_rht_on_ = false;
    std::vector<tarkh::TarkhExpertLayout> tarkh_xl_;           // per layer (TARKH001 TVQ)
    std::vector<tarkh::TarkhLayerRht> tarkh_rht_host_;         // per layer host views (TKEX0001 v2 Permuted-RHT)
    std::vector<tarkh::TarkhLayerRht> tarkh_rht_dev_;          // per layer device views (TKEX0001 v2 Permuted-RHT)
    const tarkh::TarkhRhtView* tarkh_rht_in_dev(int64_t l) const { return tarkh_rht_on_ ? &tarkh_rht_dev_[(size_t) l].in : nullptr; }
    const tarkh::TarkhRhtView* tarkh_rht_mid_dev(int64_t l) const { return tarkh_rht_on_ ? &tarkh_rht_dev_[(size_t) l].mid : nullptr; }
    const tarkh::TarkhLayerRht* tarkh_rht_host(int64_t l) const { return tarkh_rht_on_ ? &tarkh_rht_host_[(size_t) l] : nullptr; }
    ds::Geom ag_;
    ds::Rope rope0_, rope1_;                                   // window-only layers / compressed layers
    ds::DsHcParams hcp_;
    int cand_src_ = -1;
    std::vector<int> comp_idx_, topk_idx_;                     // per layer: index among the KV owners / index owners (-1: none)
    int n_comp_ = 0, n_topk_ = 0, n_eng_ = 0;
    int64_t eng_in_ = 0;                                       // Engram rows per token and layer, in floats (24 * 256)

    cudaStream_t cs_ = nullptr, side_ = nullptr, br_ = nullptr, pf_ = nullptr;
    cudaStream_t pk_ = nullptr;
    cudaStream_t cb_side_ = nullptr, cb_main_ = nullptr;
    cudaStream_t hm_ = nullptr;   // the mHC mixes beside the attention / FFN (KURHAH_DS_HC_BRANCH)
    cudaEvent_t ev_hm_fork_ = nullptr, ev_hm_join_ = nullptr;   // capture streams of the conditional nodes' bodies (KURHAH_DS_COND)   // the prediction of the next layer's guesses and their pick (not behind the copies on pf_)
    cudaEvent_t ev_br_fork_ = nullptr, ev_br_join_ = nullptr, ev_fork_ = nullptr, ev_join_ = nullptr;
    cudaEvent_t ev_pf_fork_ = nullptr, ev_pf_join_ = nullptr, ev_pred_fork_ = nullptr, ev_pred_done_ = nullptr;
    std::vector<cudaEvent_t> ev_pick_;   // per layer: its guesses are picked (the prefetch stream) before the layer's plan reads them
    bool pf_used_ = false;         // the last recorded / live window issued a prefetch (the stream joins at the last layer)
    cudaGraph_t graph_[9] = {};
    cudaGraphExec_t exec_[9] = {};
    size_t graph_nodes_[9] = {};
    int last_t_ = 0;
    int traced_rows_ = 0;
    int32_t last_tokens_[8] = {};
    int64_t pos_ = 0, window_pos0_ = 0;
    uint64_t dev_bytes_ = 0, staging_bytes_ = 0, state_bytes_ = 0;
    std::vector<int32_t> toks_;                                // the committed tokens (position -> token id), for the Engram hash

    float* feat_ = nullptr;                                    // [8][feat_layers_.size() * n_embd] (enable_features)
    std::vector<int> feat_layers_;
    // ---- device block ----
    void* dev_ = nullptr;
    // conversation state
    std::vector<uint16_t*> ring_;                              // per layer [256][D] F16
    std::vector<ds::CompCache> comp_;                          // per KV owner
    std::vector<int32_t*> topk_, ntop_;                        // per index owner [8][top_k], [8]
    ds::Cand cand_;
    // window buffers
    int32_t *tok_, *pos_dev_, *ids_, *plan_, *plan2_, *cpu_list_dev_;
    int32_t *plan2b_ = nullptr, *half_ = nullptr;   // KURHAH_DS_MISS_SPLIT: the missed plan's second half as a plan of its own, and the split counts
    cudaEvent_t ev_mid_ = nullptr;                    // the first half of the layer's misses has landed
    // miss skip (off: none of these is carved): the per-(layer, expert) norm estimates, the per-layer thresholds (on / off
    // copies: the gate copies one of them to d_miss_tau_ when the state changes), the row skip words, the renormalized weights
    bool miss_on_ = false;
    bool subst_on_ = false;                                   // resident substitution (DsWindowOptions::subst_table)
    std::vector<float> subst_on_v_, subst_off_v_;             // per layer margins (forbidden layers -3e38) and the off values
    float* d_subst_delta_ = nullptr;                          // device copy of the layer margins (gated like the thresholds)
    bool steer_on_ = false;
    std::vector<float> steer_on_v_, steer_off_v_;
    float* d_steer_alpha_ = nullptr;
    int8_t* tarkh_xq_ = nullptr;
    float* tarkh_xs_ = nullptr;
    uint8_t* d_tarkh_rht_ = nullptr;
    int64_t miss_from_ = INT64_MAX;
    int miss_last_on_ = -1;
    std::vector<float> norm_host_, tau_on_, tau_off_;
    float *d_miss_norm_ = nullptr, *d_miss_tau_ = nullptr, *d_wc_ = nullptr;
    uint32_t* d_skip_ = nullptr;
    uint32_t *h_skiplog_ = nullptr, *m_skiplog_ = nullptr;     // miss skip: the row skip words of every layer (mapped, [layer][8])
    int32_t* nc_dev_ = nullptr;                                // per layer: the CPU count of the window (plan_split's device copy)
    int32_t *h_nc_ = nullptr, *m_nc_ = nullptr;                // the same counts in mapped host memory (serve_cpu skips a layer at 0)
    // KURHAH_DS_LIGHT_HS=1 (default 0: measured neutral, 2026-10-20): the CPU lane's handshake reads no mapped memory on the GPU's critical path when a layer
    // has no CPU expert (combine and doorbell read the device copy of the count; the doorbell's number is a constant)
    const bool light_hs_ = [] { const char* v = std::getenv("KURHAH_DS_LIGHT_HS"); return v && std::atoi(v) != 0; }();
    float *R_, *x_, *xn_, *bo_, *pre_a_, *post_a_, *comb_a_, *pre_f_, *post_f_, *comb_f_, *head_logits_;
    float *qa_, *qr_, *q_, *kvraw_, *ckv_, *cgate_, *iq_, *iw_, *att_, *att_split_, *oa_p_, *oa_, *gate_s_, *up_s_;
    float *logits_, *w_, *shared_, *parts_;
    uint16_t* cur_;
    uint8_t *qsl_[5] = {};                                     // q8_1 slots: [0] xn (N), [1] qr (Q), [2] attention groups, [3] oa, [4] shared act
    uint8_t *qnat_[5] = {};
    // fused small kernels (ds_fused.h, KURHAH_DS_FUSE, recorded graphs only): which activation each native q8_1 slot holds
    // (the source pointer and its width), so a second quantization of the same rows into the same slot is skipped
    bool fuse_ = false;
    const float* qnat_src_[5] = {};
    int qnat_n_[5] = {};
    bool shexp_q_ready_ = false;   // the FFN entry's fused kernel wrote the shared expert's q8_1 of xn into qnat_[0]
    uint8_t *nat_xq_, *hit_scratch_, *hc_scratch_, *head_scratch_, *eng_scratch_;
    uint8_t* staging_ = nullptr;
    int32_t* cpu_list_ = nullptr;                              // device list of the CPU's entries; mapped memory when cpu_on_
    ds::Scratch sc_;
    int64_t plan_i32_ = 0, ptr_off_ = 0, cap_ = 0;
    // mapped host staging
    std::vector<void*> host_allocs_;
    int32_t *h_tok_ = nullptr, *m_tok_ = nullptr, *h_pos_ = nullptr, *m_pos_ = nullptr, *h_out_ = nullptr, *m_out_ = nullptr;
    int32_t *h_trace_ = nullptr, *m_trace_ = nullptr, *h_ids_ = nullptr, *m_ids_ = nullptr, *h_cpulist_ = nullptr;
    // the routing trace (trace_routing): device scratch of plan_split's class bytes, and the mapped outputs (layer-major)
    uint8_t* d_tcls_ = nullptr;
    uint8_t *h_tc_ = nullptr, *m_tc_ = nullptr;
    float *h_tw_ = nullptr, *m_tw_ = nullptr, *h_tn_ = nullptr, *m_tn_ = nullptr;
    int32_t *h_tki_ = nullptr, *m_tki_ = nullptr;   // the top-N record: ids (int32), selection scores and probabilities
    float *h_tks_ = nullptr, *m_tks_ = nullptr, *h_tkp_ = nullptr, *m_tkp_ = nullptr;
    uint32_t *h_plan_err_ = nullptr, *m_plan_err_ = nullptr, *h_seq_ = nullptr, *m_seq_ = nullptr, *h_flag_ = nullptr, *m_flag_ = nullptr;
    unsigned *h_dstats_ = nullptr, *m_dstats_ = nullptr;
    // KURHAH_DS_DSTATS (default dev): the plan's counters in device memory (d_dstats_), read by the accessors with a copy;
    // "mapped": in mapped host memory as before (each layer's plan then reads and writes them across the PCIe link)
    unsigned* d_dstats_ = nullptr;
    unsigned dstats(int i) const;
    float *h_x_ = nullptr, *m_x_ = nullptr, *h_w_ = nullptr, *m_w_ = nullptr, *h_rows_ = nullptr, *m_rows_ = nullptr;
    float *h_eng_ = nullptr, *m_eng_ = nullptr;                // Engram rows [layer][8][eng_in_] floats
    uint32_t *h_eng_ready_ = nullptr, *m_eng_ready_ = nullptr; // per Engram table: 1 once its rows are in h_eng_ (ds_engram_wait)
    int *h_kc_ = nullptr, *m_kc_ = nullptr;
    int32_t* samp_out_ = nullptr;
    int32_t* hist_dev_ = nullptr;
    int32_t* pos_table_ = nullptr;                             // device iota 0 .. max_cells + 64 (prefill)
    // Engram host side
    ds::DsEngramMeta emeta_;
    std::unique_ptr<ds::DsEngramReader> ereader_;
    std::unique_ptr<ds::DsEngramReader> ereader_bulk_;   // the prompt path's rows (engram_bulk): a deeper queue, created at first use
    std::vector<uint8_t> eraw_;                                // raw rows of the submission in flight
    std::vector<int32_t> erows_;                               // their ids
    int eng_rows_n_ = 0;
    bool eng_pending_ = false;
    int32_t eng_pending_token_ = -1;
    int eng_pending_T_ = 0;
    std::vector<int32_t> eng_pending_toks_;
    int64_t eng_pending_pos_ = -1;
};

}  // namespace kurhah
