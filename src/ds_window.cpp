// DsWindow: the DeepSeek-V4.1-Flash decode window. Structure and protocols follow GlmWindow (the GLM branch) and Window
// (window.cpp) - one device block carved in the order of expert_cache.h's contract, the per-T CUDA graph, the host's expert
// service - with the layer sequence of deepseek41.cpp graph() and the piece kernels of ds_*.h. Lines of the GLM window that a
// block mirrors are marked "GlmWindow".
#include "sample_rows.h"
#include "ds_window.h"
#include "scoped_device.h"
#include "ds_dspark.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#include "ds_attn.h"
#include "ds_cpu_experts.h"
#include "ds_cpu_layer.h"
#include "ds_engram.h"
#include "ds_fused.h"
#include "ds_head.h"
#include "ds_hc.h"
#include "ds_mmvq.h"
#include "ds_mmvq_mc.h"
#include "ds_ops.h"
#include "ds_router.h"
#include "ds_win_ops.h"
#include "glm_experts.h"
#include "kernels.h"
#include "ds_nat.h"
#include "ds_sampler.h"

namespace kurhah {

namespace {
[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("ds window: " + m); }
void ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}
constexpr int kMaxT = 8;
constexpr int kHistory = 1024;   // the longest penalty window a sampled row looks back over
constexpr int kRingKeepFree = 24;
const glm::MmvqOrder kOrder = [] { const char* e = std::getenv("KURHAH_DS_ORDER"); return e && std::string(e) == "col1" ? glm::MmvqOrder::Col1 : glm::MmvqOrder::Moe; }();
// entries staged per pass of the routed-expert GEMV in a window of T rows: a group (one expert) holds at most T entries, so a
// window of T > 1 rows reads each weight once for all its rows instead of once per row (KURHAH_DS_NE_HINT=0: one entry per
// pass, the earlier calls; the same bits either way)
int ne_hint_t(int T) {
    static const bool on = [] { const char* e = std::getenv("KURHAH_DS_NE_HINT"); return !(e && std::atoi(e) == 0); }();
    return on && T > 1 ? std::min(T, 4) : 0;
}
static_assert(ExpertArena::kColdBase == kColdAddress, "the cold sentinel of the residency table (arena.h, kernels.h)");

DsWindowOptions normalized(DsWindowOptions o, const DsModel& m) {
    if (o.tail_skip != 0) throw std::runtime_error("ds window: tail skip is not available for DeepSeek (use the miss skip)");
    if (o.miss_skip_tau < 0) throw std::runtime_error("ds window: miss_skip_tau must be >= 0");
    if (o.miss_skip_exact_first < 0) throw std::runtime_error("ds window: miss_skip_exact_first must be >= 0");
    if (o.miss_skip_cap < 0 || o.miss_skip_cap > 1) throw std::runtime_error("ds window: miss_skip_cap must be in [0, 1]");
    if (o.miss_skip_cap > 0 && o.miss_skip_tau > 0) throw std::runtime_error("ds window: miss_skip_tau (threshold) and miss_skip_cap (v2) are two rules: give one");
    if (o.miss_skip_min_layer < 0) throw std::runtime_error("ds window: miss_skip_min_layer must be >= 0");
    if (o.miss_skip_land < 0) throw std::runtime_error("ds window: miss_skip_land must be >= 0");
    if ((o.miss_skip_land > 0 || !o.miss_skip_keep.empty()) && o.miss_skip_tau <= 0 && o.miss_skip_cap <= 0)
        throw std::runtime_error("ds window: miss_skip_land and miss_skip_keep need the miss skip (miss_skip_cap or miss_skip_tau)");
    if (o.stage_rows < 1 || o.stage_rows > kMaxT) throw std::runtime_error("ds window: stage_rows out of range (1..8)");
    // The host lane (a CPU share of the missed experts, the cold experts read from the disk) has kernels for the K-quant / IQ types
    // (ds_cpu_experts.h); the 32-value types (Q4_0 .. Q8_0, IQ4_NL, MXFP4) run on the GPU only.
    std::string bad;
    for (int64_t l = 0; l < m.desc().n_layers && bad.empty(); ++l) {
        const ExpertLayer& X = m.experts().layer(l);
        if (X.is_tarkh) continue;  // TARKH001 TVQ has 0-ULP AVX2 CPU kernels for all codes!
        if (X.gate_type != X.up_type || !ds_cpu_supported((int) X.gate_type, (int) X.down_type))
            bad = std::string(gtype_name(X.gate_type)) + "/" + gtype_name(X.down_type) + " in layer " + std::to_string(l);
    }
    if (!bad.empty()) {
        if (m.experts().has_cold())
            throw std::runtime_error("ds window: the experts do not all fit in RAM and the host lane has no kernel for the expert types " + bad +
                                     " (K-quants and IQ types only): use a smaller quantization or more RAM");
        if (o.cpu_share256 > 0) {
            std::fprintf(stderr, "ds window: no CPU kernel for the expert types %s: the CPU share is off (all experts on the GPU)\n", bad.c_str());
            o.cpu_share256 = 0;
        }
    }
    return o;
}

ExpertCacheGeometry cache_geometry(const DsModel& m) {
    return ExpertCacheGeometry{m.experts().n_layer(), m.experts().n_expert(), m.desc().k};
}

ExpertCacheOptions cache_options(const DsWindowOptions& o, const DsModel& m, int dev_id = 0, int64_t l_lo = 0, int64_t l_hi = 0) {
    ExpertCacheOptions c;
    c.device_id = dev_id;
    c.layer_lo = l_lo;
    c.layer_hi = l_hi;
    c.trace_ids = o.trace_ids;
    c.profile = o.profile;
    c.kurhah_profile = true;   // DeepSeek reads and writes Kurhah's CHRP profile only
    c.cache_quota = o.cache_quota;
    c.vram_reserve_mib = o.vram_reserve_mib;
    c.cache_max_slots = o.cache_max_slots;
    c.adapt_swaps = o.adapt_swaps;
    c.spare_per_layer = o.spare_per_layer;
    c.publish_on_device = o.publish_on_device;
    c.prefetch = o.prefetch;          // wave 3: the router of layer l+1 on layer l's FFN input, its guesses copied ahead
    c.pf_abort = o.pf_abort;
    // The abortable prefetch is ON by default (KURHAH_PF_ABORT=0 turns it off): about +14 % decode on Orca. Turning it off on 2026-10-31
    // (when two engine starts of one prompt gave different tokens) did NOT make Exact reproducible (tools/exact_repro_check.py still
    // exits 1 with it off: prompt s2 diverges near token 150), so it buys nothing; the real cause is an open issue.
    c.pf_stop_default = true;
    c.predict = o.predict || o.prefetch > 0;
    c.predict_stats = o.predict_stats && c.predict;
    c.land_per_layer = o.prefetch > 0 ? o.prefetch : o.land_per_layer;
    c.land_misses = o.prefetch > 0 ? std::max(1, o.land_misses) : 0;
    // KURHAH_MISS_SPARE=0: the misses past land_misses are copied to their layer's spare slots only by a swap (the old way)
    static const bool miss_spare_env = [] { const char* v = std::getenv("KURHAH_MISS_SPARE"); return !v || std::atoi(v) != 0; }();
    c.miss_spare = o.prefetch > 0 && miss_spare_env;
    c.adapt_policy = o.adapt_policy;
    c.adapt_decay = o.adapt_decay;
    c.skip_land = o.miss_skip_land;
    c.fused_plan = true;
    c.cpu_on = o.cpu_share256 > 0 || m.experts().has_cold();
    const TierOptions t = m.tier_options();
    c.tier_swapin = t.swapin;
    c.tier_promote = t.promote;
    c.tier = t;
    return c;
}

// The miss-skip table (tools/expert_map/make_skip_table.py): "kurhah-miss-skip-table 1 NL NE", NL layer factors, then NL x NE
// output norm estimates (row-major, layer then expert). An empty path: norm 1 and factor 1 everywhere (weight only).
void load_miss_table(const std::string& path, int64_t NL, int64_t NE, std::vector<float>& norm, std::vector<float>& factor) {
    norm.assign((size_t) (NL * NE), 1.0f);
    factor.assign((size_t) NL, 1.0f);
    if (path.empty()) return;
    std::ifstream f(path);
    if (!f) fail("miss skip table: cannot read " + path);
    std::string magic;
    int ver = 0;
    long long nl = 0, ne = 0;
    f >> magic >> ver >> nl >> ne;
    if (!f || magic != "kurhah-miss-skip-table" || ver != 1) fail("miss skip table: bad header in " + path);
    if (nl != NL || ne != NE) fail("miss skip table: geometry " + std::to_string(nl) + "x" + std::to_string(ne) + " differs from the model");
    for (float& v : factor) f >> v;
    for (float& v : norm) f >> v;
    if (!f) fail("miss skip table: truncated " + path);
}

// The never-skip list (miss_skip_keep): "layer expert" per line, '#' starts a comment. Each listed expert's norm estimate
// becomes negative (plan_split: |norm| for the score, never a candidate).
void load_keep_list(const std::string& path, int64_t NL, int64_t NE, std::vector<float>& norm) {
    std::ifstream f(path);
    if (!f) fail("miss skip keep list: cannot read " + path);
    std::string line;
    while (std::getline(f, line)) {
        const size_t h = line.find('#');
        if (h != std::string::npos) line.resize(h);
        std::istringstream ls(line);
        long long l = 0, e = 0;
        if (!(ls >> l)) continue;
        if (!(ls >> e) || l < 0 || l >= NL || e < 0 || e >= NE) fail("miss skip keep list: bad line '" + line + "' in " + path);
        float& v = norm[(size_t) (l * NE + e)];
        v = -std::max(std::fabs(v), 1e-30f);
    }
}

// "0-5,15,36-39" -> the layers (a range or a single layer, comma separated)
std::vector<int64_t> parse_layer_list(const std::string& s) {
    std::vector<int64_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string tok = s.substr(i, j - i);
        if (!tok.empty()) {
            const size_t d = tok.find('-');
            const int64_t a = std::atoll(tok.substr(0, d).c_str());
            const int64_t b = d == std::string::npos ? a : std::atoll(tok.substr(d + 1).c_str());
            for (int64_t l = a; l <= b; ++l) out.push_back(l);
        }
        i = j + 1;
    }
    return out;
}

// KURHAH_DS_COND=1 (opt-in; off by default, measured slower: reports/measurements/2026-10-27-ds-small-kernels): in a recorded
// window, a layer's fetch branch (stage_misses) and the missed plan's grouped kernels sit in CUDA graph conditional (If)
// nodes that the plan sets: a layer without a missed group runs neither. The skipped kernels have nothing to do then (their
// plan has no group), so the bits are the same either way.
bool cond_env() {
    static const bool on = [] { const char* v = std::getenv("KURHAH_DS_COND"); return v && std::atoi(v) != 0; }();
    return on;
}
// a conditional If node after the current capture dependencies of `s` (which then depend on it); its body is captured on
// `body` until cond_end(body)
void cond_begin(cudaStream_t s, cudaStream_t body, cudaGraphConditionalHandle h) {
    cudaStreamCaptureStatus st;
    cudaGraph_t g = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    ok(cudaStreamGetCaptureInfo(s, &st, nullptr, &g, &deps, nullptr, &nd), "conditional: capture info");
    if (st != cudaStreamCaptureStatusActive) fail("conditional: the stream is not capturing");
    const std::vector<cudaGraphNode_t> dv(deps, deps + nd);
    cudaGraphNodeParams p{};
    p.type = cudaGraphNodeTypeConditional;
    p.conditional.handle = h;
    p.conditional.type = cudaGraphCondTypeIf;
    p.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    ok(cudaGraphAddNode(&node, g, dv.data(), nullptr, dv.size(), &p), "conditional: node");
    ok(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies), "conditional: dependencies");
    ok(cudaStreamBeginCaptureToGraph(body, p.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal),
       "conditional: body capture");
}
void cond_end(cudaStream_t body) {
    cudaGraph_t g = nullptr;
    ok(cudaStreamEndCapture(body, &g), "conditional: body end");
}
cudaGraphConditionalHandle cond_handle(cudaStream_t s) {
    cudaStreamCaptureStatus st;
    cudaGraph_t g = nullptr;
    ok(cudaStreamGetCaptureInfo(s, &st, nullptr, &g, nullptr, nullptr, nullptr), "conditional: capture info");
    cudaGraphConditionalHandle h = 0;
    ok(cudaGraphConditionalHandleCreate(&h, g, 1, cudaGraphCondAssignDefault), "conditional: handle");
    return h;
}

// KURHAH_DS_DSTATS=mapped: the plan's hit counters in mapped host memory (each layer's plan read and wrote them across the
// link); default: in device memory, read by DsWindow::dstats() with a copy
// KURHAH_DS_HC_BRANCH=0: the mHC mixes on the main stream, in line (as before)
// KURHAH_DS_MISS_SPLIT=1 (default off): a layer's missed experts in two halves; the first half's expert kernels run while the second
// half still copies (the plain path computes after the last copy). Not with the conditional nodes, the cold tier or the fetch stats.
bool split_env() {
    static const bool on = [] { const char* v = std::getenv("KURHAH_DS_MISS_SPLIT"); return v && std::atoi(v) != 0; }();
    return on;
}
bool hc_branch_env() {
    static const bool on = [] { const char* v = std::getenv("KURHAH_DS_HC_BRANCH"); return !v || std::atoi(v) != 0; }();
    return on;
}

bool dstats_dev() {
    static const bool on = [] { const char* v = std::getenv("KURHAH_DS_DSTATS"); return !v || std::string(v) != "mapped"; }();
    return on;
}

inline uint64_t rowbytes_of(int type, int n_in) {
    if (type == 14) return (uint64_t) (n_in / 256) * 210;
    return (uint64_t) ds::ds_nat_weight_bytes(type, n_in, 1);
}
}  // namespace

struct DsWindow::Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

DsWindow::DsWindow(const DsModel& m, const DsWindowOptions& opts)
    : m_(m), d_(m.desc()), o_(normalized(opts, m)), split_layer_(m.split_layer()),
      ec_(m.experts(), m.tier(), cache_geometry(m), cache_options(o_, m, 0, 0, m.is_split() ? m.split_layer() : m.desc().n_layers)) {
    const DsWindowOptions& o = o_;
    const DsDesc& d = d_;
    tier_ = m.tier();
    cpu_on_ = o.cpu_share256 > 0 || m.experts().has_cold();
    if (m.experts().has_cold() && !tier_) fail("cold experts without a disk tier");
    N_ = d.n_embd; V_ = d.n_vocab; K_ = d.k; NE_ = d.n_expert; NL_ = d.n_layers; H_ = d.n_head; D_ = d.head_dim; Q_ = d.q_lora;
    G_ = d.o_groups; OL_ = d.o_lora; IH_ = d.idx_heads; FFS_ = d.n_ff_exp * d.n_shared;
    GIN_ = H_ * D_ / G_;
    if (m.experts().n_layer() < NL_) fail("the expert arena has fewer layers than the trunk");
    if (K_ != 6) fail("expert_used_count must be 6 (ds_combine_cpu)");
    if (K_ * kMaxT > 64) fail("rows x k exceed the plan buffers");
    if (d.n_head_kv != 1 || (D_ != 512 && D_ != 64) || d.idx_dim != ds::kIdxDim || d.hc_count != ds::kHc || d.n_shared != 1)
        fail("a dimension differs from the piece kernels' fixed ones (1 KV head of 512 (or the tiny 64), indexer 128, hc 4, 1 shared expert)");
    if (N_ % 256 != 0 || GIN_ % 256 != 0 || (G_ * OL_) % 256 != 0 || Q_ % 256 != 0) fail("a projection width is not a multiple of 256 (Q6_K rows)");
    if (m.embed_type() != 8 && m.embed_type() != 13 && m.embed_type() != 12 && m.embed_type() != 14)
        fail("the token embedding must be Q8_0, Q6_K, Q5_K or Q4_K (ds_embed_q8_0 / ds_nat_embed_q6_k / _q5_k / _q4_k)");
    if (m.head().type != 14 && !ds::ds_nat_any_supported(m.head().type)) fail(std::string("output.weight: no MMVQ kernel for type ") + gtype_name((uint32_t) m.head().type) + " (ds_head)");
    if (!d.engram.layers.empty() && !ds_engram_table_type_ok(m.engram().type())) fail("the Engram table must be IQ4_NL or Q6_K (ds_engram_dequant_row)");
    for (int64_t l = 0; l < NL_; ++l) {
        const DsLayerT& L = m.layer(l);
        for (const DTensor* w : {&L.q_a, &L.q_b, &L.kv, &L.out_a, &L.out_b})
            if (w->type != 14 && !ds::ds_nat_any_supported(w->type)) fail(std::string("an attention projection has type ") + gtype_name((uint32_t) w->type) + ", without an MMVQ kernel");
        for (const DTensor* w : {&L.shexp_gate, &L.shexp_up, &L.shexp_down})
            if (w->type != 14 && !ds::ds_nat_any_supported(w->type)) fail(std::string("the shared expert has type ") + gtype_name((uint32_t) w->type) + ", without an MMVQ kernel");
        if (L.router.type != 0 || L.hc_attn_fn.type != 0 || L.hc_ffn_fn.type != 0) fail("router and mHC mixers must be F32");
        if (d.layer[(size_t) l].engram >= 0 && !ds_engram_kv_type_ok((uint32_t) L.engram_kv.type)) fail("engram_kv must be Q6_K, Q5_K or Q8_0 (ds_engram_apply)");
        // the compressor and the indexer query: BF16 (gemv_bf16) or a type with an MMVQ kernel (Q4_K in orcarouter's Mix-128G)
        for (const DTensor* w : {&L.comp_kv, &L.comp_gate, &L.idx_q_b})
            if (w->data && w->type != 30 && w->type != 14 && !ds::ds_nat_any_supported(w->type))
                fail("a compressor or indexer projection has a type without a kernel (BF16, Q6_K, Q8_0, Q5_K, Q4_K)");
    }
    miss_on_ = o.miss_skip_tau > 0 || o.miss_skip_cap > 0;
    subst_on_ = !o.subst_table.empty();
    if (subst_on_) {
        if (o.subst_w < 0.f || o.subst_w > 1.f) fail("subst_w must be in [0, 1]");
        std::ifstream f(o.subst_table);
        if (!f) fail("subst table: cannot read " + o.subst_table);
        subst_on_v_.assign((size_t) NL_, 0.f);
        for (float& v : subst_on_v_) if (!(f >> v)) fail("subst table: truncated " + o.subst_table);
        for (int64_t l : parse_layer_list(o.subst_forbid)) if (l >= 0 && l < NL_) subst_on_v_[(size_t) l] = -3.0e38f;
        subst_off_v_.assign((size_t) NL_, -3.0e38f);
    }
    if (miss_on_) {
        if (const char* u = std::getenv("KURHAH_DS_COMBINE")) if (std::string(u) == "unfused") fail("miss skip needs the fused combine");
        std::vector<float> factor;
        load_miss_table(o.miss_skip_table, NL_, NE_, norm_host_, factor);
        if (!o.miss_skip_keep.empty()) load_keep_list(o.miss_skip_keep, NL_, NE_, norm_host_);
        tau_on_.resize((size_t) NL_);
        // v2 has no threshold: the on-value 1 only enables the gate (the rule reads the cap)
        for (int64_t l = 0; l < NL_; ++l) tau_on_[(size_t) l] = o.miss_skip_cap > 0 ? 1.0f : o.miss_skip_tau * factor[(size_t) l];
        tau_off_.assign((size_t) NL_, 0.0f);
    }
    steer_on_ = o.router_steer_alpha > 0.0f;
    if (steer_on_) {
        steer_on_v_.assign((size_t) NL_, 0.0f);
        steer_off_v_.assign((size_t) NL_, 0.0f);
        for (int64_t l = o.router_steer_min_layer; l < NL_; ++l) steer_on_v_[(size_t) l] = o.router_steer_alpha;
        std::fprintf(stderr, "ds window: TARKH Tail-Locked Router Steering ON (alpha=%.3f, pin_top=%d, ent=[%.2f,%.2f], min_layer=%d)\n",
                     o.router_steer_alpha, o.router_steer_pin, o.router_steer_ent_lo, o.router_steer_ent_hi, o.router_steer_min_layer);
    }
    tarkh_experts_ = m.experts().is_tarkh();
    if (tarkh_experts_) {
        tarkh_xl_.resize((size_t) NL_);
        for (int64_t l = 0; l < NL_; ++l) tarkh_xl_[(size_t) l] = m.experts().layer(l).tarkh_layout;
        const auto* tf = m.experts().tarkh_file();
        tarkh_rht_on_ = tf && tf->has_rht();
        if (tarkh_rht_on_) {
            tarkh_rht_host_.resize((size_t) NL_);
            for (int64_t l = 0; l < NL_; ++l) tarkh_rht_host_[(size_t) l] = tf->layer_rht(l);
        }
        std::fprintf(stderr, "ds window: TARKH001 TVQ routed experts active (%lld layers, layer0=%s/%s, TKEX v%u RHT=%s)\n",
                     (long long) NL_, tarkh::tvq_spec(tarkh_xl_[0].gu_code).name, tarkh::tvq_spec(tarkh_xl_[0].d_code).name,
                     tf ? tf->version() : 1u, tarkh_rht_on_ ? "FWHT-256" : "off");
    } else {
        xl_.resize((size_t) NL_);
        for (int64_t l = 0; l < NL_; ++l) {
            const ExpertLayer& X = m.experts().layer(l);
            if (!glm::glm_expert_supported((int) X.gate_type, (int) X.down_type, N_, d.n_ff_exp)) fail("unsupported expert types in layer " + std::to_string(l));
            xl_[(size_t) l] = glm::glm_expert_layout((int) X.gate_type, (int) X.down_type, N_, d.n_ff_exp);
            if (xl_[(size_t) l].bytes != X.blob_bytes) fail("expert blob size differs from the layout in layer " + std::to_string(l));
        }
    }
    hcp_.eps_rms = d.eps_rms;
    hcp_.eps_hc = d.hc_eps;
    hcp_.iters = (int) d.hc_sinkhorn;
    ag_.n_head = (int) H_;
    ag_.head_dim = (int) D_;
    ag_.n_rot = (int) d.n_rot;
    ag_.window = (int) d.window;
    ag_.idx_head = (int) IH_;
    ag_.top_k = (int) d.idx_top_k;
    ag_.cand_blocks = (int) d.cand_blocks;
    ag_.cand_bs = (int) d.cand_block;
    ag_.eps = d.eps_rms;
    ag_.di = ds::di_caches_env();   // DeepInfer mode (ds_di.h): one switch, opt-in, non-exact
    hcp_.di = ag_.di;
    cand_src_ = (int) d.cand_src;
    rope0_ = ds::make_rope(false, ag_.n_rot, (float) d.rope_base, (float) d.compress_rope_base, (float) d.rope_factor, (int) d.rope_orig_ctx,
                           (float) d.yarn_beta_fast, (float) d.yarn_beta_slow);
    rope1_ = ds::make_rope(true, ag_.n_rot, (float) d.rope_base, (float) d.compress_rope_base, (float) d.rope_factor, (int) d.rope_orig_ctx,
                           (float) d.yarn_beta_fast, (float) d.yarn_beta_slow);
    comp_idx_.assign((size_t) NL_, -1);
    topk_idx_.assign((size_t) NL_, -1);
    for (int64_t l = 0; l < NL_; ++l) {
        if (d.layer[(size_t) l].kv_owner) comp_idx_[(size_t) l] = n_comp_++;
        if (d.layer[(size_t) l].idx_owner) topk_idx_[(size_t) l] = n_topk_++;
    }
    n_eng_ = (int) d.engram.layers.size();
    eng_in_ = n_eng_ ? d.engram.cols() * d.engram.head_dim : 0;
    if (n_eng_ && eng_in_ % 256 != 0) fail("the Engram rows are not a multiple of 256 wide");

    const uint64_t T = kMaxT, N = (uint64_t) N_, K = (uint64_t) K_;
    cap_ = (int64_t) (T * K);
    {   // the device plan layout (GlmWindow, window.cpp:287-292)
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        plan_i32_ = ptr_off + 4 * cap + (cap + 1) + 1;
        ptr_off_ = ((4 + (cap + 1) + 2 * cap) + 1) & ~1ll;
    }
    const int64_t cells = o.max_cells;
    int64_t max_rows_cap = 0;   // the largest compressed cache, in rows
    for (int64_t l = 0; l < NL_; ++l)
        if (d.layer[(size_t) l].kv_owner) max_rows_cap = std::max<int64_t>(max_rows_cap, (cells + d.layer[(size_t) l].ratio - 1) / d.layer[(size_t) l].ratio);
    if (cand_src_ >= 0) cand_.flag_stride = (int) (((cells + d.layer[(size_t) cand_src_].ratio - 1) / d.layer[(size_t) cand_src_].ratio + ag_.cand_bs - 1) / ag_.cand_bs);
    ring_.assign((size_t) NL_, nullptr);
    comp_.assign((size_t) n_comp_, ds::CompCache{});
    topk_.assign((size_t) n_topk_, nullptr);
    ntop_.assign((size_t) n_topk_, nullptr);
    auto slot_bytes = [&](int64_t n_in, int64_t cols) {
        return std::max<uint64_t>(ds::ds_q8_1_bytes((int) n_in, (int) cols), (uint64_t) cols * ds::ds_nat_q8_1_bytes((int) n_in, 1));
    };
    const uint64_t slot_need[5] = {slot_bytes(N_, T), slot_bytes(Q_, T), slot_bytes(GIN_, G_ * T), slot_bytes(G_ * OL_, T), slot_bytes(FFS_, T)};
    uint64_t state_bytes = 0;
    auto carve = [&](Bump& b, int dev) {
        auto on_dev = [&](int64_t l) { return !is_split() || m.layer_dev(l) == dev; };
        active_ec_->carve(b);   // the residency tables, prediction buffers, prefetch lists, landing slots (the cache's, first, in the contract's order)
        const uint64_t s0 = b.used;
        for (int64_t l = 0; l < NL_; ++l)
            if (on_dev(l)) ring_[(size_t) l] = b.take<uint16_t>(((uint64_t) ds::kRing * ag_.win_row_bytes() + 1) / 2);
        for (int64_t l = 0; l < NL_; ++l) {
            if (comp_idx_[(size_t) l] < 0 || !on_dev(l)) continue;
            ds::CompCache& c = comp_[(size_t) comp_idx_[(size_t) l]];
            c.ratio = d.layer[(size_t) l].ratio;
            c.n_rows_cap = (int) ((cells + c.ratio - 1) / c.ratio);
            c.rows = b.take<uint16_t>(((uint64_t) c.n_rows_cap * ag_.comp_row_bytes() + 1) / 2);
            if (c.ratio > 1) {
                c.st_kv = b.take<float>((uint64_t) ds::kStateSlots * D_);
                c.st_gate = b.take<float>((uint64_t) ds::kStateSlots * D_);
            }
        }
        for (int64_t l = 0; l < NL_; ++l) {
            if (topk_idx_[(size_t) l] < 0 || !on_dev(l)) continue;
            const int i = topk_idx_[(size_t) l];
            topk_[(size_t) i] = b.take<int32_t>(T * (uint64_t) ag_.top_k);
            ntop_[(size_t) i] = b.take<int32_t>(T);
        }
        if (cand_src_ >= 0 && on_dev(cand_src_)) {
            cand_.flag = b.take<uint8_t>(T * (uint64_t) cand_.flag_stride);
            cand_.blk_score = b.take<float>(T * (uint64_t) cand_.flag_stride);
        }
        state_bytes = b.used - s0;
        tok_ = b.take<int32_t>(T); pos_dev_ = b.take<int32_t>(4);
        R_ = b.take<float>(T * 4 * N); x_ = b.take<float>(T * N); xn_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        pre_a_ = b.take<float>(T * 4); post_a_ = b.take<float>(T * 4); comb_a_ = b.take<float>(T * 16);
        pre_f_ = b.take<float>(T * 4); post_f_ = b.take<float>(T * 4); comb_f_ = b.take<float>(T * 16);
        hc_scratch_ = b.take<uint8_t>(ds::ds_hc_scratch_bytes((int) N_, (int) T));
        qa_ = b.take<float>(T * (uint64_t) Q_); qr_ = b.take<float>(T * (uint64_t) Q_);
        q_ = b.take<float>(T * (uint64_t) (H_ * D_)); kvraw_ = b.take<float>(T * (uint64_t) D_);
        ckv_ = b.take<float>(T * (uint64_t) D_); cgate_ = b.take<float>(T * (uint64_t) D_);
        cur_ = b.take<uint16_t>(T * (uint64_t) D_);
        iq_ = b.take<float>(T * (uint64_t) (IH_ * ds::kIdxDim)); iw_ = b.take<float>(T * (uint64_t) IH_);
        att_ = b.take<float>(T * (uint64_t) (H_ * D_)); att_split_ = b.take<float>(T * (uint64_t) (H_ * D_));
        oa_p_ = b.take<float>((uint64_t) G_ * T * (uint64_t) OL_); oa_ = b.take<float>(T * (uint64_t) (G_ * OL_));
        for (int i = 0; i < 5; ++i) { qsl_[i] = b.take<uint8_t>(slot_need[i]); qnat_[i] = b.take<uint8_t>(slot_need[i]); }
        sc_.score_stride = (int) max_rows_cap;
        sc_.idx_scores = b.take<float>(T * (uint64_t) std::max<int64_t>(1, max_rows_cap));
        sc_.att = b.take<float>(ds::scratch_att_bytes(ag_, (int) T) / 4);
        sc_.partial = b.take<float>(ds::scratch_partial_bytes(ag_, (int) T) / 4);
        sc_.part_ml = b.take<float>(ds::scratch_ml_bytes(ag_, (int) T) / 4);
        if (ag_.di) sc_.dec = b.take<uint16_t>(ds::scratch_dec_bytes(ag_, (int) T) / 2);
        logits_ = b.take<float>(T * (uint64_t) NE_); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        if (miss_on_) {
            d_skip_ = b.take<uint32_t>(T); d_wc_ = b.take<float>(T * K);
            d_miss_norm_ = b.take<float>(NL_ * NE_); d_miss_tau_ = b.take<float>(NL_);
        }
        if (subst_on_) d_subst_delta_ = b.take<float>(NL_);
        if (steer_on_) d_steer_alpha_ = b.take<float>(NL_);
        parts_ = b.take<float>(T * K * N); shared_ = b.take<float>(T * N);
        gate_s_ = b.take<float>(T * (uint64_t) FFS_); up_s_ = b.take<float>(T * (uint64_t) FFS_);
        plan_ = b.take<int32_t>((uint64_t) plan_i32_ + 16); plan2_ = b.take<int32_t>((uint64_t) plan_i32_ + 16);
        if (split_env()) { plan2b_ = b.take<int32_t>((uint64_t) plan_i32_ + 16); half_ = b.take<int32_t>(4); }
        cpu_list_dev_ = b.take<int32_t>(1 + T * K);
        nc_dev_ = b.take<int32_t>((uint64_t) NL_ + 8);
        d_dstats_ = b.take<unsigned>(16);
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        if (tarkh_experts_) {
            tarkh_xq_ = b.take<int8_t>(T * N);
            tarkh_xs_ = b.take<float>(T);
            if (tarkh_rht_on_) d_tarkh_rht_ = b.take<uint8_t>(m.experts().tarkh_file()->rht_bytes());
        }
        const uint64_t g_scr = glm::glm_expert_scratch_bytes((int64_t) (T * K), d.n_ff_exp);
        const uint64_t t_scr = tarkh_experts_ ? (uint64_t) tarkh::tarkh_expert_scratch_bytes((int) (T * K), (int) d.n_ff_exp) : 0ull;
        hit_scratch_ = b.take<uint8_t>(std::max(g_scr, t_scr));
        if (dev == head_dev()) {
            head_logits_ = b.take<float>(T * (uint64_t) V_);
            head_scratch_ = b.take<uint8_t>(ds::ds_head_scratch_bytes((int) N_, (int) T));
            hist_dev_ = b.take<int32_t>(T * (uint64_t) kHistory);
            samp_out_ = b.take<int32_t>(T);
        }
        if (dev == 0) eng_scratch_ = b.take<uint8_t>(n_eng_ ? ds::ds_engram_scratch_bytes((int) N_, (int) eng_in_, (int) T) : 0);
        staging_ = b.take<uint8_t>((uint64_t) o.stage_rows * K * m.experts().max_blob());
        pos_table_ = b.take<int32_t>((uint64_t) cells + 64);
        if (o.trace_routing) d_tcls_ = b.take<uint8_t>(T * (uint64_t) K);   // the routing trace's class scratch (off: not carved)
    };
    { ScopedDevice sd0(0);
    Bump count;
    carve(count, 0);
    dev_bytes_ = count.used;
    state_bytes_ = state_bytes;
    staging_bytes_ = (uint64_t) o.stage_rows * K * m.experts().max_blob();
    {   // the budget table, before the first cudaMalloc of the window (the plan's hypothesis for the misc line was 300 MiB)
        const double MiB = 1048576.0;
        const DsVramPlan& P = m.vram();
        const uint64_t misc = dev_bytes_ - state_bytes_ - staging_bytes_;
        std::fprintf(stderr,
                     "ds window device block%s (allocated now, %.1f MiB): conversation state %.1f MiB (plan: KV %.1f MiB), miss staging %.1f MiB "
                     "(plan %.1f MiB), other buffers + the cache's tables + scratch %.1f MiB (plan: scores %.1f + misc %.1f MiB)\n",
                     is_split() ? " [GPU0]" : "",
                     dev_bytes_ / MiB, state_bytes_ / MiB, P.kv() / MiB, staging_bytes_ / MiB, P.staging / MiB, misc / MiB, P.idx_scratch / MiB,
                     P.misc / MiB);
    }
    ok(cudaMalloc(&dev_, count.used), "device state and window buffers");
    ok(cudaMemset(dev_, 0, count.used), "device block zero");
    Bump real{(uint8_t*) dev_, 0};
    carve(real, 0); }
    if (miss_on_) {   // the norm table and the thresholds (all off until set_miss_skip_from reaches the window's position)
        ok(cudaMemcpy(d_miss_norm_, norm_host_.data(), norm_host_.size() * sizeof(float), cudaMemcpyHostToDevice), "miss skip table");
        ok(cudaMemset(d_miss_tau_, 0, (size_t) NL_ * sizeof(float)), "miss skip thresholds");
    }
    if (subst_on_) ok(cudaMemcpy(d_subst_delta_, subst_off_v_.data(), (size_t) NL_ * sizeof(float), cudaMemcpyHostToDevice), "subst margins");
    if (steer_on_) ok(cudaMemcpy(d_steer_alpha_, steer_off_v_.data(), (size_t) NL_ * sizeof(float), cudaMemcpyHostToDevice), "steer alpha");
    if (tarkh_rht_on_) {
        const auto* tf = m.experts().tarkh_file();
        ok(cudaMemcpy(d_tarkh_rht_, tf->rht_data(), tf->rht_bytes(), cudaMemcpyHostToDevice), "tarkh RHT table");
        tarkh_rht_dev_.resize((size_t) NL_);
        for (int64_t l = 0; l < NL_; ++l) {
            tarkh_rht_dev_[(size_t) l] = tarkh::TarkhExpertFile::layer_rht_from_base(
                d_tarkh_rht_, l, tf->rot_block(), tf->rht_layer_stride(), (int) N_, (int) d.n_ff_exp);
        }
    }
    {   // the device iota the prefill's position pointers index
        std::vector<int32_t> it((size_t) cells + 64);
        for (size_t i = 0; i < it.size(); ++i) it[i] = (int32_t) i;
        ok(cudaMemcpy(pos_table_, it.data(), it.size() * 4, cudaMemcpyHostToDevice), "position table");
    }
    ec_.init_lists();
    ok(cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking), "stream");
    {   // KURHAH_DS_FETCH_PRIO (default 1): the misses' fetch branch on the highest stream priority (its blocks are scheduled first)
        const char* v = std::getenv("KURHAH_DS_FETCH_PRIO");
        int lo = 0, hi = 0;
        ok(cudaDeviceGetStreamPriorityRange(&lo, &hi), "stream priorities");
        ok(cudaStreamCreateWithPriority(&side_, cudaStreamNonBlocking, !v || std::atoi(v) ? hi : 0), "side stream");
        fetch_ilp_default(true);   // wave 3: the misses' copy with 8 loads in flight per thread (KURHAH_FETCH_ILP=0: off)
    }
    ok(cudaStreamCreateWithFlags(&br_, cudaStreamNonBlocking), "branch stream");
    {   // the capture streams of the conditional nodes' bodies (KURHAH_DS_COND): the fetch's at the fetch branch's priority
        int hi = 0;
        ok(cudaStreamGetPriority(side_, &hi), "side stream priority");
        ok(cudaStreamCreateWithPriority(&cb_side_, cudaStreamNonBlocking, hi), "conditional body stream");
        ok(cudaStreamCreateWithFlags(&cb_main_, cudaStreamNonBlocking), "conditional body stream");
    }
    ok(cudaStreamCreateWithFlags(&pf_, cudaStreamNonBlocking), "prefetch stream");
    ok(cudaStreamCreateWithFlags(&hm_, cudaStreamNonBlocking), "mixes stream");
    ok(cudaEventCreateWithFlags(&ev_hm_fork_, cudaEventDisableTiming), "mixes fork event");
    ok(cudaEventCreateWithFlags(&ev_hm_join_, cudaEventDisableTiming), "mixes join event");
    ok(cudaStreamCreateWithFlags(&pk_, cudaStreamNonBlocking), "prediction stream");
    ok(cudaEventCreateWithFlags(&ev_pf_fork_, cudaEventDisableTiming), "prefetch fork event");
    ok(cudaEventCreateWithFlags(&ev_pf_join_, cudaEventDisableTiming), "prefetch join event");
    ev_pick_.assign((size_t) NL_, nullptr);
    for (cudaEvent_t& ev : ev_pick_) ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "prefetch pick event");
    ok(cudaEventCreateWithFlags(&ev_pred_fork_, cudaEventDisableTiming), "prediction fork event");
    ok(cudaEventCreateWithFlags(&ev_pred_done_, cudaEventDisableTiming), "prediction done event");
    ok(cudaEventCreateWithFlags(&ev_br_fork_, cudaEventDisableTiming), "branch event");
    ok(cudaEventCreateWithFlags(&ev_br_join_, cudaEventDisableTiming), "branch event");
    ok(cudaEventCreateWithFlags(&ev_mid_, cudaEventDisableTiming), "split event");
    ok(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming), "fork event");
    ok(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming), "join event");

    auto mapped = [&](size_t bytes, void** h, void** dv) {
        ok(cudaHostAlloc(h, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "mapped staging");
        std::memset(*h, 0, bytes);
        ok(cudaHostGetDevicePointer(dv, *h, 0), "mapped alias");
        host_allocs_.push_back(*h);
    };
    mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_);
    mapped(16, (void**) &h_pos_, (void**) &m_pos_);
    mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_);
    mapped(64, (void**) &h_dstats_, (void**) &m_dstats_);
    if (miss_on_) mapped((size_t) NL_ * T * 4, (void**) &h_skiplog_, (void**) &m_skiplog_);
    if (n_eng_) mapped((size_t) n_eng_ * T * (size_t) eng_in_ * 4, (void**) &h_eng_, (void**) &m_eng_);
    if (n_eng_ > 16) fail("more Engram tables than ready flags");
    if (n_eng_) mapped(64, (void**) &h_eng_ready_, (void**) &m_eng_ready_);   // per table: the host's "rows are in" flag
    if (!o_.cpu_table.empty()) {   // the count rule's numbers, then the table's entries over them (window.cpp:386-399)
        mapped(32 * 4, (void**) &h_kc_, (void**) &m_kc_);
        for (int t = 0; t < 32; ++t) h_kc_[t] = t <= 2 ? t : (t * o_.cpu_count_rule + 50) / 100;
        for (size_t at = 0; at < o_.cpu_table.size();) {
            const size_t c = o_.cpu_table.find(',', at);
            const std::string e = o_.cpu_table.substr(at, c == std::string::npos ? std::string::npos : c - at);
            const size_t colon = e.find(':');
            if (colon == std::string::npos) fail("cpu_table: entries are n:k");
            const int nn = std::atoi(e.c_str()), kk = std::atoi(e.c_str() + colon + 1);
            if (nn < 0 || nn >= 32 || kk < 0 || kk > nn) fail("cpu_table: 0 <= k <= n < 32");
            h_kc_[nn] = kk;
            at = c == std::string::npos ? o_.cpu_table.size() : c + 1;
        }
    }
    cpu_list_ = cpu_list_dev_;
    if (cpu_on_) {
        mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_);
        mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_);
        mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_);
        mapped(64, (void**) &h_seq_, (void**) &m_seq_);
        mapped(64, (void**) &h_flag_, (void**) &m_flag_);
        mapped(T * K * N * 4, (void**) &h_rows_, (void**) &m_rows_);
        mapped((1 + T * K) * 4, (void**) &h_cpulist_, (void**) &cpu_list_);   // the device's CPU list, read by the host
        if (light_hs_) mapped((size_t) (NL_ + 8) * 4, (void**) &h_nc_, (void**) &m_nc_);   // per layer: the CPU count
        pool_ = std::make_unique<CpuPool>(o.cpu_workers);
        CpuPool::pin_caller();
    }
    ec_.bind(cs_, pool_.get());
    ec_.setup();
    mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_);
    mapped((size_t) ec_.g_.n_layers * T * K * 4, (void**) &h_trace_, (void**) &m_trace_);
    if (o.trace_routing) {   // the routing trace's outputs, layer-major like h_trace_ (kMaxT rows of K entries per layer)
        const size_t n = (size_t) NL_ * T * K;
        mapped(n * 4, (void**) &h_tw_, (void**) &m_tw_);
        mapped(n * 4, (void**) &h_tn_, (void**) &m_tn_);
        mapped(n, (void**) &h_tc_, (void**) &m_tc_);
        if (o.trace_topn > 0) {   // the top-N record: [(l * kMaxT + t) * N + r], see traced_topn_ids()
            const size_t nt = (size_t) NL_ * kMaxT * o.trace_topn;
            mapped(nt * 4, (void**) &h_tki_, (void**) &m_tki_);
            mapped(nt * 4, (void**) &h_tks_, (void**) &m_tks_);
            mapped(nt * 4, (void**) &h_tkp_, (void**) &m_tkp_);
        }
    }
    ec_.init_tables();
    if (is_split()) {
        mapped(T * 4 * N * 4, (void**) &h_xfer_R_, (void**) &m_xfer_R_);
        mapped(T * 4 * 4, (void**) &h_xfer_preF_, (void**) &m_xfer_preF_);
        { ScopedDevice sd0(0); ok(cudaEventCreateWithFlags(&ev_split_done_, cudaEventDisableTiming), "split done event"); }
        gpu1_ = std::make_unique<Gpu1State>();
        gpu1_->ec_ = std::make_unique<ExpertCache>(m.experts(), m.tier(), cache_geometry(m), cache_options(o_, m, 1, split_layer_, NL_));
        ec_.peer_ec_ = gpu1_->ec_.get();
        gpu1_->ec_->peer_ec_ = &ec_;
        ScopedDevice sd1(1);
        SwapGpu1Guard sg(*this);
        Bump count1;
        carve(count1, 1);
        dev_bytes_ = count1.used;
        std::fprintf(stderr, "ds window device block [GPU1] (allocated now, %.1f MiB): conversation state %.1f MiB, miss staging %.1f MiB\n",
                     dev_bytes_ / 1048576.0, state_bytes / 1048576.0, staging_bytes_ / 1048576.0);
        ok(cudaMalloc(&dev_, count1.used), "device state and window buffers gpu1");
        ok(cudaMemset(dev_, 0, count1.used), "device block zero gpu1");
        Bump real1{(uint8_t*) dev_, 0};
        carve(real1, 1);
        if (miss_on_) {
            ok(cudaMemcpy(d_miss_norm_, norm_host_.data(), norm_host_.size() * sizeof(float), cudaMemcpyHostToDevice), "miss skip table gpu1");
            ok(cudaMemset(d_miss_tau_, 0, (size_t) NL_ * sizeof(float)), "miss skip thresholds gpu1");
        }
        if (subst_on_) ok(cudaMemcpy(d_subst_delta_, subst_off_v_.data(), (size_t) NL_ * sizeof(float), cudaMemcpyHostToDevice), "subst margins gpu1");
        if (steer_on_) ok(cudaMemcpy(d_steer_alpha_, steer_off_v_.data(), (size_t) NL_ * sizeof(float), cudaMemcpyHostToDevice), "steer alpha gpu1");
        if (tarkh_rht_on_) {
            const auto* tf = m.experts().tarkh_file();
            ok(cudaMemcpy(d_tarkh_rht_, tf->rht_data(), tf->rht_bytes(), cudaMemcpyHostToDevice), "tarkh RHT table gpu1");
            for (int64_t l = split_layer_; l < NL_; ++l) {
                tarkh_rht_dev_[(size_t) l] = tarkh::TarkhExpertFile::layer_rht_from_base(
                    d_tarkh_rht_, l, tf->rot_block(), tf->rht_layer_stride(), (int) N_, (int) d.n_ff_exp);
            }
        }
        {
            std::vector<int32_t> it((size_t) cells + 64);
            for (size_t i = 0; i < it.size(); ++i) it[i] = (int32_t) i;
            ok(cudaMemcpy(pos_table_, it.data(), it.size() * 4, cudaMemcpyHostToDevice), "position table gpu1");
        }
        cpu_list_ = cpu_on_ ? gpu1_->cpu_list_ : cpu_list_dev_;
        active_ec_->init_lists();
        ok(cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking), "stream gpu1");
        {
            const char* v = std::getenv("KURHAH_DS_FETCH_PRIO");
            int lo = 0, hi = 0;
            ok(cudaDeviceGetStreamPriorityRange(&lo, &hi), "stream priorities gpu1");
            ok(cudaStreamCreateWithPriority(&side_, cudaStreamNonBlocking, !v || std::atoi(v) ? hi : 0), "side stream gpu1");
        }
        ok(cudaStreamCreateWithFlags(&br_, cudaStreamNonBlocking), "branch stream gpu1");
        {
            int hi = 0;
            ok(cudaStreamGetPriority(side_, &hi), "side stream priority gpu1");
            ok(cudaStreamCreateWithPriority(&cb_side_, cudaStreamNonBlocking, hi), "conditional body stream gpu1");
            ok(cudaStreamCreateWithFlags(&cb_main_, cudaStreamNonBlocking), "conditional body stream gpu1");
        }
        ok(cudaStreamCreateWithFlags(&pf_, cudaStreamNonBlocking), "prefetch stream gpu1");
        ok(cudaStreamCreateWithFlags(&hm_, cudaStreamNonBlocking), "mixes stream gpu1");
        ok(cudaEventCreateWithFlags(&ev_hm_fork_, cudaEventDisableTiming), "mixes fork event gpu1");
        ok(cudaEventCreateWithFlags(&ev_hm_join_, cudaEventDisableTiming), "mixes join event gpu1");
        ok(cudaStreamCreateWithFlags(&pk_, cudaStreamNonBlocking), "prediction stream gpu1");
        ok(cudaEventCreateWithFlags(&ev_pf_fork_, cudaEventDisableTiming), "prefetch fork event gpu1");
        ok(cudaEventCreateWithFlags(&ev_pf_join_, cudaEventDisableTiming), "prefetch join event gpu1");
        ev_pick_.assign((size_t) NL_, nullptr);
        for (cudaEvent_t& ev : ev_pick_) ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "prefetch pick event gpu1");
        ok(cudaEventCreateWithFlags(&ev_pred_fork_, cudaEventDisableTiming), "prediction fork event gpu1");
        ok(cudaEventCreateWithFlags(&ev_pred_done_, cudaEventDisableTiming), "prediction done event gpu1");
        ok(cudaEventCreateWithFlags(&ev_br_fork_, cudaEventDisableTiming), "branch event gpu1");
        ok(cudaEventCreateWithFlags(&ev_br_join_, cudaEventDisableTiming), "branch event gpu1");
        ok(cudaEventCreateWithFlags(&ev_mid_, cudaEventDisableTiming), "split event gpu1");
        ok(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming), "fork event gpu1");
        ok(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming), "join event gpu1");
        active_ec_->bind(cs_, pool_.get());
        active_ec_->setup();
        active_ec_->init_tables();
    }
    if (n_eng_) {
        emeta_ = ds::ds_engram_meta(m.gguf(), m.engram_file());
        ereader_ = std::make_unique<ds::DsEngramReader>(emeta_, o.eng_direct ? ds::DsEngramReader::Mode::Direct : ds::DsEngramReader::Mode::Mmap,
                                                         o.eng_threads);
        std::fprintf(stderr, "ds engram reader: mode=%s direct=%d layers=%d cols=%d row_bytes=%zu threads=%d\n",
                     o.eng_direct ? "Direct" : "Mmap", (int) ereader_->direct(), (int) emeta_.n_layers(), (int) emeta_.n_cols(),
                     (size_t) emeta_.row_bytes, o.eng_threads);
    }
    reset();
    record(1);
    // the reserve (vram_budget.h): window sizes 2..stage_rows at the measured size of the first, the prompt path
    const uint64_t pk_b = o.prompt_path ? ds_prompt_kernels_bytes(o.fast_prompt) : 0;
    ec_.plan_runtime(o.stage_rows - 1, 0, 0, pk_b);
    if (gpu1_) gpu1_->ec_->plan_runtime(o.stage_rows - 1, 0, 0, pk_b);
    if (!o.profile.empty()) {
        ec_.fill_cache();
        if (gpu1_) gpu1_->ec_->fill_cache();
    }
    ec_.start();
    if (gpu1_) gpu1_->ec_->start();
}

void DsWindow::swap_gpu1() {
    auto& g = *gpu1_;
    std::swap(dev_, g.dev_);
    std::swap(dev_bytes_, g.dev_bytes_);
    std::swap(cs_, g.cs_); std::swap(side_, g.side_); std::swap(br_, g.br_); std::swap(pf_, g.pf_);
    std::swap(pk_, g.pk_); std::swap(cb_side_, g.cb_side_); std::swap(cb_main_, g.cb_main_); std::swap(hm_, g.hm_);
    std::swap(ev_hm_fork_, g.ev_hm_fork_); std::swap(ev_hm_join_, g.ev_hm_join_);
    std::swap(ev_br_fork_, g.ev_br_fork_); std::swap(ev_br_join_, g.ev_br_join_);
    std::swap(ev_fork_, g.ev_fork_); std::swap(ev_join_, g.ev_join_);
    std::swap(ev_pf_fork_, g.ev_pf_fork_); std::swap(ev_pf_join_, g.ev_pf_join_);
    std::swap(ev_pred_fork_, g.ev_pred_fork_); std::swap(ev_pred_done_, g.ev_pred_done_);
    std::swap(ev_mid_, g.ev_mid_);
    ev_pick_.swap(g.ev_pick_);
    for (int i = 0; i < 9; ++i) {
        std::swap(graph_[i], g.graph_[i]);
        std::swap(exec_[i], g.exec_[i]);
        std::swap(graph_nodes_[i], g.graph_nodes_[i]);
    }
    std::swap(tok_, g.tok_); std::swap(pos_dev_, g.pos_dev_); std::swap(ids_, g.ids_);
    std::swap(plan_, g.plan_); std::swap(plan2_, g.plan2_); std::swap(plan2b_, g.plan2b_); std::swap(half_, g.half_);
    std::swap(cpu_list_dev_, g.cpu_list_dev_); std::swap(cpu_list_, g.cpu_list_); std::swap(nc_dev_, g.nc_dev_);
    std::swap(samp_out_, g.samp_out_); std::swap(hist_dev_, g.hist_dev_); std::swap(pos_table_, g.pos_table_);
    std::swap(d_dstats_, g.d_dstats_); std::swap(d_tcls_, g.d_tcls_);
    std::swap(d_miss_norm_, g.d_miss_norm_); std::swap(d_miss_tau_, g.d_miss_tau_); std::swap(d_wc_, g.d_wc_);
    std::swap(d_skip_, g.d_skip_); std::swap(d_subst_delta_, g.d_subst_delta_); std::swap(d_steer_alpha_, g.d_steer_alpha_);
    std::swap(tarkh_xq_, g.tarkh_xq_); std::swap(tarkh_xs_, g.tarkh_xs_); std::swap(d_tarkh_rht_, g.d_tarkh_rht_);
    std::swap(R_, g.R_); std::swap(x_, g.x_); std::swap(xn_, g.xn_); std::swap(bo_, g.bo_);
    std::swap(pre_a_, g.pre_a_); std::swap(post_a_, g.post_a_); std::swap(comb_a_, g.comb_a_);
    std::swap(pre_f_, g.pre_f_); std::swap(post_f_, g.post_f_); std::swap(comb_f_, g.comb_f_);
    std::swap(head_logits_, g.head_logits_);
    std::swap(qa_, g.qa_); std::swap(qr_, g.qr_); std::swap(q_, g.q_);
    std::swap(kvraw_, g.kvraw_); std::swap(ckv_, g.ckv_); std::swap(cgate_, g.cgate_);
    std::swap(iq_, g.iq_); std::swap(iw_, g.iw_); std::swap(att_, g.att_); std::swap(att_split_, g.att_split_);
    std::swap(oa_p_, g.oa_p_); std::swap(oa_, g.oa_); std::swap(gate_s_, g.gate_s_); std::swap(up_s_, g.up_s_);
    std::swap(logits_, g.logits_); std::swap(w_, g.w_); std::swap(shared_, g.shared_); std::swap(parts_, g.parts_);
    std::swap(cur_, g.cur_);
    for (int i = 0; i < 5; ++i) { std::swap(qsl_[i], g.qsl_[i]); std::swap(qnat_[i], g.qnat_[i]); }
    std::swap(nat_xq_, g.nat_xq_); std::swap(hit_scratch_, g.hit_scratch_); std::swap(hc_scratch_, g.hc_scratch_);
    std::swap(head_scratch_, g.head_scratch_); std::swap(eng_scratch_, g.eng_scratch_);
    std::swap(staging_, g.staging_);
    std::swap(sc_, g.sc_);
    active_ec_ = (active_ec_ == &ec_) ? g.ec_.get() : &ec_;
}

void DsWindow::adapt() {
    ec_.adapt(h_trace_, traced_rows_, h_skiplog_);
    if (gpu1_) gpu1_->ec_->adapt(h_trace_, traced_rows_, h_skiplog_);
}

DsWindow::~DsWindow() {
    if (eng_pending_ && ereader_) ereader_->wait(eraw_.data());   // the reader's threads write into eraw_
    if (gpu1_) {
        ec_.peer_ec_ = nullptr;
        gpu1_->ec_->quiesce();
        ScopedDevice sd1(1);
        cudaDeviceSynchronize();
        for (auto& e : gpu1_->exec_) if (e) cudaGraphExecDestroy(e);
        for (auto& g : gpu1_->graph_) if (g) cudaGraphDestroy(g);
        for (cudaStream_t c : {gpu1_->cs_, gpu1_->side_, gpu1_->br_, gpu1_->pf_, gpu1_->pk_, gpu1_->cb_side_, gpu1_->cb_main_, gpu1_->hm_})
            if (c) cudaStreamDestroy(c);
        for (cudaEvent_t e : {gpu1_->ev_hm_fork_, gpu1_->ev_hm_join_, gpu1_->ev_br_fork_, gpu1_->ev_br_join_, gpu1_->ev_fork_,
                              gpu1_->ev_join_, gpu1_->ev_pf_fork_, gpu1_->ev_pf_join_, gpu1_->ev_pred_fork_, gpu1_->ev_pred_done_, gpu1_->ev_mid_})
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : gpu1_->ev_pick_) if (e) cudaEventDestroy(e);
        if (gpu1_->dev_) cudaFree(gpu1_->dev_);
        if (feat_) { cudaFree(feat_); feat_ = nullptr; }
        gpu1_->ec_.reset();
    }
    ec_.quiesce();
    { ScopedDevice sd0(0);
    cudaDeviceSynchronize();
    if (ev_split_done_) cudaEventDestroy(ev_split_done_);
    for (auto& e : exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& g : graph_) if (g) cudaGraphDestroy(g);
    for (cudaStream_t c : {cs_, side_, br_, pf_, pk_, cb_side_, cb_main_, hm_}) if (c) cudaStreamDestroy(c);
    for (cudaEvent_t e : {ev_hm_fork_, ev_hm_join_, ev_br_fork_, ev_br_join_, ev_fork_, ev_join_, ev_mid_}) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : {ev_pf_fork_, ev_pf_join_, ev_pred_fork_, ev_pred_done_}) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ev_pick_) if (e) cudaEventDestroy(e);
    if (dev_) cudaFree(dev_);
    if (feat_) cudaFree(feat_); }
    for (void* h : host_allocs_) cudaFreeHost(h);
    if (tap_arena_) cudaFreeHost(tap_arena_);
}

unsigned DsWindow::dstats(int i) const {
    if (!dstats_dev()) return ((volatile unsigned*) h_dstats_)[i];
    unsigned v0[4] = {}, v1[4] = {};
    { ScopedDevice sd0(0); ok(cudaMemcpy(v0, d_dstats_, sizeof(v0), cudaMemcpyDeviceToHost), "device stats gpu0"); }
    if (gpu1_) { ScopedDevice sd1(1); ok(cudaMemcpy(v1, gpu1_->d_dstats_, sizeof(v1), cudaMemcpyDeviceToHost), "device stats gpu1"); }
    return v0[i] + v1[i];
}

void DsWindow::ensure_context(int64_t cells) {
    if (cells > o_.max_cells) fail("the context does not fit");
}

void DsWindow::set_tail_skip(int rank) {
    if (rank != 0) throw std::runtime_error("tail_skip: not available for DeepSeek");
}

void DsWindow::reset() {
    { ScopedDevice sd0(0); ok(cudaStreamSynchronize(cs_), "reset: last window"); }
    if (gpu1_) { ScopedDevice sd1(1); ok(cudaStreamSynchronize(gpu1_->cs_), "reset: last window gpu1"); }
    for (int64_t l = 0; l < NL_; ++l) {
        ScopedDevice sd(m_.layer_dev(l));
        ok(cudaMemset(ring_[(size_t) l], 0, (size_t) ds::kRing * ag_.win_row_bytes()), "ring reset");
    }
    for (int64_t l = 0; l < NL_; ++l) {
        if (comp_idx_[(size_t) l] < 0) continue;
        ScopedDevice sd(m_.layer_dev(l));
        auto& c = comp_[(size_t) comp_idx_[(size_t) l]];
        ok(cudaMemset(c.rows, 0, (size_t) c.n_rows_cap * ag_.comp_row_bytes()), "compressed rows reset");
        if (c.st_kv) {
            ok(cudaMemset(c.st_kv, 0, (size_t) ds::kStateSlots * D_ * 4), "compressor state reset");
            ok(cudaMemset(c.st_gate, 0, (size_t) ds::kStateSlots * D_ * 4), "compressor state reset");
        }
    }
    { ScopedDevice sd0(0); ok(cudaDeviceSynchronize(), "reset gpu0"); }
    if (gpu1_) { ScopedDevice sd1(1); ok(cudaDeviceSynchronize(), "reset gpu1"); }
    pos_ = 0;
    toks_.clear();
    ec_.new_request();
    if (gpu1_) gpu1_->ec_->new_request();
    if (eng_pending_ && ereader_) {   // an Engram read of the previous conversation is dropped
        std::vector<uint8_t> sink(eraw_.size());
        ereader_->wait(sink.data());
    }
    eng_pending_ = false;
}

namespace {
void ds_state_regions(int64_t pos, const std::vector<uint16_t*>& ring, const std::vector<ds::CompCache>& comp, uint64_t win_row,
                      uint64_t comp_row, int64_t D, std::vector<StateRegion>& r) {
    for (auto p : ring) r.push_back({p, (uint64_t) ds::kRing * win_row});
    for (const auto& c : comp) {
        const int64_t rows = std::min<int64_t>(c.n_rows_cap, pos / c.ratio + 2);
        r.push_back({c.rows, (uint64_t) rows * comp_row});
        if (c.st_kv) {
            r.push_back({c.st_kv, (uint64_t) ds::kStateSlots * D * 4});
            r.push_back({c.st_gate, (uint64_t) ds::kStateSlots * D * 4});
        }
    }
}
}  // namespace

void DsWindow::save_state(StatePart& p) {
    ok(cudaDeviceSynchronize(), "save state");
    p.name = "ds";
    p.host.clear();
    StateWriter w{p.host};
    w.put(pos_);
    std::vector<StateRegion> r;
    ds_state_regions(pos_, ring_, comp_, ag_.win_row_bytes(), ag_.comp_row_bytes(), D_, r);
    state_pull(r, p);
}

void DsWindow::load_state(const StatePart& p, int64_t pos, const std::vector<int32_t>& tokens) {
    if (pos < 0 || pos > o_.max_cells || (int64_t) tokens.size() != pos) fail("load state: position out of range");
    reset();
    StateReader rd{p.host};
    if (rd.get<int64_t>() != pos) fail("load state: the window's position differs from the file's");
    std::vector<StateRegion> r;
    ds_state_regions(pos, ring_, comp_, ag_.win_row_bytes(), ag_.comp_row_bytes(), D_, r);
    state_push(r, p);
    set_position(pos);
    note_tokens(0, tokens.data(), pos);
}

// The copy goes to page-locked memory (a copy into pageable memory would wait for the stream, whose combine may be waiting
// for the host's flag); window() moves the bytes into Tap::data after its synchronization.
void DsWindow::enable_taps(bool on) {
    if (on && !tap_arena_) {
        tap_arena_floats_ = (size_t) 48 << 20;
        ok(cudaMallocHost((void**) &tap_arena_, tap_arena_floats_ * 4), "tap arena");
    }
    taps_on_ = on;
}

void DsWindow::tap(const char* name, int l, const float* dev, int rows, int width) {
    Tap t;
    t.name = name; t.layer = l; t.rows = rows; t.width = width;
    if (tap_used_ + (size_t) rows * width > tap_arena_floats_) fail("tap arena full");
    float* p = tap_arena_ + tap_used_;
    tap_used_ += (size_t) rows * width;
    ok(cudaMemcpyAsync(p, dev, (size_t) rows * width * 4, cudaMemcpyDeviceToHost, cs_), "tap");
    tap_pinned_.push_back(p);
    taps_.push_back(std::move(t));
}

void DsWindow::note_tokens(int64_t pos0, const int32_t* tokens, int64_t n) {
    if ((int64_t) toks_.size() < pos0 + n) toks_.resize((size_t) (pos0 + n));
    for (int64_t i = 0; i < n; ++i) toks_[(size_t) (pos0 + i)] = tokens[i];
}

// The Engram rows of a window, in two halves. engram_plan() works out the row ids of every Engram table for the window's T
// tokens (or keeps the read prefetch_next() put in flight for a single token: its ids are the same). engram_fetch(e) reads
// table e's rows and dequantizes them into the mapped buffer; window() runs it on a host thread while the graph runs, and the
// graph's layer e waits for the flag the host sets after it (ds_engram_wait). The bytes and the floats are the same as before.
bool DsWindow::engram_plan(int T, const int32_t* tokens) {
    if (!n_eng_) return false;
    const int cols = emeta_.n_cols(), n_prev = emeta_.n_prev();
    bool pending = false;
    if (eng_pending_) {
        pending = eng_pending_pos_ == pos_ && eng_pending_T_ == T && eng_pending_toks_.size() >= (size_t) T &&
                  std::equal(tokens, tokens + T, eng_pending_toks_.begin());
        if (!pending) {   // a read of another token: dropped (its rows are read again below)
            std::vector<uint8_t> sink(eraw_.size());
            ereader_->wait(sink.data());
            eng_pending_ = false;
        }
    }
    if (pending) return true;   // erows_ (every table) and the first table's read were set up by prefetch_next()
    erows_.assign((size_t) n_eng_ * T * cols, 0);
    for (int t = 0; t < T; ++t) {
        const int64_t p = pos_ + t;
        int32_t hist[8] = {};
        for (int s = 1; s <= n_prev; ++s) {   // hist[n_prev - s] = the token at p - s
            const int64_t q = p - s;
            if (q < 0) continue;
            hist[n_prev - s] = q >= pos_ ? tokens[q - pos_] : (q < (int64_t) toks_.size() ? toks_[(size_t) q] : 0);
        }
        for (int e = 0; e < n_eng_; ++e) ds::ds_engram_row_ids(emeta_, e, tokens[t], hist, p, erows_.data() + ((size_t) e * T + t) * cols);
    }
    eraw_.resize(erows_.size() * emeta_.row_bytes);
    return false;
}

void DsWindow::engram_fetch(int T, int e, bool pending) {
    const auto t0 = std::chrono::steady_clock::now();
    const int cols = emeta_.n_cols();
    const size_t rb = emeta_.row_bytes, span = (size_t) T * cols;   // rows of table e: [t][c]
    if (pending) {   // the read prefetch_next() submitted (table 0, one token)
        ereader_->wait(eraw_.data());
        eng_pending_ = false;
    } else {
        ereader_->submit(erows_.data() + (size_t) e * span, (int) span);
        ereader_->wait(eraw_.data() + (size_t) e * span * rb);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < cols; ++c)
            ds::ds_engram_dequant_row(emeta_, eraw_.data() + ((size_t) e * span + (size_t) t * cols + c) * rb,
                                      h_eng_ + ((size_t) e * kMaxT + t) * eng_in_ + (size_t) c * emeta_.head_dim);
    const auto t2 = std::chrono::steady_clock::now();
    const double dt_all = std::chrono::duration<double, std::milli>(t2 - t0).count();
    const double dt_io  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    static int slow_logged = 0;
    if (dt_all > 15.0 && slow_logged < 8) {
        ++slow_logged;
        std::fprintf(stderr, "ds engram slow #%d: e=%d T=%d pend=%d direct=%d io=%.2fms deq=%.2fms tot=%.2fms\n",
                     slow_logged, e, T, (int) pending, (int) ereader_->direct(), dt_io, dt_all - dt_io, dt_all);
    }
    eng_ms_total += dt_all;
}

// The prompt path's synchronous form: every table's rows before it returns (the graph's wait is not involved).
void DsWindow::engram_rows(int T, const int32_t* tokens) {
    if (!n_eng_) return;
    const bool pend = engram_plan(T, tokens);
    for (int e = 0; e < n_eng_; ++e) engram_fetch(T, e, pend && e == 0);
}

void DsWindow::engram_bulk(int64_t pos0, int64_t n, std::vector<float>& out, int layer) {
    if (!n_eng_ || n <= 0) return;
    if (eng_pending_) {   // a read issued at sampling time: the reader takes one submission at a time
        std::vector<uint8_t> sink(eraw_.size());
        ereader_->wait(sink.data());
        eng_pending_ = false;
    }
    const int cols = emeta_.n_cols(), n_prev = emeta_.n_prev();
    const int e_lo = layer < 0 ? 0 : layer, e_n = layer < 0 ? n_eng_ : 1;
    out.assign((size_t) e_n * (size_t) n * (size_t) eng_in_, 0.f);
    // The prompt's rows (2026-10-29): each distinct row read once per submission of 8192 tokens (a document repeats many n-grams), by a
    // reader of its own with a deep queue (KURHAH_DS_ENG_BULK_THREADS, default 48 synchronous O_DIRECT preads in flight: the NVMe's
    // random-read rate, where the window's 8 threads left a prompt of 8K tokens waiting ~6 s on layer 1's rows). The same rows, the
    // same dequantization: the floats are unchanged.
    if (!ereader_bulk_) {
        const char* v = std::getenv("KURHAH_DS_ENG_BULK_THREADS");
        ereader_bulk_ = std::make_unique<ds::DsEngramReader>(emeta_, ereader_->mode(), v ? std::max(1, std::atoi(v)) : 48);
    }
    const int64_t kBatch = 8192;   // tokens per submission
    std::vector<int32_t> rows, uniq, at;
    std::vector<uint8_t> raw;
    for (int64_t b0 = 0; b0 < n; b0 += kBatch) {
        const int64_t nb = std::min(kBatch, n - b0);
        rows.assign((size_t) e_n * nb * cols, 0);   // [e][t][c]
        for (int64_t t = 0; t < nb; ++t) {
            const int64_t p = pos0 + b0 + t;
            int32_t hist[8] = {};
            for (int s = 1; s <= n_prev; ++s) {
                const int64_t q = p - s;
                if (q >= 0 && q < (int64_t) toks_.size()) hist[n_prev - s] = toks_[(size_t) q];
            }
            for (int e = 0; e < e_n; ++e)
                ds::ds_engram_row_ids(emeta_, e_lo + e, toks_[(size_t) p], hist, p, rows.data() + ((size_t) e * nb + t) * cols);
        }
        uniq = rows;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        at.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) at[i] = (int32_t) (std::lower_bound(uniq.begin(), uniq.end(), rows[i]) - uniq.begin());
        raw.resize(uniq.size() * emeta_.row_bytes);
        ereader_bulk_->submit(uniq.data(), (int) uniq.size());
        ereader_bulk_->wait(raw.data());
        const int nth = 6;
        std::vector<std::thread> th;
        for (int k = 0; k < nth; ++k)
            th.emplace_back([&, k] {
                for (int64_t i = k; i < (int64_t) e_n * nb; i += nth) {
                    const int e = (int) (i / nb);
                    const int64_t t = i % nb;
                    for (int c = 0; c < cols; ++c)
                        ds::ds_engram_dequant_row(emeta_, raw.data() + (size_t) at[((size_t) e * nb + t) * cols + c] * emeta_.row_bytes,
                                                  out.data() + ((size_t) e * n + (size_t) (b0 + t)) * eng_in_ + (size_t) c * emeta_.head_dim);
                }
            });
        for (auto& x : th) x.join();
    }
}

void DsWindow::prefetch_next(int32_t token) {
    if (!n_eng_ || eng_pending_ || token < 0 || token >= V_) return;
    const int cols = emeta_.n_cols(), n_prev = emeta_.n_prev();
    const int64_t p = pos_;
    int32_t hist[8] = {};
    for (int s = 1; s <= n_prev; ++s) {
        const int64_t q = p - s;
        if (q >= 0 && q < (int64_t) toks_.size()) hist[n_prev - s] = toks_[(size_t) q];
    }
    erows_.assign((size_t) n_eng_ * cols, 0);
    for (int e = 0; e < n_eng_; ++e) ds::ds_engram_row_ids(emeta_, e, token, hist, p, erows_.data() + (size_t) e * cols);
    eraw_.resize(erows_.size() * emeta_.row_bytes);
    ereader_->submit(erows_.data(), cols);   // table 0 only: the later tables are read by window(), once the graph runs
    eng_pending_ = true;
    eng_pending_pos_ = p;
    eng_pending_T_ = 1;
    eng_pending_toks_.assign(1, token);
}

// ---------------------------------------------------------------------------------------------------------------------
// One window of T rows. Called under stream capture (capture = true) or live (taps).
void DsWindow::layers(int T, bool capture) {
    if (!is_split()) {
        layers_part(T, capture, 0, (int) NL_, true, true);
        return;
    }
    {
        ScopedDevice sd0(0);
        layers_part(T, capture, 0, split_layer_, true, false);
        ok(cudaMemcpyAsync(h_xfer_R_, R_, (size_t) T * 4 * (size_t) N_ * 4, cudaMemcpyDeviceToHost, cs_), "live split R d2h");
        ok(cudaMemcpyAsync(h_xfer_preF_, pre_f_, (size_t) T * 4 * 4, cudaMemcpyDeviceToHost, cs_), "live split preF d2h");
        ok(cudaEventRecord(ev_split_done_, cs_), "live split event");
    }
    {
        ScopedDevice sd1(1);
        SwapGpu1Guard sg(*this);
        ok(cudaStreamWaitEvent(cs_, ev_split_done_, 0), "live split wait");
        ds::ds_copy_i32_from_mapped(pos_dev_, m_pos_, 1, cs_);
        ok(cudaMemcpyAsync(R_, h_xfer_R_, (size_t) T * 4 * (size_t) N_ * 4, cudaMemcpyHostToDevice, cs_), "live split R h2d");
        ok(cudaMemcpyAsync(pre_f_, h_xfer_preF_, (size_t) T * 4 * 4, cudaMemcpyHostToDevice, cs_), "live split preF h2d");
        layers_part(T, capture, split_layer_, (int) NL_, false, true);
    }
}

void DsWindow::layers_part(int T, bool capture, int l_begin, int l_end, bool do_embed, bool do_head) {
    const DsDesc& d = d_;
    const DsModel& m = m_;
    cudaStream_t cs = cs_;
    const int n = T;
    const int64_t N = N_;
    auto tp = [&](const char* nm, int l, const float* p, int rows, int width) {
        if (!capture && taps_on_) tap(nm, l, p, rows, width);
    };
    fuse_ = capture && ds::ds_fuse_on();   // the live path (taps, injections) keeps the separate kernels: the same bits
    if (do_embed) {
        ds::ds_copy_i32_from_mapped(tok_, m_tok_, T, cs);
        ds::ds_copy_i32_from_mapped(pos_dev_, m_pos_, 1, cs);
        // hc_init: the embedding on the 4 streams (token_embd Q8_0 or Q5_K)
        if (m.embed_type() == 14) ds::ds_nat_embed_q6_k(m.embed_table(), tok_, T, (int) N, (int) V_, R_, cs);
        else if (m.embed_type() == 13) ds::ds_nat_embed_q5_k(m.embed_table(), tok_, T, (int) N, (int) V_, R_, cs);
        else if (m.embed_type() == 12) ds::ds_nat_embed_q4_k(m.embed_table(), tok_, T, (int) N, (int) V_, R_, cs);
        else ds::ds_embed_q8_0(m.embed_table(), tok_, T, (int) N, (int) V_, R_, cs);
        tp("hc_init", -1, R_, T, (int) (4 * N));
    }
    for (int l = l_begin; l < l_end; ++l) {
        const DsLayerT& L = m.layer(l);
        const DsLayer& Dl = d.layer[(size_t) l];
        auto inject = [&](const std::vector<const float*>& v, float* dst, int64_t count) {   // layer-local checks (set_inject)
            if (!capture && inj_ && (size_t) l < v.size() && v[(size_t) l])
                ok(cudaMemcpyAsync(dst, v[(size_t) l], (size_t) count * 4, cudaMemcpyHostToDevice, cs), "inject");
        };
        if (inj_) inject(inj_->r_entry, R_, (int64_t) T * 4 * N);
        if (Dl.engram >= 0) {
            ds::ds_engram_wait(m_eng_ready_ + Dl.engram, 1, cs);   // the table's rows are in the mapped buffer (window())
            ds::DsEngramLayerW ew{L.engram_kv.data, (const float*) L.engram_gate.data, L.engram_kv.type};
            ds::ds_engram_apply(R_, m_eng_ + (size_t) Dl.engram * kMaxT * eng_in_, ew, (int) N, (int) eng_in_, n, d.eps_rms, eng_scratch_, cs, nullptr, nullptr, nullptr, true);
            tp("engram_out", l, R_, T, (int) (4 * N));
        }
        for (size_t k = 0; k < feat_layers_.size(); ++k)   // DSpark target features: the layer input's stream mean
            if (feat_layers_[k] == l)
                ds_hc_mean_strided(R_, feat_ + k * N, (int) N, n, (int64_t) feat_layers_.size() * N, cs);
        // ---- the attention half
        ds::DsHcWeights ha{(const float*) L.hc_attn_fn.data, (const float*) L.hc_attn_scale.data, (const float*) L.hc_attn_base.data};
        // the mHC mixes of this half are read only by the next half's entry (pre) and this half's hc_post (post, comb): with
        // hc_branch (KURHAH_DS_HC_BRANCH, recorded windows) they run on their own stream beside the attention / the FFN, off
        // the path router -> plan -> fetch, and join before the hc_post that rewrites R. The same kernels: the same bits.
        const bool hcb = capture && hc_branch_env();
        if (hcb) {
            ok(cudaEventRecord(ev_hm_fork_, cs), "mixes fork");
            ok(cudaStreamWaitEvent(hm_, ev_hm_fork_, 0), "mixes fork wait");
        }
        ds::ds_hc_mixes(R_, ha, hcp_, (int) N, n, pre_a_, post_a_, comb_a_, hc_scratch_, hcb ? hm_ : cs);
        if (hcb) ok(cudaEventRecord(ev_hm_join_, hm_), "mixes join");
        for (int i = 0; i < 5; ++i) qnat_src_[i] = nullptr;
        if (fuse_ && L.q_a.type != 14) {   // hc_pre (or stream 0), attn_norm and q_a's q8_1 of xn in one kernel
            ds::ds_fused_rms_q8(l == 0 ? 2 : 1, R_, pre_f_, x_, xn_, (int) N, n, d.eps_rms, (const float*) L.attn_norm.data, qnat_[0], cs);
            qnat_src_[0] = xn_;
            qnat_n_[0] = (int) N;
        } else {
            if (l == 0) ds::ds_hc_stream0(R_, x_, (int) N, n, cs);
            else ds::ds_hc_pre(R_, pre_f_, x_, (int) N, n, cs);   // the previous layer's FFN pre-mix (single-pass mHC)
            tp("hc_attn_pre", l, x_, T, (int) N);
            if (inj_) inject(inj_->x_attn, x_, (int64_t) T * N);
            ds::ds_rms_norm(x_, xn_, (int) N, n, d.eps_rms, (const float*) L.attn_norm.data, 0, cs);
        }
        tp("attn_norm", l, xn_, T, (int) N);
        attention(l, T, capture);
        tp("attn_out", l, bo_, T, (int) N);
        if (hcb) ok(cudaStreamWaitEvent(cs, ev_hm_join_, 0), "mixes join wait");
        ds::ds_hc_post(bo_, R_, R_, post_a_, comb_a_, (int) N, n, cs);
        tp("hc_attn_post", l, R_, T, (int) (4 * N));
        if (inj_) inject(inj_->r_mid, R_, (int64_t) T * 4 * N);
        // ---- the FFN half
        ds::DsHcWeights hf{(const float*) L.hc_ffn_fn.data, (const float*) L.hc_ffn_scale.data, (const float*) L.hc_ffn_base.data};
        if (hcb) {
            ok(cudaEventRecord(ev_hm_fork_, cs), "mixes fork");
            ok(cudaStreamWaitEvent(hm_, ev_hm_fork_, 0), "mixes fork wait");
        }
        ds::ds_hc_mixes(R_, hf, hcp_, (int) N, n, pre_f_, post_f_, comb_f_, hc_scratch_, hcb ? hm_ : cs);
        if (hcb) ok(cudaEventRecord(ev_hm_join_, hm_), "mixes join");
        // KURHAH_DS_FUSE_SHQ=1: the shared expert's q8_1 in the FFN entry's kernel too (off by default: it sits on the path
        // router -> plan -> fetch, -1.2 % end to end in the exact profile); default: on its branch as before
        static const bool fuse_shq = [] { const char* v = std::getenv("KURHAH_DS_FUSE_SHQ"); return v && std::atoi(v) != 0; }();
        shexp_q_ready_ = fuse_ && fuse_shq && L.shexp_gate.type != 14;
        if (fuse_) {   // hc_pre, ffn_norm (and the shared expert's q8_1 of xn into qnat_[0]) in one kernel
            ds::ds_fused_rms_q8(1, R_, pre_a_, x_, xn_, (int) N, n, d.eps_rms, (const float*) L.ffn_norm.data,
                                shexp_q_ready_ ? qnat_[0] : nullptr, cs);
        } else {
            ds::ds_hc_pre(R_, pre_a_, x_, (int) N, n, cs);   // this layer's attention pre-mix applied to the post-attention streams
            tp("hc_ffn_pre", l, x_, T, (int) N);
            ds::ds_rms_norm(x_, xn_, (int) N, n, d.eps_rms, (const float*) L.ffn_norm.data, 0, cs);
        }
        tp("ffn_norm", l, xn_, T, (int) N);
        ffn(l, T, capture, l_begin, l_end);
        tp("ffn_out", l, bo_, T, (int) N);
        if (hcb) ok(cudaStreamWaitEvent(cs, ev_hm_join_, 0), "mixes join wait");
        ds::ds_hc_post(bo_, R_, R_, post_f_, comb_f_, (int) N, n, cs);
        tp("l_out", l, R_, T, (int) (4 * N));
    }
    if (do_head) {
        // the head: the non-fused collapse with the last FFN's pre-mix, result norm, Q6_K output, the greedy pick
        ds::DsHeadW hw{(const float*) m.output_norm().data, m.head().data, (uint32_t) m.head().type};
        const bool dbg = !capture && taps_on_;
        ds::ds_head(R_, pre_f_, hw, (int) N, (int) V_, n, d.eps_rms, head_logits_, m_out_, head_scratch_, cs, dbg ? xn_ : nullptr, dbg ? x_ : nullptr, true);
        tp("hc_out", -1, x_, T, (int) N);
        tp("result_norm", -1, xn_, T, (int) N);
        tp("result_output", -1, head_logits_, T, (int) V_);
    }
}

// One layer's attention (deepseek41.cpp build_attention41). xn_ = attn_norm(hc_pre) on entry, bo_ = attn_output_b(...) on exit.
void DsWindow::attention(int l, int T, bool capture) {
    const DsDesc& d = d_;
    const DsLayerT& L = m_.layer(l);
    const DsLayer& Dl = d.layer[(size_t) l];
    cudaStream_t cs = cs_;
    const int n = T;
    const int N = (int) N_, Q = (int) Q_, H = (int) H_, D = (int) D_, IH = (int) IH_, G = (int) G_, OL = (int) OL_, GIN = (int) GIN_;
    const ds::Rope& rope = Dl.ratio ? rope1_ : rope0_;
    auto tp = [&](const char* nm, const float* p, int rows, int width) {
        if (!capture && taps_on_) tap(nm, l, p, rows, width);
    };
    // q8_1 of an activation for the matrix's own MMVQ (Q6_K: the reference's, ds_mmvq.h; others: native_mmvq)
    auto quant = [&](const DTensor& w, int slot, const float* x, int n_in, int cols) {
        if (w.type == 14) {
            ds::ds_quantize_q8_1(x, qsl_[slot], n_in, cols, cs);
            return;
        }
        // fused path: the slot already holds the native q8_1 of these rows (the same quantizer: the same bytes)
        if (fuse_ && qnat_src_[slot] == x && qnat_n_[slot] == n_in) return;
        ds::ds_nat_quantize_q8_1(x, qnat_[slot], n_in, cols, cs);
        qnat_src_[slot] = x;
        qnat_n_[slot] = n_in;
    };
    auto mmv = [&](const DTensor& w, int slot, int n_in, int n_out, float* y, int cols) {
        if (w.type == 14) ds::ds_q6k_mmvq_mc(w.data, qsl_[slot], y, n_in, n_out, cols, cs);
        else ds::ds_nat_mmvq(w.type, w.data, qnat_[slot], y, n_in, n_out, cols, cs);
    };
    // a compressor / indexer projection: BF16 as shipped by DeepSeek, or quantized (its own q8_1 of x, the matrix's MMVQ)
    auto proj = [&](const DTensor& w, int slot, const float* x, int n_in, int n_out, float* y) {
        if (w.type == 30) {
            ds::gemv_bf16((const uint16_t*) w.data, x, y, n_in, n_out, n, cs);
            return;
        }
        quant(w, slot, x, n_in, n);
        mmv(w, slot, n_in, n_out, y, n);
    };
    // q_a and kv read the same q8_1 of xn_: one quantization and, for the same native type, one launch (ds_nat_mmvq_multi,
    // bitwise the two separate products)
    const bool qkv_fused = L.q_a.type == L.kv.type && L.q_a.type != 14 && ds::ds_dense_gemv_new();   // KURHAH_DENSE_GEMV=old: the separate calls
    quant(L.q_a, 0, xn_, N, n);
    if (qkv_fused) {
        const ds::DsNatSeg seg[2] = {{L.q_a.data, qnat_[0], qa_, Q}, {L.kv.data, qnat_[0], kvraw_, D}};
        ds::ds_nat_mmvq_multi(L.q_a.type, N, seg, 2, n, cs);
    } else {
        mmv(L.q_a, 0, N, Q, qa_, n);
    }
    if (fuse_ && L.q_b.type != 14) {   // q_a_norm and q_b's q8_1 of qr in one kernel
        ds::ds_fused_rms_q8(0, nullptr, nullptr, qa_, qr_, Q, n, d.eps_rms, (const float*) L.q_a_norm.data, qnat_[1], cs);
        qnat_src_[1] = qr_;
        qnat_n_[1] = Q;
    } else {
        ds::ds_rms_norm(qa_, qr_, Q, n, d.eps_rms, (const float*) L.q_a_norm.data, 0, cs);
    }
    tp("qr_norm", qr_, T, Q);
    quant(L.q_b, 1, qr_, Q, n);
    mmv(L.q_b, 1, Q, H * D, q_, n);
    ds::rope_rows(q_, n, H, D, (int) d.n_rot, rope, pos_dev_, cs);
    tp("q", q_, T, H * D);
    if (!qkv_fused) {
        quant(L.kv, 0, xn_, N, n);
        mmv(L.kv, 0, N, D, kvraw_, n);
    }
    ds::kv_append(ag_, kvraw_, (const float*) L.kv_norm.data, rope, cur_, ring_[(size_t) l], true, pos_dev_, n, cs);
    if (Dl.kv_owner) {
        ds::CompCache& c = comp_[(size_t) comp_idx_[(size_t) l]];
        proj(L.comp_kv, 0, xn_, N, D, ckv_);
        if (Dl.ratio > 1) proj(L.comp_gate, 0, xn_, N, D, cgate_);
        ds::compress(ag_, c, ckv_, Dl.ratio > 1 ? cgate_ : nullptr, (const float*) L.comp_norm.data, (const uint16_t*) L.idx_k.data,
                     (const float*) L.idx_k_norm.data, rope, pos_dev_, n, cs);
    }
    const bool pick = Dl.idx_owner && l == cand_src_, use = Dl.idx_owner && cand_src_ >= 0 && l > cand_src_;
    if (Dl.idx_owner) {
        proj(L.idx_q_b, 1, qr_, Q, IH * ds::kIdxDim, iq_);
        ds::gemv_bf16((const uint16_t*) L.idx_proj.data, xn_, iw_, N, IH, n, cs);
        ds::rope_rows(iq_, n, IH, ds::kIdxDim, (int) d.n_rot, rope, pos_dev_, cs);
        ds::idx_scores(ag_, comp_[(size_t) comp_idx_[(size_t) Dl.kv_src]], iq_, iw_, use ? &cand_ : nullptr, false, pos_dev_, n, sc_, cs);
        ds::select(ag_, Dl.ratio, sc_, (pick || use) ? &cand_ : nullptr, pick, use,
                   ds::Sel{topk_[(size_t) topk_idx_[(size_t) l]], ntop_[(size_t) topk_idx_[(size_t) l]]}, pos_dev_, n, cs);
    }
    ds::Sel sel{};
    if (Dl.ratio && Dl.topk_src >= 0) sel = ds::Sel{topk_[(size_t) topk_idx_[(size_t) Dl.topk_src]], ntop_[(size_t) topk_idx_[(size_t) Dl.topk_src]]};
    ds::attend(ag_, q_, cur_, pos_dev_, ring_[(size_t) l], Dl.ratio ? &comp_[(size_t) comp_idx_[(size_t) Dl.kv_src]] : nullptr,
               Dl.ratio ? &sel : nullptr, (const float*) L.attn_sinks.data, rope, pos_dev_, n, sc_, att_, cs);
    tp("attn_derope", att_, T, H * D);
    // the grouped output LoRA: group g's 8 heads (GIN values) through its own OL rows of attn_output_a, then attn_output_b
    const uint64_t rb = rowbytes_of(L.out_a.type, GIN);
    const uint64_t col_q = L.out_a.type == 14 ? ds::ds_q8_1_bytes(GIN, 1) : (uint64_t) ds::ds_nat_q8_1_bytes(GIN, 1);
    if (fuse_ && L.out_a.type != 14) {   // the group split and the G quantizations (contiguous columns) in one kernel
        ds::ds_fused_gather_q8(true, att_, G, n, GIN, qnat_[2], cs);
    } else {
        ds::ds_group_split(att_, att_split_, G, n, GIN, cs);
        if (L.out_a.type == 14) ds::ds_quantize_q8_1(att_split_, qsl_[2], GIN, G * n, cs);
        else if (ds::ds_dense_gemv_new())   // the native quantizer is column-agnostic: the G groups' n columns at once, bitwise G calls
            ds::ds_nat_quantize_q8_1(att_split_, qnat_[2], GIN, G * n, cs);
        else
            for (int g = 0; g < G; ++g)
                ds::ds_nat_quantize_q8_1(att_split_ + (size_t) g * n * GIN, qnat_[2] + (uint64_t) g * n * col_q, GIN, n, cs);
    }
    if (L.out_a.type == 14) {
        for (int g = 0; g < G; ++g)
            ds::ds_q6k_mmvq_mc((const uint8_t*) L.out_a.data + (uint64_t) g * OL * rb, qsl_[2] + (uint64_t) g * n * col_q,
                               oa_p_ + (size_t) g * n * OL, GIN, OL, n, cs);
    } else {   // the G group products in one launch when it fits (ds_nat_mmvq_multi: bitwise the G separate calls)
        std::vector<ds::DsNatSeg> seg((size_t) G);
        for (int g = 0; g < G; ++g)
            seg[(size_t) g] = {(const uint8_t*) L.out_a.data + (uint64_t) g * OL * rb, qnat_[2] + (uint64_t) g * n * col_q,
                               oa_p_ + (size_t) g * n * OL, OL};
        ds::ds_nat_mmvq_multi(L.out_a.type, GIN, seg.data(), G, n, cs);
    }
    if (fuse_ && L.out_b.type != 14) {   // the group merge and out_b's q8_1 in one kernel
        ds::ds_fused_gather_q8(false, oa_p_, G, n, OL, qnat_[3], cs);
    } else {
        ds::ds_group_merge(oa_p_, oa_, G, n, OL, cs);
        quant(L.out_b, 3, oa_, G * OL, n);
    }
    mmv(L.out_b, 3, G * OL, N, bo_, n);
}

// One layer's FFN (deepseek41.cpp: router + build_moe_ffn + the shared build_ffn). xn_ = ffn_norm(hc_pre) on entry, bo_ =
// routed + shared on exit.
void DsWindow::ffn(int l, int T, bool capture, int l_begin, int l_end) {
    ExpertCache& ec_ = *active_ec_;
    const DsDesc& d = d_;
    const DsLayerT& L = m_.layer(l);
    const ExpertArena& A = m_.experts();
    cudaStream_t cs = cs_;
    const int n = T;
    const int64_t N = N_, K = K_;
    const int MT = kMaxT;
    auto tp = [&](const char* nm, const float* p, int rows, int width) {
        if (!capture && taps_on_) tap(nm, l, p, rows, width);
    };
    const int64_t la = l;
    const ExpertLayer& X = A.layer(la);
    const uint8_t* alo = A.device_base();
    const uint8_t* ahi = alo + A.bytes();
    const int64_t capx = (int64_t) MT * K, cap = (int64_t) n * K;
    // the shared expert's branch forks before the router (it only reads xn_): its GEMVs overlap the router's (same bits;
    // KURHAH_DENSE_GEMV=old: the fork after the router, as before)
    const bool early_fork = ds::ds_dense_gemv_new();
    if (early_fork) {
        ok(cudaEventRecord(ev_br_fork_, cs), "shared fork");
        ok(cudaStreamWaitEvent(br_, ev_br_fork_, 0), "shared fork wait");
    }
    ds::ds_gemv_f32((const float*) L.router.data, xn_, logits_, (int) N, (int) NE_, n, cs);
    tp("ffn_moe_logits", logits_, T, (int) NE_);
    ds::DsRouterParams rp;
    rp.n_expert = (int) NE_;
    rp.k = (int) K;
    rp.norm = d.weights_norm;
    rp.scale = d.weights_scale;
    ds::DsRouterTopN top;   // the trace's top-N record of this layer (the prediction router below does not record)
    if (o_.trace_topn > 0) {
        const size_t off = (size_t) la * MT * o_.trace_topn;
        top.n = o_.trace_topn;
        top.ids = m_tki_ + off;
        top.sel = m_tks_ + off;
        top.prob = m_tkp_ + off;
    }
    ds::ds_router(logits_, (const float*) L.probs_bias.data, rp, n, ids_, w_, cs, nullptr, nullptr, o_.trace_topn > 0 ? &top : nullptr);
    if (subst_on_)   // resident substitution of the routed slots 4..6 (before the plan: the plan sees the substitutes)
        ds::ds_subst(logits_, (const float*) L.probs_bias.data, (int) NE_, n, ids_, w_, ec_.d_res() + la * NE_, ec_.d_slot_off(), alo, alo, ahi,
                     d_subst_delta_ + la, o_.subst_w, o_.subst_renorm, cs);
    if (steer_on_) {   // TARKH Tail-Locked Router Steering: locks top-P, boosts VRAM-resident tail experts under entropy gate
        ds::DsRouterSteerParams stp;
        stp.n_expert = (int) NE_;
        stp.k = (int) K;
        stp.pin_top_p = o_.router_steer_pin;
        stp.alpha = o_.router_steer_alpha;
        stp.ent_lo = o_.router_steer_ent_lo;
        stp.ent_hi = o_.router_steer_ent_hi;
        stp.weights_scale = d.weights_scale;
        stp.weights_norm = d.weights_norm;
        stp.min_layer = o_.router_steer_min_layer;
        ds::ds_router_steer(logits_, (const float*) L.probs_bias.data, stp, n, ids_, w_, ec_.d_res() + la * NE_, ec_.d_slot_off(),
                            alo, alo, ahi, d_steer_alpha_ + la, cs);
    }
    // wave 3: the next layer's router on this layer's FFN input, a guess on the prefetch stream (never used for the
    // arithmetic; the main stream waits for it before the next layer overwrites xn_)
    const bool predict = o_.prefetch > 0 && l + 1 < l_end;
    int32_t* p_ids = ec_.pred_ids() + (size_t) (l + 1) * MT * K;
    float* p_w = ec_.pred_w() + (size_t) (l + 1) * MT * K;
    if (predict) {   // on the prediction stream pk_ (not behind the copies on pf_), with its pick of the next layer's guesses
        const DsLayerT& L1 = m_.layer(l + 1);
        ok(cudaEventRecord(ev_pred_fork_, cs), "prediction fork");
        ok(cudaStreamWaitEvent(pk_, ev_pred_fork_, 0), "prediction fork wait");
        ds::ds_gemv_f32((const float*) L1.router.data, xn_, ec_.pred_logits(), (int) N, (int) NE_, n, pk_);
        ds::ds_router(ec_.pred_logits(), (const float*) L1.probs_bias.data, rp, n, p_ids, p_w, pk_);
        ok(cudaEventRecord(ev_pred_done_, pk_), "prediction done");
        if (ec_.m_pred_) copy_ids_to_mapped(p_ids, ec_.m_pred_ + (size_t) (l + 1) * MT * K, n * (int) K, pk_);
        if (o_.prefetch > 0 && ec_.m_landlog_) {   // exact order (as Window::window): the plan of layer l+1 waits for this pick
            prefetch_pick(p_ids, p_w, n * (int) K, ec_.d_slot_off() + (l + 1) * NE_, A.bytes(), ec_.d_land() + (l + 1) * o_.prefetch,
                          o_.prefetch, ec_.pf_list() + (l + 1) * o_.prefetch, pk_);
            ok(cudaEventRecord(ev_pick_[(size_t) (l + 1)], pk_), "prefetch pick");
        }
    }
    // the shared expert on a branch forked right after the router (before it: see early_fork), joined before the combine
    {
        if (!early_fork) {
            ok(cudaEventRecord(ev_br_fork_, cs), "shared fork");
            ok(cudaStreamWaitEvent(br_, ev_br_fork_, 0), "shared fork wait");
        }
        auto quant = [&](const DTensor& w, int slot, const float* x, int n_in, int cols) {
            if (w.type == 14) ds::ds_quantize_q8_1(x, qsl_[slot], n_in, cols, br_);
            else ds::ds_nat_quantize_q8_1(x, qnat_[slot], n_in, cols, br_);
        };
        auto mmv = [&](const DTensor& w, int slot, int n_in, int n_out, float* y, int cols) {
            if (w.type == 14) ds::ds_q6k_mmvq_mc(w.data, qsl_[slot], y, n_in, n_out, cols, br_);
            else ds::ds_nat_mmvq(w.type, w.data, qnat_[slot], y, n_in, n_out, cols, br_);
        };
        // slot 0 is free on the branch: the attention is done with xn's q8_1 and the routed path uses nat_xq_. Fused: the
        // FFN entry's kernel wrote the native q8_1 of xn there already (the same bytes as this quantization)
        if (!shexp_q_ready_) quant(L.shexp_gate, 0, xn_, (int) N, n);
        if (L.shexp_up.type == L.shexp_gate.type && L.shexp_gate.type != 14 && ds::ds_dense_gemv_new()) {   // one launch, bitwise the two
            const ds::DsNatSeg seg[2] = {{L.shexp_gate.data, qnat_[0], gate_s_, (int) FFS_}, {L.shexp_up.data, qnat_[0], up_s_, (int) FFS_}};
            ds::ds_nat_mmvq_multi(L.shexp_gate.type, (int) N, seg, 2, n, br_);
        } else {
            mmv(L.shexp_gate, 0, (int) N, (int) FFS_, gate_s_, n);
            if (L.shexp_up.type != L.shexp_gate.type && !(shexp_q_ready_ && L.shexp_up.type != 14 && L.shexp_gate.type != 14))
                quant(L.shexp_up, 0, xn_, (int) N, n);
            mmv(L.shexp_up, 0, (int) N, (int) FFS_, up_s_, n);
        }
        ds::ds_swiglu_clamp(gate_s_, up_s_, gate_s_, (int) FFS_, n, d.clamp_shexp[(size_t) l], br_);
        if (!capture && taps_on_) {   // the tap copies on cs but the clamp runs on br_, in place on gate_s_: order the copy after it (taps only)
            ok(cudaEventRecord(ev_br_join_, br_), "swiglu tap");
            ok(cudaStreamWaitEvent(cs, ev_br_join_, 0), "swiglu tap wait");
        }
        tp("ffn_swiglu_limited", gate_s_, T, (int) FFS_);
        quant(L.shexp_down, 4, gate_s_, (int) FFS_, n);
        mmv(L.shexp_down, 4, (int) FFS_, (int) N, shared_, n);
    }
    // exact order (as Window::window): the plan reads whether each expert is in the arena, in flight or resident, so it comes
    // after this layer's guesses were picked (the pick on the prediction stream, not the copies)
    if (o_.prefetch > 0 && ec_.m_landlog_ && la > l_begin) ok(cudaStreamWaitEvent(cs, ev_pick_[(size_t) la], 0), "pick wait");
    const bool cond = capture && cond_env() && !pf_stats_enabled();
    const cudaGraphConditionalHandle h_fetch = cond ? cond_handle(cs) : 0, h_missed = cond ? cond_handle(cs) : 0;
    plan_split(ids_, n * (int) K, (int) K, ec_.d_res() + la * NE_, alo, ec_.d_slot_off(), plan_, plan2_, capx, alo, ahi, A.layer_base(la),
               X.blob_bytes, la, o_.cpu_share256, cpu_list_, dstats_dev() ? d_dstats_ : m_dstats_, o_.trace_ids ? m_trace_ + (size_t) la * MT * K : nullptr, m_plan_err_, cs,
               o_.cpu_count_rule, nullptr, miss_on_ ? d_skip_ : nullptr, m_kc_, light_hs_ ? nc_dev_ + la : nullptr, m_nc_ ? m_nc_ + la : nullptr,
               o_.trace_routing ? d_tcls_ : nullptr, miss_on_ ? w_ : nullptr, miss_on_ ? d_miss_norm_ + la * NE_ : nullptr,
               miss_on_ ? d_miss_tau_ + la : nullptr, o_.miss_skip_cap, o_.miss_skip_cap > 0 ? 1 : 0, o_.miss_skip_min_layer,
               h_fetch, h_missed, miss_on_ ? m_skiplog_ + (size_t) la * MT : nullptr);
    if (cpu_on_) {   // the routing, the input and the CPU's list to the host, which computes meanwhile
        if (light_hs_) ds::ds_doorbell(xn_, ids_, w_, (int64_t) n * N, (int64_t) n * K, m_x_, m_ids_, m_w_, m_seq_, (uint32_t) (la + 1), nc_dev_ + la, cs);
        else ds::ds_doorbell_publish(xn_, ids_, w_, (int64_t) n * N, (int64_t) n * K, m_x_, m_ids_, m_w_, m_seq_, cs);
    }
    ok(cudaEventRecord(ev_fork_, cs), "fork");
    ok(cudaStreamWaitEvent(side_, ev_fork_, 0), "fork wait");
    const bool pf = o_.prefetch > 0;   // with a prefetch the misses land in their own slots (the landing slots hold the guesses)
    const int64_t mstride = ec_.miss_stride();   // the miss landing slots of a layer: land_misses, then the spares (miss_spare)
    const bool split = split_env() && !cond && !ec_.gpu_cold_on_ && !pf_stats_enabled() && plan2b_;
    auto stage = [&](cudaStream_t st, const int32_t* half, int part) {
        stage_misses(plan2_, ptr_off_, cap, alo, ahi, staging_, X.blob_bytes, A.max_blob(), st,
                     pf ? ec_.d_mland() + la * mstride : ec_.d_land() + la * std::max(1, o_.land_per_layer),
                     pf ? (int) mstride : std::max(0, o_.land_per_layer), A.device_base(), A.layer_base(la),
                     pf ? (ec_.m_mlandlog_ ? ec_.m_mlandlog_ + la * mstride : nullptr)
                        : (ec_.m_landlog_ ? ec_.m_landlog_ + la * o_.land_per_layer : nullptr),
                     ec_.pf_land_ ? la : -1, ec_.gpu_cold_on_ ? X.gate_bytes : 0, ec_.gpu_cold_on_ ? X.up_bytes : 0, half, part);
    };
    if (split) {
        miss_split_prep(plan2_, half_, side_);
        stage(side_, half_, 0);
        ok(cudaEventRecord(ev_mid_, side_), "split mid");
        stage(side_, half_, 1);
        miss_split_build(plan2_, ptr_off_, capx, plan2b_, side_);
    } else {
        if (cond) cond_begin(side_, cb_side_, h_fetch);   // a layer without a missed group skips its fetch branch
        stage(cond ? cb_side_ : side_, nullptr, 0);
        if (cond) cond_end(cb_side_);
    }
    ok(cudaEventRecord(ev_join_, side_), "join");
    if (predict && ec_.m_landlog_) {
        // the best guesses still in the arena, copied ahead on their own stream once this layer's missed experts have been
        // fetched (the link serves the layer that waits first; KURHAH_PF_EARLY: before them)
        const int S = o_.prefetch;
        ok(cudaEventRecord(ev_pf_fork_, ec_.pf_early_ ? cs : side_), "prefetch fork");
        ok(cudaStreamWaitEvent(pf_, ev_pf_fork_, 0), "prefetch fork wait");
        ok(cudaStreamWaitEvent(pf_, ev_pick_[(size_t) (la + 1)], 0), "prefetch pick wait");   // the guesses are picked (pk_)
        prefetch_copy(ec_.d_slot_off() + (la + 1) * NE_, A.bytes(), ec_.d_land() + (la + 1) * S, S, A.device_base(),
                      A.layer(la + 1).blob_bytes, ec_.pf_list() + (la + 1) * S, ec_.m_landlog_ + (la + 1) * S, pf_, false);
        pf_used_ = true;
    }
    const bool tarkh_deint = tarkh_experts_ && tarkh::tvq_cuda_uses_deinterleaved_x(tarkh_xl_[(size_t) la].gu_code);
    if (tarkh_experts_) tarkh::tvq_cuda_quant_a8(xn_, n, (int) N, tarkh_deint, tarkh_xq_, tarkh_xs_, cs, tarkh_rht_in_dev(la));
    else                ds::ds_quantize_q8_1_rows(xn_, n, N, nat_xq_, cs);
    auto grouped = [&](int32_t* pl, cudaStream_t st, const int32_t* ng = nullptr) {
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        if (tarkh_experts_) {
            tarkh::tarkh_expert_grouped_cuda(tarkh_xl_[(size_t) la], (const unsigned long long*) (pl + ptr_off_), p_start, ng ? ng : pl,
                                             p_dst, p_dst + capx, (int) cap, (int) cap, tarkh_xq_, tarkh_xs_,
                                             hit_scratch_, parts_, d.clamp_exp[(size_t) l], st, tarkh::TvqCudaMode::Auto, tarkh_deint,
                                             tarkh_rht_mid_dev(la));
        } else {
            glm::glm_expert_grouped(xl_[(size_t) la], (const unsigned long long*) (pl + ptr_off_), p_start, ng ? ng : pl, p_dst, p_dst + capx, cap, cap, nat_xq_,
                                    hit_scratch_, parts_, st, d.clamp_exp[(size_t) l], 0, glm::SwigluExp::Llama, kOrder, 1, ne_hint_t(n));   // MmvqOrder::Moe (D-DS8); KURHAH_DS_ORDER=col1: diagnostic only (the reference one-token order)
        }
    };
    grouped(plan_, cs);   // the VRAM-resident experts
    if (split) {
        ok(cudaStreamWaitEvent(cs, ev_mid_, 0), "split mid wait");
        grouped(plan2_, cs, half_);   // the first half of the misses, computed while the second half still copies
    }
    ok(cudaStreamWaitEvent(cs, ev_join_, 0), "join wait");
    // KURHAH_DS_DIAG_NOMISSGEMV=1: DIAGNOSTIC ONLY (outputs are wrong): the missed plan's expert kernels are not launched, so the window
    // time shows the most that any overlap of the missed experts' compute with their copies could win
    // KURHAH_DS_DIAG_NOMISSGEMV=2: the missed plan's kernels run twice (same bytes out): the extra time is their cost, with the routing unchanged
    static const int diag_nomiss = [] { const char* v = std::getenv("KURHAH_DS_DIAG_NOMISSGEMV"); return v ? std::atoi(v) : 0; }();
    if (diag_nomiss == 2) grouped(plan2_, cs);
    if (split) {
        grouped(plan2b_, cs);   // the second half
    } else if (diag_nomiss == 1) {
    } else if (cond) {   // the ones just copied, in a conditional node: none when the layer has no missed group
        cond_begin(cs, cb_main_, h_missed);
        grouped(plan2_, cb_main_);
        cond_end(cb_main_);
    } else {
        grouped(plan2_, cs);
    }
    if (o_.trace_routing)   // the routing trace: this layer's classes, weights and the GPU's entries' output norms (parts are final)
        ds::ds_trace_entries(d_tcls_, w_, parts_, N, (int) (n * K), m_tc_ + (size_t) la * MT * K, m_tw_ + (size_t) la * MT * K,
                             m_tn_ + (size_t) la * MT * K, cs);
    ok(cudaEventRecord(ev_br_join_, br_), "shared join");
    ok(cudaStreamWaitEvent(cs, ev_br_join_, 0), "shared join wait");
    tp("ffn_shexp", shared_, T, (int) N);
    tp("ffn_moe_down", parts_, T * (int) K, (int) N);
    tp("ffn_moe_weights_scaled", w_, T, (int) K);
    // the host's rows, once its flag is up (l + 1), are read by the combine itself; the reference's fused order (D-DS4)
    static const bool unfused = std::getenv("KURHAH_DS_COMBINE") && std::string(std::getenv("KURHAH_DS_COMBINE")) == "unfused";   // the op-by-op graph (ggml-cpu / traced runs, where the reference does not fuse); the CPU rows are copied into the parts first
    if (unfused) {
        if (cpu_on_) copy_cpu_rows(m_flag_, (uint32_t) (l + 1), cpu_list_, m_rows_, parts_, N, cap, cs);
        ds::ds_moe_combine(parts_, w_, shared_, bo_, (int) K, (int) N, n, cs, ds::DsCombine::Unfused);
    } else {
        // miss skip: the renormalized weights (if asked) go to the combine; the skip words zero the skipped parts
        const float* cw = w_;
        if (miss_on_ && o_.miss_skip_renorm) { ds::ds_renorm_skipped(w_, d_skip_, n, (int) K, d_wc_, cs); cw = d_wc_; }
        ds::ds_combine_cpu(m_flag_, (uint32_t) (l + 1), cpu_list_, m_rows_, parts_, cw, shared_, bo_, N, n, cs, light_hs_ ? nc_dev_ + la : nullptr,
                           miss_on_ ? d_skip_ : nullptr);
    }
    if (predict) ok(cudaStreamWaitEvent(cs, ev_pred_done_, 0), "prediction read its input");
    if (l == l_end - 1 && pf_used_) {   // the prefetch stream joins before the window ends; the guesses go back to the arena
        ok(cudaEventRecord(ev_pred_done_, pk_), "prediction join");   // the last predictions and picks join the main stream too
        ok(cudaStreamWaitEvent(cs, ev_pred_done_, 0), "prediction join wait");
        ok(cudaEventRecord(ev_pf_join_, pf_), "prefetch join");
        ok(cudaStreamWaitEvent(cs, ev_pf_join_, 0), "prefetch join wait");
        prefetch_revert(ec_.pf_list(), o_.prefetch, (int) NL_, (int) NE_, ec_.d_slot_off(), ec_.d_land(), ec_.d_home(), cs);
        pf_used_ = false;
    }
}

const float* DsWindow::enable_features(const std::vector<int>& layers) {
    for (int l : layers) if (l < 0 || l >= (int) NL_) fail("feature layer out of range");
    { ScopedDevice sd0(0); ok(cudaStreamSynchronize(cs_), "features"); }
    if (gpu1_) { ScopedDevice sd1(1); ok(cudaStreamSynchronize(gpu1_->cs_), "features gpu1"); }
    {
        ScopedDevice sd(head_dev());
        if (feat_) cudaFree(feat_);
        ok(cudaMalloc((void**) &feat_, (size_t) kMaxT * layers.size() * N_ * 4), "features");
    }
    feat_layers_ = layers;
    {
        ScopedDevice sd0(0);
        for (int T = 0; T <= kMaxT; ++T) {
            if (exec_[T]) { cudaGraphExecDestroy(exec_[T]); exec_[T] = nullptr; }
            if (graph_[T]) { cudaGraphDestroy(graph_[T]); graph_[T] = nullptr; }
        }
    }
    if (gpu1_) {
        ScopedDevice sd1(1);
        for (int T = 0; T <= kMaxT; ++T) {
            if (gpu1_->exec_[T]) { cudaGraphExecDestroy(gpu1_->exec_[T]); gpu1_->exec_[T] = nullptr; }
            if (gpu1_->graph_[T]) { cudaGraphDestroy(gpu1_->graph_[T]); gpu1_->graph_[T] = nullptr; }
        }
    }
    return feat_;
}

void DsWindow::record(int T) {
    if (T < 1 || T > kMaxT) fail("window size out of range");
    if (is_split()) {
        {
            ScopedDevice sd0(0);
            ec_.graph_room("a window graph gpu0");
            ok(cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal), "begin capture gpu0");
            layers_part(T, true, 0, split_layer_, true, false);
            ok(cudaMemcpyAsync(h_xfer_R_, R_, (size_t) T * 4 * (size_t) N_ * 4, cudaMemcpyDeviceToHost, cs_), "cap split R d2h");
            ok(cudaMemcpyAsync(h_xfer_preF_, pre_f_, (size_t) T * 4 * 4, cudaMemcpyDeviceToHost, cs_), "cap split preF d2h");
            cudaGraph_t g0 = nullptr;
            ok(cudaStreamEndCapture(cs_, &g0), "end capture gpu0");
            size_t nn0 = 0;
            ok(cudaGraphGetNodes(g0, nullptr, &nn0), "graph nodes gpu0");
            graph_nodes_[T] = nn0;
            graph_[T] = g0;
            ec_.instantiate(&exec_[T], g0, "instantiate gpu0");
        }
        {
            ScopedDevice sd1(1);
            SwapGpu1Guard sg(*this);
            active_ec_->graph_room("a window graph gpu1");
            ok(cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal), "begin capture gpu1");
            ds::ds_copy_i32_from_mapped(pos_dev_, m_pos_, 1, cs_);
            ok(cudaMemcpyAsync(R_, h_xfer_R_, (size_t) T * 4 * (size_t) N_ * 4, cudaMemcpyHostToDevice, cs_), "cap split R h2d");
            ok(cudaMemcpyAsync(pre_f_, h_xfer_preF_, (size_t) T * 4 * 4, cudaMemcpyHostToDevice, cs_), "cap split preF h2d");
            layers_part(T, true, split_layer_, (int) NL_, false, true);
            cudaGraph_t g1 = nullptr;
            ok(cudaStreamEndCapture(cs_, &g1), "end capture gpu1");
            size_t nn1 = 0;
            ok(cudaGraphGetNodes(g1, nullptr, &nn1), "graph nodes gpu1");
            graph_nodes_[T] = nn1;
            graph_[T] = g1;
            active_ec_->instantiate(&exec_[T], g1, "instantiate gpu1");
        }
        return;
    }
    ec_.graph_room("a window graph");
    ok(cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal), "begin capture");
    layers(T, true);
    cudaGraph_t graph = nullptr;
    ok(cudaStreamEndCapture(cs_, &graph), "end capture");
    size_t nn = 0;
    ok(cudaGraphGetNodes(graph, nullptr, &nn), "graph nodes");
    graph_nodes_[T] = nn;
    if (const char* dump = std::getenv("KURHAH_GRAPH_DUMP"); dump && *dump) {
        if (FILE* f = std::fopen(dump, "a")) {
            std::fprintf(f, "ds graph T=%d nodes=%zu\n", T, nn);
            std::fclose(f);
        }
    }
    // KURHAH_GRAPH_EDGES=<file> (tool-grade, off by default): per node its tools id (CUPTI's graphNodeId in an nsys
    // --cuda-graph-trace=node report), type, kernel name and grid, and its dependencies' tools ids
    // (tools/ds_token_budget/nsys_dag.py)
    if (const char* edges = std::getenv("KURHAH_GRAPH_EDGES"); edges && *edges) {
        if (FILE* f = std::fopen(edges, "a")) {
            std::vector<cudaGraphNode_t> nodes(nn);
            ok(cudaGraphGetNodes(graph, nodes.data(), &nn), "graph nodes");
            std::fprintf(f, "graph T=%d nodes=%zu\n", T, nn);
            for (cudaGraphNode_t nd : nodes) {
                unsigned long long id = 0;
                cudaGraphNodeGetToolsId(nd, &id);
                cudaGraphNodeType ty{};
                cudaGraphNodeGetType(nd, &ty);
                const char* name = "-";
                unsigned gx = 0, gy = 0, bx = 0;
                if (ty == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeParams kp{};
                    if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
                        if (cudaFuncGetName(&name, kp.func) != cudaSuccess || !name) name = "?";
                        gx = kp.gridDim.x, gy = kp.gridDim.y, bx = kp.blockDim.x;
                    }
                }
                size_t nd_n = 0;
                cudaGraphNodeGetDependencies(nd, nullptr, nullptr, &nd_n);
                std::vector<cudaGraphNode_t> deps(nd_n);
                if (nd_n) cudaGraphNodeGetDependencies(nd, deps.data(), nullptr, &nd_n);
                std::fprintf(f, "%llu %d %s %u %u %u :", id, (int) ty, name, gx, gy, bx);
                for (cudaGraphNode_t d : deps) {
                    unsigned long long di = 0;
                    cudaGraphNodeGetToolsId(d, &di);
                    std::fprintf(f, " %llu", di);
                }
                std::fprintf(f, "\n");
            }
            std::fclose(f);
        }
        cudaGetLastError();
    }
    graph_[T] = graph;
    ec_.instantiate(&exec_[T], graph, "instantiate");
}

void DsWindow::window(const int32_t* tokens, int T, int32_t* out) {
    if (T < 1 || T > kMaxT) fail("window size out of range");
    if (T > o_.stage_rows) fail("window longer than the miss staging (stage_rows)");
    if (pos_ + T > o_.max_cells) fail("context full");
    if (taps_on_) taps_.clear();
    else if (!exec_[T]) record(T);
    if (!ec_.held_map_.empty()) ec_.release_held();
    if (gpu1_ && !gpu1_->ec_->held_map_.empty()) gpu1_->ec_->release_held();
    for (int t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= V_) fail("token id out of range");
        h_tok_[t] = tokens[t];
    }
    *(volatile int32_t*) h_pos_ = (int32_t) pos_;
    if (miss_on_ || subst_on_ || steer_on_) {   // the thresholds / subst / steer alphas of this window: on from miss_from_
        const int on = pos_ >= miss_from_ ? 1 : 0;
        if (on != miss_last_on_) {
            { ScopedDevice sd0(0);
            if (miss_on_) ok(cudaMemcpyAsync(d_miss_tau_, on ? tau_on_.data() : tau_off_.data(), (size_t) NL_ * sizeof(float), cudaMemcpyHostToDevice, cs_), "miss skip gate");
            if (subst_on_) ok(cudaMemcpyAsync(d_subst_delta_, on ? subst_on_v_.data() : subst_off_v_.data(), (size_t) NL_ * sizeof(float), cudaMemcpyHostToDevice, cs_), "subst gate");
            if (steer_on_) ok(cudaMemcpyAsync(d_steer_alpha_, on ? steer_on_v_.data() : steer_off_v_.data(), (size_t) NL_ * sizeof(float), cudaMemcpyHostToDevice, cs_), "steer gate"); }
            if (gpu1_) {
                ScopedDevice sd1(1);
                if (miss_on_) ok(cudaMemcpyAsync(gpu1_->d_miss_tau_, on ? tau_on_.data() : tau_off_.data(), (size_t) NL_ * sizeof(float), cudaMemcpyHostToDevice, gpu1_->cs_), "miss skip gate gpu1");
                if (subst_on_) ok(cudaMemcpyAsync(gpu1_->d_subst_delta_, on ? subst_on_v_.data() : subst_off_v_.data(), (size_t) NL_ * sizeof(float), cudaMemcpyHostToDevice, gpu1_->cs_), "subst gate gpu1");
                if (steer_on_) ok(cudaMemcpyAsync(gpu1_->d_steer_alpha_, on ? steer_on_v_.data() : steer_off_v_.data(), (size_t) NL_ * sizeof(float), cudaMemcpyHostToDevice, gpu1_->cs_), "steer gate gpu1");
            }
            miss_last_on_ = on;
        }
    }
    const bool eng_pend = engram_plan(T, tokens);   // the ids of every table (and the read prefetch_next() had in flight)
    for (int e = 0; e < n_eng_; ++e) *(volatile uint32_t*) (h_eng_ready_ + e) = 0;
    *h_plan_err_ = 0;
    ec_.begin_window();
    if (gpu1_) gpu1_->ec_->begin_window();
    if (pool_) {
        *(volatile uint32_t*) h_seq_ = 0;
        *(volatile uint32_t*) h_flag_ = 0;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // The Engram rows, host side: table e is read and dequantized, then its flag is set, and layer e of the graph (ds_engram_wait)
    // goes on. Graph mode: this runs on a thread while the graph and serve_cpu() run, so the rows of the later tables are read
    // during the layers before them. Live mode (taps): the rows come first.
    std::thread eng;
    std::exception_ptr eng_err;
    auto eng_rows = [&] {
        int e = 0;
        try {
            for (; e < n_eng_; ++e) {
                engram_fetch(T, e, eng_pend && e == 0);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                *(volatile uint32_t*) (h_eng_ready_ + e) = 1;
            }
        } catch (...) {
            eng_err = std::current_exception();
            for (; e < n_eng_; ++e) *(volatile uint32_t*) (h_eng_ready_ + e) = 1;   // no layer waits for rows that never come
        }
    };
    std::thread live;
    std::exception_ptr live_err;
    if (taps_on_) {
        eng_rows();
        if (eng_err) std::rethrow_exception(eng_err);
        // live: the same launches, the taps copy the named tensors. With the CPU lane the launches run on their own thread: the
        // launch queue fills long before the last layer, and the host thread that would block in it is the one that serves the
        // combine kernels' flag (a deadlock otherwise).
        auto run_live = [&] {
            try { layers(T, false); } catch (...) { live_err = std::current_exception(); }
        };
        if (pool_) live = std::thread(run_live);
        else run_live();
    } else {
        { ScopedDevice sd0(0);
          ok(cudaGraphLaunch(exec_[T], cs_), "launch");
          if (gpu1_) ok(cudaEventRecord(ev_split_done_, cs_), "split done"); }
        if (gpu1_) {
            ScopedDevice sd1(1);
            ok(cudaStreamWaitEvent(gpu1_->cs_, ev_split_done_, 0), "split wait gpu1");
            ok(cudaGraphLaunch(gpu1_->exec_[T], gpu1_->cs_), "launch gpu1");
        }
        if (n_eng_) eng = std::thread(eng_rows);
    }
    struct JoinEng {   // the thread must not outlive this call, whatever serve_cpu() throws
        std::thread& t;
        ~JoinEng() { if (t.joinable()) t.join(); }
    } join_eng{eng};
    if (pool_) serve_cpu(T);
    if (live.joinable()) live.join();
    if (live_err) std::rethrow_exception(live_err);
    if (eng.joinable()) {
        const auto tj = std::chrono::steady_clock::now();
        eng.join();
        eng_join_ms_total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tj).count();
    }
    if (eng_err) {   // the stream still ends (the flags were set): sync, then report
        { ScopedDevice sd0(0); ok(cudaStreamSynchronize(cs_), "window"); }
        if (gpu1_) { ScopedDevice sd1(1); ok(cudaStreamSynchronize(gpu1_->cs_), "window gpu1"); }
        std::rethrow_exception(eng_err);
    }
    if (gpu1_) { ScopedDevice sd1(1); ok(cudaStreamSynchronize(gpu1_->cs_), "window gpu1"); }
    { ScopedDevice sd0(0); ok(cudaStreamSynchronize(cs_), "window"); }
    ++n_windows;
    ec_.window_done();   // the GPU's ring fetches are all done; speculative reads nobody used are dropped
    ec_.check_cold_gen();
    if (gpu1_) {
        gpu1_->ec_->window_done();
        gpu1_->ec_->check_cold_gen();
    }
    if (*h_plan_err_ != 0) fail("an expert had no slot in the residency table");
    for (size_t i = 0; i < taps_.size(); ++i)   // the taps' bytes, now that the stream is done
        taps_[i].data.assign(tap_pinned_[i], tap_pinned_[i] + (size_t) taps_[i].rows * taps_[i].width);
    tap_pinned_.clear();
    tap_used_ = 0;
    for (int t = 0; t < T; ++t) out[t] = h_out_[t];
    window_pos0_ = pos_;
    last_t_ = T;
    traced_rows_ = T;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
}

// The host's service of the CPU experts, window by window: a copy of GlmWindow::serve_cpu (itself a copy of the block of
// Window::window(), window.cpp:1057-1265: the doorbell wait, the CPU list, the cold experts of the disk tier, the ring reads, the
// flag) with ds_cpu_layer_experts in place of the GLM call. Not shared on purpose.
void DsWindow::serve_cpu(int T) {
    const ExpertArena& A = m_.experts();
    const int64_t K = K_, NE = NE_, N = N_;
    pool_->set_active(true);
    const auto t0 = std::chrono::steady_clock::now();
    cpu_experts_last = 0;
    cpu_bytes_last = 0;
    cold_experts_last = cold_layers_last = 0;
    cold_wait_ms_last = 0;
    double cpu_compute_ms = 0;
    std::vector<uint8_t> spec_done((size_t) NL_ + 1, 0);
    for (int64_t la = 0; la < NL_; ++la) {
        ExpertCache& ec_ = cache_for(la);
        const int ldev = m_.layer_dev(la);
        cudaStream_t lst = stream_gpu(ldev);
        const int64_t l = la;
        const float clamp = d_.clamp_exp[(size_t) l];
        int spins = 0;
        while (*(volatile uint32_t*) h_seq_ < (uint32_t) (la + 1)) {
            _mm_pause();
            if (ec_.spec_min_ > 0) ec_.spec_try(la, T, spec_done);
            if (++spins > (1 << 24)) {
                ScopedDevice sd(ldev);
                if (cudaStreamQuery(lst) != cudaErrorNotReady) fail("window ended before layer " + std::to_string(la));
            }
        }
        ec_.layer_reached(la);   // the ring slots of earlier layers are given back, speculative reads nobody used dropped
        std::atomic_thread_fence(std::memory_order_acquire);
        if (h_nc_ && ((volatile int32_t*) h_nc_)[la] == 0) {   // the plan left nothing to the CPU: the GPU does not wait for this layer
            *(volatile uint32_t*) h_flag_ = (uint32_t) (la + 1);
            continue;
        }
        int32_t ids[8 * 16];
        for (int i = 0; i < T * K; ++i) ids[i] = ((volatile int32_t*) h_ids_)[i];
        // the experts the device's plan left to the CPU (plan_split wrote the list before the doorbell)
        const int nc = ((volatile int32_t*) h_cpulist_)[0];
        std::vector<int32_t> cpu_ex;
        for (int i = 0; i < nc; ++i) cpu_ex.push_back(ids[((volatile int32_t*) h_cpulist_)[1 + i]]);
        std::sort(cpu_ex.begin(), cpu_ex.end());
        auto pick = [&](int32_t e) { return std::binary_search(cpu_ex.begin(), cpu_ex.end(), e); };
        for (int i = 0; i < T * K; ++i) cpu_experts_last += pick(ids[i]);
        for (size_t i = 0; i < cpu_ex.size(); ++i)   // distinct experts
            if (i == 0 || cpu_ex[i] != cpu_ex[i - 1]) cpu_bytes_last += A.layer(la).blob_bytes;
        const auto tc = std::chrono::steady_clock::now();
        if (!A.has_cold()) {
            if (tarkh_experts_) {
                auto blob_of = [&](int32_t e) { return A.host_blob(la, e); };
                tarkh::tarkh_cpu_layer_experts(*pool_, tarkh_xl_[(size_t) la], blob_of, h_x_, ids, T, (int) K, clamp, pick, h_rows_, tarkh_rht_host(la));
            } else {
                ds_cpu_layer_experts(*pool_, A, la, h_x_, ids, T, (int) K, N, d_.n_ff_exp, clamp, pick, h_rows_);
            }
        } else {
            // The cold experts of the layer (no arena slot): those the CPU computes and, with --disk-gpu, those the GPU fetches
            // from the ring, read in a fixed order (ExpertCache::cold_layer). The CPU's resident experts are computed while the
            // reads are in flight; a cold expert for the GPU is published to its fetch kernel once it has landed.
            std::vector<int32_t> todo;   // distinct cold experts of the layer: the GPU's first, then the CPU's, each in expert order
            size_t n_gpu_todo = 0;
            {
                std::vector<int32_t> all(ids, ids + T * K), gpu_e, cpu_e;
                std::sort(all.begin(), all.end());
                int32_t prev = -1;
                for (int32_t e : all) {
                    if (e == prev) continue;
                    prev = e;
                    if (e < 0 || !A.is_cold(la, e)) continue;
                    if (pick(e)) cpu_e.push_back(e);
                    else if (ec_.gpu_cold_on_ && !ec_.resident_[(size_t) (la * NE + e)]) gpu_e.push_back(e);
                }
                n_gpu_todo = gpu_e.size();
                todo = gpu_e;
                todo.insert(todo.end(), cpu_e.begin(), cpu_e.end());
            }
            auto pick_warm = [&](int32_t e) { return pick(e) && !A.is_cold(la, e); };
            auto warm = [&] {
                if (tarkh_experts_) {
                    auto blob_of = [&](int32_t e) { return A.host_blob(la, e); };
                    tarkh::tarkh_cpu_layer_experts(*pool_, tarkh_xl_[(size_t) la], blob_of, h_x_, ids, T, (int) K, clamp, pick_warm, h_rows_, tarkh_rht_host(la));
                } else {
                    ds_cpu_layer_experts(*pool_, A, la, h_x_, ids, T, (int) K, N, d_.n_ff_exp, clamp, pick_warm, h_rows_);
                }
            };
            if (todo.empty()) {
                warm();
            } else {
                const bool keep_ok_cfg = ec_.swapin_on_ || ec_.promote_on_ || ec_.excl_on_;
                auto check_file = [&](int32_t e, int slot) {   // KURHAH_DISK_CHECK=1: the landed expert against the model file's bytes
                    const std::string pre = "blk." + std::to_string(l) + ".";
                    const ExpertLayer& X = A.layer(la);
                    const Gguf& gf = A.gguf();
                    const DiskTier::Blob b = tier_->blob(slot);
                    if (std::memcmp(b.gate, gf.at(pre + "ffn_gate_exps.weight").data + (uint64_t) e * X.gate_bytes, X.gate_bytes) ||
                        std::memcmp(b.up, gf.at(pre + "ffn_up_exps.weight").data + (uint64_t) e * X.up_bytes, X.up_bytes) ||
                        std::memcmp(b.down, gf.at(pre + "ffn_down_exps.weight").data + (uint64_t) e * X.down_bytes, X.down_bytes))
                        fail("disk tier: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " landed with other bytes than the file's");
                    ++ec_.disk_checked_;
                };
                auto compute_batch = [&](const std::vector<int32_t>& batch, const std::vector<int>& slot_of) {
                    if (ec_.disk_check_) for (int32_t e : batch) check_file(e, slot_of[(size_t) e]);
                    auto pick_batch = [&](int32_t e) { return std::binary_search(batch.begin(), batch.end(), e); };
                    std::function<ExpertSrc(int32_t)> src = [&](int32_t e) {
                        const DiskTier::Blob b = tier_->blob(slot_of[(size_t) e]);
                        return ExpertSrc{b.gate, (size_t) (b.up - b.gate), b.down};
                    };
                    if (tarkh_experts_) {
                        auto blob_of = [&](int32_t e) { return tier_->blob(slot_of[(size_t) e]).gate; };
                        tarkh::tarkh_cpu_layer_experts(*pool_, tarkh_xl_[(size_t) la], blob_of, h_x_, ids, T, (int) K, clamp, pick_batch, h_rows_, tarkh_rht_host(la));
                    } else {
                        ds_cpu_layer_experts(*pool_, A, la, h_x_, ids, T, (int) K, N, d_.n_ff_exp, clamp, pick_batch, h_rows_, &src);
                    }
                };
                // the GPU's expert: its three matrices' addresses and the window's generation, for the fetch kernel
                auto publish_gpu = [&](int32_t e, int slot) {
                    if (ec_.disk_check_) check_file(e, slot);
                    const DiskTier::Blob b = tier_->blob(slot);
                    ColdEnt& ce = ec_.h_cold_tab_[(size_t) (la * NE + e)];
                    ce.p[0] = tier_->to_device(b.gate);
                    ce.p[1] = tier_->to_device(b.up);
                    ce.p[2] = tier_->to_device(b.down);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    *(volatile uint32_t*) &ce.gen = ec_.win_gen_;
                };
                const double waited_us = ec_.cold_layer(la, todo, n_gpu_todo, keep_ok_cfg, warm, compute_batch, publish_gpu);
                tier_->note_wait(waited_us);
                cold_wait_ms_last += waited_us / 1000.0;
                cold_experts_last += (int) todo.size();
                ec_.gpu_cold_total += (int64_t) n_gpu_todo;
                ++cold_layers_last;
            }
        }
        cpu_compute_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
        if (o_.trace_routing) {   // the routing trace: the norm of each CPU-lane row (the GPU writes the others; rows are final here)
            for (int i = 0; i < T * K; ++i)
                if (pick(ids[i])) {
                    const float* r = h_rows_ + (size_t) i * N;
                    float acc = 0.0f;
                    for (int64_t j = 0; j < N; ++j) acc = std::fma(r[j], r[j], acc);
                    h_tn_[(size_t) la * kMaxT * K + i] = std::sqrt(acc);
                }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile uint32_t*) h_flag_ = (uint32_t) (la + 1);
    }
    pool_->set_active(false);
    cold_experts_total += cold_experts_last;
    cold_layers_total += cold_layers_last;
    cold_windows_total += cold_experts_last > 0;
    cpu_ms_last = cpu_compute_ms;
    (void) t0;
}

void DsWindow::sample(const ds::SamplerParams& sp, const int32_t* history, int n_history, int32_t* out, bool window_is_generated) {
    const int T = last_t_;
    if (T < 1) fail("sample() needs a window");
    const int L = std::max(1, std::min(sp.penalty_last_n, kHistory));
    std::vector<int32_t> rows;   // row t: the last L ids of history then the window's tokens 1..t, most recent last (sample_rows.h)
    sample_history_rows(history, n_history, last_tokens_, T, L, window_is_generated, rows);
    ScopedDevice sd(head_dev());
    cudaStream_t st = gpu1_ ? gpu1_->cs_ : cs_;
    int32_t* hd = gpu1_ ? gpu1_->hist_dev_ : hist_dev_;
    float* hl = gpu1_ ? gpu1_->head_logits_ : head_logits_;
    int32_t* so = gpu1_ ? gpu1_->samp_out_ : samp_out_;
    ok(cudaMemcpyAsync(hd, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, st), "history");
    ds::SamplerParams p = sp;
    p.counter = sp.counter + (uint64_t) window_pos0_;   // row t draws (seed, counter + position of row t)
    ds::sample_tokens(hl, T, (int) V_, sp.penalty_last_n > 0 ? hd : nullptr, sp.penalty_last_n > 0 ? L : 0, p, so, st);
    ok(cudaMemcpyAsync(h_out_, so, (size_t) T * 4, cudaMemcpyDeviceToHost, st), "sampled");
    ok(cudaStreamSynchronize(st), "sample");
    for (int t = 0; t < T; ++t) out[t] = h_out_[t];
}

void DsWindow::commit(int n_keep) {
    if (n_keep < 1 || n_keep > last_t_) fail("commit count out of range");
    // positions are all there is to commit (ds_attn.h: no rollback); the tokens enter the Engram history
    note_tokens(pos_, last_tokens_, n_keep);
    pos_ += n_keep;
    toks_.resize((size_t) pos_);
    last_t_ = 0;
}

int32_t DsWindow::step(int32_t token) {
    int32_t out = -1;
    window(&token, 1, &out);
    commit(1);
    return out;
}

void DsWindow::pf_stats_report() {
    ec_.tier_report(n_windows, cold_windows_total, cold_layers_total);
    if (gpu1_) gpu1_->ec_->tier_report(n_windows, cold_windows_total, cold_layers_total);
    std::vector<unsigned long long> ls;
    if (ec_.pf_layer_stats(ls)) {   // KURHAH_PF_LSTATS: per layer, this request (deltas); layout in kernels.cu (LandCtx::lst)
        static std::vector<unsigned long long> lmark;
        static int64_t lw = 0;
        if (lmark.size() != ls.size()) lmark.assign(ls.size(), 0);
        const double w = (double) std::max<int64_t>(1, n_windows - lw);
        lw = n_windows;
        std::vector<unsigned long long> d(ls.size());
        for (size_t i = 0; i < ls.size(); ++i) { d[i] = ls[i] - lmark[i]; lmark[i] = ls[i]; }
        double tp = 0, tw = 0, tb = 0, tx = 0;
        for (int l = 0; l < (int) NL_ && l < 64; ++l) {
            const unsigned long long* q = d.data() + l * 8;
            tp += q[0]; tw += q[1]; tb += q[2]; tx += q[3];
            std::fprintf(stderr, "kurhah pf layer %d: %.3f picks %.3f wanted %.3f MB moved %.3f MB wasted per window\n", l, q[0] / w,
                         q[1] / w, q[2] / w / 1e6, q[3] / w / 1e6);
        }
        std::fprintf(stderr, "kurhah pf layers total: %.3f picks %.3f wanted %.3f MB moved %.3f MB wasted per window\n", tp / w, tw / w,
                     tb / w / 1e6, tx / w / 1e6);
        for (int r = 0; r < 2; ++r) {   // weight bins (kernels.cu pfl_bin): picks / wanted
            std::fprintf(stderr, "kurhah pf bins rank%s:", r ? "1+" : "0");
            for (int b = 0; b < 16; ++b) std::fprintf(stderr, " %llu/%llu", d[512 + (r * 16 + b) * 2], d[512 + (r * 16 + b) * 2 + 1]);
            std::fprintf(stderr, "\n");
        }
    }
    unsigned long long st[6];
    if (ec_.pf_counters(st)) {   // the abortable prefetch, this request (deltas)
        static unsigned long long mark[6] = {};
        static int64_t mr = 0, mu = 0, mw = 0;
        unsigned long long d[6];
        for (int i = 0; i < 6; ++i) { d[i] = st[i] - mark[i]; mark[i] = st[i]; }
        const int64_t dr = ec_.pf_landed_routed - mr, du = ec_.pf_landed_unrouted - mu, dw = n_windows - mw;
        mr = ec_.pf_landed_routed; mu = ec_.pf_landed_unrouted; mw = n_windows;
        const double blob = (double) m_.experts().layer(1).blob_bytes, w = (double) std::max<int64_t>(1, dw);
        std::fprintf(stderr,
                     "kurhah prefetch this request: %.2f guesses copied per window (%.2f picks too late), %.2f landed complete "
                     "(%.2f routed, %.2f not), %.2f waited for in flight, %.2f stopped at the plan; wasted %.1f MB per window "
                     "(stopped copies %.1f + complete unrouted %.1f)\n",
                     d[0] / w, d[5] / w, d[1] / w, dr / w, du / w, d[4] / w, d[2] / w,
                     (d[3] + du * blob) / w / 1e6, d[3] / w / 1e6, du * blob / w / 1e6);
    }
}

}  // namespace kurhah
