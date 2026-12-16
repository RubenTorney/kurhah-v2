// The DeepSeek-V4.1 prompt path (ds_prefill.h). The order of operations is the window's layer sequence (ds_window.cpp layers());
// the chunking, the lending of the cache's tail and the expert streaming follow GlmPrefill (the GLM branch) and prefill.cpp.
#include "ds_prefill.h"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <future>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "ds_attn.h"
#include "ds_cpu_layer.h"
#include "ds_engram.h"
#include "ds_hc.h"
#include "ds_mmvq.h"
#include "ds_mmvq_mc.h"
#include "ds_ops.h"
#include "ds_pf_q6k_tc.h"
#include "ds_prefill_experts.h"
#include "ds_pf_f16.h"
#include "ds_router.h"
#include "ds_win_ops.h"
#include "glm_experts.h"
#include "tarkh_expert_file.h"
#include "ds_nat.h"
#include "routing_trace.h"
#include "scoped_device.h"

namespace kurhah {
namespace {
using Clock = std::chrono::steady_clock;

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("ds prefill: " + m); }
void ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}
constexpr int kG = 8;            // columns of one dense / hc / router call (the window's width)
constexpr int kTail = 127;       // the window keeps 127 earlier positions besides the row itself
constexpr size_t kPadTail = 4096;

struct Bump {
    uint8_t* base = nullptr;
    uint64_t at = 0;
    template <class T> T* take(uint64_t n) {
        at = (at + 255) & ~255ull;
        T* p = base ? (T*) (base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};
}  // namespace

struct DsPrefill::Impl {
    DsWindow& w;
    const DsModel& m;
    const DsDesc& d;
    DsPrefillOptions o;
    int64_t N, V, K, NE, NL, H, D, Q, G, OL, IH, FFS, GIN;
    cudaStream_t cs, copy = nullptr;
    // buffers (Mc rows)
    int32_t *tok = nullptr, *ids = nullptr, *src_dev = nullptr, *dst_dev = nullptr, *gs_dev = nullptr, *ng_dev = nullptr, *zero16 = nullptr;
    float *R, *x, *xn, *bo, *preA, *postA, *combA, *preF, *postF, *combF, *qa, *qr, *q, *kvraw, *ckv, *cgate, *iq, *iw, *att;
    float *split, *oap, *oa, *logits, *wts, *parts, *shared, *gate_s, *up_s, *blk_score;
    uint16_t* cur;
    uint8_t *hcs, *qs, *qn, *nat_xq, *gscratch, *grp_buf[2] = {nullptr, nullptr}, *flag_u8 = nullptr, *cand_flag = nullptr;
    int8_t* tarkh_xq = nullptr;
    float* tarkh_xs = nullptr;
    unsigned long long* gp_dev = nullptr;
    // MMQ mode (o.mmq): the kernels' workspace, the per-run bounds tables, the group buffers' per-layer slot stride
    uint8_t* pf_ws = nullptr;
    size_t pf_ws_bytes = 0;
    int32_t* pb_dev = nullptr;
    int32_t* h_pb = nullptr;
    // FAST mode (o.fast): the busy experts' FP16 GEMMs (ds_pf_f16.h): the decoded weights of one expert (gate | up, down), one
    // piece of its rows (activations, gate | up sums, h, outputs), cuBLAS and its workspace
    cublasHandle_t blas = nullptr;
    __half *f16_wgu = nullptr, *f16_wd = nullptr, *f16_x = nullptr, *f16_h = nullptr;
    float *f16_gu = nullptr, *f16_y = nullptr;
    uint8_t* blas_ws = nullptr;
    static constexpr uint64_t kBlasWs = 32ull << 20;
    // the dense weights' FP16 GEMMs: one decoded weight (the largest: q_b 32768 x 1280, out_b 5120 x 8192) and a piece of activations
    static constexpr uint64_t kW16 = 48ull << 20, kX16 = 32ull << 20;   // halves
    __half *d16_w = nullptr, *d16_x = nullptr;
    float* logits_all = nullptr;   // the router's logits of a whole chunk (FAST: one SGEMM)
    float *hc_raw = nullptr, *hc_mix = nullptr;
    static constexpr int kEB = 256;   // FAST: rows per Engram GEMM block
    __half* eng_w16 = nullptr;
    float* eng_kv = nullptr;
    uint8_t* eng_sc = nullptr;   // FAST: the mHC mixes of a whole chunk (before / after the RMS factor)
    int64_t fat_experts = 0, fat_entries = 0;
    // the per-row state that crosses layers (bases; the chunk views below point into them): the chunk's rows in the chunk-major
    // order, the whole prompt's in the layer-major order
    int32_t* g_tok = nullptr;
    float *g_R = nullptr, *g_preA = nullptr, *g_postA = nullptr, *g_combA = nullptr, *g_preF = nullptr, *g_postF = nullptr, *g_combF = nullptr;
    std::vector<int32_t*> g_topk, g_ntop;
    uint8_t* g_cand_flag = nullptr;
    std::vector<char> topk_dec;   // selection i belongs to a decoder index source (tail rows only)
    int64_t tail_c0 = 0;          // the first row of the last chunk (the decoder's arrays start there)
    // the layer buffers (layer-major): the experts of a layer streamed once per prompt, the next layer's while this one computes
    uint8_t* lb[2] = {nullptr, nullptr};
    uint64_t lb_cap = 0;
    int64_t lb_layer[2] = {-1, -1};
    bool lb_free_rec[2] = {false, false};
    std::vector<int32_t> lb_slot[2];
    cudaStream_t pre = nullptr, pre_cold = nullptr;
    cudaEvent_t lb_ready[2] = {nullptr, nullptr}, lb_free[2] = {nullptr, nullptr}, lb_cold[2] = {nullptr, nullptr};
    struct ColdPending { int32_t e; int slot; int32_t lbslot; };
    std::vector<ColdPending> cold_pending;   // the next layer's disk-tier experts, read while this layer computes
    std::vector<int> cold_release;           // ring slots copied out on pre_cold (event cold_done), released at the next finish_cold
    cudaEvent_t cold_done = nullptr;
    bool lb_cold_rec[2] = {false, false};
    int64_t cold_layer = -1;
    int64_t n_prompt = 0;   // rows of the whole prompt
    // --trace-routing (o.trace): the prompt's entries, [row][layer][rank] over the whole prompt, filled by experts_layer for the
    // (row, layer) pairs the prefill computes (the others keep class 3); the norms and weights of a layer's rows go through host copies
    bool tr_on = false;
    int64_t tr_c0 = 0;                  // the first prompt row of the chunk being run
    std::vector<int32_t> tr_ids;
    std::vector<uint8_t> tr_cls;
    std::vector<float> tr_w, tr_n;
    std::vector<float> h_tr_w, h_tr_n;  // host copies of one layer's weights and norms (the chunk's rows [lo, M))
    float* tr_nrm_dev = nullptr;        // device: the output norms of one layer's entries (Mc * K)
    float* eng_dev = nullptr;   // the chunk's Engram rows of one Engram layer (device)
    // dense Q6_K on tensor cores (o.dense_tc): the q8_1 of a whole chunk's columns, the out-LoRA / shared-expert intermediates of the
    // whole chunk
    uint8_t* qbig = nullptr;
    float *oap_all = nullptr, *oa_all = nullptr, *gate_all = nullptr, *up_all = nullptr;
    bool dtc = false;
    std::vector<int32_t*> topk, ntop;
    ds::Scratch sc;
    ds::Cand cand;
    // host (pinned)
    int32_t *h_ids = nullptr, *h_src = nullptr, *h_dst = nullptr, *h_gs = nullptr, *h_ng = nullptr;
    unsigned long long* h_gp = nullptr;
    int64_t host_cap = 0;
    cudaEvent_t copied[2] = {nullptr, nullptr}, used[2] = {nullptr, nullptr}, done_ev = nullptr;
    ds::Rope rope0, rope1;
    ds::Geom ag;
    int64_t Mc = 0;
    size_t gblob = 0;
    DsPrefillStats* stats = nullptr;
    int64_t cand_src = -1;
    int kEncoder = 0;   // the last KV-owner layer (20): layers below it are the encoder, it owns the first decoder compressor
    int dev_id = 0;
    int64_t l_begin = 0, l_end = 0;

    Impl(DsWindow& w_, const DsModel& m_, DsPrefillOptions o_, int dev = 0) : w(w_), m(m_), d(m_.desc()), o(o_), dev_id(dev) {
        N = d.n_embd; V = d.n_vocab; K = d.k; NE = d.n_expert; NL = d.n_layers; H = d.n_head; D = d.head_dim; Q = d.q_lora;
        G = d.o_groups; OL = d.o_lora; IH = d.idx_heads; FFS = d.n_ff_exp * d.n_shared; GIN = H * D / G;
        l_begin = (w.is_split() && dev == 1) ? w.split_layer() : 0;
        l_end = (w.is_split() && dev == 0) ? w.split_layer() : NL;
        cs = w.stream_gpu(dev);
        ag = w.ag_;
        rope0 = w.rope0_;
        rope1 = w.rope1_;
        cand_src = d.cand_src;
        for (int64_t l = 0; l < NL; ++l) if (d.layer[(size_t) l].kv_owner) kEncoder = (int) l;
        o.chunk = std::max<int64_t>(o.chunk, (int64_t) kTail * (NL - 1 - kEncoder) + kTail + 1);   // the last chunk holds the decoder chain
    }

    // ---- sizing: the per-row state that crosses layers for Mg rows (the chunk, or the whole prompt in the layer-major order), the
    // scratch of a chunk of Ms rows, 2 layer buffers of lbb bytes; with a base, the pointers carved from it ----
    uint64_t carve(int64_t Mg, int64_t Ms, uint64_t lbb, uint8_t* base) {
        Bump b{base};
        const uint64_t Mu = (uint64_t) Ms, Mgu = (uint64_t) Mg, sub = (uint64_t) o.sub;
        g_tok = b.take<int32_t>(Mgu);
        g_R = b.take<float>(Mgu * 4 * N);
        g_preA = b.take<float>(Mgu * 4); g_postA = b.take<float>(Mgu * 4); g_combA = b.take<float>(Mgu * 16);
        g_preF = b.take<float>(Mgu * 4); g_postF = b.take<float>(Mgu * 4); g_combF = b.take<float>(Mgu * 16);
        g_topk.assign((size_t) w.n_topk_, nullptr);
        g_ntop.assign((size_t) w.n_topk_, nullptr);
        // the decoder's selections and candidate flags exist on the last chunk's rows only (the decoder runs there): Ms rows from
        // tail_c0 on, not the whole prompt's (the flags are ~33 KB a row at 264k cells)
        const uint64_t Mt = std::min(Mgu, Mu);
        topk_dec.assign((size_t) w.n_topk_, 0);
        for (int64_t l = 0; l < NL; ++l)
            if (d.layer[(size_t) l].idx_owner && l >= kEncoder && w.topk_idx_[(size_t) l] >= 0) topk_dec[(size_t) w.topk_idx_[(size_t) l]] = 1;
        for (int i = 0; i < w.n_topk_; ++i) {
            const uint64_t rows_i = topk_dec[(size_t) i] ? Mt : Mgu;
            g_topk[(size_t) i] = b.take<int32_t>(rows_i * ag.top_k);
            g_ntop[(size_t) i] = b.take<int32_t>(rows_i);
        }
        if (cand_src >= 0) {
            cand.flag_stride = w.cand_.flag_stride;
            g_cand_flag = b.take<uint8_t>(Mt * (uint64_t) cand.flag_stride);
        }
        // the scratch of one chunk
        x = b.take<float>(Mu * N); xn = b.take<float>(Mu * N); bo = b.take<float>(Mu * N);
        hcs = b.take<uint8_t>(ds::ds_hc_scratch_bytes((int) N, kG));
        qa = b.take<float>(Mu * Q); qr = b.take<float>(Mu * Q); q = b.take<float>(Mu * H * D); kvraw = b.take<float>(Mu * D);
        ckv = b.take<float>(Mu * D); cgate = b.take<float>(Mu * D); cur = b.take<uint16_t>(Mu * D);
        iq = b.take<float>(Mu * IH * ds::kIdxDim); iw = b.take<float>(Mu * IH); att = b.take<float>(Mu * H * D);
        split = b.take<float>((uint64_t) kG * H * D); oap = b.take<float>((uint64_t) G * kG * OL); oa = b.take<float>((uint64_t) kG * G * OL);
        const uint64_t slot = std::max<uint64_t>({ds::ds_q8_1_bytes((int) N, kG), (uint64_t) kG * ds::ds_nat_q8_1_bytes((int) N, 1),
                                                   ds::ds_q8_1_bytes((int) GIN, (int) (G * kG)), (uint64_t) G * kG * ds::ds_nat_q8_1_bytes((int) GIN, 1),
                                                   ds::ds_q8_1_bytes((int) Q, kG), ds::ds_q8_1_bytes((int) (G * OL), kG), ds::ds_q8_1_bytes((int) FFS, kG),
                                                   (uint64_t) kG * ds::ds_nat_q8_1_bytes((int) FFS, 1), (uint64_t) kG * ds::ds_nat_q8_1_bytes((int) (G * OL), 1)});
        qs = b.take<uint8_t>(slot); qn = b.take<uint8_t>(slot);
        if (cand_src >= 0) {
            blk_score = b.take<float>(sub * (uint64_t) cand.flag_stride);
            cand.blk_score = blk_score;
        }
        sc.score_stride = w.sc_.score_stride;
        sc.idx_scores = b.take<float>(sub * (uint64_t) std::max(1, sc.score_stride));
        sc.att = b.take<float>(ds::scratch_att_bytes(ag, (int) sub) / 4);
        sc.partial = b.take<float>(ds::scratch_partial_bytes(ag, (int) sub) / 4);
        sc.part_ml = b.take<float>(ds::scratch_ml_bytes(ag, (int) sub) / 4);
        if (ag.di) sc.dec = b.take<uint16_t>(ds::scratch_dec_bytes(ag, (int) sub) / 2);
        logits = b.take<float>((uint64_t) kG * NE); wts = b.take<float>(Mu * K); ids = b.take<int32_t>(Mu * K);
        parts = b.take<float>(Mu * K * N); shared = b.take<float>(Mu * N);
        gate_s = b.take<float>((uint64_t) kG * FFS); up_s = b.take<float>((uint64_t) kG * FFS);
        nat_xq = b.take<uint8_t>(Mu * (N / 32) * 36);
        if (w.tarkh_experts_) {
            o.mmq = false;
            tarkh_xq = b.take<int8_t>(Mu * N);
            tarkh_xs = b.take<float>(Mu);
        }
        const uint64_t g_scr_b = glm::glm_expert_scratch_bytes((int64_t) (Mu * K), d.n_ff_exp);
        const uint64_t t_scr_b = w.tarkh_experts_ ? (uint64_t) tarkh::tarkh_expert_scratch_bytes((int) (Mu * K), (int) d.n_ff_exp) : 0ull;
        gscratch = b.take<uint8_t>(std::max(g_scr_b, t_scr_b));
        gp_dev = b.take<unsigned long long>((uint64_t) NE + 1);
        gs_dev = b.take<int32_t>((uint64_t) NE + 2);
        ng_dev = b.take<int32_t>((uint64_t) NE / std::max(1, o.group) + 4);
        src_dev = b.take<int32_t>(Mu * K); dst_dev = b.take<int32_t>(Mu * K);
        zero16 = b.take<int32_t>(16);
        eng_dev = w.n_eng_ > 0 ? b.take<float>(Mu * (uint64_t) w.eng_in_) : nullptr;
        dtc = o.dense_tc && !o.cpu_lane;
        if (dtc) {
            const uint64_t qb = std::max<uint64_t>({ds::ds_q8_1_bytes((int) N, (int) Mu), ds::ds_q8_1_bytes((int) Q, (int) Mu),
                                                     ds::ds_q8_1_bytes((int) GIN, (int) (G * Mu)), ds::ds_q8_1_bytes((int) (G * OL), (int) Mu),
                                                     ds::ds_q8_1_bytes((int) FFS, (int) Mu)});
            qbig = b.take<uint8_t>(qb);
            oap_all = b.take<float>(Mu * G * OL); oa_all = b.take<float>(Mu * G * OL);
            gate_all = b.take<float>(Mu * FFS); up_all = b.take<float>(Mu * FFS);
        }
        gblob = (size_t) ((m.experts().max_blob() + 255) & ~255ull) + kPadTail;
        if (o.mmq) {
            // the group buffers' slots at a stride both block sizes divide (one run per group); the workspace sized for the most
            // entries one run may carry (every entry of the chunk)
            pf_ws_bytes = 0;
            const ExpertArena& A = m.experts();
            for (int64_t l = 0; l < NL; ++l) {
                const ExpertLayer& X = A.layer(l);
                const glm::GlmExpertLayout EL = glm::glm_expert_layout((int) X.gate_type, (int) X.down_type, N, d.n_ff_exp);
                gblob = std::max(gblob, ds::pf_slot_stride(EL));
                ds::PfConfig c;
                c.L = EL;
                c.cap_rows = Mu * K;
                c.cap_slots = 64;
                pf_ws_bytes = std::max(pf_ws_bytes, ds::pf_workspace_bytes(c));
            }
            pf_ws = b.take<uint8_t>(pf_ws_bytes);
            pb_dev = b.take<int32_t>((uint64_t) 2 * NE + 64);
        }
        if (o.fast) {
            const uint64_t FF = (uint64_t) d.n_ff_exp, R = (uint64_t) o.fat_piece, Nu = (uint64_t) N;
            f16_wgu = b.take<__half>(2 * FF * Nu);
            f16_wd = b.take<__half>(FF * Nu);
            f16_x = b.take<__half>(R * Nu);
            f16_h = b.take<__half>(R * FF);
            f16_gu = b.take<float>(R * 2 * FF);
            f16_y = b.take<float>(R * Nu);
            blas_ws = b.take<uint8_t>(kBlasWs);
            d16_w = b.take<__half>(kW16);
            d16_x = b.take<__half>(kX16);
            logits_all = b.take<float>(Mu * NE);
            if (w.n_eng_ > 0) {   // the Engram kv projection's FP16 weight, kEB rows of kv and the update's scratch
                eng_w16 = b.take<__half>((uint64_t) (ds::kHc + 1) * N * (uint64_t) w.eng_in_);
                eng_kv = b.take<float>((uint64_t) kEB * (ds::kHc + 1) * N);
                eng_sc = b.take<uint8_t>(ds::ds_engram_scratch_bytes((int) N, (int) w.eng_in_, kEB));
            }
            hc_raw = b.take<float>(Mu * ds::kHcMix);
            hc_mix = b.take<float>(Mu * ds::kHcMix);
        }
        for (int i = 0; i < 2; ++i) grp_buf[i] = b.take<uint8_t>((uint64_t) o.group * gblob);
        lb_cap = lbb;
        for (int i = 0; i < 2; ++i) lb[i] = lbb ? b.take<uint8_t>(lbb) : nullptr;
        set_views(0);
        return b.at + 256;
    }
    // the chunk views of the per-row state: rows from c0 on
    void set_views(int64_t c0) {
        const uint64_t r = (uint64_t) c0;
        auto at = [&](auto* p, uint64_t stride) { return p ? p + r * stride : p; };
        tok = at(g_tok, 1);
        R = at(g_R, 4 * (uint64_t) N);
        preA = at(g_preA, 4); postA = at(g_postA, 4); combA = at(g_combA, 16);
        preF = at(g_preF, 4); postF = at(g_postF, 4); combF = at(g_combF, 16);
        topk.assign(g_topk.size(), nullptr);
        ntop.assign(g_ntop.size(), nullptr);
        const uint64_t rt = c0 >= tail_c0 ? (uint64_t) (c0 - tail_c0) : 0;   // the decoder's tail-only arrays (not read before tail_c0)
        auto at_t = [&](auto* p, uint64_t stride) { return p ? p + rt * stride : p; };
        for (size_t i = 0; i < g_topk.size(); ++i) {
            topk[i] = topk_dec[i] ? at_t(g_topk[i], (uint64_t) ag.top_k) : at(g_topk[i], (uint64_t) ag.top_k);
            ntop[i] = topk_dec[i] ? at_t(g_ntop[i], 1) : at(g_ntop[i], 1);
        }
        if (cand_src >= 0) {
            cand_flag = at_t(g_cand_flag, (uint64_t) cand.flag_stride);
            cand.flag = cand_flag;
        }
    }

    // ---- the layer buffers (layer-major order) ----
    // rows of layer l that run its FFN (the whole prompt for the encoder, the truncated decoder's rows from layer 20 on)
    bool seg_final = true;   // the segment being run is the prompt's last (DsPrefill::run): only it runs the decoder
    int64_t ffn_rows(int64_t l) const {
        if (l < kEncoder) return n_prompt;
        if (!seg_final) return 0;
        if (l == NL - 1) return 0;
        if (o.compact_keep > 0) return std::min<int64_t>(n_prompt, o.compact_keep);
        return std::min<int64_t>(n_prompt, (int64_t) kTail * (NL - 1 - l));
    }
    // every warm (RAM) expert of layer l outside the VRAM cache into layer buffer l & 1, on the stream `pre`, after the layer that
    // used the buffer before is done with it. Only when the layer's entries make (almost) every expert routed (rows * k >= 4 x the
    // expert count: P(an expert is unused) <= e^-4); otherwise its experts go through the group buffers as routed.
    void prestage(int64_t l) {
        if (l >= l_end) return;
        const int b = (int) (l & 1);
        lb_layer[b] = -1;
        if (!lb[b] || ffn_rows(l) * K < 4 * NE) return;
        const ExpertArena& A = m.experts();
        const ExpertLayer& X = A.layer(l);
        const uint64_t stride = (X.blob_bytes + 255) & ~255ull;
        if (lb_free_rec[b]) ok(cudaStreamWaitEvent(pre, lb_free[b], 0), "layer buffer reuse");
        lb_slot[b].assign((size_t) NE, -1);
        int32_t n = 0;
        for (int32_t e = 0; e < NE; ++e) {
            if (resident_ptr(l, e) || A.is_cold(l, e)) continue;
            if ((uint64_t) (n + 1) * stride > lb_cap) break;
            ok(cudaMemcpyAsync(lb[b] + (uint64_t) n * stride, A.host_blob(l, e), X.blob_bytes, cudaMemcpyHostToDevice, pre), "layer prestage");
            lb_slot[b][(size_t) e] = n++;
            ++stats->experts_streamed;
            ++stats->experts_prestaged;
            stats->bytes_streamed += X.blob_bytes;
        }
        ok(cudaEventRecord(lb_ready[b], pre), "layer prestaged");
        lb_layer[b] = l;
        // the layer's disk-tier experts (cold: in neither the RAM nor the VRAM cache; the lent cache's VRAM-only experts are among
        // them): reads issued now, copied into the layer buffer by finish_cold() at the end of this layer's host loop, so each is
        // read once per prompt instead of once per chunk. Bounded by the tier's ring (the rest go through the group buffers).
        DiskTier* tier = m.tier();
        cold_pending.clear();
        cold_layer = l;
        // KURHAH_DS_PF_COLD=0: off (the group path then reads them per chunk)
        static const bool cold_on = [] { const char* v = std::getenv("KURHAH_DS_PF_COLD"); return !v || std::atoi(v) != 0; }();
        if (!tier || !cold_on) return;
        const int cap = std::min(tier->ring_slots() / 3, tier->free_slots() - 24);   // leave slots for the group path (a full ring waits forever)
        for (int32_t e = 0; e < NE && (int) cold_pending.size() < cap; ++e) {
            if (resident_ptr(l, e) || !A.is_cold(l, e)) continue;
            if ((uint64_t) (n + 1) * stride > lb_cap) break;
            int ts = tier->request(l, e, false);
            while (ts < 0) { tier->pump(); ts = tier->request(l, e, false); }
            cold_pending.push_back({e, ts, n++});
        }
    }
    // the reads issued by prestage(l) into the layer buffer (stream pre_cold), then the ring slots back
    void release_cold() {   // the slots of the previous finish_cold, once their copies are done
        if (cold_release.empty()) return;
        ok(cudaEventSynchronize(cold_done), "cold copies");
        for (int sl : cold_release) m.tier()->release(sl);
        cold_release.clear();
    }
    void finish_cold(int64_t l) {
        release_cold();
        if (cold_layer != l || l >= l_end) return;
        const int b = (int) (l & 1);
        lb_cold_rec[b] = false;
        DiskTier* tier = m.tier();
        if (lb_layer[b] == l && tier && !cold_pending.empty()) {
            const ExpertLayer& X = m.experts().layer(l);
            const uint64_t stride = (X.blob_bytes + 255) & ~255ull;
            if (lb_free_rec[b]) ok(cudaStreamWaitEvent(pre_cold, lb_free[b], 0), "layer buffer reuse");
            for (const ColdPending& c : cold_pending) {
                tier->wait(c.slot);
                const DiskTier::Blob bl = tier->blob(c.slot);
                uint8_t* dst = lb[b] + (uint64_t) c.lbslot * stride;
                ok(cudaMemcpyAsync(dst, bl.gate, X.gate_bytes, cudaMemcpyHostToDevice, pre_cold), "cold prestage");
                ok(cudaMemcpyAsync(dst + X.gate_bytes, bl.up, X.up_bytes, cudaMemcpyHostToDevice, pre_cold), "cold prestage");
                ok(cudaMemcpyAsync(dst + X.gate_bytes + X.up_bytes, bl.down, X.down_bytes, cudaMemcpyHostToDevice, pre_cold), "cold prestage");
                lb_slot[b][(size_t) c.e] = c.lbslot;
                ++stats->experts_streamed;
                ++stats->experts_prestaged;
                ++stats->cold_streamed;
                stats->bytes_streamed += X.blob_bytes;
            }
            // no host sync (it waited behind the next layer's bulk copies on the link and starved the GPU): the layer's experts wait
            // for lb_cold, the ring slots go back at the next call once these copies are done
            ok(cudaEventRecord(lb_cold[b], pre_cold), "cold prestaged");
            lb_cold_rec[b] = true;
            ok(cudaEventRecord(cold_done, pre_cold), "cold copies");
            for (const ColdPending& c : cold_pending) cold_release.push_back(c.slot);
        } else if (tier)
            for (const ColdPending& c : cold_pending) { tier->wait(c.slot); tier->release(c.slot); }
        cold_pending.clear();
        cold_layer = -1;
    }
    const uint8_t* staged_ptr(int64_t l, int32_t e) const {
        const int b = (int) (l & 1);
        if (lb_layer[b] != l) return nullptr;
        const int32_t s = lb_slot[b][(size_t) e];
        if (s < 0) return nullptr;
        const uint64_t stride = (m.experts().layer(l).blob_bytes + 255) & ~255ull;
        return lb[b] + (uint64_t) s * stride;
    }
    void layer_done(int64_t l) {   // the layer's last expert kernels are enqueued: its buffer may take layer l + 2
        const int b = (int) (l & 1);
        if (lb_layer[b] != l) return;
        ok(cudaEventRecord(lb_free[b], cs), "layer buffer free");
        lb_free_rec[b] = true;
    }

    void alloc_host(int64_t cap_entries) {
        if (cap_entries <= host_cap) return;
        for (void* p : {(void*) h_ids, (void*) h_src, (void*) h_dst, (void*) h_gs, (void*) h_ng, (void*) h_gp})
            if (p) cudaFreeHost(p);
        host_cap = cap_entries;
        ok(cudaHostAlloc((void**) &h_ids, (size_t) cap_entries * 4, cudaHostAllocPortable), "pinned");
        ok(cudaHostAlloc((void**) &h_src, (size_t) cap_entries * 4, cudaHostAllocPortable), "pinned");
        ok(cudaHostAlloc((void**) &h_dst, (size_t) cap_entries * 4, cudaHostAllocPortable), "pinned");
        ok(cudaHostAlloc((void**) &h_gs, (size_t) (NE + 2) * 4, cudaHostAllocPortable), "pinned");
        ok(cudaHostAlloc((void**) &h_ng, (size_t) (NE + 4) * 4, cudaHostAllocPortable), "pinned");
        ok(cudaHostAlloc((void**) &h_gp, (size_t) (NE + 1) * 8, cudaHostAllocPortable), "pinned");
        if (o.mmq && !h_pb) ok(cudaHostAlloc((void**) &h_pb, (size_t) (2 * NE + 64) * 4, cudaHostAllocPortable), "pinned");
    }

    // ---- small helpers ----
    template <class F> void groups(int64_t r0, int64_t r1, F&& f) {
        for (int64_t r = r0; r < r1; r += kG) f(r, (int) std::min<int64_t>(kG, r1 - r));
    }
    // FAST mode: the row-wise glue (mHC mixes / pre / post, norms) on every row of the range at once instead of groups of 8
    // KURHAH_DS_PF_FAST_MASK (measurement, default 15): bit 1 the dense FP16 GEMMs, 2 the row-wise glue on all rows (mHC SGEMM), 4 the router SGEMM, 8 the Engram GEMM
    int fast_mask = [] { const char* v = std::getenv("KURHAH_DS_PF_FAST_MASK"); return v ? std::atoi(v) : 15; }();
    bool fast_rows() const { return o.fast && (fast_mask & 2) && !w.hcp_.di; }
    template <class F> void rows_when(bool all, int64_t r0, int64_t r1, F&& f) {
        if (all) {
            if (r1 > r0) f(r0, (int) (r1 - r0));
        } else groups(r0, r1, f);
    }
    template <class F> void rows(int64_t r0, int64_t r1, F&& f) { rows_when(fast_rows(), r0, r1, f); }
    // the mHC mixes of n rows: the window's kernel (n <= 8), or FAST: hc_fn . R by one FP32 SGEMM, the RMS factor per row, the coefficients
    void hc_mixes(const float* Rr, const ds::DsHcWeights& hw, int n, float* pre, float* post, float* comb) {
        if (!fast_rows()) {
            ds::ds_hc_mixes(Rr, hw, w.hcp_, (int) N, n, pre, post, comb, hcs, cs);
            return;
        }
        const int n_tot = ds::kHc * (int) N;
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, ds::kHcMix, n, n_tot, &one, hw.fn, n_tot, Rr, n_tot, &zero, hc_raw, ds::kHcMix) !=
            CUBLAS_STATUS_SUCCESS)
            fail("cublasSgemm (mHC mixes)");
        ds::pf_hc_rowscale(Rr, n_tot, n, w.hcp_.eps_rms, hc_raw, ds::kHcMix, hc_mix, cs);
        ds::ds_hc_coefs(hc_mix, hw, w.hcp_, n, pre, post, comb, cs);
    }
    // dense product y[r] = W x[r] for rows [r0, r1), groups of 8 columns, on the window's kernels (Q6_K: the reference MMVQ, the
    // multi-column form; others: native_mmvq). Quantization per group.
    // FAST mode: y[n][n_out] = x[n][n_in] . W^T for a Q4_K / Q5_K weight: W decoded to FP16, x converted to FP16 in pieces, cuBLAS
    // with FP32 sums (Project Maya's dense prompt GEMMs; not the window's q8_1 MMVQ arithmetic)
    void gemm16(int type, const void* wdata, const float* xin, int n_in, int n_out, float* y, int n) {
        if (n <= 0) return;
        if ((uint64_t) n_out * (uint64_t) n_in > kW16) fail("a dense weight is larger than the FP16 scratch");
        ds::pf16_dequant(type, wdata, n_out, n_in, d16_w, cs);
        const int pr = (int) std::max<uint64_t>(1, kX16 / (uint64_t) n_in);
        const float one = 1.0f, zero = 0.0f;
        for (int p0 = 0; p0 < n; p0 += pr) {
            const int np = std::min(pr, n - p0);
            ds::pf16_convert(xin + (size_t) p0 * n_in, (int64_t) np * n_in, d16_x, cs);
            if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, np, n_in, &one, d16_w, CUDA_R_16F, n_in, d16_x, CUDA_R_16F, n_in, &zero,
                             y + (size_t) p0 * n_out, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                fail("cublasGemmEx (dense)");
        }
    }
    bool fast_dense(int type) const { return o.fast && (fast_mask & 1) && ds::pf16_dense_ok(type); }
    void dense(const DTensor& wt, const float* xin, int n_in, int n_out, float* y, int64_t r0, int64_t r1) {
        if (fast_dense(wt.type)) {
            gemm16(wt.type, wt.data, xin + (size_t) r0 * n_in, n_in, n_out, y + (size_t) r0 * n_out, (int) (r1 - r0));
            return;
        }
        // every column at once on tensor cores (each column's bits unchanged); below 8 blocks per row (q_b) the multi-column
        // kernel is faster (primitive bench 2026-10-20)
        if (dtc && r1 > r0 && (wt.type == 14 || ds::ds_nat_mmvq_supported(wt.type))) {
            dense_all(wt, xin + (size_t) r0 * n_in, n_in, n_out, y + (size_t) r0 * n_out, (int) (r1 - r0));
            return;
        }
        groups(r0, r1, [&](int64_t r, int n) {
            if (wt.type == 14) {
                ds::ds_quantize_q8_1(xin + (size_t) r * n_in, qs, n_in, n, cs);
                ds::ds_q6k_mmvq_mc(wt.data, qs, y + (size_t) r * n_out, n_in, n_out, n, cs);
            } else {
                ds::ds_nat_quantize_q8_1(xin + (size_t) r * n_in, qn, n_in, n, cs);
                ds::ds_nat_mmvq(wt.type, wt.data, qn, y + (size_t) r * n_out, n_in, n_out, n, cs);
            }
        });
    }
    // a compressor / indexer projection for rows [r0, r1): BF16 as DeepSeek ships it (gemv_bf16), or quantized through dense()
    void proj(const DTensor& wt, const float* xin, int n_in, int n_out, float* y, int64_t r0, int64_t r1) {
        if (wt.type == 30) ds::gemv_bf16((const uint16_t*) wt.data, xin + (size_t) r0 * n_in, y + (size_t) r0 * n_out, n_in, n_out, (int) (r1 - r0), cs);
        else dense(wt, xin, n_in, n_out, y, r0, r1);
    }
    static uint64_t rowbytes_of(int type, int n_in) {
        if (type == 14) return (uint64_t) (n_in / 256) * 210;
        return (uint64_t) ds::ds_nat_weight_bytes(type, n_in, 1);
    }
    // the grouped output LoRA for rows [r0, r1) of att -> bo
    void out_proj(const DsLayerT& L, int64_t r0, int64_t r1) {
        const bool q6_out = L.out_a.type == 14 && L.out_b.type == 14;
        if (dtc && r1 > r0 && (q6_out || (ds::ds_nat_mmvq_supported(L.out_a.type) && ds::ds_nat_mmvq_supported(L.out_b.type)))) {
            // all rows at once: split into q (free after the attention), the G group products, merge, out_b. Q6_K: tensor cores
            // (ds_q6k_tc); Q5_K / Q8_0 (the new GGUF's attn_output_a/b): the ds_nat wide form, 32 columns per weight pass
            const int n = (int) (r1 - r0);
            float* sp = q;
            ds::ds_group_split(att + (size_t) r0 * H * D, sp, (int) G, n, (int) GIN, cs);
            if (fast_dense(L.out_a.type)) {   // FAST: the G group products as FP16 GEMMs
                const uint64_t rb = rowbytes_of(L.out_a.type, (int) GIN);
                for (int g = 0; g < G; ++g)
                    gemm16(L.out_a.type, (const uint8_t*) L.out_a.data + (uint64_t) g * OL * rb, sp + (size_t) g * n * GIN, (int) GIN, (int) OL,
                           oap_all + (size_t) g * n * OL, n);
            } else if (q6_out) {
                const uint64_t rb = rowbytes_of(L.out_a.type, (int) GIN), col_q = ds::ds_q8_1_bytes((int) GIN, 1);
                ds::ds_quantize_q8_1(sp, qbig, (int) GIN, (int) G * n, cs);
                for (int g = 0; g < G; ++g)
                    ds::ds_q6k_tc((const uint8_t*) L.out_a.data + (uint64_t) g * OL * rb, qbig + (uint64_t) g * n * col_q, oap_all + (size_t) g * n * OL,
                                  (int) GIN, (int) OL, n, cs);
            } else {
                // columns of the G groups contiguous (group g: columns g*n .. g*n+n-1), as the Q6_K path lays them out
                const uint64_t rb = rowbytes_of(L.out_a.type, (int) GIN), col_q = ds::ds_nat_q8_1_bytes((int) GIN, 1);
                ds::ds_nat_quantize_q8_1(sp, qbig, (int) GIN, (int) G * n, cs);
                for (int g = 0; g < G; ++g)
                    ds::ds_nat_mmvq_wide(L.out_a.type, (const uint8_t*) L.out_a.data + (uint64_t) g * OL * rb, qbig + (uint64_t) g * n * col_q,
                                         oap_all + (size_t) g * n * OL, (int) GIN, (int) OL, n, cs);
            }
            ds::ds_group_merge(oap_all, oa_all, (int) G, n, (int) OL, cs);
            dense_all(L.out_b, oa_all, (int) (G * OL), (int) N, bo + (size_t) r0 * N, n);
            return;
        }
        groups(r0, r1, [&](int64_t r, int n) {
            ds::ds_group_split(att + (size_t) r * H * D, split, (int) G, n, (int) GIN, cs);
            const uint64_t rb = rowbytes_of(L.out_a.type, (int) GIN);
            const uint64_t col_q = L.out_a.type == 14 ? ds::ds_q8_1_bytes((int) GIN, 1) : (uint64_t) ds::ds_nat_q8_1_bytes((int) GIN, 1);
            if (L.out_a.type == 14) ds::ds_quantize_q8_1(split, qs, (int) GIN, (int) G * n, cs);
            else
                for (int g = 0; g < G; ++g) ds::ds_nat_quantize_q8_1(split + (size_t) g * n * GIN, qn + (uint64_t) g * n * col_q, (int) GIN, n, cs);
            for (int g = 0; g < G; ++g) {
                const uint8_t* wg = (const uint8_t*) L.out_a.data + (uint64_t) g * OL * rb;
                float* yg = oap + (size_t) g * n * OL;
                if (L.out_a.type == 14) ds::ds_q6k_mmvq_mc(wg, qs + (uint64_t) g * n * col_q, yg, (int) GIN, (int) OL, n, cs);
                else ds::ds_nat_mmvq(L.out_a.type, wg, qn + (uint64_t) g * n * col_q, yg, (int) GIN, (int) OL, n, cs);
            }
            ds::ds_group_merge(oap, oa, (int) G, n, (int) OL, cs);
            dense_one(L.out_b, oa, (int) (G * OL), (int) N, bo + (size_t) r * N, n);
        });
    }
    // n columns of a Q6_K product at once: ds_quantize_q8_1 (per column, the same q8_1) + ds_q6k_tc (bitwise ds_q6k_mmvq)
    // n columns at once, each column's bits unchanged: Q6_K on tensor cores (ds_q6k_tc) for K >= 2048, below that (q_b, 5 blocks per
    // row) the multi-column kernel 16 columns per weight pass (the tensor-core form is slower there, primitive bench 2026-10-20);
    // Q8_0 / Q5_K (the shared expert of most layers) 32 columns per weight pass
    void dense_all(const DTensor& wt, const float* xin, int n_in, int n_out, float* y, int n) {
        if (fast_dense(wt.type)) {
            gemm16(wt.type, wt.data, xin, n_in, n_out, y, n);
            return;
        }
        if (wt.type == 14) {
            ds::ds_quantize_q8_1(xin, qbig, n_in, n, cs);
            if (n_in >= 8 * 256) ds::ds_q6k_tc(wt.data, qbig, y, n_in, n_out, n, cs);
            else ds::ds_q6k_mmvq_mc_wide(wt.data, qbig, y, n_in, n_out, n, cs);
            return;
        }
        const uint64_t colq = ds::ds_nat_q8_1_bytes(n_in, 1);   // the q8_1 columns are contiguous: quantized 8 at a time
        for (int c = 0; c < n; c += 8) ds::ds_nat_quantize_q8_1(xin + (size_t) c * n_in, qbig + c * colq, n_in, std::min(8, n - c), cs);
        ds::ds_nat_mmvq_wide(wt.type, wt.data, qbig, y, n_in, n_out, n, cs);
    }
    void dense_one(const DTensor& wt, const float* xin, int n_in, int n_out, float* y, int n) {
        if (wt.type == 14) {
            ds::ds_quantize_q8_1(xin, qs, n_in, n, cs);
            ds::ds_q6k_mmvq_mc(wt.data, qs, y, n_in, n_out, n, cs);
        } else {
            ds::ds_nat_quantize_q8_1(xin, qn, n_in, n, cs);
            ds::ds_nat_mmvq(wt.type, wt.data, qn, y, n_in, n_out, n, cs);
        }
    }

    // ---- routed experts of one layer for rows [lo, M): streamed once, all rows of an expert together ----
    const uint8_t* resident_ptr(int64_t l, int32_t e) const {
        const size_t i = (size_t) (l * NE + e);
        const ExpertCache& ec = w.cache_for(l);
        return ec.resident_[i] ? m.experts().device_base() + ec.off_[i] : nullptr;
    }
    // The CPU lane (o.cpu_lane, the exactness mode): every expert that is not in the VRAM cache is computed on the CPU for all its rows,
    // in groups of 8 rows, with the window's own CPU rows (ds_cpu_layer_experts) - the window run with cpu_share256 = 256 does exactly
    // this, so the prefill is then bitwise the window on a model whose experts do not all fit the VRAM.
    void cpu_lane_layer(int64_t l, int64_t lo, int64_t M, const std::vector<std::vector<int32_t>>& ent) {
        const ExpertArena& A = m.experts();
        DiskTier* tier = m.tier();
        CpuPool* pool = w.pool_.get();
        if (!pool) fail("the CPU lane needs the window's CPU pool (run the window with a CPU share)");
        const int64_t rows = M - lo;
        const float clamp = d.clamp_exp[(size_t) l];
        std::vector<float> hx((size_t) rows * N), hout((size_t) kG * K * N);
        ok(cudaMemcpy(hx.data(), xn + (size_t) lo * N, hx.size() * 4, cudaMemcpyDeviceToHost), "cpu lane: rows");
        std::vector<char> cpu_e((size_t) NE, 0);
        for (int32_t e = 0; e < NE; ++e) cpu_e[(size_t) e] = !ent[(size_t) e].empty() && !resident_ptr(l, e);
        pool->set_active(true);
        for (int64_t r0 = 0; r0 < rows; r0 += kG) {
            const int n = (int) std::min<int64_t>(kG, rows - r0);
            const int32_t* gid = h_ids + (size_t) r0 * K;
            auto pick_warm = [&](int32_t e) { return cpu_e[(size_t) e] && !A.is_cold(l, e); };
            if (w.tarkh_experts_) {
                auto blob_of = [&](int32_t e) { return A.host_blob(l, e); };
                tarkh::tarkh_cpu_layer_experts(*pool, w.tarkh_xl_[(size_t) l], blob_of, hx.data() + (size_t) r0 * N, gid, n, (int) K, clamp, pick_warm, hout.data(), w.tarkh_rht_host(l));
            } else {
                ds_cpu_layer_experts(*pool, A, l, hx.data() + (size_t) r0 * N, gid, n, (int) K, N, d.n_ff_exp, clamp, pick_warm, hout.data());
            }
            for (int32_t e = 0; e < NE; ++e) {   // the cold experts of these rows, one read each
                if (!cpu_e[(size_t) e] || !A.is_cold(l, e)) continue;
                bool used_here = false;
                for (int i = 0; i < n * K && !used_here; ++i) used_here = gid[i] == e;
                if (!used_here) continue;
                int ts = tier->request(l, e, true);
                while (ts < 0) { tier->pump(); ts = tier->request(l, e, true); }
                tier->wait(ts);
                std::function<ExpertSrc(int32_t)> src = [&](int32_t) {
                    const DiskTier::Blob b = tier->blob(ts);
                    return ExpertSrc{b.gate, (size_t) (b.up - b.gate), b.down};
                };
                ds_cpu_layer_experts(*pool, A, l, hx.data() + (size_t) r0 * N, gid, n, (int) K, N, d.n_ff_exp, clamp, [&](int32_t x) { return x == e; }, hout.data(), &src);
                tier->release(ts);
            }
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < K; ++j)
                    if (cpu_e[(size_t) gid[i * K + j]])
                        ok(cudaMemcpyAsync(parts + (size_t) ((r0 + i) * K + j) * N, hout.data() + (size_t) (i * K + j) * N, (size_t) N * 4, cudaMemcpyHostToDevice, cs), "cpu rows");
            ok(cudaStreamSynchronize(cs), "cpu rows");   // hout is rewritten by the next group
        }
        pool->set_active(false);
    }

    // FAST mode: one busy expert's n entries (rows src_dev[e0..e0+n) of xn + lo, outputs to parts rows dst_dev[..]) as FP16 GEMMs:
    // its weights decoded once, then pieces of fat_piece rows: gather, gate|up GEMM, clamped SwiGLU, down GEMM, scatter
    void fat_expert(const glm::GlmExpertLayout& EL, const uint8_t* blob, int32_t e0, int32_t n, int64_t lo, float clamp) {
        if (n <= 0) return;
        const int FF = (int) d.n_ff_exp, Ni = (int) N;
        ds::pf16_dequant(EL.gu_type, blob, FF, N, f16_wgu, cs);
        ds::pf16_dequant(EL.gu_type, blob + EL.up_off, FF, N, f16_wgu + (size_t) FF * N, cs);
        ds::pf16_dequant(EL.d_type, blob + EL.down_off, N, FF, f16_wd, cs);
        const float one = 1.0f, zero = 0.0f;
        for (int p0 = 0; p0 < n; p0 += o.fat_piece) {
            const int np = std::min(o.fat_piece, n - p0);
            ds::pf16_gather(xn + (size_t) lo * N, src_dev + e0 + p0, np, Ni, f16_x, cs);
            if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * FF, np, Ni, &one, f16_wgu, CUDA_R_16F, Ni, f16_x, CUDA_R_16F, Ni, &zero, f16_gu,
                             CUDA_R_32F, 2 * FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                fail("cublasGemmEx (busy expert gate|up)");
            ds::pf16_swiglu(f16_gu, np, FF, clamp, f16_h, cs);
            if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, Ni, np, FF, &one, f16_wd, CUDA_R_16F, FF, f16_h, CUDA_R_16F, FF, &zero, f16_y,
                             CUDA_R_32F, Ni, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                fail("cublasGemmEx (busy expert down)");
            ds::pf16_scatter(f16_y, dst_dev + e0 + p0, np, Ni, parts, cs);
        }
        ++fat_experts;
        fat_entries += n;
    }

    void experts_layer(int64_t l, int64_t lo, int64_t M) {
        const ExpertArena& A = m.experts();
        const ExpertLayer& X = A.layer(l);
        DiskTier* tier = m.tier();
        const int64_t rows = M - lo, TK = rows * K;
        const glm::GlmExpertLayout EL = w.tarkh_experts_ ? glm::GlmExpertLayout{} : glm::glm_expert_layout((int) X.gate_type, (int) X.down_type, N, d.n_ff_exp);
        const float clamp = d.clamp_exp[(size_t) l];
        // routing to the host
        ok(cudaMemcpyAsync(h_ids, ids + (size_t) lo * K, (size_t) TK * 4, cudaMemcpyDeviceToHost, cs), "routing");
        if (tr_on) {   // the routing trace takes the layer's router weights of these rows along (synchronized below)
            h_tr_w.resize((size_t) TK);
            ok(cudaMemcpyAsync(h_tr_w.data(), wts + (size_t) lo * K, (size_t) TK * 4, cudaMemcpyDeviceToHost, cs), "trace weights");
        }
        ok(cudaStreamSynchronize(cs), "routing");
        std::vector<std::vector<int32_t>> ent((size_t) NE);   // the entries (row * K + slot, relative to lo) of each expert
        for (int64_t i = 0; i < TK; ++i) {
            const int32_t e = h_ids[i];
            if (e < 0 || e >= NE) fail("a routed expert id is out of range");
            ent[(size_t) e].push_back((int32_t) i);
        }
        std::vector<int32_t> order;   // the experts the GPU computes
        for (int32_t e = 0; e < NE; ++e)
            if (!ent[(size_t) e].empty() && !(o.cpu_lane && !resident_ptr(l, e))) order.push_back(e);
        // FAST mode: the busy experts (fat_rows rows or more, FP16 decoders for both types) last, the largest first; the others keep
        // their order in front (their groups run the window's kernels as before)
        const bool fat_ok = !w.tarkh_experts_ && o.fast && !o.mmq && ds::pf16_type_ok((int) X.gate_type) && ds::pf16_type_ok((int) X.down_type);
        auto is_fat = [&](int32_t e) { return fat_ok && (int64_t) ent[(size_t) e].size() >= o.fat_rows; };
        if (fat_ok) {
            std::stable_partition(order.begin(), order.end(), [&](int32_t e) { return !is_fat(e); });
            const auto f0 = std::find_if(order.begin(), order.end(), is_fat);
            std::stable_sort(f0, order.end(), [&](int32_t a, int32_t b) { return ent[(size_t) a].size() > ent[(size_t) b].size(); });
        }
        const size_t no = order.size();
        std::vector<int32_t> eoff(no + 1, 0);
        int32_t pos = 0;
        for (size_t j = 0; j < no; ++j) {
            eoff[j] = pos;
            for (int32_t i : ent[(size_t) order[j]]) { h_src[pos] = i / (int32_t) K; h_dst[pos] = i; ++pos; }
        }
        eoff[no] = pos;
        const int64_t TKg = pos;
        if (TKg > 0) {
            ok(cudaMemcpyAsync(src_dev, h_src, (size_t) TKg * 4, cudaMemcpyHostToDevice, cs), "routing tables");
            ok(cudaMemcpyAsync(dst_dev, h_dst, (size_t) TKg * 4, cudaMemcpyHostToDevice, cs), "routing tables");
        }
        const bool tarkh_deint = w.tarkh_experts_ && tarkh::tvq_cuda_uses_deinterleaved_x(w.tarkh_xl_[(size_t) l].gu_code);
        if (w.tarkh_experts_) tarkh::tvq_cuda_quant_a8(xn + (size_t) lo * N, (int) rows, (int) N, tarkh_deint, tarkh_xq, tarkh_xs, cs, w.tarkh_rht_in_dev(l));
        else                  ds::ds_quantize_q8_1_rows(xn + (size_t) lo * N, rows, N, nat_xq, cs);
        ok(cudaStreamSynchronize(cs), "routing tables");   // the host arrays below are reused per layer
        if (lb_layer[l & 1] == l) {
            ok(cudaStreamWaitEvent(cs, lb_ready[l & 1], 0), "layer prestaged");
            if (lb_cold_rec[l & 1]) ok(cudaStreamWaitEvent(cs, lb_cold[l & 1], 0), "layer cold prestaged");
        }
        if (o.cpu_lane) cpu_lane_layer(l, lo, M, ent);
        const int grp = o.group;
        const size_t ngroups = (no + grp - 1) / grp;
        // MMQ mode: the group buffers' slots at the layer's run stride (one run per group), the kernels over the whole chunk's
        // entries, the bounds tables of the layer's runs written at advancing offsets of h_pb / pb_dev (copied per group)
        const size_t gstride = o.mmq ? ds::pf_slot_stride(EL) : gblob;
        std::unique_ptr<ds::PfExperts> pf;
        if (o.mmq) {
            if (!ds::pf_mmq_supported((int) X.gate_type, (int) X.down_type, N, d.n_ff_exp)) fail("the MMQ prompt path does not take this layer's expert types");
            ds::PfConfig c;
            c.L = EL;
            c.clamp = clamp;
            c.mode = ds::PfMode::Mmq;
            c.cap_rows = Mc * K;
            c.cap_slots = 64;
            pf = std::make_unique<ds::PfExperts>(c, pf_ws, pf_ws_bytes);
        }
        int64_t pb_at = 0;
        for (size_t gi = 0; gi < ngroups; ++gi) {
            const size_t j0 = gi * grp, j1 = std::min(no, j0 + grp);
            const int buf = (int) (gi & 1);
            uint8_t* gb = grp_buf[buf];
            // the buffer was used by the group two before: wait for it on the copy stream
            if (gi >= 2) ok(cudaStreamWaitEvent(copy, used[buf], 0), "buffer reuse");
            // cold experts of the group: their reads out first
            std::vector<int> tslot(j1 - j0, -1);
            if (tier)
                for (size_t j = j0; j < j1; ++j) {
                    const int32_t e = order[j];
                    if (!resident_ptr(l, e) && !staged_ptr(l, e) && A.is_cold(l, e)) {   // (a prestaged cold expert is in the layer buffer)
                        int ts = tier->request(l, e, false);
                        while (ts < 0) { tier->pump(); ts = tier->request(l, e, false); }
                        tslot[j - j0] = ts;
                    }
                }
            for (size_t j = j0; j < j1; ++j) {
                const int32_t e = order[j];
                const size_t q = j - j0;
                uint8_t* slot = gb + q * gstride;
                const uint8_t* res = resident_ptr(l, e);
                const uint8_t* stg = res ? nullptr : staged_ptr(l, e);
                if (res) {
                    h_gp[j] = (unsigned long long) (uintptr_t) res;
                    ++stats->experts_resident;
                } else if (stg) {   // streamed with the whole layer (prestage)
                    h_gp[j] = (unsigned long long) (uintptr_t) stg;
                } else {
                    if (tslot[q] >= 0) {
                        tier->wait(tslot[q]);
                        const DiskTier::Blob b = tier->blob(tslot[q]);
                        ok(cudaMemcpyAsync(slot, b.gate, X.gate_bytes, cudaMemcpyHostToDevice, copy), "cold expert stream");
                        ok(cudaMemcpyAsync(slot + X.gate_bytes, b.up, X.up_bytes, cudaMemcpyHostToDevice, copy), "cold expert stream");
                        ok(cudaMemcpyAsync(slot + X.gate_bytes + X.up_bytes, b.down, X.down_bytes, cudaMemcpyHostToDevice, copy), "cold expert stream");
                        ok(cudaStreamSynchronize(copy), "cold expert stream");   // the ring slot is free once copied
                        tier->release(tslot[q]);
                        ++stats->cold_streamed;
                    } else {
                        ok(cudaMemcpyAsync(slot, A.host_blob(l, e), X.blob_bytes, cudaMemcpyHostToDevice, copy), "expert stream");
                    }
                    h_gp[j] = (unsigned long long) (uintptr_t) slot;
                    ++stats->experts_streamed;
                    stats->bytes_streamed += X.blob_bytes;
                }
            }
            ok(cudaEventRecord(copied[buf], copy), "copied");
            ok(cudaStreamWaitEvent(cs, copied[buf], 0), "copied wait");
            if (o.mmq) {
                // the group's blobs -> the fewest runs the kernel takes; each run's entries are contiguous in src / dst
                std::vector<const uint8_t*> blobs;
                for (size_t j = j0; j < j1; ++j) blobs.push_back((const uint8_t*) (uintptr_t) h_gp[j]);
                const std::vector<ds::PfSlotRun> runs = ds::pf_split_runs(blobs, EL, 64);
                const int64_t pb0 = pb_at;
                for (const ds::PfSlotRun& ru : runs) {
                    const size_t jf = j0 + (size_t) ru.first;
                    for (int s = 0; s <= ru.n; ++s) h_pb[pb_at + s] = eoff[jf + (size_t) s] - eoff[jf];
                    pb_at += ru.n + 1;
                }
                if (pb_at > 2 * NE + 64) fail("too many expert runs in one layer");
                ok(cudaMemcpyAsync(pb_dev + pb0, h_pb + pb0, (size_t) (pb_at - pb0) * 4, cudaMemcpyHostToDevice, cs), "run bounds");
                int64_t at = pb0;
                for (const ds::PfSlotRun& ru : runs) {
                    const size_t jf = j0 + (size_t) ru.first;
                    ds::PfRun r;
                    r.base = blobs[(size_t) ru.first];
                    r.stride = ru.stride;
                    r.n_slots = ru.n;
                    r.rows = eoff[jf + (size_t) ru.n] - eoff[jf];
                    int64_t mx = 0;
                    for (int s = 0; s < ru.n; ++s) mx = std::max<int64_t>(mx, eoff[jf + (size_t) s + 1] - eoff[jf + (size_t) s]);
                    r.max_rows = mx;
                    r.bounds = pb_dev + at;
                    r.row_tok = src_dev + eoff[jf];
                    r.row_dst = dst_dev + eoff[jf];
                    r.x = xn + (size_t) lo * N;
                    r.out = parts;
                    if (r.rows > 0) pf->run(r, cs);
                    at += ru.n + 1;
                }
                ok(cudaEventRecord(used[buf], cs), "used");
                continue;
            }
            // FAST mode: the group's busy experts (at its end) as FP16 GEMMs, the window's grouped kernel on the rest
            size_t js = j1;
            while (js > j0 && is_fat(order[js - 1])) --js;
            for (size_t j = js; j < j1; ++j) fat_expert(EL, (const uint8_t*) (uintptr_t) h_gp[j], eoff[j], eoff[j + 1] - eoff[j], lo, clamp);
            if (js == j0) {
                ok(cudaEventRecord(used[buf], cs), "used");
                continue;
            }
            for (size_t j = j0; j <= js; ++j) h_gs[j] = eoff[j];
            h_ng[gi] = (int32_t) (js - j0);
            ok(cudaMemcpyAsync(gp_dev + j0, h_gp + j0, (js - j0) * 8, cudaMemcpyHostToDevice, cs), "group pointers");
            ok(cudaMemcpyAsync(gs_dev + j0, h_gs + j0, (js - j0 + 1) * 4, cudaMemcpyHostToDevice, cs), "group starts");
            ok(cudaMemcpyAsync(ng_dev + gi, h_ng + gi, 4, cudaMemcpyHostToDevice, cs), "group count");
            // no host sync here: h_gp / h_gs / h_ng are written at distinct indices per group and rewritten only after the next
            // layer's routing sync, so the async copies always read this group's values (a sync per group of 16 left the GPU idle)
            // KURHAH_DS_PF_TILE (default -1): IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S integer sums on int8 tensor cores, 8 entries per
            // warp pass (-1; -2 / -4: 16 / 32); 4 / 8 / 16: dp4a rows decoded once per that many entries; 1: one entry at a time.
            // Same bits whichever (glm_experts.cu, tools/ds_experts_check.cu sections D and E).
            static const int tile = [] { const char* v = std::getenv("KURHAH_DS_PF_TILE"); return v ? std::atoi(v) : -1; }();
            if (w.tarkh_experts_) {
                const int cap_e = std::max(1, (int) (eoff[js] - eoff[j0]));
                tarkh::tarkh_expert_grouped_cuda(w.tarkh_xl_[(size_t) l], gp_dev + j0, gs_dev + j0, ng_dev + gi, dst_dev, src_dev,
                                                 (int) (js - j0), cap_e, tarkh_xq, tarkh_xs, gscratch, parts, clamp, cs,
                                                 tarkh::TvqCudaMode::Auto, tarkh_deint, w.tarkh_rht_mid_dev(l));
            } else {
                glm::glm_expert_grouped(EL, gp_dev + j0, gs_dev + j0, ng_dev + gi, dst_dev, src_dev, grp, TKg, nat_xq, gscratch, parts, cs, clamp, 0,
                                        glm::SwigluExp::Llama, glm::MmvqOrder::Moe, tile);
            }
            ok(cudaEventRecord(used[buf], cs), "used");
        }
        if (tr_on) {   // the routing trace: this layer's entries of rows [lo, M) (entry i = parts row i, row lo + i / K, rank i % K)
            ds::ds_row_norms(parts, N, (int) TK, tr_nrm_dev, cs);
            h_tr_n.resize((size_t) TK);
            ok(cudaMemcpyAsync(h_tr_n.data(), tr_nrm_dev, (size_t) TK * 4, cudaMemcpyDeviceToHost, cs), "trace norms");
            ok(cudaStreamSynchronize(cs), "trace norms");
            for (int64_t i = 0; i < TK; ++i) {
                const int32_t e = h_ids[i];
                const size_t at = ((size_t) (tr_c0 + lo + i / K) * (size_t) NL + (size_t) l) * (size_t) K + (size_t) (i % K);
                // class: 0 VRAM hit, 1 CPU lane (exact mode), 2 streamed (or prestaged); bit 3 an expert of the disk tier
                tr_ids[at] = e;
                tr_cls[at] = (uint8_t) ((resident_ptr(l, e) ? 0 : (o.cpu_lane ? 1 : 2)) | (A.is_cold(l, e) ? 8 : 0));
                tr_w[at] = h_tr_w[(size_t) i];
                tr_n[at] = h_tr_n[(size_t) i];
            }
        }
    }

    // One chunk of M rows at position P0: every layer (l_only < 0, the chunk-major order) or layer l_only only (the layer-major
    // order; eng = the chunk's rows of that layer's Engram table when it has one).
    void process_chunk(const int32_t* toks, int64_t M, int64_t P0, bool last, int l_only = -1, const std::vector<float>* eng = nullptr) {
        if (l_only == 0 || (l_only < 0 && l_begin == 0)) {
            ok(cudaMemcpyAsync(tok, toks, (size_t) M * 4, cudaMemcpyHostToDevice, cs), "tokens");
            if (m.embed_type() == 14) ds::ds_nat_embed_q6_k(m.embed_table(), tok, (int) M, (int) N, (int) V, R, cs);
            else if (m.embed_type() == 13) ds::ds_nat_embed_q5_k(m.embed_table(), tok, (int) M, (int) N, (int) V, R, cs);
            else if (m.embed_type() == 12) ds::ds_nat_embed_q4_k(m.embed_table(), tok, (int) M, (int) N, (int) V, R, cs);
            else ds::ds_embed_q8_0(m.embed_table(), tok, (int) M, (int) N, (int) V, R, cs);
        }
        const int32_t* ptab = (dev_id == 1 && w.gpu1_) ? w.gpu1_->pos_table_ : w.pos_table_;
        // KURHAH_DS_PREFILL_TIMING=1 (measurement only: a stream sync per stage): host ms per stage into ph_ms
        static const bool timing = [] { const char* v = std::getenv("KURHAH_DS_PREFILL_TIMING"); return v && std::atoi(v) != 0; }();
        auto tlast = std::chrono::steady_clock::now();
        // KURHAH_DS_PF_ENG_BULK (default 1): the chunk's Engram rows in one bulk read (same rows, same floats as per group)
        static const bool bulk_eng = [] { const char* v = std::getenv("KURHAH_DS_PF_ENG_BULK"); return !v || std::atoi(v) != 0; }();
        // one background thread reads the Engram layers' rows in layer order while the chunk's first layers compute
        std::vector<std::vector<float>> ebulk((size_t) w.n_eng_);
        std::vector<std::shared_future<void>> ebulk_ready;
        std::vector<std::promise<void>> ebulk_prom((size_t) w.n_eng_);
        std::thread ebulk_thread;
        if (bulk_eng && w.n_eng_ > 0 && l_only < 0) {
            for (auto& pr : ebulk_prom) ebulk_ready.push_back(pr.get_future().share());
            ebulk_thread = std::thread([&] {
                for (int e = 0; e < w.n_eng_; ++e) {
                    try { w.engram_bulk(P0, M, ebulk[(size_t) e], e); ebulk_prom[(size_t) e].set_value(); }
                    catch (...) { for (int f = e; f < w.n_eng_; ++f) ebulk_prom[(size_t) f].set_exception(std::current_exception()); return; }
                }
            });
        }
        struct Joiner { std::thread& t; ~Joiner() { if (t.joinable()) t.join(); } } ebulk_join{ebulk_thread};
        auto lap = [&](int k) {
            if (!timing) return;
            ok(cudaStreamSynchronize(cs), "timing");
            const auto t = std::chrono::steady_clock::now();
            ph_ms[k] += std::chrono::duration<double, std::milli>(t - tlast).count();
            tlast = t;
        };
        const int l_lo = l_only < 0 ? (int) l_begin : l_only, l_hi = l_only < 0 ? (int) l_end : l_only + 1;
        for (int l = l_lo; l < l_hi; ++l) {
            const DsLayerT& L = m.layer(l);
            const DsLayer& Dl = d.layer[(size_t) l];
            // rows of this layer: na = attention / FFN rows (the last na), nk = latent rows (the last nk), nx = rows whose normed input exists
            int64_t na, nk, nx;
            if (l < kEncoder) na = nk = nx = M;
            else if (!last) {
                if (l != kEncoder) continue;   // a non-final chunk: layer 20's compressor only
                na = nk = 0;
                nx = M;
            } else {
                const bool cmp = o.compact_keep > 0 && l != (int) NL - 1;   // compact: the cut's keys are the cut's rows (no 127 more)
                na = l == (int) NL - 1 ? 0 : std::min<int64_t>(M, o.compact_keep > 0 ? o.compact_keep : (int64_t) kTail * (NL - 1 - l));
                nk = cmp ? na : std::min<int64_t>(M, na + kTail);
                nx = l == kEncoder ? M : nk;
            }
            stats->rows_layer_done += std::max(na, nx);
            stats->rows_layer_full += M;
            const int64_t offx = M - nx, off = M - nk, lo = M - na;
            // Engram, all rows (encoder layers only), 8 tokens at a time
            if (Dl.engram >= 0) {
                ds::DsEngramLayerW ew{L.engram_kv.data, (const float*) L.engram_gate.data, L.engram_kv.type};
                const std::vector<float>* rows = nullptr;
                if (bulk_eng) {   // this Engram layer's rows of the chunk (read in the background), copied to the device at once
                    if (l_only < 0) {
                        ebulk_ready.at((size_t) Dl.engram).get();
                        rows = &ebulk[(size_t) Dl.engram];
                    } else rows = eng;
                    if (!rows || rows->size() < (size_t) M * w.eng_in_) fail("the chunk's Engram rows are missing");
                    ok(cudaMemcpyAsync(eng_dev, rows->data(), (size_t) M * w.eng_in_ * 4, cudaMemcpyHostToDevice, cs), "engram rows");
                }
                if (bulk_eng && eng_w16 && (fast_mask & 8) && o.fast && ds::pf16_dense_ok(ew.kv_type)) {
                    // FAST: the kv projection (5 n_embd x n_in) as FP16 GEMMs over blocks of kEB rows (weight decoded once), the update after it
                    const int n_in = (int) w.eng_in_, n_out = (int) ((ds::kHc + 1) * N);
                    ds::pf16_dequant(ew.kv_type, ew.kv, n_out, n_in, eng_w16, cs);
                    const float one = 1.0f, zero = 0.0f;
                    for (int64_t r = 0; r < M; r += kEB) {
                        const int n = (int) std::min<int64_t>(kEB, M - r);
                        ds::pf16_convert(eng_dev + (size_t) r * n_in, (int64_t) n * n_in, d16_x, cs);
                        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, n, n_in, &one, eng_w16, CUDA_R_16F, n_in, d16_x, CUDA_R_16F, n_in, &zero, eng_kv,
                                         CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                            fail("cublasGemmEx (Engram kv)");
                        ds::ds_engram_apply_kv(R + (size_t) r * 4 * N, eng_kv, ew, (int) N, n, d.eps_rms, eng_sc, cs);
                    }
                } else
                for (int64_t r = 0; r < M; r += kG) {
                    const int n = (int) std::min<int64_t>(kG, M - r);
                    w.pos_ = P0 + r;
                    if (bulk_eng) {   // the same rows, read from the device copy (no sync per group)
                        ds::ds_engram_apply(R + (size_t) r * 4 * N, eng_dev + (size_t) r * w.eng_in_, ew, (int) N, (int) w.eng_in_, n, d.eps_rms, w.eng_scratch_, cs,
                                            nullptr, nullptr, nullptr, true);
                        continue;
                    }
                    w.engram_rows(n, toks + r);
                    ds::ds_engram_apply(R + (size_t) r * 4 * N, w.m_eng_ + (size_t) Dl.engram * DsWindow::kMaxWindow * w.eng_in_, ew, (int) N, (int) w.eng_in_, n,
                                        d.eps_rms, w.eng_scratch_, cs, nullptr, nullptr, nullptr, true);
                    ok(cudaStreamSynchronize(cs), "engram");   // the mapped rows are rewritten by the next group
                }
                w.pos_ = P0;
            }
            lap(0);
            // mHC mixes of the attention half and the attention input
            ds::DsHcWeights ha{(const float*) L.hc_attn_fn.data, (const float*) L.hc_attn_scale.data, (const float*) L.hc_attn_base.data};
            rows(M - na, M, [&](int64_t r, int n) {
                hc_mixes(R + (size_t) r * 4 * N, ha, n, preA + (size_t) r * 4, postA + (size_t) r * 4, combA + (size_t) r * 16);
            });
            rows(offx, M, [&](int64_t r, int n) {
                if (l == 0) ds::ds_hc_stream0(R + (size_t) r * 4 * N, x + (size_t) r * N, (int) N, n, cs);
                else ds::ds_hc_pre(R + (size_t) r * 4 * N, preF + (size_t) r * 4, x + (size_t) r * N, (int) N, n, cs);
                ds::ds_rms_norm(x + (size_t) r * N, xn + (size_t) r * N, (int) N, n, d.eps_rms, (const float*) L.attn_norm.data, 0, cs);
            });
            const ds::Rope& rope = Dl.ratio ? rope1 : rope0;
            // the compressor sees every row of the chunk (layer 20 included)
            if (Dl.kv_owner) {
                ds::CompCache& c = w.comp_[(size_t) w.comp_idx_[(size_t) l]];
                if (offx != 0) fail("the compressor needs every row of the chunk");
                proj(L.comp_kv, xn, (int) N, (int) D, ckv, 0, M);
                if (Dl.ratio > 1) proj(L.comp_gate, xn, (int) N, (int) D, cgate, 0, M);
                ds::compress(ag, c, ckv, Dl.ratio > 1 ? cgate : nullptr, (const float*) L.comp_norm.data, (const uint16_t*) L.idx_k.data,
                             (const float*) L.idx_k_norm.data, rope, ptab + P0, (int) M, cs);
            }
            lap(1);
            if (nk == 0) continue;   // layer 20 of a non-final chunk
            // q-LoRA on the attention rows, latent kv on the kv rows
            dense(L.q_a, xn, (int) N, (int) Q, qa, lo, M);
            rows(lo, M, [&](int64_t r, int n) { ds::ds_rms_norm(qa + (size_t) r * Q, qr + (size_t) r * Q, (int) Q, n, d.eps_rms, (const float*) L.q_a_norm.data, 0, cs); });
            dense(L.q_b, qr, (int) Q, (int) (H * D), q, lo, M);
            dense(L.kv, xn, (int) N, (int) D, kvraw, off, M);
            lap(2);
            ds::kv_append(ag, kvraw + (size_t) off * D, (const float*) L.kv_norm.data, rope, cur, w.ring_[(size_t) l], false, ptab + P0 + off, (int) nk, cs);
            if (na == 0) {   // layer 39: nothing attends, the ring takes the latent rows
                ds::ring_commit(ag, cur, w.ring_[(size_t) l], ptab + P0 + off, (int) nk, cs);
                continue;
            }
            const bool pick = Dl.idx_owner && l == cand_src, use = Dl.idx_owner && cand_src >= 0 && l > cand_src;
            if (Dl.idx_owner) {
                // iq / iw on the attention rows (stored at the chunk's row index; prefill_attend ropes iq itself)
                for (int64_t r = lo; r < M; r += 256) {
                    const int n = (int) std::min<int64_t>(256, M - r);
                    proj(L.idx_q_b, qr, (int) Q, (int) (IH * ds::kIdxDim), iq, r, r + n);
                    ds::gemv_bf16((const uint16_t*) L.idx_proj.data, xn + (size_t) r * N, iw + (size_t) r * IH, (int) N, (int) IH, n, cs);
                }
            }
            const ds::CompCache* comp = Dl.ratio ? &w.comp_[(size_t) w.comp_idx_[(size_t) Dl.kv_src]] : nullptr;
            ds::Sel sel{};
            const bool have_sel = Dl.ratio && Dl.topk_src >= 0;
            if (have_sel) {
                const size_t ti = (size_t) w.topk_idx_[(size_t) Dl.topk_src];
                sel = ds::Sel{topk[ti] + (size_t) off * ag.top_k, ntop[ti] + off};
            }
            ds::Cand cd{cand.flag ? cand.flag + (size_t) off * cand.flag_stride : nullptr, cand.flag_stride, cand.blk_score};
            const auto attend_rows = [&](const ds::Geom& g, int row0, int rows) {
                ds::prefill_attend(g, q + (size_t) off * H * D, cur, w.ring_[(size_t) l], comp, iq + (size_t) off * IH * ds::kIdxDim, iw + (size_t) off * IH,
                                   Dl.idx_owner, pick, use, (pick || use) ? &cd : nullptr, have_sel ? &sel : nullptr, (const float*) L.attn_sinks.data, rope, ptab,
                                   (int) (P0 + off), rows, row0, o.sub, false, sc, att + (size_t) off * H * D, cs);
            };
            if (o.compact_keep > 0 && l != (int) NL - 1) {
                // compact (DeepInfer's SWA domain, intersected with the cut): cut row t (position P0 + off + t, nk = na) sees the cut's rows
                // 0..t only, so its window is t + 1 keys for t < 127 (one call per row: the kernels' key count min(window, p + 1) then stops at
                // the cut's first row, and no key is read from the ring); from row 127 on the window is the full 127 (one call)
                const int64_t nw = std::min<int64_t>(na, kTail);
                for (int64_t t = 0; t < nw; ++t) {
                    ds::Geom g1 = ag;
                    g1.window = (int) t + 1;
                    attend_rows(g1, (int) t, (int) t + 1);
                }
                if (na > nw) attend_rows(ag, (int) nw, (int) nk);
            } else {
                attend_rows(ag, (int) (nk - na), (int) nk);
            }
            lap(3);
            out_proj(L, lo, M);
            rows(lo, M, [&](int64_t r, int n) {
                ds::ds_hc_post(bo + (size_t) r * N, R + (size_t) r * 4 * N, R + (size_t) r * 4 * N, postA + (size_t) r * 4, combA + (size_t) r * 16, (int) N, n, cs);
            });
            lap(7);
            // ---- the FFN half
            ds::DsHcWeights hf{(const float*) L.hc_ffn_fn.data, (const float*) L.hc_ffn_scale.data, (const float*) L.hc_ffn_base.data};
            auto wide_ok = [](int t) { return t == 14 || ds::ds_nat_mmvq_supported(t); };
            const bool shexp_all = dtc && wide_ok(L.shexp_gate.type) && wide_ok(L.shexp_up.type) && wide_ok(L.shexp_down.type) && M > lo;
            const bool router_all = o.fast && (fast_mask & 4) && shexp_all;   // FAST: the router's logits of every row in one FP32 SGEMM
            rows_when(router_all, lo, M, [&](int64_t r, int n) {
                hc_mixes(R + (size_t) r * 4 * N, hf, n, preF + (size_t) r * 4, postF + (size_t) r * 4, combF + (size_t) r * 16);
                ds::ds_hc_pre(R + (size_t) r * 4 * N, preA + (size_t) r * 4, x + (size_t) r * N, (int) N, n, cs);
                ds::ds_rms_norm(x + (size_t) r * N, xn + (size_t) r * N, (int) N, n, d.eps_rms, (const float*) L.ffn_norm.data, 0, cs);
                if (router_all) return;
                ds::ds_gemv_f32((const float*) L.router.data, xn + (size_t) r * N, logits, (int) N, (int) NE, n, cs);
                ds::DsRouterParams rp;
                rp.n_expert = (int) NE; rp.k = (int) K; rp.norm = d.weights_norm; rp.scale = d.weights_scale;
                ds::ds_router(logits, (const float*) L.probs_bias.data, rp, n, ids + (size_t) r * K, wts + (size_t) r * K, cs);
                if (shexp_all) return;
                // the shared expert
                dense_one(L.shexp_gate, xn + (size_t) r * N, (int) N, (int) FFS, gate_s, n);
                dense_one(L.shexp_up, xn + (size_t) r * N, (int) N, (int) FFS, up_s, n);
                ds::ds_swiglu_clamp(gate_s, up_s, gate_s, (int) FFS, n, d.clamp_shexp[(size_t) l], cs);
                dense_one(L.shexp_down, gate_s, (int) FFS, (int) N, shared + (size_t) r * N, n);
            });
            if (router_all) {
                const int n = (int) (M - lo);
                const float one = 1.0f, zero = 0.0f;
                if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) NE, n, (int) N, &one, (const float*) L.router.data, (int) N, xn + (size_t) lo * N,
                                (int) N, &zero, logits_all, (int) NE) != CUBLAS_STATUS_SUCCESS)
                    fail("cublasSgemm (router)");
                ds::DsRouterParams rp;
                rp.n_expert = (int) NE; rp.k = (int) K; rp.norm = d.weights_norm; rp.scale = d.weights_scale;
                ds::ds_router(logits_all, (const float*) L.probs_bias.data, rp, n, ids + (size_t) lo * K, wts + (size_t) lo * K, cs);
            }
            lap(8);
            if (shexp_all) {   // the shared expert on every row at once (tensor cores; each row's bits unchanged)
                const int n = (int) (M - lo);
                dense_all(L.shexp_gate, xn + (size_t) lo * N, (int) N, (int) FFS, gate_all, n);
                dense_all(L.shexp_up, xn + (size_t) lo * N, (int) N, (int) FFS, up_all, n);
                ds::ds_swiglu_clamp(gate_all, up_all, gate_all, (int) FFS, n, d.clamp_shexp[(size_t) l], cs);
                dense_all(L.shexp_down, gate_all, (int) FFS, (int) N, shared + (size_t) lo * N, n);
            }
            lap(4);
            experts_layer(l, lo, M);
            lap(5);
            groups(lo, M, [&](int64_t r, int n) {
                ds::ds_combine_cpu(reinterpret_cast<const uint32_t*>(zero16), 0, zero16, parts, parts + (size_t) (r - lo) * K * N, wts + (size_t) r * K,
                                   shared + (size_t) r * N, bo + (size_t) r * N, N, n, cs);
                ds::ds_hc_post(bo + (size_t) r * N, R + (size_t) r * 4 * N, R + (size_t) r * 4 * N, postF + (size_t) r * 4, combF + (size_t) r * 16, (int) N, n, cs);
            });
            lap(6);
        }
    }
    double ph_ms[12] = {};   // KURHAH_DS_PREFILL_TIMING: engram, hc + norm + compressor, q/kv dense, attention, out-proj + FFN dense + router + shared, experts, combine
};

DsPrefill::DsPrefill(DsWindow& w, const DsModel& m, DsPrefillOptions o) : impl_(std::make_unique<Impl>(w, m, o, 0)) {
    auto init_impl = [](Impl& p) {
        ScopedDevice sd(p.dev_id);
        ok(cudaStreamCreateWithFlags(&p.copy, cudaStreamNonBlocking), "copy stream");
        for (int i = 0; i < 2; ++i) {
            ok(cudaEventCreateWithFlags(&p.copied[i], cudaEventDisableTiming), "event");
            ok(cudaEventCreateWithFlags(&p.used[i], cudaEventDisableTiming), "event");
        }
        ok(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming), "event");
        ok(cudaStreamCreateWithFlags(&p.pre, cudaStreamNonBlocking), "prestage stream");
        ok(cudaStreamCreateWithFlags(&p.pre_cold, cudaStreamNonBlocking), "prestage stream");
        for (int i = 0; i < 2; ++i) ok(cudaEventCreateWithFlags(&p.lb_cold[i], cudaEventDisableTiming), "event");
        ok(cudaEventCreateWithFlags(&p.cold_done, cudaEventDisableTiming), "event");
        for (int i = 0; i < 2; ++i) {
            ok(cudaEventCreateWithFlags(&p.lb_ready[i], cudaEventDisableTiming), "event");
            ok(cudaEventCreateWithFlags(&p.lb_free[i], cudaEventDisableTiming), "event");
        }
        // environment overrides (measurement switches): KURHAH_DS_PF_LM, KURHAH_DS_PF_TC, KURHAH_DS_PF_LB_MIB
        if (const char* v = std::getenv("KURHAH_DS_PF_LM")) p.o.layer_major = std::atoi(v) != 0;
        if (const char* v = std::getenv("KURHAH_DS_PF_LB_MIB")) p.o.lb_mib = std::atoll(v);
        if (const char* v = std::getenv("KURHAH_DS_PF_DTC")) p.o.dense_tc = std::atoi(v) != 0;
        if (const char* v = std::getenv("KURHAH_DS_PF_SUB")) p.o.sub = std::max(1, std::atoi(v));
        if (p.o.compact_keep == 0)
            if (const char* v = std::getenv("KURHAH_DS_PF_COMPACT")) {
                const int64_t k = std::atoll(v);
                p.o.compact_keep = k == 1 ? 140 : std::max<int64_t>(0, k);
            }
        if (const char* v = std::getenv("KURHAH_DS_PF_FAST")) p.o.fast = std::atoi(v) != 0;
        if (const char* v = std::getenv("KURHAH_DS_PF_FAT_ROWS")) p.o.fat_rows = std::max(1, std::atoi(v));
        if (const char* v = std::getenv("KURHAH_DS_PF_FAT_PIECE")) p.o.fat_piece = std::max(64, std::atoi(v));
        if (const char* v = std::getenv("KURHAH_DS_PF_CHUNK")) p.o.chunk = std::max<int64_t>(p.o.chunk, std::atoll(v));
        else if (p.o.fast && p.o.chunk == 2560) p.o.chunk = 8192;
        p.ag.prompt_mma = p.o.fast && !(std::getenv("KURHAH_DS_PF_ATT_MMA") && std::atoi(std::getenv("KURHAH_DS_PF_ATT_MMA")) == 0);
        if (p.o.compact_keep > 0 && p.o.compact_keep < kTail + 1) fail("compact_keep must be at least 128 (the window), got " + std::to_string(p.o.compact_keep));
        p.ag.prompt_fused = !std::getenv("KURHAH_DS_PF_ATT") || std::atoi(std::getenv("KURHAH_DS_PF_ATT")) != 0;
    };
    init_impl(*impl_);
    if (w.is_split()) {
        impl1_ = std::make_unique<Impl>(w, m, impl_->o, 1);
        init_impl(*impl1_);
    }
}

DsPrefill::~DsPrefill() {
    auto destroy_impl = [](Impl& p) {
        ScopedDevice sd(p.dev_id);
        cudaDeviceSynchronize();
        for (int i = 0; i < 2; ++i) { if (p.copied[i]) cudaEventDestroy(p.copied[i]); if (p.used[i]) cudaEventDestroy(p.used[i]); }
        if (p.done_ev) cudaEventDestroy(p.done_ev);
        if (p.copy) cudaStreamDestroy(p.copy);
        for (int i = 0; i < 2; ++i) { if (p.lb_cold[i]) cudaEventDestroy(p.lb_cold[i]); }
        if (p.cold_done) cudaEventDestroy(p.cold_done);
        for (int i = 0; i < 2; ++i) { if (p.lb_ready[i]) cudaEventDestroy(p.lb_ready[i]); if (p.lb_free[i]) cudaEventDestroy(p.lb_free[i]); }
        if (p.pre) cudaStreamDestroy(p.pre);
        if (p.pre_cold) cudaStreamDestroy(p.pre_cold);
        if (p.blas) cublasDestroy(p.blas);
        for (void* h : {(void*) p.h_ids, (void*) p.h_src, (void*) p.h_dst, (void*) p.h_gs, (void*) p.h_ng, (void*) p.h_gp, (void*) p.h_pb})
            if (h) cudaFreeHost(h);
    };
    if (impl1_) destroy_impl(*impl1_);
    if (impl_) destroy_impl(*impl_);
}

// A prompt whose layer-major state does not fit what the cache can lend runs as consecutive segments, each a prompt of its own read
// at the window's position (the window's state continues from one to the next exactly as between two requests of a conversation:
// every segment computes its decoder tail, so the rings and compressed rows the next segment reads are those of the one-token path).
// Before 2026-10-29 such a prompt failed ("the cache cannot lend ...") in the layer-major order. KURHAH_DS_PF_SEG=N: segments of at
// most N rows (measurement).
void DsPrefill::run(const int32_t* tokens, int64_t n) {
    if (n <= 0) return;
    Impl& p = *impl_;
    int64_t seg = n;
    if (const char* v = std::getenv("KURHAH_DS_PF_SEG")) seg = std::max<int64_t>(1, std::atoll(v));
    const bool lm = p.o.layer_major && !p.o.cpu_lane && !p.o.mmq;
    if (lm && !p.o.own) {
        uint64_t layer_max = 0;
        for (int64_t l = 0; l < p.NL; ++l) layer_max = std::max<uint64_t>(layer_max, (uint64_t) p.NE * ((p.m.experts().layer(l).blob_bytes + 255) & ~255ull));
        const uint64_t room = p.w.is_split() ? std::min(p.w.cache_bytes_gpu(0), p.w.cache_bytes_gpu(1)) : p.w.cache_bytes();
        auto fits = [&](int64_t S) { return p.carve(S, std::min<int64_t>(S, p.o.chunk), layer_max / 2, nullptr) <= room; };
        if (!fits(std::min(seg, n))) {
            int64_t lo = 1024, hi = std::min(seg, n);
            while (hi - lo > 1024) { const int64_t mid = (lo + hi) / 2; (fits(mid) ? lo : hi) = mid; }
            seg = lo;
        }
    }
    if (seg >= n) { run_seg(tokens, n); return; }
    // balanced segments; only the last one runs the decoder (its tail rows are the only decoder rows the window reads, and it holds
    // far more than the decoder's chain of 2540 + 127 rows): the earlier ones are non-final chunks (the encoder and layer 20's
    // compressor), so each streams the encoder's experts only
    const int64_t k = (n + seg - 1) / seg;
    std::fprintf(stderr, "ds prefill: %lld tokens in %lld segments of about %lld (the layer-major state of the whole prompt does not fit)\n",
                 (long long) n, (long long) k, (long long) ((n + k - 1) / k));
    for (int64_t i = 0; i < k; ++i) {
        const int64_t s0 = n * i / k, s1 = n * (i + 1) / k;
        p.seg_final = i + 1 == k;
        run_seg(tokens + s0, s1 - s0, p.seg_final);
    }
    p.seg_final = true;
}

void DsPrefill::run_seg(const int32_t* tokens, int64_t n, bool final) {
    if (n <= 0) return;
    if (impl_->w.is_split()) { run_seg_split(tokens, n, final); return; }
    Impl& p = *impl_;
    DsWindow& w = p.w;
    const auto t0 = Clock::now();
    p.stats = &stats_;
    const int64_t pos0 = w.position();
    if (pos0 + n > w.backed_cells()) fail("the prompt does not fit in the context");
    // the chunks: the last one holds at least min(n, 2540) rows (the decoder's window chain)
    // compact: the cut (the last compact_keep rows) lies in the last chunk
    const int64_t need_last = std::min<int64_t>(n, p.o.compact_keep > 0 ? p.o.compact_keep : (int64_t) kTail * (p.NL - 1 - p.kEncoder) + kTail);
    std::vector<int64_t> lens;
    for (int64_t rem = n; rem > 0;) {
        if (rem <= p.o.chunk) { lens.push_back(rem); break; }
        const int64_t c = std::min<int64_t>(p.o.chunk, rem - need_last);
        lens.push_back(c);
        rem -= c;
    }
    int64_t Mc = 0;
    for (int64_t l : lens) Mc = std::max(Mc, l);
    p.Mc = Mc;
    // the layer-major order: the per-row state of the whole prompt + one chunk's scratch + the two layer buffers, all lent by the
    // cache; the layer buffers shrink (or go) when the cache cannot lend that much, the order falls back to chunk-major when even the
    // per-row state does not fit
    const bool lm = p.o.layer_major && !p.o.cpu_lane && !p.o.mmq;
    p.n_prompt = n;
    p.tail_c0 = lm ? n - lens.back() : 0;
    // --trace-routing: the chunks are the trace's windows; the classes start at 3 (not computed) and experts_layer fills the
    // (row, layer) pairs the prefill computes. Not with the compact truncation (it computes the cut's rows only).
    std::vector<uint32_t> row_win;
    p.tr_on = false;
    if (p.o.trace && p.o.compact_keep == 0) {
        const size_t NLK = (size_t) p.NL * (size_t) p.K;
        p.tr_ids.assign((size_t) n * NLK, 0);
        p.tr_cls.assign((size_t) n * NLK, 3);
        p.tr_w.assign((size_t) n * NLK, 0.0f);
        p.tr_n.assign((size_t) n * NLK, 0.0f);
        row_win.resize((size_t) n);
        int64_t r0 = 0;
        for (int64_t len : lens) {
            const uint32_t wid = p.o.trace->next_window();
            for (int64_t r = r0; r < r0 + len; ++r) row_win[(size_t) r] = wid;
            r0 += len;
        }
        ok(cudaMalloc((void**) &p.tr_nrm_dev, (size_t) Mc * (size_t) p.K * 4), "trace norms");
        p.tr_on = true;
    }
    struct TrFree {   // the norms' device buffer goes whatever happens
        float*& dev;
        ~TrFree() {
            if (dev) cudaFree(dev);
            dev = nullptr;
        }
    } tr_free{p.tr_nrm_dev};
    uint64_t lbb = 0;
    if (lm) {
        // the room left for the layer buffers: the cache's bytes when it can lend the rest, else the device's free memory
        const uint64_t base = p.carve(n, Mc, 0, nullptr);
        const uint64_t fr = vram_free(), reserve = vram_reserve(w.cache().o_.runtime, w.o_.vram_reserve_mib);
        const uint64_t room = (!p.o.own && base <= w.cache_bytes()) ? w.cache_bytes() : (fr > reserve ? fr - reserve : 0);
        uint64_t layer_max = 0;   // the bytes of the largest layer's experts
        for (int64_t l = 0; l < p.NL; ++l) layer_max = std::max<uint64_t>(layer_max, (uint64_t) p.NE * ((p.m.experts().layer(l).blob_bytes + 255) & ~255ull));
        const uint64_t want = p.o.lb_mib < 0 ? layer_max : (uint64_t) p.o.lb_mib << 20;
        if (room > base) lbb = std::min<uint64_t>(want, (room - base) / 2) & ~255ull;
        if (lbb < layer_max / 4) lbb = 0;   // too small to hold a useful part of a layer
    }
    // buffers: the cache's tail when it can lend them, else device memory of its own (checked against what is free)
    const uint64_t need = lm ? p.carve(n, Mc, lbb, nullptr) : p.carve(Mc, Mc, 0, nullptr);
    const bool own = p.o.own || need > w.cache_bytes();
    struct OwnBuf { void* p = nullptr; ~OwnBuf() { if (p) cudaFree(p); } } own_buf;
    uint8_t* region = nullptr;
    if (own) {
        const uint64_t fr = vram_free(), reserve = vram_reserve(w.cache().o_.runtime, w.o_.vram_reserve_mib);
        if (need + reserve > fr) fail("the cache cannot lend " + std::to_string(need >> 20) + " MiB and the device has " + std::to_string(fr >> 20) + " MiB free");
        ok(cudaMalloc(&own_buf.p, need), "prefill buffers");
        region = (uint8_t*) own_buf.p;
    } else {
        region = w.lend_cache(need);
        if (!region) fail("no expert cache to lend from");
    }
    struct Refill {   // whatever happens, the cache gets its experts back
        DsWindow& w;
        cudaStream_t cs, copy;
        bool done = false;
        ~Refill() {
            if (done) return;
            cudaStreamSynchronize(copy);
            cudaStreamSynchronize(cs);
            try { w.refill_cache(); } catch (const std::exception& e) { std::fprintf(stderr, "ds prefill: the cache refill failed: %s\n", e.what()); }
        }
    } refill{w, p.cs, p.copy, own};
    // KURHAH_DS_PF_POISON=BYTE (diagnosis): fill the whole lent / own region with BYTE before the prompt runs. A kernel that reads scratch
    // before writing it sees whatever expert bytes the cache held there (state-dependent); a poisoned run must then differ from a clean one.
    if (const char* pz = std::getenv("KURHAH_DS_PF_POISON")) ok(cudaMemsetAsync(region, std::atoi(pz) & 255, need, p.cs), "poison");
    if (lm) p.carve(n, Mc, lbb, region);
    else p.carve(Mc, Mc, 0, region);
    // the combine's "no CPU rows" flag and list: zeros (the lent bytes hold whatever expert was there; before 2026-10-20 this was
    // never cleared and only the lent region's contents happened to make the count harmless)
    ok(cudaMemsetAsync(p.zero16, 0, 16 * sizeof(int32_t), p.cs), "zero flags");
    if (p.o.fast) {   // cuBLAS on the prompt's stream, its workspace in the lent region (no allocation during the prompt)
        if (!p.blas) w.cache().make_room(kBlasEst, "a cuBLAS handle");   // in the reserve (fast_prompt); room when it is short
        if (!p.blas && cublasCreate(&p.blas) != CUBLAS_STATUS_SUCCESS) fail("cublasCreate");
        if (cublasSetStream(p.blas, p.cs) != CUBLAS_STATUS_SUCCESS || cublasSetWorkspace(p.blas, p.blas_ws, Impl::kBlasWs) != CUBLAS_STATUS_SUCCESS)
            fail("cuBLAS stream / workspace");
    }
    char b[400];
    std::snprintf(b, sizeof b, "ds prefill plan: %lld tokens in %zu chunk(s) (largest %lld), %s, buffers %.0f MiB %s (the cache holds %.0f MiB; layer buffers 2 x %.0f MiB), "
                               "group %d experts, %s experts\n",
                  (long long) n, lens.size(), (long long) Mc, lm ? "layer-major" : "chunk-major", need / 1048576.0, own ? "of device memory of its own" : "lent",
                  w.cache_bytes() / 1048576.0, lbb / 1048576.0, p.o.group,
                  p.o.mmq ? "MMQ (NOT exact)" : p.o.fast ? "FAST (NOT exact: busy experts as FP16 GEMMs)" : "window-arithmetic");
    plan_ = b;
    std::fputs(b, stderr);
    if (p.o.compact_keep > 0) {
        std::snprintf(b, sizeof b, "ds prefill: COMPACT truncation (opt-in, NOT exact): decoder layers compute the last %lld rows only\n",
                      (long long) p.o.compact_keep);
        plan_ += b;
        std::fputs(b, stderr);
    }
    if (std::getenv("KURHAH_DS_PF_TYPES"))   // the dense tensors' ggml types per layer (q_a q_b kv out_a out_b shexp gate/up/down)
        for (int64_t l = 0; l < p.NL; ++l) {
            const DsLayerT& L = p.m.layer(l);
            std::fprintf(stderr, "ds prefill types layer %lld: q_a %d q_b %d kv %d out_a %d out_b %d shexp %d/%d/%d (N %lld Q %lld G %lld OL %lld FFS %lld)\n",
                         (long long) l, L.q_a.type, L.q_b.type, L.kv.type, L.out_a.type, L.out_b.type, L.shexp_gate.type, L.shexp_up.type,
                         L.shexp_down.type, (long long) p.N, (long long) p.Q, (long long) p.G, (long long) p.OL, (long long) p.FFS);
        }
    stats_.chunk_used = Mc;
    stats_.lent_bytes = own ? 0 : need;
    p.alloc_host(std::max<int64_t>(Mc * p.K, 4096));
    struct DepthGuard {
        DiskTier* t;
        int old;
        ~DepthGuard() { if (t) t->set_depth(old); }
    } depth_guard{w.m_.tier(), w.m_.tier() ? w.m_.tier()->depth() : 0};
    if (w.m_.tier()) w.m_.tier()->set_depth(32);   // a prompt streams many cold experts: bulk reads, deeper than the decode's
    w.note_tokens(pos0, tokens, n);
    int64_t done = 0;
    if (lm) {
        std::vector<int64_t> c0s;
        for (size_t ci = 0; ci < lens.size(); ++ci) { c0s.push_back(done); done += lens[ci]; }
        // the Engram rows of each (Engram layer, chunk) in the order they are used, read one ahead on a background thread
        std::vector<std::pair<int, size_t>> jobs;
        for (int l = 0; l < (int) p.NL; ++l)
            if (p.d.layer[(size_t) l].engram >= 0)
                for (size_t ci = 0; ci < lens.size(); ++ci) jobs.emplace_back(p.d.layer[(size_t) l].engram, ci);
        static const bool bulk_eng = [] { const char* v = std::getenv("KURHAH_DS_PF_ENG_BULK"); return !v || std::atoi(v) != 0; }();
        if (!bulk_eng) jobs.clear();
        size_t next_job = 0;
        std::future<std::vector<float>> pending;
        auto launch = [&] {
            if (next_job >= jobs.size()) return;
            const auto [e, ci] = jobs[next_job++];
            const int64_t P = pos0 + c0s[ci], M = lens[ci];
            pending = std::async(std::launch::async, [&w, P, M, e = e] { std::vector<float> v; w.engram_bulk(P, M, v, e); return v; });
        };
        struct Drain { std::future<std::vector<float>>& f; ~Drain() { if (f.valid()) f.wait(); } } drain{pending};
        launch();
        p.prestage(0);
        p.finish_cold(0);
        for (int l = 0; l < (int) p.NL; ++l) {
            p.prestage(l + 1);   // copied while this layer computes
            const int eng = p.d.layer[(size_t) l].engram;
            for (size_t ci = 0; ci < lens.size(); ++ci) {
                const int64_t M = lens[ci], c0 = c0s[ci];
                const bool last = final && ci + 1 == lens.size();   // a non-final segment: the encoder and layer 20's compressor only
                std::vector<float> rows;
                if (eng >= 0 && bulk_eng) {
                    const auto tw = Clock::now();
                    rows = pending.get();
                    p.ph_ms[9] += std::chrono::duration<double, std::milli>(Clock::now() - tw).count();   // the Engram rows' wait (host)
                    launch();
                }
                w.pos_ = pos0 + c0;
                p.set_views(c0);
                p.tr_c0 = c0;
                const auto tp = Clock::now();
                p.process_chunk(tokens + c0, M, pos0 + c0, last, l, eng >= 0 ? &rows : nullptr);
                p.ph_ms[10] += std::chrono::duration<double, std::milli>(Clock::now() - tp).count();
                ok(cudaGetLastError(), "the layer's kernels");
            }
            p.layer_done(l);
            p.finish_cold(l + 1);   // the next layer's disk reads (issued with its prestage) into its buffer
        }
        ok(cudaStreamSynchronize(p.cs), "layers");
        stats_.chunks += (int64_t) lens.size();
    } else
        for (size_t ci = 0; ci < lens.size(); ++ci) {
            const int64_t M = lens[ci];
            const bool last = final && ci + 1 == lens.size();
            w.pos_ = pos0 + done;
            p.tr_c0 = done;
            p.process_chunk(tokens + done, M, pos0 + done, last);
            ok(cudaGetLastError(), "the chunk's kernels");
            ok(cudaStreamSynchronize(p.cs), "chunk");
            done += M;
            ++stats_.chunks;
        }
    p.finish_cold(p.cold_layer);   // an error path may leave reads in flight: give the slots back
    p.release_cold();
    ok(cudaStreamSynchronize(p.pre), "prestage stream");
    ok(cudaStreamSynchronize(p.copy), "expert stream");
    if (p.tr_on) {   // the prompt's records, in position order (a (row, layer) pair not computed keeps class 3)
        const size_t NLK = (size_t) p.NL * (size_t) p.K;
        RoutingTrace& tr = *p.o.trace;
        for (int64_t r = 0; r < n; ++r)
            tr.add_token(RoutingTrace::kPrompt, row_win[(size_t) r], (uint32_t) (pos0 + r), tokens[r], p.tr_ids.data() + (size_t) r * NLK,
                         p.tr_cls.data() + (size_t) r * NLK, p.tr_w.data() + (size_t) r * NLK, p.tr_n.data() + (size_t) r * NLK);
        p.tr_on = false;
        std::vector<int32_t>().swap(p.tr_ids);
        std::vector<uint8_t>().swap(p.tr_cls);
        std::vector<float>().swap(p.tr_w);
        std::vector<float>().swap(p.tr_n);
    }
    ok(cudaEventRecord(p.done_ev, p.cs), "prompt done");
    if (!own) w.refill_cache_async(p.done_ev);
    refill.done = true;
    w.set_position(pos0 + n);
    stats_.tokens += n;
    stats_.ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (p.o.fast)
        std::fprintf(stderr, "ds prefill fast (cumulative): %lld busy experts as FP16 GEMMs, %lld of their entries\n", (long long) p.fat_experts,
                     (long long) p.fat_entries);
    if (p.ph_ms[0] + p.ph_ms[5] > 0) {
        std::fprintf(stderr, "ds prefill stages (KURHAH_DS_PREFILL_TIMING, cumulative ms): engram %.0f, hc+norm+compressor %.0f, q/kv dense %.0f, "
                             "attention %.0f, out-proj+FFN dense+router+shared %.0f, routed experts %.0f, combine %.0f\n",
                     p.ph_ms[0], p.ph_ms[1], p.ph_ms[2], p.ph_ms[3], p.ph_ms[4], p.ph_ms[5], p.ph_ms[6]);
        std::fprintf(stderr, "ds prefill stages (detail): out-proj+hc_post %.0f, FFN hc mixes+norm+router (+ shared per group) %.0f, shared expert %.0f, "
                             "Engram rows wait %.0f, process_chunk total %.0f\n",
                     p.ph_ms[7], p.ph_ms[8], p.ph_ms[4], p.ph_ms[9], p.ph_ms[10]);
    }
    if (ds::att_prof_ms[0] + ds::att_prof_ms[2] > 0)
        std::fprintf(stderr, "ds prefill attention phases (KURHAH_DS_ATT_PROF, cumulative ms): indexer scores %.0f, selection %.0f, attention %.0f\n",
                     ds::att_prof_ms[0], ds::att_prof_ms[1], ds::att_prof_ms[2]);
}

void DsPrefill::run_seg_split(const int32_t* tokens, int64_t n, bool final) {
    Impl& p0 = *impl_;
    Impl& p1 = *impl1_;
    DsWindow& w = p0.w;
    const auto t0 = Clock::now();
    p0.stats = &stats_;
    p1.stats = &stats_;
    p0.seg_final = final;
    p1.seg_final = final;
    const int64_t pos0 = w.position();
    if (pos0 + n > w.backed_cells()) fail("the prompt does not fit in the context");
    const int64_t need_last = std::min<int64_t>(n, p0.o.compact_keep > 0 ? p0.o.compact_keep : (int64_t) kTail * (p0.NL - 1 - p0.kEncoder) + kTail);
    std::vector<int64_t> lens;
    for (int64_t rem = n; rem > 0;) {
        if (rem <= p0.o.chunk) { lens.push_back(rem); break; }
        const int64_t c = std::min<int64_t>(p0.o.chunk, rem - need_last);
        lens.push_back(c);
        rem -= c;
    }
    int64_t Mc = 0;
    for (int64_t l : lens) Mc = std::max(Mc, l);
    const bool lm = p0.o.layer_major && !p0.o.cpu_lane && !p0.o.mmq;
    p0.Mc = p1.Mc = Mc;
    p0.n_prompt = p1.n_prompt = n;
    p0.tail_c0 = p1.tail_c0 = lm ? n - lens.back() : 0;
    for (int b = 0; b < 2; ++b) {
        p0.lb_layer[b] = p1.lb_layer[b] = -1;
        p0.lb_free_rec[b] = p1.lb_free_rec[b] = false;
    }
    const int S = w.split_layer();
    std::vector<int64_t> c0s;
    { int64_t d0 = 0; for (size_t ci = 0; ci < lens.size(); ++ci) { c0s.push_back(d0); d0 += lens[ci]; } }

    // Pinned host staging for the L19 -> L20 boundary (R: [n, 4*N], preF: [n, 4])
    const size_t xfer_R_bytes = (size_t) n * 4 * (size_t) p0.N * sizeof(float);
    const size_t xfer_preF_bytes = (size_t) n * 4 * sizeof(float);
    float *h_R = nullptr, *h_preF = nullptr;
    ok(cudaHostAlloc((void**) &h_R, xfer_R_bytes, cudaHostAllocPortable), "split prefill h_R");
    ok(cudaHostAlloc((void**) &h_preF, xfer_preF_bytes, cudaHostAllocPortable), "split prefill h_preF");
    struct XferFree {
        float *a, *b;
        ~XferFree() { if (a) cudaFreeHost(a); if (b) cudaFreeHost(b); }
    } xfer_free{h_R, h_preF};

    // Routing trace setup (if requested)
    std::vector<uint32_t> row_win;
    p0.tr_on = p1.tr_on = false;
    if (p0.o.trace && p0.o.compact_keep == 0) {
        const size_t NLK = (size_t) p0.NL * (size_t) p0.K;
        for (Impl* pp : {&p0, &p1}) {
            pp->tr_ids.assign((size_t) n * NLK, 0);
            pp->tr_cls.assign((size_t) n * NLK, 3);
            pp->tr_w.assign((size_t) n * NLK, 0.0f);
            pp->tr_n.assign((size_t) n * NLK, 0.0f);
        }
        row_win.resize((size_t) n);
        int64_t r0 = 0;
        for (int64_t len : lens) {
            const uint32_t wid = p0.o.trace->next_window();
            for (int64_t r = r0; r < r0 + len; ++r) row_win[(size_t) r] = wid;
            r0 += len;
        }
        { ScopedDevice sd0(0); ok(cudaMalloc((void**) &p0.tr_nrm_dev, (size_t) Mc * (size_t) p0.K * 4), "trace norms gpu0"); }
        { ScopedDevice sd1(1); ok(cudaMalloc((void**) &p1.tr_nrm_dev, (size_t) Mc * (size_t) p1.K * 4), "trace norms gpu1"); }
        p0.tr_on = p1.tr_on = true;
    }
    struct TrFreeSplit {
        float *&d0, *&d1;
        ~TrFreeSplit() {
            if (d0) { ScopedDevice sd0(0); cudaFree(d0); d0 = nullptr; }
            if (d1) { ScopedDevice sd1(1); cudaFree(d1); d1 = nullptr; }
        }
    } tr_free{p0.tr_nrm_dev, p1.tr_nrm_dev};

    struct DepthGuard {
        DiskTier* t;
        int old;
        ~DepthGuard() { if (t) t->set_depth(old); }
    } depth_guard{w.m_.tier(), w.m_.tier() ? w.m_.tier()->depth() : 0};
    if (w.m_.tier()) w.m_.tier()->set_depth(32);
    w.note_tokens(pos0, tokens, n);

    auto run_gpu_stage = [&](Impl& p, int dev, int l0, int l1, bool copy_in, bool copy_out) {
        ScopedDevice sd(dev);
        uint64_t lbb = 0;
        if (lm) {
            const uint64_t base = p.carve(n, Mc, 0, nullptr);
            const uint64_t fr = vram_free(), reserve = vram_reserve(w.cache_gpu(dev).o_.runtime, w.o_.vram_reserve_mib);
            const uint64_t cbytes = w.cache_bytes_gpu(dev);
            const uint64_t room = (!p.o.own && base <= cbytes) ? cbytes : (fr > reserve ? fr - reserve : 0);
            uint64_t layer_max = 0;
            for (int l = l0; l < l1; ++l)
                layer_max = std::max<uint64_t>(layer_max, (uint64_t) p.NE * ((p.m.experts().layer(l).blob_bytes + 255) & ~255ull));
            const uint64_t want = p.o.lb_mib < 0 ? layer_max : (uint64_t) p.o.lb_mib << 20;
            if (room > base) lbb = std::min<uint64_t>(want, (room - base) / 2) & ~255ull;
            if (lbb < layer_max / 4) lbb = 0;
        }
        const uint64_t need = lm ? p.carve(n, Mc, lbb, nullptr) : p.carve(Mc, Mc, 0, nullptr);
        const uint64_t cbytes = w.cache_bytes_gpu(dev);
        const bool own = p.o.own || need > cbytes;
        struct OwnBuf { int d; void* ptr = nullptr; ~OwnBuf() { if (ptr) { ScopedDevice s(d); cudaFree(ptr); } } } own_buf{dev, nullptr};
        uint8_t* region = nullptr;
        if (own) {
            const uint64_t fr = vram_free(), reserve = vram_reserve(w.cache_gpu(dev).o_.runtime, w.o_.vram_reserve_mib);
            if (need + reserve > fr) fail("gpu" + std::to_string(dev) + ": cannot lend " + std::to_string(need >> 20) + " MiB and free " + std::to_string(fr >> 20) + " MiB");
            ok(cudaMalloc(&own_buf.ptr, need), "prefill buffers split");
            region = (uint8_t*) own_buf.ptr;
        } else {
            region = w.lend_cache_gpu(dev, need);
            if (!region) fail("no expert cache to lend from on gpu" + std::to_string(dev));
        }
        struct Refill {
            DsWindow& w;
            int dev;
            cudaStream_t cs, copy;
            bool done = false;
            ~Refill() {
                if (done) return;
                ScopedDevice s(dev);
                cudaStreamSynchronize(copy);
                cudaStreamSynchronize(cs);
                try { w.refill_cache_gpu(dev); } catch (const std::exception& e) { std::fprintf(stderr, "ds prefill gpu%d: refill failed: %s\n", dev, e.what()); }
            }
        } refill{w, dev, p.cs, p.copy, own};
        if (const char* pz = std::getenv("KURHAH_DS_PF_POISON")) ok(cudaMemsetAsync(region, std::atoi(pz) & 255, need, p.cs), "poison");
        if (lm) p.carve(n, Mc, lbb, region);
        else p.carve(Mc, Mc, 0, region);
        ok(cudaMemsetAsync(p.zero16, 0, 16 * sizeof(int32_t), p.cs), "zero flags");
        if (p.o.fast) {
            if (!p.blas) w.cache_gpu(dev).make_room(kBlasEst, "a cuBLAS handle");
            if (!p.blas && cublasCreate(&p.blas) != CUBLAS_STATUS_SUCCESS) fail("cublasCreate");
            if (cublasSetStream(p.blas, p.cs) != CUBLAS_STATUS_SUCCESS || cublasSetWorkspace(p.blas, p.blas_ws, Impl::kBlasWs) != CUBLAS_STATUS_SUCCESS)
                fail("cuBLAS stream / workspace");
        }
        char b[420];
        std::snprintf(b, sizeof b, "ds prefill plan [GPU %d L%d..%d]: %lld tokens in %zu chunk(s) (largest %lld), %s, buffers %.0f MiB %s (cache %.0f MiB; lb 2 x %.0f MiB), %s experts\n",
                      dev, l0, l1 - 1, (long long) n, lens.size(), (long long) Mc, lm ? "layer-major" : "chunk-major",
                      need / 1048576.0, own ? "own" : "lent", cbytes / 1048576.0, lbb / 1048576.0,
                      p.o.mmq ? "MMQ" : p.o.fast ? "FAST" : "window-arithmetic");
        if (dev == 0) plan_ = b; else plan_ += b;
        std::fputs(b, stderr);
        if (dev == 0) { stats_.chunk_used = Mc; stats_.lent_bytes = own ? 0 : need; }
        else { stats_.lent_bytes += own ? 0 : need; }
        p.alloc_host(std::max<int64_t>(Mc * p.K, 4096));

        if (lm) {
            if (copy_in) {
                ok(cudaMemcpyAsync(p.g_R, h_R, xfer_R_bytes, cudaMemcpyHostToDevice, p.cs), "split prefill R h2d");
                ok(cudaMemcpyAsync(p.g_preF, h_preF, xfer_preF_bytes, cudaMemcpyHostToDevice, p.cs), "split prefill preF h2d");
            }
            std::vector<std::pair<int, size_t>> jobs;
            for (int l = l0; l < l1; ++l)
                if (p.d.layer[(size_t) l].engram >= 0)
                    for (size_t ci = 0; ci < lens.size(); ++ci) jobs.emplace_back(p.d.layer[(size_t) l].engram, ci);
            static const bool bulk_eng = [] { const char* v = std::getenv("KURHAH_DS_PF_ENG_BULK"); return !v || std::atoi(v) != 0; }();
            if (!bulk_eng) jobs.clear();
            size_t next_job = 0;
            std::future<std::vector<float>> pending;
            auto launch = [&] {
                if (next_job >= jobs.size()) return;
                const auto [e, ci] = jobs[next_job++];
                const int64_t P = pos0 + c0s[ci], M = lens[ci];
                pending = std::async(std::launch::async, [&w, P, M, e = e] { std::vector<float> v; w.engram_bulk(P, M, v, e); return v; });
            };
            struct Drain { std::future<std::vector<float>>& f; ~Drain() { if (f.valid()) f.wait(); } } drain{pending};
            launch();
            p.prestage(l0);
            p.finish_cold(l0);
            for (int l = l0; l < l1; ++l) {
                p.prestage(l + 1);
                const int eng = p.d.layer[(size_t) l].engram;
                for (size_t ci = 0; ci < lens.size(); ++ci) {
                    const int64_t M = lens[ci], c0 = c0s[ci];
                    const bool last = final && ci + 1 == lens.size();
                    std::vector<float> rows;
                    if (eng >= 0 && bulk_eng) {
                        const auto tw = Clock::now();
                        rows = pending.get();
                        p.ph_ms[9] += std::chrono::duration<double, std::milli>(Clock::now() - tw).count();
                        launch();
                    }
                    w.pos_ = pos0 + c0;
                    p.set_views(c0);
                    p.tr_c0 = c0;
                    const auto tp = Clock::now();
                    p.process_chunk(tokens + c0, M, pos0 + c0, last, l, eng >= 0 ? &rows : nullptr);
                    p.ph_ms[10] += std::chrono::duration<double, std::milli>(Clock::now() - tp).count();
                    ok(cudaGetLastError(), "split prefill layer kernels");
                }
                p.layer_done(l);
                p.finish_cold(l + 1);
            }
            if (copy_out) {
                ok(cudaMemcpyAsync(h_R, p.g_R, xfer_R_bytes, cudaMemcpyDeviceToHost, p.cs), "split prefill R d2h");
                ok(cudaMemcpyAsync(h_preF, p.g_preF, xfer_preF_bytes, cudaMemcpyDeviceToHost, p.cs), "split prefill preF d2h");
            }
            ok(cudaStreamSynchronize(p.cs), "split prefill layers");
            if (dev == 0) stats_.chunks += (int64_t) lens.size();
        } else {
            for (size_t ci = 0; ci < lens.size(); ++ci) {
                const int64_t M = lens[ci], c0 = c0s[ci];
                const bool last = final && ci + 1 == lens.size();
                if (copy_in) {
                    ok(cudaMemcpyAsync(p.g_R, h_R + (size_t) c0 * 4 * (size_t) p.N, (size_t) M * 4 * (size_t) p.N * 4, cudaMemcpyHostToDevice, p.cs), "split cm R h2d");
                    ok(cudaMemcpyAsync(p.g_preF, h_preF + (size_t) c0 * 4, (size_t) M * 4 * 4, cudaMemcpyHostToDevice, p.cs), "split cm preF h2d");
                }
                w.pos_ = pos0 + c0;
                p.set_views(0);
                p.tr_c0 = c0;
                p.process_chunk(tokens + c0, M, pos0 + c0, last);
                ok(cudaGetLastError(), "split prefill chunk kernels");
                if (copy_out) {
                    ok(cudaMemcpyAsync(h_R + (size_t) c0 * 4 * (size_t) p.N, p.g_R, (size_t) M * 4 * (size_t) p.N * 4, cudaMemcpyDeviceToHost, p.cs), "split cm R d2h");
                    ok(cudaMemcpyAsync(h_preF + (size_t) c0 * 4, p.g_preF, (size_t) M * 4 * 4, cudaMemcpyDeviceToHost, p.cs), "split cm preF d2h");
                }
                ok(cudaStreamSynchronize(p.cs), "split prefill chunk");
                if (dev == 0) ++stats_.chunks;
            }
        }
        p.finish_cold(p.cold_layer);
        p.release_cold();
        ok(cudaStreamSynchronize(p.pre), "prestage stream");
        ok(cudaStreamSynchronize(p.copy), "expert stream");
        ok(cudaEventRecord(p.done_ev, p.cs), "prompt stage done");
        if (!own) w.refill_cache_async_gpu(dev, p.done_ev);
        refill.done = true;
    };

    // Stage 0 on GPU 0 (L0..S-1); async cache refill starts immediately while GPU 1 computes L_S..NL-1!
    run_gpu_stage(p0, 0, 0, S, false, true);
    // Stage 1 on GPU 1 (L_S..NL-1)
    run_gpu_stage(p1, 1, S, (int) p1.NL, true, false);

    if (p0.tr_on) {
        const size_t NLK = (size_t) p0.NL * (size_t) p0.K;
        const size_t SK = (size_t) S * (size_t) p0.K;
        const size_t restK = NLK - SK;
        for (int64_t r = 0; r < n; ++r) {
            std::memcpy(p0.tr_ids.data() + (size_t) r * NLK + SK, p1.tr_ids.data() + (size_t) r * NLK + SK, restK * sizeof(int32_t));
            std::memcpy(p0.tr_cls.data() + (size_t) r * NLK + SK, p1.tr_cls.data() + (size_t) r * NLK + SK, restK * sizeof(uint8_t));
            std::memcpy(p0.tr_w.data() + (size_t) r * NLK + SK, p1.tr_w.data() + (size_t) r * NLK + SK, restK * sizeof(float));
            std::memcpy(p0.tr_n.data() + (size_t) r * NLK + SK, p1.tr_n.data() + (size_t) r * NLK + SK, restK * sizeof(float));
        }
        RoutingTrace& tr = *p0.o.trace;
        for (int64_t r = 0; r < n; ++r)
            tr.add_token(RoutingTrace::kPrompt, row_win[(size_t) r], (uint32_t) (pos0 + r), tokens[r], p0.tr_ids.data() + (size_t) r * NLK,
                         p0.tr_cls.data() + (size_t) r * NLK, p0.tr_w.data() + (size_t) r * NLK, p0.tr_n.data() + (size_t) r * NLK);
        for (Impl* pp : {&p0, &p1}) {
            pp->tr_on = false;
            std::vector<int32_t>().swap(pp->tr_ids);
            std::vector<uint8_t>().swap(pp->tr_cls);
            std::vector<float>().swap(pp->tr_w);
            std::vector<float>().swap(pp->tr_n);
        }
    }
    w.set_position(pos0 + n);
    stats_.tokens += n;
    stats_.ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}  // namespace kurhah
