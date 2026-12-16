// DeepSeek-V4.1-Flash compressed sparse attention (CSA): Kurhah's own kernels, no vendored arithmetic.
//
// Reference: llama.cpp PR ggml-org#30817 head b72050d (+ unsloth#292 deterministic top-k, a1f763836 / 1cbfdd014),
// src/models/deepseek41.cpp build_attention41, src/llama-kv-cache-dsv4.cpp dsv4_build_comp_plan,
// ggml-cpu ops.cpp (rope, rms_norm, soft_max with sinks, lightning_indexer, top_k), ggml-cuda top-k.cu (radix:
// lowest-index ties, [above-cut ascending | ties ascending] output). Formulas, per layer il at position p:
//   q    = rope(wq_b . rmsnorm(wq_a . x) * q_a_norm)            64 heads x 512, rope on the last 64 dims (NORM pairs)
//   kv   = rope(rmsnorm(wkv . x) * kv_norm)                      one shared 512 latent, K = V
//   window keys: kv of positions p-127 .. p (sliding window 128, the token itself included)
//   compressed keys (layers with compress ratio r != 0): rows of the KV-source layer's compressed cache (layers
//     2/8/14 for r = 2, layer 20 for r = 1), n_visible(p) = (p + 1) / r rows; row i covers positions r*i .. r*i+r-1:
//     comp_i = rmsnorm(sum_j kv_j * softmax_j(gate_j)) * comp_norm  (per channel; r = 1: no gate, comp = kv)
//     index key ik_i = rope(rmsnorm(indexer_attn_k . comp_i) * k_norm)   (128, rope on dims 64..127)
//     row stored F16 = [ rope(comp_i) (512) | ik_i (128) ], rope at position r*i (first token of the group)
//   indexer (index-source layers 2/8/14/20/24/28/32/36; others reuse the latest source's selection):
//     score_i = sum_h relu(rope(iq_h) . ik_i) * (iw_h / sqrt(128 * 32)),  iq = indexer_q_b . qr, iw = indexer_proj . x
//     top-512 by score, ties to the lowest row index (radix top-k of #292)
//   candidate blocks (two-level): at layer 20, block score = max over its 8 rows, the block of the newest row pinned,
//     top-2048 blocks; layers 24/28/32/36 score only rows inside those blocks
//   attention: softmax over [window keys | selected compressed keys] of q.k / sqrt(512), plus a per-head sink logit
//     in the denominator (ggml soft_max_ext + sinks); o = sum p k (V = K); out = rope^-1(o) at p (de-rope)
// RoPE: compressed layers (r != 0) use base 160000 + YaRN (factor 16, orig 65536, beta 32 / 1, attn factor that
// cancels ggml's mscale: dsv4_rope_attn_factor); window-only layers (r = 0) use base 10000, no scaling.
//
// Graph capture: every kernel reads the position of row 0 from device memory (d_pos0, row t is at *d_pos0 + t); grid
// sizes depend only on host-known maxima, so one captured graph serves every position (no per-window node patching).
// Window invariance: row t of a T-row call reads only positions <= its own, and every per-row computation (and its
// summation order) is independent of T and of the row's place in the call, so a T-row window equals T one-token
// calls bit for bit, and the prefill variant (N rows in one call, sub-chunked) equals N one-token calls bit for bit.
// Rejected verify rows need no rollback: the raw ring has 256 slots (>= 128 + 8 - 1 + 8), the compressor state 16
// slots, compressed rows are addressed by position and their visibility follows from the position.
//
// Numerical contract (CONTRAT-NUMERIQUE): fp32 in a fixed order, no atomics in any float sum; against a fp64 CPU
// reference fed the same stored values, max |delta| / sum |terms| <= 1e-5; discrete decisions (top-512, candidate
// blocks) identical to the exact selection on the GPU's own scores (tools/ds_attn_check.cpp).
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "ds_di.h"

namespace kurhah::ds {

constexpr int kIdxDim = 128;       // indexer key length (both the real and the tiny model)
constexpr int kMaxRows = 8;        // decode window rows
constexpr int kRing = 256;         // raw window ring slots per layer (power of two)
constexpr int kStateSlots = 16;    // compressor state slots (ratio 2), position % 16
constexpr int kMaxIdxHeads = 64;
constexpr int kMaxHeads = 64;
constexpr int kPvSplit = 128;      // keys per split-K chunk of the attention weighted sum

struct Geom {
    int n_head = 64;
    int head_dim = 512;            // 512 (real) or 64 (tiny llama.cpp model); kernels are instantiated for both
    int n_rot = 64;
    int window = 128;
    int idx_head = 32;
    int top_k = 512;
    int cand_blocks = 2048;        // candidate top-k blocks (two-level selection)
    int cand_bs = 8;               // rows per candidate block
    float eps = 1e-20f;            // attention.layer_norm_rms_epsilon (9.99999968e-21 in the GGUF)
    // reference mimics (off = Kurhah's fp32 path): q rounded to F16 before q.k, probabilities rounded to F16 before the
    // weighted sum (what llama.cpp's CUDA attention may do; decided by the tiny-model traces, never by a threshold)
    bool round_q_f16 = false;
    bool round_p_f16 = false;      // unfused path only
    // attention structure: false = fused split-K (online softmax, the flash-attention structure, default); true = scores,
    // normalised softmax, then the weighted sum (llama.cpp's non-FA structure; the only one that supports round_p_f16)
    bool unfused = false;
    // the last row of a call rebuilds the compressed row of its group in progress (masked until complete), as llama.cpp
    // does token by token (it writes it to a scratch slot at rope position 0; here to the group's own row, rope at the
    // group start, overwritten when the group completes). No effect on any output.
    bool partial_rows = true;
    // exact skips (no effect on any output): no indexer scores while n_visible <= top_k (every visible row is
    // selected: <= 1024 positions on the ratio-2 layers, <= 512 on the ratio-1 layers), no block scores while the
    // blocks number <= cand_blocks (<= 16384 rows)
    bool exact_skips = true;
    // the prompt path's form of the fused attention (att_rows_kernel: every split of a row in one block, the combine in registers;
    // bitwise the two-kernel form). Set by DsPrefill only; the window keeps the two-kernel form.
    bool prompt_fused = false;
    // FAST prompt path (DsPrefillOptions::fast, opt-in, NOT exact): the attention on the tensor cores (att_mma_kernel: FP16 q / keys /
    // probabilities, FP32 sums, one block per row and all 64 heads; head_dim 512, sm_80+). Set by DsPrefill only.
    bool prompt_mma = false;
    // DeepInfer mode (ds_di.h, opt-in, non-exact): compressed rows and window rows are packed bytes, see ds_di.h
    bool di = false;
    int comp_row() const { return head_dim + kIdxDim; }   // F16 values per compressed row (exact path)
    int comp_row_bytes() const { return di ? di_comp_row_bytes(head_dim) : comp_row() * 2; }
    int win_row_bytes() const { return di ? di_win_row_bytes(head_dim) : head_dim * 2; }
    int max_keys() const { return window + top_k; }
};

// RoPE of one layer kind, all values computed on the host exactly as ggml does (ggml_rope_yarn_corr_dims, powf).
struct Rope {
    float theta_scale = 1.f;   // powf(freq_base, -2 / n_rot)
    float freq_scale = 1.f;
    float ext_factor = 0.f;
    float attn_factor = 1.f;
    float corr0 = 0.f, corr1 = 0.f;
};
// compressed = compress ratio != 0 (base 160000 + YaRN), else base 10000 plain.
Rope make_rope(bool compressed, int n_rot, float freq_base = 10000.f, float comp_base = 160000.f, float yarn_factor = 16.f,
               int n_ctx_orig = 65536, float beta_fast = 32.f, float beta_slow = 1.f);

// Device state of one KV-source layer (2/8/14 ratio 2, 20 ratio 1).
struct CompCache {
    uint16_t* rows = nullptr;      // F16 [n_rows_cap][head_dim + 128]: [rope(comp) | ik]
    float* st_kv = nullptr;        // F32 [kStateSlots][head_dim] raw compressor kv of position x at slot x % 16 (r = 2)
    float* st_gate = nullptr;      // F32 [kStateSlots][head_dim] raw gate scores (r = 2)
    int ratio = 2;
    int n_rows_cap = 0;            // ceil(ctx / ratio)
    float* dbg_latent = nullptr;   // test hook: compress writes the pre-rope normalised latent of the rows it writes [T][D]
};

// Selection of one index-source layer for the T rows of the current call (consumers read it).
struct Sel {
    int32_t* topk = nullptr;       // [T][top_k] compressed row ids: [above-cut ascending | ties ascending]
    int32_t* ntop = nullptr;       // [T]
};
// Candidate blocks of the candidate-source layer (20) for the T rows: flag[t * flag_stride + b] = 1 if selected.
struct Cand {
    uint8_t* flag = nullptr;
    int flag_stride = 0;           // >= ceil(n_rows_cap / cand_bs)
    float* blk_score = nullptr;    // scratch [T][flag_stride]
};

// ---- memory layout -----------------------------------------------------------------------------------------------
struct KvLayout {
    std::size_t ring_bytes = 0;    // all layers' raw window rings
    std::size_t comp_bytes = 0;    // compressed caches of the KV sources
    std::size_t state_bytes = 0;   // compressor states
    std::size_t total() const { return ring_bytes + comp_bytes + state_bytes; }
};
// ratios[n_layer], kv_src[n_layer] (layer owns a compressed cache), ctx = context capacity in tokens.
KvLayout kv_layout(const Geom& g, int n_layer, const int* ratios, const bool* kv_src, int ctx);

// Per-call scratch (T <= max_rows rows; the prefill driver uses max_rows = its sub-chunk).
struct Scratch {
    float* idx_scores = nullptr;   // [max_rows][score_stride]
    int score_stride = 0;          // >= n_rows_cap of the largest compressed cache
    float* att = nullptr;          // [max_rows][n_head][max_keys] raw scores, then probabilities
    float* partial = nullptr;      // [n_split][max_rows][n_head][head_dim]
    float* part_ml = nullptr;      // [n_split][max_rows][n_head][2] split max / sum (fused path)
    uint16_t* dec = nullptr;       // DI mode only: F16 [kRing + max_rows * top_k][head_dim]: the decoded ring, then the gathered rows
};
std::size_t scratch_dec_bytes(const Geom& g, int max_rows);   // 0 unless g.di
std::size_t scratch_att_bytes(const Geom& g, int max_rows);
std::size_t scratch_partial_bytes(const Geom& g, int max_rows);
std::size_t scratch_ml_bytes(const Geom& g, int max_rows);

// ---- DeepInfer mode (ds_di_cache.cu, ds_di_hc.cu; see ds_di.h). Called only when Geom::di. ----
// current rows: cur (F16, the new rows' values) -> E4M3 + UE8M0/32 dequantized in place; ring bytes if write_ring
void di_window_pack(const Geom& g, uint16_t* cur, uint8_t* ring, bool write_ring, bool inplace, const int32_t* d_pos0,
                    int n_rows, cudaStream_t s);
// the ring's bytes -> F16 slots (all kRing slots)
void di_decode_ring(const Geom& g, const uint8_t* ring, uint16_t* dec, cudaStream_t s);
// dec[t * top_k + j] = dequantized main part of comp row topk[t * top_k + j] (ids outside [0, cap): zeros)
void di_gather_comp(const Geom& g, const uint8_t* rows, int cap, const int32_t* topk, int n_rows, uint16_t* dec, cudaStream_t s);
// index queries [n_rows][n_idx_heads][128] (F32, roped) -> E2M1 x UE8M0/32 dequantized in place
void di_quant_iq(float* iq, int n_rows, int n_idx_heads, cudaStream_t s);

// ---- kernels -----------------------------------------------------------------------------------------------------
// y[t] = rmsnorm(x[t]) * w (ggml rms_norm then mul), n values per row (qr: 1280).
void rmsnorm_rows(const float* x, const float* w, float* y, int n_rows, int n, float eps, cudaStream_t s);

// In-place RoPE (NORM pairs) of the last n_rot dims of each of n_vec vectors of length vec_len per row, at position
// *d_pos0 + t (q: n_vec 64, vec_len 512; indexer q: 32, 128).
void rope_rows(float* x, int n_rows, int n_vec, int vec_len, int n_rot, const Rope& r, const int32_t* d_pos0,
               cudaStream_t s);

// cur[t] = F16(rope(rmsnorm(kv_raw[t]) * norm_w)); with write_ring also ring[(p & 255)] = cur[t] (decode: safe for
// T <= 8; the prefill driver writes the ring after the attention with ring_commit).
void kv_append(const Geom& g, const float* kv_raw, const float* norm_w, const Rope& r, uint16_t* cur, uint16_t* ring,
               bool write_ring, const int32_t* d_pos0, int n_rows, cudaStream_t s);
// ring[p & 255] = cur[t] for the rows within the last 256 positions of the call.
void ring_commit(const Geom& g, const uint16_t* cur, uint16_t* ring, const int32_t* d_pos0, int n_rows, cudaStream_t s);

// Compressor of a KV-source layer: every row t whose position closes a group ((p + 1) % ratio == 0) writes compressed
// row p / ratio; the rows' raw (kv, gate) are then persisted in the state. kv_raw = attn_compressor_kv . x, gate_raw =
// attn_compressor_gate . x (null for ratio 1), both F32 [T][head_dim]. idx_k: BF16 [128][head_dim] (indexer.attn_k,
// ggml ne0 = head_dim). Positions < *d_pos0 are read from the state (they must have been written by earlier calls).
void compress(const Geom& g, CompCache& c, const float* kv_raw, const float* gate_raw, const float* comp_norm,
              const uint16_t* idx_k, const float* idx_k_norm, const Rope& r, const int32_t* d_pos0, int n_rows,
              cudaStream_t s);

// Lightning indexer scores of the rows visible to each row: scores[t * stride + i], i < n_visible(t). iq: F32
// [T][idx_head][128] already roped (rope_rows), w_raw: F32 [T][idx_head] = indexer.proj . x (scaled here by
// 1/sqrt(128 * idx_head), one rounding as ggml_scale). cand (may be null): rows outside the flagged blocks are not
// scored (the selection skips them). round_q_f16: iq rounded to F16 first (what llama.cpp's fused CUDA kernel does).
void idx_scores(const Geom& g, const CompCache& c, const float* iq, const float* w_raw, const Cand* cand,
                bool round_q_f16, const int32_t* d_pos0, int n_rows, const Scratch& sc, cudaStream_t s);

// Selection from the scores. pick_cand: first the candidate blocks (block max, newest block pinned, top cand_blocks,
// lowest-index ties) into cand.flag, then the row's own top-k over all its rows; use_cand: top-k among the rows of the
// flagged blocks only; neither: plain top-k. K = min(top_k, number of eligible rows).
void select(const Geom& g, int ratio, const Scratch& sc, const Cand* cand, bool pick_cand, bool use_cand,
            const Sel& out, const int32_t* d_pos0, int n_rows, cudaStream_t s);

// Attention of T rows: q F32 [T][n_head][head_dim] (roped), window keys from cur (rows at positions *d_cur_pos0 ..,
// F16 [.][head_dim]) for positions >= *d_cur_pos0 and from the ring below, compressed keys = sel rows of comp
// (comp / sel null for window-only layers), sinks F32 [n_head]. out F32 [T][n_head][head_dim] (de-roped).
void attend(const Geom& g, const float* q, const uint16_t* cur, const int32_t* d_cur_pos0, const uint16_t* ring,
            const CompCache* comp, const Sel* sel, const float* sinks, const Rope& r, const int32_t* d_pos0, int n_rows,
            const Scratch& sc, float* out, cudaStream_t s);
// The unfused structure (raw scores, normalised softmax with the sink, split-K weighted sum of 128-key chunks).
void attend_unfused(const Geom& g, const float* q, const uint16_t* cur, const int32_t* d_cur_pos0, const uint16_t* ring,
                    const CompCache* comp, const Sel* sel, const float* sinks, const Rope& r, const int32_t* d_pos0,
                    int n_rows, const Scratch& sc, float* out, cudaStream_t s);

// Prefill of one layer (N rows at positions p0.., layer-major): after kv_append(write_ring = false) and compress on all
// N rows, the indexer / selection / attention run in sub-chunks of `sub` rows (scratch sized for sub rows) for the rows
// att_row0 .. N-1 only, then the ring is committed. att_row0 > 0 is the exact truncated decoder prefill: decoder layer
// l (20..39) needs its output only on the last 127 * (40 - l) + 1 rows and its input (kv) on 127 more (the caller
// passes those R_{l-1} rows as the N rows); the encoder layers and layer 20's compressor see every row. q, iq, w_raw,
// out, sel_full, cand_full are indexed by the N rows. pos_table: device iota (pos_table[i] = i) covering p0 + N. sel_full / cand_full hold all N rows
// (consumer layers read them). Every row equals the one-token path bit for bit, whatever sub.
void prefill_attend(const Geom& g, float* q, uint16_t* cur, uint16_t* ring, const CompCache* comp, float* iq_inout,
                    const float* w_raw, bool idx_src, bool pick_cand, bool use_cand, Cand* cand_full, const Sel* sel_full,
                    const float* sinks, const Rope& r, const int32_t* pos_table, int p0, int n_rows, int att_row0, int sub,
                    bool round_q_idx, const Scratch& sc, float* out, cudaStream_t s);

// KURHAH_DS_ATT_PROF=1 (measurement): prefill_attend's host ms of the indexer scores, the selection, the attention (cumulative)
extern double att_prof_ms[4];

// Test hook: the angle and magnitude scale the kernels use for (pos, iw) pairs: theta[i * (n_rot/2) + k], mscale same
// layout, for positions pos[i] (device array), iw = 2k. Lets a reference use the very float angles.
void rope_angles(const Rope& r, const int32_t* d_pos, int n_pos, int n_rot, float* theta, float* mscale, cudaStream_t s);

// y[t][o] = sum_i W[o][i] x[t][i] for a BF16 matrix (ggml ne0 = n_in contiguous per output row): the compressor
// (5120 -> 512), indexer q_b (1280 -> 4096) and indexer proj (5120 -> 32) projections. F32 accumulation, fixed order.
// n_in % 8 == 0; w and x 16-byte aligned.
void gemv_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_rows, cudaStream_t s);

}  // namespace kurhah::ds
