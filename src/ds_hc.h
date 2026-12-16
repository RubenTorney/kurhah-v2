// DeepSeek-V4.1-Flash mHC ("single-pass" hyper-connections): 4 residual streams, Sinkhorn 20 iterations, F32 mixing
// matrices hc_{attn,ffn}_fn [24][4 n_embd], and the embedding broadcast. Reference: deepseek41.cpp graph (PR #30817
// b72050d) over deepseek4.cpp build_hc_mixes / build_hc_pre / build_hc_post, with the FUSED dsv4_hc_* CUDA ops that
// llama.cpp enables by default (llama-context.cpp fused_dsv4_hc_{pre,comb,post} = true; D-DS4).
//
// The single-pass schedule (deepseek41.cpp graph(), per layer l, R = the 4 streams entering the sublayer):
//   attn_mix = mixes(R, hc_attn_*)                 -> (pre_a, post_a, comb_a)
//   x_attn   = l == 0 ? R[stream 0] : hc_pre(R, pre_ffn of layer l - 1)   <- the PREVIOUS sublayer's pre-mix
//   R        = hc_post(attention(rms_norm(x_attn) * attn_norm), R, post_a, comb_a)
//   ffn_mix  = mixes(R, hc_ffn_*)                  -> (pre_f, post_f, comb_f)
//   x_ffn    = hc_pre(R, pre_a)                    <- this layer's ATTENTION pre-mix, applied to the post-attention R
//   R        = hc_post(ffn(rms_norm(x_ffn) * ffn_norm), R, post_f, comb_f)
//   (layers 1 and 14: R = engram(R) before attn_mix; ds_engram.h)
// Head (no hc_head): x = hc_pre_unfused(R, pre_f of the last layer) (il = -1: the graph's non-fused mul / add chain).
// DsHcLag keeps the lagged pre-mix between sublayers.
//
// Arithmetic (ds_hc.cu, -use_fast_math as the reference ggml-cuda; transcriptions marked there):
//   mixes = mul_mat(hc_fn F32, rms_norm(flat R over 4 n_embd)) at GGML_PREC_F32 -> ds_rms_norm + ds_gemv_f32 (ds_ops.h);
//   pre   = sigmoid(mixes[0..3] * scale[0] + base[0..3]) + eps    (mul, add, sigmoid, scale_bias: four kernels)
//   post  = 2 * sigmoid(mixes[4..7] * scale[1] + base[4..7])      (mul, add, sigmoid, scale)
//   comb  = dsv4_hc_comb_f32 (dsv4-hc.cu), one thread per token;
//   hc_pre fused  = dsv4_hc_pre_f32<false>: sum = 0; sum += R[h] * pre[h] (h = 0..3); x = 1.0f * sum;
//   hc_post fused = dsv4_hc_post_f32<true>: sum = y * post[dst]; sum += R[src] * comb[dst + 4 src] (src = 0..3);
//   head hc_pre   = (((R0 * w0) + (R1 * w1)) + (R2 * w2)) + (R3 * w3), every product and sum rounded (separate kernels).
// Layouts (fp32): R [T][4][n_embd]; pre / post [T][4]; comb [T][16] = ggml memory order comb[t][src * 4 + dst];
// mixes [T][24]. Rows are independent: row t of a T-row call equals the single-row call bit for bit.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace kurhah::ds {

constexpr int kHc = 4;
constexpr int kHcMix = 24;   // (2 + hc) * hc
constexpr int kHcMaxRows = 8;

struct DsHcParams {
    float eps_rms = 1e-20f;   // deepseek41.attention.layer_norm_rms_epsilon (9.99999968e-21 as stored)
    float eps_hc = 1e-6f;     // hyper_connection.epsilon
    int iters = 20;           // hyper_connection.sinkhorn_iterations
    bool di = false;          // DeepInfer mode (ds_di.h): TF32 split-K prenorm GEMM for the mixes (ds_di_hc.cu)
};

struct DsHcWeights {        // device pointers of one sublayer's mixing (blk.N.hc_{attn,ffn}_{fn,scale,base})
    const float* fn = nullptr;      // [24][4 n_embd]
    const float* scale = nullptr;   // [3]
    const float* base = nullptr;    // [24]
};

// DeepInfer mode prenorm partials (ds_di_hc.cu), and the mixes of the flat residual (TF32, split-K 16, ds_di_hc.cu)
std::size_t ds_di_hc_partial_bytes(int n_rows);
void ds_di_hc_mixes(const float* R, const float* fn, int n_embd, int n_rows, float eps, float* mixes, float* partial,
                    cudaStream_t s);
// scratch bytes of ds_hc_mixes for n_rows rows
std::size_t ds_hc_scratch_bytes(int n_embd, int n_rows);

// R [T][4][n_embd] -> pre / post [T][4], comb [T][16]; mixes_out (optional) [T][24]. Any output pointer may be null.
void ds_hc_mixes(const float* R, const DsHcWeights& w, const DsHcParams& p, int n_embd, int n_rows, float* pre, float* post,
                 float* comb, void* scratch, cudaStream_t s, float* mixes_out = nullptr);

// The coefficient half from given mixes [T][24] (tests; callers that computed the mixes elsewhere).
void ds_hc_coefs(const float* mixes, const DsHcWeights& w, const DsHcParams& p, int n_rows, float* pre, float* post,
                 float* comb, cudaStream_t s);

// fused hc_pre: x [T][n_embd] = sum_h R[t][h] * pre[t][h] (dsv4_hc_pre_f32 order).
void ds_hc_pre(const float* R, const float* pre, float* x, int n_embd, int n_rows, cudaStream_t s);
// the head's non-fused hc_pre (il = -1): separate mul and add roundings.
void ds_hc_pre_head(const float* R, const float* pre, float* x, int n_embd, int n_rows, cudaStream_t s);
// layer 0's attention input: stream 0 of R (the identity pre-mix of the graph: a contiguous copy).
void ds_hc_stream0(const float* R, float* x, int n_embd, int n_rows, cudaStream_t s);
// fused hc_post: R_out[t][dst] = y[t] * post[t][dst] + sum_src R_in[t][src] * comb[t][src * 4 + dst]. R_out may equal R_in.
void ds_hc_post(const float* y, const float* R_in, float* R_out, const float* post, const float* comb, int n_embd, int n_rows,
                cudaStream_t s);
// build_hc_mean (DSpark target features): ((((R0 + R1) + R2) + R3) * 0.25f
void ds_hc_mean(const float* R, float* out, int n_embd, int n_rows, cudaStream_t s);

// R[t][h] = dequantized token_embd row tokens[t] (Q8_0: d * q, exact in fp32, as the reference's host gather) for the 4
// streams (the graph's hc_init repeat). Out-of-range token ids write zeros.
void ds_embed_q8_0(const void* table, const int32_t* tokens, int n_tok, int n_embd, int n_vocab, float* R, cudaStream_t s);

// Lagged pre-mix of the single-pass schedule, device buffer [T][4] owned by the caller. valid == false before layer 0.
struct DsHcLag {
    float* pre = nullptr;
    bool valid = false;
};

}  // namespace kurhah::ds
