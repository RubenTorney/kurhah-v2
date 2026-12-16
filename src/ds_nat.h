// DeepSeek-V4.1 / Ornith: the dense projections that are not Q6_K (the shared expert's Q8_0 / Q5_K, an attention projection in Q5_K;
// Ornith's NextN block in Q4_K):
// q8_1 quantizer and matrix-vector products with the one-token arithmetic of llama.cpp's ggml-cuda MMVQ (Kurhah's own code,
// ds_nat.cu: transcription from ggml-cuda quantize.cu / vecdotq.cuh / mmvq.cu, MIT, Copyright (c) 2023-2026 The ggml authors).
// Layout: q8_1 blocks of 32 values {half2 ds (d, sum); int8 qs[32]}, columns contiguous. Several columns (2..8) are computed
// by the same per-row arithmetic: every column equals the single-column call on that column, bit for bit (the window decode
// keeps the one-token arithmetic, ds_mmvq.h).
//
// Also here: the token-embedding row lookup in Q5_K (ds_nat_embed_q5_k, the reference's dequantize_row_q5_K arithmetic, see
// ds_nat_q5k_value) for a new GGUF whose token_embd is Q5_K instead of Q8_0.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace kurhah::ds {

// bytes of n_cols columns of n_in values (n_in % 32 == 0) as q8_1
std::size_t ds_nat_q8_1_bytes(int n_in, int n_cols);
// x [n_cols][n_in] fp32 -> q8_1 (n_cols * n_in values as one vector: every 32-block stays inside one column). Any n_cols >= 1.
void ds_nat_quantize_q8_1(const float* x, void* q8, int n_in, int n_cols, cudaStream_t s);
// GGML types with a kernel here: 8 (Q8_0), 12 (Q4_K), 13 (Q5_K)
bool ds_nat_mmvq_supported(int ggml_type);
// every type ds_nat_mmvq / ds_nat_mmvq_wide / ds_nat_weight_bytes accept: the three above with ds_nat's own kernels, and every other
// type of the generic tier (gq_mmvq.h: Q4_0 Q4_1 Q5_0 Q5_1 Q2_K Q3_K Q6_K IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ2_S IQ4_XS IQ1_M
// MXFP4) through llama.cpp's MMVQ arithmetic. The fused paths (ds_nat_mmvq_multi's one launch, the window's fused call sites) stay
// on the three native types and fall back to separate calls for the others.
bool ds_nat_any_supported(int ggml_type);
// bytes of n_out rows of n_in values of the type
std::size_t ds_nat_weight_bytes(int ggml_type, int n_in, int n_out);
// y [n_cols][n_out] = W (rows of n_in, n_in % 32 == 0, % 256 == 0 for Q5_K and Q4_K) x q8 (from ds_nat_quantize_q8_1), 1 <= n_cols <= 8
void ds_nat_mmvq(int ggml_type, const void* weights, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s);
// The one-column decode forms (default): ds_nat_mmvq_multi fused into one launch, ds_nat_mmvq with a short K (n_in / 256 < 8)
// at 2 rows per block, ds_gemv_f32's unrolled one-column kernel, and the window's fused call sites (ds_window.cpp); or the
// earlier kernels and calls (KURHAH_DENSE_GEMV=old). Bit for bit the same results either way.
// set_mode: 0 old, 1 new, -1 back to the environment (benches, checks).
void ds_dense_gemv_set_mode(int mode);
bool ds_dense_gemv_new();
// 2..4 columns (a window of T = 2..4 rows) through the fused one-weight-read kernels (default; KURHAH_DENSE_MC=0: the
// earlier multi-column calls). The same bits either way.
bool ds_dense_mc_on(int n_cols);
// Several products of the same type and n_in in one launch (segment i: y_i [n_cols][n_out_i] = W_i x q8_i), bitwise the
// separate ds_nat_mmvq calls (which it makes instead when the fused kernel does not apply: n_cols > 1, the old kernels, or
// another type or width). At most 8 segments are fused.
struct DsNatSeg {
    const void* w;
    const void* q8;
    float* y;
    int n_out;
};
void ds_nat_mmvq_multi(int ggml_type, int n_in, const DsNatSeg* segs, int n_seg, int n_cols, cudaStream_t s);
// the prompt path: any n_cols, 32 per weight pass (bitwise ds_nat_mmvq column by column)
void ds_nat_mmvq_wide(int ggml_type, const void* weights, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s);

// One value of a Q5_K block (176 bytes: d, dmin as fp16, scales[12], qh[32], qs[128]; 256 values), i in [0, 256), with d and dmin
// already in fp32. The arithmetic of ggml's dequantize_row_q5_K: d1 * q - m1 with d1 = d * sc, m1 = dmin * m, no contraction
// (the device side uses __fmul_rn / __fsub_rn; the host side is compiled with -ffp-contract=off, see tools/ds_dense_types_cpu_check.cpp).
__host__ __device__ inline float ds_nat_q5k_value(const uint8_t* blk, float d, float dmin, int i) {
    const int j = i >> 6;                 // 64-value group 0..3
    const int l = i & 63;
    const int is = 2 * j + (l >= 32 ? 1 : 0);
    // get_scale_min_k4(is, scales)
    uint8_t sc, m;
    const uint8_t* q = blk + 4;           // scales[12]
    if (is < 4) {
        sc = q[is] & 63;
        m = q[is + 4] & 63;
    } else {
        sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4);
        m = (q[is + 4] >> 4) | ((q[is] >> 6) << 4);
    }
    const int lo = l & 31;
    const int nib = (l < 32) ? (blk[48 + 32 * j + lo] & 0xF) : (blk[48 + 32 * j + lo] >> 4);
    const int hi = (blk[16 + lo] >> (2 * j + (l < 32 ? 0 : 1))) & 1;   // qh bit u1 (l < 32) or u2 (l >= 32) of group j
    const int qv = nib + (hi ? 16 : 0);
#ifdef __CUDA_ARCH__
    return __fsub_rn(__fmul_rn(__fmul_rn(d, (float) sc), (float) qv), __fmul_rn(dmin, (float) m));
#else
    const float d1 = d * (float) sc;
    const float m1 = dmin * (float) m;
    return d1 * (float) qv - m1;
#endif
}

// One value of a Q4_K block (144 bytes: d, dmin as fp16, scales[12], qs[128]; 256 values): ggml's dequantize_row_q4_K, d1 * q - m1,
// no contraction (as ds_nat_q5k_value, without the high bit).
__host__ __device__ inline float ds_nat_q4k_value(const uint8_t* blk, float d, float dmin, int i) {
    const int j = i >> 6;
    const int l = i & 63;
    const int is = 2 * j + (l >= 32 ? 1 : 0);
    uint8_t sc, m;
    const uint8_t* q = blk + 4;
    if (is < 4) {
        sc = q[is] & 63;
        m = q[is + 4] & 63;
    } else {
        sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4);
        m = (q[is + 4] >> 4) | ((q[is] >> 6) << 4);
    }
    const int lo = l & 31;
    const int qv = (l < 32) ? (blk[16 + 32 * j + lo] & 0xF) : (blk[16 + 32 * j + lo] >> 4);
#ifdef __CUDA_ARCH__
    return __fsub_rn(__fmul_rn(__fmul_rn(d, (float) sc), (float) qv), __fmul_rn(dmin, (float) m));
#else
    const float d1 = d * (float) sc;
    const float m1 = dmin * (float) m;
    return d1 * (float) qv - m1;
#endif
}

// out[t][s][i] = dequantized token_embd row tokens[t] (Q5_K rows of n_embd values, n_embd % 256 == 0), copied to the 4 hyper-connection
// streams s (the same layout as ds_embed_q8_0). An out-of-range token gives zeros.
void ds_nat_embed_q5_k(const void* table, const int32_t* tokens, int n_tok, int n_embd, int n_vocab, float* R, cudaStream_t s);
// the same lookup on Q4_K rows (a GGUF whose token_embd is Q4_K: orcarouter's Mix-128G)
void ds_nat_embed_q4_k(const void* table, const int32_t* tokens, int n_tok, int n_embd, int n_vocab, float* R, cudaStream_t s);
// Q6_K (the UD-IQ1_S v3.1 file's token embedding): ggml's dequantize_row_q6_K arithmetic
void ds_nat_embed_q6_k(const void* table, const int32_t* tokens, int n_tok, int n_embd, int n_vocab, float* R, cudaStream_t s);

}  // namespace kurhah::ds
