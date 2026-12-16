// DeepSeek V4.1 Flash FAST prompt path (opt-in, NOT exact: DsPrefillOptions::fast): the routed experts that carry many rows of a
// chunk ("busy" experts, 64 rows or more by default) as FP16 tensor-core GEMMs. Idea from Project Maya's maya-ds4 engine (MIT,
// "busy experts as FP16 GEMMs"; reimplemented here, no code copied): an expert's IQ weights are decoded ONCE per chunk to FP16
// (instead of once per 8 rows by the decode kernels), its rows' activations are gathered in FP16, and cuBLAS runs
//   gu[n][2 n_ff] = x16 . [W_gate | W_up]^T,   h16 = swiglu_clamp(gate, up, L),   y[n][n_embd] = h16 . W_down^T   (FP32 sums)
// The arithmetic is not the window's (q8_1 activations, integer dots): FP16 activations, FP32 accumulation in cuBLAS's order.
// The prompt's rows are therefore not bitwise the one-token path; the qualification is the KL of the first generated tokens.
//
// Decoders: IQ1_S (19), IQ1_M (29), IQ2_XXS (16) -> FP16 (the Orca / UD expert types), the dequantization formulas of
// ggml (ggml-quants.c dequantize_row_*, the GPU grid tables of ggml-common.h, MIT, vendored); one thread per 32 values.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace kurhah::ds {

bool pf16_type_ok(int type) noexcept;    // routed-expert types with a decoder (IQ1_S, IQ1_M, IQ2_XXS)
bool pf16_dense_ok(int type) noexcept;   // dense types with a decoder (Q4_K 12, Q5_K 13)
// every type pf16_dequant decodes: the above plus the qwen35moe (Ornith) ones, IQ4_XS 23, IQ3_XXS 18, IQ3_S 21, Q8_0 8
bool pf16_decoder_ok(int type) noexcept;
// out[r][c] (row-major, cols values per row) = the dequantized weights of `rows` GGUF rows of `cols` values (cols % 256 == 0)
void pf16_dequant(int type, const void* w, int64_t rows, int64_t cols, __half* out, cudaStream_t s);
// out[i][:] = half(x[src[i]][:]), i < n, rows of N floats
void pf16_gather(const float* x, const int32_t* src, int n, int N, __half* out, cudaStream_t s);
// h[i][j] = half(silu(min(g, L)) * clamp(u, -L, L)), g = gu[i][j], u = gu[i][FF + j]
void pf16_swiglu(const float* gu, int n, int FF, float clamp, __half* h, cudaStream_t s);
// parts[dst[i]][:] = y[i][:], i < n, rows of N floats
void pf16_scatter(const float* y, const int32_t* dst, int n, int N, float* parts, cudaStream_t s);
// mHC mixes of the fast path: mixes[t][j] = raw[t][j] / sqrt(mean(R[t][:]^2) + eps), raw = hc_fn . R[t] (an SGEMM), n_mix <= 32
void pf_hc_rowscale(const float* R, int n_tot, int n_rows, float eps, const float* raw, int n_mix, float* mixes, cudaStream_t s);
// x16[i][:] = half(x[i][:]) for n rows of N floats (contiguous)
void pf16_convert(const float* x, int64_t n_values, __half* out, cudaStream_t s);

}  // namespace kurhah::ds
