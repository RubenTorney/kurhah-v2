// DeepSeek-V4.1: multi-column Q6_K x q8_1 product (T = 1..8 columns in ONE launch, each weight block read once).
//
// Every column keeps EXACTLY the single-column (T = 1) reduction tree and rounding of ds_q6k_mmvq (ds_mmvq.h): same
// per-thread block split, same per-thread accumulation order, same shared-memory warp sum and xor butterfly. Only the
// weight loads (ql / qh / scales / d) are shared between the columns; each column has its own accumulator. The output is
// therefore bitwise equal to n_cols separate ds_q6k_mmvq(.., n_cols = 1) calls (window rule: a window row equals the
// one-token path), at about one pass over the weights instead of n_cols. Checked by kurhah-ds-multicol-check.
#pragma once
#include <cuda_runtime.h>

namespace kurhah::ds {

constexpr int kMcMaxCols = 8;

// Same contract as ds_q6k_mmvq (W Q6_K rows of n_in, q8 from ds_quantize_q8_1, y [n_cols][n_out]), n_cols in 1..8.
void ds_q6k_mmvq_mc(const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s);
// the prompt path: any n_cols, 16 per weight pass (bitwise ds_q6k_mmvq column by column)
void ds_q6k_mmvq_mc_wide(const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s);
// ds_quantize_q8_1 + ds_q6k_mmvq_mc
void ds_q6k_f32_mc(const void* W, const float* x, void* q8_scratch, float* y, int n_in, int n_out, int n_cols, cudaStream_t s);

}  // namespace kurhah::ds
