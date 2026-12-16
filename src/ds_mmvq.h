// DeepSeek-V4.1: Q6_K x q8_1 matrix-vector product with the reference's arithmetic (engram_kv and the output head).
//
// The older ggml MMVQ (llama.cpp 3cf03257, VDR_Q6_K_Q8_1_MMVQ = 1) differs from
// the reference tree 1cbfdd014 (PR #30817 b72050d + unsloth#292), which uses VDR 2 and a different per-thread split, so its sums differ in rounding
// (tools/ds_ggml_oracle.cpp measured it). This unit transcribes, from that tree's ggml-cuda (MIT, Copyright (c) 2023-2026
// The ggml authors): quantize.cu quantize_q8_1 (+ quantize_row_q8_1_cuda's MATRIX_ROW_PADDING = 512 padded rows),
// vecdotq.cuh vec_dot_q6_K_q8_1 / vec_dot_q6_K_q8_1_impl_mmvq, mmvq.cu mul_mat_vec_q<Q6_K, ncols_dst = 1, no fusion,
// small_k> with the MMVQ_PARAMETERS_GENERIC table (sm_86): 4 warps, 1 row per block, or 4 rows per block when
// K / 256 < 8 (should_use_small_k). Compiled with -use_fast_math as the reference.
//
// Several columns: each column runs the single-column kernel (Kurhah's exact layout: every column equals the T = 1
// reference bit for bit). The reference's own multi-column kernels (ncols_dst 2..8: 2 rows per block, 4 or 2 warps) give
// other roundings; the window decode keeps the one-token arithmetic (DET contract), as for Qwen.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>

namespace kurhah::ds {

// q8_1 scratch bytes for n_cols columns of n_in values (rows padded to 512 as the reference).
std::size_t ds_q8_1_bytes(int n_in, int n_cols);
// x [n_cols][n_in] fp32 -> q8_1 rows of the padded length (zeros beyond n_in).
void ds_quantize_q8_1(const float* x, void* q8, int n_in, int n_cols, cudaStream_t s);
// y [n_cols][n_out] = W (Q6_K rows of n_in, n_in % 256 == 0) x q8 (from ds_quantize_q8_1)
void ds_q6k_mmvq(const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s);
// both
void ds_q6k_f32(const void* W, const float* x, void* q8_scratch, float* y, int n_in, int n_out, int n_cols, cudaStream_t s);

}  // namespace kurhah::ds
