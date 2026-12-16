// DeepSeek-V4.1-Flash (deepseek41): the generic fp32 primitives of the reference CUDA graph, transcribed so that Kurhah
// computes them with the reference's arithmetic bit for bit.
//
// Reference: llama.cpp PR ggml-org#30817 head b72050d03ae1 plus unsloth#292 (tree 1cbfdd014, the checkout in
// scratchpad/ds41-llamacpp/src; D-DS4), ggml-cuda built with -use_fast_math for sm_86. Each kernel below transcribes the
// per-thread order of operations and the reduction tree of one ggml-cuda kernel (file named at the kernel); ds_ops.cu
// is compiled with -use_fast_math like the reference, so `expf`, `x / y`, `sqrtf`, `rsqrtf` and the implicit FMA
// contraction produce the same instructions. Where the reference ran two ops as two kernels (two roundings), the
// transcription spells __fmul_rn / __fadd_rn so the compiler cannot contract them. MIT, Copyright (c) 2023-2026 The
// ggml authors (third_party/GGML-LICENSE); see third_party/README.md (Kurhah, DeepSeek V4.1 section).
//
// Shapes: rows are contiguous, row-major, fp32, device pointers aligned to 16 bytes. T (columns / tokens) <= 8 for the GEMV.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace kurhah::ds {

constexpr int kMaxCols = 8;   // MMVF_MAX_BATCH_SIZE: the reference's F32 x F32 GEMV at GGML_PREC_F32 up to 8 columns

// ggml_rms_norm (+ the fused GGML_OP_MUL of ggml_cuda_op_rms_norm_fused), norm.cu rms_norm_f32 / rms_norm_f32_dispatch:
// y[r][c] = rsqrtf(sum_sq / ncols + eps) * x[r][c]  (* mul[r * mul_row_stride + c] when mul != nullptr).
// mul_row_stride = 0 broadcasts one weight row (the attn_norm / ffn_norm / output_norm weights), = ncols multiplies by a
// tensor of the same shape (the RMS_NORM-as-B-operand fusion). The launch geometry (block size, float4 path, values per
// thread) follows rms_norm_f32_dispatch for contiguous 16-byte aligned rows, so the reduction tree is the reference's.
void ds_rms_norm(const float* x, float* y, int ncols, int nrows, float eps, const float* mul, int64_t mul_row_stride,
                 cudaStream_t s);

// ggml_mul_mat F32 x F32 at GGML_PREC_F32 for <= 8 columns (ggml-cuda.cu [TAG_GGML_PREC] -> mmvf.cu mul_mat_vec_f
// <float, float, ncols_dst = n_cols, block_size>): y[t][r] = sum_i W[r][i] x[t][i]. W row-major [n_out][n_in] (GGUF
// order), x [n_cols][n_in], y [n_cols][n_out]. n_in even. Block size: launch_mul_mat_vec_f_cuda's rule (fewest
// iterations, warp multiples up to 256). Per thread: one fp32 FMA chain over the float2 chunks tid, tid + block, ...;
// then the xor butterfly (16..1) per warp, the warp partials through shared memory, a second butterfly over 32 lanes.
// Column t of an n_cols call is computed exactly as the single-column call (independent accumulators).
void ds_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out, int n_cols, cudaStream_t s);

// ggml_sum_rows on a contiguous [nrows][ncols] (sumrows.cu sum_rows_f32_cuda -> reduce_rows.cuh reduce_row_f32): block of
// 512 threads when nrows / n_SM < 2, else 32 (ncols < 1024) or 128; 8 strided partial sums per thread, summed in order,
// then block_reduce. The SM count is the current device's (the reference reads the same property).
void ds_sum_rows(const float* x, float* y, int ncols, int nrows, cudaStream_t s);

// deterministic argmax of each row (greedy head): the largest value, the LOWEST index among exact ties; NaN never wins
// (a row of NaN returns index 0). out [nrows].
void ds_argmax(const float* x, int ncols, int nrows, int32_t* out, cudaStream_t s);

}  // namespace kurhah::ds
