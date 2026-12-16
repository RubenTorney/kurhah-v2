// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// DeepSeek-V4.1 Q6_K MMVQ (see ds_mmvq.h). Compiled with -use_fast_math as the reference ggml-cuda. Transcribed from
// llama.cpp tree 1cbfdd014 (PR #30817 b72050d + unsloth#292), MIT, Copyright (c) 2023-2026 The ggml authors:
// ggml-cuda/quantize.cu (quantize_q8_1), ggml-cuda/vecdotq.cuh (get_int_b2, get_int_b4, vec_dot_q6_K_q8_1,
// vec_dot_q6_K_q8_1_impl_mmvq), ggml-cuda/mmvq.cu (mul_mat_vec_q, calc_nwarps / calc_rows_per_block for
// MMVQ_PARAMETERS_GENERIC, should_use_small_k), ggml-cuda/common.cuh (warp_reduce_sum / warp_reduce_max).
#include "ds_mmvq.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace kurhah::ds {

namespace {

constexpr int QK8_1 = 32, QK_K = 256, QR6_K = 2, QI6_K = QK_K / (4 * QR6_K), QI8_1 = QK8_1 / (4 * 1);
constexpr int VDR_Q6_K_Q8_1_MMVQ = 2;
constexpr int kRowPad = 512;   // MATRIX_ROW_PADDING
constexpr int kQuantBlock = 256;   // CUDA_QUANTIZE_BLOCK_SIZE
constexpr int kWarp = 32;

struct block_q8_1 {
    half2 ds;
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1");
struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    half d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K");

template <int width = kWarp>
__device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, width);
    return x;
}
template <int width = kWarp>
__device__ __forceinline__ float warp_reduce_max(float x) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, width));
    return x;
}

// quantize.cu quantize_q8_1 (one column per blockIdx.y, contiguous rows of ne00 values padded to ne0)
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, void* __restrict__ vy, const int64_t ne00, const int64_t s01,
                                     const int64_t ne0) {
    const int64_t i0 = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= ne0) return;
    const int64_t i1 = blockIdx.y;
    const int64_t i_cont = i1 * ne0 + i0;
    block_q8_1* y = (block_q8_1*)vy;
    const int64_t ib = i_cont / QK8_1;
    const int64_t iqs = i_cont % QK8_1;
    const float xi = i0 < ne00 ? x[i1 * s01 + i0] : 0.0f;
    float amax = fabsf(xi);
    float sum = xi;
    amax = warp_reduce_max<QK8_1>(amax);
    sum = warp_reduce_sum<QK8_1>(sum);
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    y[ib].qs[iqs] = q;
    if (iqs > 0) return;
    y[ib].ds = make_half2(d, sum);
}

// common.cuh ggml_cuda_dp4a (CUDA, sm_61+): __dp4a on signed ints
__device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) { return __dp4a(a, b, c); }

__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*)x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*)x)[i32]; }

__device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmvq(const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
                                                             const int8_t* __restrict__ scales, const float& d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4 * i];
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            const int vil = (vl[j] >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
            sumi = ggml_cuda_dp4a(vil | vih, u[VDR_Q6_K_Q8_1_MMVQ * i + j], sumi);
            sumi = ggml_cuda_dp4a(0xE0E0E0E0, u[VDR_Q6_K_Q8_1_MMVQ * i + j], sumi);
        }
        sumf += d8[i] * (sumi * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ float vec_dot_q6_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx,
                                                   const int& iqs) {
    const block_q6_K* bq6_K = (const block_q6_K*)vbq + kbx;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    int vl[VDR_Q6_K_Q8_1_MMVQ];
    int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        vl[j] = get_int_b2(bq6_K->ql, iqs + j);
        vh[j] = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4) + j) >> vh_shift;
    }
    const int8_t* scales = bq6_K->scales + scale_offset;
    int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) u[VDR_Q6_K_Q8_1_MMVQ * i + j] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1 + j);
        d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, bq6_K->d, d8);
}

// mmvq.cu mul_mat_vec_q<GGML_TYPE_Q6_K, ncols_dst = 1, has_fusion = false, small_k>, MMVQ_PARAMETERS_GENERIC: nwarps 4,
// rows_per_cuda_block = small_k ? nwarps : 1. One channel, one sample.
template <bool small_k>
__launch_bounds__(4 * kWarp, 1) __global__ void mmvq_q6k_kernel(const void* __restrict__ vx, const void* __restrict__ vy, float* __restrict__ dst,
                                                                 const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t stride_col_dst) {
    constexpr int qk = QK_K;
    constexpr int qi = QI6_K;
    constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
    constexpr int nwarps = 4;
    constexpr int rows_per_cuda_block = small_k ? nwarps : 1;
    constexpr int warp_size = kWarp;
    constexpr int ncols_dst = 1;

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = rows_per_cuda_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    const block_q8_1* y = (const block_q8_1*)vy;
    const int kbx_offset = row0 * stride_row_x;
    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q6_K_q8_1(vx, &y[j * 0 + kby], kbx_offset + i * stride_row_x + kbx, kqs);
            }
        }
    }

    __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j)
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    dst += row0;
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps - 1; ++l) tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) dst[j * stride_col_dst + i] = tmp[j][i];
        }
    }
}

inline int padded(int n_in) { return (n_in + kRowPad - 1) / kRowPad * kRowPad; }

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

std::size_t ds_q8_1_bytes(int n_in, int n_cols) { return (std::size_t)padded(n_in) / QK8_1 * sizeof(block_q8_1) * (std::size_t)n_cols; }

void ds_quantize_q8_1(const float* x, void* q8, int n_in, int n_cols, cudaStream_t s) {
    if (n_in <= 0 || n_cols <= 0) return;
    const int ne0 = padded(n_in);
    // gridDim.y is limited to 65535: the prompt path quantizes G * rows columns (8 * 8192 = 65536 at its fast chunk of 8192 rows, the
    // 64k prompt of a Q6_K out_a model failed with "invalid argument"): slices of at most 65535 columns, the same bytes
    const size_t col_bytes = (size_t)ne0 / QK8_1 * sizeof(block_q8_1);
    for (int c0 = 0; c0 < n_cols; c0 += 65535) {
        const int nc = n_cols - c0 < 65535 ? n_cols - c0 : 65535;
        const dim3 grid((unsigned)((ne0 + kQuantBlock - 1) / kQuantBlock), (unsigned)nc, 1);
        quantize_q8_1_kernel<<<grid, kQuantBlock, 0, s>>>(x + (size_t)c0 * n_in, static_cast<char*>(q8) + (size_t)c0 * col_bytes, n_in, n_in, ne0);
        check("ds_quantize_q8_1");
    }
}

void ds_q6k_mmvq(const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s) {
    if (n_in % QK_K != 0 || n_out <= 0 || n_cols <= 0) throw std::runtime_error("ds_q6k_mmvq: bad shape");
    const int blocks_per_row_x = n_in / QK_K;
    const int blocks_per_iter_1warp = VDR_Q6_K_Q8_1_MMVQ * kWarp / QI6_K;
    const bool small_k = blocks_per_row_x < 4 * blocks_per_iter_1warp;   // should_use_small_k (NVIDIA, nwarps 4 > 1)
    if (small_k && n_out % 4 != 0) throw std::runtime_error("ds_q6k_mmvq: small K needs n_out % 4 == 0 (4 rows per block)");
    const size_t col_q8 = (size_t)padded(n_in) / QK8_1;
    for (int j = 0; j < n_cols; ++j) {
        const block_q8_1* yq = static_cast<const block_q8_1*>(q8) + j * col_q8;
        float* out = y + (size_t)j * n_out;
        if (small_k)
            mmvq_q6k_kernel<true><<<(unsigned)((n_out + 3) / 4), dim3(kWarp, 4, 1), 0, s>>>(W, yq, out, (uint32_t)n_in, (uint32_t)blocks_per_row_x, (uint32_t)n_out);
        else
            mmvq_q6k_kernel<false><<<(unsigned)n_out, dim3(kWarp, 4, 1), 0, s>>>(W, yq, out, (uint32_t)n_in, (uint32_t)blocks_per_row_x, (uint32_t)n_out);
    }
    check("ds_q6k_mmvq");
}

void ds_q6k_f32(const void* W, const float* x, void* q8_scratch, float* y, int n_in, int n_out, int n_cols, cudaStream_t s) {
    ds_quantize_q8_1(x, q8_scratch, n_in, n_cols, s);
    ds_q6k_mmvq(W, q8_scratch, y, n_in, n_out, n_cols, s);
}

}  // namespace kurhah::ds
