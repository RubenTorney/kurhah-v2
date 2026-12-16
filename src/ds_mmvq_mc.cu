// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// DeepSeek-V4.1 multi-column Q6_K MMVQ (see ds_mmvq_mc.h). Compiled with -use_fast_math as ds_mmvq.cu; the arithmetic
// helpers are the same transcription (llama.cpp tree 1cbfdd014, MIT, Copyright (c) 2023-2026 The ggml authors:
// vecdotq.cuh, mmvq.cu, common.cuh), duplicated so ds_mmvq.cu stays untouched. The kernel is mmvq_q6k_kernel of ds_mmvq.cu
// with the weight loads hoisted out of a loop over NC columns: per column the operations are the ones of ncols_dst = 1.
#include "ds_mmvq_mc.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "ds_mmvq.h"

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


// weights of one (row, kbx, iqs) read once
struct Q6W {
    int vl[VDR_Q6_K_Q8_1_MMVQ];
    int vh[VDR_Q6_K_Q8_1_MMVQ];
    const int8_t* scales;
    float d;
};

__device__ __forceinline__ void load_q6w(Q6W& w, const void* __restrict__ vbq, const int& kbx, const int& iqs) {
    const block_q6_K* bq6_K = (const block_q6_K*)vbq + kbx;
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        w.vl[j] = get_int_b2(bq6_K->ql, iqs + j);
        w.vh[j] = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4) + j) >> vh_shift;
    }
    w.scales = bq6_K->scales + scale_offset;
    w.d = __half2float(bq6_K->d);
}

// vec_dot_q6_K_q8_1 for one column with already loaded weights (same expression order as the single-column kernel)
__device__ __forceinline__ float dot_col(const Q6W& w, const block_q8_1* __restrict__ bq8_1, const int& iqs) {
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) u[VDR_Q6_K_Q8_1_MMVQ * i + j] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1 + j);
        d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(w.vl, w.vh, u, w.scales, w.d, d8);
}

template <bool small_k, int NC>
__launch_bounds__(4 * kWarp, 1) __global__ void mmvq_q6k_mc_kernel(const void* __restrict__ vx, const void* __restrict__ vy, float* __restrict__ dst,
                                                                    const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t stride_col_dst,
                                                                    const uint32_t y_col_blocks) {
    constexpr int qk = QK_K;
    constexpr int qi = QI6_K;
    constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
    constexpr int nwarps = 4;
    constexpr int rows_per_cuda_block = small_k ? nwarps : 1;
    constexpr int warp_size = kWarp;

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = rows_per_cuda_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

    float tmp[NC][rows_per_cuda_block] = {{0.0f}};
    const block_q8_1* y = (const block_q8_1*)vy;
    const int kbx_offset = row0 * stride_row_x;
    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            Q6W w;
            load_q6w(w, vx, kbx_offset + i * stride_row_x + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NC; ++j) tmp[j][i] += dot_col(w, &y[(size_t)j * y_col_blocks + kby], kqs);
        }
    }

    __shared__ float tmp_shared[nwarps - 1][NC][rows_per_cuda_block][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    dst += row0;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps - 1; ++l) tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) dst[(size_t)j * stride_col_dst + i] = tmp[j][i];
        }
    }
}

template <bool small_k, int NC>
void launch(const void* W, const void* q8, float* y, int n_in, int n_out, unsigned y_col_blocks, cudaStream_t s) {
    const unsigned grid = small_k ? (unsigned)((n_out + 3) / 4) : (unsigned)n_out;
    mmvq_q6k_mc_kernel<small_k, NC><<<grid, dim3(kWarp, 4, 1), 0, s>>>(W, q8, y, (uint32_t)n_in, (uint32_t)(n_in / QK_K), (uint32_t)n_out, y_col_blocks);
}

template <bool small_k>
void launch_nc(int nc, const void* W, const void* q8, float* y, int n_in, int n_out, unsigned ycb, cudaStream_t s) {
    switch (nc) {
        case 1: launch<small_k, 1>(W, q8, y, n_in, n_out, ycb, s); break;
        case 2: launch<small_k, 2>(W, q8, y, n_in, n_out, ycb, s); break;
        case 3: launch<small_k, 3>(W, q8, y, n_in, n_out, ycb, s); break;
        case 4: launch<small_k, 4>(W, q8, y, n_in, n_out, ycb, s); break;
        case 5: launch<small_k, 5>(W, q8, y, n_in, n_out, ycb, s); break;
        case 6: launch<small_k, 6>(W, q8, y, n_in, n_out, ycb, s); break;
        case 7: launch<small_k, 7>(W, q8, y, n_in, n_out, ycb, s); break;
        default: launch<small_k, 8>(W, q8, y, n_in, n_out, ycb, s); break;
    }
}

}  // namespace

void ds_q6k_mmvq_mc(const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s) {
    if (n_in % QK_K != 0 || n_out <= 0 || n_cols < 1 || n_cols > kMcMaxCols) throw std::runtime_error("ds_q6k_mmvq_mc: bad shape");
    const int blocks_per_row_x = n_in / QK_K;
    const int blocks_per_iter_1warp = VDR_Q6_K_Q8_1_MMVQ * kWarp / QI6_K;
    const bool small_k = blocks_per_row_x < 4 * blocks_per_iter_1warp;   // should_use_small_k, as ds_q6k_mmvq
    if (small_k && n_out % 4 != 0) throw std::runtime_error("ds_q6k_mmvq_mc: small K needs n_out % 4 == 0 (4 rows per block)");
    const unsigned ycb = (unsigned)((n_in + kRowPad - 1) / kRowPad * kRowPad / QK8_1);
    if (small_k) launch_nc<true>(n_cols, W, q8, y, n_in, n_out, ycb, s);
    else launch_nc<false>(n_cols, W, q8, y, n_in, n_out, ycb, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds_q6k_mmvq_mc: ") + cudaGetErrorString(e));
}

// The prompt path's wide form: 16 columns per weight pass (each column's operations unchanged), the remainder in 1..8. Any n_cols;
// q8 columns at the padded stride of ds_quantize_q8_1.
void ds_q6k_mmvq_mc_wide(const void* W, const void* q8, float* y, int n_in, int n_out, int n_cols, cudaStream_t s) {
    if (n_in % QK_K != 0 || n_out <= 0 || n_cols < 1) throw std::runtime_error("ds_q6k_mmvq_mc_wide: bad shape");
    const int blocks_per_row_x = n_in / QK_K;
    const int blocks_per_iter_1warp = VDR_Q6_K_Q8_1_MMVQ * kWarp / QI6_K;
    const bool small_k = blocks_per_row_x < 4 * blocks_per_iter_1warp;
    if (small_k && n_out % 4 != 0) throw std::runtime_error("ds_q6k_mmvq_mc_wide: small K needs n_out % 4 == 0");
    const unsigned ycb = (unsigned)((n_in + kRowPad - 1) / kRowPad * kRowPad / QK8_1);
    const block_q8_1* x = (const block_q8_1*)q8;
    int c = 0;
    for (; c + 16 <= n_cols; c += 16) {
        if (small_k) launch<true, 16>(W, x + (size_t)c * ycb, y + (size_t)c * n_out, n_in, n_out, ycb, s);
        else launch<false, 16>(W, x + (size_t)c * ycb, y + (size_t)c * n_out, n_in, n_out, ycb, s);
    }
    for (; c < n_cols; c += kMcMaxCols) {
        const int n = std::min(kMcMaxCols, n_cols - c);
        if (small_k) launch_nc<true>(n, W, x + (size_t)c * ycb, y + (size_t)c * n_out, n_in, n_out, ycb, s);
        else launch_nc<false>(n, W, x + (size_t)c * ycb, y + (size_t)c * n_out, n_in, n_out, ycb, s);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds_q6k_mmvq_mc_wide: ") + cudaGetErrorString(e));
}

void ds_q6k_f32_mc(const void* W, const float* x, void* q8_scratch, float* y, int n_in, int n_out, int n_cols, cudaStream_t s) {
    ds_quantize_q8_1(x, q8_scratch, n_in, n_cols, s);
    ds_q6k_mmvq_mc(W, q8_scratch, y, n_in, n_out, n_cols, s);
}

}  // namespace kurhah::ds
