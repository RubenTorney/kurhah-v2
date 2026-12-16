// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// DeepSeek-V4.1 generic primitives: transcriptions of ggml-cuda kernels (see ds_ops.h). Compiled with -use_fast_math
// (CMakeLists.txt, kurhah_ds) as the reference's ggml-cuda; source expressions are kept in the reference's form where
// the compiler's contraction must match, explicit intrinsics where the reference had separate kernels.
// Transcribed from llama.cpp tree 1cbfdd014 (PR #30817 b72050d + unsloth#292), MIT, Copyright (c) 2023-2026 The ggml
// authors: norm.cu (rms_norm_f32, rms_norm_f32_dispatch), mmvf.cu (mul_mat_vec_f, launch_mul_mat_vec_f_cuda),
// reduce_rows.cuh (reduce_row_f32), sumrows.cu (sum_rows_f32_cuda), common.cuh (warp_reduce_sum, block_reduce).
#include "ds_ops.h"
#include "ds_nat.h"   // ds_dense_gemv_new

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace kurhah::ds {

namespace {

constexpr int kWarp = 32;

// common.cuh warp_reduce_sum<32>(float)
__device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, kWarp);
    return x;
}

// common.cuh block_reduce<SUM, block_size>(float, shared): warp tree, warp partials in shared, second warp tree
template <int block_size>
__device__ __forceinline__ float block_reduce_sum(float val, float* shared_vals) {
    val = warp_reduce_sum(val);
    if (block_size > kWarp) {
        const int warp_id = threadIdx.x / kWarp;
        const int lane_id = threadIdx.x % kWarp;
        if (lane_id == 0) shared_vals[warp_id] = val;
        __syncthreads();
        val = 0.0f;
        if (lane_id < (block_size / kWarp)) val = shared_vals[lane_id];
        return warp_reduce_sum(val);
    }
    return val;
}

// norm.cu rms_norm_f32<block_size, vpt, do_vec, do_multiply, do_add = false, do_scale = false>, one row per block, contiguous
// rows (stride_row = ncols, one channel, one sample). mul row = mul + row * mul_stride_row.
template <int block_size, int vpt, bool do_vec, bool do_multiply>
__global__ void __launch_bounds__(block_size) rms_norm_kernel(const float* x, float* dst, const int ncols, const float eps,
                                                              const float* mul, const int64_t mul_stride_row) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];
    const float* xc = x + (int64_t)row * ncols;
    float* dstc = dst + (int64_t)row * ncols;
    [[maybe_unused]] const float* mulc = nullptr;
    if constexpr (do_multiply) mulc = mul + (int64_t)row * mul_stride_row;

    if constexpr (do_vec) {
        const int ncols4 = ncols / 4;
        const float4* x4 = (const float4*)xc;
        const float4* mul4 = (const float4*)mulc;
        float4* dst4 = (float4*)dstc;
        float4 xs[vpt];
        float tmp = 0.0f;
#pragma unroll
        for (int k = 0; k < vpt; k++) {
            const int i = tid + k * block_size;
            if (i < ncols4) {
                xs[k] = x4[i];
                tmp += xs[k].x * xs[k].x + xs[k].y * xs[k].y + xs[k].z * xs[k].z + xs[k].w * xs[k].w;   // verbatim (contraction)
            }
        }
        tmp = block_reduce_sum<block_size>(tmp, s_sum);
        const float scale = rsqrtf(tmp / ncols + eps);
#pragma unroll
        for (int k = 0; k < vpt; k++) {
            const int i = tid + k * block_size;
            if (i < ncols4) {
                float4 r = make_float4(scale * xs[k].x, scale * xs[k].y, scale * xs[k].z, scale * xs[k].w);
                if constexpr (do_multiply) {
                    const float4 m = mul4[i];
                    r.x *= m.x;
                    r.y *= m.y;
                    r.z *= m.z;
                    r.w *= m.w;
                }
                dst4[i] = r;
            }
        }
    } else {
        float tmp = 0.0f;
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = xc[col];
            tmp += xi * xi;
        }
        tmp = block_reduce_sum<block_size>(tmp, s_sum);
        const float mean = tmp / ncols;
        const float scale = rsqrtf(mean + eps);
        for (int col = tid; col < ncols; col += block_size) {
            if constexpr (do_multiply) {
                dstc[col] = scale * xc[col] * mulc[col];
            } else {
                dstc[col] = scale * xc[col];
            }
        }
    }
}

template <bool do_multiply>
void rms_norm_dispatch(const float* x, float* y, int ncols, int nrows, float eps, const float* mul, int64_t mrs, cudaStream_t s) {
#define DS_RMS_LAUNCH(BS, VPT, VEC) \
    rms_norm_kernel<BS, VPT, VEC, do_multiply><<<nrows, BS, (BS) > kWarp ? 32 * sizeof(float) : 0, s>>>(x, y, ncols, eps, mul, mrs)
    const bool aligned = ((uintptr_t)x & 15) == 0 && ((uintptr_t)y & 15) == 0 && (!do_multiply || ((uintptr_t)mul & 15) == 0);
    // rows of a contiguous tensor: the row strides (ncols * 4 bytes) are 16-byte multiples when ncols % 4 == 0 (ggml_cuda_is_aligned)
    const bool vec = ncols % 4 == 0 && ncols > 0 && aligned && (!do_multiply || mrs % 4 == 0);
    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32) DS_RMS_LAUNCH(32, 1, true);
        else if (n4 <= 128) DS_RMS_LAUNCH(128, 1, true);
        else if (n4 <= 256) DS_RMS_LAUNCH(256, 1, true);
        else if (n4 <= 512) DS_RMS_LAUNCH(512, 1, true);
        else if (n4 <= 1024) DS_RMS_LAUNCH(1024, 1, true);
        else if (n4 <= 4096) DS_RMS_LAUNCH(1024, 4, true);
        else DS_RMS_LAUNCH(1024, 1, false);
    } else if (ncols < 1024) {
        DS_RMS_LAUNCH(256, 1, false);
    } else {
        DS_RMS_LAUNCH(1024, 1, false);
    }
#undef DS_RMS_LAUNCH
}

// mmvf.cu mul_mat_vec_f<float, float, ncols_dst, block_size, has_fusion = false> for one channel / sample, no ids.
template <int ncols_dst, int block_size>
__global__ void __launch_bounds__(block_size) mmvf_kernel(const float* __restrict__ x, const float* __restrict__ y,
                                                          float* __restrict__ dst, const int ncols2, const int stride_row,
                                                          const int stride_col_y2, const int stride_col_dst) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    x += (int64_t)row * stride_row;
    const float2* y2 = (const float2*)y;
    __shared__ float buf_iw[kWarp];
    if (block_size > kWarp) {
        if (tid < kWarp) buf_iw[tid] = 0.0f;
        __syncthreads();
    }
    float sumf[ncols_dst] = {0.0f};
    const float2* x2 = (const float2*)x;
    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        const float2 tmpx = x2[col2];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float2 tmpy = y2[j * stride_col_y2 + col2];
            sumf[j] = __fmaf_rn(tmpx.x, tmpy.x, sumf[j]);   // ggml_cuda_mad: acc += v * u (contracted)
            sumf[j] = __fmaf_rn(tmpx.y, tmpy.y, sumf[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum(sumf[j]);
        if (block_size > kWarp) {
            buf_iw[tid / kWarp] = sumf[j];
            __syncthreads();
            if (tid < kWarp) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum(sumf[j]);
            }
            if (j < ncols_dst) __syncthreads();
        }
    }
    if (tid >= ncols_dst) return;
    dst[tid * stride_col_dst + row] = sumf[tid];
}

// The decode form of mmvf_kernel<1, BS> (one column) for rows of exactly NIT x BS float2 chunks: the same per-thread FMA
// chain over the chunks tid, tid + BS, ... (the loop fully unrolled: the compiler issues the chunk loads well ahead of
// the FMAs; the old loop, not unrolled, waited about one DRAM latency per chunk), the same butterfly, the same shared-memory
// pass over the 32 warp slots (zeros beyond the block's warps). Bitwise mmvf_kernel<1, BS>.
template <int BS, int NIT>
__global__ void __launch_bounds__(BS) mmvf1_kernel(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ dst) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float2* x2 = (const float2*)(x + (int64_t)row * (2 * NIT * BS));
    const float2* y2 = (const float2*)y;
    __shared__ float buf_iw[kWarp];
    if (tid < kWarp) buf_iw[tid] = 0.0f;
    float2 wx[NIT], wy[NIT];
#pragma unroll
    for (int k = 0; k < NIT; ++k) {
        wx[k] = __ldg(x2 + tid + k * BS);
        wy[k] = __ldg(y2 + tid + k * BS);
    }
    float sumf = 0.0f;
#pragma unroll
    for (int k = 0; k < NIT; ++k) {
        sumf = __fmaf_rn(wx[k].x, wy[k].x, sumf);
        sumf = __fmaf_rn(wx[k].y, wy[k].y, sumf);
    }
    sumf = warp_reduce_sum(sumf);
    __syncthreads();
    buf_iw[tid / kWarp] = sumf;
    __syncthreads();
    if (tid >= kWarp) return;
    sumf = buf_iw[tid];
    sumf = warp_reduce_sum(sumf);
    if (tid == 0) dst[row] = sumf;
}

// The decode form of mmvf_kernel<NC, BS> for NC = 2..4 columns (a window of T = 2..4 rows), rows of exactly NIT x BS
// float2 chunks: the weight chunks are loaded once into registers (loop unrolled, as mmvf1_kernel) and each column runs
// mmvf_kernel's FMA chain over the chunks tid, tid + BS, ... and its per-column reduction (butterfly, the 32 warp slots
// zero beyond the block's warps, butterfly), column after column. Bitwise mmvf_kernel<NC, BS> (and so, column by column,
// the one-column kernels).
template <int BS, int NIT, int NC>
__global__ void __launch_bounds__(BS) mmvfn_kernel(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ dst,
                                                    int n_out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float2* x2 = (const float2*)(x + (int64_t)row * (2 * NIT * BS));
    const float2* y2 = (const float2*)y;
    __shared__ float buf_iw[kWarp];
    if (tid < kWarp) buf_iw[tid] = 0.0f;
    __syncthreads();
    float2 wx[NIT];
#pragma unroll
    for (int k = 0; k < NIT; ++k) wx[k] = __ldg(x2 + tid + k * BS);
    float sumf[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        sumf[j] = 0.0f;
#pragma unroll
        for (int k = 0; k < NIT; ++k) {
            const float2 tmpy = __ldg(y2 + j * (NIT * BS) + tid + k * BS);
            sumf[j] = __fmaf_rn(wx[k].x, tmpy.x, sumf[j]);
            sumf[j] = __fmaf_rn(wx[k].y, tmpy.y, sumf[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        sumf[j] = warp_reduce_sum(sumf[j]);
        buf_iw[tid / kWarp] = sumf[j];
        __syncthreads();
        if (tid < kWarp) {
            sumf[j] = buf_iw[tid];
            sumf[j] = warp_reduce_sum(sumf[j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < NC; ++j)
        if (tid == j) dst[j * n_out + row] = sumf[j];
}

template <int NC>
void mmvf_launch(const float* W, const float* x, float* y, int n_in, int n_out, cudaStream_t s) {
    // launch_mul_mat_vec_f_cuda: the block size with the fewest iterations (first one on ties), max 256 (NVIDIA)
    int block_size_best = kWarp;
    int64_t niter_best = (n_in + 2 * kWarp - 1) / (2 * kWarp);
    for (int bs = 2 * kWarp; bs <= 256; bs += kWarp) {
        const int64_t niter = (n_in + 2 * bs - 1) / (2 * bs);
        if (niter < niter_best) {
            niter_best = niter;
            block_size_best = bs;
        }
    }
    const int ncols2 = n_in / 2, stride_col_y2 = n_in / 2;
    if (NC == 1 && block_size_best == 256 && ds_dense_gemv_new()) {
        if (ncols2 == 10 * 256) { mmvf1_kernel<256, 10><<<n_out, 256, 0, s>>>(W, x, y); return; }   // n_in 5120: the router
        if (ncols2 == 40 * 256) { mmvf1_kernel<256, 40><<<n_out, 256, 0, s>>>(W, x, y); return; }
    }
    if constexpr (NC >= 2 && NC <= 4) {
        if (block_size_best == 256 && ds_dense_gemv_new() && ds_dense_mc_on(NC)) {
            if (ncols2 == 10 * 256) { mmvfn_kernel<256, 10, NC><<<n_out, 256, 0, s>>>(W, x, y, n_out); return; }   // the router
            if (ncols2 == 40 * 256) { mmvfn_kernel<256, 40, NC><<<n_out, 256, 0, s>>>(W, x, y, n_out); return; }   // mHC mixers
        }
    }
    switch (block_size_best) {
#define DS_MMVF(BS) case BS: mmvf_kernel<NC, BS><<<n_out, BS, 0, s>>>(W, x, y, ncols2, n_in, stride_col_y2, n_out); break;
        DS_MMVF(32) DS_MMVF(64) DS_MMVF(96) DS_MMVF(128) DS_MMVF(160) DS_MMVF(192) DS_MMVF(224) DS_MMVF(256)
#undef DS_MMVF
        default: throw std::runtime_error("ds_gemv_f32: block size");
    }
}

// reduce_rows.cuh reduce_rows_f32<norm = false> with reduce_row_f32 (8-way unrolled partial sums)
template <int BS>
__global__ void __launch_bounds__(BS) reduce_rows_kernel(const float* x_ptr, float* dst, const int ncols) {
    const int64_t row = blockIdx.x;
    const int col = threadIdx.x;
    const float* x = x_ptr + row * ncols;
    float sum = 0.0f;
    const int num_unroll = 8;
    float temp[num_unroll];
    float sum_temp[num_unroll] = {0.0f};
    for (int i = col; i < ncols;) {
        for (int j = 0; j < num_unroll; ++j) {
            if (i < ncols) temp[j] = x[i];
            else temp[j] = 0;
            i += BS;
        }
        for (int j = 0; j < num_unroll; ++j) sum_temp[j] += temp[j];
    }
    for (int j = 0; j < num_unroll; ++j) sum += sum_temp[j];
    __shared__ float shared_vals[32];
    sum = block_reduce_sum<BS>(sum, shared_vals);
    if (col != 0) return;
    dst[row] = sum;
}

__global__ void __launch_bounds__(256) argmax_kernel(const float* __restrict__ x, int ncols, int32_t* __restrict__ out) {
    const float* r = x + (int64_t)blockIdx.x * ncols;
    float bv = -INFINITY;
    int bi = -1;
    for (int c = threadIdx.x; c < ncols; c += 256) {
        const float v = r[c];
        if (v == v && (bi < 0 || v > bv)) { bv = v; bi = c; }   // ascending c per thread: strict > keeps the lowest index
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            const float ov = sv[threadIdx.x + o];
            const int oi = si[threadIdx.x + o];
            const float cv = sv[threadIdx.x];
            const int ci = si[threadIdx.x];
            if (oi >= 0 && (ci < 0 || ov > cv || (ov == cv && oi < ci))) { sv[threadIdx.x] = ov; si[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = si[0] < 0 ? 0 : si[0];
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void ds_rms_norm(const float* x, float* y, int ncols, int nrows, float eps, const float* mul, int64_t mul_row_stride, cudaStream_t s) {
    if (ncols <= 0 || nrows <= 0) return;
    if (mul) rms_norm_dispatch<true>(x, y, ncols, nrows, eps, mul, mul_row_stride, s);
    else rms_norm_dispatch<false>(x, y, ncols, nrows, eps, nullptr, 0, s);
    check("ds_rms_norm");
}

void ds_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out, int n_cols, cudaStream_t s) {
    if (n_in % 2 != 0 || n_in <= 0 || n_out <= 0 || n_cols < 1 || n_cols > kMaxCols) throw std::runtime_error("ds_gemv_f32: bad shape");
    switch (n_cols) {
        case 1: mmvf_launch<1>(W, x, y, n_in, n_out, s); break;
        case 2: mmvf_launch<2>(W, x, y, n_in, n_out, s); break;
        case 3: mmvf_launch<3>(W, x, y, n_in, n_out, s); break;
        case 4: mmvf_launch<4>(W, x, y, n_in, n_out, s); break;
        case 5: mmvf_launch<5>(W, x, y, n_in, n_out, s); break;
        case 6: mmvf_launch<6>(W, x, y, n_in, n_out, s); break;
        case 7: mmvf_launch<7>(W, x, y, n_in, n_out, s); break;
        default: mmvf_launch<8>(W, x, y, n_in, n_out, s); break;
    }
    check("ds_gemv_f32");
}

void ds_sum_rows(const float* x, float* y, int ncols, int nrows, cudaStream_t s) {
    if (ncols <= 0 || nrows <= 0) return;
    static int nsm = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 1;
    }();
    if (nrows / nsm < 2) reduce_rows_kernel<512><<<nrows, 512, 0, s>>>(x, y, ncols);
    else if (ncols < 1024) reduce_rows_kernel<32><<<nrows, 32, 0, s>>>(x, y, ncols);
    else reduce_rows_kernel<128><<<nrows, 128, 0, s>>>(x, y, ncols);
    check("ds_sum_rows");
}

void ds_argmax(const float* x, int ncols, int nrows, int32_t* out, cudaStream_t s) {
    if (ncols <= 0 || nrows <= 0) return;
    argmax_kernel<<<nrows, 256, 0, s>>>(x, ncols, out);
    check("ds_argmax");
}

}  // namespace kurhah::ds
