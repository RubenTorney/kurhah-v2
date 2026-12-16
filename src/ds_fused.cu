// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// Fused small kernels of the DeepSeek-V4.1 decode window (see ds_fused.h). Compiled with -use_fast_math, like the kernels
// they replace (ds_ops.cu rms_norm_kernel, ds_hc.cu hc_pre_kernel / stream0_kernel, ds_nat.cu quantize_q8_1_kernel): the
// per-element expressions below are copies of theirs (same order, same intrinsics), and every stage reads the previous
// stage's values from memory (written, then read back after a block barrier), as the separate kernels did, so the compiler
// has no expression to contract across two stages.
#include "ds_fused.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace kurhah::ds {

namespace {

constexpr int kWarp = 32;
constexpr int kHcN = 4;   // mHC streams (ds_hc.h kHc)

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ---- ds_ops.cu: warp_reduce_sum, block_reduce_sum
__device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, kWarp);
    return x;
}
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

// ---- ds_nat.cu: warp_sum, warp_max, q8_1_finite and quantize_q8_1_kernel's per-value body
__device__ __forceinline__ float nat_warp_sum(float x) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, kWarp);
    return x;
}
__device__ __forceinline__ float nat_warp_max(float x) {
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, kWarp));
    return x;
}
__device__ __forceinline__ float q8_1_finite(const float v) { return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v; }
// value i of the quantized vector (i % 32 = the lane: a warp is one q8_1 block)
__device__ __forceinline__ void nat_quant_value(const float xi, const int i, Q81Block* __restrict__ y) {
    const float amax = nat_warp_max(fabsf(xi));
    const float sum = nat_warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float r = roundf(xi / d);
        q = (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
}

// ---- the mHC step of one row into x_out (ds_hc.cu hc_pre_kernel / stream0_kernel, element by element)
__device__ __forceinline__ void hc_rows_pre(int pre_mode, const float* __restrict__ R, const float* __restrict__ pre, float* x_out,
                                            int ncols, int it, int tid, int bs) {
    for (int i0 = tid; i0 < ncols; i0 += bs) {
        if (pre_mode == 1) {
            float sum = 0.0f;
            for (int64_t ih = 0; ih < kHcN; ++ih) {
                const float xv = R[i0 + ih * ncols + (int64_t) it * kHcN * ncols];
                const float wv = pre[ih + it * kHcN];
                sum = __fmaf_rn(xv, wv, sum);
            }
            x_out[i0 + (int64_t) it * ncols] = __fmul_rn(1.0f, sum);
        } else {
            x_out[(int64_t) it * ncols + i0] = R[(int64_t) it * kHcN * ncols + i0];
        }
    }
}

// ds_ops.cu rms_norm_kernel<block_size, vpt, do_vec, do_multiply = true> (verbatim body), with the mHC step before it and the
// native q8_1 of the normalized row after it.
template <int block_size, int vpt, bool do_vec>
__global__ void __launch_bounds__(block_size) fused_rms_q8_kernel(int pre_mode, const float* __restrict__ R, const float* __restrict__ pre,
                                                                  const float* x, float* dst, const int ncols, const float eps,
                                                                  const float* mul, Q81Block* __restrict__ q8) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];
    if (pre_mode != 0) {
        hc_rows_pre(pre_mode, R, pre, (float*) x, ncols, row, tid, block_size);
        __syncthreads();   // the block's global writes are visible to the block after the barrier
    }
    const float* xc = x + (int64_t)row * ncols;
    float* dstc = dst + (int64_t)row * ncols;
    const float* mulc = mul;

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
                const float4 m = mul4[i];
                r.x *= m.x;
                r.y *= m.y;
                r.z *= m.z;
                r.w *= m.w;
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
        for (int col = tid; col < ncols; col += block_size) dstc[col] = scale * xc[col] * mulc[col];
    }
    if (q8 == nullptr) return;   // no quantization (the caller quantizes elsewhere)
    __syncthreads();   // the normalized row is in dst (global, visible to the block)
    // ds_nat_quantize_q8_1 of the row: value i of the row is value row * ncols + i of the quantized vector
    Q81Block* yq = q8 + (int64_t)row * (ncols / 32);
    for (int i = tid; i < ncols; i += block_size) nat_quant_value(((volatile const float*)dstc)[i], i, yq);
}

// ds_nat.cu quantize_q8_1_kernel reading through the group split / merge index maps (ds_win_ops.cu group_split_kernel,
// group_merge_kernel)
template <bool kSplit>
__launch_bounds__(256, 1)
__global__ void gather_q8_kernel(const float* __restrict__ src, Q81Block* __restrict__ y, int n, int G, int T, int L) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    int64_t at;
    if (kSplit) {   // dst [G][T][L] <- src [T][G][L]
        const int l = (int)(i % L);
        const int t = (int)((i / L) % T);
        const int g = (int)(i / ((int64_t)L * T));
        at = ((int64_t)t * G + g) * L + l;
    } else {        // dst [T][G][L] <- src [G][T][L]
        const int r = (int)(i % L);
        const int g = (int)((i / L) % G);
        const int t = (int)(i / ((int64_t)L * G));
        at = ((int64_t)g * T + t) * L + r;
    }
    nat_quant_value(src[at], i, y);
}

}  // namespace

bool ds_fuse_on() {
    static const bool on = [] { const char* v = std::getenv("KURHAH_DS_FUSE"); return !v || std::atoi(v) != 0; }();
    return on;
}

void ds_fused_rms_q8(int pre_mode, const float* R, const float* pre, float* x_out, float* y, int ncols, int nrows, float eps,
                     const float* mul, void* q8, cudaStream_t s) {
    if (ncols <= 0 || nrows <= 0) return;
    if (ncols % 32 != 0 || !mul) throw std::runtime_error("ds_fused_rms_q8: ncols % 32 == 0 and a weight row");
    if (pre_mode != 0 && (!R || (pre_mode == 1 && !pre))) throw std::runtime_error("ds_fused_rms_q8: the mHC step needs R (and pre)");
    const float* x = x_out;
    auto* yq = static_cast<Q81Block*>(q8);
    // ds_ops.cu rms_norm_dispatch<true> with mul_row_stride 0: the same block size, values per thread and float4 choice
#define DS_FRMS_LAUNCH(BS, VPT, VEC) \
    fused_rms_q8_kernel<BS, VPT, VEC><<<nrows, BS, (BS) > kWarp ? 32 * sizeof(float) : 0, s>>>(pre_mode, R, pre, x, y, ncols, eps, mul, yq)
    const bool aligned = ((uintptr_t)x & 15) == 0 && ((uintptr_t)y & 15) == 0 && ((uintptr_t)mul & 15) == 0;
    const bool vec = ncols % 4 == 0 && ncols > 0 && aligned;
    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32) DS_FRMS_LAUNCH(32, 1, true);
        else if (n4 <= 128) DS_FRMS_LAUNCH(128, 1, true);
        else if (n4 <= 256) DS_FRMS_LAUNCH(256, 1, true);
        else if (n4 <= 512) DS_FRMS_LAUNCH(512, 1, true);
        else if (n4 <= 1024) DS_FRMS_LAUNCH(1024, 1, true);
        else if (n4 <= 4096) DS_FRMS_LAUNCH(1024, 4, true);
        else DS_FRMS_LAUNCH(1024, 1, false);
    } else if (ncols < 1024) {
        DS_FRMS_LAUNCH(256, 1, false);
    } else {
        DS_FRMS_LAUNCH(1024, 1, false);
    }
#undef DS_FRMS_LAUNCH
    check("ds_fused_rms_q8");
}

void ds_fused_gather_q8(bool split, const float* src, int G, int T, int L, void* q8, cudaStream_t s) {
    const int64_t n = (int64_t)G * T * L;
    if (n <= 0) return;
    if (L % 32 != 0) throw std::runtime_error("ds_fused_gather_q8: rows of whole q8_1 blocks");
    const unsigned blocks = (unsigned)((n + 255) / 256);
    if (split) gather_q8_kernel<true><<<blocks, 256, 0, s>>>(src, static_cast<Q81Block*>(q8), (int)n, G, T, L);
    else gather_q8_kernel<false><<<blocks, 256, 0, s>>>(src, static_cast<Q81Block*>(q8), (int)n, G, T, L);
    check("ds_fused_gather_q8");
}

}  // namespace kurhah::ds
