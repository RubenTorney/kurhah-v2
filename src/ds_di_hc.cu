// DeepInfer mode, mHC prenorm (ds_di.h; DeepInfer mhc_ops.py:16-17, 102-114): the hc_fn GEMM on the flat residual with TF32
// operands (round to nearest, cvt.rna.tf32), F32 accumulation, split-K over 16 partial sums added in ascending split order.
// The RMS factor of the flat residual (sum of squares over the 4 n_embd, F32) multiplies the summed products after the
// reduction (the epilogue's form of ggml's rms_norm followed by the mul_mat; mathematically the same product).
// Partials layout: part[split][t][25]: o < 24 the GEMM partial of mix o, o = 24 the partial sum of squares.
#include <cuda_runtime.h>

#include <stdexcept>

#include "ds_di.h"
#include "ds_hc.h"
#include "sm75_paths.h"
#include "tf32_rna.h"

namespace kurhah::ds {
namespace {

// kHw: the cvt instruction (sm_80+); otherwise the integer form, bit for bit the same (tf32_rna.h, tools/tf32_rna_check.cu).
template <bool kHw>
__device__ __forceinline__ float tf32_rna(float x) {
#if __CUDA_ARCH__ >= 800
    if constexpr (kHw) {
        unsigned u;
        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(u) : "f"(x));
        return __uint_as_float(u);
    }
#endif
    return __uint_as_float(tf32_rna_bits(__float_as_uint(x)));
}

// grid (16 splits, n_rows, 25), one thread per (split, row, output)
template <bool kHw>
__global__ void hc_prenorm_partial_kernel(const float* __restrict__ R, const float* __restrict__ fn, int K, int n_rows,
                                          float* __restrict__ part) {
    const int split = blockIdx.x, t = blockIdx.y, o = blockIdx.z;
    if (threadIdx.x != 0) return;
    const int L = K / kDiSplitK, i0 = split * L;
    float acc = 0.f;
    if (o < kHcMix) {
        for (int i = i0; i < i0 + L; ++i) acc = fmaf(tf32_rna<kHw>(fn[(size_t)o * K + i]), tf32_rna<kHw>(R[(size_t)t * K + i]), acc);
    } else {
        for (int i = i0; i < i0 + L; ++i) {
            const float x = R[(size_t)t * K + i];
            acc = fmaf(x, x, acc);
        }
    }
    part[((size_t)split * n_rows + t) * (kHcMix + 1) + o] = acc;
}

// grid (24, n_rows): mixes[t][o] = (sum over splits of the GEMM partials) * rsqrt(sum of squares / K + eps)
__global__ void hc_prenorm_reduce_kernel(const float* __restrict__ part, int K, int n_rows, float eps, float* __restrict__ mixes) {
    const int o = blockIdx.x, t = blockIdx.y;
    if (threadIdx.x != 0) return;
    float g = 0.f, sq = 0.f;
    for (int k = 0; k < kDiSplitK; ++k) {
        g += part[((size_t)k * n_rows + t) * (kHcMix + 1) + o];
        sq += part[((size_t)k * n_rows + t) * (kHcMix + 1) + kHcMix];   // same value for every o: summed per output (fixed order)
    }
    const float rms = rsqrtf(sq / (float)K + eps);
    mixes[(size_t)t * kHcMix + o] = g * rms;
}

}  // namespace

std::size_t ds_di_hc_partial_bytes(int n_rows) { return (std::size_t)kDiSplitK * n_rows * (kHcMix + 1) * 4; }

void ds_di_hc_mixes(const float* R, const float* fn, int n_embd, int n_rows, float eps, float* mixes, float* partial,
                    cudaStream_t s) {
    const int K = kHc * n_embd;
    if (K % kDiSplitK != 0) throw std::runtime_error("ds_di_hc_mixes: 4 n_embd must be a multiple of 16");
    const dim3 grid(kDiSplitK, n_rows, kHcMix + 1);
    if (sm75_paths()) hc_prenorm_partial_kernel<false><<<grid, 1, 0, s>>>(R, fn, K, n_rows, partial);
    else hc_prenorm_partial_kernel<true><<<grid, 1, 0, s>>>(R, fn, K, n_rows, partial);
    hc_prenorm_reduce_kernel<<<dim3(kHcMix, n_rows), 1, 0, s>>>(partial, K, n_rows, eps, mixes);
}

}  // namespace kurhah::ds
