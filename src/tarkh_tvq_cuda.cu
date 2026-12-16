// SPDX-License-Identifier: Apache-2.0
// TARKH001 TVQ CUDA sm_86 Kernels (Register-__shfl_sync DP4A + PRMT DP4A + PTX m16n8k32 INT8 Tensor Core).
// Strictly Batch-Invariant for B = 1..8 (every token row produces bit-identical output to B = 1).
// 0-ULP exact INT32 dot parity with tarkh_fmt.hpp across TVQ1p5_2D, STVQ1p75_4D, TVQ2, TVQ2p5, TVQ3, TVQ4.
#include "tarkh_tvq.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace kurhah::tarkh {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("tarkh_tvq_cuda: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Reduce across the 8 k_lanes (lane >> 2) sharing the same row_in_strip (lane & 3).
// Fixed xor order (16 -> 8 -> 4): 100% deterministic & batch-invariant.
__device__ __forceinline__ int warp_sum_strip4(int v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v;
}

__device__ __forceinline__ int warp_sum_all(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// 16-entry int8 LUT in 4 uint32 registers -> decode 8 packed nibbles in q4 (low nibbles -> .x, high -> .y) via 8 PRMTs.
__device__ __forceinline__ int2 lut16_prmt(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t lh = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(t0, t1, q4);
    const uint32_t hi0 = __byte_perm(t2, t3, q4);
    const uint32_t r0  = __byte_perm(lo0, hi0, lh);
    const uint32_t lo1 = __byte_perm(t0, t1, q4 >> 16);
    const uint32_t hi1 = __byte_perm(t2, t3, q4 >> 16);
    const uint32_t r1  = __byte_perm(lo1, hi1, lh >> 16);
    return make_int2((int)__byte_perm(r0, r1, 0x6420u), (int)__byte_perm(r0, r1, 0x7531u));
}

// Coalesced warp-strided weight loaders through bank-conflict-free static warp scratch (0 DRAM sector amplification!):
//   TVQ1p5_2D: 3x 128B coalesced loads -> sw[3*lane + 0..2] (gcd(3,32)=1 -> 0 smem bank conflicts!)
//   TVQ2p5:    5x 128B coalesced loads -> sw[5*lane + 0..4] (gcd(5,32)=1 -> 0 smem bank conflicts!)
//   TVQ3:      3x 256B coalesced uint2 -> sw64[3*lane + 0..2] (gcd(3,32)=1 -> 0 smem bank conflicts!)
__device__ __forceinline__ void load_tvq1p5_coalesced(const uint8_t* W, int kb0, int n_kb, int lane, bool valid,
                                                      uint32_t* sw, uint32_t& u0, uint32_t& u1, uint32_t& hb) {
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W + (size_t)kb0 * 48u);
    const int n_u32 = min(8, n_kb - kb0) * 12;
    if (lane < n_u32)      sw[lane]      = __ldg(W32 + lane);
    if (lane + 32 < n_u32) sw[lane + 32] = __ldg(W32 + lane + 32);
    if (lane + 64 < n_u32) sw[lane + 64] = __ldg(W32 + lane + 64);
    __syncwarp();
    u0 = valid ? sw[3 * lane + 0] : 0u;
    u1 = valid ? sw[3 * lane + 1] : 0u;
    hb = valid ? sw[3 * lane + 2] : 0u;
}

// Algebraic 5-op TVQ1p5_2D PRMT decode (carry-free 4-bit spread to nibbles 2,6,10,14!)
__device__ __forceinline__ void decode_tvq1p5_prmt(uint32_t u0, uint32_t u1, uint32_t hb,
                                                   uint32_t cb_r0, uint32_t cb_r1, uint32_t cb_o0, uint32_t cb_o1,
                                                   int we[8], int wo[8]) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint32_t u = (half == 0) ? u0 : u1;
        const int jbase = half * 4;
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
            const uint32_t q = (u >> (gg * 2)) & 0x03030303u;
            const uint32_t t = (q | (q >> 4)) & 0x00330033u;
            const uint32_t lo = (t & 0x33u) | ((t >> 8) & 0x3300u);
            const uint32_t m = (hb >> (gg * 8 + jbase)) & 0xFu;
            const uint32_t hi = ((m & 1u) << 2) | ((m & 2u) << 5) | ((m & 4u) << 8) | ((m & 8u) << 11);
            const uint32_t sel = lo | hi;
            we[gg * 2 + half] = (int)__byte_perm(cb_r0, cb_r1, sel);
            wo[gg * 2 + half] = (int)__byte_perm(cb_o0, cb_o1, sel);
        }
    }
}

// ============================================================================
// 1. Activation Quantization Kernel (f32 -> optional Permuted-RHT -> symmetric int8 + optional 2D deinterleave)
// ============================================================================

// Exact Sylvester FWHT-256 across 256 threads in a block (scale = 1/sqrt(256) = 0.0625f).
// 0-ULP bit-exact operand order vs scalar/AVX2/PyTorch; 0 shared-memory bank conflicts!
__device__ __forceinline__ float fwht256_thread(float v, int tid, float* sm_b) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, h);
        v = (tid & h) ? (other - v) : (v + other);
    }
    sm_b[tid] = v;
    __syncthreads();
#pragma unroll
    for (int h = 32; h < 256; h <<= 1) {
        const float other = sm_b[tid ^ h];
        __syncthreads();
        v = (tid & h) ? (other - v) : (v + other);
        if (h < 128) {
            sm_b[tid] = v;
            __syncthreads();
        }
    }
    return v * 0.0625f;
}

__global__ void quant_a8_kernel(const float* __restrict__ x, int K, bool deinterleave_2d,
                                int8_t* __restrict__ q_out, float* __restrict__ scales_out) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)b * K;
    __shared__ float s_max[8];
    float amax = 1e-8f;
    for (int i = tid; i < K; i += blockDim.x) amax = fmaxf(amax, fabsf(xr[i]));
    amax = warp_max_f32(amax);
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = s_max[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) m = fmaxf(m, s_max[w]);
        s_max[0] = m;
        scales_out[b] = m / 127.0f;
    }
    __syncthreads();
    const float inv = 127.0f / s_max[0];
    int8_t* qr = q_out + (size_t)b * K;
    if (!deinterleave_2d) {
        for (int i = tid; i < K; i += blockDim.x) {
            const int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, xr[i] * inv)));
            qr[i] = static_cast<int8_t>(q);
        }
    } else {
        // Deinterleave 64-element blocks: even[0..15], odd[0..15], even[16..31], odd[16..31]
        for (int i = tid; i < K; i += blockDim.x) {
            const int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, xr[i] * inv)));
            const int kb = i >> 6;
            const int rem = i & 63;
            const int half = rem >> 5;           // 0 or 1
            const int pair = (rem & 31) >> 1;    // 0..15
            const int odd  = rem & 1;            // 0 or 1
            qr[(kb << 6) + (half << 5) + (odd << 4) + pair] = static_cast<int8_t>(q);
        }
    }
}

// Fused Permuted-RHT (perm -> signs -> Sylvester FWHT-256) + symmetric INT8 + optional 2D deinterleave!
// Dynamic smem: (256 + K) * sizeof(float) (21.5 KiB for K=5120 -> 0 extra global memory round-trips!)
__global__ void quant_a8_rht_kernel(const float* __restrict__ x, int K, bool deinterleave_2d,
                                    const uint16_t* __restrict__ perm, const uint32_t* __restrict__ signs,
                                    int8_t* __restrict__ q_out, float* __restrict__ scales_out) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)b * K;
    extern __shared__ float sm_rht_a8[];
    float* sm_b = sm_rht_a8;
    float* sm_y = sm_rht_a8 + 256;
    __shared__ float s_max[8];

    float amax = 1e-8f;
    for (int base = 0; base < K; base += 256) {
        const int k = base + tid;
        float v = perm ? __ldg(xr + __ldg(perm + k)) : xr[k];
        if (signs && ((__ldg(signs + (k >> 5)) >> (k & 31)) & 1u)) v = -v;
        v = fwht256_thread(v, tid, sm_b);
        sm_y[k] = v;
        amax = fmaxf(amax, fabsf(v));
    }

    amax = warp_max_f32(amax);
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = s_max[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, s_max[w]);
        s_max[0] = m;
        scales_out[b] = m / 127.0f;
    }
    __syncthreads();

    const float inv = 127.0f / s_max[0];
    int8_t* qr = q_out + (size_t)b * K;
    if (!deinterleave_2d) {
        for (int i = tid; i < K; i += 256) {
            const int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, sm_y[i] * inv)));
            qr[i] = static_cast<int8_t>(q);
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            const int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, sm_y[i] * inv)));
            const int kb = i >> 6;
            const int rem = i & 63;
            const int half = rem >> 5;
            const int pair = (rem & 31) >> 1;
            const int odd  = rem & 1;
            qr[(kb << 6) + (half << 5) + (odd << 4) + pair] = static_cast<int8_t>(q);
        }
    }
}

// ============================================================================
// 2. Shared-Memory Activation Stager (Plain OR Deinterleaved-2D on the fly)
// ============================================================================

// Stage B rows of plain int8 x_q[B, K] into smem[B, K] as uint4.
__device__ __forceinline__ void stage_x_plain(uint32_t* sm_x, const int8_t* x_q, int B, int K) {
    const int n_u4 = (B * K) >> 4;
    const uint4* src = reinterpret_cast<const uint4*>(x_q);
    uint4* dst = reinterpret_cast<uint4*>(sm_x);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = src[i];
}

// Stage B rows of plain int8 x_q[B, K] into smem[B, K] in 2D-deinterleaved 64B blocks!
// Each 64B block: [even 0..15 (4 u32), odd 0..15 (4 u32), even 16..31 (4 u32), odd 16..31 (4 u32)].
__device__ __forceinline__ void stage_x_deinterleave2d(uint32_t* sm_x, const int8_t* x_q, int B, int K) {
    const int n_k32 = (B * K) >> 5;   // each thread processes one 32B half-block (8 u32 -> 4 even u32 + 4 odd u32)
    const uint32_t* src = reinterpret_cast<const uint32_t*>(x_q);
    for (int h = threadIdx.x; h < n_k32; h += blockDim.x) {
        const uint32_t* s = src + h * 8;
        uint32_t* d = sm_x + h * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t a = s[2 * j + 0];
            const uint32_t b = s[2 * j + 1];
            d[0 + j] = __byte_perm(a, b, 0x6420u); // even bytes: 0,2,4,6
            d[4 + j] = __byte_perm(a, b, 0x7531u); // odd  bytes: 1,3,5,7
        }
    }
}

// ============================================================================
// 3. Core 2D/1D Strip-4 Register-__shfl_sync & PRMT DP4A Kernels (Batch-Invariant B = 1..8)
// ============================================================================

template <int CODE, int MODE, int BF, bool WRITE_F32>
__launch_bounds__(64)
__global__ void tvq_strip4_kernel(const uint8_t* __restrict__ packed,
                                  const uint16_t* __restrict__ s_row,
                                  const int8_t* __restrict__ cb,
                                  float unit,
                                  int N, int K,
                                  const int8_t* __restrict__ x_q,
                                  const float* __restrict__ x_scales,
                                  void* __restrict__ y_out) {
    extern __shared__ uint32_t sm_x[];
    __shared__ alignas(8) uint32_t sm_w[2][96];
    constexpr bool kUsePrmt = (MODE == 2) && (CODE == (int)TvqCode::TVQ1p5_2D || CODE == (int)TvqCode::TVQ2 || CODE == (int)TvqCode::TVQ4);
    constexpr bool kNeedDeint = kUsePrmt && (CODE != (int)TvqCode::TVQ4);

    if constexpr (kNeedDeint) {
        stage_x_deinterleave2d(sm_x, x_q, BF, K);
        __syncthreads();
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int strip = blockIdx.x * 2 + warp;   // 2 warps/block -> 2x more blocks to saturate 82 SMs!
    const int row = strip * 4 + (lane & 3);
    const int lr  = lane & 3;
    const int kl  = lane >> 2;                 // 0..7
    if (strip * 4 >= N) return;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q);

    // Load codebook strictly into registers (0 smem bank conflicts!)
    uint32_t cb_r0 = 0, cb_r1 = 0, cb_r2 = 0, cb_r3 = 0;
    uint32_t cb_o0 = 0, cb_o1 = 0, cb_o2 = 0, cb_o3 = 0;
    if constexpr (CODE == (int)TvqCode::TVQ1p5_2D) {
        if constexpr (kUsePrmt) {
            cb_r0 = reinterpret_cast<const uint32_t*>(cb)[0]; // lut0[0..3]
            cb_r1 = reinterpret_cast<const uint32_t*>(cb)[1]; // lut0[4..7]
            cb_o0 = reinterpret_cast<const uint32_t*>(cb)[2]; // lut1[0..3]
            cb_o1 = reinterpret_cast<const uint32_t*>(cb)[3]; // lut1[4..7]
        } else {
            const int c = lane & 7;
            cb_r0 = (uint32_t)(uint8_t)cb[c] | ((uint32_t)(uint8_t)cb[8 + c] << 8);
        }
    } else if constexpr (CODE == (int)TvqCode::TVQ2) {
        if constexpr (kUsePrmt) {
            const uint32_t* c32 = reinterpret_cast<const uint32_t*>(cb);
            cb_r0 = c32[0]; cb_r1 = c32[1]; cb_r2 = c32[2]; cb_r3 = c32[3];
            cb_o0 = c32[4]; cb_o1 = c32[5]; cb_o2 = c32[6]; cb_o3 = c32[7];
        } else {
            const int c = lane & 15;
            cb_r0 = (uint32_t)(uint8_t)cb[c] | ((uint32_t)(uint8_t)cb[16 + c] << 8);
        }
    } else if constexpr (CODE == (int)TvqCode::TVQ2p5) {
        cb_r0 = (uint32_t)(uint8_t)cb[lane] | ((uint32_t)(uint8_t)cb[32 + lane] << 8);
    } else if constexpr (CODE == (int)TvqCode::TVQ3) {
        const uint32_t lo = (uint32_t)(uint8_t)cb[lane]      | ((uint32_t)(uint8_t)cb[64 + lane]      << 8);
        const uint32_t hi = (uint32_t)(uint8_t)cb[32 + lane] | ((uint32_t)(uint8_t)cb[64 + 32 + lane] << 8);
        cb_r0 = lo | (hi << 16);
    } else if constexpr (CODE == (int)TvqCode::TVQ4) {
        if constexpr (kUsePrmt) {
            const uint32_t* c32 = reinterpret_cast<const uint32_t*>(cb);
            cb_r0 = c32[0]; cb_r1 = c32[1]; cb_r2 = c32[2]; cb_r3 = c32[3];
        } else {
            cb_r0 = (uint32_t)(uint8_t)cb[lane & 15];
        }
    }

    constexpr int kBlock = (CODE == (int)TvqCode::TVQ4) ? 32 : 64;
    constexpr int kStep  = (CODE == (int)TvqCode::TVQ1p5_2D) ? 48 :
                           (CODE == (int)TvqCode::TVQ2)      ? 64 :
                           (CODE == (int)TvqCode::TVQ2p5)    ? 80 :
                           (CODE == (int)TvqCode::TVQ3)      ? 96 : 64;
    constexpr int kRowB  = kStep / 4;

    const int n_kb = K / kBlock;
    const int k_u32 = K >> 2;
    const uint8_t* W = packed + (size_t)strip * (size_t)n_kb * (size_t)kStep;

    int acc[BF];
#pragma unroll
    for (int b = 0; b < BF; ++b) acc[b] = 0;

    // Loop by multiples of 8 so ALL 32 lanes execute every __shfl_sync synchronously!
    for (int kb0 = 0; kb0 < n_kb; kb0 += 8) {
        const int kb = kb0 + kl;
        const bool valid = (kb < n_kb);
        const uint8_t* rp = valid ? (W + (size_t)kb * kStep + (size_t)lr * kRowB) : W;
        const int x_off = valid ? (kb * (kBlock >> 2)) : 0;

        if constexpr (CODE == (int)TvqCode::TVQ2) {
            const uint4 raw = valid ? *reinterpret_cast<const uint4*>(rp) : make_uint4(0, 0, 0, 0);
            const uint32_t uw[4] = {raw.x, raw.y, raw.z, raw.w};
            if constexpr (kUsePrmt) {
                int we[8], wo[8];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int2 ev = lut16_prmt(uw[t], cb_r0, cb_r1, cb_r2, cb_r3);
                    const int2 od = lut16_prmt(uw[t], cb_o0, cb_o1, cb_o2, cb_o3);
                    we[t]     = ev.x; we[4 + t] = ev.y;
                    wo[t]     = od.x; wo[4 + t] = od.y;
                }
                if (valid) {
#pragma unroll
                    for (int b = 0; b < BF; ++b) {
                        const uint32_t* xb = sm_x + b * k_u32 + x_off;
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            acc[b] = __dp4a(we[t],     (int)xb[0 + t],  acc[b]);
                            acc[b] = __dp4a(wo[t],     (int)xb[4 + t],  acc[b]);
                            acc[b] = __dp4a(we[4 + t], (int)xb[8 + t],  acc[b]);
                            acc[b] = __dp4a(wo[4 + t], (int)xb[12 + t], acc[b]);
                        }
                    }
                }
            } else {
                int wp[16];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t u = uw[t];
                    const uint32_t p0 = __shfl_sync(0xffffffffu, cb_r0, (u >>  0) & 15u);
                    const uint32_t p1 = __shfl_sync(0xffffffffu, cb_r0, (u >>  8) & 15u);
                    const uint32_t p2 = __shfl_sync(0xffffffffu, cb_r0, (u >> 16) & 15u);
                    const uint32_t p3 = __shfl_sync(0xffffffffu, cb_r0, (u >> 24) & 15u);
                    const uint32_t q0 = __shfl_sync(0xffffffffu, cb_r0, (u >>  4) & 15u);
                    const uint32_t q1 = __shfl_sync(0xffffffffu, cb_r0, (u >> 12) & 15u);
                    const uint32_t q2 = __shfl_sync(0xffffffffu, cb_r0, (u >> 20) & 15u);
                    const uint32_t q3 = __shfl_sync(0xffffffffu, cb_r0, (u >> 28) & 15u);
                    wp[2 * t + 0]     = (int)(p0 | (p1 << 16));
                    wp[2 * t + 1]     = (int)(p2 | (p3 << 16));
                    wp[8 + 2 * t + 0] = (int)(q0 | (q1 << 16));
                    wp[8 + 2 * t + 1] = (int)(q2 | (q3 << 16));
                }
                if (valid) {
#pragma unroll
                    for (int b = 0; b < BF; ++b) {
                        const uint32_t* xb = x_u32 + b * k_u32 + x_off;
#pragma unroll
                        for (int q = 0; q < 16; ++q) acc[b] = __dp4a(wp[q], (int)__ldg(xb + q), acc[b]);
                    }
                }
            }
        } else if constexpr (CODE == (int)TvqCode::TVQ1p5_2D) {
            uint32_t u0, u1, hb;
            load_tvq1p5_coalesced(W, kb0, n_kb, lane, valid, sm_w[warp], u0, u1, hb);
            if constexpr (kUsePrmt) {
                int we[8], wo[8];
                decode_tvq1p5_prmt(u0, u1, hb, cb_r0, cb_r1, cb_o0, cb_o1, we, wo);
                if (valid) {
#pragma unroll
                    for (int b = 0; b < BF; ++b) {
                        const uint32_t* xb = sm_x + b * k_u32 + x_off;
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            acc[b] = __dp4a(we[t],     (int)xb[0 + t],  acc[b]);
                            acc[b] = __dp4a(wo[t],     (int)xb[4 + t],  acc[b]);
                            acc[b] = __dp4a(we[4 + t], (int)xb[8 + t],  acc[b]);
                            acc[b] = __dp4a(wo[4 + t], (int)xb[12 + t], acc[b]);
                        }
                    }
                }
            } else {
                int wp[16];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint32_t u = (half == 0) ? u0 : u1;
                    const int jbase = half * 4;
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int sh = g * 2;
                        const uint32_t i0 = ((u >> ( 0 + sh)) & 3u) | (((hb >> (g * 8 + jbase + 0)) & 1u) << 2);
                        const uint32_t i1 = ((u >> ( 8 + sh)) & 3u) | (((hb >> (g * 8 + jbase + 1)) & 1u) << 2);
                        const uint32_t i2 = ((u >> (16 + sh)) & 3u) | (((hb >> (g * 8 + jbase + 2)) & 1u) << 2);
                        const uint32_t i3 = ((u >> (24 + sh)) & 3u) | (((hb >> (g * 8 + jbase + 3)) & 1u) << 2);
                        const uint32_t p0 = __shfl_sync(0xffffffffu, cb_r0, i0);
                        const uint32_t p1 = __shfl_sync(0xffffffffu, cb_r0, i1);
                        const uint32_t p2 = __shfl_sync(0xffffffffu, cb_r0, i2);
                        const uint32_t p3 = __shfl_sync(0xffffffffu, cb_r0, i3);
                        wp[g * 4 + half * 2 + 0] = (int)(p0 | (p1 << 16));
                        wp[g * 4 + half * 2 + 1] = (int)(p2 | (p3 << 16));
                    }
                }
                if (valid) {
#pragma unroll
                    for (int b = 0; b < BF; ++b) {
                        const uint32_t* xb = x_u32 + b * k_u32 + x_off;
#pragma unroll
                        for (int q = 0; q < 16; ++q) acc[b] = __dp4a(wp[q], (int)__ldg(xb + q), acc[b]);
                    }
                }
            }
        } else if constexpr (CODE == (int)TvqCode::TVQ2p5) {
            const uint32_t* r32 = reinterpret_cast<const uint32_t*>(rp);
            const uint32_t uw[4] = {
                valid ? __ldg(r32 + 0) : 0u, valid ? __ldg(r32 + 1) : 0u,
                valid ? __ldg(r32 + 2) : 0u, valid ? __ldg(r32 + 3) : 0u
            };
            const uint32_t hb = valid ? __ldg(r32 + 4) : 0u;
            int wp[16];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t u = uw[t];
                const int jb = t * 4;
                const uint32_t p0 = __shfl_sync(0xffffffffu, cb_r0, ((u >>  0) & 15u) | (((hb >> (jb + 0)) & 1u) << 4));
                const uint32_t p1 = __shfl_sync(0xffffffffu, cb_r0, ((u >>  8) & 15u) | (((hb >> (jb + 1)) & 1u) << 4));
                const uint32_t p2 = __shfl_sync(0xffffffffu, cb_r0, ((u >> 16) & 15u) | (((hb >> (jb + 2)) & 1u) << 4));
                const uint32_t p3 = __shfl_sync(0xffffffffu, cb_r0, ((u >> 24) & 15u) | (((hb >> (jb + 3)) & 1u) << 4));
                const uint32_t q0 = __shfl_sync(0xffffffffu, cb_r0, ((u >>  4) & 15u) | (((hb >> (16 + jb + 0)) & 1u) << 4));
                const uint32_t q1 = __shfl_sync(0xffffffffu, cb_r0, ((u >> 12) & 15u) | (((hb >> (16 + jb + 1)) & 1u) << 4));
                const uint32_t q2 = __shfl_sync(0xffffffffu, cb_r0, ((u >> 20) & 15u) | (((hb >> (16 + jb + 2)) & 1u) << 4));
                const uint32_t q3 = __shfl_sync(0xffffffffu, cb_r0, ((u >> 28) & 15u) | (((hb >> (16 + jb + 3)) & 1u) << 4));
                wp[2 * t + 0]     = (int)(p0 | (p1 << 16));
                wp[2 * t + 1]     = (int)(p2 | (p3 << 16));
                wp[8 + 2 * t + 0] = (int)(q0 | (q1 << 16));
                wp[8 + 2 * t + 1] = (int)(q2 | (q3 << 16));
            }
            if (valid) {
#pragma unroll
                for (int b = 0; b < BF; ++b) {
                    const uint32_t* xb = x_u32 + b * k_u32 + x_off;
#pragma unroll
                    for (int q = 0; q < 16; ++q) acc[b] = __dp4a(wp[q], (int)__ldg(xb + q), acc[b]);
                }
            }
        } else if constexpr (CODE == (int)TvqCode::TVQ3) {
            const uint32_t* r32 = reinterpret_cast<const uint32_t*>(rp);
            const uint32_t u0 = valid ? __ldg(r32 + 0) : 0u, u1 = valid ? __ldg(r32 + 1) : 0u;
            const uint32_t u2 = valid ? __ldg(r32 + 2) : 0u, u3 = valid ? __ldg(r32 + 3) : 0u;
            const uint32_t h0 = valid ? __ldg(r32 + 4) : 0u, h1 = valid ? __ldg(r32 + 5) : 0u;
            auto lookup64 = [&](uint32_t idx) __attribute__((always_inline)) -> uint32_t {
                const uint32_t v = __shfl_sync(0xffffffffu, cb_r0, idx & 31u);
                return (idx & 32u) ? (v >> 16) : (v & 0xFFFFu);
            };
            int wp[16];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint32_t blo = (half == 0) ? u0 : u1; // p[0..3] or p[4..7]
                const uint32_t bhi = (half == 0) ? u2 : u3; // p[8..11] or p[12..15]
                const uint32_t hh  = (half == 0) ? h0 : h1; // p[16..19] or p[20..23]
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int sh0 = (2 * s + 0) * 8;
                    const int sh1 = (2 * s + 1) * 8;
                    const uint32_t bl0 = (blo >> sh0) & 0xFFu, bl1 = (blo >> sh1) & 0xFFu;
                    const uint32_t bh0 = (bhi >> sh0) & 0xFFu, bh1 = (bhi >> sh1) & 0xFFu;
                    const uint32_t hb0 = (hh  >> sh0) & 0xFFu, hb1 = (hh  >> sh1) & 0xFFu;
                    const uint32_t a0 = lookup64((bl0 & 15u) | (((hb0 >> 0) & 3u) << 4));
                    const uint32_t a1 = lookup64((bl1 & 15u) | (((hb1 >> 0) & 3u) << 4));
                    const uint32_t b0 = lookup64((bh0 & 15u) | (((hb0 >> 2) & 3u) << 4));
                    const uint32_t b1 = lookup64((bh1 & 15u) | (((hb1 >> 2) & 3u) << 4));
                    const uint32_t c0 = lookup64((bl0 >> 4)  | (((hb0 >> 4) & 3u) << 4));
                    const uint32_t c1 = lookup64((bl1 >> 4)  | (((hb1 >> 4) & 3u) << 4));
                    const uint32_t d0 = lookup64((bh0 >> 4)  | (((hb0 >> 6) & 3u) << 4));
                    const uint32_t d1 = lookup64((bh1 >> 4)  | (((hb1 >> 6) & 3u) << 4));
                    wp[0  + half * 2 + s] = (int)(a0 | (a1 << 16));
                    wp[4  + half * 2 + s] = (int)(b0 | (b1 << 16));
                    wp[8  + half * 2 + s] = (int)(c0 | (c1 << 16));
                    wp[12 + half * 2 + s] = (int)(d0 | (d1 << 16));
                }
            }
            if (valid) {
#pragma unroll
                for (int b = 0; b < BF; ++b) {
                    const uint32_t* xb = x_u32 + b * k_u32 + x_off;
#pragma unroll
                    for (int q = 0; q < 16; ++q) acc[b] = __dp4a(wp[q], (int)__ldg(xb + q), acc[b]);
                }
            }
        } else if constexpr (CODE == (int)TvqCode::TVQ4) {
            const uint4 raw = valid ? __ldg(reinterpret_cast<const uint4*>(rp)) : make_uint4(0, 0, 0, 0);
            const uint32_t uw[4] = {raw.x, raw.y, raw.z, raw.w};
            int wp[8];
            if constexpr (kUsePrmt) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int2 v = lut16_prmt(uw[t], cb_r0, cb_r1, cb_r2, cb_r3);
                    wp[t]     = v.x;
                    wp[4 + t] = v.y;
                }
            } else {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t u = uw[t];
                    const uint32_t l0 = __shfl_sync(0xffffffffu, cb_r0, (u >>  0) & 15u);
                    const uint32_t l1 = __shfl_sync(0xffffffffu, cb_r0, (u >>  8) & 15u);
                    const uint32_t l2 = __shfl_sync(0xffffffffu, cb_r0, (u >> 16) & 15u);
                    const uint32_t l3 = __shfl_sync(0xffffffffu, cb_r0, (u >> 24) & 15u);
                    const uint32_t h0 = __shfl_sync(0xffffffffu, cb_r0, (u >>  4) & 15u);
                    const uint32_t h1 = __shfl_sync(0xffffffffu, cb_r0, (u >> 12) & 15u);
                    const uint32_t h2 = __shfl_sync(0xffffffffu, cb_r0, (u >> 20) & 15u);
                    const uint32_t h3 = __shfl_sync(0xffffffffu, cb_r0, (u >> 28) & 15u);
                    wp[t]     = (int)(l0 | (l1 << 8) | (l2 << 16) | (l3 << 24));
                    wp[4 + t] = (int)(h0 | (h1 << 8) | (h2 << 16) | (h3 << 24));
                }
            }
            if (valid) {
#pragma unroll
                for (int b = 0; b < BF; ++b) {
                    const uint32_t* xb = x_u32 + b * k_u32 + x_off;
#pragma unroll
                    for (int q = 0; q < 8; ++q) acc[b] = __dp4a(wp[q], (int)__ldg(xb + q), acc[b]);
                }
            }
        }
    }

    const float sr = WRITE_F32 ? (__half2float(__ushort_as_half(s_row[row])) * unit) : 0.0f;
#pragma unroll
    for (int b = 0; b < BF; ++b) {
        const int sum = warp_sum_strip4(acc[b]);
        if (kl == 0) {
            if constexpr (WRITE_F32) {
                static_cast<float*>(y_out)[(size_t)b * N + row] = (float)sum * (sr * x_scales[b]);
            } else {
                static_cast<int32_t*>(y_out)[(size_t)b * N + row] = sum;
            }
        }
    }
}

// ============================================================================
// 4. STVQ1p75_4D Kernel (Register-__shfl_sync vs Shared-Memory LUT ablation!)
//    1 warp = 1 row, 32 lanes walk sub-blocks of 64 weights (16 x 4D quads each).
// ============================================================================

template <bool USE_SMEM_CB, int BF, bool WRITE_F32>
__launch_bounds__(128)
__global__ void stvq1p75_4d_kernel(const uint8_t* __restrict__ packed,
                                   const uint16_t* __restrict__ s_row,
                                   const int8_t* __restrict__ cb,
                                   float unit,
                                   int N, int K,
                                   const int8_t* __restrict__ x_q,
                                   const float* __restrict__ x_scales,
                                   void* __restrict__ y_out) {
    extern __shared__ uint32_t sm_mem[];
    uint32_t* sm_cb = sm_mem;                // 64 u32 (256B)
    uint32_t* sm_x  = sm_mem + 64;           // BF * K/4 u32
    const uint32_t* cb32 = reinterpret_cast<const uint32_t*>(cb);
    if constexpr (USE_SMEM_CB) {
        if (threadIdx.x < 64) sm_cb[threadIdx.x] = cb32[threadIdx.x];
    }
    stage_x_plain(sm_x, x_q, BF, K);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    uint32_t c0 = 0, c1 = 0;
    if constexpr (!USE_SMEM_CB) {
        c0 = cb32[lane];
        c1 = cb32[32 + lane];
    }

    const int n_blk = K / 256;
    const int n_sub = n_blk * 4;
    const int k_u32 = K >> 2;
    const uint32_t* row_w = reinterpret_cast<const uint32_t*>(packed + (size_t)row * (size_t)n_blk * 56u);

    int acc[BF];
#pragma unroll
    for (int b = 0; b < BF; ++b) acc[b] = 0;

    for (int sb0 = 0; sb0 < n_sub; sb0 += 32) {
        const int sb = sb0 + lane;
        const bool valid = (sb < n_sub);
        const int blk = valid ? (sb >> 2) : 0;
        const int sub = valid ? (sb & 3)  : 0;
        const uint32_t* bp = row_w + blk * 14;
        const uint32_t w0 = valid ? bp[sub * 3 + 0] : 0u;
        const uint32_t w1 = valid ? bp[sub * 3 + 1] : 0u;
        const uint32_t w2 = valid ? bp[sub * 3 + 2] : 0u;
        const uint32_t s16 = valid ? ((bp[12 + (sub >> 1)] >> ((sub & 1) << 4)) & 0xFFFFu) : 0u;

        uint32_t idx[16];
        idx[ 0] =  w0        & 63u;
        idx[ 1] = (w0 >>  6) & 63u;
        idx[ 2] = (w0 >> 12) & 63u;
        idx[ 3] = (w0 >> 18) & 63u;
        idx[ 4] = (w0 >> 24) & 63u;
        idx[ 5] = ((w0 >> 30) & 3u) | ((w1 & 15u) << 2);
        idx[ 6] = (w1 >>  4) & 63u;
        idx[ 7] = (w1 >> 10) & 63u;
        idx[ 8] = (w1 >> 16) & 63u;
        idx[ 9] = (w1 >> 22) & 63u;
        idx[10] = ((w1 >> 28) & 15u) | ((w2 & 3u) << 4);
        idx[11] = (w2 >>  2) & 63u;
        idx[12] = (w2 >>  8) & 63u;
        idx[13] = (w2 >> 14) & 63u;
        idx[14] = (w2 >> 20) & 63u;
        idx[15] = (w2 >> 26) & 63u;

        uint32_t w4[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if constexpr (USE_SMEM_CB) {
                w4[j] = sm_cb[idx[j]];
            } else {
                const uint32_t a = __shfl_sync(0xffffffffu, c0, idx[j] & 31u);
                const uint32_t b = __shfl_sync(0xffffffffu, c1, idx[j] & 31u);
                w4[j] = (idx[j] & 32u) ? b : a;
            }
        }
        if (valid) {
            const int x_off = sb * 16;
#pragma unroll
            for (int b = 0; b < BF; ++b) {
                const uint32_t* xb = sm_x + b * k_u32 + x_off;
                int sub_acc = 0;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int d = __dp4a((int)w4[j], (int)xb[j], 0);
                    sub_acc += ((s16 >> j) & 1u) ? -d : d;
                }
                acc[b] += sub_acc;
            }
        }
    }

    const float sr = WRITE_F32 ? (__half2float(__ushort_as_half(s_row[row])) * unit) : 0.0f;
#pragma unroll
    for (int b = 0; b < BF; ++b) {
        const int sum = warp_sum_all(acc[b]);
        if (lane == 0) {
            if constexpr (WRITE_F32) {
                static_cast<float*>(y_out)[(size_t)b * N + row] = (float)sum * (sr * x_scales[b]);
            } else {
                static_cast<int32_t*>(y_out)[(size_t)b * N + row] = sum;
            }
        }
    }
}

// ============================================================================
// 5. PTX mma.sync.aligned.m16n8k32 INT8 Tensor Core Kernel for TVQ2 (B = 8!)
//    1 warp computes 16 output rows (4 strips) x 8 tokens across full K!
// ============================================================================

template <bool WRITE_F32>
__launch_bounds__(128)
__global__ void tvq2_tc_m16n8k32_b8_kernel(const uint8_t* __restrict__ packed,
                                           const uint16_t* __restrict__ s_row,
                                           const int8_t* __restrict__ cb,
                                           float unit,
                                           int N, int K,
                                           const int8_t* __restrict__ x_q,
                                           const float* __restrict__ x_scales,
                                           void* __restrict__ y_out) {
    extern __shared__ uint32_t sm_x[]; // 8 * K/4 u32
    stage_x_plain(sm_x, x_q, 8, K);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 16;   // 16 rows = 4 strips per warp
    if (row0 >= N) return;

    const int gid  = lane >> 2;   // 0..7
    const int tid4 = lane & 3;    // 0..3
    const int cidx = lane & 15;
    const uint32_t cb_pair = (uint32_t)(uint8_t)cb[cidx] | ((uint32_t)(uint8_t)cb[16 + cidx] << 8);

    const int n_kb = K / 64;
    const int k_u32 = K >> 2;
    const size_t strip_bytes = (size_t)n_kb * 64u;

    // Row mapping: r_a = row0 + gid (strip0 + (gid>>2), lr = gid&3), r_b = row0 + gid + 8
    const int strip_a = (row0 + gid) >> 2;
    const int lr_a    = gid & 3;
    const int strip_b = (row0 + gid + 8) >> 2;
    const int lr_b    = (gid + 8) & 3;
    const uint8_t* Wa = packed + (size_t)strip_a * strip_bytes + (size_t)lr_a * 16u;
    const uint8_t* Wb = packed + (size_t)strip_b * strip_bytes + (size_t)lr_b * 16u;

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;

    for (int kb = 0; kb < n_kb; ++kb) {
        const uint8_t* pa = Wa + (size_t)kb * 64u;
        const uint8_t* pb = Wb + (size_t)kb * 64u;
        // Each k-block of 64 = two k=32 MMA steps: step 0 = low nibbles (cols 0..31), step 1 = high nibbles (cols 32..63).
        // Within a 32-col MMA tile, tid4 owns cols [tid4*4..tid4*4+3] (pairs 2*tid4, 2*tid4+1) and [16+tid4*4..16+tid4*4+3] (pairs 8+2*tid4, 8+2*tid4+1).
        const uint16_t a_lo16 = *reinterpret_cast<const uint16_t*>(pa + 2 * tid4);
        const uint16_t a_hi16 = *reinterpret_cast<const uint16_t*>(pa + 8 + 2 * tid4);
        const uint16_t b_lo16 = *reinterpret_cast<const uint16_t*>(pb + 2 * tid4);
        const uint16_t b_hi16 = *reinterpret_cast<const uint16_t*>(pb + 8 + 2 * tid4);

        const uint32_t* xb_row = sm_x + (size_t)gid * k_u32 + (size_t)kb * 16u;

        // MMA Step 0: cols 0..31 (low nibbles)
        {
            const uint32_t a0 = __shfl_sync(0xffffffffu, cb_pair, a_lo16 & 15u) |
                               (__shfl_sync(0xffffffffu, cb_pair, (a_lo16 >> 8) & 15u) << 16);
            const uint32_t a1 = __shfl_sync(0xffffffffu, cb_pair, b_lo16 & 15u) |
                               (__shfl_sync(0xffffffffu, cb_pair, (b_lo16 >> 8) & 15u) << 16);
            const uint32_t a2 = __shfl_sync(0xffffffffu, cb_pair, a_hi16 & 15u) |
                               (__shfl_sync(0xffffffffu, cb_pair, (a_hi16 >> 8) & 15u) << 16);
            const uint32_t a3 = __shfl_sync(0xffffffffu, cb_pair, b_hi16 & 15u) |
                               (__shfl_sync(0xffffffffu, cb_pair, (b_hi16 >> 8) & 15u) << 16);
            const uint32_t bx0 = xb_row[tid4];
            const uint32_t bx1 = xb_row[4 + tid4];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
        }
        // MMA Step 1: cols 32..63 (high nibbles)
        {
            const uint32_t a0 = __shfl_sync(0xffffffffu, cb_pair, (a_lo16 >> 4) & 15u) |
                               (__shfl_sync(0xffffffffu, cb_pair, (a_lo16 >> 12) & 15u) << 16);
            const uint32_t a1 = __shfl_sync(0xffffffffu, cb_pair, (b_lo16 >> 4) & 15u) |
                               (__shfl_sync(0xffffffffu, cb_pair, (b_lo16 >> 12) & 15u) << 16);
            const uint32_t a2 = __shfl_sync(0xffffffffu, cb_pair, (a_hi16 >> 4) & 15u) |
                               (__shfl_sync(0xffffffffu, cb_pair, (a_hi16 >> 12) & 15u) << 16);
            const uint32_t a3 = __shfl_sync(0xffffffffu, cb_pair, (b_hi16 >> 4) & 15u) |
                               (__shfl_sync(0xffffffffu, cb_pair, (b_hi16 >> 12) & 15u) << 16);
            const uint32_t bx0 = xb_row[8 + tid4];
            const uint32_t bx1 = xb_row[12 + tid4];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
        }
    }

    const int r_lo = row0 + gid;
    const int r_hi = row0 + gid + 8;
    const int c0 = tid4 * 2 + 0;
    const int c1 = tid4 * 2 + 1;
    if constexpr (WRITE_F32) {
        const float sr0 = __half2float(__ushort_as_half(s_row[r_lo])) * unit;
        const float sr1 = __half2float(__ushort_as_half(s_row[r_hi])) * unit;
        float* yf = static_cast<float*>(y_out);
        yf[(size_t)c0 * N + r_lo] = (float)d0 * (sr0 * x_scales[c0]);
        yf[(size_t)c1 * N + r_lo] = (float)d1 * (sr0 * x_scales[c1]);
        yf[(size_t)c0 * N + r_hi] = (float)d2 * (sr1 * x_scales[c0]);
        yf[(size_t)c1 * N + r_hi] = (float)d3 * (sr1 * x_scales[c1]);
    } else {
        int32_t* yi = static_cast<int32_t*>(y_out);
        yi[(size_t)c0 * N + r_lo] = d0;
        yi[(size_t)c1 * N + r_lo] = d1;
        yi[(size_t)c0 * N + r_hi] = d2;
        yi[(size_t)c1 * N + r_hi] = d3;
    }
}

// ============================================================================
// 6. Grouped MoE Expert Kernels (gate/up -> clamped SwiGLU + quant -> down)
//    Directly compatible with Kurhah's plan_split / grp_ptr / grp_start!
// ============================================================================

// Unified zero-dynamic-smem coalesced kb-loop for grouped MoE kernels (reads x_u32 directly via __ldg from L1/L2!)
template <int CODE, int MODE, int MAX_NE>
__device__ __forceinline__ void tvq_grouped_kb_loop(const uint8_t* W, int n_kb, int k_u32,
                                                    int lane, int kl, int lr,
                                                    uint32_t* sw,
                                                    uint32_t cb_r0, uint32_t cb_r1, uint32_t cb_r2, uint32_t cb_r3,
                                                    uint32_t cb_o0, uint32_t cb_o1, uint32_t cb_o2, uint32_t cb_o3,
                                                    const uint32_t* x_u32, const int row_idx[MAX_NE], int ne,
                                                    int acc[MAX_NE]) {
    constexpr bool kUsePrmt = (MODE == 2) && (CODE == (int)TvqCode::TVQ1p5_2D || CODE == (int)TvqCode::TVQ2 || CODE == (int)TvqCode::TVQ4);
    constexpr int kBlock = (CODE == (int)TvqCode::TVQ4) ? 32 : 64;
    constexpr int kStep  = (CODE == (int)TvqCode::TVQ1p5_2D) ? 48 :
                           (CODE == (int)TvqCode::TVQ2)      ? 64 :
                           (CODE == (int)TvqCode::TVQ2p5)    ? 80 :
                           (CODE == (int)TvqCode::TVQ3)      ? 96 : 64;
    constexpr int kRowB  = kStep / 4;

#pragma unroll
    for (int q = 0; q < MAX_NE; ++q) acc[q] = 0;

    for (int kb0 = 0; kb0 < n_kb; kb0 += 8) {
        const int kb = kb0 + kl;
        const bool valid = (kb < n_kb);
        const uint8_t* rp = valid ? (W + (size_t)kb * kStep + (size_t)lr * kRowB) : W;
        const int x_off = valid ? (kb * (kBlock >> 2)) : 0;

        if constexpr (CODE == (int)TvqCode::TVQ2) {
            const uint4 raw = valid ? __ldg(reinterpret_cast<const uint4*>(rp)) : make_uint4(0, 0, 0, 0);
            const uint32_t uw[4] = {raw.x, raw.y, raw.z, raw.w};
            if constexpr (kUsePrmt) {
                int we[8], wo[8];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int2 ev = lut16_prmt(uw[t], cb_r0, cb_r1, cb_r2, cb_r3);
                    const int2 od = lut16_prmt(uw[t], cb_o0, cb_o1, cb_o2, cb_o3);
                    we[t] = ev.x; we[4 + t] = ev.y;
                    wo[t] = od.x; wo[4 + t] = od.y;
                }
                if (valid) {
#pragma unroll
                    for (int q = 0; q < MAX_NE; ++q) {
                        const uint32_t* xb = x_u32 + (size_t)row_idx[q] * k_u32 + x_off;
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            acc[q] = __dp4a(we[t],     (int)__ldg(xb + 0 + t),  acc[q]);
                            acc[q] = __dp4a(wo[t],     (int)__ldg(xb + 4 + t),  acc[q]);
                            acc[q] = __dp4a(we[4 + t], (int)__ldg(xb + 8 + t),  acc[q]);
                            acc[q] = __dp4a(wo[4 + t], (int)__ldg(xb + 12 + t), acc[q]);
                        }
                    }
                }
            } else {
                int wp[16];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t u = uw[t];
                    const uint32_t p0 = __shfl_sync(0xffffffffu, cb_r0, (u >>  0) & 15u);
                    const uint32_t p1 = __shfl_sync(0xffffffffu, cb_r0, (u >>  8) & 15u);
                    const uint32_t p2 = __shfl_sync(0xffffffffu, cb_r0, (u >> 16) & 15u);
                    const uint32_t p3 = __shfl_sync(0xffffffffu, cb_r0, (u >> 24) & 15u);
                    const uint32_t q0 = __shfl_sync(0xffffffffu, cb_r0, (u >>  4) & 15u);
                    const uint32_t q1 = __shfl_sync(0xffffffffu, cb_r0, (u >> 12) & 15u);
                    const uint32_t q2 = __shfl_sync(0xffffffffu, cb_r0, (u >> 20) & 15u);
                    const uint32_t q3 = __shfl_sync(0xffffffffu, cb_r0, (u >> 28) & 15u);
                    wp[2 * t + 0]     = (int)(p0 | (p1 << 16));
                    wp[2 * t + 1]     = (int)(p2 | (p3 << 16));
                    wp[8 + 2 * t + 0] = (int)(q0 | (q1 << 16));
                    wp[8 + 2 * t + 1] = (int)(q2 | (q3 << 16));
                }
                if (valid) {
#pragma unroll
                    for (int q = 0; q < MAX_NE; ++q) {
                        const uint32_t* xb = x_u32 + (size_t)row_idx[q] * k_u32 + x_off;
#pragma unroll
                        for (int i = 0; i < 16; ++i) acc[q] = __dp4a(wp[i], (int)__ldg(xb + i), acc[q]);
                    }
                }
            }
        } else if constexpr (CODE == (int)TvqCode::TVQ1p5_2D) {
            uint32_t u0, u1, hb;
            load_tvq1p5_coalesced(W, kb0, n_kb, lane, valid, sw, u0, u1, hb);
            if constexpr (kUsePrmt) {
                int we[8], wo[8];
                decode_tvq1p5_prmt(u0, u1, hb, cb_r0, cb_r1, cb_o0, cb_o1, we, wo);
                if (valid) {
#pragma unroll
                    for (int q = 0; q < MAX_NE; ++q) {
                        const uint32_t* xb = x_u32 + (size_t)row_idx[q] * k_u32 + x_off;
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            acc[q] = __dp4a(we[t],     (int)__ldg(xb + 0 + t),  acc[q]);
                            acc[q] = __dp4a(wo[t],     (int)__ldg(xb + 4 + t),  acc[q]);
                            acc[q] = __dp4a(we[4 + t], (int)__ldg(xb + 8 + t),  acc[q]);
                            acc[q] = __dp4a(wo[4 + t], (int)__ldg(xb + 12 + t), acc[q]);
                        }
                    }
                }
            } else {
                int wp[16];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint32_t u = (half == 0) ? u0 : u1;
                    const int jbase = half * 4;
#pragma unroll
                    for (int gg = 0; gg < 4; ++gg) {
                        const int sh = gg * 2;
                        const uint32_t i0 = ((u >> ( 0 + sh)) & 3u) | (((hb >> (gg * 8 + jbase + 0)) & 1u) << 2);
                        const uint32_t i1 = ((u >> ( 8 + sh)) & 3u) | (((hb >> (gg * 8 + jbase + 1)) & 1u) << 2);
                        const uint32_t i2 = ((u >> (16 + sh)) & 3u) | (((hb >> (gg * 8 + jbase + 2)) & 1u) << 2);
                        const uint32_t i3 = ((u >> (24 + sh)) & 3u) | (((hb >> (gg * 8 + jbase + 3)) & 1u) << 2);
                        const uint32_t p0 = __shfl_sync(0xffffffffu, cb_r0, i0);
                        const uint32_t p1 = __shfl_sync(0xffffffffu, cb_r0, i1);
                        const uint32_t p2 = __shfl_sync(0xffffffffu, cb_r0, i2);
                        const uint32_t p3 = __shfl_sync(0xffffffffu, cb_r0, i3);
                        wp[gg * 4 + half * 2 + 0] = (int)(p0 | (p1 << 16));
                        wp[gg * 4 + half * 2 + 1] = (int)(p2 | (p3 << 16));
                    }
                }
                if (valid) {
#pragma unroll
                    for (int q = 0; q < MAX_NE; ++q) {
                        const uint32_t* xb = x_u32 + (size_t)row_idx[q] * k_u32 + x_off;
#pragma unroll
                        for (int i = 0; i < 16; ++i) acc[q] = __dp4a(wp[i], (int)__ldg(xb + i), acc[q]);
                    }
                }
            }
        } else if constexpr (CODE == (int)TvqCode::TVQ2p5) {
            const uint32_t* r32 = reinterpret_cast<const uint32_t*>(rp);
            const uint32_t uw[4] = {
                valid ? __ldg(r32 + 0) : 0u, valid ? __ldg(r32 + 1) : 0u,
                valid ? __ldg(r32 + 2) : 0u, valid ? __ldg(r32 + 3) : 0u
            };
            const uint32_t hb = valid ? __ldg(r32 + 4) : 0u;
            int wp[16];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t u = uw[t];
                const int jb = t * 4;
                const uint32_t p0 = __shfl_sync(0xffffffffu, cb_r0, ((u >>  0) & 15u) | (((hb >> (jb + 0)) & 1u) << 4));
                const uint32_t p1 = __shfl_sync(0xffffffffu, cb_r0, ((u >>  8) & 15u) | (((hb >> (jb + 1)) & 1u) << 4));
                const uint32_t p2 = __shfl_sync(0xffffffffu, cb_r0, ((u >> 16) & 15u) | (((hb >> (jb + 2)) & 1u) << 4));
                const uint32_t p3 = __shfl_sync(0xffffffffu, cb_r0, ((u >> 24) & 15u) | (((hb >> (jb + 3)) & 1u) << 4));
                const uint32_t q0 = __shfl_sync(0xffffffffu, cb_r0, ((u >>  4) & 15u) | (((hb >> (16 + jb + 0)) & 1u) << 4));
                const uint32_t q1 = __shfl_sync(0xffffffffu, cb_r0, ((u >> 12) & 15u) | (((hb >> (16 + jb + 1)) & 1u) << 4));
                const uint32_t q2 = __shfl_sync(0xffffffffu, cb_r0, ((u >> 20) & 15u) | (((hb >> (16 + jb + 2)) & 1u) << 4));
                const uint32_t q3 = __shfl_sync(0xffffffffu, cb_r0, ((u >> 28) & 15u) | (((hb >> (16 + jb + 3)) & 1u) << 4));
                wp[2 * t + 0]     = (int)(p0 | (p1 << 16));
                wp[2 * t + 1]     = (int)(p2 | (p3 << 16));
                wp[8 + 2 * t + 0] = (int)(q0 | (q1 << 16));
                wp[8 + 2 * t + 1] = (int)(q2 | (q3 << 16));
            }
            if (valid) {
#pragma unroll
                for (int q = 0; q < MAX_NE; ++q) {
                    const uint32_t* xb = x_u32 + (size_t)row_idx[q] * k_u32 + x_off;
#pragma unroll
                    for (int i = 0; i < 16; ++i) acc[q] = __dp4a(wp[i], (int)xb[i], acc[q]);
                }
            }
        } else if constexpr (CODE == (int)TvqCode::TVQ3) {
            const uint32_t* r32 = reinterpret_cast<const uint32_t*>(rp);
            const uint32_t u0 = valid ? __ldg(r32 + 0) : 0u, u1 = valid ? __ldg(r32 + 1) : 0u;
            const uint32_t u2 = valid ? __ldg(r32 + 2) : 0u, u3 = valid ? __ldg(r32 + 3) : 0u;
            const uint32_t h0 = valid ? __ldg(r32 + 4) : 0u, h1 = valid ? __ldg(r32 + 5) : 0u;
            auto lookup64 = [&](uint32_t idx) __attribute__((always_inline)) -> uint32_t {
                const uint32_t v = __shfl_sync(0xffffffffu, cb_r0, idx & 31u);
                return (idx & 32u) ? (v >> 16) : (v & 0xFFFFu);
            };
            int wp[16];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint32_t blo = (half == 0) ? u0 : u1;
                const uint32_t bhi = (half == 0) ? u2 : u3;
                const uint32_t hh  = (half == 0) ? h0 : h1;
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int sh0 = (2 * s + 0) * 8, sh1 = (2 * s + 1) * 8;
                    const uint32_t bl0 = (blo >> sh0) & 0xFFu, bl1 = (blo >> sh1) & 0xFFu;
                    const uint32_t bh0 = (bhi >> sh0) & 0xFFu, bh1 = (bhi >> sh1) & 0xFFu;
                    const uint32_t hb0 = (hh  >> sh0) & 0xFFu, hb1 = (hh  >> sh1) & 0xFFu;
                    wp[0  + half * 2 + s] = (int)(lookup64((bl0 & 15u) | (((hb0 >> 0) & 3u) << 4)) | (lookup64((bl1 & 15u) | (((hb1 >> 0) & 3u) << 4)) << 16));
                    wp[4  + half * 2 + s] = (int)(lookup64((bh0 & 15u) | (((hb0 >> 2) & 3u) << 4)) | (lookup64((bh1 & 15u) | (((hb1 >> 2) & 3u) << 4)) << 16));
                    wp[8  + half * 2 + s] = (int)(lookup64((bl0 >> 4)  | (((hb0 >> 4) & 3u) << 4)) | (lookup64((bl1 >> 4)  | (((hb1 >> 4) & 3u) << 4)) << 16));
                    wp[12 + half * 2 + s] = (int)(lookup64((bh0 >> 4)  | (((hb0 >> 6) & 3u) << 4)) | (lookup64((bh1 >> 4)  | (((hb1 >> 6) & 3u) << 4)) << 16));
                }
            }
            if (valid) {
#pragma unroll
                for (int q = 0; q < MAX_NE; ++q) {
                    const uint32_t* xb = x_u32 + (size_t)row_idx[q] * k_u32 + x_off;
#pragma unroll
                    for (int i = 0; i < 16; ++i) acc[q] = __dp4a(wp[i], (int)xb[i], acc[q]);
                }
            }
        } else if constexpr (CODE == (int)TvqCode::TVQ4) {
            const uint4 raw = valid ? __ldg(reinterpret_cast<const uint4*>(rp)) : make_uint4(0, 0, 0, 0);
            const uint32_t uw[4] = {raw.x, raw.y, raw.z, raw.w};
            int wp[8];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int2 v = lut16_prmt(uw[t], cb_r0, cb_r1, cb_r2, cb_r3);
                wp[t] = v.x; wp[4 + t] = v.y;
            }
            if (valid) {
#pragma unroll
                for (int q = 0; q < MAX_NE; ++q) {
                    const uint32_t* xb = x_u32 + (size_t)row_idx[q] * k_u32 + x_off;
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[q] = __dp4a(wp[i], (int)__ldg(xb + i), acc[q]);
                }
            }
        }
    }
    (void)ne;
}

template <int CODE, int MODE>
__device__ __forceinline__ void load_cb_regs(const int8_t* cb, int lane,
                                             uint32_t& cb_r0, uint32_t& cb_r1, uint32_t& cb_r2, uint32_t& cb_r3,
                                             uint32_t& cb_o0, uint32_t& cb_o1, uint32_t& cb_o2, uint32_t& cb_o3) {
    constexpr bool kUsePrmt = (MODE == 2) && (CODE == (int)TvqCode::TVQ1p5_2D || CODE == (int)TvqCode::TVQ2 || CODE == (int)TvqCode::TVQ4);
    cb_r0 = cb_r1 = cb_r2 = cb_r3 = 0;
    cb_o0 = cb_o1 = cb_o2 = cb_o3 = 0;
    if constexpr (CODE == (int)TvqCode::TVQ1p5_2D) {
        if constexpr (kUsePrmt) {
            const uint32_t* c32 = reinterpret_cast<const uint32_t*>(cb);
            cb_r0 = c32[0]; cb_r1 = c32[1]; cb_o0 = c32[2]; cb_o1 = c32[3];
        } else {
            const int c = lane & 7;
            cb_r0 = (uint32_t)(uint8_t)cb[c] | ((uint32_t)(uint8_t)cb[8 + c] << 8);
        }
    } else if constexpr (CODE == (int)TvqCode::TVQ2) {
        if constexpr (kUsePrmt) {
            const uint32_t* c32 = reinterpret_cast<const uint32_t*>(cb);
            cb_r0 = c32[0]; cb_r1 = c32[1]; cb_r2 = c32[2]; cb_r3 = c32[3];
            cb_o0 = c32[4]; cb_o1 = c32[5]; cb_o2 = c32[6]; cb_o3 = c32[7];
        } else {
            const int c = lane & 15;
            cb_r0 = (uint32_t)(uint8_t)cb[c] | ((uint32_t)(uint8_t)cb[16 + c] << 8);
        }
    } else if constexpr (CODE == (int)TvqCode::TVQ2p5) {
        cb_r0 = (uint32_t)(uint8_t)cb[lane] | ((uint32_t)(uint8_t)cb[32 + lane] << 8);
    } else if constexpr (CODE == (int)TvqCode::TVQ3) {
        const uint32_t lo = (uint32_t)(uint8_t)cb[lane]      | ((uint32_t)(uint8_t)cb[64 + lane]      << 8);
        const uint32_t hi = (uint32_t)(uint8_t)cb[32 + lane] | ((uint32_t)(uint8_t)cb[64 + 32 + lane] << 8);
        cb_r0 = lo | (hi << 16);
    } else if constexpr (CODE == (int)TvqCode::TVQ4) {
        const uint32_t* c32 = reinterpret_cast<const uint32_t*>(cb);
        cb_r0 = c32[0]; cb_r1 = c32[1]; cb_r2 = c32[2]; cb_r3 = c32[3];
    }
}

template <int CODE, int MODE, int MAX_NE>
__launch_bounds__(128)
__global__ void tarkh_grouped_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                        const int32_t* __restrict__ grp_start,
                                        const int32_t* __restrict__ n_groups,
                                        const int32_t* __restrict__ ent_tok,
                                        const int8_t* __restrict__ x_q,
                                        const float* __restrict__ x_scales,
                                        TarkhExpertLayout L,
                                        float* __restrict__ gate_out,
                                        float* __restrict__ up_out) {
    extern __shared__ uint32_t sm_x[];
    __shared__ alignas(8) uint32_t sm_w[4][96];
    constexpr bool kStageSmemX = (CODE == (int)TvqCode::TVQ2p5 || CODE == (int)TvqCode::TVQ3);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int strip_all = blockIdx.x * 4 + warp;
    const int n_strips_ff = L.n_ff >> 2;
    if (strip_all >= 2 * n_strips_ff) return;

    const bool is_up = (strip_all >= n_strips_ff);
    const int strip  = is_up ? (strip_all - n_strips_ff) : strip_all;
    const int lr     = lane & 3;
    const int kl     = lane >> 2;
    const int row    = strip * 4 + lr;
    const int K      = L.n_embd;
    const int k_u32  = K >> 2;
    const TvqMatOffsets mo = is_up ? L.up : L.gate;
    float* dst_mat   = is_up ? up_out : gate_out;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q);

    constexpr int kBlock = (CODE == (int)TvqCode::TVQ4) ? 32 : 64;
    constexpr int kStep  = (CODE == (int)TvqCode::TVQ1p5_2D) ? 48 :
                           (CODE == (int)TvqCode::TVQ2)      ? 64 :
                           (CODE == (int)TvqCode::TVQ2p5)    ? 80 :
                           (CODE == (int)TvqCode::TVQ3)      ? 96 : 64;
    const int n_kb = K / kBlock;
    const int ng = *n_groups;
    const int e_base = (ng > 0) ? grp_start[0] : 0;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob   = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* packed = blob + mo.packed_off;
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(blob + mo.srow_off);
        const int8_t* cb      = reinterpret_cast<const int8_t*>(blob + mo.cb_off);
        const float unit      = *reinterpret_cast<const float*>(blob + mo.unit_off);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;

        uint32_t cb_r0, cb_r1, cb_r2, cb_r3, cb_o0, cb_o1, cb_o2, cb_o3;
        load_cb_regs<CODE, MODE>(cb, lane, cb_r0, cb_r1, cb_r2, cb_r3, cb_o0, cb_o1, cb_o2, cb_o3);

        const uint8_t* W = packed + (size_t)strip * (size_t)n_kb * (size_t)kStep;
        const float sr = __half2float(__ushort_as_half(s_row[row])) * unit;

        for (int eb = e0; eb < e1; eb += MAX_NE) {
            const int ne = min(MAX_NE, e1 - eb);
            int toks[MAX_NE];
            const int t0 = ent_tok[eb];
#pragma unroll
            for (int q = 0; q < MAX_NE; ++q) toks[q] = (q < ne) ? ent_tok[eb + q] : t0;

            int acc[MAX_NE];
            if constexpr (kStageSmemX) {
                __syncthreads();
                for (int q = 0; q < ne; ++q) stage_x_plain(sm_x + (size_t)q * k_u32, x_q + (size_t)toks[q] * K, 1, K);
                __syncthreads();
                int lidx[MAX_NE];
#pragma unroll
                for (int q = 0; q < MAX_NE; ++q) lidx[q] = (q < ne) ? q : 0;
                tvq_grouped_kb_loop<CODE, MODE, MAX_NE>(
                    W, n_kb, k_u32, lane, kl, lr, sm_w[warp],
                    cb_r0, cb_r1, cb_r2, cb_r3, cb_o0, cb_o1, cb_o2, cb_o3,
                    sm_x, lidx, ne, acc);
            } else {
                tvq_grouped_kb_loop<CODE, MODE, MAX_NE>(
                    W, n_kb, k_u32, lane, kl, lr, sm_w[warp],
                    cb_r0, cb_r1, cb_r2, cb_r3, cb_o0, cb_o1, cb_o2, cb_o3,
                    x_u32, toks, ne, acc);
            }

            for (int q = 0; q < ne; ++q) {
                const int sum = warp_sum_strip4(acc[q]);
                if (kl == 0) {
                    const int e = eb + q;
                    dst_mat[(size_t)(e - e_base) * L.n_ff + row] = (float)sum * (sr * x_scales[toks[q]]);
                }
            }
        }
    }
}

// Fused clamped SwiGLU + symmetric INT8 quantization (with zero-cost 2D-deinterleave for PRMT down!)
__global__ void tarkh_swiglu_quant_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                          const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                          int n_ff, float clamp, bool deinterleave_2d,
                                          int8_t* __restrict__ h_q, float* __restrict__ h_scales) {
    const int ng = *n_groups;
    const int n_act = (ng > 0) ? (grp_start[ng] - grp_start[0]) : 0;
    const int e = blockIdx.x;
    if (e >= n_act) return;
    const int tid = threadIdx.x;
    const float* gr = gate + (size_t)e * n_ff;
    const float* ur = up   + (size_t)e * n_ff;
    extern __shared__ float sm_h[];
    __shared__ float s_max[8];
    float amax = 1e-8f;
    for (int i = tid; i < n_ff; i += blockDim.x) {
        const float g = fminf(gr[i], clamp);
        const float u = fmaxf(-clamp, fminf(ur[i], clamp));
        const float hv = (g / (1.0f + expf(-g))) * u;
        sm_h[i] = hv;
        amax = fmaxf(amax, fabsf(hv));
    }
    amax = warp_max_f32(amax);
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = s_max[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) m = fmaxf(m, s_max[w]);
        s_max[0] = m;
        h_scales[e] = m / 127.0f;
    }
    __syncthreads();
    const float inv = 127.0f / s_max[0];
    int8_t* qr = h_q + (size_t)e * n_ff;
    if (!deinterleave_2d) {
        for (int i = tid; i < n_ff; i += blockDim.x) {
            const int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, sm_h[i] * inv)));
            qr[i] = static_cast<int8_t>(q);
        }
    } else {
        for (int i = tid; i < n_ff; i += blockDim.x) {
            const int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, sm_h[i] * inv)));
            const int kb = i >> 6;
            const int rem = i & 63;
            const int half = rem >> 5;
            const int pair = (rem & 31) >> 1;
            const int odd  = rem & 1;
            qr[(kb << 6) + (half << 5) + (odd << 4) + pair] = static_cast<int8_t>(q);
        }
    }
}

// Fused clamped SwiGLU + Permuted-RHT (perm_mid -> signs_mid -> Sylvester FWHT-256) + symmetric INT8 + optional 2D deinterleave!
// Dynamic smem: (256 + 2 * n_ff) * sizeof(float) (19.5 KiB for n_ff=2304 -> 1 fused kernel launch!)
__global__ void tarkh_swiglu_quant_rht_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                              const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                              int n_ff, float clamp, bool deinterleave_2d,
                                              const uint16_t* __restrict__ perm, const uint32_t* __restrict__ signs,
                                              int8_t* __restrict__ h_q, float* __restrict__ h_scales) {
    const int ng = *n_groups;
    const int n_act = (ng > 0) ? (grp_start[ng] - grp_start[0]) : 0;
    const int e = blockIdx.x;
    if (e >= n_act) return;
    const int tid = threadIdx.x;
    const float* gr = gate + (size_t)e * n_ff;
    const float* ur = up   + (size_t)e * n_ff;
    extern __shared__ float sm_rht_sw[];
    float* sm_b = sm_rht_sw;
    float* sm_h = sm_rht_sw + 256;
    float* sm_y = sm_rht_sw + 256 + n_ff;
    __shared__ float s_max[8];

    for (int i = tid; i < n_ff; i += 256) {
        const float g = fminf(gr[i], clamp);
        const float u = fmaxf(-clamp, fminf(ur[i], clamp));
        sm_h[i] = (g / (1.0f + expf(-g))) * u;
    }
    __syncthreads();

    float amax = 1e-8f;
    for (int base = 0; base < n_ff; base += 256) {
        const int k = base + tid;
        float v = perm ? sm_h[__ldg(perm + k)] : sm_h[k];
        if (signs && ((__ldg(signs + (k >> 5)) >> (k & 31)) & 1u)) v = -v;
        v = fwht256_thread(v, tid, sm_b);
        sm_y[k] = v;
        amax = fmaxf(amax, fabsf(v));
    }

    amax = warp_max_f32(amax);
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = s_max[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, s_max[w]);
        s_max[0] = m;
        h_scales[e] = m / 127.0f;
    }
    __syncthreads();

    const float inv = 127.0f / s_max[0];
    int8_t* qr = h_q + (size_t)e * n_ff;
    if (!deinterleave_2d) {
        for (int i = tid; i < n_ff; i += 256) {
            const int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, sm_y[i] * inv)));
            qr[i] = static_cast<int8_t>(q);
        }
    } else {
        for (int i = tid; i < n_ff; i += 256) {
            const int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, sm_y[i] * inv)));
            const int kb = i >> 6;
            const int rem = i & 63;
            const int half = rem >> 5;
            const int pair = (rem & 31) >> 1;
            const int odd  = rem & 1;
            qr[(kb << 6) + (half << 5) + (odd << 4) + pair] = static_cast<int8_t>(q);
        }
    }
}

template <int CODE, int MODE, int MAX_NE>
__launch_bounds__(128)
__global__ void tarkh_grouped_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                          const int32_t* __restrict__ grp_start,
                                          const int32_t* __restrict__ n_groups,
                                          const int32_t* __restrict__ ent_dst,
                                          const int8_t* __restrict__ h_q,
                                          const float* __restrict__ h_scales,
                                          TarkhExpertLayout L,
                                          float* __restrict__ out) {
    extern __shared__ uint32_t sm_x[];
    __shared__ alignas(8) uint32_t sm_w[4][96];
    constexpr bool kStageSmemX = (CODE == (int)TvqCode::TVQ2p5 || CODE == (int)TvqCode::TVQ3);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int strip = blockIdx.x * 4 + warp;
    if (strip * 4 >= L.n_embd) return;

    const int lr    = lane & 3;
    const int kl    = lane >> 2;
    const int row   = strip * 4 + lr;
    const int K     = L.n_ff;
    const int k_u32 = K >> 2;
    const TvqMatOffsets mo = L.down;
    const uint32_t* h_u32 = reinterpret_cast<const uint32_t*>(h_q);

    constexpr int kBlock = (CODE == (int)TvqCode::TVQ4) ? 32 : 64;
    constexpr int kStep  = (CODE == (int)TvqCode::TVQ1p5_2D) ? 48 :
                           (CODE == (int)TvqCode::TVQ2)      ? 64 :
                           (CODE == (int)TvqCode::TVQ2p5)    ? 80 :
                           (CODE == (int)TvqCode::TVQ3)      ? 96 : 64;
    const int n_kb = K / kBlock;
    const int ng = *n_groups;
    const int e_base = (ng > 0) ? grp_start[0] : 0;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob   = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* packed = blob + mo.packed_off;
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(blob + mo.srow_off);
        const int8_t* cb      = reinterpret_cast<const int8_t*>(blob + mo.cb_off);
        const float unit      = *reinterpret_cast<const float*>(blob + mo.unit_off);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;

        uint32_t cb_r0, cb_r1, cb_r2, cb_r3, cb_o0, cb_o1, cb_o2, cb_o3;
        load_cb_regs<CODE, MODE>(cb, lane, cb_r0, cb_r1, cb_r2, cb_r3, cb_o0, cb_o1, cb_o2, cb_o3);

        const uint8_t* W = packed + (size_t)strip * (size_t)n_kb * (size_t)kStep;
        const float sr = __half2float(__ushort_as_half(s_row[row])) * unit;

        for (int eb = e0; eb < e1; eb += MAX_NE) {
            const int ne = min(MAX_NE, e1 - eb);
            int rows[MAX_NE];
#pragma unroll
            for (int q = 0; q < MAX_NE; ++q) rows[q] = (q < ne) ? (eb + q - e_base) : (eb - e_base);

            int acc[MAX_NE];
            if constexpr (kStageSmemX) {
                __syncthreads();
                for (int q = 0; q < ne; ++q) stage_x_plain(sm_x + (size_t)q * k_u32, h_q + (size_t)(eb + q - e_base) * K, 1, K);
                __syncthreads();
                int lidx[MAX_NE];
#pragma unroll
                for (int q = 0; q < MAX_NE; ++q) lidx[q] = (q < ne) ? q : 0;
                tvq_grouped_kb_loop<CODE, MODE, MAX_NE>(
                    W, n_kb, k_u32, lane, kl, lr, sm_w[warp],
                    cb_r0, cb_r1, cb_r2, cb_r3, cb_o0, cb_o1, cb_o2, cb_o3,
                    sm_x, lidx, ne, acc);
            } else {
                tvq_grouped_kb_loop<CODE, MODE, MAX_NE>(
                    W, n_kb, k_u32, lane, kl, lr, sm_w[warp],
                    cb_r0, cb_r1, cb_r2, cb_r3, cb_o0, cb_o1, cb_o2, cb_o3,
                    h_u32, rows, ne, acc);
            }

            for (int q = 0; q < ne; ++q) {
                const int sum = warp_sum_strip4(acc[q]);
                if (kl == 0) {
                    const int e = eb + q;
                    out[(size_t)ent_dst[e] * L.n_embd + row] = (float)sum * (sr * h_scales[e - e_base]);
                }
            }
        }
    }
}

// ============================================================================
// 7. Dispatch Helpers
// ============================================================================

template <int CODE, int MODE, bool WRITE_F32>
void launch_strip4_bf(const uint8_t* packed, const uint16_t* s_row, const int8_t* cb, float unit,
                      int N, int K, const int8_t* x_q, const float* x_scales, int B, void* y, cudaStream_t s) {
    constexpr bool kNeedDeint = (MODE == 2) && (CODE == (int)TvqCode::TVQ1p5_2D || CODE == (int)TvqCode::TVQ2);
    const unsigned blocks = (unsigned)(((N / 4) + 1) / 2);  // 2 warps/block -> 2x SM occupancy!
    const size_t smem = kNeedDeint ? ((size_t)B * (size_t)K) : 0u;
    switch (B) {
        case 1: tvq_strip4_kernel<CODE, MODE, 1, WRITE_F32><<<blocks, 64, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 2: tvq_strip4_kernel<CODE, MODE, 2, WRITE_F32><<<blocks, 64, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 3: tvq_strip4_kernel<CODE, MODE, 3, WRITE_F32><<<blocks, 64, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 4: tvq_strip4_kernel<CODE, MODE, 4, WRITE_F32><<<blocks, 64, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 5: tvq_strip4_kernel<CODE, MODE, 5, WRITE_F32><<<blocks, 64, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 6: tvq_strip4_kernel<CODE, MODE, 6, WRITE_F32><<<blocks, 64, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 7: tvq_strip4_kernel<CODE, MODE, 7, WRITE_F32><<<blocks, 64, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 8: tvq_strip4_kernel<CODE, MODE, 8, WRITE_F32><<<blocks, 64, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        default: throw std::invalid_argument("tvq_cuda: B must be 1..8");
    }
}

template <bool USE_SMEM, bool WRITE_F32>
void launch_stvq4d_bf(const uint8_t* packed, const uint16_t* s_row, const int8_t* cb, float unit,
                      int N, int K, const int8_t* x_q, const float* x_scales, int B, void* y, cudaStream_t s) {
    const unsigned blocks = (unsigned)((N + 3) / 4);
    const size_t smem = 256u + (size_t)B * (size_t)K;
    switch (B) {
        case 1: stvq1p75_4d_kernel<USE_SMEM, 1, WRITE_F32><<<blocks, 128, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 2: stvq1p75_4d_kernel<USE_SMEM, 2, WRITE_F32><<<blocks, 128, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 3: stvq1p75_4d_kernel<USE_SMEM, 3, WRITE_F32><<<blocks, 128, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 4: stvq1p75_4d_kernel<USE_SMEM, 4, WRITE_F32><<<blocks, 128, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 5: stvq1p75_4d_kernel<USE_SMEM, 5, WRITE_F32><<<blocks, 128, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 6: stvq1p75_4d_kernel<USE_SMEM, 6, WRITE_F32><<<blocks, 128, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 7: stvq1p75_4d_kernel<USE_SMEM, 7, WRITE_F32><<<blocks, 128, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        case 8: stvq1p75_4d_kernel<USE_SMEM, 8, WRITE_F32><<<blocks, 128, smem, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y); break;
        default: throw std::invalid_argument("tvq_cuda: B must be 1..8");
    }
}

template <bool WRITE_F32>
void dispatch_matvec(TvqCode code, const uint8_t* packed, const uint16_t* s_row, const int8_t* cb, float unit,
                     int N, int K, const int8_t* x_q, const float* x_scales, int B, void* y,
                     cudaStream_t s, TvqCudaMode mode) {
    if (code == TvqCode::STVQ1p75_4D) {
        if (mode == TvqCudaMode::SmemLut) launch_stvq4d_bf<true, WRITE_F32>(packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, s);
        else                              launch_stvq4d_bf<false, WRITE_F32>(packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, s);
        ck(cudaGetLastError(), "stvq1p75_4d");
        return;
    }
    if (code == TvqCode::TVQ2 && mode == TvqCudaMode::TensorCore && B == 8) {
        const unsigned blocks = (unsigned)(((N + 15) / 16 + 3) / 4);
        tvq2_tc_m16n8k32_b8_kernel<WRITE_F32><<<blocks, 128, (size_t)8 * K, s>>>(packed, s_row, cb, unit, N, K, x_q, x_scales, y);
        ck(cudaGetLastError(), "tvq2_tc_m16n8k32");
        return;
    }
    const bool use_prmt = (mode == TvqCudaMode::PrmtDp4a) ||
                          (mode == TvqCudaMode::Auto && (code == TvqCode::TVQ1p5_2D || code == TvqCode::TVQ2 || code == TvqCode::TVQ4));
    switch (code) {
        case TvqCode::TVQ1p5_2D:
            if (use_prmt) launch_strip4_bf<(int)TvqCode::TVQ1p5_2D, 2, WRITE_F32>(packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, s);
            else          launch_strip4_bf<(int)TvqCode::TVQ1p5_2D, 1, WRITE_F32>(packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, s);
            break;
        case TvqCode::TVQ2:
            if (use_prmt) launch_strip4_bf<(int)TvqCode::TVQ2, 2, WRITE_F32>(packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, s);
            else          launch_strip4_bf<(int)TvqCode::TVQ2, 1, WRITE_F32>(packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, s);
            break;
        case TvqCode::TVQ2p5:
            launch_strip4_bf<(int)TvqCode::TVQ2p5, 1, WRITE_F32>(packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, s);
            break;
        case TvqCode::TVQ3:
            launch_strip4_bf<(int)TvqCode::TVQ3, 1, WRITE_F32>(packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, s);
            break;
        case TvqCode::TVQ4:
            if (use_prmt) launch_strip4_bf<(int)TvqCode::TVQ4, 2, WRITE_F32>(packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, s);
            else          launch_strip4_bf<(int)TvqCode::TVQ4, 1, WRITE_F32>(packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, s);
            break;
        default: throw std::invalid_argument("tvq_cuda: unsupported TvqCode");
    }
    ck(cudaGetLastError(), "tvq_strip4");
}

template <int CODE, int MODE>
void launch_grouped_gu_t(const TarkhExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_tok, int cap_groups, int ne_tile,
                         const int8_t* x_q, const float* x_scales, float* gate, float* up, cudaStream_t s) {
    constexpr bool kStageSmemX = (CODE == (int)TvqCode::TVQ2p5 || CODE == (int)TvqCode::TVQ3);
    const dim3 grid((unsigned)(((2 * (L.n_ff / 4)) + 3) / 4), (unsigned)cap_groups);
    auto sm = [&](int m) -> size_t { return kStageSmemX ? ((size_t)m * L.n_embd) : 0u; };
    if (ne_tile <= 1)      tarkh_grouped_gu_kernel<CODE, MODE, 1><<<grid, 128, sm(1), s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q, x_scales, L, gate, up);
    else if (ne_tile == 2) tarkh_grouped_gu_kernel<CODE, MODE, 2><<<grid, 128, sm(2), s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q, x_scales, L, gate, up);
    else if (ne_tile == 3) tarkh_grouped_gu_kernel<CODE, MODE, 3><<<grid, 128, sm(3), s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q, x_scales, L, gate, up);
    else if (ne_tile == 4) tarkh_grouped_gu_kernel<CODE, MODE, 4><<<grid, 128, sm(4), s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q, x_scales, L, gate, up);
    else                   tarkh_grouped_gu_kernel<CODE, MODE, 8><<<grid, 128, sm(8), s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q, x_scales, L, gate, up);
}

template <int CODE, int MODE>
void launch_grouped_down_t(const TarkhExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, int cap_groups, int ne_tile,
                           const int8_t* h_q, const float* h_scales, float* out, cudaStream_t s) {
    constexpr bool kStageSmemX = (CODE == (int)TvqCode::TVQ2p5 || CODE == (int)TvqCode::TVQ3);
    const dim3 grid((unsigned)(((L.n_embd / 4) + 3) / 4), (unsigned)cap_groups);
    auto sm = [&](int m) -> size_t { return kStageSmemX ? ((size_t)m * L.n_ff) : 0u; };
    if (ne_tile <= 1)      tarkh_grouped_down_kernel<CODE, MODE, 1><<<grid, 128, sm(1), s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_q, h_scales, L, out);
    else if (ne_tile == 2) tarkh_grouped_down_kernel<CODE, MODE, 2><<<grid, 128, sm(2), s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_q, h_scales, L, out);
    else if (ne_tile == 3) tarkh_grouped_down_kernel<CODE, MODE, 3><<<grid, 128, sm(3), s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_q, h_scales, L, out);
    else if (ne_tile == 4) tarkh_grouped_down_kernel<CODE, MODE, 4><<<grid, 128, sm(4), s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_q, h_scales, L, out);
    else                   tarkh_grouped_down_kernel<CODE, MODE, 8><<<grid, 128, sm(8), s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_q, h_scales, L, out);
}

}  // namespace

void tvq_cuda_quant_a8(const float* x, int B, int K, bool deinterleave_2d,
                       int8_t* q_out, float* scales_out, cudaStream_t stream,
                       const TarkhRhtView* rht_dev) {
    if (B <= 0 || K <= 0) return;
    if (rht_dev && rht_dev->active()) {
        if (rht_dev->rot_block != 256 || (K & 255) != 0)
            throw std::invalid_argument("tvq_cuda_quant_a8: RHT requires rot_block=256 and K % 256 == 0");
        const size_t smem = (size_t)(256 + K) * sizeof(float);
        quant_a8_rht_kernel<<<B, 256, smem, stream>>>(x, K, deinterleave_2d, rht_dev->perm, rht_dev->signs, q_out, scales_out);
        ck(cudaGetLastError(), "quant_a8_rht");
    } else {
        quant_a8_kernel<<<B, 256, 0, stream>>>(x, K, deinterleave_2d, q_out, scales_out);
        ck(cudaGetLastError(), "quant_a8");
    }
}

void tvq_cuda_matvec(TvqCode code, const uint8_t* packed, const uint16_t* s_row, const int8_t* cb, float unit,
                     int N, int K, const int8_t* x_q, const float* x_scales, int B, float* y,
                     cudaStream_t stream, TvqCudaMode mode) {
    dispatch_matvec<true>(code, packed, s_row, cb, unit, N, K, x_q, x_scales, B, y, stream, mode);
}

void tvq_cuda_matvec_i32(TvqCode code, const uint8_t* packed, const int8_t* cb,
                         int N, int K, const int8_t* x_q, int B, int32_t* y_i32,
                         cudaStream_t stream, TvqCudaMode mode) {
    dispatch_matvec<false>(code, packed, nullptr, cb, 1.0f, N, K, x_q, nullptr, B, y_i32, stream, mode);
}

size_t tarkh_expert_scratch_bytes(int cap_entries, int n_ff) noexcept {
    const size_t gate_b = align256((size_t)cap_entries * n_ff * sizeof(float));
    const size_t up_b   = align256((size_t)cap_entries * n_ff * sizeof(float));
    const size_t hq_b   = align256((size_t)cap_entries * n_ff);
    const size_t hs_b   = align256((size_t)cap_entries * sizeof(float));
    return gate_b + up_b + hq_b + hs_b;
}

void tarkh_expert_grouped_cuda(const TarkhExpertLayout& L,
                               const unsigned long long* grp_ptr,
                               const int32_t* grp_start,
                               const int32_t* n_groups,
                               const int32_t* ent_dst,
                               const int32_t* ent_tok,
                               int cap_groups, int cap_entries,
                               const int8_t* x_q, const float* x_scales,
                               void* scratch, float* out,
                               float clamp, cudaStream_t stream,
                               TvqCudaMode mode,
                               bool x_is_deinterleaved,
                               const TarkhRhtView* rht_mid_dev) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    uint8_t* sc = static_cast<uint8_t*>(scratch);
    const size_t gate_b = align256((size_t)cap_entries * L.n_ff * sizeof(float));
    const size_t up_b   = align256((size_t)cap_entries * L.n_ff * sizeof(float));
    const size_t hq_b   = align256((size_t)cap_entries * L.n_ff);
    float* gate_buf = reinterpret_cast<float*>(sc);
    float* up_buf   = reinterpret_cast<float*>(sc + gate_b);
    int8_t* hq_buf  = reinterpret_cast<int8_t*>(sc + gate_b + up_b);
    float* hs_buf   = reinterpret_cast<float*>(sc + gate_b + up_b + hq_b);

    const int ne_tile = std::max(1, std::min(8, (cap_entries + cap_groups - 1) / cap_groups));
    // Use PRMT for gate/up when x_q is pre-deinterleaved (0 smem!); fall back seamlessly to SHFL-DP4A if plain!
    const bool want_prmt_gu = (mode == TvqCudaMode::PrmtDp4a) ||
                              (mode == TvqCudaMode::Auto && (L.gu_code == TvqCode::TVQ1p5_2D || L.gu_code == TvqCode::TVQ2 || L.gu_code == TvqCode::TVQ4));
    const bool use_prmt_gu = want_prmt_gu && (L.gu_code == TvqCode::TVQ4 || x_is_deinterleaved);
    const bool use_prmt_d  = (mode == TvqCudaMode::PrmtDp4a) ||
                             (mode == TvqCudaMode::Auto && (L.d_code == TvqCode::TVQ1p5_2D || L.d_code == TvqCode::TVQ2 || L.d_code == TvqCode::TVQ4));
    const bool deint_down  = use_prmt_d && (L.d_code == TvqCode::TVQ1p5_2D || L.d_code == TvqCode::TVQ2);

    switch (L.gu_code) {
        case TvqCode::TVQ1p5_2D:
            if (use_prmt_gu) launch_grouped_gu_t<(int)TvqCode::TVQ1p5_2D, 2>(L, grp_ptr, grp_start, n_groups, ent_tok, cap_groups, ne_tile, x_q, x_scales, gate_buf, up_buf, stream);
            else             launch_grouped_gu_t<(int)TvqCode::TVQ1p5_2D, 1>(L, grp_ptr, grp_start, n_groups, ent_tok, cap_groups, ne_tile, x_q, x_scales, gate_buf, up_buf, stream);
            break;
        case TvqCode::TVQ2:
            if (use_prmt_gu) launch_grouped_gu_t<(int)TvqCode::TVQ2, 2>(L, grp_ptr, grp_start, n_groups, ent_tok, cap_groups, ne_tile, x_q, x_scales, gate_buf, up_buf, stream);
            else             launch_grouped_gu_t<(int)TvqCode::TVQ2, 1>(L, grp_ptr, grp_start, n_groups, ent_tok, cap_groups, ne_tile, x_q, x_scales, gate_buf, up_buf, stream);
            break;
        case TvqCode::TVQ2p5:
            launch_grouped_gu_t<(int)TvqCode::TVQ2p5, 1>(L, grp_ptr, grp_start, n_groups, ent_tok, cap_groups, ne_tile, x_q, x_scales, gate_buf, up_buf, stream);
            break;
        case TvqCode::TVQ3:
            launch_grouped_gu_t<(int)TvqCode::TVQ3, 1>(L, grp_ptr, grp_start, n_groups, ent_tok, cap_groups, ne_tile, x_q, x_scales, gate_buf, up_buf, stream);
            break;
        case TvqCode::TVQ4:
            launch_grouped_gu_t<(int)TvqCode::TVQ4, 2>(L, grp_ptr, grp_start, n_groups, ent_tok, cap_groups, ne_tile, x_q, x_scales, gate_buf, up_buf, stream);
            break;
        default: throw std::invalid_argument("tarkh_expert_grouped_cuda: unsupported gu_code");
    }
    ck(cudaGetLastError(), "tarkh_grouped_gu");

    if (rht_mid_dev && rht_mid_dev->active()) {
        if (rht_mid_dev->rot_block != 256 || (L.n_ff & 255) != 0)
            throw std::invalid_argument("tarkh_expert_grouped_cuda: RHT requires rot_block=256 and n_ff % 256 == 0");
        const size_t smem = (size_t)(256 + 2 * L.n_ff) * sizeof(float);
        tarkh_swiglu_quant_rht_kernel<<<cap_entries, 256, smem, stream>>>(
            gate_buf, up_buf, grp_start, n_groups, L.n_ff, clamp, deint_down, rht_mid_dev->perm, rht_mid_dev->signs, hq_buf, hs_buf);
        ck(cudaGetLastError(), "tarkh_swiglu_quant_rht");
    } else {
        tarkh_swiglu_quant_kernel<<<cap_entries, 256, (size_t)L.n_ff * sizeof(float), stream>>>(
            gate_buf, up_buf, grp_start, n_groups, L.n_ff, clamp, deint_down, hq_buf, hs_buf);
        ck(cudaGetLastError(), "tarkh_swiglu_quant");
    }

    switch (L.d_code) {
        case TvqCode::TVQ1p5_2D:
            if (use_prmt_d) launch_grouped_down_t<(int)TvqCode::TVQ1p5_2D, 2>(L, grp_ptr, grp_start, n_groups, ent_dst, cap_groups, ne_tile, hq_buf, hs_buf, out, stream);
            else            launch_grouped_down_t<(int)TvqCode::TVQ1p5_2D, 1>(L, grp_ptr, grp_start, n_groups, ent_dst, cap_groups, ne_tile, hq_buf, hs_buf, out, stream);
            break;
        case TvqCode::TVQ2:
            if (use_prmt_d) launch_grouped_down_t<(int)TvqCode::TVQ2, 2>(L, grp_ptr, grp_start, n_groups, ent_dst, cap_groups, ne_tile, hq_buf, hs_buf, out, stream);
            else            launch_grouped_down_t<(int)TvqCode::TVQ2, 1>(L, grp_ptr, grp_start, n_groups, ent_dst, cap_groups, ne_tile, hq_buf, hs_buf, out, stream);
            break;
        case TvqCode::TVQ2p5:
            launch_grouped_down_t<(int)TvqCode::TVQ2p5, 1>(L, grp_ptr, grp_start, n_groups, ent_dst, cap_groups, ne_tile, hq_buf, hs_buf, out, stream);
            break;
        case TvqCode::TVQ3:
            launch_grouped_down_t<(int)TvqCode::TVQ3, 1>(L, grp_ptr, grp_start, n_groups, ent_dst, cap_groups, ne_tile, hq_buf, hs_buf, out, stream);
            break;
        case TvqCode::TVQ4:
            launch_grouped_down_t<(int)TvqCode::TVQ4, 2>(L, grp_ptr, grp_start, n_groups, ent_dst, cap_groups, ne_tile, hq_buf, hs_buf, out, stream);
            break;
        default: throw std::invalid_argument("tarkh_expert_grouped_cuda: unsupported d_code");
    }
    ck(cudaGetLastError(), "tarkh_grouped_down");
}

}  // namespace kurhah::tarkh
