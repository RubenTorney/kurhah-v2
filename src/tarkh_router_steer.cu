// SPDX-License-Identifier: Apache-2.0
// TARKH001 Tail-Locked Router Steering CUDA Kernel for Kurhah DeepSeek-V4.1 (`sqrt-softplus` top-6).
#include "tarkh_router_steer.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace kurhah::ds {

namespace {

static constexpr uint64_t kSteerColdBase = 0xFFFFFFFF00000000ull;

__device__ __forceinline__ bool steer_is_vram_resident(int32_t e,
                                                       const int32_t* res,
                                                       const unsigned long long* slot_off,
                                                       const uint8_t* cb,
                                                       const uint8_t* lo,
                                                       const uint8_t* hi) {
    const unsigned long long off = slot_off[res[e]];
    const uint64_t addr = (uint64_t)(uintptr_t)cb + (uint64_t)off;
    // VRAM resident iff NOT inside pinned host arena [lo, hi) AND NOT a cold NVMe sentinel >= kColdBase!
    if (addr >= kSteerColdBase) return false;
    const uint8_t* p = reinterpret_cast<const uint8_t*>((uintptr_t)addr);
    return !(p >= lo && p < hi);
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__global__ void ds_router_steer_kernel(const float* __restrict__ logits,
                                       const float* __restrict__ bias,
                                       int NE, int K, int pin_top_p,
                                       float ent_lo, float ent_hi,
                                       float weights_scale, int weights_norm,
                                       int32_t* __restrict__ ids,
                                       float* __restrict__ w,
                                       const int32_t* __restrict__ res,
                                       const unsigned long long* __restrict__ slot_off,
                                       const uint8_t* cb,
                                       const uint8_t* lo,
                                       const uint8_t* hi,
                                       const float* __restrict__ d_alpha_ptr) {
    // Fast exit: 0-ULP no-op when alpha <= 0 (e.g. prompt, exact-first tokens, or early layers)
    const float alpha = *d_alpha_ptr;
    if (alpha <= 0.0f) return;

    __shared__ float s_prob[512];
    __shared__ float s_sel[512];
    __shared__ float s_red_v[16];
    __shared__ int   s_red_i[16];
    __shared__ float s_max_x;
    __shared__ float s_eff_alpha;
    __shared__ int32_t s_chosen[16];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    // 1. Compute exact DeepSeek-V4.1 sqrt(softplus(logit)) probabilities, selection scores, and max(logit)
    float local_max = -3.0e38f;
    for (int e = tid; e < NE; e += blockDim.x) {
        const float x = logits[(size_t)t * NE + e];
        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
        const float pr = sqrtf(sp);
        s_prob[e] = pr;
        s_sel[e] = pr + bias[e];
        local_max = fmaxf(local_max, x);
    }
    for (int e = NE + tid; e < 512; e += blockDim.x) {
        s_prob[e] = 0.0f;
        s_sel[e] = -3.0e38f;
    }

    local_max = warp_max_f(local_max);
    if (lane == 0) s_red_v[wp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float mx = s_red_v[0];
        for (int q = 1; q < n_warps; ++q) mx = fmaxf(mx, s_red_v[q]);
        s_max_x = mx;
    }
    __syncthreads();

    // 2. Compute normalized Shannon entropy H_norm over softmax(logits) (NOT flat sqrt-softplus!)
    //    so sharp tokens (code/math/identifiers) reliably get H_norm < ent_lo -> 100% EXACT!
    const float max_x = s_max_x;
    float local_ex = 0.0f;
    float local_xex = 0.0f;
    float local_mean = 0.0f;
    for (int e = tid; e < NE; e += blockDim.x) {
        const float dx = logits[(size_t)t * NE + e] - max_x;
        const float ex = expf(fmaxf(dx, -60.0f));
        local_ex += ex;
        local_xex += ex * dx;
        local_mean += s_sel[e];
    }
    local_ex = warp_sum_f(local_ex);
    local_xex = warp_sum_f(local_xex);
    local_mean = warp_sum_f(local_mean);
    if (lane == 0) {
        s_red_v[wp] = local_ex;
        s_red_i[wp] = __float_as_int(local_xex);
    }
    __syncthreads();
    // Reduce mean into a second shared pass via s_sum_ex scratch
    float H_val = 0.0f;
    if (tid == 0) {
        float sum_ex = 0.0f, sum_xex = 0.0f;
        for (int q = 0; q < n_warps; ++q) {
            sum_ex += s_red_v[q];
            sum_xex += __int_as_float(s_red_i[q]);
        }
        sum_ex = fmaxf(sum_ex, 1e-12f);
        // Shannon entropy of softmax(dx): H = log(sum_ex) - sum(ex * dx) / sum_ex
        H_val = logf(sum_ex) - (sum_xex / sum_ex);
        const float H_norm = fmaxf(0.0f, fminf(1.0f, H_val / logf((float)NE)));
        const float gate = (ent_hi > ent_lo)
                               ? fmaxf(0.0f, fminf(1.0f, (H_norm - ent_lo) / (ent_hi - ent_lo)))
                               : ((H_norm >= ent_lo) ? 1.0f : 0.0f);
        s_eff_alpha = alpha * gate;
    }
    __syncthreads();

    // If sharp/low-entropy token (eff_alpha == 0): leave ds_router's exact output 0-ULP untouched!
    if (s_eff_alpha <= 1e-7f) return;

    if (lane == 0) s_red_v[wp] = local_mean;
    __syncthreads();
    if (tid == 0) {
        float msum = 0.0f;
        for (int q = 0; q < n_warps; ++q) msum += s_red_v[q];
        s_red_v[0] = msum / (float)NE;
    }
    __syncthreads();
    const float sel_mean = s_red_v[0];
    float local_var = 0.0f;
    for (int e = tid; e < NE; e += blockDim.x) {
        const float d = s_sel[e] - sel_mean;
        local_var += d * d;
    }
    local_var = warp_sum_f(local_var);
    if (lane == 0) s_red_v[wp] = local_var;
    __syncthreads();
    if (tid == 0) {
        float vsum = 0.0f;
        for (int q = 0; q < n_warps; ++q) vsum += s_red_v[q];
        const float sel_std = sqrtf(fmaxf(vsum / (float)NE, 1e-8f));
        s_red_v[0] = s_eff_alpha * sel_std;  // scale-invariant boost delta
    }
    __syncthreads();
    const float boost = s_red_v[0];

    // 3. Pass 0..pin_top_p-1: Lock true Top-P experts strictly untouched (identical to ds_router!)
    //    First mask out the already-locked top-P ids written by ds_router (guaranteed exact top-P).
    const int P = (pin_top_p < 0) ? 0 : ((pin_top_p > K) ? K : pin_top_p);
    if (tid == 0) {
        for (int s = 0; s < P; ++s) {
            const int32_t eid = ids[t * K + s];
            s_chosen[s] = eid;
            if (eid >= 0 && eid < NE) s_sel[eid] = -3.0e38f;
        }
    }
    __syncthreads();

    // 4. Add `+boost` ONLY to VRAM-resident experts for the tail slots [P .. K-1]
    for (int e = tid; e < NE; e += blockDim.x) {
        if (s_sel[e] > -1.0e30f && steer_is_vram_resident(e, res, slot_off, cb, lo, hi)) {
            s_sel[e] += boost;
        }
    }
    __syncthreads();

    // 5. Select remaining K - P tail slots from boosted selection scores
    for (int s = P; s < K; ++s) {
        float bv = -3.0e38f;
        int bi = 0x7fffffff;
        for (int e = tid; e < NE; e += blockDim.x) {
            const float v = s_sel[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_red_v[wp] = bv;
            s_red_i[wp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float v = s_red_v[0];
            int i = s_red_i[0];
            for (int q = 1; q < n_warps; ++q) {
                if (s_red_v[q] > v || (s_red_v[q] == v && s_red_i[q] < i)) {
                    v = s_red_v[q];
                    i = s_red_i[q];
                }
            }
            s_chosen[s] = i;
            if (i >= 0 && i < NE) s_sel[i] = -3.0e38f;
        }
        __syncthreads();
    }

    // 6. Assign TRUE UNBIASED `s_prob[e]` weights (zero boost distortion!), normalized by weights_scale (1.5)
    if (tid == 0) {
        bool changed = false;
        for (int s = P; s < K; ++s) {
            if (s_chosen[s] != ids[t * K + s]) {
                changed = true;
                break;
            }
        }
        if (changed) {
            float tot = 0.0f;
            for (int s = 0; s < K; ++s) tot += s_prob[s_chosen[s]];
            const float scale = weights_norm ? (weights_scale / fmaxf(tot, 1e-12f)) : weights_scale;
            for (int s = 0; s < K; ++s) {
                ids[t * K + s] = s_chosen[s];
                w[t * K + s] = s_prob[s_chosen[s]] * scale;
            }
        }
    }
}

}  // namespace

void ds_router_steer(const float* logits, const float* bias,
                     const DsRouterSteerParams& params, int T,
                     int32_t* ids, float* w,
                     const int32_t* res, const unsigned long long* slot_off,
                     const uint8_t* cache_base, const uint8_t* arena_lo, const uint8_t* arena_hi,
                     const float* d_alpha_ptr, cudaStream_t stream) {
    if (params.n_expert > 512) throw std::runtime_error("ds_router_steer: n_expert > 512");
    if (params.k > 16) throw std::runtime_error("ds_router_steer: k > 16");
    if (T <= 0) return;
    ds_router_steer_kernel<<<T, 256, 0, stream>>>(
        logits, bias, params.n_expert, params.k, params.pin_top_p,
        params.ent_lo, params.ent_hi, params.weights_scale, params.weights_norm ? 1 : 0,
        ids, w, res, slot_off, cache_base, arena_lo, arena_hi, d_alpha_ptr);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds_router_steer: ") + cudaGetErrorString(e));
}

}  // namespace kurhah::ds
