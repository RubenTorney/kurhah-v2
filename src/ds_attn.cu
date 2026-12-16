// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// DeepSeek-V4.1-Flash compressed sparse attention kernels, see ds_attn.h. Kurhah's own code, no vendored arithmetic.
// The formulas follow llama.cpp #30817 (b72050d) deepseek41.cpp / llama-kv-cache-dsv4.cpp and the ggml ops they use
// (named per function below); the operation order is Kurhah's and fixed. Built without fast-math (accurate expf,
// rsqrtf, powf, cosf/sinf), so every row is a deterministic function of its inputs.
//
// Reuse from the GLM kernels (glm_mla.cu / glm_indexer.cu, Kurhah's own): the fixed-order block sums, the
// eight-key reduce-scatter of the score dots, the split-K weighted sum with an ordered reduction, the one-thread-per-key
// indexer scoring and the radix select. New here: device-pointer positions (graph capture), per-row partitioning that
// does not depend on T, ordered [above-cut | ties] gather (no atomics in the output order), candidate blocks.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <stdexcept>

#include "ds_attn.h"
#include "ds_di.cuh"
#include "sm75_paths.h"

namespace kurhah::ds {
// KURHAH_DS_ATT_PROF: the prompt path's attention phases (indexer scores, selection, attention, before), host ms
double att_prof_ms[4] = {};
namespace {

__device__ __forceinline__ float warp_sum(float x) {   // xor butterfly: every lane ends with the same bits
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}
// Block-wide sum in a fixed order (warp trees, then the warp partials in ascending order); every thread gets it.
__device__ __forceinline__ float block_sum(float v, float* sm) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += sm[i];
    return r;
}
__device__ __forceinline__ float block_max(float v, float* sm) {
    v = warp_max(v);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[w] = v;
    __syncthreads();
    float r = sm[0];
    for (int i = 1; i < nw; ++i) r = fmaxf(r, sm[i]);
    return r;
}

// ggml-cuda rope.cu rope_yarn / rope_norm: theta = pos * powf(theta_scale, iw / 2), YaRN ramp on iw, mscale.
__device__ __forceinline__ void rope_cs(const Rope& r, int pos, int iw, float& c, float& s) {
    const float theta_extrap = (float)pos * powf(r.theta_scale, iw / 2.0f);
    const float theta_interp = r.freq_scale * theta_extrap;
    float theta = theta_interp;
    float mscale = r.attn_factor;
    if (r.ext_factor != 0.0f) {
        const float y = (iw / 2 - r.corr0) / fmaxf(0.001f, r.corr1 - r.corr0);
        const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * r.ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / r.freq_scale);
    }
    c = cosf(theta) * mscale;
    s = sinf(theta) * mscale;
}
// element i of a vector whose last n_rot dims (from off = len - n_rot) are rotated by NORM pairs; v in shared memory
__device__ __forceinline__ float rope_elem(const float* v, int i, int off, const Rope& r, int pos, bool forward) {
    if (i < off) return v[i];
    const int b = off + ((i - off) & ~1), iw = b - off;
    float c, s;
    rope_cs(r, pos, iw, c, s);
    if (!forward) s = -s;
    const float x0 = v[b], x1 = v[b + 1];
    return (i == b) ? x0 * c - x1 * s : x0 * s + x1 * c;
}

// radix order of a float (ggml-cuda top-k.cu top_k_float_to_ordered): larger key = larger value, -0 below +0
__device__ __forceinline__ uint32_t ord_key(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = (uint32_t)(-(int32_t)(bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

// ---------------------------------------------------------------------------------------------------------- norms, rope
__global__ void __launch_bounds__(256) rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                      float* __restrict__ y, int n, float eps) {
    __shared__ float sm[8];
    const int t = blockIdx.x;
    const float* xr = x + (size_t)t * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss = fmaf(xr[i], xr[i], ss);
    ss = block_sum(ss, sm);
    const float scale = rsqrtf(ss / (float)n + eps);   // ggml rms_norm: scale = rsqrt(mean + eps)
    for (int i = threadIdx.x; i < n; i += 256) y[(size_t)t * n + i] = __fmul_rn(__fmul_rn(xr[i], scale), w[i]);
}

// one thread per rotated pair; grid (n_vec, T)
__global__ void rope_rows_kernel(float* x, int n_vec, int vec_len, int n_rot, Rope r, const int32_t* __restrict__ d_pos0) {
    const int t = blockIdx.y, v = blockIdx.x, i = threadIdx.x;
    const int pos = *d_pos0 + t;
    float* row = x + ((size_t)t * n_vec + v) * vec_len + (vec_len - n_rot);
    float c, s;
    rope_cs(r, pos, 2 * i, c, s);
    const float x0 = row[2 * i], x1 = row[2 * i + 1];
    row[2 * i] = x0 * c - x1 * s;
    row[2 * i + 1] = x0 * s + x1 * c;
}

// one block of D threads per row
template <int D>
__global__ void __launch_bounds__(D) kv_append_kernel(const float* __restrict__ kv_raw, const float* __restrict__ nw, float eps,
                                                      int n_rot, Rope r, __half* cur, __half* ring, bool write_ring,
                                                      const int32_t* __restrict__ d_pos0) {
    __shared__ float sm[32];
    __shared__ float y[D];
    const int t = blockIdx.x, c = threadIdx.x, pos = *d_pos0 + t;
    const float x = kv_raw[(size_t)t * D + c];
    const float ss = block_sum(x * x, sm);
    const float scale = rsqrtf(ss / (float)D + eps);
    y[c] = __fmul_rn(__fmul_rn(x, scale), nw[c]);
    __syncthreads();
    const __half h = __float2half(rope_elem(y, c, D - n_rot, r, pos, true));
    cur[(size_t)t * D + c] = h;
    if (write_ring) ring[(size_t)(pos & (kRing - 1)) * D + c] = h;
}

template <int D>
__global__ void __launch_bounds__(D) ring_commit_kernel(const __half* __restrict__ cur, __half* ring, int n_rows,
                                                        const int32_t* __restrict__ d_pos0) {
    const int t = blockIdx.x, pos = *d_pos0 + t;
    if (n_rows - 1 - t >= kRing) return;
    ring[(size_t)(pos & (kRing - 1)) * D + threadIdx.x] = cur[(size_t)t * D + threadIdx.x];
}

// ---------------------------------------------------------------------------------------------------------- compressor
// llama.cpp deepseek41.cpp build_attention41 (state_kv / state_score, soft_max over the ratio rows per channel,
// sum_rows, rms_norm * comp_norm, indexer.attn_k, rms_norm * k_norm, rope at the group's first position, [comp | ik]).
template <int D>
__global__ void __launch_bounds__(D) compress_kernel(const float* __restrict__ kv_raw, const float* __restrict__ gate_raw,
                                                     const float* __restrict__ st_kv, const float* __restrict__ st_gate,
                                                     int ratio, const float* __restrict__ cnw,
                                                     const __nv_bfloat16* __restrict__ wk, const float* __restrict__ knw,
                                                     float eps, int n_rot, Rope r, __half* rows, bool partial,
                                                     int n_rows, float* __restrict__ dbg,
                                                     const int32_t* __restrict__ d_pos0, uint8_t* __restrict__ rowsb,
                                                     bool di) {
    __shared__ float sm[32];
    __shared__ float y[D];
    __shared__ float ik[kIdxDim];
    __shared__ float yr[D];        // DI mode: the roped main row and index key, quantized below
    __shared__ float ikr[kIdxDim];
    __shared__ float ikn[kIdxDim];
    const int t = blockIdx.x, c = threadIdx.x;
    const int p0 = *d_pos0, p = p0 + t;
    // a closing row writes its group; the last row of the call also rebuilds the row of its group in progress (masked
    // until complete: n_visible counts complete groups only), as llama.cpp does token by token
    const bool closes = (p + 1) % ratio == 0;
    if (!closes && !(partial && t == n_rows - 1)) return;
    const int x0 = p - p % ratio;   // the group's first position
    float comp;
    if (ratio == 1 || !closes) {
        // soft_max of one value is exactly 1 (v * 1 = v); llama.cpp's in-progress row softmaxes [g, g] = 0.5, 0.5 and
        // 0.5 v + 0.5 v = v as well (ratio 2: the group in progress has exactly one token)
        comp = kv_raw[(size_t)t * D + c];
    } else {
        float v[2], g[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int x = x0 + j;
            if (x >= p0) {
                v[j] = kv_raw[(size_t)(x - p0) * D + c];
                g[j] = gate_raw[(size_t)(x - p0) * D + c];
            } else {
                v[j] = st_kv[(size_t)(x & (kStateSlots - 1)) * D + c];
                g[j] = st_gate[(size_t)(x & (kStateSlots - 1)) * D + c];
            }
        }
        // ggml soft_max: max, exp(x - max), sum, multiply by 1 / sum
        const float m = fmaxf(g[0], g[1]);
        const float e0 = expf(g[0] - m), e1 = expf(g[1] - m);
        const float inv = 1.0f / (e0 + e1);
        comp = __fadd_rn(__fmul_rn(v[0], __fmul_rn(e0, inv)), __fmul_rn(v[1], __fmul_rn(e1, inv)));
    }
    const float ss = block_sum(comp * comp, sm);
    const float scale = rsqrtf(ss / (float)D + eps);
    y[c] = __fmul_rn(__fmul_rn(comp, scale), cnw[c]);
    if (dbg) dbg[(size_t)t * D + c] = y[c];
    __syncthreads();
    // ik[o] = sum_i wk[o][i] y[i]: one warp per output, 8 consecutive values per lane and step (16-byte loads), fma
    // chain in index order per lane, xor tree
    const int warp = c >> 5, lane = c & 31, nwarp = D / 32;
    for (int o = warp; o < kIdxDim; o += nwarp) {
        const uint4* wr = reinterpret_cast<const uint4*>(wk + (size_t)o * D);
        float acc = 0.f;
#pragma unroll
        for (int i = lane; i < D / 8; i += 32) {
            const uint4 u = wr[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float2 f = __bfloat1622float2(b2[m]);
                acc = fmaf(f.x, y[8 * i + 2 * m], acc);
                acc = fmaf(f.y, y[8 * i + 2 * m + 1], acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) ik[o] = acc;
    }
    __syncthreads();
    float sk = 0.f;
    for (int i = c; i < kIdxDim; i += D) sk = fmaf(ik[i], ik[i], sk);
    sk = block_sum(sk, sm);
    const float kscale = rsqrtf(sk / (float)kIdxDim + eps);
    for (int i = c; i < kIdxDim; i += D) ikn[i] = __fmul_rn(__fmul_rn(ik[i], kscale), knw[i]);
    __syncthreads();
    if (!di) {
        __half* row = rows + (size_t)(p / ratio) * (D + kIdxDim);
        row[c] = __float2half(rope_elem(y, c, D - n_rot, r, x0, true));
        for (int i = c; i < kIdxDim; i += D) row[D + i] = __float2half(rope_elem(ikn, i, kIdxDim - n_rot, r, x0, true));
        return;
    }
    // DeepInfer mode: main row E2M1 x E4M3/16 (288 B at D = 512), index key E2M1 x UE8M0/32 (68 B), from the F32 values
    yr[c] = rope_elem(y, c, D - n_rot, r, x0, true);
    for (int i = c; i < kIdxDim; i += D) ikr[i] = rope_elem(ikn, i, kIdxDim - n_rot, r, x0, true);
    __syncthreads();
    uint8_t* row = rowsb + (size_t)(p / ratio) * comp_row_bytes_dev(D);
    if (c < D / 16) {
        float v[16], a = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) { v[j] = yr[16 * c + j]; a = fmaxf(a, fabsf(v[j])); }
        const float sf = e4m3_scale_fp4(a);
#pragma unroll
        for (int j = 0; j < 8; ++j) row[8 * c + j] = (uint8_t) (e2m1_encode(v[2 * j] / sf) | (e2m1_encode(v[2 * j + 1] / sf) << 4));
        row[D / 2 + c] = e4m3_encode(sf);
    }
    if (c < kIdxDim / 32) {
        float v[32], a = 0.f;
#pragma unroll
        for (int j = 0; j < 32; ++j) { v[j] = ikr[32 * c + j]; a = fmaxf(a, fabsf(v[j])); }
        const int e = ue8m0_exp_ceil(a / 6.0f);
        const float sf = ldexpf(1.0f, e);
        uint8_t* ikb = row + D / 2 + D / 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) ikb[16 * c + j] = (uint8_t) (e2m1_encode(v[2 * j] / sf) | (e2m1_encode(v[2 * j + 1] / sf) << 4));
        ikb[64 + c] = ue8m0_byte(e);
    }
}

template <int D>
__global__ void __launch_bounds__(D) state_persist_kernel(const float* __restrict__ kv_raw, const float* __restrict__ gate_raw,
                                                          float* st_kv, float* st_gate, int n_rows,
                                                          const int32_t* __restrict__ d_pos0) {
    const int t = blockIdx.x, c = threadIdx.x, p = *d_pos0 + t;
    if (n_rows - 1 - t >= kStateSlots) return;
    st_kv[(size_t)(p & (kStateSlots - 1)) * D + c] = kv_raw[(size_t)t * D + c];
    st_gate[(size_t)(p & (kStateSlots - 1)) * D + c] = gate_raw[(size_t)t * D + c];
}

// ---------------------------------------------------------------------------------------------------------- indexer
// ggml lightning_indexer: score = sum_h relu(q_h . k) * w_h (+ mask 0). Block = 4 warps x 32 lanes: lane = compressed
// row (its 128 key values in registers), warp = a group of IH/4 heads; the queries are broadcast from shared memory.
// Per head dot = 8 chains of 16 fma summed in order (the order of the fused CUDA kernel's 8 warp partials); the terms
// relu(dot) * w go through shared memory and warp 0 adds them in ascending head order. Grid-stride over the rows.
constexpr int kIdxThreads = 128;
template <int IH>
__global__ void __launch_bounds__(kIdxThreads) idx_score_kernel(const float* __restrict__ iq, const float* __restrict__ w_raw,
                                                                float w_scale, bool round_q, const __half* __restrict__ rows,
                                                                int row_stride, int key_off, int ratio,
                                                                const uint8_t* __restrict__ flag, int flag_stride, int bs,
                                                                const int32_t* __restrict__ d_pos0, float* __restrict__ scores,
                                                                int score_stride, int skip_le, bool di) {
    constexpr int HPG = IH / 4;   // heads per warp
    constexpr int E = HPG < 4 ? HPG : 4;   // heads interleaved per pass
    __shared__ __align__(16) float sq[IH * kIdxDim];
    __shared__ float sw[IH];
    __shared__ float st[IH][32];
    const int t = blockIdx.y, p = *d_pos0 + t, nv = (p + 1) / ratio;
    if ((int)blockIdx.x * 32 >= nv) return;
    if (nv <= skip_le) return;   // exact skip: every visible row is selected, the scores are not needed
    for (int i = threadIdx.x; i < IH * kIdxDim; i += kIdxThreads) {
        float v = iq[(size_t)t * IH * kIdxDim + i];
        if (round_q) v = __half2float(__float2half(v));
        sq[i] = v;
    }
    if (threadIdx.x < IH) {
        sw[threadIdx.x] = __fmul_rn(w_raw[(size_t)t * IH + threadIdx.x], w_scale);
        if (di) sw[threadIdx.x] = __bfloat162float(__float2bfloat16(sw[threadIdx.x]));   // DI: BF16 weights (index_attn.py:86)
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* fl = flag ? flag + (size_t)t * flag_stride : nullptr;
    for (int base = blockIdx.x * 32; base < nv; base += gridDim.x * 32) {   // uniform trip count
        const int j = base + lane;
        const bool valid = j < nv && (!fl || fl[j / bs]);
        if (valid) {
            float pr[kIdxDim];
            if (di) {   // DI mode: the FP4 index key of row j, dequantized (ds_di.cuh)
                const uint8_t* ik = reinterpret_cast<const uint8_t*>(rows) + (size_t)j * row_stride + key_off;
#pragma unroll
                for (int i = 0; i < kIdxDim; ++i) pr[i] = ik_value(ik, i);
            } else {
                const uint4* src = reinterpret_cast<const uint4*>(rows + (size_t)j * row_stride + key_off);
#pragma unroll
                for (int k = 0; k < kIdxDim / 8; ++k) {
                    const uint4 u = src[k];
                    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const float2 f = __half22float2(h2[m]);
                        pr[k * 8 + 2 * m] = f.x;
                        pr[k * 8 + 2 * m + 1] = f.y;
                    }
                }
            }
#pragma unroll
            for (int h0 = warp * HPG; h0 < warp * HPG + HPG; h0 += E) {   // E heads' chains interleaved
                float dot[E];
#pragma unroll
                for (int e = 0; e < E; ++e) dot[e] = 0.f;
#pragma unroll
                for (int ch = 0; ch < 8; ++ch) {
                    float part[E];
#pragma unroll
                    for (int e = 0; e < E; ++e) part[e] = 0.f;
#pragma unroll
                    for (int i4 = 0; i4 < 4; ++i4) {
                        const int b = ch * 16 + i4 * 4;
#pragma unroll
                        for (int e = 0; e < E; ++e) {
                            const float4 qv = reinterpret_cast<const float4*>(sq + (h0 + e) * kIdxDim)[ch * 4 + i4];
                            part[e] = fmaf(qv.x, pr[b], part[e]);
                            part[e] = fmaf(qv.y, pr[b + 1], part[e]);
                            part[e] = fmaf(qv.z, pr[b + 2], part[e]);
                            part[e] = fmaf(qv.w, pr[b + 3], part[e]);
                        }
                    }
#pragma unroll
                    for (int e = 0; e < E; ++e) dot[e] = __fadd_rn(dot[e], part[e]);
                }
#pragma unroll
                for (int e = 0; e < E; ++e) st[h0 + e][lane] = __fmul_rn(fmaxf(dot[e], 0.f), sw[h0 + e]);
            }
        }
        __syncthreads();
        if (warp == 0 && valid) {
            float acc = 0.f;
#pragma unroll 8
            for (int h = 0; h < IH; ++h) acc = __fadd_rn(acc, st[h][lane]);
            scores[(size_t)t * score_stride + j] = di ? __bfloat162float(__float2bfloat16(acc)) : acc;   // DI: BF16 psum
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------- selection
constexpr int kSelThreads = 1024;
struct SelShared {
    unsigned hist[256];
    unsigned prefix, mask, need, cnt;
    unsigned tot_gt, tot_eq;
    unsigned wc_gt[32], wc_eq[32];
    unsigned px_gt[32], px_eq[32];
};
// warp 0: the bin b (255 .. 0) where the descending cumulative count reaches need; lane l owns bins 255-8l .. 248-8l
__device__ __forceinline__ void find_bin(SelShared& s, int shift) {
    const int lane = threadIdx.x & 31;
    unsigned c[8], sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { c[i] = s.hist[255 - 8 * lane - i]; sum += c[i]; }
    unsigned incl = sum;   // inclusive scan over lanes (lane 0 = highest bins)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
    }
    const unsigned excl = incl - sum, need = s.need;
    __syncwarp();
    if (excl < need && incl >= need) {   // exactly one lane
        unsigned cum = excl;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (cum + c[i] >= need) {
                s.prefix |= (unsigned)(255 - 8 * lane - i) << shift;
                s.mask |= 0xFFu << shift;
                s.need = need - cum;
                break;
            }
            cum += c[i];
        }
    }
}

// Top-K of the eligible items j < n by key (larger first), ties to the lower index, through emit(j, slot) with slots
// [above-cut items in ascending j | ties in ascending j] (ggml-cuda top-k.cu radix gather order). Radix select of the
// K-th key (4 x 8 bits, integer histograms), then one ordered pass with block prefix counts: no output depends on
// thread timing. K = min(K_max, number of eligible items); returns K. All threads of the block must call it.
template <class KeyF, class OkF, class EmitF>
__device__ int topk_ordered(int n, int K_max, KeyF key, OkF ok, EmitF emit, SelShared& s) {
    const int tid = threadIdx.x;
    if (tid == 0) s.cnt = 0;
    __syncthreads();
    unsigned local = 0;
    for (int j = tid; j < n; j += kSelThreads) local += ok(j) ? 1u : 0u;
    atomicAdd(&s.cnt, local);   // integer count: order-independent
    __syncthreads();
    const int n_ok = (int)s.cnt;
    const int K = min(K_max, n_ok);
    bool take_all = K == n_ok;
    if (tid == 0) { s.prefix = 0; s.mask = 0; s.need = (unsigned)K; }
    __syncthreads();
    if (!take_all && K > 0) {
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            if (tid < 256) s.hist[tid] = 0;
            __syncthreads();
            const unsigned pre = s.prefix, msk = s.mask;
            for (int base = 0; base < n; base += kSelThreads) {   // uniform trip count: whole warps take part
                const int j = base + tid;
                unsigned bin = 256u;
                if (j < n && ok(j)) {
                    const uint32_t k = key(j);
                    if ((k & msk) == pre) bin = (k >> shift) & 255u;
                }
                const unsigned peers = __match_any_sync(0xffffffffu, bin);
                if (bin < 256u && (tid & 31) == __ffs(peers) - 1) atomicAdd(&s.hist[bin], (unsigned)__popc(peers));
            }
            __syncthreads();
            if (tid < 32) find_bin(s, shift);
            __syncthreads();
        }
    }
    const uint32_t thr = s.prefix;
    const unsigned need = take_all ? 0u : s.need;      // ties taken at the cut
    const unsigned n_gt = (unsigned)K - need;
    unsigned run_gt = 0, run_eq = 0;   // every thread keeps the running totals
    const int lane = tid & 31, w = tid >> 5;
    for (int base = 0; base < n; base += kSelThreads) {
        const int j = base + tid;
        bool gt = false, eq = false;
        if (j < n && ok(j)) {
            if (take_all) {
                gt = true;
            } else {
                const uint32_t k = key(j);
                gt = k > thr;
                eq = k == thr;
            }
        }
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) { s.wc_gt[w] = __popc(bg); s.wc_eq[w] = __popc(be); }
        __syncthreads();
        if (w == 0) {   // exclusive prefix of the 32 warp counts
            unsigned ig = s.wc_gt[lane], ie = s.wc_eq[lane];
            const unsigned vg = ig, ve = ie;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned ag = __shfl_up_sync(0xffffffffu, ig, o), ae = __shfl_up_sync(0xffffffffu, ie, o);
                if (lane >= o) { ig += ag; ie += ae; }
            }
            s.px_gt[lane] = ig - vg;
            s.px_eq[lane] = ie - ve;
            if (lane == 31) { s.tot_gt = ig; s.tot_eq = ie; }
        }
        __syncthreads();
        const unsigned lm = (1u << lane) - 1u;
        const unsigned rg = run_gt + s.px_gt[w] + __popc(bg & lm), re = run_eq + s.px_eq[w] + __popc(be & lm);
        if (gt) emit(j, (int)rg);
        if (eq && re < need) emit(j, (int)(n_gt + re));
        run_gt += s.tot_gt;
        run_eq += s.tot_eq;
    }
    __syncthreads();
    return K;
}

__global__ void __launch_bounds__(kSelThreads) select_kernel(const float* __restrict__ scores, int score_stride, int ratio,
                                                             int top_k, int cand_blocks, int bs, uint8_t* flag, int flag_stride,
                                                             float* blk_score, bool pick, bool use,
                                                             int32_t* __restrict__ topk, int32_t* __restrict__ ntop,
                                                             const int32_t* __restrict__ d_pos0) {
    __shared__ SelShared s;
    const int t = blockIdx.x, tid = threadIdx.x, p = *d_pos0 + t, nv = (p + 1) / ratio;
    const float* sc = scores + (size_t)t * score_stride;
    if (pick) {
        // deepseek41.cpp pick_blk: block max (pool_1d MAX over cand_bs rows; rows past nv are -inf), the newest row's
        // block pinned (+1e30), top cand_blocks blocks
        const int nb = (nv + bs - 1) / bs;
        float* bsc = blk_score + (size_t)t * flag_stride;
        uint8_t* fl = flag + (size_t)t * flag_stride;
        if (nb <= cand_blocks) {   // exact skip: every block is a candidate
            for (int b = tid; b < nb; b += kSelThreads) fl[b] = 1;
        } else {
        for (int b = tid; b < nb; b += kSelThreads) {
            float m = sc[b * bs];
            for (int i = b * bs + 1; i < min(nv, b * bs + bs); ++i) m = fmaxf(m, sc[i]);
            bsc[b] = m;
            fl[b] = 0;
        }
        __syncthreads();
        topk_ordered(
            nb, cand_blocks, [&](int b) { return b == nb - 1 ? 0xFFFFFFFFu : ord_key(bsc[b]); }, [&](int) { return true; },
            [&](int b, int) { fl[b] = 1; }, s);
        }
        __syncthreads();
    }
    const uint8_t* fl = flag ? flag + (size_t)t * flag_stride : nullptr;
    int32_t* out = topk + (size_t)t * top_k;
    const int K = topk_ordered(
        nv, top_k, [&](int j) { return ord_key(sc[j]); }, [&](int j) { return !use || fl[j / bs] != 0; },
        [&](int j, int slot) { out[slot] = j; }, s);
    if (tid == 0) ntop[t] = K;
}

// ---------------------------------------------------------------------------------------------------------- attention
struct KeySrc {
    const __half* cur;
    const __half* ring;
    const __half* comp;
    const int32_t* topk;
    int comp_stride, top_k, cur_pos0;
    bool gathered = false;   // DI mode: comp holds the gathered rows, (t, i - nw) at comp + (t * top_k + i - nw) * D
};
// key i of row t at position p: i < nw the window position p - nw + 1 + i, else compressed row topk[i - nw]
template <int D>
__device__ __forceinline__ const __half* key_ptr(const KeySrc& k, int t, int p, int nw, int i) {
    if (i < nw) {
        const int x = p - nw + 1 + i;
        return x >= k.cur_pos0 ? k.cur + (size_t)(x - k.cur_pos0) * D : k.ring + (size_t)(x & (kRing - 1)) * D;
    }
    if (k.gathered) return k.comp + ((size_t)t * k.top_k + (i - nw)) * D;
    return k.comp + (size_t)k.topk[(size_t)t * k.top_k + (i - nw)] * k.comp_stride;
}
__device__ __forceinline__ int n_keys(int p, int window, const int32_t* ntop, int t) {
    return min(window, p + 1) + (ntop ? ntop[t] : 0);
}

// raw scores q_h . k_i for 8 keys per block, all heads (each key row read once)
constexpr int kKeysPerBlock = 8;
template <int D>
__global__ void __launch_bounds__(256) att_scores_kernel(const float* __restrict__ q, KeySrc ks, const int32_t* __restrict__ ntop,
                                                         const int32_t* __restrict__ d_cur_pos0, int window, int n_head,
                                                         int max_keys, bool round_q, const int32_t* __restrict__ d_pos0,
                                                         float* __restrict__ att) {
    constexpr int VPL = D / 32;
    __shared__ float sk[kKeysPerBlock][D];
    const int t = blockIdx.y, p = *d_pos0 + t;
    ks.cur_pos0 = *d_cur_pos0;
    const int nw = min(window, p + 1), n = n_keys(p, window, ntop, t), c0 = blockIdx.x * kKeysPerBlock;
    if (c0 >= n) return;
    __shared__ const __half* srow[kKeysPerBlock];
    if (threadIdx.x < kKeysPerBlock) srow[threadIdx.x] = c0 + (int)threadIdx.x < n ? key_ptr<D>(ks, t, p, nw, c0 + threadIdx.x) : nullptr;
    __syncthreads();
    constexpr int PER = kKeysPerBlock * (D / 2) / 256;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int idx = threadIdx.x + k * 256, c = idx / (D / 2), j = idx % (D / 2);
        float2 f = make_float2(0.f, 0.f);
        if (srow[c]) f = __half22float2(reinterpret_cast<const __half2*>(srow[c])[j]);
        sk[c][2 * j] = f.x;
        sk[c][2 * j + 1] = f.y;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll 2
    for (int h = warp; h < n_head; h += 8) {
        const float* qh = q + ((size_t)t * n_head + h) * D;
        float qv[VPL];
#pragma unroll
        for (int k = 0; k < VPL; ++k) {
            qv[k] = qh[k * 32 + lane];
            if (round_q) qv[k] = __half2float(__float2half(qv[k]));
        }
        float pd[kKeysPerBlock];
#pragma unroll
        for (int c = 0; c < kKeysPerBlock; ++c) {
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < VPL; ++k) acc = fmaf(qv[k], sk[c][k * 32 + lane], acc);
            pd[c] = acc;
        }
        // reduce-scatter of the 8 partial dots (fixed order): key idx ends in the lanes with
        // idx = (l>>4 &1)*4 + (l>>3 &1)*2 + (l>>2 &1)
        float a[4], b[2];
        const bool b4 = (lane >> 4) & 1, b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float keep = b4 ? pd[i + 4] : pd[i], send = b4 ? pd[i] : pd[i + 4];
            a[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float keep = b3 ? a[i + 2] : a[i], send = b3 ? a[i] : a[i + 2];
            b[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
        }
        float rr;
        {
            const float keep = b2 ? b[1] : b[0], send = b2 ? b[0] : b[1];
            rr = keep + __shfl_xor_sync(0xffffffffu, send, 4);
        }
        rr += __shfl_xor_sync(0xffffffffu, rr, 2);
        rr += __shfl_xor_sync(0xffffffffu, rr, 1);
        const int idx = (b4 ? 4 : 0) + (b3 ? 2 : 0) + (b2 ? 1 : 0);
        if ((lane & 3) == 0 && c0 + idx < n) att[((size_t)t * n_head + h) * max_keys + c0 + idx] = rr;
    }
}

// ggml soft_max_ext (scale, mask 0) + sinks: max over the scaled scores and the sink, exp, sum + exp(sink - max),
// multiply by 1 / sum; in place
__global__ void __launch_bounds__(256) att_softmax_kernel(float* __restrict__ att, const float* __restrict__ sinks,
                                                          const int32_t* __restrict__ ntop, int window, int n_head,
                                                          int max_keys, float scale, bool round_p,
                                                          const int32_t* __restrict__ d_pos0) {
    __shared__ float sm[8];
    const int h = blockIdx.x, t = blockIdx.y, p = *d_pos0 + t, n = n_keys(p, window, ntop, t);
    float* a = att + ((size_t)t * n_head + h) * max_keys;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 256) m = fmaxf(m, a[i] * scale);
    m = block_max(m, sm);
    const float sink = sinks[h];
    m = fmaxf(m, sink);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) sum += expf(a[i] * scale - m);
    sum = block_sum(sum, sm);
    sum += expf(sink - m);
    const float inv = 1.0f / sum;
    for (int i = threadIdx.x; i < n; i += 256) {
        float pr = expf(a[i] * scale - m) * inv;
        if (round_p) pr = __half2float(__float2half(pr));
        a[i] = pr;
    }
}

// partial[split][t][h] = sum over the split's keys of p * k, keys in ascending order; 4 heads per block share each
// key row read; D / 2 threads, two values each
constexpr int kHT = 4;
template <int D>
__global__ void __launch_bounds__(D / 2) att_pv_kernel(const float* __restrict__ att, KeySrc ks, const int32_t* __restrict__ ntop,
                                                       const int32_t* __restrict__ d_cur_pos0, int window, int n_head,
                                                       int max_keys, int n_rows, const int32_t* __restrict__ d_pos0,
                                                       float* __restrict__ partial) {
    const int t = blockIdx.y, sp = blockIdx.z, p = *d_pos0 + t;
    ks.cur_pos0 = *d_cur_pos0;
    const int nw = min(window, p + 1), n = n_keys(p, window, ntop, t);
    const int i0 = sp * kPvSplit;
    if (i0 >= n) return;
    const int i1 = min(n, i0 + kPvSplit), h0 = blockIdx.x * kHT;
    __shared__ const __half* srow[kPvSplit];
    __shared__ float spr[kHT][kPvSplit];
    const float* prow = att + ((size_t)t * n_head + h0) * max_keys;
    for (int i = threadIdx.x; i < kPvSplit; i += blockDim.x) {
        const int k = i0 + i;
        srow[i] = k < i1 ? key_ptr<D>(ks, t, p, nw, k) : nullptr;
#pragma unroll
        for (int j = 0; j < kHT; ++j) spr[j][i] = (k < i1 && h0 + j < n_head) ? prow[(size_t)j * max_keys + k] : 0.f;
    }
    __syncthreads();
    float2 acc[kHT];
#pragma unroll
    for (int j = 0; j < kHT; ++j) acc[j] = make_float2(0.f, 0.f);
    const int m = i1 - i0;
#pragma unroll 8
    for (int i = 0; i < m; ++i) {
        const float2 c = __half22float2(reinterpret_cast<const __half2*>(srow[i])[threadIdx.x]);
#pragma unroll
        for (int j = 0; j < kHT; ++j) {
            if (h0 + j < n_head) {
                const float pj = spr[j][i];
                acc[j].x = fmaf(pj, c.x, acc[j].x);
                acc[j].y = fmaf(pj, c.y, acc[j].y);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kHT; ++j)
        if (h0 + j < n_head)
            *reinterpret_cast<float2*>(partial + (((size_t)sp * n_rows + t) * n_head + h0 + j) * D + 2 * threadIdx.x) = acc[j];
}

// o = sum of the splits in ascending order, then the inverse rotation of the last n_rot dims at p (ggml rope_back)
template <int D>
__global__ void __launch_bounds__(D / 2) att_reduce_kernel(const float* __restrict__ partial, const int32_t* __restrict__ ntop,
                                                           int window, int n_head, int n_rows, int n_rot, Rope r,
                                                           const int32_t* __restrict__ d_pos0, float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y, p = *d_pos0 + t;
    const int ns = (n_keys(p, window, ntop, t) + kPvSplit - 1) / kPvSplit;
    const int c = 2 * threadIdx.x;
    float2 acc = make_float2(0.f, 0.f);
    for (int sp = 0; sp < ns; ++sp) {
        const float2 v = *reinterpret_cast<const float2*>(partial + (((size_t)sp * n_rows + t) * n_head + h) * D + c);
        acc.x += v.x;
        acc.y += v.y;
    }
    const int off = D - n_rot;
    if (c >= off) {
        float cs, sn;
        rope_cs(r, p, c - off, cs, sn);
        sn = -sn;
        const float x0 = acc.x, x1 = acc.y;
        acc.x = x0 * cs - x1 * sn;
        acc.y = x0 * sn + x1 * cs;
    }
    *reinterpret_cast<float2*>(out + ((size_t)t * n_head + h) * D + c) = acc;
}

__global__ void rope_angles_kernel(Rope r, const int32_t* __restrict__ pos, int n_rot, float* theta, float* mscale) {
    const int i = blockIdx.x, k = threadIdx.x, iw = 2 * k;
    // the same expressions as rope_cs, stopping before cos / sin
    const float theta_extrap = (float)pos[i] * powf(r.theta_scale, iw / 2.0f);
    const float theta_interp = r.freq_scale * theta_extrap;
    float th = theta_interp, ms = r.attn_factor;
    if (r.ext_factor != 0.0f) {
        const float y = (iw / 2 - r.corr0) / fmaxf(0.001f, r.corr1 - r.corr0);
        const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * r.ext_factor;
        th = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        ms *= 1.0f + 0.1f * logf(1.0f / r.freq_scale);
    }
    theta[(size_t)i * (n_rot / 2) + k] = th;
    mscale[(size_t)i * (n_rot / 2) + k] = ms;
}

// Fused attention (default path, the flash-attention structure): block = (16 heads, split of 16 keys, row); 8 warps,
// two heads per warp. The split's key rows are staged once in shared memory as F32 and serve both q.k and the weighted
// sum of both heads. Per head: lane partial dots, a 16-way reduce-scatter plus one xor-16 add (lanes l and l+16 end
// with key l & 15), split max m, e = exp(x - m), l = sum e (xor tree over lanes 0..15), then acc = sum_c e_c k_c in
// ascending c. The combine kernel merges the splits in ascending order with the sink.
template <int O>
__device__ __forceinline__ void rs_level(float* pd, int lane) {
    const bool up = (lane & O) != 0;
#pragma unroll
    for (int i = 0; i < O; ++i) {
        const float keep = up ? pd[i + O] : pd[i], send = up ? pd[i] : pd[i + O];
        pd[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
    }
}
constexpr int kFHPW = 1;            // heads per warp
constexpr int kFHG = 8 * kFHPW;     // heads per block (8 warps)
constexpr int kFKS = 16;            // keys per split
template <int D>
__global__ void __launch_bounds__(256, 3) att_fused_kernel(const float* __restrict__ q, KeySrc ks, const int32_t* __restrict__ ntop,
                                                        const int32_t* __restrict__ d_cur_pos0, int window, int n_head,
                                                        int n_rows, float scale, bool round_q,
                                                        const int32_t* __restrict__ d_pos0, float* __restrict__ part_acc,
                                                        float* __restrict__ part_ml) {
    constexpr int VW = D >= 128 ? 4 : 2;   // values per lane and chunk (float4 / float2)
    constexpr int NQ = D / (32 * VW);      // chunks per lane
    constexpr int NV = NQ * VW;            // values per lane
    constexpr int HP = kFHPW;
    __shared__ __align__(16) float kf[kFKS][D];
    __shared__ const __half* srow[kFKS];
    const int hg = blockIdx.x, sp = blockIdx.y, t = blockIdx.z, p = *d_pos0 + t;
    ks.cur_pos0 = *d_cur_pos0;
    const int nw = min(window, p + 1), n = n_keys(p, window, ntop, t), i0 = sp * kFKS;
    if (i0 >= n) return;
    const int m = min(kFKS, n - i0);
    if (threadIdx.x < kFKS) srow[threadIdx.x] = (int)threadIdx.x < m ? key_ptr<D>(ks, t, p, nw, i0 + threadIdx.x) : nullptr;
    __syncthreads();
    constexpr int PER = kFKS * (D / 2) / 256;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int idx = threadIdx.x + k * 256, c = idx / (D / 2), j = idx % (D / 2);
        const float2 f = srow[c] ? __half22float2(reinterpret_cast<const __half2*>(srow[c])[j]) : make_float2(0.f, 0.f);
        *reinterpret_cast<float2*>(&kf[c][2 * j]) = f;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h0 = hg * kFHG + warp * HP;
    float qv[HP][NV];
#pragma unroll
    for (int e = 0; e < HP; ++e)
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            const int col = (k * 32 + lane) * VW;
            float v4[VW];
            if (h0 + e < n_head) {
                const float* src = q + ((size_t)t * n_head + h0 + e) * D + col;
                if constexpr (VW == 4) {
                    const float4 f = *reinterpret_cast<const float4*>(src);
                    v4[0] = f.x; v4[1] = f.y; v4[2] = f.z; v4[3] = f.w;
                } else {
                    const float2 f = *reinterpret_cast<const float2*>(src);
                    v4[0] = f.x; v4[1] = f.y;
                }
            } else {
#pragma unroll
                for (int v = 0; v < VW; ++v) v4[v] = 0.f;
            }
#pragma unroll
            for (int v = 0; v < VW; ++v) qv[e][k * VW + v] = round_q ? __half2float(__float2half(v4[v])) : v4[v];
        }
    __syncthreads();
    if (h0 >= n_head) return;   // warp-uniform, no barrier below
    float pd[HP][kFKS];
#pragma unroll
    for (int c = 0; c < kFKS; ++c) {
        float a[HP];
#pragma unroll
        for (int e = 0; e < HP; ++e) a[e] = 0.f;
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            const float* kr = &kf[c][(k * 32 + lane) * VW];
            float kv[VW];
            if constexpr (VW == 4) {
                const float4 f = *reinterpret_cast<const float4*>(kr);
                kv[0] = f.x; kv[1] = f.y; kv[2] = f.z; kv[3] = f.w;
            } else {
                const float2 f = *reinterpret_cast<const float2*>(kr);
                kv[0] = f.x; kv[1] = f.y;
            }
#pragma unroll
            for (int v = 0; v < VW; ++v)
#pragma unroll
                for (int e = 0; e < HP; ++e) a[e] = fmaf(qv[e][k * VW + v], kv[v], a[e]);
        }
#pragma unroll
        for (int e = 0; e < HP; ++e) pd[e][c] = a[e];
    }
    const int kl = lane & 15;
    float ev[HP], mx[HP], ls[HP];
#pragma unroll
    for (int e = 0; e < HP; ++e) {
        rs_level<8>(pd[e], lane); rs_level<4>(pd[e], lane); rs_level<2>(pd[e], lane); rs_level<1>(pd[e], lane);
        const float d = pd[e][0] + __shfl_xor_sync(0xffffffffu, pd[e][0], 16);   // key lane & 15 in both halves
        const float x = kl < m ? d * scale : -INFINITY;
        mx[e] = warp_max(x);
        ev[e] = kl < m ? expf(x - mx[e]) : 0.f;
        ls[e] = warp_sum(lane < 16 ? ev[e] : 0.f);
    }
    float o[HP][NV];
#pragma unroll
    for (int e = 0; e < HP; ++e)
#pragma unroll
        for (int v = 0; v < NV; ++v) o[e][v] = 0.f;
#pragma unroll 4
    for (int c = 0; c < kFKS; ++c) {
        if (c < m) {   // warp-uniform
            float pc[HP];
#pragma unroll
            for (int e = 0; e < HP; ++e) pc[e] = __shfl_sync(0xffffffffu, ev[e], c);
#pragma unroll
            for (int k = 0; k < NQ; ++k) {
                const float* kr = &kf[c][(k * 32 + lane) * VW];
                float kv[VW];
                if constexpr (VW == 4) {
                    const float4 f = *reinterpret_cast<const float4*>(kr);
                    kv[0] = f.x; kv[1] = f.y; kv[2] = f.z; kv[3] = f.w;
                } else {
                    const float2 f = *reinterpret_cast<const float2*>(kr);
                    kv[0] = f.x; kv[1] = f.y;
                }
#pragma unroll
                for (int v = 0; v < VW; ++v)
#pragma unroll
                    for (int e = 0; e < HP; ++e) o[e][k * VW + v] = fmaf(pc[e], kv[v], o[e][k * VW + v]);
            }
        }
    }
#pragma unroll
    for (int e = 0; e < HP; ++e) {
        if (h0 + e >= n_head) break;
        const size_t base = ((size_t)sp * n_rows + t) * n_head + h0 + e;
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            float* dst = part_acc + base * D + (k * 32 + lane) * VW;
            if constexpr (VW == 4) *reinterpret_cast<float4*>(dst) = make_float4(o[e][k * 4], o[e][k * 4 + 1], o[e][k * 4 + 2], o[e][k * 4 + 3]);
            else *reinterpret_cast<float2*>(dst) = make_float2(o[e][k * 2], o[e][k * 2 + 1]);
        }
        if (lane == 0) { part_ml[base * 2] = mx[e]; part_ml[base * 2 + 1] = ls[e]; }
    }
}

template <int D>
__global__ void __launch_bounds__(D / 2) att_combine_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                                                            const int32_t* __restrict__ ntop, const float* __restrict__ sinks,
                                                            int window, int n_head, int n_rows, int n_rot, Rope r,
                                                            const int32_t* __restrict__ d_pos0, float* __restrict__ out) {
    constexpr int kMaxSplit = 64;   // >= (window + top_k) / kFKS
    __shared__ float sm_m[kMaxSplit], sm_l[kMaxSplit], sm_w[kMaxSplit];
    __shared__ float s_M, s_L;
    const int h = blockIdx.x, t = blockIdx.y, p = *d_pos0 + t;
    const int ns = (n_keys(p, window, ntop, t) + kFKS - 1) / kFKS;
    const float sink = sinks[h];
    for (int sp = threadIdx.x; sp < ns; sp += blockDim.x) {
        const size_t base = ((size_t)sp * n_rows + t) * n_head + h;
        sm_m[sp] = part_ml[base * 2];
        sm_l[sp] = part_ml[base * 2 + 1];
    }
    __syncthreads();
    if (threadIdx.x == 0) {   // max, weights and denominator in ascending split order, then the sink
        float M = sink;
        for (int sp = 0; sp < ns; ++sp) M = fmaxf(M, sm_m[sp]);
        float L = 0.f;
        for (int sp = 0; sp < ns; ++sp) {
            const float w = expf(sm_m[sp] - M);
            sm_w[sp] = w;
            L = fmaf(sm_l[sp], w, L);
        }
        s_M = M;
        s_L = L + expf(sink - M);
    }
    __syncthreads();
    const float L = s_L;
    const int c = 2 * threadIdx.x;
    float2 acc = make_float2(0.f, 0.f);
#pragma unroll 8
    for (int sp = 0; sp < ns; ++sp) {
        const size_t base = ((size_t)sp * n_rows + t) * n_head + h;
        const float w = sm_w[sp];
        const float2 v = *reinterpret_cast<const float2*>(part_acc + base * D + c);
        acc.x = fmaf(v.x, w, acc.x);
        acc.y = fmaf(v.y, w, acc.y);
    }
    const float inv = 1.0f / L;
    acc.x *= inv;
    acc.y *= inv;
    const int off = D - n_rot;
    if (c >= off) {
        float cs, sn;
        rope_cs(r, p, c - off, cs, sn);
        sn = -sn;
        const float x0 = acc.x, x1 = acc.y;
        acc.x = x0 * cs - x1 * sn;
        acc.y = x0 * sn + x1 * cs;
    }
    *reinterpret_cast<float2*>(out + ((size_t)t * n_head + h) * D + c) = acc;
}

// ---------------------------------------------------------------------------------------------------------- BF16 GEMV
// one warp per output row, 16-byte weight loads (8 values per lane), up to 8 rows of x per pass (the weights are read
// once per pass), per-lane fma chain in index order, xor tree. n_in % 8 == 0.
constexpr int kGemvWarps = 4;
__global__ void __launch_bounds__(32 * kGemvWarps) gemv_bf16_kernel(const uint4* __restrict__ w, const float* __restrict__ x,
                                                                    float* __restrict__ y, int n_in, int n_out, int n_rows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = blockIdx.x * kGemvWarps + warp;
    if (o >= n_out) return;
    const uint4* wr = w + (size_t)o * (n_in / 8);
    for (int t0 = 0; t0 < n_rows; t0 += kMaxRows) {
        const int nt = min(kMaxRows, n_rows - t0);
        float acc[kMaxRows];
#pragma unroll
        for (int j = 0; j < kMaxRows; ++j) acc[j] = 0.f;
#pragma unroll 4
        for (int i = lane; i < n_in / 8; i += 32) {
            const uint4 u = wr[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            float wv[8];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float2 f = __bfloat1622float2(b2[m]);
                wv[2 * m] = f.x;
                wv[2 * m + 1] = f.y;
            }
#pragma unroll
            for (int j = 0; j < kMaxRows; ++j) {
                if (j < nt) {
                    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)(t0 + j) * n_in + 8 * i);
                    const float4 xa = xr[0], xb = xr[1];
                    acc[j] = fmaf(wv[0], xa.x, acc[j]);
                    acc[j] = fmaf(wv[1], xa.y, acc[j]);
                    acc[j] = fmaf(wv[2], xa.z, acc[j]);
                    acc[j] = fmaf(wv[3], xa.w, acc[j]);
                    acc[j] = fmaf(wv[4], xb.x, acc[j]);
                    acc[j] = fmaf(wv[5], xb.y, acc[j]);
                    acc[j] = fmaf(wv[6], xb.z, acc[j]);
                    acc[j] = fmaf(wv[7], xb.w, acc[j]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kMaxRows; ++j) {
            if (j < nt) {
                const float v = warp_sum(acc[j]);
                if (lane == 0) y[(size_t)(t0 + j) * n_out + o] = v;
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------- host side
Rope make_rope(bool compressed, int n_rot, float freq_base, float comp_base, float yarn_factor, int n_ctx_orig,
               float beta_fast, float beta_slow) {
    Rope r;
    const float base = compressed ? comp_base : freq_base;
    r.theta_scale = powf(base, -2.0f / (float)n_rot);
    if (!compressed) return r;   // freq_scale 1, ext_factor 0, attn_factor 1 (dsv4_rope_attn_factor with ext 0)
    r.freq_scale = 1.0f / yarn_factor;
    r.ext_factor = 1.0f;         // llama-context: yarn_ext_factor < 0 and scaling type YARN -> 1
    r.attn_factor = 1.0f / (1.0f + 0.1f * logf(1.0f / r.freq_scale));   // dsv4_rope_attn_factor
    // ggml.c ggml_rope_yarn_corr_dims
    const auto corr_dim = [&](float n_r) {
        return n_rot * logf(n_ctx_orig / (n_r * 2 * (float)M_PI)) / (2 * logf(base));
    };
    const float start = floorf(corr_dim(beta_fast)), end = ceilf(corr_dim(beta_slow));
    r.corr0 = fmaxf(0.f, start);
    r.corr1 = fminf((float)(n_rot - 1), end);
    return r;
}

KvLayout kv_layout(const Geom& g, int n_layer, const int* ratios, const bool* kv_src, int ctx) {
    KvLayout l;
    l.ring_bytes = (std::size_t)n_layer * kRing * g.win_row_bytes();
    for (int il = 0; il < n_layer; ++il) {
        if (!kv_src[il] || ratios[il] == 0) continue;
        const std::size_t rows = ((std::size_t)ctx + ratios[il] - 1) / ratios[il];
        l.comp_bytes += rows * g.comp_row_bytes();
        if (ratios[il] > 1) l.state_bytes += (std::size_t)2 * kStateSlots * g.head_dim * 4;
    }
    return l;
}

std::size_t scratch_dec_bytes(const Geom& g, int max_rows) {
    return g.di ? (std::size_t)(kRing + max_rows * g.top_k) * g.head_dim * 2 : 0;
}

std::size_t scratch_att_bytes(const Geom& g, int max_rows) { return (std::size_t)max_rows * g.n_head * g.max_keys() * 4; }
std::size_t scratch_partial_bytes(const Geom& g, int max_rows) {
    const int ns = std::max((g.max_keys() + kPvSplit - 1) / kPvSplit, (g.max_keys() + kFKS - 1) / kFKS);
    return (std::size_t)ns * max_rows * g.n_head * g.head_dim * 4;
}
std::size_t scratch_ml_bytes(const Geom& g, int max_rows) {
    return (std::size_t)((g.max_keys() + kFKS - 1) / kFKS) * max_rows * g.n_head * 2 * 4;
}

void rmsnorm_rows(const float* x, const float* w, float* y, int n_rows, int n, float eps, cudaStream_t s) {
    rmsnorm_kernel<<<n_rows, 256, 0, s>>>(x, w, y, n, eps);
}

void rope_rows(float* x, int n_rows, int n_vec, int vec_len, int n_rot, const Rope& r, const int32_t* d_pos0, cudaStream_t s) {
    rope_rows_kernel<<<dim3(n_vec, n_rows), n_rot / 2, 0, s>>>(x, n_vec, vec_len, n_rot, r, d_pos0);
}

#define DS_DISPATCH_D(D_, ...)                      \
    do {                                            \
        if ((D_) == 512) { constexpr int D = 512; __VA_ARGS__; } \
        else if ((D_) == 64) { constexpr int D = 64; __VA_ARGS__; } \
    } while (0)

void kv_append(const Geom& g, const float* kv_raw, const float* norm_w, const Rope& r, uint16_t* cur, uint16_t* ring,
               bool write_ring, const int32_t* d_pos0, int n_rows, cudaStream_t s) {
    if (g.di) {   // DI: cur = F16 values, then E4M3 quantization in place (cur = dequantized), ring bytes if write_ring
        DS_DISPATCH_D(g.head_dim, (kv_append_kernel<D><<<n_rows, D, 0, s>>>(kv_raw, norm_w, g.eps, g.n_rot, r,
                                                                           reinterpret_cast<__half*>(cur), nullptr, false, d_pos0)));
        di_window_pack(g, cur, reinterpret_cast<uint8_t*>(ring), write_ring, true, d_pos0, n_rows, s);
        return;
    }
    DS_DISPATCH_D(g.head_dim, (kv_append_kernel<D><<<n_rows, D, 0, s>>>(kv_raw, norm_w, g.eps, g.n_rot, r,
                                                                       reinterpret_cast<__half*>(cur),
                                                                       reinterpret_cast<__half*>(ring), write_ring, d_pos0)));
}

void ring_commit(const Geom& g, const uint16_t* cur, uint16_t* ring, const int32_t* d_pos0, int n_rows, cudaStream_t s) {
    if (g.di) {   // DI: the ring gets the bytes of the rows (cur holds their dequantized values: the re-quantization is exact)
        di_window_pack(g, const_cast<uint16_t*>(cur), reinterpret_cast<uint8_t*>(ring), true, false, d_pos0, n_rows, s);
        return;
    }
    DS_DISPATCH_D(g.head_dim, (ring_commit_kernel<D><<<n_rows, D, 0, s>>>(reinterpret_cast<const __half*>(cur),
                                                                         reinterpret_cast<__half*>(ring), n_rows, d_pos0)));
}

void compress(const Geom& g, CompCache& c, const float* kv_raw, const float* gate_raw, const float* comp_norm,
              const uint16_t* idx_k, const float* idx_k_norm, const Rope& r, const int32_t* d_pos0, int n_rows,
              cudaStream_t s) {
    DS_DISPATCH_D(g.head_dim, (compress_kernel<D><<<n_rows, D, 0, s>>>(kv_raw, gate_raw, c.st_kv, c.st_gate, c.ratio, comp_norm,
                                                                      reinterpret_cast<const __nv_bfloat16*>(idx_k), idx_k_norm,
                                                                      g.eps, g.n_rot, r, reinterpret_cast<__half*>(c.rows),
                                                                      g.partial_rows, n_rows, c.dbg_latent, d_pos0,
                                                                      reinterpret_cast<uint8_t*>(c.rows), g.di)));
    if (c.ratio > 1)
        DS_DISPATCH_D(g.head_dim, (state_persist_kernel<D><<<n_rows, D, 0, s>>>(kv_raw, gate_raw, c.st_kv, c.st_gate, n_rows,
                                                                               d_pos0)));
}

// FAST prompt path (Geom::prompt_mma, NOT exact): the lightning indexer's scores on the tensor cores (32 index heads, sm_80+). One
// block = 4 warps = 4 consecutive rows (they read the same compressed rows: a tile of 64 index keys is staged once for the 4); a warp's
// A fragments are its row's 32 heads x 128 (FP16, in registers), the scores relu(q_h . k_j) * w_h are summed over the heads in
// registers and across the quad lanes. Grid: (key splits, row quads); every block strides over the key tiles.
// m16n8k16 FP16 x FP16 -> FP32 (the fast path's kernels below)
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ uint32_t pack_h2(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&h);
}
constexpr int kIdxMmaKeys = 64, kIdxLd = kIdxDim + 8;
__global__ void __launch_bounds__(128) idx_mma_kernel(const float* __restrict__ iq, const float* __restrict__ w_raw, float w_scale,
                                                      const __half* __restrict__ rows, int row_stride, int key_off, int ratio,
                                                      const uint8_t* __restrict__ flag, int flag_stride, int bs,
                                                      const int32_t* __restrict__ d_pos0, int n_rows, float* __restrict__ scores,
                                                      int score_stride, int skip_le) {
#if __CUDA_ARCH__ >= 800
    constexpr int IH = 32;
    __shared__ __align__(16) __half kt[2][kIdxMmaKeys][kIdxLd];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int tq = blockIdx.y * 4, t = tq + warp;
    const int last = min(tq + 3, n_rows - 1);
    const int nv_max = (*d_pos0 + last + 1) / ratio;
    const int p = *d_pos0 + t, nv = t < n_rows ? (p + 1) / ratio : 0;
    const bool active = t < n_rows && nv > skip_le;
    // A fragments: heads 16 mt + (g, g + 8), dims 16 s + 2c (+8), FP16
    uint32_t qa[2][8][4];
    float wv[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const int h = 16 * mt + g + (q4 & 1) * 8, d = 16 * s + 2 * c + (q4 >> 1) * 8;
                float2 f = make_float2(0.f, 0.f);
                if (t < n_rows) f = *reinterpret_cast<const float2*>(iq + ((size_t) t * IH + h) * kIdxDim + d);
                qa[mt][s][q4] = pack_h2(f.x, f.y);
            }
        wv[mt][0] = t < n_rows ? __fmul_rn(w_raw[(size_t) t * IH + 16 * mt + g], w_scale) : 0.f;
        wv[mt][1] = t < n_rows ? __fmul_rn(w_raw[(size_t) t * IH + 16 * mt + g + 8], w_scale) : 0.f;
    }
    const uint8_t* fl = flag && t < n_rows ? flag + (size_t) t * flag_stride : nullptr;
    const int ntile = (nv_max + kIdxMmaKeys - 1) / kIdxMmaKeys;
    auto issue = [&](int tile, int buf) {
        const int j0 = tile * kIdxMmaKeys;
        for (int x = threadIdx.x; x < kIdxMmaKeys * (kIdxDim / 8); x += 128) {
            const int kk = x / (kIdxDim / 8), q = x % (kIdxDim / 8);
            const bool ok = j0 + kk < nv_max;
            const __half* src = rows + (size_t) (ok ? j0 + kk : 0) * row_stride + key_off + 8 * q;
            const unsigned sa = (unsigned) __cvta_generic_to_shared(&kt[buf][kk][8 * q]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(src), "r"(ok ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    int buf = 0;
    if ((int) blockIdx.x < ntile) issue(blockIdx.x, 0);
    for (int tile = blockIdx.x; tile < ntile; tile += gridDim.x, buf ^= 1) {
        if (tile + (int) gridDim.x < ntile) {
            issue(tile + gridDim.x, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        if (active && tile * kIdxMmaKeys < nv) {
#pragma unroll
            for (int nt = 0; nt < kIdxMmaKeys / 8; ++nt) {
                float acc[2][4] = {};
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const __half* kr = &kt[buf][8 * nt + g][16 * s + 2 * c];
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr), b1 = *reinterpret_cast<const uint32_t*>(kr + 8);
                    mma16816(acc[0], qa[0][s], b0, b1);
                    mma16816(acc[1], qa[1][s], b0, b1);
                }
                // keys 8 nt + 2c + e: relu(dot) * w over this lane's 4 heads, then over the 8 lanes of the same c
                float v[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float a = fmaxf(acc[0][e], 0.f) * wv[0][0] + fmaxf(acc[0][2 + e], 0.f) * wv[0][1];
                    a += fmaxf(acc[1][e], 0.f) * wv[1][0] + fmaxf(acc[1][2 + e], 0.f) * wv[1][1];
                    a += __shfl_xor_sync(0xffffffffu, a, 4);
                    a += __shfl_xor_sync(0xffffffffu, a, 8);
                    a += __shfl_xor_sync(0xffffffffu, a, 16);
                    v[e] = a;
                }
                if (g == 0) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int j = tile * kIdxMmaKeys + 8 * nt + 2 * c + e;
                        if (j < nv && (!fl || fl[j / bs])) scores[(size_t) t * score_stride + j] = v[e];
                    }
                }
            }
        }
        __syncthreads();
    }
#endif
}

void idx_scores(const Geom& g, const CompCache& c, const float* iq, const float* w_raw, const Cand* cand,
                bool round_q_f16, const int32_t* d_pos0, int n_rows, const Scratch& sc, cudaStream_t s) {
    if (g.prompt_mma && g.idx_head == 32 && !g.di && !sm75_paths()) {
        const float w_scale = 1.0f / sqrtf((float) (kIdxDim * g.idx_head));
        const int quads = (n_rows + 3) / 4;
        const int splits = std::max(1, std::min(64, (2 * 82 * 4 + quads - 1) / quads));   // ~8 blocks per SM in flight
        idx_mma_kernel<<<dim3(splits, quads), 128, 0, s>>>(iq, w_raw, w_scale, reinterpret_cast<const __half*>(c.rows), g.comp_row(), g.head_dim,
                                                           c.ratio, cand ? cand->flag : nullptr, cand ? cand->flag_stride : 0, g.cand_bs, d_pos0,
                                                           n_rows, sc.idx_scores, sc.score_stride,
                                                           g.exact_skips ? std::min(g.top_k, g.cand_blocks * g.cand_bs) : 0);
        return;
    }
    const float w_scale = 1.0f / sqrtf((float)(kIdxDim * g.idx_head));   // deepseek41.cpp: ggml_scale(iw, 1/sqrt(128*32))
    // 32 rows per block and pass, up to 512 blocks per call (grid-stride beyond)
    const int blocks = std::max(1, std::min(std::max(1, 512 / n_rows), (c.n_rows_cap + 31) / 32));
    if (g.di) di_quant_iq(const_cast<float*>(iq), n_rows, g.idx_head, s);   // DI: index Q is FP4, in place
    const bool rq = g.di ? false : round_q_f16;
    const int row_stride = g.di ? g.comp_row_bytes() : g.comp_row();
    const int key_off = g.di ? g.head_dim / 2 + g.head_dim / 16 : g.head_dim;
    const auto args = [&](auto kern) {
        kern<<<dim3(blocks, n_rows), kIdxThreads, 0, s>>>(iq, w_raw, w_scale, rq, reinterpret_cast<const __half*>(c.rows),
                                                         row_stride, key_off, c.ratio, cand ? cand->flag : nullptr,
                                                         cand ? cand->flag_stride : 0, g.cand_bs, d_pos0, sc.idx_scores,
                                                         sc.score_stride, g.exact_skips ? std::min(g.top_k, g.cand_blocks * g.cand_bs) : 0,
                                                         g.di);
    };
    if (g.idx_head == 32) args(idx_score_kernel<32>);
    else if (g.idx_head == 64) args(idx_score_kernel<64>);
    else if (g.idx_head == 4) args(idx_score_kernel<4>);     // tiny llama.cpp model
    else if (g.idx_head == 8) args(idx_score_kernel<8>);
    else if (g.idx_head == 16) args(idx_score_kernel<16>);
}

void select(const Geom& g, int ratio, const Scratch& sc, const Cand* cand, bool pick_cand, bool use_cand, const Sel& out,
            const int32_t* d_pos0, int n_rows, cudaStream_t s) {
    select_kernel<<<n_rows, kSelThreads, 0, s>>>(sc.idx_scores, sc.score_stride, ratio, g.top_k, g.cand_blocks, g.cand_bs,
                                                 cand ? cand->flag : nullptr, cand ? cand->flag_stride : 0,
                                                 cand ? cand->blk_score : nullptr, pick_cand, use_cand, out.topk, out.ntop,
                                                 d_pos0);
}


// The prompt path's form of the fused attention (Geom::prompt_fused): one block per (16 heads, row), every split of the row in the
// block, the combine in registers. Each split's operations are att_fused_kernel's (the same key staging, the same dots, reduce-
// scatter, max, exp, sums and weighted sum, transcribed below), and the combine's are att_combine_kernel's (max with the sink in
// ascending split order, w = exp(m - M), L = fma(l, w, L), acc = fma(o, w, acc) in ascending split order, 1 / L, the de-rope): so
// the bits are those of the two-kernel form. The splits are computed twice (scores for the max and the denominator, then the
// weighted sums), which avoids the per-split partial sums in global memory (5 MB per row at 640 keys) of the two-kernel form.
constexpr int kRowHeads = 16;   // heads per block, one warp each
// kAsync: the key staging is cp.async (sm_80+); otherwise plain copies (zeros past the split's end either way) and no waits.
template <bool kAsync, int N>
__device__ __forceinline__ void att_cp_wait() {
#if __CUDA_ARCH__ >= 800
    if constexpr (kAsync) asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
template <int D, bool kAsync>
__global__ void __launch_bounds__(32 * kRowHeads, 1) att_rows_kernel(const float* __restrict__ q, KeySrc ks, const int32_t* __restrict__ ntop,
                                                                     const int32_t* __restrict__ d_cur_pos0, int window, int n_head,
                                                                     float scale, bool round_q, const float* __restrict__ sinks, int n_rot,
                                                                     Rope r, const int32_t* __restrict__ d_pos0, float* __restrict__ out) {
    constexpr int VW = D >= 128 ? 4 : 2;
    constexpr int NQ = D / (32 * VW);
    constexpr int NV = NQ * VW;
    constexpr int kMaxSplit = 64;
    __shared__ __align__(16) __half kh[2][kFKS][D];   // a split's keys as stored (F16), double-buffered (cp.async)
    __shared__ float sm_m[kRowHeads][kMaxSplit], sm_l[kRowHeads][kMaxSplit];
    const int t = blockIdx.y, p = *d_pos0 + t;
    ks.cur_pos0 = *d_cur_pos0;
    const int nw = min(window, p + 1), n = n_keys(p, window, ntop, t);
    const int ns = (n + kFKS - 1) / kFKS;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.x * kRowHeads + warp;
    const bool hv = h < n_head;
    float qv[NV];
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int col = (k * 32 + lane) * VW;
        float v4[VW];
        if (hv) {
            const float* src = q + ((size_t)t * n_head + h) * D + col;
            if constexpr (VW == 4) {
                const float4 f = *reinterpret_cast<const float4*>(src);
                v4[0] = f.x; v4[1] = f.y; v4[2] = f.z; v4[3] = f.w;
            } else {
                const float2 f = *reinterpret_cast<const float2*>(src);
                v4[0] = f.x; v4[1] = f.y;
            }
        } else {
#pragma unroll
            for (int v = 0; v < VW; ++v) v4[v] = 0.f;
        }
#pragma unroll
        for (int v = 0; v < VW; ++v) qv[k * VW + v] = round_q ? __half2float(__float2half(v4[v])) : v4[v];
    }
    // stage split sp's keys (F16, converted to F32 where read: the same floats as att_fused_kernel's F32 staging); keys past the
    // split's end are zeros
    auto issue = [&](int sp, int buf) {
        const int i0 = sp * kFKS, m = min(kFKS, n - i0);
        constexpr int CH = D / 8;   // 16-byte chunks per key
        for (int x = threadIdx.x; x < kFKS * CH; x += blockDim.x) {
            const int c = x / CH, j = x % CH;
            const __half* src = c < m ? key_ptr<D>(ks, t, p, nw, i0 + c) + 8 * j : nullptr;
#if __CUDA_ARCH__ >= 800
            if constexpr (kAsync) {
                const unsigned sa = (unsigned) __cvta_generic_to_shared(&kh[buf][c][8 * j]);
                const int bytes = src ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(src ? src : ks.cur), "r"(bytes));
                continue;
            }
#endif
            *reinterpret_cast<uint4*>(&kh[buf][c][8 * j]) = src ? *reinterpret_cast<const uint4*>(src) : uint4{0, 0, 0, 0};
        }
#if __CUDA_ARCH__ >= 800
        if constexpr (kAsync) asm volatile("cp.async.commit_group;\n" ::);
#endif
    };
    auto kval = [&](int buf, int c, int col, float (&kv)[VW]) {
        const __half2* h2 = reinterpret_cast<const __half2*>(&kh[buf][c][col]);
#pragma unroll
        for (int v = 0; v < VW; v += 2) {
            const float2 f = __half22float2(h2[v / 2]);
            kv[v] = f.x;
            kv[v + 1] = f.y;
        }
    };
    // the split's scores: max mx, e = exp(x - mx) of key lane & 15 (lanes < 16 hold the split's keys), sum ls
    auto scores = [&](int buf, int m, float& ev, float& mx, float& ls) {
        float pd[kFKS];
#pragma unroll
        for (int c = 0; c < kFKS; ++c) {
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < NQ; ++k) {
                float kv[VW];
                kval(buf, c, (k * 32 + lane) * VW, kv);
#pragma unroll
                for (int v = 0; v < VW; ++v) a = fmaf(qv[k * VW + v], kv[v], a);
            }
            pd[c] = a;
        }
        const int kl = lane & 15;
        rs_level<8>(pd, lane); rs_level<4>(pd, lane); rs_level<2>(pd, lane); rs_level<1>(pd, lane);
        const float d = pd[0] + __shfl_xor_sync(0xffffffffu, pd[0], 16);
        const float x = kl < m ? d * scale : -INFINITY;
        mx = warp_max(x);
        ev = kl < m ? expf(x - mx) : 0.f;
        ls = warp_sum(lane < 16 ? ev : 0.f);
    };
    // the 2 ns steps (pass 1 then pass 2 over the splits), step st's keys in buffer st & 1, the next step's issued before computing
    if (ns > 0) issue(0, 0);
    // pass 1: every split's max and sum
    for (int sp = 0; sp < ns; ++sp) {
        const int m = min(kFKS, n - sp * kFKS), st = sp;
        issue((st + 1) % ns, (st + 1) & 1);   // the next step (pass 2 starts again at split 0)
        att_cp_wait<kAsync, 1>();
        __syncthreads();
        float ev, mx, ls;
        scores(st & 1, m, ev, mx, ls);
        if (lane == 0) { sm_m[warp][sp] = mx; sm_l[warp][sp] = ls; }
        __syncthreads();   // the buffer is issued again next step
    }
    __syncwarp();
    // the combine's max, weights and denominator (att_combine_kernel's thread 0), per head; the weights stay in sm_m's place
    const float sink = hv ? sinks[h] : 0.f;
    float L = 0.f;
    if (lane == 0) {
        float M = sink;
        for (int sp = 0; sp < ns; ++sp) M = fmaxf(M, sm_m[warp][sp]);
        float l = 0.f;
        for (int sp = 0; sp < ns; ++sp) {
            const float w = expf(sm_m[warp][sp] - M);
            sm_m[warp][sp] = w;
            l = fmaf(sm_l[warp][sp], w, l);
        }
        L = l + expf(sink - M);
    }
    L = __shfl_sync(0xffffffffu, L, 0);
    __syncwarp();
    // pass 2: every split's weighted sum, merged with its weight in ascending split order
    float acc[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) acc[v] = 0.f;
    for (int sp = 0; sp < ns; ++sp) {
        const int m = min(kFKS, n - sp * kFKS), st = ns + sp;
        if (sp + 1 < ns) {
            issue(sp + 1, (st + 1) & 1);
            att_cp_wait<kAsync, 1>();
        } else {
            att_cp_wait<kAsync, 0>();
        }
        __syncthreads();
        float ev, mx, ls;
        scores(st & 1, m, ev, mx, ls);
        float o[NV];
#pragma unroll
        for (int v = 0; v < NV; ++v) o[v] = 0.f;
#pragma unroll 4
        for (int c = 0; c < kFKS; ++c) {
            if (c < m) {
                const float pc = __shfl_sync(0xffffffffu, ev, c);
#pragma unroll
                for (int k = 0; k < NQ; ++k) {
                    float kv[VW];
                    kval(st & 1, c, (k * 32 + lane) * VW, kv);
#pragma unroll
                    for (int v = 0; v < VW; ++v) o[k * VW + v] = fmaf(pc, kv[v], o[k * VW + v]);
                }
            }
        }
        const float w = sm_m[warp][sp];
#pragma unroll
        for (int v = 0; v < NV; ++v) acc[v] = fmaf(o[v], w, acc[v]);
        __syncthreads();   // the buffer is issued again next step
    }
    if (!hv) return;
    const float inv = 1.0f / L;
    const int off = D - n_rot;
#pragma unroll
    for (int k = 0; k < NQ; ++k)
#pragma unroll
        for (int v = 0; v < VW; v += 2) {
            const int c = (k * 32 + lane) * VW + v;
            float ax = acc[k * VW + v], ay = acc[k * VW + v + 1];
            ax *= inv;
            ay *= inv;
            if (c >= off) {
                float cs, sn;
                rope_cs(r, p, c - off, cs, sn);
                sn = -sn;
                const float x0 = ax, x1 = ay;
                ax = x0 * cs - x1 * sn;
                ay = x0 * sn + x1 * cs;
            }
            *reinterpret_cast<float2*>(out + ((size_t)t * n_head + h) * D + c) = make_float2(ax, ay);
        }
}

// DI mode: the ring's bytes are decoded into sc.dec (slots first), then the selected compressed rows are gathered after them
struct DiKeys {
    const uint16_t* ring;
    const uint16_t* comp;
    bool gathered;
};
DiKeys di_prepare(const Geom& g, const uint16_t* ring, const CompCache* comp, const Sel* sel, int n_rows, const Scratch& sc,
                  cudaStream_t s) {
    di_decode_ring(g, reinterpret_cast<const uint8_t*>(ring), sc.dec, s);
    if (!comp || !sel) return DiKeys{sc.dec, nullptr, false};
    uint16_t* gath = sc.dec + (std::size_t)kRing * g.head_dim;
    di_gather_comp(g, reinterpret_cast<const uint8_t*>(comp->rows), comp->n_rows_cap, sel->topk, n_rows, gath, s);
    return DiKeys{sc.dec, gath, true};
}

// ---- FAST prompt path (Geom::prompt_mma, opt-in, NOT exact): the attention of one row on the tensor cores (sm_80+, mma.sync
// m16n8k16, FP16 operands, FP32 sums). The idea of Project Maya's "prompt attention on the tensor cores (sm_86)"; Kurhah's own
// kernel, FlashAttention-2's single pass: one block per row and ALL 64 heads (the keys are shared by every head: each key row is read
// once per row, not once per 16 heads), 8 warps = 4 head groups of 16 x 2 halves of the 512 dims. Per tile of 32 keys (cp.async,
// double-buffered): each warp's partial scores over its 256 dims, the pair's sum through shared memory, the online softmax (the sink
// is the initial max with weight 1), then O[16 heads][its 256 dims] += P . K (ldmatrix.trans). q is rounded to FP16, P to FP16.
constexpr int kMmaKeys = 32, kMmaLd = 512 + 8;   // keys per tile; halves per staged row (conflict-free ldmatrix)
constexpr size_t kMmaSmem = (size_t) 2 * kMmaKeys * kMmaLd * 2 + (size_t) 8 * 512 * 4;
__global__ void __launch_bounds__(256, 1) att_mma_kernel(const float* __restrict__ q, KeySrc ks, const int32_t* __restrict__ ntop,
                                                         const int32_t* __restrict__ d_cur_pos0, int window, float scale,
                                                         const float* __restrict__ sinks, int n_rot, Rope r, const int32_t* __restrict__ d_pos0,
                                                         float* __restrict__ out) {
#if __CUDA_ARCH__ >= 800
    constexpr int D = 512, H = 64;
    extern __shared__ __align__(16) unsigned char att_smem[];
    __half* kb = reinterpret_cast<__half*>(att_smem);                                   // [2][32][kMmaLd]; first [64][kMmaLd]: q
    float* xs = reinterpret_cast<float*>(att_smem + (size_t) 2 * kMmaKeys * kMmaLd * 2);   // [8 warps][16][32]
    const int t = blockIdx.x, p = *d_pos0 + t;
    ks.cur_pos0 = *d_cur_pos0;
    const int nw = min(window, p + 1), n = n_keys(p, window, ntop, t);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int h0 = (warp >> 1) * 16, d0 = (warp & 1) * 256;
    // q -> FP16 in shared memory, then this warp's A fragments (16 heads x 256 dims) into registers
    for (int i = threadIdx.x; i < H * D / 2; i += 256) {
        const int h = i / (D / 2), j = (i % (D / 2)) * 2;
        const float2 f = *reinterpret_cast<const float2*>(q + ((size_t) t * H + h) * D + j);
        *reinterpret_cast<__half2*>(&kb[h * kMmaLd + j]) = __floats2half2_rn(f.x, f.y);
    }
    __syncthreads();
    uint32_t qa[16][4];
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int k0 = d0 + 16 * s;
        qa[s][0] = *reinterpret_cast<const uint32_t*>(&kb[(h0 + g) * kMmaLd + k0 + 2 * c]);
        qa[s][1] = *reinterpret_cast<const uint32_t*>(&kb[(h0 + g + 8) * kMmaLd + k0 + 2 * c]);
        qa[s][2] = *reinterpret_cast<const uint32_t*>(&kb[(h0 + g) * kMmaLd + k0 + 2 * c + 8]);
        qa[s][3] = *reinterpret_cast<const uint32_t*>(&kb[(h0 + g + 8) * kMmaLd + k0 + 2 * c + 8]);
    }
    __syncthreads();
    auto issue = [&](int tile, int buf) {
        const int i0 = tile * kMmaKeys;
        for (int x = threadIdx.x; x < kMmaKeys * (D / 8); x += 256) {
            const int kk = x / (D / 8), j = x % (D / 8);
            const __half* src = i0 + kk < n ? key_ptr<D>(ks, t, p, nw, i0 + kk) + 8 * j : nullptr;
            const unsigned sa = (unsigned) __cvta_generic_to_shared(&kb[(buf * kMmaKeys + kk) * kMmaLd + 8 * j]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(src ? src : ks.cur), "r"(src ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float o[32][4];
#pragma unroll
    for (int j = 0; j < 32; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = sinks[h0 + g], m1 = sinks[h0 + g + 8];   // the sink: the initial max, weight exp(0) = 1 (counted once per quad)
    float l0 = c == 0 ? 1.f : 0.f, l1 = l0;
    const int nt = (n + kMmaKeys - 1) / kMmaKeys;
    if (nt > 0) issue(0, 0);
    for (int it = 0; it < nt; ++it) {
        if (it + 1 < nt) {
            issue(it + 1, (it + 1) & 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const __half* K = kb + (size_t) (it & 1) * kMmaKeys * kMmaLd;
        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int k0 = d0 + 16 * s;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half* kr = K + (8 * j + g) * kMmaLd + k0 + 2 * c;
                mma16816(sc[j], qa[s], *reinterpret_cast<const uint32_t*>(kr), *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
        // the pair's partial scores (dims 0..255 + dims 256..511, the same sum in both warps)
        float* mine = xs + warp * 512;
#pragma unroll
        for (int j = 0; j < 16; ++j) mine[j * 32 + lane] = sc[j / 4][j % 4];
        __syncthreads();
        const float* oth = xs + (warp ^ 1) * 512;
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = it * kMmaKeys + 8 * j + 2 * c + (e & 1);
                const float a = (warp & 1) ? oth[(4 * j + e) * 32 + lane] + sc[j][e] : sc[j][e] + oth[(4 * j + e) * 32 + lane];
                const float v = key < n ? a * scale : -INFINITY;
                sc[j][e] = v;
                if (e < 2) mx0 = fmaxf(mx0, v);
                else mx1 = fmaxf(mx1, v);
            }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float f0 = expf(m0 - n0), f1 = expf(m1 - n1);
        m0 = n0;
        m1 = n1;
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sc[j][0] = expf(sc[j][0] - m0); sc[j][1] = expf(sc[j][1] - m0);
            sc[j][2] = expf(sc[j][2] - m1); sc[j][3] = expf(sc[j][3] - m1);
            ps0 += sc[j][0] + sc[j][1];
            ps1 += sc[j][2] + sc[j][3];
        }
        l0 = l0 * f0 + ps0;
        l1 = l1 * f1 + ps1;
#pragma unroll
        for (int j = 0; j < 32; ++j) { o[j][0] *= f0; o[j][1] *= f0; o[j][2] *= f1; o[j][3] *= f1; }
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const uint32_t pa[4] = {pack_h2(sc[2 * s2][0], sc[2 * s2][1]), pack_h2(sc[2 * s2][2], sc[2 * s2][3]),
                                    pack_h2(sc[2 * s2 + 1][0], sc[2 * s2 + 1][1]), pack_h2(sc[2 * s2 + 1][2], sc[2 * s2 + 1][3])};
            const int key = 16 * s2 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int dim = d0 + 16 * dt + (lane >> 4) * 8;
                const unsigned addr = (unsigned) __cvta_generic_to_shared(K + key * kMmaLd + dim);
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                             : "r"(addr));
                mma16816(o[2 * dt], pa, b0, b1);
                mma16816(o[2 * dt + 1], pa, b2, b3);
            }
        }
        __syncthreads();   // the buffer and xs are written again
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int off = D - n_rot;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int col = d0 + 8 * j + 2 * c;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float ax = o[j][2 * hh] * (hh ? i1 : i0), ay = o[j][2 * hh + 1] * (hh ? i1 : i0);
            if (col >= off) {
                float cs, sn;
                rope_cs(r, p, col - off, cs, sn);
                sn = -sn;
                const float x0 = ax, x1 = ay;
                ax = x0 * cs - x1 * sn;
                ay = x0 * sn + x1 * cs;
            }
            *reinterpret_cast<float2*>(out + ((size_t) t * H + h0 + g + 8 * hh) * D + col) = make_float2(ax, ay);
        }
    }
#endif
}

void attend(const Geom& g, const float* q, const uint16_t* cur, const int32_t* d_cur_pos0, const uint16_t* ring,
            const CompCache* comp, const Sel* sel, const float* sinks, const Rope& r, const int32_t* d_pos0, int n_rows,
            const Scratch& sc, float* out, cudaStream_t s) {
    if (g.prompt_mma && !g.unfused && !g.di && g.head_dim == 512 && g.n_head == 64 && !sm75_paths()) {
        static uint32_t attr_mask = 0;
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        if (!(attr_mask & (1u << (cur_dev & 31)))) {
            if (cudaFuncSetAttribute(att_mma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kMmaSmem) != cudaSuccess)
                throw std::runtime_error("att_mma_kernel: shared memory attribute");
            attr_mask |= (1u << (cur_dev & 31));
        }
        KeySrc ks{reinterpret_cast<const __half*>(cur), reinterpret_cast<const __half*>(ring),
                  reinterpret_cast<const __half*>(comp ? comp->rows : nullptr), sel ? sel->topk : nullptr, g.comp_row(), g.top_k, 0, false};
        const int32_t* ntop = (comp && sel) ? sel->ntop : nullptr;
        att_mma_kernel<<<n_rows, 256, kMmaSmem, s>>>(q, ks, ntop, d_cur_pos0, g.window, 1.0f / sqrtf((float) g.head_dim), sinks, g.n_rot, r,
                                                     d_pos0, out);

        return;
    }
    if (g.unfused) {
        attend_unfused(g, q, cur, d_cur_pos0, ring, comp, sel, sinks, r, d_pos0, n_rows, sc, out, s);
        return;
    }
    const DiKeys dk = g.di ? di_prepare(g, ring, comp, sel, n_rows, sc, s) : DiKeys{ring, comp ? comp->rows : nullptr, false};
    KeySrc ks{reinterpret_cast<const __half*>(cur), reinterpret_cast<const __half*>(dk.ring),
              reinterpret_cast<const __half*>(dk.comp), sel ? sel->topk : nullptr, g.comp_row(), g.top_k, 0, dk.gathered};
    const int32_t* ntop = (comp && sel) ? sel->ntop : nullptr;
    const int n_split = (g.max_keys() + kFKS - 1) / kFKS;
    const float scale = 1.0f / sqrtf((float)g.head_dim);
    if (g.prompt_fused) {   // the prompt path: one block per (16 heads, row), same bits (att_rows_kernel)
        const dim3 grid((g.n_head + kRowHeads - 1) / kRowHeads, n_rows);
        DS_DISPATCH_D(g.head_dim, {
            if (sm75_paths()) att_rows_kernel<D, false><<<grid, 32 * kRowHeads, 0, s>>>(
                q, ks, ntop, d_cur_pos0, g.window, g.n_head, scale, g.round_q_f16, sinks, g.n_rot, r, d_pos0, out);
            else att_rows_kernel<D, true><<<grid, 32 * kRowHeads, 0, s>>>(
                q, ks, ntop, d_cur_pos0, g.window, g.n_head, scale, g.round_q_f16, sinks, g.n_rot, r, d_pos0, out);
        });
        return;
    }
    DS_DISPATCH_D(g.head_dim, {
        att_fused_kernel<D><<<dim3((g.n_head + kFHG - 1) / kFHG, n_split, n_rows), 256, 0, s>>>(
            q, ks, ntop, d_cur_pos0, g.window, g.n_head, n_rows, scale, g.round_q_f16, d_pos0, sc.partial, sc.part_ml);
        att_combine_kernel<D><<<dim3(g.n_head, n_rows), D / 2, 0, s>>>(sc.partial, sc.part_ml, ntop, sinks, g.window, g.n_head,
                                                                       n_rows, g.n_rot, r, d_pos0, out);
    });
}

void attend_unfused(const Geom& g, const float* q, const uint16_t* cur, const int32_t* d_cur_pos0, const uint16_t* ring,
                    const CompCache* comp, const Sel* sel, const float* sinks, const Rope& r, const int32_t* d_pos0, int n_rows,
                    const Scratch& sc, float* out, cudaStream_t s) {
    const DiKeys dk = g.di ? di_prepare(g, ring, comp, sel, n_rows, sc, s) : DiKeys{ring, comp ? comp->rows : nullptr, false};
    KeySrc ks{reinterpret_cast<const __half*>(cur), reinterpret_cast<const __half*>(dk.ring),
              reinterpret_cast<const __half*>(dk.comp), sel ? sel->topk : nullptr, g.comp_row(), g.top_k, 0, dk.gathered};
    const int32_t* ntop = (comp && sel) ? sel->ntop : nullptr;
    const int mk = g.max_keys();
    const int n_split = (mk + kPvSplit - 1) / kPvSplit;
    const float scale = 1.0f / sqrtf((float)g.head_dim);
    DS_DISPATCH_D(g.head_dim, {
        att_scores_kernel<D><<<dim3((mk + kKeysPerBlock - 1) / kKeysPerBlock, n_rows), 256, 0, s>>>(
            q, ks, ntop, d_cur_pos0, g.window, g.n_head, mk, g.round_q_f16, d_pos0, sc.att);
        att_softmax_kernel<<<dim3(g.n_head, n_rows), 256, 0, s>>>(sc.att, sinks, ntop, g.window, g.n_head, mk, scale, g.round_p_f16, d_pos0);
        att_pv_kernel<D><<<dim3((g.n_head + kHT - 1) / kHT, n_rows, n_split), D / 2, 0, s>>>(
            sc.att, ks, ntop, d_cur_pos0, g.window, g.n_head, mk, n_rows, d_pos0, sc.partial);
        att_reduce_kernel<D><<<dim3(g.n_head, n_rows), D / 2, 0, s>>>(sc.partial, ntop, g.window, g.n_head, n_rows, g.n_rot, r,
                                                                      d_pos0, out);
    });
}

void prefill_attend(const Geom& g, float* q, uint16_t* cur, uint16_t* ring, const CompCache* comp, float* iq_inout,
                    const float* w_raw, bool idx_src, bool pick_cand, bool use_cand, Cand* cand_full, const Sel* sel_full,
                    const float* sinks, const Rope& r, const int32_t* pos_table, int p0, int n_rows, int att_row0, int sub,
                    bool round_q_idx, const Scratch& sc, float* out, cudaStream_t s) {
    const int32_t* d_base = pos_table + p0;
    // KURHAH_DS_ATT_PROF=1 (measurement: a sync per phase): host ms of the indexer scores, the selection, the attention (att_prof_ms)
    static const bool prof = std::getenv("KURHAH_DS_ATT_PROF") && std::atoi(std::getenv("KURHAH_DS_ATT_PROF")) != 0;
    auto tick = [&](int k, std::chrono::steady_clock::time_point& t0) {
        if (!prof) return;
        cudaStreamSynchronize(s);
        const auto t1 = std::chrono::steady_clock::now();
        att_prof_ms[k] += std::chrono::duration<double, std::milli>(t1 - t0).count();
        t0 = t1;
    };
    auto tp = std::chrono::steady_clock::now();
    tick(3, tp);
    for (int o = att_row0; o < n_rows; o += sub) {
        const int nr = std::min(sub, n_rows - o);
        const int32_t* dp = pos_table + p0 + o;
        Sel sel;
        if (sel_full) sel = Sel{sel_full->topk + (size_t)o * g.top_k, sel_full->ntop + o};
        Cand cand;
        if (cand_full) cand = Cand{cand_full->flag + (size_t)o * cand_full->flag_stride, cand_full->flag_stride, cand_full->blk_score};
        if (idx_src) {
            float* iq = iq_inout + (size_t)o * g.idx_head * kIdxDim;
            rope_rows(iq, nr, g.idx_head, kIdxDim, g.n_rot, r, dp, s);
            idx_scores(g, *comp, iq, w_raw + (size_t)o * g.idx_head, use_cand ? &cand : nullptr, round_q_idx, dp, nr, sc, s);
            tick(0, tp);
            select(g, comp->ratio, sc, cand_full ? &cand : nullptr, pick_cand, use_cand, sel, dp, nr, s);
            tick(1, tp);
        }
        float* qo = q + (size_t)o * g.n_head * g.head_dim;
        rope_rows(qo, nr, g.n_head, g.head_dim, g.n_rot, r, dp, s);
        attend(g, qo, cur, d_base, ring, comp, sel_full ? &sel : nullptr, sinks, r, dp, nr, sc,
               out + (size_t)o * g.n_head * g.head_dim, s);
        tick(2, tp);
    }
    ring_commit(g, cur, ring, d_base, n_rows, s);
}

void rope_angles(const Rope& r, const int32_t* d_pos, int n_pos, int n_rot, float* theta, float* mscale, cudaStream_t s) {
    rope_angles_kernel<<<n_pos, n_rot / 2, 0, s>>>(r, d_pos, n_rot, theta, mscale);
}

void gemv_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int n_rows, cudaStream_t s) {
    gemv_bf16_kernel<<<(n_out + kGemvWarps - 1) / kGemvWarps, 32 * kGemvWarps, 0, s>>>(reinterpret_cast<const uint4*>(w), x, y,
                                                                                       n_in, n_out, n_rows);
}

}  // namespace kurhah::ds
