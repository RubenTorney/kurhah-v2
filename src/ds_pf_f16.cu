// FP16 decoders and glue of the fast prompt path's busy experts (ds_pf_f16.h). The decoders transcribe ggml's
// dequantize_row_iq1_s / iq1_m / iq2_xxs (ggml-quants.c) with the GPU forms of the grids (iq1s_grid_gpu: 8 nibbles, value =
// nibble - 1; iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs), all from the vendored ggml-common.h (MIT).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "ds_pf_f16.h"

namespace kurhah::ds {
namespace {

__device__ __forceinline__ void store32(__half* out, const float (&v)[32]) {
    uint4* o = reinterpret_cast<uint4*>(out);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        __half2 h[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) h[k] = __floats2half2_rn(v[q * 8 + 2 * k], v[q * 8 + 2 * k + 1]);
        o[q] = *reinterpret_cast<uint4*>(h);
    }
}

// one thread per (row, 32-value sub-block ib)
__global__ void dq_iq1_s(const block_iq1_s* __restrict__ x, int64_t nsub, int64_t blocks_per_row, __half* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsub) return;
    const int64_t b = i / 8;
    const int ib = (int) (i % 8);
    const block_iq1_s& B = x[b];
    const float d = __half2float(B.d);
    const uint16_t qh = B.qh[ib];
    const float dl = d * (2 * ((qh >> 12) & 7) + 1);
    const float delta = qh & 0x8000 ? -1.0f - IQ1S_DELTA : -1.0f + IQ1S_DELTA;
    float v[32];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[B.qs[4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * l + j] = dl * ((float) ((g >> (8 * j)) & 0xF) + delta);
            v[8 * l + 4 + j] = dl * ((float) ((g >> (8 * j + 4)) & 0xF) + delta);
        }
    }
    (void) blocks_per_row;
    store32(out + i * 32, v);
}

__global__ void dq_iq1_m(const block_iq1_m* __restrict__ x, int64_t nsub, __half* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsub) return;
    const int64_t b = i / 8;
    const int ib = (int) (i % 8);
    const block_iq1_m& B = x[b];
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(B.scales);
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = __half2float(scale.f16);
    const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
    const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
    const uint8_t* qs = B.qs + 4 * ib;
    const uint8_t* qh = B.qh + 2 * ib;
    const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700),
                        qs[3] | ((qh[1] << 4) & 0x700)};
    const float delta[4] = {qh[0] & 0x08 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA, qh[0] & 0x80 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA,
                            qh[1] & 0x08 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA, qh[1] & 0x80 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA};
    float v[32];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[idx[l]];
        const float dl = l < 2 ? dl1 : dl2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * l + j] = dl * ((float) ((g >> (8 * j)) & 0xF) + delta[l]);
            v[8 * l + 4 + j] = dl * ((float) ((g >> (8 * j + 4)) & 0xF) + delta[l]);
        }
    }
    store32(out + i * 32, v);
}

__global__ void dq_iq2_xxs(const block_iq2_xxs* __restrict__ x, int64_t nsub, __half* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsub) return;
    const int64_t b = i / 8;
    const int ib = (int) (i % 8);
    const block_iq2_xxs& B = x[b];
    const float d = __half2float(B.d);
    const uint32_t a0 = (uint32_t) B.qs[4 * ib] | ((uint32_t) B.qs[4 * ib + 1] << 16);
    const uint32_t a1 = (uint32_t) B.qs[4 * ib + 2] | ((uint32_t) B.qs[4 * ib + 3] << 16);
    const float db = d * (0.5f + (float) (a1 >> 28)) * 0.25f;
    float v[32];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t g = iq2xxs_grid[(a0 >> (8 * l)) & 0xFF];
        const uint8_t signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((g >> (8 * j)) & 0xFF);
            v[8 * l + j] = db * gv * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }
    }
    store32(out + i * 32, v);
}

// Q4_K / Q5_K (dense weights of the fast path): sub-block j of 32 values: the nibbles of qs[32 (j / 2) ..] (low for even j), scale
// and min get_scale_min_k4(j), Q5_K's fifth bit = bit j of qh[l]
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}
template <bool Q5>
__global__ void dq_qk(const uint8_t* __restrict__ x, int64_t nsub, __half* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsub) return;
    const int64_t b = i / 8;
    const int j = (int) (i % 8);
    float d, dmin;
    const uint8_t *scales, *qs, *qh = nullptr;
    if constexpr (Q5) {
        const block_q5_K& B = reinterpret_cast<const block_q5_K*>(x)[b];
        d = __low2float(B.dm); dmin = __high2float(B.dm); scales = B.scales; qs = B.qs; qh = B.qh;
    } else {
        const block_q4_K& B = reinterpret_cast<const block_q4_K*>(x)[b];
        d = __low2float(B.dm); dmin = __high2float(B.dm); scales = B.scales; qs = B.qs;
    }
    int sc, mn;
    scale_min_k4(j, scales, sc, mn);
    const float d1 = d * sc, m1 = dmin * mn;
    const uint8_t* q = qs + 32 * (j / 2);
    const int sh = (j & 1) * 4;
    float v[32];
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        int qv = (q[l] >> sh) & 0xF;
        if constexpr (Q5) qv += (qh[l] >> j) & 1 ? 16 : 0;
        v[l] = d1 * qv - m1;
    }
    store32(out + i * 32, v);
}

// The qwen35moe (Ornith) types of the q35 fast prompt path: dequantize_row_iq4_xs / iq3_xxs / iq3_s / q8_0 (ggml-quants.c),
// one thread per 32-value sub-block ib of a 256-block (Q8_0: one thread per 32-block)
__global__ void dq_iq4_xs(const block_iq4_xs* __restrict__ x, int64_t nsub, __half* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsub) return;
    const block_iq4_xs& B = x[i / 8];
    const int ib = (int) (i % 8);
    const int ls = ((B.scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((B.scales_h >> 2 * ib) & 3) << 4);
    const float dl = __half2float(B.d) * (float) (ls - 32);
    const uint8_t* qs = B.qs + 16 * ib;
    float v[32];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = dl * (float) kvalues_iq4nl[qs[j] & 0xf];
        v[j + 16] = dl * (float) kvalues_iq4nl[qs[j] >> 4];
    }
    store32(out + i * 32, v);
}

__global__ void dq_iq3_xxs(const block_iq3_xxs* __restrict__ x, int64_t nsub, __half* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsub) return;
    const block_iq3_xxs& B = x[i / 8];
    const int ib = (int) (i % 8);
    const uint8_t* qs = B.qs + 8 * ib;
    const uint8_t* sas = B.qs + QK_K / 4 + 4 * ib;
    const uint32_t aux = (uint32_t) sas[0] | ((uint32_t) sas[1] << 8) | ((uint32_t) sas[2] << 16) | ((uint32_t) sas[3] << 24);
    const float db = __half2float(B.d) * (0.5f + (float) (aux >> 28)) * 0.5f;
    float v[32];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
        const uint32_t g1 = iq3xxs_grid[qs[2 * l]], g2 = iq3xxs_grid[qs[2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * l + j] = db * (float) ((g1 >> (8 * j)) & 0xff) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            v[8 * l + j + 4] = db * (float) ((g2 >> (8 * j)) & 0xff) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
    }
    store32(out + i * 32, v);
}

__global__ void dq_iq3_s(const block_iq3_s* __restrict__ x, int64_t nsub, __half* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsub) return;
    const block_iq3_s& B = x[i / 8];
    const int ib = (int) (i % 8);
    const int sc = ib % 2 ? B.scales[ib / 2] >> 4 : B.scales[ib / 2] & 0xf;
    const float db = __half2float(B.d) * (float) (1 + 2 * sc);
    const uint8_t* qs = B.qs + 8 * ib;
    const uint8_t* sg = B.signs + 4 * ib;
    const int qh = B.qh[ib];
    float v[32];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t g1 = iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
        const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * l + j] = db * (float) ((g1 >> (8 * j)) & 0xff) * (sg[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            v[8 * l + j + 4] = db * (float) ((g2 >> (8 * j)) & 0xff) * (sg[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
    }
    store32(out + i * 32, v);
}

__global__ void dq_q8_0(const block_q8_0* __restrict__ x, int64_t nsub, __half* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsub) return;
    const block_q8_0& B = x[i];
    const float d = __half2float(B.d);
    float v[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) v[j] = d * (float) B.qs[j];
    store32(out + i * 32, v);
}

__global__ void gather_kernel(const float* __restrict__ x, const int32_t* __restrict__ src, int N, __half* __restrict__ out) {
    const int r = blockIdx.y;
    const float* xr = x + (size_t) src[r] * N;
    __half2* o = reinterpret_cast<__half2*>(out + (size_t) r * N);
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < N / 2; c += gridDim.x * blockDim.x) {
        const float2 f = reinterpret_cast<const float2*>(xr)[c];
        o[c] = __floats2half2_rn(f.x, f.y);
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gu, int FF, float L, __half* __restrict__ h) {
    const int r = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < FF; j += gridDim.x * blockDim.x) {
        const float g = fminf(gu[(size_t) r * 2 * FF + j], L);
        const float u = fminf(fmaxf(gu[(size_t) r * 2 * FF + FF + j], -L), L);
        h[(size_t) r * FF + j] = __float2half_rn(g / (1.0f + expf(-g)) * u);
    }
}

__global__ void scatter_kernel(const float* __restrict__ y, const int32_t* __restrict__ dst, int N, float* __restrict__ parts) {
    const int r = blockIdx.y;
    const float4* s = reinterpret_cast<const float4*>(y + (size_t) r * N);
    float4* d = reinterpret_cast<float4*>(parts + (size_t) dst[r] * N);
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < N / 4; c += gridDim.x * blockDim.x) d[c] = s[c];
}

__global__ void convert_kernel(const float* __restrict__ x, int64_t n2, __half2* __restrict__ out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += (int64_t) gridDim.x * blockDim.x) {
        const float2 f = reinterpret_cast<const float2*>(x)[i];
        out[i] = __floats2half2_rn(f.x, f.y);
    }
}

__global__ void __launch_bounds__(256) hc_rowscale_kernel(const float* __restrict__ R, int n_tot, float eps, const float* __restrict__ raw,
                                                          int n_mix, float* __restrict__ mixes) {
    const int t = blockIdx.x;
    const float4* r = reinterpret_cast<const float4*>(R + (size_t) t * n_tot);
    float s = 0.f;
    for (int i = threadIdx.x; i < n_tot / 4; i += 256) {
        const float4 v = r[i];
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float red[8];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < 8 ? red[threadIdx.x] : 0.f;
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        s = __shfl_sync(0xffffffffu, s, 0);
        const float sc = 1.0f / sqrtf(s / (float) n_tot + eps);
        if (threadIdx.x < n_mix) mixes[(size_t) t * n_mix + threadIdx.x] = raw[(size_t) t * n_mix + threadIdx.x] * sc;
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds_pf_f16 ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

bool pf16_type_ok(int type) noexcept { return type == 19 || type == 29 || type == 16; }
bool pf16_dense_ok(int type) noexcept { return type == 12 || type == 13; }
bool pf16_decoder_ok(int type) noexcept { return pf16_type_ok(type) || pf16_dense_ok(type) || type == 23 || type == 18 || type == 21 || type == 8; }

void pf16_dequant(int type, const void* w, int64_t rows, int64_t cols, __half* out, cudaStream_t s) {
    const int64_t nsub = rows * (cols / 32);
    const int T = 256;
    const unsigned grid = (unsigned) ((nsub + T - 1) / T);
    switch (type) {
        case 19: dq_iq1_s<<<grid, T, 0, s>>>((const block_iq1_s*) w, nsub, cols / 256, out); break;
        case 29: dq_iq1_m<<<grid, T, 0, s>>>((const block_iq1_m*) w, nsub, out); break;
        case 16: dq_iq2_xxs<<<grid, T, 0, s>>>((const block_iq2_xxs*) w, nsub, out); break;
        case 12: dq_qk<false><<<grid, T, 0, s>>>((const uint8_t*) w, nsub, out); break;
        case 13: dq_qk<true><<<grid, T, 0, s>>>((const uint8_t*) w, nsub, out); break;
        case 23: dq_iq4_xs<<<grid, T, 0, s>>>((const block_iq4_xs*) w, nsub, out); break;
        case 18: dq_iq3_xxs<<<grid, T, 0, s>>>((const block_iq3_xxs*) w, nsub, out); break;
        case 21: dq_iq3_s<<<grid, T, 0, s>>>((const block_iq3_s*) w, nsub, out); break;
        case 8: dq_q8_0<<<grid, T, 0, s>>>((const block_q8_0*) w, nsub, out); break;
        default: throw std::runtime_error("ds_pf_f16: no FP16 decoder for type " + std::to_string(type));
    }
    check("dequant");
}

void pf16_gather(const float* x, const int32_t* src, int n, int N, __half* out, cudaStream_t s) {
    if (n <= 0) return;
    gather_kernel<<<dim3((N / 2 + 255) / 256, n), 256, 0, s>>>(x, src, N, out);
    check("gather");
}

void pf16_swiglu(const float* gu, int n, int FF, float clamp, __half* h, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_kernel<<<dim3((FF + 255) / 256, n), 256, 0, s>>>(gu, FF, clamp, h);
    check("swiglu");
}

void pf16_scatter(const float* y, const int32_t* dst, int n, int N, float* parts, cudaStream_t s) {
    if (n <= 0) return;
    scatter_kernel<<<dim3((N / 4 + 255) / 256, n), 256, 0, s>>>(y, dst, N, parts);
    check("scatter");
}

void pf_hc_rowscale(const float* R, int n_tot, int n_rows, float eps, const float* raw, int n_mix, float* mixes, cudaStream_t s) {
    if (n_rows <= 0) return;
    if (n_mix > 32 || n_tot % 4) throw std::runtime_error("pf_hc_rowscale: bad shape");
    hc_rowscale_kernel<<<n_rows, 256, 0, s>>>(R, n_tot, eps, raw, n_mix, mixes);
    check("hc rowscale");
}

void pf16_convert(const float* x, int64_t n_values, __half* out, cudaStream_t s) {
    if (n_values <= 0) return;
    const int64_t n2 = n_values / 2;
    convert_kernel<<<(unsigned) std::min<int64_t>((n2 + 255) / 256, 65535), 256, 0, s>>>(x, n2, reinterpret_cast<__half2*>(out));
    check("convert");
}

}  // namespace kurhah::ds
