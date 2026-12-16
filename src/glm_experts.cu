// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// GLM-5.3-Flash routed experts on the GPU (see glm_experts.h).
//
// Transcribed arithmetic (MIT, third_party/README.md):
//  - vec_dot_iq3_xxs_q8_1, vec_dot_iq4_xs_q8_1, vec_dot_q4_K_q8_1 (+ _impl_vmmq, k_scale_min), vec_dot_q6_K_q8_1
//    (+ _impl_mmvq) and get_int_b2 / get_int_b4 / unpack_ksigns / get_int_from_table_16: Strata's
//    third_party/strata/src/kernels/cuda/iq_kernels.cu (themselves llama.cpp ggml-cuda/vecdotq.cuh);
//  - vec_dot_q5_K_q8_1 (+ _impl_vmmq): llama.cpp ggml-cuda/vecdotq.cuh at commit 1cbfdd014 (Ornith NextN layer);
//  - vec_dot_q3_K_q8_1 (+ _impl_mmvq): llama.cpp ggml-cuda/vecdotq.cuh at the commit of third_party/ggml/VERSION.txt
//    (Strata's grouped kernels have no Q3_K gate/up nor Q4_K down: this pair exists for the MTP layer only);
//  - row_dot (one warp per row, call k = lane + 32 j, xor-shuffle tree 16..1), native_gu_kernel, native_down_kernel and
//    the SwiGLU + q8_1 pass (swiglu_q8_1_entries_kernel / q8_1_store, with q8_1_finite.hpp's helpers): the same file.
//    The vendored multi-column variants are bitwise equal to these simple forms (Strata's iq_multi_parity), so the
//    simple forms are the reference arithmetic; tools/glm_experts_check.cpp memcmp's against native_expert_grouped.
// New here: the SwiGLU clamp (llama.cpp ggml-cpu/ops.cpp ggml_compute_forward_swiglu_clamp_f32: gate = min(gate, L),
// up = clamp(up, -L, L), silu(gate) * up; with L = +inf this is the vendored expression bit for bit) and the Q6_K /
// Q3_K / Q4_K pairs. No --use_fast_math: the intrinsics of the SwiGLU are explicit (SwigluExp), everything else is IEEE.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "glm_experts.h"
#include "glm_experts_gq.h"
#include "sm75_paths.h"
#include "strata/kernels/q8_1_finite.hpp"

namespace kurhah::glm {
namespace {

using strata::kernels::q8_1_ds;
using strata::kernels::q8_1_finite;
using strata::kernels::q8_1_quant;

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }
__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// ---------------------------------------------------------------- the dot products
__device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = __dp4a(grid_l, u0, sumi);
        sumi = __dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    // llama.cpp ggml-cuda/vecdotq.cuh vec_dot_iq3_s_q8_1 (commit 1cbfdd014, MIT; verbatim integer chain; Ornith IQ3_S down)
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                        iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = __dp4a(grid_l, u0, sumi);
        sumi = __dp4a(grid_h, u1, sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq4_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = __dp4a(v.x, u0, sumi);
        sumi = __dp4a(v.y, u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
    return d * sumi;
}

constexpr int VDR_Q4_K = 2, VDR_Q6_K = 1, VDR_Q3_K = 1;

__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(const int* __restrict__ v, const int* __restrict__ u,
                                                             const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m,
                                                             const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = __dp4a(v1i, u[2 * i + 1], __dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i + 1], __dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);   // the min times the sum of the QUANTIZED activations
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}
__device__ __forceinline__ void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = (const uint16_t*) scales8;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
__device__ __forceinline__ float vec_dot_q4_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_K* bq4_K = (const block_q4_K*) vbq + kbx;
    int v[2];
    int u[2 * QR4_K];
    float d8[QR4_K];
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int* q4 = (const int*) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];
    uint16_t aux[2];
    k_scale_min(bq4_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}

// llama.cpp ggml-cuda/vecdotq.cuh vec_dot_q5_K_q8_1_impl_vmmq / vec_dot_q5_K_q8_1 (commit 1cbfdd014, MIT; verbatim integer chain)
constexpr int VDR_Q5_K = 2;
__device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(const int* __restrict__ vl, const int* __restrict__ vh,
                                                             const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                             const uint8_t* __restrict__ m, const half2& dm5,
                                                             const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = __dp4a(v0i, u[2 * i + 0], __dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i + 0], __dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}
__device__ __forceinline__ float vec_dot_q5_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
    int vl[2];
    int vh[2];
    int u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    uint16_t aux[2];
    k_scale_min(bq5_K->scales, bq8_offset, aux);   // the same scale/min unpack as q4_K (verbatim in ggml)
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, bq5_K->dm, d8);
}

__device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmvq(const int vl, const int vh, const int* __restrict__ u,
                                                             const int8_t* __restrict__ scales, const float d,
                                                             const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);   // vi = (vil | vih) - 32
        sumf += d8[i] * (__dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}
__device__ __forceinline__ float vec_dot_q6_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q6_K* bq6_K = (const block_q6_K*) vbq + kbx;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int vl = get_int_b2(bq6_K->ql, iqs);
    const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const int8_t* scales = bq6_K->scales + scale_offset;
    int u[QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, __half2float(bq6_K->d), d8);
}

// llama.cpp vecdotq.cuh vec_dot_q3_K_q8_1_impl_mmvq / vec_dot_q3_K_q8_1 (the integer chain verbatim)
__device__ __forceinline__ float vec_dot_q3_K_q8_1_impl_mmvq(const int& vl, const int& vh, const int* __restrict__ u,
                                                             const uint8_t* __restrict__ scales, const int& scale_offset,
                                                             const float& d3, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % (QK_K / 32);
        const int sc_shift_low = 4 * (isc / (QK_K / 32));
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xF;
        const int isc_high = isc % (QK_K / 64);
        const int sc_shift_high = 2 * (isc / (QK_K / 64));
        const int sc_high = ((scales[(QK_K / 32) + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (__dp4a(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}
__device__ __forceinline__ float vec_dot_q3_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q3_K* bq3_K = (const block_q3_K*) vbq + kbx;
    const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
    const float d = __half2float(bq3_K->d);
    const int vl = get_int_b2(bq3_K->qs, iqs);
    const int vh = ~get_int_b2(bq3_K->hmask, iqs % (QI3_K / 2)) >> bq8_offset;   // inverted: 0/1 -> 4/0 subtracted
    int u[QR3_K];
    float d8[QR3_K];
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }
    return vec_dot_q3_K_q8_1_impl_mmvq(vl, vh, u, bq3_K->scales, scale_offset, d, d8);
}

// ---------------------------------------------------------------- DeepSeek V4.1 expert types (UD-IQ1_M / IQ1_S / IQ2_XXS)
// vec_dot_q2_K_q8_1 (+ _impl_mmvq), vec_dot_iq2_xxs_q8_1, vec_dot_iq2_xs_q8_1, vec_dot_iq2_s_q8_1, vec_dot_iq1_s_q8_1:
// llama.cpp ggml-cuda/vecdotq.cuh as vendored in third_party/strata/llama.cpp (sha256 in the manifest; these five
// functions are textually identical in llama.cpp b9acf138), transcribed with ggml_cuda_dp4a -> __dp4a only. The order of
// every integer and float operation is ggml's; tools/ds_experts_check.cu compares them bit for bit with ggml's own
// functions compiled the way llama.cpp compiles them (-use_fast_math).
// vec_dot_iq1_m_q8_1: the same, from third_party/ggml_ref/vecdotq.cuh (VDR_IQ1_M_Q8_1_MMVQ 1, QI1_M 8: one call per
// q8_1 block of 32 values, like IQ1_S's calls but with per-16-value sums and the super scale of the four scale words).
constexpr int VDR_Q2_K = 1, VDR_IQ2_XXS = 2, VDR_IQ2_XS = 2, VDR_IQ2_S = 2, VDR_IQ1_S = 1, VDR_IQ1_M = 1;

__device__ __forceinline__ float vec_dot_q2_K_q8_1_impl_mmvq(const int& v, const int* __restrict__ u,
                                                             const uint8_t* __restrict__ scales, const half2& dm2,
                                                             const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int sc = scales[2 * i];
        const int vi = (v >> (2 * i)) & 0x03030303;
        sumf_d += d8[i] * (__dp4a(vi, u[i], 0) * (sc & 0xF));
        int m = sc >> 4;   // fill int with 4x m
        m |= m << 8;
        m |= m << 16;
        sumf_m += d8[i] * __dp4a(m, u[i], 0);   // the constant part times the sum of the q8_1 values
    }
    const float2 dm2f = __half22float2(dm2);
    return dm2f.x * sumf_d - dm2f.y * sumf_m;
}
__device__ __forceinline__ float vec_dot_q2_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_K* bq2_K = (const block_q2_K*) vbq + kbx;
    const int bq8_offset = QR2_K * (iqs / QI8_1);
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
    const uint8_t* scales = bq2_K->scales + scale_offset;
    const int v = get_int_b4(bq2_K->qs, iqs);
    int u[QR2_K];
    float d8[QR2_K];
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }
    return vec_dot_q2_K_q8_1_impl_mmvq(v, u, scales, bq2_K->dm, d8);
}

__device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xxs_grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = __dp4a(grid0, u0, sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = __dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;   // (scale * 2 + 1)
    sumi = sumi * ls / 8;             // (sumi * scale + sumi / 2) / 4
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = __dp4a(grid_l, u0, sumi0);
            sumi0 = __dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = __dp4a(grid_l, u0, sumi1);
            sumi1 = __dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*) (iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = __dp4a(grid_l, u0, sumi0);
            sumi0 = __dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = __dp4a(grid_l, u0, sumi1);
            sumi1 = __dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq1_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = __dp4a(grid0, u0, sumi);
        sumi = __dp4a(grid1, u1, sumi);
    }
    const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    const float2 ds = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x * sumi + ds.y * delta);
}

__device__ __forceinline__ float vec_dot_iq1_m_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = __dp4a(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = __dp4a(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = __dp4a(u0, 0x01010101, sumy);
        sumy = __dp4a(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;   // the fp16 super scale: the top nibble of each of the four scale words
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block, step = the iqs stride between calls (Strata's Fmt<T>; for ggml's
// types ipb = qi / vdr and step = vdr, so call k reads block k / ipb at iqs = vdr * (k % ipb), as ggml's MMVQ does).
template <int TY> struct Fmt;
template <> struct Fmt<10> { static constexpr int qk = 256, ipb = QI2_K / VDR_Q2_K, step = VDR_Q2_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_K_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<16> { static constexpr int qk = 256, ipb = QI2_XXS / VDR_IQ2_XXS, step = VDR_IQ2_XXS;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<17> { static constexpr int qk = 256, ipb = QI2_XS / VDR_IQ2_XS, step = VDR_IQ2_XS;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<19> { static constexpr int qk = 256, ipb = QI1_S / VDR_IQ1_S, step = VDR_IQ1_S;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_s_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<29> { static constexpr int qk = 256, ipb = QI1_M / VDR_IQ1_M, step = VDR_IQ1_M;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_m_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<22> { static constexpr int qk = 256, ipb = QI2_S / VDR_IQ2_S, step = VDR_IQ2_S;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_s_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<21> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_s_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<12> { static constexpr int qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_K_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<13> { static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<14> { static constexpr int qk = 256, ipb = QI6_K / VDR_Q6_K, step = VDR_Q6_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q6_K_q8_1(v, y, kbx, iqs); } };
template <> struct Fmt<11> { static constexpr int qk = 256, ipb = QI3_K / VDR_Q3_K, step = VDR_Q3_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q3_K_q8_1(v, y, kbx, iqs); } };

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided (Strata row_dot).
template <int TY>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

constexpr int kRowsPerBlock = 8;   // one warp per row, 256 threads

// MmvqOrder::Col1: llama.cpp mul_mat_vec_q<type, ncols_dst = 1> on the GENERIC parameter table (NVIDIA sm_80 and newer:
// calc_nwarps = 4), the kernel MUL_MAT_ID runs for ONE token. Thread tid = 32 * warp + lane of the row's 4 warps
// accumulates calls k = tid, tid + 128, ... (kbx = tid / (qi/vdr) + j * blocks_per_iter, kqs = vdr * (tid % (qi/vdr)));
// warp 0 then adds the partial sums of warps 1, 2, 3 in that order (tmp_shared[l]) and reduces with the xor tree 16..1
// (warp_reduce_sum). rows_per_cuda_block (1, or 4 with small_k) only changes which rows share a block, not a row's bits.
constexpr int kCol1Threads = 128, kCol1RowsPerBlock = 256 / kCol1Threads;
template <int TY>
__device__ __forceinline__ float row_dot_col1(const uint8_t* row, const block_q8_1* x, int nb, int tid,
                                              float (*sh)[32] /* this row's [3][32] */) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = tid; k < nb * F::ipb; k += kCol1Threads) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    const int w = tid >> 5, lane = tid & 31;
    if (w > 0) sh[w - 1][lane] = s;
    __syncthreads();
    if (w == 0) {
#pragma unroll
        for (int l = 0; l < kCol1Threads / 32 - 1; ++l) s += sh[l][lane];
        s = warp_sum(s);
    }
    __syncthreads();
    return s;   // the row's value in warp 0
}

// Stage 1 (Strata native_gu_kernel): gate and up rows of every group's entries, fp32 into gate / up[e][n_ff].
template <int TG>
__global__ void __launch_bounds__(256) glm_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                     const int32_t* __restrict__ grp_start,
                                                     const int32_t* __restrict__ n_groups,
                                                     const int32_t* __restrict__ ent_tok,
                                                     const block_q8_1* __restrict__ xq, GlmExpertLayout L,
                                                     float* __restrict__ gate, float* __restrict__ up) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsPerBlock + warp;   // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s;
        }
    }
}

// ---------------------------------------------------------------- the prompt path's decode-once form (MmvqOrder::Moe)
// vec_dot_iq1_s_q8_1 / vec_dot_iq2_xxs_q8_1 split in two: the weight half of a call (grid lookups, signs, scale) decoded once
// into registers, then for each of up to NT entries the activation half (the dp4a chain and the float epilogue written as in
// the single function: the same integer sum, the same float expression). A warp still owns one row, lane j makes the calls
// j, j + 32, ... in order for every entry and the xor tree reduces each entry's sum: every entry's value is row_dot's, bit
// for bit (tools/ds_experts_check.cu, section D). Only the prompt path uses it (entries per expert >> 1).
template <int TY> struct Dec;
template <> struct Dec<19> {   // IQ1_S, call = (block kbx, 32 values iqs)
    int g0[4], g1[4];
    float d1q, delta;
    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs) {
        const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
        const int qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq1->qh[iqs];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
            g0[l0 / 2] = (grid >> 0) & 0x0F0F0F0F;
            g1[l0 / 2] = (grid >> 4) & 0x0F0F0F0F;
        }
        d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    }
    __device__ __forceinline__ float dot(const block_q8_1* __restrict__ bq8_1, int iqs) const {
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi = __dp4a(g0[l0 / 2], u0, sumi);
            sumi = __dp4a(g1[l0 / 2], u1, sumi);
        }
        const float2 ds = __half22float2(bq8_1[iqs].ds);
        return d1q * (ds.x * sumi + ds.y * delta);
    }
};
template <> struct Dec<16> {   // IQ2_XXS, call = (block kbx, 64 values iqs .. iqs + 1)
    int g0[4], g1[4];
    int ls;
    float dw;
    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2*) iq2xxs_grid)[aux8[k0 / 2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            g0[k0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            g1[k0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        ls = aux32 >> 27 | 1;
        dw = __half2float(bq2->d);
    }
    __device__ __forceinline__ float dot(const block_q8_1* __restrict__ bq8_1, int iqs) const {
        int sumi = 0;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
            sumi = __dp4a(g0[k0 / 2], u0, sumi);
            const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
            sumi = __dp4a(g1[k0 / 2], u1, sumi);
        }
        sumi = sumi * ls / 8;
        const float d = dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};
// IQ1_M: vec_dot_iq1_m_q8_1 split the same way. The weight half: the four grid lookups (int j pair), the four deltas
// (from the qh nibbles), the super scale and the two sub-scales of the call; the activation half: the dp4a chains, the
// byte sums sumy (ggml's delta * sumy terms) and the float epilogue, in ggml's order.
template <> struct Dec<29> {   // IQ1_M, call = (block kbx, 32 values iqs)
    int g0[4], g1[4];
    float dl[4];
    float sup;
    int sc0, sc1;
    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs) {
        const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
        const int qs_packed = get_int_b4(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
            g0[l0 / 2] = (grid >> 0) & 0x0F0F0F0F;
            g1[l0 / 2] = (grid >> 4) & 0x0F0F0F0F;
            dl[l0 / 2] = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint16_t* sc = (const uint16_t*) bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        sup = __half2float(scale.f16);
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    }
    __device__ __forceinline__ float dot(const block_q8_1* __restrict__ bq8_1, int iqs) const {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi[l0 / 4] = __dp4a(g0[l0 / 2], u0, sumi[l0 / 4]);
            sumi[l0 / 4] = __dp4a(g1[l0 / 2], u1, sumi[l0 / 4]);
            int sumy = 0;
            sumy = __dp4a(u0, 0x01010101, sumy);
            sumy = __dp4a(u1, 0x01010101, sumy);
            sumf[l0 / 4] += dl[l0 / 2] * sumy;
        }
        const float d = sup * __low2float(bq8_1[iqs].ds);
        return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
    }
};
// IQ2_XS / IQ2_S: the same activation half (two partial sums, the scale pair, (sumi0 ls0 + sumi1 ls1 + (sumi0 + sumi1) / 2) / 4)
struct DecIq2Pair {
    int gl[4], gh[4];
    int ls0, ls1;
    float dw;
    __device__ __forceinline__ float dot(const block_q8_1* __restrict__ bq8_1, int iqs) const {
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
            if (l0 < 4) {
                sumi0 = __dp4a(gl[l0 / 2], u0, sumi0);
                sumi0 = __dp4a(gh[l0 / 2], u1, sumi0);
            } else {
                sumi1 = __dp4a(gl[l0 / 2], u0, sumi1);
                sumi1 = __dp4a(gh[l0 / 2], u1, sumi1);
            }
        }
        const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};
template <> struct Dec<17> : DecIq2Pair {   // IQ2_XS
    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
        const uint16_t* q2 = (const uint16_t*) &q2_packed;
        ls0 = bq2->scales[iqs / 2] & 0x0F;
        ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = ((const uint2*) iq2xs_grid)[q2[l0 / 2] & 0x1FF];
            const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            gl[l0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            gh[l0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        dw = __half2float(bq2->d);
    }
};
template <> struct Dec<22> : DecIq2Pair {   // IQ2_S
    __device__ __forceinline__ void load(const void* vbq, int kbx, int iqs) {
        const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
        ls0 = bq2->scales[iqs / 2] & 0x0F;
        ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int* grid_pos = (const int*) (iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            gl[l0 / 2] = __vsub4(grid_pos[0] ^ signs0, signs0);
            gh[l0 / 2] = __vsub4(grid_pos[1] ^ signs1, signs1);
        }
        dw = __half2float(bq2->d);
    }
};
template <int TY> struct has_dec { static constexpr bool value = false; };
template <> struct has_dec<19> { static constexpr bool value = true; };
template <> struct has_dec<16> { static constexpr bool value = true; };
template <> struct has_dec<17> { static constexpr bool value = true; };
template <> struct has_dec<22> { static constexpr bool value = true; };
template <> struct has_dec<29> { static constexpr bool value = true; };

// Prompt-only tensor-core variants for Ornith's expert formats.  Decode-once uses Dec<TY>
// and remains restricted to has_dec; these formats only participate in the row MMA path.
template <int TY> struct has_mma { static constexpr bool value = has_dec<TY>::value; };
// IQ1_M has no tensor-core form: its epilogue needs the activation's byte sums per 8 values (delta * sumy, a float term
// that is no integer product of the weights), so the MMA's integer sums alone do not give ggml's bits. A request for
// the MMA (tile < 0) takes the row kernel for IQ1_M; the decode-once form (tile > 1) is Dec<29>.
template <> struct has_mma<29> { static constexpr bool value = false; };
template <> struct has_mma<18> { static constexpr bool value = true; };
template <> struct has_mma<21> { static constexpr bool value = true; };
template <> struct has_mma<23> { static constexpr bool value = true; };

// ---------------------------------------------------------------- the prompt path's tensor-core form (MmvqOrder::Moe)
// Same bits as row_dot / row_dot_dec, for the four decode-once types. A call of these types is 32 weight values against one
// q8_1 block (call c reads q8_1 block c); its integer sum (IQ2_XS / IQ2_S: the two 16-value halves) is an exact int32
// whichever unit adds the int8 x int8 products: here mma.sync m16n8k32 (m16n8k16 for the halves) .s8.s8.s32 computes it
// for 16 rows x 8 entries at once, from the same decoded int8 weights (the ints of Dec<TY>::load, computed the same way).
// Everything after the integer sum is the warp kernel's float arithmetic in its order: the call's epilogue written as in
// the single function (same expression, same compile options: this file), lane j's chain s = 0, s += dot(call j),
// s += dot(call j + 32), ... and the xor tree 16..1 of warp_sum (float addition is commutative: x_a + x_b and x_b + x_a
// are the same bits, so the tree's pairs may be added by any thread).
// tools/ds_experts_check.cu section D compares it with the row kernel bit for bit.
// sm_80+ only: below sm_80 the host never launches these kernels (sm75_paths() takes the scalar row kernel), so the sm_75 bodies
// are unreachable and only have to compile.
__device__ __forceinline__ void mma_s8_k32(int (&d)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#else
    __trap();
#endif
}
__device__ __forceinline__ void mma_s8_k16(int (&d)[4], int a0, int a1, int b0) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(0));
#else
    __trap();
#endif
}
__device__ __forceinline__ int byte_of(int v, int b) { return (v >> (8 * b)) & 0xFF; }

// Mma<TY>: ints(q) = the call's ints q and q + 4 (int i of a call comes from grid lookup i / 2, half i % 2, as in Dec<TY>);
// scale = the weight-side scalars of Dec<TY>::load; epi = the end of Dec<TY>::dot from the integer sum(s) on.
// The grid table is read from a shared-memory copy (`tab`, filled by Mma<TY>::fill): threads q and q ^ 1 need the same two
// lookups (q / 2 and q / 2 + 2), so each makes one (q even: q / 2, q odd: q / 2 + 2) and they swap the half the other needs
// (one shuffle). The integer values are those of the global table, bit for bit.
__device__ __forceinline__ int ldg_int_b2(const void* x, const int& i32) {   // get_int_b2 through the read-only path
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = __ldg(x16 + 2 * i32 + 0) << 0;
    x32 |= __ldg(x16 + 2 * i32 + 1) << 16;
    return x32;
}
#ifndef KURHAH_MMA_SHUFFLE
#define KURHAH_MMA_SHUFFLE 0
#endif
#ifndef KURHAH_MMA_SMEM_TAB
#define KURHAH_MMA_SMEM_TAB 0
#endif
// build-time variants (microbenchmark 2026-10-20, 8 experts x 40 entries: both SLOWER than the default, kept for the record):
// one grid lookup per thread + pair shuffle (IQ1_S 4.6 -> 4.9 us per entry-expert), grid table copied to shared memory (-> 6.5)
constexpr bool kMmaPairShuffle = KURHAH_MMA_SHUFFLE, kMmaSmemTab = KURHAH_MMA_SMEM_TAB;
template <int TY> struct Mma;
template <> struct Mma<19> {   // IQ1_S
    static constexpr bool halves = false;
    static constexpr int tab_words = NGRID_IQ1S;
    __device__ __forceinline__ static const uint32_t* src() { return (const uint32_t*) iq1s_grid_gpu; }
    struct S { float d1q, delta; };
    __device__ __forceinline__ static void ints(const void* vbq, int kbx, int iqs, int q, const uint32_t* tab, int& v0, int& v1, S& s) {
        const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
        const int qs_packed = ldg_int_b2(bq1->qs, iqs);
        const int qh = __ldg(&bq1->qh[iqs]);
        int gq, gq4;   // lookups q / 2 and q / 2 + 2 (l0 = 2 k)
        if constexpr (kMmaPairShuffle) {
            const int k = (q & 1) ? q / 2 + 2 : q / 2;   // this thread's lookup
            const int own = (int) tab[byte_of(qs_packed, k) | (((qh >> 3 * k) & 0x07) << 8)];
            const int other = __shfl_xor_sync(0xffffffffu, own, 1);
            gq = (q & 1) ? other : own;
            gq4 = (q & 1) ? own : other;
        } else {
            const int k = q / 2;
            gq = (int) tab[byte_of(qs_packed, k) | (((qh >> 3 * k) & 0x07) << 8)];
            gq4 = (int) tab[byte_of(qs_packed, k + 2) | (((qh >> 3 * (k + 2)) & 0x07) << 8)];
        }
        const int sh = (q & 1) ? 4 : 0;                                      // int i: grid >> 4 * (i % 2)
        v0 = (gq >> sh) & 0x0F0F0F0F;
        v1 = (gq4 >> sh) & 0x0F0F0F0F;
        s.d1q = __half2float(__ldg(&bq1->d)) * (((qh >> 11) & 0x0E) + 1);
        s.delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    }
    __device__ __forceinline__ static float epi(const S& s, int sumi, int, const half2& dsh) {
        const float2 ds = __half22float2(dsh);
        return s.d1q * (ds.x * sumi + ds.y * s.delta);
    }
};
// 8-byte grids (IQ2_XXS / IQ2_XS / IQ2_S): int i = half i % 2 (.x even, .y odd) of lookup i / 2, then its signs
struct MmaGrid64 {
    // own = this thread's lookup (q even: q / 2, q odd: q / 2 + 2); returns the raw halves for ints q and q + 4
    // kMmaPairShuffle off: lo = lookup q / 2, hi = lookup q / 2 + 2 read by this thread itself
    __device__ __forceinline__ static void pick(const uint2& lo, const uint2& hi, int q, uint32_t& gq, uint32_t& gq4) {
        gq = (q & 1) ? lo.y : lo.x;
        gq4 = (q & 1) ? hi.y : hi.x;
    }
    __device__ __forceinline__ static void swap(const uint2& own, int q, uint32_t& gq, uint32_t& gq4) {
        const uint32_t send = (q & 1) ? own.x : own.y;   // the half the partner needs
        const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 1);
        gq = (q & 1) ? recv : own.x;    // int q: lookup q / 2, half q % 2
        gq4 = (q & 1) ? own.y : recv;   // int q + 4: lookup q / 2 + 2, half q % 2
    }
};
template <> struct Mma<16> : MmaGrid64 {   // IQ2_XXS
    static constexpr bool halves = false;
    static constexpr int tab_words = 2 * 256;
    __device__ __forceinline__ static const uint32_t* src() { return (const uint32_t*) iq2xxs_grid; }
    struct S { int ls; float dw; };
    __device__ __forceinline__ static int sign(uint32_t g, uint32_t aux32, int i) {
        const int k0 = 2 * (i / 2);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        if (i & 1) {
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            return __vsub4(g ^ signs1, signs1);
        }
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        return __vsub4(g ^ signs0, signs0);
    }
    __device__ __forceinline__ static void ints(const void* vbq, int kbx, int iqs, int q, const uint32_t* tab, int& v0, int& v1, S& s) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
        const int q2 = ldg_int_b2(bq2->qs, iqs);
        const uint32_t aux32 = ldg_int_b2(bq2->qs, iqs + 1);
        uint32_t gq, gq4;
        if constexpr (kMmaPairShuffle) {
            const int k = (q & 1) ? q / 2 + 2 : q / 2;
            swap(((const uint2*) tab)[byte_of(q2, k)], q, gq, gq4);
        } else {
            pick(((const uint2*) tab)[byte_of(q2, q / 2)], ((const uint2*) tab)[byte_of(q2, q / 2 + 2)], q, gq, gq4);
        }
        v0 = sign(gq, aux32, q);
        v1 = sign(gq4, aux32, q + 4);
        s.ls = aux32 >> 27 | 1;
        s.dw = __half2float(__ldg(&bq2->d));
    }
    __device__ __forceinline__ static float epi(const S& s, int sumi, int, const half2& dsh) {
        sumi = sumi * s.ls / 8;
        const float d = s.dw * __low2float(dsh);
        return d * sumi;
    }
};
struct MmaIq2Pair : MmaGrid64 {
    static constexpr bool halves = true;
    struct S { int ls0, ls1; float dw; };
    __device__ __forceinline__ static float epi(const S& s, int sumi0, int sumi1, const half2& dsh) {
        const int sumi = (sumi0 * s.ls0 + sumi1 * s.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = s.dw * __low2float(dsh);
        return d * sumi;
    }
};
template <> struct Mma<17> : MmaIq2Pair {   // IQ2_XS
    static constexpr int tab_words = 2 * 512;
    __device__ __forceinline__ static const uint32_t* src() { return (const uint32_t*) iq2xs_grid; }
    __device__ __forceinline__ static uint32_t q16(int x, int y, int k) { return (uint32_t) (k < 2 ? x : y) >> (16 * (k & 1)) & 0xFFFF; }
    __device__ __forceinline__ static int sign(uint32_t g, uint32_t q16v, int i) {
        const uint32_t signs = unpack_ksigns(q16v >> 9);
        if (i & 1) {
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            return __vsub4(g ^ signs1, signs1);
        }
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        return __vsub4(g ^ signs0, signs0);
    }
    __device__ __forceinline__ static void ints(const void* vbq, int kbx, int iqs, int q, const uint32_t* tab, int& v0, int& v1, S& s) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
        const int x = ldg_int_b2(bq2->qs, iqs + 0), y = ldg_int_b2(bq2->qs, iqs + 1);
        uint32_t gq, gq4;
        if constexpr (kMmaPairShuffle) {
            const int k = (q & 1) ? q / 2 + 2 : q / 2;
            swap(((const uint2*) tab)[q16(x, y, k) & 0x1FF], q, gq, gq4);
        } else {
            pick(((const uint2*) tab)[q16(x, y, q / 2) & 0x1FF], ((const uint2*) tab)[q16(x, y, q / 2 + 2) & 0x1FF], q, gq, gq4);
        }
        v0 = sign(gq, q16(x, y, q / 2), q);
        v1 = sign(gq4, q16(x, y, q / 2 + 2), q + 4);
        const int sc = __ldg(&bq2->scales[iqs / 2]);
        s.ls0 = sc & 0x0F;
        s.ls1 = sc >> 4;
        s.dw = __half2float(__ldg(&bq2->d));
    }
};
template <> struct Mma<22> : MmaIq2Pair {   // IQ2_S
    static constexpr int tab_words = 2 * 1024;
    __device__ __forceinline__ static const uint32_t* src() { return (const uint32_t*) iq2s_grid; }
    __device__ __forceinline__ static int sign(uint32_t g, int signs_packed_32, int i) {
        const int sp = byte_of(signs_packed_32, i / 2);
        if (i & 1) {
            const int signs1 = __vcmpne4(((sp & 0x30) << 3) | ((sp & 0xC0) << 17), 0x00000000);
            return __vsub4(g ^ signs1, signs1);
        }
        const int signs0 = __vcmpne4(((sp & 0x03) << 7) | ((sp & 0x0C) << 21), 0x00000000);
        return __vsub4(g ^ signs0, signs0);
    }
    __device__ __forceinline__ static void ints(const void* vbq, int kbx, int iqs, int q, const uint32_t* tab, int& v0, int& v1, S& s) {
        const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
        const int qs_packed = ldg_int_b2(bq2->qs, iqs / 2);
        const int qh = __ldg(&bq2->qh[iqs / 2]);
        const int signs_packed_32 = ldg_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        uint32_t gq, gq4;
        auto idx = [&](int k) { return byte_of(qs_packed, k) | ((qh << (8 - 2 * k)) & 0x300); };
        if constexpr (kMmaPairShuffle) {
            const int k = (q & 1) ? q / 2 + 2 : q / 2;
            swap(((const uint2*) tab)[idx(k)], q, gq, gq4);
        } else {
            pick(((const uint2*) tab)[idx(q / 2)], ((const uint2*) tab)[idx(q / 2 + 2)], q, gq, gq4);
        }
        v0 = sign(gq, signs_packed_32, q);
        v1 = sign(gq4, signs_packed_32, q + 4);
        const int sc = __ldg(&bq2->scales[iqs / 2]);
        s.ls0 = sc & 0x0F;
        s.ls1 = sc >> 4;
        s.dw = __half2float(__ldg(&bq2->d));
    }
};

// Kurhah's exact integer MMA forms for the existing Ornith vecdot calls.
// Only the int8 dot changes implementation; integer postscaling and float epilogues retain their order.
template <> struct Mma<18> { // IQ3_XXS
    static constexpr bool halves = false;
    static constexpr int tab_words = 256;
    __device__ __forceinline__ static const uint32_t* src() { return (const uint32_t*) iq3xxs_grid; }
    struct S { float dw; int ls; };
    __device__ __forceinline__ static void ints(const void* vbq, int kb, int iqs, int q, const uint32_t* tab, int& v0, int& v1, S& s) {
        const auto* w = (const block_iq3_xxs*) vbq + kb;
        const int lo = get_int_b2(w->qs, iqs), hi = get_int_b2(w->qs, iqs + 1);
        const uint32_t aux = (uint32_t) get_int_b2(w->qs, QK_K / 16 + iqs / 2);
        const uint32_t mask = (q & 1) ? 0x80402010u : 0x08040201u;
        const int sign0 = __vcmpne4(unpack_ksigns(aux >> (7 * (q / 2))) & mask, 0);
        const int sign1 = __vcmpne4(unpack_ksigns(aux >> (7 * (q / 2 + 2))) & mask, 0);
        v0 = __vsub4((int) tab[byte_of(lo, q)] ^ sign0, sign0);
        v1 = __vsub4((int) tab[byte_of(hi, q)] ^ sign1, sign1);
        s.dw = __half2float(w->d); s.ls = aux >> 28;
    }
    __device__ __forceinline__ static float epi(const S& s, int sum, int, const half2& ds) {
        sum = (s.ls * sum + sum / 2) / 2;
        const float d = s.dw * __low2float(ds);
        return d * sum;
    }
};
template <> struct Mma<21> { // IQ3_S
    static constexpr bool halves = false;
    static constexpr int tab_words = 512;
    __device__ __forceinline__ static const uint32_t* src() { return (const uint32_t*) iq3s_grid; }
    struct S { float dw; int scale; };
    __device__ __forceinline__ static void ints(const void* vbq, int kb, int iqs, int q, const uint32_t* tab, int& v0, int& v1, S& s) {
        const auto* w = (const block_iq3_s*) vbq + kb;
        const int lo = get_int_b2(w->qs, iqs), hi = get_int_b2(w->qs, iqs + 1);
        const int qh = w->qh[iqs / 2], signs = get_int_b2(w->signs, iqs / 2);
        const int a = byte_of(signs, q / 2), b = byte_of(signs, q / 2 + 2);
        const int sign0 = (q & 1) ? __vcmpne4(((a & 0x30) << 3) | ((a & 0xC0) << 17), 0)
                                  : __vcmpne4(((a & 0x03) << 7) | ((a & 0x0C) << 21), 0);
        const int sign1 = (q & 1) ? __vcmpne4(((b & 0x30) << 3) | ((b & 0xC0) << 17), 0)
                                  : __vcmpne4(((b & 0x03) << 7) | ((b & 0x0C) << 21), 0);
        const int grid0 = (int) tab[byte_of(lo, q) | ((qh << (8 - q)) & 0x100)];
        const int grid1 = (int) tab[byte_of(hi, q) | ((qh << (4 - q)) & 0x100)];
        v0 = __vsub4(grid0 ^ sign0, sign0); v1 = __vsub4(grid1 ^ sign1, sign1);
        s.dw = __half2float(w->d);
        s.scale = 1 + 2 * ((w->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    }
    __device__ __forceinline__ static float epi(const S& s, int sum, int, const half2& ds) {
        sum *= s.scale;
        const float d = s.dw * __low2float(ds);
        return d * sum;
    }
};
template <> struct Mma<23> { // IQ4_XS
    static constexpr bool halves = false;
    static constexpr int tab_words = 4;
    __device__ __forceinline__ static const uint32_t* src() { return (const uint32_t*) kvalues_iq4nl; }
    struct S { float dw; int scale; };
    __device__ __forceinline__ static void ints(const void* vbq, int kb, int iqs, int q, const uint32_t* tab, int& v0, int& v1, S& s) {
        const auto* w = (const block_iq4_xs*) vbq + kb;
        const int2 vals = get_int_from_table_16(get_int_b4(w->qs, iqs + q), (const int8_t*) tab);
        v0 = vals.x; v1 = vals.y;
        const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        s.dw = __half2float(w->d); s.scale = ls - 32;
    }
    __device__ __forceinline__ static float epi(const S& s, int sum, int, const half2& ds) {
        sum *= s.scale;
        const float d = s.dw * __low2float(ds);
        return d * sum;
    }
};
// the block's copy of TY's grid table (every thread, then a barrier)
template <int TY>
__device__ __forceinline__ void mma_fill_tab(uint32_t* tab) {
    const uint32_t* g = Mma<TY>::src();
    for (int i = threadIdx.x; i < Mma<TY>::tab_words; i += blockDim.x) tab[i] = g[i];
    __syncthreads();
}
constexpr int kMmaTabWords = 2048;   // the largest table (IQ1_S 2048 x 4 B, IQ2_S 1024 x 8 B)

// The four warps of a block share 16 rows and 8 NTL entries and split the 32 lane chains: warp w makes the calls of lanes
// 8 w .. 8 w + 7, i.e. the 256-value blocks kb = w, w + 4, w + 8, ... (8 calls per block for these types), in the lane
// chains' own order, accumulating lane 8 w + i's chain in acc[i]. The tree's levels 16 and 8 then pair warps (w, w + 2)
// and (w, w + 1) through shared memory, levels 4, 2, 1 are warp 0's own registers.
constexpr int kMmaWarps = 4;

template <int TY, int NTL>
__device__ __forceinline__ void rows_mma(const uint8_t* w0, const uint8_t* w1, const block_q8_1* const (&xb)[NTL],
                                         const block_q8_1* const (&xe)[NTL][2], int nb, int ntl_live, int warp, int q,
                                         const uint32_t* tab, float (&acc)[8][NTL][4]) {
    using F = Fmt<TY>;
    using M = Mma<TY>;
    static_assert(F::ipb == 8, "a call per q8_1 block, 8 calls per 256-value block");
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][nt][j] = 0.0f;
    for (int kb = warp; kb < nb; kb += kMmaWarps) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = kb * 8 + i, iqs = F::step * i;
            int a00, a01, a10, a11;
            typename M::S s0, s1;
            M::ints(w0, kb, iqs, q, tab, a00, a01, s0);
            M::ints(w1, kb, iqs, q, tab, a10, a11, s1);
#pragma unroll
            for (int nt = 0; nt < NTL; ++nt) {
                if (nt >= ntl_live) continue;
                const int b0 = __ldg((const int*) xb[nt][c].qs + q), b1 = __ldg((const int*) xb[nt][c].qs + q + 4);
                const half2 dsA = __ldg(&xe[nt][0][c].ds), dsB = __ldg(&xe[nt][1][c].ds);
                if constexpr (M::halves) {
                    int d0[4], d1[4];
                    mma_s8_k16(d0, a00, a10, b0);
                    mma_s8_k16(d1, a01, a11, b1);
                    acc[i][nt][0] += M::epi(s0, d0[0], d1[0], dsA);
                    acc[i][nt][1] += M::epi(s0, d0[1], d1[1], dsB);
                    acc[i][nt][2] += M::epi(s1, d0[2], d1[2], dsA);
                    acc[i][nt][3] += M::epi(s1, d0[3], d1[3], dsB);
                } else {
                    int d[4];
                    mma_s8_k32(d, a00, a10, a01, a11, b0, b1);
                    acc[i][nt][0] += M::epi(s0, d[0], 0, dsA);
                    acc[i][nt][1] += M::epi(s0, d[1], 0, dsB);
                    acc[i][nt][2] += M::epi(s1, d[2], 0, dsA);
                    acc[i][nt][3] += M::epi(s1, d[3], 0, dsB);
                }
            }
        }
    }
}

// warp_sum's tree over the 32 lane chains held by the 4 warps (see above); the result in warp 0's acc[0]. Every thread of
// the block must call it (barriers). xs: [2][8][NTL * 4][32] floats of shared memory.
template <int NTL>
__device__ __forceinline__ void tree_mma(float (&acc)[8][NTL][4], float* xs, int warp, int lane) {
    constexpr int K = NTL * 4;
#define XS(half, i, k) xs[(((half) * 8 + (i)) * K + (k)) * 32 + lane]
    if (warp >= 2)
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int k = 0; k < K; ++k) XS(warp - 2, i, k) = acc[i][k / 4][k % 4];
    __syncthreads();
    if (warp < 2)   // level 16: lane l + lane l + 16
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int k = 0; k < K; ++k) acc[i][k / 4][k % 4] = acc[i][k / 4][k % 4] + XS(warp, i, k);
    __syncthreads();
    if (warp == 1)
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int k = 0; k < K; ++k) XS(0, i, k) = acc[i][k / 4][k % 4];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i)   // level 8
#pragma unroll
            for (int k = 0; k < K; ++k) acc[i][k / 4][k % 4] = acc[i][k / 4][k % 4] + XS(0, i, k);
#pragma unroll
        for (int o = 4; o > 0; o >>= 1)   // levels 4, 2, 1
#pragma unroll
            for (int i = 0; i < o; ++i)
#pragma unroll
                for (int k = 0; k < K; ++k) acc[i][k / 4][k % 4] = acc[i][k / 4][k % 4] + acc[i + o][k / 4][k % 4];
    }
#undef XS
    __syncthreads();   // xs is reused by the next pass
}

template <int TG, int NTL>
__global__ void __launch_bounds__(32 * kMmaWarps) glm_gu_mma_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                   const int32_t* __restrict__ grp_start,
                                                                   const int32_t* __restrict__ n_groups,
                                                                   const int32_t* __restrict__ ent_tok,
                                                                   const block_q8_1* __restrict__ xq, GlmExpertLayout L,
                                                                   float* __restrict__ gate, float* __restrict__ up) {
    __shared__ float xs[2 * 8 * NTL * 4 * 32];
    __shared__ uint32_t tab[kMmaSmemTab ? kMmaTabWords : 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g8 = lane >> 2, q = lane & 3;
    const int row0 = blockIdx.x * 16;   // 0 .. 2*n_ff, a tile never straddles gate / up (n_ff % 16 == 0)
    if (row0 >= 2 * L.n_ff) return;     // the whole block
    if constexpr (kMmaSmemTab) mma_fill_tab<TG>(tab);

    const bool is_up = row0 >= L.n_ff;
    const int rb = is_up ? row0 - (int) L.n_ff : row0;
    const size_t off0 = (is_up ? L.up_off : 0) + (size_t) (rb + g8) * L.gu_row, off1 = off0 + 8 * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xbk = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += 8 * NTL) {
            const block_q8_1* xb[NTL];
            const block_q8_1* xe[NTL][2];
#pragma unroll
            for (int nt = 0; nt < NTL; ++nt) {
                const int eb = e + nt * 8 + g8;
                xb[nt] = xq + (size_t) ent_tok[eb < e1 ? eb : e0] * xbk;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int ee = e + nt * 8 + 2 * q + h;
                    xe[nt][h] = xq + (size_t) ent_tok[ee < e1 ? ee : e0] * xbk;
                }
            }
            float acc[8][NTL][4];
            rows_mma<TG, NTL>(wr + off0, wr + off1, xb, xe, nb, (e1 - e + 7) / 8, warp, q, kMmaSmemTab ? tab : Mma<TG>::src(), acc);
            tree_mma<NTL>(acc, xs, warp, lane);
            if (warp == 0)
#pragma unroll
                for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ee = e + nt * 8 + 2 * q + (j & 1);
                        if (ee < e1) dst[(size_t) ee * L.n_ff + rb + g8 + (j >= 2 ? 8 : 0)] = acc[0][nt][j];
                    }
        }
    }
}

template <int TD, int NTL>
__global__ void __launch_bounds__(32 * kMmaWarps) glm_down_mma_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                     const int32_t* __restrict__ grp_start,
                                                                     const int32_t* __restrict__ n_groups,
                                                                     const int32_t* __restrict__ ent_dst,
                                                                     const block_q8_1* __restrict__ hq, GlmExpertLayout L,
                                                                     float* __restrict__ out) {
    __shared__ float xs[2 * 8 * NTL * 4 * 32];
    __shared__ uint32_t tab[kMmaSmemTab ? kMmaTabWords : 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g8 = lane >> 2, q = lane & 3;
    const int rb = blockIdx.x * 16;
    if (rb >= L.n_embd) return;
    if constexpr (kMmaSmemTab) mma_fill_tab<TD>(tab);

    const size_t off0 = L.down_off + (size_t) (rb + g8) * L.d_row, off1 = off0 + 8 * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hbk = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += 8 * NTL) {
            const block_q8_1* xb[NTL];
            const block_q8_1* xe[NTL][2];
#pragma unroll
            for (int nt = 0; nt < NTL; ++nt) {
                const int eb = e + nt * 8 + g8;
                xb[nt] = hq + (size_t) (eb < e1 ? eb : e0) * hbk;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int ee = e + nt * 8 + 2 * q + h;
                    xe[nt][h] = hq + (size_t) (ee < e1 ? ee : e0) * hbk;
                }
            }
            float acc[8][NTL][4];
            rows_mma<TD, NTL>(wr + off0, wr + off1, xb, xe, nb, (e1 - e + 7) / 8, warp, q, kMmaSmemTab ? tab : Mma<TD>::src(), acc);
            tree_mma<NTL>(acc, xs, warp, lane);
            if (warp == 0)
#pragma unroll
                for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ee = e + nt * 8 + 2 * q + (j & 1);
                        if (ee < e1) out[(size_t) ent_dst[ee] * L.n_embd + rb + g8 + (j >= 2 ? 8 : 0)] = acc[0][nt][j];
                    }
        }
    }
}

template <int TY, int NT>
__device__ __forceinline__ void row_dot_dec(const uint8_t* row, const block_q8_1* const* x, int nt, int nb, int lane, float* out) {
    using F = Fmt<TY>;
    float s[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        Dec<TY> w;
        w.load(row, kbx, iqs);
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < nt) s[t] += w.dot(x[t] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < nt) out[t] = warp_sum(s[t]);
}

template <int TG, int NT>
__global__ void __launch_bounds__(256) glm_gu_dec_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                         const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups,
                                                         const int32_t* __restrict__ ent_tok,
                                                         const block_q8_1* __restrict__ xq, GlmExpertLayout L,
                                                         float* __restrict__ gate, float* __restrict__ up) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsPerBlock + warp;   // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += NT) {
            const int nt = min(NT, e1 - e);
            const block_q8_1* xs[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) xs[t] = xq + (size_t) ent_tok[e + (t < nt ? t : 0)] * xb;
            float v[NT];
            row_dot_dec<TG, NT>(wr, xs, nt, nb, lane, v);
            if (lane == 0)
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (t < nt) dst[(size_t) (e + t) * L.n_ff + r] = v[t];
        }
    }
}

template <int TD, int NT>
__global__ void __launch_bounds__(256) glm_down_dec_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_dst,
                                                           const block_q8_1* __restrict__ hq, GlmExpertLayout L,
                                                           float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * kRowsPerBlock + warp;
    if (r >= L.n_embd) return;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += NT) {
            const int nt = min(NT, e1 - e);
            const block_q8_1* hs[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) hs[t] = hq + (size_t) (e + (t < nt ? t : 0)) * hb;
            float v[NT];
            row_dot_dec<TD, NT>(wr, hs, nt, nb, lane, v);
            if (lane == 0)
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (t < nt) out[(size_t) ent_dst[e + t] * L.n_embd + r] = v[t];
        }
    }
}

// ---------------------------------------------------------------- decode order, tables and activation in shared memory
// glm_gu_kernel / glm_down_kernel (MmvqOrder::Moe at one token, tile 0) read every grid lookup from global memory (a divergent
// gather: up to 32 sectors per load) and the token's q8_1 activation through L1 (36-byte blocks, lanes 8 apart: ~36 sectors per
// load), per warp and per row. Here the block copies the grid table (IQ1_S / IQ1_M: 2048 x u32; IQ2_XXS: 256 x u64) and the
// entry's activation into shared memory once, and each warp reads them from there. The arithmetic of every call is the one of
// the register form (vec_dot_iq1_s_q8_1 / vec_dot_iq1_m_q8_1 / vec_dot_iq2_xxs_q8_1 with the table as a parameter: the same
// integer chain, the same float expressions, the same per-lane call order and xor tree): bit for bit (tools/ds_experts_check).
constexpr int kSmActBlocks = 160;   // n_embd / 32 of the largest shape here (5120); larger shapes keep the register kernels
template <int TY> struct has_sm { static constexpr bool value = TY == 19 || TY == 29 || TY == 16; };

__device__ __forceinline__ float dot_iq1_s_t(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, int kbx, int iqs,
                                             const uint32_t* __restrict__ grid) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int g = grid[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = (g >> 0) & 0x0F0F0F0F;
        const int grid1 = (g >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = __dp4a(grid0, u0, sumi);
        sumi = __dp4a(grid1, u1, sumi);
    }
    const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    const float2 ds = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x * sumi + ds.y * delta);
}

__device__ __forceinline__ float dot_iq1_m_t(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, int kbx, int iqs,
                                             const uint32_t* __restrict__ grid) {
    const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int g = grid[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = (g >> 0) & 0x0F0F0F0F;
        const int grid1 = (g >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = __dp4a(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = __dp4a(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = __dp4a(u0, 0x01010101, sumy);
        sumy = __dp4a(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

__device__ __forceinline__ float dot_iq2_xxs_t(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, int kbx, int iqs,
                                               const uint64_t* __restrict__ grid) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = __dp4a(grid0, u0, sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = __dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

template <int TY> __device__ __forceinline__ float sm_dot(const void* v, const block_q8_1* y, int kbx, int iqs, const void* grid) {
    if constexpr (TY == 19) return dot_iq1_s_t(v, y, kbx, iqs, (const uint32_t*) grid);
    else if constexpr (TY == 29) return dot_iq1_m_t(v, y, kbx, iqs, (const uint32_t*) grid);
    else return dot_iq2_xxs_t(v, y, kbx, iqs, (const uint64_t*) grid);
}

// row_dot with the table in shared memory: the same call order (k = lane + 32 j, j ascending, added to s in that order) and
// the same xor tree. NC = the calls per lane, unrolled so that the loads of all of them are issued before the first dp4a.
template <int TY, int NC>
__device__ __forceinline__ float row_dot_sm(const uint8_t* row, const block_q8_1* x, int nb, int lane, const void* grid) {
    using F = Fmt<TY>;
    const int total = nb * F::ipb;
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const int k = lane + 32 * j;
        if (k < total) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            s += sm_dot<TY>(row, x + kbx * (F::qk / 32), kbx, iqs, grid);
        }
    }
    return warp_sum(s);
}

// The table (IQ1_S / IQ1_M: iq1s_grid_gpu; IQ2_XXS: iq2xxs_grid) and the activation of one entry are copied to shared memory by the
// whole block. Dynamic shared memory layout (kernel-local, bytes): [table | activation (kSmActBlocks blocks) | weight chunk].
template <int TY> struct SmTabT {
    static constexpr int ntab = TY == 16 ? 256 : NGRID_IQ1S;
    using T = std::conditional_t<TY == 16, uint64_t, uint32_t>;
};
constexpr size_t kSmActBytes = (size_t) kSmActBlocks * sizeof(block_q8_1);   // 5760, a multiple of 16
template <int TY> __host__ __device__ constexpr size_t sm_tab_bytes() { return (size_t) SmTabT<TY>::ntab * sizeof(typename SmTabT<TY>::T); }

template <int TY> __device__ __forceinline__ void sm_load_table(uint8_t* smem) {
    if constexpr (TY == 16) {
        uint64_t* t = (uint64_t*) smem;
        for (int i = threadIdx.x; i < 256; i += 256) t[i] = iq2xxs_grid[i];
    } else {
        uint32_t* t = (uint32_t*) smem;
        for (int i = threadIdx.x; i < NGRID_IQ1S; i += 256) t[i] = iq1s_grid_gpu[i];
    }
}

// the activation of one entry: n_blk blocks of 36 bytes = 9 ints each
__device__ __forceinline__ void sm_stage_act(block_q8_1* act, const block_q8_1* src, int n_blk) {
    for (int i = threadIdx.x; i < n_blk * 9; i += 256) ((int*) act)[i] = ((const int*) src)[i];
}

// the weight chunk of `rb` consecutive rows starting at byte `off0` of the blob (global), 16-byte vector loads where the chunk
// is aligned, the ragged head and tail through its 16-byte-aligned envelope: smem[0] = byte floor16(off0). Returns the byte
// offset of off0 inside the smem chunk (= off0 & 15). The blob is 256-byte aligned (arena), so floor16 is a real address.
__device__ __forceinline__ int sm_stage_weights(uint8_t* chunk, const uint8_t* blob, size_t off0, size_t nbytes) {
    const size_t A = off0 & ~(size_t) 15, E = off0 + nbytes, Ef = E & ~(size_t) 15;
    const uint4* src = (const uint4*) (blob + A);
    uint4* dst = (uint4*) chunk;
    const size_t nv = (Ef - A) / 16;
    for (size_t i = threadIdx.x; i < nv; i += 256) dst[i] = src[i];
    for (size_t i = Ef - A + threadIdx.x; i < E - A; i += 256) chunk[i] = blob[A + i];
    return (int) (off0 - A);
}

// Stage 1 (decode, shared-memory form, RB rows per block: RB/8 rows per warp): gate and up rows of every group. The weight chunk of
// a block is read once per group and reused by all of its entries (the T > 1 form). Per row the arithmetic is row_dot's.
template <int TG, int NC, int RB>
__global__ void __launch_bounds__(256) glm_gu_rb_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_tok,
                                                        const block_q8_1* __restrict__ xq, GlmExpertLayout L,
                                                        float* __restrict__ gate, float* __restrict__ up) {
    extern __shared__ __align__(16) uint8_t dsm[];
    using T = typename SmTabT<TG>::T;
    T* tab = (T*) dsm;
    block_q8_1* act = (block_q8_1*) (dsm + sm_tab_bytes<TG>());
    uint8_t* chunk = dsm + sm_tab_bytes<TG>() + kSmActBytes;
    sm_load_table<TG>(dsm);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * RB;                      // RB divides n_ff: the block is all gate or all up
    const bool is_up = r0 >= L.n_ff;
    const int rr0 = is_up ? r0 - (int) L.n_ff : r0;
    const size_t off0 = (is_up ? L.up_off : 0) + (size_t) rr0 * L.gu_row;
    const size_t nbytes = (size_t) RB * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        __syncthreads();   // the previous group's readers are done
        const int sh = sm_stage_weights(chunk, blob, off0, nbytes);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            __syncthreads();
            sm_stage_act(act, xq + (size_t) ent_tok[e] * xb, xb);
            __syncthreads();
#pragma unroll
            for (int q = 0; q < RB / 8; ++q) {
                const int lr = warp + 8 * q;             // row of the block
                const float s = row_dot_sm<TG, NC>(chunk + sh + (size_t) lr * L.gu_row, act, nb, lane, tab);
                if (lane == 0) dst[(size_t) e * L.n_ff + rr0 + lr] = s;
            }
        }
    }
}

// Stage 3 (decode, shared-memory form, RB rows per block): as glm_down_kernel
template <int TD, int NC, int RB>
__global__ void __launch_bounds__(256) glm_down_rb_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, GlmExpertLayout L,
                                                          float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t dsm[];
    using T = typename SmTabT<TD>::T;
    T* tab = (T*) dsm;
    block_q8_1* act = (block_q8_1*) (dsm + sm_tab_bytes<TD>());
    uint8_t* chunk = dsm + sm_tab_bytes<TD>() + kSmActBytes;
    sm_load_table<TD>(dsm);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * RB;
    const size_t off0 = L.down_off + (size_t) r0 * L.d_row;
    const size_t nbytes = (size_t) RB * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        __syncthreads();
        const int sh = sm_stage_weights(chunk, blob, off0, nbytes);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            __syncthreads();
            sm_stage_act(act, hq + (size_t) e * hb, hb);
            __syncthreads();
#pragma unroll
            for (int q = 0; q < RB / 8; ++q) {
                const int lr = warp + 8 * q;
                const float s = row_dot_sm<TD, NC>(chunk + sh + (size_t) lr * L.d_row, act, nb, lane, tab);
                if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r0 + lr] = s;
            }
        }
    }
}

// ---------------------------------------------------------------- decode order, vectorized activation (KURHAH_GLM_GEMV=fast)
// The same calls, the same per-lane order and the same xor tree as row_dot (bit for bit), with fewer instructions per call:
// the table in shared memory, and the activation staged once per block in shared memory as two int4 and one float2 per
// call (3 shared loads per call instead of 9 loads through L1 at a 36-byte stride). R rows per warp amortize the staging.
// NE entries are staged together and every row's calls are made for each of them while its weights are in registers / L1.
struct ActV {
    int4 a, b;   // qs[0..15], qs[16..31] of the call's q8_1 block
};
// int -> float without the I2F unit (16 conversions per clock and SM on sm_86, a quarter of the FP32 rate): for |v| < 2^22,
// 2^23 + 2^22 + v is an exact float whose low mantissa bits are v, and subtracting 2^23 + 2^22 is exact: the same float as
// (float) v, bit for bit. The sums here stay below 32 x 127 x 43 x 31 / 8 (IQ2_XXS after its scale) < 2^20.
__device__ __forceinline__ float i2f_exact(int v) { return __int_as_float(0x4B400000 + v) - 12582912.0f; }

// GL: the weights are read from global memory (__ldg) or, staged, from shared memory (plain loads): the same values
template <bool GL, typename T> __device__ __forceinline__ T ldw(const T* p) {
    if constexpr (GL) return __ldg(p);
    else return *p;
}

template <int TY, bool GL = true>
__device__ __forceinline__ float2 dot_ab(const void* __restrict__ vbq, int kbx, int iqs, const int (&u)[8], float2 ds,
                                       const void* __restrict__ gridp) {
    if constexpr (TY == 19) {
        const uint2* grid = (const uint2*) gridp;   // (g & 0x0F0F0F0F, (g >> 4) & 0x0F0F0F0F) of iq1s_grid_gpu
        const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
        const uint16_t* q16 = (const uint16_t*) bq1->qs;
        const int qs_packed = ldw<GL>(q16 + 2 * iqs) | (ldw<GL>(q16 + 2 * iqs + 1) << 16);
        const int qh = ldw<GL>(bq1->qh + iqs);
        const uint16_t dh = ldw<GL>((const uint16_t*) &bq1->d);
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 g = grid[((qs_packed >> (4 * l0)) & 0xFF) | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
            sumi = __dp4a((int) g.x, u[l0 + 0], sumi);
            sumi = __dp4a((int) g.y, u[l0 + 1], sumi);
        }
        const float d1q = __half2float(__ushort_as_half(dh)) * i2f_exact(((qh >> 11) & 0x0E) + 1);
        // -1 + delta - (qh & 0x8000) * (2 delta / 0x8000): exactly -0.875 or -1.125 (powers of two), as a select
        const float delta = (qh & 0x8000) ? -1.0f - IQ1S_DELTA : -1.0f + IQ1S_DELTA;
        return make_float2(d1q, ds.x * i2f_exact(sumi) + ds.y * delta);
    } else if constexpr (TY == 29) {
        const uint2* grid = (const uint2*) gridp;
        const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
        const int qs_packed = ldw<GL>((const int*) bq1->qs + iqs);
        const uint16_t qh2 = ldw<GL>((const uint16_t*) bq1->qh + iqs);   // qh[2 iqs], qh[2 iqs + 1]
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = ((qh2 >> (8 * (l0 / 4))) & 0xFF) >> (4 * ((l0 / 2) % 2));
            const uint2 g = grid[((qs_packed >> (4 * l0)) & 0xFF) | ((qhl & 0x07) << 8)];
            const int grid0 = (int) g.x;
            const int grid1 = (int) g.y;
            const int u0 = u[l0 + 0];
            const int u1 = u[l0 + 1];
            sumi[l0 / 4] = __dp4a(grid0, u0, sumi[l0 / 4]);
            sumi[l0 / 4] = __dp4a(grid1, u1, sumi[l0 / 4]);
            const float delta = (qhl & 0x08) ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA;   // exactly, as above
            int sumy = 0;
            sumy = __dp4a(u0, 0x01010101, sumy);
            sumy = __dp4a(u1, 0x01010101, sumy);
            sumf[l0 / 4] += delta * i2f_exact(sumy);
        }
        const uint2 scw = ldw<GL>((const uint2*) bq1->scales);   // 8-byte aligned: 56-byte blocks, scales at 48
        const uint32_t sc0w = scw.x & 0xFFFF, sc1w = scw.x >> 16, sc2w = scw.y & 0xFFFF, sc3w = scw.y >> 16;
        const uint16_t su = (uint16_t) ((sc0w >> 12) | ((sc1w >> 8) & 0x00F0) | ((sc2w >> 4) & 0x0F00) | (sc3w & 0xF000));
        const float d = __half2float(__ushort_as_half(su)) * ds.x;
        const uint32_t scq = ((iqs / 2) < 2 ? scw.x : scw.y) >> (16 * ((iqs / 2) & 1)) & 0xFFFF;   // sc[iqs / 2]
        const int tmp = (int) scq >> (6 * (iqs % 2));
        const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return make_float2(d, (i2f_exact(sumi[0]) + sumf[0]) * i2f_exact(sc0) + (i2f_exact(sumi[1]) + sumf[1]) * i2f_exact(sc1));
    } else {
        const uint64_t* grid = (const uint64_t*) gridp;
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
        const uint16_t* q16 = (const uint16_t*) bq2->qs;
        const int q2 = ldw<GL>(q16 + 2 * iqs) | (ldw<GL>(q16 + 2 * iqs + 1) << 16);
        const uint8_t* aux8 = (const uint8_t*) &q2;
        const uint32_t aux32 = ldw<GL>(q16 + 2 * iqs + 2) | ((uint32_t) ldw<GL>(q16 + 2 * iqs + 3) << 16);
        const uint16_t dh = ldw<GL>((const uint16_t*) &bq2->d);
        int sumi = 0;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2*) grid)[aux8[k0 / 2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
            sumi = __dp4a(grid0, u[k0 + 0], sumi);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = __dp4a(grid1, u[k0 + 1], sumi);
        }
        const int ls = aux32 >> 27 | 1;
        sumi = sumi * ls / 8;
        const float d = __half2float(__ushort_as_half(dh)) * ds.x;
        return make_float2(d, i2f_exact(sumi));
    }
}

// the table and NE entries' activations (n_calls calls each) in shared memory; layout [table | ActV[NE][n_calls] | float2[NE][n_calls]]
// the call's value is the product of the two factors (a = the block scale, b = the scaled integer sum), as in the single
// expression of vec_dot_*: the caller's `s += a * b` contracts to fma(a, b, s), the bits of row_dot's `s += dot(...)`
template <int TY, bool GL = true>
__device__ __forceinline__ float dot_v(const void* __restrict__ vbq, int kbx, int iqs, const int (&u)[8], float2 ds,
                                       const void* __restrict__ gridp) {
    const float2 p = dot_ab<TY, GL>(vbq, kbx, iqs, u, ds, gridp);
    return p.x * p.y;
}

// IQ1_S / IQ1_M: iq1s_grid_gpu pre-split into its two nibble planes (uint2, 16 KB); IQ2_XXS: iq2xxs_grid as is (2 KB)
template <int TY> __host__ __device__ constexpr size_t fast_tab_bytes() { return TY == 16 ? 256 * sizeof(uint64_t) : NGRID_IQ1S * sizeof(uint2); }
template <int TY> __device__ __forceinline__ void fast_load_table(uint8_t* smem) {
    if constexpr (TY == 16) {
        sm_load_table<16>(smem);
    } else {
        uint2* t = (uint2*) smem;
        for (int i = threadIdx.x; i < NGRID_IQ1S; i += blockDim.x) {
            const uint32_t g = iq1s_grid_gpu[i];
            t[i] = make_uint2(g & 0x0F0F0F0F, (g >> 4) & 0x0F0F0F0F);
        }
    }
}
template <int TY> __host__ __device__ constexpr size_t fast_smem(int ne, int n_calls) {
    return fast_tab_bytes<TY>() + (size_t) ne * n_calls * (sizeof(ActV) + sizeof(float2));
}
__device__ __forceinline__ void fast_stage_act(ActV* av, float2* ad, const block_q8_1* src, int n_calls) {
    for (int i = threadIdx.x; i < n_calls; i += blockDim.x) {
        const int* q = (const int*) src[i].qs;
        av[i].a = make_int4(q[0], q[1], q[2], q[3]);
        av[i].b = make_int4(q[4], q[5], q[6], q[7]);
        ad[i] = __half22float2(src[i].ds);
    }
}

// R consecutive rows of one warp against ne (<= NE) staged entries: res[r][e] in every lane (after the xor tree)
template <int TY, int NC, int R, int NE, bool FULL>
__device__ __forceinline__ void fast_rows(const uint8_t* row0, size_t row_bytes, int total, int ne, const ActV* av,
                                          const float2* ad, int n_calls, int lane, const void* tab, float (&res)[R][NE]) {
    using F = Fmt<TY>;
    static_assert(32 % F::ipb == 0, "calls per block divide the warp");
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint8_t* row = row0 + (size_t) r * row_bytes;
        float s[NE];
#pragma unroll
        for (int e = 0; e < NE; ++e) s[e] = 0.0f;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int k = lane + 32 * j;
            if (FULL || k < total) {   // FULL: total = 32 NC, no branch: the loads of all calls issue up front
                const int kbx = lane / F::ipb + (32 / F::ipb) * j, iqs = F::step * (lane % F::ipb);   // = k / ipb, step (k % ipb): 32 % ipb == 0
#pragma unroll
                for (int e = 0; e < NE; ++e) {
                    if (e == 0 || e < ne) {   // ne >= 1: entry 0 unconditional (no branch around the call)
                        const ActV v = av[e * n_calls + k];
                        const int u[8] = {v.a.x, v.a.y, v.a.z, v.a.w, v.b.x, v.b.y, v.b.z, v.b.w};
                        s[e] += dot_v<TY>(row, kbx, iqs, u, ad[e * n_calls + k], tab);
                    }
                }
            }
        }
#pragma unroll
        for (int e = 0; e < NE; ++e) res[r][e] = s[e];   // the lane's partial sum (tree_rows reduces)
    }
}

// The xor tree 16..1 of R rows at once (R a power of two): at offset 16 a lane keeps the half of the rows of its side and
// sends the other half to its partner, and so on; once one row is left the remaining offsets are the plain tree. Each
// addition is warp_sum's (the lane's value plus its partner's at that offset, for that row), so every row gets warp_sum's
// bits, with R - 1 + 5 - log2 R shuffles instead of 5 R. Lane l ends with row l >> (5 - log2 R).
template <int R, int O>
__device__ __forceinline__ float tree_step(const float (&v)[R], int lane) {
    if constexpr (R == 1) {
        float x = v[0];
#pragma unroll
        for (int o = O; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        return x;
    } else {
        constexpr int H = R / 2;
        const bool hi = (lane & O) != 0;
        float w[H];
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float keep = hi ? v[H + i] : v[i], send = hi ? v[i] : v[H + i];
            w[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
        }
        return tree_step<H, O / 2>(w, lane);
    }
}
template <int R> __device__ __forceinline__ constexpr int tree_shift() { return R == 1 ? 5 : R == 2 ? 4 : R == 4 ? 3 : 2; }
// res[R][NE] of partial sums -> for each entry the sum of row (lane >> tree_shift<R>()), held by lanes 32 / R apart
template <int R, int NE>
__device__ __forceinline__ void tree_rows(const float (&res)[R][NE], int lane, float (&out)[NE]) {
    static_assert(R == 1 || R == 2 || R == 4 || R == 8, "rows per warp: 1, 2, 4 or 8");
#pragma unroll
    for (int e = 0; e < NE; ++e) {
        float v[R];
#pragma unroll
        for (int r = 0; r < R; ++r) v[r] = res[r][e];
        out[e] = tree_step<R, 16>(v, lane);
    }
}

// One entry (NE = 1): a lane's calls are the same for every row of the expert (k = lane + 32 j, and in the packed tail slot
// k = 32 (NC - 1) + lane % TAIL), so their activation is read from shared memory once per warp and expert and kept in
// registers; the rows then cost only their weight loads, table lookups and dp4a. Same values, same order: the same bits.
template <int NC> struct ActReg {
    int u[NC][8];
    float2 d[NC];
};
template <int NC>
__device__ __forceinline__ void act_reg_load(ActReg<NC>& a, const ActV* av, const float2* ad, int lane, int total, int tail) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const int k = tail > 0 && j == NC - 1 ? 32 * (NC - 1) + lane % tail : lane + 32 * j;
        if (k < total) {
            const ActV v = av[k];
            a.u[j][0] = v.a.x; a.u[j][1] = v.a.y; a.u[j][2] = v.a.z; a.u[j][3] = v.a.w;
            a.u[j][4] = v.b.x; a.u[j][5] = v.b.y; a.u[j][6] = v.b.z; a.u[j][7] = v.b.w;
            a.d[j] = ad[k];
        } else {
#pragma unroll
            for (int l = 0; l < 8; ++l) a.u[j][l] = 0;
            a.d[j] = make_float2(0.0f, 0.0f);
        }
    }
}
// fast_rows with total = 32 NC and the activation in registers
template <int TY, int NC, int R>
__device__ __forceinline__ void fast_rows_reg(const uint8_t* row0, size_t row_bytes, int lane, const void* tab, const ActReg<NC>& a,
                                              float (&res)[R][1]) {
    using F = Fmt<TY>;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint8_t* row = row0 + (size_t) r * row_bytes;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int kbx = lane / F::ipb + (32 / F::ipb) * j, iqs = F::step * (lane % F::ipb);
            s += dot_v<TY>(row, kbx, iqs, a.u[j], a.d[j], tab);
        }
        res[r][0] = s;
    }
}
// fast_rows_tail with the activation in registers (slot NC - 1 of `a` holds the lane's tail call)
template <int TY, int NC, int TAIL, int R, bool GL = true>
__device__ __forceinline__ void fast_rows_tail_reg(const uint8_t* row0, size_t row_bytes, int lane, const void* tab,
                                                   const ActReg<NC>& a, float (&res)[R][1]) {
    using F = Fmt<TY>;
    constexpr int P = 32 / TAIL;
    static_assert(R % P == 0, "rows per warp: a multiple of the rows packed in the tail slot");
#pragma unroll
    for (int r0 = 0; r0 < R; r0 += P) {
        float s[P];
#pragma unroll
        for (int q = 0; q < P; ++q) {
            const uint8_t* row = row0 + (size_t) (r0 + q) * row_bytes;
            s[q] = 0.0f;
#pragma unroll
            for (int j = 0; j < NC - 1; ++j) {
                const int kbx = lane / F::ipb + (32 / F::ipb) * j, iqs = F::step * (lane % F::ipb);
                s[q] += dot_v<TY, GL>(row, kbx, iqs, a.u[j], a.d[j], tab);
            }
        }
        {
            const int q = lane / TAIL, k = 32 * (NC - 1) + lane % TAIL;
            const uint8_t* row = row0 + (size_t) (r0 + q) * row_bytes;
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const float2 t = dot_ab<TY, GL>(row, kbx, iqs, a.u[NC - 1], a.d[NC - 1], tab);
#pragma unroll
            for (int qq = 0; qq < P; ++qq) {
                const float x = __shfl_sync(0xffffffffu, t.x, qq * TAIL + (lane % TAIL));
                const float y = __shfl_sync(0xffffffffu, t.y, qq * TAIL + (lane % TAIL));
                if (lane < TAIL) s[qq] = __fmaf_rn(x, y, s[qq]);
            }
        }
#pragma unroll
        for (int q = 0; q < P; ++q) res[r0 + q][0] = s[q];
    }
}

// fast_rows for rows whose calls end in a partial slot: total = 32 (NC - 1) + TAIL with TAIL dividing 32 (down, n_ff 2304: 72
// = 64 + 8). The full slots are made per row as in fast_rows; the last slot packs P = 32 / TAIL rows: lane l makes call
// 32 (NC - 1) + l % TAIL of row l / TAIL, and lane l' < TAIL of row q then adds the value of lane q TAIL + l' last, as row_dot's
// lane l' would (its calls in order j = 0 .. NC - 1, then the same xor tree): the same bits, a quarter of the tail slots.
template <int TY, int NC, int TAIL, int R, int NE, bool GL = true>
__device__ __forceinline__ void fast_rows_tail(const uint8_t* row0, size_t row_bytes, int ne, const ActV* av, const float2* ad,
                                               int n_calls, int lane, const void* tab, float (&res)[R][NE]) {
    using F = Fmt<TY>;
    constexpr int P = 32 / TAIL;
    static_assert(R % P == 0, "rows per warp: a multiple of the rows packed in the tail slot");
#pragma unroll
    for (int r0 = 0; r0 < R; r0 += P) {
        float s[P][NE];
#pragma unroll
        for (int q = 0; q < P; ++q) {
            const uint8_t* row = row0 + (size_t) (r0 + q) * row_bytes;
#pragma unroll
            for (int e = 0; e < NE; ++e) s[q][e] = 0.0f;
#pragma unroll
            for (int j = 0; j < NC - 1; ++j) {
                const int k = lane + 32 * j;
                const int kbx = lane / F::ipb + (32 / F::ipb) * j, iqs = F::step * (lane % F::ipb);
#pragma unroll
                for (int e = 0; e < NE; ++e) {
                    if (e == 0 || e < ne) {
                        const ActV v = av[e * n_calls + k];
                        const int u[8] = {v.a.x, v.a.y, v.a.z, v.a.w, v.b.x, v.b.y, v.b.z, v.b.w};
                        s[q][e] += dot_v<TY, GL>(row, kbx, iqs, u, ad[e * n_calls + k], tab);
                    }
                }
            }
        }
        {
            const int q = lane / TAIL, k = 32 * (NC - 1) + lane % TAIL;
            const uint8_t* row = row0 + (size_t) (r0 + q) * row_bytes;
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
            for (int e = 0; e < NE; ++e) {
                float2 t = make_float2(0.0f, 0.0f);
                if (e == 0 || e < ne) {
                    const ActV v = av[e * n_calls + k];
                    const int u[8] = {v.a.x, v.a.y, v.a.z, v.a.w, v.b.x, v.b.y, v.b.z, v.b.w};
                    t = dot_ab<TY, GL>(row, kbx, iqs, u, ad[e * n_calls + k], tab);
                }
#pragma unroll
                for (int qq = 0; qq < P; ++qq) {
                    const float a = __shfl_sync(0xffffffffu, t.x, qq * TAIL + (lane % TAIL));
                    const float b = __shfl_sync(0xffffffffu, t.y, qq * TAIL + (lane % TAIL));
                    if (lane < TAIL) s[qq][e] = __fmaf_rn(a, b, s[qq][e]);   // row_dot's contracted s += a * b
                }
            }
        }
#pragma unroll
        for (int q = 0; q < P; ++q)
#pragma unroll
            for (int e = 0; e < NE; ++e) res[r0 + q][e] = s[q][e];
    }
}

// Work split: a unit is R consecutive rows of one expert (one warp's share of a pass); the ng x U units of the call
// (U = rows / R, ng read on the device) are cut into gridDim.x contiguous ranges of equal size, one per block, and gridDim.x
// is the number of resident blocks: every SM gets the same number of rows (no tail wave). A block's range spans one or two
// experts; for each it stages the table once and each entry's activation once, and its warps take the range's units in turn.
template <int TG, int NC, int R, int NE, int W, bool AREG>
__global__ void __launch_bounds__(32 * W, W == 8 ? 2 : 1) glm_gu_fast_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_tok,
                                                          const block_q8_1* __restrict__ xq, GlmExpertLayout L,
                                                          float* __restrict__ gate, float* __restrict__ up) {
    extern __shared__ __align__(16) uint8_t dsm[];
    const int xb = (int) (L.n_embd / 32);   // = the row's calls (one q8_1 block per call for these types)
    ActV* av = (ActV*) (dsm + fast_tab_bytes<TG>());
    float2* ad = (float2*) (av + NE * xb);
    if (*n_groups <= 0) return;   // an empty plan (a layer without missed groups): no table to stage
    fast_load_table<TG>(dsm);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int total = (int) (L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb;
    const int U = (int) (2 * L.n_ff / R);   // R divides n_ff: a unit is all gate or all up
    const long long nu = (long long) *n_groups * U;
    const int lo = (int) (nu * blockIdx.x / gridDim.x), hi = (int) (nu * (blockIdx.x + 1) / gridDim.x);
    for (int g = lo / U; g * U < hi; ++g) {
        const int u0 = max(lo, g * U), u1 = min(hi, (g + 1) * U);
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int eb = e0; eb < e1; eb += NE) {
            const int ne = min(NE, e1 - eb);
            __syncthreads();   // the previous readers of the staged activations are done
            for (int e = 0; e < ne; ++e) fast_stage_act(av + e * xb, ad + e * xb, xq + (size_t) ent_tok[eb + e] * xb, xb);
            __syncthreads();
            if constexpr (AREG && NE == 1) {
                if (total == 32 * NC) {
                    ActReg<NC> a;
                    act_reg_load<NC>(a, av, ad, lane, total, 0);
                    for (int u = u0 + warp; u < u1; u += W) {
                        const int r0 = (u - g * U) * R;
                        const bool is_up = r0 >= L.n_ff;
                        const int rr0 = is_up ? r0 - (int) L.n_ff : r0;
                        const uint8_t* wr = blob + (is_up ? L.up_off : 0) + (size_t) rr0 * L.gu_row;
                        float* dst = is_up ? up : gate;
                        float res[R][1], v[1];
                        fast_rows_reg<TG, NC, R>(wr, L.gu_row, lane, dsm, a, res);
                        tree_rows<R, 1>(res, lane, v);
                        if ((lane & (32 / R - 1)) == 0) dst[(size_t) eb * L.n_ff + rr0 + (lane >> tree_shift<R>())] = v[0];
                    }
                    continue;
                }
            }
            for (int u = u0 + warp; u < u1; u += W) {
                const int r0 = (u - g * U) * R;
                const bool is_up = r0 >= L.n_ff;
                const int rr0 = is_up ? r0 - (int) L.n_ff : r0;
                const uint8_t* wr = blob + (is_up ? L.up_off : 0) + (size_t) rr0 * L.gu_row;
                float* dst = is_up ? up : gate;
                float res[R][NE], v[NE];
                if (total == 32 * NC) fast_rows<TG, NC, R, NE, true>(wr, L.gu_row, total, ne, av, ad, xb, lane, dsm, res);
                else fast_rows<TG, NC, R, NE, false>(wr, L.gu_row, total, ne, av, ad, xb, lane, dsm, res);
                tree_rows<R, NE>(res, lane, v);
                if ((lane & (32 / R - 1)) == 0) {
#pragma unroll
                    for (int e = 0; e < NE; ++e)
                        if (e < ne) dst[(size_t) (eb + e) * L.n_ff + rr0 + (lane >> tree_shift<R>())] = v[e];
                }
            }
        }
    }
}

// A warp's R consecutive down rows (R x d_row contiguous bytes) copied into its shared-memory buffer with 16-byte loads, KW per
// lane: issued one unit ahead (the next unit's loads are in flight while the current one is computed). Only the 16-byte
// blocks that hold bytes of the rows are read (blobs are 16-byte multiples at 16-byte aligned addresses), and the copy keeps
// the rows' address modulo 16, so every load of the dot product sees the same alignment and the same bytes.
template <int KW> struct WStage {
    int4 v[KW];
    int nblk, off;
    __device__ __forceinline__ void issue(const uint8_t* wr, int bytes, int lane) {
        const uintptr_t a = (uintptr_t) wr;
        const int4* a0 = (const int4*) (a & ~(uintptr_t) 15);
        off = (int) (a & 15);
        nblk = (off + bytes + 15) >> 4;
#pragma unroll
        for (int j = 0; j < KW; ++j) {
            const int i = j * 32 + lane;
            if (i < nblk) v[j] = __ldg(a0 + i);
        }
    }
    __device__ __forceinline__ void put(uint8_t* buf, int lane) const {
#pragma unroll
        for (int j = 0; j < KW; ++j) {
            const int i = j * 32 + lane;
            if (i < nblk) ((int4*) buf)[i] = v[j];
        }
    }
};

// KW > 0 (KURHAH_GLM_GEMV_DSTAGE, default on; one entry per group and rows packed by 4): the weights through WStage
template <int TD, int NC, int R, int NE, int W, bool AREG, int KW>
__global__ void __launch_bounds__(32 * W, W == 8 ? 3 : 1) glm_down_fast_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                            const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups,
                                                            const int32_t* __restrict__ ent_dst,
                                                            const block_q8_1* __restrict__ hq, GlmExpertLayout L,
                                                            float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t dsm[];
    const int hb = (int) (L.n_ff / 32);
    ActV* av = (ActV*) (dsm + fast_tab_bytes<TD>());
    float2* ad = (float2*) (av + NE * hb);
    if (*n_groups <= 0) return;
    fast_load_table<TD>(dsm);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int total = (int) (L.n_ff / Fmt<TD>::qk) * Fmt<TD>::ipb;
    const int U = (int) (L.n_embd / R);
    const long long nu = (long long) *n_groups * U;
    const int lo = (int) (nu * blockIdx.x / gridDim.x), hi = (int) (nu * (blockIdx.x + 1) / gridDim.x);
    for (int g = lo / U; g * U < hi; ++g) {
        const int u0 = max(lo, g * U), u1 = min(hi, (g + 1) * U);
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int eb = e0; eb < e1; eb += NE) {
            const int ne = min(NE, e1 - eb);
            __syncthreads();
            for (int e = 0; e < ne; ++e) fast_stage_act(av + e * hb, ad + e * hb, hq + (size_t) (eb + e) * hb, hb);
            __syncthreads();
            if constexpr (KW > 0 && NE == 1 && R % 4 == 0) {
                if (total == 32 * (NC - 1) + 8) {
                    uint8_t* wb = dsm + fast_smem<TD>(NE, hb) + (size_t) warp * (KW * 512);
                    const int bytes = R * (int) L.d_row;
                    WStage<KW> st;
                    [[maybe_unused]] ActReg<NC> a;
                    if constexpr (AREG) act_reg_load<NC>(a, av, ad, lane, total, 8);
                    int u = u0 + warp;
                    if (u < u1) st.issue(blob + L.down_off + (size_t) ((u - g * U) * R) * L.d_row, bytes, lane);
                    for (; u < u1; u += W) {
                        const int r0 = (u - g * U) * R;
                        __syncwarp();   // the warp is done with the buffer's previous rows
                        st.put(wb, lane);
                        const uint8_t* wr = wb + st.off;
                        __syncwarp();
                        if (u + W < u1) st.issue(blob + L.down_off + (size_t) ((u + W - g * U) * R) * L.d_row, bytes, lane);
                        float res[R][1], v[1];
                        if constexpr (AREG) fast_rows_tail_reg<TD, NC, 8, R, false>(wr, L.d_row, lane, dsm, a, res);
                        else fast_rows_tail<TD, NC, 8, R, 1, false>(wr, L.d_row, 1, av, ad, hb, lane, dsm, res);
                        tree_rows<R, 1>(res, lane, v);
                        if ((lane & (32 / R - 1)) == 0) out[(size_t) ent_dst[eb] * L.n_embd + r0 + (lane >> tree_shift<R>())] = v[0];
                    }
                    continue;
                }
            }
            if constexpr (AREG && NE == 1 && R % 4 == 0) {
                if (total == 32 * (NC - 1) + 8) {
                    ActReg<NC> a;
                    act_reg_load<NC>(a, av, ad, lane, total, 8);
                    for (int u = u0 + warp; u < u1; u += W) {
                        const int r0 = (u - g * U) * R;
                        const uint8_t* wr = blob + L.down_off + (size_t) r0 * L.d_row;
                        float res[R][1], v[1];
                        fast_rows_tail_reg<TD, NC, 8, R>(wr, L.d_row, lane, dsm, a, res);
                        tree_rows<R, 1>(res, lane, v);
                        if ((lane & (32 / R - 1)) == 0) out[(size_t) ent_dst[eb] * L.n_embd + r0 + (lane >> tree_shift<R>())] = v[0];
                    }
                    continue;
                }
            }
            for (int u = u0 + warp; u < u1; u += W) {
                const int r0 = (u - g * U) * R;
                const uint8_t* wr = blob + L.down_off + (size_t) r0 * L.d_row;
                float res[R][NE];
                if constexpr (R % 4 == 0) {
                    if (total == 32 * (NC - 1) + 8) fast_rows_tail<TD, NC, 8, R, NE>(wr, L.d_row, ne, av, ad, hb, lane, dsm, res);
                    else fast_rows<TD, NC, R, NE, false>(wr, L.d_row, total, ne, av, ad, hb, lane, dsm, res);
                } else {
                    fast_rows<TD, NC, R, NE, false>(wr, L.d_row, total, ne, av, ad, hb, lane, dsm, res);
                }
                float v[NE];
                tree_rows<R, NE>(res, lane, v);
                if ((lane & (32 / R - 1)) == 0) {
#pragma unroll
                    for (int e = 0; e < NE; ++e)
                        if (e < ne) out[(size_t) ent_dst[eb + e] * L.n_embd + r0 + (lane >> tree_shift<R>())] = v[e];
                }
            }
        }
    }
}

// ---------------------------------------------------------------- the fast kernels for the qwen35moe (Ornith) types
// IQ4_XS, IQ3_XXS, IQ3_S and Q4_K: the DeepSeek fast kernels' layout (R rows per warp, a balanced 1-D grid of one wave,
// branch-free calls, the transposed xor tree) with the activation of a lane's NC calls held in registers for all the rows
// of an expert (read once per warp and entry, straight from the q8_1 vector: no block barrier), the IQ3 grids in shared
// memory and the IQ4_NL values in registers. Each call is the vec_dot_*_q8_1 above with the same integer chain and the
// same float expression, accumulated in row_dot's order: the same bits (tools/q35_experts_check.cu, against ggml).
template <int TY> struct has_f2 { static constexpr bool value = TY == 23 || TY == 18 || TY == 21 || TY == 12; };
// the activation of one call: IQ4_XS / IQ3_*: the call's q8_1 block (8 ints and d); Q4_K: ints (iqs/2)%4 and +4 of two
// consecutive blocks and their two d
template <int TY> struct F2Act {
    static constexpr int NU = TY == 12 ? 4 : 8, ND = TY == 12 ? 2 : 1;
    int u[NU];
    float d[ND];
};
template <int TY>
__device__ __forceinline__ void f2_act_load(F2Act<TY>& a, const block_q8_1* __restrict__ x, int kbx, int iqs) {
    if constexpr (TY == 12) {
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* b = x + kbx * 8 + bq8_offset + i;
            a.d[i] = __low2float(b->ds);
            const int* q8 = (const int*) b->qs + ((iqs / 2) % 4);
            a.u[2 * i + 0] = __ldg(q8);
            a.u[2 * i + 1] = __ldg(q8 + 4);
        }
    } else {
        const block_q8_1* b = x + kbx * 8 + (TY == 23 ? iqs / 4 : iqs / 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) a.u[j] = __ldg((const int*) b->qs + j);
        a.d[0] = __low2float(b->ds);
    }
}
// get_int_from_table_16 with the table's four words in registers
__device__ __forceinline__ int2 f2_table16(const int& q4, const uint32_t (&t)[4]) {
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(t[0], t[1], q4 >> shift);
        const uint32_t high = __byte_perm(t[2], t[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
// the call's value: vec_dot_*_q8_1 with the activation from `a` and the table from `tab` (IQ3: shared memory) or `t4` (IQ4_XS)
template <int TY>
__device__ __forceinline__ float f2_dot(const void* __restrict__ vbq, int kbx, int iqs, const F2Act<TY>& a,
                                        const uint32_t* __restrict__ tab, const uint32_t (&t4)[4]) {
    if constexpr (TY == 23) {
        const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
        const int2 q01 = __ldg((const int2*) (bq4->qs + 4 * iqs));   // 8-byte aligned (136-byte blocks, qs at 8)
        const int2 q23 = __ldg((const int2*) (bq4->qs + 4 * iqs) + 1);
        const int q[4] = {q01.x, q01.y, q23.x, q23.y};
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = f2_table16(q[j], t4);
            sumi = __dp4a(v.x, a.u[j + 0], sumi);
            sumi = __dp4a(v.y, a.u[j + 4], sumi);
        }
        const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
        sumi *= ls - 32;
        const float d = __half2float(bq4->d) * a.d[0];
        return d * sumi;
    } else if constexpr (TY == 18) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = __dp4a(grid_l, a.u[l0 + 0], sumi);
            sumi = __dp4a(grid_h, a.u[l0 + 1], sumi);
        }
        const int ls = aux32 >> 28;
        sumi = (ls * sumi + sumi / 2) / 2;
        const float d = __half2float(bq3->d) * a.d[0];
        return d * sumi;
    } else if constexpr (TY == 21) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq3->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)], tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = __dp4a(grid_l, a.u[l0 + 0], sumi);
            sumi = __dp4a(grid_h, a.u[l0 + 1], sumi);
        }
        sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        const float d = __half2float(bq3->d) * a.d[0];
        return d * sumi;
    } else {   // Q4_K
        const block_q4_K* bq4_K = (const block_q4_K*) vbq + kbx;
        int v[2];
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const int* q4 = (const int*) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        v[0] = q4[0];
        v[1] = q4[4];
        uint16_t aux[2];
        k_scale_min(bq4_K->scales, bq8_offset, aux);
        const uint8_t* sc = (const uint8_t*) aux;
        const uint8_t* m = sc + 2;
        return vec_dot_q4_K_q8_1_impl_vmmq(v, a.u, sc, m, bq4_K->dm, a.d);
    }
}
template <int TY> __host__ __device__ constexpr int f2_tab_words() { return TY == 18 ? 256 : TY == 21 ? 512 : 0; }
template <int TY> __device__ __forceinline__ void f2_load_table(uint32_t* smem) {
    if constexpr (TY == 18) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) smem[i] = iq3xxs_grid[i];
        __syncthreads();
    } else if constexpr (TY == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) smem[i] = iq3s_grid[i];
        __syncthreads();
    }
}
template <int TY> __device__ __forceinline__ void f2_table4(uint32_t (&t4)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) t4[i] = TY == 23 ? ((const uint32_t*) kvalues_iq4nl)[i] : 0u;
}
template <int TY, int NC>
__device__ __forceinline__ void f2_act_regs(F2Act<TY> (&a)[NC], const block_q8_1* x, int lane) {
    using F = Fmt<TY>;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const int k = lane + 32 * j;
        f2_act_load<TY>(a[j], x, k / F::ipb, F::step * (k % F::ipb));
    }
}
// R consecutive rows (row_bytes apart) against the entry whose lane calls are in `a`: res[r] = the lane's partial sum, its
// calls k = lane + 32 j in row_dot's order (the row's calls are exactly 32 NC: no branch)
template <int TY, int NC, int R>
__device__ __forceinline__ void f2_rows(const uint8_t* row0, size_t row_bytes, int lane, const F2Act<TY> (&a)[NC],
                                        const uint32_t* tab, const uint32_t (&t4)[4], float (&res)[R][1]) {
    using F = Fmt<TY>;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint8_t* row = row0 + (size_t) r * row_bytes;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int k = lane + 32 * j;
            s += f2_dot<TY>(row, k / F::ipb, F::step * (k % F::ipb), a[j], tab, t4);
        }
        res[r][0] = s;
    }
}
// gate/up: units of R rows (all gate or all up) cut in gridDim.x equal ranges, as glm_gu_fast_kernel; a warp takes its
// block's units of a group in turn. One entry: its calls loaded into registers once for all the units; several (an MTP
// window): per unit, each entry in turn (the activation reloaded from L1, the unit's weights kept in L1 across entries)
template <int TG, int NC, int R, int W>
__global__ void __launch_bounds__(32 * W) glm_gu_f2_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_tok,
                                                           const block_q8_1* __restrict__ xq, GlmExpertLayout L,
                                                           float* __restrict__ gate, float* __restrict__ up) {
    __shared__ uint32_t tab[f2_tab_words<TG>() > 0 ? f2_tab_words<TG>() : 1];
    if (*n_groups <= 0) return;
    f2_load_table<TG>(tab);
    uint32_t t4[4];
    f2_table4<TG>(t4);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int xb = (int) (L.n_embd / 32);
    const int U = (int) (2 * L.n_ff / R);
    const long long nu = (long long) *n_groups * U;
    const int lo = (int) (nu * blockIdx.x / gridDim.x), hi = (int) (nu * (blockIdx.x + 1) / gridDim.x);
    for (int g = lo / U; g * U < hi; ++g) {
        const int u0 = max(lo, g * U), u1 = min(hi, (g + 1) * U);
        if (u0 + warp >= u1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        auto unit = [&](int u, int e, const F2Act<TG> (&a)[NC]) {
            const int r0 = (u - g * U) * R;
            const bool is_up = r0 >= L.n_ff;
            const int rr0 = is_up ? r0 - (int) L.n_ff : r0;
            const uint8_t* wr = blob + (is_up ? L.up_off : 0) + (size_t) rr0 * L.gu_row;
            float res[R][1], v[1];
            f2_rows<TG, NC, R>(wr, L.gu_row, lane, a, tab, t4, res);
            tree_rows<R, 1>(res, lane, v);
            if ((lane & (32 / R - 1)) == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + rr0 + (lane >> tree_shift<R>())] = v[0];
        };
        if (e1 - e0 == 1) {
            F2Act<TG> a[NC];
            f2_act_regs<TG, NC>(a, xq + (size_t) ent_tok[e0] * xb, lane);
            for (int u = u0 + warp; u < u1; u += W) unit(u, e0, a);
        } else {
            for (int u = u0 + warp; u < u1; u += W)
                for (int e = e0; e < e1; ++e) {
                    F2Act<TG> a[NC];
                    f2_act_regs<TG, NC>(a, xq + (size_t) ent_tok[e] * xb, lane);
                    unit(u, e, a);
                }
        }
    }
}
template <int TD, int NC, int R, int W>
__global__ void __launch_bounds__(32 * W) glm_down_f2_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             const int32_t* __restrict__ ent_dst,
                                                             const block_q8_1* __restrict__ hq, GlmExpertLayout L,
                                                             float* __restrict__ out) {
    __shared__ uint32_t tab[f2_tab_words<TD>() > 0 ? f2_tab_words<TD>() : 1];
    if (*n_groups <= 0) return;
    f2_load_table<TD>(tab);
    uint32_t t4[4];
    f2_table4<TD>(t4);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hb = (int) (L.n_ff / 32);
    const int U = (int) (L.n_embd / R);
    const long long nu = (long long) *n_groups * U;
    const int lo = (int) (nu * blockIdx.x / gridDim.x), hi = (int) (nu * (blockIdx.x + 1) / gridDim.x);
    for (int g = lo / U; g * U < hi; ++g) {
        const int u0 = max(lo, g * U), u1 = min(hi, (g + 1) * U);
        if (u0 + warp >= u1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        auto unit = [&](int u, int e, const F2Act<TD> (&a)[NC]) {
            const int r0 = (u - g * U) * R;
            const uint8_t* wr = blob + L.down_off + (size_t) r0 * L.d_row;
            float res[R][1], v[1];
            f2_rows<TD, NC, R>(wr, L.d_row, lane, a, tab, t4, res);
            tree_rows<R, 1>(res, lane, v);
            if ((lane & (32 / R - 1)) == 0) out[(size_t) ent_dst[e] * L.n_embd + r0 + (lane >> tree_shift<R>())] = v[0];
        };
        if (e1 - e0 == 1) {
            F2Act<TD> a[NC];
            f2_act_regs<TD, NC>(a, hq + (size_t) e0 * hb, lane);
            for (int u = u0 + warp; u < u1; u += W) unit(u, e0, a);
        } else {
            for (int u = u0 + warp; u < u1; u += W)
                for (int e = e0; e < e1; ++e) {
                    F2Act<TD> a[NC];
                    f2_act_regs<TD, NC>(a, hq + (size_t) e * hb, lane);
                    unit(u, e, a);
                }
        }
    }
}

// Stage 1 in MmvqOrder::Col1: the same rows and outputs, 4 warps per row (2 rows per 256-thread block).
template <int TG>
__global__ void __launch_bounds__(256) glm_gu_col1_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_tok,
                                                          const block_q8_1* __restrict__ xq, GlmExpertLayout L,
                                                          float* __restrict__ gate, float* __restrict__ up) {
    __shared__ float sh[kCol1RowsPerBlock][kCol1Threads / 32 - 1][32];
    const int rr = threadIdx.x / kCol1Threads, tid = threadIdx.x % kCol1Threads;
    const int row = blockIdx.x * kCol1RowsPerBlock + rr;   // 0 .. 2*n_ff
    const bool valid = row < 2 * L.n_ff;                     // no early return: the block synchronizes
    const int rv = valid ? row : 0;
    const bool is_up = rv >= L.n_ff;
    const int r = is_up ? rv - (int) L.n_ff : rv;
    const size_t off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot_col1<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, tid, sh[rr]);
            if (valid && tid == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s;
        }
    }
}

// Stage 2: h = silu(min(gate, L)) * clamp(up, -L, L) (ggml swiglu_clamp), then the q8_1 block of 32 h values, over the
// call's own entries [grp_start[0], grp_start[*n_groups]) (Strata swiglu_q8_1_entries_kernel + q8_1_store: the product is
// rounded on its own with __fmul_rn so it cannot contract into the block sum). n_ff is a multiple of 32: a warp is a block.
template <int MODE>   // SwigluExp
__global__ void __launch_bounds__(256) glm_swiglu_q8_1_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups, int n_ff, float clamp,
                                                              block_q8_1* __restrict__ hq) {
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        float g = gate[i], u = up[i];
        g = clamp < g ? clamp : g;                           // std::min(gate, limit)
        u = u < -clamp ? -clamp : (clamp < u ? clamp : u);   // std::clamp(up, -limit, limit)
        // Llama: llama.cpp CUDA's silu (fast-math build): __fdividef(g, 1 + __expf(-g)); Strata: __expf with the IEEE division
        const float e = MODE == 2 ? expf(-g) : __expf(-g);
        const float s = MODE == 0 ? __fdividef(g, 1.0f + e) : g / (1.0f + e);
        const float xi = __fmul_rn(s, u);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t q = q8_1_quant(xi, d, amax);
        const long long ib = i / 32, iqs = i % 32;
        hq[ib].qs[iqs] = q;
        if (iqs == 0) hq[ib].ds = q8_1_ds(d, sum);
    }
}

// Stage 3 (Strata native_down_kernel): down rows against h's q8_1 blocks, one row of `out` per (entry, row).
template <int TD>
__global__ void __launch_bounds__(256) glm_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_dst,
                                                       const block_q8_1* __restrict__ hq, GlmExpertLayout L,
                                                       float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * kRowsPerBlock + warp;
    if (r >= L.n_embd) return;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
        }
    }
}

// Stage 3 in MmvqOrder::Col1.
template <int TD>
__global__ void __launch_bounds__(256) glm_down_col1_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                            const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups,
                                                            const int32_t* __restrict__ ent_dst,
                                                            const block_q8_1* __restrict__ hq, GlmExpertLayout L,
                                                            float* __restrict__ out) {
    __shared__ float sh[kCol1RowsPerBlock][kCol1Threads / 32 - 1][32];
    const int rr = threadIdx.x / kCol1Threads, tid = threadIdx.x % kCol1Threads;
    const int row = blockIdx.x * kCol1RowsPerBlock + rr;
    const bool valid = row < L.n_embd;
    const int r = valid ? row : 0;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot_col1<TD>(wr, hq + (size_t) e * hb, nb, tid, sh[rr]);
            if (valid && tid == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
        }
    }
}

size_t row_bytes(int t, int64_t n) {
    switch (t) {
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 19: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        default: return glm_gq_row_bytes(t, n);   // Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 IQ4_NL MXFP4 (glm_experts_gq.cu); 0 for the others
    }
}
// GLM: gate/up {IQ3_XXS, IQ4_XS, Q3_K}, down {IQ4_XS, Q6_K, Q4_K}. DeepSeek V4.1 (UD-IQ1_S / IQ1_M / IQ2_XXS): every
// one of {Q2_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ1_M, IQ2_S} on either side.
bool ds_type(int t) { return t == 10 || t == 16 || t == 17 || t == 18 || t == 19 || t == 22 || t == 29; }
// Any format on either side: the 13 above through this file's kernels (Fmt<TY>), Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 IQ4_NL MXFP4 through
// glm_experts_gq.cu. (A format with one more kernel family, e.g. the tensor-core or decode-once forms, keeps it: has_dec / has_mma / ...)
bool any_ok(int t) { return t == 18 || t == 21 || t == 23 || t == 11 || t == 12 || t == 13 || t == 14 || ds_type(t) || glm_gq_expert_type(t); }
bool gu_ok(int t) { return any_ok(t); }
bool d_ok(int t) { return any_ok(t); }

// the type switch of a launch: F(TY) for the thirteen formats
#define GLM_EXPERT_TYPES(F) \
    case 18: F(18); break; case 21: F(21); break; case 23: F(23); break; case 11: F(11); break; case 12: F(12); break; case 13: F(13); break; case 14: F(14); break; \
    case 10: F(10); break; case 16: F(16); break; case 17: F(17); break; case 19: F(19); break; case 22: F(22); break; case 29: F(29); break;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// decode order with the tables and the activation in shared memory (glm_gu_rb_kernel / glm_down_rb_kernel); KURHAH_GLM_GEMV=old
// keeps the register kernels (diagnostic: the bits are the same either way)
// KURHAH_GLM_GEMV: unset = the vectorized kernels (glm_gu_fast_kernel / glm_down_fast_kernel), "sm" = the shared-memory
// rb kernels, "old" = the register kernels. Diagnostic only: the three give the same bits.
int gemv_knob() {
    static const int k = [] {
        const char* v = std::getenv("KURHAH_GLM_GEMV");
        if (v && std::string(v) == "old") return 0;
        if (v && std::string(v) == "sm") return 1;
        return 2;
    }();
    return k;
}
bool sm_knob_on() { return gemv_knob() >= 1; }
int rows_knob(const char* name, int dflt, bool eight = false) {   // rows per warp (1, 2 or 4; 8 for the down), tuning only
    const char* v = std::getenv(name);
    const int x = v ? std::atoi(v) : 0;
    return x == 1 || x == 2 || x == 4 || (eight && x == 8) ? x : dflt;
}
int fast_rows_knob() { static const int r = rows_knob("KURHAH_GLM_GEMV_R", 0); return r; }        // gate/up (0: per type)
int fast_rows_down_knob() { static const int r = rows_knob("KURHAH_GLM_GEMV_RD", 4, true); return r; }  // down
// activation in registers (one entry per group): IQ1_S / IQ1_M yes, IQ2_XXS no (its lookups and sign masks already hold
// more registers: measured slower); KURHAH_GLM_GEMV_AREG=0 / 1 forces it (tuning; the same bits either way)
// KURHAH_GLM_GEMV_DSTAGE=1 (opt-in, tuning: measured no faster, 2026-10-27-ds-small-kernels): the down kernel stages its weights (the same bits)
bool fast_dstage_on() {
    static const bool on = [] { const char* v = std::getenv("KURHAH_GLM_GEMV_DSTAGE"); return v && std::atoi(v) != 0; }();
    return on;
}
// dynamic shared memory above the 48 KB default: opt the kernel in once (per kernel and size)
void fast_smem_attr(const void* kernel, size_t smem) {
    if (smem <= 48 * 1024) return;
    thread_local const void* done[64];
    thread_local int done_dev[64];
    thread_local size_t done_sz[64];
    thread_local int n_done = 0;
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    for (int i = 0; i < n_done; ++i)
        if (done[i] == kernel && done_dev[i] == cur_dev && done_sz[i] >= smem) return;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    if (n_done < 64) { done[n_done] = kernel; done_dev[n_done] = cur_dev; done_sz[n_done] = smem; ++n_done; }
}
// warps per block of the down kernel: 16 (default) or 8 (KURHAH_GLM_GEMV_WD=8: 3 blocks per SM, 24 warps; +3 % on the bench
// kernel, but -0.9 % end to end in the exact profile, where it competes with the misses' fetch blocks)
int fast_down_warps() {
    static const int w = [] { const char* v = std::getenv("KURHAH_GLM_GEMV_WD"); return v && std::atoi(v) == 8 ? 8 : 16; }();
    return w;
}
// warps per block of the gate/up kernel: 16 or 8 (KURHAH_GLM_GEMV_WG). At 128 registers per thread a 16-warp block takes
// a whole SM's register file, so it cannot start on an SM where a misses' fetch_kernel block (or any other block) runs:
// beside the fetch the resident plan's kernel then ends with the fetch (median 547 us against 45 alone,
// reports/measurements/2026-10-28-ds-critical-path). 8 lets it share the SM, but end to end it is no faster (the missed
// plan waits for that fetch anyway): tuning only, default 16. A unit is one warp's either way: the same bits.
int fast_gu_warps() {
    static const int w = [] { const char* v = std::getenv("KURHAH_GLM_GEMV_WG"); return v && std::atoi(v) == 8 ? 8 : 16; }();
    return w;
}
bool fast_areg(int type) {
    static const int a = [] { const char* v = std::getenv("KURHAH_GLM_GEMV_AREG"); return v ? std::atoi(v) : -1; }();
    return a < 0 ? type != 16 : a != 0;
}
// NC calls per lane (kSmCallsGu / kSmCallsDown): the row's calls fit in 32 * NC; other shapes take the register kernels
constexpr int kSmCallsGu = 5, kSmCallsDown = 3;   // DeepSeek V4.1 Flash: 20 superblocks x 8 calls (n_embd 5120), 9 x 8 (n_ff 2304)
constexpr int kRbGu = 16, kRbDown = 16;          // rows per block (two per warp)
template <int TY> bool sm_gu_on(const GlmExpertLayout& L) {
    return sm_knob_on() && has_sm<TY>::value && L.n_embd / 32 <= kSmActBlocks && L.n_embd / Fmt<TY>::qk * Fmt<TY>::ipb <= 32 * kSmCallsGu &&
           L.n_ff % kRbGu == 0 && L.n_embd % kRbGu == 0;
}
template <int TY> bool sm_down_on(const GlmExpertLayout& L) {
    return sm_knob_on() && has_sm<TY>::value && L.n_ff / 32 <= kSmActBlocks && L.n_ff / Fmt<TY>::qk * Fmt<TY>::ipb <= 32 * kSmCallsDown &&
           L.n_embd % kRbDown == 0 && L.n_ff % kRbDown == 0;
}
template <int TY> bool fast_gu_on(const GlmExpertLayout& L) {
    return gemv_knob() == 2 && has_sm<TY>::value && L.n_embd / Fmt<TY>::qk * Fmt<TY>::ipb <= 32 * kSmCallsGu && L.n_ff % 64 == 0;
}
template <int TY> bool fast_down_on(const GlmExpertLayout& L) {
    return gemv_knob() == 2 && has_sm<TY>::value && L.n_ff / Fmt<TY>::qk * Fmt<TY>::ipb <= 32 * kSmCallsDown && L.n_embd % 64 == 0;
}
// blocks of the fast kernels: the resident blocks of one wave (SMs x blocks per SM), at most one per unit;
// KURHAH_GLM_GEMV_X = blocks (tuning only)
int fast_grid_x(int n_units, const void* kernel, int threads, size_t smem) {
    static const int knob = [] { const char* v = std::getenv("KURHAH_GLM_GEMV_X"); return v ? std::atoi(v) : 0; }();
    if (knob > 0) return std::min(knob, n_units);
    // one occupancy query per (device, kernel, smem), cached: this runs twice per layer and token
    struct Entry { int dev; const void* k; size_t smem; int blocks; };
    thread_local Entry cache[32];
    thread_local int n_cache = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    int blocks = 0;
    for (int i = 0; i < n_cache; ++i)
        if (cache[i].dev == dev && cache[i].k == kernel && cache[i].smem == smem) blocks = cache[i].blocks;
    if (blocks == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, smem);
        blocks = std::max(1, sms) * std::max(1, per_sm);
        if (n_cache < 32) cache[n_cache++] = {dev, kernel, smem, blocks};
    }
    return std::max(1, std::min(n_units, blocks));
}
// ne_hint: entries per group expected (cap_entries / cap_groups rounded up): 1, 2 or 4 entries staged per pass
template <int TY>
void launch_gu_fast(int ne_hint, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const GlmExpertLayout& L, float* gate,
                    float* up) {
    if constexpr (has_sm<TY>::value) {
        const int R = fast_rows_knob() ? fast_rows_knob() : 2, xb = (int) (L.n_embd / 32);
        const bool areg = fast_areg(TY);
        const int wg = fast_gu_warps();
        const int n_units = (int) (grid.y * (2 * L.n_ff / R));
#define GLM_GU_FAST_A(RR, NE, WW, AA) \
    do { \
        const auto k_ = glm_gu_fast_kernel<TY, kSmCallsGu, RR, NE, WW, AA>; \
        const size_t sm_ = fast_smem<TY>(NE, xb); \
        const unsigned g = (unsigned) fast_grid_x(n_units, (const void*) k_, 32 * WW, sm_); \
        k_<<<g, 32 * WW, sm_, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
    } while (0)
#define GLM_GU_FAST(RR, NE) \
    do { \
        if (wg == 8) { if (areg) GLM_GU_FAST_A(RR, NE, 8, true); else GLM_GU_FAST_A(RR, NE, 8, false); } \
        else { if (areg) GLM_GU_FAST_A(RR, NE, 16, true); else GLM_GU_FAST_A(RR, NE, 16, false); } \
    } while (0)
#define GLM_GU_FAST_NE(RR) \
    if (ne_hint <= 1) GLM_GU_FAST(RR, 1); else if (ne_hint == 2) GLM_GU_FAST(RR, 2); else GLM_GU_FAST(RR, 4)
        if (R == 1) { GLM_GU_FAST_NE(1); } else if (R == 2) { GLM_GU_FAST_NE(2); } else { GLM_GU_FAST_NE(4); }
#undef GLM_GU_FAST_NE
#undef GLM_GU_FAST
#undef GLM_GU_FAST_A
    }
}
template <int TY>
void launch_down_fast(int ne_hint, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                      const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const GlmExpertLayout& L, float* out) {
    if constexpr (has_sm<TY>::value) {
        const int R = fast_rows_down_knob(), hb = (int) (L.n_ff / 32);
        const bool areg = fast_areg(TY);
        const int wd = fast_down_warps();
        const int n_units = (int) (grid.y * (L.n_embd / R));
        // the weight staging's 16-byte loads per lane: the R rows plus up to 15 bytes of alignment, in blocks of 32 x 16 bytes
        const int kw_need = (int) ((15 + (size_t) R * L.d_row + 15) / 16 + 31) / 32;
        const int kw = !fast_dstage_on() || R % 4 != 0 ? 0 : kw_need <= 4 ? 4 : kw_need <= 5 ? 5 : 0;
#define GLM_DOWN_FAST_K(RR, NE, WW, AA, KW) \
    do { \
        const auto k_ = glm_down_fast_kernel<TY, kSmCallsDown, RR, NE, WW, AA, KW>; \
        const size_t sm_ = fast_smem<TY>(NE, hb) + (size_t) (KW) * 512 * (WW); \
        fast_smem_attr((const void*) k_, sm_); \
        const unsigned g = (unsigned) fast_grid_x(n_units, (const void*) k_, 32 * WW, sm_); \
        k_<<<g, 32 * WW, sm_, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
    } while (0)
#define GLM_DOWN_FAST_A(RR, NE, WW, AA) \
    do { \
        if (NE == 1 && RR % 4 == 0 && kw == 4) GLM_DOWN_FAST_K(RR, NE, WW, AA, (NE == 1 && RR % 4 == 0 ? 4 : 0)); \
        else if (NE == 1 && RR % 4 == 0 && kw == 5) GLM_DOWN_FAST_K(RR, NE, WW, AA, (NE == 1 && RR % 4 == 0 ? 5 : 0)); \
        else GLM_DOWN_FAST_K(RR, NE, WW, AA, 0); \
    } while (0)
#define GLM_DOWN_FAST(RR, NE) \
    do { \
        if (wd == 8) { if (areg) GLM_DOWN_FAST_A(RR, NE, 8, true); else GLM_DOWN_FAST_A(RR, NE, 8, false); } \
        else { if (areg) GLM_DOWN_FAST_A(RR, NE, 16, true); else GLM_DOWN_FAST_A(RR, NE, 16, false); } \
    } while (0)
#define GLM_DOWN_FAST_NE(RR) \
    if (ne_hint <= 1) GLM_DOWN_FAST(RR, 1); else if (ne_hint == 2) GLM_DOWN_FAST(RR, 2); else GLM_DOWN_FAST(RR, 4)
        if (R == 1) { GLM_DOWN_FAST_NE(1); } else if (R == 2) { GLM_DOWN_FAST_NE(2); } else if (R == 8) { GLM_DOWN_FAST_NE(8); } else { GLM_DOWN_FAST_NE(4); }
#undef GLM_DOWN_FAST_NE
#undef GLM_DOWN_FAST
#undef GLM_DOWN_FAST_A
#undef GLM_DOWN_FAST_K
    }
}
// the qwen35moe fast kernels (glm_gu_f2_kernel / glm_down_f2_kernel): opt-in, KURHAH_GLM_GEMV_F2=1 (with KURHAH_GLM_GEMV
// unset). The same bits as the row kernels; bench +16 % (IQ3_XXS / IQ3_S) and +0..10 % (IQ4_XS / Q4_K), but end to end
// on Ornith-1.5-122B +0.2 % (IQ3) and -0.2 % (Q4), under the +2 % bar for a default
// (reports/measurements/2026-10-29-port-expert-gemv). Rows per warp KURHAH_GLM_GEMV_R2 / _RD2 (gate/up / down: 1, 2 or 4;
// default 2) and warps per block KURHAH_GLM_GEMV_W2 (4, 8 or 16; default 8): tuning only.
// KURHAH_GLM_GEMV_F2: unset / 0 neither, 1 both halves, "gu" / "down" one half only
int f2_knob() {
    static const int k = [] {
        const char* v = std::getenv("KURHAH_GLM_GEMV_F2");
        if (!v) return 0;
        if (std::string(v) == "gu") return 1;
        if (std::string(v) == "down") return 2;
        return std::atoi(v) == 0 ? 0 : 3;
    }();
    return gemv_knob() == 2 ? k : 0;
}
int f2_rows_knob(bool down) {
    static const int r = rows_knob("KURHAH_GLM_GEMV_R2", 2), rd = rows_knob("KURHAH_GLM_GEMV_RD2", 2);
    return down ? rd : r;
}
int f2_warps_knob() {
    static const int w = [] { const char* v = std::getenv("KURHAH_GLM_GEMV_W2"); const int x = v ? std::atoi(v) : 8; return x == 4 || x == 16 ? x : 8; }();
    return w;
}
// a row's calls: exactly 32 NC, NC in {1, 2, 3, 4, 6} (Ornith 3072 / 1024: IQ4_XS / IQ3_XXS gate/up 3, Q4_K gate/up 6,
// Q4_K down 2, IQ3_S down 1)
template <int TY> int f2_nc(int64_t n) {
    if (n % Fmt<TY>::qk != 0) return 0;
    const int64_t total = n / Fmt<TY>::qk * Fmt<TY>::ipb;
    if (total % 32 != 0) return 0;
    const int nc = (int) (total / 32);
    return nc == 1 || nc == 2 || nc == 3 || nc == 4 || nc == 6 ? nc : 0;
}
template <int TY> bool f2_gu_on(const GlmExpertLayout& L) { return has_f2<TY>::value && (f2_knob() & 1) && f2_nc<TY>(L.n_embd) > 0 && L.n_ff % 4 == 0; }
template <int TY> bool f2_down_on(const GlmExpertLayout& L) { return has_f2<TY>::value && (f2_knob() & 2) && f2_nc<TY>(L.n_ff) > 0 && L.n_embd % 4 == 0; }
#define GLM_F2_DISPATCH(KERNEL, DOWN, NCV, UNITS, ...) \
    do { \
        const int R_ = f2_rows_knob(DOWN), W_ = f2_warps_knob(); \
        auto go_ = [&](auto kern_) { \
            const unsigned g_ = (unsigned) fast_grid_x((int) ((UNITS) / R_), (const void*) kern_, 32 * W_, 0); \
            kern_<<<g_, 32 * W_, 0, s>>>(__VA_ARGS__); \
        }; \
        auto byw_ = [&](auto nc_, auto r_) { \
            constexpr int NC_ = decltype(nc_)::value, RR_ = decltype(r_)::value; \
            if (W_ == 4) go_(KERNEL<TY, NC_, RR_, 4>); else if (W_ == 16) go_(KERNEL<TY, NC_, RR_, 16>); else go_(KERNEL<TY, NC_, RR_, 8>); \
        }; \
        auto byr_ = [&](auto nc_) { \
            if (R_ == 1) byw_(nc_, std::integral_constant<int, 1>{}); \
            else if (R_ == 4) byw_(nc_, std::integral_constant<int, 4>{}); \
            else byw_(nc_, std::integral_constant<int, 2>{}); \
        }; \
        switch (NCV) { \
            case 1: byr_(std::integral_constant<int, 1>{}); break; \
            case 2: byr_(std::integral_constant<int, 2>{}); break; \
            case 3: byr_(std::integral_constant<int, 3>{}); break; \
            case 4: byr_(std::integral_constant<int, 4>{}); break; \
            default: byr_(std::integral_constant<int, 6>{}); break; \
        } \
    } while (0)
template <int TY>
void launch_gu_f2(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                  const int32_t* ent_tok, const block_q8_1* X, const GlmExpertLayout& L, float* gate, float* up) {
    if constexpr (has_f2<TY>::value)
        GLM_F2_DISPATCH(glm_gu_f2_kernel, false, f2_nc<TY>(L.n_embd), (long long) grid.y * 2 * L.n_ff, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
}
template <int TY>
void launch_down_f2(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const block_q8_1* hq, const GlmExpertLayout& L, float* out) {
    if constexpr (has_f2<TY>::value)
        GLM_F2_DISPATCH(glm_down_f2_kernel, true, f2_nc<TY>(L.n_ff), (long long) grid.y * L.n_embd, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
#undef GLM_F2_DISPATCH
template <int TY>
void launch_gu_sm(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                  const int32_t* ent_tok, const block_q8_1* X, const GlmExpertLayout& L, float* gate, float* up) {
    if constexpr (has_sm<TY>::value) {
        const size_t smem = sm_tab_bytes<TY>() + kSmActBytes + (size_t) kRbGu * L.gu_row + 32;
        const dim3 g((unsigned) (2 * L.n_ff / kRbGu), grid.y);
        glm_gu_rb_kernel<TY, kSmCallsGu, kRbGu><<<g, 256, smem, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}
template <int TY>
void launch_down_sm(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const block_q8_1* hq, const GlmExpertLayout& L, float* out) {
    if constexpr (has_sm<TY>::value) {
        const size_t smem = sm_tab_bytes<TY>() + kSmActBytes + (size_t) kRbDown * L.d_row + 32;
        const dim3 g((unsigned) (L.n_embd / kRbDown), grid.y);
        glm_down_rb_kernel<TY, kSmCallsDown, kRbDown><<<g, 256, smem, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
}

template <int TY>
void launch_gu_dec(int tile, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                   const int32_t* ent_tok, const block_q8_1* X, const GlmExpertLayout& L, float* gate, float* up) {
    if constexpr (has_dec<TY>::value) {
        if (tile >= 16) glm_gu_dec_kernel<TY, 16><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else if (tile >= 8) glm_gu_dec_kernel<TY, 8><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else glm_gu_dec_kernel<TY, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}
// tensor-core form: tile = -NTL (1, 2 or 4 n8 tiles of entries per warp)
template <int TY>
void launch_gu_mma(int ntl, unsigned gy, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                   const int32_t* ent_tok, const block_q8_1* X, const GlmExpertLayout& L, float* gate, float* up) {
    if constexpr (has_mma<TY>::value) {
        const dim3 grid((unsigned) ((2 * L.n_ff + 15) / 16), gy);
        if (ntl >= 4) glm_gu_mma_kernel<TY, 4><<<grid, 32 * kMmaWarps, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else if (ntl >= 2) glm_gu_mma_kernel<TY, 2><<<grid, 32 * kMmaWarps, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else glm_gu_mma_kernel<TY, 1><<<grid, 32 * kMmaWarps, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}
template <int TY>
void launch_down_mma(int ntl, unsigned gy, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                     const int32_t* ent_dst, const block_q8_1* hq, const GlmExpertLayout& L, float* out) {
    if constexpr (has_mma<TY>::value) {
        const dim3 grid((unsigned) ((L.n_embd + 15) / 16), gy);
        if (ntl >= 4) glm_down_mma_kernel<TY, 4><<<grid, 32 * kMmaWarps, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else if (ntl >= 2) glm_down_mma_kernel<TY, 2><<<grid, 32 * kMmaWarps, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else glm_down_mma_kernel<TY, 1><<<grid, 32 * kMmaWarps, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
}
template <int TY>
void launch_down_dec(int tile, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                     const int32_t* ent_dst, const block_q8_1* hq, const GlmExpertLayout& L, float* out) {
    if constexpr (has_dec<TY>::value) {
        if (tile >= 16) glm_down_dec_kernel<TY, 16><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else if (tile >= 8) glm_down_dec_kernel<TY, 8><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else glm_down_dec_kernel<TY, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
}

}  // namespace

bool glm_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    return gu_ok(gu_type) && d_ok(d_type) && n_embd > 0 && n_ff > 0 && n_embd % 256 == 0 && n_ff % 256 == 0;
}

GlmExpertLayout glm_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    GlmExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = row_bytes(gu_type, n_embd);
    L.d_row = row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    return L;
}

size_t glm_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    return 2 * ((f + 255) & ~(size_t) 255) +
           (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255);
}

void glm_expert_grouped(const GlmExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                        int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, cudaStream_t s,
                        float clamp, int64_t grid_groups, SwigluExp exp_mode, MmvqOrder order, int tile) {
    glm_expert_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch, out, s, clamp,
                       grid_groups, exp_mode, order, tile, 0);
}

void glm_expert_grouped(const GlmExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                        int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, cudaStream_t s,
                        float clamp, int64_t grid_groups, SwigluExp exp_mode, MmvqOrder order, int tile, int ne_hint_in) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!glm_expert_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff))
        throw std::runtime_error("glm_expert_grouped: unsupported type pair / dimensions");
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 2 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    const int64_t gy = (grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;

    const bool col1 = order == MmvqOrder::Col1;
    const int64_t epg = ne_hint_in > 0 ? ne_hint_in : (cap_entries + cap_groups - 1) / cap_groups;
    const int ne_hint = epg <= 1 ? 1 : epg == 2 ? 2 : 4;
    // the fast kernels: tile 0, and tile 1 (the row kernel, the default: the decode window calls it with cap_entries =
    // cap_groups) for up to 4 entries per group; the prompt paths (tens of entries per expert) keep their kernels
    const bool fast_tile = tile == 0 || (tile == 1 && epg <= 4);
    const int rpb = col1 ? kCol1RowsPerBlock : kRowsPerBlock;
    const dim3 ggu((unsigned) ((2 * L.n_ff + rpb - 1) / rpb), (unsigned) gy);
#define GLM_GU(TY)                                                                                              \
    if (col1) glm_gu_col1_kernel<TY><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
    else if (tile < 0 && has_mma<TY>::value && !sm75_paths()) launch_gu_mma<TY>(-tile, ggu.y, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
    else if (tile > 1 && has_dec<TY>::value) launch_gu_dec<TY>(tile, ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
    else if (fast_tile && f2_gu_on<TY>(L)) launch_gu_f2<TY>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
    else if (fast_tile && fast_gu_on<TY>(L)) launch_gu_fast<TY>(ne_hint, ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
    else if (tile == 0 && sm_gu_on<TY>(L)) launch_gu_sm<TY>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
    else glm_gu_kernel<TY><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up)
    switch (L.gu_type) {
        GLM_EXPERT_TYPES(GLM_GU)
        default: glm_gq_gu(L.gu_type, col1, ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
    }
#undef GLM_GU
    check("glm_expert_grouped/gate-up");

    const long long nh = (long long) cap_entries * L.n_ff;
    const unsigned nbk = (unsigned) ((nh + 255) / 256);
    switch (exp_mode) {
        case SwigluExp::Llama: glm_swiglu_q8_1_kernel<0><<<nbk, 256, 0, s>>>(gate, up, grp_start, n_groups, (int) L.n_ff, clamp, hq); break;
        case SwigluExp::Strata: glm_swiglu_q8_1_kernel<1><<<nbk, 256, 0, s>>>(gate, up, grp_start, n_groups, (int) L.n_ff, clamp, hq); break;
        default: glm_swiglu_q8_1_kernel<2><<<nbk, 256, 0, s>>>(gate, up, grp_start, n_groups, (int) L.n_ff, clamp, hq); break;
    }
    check("glm_expert_grouped/swiglu");

    const dim3 gd((unsigned) ((L.n_embd + rpb - 1) / rpb), (unsigned) gy);
#define GLM_DOWN(TY)                                                                                              \
    if (col1) glm_down_col1_kernel<TY><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
    else if (tile < 0 && has_mma<TY>::value && !sm75_paths()) launch_down_mma<TY>(-tile, gd.y, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
    else if (tile > 1 && has_dec<TY>::value) launch_down_dec<TY>(tile, gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
    else if (fast_tile && f2_down_on<TY>(L)) launch_down_f2<TY>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
    else if (fast_tile && fast_down_on<TY>(L)) launch_down_fast<TY>(ne_hint, gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
    else if (tile == 0 && sm_down_on<TY>(L)) launch_down_sm<TY>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
    else glm_down_kernel<TY><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out)
    switch (L.d_type) {
        GLM_EXPERT_TYPES(GLM_DOWN)
        default: glm_gq_down(L.d_type, col1, gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
    }
#undef GLM_DOWN
    check("glm_expert_grouped/down");
}

// ---------------------------------------------------------------- combine (llama.cpp arithmetic)
namespace {
// kurhah::combine_cpu_kernel's flag / CPU-row protocol with llama.cpp's arithmetic: ggml_mul(experts, weights) rounds each
// product, ggml_add chains left to right, then ggml_add of the shared expert (no fused multiply-add).
template <int K>
__global__ void glm_combine_kernel(const volatile uint32_t* flag, uint32_t value, const int32_t* __restrict__ cpu_list,
                                   const float4* rows4, const float4* __restrict__ parts4,
                                   const float* __restrict__ weights, const float4* __restrict__ shared4,
                                   float4* __restrict__ output4, int64_t n4, const uint32_t* skip_mask) {
    __shared__ uint32_t from_cpu;
    const int64_t tk = blockIdx.y;
    const int nc = cpu_list[0];
    if (threadIdx.x == 0) from_cpu = 0;
    __syncthreads();
    if (threadIdx.x == 0 && nc > 0) {
        uint32_t m = 0;
        for (int i = 0; i < nc; ++i) {
            const int ent = cpu_list[1 + i];
            if (ent / K == tk) m |= 1u << (ent % K);
        }
        from_cpu = m;
        while (*flag < value) __nanosleep(200);
        __threadfence_system();
    }
    __syncthreads();
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const uint32_t skip = skip_mask ? skip_mask[tk] : 0u;
    auto part = [&](int e) {
        const int64_t at = (tk * K + e) * n4 + c4;
        if (skip >> e & 1u) return make_float4(0.f, 0.f, 0.f, 0.f);
        return (from_cpu >> e & 1u) ? __ldcv(rows4 + at) : parts4[at];
    };
    weights += tk * K;
    const float w0 = __ldg(weights + 0);
    const float4 p0 = part(0);
    float4 sum = make_float4(__fmul_rn(p0.x, w0), __fmul_rn(p0.y, w0), __fmul_rn(p0.z, w0), __fmul_rn(p0.w, w0));
#pragma unroll
    for (int e = 1; e < K; ++e) {
        const float w = __ldg(weights + e);
        const float4 p = part(e);
        sum.x = __fadd_rn(sum.x, __fmul_rn(p.x, w));
        sum.y = __fadd_rn(sum.y, __fmul_rn(p.y, w));
        sum.z = __fadd_rn(sum.z, __fmul_rn(p.z, w));
        sum.w = __fadd_rn(sum.w, __fmul_rn(p.w, w));
    }
    const float4 sh = shared4[tk * n4 + c4];
    sum.x = __fadd_rn(sum.x, sh.x);
    sum.y = __fadd_rn(sum.y, sh.y);
    sum.z = __fadd_rn(sum.z, sh.z);
    sum.w = __fadd_rn(sum.w, sh.w);
    output4[tk * n4 + c4] = sum;
}
}  // namespace

void glm_moe_combine(const uint32_t* flag, uint32_t value, const int32_t* cpu_list, const float* rows, const float* parts,
                     const float* weights, const float* shared, float* output, int64_t n_embd, int k, int n_tok,
                     cudaStream_t stream, const uint32_t* skip_mask) {
    if (n_embd % 4 || ((uintptr_t) rows | (uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u)
        throw std::runtime_error("glm_moe_combine: rows must be 16-byte aligned float4 rows");
    const int64_t n4 = n_embd / 4;
    const dim3 grid((unsigned) ((n4 + 127) / 128), (unsigned) n_tok);
#define GLM_COMBINE(K) \
    glm_combine_kernel<K><<<grid, 128, 0, stream>>>(flag, value, cpu_list, (const float4*) rows, (const float4*) parts, \
                                                    weights, (const float4*) shared, (float4*) output, n4, skip_mask)
    switch (k) {
        case 8: GLM_COMBINE(8); break;
        case 1: GLM_COMBINE(1); break;
        case 2: GLM_COMBINE(2); break;
        case 4: GLM_COMBINE(4); break;
        default: throw std::runtime_error("glm_moe_combine: k must be 1, 2, 4 or 8");
    }
#undef GLM_COMBINE
    check("glm_moe_combine");
}

}  // namespace kurhah::glm
