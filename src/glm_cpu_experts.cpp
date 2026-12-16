// GLM-5.3-Flash / Ornith routed experts on the CPU (AVX2). See glm_cpu_experts.h for the contract.
//
// Every row kind is Kurhah's transcription of ggml's x86 AVX2 ggml_vec_dot_<type>_q8_K (IQ3_XXS, IQ3_S, IQ4_XS, Q6_K, Q4_K,
// Q3_K; llama.cpp ggml/src/ggml-cpu/arch/x86/quants.c, MIT; the IQ3_XXS / IQ3_S / IQ4_XS ones from llama.cpp 1cbfdd014, the
// source sha256 in third_party/README.md). The per-token arithmetic - decode, maddubs, scale madd, the order of the integer
// additions, the fp32 fmadd per block and the horizontal sum - is ggml's, operation for operation. What differs is the loop
// nest only: a block's weights are decoded once and applied to every token (ggml decodes per call), each token keeping its
// own accumulator. Strata's iq256_rows are no longer used here (their last bit differs from ggml x86 on part of the rows).
#include "glm_cpu_experts.h"
#include "gq_cpu.h"

#include <immintrin.h>
#include "platform/f16c_compat.h"   // _cvtsh_ss / _cvtss_sh on MSVC

#include <cmath>
#include <cstring>
#include <vector>

#include "strata/kernels/cpu/iq_avx2.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace kurhah {
namespace {

namespace cpu = strata::kernels::cpu;

inline float f16(uint16_t h) { return _cvtsh_ss(h); }

// ggml hsum_float_8 (arch/x86/quants.c)
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

// ggml get_scale_shuffle_q3k / _k4 / (arch/x86/quants.c)
inline __m256i shuffle_q3k(int i) {
    alignas(32) static const uint8_t k[128] = {
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
        4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
        8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
        12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15};
    return _mm256_load_si256((const __m256i*) k + i);
}
inline __m256i shuffle_k4(int i) {
    alignas(32) static const uint8_t k[256] = {
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
        4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
        6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
        8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
        12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15};
    return _mm256_load_si256((const __m256i*) k + i);
}
inline __m128i shuffle_q6k(int i) {
    alignas(16) static const uint8_t k[128] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
        8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
        12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};
    return _mm_load_si128((const __m128i*) k + i);
}

constexpr int kMaxNt = kGlmMaxTokens;

// ---- Q6_K x Q8_K: ggml_vec_dot_q6_K_q8_K, __AVX2__ branch ----
void q6k_rows(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, int nt, float* const* out, int r0, int r1) {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    for (int r = r0; r < r1; ++r) {
        const block_q6_K* x = (const block_q6_K*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* q4 = x[i].ql;
            const uint8_t* qh = x[i].qh;
            const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
            const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
            // the weights' side, token independent: q (the 8 vectors of 32 six-bit codes) and the 8 scale vectors
            __m256i q[8], sc[8];
            for (int j = 0, is = 0; j < QK_K / 128; ++j) {
                const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*) q4); q4 += 32;
                const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*) q4); q4 += 32;
                const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*) qh); qh += 32;
                const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
                const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
                const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
                const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);
                q[4 * j + 0] = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
                q[4 * j + 1] = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
                q[4 * j + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
                q[4 * j + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);
                for (int k = 0; k < 4; ++k) sc[4 * j + k] = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, shuffle_q6k(is + k)));
                is += 4;
            }
            const float xd = f16(x[i].d);
            for (int t = 0; t < nt; ++t) {
                const block_q8_K& yb = y[t][i];
                const float d = yb.d * xd;
                const int8_t* q8 = yb.qs;
                const __m256i q8sums = _mm256_loadu_si256((const __m256i*) yb.bsums);
                const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
                __m256i sumi = _mm256_setzero_si256();
                for (int j = 0; j < QK_K / 128; ++j) {
                    __m256i p16_0 = _mm256_maddubs_epi16(q[4 * j + 0], _mm256_loadu_si256((const __m256i*) (q8 + 0)));
                    __m256i p16_1 = _mm256_maddubs_epi16(q[4 * j + 1], _mm256_loadu_si256((const __m256i*) (q8 + 32)));
                    __m256i p16_2 = _mm256_maddubs_epi16(q[4 * j + 2], _mm256_loadu_si256((const __m256i*) (q8 + 64)));
                    __m256i p16_3 = _mm256_maddubs_epi16(q[4 * j + 3], _mm256_loadu_si256((const __m256i*) (q8 + 96)));
                    q8 += 128;
                    p16_0 = _mm256_madd_epi16(sc[4 * j + 0], p16_0);
                    p16_1 = _mm256_madd_epi16(sc[4 * j + 1], p16_1);
                    p16_2 = _mm256_madd_epi16(sc[4 * j + 2], p16_2);
                    p16_3 = _mm256_madd_epi16(sc[4 * j + 3], p16_3);
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
                }
                sumi = _mm256_sub_epi32(sumi, q8sclsub);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = hsum_float_8(acc[t]);
    }
}

// ---- IQ4_XS x Q8_K: ggml_vec_dot_iq4_xs_q8_K, __AVX2__ branch (llama.cpp commit 1cbfdd014, ggml-cpu/arch/x86/quants.c, MIT) ----
// Strata's iq256_rows are NOT bitwise this kernel (about 38 % of the dots differ in the last bits, tools/q35_cpu_check.cpp), so
// the Ornith trunk gate/up rows use ggml's: kvalues_iq4nl lookup, mul_add_epi8 (maddubs of |x| and sign(y, x)), the scale madd,
// the two integer accumulators and one fp32 fmadd per block, hsum_float_8. Loop nest only differs: the block's decoded
// 4-bit values are shared by the tokens (each token keeping its own accumulators), as for the K-quant rows above.
inline __m256i mul_add_epi8_ggml(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}
void iq4xs_rows(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, int nt, float* const* out, int r0, int r1) {
    static const int8_t kvalues_iq4nl_t[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const __m128i values128 = _mm_loadu_si128((const __m128i*) kvalues_iq4nl_t);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    for (int r = r0; r < r1; ++r) {
        const block_iq4_xs* x = (const block_iq4_xs*) (w + (size_t) r * rb);
        __m256 accum[kMaxNt];
        for (int t = 0; t < nt; ++t) accum[t] = _mm256_setzero_ps();
        for (int ibl = 0; ibl < nb; ++ibl) {
            const uint8_t* qs = x[ibl].qs;
            __m256i q4b[QK_K / 32];
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*) qs); qs += 16;
                const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*) qs); qs += 16;
                q4b[ib] = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                          _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
                q4b[ib + 1] = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
            }
            for (int t = 0; t < nt; ++t) {
                const int8_t* q8 = y[t][ibl].qs;
                uint16_t sh = x[ibl].scales_h;
                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int ib = 0; ib < QK_K / 32; ib += 2) {
                    const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i p16_1 = mul_add_epi8_ggml(q4b[ib], q8b_1);
                    const __m256i p16_2 = mul_add_epi8_ggml(q4b[ib + 1], q8b_2);
                    const int16_t ls1 = (int16_t) (((x[ibl].scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32);
                    const int16_t ls2 = (int16_t) (((x[ibl].scales_l[ib / 2] >> 4) | ((sh << 2) & 0x30)) - 32);
                    sh >>= 4;
                    const __m256i p_1 = _mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1));
                    const __m256i p_2 = _mm256_madd_epi16(p16_2, _mm256_set1_epi16(ls2));
                    sumi1 = _mm256_add_epi32(p_1, sumi1);
                    sumi2 = _mm256_add_epi32(p_2, sumi2);
                }
                accum[t] = _mm256_fmadd_ps(_mm256_set1_ps(f16(x[ibl].d) * y[t][ibl].d),
                                           _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accum[t]);
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = hsum_float_8(accum[t]);
    }
}

// ---- Q4_K x Q8_K: ggml_vec_dot_q4_K_q8_K, __AVX2__ branch ----
void q4k_rows(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, int nt, float* const* out, int r0, int r1) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    for (int r = r0; r < r1; ++r) {
        const block_q4_K* x = (const block_q4_K*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        __m128 acc_m[kMaxNt];
        for (int t = 0; t < nt; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
        for (int i = 0; i < nb; ++i) {
            const float xd = f16(x[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d), xdmin = f16(x[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin);
            uint32_t utmp[4];
            std::memcpy(utmp, x[i].scales, 12);
            utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            const uint32_t uaux = utmp[1] & kmask1;
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[2] = uaux;
            utmp[0] &= kmask1;
            const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
            const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
            const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
            const __m256i scales = MM256_SET_M128I(sc128, sc128);
            __m256i q4l[4], q4h[4], scale_l[4], scale_h[4];
            const uint8_t* q4 = x[i].qs;
            for (int j = 0; j < QK_K / 64; ++j) {
                scale_l[j] = _mm256_shuffle_epi8(scales, shuffle_k4(2 * j + 0));
                scale_h[j] = _mm256_shuffle_epi8(scales, shuffle_k4(2 * j + 1));
                const __m256i q4bits = _mm256_loadu_si256((const __m256i*) q4); q4 += 32;
                q4l[j] = _mm256_and_si256(q4bits, m4);
                q4h[j] = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            }
            for (int t = 0; t < nt; ++t) {
                const block_q8_K& yb = y[t][i];
                const float d = yb.d * xd;
                const float dmin = -yb.d * xdmin;
                const int8_t* q8 = yb.qs;
                const __m256i q8sums = _mm256_loadu_si256((const __m256i*) yb.bsums);
                const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
                const __m128i prod = _mm_madd_epi16(mins, q8s);
                acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
                __m256i sumi = _mm256_setzero_si256();
                for (int j = 0; j < QK_K / 64; ++j) {
                    __m256i p16l = _mm256_maddubs_epi16(q4l[j], _mm256_loadu_si256((const __m256i*) q8)); q8 += 32;
                    p16l = _mm256_madd_epi16(scale_l[j], p16l);
                    __m256i p16h = _mm256_maddubs_epi16(q4h[j], _mm256_loadu_si256((const __m256i*) q8)); q8 += 32;
                    p16h = _mm256_madd_epi16(scale_h[j], p16h);
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) {
            __m128 am = _mm_add_ps(acc_m[t], _mm_movehl_ps(acc_m[t], acc_m[t]));
            am = _mm_add_ss(am, _mm_movehdup_ps(am));
            out[t][r] = hsum_float_8(acc[t]) + _mm_cvtss_f32(am);
        }
    }
}

// ---- Q3_K x Q8_K: ggml_vec_dot_q3_K_q8_K, __AVX2__ branch ----
void q3k_rows(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, int nt, float* const* out, int r0, int r1) {
    constexpr uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i mone = _mm256_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);
    for (int r = r0; r < r1; ++r) {
        const block_q3_K* x = (const block_q3_K*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            uint32_t aux[3];
            std::memcpy(aux, x[i].scales, 12);
            __m128i scales128 = _mm_set_epi32(
                (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
                (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
                (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
                (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
            scales128 = _mm_sub_epi8(scales128, m32);
            const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
            const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
            const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
            const __m256i scales[2] = {MM256_SET_M128I(l_scales, l_scales), MM256_SET_M128I(h_scales, h_scales)};
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].hmask);
            // weights' side: the low-2-bit parts q3l, the high-bit parts q3h (2 where the high bit is clear) and scales
            __m256i q3l[8], q3h[8], sc[8];
            const uint8_t* q3 = x[i].qs;
            int bit = 0;
            for (int j = 0; j < QK_K / 128; ++j) {
                const __m256i q3bits = _mm256_loadu_si256((const __m256i*) q3); q3 += 32;
                for (int k = 0; k < 4; ++k, ++bit) {
                    q3l[4 * j + k] = k == 0 ? _mm256_and_si256(q3bits, m3)
                                            : _mm256_and_si256(_mm256_srli_epi16(q3bits, 2 * k), m3);
                    q3h[4 * j + k] = _mm256_slli_epi16(
                        _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
                    sc[4 * j + k] = _mm256_shuffle_epi8(scales[j], shuffle_q3k(k));
                }
            }
            const float xd = f16(x[i].d);
            for (int t = 0; t < nt; ++t) {
                const block_q8_K& yb = y[t][i];
                const float d = yb.d * xd;
                const int8_t* q8 = yb.qs;
                __m256i sumi = _mm256_setzero_si256();
                for (int j = 0; j < QK_K / 128; ++j) {
                    const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) (q8 + 0));
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) (q8 + 64));
                    const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) (q8 + 96));
                    q8 += 128;
                    __m256i p16_0 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l[4 * j + 0], q8_0), _mm256_maddubs_epi16(q3h[4 * j + 0], q8_0));
                    __m256i p16_1 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l[4 * j + 1], q8_1), _mm256_maddubs_epi16(q3h[4 * j + 1], q8_1));
                    __m256i p16_2 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l[4 * j + 2], q8_2), _mm256_maddubs_epi16(q3h[4 * j + 2], q8_2));
                    __m256i p16_3 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l[4 * j + 3], q8_3), _mm256_maddubs_epi16(q3h[4 * j + 3], q8_3));
                    p16_0 = _mm256_madd_epi16(sc[4 * j + 0], p16_0);
                    p16_1 = _mm256_madd_epi16(sc[4 * j + 1], p16_1);
                    p16_2 = _mm256_madd_epi16(sc[4 * j + 2], p16_2);
                    p16_3 = _mm256_madd_epi16(sc[4 * j + 3], p16_3);
                    p16_0 = _mm256_add_epi32(p16_0, p16_1);
                    p16_2 = _mm256_add_epi32(p16_2, p16_3);
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_2));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = hsum_float_8(acc[t]);
    }
}

// ---- IQ3_XXS x Q8_K: ggml_vec_dot_iq3_xxs_q8_K, __AVX2__ branch (llama.cpp 1cbfdd014, MIT) ----
// ggml's keven_signs_q2xs: entry i holds 8 bytes, byte j = -1 if bit j of ksigns_iq2xs[i] is set, else +1 (the table
// ds_cpu_experts.cpp rebuilds the same way; tools/q35_cpu_check.cpp compares the rows with ggml's text).
struct EvenSigns {
    alignas(32) uint64_t v[128];
    EvenSigns() {
        for (int i = 0; i < 128; ++i) {
            uint64_t e = 0;
            for (int j = 0; j < 8; ++j) e |= (uint64_t) (uint8_t) ((ksigns_iq2xs[i] >> j & 1) ? -1 : 1) << (8 * j);
            v[i] = e;
        }
    }
};
const EvenSigns kEven;

void iq3xxs_rows(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, int nt, float* const* out, int r0, int r1) {
    const uint64_t* signs64 = kEven.v;
    for (int r = r0; r < r1; ++r) {
        const block_iq3_xxs* x = (const block_iq3_xxs*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = f16(x[i].d);
            const uint8_t* q3 = x[i].qs;
            const uint8_t* gas = x[i].qs + QK_K / 4;
            // weights' side, token independent: the grid values and the sign-applied scale vectors of the 4 pairs of sub-blocks
            __m256i g1[4], g2[4], s1[4], s2[4], m1[4], m2[4];
            for (int k = 0; k < 4; ++k) {   // ib32 = 2k
                g1[k] = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                         iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
                q3 += 8;
                g2[k] = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                         iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
                q3 += 8;
                uint32_t aux32[2];
                std::memcpy(aux32, gas, 8);
                gas += 8;
                s1[k] = _mm256_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127],
                                          signs64[(aux32[0] >> 7) & 127], signs64[(aux32[0] >> 0) & 127]);
                s2[k] = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                          signs64[(aux32[1] >> 7) & 127], signs64[(aux32[1] >> 0) & 127]);
                m1[k] = _mm256_set1_epi16(2 * (uint16_t) (aux32[0] >> 28) + 1);
                m2[k] = _mm256_set1_epi16(2 * (uint16_t) (aux32[1] >> 28) + 1);
            }
            for (int t = 0; t < nt; ++t) {
                const block_q8_K& yb = y[t][i];
                const float d = xd * yb.d;
                const int8_t* q8 = yb.qs;
                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int k = 0; k < 4; ++k) {
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i dot1 = _mm256_maddubs_epi16(g1[k], _mm256_sign_epi8(q8_1, s1[k]));
                    const __m256i dot2 = _mm256_maddubs_epi16(g2[k], _mm256_sign_epi8(q8_2, s2[k]));
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, m1[k]));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, m2[k]));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = 0.25f * hsum_float_8(acc[t]);
    }
}

// ---- IQ3_S x Q8_K: ggml_vec_dot_iq3_s_q8_K, __AVX2__ branch (llama.cpp 1cbfdd014, MIT) ----
// Per block: the 9-bit grid indices (qs byte + the qh bit as bit 8, the first 8 of a pair from qh[2p], the next 8 from
// qh[2p+1]), the sign masks (the 32 sign bits of each 32-value group, 0xFF where negative: q8 -> (s ^ q8) - s), the
// scales 2*ls+1 of the two groups of each pair. The arithmetic and the lane placement are ggml's.
void iq3s_rows(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, int nt, float* const* out, int r0, int r1) {
    alignas(32) static const uint8_t kMask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                                   0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03};
    alignas(32) static const uint8_t kMask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                                   0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    const __m256i mask1 = _mm256_load_si256((const __m256i*) kMask1);
    const __m256i mask2 = _mm256_load_si256((const __m256i*) kMask2);
    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask = _mm256_set1_epi32(256);
    for (int r = r0; r < r1; ++r) {
        const block_iq3_s* x = (const block_iq3_s*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = f16(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            uint16_t signs[16];
            std::memcpy(signs, x[i].signs, sizeof(signs));
            // weights' side, token independent, for the 4 pairs of sub-blocks (ib32 = 2p, 2p + 1)
            __m256i g1[4], g2[4], s1[4], s2[4], m1[4], m2[4];
            for (int p = 0; p < QK_K / 64; ++p) {
                const __m256i idx_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) (qs + 16 * p)));
                __m256i ia = _mm256_set1_epi32(qh[2 * p + 0]);
                __m256i ib = _mm256_set1_epi32(qh[2 * p + 1]);
                ia = _mm256_and_si256(_mm256_sllv_epi32(ia, idx_shift), idx_mask);
                ib = _mm256_and_si256(_mm256_sllv_epi32(ib, idx_shift), idx_mask);
                ia = _mm256_or_si256(ia, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
                ib = _mm256_or_si256(ib, _mm256_cvtepi16_epi32(_mm256_extractf128_si256(idx_l, 1)));
                alignas(32) uint32_t ix[16];
                _mm256_store_si256((__m256i*) ix, ia);
                _mm256_store_si256((__m256i*) (ix + 8), ib);
                g1[p] = _mm256_set_epi32(iq3s_grid[ix[7]], iq3s_grid[ix[6]], iq3s_grid[ix[5]], iq3s_grid[ix[4]],
                                         iq3s_grid[ix[3]], iq3s_grid[ix[2]], iq3s_grid[ix[1]], iq3s_grid[ix[0]]);
                g2[p] = _mm256_set_epi32(iq3s_grid[ix[15]], iq3s_grid[ix[14]], iq3s_grid[ix[13]], iq3s_grid[ix[12]],
                                         iq3s_grid[ix[11]], iq3s_grid[ix[10]], iq3s_grid[ix[9]], iq3s_grid[ix[8]]);
                __m256i aux = _mm256_set1_epi32(signs[4 * p + 0] | (signs[4 * p + 1] << 16));
                aux = _mm256_and_si256(_mm256_shuffle_epi8(aux, mask1), mask2);
                s1[p] = _mm256_cmpeq_epi8(aux, mask2);
                aux = _mm256_set1_epi32(signs[4 * p + 2] | (signs[4 * p + 3] << 16));
                aux = _mm256_and_si256(_mm256_shuffle_epi8(aux, mask1), mask2);
                s2[p] = _mm256_cmpeq_epi8(aux, mask2);
                const uint8_t sc = x[i].scales[p];
                m1[p] = _mm256_set1_epi16(2 * (uint16_t) (sc & 0xf) + 1);
                m2[p] = _mm256_set1_epi16(2 * (uint16_t) (sc >> 4) + 1);
            }
            for (int t = 0; t < nt; ++t) {
                const block_q8_K& yb = y[t][i];
                const float d = xd * yb.d;
                const int8_t* q8 = yb.qs;
                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int p = 0; p < QK_K / 64; ++p) {
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s1[p], q8_1), s1[p]);
                    const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2[p], q8_2), s2[p]);
                    const __m256i dot1 = _mm256_maddubs_epi16(g1[p], q8s_1);
                    const __m256i dot2 = _mm256_maddubs_epi16(g2[p], q8s_2);
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, m1[p]));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, m2[p]));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = hsum_float_8(acc[t]);
    }
}

}  // namespace

// The other 256-value types with a Q8_K activation (Q2_K Q5_K IQ2_XXS IQ2_XS IQ1_S IQ2_S IQ1_M): ggml's own x86 vec_dot through the
// generic CPU tier (src/gq_cpu.h), one row at a time. The 32-value types (Q4_0 .. Q8_0, IQ4_NL, MXFP4) take Q8_0 / Q8_1
// activations and have no kernel here: their layers stay on the GPU (the windows check it before they start).
static bool gq_q8k_type(int t) noexcept {
    return t == 10 || t == 13 || t == 16 || t == 17 || t == 19 || t == 22 || t == 29;
}
bool glm_cpu_type_supported(int t) noexcept {
    return t == kGlmQ3K || t == kGlmQ4K || t == kGlmQ6K || t == kGlmIQ3XXS || t == kGlmIQ3S || t == kGlmIQ4XS || gq_q8k_type(t);
}
bool glm_cpu_supported(int gu_type, int d_type) noexcept {
    return glm_cpu_type_supported(gu_type) && glm_cpu_type_supported(d_type);
}

size_t glm_cpu_row_bytes(int t, int n) noexcept {
    if (!glm_cpu_type_supported(t) || n <= 0 || n % QK_K) return 0;
    const size_t nb = (size_t) n / QK_K;
    switch (t) {
        case kGlmQ3K: return nb * sizeof(block_q3_K);
        case kGlmQ4K: return nb * sizeof(block_q4_K);
        case kGlmQ6K: return nb * sizeof(block_q6_K);
        case kGlmIQ3XXS: return nb * sizeof(block_iq3_xxs);
        case kGlmIQ3S: return nb * sizeof(block_iq3_s);
        case kGlmIQ4XS: return nb * sizeof(block_iq4_xs);
        default: return gq::gq_cpu_row_bytes(t, n);
    }
}

void glm_cpu_quant(const float* x, void* q8k, int n) { cpu::q8k_quant_avx2(x, q8k, n); }

void glm_cpu_dot_rows(int t, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
                      int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += kMaxNt) {   // more than kGlmMaxTokens tokens go in groups
        const int k = nt - t0 < kMaxNt ? nt - t0 : kMaxNt;
        switch (t) {
            case kGlmIQ4XS: iq4xs_rows(w, rb, nb, (const block_q8_K* const*) act + t0, k, out + t0, r0, r1); break;
            case kGlmIQ3XXS: iq3xxs_rows(w, rb, nb, (const block_q8_K* const*) act + t0, k, out + t0, r0, r1); break;
            case kGlmIQ3S: iq3s_rows(w, rb, nb, (const block_q8_K* const*) act + t0, k, out + t0, r0, r1); break;
            case kGlmQ6K: q6k_rows(w, rb, nb, (const block_q8_K* const*) act + t0, k, out + t0, r0, r1); break;
            case kGlmQ4K: q4k_rows(w, rb, nb, (const block_q8_K* const*) act + t0, k, out + t0, r0, r1); break;
            case kGlmQ3K: q3k_rows(w, rb, nb, (const block_q8_K* const*) act + t0, k, out + t0, r0, r1); break;
            default:
                if (gq_q8k_type(t))
                    for (int r = r0; r < r1; ++r)
                        for (int q = 0; q < k; ++q) out[t0 + q][r] = gq::gq_cpu_dot_row(t, w + (size_t) r * rb, act[t0 + q], n);
                break;
        }
    }
}

void glm_cpu_swiglu_clamp(const float* g, const float* u, float* h, int n, float L) {
    // ggml_compute_forward_swiglu_clamp_f32 (ggml-cpu/ops.cpp): scalar, glibc expf, no contraction (-ffp-contract=off)
    for (int k = 0; k < n; ++k) {
        const float gate = std::fmin(g[k], L);
        const float up = std::fmax(-L, std::fmin(u[k], L));
        h[k] = gate / (1.f + expf(-gate)) * up;
    }
}

void glm_cpu_expert_rows_multi(const GlmCpuExpert& e, const float* const* x, int nt, float* const* out) {
    thread_local std::vector<uint8_t> qx, qh;
    thread_local std::vector<float> g, u, h;
    const size_t xb = glm_cpu_q8k_bytes(e.n_embd), hb = glm_cpu_q8k_bytes(e.n_ff);
    for (int t0 = 0; t0 < nt; t0 += kMaxNt) {
        const int k = nt - t0 < kMaxNt ? nt - t0 : kMaxNt;
        qx.resize(k * xb);
        qh.resize(k * hb);
        g.resize((size_t) k * e.n_ff);
        u.resize((size_t) k * e.n_ff);
        h.resize((size_t) k * e.n_ff);
        const void* ax[kMaxNt];
        const void* ah[kMaxNt];
        float* go[kMaxNt];
        float* uo[kMaxNt];
        float* oo[kMaxNt];
        for (int t = 0; t < k; ++t) {
            glm_cpu_quant(x[t0 + t], qx.data() + t * xb, e.n_embd);
            ax[t] = qx.data() + t * xb;
            ah[t] = qh.data() + t * hb;
            go[t] = g.data() + (size_t) t * e.n_ff;
            uo[t] = u.data() + (size_t) t * e.n_ff;
            oo[t] = out[t0 + t];
        }
        glm_cpu_dot_rows(e.gu_type, e.gate, e.gate_row, e.n_embd, ax, k, go, 0, e.n_ff);
        glm_cpu_dot_rows(e.gu_type, e.up, e.up_row, e.n_embd, ax, k, uo, 0, e.n_ff);
        for (int t = 0; t < k; ++t) {
            glm_cpu_swiglu_clamp(go[t], uo[t], h.data() + (size_t) t * e.n_ff, e.n_ff, e.clamp);
            glm_cpu_quant(h.data() + (size_t) t * e.n_ff, qh.data() + t * hb, e.n_ff);
        }
        glm_cpu_dot_rows(e.d_type, e.down, e.down_row, e.n_ff, ah, k, oo, 0, e.n_embd);
    }
}

void glm_cpu_expert_rows(const GlmCpuExpert& e, const float* x, float* out) {
    const float* xs[1] = {x};
    float* os[1] = {out};
    glm_cpu_expert_rows_multi(e, xs, 1, os);
}

}  // namespace kurhah
