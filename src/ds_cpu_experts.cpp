// DeepSeek V4.1 Flash routed experts on the CPU (AVX2). See ds_cpu_experts.h for the contract.
//
// Transcribed arithmetic (MIT, third_party/README.md): the __AVX2__ branches of ggml_vec_dot_q2_K_q8_K,
// ggml_vec_dot_iq2_xxs_q8_K, ggml_vec_dot_iq2_xs_q8_K, ggml_vec_dot_iq2_s_q8_K, ggml_vec_dot_iq3_xxs_q8_K and
// ggml_vec_dot_iq1_s_q8_K, with mul_add_epi8, hsum_float_8, get_scale_shuffle(_q3k/_k4) and the keven_signs_q2xs table
// (rebuilt here from ksigns_iq2xs; tools/ds_cpu_check.cpp compares it with ggml's literal table): llama.cpp
// ggml/src/ggml-cpu/arch/x86/quants.c, sha256 3c489fdc77e3ab484a5f188bff9c60c0e9483c951ed65c1a562a04c249d5628e (the
// same file in llama.cpp 61b3fb5d and b9acf138).
//
// Per token the arithmetic is ggml's operation for operation: the same maddubs / madd pairings (they saturate or not on the
// same int16 pairs), the same per-lane int32 sums, one fp32 fmadd per block in block order, the same horizontal sum and
// final scale. Integer additions are exact, so only their lane placement matters, not their order. The one scalar fp
// accumulation of ggml's x86 code (IQ1_S's accum1 += d * sumi1) is an fma in llama.cpp's build (gcc -O3 -march=native,
// default -ffp-contract=fast; vfmadd231ss in libggml-cpu.so's ggml_vec_dot_iq1_s_q8_K) and is written as std::fma here;
// this file is compiled with -ffp-contract=off so nothing else contracts. What differs from ggml is the loop nest only: a
// block's weights are decoded once and applied to every token (ggml decodes per call), each token with its accumulators.
#include "ds_cpu_experts.h"
#include "gq_cpu.h"

#include <immintrin.h>
#include "platform/f16c_compat.h"   // _cvtsh_ss / _cvtss_sh on MSVC

#include <cmath>
#include <cstring>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace kurhah {
namespace {

inline float f16(uint16_t h) { return _cvtsh_ss(h); }

// ggml hsum_float_8
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

// ggml get_scale_shuffle_q3k / get_scale_shuffle_k4 / get_scale_shuffle
alignas(32) const uint8_t kShufQ3k[128] = {
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
    8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
    12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15};
alignas(32) const uint8_t kShufK4[256] = {
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
    6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
    8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
    12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
    14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15};
alignas(16) const uint8_t kShuf16[128] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
    12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};
inline __m256i shuffle_q3k(int i) { return _mm256_load_si256((const __m256i*) kShufQ3k + i); }
inline __m256i shuffle_k4(int i) { return _mm256_load_si256((const __m256i*) kShufK4 + i); }
inline __m128i shuffle_16(int i) { return _mm_load_si128((const __m128i*) kShuf16 + i); }

// ggml's keven_signs_q2xs: entry i holds 8 bytes, byte j = -1 if bit j of ksigns_iq2xs[i] is set, else +1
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

constexpr int kMaxNt = kGlmMaxTokens;
using Q8K = block_q8_K;

// ---- Q2_K x Q8_K: ggml_vec_dot_q2_K_q8_K, __AVX2__ branch ----
void q2k_rows(const uint8_t* w, size_t rb, int nb, const Q8K* const* y, int nt, float* const* out, int r0, int r1) {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);
    for (int r = r0; r < r1; ++r) {
        const block_q2_K* x = (const block_q2_K*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = f16(x[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d);
            const float xdmin = f16(x[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin);
            const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*) x[i].scales);
            const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
            const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
            const __m256i mins = _mm256_cvtepi8_epi16(mins8);
            const __m256i all_scales = _mm256_cvtepi8_epi16(scales8);
            const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
            const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
            const __m256i scales[2] = {MM256_SET_M128I(l_scales, l_scales), MM256_SET_M128I(h_scales, h_scales)};
            __m256i q2v[8], sc[8];
            const uint8_t* q2 = x[i].qs;
            for (int j = 0; j < QK_K / 128; ++j) {
                const __m256i q2bits = _mm256_loadu_si256((const __m256i*) q2); q2 += 32;
                q2v[4 * j + 0] = _mm256_and_si256(q2bits, m3);
                q2v[4 * j + 1] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
                q2v[4 * j + 2] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
                q2v[4 * j + 3] = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);
                for (int k = 0; k < 4; ++k) sc[4 * j + k] = _mm256_shuffle_epi8(scales[j], shuffle_q3k(k));
            }
            for (int t = 0; t < nt; ++t) {
                const Q8K& yb = y[t][i];
                const float d = yb.d * xd;
                const float dmin = -yb.d * xdmin;
                const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*) yb.bsums));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc[t]);
                const int8_t* q8 = yb.qs;
                __m256i sumi = _mm256_setzero_si256();
                for (int j = 0; j < QK_K / 128; ++j) {
                    const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    __m256i p0 = _mm256_maddubs_epi16(q2v[4 * j + 0], q8_0);
                    __m256i p1 = _mm256_maddubs_epi16(q2v[4 * j + 1], q8_1);
                    __m256i p2 = _mm256_maddubs_epi16(q2v[4 * j + 2], q8_2);
                    __m256i p3 = _mm256_maddubs_epi16(q2v[4 * j + 3], q8_3);
                    p0 = _mm256_madd_epi16(sc[4 * j + 0], p0);
                    p1 = _mm256_madd_epi16(sc[4 * j + 1], p1);
                    p2 = _mm256_madd_epi16(sc[4 * j + 2], p2);
                    p3 = _mm256_madd_epi16(sc[4 * j + 3], p3);
                    p0 = _mm256_add_epi32(p0, p1);
                    p2 = _mm256_add_epi32(p2, p3);
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p2));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = hsum_float_8(acc[t]);
    }
}

// ---- IQ2_XXS x Q8_K: ggml_vec_dot_iq2_xxs_q8_K, __AVX2__ branch ----
void iq2xxs_rows(const uint8_t* w, size_t rb, int nb, const Q8K* const* y, int nt, float* const* out, int r0, int r1) {
    const uint64_t* signs64 = kEven.v;
    for (int r = r0; r < r1; ++r) {
        const block_iq2_xxs* x = (const block_iq2_xxs*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = f16(x[i].d);
            const uint16_t* q2 = x[i].qs;
            __m256i g1[4], g2[4], s1[4], s2[4], m1[4], m2[4];
            for (int k = 0; k < 4; ++k) {   // ib32 = 2k
                uint32_t aux32[4];
                std::memcpy(aux32, q2, 4 * sizeof(uint32_t)); q2 += 8;
                const uint8_t* aux8 = (const uint8_t*) aux32;
                g1[k] = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
                g2[k] = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
                s1[k] = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                          signs64[(aux32[1] >> 7) & 127], signs64[(aux32[1] >> 0) & 127]);
                s2[k] = _mm256_set_epi64x(signs64[(aux32[3] >> 21) & 127], signs64[(aux32[3] >> 14) & 127],
                                          signs64[(aux32[3] >> 7) & 127], signs64[(aux32[3] >> 0) & 127]);
                const uint16_t ls1 = aux32[1] >> 28;
                const uint16_t ls2 = aux32[3] >> 28;
                m1[k] = _mm256_set1_epi16(2 * ls1 + 1);
                m2[k] = _mm256_set1_epi16(2 * ls2 + 1);
            }
            for (int t = 0; t < nt; ++t) {
                const Q8K& yb = y[t][i];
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
        for (int t = 0; t < nt; ++t) out[t][r] = 0.125f * hsum_float_8(acc[t]);
    }
}

// ---- IQ2_XS x Q8_K: ggml_vec_dot_iq2_xs_q8_K, __AVX2__ branch ----
void iq2xs_rows(const uint8_t* w, size_t rb, int nb, const Q8K* const* y, int nt, float* const* out, int r0, int r1) {
    const __m256i mone = _mm256_set1_epi8(1);
    alignas(32) static const uint8_t block_sign_shuffle_mask_1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06};
    alignas(32) static const uint8_t block_sign_shuffle_mask_2[32] = {
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e};
    alignas(32) static const uint8_t bit_selector_mask_bytes[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    alignas(32) static const uint8_t k_bit_helper[32] = {
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00};
    const __m256i bit_selector_mask = _mm256_load_si256((const __m256i*) bit_selector_mask_bytes);
    const __m256i block_sign_shuffle_1 = _mm256_load_si256((const __m256i*) block_sign_shuffle_mask_1);
    const __m256i block_sign_shuffle_2 = _mm256_load_si256((const __m256i*) block_sign_shuffle_mask_2);
    const __m256i bit_helper = _mm256_load_si256((const __m256i*) k_bit_helper);
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);
    for (int r = r0; r < r1; ++r) {
        const block_iq2_xs* x = (const block_iq2_xs*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = f16(x[i].d);
            const uint16_t* q2 = x[i].qs;
            uint64_t aux64;
            std::memcpy(&aux64, x[i].scales, 8);
            __m128i stmp = _mm_set1_epi64x((long long) aux64);
            stmp = _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
            const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);
            __m256i q[8], sg[8], sc[8];
            for (int h = 0; h < 2; ++h) {   // ib32 = 4h
                const int ib32 = 4 * h;
                const __m256i q2_data = _mm256_loadu_si256((const __m256i*) q2); q2 += 16;
                alignas(32) uint16_t gindex[16];
                _mm256_store_si256((__m256i*) gindex, _mm256_and_si256(q2_data, m511));
                const __m256i partial_sign_bits = _mm256_srli_epi16(q2_data, 9);
                const __m256i partial_sign_bits_upper = _mm256_srli_epi16(q2_data, 13);
                const __m256i partial_sign_bits_for_counting = _mm256_xor_si256(partial_sign_bits, partial_sign_bits_upper);
                const __m256i odd_bits = _mm256_shuffle_epi8(bit_helper, partial_sign_bits_for_counting);
                const __m256i full_sign_bits = _mm256_or_si256(partial_sign_bits, odd_bits);
                q[4 * h + 0] = _mm256_set_epi64x(iq2xs_grid[gindex[3]], iq2xs_grid[gindex[2]], iq2xs_grid[gindex[1]], iq2xs_grid[gindex[0]]);
                q[4 * h + 1] = _mm256_set_epi64x(iq2xs_grid[gindex[7]], iq2xs_grid[gindex[6]], iq2xs_grid[gindex[5]], iq2xs_grid[gindex[4]]);
                q[4 * h + 2] = _mm256_set_epi64x(iq2xs_grid[gindex[11]], iq2xs_grid[gindex[10]], iq2xs_grid[gindex[9]], iq2xs_grid[gindex[8]]);
                q[4 * h + 3] = _mm256_set_epi64x(iq2xs_grid[gindex[15]], iq2xs_grid[gindex[14]], iq2xs_grid[gindex[13]], iq2xs_grid[gindex[12]]);
                const __m128i full_signs_l = _mm256_castsi256_si128(full_sign_bits);
                const __m128i full_signs_h = _mm256_extractf128_si256(full_sign_bits, 1);
                const __m256i full_signs_1 = MM256_SET_M128I(full_signs_l, full_signs_l);
                const __m256i full_signs_2 = MM256_SET_M128I(full_signs_h, full_signs_h);
                __m256i signs;
                signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_1);
                signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                sg[4 * h + 0] = _mm256_or_si256(signs, mone);
                signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_2);
                signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                sg[4 * h + 1] = _mm256_or_si256(signs, mone);
                signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_1);
                signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                sg[4 * h + 2] = _mm256_or_si256(signs, mone);
                signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_2);
                signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
                sg[4 * h + 3] = _mm256_or_si256(signs, mone);
                for (int k = 0; k < 4; ++k) sc[4 * h + k] = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, shuffle_16(ib32 + k)));
            }
            for (int t = 0; t < nt; ++t) {
                const Q8K& yb = y[t][i];
                const float d = xd * yb.d;
                const int8_t* q8 = yb.qs;
                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int h = 0; h < 2; ++h) {
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8_4 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i dot1 = _mm256_maddubs_epi16(q[4 * h + 0], _mm256_sign_epi8(q8_1, sg[4 * h + 0]));
                    const __m256i dot2 = _mm256_maddubs_epi16(q[4 * h + 1], _mm256_sign_epi8(q8_2, sg[4 * h + 1]));
                    const __m256i dot3 = _mm256_maddubs_epi16(q[4 * h + 2], _mm256_sign_epi8(q8_3, sg[4 * h + 2]));
                    const __m256i dot4 = _mm256_maddubs_epi16(q[4 * h + 3], _mm256_sign_epi8(q8_4, sg[4 * h + 3]));
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, sc[4 * h + 0]));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, sc[4 * h + 1]));
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot3, sc[4 * h + 2]));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot4, sc[4 * h + 3]));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = 0.125f * hsum_float_8(acc[t]);
    }
}

// ---- IQ2_S x Q8_K: ggml_vec_dot_iq2_s_q8_K, __AVX2__ branch ----
void iq2s_rows(const uint8_t* w, size_t rb, int nb, const Q8K* const* y, int nt, float* const* out, int r0, int r1) {
    alignas(32) static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                                    0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03};
    alignas(32) static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                                    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);
    const __m256i mask1 = _mm256_load_si256((const __m256i*) k_mask1);
    const __m256i mask2 = _mm256_load_si256((const __m256i*) k_mask2);
    for (int r = r0; r < r1; ++r) {
        const block_iq2_s* x = (const block_iq2_s*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = f16(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            const uint16_t* signs = (const uint16_t*) (x[i].qs + QK_K / 8);
            uint64_t aux64;
            std::memcpy(&aux64, x[i].scales, 8);
            const __m128i scales8 = _mm_add_epi8(
                _mm_slli_epi16(_mm_and_si128(_mm_set_epi64x((long long) (aux64 >> 4), (long long) aux64), m4), 1), m1);
            const __m256i scales16 = _mm256_cvtepi8_epi16(scales8);   // 0 2 4 6 8 10 12 14 1 3 5 7 9 11 13 15
            __m256i q2a[4], q2b[4], sa[4], sb[4], sca[4], scb[4];
            for (int k = 0; k < 4; ++k) {   // ib32 = 2k
                const int ib32 = 2 * k;
                q2a[k] = _mm256_set_epi64x(iq2s_grid[qs[3] | ((qh[ib32 + 0] << 2) & 0x300)],
                                           iq2s_grid[qs[2] | ((qh[ib32 + 0] << 4) & 0x300)],
                                           iq2s_grid[qs[1] | ((qh[ib32 + 0] << 6) & 0x300)],
                                           iq2s_grid[qs[0] | ((qh[ib32 + 0] << 8) & 0x300)]);
                q2b[k] = _mm256_set_epi64x(iq2s_grid[qs[7] | ((qh[ib32 + 1] << 2) & 0x300)],
                                           iq2s_grid[qs[6] | ((qh[ib32 + 1] << 4) & 0x300)],
                                           iq2s_grid[qs[5] | ((qh[ib32 + 1] << 6) & 0x300)],
                                           iq2s_grid[qs[4] | ((qh[ib32 + 1] << 8) & 0x300)]);
                qs += 8;
                __m256i aux256 = _mm256_set1_epi32(signs[0] | ((uint32_t) signs[1] << 16));
                aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
                sa[k] = _mm256_cmpeq_epi8(aux256, mask2);
                aux256 = _mm256_set1_epi32(signs[2] | ((uint32_t) signs[3] << 16));
                aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
                sb[k] = _mm256_cmpeq_epi8(aux256, mask2);
                signs += 4;
                sca[k] = _mm256_shuffle_epi8(scales16, shuffle_k4(ib32 + 0));
                scb[k] = _mm256_shuffle_epi8(scales16, shuffle_k4(ib32 + 1));
            }
            for (int t = 0; t < nt; ++t) {
                const Q8K& yb = y[t][i];
                const float d = xd * yb.d;
                const int8_t* q8 = yb.qs;
                __m256i sumi1 = _mm256_setzero_si256();
                __m256i sumi2 = _mm256_setzero_si256();
                for (int k = 0; k < 4; ++k) {
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(sa[k], q8_1), sa[k]);
                    const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(sb[k], q8_2), sb[k]);
                    const __m256i dot1 = _mm256_maddubs_epi16(q2a[k], q8s_1);
                    const __m256i dot2 = _mm256_maddubs_epi16(q2b[k], q8s_2);
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, sca[k]));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, scb[k]));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = 0.125f * hsum_float_8(acc[t]);
    }
}

// ---- IQ3_XXS x Q8_K: ggml_vec_dot_iq3_xxs_q8_K, __AVX2__ branch ----
void iq3xxs_rows(const uint8_t* w, size_t rb, int nb, const Q8K* const* y, int nt, float* const* out, int r0, int r1) {
    const uint64_t* signs64 = kEven.v;
    for (int r = r0; r < r1; ++r) {
        const block_iq3_xxs* x = (const block_iq3_xxs*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const float xd = f16(x[i].d);
            const uint8_t* q3 = x[i].qs;
            const uint8_t* gas = x[i].qs + QK_K / 4;
            __m256i g1[4], g2[4], s1[4], s2[4], m1[4], m2[4];
            for (int k = 0; k < 4; ++k) {   // ib32 = 2k
                g1[k] = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                         iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
                q3 += 8;
                g2[k] = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                         iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
                q3 += 8;
                uint32_t aux32[2];
                std::memcpy(aux32, gas, 8); gas += 8;
                s1[k] = _mm256_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127],
                                          signs64[(aux32[0] >> 7) & 127], signs64[(aux32[0] >> 0) & 127]);
                s2[k] = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                          signs64[(aux32[1] >> 7) & 127], signs64[(aux32[1] >> 0) & 127]);
                const uint16_t ls1 = aux32[0] >> 28;
                const uint16_t ls2 = aux32[1] >> 28;
                m1[k] = _mm256_set1_epi16(2 * ls1 + 1);
                m2[k] = _mm256_set1_epi16(2 * ls2 + 1);
            }
            for (int t = 0; t < nt; ++t) {
                const Q8K& yb = y[t][i];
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

// ---- IQ1_S x Q8_K: ggml_vec_dot_iq1_s_q8_K, __AVX2__ branch (the index arithmetic of its non-BMI2 form; the __BMI2__
// form llama.cpp compiles on this CPU builds the same indices with _pdep_u64) ----
void iq1s_rows(const uint8_t* w, size_t rb, int nb, const Q8K* const* y, int nt, float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const block_iq1_s* x = (const block_iq1_s*) (w + (size_t) r * rb);
        __m256 acc[kMaxNt];
        float acc1[kMaxNt];
        for (int t = 0; t < nt; ++t) { acc[t] = _mm256_setzero_ps(); acc1[t] = 0; }
        for (int i = 0; i < nb; ++i) {
            const float xd = f16(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint16_t* qh = x[i].qh;
            // weights' side: q1b (the grid bytes, 0..2 as int8) and |q1b| for mul_add_epi8, the scales and delta signs
            __m256i q1a[4], q1b[4], aa[4], ab[4], la[4], lb[4];
            int sl1[4], sl2[4];
            for (int k = 0; k < 4; ++k) {   // ib = 2k
                const int ib = 2 * k;
                q1a[k] = _mm256_set_epi64x(iq1s_grid[qs[3] | ((qh[ib + 0] >> 1) & 0x700)], iq1s_grid[qs[2] | ((qh[ib + 0] << 2) & 0x700)],
                                           iq1s_grid[qs[1] | ((qh[ib + 0] << 5) & 0x700)], iq1s_grid[qs[0] | ((qh[ib + 0] << 8) & 0x700)]);
                q1b[k] = _mm256_set_epi64x(iq1s_grid[qs[7] | ((qh[ib + 1] >> 1) & 0x700)], iq1s_grid[qs[6] | ((qh[ib + 1] << 2) & 0x700)],
                                           iq1s_grid[qs[5] | ((qh[ib + 1] << 5) & 0x700)], iq1s_grid[qs[4] | ((qh[ib + 1] << 8) & 0x700)]);
                qs += 8;
                aa[k] = _mm256_sign_epi8(q1a[k], q1a[k]);
                ab[k] = _mm256_sign_epi8(q1b[k], q1b[k]);
                const int16_t ls1 = 2 * ((qh[ib + 0] >> 12) & 7) + 1;
                const int16_t ls2 = 2 * ((qh[ib + 1] >> 12) & 7) + 1;
                la[k] = _mm256_set1_epi16(ls1);
                lb[k] = _mm256_set1_epi16(ls2);
                sl1[k] = (qh[ib + 0] & 0x8000 ? -1 : 1) * ls1;
                sl2[k] = (qh[ib + 1] & 0x8000 ? -1 : 1) * ls2;
            }
            for (int t = 0; t < nt; ++t) {
                const Q8K& yb = y[t][i];
                const int8_t* q8 = yb.qs;
                __m256i sumi = _mm256_setzero_si256();
                int sumi1 = 0;
                for (int k = 0; k < 4; ++k) {
                    const int ib = 2 * k;
                    const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                    const __m256i dot1 = _mm256_maddubs_epi16(aa[k], _mm256_sign_epi8(q8b_1, q1a[k]));   // mul_add_epi8
                    const __m256i dot2 = _mm256_maddubs_epi16(ab[k], _mm256_sign_epi8(q8b_2, q1b[k]));
                    const __m256i p1 = _mm256_madd_epi16(dot1, la[k]);
                    const __m256i p2 = _mm256_madd_epi16(dot2, lb[k]);
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p1, p2));
                    sumi1 += (yb.bsums[2 * ib + 0] + yb.bsums[2 * ib + 1]) * sl1[k] +
                             (yb.bsums[2 * ib + 2] + yb.bsums[2 * ib + 3]) * sl2[k];
                }
                const float d = yb.d * xd;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
                acc1[t] = std::fma(d, (float) sumi1, acc1[t]);   // gcc's contraction of accum1 += d * sumi1
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = hsum_float_8(acc[t]) + IQ1S_DELTA * acc1[t];
    }
}

// ---- IQ1_M x Q8_K: ggml_vec_dot_iq1_m_q8_K, __AVX2__ branch, the non-BMI2 index form of its q1b / delta vectors (the
// __BMI2__ form builds the same grid indices and signs with _pdep_u64). Two int32 accumulators per block (sumi1 on the grid
// values, sumi2 on the +-1 deltas), one fp32 fmadd each per block, then ggml's final hsum + IQ1M_DELTA * hsum. ----
inline __m256i iq1m_mul_add_epi8(const __m256i x, const __m256i y) {
    return _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
}

void iq1m_rows(const uint8_t* w, size_t rb, int nb, const Q8K* const* y, int nt, float* const* out, int r0, int r1) {
    const __m256i mone8 = _mm256_set1_epi8(1);
    for (int r = r0; r < r1; ++r) {
        const block_iq1_m* x = (const block_iq1_m*) (w + (size_t) r * rb);
        __m256 acc1[kMaxNt], acc2[kMaxNt];
        for (int t = 0; t < nt; ++t) { acc1[t] = _mm256_setzero_ps(); acc2[t] = _mm256_setzero_ps(); }
        for (int i = 0; i < nb; ++i) {
            // the 16-bit super scale: the top 4 bits of the four scale words
            uint16_t sc[4];
            std::memcpy(sc, x[i].scales, sizeof(sc));
            const uint16_t s16 = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
            const float dw = f16(s16);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            // weights' side, per iteration it (64 weights): grid vectors, delta sign vectors, the two 3-bit scale vectors
            __m256i q1a[4], q1b[4], da[4], db[4], sca[4], scb[4];
            for (int it = 0; it < 4; ++it, qs += 8, qh += 4) {
                q1a[it] = _mm256_set_epi64x(iq1s_grid[qs[3] | (((uint16_t) qh[1] << 4) & 0x700)], iq1s_grid[qs[2] | (((uint16_t) qh[1] << 8) & 0x700)],
                                            iq1s_grid[qs[1] | (((uint16_t) qh[0] << 4) & 0x700)], iq1s_grid[qs[0] | (((uint16_t) qh[0] << 8) & 0x700)]);
                q1b[it] = _mm256_set_epi64x(iq1s_grid[qs[7] | (((uint16_t) qh[3] << 4) & 0x700)], iq1s_grid[qs[6] | (((uint16_t) qh[3] << 8) & 0x700)],
                                            iq1s_grid[qs[5] | (((uint16_t) qh[2] << 4) & 0x700)], iq1s_grid[qs[4] | (((uint16_t) qh[2] << 8) & 0x700)]);
                // the delta signs, one byte per weight: -1 (all bytes 0xff) or +1 (all bytes 0x01) per 8-weight group
                const auto sgn = [](uint8_t b, uint8_t bit) -> long long { return b & bit ? -1LL : 0x0101010101010101LL; };
                da[it] = _mm256_set_epi64x(sgn(qh[1], 0x80), sgn(qh[1], 0x08), sgn(qh[0], 0x80), sgn(qh[0], 0x08));
                db[it] = _mm256_set_epi64x(sgn(qh[3], 0x80), sgn(qh[3], 0x08), sgn(qh[2], 0x80), sgn(qh[2], 0x08));
                // scale words: sc[it] holds four 3-bit scales (shifts 0, 3 for the first 32 weights, 6, 9 for the next 32)
                const int v = sc[it];
                const int16_t s0 = 2 * (v & 7) + 1, s3 = 2 * ((v >> 3) & 7) + 1, s6 = 2 * ((v >> 6) & 7) + 1, s9 = 2 * ((v >> 9) & 7) + 1;
                sca[it] = _mm256_set_epi16(s3, s3, s3, s3, s3, s3, s3, s3, s0, s0, s0, s0, s0, s0, s0, s0);
                scb[it] = _mm256_set_epi16(s9, s9, s9, s9, s9, s9, s9, s9, s6, s6, s6, s6, s6, s6, s6, s6);
            }
            for (int t = 0; t < nt; ++t) {
                const Q8K& yb = y[t][i];
                const int8_t* q8 = yb.qs;
                __m256i sumi1 = _mm256_setzero_si256(), sumi2 = _mm256_setzero_si256();
                for (int it = 0; it < 4; ++it, q8 += 64) {
                    const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*) q8);
                    const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                    const __m256i dot1 = iq1m_mul_add_epi8(q1a[it], q8b_1);
                    const __m256i dot2 = iq1m_mul_add_epi8(q1b[it], q8b_2);
                    const __m256i dot3 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_1, da[it]));
                    const __m256i dot4 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_2, db[it]));
                    const __m256i p1 = _mm256_madd_epi16(dot1, sca[it]);
                    const __m256i p2 = _mm256_madd_epi16(dot2, scb[it]);
                    const __m256i p3 = _mm256_madd_epi16(dot3, sca[it]);
                    const __m256i p4 = _mm256_madd_epi16(dot4, scb[it]);
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1, p2));
                    sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p3, p4));
                }
                const __m256 d = _mm256_set1_ps(yb.d * dw);
                acc1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi1), acc1[t]);
                acc2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi2), acc2[t]);
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = hsum_float_8(acc1[t]) + IQ1M_DELTA * hsum_float_8(acc2[t]);
    }
}


static inline float mxfp4_e8m0_half(uint8_t x) noexcept {
    const uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
static constexpr int8_t kMxfp4Lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static void mxfp4_rows(const uint8_t* w, size_t rb, int nb, const Q8K* const* y, int nt, float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        float acc[kMaxNt] = {};
        for (int i = 0; i < nb; ++i) {
            for (int sb = 0; sb < 8; ++sb) {
                const uint8_t* blk = row + ((size_t) i * 8 + sb) * 17;
                const float dw = mxfp4_e8m0_half(blk[0]);
                int8_t wv[32];
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = blk[1 + j];
                    wv[j]      = kMxfp4Lut[q & 15];
                    wv[j + 16] = kMxfp4Lut[q >> 4];
                }
                for (int t = 0; t < nt; ++t) {
                    const int8_t* yq = y[t][i].qs + sb * 32;
                    int32_t s = 0;
                    for (int j = 0; j < 32; ++j) s += (int32_t) wv[j] * (int32_t) yq[j];
                    acc[t] += (dw * y[t][i].d) * (float) s;
                }
            }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = acc[t];
    }
}

}  // namespace

// The K-quant and IQ4/IQ3_S types with a Q8_K activation (Q3_K Q4_K Q5_K Q6_K IQ3_S IQ4_XS): ggml's own x86 vec_dot through the generic
// CPU tier (src/gq_cpu.h), one row at a time. The 32-value types (Q4_0 .. Q8_0, IQ4_NL, MXFP4) take Q8_0 / Q8_1 activations and
// have no kernel here: their layers stay on the GPU (the window checks it before it starts).
static bool gq_q8k_type(int t) noexcept { return t == 11 || t == 12 || t == 13 || t == 14 || t == 21 || t == 23; }
bool ds_cpu_type_supported(int t) noexcept {
    return t == kDsQ2K || t == kDsIQ2XXS || t == kDsIQ2XS || t == kDsIQ3XXS || t == kDsIQ1S || t == kDsIQ2S || t == kDsIQ1M || t == kDsMXFP4 || gq_q8k_type(t);
}
bool ds_cpu_supported(int gu_type, int d_type) noexcept {
    return ds_cpu_type_supported(gu_type) && ds_cpu_type_supported(d_type);
}

size_t ds_cpu_row_bytes(int t, int n) noexcept {
    if (!ds_cpu_type_supported(t) || n <= 0 || n % QK_K) return 0;
    const size_t nb = (size_t) n / QK_K;
    switch (t) {
        case kDsQ2K: return nb * sizeof(block_q2_K);
        case kDsIQ2XXS: return nb * sizeof(block_iq2_xxs);
        case kDsIQ2XS: return nb * sizeof(block_iq2_xs);
        case kDsIQ3XXS: return nb * sizeof(block_iq3_xxs);
        case kDsIQ1S: return nb * sizeof(block_iq1_s);
        case kDsIQ1M: return nb * sizeof(block_iq1_m);
        case kDsIQ2S: return nb * sizeof(block_iq2_s);
        case kDsMXFP4: return nb * (8 * 17);
        default: return gq::gq_cpu_row_bytes(t, n);
    }
}

void ds_cpu_dot_rows(int t, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
                     int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += kMaxNt) {   // more than kGlmMaxTokens tokens go in groups
        const int k = nt - t0 < kMaxNt ? nt - t0 : kMaxNt;
        const Q8K* const* y = (const Q8K* const*) act + t0;
        switch (t) {
            case kDsQ2K: q2k_rows(w, rb, nb, y, k, out + t0, r0, r1); break;
            case kDsIQ2XXS: iq2xxs_rows(w, rb, nb, y, k, out + t0, r0, r1); break;
            case kDsIQ2XS: iq2xs_rows(w, rb, nb, y, k, out + t0, r0, r1); break;
            case kDsIQ2S: iq2s_rows(w, rb, nb, y, k, out + t0, r0, r1); break;
            case kDsIQ3XXS: iq3xxs_rows(w, rb, nb, y, k, out + t0, r0, r1); break;
            case kDsIQ1S: iq1s_rows(w, rb, nb, y, k, out + t0, r0, r1); break;
            case kDsIQ1M: iq1m_rows(w, rb, nb, y, k, out + t0, r0, r1); break;
            case kDsMXFP4: mxfp4_rows(w, rb, nb, y, k, out + t0, r0, r1); break;
            default:
                if (gq_q8k_type(t))
                    for (int r = r0; r < r1; ++r)
                        for (int q = 0; q < k; ++q) out[t0 + q][r] = gq::gq_cpu_dot_row(t, w + (size_t) r * rb, act[t0 + q], n);
                break;
        }
    }
}

void ds_cpu_quant(const float* x, void* q8k, int n) {
    // ggml quantize_row_q8_K_ref (ggml-quants.c, MIT, Copyright (c) 2023-2026 The ggml authors); nearest_int is its
    // round-to-nearest-even through the 12582912 magic number. Compiled with -ffp-contract=off (the product stays rounded).
    struct Q8K { float d; int8_t qs[256]; int16_t bsums[16]; };
    static_assert(sizeof(Q8K) == kDsQ8KBlockBytes, "block_q8_K");
    Q8K* y = (Q8K*) q8k;
    for (int i = 0; i < n / 256; ++i, x += 256) {
        float max = 0, amax = 0;
        for (int j = 0; j < 256; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) { amax = ax; max = x[j]; }
        }
        if (!amax) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, 256);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.f / max;
        for (int j = 0; j < 256; ++j) {
            float t = iscale * x[j];
            t += 12582912.f;
            int32_t bits;
            std::memcpy(&bits, &t, 4);
            const int v = (bits & 0x007fffff) - 0x00400000;
            y[i].qs[j] = (int8_t) (v < 127 ? v : 127);
        }
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int l = 0; l < 16; ++l) sum += y[i].qs[j * 16 + l];
            y[i].bsums[j] = (int16_t) sum;
        }
        y[i].d = 1 / iscale;
    }
}

void ds_cpu_swiglu_clamp(const float* g, const float* u, float* h, int n, float L) {
    for (int k = 0; k < n; ++k) {
        const float gate = std::fmin(g[k], L);
        const float up = std::fmax(-L, std::fmin(u[k], L));
        h[k] = gate / (1.f + expf(-gate)) * up;
    }
}

void ds_cpu_expert_rows_multi(const GlmCpuExpert& e, const float* const* x, int nt, float* const* out) {
    thread_local std::vector<uint8_t> qx, qh;
    thread_local std::vector<float> g, u, h;
    const size_t xb = ds_cpu_q8k_bytes(e.n_embd), hb = ds_cpu_q8k_bytes(e.n_ff);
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
            ds_cpu_quant(x[t0 + t], qx.data() + t * xb, e.n_embd);
            ax[t] = qx.data() + t * xb;
            ah[t] = qh.data() + t * hb;
            go[t] = g.data() + (size_t) t * e.n_ff;
            uo[t] = u.data() + (size_t) t * e.n_ff;
            oo[t] = out[t0 + t];
        }
        ds_cpu_dot_rows(e.gu_type, e.gate, e.gate_row, e.n_embd, ax, k, go, 0, e.n_ff);
        ds_cpu_dot_rows(e.gu_type, e.up, e.up_row, e.n_embd, ax, k, uo, 0, e.n_ff);
        for (int t = 0; t < k; ++t) {
            ds_cpu_swiglu_clamp(go[t], uo[t], h.data() + (size_t) t * e.n_ff, e.n_ff, e.clamp);
            ds_cpu_quant(h.data() + (size_t) t * e.n_ff, qh.data() + t * hb, e.n_ff);
        }
        ds_cpu_dot_rows(e.d_type, e.down, e.down_row, e.n_ff, ah, k, oo, 0, e.n_embd);
    }
}

void ds_cpu_expert_rows(const GlmCpuExpert& e, const float* x, float* out) {
    const float* xs[1] = {x};
    float* os[1] = {out};
    ds_cpu_expert_rows_multi(e, xs, 1, os);
}

}  // namespace kurhah
