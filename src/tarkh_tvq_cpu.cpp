// SPDX-License-Identifier: Apache-2.0
// TARKH001 TVQ 0-ULP AVX2 CPU Kernels for Kurhah (Threadripper / x86-64-v3).
// Matches tarkh_fmt.hpp bit-for-bit across TVQ1p5_2D, STVQ1p75_4D, TVQ2, TVQ2p5, TVQ3, TVQ4.
#include "tarkh_tvq.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace kurhah::tarkh {

namespace {

inline void deinterleave_tvq2d_avx2(const int8_t* __restrict q, int8_t* __restrict dst, int K) noexcept {
    const int n_k64 = K / 64;
    const __m128i sh = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (int kb = 0; kb < n_k64; ++kb) {
        const int8_t* src = q + static_cast<size_t>(kb) * 64;
        int8_t* d = dst + static_cast<size_t>(kb) * 64;
        const __m128i p0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src +  0)), sh);
        const __m128i p1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16)), sh);
        const __m128i p2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32)), sh);
        const __m128i p3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48)), sh);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d +  0), _mm_unpacklo_epi64(p0, p1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), _mm_unpackhi_epi64(p0, p1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), _mm_unpacklo_epi64(p2, p3));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 48), _mm_unpackhi_epi64(p2, p3));
    }
}

inline __m256i dot256_acc_hoisted(__m256i acc, __m256i aw, __m256i w_s8, __m256i x_s8, __m256i ones16) noexcept {
    const __m256i sx  = _mm256_sign_epi8(x_s8, w_s8);
    const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
}

inline int32_t hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

inline __m256i unpack_nibbles_256(const uint8_t* p, __m128i m0f) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i lo  = _mm_and_si128(raw, m0f);
    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline __m256i tvq2p5_bit4_mask(const uint8_t* p16_19, __m256i shuf, __m256i bitmask, __m256i m10) noexcept {
    uint32_t hb = 0;
    std::memcpy(&hb, p16_19, 4);
    const __m256i hv = _mm256_set1_epi32(static_cast<int32_t>(hb));
    const __m256i b  = _mm256_shuffle_epi8(hv, shuf);
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(b, bitmask), bitmask);
    return _mm256_and_si256(nz, m10);
}

inline __m256i tvq3_hi2_256(const uint8_t* p16_23, __m256i m30) noexcept {
    const __m128i h     = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p16_23));
    const __m128i h_lo0 = _mm_slli_epi16(h, 4);
    const __m128i h_lo1 = _mm_slli_epi16(h, 2);
    const __m128i h_hi0 = h;
    const __m128i h_hi1 = _mm_srli_epi16(h, 2);
    const __m128i lo16  = _mm_unpacklo_epi64(h_lo0, h_lo1);
    const __m128i hi16  = _mm_unpacklo_epi64(h_hi0, h_hi1);
    return _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(lo16), hi16, 1), m30);
}

inline __m256i tvq1p5_2d_idx_256(const uint8_t* rp, __m256i shuf, __m256i bitmask, __m256i m03, __m256i m04) noexcept {
    const __m128i p8   = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rp));
    const __m128i q0   = p8;
    const __m128i q1   = _mm_srli_epi16(p8, 2);
    const __m128i q2   = _mm_srli_epi16(p8, 4);
    const __m128i q3   = _mm_srli_epi16(p8, 6);
    const __m128i lo16 = _mm_unpacklo_epi64(q0, q1);
    const __m128i hi16 = _mm_unpacklo_epi64(q2, q3);
    const __m256i lo2  = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(lo16), hi16, 1), m03);
    uint32_t hb = 0;
    std::memcpy(&hb, rp + 8, 4);
    const __m256i hv   = _mm256_set1_epi32(static_cast<int32_t>(hb));
    const __m256i bb   = _mm256_shuffle_epi8(hv, shuf);
    const __m256i nz   = _mm256_cmpeq_epi8(_mm256_and_si256(bb, bitmask), bitmask);
    return _mm256_or_si256(lo2, _mm256_and_si256(nz, m04));
}

inline bool build_signed_cb32(const int8_t* cb, int K_base, uint32_t* out) noexcept {
    for (int i = 0; i < K_base; ++i) {
        const int8_t c0 = cb[i * 4 + 0], c1 = cb[i * 4 + 1], c2 = cb[i * 4 + 2], c3 = cb[i * 4 + 3];
        if (c0 == -128 || c1 == -128 || c2 == -128 || c3 == -128) return false;
        const int8_t p4[4] = { c0, c1, c2, c3 };
        const int8_t n4[4] = { static_cast<int8_t>(-c0), static_cast<int8_t>(-c1),
                               static_cast<int8_t>(-c2), static_cast<int8_t>(-c3) };
        uint32_t pos = 0, neg = 0;
        std::memcpy(&pos, p4, 4);
        std::memcpy(&neg, n4, 4);
        out[i] = pos;
        out[K_base + i] = neg;
    }
    return true;
}

template <TvqCode C, int BF>
void stvq1p75_4d_strips_bf(const uint8_t* __restrict W_base, int s_begin, int s_end, int n_blk,
                           const int8_t* const* __restrict xs, const int8_t* __restrict cb,
                           int64_t* __restrict out_b4) {
    constexpr bool is_signed = (C == TvqCode::STVQ1p75_4D);
    constexpr int wpb = is_signed ? 14 : 12;
    const size_t rstride = static_cast<size_t>(n_blk) * static_cast<size_t>(wpb * 4);
    const size_t strip_bytes = 4u * rstride;
    const __m256i ones16 = _mm256_set1_epi16(1);

    alignas(64) uint32_t cb_lut[128];
    bool lut_ok = is_signed ? build_signed_cb32(cb, 64, cb_lut) : (std::memcpy(cb_lut, cb, 256), true);
    if (!lut_ok) {
        std::vector<int8_t> row_w(static_cast<size_t>(n_blk) * 256u);
        for (int s = s_begin; s < s_end; ++s) {
            int64_t* dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
            for (int r = 0; r < 4; ++r) {
                decode_tvq_row_i8(C, W_base, cb, n_blk * 256, s * 4 + r, row_w.data());
                for (int b = 0; b < BF; ++b) {
                    int64_t acc = 0;
                    for (int k = 0; k < n_blk * 256; ++k) acc += static_cast<int64_t>(row_w[k]) * static_cast<int64_t>(xs[b][k]);
                    dst[b * 4 + r] = acc;
                }
            }
        }
        return;
    }

    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t* W = W_base + static_cast<size_t>(s) * strip_bytes;
        int64_t tot[BF][4]{};
        for (int r = 0; r < 4; ++r) {
            const uint8_t* rp = W + static_cast<size_t>(r) * rstride;
            for (int blk0 = 0; blk0 < n_blk; blk0 += 16) {
                const int blk1 = std::min(n_blk, blk0 + 16);
                __m256i acc[BF];
                for (int b = 0; b < BF; ++b) acc[b] = _mm256_setzero_si256();
                for (int blk = blk0; blk < blk1; ++blk) {
                    uint32_t w[14];
                    std::memcpy(w, rp + static_cast<size_t>(blk) * static_cast<size_t>(wpb * 4), static_cast<size_t>(wpb * 4));
                    for (int sub = 0; sub < 4; ++sub) {
                        uint8_t idx[16];
                        tvq4d_unpack16_6bit(w[sub * 3 + 0], w[sub * 3 + 1], w[sub * 3 + 2], idx);
                        if constexpr (is_signed) {
                            const uint32_t s16 = (w[12 + (sub >> 1)] >> ((sub & 1) << 4)) & 0xFFFFu;
                            for (int j = 0; j < 16; ++j) idx[j] |= static_cast<uint8_t>(((s16 >> j) & 1u) << 6);
                        }
                        const size_t xbase = static_cast<size_t>(blk) * 256 + static_cast<size_t>(sub) * 64;
                        const __m256i wv0 = _mm256_setr_epi32(
                            static_cast<int32_t>(cb_lut[idx[0]]), static_cast<int32_t>(cb_lut[idx[1]]),
                            static_cast<int32_t>(cb_lut[idx[2]]), static_cast<int32_t>(cb_lut[idx[3]]),
                            static_cast<int32_t>(cb_lut[idx[4]]), static_cast<int32_t>(cb_lut[idx[5]]),
                            static_cast<int32_t>(cb_lut[idx[6]]), static_cast<int32_t>(cb_lut[idx[7]]));
                        const __m256i wv1 = _mm256_setr_epi32(
                            static_cast<int32_t>(cb_lut[idx[8]]),  static_cast<int32_t>(cb_lut[idx[9]]),
                            static_cast<int32_t>(cb_lut[idx[10]]), static_cast<int32_t>(cb_lut[idx[11]]),
                            static_cast<int32_t>(cb_lut[idx[12]]), static_cast<int32_t>(cb_lut[idx[13]]),
                            static_cast<int32_t>(cb_lut[idx[14]]), static_cast<int32_t>(cb_lut[idx[15]]));
                        const __m256i aw0 = _mm256_abs_epi8(wv0);
                        const __m256i aw1 = _mm256_abs_epi8(wv1);
                        for (int b = 0; b < BF; ++b) {
                            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[b] + xbase +  0));
                            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[b] + xbase + 32));
                            acc[b] = dot256_acc_hoisted(acc[b], aw0, wv0, xv0, ones16);
                            acc[b] = dot256_acc_hoisted(acc[b], aw1, wv1, xv1, ones16);
                        }
                    }
                }
                for (int b = 0; b < BF; ++b) tot[b][r] += hsum_epi32(acc[b]);
            }
        }
        int64_t* dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b)
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
    }
}

template <TvqCode C, int BF>
void tvq_strips_bf(const uint8_t* __restrict W_base, int s_begin, int s_end, int n_kb,
                   const int8_t* const* __restrict xs, const int8_t* __restrict cb,
                   int64_t* __restrict out_b4) {
    if constexpr (C == TvqCode::STVQ1p75_4D || C == TvqCode::TVQ1p5_4D) {
        stvq1p75_4d_strips_bf<C, BF>(W_base, s_begin, s_end, n_kb, xs, cb, out_b4);
        return;
    }
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    constexpr int kStep = kTvqSpecs[static_cast<size_t>(C)].strip_step;
    constexpr int kRowB = kTvqSpecs[static_cast<size_t>(C)].row_bytes;
    const size_t strip_bytes = static_cast<size_t>(n_kb) * static_cast<size_t>(kStep);

    __m256i l0_0{}, l0_1{}, l0_2{}, l0_3{}, l1_0{}, l1_1{}, l1_2{}, l1_3{};
    const __m256i shuf2p5 = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bmask2p5 = _mm256_setr_epi8(
        1,2,4,8,16,32,64,static_cast<char>(128), 1,2,4,8,16,32,64,static_cast<char>(128),
        1,2,4,8,16,32,64,static_cast<char>(128), 1,2,4,8,16,32,64,static_cast<char>(128));
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m04 = _mm256_set1_epi8(0x04);
    const __m256i m10 = _mm256_set1_epi8(0x10);
    const __m256i m20 = _mm256_set1_epi8(0x20);
    const __m256i m30 = _mm256_set1_epi8(0x30);

    if constexpr (C == TvqCode::TVQ2) {
        l0_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb +  0)));
        l1_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb + 16)));
    } else if constexpr (C == TvqCode::TVQ1p5_2D) {
        l0_0 = _mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cb + 0)));
        l1_0 = _mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cb + 8)));
    } else if constexpr (C == TvqCode::TVQ2p5) {
        l0_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb +  0)));
        l0_1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb + 16)));
        l1_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb + 32)));
        l1_1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb + 48)));
    } else if constexpr (C == TvqCode::TVQ3) {
        l0_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb +   0)));
        l0_1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb +  16)));
        l0_2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb +  32)));
        l0_3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb +  48)));
        l1_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb +  64)));
        l1_1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb +  80)));
        l1_2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb +  96)));
        l1_3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb + 112)));
    } else { // TVQ4
        l0_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cb)));
    }

    const int chunk_k = (C == TvqCode::TVQ4) ? 2048 : 1024;
    for (int s = s_begin; s < s_end; ++s) {
        const uint8_t* W = W_base + static_cast<size_t>(s) * strip_bytes;
        int64_t tot[BF][4]{};
        for (int k0 = 0; k0 < n_kb; k0 += chunk_k) {
            const int k1 = std::min(n_kb, k0 + chunk_k);
            if constexpr (BF <= 4) {
                __m256i acc[BF][4];
                for (int b = 0; b < BF; ++b)
                    for (int r = 0; r < 4; ++r) acc[b][r] = _mm256_setzero_si256();
                for (int kb = k0; kb < k1; ++kb) {
                    const uint8_t* wp = W + static_cast<size_t>(kb) * static_cast<size_t>(kStep);
                    if (kb + 4 < k1) __builtin_prefetch(wp + 4 * kStep, 0, 0);
                    if constexpr (C == TvqCode::TVQ4) {
                        __m256i xv[BF];
                        for (int b = 0; b < BF; ++b)
                            xv[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[b] + static_cast<size_t>(kb) * 32));
                        for (int r = 0; r < 4; ++r) {
                            const __m256i idx = unpack_nibbles_256(wp + r * 16, m0f_128);
                            const __m256i wv  = _mm256_shuffle_epi8(l0_0, idx);
                            const __m256i aw  = _mm256_abs_epi8(wv);
                            for (int b = 0; b < BF; ++b) acc[b][r] = dot256_acc_hoisted(acc[b][r], aw, wv, xv[b], ones16);
                        }
                    } else {
                        __m256i xe[BF], xo[BF];
                        for (int b = 0; b < BF; ++b) {
                            const int8_t* xb = xs[b] + static_cast<size_t>(kb) * 64;
                            const __m128i e0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb +  0));
                            const __m128i o0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 16));
                            const __m128i e1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 32));
                            const __m128i o1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 48));
                            xe[b] = _mm256_inserti128_si256(_mm256_castsi128_si256(e0), e1, 1);
                            xo[b] = _mm256_inserti128_si256(_mm256_castsi128_si256(o0), o1, 1);
                        }
                        for (int r = 0; r < 4; ++r) {
                            const uint8_t* rp = wp + r * kRowB;
                            __m256i we{}, wo{};
                            if constexpr (C == TvqCode::TVQ1p5_2D) {
                                const __m256i idx = tvq1p5_2d_idx_256(rp, shuf2p5, bmask2p5, m03, m04);
                                we = _mm256_shuffle_epi8(l0_0, idx);
                                wo = _mm256_shuffle_epi8(l1_0, idx);
                            } else {
                                const __m256i lo4 = unpack_nibbles_256(rp, m0f_128);
                                if constexpr (C == TvqCode::TVQ2) {
                                    we = _mm256_shuffle_epi8(l0_0, lo4);
                                    wo = _mm256_shuffle_epi8(l1_0, lo4);
                                } else if constexpr (C == TvqCode::TVQ2p5) {
                                    const __m256i b4  = tvq2p5_bit4_mask(rp + 16, shuf2p5, bmask2p5, m10);
                                    const __m256i sel = _mm256_slli_epi16(b4, 3);
                                    we = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_0, lo4), _mm256_shuffle_epi8(l0_1, lo4), sel);
                                    wo = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_0, lo4), _mm256_shuffle_epi8(l1_1, lo4), sel);
                                } else { // TVQ3
                                    const __m256i hi2  = tvq3_hi2_256(rp + 16, m30);
                                    const __m256i sel4 = _mm256_slli_epi16(_mm256_and_si256(hi2, m10), 3);
                                    const __m256i sel5 = _mm256_slli_epi16(_mm256_and_si256(hi2, m20), 2);
                                    const __m256i e01  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_0, lo4), _mm256_shuffle_epi8(l0_1, lo4), sel4);
                                    const __m256i e23  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_2, lo4), _mm256_shuffle_epi8(l0_3, lo4), sel4);
                                    we = _mm256_blendv_epi8(e01, e23, sel5);
                                    const __m256i o01  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_0, lo4), _mm256_shuffle_epi8(l1_1, lo4), sel4);
                                    const __m256i o23  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_2, lo4), _mm256_shuffle_epi8(l1_3, lo4), sel4);
                                    wo = _mm256_blendv_epi8(o01, o23, sel5);
                                }
                            }
                            const __m256i awe = _mm256_abs_epi8(we);
                            const __m256i awo = _mm256_abs_epi8(wo);
                            for (int b = 0; b < BF; ++b) {
                                acc[b][r] = dot256_acc_hoisted(acc[b][r], awe, we, xe[b], ones16);
                                acc[b][r] = dot256_acc_hoisted(acc[b][r], awo, wo, xo[b], ones16);
                            }
                        }
                    }
                }
                for (int b = 0; b < BF; ++b)
                    for (int r = 0; r < 4; ++r) tot[b][r] += hsum_epi32(acc[b][r]);
            } else {
                for (int kc0 = k0; kc0 < k1; kc0 += 64) {
                    const int kc1 = std::min(k1, kc0 + 64);
                    for (int r = 0; r < 4; ++r) {
                        __m256i acc[BF];
                        for (int b = 0; b < BF; ++b) acc[b] = _mm256_setzero_si256();
                        for (int kb = kc0; kb < kc1; ++kb) {
                            const uint8_t* wp = W + static_cast<size_t>(kb) * static_cast<size_t>(kStep);
                            if (r == 0 && kb + 4 < kc1) __builtin_prefetch(wp + 4 * kStep, 0, 0);
                            const uint8_t* rp = wp + r * kRowB;
                            if constexpr (C == TvqCode::TVQ4) {
                                const __m256i idx = unpack_nibbles_256(rp, m0f_128);
                                const __m256i wv  = _mm256_shuffle_epi8(l0_0, idx);
                                const __m256i aw  = _mm256_abs_epi8(wv);
                                const size_t xoff = static_cast<size_t>(kb) * 32;
                                for (int b = 0; b < BF; ++b) {
                                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xs[b] + xoff));
                                    acc[b] = dot256_acc_hoisted(acc[b], aw, wv, xv, ones16);
                                }
                            } else {
                                __m256i we{}, wo{};
                                if constexpr (C == TvqCode::TVQ1p5_2D) {
                                    const __m256i idx = tvq1p5_2d_idx_256(rp, shuf2p5, bmask2p5, m03, m04);
                                    we = _mm256_shuffle_epi8(l0_0, idx);
                                    wo = _mm256_shuffle_epi8(l1_0, idx);
                                } else {
                                    const __m256i lo4 = unpack_nibbles_256(rp, m0f_128);
                                    if constexpr (C == TvqCode::TVQ2) {
                                        we = _mm256_shuffle_epi8(l0_0, lo4);
                                        wo = _mm256_shuffle_epi8(l1_0, lo4);
                                    } else if constexpr (C == TvqCode::TVQ2p5) {
                                        const __m256i b4  = tvq2p5_bit4_mask(rp + 16, shuf2p5, bmask2p5, m10);
                                        const __m256i sel = _mm256_slli_epi16(b4, 3);
                                        we = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_0, lo4), _mm256_shuffle_epi8(l0_1, lo4), sel);
                                        wo = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_0, lo4), _mm256_shuffle_epi8(l1_1, lo4), sel);
                                    } else {
                                        const __m256i hi2  = tvq3_hi2_256(rp + 16, m30);
                                        const __m256i sel4 = _mm256_slli_epi16(_mm256_and_si256(hi2, m10), 3);
                                        const __m256i sel5 = _mm256_slli_epi16(_mm256_and_si256(hi2, m20), 2);
                                        const __m256i e01  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_0, lo4), _mm256_shuffle_epi8(l0_1, lo4), sel4);
                                        const __m256i e23  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l0_2, lo4), _mm256_shuffle_epi8(l0_3, lo4), sel4);
                                        we = _mm256_blendv_epi8(e01, e23, sel5);
                                        const __m256i o01  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_0, lo4), _mm256_shuffle_epi8(l1_1, lo4), sel4);
                                        const __m256i o23  = _mm256_blendv_epi8(_mm256_shuffle_epi8(l1_2, lo4), _mm256_shuffle_epi8(l1_3, lo4), sel4);
                                        wo = _mm256_blendv_epi8(o01, o23, sel5);
                                    }
                                }
                                const __m256i awe = _mm256_abs_epi8(we);
                                const __m256i awo = _mm256_abs_epi8(wo);
                                const size_t xoff = static_cast<size_t>(kb) * 64;
                                for (int b = 0; b < BF; ++b) {
                                    const int8_t* xb = xs[b] + xoff;
                                    const __m128i e0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb +  0));
                                    const __m128i o0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 16));
                                    const __m128i e1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 32));
                                    const __m128i o1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 48));
                                    const __m256i xe = _mm256_inserti128_si256(_mm256_castsi128_si256(e0), e1, 1);
                                    const __m256i xo = _mm256_inserti128_si256(_mm256_castsi128_si256(o0), o1, 1);
                                    acc[b] = dot256_acc_hoisted(acc[b], awe, we, xe, ones16);
                                    acc[b] = dot256_acc_hoisted(acc[b], awo, wo, xo, ones16);
                                }
                            }
                        }
                        for (int b = 0; b < BF; ++b) tot[b][r] += hsum_epi32(acc[b]);
                    }
                }
            }
        }
        int64_t* dst = out_b4 + static_cast<size_t>(s - s_begin) * static_cast<size_t>(BF * 4);
        for (int b = 0; b < BF; ++b)
            for (int r = 0; r < 4; ++r) dst[b * 4 + r] = tot[b][r];
    }
}

template <TvqCode C>
void dispatch_bf(const uint8_t* packed, int s0, int s1, int n_kb, const int8_t* const* xs, int B,
                 const int8_t* cb, int64_t* out_i64) {
    switch (B) {
        case 1: tvq_strips_bf<C, 1>(packed, s0, s1, n_kb, xs, cb, out_i64); break;
        case 2: tvq_strips_bf<C, 2>(packed, s0, s1, n_kb, xs, cb, out_i64); break;
        case 3: tvq_strips_bf<C, 3>(packed, s0, s1, n_kb, xs, cb, out_i64); break;
        case 4: tvq_strips_bf<C, 4>(packed, s0, s1, n_kb, xs, cb, out_i64); break;
        case 5: tvq_strips_bf<C, 5>(packed, s0, s1, n_kb, xs, cb, out_i64); break;
        case 6: tvq_strips_bf<C, 6>(packed, s0, s1, n_kb, xs, cb, out_i64); break;
        case 7: tvq_strips_bf<C, 7>(packed, s0, s1, n_kb, xs, cb, out_i64); break;
        case 8: tvq_strips_bf<C, 8>(packed, s0, s1, n_kb, xs, cb, out_i64); break;
        default: throw std::invalid_argument("tvq_cpu: B must be 1..8");
    }
}

}  // namespace

void tvq_cpu_apply_rht_avx2(const float* x, float* y, int K, const TarkhRhtView& rht) {
    if (rht.rot_block <= 1) {
        for (int k = 0; k < K; ++k) {
            float v = rht.perm ? x[rht.perm[k]] : x[k];
            if (rht.signs && ((rht.signs[k >> 5] >> (k & 31)) & 1u)) v = -v;
            y[k] = v;
        }
        return;
    }
    if (rht.rot_block != 256 || (K & 255) != 0) {
        apply_permuted_rht_scalar_f32(x, y, K, rht);
        return;
    }

    alignas(32) float blk[256];
    const __m256 vscale = _mm256_set1_ps(0.0625f);
    for (int base = 0; base < K; base += 256) {
        // 1. Gather + sign flip into L1-resident aligned 256-float block
        if (rht.perm && rht.signs) {
            for (int w = 0; w < 8; ++w) {
                const uint32_t sw = rht.signs[(base >> 5) + w];
                const int off = w * 32;
                for (int b = 0; b < 32; ++b) {
                    const float v = x[rht.perm[base + off + b]];
                    blk[off + b] = ((sw >> b) & 1u) ? -v : v;
                }
            }
        } else {
            for (int j = 0; j < 256; ++j) {
                const int k = base + j;
                float v = rht.perm ? x[rht.perm[k]] : x[k];
                if (rht.signs && ((rht.signs[k >> 5] >> (k & 31)) & 1u)) v = -v;
                blk[j] = v;
            }
        }

        // 2. Stages h = 1, 2, 4 inside 8-float AVX2 registers (0-ULP exact operand order!)
        for (int i = 0; i < 256; i += 8) {
            __m256 v = _mm256_load_ps(blk + i);
            {
                const __m256 s = _mm256_permute_ps(v, 0xB1);
                v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xAA);
            }
            {
                const __m256 s = _mm256_permute_ps(v, 0x4E);
                v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xCC);
            }
            {
                const __m256 s = _mm256_permute2f128_ps(v, v, 0x01);
                v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xF0);
            }
            _mm256_store_ps(blk + i, v);
        }

        // 3. Stages h = 8, 16, 32, 64 in-place in blk[256]
        for (int h = 8; h < 128; h <<= 1) {
            for (int i = 0; i < 256; i += (h << 1)) {
                for (int j = 0; j < h; j += 8) {
                    const __m256 a = _mm256_load_ps(blk + i + j);
                    const __m256 b = _mm256_load_ps(blk + i + j + h);
                    _mm256_store_ps(blk + i + j,     _mm256_add_ps(a, b));
                    _mm256_store_ps(blk + i + j + h, _mm256_sub_ps(a, b));
                }
            }
        }

        // 4. Final stage h = 128 fused with 1/sqrt(256) = 0.0625f scaling straight into y[base..base+255]
        float* dst = y + base;
        for (int j = 0; j < 128; j += 8) {
            const __m256 a = _mm256_load_ps(blk + j);
            const __m256 b = _mm256_load_ps(blk + j + 128);
            _mm256_storeu_ps(dst + j,       _mm256_mul_ps(_mm256_add_ps(a, b), vscale));
            _mm256_storeu_ps(dst + j + 128, _mm256_mul_ps(_mm256_sub_ps(a, b), vscale));
        }
    }
}

float tvq_cpu_quant_a8(const float* x, int K, int8_t* q_plain, int8_t* q_2d, const TarkhRhtView* rht) {
    const float* src = x;
    thread_local std::vector<float> rot_buf;
    if (rht && (rht->active() || rht->perm || rht->signs)) {
        if ((int)rot_buf.size() < K) rot_buf.resize((size_t)K);
        tvq_cpu_apply_rht_avx2(x, rot_buf.data(), K, *rht);
        src = rot_buf.data();
    }
    float amax = 1e-8f;
    for (int i = 0; i < K; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float scale = amax / 127.0f;
    const float inv   = 127.0f / amax;
    for (int i = 0; i < K; ++i) {
        const float v = std::max(-127.0f, std::min(127.0f, std::nearbyintf(src[i] * inv)));
        q_plain[i] = static_cast<int8_t>(static_cast<int>(v));
    }
    if (q_2d) deinterleave_tvq2d_avx2(q_plain, q_2d, K);
    return scale;
}

void tvq_cpu_strips_i64_avx2(TvqCode code, const uint8_t* packed, int s_begin, int s_end, int K,
                             const int8_t* const* xs, int B, const int8_t* cb, int64_t* out_i64) {
    const int n_kb = K / tvq_spec(code).k_block;
    switch (code) {
        case TvqCode::TVQ1p5_2D:   dispatch_bf<TvqCode::TVQ1p5_2D>(packed, s_begin, s_end, n_kb, xs, B, cb, out_i64); break;
        case TvqCode::STVQ1p75_4D: dispatch_bf<TvqCode::STVQ1p75_4D>(packed, s_begin, s_end, n_kb, xs, B, cb, out_i64); break;
        case TvqCode::TVQ2:        dispatch_bf<TvqCode::TVQ2>(packed, s_begin, s_end, n_kb, xs, B, cb, out_i64); break;
        case TvqCode::TVQ2p5:      dispatch_bf<TvqCode::TVQ2p5>(packed, s_begin, s_end, n_kb, xs, B, cb, out_i64); break;
        case TvqCode::TVQ3:        dispatch_bf<TvqCode::TVQ3>(packed, s_begin, s_end, n_kb, xs, B, cb, out_i64); break;
        case TvqCode::TVQ4:        dispatch_bf<TvqCode::TVQ4>(packed, s_begin, s_end, n_kb, xs, B, cb, out_i64); break;
        default: throw std::invalid_argument("tvq_cpu: unsupported TvqCode");
    }
}

void tvq_cpu_matvec_rows_avx2(TvqCode code, const uint8_t* packed, const uint16_t* s_row, const int8_t* cb, float unit,
                              int N, int K, const int8_t* const* xs, const float* x_scales, int B,
                              float* const* out, int r0, int r1) {
    (void) N;
    const int s0 = r0 >> 2, s1 = r1 >> 2;
    const int ns = s1 - s0;
    if (ns <= 0 || B <= 0) return;
    thread_local std::vector<int64_t> tmp;
    tmp.resize(static_cast<size_t>(ns) * static_cast<size_t>(B) * 4u);
    tvq_cpu_strips_i64_avx2(code, packed, s0, s1, K, xs, B, cb, tmp.data());
    for (int s = 0; s < ns; ++s) {
        const int row_base = (s0 + s) * 4;
        float sr[4];
        for (int r = 0; r < 4; ++r) sr[r] = _cvtsh_ss(s_row[row_base + r]) * unit;
        const int64_t* src = tmp.data() + static_cast<size_t>(s) * static_cast<size_t>(B * 4);
        for (int b = 0; b < B; ++b) {
            const float xsc = x_scales[b];
            float* dst = out[b] + row_base;
            for (int r = 0; r < 4; ++r) {
                dst[r] = static_cast<float>(src[b * 4 + r]) * (sr[r] * xsc);
            }
        }
    }
}

void tvq_cpu_expert_multi(const TarkhExpertLayout& L, const uint8_t* blob,
                          const float* const* x, int B, float clamp, float* const* out,
                          const TarkhLayerRht* rht) {
    if (B <= 0 || B > 8) throw std::invalid_argument("tvq_cpu_expert_multi: B must be 1..8");
    const bool gu2d = tvq_is_2d(L.gu_code), d2d = tvq_is_2d(L.d_code);
    const TarkhRhtView* rht_in  = (rht && (rht->in.active()  || rht->in.perm  || rht->in.signs))  ? &rht->in  : nullptr;
    const TarkhRhtView* rht_mid = (rht && (rht->mid.active() || rht->mid.perm || rht->mid.signs)) ? &rht->mid : nullptr;
    thread_local std::vector<int8_t> qx_p, qx_2, qh_p, qh_2;
    thread_local std::vector<float> gg, uu, hh;
    qx_p.resize(static_cast<size_t>(B) * L.n_embd);
    qx_2.resize(static_cast<size_t>(B) * L.n_embd);
    qh_p.resize(static_cast<size_t>(B) * L.n_ff);
    qh_2.resize(static_cast<size_t>(B) * L.n_ff);
    gg.resize(static_cast<size_t>(B) * L.n_ff);
    uu.resize(static_cast<size_t>(B) * L.n_ff);
    hh.resize(static_cast<size_t>(B) * L.n_ff);

    float xs[8], hs[8];
    const int8_t* xp[8];
    const int8_t* hp[8];
    float *gp[8], *up[8];
    for (int b = 0; b < B; ++b) {
        int8_t* qp = qx_p.data() + static_cast<size_t>(b) * L.n_embd;
        int8_t* q2 = qx_2.data() + static_cast<size_t>(b) * L.n_embd;
        xs[b] = tvq_cpu_quant_a8(x[b], L.n_embd, qp, gu2d ? q2 : nullptr, rht_in);
        xp[b] = gu2d ? q2 : qp;
        gp[b] = gg.data() + static_cast<size_t>(b) * L.n_ff;
        up[b] = uu.data() + static_cast<size_t>(b) * L.n_ff;
    }

    float u_gate = 1.0f, u_up = 1.0f, u_down = 1.0f;
    std::memcpy(&u_gate, blob + L.gate.unit_off, 4);
    std::memcpy(&u_up,   blob + L.up.unit_off,   4);
    std::memcpy(&u_down, blob + L.down.unit_off, 4);

    tvq_cpu_matvec_rows_avx2(L.gu_code, blob + L.gate.packed_off,
                             reinterpret_cast<const uint16_t*>(blob + L.gate.srow_off),
                             reinterpret_cast<const int8_t*>(blob + L.gate.cb_off), u_gate,
                             L.n_ff, L.n_embd, xp, xs, B, gp, 0, L.n_ff);
    tvq_cpu_matvec_rows_avx2(L.gu_code, blob + L.up.packed_off,
                             reinterpret_cast<const uint16_t*>(blob + L.up.srow_off),
                             reinterpret_cast<const int8_t*>(blob + L.up.cb_off), u_up,
                             L.n_ff, L.n_embd, xp, xs, B, up, 0, L.n_ff);

    for (int b = 0; b < B; ++b) {
        float* h = hh.data() + static_cast<size_t>(b) * L.n_ff;
        const float* g = gp[b];
        const float* u = up[b];
        for (int i = 0; i < L.n_ff; ++i) {
            const float gv = std::fmin(g[i], clamp);
            const float uv = std::fmax(-clamp, std::fmin(u[i], clamp));
            h[i] = gv / (1.0f + std::exp(-gv)) * uv;
        }
        int8_t* qp = qh_p.data() + static_cast<size_t>(b) * L.n_ff;
        int8_t* q2 = qh_2.data() + static_cast<size_t>(b) * L.n_ff;
        hs[b] = tvq_cpu_quant_a8(h, L.n_ff, qp, d2d ? q2 : nullptr, rht_mid);
        hp[b] = d2d ? q2 : qp;
    }

    tvq_cpu_matvec_rows_avx2(L.d_code, blob + L.down.packed_off,
                             reinterpret_cast<const uint16_t*>(blob + L.down.srow_off),
                             reinterpret_cast<const int8_t*>(blob + L.down.cb_off), u_down,
                             L.n_embd, L.n_ff, hp, hs, B, out, 0, L.n_embd);
}

}  // namespace kurhah::tarkh
