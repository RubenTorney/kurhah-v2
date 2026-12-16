// Kurhah's side of the CPU expert kernels: the switches Strata's iq_avx2.cpp reads (vendored unmodified in
// third_party/strata, see manifest.json) and the narrow ABI cpu_pool.cpp calls. The ABI functions are the hetero-infer
// repository's own (native/cpu_experts.cpp, MIT): Q8_K / Q8_0 activation quantization and ggml's Q2_0 down rows.
#include <immintrin.h>
#include "platform/f16c_compat.h"   // _cvtsh_ss / _cvtss_sh on MSVC

#include <cstdint>
#include <cstring>

#include "strata/kernels/cpu/iq_avx2.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace strata::kernels::cpu {
// Kurhah names the variant at each call (cpu_pool.cpp): these only answer iq_avx2.cpp's own dispatch.
int iq256_gather_setting() { return 0; }   // Zen 3 gathers slowly (measured: 20-30 % slower here)
int iq256_zen3_setting() { return 1; }
bool cpu_gather_fast_here() { return false; }
bool cpu_avxvnni_ok() { return false; }    // Zen 3 has no AVX-VNNI
}  // namespace strata::kernels::cpu

namespace CPU = strata::kernels::cpu;
extern "C" void hx_cpu_quant_x(const float* x, void* q) { CPU::q8k_quant_avx2(x, q, 2560); }
extern "C" void hx_cpu_quant_h(const float* x, void* dst) {
    auto* y = (block_q8_0*) dst;
    for (int i = 0; i < 20; i++, x += 32) {
        __m256 v[4];
        for (int j = 0; j < 4; j++) v[j] = _mm256_loadu_ps(x + 8 * j);
        const __m256 sign = _mm256_set1_ps(-0.f);
        __m256 a = _mm256_andnot_ps(sign, v[0]);
        for (int j = 1; j < 4; j++) a = _mm256_max_ps(a, _mm256_andnot_ps(sign, v[j]));
        __m128 m = _mm_max_ps(_mm256_extractf128_ps(a, 1), _mm256_castps256_ps128(a));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_movehdup_ps(m));
        float mx = _mm_cvtss_f32(m);
        y[i].d = _cvtss_sh(mx / 127.f, _MM_FROUND_TO_NEAREST_INT);
        __m256 mult = _mm256_set1_ps(mx != 0.f ? 127.f / mx : 0.f);
        __m256i z[4];
        for (int j = 0; j < 4; j++) z[j] = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v[j], mult), _MM_ROUND_NEAREST));
        __m256i packed = _mm256_packs_epi16(_mm256_packs_epi32(z[0], z[1]), _mm256_packs_epi32(z[2], z[3]));
        packed = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256((__m256i*) y[i].qs, packed);
    }
}
static int q2_sum(const uint8_t* codes, const int8_t* activation) {
    uint64_t bits;
    std::memcpy(&bits, codes, 8);
    __m128i q = _mm_cvtsi64_si128((long long) bits), m = _mm_set1_epi8(3);
    __m128i c0 = _mm_and_si128(q, m), c1 = _mm_and_si128(_mm_srli_epi16(q, 2), m);
    __m128i c2 = _mm_and_si128(_mm_srli_epi16(q, 4), m), c3 = _mm_and_si128(_mm_srli_epi16(q, 6), m);
    __m128i a = _mm_unpacklo_epi8(c0, c1), b = _mm_unpacklo_epi8(c2, c3);
    __m256i c = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(a, b)), _mm_unpackhi_epi16(a, b), 1);
    __m256i y = _mm256_loadu_si256((const __m256i*) activation);
    __m256i pairs = _mm256_sub_epi16(_mm256_maddubs_epi16(c, y), _mm256_maddubs_epi16(_mm256_set1_epi8(1), y));
    __m256i p = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}
static float half(uint16_t x) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x))); }
extern "C" void hx_cpu_down(int type, const uint8_t* blob, size_t row, size_t down, int lo, int count, const void* act,
                            float* out) {
    const uint8_t* w = blob + down + (size_t) lo * row;
    if (type == 20) {
        const void* a[] = {act};
        float* o[] = {out};
        CPU::iq4nl256_down_rows_v(0, w, row, 640, a, 1, o, 0, count);
        return;
    }
    const auto* y = (const block_q8_0*) act;
    // ggml generic Q2_0's two activation scales and per-weight-block reduction order
    for (int r = 0; r < count; r++) {
        const auto* x = (const block_q2_0*) (w + (size_t) r * row);
        float sum = 0.f;
        for (int i = 0; i < 10; i++) {
            float subtotal = 0.f;
            for (int k = 0; k < 2; k++) subtotal += half(y[2 * i + k].d) * q2_sum(x[i].qs + 8 * k, y[2 * i + k].qs);
            sum += half(x[i].d) * subtotal;
        }
        out[r] = sum;
    }
}

// Q2_0 down rows for nt tokens at once: each 32-code half-block is unpacked once and applied to every token. Per token
// the integer sum is hx_cpu_down's (sum(c * y) - sum(y), maddubs pairs stay below 2 * 3 * 128) and the float
// additions keep its order, so every token's row is bit for bit the one-token call's.
static inline int hsum8_epi32(__m256i p) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}
static inline __m256i q2_codes(const uint8_t* codes) {
    uint64_t bits;
    std::memcpy(&bits, codes, 8);
    __m128i q = _mm_cvtsi64_si128((long long) bits), m = _mm_set1_epi8(3);
    __m128i c0 = _mm_and_si128(q, m), c1 = _mm_and_si128(_mm_srli_epi16(q, 2), m);
    __m128i c2 = _mm_and_si128(_mm_srli_epi16(q, 4), m), c3 = _mm_and_si128(_mm_srli_epi16(q, 6), m);
    __m128i a = _mm_unpacklo_epi8(c0, c1), b = _mm_unpacklo_epi8(c2, c3);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(a, b)), _mm_unpackhi_epi16(a, b), 1);
}
extern "C" void hx_cpu_down_q2_multi(const uint8_t* blob, size_t row, size_t down, int lo, int count,
                                     const void* const* acts, int nt, float* const* outs) {
    const uint8_t* w = blob + down + (size_t) lo * row;
    const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
    int ysum[8][20];
    float yd[8][20];
    for (int t = 0; t < nt; ++t) {
        const auto* y = (const block_q8_0*) acts[t];
        for (int j = 0; j < 20; ++j) {
            const __m256i v = _mm256_loadu_si256((const __m256i*) y[j].qs);
            ysum[t][j] = hsum8_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(one8, v), one16));
            yd[t][j] = half(y[j].d);
        }
    }
    for (int r = 0; r < count; r++) {
        const auto* x = (const block_q2_0*) (w + (size_t) r * row);
        float sum[8] = {}, sub[8];
        for (int i = 0; i < 10; i++) {
            for (int t = 0; t < nt; ++t) sub[t] = 0.f;
            for (int k = 0; k < 2; k++) {
                const __m256i c = q2_codes(x[i].qs + 8 * k);
                for (int t = 0; t < nt; ++t) {
                    const auto* y = (const block_q8_0*) acts[t];
                    const __m256i v = _mm256_loadu_si256((const __m256i*) y[2 * i + k].qs);
                    const int s2 = hsum8_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(c, v), one16)) - ysum[t][2 * i + k];
                    sub[t] += yd[t][2 * i + k] * s2;
                }
            }
            const float xd = half(x[i].d);
            for (int t = 0; t < nt; ++t) sum[t] += xd * sub[t];
        }
        for (int t = 0; t < nt; ++t) outs[t][r] = sum[t];
    }
}

// IQ4_NL down rows for nt tokens, 4 rows interleaved (2 from 4 tokens up): Strata's iq4nl_rows
// (third_party/strata/src/kernels/cpu/iq_avx2_rows.inl) with each row's own sequence of operations unchanged - the same
// decode, the same sign / maddubs / madd / fmadd per block and token in block order, the same horizontal sum - only
// several rows' chains in flight at once (one row's 20 dependent fmadds left the core waiting). Bit for bit the same.
namespace {
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline float hsum8(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
template <int NT, int R>
void iq4nl_rows_il(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out, int r0,
                   int r1) {
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const int nb = n / 32;
    int r = r0;
    for (; r + R <= r1; r += R) {
        __m256 accf[R][NT];
        for (int q = 0; q < R; ++q)
            for (int t = 0; t < NT; ++t) accf[q][t] = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib)
            for (int q = 0; q < R; ++q) {
                const uint8_t* blk = w + (size_t) (r + q) * row_bytes + (size_t) ib * sizeof(block_iq4_nl);
                const __m128i bits = _mm_loadu_si128((const __m128i*) (blk + 2));
                const __m128i lo = _mm_and_si128(bits, m4b), hi = _mm_and_si128(_mm_srli_epi16(bits, 4), m4b);
                const __m256i q4 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(values, lo)),
                                                           _mm_shuffle_epi8(values, hi), 1);
                const __m256i aq = _mm256_sign_epi8(q4, q4);
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float dx = h2f(d16);
                for (int t = 0; t < NT; ++t) {
                    const block_q8_0& b = y[t][ib];
                    const __m256i q8 = _mm256_loadu_si256((const __m256i*) b.qs);
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aq, _mm256_sign_epi8(q8, q4)),
                                                        _mm256_set1_epi16(1));
                    accf[q][t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * h2f(b.d)), _mm256_cvtepi32_ps(p), accf[q][t]);
                }
            }
        for (int q = 0; q < R; ++q)
            for (int t = 0; t < NT; ++t) out[t][r + q] = hsum8(accf[q][t]);
    }
    if (r < r1) iq4nl_rows_il<NT, 1>(w, row_bytes, n, y, out, r, r1);
}
}  // namespace

extern "C" void hx_cpu_down_iq4nl_multi(const uint8_t* w, size_t row, int lo, int count, const void* const* acts,
                                        int nt, float* const* outs) {
    const block_q8_0* y[8];
    float* o[8];
    for (int t0 = 0; t0 < nt; t0 += 4) {   // Strata's iq4nl_nt: groups of at most 4 tokens
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < k; ++t) { y[t] = (const block_q8_0*) acts[t0 + t]; o[t] = outs[t0 + t]; }
        switch (k) {
            case 1: iq4nl_rows_il<1, 4>(w, row, 640, y, o, lo, lo + count); break;
            case 2: iq4nl_rows_il<2, 4>(w, row, 640, y, o, lo, lo + count); break;
            case 3: iq4nl_rows_il<3, 2>(w, row, 640, y, o, lo, lo + count); break;
            default: iq4nl_rows_il<4, 2>(w, row, 640, y, o, lo, lo + count); break;
        }
    }
}
