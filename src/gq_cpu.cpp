// Type-generic exact CPU dot-product tier: see gq_cpu.h.
//
// The arithmetic is ggml's: the vec_dot functions and activation quantizers are the x86 AVX2 sources of llama.cpp
// 1cbfdd014 vendored under third_party/ggml_ref_cpu (renamed gq_<name> by src/gq_ref_prefix.h, see the README there).
// The type table below is ggml's type_traits_cpu (ggml/src/ggml-cpu/ggml-cpu.c of the same revision): vec_dot and
// vec_dot_type per weight type. Two conversions live in ggml-cpu.c / ggml.c rather than in the vendored files and are
// transcribed here, operation for operation: ggml_cpu_fp32_to_fp16 (F16C, round to nearest even, as the library's
// _mm256_cvtps_ph / scalar tail) and ggml_compute_fp32_to_bf16 (ggml-impl.h). tools/gq_cpu_check.cpp compares every
// path with the real libggml-cpu.so bit for bit.
#include "gq_cpu.h"

#include <immintrin.h>

#include <array>
#include <cmath>
#include <cstring>

#define GGML_COMMON_DECL_CPP  // block structs only (no tables here)
#include "ggml-common.h"

extern "C" {
// vendored ggml x86 AVX2 vec_dot functions and quantizers (gq_ prefix)
void gq_ggml_vec_dot_f32(int n, float * s, size_t bs, const float * x, size_t bx, const float * y, size_t by, int nrc);
void gq_ggml_vec_dot_f16(int n, float * s, size_t bs, uint16_t * x, size_t bx, uint16_t * y, size_t by, int nrc);
void gq_ggml_vec_dot_bf16(int n, float * s, size_t bs, uint16_t * x, size_t bx, uint16_t * y, size_t by, int nrc);
void gq_ggml_vec_dot_q4_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_q4_1_q8_1(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_q5_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_q5_1_q8_1(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_q2_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_q3_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_q4_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_q5_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_q6_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_iq2_xxs_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_iq2_xs_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_iq2_s_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_iq3_xxs_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_iq3_s_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_iq1_s_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_iq1_m_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_iq4_xs_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_iq4_nl_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_ggml_vec_dot_mxfp4_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void gq_quantize_row_q8_0(const float * x, void * y, int64_t k);
void gq_quantize_row_q8_1(const float * x, void * y, int64_t k);
void gq_quantize_row_q8_K(const float * x, void * y, int64_t k);
}

// The lookup tables of ggml-cpu.c (ggml_cpu_init), under the tier's prefix (gq_ref_prefix.h): fp16 -> fp32, E8M0 half scale, UE4M3 scale
// (the same values as ggml-impl.h's ggml_e8m0_to_fp32_half / ggml_ue4m3_to_fp32 and the exact fp16 conversion). Filled once, by the first
// call into the tier (entry() below), before any vendored dot product runs.
extern "C" {
float gq_ggml_table_f32_f16[1 << 16];
float gq_ggml_table_f32_e8m0_half[1 << 8];
float gq_ggml_table_f32_ue4m3[1 << 8];
}

namespace kurhah::gq {
namespace {

void fill_tables() {
    for (int i = 0; i < (1 << 16); ++i) gq_ggml_table_f32_f16[i] = _cvtsh_ss((unsigned short) i);
    for (int i = 0; i < 256; ++i) {
        uint32_t bits = i < 2 ? (0x00200000u << i) : (uint32_t) (i - 1) << 23;
        std::memcpy(&gq_ggml_table_f32_e8m0_half[i], &bits, 4);
        float v = 0.0f;
        if (i != 0 && i != 0x7F) {
            const int ex = (i >> 3) & 0xF, man = i & 0x7;
            v = (ex == 0 ? std::ldexp((float) man, -9) : std::ldexp(1.0f + (float) man / 8.0f, ex - 7)) * 0.5f;
        }
        gq_ggml_table_f32_ue4m3[i] = v;
    }
}

using DotFn = void (*)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
using QuantFn = void (*)(const float *, void *, int64_t);

// Activation quantizers of the types that are not vendored quantizers (ggml-cpu.c / ggml-impl.h, see the header note).
void act_f32(const float * x, void * out, int64_t n) { std::memcpy(out, x, (size_t) n * sizeof(float)); }

void act_f16(const float * x, void * out, int64_t n) {
    uint16_t * y = static_cast<uint16_t *>(out);
    int64_t i = 0;
    for (; i + 7 < n; i += 8) {  // ggml_cpu_fp32_to_fp16, F16C path
        __m256 v = _mm256_loadu_ps(x + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(y + i), h);
    }
    for (; i < n; ++i) {
        y[i] = (uint16_t) _cvtss_sh(x[i], _MM_FROUND_TO_NEAREST_INT);
    }
}

// ggml_compute_fp32_to_bf16 (ggml-impl.h): quiet NaNs, round to nearest even.
uint16_t fp32_to_bf16(float s) {
    union {
        float f;
        uint32_t i;
    } u;
    u.f = s;
    if ((u.i & 0x7fffffff) > 0x7f800000) {
        return (uint16_t) ((u.i >> 16) | 64);
    }
    return (uint16_t) ((u.i + (0x7fff + ((u.i >> 16) & 1))) >> 16);
}

void act_bf16(const float * x, void * out, int64_t n) {
    uint16_t * y = static_cast<uint16_t *>(out);
    for (int64_t i = 0; i < n; ++i) {
        y[i] = fp32_to_bf16(x[i]);
    }
}

// Dot wrappers with the uniform signature (F16 / BF16 take the element pointers as in ggml's ggml_vec_dot_t).
void dot_f32(int n, float * s, size_t bs, const void * x, size_t bx, const void * y, size_t by, int nrc) {
    gq_ggml_vec_dot_f32(n, s, bs, static_cast<const float *>(x), bx, static_cast<const float *>(y), by, nrc);
}
void dot_f16(int n, float * s, size_t bs, const void * x, size_t bx, const void * y, size_t by, int nrc) {
    gq_ggml_vec_dot_f16(n, s, bs, const_cast<uint16_t *>(static_cast<const uint16_t *>(x)), bx,
                        const_cast<uint16_t *>(static_cast<const uint16_t *>(y)), by, nrc);
}
void dot_bf16(int n, float * s, size_t bs, const void * x, size_t bx, const void * y, size_t by, int nrc) {
    gq_ggml_vec_dot_bf16(n, s, bs, const_cast<uint16_t *>(static_cast<const uint16_t *>(x)), bx,
                         const_cast<uint16_t *>(static_cast<const uint16_t *>(y)), by, nrc);
}

struct Entry {
    DotFn dot;          // nullptr: type not supported
    QuantFn quant;      // activation quantizer of act_type
    int act_type;       // ggml vec_dot_type
    int elems;          // elements per block
    size_t block_bytes; // bytes per block
};

constexpr int kNumTypes = 44;

const Entry * entry(int type) {
    static const std::array<Entry, kNumTypes> table = [] {
        fill_tables();
        std::array<Entry, kNumTypes> t{};
        auto set = [&t](int k, Entry e) { t[k] = e; };
        set(GQ_F32, {dot_f32, act_f32, GQ_F32, 1, sizeof(float)});
        set(GQ_F16, {dot_f16, act_f16, GQ_F16, 1, sizeof(uint16_t)});
        set(GQ_Q4_0, {gq_ggml_vec_dot_q4_0_q8_0, gq_quantize_row_q8_0, GQ_Q8_0, QK4_0, sizeof(block_q4_0)});
        set(GQ_Q4_1, {gq_ggml_vec_dot_q4_1_q8_1, gq_quantize_row_q8_1, GQ_Q8_1, QK4_1, sizeof(block_q4_1)});
        set(GQ_Q5_0, {gq_ggml_vec_dot_q5_0_q8_0, gq_quantize_row_q8_0, GQ_Q8_0, QK5_0, sizeof(block_q5_0)});
        set(GQ_Q5_1, {gq_ggml_vec_dot_q5_1_q8_1, gq_quantize_row_q8_1, GQ_Q8_1, QK5_1, sizeof(block_q5_1)});
        set(GQ_Q8_0, {gq_ggml_vec_dot_q8_0_q8_0, gq_quantize_row_q8_0, GQ_Q8_0, QK8_0, sizeof(block_q8_0)});
        set(GQ_Q2_K, {gq_ggml_vec_dot_q2_K_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_q2_K)});
        set(GQ_Q3_K, {gq_ggml_vec_dot_q3_K_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_q3_K)});
        set(GQ_Q4_K, {gq_ggml_vec_dot_q4_K_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_q4_K)});
        set(GQ_Q5_K, {gq_ggml_vec_dot_q5_K_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_q5_K)});
        set(GQ_Q6_K, {gq_ggml_vec_dot_q6_K_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_q6_K)});
        set(GQ_IQ2_XXS, {gq_ggml_vec_dot_iq2_xxs_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_iq2_xxs)});
        set(GQ_IQ2_XS, {gq_ggml_vec_dot_iq2_xs_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_iq2_xs)});
        set(GQ_IQ3_XXS, {gq_ggml_vec_dot_iq3_xxs_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_iq3_xxs)});
        set(GQ_IQ1_S, {gq_ggml_vec_dot_iq1_s_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_iq1_s)});
        set(GQ_IQ4_NL, {gq_ggml_vec_dot_iq4_nl_q8_0, gq_quantize_row_q8_0, GQ_Q8_0, QK4_NL, sizeof(block_iq4_nl)});
        set(GQ_IQ3_S, {gq_ggml_vec_dot_iq3_s_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_iq3_s)});
        set(GQ_IQ2_S, {gq_ggml_vec_dot_iq2_s_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_iq2_s)});
        set(GQ_IQ4_XS, {gq_ggml_vec_dot_iq4_xs_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_iq4_xs)});
        set(GQ_IQ1_M, {gq_ggml_vec_dot_iq1_m_q8_K, gq_quantize_row_q8_K, GQ_Q8_K, QK_K, sizeof(block_iq1_m)});
        set(GQ_BF16, {dot_bf16, act_bf16, GQ_BF16, 1, sizeof(uint16_t)});
        set(GQ_MXFP4, {gq_ggml_vec_dot_mxfp4_q8_0, gq_quantize_row_q8_0, GQ_Q8_0, QK_MXFP4, sizeof(block_mxfp4)});
        return t;
    }();
    if (type < 0 || type >= kNumTypes) {
        return nullptr;
    }
    const Entry * e = &table[type];
    return e->dot ? e : nullptr;
}

size_t act_block_bytes(int act_type) {
    switch (act_type) {
        case GQ_F32: return sizeof(float);
        case GQ_F16:
        case GQ_BF16: return sizeof(uint16_t);
        case GQ_Q8_0: return sizeof(block_q8_0);
        case GQ_Q8_1: return sizeof(block_q8_1);
        case GQ_Q8_K: return sizeof(block_q8_K);
        default: return 0;
    }
}

int act_block_elems(int act_type) {
    switch (act_type) {
        case GQ_Q8_0:
        case GQ_Q8_1: return QK8_0;
        case GQ_Q8_K: return QK_K;
        default: return 1;
    }
}

}  // namespace

bool gq_cpu_supported(int type) {
    return entry(type) != nullptr;
}

int gq_cpu_act_type(int type) {
    const Entry * e = entry(type);
    return e ? e->act_type : -1;
}

size_t gq_cpu_row_bytes(int type, int n) {
    const Entry * e = entry(type);
    return e ? (size_t) (n / e->elems) * e->block_bytes : 0;
}

size_t gq_cpu_act_bytes(int type, int n) {
    const Entry * e = entry(type);
    if (!e) {
        return 0;
    }
    int at = e->act_type;
    return (size_t) (n / act_block_elems(at)) * act_block_bytes(at);
}

void gq_cpu_quantize_act(int type, const float * x, void * out, int n) {
    const Entry * e = entry(type);
    if (e) {
        e->quant(x, out, n);
    }
}

float gq_cpu_dot_row(int type, const void * wrow, const void * act, int n) {
    const Entry * e = entry(type);
    float s = 0.0f;
    if (e) {
        e->dot(n, &s, 0, wrow, 0, act, 0, 1);
    }
    return s;
}

void gq_cpu_gemv(int type, const void * W, const void * act, float * y, int n_in, int n_out) {
    const Entry * e = entry(type);
    if (!e) {
        return;
    }
    const size_t rb = gq_cpu_row_bytes(type, n_in);
    const char * w = static_cast<const char *>(W);
    for (int r = 0; r < n_out; ++r) {
        float s = 0.0f;
        e->dot(n_in, &s, 0, w + (size_t) r * rb, 0, act, 0, 1);
        y[r] = s;
    }
}

}  // namespace kurhah::gq
