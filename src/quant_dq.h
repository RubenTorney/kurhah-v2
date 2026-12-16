// Token-embedding row decoders shared by the host (CPU tests) and the device (q35d_ops.cu embed_kernel, one thread per 32-value
// sub-block of a row). Each function is ggml-quants.c's dequantize_row_<type> for the 32 values of sub-block sb of a row,
// operation for operation, with the multiplications and subtractions rounded one by one (no contraction), so that the host
// build (tools/quant_cpu_check.cpp, -ffp-contract=off) compares bit for bit with the reference.
//
// Types: F32 (0), F16 (1), Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7), Q8_0 (8), Q2_K (10), Q6_K (14), IQ4_NL (20), BF16 (30).
// (Q3_K, Q4_K, Q5_K, IQ3_XXS, IQ3_S and IQ4_XS keep their decoders in q35d_ops.cu.)
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define QDQ_HD __host__ __device__ __forceinline__
#else
#define QDQ_HD inline
#endif
// device: one rounded operation each, never contracted into an fma; host: plain operators (the checks build with -ffp-contract=off)
#ifdef __CUDA_ARCH__
#define QDQ_MUL(a, b) __fmul_rn((a), (b))
#define QDQ_SUB(a, b) __fsub_rn((a), (b))
#define QDQ_ADD(a, b) __fadd_rn((a), (b))
#else
#define QDQ_MUL(a, b) ((a) * (b))
#define QDQ_SUB(a, b) ((a) - (b))
#define QDQ_ADD(a, b) ((a) + (b))
#endif

namespace kurhah::qdq {

// kvalues_iq4nl of ggml-common.h, packed little-endian (a host constexpr array cannot be indexed from device code)
constexpr uint64_t kIq4nlLo = 0xF6EADDCFBFAD9881ull, kIq4nlHi = 0x7159453526190D01ull;
QDQ_HD int iq4nl(int i) { return (int8_t) (((i < 8 ? kIq4nlLo : kIq4nlHi) >> (8 * (i & 7))) & 0xff); }

// IEEE binary16 -> float (exact), the same on host and device
QDQ_HD float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ffu, bits;
    if (e == 0) {
        if (m == 0) {
            bits = sign;
        } else {   // subnormal: normalize
            e = 113;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
QDQ_HD float bf2f(uint16_t b) {
    const uint32_t bits = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
QDQ_HD uint16_t ld16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }

// bytes of a row of n values (0: no decoder here)
QDQ_HD size_t row_bytes(int type, int64_t n) {
    switch (type) {
        case 0: return (size_t) n * 4;
        case 1: case 30: return (size_t) n * 2;
        case 2: return (size_t) (n / 32) * 18;
        case 3: return (size_t) (n / 32) * 20;
        case 6: return (size_t) (n / 32) * 22;
        case 7: return (size_t) (n / 32) * 24;
        case 10: return (size_t) (n / 256) * 84;
        case 14: return (size_t) (n / 256) * 210;
        case 20: return (size_t) (n / 32) * 18;
        default: return 0;
    }
}
// the type needs n % 256 == 0 (K-quants) or n % 32 == 0 (the others, F32 / F16 / BF16 any n handled by 32-value groups)
QDQ_HD bool supported(int type) {
    return type == 0 || type == 1 || type == 2 || type == 3 || type == 6 || type == 7 || type == 10 || type == 14 || type == 20 || type == 30;
}

// the 32 values [32 sb, 32 sb + 32) of the row at `row`
QDQ_HD void subblock(int type, const uint8_t* row, int sb, float* v) {
    switch (type) {
        case 0: {
            for (int j = 0; j < 32; ++j) { float f; std::memcpy(&f, row + 4 * (32 * (size_t) sb + j), 4); v[j] = f; }
            break;
        }
        case 1: for (int j = 0; j < 32; ++j) v[j] = h2f(ld16(row + 2 * (32 * (size_t) sb + j))); break;
        case 30: for (int j = 0; j < 32; ++j) v[j] = bf2f(ld16(row + 2 * (32 * (size_t) sb + j))); break;
        case 2: {   // block_q4_0 {half d; qs[16]}
            const uint8_t* b = row + 18 * (size_t) sb;
            const float d = h2f(ld16(b));
            for (int j = 0; j < 16; ++j) {
                v[j] = QDQ_MUL((float) ((int) (b[2 + j] & 0xF) - 8), d);
                v[j + 16] = QDQ_MUL((float) ((int) (b[2 + j] >> 4) - 8), d);
            }
            break;
        }
        case 3: {   // block_q4_1 {half d, m; qs[16]}
            const uint8_t* b = row + 20 * (size_t) sb;
            const float d = h2f(ld16(b)), m = h2f(ld16(b + 2));
            for (int j = 0; j < 16; ++j) {
                v[j] = QDQ_ADD(QDQ_MUL((float) (b[4 + j] & 0xF), d), m);
                v[j + 16] = QDQ_ADD(QDQ_MUL((float) (b[4 + j] >> 4), d), m);
            }
            break;
        }
        case 6: {   // block_q5_0 {half d; qh[4]; qs[16]}
            const uint8_t* b = row + 22 * (size_t) sb;
            const float d = h2f(ld16(b));
            const uint32_t qh = (uint32_t) b[2] | ((uint32_t) b[3] << 8) | ((uint32_t) b[4] << 16) | ((uint32_t) b[5] << 24);
            for (int j = 0; j < 16; ++j) {
                const uint8_t xh0 = (uint8_t) (((qh >> j) << 4) & 0x10), xh1 = (uint8_t) ((qh >> (j + 12)) & 0x10);
                v[j] = QDQ_MUL((float) ((int) ((b[6 + j] & 0xF) | xh0) - 16), d);
                v[j + 16] = QDQ_MUL((float) ((int) ((b[6 + j] >> 4) | xh1) - 16), d);
            }
            break;
        }
        case 7: {   // block_q5_1 {half d, m; qh[4]; qs[16]}
            const uint8_t* b = row + 24 * (size_t) sb;
            const float d = h2f(ld16(b)), m = h2f(ld16(b + 2));
            const uint32_t qh = (uint32_t) b[4] | ((uint32_t) b[5] << 8) | ((uint32_t) b[6] << 16) | ((uint32_t) b[7] << 24);
            for (int j = 0; j < 16; ++j) {
                const uint8_t xh0 = (uint8_t) (((qh >> j) << 4) & 0x10), xh1 = (uint8_t) ((qh >> (j + 12)) & 0x10);
                v[j] = QDQ_ADD(QDQ_MUL((float) ((b[8 + j] & 0xF) | xh0), d), m);
                v[j + 16] = QDQ_ADD(QDQ_MUL((float) ((b[8 + j] >> 4) | xh1), d), m);
            }
            break;
        }
        case 20: {   // block_iq4_nl {half d; qs[16]}
            const uint8_t* b = row + 18 * (size_t) sb;
            const float d = h2f(ld16(b));
            for (int j = 0; j < 16; ++j) {
                v[j] = QDQ_MUL(d, (float) iq4nl(b[2 + j] & 0xf));
                v[j + 16] = QDQ_MUL(d, (float) iq4nl(b[2 + j] >> 4));
            }
            break;
        }
        case 10: {   // block_q2_K {scales[16]; qs[64]; half d, dmin}
            const uint8_t* b = row + 84 * (size_t) (sb / 8);
            const int s = sb % 8, n = s / 4, j = s % 4;
            const float d = h2f(ld16(b + 80)), mn = h2f(ld16(b + 82));
            const uint8_t* q = b + 16 + 32 * n;
            const int shift = 2 * j;
            for (int h = 0; h < 2; ++h) {
                const uint8_t sc = b[8 * n + 2 * j + h];
                const float dl = QDQ_MUL(d, (float) (sc & 0xF)), ml = QDQ_MUL(mn, (float) (sc >> 4));
                for (int l = 0; l < 16; ++l) v[16 * h + l] = QDQ_SUB(QDQ_MUL(dl, (float) ((q[16 * h + l] >> shift) & 3)), ml);
            }
            break;
        }
        case 14: {   // block_q6_K {ql[128]; qh[64]; int8 scales[16]; half d}
            const uint8_t* b = row + 210 * (size_t) (sb / 8);
            const int s = sb % 8, n = s / 4, p = s % 4;
            const float d = h2f(ld16(b + 208));
            const uint8_t* ql = b + 64 * n + 32 * (p & 1);
            const uint8_t* qh = b + 128 + 32 * n;
            const int8_t* sc = (const int8_t*) (b + 192) + 8 * n;
            for (int l = 0; l < 32; ++l) {
                const int lo = p < 2 ? (ql[l] & 0xF) : (ql[l] >> 4);
                const int q = (lo | (((qh[l] >> (2 * p)) & 3) << 4)) - 32;
                v[l] = QDQ_MUL(QDQ_MUL(d, (float) sc[2 * p + l / 16]), (float) q);
            }
            break;
        }
        default: for (int j = 0; j < 32; ++j) v[j] = 0.0f; break;
    }
}

}  // namespace kurhah::qdq
