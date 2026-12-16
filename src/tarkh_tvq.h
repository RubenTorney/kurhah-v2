// SPDX-License-Identifier: Apache-2.0
// TARKH001 TVQ Native Expert & Dense Format Support for Kurhah DeepSeek-V4.1-Flash.
// Binary-identical to Tarkh TARKH001 specification (tarkh_fmt.hpp):
//   - TVQ1p5_2D   (1.50 bpw, Kc=8,  2D pairs,  K_block=64,  B_row=12, strip=48B,  cb=16B)
//   - STVQ1p75_4D (1.75 bpw, Kc=64s,4D signed, K_block=256, B_row=56, row-major,  cb=256B)
//   - TVQ2        (2.00 bpw, Kc=16, 2D pairs,  K_block=64,  B_row=16, strip=64B,  cb=32B)
//   - TVQ2p5      (2.50 bpw, Kc=32, 2D pairs,  K_block=64,  B_row=20, strip=80B,  cb=64B)
//   - TVQ3        (3.00 bpw, Kc=64, 2D pairs,  K_block=64,  B_row=24, strip=96B,  cb=128B)
//   - TVQ4        (4.00 bpw, Kc=16, 1D scalar, K_block=32,  B_row=16, strip=64B,  cb=16B)
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
struct CUstream_st;
using cudaStream_t = CUstream_st*;
#endif

namespace kurhah::tarkh {

enum class TvqCode : uint8_t {
    TVQ2        = 0,
    TVQ2p5      = 1,
    TVQ3        = 2,
    TVQ4        = 3,
    STVQ2_4D    = 4,
    STVQ1p75_4D = 5,
    TVQ1p5_4D   = 6,
    TVQ1p5_2D   = 7,
    Unknown     = 255
};

// Custom synthetic GType IDs (>= 100, never collide with ggml_type 0..45) for ExpertArena/GlmExpertLayout routing
enum : int {
    kGTypeTvq1p5_2D   = 100,
    kGTypeStvq1p75_4D = 101,
    kGTypeTvq2        = 102,
    kGTypeTvq2p5      = 103,
    kGTypeTvq3        = 104,
    kGTypeTvq4        = 105,
};

inline constexpr bool is_tarkh_gtype(int t) noexcept {
    return t >= kGTypeTvq1p5_2D && t <= kGTypeTvq4;
}

inline constexpr TvqCode gtype_to_tvq(int t) noexcept {
    switch (t) {
        case kGTypeTvq1p5_2D:   return TvqCode::TVQ1p5_2D;
        case kGTypeStvq1p75_4D: return TvqCode::STVQ1p75_4D;
        case kGTypeTvq2:        return TvqCode::TVQ2;
        case kGTypeTvq2p5:      return TvqCode::TVQ2p5;
        case kGTypeTvq3:        return TvqCode::TVQ3;
        case kGTypeTvq4:        return TvqCode::TVQ4;
        default:                return TvqCode::Unknown;
    }
}

inline constexpr int tvq_to_gtype(TvqCode c) noexcept {
    switch (c) {
        case TvqCode::TVQ1p5_2D:   return kGTypeTvq1p5_2D;
        case TvqCode::STVQ1p75_4D: return kGTypeStvq1p75_4D;
        case TvqCode::TVQ2:        return kGTypeTvq2;
        case TvqCode::TVQ2p5:      return kGTypeTvq2p5;
        case TvqCode::TVQ3:        return kGTypeTvq3;
        case TvqCode::TVQ4:        return kGTypeTvq4;
        default:                   return -1;
    }
}

struct TvqCodeSpec {
    TvqCode code;
    const char* name;
    float bits_per_weight;
    int Kc;
    int dim;
    int k_block;
    int row_bytes;
    int strip_step;
    int cb_bytes;
};

inline constexpr std::array<TvqCodeSpec, 8> kTvqSpecs = {{
    { TvqCode::TVQ2,        "tvq2",        2.00f,  16, 2,  64, 16,  64,  32 },
    { TvqCode::TVQ2p5,      "tvq2p5",      2.50f,  32, 2,  64, 20,  80,  64 },
    { TvqCode::TVQ3,        "tvq3",        3.00f,  64, 2,  64, 24,  96, 128 },
    { TvqCode::TVQ4,        "tvq4",        4.00f,  16, 1,  32, 16,  64,  16 },
    { TvqCode::STVQ2_4D,    "stvq2_4d",    2.00f, 128, 4,  64, 16,  64, 512 },
    { TvqCode::STVQ1p75_4D, "stvq1p75_4d", 1.75f,  64, 4, 256, 56, 224, 256 },
    { TvqCode::TVQ1p5_4D,   "tvq1p5_4d",   1.50f,  64, 4, 256, 48, 192, 256 },
    { TvqCode::TVQ1p5_2D,   "tvq1p5_2d",   1.50f,   8, 2,  64, 12,  48,  16 },
}};

inline constexpr const TvqCodeSpec& tvq_spec(TvqCode c) {
    return kTvqSpecs[static_cast<size_t>(c)];
}

inline constexpr bool tvq_is_2d(TvqCode c) noexcept {
    return c == TvqCode::TVQ2 || c == TvqCode::TVQ2p5 || c == TvqCode::TVQ3 || c == TvqCode::TVQ1p5_2D;
}

inline constexpr bool tvq_is_4d(TvqCode c) noexcept {
    return c == TvqCode::STVQ2_4D || c == TvqCode::STVQ1p75_4D || c == TvqCode::TVQ1p5_4D;
}

inline constexpr size_t align256(size_t b) noexcept {
    return (b + 255u) & ~size_t(255u);
}

inline constexpr size_t tvq_packed_bytes(TvqCode c, int N, int K) noexcept {
    const auto& sp = kTvqSpecs[static_cast<size_t>(c)];
    return static_cast<size_t>(N / 4) * static_cast<size_t>(K / sp.k_block) * static_cast<size_t>(sp.strip_step);
}

// Self-contained per-matrix sub-blob layout inside an ExpertArena / VRAM cache slot.
// Every matrix carries its own packed bytes, fp16 s_row[N], int8 codebook[cb_bytes], and float unit
// at fixed 256-byte-aligned offsets so Kurhah's ExpertArena / DiskTier / ExpertCache stay unchanged.
struct TvqMatOffsets {
    size_t packed_off = 0;
    size_t packed_bytes = 0;
    size_t srow_off = 0;   // uint16_t[N] fp16
    size_t cb_off = 0;     // int8_t[cb_bytes]
    size_t unit_off = 0;   // float (1 scalar, at cb_off + 256 - 4 or dedicated 256B tail)
    size_t total_bytes = 0;
};

struct TarkhExpertLayout {
    TvqCode gu_code = TvqCode::TVQ2;
    TvqCode d_code  = TvqCode::TVQ2;
    int n_embd = 5120;
    int n_ff   = 2304;
    TvqMatOffsets gate{};
    TvqMatOffsets up{};
    TvqMatOffsets down{};
    size_t blob_bytes = 0;
};

inline TvqMatOffsets make_tvq_mat_offsets(TvqCode code, int N, int K, size_t base) noexcept {
    TvqMatOffsets m{};
    const auto& sp = tvq_spec(code);
    m.packed_off   = align256(base);
    m.packed_bytes = tvq_packed_bytes(code, N, K);
    m.srow_off     = align256(m.packed_off + m.packed_bytes);
    m.cb_off       = align256(m.srow_off + static_cast<size_t>(N) * 2u);
    m.unit_off     = m.cb_off + align256(static_cast<size_t>(sp.cb_bytes));
    m.total_bytes  = align256(m.unit_off + 16u) - base;
    return m;
}

inline TarkhExpertLayout make_tarkh_expert_layout(TvqCode gu_code, TvqCode d_code, int n_embd, int n_ff) noexcept {
    TarkhExpertLayout L{};
    L.gu_code = gu_code;
    L.d_code  = d_code;
    L.n_embd  = n_embd;
    L.n_ff    = n_ff;
    L.gate    = make_tvq_mat_offsets(gu_code, n_ff,   n_embd, 0);
    L.up      = make_tvq_mat_offsets(gu_code, n_ff,   n_embd, L.gate.total_bytes);
    L.down    = make_tvq_mat_offsets(d_code,  n_embd, n_ff,   L.gate.total_bytes + L.up.total_bytes);
    L.blob_bytes = L.gate.total_bytes + L.up.total_bytes + L.down.total_bytes;
    return L;
}

// ============================================================================
// Exact IEEE-754 fp16 conversion & bit-exact reference unpackers / packers
// ============================================================================

inline float f16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t s = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            uint32_t mm = m, ee = 127 - 14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --ee; }
            f = s | (ee << 23) | ((mm & 0x03FFu) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline uint16_t f32_to_f16_scalar(float v) noexcept {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    const int32_t  e = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t       m = x & 0x007FFFFFu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu);
    const uint32_t r = (m + 0x00000FFFu + ((m >> 13) & 1u)) >> 13;
    return static_cast<uint16_t>(s | (uint32_t(e) << 10) | (r & 0x03FFu));
}

static inline void tvq4d_unpack16_6bit(uint32_t w0, uint32_t w1, uint32_t w2, uint8_t out[16]) noexcept {
    out[ 0] = static_cast<uint8_t>( w0        & 63u);
    out[ 1] = static_cast<uint8_t>((w0 >>  6) & 63u);
    out[ 2] = static_cast<uint8_t>((w0 >> 12) & 63u);
    out[ 3] = static_cast<uint8_t>((w0 >> 18) & 63u);
    out[ 4] = static_cast<uint8_t>((w0 >> 24) & 63u);
    out[ 5] = static_cast<uint8_t>(((w0 >> 30) & 3u) | ((w1 & 15u) << 2));
    out[ 6] = static_cast<uint8_t>((w1 >>  4) & 63u);
    out[ 7] = static_cast<uint8_t>((w1 >> 10) & 63u);
    out[ 8] = static_cast<uint8_t>((w1 >> 16) & 63u);
    out[ 9] = static_cast<uint8_t>((w1 >> 22) & 63u);
    out[10] = static_cast<uint8_t>(((w1 >> 28) & 15u) | ((w2 & 3u) << 4));
    out[11] = static_cast<uint8_t>((w2 >>  2) & 63u);
    out[12] = static_cast<uint8_t>((w2 >>  8) & 63u);
    out[13] = static_cast<uint8_t>((w2 >> 14) & 63u);
    out[14] = static_cast<uint8_t>((w2 >> 20) & 63u);
    out[15] = static_cast<uint8_t>((w2 >> 26) & 63u);
}

static inline void tvq4d_pack16_6bit(const uint8_t in[16], uint32_t& w0, uint32_t& w1, uint32_t& w2) noexcept {
    uint32_t x[16];
    for (int i = 0; i < 16; ++i) x[i] = static_cast<uint32_t>(in[i] & 63u);
    w0 = x[0] | (x[1] << 6) | (x[2] << 12) | (x[3] << 18) | (x[4] << 24) | ((x[5] & 3u) << 30);
    w1 = (x[5] >> 2) | (x[6] << 4) | (x[7] << 10) | (x[8] << 16) | (x[9] << 22) | ((x[10] & 15u) << 28);
    w2 = (x[10] >> 4) | (x[11] << 2) | (x[12] << 8) | (x[13] << 14) | (x[14] << 20) | (x[15] << 26);
}

// Exact bit-exact reference decoder (matches tarkh_fmt.hpp decode_tvq_row_i8 100%)
inline void decode_tvq_row_i8(TvqCode code, const uint8_t* packed, const int8_t* cb, int K, int row, int8_t* out_K) {
    const TvqCodeSpec& sp = tvq_spec(code);
    if (code == TvqCode::STVQ1p75_4D || code == TvqCode::TVQ1p5_4D) {
        const bool is_signed = (code == TvqCode::STVQ1p75_4D);
        const int n_blk = K / 256;
        const int wpb = is_signed ? 14 : 12;
        const uint8_t* rp = packed + static_cast<size_t>(row) * static_cast<size_t>(n_blk) * static_cast<size_t>(wpb * 4);
        for (int b = 0; b < n_blk; ++b) {
            uint32_t w[14];
            std::memcpy(w, rp + static_cast<size_t>(b) * static_cast<size_t>(wpb * 4), static_cast<size_t>(wpb * 4));
            for (int sub = 0; sub < 4; ++sub) {
                uint8_t idx6[16];
                tvq4d_unpack16_6bit(w[sub * 3 + 0], w[sub * 3 + 1], w[sub * 3 + 2], idx6);
                const uint32_t s16 = is_signed ? ((w[12 + (sub >> 1)] >> ((sub & 1) << 4)) & 0xFFFFu) : 0u;
                int8_t* dst = out_K + static_cast<size_t>(b) * 256 + static_cast<size_t>(sub) * 64;
                for (int j = 0; j < 16; ++j) {
                    const int sgn = (is_signed && ((s16 >> j) & 1u)) ? -1 : 1;
                    const int8_t* c = cb + static_cast<int>(idx6[j]) * 4;
                    dst[j * 4 + 0] = static_cast<int8_t>(static_cast<int>(c[0]) * sgn);
                    dst[j * 4 + 1] = static_cast<int8_t>(static_cast<int>(c[1]) * sgn);
                    dst[j * 4 + 2] = static_cast<int8_t>(static_cast<int>(c[2]) * sgn);
                    dst[j * 4 + 3] = static_cast<int8_t>(static_cast<int>(c[3]) * sgn);
                }
            }
        }
        return;
    }
    const int s  = row >> 2;
    const int lr = row & 3;
    const int n_kb = K / sp.k_block;
    const uint8_t* strip = packed + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * static_cast<size_t>(sp.strip_step);
    if (code == TvqCode::TVQ2) {
        const int8_t* lut0 = cb;
        const int8_t* lut1 = cb + 16;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t* p = strip + static_cast<size_t>(kb) * 64 + static_cast<size_t>(lr) * 16;
            int8_t* dst = out_K + static_cast<size_t>(kb) * 64;
            for (int j = 0; j < 16; ++j) {
                const uint8_t ilo = p[j] & 0x0Fu, ihi = p[j] >> 4;
                dst[ 0 + 2 * j + 0] = lut0[ilo]; dst[ 0 + 2 * j + 1] = lut1[ilo];
                dst[32 + 2 * j + 0] = lut0[ihi]; dst[32 + 2 * j + 1] = lut1[ihi];
            }
        }
    } else if (code == TvqCode::TVQ2p5) {
        const int8_t* lut0 = cb;
        const int8_t* lut1 = cb + 32;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t* p = strip + static_cast<size_t>(kb) * 80 + static_cast<size_t>(lr) * 20;
            int8_t* dst = out_K + static_cast<size_t>(kb) * 64;
            const uint8_t b16 = p[16], b17 = p[17], b18 = p[18], b19 = p[19];
            for (int j = 0; j < 8; ++j) {
                const uint8_t ilo0 = static_cast<uint8_t>((p[j]     & 0x0Fu) | (((b16 >> j) & 1u) << 4));
                const uint8_t ilo1 = static_cast<uint8_t>((p[8 + j] & 0x0Fu) | (((b17 >> j) & 1u) << 4));
                const uint8_t ihi0 = static_cast<uint8_t>((p[j]     >> 4)    | (((b18 >> j) & 1u) << 4));
                const uint8_t ihi1 = static_cast<uint8_t>((p[8 + j] >> 4)    | (((b19 >> j) & 1u) << 4));
                dst[ 0 + 2 * j + 0] = lut0[ilo0]; dst[ 0 + 2 * j + 1] = lut1[ilo0];
                dst[16 + 2 * j + 0] = lut0[ilo1]; dst[16 + 2 * j + 1] = lut1[ilo1];
                dst[32 + 2 * j + 0] = lut0[ihi0]; dst[32 + 2 * j + 1] = lut1[ihi0];
                dst[48 + 2 * j + 0] = lut0[ihi1]; dst[48 + 2 * j + 1] = lut1[ihi1];
            }
        }
    } else if (code == TvqCode::TVQ3) {
        const int8_t* lut0 = cb;
        const int8_t* lut1 = cb + 64;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t* p = strip + static_cast<size_t>(kb) * 96 + static_cast<size_t>(lr) * 24;
            int8_t* dst = out_K + static_cast<size_t>(kb) * 64;
            for (int j = 0; j < 8; ++j) {
                const uint8_t h = p[16 + j];
                const uint8_t ilo0 = static_cast<uint8_t>((p[j]     & 0x0Fu) | (((h >> 0) & 3u) << 4));
                const uint8_t ilo1 = static_cast<uint8_t>((p[8 + j] & 0x0Fu) | (((h >> 2) & 3u) << 4));
                const uint8_t ihi0 = static_cast<uint8_t>((p[j]     >> 4)    | (((h >> 4) & 3u) << 4));
                const uint8_t ihi1 = static_cast<uint8_t>((p[8 + j] >> 4)    | (((h >> 6) & 3u) << 4));
                dst[ 0 + 2 * j + 0] = lut0[ilo0]; dst[ 0 + 2 * j + 1] = lut1[ilo0];
                dst[16 + 2 * j + 0] = lut0[ilo1]; dst[16 + 2 * j + 1] = lut1[ilo1];
                dst[32 + 2 * j + 0] = lut0[ihi0]; dst[32 + 2 * j + 1] = lut1[ihi0];
                dst[48 + 2 * j + 0] = lut0[ihi1]; dst[48 + 2 * j + 1] = lut1[ihi1];
            }
        }
    } else if (code == TvqCode::TVQ1p5_2D) {
        const int8_t* lut0 = cb;
        const int8_t* lut1 = cb + 8;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t* p = strip + static_cast<size_t>(kb) * 48 + static_cast<size_t>(lr) * 12;
            int8_t* dst = out_K + static_cast<size_t>(kb) * 64;
            const uint8_t b8 = p[8], b9 = p[9], b10 = p[10], b11 = p[11];
            for (int j = 0; j < 8; ++j) {
                const uint8_t i0 = static_cast<uint8_t>(((p[j] >> 0) & 3u) | (((b8  >> j) & 1u) << 2));
                const uint8_t i1 = static_cast<uint8_t>(((p[j] >> 2) & 3u) | (((b9  >> j) & 1u) << 2));
                const uint8_t i2 = static_cast<uint8_t>(((p[j] >> 4) & 3u) | (((b10 >> j) & 1u) << 2));
                const uint8_t i3 = static_cast<uint8_t>(((p[j] >> 6) & 3u) | (((b11 >> j) & 1u) << 2));
                dst[ 0 + 2 * j + 0] = lut0[i0]; dst[ 0 + 2 * j + 1] = lut1[i0];
                dst[16 + 2 * j + 0] = lut0[i1]; dst[16 + 2 * j + 1] = lut1[i1];
                dst[32 + 2 * j + 0] = lut0[i2]; dst[32 + 2 * j + 1] = lut1[i2];
                dst[48 + 2 * j + 0] = lut0[i3]; dst[48 + 2 * j + 1] = lut1[i3];
            }
        }
    } else { // TVQ4
        const int8_t* lut = cb;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint8_t* p = strip + static_cast<size_t>(kb) * 64 + static_cast<size_t>(lr) * 16;
            int8_t* dst = out_K + static_cast<size_t>(kb) * 32;
            for (int j = 0; j < 16; ++j) {
                dst[ 0 + j] = lut[p[j] & 0x0Fu];
                dst[16 + j] = lut[p[j] >> 4];
            }
        }
    }
}

inline void pack_tvq_from_indices(TvqCode code, int N, int K, const uint8_t* indices, uint8_t* packed_out) {
    const TvqCodeSpec& sp = tvq_spec(code);
    const int n_strips = N / 4;
    const int n_kb = K / sp.k_block;
    if (code == TvqCode::TVQ2) {
        const int rp = K / 2;
        for (int s = 0; s < n_strips; ++s) {
            uint8_t* sp_ptr = packed_out + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * 64;
            for (int kb = 0; kb < n_kb; ++kb) {
                uint8_t* bp = sp_ptr + static_cast<size_t>(kb) * 64;
                for (int lr = 0; lr < 4; ++lr) {
                    const uint8_t* idx = indices + static_cast<size_t>(s * 4 + lr) * rp + static_cast<size_t>(kb) * 32;
                    uint8_t* p = bp + static_cast<size_t>(lr) * 16;
                    for (int j = 0; j < 16; ++j) p[j] = static_cast<uint8_t>((idx[j] & 0x0Fu) | ((idx[16 + j] & 0x0Fu) << 4));
                }
            }
        }
    } else if (code == TvqCode::TVQ2p5) {
        const int rp = K / 2;
        for (int s = 0; s < n_strips; ++s) {
            uint8_t* sp_ptr = packed_out + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * 80;
            for (int kb = 0; kb < n_kb; ++kb) {
                uint8_t* bp = sp_ptr + static_cast<size_t>(kb) * 80;
                for (int lr = 0; lr < 4; ++lr) {
                    const uint8_t* idx = indices + static_cast<size_t>(s * 4 + lr) * rp + static_cast<size_t>(kb) * 32;
                    uint8_t* p = bp + static_cast<size_t>(lr) * 20;
                    for (int j = 0; j < 16; ++j) p[j] = static_cast<uint8_t>((idx[j] & 0x0Fu) | ((idx[16 + j] & 0x0Fu) << 4));
                    uint8_t b16 = 0, b17 = 0, b18 = 0, b19 = 0;
                    for (int j = 0; j < 8; ++j) {
                        b16 |= static_cast<uint8_t>(((idx[ 0 + j] >> 4) & 1u) << j);
                        b17 |= static_cast<uint8_t>(((idx[ 8 + j] >> 4) & 1u) << j);
                        b18 |= static_cast<uint8_t>(((idx[16 + j] >> 4) & 1u) << j);
                        b19 |= static_cast<uint8_t>(((idx[24 + j] >> 4) & 1u) << j);
                    }
                    p[16] = b16; p[17] = b17; p[18] = b18; p[19] = b19;
                }
            }
        }
    } else if (code == TvqCode::TVQ3) {
        const int rp = K / 2;
        for (int s = 0; s < n_strips; ++s) {
            uint8_t* sp_ptr = packed_out + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * 96;
            for (int kb = 0; kb < n_kb; ++kb) {
                uint8_t* bp = sp_ptr + static_cast<size_t>(kb) * 96;
                for (int lr = 0; lr < 4; ++lr) {
                    const uint8_t* idx = indices + static_cast<size_t>(s * 4 + lr) * rp + static_cast<size_t>(kb) * 32;
                    uint8_t* p = bp + static_cast<size_t>(lr) * 24;
                    for (int j = 0; j < 16; ++j) p[j] = static_cast<uint8_t>((idx[j] & 0x0Fu) | ((idx[16 + j] & 0x0Fu) << 4));
                    for (int j = 0; j < 8; ++j) {
                        p[16 + j] = static_cast<uint8_t>(
                            ((idx[ 0 + j] >> 4) & 3u) |
                            (((idx[ 8 + j] >> 4) & 3u) << 2) |
                            (((idx[16 + j] >> 4) & 3u) << 4) |
                            (((idx[24 + j] >> 4) & 3u) << 6));
                    }
                }
            }
        }
    } else if (code == TvqCode::TVQ1p5_2D) {
        const int rp = K / 2;
        for (int s = 0; s < n_strips; ++s) {
            uint8_t* sp_ptr = packed_out + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * 48;
            for (int kb = 0; kb < n_kb; ++kb) {
                uint8_t* bp = sp_ptr + static_cast<size_t>(kb) * 48;
                for (int lr = 0; lr < 4; ++lr) {
                    const uint8_t* idx = indices + static_cast<size_t>(s * 4 + lr) * rp + static_cast<size_t>(kb) * 32;
                    uint8_t* p = bp + static_cast<size_t>(lr) * 12;
                    uint8_t b8 = 0, b9 = 0, b10 = 0, b11 = 0;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t v0 = idx[ 0 + j] & 7u, v1 = idx[ 8 + j] & 7u;
                        const uint8_t v2 = idx[16 + j] & 7u, v3 = idx[24 + j] & 7u;
                        p[j] = static_cast<uint8_t>((v0 & 3u) | ((v1 & 3u) << 2) | ((v2 & 3u) << 4) | ((v3 & 3u) << 6));
                        b8  |= static_cast<uint8_t>(((v0 >> 2) & 1u) << j);
                        b9  |= static_cast<uint8_t>(((v1 >> 2) & 1u) << j);
                        b10 |= static_cast<uint8_t>(((v2 >> 2) & 1u) << j);
                        b11 |= static_cast<uint8_t>(((v3 >> 2) & 1u) << j);
                    }
                    p[8] = b8; p[9] = b9; p[10] = b10; p[11] = b11;
                }
            }
        }
    } else if (code == TvqCode::TVQ4) {
        for (int s = 0; s < n_strips; ++s) {
            uint8_t* sp_ptr = packed_out + static_cast<size_t>(s) * static_cast<size_t>(n_kb) * 64;
            for (int kb = 0; kb < n_kb; ++kb) {
                uint8_t* bp = sp_ptr + static_cast<size_t>(kb) * 64;
                for (int lr = 0; lr < 4; ++lr) {
                    const uint8_t* idx = indices + static_cast<size_t>(s * 4 + lr) * K + static_cast<size_t>(kb) * 32;
                    uint8_t* p = bp + static_cast<size_t>(lr) * 16;
                    for (int j = 0; j < 16; ++j) p[j] = static_cast<uint8_t>((idx[j] & 0x0Fu) | ((idx[16 + j] & 0x0Fu) << 4));
                }
            }
        }
    } else if (code == TvqCode::STVQ1p75_4D || code == TvqCode::TVQ1p5_4D) {
        const bool is_signed = (code == TvqCode::STVQ1p75_4D);
        const int n_blk = K / 256, wpb = is_signed ? 14 : 12, rg = K / 4;
        for (int r = 0; r < N; ++r) {
            const uint8_t* src = indices + static_cast<size_t>(r) * rg;
            uint8_t* dst = packed_out + static_cast<size_t>(r) * static_cast<size_t>(n_blk) * static_cast<size_t>(wpb * 4);
            for (int b = 0; b < n_blk; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 64;
                uint32_t w[14]{};
                for (int sub = 0; sub < 4; ++sub) {
                    uint8_t b6[16];
                    for (int j = 0; j < 16; ++j) b6[j] = static_cast<uint8_t>(blk[sub * 16 + j] & 0x3Fu);
                    tvq4d_pack16_6bit(b6, w[sub * 3 + 0], w[sub * 3 + 1], w[sub * 3 + 2]);
                }
                if (is_signed) {
                    uint32_t s_lo = 0, s_hi = 0;
                    for (int j = 0; j < 32; ++j) {
                        s_lo |= (static_cast<uint32_t>((blk[j] >> 6) & 1u) << j);
                        s_hi |= (static_cast<uint32_t>((blk[32 + j] >> 6) & 1u) << j);
                    }
                    w[12] = s_lo; w[13] = s_hi;
                }
                std::memcpy(dst + static_cast<size_t>(b) * static_cast<size_t>(wpb * 4), w, static_cast<size_t>(wpb * 4));
            }
        }
    }
}

// ============================================================================
// Permuted-RHT Parameters (TKEX0001 v2: perm -> sign -> Sylvester FWHT-256)
// ============================================================================

struct TarkhRhtView {
    int rot_block = 0;                // 0 (off) or 256 (Sylvester FWHT-256, scale 1/16)
    const uint16_t* perm  = nullptr;  // [K] gather index: y[k] = x[perm[k]] * sign[k]
    const uint32_t* signs = nullptr;  // [(K+31)/32] bit (k&31): 1 => -1.0f, 0 => +1.0f
    bool active() const noexcept { return rot_block > 1; }
};

struct TarkhLayerRht {
    TarkhRhtView in{};   // gate/up input (K = n_embd = 5120)
    TarkhRhtView mid{};  // down input right after clamped SwiGLU (K = n_ff = 2304)
};

// Exact byte offsets inside one layer's TKEX0001 v2 RHT record (padded to 256B = 15,872 B for 5120/2304)
struct TarkhRhtLayerOffsets {
    size_t perm_in_off   = 0;
    size_t signs_in_off  = 0;
    size_t perm_mid_off  = 0;
    size_t signs_mid_off = 0;
    size_t stride        = 0;
};

inline TarkhRhtLayerOffsets make_tarkh_rht_offsets(int n_embd, int n_ff) noexcept {
    TarkhRhtLayerOffsets o;
    const size_t pi = (size_t)n_embd * 2u;
    const size_t si = (size_t)((n_embd + 31) / 32) * 4u;
    const size_t pm = (size_t)n_ff * 2u;
    const size_t sm = (size_t)((n_ff + 31) / 32) * 4u;
    o.perm_in_off   = 0;
    o.signs_in_off  = pi;
    o.perm_mid_off  = pi + si;
    o.signs_mid_off = pi + si + pm;
    o.stride        = align256(pi + si + pm + sm);
    return o;
}

// Exact scalar reference (matches tarkh_convert.py & tarkh_fmt.hpp bit-for-bit!)
inline void apply_permuted_rht_scalar_f32(const float* x, float* y, int K, const TarkhRhtView& rht) noexcept {
    for (int k = 0; k < K; ++k) {
        float v = rht.perm ? x[rht.perm[k]] : x[k];
        if (rht.signs && ((rht.signs[k >> 5] >> (k & 31)) & 1u)) v = -v;
        y[k] = v;
    }
    if (rht.rot_block <= 1) return;
    const int B = rht.rot_block;
    const float inv_sqrt_b = (B == 256) ? 0.0625f : (1.0f / std::sqrt((float)B));
    for (int base = 0; base < K; base += B) {
        float* blk = y + base;
        for (int h = 1; h < B; h <<= 1) {
            for (int i = 0; i < B; i += (h << 1)) {
                for (int j = 0; j < h; ++j) {
                    const float a = blk[i + j];
                    const float b = blk[i + j + h];
                    blk[i + j]     = a + b;
                    blk[i + j + h] = a - b;
                }
            }
        }
        for (int j = 0; j < B; ++j) blk[j] *= inv_sqrt_b;
    }
}

// ============================================================================
// CPU AVX2 0-ULP Kernels (src/tarkh_tvq_cpu.cpp)
// ============================================================================

// Fast AVX2 Permuted-RHT (perm -> sign -> Sylvester FWHT-256), 0-ULP bit-exact vs scalar/PyTorch!
void tvq_cpu_apply_rht_avx2(const float* x, float* y, int K, const TarkhRhtView& rht);

// Quantize f32[K] -> symmetric int8 q[K] + optional 2D-deinterleaved q2d[K], returns scale = amax/127.
// Optional `rht`: applies Permuted-RHT before symmetric INT8 quantization!
float tvq_cpu_quant_a8(const float* x, int K, int8_t* q_plain, int8_t* q_2d, const TarkhRhtView* rht = nullptr);

// Exact 0-ULP AVX2 integer dot products over strips [s_begin, s_end) for B tokens (1..8).
// out_i64 layout: [(s - s_begin) * B * 4 + b * 4 + r]
void tvq_cpu_strips_i64_avx2(TvqCode code, const uint8_t* packed, int s_begin, int s_end, int K,
                             const int8_t* const* xs, int B, const int8_t* cb, int64_t* out_i64);

// Full matrix rows [r0, r1) (r0, r1 multiples of 4) with fp16 s_row * unit * x_scale epilogue -> float out[b][r].
void tvq_cpu_matvec_rows_avx2(TvqCode code, const uint8_t* packed, const uint16_t* s_row, const int8_t* cb, float unit,
                              int N, int K, const int8_t* const* xs, const float* x_scales, int B,
                              float* const* out, int r0, int r1);

// Whole expert on CPU (single-thread or range-sliced across CpuPool):
// blob points to a TarkhExpertLayout blob [gate | up | down]. Optional `rht` applies Permuted-RHT to gate/up & down!
void tvq_cpu_expert_multi(const TarkhExpertLayout& L, const uint8_t* blob,
                          const float* const* x, int B, float clamp, float* const* out,
                          const TarkhLayerRht* rht = nullptr);

// ============================================================================
// CUDA sm_86 Register-__shfl_sync / PRMT / INT8 Tensor Core Kernels (src/tarkh_tvq_cuda.cu)
// ============================================================================

enum class TvqCudaMode : int {
    Auto       = 0,  // Optimal per-code kernel on sm_86 (batch-invariant for B=1..8)
    ShflDp4a   = 1,  // Register __shfl_sync warp codebook + DP4A
    PrmtDp4a   = 2,  // Register __byte_perm (PRMT) LUT + DP4A (for Kc <= 16)
    TensorCore = 3,  // PTX mma.sync.aligned.m16n8k32 INT8 Tensor Core (B >= 8)
    SmemLut    = 4,  // Shared-memory codebook comparison (for STVQ1p75_4D ablation)
};

// True when Auto/PrmtDp4a mode benefits from pre-deinterleaved 2D int8 activations (zero smem X staging!)
inline bool tvq_cuda_uses_deinterleaved_x(TvqCode code, TvqCudaMode mode = TvqCudaMode::Auto) noexcept {
    if (mode == TvqCudaMode::PrmtDp4a) return code == TvqCode::TVQ1p5_2D || code == TvqCode::TVQ2;
    if (mode == TvqCudaMode::Auto)     return code == TvqCode::TVQ1p5_2D || code == TvqCode::TVQ2;
    return false;
}

// Quantize B rows of f32[K] -> int8[B, K] (plain AND/OR 2D-deinterleaved) + float scales[B].
// Optional `rht_dev`: device-memory TarkhRhtView (rot_block=256, d_perm, d_signs) fused into 1 kernel!
void tvq_cuda_quant_a8(const float* x, int B, int K, bool deinterleave_2d,
                       int8_t* q_out, float* scales_out, cudaStream_t stream,
                       const TarkhRhtView* rht_dev = nullptr);

// Single matrix (dense or single expert proj): y[b, r] = dot(W[r], q[b]) * (s_row[r] * unit * x_scale[b])
void tvq_cuda_matvec(TvqCode code, const uint8_t* packed, const uint16_t* s_row, const int8_t* cb, float unit,
                     int N, int K, const int8_t* x_q, const float* x_scales, int B, float* y,
                     cudaStream_t stream, TvqCudaMode mode = TvqCudaMode::Auto);

// Exact INT32-only raw dot product for 0-ULP verification against tarkh_fmt.hpp!
void tvq_cuda_matvec_i32(TvqCode code, const uint8_t* packed, const int8_t* cb,
                         int N, int K, const int8_t* x_q, int B, int32_t* y_i32,
                         cudaStream_t stream, TvqCudaMode mode = TvqCudaMode::Auto);

// Grouped MoE expert forward (drop-in parallel of glm_expert_grouped!):
//   grp_ptr[g] -> device pointer to TarkhExpertLayout blob for group g
//   entries [grp_start[g], grp_start[g+1]) read token ent_tok[e] and write row ent_dst[e] of out[E, n_embd].
//   scratch_bytes = tarkh_expert_scratch_bytes(cap_entries, n_ff).
//   Optional `rht_mid_dev`: device-memory TarkhRhtView fused right after SwiGLU clamp before down int8 quant!
size_t tarkh_expert_scratch_bytes(int cap_entries, int n_ff) noexcept;

void tarkh_expert_grouped_cuda(const TarkhExpertLayout& L,
                               const unsigned long long* grp_ptr,
                               const int32_t* grp_start,
                               const int32_t* n_groups,
                               const int32_t* ent_dst,
                               const int32_t* ent_tok,
                               int cap_groups, int cap_entries,
                               const int8_t* x_q, const float* x_scales,
                               void* scratch, float* out,
                               float clamp, cudaStream_t stream,
                               TvqCudaMode mode = TvqCudaMode::Auto,
                               bool x_is_deinterleaved = false,
                               const TarkhRhtView* rht_mid_dev = nullptr);

}  // namespace kurhah::tarkh
