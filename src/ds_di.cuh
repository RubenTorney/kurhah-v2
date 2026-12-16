// Device helpers of DeepInfer mode (ds_di.h): FP4 E2M1, E4M3 and UE8M0 quantize / dequantize. Shared by ds_attn.cu
// (compressor write) and ds_di_cache.cu (window write, gathers, index Q). Compiled without fast-math.
#pragma once
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "ds_di.h"

namespace kurhah::ds {

// row sizes (ds_di.h) for device code
__device__ __forceinline__ int comp_row_bytes_dev(int D) { return D / 2 + D / 16 + kDiIdxRowBytes; }
__device__ __forceinline__ int win_row_bytes_dev(int D) { return D + D / 32; }

// E2M1 magnitudes of codes 0..7 (value = (-1)^sign * v[code & 7]).
__device__ __forceinline__ float e2m1_mag(int code) {
    const float v[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return v[code];
}
// round to nearest E2M1, ties to the even code (midpoints 0.25 0.75 1.25 1.75 2.5 3.5 5; saturating at 6)
__device__ __forceinline__ uint8_t e2m1_encode(float x) {
    const float m[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    const float a = fabsf(x);
    int k = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        if (a > m[i]) { k = i + 1; continue; }
        if (a == m[i]) k = (i % 2 == 0) ? i : i + 1;   // tie: the even code
        break;
    }
    return (uint8_t) ((signbit(x) ? 8 : 0) | k);
}
__device__ __forceinline__ float e2m1_decode(uint8_t nib) {
    const float v = e2m1_mag(nib & 7);
    return (nib & 8) ? -v : v;
}
// E4M3 (saturating, RNE) encode, exact decode.
__device__ __forceinline__ uint8_t e4m3_encode(float x) { return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ float e4m3_decode(uint8_t b) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) b, __NV_E4M3)));
}
// UE8M0 exponent e of the power of two 2^e >= ratio (ratio >= 0): e = ceil(log2(ratio)), exact through frexpf.
__device__ __forceinline__ int ue8m0_exp_ceil(float ratio) {
    int ex = 0;
    const float m = frexpf(ratio, &ex);   // ratio = m * 2^ex, m in [0.5, 1)
    const int e = (m == 0.5f) ? ex - 1 : ex;
    return max(-127, min(127, e));
}
// E4M3 scale of a block of E2M1 values (V41_FP4 main format): amax / 6 clamped to [2^-9 * 6, 448], RNE to E4M3.
__device__ __forceinline__ float e4m3_scale_fp4(float amax) {
    const float a = fmaxf(amax, 0.001953125f * 6.0f);
    const float sf = fminf(a * (1.0f / 6.0f), 448.0f);
    return e4m3_decode(e4m3_encode(sf));
}
__device__ __forceinline__ uint8_t ue8m0_byte(int e) { return (uint8_t) (e + 127); }
__device__ __forceinline__ float ue8m0_value(uint8_t b) { return ldexpf(1.0f, (int) b - 127); }

// Compressed row of head dim D (ds_di.h layout): value i of the main part = E2M1 nibble (i even: low, odd: high) times the
// E4M3 scale of its 16-group at byte D/2 + i/16; the index key starts at D/2 + D/16: 64 nibble bytes, then 4 UE8M0 bytes.
__device__ __forceinline__ float comp_main_value(const uint8_t* row, int i, int D) {
    const uint8_t b = row[i >> 1];
    const uint8_t nib = (i & 1) ? (uint8_t) (b >> 4) : (uint8_t) (b & 15);
    return e2m1_decode(nib) * e4m3_decode(row[D / 2 + i / 16]);
}
__device__ __forceinline__ float ik_value(const uint8_t* ik, int i) {
    const uint8_t b = ik[i >> 1];
    const uint8_t nib = (i & 1) ? (uint8_t) (b >> 4) : (uint8_t) (b & 15);
    return e2m1_decode(nib) * ue8m0_value(ik[64 + i / 32]);
}

}  // namespace kurhah::ds
