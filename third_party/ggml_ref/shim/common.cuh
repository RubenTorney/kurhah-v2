// Kurhah shim replacing llama.cpp's ggml-cuda/common.cuh for the vendored vecdotq.cuh (see ../README.md). Only the helpers
// the vendored block dot products use are here, with the reference expressions: ggml_cuda_dp4a (the CUDA branch is __dp4a),
// ggml_cuda_e8m0_to_fp32 and ggml_cuda_ue4m3_to_fp32 (MXFP4 / NVFP4 helpers; the FP8 intrinsic branch of ue4m3 is not
// compiled here, the software branch is the reference's). The warp reductions and the fastdiv helpers of common.cuh are
// not needed by the vendored file and are not copied. Copyright (c) 2023-2026 The ggml authors (MIT, ../LICENSE).
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstring>
#include <math.h>

#define WARP_SIZE 32
#define GGML_CUDA_CC_AMPERE 800

// common.cuh feature switches read by vecdotq.cuh (the device pass only): on sm_86 the fp16 path of the q4_1 / q5_1 /
// q8_1 scale products (__hmul2) is taken, which changes the rounding; they must match the reference build.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
#define FP16_AVAILABLE
#endif
#if defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610
#define FAST_FP16_AVAILABLE
#endif

// common.cuh includes ggml-common.h (block structs and tables) with the CUDA declaration and implementation switches
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "../ggml-common.h"

// common.cuh ggml_cuda_dp4a, CUDA branch
static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
    return __dp4a(a, b, c);
}

// common.cuh ggml_cuda_e8m0_to_fp32, the branch without the CUDA 12.8 bf16 intrinsic (the same value: 2^(x - 127), with
// x = 0 as 2^-127 in both branches of the reference)
static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
    uint32_t bits;
    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
}

// common.cuh ggml_cuda_ue4m3_to_fp32, software branch (the FP8 intrinsic branch is not used: NVFP4 is outside this copy's use)
static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || (x == 0x7F && x != 0xFF)) { // Convert NaN to 0.0f
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = ldexpf((float) man, -9);
    } else {
        raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return static_cast<float>(raw / 2);
}
