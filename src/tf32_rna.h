// cvt.rna.tf32.f32 in integer operations (cards below sm_80, where the instruction does not exist). The bits of the result are
// those of the instruction: the mantissa keeps its top 10 bits, a discarded half (0x1000) rounds away from zero, and the carry
// may run into the exponent (the next binade, or inf at the top). Inf is kept; a NaN keeps its top 10 mantissa bits and is not
// quieted, so a NaN whose top mantissa bits are zero becomes inf (as the instruction does). tools/tf32_rna_check.cu compares
// it with the instruction on every bit pattern class.
#pragma once
#include <cstdint>

#include <cuda_runtime.h>

namespace kurhah {
__host__ __device__ __forceinline__ uint32_t tf32_rna_bits(uint32_t u) {
    if ((u & 0x7f800000u) == 0x7f800000u) return u & 0xffffe000u;
    return (u + 0x1000u) & 0xffffe000u;
}
}  // namespace kurhah
