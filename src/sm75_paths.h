// Turing (sm_75) paths. cp.async, mma.sync with .s8 operands and cvt.rna.tf32 are sm_80+ instructions: on a card below
// sm_80 the host launches the fallback of each unit (a plain copy, the bitwise-equal window kernel, the scalar row kernel,
// the integer tf32 rounding). KURHAH_FORCE_SM75_PATHS=1 selects the same fallbacks on any card: the tests run them on the
// sm_86 cards that are present. One device per process: the answer is read once.
#pragma once
#include <cuda_runtime.h>

#include <cstdlib>

#include "cc_emulate.h"

namespace kurhah {
inline bool sm75_paths() {
    static const bool on = [] {
        const char* e = std::getenv("KURHAH_FORCE_SM75_PATHS");
        if (e != nullptr && std::atoi(e) != 0) return true;
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return kurhah::cc_major_of(major) < 8;   // KURHAH_EMULATE_CC
    }();
    return on;
}
}  // namespace kurhah
