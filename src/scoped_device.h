// SPDX-License-Identifier: Apache-2.0
// RAII CUDA device context guard for multi-GPU layer-split (2x RTX 3090).
#pragma once
#include <cuda_runtime.h>

namespace kurhah {

struct ScopedDevice {
    int prev = 0;
    bool switched = false;
    explicit ScopedDevice(int dev) noexcept {
        if (dev >= 0) {
            if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
                if (cudaSetDevice(dev) == cudaSuccess) switched = true;
            }
        }
    }
    ~ScopedDevice() {
        if (switched) cudaSetDevice(prev);
    }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
};

}  // namespace kurhah
