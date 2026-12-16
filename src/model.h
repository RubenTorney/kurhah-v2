// SPDX-License-Identifier: Apache-2.0
// Minimal device tensor descriptor used by DeepSeek-V4.1-Flash-1214 engine.
#pragma once
#include <cstdint>

namespace kurhah {

struct DTensor {
    const void* data = nullptr;
    int type = -1;
    int64_t ne0 = 0, ne1 = 0, ne2 = 1;
};

}  // namespace kurhah
