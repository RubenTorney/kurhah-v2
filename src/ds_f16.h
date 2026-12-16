// DeepSeek-V4.1: IEEE binary16 bits -> float, exact (Kurhah's own; the conversion is defined by IEEE 754-2008, there is no
// rounding: all 65,536 inputs map to a float exactly, subnormals, infinities and NaN payloads included).
#pragma once
#include <cstdint>
#include <cstring>

namespace kurhah::ds {

inline float f32_from_f16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t out;
    if (ex == 0) {
        if (man == 0) {
            out = sign;   // signed zero
        } else {
            // subnormal: value = man * 2^-24; normalise so that the leading 1 reaches bit 10
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++s; }
            out = sign | ((uint32_t) (113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);   // infinity / NaN, payload kept
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

}  // namespace kurhah::ds
