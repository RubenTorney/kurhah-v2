// Kurhah: the scalar F16C conversions GCC and Clang provide in <immintrin.h> (_cvtsh_ss, _cvtss_sh), which MSVC lacks.
// MSVC only: the same instructions (vcvtph2ps / vcvtps2ph) through the vector intrinsics, so the results are bit-identical.
// Elsewhere this header is empty: the GCC build is unchanged.
#pragma once
#if defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>
static inline float kurhah_cvtsh_ss(unsigned short h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
#define _cvtsh_ss(h) kurhah_cvtsh_ss((unsigned short) (h))
#define _cvtss_sh(f, imm) ((unsigned short) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), (imm)), 0))
#endif
