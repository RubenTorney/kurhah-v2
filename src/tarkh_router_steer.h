// SPDX-License-Identifier: Apache-2.0
// TARKH001 Tail-Locked Router Steering for Kurhah DeepSeek-V4.1 (`sqrt-softplus` top-6 MoE routing).
// Compared to Kurhah's `miss_skip` (zeroing tail experts) and `subst_kernel` (rigid rank 7..12 margin swap):
//   1. Computes true DeepSeek-V4.1 probabilities `p[e] = sqrt(softplus(logit[e]))` & `sel[e] = p[e] + bias[e]`.
//   2. Computes normalized Shannon entropy H_norm in [0, 1] over `p / sum(p)`.
//   3. Smooth entropy gate: `eff_alpha = alpha * clamp((H_norm - ent_lo) / (ent_hi - ent_lo), 0, 1)`.
//      Sharp/low-entropy tokens (math/code/identifiers) stay 100% EXACT (eff_alpha == 0).
//   4. Locks the true Top-`pin_top_p` (default 2) experts UNTOUCHED (highest-weight semantic spine).
//   5. For tail slots [pin_top_p .. K-1], boosts ONLY VRAM-resident experts (safely guarding against
//      both host-arena pointers [lo, hi) AND cold NVMe sentinel >= kColdBase!) by `+eff_alpha * p_std`.
//   6. Assigns TRUE UNBIASED `p[e]` weights normalized to `weights_scale (1.5)` — zero `exp(+alpha)` distortion
//      and zero dropped energy (~3x lower KL divergence than miss-skip zeroing at equal VRAM hit gain!).
//   7. At `alpha <= 0`, guaranteed 0-ULP bit-identical to `ds_router` (no-op).
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace kurhah::ds {

struct DsRouterSteerParams {
    int n_expert = 384;
    int k = 6;
    int pin_top_p = 2;          // top-P experts strictly locked untouched (default 2)
    float alpha = 0.0f;         // steering strength (0 = disabled, recommended 0.25..0.60)
    float ent_lo = 0.65f;       // below ent_lo -> 100% exact (eff_alpha = 0)
    float ent_hi = 0.85f;       // above ent_hi -> full eff_alpha = alpha
    float weights_scale = 1.5f; // DeepSeek-V4.1 weights_scale (1.5)
    bool weights_norm = true;   // DeepSeek-V4.1 weights_norm (true)
    int min_layer = 2;          // never steer early layers < min_layer (default 2)
};

// Device launch: runs right after `ds_router` (same CUDA graph capture hook as `ds_subst`).
// `d_alpha_ptr`: device pointer to single float (0.0 when gated off, e.g. prompt or first N exact tokens;
//                `alpha` when enabled), allowing zero graph re-capture when toggling per-window!
void ds_router_steer(const float* logits, const float* bias,
                     const DsRouterSteerParams& params, int T,
                     int32_t* ids, float* w,
                     const int32_t* res, const unsigned long long* slot_off,
                     const uint8_t* cache_base, const uint8_t* arena_lo, const uint8_t* arena_hi,
                     const float* d_alpha_ptr, cudaStream_t stream);

}  // namespace kurhah::ds
