// DeepInfer mode ("DI caches", opt-in, NON-EXACT, off by default): DeepInfer's KV-cache formats and arithmetic for the
// DeepSeek V4.1 engine, behind one switch: KURHAH_DS_DEEPINFER_CACHES=1. Every DI branch is guarded by Geom::di or
// DsHcParams::di; with the switch off no DI code runs and the exact path is unchanged bit for bit.
//
// Formats (DeepInfer, deepinfer/model_executor/layers/tilelang_ops/cache_common.py):
//   window (SWA) K/V, V41_FORMAT (:109-118):        E4M3 x 512 + UE8M0 per 32 values            528 B per token
//   compressed main KV, V41_FP4_FORMAT (:119-128):  E2M1 x 512 + E4M3 scale per 16 values       288 B per row
//   index key, FP4_INDEX_KV_FORMAT (:129-137):      E2M1 x 128 + UE8M0 per 32 values              68 B per row
// Per-row byte layout (Kurhah): main row = [256 B nibbles (value 2i low nibble, 2i+1 high) | 32 scale bytes], then the
// index key = [64 B nibbles | 4 scale bytes] (DeepInfer's block-wide sections are per-token here: same byte count).
//
// Rounding (the external quant package tile_kernels is not in the DeepInfer clone): E2M1 round-to-nearest-even, E4M3
// saturating RNE; UE8M0 scale = 2^ceil(log2(amax / fp_max)) (DeepInfer's round_sf=True), main E4M3 scale = amax/6
// clamped to [2^-9 * 6, 448] (cache_common.py:339-345, the reference that is in the clone).
//
// Arithmetic (DeepInfer index_attn.py:85-87, :299-325): index Q and K are FP4 (quantized from F32 / F16 values, dequantized
// to F32 for the dot products: the FP4 x FP4 products and their F32 sums are exact here); index weights and the psum
// logits are BF16 (rounded). Hadamard: DeepInfer's v4 modules pass no hadamard_args (index_attn.py:146,167), so none here.
// mHC prenorm (mhc_ops.py:16-17,102-114): TF32 operands (round to nearest), F32 accumulation, 16 split-K partials
// summed in ascending split order; the RMS factor from the same residual is applied after the sum (epilogue).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace kurhah::ds {

// The one switch: KURHAH_DS_DEEPINFER_CACHES=1 (read once).
inline bool di_caches_env() {
    static const bool on = [] {
        const char* e = std::getenv("KURHAH_DS_DEEPINFER_CACHES");
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

constexpr int kDiIdx = 128;                                   // index key length (kIdxDim)
constexpr int kDiSplitK = 16;                                 // mHC prenorm split-K partials (N_SPLITS_CUDA)
constexpr int kDiIdxRowBytes = kDiIdx / 2 + kDiIdx / 32;      // 68
// bytes of one compressed row of head dim D: main (D/2 nibbles + D/16 E4M3 scales) + index key (68)
constexpr int di_comp_row_bytes(int D) { return D / 2 + D / 16 + kDiIdxRowBytes; }
// bytes of one window token of head dim D: D E4M3 + D/32 UE8M0
constexpr int di_win_row_bytes(int D) { return D + D / 32; }


static_assert(di_comp_row_bytes(512) == 288 + 68, "DI compressed row: 288 B main KV + 68 B index key at head_dim 512");
static_assert(di_win_row_bytes(512) == 528, "DI window token: 512 E4M3 + 16 UE8M0 at head_dim 512");

}  // namespace kurhah::ds
