// DeepInfer mode, cache kernels (ds_di.h). Quantize on write, dequantize on read:
//   window_pack_kernel:   the current rows (F16 in cur) become E4M3 + UE8M0/32 bytes in the ring; cur is replaced by their
//                         dequantized values, so the attention of the same call reads what the ring will hold.
//   ring_decode_kernel:   the ring's bytes -> F16 slots (exact: E4M3 x 2^k), read by the attention kernels.
//   gather_comp_kernel:   the selected compressed rows (main part: E2M1 x E4M3/16) -> F16 rows, read by the attention.
//   iq_quant_kernel:      index queries -> E2M1 x UE8M0/32, dequantized in place (the FP4 products are then exact in F32).
// The compressed rows' writes (E2M1 + E4M3/16 main, E2M1 + UE8M0/32 index key) are in compress_kernel (ds_attn.cu),
// and the index key is read in idx_score_kernel; both use ds_di.cuh.
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

#include "ds_attn.h"
#include "ds_di.cuh"
#include "ds_di.h"

namespace kurhah::ds {

// one block per window row, one thread per 32-value group (D / 32 threads)
template <int D>
__global__ void __launch_bounds__(D / 32) window_pack_kernel(__half* cur, uint8_t* ring, bool write_ring, bool inplace,
                                                             const int32_t* __restrict__ d_pos0, int n_rows) {
    const int t = blockIdx.x, g = threadIdx.x;
    if (!inplace && n_rows - 1 - t >= kRing) return;   // the ring commit's rule (ring_commit)
    __half* c = cur + (size_t)t * D + 32 * g;
    float v[32];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = __half2float(c[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const int e = ue8m0_exp_ceil(amax / 448.0f);   // E4M3 max
    const float sf = ldexpf(1.0f, e);
    uint8_t codes[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        codes[i] = e4m3_encode(v[i] / sf);
        if (inplace) c[i] = __float2half(e4m3_decode(codes[i]) * sf);
    }
    if (write_ring) {
        const int pos = *d_pos0 + t;
        uint8_t* slot = ring + (size_t)(pos & (kRing - 1)) * win_row_bytes_dev(D);
#pragma unroll
        for (int i = 0; i < 32; ++i) slot[32 * g + i] = codes[i];
        slot[D + g] = ue8m0_byte(e);
    }
}

// one block per ring slot, D threads
template <int D>
__global__ void __launch_bounds__(D) ring_decode_kernel(const uint8_t* __restrict__ ring, __half* __restrict__ dec) {
    const uint8_t* slot = ring + (size_t)blockIdx.x * win_row_bytes_dev(D);
    const int c = threadIdx.x;
    dec[(size_t)blockIdx.x * D + c] = __float2half(e4m3_decode(slot[c]) * ue8m0_value(slot[D + c / 32]));
}

// one block per (row t, selected slot j), D threads: row ids topk[t * top_k + j] (outside [0, cap): zeros)
template <int D>
__global__ void __launch_bounds__(D) gather_comp_kernel(const uint8_t* __restrict__ rows, const int32_t* __restrict__ topk,
                                                        int top_k, int cap, __half* __restrict__ dec) {
    const size_t k = (size_t)blockIdx.x;   // t * top_k + j
    const int id = topk[k];
    const int c = threadIdx.x;
    float v = 0.f;
    if (id >= 0 && id < cap) {
        const uint8_t* row = rows + (size_t)id * comp_row_bytes_dev(D);
        v = comp_main_value(row, c, D);
    }
    dec[k * D + c] = __float2half(v);
}

// one block per (row, index head), 4 threads (one per 32-value group)
__global__ void __launch_bounds__(kDiIdx / 32) iq_quant_kernel(float* __restrict__ iq) {
    float* x = iq + (size_t)blockIdx.x * kDiIdx + 32 * threadIdx.x;
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    const int e = ue8m0_exp_ceil(amax / 6.0f);   // E2M1 max
    const float sf = ldexpf(1.0f, e);
#pragma unroll
    for (int i = 0; i < 32; ++i) x[i] = e2m1_decode(e2m1_encode(x[i] / sf)) * sf;
}

void di_window_pack(const Geom& g, uint16_t* cur, uint8_t* ring, bool write_ring, bool inplace, const int32_t* d_pos0,
                    int n_rows, cudaStream_t s) {
    if (g.head_dim == 512) window_pack_kernel<512><<<n_rows, 16, 0, s>>>(reinterpret_cast<__half*>(cur), ring, write_ring, inplace, d_pos0, n_rows);
    else if (g.head_dim == 64) window_pack_kernel<64><<<n_rows, 2, 0, s>>>(reinterpret_cast<__half*>(cur), ring, write_ring, inplace, d_pos0, n_rows);
    else throw std::runtime_error("di_window_pack: head_dim must be 512 or 64");
}

void di_decode_ring(const Geom& g, const uint8_t* ring, uint16_t* dec, cudaStream_t s) {
    if (g.head_dim == 512) ring_decode_kernel<512><<<kRing, 512, 0, s>>>(ring, reinterpret_cast<__half*>(dec));
    else ring_decode_kernel<64><<<kRing, 64, 0, s>>>(ring, reinterpret_cast<__half*>(dec));
}

void di_gather_comp(const Geom& g, const uint8_t* rows, int cap, const int32_t* topk, int n_rows, uint16_t* dec, cudaStream_t s) {
    const int blocks = n_rows * g.top_k;
    if (g.head_dim == 512) gather_comp_kernel<512><<<blocks, 512, 0, s>>>(rows, topk, g.top_k, cap, reinterpret_cast<__half*>(dec));
    else gather_comp_kernel<64><<<blocks, 64, 0, s>>>(rows, topk, g.top_k, cap, reinterpret_cast<__half*>(dec));
}

void di_quant_iq(float* iq, int n_rows, int n_idx_heads, cudaStream_t s) {
    iq_quant_kernel<<<n_rows * n_idx_heads, kDiIdx / 32, 0, s>>>(iq);
}

}  // namespace kurhah::ds
