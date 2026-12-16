// DeepSeek-V4.1 window glue kernels: Kurhah's own, small, data movement and elementwise pieces the engine (ds_window,
// ds_prefill) needs between the reference-exact kernels of ds_*.h. No reduction lives here except the combine's fma chain,
// which is the reference's moe_weighted_reduction_f32 (ds_router.h DsCombine::Fused), copied from kurhah::combine_cpu.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace kurhah::ds {

void wait_init(uint32_t* err, unsigned long long limit_ns);   // bounded host waits of ds_combine_cpu (wait_bound.cuh)

// [T][G * L] -> [G][T][L]: the attention output's groups made contiguous columns (the grouped output projection runs one
// MMVQ per group over T columns).
void ds_group_split(const float* src, float* dst, int G, int T, int L, cudaStream_t s);
// [G][T][R] -> [T][G * R]: the group products back into one row per token (ggml's cont_2d of the permuted wo_a output).
void ds_group_merge(const float* src, float* dst, int G, int T, int R, cudaStream_t s);

// out = silu(min(gate, limit)) * clamp(up, -limit, limit), the form llama.cpp's CUDA backend computes (fast-math silu:
// __fdividef(g, 1 + __expf(-g))), as the routed experts' SwiGLU (glm_experts.cu SwigluExp::Llama). out may alias gate.
void ds_swiglu_clamp(const float* gate, const float* up, float* out, int n, int rows, float limit, cudaStream_t s);

// moe combine with the host's rows: out[t] = (((p0 * w0) fma p1 w1) ... fma p5 w5) + shared[t], the part of an entry listed
// by cpu_list read from `rows` (after the host raised *flag to `value`) instead of `parts`. K = 6, n_embd % 4 == 0,
// 16-byte aligned rows. Same kernel as kurhah::combine_cpu (kernels.cu) for K = 6.
// nc_dev (optional): the layer's CPU count in device memory (plan_split's copy); when 0 the mapped list is not read.
// skip_mask (optional, miss skip): one word per row, bit e set = entry e's part is zero (never read).
void ds_combine_cpu(const uint32_t* flag, uint32_t value, const int32_t* cpu_list, const float* rows, const float* parts,
                    const float* weights, const float* shared, float* output, int64_t n_embd, int n_tok, cudaStream_t s,
                    const int32_t* nc_dev = nullptr, const uint32_t* skip_mask = nullptr);
// out[t*k+e] = w[t*k+e] x (row sum / sum of the entries not in skip[t]), 0 for a skipped entry (miss skip, renormalized).
void ds_renorm_skipped(const float* w, const uint32_t* skip, int n_rows, int k, float* out, cudaStream_t s);

// Resident substitution of the routed slots 4..6 (NOT exact; ds_win_ops.cu subst_kernel): ids / w rewritten in place for T rows
// of K = 6. logits [T][NE] (the router's logits), bias [NE], res / slot_off / cache_base / lo / hi as plan_split's (a routed
// expert is in the arena when cache_base + slot_off[res[e]] lies in [lo, hi)), delta: device float of this layer.
void ds_subst(const float* logits, const float* bias, int NE, int T, int32_t* ids, float* w, const int32_t* res,
              const unsigned long long* slot_off, const uint8_t* cache_base, const uint8_t* lo, const uint8_t* hi,
              const float* delta, float fw, bool renorm, cudaStream_t s);
// The CPU lane's doorbell: x (n floats), ids / w (k) into mapped memory, then *seq = value (the layer + 1). With nc_dev the
// payload is copied only when *nc_dev > 0 (serve_cpu skips a layer whose mapped count is 0).
void ds_doorbell(const float* x, const int32_t* ids, const float* w, int64_t n, int64_t k, float* x_out, int32_t* ids_out,
                 float* w_out, uint32_t* seq, uint32_t value, const int32_t* nc_dev, cudaStream_t s);

// The doorbell of the non-light handshake: x (n floats), ids / w (k <= 1024) to mapped memory, a system-scope fence, then the
// mapped sequence word is read and written back incremented by one (the host counts the rings).
void ds_doorbell_publish(const float* x, const int32_t* ids, const float* w, int64_t n, int64_t k, float* x_out, int32_t* ids_out,
                         float* w_out, uint32_t* seq, cudaStream_t s);
// dst[0, n) = src[0, n): n int32 from mapped host memory (volatile reads) to device memory
void ds_copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, cudaStream_t s);
// The routing trace of one layer (DsWindow with trace_routing; off by default, one extra launch per layer only when on).
// For each routed entry i < n_entries: out_cls[i] = tcls[i] (plan_split's class byte: 0 VRAM hit, 1 CPU lane, 2 fetched;
// bits 2-3 flags), out_w[i] = w[i] (the normalized router weight), and for the entries the GPU computed (class & 3 != 1)
// out_norm[i] = the L2 norm of parts[i * n_embd ..] (the expert's output before the weighted sum). The CPU lane's norms are
// written by the host (DsWindow::serve_cpu). out_* are mapped host memory; nothing else is written.
void ds_trace_entries(const uint8_t* tcls, const float* w, const float* parts, int64_t n_embd, int n_entries, uint8_t* out_cls,
                      float* out_w, float* out_norm, cudaStream_t s);
// out[r] = the L2 norm of rows[r * n_embd ..], r < n_rows (device memory; the prefill's routing trace)
void ds_row_norms(const float* rows, int64_t n_embd, int n_rows, float* out, cudaStream_t s);
// y = n_rows x n_cols fp32 as ggml q8_1 blocks of 32 (the layout the grouped expert kernels read: half2 ds {d, sum}, int8 qs[32]);
// n_cols % 32 == 0. The scale and the sum are clamped to the finite fp16 range.
void ds_quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, cudaStream_t s);

// dst[i] = src[idx[i]] for rows of `width` floats (the truncated decoder prefill's row selection)
void ds_gather_rows(const float* src, const int32_t* idx, float* dst, int n_rows, int width, cudaStream_t s);
// dst[i] = first + i
void ds_iota(int32_t* dst, int n, int32_t first, cudaStream_t s);

}  // namespace kurhah::ds
