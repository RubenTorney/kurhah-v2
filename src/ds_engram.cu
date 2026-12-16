// DeepSeek-V4.1 Engram GPU half (see ds_engram.h). Compiled with -use_fast_math as the reference ggml-cuda.
// The op sequence is llama.cpp PR #30817 b72050d deepseek41.cpp build_engram; elementwise ops transcribed from tree
// 1cbfdd014 ggml-cuda (unary.cu op_abs / op_neg / op_step / op_sqrt / op_sigmoid, clamp.cu op_clamp, scale.cu,
// binbcast.cu op_mul / op_add), MIT, Copyright (c) 2023-2026 The ggml authors. Each of them is its own kernel in the
// reference, so every intermediate is rounded to fp32 (the transcription spells __fmul_rn / __fadd_rn).
#include "ds_engram.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>


#include "ds_hc.h"
#include "ds_mmvq.h"
#include "ds_mmvq_mc.h"
#include "ds_nat.h"
#include "ds_ops.h"

namespace kurhah::ds {

namespace {

__device__ __forceinline__ float op_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float op_scale(float x, float scale, float bias) { return scale * x + bias; }
__device__ __forceinline__ float op_clamp(float x, float mn, float mx) { return fminf(fmaxf(x, mn), mx); }
__device__ __forceinline__ float op_step(float x) { return x > 0.0f; }

// key = ggml_cont(view(kv, n_embd, hc, nt, offset 0)): key_c[t][h][c] = kv[t][h n_embd + c]
__global__ void __launch_bounds__(256) key_cont_kernel(const float* __restrict__ kv, float* __restrict__ key, int n_embd, int n_rows) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    const int64_t per = (int64_t)kHc * n_embd;
    if (i >= per * n_rows) return;
    const int64_t t = i / per, r = i % per;
    key[i] = kv[t * (kHc + 1) * n_embd + r];
}

// ggml_mul(prod, engram_gate): gate [hc][n_embd] broadcast over tokens
__global__ void __launch_bounds__(256) mul_gate_kernel(float* __restrict__ p, const float* __restrict__ gate, int n_embd, int n_rows) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    const int64_t per = (int64_t)kHc * n_embd;
    if (i >= per * n_rows) return;
    p[i] = __fmul_rn(p[i], gate[i % per]);
}

// dot = scale(sum, 1/sqrt(n_embd)); gate = sigmoid(sqrt(clamp(abs(dot), 1e-6, inf)) * scale_bias(step(neg(dot)), -2, 1))
__global__ void gate_kernel(const float* __restrict__ sum, int n, float inv_sqrt, float* __restrict__ gate, float* dbg_dot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float dot = op_scale(sum[i], inv_sqrt, 0.0f);
    if (dbg_dot) dbg_dot[i] = dot;
    const float mag = sqrtf(op_clamp(fabsf(dot), 1e-6f, INFINITY));
    const float sign = op_scale(op_step(-dot), -2.0f, 1.0f);
    gate[i] = op_sigmoid(__fmul_rn(mag, sign));
}

// R[t][h][c] = add(R, mul(repeat(value), gate)): value = kv[t][4 n_embd + c]
__global__ void __launch_bounds__(256) out_kernel(float* __restrict__ R, const float* __restrict__ kv, const float* __restrict__ gate,
                                                  int n_embd, int n_rows) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    const int64_t per = (int64_t)kHc * n_embd;
    if (i >= per * n_rows) return;
    const int64_t t = i / per, r = i % per, h = r / n_embd, c = r % n_embd;
    const float v = kv[t * (kHc + 1) * n_embd + (int64_t)kHc * n_embd + c];
    R[i] = __fadd_rn(R[i], __fmul_rn(v, gate[t * kHc + h]));
}

inline std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t(255); }
inline unsigned blocks(int64_t n, int bs) { return (unsigned)((n + bs - 1) / bs); }

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

std::size_t ds_engram_scratch_bytes(int n_embd, int n_in, int n_rows) {
    const std::size_t per = (std::size_t)kHc * n_embd * 4 * n_rows;
    // the q8_1 scratch: the padded Q6_K layout or the Q5_K one (ds_nat), whichever is larger
    const std::size_t q8 = std::max(ds_q8_1_bytes(n_in, n_rows), ds_nat_q8_1_bytes(n_in, n_rows));
    return align256(q8) + align256((std::size_t)(kHc + 1) * n_embd * 4 * n_rows) +
           3 * align256(per) + 2 * align256((std::size_t)kHc * n_rows * 4);
}

void engram_tail(float* R, const float* kv, const DsEngramLayerW& w, int n_embd, int n_rows, float eps, float* rmsx, float* key, float* prod,
                 float* sum, float* gate, cudaStream_t s, float* dbg_dot, float* dbg_gate);

// FAST prompt path: the Engram update of n_rows rows (any count) from kv rows computed elsewhere (an FP16 GEMM); scratch:
// ds_engram_scratch_bytes(n_embd, 256, n_rows)
void ds_engram_apply_kv(float* R, const float* kv, const DsEngramLayerW& w, int n_embd, int n_rows, float eps, void* scratch, cudaStream_t s) {
    char* p = static_cast<char*>(scratch);
    const std::size_t per = (std::size_t)kHc * n_embd * 4 * n_rows;
    float* rmsx = reinterpret_cast<float*>(p);
    p += align256(per);
    float* key = reinterpret_cast<float*>(p);
    p += align256(per);
    float* prod = reinterpret_cast<float*>(p);
    p += align256(per);
    float* sum = reinterpret_cast<float*>(p);
    p += align256((std::size_t)kHc * n_rows * 4);
    float* gate = reinterpret_cast<float*>(p);
    engram_tail(R, kv, w, n_embd, n_rows, eps, rmsx, key, prod, sum, gate, s, nullptr, nullptr);
}

void ds_engram_apply(float* R, const float* rows_f32, const DsEngramLayerW& w, int n_embd, int n_in, int n_rows, float eps, void* scratch,
                     cudaStream_t s, float* dbg_kv, float* dbg_dot, float* dbg_gate, bool multicol) {
    if (n_rows < 1 || n_rows > kMaxCols || n_in % 256 != 0 || n_embd % 256 != 0) throw std::runtime_error("ds_engram_apply: bad shape");
    char* p = static_cast<char*>(scratch);
    const std::size_t per = (std::size_t)kHc * n_embd * 4 * n_rows;
    void* q8 = p;
    p += align256(std::max(ds_q8_1_bytes(n_in, n_rows), ds_nat_q8_1_bytes(n_in, n_rows)));
    float* kv = reinterpret_cast<float*>(p);
    p += align256((std::size_t)(kHc + 1) * n_embd * 4 * n_rows);
    float* rmsx = reinterpret_cast<float*>(p);
    p += align256(per);
    float* key = reinterpret_cast<float*>(p);
    p += align256(per);
    float* prod = reinterpret_cast<float*>(p);
    p += align256(per);
    float* sum = reinterpret_cast<float*>(p);
    p += align256((std::size_t)kHc * n_rows * 4);
    float* gate = reinterpret_cast<float*>(p);

    const int n_out = (kHc + 1) * n_embd;
    if (w.kv_type == 13 || w.kv_type == 8) {   // GSQ engram_wkv (Q5_K) or Maya-XS engram_kv (Q8_0): the q8_1 of ds_nat, the prompt path (every column as the one-token product)
        // ds_nat_quantize_q8_1 takes at most 8 columns per call here: the columns are contiguous in q8, so quantize in blocks
        const std::size_t col_q8 = ds_nat_q8_1_bytes(n_in, 1);
        for (int c0 = 0; c0 < n_rows; c0 += 8) {
            const int nc = std::min(8, n_rows - c0);
            ds_nat_quantize_q8_1(rows_f32 + (std::size_t)c0 * n_in, static_cast<char*>(q8) + (std::size_t)c0 * col_q8, n_in, nc, s);
        }
        if (n_rows == 1) ds_nat_mmvq(w.kv_type, w.kv, q8, kv, n_in, n_out, 1, s);
        else ds_nat_mmvq_wide(w.kv_type, w.kv, q8, kv, n_in, n_out, n_rows, s);
    } else if (w.kv_type != 14) {
        throw std::runtime_error("ds_engram_apply: engram_kv must be Q6_K, Q5_K or Q8_0");
    } else if (multicol) ds_q6k_f32_mc(w.kv, rows_f32, q8, kv, n_in, n_out, n_rows, s);   // build_lora_mm(engram_kv, rows)
    else ds_q6k_f32(w.kv, rows_f32, q8, kv, n_in, n_out, n_rows, s);
    check("ds_engram_apply kv");
    if (dbg_kv) cudaMemcpyAsync(dbg_kv, kv, (size_t)n_out * n_rows * 4, cudaMemcpyDeviceToDevice, s);
    engram_tail(R, kv, w, n_embd, n_rows, eps, rmsx, key, prod, sum, gate, s, dbg_dot, dbg_gate);
}

// the part of ds_engram_apply after the kv projection, on given kv rows [n_rows][(kHc + 1) n_embd]
void engram_tail(float* R, const float* kv, const DsEngramLayerW& w, int n_embd, int n_rows, float eps, float* rmsx, float* key, float* prod,
                 float* sum, float* gate, cudaStream_t s, float* dbg_dot, float* dbg_gate) {
    const int64_t n_el = (int64_t)kHc * n_embd * n_rows;
    key_cont_kernel<<<blocks(n_el, 256), 256, 0, s>>>(kv, key, n_embd, n_rows);
    ds_rms_norm(R, rmsx, n_embd, kHc * n_rows, eps, nullptr, 0, s);          // ggml_rms_norm(x)
    ds_rms_norm(key, prod, n_embd, kHc * n_rows, eps, rmsx, n_embd, s);      // ggml_mul(rms(x), rms(key)): RMS_NORM(key)+MUL fused
    mul_gate_kernel<<<blocks(n_el, 256), 256, 0, s>>>(prod, w.gate, n_embd, n_rows);   // ggml_mul(.., egate)
    ds_sum_rows(prod, sum, n_embd, kHc * n_rows, s);                         // ggml_sum_rows
    const float inv_sqrt = 1.0f / sqrtf((float)n_embd);                      // host float, as the graph builder computes it
    gate_kernel<<<blocks((int64_t)kHc * n_rows, 64), 64, 0, s>>>(sum, kHc * n_rows, inv_sqrt, gate, dbg_dot);
    if (dbg_gate) cudaMemcpyAsync(dbg_gate, gate, (size_t)kHc * n_rows * 4, cudaMemcpyDeviceToDevice, s);
    out_kernel<<<blocks(n_el, 256), 256, 0, s>>>(R, kv, gate, n_embd, n_rows);
    check("ds_engram_apply");
}

namespace {
// The host writes an Engram table's rows into mapped memory while the graph runs; this kernel holds the stream until the
// host's flag reaches `value` (the combine kernels' protocol, ds_win_ops.cu combine_cpu_kernel).
__global__ void engram_wait_kernel(const volatile uint32_t* flag, uint32_t value) {
    if (threadIdx.x == 0) {
        while (*flag < value) __nanosleep(200);
        __threadfence_system();
    }
}
}  // namespace

void ds_engram_wait(const uint32_t* flag, uint32_t value, cudaStream_t s) {
    engram_wait_kernel<<<1, 32, 0, s>>>((const volatile uint32_t*)flag, value);
    check("ds_engram_wait");
}

}  // namespace kurhah::ds
