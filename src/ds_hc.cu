// BATCH INVARIANCE (architecture rule, docs/INVARIANCE-BATCH.fr.md): a kernel that processes T rows (T = 1..8, the speculative
// window) must give, for every row, exactly the bits it gives on that row alone (T = 1). The per-row reduction order is fixed and
// independent of T: no split-K whose slice count or order depends on T, no float atomics, no block / warp count or tile chosen from
// T that changes a row's reduction tree, no cuBLAS/CUTLASS algorithm selection, no fused/unfused switch between T = 1 and T > 1.
// T may only change how many independent accumulators run side by side. Exempt: prefill fast paths and Turbo-only code (marked
// "NOT exact"). Any change to this file: run tools/gpu_run.sh build/kurhah-batch-invariance-check (every kernel x type x T = 1..8).
// DeepSeek-V4.1 mHC kernels (see ds_hc.h). Compiled with -use_fast_math as the reference ggml-cuda. Transcribed from
// llama.cpp tree 1cbfdd014 (PR #30817 b72050d + unsloth#292), MIT, Copyright (c) 2023-2026 The ggml authors:
// ggml-cuda/dsv4-hc.cu (dsv4_hc_comb_f32, dsv4_hc_pre_f32<false>, dsv4_hc_post_f32<true>, dsv4_hc_comb_norm_cols/rows),
// ggml-cuda/unary.cu (op_sigmoid), ggml-cuda/scale.cu (scale * x + bias), ggml-cuda/binbcast.cu (op_mul, op_add);
// the op sequence is deepseek4.cpp build_hc_mixes / build_hc_pre / build_hc_post / build_hc_mean.
#include "ds_hc.h"

#include <cuda_fp16.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

#include "ds_ops.h"

namespace kurhah::ds {

namespace {

// unary.cu op_sigmoid (fast math: expf -> __expf, x / y -> __fdividef)
__device__ __forceinline__ float op_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
// scale.cu: dst = scale * x + bias (contracted to one FMA)
__device__ __forceinline__ float op_scale(float x, float scale, float bias) { return scale * x + bias; }

// dsv4-hc.cu dsv4_hc_comb_norm_cols / _rows
__device__ void comb_norm_cols(float* comb, float eps) {
    for (int idst = 0; idst < kHc; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < kHc; ++isrc) sum += comb[idst + kHc * isrc];
        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < kHc; ++isrc) comb[idst + kHc * isrc] *= inv_sum;
    }
}
__device__ void comb_norm_rows(float* comb, float eps) {
    for (int isrc = 0; isrc < kHc; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < kHc; ++idst) sum += comb[idst + kHc * isrc];
        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < kHc; ++idst) comb[idst + kHc * isrc] *= inv_sum;
    }
}

// One thread per token. pre / post: the graph's separate mul, add, sigmoid, scale(_bias) kernels (each rounded);
// comb: dsv4_hc_comb_f32 verbatim (mixes[(8 + idx)] * scale[2] + base[8 + idx] in one expression, as there).
__global__ void hc_coef_kernel(const float* __restrict__ mixes, const float* __restrict__ scale, const float* __restrict__ base,
                               int n_tokens, float eps, int n_iter, float* __restrict__ pre, float* __restrict__ post,
                               float* __restrict__ dst) {
    const int it = blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= n_tokens) return;
    const float* m = mixes + (size_t)it * kHcMix;
    if (pre) {
        for (int h = 0; h < kHc; ++h) {
            const float a = __fadd_rn(__fmul_rn(m[h], scale[0]), base[h]);   // ggml_mul, ggml_add (dsv4_hc_affine)
            pre[it * kHc + h] = op_scale(op_sigmoid(a), 1.0f, eps);           // ggml_sigmoid, ggml_scale_bias(1, eps)
        }
    }
    if (post) {
        for (int h = 0; h < kHc; ++h) {
            const float a = __fadd_rn(__fmul_rn(m[kHc + h], scale[1]), base[kHc + h]);
            post[it * kHc + h] = op_scale(op_sigmoid(a), 2.0f, 0.0f);          // ggml_sigmoid, ggml_scale(2)
        }
    }
    if (!dst) return;
    constexpr int comb_offset = 2 * kHc;
    const float scale_comb = scale[2];
    float comb[kHc * kHc];
    for (int isrc = 0; isrc < kHc; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < kHc; ++idst) {
            const int idx = idst + kHc * isrc;
            const float v = m[comb_offset + idx] * scale_comb + base[comb_offset + idx];
            comb[idx] = v;
            max = fmaxf(max, v);
        }
        float sum = 0.0f;
        for (int idst = 0; idst < kHc; ++idst) {
            const int idx = idst + kHc * isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }
        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < kHc; ++idst) {
            const int idx = idst + kHc * isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }
    comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        comb_norm_rows(comb, eps);
        comb_norm_cols(comb, eps);
    }
    // dst[idst * sd0 + isrc * sd1 + it * sd2] with the contiguous [4][4][T] layout: dst + it * 16 + isrc * 4 + idst
    for (int isrc = 0; isrc < kHc; ++isrc)
        for (int idst = 0; idst < kHc; ++idst) dst[(size_t)it * 16 + isrc * kHc + idst] = comb[idst + kHc * isrc];
}

// hc_coef_kernel with one warp per token (KURHAH_DS_SINKHORN, default on): lane j < 16 owns comb[j] (idst = j % 4,
// isrc = j / 4), lanes 16..19 pre[h], 20..23 post[h]. Every row / column sum gathers its four values with shuffles and adds
// them in the single-thread kernel's order (eps or 0 first, then index order), every value gets the same operations: the
// same bits, a quarter of the dependent chain per Sinkhorn step.
__global__ void __launch_bounds__(32) hc_coef_warp_kernel(const float* __restrict__ mixes, const float* __restrict__ scale,
                                                          const float* __restrict__ base, int n_tokens, float eps, int n_iter,
                                                          float* __restrict__ pre, float* __restrict__ post, float* __restrict__ dst) {
    const int it = blockIdx.x;
    const int lane = threadIdx.x;
    if (it >= n_tokens) return;
    const float* m = mixes + (size_t)it * kHcMix;
    if (pre && lane >= 16 && lane < 16 + kHc) {
        const int h = lane - 16;
        const float a = __fadd_rn(__fmul_rn(m[h], scale[0]), base[h]);
        pre[it * kHc + h] = op_scale(op_sigmoid(a), 1.0f, eps);
    }
    if (post && lane >= 20 && lane < 20 + kHc) {
        const int h = lane - 20;
        const float a = __fadd_rn(__fmul_rn(m[kHc + h], scale[1]), base[kHc + h]);
        post[it * kHc + h] = op_scale(op_sigmoid(a), 2.0f, 0.0f);
    }
    if (!dst) return;   // uniform across the warp
    constexpr int comb_offset = 2 * kHc;
    const int idx = lane & 15, idst = idx % kHc, isrc = idx / kHc;
    const float scale_comb = scale[2];
    float c = m[comb_offset + idx] * scale_comb + base[comb_offset + idx];
    {   // the softmax of row isrc over idst
        float v[kHc];
#pragma unroll
        for (int j = 0; j < kHc; ++j) v[j] = __shfl_sync(0xffffffffu, c, isrc * kHc + j);
        float max = -INFINITY;
#pragma unroll
        for (int j = 0; j < kHc; ++j) max = fmaxf(max, v[j]);
        c = expf(c - max);
#pragma unroll
        for (int j = 0; j < kHc; ++j) v[j] = __shfl_sync(0xffffffffu, c, isrc * kHc + j);
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < kHc; ++j) sum += v[j];
        const float inv_sum = 1.0f / sum;
        c = c * inv_sum + eps;
    }
    auto norm_cols = [&] {   // column idst: sum over isrc
        float v[kHc];
#pragma unroll
        for (int j = 0; j < kHc; ++j) v[j] = __shfl_sync(0xffffffffu, c, idst + kHc * j);
        float sum = eps;
#pragma unroll
        for (int j = 0; j < kHc; ++j) sum += v[j];
        const float inv_sum = 1.0f / sum;
        c *= inv_sum;
    };
    auto norm_rows = [&] {   // row isrc: sum over idst
        float v[kHc];
#pragma unroll
        for (int j = 0; j < kHc; ++j) v[j] = __shfl_sync(0xffffffffu, c, j + kHc * isrc);
        float sum = eps;
#pragma unroll
        for (int j = 0; j < kHc; ++j) sum += v[j];
        const float inv_sum = 1.0f / sum;
        c *= inv_sum;
    };
    norm_cols();
    for (int32_t i = 1; i < n_iter; ++i) {
        norm_rows();
        norm_cols();
    }
    if (lane < 16) dst[(size_t)it * 16 + isrc * kHc + idst] = c;
}

// dsv4-hc.cu dsv4_hc_pre_f32<false> (scale = 1.0f), one thread per (i0, it), blocks of 256 as there
__global__ void __launch_bounds__(256) hc_pre_kernel(const float* __restrict__ x, const float* __restrict__ weights,
                                                     float* __restrict__ dst, int64_t n_embd, int64_t n_tokens) {
    const int64_t ir = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;
    if (ir >= nr) return;
    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;
    // the reference loops over a runtime hc, so `sum += xv * wv` is the FMA chain fma(xv, wv, sum) from 0; spelled out here
    // (a constant-trip loop would let the compiler contract differently)
    float sum = 0.0f;
    for (int64_t ih = 0; ih < kHc; ++ih) {
        const float xv = x[i0 + ih * n_embd + it * kHc * n_embd];
        const float wv = weights[ih + it * kHc];
        sum = __fmaf_rn(xv, wv, sum);
    }
    dst[i0 + it * n_embd] = __fmul_rn(1.0f, sum);   // scale * sum, scale = 1.0f
}

// deepseek4.cpp build_hc_pre (non-fused, il = -1): result = mul(R0, w0); result = add(result, mul(Rh, wh)), h = 1..3
__global__ void __launch_bounds__(256) hc_pre_head_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                          float* __restrict__ dst, int64_t n_embd, int64_t n_tokens) {
    const int64_t ir = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= n_embd * n_tokens) return;
    const int64_t i0 = ir % n_embd, it = ir / n_embd;
    const float* r = x + it * kHc * n_embd + i0;
    float acc = __fmul_rn(r[0], w[it * kHc]);
    for (int h = 1; h < kHc; ++h) acc = __fadd_rn(acc, __fmul_rn(r[h * n_embd], w[it * kHc + h]));
    dst[it * n_embd + i0] = acc;
}

// dsv4-hc.cu dsv4_hc_post_f32<true>, one thread per (i0, idst, it), blocks of 256. All four residual streams of an element
// are read by the four threads (i0, idst = 0..3) before any write only when R_out != R_in; in place, the kernel below is the
// "read all then write" variant computing the same expression per output (same arithmetic, different thread mapping).
__global__ void __launch_bounds__(256) hc_post_kernel(const float* __restrict__ x, const float* __restrict__ residual,
                                                      const float* __restrict__ post, const float* __restrict__ comb,
                                                      float* __restrict__ dst, int64_t n_embd, int64_t n_tokens) {
    const int64_t ir = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * kHc * n_tokens;
    if (ir >= nr) return;
    const int64_t i0 = ir % n_embd;
    const int64_t idst = (ir / n_embd) % kHc;
    const int64_t it = ir / (n_embd * kHc);
    // runtime-hc loop in the reference: sum = round(x * post), then fma(residual, comb, sum) per source (spelled out)
    float sum = __fmul_rn(x[i0 + it * n_embd], post[idst + it * kHc]);
    for (int64_t isrc = 0; isrc < kHc; ++isrc)
        sum = __fmaf_rn(residual[i0 + isrc * n_embd + it * kHc * n_embd], comb[idst + isrc * kHc + it * 16], sum);
    dst[i0 + idst * n_embd + it * kHc * n_embd] = sum;
}
// in place: one thread per (i0, it) computes the four outputs with the same expression (same per-output op order)
__global__ void __launch_bounds__(256) hc_post_inplace_kernel(const float* __restrict__ x, float* R, const float* __restrict__ post,
                                                              const float* __restrict__ comb, int64_t n_embd, int64_t n_tokens) {
    const int64_t ir = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= n_embd * n_tokens) return;
    const int64_t i0 = ir % n_embd, it = ir / n_embd;
    float* r = R + it * kHc * n_embd + i0;
    float res[kHc];
    for (int s = 0; s < kHc; ++s) res[s] = r[s * n_embd];
    const float xv = x[i0 + it * n_embd];
    float out[kHc];
    for (int64_t idst = 0; idst < kHc; ++idst) {
        float sum = __fmul_rn(xv, post[idst + it * kHc]);
        for (int64_t isrc = 0; isrc < kHc; ++isrc) sum = __fmaf_rn(res[isrc], comb[idst + isrc * kHc + it * 16], sum);
        out[idst] = sum;
    }
    for (int d = 0; d < kHc; ++d) r[d * n_embd] = out[d];
}

// deepseek4.cpp build_hc_mean: acc = R0; acc = add(acc, Rs) s = 1..3; ggml_scale(acc, 1 / hc) -> 0.25f * acc + 0
__global__ void __launch_bounds__(256) hc_mean_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t n_embd, int64_t n_tokens) {
    const int64_t ir = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= n_embd * n_tokens) return;
    const int64_t i0 = ir % n_embd, it = ir / n_embd;
    const float* r = R + it * kHc * n_embd + i0;
    float acc = r[0];
    for (int s = 1; s < kHc; ++s) acc = __fadd_rn(acc, r[s * n_embd]);
    out[it * n_embd + i0] = op_scale(acc, 1.0f / kHc, 0.0f);
}

__global__ void __launch_bounds__(256) stream0_kernel(const float* __restrict__ R, float* __restrict__ x, int64_t n_embd, int64_t n_tokens) {
    const int64_t ir = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= n_embd * n_tokens) return;
    const int64_t i0 = ir % n_embd, it = ir / n_embd;
    x[it * n_embd + i0] = R[it * kHc * n_embd + i0];
}

// ggml dequantize_row_q8_0 (host gather in the reference): y = qs[j] * d, exact in fp32; 4 stream copies
__global__ void __launch_bounds__(256) embed_q8_0_kernel(const unsigned char* __restrict__ table, const int32_t* __restrict__ tokens,
                                                         int n_embd, int n_vocab, float* __restrict__ out) {
    const int t = blockIdx.x;
    const int tok = tokens[t];
    const bool ok = tok >= 0 && tok < n_vocab;
    const unsigned char* row = table + (size_t)(ok ? tok : 0) * (n_embd / 32) * 34;
    for (int i = threadIdx.x; i < n_embd; i += 256) {
        float v = 0.0f;
        if (ok) {
            const unsigned char* b = row + (i >> 5) * 34;
            __half_raw hr;
            hr.x = (unsigned short)(b[0] | (b[1] << 8));
            v = __fmul_rn((float)(int)(signed char)b[2 + (i & 31)], __half2float(__half(hr)));
        }
        for (int s = 0; s < kHc; ++s) out[((size_t)t * kHc + s) * n_embd + i] = v;
    }
}

inline std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t(255); }

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

inline unsigned blocks(int64_t n, int bs) { return (unsigned)((n + bs - 1) / bs); }

}  // namespace

std::size_t ds_hc_scratch_bytes(int n_embd, int n_rows) {
    return align256((size_t)n_rows * kHc * n_embd * 4) + align256((size_t)n_rows * kHcMix * 4) +
           align256(ds_di_hc_partial_bytes(n_rows));   // the DI partials (unused unless DsHcParams::di)
}

void ds_hc_mixes(const float* R, const DsHcWeights& w, const DsHcParams& p, int n_embd, int n_rows, float* pre, float* post,
                 float* comb, void* scratch, cudaStream_t s, float* mixes_out) {
    if (n_rows < 1 || n_rows > kHcMaxRows || n_embd % 4 != 0) throw std::runtime_error("ds_hc_mixes: bad shape");
    char* sc = static_cast<char*>(scratch);
    float* flat = reinterpret_cast<float*>(sc);
    float* mixes = mixes_out ? mixes_out : reinterpret_cast<float*>(sc + align256((size_t)n_rows * kHc * n_embd * 4));
    const int n_tot = kHc * n_embd;
    if (p.di) {   // DeepInfer mode: TF32 prenorm GEMM, split-K 16, RMS factor in the epilogue (ds_di_hc.cu)
        float* part = reinterpret_cast<float*>(sc + align256((size_t)n_rows * kHc * n_embd * 4) +
                                               align256((size_t)n_rows * kHcMix * 4));
        ds_di_hc_mixes(R, w.fn, n_embd, n_rows, p.eps_rms, mixes, part, s);
    } else {
    ds_rms_norm(R, flat, n_tot, n_rows, p.eps_rms, nullptr, 0, s);   // flat_norm = ggml_rms_norm(reshape_2d(R), eps)
    ds_gemv_f32(w.fn, flat, mixes, n_tot, kHcMix, n_rows, s);        // ggml_mul_mat(hc_fn, flat_norm) at GGML_PREC_F32
    }
    ds_hc_coefs(mixes, w, p, n_rows, pre, post, comb, s);
}

void ds_hc_coefs(const float* mixes, const DsHcWeights& w, const DsHcParams& p, int n_rows, float* pre, float* post, float* comb,
                 cudaStream_t s) {
    // KURHAH_DS_SINKHORN=seq: the one-thread-per-token kernel (the same bits as the warp kernel, the default)
    static const bool seq = [] { const char* v = std::getenv("KURHAH_DS_SINKHORN"); return v && std::string(v) == "seq"; }();
    if (seq) hc_coef_kernel<<<blocks(n_rows, 256), 256, 0, s>>>(mixes, w.scale, w.base, n_rows, p.eps_hc, p.iters, pre, post, comb);
    else hc_coef_warp_kernel<<<n_rows, 32, 0, s>>>(mixes, w.scale, w.base, n_rows, p.eps_hc, p.iters, pre, post, comb);
    check("ds_hc_coefs");
}

void ds_hc_pre(const float* R, const float* pre, float* x, int n_embd, int n_rows, cudaStream_t s) {
    hc_pre_kernel<<<blocks((int64_t)n_embd * n_rows, 256), 256, 0, s>>>(R, pre, x, n_embd, n_rows);
    check("ds_hc_pre");
}

void ds_hc_pre_head(const float* R, const float* pre, float* x, int n_embd, int n_rows, cudaStream_t s) {
    hc_pre_head_kernel<<<blocks((int64_t)n_embd * n_rows, 256), 256, 0, s>>>(R, pre, x, n_embd, n_rows);
    check("ds_hc_pre_head");
}

void ds_hc_stream0(const float* R, float* x, int n_embd, int n_rows, cudaStream_t s) {
    stream0_kernel<<<blocks((int64_t)n_embd * n_rows, 256), 256, 0, s>>>(R, x, n_embd, n_rows);
    check("ds_hc_stream0");
}

void ds_hc_post(const float* y, const float* R_in, float* R_out, const float* post, const float* comb, int n_embd, int n_rows,
                cudaStream_t s) {
    if (R_in == R_out)
        hc_post_inplace_kernel<<<blocks((int64_t)n_embd * n_rows, 256), 256, 0, s>>>(y, R_out, post, comb, n_embd, n_rows);
    else
        hc_post_kernel<<<blocks((int64_t)n_embd * kHc * n_rows, 256), 256, 0, s>>>(y, R_in, post, comb, R_out, n_embd, n_rows);
    check("ds_hc_post");
}

void ds_hc_mean(const float* R, float* out, int n_embd, int n_rows, cudaStream_t s) {
    hc_mean_kernel<<<blocks((int64_t)n_embd * n_rows, 256), 256, 0, s>>>(R, out, n_embd, n_rows);
    check("ds_hc_mean");
}

void ds_embed_q8_0(const void* table, const int32_t* tokens, int n_tok, int n_embd, int n_vocab, float* R, cudaStream_t s) {
    if (n_tok <= 0) return;
    embed_q8_0_kernel<<<n_tok, 256, 0, s>>>(static_cast<const unsigned char*>(table), tokens, n_embd, n_vocab, R);
    check("ds_embed_q8_0");
}

}  // namespace kurhah::ds
