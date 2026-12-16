// DeepSeek-V4.1 head (see ds_head.h): ds_hc_pre_head + ds_rms_norm (fused mul) + ds_q6k_f32 (the reference's q8_1 + Q6_K
// MMVQ) + deterministic argmax.
#include "ds_head.h"

#include <stdexcept>
#include <string>


#include "ds_hc.h"
#include "ds_mmvq.h"
#include "ds_mmvq_mc.h"
#include "ds_nat.h"
#include "ds_ops.h"

namespace kurhah::ds {

namespace {
inline std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t(255); }
}  // namespace

std::size_t ds_head_scratch_bytes(int n_embd, int n_rows) {
    return 2 * align256((std::size_t)n_embd * 4 * n_rows) + align256(ds_q8_1_bytes(n_embd, n_rows));
}

void ds_head(const float* R, const float* pre_last, const DsHeadW& w, int n_embd, int n_vocab, int n_rows, float eps, float* logits,
             int32_t* argmax, void* scratch, cudaStream_t s, float* x_out, float* hc_out, bool multicol) {
    if (w.output_type != 14 && !ds_nat_any_supported((int)w.output_type))
        throw std::runtime_error("ds_head: output.weight type not supported (no MMVQ kernel)");
    if (n_rows < 1 || n_rows > kMaxCols || n_embd % 256 != 0) throw std::runtime_error("ds_head: bad shape");
    char* p = static_cast<char*>(scratch);
    float* x = reinterpret_cast<float*>(p);
    p += align256((std::size_t)n_embd * 4 * n_rows);
    float* xn = reinterpret_cast<float*>(p);
    p += align256((std::size_t)n_embd * 4 * n_rows);
    void* q8 = p;
    ds_hc_pre_head(R, pre_last, x, n_embd, n_rows, s);                          // hc_out
    if (hc_out) cudaMemcpyAsync(hc_out, x, (size_t)n_embd * 4 * n_rows, cudaMemcpyDeviceToDevice, s);
    ds_rms_norm(x, xn, n_embd, n_rows, eps, w.output_norm, 0, s);              // result_norm
    if (x_out) cudaMemcpyAsync(x_out, xn, (size_t)n_embd * 4 * n_rows, cudaMemcpyDeviceToDevice, s);
    if (w.output_type != 14) {
        // Q5_K / Q8_0 output: the ds_nat MMVQ, every column bitwise its single-column call (ds_nat.h); one weight pass for all
        // the columns (the 32-column form, any n_rows)
        ds_nat_quantize_q8_1(xn, q8, n_embd, n_rows, s);
        ds_nat_mmvq_wide((int)w.output_type, w.output, q8, logits, n_embd, n_vocab, n_rows, s);
    } else if (multicol) ds_q6k_f32_mc(w.output, xn, q8, logits, n_embd, n_vocab, n_rows, s);   // result_output
    else ds_q6k_f32(w.output, xn, q8, logits, n_embd, n_vocab, n_rows, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds_head: ") + cudaGetErrorString(e));
    if (argmax) ds_argmax(logits, n_vocab, n_rows, argmax, s);
}

}  // namespace kurhah::ds
