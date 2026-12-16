// Internal header of ds_prefill_experts.cu and its per-type units (ds_pf_mmq_<type>.cu): Kurhah's launcher of llama.cpp's MMQ
// kernel (ggml-cuda mmq.cuh, MIT, vendored unmodified under third_party/strata/llama.cpp) with a FIXED summation order.
//
// Why not mul_mat_q_case (the entry point llama.cpp calls): its kernel is a stream-k kernel. The launch in mmq.cuh
// (launch_mul_mat_q) gives it `ntiles` blocks when the tiling efficiency is >= 90 % of the SM count, else `nsm` blocks, and
// every block then walks a contiguous range of (tile, k-block) work items: a tile whose K range straddles two blocks is
// computed as two partial float sums that mul_mat_q_stream_k_fixup adds afterwards. That changes the float association of
// the K loop (sum over the 256-wide k-blocks in order, partial float accumulators) with the SM count, the number of tiles
// and therefore with the number of rows in the batch: the same row can get different bits in a batch of 100 or of 101 rows.
// Here the grid is ALWAYS exactly one block per output tile (the branch llama.cpp itself takes when the efficiency is high):
// kbc = blockIdx.x * blocks_per_ne00, so every block runs the whole K loop of its tile in order, in one float accumulator
// chain, writes the tile directly (fixup = false) and no fixup kernel exists (tmp_fixup = nullptr). A row's result then
// depends only on its own activation row and on the weight row: not on the batch size, the other rows, the tile width J, the
// expert grouping, the SM count or the launch order. When llama.cpp's own launch has no fixup (ntiles % grid == 0, the high
// efficiency branch) the bits are llama.cpp's; otherwise llama.cpp's bits depend on the partition and ours are the
// reassociation-free ones (measured in reports/measurements/2026-10-19-ds-prefill-experts).
#pragma once

#include "common.cuh"
#include "mmq.cuh"

namespace kurhah::ds {

struct PfMmqArgs {
    const char* x;           // weights of expert 0 (rows x ncols_x, raw GGUF blocks)
    const int* y;            // block_q8_1_mmq activations, rows grouped by expert in `bounds`
    const int32_t* ids_dst;  // sorted row -> output row (an identity table for gate/up)
    const int32_t* bounds;   // n_exp + 1 absolute row bounds
    float* dst;
    int64_t ncols_x, nrows_x, total_rows, stride_row_x, nrows_dst, n_exp, stride_expert_blocks, max_rows;
};

// J values instantiated (the MMQ tile width in the activation direction). ggml's config exists for these on every type, with
// fallback = false (weight rows a multiple of 128).
inline constexpr int kPfJ[] = {8, 16, 32, 64, 128};
inline constexpr int kPfNJ = 5;

// Bytes of dynamic shared memory of tile width J for the type, 0 when the config does not exist or does not fit smpbo.
inline size_t pf_mmq_smem(ggml_type type, int J, int cc, size_t smpbo) {
    const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(type, J, false, cc);
    if (c.type == GGML_TYPE_COUNT) return 0;
    const size_t n = mmq_get_nbytes_shared(c, cc);
    return n > smpbo ? 0 : n;
}

template <ggml_type type, int J>
static cudaError_t pf_mmq_launch_j(const PfMmqArgs& a, cudaStream_t stream) {
    constexpr bool fallback = false;
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc);
    const int nwarps = config.nthreads / warp_size;
    const int nbytes_shared = (int) mmq_get_nbytes_shared(config, cc);
    const dim3 block_dims(warp_size, nwarps, 1);

    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback>), nbytes_shared);

    const int nty = (int) ((a.nrows_x + config.I - 1) / config.I);
    const int ntx = (int) ((a.max_rows + config.J - 1) / config.J);
    const int nch = (int) a.n_exp;   // nchannels_y = number of experts (nsamples 1)
    const int ntiles = nty * ntx * nch;
    const uint3 blocks_per_ne00_fd = init_fastdiv_values(a.ncols_x / ggml_cuda_type_traits<type>::qk);
    const uint3 ntx_fd = init_fastdiv_values(ntx);
    const uint3 nch_fd = init_fastdiv_values(nch);
    const uint3 one_fd = init_fastdiv_values(1);
    if ((int64_t) ntiles * blocks_per_ne00_fd.z >= (1 << 30)) return cudaErrorInvalidValue;   // kbc is an int
    // grid == tiles: the stream-k kernel degenerates to one whole-K tile per block (see the file comment)
    mul_mat_q<type, J, fallback><<<dim3(ntiles, 1, 1), block_dims, nbytes_shared, stream>>>(
        a.x, a.y, a.ids_dst, a.bounds, a.dst, nullptr, nullptr, blocks_per_ne00_fd, (int) a.nrows_x, (int) a.total_rows,
        (int) a.stride_row_x, (int) a.total_rows, (int) a.nrows_dst, one_fd, nch_fd, (int) a.stride_expert_blocks, 0, 0, one_fd,
        one_fd, 0, 0, 0, ntx_fd);
    return cudaGetLastError();
}

template <ggml_type type>
static cudaError_t pf_mmq_launch(int J, const PfMmqArgs& a, cudaStream_t stream) {
    switch (J) {
        case 8: return pf_mmq_launch_j<type, 8>(a, stream);
        case 16: return pf_mmq_launch_j<type, 16>(a, stream);
        case 32: return pf_mmq_launch_j<type, 32>(a, stream);
        case 64: return pf_mmq_launch_j<type, 64>(a, stream);
        case 128: return pf_mmq_launch_j<type, 128>(a, stream);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace kurhah::ds

// One unit per type: defines kurhah::ds::pf_mmq_<name>(J, args, stream) and pf_mmq_<name>_smem(J).
#define DS_PF_MMQ_UNIT(NAME, TYPE)                                                                                     \
    namespace kurhah::ds {                                                                                             \
    cudaError_t pf_mmq_##NAME(int J, const PfMmqArgs& a, cudaStream_t s) { return pf_mmq_launch<TYPE>(J, a, s); }      \
    size_t pf_mmq_##NAME##_smem(int J) {                                                                               \
        const int id = ggml_cuda_get_device();                                                                         \
        return pf_mmq_smem(TYPE, J, ggml_cuda_info().devices[id].cc, ggml_cuda_info().devices[id].smpbo);              \
    }                                                                                                                  \
    }
