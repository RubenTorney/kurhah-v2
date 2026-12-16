// Kurhah: the DeepSeek-V4.1-Flash prompt path. The prompt is read in chunks, layer by layer over the whole chunk, the
// conversation state of a DsWindow advanced in place (raw rings, compressed rows, compressor states, token history, position),
// so the window continues from the prompt's end. The last prompt token is left to the window (first generated token).
//
// The exact truncated decoder prefill (docs/DEEPSEEK-V41-OFFICIEL.fr.md, ds_attn.h prefill_attend att_row0): layers 0-19 (the
// encoder) and layer 20's compressor / index keys see every row; decoder layer l (20..39) computes its attention and FFN only
// on the last out(l) = 127 * (39 - l) rows of the prompt (0 for layer 39) and its latent kv on 127 more (the window of the
// first row it attends), because nothing else of the prompt reaches the window's state: the window's first step reads, per
// decoder layer, only the last 127 positions of its raw ring and the compressed rows of the KV-source layers (all encoder or
// layer 20). Every row computed is bit for bit what the window computes for it (the same kernels, columns / entries
// independent); the rows skipped are the ones the window never reads. A chunk that is not the last runs the encoder layers and
// layer 20's compressor only. The last chunk holds at least min(n, 2540) rows.
//
// Routed experts: every non-resident expert a layer's rows route to is streamed ONCE per chunk through group buffers (RAM blob
// or the disk tier's ring, copied to VRAM) and all the chunk's rows of that expert are computed together by the window's own
// grouped decode kernel (glm_expert_grouped, MmvqOrder::Moe): bitwise the window's arithmetic, not the MMQ tensor-core path
// (not built for these formats here). Dense Q6_K / Q8_0 products run in groups of 8 columns on the window's kernels.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "ds_model.h"
#include "ds_window.h"

namespace kurhah {

class RoutingTrace;

struct DsPrefillOptions {
    // --trace-routing: the prompt's routed entries are written to it at the end of run(), one record per prompt token. A
    // (token, layer) pair the exact prefill does not compute (its decoder layers run on the tail rows only) has class 3.
    RoutingTrace* trace = nullptr;
    int64_t chunk = 2560;      // rows per chunk (at least 2560: the last chunk must hold the decoder's 2540 rows)
    int sub = 256;             // rows per sub-block of the indexer selection and the attention (bitwise independent of it;
                               // 256 fills the card with the one-block-per-row attention, 16 before 2026-10-20)
    int group = 16;            // experts per grouped-kernel launch
    bool timing = false;
    // The exactness mode: experts outside the VRAM cache are computed on the CPU lane for all their rows, as the window does with a
    // CPU share of 256 - the prefill is then bitwise the window on a model whose experts do not fit the VRAM. Own buffers (the cache
    // is not lent, so its residency is the window's). Slow: validation only.
    bool cpu_lane = false;
    bool own = false;          // never lend the cache's tail
    // Speed mode (opt-in, KURHAH_DS_PREFILL_MMQ=1): the routed experts of the chunk run on the fixed-order MMQ tensor-core
    // kernels (ds_prefill_experts.h, PfMode::Mmq: llama.cpp's own prompt-path arithmetic, bit-identical to its MMQ launch
    // without stream-k fixup) in place on the VRAM pool and the group buffers, instead of the window's grouped decode kernel.
    // NOT the window's expert arithmetic (q8_1_mmq activations, tile products): the prefill's rows then differ from the one-token
    // path as llama.cpp's own batch prefill differs from its decode; qualified by the KL of the first generated tokens, never
    // bitwise. The dense half, the attention and the combine stay the window's.
    bool mmq = false;
    // Layer-major over the whole prompt (default; KURHAH_DS_PF_LM=0: the chunk-major order): the chunks become row blocks of each
    // layer (layer l runs on every block before layer l + 1), the residual stream and the per-row state of every prompt row stay
    // on the GPU, and each layer's routed experts are streamed ONCE per prompt into a layer buffer (two of them: the next layer's
    // experts are copied while this layer computes, on a stream of their own). Every row is computed by the same calls on the same
    // inputs as in the chunk-major order (each layer's state advances block by block in the same order), so the bits are the same.
    bool layer_major = true;
    int64_t lb_mib = -1;       // bytes of one layer buffer (MiB; -1: the largest layer's experts); those that do not fit go through the group buffers
    // Dense Q6_K products on int8 tensor cores (ds_pf_q6k_tc.h; default; KURHAH_DS_PF_DTC=0: the multi-column dp4a kernel in groups of
    // 8 columns): every column of the chunk at once, bitwise the window's ds_q6k_mmvq.
    bool dense_tc = true;
    // DeepInfer's compact prefill truncation (opt-in, NOT exact, labelled as such; env KURHAH_DS_PF_COMPACT=1 -> 140, or =N; serve
    // --ds-prefill-compact N). 0: off, the exact truncated prefill above. N > 0: the encoder layers (0..19) and layer 20's compressor
    // see every prompt row as before; decoder layers 20..39 compute their attention and FFN on the last N rows only (one rectangular
    // cut, DeepInfer environ.py:188-194 and model_executor/models/deepseek.py:126-131, yoco.py:83-110), and their keys are the cut's
    // own rows: the sliding window of a query is its 127 earlier positions intersected with the cut (DeepInfer's SWA domain).
    // N must be at least 128 (the window). Logits of the last row differ from the exact prefill's; the KL is the measure.
    int64_t compact_keep = 0;
    // FAST prefill (opt-in, NOT exact; env KURHAH_DS_PREFILL_FAST=1, serve --ds-prefill-fast): the busy routed experts of a chunk
    // (fat_rows rows or more) as FP16 tensor-core GEMMs (ds_pf_f16.h: weights decoded once per chunk, cuBLAS, FP32 sums), the
    // other experts on the window's kernels as before. The rows of the prompt differ from the one-token path's in their low bits:
    // qualified by the KL / top-1 of the first generated tokens against the exact prefill (reports/measurements/2026-10-29-ds-prefill).
    bool fast = false;
    int fat_rows = 64;         // the fewest rows of an expert in a chunk that take the FP16 GEMMs
    int fat_piece = 1024;      // rows per GEMM piece
};

struct DsPrefillStats {
    int64_t tokens = 0, chunks = 0, experts_streamed = 0, experts_resident = 0, experts_prestaged = 0, cold_streamed = 0;
    uint64_t bytes_streamed = 0;
    int64_t chunk_used = 0;
    uint64_t lent_bytes = 0;
    double ms = 0;
    int64_t rows_layer_full = 0, rows_layer_done = 0;   // layer-rows a full prefill would compute / the truncated one computed
};

class DsPrefill {
public:
    DsPrefill(DsWindow& w, const DsModel& m, DsPrefillOptions o = {});
    ~DsPrefill();
    DsPrefill(const DsPrefill&) = delete;
    DsPrefill& operator=(const DsPrefill&) = delete;

    // Reads tokens[0..n) at the window's position and advances it by n.
    void run(const int32_t* tokens, int64_t n);
    const DsPrefillStats& stats() const { return stats_; }
    const std::string& plan_text() const { return plan_; }

    struct Impl;

private:
    void run_seg(const int32_t* tokens, int64_t n, bool final = true);
    void run_seg_split(const int32_t* tokens, int64_t n, bool final = true);
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<Impl> impl1_;
    DsPrefillStats stats_;
    std::string plan_;
};

}  // namespace kurhah
