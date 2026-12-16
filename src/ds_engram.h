// DeepSeek-V4.1-Flash Engram: n-gram hashed embedding rows added to the residual streams at the Engram layers (1 and 14).
//
// Reference: llama.cpp PR #30817 b72050d, deepseek41.cpp load_arch_hparams (metadata checks), engram_hash (row ids),
// llm_graph_input_dsv41::set_input (host gather of the rows, LLAMA_DSV41_HOST_GATHER default on), build_engram (the
// graph). Two GGUF conventions, both read into one layout (ds_engram_layout.h): Unsloth (the PLE keys of qwen4exp,
// one table per_layer_token_embd [head_dim][rows] with the layers concatenated) and GSQ (engram.layer_ids,
// engram.num_embeddings, engram.file: one table blk.N.engram_embd per layer in the engram file, per-layer offsets rebased
// here to global rows). The row ids below are global in both cases.
//
// Row ids (host, ds_engram_row_ids): for Engram layer e, token t at position pos with the previous tokens of its sequence:
//   c(x) = token_map[x] for 0 <= x < |token_map|, else DEAD;  pad = token_map[pad_token_id]
//   toks[0] = c(t) (pad if DEAD); toks[s] = c(token at pos - s) for s = 1..n-1, DEAD when pos - s < 0; once a shift is
//   DEAD (blocked), it and every longer shift are pad.
//   rolling = toks[0] * mult[e][0]; for o = 1..n-1: rolling ^= toks[o] * mult[e][o];
//     row[(o - 1) * heads + h] = rolling % prime[e][col] + offset[e][col]   (uint64 wrap-around, col = (o - 1) * heads + h)
// 2..4-grams x 8 heads = 24 rows per layer, 48 per token for the two layers. They depend only on tokens: the reads can
// start as soon as the token is known (DsEngramReader), before layer 0 runs.
//
// Gather: each row is dequantized to fp32 exactly as ggml's to_float (IQ4_NL: d * kvalues_iq4nl[q], exact in fp32; Q6_K: ggml's
// dequantize_row_q6_K, (d * scale) * q).
// The table types: IQ4_NL (the GSQ and Unsloth Engram tables) and Q6_K (Maya-XS: 210-byte rows, one block of 256 per row, the rows
// straddle sectors). Other types are refused here. A third layout (ds_engram_layout.h): Maya-XS keeps one blk.N.engram_embd.weight per
// Engram layer in sibling files of the shard set (one segment each, as GSQ's engram file), with the Unsloth keys.
//
// GPU half (ds_engram_apply, ds_engram.cu, -use_fast_math as the reference ggml-cuda), per token and stream h:
//   kv    = engram_kv (Q6_K, or Q5_K for GSQ's engram_wkv, or Q8_0 for Maya-XS's engram_kv: [5 n_embd][n_cols * head_dim]) x rows
//           (Q6_K: ds_mmvq.h, the reference's q8_1 + Q6_K MMVQ; Q5_K and Q8_0: ds_nat.h, the prompt-path product, every column as the
//           one-token MMVQ)
//   key_h = kv[h n_embd .. (h + 1) n_embd); value = kv[4 n_embd .. 5 n_embd)
//   dot_h = sum_rows((rms_norm(key_h) fused-mul rms_norm(R_h)) * gate[h]) ; dot_h = (1 / sqrtf(n_embd)) * dot_h
//   g_h   = sigmoid(sqrtf(clamp(|dot_h|, 1e-6, inf)) * (1 - 2 step(-dot_h)))
//   R_h  += value * g_h
#pragma once
#include <cuda_runtime.h>

#include "ds_engram_layout.h"   // DsEngramSegment

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kurhah {
class Gguf;
}

namespace kurhah::ds {

constexpr int64_t kEngramDead = -1;

struct DsEngramMeta {
    std::vector<int> layers;            // the Engram layers ([1, 14])
    int max_ngram = 0;                  // ngram size (4)
    int n_head = 0;                     // heads per n-gram (8)
    int head_dim = 0;                   // row width (256)
    std::vector<uint64_t> mult;         // [n_layers][max_ngram]
    std::vector<uint64_t> offsets;      // [n_layers][n_cols], GLOBAL first rows (both conventions, ds_engram_layout.h)
    std::vector<uint64_t> primes;       // [n_layers][n_cols]
    uint32_t pad_id = 0;                // engram.pad_token_id
    std::vector<int32_t> token_map;     // engram token map [n_vocab] -> compressed id
    // the tables: one segment per Engram layer (global rows [first, first + rows) at offset in path)
    std::vector<DsEngramSegment> segs;
    uint32_t table_type = 0;            // ggml type (IQ4_NL)
    uint64_t table_rows = 0;            // all the rows (the global numbering)
    uint64_t row_bytes = 0;
    // the first segment, for single-table tools (kurhah-ds-engram-bench reads rows of it)
    int table_shard = 0;
    uint64_t table_offset = 0;
    std::string table_path;

    int n_cols() const { return (max_ngram - 1) * n_head; }   // rows per token per layer (24)
    int n_layers() const { return (int)layers.size(); }
    int n_prev() const { return max_ngram - 1; }
    int index_of_layer(int il) const;                         // -1 when il is not an Engram layer
};

// Reads and checks the metadata as deepseek41.cpp load_arch_hparams / load_arch_tensors do (throws on any inconsistency).
// table_file: the GSQ engram file (nullptr for Unsloth). Works on a header-only Gguf (the table pointers are then null).
DsEngramMeta ds_engram_meta(const Gguf& g, const Gguf* table_file = nullptr);

// Row ids of Engram layer e for `token` at position `pos`. hist[0 .. n_prev): the previous tokens, oldest first
// (hist[n_prev - s] is the token at pos - s; entries with pos - s < 0 are not read). out [n_cols].
void ds_engram_row_ids(const DsEngramMeta& m, int e, int32_t token, const int32_t* hist, int64_t pos, int32_t* out);
// All layers for one token: out [n_layers][n_cols].
void ds_engram_token_rows(const DsEngramMeta& m, int32_t token, const int32_t* hist, int64_t pos, int32_t* out);

// Dequantizes one table row (row_bytes bytes of type m.table_type) into head_dim floats (ggml to_float, exact).
void ds_engram_dequant_row(const DsEngramMeta& m, const uint8_t* src, float* out);

// Asynchronous row reader over the NVMe-resident table. Modes:
//   Direct: O_DIRECT preads of the 4 KiB sector(s) holding each row (8 KiB when a row straddles a sector), spread over a
//           few I/O threads; nothing enters the page cache (the table is 110 GB). Falls back to buffered reads plus
//           POSIX_FADV_DONTNEED on file systems without O_DIRECT (direct_file.h).
//   Mmap:   the PLE way (window.cpp): madvise(MADV_WILLNEED) on every row at submit, memcpy at wait (page cache).
// submit() returns at once; wait() blocks until every row of that submission is in `out` (n * row_bytes bytes, row order).
// One submission in flight at a time (the next token's rows are submitted after the previous wait()).
class DsEngramReader {
public:
    enum class Mode { Direct, Mmap };
    DsEngramReader(const DsEngramMeta& m, Mode mode, int n_threads = 8);
    ~DsEngramReader();
    DsEngramReader(const DsEngramReader&) = delete;
    DsEngramReader& operator=(const DsEngramReader&) = delete;

    void submit(const int32_t* rows, int n);
    void wait(uint8_t* out);
    Mode mode() const { return mode_; }
    bool direct() const;   // O_DIRECT in effect (false after a fallback)
    // statistics since construction
    uint64_t rows_read() const { return rows_read_.load(); }
    uint64_t bytes_read() const { return bytes_read_.load(); }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Mode mode_;
    std::atomic<uint64_t> rows_read_{0}, bytes_read_{0};
};

// GPU half. Device pointers: engram_kv weights (Q6_K, or Q5_K when kv_type is 13, or Q8_0 when it is 8: rows of n_cols * head_dim,
// 5 n_embd rows), gate F32 [4][n_embd].
struct DsEngramLayerW {
    const void* kv = nullptr;
    const float* gate = nullptr;
    int kv_type = 14;                     // ggml type of kv: 14 (Q6_K), 13 (Q5_K) or 8 (Q8_0), see ds_engram_kv_type_ok
};

std::size_t ds_engram_scratch_bytes(int n_embd, int n_in, int n_rows);

// Holds the stream until *flag (mapped host memory) reaches value: the rows of an Engram table are written by the host
// while the graph runs, ahead of the layer that reads them.
void ds_engram_wait(const uint32_t* flag, uint32_t value, cudaStream_t s);

// R [T][4][n_embd] updated in place; rows_f32 [T][n_in] (the gathered rows of this layer, n_in = n_cols * head_dim).
// dbg (optional, device) receives [T][4] dot values after the scale and [T][4] gates, for traces.
void ds_engram_apply(float* R, const float* rows_f32, const DsEngramLayerW& w, int n_embd, int n_in, int n_rows, float eps,
                     void* scratch, cudaStream_t s, float* dbg_kv = nullptr, float* dbg_dot = nullptr, float* dbg_gate = nullptr,
                     bool multicol = false);   // multicol: kv projection in one weight pass (ds_mmvq_mc.h), bitwise equal

// FAST prompt path (ds_prefill.h, NOT exact): the same update from kv rows [n_rows][5 n_embd] computed elsewhere (an FP16 GEMM over
// the chunk), any row count; scratch of ds_engram_scratch_bytes(n_embd, n_in, n_rows) bytes.
void ds_engram_apply_kv(float* R, const float* kv, const DsEngramLayerW& w, int n_embd, int n_rows, float eps, void* scratch, cudaStream_t s);

}  // namespace kurhah::ds
