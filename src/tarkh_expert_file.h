// SPDX-License-Identifier: Apache-2.0
// TARKH001 Hybrid Expert Sidecar Loader (`TKEX0001` v1 & v2 Permuted-RHT) + CpuPool AVX2 Dispatch for Kurhah DeepSeek-V4.1.
//
// Enables loading a dense GGUF skeleton (DeepSeek-V4.1-Flash-1214 embeddings, attention, Engram, router, shared expert, head)
// paired with a high-quality TARKH001 TVQ routed-expert sidecar (`--tarkh-experts <path>`):
//   - TKEX0001 Header (64B):
//       0..7   char[8]  magic = "TKEX0001"
//       8..11  uint32   version = 1 (raw) or 2 (Permuted-RHT)
//       12..15 uint32   n_layer
//       16..19 uint32   n_expert
//       20..23 uint32   n_embd
//       24..27 uint32   n_ff
//       28..31 uint32   n_shards (1+)
//       32..35 uint32   rot_block (v2: 256 or 0; v1: 0)
//       36..39 uint32   rht_table_off_lo (v2: low 32 bits of uint64 rht_table_offset, e.g. 4096)
//       40..43 uint32   rht_table_off_hi (v2: high 32 bits of uint64 rht_table_offset)
//       44..47 uint32   rht_layer_stride (v2: align256(2*n_embd + 4*((n_embd+31)/32) + 2*n_ff + 4*((n_ff+31)/32)) = 15872)
//       48..63 uint32[4] reserved = 0
//   - Per-layer table at byte 64 (`n_layer` entries of 32B):
//       uint32 gu_code, uint32 d_code, uint64 blob_bytes, uint64 file_offset, uint32 shard_idx, uint32 reserved
//   - Per-layer RHT table at `rht_table_offset + l * rht_layer_stride` (v2 when rot_block > 0):
//       uint16 perm_in[n_embd], uint32 signs_in[(n_embd+31)/32], uint16 perm_mid[n_ff], uint32 signs_mid[(n_ff+31)/32], pad to stride
//   - Payload: contiguous 256B-aligned `TarkhExpertLayout` blobs `[gate | up | down]` in layer-major, expert-major order!
#pragma once

#include "tarkh_tvq.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace kurhah { class CpuPool; }

namespace kurhah::tarkh {

struct TarkhLayerMeta {
    TvqCode gu_code = TvqCode::TVQ2;
    TvqCode d_code  = TvqCode::TVQ2;
    TarkhExpertLayout layout{};
    uint64_t file_offset = 0;  // TKEX0001 offset within shard_idx
    uint32_t shard_idx   = 0;
};

class TarkhExpertFile {
public:
    TarkhExpertFile() = default;
    ~TarkhExpertFile();
    TarkhExpertFile(const TarkhExpertFile&) = delete;
    TarkhExpertFile& operator=(const TarkhExpertFile&) = delete;

    // Opens a TKEX0001 v1 or v2 sidecar file (or multi-shard prefix) and validates geometry & RHT tables.
    void open(const std::string& path, int64_t n_layer, int64_t n_expert, int64_t n_embd, int64_t n_ff);
    bool is_open() const { return !layers_.empty(); }
    const std::string& path() const { return path_; }
    size_t n_shards() const { return shard_paths_.size(); }
    const std::string& shard_path(size_t s) const { return shard_paths_[s]; }

    uint32_t version() const { return version_; }
    uint32_t rot_block() const { return rot_block_; }
    bool has_rht() const { return rot_block_ > 1 && !rht_buf_.empty(); }
    uint32_t rht_layer_stride() const { return rht_layer_stride_; }
    const uint8_t* rht_data() const { return rht_buf_.empty() ? nullptr : rht_buf_.data(); }
    size_t rht_bytes() const { return rht_buf_.size(); }
    const TarkhLayerRht& layer_rht(int64_t l) const { return layer_rht_[(size_t)l]; }

    // Construct a TarkhLayerRht pointing into any contiguous [n_layer * stride] table (host OR device pointer!).
    static TarkhLayerRht layer_rht_from_base(const uint8_t* base, int64_t l,
                                             uint32_t rot_block, uint32_t stride,
                                             int n_embd, int n_ff) noexcept;

    int64_t n_layer() const { return n_layer_; }
    int64_t n_expert() const { return n_expert_; }
    int64_t n_embd() const { return n_embd_; }
    int64_t n_ff() const { return n_ff_; }
    const TarkhLayerMeta& layer(int64_t l) const { return layers_[(size_t)l]; }
    uint64_t total_bytes() const;

    // Parallel pread() of one expert blob (l, e) directly into dst[layer(l).layout.blob_bytes].
    void read_expert(int64_t l, int32_t e, uint8_t* dst) const;

    // Write TKEX0001 v1 header (raw unrotated basis).
    static void write_tkex_header(int fd, int32_t n_layer, int32_t n_expert, int32_t n_embd, int32_t n_ff,
                                  const std::vector<TarkhLayerMeta>& layers);

    // Write TKEX0001 v2 header + per-layer RHT table.
    static void write_tkex_v2_header(int fd, int32_t n_layer, int32_t n_expert, int32_t n_embd, int32_t n_ff,
                                     const std::vector<TarkhLayerMeta>& layers,
                                     uint32_t rot_block, uint64_t rht_table_offset, uint32_t rht_layer_stride);
    static void write_tkex_rht(int fd, uint64_t rht_table_offset, const uint8_t* rht_buf, size_t n_bytes);

private:
    std::string path_;
    uint32_t version_ = 0;
    uint32_t rot_block_ = 0;
    uint32_t rht_layer_stride_ = 0;
    int64_t n_layer_ = 0, n_expert_ = 0, n_embd_ = 0, n_ff_ = 0;
    std::vector<TarkhLayerMeta> layers_;
    std::vector<uint8_t> rht_buf_;
    std::vector<TarkhLayerRht> layer_rht_;
    std::vector<std::string> shard_paths_;
    std::vector<int> fds_;
};

// CpuPool multi-threaded AVX2 dispatch for a layer's CPU-assigned TARKH001 TVQ experts.
// Drop-in counterpart to `ds_cpu_layer_experts(...)` in `src/ds_cpu_layer.cpp`!
//   blob_of(e) -> host pointer to expert e's contiguous TarkhExpertLayout blob.
//   Optional `rht`: per-layer host TarkhLayerRht for TKEX0001 v2 Permuted-RHT.
void tarkh_cpu_layer_experts(CpuPool& pool,
                             const TarkhExpertLayout& L,
                             const std::function<const uint8_t*(int32_t)>& blob_of,
                             const float* x,
                             const int32_t* ids,
                             int T, int K,
                             float clamp,
                             const std::function<bool(int32_t)>& pick,
                             float* out_rows,
                             const TarkhLayerRht* rht = nullptr);

}  // namespace kurhah::tarkh
