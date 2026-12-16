// SPDX-License-Identifier: Apache-2.0
// TARKH001 Hybrid Expert Sidecar Loader (`TKEX0001` v1 & v2 Permuted-RHT) + CpuPool AVX2 Layer Dispatch.
#include "tarkh_expert_file.h"
#include "cpu_pool.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace kurhah::tarkh {

namespace {

struct TkexHeader {
    char     magic[8];          // 0..7:   "TKEX0001"
    uint32_t version;           // 8..11:  1 (raw) or 2 (Permuted-RHT)
    uint32_t n_layer;           // 12..15
    uint32_t n_expert;          // 16..19
    uint32_t n_embd;            // 20..23
    uint32_t n_ff;              // 24..27
    uint32_t n_shards;          // 28..31
    uint32_t rot_block;         // 32..35: reserved[0] = 256 (or 0 for no RHT)
    uint32_t rht_table_off_lo;  // 36..39: reserved[1]
    uint32_t rht_table_off_hi;  // 40..43: reserved[2]
    uint32_t rht_layer_stride;  // 44..47: reserved[3] = 15872 for 5120/2304
    uint32_t reserved[4];       // 48..63: reserved[4..7] = 0
};
static_assert(sizeof(TkexHeader) == 64, "TkexHeader must be 64B");
static_assert(offsetof(TkexHeader, rot_block) == 32, "TkexHeader::rot_block must be at byte 32");
static_assert(offsetof(TkexHeader, rht_table_off_lo) == 36, "TkexHeader::rht_table_off_lo must be at byte 36");
static_assert(offsetof(TkexHeader, rht_table_off_hi) == 40, "TkexHeader::rht_table_off_hi must be at byte 40");
static_assert(offsetof(TkexHeader, rht_layer_stride) == 44, "TkexHeader::rht_layer_stride must be at byte 44");

struct TkexLayerEntry {
    uint32_t gu_code;
    uint32_t d_code;
    uint64_t blob_bytes;
    uint64_t file_offset;
    uint32_t shard_idx;
    uint32_t reserved;
};
static_assert(sizeof(TkexLayerEntry) == 32, "TkexLayerEntry must be 32B");

void pread_all(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) throw std::runtime_error("tarkh_expert_file: pread failed or unexpected EOF");
        got += (size_t)r;
    }
}

void pwrite_all(int fd, const void* buf, size_t n, uint64_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::pwrite(fd, p + sent, n - sent, (off_t)(off + sent));
        if (w <= 0) throw std::runtime_error("tarkh_expert_file: pwrite failed");
        sent += (size_t)w;
    }
}

}  // namespace

TarkhExpertFile::~TarkhExpertFile() {
    for (int fd : fds_) {
        if (fd >= 0) ::close(fd);
    }
    fds_.clear();
}

TarkhLayerRht TarkhExpertFile::layer_rht_from_base(const uint8_t* base, int64_t l,
                                                   uint32_t rot_block, uint32_t stride,
                                                   int n_embd, int n_ff) noexcept {
    TarkhLayerRht lr{};
    if (!base || rot_block <= 1 || stride == 0) return lr;
    const TarkhRhtLayerOffsets ro = make_tarkh_rht_offsets(n_embd, n_ff);
    const uint8_t* p = base + (size_t)l * (size_t)stride;
    lr.in.rot_block  = (int)rot_block;
    lr.in.perm       = reinterpret_cast<const uint16_t*>(p + ro.perm_in_off);
    lr.in.signs      = reinterpret_cast<const uint32_t*>(p + ro.signs_in_off);
    lr.mid.rot_block = (int)rot_block;
    lr.mid.perm      = reinterpret_cast<const uint16_t*>(p + ro.perm_mid_off);
    lr.mid.signs     = reinterpret_cast<const uint32_t*>(p + ro.signs_mid_off);
    return lr;
}

void TarkhExpertFile::open(const std::string& path, int64_t n_layer, int64_t n_expert, int64_t n_embd, int64_t n_ff) {
    path_ = path;
    int fd0 = ::open(path.c_str(), O_RDONLY);
    if (fd0 < 0) throw std::runtime_error("tarkh_expert_file: cannot open " + path);
    fds_.push_back(fd0);
    shard_paths_.push_back(path);

    TkexHeader hdr{};
    pread_all(fd0, &hdr, sizeof(hdr), 0);
    if (std::memcmp(hdr.magic, "TKEX0001", 8) != 0 || (hdr.version != 1 && hdr.version != 2)) {
        throw std::runtime_error("tarkh_expert_file: unsupported magic/version in " + path + " (expected TKEX0001 v1 or v2)");
    }
    if ((int64_t)hdr.n_layer != n_layer || (int64_t)hdr.n_expert != n_expert ||
        (int64_t)hdr.n_embd != n_embd || (int64_t)hdr.n_ff != n_ff) {
        throw std::runtime_error("tarkh_expert_file: geometry mismatch with GGUF skeleton");
    }

    version_ = hdr.version;
    rot_block_ = (hdr.version >= 2) ? hdr.rot_block : 0u;
    rht_layer_stride_ = (hdr.version >= 2) ? hdr.rht_layer_stride : 0u;
    n_layer_ = n_layer;
    n_expert_ = n_expert;
    n_embd_ = n_embd;
    n_ff_ = n_ff;

    // Open additional shards if multi-shard (`path.shard1`, `path.shard2`, ...)
    for (uint32_t s = 1; s < hdr.n_shards; ++s) {
        std::string sp = path + ".shard" + std::to_string(s);
        int fd = ::open(sp.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("tarkh_expert_file: cannot open shard " + sp);
        fds_.push_back(fd);
        shard_paths_.push_back(sp);
    }

    std::vector<TkexLayerEntry> entries((size_t)n_layer);
    pread_all(fd0, entries.data(), entries.size() * sizeof(TkexLayerEntry), sizeof(TkexHeader));

    layers_.resize((size_t)n_layer);
    for (int64_t l = 0; l < n_layer; ++l) {
        const auto& e = entries[(size_t)l];
        TarkhLayerMeta m;
        m.gu_code = static_cast<TvqCode>(e.gu_code);
        m.d_code  = static_cast<TvqCode>(e.d_code);
        m.layout  = make_tarkh_expert_layout(m.gu_code, m.d_code, (int)n_embd, (int)n_ff);
        if (m.layout.blob_bytes != e.blob_bytes) {
            throw std::runtime_error("tarkh_expert_file: blob_bytes mismatch at layer " + std::to_string(l));
        }
        if (e.shard_idx >= fds_.size()) {
            throw std::runtime_error("tarkh_expert_file: invalid shard_idx at layer " + std::to_string(l));
        }
        m.file_offset = e.file_offset;
        m.shard_idx   = e.shard_idx;
        layers_[(size_t)l] = m;
    }

    // Load & validate TKEX0001 v2 Permuted-RHT table when active!
    layer_rht_.assign((size_t)n_layer, TarkhLayerRht{});
    rht_buf_.clear();
    if (rot_block_ > 1) {
        if ((rot_block_ & (rot_block_ - 1u)) != 0 || (n_embd % rot_block_) != 0 || (n_ff % rot_block_) != 0) {
            throw std::runtime_error("tarkh_expert_file: invalid rot_block=" + std::to_string(rot_block_));
        }
        const TarkhRhtLayerOffsets ro = make_tarkh_rht_offsets((int)n_embd, (int)n_ff);
        if (rht_layer_stride_ == 0) rht_layer_stride_ = (uint32_t)ro.stride;
        if (rht_layer_stride_ < ro.stride || (rht_layer_stride_ & 255u) != 0) {
            throw std::runtime_error("tarkh_expert_file: invalid rht_layer_stride=" + std::to_string(rht_layer_stride_) +
                                     " (expected >= " + std::to_string(ro.stride) + ", 256B aligned)");
        }
        const uint64_t rht_off = (uint64_t)hdr.rht_table_off_lo | ((uint64_t)hdr.rht_table_off_hi << 32);
        if (rht_off < sizeof(TkexHeader) + (uint64_t)n_layer * sizeof(TkexLayerEntry)) {
            throw std::runtime_error("tarkh_expert_file: invalid rht_table_offset=" + std::to_string(rht_off));
        }
        rht_buf_.resize((size_t)n_layer * (size_t)rht_layer_stride_);
        pread_all(fd0, rht_buf_.data(), rht_buf_.size(), rht_off);
        for (int64_t l = 0; l < n_layer; ++l) {
            layer_rht_[(size_t)l] = layer_rht_from_base(rht_buf_.data(), l, rot_block_, rht_layer_stride_, (int)n_embd, (int)n_ff);
            const auto& lr = layer_rht_[(size_t)l];
            for (int64_t k = 0; k < n_embd; ++k) {
                if ((int64_t)lr.in.perm[k] >= n_embd)
                    throw std::runtime_error("tarkh_expert_file: perm_in OOB at layer " + std::to_string(l));
            }
            for (int64_t k = 0; k < n_ff; ++k) {
                if ((int64_t)lr.mid.perm[k] >= n_ff)
                    throw std::runtime_error("tarkh_expert_file: perm_mid OOB at layer " + std::to_string(l));
            }
        }
    }
}

uint64_t TarkhExpertFile::total_bytes() const {
    uint64_t tot = 0;
    for (const auto& m : layers_) tot += m.layout.blob_bytes * (uint64_t)n_expert_;
    return tot;
}

void TarkhExpertFile::read_expert(int64_t l, int32_t e, uint8_t* dst) const {
    const auto& m = layers_[(size_t)l];
    const uint64_t off = m.file_offset + (uint64_t)e * m.layout.blob_bytes;
    pread_all(fds_[m.shard_idx], dst, (size_t)m.layout.blob_bytes, off);
}

void TarkhExpertFile::write_tkex_header(int fd, int32_t n_layer, int32_t n_expert, int32_t n_embd, int32_t n_ff,
                                        const std::vector<TarkhLayerMeta>& layers) {
    TkexHeader hdr{};
    std::memcpy(hdr.magic, "TKEX0001", 8);
    hdr.version  = 1;
    hdr.n_layer  = (uint32_t)n_layer;
    hdr.n_expert = (uint32_t)n_expert;
    hdr.n_embd   = (uint32_t)n_embd;
    hdr.n_ff     = (uint32_t)n_ff;
    hdr.n_shards = 1;
    pwrite_all(fd, &hdr, sizeof(hdr), 0);

    std::vector<TkexLayerEntry> entries((size_t)n_layer);
    for (int32_t l = 0; l < n_layer; ++l) {
        entries[(size_t)l].gu_code     = (uint32_t)layers[(size_t)l].gu_code;
        entries[(size_t)l].d_code      = (uint32_t)layers[(size_t)l].d_code;
        entries[(size_t)l].blob_bytes  = layers[(size_t)l].layout.blob_bytes;
        entries[(size_t)l].file_offset = layers[(size_t)l].file_offset;
        entries[(size_t)l].shard_idx   = layers[(size_t)l].shard_idx;
        entries[(size_t)l].reserved    = 0;
    }
    pwrite_all(fd, entries.data(), entries.size() * sizeof(TkexLayerEntry), sizeof(TkexHeader));
}

void TarkhExpertFile::write_tkex_v2_header(int fd, int32_t n_layer, int32_t n_expert, int32_t n_embd, int32_t n_ff,
                                           const std::vector<TarkhLayerMeta>& layers,
                                           uint32_t rot_block, uint64_t rht_table_offset, uint32_t rht_layer_stride) {
    TkexHeader hdr{};
    std::memcpy(hdr.magic, "TKEX0001", 8);
    hdr.version          = 2;
    hdr.n_layer          = (uint32_t)n_layer;
    hdr.n_expert         = (uint32_t)n_expert;
    hdr.n_embd           = (uint32_t)n_embd;
    hdr.n_ff             = (uint32_t)n_ff;
    hdr.n_shards         = 1;
    hdr.rot_block        = rot_block;
    hdr.rht_table_off_lo = (uint32_t)(rht_table_offset & 0xFFFFFFFFull);
    hdr.rht_table_off_hi = (uint32_t)(rht_table_offset >> 32);
    hdr.rht_layer_stride = rht_layer_stride;
    pwrite_all(fd, &hdr, sizeof(hdr), 0);

    std::vector<TkexLayerEntry> entries((size_t)n_layer);
    for (int32_t l = 0; l < n_layer; ++l) {
        entries[(size_t)l].gu_code     = (uint32_t)layers[(size_t)l].gu_code;
        entries[(size_t)l].d_code      = (uint32_t)layers[(size_t)l].d_code;
        entries[(size_t)l].blob_bytes  = layers[(size_t)l].layout.blob_bytes;
        entries[(size_t)l].file_offset = layers[(size_t)l].file_offset;
        entries[(size_t)l].shard_idx   = layers[(size_t)l].shard_idx;
        entries[(size_t)l].reserved    = 0;
    }
    pwrite_all(fd, entries.data(), entries.size() * sizeof(TkexLayerEntry), sizeof(TkexHeader));
}

void TarkhExpertFile::write_tkex_rht(int fd, uint64_t rht_table_offset, const uint8_t* rht_buf, size_t n_bytes) {
    if (n_bytes > 0) pwrite_all(fd, rht_buf, n_bytes, rht_table_offset);
}

void tarkh_cpu_layer_experts(CpuPool& pool,
                             const TarkhExpertLayout& L,
                             const std::function<const uint8_t*(int32_t)>& blob_of,
                             const float* x,
                             const int32_t* ids,
                             int T, int K,
                             float clamp,
                             const std::function<bool(int32_t)>& pick,
                             float* out_rows,
                             const TarkhLayerRht* rht) {
    // Group CPU-selected entries by distinct expert id so shared experts amortize weight reads across B tokens!
    struct Group {
        int32_t expert;
        int n;
        int entries[8];
        int toks[8];
    };
    Group groups[64];
    int ng = 0;
    for (int i = 0; i < T * K; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || !pick(e)) continue;
        int g = -1;
        for (int j = 0; j < ng; ++j) {
            if (groups[j].expert == e) { g = j; break; }
        }
        if (g < 0) {
            g = ng++;
            groups[g].expert = e;
            groups[g].n = 0;
        }
        if (groups[g].n < 8) {
            groups[g].entries[groups[g].n] = i;
            groups[g].toks[groups[g].n]    = i / K;
            ++groups[g].n;
        }
    }
    if (ng == 0) return;

    pool.run(ng, [&](int gi) {
        const Group& G = groups[gi];
        const uint8_t* blob = blob_of(G.expert);
        const float* xs[8];
        float* outs[8];
        for (int b = 0; b < G.n; ++b) {
            xs[b]   = x + (size_t)G.toks[b] * L.n_embd;
            outs[b] = out_rows + (size_t)G.entries[b] * L.n_embd;
        }
        tvq_cpu_expert_multi(L, blob, xs, G.n, clamp, outs, rht);
    });
}

}  // namespace kurhah::tarkh
