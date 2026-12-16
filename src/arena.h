// Kurhah: the routed experts of every layer in one page-locked host arena, one contiguous blob per expert.
// Layout (the same as Strata's native experts v3): layer by layer, expert by expert, [gate | up | down] of that expert,
// in the GGUF's own block encoding. Nothing is converted.
//
// With a RAM budget (set_cold) the arena holds only the resident experts, packed layer by layer in expert order; the
// others are cold: read from the model files on demand by the disk tier (disk_tier.h). Without cold experts the layout
// is the unchanged one (slot = expert id).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "tarkh_expert_file.h"

namespace kurhah {

struct ExpertLayer {
    uint32_t gate_type = 0, up_type = 0, down_type = 0;
    uint64_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;  // one expert's slice of each matrix
    uint64_t blob_bytes = 0;                                // gate + up + down
    uint64_t offset = 0;                                    // of slot 0 in the arena
    bool is_tarkh = false;                                  // true when backed by TARKH001 TVQ blobs
    tarkh::TarkhExpertLayout tarkh_layout{};                // exact per-matrix offsets & TvqCodes
};

// How the arena was loaded (kurhah-serve prints it; the report quotes it)
struct ArenaLoadStats {
    double ms = 0;
    uint64_t disk_bytes = 0;      // read from the files (windows, padding included)
    uint64_t copied_bytes = 0;    // expert bytes placed in the arena
    uint64_t min_available = 0;   // the lowest MemAvailable sampled during the load (every 512 MiB)
    uint64_t available_start = 0;
    int mode = 0;                 // 0 O_DIRECT, 1 buffered + fadvise, 2 mapped memcpy
    bool fell_back = false;       // O_DIRECT was refused: buffered + fadvise
    int samples = 0;
};

struct ArenaLoadOptions {
    int threads = 12;
    int mode = 0;                 // see ArenaLoadStats::mode
    uint64_t floor_bytes = 0;     // stop cleanly when MemAvailable falls below this (0: no check)
    bool pin_alloc = false;       // allocate the arena pinned (cudaHostAlloc) instead of mapping, filling, then pinning in chunks;
                                  // KURHAH_ARENA_PIN=alloc|register overrides. DeepSeek sets it (108 GiB arenas: no page migration).
    bool drop_cache = false;      // after the copy, posix_fadvise(DONTNEED) on every GGUF shard: the page cache of the files the arena was
                                  // just copied from no longer competes with the budget (--arena-drop-cache, KURHAH_ARENA_DROP_CACHE=1).
                                  // Pages mapped by the process (the dense weights) are skipped by the kernel; a hint, never an error.
};

class ExpertArena {
public:
    // Sizes everything from the GGUF before allocating; throws on any shape or type inconsistency.
    ExpertArena(const Gguf& g, int64_t n_layer, int64_t n_expert, int64_t n_embd, int64_t n_ff);
    // The same for a model whose expert layers are not blocks 0..n-1: arena layer i reads the tensors "<prefix[i]>ffn_gate_exps.weight"
    // (and _up_, _down_); prefix[i] is e.g. "blk.3.". Layers may differ in expert types and in bytes (gate and up share a type).
    ExpertArena(const Gguf& g, const std::vector<std::string>& prefix, int64_t n_expert, int64_t n_embd, int64_t n_ff);
    // Hybrid GGUF + TARKH001 TVQ sidecar (`TKEX0001`): loads routed experts directly from `tarkh_path`.
    ExpertArena(const Gguf& g, const std::string& tarkh_path, int64_t n_layer, int64_t n_expert, int64_t n_embd, int64_t n_ff);
    bool is_tarkh() const { return tarkh_file_ != nullptr; }
    const tarkh::TarkhExpertFile* tarkh_file() const { return tarkh_file_.get(); }
    ~ExpertArena();
    ExpertArena(const ExpertArena&) = delete;
    ExpertArena& operator=(const ExpertArena&) = delete;

    // Before load(): the experts that stay on the disk (n_layer * n_expert flags, 1 = cold). The arena shrinks to the
    // resident experts. Every layer keeps at least one resident expert.
    void set_cold(const std::vector<uint8_t>& cold);
    bool has_cold() const { return n_cold_ > 0; }
    int64_t n_cold() const { return n_cold_; }
    uint64_t cold_bytes() const;   // the bytes of the experts that stay on the disk (0 without a cold set)
    bool is_cold(int64_t l, int32_t e) const { return n_cold_ > 0 && slot_[(size_t) (l * n_expert_ + e)] < 0; }
    // the arena slot of a resident expert (-1: cold) and the expert in a slot of the layer
    int32_t slot(int64_t l, int32_t e) const { return n_cold_ > 0 ? slot_[(size_t) (l * n_expert_ + e)] : e; }
    int32_t expert_at(int64_t l, int32_t slot) const { return n_cold_ > 0 ? at_[(size_t) (l * n_expert_ + slot)] : slot; }

    // Promotion (between windows only): cold expert `c` takes the arena slot of resident expert `v` of the layer, which
    // becomes cold. The caller has copied c's bytes into host_blob_rw(l, v) first.
    void promote(int64_t l, int32_t c, int32_t v);
    // Exclusive RAM tier (S2): the slots of a layer follow the experts the RAM should hold. unassign() empties the slot of a
    // resident expert (it is cold from then on) and returns the slot; assign() puts an expert into an empty slot (the caller
    // has written its bytes there first). A slot is empty while at(l, s) < 0. Between windows only, with the GPU not reading.
    int32_t layer_slots(int64_t l) const { return n_cold_ > 0 ? nslots_[(size_t) l] : (int32_t) n_expert_; }
    int32_t unassign(int64_t l, int32_t e);
    void assign(int64_t l, int32_t e, int32_t s);
    uint8_t* slot_ptr_rw(int64_t l, int32_t s) { return base_ + layers_[(size_t) l].offset + (uint64_t) s * layers_[(size_t) l].blob_bytes; }
    const uint8_t* slot_device(int64_t l, int32_t s) const { return dev_ + layers_[(size_t) l].offset + (uint64_t) s * layers_[(size_t) l].blob_bytes; }
    uint8_t* host_blob_rw(int64_t l, int32_t e) { return const_cast<uint8_t*>(host_blob(l, e)); }

    uint64_t bytes() const { return bytes_; }            // the pinned arena (resident experts)
    uint64_t full_bytes() const { return full_bytes_; }  // every expert
    // Allocates (anonymous, transparent huge pages), reads the resident experts' blobs, then page-locks the arena for
    // the GPU (mapped). Returns the load time in ms. The default options read the model files with O_DIRECT.
    double load(int threads);
    double load(const ArenaLoadOptions& o);
    const ArenaLoadStats& load_stats() const { return stats_; }
    const ExpertLayer& layer(int64_t l) const { return layers_[(size_t) l]; }
    // the blob of a resident expert (host pointer / device alias); nullptr for a cold one
    const uint8_t* host_blob(int64_t l, int32_t e) const { return blob_ptr(base_, l, e); }
    const uint8_t* device_blob(int64_t l, int32_t e) const { return blob_ptr(dev_, l, e); }
    // the arena's base and a layer's first slot (device alias): the bases the kernels' offsets are taken from
    const uint8_t* device_base() const { return dev_; }
    const uint8_t* layer_base(int64_t l) const { return dev_ + layers_[(size_t) l].offset; }
    // The device-table offset of a cold expert: a value no arena or VRAM pointer takes (cache_base + offset = this
    // address), recognised by the planning kernel. `idx` = layer * n_expert + expert.
    static constexpr uint64_t kColdBase = 0xFFFFFFFF00000000ull;
    static uint64_t cold_address(size_t idx) { return kColdBase + idx; }
    uint64_t max_blob() const { return max_blob_; }
    int64_t n_expert() const { return n_expert_; }
    int64_t n_layer() const { return n_layer_; }
    // where the blob of (layer, role) lives in the model files: shard, absolute offset of expert 0, bytes per expert
    struct RoleLoc { int shard = 0; uint64_t base = 0; uint64_t bytes = 0; };
    RoleLoc role(int64_t l, int r) const { return roles_[(size_t) l * 3 + (size_t) r]; }
    const Gguf& gguf() const { return g_; }

private:
    const uint8_t* blob_ptr(const uint8_t* b, int64_t l, int32_t e) const {
        const int32_t s = slot(l, e);
        return s < 0 ? nullptr : b + layers_[(size_t) l].offset + (uint64_t) s * layers_[(size_t) l].blob_bytes;
    }
    const Gguf& g_;
    int64_t n_layer_, n_expert_;
    std::vector<ExpertLayer> layers_;
    std::vector<RoleLoc> roles_;
    std::vector<std::string> prefix_;   // per arena layer: the tensor-name prefix ("blk.N.")
    std::vector<int16_t> slot_, at_;   // only with cold experts
    std::vector<int32_t> nslots_;      // slots per layer (only with cold experts)
    int64_t n_cold_ = 0;
    uint64_t bytes_ = 0, full_bytes_ = 0, max_blob_ = 0;
    uint8_t* base_ = nullptr;
    const uint8_t* dev_ = nullptr;
    bool registered_ = false;
    bool alloc_pinned_ = false;          // KURHAH_ARENA_PIN=alloc: the arena is cudaHostAlloc memory (pinned at allocation, no page migration)
    std::vector<uint64_t> reg_chunks_;   // offsets of the pinned chunks
    ArenaLoadStats stats_;
    std::unique_ptr<tarkh::TarkhExpertFile> tarkh_file_;
};

}  // namespace kurhah
