#include "arena.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "direct_file.h"
#include "ram_plan.h"

namespace kurhah {

namespace {
[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("arena: " + m); }
void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}
constexpr int kChunk = 16;                      // experts per read window (Strata: 16 experts per read, expert_source.cpp:4482)
constexpr uint64_t kCheckEvery = 512ull << 20;  // MemAvailable is sampled every 512 MiB (Strata's LoadProgress)
}  // namespace

namespace {
std::vector<std::string> block_prefixes(int64_t n_layer) {
    std::vector<std::string> v;
    for (int64_t l = 0; l < n_layer; ++l) v.push_back("blk." + std::to_string(l) + ".");
    return v;
}
}  // namespace

ExpertArena::ExpertArena(const Gguf& g, int64_t n_layer, int64_t n_expert, int64_t n_embd, int64_t n_ff)
    : ExpertArena(g, block_prefixes(n_layer), n_expert, n_embd, n_ff) {}

ExpertArena::ExpertArena(const Gguf& g, const std::vector<std::string>& prefix, int64_t n_expert, int64_t n_embd, int64_t n_ff)
    : g_(g), n_layer_((int64_t) prefix.size()), n_expert_(n_expert), prefix_(prefix) {
    if (n_expert > 32000) fail("expert count beyond the slot map");
    for (int64_t l = 0; l < n_layer_; ++l) {
        const std::string& p = prefix_[(size_t) l];
        const Tensor& gt = g.at(p + "ffn_gate_exps.weight");
        const Tensor& ut = g.at(p + "ffn_up_exps.weight");
        const Tensor& dt = g.at(p + "ffn_down_exps.weight");
        auto shape = [&](const Tensor& t, uint64_t a, uint64_t b) {
            if (t.ne.size() != 3 || t.ne[0] != a || t.ne[1] != b || t.ne[2] != (uint64_t) n_expert) fail(t.name + ": shape");
            if (t.bytes % (uint64_t) n_expert) fail(t.name + ": bytes not divisible by experts");
        };
        shape(gt, n_embd, n_ff);
        shape(ut, n_embd, n_ff);
        shape(dt, n_ff, n_embd);
        if (gt.type != ut.type) fail(p + ": gate and up types differ");
        ExpertLayer L;
        L.gate_type = gt.type, L.up_type = ut.type, L.down_type = dt.type;
        L.gate_bytes = gt.bytes / n_expert, L.up_bytes = ut.bytes / n_expert, L.down_bytes = dt.bytes / n_expert;
        L.blob_bytes = L.gate_bytes + L.up_bytes + L.down_bytes;
        L.offset = bytes_;
        bytes_ += L.blob_bytes * (uint64_t) n_expert;
        max_blob_ = std::max(max_blob_, L.blob_bytes);
        layers_.push_back(L);
        roles_.push_back({gt.shard, gt.offset, L.gate_bytes});
        roles_.push_back({ut.shard, ut.offset, L.up_bytes});
        roles_.push_back({dt.shard, dt.offset, L.down_bytes});
    }
    full_bytes_ = bytes_;
}

ExpertArena::ExpertArena(const Gguf& g, const std::string& tarkh_path, int64_t n_layer, int64_t n_expert, int64_t n_embd, int64_t n_ff)
    : g_(g), n_layer_(n_layer), n_expert_(n_expert), prefix_(block_prefixes(n_layer)) {
    if (n_expert > 32000) fail("expert count beyond the slot map");
    tarkh_file_ = std::make_unique<tarkh::TarkhExpertFile>();
    tarkh_file_->open(tarkh_path, n_layer, n_expert, n_embd, n_ff);
    for (int64_t l = 0; l < n_layer_; ++l) {
        const auto& tm = tarkh_file_->layer(l);
        ExpertLayer L;
        L.gate_type = 0x1000u + (uint32_t) tm.gu_code;
        L.up_type   = 0x1000u + (uint32_t) tm.gu_code;
        L.down_type = 0x1000u + (uint32_t) tm.d_code;
        L.gate_bytes = tm.layout.gate.total_bytes;
        L.up_bytes   = tm.layout.up.total_bytes;
        L.down_bytes = tm.layout.down.total_bytes;
        L.blob_bytes = tm.layout.blob_bytes;
        L.offset = bytes_;
        L.is_tarkh = true;
        L.tarkh_layout = tm.layout;
        bytes_ += L.blob_bytes * (uint64_t) n_expert;
        max_blob_ = std::max(max_blob_, L.blob_bytes);
        layers_.push_back(L);
        roles_.push_back({(int) tm.shard_idx, tm.file_offset, L.blob_bytes});
        roles_.push_back({0, tm.file_offset, 0});
        roles_.push_back({0, tm.file_offset, 0});
    }
    full_bytes_ = bytes_;
}

ExpertArena::~ExpertArena() {
    if (registered_) for (uint64_t at : reg_chunks_) cudaHostUnregister(base_ + at);
    if (base_ && alloc_pinned_) cudaFreeHost(base_);
    else if (base_) plat::unmap_anon(base_, bytes_);
}

void ExpertArena::set_cold(const std::vector<uint8_t>& cold) {
    if (base_) fail("set_cold after load");
    if (cold.size() != (size_t) (n_layer_ * n_expert_)) fail("set_cold: one flag per (layer, expert)");
    int64_t n = 0;
    for (uint8_t c : cold) n += c != 0;
    if (n == 0) return;
    slot_.assign(cold.size(), -1);
    at_.assign(cold.size(), -1);
    bytes_ = 0;
    for (int64_t l = 0; l < n_layer_; ++l) {
        int32_t s = 0;
        for (int64_t e = 0; e < n_expert_; ++e) {
            if (cold[(size_t) (l * n_expert_ + e)]) continue;
            slot_[(size_t) (l * n_expert_ + e)] = (int16_t) s;
            at_[(size_t) (l * n_expert_ + s)] = (int16_t) e;
            ++s;
        }
        if (s == 0) fail("layer " + std::to_string(l) + " has no resident expert");
        layers_[(size_t) l].offset = bytes_;
        bytes_ += layers_[(size_t) l].blob_bytes * (uint64_t) s;
        nslots_.push_back(s);
    }
    for (int64_t l = 0; l < n_layer_; ++l)   // slots past the resident ones: empty
        for (int64_t x = nslots_[(size_t) l]; x < n_expert_; ++x) at_[(size_t) (l * n_expert_ + x)] = -1;
    n_cold_ = n;
}

void ExpertArena::promote(int64_t l, int32_t c, int32_t v) {
    if (n_cold_ == 0 || !is_cold(l, c) || is_cold(l, v)) fail("promote: a cold expert takes the slot of a resident one");
    const int16_t s = slot_[(size_t) (l * n_expert_ + v)];
    slot_[(size_t) (l * n_expert_ + c)] = s;
    slot_[(size_t) (l * n_expert_ + v)] = -1;
    at_[(size_t) (l * n_expert_ + s)] = (int16_t) c;
}

int32_t ExpertArena::unassign(int64_t l, int32_t e) {
    if (n_cold_ == 0 || is_cold(l, e)) fail("unassign: a resident expert");
    const int16_t s = slot_[(size_t) (l * n_expert_ + e)];
    slot_[(size_t) (l * n_expert_ + e)] = -1;
    at_[(size_t) (l * n_expert_ + s)] = -1;
    return s;
}

void ExpertArena::assign(int64_t l, int32_t e, int32_t s) {
    if (n_cold_ == 0 || !is_cold(l, e) || s < 0 || s >= nslots_[(size_t) l] || at_[(size_t) (l * n_expert_ + s)] >= 0)
        fail("assign: a cold expert into an empty slot");
    slot_[(size_t) (l * n_expert_ + e)] = (int16_t) s;
    at_[(size_t) (l * n_expert_ + s)] = (int16_t) e;
}

uint64_t ExpertArena::cold_bytes() const {
    uint64_t b = 0;
    if (n_cold_ > 0)
        for (int64_t l = 0; l < n_layer_; ++l)
            for (int64_t e = 0; e < n_expert_; ++e)
                if (is_cold(l, (int32_t) e)) b += layers_[(size_t) l].blob_bytes;
    return b;
}

double ExpertArena::load(int threads) {
    ArenaLoadOptions o;
    o.threads = threads;
    TierOptions t;
    t.read_env();
    o.mode = t.load_mode;
    o.drop_cache = t.drop_cache;
    return load(o);
}

double ExpertArena::load(const ArenaLoadOptions& o) {
    if (base_) fail("already loaded");
    // KURHAH_ARENA_PIN=alloc: the driver allocates the arena already pinned (cudaHostAlloc: its own non-movable pages, no
    // page migration), then the files are read into it. The default (register) maps anonymous memory, fills it, then pins
    // it in 1 GiB chunks: at 108 GiB with ~12 GiB free the long-term pinning migrates pages for minutes at memory pressure
    // full 60-90 % (2026-10-20, margin 8 GiB), whatever the margin.
    {
        const char* pin = std::getenv("KURHAH_ARENA_PIN");
        alloc_pinned_ = pin ? std::strcmp(pin, "alloc") == 0 : o.pin_alloc;
    }
    if (alloc_pinned_) {
        void* a = nullptr;
        cuda_ok(cudaHostAlloc(&a, bytes_, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc of the arena");
        base_ = static_cast<uint8_t*>(a);
    } else {
        void* a = plat::map_anon(bytes_, /*lazy=*/true, /*huge=*/true);
        if (!a) fail("mmap of " + std::to_string(bytes_) + " bytes");
        base_ = static_cast<uint8_t*>(a);
    }
    stats_ = ArenaLoadStats{};
    stats_.mode = o.mode;
    stats_.available_start = read_meminfo().usable();
    stats_.min_available = stats_.available_start;
    const auto t0 = std::chrono::steady_clock::now();
    const int threads = std::max(1, o.threads);
    std::atomic<uint64_t> placed{0}, disk{0}, next_check{kCheckEvery};
    std::atomic<bool> stop{false};
    std::mutex mu;   // the sampled minimum and the first error
    std::string error;
    auto sample = [&](uint64_t at_bytes) {
        const uint64_t av = read_meminfo().usable();
        std::lock_guard<std::mutex> lk(mu);
        ++stats_.samples;
        stats_.min_available = std::min(stats_.min_available, av);
        if (o.floor_bytes && av < o.floor_bytes && error.empty()) {
            char b[256];
            std::snprintf(b, sizeof b, "stopped: MemAvailable %.1f GiB is below the %.1f GiB floor after %.1f GiB of experts",
                          (double) av / 1073741824.0, (double) o.floor_bytes / 1073741824.0, (double) at_bytes / 1073741824.0);
            error = b;
            stop = true;
        }
    };
    auto account = [&](uint64_t n) {
        const uint64_t now = placed.fetch_add(n) + n;
        uint64_t nc = next_check.load();
        while (now >= nc) {
            if (next_check.compare_exchange_weak(nc, nc + kCheckEvery)) { sample(now); nc += kCheckEvery; }
        }
    };
    std::vector<std::unique_ptr<DirectFile>> files;
    if (o.mode != 2 && !tarkh_file_)
        for (size_t s = 0; s < g_.n_shards(); ++s) files.push_back(std::make_unique<DirectFile>(g_.shard_path(s), o.mode == 0));
    // the work: a layer's experts in windows of kChunk; a thread takes the next window, reads each matrix's bytes of
    // its resident experts in one aligned read, and places them in their blobs
    struct Unit { int32_t l, e0; };
    std::vector<Unit> units;
    for (int64_t l = 0; l < n_layer_; ++l)
        for (int64_t e0 = 0; e0 < n_expert_; e0 += kChunk) {
            bool any = false;
            for (int64_t e = e0; e < std::min<int64_t>(n_expert_, e0 + kChunk); ++e) any |= !is_cold(l, (int32_t) e);
            if (any) units.push_back({(int32_t) l, (int32_t) e0});
        }
    uint64_t scratch_bytes = 0;
    for (int64_t l = 0; l < n_layer_; ++l)
        for (int r = 0; r < 3; ++r)
            scratch_bytes = std::max(scratch_bytes, ceil_sector(roles_[(size_t) l * 3 + r].bytes * kChunk) + 2 * kSector);
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            uint8_t* scratch = nullptr;
            try {
                if (o.mode != 2 && !tarkh_file_) {
                    scratch = static_cast<uint8_t*>(plat::alloc_aligned(kSector, scratch_bytes));
                    if (!scratch) throw std::runtime_error("scratch allocation");
                }
                for (size_t u; !stop.load() && (u = next.fetch_add(1)) < units.size();) {
                    const int64_t l = units[u].l;
                    const ExpertLayer& L = layers_[(size_t) l];
                    const int64_t e1 = std::min<int64_t>(n_expert_, units[u].e0 + kChunk);
                    const uint64_t blob_off[3] = {0, L.gate_bytes, L.gate_bytes + L.up_bytes};
                    uint64_t placed_here = 0;
                    // runs of consecutive resident experts: one aligned read each (the cold ones between are not read)
                    for (int64_t e = units[u].e0; e < e1;) {
                        if (is_cold(l, (int32_t) e)) { ++e; continue; }
                        int64_t last = e;
                        while (last + 1 < e1 && !is_cold(l, (int32_t) (last + 1))) ++last;
                        const int64_t first = e;
                        e = last + 1;
                        if (tarkh_file_) {
                            for (int64_t x = first; x <= last; ++x) {
                                uint8_t* dst = base_ + L.offset + (uint64_t) slot(l, (int32_t) x) * L.blob_bytes;
                                tarkh_file_->read_expert(l, (int32_t) x, dst);
                                placed_here += L.blob_bytes;
                                disk.fetch_add(L.blob_bytes);
                            }
                            continue;
                        }
                        for (int r = 0; r < 3; ++r) {
                            const RoleLoc rl = roles_[(size_t) l * 3 + (size_t) r];
                            if (o.mode == 2) {   // the previous loader: copy from the mapped file
                                const Tensor& tn = g_.at(prefix_[(size_t) l] + (r == 0 ? "ffn_gate_exps.weight" : r == 1 ? "ffn_up_exps.weight" : "ffn_down_exps.weight"));
                                for (int64_t x = first; x <= last; ++x) {
                                    std::memcpy(base_ + L.offset + (uint64_t) slot(l, (int32_t) x) * L.blob_bytes + blob_off[r],
                                                tn.data + (uint64_t) x * rl.bytes, rl.bytes);
                                    placed_here += rl.bytes;
                                }
                                continue;
                            }
                            const uint64_t b0 = rl.base + (uint64_t) first * rl.bytes, b1 = rl.base + (uint64_t) (last + 1) * rl.bytes;
                            const uint64_t w0 = floor_sector(b0), w1 = ceil_sector(b1);
                            DirectFile& f = *files[(size_t) rl.shard];
                            const uint64_t got = f.read_window(scratch, w0, w1 - w0);
                            disk.fetch_add(got);
                            if (w0 + got < b1) throw std::runtime_error("short read in " + f.path());
                            for (int64_t x = first; x <= last; ++x) {
                                std::memcpy(base_ + L.offset + (uint64_t) slot(l, (int32_t) x) * L.blob_bytes + blob_off[r],
                                            scratch + (rl.base + (uint64_t) x * rl.bytes - w0), rl.bytes);
                                placed_here += rl.bytes;
                            }
                        }
                    }
                    account(placed_here);
                }
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(mu);
                if (error.empty()) error = e.what();
                stop = true;
            }
            plat::free_aligned(scratch);
        });
    for (auto& th : pool) th.join();
    stats_.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stats_.disk_bytes = disk.load();
    stats_.copied_bytes = placed.load();
    for (const auto& f : files) stats_.fell_back |= f->fell_back();
    if (!error.empty()) {
        if (alloc_pinned_) cudaFreeHost(base_);
        else plat::unmap_anon(base_, bytes_);
        base_ = nullptr;
        fail(error);
    }
    // Pinned progressively (1 GiB chunks, a short pause between them): one cudaHostRegister of a 90 GB range holds the memory
    // system in reclaim for minutes (pressure full > 80 %, 2026-10-19); chunks keep the reclaim gentle. Under UVA the device alias
    // of every chunk is its host address; checked, since the kernels add offsets to one base.
    if (!alloc_pinned_) {
        const uint64_t chunk = 1ull << 30;
        // a chunk ends on an expert-slot boundary: a copy of one blob must not span two registrations
        auto chunk_end = [&](uint64_t at) {
            uint64_t end = std::min<uint64_t>(bytes_, at + chunk);
            if (end == bytes_) return end;
            for (int64_t l = n_layer_ - 1; l >= 0; --l) {
                const ExpertLayer& L = layers_[(size_t) l];
                if (L.offset > end) continue;
                const uint64_t b = L.blob_bytes;
                const uint64_t k = (end - L.offset + b - 1) / b;
                return std::min<uint64_t>(bytes_, L.offset + k * b);
            }
            return end;
        };
        for (uint64_t at = 0, e; at < bytes_; at = e) {
            e = chunk_end(at);
            const uint64_t n = e - at;
            cuda_ok(cudaHostRegister(base_ + at, n, cudaHostRegisterMapped | cudaHostRegisterPortable), "cudaHostRegister");
            reg_chunks_.push_back(at);
            void* dc = nullptr;
            cuda_ok(cudaHostGetDevicePointer(&dc, base_ + at, 0), "cudaHostGetDevicePointer");
            if (static_cast<uint8_t*>(dc) != base_ + at) fail("the device alias of the pinned arena is not its host address (no UVA)");
            if (bytes_ > 8 * chunk) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    registered_ = true;
    if (o.drop_cache)   // the files were read by O_DIRECT or buffered + fadvise; this also clears what an earlier reader left in the cache
        for (size_t s = 0; s < g_.n_shards(); ++s) plat::file_drop_cache_path(g_.shard_path(s));
    void* d = nullptr;
    cuda_ok(cudaHostGetDevicePointer(&d, base_, 0), "cudaHostGetDevicePointer");
    dev_ = static_cast<const uint8_t*>(d);
    return stats_.ms;
}

}  // namespace kurhah
