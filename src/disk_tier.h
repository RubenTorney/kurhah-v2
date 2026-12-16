// Kurhah: the disk tier's reader (docs/PLAN-TIER-DISQUE.fr.md, stage S1). A cold expert is read from the model files, one
// request per matrix (gate, up, down: three aligned windows of 4 KiB, so three reads of ~0.7 MB), straight into a slot of
// a pinned staging ring where the CPU's expert kernels read it in place: the bytes are never copied by the host and never
// converted. The ring is GPU-visible (cudaHostRegister mapped) so a later stage can let the GPU read a landed slot.
//
// One issuer: the thread that made the tier submits and reaps (io_uring, SINGLE_ISSUER; no kernel polling thread), so the
// tier adds no thread. At most `depth` reads are in flight; `reserve` of them are kept for the reads a layer waits on
// (critical): speculative reads only fill the rest. Without io_uring (the kernel refuses it) one I/O thread does blocking
// preads of the same windows. Not thread-safe: one caller.
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "arena.h"
#include "direct_file.h"
#include "ram_plan.h"

namespace kurhah {

class DiskTier {
public:
    // Opens the shards (O_DIRECT, buffered fallback), allocates and pins the ring, sets up the ring of requests.
    DiskTier(const ExpertArena& arena, const TierOptions& o);
    ~DiskTier();
    DiskTier(const DiskTier&) = delete;
    DiskTier& operator=(const DiskTier&) = delete;

    struct Blob {   // an expert's three matrices where they landed; gate < up < down in memory
        const uint8_t* gate = nullptr;
        const uint8_t* up = nullptr;
        const uint8_t* down = nullptr;
    };
    // The pinned ring's size for `slots` slots (the RAM plan counts it before the tier exists).
    static uint64_t ring_bytes_for(const ExpertArena& arena, int slots);
    // Queues the three reads of cold expert (layer, expert) into a free ring slot and returns the slot, or -1 when the
    // ring is full. critical: a layer waits for it. Does not wait.
    int request(int64_t layer, int32_t expert, bool critical);
    // Submits what the depth allows and collects what has completed. Non-blocking.
    void pump();
    // True once all three matrices of the slot have landed (pumps first). Throws on a failed read.
    bool done(int slot);
    // Spins (pumping) until the slot has landed.
    void wait(int slot);
    Blob blob(int slot) const;
    void release(int slot);
    // Speculative reads (S2): a read nobody wants any more is dropped (queued reads are removed; one in flight lets the slot
    // go once it has landed), and one that a layer now waits for moves to the critical queue.
    void cancel(int slot);
    void prioritize(int slot);
    // The GPU's alias of a pointer into the ring (blob() pointers), and whether every matrix of every layer starts 16-byte
    // aligned inside the ring so the GPU can copy it in 16-byte loads
    const uint8_t* to_device(const uint8_t* host) const { return ring_dev_ + (host - ring_); }
    bool gpu_readable() const { return gpu_ok_; }
    int free_slots() const { return (int) free_.size(); }
    int ring_slots() const { return slots_; }
    uint64_t ring_bytes() const { return ring_bytes_; }
    uint64_t slot_bytes() const { return slot_bytes_; }
    const uint8_t* ring_base() const { return ring_; }
    const uint8_t* ring_device() const { return ring_dev_; }   // the GPU's alias of the ring
    bool using_uring() const { return uring_fd_ >= 0; }
    bool direct() const;
    const char* mode() const;
    int in_flight() const { return inflight_; }
    int max_in_flight() const { return max_inflight_; }          // highest seen (tests)
    int max_spec_in_flight() const { return max_spec_inflight_; }
    int depth() const { return o_.depth; }
    void set_depth(int d) { o_.depth = std::max(1, std::min(d, 32)); }
    int reserve() const { return std::max(0, std::min(o_.reserve, o_.depth - 1)); }   // reads kept for the critical ones
    void reset_max() { max_inflight_ = inflight_; max_spec_inflight_ = inflight_spec_; }

    // counters, cumulative
    struct Stats {
        uint64_t experts = 0;         // cold experts requested
        uint64_t critical = 0;
        uint64_t reads = 0;           // matrix reads completed
        uint64_t window_bytes = 0;    // bytes read from the files (aligned windows)
        uint64_t useful_bytes = 0;    // the experts' bytes inside them
        uint64_t layer_waits = 0;     // layer-windows that waited for cold experts
        uint64_t wait_us = 0;         // host time spent waiting for them
    };
    const Stats& stats() const { return stats_; }
    // note one layer-window's wait for cold experts (the caller times it)
    void note_wait(double us);
    // p50 / p95 / max (microseconds) of the samples since `from` (an index returned by lat_mark()), then nothing is
    // consumed: the samples stay for the cumulative figures
    struct Pct { double p50 = 0, p95 = 0, max = 0, mean = 0; size_t n = 0; };
    size_t lat_mark() const { return lat_.size(); }
    size_t wait_mark() const { return wait_.size(); }
    Pct read_latency(size_t from = 0) const;    // request -> all three matrices landed, per expert
    Pct layer_wait(size_t from = 0) const;      // per layer-window wait

private:
    struct Read {
        int slot, role;
        int shard;
        uint64_t off, len, need;   // window offset / length (sector multiples) and the valid bytes needed from its start
        uint8_t* dst;
        bool critical;
    };
    struct SlotState {
        int pending = 0;
        bool failed = false;
        int64_t layer = -1;
        int32_t expert = -1;
        uint64_t t0 = 0;
        uint32_t skip[3] = {0, 0, 0};
        bool ready = false;
        bool used = false;
        bool cancelled = false;
    };
    void submit_queued();
    void reap();
    void complete(const Read& r, long res);
    void io_thread();
    bool setup_uring();
    void teardown_uring();
    int ring_enter(unsigned to_submit, unsigned min_complete, unsigned flags);
    void push_sqe(const Read& r);

    const ExpertArena& A_;
    TierOptions o_;
    std::vector<std::unique_ptr<DirectFile>> files_;
    uint8_t* ring_ = nullptr;
    const uint8_t* ring_dev_ = nullptr;
    uint64_t ring_bytes_ = 0, slot_bytes_ = 0, area_[4] = {0, 0, 0, 0};
    int slots_ = 0;
    bool registered_ = false;
    bool gpu_ok_ = true;
    std::vector<SlotState> st_;
    std::vector<int> free_;
    std::deque<Read> q_crit_, q_spec_;
    std::vector<Read> reads_;     // io_uring: the read behind each user_data (slot * 4 + role)
    int inflight_ = 0, inflight_spec_ = 0, max_inflight_ = 0, max_spec_inflight_ = 0;
    Stats stats_;
    std::vector<float> lat_, wait_;
    // io_uring
    int uring_fd_ = -1;
    bool fixed_buffers_ = false;
    void* sq_map_ = nullptr; size_t sq_map_len_ = 0;
    void* cq_map_ = nullptr; size_t cq_map_len_ = 0;
    void* sqe_map_ = nullptr; size_t sqe_map_len_ = 0;
    unsigned *sq_head_ = nullptr, *sq_tail_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
    unsigned *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
    void* sqes_ = nullptr;
    void* cqes_ = nullptr;
    unsigned sq_entries_ = 0;
    unsigned unsubmitted_ = 0;
    // the pread thread
    std::thread io_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Read> io_q_;
    std::vector<std::pair<Read, long>> io_done_;
    bool io_stop_ = false;
};

}  // namespace kurhah
