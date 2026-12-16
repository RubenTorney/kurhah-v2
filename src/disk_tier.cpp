#include "disk_tier.h"

#include <cuda_runtime.h>
#include <immintrin.h>
#if defined(__linux__)
#include <linux/io_uring.h>
#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)   // Linux 6.0; older kernel headers (Ubuntu 22.04's) lack it, and an older
#endif                                          // kernel answers EINVAL, which setup_uring() already falls back from
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#define KURHAH_HAVE_URING 1   // raw io_uring syscalls (no liburing); Windows reads through the I/O thread (docs/WINDOWS-PORT.en.md)
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace kurhah {

namespace {
[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("disk tier: " + m); }
uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

uint64_t DiskTier::ring_bytes_for(const ExpertArena& arena, int slots) {
    uint64_t mx[3] = {0, 0, 0}, slot = 0;
    for (int64_t l = 0; l < arena.n_layer(); ++l)
        for (int r = 0; r < 3; ++r) mx[r] = std::max(mx[r], arena.role(l, r).bytes);
    for (int r = 0; r < 3; ++r) slot += ceil_sector(mx[r]) + kSector;
    return slot * (uint64_t) std::max(8, slots);
}

DiskTier::DiskTier(const ExpertArena& arena, const TierOptions& o) : A_(arena), o_(o) {
    if (A_.is_tarkh() && A_.tarkh_file()) {
        for (size_t s = 0; s < A_.tarkh_file()->n_shards(); ++s)
            files_.push_back(std::make_unique<DirectFile>(A_.tarkh_file()->shard_path(s), o_.direct_read));
    } else {
        const Gguf& g = A_.gguf();
        for (size_t s = 0; s < g.n_shards(); ++s) files_.push_back(std::make_unique<DirectFile>(g.shard_path(s), o_.direct_read));
    }
    // slot layout: three windows, each as large as the biggest matrix of any layer plus the alignment slack
    uint64_t mx[3] = {0, 0, 0};
    for (int64_t l = 0; l < A_.n_layer(); ++l)
        for (int r = 0; r < 3; ++r) mx[r] = std::max(mx[r], A_.role(l, r).bytes);
    uint64_t at = 0;
    for (int r = 0; r < 3; ++r) {
        area_[r] = at;
        at += ceil_sector(mx[r]) + kSector;
    }
    area_[3] = at;
    for (int64_t l = 0; l < A_.n_layer(); ++l)
        for (int r = 0; r < 3; ++r) {
            const ExpertArena::RoleLoc rl = A_.role(l, r);
            gpu_ok_ &= rl.base % 16 == 0 && rl.bytes % 16 == 0;
        }
    slot_bytes_ = at;
    slots_ = std::max(8, o_.ring_slots);
    ring_bytes_ = slot_bytes_ * (uint64_t) slots_;
    void* a = plat::map_anon(ring_bytes_, /*lazy=*/false, /*huge=*/true);
    if (!a) fail("mmap of the staging ring");
    ring_ = static_cast<uint8_t*>(a);
    std::memset(ring_, 0, ring_bytes_);   // faults the pages in now, not on the first cold layer
    if (cudaHostRegister(ring_, ring_bytes_, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
        cudaGetLastError();
        fail("cudaHostRegister of the staging ring");
    }
    registered_ = true;
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, ring_, 0) != cudaSuccess) fail("device alias of the staging ring");
    ring_dev_ = static_cast<const uint8_t*>(d);
    st_.assign((size_t) slots_, SlotState{});
    for (int i = slots_ - 1; i >= 0; --i) free_.push_back(i);
    reads_.resize((size_t) slots_ * 4);
    lat_.reserve(1 << 16);
    wait_.reserve(1 << 16);
    o_.depth = std::max(1, std::min(o_.depth, 32));
    if (!(o_.io_uring && setup_uring())) {
        io_ = std::thread([this] { io_thread(); });
    }
}

DiskTier::~DiskTier() {
    // nothing may still write into the ring
    const auto t0 = now_ns();
    while (inflight_ > 0 && now_ns() - t0 < 5'000'000'000ull) { reap(); _mm_pause(); }
    if (io_.joinable()) {
        { std::lock_guard<std::mutex> lk(mu_); io_stop_ = true; }
        cv_.notify_all();
        io_.join();
    }
    teardown_uring();
    if (registered_) cudaHostUnregister(ring_);
    if (ring_) plat::unmap_anon(ring_, ring_bytes_);
}

bool DiskTier::direct() const {
    for (const auto& f : files_) if (!f->direct()) return false;
    return !files_.empty();
}

const char* DiskTier::mode() const {
    if (uring_fd_ >= 0) return direct() ? "io_uring O_DIRECT" : "io_uring buffered+fadvise";
    return direct() ? "pread thread O_DIRECT" : "pread thread buffered+fadvise";
}

// ---- io_uring (raw syscalls: no liburing on this machine)

#if defined(KURHAH_HAVE_URING)
bool DiskTier::setup_uring() {
    io_uring_params p{};
    p.flags = IORING_SETUP_SINGLE_ISSUER;
    int fd = (int) syscall(__NR_io_uring_setup, 32, &p);
    if (fd < 0 && errno == EINVAL) {   // a kernel without single issuer
        p = io_uring_params{};
        fd = (int) syscall(__NR_io_uring_setup, 32, &p);
    }
    if (fd < 0) return false;
    uring_fd_ = fd;
    sq_entries_ = p.sq_entries;
    sq_map_len_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_map_len_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single) sq_map_len_ = cq_map_len_ = std::max(sq_map_len_, cq_map_len_);
    sq_map_ = mmap(nullptr, sq_map_len_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (sq_map_ == MAP_FAILED) { sq_map_ = nullptr; teardown_uring(); return false; }
    if (single) cq_map_ = sq_map_;
    else {
        cq_map_ = mmap(nullptr, cq_map_len_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (cq_map_ == MAP_FAILED) { cq_map_ = nullptr; teardown_uring(); return false; }
    }
    sqe_map_len_ = p.sq_entries * sizeof(io_uring_sqe);
    sqe_map_ = mmap(nullptr, sqe_map_len_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sqe_map_ == MAP_FAILED) { sqe_map_ = nullptr; teardown_uring(); return false; }
    auto at = [](void* base, unsigned off) { return reinterpret_cast<unsigned*>(static_cast<char*>(base) + off); };
    sq_head_ = at(sq_map_, p.sq_off.head);
    sq_tail_ = at(sq_map_, p.sq_off.tail);
    sq_mask_ = at(sq_map_, p.sq_off.ring_mask);
    sq_array_ = at(sq_map_, p.sq_off.array);
    cq_head_ = at(cq_map_, p.cq_off.head);
    cq_tail_ = at(cq_map_, p.cq_off.tail);
    cq_mask_ = at(cq_map_, p.cq_off.ring_mask);
    sqes_ = sqe_map_;
    cqes_ = static_cast<char*>(cq_map_) + p.cq_off.cqes;
    // the ring registered as one fixed buffer: the reads need no page pinning of their own
    iovec iov{ring_, (size_t) ring_bytes_};
    fixed_buffers_ = syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0;
    return true;
}

void DiskTier::teardown_uring() {
    if (sqe_map_) munmap(sqe_map_, sqe_map_len_);
    if (cq_map_ && cq_map_ != sq_map_) munmap(cq_map_, cq_map_len_);
    if (sq_map_) munmap(sq_map_, sq_map_len_);
    sqe_map_ = cq_map_ = sq_map_ = nullptr;
    if (uring_fd_ >= 0) close(uring_fd_);
    uring_fd_ = -1;
}

int DiskTier::ring_enter(unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int) syscall(__NR_io_uring_enter, uring_fd_, to_submit, min_complete, flags, nullptr, 0);
}

void DiskTier::push_sqe(const Read& r) {
    const unsigned tail = *sq_tail_;
    const unsigned idx = tail & *sq_mask_;
    io_uring_sqe* sqe = static_cast<io_uring_sqe*>(sqes_) + idx;
    std::memset(sqe, 0, sizeof *sqe);
    sqe->opcode = fixed_buffers_ ? IORING_OP_READ_FIXED : IORING_OP_READ;
    sqe->fd = files_[(size_t) r.shard]->fd();
    sqe->off = r.off;
    sqe->addr = (uint64_t) (uintptr_t) r.dst;
    sqe->len = (uint32_t) r.len;
    sqe->buf_index = 0;
    sqe->user_data = (uint64_t) r.slot * 4 + (uint64_t) r.role;
    sq_array_[idx] = idx;
    __atomic_store_n(sq_tail_, tail + 1, __ATOMIC_RELEASE);
    ++unsubmitted_;
}
constexpr unsigned kEnterGetEvents = IORING_ENTER_GETEVENTS;
#else
// no io_uring: the pread-thread path of this file does the reads. (Windows: IoRing or overlapped reads are a later step.)
bool DiskTier::setup_uring() { return false; }
void DiskTier::teardown_uring() {}
int DiskTier::ring_enter(unsigned, unsigned, unsigned) { return -1; }
void DiskTier::push_sqe(const Read&) {}
constexpr unsigned kEnterGetEvents = 0;
#endif

// ---- the queue

int DiskTier::request(int64_t layer, int32_t expert, bool critical) {
    if (free_.empty()) return -1;
    const int slot = free_.back();
    free_.pop_back();
    SlotState& s = st_[(size_t) slot];
    s = SlotState{};
    s.used = true;
    const int n_roles = A_.is_tarkh() ? 1 : 3;
    s.pending = n_roles;
    s.layer = layer;
    s.expert = expert;
    s.t0 = now_ns();
    for (int r = 0; r < n_roles; ++r) {
        const ExpertArena::RoleLoc rl = A_.role(layer, r);
        const uint64_t off = rl.base + (uint64_t) expert * rl.bytes;
        Read rd;
        rd.slot = slot;
        rd.role = r;
        rd.shard = rl.shard;
        const uint64_t w0 = floor_sector(off), w1 = ceil_sector(off + rl.bytes);
        rd.off = w0;
        rd.len = w1 - w0;
        s.skip[r] = (uint32_t) (off - w0);
        rd.need = off + rl.bytes - w0;
        rd.dst = ring_ + (uint64_t) slot * slot_bytes_ + area_[r];
        rd.critical = critical;
        if (rd.len > area_[r + 1] - area_[r]) fail("a matrix window larger than its ring area");
        (critical ? q_crit_ : q_spec_).push_back(rd);
    }
    ++stats_.experts;
    if (critical) ++stats_.critical;
    submit_queued();
    return slot;
}

void DiskTier::submit_queued() {
    auto limit_for = [&](bool critical) { return critical ? o_.depth : o_.depth - reserve(); };
    auto take = [&](std::deque<Read>& q) {
        while (!q.empty() && inflight_ < limit_for(q.front().critical)) {
            Read rd = q.front();
            q.pop_front();
            if (uring_fd_ >= 0) {
                reads_[(size_t) rd.slot * 4 + (size_t) rd.role] = rd;
                push_sqe(rd);
            } else {
                std::lock_guard<std::mutex> lk(mu_);
                io_q_.push_back(rd);
            }
            ++inflight_;
            max_inflight_ = std::max(max_inflight_, inflight_);
            if (!rd.critical) { ++inflight_spec_; max_spec_inflight_ = std::max(max_spec_inflight_, inflight_spec_); }
        }
    };
    take(q_crit_);
    take(q_spec_);
    if (uring_fd_ >= 0) {
        while (unsubmitted_ > 0) {
            const int n = ring_enter(unsubmitted_, 0, 0);
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EBUSY) continue;
                fail(std::string("io_uring_enter: ") + std::strerror(errno));
            }
            unsubmitted_ -= (unsigned) n;
        }
    } else {
        cv_.notify_one();
    }
}

void DiskTier::complete(const Read& r, long res) {
    --inflight_;
    if (!r.critical) --inflight_spec_;
    SlotState& s = st_[(size_t) r.slot];
    if (res == -EAGAIN || res == -EINTR) {   // try again
        (r.critical ? q_crit_ : q_spec_).push_front(r);
        return;
    }
    if (res < 0) {
        s.failed = true;
        std::fprintf(stderr, "kurhah disk tier: read of layer %lld expert %d failed: %s\n", (long long) s.layer, s.expert,
                     std::strerror((int) -res));
    } else if ((uint64_t) res < r.need) {
        s.failed = true;
        std::fprintf(stderr, "kurhah disk tier: short read (%ld of %llu bytes) for layer %lld expert %d\n", res,
                     (unsigned long long) r.need, (long long) s.layer, s.expert);
    }
    if (!files_[(size_t) r.shard]->direct()) files_[(size_t) r.shard]->drop(r.off, r.len);   // buffered fallback
    ++stats_.reads;
    stats_.window_bytes += r.len;
    const ExpertArena::RoleLoc rl = A_.role(s.layer, r.role);
    stats_.useful_bytes += rl.bytes;
    if (--s.pending == 0 && s.cancelled) {   // nobody wants it any more
        s.used = false;
        s.ready = false;
        s.cancelled = false;
        free_.push_back(r.slot);
        return;
    }
    if (s.pending == 0 && !s.failed) {
        s.ready = true;
        if (lat_.size() < (1u << 22)) lat_.push_back((float) ((now_ns() - s.t0) / 1000.0));
    }
}

void DiskTier::cancel(int slot) {
    SlotState& s = st_[(size_t) slot];
    if (!s.used) return;
    for (std::deque<Read>* q : {&q_crit_, &q_spec_})
        for (auto it = q->begin(); it != q->end();) {
            if (it->slot == slot) { it = q->erase(it); --s.pending; }
            else ++it;
        }
    if (s.pending == 0) {
        s.used = false;
        s.ready = false;
        s.cancelled = false;
        free_.push_back(slot);
    } else {
        s.cancelled = true;
    }
}

void DiskTier::prioritize(int slot) {
    for (auto it = q_spec_.begin(); it != q_spec_.end();) {
        if (it->slot == slot) {
            Read rd = *it;
            rd.critical = true;
            it = q_spec_.erase(it);
            q_crit_.push_back(rd);
        } else {
            ++it;
        }
    }
    submit_queued();
}

void DiskTier::reap() {
#if defined(KURHAH_HAVE_URING)
    if (uring_fd_ >= 0) {
        unsigned head = *cq_head_;
        const unsigned tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        while (head != tail) {
            const io_uring_cqe* c = static_cast<io_uring_cqe*>(cqes_) + (head & *cq_mask_);
            const uint64_t ud = c->user_data;
            const long res = c->res;
            ++head;
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
            complete(reads_[(size_t) ud], res);
        }
    } else
#endif
    {
        std::vector<std::pair<Read, long>> got;
        {
            std::lock_guard<std::mutex> lk(mu_);
            got.swap(io_done_);
        }
        for (auto& [r, res] : got) complete(r, res);
    }
}

void DiskTier::pump() {
    reap();
    submit_queued();
}

bool DiskTier::done(int slot) {
    SlotState& s = st_[(size_t) slot];
    if (!s.ready && !s.failed) pump();
    if (s.failed && s.pending == 0) fail("a read of the staging ring failed (see above)");
    return s.ready;
}

void DiskTier::wait(int slot) {
    SlotState& s = st_[(size_t) slot];
    const uint64_t t0 = now_ns();
    unsigned spins = 0;
    while (!done(slot)) {
        _mm_pause();
        // the kernel posts a completion from task work; a thread that stays in user space is kicked by it, and this
        // call (a no-op when nothing is due) makes sure it runs
        if (uring_fd_ >= 0 && (++spins & 15u) == 0) ring_enter(0, 0, kEnterGetEvents);
        if ((spins & 0xFFFFu) == 0 && now_ns() - t0 > 10'000'000'000ull) fail("a read did not complete in 10 s");
    }
    (void) s;
}

DiskTier::Blob DiskTier::blob(int slot) const {
    const SlotState& s = st_[(size_t) slot];
    const uint8_t* b = ring_ + (uint64_t) slot * slot_bytes_;
    if (A_.is_tarkh()) {
        const ExpertLayer& X = A_.layer(s.layer);
        const uint8_t* p = b + area_[0] + s.skip[0];
        return {p, p + X.gate_bytes, p + X.gate_bytes + X.up_bytes};
    }
    return {b + area_[0] + s.skip[0], b + area_[1] + s.skip[1], b + area_[2] + s.skip[2]};
}

void DiskTier::release(int slot) {
    SlotState& s = st_[(size_t) slot];
    if (!s.used) return;
    if (s.pending != 0) fail("a ring slot released with reads in flight");
    s.used = false;
    s.ready = false;
    free_.push_back(slot);
}

void DiskTier::note_wait(double us) {
    ++stats_.layer_waits;
    stats_.wait_us += (uint64_t) us;
    if (wait_.size() < (1u << 22)) wait_.push_back((float) us);
}

namespace {
DiskTier::Pct pct(const std::vector<float>& v, size_t from) {
    DiskTier::Pct p;
    if (from >= v.size()) return p;
    std::vector<float> s(v.begin() + (long) from, v.end());
    std::sort(s.begin(), s.end());
    p.n = s.size();
    p.p50 = s[s.size() / 2];
    p.p95 = s[std::min(s.size() - 1, (size_t) (s.size() * 0.95))];
    p.max = s.back();
    double sum = 0;
    for (float x : s) sum += x;
    p.mean = sum / (double) s.size();
    return p;
}
}  // namespace

DiskTier::Pct DiskTier::read_latency(size_t from) const { return pct(lat_, from); }
DiskTier::Pct DiskTier::layer_wait(size_t from) const { return pct(wait_, from); }

// ---- the fallback: one thread, blocking preads of the same windows

void DiskTier::io_thread() {
    for (;;) {
        Read r;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return io_stop_ || !io_q_.empty(); });
            if (io_q_.empty()) return;
            r = io_q_.front();
            io_q_.pop_front();
        }
        long res;
        try {
            res = (long) files_[(size_t) r.shard]->read_window(r.dst, r.off, r.len);
        } catch (const std::exception&) {
            res = -EIO;
        }
        std::lock_guard<std::mutex> lk(mu_);
        io_done_.emplace_back(r, res);
    }
}

}  // namespace kurhah
