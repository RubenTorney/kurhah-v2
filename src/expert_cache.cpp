// Kurhah: the expert cache (see expert_cache.h). The bodies below were moved out of window.cpp unchanged (M-a2): the
// same host work in the same order, the same copies and table writes on the same streams.
#include "expert_cache.h"
#include "scoped_device.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstring>
#include <cuda.h>
#include <immintrin.h>
#include <stdexcept>

#include "ds_win_ops.h"

namespace kurhah {

namespace {
[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("window: " + m); }
void ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}
constexpr int kMaxPromote = 64;       // cold experts promoted into the RAM per adapt()
constexpr int kMaxPromoteExcl = 24;   // ... with the exclusive tier (second chance, each copy 2 MB on the pool)
static_assert(ExpertArena::kColdBase == kColdAddress, "the cold sentinel of the residency table (arena.h, kernels.h)");
void cu(CUresult r, const char* what) {
    if (r != CUDA_SUCCESS) {
        const char* msg = "?";
        cuGetErrorString(r, &msg);
        fail(std::string(what) + ": " + msg);
    }
}
}  // namespace

ExpertCache::ExpertCache(const ExpertArena& arena, DiskTier* tier, const ExpertCacheGeometry& g, const ExpertCacheOptions& o)
    : arena_(arena), tier_(tier), g_(g), o_(o), dev_id_(o.device_id), layer_lo_(o.layer_lo),
      layer_hi_(o.layer_hi > 0 ? std::min(o.layer_hi, g.n_layers) : g.n_layers) {
    adapt_swaps_max_ = o_.adapt_swaps;
    // KURHAH_ADAPT_POLICY: the eviction order (0 heat, 1 least recently routed, 2 heat with the last windows protected,
    // reports/measurements/2026-10-28-ds-eviction). KURHAH_ADAPT_DECAY / KURHAH_ADAPT_PROTECT tune policy 2. Only which
    // experts are resident changes, never the arithmetic.
    // (kurhah-serve --policy heat_protected sets policy 2 and its 0.98 decay itself, unless --decay says otherwise)
    if (const char* v = std::getenv("KURHAH_ADAPT_POLICY")) {
        o_.adapt_policy = std::atoi(v);
        if (o_.adapt_policy == 2) o_.adapt_decay = 0.98f;
    }
    if (const char* v = std::getenv("KURHAH_ADAPT_DECAY")) o_.adapt_decay = (float) std::atof(v);
    if (const char* v = std::getenv("KURHAH_ADAPT_PROTECT")) adapt_protect_ = std::max(1, std::atoi(v));
}

void ExpertCache::new_request() {
    if (o_.adapt_policy == 2) std::fill(heat_.begin(), heat_.end(), 0.0f);   // the last request's heat says little about this one
}

void ExpertCache::mapped(size_t bytes, void** h, void** d) {
    ScopedDevice sd(dev_id_);
    ok(cudaHostAlloc(h, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "mapped staging");
    std::memset(*h, 0, bytes);
    ok(cudaHostGetDevicePointer(d, *h, 0), "mapped alias");
    host_allocs_.push_back(*h);
}

void ExpertCache::init_lists() {
    ScopedDevice sd(dev_id_);
    const ExpertCacheGeometry& g = g_;
    ok(cudaMemset(pf_list_, 0xff, (size_t) g.n_layers * std::max(1, o_.prefetch) * 4), "prefetch lists");   // empty
    {
        std::vector<unsigned long long> lo((size_t) g.n_layers), bb((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            lo[(size_t) l] = (unsigned long long) (arena_.layer_base(l) - arena_.device_base());
            bb[(size_t) l] = arena_.layer(l).blob_bytes;
        }
        ok(cudaMemcpy(d_layer_off_, lo.data(), lo.size() * 8, cudaMemcpyHostToDevice), "layer offsets");
        ok(cudaMemcpy(d_layer_blob_, bb.data(), bb.size() * 8, cudaMemcpyHostToDevice), "layer blobs");
    }
    ok(cudaMemset(d_land_, 0xff, (size_t) g.n_layers * std::max(1, o_.land_per_layer) * 8), "landing slots");   // none
    ok(cudaMemset(d_mland_, 0xff, (size_t) g.n_layers * (size_t) miss_stride() * 8), "miss landing slots");
}

void ExpertCache::setup() {
    ScopedDevice sd(dev_id_);
    const ExpertCacheGeometry& g = g_;
    const ExpertCacheOptions& o = o_;
    const uint64_t T = kMaxRows, K = (uint64_t) g.k;
    lever_contexts_reset();
    {   // bounded host waits of the CPU-lane kernels (kernels.cu WaitCtx): the error words the host checks after each window
        mapped(64, (void**) &h_wait_err_, (void**) &m_wait_err_);
        unsigned long long lim = 0;
        if (const char* v = std::getenv("KURHAH_WAIT_LIMIT_MS")) lim = (unsigned long long) std::max(0, std::atoi(v)) * 1000000ull;
        wait_init(m_wait_err_, lim);
        ds::wait_init(m_wait_err_, lim);
    }
    ok(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking), "copy stream");
    mapped(kTableWrites * 4, (void**) &h_sc_idx_, (void**) &m_sc_idx_);
    mapped(kTableWrites * 8, (void**) &h_sc_val_, (void**) &m_sc_val_);
    mapped((size_t) std::max(1, o.adapt_swaps) * 4, (void**) &h_pub_idx_, (void**) &m_pub_idx_);
    mapped((size_t) std::max(1, o.adapt_swaps) * 8, (void**) &h_pub_val_, (void**) &m_pub_val_);
    if (o.land_per_layer > 0) {
        mapped((size_t) g.n_layers * o.land_per_layer * 4, (void**) &h_landlog_, (void**) &m_landlog_);
        std::fill(h_landlog_, h_landlog_ + g.n_layers * o.land_per_layer, -1);
    }
    if (o_.land_misses > 0) {
        mapped((size_t) g.n_layers * (size_t) miss_stride() * 4, (void**) &h_mlandlog_, (void**) &m_mlandlog_);
        std::fill(h_mlandlog_, h_mlandlog_ + g.n_layers * miss_stride(), -1);
    }
    {   // stage S2: the GPU's cold fetch from the ring, the predictor's candidates for the speculative reads
        const TierOptions& to = o.tier;
        const bool fused = o.fused_plan;
        gpu_cold_on_ = to.gpu_cold && tier_ && tier_->gpu_readable() && fused && (g.k == 10 || g.k == 8 || g.k == 6);   // 10: Qwen; 8: qwen35moe (Ornith); 6: DeepSeek V4.1 (ds_window.cpp has the same cold path)
        if (to.gpu_cold && !gpu_cold_on_ && tier_) std::fprintf(stderr, "kurhah: --disk-gpu ignored (needs the fused plan, k = 6, 8 or 10 and 16-byte aligned matrices)\n");
        spec_min_ = to.spec_min;
        spec_cap_ = std::max(1, to.spec_cap);
        if (gpu_cold_on_ || spec_min_ > 0) {
            mapped(sizeof(ColdEnt) * (size_t) g.n_layers * g.n_expert, (void**) &h_cold_tab_, (void**) &m_cold_tab_);
            mapped(64, (void**) &h_cold_gen_, (void**) &m_cold_gen_);
            cold_init(m_cold_tab_, m_cold_gen_, gpu_cold_on_);
        }
        if (spec_min_ > 0 && tier_ && o.predict && o.cpu_on && g.k == 10) {
            mapped((size_t) g.n_layers * T * K * 4, (void**) &h_spec_ids_, (void**) &m_spec_ids_);
            mapped((size_t) g.n_layers * T * K * 4, (void**) &h_spec_w_, (void**) &m_spec_w_);
            mapped((size_t) g.n_layers * 4 + 64, (void**) &h_spec_flag_, (void**) &m_spec_flag_);
        } else {
            spec_min_ = 0;
        }
    }
    if (o.predict && o.predict_stats) mapped((size_t) g.n_layers * T * K * 4, (void**) &h_pred_, (void**) &m_pred_);
    {   // lever switches (all only move bytes and change when they land; 0 = the previous behaviour)
        auto envi = [](const char* n, int dflt) { const char* v = std::getenv(n); return v ? std::atoi(v) : dflt; };
        const bool fused = o.fused_plan;
        pf_land_ = envi("KURHAH_PF_LAND", 1) != 0 && o.prefetch > 0 && fused && m_landlog_;
        pf_early_ = pf_land_ && envi("KURHAH_PF_EARLY", 0) != 0;
        // KURHAH_PF_ARB=1 (miss-first): the prefetch forks as soon as its guesses are picked (as KURHAH_PF_EARLY) and its
        // copies wait while an earlier layer's synchronous misses are on the link (kernels.cu LandCtx::arb); abortable only
        const bool pf_arb = pf_land_ && o.pf_abort && envi("KURHAH_PF_ARB", 0) != 0;
        if (pf_arb) pf_early_ = true;
        pf_adopt_used_ = o.pf_abort && envi("KURHAH_PF_ADOPT_USED", 1) != 0;
        if (pf_land_) {
            ok(cudaMalloc((void**) &d_pfl_, 256 * 4 + 16 * 8 + 16), "prefetch landing flags");   // + the miss-first word
            ok(cudaMemset(d_pfl_, 0, 256 * 4 + 16 * 8 + 16), "prefetch landing flags");
            const char* m = std::getenv("KURHAH_PF2_MIN");
            pf_abort_ = o.pf_abort && envi("KURHAH_PF_ABORT", o.pf_stop_default ? 1 : 0) != 0;
            if (g.n_layers > 64) throw std::runtime_error("expert cache: the prefetch landing flags hold 64 layers");
            // the counters stay in device memory: an atomic on mapped host memory crosses the link the copies saturate
            // (measured: plan_split 14 -> 195 us)
            if (pf_abort_) d_pfst_ = (unsigned long long*) (d_pfl_ + 256);
            const char* mn = std::getenv("KURHAH_PF_MIN");   // every rank: copied only from this predicted weight (0: all)
            if (envi("KURHAH_PF_LSTATS", 0) != 0) {   // measurement only: per-layer prefetch counters (kernels.cu LandCtx::lst)
                const size_t nb = (size_t) pf_lstats_words() * 8;
                ok(cudaMalloc((void**) &d_pflst_, nb), "prefetch layer stats");
                ok(cudaMemset(d_pflst_, 0, nb), "prefetch layer stats");
            }
            land_init(pf_list_, d_land_, o.prefetch, d_pfl_, d_pfl_ + 64, m ? (float) std::atof(m) : 0.f,
                      pf_abort_ ? d_pfl_ + 128 : nullptr, pf_abort_ ? d_pfl_ + 192 : nullptr, pf_abort_ ? d_pfst_ : nullptr,
                      mn ? (float) std::atof(mn) : 0.f, d_pflst_, pf_arb && pf_abort_ ? d_pfl_ + 256 + 32 : nullptr);
        }
        swap_spread_ = o.adapt_swaps > 0 ? envi("KURHAH_SWAP_SPREAD", 0) : 0;
        if (swap_spread_ > 0) {
            mapped(64, (void**) &h_prog_, (void**) &m_prog_);
            prog_init(m_prog_);
        }
    }
}

void ExpertCache::init_tables() {
    ScopedDevice sd(dev_id_);
    const ExpertCacheGeometry& g = g_;
    const uint64_t n_slots = (uint64_t) g.n_layers * g.n_expert;
    std::vector<int32_t> res(n_slots);
    std::vector<unsigned long long> off(n_slots);
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int64_t e = 0; e < g.n_expert; ++e) {
            const size_t i = (size_t) (l * g.n_expert + e);
            res[i] = (int32_t) i;
            off[i] = home_off(l, (int32_t) e);
        }
    ok(cudaMemcpy(d_res_, res.data(), res.size() * 4, cudaMemcpyHostToDevice), "residency");
    ok(cudaMemcpy(d_slot_off_, off.data(), off.size() * 8, cudaMemcpyHostToDevice), "slot offsets");
    ok(cudaMemcpy(d_home_, off.data(), off.size() * 8, cudaMemcpyHostToDevice), "home offsets");
    resident_.assign(n_slots, 0);
}

void ExpertCache::start() {
    ScopedDevice sd(dev_id_);
    const ExpertCacheGeometry& g = g_;
    const uint64_t n_slots = (uint64_t) g.n_layers * g.n_expert;
    swapin_on_ = o_.tier_swapin && tier_ && cache_ && o_.trace_ids && o_.adapt_swaps > 0;
    promote_on_ = o_.tier_promote && tier_ && cache_ && o_.trace_ids && o_.adapt_swaps > 0;
    excl_eager_ = std::getenv("KURHAH_EXCL_EAGER") && std::atoi(std::getenv("KURHAH_EXCL_EAGER")) != 0;
    excl_on_ = o_.tier.excl && tier_ && cache_ && o_.trace_ids && o_.adapt_swaps > 0 && arena_.has_cold() && !o_.profile.empty();
    if (excl_on_) {
        promote_on_ = false;   // the exclusive tier promotes by second chance itself
        ok(cudaStreamCreateWithFlags(&evict_, cudaStreamNonBlocking), "copy back stream");
        ok(cudaEventCreateWithFlags(&evict_done_, cudaEventDisableTiming), "copy back event");
        free_ram_.assign((size_t) g.n_layers, {});
        cold_seen_.assign((size_t) n_slots, 0);
        excl_fill();
    }
}

void ExpertCache::quiesce() {
    ScopedDevice sd(dev_id_);
    if (h_prog_) *(volatile unsigned*) h_prog_ = ~0u;   // release the swaps' waits
    if (copy_) cudaStreamSynchronize(copy_);
}

ExpertCache::~ExpertCache() {
    ScopedDevice sd(dev_id_);
    if (h_prog_) *(volatile unsigned*) h_prog_ = ~0u;   // release the swaps' waits
    if (d_pfl_) cudaFree(d_pfl_);
    if (d_pflst_) cudaFree(d_pflst_);
    if (copy_) cudaStreamSynchronize(copy_);
    if (evict_) { cudaStreamSynchronize(evict_); cudaStreamDestroy(evict_); }
    if (evict_done_) cudaEventDestroy(evict_done_);
    if (refill_done_) cudaEventDestroy(refill_done_);
    if (h_ref_idx_) { cudaFreeHost(h_ref_idx_); cudaFreeHost(h_ref_val_); }
    if (copy_done_) cudaEventDestroy(copy_done_);
    if (copy_) cudaStreamDestroy(copy_);
    if (lazy()) {
        cudaDeviceSynchronize();
        for (size_t i = 0; i < cache_h_.size(); ++i) {
            cuMemUnmap((CUdeviceptr) cache_va_ + i * gran_, gran_);
            cuMemRelease(cache_h_[i]);
        }
        if (cache_va_) cuMemAddressFree((CUdeviceptr) cache_va_, cache_va_bytes_);
    } else if (cache_) cudaFree(cache_);
    for (void* h : host_allocs_) cudaFreeHost(h);
}

void ExpertCache::begin_window() {
    ++win_gen_;
    if (h_cold_gen_) *(volatile uint32_t*) h_cold_gen_ = win_gen_;
}

bool ExpertCache::can_hold() const {
    if (!tier_) return false;
    if (tier_->free_slots() <= kRingKeepFree) return false;
    if (peer_ec_) {
        const int cap = std::max(8, (tier_->ring_slots() - kRingKeepFree) / 2);
        if ((int) held_map_.size() >= cap) return false;
    }
    return true;
}

void ExpertCache::layer_reached(int64_t l) {
    // the ring slots of earlier layers: the GPU's fetches there are done (layer l is planned), move to held_map_ for adapt()/promote or release
    if (!gpu_live_.empty()) {
        size_t keep = 0;
        for (const GpuLive& x : gpu_live_) {
            if (x.layer < l) {
                if (x.keep_ok && can_hold() && !held_map_.count(x.idx)) held_map_[x.idx] = x.slot;
                else tier_->release(x.slot);
            } else gpu_live_[keep++] = x;
        }
        gpu_live_.resize(keep);
    }
    for (auto it = spec_map_.begin(); it != spec_map_.end();) {
        if ((int64_t) (it->first / (size_t) g_.n_expert) < l) { tier_->cancel(it->second); ++spec_wasted_total; it = spec_map_.erase(it); }
        else ++it;
    }
}

void ExpertCache::window_done() {
    for (const GpuLive& x : gpu_live_) {   // the GPU's fetches are all done: hand off to held_map_ for adapt()/promote
        if (x.keep_ok && can_hold() && !held_map_.count(x.idx)) held_map_[x.idx] = x.slot;
        else tier_->release(x.slot);
    }
    gpu_live_.clear();
    for (const auto& [i, slot] : spec_map_) { tier_->cancel(slot); ++spec_wasted_total; }   // read ahead and never needed
    spec_map_.clear();
}

void ExpertCache::check_cold_gen() {
    if (h_wait_err_ && ((volatile uint32_t*) h_wait_err_)[0]) {
        static const char* const site[] = {"?", "copy_cpu_rows", "combine_cpu", "rebase (prefetch landing)"};
        const uint32_t s = ((volatile uint32_t*) h_wait_err_)[1], v = ((volatile uint32_t*) h_wait_err_)[2];
        ((volatile uint32_t*) h_wait_err_)[0] = 0;
        fail(std::string("the GPU gave up waiting for the host (") + site[s < 4 ? s : 0] + ", flag value " + std::to_string(v) +
             "): the CPU lane did not publish its result in time; the engine must be restarted");
    }
    if (h_cold_gen_ && ((volatile uint32_t*) h_cold_gen_)[1]) {
        const uint32_t idx = ((volatile uint32_t*) h_cold_gen_)[2];
        const int64_t ll = idx / g_.n_expert, ee = idx % g_.n_expert;
        fail("the GPU waited more than 5 s for cold expert " + std::to_string(ee) + " of layer " + std::to_string(ll) + " that the host never landed (host: cold " +
             std::to_string(arena_.is_cold(ll, (int32_t) ee)) + ", VRAM " + std::to_string(resident_[idx]) + ", off " + std::to_string(off_[idx]) +
             ", home " + std::to_string(home_off(ll, (int32_t) ee)) + ")");
    }
}

void ExpertCache::tier_report(int64_t n_windows, int64_t cold_windows_total, int64_t cold_layers_total) {
    if (!tier_) return;
    {   // the disk tier's counters of the request that has just ended
        const DiskTier::Stats& st = tier_->stats();
        const int64_t dw = n_windows - tier_win_mark_, dcw = cold_windows_total - tier_cwin_mark_, dcl = cold_layers_total - tier_clay_mark_;
        const uint64_t dx = st.experts - tier_mark_.experts, db = st.window_bytes - tier_mark_.window_bytes,
                       du = st.useful_bytes - tier_mark_.useful_bytes, dwt = st.wait_us - tier_mark_.wait_us;
        const DiskTier::Pct lat = tier_->read_latency(tier_lat_mark_), wt = tier_->layer_wait(tier_wait_mark_);
        std::fprintf(stderr,
                     "kurhah disk tier this request: %llu cold experts over %lld windows (%.2f per window; %.1f%% of the windows had one, %.2f layers each), "
                     "%.1f MiB read (%.1f MiB useful), read latency p50 %.0f p95 %.0f us (n %zu), layer wait p50 %.0f p95 %.0f us (n %zu), %.3f ms of waiting per window; "
                     "cumulative %llu experts, %.2f GiB; %s\n",
                     (unsigned long long) dx, (long long) dw, dw ? (double) dx / (double) dw : 0.0, dw ? 100.0 * (double) dcw / (double) dw : 0.0,
                     dcw ? (double) dcl / (double) dcw : 0.0, db / 1048576.0, du / 1048576.0, lat.p50, lat.p95, lat.n, wt.p50, wt.p95, wt.n,
                     dw ? (double) dwt / 1000.0 / (double) dw : 0.0, (unsigned long long) st.experts, st.window_bytes / 1073741824.0,
                     tier_->mode());
        std::fprintf(stderr, "%s; cold experts swapped into the VRAM %lld, promoted into the RAM %lld\n", process_memory_text().c_str(), (long long) cold_swapins_total, (long long) cold_promoted_total);
        if (excl_on_ || gpu_cold_on_ || spec_min_ > 0) {   // stage S2, per request (deltas since the last report)
            const int64_t cur[6] = {evict_d2h_total, demoted_total, gpu_cold_total, spec_issued_total, spec_hit_total, spec_wasted_total};
            std::fprintf(stderr, "kurhah disk tier S2 this request: %lld VRAM victims copied back into the RAM, %lld went cold, %lld cold experts fetched by the GPU from the ring, "
                                 "speculative reads %lld issued / %lld used / %lld dropped (%lld windows)\n",
                         (long long) (cur[0] - s2_mark_[0]), (long long) (cur[1] - s2_mark_[1]), (long long) (cur[2] - s2_mark_[2]), (long long) (cur[3] - s2_mark_[3]),
                         (long long) (cur[4] - s2_mark_[4]), (long long) (cur[5] - s2_mark_[5]), (long long) dw);
            for (int k = 0; k < 6; ++k) s2_mark_[k] = cur[k];
            int64_t n_neither = 0, n_dup = 0, n_vonly = 0;
            for (int64_t l = layer_lo_; l < layer_hi_; ++l)
                for (int32_t x = 0; x < g_.n_expert; ++x) {
                    const size_t i = (size_t) (l * g_.n_expert + x);
                    const bool cold = arena_.is_cold(l, x);
                    n_neither += cold && !resident_[i];
                    n_dup += !cold && resident_[i];
                    n_vonly += cold && resident_[i];
                }
            std::fprintf(stderr, "kurhah RAM slots for VRAM-only victims (cumulative): %lld free, %lld from a VRAM duplicate, %lld from a cool RAM expert (made cold); "
                                 "%lld landings not adopted for want of a spare; now %lld experts in neither tier, %lld VRAM duplicates, %lld VRAM-only\n",
                         (long long) rt_free_, (long long) rt_dup_, (long long) rt_cool_, (long long) adopt_skipped_, (long long) n_neither, (long long) n_dup,
                         (long long) n_vonly);
        }
        tier_mark_ = st;
        tier_lat_mark_ = tier_->lat_mark();
        tier_wait_mark_ = tier_->wait_mark();
        tier_win_mark_ = n_windows;
        tier_cwin_mark_ = cold_windows_total;
        tier_clay_mark_ = cold_layers_total;
    }
}

void ExpertCache::release_held() {
    for (const auto& [i, slot] : held_map_) tier_->release(slot);
    held_map_.clear();
}

unsigned long long ExpertCache::home_off(int64_t l, int32_t e) const {
    const ExpertArena& A = arena_;
    if (A.is_cold(l, e))
        return (unsigned long long) (ExpertArena::cold_address((size_t) (l * g_.n_expert + e)) - (uint64_t) (uintptr_t) A.device_base());
    return (unsigned long long) (A.device_blob(l, e) - A.device_base());
}

// The VRAM expert cache: the profile's top-ranked (layer, expert) pairs, as many as fit in the VRAM left after
// everything else minus the reserve, packed back to back in one allocation. Only the residency table changes: a
// cached expert's slot offset points into VRAM instead of the arena (offsets are taken modulo 2^64 from the arena's
// device alias, which is the base the plan adds them to), so the plan, the kernels and the bits are the same.
void ExpertCache::fill_cache() {
    ScopedDevice sd(dev_id_);
    const ExpertCacheGeometry& g = g_;
    const ExpertArena& A = arena_;
    FILE* f = std::fopen(o_.profile.c_str(), "rb");
    if (!f) fail("cannot open the expert profile " + o_.profile);
    char magic[4];
    uint32_t hdr[5];
    if (std::fread(magic, 1, 4, f) != 4 || (std::memcmp(magic, "CHRP", 4) != 0 && (o_.kurhah_profile || std::memcmp(magic, "STRP", 4) != 0)) || std::fread(hdr, 4, 5, f) != 5 ||
        hdr[0] != 1 || hdr[1] != (uint32_t) g.n_layers || hdr[2] != (uint32_t) g.n_expert || hdr[4] > hdr[3]) {
        std::fclose(f);
        fail(std::string("not a version-1 ") + (o_.kurhah_profile ? "CHRP" : "CHRP or STRP") + " profile for this model: " + o_.profile);
    }
    std::vector<uint16_t> raw((size_t) hdr[4] * 2);
    const bool full = std::fread(raw.data(), 2, raw.size(), f) == raw.size();
    std::fclose(f);
    if (!full) fail("truncated expert profile");
    // the window's later allocations (vram_budget.h), or the fixed reserve of --reserve-mib / KURHAH_RESERVE_MIB
    const uint64_t free_b = vram_free();
    const uint64_t reserve = vram_reserve(o_.runtime, o_.vram_reserve_mib);
    const uint64_t budget = free_b > reserve ? free_b - reserve : 0;
    if (reserve == o_.runtime.total())
        std::fprintf(stderr, "kurhah cache: %.0f MiB free at the fill; VRAM reserve %s\n", free_b / 1048576.0, o_.runtime.text().c_str());
    else
        std::fprintf(stderr, "kurhah cache: %.0f MiB free at the fill; VRAM reserve %.0f MiB (fixed: --reserve-mib or KURHAH_RESERVE_MIB; derived %s)\n",
                     free_b / 1048576.0, reserve / 1048576.0, o_.runtime.text().c_str());
    // take pairs in rank order while they fit (sizes differ per layer: skip one that does not, keep looking)
    std::vector<std::pair<int64_t, int32_t>> pick;
    uint64_t used = 0;
    int64_t cold_skipped = 0;   // cache picks the RAM budget left on the disk
    const int per_layer_free = o_.spare_per_layer + std::max(0, o_.land_per_layer) + std::max(0, o_.land_misses);
    for (int64_t l = layer_lo_; l < layer_hi_; ++l) used += (uint64_t) per_layer_free * ((A.layer(l).blob_bytes + 255) & ~255ull);
    if (used > budget)
        fail("no VRAM left for the expert cache's free slots: they need " + std::to_string(used >> 20) + " MiB, " + std::to_string(budget >> 20) +
             " MiB are left after the reserve");
    free_slot_bytes_ = used;
    std::vector<int64_t> quota((size_t) g.n_layers, INT64_MAX), taken((size_t) g.n_layers, 0);
    if (!o_.cache_quota.empty()) {   // per-layer slot quotas (whitespace-separated, one per layer)
        std::FILE* q = std::fopen(o_.cache_quota.c_str(), "r");
        if (!q) fail("cannot open the cache quota file " + o_.cache_quota);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            long long v = 0;
            if (std::fscanf(q, "%lld", &v) != 1 || v < 0) { std::fclose(q); fail("cache quota: one count per layer"); }
            quota[(size_t) l] = v;
        }
        std::fclose(q);
        uint64_t qb = 0;   // the quotas were sized for one cache; scale them to the bytes this one has
        for (int64_t l = 0; l < g.n_layers; ++l) qb += (uint64_t) quota[(size_t) l] * ((A.layer(l).blob_bytes + 255) & ~255ull);
        const double room = budget > used ? (double) (budget - used) : 0.0;
        if (qb > 0)
            for (int64_t l = 0; l < g.n_layers; ++l)
                quota[(size_t) l] = std::min<int64_t>(g.n_expert, (int64_t) ((double) quota[(size_t) l] * room / (double) qb));
    }
    for (size_t i = 0; i < raw.size() / 2; ++i) {
        const int64_t l = raw[2 * i];
        const int32_t e = raw[2 * i + 1];
        if (l >= g.n_layers || e >= g.n_expert) fail("expert profile pair out of range");
        if (!owns_layer(l)) continue;
        if (o_.cache_max_slots >= 0 && (int64_t) pick.size() >= o_.cache_max_slots) break;
        const uint64_t b = (A.layer(l).blob_bytes + 255) & ~255ull;
        if (used + b > budget || taken[(size_t) l] >= quota[(size_t) l]) continue;
        if (A.is_cold(l, e)) { ++cold_skipped; continue; }   // on the disk: not in the RAM to copy from
        pick.emplace_back(l, e);
        ++taken[(size_t) l];
        used += b;
    }
    if (!o_.cache_quota.empty()) {   // the bytes the quotas left (a layer capped at all its experts): in rank order
        std::vector<uint8_t> in((size_t) (g.n_layers * g.n_expert), 0);
        for (const auto& [l, e] : pick) in[(size_t) (l * g.n_expert + e)] = 1;
        for (size_t i = 0; i < raw.size() / 2; ++i) {
            const int64_t l = raw[2 * i];
            const int32_t e = raw[2 * i + 1];
            const uint64_t b = (A.layer(l).blob_bytes + 255) & ~255ull;
            if (!owns_layer(l) || in[(size_t) (l * g.n_expert + e)] || used + b > budget || A.is_cold(l, e)) continue;
            if (o_.cache_max_slots >= 0 && (int64_t) pick.size() >= o_.cache_max_slots) break;
            pick.emplace_back(l, e);
            used += b;
        }
    }
    if (A.has_cold())
        std::fprintf(stderr, "kurhah cache: %lld cold experts would have been cached by rank and were skipped (the cache holds the next ones)\n", (long long) cold_skipped);
    if (pick.empty()) return;
    if (lazy()) {   // granules, so the tail can be handed to the K/V later
        const uint64_t n = (used + gran_ - 1) / gran_;
        CUdevice dev;
        cu(cuCtxGetDevice(&dev), "device");
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        CUdeviceptr va = 0;
        cu(cuMemAddressReserve(&va, n * gran_, gran_, 0, 0), "cache address range");
        cache_va_ = (void*) va;
        cache_va_bytes_ = n * gran_;
        cache_h_.resize(n);
        uint64_t mapped_n = 0;
        try {
            for (uint64_t i = 0; i < n; ++i) {
                CUmemGenericAllocationHandle h;
                cu(cuMemCreate(&h, gran_, &prop, 0), "cache granule");
                if (cuMemMap(va + i * gran_, gran_, 0, h, 0) != CUDA_SUCCESS) {
                    cuMemRelease(h);
                    fail("cache map");
                }
                cache_h_[i] = h;
                mapped_n = i + 1;
            }
            CUmemAccessDesc acc{};
            acc.location = prop.location;
            acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            cu(cuMemSetAccess(va, n * gran_, &acc, 1), "cache access");
        } catch (...) {   // give back what was made (the destructor only knows the finished state)
            for (uint64_t i = 0; i < mapped_n; ++i) {
                cuMemUnmap(va + i * gran_, gran_);
                cuMemRelease(cache_h_[i]);
            }
            cuMemAddressFree(va, n * gran_);
            cache_h_.clear();
            cache_va_ = nullptr;
            cache_va_bytes_ = 0;
            throw;
        }
        cache_ = cache_va_;
    } else {
        ok(cudaMalloc(&cache_, used), "expert cache");
    }
    spares_.assign((size_t) g.n_layers, {});
    victim_.assign((size_t) g.n_layers * g.n_expert, 0);
    inflight_.assign(victim_.size(), 0);
    ok(cudaEventCreateWithFlags(&copy_done_, cudaEventDisableTiming), "copy event");
    cache_bytes_ = used;
    cache_slots_ = (int64_t) pick.size();
    std::vector<unsigned long long>& off = off_;
    off.resize((size_t) g.n_layers * g.n_expert);
    ok(cudaMemcpy(off.data(), d_slot_off_, off.size() * 8, cudaMemcpyDeviceToHost), "slot offsets");
    heat_.assign(off.size(), 0.0f);
    last_.assign(off.size(), -1);
    usage_.assign(off.size(), 0.0f);
    prior_rank_.assign(off.size(), INT32_MAX);
    for (size_t r = 0; r < raw.size() / 2; ++r) prior_rank_[(size_t) (raw[2 * r] * g.n_expert + raw[2 * r + 1])] = (int32_t) r;
    for (size_t r = 0; r < raw.size() / 2; ++r)   // start from the profile's ranking, a little above zero
        heat_[(size_t) (raw[2 * r] * g.n_expert + raw[2 * r + 1])] = 0.5f * (1.0f - (float) r / (float) (raw.size() / 2));
    const uint8_t* base = A.device_base();
    uint64_t at = 0;
    for (const auto& [l, e] : pick) {
        uint8_t* dst = (uint8_t*) cache_ + at;
        ok(cudaMemcpyAsync(dst, A.host_blob(l, e), A.layer(l).blob_bytes, cudaMemcpyHostToDevice, cs_), "cache fill");
        const size_t i = (size_t) (l * g.n_expert + e);
        off[i] = (unsigned long long) ((uintptr_t) dst - (uintptr_t) base);
        resident_[i] = 1;
        at += (A.layer(l).blob_bytes + 255) & ~255ull;
    }
    for (int64_t l = layer_lo_; l < layer_hi_; ++l)   // the free slots come after the packed experts
        for (int k = 0; k < o_.spare_per_layer; ++k) {
            spares_[(size_t) l].push_back((unsigned long long) ((uintptr_t) cache_ + at - (uintptr_t) base));
            at += (A.layer(l).blob_bytes + 255) & ~255ull;
        }
    if (o_.land_per_layer > 0) {   // then the landing slots
        land_.assign((size_t) (g.n_layers * o_.land_per_layer), ~0ull);
        for (int64_t l = layer_lo_; l < layer_hi_; ++l)
            for (int k = 0; k < o_.land_per_layer; ++k) {
                land_[(size_t) (l * o_.land_per_layer + k)] = (unsigned long long) ((uintptr_t) cache_ + at - (uintptr_t) base);
                at += (A.layer(l).blob_bytes + 255) & ~255ull;
            }
        ok(cudaMemcpyAsync(d_land_, land_.data(), land_.size() * 8, cudaMemcpyHostToDevice, cs_), "landing slots");
    }
    if (o_.land_misses > 0) {   // then the GPU's missed experts' landing slots
        const int64_t S = miss_stride();
        mland_.assign((size_t) (g.n_layers * S), ~0ull);   // the spare entries (miss_spare) are lent by adapt()
        for (int64_t l = layer_lo_; l < layer_hi_; ++l)
            for (int k = 0; k < o_.land_misses; ++k) {
                mland_[(size_t) (l * S + k)] = (unsigned long long) ((uintptr_t) cache_ + at - (uintptr_t) base);
                at += (A.layer(l).blob_bytes + 255) & ~255ull;
            }
        ok(cudaMemcpyAsync(d_mland_, mland_.data(), mland_.size() * 8, cudaMemcpyHostToDevice, cs_), "miss landing slots");
    }
    ok(cudaMemcpyAsync(d_slot_off_, off.data(), off.size() * 8, cudaMemcpyHostToDevice, cs_), "slot offsets");
    ok(cudaStreamSynchronize(cs_), "cache fill");
    filled_ = true;
}

// The spare slots lent to the misses' landing (miss_spare, entries past land_misses) go back to the free pool; the device
// list follows. Between windows only (the GPU reads the list in a window).
void ExpertCache::unborrow() {
    ScopedDevice sd(dev_id_);
    if (!o_.miss_spare || mland_.empty()) return;
    const int64_t S = miss_stride(), L = std::max(1, o_.land_misses);
    bool changed = false;
    for (int64_t l = 0; l < g_.n_layers; ++l)
        for (int64_t k = L; k < S; ++k) {
            unsigned long long& slot = mland_[(size_t) (l * S + k)];
            if (slot == ~0ull) continue;
            spares_[(size_t) l].push_back(slot);
            slot = ~0ull;
            changed = true;
        }
    if (changed) ok(cudaMemcpyAsync(d_mland_, mland_.data(), mland_.size() * 8, cudaMemcpyHostToDevice, cs_), "miss landing slots");
}

// The adaptive cache, between windows, double-buffered. Each layer keeps `spare_per_layer` free slots. A hot
// routed-but-missed expert is copied into a free slot of its layer on the copy stream while the next window runs (no
// table entry points at a free slot, so nothing reads it); at the following call, once that copy has landed, the
// tables switch: the new expert points at its slot, the coldest resident expert of the layer (chosen when the copy
// was issued, still served until now) goes back to the arena, and its slot becomes the layer's free slot. Only bytes
// move and offsets change; every expert's arithmetic is the same wherever it is read.
void ExpertCache::publish_pending() {
    ScopedDevice sd(dev_id_);
    const ExpertCacheGeometry& g = g_;
    if (!pending_.empty() || !evicts_.empty()) {
        if (h_prog_) *(volatile unsigned*) h_prog_ = ~0u;   // no window follows this wait: the swaps' stream goes on
        ok(cudaEventSynchronize(copy_done_), "swap copies");
        ExpertArena& A = const_cast<ExpertArena&>(arena_);   // the slot map follows the exclusive tier, between windows
        std::vector<size_t> changed;
        for (const Pending& q : pending_) {
            if (q.ring >= 0) tier_->release(q.ring);   // a cold expert's bytes are in the VRAM now
            const int64_t l = (int64_t) q.in / g.n_expert;
            const unsigned long long freed = off_[q.out];
            if (q.ram_dst >= 0) {   // the victim's bytes have been copied back into the RAM: it lives there now
                A.assign(l, (int32_t) (q.out % (size_t) g.n_expert), q.ram_dst);
                home_dirty_.push_back(q.out);
                ++evict_d2h_total;
            }
            if (excl_on_ && excl_eager_ && q.ring < 0) {   // eager: the swapped-in expert came from the RAM, its copy there is redundant now (lazy, the default: the copy stays until a slot is needed)
                const int32_t xe = (int32_t) (q.in % (size_t) g.n_expert);
                if (!A.is_cold(l, xe)) {
                    free_ram_[(size_t) l].push_back(A.unassign(l, xe));
                    home_dirty_.push_back(q.in);
                }
            }
            off_[q.in] = q.slot;
            resident_[q.in] = 1;
            off_[q.out] = home_off(l, (int32_t) (q.out % (size_t) g.n_expert));
            resident_[q.out] = 0;
            victim_[q.out] = 0;
            spares_[(size_t) l].push_back(freed);
            changed.push_back(q.in);
            changed.push_back(q.out);
        }
        for (const Evict& ev : evicts_) {   // an adoption's victim, copied back before it left
            const int64_t l = (int64_t) ev.v / g.n_expert;
            A.assign(l, (int32_t) (ev.v % (size_t) g.n_expert), ev.ram_slot);
            home_dirty_.push_back(ev.v);
            ++evict_d2h_total;
            off_[ev.v] = home_off(l, (int32_t) (ev.v % (size_t) g.n_expert));
            resident_[ev.v] = 0;
            victim_[ev.v] = 0;
            spares_[(size_t) l].push_back(ev.vram_slot);
            changed.push_back(ev.v);
        }
        evicts_.clear();
        table_write(changed);   // ordered before the next window on its own stream
        ok(cudaStreamSynchronize(cs_), "publish");
        swaps_total += (int64_t) pending_.size();
        pending_.clear();
    }
}

// KURHAH_DISK_CHECK=1: a kept cold expert's bytes (host copy at the lend, VRAM slot read back after the refill) against the model file
static void check_kept_vs_file(const ExpertArena& A, const ExpertCacheGeometry& g, size_t i, const uint8_t* b) {
    const int64_t l = (int64_t) i / g.n_expert, e = (int64_t) i % g.n_expert;
    const std::string pre = "blk." + std::to_string(l) + ".";
    const ExpertLayer& X = A.layer(l);
    const Gguf& gf = A.gguf();
    if (std::memcmp(b, gf.at(pre + "ffn_gate_exps.weight").data + (uint64_t) e * X.gate_bytes, X.gate_bytes) ||
        std::memcmp(b + X.gate_bytes, gf.at(pre + "ffn_up_exps.weight").data + (uint64_t) e * X.up_bytes, X.up_bytes) ||
        std::memcmp(b + X.gate_bytes + X.up_bytes, gf.at(pre + "ffn_down_exps.weight").data + (uint64_t) e * X.down_bytes, X.down_bytes))
        fail("kept cold expert " + std::to_string(e) + " of layer " + std::to_string(l) + " differs from the model file's bytes");
}

uint8_t* ExpertCache::lend_cache(uint64_t bytes) {
    ScopedDevice sd(dev_id_);
    if (!cache_ || lending_) return nullptr;
    finish_refill(true);
    const ExpertCacheGeometry& g = g_;
    const ExpertArena& A = arena_;
    const uint8_t* base = A.device_base();
    publish_pending();
    ok(cudaStreamSynchronize(copy_), "lend: copies");
    if (excl_on_) { ok(cudaStreamSynchronize(evict_), "lend: copies back"); flush_homes(); }
    release_held();   // the prompt reads the ring itself
    unborrow();       // the miss spares lent to the landing go back to the free pool before the prompt may take the cache's tail
    bytes = std::min<uint64_t>(bytes, cache_bytes_) & ~255ull;
    const unsigned long long lo = (unsigned long long) ((uintptr_t) cache_ - (uintptr_t) base) + cache_bytes_ - bytes,
                             hi = lo + bytes;
    auto inside = [&](unsigned long long off, int64_t l) {   // a slot overlapping the lent bytes
        const unsigned long long sz = (A.layer(l).blob_bytes + 255) & ~255ull;
        return off < hi && off + sz > lo;
    };
    std::vector<size_t> changed;
    std::vector<std::pair<int64_t, unsigned long long>> dropped;
    lent_.clear();
    lent_cold_.clear();
    kept_src_.clear();
    kept_buf_.reset();
    // A cold expert swapped into the lent VRAM has no RAM copy: it used to turn cold again (re-read from the NVMe after the prompt:
    // 6 to 20 cold experts per window for the first tokens, 2-3 times slower decode). Its bytes are saved in host memory for the
    // prompt (pinned host memory, at most KURHAH_KEEP_COLD_MIB, default 6144) and written back to the same slot at the refill. Residency only.
    uint64_t keep_room = 0;   // OFF by default: with it on, two runs of one Exact prompt diverged (2026-10-30, reports/measurements/2026-10-30-ds41-ud31-profile); the bytes are right (KURHAH_DISK_CHECK=1), the cause is not found
    if (const char* v = std::getenv("KURHAH_KEEP_COLD_MIB")) keep_room = (uint64_t) std::max(0, std::atoi(v)) << 20;
    uint64_t keep_need = 0;
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int64_t e = 0; e < g.n_expert; ++e) {
            const size_t i = (size_t) (l * g.n_expert + e);
            if (resident_[i] && inside(off_[i], l) && A.is_cold(l, (int32_t) e)) keep_need += (A.layer(l).blob_bytes + 255) & ~255ull;
        }
    uint64_t keep_at = 0;
    if (keep_need && keep_need <= keep_room) {   // pinned: the refill's cudaMemcpyBatchAsync reads it with the stream's order, which pageable memory does not guarantee
        void* p = nullptr;
        ok(cudaHostAlloc(&p, keep_need, cudaHostAllocPortable), "kept cold experts buffer");
        kept_buf_.reset((uint8_t*) p);
    }
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int64_t e = 0; e < g.n_expert; ++e) {
            const size_t i = (size_t) (l * g.n_expert + e);
            if (!resident_[i] || !inside(off_[i], l)) continue;
            if (!A.is_cold(l, (int32_t) e)) lent_.emplace_back(i, off_[i]);
            else if (kept_buf_) {   // saved, refilled from the host copy
                const uint64_t bb = A.layer(l).blob_bytes;
                uint8_t* dst = kept_buf_.get() + keep_at;
                ok(cudaMemcpyAsync(dst, base + off_[i], bb, cudaMemcpyDeviceToHost, copy_), "lend: keep a cold expert");
                kept_src_[i] = dst;
                keep_at += (bb + 255) & ~255ull;
                lent_.emplace_back(i, off_[i]);
            }
            else if (excl_on_ && tier_) lent_cold_.emplace_back(i, off_[i]);   // S2: restore from DiskTier after prefill (0 MiB extra RAM!)
            else dropped.emplace_back(l, off_[i]);   // a cold expert swapped in: no RAM copy to refill from, it is cold again
            off_[i] = home_off(l, (int32_t) e);
            resident_[i] = 0;
            changed.push_back(i);
        }
    if (kept_buf_) ok(cudaStreamSynchronize(copy_), "lend: kept cold experts");
    if (kept_buf_ && disk_check_) {
        for (const auto& [i, src] : kept_src_) check_kept_vs_file(A, g, i, src);
        std::fprintf(stderr, "kurhah: %zu kept cold experts match the model file (lend)\n", kept_src_.size());
    }
    lent_spares_ = spares_;
    for (const auto& [l, slot] : dropped) lent_spares_[(size_t) l].push_back(slot);   // its slot is free after the prompt
    for (int64_t l = 0; l < g.n_layers; ++l) {
        auto& sp = spares_[(size_t) l];
        sp.erase(std::remove_if(sp.begin(), sp.end(), [&](unsigned long long o) { return inside(o, l); }), sp.end());
    }
    lent_land_ = land_;
    lent_mland_ = mland_;
    // a landing logged but not yet adopted would be adopted with the bytes the prompt writes there: forget them
    if (h_landlog_) std::fill(h_landlog_, h_landlog_ + g.n_layers * o_.land_per_layer, -1);
    if (h_mlandlog_) std::fill(h_mlandlog_, h_mlandlog_ + g.n_layers * miss_stride(), -1);
    table_write(changed);
    ok(cudaStreamSynchronize(cs_), "lend");
    lending_ = true;
    return (uint8_t*) base + lo;
}

bool ExpertCache::finish_refill(bool wait) {
    ScopedDevice sd(dev_id_);
    if (!refill_pending_) return true;
    if (wait) ok(cudaEventSynchronize(refill_done_), "refill");
    else if (cudaEventQuery(refill_done_) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    for (const auto& [i, slot] : lent_) {
        off_[i] = slot;
        resident_[i] = 1;
    }
    if (kept_buf_ && disk_check_ && wait) {   // the restored slots read back
        std::vector<uint8_t> tmp(1 << 24);
        for (const auto& [i, slot] : lent_) {
            if (!kept_src_.count(i)) continue;
            ok(cudaMemcpy(tmp.data(), (const uint8_t*) arena_.device_base() + slot, arena_.layer((int64_t) i / g_.n_expert).blob_bytes, cudaMemcpyDeviceToHost), "kept check readback");
            check_kept_vs_file(arena_, g_, i, tmp.data());
        }
        std::fprintf(stderr, "kurhah: %zu kept cold experts match the model file (after the refill)\n", kept_src_.size());
    }
    lent_.clear();
    kept_src_.clear();
    kept_buf_.reset();
    refill_pending_ = false;
    return true;
}

void ExpertCache::refill_cache_async(cudaEvent_t after) {
    ScopedDevice sd(dev_id_);
    if (!lending_) return;
    const ExpertCacheGeometry& g = g_;
    const ExpertArena& A = arena_;
    const uint8_t* base = A.device_base();
    spares_ = lent_spares_;
    land_ = lent_land_;
    mland_ = lent_mland_;
    if (!land_.empty())
        ok(cudaMemcpyAsync(d_land_, land_.data(), land_.size() * 8, cudaMemcpyHostToDevice, cs_), "landing slots");
    if (!mland_.empty())
        ok(cudaMemcpyAsync(d_mland_, mland_.data(), mland_.size() * 8, cudaMemcpyHostToDevice, cs_), "landing slots");
    if (!refill_done_) ok(cudaEventCreateWithFlags(&refill_done_, cudaEventDisableTiming), "refill event");
    const size_t n = lent_.size();
    if (n > ref_cap_) {   // mapped staging of the table publication, as large as the lent experts
        if (h_ref_idx_) { cudaFreeHost(h_ref_idx_); cudaFreeHost(h_ref_val_); }
        ok(cudaHostAlloc(&h_ref_idx_, n * 4, cudaHostAllocMapped), "refill staging");
        ok(cudaHostAlloc(&h_ref_val_, n * 8, cudaHostAllocMapped), "refill staging");
        ok(cudaHostGetDevicePointer((void**) &m_ref_idx_, h_ref_idx_, 0), "refill staging");
        ok(cudaHostGetDevicePointer((void**) &m_ref_val_, h_ref_val_, 0), "refill staging");
        ref_cap_ = n;
    }
    ok(cudaStreamWaitEvent(copy_, after, 0), "refill order");
    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> sizes;
    for (size_t k = 0; k < n; ++k) {
        const auto& [i, slot] = lent_[k];
        const int64_t l = (int64_t) i / g.n_expert;
        dsts.push_back((uint8_t*) base + slot);
        { const auto kit = kept_src_.find(i); srcs.push_back(kit != kept_src_.end() ? (const void*) kit->second : A.host_blob(l, (int32_t) (i % (size_t) g.n_expert))); }
        sizes.push_back(A.layer(l).blob_bytes);
        h_ref_idx_[k] = (uint32_t) i;
        h_ref_val_[k] = slot;
    }
    if (n) {
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        size_t attr_at = 0;
        ok(cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), n, &attr, &attr_at, 1, copy_), "refill");
        scatter_u64(d_slot_off_, m_ref_idx_, m_ref_val_, (int) n, copy_);   // published once the bytes landed
    }
    ok(cudaEventRecord(refill_done_, copy_), "refill event");
    refill_pending_ = true;
    lending_ = false;
    // Reproducible output: the decode must not start before the refill has landed. The device residency table is
    // published on the copy stream; a window that reads it half-way sees some lent experts missing, and which ones depends
    // on timing: those go to the CPU lane (cpu_share > 0), whose products differ from the GPU's in their last bits, so two
    // runs of one prompt diverged (2026-10-24, reports/measurements/2026-10-24-vs-strata). Waiting here costs the refill's
    // time once per long prompt. KURHAH_ASYNC_REFILL=1 keeps the old overlap (faster first token, not reproducible).
    static const bool overlap = [] { const char* v = std::getenv("KURHAH_ASYNC_REFILL"); return v && std::atoi(v) != 0; }();
    if (!overlap || !lent_cold_.empty()) finish_refill(true);
    if (!lent_cold_.empty()) refill_cold_lent();
}

void ExpertCache::refill_cold_lent() {
    ScopedDevice sd(dev_id_);
    if (lent_cold_.empty()) return;
    static const bool on = [] { const char* v = std::getenv("KURHAH_S2_REFILL"); return !v || std::atoi(v) != 0; }();
    if (!on || !tier_) {
        for (const auto& [i, slot] : lent_cold_) spares_[(size_t) (i / (size_t) g_.n_expert)].push_back(slot);
        lent_cold_.clear();
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const ExpertCacheGeometry& g = g_;
    const ExpertArena& A = arena_;
    const uint8_t* base = A.device_base();
    std::vector<size_t> changed;
    changed.reserve(lent_cold_.size());
    uint64_t total_bytes = 0;

    if (A.is_tarkh() && A.tarkh_file()) {
        std::vector<uint8_t> tmp((size_t) A.max_blob());
        for (const auto& [i, vram_slot] : lent_cold_) {
            const int64_t l = (int64_t) (i / (size_t) g.n_expert);
            const int32_t e = (int32_t) (i % (size_t) g.n_expert);
            const uint64_t bb = A.layer(l).blob_bytes;
            A.tarkh_file()->read_expert(l, e, tmp.data());
            ok(cudaMemcpyAsync((uint8_t*) base + vram_slot, tmp.data(), bb, cudaMemcpyHostToDevice, copy_), "S2 cold refill tarkh");
            ok(cudaStreamSynchronize(copy_), "S2 cold refill tarkh sync");
            total_bytes += bb;
            off_[i] = vram_slot;
            resident_[i] = 1;
            changed.push_back(i);
        }
    } else {
        const int prev_depth = tier_->depth();
        tier_->set_depth(32);
        struct Live { size_t idx; int ring_slot; bool landed; };
        std::vector<Live> live;
        size_t next = 0, done = 0;
        const size_t total = lent_cold_.size();
        const size_t max_live = (size_t) std::max(1, std::min(tier_->free_slots(), 64));

        while (done < total) {
            while (next < total && live.size() < max_live) {
                const size_t i = lent_cold_[next].first;
                const int64_t l = (int64_t) (i / (size_t) g.n_expert);
                const int32_t e = (int32_t) (i % (size_t) g.n_expert);
                const int sl = tier_->request(l, e, false);
                if (sl < 0) break;
                live.push_back({next, sl, false});
                ++next;
            }
            tier_->pump();
            std::vector<size_t> ready_pos;
            for (size_t p = 0; p < live.size(); ++p) {
                if (!live[p].landed && tier_->done(live[p].ring_slot)) live[p].landed = true;
                if (live[p].landed) ready_pos.push_back(p);
            }
            if (ready_pos.empty()) { _mm_pause(); continue; }
            for (size_t p : ready_pos) {
                const auto& [i, vram_slot] = lent_cold_[live[p].idx];
                const int64_t l = (int64_t) (i / (size_t) g.n_expert);
                const ExpertLayer& X = A.layer(l);
                const DiskTier::Blob b = tier_->blob(live[p].ring_slot);
                uint8_t* dst = (uint8_t*) base + vram_slot;
                ok(cudaMemcpyAsync(dst, b.gate, X.gate_bytes, cudaMemcpyHostToDevice, copy_), "S2 cold refill gate");
                ok(cudaMemcpyAsync(dst + X.gate_bytes, b.up, X.up_bytes, cudaMemcpyHostToDevice, copy_), "S2 cold refill up");
                ok(cudaMemcpyAsync(dst + X.gate_bytes + X.up_bytes, b.down, X.down_bytes, cudaMemcpyHostToDevice, copy_), "S2 cold refill down");
                total_bytes += X.blob_bytes;
                off_[i] = vram_slot;
                resident_[i] = 1;
                changed.push_back(i);
            }
            ok(cudaStreamSynchronize(copy_), "S2 cold refill sync");
            for (size_t k = ready_pos.size(); k-- > 0; ) {
                const size_t p = ready_pos[k];
                tier_->release(live[p].ring_slot);
                live[p] = live.back();
                live.pop_back();
                ++done;
            }
        }
        tier_->set_depth(prev_depth);
        if (disk_check_) {
            std::vector<uint8_t> tmp(1 << 24);
            for (const auto& [i, vram_slot] : lent_cold_) {
                const int64_t l = (int64_t) (i / (size_t) g.n_expert);
                ok(cudaMemcpy(tmp.data(), base + vram_slot, A.layer(l).blob_bytes, cudaMemcpyDeviceToHost), "S2 cold check");
                check_kept_vs_file(A, g, i, tmp.data());
            }
            std::fprintf(stderr, "kurhah S2 cold refill: verified %zu restored VRAM-only experts against GGUF\n", lent_cold_.size());
        }
    }
    table_write(changed);
    ok(cudaStreamSynchronize(cs_), "S2 cold refill table");
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "kurhah S2 cold refill: restored %zu VRAM-only experts (%.2f GiB) from disk in %.2f s (%.2f GB/s)\n",
                 lent_cold_.size(), total_bytes / 1073741824.0, sec, (total_bytes / 1e9) / std::max(sec, 1e-6));
    lent_cold_.clear();
}

void ExpertCache::refill_cache() {
    ScopedDevice sd(dev_id_);
    if (!lending_) return;
    const ExpertCacheGeometry& g = g_;
    const ExpertArena& A = arena_;
    const uint8_t* base = A.device_base();
    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> sizes;
    std::vector<size_t> changed;
    for (const auto& [i, slot] : lent_) {
        const int64_t l = (int64_t) i / g.n_expert;
        dsts.push_back((uint8_t*) base + slot);
        { const auto kit = kept_src_.find(i); srcs.push_back(kit != kept_src_.end() ? (const void*) kit->second : A.host_blob(l, (int32_t) (i % (size_t) g.n_expert))); }
        sizes.push_back(A.layer(l).blob_bytes);
        off_[i] = slot;
        resident_[i] = 1;
        changed.push_back(i);
    }
    if (!dsts.empty()) {
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        size_t attr_at = 0;
        ok(cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), dsts.size(), &attr, &attr_at, 1, cs_),
           "refill");
    }
    spares_ = lent_spares_;
    land_ = lent_land_;
    mland_ = lent_mland_;
    table_write(changed);   // after the copies, on the same stream
    if (!land_.empty())
        ok(cudaMemcpyAsync(d_land_, land_.data(), land_.size() * 8, cudaMemcpyHostToDevice, cs_), "landing slots");
    if (!mland_.empty())
        ok(cudaMemcpyAsync(d_mland_, mland_.data(), mland_.size() * 8, cudaMemcpyHostToDevice, cs_), "landing slots");
    ok(cudaStreamSynchronize(cs_), "refill");
    lent_.clear();
    kept_src_.clear();
    kept_buf_.reset();
    lending_ = false;
    if (!lent_cold_.empty()) refill_cold_lent();
}

// ---- lazily backed K/V ---------------------------------------------------------------------------------------------
// The K/V arrays keep their addresses (a captured graph holds them) and their layout (the page table is the identity);
// only the bytes behind them are mapped as the conversation grows. The granules come from the expert cache's tail:
// the experts and the free / landing slots there leave it (a free slot moves to the layer's coldest resident, whose
// expert goes back to the arena), then the same physical granules are mapped under the K/V. Only where bytes live
// changes; no kernel, no reduction order, no table other than the residency's is touched.
std::vector<unsigned long long> ExpertCache::shrink_cache(uint64_t n_gran) {
    const ExpertCacheGeometry& g = g_;
    const ExpertArena& A = arena_;
    const uint8_t* base = A.device_base();
    if (lending_) fail("the cache cannot shrink while the prompt borrows it");
    ok(cudaDeviceSynchronize(), "shrink: idle");
    finish_refill(true);
    publish_pending();
    ok(cudaStreamSynchronize(copy_), "shrink: copies");
    const uint64_t old_n = cache_h_.size();
    if (n_gran > old_n) fail("shrink: more granules than the cache has");
    const uint64_t new_end = (old_n - n_gran) * gran_, old_end = old_n * gran_;
    const unsigned long long c0 = (unsigned long long) ((uintptr_t) cache_va_ - (uintptr_t) base);
    const unsigned long long lo = c0 + new_end, hi = c0 + old_end;
    auto slot_size = [&](int64_t l) { return (unsigned long long) ((A.layer(l).blob_bytes + 255) & ~255ull); };
    auto inside = [&](unsigned long long off, int64_t l) { return off < hi && off + slot_size(l) > lo; };
    std::vector<size_t> changed;
    int64_t evicted = 0;
    for (int64_t l = 0; l < g.n_layers; ++l)   // experts stored in the range go back to the arena
        for (int64_t e = 0; e < g.n_expert; ++e) {
            const size_t i = (size_t) (l * g.n_expert + e);
            if (!resident_[i] || !inside(off_[i], l)) continue;
            off_[i] = home_off(l, (int32_t) e);
            resident_[i] = 0;
            changed.push_back(i);
            ++evicted;
        }
    // a free slot in the range is replaced by the slot of the layer's coldest resident (which leaves the cache)
    auto replace = [&](int64_t l, unsigned long long& slot) -> bool {
        size_t best = SIZE_MAX;
        for (int64_t e = 0; e < g.n_expert; ++e) {
            const size_t i = (size_t) (l * g.n_expert + e);
            if (resident_[i] && !inside(off_[i], l) && (best == SIZE_MAX || heat_[i] < heat_[best])) best = i;
        }
        if (best == SIZE_MAX) return false;
        slot = off_[best];
        off_[best] = home_off(l, (int32_t) (best % (size_t) g.n_expert));
        resident_[best] = 0;
        changed.push_back(best);
        ++evicted;
        return true;
    };
    for (int64_t l = 0; l < g.n_layers; ++l) {
        auto& sp = spares_[(size_t) l];
        for (size_t k = 0; k < sp.size();) {
            if (!inside(sp[k], l)) { ++k; continue; }
            if (replace(l, sp[k])) ++k;
            else sp.erase(sp.begin() + (long) k);
        }
    }
    auto land_fix = [&](std::vector<unsigned long long>& land, int S, int32_t* log, unsigned long long* dev) {
        if (land.empty()) return;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int k = 0; k < S; ++k) {
                unsigned long long& slot = land[(size_t) (l * S + k)];
                if (slot != ~0ull && inside(slot, l) && !replace(l, slot)) slot = ~0ull;
            }
        if (log) std::fill(log, log + g.n_layers * S, -1);   // a landing logged but not adopted is forgotten
        ok(cudaMemcpyAsync(dev, land.data(), land.size() * 8, cudaMemcpyHostToDevice, cs_), "landing slots");
    };
    land_fix(land_, o_.land_per_layer, h_landlog_, d_land_);
    land_fix(mland_, (int) miss_stride(), h_mlandlog_, d_mland_);
    table_write(changed);
    ok(cudaStreamSynchronize(cs_), "shrink");
    std::vector<unsigned long long> hs(cache_h_.begin() + (long) (old_n - n_gran), cache_h_.end());
    for (uint64_t i = old_n - n_gran; i < old_n; ++i) cu(cuMemUnmap((CUdeviceptr) cache_va_ + i * gran_, gran_), "cache unmap");
    cache_h_.resize(old_n - n_gran);
    cache_bytes_ = std::min<uint64_t>(cache_bytes_, new_end);
    cache_slots_ = std::max<int64_t>(0, cache_slots_ - evicted);
    return hs;
}

// n physical granules for a peer's lazily backed arrays: the cache's tail, or fresh ones when there is no room there
std::vector<unsigned long long> ExpertCache::take_granules(uint64_t n) {
    std::vector<unsigned long long> hs;
    if (n == 0) return hs;
    if (cache_va_ && n <= cache_h_.size()) return shrink_cache(n);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    CUdevice dev;
    cu(cuCtxGetDevice(&dev), "device");
    prop.location.id = dev;
    const uint64_t fr = vram_free();
    if (fr < n * gran_ + kRoomSlack)
        fail("not enough VRAM to back the context: " + std::to_string((n * gran_) >> 20) + " MiB wanted, " + std::to_string(fr >> 20) +
             " MiB free and no cache granule left");
    for (uint64_t i = 0; i < n; ++i) {
        CUmemGenericAllocationHandle h;
        cu(cuMemCreate(&h, gran_, &prop, 0), "K/V granule");
        hs.push_back(h);
    }
    return hs;
}

void ExpertCache::instantiate(cudaGraphExec_t* exec, cudaGraph_t graph, const char* what) {
    ScopedDevice sd(dev_id_);
    ok(cudaGraphInstantiate(exec, graph, 0), what);
    if (graph_measured_) return;
    // the unit of the window graphs to come: a second instantiation of the same graph, destroyed at once (14 MiB on the 3090
    // for Ornith's and Qwen3.8's, about 2.8 KB a node)
    cudaGraphExec_t probe = nullptr;
    const uint64_t f0 = vram_free();
    ok(cudaGraphInstantiate(&probe, graph, 0), what);
    const uint64_t f1 = vram_free();
    ok(cudaGraphExecDestroy(probe), what);
    graph_bytes_ = f0 > f1 ? f0 - f1 : 0;
    graph_measured_ = true;
}

void ExpertCache::plan_runtime(int windows_later, int small_later, uint64_t blas, uint64_t kernels) {
    VramRuntime& r = o_.runtime;
    r.floor = vram_floor(vram_total());
    r.graph_each = graph_bytes_;
    r.windows_later = std::max(0, windows_later);
    r.small_later = std::max(0, small_later);
    r.graphs = vram_graphs_later(graph_bytes_, r.windows_later, r.small_later);
    r.blas = blas;
    r.kernels = kernels;
    r.measured = true;
}

bool ExpertCache::make_room(uint64_t bytes, const char* why) {
    ScopedDevice sd(dev_id_);
    const uint64_t want = bytes + kRoomSlack;
    uint64_t fr = vram_free();
    if (fr >= want) return true;
    if (!cache_va_ || lending_ || cache_h_.empty()) return false;
    const uint64_t n = std::min<uint64_t>(cache_h_.size(), (want - fr + gran_ - 1) / gran_);
    for (unsigned long long h : shrink_cache(n)) cu(cuMemRelease(h), "cache granule release");
    fr = vram_free();
    std::fprintf(stderr, "kurhah cache: %llu granules (%.0f MiB) given back to the device for %s (%.0f MiB free now, %lld slots left)\n",
                 (unsigned long long) n, (double) (n * gran_) / 1048576.0, why, fr / 1048576.0, (long long) cache_slots_);
    return fr >= want;
}

void ExpertCache::adapt(const int32_t* trace, int rows, const uint32_t* skipw) {
    ScopedDevice sd(dev_id_);
    if (!cache_ || !o_.trace_ids || o_.adapt_swaps <= 0 || lending_) return;
    if (!finish_refill(false)) return;   // an async refill still in flight: no swap may pick its experts or slots
    static const bool at = std::getenv("KURHAH_ADAPT_TRACE") != nullptr;
    static double at_ms[4] = {};
    static int64_t at_n = 0;
    auto at0 = std::chrono::steady_clock::now();
    auto lap = [&](int k) {
        if (!at) return;
        const auto t = std::chrono::steady_clock::now();
        at_ms[k] += std::chrono::duration<double, std::milli>(t - at0).count();
        at0 = t;
    };
    const ExpertCacheGeometry& g = g_;
    const ExpertArena& A = arena_;
    const uint8_t* base = A.device_base();
    if (excl_on_) {   // the arena's slots change hands below: the window's landing logs (arena slots) become expert ids first
        auto conv = [&](int32_t* log, int S) {
            if (!log) return;
            for (int64_t l = layer_lo_; l < layer_hi_; ++l)
                for (int k = 0; k < S; ++k) {
                    int32_t& e = log[l * S + k];
                    if (e >= 0) e = A.expert_at(l, e);
                }
        };
        conv(h_mlandlog_, (int) miss_stride());
        if (o_.prefetch == 0) conv(h_landlog_, o_.land_per_layer);
        logs_converted_ = true;
    }
    // KURHAH_SWAP_LOG (diagnostic): per layer, the distinct routed experts this window missed (not resident as the window ran)
    static const bool swap_log = std::getenv("KURHAH_SWAP_LOG") != nullptr;
    std::vector<int32_t> miss_l;
    if (swap_log) {
        miss_l.assign((size_t) g.n_layers, 0);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            std::vector<uint8_t> seen((size_t) g.n_expert, 0);
            for (int64_t j = 0; j < (int64_t) rows * g.k; ++j) {
                const int32_t e = trace[l * kMaxRows * g.k + j];
                if (!seen[(size_t) e] && !resident_[(size_t) (l * g.n_expert + e)]) ++miss_l[(size_t) l];
                seen[(size_t) e] = 1;
            }
        }
    }
    // 1. publish the copies issued at the previous call
    publish_pending();
    if (h_pred_) {   // the prediction's recall against this window's routing (residency as of before the swaps)
        for (int64_t l = 1; l < g.n_layers; ++l) {
            const int32_t* a = trace + l * kMaxRows * g.k;
            const int32_t* pr = h_pred_ + l * kMaxRows * g.k;
            std::vector<uint8_t> in(g.n_expert, 0), used(g.n_expert, 0);
            for (int64_t j = 0; j < (int64_t) rows * g.k; ++j) { in[pr[j]] = 1; used[a[j]] = 1; }
            pred_layers++;
            for (int32_t e = 0; e < g.n_expert; ++e)
                if (in[e] && !resident_[(size_t) (l * g.n_expert + e)]) { pred_cand++; pred_cand_used += used[e]; }
            for (int64_t j = 0; j < (int64_t) rows * g.k; ++j) {
                const bool hit = in[a[j]] != 0, miss = !resident_[(size_t) (l * g.n_expert + a[j])];
                pred_all++; pred_hit += hit;
                if (miss) { pred_miss_all++; pred_miss_hit += hit; }
            }
        }
    }
    lap(0);
    // 2. heat: decay, then this window's routing
    for (float& h : heat_) h *= o_.adapt_decay;
    ++tick_;
    const bool lru = o_.adapt_policy == 1;
    // the eviction order: the coldest (heat), or the least recently routed (ties: the coldest)
    auto colder = [&](size_t c, size_t d) {
        if (lru && last_[c] != last_[d]) return last_[c] < last_[d];
        return heat_[c] < heat_[d];
    };
    // policy 2: the coldest resident not routed in the last adapt_protect_ windows, whatever the incoming expert's heat
    const bool heat_prot = o_.adapt_policy == 2;
    auto pick_victim = [&](int64_t l, size_t in) {   // a resident colder than `in`, not already leaving
        size_t victim = SIZE_MAX;
        for (int64_t x = 0; x < g.n_expert; ++x) {
            const size_t c = (size_t) (l * g.n_expert + x);
            if (!resident_[c] || victim_[c]) continue;
            if (heat_prot) {
                if (last_[c] > tick_ - adapt_protect_) continue;
                if (victim == SIZE_MAX || heat_[c] < heat_[victim]) victim = c;
            } else if (colder(c, victim == SIZE_MAX ? in : victim)) {
                victim = c;
            }
        }
        return victim;
    };
    std::vector<std::pair<float, size_t>> want, want_skip;
    // the miss skip's skipped experts of this window (skipw): every routed entry of the expert skipped, so it was not fetched
    std::vector<size_t> skipped;
    if (skipw) {
        for (int64_t l = layer_lo_; l < layer_hi_; ++l) {
            const int32_t* tr = trace + l * kMaxRows * g.k;
            for (int64_t j = 0; j < (int64_t) rows * g.k; ++j) {
                if (!(skipw[l * kMaxRows + j / g.k] >> (j % g.k) & 1u)) continue;
                bool all = true, first = true;
                for (int64_t q = 0; q < (int64_t) rows * g.k; ++q)
                    if (tr[q] == tr[j]) {
                        if (q < j) first = false;
                        if (!(skipw[l * kMaxRows + q / g.k] >> (q % g.k) & 1u)) all = false;
                    }
                if (all && first) skipped.push_back((size_t) (l * g.n_expert + tr[j]));
            }
        }
        std::sort(skipped.begin(), skipped.end());
        skip_seen_total += (int64_t) skipped.size();
    }
    auto was_skipped = [&](size_t i) { return std::binary_search(skipped.begin(), skipped.end(), i); };
    const bool land_later = o_.skip_land > 0 && skipw;
    for (int64_t l = layer_lo_; l < layer_hi_; ++l)
        for (int64_t j = 0; j < (int64_t) rows * g.k; ++j) {
            const size_t i = (size_t) (l * g.n_expert + trace[l * kMaxRows * g.k + j]);
            heat_[i] += 1.0f;
            last_[i] = tick_;
            usage_[i] += 1.0f;
            if (!resident_[i] && (!A.is_cold(l, trace[l * kMaxRows * g.k + j]) || held_map_.count(i)))
                (land_later && was_skipped(i) ? want_skip : want).emplace_back(heat_[i], i);
        }
    // 2b. adopt the missed experts the window's fetch landed in a free slot: no copy, only the tables change. The
    // landed expert takes its slot if its layer has a colder resident; the victim's slot becomes the landing slot.
    // (the prefetch's landing slots, then the GPU's missed experts' own ones)
    auto adopt = [&](std::vector<unsigned long long>& land, int32_t* log, int S, int n, unsigned long long* d_land) {
        if (land.empty()) return;
        std::vector<size_t> changed;
        // the fetch kernel logs the arena slot a landed expert was read from (the prefetch logs the expert itself)
        const bool slot_log = log == h_mlandlog_ || o_.prefetch == 0;
        for (int64_t l = layer_lo_; l < layer_hi_; ++l)
            for (int k = 0; k < n; ++k) {
                int32_t& e = log[l * S + k];
                if (e < 0) continue;
                if (slot_log && !logs_converted_) e = A.expert_at(l, e);
                if (e < 0) continue;
                const size_t i = (size_t) (l * g.n_expert + e);
                e = -1;
                changed.push_back(i);   // a prefetch may have pointed the device at the landing slot: resync it
                if (resident_[i] || inflight_[i]) continue;
                if (!slot_log) ++(last_[i] == tick_ ? pf_landed_routed : pf_landed_unrouted);
                if (!slot_log && pf_adopt_used_ && last_[i] != tick_) continue;   // a guess the window did not route: not worth a victim
                const size_t victim = pick_victim(l, i);
                if (victim == SIZE_MAX) continue;
                unsigned long long& slot = land[(size_t) (l * S + k)];
                if (excl_on_ && A.is_cold(l, (int32_t) (victim % (size_t) g.n_expert)) && spares_[(size_t) l].empty() && excl_skip_) {
                    // exclusive tier, no spare left for the copy back: adopting would drop the VRAM-only victim into neither tier
                    // (it went cold silently, and the landed expert kept a duplicate RAM copy). Not adopted (KURHAH_EXCL_SKIP=0: old way).
                    ++adopt_skipped_;
                    continue;
                }
                if (excl_on_ && A.is_cold(l, (int32_t) (victim % (size_t) g.n_expert)) && !spares_[(size_t) l].empty()) {
                    // exclusive tier: the victim has no RAM copy; it stays in the VRAM until its bytes are back in the RAM (the landed
                    // expert's own RAM slot takes them), the landing slot of the layer is replaced by a spare one meanwhile
                    const int32_t xe = (int32_t) (i % (size_t) g.n_expert);
                    int32_t dst;
                    if (!A.is_cold(l, xe)) { dst = const_cast<ExpertArena&>(A).unassign(l, xe); home_dirty_.push_back(i); }
                    else dst = ram_target(l, victim);
                    if (dst >= 0) {
                        off_[i] = slot;
                        resident_[i] = 1;
                        slot = spares_[(size_t) l].back();
                        spares_[(size_t) l].pop_back();
                        victim_[victim] = 1;
                        evicts_.push_back({victim, dst, off_[victim]});
                        ok(cudaMemcpyAsync(const_cast<ExpertArena&>(A).slot_ptr_rw(l, dst), (uint8_t*) base + off_[victim], A.layer(l).blob_bytes,
                                           cudaMemcpyDeviceToHost, evict_), "copy back");
                        evict_used_ = true;
                        changed.push_back(i);
                        ++adopted_total;
                        continue;
                    }
                    ++demoted_total;
                }
                off_[i] = slot;
                resident_[i] = 1;
                slot = off_[victim];
                off_[victim] = home_off(l, (int32_t) (victim % (size_t) g.n_expert));
                resident_[victim] = 0;
                changed.push_back(i);
                changed.push_back(victim);
                ++adopted_total;
            }
        if (!changed.empty()) {   // ordered before the next window on its own stream
            table_write(changed);
            ok(cudaMemcpyAsync(d_land, land.data(), land.size() * 8, cudaMemcpyHostToDevice, cs_), "landing slots");
            ok(cudaStreamSynchronize(cs_), "adopt");
        }
    };
    static const bool no_pf_adopt = [] { const char* v = std::getenv("KURHAH_PF_NO_ADOPT"); return v && std::atoi(v) != 0; }();
    if (no_pf_adopt && o_.prefetch > 0 && h_landlog_) {   // diagnostic: the prefetch's landings are forgotten, never adopted
        std::fill(h_landlog_, h_landlog_ + g.n_layers * o_.land_per_layer, -1);
    } else {
        adopt(land_, h_landlog_, o_.land_per_layer, o_.land_per_layer, d_land_);
    }
    adopt(mland_, h_mlandlog_, (int) miss_stride(), std::max(1, o_.land_misses), d_mland_);
    // 2c. (miss_spare) the misses that landed in a spare slot of their layer: their bytes are in the slot already, so a
    // swap of such an expert takes no copy. Its publication keeps the swaps' timing (the next adapt, as a copy would have).
    // An expert no swap takes gives its slot back (unborrow, below). The slots are lent again at the end of this call.
    std::unordered_map<size_t, unsigned long long> landed;   // expert -> the spare slot its bytes are in
    if (o_.miss_spare && h_mlandlog_ && !mland_.empty()) {
        const int64_t S = miss_stride(), L = std::max(1, o_.land_misses);
        for (int64_t l = layer_lo_; l < layer_hi_; ++l)
            for (int64_t k = L; k < S; ++k) {
                int32_t& e0 = h_mlandlog_[l * S + k];
                if (e0 < 0) continue;
                if (!logs_converted_) e0 = A.expert_at(l, e0);
                if (e0 < 0) continue;
                const size_t i = (size_t) (l * g.n_expert + e0);
                e0 = -1;
                unsigned long long& slot = mland_[(size_t) (l * S + k)];
                if (slot == ~0ull || resident_[i] || inflight_[i]) continue;   // not taken here: unborrow frees the slot
                landed[i] = slot;
                slot = ~0ull;
            }
    }
    unborrow();
    if (promote_on_ && !held_map_.empty()) promote_held();
    lap(1);
    std::sort(want.begin(), want.end(), [](auto& a, auto& b) { return a.first > b.first; });
    // land-later: the skipped experts after the others (by heat), at most skip_land of them
    std::sort(want_skip.begin(), want_skip.end(), [](auto& a, auto& b) { return a.first > b.first; });
    const size_t n_real = want.size();
    want.insert(want.end(), want_skip.begin(), want_skip.end());
    int skip_issued = 0;
    int ring_swaps = 0;
    const int max_ring_swaps = tier_ ? std::max(4, (tier_->ring_slots() - 2 * kRingKeepFree) / (peer_ec_ ? 2 : 1)) : 0;
    // 3. issue copies into free slots
    for (size_t wi = 0; wi < want.size(); ++wi) {
        const size_t i = want[wi].second;
        if ((int) pending_.size() >= o_.adapt_swaps) break;
        if (wi >= n_real && skip_issued >= o_.skip_land) break;
        if (resident_[i] || inflight_[i]) continue;
        const int64_t l = (int64_t) i / g.n_expert;
        auto& sp = spares_[(size_t) l];
        const auto lit = landed.find(i);
        const bool in_slot = lit != landed.end();
        if (!in_slot && sp.empty()) { ++swap_nospare_total; continue; }
        int ring = -1;
        if (A.is_cold(l, (int32_t) (i % (size_t) g.n_expert))) {   // the bytes are in the staging ring
            if (ring_swaps >= max_ring_swaps) continue;
            const auto it = held_map_.find(i);
            if (it == held_map_.end()) continue;
            ring = it->second;
        }
        const size_t victim = pick_victim(l, i);
        if (victim == SIZE_MAX) continue;
        inflight_[i] = 1;
        int32_t ram_dst = -1;   // exclusive tier: a victim with no RAM copy is copied back into a RAM slot before it leaves
        if (excl_on_ && A.is_cold(l, (int32_t) (victim % (size_t) g.n_expert))) {
            ram_dst = ram_target(l, victim);
            if (ram_dst < 0) ++demoted_total;
        }
        const unsigned long long slot = in_slot ? lit->second : sp.back();
        if (in_slot) landed.erase(lit);
        else sp.pop_back();
        victim_[victim] = 1;
        if (ring >= 0) { held_map_.erase(i); ++cold_swapins_total; ++ring_swaps; }
        pending_.push_back({i, victim, slot, ring, ram_dst, in_slot});
        if (wi >= n_real) ++skip_issued;
        if (skipw && was_skipped(i)) ++skip_swaps_total;
    }
    for (const auto& [i, slot] : landed) spares_[(size_t) (i / g.n_expert)].push_back(slot);   // no swap took these: free again
    lap(2);
    // the copies go out in layer order: the next window reaches layer 0 first, so its experts must land first
    std::sort(pending_.begin(), pending_.end(), [](const Pending& a, const Pending& b) { return a.in < b.in; });
    // the swaps follow the next window: its progress restarts from zero (no window runs, and no earlier wait is pending)
    if (h_prog_) *(volatile unsigned*) h_prog_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // one batch of copies per layer, then one launch publishing that layer's swaps: the copies have landed before
    // it, so from then on the plan of any layer the GPU reaches reads the new slots (the bytes are complete there; the
    // victims keep their own slots until the host publishes the swaps)
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attr_at = 0;
    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> sizes;
    int pub = 0;
    for (size_t i = 0; i < pending_.size();) {
        const int64_t l = (int64_t) pending_[i].in / g.n_expert;
        size_t j = i;
        dsts.clear(); srcs.clear(); sizes.clear();
        if (swap_spread_ > 0 && l >= swap_spread_) swap_wait(m_prog_, (unsigned) (l - swap_spread_ + 1), copy_);
        for (; j < pending_.size() && (int64_t) pending_[j].in / g.n_expert == l; ++j) {
            if (pending_[j].landed) continue;   // the window fetched its bytes into the slot: nothing to copy
            if (pending_[j].ring >= 0) {   // a cold expert: its three matrices from the ring, into the contiguous slot
                const DiskTier::Blob b = tier_->blob(pending_[j].ring);
                const ExpertLayer& X = A.layer(l);
                dsts.push_back((uint8_t*) base + pending_[j].slot);
                srcs.push_back(b.gate);
                sizes.push_back(X.gate_bytes);
                dsts.push_back((uint8_t*) base + pending_[j].slot + X.gate_bytes);
                srcs.push_back(b.up);
                sizes.push_back(X.up_bytes);
                dsts.push_back((uint8_t*) base + pending_[j].slot + X.gate_bytes + X.up_bytes);
                srcs.push_back(b.down);
                sizes.push_back(X.down_bytes);
                continue;
            }
            dsts.push_back((uint8_t*) base + pending_[j].slot);
            srcs.push_back(A.host_blob(l, (int32_t) (pending_[j].in % (size_t) g.n_expert)));
            sizes.push_back(A.layer(l).blob_bytes);
        }
        if (!dsts.empty())
            ok(cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), dsts.size(), &attr, &attr_at, 1, copy_),
               "swap in");
        for (size_t k = i; k < j; ++k)
            if (pending_[k].ram_dst >= 0) {   // the victim, VRAM -> RAM, on the other direction of the link
                ok(cudaMemcpyAsync(const_cast<ExpertArena&>(A).slot_ptr_rw(l, pending_[k].ram_dst), (uint8_t*) base + off_[pending_[k].out],
                                   A.layer(l).blob_bytes, cudaMemcpyDeviceToHost, evict_), "copy back");
                evict_used_ = true;
            }
        if (o_.publish_on_device) {
            for (size_t k = i; k < j; ++k) {
                h_pub_idx_[pub + (int) (k - i)] = (uint32_t) pending_[k].in;
                h_pub_val_[pub + (int) (k - i)] = pending_[k].slot;
            }
            scatter_u64(d_slot_off_, m_pub_idx_ + pub, m_pub_val_ + pub, (int) (j - i), copy_);
            pub += (int) (j - i);
        }
        i = j;
    }
    for (const Pending& q : pending_) inflight_[q.in] = 0;
    if (excl_on_ && !held_map_.empty()) promote_held_excl();
    swap_bytes_last = 0;
    for (const Pending& q : pending_)
        if (!q.landed) swap_bytes_last += A.layer((int64_t) q.in / g.n_expert).blob_bytes;
    if (evict_used_) {   // the copies back are part of what the next publish waits for
        ok(cudaEventRecord(evict_done_, evict_), "copy back event");
        ok(cudaStreamWaitEvent(copy_, evict_done_, 0), "copy back wait");
        evict_used_ = false;
    }
    ok(cudaEventRecord(copy_done_, copy_), "copy event");
    if (excl_on_) flush_homes();
    logs_converted_ = false;
    if (!held_map_.empty()) release_held();   // the cold experts no swap took
    if (o_.miss_spare && !mland_.empty()) {   // the next window's misses past land_misses land in the layer's free spares
        const int64_t S = miss_stride(), L = std::max(1, o_.land_misses);
        for (int64_t l = layer_lo_; l < layer_hi_; ++l) {
            auto& sp = spares_[(size_t) l];
            for (int64_t k = L; k < S; ++k) {
                unsigned long long& slot = mland_[(size_t) (l * S + k)];
                if (slot != ~0ull || sp.empty()) continue;
                slot = sp.back();
                sp.pop_back();
            }
        }
        ok(cudaMemcpyAsync(d_mland_, mland_.data(), mland_.size() * 8, cudaMemcpyHostToDevice, cs_), "miss landing slots");
        ok(cudaStreamSynchronize(cs_), "miss landing slots");
    }
    if (swap_log) {   // per layer with a miss or a swap: the misses, the swaps copied from the RAM, the swaps that landed in place
        std::vector<int32_t> cop((size_t) g.n_layers, 0), lan((size_t) g.n_layers, 0);
        for (const Pending& q : pending_) {
            const int64_t l = (int64_t) q.in / g.n_expert;
            (q.landed ? lan : cop)[(size_t) l] += 1;
        }
        for (int64_t l = 0; l < g.n_layers; ++l)
            if (miss_l[(size_t) l] || cop[(size_t) l] || lan[(size_t) l])
                std::fprintf(stderr, "swaplog layer %lld miss %d copied %d landed %d\n", (long long) l, miss_l[(size_t) l], cop[(size_t) l], lan[(size_t) l]);
    }
    lap(3);
    if (at && ++at_n % 200 == 0)
        std::fprintf(stderr, "kurhah adapt: publish %.3f, heat+adopt %.3f, choose %.3f, issue %.3f ms per call\n",
                     at_ms[0] / at_n, at_ms[1] / at_n, at_ms[2] / at_n, at_ms[3] / at_n);
}

// Promotion (--disk-promote): the cold experts the last window read, still in the staging ring, that are hotter than the
// coolest resident expert of their layer that is neither in the VRAM nor on its way there, take that expert's arena slot
// (it becomes cold: its bytes are on the disk). The three matrices are copied from the ring into the slot (on the CPU
// pool, in parallel), then the tables follow: the expert's offset in both device tables, the host mirror, the arena's slot
// map. Between windows only: no kernel reads the arena then, and the swaps in flight read other experts. Only bytes move.
void ExpertCache::promote_held() {
    const ExpertCacheGeometry& g = g_;
    ExpertArena& A = const_cast<ExpertArena&>(arena_);   // the slot map is the window's to change, between windows
    struct Pr { size_t c, v; int ring; };
    std::vector<Pr> prs;
    std::vector<uint8_t> taken(heat_.size(), 0);   // victims already chosen, experts of pending swaps
    for (const Pending& q : pending_) taken[q.in] = taken[q.out] = 1;
    std::vector<std::pair<float, size_t>> cand;
    for (const auto& [i, slot] : held_map_) cand.emplace_back(heat_[i], i);
    std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (const auto& [hc, c] : cand) {
        if ((int) prs.size() >= kMaxPromote) break;
        const int64_t l = (int64_t) c / g.n_expert;
        // the coolest resident expert of the layer that is not in the VRAM, on its way there, or leaving it
        size_t v = SIZE_MAX;
        for (int64_t x = 0; x < g.n_expert; ++x) {
            const size_t i = (size_t) (l * g.n_expert + x);
            if (A.is_cold(l, (int32_t) x) || resident_[i] || victim_[i] || inflight_[i] || taken[i]) continue;
            if (off_[i] != home_off(l, (int32_t) x)) continue;   // pointing elsewhere (a landing slot): leave it
            if (v == SIZE_MAX || heat_[i] < heat_[v] || (heat_[i] == heat_[v] && last_[i] < last_[v])) v = i;
        }
        if (v == SIZE_MAX || !(hc > heat_[v])) continue;
        taken[v] = 1;
        prs.push_back({c, v, held_map_[c]});
    }
    if (prs.empty()) return;
    // the bytes first (the slot of v is quiet: v is not routed to anything that runs now)
    std::vector<std::function<void()>> jobs;
    for (const Pr& p : prs) {
        const int64_t l = (int64_t) p.c / g.n_expert;
        const ExpertLayer& X = A.layer(l);
        uint8_t* dst = A.host_blob_rw(l, (int32_t) (p.v % (size_t) g.n_expert));
        const DiskTier::Blob b = tier_->blob(p.ring);
        jobs.push_back([=] { std::memcpy(dst, b.gate, X.gate_bytes); });
        jobs.push_back([=] { std::memcpy(dst + X.gate_bytes, b.up, X.up_bytes); });
        jobs.push_back([=] { std::memcpy(dst + X.gate_bytes + X.up_bytes, b.down, X.down_bytes); });
    }
    pool_->run((int) jobs.size(), [&](int k) { jobs[(size_t) k](); });
    std::vector<size_t> changed;
    for (const Pr& p : prs) {
        const int64_t l = (int64_t) p.c / g.n_expert;
        const int32_t ce = (int32_t) (p.c % (size_t) g.n_expert), ve = (int32_t) (p.v % (size_t) g.n_expert);
        A.promote(l, ce, ve);
        if (disk_check_) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            const ExpertLayer& X = A.layer(l);
            const Gguf& gf = A.gguf();
            const uint8_t* b = A.host_blob(l, ce);
            if (std::memcmp(b, gf.at(pre + "ffn_gate_exps.weight").data + (uint64_t) ce * X.gate_bytes, X.gate_bytes) ||
                std::memcmp(b + X.gate_bytes, gf.at(pre + "ffn_up_exps.weight").data + (uint64_t) ce * X.up_bytes, X.up_bytes) ||
                std::memcmp(b + X.gate_bytes + X.up_bytes, gf.at(pre + "ffn_down_exps.weight").data + (uint64_t) ce * X.down_bytes, X.down_bytes))
                fail("promotion: expert " + std::to_string(ce) + " of layer " + std::to_string(l) + " is not the file's");
            ++disk_checked_;
        }
        off_[p.c] = home_off(l, ce);
        off_[p.v] = home_off(l, ve);   // cold: its sentinel
        changed.push_back(p.c);
        changed.push_back(p.v);
        tier_->release(p.ring);
        held_map_.erase(p.c);
        ++cold_promoted_total;
    }
    table_write(changed);
    table_write(changed, d_home_);
    ok(cudaStreamSynchronize(cs_), "promotion");
}

void ExpertCache::table_write(const std::vector<size_t>& idx, unsigned long long* table) {
    ScopedDevice sd(dev_id_);
    for (size_t at = 0; at < idx.size(); at += kTableWrites) {   // staging reused: each chunk waits for the last
        if (at) ok(cudaStreamSynchronize(cs_), "table write");
        const int n = (int) std::min<size_t>(kTableWrites, idx.size() - at);
        for (int k = 0; k < n; ++k) {
            h_sc_idx_[k] = (uint32_t) idx[at + k];
            h_sc_val_[k] = off_[idx[at + k]];
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        scatter_u64(table ? table : d_slot_off_, m_sc_idx_, m_sc_val_, n, cs_);
    }
}

void ExpertCache::table_write_home(const std::vector<size_t>& idx) {
    ScopedDevice sd(dev_id_);
    const ExpertCacheGeometry& g = g_;
    for (size_t at = 0; at < idx.size(); at += kTableWrites) {
        if (at) ok(cudaStreamSynchronize(cs_), "home write");
        const int n = (int) std::min<size_t>(kTableWrites, idx.size() - at);
        for (int k = 0; k < n; ++k) {
            const size_t i = idx[at + k];
            h_sc_idx_[k] = (uint32_t) i;
            h_sc_val_[k] = home_off((int64_t) i / g.n_expert, (int32_t) (i % (size_t) g.n_expert));
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        scatter_u64(d_home_, m_sc_idx_, m_sc_val_, n, cs_);
    }
}

// The arena's slot map changed (exclusive tier): the device's home table and the table entries of experts that are not in the VRAM follow.
void ExpertCache::flush_homes() {
    ScopedDevice sd(dev_id_);
    if (!slot_dirty_.empty()) {
        std::sort(slot_dirty_.begin(), slot_dirty_.end());
        slot_dirty_.erase(std::unique(slot_dirty_.begin(), slot_dirty_.end()), slot_dirty_.end());
        table_write(slot_dirty_);
        ok(cudaStreamSynchronize(cs_), "table write");   // the staging is reused by the next write: its kernel must have run
        slot_dirty_.clear();
    }
    if (!home_dirty_.empty()) {
        std::sort(home_dirty_.begin(), home_dirty_.end());
        home_dirty_.erase(std::unique(home_dirty_.begin(), home_dirty_.end()), home_dirty_.end());
        table_write_home(home_dirty_);
        ok(cudaStreamSynchronize(cs_), "home write");
        home_dirty_.clear();
    }
}

// An arena slot for an expert that leaves the VRAM with no copy in the RAM (exclusive tier), taken between windows: an empty
// slot, else the slot of an expert that is in the VRAM (its RAM copy is redundant; the hottest is taken, it is the least likely
// to be evicted soon), else the slot of the coolest RAM expert if it is colder than the incoming one (it becomes cold). The
// slot is unassigned (nobody reads it until the caller assigns it). -1: none, the victim goes cold.
int32_t ExpertCache::ram_target(int64_t l, size_t incoming) {
    const ExpertCacheGeometry& g = g_;
    ExpertArena& A = const_cast<ExpertArena&>(arena_);
    auto& fr = free_ram_[(size_t) l];
    if (!fr.empty()) {
        const int32_t s = fr.back();
        fr.pop_back();
        ++rt_free_;
        return s;
    }
    const bool lru = o_.adapt_policy == 1;
    auto colder = [&](size_t c, size_t d) {
        if (lru && last_[c] != last_[d]) return last_[c] < last_[d];
        return heat_[c] < heat_[d];
    };
    size_t dup = SIZE_MAX, cool = SIZE_MAX;
    for (int32_t x = 0; x < g.n_expert; ++x) {
        if (A.is_cold(l, x)) continue;
        const size_t i = (size_t) (l * g.n_expert + x);
        if (victim_[i] || inflight_[i]) continue;
        if (resident_[i]) {
            if (off_[i] == home_off(l, x)) continue;   // pointing at an arena landing: not a plain VRAM copy
            if (dup == SIZE_MAX || colder(dup, i)) dup = i;   // the hottest duplicate
        } else {
            if (off_[i] != home_off(l, x)) continue;   // pointing elsewhere (a landing slot): leave it
            if (cool == SIZE_MAX || colder(i, cool)) cool = i;
        }
    }
    if (dup != SIZE_MAX) {
        home_dirty_.push_back(dup);
        ++rt_dup_;
        return A.unassign(l, (int32_t) (dup % (size_t) g.n_expert));
    }
    if (cool != SIZE_MAX && colder(cool, incoming)) {
        const int32_t s = A.unassign(l, (int32_t) (cool % (size_t) g.n_expert));
        off_[cool] = home_off(l, (int32_t) (cool % (size_t) g.n_expert));   // cold: the sentinel
        ++rt_cool_;
        slot_dirty_.push_back(cool);
        home_dirty_.push_back(cool);
        return s;
    }
    return -1;
}

// Speculative cold reads (--disk-spec): the predictor's candidates for layer l whose predicted weight is at least spec_min_, and
// that are cold, are read ahead (at most spec_cap_ of them, the heaviest first, never ahead of a critical read).
void ExpertCache::spec_try(int64_t l, int T, std::vector<uint8_t>& done) {
    if (spec_min_ <= 0 || l < 1 || l >= g_.n_layers || done[(size_t) l]) return;
    if (*(volatile uint32_t*) &h_spec_flag_[l] != win_gen_) return;
    done[(size_t) l] = 1;
    std::atomic_thread_fence(std::memory_order_acquire);
    const ExpertCacheGeometry& g = g_;
    const ExpertArena& A = arena_;
    std::vector<std::pair<float, int32_t>> cand;
    for (int i = 0; i < T * (int) g.k; ++i) {
        const int32_t e = ((volatile int32_t*) h_spec_ids_)[(size_t) l * kMaxRows * g.k + i];
        const float w = ((volatile float*) h_spec_w_)[(size_t) l * kMaxRows * g.k + i];
        if (e < 0 || e >= g.n_expert || w < spec_min_ || !A.is_cold(l, e) || resident_[(size_t) (l * g.n_expert + e)]) continue;
        bool seen = false;
        for (auto& c : cand) if (c.second == e) { c.first = std::max(c.first, w); seen = true; }
        if (!seen) cand.emplace_back(w, e);
    }
    std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
    int n = 0;
    for (const auto& [w, e] : cand) {
        if (n >= spec_cap_) break;
        const size_t idx = (size_t) (l * g.n_expert + e);
        if (spec_map_.count(idx) || held_map_.count(idx)) continue;
        if (tier_->free_slots() <= kRingKeepFree / 2) break;
        const int sl = tier_->request(l, e, false);
        if (sl < 0) break;
        spec_map_[idx] = sl;
        ++spec_issued_total;
        ++n;
    }
}

// The cold experts of a layer, read and used in a fixed order. Before, the batches were "whatever had landed by now", the
// keep decisions read the ring's free slots at each landing, and a stalled request released the kept slots: all three
// depended on the timing of the reads, so the set of experts kept for adapt() (and so the next windows' swaps and CPU
// share) differed from run to run. Now the host's sequence of requests, publications, keeps and releases is a function of
// `todo` and of the ring's room after the host's own calls: the GPU's experts are published in todo order, the CPU's are
// computed in groups of kColdGroup in todo order (each group once all its reads have landed, never a partial group), and a
// slot is kept for adapt() or given back right after its use. A request that finds the ring full gives back the kept slots
// first (the same ones, in the same order, every run). Only the time spent waiting depends on the timing.
double ExpertCache::cold_layer(int64_t l, const std::vector<int32_t>& todo, size_t n_gpu, bool keep_ok, const std::function<void()>& overlap,
                               const std::function<void(const std::vector<int32_t>&, const std::vector<int>&)>& compute_batch,
                               const std::function<void(int32_t, int)>& publish_gpu) {
    constexpr size_t kColdGroup = 4;
    struct Live { int32_t e; int slot; };
    std::vector<Live> live;   // live[i]: the ring slot of todo[i] (the requests go out in todo order, so the index is the todo index)
    size_t next = 0;
    auto issue = [&] {
        while (next < todo.size()) {
            const int32_t e = todo[next];
            int sl;
            const auto sp = spec_map_.find((size_t) (l * g_.n_expert + e));
            if (sp != spec_map_.end()) {   // read ahead by the speculative reads (--disk-spec): the layer waits for it now
                sl = sp->second;
                spec_map_.erase(sp);
                tier_->prioritize(sl);
                ++spec_hit_total;
            } else {
                sl = tier_->request(l, e, true);
            }
            if (sl < 0) break;
            live.push_back({e, sl});
            ++next;
        }
    };
    auto requested = [&](size_t i) {   // todo[i] has a slot: a full ring gives back the kept slots first
        issue();
        while (live.size() <= i) {
            if (!held_map_.empty()) release_held();
            else if (peer_ec_ && !peer_ec_->held_map_.empty()) peer_ec_->release_held();
            else fail("cold expert schedule: no staging slot for the layer's experts (the ring is full)");
            issue();
        }
    };
    auto settle = [&](const Live& v, bool gpu) {   // the slot after its use: kept for adapt(), else given back
        // a GPU expert's slot is read by the layer's fetch kernel: handed to held_map_ once the layer is past (never
        // released early by a stalled request of this layer)
        const size_t idx = (size_t) (l * g_.n_expert + v.e);
        if (gpu) gpu_live_.push_back({l, idx, v.slot, keep_ok});
        else if (keep_ok && can_hold() && !held_map_.count(idx)) held_map_[idx] = v.slot;
        else tier_->release(v.slot);
    };
    double wait_us = 0;
    auto wait_slot = [&](int slot) {
        const auto t0 = std::chrono::steady_clock::now();
        tier_->wait(slot);
        wait_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    };
    issue();
    if (overlap) overlap();   // the CPU's resident experts, computed while the reads are in flight
    size_t n_gpu_done = 0;
    for (; n_gpu_done < n_gpu; ++n_gpu_done) {
        requested(n_gpu_done);
        wait_slot(live[n_gpu_done].slot);
        publish_gpu(live[n_gpu_done].e, live[n_gpu_done].slot);
        settle(live[n_gpu_done], true);
    }
    std::vector<int> slot_of((size_t) g_.n_expert, -1);
    for (size_t g0 = n_gpu; g0 < todo.size(); g0 += kColdGroup) {
        const size_t g1 = std::min(todo.size(), g0 + kColdGroup);
        requested(g1 - 1);
        std::vector<int32_t> batch;
        for (size_t i = g0; i < g1; ++i) {
            wait_slot(live[i].slot);
            batch.push_back(live[i].e);
            slot_of[(size_t) live[i].e] = live[i].slot;
        }
        std::sort(batch.begin(), batch.end());
        compute_batch(batch, slot_of);
        for (size_t i = g0; i < g1; ++i) {
            settle(live[i], false);
            slot_of[(size_t) live[i].e] = -1;
        }
        issue();   // the room the group gave back: the next experts' reads go out now
    }
    return wait_us;
}

// Exclusive tier, second chance: a cold expert read twice within 64 adapt() calls takes a RAM slot (an empty one, a redundant
// duplicate's, or the coolest RAM expert's when colder). The bytes come from the ring on the CPU pool. Between windows.
void ExpertCache::promote_held_excl() {
    const ExpertCacheGeometry& g = g_;
    ExpertArena& A = const_cast<ExpertArena&>(arena_);
    struct Pr { size_t c; int32_t slot; int ring; };
    std::vector<Pr> prs;
    std::vector<std::pair<float, size_t>> cand;
    for (const auto& [i, slot] : held_map_) {
        const bool again = cold_seen_[i] > 0 && tick_ - cold_seen_[i] <= 64;
        cold_seen_[i] = tick_;
        if (again) cand.emplace_back(heat_[i], i);
    }
    std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (const auto& [hc, c] : cand) {
        if ((int) prs.size() >= kMaxPromoteExcl) break;
        const int64_t l = (int64_t) c / g.n_expert;
        if (resident_[c] || inflight_[c]) continue;
        const int32_t s = ram_target(l, c);
        if (s < 0) continue;
        prs.push_back({c, s, held_map_[c]});
    }
    if (prs.empty()) return;
    std::vector<std::function<void()>> jobs;
    for (const Pr& p : prs) {
        const int64_t l = (int64_t) p.c / g.n_expert;
        const ExpertLayer& X = A.layer(l);
        uint8_t* dst = A.slot_ptr_rw(l, p.slot);
        const DiskTier::Blob b = tier_->blob(p.ring);
        jobs.push_back([=] { std::memcpy(dst, b.gate, X.gate_bytes); });
        jobs.push_back([=] { std::memcpy(dst + X.gate_bytes, b.up, X.up_bytes); });
        jobs.push_back([=] { std::memcpy(dst + X.gate_bytes + X.up_bytes, b.down, X.down_bytes); });
    }
    pool_->run((int) jobs.size(), [&](int k) { jobs[(size_t) k](); });
    for (const Pr& p : prs) {
        const int64_t l = (int64_t) p.c / g.n_expert;
        const int32_t ce = (int32_t) (p.c % (size_t) g.n_expert);
        A.assign(l, ce, p.slot);
        if (disk_check_) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            const ExpertLayer& X = A.layer(l);
            const Gguf& gf = A.gguf();
            const uint8_t* b = A.host_blob(l, ce);
            if (std::memcmp(b, gf.at(pre + "ffn_gate_exps.weight").data + (uint64_t) ce * X.gate_bytes, X.gate_bytes) ||
                std::memcmp(b + X.gate_bytes, gf.at(pre + "ffn_up_exps.weight").data + (uint64_t) ce * X.up_bytes, X.up_bytes) ||
                std::memcmp(b + X.gate_bytes + X.up_bytes, gf.at(pre + "ffn_down_exps.weight").data + (uint64_t) ce * X.down_bytes, X.down_bytes))
                fail("promotion: expert " + std::to_string(ce) + " of layer " + std::to_string(l) + " is not the file's");
            ++disk_checked_;
        }
        off_[p.c] = home_off(l, ce);
        slot_dirty_.push_back(p.c);
        home_dirty_.push_back(p.c);
        tier_->release(p.ring);
        held_map_.erase(p.c);
        ++cold_promoted_total;
    }
}

// Start of the exclusive tier: the RAM slots of experts that sit in the VRAM too (duplicates, after the cache fill) are given
// to the best-ranked cold experts of their layer, read from the model files through the staging ring; a few slots per layer
// stay empty (the copies back from the VRAM land there). Before the first window.
void ExpertCache::excl_fill() {
    ScopedDevice sd(dev_id_);
    const ExpertCacheGeometry& g = g_;
    ExpertArena& A = const_cast<ExpertArena&>(arena_);
    const auto t0 = std::chrono::steady_clock::now();
    struct Job { int64_t l; int32_t c; int32_t slot; };
    std::vector<Job> jobs;
    int64_t freed = 0, dup_total = 0;
    for (int64_t l = layer_lo_; l < layer_hi_; ++l) {
        std::vector<int32_t> dups, cold;
        for (int32_t x = 0; x < g.n_expert; ++x) {
            const size_t i = (size_t) (l * g.n_expert + x);
            if (resident_[i]) { if (!A.is_cold(l, x)) dups.push_back(x); }
            else if (A.is_cold(l, x)) cold.push_back(x);
        }
        dup_total += (int64_t) dups.size();
        auto by_rank = [&](int32_t a, int32_t b) { return prior_rank_[(size_t) (l * g.n_expert + a)] < prior_rank_[(size_t) (l * g.n_expert + b)]; };
        std::sort(dups.begin(), dups.end(), by_rank);   // the most stable VRAM residents first
        std::sort(cold.begin(), cold.end(), by_rank);   // the best cold experts first
        size_t d = 0;
        for (int k = 0; k < o_.spare_per_layer && d < dups.size(); ++k, ++d) {   // empty slots for the copies back
            free_ram_[(size_t) l].push_back(A.unassign(l, dups[d]));
            home_dirty_.push_back((size_t) (l * g.n_expert + dups[d]));
            ++freed;
        }
        for (size_t c = 0; c < cold.size() && d < dups.size(); ++c, ++d) {
            const int32_t y = dups[d];
            const int32_t s = A.unassign(l, y);
            home_dirty_.push_back((size_t) (l * g.n_expert + y));
            jobs.push_back({l, cold[c], s});
        }
    }
    // read them: as many as the ring has slots for in flight, copied into the arena by the pool as they land
    struct Live { size_t j; int slot; bool landed; };
    std::vector<Live> live;
    size_t next = 0, done = 0;
    while (done < jobs.size()) {
        while (next < jobs.size()) {
            const int sl = tier_->request(jobs[next].l, jobs[next].c, false);
            if (sl < 0) break;
            live.push_back({next, sl, false});
            ++next;
        }
        tier_->pump();
        std::vector<Live*> ready;
        for (Live& v : live) {
            if (v.slot < 0) continue;
            if (!v.landed && tier_->done(v.slot)) v.landed = true;
            if (v.landed) ready.push_back(&v);
        }
        if (ready.empty()) { _mm_pause(); continue; }
        std::vector<std::function<void()>> copies;
        for (Live* v : ready) {
            const Job& jb = jobs[v->j];
            const ExpertLayer& X = A.layer(jb.l);
            uint8_t* dst = A.slot_ptr_rw(jb.l, jb.slot);
            const DiskTier::Blob b = tier_->blob(v->slot);
            copies.push_back([=] { std::memcpy(dst, b.gate, X.gate_bytes); });
            copies.push_back([=] { std::memcpy(dst + X.gate_bytes, b.up, X.up_bytes); });
            copies.push_back([=] { std::memcpy(dst + X.gate_bytes + X.up_bytes, b.down, X.down_bytes); });
        }
        pool_->run((int) copies.size(), [&](int k) { copies[(size_t) k](); });
        for (Live* v : ready) {
            const Job& jb = jobs[v->j];
            A.assign(jb.l, jb.c, jb.slot);
            if (disk_check_) {
                const std::string pre = "blk." + std::to_string(jb.l) + ".";
                const ExpertLayer& X = A.layer(jb.l);
                const Gguf& gf = A.gguf();
                const uint8_t* b = A.host_blob(jb.l, jb.c);
                if (std::memcmp(b, gf.at(pre + "ffn_gate_exps.weight").data + (uint64_t) jb.c * X.gate_bytes, X.gate_bytes) ||
                    std::memcmp(b + X.gate_bytes, gf.at(pre + "ffn_up_exps.weight").data + (uint64_t) jb.c * X.up_bytes, X.up_bytes) ||
                    std::memcmp(b + X.gate_bytes + X.up_bytes, gf.at(pre + "ffn_down_exps.weight").data + (uint64_t) jb.c * X.down_bytes, X.down_bytes))
                    fail("exclusive fill: expert " + std::to_string(jb.c) + " of layer " + std::to_string(jb.l) + " is not the file's");
                ++disk_checked_;
            }
            const size_t i = (size_t) (jb.l * g.n_expert + jb.c);
            off_[i] = home_off(jb.l, jb.c);
            slot_dirty_.push_back(i);
            home_dirty_.push_back(i);
            tier_->release(v->slot);
            v->slot = -1;
            ++done;
            ++excl_filled_total;
        }
    }
    flush_homes();
    ok(cudaStreamSynchronize(cs_), "exclusive fill");
    int64_t still_cold = 0;
    for (int64_t l = layer_lo_; l < layer_hi_; ++l)
        for (int32_t x = 0; x < g.n_expert; ++x) still_cold += A.is_cold(l, x) && !resident_[(size_t) (l * g.n_expert + x)];
    std::fprintf(stderr, "kurhah exclusive RAM tier: %lld VRAM duplicates in the RAM, %lld cold experts read into their slots in %.2f s, %lld slots left empty for the copies back; %lld experts are in neither the RAM nor the VRAM (%.2f%%)\n",
                 (long long) dup_total, (long long) excl_filled_total, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 (long long) freed, (long long) still_cold, 100.0 * (double) still_cold / (double) (g.n_layers * g.n_expert));
}

bool ExpertCache::save_profile(const std::string& path) const {
    if (!cache_) return false;
    const ExpertCacheGeometry& g = g_;
    const size_t n = (size_t) (g.n_layers * g.n_expert);
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (resident_[a] != resident_[b]) return resident_[a] > resident_[b];
        if (usage_[a] != usage_[b]) return usage_[a] > usage_[b];
        return prior_rank_[a] < prior_rank_[b];
    });
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[5] = {1, (uint32_t) g.n_layers, (uint32_t) g.n_expert, (uint32_t) n, (uint32_t) n};
    std::vector<uint16_t> pairs(2 * n);
    std::vector<int32_t> rank(n);
    for (size_t r = 0; r < n; ++r) {
        pairs[2 * r] = (uint16_t) (order[r] / (size_t) g.n_expert);
        pairs[2 * r + 1] = (uint16_t) (order[r] % (size_t) g.n_expert);
        rank[order[r]] = (int32_t) r;
    }
    bool good = std::fwrite(o_.kurhah_profile ? "CHRP" : "STRP", 1, 4, f) == 4 && std::fwrite(hdr, 4, 5, f) == 5 &&
                std::fwrite(pairs.data(), 2, pairs.size(), f) == pairs.size() &&
                std::fwrite(rank.data(), 4, rank.size(), f) == rank.size();
    good = std::fclose(f) == 0 && good;
    return good && std::rename(tmp.c_str(), path.c_str()) == 0;
}

bool ExpertCache::pf_layer_stats(std::vector<unsigned long long>& out) const {
    ScopedDevice sd(dev_id_);
    if (!d_pflst_) return false;
    out.resize((size_t) pf_lstats_words());
    ok(cudaMemcpy(out.data(), d_pflst_, out.size() * 8, cudaMemcpyDeviceToHost), "prefetch layer stats");
    return true;
}

bool ExpertCache::pf_counters(unsigned long long out[6]) const {
    ScopedDevice sd(dev_id_);
    if (!d_pfst_) return false;
    ok(cudaMemcpy(out, d_pfst_, 6 * 8, cudaMemcpyDeviceToHost), "prefetch counters");
    return true;
}

}  // namespace kurhah
