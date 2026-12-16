// Kurhah: the expert cache, extracted out of Window (M-a2 of docs/PLAN-GLM53.fr.md).
//
// What it is: the VRAM slot region that holds the routed experts of a model (as many as fit, the profile's top-ranked
// first), the host and device residency tables that say where each (layer, expert) lives, the adaptive policy that
// swaps hot missed experts in between windows, the landing / prefetch slots a window's fetch lands in, the lending of
// the region's tail to the prompt path (Prefill) and the lazily mapped granules the K/V of the window take from its
// tail, and the state of the exclusive RAM tier (stage S2 of docs/PLAN-TIER-DISQUE.fr.md: cold experts, the staging
// ring's held / speculative reads, RAM slot bookkeeping). Only bytes move and table entries change here: no kernel,
// no arithmetic, no launch order of a window belongs to this class.
//
// A window class that owns an ExpertCache (Window for Qwen; the GLM window of wave 2) must provide:
//   1. the arena: an ExpertArena whose layer index is the cache's layer index (blob bytes per layer may differ), and
//      optionally the model's DiskTier (null: every expert is resident in the arena);
//   2. the geometry {n_layers, n_expert, k} and ExpertCacheOptions (the fields are documented there);
//   3. the main stream (bind()): table writes are ordered on it, before the next window; the CPU pool (bind(), may be
//      null when there is no CPU share and no cold expert) for the tier's promotions;
//   4. device memory for the tables inside its own device block, carved with carve(), IN THAT ORDER, from the same
//      Bump it counts and then allocates with (so the window's buffers keep their offsets): the captured graph reads
//      d_res(), d_slot_off(), d_home(), d_land(), d_mland(), pf_list(), the prediction buffers, the landing logs
//      (m_landlog(), m_mlandlog()), the cold table and the speculative-read mailbox through the accessors below;
//   5. its routed-expert trace (the ids of every layer and row of the last window, layer l, row t at
//      [l * kMaxRows * k + t * k]) handed to adapt() between windows, with the number of rows;
//   6. the call order: construct, set_granule() (when the K/V is lazily backed), carve() twice (count, real),
//      bind(), init_lists(), setup(), init_tables(), [record graphs], fill_cache() when there is a profile,
//      start(); then per window begin_window() ... window_done(), and adapt() between windows;
//   7. the window's own CPU service (doorbell, pool, ring reads of cold experts): it drives the tier through the
//      public members held_map_, spec_map_, gpu_live_, h_cold_tab_ ... and the helpers layer_reached(), spec_try(),
//      window_done(); a cold expert's bytes are never the cache's business until adapt() sees them in held_map_.
// Nothing in this class knows which model it serves.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "arena.h"
#include "cpu_pool.h"
#include "disk_tier.h"
#include "kernels.h"
#include "ram_plan.h"
#include "vram_budget.h"

namespace kurhah {

struct ExpertCacheGeometry {
    int64_t n_layers = 0;   // layers of the arena that hold routed experts (the cache's layer index is the arena's)
    int64_t n_expert = 0;
    int64_t k = 0;          // routed experts per token
};

struct ExpertCacheOptions {
    bool trace_ids = false;         // the window hands its routed ids to adapt() (without them the cache is static)
    std::string profile;            // expert profile (CHRP, or the legacy STRP): the VRAM cache holds its top-ranked experts
    bool kurhah_profile = false;    // only Kurhah's CHRP profile is read, and save_profile writes CHRP (DeepSeek); false: STRP is accepted and written
    std::string cache_quota;        // optional: n_layers integers, the slots each layer may take
    // left free after the cache is filled: runtime.total() (vram_budget.h: what the window allocates after the fill, set by the
    // window before fill_cache()); >= 0: this many MiB instead (--reserve-mib; KURHAH_RESERVE_MIB overrides both)
    int64_t vram_reserve_mib = -1;
    VramRuntime runtime;
    int64_t cache_max_slots = -1;   // cap on cached experts (-1: as many as fit)
    int adapt_swaps = 160;          // per adapt(): hot missed experts copied in (they replace their layer's coldest)
    int spare_per_layer = 6;
    bool publish_on_device = true;  // a swapped-in expert is used as soon as its copy lands
    int prefetch = 2;               // per layer: predicted experts copied ahead into landing slots
    bool pf_abort = false;          // DsWindow: a guess the layer does not route stops copying at its plan (kernels.cu LandCtx)
    // the default of the abort above when KURHAH_PF_ABORT is not set: its stop races the plan (a guess the plan has not seen
    // yet may or may not be published), so a model that sets this false runs without it unless KURHAH_PF_ABORT=1
    bool pf_stop_default = true;
    bool predict = false;
    bool predict_stats = false;
    int land_per_layer = 0;
    int land_misses = 2;
    // DsWindow (KURHAH_MISS_SPARE): a missed expert past the land_misses slots of its layer is fetched into one of the
    // layer's spare slots, so a swap of it later needs no second copy (ExpertCache::adapt step 2c). Off: the old way.
    bool miss_spare = false;
    int adapt_policy = 1;           // the victim of a swap or adoption: 0 the coldest (heat), 1 least recently routed
    float adapt_decay = 0.97f;
    // DsWindow miss skip, land-later: with the window's skip words handed to adapt(), the skipped experts (every entry
    // skipped) are swapped in after the other missed experts, at most skip_land per call. 0: they compete by heat (as before).
    int skip_land = 0;
    bool fused_plan = false;        // the window runs the fused plan (staged, overlapped misses, no hash split)
    bool cpu_on = false;            // the host serves a CPU list each layer (a CPU share, or cold experts)
    bool tier_swapin = false;       // Model::tier_swapin()
    bool tier_promote = false;      // Model::tier_promote()
    TierOptions tier;
    int device_id = 0;       // CUDA device owning this ExpertCache (0 default; 1 for GPU1 in 2-GPU split)
    int64_t layer_lo = 0;    // inclusive layer range owned by this cache
    int64_t layer_hi = 0;    // exclusive layer range (0 => g.n_layers)               // Model::tier_options()
};

class ExpertCache {
public:
    static constexpr int kMaxRows = 8;        // rows per window the trace and the prediction buffers are laid out for
    static constexpr int kRingKeepFree = 24;  // ring slots left free for the reads of the layers to come when cold experts are held
    static constexpr int kTableWrites = 8192;

    ExpertCache(const ExpertArena& arena, DiskTier* tier, const ExpertCacheGeometry& g, const ExpertCacheOptions& o);
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // ---- construction, in the order of the contract above ----
    // The device tables of the window's block, in this order: residency, slot offsets, the prediction buffers, the
    // prefetch lists, the per-layer offsets, the home table, the landing slots. B has take<T>(n).
    template <class B> void carve(B& b) {
        const uint64_t n_slots = (uint64_t) g_.n_layers * (uint64_t) g_.n_expert, T = kMaxRows, K = (uint64_t) g_.k;
        d_res_ = b.template take<int32_t>(n_slots);
        d_slot_off_ = b.template take<unsigned long long>(n_slots);
        pred_logits_ = b.template take<float>(T * (uint64_t) g_.n_expert);
        pred_w_ = b.template take<float>((uint64_t) g_.n_layers * T * K);   // per layer: a late prefetch never reads another's
        pred_ids_ = b.template take<int32_t>((uint64_t) g_.n_layers * T * K);
        pf_list_ = b.template take<int32_t>((uint64_t) g_.n_layers * (uint64_t) std::max(1, o_.prefetch));
        d_layer_off_ = b.template take<unsigned long long>((uint64_t) g_.n_layers);
        d_layer_blob_ = b.template take<unsigned long long>((uint64_t) g_.n_layers);
        d_home_ = b.template take<unsigned long long>(n_slots);
        d_land_ = b.template take<unsigned long long>((uint64_t) g_.n_layers * (uint64_t) std::max(1, o_.land_per_layer));
        d_mland_ = b.template take<unsigned long long>((uint64_t) g_.n_layers * (uint64_t) miss_stride());
    }
    void set_granule(uint64_t gran) { gran_ = gran; }   // the lazily backed regions' granule; 0: the cache is one allocation
    void bind(cudaStream_t cs, CpuPool* pool) { cs_ = cs; pool_ = pool; }
    void init_lists();    // after the real carve: empty prefetch lists and landing slots, the per-layer offsets
    void setup();         // streams, events, mapped staging, the tier's flags and the prefetch levers
    void init_tables();   // every (layer, expert) at its arena slot (the all-RAM residency)
    void fill_cache();    // the profile's top experts into VRAM slots (+ free and landing slots); a no-op without a profile
    void start();         // after the cache fill and the graphs: the tier's swap-in / promotion switches, the exclusive fill

    // ---- per window ----
    void begin_window();  // a new window generation (the cold table's validity), before the graph launches
    void layer_reached(int64_t l);   // the host saw layer l planned: earlier layers' ring fetches are done, unused speculative reads dropped
    void window_done();   // the window has completed: the GPU's ring fetches are all done, unread speculative reads dropped
    void check_cold_gen();// throws if the GPU gave up waiting for a cold expert the host never landed
    void spec_try(int64_t l, int T, std::vector<uint8_t>& done);   // speculative cold reads for layer l (--disk-spec)
    void release_held();  // the cold experts of the last window the ring still holds
    // The cold experts of layer l (the disk tier, stage S2), read and used in a fixed order (expert_cache.cpp): `todo` holds
    // the distinct cold experts, the first n_gpu for the GPU, the others for the CPU, each in expert order. `overlap` runs
    // once the reads are requested, before any is waited for; compute_batch(sorted ids, slot_of) computes a group of CPU
    // experts (slot_of[e]: the ring slot of e, -1 otherwise); publish_gpu(e, slot) hands a GPU expert to its fetch. Returns
    // the host's wait for the reads, in microseconds.
    double cold_layer(int64_t l, const std::vector<int32_t>& todo, size_t n_gpu, bool keep_ok, const std::function<void()>& overlap,
                      const std::function<void(const std::vector<int32_t>&, const std::vector<int>&)>& compute_batch,
                      const std::function<void(int32_t, int)>& publish_gpu);
    // Between windows, with the last window's routed ids (layer l, row t at trace[l * kMaxRows * k + t * k]) and rows.
    // skipw (may be null): the window's row skip words of every layer (layer l, row t at skipw[l * kMaxRows + t], bit j = rank j
    // skipped); with it the skipped experts are counted (skip_seen_total, skip_swaps_total) and, with skip_land > 0, ordered last.
    void adapt(const int32_t* trace, int rows, const uint32_t* skipw = nullptr);
    void new_request();   // a new conversation (position 0): adapt_policy 2 forgets the routing heat
    void set_adapt(int swaps, float decay, int policy) { o_.adapt_swaps = std::min(swaps, adapt_swaps_max_); o_.adapt_decay = decay; o_.adapt_policy = policy; }
    // Writes what the cache has learned as a v1 profile (CHRP, or STRP unless kurhah_profile) ranking every (layer, expert):
    // the resident experts first, then by usage, then by the starting profile's rank. False when there is no cache.
    bool save_profile(const std::string& path) const;

    // ---- the prompt path ----
    // Lends the cache's last `bytes` (256-byte aligned) to the prompt: the experts stored there leave the cache
    // (their table entries point at the arena again) and the free / landing slots there are set aside. nullptr without a
    // cache. refill_cache() copies those experts back; until then no window may run.
    uint8_t* lend_cache(uint64_t bytes);
    void refill_cache();
    // The same, without waiting: the experts' copies go out on the copy stream once `after` has completed.
    void refill_cache_async(cudaEvent_t after);
    // n physical granules for a peer's lazily backed arrays: the cache's tail, or fresh ones when there is no room there
    std::vector<unsigned long long> take_granules(uint64_t n);
    // Before a device allocation of `bytes` made after the fill (a graph, a library handle, the prompt path's own buffers):
    // when less than bytes + kRoomSlack is free, the cache's tail granules go back to the device (their experts back to the
    // arena: the bits do not change, only where the experts live). Between windows, never while the prompt borrows the
    // cache. False when there is still not enough (a cache of one allocation cannot shrink).
    bool make_room(uint64_t bytes, const char* why);
    static constexpr uint64_t kRoomSlack = 64ull << 20;
    // The window's CUDA graphs: the first one is instantiated twice to measure a graph (graph_bytes()); after the fill, room for one
    // graph is made before its capture (the capture may load kernels too).
    void graph_room(const char* what) { if (filled_) make_room(std::max<uint64_t>(graph_bytes_, 2ull << 20), what); }
    void instantiate(cudaGraphExec_t* exec, cudaGraph_t graph, const char* what);
    uint64_t graph_bytes() const { return graph_bytes_; }
    // Before fill_cache(): the reserve's lines (VramRuntime) from what the window measured: the window graphs and the small
    // graphs (commits, drafter steps) still to come, a cuBLAS handle to come, the prompt path's kernels [EST]; the floor from
    // the card's size.
    void plan_runtime(int windows_later, int small_later, uint64_t blas, uint64_t kernels);
    uint64_t granule() const { return gran_; }
    uint64_t cache_granules() const { return cache_h_.size(); }   // lazy mode: the granules the cache holds now
    uint64_t free_slot_bytes() const { return free_slot_bytes_; } // the free slots (spares, landing) inside the cache
    bool lazy() const { return gran_ != 0; }   // the cache is granules (a K/V shares them)
    void quiesce();   // before the window frees its graphs: the swaps waits are released, the copy stream drains

    // ---- what the window reads ----
    int64_t cache_slots() const { return cache_slots_; }
    uint64_t cache_bytes() const { return cache_bytes_; }
    bool resident(int64_t l, int32_t e) const { return resident_[(size_t) (l * g_.n_expert + e)] != 0; }
    unsigned long long slot_off(int64_t l, int32_t e) const { return off_[(size_t) (l * g_.n_expert + e)]; }   // from the device base
    bool has_cache() const { return cache_ != nullptr; }
    unsigned long long home_off(int64_t l, int32_t e) const;   // an expert's arena offset from the device base (cold: its sentinel)
    const ExpertCacheOptions& options() const { return o_; }

    // device handles of the captured graph (valid after carve; the contents are filled by init_* / fill_cache)
    int32_t* d_res() const { return d_res_; }
    unsigned long long* d_slot_off() const { return d_slot_off_; }
    unsigned long long* d_home() const { return d_home_; }
    unsigned long long* d_land() const { return d_land_; }
    unsigned long long* d_mland() const { return d_mland_; }
    int32_t* pf_list() const { return pf_list_; }
    float* pred_logits() const { return pred_logits_; }
    float* pred_w() const { return pred_w_; }
    int32_t* pred_ids() const { return pred_ids_; }

    // The per-request report of the disk tier and stage S2 (deltas since the last call) to stderr. The window's own
    // counters are handed in: windows run, windows with a cold expert, layers with a cold expert.
    void tier_report(int64_t n_windows, int64_t cold_windows_total, int64_t cold_layers_total);

    // ---- state shared with the window's CPU service (public on purpose; see the contract) ----
    const ExpertArena& arena_;
    DiskTier* tier_ = nullptr;   // the model's disk tier (null: every expert is resident)
    ExpertCacheGeometry g_;
    ExpertCacheOptions o_;
    int dev_id_ = 0;
    int64_t layer_lo_ = 0, layer_hi_ = 0;
    bool owns_layer(int64_t l) const noexcept { return l >= layer_lo_ && l < layer_hi_; }
    int device_id() const noexcept { return dev_id_; }
    cudaStream_t cs_ = nullptr;
    CpuPool* pool_ = nullptr;
    int adapt_swaps_max_ = 0;    // o_.adapt_swaps at construction
    int adapt_protect_ = 2;      // adapt_policy 2: experts routed in the last this many windows are never victims
    uint64_t gran_ = 0;
    // host residency
    std::vector<uint8_t> resident_;
    std::vector<unsigned long long> off_;   // host copy of the slot offsets
    std::vector<float> heat_;               // routing heat per (layer, expert)
    std::vector<float> usage_;              // routing counted since the start, never decayed
    std::vector<int32_t> prior_rank_;       // the starting profile's rank of each (layer, expert)
    std::vector<int64_t> last_;             // per (layer, expert): the last adapt() call that saw it routed
    std::vector<uint8_t> victim_, inflight_;
    // landing logs (mapped): the window's fetch kernel writes the expert (or arena slot) that landed in each slot
    int32_t *h_landlog_ = nullptr, *m_landlog_ = nullptr;
    int32_t *h_mlandlog_ = nullptr, *m_mlandlog_ = nullptr;
    int32_t *h_pred_ = nullptr, *m_pred_ = nullptr;   // predict_stats: the prediction's ids for the host
    // prefetch levers
    bool pf_land_ = false;              // KURHAH_PF_LAND: wait for an in-flight prefetch instead of re-fetching it
    bool pf_early_ = false;             // KURHAH_PF_EARLY: the prefetch forks before the layer's own fetch
    bool pf_abort_ = false;             // KURHAH_PF_ABORT (with pf_abort): a guess the layer's plan does not wait for stops copying
    bool pf_adopt_used_ = false;        // KURHAH_PF_ADOPT_USED (with pf_abort): only the guesses the window routed are adopted
    unsigned long long* d_pfst_ = nullptr;   // the abortable prefetch's counters (kernels.cu LandCtx::st), device memory
    bool pf_counters(unsigned long long out[6]) const;   // false when off; synchronous copy (between windows only)
    unsigned long long* d_pflst_ = nullptr;   // KURHAH_PF_LSTATS: per-layer prefetch counters (kernels.cu LandCtx::lst)
    bool pf_layer_stats(std::vector<unsigned long long>& out) const;   // false when off; synchronous (between windows only)
    int64_t pf_landed_routed = 0, pf_landed_unrouted = 0;        // published guesses not yet resident at adapt(): routed or not
    unsigned *d_pfl_ = nullptr;         // per layer: groups waiting for the prefetch, then its done flags
    int swap_spread_ = 0;               // KURHAH_SWAP_SPREAD: the swaps of layer L go out when the window plans layer L - this
    unsigned *h_prog_ = nullptr, *m_prog_ = nullptr;   // layers planned so far in the running window (mapped)
    // the tier (stage S1 / S2)
    bool promote_on_ = false;   // a cold expert that was read is copied into the RAM arena (--disk-promote)
    bool swapin_on_ = false;    // a cold expert the cache wants is copied into the VRAM from the staging ring (--disk-swapin)
    bool excl_on_ = false;      // --disk-excl: the RAM holds the complement of the VRAM cache
    bool excl_eager_ = false;   // KURHAH_EXCL_EAGER=1
    bool gpu_cold_on_ = false;  // --disk-gpu: a cold expert the CPU share does not take is fetched from the ring by the GPU
    double spec_min_ = 0;       // --disk-spec: predicted weight from which a cold candidate is read ahead (0: off)
    int spec_cap_ = 2;
    bool disk_check_ = std::getenv("KURHAH_DISK_CHECK") != nullptr;   // landed cold experts compared with the file (tests)
    int64_t disk_checked_ = 0;
    ColdEnt* h_cold_tab_ = nullptr; ColdEnt* m_cold_tab_ = nullptr;   // mapped: where a landed cold expert's matrices are, for the GPU
    uint32_t* h_wait_err_ = nullptr; uint32_t* m_wait_err_ = nullptr; // bounded host waits of the kernels: [0] set on a timeout
    uint32_t* h_cold_gen_ = nullptr; uint32_t* m_cold_gen_ = nullptr; // the running window's generation
    uint32_t win_gen_ = 0;
    int32_t *h_spec_ids_ = nullptr, *m_spec_ids_ = nullptr;           // the predictor's candidates per layer, published for the host
    float *h_spec_w_ = nullptr, *m_spec_w_ = nullptr;
    uint32_t *h_spec_flag_ = nullptr, *m_spec_flag_ = nullptr;
    std::unordered_map<size_t, int> held_map_;   // (layer * n_expert + expert) of the cold experts the last window read -> their ring slot
    std::unordered_map<size_t, int> spec_map_;   // (layer * n_expert + expert) -> ring slot of a speculative read of this window
    struct GpuLive { int64_t layer; size_t idx; int slot; bool keep_ok; };
    std::vector<GpuLive> gpu_live_;              // ring slots the GPU fetches from, promoted to held_map_ or released once past
    ExpertCache* peer_ec_ = nullptr;             // dual-GPU shared-ring peer (for balanced held_map_ cap & emergency release)
    bool can_hold() const;
    // counters
    int64_t cold_swapins_total = 0;   // cold experts swapped into the VRAM
    int64_t cold_promoted_total = 0;  // cold experts promoted into the RAM
    int64_t evict_d2h_total = 0;      // VRAM victims with no RAM copy copied back into the RAM (S2)
    int64_t demoted_total = 0;        // ... that found no RAM slot and went cold
    int64_t adopt_skipped_ = 0;       // exclusive tier: landings left unadopted because no spare could take the victim's copy back
    const bool excl_skip_ = [] { const char* v = std::getenv("KURHAH_EXCL_SKIP"); return !v || std::atoi(v) != 0; }();
    int64_t rt_free_ = 0, rt_dup_ = 0, rt_cool_ = 0;   // ram_target: a free slot, a VRAM duplicate's slot, a cool RAM expert's (it goes cold)
    int64_t gpu_cold_total = 0;       // distinct cold experts a layer's GPU fetched from the ring
    int64_t spec_issued_total = 0, spec_hit_total = 0, spec_wasted_total = 0;
    int64_t excl_filled_total = 0;    // cold experts read into the RAM slots of VRAM duplicates at the start
    int64_t adopted_total = 0;
    int64_t swaps_total = 0;
    int64_t swap_nospare_total = 0;   // swaps wanted but not issued: no free (spare) slot left in the expert's layer
    int64_t skip_seen_total = 0;      // adapt() with skip words: distinct (layer, expert) a window skipped, summed over windows
    int64_t skip_swaps_total = 0;     // ... of which a swap copied in at that adapt()
    uint64_t swap_bytes_last = 0;     // the last adapt(): bytes of the swaps it sent over PCIe
    // prediction quality: routed entries of layers 1.. found in the previous layer's prediction, all and missed ones
    int64_t pred_cand = 0, pred_cand_used = 0, pred_layers = 0, pred_hit = 0, pred_all = 0, pred_miss_hit = 0, pred_miss_all = 0;

private:
    struct Pending { size_t in, out; unsigned long long slot; int ring = -1; int32_t ram_dst = -1; bool landed = false; };   // ring: a cold expert's staging-ring slot (the copy's source); landed: its bytes are in the slot already (fetched by the window)
    struct Evict { size_t v; int32_t ram_slot; unsigned long long vram_slot; };   // an adoption's victim copied back (D2H) before it leaves the VRAM
    void publish_pending();   // the swaps issued by the last adapt() land and are published (adapt()'s first step)
    void unborrow();          // the spare slots lent to the misses' landing go back to the free pool
public:
    // the miss landing slots per layer: land_misses, and with miss_spare the spare slots after them
    int64_t miss_stride() const { return std::max(1, o_.land_misses) + (o_.miss_spare ? o_.spare_per_layer : 0); }
private:
    bool finish_refill(bool wait);   // the async refill landed: the host's residency follows (false: not yet)
    void refill_cold_lent();         // S2 exclusive RAM: stream VRAM-only lent experts back from DiskTier into their exact slots
    std::vector<unsigned long long> shrink_cache(uint64_t n_gran);   // evict + unmap the tail; returns the handles
    void promote_held();        // adapt(): the held cold experts hotter than the coolest warm one of their layer take its slot
    void promote_held_excl();
    void excl_fill();           // after the cache fill: the RAM slots of VRAM-resident experts take the best cold experts
    int32_t ram_target(int64_t l, size_t incoming);   // an arena slot for an expert leaving the VRAM; -1: none
    void table_write(const std::vector<size_t>& idx, unsigned long long* table = nullptr);   // table (default d_slot_off_)[i] = off_[i], one launch on cs_ (no wait)
    void table_write_home(const std::vector<size_t>& idx);   // d_home_[i] = home_off(i)
    void flush_homes();         // d_home_ and the device table follow the arena's changes
    void mapped(size_t bytes, void** h, void** d);

    std::vector<std::pair<size_t, unsigned long long>> lent_;       // (layer * n_expert + expert, its slot) while lent
    std::vector<std::pair<size_t, unsigned long long>> lent_cold_;  // S2 VRAM-only experts in lent tail, restored from disk after prefill
    std::vector<std::vector<unsigned long long>> lent_spares_;
    struct PinnedFree { void operator()(uint8_t* p) const { cudaFreeHost(p); } };
    std::unique_ptr<uint8_t, PinnedFree> kept_buf_;                       // cold experts that sat in the lent VRAM, saved in host memory for the prompt
    std::unordered_map<size_t, const uint8_t*> kept_src_;       // their refill source (lent_ lists them too); empty when nothing was kept
    std::vector<unsigned long long> lent_land_, lent_mland_;
    bool lending_ = false;
    bool refill_pending_ = false;
    cudaEvent_t refill_done_ = nullptr;
    uint32_t *h_ref_idx_ = nullptr, *m_ref_idx_ = nullptr;
    unsigned long long *h_ref_val_ = nullptr, *m_ref_val_ = nullptr;
    size_t ref_cap_ = 0;

    void* cache_va_ = nullptr;
    uint64_t cache_va_bytes_ = 0;   // the cache as granules too (lazy mode): handles in address order
    std::vector<unsigned long long> cache_h_;
    void* cache_ = nullptr;
    int64_t cache_slots_ = 0;
    uint64_t cache_bytes_ = 0;
    uint64_t free_slot_bytes_ = 0;
    uint64_t graph_bytes_ = 0;   // [MES] one graph instantiation of the window (the first graph instantiated again)
    bool graph_measured_ = false;
    bool filled_ = false;        // fill_cache() ran: later allocations make room first
    // residency (device)
    int32_t* d_res_ = nullptr;
    unsigned long long* d_slot_off_ = nullptr;
    unsigned long long* d_home_ = nullptr;   // per (layer, expert): its offset in the arena (a cold expert: its sentinel)
    unsigned long long *d_layer_off_ = nullptr, *d_layer_blob_ = nullptr;   // per layer: arena offset, blob bytes
    float *pred_logits_ = nullptr, *pred_w_ = nullptr;
    int32_t *pred_ids_ = nullptr;
    int32_t* pf_list_ = nullptr;
    unsigned long long* d_land_ = nullptr;
    unsigned long long* d_mland_ = nullptr;
    // copies
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copy_done_ = nullptr;
    cudaStream_t evict_ = nullptr;
    cudaEvent_t evict_done_ = nullptr;
    bool evict_used_ = false;
    std::vector<Pending> pending_;                        // copies issued, published at the next adapt()
    std::vector<std::vector<unsigned long long>> spares_;  // free slots per layer (offsets from the arena alias)
    std::vector<unsigned long long> land_;   // n_layers x land_per_layer offsets (~0: none)
    std::vector<unsigned long long> mland_;  // n_layers x land_misses: where the GPU's missed experts land
    int64_t tick_ = 0;
    // exclusive tier
    std::vector<std::vector<int32_t>> free_ram_;    // per layer: arena slots holding no expert (the copies back from the VRAM go there)
    std::vector<Evict> evicts_;
    std::vector<size_t> slot_dirty_;                // experts whose device table entry (off_) changed outside the usual paths
    std::vector<size_t> home_dirty_;                // experts whose arena slot changed: d_home_ follows
    std::vector<int64_t> cold_seen_;                // adapt tick of the last cold read of each expert (promotion by second chance)
    bool logs_converted_ = false;
    // mapped staging of the table writes: between windows (table_write) and the swaps' publications (copy stream)
    uint32_t *h_sc_idx_ = nullptr, *m_sc_idx_ = nullptr, *h_pub_idx_ = nullptr, *m_pub_idx_ = nullptr;
    unsigned long long *h_sc_val_ = nullptr, *m_sc_val_ = nullptr, *h_pub_val_ = nullptr, *m_pub_val_ = nullptr;
    // report marks
    DiskTier::Stats tier_mark_{};
    int64_t s2_mark_[8] = {};
    size_t tier_lat_mark_ = 0, tier_wait_mark_ = 0;
    int64_t tier_win_mark_ = 0, tier_cwin_mark_ = 0, tier_clay_mark_ = 0;
    std::vector<void*> host_allocs_;
};

}  // namespace kurhah
