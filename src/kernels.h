// Kurhah's own CUDA kernels (the numerical kernels are Strata's, in third_party/strata).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace kurhah {

// A cold expert (on the disk, no arena slot) has this address plus its (layer * n_expert + expert) as its "pointer" in the
// residency table (arena.h: ExpertArena::kColdBase, asserted equal in window.cpp): above any arena or VRAM address.
// plan_split sends such an expert to the CPU's list whatever the CPU share; no other kernel dereferences it.
constexpr unsigned long long kColdAddress = 0xFFFFFFFF00000000ull;

// The routed experts of a layer whose blob is still in the page-locked arena (its plan pointer lies in [lo, hi)) are
// copied into `staging` (group g at staging + g * slot_bytes) by many blocks with 16-byte loads, then the plan's
// pointer is rewritten to the copy: the grouped expert kernel then reads only VRAM. `plan` is resident_plan's layout
// (counts | ... | ptr at ptr_off), groups beyond counts[0] are skipped. Bytes are copied, never changed.
// Landing: groups g < n_land whose land[g] is a free VRAM slot of the layer (offset from `base`, ~0 when none) are
// copied there instead of staging, and land_log[g] records the expert (from layer_lo, the layer's first arena blob):
// the cache can then adopt it without copying it again. land may be null (staging only).
void stage_misses(int32_t* plan, int64_t ptr_off, int64_t cap_groups, const uint8_t* lo, const uint8_t* hi,
                  uint8_t* staging, uint64_t blob_bytes, uint64_t slot_bytes, cudaStream_t stream,
                  const unsigned long long* land = nullptr, int n_land = 0, const uint8_t* base = nullptr,
                  const uint8_t* layer_lo = nullptr, int32_t* land_log = nullptr,
                  int64_t wait_layer = -1,   // >= 0 with land_init: also wait for that layer's prefetch to have landed
                  uint64_t cold_gate_bytes = 0, uint64_t cold_up_bytes = 0,   // > 0 (cold_init): the groups of cold experts are copied from the staging ring too
                  const int32_t* half = nullptr, int part = 0);   // half (miss_split_prep): copy / rebase only the groups of part 0 ([0, h)) or part 1 ([h, n))

// KURHAH_DS_MISS_SPLIT (DsWindow): the missed plan in two halves; see kernels.cu
void miss_split_prep(const int32_t* plan, int32_t* half, cudaStream_t stream);
void miss_split_build(const int32_t* plan, int64_t ptr_off, int64_t capx, int32_t* planb, cudaStream_t stream);

// stage_misses' copy loop with 8 independent loads in flight per thread (same bytes, same places) when KURHAH_FETCH_ILP is
// unset: the default the process sets here (DsWindow: on; Window / GLM keep the one-load loop).
void fetch_ilp_default(bool on);
bool pf_stats_enabled();   // KURHAH_PF_STATS armed (pf_stats_init): stage_misses then also stamps every layer's fetch

// S2, the GPU reads cold experts from the disk tier's staging ring. cold_init() arms it: plan_split then treats a cold
// expert as a missed one (the CPU share and the balanced rule see it like any RAM miss), and stage_misses copies its group
// from the ring once the host has landed it: tab[layer * n_expert + expert] holds the three matrices' device addresses and
// the window's generation (*gen) once all three have been read. Only bytes move.
struct ColdEnt {
    const uint8_t* p[3];   // gate, up, down in the ring (device alias)
    uint32_t gen, pad;     // the window generation the entry is valid for
};
void cold_init(const ColdEnt* tab, const uint32_t* gen, bool gpu_reads_cold);
// Prediction for speculative reads: n ids and weights to mapped host memory, then *flag = *gen (after a system fence).
void pred_publish(const int32_t* ids, const float* w, int n, int32_t* out_ids, float* out_w, uint32_t* flag,
                  const uint32_t* gen, cudaStream_t stream);

}  // namespace kurhah

namespace kurhah {

// Which missed experts the CPU computes: a fixed share of (layer, expert) pairs picked by a hash, the same rule on
// the device and the host so neither waits for the other's decision, and independent of the window's other rows.
// hash_stride: the (layer, expert) key is layer * hash_stride + expert. Fixed rule for both models: 512 (Qwen has 512
// experts, GLM 288 < 512, so keys never collide and a row's choice never depends on the other rows).
__host__ __device__ inline bool cpu_pick(int64_t layer, int32_t expert, int share256, int64_t hash_stride = 512) {
    const uint32_t h = (uint32_t) (layer * hash_stride + expert) * 2654435761u;
    return (int) ((h >> 16) & 255u) < share256;
}

// Removes from a layer's device plan the groups the CPU computes (blob still in the arena and cpu_pick), in place,
// and lists their entries (cpu_list[0] = count, then entry indices). layer_lo = the layer's first blob in the arena.
// by_count: instead of the hash, the first round(n * share) of the layer's n missed experts taken by expert id go to
// the CPU (a balanced split every layer; it depends on the window's rows, like Strata's PCIe share).
void split_cpu(int32_t* plan, int64_t ptr_off, int64_t capx, const uint8_t* lo, const uint8_t* hi,
               const uint8_t* layer_lo, uint64_t blob_bytes, int64_t layer, int share256, int32_t* cpu_list,
               cudaStream_t stream, bool by_count = false);
// The host's side of the by-count rule: how many of n missed experts the CPU takes.
__host__ __device__ inline int cpu_count(int n_missed, int share256) { return (n_missed * share256 + 128) >> 8; }
// After the host raised `flag` to at least `value`: parts[entry] = rows[entry] for every entry of cpu_list.
void copy_cpu_rows(const uint32_t* flag, uint32_t value, const int32_t* cpu_list, const float* rows, float* parts,
                   int64_t n_embd, int64_t cap, cudaStream_t stream);

// Moves the groups whose blob is still in the arena ([lo, hi)) out of `plan` into `plan2` (same layout, entries
// rebased from 0), leaving `plan` with the VRAM groups only. Both plans then go to the grouped expert kernel separately.
void split_misses(int32_t* plan, int32_t* plan2, int64_t ptr_off, int64_t capx, const uint8_t* lo, const uint8_t* hi,
                  cudaStream_t stream);

// n int32 from device memory into mapped host memory, as a kernel (a graph memcpy node to the host costs ~10 us more).
void copy_ids_to_mapped(const int32_t* src, int32_t* mapped_dst, int n, cudaStream_t stream);

// split_cpu (hash rule; share256 0 = no CPU share) and split_misses in one launch.
void split_plan(int32_t* plan, int32_t* plan2, int64_t ptr_off, int64_t capx, const uint8_t* lo, const uint8_t* hi,
                const uint8_t* layer_lo, uint64_t blob_bytes, int64_t layer, int share256, int32_t* cpu_list,
                cudaStream_t stream, unsigned int* stats = nullptr);   // stats: += {missed entries, entries}

// Strata's resident_plan followed by split_plan, in one launch: from the routed ids (n entries, k per row) and the
// residency table (res_layer: the layer's slots; slot_off from cache_base), the resident plan, the missed plan and the
// CPU's list (split_plan's rules), and the ids copied to `trace` (mapped, may be null). plan_err as resident_plan's.
void plan_split(const int32_t* ids, int n, int k, const int32_t* res_layer, const uint8_t* cache_base,
                const unsigned long long* slot_off, int32_t* plan, int32_t* plan2, int64_t capx, const uint8_t* lo,
                const uint8_t* hi, const uint8_t* layer_lo, uint64_t blob_bytes, int64_t layer, int share256,
                int32_t* cpu_list, unsigned int* stats, int32_t* trace, uint32_t* plan_err, cudaStream_t stream,
                int count_rule = 0,    // > 0: of n missed experts, all to the CPU up to 2, else n * count_rule / 100
                const int* tail_rank = nullptr,   // *tail_rank > 0 when the kernel runs: tail skip (changes the output),
                                                  // its entries in skip_mask (a bit per row)
                uint32_t* skip_mask = nullptr,
                const int* kc_table = nullptr,    // with count_rule: of n < 32 missed experts, kc_table[n] to the CPU
                int32_t* nc_dev = nullptr,        // the layer's CPU count (cpu_list[0]) also in device memory ...
                int32_t* nc_host = nullptr,       // ... and in a per-layer word of mapped host memory (written before the doorbell)
                uint8_t* tcls = nullptr,          // the routing trace's class byte of every entry (device, n bytes), or null
                const float* ms_w = nullptr,      // miss skip (DeepSeek, opt-in): the entries' router weights (device, n floats),
                const float* ms_norm = nullptr,   // this layer's output norm estimates (device, one per expert id; < 0: never skipped),
                const float* ms_tau = nullptr,    // and the layer's threshold (device float; 0: off). Null: no miss skip.
                float ms_cap = 0.f,               // miss skip v2 (ms_v2 != 0): the row's cap on the skipped share of its scores
                int ms_v2 = 0,                    // (kernels.cu plan_split_kernel); candidates only in layers >= ms_layer_min
                int ms_layer_min = 6,
                // CUDA graph conditional handles (0: none): the plan sets each to 1 when the missed plan (plan2) has groups,
                // 0 otherwise, so the fetch branch and the missed plan's kernels of a recorded window can be skipped
                unsigned long long cond_a = 0, unsigned long long cond_b = 0,
                uint32_t* skip_log = nullptr);    // mapped host words: the row skip words again, for the host (miss_skip_land)

// Prefetch: of a layer's predicted routing (ids/w, n entries), the S best experts whose table offset (slot_off: the
// layer's entries, from `base`) is still in the arena [0, arena_bytes) are copied from layer_lo into the layer's
// landing slots `land`, then the table points at the copies and land_log[k] names slot k's expert. Only bytes move:
// the routing that runs is the real one, a wrong guess costs a copy. `list` is S ints of device scratch.
void prefetch_experts(const int32_t* ids, const float* w, int n, unsigned long long* slot_off, uint64_t arena_bytes,
                      const unsigned long long* land, int S, const uint8_t* base,
                      uint64_t blob_bytes, int32_t* list, int32_t* land_log, cudaStream_t stream);
// The same in two parts: the pick (which guesses of the next layer are copied; it reads only the prediction and the
// table) may run on the prediction's stream, and the copies follow on the prefetch stream once the pick is recorded.
void prefetch_pick(const int32_t* ids, const float* w, int n, unsigned long long* slot_off, uint64_t arena_bytes,
                   const unsigned long long* land, int S, int32_t* list, cudaStream_t stream);
// table: the copies that land are published in the device table (slot_off) by the copy itself. false: they are logged and
// flagged only, the table changes between windows (the host adopts them): what the plan of the window reads then does not
// depend on when the copies land (the exact path, Window and DsWindow).
void prefetch_copy(unsigned long long* slot_off, uint64_t arena_bytes, const unsigned long long* land, int S, const uint8_t* base,
                   uint64_t blob_bytes, int32_t* list, int32_t* land_log, cudaStream_t stream, bool table);

// After a window: the entries of slot_off (all layers) that the prefetch lists (n_layers x S, -1 empty) pointed at
// their landing slot go back to the arena (home[l * n_expert + e], the expert's offset from the same base).
void prefetch_revert(const int32_t* lists, int S, int n_layers, int n_expert, unsigned long long* slot_off,
                     const unsigned long long* land, const unsigned long long* home, cudaStream_t stream);

// KURHAH_PF_LAND: plan_split sends an expert whose prefetch is picked but not published to the layer's missed plan,
// pointed at its landing slot, and stage_misses (wait_layer) holds the fetch branch until the copies have landed.
// pf2_min: the rank >= 1 candidates are only copied when their predicted weight is at least this.
// planned / wanted (both or neither, n_layers words each): the abortable prefetch (LandCtx in kernels.cu).
void land_init(const int32_t* list, const unsigned long long* land, int S, unsigned* n_infl, unsigned* done, float pf2_min,
               unsigned* planned = nullptr, unsigned* wanted = nullptr, unsigned long long* st = nullptr,
               float pf_min = 0.f,                       // KURHAH_PF_MIN: every rank is copied only from this predicted weight
               unsigned long long* lst = nullptr,        // KURHAH_PF_LSTATS: per-layer counters (pf_lstats_words() u64 words, zeroed)
               unsigned* busy = nullptr);                // KURHAH_PF_ARB: one zeroed device word (miss-first, needs planned / wanted)
int pf_lstats_words();   // the size of land_init's lst buffer (u64 words); layout in kernels.cu (LandCtx::lst)
// KURHAH_SWAP_SPREAD: plan_split stores the layers it has planned in *prog (mapped host memory); swap_wait holds a
// stream until that reaches `target`.
void prog_init(unsigned* prog);
// The device-side lever contexts (g_land, g_cold, g_prog) back to off: every ExpertCache::setup starts from here, so a process
// that builds a second window with other prefetch / tier settings (kurhah-q35-check --configs) does not inherit the first's.
void lever_contexts_reset();
// Bounded host waits of copy_cpu_rows / combine_cpu / rebase: err = mapped device-visible words ([0] set to 1 on a timeout, [1] which
// wait, [2] the value waited for), limit_ns = the bound (0: 10 s). The host checks err after each window (ExpertCache::check_cold_gen).
void wait_init(uint32_t* err, unsigned long long limit_ns);
void swap_wait(unsigned* prog, unsigned target, cudaStream_t stream);

// KURHAH_PF_STATS (measurement only): device counters on the prefetch's landing; layout in kernels.cu.
void pf_stats_init(unsigned long long* st, unsigned long long* stamp, const unsigned long long* land, int32_t* list,
                   const int32_t* trace, int S, int K);
void pf_stats_end(int n, cudaStream_t stream);

// KURHAH_PF_DUMP (measurement only, needs KURHAH_PF_STATS): one record per prefetch candidate of a layer-window (every
// non-resident expert the predictor listed, first pass and second pass), with whether the layer finally routed it.
struct PfDumpRec {
    uint32_t win;
    int16_t e;
    uint8_t layer, n;                 // n: rows of the window
    float w1max, w1sum;               // first pass (router l+1 on layer l's input): max / sum of the predicted weights
    uint8_t n1, r1, p1, in1;          // rows predicting it, best rank in a row, pick rank (255: not picked), listed
    float w2max, w2sum;               // second pass (after the partial sum)
    uint8_t n2, r2, in2, routed;      // ..., routed by the layer
    uint8_t nreal, h8, h32, age;      // rows that routed it, routed in the last 8 / 32 windows, windows since last routed (32: none)
};
void pf_dump_init(void* c1, void* c2, int* n1, int* n2, PfDumpRec* rec, unsigned* nrec, unsigned cap, unsigned* hist,
                  int n_expert, int n_layers);
// second pass: candidates of `layer` from ids/w (n rows of K), non-resident only
void pf_spec_collect(const int32_t* ids, const float* w, int n, const unsigned long long* slot_off, uint64_t arena_bytes,
                     int layer, cudaStream_t stream);
// out[t] = shared[t] + sum over the resident plan's parts, weighted (the others are not computed yet)
void pf_spec_partial(const float* parts, const float* w, const int32_t* plan, int64_t capx, const float* shared,
                     float* out, int n, int64_t K, int64_t N, cudaStream_t stream);

// table[idx[i]] = val[i] for i < n, one launch (idx / val may be mapped host memory, read when the kernel runs).
void scatter_u64(unsigned long long* table, const uint32_t* idx, const unsigned long long* val, int n,
                 cudaStream_t stream);

// copy_cpu_rows then Strata's native_moe_combine(_multi) for k = 10 with a shared expert, in one launch and with the
// same arithmetic: out[t] = sum over the 10 routed parts (the CPU's read from `rows`) weighted, + shared[t].
// k = 8 (GLM) runs the same kernel with 8 parts per token (first product rounded, one fmaf per further expert, + shared);
// llama.cpp's own order for GLM (rounded products, plain adds) is kurhah::glm::glm_moe_combine (glm_experts.h).
void combine_cpu(const uint32_t* flag, uint32_t value, const int32_t* cpu_list, const float* rows, const float* parts,
                 const float* weights, const float* shared, float* output, int64_t n_embd, int n_tok,
                 cudaStream_t stream, const uint32_t* skip_mask = nullptr,   // skip_mask: zero parts (tail skip)
                 int k = 10);

// *p = v on the stream (one 8-byte store, ordered after the stream's earlier work).
void set_u64(unsigned long long* p, unsigned long long v, cudaStream_t stream);

}  // namespace kurhah
