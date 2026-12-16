#include "kernels.h"
#include "wait_bound.cuh"

#include <climits>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace kurhah {

namespace {
// ---- KURHAH_PF_STATS: counters on the prefetch's landing (measurement only, off by default: g_pf.st == nullptr) ----
// Layout of the device buffer `st` (unsigned long long words), see pf_stats_report() in window.cpp.
struct PfCtx {
    unsigned long long* st;     // counters
    unsigned long long* stamp;  // [3][64] globaltimer of {pick, publish, plan} per layer, 0 = not yet in this window
    const unsigned long long* land;   // n_layers x S landing offsets
    int32_t* list;              // n_layers x S prefetch lists
    const int32_t* trace;       // mapped: the last window's routed ids, layer l row t at [l * 8 * K + t * K]
    int S, K;
    float* wl;                  // n_layers x S predicted weights of the candidates
};
__device__ PfCtx g_pf;
// KURHAH_PF_LAND: a prefetch that is still in flight when the layer plans is waited for instead of re-fetched.
struct LandCtx {
    int on;
    const int32_t* list;                // n_layers x S, the layer's prefetch candidates (-1: none), cleared at the window's end
    const unsigned long long* land;     // n_layers x S landing offsets
    int S;
    unsigned* n_infl;                   // per layer: groups the plan sent to wait for the prefetch
    unsigned* done;                     // per layer: 1 once the prefetch's copies have landed, cleared at the window's end
    float pf2_min;                      // rank >= 1 candidates are copied only when their predicted weight is at least this
    // KURHAH_PF_ABORT (DsWindow): once the layer has planned (planned[l] = 1), the copy of a guess the plan does not wait for
    // (bit k of wanted[l] clear) stops where it is and is never published: a wrong guess costs only the link time before
    // the layer's router, when the link would otherwise idle. Both cleared at the window's end. 0: never (Window, GLM).
    int abortable;
    unsigned* planned;                  // per layer
    unsigned* wanted;                   // per layer: bit k = the plan waits for landing slot k
    // counters (mapped host memory, may be null), cumulative: [0] guesses picked, [1] published (complete), [2] not
    // published (stopped), [3] bytes the stopped copies had moved, [4] guesses a plan waited for in flight, [5] picks
    // skipped (the layer had planned already)
    unsigned long long* st;
    int test_wait;                      // KURHAH_PF_TEST=1 (checks only): every copy waits for its layer's plan first, so each
                                        // guess is either stopped or waited for in flight (the abort paths always run)
    float pf_min;                       // KURHAH_PF_MIN: every candidate (rank 0 too) is copied only when its predicted weight is at least this
    // KURHAH_PF_LSTATS=1 (measurement only, null otherwise): per-layer counters of the prefetch, device memory, cumulative.
    // Layout (u64 words): [64 layers][8] picks, wanted (routed at the plan), bytes moved, bytes moved for unwanted guesses,
    // copies stopped before their end; [PFL_BIN] [2 ranks][16 weight bins][2] picks, wanted; [PFL_MV] [64 x 32] bytes
    // moved by each slot this window; [PFL_WB] [64] the plan's wanted bits (with or without the abort); then
    // [64 x 32] floats: the picked weight of each slot.
    unsigned long long* lst;
    // KURHAH_PF_ARB=1 (miss-first link arbitration): *busy = layer + 1 while that layer's synchronous misses are being
    // copied (plan_split raises it when the layer has a missed group to fetch, the fetch branch's rebase lowers it once the
    // copies have landed); meanwhile the prefetch copies of the later layers wait, so the misses get the whole link.
    // Only the timing of the copies changes, never their bytes. 0 / null: off.
    int arb;
    unsigned* busy;
};
constexpr int PFL_BIN = 512, PFL_MV = 576, PFL_WB = 576 + 64 * 32, PFL_PW = PFL_WB + 64, PFL_WORDS = PFL_PW + 64 * 32 / 2;
__device__ __forceinline__ int pfl_bin(float w) {   // weight bins: edges 0.02 0.04 0.06 0.08 0.10 0.13 0.16 0.20 0.25 0.30 0.40 0.50 0.70 1.0 1.5
    const float e[15] = {0.02f, 0.04f, 0.06f, 0.08f, 0.10f, 0.13f, 0.16f, 0.20f, 0.25f, 0.30f, 0.40f, 0.50f, 0.70f, 1.0f, 1.5f};
    int b = 0;
    while (b < 15 && w >= e[b]) ++b;
    return b;
}
__device__ LandCtx g_land;
// KURHAH_SWAP_SPREAD: the window's progress (layers planned so far) in mapped host memory, for the swaps' stream to follow
__device__ volatile unsigned* g_prog;
constexpr int PF_CLS = 0;          // [64][8]: per layer, per class (0 A resident, 1-2 B landed by rank, 3-4 C in flight by rank, 5 D no pick yet, 6 D not predicted)
constexpr int PF_LEAD = 512;       // [8] histogram of lead (plan - publish) in us, edges 10 25 50 100 200 400 800 inf
constexpr int PF_LATE = 520;       // [8] histogram of lateness (publish - plan)
constexpr int PF_DUR = 528;        // [8] histogram of pick -> publish
constexpr int PF_SCAL = 536;       // [0] lead sum us [1] lead n [2] late sum [3] late n [4] dur sum [5] dur n [6] pick-after-plan n
                                   // [7] pick delay sum (plan(l) -> pick(l+1)) [8] its n
constexpr int PF_PERIOD = 560;     // [64] sum of plan(l+1) - plan(l) in us ; PF_PERIODN [64] count
constexpr int PF_PERIODN = 624;
constexpr int PF_DURL = 688;       // [64] per-layer pick->publish sum, PF_DURLN [64] count
constexpr int PF_DURLN = 752;
constexpr int PF_FETCH = 816;      // [16][2]: fetches of g groups: count, sum us (kernel launch to rebase end)
constexpr int PF_ISSUED = 848;     // [2] candidates issued by rank, PF_ROUTED [2] of them routed (window end)
constexpr int PF_ROUTED = 850;
constexpr int PF_WINDOWS = 852;
constexpr int PF_T0 = 853;         // fetch start stamp
constexpr int PF_WBIN = 896;       // [2 ranks][8 weight bins][issued, routed]
constexpr int PF_WORDS = 928;
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ int pf_bucket(unsigned long long us) {
    return us < 10 ? 0 : us < 25 ? 1 : us < 50 ? 2 : us < 100 ? 3 : us < 200 ? 4 : us < 400 ? 5 : us < 800 ? 6 : 7;
}
__device__ __forceinline__ void pf_add(int at, unsigned long long v) { atomicAdd(&g_pf.st[at], v); }
__device__ int pf_state_missed(int64_t layer, int32_t eid) {   // 3 + k: in flight as candidate k; 5: no pick yet; 6: not predicted
    int c = g_pf.stamp[layer] == 0 ? 5 : 6;
    for (int k = 0; k < g_pf.S; ++k) if (g_pf.list[layer * g_pf.S + k] == eid) c = 3 + k;
    return c;
}
struct DumpCand { int e; float wmax, wsum; unsigned char nrows, minrank, pick, pad; };
struct DumpCtx {
    DumpCand *c1, *c2;      // [64][80] candidates of the two passes per layer
    int *n1, *n2;           // [64] their counts
    PfDumpRec* rec;         // mapped host memory
    unsigned* nrec;
    unsigned cap;
    unsigned* hist;         // [n_layers][n_expert] routed bits of the last 32 windows
    int ne;
};
__device__ DumpCtx g_dump;
// the distinct non-resident experts of ids/w (n entries, K per row) with their max / sum weight, rows, best rank
__device__ int dump_collect(const int32_t* ids, const float* w, int n, int K, const unsigned long long* slot_off,
                            uint64_t arena_bytes, DumpCand* out) {
    int nc = 0;
    for (int i = 0; i < n && i < 80; ++i) {
        const int32_t e = ids[i];
        if (slot_off[e] >= arena_bytes) continue;
        int j = 0;
        while (j < nc && out[j].e != e) ++j;
        const int rk = i % K;
        if (j == nc) { out[nc] = DumpCand{e, w[i], w[i], 1, (unsigned char) rk, 255, 0}; ++nc; }
        else { out[j].wmax = fmaxf(out[j].wmax, w[i]); out[j].wsum += w[i]; ++out[j].nrows; out[j].minrank = min((int) out[j].minrank, rk); }
    }
    return nc;
}
// S2: the GPU reads cold experts from the staging ring (kernels.h: cold_init)
struct ColdCtx {
    int gpu;
    const ColdEnt* tab;
    const volatile uint32_t* gen;
};
__device__ ColdCtx g_cold;
constexpr int kSlices = 16;   // blocks per blob: a mapped read needs many requests in flight to fill the link

// where group g's copy goes: the layer's landing slot g when there is one, else its staging slot
__device__ inline uint8_t* stage_dst(int g, const unsigned long long* land, int n_land, const uint8_t* base,
                                     uint8_t* staging, uint64_t slot_bytes) {
    if (land && g < n_land && land[g] != ~0ull) return (uint8_t*) ((uintptr_t) base + land[g]);
    return staging + (uint64_t) g * slot_bytes;
}

template <bool ILP>
__global__ void fetch_kernel(const int32_t* __restrict__ plan, const unsigned long long* __restrict__ ptr,
                             const uint8_t* lo, const uint8_t* hi, uint8_t* staging, uint64_t blob_bytes,
                             uint64_t slot_bytes, const unsigned long long* land, int n_land, const uint8_t* base,
                             const int32_t* half, int part) {
    const int g = blockIdx.y;
    if (g >= plan[0]) return;
    if (half && (part == 0 ? g >= half[0] : g < half[0])) return;   // miss split: this launch copies one half of the groups
    const uint8_t* src = (const uint8_t*) ptr[g];
    if (src < lo || src >= hi) return;   // already in VRAM
    const uint64_t n16 = blob_bytes / 16;
    const uint64_t per = (n16 + gridDim.x - 1) / gridDim.x;
    const uint64_t b = blockIdx.x * per, e = min(n16, b + per);
    const int4* s = (const int4*) src;
    int4* d = (int4*) stage_dst(g, land, n_land, base, staging, slot_bytes);
    if (ILP) {   // KURHAH_FETCH_ILP: 8 independent 16-byte loads in flight per thread (the same bytes, the same places)
        for (uint64_t i0 = b + threadIdx.x; i0 < e; i0 += 8ull * blockDim.x) {
            int4 v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { const uint64_t i = i0 + (uint64_t) j * blockDim.x; if (i < e) v[j] = s[i]; }
#pragma unroll
            for (int j = 0; j < 8; ++j) { const uint64_t i = i0 + (uint64_t) j * blockDim.x; if (i < e) d[i] = v[j]; }
        }
        return;
    }
    for (uint64_t i = b + threadIdx.x; i < e; i += blockDim.x) d[i] = s[i];
}

// A cold expert's group (its plan pointer is the cold address): wait until the host has landed it in the ring, then copy
// its three matrices contiguously into the group's staging slot (the layout a RAM miss has there). Uncached loads: the ring
// slots are reused for other experts.
__global__ void cold_fetch_kernel(const int32_t* __restrict__ plan, const unsigned long long* __restrict__ ptr,
                                  uint8_t* staging, uint64_t blob_bytes, uint64_t slot_bytes, uint64_t gate_bytes,
                                  uint64_t up_bytes) {
    const int g = blockIdx.y;
    if (g >= plan[0]) return;
    const unsigned long long pv = ptr[g];
    if (pv < kColdAddress) return;
    __shared__ const uint8_t* s_p[3];
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        const ColdEnt* ce = g_cold.tab + (pv - kColdAddress);
        const uint32_t want = *g_cold.gen;
        const unsigned long long t0 = gtimer();
        s_ok = 1;
        while (*(const volatile uint32_t*) &ce->gen != want) {
            __nanosleep(100);
            if (gtimer() - t0 > 5000000000ull) {   // the host never landed it: flag the error (the host fails the window) and copy nothing
                ((volatile uint32_t*) g_cold.gen)[2] = (uint32_t) (pv - kColdAddress);
                ((volatile uint32_t*) g_cold.gen)[1] = 1;
                s_ok = 0;
                break;
            }
        }
        __threadfence_system();
        if (s_ok) for (int r = 0; r < 3; ++r) s_p[r] = ((const uint8_t* const volatile*) ce->p)[r];
    }
    __syncthreads();
    if (!s_ok) return;
    const uint64_t n16 = blob_bytes / 16;
    const uint64_t per = (n16 + gridDim.x - 1) / gridDim.x;
    const uint64_t b = blockIdx.x * per, e = min(n16, b + per);
    int4* d = (int4*) (staging + (uint64_t) g * slot_bytes);
    for (uint64_t i = b + threadIdx.x; i < e; i += blockDim.x) {
        const uint64_t byte = i * 16;
        const uint8_t* src = byte < gate_bytes ? s_p[0] + byte : byte < gate_bytes + up_bytes ? s_p[1] + (byte - gate_bytes)
                                                                                                : s_p[2] + (byte - gate_bytes - up_bytes);
        d[i] = __ldcv((const int4*) src);
    }
}

__global__ void pred_publish_kernel(const int32_t* ids, const float* w, int n, int32_t* out_ids, float* out_w,
                                    volatile uint32_t* flag, const volatile uint32_t* gen) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) { out_ids[i] = ids[i]; out_w[i] = w[i]; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *flag = *gen;
}

__global__ void rebase_kernel(const int32_t* __restrict__ plan, unsigned long long* ptr, const uint8_t* lo,
                              const uint8_t* hi, uint8_t* staging, uint64_t slot_bytes, int64_t cap,
                              const unsigned long long* land, int n_land, const uint8_t* base,
                              const uint8_t* layer_lo, uint64_t blob_bytes, int32_t* land_log, int64_t wait_layer,
                              const int32_t* half, int part) {
    // miss-first: the layer's misses have landed (the fetch kernels before this one in the stream), the prefetch may go on
    if (g_land.arb && (!half || part == 1) && wait_layer >= 0 && threadIdx.x == 0 && *(volatile unsigned*) g_land.busy == (unsigned) wait_layer + 1u) {
        __threadfence();
        *(volatile unsigned*) g_land.busy = 0u;
    }
    for (int64_t g = threadIdx.x; g < cap && g < plan[0]; g += blockDim.x) {
        if (half && (part == 0 ? g >= half[0] : g < half[0])) continue;   // miss split: this launch rebases one half
        const uint8_t* src = (const uint8_t*) ptr[g];
        if ((unsigned long long) src >= kColdAddress) {   // a cold expert, copied from the ring into the group's staging slot
            ptr[g] = (unsigned long long) (staging + (uint64_t) g * slot_bytes);
            continue;
        }
        if (src < lo || src >= hi) continue;
        if (land && g < n_land && land[g] != ~0ull) land_log[g] = (int32_t) ((uint64_t) (src - layer_lo) / blob_bytes);
        ptr[g] = (unsigned long long) stage_dst((int) g, land, n_land, base, staging, slot_bytes);
    }
    // groups the plan pointed at their prefetch's landing slot: the copies must have landed before the join
    if (wait_layer >= 0 && g_land.on && threadIdx.x == 0 && *(volatile unsigned*) (g_land.n_infl + wait_layer)) {
        bounded_wait((const volatile uint32_t*) (g_land.done + wait_layer), 0, 3u, true);
        __threadfence();
    }
}
}  // namespace

namespace {
bool g_pf_on = false;
bool g_dump_on = false;
int g_dump_layers = 0;
__global__ void pf_fetch_begin() { g_pf.st[PF_T0] = gtimer(); }
__global__ void pf_fetch_end(const int32_t* plan) {
    const int ng = min(plan[0], 15);
    pf_add(PF_FETCH + 2 * ng, 1);
    pf_add(PF_FETCH + 2 * ng + 1, (gtimer() - g_pf.st[PF_T0]) / 1000);
}
bool pf_stats_on() { return g_pf_on; }
// window end (stats): per layer and rank, the candidates issued and how many of them the layer routed; stamps reset
__global__ void pf_end_kernel(int n) {
    for (int i = threadIdx.x; i < 3 * 64; i += blockDim.x) g_pf.stamp[i] = 0;
    for (int i = threadIdx.x; i < 48 * g_pf.S; i += blockDim.x) {
        const int l = i / g_pf.S, k = i % g_pf.S;
        const int32_t e = g_pf.list[i];
        if (e < 0 || k > 1) continue;
        bool routed = false;
        for (int j = 0; j < n * g_pf.K; ++j) routed |= g_pf.trace[(size_t) l * 8 * g_pf.K + j] == e;
        atomicAdd(&g_pf.st[PF_ISSUED + k], 1ull);
        if (routed) atomicAdd(&g_pf.st[PF_ROUTED + k], 1ull);
        const float wgt = g_pf.wl[i];
        const int bin = wgt < 0.02f ? 0 : wgt < 0.04f ? 1 : wgt < 0.06f ? 2 : wgt < 0.08f ? 3 : wgt < 0.10f ? 4 : wgt < 0.15f ? 5 : wgt < 0.20f ? 6 : 7;
        atomicAdd(&g_pf.st[PF_WBIN + k * 16 + bin * 2], 1ull);
        if (routed) atomicAdd(&g_pf.st[PF_WBIN + k * 16 + bin * 2 + 1], 1ull);
    }
}
}  // namespace

namespace {
__global__ void pf_dump_end_kernel(int n, int n_layers) {
    const int K = g_pf.K, ne = g_dump.ne;
    const unsigned win = (unsigned) g_pf.st[PF_WINDOWS];
    for (int l = 1; l < n_layers; ++l) {
        const int a = g_dump.n1[l], b = g_dump.n2[l];
        for (int idx = threadIdx.x; idx < a + b; idx += blockDim.x) {
            PfDumpRec r;
            memset(&r, 0, sizeof r);
            DumpCand c;
            if (idx < a) {
                c = g_dump.c1[l * 80 + idx];
                r.in1 = 1; r.w1max = c.wmax; r.w1sum = c.wsum; r.n1 = c.nrows; r.r1 = c.minrank; r.p1 = c.pick;
                for (int j = 0; j < b; ++j) {
                    const DumpCand& d = g_dump.c2[l * 80 + j];
                    if (d.e == c.e) { r.in2 = 1; r.w2max = d.wmax; r.w2sum = d.wsum; r.n2 = d.nrows; r.r2 = d.minrank; }
                }
            } else {
                c = g_dump.c2[l * 80 + idx - a];
                bool dup = false;
                for (int j = 0; j < a; ++j) dup |= g_dump.c1[l * 80 + j].e == c.e;
                if (dup) continue;
                r.p1 = 255; r.in2 = 1; r.w2max = c.wmax; r.w2sum = c.wsum; r.n2 = c.nrows; r.r2 = c.minrank;
            }
            int cnt = 0;
            for (int t = 0; t < n; ++t) {
                bool hit = false;
                for (int j = 0; j < K; ++j) hit |= g_pf.trace[(size_t) l * 8 * K + t * K + j] == c.e;
                cnt += hit;
            }
            const unsigned h = g_dump.hist[(size_t) l * ne + c.e];
            r.win = win; r.e = (int16_t) c.e; r.layer = (uint8_t) l; r.n = (uint8_t) n;
            r.routed = cnt > 0; r.nreal = (uint8_t) cnt;
            r.h8 = (uint8_t) __popc(h & 0xffu); r.h32 = (uint8_t) __popc(h);
            r.age = h ? (uint8_t) (__ffs(h) - 1) : 32;
            const unsigned at = atomicAdd(g_dump.nrec, 1u);
            if (at < g_dump.cap) g_dump.rec[at] = r;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < 64; i += blockDim.x) { g_dump.n1[i] = 0; g_dump.n2[i] = 0; }
    for (int i = threadIdx.x; i < n_layers * ne; i += blockDim.x) g_dump.hist[i] <<= 1;
    __syncthreads();
    for (int l = 0; l < n_layers; ++l)
        for (int j = threadIdx.x; j < n * K; j += blockDim.x) {
            const int e = g_pf.trace[(size_t) l * 8 * K + j];
            if (e >= 0 && e < ne) atomicOr(&g_dump.hist[(size_t) l * ne + e], 1u);
        }
}
__global__ void pf_spec_collect_kernel(const int32_t* ids, const float* w, int n, const unsigned long long* slot_off,
                                       uint64_t arena_bytes, int layer) {
    if (threadIdx.x) return;
    g_dump.n2[layer] = dump_collect(ids, w, n, g_pf.K, slot_off, arena_bytes, g_dump.c2 + layer * 80);
}
// shared + the weighted parts of the resident plan's entries (plan layout: see plan_split_kernel)
__global__ void pf_spec_partial_kernel(const float* parts, const float* w, const int32_t* plan, int64_t capx,
                                       const float* shared, float* out, int K, int64_t N) {
    const int t = blockIdx.y;
    __shared__ unsigned mask;
    if (threadIdx.x == 0) mask = 0;
    __syncthreads();
    const int cnt = plan[1];
    const int32_t* dst = plan + 4 + capx + 1;
    for (int h = threadIdx.x; h < cnt; h += blockDim.x) {
        const int r = dst[h];
        if (r / K == t) atomicOr(&mask, 1u << (r % K));
    }
    __syncthreads();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < N; i += (int64_t) gridDim.x * blockDim.x) {
        float s = shared[t * N + i];
        for (int k = 0; k < K; ++k)
            if ((mask >> k) & 1u) s += w[t * K + k] * parts[((int64_t) t * K + k) * N + i];
        out[t * N + i] = s;
    }
}
}  // namespace
void pf_dump_init(void* c1, void* c2, int* n1, int* n2, PfDumpRec* rec, unsigned* nrec, unsigned cap, unsigned* hist,
                  int n_expert, int n_layers) {
    DumpCtx c{(DumpCand*) c1, (DumpCand*) c2, n1, n2, rec, nrec, cap, hist, n_expert};
    cudaMemcpyToSymbol(g_dump, &c, sizeof c);
    g_dump_on = true;
    g_dump_layers = n_layers;
}
void pf_spec_collect(const int32_t* ids, const float* w, int n, const unsigned long long* slot_off, uint64_t arena_bytes,
                     int layer, cudaStream_t stream) {
    pf_spec_collect_kernel<<<1, 1, 0, stream>>>(ids, w, n, slot_off, arena_bytes, layer);
}
void pf_spec_partial(const float* parts, const float* w, const int32_t* plan, int64_t capx, const float* shared,
                     float* out, int n, int64_t K, int64_t N, cudaStream_t stream) {
    pf_spec_partial_kernel<<<dim3(16, (unsigned) n), 256, 0, stream>>>(parts, w, plan, capx, shared, out, (int) K, N);
}

void pf_stats_init(unsigned long long* st, unsigned long long* stamp, const unsigned long long* land, int32_t* list,
                   const int32_t* trace, int S, int K) {
    PfCtx c{st, stamp, land, list, trace, S, K, (float*) (stamp + 192)};
    cudaMemcpyToSymbol(g_pf, &c, sizeof c);
    g_pf_on = true;
}
void pf_stats_end(int n, cudaStream_t stream) {
    if (g_pf_on) pf_end_kernel<<<1, 128, 0, stream>>>(n);
    if (g_pf_on && g_dump_on) pf_dump_end_kernel<<<1, 256, 0, stream>>>(n, g_dump_layers);
}

void cold_init(const ColdEnt* tab, const uint32_t* gen, bool gpu_reads_cold) {
    ColdCtx c{gpu_reads_cold ? 1 : 0, tab, gen};
    cudaMemcpyToSymbol(g_cold, &c, sizeof c);
}

void pred_publish(const int32_t* ids, const float* w, int n, int32_t* out_ids, float* out_w, uint32_t* flag,
                  const uint32_t* gen, cudaStream_t stream) {
    pred_publish_kernel<<<1, 128, 0, stream>>>(ids, w, n, out_ids, out_w, flag, gen);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("pred_publish: ") + cudaGetErrorString(e));
}

namespace {
bool g_fetch_ilp_default = false;
}
void fetch_ilp_default(bool on) { g_fetch_ilp_default = on; }
bool pf_stats_enabled() { return pf_stats_on(); }

void stage_misses(int32_t* plan, int64_t ptr_off, int64_t cap_groups, const uint8_t* lo, const uint8_t* hi,
                  uint8_t* staging, uint64_t blob_bytes, uint64_t slot_bytes, cudaStream_t stream,
                  const unsigned long long* land, int n_land, const uint8_t* base, const uint8_t* layer_lo,
                  int32_t* land_log, int64_t wait_layer, uint64_t cold_gate_bytes, uint64_t cold_up_bytes,
                  const int32_t* half, int part) {
    if (blob_bytes % 16 || slot_bytes % 16) throw std::runtime_error("stage_misses: blobs must be 16-byte multiples");
    auto* ptr = (unsigned long long*) (plan + ptr_off);
    if (pf_stats_on()) pf_fetch_begin<<<1, 1, 0, stream>>>();
    // blocks per blob and the loads in flight: KURHAH_FETCH_SLICES (default 16), KURHAH_FETCH_ILP (default 0); bytes only
    static const unsigned kSlicesRt = [] { const char* v = std::getenv("KURHAH_FETCH_SLICES"); const int x = v ? std::atoi(v) : kSlices; return (unsigned) (x < 1 ? 1 : x > 128 ? 128 : x); }();
    const char* ilp_env = std::getenv("KURHAH_FETCH_ILP");
    const bool kIlp = ilp_env ? std::atoi(ilp_env) != 0 : g_fetch_ilp_default;
    if (kIlp) fetch_kernel<true><<<dim3(kSlicesRt, (unsigned) cap_groups), 256, 0, stream>>>(plan, ptr, lo, hi, staging, blob_bytes, slot_bytes,
                                                                     land, n_land, base, half, part);
    else fetch_kernel<false><<<dim3(kSlicesRt, (unsigned) cap_groups), 256, 0, stream>>>(plan, ptr, lo, hi, staging, blob_bytes, slot_bytes,
                                                                     land, n_land, base, half, part);
    if (cold_gate_bytes)
        cold_fetch_kernel<<<dim3(kSlicesRt, (unsigned) cap_groups), 256, 0, stream>>>(plan, ptr, staging, blob_bytes, slot_bytes,
                                                                                  cold_gate_bytes, cold_up_bytes);
    rebase_kernel<<<1, 128, 0, stream>>>(plan, ptr, lo, hi, staging, slot_bytes, cap_groups, land, n_land, base,
                                         layer_lo, blob_bytes, land_log, wait_layer, half, part);
    if (pf_stats_on()) pf_fetch_end<<<1, 1, 0, stream>>>(plan);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("stage_misses: ") + cudaGetErrorString(e));
}

namespace {
__global__ void split_cpu_kernel(int32_t* pl, int64_t ptr_off, int64_t capx, const uint8_t* lo, const uint8_t* hi,
                                 const uint8_t* layer_lo, uint64_t blob_bytes, int64_t layer, int share256,
                                 int32_t* cpu_list, bool by_count) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int32_t limit = INT32_MAX;   // by_count: experts with an id below `limit` go to the CPU
    if (by_count) {
        const auto* ptr0 = (const unsigned long long*) (pl + ptr_off);
        int32_t ex[128];
        int nm = 0;
        for (int g = 0; g < pl[0] && nm < 128; ++g) {
            const uint8_t* p = (const uint8_t*) ptr0[g];
            if (p >= lo && p < hi) ex[nm++] = (int32_t) ((uint64_t) (p - layer_lo) / blob_bytes);
        }
        for (int i = 1; i < nm; ++i)   // insertion sort, n <= 80
            for (int j = i; j > 0 && ex[j - 1] > ex[j]; --j) { const int32_t t = ex[j]; ex[j] = ex[j - 1]; ex[j - 1] = t; }
        const int m = cpu_count(nm, share256);
        limit = m >= nm ? INT32_MAX : (m == 0 ? -1 : ex[m]);
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    auto* ptr = (unsigned long long*) (pl + ptr_off);
    const int groups = counts[0];
    int ng = 0, pos = 0, nc = 0;
    for (int g = 0; g < groups; ++g) {   // forward compaction: every write index <= its read index
        const int b = start[g], e = start[g + 1];
        const uint8_t* p = (const uint8_t*) ptr[g];
        const bool in_arena = p >= lo && p < hi;
        const int32_t ex = in_arena ? (int32_t) ((uint64_t) (p - layer_lo) / blob_bytes) : -1;
        if (in_arena && (by_count ? ex < limit : cpu_pick(layer, ex, share256))) {
            for (int i = b; i < e; ++i) cpu_list[1 + nc++] = dst[i];
            continue;
        }
        ptr[ng] = ptr[g];
        start[ng] = pos;
        for (int i = b; i < e; ++i, ++pos) { dst[pos] = dst[i]; tok[pos] = tok[i]; }
        ++ng;
    }
    start[ng] = pos;
    counts[0] = ng;
    counts[1] = pos;
    cpu_list[0] = nc;
}

__global__ void copy_cpu_rows_kernel(const volatile uint32_t* flag, uint32_t value, const int32_t* cpu_list,
                                     const float* rows, float* parts, int64_t n_embd) {
    const int n = cpu_list[0];
    if (n == 0) return;   // nothing computed on the CPU in this layer: no need to wait for its flag
    if (threadIdx.x == 0) {
        bounded_wait(flag, value, 1u, false);
        __threadfence_system();
    }
    __syncthreads();
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int64_t ent = cpu_list[1 + i];
        const volatile float* s = rows + ent * n_embd;   // mapped host memory, written by the host this window
        float* d = parts + ent * n_embd;
        for (int64_t j = threadIdx.x; j < n_embd; j += blockDim.x) d[j] = s[j];
    }
}

// copy_cpu_rows + Strata's combine_k10_vec4 (native_moe.cu) in one kernel: wait for the host's flag when the layer
// has CPU entries, then each output column is the combine's arithmetic (the first product rounded, one fmaf per expert
// in order, then + shared) with a CPU entry's part read from the mapped rows (uncached) instead of a copy of them.
template <int K>
__global__ void combine_cpu_kernel(const volatile uint32_t* flag, uint32_t value, const int32_t* __restrict__ cpu_list,
                                   const float4* rows4, const float4* __restrict__ parts4,
                                   const float* __restrict__ weights, const float4* __restrict__ shared4,
                                   float4* __restrict__ output4, int64_t n4, const uint32_t* skip_mask) {
    __shared__ unsigned char from_cpu[K];
    const int64_t tk = blockIdx.y;
    const int nc = cpu_list[0];
    if (threadIdx.x < K) from_cpu[threadIdx.x] = 0;
    __syncthreads();
    if (threadIdx.x == 0 && nc > 0) {
        for (int i = 0; i < nc; ++i) {
            const int ent = cpu_list[1 + i];
            if (ent / K == tk) from_cpu[ent % K] = 1;
        }
        bounded_wait(flag, value, 2u, false);
        __threadfence_system();
    }
    __syncthreads();
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const uint32_t skip = skip_mask ? skip_mask[tk] : 0u;   // tail-skipped entries: a zero part
    auto part = [&](int e) {
        const int64_t at = (tk * K + e) * n4 + c4;
        if (skip >> e & 1u) return make_float4(0.f, 0.f, 0.f, 0.f);
        return from_cpu[e] ? __ldcv(rows4 + at) : parts4[at];
    };
    weights += tk * K;
    const float w0 = __ldg(weights + 0);
    const float4 p0 = part(0);
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < K; ++expert) {
        const float w = __ldg(weights + expert);
        const float4 p = part(expert);
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[tk * n4 + c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[tk * n4 + c4] = sum;
}
}  // namespace

void split_cpu(int32_t* plan, int64_t ptr_off, int64_t capx, const uint8_t* lo, const uint8_t* hi,
               const uint8_t* layer_lo, uint64_t blob_bytes, int64_t layer, int share256, int32_t* cpu_list,
               cudaStream_t stream, bool by_count) {
    split_cpu_kernel<<<1, 32, 0, stream>>>(plan, ptr_off, capx, lo, hi, layer_lo, blob_bytes, layer, share256, cpu_list,
                                           by_count);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("split_cpu: ") + cudaGetErrorString(e));
}

void combine_cpu(const uint32_t* flag, uint32_t value, const int32_t* cpu_list, const float* rows, const float* parts,
                 const float* weights, const float* shared, float* output, int64_t n_embd, int n_tok,
                 cudaStream_t stream, const uint32_t* skip_mask, int k) {
    if (k != 10 && k != 8) throw std::runtime_error("combine_cpu: k must be 10 (Qwen) or 8 (GLM)");
    if (n_embd % 4 || ((uintptr_t) rows | (uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u)
        throw std::runtime_error("combine_cpu: rows must be 16-byte aligned float4 rows");
    const int64_t n4 = n_embd / 4;
    const dim3 grid((unsigned) ((n4 + 127) / 128), (unsigned) n_tok);
    if (k == 10)
        combine_cpu_kernel<10><<<grid, 128, 0, stream>>>(flag, value, cpu_list, (const float4*) rows, (const float4*) parts,
                                                         weights, (const float4*) shared, (float4*) output, n4, skip_mask);
    else
        combine_cpu_kernel<8><<<grid, 128, 0, stream>>>(flag, value, cpu_list, (const float4*) rows, (const float4*) parts,
                                                        weights, (const float4*) shared, (float4*) output, n4, skip_mask);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("combine_cpu: ") + cudaGetErrorString(e));
}

void copy_cpu_rows(const uint32_t* flag, uint32_t value, const int32_t* cpu_list, const float* rows, float* parts,
                   int64_t n_embd, int64_t cap, cudaStream_t stream) {
    copy_cpu_rows_kernel<<<(unsigned) cap, 256, 0, stream>>>(flag, value, cpu_list, rows, parts, n_embd);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("copy_cpu_rows: ") + cudaGetErrorString(e));
}

namespace {
__global__ void split_misses_kernel(int32_t* pl, int32_t* p2, int64_t ptr_off, int64_t capx, const uint8_t* lo,
                                    const uint8_t* hi) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    auto* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = p2 + 4;
    int32_t* dst2 = start2 + capx + 1;
    int32_t* tok2 = dst2 + capx;
    auto* ptr2 = (unsigned long long*) (p2 + ptr_off);
    const int groups = counts[0];
    int ng = 0, pos = 0, ng2 = 0, pos2 = 0;
    for (int g = 0; g < groups; ++g) {
        const int b = start[g], e = start[g + 1];
        const uint8_t* p = (const uint8_t*) ptr[g];
        if (p >= lo && p < hi) {
            ptr2[ng2] = ptr[g];
            start2[ng2] = pos2;
            for (int i = b; i < e; ++i, ++pos2) { dst2[pos2] = dst[i]; tok2[pos2] = tok[i]; }
            ++ng2;
            continue;
        }
        ptr[ng] = ptr[g];
        start[ng] = pos;
        for (int i = b; i < e; ++i, ++pos) { dst[pos] = dst[i]; tok[pos] = tok[i]; }
        ++ng;
    }
    start[ng] = pos;
    counts[0] = ng;
    counts[1] = pos;
    start2[ng2] = pos2;
    p2[0] = ng2;
    p2[1] = pos2;
    p2[2] = 0;
}
}  // namespace

void split_misses(int32_t* plan, int32_t* plan2, int64_t ptr_off, int64_t capx, const uint8_t* lo, const uint8_t* hi,
                  cudaStream_t stream) {
    split_misses_kernel<<<1, 32, 0, stream>>>(plan, plan2, ptr_off, capx, lo, hi);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("split_misses: ") + cudaGetErrorString(e));
}

namespace {
__global__ void copy_ids_kernel(const int32_t* __restrict__ src, int32_t* dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
}  // namespace

void copy_ids_to_mapped(const int32_t* src, int32_t* mapped_dst, int n, cudaStream_t stream) {
    copy_ids_kernel<<<1, 128, 0, stream>>>(src, mapped_dst, n);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("copy_ids_to_mapped: ") + cudaGetErrorString(e));
}

namespace {
// split_cpu (hash rule) and split_misses in one pass over the groups: one launch fewer per layer
// One thread per group (a plan holds at most 8 x 10 groups): each classifies its group (CPU, missed, resident) and
// reads its entries, a block-wide scan gives every class its positions in the old order, then the groups are written
// back. The same lists as the one-thread pass, in the same order.
__global__ void split_plan_kernel(int32_t* pl, int32_t* p2, int64_t ptr_off, int64_t capx, const uint8_t* lo,
                                  const uint8_t* hi, const uint8_t* layer_lo, uint64_t blob_bytes, int64_t layer,
                                  int share256, int32_t* cpu_list, unsigned int* stats) {
    constexpr int kT = 128, kMaxRows = 8;
    __shared__ int cnt[3][kT], ent[3][kT];   // per class: groups and entries of the groups before (inclusive scan)
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    auto* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = p2 + 4;
    int32_t* dst2 = start2 + capx + 1;
    int32_t* tok2 = dst2 + capx;
    auto* ptr2 = (unsigned long long*) (p2 + ptr_off);
    const int groups = pl[0];
    const int g = threadIdx.x;
    int cls = -1, n = 0;
    unsigned long long pg = 0;
    int32_t d[kMaxRows], tk[kMaxRows];
    if (g < groups) {
        const int b = start[g];
        n = start[g + 1] - b;
        pg = ptr[g];
        for (int i = 0; i < n && i < kMaxRows; ++i) { d[i] = dst[b + i]; tk[i] = tok[b + i]; }
        const uint8_t* p = (const uint8_t*) pg;
        const bool in_arena = p >= lo && p < hi;
        cls = in_arena && share256 > 0 && cpu_pick(layer, (int32_t) ((uint64_t) (p - layer_lo) / blob_bytes), share256)
                  ? 0
                  : in_arena ? 1 : 2;
    }
    for (int c = 0; c < 3; ++c) { cnt[c][g] = cls == c; ent[c][g] = cls == c ? n : 0; }
    __syncthreads();
    for (int off = 1; off < kT; off <<= 1) {   // Hillis-Steele inclusive scans
        int v[6];
        for (int c = 0; c < 3; ++c) {
            v[c] = g >= off ? cnt[c][g - off] : 0;
            v[3 + c] = g >= off ? ent[c][g - off] : 0;
        }
        __syncthreads();
        for (int c = 0; c < 3; ++c) { cnt[c][g] += v[c]; ent[c][g] += v[3 + c]; }
        __syncthreads();
    }
    if (cls == 0) {
        const int at = ent[0][g] - n;
        for (int i = 0; i < n; ++i) cpu_list[1 + at + i] = d[i];
    } else if (cls == 1) {
        const int gi = cnt[1][g] - 1, at = ent[1][g] - n;
        ptr2[gi] = pg;
        start2[gi] = at;
        for (int i = 0; i < n; ++i) { dst2[at + i] = d[i]; tok2[at + i] = tk[i]; }
    } else if (cls == 2) {
        const int gi = cnt[2][g] - 1, at = ent[2][g] - n;
        ptr[gi] = pg;
        start[gi] = at;
        for (int i = 0; i < n; ++i) { dst[at + i] = d[i]; tok[at + i] = tk[i]; }
    }
    if (g == kT - 1) {
        const int nc = ent[0][g], ng2 = cnt[1][g], pos2 = ent[1][g], ng = cnt[2][g], pos = ent[2][g];
        start[ng] = pos;
        pl[0] = ng;
        pl[1] = pos;
        start2[ng2] = pos2;
        p2[0] = ng2;
        p2[1] = pos2;
        p2[2] = 0;
        cpu_list[0] = nc;
        if (stats) { stats[0] += (unsigned) (nc + pos2); stats[1] += (unsigned) (nc + pos2 + pos); }   // misses, lookups
    }
}
}  // namespace

void split_plan(int32_t* plan, int32_t* plan2, int64_t ptr_off, int64_t capx, const uint8_t* lo, const uint8_t* hi,
                const uint8_t* layer_lo, uint64_t blob_bytes, int64_t layer, int share256, int32_t* cpu_list,
                cudaStream_t stream, unsigned int* stats) {
    if (capx > 128) throw std::runtime_error("split_plan: more than 128 groups");
    split_plan_kernel<<<1, 128, 0, stream>>>(plan, plan2, ptr_off, capx, lo, hi, layer_lo, blob_bytes, layer, share256,
                                            cpu_list, stats);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("split_plan: ") + cudaGetErrorString(e));
}

namespace {
// resident_plan (Strata verify_kernels.cu) and split_plan in one pass: thread i owns routed entry i; groups are the
// distinct experts in order of first occurrence, a group's entries its occurrences in increasing i (resident_plan's
// order); each group goes to the CPU list, the missed plan or the resident plan, keeping that order in each.
__global__ void plan_split_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                  const uint8_t* cache_base, const unsigned long long* slot_off, int32_t* pl, int32_t* p2,
                                  int64_t capx, const uint8_t* lo, const uint8_t* hi, const uint8_t* layer_lo,
                                  uint64_t blob_bytes, int64_t layer, int share256, int32_t* cpu_list,
                                  unsigned int* stats, int32_t* trace, volatile uint32_t* plan_err, int count_rule,
                                  const volatile int* tail_rank_p, uint32_t* skip_mask, const int* kc_table,
                                  int32_t* nc_dev, int32_t* nc_host, uint8_t* tcls,
                                  const float* ms_w, const float* ms_norm, const float* ms_tau, float ms_cap, int ms_v2,
                                  int ms_layer_min, unsigned long long cond_a, unsigned long long cond_b, uint32_t* skip_log) {
    constexpr int kT = 128;
    __shared__ uint32_t s_skip[kT];
    __shared__ uint8_t s_miss[kT];   // miss-skip: group leaders only, 1 when the group is a missed one (in the arena, not in flight)
    __shared__ uint8_t s_v2[kT];     // miss skip v2: 1 when the entry is skipped (row-relative rule below)
    __shared__ uint8_t s_cand[kT];   // miss skip v2: 1 when the entry is a candidate (missed, layer >= ms_layer_min)
    __shared__ float s_f[kT];        // miss skip v2: the entry's score (then its share of the row's score)
    __shared__ int s_warp[4];
    __shared__ int32_t s_ids[kT];
    __shared__ int s_cls[kT];
    __shared__ uint8_t s_fl[kT];   // the trace's flags of a group: bit 2 prefetch (landing guess), bit 3 disk tier
    __shared__ int cnt[3][kT], ent[3][kT];
    __shared__ int s_bad, s_infl_g, s_infl_e, s_cold_e;
    __shared__ unsigned s_want;
    const int t = threadIdx.x;
    if (t == 0) { s_bad = 0; s_infl_g = 0; s_infl_e = 0; s_cold_e = 0; s_want = 0; }
    if (g_prog && t == 0) *g_prog = (unsigned) layer + 1u;
    if (g_pf.st && t == 0) {   // the plan starts: was this layer's prefetch published before?
        const unsigned long long now = gtimer(), pub = g_pf.stamp[64 + layer];
        const unsigned long long prev = layer > 0 ? g_pf.stamp[128 + layer - 1] : 0;
        if (prev) { pf_add(PF_PERIOD + layer - 1, (now - prev) / 1000); pf_add(PF_PERIODN + layer - 1, 1); }
        g_pf.stamp[128 + layer] = now;
        if (pub) { const unsigned long long us = (now - pub) / 1000; pf_add(PF_LEAD + pf_bucket(us), 1); pf_add(PF_SCAL + 0, us); pf_add(PF_SCAL + 1, 1); }
        if (layer == 0) pf_add(PF_WINDOWS, 1);
    }
    s_skip[t] = 0;
    s_miss[t] = 0;
    // miss skip (DeepSeek, opt-in): a missed expert whose router weight x its output norm estimate is below *ms_tau is
    // skipped (its part zero, not fetched) when every one of its routed entries is below it; the entries below it keep
    // their zero part even when the expert is fetched for another row. *ms_tau == 0: off (no entry is below it)
    const float ms_thr = ms_tau ? *ms_tau : 0.f;
    const bool ms_on = ms_w && ms_norm && ms_thr > 0.f;
    const int tail_rank = tail_rank_p ? *tail_rank_p : 0;
    __syncthreads();
    int32_t eid = -1, slot = -1;
    if (t < n) {
        eid = ids[t];
        s_ids[t] = eid;
        slot = eid >= 0 && eid < 512 ? res[eid] : -1;
        if (slot < 0) atomicOr(&s_bad, 1);
        if (trace) trace[t] = eid;
    }
    __syncthreads();
    if (s_bad) {
        if (t == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0; p2[0] = 0; p2[1] = 0; p2[2] = 0; cpu_list[0] = 0;
            if (plan_err) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    // miss skip v2 (ms_v2, opt-in, NOT exact): score_e = w_e x norm(l, e), share f_e = score_e / sum of the row's k scores. A
    // candidate (missed: in the arena and not in flight; layer >= ms_layer_min) is skipped in ascending order of f while the
    // skipped shares of its row sum to <= ms_cap: a row loses at most ms_cap of its routed output (by the score proxy).
    // A negative norm in the table marks a never-skip expert (miss_skip_keep): its score is |norm| x w, it is never a candidate.
    if (ms_on && ms_v2) {
        s_v2[t] = 0; s_cand[t] = 0; s_f[t] = 0.f;
        if (t < n) s_f[t] = ms_w[t] * fabsf(ms_norm[eid]);
        __syncthreads();
        float fval = 0.f;
        bool cand = false;
        if (t < n) {   // reads only (the shares are written after the barrier below)
            const int row = t / k;
            float tot = 0.f;
            for (int e = 0; e < k; ++e) tot += s_f[row * k + e];
            fval = tot > 0.f ? s_f[t] / tot : 0.f;
            const int32_t sl = res[eid];
            const unsigned long long pg0 = (unsigned long long) (cache_base + (size_t) slot_off[sl]);
            const uint8_t* p0 = (const uint8_t*) pg0;
            bool inf = false;
            if (g_land.on && p0 >= lo && p0 < hi)
                for (int q = 0; q < g_land.S; ++q)
                    if (g_land.list[layer * g_land.S + q] == eid && g_land.land[layer * g_land.S + q] != ~0ull) inf = true;
            cand = p0 >= lo && p0 < hi && !inf && layer >= ms_layer_min && !(ms_norm[eid] < 0.f);
        }
        __syncthreads();
        if (t < n) { s_f[t] = fval; s_cand[t] = cand ? 1 : 0; }
        __syncthreads();
        if (t < n && s_cand[t]) {
            const int row = t / k;
            const float f = s_f[t];
            float acc = 0.f;
            for (int e = 0; e < k; ++e) {
                const int j = row * k + e;
                if (j != t && s_cand[j] && (s_f[j] < f || (s_f[j] == f && j < t))) acc += s_f[j];
            }
            s_v2[t] = acc + f <= ms_cap ? 1 : 0;
        }
        __syncthreads();
    }
    int first_j = t, rank = 0, count_same = 0, min_rank = k;
    bool all_crit = true;
    if (t < n)
        for (int j = 0; j < n; ++j)
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < t) ++rank;
                ++count_same;
                min_rank = min(min_rank, j % k);
                if (ms_on) all_crit = all_crit && (ms_v2 ? s_v2[j] != 0 : !(ms_norm[eid] < 0.f) && ms_w[j] * ms_norm[eid] < ms_thr);
            }
    const bool is_first = t < n && first_j == t;
    int cls = -1;
    bool infl = false, cold = false, cold_cpu = false;
    unsigned long long pg = 0;
    if (is_first) {
        pg = (unsigned long long) (cache_base + (size_t) slot_off[slot]);
        const uint8_t* p = (const uint8_t*) pg;
        const bool in_arena = p >= lo && p < hi;
        cold = pg >= kColdAddress;   // an expert that lives on the disk: read into the staging ring, the CPU's whatever the share
        // (the expert id is the id the router gave: the arena packs the resident experts, so a pointer no longer tells it)
        // S2 (g_cold.gpu): a cold expert is a missed one like the others (CPU share, balanced rule); its group is fetched from the ring
        const bool cold_gpu = cold && g_cold.gpu;
        cold_cpu = cold && !cold_gpu;
        cls = cold_cpu ? 0
                       : (in_arena || cold_gpu) && share256 > 0 && cpu_pick(layer, eid, share256) ? 0
                       : (in_arena || cold_gpu) ? 1 : 2;
        if (cold) atomicAdd(&s_cold_e, count_same);
        if (g_land.on && in_arena) {   // its prefetch is picked and not published yet: read the landing slot once it has landed
            for (int q = 0; q < g_land.S; ++q)
                if (g_land.list[layer * g_land.S + q] == eid && g_land.land[layer * g_land.S + q] != ~0ull) {
                    pg = (unsigned long long) (cache_base + (size_t) g_land.land[layer * g_land.S + q]);
                    infl = true;
                    cls = 1;   // the missed plan: it runs after the layer's fetch branch, which waits for the landing
                    atomicOr(&s_want, 1u << q);
                    atomicAdd(&s_infl_g, 1);
                    atomicAdd(&s_infl_e, count_same);
                    break;
                }
        }
        if (g_pf.st) {   // what state is this routed expert in with respect to the prefetch?
            int c = 0;
            if (!in_arena) {
                for (int k = 0; k < g_pf.S; ++k) if (slot_off[slot] == g_pf.land[layer * g_pf.S + k]) c = 1 + k;
            } else {
                c = pf_state_missed(layer, eid);
            }
            pf_add(PF_CLS + layer * 8 + c, 1);
        }
        // tail skip (opt-in, changes the output): a missed expert that every row of the window routes only at rank
        // >= tail_rank (the smallest weights of the top-k) is neither copied nor computed, its part zero, the other
        // weights unchanged (Strata's STRATA_ROUTE_TAIL_SKIP)
        if (tail_rank > 0 && in_arena && !infl && min_rank >= tail_rank) cls = 3;
        // miss skip: a missed group whose every entry is below the threshold is not fetched nor computed
        if (ms_on && in_arena && !infl) {
            s_miss[t] = 1;
            if (all_crit) cls = 3;
        }
    }
    if (count_rule && share256 > 0) {   // balanced: of the layer's n missed experts, the first k(n) to the CPU
        const bool miss = is_first && !infl && !cold_cpu && (cls == 0 || cls == 1);
        const unsigned bal = __ballot_sync(0xffffffffu, miss);
        const int lane = t & 31, wp = t >> 5;
        if (lane == 0) s_warp[wp] = __popc(bal);
        __syncthreads();
        int rank = __popc(bal & ((1u << lane) - 1u)), total = 0;
        for (int w = 0; w < 4; ++w) { if (w < wp) rank += s_warp[w]; total += s_warp[w]; }
        const int kc = kc_table && total < 32 ? min(total, kc_table[total])
                       : total <= 2 ? total : (total * count_rule + 50) / 100;
        if (miss) cls = rank < kc ? 0 : 1;
    }
    if (is_first) {
        s_cls[t] = cls;
        s_fl[t] = (uint8_t) ((infl ? 4 : 0) | (cold ? 8 : 0));
    }
    __syncthreads();
    if (t < n && s_cls[first_j] == 3) atomicOr(&s_skip[t / k], 1u << (t % k));
    if (ms_on && t < n && (ms_v2 ? s_v2[t] != 0 : (s_miss[first_j] && !(ms_norm[eid] < 0.f) && ms_w[t] * ms_norm[eid] < ms_thr)))
        atomicOr(&s_skip[t / k], 1u << (t % k));
    for (int c = 0; c < 3; ++c) { cnt[c][t] = cls == c; ent[c][t] = cls == c ? count_same : 0; }
    __syncthreads();
    for (int off = 1; off < kT; off <<= 1) {   // inclusive scans over the groups in order of first occurrence
        int v[6];
        for (int c = 0; c < 3; ++c) { v[c] = t >= off ? cnt[c][t - off] : 0; v[3 + c] = t >= off ? ent[c][t - off] : 0; }
        __syncthreads();
        for (int c = 0; c < 3; ++c) { cnt[c][t] += v[c]; ent[c][t] += v[3 + c]; }
        __syncthreads();
    }
    const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    int32_t* const P[3] = {nullptr, p2, pl};
    if (is_first && (cls == 1 || cls == 2)) {
        int32_t* q = P[cls];
        const int gi = cnt[cls][t] - 1, at = ent[cls][t] - count_same;
        ((unsigned long long*) (q + ptr_off))[gi] = pg;
        (q + 4)[gi] = at;
    }
    if (t < n && s_cls[first_j] != 3) {
        const int c = s_cls[first_j];
        const int at = ent[c][first_j] - (ent[c][first_j] - (first_j > 0 ? ent[c][first_j - 1] : 0)) + rank;
        if (c == 0) cpu_list[1 + at] = t;
        else {
            int32_t* dst = P[c] + 4 + capx + 1;
            dst[at] = t;
            dst[capx + at] = t / k;
        }
    }
    if (t == kT - 1) {
        const int nc = ent[0][t], ng2 = cnt[1][t], pos2 = ent[1][t], ng = cnt[2][t], pos = ent[2][t];
        (pl + 4)[ng] = pos;
        pl[0] = ng; pl[1] = pos; pl[2] = 0;
        (pl + ptr_off + 4 * capx)[0] = pos;   // resident_plan's start2[0]
        (p2 + 4)[ng2] = pos2;
        p2[0] = ng2; p2[1] = pos2; p2[2] = 0;
        cpu_list[0] = nc;
        if (cond_a) cudaGraphSetConditional((cudaGraphConditionalHandle) cond_a, ng2 > 0 ? 1u : 0u);
        if (cond_b) cudaGraphSetConditional((cudaGraphConditionalHandle) cond_b, ng2 > 0 ? 1u : 0u);
        if (nc_dev) *nc_dev = nc;
        if (nc_host) { *(volatile int32_t*) nc_host = nc; __threadfence_system(); }
        if (g_land.on) g_land.n_infl[layer] = (unsigned) s_infl_g;
        if (g_land.on && g_land.arb && ng2 > s_infl_g) {   // miss-first: synchronous misses to copy, the later prefetch waits
            *(volatile unsigned*) g_land.busy = (unsigned) layer + 1u;
            __threadfence();
        }
        if (g_land.on && g_land.lst) g_land.lst[PFL_WB + layer] = s_want;
        if (g_land.on && g_land.abortable) {   // the guesses nobody waits for may stop copying from now on
            if (g_land.st && s_want) atomicAdd(g_land.st + 4, (unsigned long long) __popc(s_want));
            *(volatile unsigned*) (g_land.wanted + layer) = s_want;
            __threadfence();
            *(volatile unsigned*) (g_land.planned + layer) = 1u;
        }
        if (stats) {
            const int skipped = n - nc - pos2 - pos;
            stats[0] += (unsigned) (nc + pos2 - s_infl_e); stats[1] += (unsigned) (nc + pos2 + pos + skipped);
            stats[2] += (unsigned) skipped;
            stats[3] += (unsigned) s_cold_e;   // routed entries of cold experts (a subset of stats[0])
        }
    }
    // the routing trace's class of every entry (null unless traced): 0 VRAM hit, 1 CPU lane, 2 fetched; bit 2 a prefetch
    // guess that landed, bit 3 an expert of the disk tier. Written to device memory; no effect on the plan.
    if (tcls && t < n) {
        const int c = s_cls[first_j];
        tcls[t] = (uint8_t) ((c == 2 ? 0 : c == 0 ? 1 : c == 1 ? 2 : 3) | s_fl[first_j]);
    }
    if (skip_mask && t <= (n - 1) / k) skip_mask[t] = s_skip[t];
    if (skip_log && t <= (n - 1) / k) skip_log[t] = s_skip[t];   // the host's copy (miss_skip_land: adapt() reads it between windows)
}
// the S best predicted experts of the layer still in the arena (score: the largest routing weight any row gave them)
__global__ void prefetch_pick_kernel(const int32_t* ids, const float* w, int n, const unsigned long long* slot_off,
                                     uint64_t arena_bytes, const unsigned long long* land, int S, int32_t* list) {
    if (threadIdx.x != 0) return;
    if (g_pf.st) {
        const int l = (int) ((list - g_pf.list) / g_pf.S);
        const unsigned long long now = gtimer(), plan = g_pf.stamp[128 + l];
        g_pf.stamp[l] = now;
        if (plan) pf_add(PF_SCAL + 6, 1);   // the layer's plan began before its prefetch was even picked
        const unsigned long long pp = l > 0 ? g_pf.stamp[128 + l - 1] : 0;
        if (pp) { pf_add(PF_SCAL + 7, (now - pp) / 1000); pf_add(PF_SCAL + 8, 1); }
    }
    int32_t ce[80];
    float cw[80];
    int nc = 0;
    if (g_land.on && g_land.abortable && *(volatile unsigned*) (g_land.planned + (list - g_land.list) / g_land.S)) {   // too late: the layer has planned
        n = 0;
        if (g_land.st) atomicAdd(g_land.st + 5, 1ull);
    }
    for (int i = 0; i < n && i < 80; ++i) {
        const int32_t e = ids[i];
        if (slot_off[e] >= arena_bytes) continue;   // already in VRAM
        int j = 0;
        while (j < nc && ce[j] != e) ++j;
        if (j == nc) { ce[nc] = e; cw[nc] = w[i]; ++nc; }
        else if (w[i] > cw[j]) cw[j] = w[i];
    }
    DumpCand* dc = nullptr;
    if (g_dump.rec && g_pf.st) {   // measurement: every candidate with its features (independent of the pick below)
        const int l = (int) ((list - g_pf.list) / g_pf.S);
        dc = g_dump.c1 + l * 80;
        g_dump.n1[l] = dump_collect(ids, w, n, g_pf.K, slot_off, arena_bytes, dc);
    }
    for (int k = 0; k < S; ++k) {
        int b = -1;
        if (land[k] != ~0ull)
            for (int j = 0; j < nc; ++j)
                if (ce[j] >= 0 && (b < 0 || cw[j] > cw[b])) b = j;
        if (b >= 0 && k >= 1 && g_land.on && cw[b] < g_land.pf2_min) b = -1;   // low confidence: spare the link
        if (b >= 0 && g_land.on && g_land.pf_min > 0.f && cw[b] < g_land.pf_min) b = -1;   // KURHAH_PF_MIN: every rank
        if (b >= 0 && g_land.on && g_land.lst)
            ((float*) (g_land.lst + PFL_PW))[(list - g_land.list) + k] = cw[b];
        list[k] = b < 0 ? -1 : ce[b];
        if (dc && b >= 0) {   // ce is in the same order as the collected candidates
            for (int j = 0; j < g_dump.n1[(list - g_pf.list) / g_pf.S]; ++j) if (dc[j].e == ce[b]) dc[j].pick = (unsigned char) k;
        }
        if (g_pf.st && b >= 0) g_pf.wl[(list - g_pf.list) + k] = cw[b];
        if (b >= 0) ce[b] = -1;
    }
}

__global__ void prefetch_copy_kernel(const int32_t* list, const unsigned long long* slot_off, uint64_t blob_bytes,
                                     const unsigned long long* land, const uint8_t* base, int k0) {
    const int ks = k0 + (int) blockIdx.y;   // the landing slot (k0 > 0: KURHAH_PF_SERIAL, one launch per slot)
    const int32_t e = list[ks];
    if (e < 0) return;
    const uint64_t n16 = blob_bytes / 16;
    const uint64_t per = (n16 + gridDim.x - 1) / gridDim.x;
    const uint64_t b = blockIdx.x * per, en = min(n16, b + per);
    const int4* s = (const int4*) (base + slot_off[e]);   // still in the arena (the pick took only those)
    int4* d = (int4*) ((uintptr_t) base + land[ks]);
    // KURHAH_PF_LSTATS: the bytes this block moved (one atomic per block, at its end)
    unsigned long long* mv = g_land.on && g_land.lst ? g_land.lst + PFL_MV + (list - g_land.list) + ks : nullptr;
    if (g_land.on && g_land.abortable) {   // stop once the layer has planned without waiting for this slot
        const int l = (int) ((list - g_land.list) / g_land.S);
        const unsigned bit = 1u << ks;
        const volatile unsigned* pl = g_land.planned + l;
        const volatile unsigned* wn = g_land.wanted + l;
        if (g_land.test_wait) {
            const unsigned long long t0 = gtimer();
            while (!*pl && gtimer() - t0 < 20000000ull) __nanosleep(1000);
        }
        // chunks of 8 independent 16-byte loads per thread (in flight together), the flags read once per chunk
        unsigned it = 0;   // the int4 this thread has copied so far
        for (uint64_t i0 = b + threadIdx.x; i0 < en; i0 += 8ull * blockDim.x) {
            if (g_land.arb) {   // miss-first: an earlier layer's misses are on the link, wait (3 ms at most: never a hang)
                const volatile unsigned* bz = g_land.busy;
                unsigned bv = *bz;
                if (bv && (int) bv - 1 < l) {
                    const unsigned long long t0 = gtimer();
                    while ((bv = *bz) && (int) bv - 1 < l && !*pl && gtimer() - t0 < 3000000ull) __nanosleep(256);
                }
            }
            // planned before wanted, a fence between: plan_split writes wanted, fences, then planned
            if (*pl && (__threadfence(), !(*wn & bit))) {
                if (g_land.st) atomicAdd(g_land.st + 3, (unsigned long long) it * 16ull);
                if (mv) atomicAdd(mv, (unsigned long long) it * 16ull);   // per thread (threads stop at their own chunk)
                return;
            }
            int4 v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint64_t i = i0 + (uint64_t) j * blockDim.x;
                if (i < en) v[j] = s[i];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint64_t i = i0 + (uint64_t) j * blockDim.x;
                if (i < en) { d[i] = v[j]; ++it; }
            }
        }
        if (mv) atomicAdd(mv, (unsigned long long) it * 16ull);
        return;
    }
    for (uint64_t i = b + threadIdx.x; i < en; i += blockDim.x) d[i] = s[i];
    if (mv && threadIdx.x == 0) atomicAdd(mv, (en > b ? en - b : 0) * 16ull);
}

// once the copies have landed: the table points the experts at their landing slots (still in the arena only: a swap
// may have published one meanwhile), and the log tells the host which expert sits in which slot
__global__ void prefetch_publish_kernel(const int32_t* list, int S, unsigned long long* slot_off, uint64_t arena_bytes,
                                        const unsigned long long* land, int32_t* land_log, bool table) {
    if (threadIdx.x != 0) return;
    if (g_pf.st) {
        const int l = (int) ((list - g_pf.list) / g_pf.S);
        const unsigned long long now = gtimer(), plan = g_pf.stamp[128 + l], pick = g_pf.stamp[l];
        g_pf.stamp[64 + l] = now;
        if (pick) {
            const unsigned long long us = (now - pick) / 1000;
            pf_add(PF_DUR + pf_bucket(us), 1); pf_add(PF_SCAL + 4, us); pf_add(PF_SCAL + 5, 1);
            pf_add(PF_DURL + l, us); pf_add(PF_DURLN + l, 1);
        }
        if (plan) { const unsigned long long us = (now - plan) / 1000; pf_add(PF_LATE + pf_bucket(us), 1); pf_add(PF_SCAL + 2, us); pf_add(PF_SCAL + 3, 1); }
    }
    const int lq = g_land.on ? (int) ((list - g_land.list) / g_land.S) : 0;
    const bool ab = g_land.on && g_land.abortable && *(volatile unsigned*) (g_land.planned + lq);
    __threadfence();
    const unsigned want = ab ? *(volatile unsigned*) (g_land.wanted + lq) : ~0u;
    for (int k = 0; k < S; ++k) {
        const int32_t e = list[k];
        if (e < 0 || slot_off[e] >= arena_bytes) continue;
        if (g_land.st && g_land.abortable) atomicAdd(g_land.st + (((want >> k) & 1u) ? 1 : 2), 1ull), atomicAdd(g_land.st, 1ull);
        if (!((want >> k) & 1u)) continue;   // stopped (or may have): its bytes are incomplete, never published
        if (table) slot_off[e] = land[k];   // a table entry the plan of this window may read: only without the flag (see prefetch_copy)
        land_log[k] = e;
    }
    if (g_land.on) {   // the copies (earlier kernels of the stream) have landed: a plan that waited for them may go on
        __threadfence();
        *(volatile unsigned*) (g_land.done + (list - g_land.list) / g_land.S) = 1;
    }
}
// the end of a window: every table entry a prefetch pointed at a landing slot goes back to the arena, so the next
// window's prefetch may overwrite the slot whether or not the host adopted anything in between
__global__ void prefetch_revert_kernel(const int32_t* lists, int S, int n_layers, int n_expert,
                                       unsigned long long* slot_off, const unsigned long long* land,
                                       const unsigned long long* home) {
    for (int i = threadIdx.x; i < n_layers * S; i += blockDim.x) {
        const int32_t e = lists[i];
        if (e >= 0 && g_land.on && g_land.lst) {   // KURHAH_PF_LSTATS: this window's guess of layer l, slot k
            unsigned long long* q = g_land.lst;
            const int l = i / S, k = i % S;
            const unsigned long long mvb = q[PFL_MV + i];
            const bool want = (q[PFL_WB + l] >> k) & 1ull;
            atomicAdd(q + l * 8 + 0, 1ull);
            atomicAdd(q + l * 8 + 2, mvb);
            if (want) atomicAdd(q + l * 8 + 1, 1ull);
            else atomicAdd(q + l * 8 + 3, mvb);
            const int bin = PFL_BIN + (min(k, 1) * 16 + pfl_bin(((const float*) (q + PFL_PW))[i])) * 2;
            atomicAdd(q + bin, 1ull);
            if (want) atomicAdd(q + bin + 1, 1ull);
        }
        if (g_land.on && g_land.lst) g_land.lst[PFL_MV + i] = 0;
        if (e < 0) continue;
        const int l = i / S;
        unsigned long long& o = slot_off[(size_t) l * n_expert + e];
        if (o == land[i]) o = home[(size_t) l * n_expert + e];
        if (g_pf.st) g_pf.list[i] = -1;
        if (g_land.on) ((int32_t*) lists)[i] = -1;
    }
    if (g_land.on)
        for (int i = threadIdx.x; i < n_layers; i += blockDim.x) {
            g_land.done[i] = 0;
            if (g_land.abortable) { g_land.planned[i] = 0; g_land.wanted[i] = 0; }
            if (g_land.lst) g_land.lst[PFL_WB + i] = 0;
            if (g_land.arb && i == 0) *g_land.busy = 0u;
        }
}
__global__ void scatter_u64_kernel(unsigned long long* table, const uint32_t* idx, const unsigned long long* val, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) table[idx[i]] = val[i];
}
__global__ void set_u64_kernel(unsigned long long* p, unsigned long long v) { *p = v; }
}  // namespace

void plan_split(const int32_t* ids, int n, int k, const int32_t* res_layer, const uint8_t* cache_base,
                const unsigned long long* slot_off, int32_t* plan, int32_t* plan2, int64_t capx, const uint8_t* lo,
                const uint8_t* hi, const uint8_t* layer_lo, uint64_t blob_bytes, int64_t layer, int share256,
                int32_t* cpu_list, unsigned int* stats, int32_t* trace, uint32_t* plan_err, cudaStream_t stream,
                int count_rule, const int* tail_rank, uint32_t* skip_mask, const int* kc_table, int32_t* nc_dev,
                int32_t* nc_host, uint8_t* tcls, const float* ms_w, const float* ms_norm, const float* ms_tau, float ms_cap,
                int ms_v2, int ms_layer_min, unsigned long long cond_a, unsigned long long cond_b, uint32_t* skip_log) {
    if (n > 128 || capx > 128) throw std::runtime_error("plan_split: more than 128 entries");
    plan_split_kernel<<<1, 128, 0, stream>>>(ids, n, k, res_layer, cache_base, slot_off, plan, plan2, capx, lo, hi,
                                             layer_lo, blob_bytes, layer, share256, cpu_list, stats, trace, plan_err,
                                             count_rule, tail_rank, skip_mask, kc_table, nc_dev, nc_host, tcls, ms_w, ms_norm,
                                             ms_tau, ms_cap, ms_v2, ms_layer_min, cond_a, cond_b, skip_log);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("plan_split: ") + cudaGetErrorString(e));
}

void prefetch_pick(const int32_t* ids, const float* w, int n, unsigned long long* slot_off, uint64_t arena_bytes,
                   const unsigned long long* land, int S, int32_t* list, cudaStream_t stream) {
    prefetch_pick_kernel<<<1, 32, 0, stream>>>(ids, w, n, slot_off, arena_bytes, land, S, list);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("prefetch_pick: ") + cudaGetErrorString(e));
}

void prefetch_copy(unsigned long long* slot_off, uint64_t arena_bytes, const unsigned long long* land, int S, const uint8_t* base,
                   uint64_t blob_bytes, int32_t* list, int32_t* land_log, cudaStream_t stream, bool table) {
    if (blob_bytes % 16) throw std::runtime_error("prefetch_copy: blobs must be 16-byte multiples");
    // few blocks: the copy runs beside the dense kernels for a whole layer, and 4 x 256 threads per blob keep the
    // link busy while leaving the SMs to them (16 x 256 cost the dense chain ~48 us a layer, 1 x 256 does not land)
    static const int blocks = [] { const char* v = std::getenv("KURHAH_PF_BLOCKS"); const int b = v ? std::atoi(v) : 4; return b < 1 ? 1 : b > 64 ? 64 : b; }();
    // KURHAH_PF_SERIAL=1: the slots one after the other (the best guess gets the whole link first), else all at once
    static const bool serial = [] { const char* v = std::getenv("KURHAH_PF_SERIAL"); return v && std::atoi(v) != 0; }();
    if (serial)
        for (int k = 0; k < S; ++k) prefetch_copy_kernel<<<dim3((unsigned) blocks, 1u), 256, 0, stream>>>(list, slot_off, blob_bytes, land, base, k);
    else
        prefetch_copy_kernel<<<dim3((unsigned) blocks, (unsigned) S), 256, 0, stream>>>(list, slot_off, blob_bytes, land, base, 0);
    prefetch_publish_kernel<<<1, 32, 0, stream>>>(list, S, slot_off, arena_bytes, land, land_log, table);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("prefetch_copy: ") + cudaGetErrorString(e));
}

void prefetch_experts(const int32_t* ids, const float* w, int n, unsigned long long* slot_off, uint64_t arena_bytes,
                      const unsigned long long* land, int S, const uint8_t* base,
                      uint64_t blob_bytes, int32_t* list, int32_t* land_log, cudaStream_t stream) {
    prefetch_pick(ids, w, n, slot_off, arena_bytes, land, S, list, stream);
    prefetch_copy(slot_off, arena_bytes, land, S, base, blob_bytes, list, land_log, stream, true);
}

void prefetch_revert(const int32_t* lists, int S, int n_layers, int n_expert, unsigned long long* slot_off,
                     const unsigned long long* land, const unsigned long long* home, cudaStream_t stream) {
    prefetch_revert_kernel<<<1, 256, 0, stream>>>(lists, S, n_layers, n_expert, slot_off, land, home);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("prefetch_revert: ") + cudaGetErrorString(e));
}

namespace {
__global__ void swap_wait_kernel(volatile unsigned* prog, unsigned target) {
    if (threadIdx.x != 0) return;
    const unsigned long long t0 = gtimer();
    while (*prog < target && gtimer() - t0 < 200000000ull) __nanosleep(500);   // 200 ms at most: never a hang
    __threadfence_system();
}
}  // namespace

int pf_lstats_words() { return PFL_WORDS; }

void land_init(const int32_t* list, const unsigned long long* land, int S, unsigned* n_infl, unsigned* done, float pf2_min,
               unsigned* planned, unsigned* wanted, unsigned long long* st, float pf_min, unsigned long long* lst,
               unsigned* busy) {
    if (S > 32) throw std::runtime_error("land_init: at most 32 landing slots per layer");
    const char* tw = std::getenv("KURHAH_PF_TEST");
    LandCtx c{1, list, land, S, n_infl, done, pf2_min, planned && wanted ? 1 : 0, planned, wanted, st, tw && std::atoi(tw) ? 1 : 0,
              pf_min, lst, busy && planned && wanted ? 1 : 0, busy};
    cudaMemcpyToSymbol(g_land, &c, sizeof c);
}

void wait_init(uint32_t* err, unsigned long long limit_ns) {
    WaitCtx c{err, limit_ns};
    cudaMemcpyToSymbol(g_wait, &c, sizeof c);
}

void lever_contexts_reset() {
    LandCtx l{};
    cudaMemcpyToSymbol(g_land, &l, sizeof l);
    ColdCtx c{};
    cudaMemcpyToSymbol(g_cold, &c, sizeof c);
    volatile unsigned* p = nullptr;
    cudaMemcpyToSymbol(g_prog, &p, sizeof p);
}

void prog_init(unsigned* prog) {
    volatile unsigned* p = prog;
    cudaMemcpyToSymbol(g_prog, &p, sizeof p);
}

// the stream goes on once the window has planned `target` layers (or after 200 ms)
void swap_wait(unsigned* prog, unsigned target, cudaStream_t stream) {
    swap_wait_kernel<<<1, 1, 0, stream>>>(prog, target);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("swap_wait: ") + cudaGetErrorString(e));
}

void scatter_u64(unsigned long long* table, const uint32_t* idx, const unsigned long long* val, int n,
                 cudaStream_t stream) {
    if (n <= 0) return;
    scatter_u64_kernel<<<(n + 255) / 256, 256, 0, stream>>>(table, idx, val, n);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("scatter_u64: ") + cudaGetErrorString(e));
}

void set_u64(unsigned long long* p, unsigned long long v, cudaStream_t stream) {
    set_u64_kernel<<<1, 1, 0, stream>>>(p, v);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("set_u64: ") + cudaGetErrorString(e));
}


// KURHAH_DS_MISS_SPLIT: the missed plan in two halves (groups [0, h) and [h, n), h = ceil(n / 2)), each copied then computed on its own.
// prep writes half[0] = h, half[1] = n - h; build writes the second half as a plan of its own (same layout, groups and entries
// renumbered from 0; its pointers are read after the second rebase). Bytes and arithmetic of every group are unchanged.
namespace {
__global__ void miss_split_prep_kernel(const int32_t* plan, int32_t* half) {
    if (threadIdx.x) return;
    const int n = plan[0];
    half[0] = (n + 1) / 2;
    half[1] = n - (n + 1) / 2;
}
__global__ void miss_split_build_kernel(const int32_t* plan, int64_t ptr_off, int64_t capx, int32_t* planb) {
    const int n = plan[0], h = (n + 1) / 2, nb = n - h;
    const int32_t* start = plan + 4;
    const int32_t* dst = start + capx + 1;
    const int32_t* tok = dst + capx;
    int32_t* bstart = planb + 4;
    int32_t* bdst = bstart + capx + 1;
    int32_t* btok = bdst + capx;
    const int e0 = nb > 0 ? start[h] : 0, ne = nb > 0 ? start[n] - e0 : 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) { planb[0] = nb; planb[1] = 0; planb[2] = 0; planb[3] = 0; }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= nb; i += gridDim.x * blockDim.x) bstart[i] = start[h + i] - e0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += gridDim.x * blockDim.x)
        ((unsigned long long*) (planb + ptr_off))[i] = ((const unsigned long long*) (plan + ptr_off))[h + i];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < ne; j += gridDim.x * blockDim.x) { bdst[j] = dst[e0 + j]; btok[j] = tok[e0 + j]; }
}
}  // namespace
void miss_split_prep(const int32_t* plan, int32_t* half, cudaStream_t stream) { miss_split_prep_kernel<<<1, 1, 0, stream>>>(plan, half); }
void miss_split_build(const int32_t* plan, int64_t ptr_off, int64_t capx, int32_t* planb, cudaStream_t stream) {
    miss_split_build_kernel<<<1, 256, 0, stream>>>(plan, ptr_off, capx, planb);
}

}  // namespace kurhah
