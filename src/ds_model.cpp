#include "ds_model.h"
#include "scoped_device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

#include "ds_engram_layout.h"

namespace kurhah {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("ds model: " + m); }
void ok(cudaError_t e, const std::string& what) {
    if (e != cudaSuccess) fail(what + ": " + cudaGetErrorString(e));
}
constexpr double kGiB = 1073741824.0, kMiB = 1048576.0;
constexpr uint64_t align256(uint64_t b) { return (b + 255) & ~255ull; }

// ggml type ids (gguf.h GType)
constexpr uint32_t F32 = 0, Q6_K = 14, BF16 = 30;

// The bytes a tensor takes in the dense block: the router's BF16 is converted to F32 at load (the router kernels are F32),
// and the GSQ engram_q / engram_k factors are not uploaded (their product, the F32 gate, is).
uint64_t upload_bytes(const DsTensorSpec& s, const Tensor& t) {
    if (s.spec.name.size() >= 15 && s.spec.name.compare(s.spec.name.size() - 15, 15, "engram_q.weight") == 0) return 0;
    if (s.spec.name.size() >= 15 && s.spec.name.compare(s.spec.name.size() - 15, 15, "engram_k.weight") == 0) return 0;
    if (t.type == BF16 && s.group == DsGroup::Router) return align256(t.elems() * 4);
    return t.bytes;
}


}  // namespace

// ------------------------------------------------------------------------------------------------ plans

std::vector<std::pair<uint16_t, uint16_t>> ds_rank(const DsDesc& d, const std::string& profile) {
    if (!profile.empty()) return read_strp(profile, d.n_layers, d.n_expert, true);   // Kurhah's CHRP profile only
    std::vector<std::pair<uint16_t, uint16_t>> r;
    for (int64_t e = 0; e < d.n_expert; ++e)
        for (int64_t l = 0; l < d.n_layers; ++l) r.emplace_back((uint16_t) l, (uint16_t) e);
    return r;
}

uint64_t ds_prompt_kernels_bytes(bool fast) { return fast ? (64ull << 20) + kBlasEst + (64ull << 20) : 64ull << 20; }

static int tensor_layer_idx(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    int l = 0;
    for (size_t i = 4; i < name.size() && name[i] >= '0' && name[i] <= '9'; ++i) l = l * 10 + (name[i] - '0');
    return l;
}

DsVramPlan ds_vram_plan(const Gguf& g, const DsDesc& d, const DsOptions& o, uint64_t free_vram, const Gguf* table, uint64_t total_vram,
                        int64_t l_begin, int64_t l_end) {
    if (l_end < 0 || l_end > d.n_layers) l_end = d.n_layers;
    auto owns_layer = [&](int64_t l) { return l >= l_begin && l < l_end; };
    auto owns_tensor = [&](const std::string& name) {
        const int l = tensor_layer_idx(name);
        if (l >= 0) return owns_layer(l);
        return l_end == d.n_layers;   // output_norm & output.weight live on the tail GPU
    };
    DsVramPlan p;
    p.opt = o;
    p.free_vram = free_vram;
    for (const auto& s : ds_expected_tensors(d, !o.tarkh_experts.empty())) {
        const Gguf& src = s.in_table_file && table ? *table : g;
        const Tensor* t = src.find(s.spec.name);
        if (!t) {
            if (s.spec.required) fail("ds_vram_plan: missing tensor " + s.spec.name);
            continue;
        }
        switch (s.group) {
        case DsGroup::Embed: p.group[(int) s.group] += t->bytes; p.embed_host += t->bytes; break;
        case DsGroup::EngramTable: p.group[(int) s.group] += t->bytes; p.engram_table += t->bytes; break;
        case DsGroup::Experts: p.group[(int) s.group] += t->bytes; p.experts_total += t->bytes; break;
        case DsGroup::NotLoaded: p.group[(int) s.group] += t->bytes; p.not_loaded += t->bytes; break;
        default: {
            if (!owns_tensor(s.spec.name)) break;
            const uint64_t ub = upload_bytes(s, *t);   // what the dense block holds for it
            p.group[(int) s.group] += ub;
            p.dense += align256(ub);
        }
        }
    }
    if (d.engram.separate_file)   // GSQ: each Engram layer's gate (F32, the product of its q and k factors) is uploaded
        for (size_t e = 0; e < d.engram.layers.size(); ++e) {
            if (!owns_layer(d.engram.layers[e])) continue;
            const uint64_t gb = (uint64_t) d.n_embd * (uint64_t) d.hc_count * 4;
            p.group[(int) DsGroup::Engram] += gb;
            p.dense += align256(gb);
        }
    if (!o.tarkh_experts.empty()) {
        tarkh::TarkhExpertFile tf;
        tf.open(o.tarkh_experts, d.n_layers, d.n_expert, d.n_embd, d.n_ff_exp);
        p.experts_total = tf.total_bytes();
        for (int64_t l = 0; l < d.n_layers; ++l) {
            const uint64_t b = tf.layer(l).layout.blob_bytes;
            p.blob.push_back(b);
            p.slot.push_back(align256(b));
        }
    } else {
        for (int64_t l = 0; l < d.n_layers; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            const uint64_t b = (g.at(pre + "ffn_gate_exps.weight").bytes + g.at(pre + "ffn_up_exps.weight").bytes +
                                g.at(pre + "ffn_down_exps.weight").bytes) / (uint64_t) d.n_expert;
            p.blob.push_back(b);
            p.slot.push_back(align256(b));
        }
    }
    // caches [EST]: every layer keeps its own sliding window of latent rows; the KV owners keep the compressed rows
    // (ceil(cells / ratio)) and their index keys; the compressor state (kv + score rows, F32) is per owner
    const uint64_t cells = (uint64_t) std::max<int64_t>(1, o.max_cells), kvb = (uint64_t) std::max(1, o.kv_bytes);
    p.kv_window = (uint64_t) (l_end - l_begin) * (uint64_t) d.window * (uint64_t) d.head_dim * kvb;
    int64_t max_rows = 0;
    for (int64_t l = l_begin; l < l_end; ++l) {
        const DsLayer& L = d.layer[(size_t) l];
        if (!L.kv_owner) continue;
        const int64_t rows = (int64_t) ((cells + (uint64_t) L.ratio - 1) / (uint64_t) L.ratio);
        p.comp_rows += rows;
        max_rows = std::max(max_rows, rows);
        p.comp_state += 2ull * 2ull * (uint64_t) L.ratio * (uint64_t) d.head_dim * 4ull;
    }
    p.index_rows = p.comp_rows;
    p.kv_comp = (uint64_t) p.comp_rows * (uint64_t) d.head_dim * kvb;
    p.kv_index = (uint64_t) p.index_rows * (uint64_t) d.idx_dim * kvb;
    p.kv_3p_scaled = (uint64_t) (190.0 * kMiB * (double) cells / 32768.0);
    // the indexer's scores: one F32 per (window row, index head, compressed row) of the largest source
    p.idx_scratch = (uint64_t) std::max(1, o.window_rows) * (uint64_t) d.idx_heads * (uint64_t) max_rows * 4ull;
    uint64_t max_slot = 0;
    for (int64_t l = l_begin; l < l_end; ++l) max_slot = std::max(max_slot, p.slot[(size_t) l]);
    // the window's misses of one layer land in staging slots: rows x k of that layer's slot; the buffer is reused layer
    // after layer, so it is as large as the largest layer's (the cache slots below stay per layer)
    p.staging = (uint64_t) std::max(1, o.window_rows) * (uint64_t) d.k * max_slot;
    p.misc = (uint64_t) std::max<int64_t>(0, o.window_misc_mib) << 20;
    // the window's reserve (vram_budget.h): the graphs of window sizes 2..window_rows, the prompt path
    p.total_vram = total_vram ? total_vram : free_vram;
    p.runtime = vram_runtime_estimate(p.total_vram, std::max(1, o.window_rows) - 1, 0, kDsGraphEst, false, ds_prompt_kernels_bytes(o.fast_prompt));
    p.reserve = vram_reserve(p.runtime, o.vram_reserve_mib);
    uint64_t sum_slot = 0;
    for (int64_t l = l_begin; l < l_end; ++l) sum_slot += p.slot[(size_t) l];
    p.free_slots_bytes = (uint64_t) std::max(0, o.free_slots_per_layer) * sum_slot;
    // the expert cache: slots per layer, each layer's own slot size
    p.slots.assign((size_t) d.n_layers, 0);
    const uint64_t room = p.cache_bytes();
    uint64_t used = 0;
    if (!o.profile.empty() || !o.cache_quota.empty()) {
        std::vector<int64_t> quota((size_t) d.n_layers, d.n_expert);
        if (!o.cache_quota.empty()) {   // scaled to the bytes this cache has (ExpertCache's rule)
            const std::vector<int> q = read_quota(o.cache_quota, d.n_layers);
            uint64_t qb = 0;
            for (int64_t l = l_begin; l < l_end; ++l) qb += (uint64_t) q[(size_t) l] * p.slot[(size_t) l];
            for (int64_t l = l_begin; l < l_end; ++l)
                quota[(size_t) l] = qb ? std::min<int64_t>(d.n_expert, (int64_t) ((double) q[(size_t) l] * (double) room / (double) qb)) : 0;
        }
        const auto rank = ds_rank(d, o.profile);   // rank order while it fits, within the quotas (ExpertCache's fill)
        for (const auto& [l, e] : rank) {
            (void) e;
            if (!owns_layer(l)) continue;
            if (p.slots[l] >= quota[l] || used + p.slot[l] > room) continue;
            ++p.slots[l];
            used += p.slot[l];
        }
        p.slot_rule = std::string(o.profile.empty() ? "quota file" : "profile rank") + (o.cache_quota.empty() ? "" : " within the scaled quotas");
    } else {   // uniform: the same count per layer, the remainder one slot per layer in layer order
        const int64_t n = sum_slot ? std::min<int64_t>(d.n_expert, (int64_t) (room / sum_slot)) : 0;
        for (int64_t l = l_begin; l < l_end; ++l) { p.slots[(size_t) l] = (int) n; used += (uint64_t) n * p.slot[(size_t) l]; }
        for (int64_t l = l_begin; l < l_end; ++l)
            if (p.slots[(size_t) l] < d.n_expert && used + p.slot[(size_t) l] <= room) { ++p.slots[(size_t) l]; used += p.slot[(size_t) l]; }
        p.slot_rule = "uniform (no deepseek41 routing profile yet: seed from the routing trace of PLAN step 2b)";
    }
    p.cache_used = used;
    return p;
}

std::string DsVramPlan::text() const {
    std::string s;
    char l[256], w[400];
    auto row = [&](const char* what, uint64_t bytes, const char* note) {
        std::snprintf(w, sizeof w, "  %-44.100s %10.2f MiB %8.2f GiB  %s\n", what, bytes / kMiB, bytes / kGiB, note);
        s += w;
    };
    s += "deepseek41 VRAM plan (computed from the headers before any allocation)\n";
    for (DsGroup gr : {DsGroup::Attention, DsGroup::Csa, DsGroup::Hc, DsGroup::Router, DsGroup::Shared, DsGroup::Engram, DsGroup::Head})
        row(ds_group_name(gr), group[(int) gr], "[headers]");
    row("dense block (256-aligned)", dense, "[headers]");
    row("KV: sliding windows, every layer", kv_window, "[EST] window x latent, F16");
    std::snprintf(l, sizeof l, "KV: compressed rows (%lld at %lld cells)", (long long) comp_rows, (long long) opt.max_cells);
    row(l, kv_comp, "[EST] kv owners, ceil(cells/ratio) x latent, F16");
    row("KV: index keys", kv_index, "[EST] same rows x index dim, F16");
    row("KV: compressor state", comp_state, "[EST] kv + score rows, F32");
    std::snprintf(l, sizeof l, "  (unsloth#293: 190 MiB at 32 k, scaled to %lld)", (long long) opt.max_cells);
    row(l, kv_3p_scaled, "[MES third party, scaled; not used]");
    row("indexer scores", idx_scratch, "[EST] rows x heads x compressed rows, F32");
    std::snprintf(l, sizeof l, "miss staging, %d rows x top-k x largest slot", opt.window_rows);
    row(l, staging, "[EST] reused layer after layer");
    row("window buffers, scratch", misc, "[HYP] GLM allowance");
    row("runtime reserve (after the cache fill)", reserve, opt.vram_reserve_mib >= 0 ? "--reserve-mib" : "[EST] measured again at the fill");
    if (opt.vram_reserve_mib < 0) {
        std::snprintf(l, sizeof l, "  = %s\n", runtime.text().c_str());
        s += l;
    }
    row("fixed device total", fixed(), "");
    std::snprintf(l, sizeof l, "expert cache free slots (%d per layer)", opt.free_slots_per_layer);
    row(l, free_slots_bytes, "spares + landing, per-layer sizes");
    std::snprintf(l, sizeof l, "free VRAM%s", free_assumed ? " (assumed)" : "");
    row(l, free_vram, free_assumed ? "[assumed, not measured]" : "cudaMemGetInfo");
    row("expert cache", cache_bytes(), fits() ? "" : "DOES NOT FIT");
    int mn = slots.empty() ? 0 : *std::min_element(slots.begin(), slots.end()), mx = slots.empty() ? 0 : *std::max_element(slots.begin(), slots.end());
    std::snprintf(l, sizeof l, "  cached experts %lld (%.2f GiB used of the cache), %d..%d per layer; slots: %s\n", (long long) cached(),
                  cache_used / kGiB, mn, mx, slot_rule.c_str());
    s += l;
    std::snprintf(l, sizeof l, "host: token embedding pinned %.2f MiB; routed experts %.2f GiB in all; Engram table %.2f GiB stays on the NVMe; %.3f MiB not loaded\n",
                  embed_host / kMiB, experts_total / kGiB, engram_table / kGiB, not_loaded / kMiB);
    s += l;
    return s;
}

DsRamSummary ds_ram_plan(const DsDesc& d, const DsOptions& o, const ExpertArena& arena, const TierOptions& tier_in,
                         const DsVramPlan& v, const MemInfo& mem) {
    DsRamSummary r;
    r.assumed = o.mem_available_gib > 0 || o.cgroup_free_gib >= 0;
    r.mem_available = o.mem_available_gib > 0 ? (uint64_t) (o.mem_available_gib * kGiB) : mem.available;
    r.cgroup_free = o.cgroup_free_gib >= 0 ? (uint64_t) (o.cgroup_free_gib * kGiB) : (mem.cgroup_max ? mem.cgroup_free : 0);
    const uint64_t head = (uint64_t) (o.ram_headroom_gib * kGiB);
    char b[400];
    if (o.ram_budget_gib > 0) {
        r.budget = (uint64_t) (o.ram_budget_gib * kGiB);
        r.rule = "fixed by --ram-budget-gib";
        // a budget the usable RAM cannot hold (the application sized it before the engine mapped its dense weights) is
        // clamped to it instead of a refused load (ram_plan.h clamp_fixed_budget; 2026-10-30-ram-budgets, 96 GB tier)
        r.budget = clamp_fixed_budget(r.budget, r.cgroup_free ? std::min(r.mem_available, r.cgroup_free) : r.mem_available, &r.rule);
    } else {
        // the lead rule (headroom left once the engine holds its budget), on the usable RAM: MemAvailable, capped by the cgroup's
        // room. The headroom comes off the cgroup's room as well (ram_plan.h auto_budget; 2026-10-30-ram-budgets)
        r.budget = auto_budget(r.mem_available, r.cgroup_free, head);
        char cg[64] = "none";
        if (r.cgroup_free) std::snprintf(cg, sizeof cg, "%.1f GiB", r.cgroup_free / kGiB);
        std::snprintf(b, sizeof b, "min(MemAvailable %.1f GiB, cgroup room %s) - %.0f GiB headroom = %.1f GiB%s", r.mem_available / kGiB,
                      cg, o.ram_headroom_gib, r.budget / kGiB, r.assumed ? " [assumed memory figures]" : "");
        r.rule = b;
    }
    TierOptions t = tier_in;
    t.budget_set = true;
    t.budget_auto = false;
    t.budget_gib = (double) r.budget / kGiB;
    PlanInputs in;
    in.n_layer = arena.n_layer();
    in.n_expert = d.n_expert;
    for (int64_t a = 0; a < arena.n_layer(); ++a) in.blob.push_back(arena.layer(a).blob_bytes);
    in.embed_bytes = v.embed_host;
    in.ple_bytes = 0;   // the Engram table never enters the budget: rows read from the NVMe by token-derived indices
    in.want_ple_ram = false;
    in.ring_bytes = DiskTier::ring_bytes_for(arena, t.ring_slots);
    MemInfo m = mem;
    m.available = r.mem_available;
    m.cgroup_max = r.cgroup_free ? std::max<uint64_t>(mem.cgroup_max, r.cgroup_free) : 0;
    m.cgroup_free = r.cgroup_free;
    // Exclusive-complete plan: when the budget holds, every layer's RAM minimum is n_expert - its VRAM slots + the spares the
    // exclusive fill leaves empty, so the RAM is exactly the complement of the VRAM and no expert stays on the NVMe. The
    // global-rank choice alone left 433-447 experts (2.9 %) in neither tier at 108 GiB (2026-10-20): layers whose VRAM
    // duplicates were fewer than their cold experts.
    std::vector<int> minq = v.slots;
    {
        const uint64_t fixed = in.embed_bytes + in.ring_bytes + in.mapped_bytes + in.process_bytes + ((uint64_t) std::max<int64_t>(0, t.floor_mib) << 20);
        uint64_t need = 0, per_k = 0;
        std::vector<int> full((size_t) d.n_layers, 0);
        for (int64_t l = 0; l < d.n_layers; ++l) {
            // the exclusive fill leaves 2 of a layer's duplicate slots empty (ExpertCache spare_per_layer): 2 more than the complement
            full[(size_t) l] = (int) std::min<int64_t>(d.n_expert, d.n_expert - v.slots[(size_t) l] + 2);
            need += (uint64_t) full[(size_t) l] * in.blob[(size_t) l];
            per_k += in.blob[(size_t) l];
        }
        if (t.excl && r.budget > fixed) {
            // short of the complete complement: every layer's minimum gives up the same k experts (the plan then leaves 40 k in no tier)
            const uint64_t have = r.budget - fixed;
            const int k = need > have ? (int) ((need - have + per_k - 1) / per_k) : 0;
            char b[160];
            if (k < 8) {
                for (int64_t l = 0; l < d.n_layers; ++l) minq[(size_t) l] = std::max(0, full[(size_t) l] - k);
                t.min_quota_frac = 1.0;
                t.min_quota = 0;
                std::snprintf(b, sizeof b, " [exclusive-complete: RAM = the complement of the VRAM%s]", k ? (std::string(" minus ") + std::to_string(k) + " per layer").c_str() : "");
                r.rule += b;
            }
        }
    }
    r.plan = make_ram_plan(t, in, m, ds_rank(d, o.profile), minq);
    r.ram.assign((size_t) d.n_layers, 0);
    r.neither.assign((size_t) d.n_layers, 0);
    if (r.plan.refused) return r;
    for (int64_t l = 0; l < d.n_layers; ++l) {
        const int ram = r.plan.warm_per_layer.empty() ? (int) d.n_expert : r.plan.warm_per_layer[(size_t) l];
        // the cache copies only resident experts; with the exclusive tier (S2) the RAM slots of those copies take cold
        // experts, so the RAM and the VRAM together hold ram + min(vram, ram) distinct experts of the layer
        const int vram = std::min(v.slots[(size_t) l], ram);
        const int held = (int) std::min<int64_t>(d.n_expert, (int64_t) ram + (r.plan.n_cold ? vram : 0));
        r.ram[(size_t) l] = ram;
        r.neither[(size_t) l] = (int) d.n_expert - held;
        r.n_neither += r.neither[(size_t) l];
        r.neither_bytes += (uint64_t) r.neither[(size_t) l] * v.blob[(size_t) l];
        r.vram_bytes += (uint64_t) vram * v.blob[(size_t) l];
    }
    return r;
}

std::string DsRamSummary::text(const DsVramPlan& v) const {
    std::string s = "deepseek41 RAM budget: " + rule + "\n" + plan.text();
    if (plan.refused) return s;
    char b[512];
    const double total = (double) v.experts_total;
    std::snprintf(b, sizeof b,
                  "expert placement [EST, exclusive RAM tier S2 after its fill]: VRAM %.2f GiB (%.1f %%), RAM %.2f GiB (%.1f %%), NVMe only %.2f GiB (%.1f %%, %lld experts)\n",
                  vram_bytes / kGiB, 100.0 * (double) vram_bytes / total, plan.experts_ram / kGiB, 100.0 * (double) plan.experts_ram / total,
                  neither_bytes / kGiB, 100.0 * (double) neither_bytes / total, (long long) n_neither);
    s += b;
    if (plan.n_cold == 0) s += "  (every expert is resident in the RAM: the exclusive tier stays off, the VRAM holds copies)\n";
    return s;
}

// ------------------------------------------------------------------------------------------------ the model

TierOptions DsModel::tier_options() const {
    TierOptions o = tier_opts_;
    if (!tier_set_) o.read_env();
    return o;
}

DsModel::DsModel(const std::string& first_shard, const DsOptions& opt) : gguf_(first_shard), opt_(opt) {
    desc_ = DsDesc::from(gguf_);
    if (desc_.engram.separate_file) {   // GSQ: the Engram tables, next to the first shard
        const size_t slash = first_shard.find_last_of('/');
        const std::string dir = slash == std::string::npos ? std::string(".") : first_shard.substr(0, slash);
        engram_file_ = std::make_unique<Gguf>(dir + "/" + desc_.engram.file);
        if (engram_file_->arch() != "deepseek41-engram")
            fail(desc_.engram.file + ": architecture " + engram_file_->arch() + ", expected deepseek41-engram");
    } else if (desc_.engram.layer_tables) {   // Maya-XS: the per-layer tables, in sibling files of the set (given, or found beside the first shard)
        engram_file_ = ds_open_engram_siblings(first_shard, gguf_, desc_, opt_.engram_files);
        if (engram_file_)   // which file gave which table, and in which type (a wrong file found by the scan would show here)
            for (const std::string& line : ds_engram_sibling_report(*engram_file_, !opt_.engram_files.empty())) std::fprintf(stderr, "%s\n", line.c_str());
    }
    // 1. every expected tensor with its shape and an allowed type, before any allocation
    ds_require_tensors(gguf_, desc_, engram_file_.get(), "ds model");
    // 2. the VRAM plan; a refusal leaves nothing allocated
    if (opt_.split_layer > 0) {
        int ndev = 0;
        ok(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
        if (ndev < 2) fail("--ds-split-gpu requires at least 2 CUDA GPUs");
        const int sl = opt_.split_layer;
        if (sl <= 0 || sl >= desc_.n_layers) fail("--ds-split-gpu out of range");
        if (desc_.layer[(size_t) sl].ratio > 0 && (!desc_.layer[(size_t) sl].kv_owner || !desc_.layer[(size_t) sl].idx_owner))
            fail("--ds-split-gpu boundary layer must be a CSA KV and indexer owner (e.g. L20)");
        if (desc_.cand_src >= 0 && desc_.cand_src < sl)
            fail("--ds-split-gpu boundary must be <= candidate_source_layer (L20)");
        for (int64_t el : desc_.engram.layers)
            if (el >= sl) fail("--ds-split-gpu requires all Engram layers (< split_layer) on GPU 0");
    }
    uint64_t free_vram0 = 0, free_vram1 = 0;
    bool assumed = false;
    if (opt_.free_vram_gib > 0) {
        free_vram0 = free_vram1 = (uint64_t) (opt_.free_vram_gib * kGiB);
        assumed = true;
    } else {
        { ScopedDevice sd0(0); free_vram0 = vram_free(); }
        if (opt_.split_layer > 0) { ScopedDevice sd1(1); free_vram1 = vram_free(); }
    }
    if (opt_.split_layer > 0) {
        const int sl = opt_.split_layer;
        vram_ = ds_vram_plan(gguf_, desc_, opt_, free_vram0, engram_file_.get(), assumed ? 0 : vram_total(), 0, sl);
        vram1_ = ds_vram_plan(gguf_, desc_, opt_, free_vram1, engram_file_.get(), assumed ? 0 : vram_total(), sl, desc_.n_layers);
        vram_.free_assumed = vram1_.free_assumed = assumed;
        if (!vram_.fits() || !vram1_.fits()) {
            std::fputs(vram_.text().c_str(), stderr);
            std::fputs(vram1_.text().c_str(), stderr);
            fail("2-GPU split VRAM plan does not fit");
        }
        // Merge GPU1's planned slots into vram_.slots so ds_ram_plan sees the full 2-GPU combined VRAM cache!
        for (int64_t l = sl; l < desc_.n_layers; ++l) vram_.slots[(size_t) l] = vram1_.slots[(size_t) l];
        vram_.cache_used += vram1_.cache_used;
        std::fprintf(stderr, "ds model: 2x GPU layer-split at L%d -> GPU0 dense %.2f GiB (%lld est slots), GPU1 dense %.2f GiB (%lld est slots), combined %lld slots\n",
                     sl, vram_.dense / kGiB, (long long) (vram_.cached() - vram1_.cached()),
                     vram1_.dense / kGiB, (long long) vram1_.cached(), (long long) vram_.cached());
    } else {
        vram_ = ds_vram_plan(gguf_, desc_, opt_, free_vram0, engram_file_.get(), assumed ? 0 : vram_total());
        vram_.free_assumed = assumed;
        if (!vram_.fits()) {
            std::fputs(vram_.text().c_str(), stderr);
            fail("the dense tensors, caches and fixed buffers need " + std::to_string((vram_.fixed() + vram_.free_slots_bytes) >> 20) +
                 " MiB of VRAM, " + std::to_string(free_vram0 >> 20) + " MiB are free (nothing was allocated)");
        }
    }
    // 3. the dense tensors: one device block per active GPU, each tensor 256-aligned
    { ScopedDevice sd0(0); ok(cudaMalloc(&block_, vram_.dense), "cudaMalloc dense block gpu0"); }
    device_bytes_ = vram_.dense;
    if (opt_.split_layer > 0) {
        ScopedDevice sd1(1);
        ok(cudaMalloc(&block1_, vram1_.dense), "cudaMalloc dense block gpu1");
        device_bytes1_ = vram1_.dense;
    }
    auto dev_of_tensor = [&](const std::string& name) -> int {
        if (opt_.split_layer <= 0) return 0;
        const int l = tensor_layer_idx(name);
        if (l >= 0) return (l >= opt_.split_layer) ? 1 : 0;
        return 1;   // output_norm & output.weight live on GPU 1
    };
    std::map<std::string, DTensor> by_name;
    uint64_t at0 = 0, at1 = 0;
    for (const auto& s : ds_expected_tensors(desc_)) {
        if (s.group == DsGroup::Embed || s.group == DsGroup::EngramTable || s.group == DsGroup::Experts || s.group == DsGroup::NotLoaded) continue;
        const Tensor* t = gguf_.find(s.spec.name);
        if (!t) continue;
        const uint64_t ub = upload_bytes(s, *t);
        if (ub == 0) continue;   // GSQ engram_q / engram_k: folded into the gate below
        const int dev = dev_of_tensor(s.spec.name);
        ScopedDevice sd(dev);
        uint64_t& at = (dev == 1) ? at1 : at0;
        uint8_t* dst = (uint8_t*) (dev == 1 ? block1_ : block_) + at;
        DTensor d;
        d.data = dst;
        d.type = (int) t->type;
        d.ne0 = (int64_t) t->ne[0];
        d.ne1 = t->ne.size() > 1 ? (int64_t) t->ne[1] : 1;
        d.ne2 = t->ne.size() > 2 ? (int64_t) t->ne[2] : 1;
        if (t->ne.size() == 3 && s.spec.name.find("attn_output_a") != std::string::npos) {   // GSQ [a, b, c]: the rows of [a, b * c]
            d.ne1 = (int64_t) (t->ne[1] * t->ne[2]);
            d.ne2 = 1;
        }
        if (t->type == BF16 && s.group == DsGroup::Router) {   // the router kernels are F32: converted once, here
            std::vector<float> f32((size_t) t->elems());
            for (size_t i = 0; i < f32.size(); ++i) {
                uint16_t b;
                std::memcpy(&b, t->data + 2 * i, 2);
                f32[i] = bf16_to_f32(b);
            }
            ok(cudaMemcpy(dst, f32.data(), f32.size() * 4, cudaMemcpyHostToDevice), "upload " + t->name);
            d.type = (int) F32;
        } else {
            ok(cudaMemcpy(dst, t->data, t->bytes, cudaMemcpyHostToDevice), "upload " + t->name);
        }
        at += align256(ub);
        by_name[t->name] = d;
        uploaded_.emplace_back(t->name, d);
    }
    // GSQ: the Engram gate of each Engram layer, F32 = q * k (exact), uploaded after the dense tensors
    if (desc_.engram.separate_file)
        for (int64_t l : desc_.engram.layers) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            const Tensor *q = gguf_.find(pre + "engram_q.weight"), *k = gguf_.find(pre + "engram_k.weight");
            if (!q || !k || !q->data || !k->data) fail(pre + "engram_q / engram_k: missing or without data");
            const int64_t n = desc_.n_embd * desc_.hc_count;
            std::vector<float> gate((size_t) n);
            ds_engram_gate_from_qk(q->data, k->data, n, gate.data());
            const int dev = layer_dev(l);
            ScopedDevice sd(dev);
            uint64_t& at = (dev == 1) ? at1 : at0;
            uint8_t* dst = (uint8_t*) (dev == 1 ? block1_ : block_) + at;
            ok(cudaMemcpy(dst, gate.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "upload " + pre + "engram_gate");
            DTensor d;
            d.data = dst;
            d.type = (int) F32;
            d.ne0 = desc_.n_embd;
            d.ne1 = desc_.hc_count;
            d.ne2 = 1;
            at += align256((uint64_t) n * 4);
            by_name[pre + "engram_gate.weight"] = d;
            uploaded_.emplace_back(pre + "engram_gate.weight", d);
        }
    if (at0 != vram_.dense) fail("gpu0 uploads do not add up to the planned dense block");
    if (opt_.split_layer > 0 && at1 != vram1_.dense) fail("gpu1 uploads do not add up to the planned dense block");
    auto get = [&](int64_t l, const char* n) -> DTensor {
        auto it = by_name.find("blk." + std::to_string(l) + "." + n);
        return it == by_name.end() ? DTensor{} : it->second;
    };
    for (int64_t l = 0; l < desc_.n_layers; ++l) {
        DsLayerT L;
        L.attn_norm = get(l, "attn_norm.weight");
        L.attn_sinks = get(l, "attn_sinks.weight");
        L.q_a = get(l, "attn_q_a.weight");
        L.q_a_norm = get(l, "attn_q_a_norm.weight");
        L.q_b = get(l, "attn_q_b.weight");
        L.kv = get(l, "attn_kv.weight");
        L.kv_norm = get(l, "attn_kv_a_norm.weight");
        L.out_a = get(l, "attn_output_a.weight");
        L.out_b = get(l, "attn_output_b.weight");
        L.hc_attn_fn = get(l, "hc_attn_fn.weight");
        L.hc_attn_base = get(l, "hc_attn_base.weight");
        L.hc_attn_scale = get(l, "hc_attn_scale.weight");
        L.hc_ffn_fn = get(l, "hc_ffn_fn.weight");
        L.hc_ffn_base = get(l, "hc_ffn_base.weight");
        L.hc_ffn_scale = get(l, "hc_ffn_scale.weight");
        L.comp_kv = get(l, "attn_compressor_kv.weight");
        L.comp_norm = get(l, "attn_compressor_norm.weight");
        L.comp_gate = get(l, "attn_compressor_gate.weight");
        L.idx_k = get(l, "indexer.attn_k.weight");
        L.idx_k_norm = get(l, "indexer.k_norm.weight");
        L.idx_q_b = get(l, "indexer.attn_q_b.weight");
        L.idx_proj = get(l, "indexer.proj.weight");
        L.engram_kv = get(l, "engram_kv.weight");
        if (!L.engram_kv.data) L.engram_kv = get(l, "engram_wkv.weight");   // GSQ
        L.engram_gate = get(l, "engram_gate.weight");
        L.ffn_norm = get(l, "ffn_norm.weight");
        L.router = get(l, "ffn_gate_inp.weight");
        L.probs_bias = get(l, "exp_probs_b.bias");
        L.shexp_gate = get(l, "ffn_gate_shexp.weight");
        L.shexp_up = get(l, "ffn_up_shexp.weight");
        L.shexp_down = get(l, "ffn_down_shexp.weight");
        layers_.push_back(L);
    }
    output_norm_ = by_name.at("output_norm.weight");
    head_ = by_name.at("output.weight");
    // the token embedding: page-locked, read by the GPU through its device alias (as Model and GlmModel do)
    const Tensor& et = gguf_.at("token_embd.weight");
    ok(cudaHostAlloc(&embed_host_, et.bytes, cudaHostAllocMapped | cudaHostAllocPortable), "embedding pin");
    std::memcpy(embed_host_, et.data, et.bytes);
    void* dptr = nullptr;
    ok(cudaHostGetDevicePointer(&dptr, embed_host_, 0), "embedding alias");
    embed_dev_ = dptr;
    embed_type_ = (int) et.type;
    embed_row_ = et.bytes / et.ne[1];
    engram_ = DsEngram(gguf_, desc_, engram_file_.get());
    // the arena: every layer is MoE (arena layer = layer)
    if (!opt_.tarkh_experts.empty()) {
        arena_ = std::make_unique<ExpertArena>(gguf_, opt_.tarkh_experts, desc_.n_layers, desc_.n_expert, desc_.n_embd, desc_.n_ff_exp);
    } else {
        std::vector<std::string> prefix;
        for (int64_t l = 0; l < desc_.n_layers; ++l) prefix.push_back("blk." + std::to_string(l) + ".");
        arena_ = std::make_unique<ExpertArena>(gguf_, prefix, desc_.n_expert, desc_.n_embd, desc_.n_ff_exp);
    }
}

DsModel::~DsModel() {
    tier_.reset();
    arena_.reset();
    if (block1_) { ScopedDevice sd1(1); cudaFree(block1_); }
    if (block_) { ScopedDevice sd0(0); cudaFree(block_); }
    if (embed_host_) cudaFreeHost(embed_host_);
}

void DsModel::load_experts(int threads) {
    const TierOptions o = tier_options();
    ram_ = ds_ram_plan(desc_, opt_, *arena_, o, vram_, read_meminfo());
    std::fputs(ram_.text(vram_).c_str(), stderr);
    if (ram_.plan.refused) fail("RAM plan refused: " + ram_.plan.refusal + " (nothing was allocated for the experts)");
    if (ram_.plan.n_cold > 0) arena_->set_cold(ram_.plan.cold);
    ArenaLoadOptions lo;
    lo.threads = threads;
    lo.mode = o.load_mode;
    lo.floor_bytes = (uint64_t) std::max<int64_t>(0, o.floor_mib) << 20;
    lo.drop_cache = o.drop_cache;
    lo.pin_alloc = true;   // lead decision 2026-10-20: the DeepSeek default (margin 8 GiB, arena allocated pinned, ring first)
    // The staging ring (1 GiB, THP + pinned) is allocated BEFORE the arena: allocated after it, with ~10 GiB left and the
    // memory fragmented, its page faults and its pinning stalled in direct compaction for minutes (compact_fail 14M,
    // memory pressure full 85-95 %, 2026-10-20) whatever the margin. The tier reads nothing before the first window.
    if (arena_->has_cold()) {
        tier_ = std::make_unique<DiskTier>(*arena_, o);
        std::fprintf(stderr, "kurhah disk tier: %lld cold experts, %s, ring %d slots x %.2f MB (%.0f MB pinned), %d reads in flight (%d reserved for the critical ones)\n",
                     (long long) arena_->n_cold(), tier_->mode(), tier_->ring_slots(), tier_->slot_bytes() / 1e6,
                     tier_->ring_bytes() / 1e6, tier_->depth(), tier_->reserve());
    }
    arena_->load(lo);
    const ArenaLoadStats& s = arena_->load_stats();
    std::fprintf(stderr,
                 "kurhah arena: %.2f GiB of %lld resident experts in %.1f s (%.2f GB/s), %s%s; read from the files %.2f GiB; "
                 "MemAvailable %.1f GiB at start, %.1f GiB lowest (%d samples)\n",
                 arena_->bytes() / kGiB, (long long) (arena_->n_layer() * desc_.n_expert - arena_->n_cold()), s.ms / 1000.0,
                 arena_->bytes() / std::max(1.0, s.ms) / 1e6, s.mode == 0 ? "O_DIRECT" : s.mode == 1 ? "buffered + fadvise" : "mapped memcpy",
                 s.fell_back ? " (O_DIRECT refused: buffered fallback)" : "", s.disk_bytes / kGiB, s.available_start / kGiB,
                 s.min_available / kGiB, s.samples);
}

}  // namespace kurhah
