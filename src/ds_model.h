// Kurhah: the deepseek41 model (DeepSeek-V4.1-Flash-1017) on one GPU - the loader only (piece 1 of
// docs/DEEPSEEK-V41-PLAN.fr.md §6). Nothing here computes a layer.
//
//   DsDesc::from(gguf)      the description, from the metadata only: geometry, routing constants, the CSA roles of every
//                           layer (compress ratio, KV / top-k source, compressor and indexer owners, the candidate layer),
//                           the Engram (ple.*) keys, the DSpark keys (its tensors live in a separate file: absent here).
//   ds_expected_tensors     every tensor the file must carry for that description (names, ggml dims, allowed types),
//                           compared with the file by check_tensors (model_desc.h) BEFORE any allocation.
//   ds_vram_plan            the VRAM plan from the headers: dense tensors by group, the KV / indexer caches, the miss
//                           staging and the fixed buffers (each its own line), then the expert cache with its slots per
//                           layer, sized per layer (a layer's slot is its own blob, never the largest one).
//   ds_ram_plan             the RAM plan (ram_plan.h): budget = MemAvailable - 24 GiB (lead rule), capped by the cgroup;
//                           fixed buffers apart from the resident experts; the Engram table is never in the budget (it
//                           stays on the NVMe, rows read by token-derived indices, DsEngram).
//   DsEngram                the Engram n-gram rows of a token (hash transcribed from llama.cpp, see ds_model.cpp) and their
//                           raw bytes from the mapped table, with a page prefetch as the Qwen PLE path does.
//   DsModel                 the plans, then the uploads: the dense tensors in ONE device block (its size is the plan's
//                           dense line), the token embedding pinned in host memory, the routed experts in an ExpertArena
//                           (load_experts: RAM plan printed and checked first, then the cold experts to the disk tier).
//
// Labels in the printed plans: [headers] read from the GGUF, [EST] computed here from the geometry, [HYP] an allowance
// not measured yet, [assumed] a value given on the command line instead of the machine's.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "arena.h"
#include "disk_tier.h"
#include "ds_desc.h"    // DsDesc, DsEngram, the tensor table
#include "gguf.h"
#include "model.h"        // DTensor
#include "ram_plan.h"
#include "vram_budget.h"

namespace kurhah {

// ------------------------------------------------------------------------------------------------ plans

struct DsOptions {
    int64_t max_cells = 65536;        // context the KV / indexer caches are sized for
    int window_rows = 8;              // decode window rows (miss staging, scratch)
    int kv_bytes = 2;                 // bytes per cached latent / index-key value (F16, as llama.cpp's default)
    // the reserve left after the cache fill: -1 the window's runtime estimate (vram_budget.h: floor, graphs, the prompt path's
    // kernels and cuBLAS handle; the window measures what it can at the fill), >= 0 this many MiB (--reserve-mib)
    int64_t vram_reserve_mib = -1;
    bool fast_prompt = false;         // the fast prompt path (its cuBLAS handle is in the reserve)
    int64_t window_misc_mib = 300;    // [HYP] window buffers (4 HC streams, q 64 x 512, logits), scratch
    int free_slots_per_layer = 8;     // ExpertCache: spare_per_layer 6 + land_misses 2 (land_per_layer 0)
    double free_vram_gib = -1;        // > 0: this instead of cudaMemGetInfo (kurhah-ds-inspect, tests)
    std::string cache_quota;          // optional: one VRAM slot count per layer (scaled to the bytes available)
    std::string profile;              // optional: CHRP ranking (layer, expert) best first (docs/PROFIL-EXPERTS.fr.md, tools/ds_profile_seed.py)
    // RAM
    double ram_headroom_gib = 8;      // the automatic RAM budget leaves this much MemAvailable (lead 2026-10-20: 8 GiB; the owner's 1 GiB target stalls in compaction, see reports/measurements/2026-10-20-ds41-speed)
    double ram_budget_gib = -1;       // > 0: fixed budget instead of the automatic one
    double mem_available_gib = -1;    // > 0: assume this MemAvailable (kurhah-ds-inspect)
    double cgroup_free_gib = -1;      // > 0: assume this room under the cgroup's memory.max (gpu_run.sh: 112G); 0: no cgroup
    // Maya-XS (DsEngramDesc::layer_tables): the files that carry blk.N.engram_embd.weight, as they are (--engram-file). Empty: the
    // directory of the first shard is scanned for them (ds_open_engram_siblings). Ignored by the other conventions.
    std::vector<std::string> engram_files;
    std::string tarkh_experts;
    int split_layer = 0;   // 0: single GPU; >0 (e.g. 20): 2-GPU layer-split (GPU0: 0..split-1, GPU1: split..NL-1 + head)  // optional: TKEX0001 TARKH001 TVQ routed-expert sidecar path
};

struct DsVramPlan {
    DsOptions opt;
    // dense bytes by group (uploaded to the device), from the headers
    uint64_t group[(int) DsGroup::Count_] = {};
    uint64_t dense = 0;               // device block: the uploaded tensors, each 256-aligned
    uint64_t embed_host = 0, engram_table = 0, not_loaded = 0, experts_total = 0;
    // caches and buffers [EST]
    uint64_t kv_window = 0, kv_comp = 0, kv_index = 0, comp_state = 0, idx_scratch = 0, staging = 0, misc = 0, reserve = 0;
    int64_t comp_rows = 0, index_rows = 0;   // compressed rows held over the kv owners at max_cells
    uint64_t kv_3p_scaled = 0;        // unsloth#293's measured 190 MiB at 32 k (F16), scaled linearly: printed beside, not used
    uint64_t free_vram = 0, total_vram = 0;
    bool free_assumed = false;
    VramRuntime runtime;              // the reserve's lines [EST] (the window measures them again at the fill)
    // the expert cache
    std::vector<uint64_t> blob;       // per layer: one expert's bytes
    std::vector<uint64_t> slot;       // per layer: its VRAM slot (blob 256-aligned, ExpertCache's layout)
    std::vector<int> slots;           // per layer: cached experts
    uint64_t free_slots_bytes = 0;    // spare + landing slots of every layer
    uint64_t cache_used = 0;          // bytes of the cached experts' slots
    std::string slot_rule;            // how the per-layer counts were chosen
    uint64_t kv() const { return kv_window + kv_comp + kv_index + comp_state; }
    uint64_t fixed() const { return dense + kv() + idx_scratch + staging + misc + reserve; }
    bool fits() const { return fixed() + free_slots_bytes <= free_vram; }
    uint64_t cache_bytes() const { return fits() ? free_vram - fixed() - free_slots_bytes : 0; }
    int64_t cached() const { int64_t n = 0; for (int s : slots) n += s; return n; }
    std::string text() const;
};
// The prompt path's device bytes outside the region it borrows from the cache (kernels loaded on first use; the fast path's
// cuBLAS handle and kernels too) [EST from the Qwen and Ornith measures], and one window graph's instantiation (the plan's
// estimate before the window measures it).
uint64_t ds_prompt_kernels_bytes(bool fast);
constexpr uint64_t kDsGraphEst = 14ull << 20;
// table: the GSQ engram file or the Maya-XS sibling files (the Engram tables are sized and counted there); nullptr for Unsloth. total_vram: the card's memory
// (the reserve's floor is a share of it); 0: free_vram stands for it
DsVramPlan ds_vram_plan(const Gguf& g, const DsDesc& d, const DsOptions& o, uint64_t free_vram, const Gguf* table = nullptr,
                        uint64_t total_vram = 0, int64_t l_begin = 0, int64_t l_end = -1);

struct DsRamSummary {
    uint64_t mem_available = 0, cgroup_free = 0, budget = 0;
    bool assumed = false;
    std::string rule;
    RamPlan plan;
    std::vector<int> ram;             // per layer: experts resident in the RAM at load
    std::vector<int> neither;         // per layer [EST]: in neither the RAM nor the VRAM once the exclusive tier has filled
    uint64_t neither_bytes = 0, vram_bytes = 0;
    int64_t n_neither = 0;
    std::string text(const DsVramPlan& v) const;
};
// The RAM plan for the arena (its blob and ring sizes), the VRAM plan's slots (the exclusive tier's complement), and
// the machine's memory (or the options' assumed figures).
DsRamSummary ds_ram_plan(const DsDesc& d, const DsOptions& o, const ExpertArena& arena, const TierOptions& tier,
                         const DsVramPlan& v, const MemInfo& mem);
// The ranking the plans use: the CHRP profile when given, else layers interleaved by expert id (uniform, said in the plan)
std::vector<std::pair<uint16_t, uint16_t>> ds_rank(const DsDesc& d, const std::string& profile);

// ------------------------------------------------------------------------------------------------ the model

struct DsLayerT {
    DTensor attn_norm, attn_sinks, q_a, q_a_norm, q_b, kv, kv_norm, out_a, out_b;
    DTensor hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
    DTensor comp_kv, comp_norm, comp_gate, idx_k, idx_k_norm;   // kv owners (comp_gate: ratio > 1)
    DTensor idx_q_b, idx_proj;                                  // index owners
    DTensor engram_kv, engram_gate;                             // Engram layers
    DTensor ffn_norm, router, probs_bias, shexp_gate, shexp_up, shexp_down;
};

class DsModel {
public:
    // Opens every shard, describes, checks the tensor table and the VRAM plan (refused before any allocation), then
    // uploads the dense tensors (one block), pins the token embedding and builds the expert arena (not loaded).
    explicit DsModel(const std::string& first_shard, const DsOptions& opt = DsOptions{});
    ~DsModel();
    DsModel(const DsModel&) = delete;
    DsModel& operator=(const DsModel&) = delete;

    // The RAM plan (printed first; a refused plan throws before the arena is allocated), the arena load, the disk tier
    // for the cold experts.
    void load_experts(int threads);
    void set_tier(const TierOptions& o) { tier_opts_ = o; tier_set_ = true; }
    TierOptions tier_options() const;
    DiskTier* tier() const { return tier_.get(); }
    const DsRamSummary& ram() const { return ram_; }

    const Gguf& gguf() const { return gguf_; }
    const DsDesc& desc() const { return desc_; }
    const DsVramPlan& vram() const { return vram_; }
    const DsVramPlan& vram1() const { return vram1_; }
    int split_layer() const { return opt_.split_layer; }
    bool is_split() const { return opt_.split_layer > 0; }
    int layer_dev(int64_t l) const { return (opt_.split_layer > 0 && l >= opt_.split_layer) ? 1 : 0; }
    int head_dev() const { return opt_.split_layer > 0 ? 1 : 0; }
    uint64_t device_bytes_gpu(int g) const { return g == 1 ? device_bytes1_ : device_bytes_; }
    const DsLayerT& layer(int64_t l) const { return layers_[(size_t) l]; }
    const DTensor& output_norm() const { return output_norm_; }
    const DTensor& head() const { return head_; }
    const void* embed_table() const { return embed_dev_; }   // device alias of the pinned table
    int embed_type() const { return embed_type_; }
    size_t embed_row_bytes() const { return embed_row_; }
    const DsEngram& engram() const { return engram_; }
    const Gguf* engram_file() const { return engram_file_.get(); }   // GSQ: the engram file; Maya-XS: its sibling files (one Gguf); nullptr for Unsloth
    const ExpertArena& experts() const { return *arena_; }
    uint64_t device_bytes() const { return device_bytes_; }   // the dense block's size
    // every uploaded tensor: (name, device tensor), for the byte check
    const std::vector<std::pair<std::string, DTensor>>& uploaded() const { return uploaded_; }

private:
    Gguf gguf_;
    std::unique_ptr<Gguf> engram_file_;   // GSQ: the Engram tables (deepseek41.engram.file, next to the first shard); Maya-XS: the sibling files
    DsDesc desc_;
    DsOptions opt_;
    DsVramPlan vram_;
    DsVramPlan vram1_;
    std::vector<DsLayerT> layers_;
    DTensor output_norm_, head_;
    void* block_ = nullptr;
    void* block1_ = nullptr;
    uint64_t device_bytes_ = 0;
    uint64_t device_bytes1_ = 0;
    void* embed_host_ = nullptr;
    const void* embed_dev_ = nullptr;
    int embed_type_ = -1;
    size_t embed_row_ = 0;
    DsEngram engram_;
    std::unique_ptr<ExpertArena> arena_;
    std::unique_ptr<DiskTier> tier_;
    TierOptions tier_opts_;
    bool tier_set_ = false;
    DsRamSummary ram_;
    std::vector<std::pair<std::string, DTensor>> uploaded_;
};

}  // namespace kurhah
