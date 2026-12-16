// Kurhah: the guarded n-gram (lookup) drafter of the MoE engines (Qwen3.8-Flash-Next, Ornith), the port of the lookup half of
// q35d_draft.* (Qwen3.8-27B). It only PROPOSES tokens: the verify window decides each one, so greedy decoding returns the
// tokens of plain decoding whatever is proposed. A pure function of the conversation's tokens (and of the NextN/MTP first
// draft, itself deterministic): two runs draft the same tokens.
//
// Use: before each window, propose() with the conversation's committed tokens `conv`, the window's first token `next` and the
// NextN drafter's first draft (or -1). If it returns >= 2 tokens they replace the NextN chain (the NextN block still ran its
// observe step: its state follows the conversation either way). After the verify, accepted(drafted, kept_drafts).
#pragma once
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace kurhah {

struct LookupDraftOptions {
    int max_len = 0;       // the most tokens a lookup window drafts (0: off; at most 7, the window's 8 rows)
    int ngram = 8;         // the index: n-grams of this many tokens, the most recent occurrence kept
    // guard: the earlier occurrence must match the conversation's tail over >= min_match tokens (checked backwards, up to 64)
    // and the NextN first draft must agree, or over >= 2 * min_match tokens whatever the NextN says
    int min_match = 12;
    int cool = 4;          // a lookup window keeping fewer than 2 drafts switches the lookup off for this many windows
    // overrides from the environment: KURHAH_LOOKUP_GUARD_MIN / _COOL / _N
    static LookupDraftOptions from_env(int max_len);
};

class LookupDrafter {
public:
    explicit LookupDrafter(const LookupDraftOptions& o) : o_(o) {}
    bool on() const { return o_.max_len > 0; }
    const LookupDraftOptions& options() const { return o_; }
    void reset();
    // Proposes up to `room` tokens after `next`; `first` = the NextN block's first draft after `next` (-1: none). Returns the
    // count (0: no lookup this window; the caller keeps the NextN drafts).
    int propose(const std::vector<int32_t>& conv, int32_t next, int first, int room, int32_t* out);
    // after the verify of a window whose drafts came from propose() (was_lookup) or not: `kept` drafts were kept
    void accepted(bool was_lookup, int kept);
    int64_t windows = 0, drafted = 0, kept_total = 0;   // counted by the caller (windows, drafted) and accepted() (kept)

private:
    int find(const std::vector<int32_t>& conv, int32_t next, int room, int32_t* out, int* match);
    LookupDraftOptions o_;
    int cool_ = 0;
    std::unordered_map<uint64_t, int64_t> grams_;   // hash of the n-gram ending at i -> i + 1
    int64_t indexed_ = 0;
    uint64_t first_ = 0;
};

}  // namespace kurhah
