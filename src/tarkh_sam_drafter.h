// SPDX-License-Identifier: Apache-2.0
// TARKH001 Edit-Aware O(1) Suffix Automaton (SAM) Drafter for Kurhah DeepSeek-V4.1.
// Zero-VRAM, zero-compute host speculative drafting:
//   - O(1) amortized append/match via Suffix Automaton (handles arbitrary 64K-128K context!)
//   - Online Edit/Rename Rule Learning: when verifying a SAM draft fails at token `orig -> actual`
//     with surrounding context matching, learns the live rename rule (e.g. `foo -> bar` in refactoring)
//     and automatically rewrites future SAM proposals in O(1) without breaking exact verification!
//   - 100% lossless: every proposed token is verified by DsWindow's exact target forward pass.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace kurhah::tarkh {

struct SamDraftResult {
    int n = 0;                // number of proposed draft tokens (0..max_draft)
    int match_len = 0;        // matched suffix length at query point
    int n_rewrites = 0;       // how many tokens were rewritten by learned edit rules
    int32_t tok[8] = {};      // proposed token IDs
    float conf[8] = {};       // per-position estimated acceptance probability (feeds Hazard-K*)
};

struct SamStats {
    int64_t queries = 0;
    int64_t proposals = 0;
    int64_t drafted_tokens = 0;
    int64_t accepted_tokens = 0;
    int64_t edit_rewrites = 0;
    int64_t edit_rules_learned = 0;
};

class TarkhSamDrafter {
public:
    static constexpr int kMaxDraft = 7;  // DsWindow kMaxWindow = 8 (1 golden + up to 7 drafts)

    struct Options {
        int max_draft = 6;           // max tokens proposed per round (0 = disabled)
        int min_match = 3;           // minimum suffix match length to emit a proposal
        bool edit_aware = true;      // enable online rename/edit rule learning
        int max_states = 262144;     // caps SAM memory (~32 MB worst case for 128K ctx)
    };

    TarkhSamDrafter() : opt_() { reset(); }
    explicit TarkhSamDrafter(Options opt) : opt_(opt) { reset(); }

    void set_options(Options opt) { opt_ = opt; }
    const Options& options() const { return opt_; }
    bool enabled() const { return opt_.max_draft > 0; }

    void reset() {
        states_.clear();
        states_.reserve(4096);
        states_.push_back(State{});
        states_[0].link = -1;
        states_[0].len = 0;
        states_[0].end_pos = -1;
        tokens_.clear();
        tokens_.reserve(4096);
        last_state_ = 0;
        edit_rules_.clear();
        pending_orig_.clear();
        last_match_len_ = 0;
    }

    int64_t size() const { return (int64_t)tokens_.size(); }

    // Append a single committed token in O(1) amortized time.
    void push(int32_t tok) {
        if ((int)states_.size() + 4 >= opt_.max_states) {
            // Retain recent half of tokens and rebuild compact SAM cleanly
            const size_t keep = tokens_.size() / 2;
            std::vector<int32_t> tail(tokens_.end() - (std::ptrdiff_t)keep, tokens_.end());
            auto saved_rules = edit_rules_;
            reset();
            edit_rules_ = std::move(saved_rules);
            for (int32_t t : tail) push_raw(t);
        }
        push_raw(tok);
    }

    void push_batch(const int32_t* toks, int64_t n) {
        for (int64_t i = 0; i < n; ++i) push(toks[i]);
    }

    // Propose up to min(max_room, opt_.max_draft) draft tokens following the current conversation tail
    // (assuming `next_tok` is the golden token at position `size()`, NOT yet pushed or already pushed:
    //  pass `already_pushed = true` if `next_tok` is already the last element of tokens_).
    SamDraftResult propose(int32_t next_tok, int max_room, bool already_pushed = false) {
        SamDraftResult res;
        ++stats_.queries;
        pending_orig_.clear();
        if (!enabled() || max_room <= 0) return res;

        const int cap = std::min({max_room, opt_.max_draft, kMaxDraft});
        if (cap <= 0 || tokens_.empty()) return res;

        // Walk suffix automaton on a short recent window ending at `next_tok`
        // (excluding the very tail itself so we find an EARLIER occurrence!).
        const int64_t n_hist = (int64_t)tokens_.size();
        const int64_t search_limit = already_pushed ? (n_hist - 1) : n_hist;
        if (search_limit < opt_.min_match) return res;

        // Match longest suffix of [..., next_tok] that occurred at end_pos < search_limit
        // We walk backward up to 32 tokens from the query end, starting from root 0.
        const int max_q = (int)std::min<int64_t>(32, already_pushed ? n_hist : (n_hist + 1));
        int32_t qbuf[32];
        if (already_pushed) {
            for (int i = 0; i < max_q; ++i) qbuf[i] = tokens_[(size_t)(n_hist - max_q + i)];
        } else {
            for (int i = 0; i < max_q - 1; ++i) qbuf[i] = tokens_[(size_t)(n_hist - (max_q - 1) + i)];
            qbuf[max_q - 1] = next_tok;
        }

        // Longest suffix match via SAM traversal on qbuf[0..max_q-1]
        int cur = 0;
        int cur_len = 0;
        int best_state = -1;
        int best_len = 0;
        for (int i = 0; i < max_q; ++i) {
            const int32_t c = qbuf[i];
            while (cur != -1 && find_next(cur, c) == -1) {
                cur = states_[(size_t)cur].link;
                cur_len = (cur == -1) ? 0 : states_[(size_t)cur].len;
            }
            if (cur == -1) {
                cur = 0;
                cur_len = 0;
            } else {
                cur = find_next(cur, c);
                ++cur_len;
            }
            if (i == max_q - 1) {
                // Follow suffix links until we find an occurrence strictly BEFORE search_limit
                // (or use prev_pos when the state's latest end_pos IS the current tail)
                int st = cur;
                int slen = cur_len;
                while (st > 0 && slen >= opt_.min_match) {
                    const int ep = (states_[(size_t)st].end_pos < search_limit)
                                       ? states_[(size_t)st].end_pos
                                       : states_[(size_t)st].prev_pos;
                    if (ep >= 0 && ep + 1 < search_limit) {
                        best_state = st;
                        best_len = slen;
                        break;
                    }
                    st = states_[(size_t)st].link;
                    slen = (st > 0) ? states_[(size_t)st].len : 0;
                }
            }
        }

        if (best_state <= 0 || best_len < opt_.min_match) {
            last_match_len_ = 0;
            return res;
        }

        const int ep = (states_[(size_t)best_state].end_pos < search_limit)
                           ? states_[(size_t)best_state].end_pos
                           : states_[(size_t)best_state].prev_pos;
        if (ep < 0 || ep + 1 >= search_limit) return res;

        const int avail = (int)std::min<int64_t>(cap, search_limit - (ep + 1));
        if (avail <= 0) return res;

        res.match_len = best_len;
        last_match_len_ = best_len;
        res.n = avail;
        pending_orig_.resize((size_t)avail);

        // Base conditional confidence from match length (feeds Hazard-K*)
        const float base_p = std::min(0.96f, 0.55f + 0.06f * (float)std::min(best_len, 8));
        for (int k = 0; k < avail; ++k) {
            const int32_t orig = tokens_[(size_t)(ep + 1 + k)];
            pending_orig_[(size_t)k] = orig;
            int32_t prop = orig;
            float p_k = base_p * (1.0f - 0.03f * (float)k);
            if (opt_.edit_aware) {
                auto it = edit_rules_.find(orig);
                if (it != edit_rules_.end() && it->second.hits >= 1 && it->second.misses <= it->second.hits) {
                    prop = it->second.replacement;
                    ++res.n_rewrites;
                    ++stats_.edit_rewrites;
                    p_k *= 0.92f;
                }
            }
            res.tok[k] = prop;
            res.conf[k] = std::max(0.10f, std::min(0.98f, p_k));
        }

        ++stats_.proposals;
        stats_.drafted_tokens += res.n;
        return res;
    }

    // Observe target verification outcome:
    //   proposed[0..n_draft-1]: tokens proposed by propose()
    //   n_accepted: how many consecutive drafts matched target (0..n_draft)
    //   target_tok_at_reject: target's actual token at the first rejected position (if n_accepted < n_draft)
    void observe_outcome(const int32_t* proposed, int n_draft, int n_accepted, int32_t target_tok_at_reject) {
        stats_.accepted_tokens += n_accepted;
        if (!opt_.edit_aware || n_draft <= 0 || pending_orig_.empty()) return;

        // Reward any edit rule that succeeded in the accepted prefix
        for (int k = 0; k < n_accepted && k < (int)pending_orig_.size(); ++k) {
            if (proposed[k] != pending_orig_[(size_t)k]) {
                auto it = edit_rules_.find(pending_orig_[(size_t)k]);
                if (it != edit_rules_.end() && it->second.replacement == proposed[k]) {
                    it->second.hits = std::min(it->second.hits + 1, 16);
                }
            }
        }

        // Learn or update rename rule on mismatch (strong context match >= 4 tokens -> likely identifier rename)
        if (n_accepted < n_draft && n_accepted < (int)pending_orig_.size()) {
            const int32_t orig = pending_orig_[(size_t)n_accepted];
            const int32_t prop = proposed[n_accepted];
            if (prop != orig) {
                // Existing rule failed -> penalize & evict if unreliable
                auto it = edit_rules_.find(orig);
                if (it != edit_rules_.end()) {
                    ++it->second.misses;
                    if (it->second.misses > it->second.hits) edit_rules_.erase(it);
                }
            } else if (last_match_len_ >= 4 && target_tok_at_reject >= 0 && target_tok_at_reject != orig) {
                // Learn candidate edit rule `orig -> target_tok_at_reject`
                auto& rule = edit_rules_[orig];
                if (rule.replacement == target_tok_at_reject) {
                    rule.hits = std::min(rule.hits + 1, 16);
                } else {
                    rule.replacement = target_tok_at_reject;
                    rule.hits = 1;
                    rule.misses = 0;
                    ++stats_.edit_rules_learned;
                }
                if (edit_rules_.size() > 256) {
                    // Prune weakest rule
                    auto worst = edit_rules_.begin();
                    for (auto it = edit_rules_.begin(); it != edit_rules_.end(); ++it) {
                        if (it->second.hits - it->second.misses < worst->second.hits - worst->second.misses) worst = it;
                    }
                    edit_rules_.erase(worst);
                }
            }
        }
        pending_orig_.clear();
    }

    const SamStats& stats() const { return stats_; }
    size_t num_edit_rules() const { return edit_rules_.size(); }

private:
    struct Edge {
        int32_t tok;
        int32_t next;
    };

    struct State {
        int32_t link = -1;
        int32_t len = 0;
        int32_t end_pos = -1;   // latest occurrence position
        int32_t prev_pos = -1;  // second-latest occurrence position (enables self-tail exclusion!)
        std::vector<Edge> next; // small fanout (typically 1-3 edges per state -> cache-friendly linear scan)
    };

    struct EditRule {
        int32_t replacement = -1;
        int32_t hits = 0;
        int32_t misses = 0;
    };

    int find_next(int st, int32_t tok) const {
        for (const auto& e : states_[(size_t)st].next) {
            if (e.tok == tok) return e.next;
        }
        return -1;
    }

    void set_next(int st, int32_t tok, int dst) {
        for (auto& e : states_[(size_t)st].next) {
            if (e.tok == tok) { e.next = dst; return; }
        }
        states_[(size_t)st].next.push_back(Edge{tok, dst});
    }

    void update_pos(int st, int32_t pos) {
        auto& s = states_[(size_t)st];
        if (s.end_pos != pos) {
            if (s.end_pos > s.prev_pos) s.prev_pos = s.end_pos;
            s.end_pos = pos;
        }
    }

    void push_raw(int32_t tok) {
        const int32_t pos = (int32_t)tokens_.size();
        tokens_.push_back(tok);

        const int cur = (int)states_.size();
        states_.push_back(State{});
        states_[(size_t)cur].len = states_[(size_t)last_state_].len + 1;
        states_[(size_t)cur].end_pos = pos;
        states_[(size_t)cur].prev_pos = -1;

        int p = last_state_;
        while (p != -1 && find_next(p, tok) == -1) {
            set_next(p, tok, cur);
            p = states_[(size_t)p].link;
        }
        if (p == -1) {
            states_[(size_t)cur].link = 0;
        } else {
            const int q = find_next(p, tok);
            if (states_[(size_t)p].len + 1 == states_[(size_t)q].len) {
                states_[(size_t)cur].link = q;
            } else {
                const int clone = (int)states_.size();
                states_.push_back(states_[(size_t)q]);
                states_[(size_t)clone].len = states_[(size_t)p].len + 1;
                while (p != -1 && find_next(p, tok) == q) {
                    set_next(p, tok, clone);
                    p = states_[(size_t)p].link;
                }
                states_[(size_t)q].link = clone;
                states_[(size_t)cur].link = clone;
            }
        }
        // Propagate latest/second-latest occurrence up short suffix chain (bounded to 16 hops -> O(1))
        int up = states_[(size_t)cur].link;
        for (int hop = 0; hop < 16 && up > 0; ++hop) {
            update_pos(up, pos);
            up = states_[(size_t)up].link;
        }
        last_state_ = cur;
    }

    Options opt_;
    std::vector<State> states_;
    std::vector<int32_t> tokens_;
    int last_state_ = 0;
    std::unordered_map<int32_t, EditRule> edit_rules_;
    std::vector<int32_t> pending_orig_;
    int last_match_len_ = 0;
    SamStats stats_;
};

}  // namespace kurhah::tarkh
