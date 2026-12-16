// Kurhah: the DSpark verify budget (DeepInfer's rule, docs/DEEPINFER-ETUDE.fr.md section 2.2, mtp_varlen.hpp:150-267),
// with Kurhah's own cost model of a verify window (docs/DEEPINFER-ETUDE.fr.md section 2.3).
//
// Host arithmetic only, no GPU. For one sequence (one golden token, which is always kept) and a drafter that proposes
// n_draft tokens with per-position acceptance confidences c_1..c_n:
//   a_k = c_1 * ... * c_k                         (cumulative acceptance: a position is kept only after the ones before)
//   B = window rows verified (1 .. 1 + n_draft),
//   E(B) = 1 + sum_{k=1}^{B-1} a_k                (expected tokens emitted by a window of B rows)
//   T(B) = t_fixed + t_miss * misses * u(B)       (ms per window: the expert-union bytes that miss the VRAM cache)
//   B* = argmax_B E(B) / T(B)                     (ties: the smaller window)
// u(B) is the expert union of a B-row window relative to one token (measured: u(2)=1.6, u(3)=2.2, u(4)=2.6; the
// values for B >= 5 are NOT measured and are extrapolated by the caller's table). Defaults: t_fixed = 7 ms,
// t_miss = 0.43 ms, misses = 60 per token (the measurements of the owner, 2026-10-20). All of these are configuration,
// not constants of the arithmetic: the chosen window never changes a verified token (the verify rows equal the one-token
// path), it only sets how many drafts are checked.
#pragma once

#include <string>
#include <vector>

namespace kurhah {

struct DsparkCost {
    double t_fixed_ms = 7.0;      // everything that is not the expert misses
    double t_miss_ms = 0.43;      // one missed expert copied over PCIe
    double misses = 60.0;         // missed experts per one-token step
    // union multiplier u(B) for window rows B = 1, 2, ...; index B - 1. Rows beyond the table reuse its last value.
    // u(1..4) measured; u(5..8) = ESTIMATE (2.6 + 0.4 per row, not measured: measure the union for B = 5, 6 before relying on it).
    std::vector<double> union_mult = {1.0, 1.6, 2.2, 2.6, 3.0, 3.4, 3.8, 4.2};

    double union_of(int rows) const;
    double window_ms(int rows) const;  // T(B)
};

// Parses "t_fixed,t_miss,misses,u2,u3,..." (u1 is always 1). Returns false (and leaves *out unchanged) on bad input.
bool parse_dspark_cost(const std::string& spec, DsparkCost* out);

struct DsparkChoice {
    int drafts = 0;               // drafts to verify: B* - 1
    int rows = 1;                 // B*
    double expected_tokens = 1.0; // E(B*)
    double window_ms = 0.0;       // T(B*)
    double tokens_per_ms = 0.0;   // E(B*) / T(B*)
};

// conf: n_draft acceptance probabilities in draft order (values outside [0, 1] and NaN are clamped to [0, 1] / 0).
// Returns the B* of the rule above; n_draft = 0 gives drafts = 0.
DsparkChoice dspark_choose_budget(const float* conf, int n_draft, const DsparkCost& cost);

}  // namespace kurhah
