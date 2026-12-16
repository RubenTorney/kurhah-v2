// SPDX-License-Identifier: Apache-2.0
// TARKH001 Online Hazard-K* Adaptive Speculative Verify Budget for Kurhah DeepSeek-V4.1.
// Upgrades static `DsparkCost` with:
//   1. Per-position empirical conditional survival `h_k = P(accept_k | accepted_0..k-1)` with exponential decay.
//   2. Live EMA wall-time cost curve `T_ema(B)` for B = 1..8 updated ONLY on clean zero-NVMe-spill windows
//      (`disk_read_bytes == 0` guard, preventing cold-NVMe spikes from collapsing verify budget!).
//   3. UCB staleness bonus so larger `B` never gets permanently starved after a transient rejection burst.
//   4. Exact throughput-maximizing selection: B* = argmax_{B=1..1+n} E_blended[accepted(B)] / T_ema(B).
// Zero effect on generated tokens (verify rows remain 100% bit-identical to B=1).
#pragma once

#include "ds_dspark_budget.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace kurhah::tarkh {

class TarkhHazardBudget {
public:
    static constexpr int kMaxRows = 8;
    static constexpr int kMaxDraft = kMaxRows - 1;

    struct Options {
        bool enabled = true;
        double decay = 0.94;             // recency decay for hazard trials/successes
        double cost_ema = 0.15;          // EMA alpha for measured window_ms(B)
        double ucb_c = 0.08;             // gentle UCB bonus on stale B to prevent trap at B=1
        double prior_weight = 4.0;       // pseudo-count weight anchoring drafter prior conf[k]
    };

    explicit TarkhHazardBudget(const DsparkCost& init_cost = DsparkCost{}) : opt_(), base_cost_(init_cost) {
        reset(init_cost);
    }
    TarkhHazardBudget(const DsparkCost& init_cost, Options opt) : opt_(opt), base_cost_(init_cost) {
        reset(init_cost);
    }

    void reset(const DsparkCost& init_cost) {
        base_cost_ = init_cost;
        total_rounds_ = 0;
        clean_cost_updates_ = 0;
        skipped_nvme_updates_ = 0;
        for (int b = 1; b <= kMaxRows; ++b) {
            t_ema_[b] = std::max(0.5, base_cost_.window_ms(b));
            b_last_used_[b] = 0;
            b_samples_[b] = 0;
        }
        for (int k = 0; k < kMaxDraft; ++k) {
            haz_succ_[k] = 0.0;
            haz_trials_[k] = 0.0;
        }
    }

    // Choose optimal verify window rows B* in [1, 1 + n_draft] given drafter's per-position conf[0..n_draft-1].
    // If `conf == nullptr`, uses pure empirical hazard (useful for uniform/SAM drafting).
    DsparkChoice choose(const float* conf, int n_draft) const {
        DsparkChoice best;
        best.rows = 1;
        best.drafts = 0;
        best.expected_tokens = 1.0;
        best.window_ms = t_ema_[1];
        best.tokens_per_ms = 1.0 / std::max(0.1, t_ema_[1]);

        if (n_draft <= 0) return best;
        if (!opt_.enabled) return dspark_choose_budget(conf, n_draft, base_cost_);

        const int nd = std::min(n_draft, kMaxDraft);
        double surv = 1.0;
        double exp_tok = 1.0;
        double best_score = best.tokens_per_ms;

        for (int k = 0; k < nd; ++k) {
            const double prior_p = (conf && !std::isnan(conf[k]))
                                       ? std::max(0.0, std::min(1.0, (double)conf[k]))
                                       : std::max(0.15, 0.72 - 0.06 * k);
            // Empirical Bayes blend: (prior_weight * prior_p + haz_succ[k]) / (prior_weight + haz_trials[k])
            const double h_k = (opt_.prior_weight * prior_p + haz_succ_[k]) /
                               (opt_.prior_weight + haz_trials_[k]);
            surv *= std::max(0.0, std::min(1.0, h_k));
            exp_tok += surv;

            const int B = k + 2;
            const double t_ms = std::max(0.25, t_ema_[B]);
            const double tps = exp_tok / t_ms;

            // Gentle UCB staleness bonus only when B hasn't been tried for many rounds
            const int64_t stale = std::max<int64_t>(0, total_rounds_ - b_last_used_[B]);
            const double ucb = (total_rounds_ >= 8 && stale > 8)
                                   ? (opt_.ucb_c * std::sqrt(std::log((double)stale) / (1.0 + (double)b_samples_[B])))
                                   : 0.0;
            const double score = tps * (1.0 + ucb);
            if (score > best_score + 1e-12) {
                best_score = score;
                best.rows = B;
                best.drafts = B - 1;
                best.expected_tokens = exp_tok;
                best.window_ms = t_ms;
                best.tokens_per_ms = tps;
            }
        }
        return best;
    }

    // Observe the actual verify window result:
    //   rows_used: B in [1..8]
    //   n_accepted: number of accepted draft tokens in [0..rows_used-1]
    //   window_ms: measured wall-clock time of the verify window (ms)
    //   cold_disk_bytes: bytes read from NVMe DiskTier during this window (0 = clean RAM/VRAM window)
    void observe(int rows_used, int n_accepted, double window_ms, uint64_t cold_disk_bytes = 0) {
        ++total_rounds_;
        const int B = std::max(1, std::min(kMaxRows, rows_used));
        b_last_used_[B] = total_rounds_;

        // 1. Update conditional survival hazards for positions reached (0 .. min(n_accepted, B-2))
        const int nd = B - 1;
        for (int k = 0; k < nd; ++k) {
            if (k > n_accepted) break;  // conditional on 0..k-1 surviving!
            haz_trials_[k] = haz_trials_[k] * opt_.decay + 1.0;
            haz_succ_[k]   = haz_succ_[k]   * opt_.decay + ((k < n_accepted) ? 1.0 : 0.0);
        }

        // 2. Update measured window_ms(B) ONLY on clean zero-NVMe-spill windows (guards against disk latency poisoning!)
        if (cold_disk_bytes > 0) {
            ++skipped_nvme_updates_;
            return;
        }
        if (window_ms > 0.1 && window_ms < 5000.0) {
            const double alpha = (b_samples_[B] == 0) ? 0.5 : opt_.cost_ema;
            t_ema_[B] = (1.0 - alpha) * t_ema_[B] + alpha * window_ms;
            ++b_samples_[B];
            ++clean_cost_updates_;
            // Enforce soft monotonicity: T(B+1) >= 0.95 * T(B) so noise never inverts cost ordering
            for (int j = B + 1; j <= kMaxRows; ++j) {
                if (b_samples_[j] == 0) {
                    const double ratio = base_cost_.window_ms(j) / std::max(0.1, base_cost_.window_ms(B));
                    t_ema_[j] = t_ema_[B] * ratio;
                } else if (t_ema_[j] < t_ema_[j - 1] * 0.95) {
                    t_ema_[j] = t_ema_[j - 1] * 0.95;
                }
            }
        }
    }

    double ema_ms(int rows) const {
        return t_ema_[std::max(1, std::min(kMaxRows, rows))];
    }
    double empirical_hazard(int k) const {
        if (k < 0 || k >= kMaxDraft || haz_trials_[k] < 1e-9) return -1.0;
        return haz_succ_[k] / haz_trials_[k];
    }
    int64_t total_rounds() const { return total_rounds_; }
    int64_t clean_cost_updates() const { return clean_cost_updates_; }
    int64_t skipped_nvme_updates() const { return skipped_nvme_updates_; }

private:
    Options opt_;
    DsparkCost base_cost_;
    double t_ema_[kMaxRows + 1] = {};
    int64_t b_last_used_[kMaxRows + 1] = {};
    int64_t b_samples_[kMaxRows + 1] = {};
    double haz_succ_[kMaxDraft] = {};
    double haz_trials_[kMaxDraft] = {};
    int64_t total_rounds_ = 0;
    int64_t clean_cost_updates_ = 0;
    int64_t skipped_nvme_updates_ = 0;
};

}  // namespace kurhah::tarkh
