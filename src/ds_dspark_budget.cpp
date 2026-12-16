// Kurhah: the DSpark verify budget (see ds_dspark_budget.h). Host arithmetic in double, fixed order: deterministic.
#include "ds_dspark_budget.h"

#include <cmath>
#include <cstdlib>
#include <sstream>

namespace kurhah {

double DsparkCost::union_of(int rows) const {
    if (union_mult.empty()) return 1.0;
    int i = rows < 1 ? 0 : rows - 1;
    if (i >= (int) union_mult.size()) i = (int) union_mult.size() - 1;
    return union_mult[(size_t) i];
}

double DsparkCost::window_ms(int rows) const { return t_fixed_ms + t_miss_ms * misses * union_of(rows); }

bool parse_dspark_cost(const std::string& spec, DsparkCost* out) {
    std::vector<double> v;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        char* end = nullptr;
        double x = std::strtod(item.c_str(), &end);
        if (end == item.c_str() || *end != '\0' || !std::isfinite(x) || x < 0.0) return false;
        v.push_back(x);
    }
    if (v.size() < 4) return false;  // fixed, miss, misses and at least u(2)
    DsparkCost c;
    c.t_fixed_ms = v[0];
    c.t_miss_ms = v[1];
    c.misses = v[2];
    c.union_mult.assign(1, 1.0);
    for (size_t i = 3; i < v.size(); ++i) {
        if (v[i] < 1.0) return false;  // a union never has fewer expert bytes than one token
        c.union_mult.push_back(v[i]);
    }
    *out = c;
    return true;
}

DsparkChoice dspark_choose_budget(const float* conf, int n_draft, const DsparkCost& cost) {
    if (n_draft < 0) n_draft = 0;
    // cumulative acceptance a_k, k = 1..n_draft
    std::vector<double> a((size_t) n_draft);
    double run = 1.0;
    for (int k = 0; k < n_draft; ++k) {
        double c = (double) conf[k];
        if (!(c >= 0.0)) c = 0.0;  // NaN and negatives
        if (c > 1.0) c = 1.0;
        run *= c;
        a[(size_t) k] = run;
    }

    DsparkChoice best;
    best.rows = 1;
    best.drafts = 0;
    best.expected_tokens = 1.0;
    best.window_ms = cost.window_ms(1);
    best.tokens_per_ms = best.expected_tokens / best.window_ms;

    double e = 1.0;  // E(B) for B = 1
    for (int B = 2; B <= n_draft + 1; ++B) {
        e += a[(size_t) (B - 2)];  // the (B-1)-th draft joins the window
        double t = cost.window_ms(B);
        double rate = e / t;
        if (rate > best.tokens_per_ms) {  // strict: ties keep the smaller window
            best.rows = B;
            best.drafts = B - 1;
            best.expected_tokens = e;
            best.window_ms = t;
            best.tokens_per_ms = rate;
        }
    }
    return best;
}

}  // namespace kurhah
