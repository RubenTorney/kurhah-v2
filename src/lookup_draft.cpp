#include "lookup_draft.h"

#include <algorithm>
#include <cstdlib>

namespace kurhah {

LookupDraftOptions LookupDraftOptions::from_env(int max_len) {
    LookupDraftOptions o;
    o.max_len = std::clamp(max_len, 0, 7);
    if (const char* v = std::getenv("KURHAH_LOOKUP_GUARD_MIN")) o.min_match = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("KURHAH_LOOKUP_GUARD_COOL")) o.cool = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("KURHAH_LOOKUP_GUARD_N")) o.ngram = std::clamp(std::atoi(v), 1, 16);
    return o;
}

void LookupDrafter::reset() {
    grams_.clear();
    indexed_ = 0;
    first_ = 0;
    cool_ = 0;
}

namespace {
uint64_t gram_hash(const int32_t* t, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; ++i) {
        h ^= (uint64_t) (uint32_t) t[i] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 1099511628211ull;
    }
    return h;
}
}  // namespace

int LookupDrafter::find(const std::vector<int32_t>& conv, int32_t next, int room, int32_t* out, int* match) {
    *match = 0;
    const int g = std::clamp(o_.ngram, 1, 16);
    const int64_t nc = (int64_t) conv.size();
    if (room <= 0 || nc + 1 <= g) return 0;
    if (nc < indexed_ || (nc > 0 && (uint64_t) (uint32_t) conv[0] + 1 != first_)) {   // another conversation
        grams_.clear();
        indexed_ = 0;
    }
    first_ = nc > 0 ? (uint64_t) (uint32_t) conv[0] + 1 : 0;
    for (int64_t e = std::max<int64_t>(indexed_, g - 1); e < nc; ++e) grams_[gram_hash(&conv[(size_t) (e - g + 1)], g)] = e + 1;
    indexed_ = std::max<int64_t>(indexed_, nc);
    int32_t q[16];
    for (int i = 0; i < g - 1; ++i) q[i] = conv[(size_t) (nc - (g - 1) + i)];
    q[g - 1] = next;
    const auto it = grams_.find(gram_hash(q, g));
    if (it == grams_.end()) return 0;
    const int64_t c = it->second;   // continuation position in conv + [next]
    for (int i = 0; i < g; ++i) {   // a hash collision is not a match
        const int64_t p = c - g + i;
        const int32_t v = p < nc ? conv[(size_t) p] : next;
        if (p < 0 || v != q[i]) return 0;
    }
    int m = g;
    while (m < 64) {
        const int64_t a = c - 1 - m, b = nc - m;
        if (a < 0 || b < 0) break;
        if (conv[(size_t) a] != conv[(size_t) b]) break;
        ++m;
    }
    *match = m;
    int k = 0;
    while (k < room && c + k <= nc) {
        out[k] = c + k < nc ? conv[(size_t) (c + k)] : next;
        ++k;
    }
    return k;
}

int LookupDrafter::propose(const std::vector<int32_t>& conv, int32_t next, int first, int room, int32_t* out) {
    if (!on() || cool_ > 0) {
        if (cool_ > 0) --cool_;
        return 0;
    }
    int32_t lk[8];
    int m = 0;
    const int nl = find(conv, next, std::min({room, o_.max_len, 7}), lk, &m);
    if (nl < 2 || m < o_.min_match) return 0;
    if (!(m >= 2 * o_.min_match || (first >= 0 && first == lk[0]))) return 0;
    std::copy(lk, lk + nl, out);
    return nl;
}

void LookupDrafter::accepted(bool was_lookup, int kept) {
    if (!was_lookup) return;
    kept_total += kept;
    cool_ = kept < 2 ? o_.cool : 0;
}

}  // namespace kurhah
