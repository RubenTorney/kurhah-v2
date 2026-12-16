// The penalty-history rows of a sampled window (Q35DenseWindow::sample, DsWindow::sample), without a copy of the whole history.
//
// Row t holds the last L ids of `history ++ window[1..t]` (the window's own tokens only when `window_is_generated`), most recent
// last, -1 in the unused leading slots. The previous code built a std::vector with the whole history for every row (T x n_history ids
// per call: 8 x 400 KB at 100k tokens); only the last L ids ever reach the row, so this copies at most L ids per row. Same rows,
// same sampler input, same RNG draws (tools/sample_rows_check.cpp compares it with the previous construction).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace kurhah {

// window_tokens: the window's token ids, index 0 = the window's first token (its own row never includes it); T rows of L ids.
inline void sample_history_rows(const int32_t* history, int n_history, const int32_t* window_tokens, int T, int L,
                                bool window_is_generated, std::vector<int32_t>& rows) {
    rows.assign((size_t) T * (size_t) L, -1);
    for (int t = 0; t < T; ++t) {
        int32_t* row = rows.data() + (size_t) t * (size_t) L;
        const int n_win = window_is_generated ? t : 0;         // window tokens 1..t follow the history
        const int total = n_history + n_win;
        const int n = std::min(L, total);
        int w = L - n;                                          // first used slot of the row
        for (int i = total - n; i < total; ++i) row[w++] = i < n_history ? history[i] : window_tokens[i - n_history + 1];
    }
}

}  // namespace kurhah
