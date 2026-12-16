// kurhah-serve protocol 1 helpers: a non-blocking reader of request lines on stdin, so the engine can notice
// {"cancel":true} between two windows while generating, and keep every other line for the next request.
#pragma once
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "../src/platform/platform.h"

namespace kurhah {

class LinePoller {
public:
    // Blocks until a full line (without '\n') is available; false at end of input and nothing left buffered.
    bool next(std::string& line) {
        for (;;) {
            if (pop(line)) return true;
            if (eof_) { if (partial_.empty()) return false; line.swap(partial_); partial_.clear(); return true; }
            fill(-1);
        }
    }
    // Reads what is already waiting (zero timeout, never blocks); true if a line {"cancel":true} was seen. Cancel
    // lines are consumed; any other line stays queued for next(). Called once per window, not per token.
    bool cancel_pending() {
        fill(0);
        bool c = false;
        for (auto it = lines_.begin(); it != lines_.end();) {
            if (is_cancel(*it)) { c = true; it = lines_.erase(it); } else ++it;
        }
        return c;
    }
    // A cancel line sent while idle is ignored (protocol 1).
    static bool is_cancel(const std::string& s) {
        const size_t p = s.find("\"cancel\"");
        return p != std::string::npos && s.find("true", p) != std::string::npos && s.find("\"ids\"") == std::string::npos;
    }

    // The keys of the object after "set": {"set":{"swaps":80,"min_p":0.6}} -> swaps, min_p (flat objects of numbers).
    static std::vector<std::string> set_keys(const std::string& s) {
        std::vector<std::string> keys;
        const size_t p = s.find('{', s.find("\"set\""));
        for (size_t q = p == std::string::npos ? p : s.find('"', p); q != std::string::npos;) {
            const size_t e = s.find('"', q + 1);
            if (e == std::string::npos) break;
            keys.push_back(s.substr(q + 1, e - q - 1));
            const size_t next = s.find(',', e);   // the next key follows the next comma
            q = next == std::string::npos ? next : s.find('"', next);
        }
        return keys;
    }

private:
    bool pop(std::string& line) {
        if (lines_.empty()) return false;
        line = std::move(lines_.front());
        lines_.pop_front();
        return true;
    }
    // One poll; while data is ready, read and split it into lines (a trailing partial line waits for its '\n').
    void fill(int timeout_ms) {
        while (plat::stdin_wait(timeout_ms)) {   // poll on Linux, PeekNamedPipe on Windows (src/platform)
            char buf[65536];
            const int64_t n = plat::stdin_read(buf, sizeof buf);
            if (n <= 0) { eof_ = true; return; }
            for (int64_t i = 0; i < n; ++i) {
                if (buf[i] == '\n') { lines_.push_back(std::move(partial_)); partial_.clear(); }
                else partial_.push_back(buf[i]);
            }
            if (!lines_.empty()) timeout_ms = 0;
        }
    }
    std::deque<std::string> lines_;
    std::string partial_;
    bool eof_ = false;
};

}  // namespace kurhah
