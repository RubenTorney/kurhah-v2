// kurhah-platform-check: unit checks of src/platform (the operating-system layer). CPU and files only, no GPU, no model.
//   kurhah-platform-check <scratch dir>          memory, mapped file, direct reads, CPU, system memory
//   kurhah-platform-check --stdin                reads the lines of standard input through plat::stdin_* (test pipes "a\nb\n" in)
// Exit 0 when every check passed. On Windows the same checks are the first thing to run (docs/WINDOWS-PORT.en.md).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "../src/platform/platform.h"

namespace {
int g_fail = 0, g_n = 0;
void check(bool ok, const char* what) {
    ++g_n;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}
}  // namespace

int main(int argc, char** argv) {
    using namespace kurhah::plat;
    init_process();
    if (argc >= 2 && std::strcmp(argv[1], "--stdin") == 0) {
        std::string all;
        char buf[16];
        int64_t n;
        while ((n = stdin_read(buf, sizeof buf)) > 0) all.append(buf, (size_t) n);
        std::printf("stdin: %zu bytes\n", all.size());
        check(all == "a\nb\n", "stdin_read returned the piped bytes");
        check(!stdin_wait(0) || stdin_read(buf, sizeof buf) <= 0, "at the end of input stdin_read returns <= 0");
        return g_fail ? 1 : 0;
    }
    const std::string dir = argc >= 2 ? argv[1] : ".";
    std::printf("platform: %s\n", os_name());

    // ---- memory
    check(page_size() >= 4096 && (page_size() & (page_size() - 1)) == 0, "page_size is a power of two >= 4096");
    {
        const uint64_t bytes = 64ull << 20;
        auto* p = static_cast<uint8_t*>(map_anon(bytes, true, true));
        check(p != nullptr, "map_anon 64 MiB");
        if (p) {
            bool zero = true;
            for (uint64_t i = 0; i < bytes; i += 4096) zero &= p[i] == 0;
            p[0] = 1;
            p[bytes - 1] = 2;
            check(zero && p[0] == 1 && p[bytes - 1] == 2, "map_anon is zero-filled and writable");
            unmap_anon(p, bytes);
        }
        check(map_anon(1ull << 62, true, false) == nullptr, "map_anon of an absurd size returns nullptr");
        void* a = alloc_aligned(4096, 3 * 4096);
        check(a != nullptr && ((uintptr_t) a & 4095) == 0, "alloc_aligned(4096) is aligned");
        free_aligned(a);
        void* l = alloc_aligned(4096, 4096);
        lock_memory(l, 4096);   // may be refused by RLIMIT_MEMLOCK: only must not crash
        free_aligned(l);
    }
    {
        setenv_default("KURHAH_PLATFORM_CHECK_VAR", "first");
        setenv_default("KURHAH_PLATFORM_CHECK_VAR", "second");
        const char* v = std::getenv("KURHAH_PLATFORM_CHECK_VAR");
        check(v && std::strcmp(v, "first") == 0, "setenv_default does not overwrite");
    }

    // ---- files: 10 sectors of a known pattern + 100 bytes (not a sector multiple)
    const std::string path = dir + "/platform_check.bin";
    const uint64_t fsize = 10 * 4096 + 100;
    std::vector<uint8_t> ref(fsize);
    for (uint64_t i = 0; i < fsize; ++i) ref[i] = (uint8_t) ((i * 131 + (i >> 8)) & 0xFF);
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(ref.data()), (std::streamsize) fsize);
    }
    {
        bool threw = false;
        try {
            MappedFile m(dir + "/does-not-exist.bin");
        } catch (const std::exception& e) {
            threw = std::strstr(e.what(), "does-not-exist") != nullptr;
        }
        check(threw, "MappedFile of a missing file throws and names it");
        MappedFile m(path);
        check(m.size() == fsize && std::memcmp(m.data(), ref.data(), fsize) == 0, "MappedFile size and bytes");
        m.advise_random();
        will_need(m.data() + 5000, 3000);
        check(std::memcmp(m.data() + 5000, ref.data() + 5000, 3000) == 0, "bytes after will_need");
    }
    for (int want_direct = 0; want_direct < 2; ++want_direct) {
        const char* label = want_direct ? "direct" : "buffered";
        bool direct = false;
        std::string err;
        FileHandle h = file_open_read(path, want_direct != 0, direct, err);
        check(h != kBadFile, (std::string("file_open_read ") + label).c_str());
        if (h == kBadFile) continue;
        std::printf("      (%s open: direct = %d)\n", label, direct ? 1 : 0);
        check(want_direct || !direct, "the direct flag follows the request");
        check(file_size(h) == fsize, "file_size");
        std::string e;
        void* b = alloc_aligned(4096, 12 * 4096);
        auto* p = static_cast<uint8_t*>(b);
        int64_t r = file_read_at(h, p, 4096, 3 * 4096, &e);
        check(r == 3 * 4096 && std::memcmp(p, ref.data() + 4096, (size_t) r) == 0, "aligned read in the middle");
        r = file_read_at(h, p, 9 * 4096, 2 * 4096, &e);   // runs past the end: 4096 + 100 bytes exist
        check(r == 4096 + 100 && std::memcmp(p, ref.data() + 9 * 4096, (size_t) r) == 0, "read across the end of the file returns the short count");
        r = file_read_at(h, p, 12 * 4096, 4096, &e);
        check(r == 0, "read past the end returns 0");
        file_drop_cache(h, 0, 4096);   // advice only
        file_close(h);
        free_aligned(b);
    }
    {
        bool direct = true;
        std::string err;
        const FileHandle h = file_open_read(dir + "/does-not-exist.bin", true, direct, err);
        check(h == kBadFile && !err.empty() && !direct, "file_open_read of a missing file fails with a message");
        file_drop_cache_path(dir + "/does-not-exist.bin");   // no-op, must not crash
    }
    std::remove(path.c_str());

    // ---- CPU and system memory
    check(logical_cpus() >= 1, "logical_cpus");
    check(pin_current_thread(0), "pin_current_thread(0)");
    const SysMem sm = sys_memory();
    std::printf("      RAM total %.1f GiB, available %.1f GiB, limit %.1f GiB (free %.1f)\n", sm.total / 1073741824.0, sm.available / 1073741824.0,
                sm.limit_max / 1073741824.0, sm.limit_free / 1073741824.0);
    check(sm.total > 0 && sm.available > 0 && sm.available <= sm.total, "sys_memory: 0 < available <= total");
    check(sm.limit_max == 0 || sm.limit_free <= sm.limit_max, "sys_memory: limit_free <= limit_max");
    const double psi = memory_pressure_pct();
    check(psi < 0 || (psi >= 0 && psi <= 100), "memory_pressure_pct is -1 or a percentage");
    check(process_memory_text().rfind("kurhah memory:", 0) == 0, "process_memory_text starts with its tag");
    std::printf("%d/%d checks passed\n", g_n - g_fail, g_n);
    return g_fail ? 1 : 0;
}
