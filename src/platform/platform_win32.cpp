// Kurhah platform layer, Windows (Win32) implementation.
//
// NOT COMPILED OR RUN YET: written against the MSDN semantics of each call (cited next to it) so that the owner's first
// Windows build is a review, not a rewrite. The Linux counterpart is platform_linux.cpp; the contract is platform.h.
//
// The design follows what Strata's Windows path does (MIT; read, not copied): unbuffered overlapped reads for the
// expert file tier (src/platform/direct_file.cpp), VirtualAlloc for aligned buffers, SetThreadGroupAffinity for the CPU
// pool (src/kernels/cpu/pool_affinity_win.hpp). Notice in third_party/README.md.
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2   // GetProcessMemoryInfo resolves to K32GetProcessMemoryInfo in kernel32: no psapi.lib
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <malloc.h>
#include <memoryapi.h>
#include <psapi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

#include "platform.h"

namespace kurhah::plat {

namespace {
std::wstring widen(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w((size_t) (n > 0 ? n : 1), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    w.resize(n > 0 ? (size_t) n - 1 : 0);   // without the terminating NUL MultiByteToWideChar counted
    return w;
}

std::string win_error(DWORD e) {
    char buf[256] = {};
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, e, 0, buf, sizeof buf, nullptr);
    std::string s(buf, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s + " (error " + std::to_string((unsigned long) e) + ")";
}

// One manual-reset event per thread, for the overlapped reads below (created on first use, closed at thread exit).
struct ThreadEvent {
    HANDLE h = nullptr;
    ~ThreadEvent() {
        if (h) CloseHandle(h);
    }
    HANDLE get() {
        if (!h) h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        return h;
    }
};
thread_local ThreadEvent t_event;
}  // namespace

const char* os_name() { return "windows"; }

void init_process() {
    // _O_BINARY: the C runtime would turn each '\n' written into "\r\n" and stop reading at Ctrl-Z, which corrupts the JSON line protocol
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stderr), _O_BINARY);
    SetConsoleOutputCP(CP_UTF8);
}

// ---------------------------------------------------------------------------------------------------- memory
size_t page_size() {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize ? (size_t) si.dwPageSize : 4096;
}

// VirtualAlloc(MEM_RESERVE | MEM_COMMIT): zero-filled pages, the commit charge is taken now (against RAM + page file),
// the physical pages on first touch. There is no MAP_NORESERVE equivalent; a 100 GiB arena needs a commit limit above it.
void* map_anon(uint64_t bytes, bool /*lazy*/, bool /*huge*/) {
    return VirtualAlloc(nullptr, (SIZE_T) bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}

void unmap_anon(void* p, uint64_t /*bytes*/) {
    if (p) VirtualFree(p, 0, MEM_RELEASE);   // dwSize must be 0 with MEM_RELEASE
}

void* alloc_aligned(size_t align, size_t bytes) { return _aligned_malloc(bytes, align); }
void free_aligned(void* p) { _aligned_free(p); }

// VirtualLock fails with ERROR_WORKING_SET_QUOTA beyond the process's minimum working set (default ~200 pages):
// SetProcessWorkingSetSizeEx(min = bytes + slack) first, as Strata's platform/memory.cpp does.
bool lock_memory(void* p, size_t bytes) { return VirtualLock(p, bytes) != 0; }

void setenv_default(const char* name, const char* value) {
    if (!std::getenv(name)) _putenv_s(name, value);
}

// ---------------------------------------------------------------------------------------------------- mapped file
struct MappedFile::Native {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
};

MappedFile::MappedFile(const std::string& path) : n_(new Native) {
    const std::wstring wp = widen(path);
    n_->file = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (n_->file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path + ": " + win_error(GetLastError()));
    LARGE_INTEGER sz = {};
    if (!GetFileSizeEx(n_->file, &sz) || sz.QuadPart <= 0) {
        const DWORD e = GetLastError();
        CloseHandle(n_->file);
        throw std::runtime_error("cannot size " + path + (sz.QuadPart == 0 ? ": empty file" : ": " + win_error(e)));
    }
    size_ = (uint64_t) sz.QuadPart;
    // dwMaximumSize 0 0: the mapping is as large as the file. PAGE_READONLY + FILE_MAP_READ: shared, read-only pages backed by the file
    n_->mapping = CreateFileMappingW(n_->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!n_->mapping) {
        const DWORD e = GetLastError();
        CloseHandle(n_->file);
        throw std::runtime_error("cannot map " + path + ": " + win_error(e));
    }
    void* a = MapViewOfFile(n_->mapping, FILE_MAP_READ, 0, 0, 0);
    if (!a) {
        const DWORD e = GetLastError();
        CloseHandle(n_->mapping);
        CloseHandle(n_->file);
        throw std::runtime_error("cannot map a view of " + path + ": " + win_error(e));
    }
    base_ = static_cast<const uint8_t*>(a);
}

MappedFile::~MappedFile() {
    if (base_) UnmapViewOfFile(base_);
    if (n_ && n_->mapping) CloseHandle(n_->mapping);
    if (n_ && n_->file != INVALID_HANDLE_VALUE) CloseHandle(n_->file);
}

void MappedFile::advise_random() const {}   // a view has no access-pattern hint; FILE_FLAG_RANDOM_ACCESS is on the file handle

// PrefetchVirtualMemory (Windows 8+, memoryapi.h): "brings the pages into physical memory (the standby list) in the background"
void will_need(const void* p, size_t len) {
    static const uintptr_t page = (uintptr_t) page_size();
    const uintptr_t a = (uintptr_t) p;
    const uintptr_t lo = a & ~(page - 1);
    WIN32_MEMORY_RANGE_ENTRY e;
    e.VirtualAddress = (PVOID) lo;
    e.NumberOfBytes = (SIZE_T) ((a + len) - lo);
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0);
}

// ---------------------------------------------------------------------------------------------------- file reads
// FILE_FLAG_OVERLAPPED even though every call below waits for its read: a handle opened without it serialises all I/O on
// the file object (the I/O manager takes the file-object lock for synchronous handles), so the reader threads of the
// arena load and the disk tier would run one at a time. With it, N threads have N reads in flight.
FileHandle file_open_read(const std::string& path, bool want_direct, bool& direct, std::string& err) {
    const std::wstring wp = widen(path);
    direct = false;
    HANDLE h = INVALID_HANDLE_VALUE;
    if (want_direct) {
        // NO_BUFFERING: the cache manager never holds these pages. Offsets, lengths and buffers must be sector multiples.
        h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        direct = h != INVALID_HANDLE_VALUE;
    }
    if (h == INVALID_HANDLE_VALUE) {
        h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "cannot open " + path + ": " + win_error(GetLastError());
            return kBadFile;
        }
    }
    return (FileHandle) h;
}

void file_close(FileHandle h) {
    if (h != kBadFile) CloseHandle((HANDLE) h);
}

uint64_t file_size(FileHandle h) {
    LARGE_INTEGER sz = {};
    return GetFileSizeEx((HANDLE) h, &sz) ? (uint64_t) sz.QuadPart : 0;
}

// ReadFile with an OVERLAPPED that carries the offset and an event; ERROR_IO_PENDING is waited out with
// GetOverlappedResult(bWait = TRUE). lpNumberOfBytesRead is NULL on the call itself, as MSDN advises for overlapped handles.
int64_t file_read_at(FileHandle h, void* dst, uint64_t off, uint64_t len, std::string* err) {
    HANDLE f = (HANDLE) h;
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint64_t got = 0;
    while (got < len) {
        const DWORD want = (DWORD) std::min<uint64_t>(len - got, 1ull << 30);   // DWORD length; 1 GiB pieces
        OVERLAPPED ov = {};
        ov.hEvent = t_event.get();
        if (!ov.hEvent) {
            if (err) *err = "cannot create an event: " + win_error(GetLastError());
            return kReadError;
        }
        const uint64_t at = off + got;
        ov.Offset = (DWORD) (at & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD) (at >> 32);
        DWORD n = 0;
        DWORD e = ERROR_SUCCESS;
        if (!ReadFile(f, p + got, want, nullptr, &ov)) {
            e = GetLastError();
            if (e == ERROR_IO_PENDING) e = GetOverlappedResult(f, &ov, &n, TRUE) ? ERROR_SUCCESS : GetLastError();
        } else if (!GetOverlappedResult(f, &ov, &n, TRUE)) {   // completed at once: the byte count is still taken from the OVERLAPPED
            e = GetLastError();
        }
        if (e == ERROR_HANDLE_EOF) break;   // at or past the end of the file
        if (e != ERROR_SUCCESS) {
            if (e == ERROR_INVALID_PARAMETER) return kReadRefused;   // a misaligned or otherwise refused unbuffered read
            if (err) *err = win_error(e);
            return kReadError;
        }
        if (n == 0) break;
        got += n;
        if (n < want) break;   // short read: the end of the file (a regular file does not return less otherwise)
    }
    return (int64_t) got;
}

void file_drop_cache(FileHandle, uint64_t, uint64_t) {}
void file_drop_cache_path(const std::string&) {}

// ---------------------------------------------------------------------------------------------------- CPU
unsigned logical_cpus() {
    const DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n) return (unsigned) n;
    const unsigned h = std::thread::hardware_concurrency();
    return h ? h : 1;
}

namespace {
struct CoreCpus {
    WORD group = 0;
    std::vector<int> bits;   // logical processor numbers inside the group, ascending
};
// One entry per physical core in enumeration order (GetLogicalProcessorInformationEx, RelationProcessorCore): the
// logical processors of an SMT core are the set bits of its GroupMask.
const std::vector<CoreCpus>& cores() {
    static const std::vector<CoreCpus> table = [] {
        std::vector<CoreCpus> out;
        DWORD bytes = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0) return out;
        std::vector<unsigned char> buf(bytes);
        if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &bytes))
            return out;
        for (DWORD at = 0; at < bytes;) {
            const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + at);
            if (info->Size == 0) break;
            if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount >= 1) {
                CoreCpus c;
                c.group = info->Processor.GroupMask[0].Group;
                const KAFFINITY m = info->Processor.GroupMask[0].Mask;
                for (int b = 0; b < (int) (8 * sizeof(KAFFINITY)); ++b)
                    if (m & ((KAFFINITY) 1 << b)) c.bits.push_back(b);
                if (!c.bits.empty()) out.push_back(std::move(c));
            }
            at += info->Size;
        }
        return out;
    }();
    return table;
}
}  // namespace

// SetThreadGroupAffinity (processor groups; a machine with <= 64 logical CPUs has one group): hard affinity of the calling
// thread to ONE logical processor. idx: see platform.h (core-major numbering, SMT siblings after the cores).
bool pin_current_thread(int idx) {
    const std::vector<CoreCpus>& t = cores();
    if (t.empty() || idx < 0) return false;
    const int n = (int) t.size();
    const CoreCpus& c = t[(size_t) (idx % n)];
    const int bit = idx >= n && c.bits.size() > 1 ? c.bits[1] : c.bits[0];
    GROUP_AFFINITY ga = {};
    ga.Group = c.group;
    ga.Mask = (KAFFINITY) 1 << bit;
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
}

// ---------------------------------------------------------------------------------------------------- system memory
SysMem sys_memory() {
    SysMem m;
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        m.total = ms.ullTotalPhys;
        m.available = ms.ullAvailPhys;   // zeroed + free + standby pages: the closest thing to MemAvailable
    }
    // a job object memory limit, if the process runs in one (the Windows analogue of a cgroup limit); NULL = the caller's job
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION jl = {};
    if (QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &jl, sizeof jl, nullptr)) {
        uint64_t lim = 0;
        if (jl.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_JOB_MEMORY) lim = jl.JobMemoryLimit;
        if (jl.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) lim = lim ? std::min<uint64_t>(lim, jl.ProcessMemoryLimit) : jl.ProcessMemoryLimit;
        if (lim) {
            PROCESS_MEMORY_COUNTERS_EX pc = {};
            pc.cb = sizeof pc;
            uint64_t used = 0;
            if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pc), sizeof pc)) used = pc.PrivateUsage;   // this process only: an approximation for a job of several
            m.limit_max = lim;
            m.limit_free = lim > used ? lim - used : 0;
        }
    }
    return m;
}

// no PSI on Windows: the nearest measures are the PDH counters "\Memory\Pages Input/sec" and "\Memory\Available MBytes"
// (see docs/WINDOWS-PORT.en.md); a percentage with the PSI meaning does not exist
double memory_pressure_pct() { return -1.0; }

std::string process_memory_text() {
    PROCESS_MEMORY_COUNTERS_EX pc = {};
    pc.cb = sizeof pc;
    double ws = -1, priv = -1;
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pc), sizeof pc)) {
        ws = (double) pc.WorkingSetSize / 1073741824.0;
        priv = (double) pc.PrivateUsage / 1073741824.0;
    }
    char b[256];
    std::snprintf(b, sizeof b, "kurhah memory: working set %.2f GiB, private bytes (commit) %.2f GiB; available %.1f GiB", ws, priv,
                  sys_memory().available / 1073741824.0);
    return b;
}

// ---------------------------------------------------------------------------------------------------- standard input
// A pipe (how the Python side starts the engine): PeekNamedPipe says how many bytes wait without consuming them. A console:
// the handle is signalled by WaitForSingleObject when an input event waits (a key, but also a mouse event: the read may then
// block until a line is complete, acceptable for a hand-typed session). A file: always ready.
bool stdin_wait(int timeout_ms) {
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    if (in == INVALID_HANDLE_VALUE || in == nullptr) return true;
    const DWORD ft = GetFileType(in);
    if (ft == FILE_TYPE_CHAR) return WaitForSingleObject(in, timeout_ms < 0 ? INFINITE : (DWORD) timeout_ms) == WAIT_OBJECT_0;
    if (ft != FILE_TYPE_PIPE) return true;
    if (timeout_ms < 0) return true;   // a blocking read follows
    const ULONGLONG t0 = GetTickCount64();
    for (;;) {
        DWORD avail = 0;
        if (!PeekNamedPipe(in, nullptr, 0, nullptr, &avail, nullptr)) return true;   // broken pipe: the read reports the end
        if (avail > 0) return true;
        if (timeout_ms == 0 || GetTickCount64() - t0 >= (ULONGLONG) timeout_ms) return false;
        Sleep(1);
    }
}

int64_t stdin_read(char* buf, size_t n) {
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD got = 0;
    if (!ReadFile(in, buf, (DWORD) std::min<size_t>(n, 1u << 20), &got, nullptr)) return 0;   // ERROR_BROKEN_PIPE: end of input
    return (int64_t) got;
}

}  // namespace kurhah::plat
#endif  // _WIN32
