// remote_shm_host.cpp - the operating system's part of the cross-process expert helper (remote_shm_block.hpp).  No GPU code.
#include "strata/core/remote_shm_block.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::core::rshm {

namespace {
bool name_ok(const std::string& name, std::string& err) {
    if (!name.empty() && name.size() <= 100 && name.find_first_of("/\\:*?\"<>|") == std::string::npos) return true;
    err = "the helper name '" + name + "' is empty, too long, or holds a character a file name cannot";
    return false;
}
/// The block belongs to a helper that still runs.
bool owner_alive(const void* p, uint64_t bytes) {
    const auto* hd = (const Hdr*) p;
    return bytes >= sizeof(Hdr) && hd->magic == kMagic && hd->version == kVersion && pid_alive((int) hd->helper_pid, hd->helper_born);
}
std::string running(const std::string& name, const void* p) {
    return "a helper named " + name + " already runs (process " + std::to_string(((const Hdr*) p)->helper_pid) + ")";
}
}  // namespace

#if defined(_WIN32)
// ================================================= Windows =================================================
namespace {
constexpr int kGenerations = 16;
std::mutex g_mu;
std::map<const void*, HANDLE> g_sections;   // view -> its section handle
std::wstring section_name(const std::string& name, int g) {
    std::string n = "Local\\strata-rshm-" + name + (g > 0 ? "." + std::to_string(g) : std::string());
    return std::wstring(n.begin(), n.end());
}
std::string win_err(const char* what, DWORD e) { return std::string(what) + ": Windows error " + std::to_string((unsigned long) e); }
uint64_t view_bytes(const void* view) {
    MEMORY_BASIC_INFORMATION mbi{};
    return VirtualQuery(view, &mbi, sizeof mbi) != 0 ? (uint64_t) mbi.RegionSize : 0;   // whole pages: Hdr::total_bytes is the exact size
}
void* map_section(HANDLE h, std::string& err) {
    void* p = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (p == nullptr) { err = win_err("MapViewOfFile", GetLastError()); CloseHandle(h); return nullptr; }
    std::lock_guard<std::mutex> lk(g_mu);
    g_sections[p] = h;
    return p;
}
}  // namespace

void* shm_create(const std::string& name, uint64_t bytes, std::string& err) {
    if (!name_ok(name, err)) return nullptr;
    // first: does a helper of this name live, in whichever generation
    for (int g = 0; g < kGenerations; ++g) {
        HANDLE h = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, section_name(name, g).c_str());
        if (h == nullptr) continue;
        std::string e;
        void* p = map_section(h, e);
        if (p == nullptr) continue;
        const bool alive = owner_alive(p, view_bytes(p));
        if (alive) err = running(name, p);
        shm_close(p, 0);
        if (alive) return nullptr;
    }
    for (int g = 0; g < kGenerations; ++g) {
        HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, (DWORD) (bytes >> 32), (DWORD) (bytes & 0xffffffffu),
                                      section_name(name, g).c_str());
        const DWORD e = GetLastError();
        if (h == nullptr) { err = win_err("CreateFileMapping", e); return nullptr; }
        if (e == ERROR_ALREADY_EXISTS) { CloseHandle(h); continue; }   // a lead still holds a dead helper's block
        return map_section(h, err);   // new sections are zeros
    }
    err = std::to_string(kGenerations) + " blocks of dead helpers named " + name + " are still held by running engines";
    return nullptr;
}

void* shm_open_existing(const std::string& name, uint64_t& bytes, std::string& err) {
    if (!name_ok(name, err)) return nullptr;
    void* dead = nullptr;
    for (int g = 0; g < kGenerations; ++g) {
        HANDLE h = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, section_name(name, g).c_str());
        if (h == nullptr) continue;
        void* p = map_section(h, err);
        if (p == nullptr) continue;
        const uint64_t have = view_bytes(p);
        if (owner_alive(p, have)) {
            if (dead != nullptr) shm_close(dead, 0);
            bytes = ((const Hdr*) p)->total_bytes;
            if (bytes <= have) return p;
            err = "the block of helper " + name + " is smaller than its header says";
            shm_close(p, 0);
            return nullptr;
        }
        if (dead == nullptr && have >= sizeof(Hdr)) dead = p;
        else shm_close(p, 0);
    }
    if (dead != nullptr) { bytes = ((const Hdr*) dead)->total_bytes; return dead; }
    if (err.empty()) err = "no helper named " + name + " (is it running, in the same login session?)";
    return nullptr;
}

void shm_close(void* p, uint64_t) {
    if (p == nullptr) return;
    HANDLE h = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const auto it = g_sections.find(p);
        if (it != g_sections.end()) { h = it->second; g_sections.erase(it); }
    }
    UnmapViewOfFile(p);
    if (h != nullptr) CloseHandle(h);
}
void shm_remove(const std::string&) {}   // the section ends with its last user

uint32_t this_pid() { return (uint32_t) GetCurrentProcessId(); }
uint64_t pid_born(uint32_t pid) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid);
    if (h == nullptr) return 0;
    FILETIME born{}, a{}, b{}, c{};
    const bool ok = GetProcessTimes(h, &born, &a, &b, &c) != 0;
    CloseHandle(h);
    return ok ? ((uint64_t) born.dwHighDateTime << 32) | born.dwLowDateTime : 0;
}
bool pid_alive(int pid, uint64_t born) {
    if (pid <= 0) return false;
    // one kept handle: while it is open the pid cannot be given to another process, and the test is one short call
    static thread_local struct Kept { HANDLE h = nullptr; int pid = 0; uint64_t born = 0; ~Kept() { if (h) CloseHandle(h); } } k;
    if (k.h == nullptr || k.pid != pid || k.born != born) {
        if (k.h != nullptr) { CloseHandle(k.h); k.h = nullptr; }
        HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid);
        if (h == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;   // denied: it exists; invalid parameter: it does not
        if (born != 0 && pid_born((uint32_t) pid) != born) { CloseHandle(h); return false; }
        k.h = h; k.pid = pid; k.born = born;
    }
    return WaitForSingleObject(k.h, 0) == WAIT_TIMEOUT;
}

bool Bell::open(Hdr* hd, bool helper, std::string& err) {
    close();
    // named by the helper's pid and birth: a new helper never meets the event of a dead one
    const std::string n = "Local\\strata-rshm-bell-" + std::to_string(hd->helper_pid) + "-" + std::to_string(hd->helper_born) + "-" +
                          std::to_string(hd->off_out);
    const std::wstring w(n.begin(), n.end());
    HANDLE h = helper ? CreateEventW(nullptr, FALSE, FALSE, w.c_str()) : OpenEventW(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, w.c_str());
    if (h == nullptr) { err = win_err(helper ? "CreateEvent" : "OpenEvent", GetLastError()); return false; }
    hd_ = hd;
    event_ = h;
    return true;
}
void Bell::close() {
    if (event_ != nullptr) CloseHandle((HANDLE) event_);
    event_ = nullptr;
    hd_ = nullptr;
}
void Bell::sleep_(uint32_t, uint32_t ms) { (void) WaitForSingleObject((HANDLE) event_, ms); }   // an old ring ends one sleep early: harmless
void Bell::wake_() { ++wakes_; (void) SetEvent((HANDLE) event_); }

namespace {
std::atomic<bool> g_stop{false};
HANDLE g_finished = nullptr;
BOOL WINAPI on_console(DWORD type) {
    g_stop.store(true);
    if (type == CTRL_CLOSE_EVENT || type == CTRL_LOGOFF_EVENT || type == CTRL_SHUTDOWN_EVENT) (void) WaitForSingleObject(g_finished, 4000);
    return TRUE;
}
}  // namespace
void stop_install() {
    if (g_finished == nullptr) g_finished = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    (void) SetConsoleCtrlHandler(on_console, TRUE);
}
bool stop_requested() { return g_stop.load(std::memory_order_relaxed); }
void stop_finished() { if (g_finished != nullptr) (void) SetEvent(g_finished); }

bool bind_thread(int cpu) { return cpu >= 0 && cpu < 64 && SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu) != 0; }

#else
// ================================================= Linux =================================================
void* shm_create(const std::string& name, uint64_t bytes, std::string& err) {
    if (!name_ok(name, err)) return nullptr;
    {
        uint64_t have = 0;
        std::string e;
        void* p = shm_open_existing(name, have, e);
        const bool alive = p != nullptr && owner_alive(p, have);
        if (alive) err = running(name, p);
        shm_close(p, have);
        if (alive) return nullptr;
    }
    const std::string n = "/" + name;
    shm_unlink(n.c_str());
    const int fd = shm_open(n.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) { err = "shm_open(" + n + "): " + std::strerror(errno); return nullptr; }
    if (ftruncate(fd, (off_t) bytes) != 0) { err = "ftruncate(" + n + "): " + std::strerror(errno); ::close(fd); shm_unlink(n.c_str()); return nullptr; }
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { err = "mmap(" + n + "): " + std::strerror(errno); shm_unlink(n.c_str()); return nullptr; }
    std::memset(p, 0, bytes);
    return p;
}
void* shm_open_existing(const std::string& name, uint64_t& bytes, std::string& err) {
    if (!name_ok(name, err)) return nullptr;
    const std::string n = "/" + name;
    const int fd = shm_open(n.c_str(), O_RDWR, 0);
    if (fd < 0) { err = "shm_open(" + n + "): " + std::strerror(errno) + " (is the helper running?)"; return nullptr; }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < (off_t) sizeof(Hdr)) { err = "shm " + n + ": bad size"; ::close(fd); return nullptr; }
    bytes = (uint64_t) sb.st_size;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { err = "mmap(" + n + "): " + std::strerror(errno); return nullptr; }
    return p;
}
void shm_close(void* p, uint64_t bytes) { if (p) munmap(p, bytes); }
void shm_remove(const std::string& name) { shm_unlink(("/" + name).c_str()); }

uint32_t this_pid() { return (uint32_t) getpid(); }
uint64_t pid_born(uint32_t pid) {
    std::FILE* f = std::fopen(("/proc/" + std::to_string(pid) + "/stat").c_str(), "r");
    if (f == nullptr) return 0;
    char b[1024];
    const size_t n = std::fread(b, 1, sizeof b - 1, f);
    std::fclose(f);
    b[n] = '\0';
    const char* p = std::strrchr(b, ')');   // the command name may hold spaces and brackets
    unsigned long long born = 0;
    if (p == nullptr || std::sscanf(p + 1, " %*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %*u %*u %*d %*d %*d %*d %*d %*d %llu", &born) != 1) return 0;
    return born;
}
bool pid_alive(int pid, uint64_t born) {
    if (pid <= 0 || !(kill(pid, 0) == 0 || errno != ESRCH)) return false;
    if (born == 0) return true;
    const uint64_t b = pid_born((uint32_t) pid);
    return b == 0 || b == born;
}

bool Bell::open(Hdr* hd, bool, std::string&) { close(); hd_ = hd; return true; }
void Bell::close() { hd_ = nullptr; }
void Bell::sleep_(uint32_t seen, uint32_t ms) {
#if defined(__linux__)
    timespec t{(time_t) (ms / 1000), (long) (ms % 1000) * 1000000L};
    (void) syscall(SYS_futex, &hd_->bell.v, FUTEX_WAIT, seen, &t, nullptr, 0);
#else
    (void) seen; (void) ms;
    usleep(200);
#endif
}
void Bell::wake_() {
    ++wakes_;
    hstore(hd_->bell, hload(hd_->bell) + 1);
#if defined(__linux__)
    (void) syscall(SYS_futex, &hd_->bell.v, FUTEX_WAKE, 1, nullptr, nullptr, 0);
#endif
}

namespace {
volatile sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }
}  // namespace
void stop_install() {
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    signal(SIGHUP, on_signal);
}
bool stop_requested() { return g_stop != 0; }
void stop_finished() {}

bool bind_thread(int cpu) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return sched_setaffinity(0, sizeof set, &set) == 0;
#else
    (void) cpu;
    return false;
#endif
}
#endif

// ---- the lost mark (both systems)
namespace {
std::string mark_path(const std::string& name) {
#if defined(_WIN32)
    std::error_code ec;
    const auto dir = std::filesystem::temp_directory_path(ec);
    return ((ec ? std::filesystem::path(".") : dir) / ("strata-rshm-" + name + ".lost")).string();
#else
    return "/dev/shm/" + name + ".lost";
#endif
}
}  // namespace
void lost_mark_set(const std::string& name, uint32_t pid, uint64_t born) {
    if (std::FILE* f = std::fopen(mark_path(name).c_str(), "w"); f != nullptr) {
        std::fprintf(f, "%u %llu\n", pid, (unsigned long long) born);
        std::fclose(f);
    }
}
bool lost_mark_get(const std::string& name, uint32_t& pid, uint64_t& born) {
    pid = 0;
    born = 0;
    std::FILE* f = std::fopen(mark_path(name).c_str(), "r");
    if (f == nullptr) return false;
    unsigned long long b = 0;
    if (std::fscanf(f, "%u %llu", &pid, &b) < 1) pid = 0;
    born = b;
    std::fclose(f);
    return true;
}
void lost_mark_clear(const std::string& name) { (void) std::remove(mark_path(name).c_str()); }

}  // namespace strata::core::rshm
