// The host side of the cross-process expert helper (remote_shm_block.hpp, remote_pipe.hpp), without a GPU, on Linux and Windows:
//   names     a second helper of a living helper's name is refused and leaves its session alone; bad names
//   restart   the helper is killed while a lead holds the block; a new one starts under the same name, a new lead finds it, the old
//             lead's block stays as it was
//   mark      the lost mark: set, read, cleared; a reused pid is not taken for the old process
//   bell      the lead posts around the moment the helper falls asleep: no wake-up is lost
//   stop      the helper's stop request ends it cleanly
//   pipe      serve_pipe() with threads in the GPU's place and a time limit so short that takes give up all the time, also while a job
//             is being posted: every job is computed once, from its own input
#include "strata/core/remote_pipe.hpp"
#include "strata/core/remote_shm_block.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace strata::core::rshm;
using Clock = std::chrono::steady_clock;

namespace {
int g_failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    std::fflush(stdout);
    if (!ok) ++g_failed;
}
void nap(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
template <class F> bool within(double s, F f) {
    for (const auto t = Clock::now(); since(t) < s; nap(1)) if (f()) return true;
    return f();
}

// ---- a child process of this program
bool under_wine() {
#if defined(_WIN32)
    return GetProcAddress(GetModuleHandleA("ntdll.dll"), "wine_get_version") != nullptr;
#else
    return false;
#endif
}
struct Child {
#if defined(_WIN32)
    PROCESS_INFORMATION pi{};
    bool start(const std::string& args) {
        char exe[MAX_PATH];
        GetModuleFileNameA(nullptr, exe, MAX_PATH);
        std::string cmd = "\"" + std::string(exe) + "\" " + args;
        STARTUPINFOA si{};
        si.cb = sizeof si;
        return CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi) != 0;
    }
    void kill_now() { TerminateProcess(pi.hProcess, 9); (void) wait_exit(10); }
    void ask_stop() { if (!GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pi.dwProcessId)) std::printf("     no Ctrl+Break: Windows error %lu\n", GetLastError()); }
    int wait_exit(double s) {
        if (WaitForSingleObject(pi.hProcess, (DWORD) (s * 1000)) != WAIT_OBJECT_0) return -1;
        DWORD c = 0;
        GetExitCodeProcess(pi.hProcess, &c);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        return (int) c;
    }
    uint32_t pid() const { return pi.dwProcessId; }
#else
    pid_t p = 0;
    bool start(const std::string& args) {
        std::vector<std::string> a{"remote_shm_test"};
        for (size_t i = 0; i < args.size();) { const size_t e = std::min(args.find(' ', i), args.size()); a.push_back(args.substr(i, e - i)); i = e + 1; }
        p = fork();
        if (p == 0) {
            std::vector<char*> v;
            for (auto& s : a) v.push_back(s.data());
            v.push_back(nullptr);
            execv("/proc/self/exe", v.data());
            _exit(127);
        }
        return p > 0;
    }
    void kill_now() { kill(p, SIGKILL); (void) wait_exit(10); }
    void ask_stop() { kill(p, SIGTERM); }
    int wait_exit(double s) {
        int st = 0;
        return within(s, [&] { return waitpid(p, &st, WNOHANG) == p; }) ? (WIFEXITED(st) ? WEXITSTATUS(st) : 128) : -1;
    }
    uint32_t pid() const { return (uint32_t) p; }
#endif
};

constexpr uint32_t kCap = 64, kTok = 4, kH = 32;
Hdr* make_block(const std::string& name, std::string& err, bool parks) {
    const Layout L = layout(4, 8, kCap, kTok, kH);
    auto* hd = (Hdr*) shm_create(name, L.total, err);
    if (hd == nullptr) return nullptr;
    hd->total_bytes = L.total;
    hd->helper_pid = this_pid();
    hd->helper_born = pid_born(hd->helper_pid);
    hd->cap = kCap; hd->max_t = kTok; hd->h = kH; hd->n_layers = 4; hd->n_expert = 8;
    hd->off_pairs = L.off_pairs; hd->off_groups = L.off_groups; hd->off_x = L.off_x; hd->off_out = L.off_out;
    hd->helper_parks = parks ? 1 : 0;
    hd->version = kVersion;
    full_fence();
    hd->magic = kMagic;
    hstore(hd->helper_state, ST_IDLE);
    return hd;
}

// ---- the helper process of the tests: answers every job n with done = n, after sleeping on the bell
int child_helper(const std::string& name) {
    std::string err;
    stop_install();
    Hdr* hd = make_block(name, err, true);
    if (hd == nullptr) { std::printf("     child: %s\n", err.c_str()); return 3; }
    Bell bell;
    if (!bell.open(hd, true, err)) return 4;
    const uint64_t bytes = hd->total_bytes;
    uint32_t last = hload(hd->job_seq);
    hstore(hd->helper_state, ST_SERVING);
    uint32_t slow = 0;   // jobs that came only when a sleep ran out
    while (!stop_requested()) {
        const uint32_t js = hload(hd->job_seq);
        if (js != last) { last = js; hd->helper_experts = slow; hstore(hd->done_seq, js); continue; }
        const auto t = Clock::now();
        bell.park([&] { return hload(hd->job_seq) != last; }, 400);
        if (since(t) > 0.39 && hload(hd->job_seq) != last) ++slow;
    }
    std::printf("     child: stop request seen\n");
    std::fflush(stdout);
    bell.close();
    shm_remove(name);
    shm_close(hd, bytes);
    stop_finished();
    return 0;
}

Hdr* open_wait(const std::string& name, uint32_t state, uint32_t pid, uint64_t& bytes) {
    Hdr* hd = nullptr;
    (void) within(10, [&] {
        std::string e;
        hd = (Hdr*) shm_open_existing(name, bytes, e);
        if (hd != nullptr && hd->magic == kMagic && hd->helper_pid == pid && hload(hd->helper_state) == state) return true;
        if (hd != nullptr) shm_close(hd, bytes);
        hd = nullptr;
        return false;
    });
    return hd;
}

void test_processes(const std::string& name) {
    std::string err;
    Child a;
    check(a.start("--helper " + name), "names: the first helper starts");
    uint64_t bytes = 0, b2 = 0;
    Hdr* old = open_wait(name, ST_SERVING, a.pid(), bytes);
    check(old != nullptr, "names: the lead finds it");
    if (old == nullptr) return;
    check(bytes == layout(4, 8, kCap, kTok, kH).total, "names: the block's exact size is known");
    check(pid_alive((int) old->helper_pid, old->helper_born) && !pid_alive((int) old->helper_pid, old->helper_born + 1), "names: alive, and not under another birth");
    old->n_pairs = 77;   // something of this session
    Child b;
    check(b.start("--helper " + name) && b.wait_exit(10) == 3, "names: a second helper of that name is refused");
    check(old->n_pairs == 77 && old->helper_pid == a.pid() && hload(old->helper_state) == ST_SERVING, "names: the session is untouched");
    check(shm_create(name, 8192, err) == nullptr && err.find("already runs") != std::string::npos, "names: the reason is said");
    check(shm_create("a/b", 8192, err) == nullptr && shm_create("", 8192, err) == nullptr, "names: a name with a slash, an empty name");

    // bell: jobs posted around the moment the helper parks
    Bell bell;
    bell.ring();   // not opened (a helper that naps instead of parking): the lead rings at its end all the same
    check(bell.open(old, false, err), "bell: the lead opens it");
    std::mt19937 rng(7);
    const int kJobs = 20000;
    int late = 0;
    double worst = 0;
    for (int i = 1; i <= kJobs; ++i) {
        const uint32_t n = hload(old->job_seq) + 1;
        hstore(old->job_seq, n);
        bell.ring();
        const auto t = Clock::now();
        while (!reached(hload(old->done_seq), n) && since(t) < 5) cpu_pause();
        const double w = since(t);
        worst = std::max(worst, w);
        if (w > 0.3) ++late;
        if (w >= 5) break;
        for (uint32_t k = rng() % 400; k > 0; --k) cpu_pause();
        if (i % 2000 == 0) nap(30);
    }
    std::printf("     %d jobs, the longest answer %.2f ms, %llu rings\n", kJobs, worst * 1e3, (unsigned long long) bell.wakes());
    check(late == 0 && old->helper_experts == 0, "bell: no wake-up is lost");
    bell.close();

    // restart: killed while this lead holds the block
    a.kill_now();
    check(within(5, [&] { return !pid_alive((int) old->helper_pid); }), "restart: the lead sees the killed helper");
    old->n_pairs = 78;
    Child c;
    check(c.start("--helper " + name), "restart: a new helper starts under the same name");
    Hdr* fresh = open_wait(name, ST_SERVING, c.pid(), b2);
    check(fresh != nullptr, "restart: a new lead finds the new one");
    if (fresh != nullptr) {
        check(fresh->n_pairs == 0 && old->n_pairs == 78 && old->helper_pid == a.pid(), "restart: two separate blocks");
        shm_close(old, bytes);
        c.ask_stop();
        const int rc = c.wait_exit(10);
        if (rc != 0 && under_wine()) std::printf("skip stop: Wine does not pass Ctrl+Break to another process group\n");
        else check(rc == 0, "stop: a stop request ends the helper cleanly");
        if (rc == -1) c.kill_now();
        shm_close(fresh, b2);
        check(shm_open_existing(name, b2, err) == nullptr, "stop: the name is free again");
    } else { c.kill_now(); }

    lost_mark_clear(name);
    uint32_t pid = 0;
    uint64_t born = 0;
    check(!lost_mark_get(name, pid, born), "mark: none");
    lost_mark_set(name, 1234, 987654321012ull);
    check(lost_mark_get(name, pid, born) && pid == 1234 && born == 987654321012ull, "mark: set and read");
    lost_mark_clear(name);
    check(!lost_mark_get(name, pid, born), "mark: cleared");
}

// ---- serve_pipe() over a stream of threads
struct FakeGpu {
    Hdr* hd;
    uint32_t budget_us;
    std::mt19937 rng{11};
    std::vector<float> q8 = std::vector<float>(kTok * kH);   // as d_q8_: written behind every take, and by a job run from the host
    std::atomic<uint32_t> skip[kRing] = {};
    int32_t count = 0;
    std::atomic<uint32_t> refused{0}, raced{0};   // jobs given to `redo`: the take refused them; it had given up as they came
    std::vector<std::atomic<uint32_t>> runs;   // per job: how often it was computed
    std::deque<std::function<void()>> q;
    std::mutex mu;
    std::condition_variable cv, idle;
    bool busy = false, end = false;
    std::thread th;
    FakeGpu(Hdr* h, uint32_t b, size_t jobs) : hd(h), budget_us(b), runs(jobs + 2), th([this] { loop(); }) {}
    ~FakeGpu() { { std::lock_guard<std::mutex> l(mu); end = true; } cv.notify_all(); th.join(); }
    void loop() {
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> l(mu);
                busy = false;
                idle.notify_all();
                cv.wait(l, [&] { return end || !q.empty(); });
                if (q.empty()) return;
                f = std::move(q.front());
                q.pop_front();
                busy = true;
            }
            f();
        }
    }
    void push(std::function<void()> f) { { std::lock_guard<std::mutex> l(mu); q.push_back(std::move(f)); } cv.notify_all(); }
    float* x() const { return (float*) ((uint8_t*) hd + hd->off_x); }
    float* out() const { return (float*) ((uint8_t*) hd + hd->off_out); }
    static void load(const float* from, std::vector<float>& to) {
        for (size_t i = 0; i < to.size(); ++i) {
            uint32_t v;
            v = *(const volatile uint32_t*) &from[i];
            *(volatile uint32_t*) &to[i] = v;
            if (i % 16 == 0) std::this_thread::yield();   // wide enough for another writer to get between
        }
    }
    void compute(uint32_t n) {
        const int rows = hd->job.rows;
        for (int r = 0; r < rows; ++r) for (uint32_t i = 0; i < kH; ++i) out()[(size_t) r * kH + i] = q8[(size_t) (r % kTok) * kH + i] * 2.0f + (float) hd->job.layer;
        runs[n].fetch_add(1);
    }
    // Ops
    bool take(uint32_t n, uint32_t attempt) {
        push([this, n, attempt] {
            uint32_t st = kTaken;
            const auto t = Clock::now();
            while (!reached(hload(hd->job_seq), n)) {
                if (hload(hd->cancel) != 0) { st = kCancel; break; }
                if (budget_us != 0 && since(t) * 1e6 > (double) budget_us) { st = kGaveUp; break; }
                cpu_pause();
            }
            // between the decision and the moment the host can see it a job may be posted: hold that gap open now and then
            if (st == kGaveUp && attempt % 4 == 0) for (const auto g = Clock::now(); since(g) < 60e-6;) cpu_pause();
            count = st == kTaken && hd->ring[n & kRingMask] >= 0 ? hd->job.groups : 0;
            if (st == kTaken && count != 0 && hd->job.n_tok == 3 && n % 97 == 0) { st = kRedo; count = 0; refused.fetch_add(1); }   // a job the kernels refuse
            skip[n & kRingMask].store(st);
            if (st == kGaveUp) hstore(hd->gave_up, attempt);
        });
        push([this] { load(x(), q8); });
        return true;
    }
    bool run(uint32_t n, int32_t) { push([this, n] { if (count != 0) compute(n); }); return true; }
    bool give(uint32_t n, bool rows) {
        push([this, n, rows] {
            const uint32_t k = skip[n & kRingMask].load();
            if (k == kTaken || !rows) hstore(hd->done_seq, n);
            else if (k != kCancel) { if (k == kGaveUp) raced.fetch_add(1); hstore(hd->redo_seq, n); }
            hstore(hd->passed_seq, n);
        });
        return true;
    }
    bool flush() { return true; }
    bool classic(uint32_t n) { load(x(), q8); compute(n); return true; }
    bool drain() { std::unique_lock<std::mutex> l(mu); idle.wait(l, [&] { return q.empty() && !busy; }); return true; }
};

void test_pipe(const std::string& name, uint32_t budget_us, bool parks, int jobs, uint32_t gap_us) {
    std::string err;
    Hdr* hd = make_block(name, err, parks);
    if (hd == nullptr) { check(false, err.c_str()); return; }
    const uint64_t bytes = hd->total_bytes;
    hd->lead_pid = this_pid();
    hstore(hd->lead_ready, 1);
    Bell hb, lb;
    bool ok = hb.open(hd, true, err) && lb.open(hd, false, err);
    PipeStats st;
    std::vector<std::atomic<uint32_t>> runs(0);
    int wrong = 0, late = 0, twice = 0;
    uint32_t refused = 0, raced = 0;
    {
        FakeGpu gpu(hd, budget_us, (size_t) jobs);
        std::vector<uint8_t> has((size_t) jobs + 2, 0);
        std::thread host([&] { ok = serve_pipe(hd, gpu, hb, hd->lead_pid, 1, 4, 50.0, st) && ok; });
        std::mt19937 rng(budget_us + 3);
        for (uint32_t n = 1; n <= (uint32_t) jobs && late == 0; ++n) {
            const auto t0 = Clock::now();
            const double gap = (rng() % 3 == 0 ? 0.0 : (double) (rng() % (2 * gap_us + 1))) * 1e-6;
            while (since(t0) < gap) cpu_pause();
            while (!reached(hload(hd->passed_seq) + kRing - 16, n)) cpu_pause();
            const int layer = (int) (rng() % 4);
            if (rng() % 4 == 0) {
                hd->ring[n & kRingMask] = -layer - 1;
                hstore(hd->job_seq, n);
                if (parks) lb.ring();
                continue;
            }
            const int n_tok = 1 + (int) (rng() % kTok), rows = n_tok + (int) (rng() % 8);
            for (int t = 0; t < n_tok; ++t) for (uint32_t i = 0; i < kH; ++i) gpu.x()[(size_t) t * kH + i] = (float) (n * 8u + (uint32_t) t) + (float) i * 0.01f;
            std::memset(gpu.out(), 0, (size_t) rows * kH * 4);
            hd->job = Job{layer, n_tok, 1, std::min(rows, n_tok), 7};
            hd->job.status = 0;
            hd->ring[n & kRingMask] = layer;
            has[n] = 1;
            hstore(hd->job_seq, n);
            if (parks) lb.ring();
            const auto t = Clock::now();
            while (!reached(hload(hd->done_seq), n) && since(t) < 5) cpu_pause();
            if (since(t) >= 5) { ++late; break; }
            for (int r = 0; r < hd->job.rows; ++r) for (uint32_t i = 0; i < kH; ++i)
                if (gpu.out()[(size_t) r * kH + i] != ((float) (n * 8u + (uint32_t) r) + (float) i * 0.01f) * 2.0f + (float) layer) { ++wrong; r = 1000; break; }
        }
        hstore(hd->quit, 1);
        if (parks) lb.ring();
        host.join();
        for (size_t n = 1; n <= (size_t) jobs; ++n) if (gpu.runs[n].load() != has[n]) ++twice;
        refused = gpu.refused.load();
        raced = gpu.raced.load();
    }
    std::printf("     limit %u us, %s: %llu by queued kernels, %llu empty, %llu gave up, %llu from the host, %llu redone (%u refused, %u as the take gave up), %llu sleeps\n", budget_us,
                parks ? "parks" : "naps", (unsigned long long) st.jobs, (unsigned long long) st.empty, (unsigned long long) st.gave_up,
                (unsigned long long) st.classic, (unsigned long long) st.redone, refused, raced, (unsigned long long) st.parked);
    check(ok && late == 0, "pipe: every job is answered");
    check(wrong == 0, "pipe: with its own input");
    check(late != 0 || twice == 0, "pipe: computed exactly once");
    check(refused > 0 && st.redone == refused + raced, "pipe: refused jobs are run by the host");
    if (budget_us != 0) check(st.gave_up > 0 && st.classic > 0 && raced > 0, "pipe: both orders of the race happened");
    hb.close();
    lb.close();
    shm_remove(name);
    shm_close(hd, bytes);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--helper") == 0) return child_helper(argv[2]);
#if defined(_WIN32)
    if (GetConsoleCP() == 0) (void) AllocConsole();   // Ctrl+Break reaches a child only through a console both share
    (void) SetConsoleCtrlHandler([](DWORD t) -> BOOL { std::printf("     the test itself got console event %lu\n", t); std::fflush(stdout); return TRUE; }, TRUE);
#endif
    const std::string name = "rshm-test-" + std::to_string(this_pid());
    if (argc < 2 || std::strcmp(argv[1], "--pipe") != 0) test_processes(name);
    test_pipe(name + "-a", 0, false, 20000, 5);
    test_pipe(name + "-b", 20, false, 20000, 20);
    test_pipe(name + "-c", 20, true, 20000, 20);
    test_pipe(name + "-d", 200, true, 5000, 200);
    std::printf(g_failed == 0 ? "PASS\n" : "%d FAILED\n", g_failed);
    return g_failed != 0;
}
