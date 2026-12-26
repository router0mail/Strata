// rshm_probe - does the expert helper's hand-off work on this PC, and how long does a layer take?  A small program for a PC with cards of
// two makes: the CUDA build and the HIP build of it talk to each other as the lead and the helper do.  No model is needed.
//
//   rshm_probe info                            the PC, the card, its link
//   rshm_probe check [--device N]              one process: is the named block accepted by the GPU runtime; does a running kernel see
//                                              the host's write; does the time limit hold
//   rshm_probe serve NAME [--device N] [--take-us U]     the helper (start this first); ends after the lead, or by itself after two minutes
//   rshm_probe lead NAME [--jobs J]            the lead: times a round trip per layer, both hand-offs, and the first job after a pause
//
// No kernel here can hold the card for long: every wait ends inside the kernel, after 0.2 s at most, by the card's clock and by a count, also
// when this program is killed (Windows resets a display card that is busy for 2 s).
#include <cuda_runtime.h>

#include "../../src/core/remote_pipe_kernels.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#if defined(_WIN32)
#include <windows.h>
#endif
#include <vector>

using namespace strata::core::rshm;
using Clock = std::chrono::steady_clock;

namespace probe {   // named: nvcc mixes up two unnamed ones that hold kernels
constexpr uint32_t kMaxTakeUs = 200000;
constexpr uint32_t kH = 2048, kTok = 8, kCap = 128, kLayers = 48, kExperts = 512;   // the sizes of a real window, about
double us(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }
bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("  FAILED %s: %s\n", what, cudaGetErrorString(e));
    (void) cudaGetLastError();
    return false;
}
void hand_over(cudaStream_t s) {
#if defined(_WIN32)
    (void) cudaStreamQuery(s);
#else
    (void) s;
#endif
}

/// The card to use: the discrete one with the most memory (an integrated one is listed too).
int best_device() {
    int n = 0, best = -1;
    size_t most = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { (void) cudaGetLastError(); n = 0; }
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        const size_t m = p.integrated ? 1 : (size_t) p.totalGlobalMem;
        if (m > most) { most = m; best = i; }
    }
    return best;
}
#if defined(STRATA_USE_HIP)
constexpr const char* kMake = "AMD";
#else
constexpr const char* kMake = "NVIDIA";
#endif

// the stand-ins for the activation and the expert kernels: x copied to the card, then rows of it computed and written to the block
__global__ void k_read_x(const float* __restrict__ x, float* __restrict__ d) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < (int) (kTok * kH)) d[i] = x[i];
}
__global__ void k_rows(const float* __restrict__ d, const int32_t* __restrict__ count, const int32_t* __restrict__ start,
                       const int32_t* __restrict__ tok, float* __restrict__ out) {
    const int r = (int) blockIdx.x;
    if (*count == 0 || r >= start[*count]) return;
    for (int i = (int) threadIdx.x; i < (int) kH; i += (int) blockDim.x) out[(size_t) r * kH + i] = d[(size_t) tok[r] * kH + i] * 2.0f + 1.0f;
}
// waits for *flag >= v, at most budget_us; res[0] = seen, res[1] = microseconds waited
__global__ void k_wait(const uint32_t* flag, uint32_t v, uint32_t budget_us, uint32_t* res) {
    const unsigned long long t0 = pipe_now_ns();
    uint32_t seen = 0;
    unsigned long long dt = 0;
    if (budget_us > 200000u) budget_us = 200000u;
    for (uint32_t it = 0; it < budget_us * 8u + 10000u; ++it) {
        if ((int32_t) (sys_load(flag) - v) >= 0) { seen = 1; break; }
        dt = pipe_now_ns() - t0;
        if (dt > (unsigned long long) budget_us * 1000ull) break;
        pipe_pause();
    }
    dt = pipe_now_ns() - t0;
    sys_store(res + 1, (uint32_t) (dt / 1000ull));
    sys_store(res, seen + 1u);
}

struct Meta {
    unsigned long long ptr[kCap];
    int32_t start[kCap + 1], dst[kCap], tok[kCap];
    int32_t count;
};

struct Gpu {
    Hdr* hd = nullptr;
    uint64_t bytes = 0;
    uint32_t take_us = 0;
    cudaStream_t s = nullptr, s2 = nullptr;
    float *zx = nullptr, *zout = nullptr, *dx = nullptr;
    uint32_t* zdone = nullptr;
    PipeView v{};
    Meta* dm = nullptr;
    Meta *hm = nullptr, *zm = nullptr;
    unsigned long long* dslots = nullptr;
    uint32_t* dskip = nullptr;

    template <class T> T* dev_ptr(T* host, bool& ok) {   // the block's part as the card sees it
        void* z = nullptr;
        if (ok) ok = ck(cudaHostGetDevicePointer(&z, (void*) host, 0), "map the block");
        return (T*) z;
    }
    bool open(int device, bool report) {
        cudaDeviceProp p{};
        if (device < 0) { std::printf("  No %s card found (or its driver is not installed).\n", kMake); return false; }
        if (!ck(cudaSetDevice(device), "cudaSetDevice") || !ck(cudaGetDeviceProperties(&p, device), "device properties")) return false;
        std::snprintf(hd->helper_dev, sizeof hd->helper_dev, "%s", p.name);
        const cudaError_t e = cudaHostRegister(hd, (size_t) bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (report || e != cudaSuccess) std::printf("  %s: registering the named block (%llu KiB): %s\n", p.name, (unsigned long long) (bytes >> 10),
                                                    e == cudaSuccess ? "accepted" : cudaGetErrorString(e));
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            std::printf("  RESULT: this %s card does NOT accept the shared block. That is an answer we need, not a fault of your PC.\n", kMake);
            return false;
        }
        uint8_t* b = (uint8_t*) hd;
        bool ok = true;
        zx = dev_ptr((float*) (b + hd->off_x), ok);
        zout = dev_ptr((float*) (b + hd->off_out), ok);
        v.job_seq = dev_ptr(&hd->job_seq.v, ok);
        v.cancel = dev_ptr(&hd->cancel.v, ok);
        v.ring = dev_ptr(hd->ring, ok);
        v.job = dev_ptr(&hd->job, ok);
        v.groups = dev_ptr((int32_t*) (b + hd->off_groups), ok);
        v.done = zdone = dev_ptr(&hd->done_seq.v, ok);
        v.passed = dev_ptr(&hd->passed_seq.v, ok);
        v.redo = dev_ptr(&hd->redo_seq.v, ok);
        v.gave_up = dev_ptr(&hd->gave_up.v, ok);
        v.cap = hd->cap;
        const std::vector<unsigned long long> slots((size_t) kLayers * kExperts, 1ull);
        return ok && ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream") && ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "stream") &&
               ck(cudaMalloc((void**) &dx, (size_t) kTok * kH * 4), "memory") && ck(cudaMalloc((void**) &dm, sizeof(Meta)), "memory") &&
               ck(cudaMalloc((void**) &dskip, kRing * 4), "memory") && ck(cudaMalloc((void**) &dslots, slots.size() * 8), "memory") &&
               ck(cudaMemcpy(dslots, slots.data(), slots.size() * 8, cudaMemcpyHostToDevice), "memory") &&
               ck(cudaHostAlloc((void**) &hm, sizeof(Meta), cudaHostAllocMapped | cudaHostAllocPortable), "pinned memory") &&
               ck(cudaHostGetDevicePointer((void**) &zm, hm, 0), "pinned memory") && first_kernel();
    }
    bool first_kernel() {
        read_x(s);
        const cudaError_t a = cudaGetLastError(), b = cudaStreamSynchronize(s);
        if (a == cudaSuccess && b == cudaSuccess) return true;
        (void) cudaGetLastError();
        std::printf("  RESULT: this program could not run on this %s card (%s). Please send the log.\n", kMake, cudaGetErrorString(a != cudaSuccess ? a : b));
        return false;
    }
    void read_x(cudaStream_t q) { k_read_x<<<(kTok * kH + 255) / 256, 256, 0, q>>>(zx, dx); }
    // Ops of serve_pipe
    bool take(uint32_t n, uint32_t attempt) {
        const cudaError_t e = take_async(v, n, attempt, take_us, (int32_t) kCap, dslots, (int32_t) kExperts, PipeMeta{dm->ptr, dm->start, dm->dst, dm->tok, &dm->count},
                                         dskip + (n & kRingMask), s);
        read_x(s);
        return ck(e, "take");
    }
    bool run(uint32_t, int32_t) { k_rows<<<(unsigned) std::max(1, hd->job.rows), 256, 0, s>>>(dx, &dm->count, dm->start, dm->tok, zout); return true; }
    bool give(uint32_t n, bool rows) { return ck(give_async(v, n, rows, dskip + (n & kRingMask), s), "give"); }
    bool flush() { hand_over(s); return true; }
    bool drain() { return ck(cudaStreamSynchronize(s), "drain"); }
    void launch(cudaStream_t q) {   // the classic way, from this host
        void* g = (uint8_t*) hd + hd->off_groups;
        std::memcpy(hm->start, Groups::start(g, kCap), (size_t) (hd->job.groups + 1) * 4);
        std::memcpy(hm->tok, Groups::tok(g, kCap), (size_t) hd->job.rows * 4);
        hm->count = hd->job.groups;
        read_x(q);
        k_rows<<<(unsigned) std::max(1, hd->job.rows), 256, 0, q>>>(dx, &zm->count, zm->start, zm->tok, zout);
    }
    bool classic(uint32_t) { launch(s2); return ck(cudaStreamSynchronize(s2), "job"); }
};

Hdr* make(const std::string& name, uint64_t& bytes, std::string& err, bool parks) {
    const Layout L = layout(kLayers, kExperts, kCap, kTok, kH);
    auto* hd = (Hdr*) shm_create(name, L.total, err);
    if (hd == nullptr) return nullptr;
    bytes = hd->total_bytes = L.total;
    hd->helper_pid = this_pid();
    hd->helper_born = pid_born(hd->helper_pid);
    hd->cap = kCap; hd->max_t = kTok; hd->h = kH; hd->n_layers = kLayers; hd->n_expert = kExperts;
    hd->off_pairs = L.off_pairs; hd->off_groups = L.off_groups; hd->off_x = L.off_x; hd->off_out = L.off_out;
    hd->helper_parks = parks ? 1 : 0;
    return hd;
}
void publish(Hdr* hd) { hd->version = kVersion; full_fence(); hd->magic = kMagic; hstore(hd->helper_state, ST_IDLE); }

int info() {
#if defined(_WIN32)
    using Fn = LONG(WINAPI*)(OSVERSIONINFOW*);
    OSVERSIONINFOW v{};
    v.dwOSVersionInfoSize = sizeof v;
    if (const auto f = (Fn) (void*) GetProcAddress(GetModuleHandleA("ntdll.dll"), "RtlGetVersion")) (void) f(&v);
    std::printf("Windows %lu.%lu build %lu, %lu logical processors\n", v.dwMajorVersion, v.dwMinorVersion, v.dwBuildNumber, GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
#endif
    int n = 0, drv = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { (void) cudaGetLastError(); n = 0; }
    (void) cudaDriverGetVersion(&drv);
    std::printf("%s: %d card(s), driver interface %d\n", kMake, n, drv);
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, i) == cudaSuccess) std::printf("  card %d: %s, %.1f GB%s%s\n", i, p.name, (double) p.totalGlobalMem / 1e9, p.integrated ? ", integrated" : "", i == best_device() ? "  <- used" : "");
    }
    const int d = best_device();
    if (d < 0) return 1;
    // the link: 64 MiB of pinned memory there and back
    void *h = nullptr, *g = nullptr;
    constexpr size_t N = 64u << 20;
    cudaStream_t s = nullptr;
    if (!ck(cudaSetDevice(d), "card") || !ck(cudaHostAlloc(&h, N, cudaHostAllocPortable), "pinned memory") || !ck(cudaMalloc(&g, N), "card memory") ||
        !ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream")) return 1;
    for (const bool up : {true, false}) {
        double best = 1e30;
        for (int i = 0; i < 5; ++i) {
            const auto t = Clock::now();
            if (!ck(up ? cudaMemcpyAsync(g, h, N, cudaMemcpyHostToDevice, s) : cudaMemcpyAsync(h, g, N, cudaMemcpyDeviceToHost, s), "copy") || !ck(cudaStreamSynchronize(s), "copy")) return 1;
            best = std::min(best, us(t));
        }
        std::printf("  copy %s the card: %.1f GB/s\n", up ? "to" : "from", (double) N / best / 1e3);
    }
    return 0;
}

int check(int device) {
    std::string err;
    Gpu g;
    g.hd = make("strata-probe-" + std::to_string(this_pid()), g.bytes, err, false);
    if (g.hd == nullptr) { std::printf("  FAILED the named block: %s\n", err.c_str()); return 1; }
    if (!g.open(device, true)) return 3;
    int bad = 0;
    // 1. in place: a kernel reads x from the block and writes rows to it
    float* x = (float*) ((uint8_t*) g.hd + g.hd->off_x);
    float* out = (float*) ((uint8_t*) g.hd + g.hd->off_out);
    int wrong = 0;
    for (int round = 0; round < 200; ++round) {
        for (uint32_t i = 0; i < kTok * kH; ++i) x[i] = (float) (round * 7 + (int) (i % 1000));
        g.hm->count = 1; g.hm->start[0] = 0; g.hm->start[1] = kTok;
        for (uint32_t t = 0; t < kTok; ++t) g.hm->tok[t] = (int32_t) t;
        g.read_x(g.s);
        k_rows<<<kTok, 256, 0, g.s>>>(g.dx, &g.zm->count, g.zm->start, g.zm->tok, g.zout);
        if (!ck(cudaStreamSynchronize(g.s), "kernel on the block")) return 1;
        for (uint32_t i = 0; i < kTok * kH; ++i) wrong += out[i] != x[i] * 2.0f + 1.0f;
    }
    std::printf("  read and written in place, 200 rounds: %s\n", wrong == 0 ? "correct" : "WRONG VALUES");
    bad += wrong != 0;
    // 2. a running kernel sees the host's write
    uint32_t* zres = g.v.passed;
    int seen = 0;
    std::vector<double> lag;
    for (uint32_t n = 1; n <= 100; ++n) {
        hstore(g.hd->passed_seq, 0);
        k_wait<<<1, 1, 0, g.s>>>(g.v.job_seq, n, 200000u, zres);
        hand_over(g.s);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        const auto t = Clock::now();
        hstore(g.hd->job_seq, n);
        while (hload(g.hd->passed_seq) == 0 && us(t) < 2e6) cpu_pause();
        lag.push_back(us(t));
        seen += hload(g.hd->passed_seq) == 2;
        if (!ck(cudaStreamSynchronize(g.s), "wait kernel")) return 1;
    }
    std::sort(lag.begin(), lag.end());
    std::printf("  a running kernel sees the host's write: %d of 100; there and back %.1f us (median), %.1f us (worst)\n", seen, lag[50], lag[99]);
    bad += seen != 100;
    // 3. the limit
    for (const uint32_t lim : {1000u, 20000u, 100000u}) {
        hstore(g.hd->passed_seq, 0);
        const auto t = Clock::now();
        k_wait<<<1, 1, 0, g.s>>>(g.v.job_seq, 1000u, lim, zres);
        if (!ck(cudaStreamSynchronize(g.s), "limited wait")) return 1;
        const double all = us(t);
        std::printf("  a wait limited to %u us ended after %u us on the card, %.0f us with the launch%s\n", lim, g.hd->passed_seq.pad[0], all,
                    hload(g.hd->passed_seq) == 1 ? "" : "  WRONG: it reports a job");
        bad += hload(g.hd->passed_seq) != 1 || g.hd->passed_seq.pad[0] > lim * 3 + 2000;
    }
    std::printf(bad == 0 ? "  CHECK PASSED\n" : "  CHECK FAILED\n");
    return bad != 0;
}

int serve(const std::string& name, int device, uint32_t take_us) {
    std::string err;
    Gpu g;
    g.take_us = std::clamp<uint32_t>(take_us, 1u, kMaxTakeUs);   // never without a limit
    stop_install();
    g.hd = make(name, g.bytes, err, true);
    if (g.hd == nullptr) { std::printf("%s\n", err.c_str()); return 1; }
    Bell bell;
    if (!g.open(device, true) || !bell.open(g.hd, true, err)) { if (!err.empty()) std::printf("%s\n", err.c_str()); return 3; }
    publish(g.hd);
    std::printf("helper %s on %s, a take waits at most %u us; now start: rshm_probe lead %s   (Ctrl+C ends this one)\n", name.c_str(), g.hd->helper_dev, g.take_us, name.c_str());
    std::fflush(stdout);
    uint32_t seen = hload(g.hd->lead_ready);
    auto quiet = Clock::now();
    while (!stop_requested() && us(quiet) < 120e6) {
        const uint32_t ls = hload(g.hd->lead_ready);
        if (ls == seen) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
        seen = ls;
        hstore(g.hd->helper_state, ST_SERVING);
        hstore(g.hd->helper_ready, ls);
        if (g.hd->n_pairs == 0) break;   // the lead is done
        if (g.hd->n_pairs == 1) {   // the hand-off inside a running kernel
            PipeStats st;
            (void) serve_pipe(g.hd, g, bell, g.hd->lead_pid, ls, kLayers, 20000.0, st);
            std::printf("session %u: %llu jobs by queued kernels, %llu takes gave up, %llu jobs from the host, %llu redone, %llu sleeps\n", ls, (unsigned long long) st.jobs,
                        (unsigned long long) st.gave_up, (unsigned long long) st.classic, (unsigned long long) st.redone, (unsigned long long) st.parked);
        } else {                    // kernels launched per layer
            uint32_t last = 0;
            Idle idle(g.hd, &bell, 20000.0, 50);
            for (uint32_t it = 1; !stop_requested(); ++it) {
                const uint32_t js = hload(g.hd->job_seq);
                if (js != last) {
                    last = js;
                    g.launch(g.s);
                    (void) signal_async(g.zdone, js, g.s);
                    hand_over(g.s);
                    hstore(g.hd->passed_seq, js);
                    idle.active();
                    continue;
                }
                if (hload(g.hd->quit) != 0 || ((it & 0xfffu) == 0 && !pid_alive((int) g.hd->lead_pid))) break;
                idle.wait([&] { return hload(g.hd->job_seq) != last || hload(g.hd->quit) != 0; }, 50);
            }
            (void) g.drain();
        }
        std::fflush(stdout);
        hstore(g.hd->helper_state, ST_IDLE);
        quiet = Clock::now();
    }
    (void) cudaHostUnregister(g.hd);
    bell.close();
    shm_remove(name);
    shm_close(g.hd, g.bytes);
    stop_finished();
    return 0;
}

int lead(const std::string& name, int jobs) {
    std::string err;
    uint64_t bytes = 0;
    Hdr* hd = nullptr;
    for (const auto t = Clock::now(); us(t) < 20e6; std::this_thread::sleep_for(std::chrono::milliseconds(100))) {   // the helper may still be starting
        hd = (Hdr*) shm_open_existing(name, bytes, err);
        if (hd != nullptr && hd->magic == kMagic && pid_alive((int) hd->helper_pid, hd->helper_born)) break;
        if (hd != nullptr) shm_close(hd, bytes);
        hd = nullptr;
    }
    if (hd == nullptr || hd->magic != kMagic || hd->version != kVersion || hd->h != kH) { std::printf("no helper %s: %s\n", name.c_str(), err.c_str()); return 1; }
    Bell bell;
    if (!bell.open(hd, false, err)) { std::printf("%s\n", err.c_str()); return 1; }
    std::printf("helper card: %s\n%-34s %6s %8s %8s %8s %8s %8s\n", hd->helper_dev, "round trip per layer, us", "rows", "median", "p90", "p99", "worst", "wrong");
    float* x = (float*) ((uint8_t*) hd + hd->off_x);
    const float* out = (const float*) ((uint8_t*) hd + hd->off_out);
    void* gt = (uint8_t*) hd + hd->off_groups;
    int bad = 0;
    for (const uint32_t mode : {1u, 2u, 1u, 2u}) {
        const auto w0 = Clock::now();
        while (hload(hd->helper_state) != ST_IDLE && us(w0) < 5e6) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        hd->lead_pid = this_pid();
        hd->lead_born = pid_born(hd->lead_pid);
        hd->n_pairs = mode;
        for (Line* l : {&hd->job_seq, &hd->done_seq, &hd->passed_seq, &hd->redo_seq, &hd->gave_up, &hd->quit}) hstore(*l, 0);
        const uint32_t ses = hload(hd->lead_ready) + 1;
        hstore(hd->lead_ready, ses);
        while (hload(hd->helper_ready) != ses && us(w0) < 1e7) cpu_pause();
        if (hload(hd->helper_ready) != ses) { std::printf("the helper does not answer\n"); return 1; }
        uint32_t seq = 0;
        const char* what = mode == 1 ? "taken inside a running kernel" : "launched per layer";
        for (const int part : {0, 1, 2}) {   // one token, eight tokens, eight tokens after a pause of 300 ms
            const int n_tok = part == 0 ? 1 : (int) kTok, rows = n_tok * 6, cnt = part == 2 ? 8 : jobs;
            std::vector<double> t_us;
            int wrong = 0;
            const auto t_part = Clock::now();
            for (int i = 0; i < cnt && (i < 20 || us(t_part) < 2.5e6); ++i) {
                if (part == 2) std::this_thread::sleep_for(std::chrono::milliseconds(300));
                else { const auto p = Clock::now(); while (us(p) < 150.0) cpu_pause(); }   // the lead's own work between two layers
                for (uint32_t k = 0; k < (uint32_t) n_tok * kH; k += 64) x[k] = (float) (i + (int) k);
                Groups::expert(gt, kCap)[0] = i % (int) kExperts;
                Groups::start(gt, kCap)[0] = 0;
                Groups::start(gt, kCap)[1] = rows;
                for (int r = 0; r < rows; ++r) { Groups::dst(gt, kCap)[r] = r; Groups::tok(gt, kCap)[r] = r % n_tok; }
                hd->job = Job{i % (int) kLayers, n_tok, 1, rows, 0};
                hd->ring[(seq + 1) & kRingMask] = i % (int) kLayers;
                const auto t = Clock::now();
                hstore(hd->job_seq, ++seq);
                bell.ring();
                while (!reached(hload(hd->done_seq), seq) && us(t) < 3e6) cpu_pause();
                t_us.push_back(us(t));
                if (t_us.back() >= 3e6) { std::printf("RESULT: no answer from the helper within 3 s (%s, job %u). Please send the log.\n", what, seq); return 1; }
                for (int r = 0; r < rows; ++r) for (uint32_t k = 0; k < kH; k += 64) wrong += out[(size_t) r * kH + k] != x[(size_t) (r % n_tok) * kH + k] * 2.0f + 1.0f;
            }
            std::sort(t_us.begin(), t_us.end());
            const auto q = [&](double f) { return t_us[std::min(t_us.size() - 1, (size_t) (f * (double) t_us.size()))]; };
            std::printf("%-34s %6d %8.1f %8.1f %8.1f %8.1f %8d\n", part == 2 ? "  first job after a 300 ms pause" : what, rows, q(0.5), q(0.9), q(0.99), t_us.back(), wrong);
            std::fflush(stdout);
            bad += wrong != 0;
        }
        hstore(hd->quit, 1);
        bell.ring();
    }
    for (const auto t = Clock::now(); hload(hd->helper_state) != ST_IDLE && us(t) < 5e6;) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    hd->n_pairs = 0;
    hstore(hd->lead_ready, hload(hd->lead_ready) + 1);
    bell.close();
    shm_close(hd, bytes);
    std::printf(bad == 0 ? "DONE\n" : "DONE, WITH WRONG VALUES\n");
    return bad != 0;
}
}  // namespace probe

int main(int argc, char** argv) {
    int device = -1, jobs = 5000;
    uint32_t take_us = 100000;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--device") device = std::atoi(argv[i + 1]);
        if (a == "--jobs") jobs = std::max(20, std::atoi(argv[i + 1]));
        if (a == "--take-us") take_us = (uint32_t) std::atoi(argv[i + 1]);
    }
    const std::string m = argc > 1 ? argv[1] : "";
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (m == "info") return probe::info();
    if (device < 0 && m != "lead") device = probe::best_device();
    if (m == "check") return probe::check(device);
    if (m == "serve" && argc > 2) return probe::serve(argv[2], device, take_us);
    if (m == "lead" && argc > 2) return probe::lead(argv[2], jobs);
    std::printf("rshm_probe info | check [--device N] | serve NAME [--device N] [--take-us U] | lead NAME [--jobs J]\n");
    return 2;
}
