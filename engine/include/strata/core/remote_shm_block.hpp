#pragma once
// remote_shm_block.hpp - the host side of the cross-process expert helper's shared block (remote_shm.hpp): its layout, the
// named mapping, the wake-up, the alive check, the stop request and the lost mark, on Linux and on Windows.  No GPU header, so
// the host part has a test of its own that runs without a card (tests/core/remote_shm_test.cpp).
//
// Linux: a POSIX shm object, /dev/shm/NAME.  Windows: a named section backed by the page file, Local\strata-rshm-NAME[.g] (both
// processes in one login session).  A section lives as long as any process maps it and cannot be unlinked, so a helper that
// starts while a lead still holds its dead predecessor's block takes the next free generation g; a lead opens the one whose
// helper is alive.
//
// Per-session handshake (host side):
//   helper: create, fill the static fields, helper_state = IDLE
//   lead  : open, check magic / version / geometry / layout signature, wait for IDLE, write the session fields and the
//           pair list, reset the job lines, lead_ready = session
//   helper: helper_state = LOADING, upload the listed experts (kept when the next session lists the same pairs),
//           helper_ready = session, helper_state = SERVING
//   lead  : quit = 1 when it closes; the helper also drops the session when the lead's process is gone
// Per layer-window: the lead writes {layer, n_tok, groups, rows}, the group table and x, then job_seq = n; the helper
// computes and writes the compact rows, then done_seq = n (job_status != 0: the helper failed that job).
#include <cstddef>
#include <cstdint>
#include <string>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

namespace strata::core::rshm {

constexpr uint32_t kMagic = 0x524e4651u;   // "QFNR"
constexpr uint32_t kVersion = 3;
// v2: every layer-window is a job (job_seq counts layers, ring[seq & kRingMask] = its layer, or -(layer + 1) for a job the helper
// has no rows in, which the lead does not wait for), so the helper can queue each job's kernels before it arrives and its GPU
// takes the job inside a running kernel (STRATA_RSHM_PIPE).  passed_seq: the last job the helper's stream went past (done or not);
// redo_seq: a queued job the helper's kernels could not take and its host runs the classic way; cancel: the helper host ends its
// queued kernels.
// v3: a queued take may have a time limit (remote_pipe.hpp): gave_up = the number of the take that ended without a job.  parked /
// bell: the helper's host thread sleeps, and the lead wakes it (Bell).  helper_born / lead_born: a pid alone can be reused.
constexpr uint32_t kRing = 256, kRingMask = kRing - 1;

enum HelperState : uint32_t { ST_NONE = 0, ST_IDLE = 1, ST_LOADING = 2, ST_SERVING = 3, ST_FAILED = 4 };

struct alignas(128) Line {
    uint32_t v;
    uint32_t pad[31];
};

struct alignas(128) Job {
    int32_t layer, n_tok, groups, rows;
    int32_t status;   // helper: 0 ok, else failed (helper_err says why)
};

struct Hdr {
    uint32_t magic, version;
    uint64_t total_bytes;
    // ---- static, written by the helper at creation ----
    uint32_t helper_pid, cap, max_t, h, ff, n_layers, n_expert, pad0;
    uint64_t layout_sig;     // FNV-1a over the expert layout (both sides must have loaded the same model)
    uint64_t helper_free;    // VRAM bytes the helper offers for expert slots
    char helper_dev[96];
    uint64_t off_pairs, off_groups, off_x, off_out;
    // ---- per session, written by the lead before lead_ready ----
    uint32_t lead_pid, n_pairs, timeout_ms, pad1;
    // ---- per session, written by the helper before helper_ready ----
    uint64_t shard_bytes;
    uint32_t helper_experts;
    float load_s;
    char helper_err[256];
    uint64_t helper_born, lead_born;
    uint32_t helper_parks;   // the helper's host thread sleeps on the bell between answers: the lead rings when `parked` is set
    Line helper_state, lead_ready, helper_ready, quit;
    Line job_seq, done_seq;
    Job job;
    Line passed_seq, redo_seq, cancel, gave_up, parked, bell;
    int32_t ring[kRing];
};

// The two processes may come from two compilers (MSVC under CUDA, clang under HIP): both must lay the block out alike.
static_assert(sizeof(Hdr) == 3200 && offsetof(Hdr, off_pairs) == 160 && offsetof(Hdr, helper_born) == 480 && offsetof(Hdr, job_seq) == 1024 &&
              offsetof(Hdr, job) == 1280 && offsetof(Hdr, ring) == 2176, "the shared block's layout changed: raise kVersion and these numbers");

// the group table of one job: per group its expert and first row; per row its packed destination and token
struct Groups {
    static uint64_t bytes(uint32_t cap) { return (uint64_t) (4 * cap + 1) * 4; }
    static int32_t* expert(void* p, uint32_t) { return (int32_t*) p; }
    static int32_t* start(void* p, uint32_t cap) { return (int32_t*) p + cap; }
    static int32_t* dst(void* p, uint32_t cap) { return (int32_t*) p + 2 * cap + 1; }
    static int32_t* tok(void* p, uint32_t cap) { return (int32_t*) p + 3 * cap + 1; }
};

struct Layout {
    uint64_t off_pairs, off_groups, off_x, off_out, total;
};

inline uint64_t align4k(uint64_t x) { return (x + 4095ull) & ~4095ull; }

inline Layout layout(uint32_t n_layers, uint32_t n_expert, uint32_t cap, uint32_t max_t, uint32_t h) {
    Layout L{};
    uint64_t o = align4k(sizeof(Hdr));
    L.off_pairs = o;  o = align4k(o + (uint64_t) n_layers * n_expert * 8);
    L.off_groups = o; o = align4k(o + Groups::bytes(cap));
    L.off_x = o;      o = align4k(o + (uint64_t) max_t * h * 4);
    L.off_out = o;    o = align4k(o + (uint64_t) cap * h * 4);
    L.total = o;
    return L;
}

// ---- the compiler's part: MSVC has none of the GCC builtins.  x64 stores are releases and loads are acquires; the barrier only
// keeps the compiler from moving code across them.
#if defined(_MSC_VER) && !defined(__clang__)
inline uint32_t hload(const Line& l) { const uint32_t v = *(const volatile uint32_t*) &l.v; _ReadWriteBarrier(); return v; }
inline void hstore(Line& l, uint32_t v) { _ReadWriteBarrier(); *(volatile uint32_t*) &l.v = v; }
inline void full_fence() { _mm_mfence(); }
inline void cpu_pause() { _mm_pause(); }
#else
inline uint32_t hload(const Line& l) { return __atomic_load_n(&l.v, __ATOMIC_ACQUIRE); }
inline void hstore(Line& l, uint32_t v) { __atomic_store_n(&l.v, v, __ATOMIC_RELEASE); }
inline void full_fence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#endif
}
#endif

/// Sequence numbers wrap: has `seq` reached `n`?
inline bool reached(uint32_t seq, uint32_t n) { return (int32_t) (seq - n) >= 0; }

// ---- the named block; name without a leading '/'
/// Helper: a new block of zeros.  Fails when a helper of that name is alive (its session would be wiped).
void* shm_create(const std::string& name, uint64_t bytes, std::string& err);
/// Lead: the block of the living helper `name`, else a dead one's (the caller checks), else null.
void* shm_open_existing(const std::string& name, uint64_t& bytes, std::string& err);
void shm_close(void* p, uint64_t bytes);
/// Helper, at its end: the name is free again (Windows: when every process has closed the block).
void shm_remove(const std::string& name);

// ---- processes
uint32_t this_pid();
/// When the process started, in the system's own unit; 0 = no such process or not known.
uint64_t pid_born(uint32_t pid);
/// The process `pid` that started at `born` (0: any) still runs.
bool pid_alive(int pid, uint64_t born = 0);

// ---- the helper's sleep between answers.  Helper: park(ready, ms) = sleep until the lead rings, `ms` passed, or `ready` holds.
// Lead: after a store the helper may be waiting for, ring().  Both sides put a full fence between their store and their load
// (helper: parked, then what it waits for; lead: job_seq, then parked), so one of them always sees the other.
class Bell {
public:
    Bell() = default;
    ~Bell() { close(); }
    Bell(const Bell&) = delete;
    Bell& operator=(const Bell&) = delete;
    /// Helper: makes the wake-up object of `hd` (after helper_pid is set).  Lead: opens it.
    bool open(Hdr* hd, bool helper, std::string& err);
    void close();
    template <class Ready> void park(Ready ready, uint32_t ms) {
        const uint32_t seen = hload(hd_->bell);
        hstore(hd_->parked, 1);
        full_fence();
        if (!ready()) { sleep_(seen, ms); ++sleeps_; }
        hstore(hd_->parked, 0);
    }
    /// Without open() (a helper that never parks): nothing to wake.
    void ring() {
        if (hd_ == nullptr) return;
        full_fence();
        if (hload(hd_->parked) != 0) wake_();
    }
    uint64_t sleeps() const { return sleeps_; }
    uint64_t wakes() const { return wakes_; }

private:
    void sleep_(uint32_t seen, uint32_t ms);
    void wake_();
    Hdr* hd_ = nullptr;
    void* event_ = nullptr;   // Windows
    uint64_t sleeps_ = 0, wakes_ = 0;
};

// ---- the helper's stop request: SIGTERM / SIGINT / SIGHUP, on Windows Ctrl+C, Ctrl+Break, closing the console, log-off, shutdown
void stop_install();
bool stop_requested();
/// The helper's clean-up is done (Windows ends a closed console's process as soon as its handler returns, so the handler waits for this).
void stop_finished();

// ---- "the helper NAME was lost while an engine used it": a file that outlives both processes
void lost_mark_set(const std::string& name, uint32_t pid, uint64_t born);
/// False: no mark.  True with pid 0: a mark that cannot be read.
bool lost_mark_get(const std::string& name, uint32_t& pid, uint64_t& born);
void lost_mark_clear(const std::string& name);

/// Binds the calling thread to one logical processor.
bool bind_thread(int cpu);

}  // namespace strata::core::rshm
