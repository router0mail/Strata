#pragma once
// remote_pipe.hpp - the expert helper's host loop for jobs its GPU takes inside a queued kernel (STRATA_RSHM_PIPE, remote_shm.hpp).
// The decisions only: what is queued, when, and who computes a job.  The GPU work is `Ops`, so that the test without a card
// (tests/core/remote_shm_test.cpp) drives this same loop with threads in the GPU's place.
//
// One `take` kernel is queued ahead for the next job n.  It waits on job_seq inside the GPU and ends in one of these ways, which it
// writes to skip[n & kRingMask] for the `give` kernel behind it:
//   kTaken    it has the job: the expert kernels run, `give` publishes done = n
//   kRedo     it cannot run the job (an expert not held here, a bad table): `give` ends, this host runs the job (classic)
//   kGaveUp   its time limit passed with no job.  It also stores its own number `attempt` on gave_up.
//   kCancel   the session ended
// The time limit exists because Windows resets a display card whose kernel runs for 2 s; without one (0) a take waits for ever.
//
// The race "the take gives up while the lead posts": the take alone decides, once, and never both.  This host may see it in two orders:
//   the job first    it queues the expert kernels and `give`; the take wrote count 0 and kGaveUp, so they compute nothing and `give`
//                    publishes redo = n: this host runs the job
//   gave_up first    no take is queued any more (head = false): the job, posted already or later, is run by this host
// In both the job is done exactly once.  After a give-up nothing is queued again before the next job, so an idle helper leaves its
// card alone, and only the first job after a pause pays for a launch.
#include "strata/core/remote_shm_block.hpp"

#include <algorithm>
#include <chrono>
#include <thread>

namespace strata::core::rshm {

enum : uint32_t { kTaken = 0, kRedo = 1, kCancel = 2, kGaveUp = 4 };

struct PipeStats {
    uint64_t jobs = 0, empty = 0;      // taken by the queued kernels; layer-windows without a row here
    uint64_t classic = 0, redone = 0;  // run by this host with no take queued; after a take that could not
    uint64_t gave_up = 0, parked = 0;
};

/// Waiting without a job: spin for `spin_us`, then sleep - on the bell where the helper parks, else in short naps.
class Idle {
public:
    Idle(Hdr* hd, Bell* bell, double spin_us, uint32_t nap_us) : hd_(hd), bell_(bell), spin_us_(spin_us), nap_us_(nap_us) {}
    void active() { t_ = std::chrono::steady_clock::now(); }
    template <class Ready> void wait(Ready ready, uint32_t ms) {
        if (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_).count() <= spin_us_) cpu_pause();
        else if (hd_->helper_parks != 0) bell_->park(ready, ms);
        else std::this_thread::sleep_for(std::chrono::microseconds(nap_us_));
    }

private:
    Hdr* hd_;
    Bell* bell_;
    double spin_us_;
    uint32_t nap_us_;
    std::chrono::steady_clock::time_point t_ = std::chrono::steady_clock::now();
};

/// Ops (each returns false on an error it has noted):
///   take(n, attempt)   queue: wait for job n, fill the group table, prepare the activations
///   run(n, layer)      queue: the expert kernels of job n
///   give(n, rows)      queue: publish done or redo, then passed; without rows always done: the lead may be jobs ahead by then,
///                      and only a job it waits for can be run again
///   flush()            hand everything queued to the GPU now
///   classic(n)         run job n from here and wait for it; false: the job failed (helper_err is set)
///   drain()            wait until everything take / run / give queued is over
template <class Ops>
bool serve_pipe(Hdr* hd, Ops& ops, Bell& bell, uint32_t lead_pid, uint32_t session, int64_t layers, double spin_us, PipeStats& st) {
    uint32_t cur = 1, attempt = 0, last_redo = hload(hd->redo_seq);
    bool head = false, ok = true;
    Idle idle(hd, &bell, spin_us, 20);
    const uint64_t slept0 = bell.sleeps();
    auto queue_head = [&] {
        head = ops.take(cur, ++attempt);
        ok = ok && head && ops.flush();
    };
    auto finish = [&](uint32_t n) {
        hd->job.status = ops.classic(n) ? 0 : 1;
        hstore(hd->done_seq, n);
    };
    queue_head();
    for (uint32_t it = 1; ok && !stop_requested(); ++it) {
        const uint32_t rd = hload(hd->redo_seq);
        if (rd != last_redo) {
            last_redo = rd;
            while (!reached(hload(hd->passed_seq), rd) && !stop_requested()) cpu_pause();
            finish(rd);
            ++st.redone;
            idle.active();
            continue;
        }
        if (head && hload(hd->gave_up) == attempt) {
            // the activation kernel behind the take still runs, on whatever x holds: it must be over before a job is run from here
            head = false;
            ++st.gave_up;
            if (!(ok = ops.drain())) break;
        }
        if (reached(hload(hd->job_seq), cur)) {
            const int32_t r = hd->ring[cur & kRingMask];
            const bool rows = r >= 0 && r < layers;
            if (head) {
                ok = (!rows || ops.run(cur, r)) && ops.give(cur, rows);
                if (rows) ++st.jobs;
            } else {
                if (rows) { finish(cur); ++st.classic; }
                else hstore(hd->done_seq, cur);
                hstore(hd->passed_seq, cur);
            }
            if (!rows) ++st.empty;
            ++cur;
            if (ok) queue_head();
            idle.active();
            continue;
        }
        auto over = [&] { return hload(hd->quit) != 0 || hload(hd->lead_ready) != session; };
        if ((it & 0x3ffu) == 0 && (over() || !pid_alive((int) lead_pid))) break;
        idle.wait([&] {
            return reached(hload(hd->job_seq), cur) || hload(hd->redo_seq) != last_redo || over() || (head && hload(hd->gave_up) == attempt);
        }, head ? 5 : 50);
        if (hd->helper_parks != 0 && bell.sleeps() != slept0 + st.parked) {   // it slept: the lead may have ended meanwhile
            st.parked = bell.sleeps() - slept0;
            if (over() || !pid_alive((int) lead_pid)) break;
        }
    }
    hstore(hd->cancel, 1);   // a queued take ends without a job
    ops.drain();
    hstore(hd->cancel, 0);
    return ok;
}

}  // namespace strata::core::rshm
