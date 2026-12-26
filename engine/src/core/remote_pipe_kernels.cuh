#pragma once
// remote_pipe_kernels.cuh - the kernels behind remote_shm.hpp: a job taken inside a running kernel, its result published from the stream.
// Included by one source file of a program (remote_expert_opt.cu; the probe rshm_probe.cu).
#include "strata/core/remote_pipe.hpp"
#include "strata/core/remote_shm.hpp"

// --remote-expert-shm (remote_shm.hpp): the helper's last step of a job, in its stream: publish `v` on a line of the shared block
// (mapped host memory) once the kernels before it are done, so neither process waits on a stream query
namespace strata::core::rshm {
__global__ void k_rshm_signal(uint32_t* flag, uint32_t v) {
    __threadfence_system();
#if defined(STRATA_USE_HIP)
    __hip_atomic_store(flag, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(flag), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ uint32_t sys_load(const uint32_t* p) {
#if defined(STRATA_USE_HIP)
    return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}
// a plain read of mapped host memory inside a kernel that is already running can be served from a stale cache line (the job
// block is rewritten at the same addresses every layer): every read of the block bypasses the caches at system scope
__device__ __forceinline__ int32_t sys_read(const int32_t* p) {
#if defined(STRATA_USE_HIP)
    return __hip_atomic_load(const_cast<int32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    int32_t v;
    asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}
__device__ __forceinline__ void sys_store(uint32_t* p, uint32_t v) {
#if defined(STRATA_USE_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ void pipe_pause() {
#if defined(STRATA_USE_HIP)
    __builtin_amdgcn_s_sleep(1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
}
__device__ __forceinline__ unsigned long long pipe_now_ns() {
#if defined(__HIP_DEVICE_COMPILE__)
    return (unsigned long long) wall_clock64() * 10ull;   // 100 MHz
#elif defined(__CUDA_ARCH__)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0ull;
#endif
}
// `skip`: how the take ended (remote_pipe.hpp: kTaken, kRedo, kCancel, kGaveUp), above it for kRedo what was wrong
__global__ void __launch_bounds__(256) k_rshm_take(PipeView v, uint32_t n, uint32_t attempt, uint32_t budget_us, int32_t cap_groups,
                                                   const unsigned long long* __restrict__ slot_ptr, int32_t n_expert, PipeMeta meta,
                                                   uint32_t* skip) {
    constexpr int NO_ROWS = 256;
    __shared__ int st, layer, groups, rows;
    if (threadIdx.x == 0) {
        st = kTaken;
        const unsigned long long t0 = budget_us != 0u ? pipe_now_ns() : 0ull;
        for (uint32_t it = 1;; ++it) {
            if ((int32_t) (sys_load(v.job_seq) - n) >= 0) break;
            if (sys_load(v.cancel) != 0) { st = kCancel; break; }
            // (the count is a second limit, should the card's clock stand still: a turn takes about a microsecond)
            if (budget_us != 0u && (it & 15u) == 0u &&
                (pipe_now_ns() - t0 > (unsigned long long) budget_us * 1000ull || it > budget_us * 8u + 10000u)) { st = kGaveUp; break; }
            pipe_pause();
        }
        __threadfence_system();
        if (st == kTaken) {
            const int32_t r = sys_read(v.ring + (n & kRingMask));
            if (r < 0) { st = NO_ROWS; layer = -r - 1; groups = rows = 0; }
            else {
                layer = r; groups = sys_read(&v.job->groups); rows = sys_read(&v.job->rows);
                const int32_t jl = sys_read(&v.job->layer);
                if (jl != r) st = kRedo | (1 << 8);
                else if (groups < 1 || groups > cap_groups) st = kRedo | (2 << 8);
                else if (rows < groups || rows > (int) v.cap) st = kRedo | (3 << 8);
            }
        }
    }
    __syncthreads();
    if (st == kTaken) {
        const int32_t* ge = v.groups;
        const int32_t* gs = v.groups + v.cap;
        const int32_t* gd = v.groups + 2 * v.cap + 1;
        const int32_t* gt = v.groups + 3 * v.cap + 1;
        __shared__ int bad;
        if (threadIdx.x == 0) bad = 0;
        __syncthreads();
        for (int g = threadIdx.x; g < groups; g += blockDim.x) {
            const int32_t e = sys_read(ge + g);
            const unsigned long long p = (e >= 0 && e < n_expert) ? slot_ptr[(size_t) layer * (size_t) n_expert + (size_t) e] : 0ull;
            if (p == 0ull) bad = 1;
            meta.ptr[g] = p;
        }
        for (int i = threadIdx.x; i <= groups; i += blockDim.x) meta.start[i] = sys_read(gs + i);
        for (int i = threadIdx.x; i < rows; i += blockDim.x) { meta.dst[i] = sys_read(gd + i); meta.tok[i] = sys_read(gt + i); }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (bad) st = kRedo | (4 << 8);
            *meta.count = bad ? 0 : groups;
        }
    } else if (threadIdx.x == 0) {
        *meta.count = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *skip = st == NO_ROWS ? (uint32_t) kTaken : (uint32_t) st;
        if (st == kGaveUp) { __threadfence_system(); sys_store(v.gave_up, attempt); }
    }
}
__global__ void k_rshm_give(PipeView v, uint32_t n, bool rows, const uint32_t* skip) {
    __threadfence_system();
    const uint32_t k = *skip & 0xffu;
    if (k == kTaken || !rows) sys_store(v.done, n);
    else if (k != kCancel) sys_store(v.redo, n);   // refused, or it gave up just before the job came: the host runs it, after `passed`
    sys_store(v.passed, n);
}
cudaError_t take_async(const PipeView& v, uint32_t n, uint32_t attempt, uint32_t budget_us, int32_t cap_groups,
                       const unsigned long long* slot_ptr, int32_t n_expert, PipeMeta meta, uint32_t* skip, cudaStream_t s) {
    k_rshm_take<<<1, 256, 0, s>>>(v, n, attempt, budget_us, cap_groups, slot_ptr, n_expert, meta, skip);
    return cudaGetLastError();
}
cudaError_t give_async(const PipeView& v, uint32_t n, bool rows, const uint32_t* skip, cudaStream_t s) {
    k_rshm_give<<<1, 1, 0, s>>>(v, n, rows, skip);
    return cudaGetLastError();
}
cudaError_t signal_async(uint32_t* dev_flag, uint32_t v, cudaStream_t s) {
    k_rshm_signal<<<1, 1, 0, s>>>(dev_flag, v);
    return cudaGetLastError();
}
}  // namespace strata::core::rshm

