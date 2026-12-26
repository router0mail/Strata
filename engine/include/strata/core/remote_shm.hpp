#pragma once
// remote_shm.hpp - the cross-process expert helper's shared block, the GPU's side (--remote-expert-shm NAME on the lead,
// `strata --remote-expert-serve NAME --pack DIR --native GGUF` on the helper; the helper may be the HIP build on another
// vendor's card), for the host-driven expert lane of RemoteExperts: the lead's CPU pool callback hands a layer-window's
// helper rows over, the helper runs the grouped expert kernels on them and publishes the compact result rows.
//
// The block is created by the helper and opened by the lead (remote_shm_block.hpp); the helper registers it with its GPU runtime
// as mapped memory, so its kernels read the activation and write the result rows in place (no staging copies on either side).
#include <cuda_runtime.h>

#include "strata/core/remote_shm_block.hpp"

namespace strata::core::rshm {

/// helper: in stream `s`, after the work queued before it, store `v` to `dev_flag` (a mapped Line of the block) with system release
cudaError_t signal_async(uint32_t* dev_flag, uint32_t v, cudaStream_t s);

/// helper, STRATA_RSHM_PIPE: the device side of one queued job (remote_expert_opt.cu; the host's side is remote_pipe.hpp).  `take` waits
/// inside the kernel for job `n`, `cancel`, or the end of its `budget_us` (0: no limit), and fills the group table the grouped
/// kernels read (count 0 for a job with no rows here and for none).  It leaves how it ended in `skip`; `give` then publishes done or
/// redo, and passed (`rows` false: a job without a row here, which nobody has to run again).
struct PipeMeta { unsigned long long* ptr; int32_t* start; int32_t* dst; int32_t* tok; int32_t* count; };
struct PipeView {   // the block's parts as the helper GPU sees them
    const uint32_t* job_seq; const uint32_t* cancel; const int32_t* ring; const Job* job; const int32_t* groups; uint32_t cap;
    uint32_t* done; uint32_t* passed; uint32_t* redo; uint32_t* gave_up;
};
cudaError_t take_async(const PipeView& v, uint32_t n, uint32_t attempt, uint32_t budget_us, int32_t cap_groups,
                       const unsigned long long* slot_ptr, int32_t n_expert, PipeMeta meta, uint32_t* skip, cudaStream_t s);
cudaError_t give_async(const PipeView& v, uint32_t n, bool rows, const uint32_t* skip, cudaStream_t s);

}  // namespace strata::core::rshm
