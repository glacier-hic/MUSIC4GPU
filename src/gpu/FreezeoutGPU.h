// The freeze-out surface on the GPU (Metal: FreezeoutGPU.mm, CUDA:
// FreezeoutGPU_cuda.cu): Evolve::FindFreezeOutSurface_Cornelius between the
// previously checked step and the current one, for one e_fo, without charges
// and without the vorticity output.  Opt-in (MUSIC's
// freeze_out_surface_gpu 1); 0, the default, keeps the CPU search.  Kernels:
// freezeout_kernels.h.  Plain C++ interface (no Metal or CUDA types).
#pragma once

#include <vector>
#include "GPUGrid.h"
#include "gpu_types.h"
#include "../surfaceCell.h"

struct FreezeoutGPUResult {
    int intersections = 0;  // crossed cubes (the CPU's count)
    int nonfinite = 0;      // cubes skipped for a non-finite e
    int boundary = 0;       // crossed cubes at the transverse edge
    int failed = 0;         // cubes Cornelius could not do in float (the CPU must)
    size_t cells = 0;       // surface cells appended
};

class FreezeoutGPU {
public:
    FreezeoutGPU();
    ~FreezeoutGPU();
    FreezeoutGPU(const FreezeoutGPU&) = delete;
    FreezeoutGPU& operator=(const FreezeoutGPU&) = delete;

    // A GPU back-end is compiled in and its kernels are there.
    static bool available();

    // The search between `kept` (a copy of the previously checked step,
    // GPUPipelines::alloc_state + keep_curr) and gpu.snap_curr; p as
    // described in gpu_types.h (n_cubes is set here).  The surface cells are
    // appended to `out` in the CPU's order.  Blocks until done.  false: an
    // error, or r.failed or r.boundary > 0, and nothing appended: the caller
    // does this check on the CPU (failed) or stops as the CPU does (boundary).
    bool find(GPUGrid& gpu, const void* kept, GPUFreezeoutParams p,
              std::vector<SurfaceCell>& out, FreezeoutGPUResult& r);

private:
    struct Impl;
    Impl* impl_;
};
