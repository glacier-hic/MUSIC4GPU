// HistoryViscousGPU -- X-SCAPE's HistoryViscous on the GPU: pi^{mu nu} and Pi
// rebuilt from a stored hydro history (e and the lab flow velocity on a
// (tau, x, y, eta_s) grid) by MUSIC's relaxation equations, integrated through
// the stored frames, then interpolated to the cells of a freeze-out surface
// and pi projected to each cell's u (Metal: HistoryViscousGPU.mm, CUDA:
// HistoryViscousGPU_cuda.cu; kernels in viscous_kernels.h).
//
// In float, so the values agree with the double CPU path (HistoryViscous::
// Fill) to float rounding accumulated over the frames (~1e-5 relative), not
// bit for bit.  Plain C++ interface.
#pragma once

#include <cstddef>
#include "gpu_types.h"

class HistoryViscousGPU {
public:
    HistoryViscousGPU();
    ~HistoryViscousGPU();
    HistoryViscousGPU(const HistoryViscousGPU&) = delete;
    HistoryViscousGPU& operator=(const HistoryViscousGPU&) = delete;

    // A GPU back-end is compiled in and its kernels are there.
    static bool available();

    // records: ntau frames of p.n records of p.nrec floats (GPUViscParams);
    // eos: p.m rows (e, P, T, c_s^2); cells: ncells x 8 floats (tau, x, y,
    // eta, u^tau, u^x, u^y, tau u^eta) in the order of their tau, cells
    // [frame_end[k-1], frame_end[k]) filled from frames k - 1 and k
    // (frame_end[-1] = 0; frame_end[ntau-1] = ncells); out: ncells x 11
    // (pi00 pi01 pi02 pi03 pi11 pi12 pi13 pi22 pi23 pi33, Pi).  p's grid,
    // record, EoS and transport fields set; k, has_next, c0, c1 are the
    // kernels'.  Blocks until done.  false: no GPU or an error (out untouched;
    // the caller runs on the CPU).
    bool fill(const float* records, unsigned ntau, GPUViscParams p,
              const float* eos, const float* cells, unsigned ncells,
              const unsigned* frame_end, float* out);

private:
    struct Impl;
    Impl* impl_;
};
