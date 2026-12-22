// CUDA implementation of HistoryViscousGPU (see HistoryViscousGPU.h): the
// kernels of viscous_kernels.h, shared with music_kernels.metal, on MUSIC's
// compute stream.  The history, the EoS table and the cells go to the device
// once; every frame's kernels run in order on the stream; one copy back.

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include "HistoryViscousGPU.h"
#include "CUDAPipelines.h"
#include "viscous_kernels.h"

namespace {

__global__ void vh_velocity(const float* __restrict__ rec, float* __restrict__ u,
                            GPUViscParams p) {
    const unsigned q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= p.n) return;
    vh_velocity_node(q, rec, u, p);
}

__global__ void vh_step(const float* __restrict__ rec, const float* __restrict__ eos,
                        const float* __restrict__ u_prev, const float* __restrict__ u_cur,
                        const float* __restrict__ u_next, const float* __restrict__ s_old,
                        float* __restrict__ s_new, GPUViscParams p) {
    const unsigned q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= p.n) return;
    vh_step_node(q, rec, eos, u_prev, u_cur, u_next, s_old, s_new, p);
}

__global__ void vh_fill(const float* __restrict__ cells, const float* __restrict__ s_a,
                        const float* __restrict__ s_b, float* __restrict__ out,
                        GPUViscParams p) {
    const unsigned c = p.c0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.c1) return;
    vh_fill_cell(c, cells, s_a, s_b, out, p);
}

bool vh_check(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    fprintf(stderr, "[MUSIC-GPU] HistoryViscousGPU %s: %s\n", what, cudaGetErrorString(err));
    (void)cudaGetLastError();   // reported here: not the next launch's error
    return false;
}

bool ensure(float*& b, size_t& have, size_t bytes) {
    if (b && have >= bytes) return true;
    if (b) cudaFree(b);
    b = nullptr;
    have = 0;
    const size_t n = bytes + bytes / 4 + 4096;
    if (!vh_check(cudaMalloc(reinterpret_cast<void**>(&b), n), "cudaMalloc")) return false;
    have = n;
    return true;
}

}  // namespace

struct HistoryViscousGPU::Impl {
    float *rec = nullptr, *eos = nullptr, *cells = nullptr, *out = nullptr;
    float *u[3] = {nullptr, nullptr, nullptr}, *s[2] = {nullptr, nullptr};
    size_t rec_b = 0, eos_b = 0, cells_b = 0, out_b = 0, u_b[3] = {0, 0, 0},
           s_b[2] = {0, 0};
    ~Impl() {
        for (float* b : {rec, eos, cells, out, u[0], u[1], u[2], s[0], s[1]})
            if (b) cudaFree(b);
    }
};

HistoryViscousGPU::HistoryViscousGPU() : impl_(new Impl) {}
HistoryViscousGPU::~HistoryViscousGPU() { delete impl_; }

bool HistoryViscousGPU::available() { return CUDAPipelines::instance().initialize(); }

bool HistoryViscousGPU::fill(const float* records, unsigned ntau, GPUViscParams p,
                             const float* eos, const float* cells, unsigned ncells,
                             const unsigned* frame_end, float* out) {
    if (ntau == 0 || p.n == 0 || !available()) return false;
    Impl& m = *impl_;
    auto stream = static_cast<cudaStream_t>(CUDAPipelines::instance().compute_stream());
    const size_t rec_bytes = size_t(ntau) * p.n * p.nrec * sizeof(float);
    const size_t u_bytes = size_t(4) * p.n * sizeof(float);
    const size_t s_bytes = size_t(11) * p.n * sizeof(float);
    if (!ensure(m.rec, m.rec_b, rec_bytes)
        || !ensure(m.eos, m.eos_b, size_t(p.m) * 4 * sizeof(float))
        || !ensure(m.cells, m.cells_b, std::max<size_t>(size_t(ncells) * 8 * sizeof(float), 4))
        || !ensure(m.out, m.out_b, std::max<size_t>(size_t(ncells) * 11 * sizeof(float), 4)))
        return false;
    for (int i = 0; i < 3; i++) if (!ensure(m.u[i], m.u_b[i], u_bytes)) return false;
    for (int i = 0; i < 2; i++) if (!ensure(m.s[i], m.s_b[i], s_bytes)) return false;
    if (!vh_check(cudaMemcpyAsync(m.rec, records, rec_bytes, cudaMemcpyHostToDevice, stream),
                  "history")
        || !vh_check(cudaMemcpyAsync(m.eos, eos, size_t(p.m) * 4 * sizeof(float),
                                     cudaMemcpyHostToDevice, stream), "eos")
        || (ncells && !vh_check(cudaMemcpyAsync(m.cells, cells,
                                                size_t(ncells) * 8 * sizeof(float),
                                                cudaMemcpyHostToDevice, stream), "cells"))
        || !vh_check(cudaMemsetAsync(m.s[0], 0, s_bytes, stream), "state")
        || !vh_check(cudaMemsetAsync(m.s[1], 0, s_bytes, stream), "state"))
        return false;

    const unsigned bn = (p.n + 255) / 256;
    auto velocity = [&](unsigned k, float* u) {
        GPUViscParams pk = p;
        pk.k = k;
        vh_velocity<<<bn, 256, 0, stream>>>(m.rec, u, pk);
    };
    auto fill_cells = [&](unsigned k, unsigned c0, unsigned c1, float* sa, float* sb) {
        if (c1 <= c0) return;
        GPUViscParams pk = p;
        pk.k = k;
        pk.c0 = c0;
        pk.c1 = c1;
        vh_fill<<<(c1 - c0 + 127) / 128, 128, 0, stream>>>(m.cells, sa, sb, m.out, pk);
    };
    velocity(0, m.u[0]);
    if (ntau > 1) velocity(1, m.u[1]);
    fill_cells(0, 0, frame_end[0], m.s[0], m.s[0]);
    for (unsigned k = 1; k < ntau; k++) {
        float *up = m.u[(k - 1) % 3], *uc = m.u[k % 3], *un = m.u[(k + 1) % 3];
        const bool next = k + 1 < ntau;
        if (next) velocity(k + 1, un);
        GPUViscParams pk = p;
        pk.k = k;
        pk.has_next = next ? 1u : 0u;
        float *so = m.s[(k - 1) % 2], *sn = m.s[k % 2];
        vh_step<<<bn, 256, 0, stream>>>(m.rec, m.eos, up, uc, next ? un : uc, so, sn, pk);
        fill_cells(k, frame_end[k - 1], frame_end[k], so, sn);
    }
    if (!vh_check(cudaGetLastError(), "kernels")) return false;
    if (ncells && !vh_check(cudaMemcpyAsync(out, m.out, size_t(ncells) * 11 * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream), "out"))
        return false;
    return vh_check(cudaStreamSynchronize(stream), "HistoryViscousGPU");
}
