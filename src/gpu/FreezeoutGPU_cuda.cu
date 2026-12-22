// CUDA implementation of FreezeoutGPU (see FreezeoutGPU.h): the kernels of
// freezeout_kernels.h, shared with music_kernels.metal, on MUSIC's compute
// stream (after the step's kernels, so no extra synchronization before).  The
// kept step is device memory of CUDAPipelines::alloc_state.

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include "FreezeoutGPU.h"
#include "CUDAPipelines.h"
#include "freezeout_kernels.h"

static_assert(sizeof(SurfaceCell) == FO_CELL_FLOATS * sizeof(float),
              "SurfaceCell is FO_CELL_FLOATS floats");

namespace {

__global__ void fo_classify(const float* __restrict__ kept,
                            const float* __restrict__ cur_e,
                            unsigned char* __restrict__ flags,
                            GPUFreezeoutParams p) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= p.nslices * p.ncx * p.ncy) return;
    flags[q] = (unsigned char)fo_classify_cube(q, kept, cur_e, p);
}

__global__ void fo_cornelius(const float* __restrict__ kept,
                             const float* __restrict__ cur_e,
                             const int* __restrict__ list,
                             int* __restrict__ counts,
                             float* __restrict__ elems,
                             GPUFreezeoutParams p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n_cubes) return;
    fo_cornelius_cube(i, list, kept, cur_e, p, counts, elems);
}

__global__ void fo_write(const float* __restrict__ kept,
                         const float* __restrict__ cur_rhob,
                         const float* __restrict__ cur_u,
                         const float* __restrict__ cur_W,
                         const float* __restrict__ cur_pib,
                         const int* __restrict__ list,
                         const int* __restrict__ counts,
                         const int* __restrict__ offsets,
                         const float* __restrict__ elems,
                         float* __restrict__ out,
                         GPUFreezeoutParams p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n_cubes) return;
    fo_write_cube(i, list, counts, offsets, elems, kept, cur_rhob, cur_u, cur_W,
                  cur_pib, p, out);
}

bool fo_check(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    fprintf(stderr, "[MUSIC-GPU] FreezeoutGPU %s: %s\n", what, cudaGetErrorString(err));
    (void)cudaGetLastError();   // reported here: not the next launch's error
    return false;
}

// a device buffer of at least `bytes` (kept when large enough)
template <class T>
bool ensure(T*& b, size_t& have, size_t bytes) {
    if (b && have >= bytes) return true;
    if (b) cudaFree(b);
    b = nullptr;
    have = 0;
    const size_t n = bytes + bytes / 2 + 4096;
    if (!fo_check(cudaMalloc(reinterpret_cast<void**>(&b), n), "cudaMalloc")) return false;
    have = n;
    return true;
}

}  // namespace

struct FreezeoutGPU::Impl {
    unsigned char* flags = nullptr;
    int *list = nullptr, *counts = nullptr, *offsets = nullptr;
    float *elems = nullptr, *out = nullptr;
    size_t flags_b = 0, list_b = 0, counts_b = 0, offsets_b = 0, elems_b = 0, out_b = 0;
    std::vector<unsigned char> host_flags;
    std::vector<int> host_list, host_counts, host_offsets;
    ~Impl() {
        if (flags) cudaFree(flags);
        for (int* b : {list, counts, offsets}) if (b) cudaFree(b);
        for (float* b : {elems, out}) if (b) cudaFree(b);
    }
};

FreezeoutGPU::FreezeoutGPU() : impl_(new Impl) {}
FreezeoutGPU::~FreezeoutGPU() { delete impl_; }

bool FreezeoutGPU::available() {
    return CUDAPipelines::instance().initialize();
}

bool FreezeoutGPU::find(GPUGrid& gpu, const void* kept, GPUFreezeoutParams p,
                        std::vector<SurfaceCell>& out, FreezeoutGPUResult& r) {
    r = FreezeoutGPUResult();
    if (!kept || !available()) return false;
    CUDAPipelines& cp = CUDAPipelines::instance();
    auto stream = static_cast<cudaStream_t>(cp.compute_stream());
    const float* kp = static_cast<const float*>(kept);
    const GPUSnapshot& s = gpu.snap_curr;
    Impl& m = *impl_;

    // 1. the cubes' flags
    const int ncubes = p.nslices * p.ncx * p.ncy;
    p.n_cubes = 0;
    if (!ensure(m.flags, m.flags_b, (size_t)ncubes)) return false;
    fo_classify<<<(ncubes + 255) / 256, 256, 0, stream>>>(kp, s.epsilon, m.flags, p);
    if (!fo_check(cudaGetLastError(), "fo_classify launch")) return false;
    m.host_flags.resize(ncubes);
    if (!fo_check(cudaMemcpyAsync(m.host_flags.data(), m.flags, ncubes,
                                  cudaMemcpyDeviceToHost, stream), "flags")
        || !fo_check(cudaStreamSynchronize(stream), "fo_classify"))
        return false;
    m.host_list.clear();
    for (int q = 0; q < ncubes; ++q) {
        // nearly all cubes are not crossed (flag 0): eight of them at a time
        while (q + 8 <= ncubes) {
            unsigned long long w;
            std::memcpy(&w, &m.host_flags[q], 8);
            if (w != 0) break;
            q += 8;
        }
        if (q >= ncubes) break;
        const unsigned char f = m.host_flags[q];
        if (f == 2) m.host_list.push_back(q);
        else if (f == 1) r.nonfinite++;
        else if (f == 3) r.boundary++;
    }
    r.intersections = (int)m.host_list.size() + r.boundary;
    if (r.boundary > 0) return false;
    const int n = (int)m.host_list.size();
    if (n == 0) return true;
    p.n_cubes = n;

    // 2. Cornelius in the crossed cubes
    if (!ensure(m.list, m.list_b, n * sizeof(int))
        || !ensure(m.counts, m.counts_b, n * sizeof(int))
        || !ensure(m.elems, m.elems_b, (size_t)n * FO_MAX_ELEMENTS * 8 * sizeof(float)))
        return false;
    if (!fo_check(cudaMemcpyAsync(m.list, m.host_list.data(), n * sizeof(int),
                                  cudaMemcpyHostToDevice, stream), "list"))
        return false;
    fo_cornelius<<<(n + 63) / 64, 64, 0, stream>>>(kp, s.epsilon, m.list, m.counts,
                                                    m.elems, p);
    if (!fo_check(cudaGetLastError(), "fo_cornelius launch")) return false;
    m.host_counts.resize(n);
    if (!fo_check(cudaMemcpyAsync(m.host_counts.data(), m.counts, n * sizeof(int),
                                  cudaMemcpyDeviceToHost, stream), "counts")
        || !fo_check(cudaStreamSynchronize(stream), "fo_cornelius"))
        return false;
    m.host_offsets.resize(n);
    size_t total = 0;
    for (int i = 0; i < n; ++i) {
        if (m.host_counts[i] < 0) { r.failed++; continue; }
        m.host_offsets[i] = (int)total;
        total += (size_t)m.host_counts[i];
    }
    if (r.failed > 0) return false;
    if (total == 0) return true;

    // 3. the surface cells
    if (!ensure(m.offsets, m.offsets_b, n * sizeof(int))
        || !ensure(m.out, m.out_b, total * FO_CELL_FLOATS * sizeof(float)))
        return false;
    if (!fo_check(cudaMemcpyAsync(m.offsets, m.host_offsets.data(), n * sizeof(int),
                                  cudaMemcpyHostToDevice, stream), "offsets"))
        return false;
    fo_write<<<(n + 127) / 128, 128, 0, stream>>>(kp, s.rhob, s.u, s.Wmunu, s.pi_b,
                                                  m.list, m.counts, m.offsets,
                                                  m.elems, m.out, p);
    if (!fo_check(cudaGetLastError(), "fo_write launch")) return false;
    const size_t old = out.size();
    out.resize(old + total);
    if (!fo_check(cudaMemcpyAsync(out.data() + old, m.out,
                                  total * sizeof(SurfaceCell),
                                  cudaMemcpyDeviceToHost, stream), "cells")
        || !fo_check(cudaStreamSynchronize(stream), "fo_write")) {
        out.resize(old);
        return false;
    }
    r.cells = total;
    return true;
}
