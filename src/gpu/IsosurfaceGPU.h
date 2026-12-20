// IsosurfaceGPU -- Cornelius on the GPU for a scalar given at the nodes of a
// regular 4D lattice: the search of X-SCAPE's SurfaceFinder::
// Find_full_hypersurface_4D (the crossing test of every cube, then Cornelius in
// the cubes the surface may cross), in float (Metal: IsosurfaceGPU.mm, CUDA:
// IsosurfaceGPU_cuda.cu; kernels in isosurface_kernels.h).  The caller keeps
// what follows: the fields interpolated at the elements, the surface cells.
//
// The crossing test is exact (the same cubes as the double test on the same
// float values); Cornelius runs in float (cornelius_flat.h), so centroids and
// normals agree with the double search to float rounding, and a cube can come
// out with another element count only where the surface touches a corner
// (count(c) < 0: Cornelius failed in float; the caller does that cube on the
// CPU).  Plain C++ interface.
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>
#include "gpu_types.h"

struct IsosurfaceGPUResult {
    std::size_t cubes = 0;      // cubes of the lattice
    std::size_t crossed = 0;    // cubes the surface may cross (listed)
    std::size_t failed = 0;     // listed cubes Cornelius could not do in float
    std::size_t elements = 0;   // elements found in the others
};

class IsosurfaceGPU {
public:
    static constexpr int kMaxElements = 10;   // CF_MAX_ELEMENTS

    IsosurfaceGPU();
    ~IsosurfaceGPU();
    IsosurfaceGPU(const IsosurfaceGPU&) = delete;
    IsosurfaceGPU& operator=(const IsosurfaceGPU&) = delete;

    // A GPU back-end is compiled in and its kernels are there.
    static bool available();

    // The surface `value` of `nodes`: (nt+1) x (ne+1) x (nx+1) x (ny+1) floats,
    // node (it, l, i, j) -- tau, eta, x, y -- at ((it*(ne+1) + l)*(nx+1) + i)*(ny+1)
    // + j, all finite; `spacing` the lattice's dtau, dx, dy, deta.  Blocks until
    // done.  false: no GPU, an error, or a lattice too large for 32-bit cube
    // indices (nothing found; the caller searches on the CPU).
    bool find(const float* nodes, unsigned nt, unsigned ne, unsigned nx, unsigned ny,
              double value, const double spacing[4], IsosurfaceGPUResult& r);

    // After find(): listed cube c = 0 .. listed() - 1, in increasing cube index
    // q = ((it*ne + l)*nx + i)*ny + j; its element count (-1: do it on the CPU)
    // and element e: centroid[4], normal[4] (tau, x, y, eta; the centroid from
    // the cube's lower corner, as Cornelius gives it).
    std::size_t listed() const;
    unsigned cube(std::size_t c) const;
    int count(std::size_t c) const;
    const float* element(std::size_t c, int e) const;

    // The kernels' parameters for an isovalue (the floats around it as
    // GPUIsoParams describes); shared by the back-ends.
    static GPUIsoParams params(unsigned nt, unsigned ne, unsigned nx, unsigned ny,
                               double value, const double spacing[4]) {
        GPUIsoParams p{};
        p.nt = nt; p.ne = ne; p.nx = nx; p.ny = ny;
        p.n_cubes = nt * ne * nx * ny;
        const float f = static_cast<float>(value);
        const float up = std::nextafter(f, HUGE_VALF);
        const float down = std::nextafter(f, -HUGE_VALF);
        p.value = f;
        p.above = (static_cast<double>(f) > value) ? f : up;
        p.below = (static_cast<double>(f) < value) ? f : down;
        p.eq_replace = (static_cast<double>(f) > value) ? up
                     : (static_cast<double>(f) < value) ? down : f;
        p.dt = static_cast<float>(spacing[0]);
        p.dx = static_cast<float>(spacing[1]);
        p.dy = static_cast<float>(spacing[2]);
        p.deta = static_cast<float>(spacing[3]);
        return p;
    }

    // The lattice fits the kernels' 32-bit node and cube indices.
    static bool fits(unsigned nt, unsigned ne, unsigned nx, unsigned ny) {
        const double nodes = double(nt + 1) * (ne + 1) * (nx + 1) * (ny + 1);
        return nt && ne && nx && ny && nodes < 4294967295.0;
    }

private:
    struct Impl;
    Impl* impl_;
};
