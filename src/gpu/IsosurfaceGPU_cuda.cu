// CUDA implementation of IsosurfaceGPU (see IsosurfaceGPU.h): the kernels of
// isosurface_kernels.h, shared with music_kernels.metal, on MUSIC's compute
// stream.  The nodes go to the device once; the flags, the counts and the
// elements (compacted on the device to the ones found) come back.

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include "IsosurfaceGPU.h"
#include "CUDAPipelines.h"
#include "isosurface_kernels.h"

static_assert(IsosurfaceGPU::kMaxElements == CF_MAX_ELEMENTS, "CF_MAX_ELEMENTS");

namespace {

__global__ void iso_classify(const float* __restrict__ T,
                             unsigned char* __restrict__ flags, GPUIsoParams p) {
    const unsigned q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= p.n_cubes) return;
    flags[q] = (unsigned char)iso_classify_cube(q, T, p);
}

__global__ void iso_cornelius(const float* __restrict__ T,
                              const unsigned* __restrict__ list,
                              int* __restrict__ counts,
                              float* __restrict__ elems, GPUIsoParams p) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n_list) return;
    iso_cornelius_cube(i, list, T, p, counts, elems);
}

// the elements of listed cube i from its slots to offsets[i] .. (8 floats each)
__global__ void iso_compact(const int* __restrict__ counts,
                            const unsigned long long* __restrict__ offsets,
                            const float* __restrict__ elems,
                            float* __restrict__ out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = counts[i];
    for (int e = 0; e < c; e++)
        for (int d = 0; d < 8; d++)
            out[(offsets[i] + e) * 8 + d] =
                elems[((unsigned long long)i * CF_MAX_ELEMENTS + e) * 8 + d];
}

bool iso_check(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    fprintf(stderr, "[MUSIC-GPU] IsosurfaceGPU %s: %s\n", what, cudaGetErrorString(err));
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
    const size_t n = bytes + bytes / 4 + 4096;
    if (!iso_check(cudaMalloc(reinterpret_cast<void**>(&b), n), "cudaMalloc")) return false;
    have = n;
    return true;
}

}  // namespace

struct IsosurfaceGPU::Impl {
    float *nodes = nullptr, *elems = nullptr, *out = nullptr;
    unsigned char* flags = nullptr;
    unsigned* list = nullptr;
    int* counts = nullptr;
    unsigned long long* offsets = nullptr;
    size_t nodes_b = 0, elems_b = 0, out_b = 0, flags_b = 0, list_b = 0, counts_b = 0,
           offsets_b = 0;
    std::vector<unsigned char> host_flags;
    std::vector<unsigned> host_list;
    std::vector<int> host_counts;
    std::vector<unsigned long long> host_offsets;
    std::vector<float> host_elems;
    ~Impl() {
        for (float* b : {nodes, elems, out}) if (b) cudaFree(b);
        if (flags) cudaFree(flags);
        if (list) cudaFree(list);
        if (counts) cudaFree(counts);
        if (offsets) cudaFree(offsets);
    }
};

IsosurfaceGPU::IsosurfaceGPU() : impl_(new Impl) {}
IsosurfaceGPU::~IsosurfaceGPU() { delete impl_; }

bool IsosurfaceGPU::available() { return CUDAPipelines::instance().initialize(); }

std::size_t IsosurfaceGPU::listed() const { return impl_->host_list.size(); }
unsigned IsosurfaceGPU::cube(std::size_t c) const { return impl_->host_list[c]; }
int IsosurfaceGPU::count(std::size_t c) const { return impl_->host_counts[c]; }
const float* IsosurfaceGPU::element(std::size_t c, int e) const {
    return impl_->host_elems.data() + (impl_->host_offsets[c] + e) * 8;
}

bool IsosurfaceGPU::find(const float* nodes, unsigned nt, unsigned ne, unsigned nx,
                         unsigned ny, double value, const double spacing[4],
                         IsosurfaceGPUResult& r) {
    r = IsosurfaceGPUResult();
    Impl& m = *impl_;
    m.host_list.clear();
    if (!fits(nt, ne, nx, ny) || !available()) return false;
    auto stream = static_cast<cudaStream_t>(CUDAPipelines::instance().compute_stream());
    GPUIsoParams p = params(nt, ne, nx, ny, value, spacing);
    const size_t n_nodes = size_t(nt + 1) * (ne + 1) * (nx + 1) * (ny + 1);
    r.cubes = p.n_cubes;

    // 1. the cubes the surface may cross
    if (!ensure(m.nodes, m.nodes_b, n_nodes * sizeof(float))
        || !ensure(m.flags, m.flags_b, (size_t)p.n_cubes))
        return false;
    if (!iso_check(cudaMemcpyAsync(m.nodes, nodes, n_nodes * sizeof(float),
                                   cudaMemcpyHostToDevice, stream), "nodes"))
        return false;
    iso_classify<<<(p.n_cubes + 255) / 256, 256, 0, stream>>>(m.nodes, m.flags, p);
    if (!iso_check(cudaGetLastError(), "iso_classify launch")) return false;
    m.host_flags.resize(p.n_cubes);
    if (!iso_check(cudaMemcpyAsync(m.host_flags.data(), m.flags, p.n_cubes,
                                   cudaMemcpyDeviceToHost, stream), "flags")
        || !iso_check(cudaStreamSynchronize(stream), "iso_classify"))
        return false;
    for (unsigned q = 0; q < p.n_cubes; ++q)
        if (m.host_flags[q]) m.host_list.push_back(q);
    const size_t n = m.host_list.size();
    r.crossed = n;
    if (n == 0) return true;
    p.n_list = (unsigned)n;

    // 2. Cornelius in them
    auto fail = [&]() { m.host_list.clear(); return false; };
    if (!ensure(m.list, m.list_b, n * sizeof(unsigned))
        || !ensure(m.counts, m.counts_b, n * sizeof(int))
        || !ensure(m.elems, m.elems_b, n * CF_MAX_ELEMENTS * 8 * sizeof(float)))
        return fail();
    if (!iso_check(cudaMemcpyAsync(m.list, m.host_list.data(), n * sizeof(unsigned),
                                   cudaMemcpyHostToDevice, stream), "list"))
        return fail();
    iso_cornelius<<<(unsigned)((n + 63) / 64), 64, 0, stream>>>(m.nodes, m.list, m.counts,
                                                                 m.elems, p);
    if (!iso_check(cudaGetLastError(), "iso_cornelius launch")) return fail();
    m.host_counts.resize(n);
    if (!iso_check(cudaMemcpyAsync(m.host_counts.data(), m.counts, n * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream), "counts")
        || !iso_check(cudaStreamSynchronize(stream), "iso_cornelius"))
        return fail();

    // 3. the elements found, compacted
    m.host_offsets.resize(n);
    unsigned long long total = 0;
    for (size_t c = 0; c < n; ++c) {
        m.host_offsets[c] = total;
        if (m.host_counts[c] < 0) { r.failed++; continue; }
        total += (unsigned long long)m.host_counts[c];
    }
    r.elements = (size_t)total;
    m.host_elems.resize(total * 8);
    if (total == 0) return true;
    if (!ensure(m.offsets, m.offsets_b, n * sizeof(unsigned long long))
        || !ensure(m.out, m.out_b, total * 8 * sizeof(float)))
        return fail();
    if (!iso_check(cudaMemcpyAsync(m.offsets, m.host_offsets.data(),
                                   n * sizeof(unsigned long long),
                                   cudaMemcpyHostToDevice, stream), "offsets"))
        return fail();
    iso_compact<<<(unsigned)((n + 127) / 128), 128, 0, stream>>>(m.counts, m.offsets,
                                                                  m.elems, m.out,
                                                                  (unsigned)n);
    if (!iso_check(cudaGetLastError(), "iso_compact launch")) return fail();
    if (!iso_check(cudaMemcpyAsync(m.host_elems.data(), m.out, total * 8 * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "elements")
        || !iso_check(cudaStreamSynchronize(stream), "iso_compact"))
        return fail();
    return true;
}
