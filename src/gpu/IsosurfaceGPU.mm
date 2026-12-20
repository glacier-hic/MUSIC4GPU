// Metal implementation of IsosurfaceGPU (see IsosurfaceGPU.h).  Uses the device,
// queue and shader library that MetalPipelines loads for MUSIC.  Shared
// (unified) memory: the nodes are copied into a shared buffer once, the host
// reads the flags, counts and elements in place.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include "IsosurfaceGPU.h"
#include "MetalPipelines.h"

static_assert(IsosurfaceGPU::kMaxElements == 10, "CF_MAX_ELEMENTS");

namespace {

inline void iso_release(id<MTLBuffer>& b) {
#if !__has_feature(objc_arc)
    if (b) [b release];
#endif
    b = nil;
}

struct Pipes {
    id<MTLComputePipelineState> classify = nil, cornelius = nil;
    bool ok = false;
};

const Pipes& pipes() {
    static bool tried = false;
    static Pipes p;
    if (tried) return p;
    tried = true;
    MetalPipelines& mp = MetalPipelines::instance();
    if (!mp.ready() && !mp.initialize()) return p;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mp.metal_device();
    id<MTLLibrary> lib = (__bridge id<MTLLibrary>)mp.metal_library();
    if (!dev || !lib) return p;
    auto make = [&](NSString* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            fprintf(stderr, "[MUSIC-GPU] %s is not in %s: the surface stays on the "
                            "CPU (rebuild MUSIC)\n",
                    [name UTF8String], mp.library_path().c_str());
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithFunction:fn error:&err];
#if !__has_feature(objc_arc)
        [fn release];
#endif
        if (!pso) {
            fprintf(stderr, "[MUSIC-GPU] %s: %s\n", [name UTF8String],
                    err ? [[err localizedDescription] UTF8String] : "no pipeline");
        }
        return pso;
    };
    p.classify = make(@"iso_classify");
    p.cornelius = make(@"iso_cornelius");
    p.ok = p.classify && p.cornelius;
    return p;
}

// a shared buffer of at least `bytes` (kept when large enough)
bool ensure(id<MTLBuffer>& b, size_t& have, size_t bytes) {
    if (b && have >= bytes) return true;
    id<MTLDevice> dev =
        (__bridge id<MTLDevice>)MetalPipelines::instance().metal_device();
    const size_t n = std::max<size_t>(bytes + bytes / 4, 4096);
    iso_release(b);
    b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    have = b ? n : 0;
    return b != nil;
}

bool run(id<MTLComputePipelineState> pso, NSUInteger n, NSUInteger tg_max,
         void (^bind)(id<MTLComputeCommandEncoder>)) {
    if (n == 0) return true;
    id<MTLCommandQueue> q =
        (__bridge id<MTLCommandQueue>)MetalPipelines::instance().metal_queue();
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    bind(enc);
    const NSUInteger tg = std::min<NSUInteger>(tg_max, [pso maxTotalThreadsPerThreadgroup]);
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "[MUSIC-GPU] isosurface kernel failed: %s\n",
                [cb error] ? [[[cb error] localizedDescription] UTF8String] : "?");
        return false;
    }
    return true;
}

}  // namespace

struct IsosurfaceGPU::Impl {
    id<MTLBuffer> nodes = nil, flags = nil, list = nil, counts = nil, elems = nil;
    size_t nodes_b = 0, flags_b = 0, list_b = 0, counts_b = 0, elems_b = 0;
    std::vector<unsigned> host_list;
    ~Impl() {
        for (id<MTLBuffer>* b : {&nodes, &flags, &list, &counts, &elems}) iso_release(*b);
    }
};

IsosurfaceGPU::IsosurfaceGPU() : impl_(new Impl) {}
IsosurfaceGPU::~IsosurfaceGPU() { delete impl_; }

bool IsosurfaceGPU::available() { return pipes().ok; }

std::size_t IsosurfaceGPU::listed() const { return impl_->host_list.size(); }
unsigned IsosurfaceGPU::cube(std::size_t c) const { return impl_->host_list[c]; }
int IsosurfaceGPU::count(std::size_t c) const {
    return ((const int*)[impl_->counts contents])[c];
}
const float* IsosurfaceGPU::element(std::size_t c, int e) const {
    return (const float*)[impl_->elems contents] + (c * kMaxElements + e) * 8;
}

bool IsosurfaceGPU::find(const float* nodes, unsigned nt, unsigned ne, unsigned nx,
                         unsigned ny, double value, const double spacing[4],
                         IsosurfaceGPUResult& r) {
    r = IsosurfaceGPUResult();
    Impl& m = *impl_;
    m.host_list.clear();
    if (!fits(nt, ne, nx, ny)) return false;
    @autoreleasepool {
        const Pipes& ps = pipes();
        if (!ps.ok) return false;
        GPUIsoParams p = params(nt, ne, nx, ny, value, spacing);
        const size_t n_nodes = size_t(nt + 1) * (ne + 1) * (nx + 1) * (ny + 1);
        if (!ensure(m.nodes, m.nodes_b, n_nodes * sizeof(float))
            || !ensure(m.flags, m.flags_b, (size_t)p.n_cubes))
            return false;
        std::memcpy([m.nodes contents], nodes, n_nodes * sizeof(float));
        r.cubes = p.n_cubes;

        // 1. the cubes the surface may cross
        if (!run(ps.classify, (NSUInteger)p.n_cubes, 256, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:m.nodes offset:0 atIndex:0];
                [enc setBuffer:m.flags offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
            }))
            return false;
        const uint8_t* fl = (const uint8_t*)[m.flags contents];
        for (unsigned q = 0; q < p.n_cubes; ++q)
            if (fl[q]) m.host_list.push_back(q);
        const size_t n = m.host_list.size();
        r.crossed = n;
        if (n == 0) return true;
        p.n_list = (unsigned)n;

        // 2. Cornelius in them
        if (!ensure(m.list, m.list_b, n * sizeof(unsigned))
            || !ensure(m.counts, m.counts_b, n * sizeof(int))
            || !ensure(m.elems, m.elems_b, n * kMaxElements * 8 * sizeof(float))) {
            m.host_list.clear();
            return false;
        }
        std::memcpy([m.list contents], m.host_list.data(), n * sizeof(unsigned));
        if (!run(ps.cornelius, (NSUInteger)n, 64, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:m.nodes offset:0 atIndex:0];
                [enc setBuffer:m.list offset:0 atIndex:1];
                [enc setBuffer:m.counts offset:0 atIndex:2];
                [enc setBuffer:m.elems offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
            })) {
            m.host_list.clear();
            return false;
        }
        const int* cnt = (const int*)[m.counts contents];
        for (size_t c = 0; c < n; ++c) {
            if (cnt[c] < 0) r.failed++;
            else r.elements += (size_t)cnt[c];
        }
    }
    return true;
}
