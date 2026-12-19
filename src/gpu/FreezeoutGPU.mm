// Metal implementation of FreezeoutGPU (see FreezeoutGPU.h).  Uses the device,
// queue and shader library that MetalPipelines loads for MUSIC; the kept step
// is an MTLBuffer of MetalPipelines::alloc_state.  Shared (unified) memory:
// the host reads the flags, counts and cells in place.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include "FreezeoutGPU.h"
#include "MetalPipelines.h"

static_assert(sizeof(SurfaceCell) == FO_CELL_FLOATS * sizeof(float),
              "SurfaceCell is FO_CELL_FLOATS floats");

namespace {

inline void fo_release(id<MTLBuffer>& b) {
#if !__has_feature(objc_arc)
    if (b) [b release];
#endif
    b = nil;
}

struct Pipes {
    id<MTLComputePipelineState> classify = nil, cornelius = nil, write = nil;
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
            fprintf(stderr, "[MUSIC-GPU] %s is not in %s: the freeze-out "
                            "surface stays on the CPU (rebuild MUSIC)\n",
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
    p.classify = make(@"fo_classify");
    p.cornelius = make(@"fo_cornelius");
    p.write = make(@"fo_write");
    p.ok = p.classify && p.cornelius && p.write;
    return p;
}

// a shared buffer of at least `bytes` (kept when large enough)
bool ensure(id<MTLBuffer>& b, size_t& have, size_t bytes) {
    if (b && have >= bytes) return true;
    id<MTLDevice> dev =
        (__bridge id<MTLDevice>)MetalPipelines::instance().metal_device();
    const size_t n = std::max<size_t>(bytes + bytes / 2, 4096);
    fo_release(b);
    b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    have = b ? n : 0;
    return b != nil;
}

// the GPUGrid buffer that holds `ptr`, and ptr's offset in it
bool grid_buffer(GPUGrid& gpu, const void* ptr, id<MTLBuffer>& buf, NSUInteger& off) {
    void** h = gpu.buf_handle_ptr();
    for (int i = 0; i < gpu.buf_handle_count(); ++i) {
        if (!h[i]) continue;
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)h[i];
        const uint8_t* base = (const uint8_t*)[b contents];
        const uint8_t* p = (const uint8_t*)ptr;
        if (p >= base && p < base + [b length]) {
            buf = b;
            off = (NSUInteger)(p - base);
            return true;
        }
    }
    return false;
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
        fprintf(stderr, "[MUSIC-GPU] freeze-out kernel failed: %s\n",
                [cb error] ? [[[cb error] localizedDescription] UTF8String] : "?");
        return false;
    }
    return true;
}

}  // namespace

struct FreezeoutGPU::Impl {
    id<MTLBuffer> flags = nil, list = nil, counts = nil, offsets = nil, elems = nil, out = nil;
    size_t flags_b = 0, list_b = 0, counts_b = 0, offsets_b = 0, elems_b = 0, out_b = 0;
    std::vector<int> host_list, host_offsets;
    ~Impl() {
        for (id<MTLBuffer>* b : {&flags, &list, &counts, &offsets, &elems, &out}) fo_release(*b);
    }
};

FreezeoutGPU::FreezeoutGPU() : impl_(new Impl) {}
FreezeoutGPU::~FreezeoutGPU() { delete impl_; }

bool FreezeoutGPU::available() { return pipes().ok; }

bool FreezeoutGPU::find(GPUGrid& gpu, const void* kept, GPUFreezeoutParams p,
                        std::vector<SurfaceCell>& out, FreezeoutGPUResult& r) {
    r = FreezeoutGPUResult();
    @autoreleasepool {
        const Pipes& ps = pipes();
        if (!ps.ok || !kept) return false;
        MetalPipelines& mp = MetalPipelines::instance();
        mp.end_batch();      // the step's kernels are committed ...
        mp.wait();           // ... and done
        id<MTLBuffer> kb = (__bridge id<MTLBuffer>)mp.state_buffer(kept);
        if (!kb) return false;
        const GPUSnapshot& s = gpu.snap_curr;
        id<MTLBuffer> be, br, bu, bw, bp;
        NSUInteger oe, orr, ou, ow, op;
        if (!grid_buffer(gpu, s.epsilon, be, oe) || !grid_buffer(gpu, s.rhob, br, orr)
            || !grid_buffer(gpu, s.u, bu, ou) || !grid_buffer(gpu, s.Wmunu, bw, ow)
            || !grid_buffer(gpu, s.pi_b, bp, op))
            return false;
        Impl& m = *impl_;

        // 1. the cubes' flags
        const int ncubes = p.nslices * p.ncx * p.ncy;
        if (!ensure(m.flags, m.flags_b, (size_t)ncubes)) return false;
        p.n_cubes = 0;
        if (!run(ps.classify, (NSUInteger)ncubes, 256, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:kb offset:0 atIndex:0];
                [enc setBuffer:be offset:oe atIndex:1];
                [enc setBuffer:m.flags offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
            }))
            return false;
        const uint8_t* fl = (const uint8_t*)[m.flags contents];
        m.host_list.clear();
        for (int q = 0; q < ncubes; ++q) {
            const uint8_t f = fl[q];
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
        std::memcpy([m.list contents], m.host_list.data(), n * sizeof(int));
        if (!run(ps.cornelius, (NSUInteger)n, 64, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:kb offset:0 atIndex:0];
                [enc setBuffer:be offset:oe atIndex:1];
                [enc setBuffer:m.list offset:0 atIndex:2];
                [enc setBuffer:m.counts offset:0 atIndex:3];
                [enc setBuffer:m.elems offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
            }))
            return false;
        const int* cnt = (const int*)[m.counts contents];
        m.host_offsets.resize(n);
        size_t total = 0;
        for (int i = 0; i < n; ++i) {
            if (cnt[i] < 0) { r.failed++; continue; }
            m.host_offsets[i] = (int)total;
            total += (size_t)cnt[i];
        }
        if (r.failed > 0) return false;
        if (total == 0) return true;

        // 3. the surface cells
        if (!ensure(m.offsets, m.offsets_b, n * sizeof(int))
            || !ensure(m.out, m.out_b, total * FO_CELL_FLOATS * sizeof(float)))
            return false;
        std::memcpy([m.offsets contents], m.host_offsets.data(), n * sizeof(int));
        if (!run(ps.write, (NSUInteger)n, 128, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:kb offset:0 atIndex:0];
                [enc setBuffer:br offset:orr atIndex:1];
                [enc setBuffer:bu offset:ou atIndex:2];
                [enc setBuffer:bw offset:ow atIndex:3];
                [enc setBuffer:bp offset:op atIndex:4];
                [enc setBuffer:m.list offset:0 atIndex:5];
                [enc setBuffer:m.counts offset:0 atIndex:6];
                [enc setBuffer:m.offsets offset:0 atIndex:7];
                [enc setBuffer:m.elems offset:0 atIndex:8];
                [enc setBuffer:m.out offset:0 atIndex:9];
                [enc setBytes:&p length:sizeof(p) atIndex:10];
            }))
            return false;
        const size_t old = out.size();
        out.resize(old + total);
        std::memcpy(out.data() + old, [m.out contents], total * sizeof(SurfaceCell));
        r.cells = total;
        return true;
    }
}
