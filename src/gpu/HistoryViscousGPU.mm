// Metal implementation of HistoryViscousGPU (see HistoryViscousGPU.h).  Uses
// the device, queue and shader library that MetalPipelines loads for MUSIC.
// Shared (unified) memory: the history, the EoS table and the cells are copied
// into shared buffers once; every frame's three kernels go into one serial
// compute encoder (each dispatch sees the writes of the ones before), one
// command buffer, one wait.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include "HistoryViscousGPU.h"
#include "MetalPipelines.h"

namespace {

inline void vh_release(id<MTLBuffer>& b) {
#if !__has_feature(objc_arc)
    if (b) [b release];
#endif
    b = nil;
}

struct Pipes {
    id<MTLComputePipelineState> velocity = nil, step = nil, fill = nil;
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
            fprintf(stderr, "[MUSIC-GPU] %s is not in %s: the viscous terms stay on "
                            "the CPU (rebuild MUSIC)\n",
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
    p.velocity = make(@"vh_velocity");
    p.step = make(@"vh_step");
    p.fill = make(@"vh_fill");
    p.ok = p.velocity && p.step && p.fill;
    return p;
}

bool ensure(id<MTLBuffer>& b, size_t& have, size_t bytes) {
    if (b && have >= bytes) return true;
    id<MTLDevice> dev =
        (__bridge id<MTLDevice>)MetalPipelines::instance().metal_device();
    const size_t n = std::max<size_t>(bytes + bytes / 4, 4096);
    vh_release(b);
    b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    have = b ? n : 0;
    return b != nil;
}

void dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
              NSUInteger n) {
    const NSUInteger tg = std::min<NSUInteger>(256, [pso maxTotalThreadsPerThreadgroup]);
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

}  // namespace

struct HistoryViscousGPU::Impl {
    id<MTLBuffer> rec = nil, eos = nil, cells = nil, out = nil;
    id<MTLBuffer> u[3] = {nil, nil, nil}, s[2] = {nil, nil};
    size_t rec_b = 0, eos_b = 0, cells_b = 0, out_b = 0, u_b[3] = {0, 0, 0},
           s_b[2] = {0, 0};
    ~Impl() {
        for (id<MTLBuffer>* b : {&rec, &eos, &cells, &out, &u[0], &u[1], &u[2], &s[0], &s[1]})
            vh_release(*b);
    }
};

HistoryViscousGPU::HistoryViscousGPU() : impl_(new Impl) {}
HistoryViscousGPU::~HistoryViscousGPU() { delete impl_; }

bool HistoryViscousGPU::available() { return pipes().ok; }

bool HistoryViscousGPU::fill(const float* records, unsigned ntau, GPUViscParams p,
                             const float* eos, const float* cells, unsigned ncells,
                             const unsigned* frame_end, float* out) {
    if (ntau == 0 || p.n == 0) return false;
    Impl& m = *impl_;
    @autoreleasepool {
        const Pipes& ps = pipes();
        if (!ps.ok) return false;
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
        std::memcpy([m.rec contents], records, rec_bytes);
        std::memcpy([m.eos contents], eos, size_t(p.m) * 4 * sizeof(float));
        if (ncells) std::memcpy([m.cells contents], cells, size_t(ncells) * 8 * sizeof(float));
        std::memset([m.s[0] contents], 0, s_bytes);   // pi = Pi = 0 on frame 0
        std::memset([m.s[1] contents], 0, s_bytes);

        id<MTLCommandQueue> q =
            (__bridge id<MTLCommandQueue>)MetalPipelines::instance().metal_queue();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        auto velocity = [&](unsigned k, id<MTLBuffer> u) {
            GPUViscParams pk = p;
            pk.k = k;
            [enc setComputePipelineState:ps.velocity];
            [enc setBuffer:m.rec offset:0 atIndex:0];
            [enc setBuffer:u offset:0 atIndex:1];
            [enc setBytes:&pk length:sizeof(pk) atIndex:2];
            dispatch(enc, ps.velocity, p.n);
        };
        auto fill_cells = [&](unsigned k, unsigned c0, unsigned c1, id<MTLBuffer> sa,
                              id<MTLBuffer> sb) {
            if (c1 <= c0) return;
            GPUViscParams pk = p;
            pk.k = k;
            pk.c0 = c0;
            pk.c1 = c1;
            [enc setComputePipelineState:ps.fill];
            [enc setBuffer:m.cells offset:0 atIndex:0];
            [enc setBuffer:sa offset:0 atIndex:1];
            [enc setBuffer:sb offset:0 atIndex:2];
            [enc setBuffer:m.out offset:0 atIndex:3];
            [enc setBytes:&pk length:sizeof(pk) atIndex:4];
            dispatch(enc, ps.fill, c1 - c0);
        };

        velocity(0, m.u[0]);
        if (ntau > 1) velocity(1, m.u[1]);
        fill_cells(0, 0, frame_end[0], m.s[0], m.s[0]);
        for (unsigned k = 1; k < ntau; k++) {
            id<MTLBuffer> up = m.u[(k - 1) % 3], uc = m.u[k % 3], un = m.u[(k + 1) % 3];
            const bool next = k + 1 < ntau;
            if (next) velocity(k + 1, un);
            GPUViscParams pk = p;
            pk.k = k;
            pk.has_next = next ? 1u : 0u;
            id<MTLBuffer> so = m.s[(k - 1) % 2], sn = m.s[k % 2];
            [enc setComputePipelineState:ps.step];
            [enc setBuffer:m.rec offset:0 atIndex:0];
            [enc setBuffer:m.eos offset:0 atIndex:1];
            [enc setBuffer:up offset:0 atIndex:2];
            [enc setBuffer:uc offset:0 atIndex:3];
            [enc setBuffer:(next ? un : uc) offset:0 atIndex:4];
            [enc setBuffer:so offset:0 atIndex:5];
            [enc setBuffer:sn offset:0 atIndex:6];
            [enc setBytes:&pk length:sizeof(pk) atIndex:7];
            dispatch(enc, ps.step, p.n);
            fill_cells(k, frame_end[k - 1], frame_end[k], so, sn);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[MUSIC-GPU] HistoryViscousGPU failed: %s\n",
                    [cb error] ? [[[cb error] localizedDescription] UTF8String] : "?");
            return false;
        }
        if (ncells) std::memcpy(out, [m.out contents], size_t(ncells) * 11 * sizeof(float));
    }
    return true;
}
