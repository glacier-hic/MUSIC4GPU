// isosurface_kernels.h -- the bodies of IsosurfaceGPU's kernels, shared by
// music_kernels.metal (Metal) and IsosurfaceGPU_cuda.cu (CUDA), which only wrap
// them: X-SCAPE's SurfaceFinder::Find_full_hypersurface_4D on the GPU, a scalar
// (the temperature) at the nodes of a regular 4D lattice (GPUIsoParams in
// gpu_types.h gives the node and cube order).
//
//   iso_classify_cube   one cube: 1 if the surface may cross it, by
//                       SurfaceFinder::cube_intersects_4D's test (not crossed
//                       if each of the 8 diagonals has both ends strictly on
//                       the same side of the isovalue), exactly: the corner
//                       values are floats, compared with the floats next to
//                       the double isovalue
//   iso_cornelius_cube  one listed cube: Cornelius (cornelius_flat.h, float);
//                       its element count (-1: the CPU must do this cube) and
//                       the elements' centroids and normals, relative to the
//                       cube's lower corner as Cornelius gives them

#ifndef ISOSURFACE_KERNELS_H
#define ISOSURFACE_KERNELS_H

#include "freezeout_kernels.h"   // gpu_types.h, cornelius_flat.h, fo_side

// the 16 corner nodes of cube q: idx[((a*2 + b)*2 + c)*2 + d] for tau + a,
// x + b, y + c, eta + d -- SurfaceFinder's cube[a][b][c][d], and the order
// cf_find_surface_4d reads (tau, x, y, eta)
CF_FN void iso_corners(unsigned int q, GPUIsoParams p, CF_T unsigned int* idx) {
    const unsigned int j = q % p.ny;
    unsigned int r = q / p.ny;
    const unsigned int i = r % p.nx;
    r /= p.nx;
    const unsigned int l = r % p.ne;
    const unsigned int it = r / p.ne;
    const unsigned int ne1 = p.ne + 1, nx1 = p.nx + 1, ny1 = p.ny + 1;
    for (unsigned int a = 0; a < 2; a++)
        for (unsigned int b = 0; b < 2; b++)
            for (unsigned int c = 0; c < 2; c++)
                for (unsigned int d = 0; d < 2; d++)
                    idx[((a*2 + b)*2 + c)*2 + d] =
                        (((it + a)*ne1 + (l + d))*nx1 + (i + b))*ny1 + (j + c);
}

CF_FN int iso_classify_cube(unsigned int q, FO_D const float* T, GPUIsoParams p) {
    unsigned int idx[16];
    iso_corners(q, p, idx);
    float v[16];
    for (int k = 0; k < 16; k++) v[k] = T[idx[k]];
    // the 8 diagonals: corner k and corner 15 - k (all four indices flipped);
    // (value - v[k]) * (v[15-k] - value) < 0 in double <=> both strictly on one
    // side; a non-finite or an equal value is on no side: the cube is crossed
    // (so the double test says too)
    for (int k = 0; k < 8; k++) {
        const int s = fo_side(v[k], p.below, p.above) * fo_side(v[15 - k], p.below, p.above);
        if (!(s > 0)) return 1;
    }
    return 0;
}

// elems[(i*CF_MAX_ELEMENTS + e)*8 + 0..3] the centroid, + 4..7 the normal
CF_FN void iso_cornelius_cube(unsigned int i, FO_D const unsigned int* list,
                              FO_D const float* T, GPUIsoParams p,
                              FO_D int* counts, FO_D float* elems) {
    unsigned int idx[16];
    iso_corners(list[i], p, idx);
    float hc[16];
    for (int k = 0; k < 16; k++) {
        float v = T[idx[k]];
        if (v == p.value) v = p.eq_replace;
        hc[k] = v;
    }
    const float L[4] = {p.dt, p.dx, p.dy, p.deta};
    CfWork<float> w;
    float cen[CF_MAX_ELEMENTS*4], nor[CF_MAX_ELEMENTS*4];
    const int n = cf_find_surface_4d<float>(hc, L, p.value, w, cen, nor);
    counts[i] = n;
    for (int e = 0; e < n; e++)
        for (int d = 0; d < 4; d++) {
            elems[((unsigned long)i*CF_MAX_ELEMENTS + e)*8 + d] = cen[e*4 + d];
            elems[((unsigned long)i*CF_MAX_ELEMENTS + e)*8 + 4 + d] = nor[e*4 + d];
        }
}

#endif  // ISOSURFACE_KERNELS_H
