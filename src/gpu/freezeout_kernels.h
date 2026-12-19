// freezeout_kernels.h -- the bodies of the GPU freeze-out kernels, shared by
// music_kernels.metal (Metal) and FreezeoutGPU_cuda.cu (CUDA), which only wrap
// them.  The same search as Evolve::FindFreezeOutSurface_Cornelius_XY between
// the previously checked step (`kept`: epsilon, rhob, u[4], Wmunu[14], pi_b,
// Ncells floats each, MetalPipelines/CUDAPipelines::keep_curr) and snap_curr:
//
//   fo_classify_cube   one cube: 0 not crossed, 1 a non-finite e at a corner
//                      (skipped with a warning), 2 crossed, 3 crossed at the
//                      transverse edge ("The grid is too small!")
//   fo_cornelius_cube  one crossed cube: Cornelius (cornelius_flat.h, float);
//                      its element count (-1: the CPU must do this check)
//                      and the elements' centroids and normals
//   fo_write_cube      one crossed cube: its SurfaceCells, interpolated
//                      linearly in 4D as the CPU does, W^{mu nu} regulated
//                      as Evolve::regulate_Wmunu
//
// See GPUFreezeoutParams (gpu_types.h) for the cube order and the floats
// around e_fo.  Without charges (the GPU search runs only then), T, mu and P
// at e_fo are the same for every cell: the host passes them.

#ifndef FREEZEOUT_KERNELS_H
#define FREEZEOUT_KERNELS_H

#include "gpu_types.h"
#include "cornelius_flat.h"

#if defined(__METAL_VERSION__)
#define FO_D device
#else
#include <cstring>
#define FO_D
#endif

// the bits of a float (device intrinsics, memcpy in a host compilation)
CF_FN unsigned fo_bits(float v) {
#if defined(__METAL_VERSION__)
    return as_type<uint>(v);
#elif defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    unsigned u;
    std::memcpy(&u, &v, sizeof u);
    return u;
#endif
}

// not by isfinite: fast math may assume finite values
CF_FN bool fo_finite(float v) { return (fo_bits(v) & 0x7f800000u) != 0x7f800000u; }

// the side of e_fo a float lies on, as (double)v - e_fo would say:
// +1 above, -1 below, 0 equal (only if e_fo is a float)
CF_FN int fo_side(float v, float below, float above) {
    return v >= above ? 1 : (v <= below ? -1 : 0);
}

CF_FN void fo_cube_position(int q, GPUFreezeoutParams p, CF_T int& ix, CF_T int& iy,
                            CF_T int& ieta) {
    const int per_slice = p.ncx * p.ncy;
    ieta = q / per_slice;
    const int r = q - ieta * per_slice;
    ix = (r / p.ncy) * p.fac_x;
    iy = (r - (r / p.ncy) * p.ncy) * p.fac_y;
}

// the 8 corner cells: idx[(a*2 + b)*2 + c] at (ix + a*fac_x, iy + b*fac_y, ieta + c)
CF_FN void fo_corners(int ix, int iy, int ieta, GPUFreezeoutParams p, CF_T int* idx) {
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < 2; c++)
                idx[(a*2 + b)*2 + c] = (ix + a*p.fac_x)
                                       + p.nx*((iy + b*p.fac_y) + p.ny*(ieta + c));
}

CF_FN int fo_classify_cube(int q, FO_D const float* prev_e, FO_D const float* curr_e,
                           GPUFreezeoutParams p) {
    int ix, iy, ieta;
    fo_cube_position(q, p, ix, iy, ieta);
    int idx[8];
    fo_corners(ix, iy, ieta, p, idx);
    float ec[8], ep[8];
    bool finite = true;
    for (int i = 0; i < 8; i++) {
        ec[i] = curr_e[idx[i]];
        ep[i] = prev_e[idx[i]];
        finite = finite && fo_finite(ec[i]) && fo_finite(ep[i]);
    }
    if (!finite) return 1;
    // FindFreezeOutSurface_Cornelius_XY's test: not crossed if each of the 8
    // diagonals (now, before) has both ends on the same side of e_fo
    // corner (a, b, c) is idx[(a*2 + b)*2 + c] with a = x, b = y, c = eta
    const int d_now[8]  = {7, 4, 2, 1, 6, 5, 3, 0};   // 111 100 010 001 110 101 011 000
    const int d_last[8] = {0, 3, 5, 6, 1, 2, 4, 7};   // 000 011 101 110 001 010 100 111
    bool crossed = false;
    for (int k = 0; k < 8; k++) {
        const int s = fo_side(ec[d_now[k]], p.eps_below, p.eps_above)
                    * fo_side(ep[d_last[k]], p.eps_below, p.eps_above);
        if (!(s > 0)) { crossed = true; break; }
    }
    if (!crossed) return 0;
    if (ix == 0 || ix >= p.nx - 2*p.fac_x || iy == 0 || iy >= p.ny - 2*p.fac_y)
        return 3;
    return 2;
}

// elems[(i*FO_MAX_ELEMENTS + e)*8 + 0..3] the centroid, + 4..7 the normal
CF_FN void fo_cornelius_cube(int i, FO_D const int* list, FO_D const float* prev_e,
                             FO_D const float* curr_e, GPUFreezeoutParams p,
                             FO_D int* counts, FO_D float* elems) {
    int ix, iy, ieta;
    fo_cube_position(list[i], p, ix, iy, ieta);
    int idx[8];
    fo_corners(ix, iy, ieta, p, idx);
    // hcube[((t*2 + a)*2 + b)*2 + c]: t = 0 the previous check, 1 now
    float hc[16];
    for (int t = 0; t < 2; t++)
        for (int k = 0; k < 8; k++) {
            float v = t ? curr_e[idx[k]] : prev_e[idx[k]];
            if (v == p.eps_fo) v = p.eq_replace;
            hc[t*8 + k] = v;
        }
    const float L[4] = {p.dtau, p.dx, p.dy, p.deta};
    CfWork<float> w;
    float cen[CF_MAX_ELEMENTS*4], nor[CF_MAX_ELEMENTS*4];
    const int n = cf_find_surface_4d<float>(hc, L, p.eps_fo, w, cen, nor);
    counts[i] = n;
    for (int e = 0; e < n; e++)
        for (int d = 0; d < 4; d++) {
            elems[(i*FO_MAX_ELEMENTS + e)*8 + d] = cen[e*4 + d];
            elems[(i*FO_MAX_ELEMENTS + e)*8 + 4 + d] = nor[e*4 + d];
        }
}

CF_FN void fo_write_cube(int i, FO_D const int* list, FO_D const int* counts,
                         FO_D const int* offsets, FO_D const float* elems,
                         FO_D const float* kept, FO_D const float* c_rhob,
                         FO_D const float* c_u, FO_D const float* c_W,
                         FO_D const float* c_pib, GPUFreezeoutParams p,
                         FO_D float* out) {
    const int n = counts[i];
    if (n <= 0) return;
    int ix, iy, ieta;
    fo_cube_position(list[i], p, ix, iy, ieta);
    int idx[8];
    fo_corners(ix, iy, ieta, p, idx);
    const int nc = p.nx * p.ny * p.neta;
    const float L[4] = {p.dtau, p.dx, p.dy, p.deta};
    const float inv = 1.f / (L[0]*L[1]*L[2]*L[3]);
    const float x = p.x0 + ix*p.delta_x;
    const float y = p.y0 + iy*p.delta_y;
    const float eta = p.eta0 + ieta*p.delta_eta;
    for (int e = 0; e < n; e++) {
        FO_D const float* el = elems + (i*FO_MAX_ELEMENTS + e)*8;
        float xf[2][4];
        for (int d = 0; d < 4; d++) {
            xf[1][d] = el[d];
            xf[0][d] = L[d] - el[d];
        }
        // rhob, u^1..3, W[0..10), pi_b
        float acc[15];
        for (int f = 0; f < 15; f++) acc[f] = 0.f;
        for (int t = 0; t < 2; t++)
        for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++)
        for (int c = 0; c < 2; c++) {
            const float wgt = xf[t][0]*xf[a][1]*xf[b][2]*xf[c][3];
            const int cell = idx[(a*2 + b)*2 + c];
            if (t == 0) {
                acc[0] += kept[nc + cell]*wgt;
                for (int m = 1; m < 4; m++) acc[m] += kept[(2 + m)*nc + cell]*wgt;
                for (int m = 0; m < 10; m++) acc[4 + m] += kept[(6 + m)*nc + cell]*wgt;
                acc[14] += kept[20*nc + cell]*wgt;
            } else {
                acc[0] += c_rhob[cell]*wgt;
                for (int m = 1; m < 4; m++) acc[m] += c_u[m*nc + cell]*wgt;
                for (int m = 0; m < 10; m++) acc[4 + m] += c_W[m*nc + cell]*wgt;
                acc[14] += c_pib[cell]*wgt;
            }
        }
        for (int f = 0; f < 15; f++) acc[f] *= inv;
        float u[4];
        u[1] = acc[1]; u[2] = acc[2]; u[3] = acc[3];
        u[0] = CF_SQRT(1.f + u[1]*u[1] + u[2]*u[2] + u[3]*u[3]);
        // Evolve::regulate_Wmunu
        const int map[4][4] = {{0, 1, 2, 3}, {1, 4, 5, 6}, {2, 5, 7, 8}, {3, 6, 8, 9}};
        float W[4][4];
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++)
                W[a][b] = acc[4 + map[a][b]];
        const float g[4] = {-1.f, 1.f, 1.f, 1.f};
        float u_dot_pi[4], u_mu[4];
        for (int a = 0; a < 4; a++) {
            u_dot_pi[a] = -u[0]*W[0][a] + u[1]*W[1][a] + u[2]*W[2][a] + u[3]*W[3][a];
            u_mu[a] = g[a]*u[a];
        }
        const float tr_pi = -W[0][0] + W[1][1] + W[2][2] + W[3][3];
        float udpu = 0.f;
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++)
                udpu += u_mu[a]*W[a][b]*u_mu[b];
        FO_D float* o = out + (offsets[i] + e)*FO_CELL_FLOATS;
        o[0] = p.tau - p.dtau + el[0];
        o[1] = x + el[1];
        o[2] = y + el[2];
        o[3] = eta + el[3];
        for (int d = 0; d < 4; d++) o[4 + d] = el[4 + d];
        o[8] = p.e_out;
        o[9] = p.T_out;
        o[10] = p.P_out;
        for (int d = 0; d < 4; d++) o[11 + d] = u[d];
        o[15] = acc[0];
        o[16] = 0.f;
        o[17] = 0.f;
        o[18] = p.muB_out;
        o[19] = p.muQ_out;
        o[20] = p.muS_out;
        int k = 21;
        for (int a = 0; a < 4; a++)
            for (int b = a; b < 4; b++) {
                const float gab = (a == b) ? g[a] : 0.f;
                const float wr = W[a][b] + u[a]*u_dot_pi[b] + u[b]*u_dot_pi[a]
                                 + u[a]*u[b]*udpu
                                 - (1.f/3.f)*(gab + u[a]*u[b])*(tr_pi + udpu);
                o[k++] = wr * p.hbarc;
            }
        o[31] = acc[14] * p.hbarc;
    }
}

#endif  // FREEZEOUT_KERNELS_H
