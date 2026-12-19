// cornelius_flat.h -- the 4D surface finder of cornelius.cpp (cornelius++ 1.3,
// P. Huovinen and H. Holopainen; P. Huovinen and H. Petersen, arXiv:1206.3371)
// without classes, pointers or heap memory, so that one source compiles as C++
// (host), CUDA (device) and the Metal Shading Language.
//
// Modified 2026-12 for MUSIC4GPU's freeze-out surface on the GPU: the same
// algorithm as Cornelius::find_surface_4d, operation for operation and in the
// same order (squares -> lines -> polygons -> polyhedra), templated on the
// floating-point type.  In double on the host it returns exactly what
// cornelius.cpp returns (tests/cornelius_flat_unittest.cpp checks this bit for
// bit); the GPU kernels use it in float.  The quirks are kept: a line or
// polygon that is added restarts its loop at index 1 (i = 0, then i++), and
// lines_equal sums its differences and stops early.  Where cornelius.cpp calls
// exit(1) (an odd number of cuts, a polygon from fewer than 3 lines) or would
// overflow a table, cf_find_surface_4d returns -1 and its caller falls back
// to the CPU.
//
// Address spaces: in Metal every array here is in the thread address space
// (CF_T); the corner values come in by value.

#ifndef CORNELIUS_FLAT_H
#define CORNELIUS_FLAT_H

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#define CF_FN static inline
#define CF_T thread
#define CF_SQRT metal::sqrt
#define CF_FABS metal::fabs
#elif defined(__CUDACC__)
#include <math.h>
#define CF_FN __host__ __device__ static inline
#define CF_T
#define CF_SQRT sqrt
#define CF_FABS fabs
#else
#include <cmath>
#define CF_FN static inline
#define CF_T
#define CF_SQRT std::sqrt
#define CF_FABS std::fabs
#endif

// cornelius.cpp squares with pow(x, 2.0): kept in double on the host, x*x
// elsewhere
CF_FN float cf_pow2(float x) { return x * x; }
#if !defined(__METAL_VERSION__)
CF_FN double cf_pow2(double x) {
#if defined(__CUDA_ARCH__)
    return x * x;
#elif defined(__CUDACC__)
    return pow(x, 2.0);
#else
    return std::pow(x, 2.0);
#endif
}
#endif

// the tolerance of Polygon::add_line and Polyhedron::lines_equal: 1e-10 in
// double; in float the shared points are computed by the same operations, so
// they agree exactly, and 1e-7 only allows for one rounding
CF_FN float cf_eps(float) { return 1e-7f; }
#if !defined(__METAL_VERSION__)
CF_FN double cf_eps(double) { return 1e-10; }
#endif

// the offset of a cut from a corner that lies exactly on the surface value:
// 1e-9 of the side in double, as cornelius.cpp; in float 1 - 1e-9 is 1, which
// puts the cut on the corner (degenerate lines, NaN normals), so 1e-6 there.
// (MUSIC's GPU search moves a corner equal to the float surface value by one
// float to the side the double search sees it on, so it does not get here.)
CF_FN float cf_tiny(float) { return 1e-6f; }
#if !defined(__METAL_VERSION__)
CF_FN double cf_tiny(double) { return 1e-9; }
#endif

// In float, an element where the surface only touches a corner has
// tetrahedra (or triangles) of volume exactly 0, and the volume-weighted
// centroid is 0/0; in double the volumes are tiny but not 0 (its normal is
// ~1e-21: it adds nothing to the Cooper-Frye integral).  In float such an
// element's centroid is the mean of its corners.  Not in double, which stays
// cornelius.cpp's arithmetic exactly.
CF_FN bool cf_guard_zero_volume(float) { return true; }
#if !defined(__METAL_VERSION__)
CF_FN bool cf_guard_zero_volume(double) { return false; }
#endif

#define CF_DIM 4
#define CF_SQ_MAX_LINES 2      // Square::MAX_LINES
#define CF_CUBE_MAX_LINES 12   // Cube: NSQUARES*2
#define CF_CUBE_MAX_POLY 8     // Cube::MAX_POLY
#define CF_POLY_MAX_LINES 24   // Polygon::MAX_LINES
#define CF_HC_MAX_LINES 96     // all lines of the 8 cubes
#define CF_HC_MAX_POLYGONS 80  // Hypercube: NCUBES*10
#define CF_PH_MAX_POLYGONS 24  // Polyhedron::MAX_POLYGONS
#define CF_MAX_ELEMENTS 10     // Cornelius::MAX_ELEMENTS, Hypercube::MAX_POLY

// A line: its two corners (start and end after flip_start_end), and the
// point that is always outside.
template <class R> struct CfLine {
    R c[2][CF_DIM];
    R out[CF_DIM];
    int s;   // index of the start corner (0 or 1)
};

// A polygon, once its cube is done: lines [first, first + n) of the
// hypercube's line table, in the polygon's order and orientation, and its
// centroid.
template <class R> struct CfPolygon {
    int first;
    int n;
    R centroid[CF_DIM];
};

template <class R> struct CfWork {
    // the current cube
    CfLine<R> cl[CF_CUBE_MAX_LINES];
    int ncl;
    int cpoly[CF_CUBE_MAX_POLY][CF_POLY_MAX_LINES];   // indices into cl
    int cpn[CF_CUBE_MAX_POLY];
    int ncpoly;
    // the hypercube: all polygons of its cubes
    R hl[CF_HC_MAX_LINES][3][CF_DIM];   // start, end, out
    int nhl;
    CfPolygon<R> poly[CF_HC_MAX_POLYGONS];
    int npoly;
    int cube_nlines_total;
    int cube_ambiguous;
};

// GeneralElement::check_normal_direction
template <class R>
CF_FN void cf_check_normal_direction(CF_T R* normal, CF_T const R* out) {
    R dot_product = 0;
    for (int i = 0; i < CF_DIM; i++) {
        dot_product += out[i] * normal[i];
    }
    if (dot_product < 0) {
        for (int i = 0; i < CF_DIM; i++) {
            normal[i] = -normal[i];
        }
    }
}

// Square::init + construct_lines (+ ends_of_edge, find_outside): the lines
// of one square into the cube's table.  Returns 1 if the square is
// ambiguous, 0 if not, -1 on cornelius.cpp's "Error in EndsOfEdge".
template <class R>
CF_FN int cf_square_lines(R p00, R p01, R p10, R p11, int ci0, int ci1,
                          R cv0, R cv1, CF_T const R* dx, R E0,
                          CF_T CfWork<R>& w) {
    R points[2][2] = {{p00, p01}, {p10, p11}};
    int x1 = -1, x2 = -1;
    for (int i = 0; i < CF_DIM; i++) {
        if (i != ci0 && i != ci1) {
            if (x1 < 0) {
                x1 = i;
            } else {
                x2 = i;
            }
        }
    }
    int above = 0;
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            if (points[i][j] >= E0)
                above++;
        }
    }
    if (above == 0 || above == 4) {
        return 0;
    }
    // ends_of_edge
    const R tiny = cf_tiny(R(0));
    R cuts[4][2];
    int Ncuts = 0;
    // Edge 1
    if ((points[0][0]-E0)*(points[1][0]-E0) < 0) {
        cuts[Ncuts][0] = (points[0][0]-E0)/(points[0][0]-points[1][0])*dx[x1];
        cuts[Ncuts][1] = 0;
        Ncuts++;
    } else if (points[0][0] == E0 && points[1][0] < E0) {
        cuts[Ncuts][0] = tiny*dx[x1];
        cuts[Ncuts][1] = 0;
        Ncuts++;
    } else if (points[1][0] == E0 && points[0][0] < E0) {
        cuts[Ncuts][0] = (R(1.0)-tiny)*dx[x1];
        cuts[Ncuts][1] = 0;
        Ncuts++;
    }
    // Edge 2
    if ((points[0][0]-E0)*(points[0][1]-E0) < 0) {
        cuts[Ncuts][0] = 0;
        cuts[Ncuts][1] = (points[0][0]-E0)/(points[0][0]-points[0][1])*dx[x2];
        Ncuts++;
    } else if (points[0][0] == E0 && points[0][1] < E0) {
        cuts[Ncuts][0] = 0;
        cuts[Ncuts][1] = tiny*dx[x2];
        Ncuts++;
    } else if (points[0][1] == E0 && points[0][0] < E0) {
        cuts[Ncuts][0] = 0;
        cuts[Ncuts][1] = (R(1.0)-tiny)*dx[x2];
        Ncuts++;
    }
    // Edge 3
    if ((points[1][0]-E0)*(points[1][1]-E0) < 0) {
        cuts[Ncuts][0] = dx[x1];
        cuts[Ncuts][1] = (points[1][0]-E0)/(points[1][0]-points[1][1])*dx[x2];
        Ncuts++;
    } else if (points[1][0] == E0 && points[1][1] < E0) {
        cuts[Ncuts][0] = dx[x1];
        cuts[Ncuts][1] = tiny*dx[x2];
        Ncuts++;
    } else if (points[1][1] == E0 && points[1][0] < E0) {
        cuts[Ncuts][0] = dx[x1];
        cuts[Ncuts][1] = (R(1.0)-tiny)*dx[x2];
        Ncuts++;
    }
    // Edge 4
    if ((points[0][1]-E0)*(points[1][1]-E0) < 0) {
        cuts[Ncuts][0] = (points[0][1]-E0)/(points[0][1]-points[1][1])*dx[x1];
        cuts[Ncuts][1] = dx[x2];
        Ncuts++;
    } else if (points[0][1] == E0 && points[1][1] < E0) {
        cuts[Ncuts][0] = tiny*dx[x1];
        cuts[Ncuts][1] = dx[x2];
        Ncuts++;
    } else if (points[1][1] == E0 && points[0][1] < E0) {
        cuts[Ncuts][0] = (R(1.0)-tiny)*dx[x1];
        cuts[Ncuts][1] = dx[x2];
        Ncuts++;
    }
    if (Ncuts != 0 && Ncuts != 2 && Ncuts != 4) {
        return -1;
    }
    // find_outside
    int ambiguous = 0;
    R out[4][2];
    if (Ncuts > 0) {
        if (Ncuts == 4) {
            ambiguous = 1;
            R Emid = 0;
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 2; j++) {
                    Emid += R(0.25)*points[i][j];
                }
            }
            if ((points[0][0] < E0 && Emid < E0) || (points[0][0] > E0 && Emid > E0)) {
                for (int i = 0; i < 2; i++) {
                    R temp = cuts[1][i];
                    cuts[1][i] = cuts[2][i];
                    cuts[2][i] = temp;
                }
            }
            if ((Emid-E0) < 0) {
                for (int i = 0; i < 2; i++) {
                    for (int j = 0; j < 2; j++) {
                        if (j == 0)
                            out[i][j] = R(0.5)*dx[x1];
                        else
                            out[i][j] = R(0.5)*dx[x2];
                    }
                }
            } else {
                if ((points[0][0]-E0) < 0) {
                    for (int i = 0; i < 2; i++) {
                        out[0][i] = 0;
                        if (i == 0)
                            out[1][i] = dx[x1];
                        else
                            out[1][i] = dx[x2];
                    }
                } else {
                    out[0][0] = dx[x1];
                    out[0][1] = 0;
                    out[1][0] = 0;
                    out[1][1] = dx[x2];
                }
            }
        } else {
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 2; j++) {
                    out[i][j] = 0;
                }
            }
            int Nout = 0;
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 2; j++) {
                    if (points[i][j] < E0) {
                        out[0][0] += i*dx[x1];
                        out[0][1] += j*dx[x2];
                        Nout++;
                    }
                }
            }
            if (Nout > 0) {
                for (int i = 0; i < 2; i++) {
                    for (int j = 0; j < 2; j++) {
                        out[i][j] = out[i][j]/R(Nout);
                    }
                }
            }
        }
    }
    // the line elements
    R points_temp[2][CF_DIM];
    for (int i = 0; i < Ncuts; i++) {
        points_temp[i%2][x1] = cuts[i][0];
        points_temp[i%2][x2] = cuts[i][1];
        points_temp[i%2][ci0] = cv0;
        points_temp[i%2][ci1] = cv1;
        if (i%2 == 1) {
            if (w.ncl >= CF_CUBE_MAX_LINES) return -1;
            CF_T CfLine<R>& l = w.cl[w.ncl];
            for (int a = 0; a < 2; a++)
                for (int j = 0; j < CF_DIM; j++)
                    l.c[a][j] = points_temp[a][j];
            l.out[x1] = out[i/2][0];
            l.out[x2] = out[i/2][1];
            l.out[ci0] = cv0;
            l.out[ci1] = cv1;
            l.s = 0;
            w.ncl++;
        }
    }
    return ambiguous;
}

// Polygon::add_line on the cube's polygon k; true if added
template <class R>
CF_FN bool cf_polygon_add_line(CF_T CfWork<R>& w, int k, int li, int donotcheck) {
    if (w.cpn[k] >= CF_POLY_MAX_LINES) {
        return false;
    }
    const R eps = cf_eps(R(0));
    if (donotcheck || w.cpn[k] == 0) {
        w.cpoly[k][w.cpn[k]] = li;
        w.cpn[k]++;
        return true;
    }
    CF_T CfLine<R>& l = w.cl[li];
    CF_T CfLine<R>& last = w.cl[w.cpoly[k][w.cpn[k] - 1]];
    R diff1 = 0;
    R diff2 = 0;
    for (int j = 0; j < CF_DIM; j++) {
        diff1 += CF_FABS(l.c[l.s][j]-last.c[1 - last.s][j]);
        diff2 += CF_FABS(l.c[1 - l.s][j]-last.c[1 - last.s][j]);
    }
    if (diff1 < eps || diff2 < eps) {
        if (diff2 < eps)
            l.s = 1 - l.s;
        w.cpoly[k][w.cpn[k]] = li;
        w.cpn[k]++;
        return true;
    }
    return false;
}

// Polygon::calculate_centroid for a polygon of the hypercube's table
template <class R>
CF_FN void cf_polygon_centroid(CF_T CfWork<R>& w, int pi, int const_i) {
    CF_T CfPolygon<R>& p = w.poly[pi];
    int x1 = -1, x2 = -1, x3 = -1;
    for (int i = 0; i < CF_DIM; i++) {
        if (i != const_i) {
            if (x1 < 0) {
                x1 = i;
            } else if (x2 < 0) {
                x2 = i;
            } else {
                x3 = i;
            }
        }
    }
    R mean[CF_DIM];
    for (int i = 0; i < CF_DIM; i++) {
        mean[i] = 0;
    }
    for (int i = 0; i < p.n; i++) {
        CF_T R* p1 = w.hl[p.first + i][0];
        CF_T R* p2 = w.hl[p.first + i][1];
        for (int j = 0; j < CF_DIM; j++) {
            mean[j] += p1[j] + p2[j];
        }
    }
    for (int j = 0; j < CF_DIM; j++) {
        mean[j] = mean[j]/R(2.0*p.n);
    }
    if (p.n == 3) {
        for (int i = 0; i < CF_DIM; i++) {
            p.centroid[i] = mean[i];
        }
        return;
    }
    R sum_up[CF_DIM];
    R sum_down = 0;
    for (int i = 0; i < CF_DIM; i++) {
        sum_up[i] = 0;
    }
    R a[CF_DIM];
    R b[CF_DIM];
    R cm_i[CF_DIM];
    for (int i = 0; i < p.n; i++) {
        CF_T R* p1 = w.hl[p.first + i][0];
        CF_T R* p2 = w.hl[p.first + i][1];
        for (int j = 0; j < CF_DIM; j++) {
            cm_i[j] = (p1[j] + p2[j] + mean[j])/R(3.0);
        }
        for (int j = 0; j < CF_DIM; j++) {
            a[j] = p1[j] - mean[j];
            b[j] = p2[j] - mean[j];
        }
        R A_i = R(0.5)*CF_SQRT( cf_pow2(a[x2]*b[x3]-a[x3]*b[x2]) + cf_pow2(a[x1]*b[x3]-a[x3]*b[x1]) + cf_pow2(a[x2]*b[x1]-a[x1]*b[x2]) );
        for (int j = 0; j < CF_DIM; j++) {
            sum_up[j] += cm_i[j]*A_i;
        }
        sum_down += A_i;
    }
    if (cf_guard_zero_volume(sum_down) && !(sum_down > R(0))) {
        for (int i = 0; i < CF_DIM; i++) {
            p.centroid[i] = mean[i];
        }
        return;
    }
    for (int i = 0; i < CF_DIM; i++) {
        p.centroid[i] = sum_up[i]/sum_down;
    }
}

// Cube::init + construct_polygons: the polygons of one cube, appended to the
// hypercube's tables.  Returns 0, or -1 on an error.
template <class R>
CF_FN int cf_cube_polygons(CF_T const R* cube /* [2][2][2] */, int const_i,
                           R const_value, CF_T const R* dx, R value0,
                           CF_T CfWork<R>& w) {
    int x1 = -1, x2 = -1, x3 = -1;
    for (int i = 0; i < CF_DIM; i++) {
        if (i != const_i) {
            if (x1 < 0) {
                x1 = i;
            } else if (x2 < 0) {
                x2 = i;
            } else {
                x3 = i;
            }
        }
    }
    // split_to_squares and construct_lines
    w.ncl = 0;
    int sq_ambiguous = 0;
    for (int i = 0; i < CF_DIM; i++) {
        if (i != const_i) {
            for (int j = 0; j < 2; j++) {
                R sq[2][2];
                for (int ci1 = 0; ci1 < 2; ci1++) {
                    for (int ci2 = 0; ci2 < 2; ci2++) {
                        if (i == x1) {
                            sq[ci1][ci2] = cube[(j*2 + ci1)*2 + ci2];
                        } else if (i == x2) {
                            sq[ci1][ci2] = cube[(ci1*2 + j)*2 + ci2];
                        } else {
                            sq[ci1][ci2] = cube[(ci1*2 + ci2)*2 + j];
                        }
                    }
                }
                const int amb = cf_square_lines<R>(sq[0][0], sq[0][1], sq[1][0],
                                                   sq[1][1], const_i, i, const_value,
                                                   j*dx[i], dx, value0, w);
                if (amb < 0) return -1;
                sq_ambiguous += amb;
            }
        }
    }
    const int Nlines = w.ncl;
    w.cube_nlines_total += Nlines;
    w.ncpoly = 0;
    if (Nlines == 0) {
        return 0;
    }
    // check_ambiguous
    int ambiguous = sq_ambiguous;
    if (ambiguous == 0 && Nlines == 6) {
        ambiguous++;
    }
    if (ambiguous > 0) {
        w.cube_ambiguous++;
        int not_used[CF_CUBE_MAX_LINES];
        for (int i = 0; i < Nlines; i++) {
            not_used[i] = 1;
        }
        int used = 0;
        do {
            if (Nlines - used < 3) {
                return -1;   // "Error: cannot construct polygon"
            }
            if (w.ncpoly >= CF_CUBE_MAX_POLY) return -1;
            w.cpn[w.ncpoly] = 0;
            for (int i = 0; i < Nlines; i++) {
                if (not_used[i]) {
                    if (cf_polygon_add_line<R>(w, w.ncpoly, i, 0)) {
                        not_used[i] = 0;
                        used++;
                        i = 0;
                    }
                }
            }
            w.ncpoly++;
        } while (used < Nlines);
    } else {
        w.cpn[0] = 0;
        for (int i = 0; i < Nlines; i++) {
            cf_polygon_add_line<R>(w, 0, i, 1);
        }
        w.ncpoly = 1;
    }
    // the cube's polygons into the hypercube's tables, lines in their final
    // order and orientation, and their centroids
    for (int k = 0; k < w.ncpoly; k++) {
        if (w.npoly >= CF_HC_MAX_POLYGONS || w.nhl + w.cpn[k] > CF_HC_MAX_LINES)
            return -1;
        CF_T CfPolygon<R>& p = w.poly[w.npoly];
        p.first = w.nhl;
        p.n = w.cpn[k];
        for (int m = 0; m < w.cpn[k]; m++) {
            CF_T CfLine<R>& l = w.cl[w.cpoly[k][m]];
            for (int j = 0; j < CF_DIM; j++) {
                w.hl[w.nhl][0][j] = l.c[l.s][j];
                w.hl[w.nhl][1][j] = l.c[1 - l.s][j];
                w.hl[w.nhl][2][j] = l.out[j];
            }
            w.nhl++;
        }
        cf_polygon_centroid<R>(w, w.npoly, const_i);
        w.npoly++;
    }
    return 0;
}

// Polyhedron::lines_equal for lines of the hypercube's table
template <class R>
CF_FN bool cf_lines_equal(CF_T CfWork<R>& w, int l1, int l2) {
    const R eps = cf_eps(R(0));
    CF_T R* p11 = w.hl[l1][0];
    CF_T R* p12 = w.hl[l1][1];
    CF_T R* p21 = w.hl[l2][0];
    R diff1 = 0;
    R diff2 = 0;
    for (int i = 0; i < CF_DIM; i++) {
        diff1 += CF_FABS(p11[i]-p21[i]);
        diff2 += CF_FABS(p12[i]-p21[i]);
        if (diff1 > eps && diff2 > eps)
            return false;
    }
    return true;
}

// Polyhedron::tetravolume
template <class R>
CF_FN void cf_tetravolume(CF_T const R* a, CF_T const R* b, CF_T const R* c, CF_T R* n) {
    R bc01 = b[0]*c[1]-b[1]*c[0];
    R bc02 = b[0]*c[2]-b[2]*c[0];
    R bc03 = b[0]*c[3]-b[3]*c[0];
    R bc12 = b[1]*c[2]-b[2]*c[1];
    R bc13 = b[1]*c[3]-b[3]*c[1];
    R bc23 = b[2]*c[3]-b[3]*c[2];
    n[0] =  R(1.0/6.0)*(a[1]*bc23 - a[2]*bc13 + a[3]*bc12);
    n[1] = -R(1.0/6.0)*(a[0]*bc23 - a[2]*bc03 + a[3]*bc02);
    n[2] =  R(1.0/6.0)*(a[0]*bc13 - a[1]*bc03 + a[3]*bc01);
    n[3] = -R(1.0/6.0)*(a[0]*bc12 - a[1]*bc02 + a[2]*bc01);
}

// Polyhedron::calculate_centroid and calculate_normal for the polygons
// ph[0..nph) of the hypercube's table
template <class R>
CF_FN void cf_polyhedron_element(CF_T CfWork<R>& w, CF_T const int* ph, int nph,
                                 int Ntetrahedra, CF_T R* centroid, CF_T R* normal) {
    // centroid[0..4), normal[0..4)
    R mean[CF_DIM];
    for (int i = 0; i < CF_DIM; i++) {
        mean[i] = 0;
    }
    for (int i = 0; i < nph; i++) {
        CF_T CfPolygon<R>& p = w.poly[ph[i]];
        for (int j = 0; j < p.n; j++) {
            CF_T R* p1 = w.hl[p.first + j][0];
            CF_T R* p2 = w.hl[p.first + j][1];
            for (int k = 0; k < CF_DIM; k++) {
                mean[k] += p1[k] + p2[k];
            }
        }
    }
    for (int j = 0; j < CF_DIM; j++) {
        mean[j] = mean[j]/R(2.0*Ntetrahedra);
    }
    R a[CF_DIM];
    R b[CF_DIM];
    R c[CF_DIM];
    R n[CF_DIM];
    R cm_i[CF_DIM];
    R sum_up[CF_DIM];
    R sum_down = 0;
    for (int i = 0; i < CF_DIM; i++) {
        sum_up[i] = 0;
    }
    for (int i = 0; i < nph; i++) {
        CF_T CfPolygon<R>& p = w.poly[ph[i]];
        CF_T R* cent = p.centroid;
        for (int j = 0; j < p.n; j++) {
            CF_T R* p1 = w.hl[p.first + j][0];
            CF_T R* p2 = w.hl[p.first + j][1];
            for (int k = 0; k < CF_DIM; k++) {
                cm_i[k] = (p1[k] + p2[k] + cent[k] + mean[k])/R(4.0);
            }
            for (int k = 0; k < CF_DIM; k++) {
                a[k] = p1[k] - mean[k];
                b[k] = p2[k] - mean[k];
                c[k] = cent[k] - mean[k];
            }
            cf_tetravolume<R>(a, b, c, n);
            R V_i = 0;
            for (int k = 0; k < CF_DIM; k++) {
                V_i += n[k]*n[k];
            }
            V_i = CF_SQRT(V_i);
            for (int k = 0; k < CF_DIM; k++) {
                sum_up[k] += cm_i[k]*V_i;
            }
            sum_down += V_i;
        }
    }
    for (int i = 0; i < CF_DIM; i++) {
        centroid[i] = (cf_guard_zero_volume(sum_down) && !(sum_down > R(0)))
                      ? mean[i] : sum_up[i]/sum_down;
    }
    // calculate_normal; the sum over the tetrahedra in the same order as
    // cornelius.cpp's sum over its stored normals
    R Vout[CF_DIM];
    for (int i = 0; i < CF_DIM; i++) {
        normal[i] = 0;
    }
    for (int i = 0; i < nph; i++) {
        CF_T CfPolygon<R>& p = w.poly[ph[i]];
        CF_T R* cent = p.centroid;
        for (int j = 0; j < p.n; j++) {
            CF_T R* p1 = w.hl[p.first + j][0];
            CF_T R* p2 = w.hl[p.first + j][1];
            for (int k = 0; k < CF_DIM; k++) {
                a[k] = p1[k] - centroid[k];
                b[k] = p2[k] - centroid[k];
                c[k] = cent[k] - centroid[k];
            }
            cf_tetravolume<R>(a, b, c, n);
            CF_T R* o = w.hl[p.first + j][2];
            for (int k = 0; k < CF_DIM; k++) {
                Vout[k] = o[k] - centroid[k];
            }
            cf_check_normal_direction<R>(n, Vout);
            for (int k = 0; k < CF_DIM; k++) {
                normal[k] += n[k];
            }
        }
    }
}

// Cornelius::find_surface_4d.  hcube[(((i*2 + j)*2 + k)*2 + l)] is the value
// at corner (i, j, k, l) (tau, x, y, eta); dx the four lattice spacings;
// value0 the surface's value.  Writes the elements' centroids and normals,
// element e at [e*4 .. e*4 + 4) (at most CF_MAX_ELEMENTS), and returns their
// number, or -1 where cornelius.cpp would stop or a table would overflow.
template <class R>
CF_FN int cf_find_surface_4d(CF_T const R* hcube, CF_T const R* dx, R value0,
                             CF_T CfWork<R>& w,
                             CF_T R* centroids, CF_T R* normals) {
    int above = 0;
    for (int i = 0; i < 16; i++)
        if (hcube[i] >= value0)
            above++;
    if (above == 0 || above == 16) {
        return 0;
    }
    w.nhl = 0;
    w.npoly = 0;
    w.cube_nlines_total = 0;
    w.cube_ambiguous = 0;
    // split_to_cubes and construct_polygons
    for (int i = 0; i < CF_DIM; i++) {
        for (int j = 0; j < 2; j++) {
            R cu[8];
            for (int ci1 = 0; ci1 < 2; ci1++) {
                for (int ci2 = 0; ci2 < 2; ci2++) {
                    for (int ci3 = 0; ci3 < 2; ci3++) {
                        int idx;
                        if (i == 0) {
                            idx = ((j*2 + ci1)*2 + ci2)*2 + ci3;
                        } else if (i == 1) {
                            idx = ((ci1*2 + j)*2 + ci2)*2 + ci3;
                        } else if (i == 2) {
                            idx = ((ci1*2 + ci2)*2 + j)*2 + ci3;
                        } else {
                            idx = ((ci1*2 + ci2)*2 + ci3)*2 + j;
                        }
                        cu[(ci1*2 + ci2)*2 + ci3] = hcube[idx];
                    }
                }
            }
            if (cf_cube_polygons<R>(cu, i, j*dx[i], dx, value0, w) < 0)
                return -1;
        }
    }
    const int Npolygons = w.npoly;
    // check_ambiguous
    int ambiguous = w.cube_ambiguous;
    if (ambiguous == 0) {
        const int Nlines = w.cube_nlines_total;
        int points = 0;
        for (int i = 0; i < 16; i++) {
            if (hcube[i] < value0) {
                points++;
            }
        }
        if (points > 8) {
            points = 16-points;
        }
        if (Nlines == 24 && points == 2) {
            ambiguous++;
        }
    }
    int Npolyhedrons = 0;
    int ph[CF_PH_MAX_POLYGONS];
    if (ambiguous > 0) {
        int not_used[CF_HC_MAX_POLYGONS];
        for (int i = 0; i < Npolygons; i++) {
            not_used[i] = 1;
        }
        int used = 0;
        do {
            if (Npolyhedrons >= CF_MAX_ELEMENTS) return -1;
            int nph = 0;
            int Ntetrahedra = 0;
            for (int i = 0; i < Npolygons; i++) {
                if (not_used[i]) {
                    // Polyhedron::add_polygon(polygons[i], 0)
                    bool added = false;
                    if (nph >= CF_PH_MAX_POLYGONS) {
                        added = false;
                    } else if (nph == 0) {
                        added = true;
                    } else {
                        for (int q = 0; q < nph && !added; q++) {
                            CF_T CfPolygon<R>& p1 = w.poly[i];
                            CF_T CfPolygon<R>& p2 = w.poly[ph[q]];
                            for (int j = 0; j < p1.n && !added; j++) {
                                for (int k = 0; k < p2.n; k++) {
                                    if (cf_lines_equal<R>(w, p1.first + j, p2.first + k)) {
                                        added = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (added) {
                        ph[nph] = i;
                        nph++;
                        Ntetrahedra += w.poly[i].n;
                        not_used[i] = 0;
                        used++;
                        i = 0;
                    }
                }
            }
            if (nph == 0) return -1;   // nothing can be added: cornelius.cpp loops
            cf_polyhedron_element<R>(w, ph, nph, Ntetrahedra,
                                     centroids + Npolyhedrons*CF_DIM,
                                     normals + Npolyhedrons*CF_DIM);
            Npolyhedrons++;
        } while (used < Npolygons);
    } else {
        int nph = 0;
        int Ntetrahedra = 0;
        for (int i = 0; i < Npolygons; i++) {
            if (nph < CF_PH_MAX_POLYGONS) {
                ph[nph] = i;
                nph++;
                Ntetrahedra += w.poly[i].n;
            }
        }
        cf_polyhedron_element<R>(w, ph, nph, Ntetrahedra,
                                 centroids, normals);
        Npolyhedrons = 1;
    }
    return Npolyhedrons;
}

#endif  // CORNELIUS_FLAT_H
