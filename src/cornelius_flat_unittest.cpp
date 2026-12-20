// gpu/cornelius_flat.h against cornelius.cpp: in double, cf_find_surface_4d
// must return exactly what Cornelius::find_surface_4d returns (the same
// number of elements, the same centroids and normals, bit for bit); in float,
// the same elements to float precision.
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
// this doctest (1.2.7) sizes its signal stack with SIGSTKSZ, not a constant
// since glibc 2.34
#define DOCTEST_CONFIG_NO_POSIX_SIGNALS
#include "doctest.h"
// this doctest breaks into the debugger with x86's int $3 on every Mac
#undef DOCTEST_BREAK_INTO_DEBUGGER
#define DOCTEST_BREAK_INTO_DEBUGGER() ((void)0)
#include "cornelius.h"
#include "gpu/cornelius_flat.h"

namespace {

// MUSIC's freeze-out lattice: (DTAU, DX, DY, DETA)
double kDx[4] = {0.1, 0.3, 0.3, 0.2};
const double kE0 = 1.2335;

struct Hypercubes {
    std::vector<double> v;   // 16 values each, [((i*2 + j)*2 + k)*2 + l]
    size_t n() const { return v.size()/16; }
};

// uniform, smooth (a gradient plus noise), and quantized (corners exactly on
// the surface value, and repeated values)
Hypercubes make_cubes(unsigned seed, int n_each) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0., 1.);
    Hypercubes h;
    for (int c = 0; c < n_each; c++) {
        for (int i = 0; i < 16; i++) h.v.push_back(kE0*(0.5 + u(rng)));
    }
    for (int c = 0; c < n_each; c++) {
        double g[4], e0 = kE0*(0.8 + 0.4*u(rng));
        for (double &x : g) x = kE0*(u(rng) - 0.5);
        for (int i = 0; i < 16; i++) {
            const int a = (i >> 3) & 1, b = (i >> 2) & 1, cc = (i >> 1) & 1, d = i & 1;
            h.v.push_back(e0 + g[0]*a + g[1]*b + g[2]*cc + g[3]*d
                          + 0.05*kE0*(u(rng) - 0.5));
        }
    }
    const double levels[4] = {0.7*kE0, kE0, kE0, 1.3*kE0};
    for (int c = 0; c < n_each; c++) {
        for (int i = 0; i < 16; i++) h.v.push_back(levels[rng() % 4]);
    }
    // MUSIC's floats as doubles: e is stored in float on the GPU
    for (int c = 0; c < n_each; c++) {
        for (int i = 0; i < 16; i++)
            h.v.push_back(static_cast<double>(static_cast<float>(kE0*(0.6 + 0.8*u(rng)))));
    }
    return h;
}

int original(Cornelius &corn, const double* v, double cent[][4], double norm[][4]) {
    double buf[2][2][2][2];
    double *p3[2][2][2], **p2[2][2], ***p1[2];
    for (int i = 0; i < 2; i++) {
        p1[i] = p2[i];
        for (int j = 0; j < 2; j++) {
            p2[i][j] = p3[i][j];
            for (int k = 0; k < 2; k++) {
                p3[i][j][k] = buf[i][j][k];
                for (int l = 0; l < 2; l++)
                    buf[i][j][k][l] = v[((i*2 + j)*2 + k)*2 + l];
            }
        }
    }
    corn.find_surface_4d(p1);
    const int n = corn.get_Nelements();
    for (int e = 0; e < n; e++)
        for (int d = 0; d < 4; d++) {
            cent[e][d] = corn.get_centroid_elem(e, d);
            norm[e][d] = corn.get_normal_elem(e, d);
        }
    return n;
}

}  // namespace

TEST_CASE("cornelius_flat in double is cornelius.cpp, bit for bit") {
    Cornelius corn;
    corn.init(4, kE0, kDx);
    const Hypercubes h = make_cubes(20261219, 50000);
    CfWork<double> w;
    size_t compared = 0, with_elements = 0, skipped = 0, multi = 0;
    for (size_t c = 0; c < h.n(); c++) {
        const double* v = &h.v[16*c];
        double fc[CF_MAX_ELEMENTS*4], fn[CF_MAX_ELEMENTS*4];
        const int nf = cf_find_surface_4d<double>(v, kDx, kE0, w, fc, fn);
        if (nf < 0) {   // cornelius.cpp would stop the program here
            skipped++;
            continue;
        }
        double oc[CF_MAX_ELEMENTS][4], on[CF_MAX_ELEMENTS][4];
        const int no = original(corn, v, oc, on);
        REQUIRE(nf == no);
        for (int e = 0; e < no; e++) {
            for (int d = 0; d < 4; d++) {
                REQUIRE(std::memcmp(&fc[e*4 + d], &oc[e][d], sizeof(double)) == 0);
                REQUIRE(std::memcmp(&fn[e*4 + d], &on[e][d], sizeof(double)) == 0);
            }
        }
        compared++;
        with_elements += (no > 0);
        multi += (no > 1);
    }
    MESSAGE(compared << " hypercubes identical (" << with_elements
            << " with elements, " << multi << " with several), "
            << skipped << " where cornelius.cpp stops");
    CHECK(with_elements > 100000);
    CHECK(multi > 0);
    CHECK(skipped < h.n()/1000);
}

TEST_CASE("cornelius_flat in float agrees with cornelius.cpp") {
    // as on the GPU: the same elements, centroids and normals to float
    // precision.  The four kinds of make_cubes, n_each cubes each; the third
    // puts corners exactly on the surface value, where float cuts sit 1e-6
    // (not 1e-9) of a side from the corner (cf_tiny).
    Cornelius corn;
    corn.init(4, kE0, kDx);
    const int n_each = 20000;
    const Hypercubes h = make_cubes(4242, n_each);
    CfWork<float> w;
    const float dxf[4] = {float(kDx[0]), float(kDx[1]), float(kDx[2]), float(kDx[3])};
    const double vol = kDx[1]*kDx[2]*kDx[3];
    const char* kinds[4] = {"uniform", "smooth", "on the surface value", "float-stored"};
    for (int kind = 0; kind < 4; kind++) {
        size_t diff_n = 0, elements = 0;
        double max_dc = 0., max_dn = 0., sum[4] = {0., 0., 0., 0.}, dsum[4] = {0., 0., 0., 0.};
        for (size_t c = size_t(kind)*n_each; c < size_t(kind + 1)*n_each; c++) {
            const double* v = &h.v[16*c];
            float vf[16];
            for (int i = 0; i < 16; i++) vf[i] = float(v[i]);
            float fc[CF_MAX_ELEMENTS*4], fn[CF_MAX_ELEMENTS*4];
            const int nf = cf_find_surface_4d<float>(vf, dxf, float(kE0), w, fc, fn);
            double oc[CF_MAX_ELEMENTS][4], on[CF_MAX_ELEMENTS][4];
            const int no = original(corn, v, oc, on);
            if (nf != no) { diff_n++; continue; }
            for (int e = 0; e < no; e++) {
                for (int d = 0; d < 4; d++) {
                    max_dc = std::max(max_dc, std::fabs(double(fc[e*4 + d]) - oc[e][d]));
                    max_dn = std::max(max_dn, std::fabs(double(fn[e*4 + d]) - on[e][d])/vol);
                    sum[d] += on[e][d];
                    dsum[d] += double(fn[e*4 + d]) - on[e][d];
                }
                elements++;
            }
        }
        double max_rel_sum = 0.;
        for (int d = 0; d < 4; d++)
            max_rel_sum = std::max(max_rel_sum, std::fabs(dsum[d]/sum[d]));
        MESSAGE(kinds[kind] << ": " << elements << " elements, " << diff_n
                << " cubes with another count; centroids within " << max_dc
                << " fm, normals within " << max_dn << " of DX*DY*DETA, sums of the"
                " normals within " << max_rel_sum);
        CHECK(diff_n == 0);
        CHECK(max_dc < (kind == 2 ? 1e-3 : 1e-5));
        CHECK(max_dn < 1e-4);
        CHECK(max_rel_sum < 1e-5);
    }
}

// ── IsosurfaceGPU (X-SCAPE's SurfaceFinder on the GPU) against the double search ──
#include "gpu/IsosurfaceGPU.h"

namespace {

// a lattice of float node values around `value`: a blob that cools in tau, noise, and
// some nodes exactly at float(value) (the stored temperatures are floats)
std::vector<float> make_nodes(unsigned nt, unsigned ne, unsigned nx, unsigned ny,
                              double value, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0., 1.);
    std::vector<float> T((size_t)(nt + 1) * (ne + 1) * (nx + 1) * (ny + 1));
    for (unsigned it = 0; it <= nt; it++)
        for (unsigned l = 0; l <= ne; l++)
            for (unsigned i = 0; i <= nx; i++)
                for (unsigned j = 0; j <= ny; j++) {
                    const double x = (i - nx/2.)/nx, y = (j - ny/2.)/ny, e = (l - ne/2.)/ne;
                    const double r2 = x*x + y*y + e*e;
                    double v = value*(1.6 - 1.2*it/nt)*std::exp(-2.*r2) + 0.004*(u(rng) - 0.5);
                    const double w = u(rng);      // nodes on the value, and one float off
                    if (w < 0.01) v = value;
                    else if (w < 0.015) v = std::nextafter((float)value, 1.f);
                    else if (w < 0.02) v = std::nextafter((float)value, 0.f);
                    T[((size_t(it)*(ne + 1) + l)*(nx + 1) + i)*(ny + 1) + j] = (float)v;
                }
    return T;
}

}  // namespace

TEST_CASE("IsosurfaceGPU finds the double search's cubes and elements") {
    if (!IsosurfaceGPU::available()) {
        MESSAGE("no GPU: IsosurfaceGPU not tested");
        return;
    }
    const unsigned nt = 13, ne = 9, nx = 17, ny = 15;
    // SurfaceFinder's T_cut is a float (Jetscape::real): 0.15f, as a double
    const double value = (double)0.15f;
    const double L[4] = {0.1, 0.3875, 0.3875, 0.3125};
    const std::vector<float> T = make_nodes(nt, ne, nx, ny, value, 7);
    IsosurfaceGPU iso;
    IsosurfaceGPUResult r;
    REQUIRE(iso.find(T.data(), nt, ne, nx, ny, value, L, r));
    CHECK(r.cubes == (size_t)nt*ne*nx*ny);
    // the double search: SurfaceFinder's crossing test, then Cornelius in double
    std::vector<unsigned> listed;
    size_t compared = 0, elements = 0;
    double worst_c = 0., worst_n = 0., worst_sum = 0.;
    // elements more than 1e-5 of a face (normal) off, or, where the element is not a mere
    // touch of a corner (|normal| > 1e-4 of a face), 1e-5 of L (centroid); a touch has
    // no flux, and its centroid is its corners' mean in float (cf_guard_zero_volume)
    size_t off = 0;
    for (unsigned q = 0; q < nt*ne*nx*ny; q++) {
        const unsigned j = q % ny, i = (q/ny) % nx, l = (q/ny/nx) % ne, it = q/ny/nx/ne;
        double h[16];
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++)
            for (int c = 0; c < 2; c++) for (int d = 0; d < 2; d++)
                h[((a*2 + b)*2 + c)*2 + d] = T[((size_t(it + a)*(ne + 1) + (l + d))*(nx + 1)
                                                 + (i + b))*(ny + 1) + (j + c)];
        bool same_side = true;
        for (int k = 0; k < 8; k++)
            if (!((value - h[k])*(h[15 - k] - value) < 0.)) same_side = false;
        if (same_side) continue;
        listed.push_back(q);
        const size_t c = listed.size() - 1;
        if (c >= iso.listed() || iso.cube(c) != q) continue;   // checked below
        CfWork<double> w;
        double cen[CF_MAX_ELEMENTS*4], nor[CF_MAX_ELEMENTS*4];
        const int n = cf_find_surface_4d<double>(h, L, value, w, cen, nor);
        const int g = iso.count(c);
        if (g < 0) continue;                 // the caller does it on the CPU
        CHECK(g == n);
        if (g != n) continue;
        compared++;
        elements += n;
        double sum_g[4] = {0, 0, 0, 0}, sum_d[4] = {0, 0, 0, 0};
        for (int e = 0; e < n; e++) {
            const float* el = iso.element(c, e);
            double dev = 0., size = 0.;
            for (int d = 0; d < 4; d++)
                size = std::max(size, std::fabs(nor[e*4 + d])/(L[0]*L[1]*L[2]*L[3]/L[d]));
            for (int d = 0; d < 4; d++) {
                const double face = L[0]*L[1]*L[2]*L[3]/L[d];
                if (size > 1e-4) {
                    dev = std::max(dev, std::fabs(el[d] - cen[e*4 + d])/L[d]);
                    worst_c = std::max(worst_c, std::fabs(el[d] - cen[e*4 + d])/L[d]);
                }
                dev = std::max(dev, std::fabs(el[4 + d] - nor[e*4 + d])/face);
                worst_n = std::max(worst_n, std::fabs(el[4 + d] - nor[e*4 + d])/face);
                sum_g[d] += el[4 + d];
                sum_d[d] += nor[e*4 + d];
            }
            if (dev > 1e-5) off++;
        }
        for (int d = 0; d < 4; d++)
            worst_sum = std::max(worst_sum, std::fabs(sum_g[d] - sum_d[d])
                                                /(L[0]*L[1]*L[2]*L[3]/L[d]));
    }
    CHECK(listed.size() == iso.listed());
    bool same_cubes = listed.size() == iso.listed();
    for (size_t c = 0; same_cubes && c < listed.size(); c++)
        same_cubes = listed[c] == iso.cube(c);
    CHECK(same_cubes);
    CHECK(compared + r.failed == listed.size());
    CHECK(elements == r.elements);
    MESSAGE("IsosurfaceGPU: " << listed.size() << " cubes, " << elements
            << " elements, " << r.failed << " on the CPU; " << off
            << " elements off by more than 1e-5 (largest: centroid " << worst_c
            << " of L, normal " << worst_n << " of a face); each cube's sum of normals "
            << "within " << worst_sum << " of a face");
    // nodes exactly at the value (1 % of them here, a stress case) put cuts 1e-6 of a
    // side from a corner in float, 1e-9 in double: each cube's surface, the sum of its
    // normals, stays within 1e-4 of a face, and few elements move more than 1e-5
    CHECK(worst_sum < 1e-4);
    CHECK(worst_c < 1e-3);
    CHECK(off*100 < elements);
}
