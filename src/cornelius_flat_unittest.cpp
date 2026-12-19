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
