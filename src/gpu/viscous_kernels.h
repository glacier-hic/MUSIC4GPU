// viscous_kernels.h -- the bodies of HistoryViscousGPU's kernels, shared by
// music_kernels.metal (Metal) and HistoryViscousGPU_cuda.cu (CUDA), which only
// wrap them: X-SCAPE's HistoryViscous (pi^{mu nu} and Pi rebuilt from a stored
// history by MUSIC's relaxation equations) on the GPU, in float.
//
//   vh_velocity_node  u^mu = (u^tau, u^x, u^y, u^eta) of one grid point of
//                     frame p.k from its lab velocities (u^eta in 1/fm)
//   vh_step_node      one grid point of frame p.k: the old state advected
//                     from its departure point (the velocity of frame k - 1),
//                     the gradients (numpy.gradient's differences, Milne
//                     Christoffel terms), sigma doubly projected, then Pi and
//                     pi relaxed exactly toward their targets
//   vh_fill_cell      one surface cell: the state between frames k - 1 and k
//                     interpolated to the cell, pi projected to its u
//
// GPUViscParams (gpu_types.h) gives the layouts.  The same operations as
// HistoryViscous::Fill, in float.

#ifndef VISCOUS_KERNELS_H
#define VISCOUS_KERNELS_H

#include "freezeout_kernels.h"   // gpu_types.h, CF_FN, CF_T, FO_D
#if !defined(__METAL_VERSION__)
#include <cmath>
#endif

#define VH_HBARC 0.19733f
#define VH_NPI 10
#define VH_NSTATE 11

CF_FN float vh_min(float a, float b) { return a < b ? a : b; }
CF_FN float vh_max(float a, float b) { return a > b ? a : b; }

// pi component c: its (mu, nu)
CF_FN int vh_mu(int c) {
    const int m[VH_NPI] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 3};
    return m[c];
}
CF_FN int vh_nu(int c) {
    const int v[VH_NPI] = {0, 1, 2, 3, 1, 2, 3, 2, 3, 3};
    return v[c];
}

// numpy.interp on the EoS table: column col (1 P, 2 T, 3 c_s^2) at e
CF_FN float vh_eos(FO_D const float* eos, unsigned int m, int col, float e) {
    if (e <= eos[0]) return eos[col];
    if (e >= eos[(m - 1) * 4]) return eos[(m - 1) * 4 + col];
    unsigned int lo = 0, hi = m - 1;   // eos[lo] <= e < eos[hi]
    while (hi - lo > 1) {
        const unsigned int mid = (lo + hi) / 2;
        if (eos[mid * 4] <= e) lo = mid; else hi = mid;
    }
    const float w = (e - eos[lo * 4]) / (eos[hi * 4] - eos[lo * 4]);
    return eos[lo * 4 + col] + w * (eos[hi * 4 + col] - eos[lo * 4 + col]);
}

CF_FN float vh_eta_over_s(float T, GPUViscParams p) {
    const float slope = T < p.sh_T_kink ? p.sh_low : p.sh_high;
    return vh_max(p.sh_at_kink + slope * (T - p.sh_T_kink), 1e-3f);
}

CF_FN float vh_zeta_over_s(float T, GPUViscParams p) {
    const float d = T - p.bk_T_peak;
    const float sign = d > 0.f ? 1.f : (d < 0.f ? -1.f : 0.f);
    const float r = d / (p.bk_width * (p.bk_lambda * sign + 1.f));
    return p.bk_max / (1.f + r * r);
}

CF_FN void vh_velocity_node(unsigned int q, FO_D const float* rec, FO_D float* u,
                            GPUViscParams p) {
    const unsigned long base = ((unsigned long)p.k * p.n + q) * p.nrec;
    const float vx = rec[base + p.ivx], vy = rec[base + p.ivy], vz = rec[base + p.ivz];
    const float v2 = vh_min(vx * vx + vy * vy + vz * vz, 1.f - 1e-7f);
    const float g = 1.f / sqrt(1.f - v2);
    const float eta = p.eta_min + (q % p.neta) * p.deta;
    const float ch = cosh(eta), sh = sinh(eta);
    const float tau = p.tau_min + p.k * p.dtau;
    u[q] = g * (ch - vz * sh);
    u[p.n + q] = g * vx;
    u[2 * p.n + q] = g * vy;
    u[3 * p.n + q] = g * (vz * ch - sh) / tau;
}

// trilinear sample of the state at fractional grid indices, clamped
// (scipy's map_coordinates(order=1, mode="nearest"))
CF_FN void vh_corner(float f, unsigned int n, CF_T unsigned int& i0, CF_T float& w) {
    if (n == 1) { i0 = 0; w = 0.f; return; }
    f = vh_min(vh_max(f, 0.f), (float)(n - 1));
    i0 = (unsigned int)f;
    if (i0 > n - 2) i0 = n - 2;
    w = f - (float)i0;
}

CF_FN void vh_sample(FO_D const float* s, float fx, float fy, float fe, GPUViscParams p,
                     CF_T float* out) {
    unsigned int i0, j0, l0;
    float wx, wy, we;
    vh_corner(fx, p.nx, i0, wx);
    vh_corner(fy, p.ny, j0, wy);
    vh_corner(fe, p.neta, l0, we);
    const unsigned int i1 = i0 + 1 < p.nx ? i0 + 1 : i0;
    const unsigned int j1 = j0 + 1 < p.ny ? j0 + 1 : j0;
    const unsigned int l1 = l0 + 1 < p.neta ? l0 + 1 : l0;
    const unsigned int sx = p.ny * p.neta, sy = p.neta;
    const unsigned int c[8] = {i0 * sx + j0 * sy + l0, i0 * sx + j0 * sy + l1,
                               i0 * sx + j1 * sy + l0, i0 * sx + j1 * sy + l1,
                               i1 * sx + j0 * sy + l0, i1 * sx + j0 * sy + l1,
                               i1 * sx + j1 * sy + l0, i1 * sx + j1 * sy + l1};
    const float w[8] = {(1 - wx) * (1 - wy) * (1 - we), (1 - wx) * (1 - wy) * we,
                        (1 - wx) * wy * (1 - we),       (1 - wx) * wy * we,
                        wx * (1 - wy) * (1 - we),       wx * (1 - wy) * we,
                        wx * wy * (1 - we),             wx * wy * we};
    for (int m = 0; m < VH_NSTATE; m++) {
        float acc = 0.f;
        for (int k = 0; k < 8; k++) acc += w[k] * s[(unsigned long)m * p.n + c[k]];
        out[m] = acc;
    }
}

CF_FN void vh_step_node(unsigned int q, FO_D const float* rec, FO_D const float* eos,
                        FO_D const float* u_prev, FO_D const float* u_cur,
                        FO_D const float* u_next, FO_D const float* s_old,
                        FO_D float* s_new, GPUViscParams p) {
    const unsigned int n = p.n, sx = p.ny * p.neta, sy = p.neta;
    const unsigned int i = q / sx, j = (q / sy) % p.ny, l = q % p.neta;
    const float tau = p.tau_min + p.k * p.dtau;
    const float e = vh_max(rec[((unsigned long)p.k * n + q) * p.nrec + p.ie], 1e-8f);
    const float T = vh_max(vh_eos(eos, p.m, 2, e), 1e-4f);
    if (T < p.T_cut) {
        for (int m = 0; m < VH_NSTATE; m++) s_new[(unsigned long)m * n + q] = 0.f;
        return;
    }
    // advect the old state from the departure point (frame k - 1's velocity)
    float adv[VH_NSTATE];
    {
        const float u0 = u_prev[q];
        vh_sample(s_old, (float)i - u_prev[n + q] / u0 * p.dtau / p.dx,
                  (float)j - u_prev[2 * n + q] / u0 * p.dtau / p.dy,
                  (float)l - u_prev[3 * n + q] / u0 * p.dtau / p.deta, p, adv);
    }
    // gradients d_alpha u^nu (alpha = tau, x, y, eta)
    const unsigned int qxm = i > 0 ? q - sx : q, qxp = i + 1 < p.nx ? q + sx : q;
    const unsigned int qym = j > 0 ? q - sy : q, qyp = j + 1 < p.ny ? q + sy : q;
    const unsigned int qem = l > 0 ? q - 1 : q, qep = l + 1 < p.neta ? q + 1 : q;
    const float hx = p.dx * (float)((qxp - qxm) / sx), hy = p.dy * (float)((qyp - qym) / sy),
                he = p.deta * (float)(qep - qem);
    const float inv_dt = p.has_next ? 1.f / (2.f * p.dtau) : 1.f / p.dtau;
    float du[4][4], u[4];
    for (int c = 0; c < 4; c++) {
        const unsigned long o = (unsigned long)c * n;
        u[c] = u_cur[o + q];
        const float un = p.has_next ? u_next[o + q] : u_cur[o + q];
        du[0][c] = (un - u_prev[o + q]) * inv_dt;
        du[1][c] = (u_cur[o + qxp] - u_cur[o + qxm]) / hx;
        du[2][c] = (u_cur[o + qyp] - u_cur[o + qym]) / hy;
        du[3][c] = (u_cur[o + qep] - u_cur[o + qem]) / he;
    }
    du[3][0] += tau * u[3];
    du[0][3] += u[3] / tau;
    du[3][3] += u[0] / tau;
    const float theta = du[0][0] + du[1][1] + du[2][2] + du[3][3];
    const float gd[4] = {1.f, -1.f, -1.f, -tau * tau};
    const float gi[4] = {1.f, -1.f, -1.f, -1.f / (tau * tau)};
    float Delta[4][4], Pmix[4][4], DP[4][4], B[4][4];
    for (int m = 0; m < 4; m++)
        for (int v = 0; v < 4; v++) {
            Delta[m][v] = (m == v ? gi[m] : 0.f) - u[m] * u[v];
            Pmix[m][v] = (m == v ? 1.f : 0.f) - gd[m] * u[m] * u[v];
        }
    for (int a = 0; a < 4; a++)
        for (int v = 0; v < 4; v++) {
            float acc = 0.f;
            for (int b = 0; b < 4; b++) acc += du[a][b] * Pmix[b][v];
            DP[a][v] = acc;
        }
    float trB = 0.f;
    for (int m = 0; m < 4; m++)
        for (int v = 0; v < 4; v++) {
            float acc = 0.f;
            for (int a = 0; a < 4; a++) acc += Delta[m][a] * DP[a][v];
            B[m][v] = acc;
        }
    for (int m = 0; m < 4; m++) trB += gd[m] * B[m][m];
    const float L[4] = {1.f, 1.f, 1.f, tau};

    // thermodynamics and transport coefficients
    const float epP = e + vh_eos(eos, p.m, 1, e);
    const float s = epP / T;
    const float eta_v = vh_eta_over_s(T, p) * s, zeta_v = vh_zeta_over_s(T, p) * s;
    const float epP_fm = epP / VH_HBARC;
    const float tau_pi = vh_min(vh_max(p.relax_shear * eta_v / epP_fm, p.relax_min),
                                p.relax_max);
    const float cf = vh_max(1.f / 3.f - vh_eos(eos, p.m, 3, e), 1e-3f);
    const float tau_Pi = vh_min(vh_max(p.relax_bulk / (cf * cf) * zeta_v / epP_fm,
                                       p.relax_min), p.relax_max);

    const float g_b = vh_max(1.f + p.delta_PiPi * tau_Pi * theta, 0.1f);
    const float tgt_b = -zeta_v * theta * VH_HBARC / g_b;
    const float dec_b = exp(-p.dtau * g_b / (u[0] * tau_Pi));
    const float Pi = tgt_b + (adv[VH_NPI] - tgt_b) * dec_b;
    s_new[(unsigned long)VH_NPI * n + q] = Pi;
    const float g_p = vh_max(1.f + p.delta_pipi * tau_pi * theta, 0.1f);
    const float dec_p = exp(-p.dtau * g_p / (u[0] * tau_pi));
    for (int c = 0; c < VH_NPI; c++) {
        const int m = vh_mu(c), v = vh_nu(c);
        const float sig = (0.5f * (B[m][v] + B[v][m]) - Delta[m][v] * trB / 3.f) * L[m] * L[v];
        const float tgt = (2.f * eta_v * sig * VH_HBARC + p.lambda_piPi * tau_pi * Pi * sig) / g_p;
        s_new[(unsigned long)c * n + q] = tgt + (adv[c] - tgt) * dec_p;
    }
}

// cell c (c0 <= c < c1): cells[c*8 ..] = tau, x, y, eta, u^tau, u^x, u^y,
// tau u^eta; out[c*11 ..] = pi (10, MUSIC's order), Pi.  s_a at frame k - 1,
// s_b at frame k (k = 0: s_b only).
CF_FN void vh_fill_cell(unsigned int c, FO_D const float* cells, FO_D const float* s_a,
                        FO_D const float* s_b, FO_D float* out, GPUViscParams p) {
    FO_D const float* cl = cells + (unsigned long)c * 8;
    const float fx = (cl[1] - p.x_min) / p.dx;
    const float fy = (cl[2] - p.y_min) / p.dy;
    const float fe = (cl[3] - p.eta_min) / p.deta;
    float ft = (cl[0] - p.tau_min) / p.dtau;
    float st[VH_NSTATE], a[VH_NSTATE];
    vh_sample(s_b, fx, fy, fe, p, st);
    if (p.k > 0) {
        const float wt = vh_min(vh_max(ft - (float)(p.k - 1), 0.f), 1.f);
        if (wt < 1.f) {
            vh_sample(s_a, fx, fy, fe, p, a);
            for (int m = 0; m < VH_NSTATE; m++) st[m] = (1.f - wt) * a[m] + wt * st[m];
        }
    }
    const float g[4] = {1.f, -1.f, -1.f, -1.f};
    const float u[4] = {cl[4], cl[5], cl[6], cl[7]};
    float pm[4][4], Dm[4][4], qm[4][4];
    for (int k = 0; k < VH_NPI; k++) {
        pm[vh_mu(k)][vh_nu(k)] = st[k];
        pm[vh_nu(k)][vh_mu(k)] = st[k];
    }
    for (int m = 0; m < 4; m++)
        for (int b = 0; b < 4; b++) Dm[m][b] = (m == b ? 1.f : 0.f) - u[m] * g[b] * u[b];
    float tr = 0.f;
    for (int m = 0; m < 4; m++)
        for (int v = 0; v < 4; v++) {
            float acc = 0.f;
            for (int a2 = 0; a2 < 4; a2++)
                for (int b2 = 0; b2 < 4; b2++) acc += Dm[m][a2] * pm[a2][b2] * Dm[v][b2];
            qm[m][v] = acc;
        }
    for (int m = 0; m < 4; m++) tr += g[m] * qm[m][m];
    FO_D float* o = out + (unsigned long)c * VH_NSTATE;
    for (int k = 0; k < VH_NPI; k++) {
        const int m = vh_mu(k), v = vh_nu(k);
        const float D = (m == v ? g[m] : 0.f) - u[m] * u[v];
        o[k] = p.shear ? qm[m][v] - D * tr / 3.f : 0.f;
    }
    o[VH_NPI] = p.bulk ? st[VH_NPI] : 0.f;
}

#endif  // VISCOUS_KERNELS_H
