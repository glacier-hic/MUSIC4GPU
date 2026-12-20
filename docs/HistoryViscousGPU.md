# X-SCAPE's HistoryViscous on the GPU (`HistoryViscousGPU`)

> **Status:** built and tested with Metal on an M3 Max; CUDA to be checked on the GB10.
> Opt-in: X-SCAPE's `HistoryViscousParams::gpu` (pyglacier
> `fill_viscous_from_history(..., params={"gpu": True})`). Without it, the CPU path runs.

## What it does

A stored hydro history that holds only the energy density and the flow velocity (an FNO
prediction, or MUSIC's evolution written on an output grid) gives freeze-out surfaces
without viscous terms, so iSS applies no δf. X-SCAPE's `HistoryViscous` rebuilds
π<sup>μν</sup> and Π from the history: it integrates MUSIC's relaxation equations through the
stored frames, from π = Π = 0 on the first frame,

    τ_Π D Π   = −ζθ − Π (1 + δ_ΠΠ τ_Π θ)
    τ_π D π   = (2η + λ_πΠ τ_π Π) σ − π (1 + δ_ππ τ_π θ)

with MUSIC's η/s(T), ζ/s(T) (parametrization 3) and relaxation times, and interpolates the
result to the cells of a surface (π projected to each cell's u).

`HistoryViscousGPU` (`src/gpu/HistoryViscousGPU.h`, `.mm`, `_cuda.cu`; kernels in
`viscous_kernels.h`, shared by Metal and CUDA) runs the whole integration on the GPU, in
float. Per stored frame, three kernels:

1. `vh_velocity`: u<sup>μ</sup> (Milne) of the next frame's grid points from their lab velocities.
2. `vh_step`: each grid point of frame k: the state of frame k − 1 advected from the departure
   point (the velocity of frame k − 1), the gradients (numpy.gradient's differences, the
   Christoffel terms of the Milne metric), σ projected transverse and traceless, then Π and π
   relaxed exactly toward their targets over Δτ/u<sup>τ</sup>. Points below `T_cut` (0.10 GeV)
   are not evolved.
3. `vh_fill`: the surface cells whose τ lies between frames k − 1 and k: the state
   interpolated to the cell (trilinear, then linear in τ), π projected to the cell's u.

The history, the EoS table (e, P, T, c<sub>s</sub><sup>2</sup>) and the cells go to the GPU
once; two frames of state and three of u<sup>μ</sup> stay there. Metal encodes all frames in
one serial compute encoder and waits once; CUDA runs them in order on MUSIC's compute stream.

## Checks (M3 Max, Metal)

- Unit test `history_viscous` (X-SCAPE): `GpuMatchesCpu` — a flow with transverse expansion
  and a varying longitudinal offset, GPU against CPU within 1e-4 (rms, relative).
- One Au+Au 0–10 % grid-check event (64 × 64 × 32 grid, MUSIC's own 1.05 M surface cells):
  GPU against CPU 1.2e-6 (π) and 8e-7 (Π) relative rms, the largest difference
  1.4e-4 GeV/fm³; both give the same shear scale against MUSIC's stored π (1.008).
- Time per surface: 0.13 s (MUSIC's cells), 0.08 s (the history's own 0.53 M cells), against
  0.64–0.68 s on the CPU with 5 threads.

Not bit for bit the CPU path: float instead of double, so the GPU and CPU values differ at
float rounding (~1e-6 relative); use one setting for all jobs of a campaign.
