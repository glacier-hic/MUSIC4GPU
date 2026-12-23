# The freeze-out surface on the GPU (`freeze_out_surface_gpu`)

> **Status:** built (Metal and CUDA), opt-in: `freeze_out_surface_gpu 1`
> (like `string_source_gpu`). The default, `freeze_out_surface_gpu 0`, keeps
> the CPU search, bit for bit as before. It shortens a job's events; it does
> not raise the throughput of several jobs sharing one GPU
> ([when to turn it on](#when-to-turn-it-on)).

## Why

Once the hydro steps ran on the GPU and the strings' source was filled there
(`string_source_gpu`), the freeze-out surface became the largest CPU cost of a
3+1D MUSIC event. Measured with `MUSIC_PROFILE=1` on an M3 Max (Au+Au 0-10 %,
`AuAu_JS_tune_AA22_3d.xml`, 87 × 87 × 60 cells, about 1.1M surface cells and
100 checks per event):

| per event | 1 thread | 5 threads |
|---|---|---|
| Cornelius (`freezeout_find`, CPU) | 1.41 s | 1.48 core-s |
| 4D interpolation of the fields at the elements | 0.81 s | 1.44 core-s |
| e of the grid to the host, scan of all cubes | 0.26 s | ~0.3 core-s |
| gather of the crossed cubes' cells (serial) | 0.21 s | 0.21 s |
| **surface in all** | **~3.0 s** | **1.05 s** (3.5 core-s) |
| hydro steps (`AdvanceRK`, mostly waiting for the GPU) | 2.3 s | 1.8 s |

## What runs where

`Evolve::freezeout_check` tries the GPU first (`freezeout_check_gpu`) when the
previous check's step is kept on the GPU (`keep_state`, the gather path) and
the run allows it: one e_fo, `Include_Rhob 0` and `Include_QS 0`, no
vorticity output, `surface_in_memory 1`, not boost invariant,
`MUSIC_FREEZEOUT_GATHER` not 0. Otherwise MUSIC says why once and uses the CPU.

`FreezeoutGPU::find` (`gpu/FreezeoutGPU.mm`, `gpu/FreezeoutGPU_cuda.cu`) runs
three kernels whose bodies are shared (`gpu/freezeout_kernels.h`):

1. **`fo_classify`**, one thread per cube in the CPU's order (eta slice, ix,
   iy): non-finite e at a corner (skipped with the CPU's warning), crossed,
   crossed at the transverse edge (`reRunHydro`, as the CPU), not crossed. The
   CPU's test `(e - e_fo)(e' - e_fo) > 0` is on floats as doubles; the GPU
   compares the floats with the two floats next to e_fo (`eps_below`,
   `eps_above`), so the crossed cubes are exactly the CPU's.
2. The host lists the crossed cubes (a few %; the order is the CPU's).
   **`fo_cornelius`**, one thread per crossed cube: Cornelius in float
   (`gpu/cornelius_flat.h`). A corner equal to the float e_fo is moved one
   float to the side the double test sees it on. Each cube's element count;
   -1 where cornelius.cpp would stop or a table would overflow (then the CPU
   does this check, with a message).
3. The host's prefix sum gives each cube's first cell. **`fo_write`**: the
   elements' `SurfaceCell`s, interpolated linearly in 4D from the kept step
   and `snap_curr` as the CPU does, W^{mu nu} regulated as
   `Evolve::regulate_Wmunu`; without charges T, mu and P at e_fo are the same
   for every cell (the host's EoS).

The kept step is a GPU copy (`alloc_state`; on Metal now an `MTLBuffer`, so a
kernel can read it). After a GPU check e is not on the host; a later CPU check
copies the kept step first (`FreezeoutSteps::last_e_on_host`).

### `cornelius_flat.h`

Cornelius' 4D path (squares → lines → polygons → polyhedra) without classes,
pointers or heap, templated on the floating-point type; one source for C++,
CUDA and the Metal Shading Language. In double it is cornelius.cpp operation
for operation, including its quirks (a loop restarts at index 1 after an
addition; `lines_equal` stops early). Two changes apply in float only:

- a cut next to a corner on e_fo sits 1e-6 (not 1e-9) of a side from it,
  since 1 - 1e-9 is 1 in float;
- an element of volume exactly 0 (the surface touches a corner; in double its
  normal is ~1e-21) gets the mean of its corners as centroid instead of 0/0.

`src/cornelius_flat_unittest.cpp` (doctest, `-Dunittest=ON`) checks the double
version against cornelius.cpp bit for bit on 200,000 hypercubes (uniform,
smooth, corners on e_fo, float-stored values; 36k with several elements), and
the float version against it: the same element counts everywhere, centroids
within 4e-6 fm (5e-4 fm with corners on e_fo), normals within 1.2e-5 of
DX DY DETA, sums of the normals within 7e-6.

## The CPU search (phase 1)

Without the vorticity output, `interpolate_freezeout_cube` replaces the 16
`Cell_small` corners and `four_dimension_linear_interpolation`, whose every
product and sum made a temporary and a `sqrt` for u^0. Field by field, the same
products and sums in the same order, u^0 once at the end: the same values
(hadron files bit-identical), 2-12 % less time in `freezeout_find` (the reads
of the corner cells, not the arithmetic, dominate).

## Checking it

`MUSIC_FREEZEOUT_GPU_CHECK=1` runs the CPU's search over all cubes after every
GPU check, on the same two steps, and prints at the end of each run: the cell
counts, the sums of d^3sigma_mu, u.d^3sigma and the energy through the surface
(T^{tau mu} d^3sigma_mu with pi^{mu nu}), and the largest differences of
x^mu, d^3sigma_mu, u^mu, pi and Pi.

## Measured (M3 Max, Metal, 2026-12-19)

Au+Au 0-10 %, `AuAu_JS_tune_AA22_3d.xml` (87 × 87 × 60, `string_source_gpu 1`),
X-SCAPE `run_prod_jet_single.py`, per event:

| | surface, CPU | surface, GPU | event, CPU surface | event, GPU surface |
|---|---|---|---|---|
| 1 thread | 3.1 s | 0.24 s | 8.8 s | 5.2 s |
| 5 threads | 1.05 s | 0.24 s | 4.5 s | 3.4 s |
| 12 threads | 0.74 s | 0.24 s | 3.9 s | 3.2 s |

**GB10 (CUDA, nvcc 13.0, GCC 14.3)**, the same runs, 3 events: the surface
0.20 s per event (1.9 ms per check, at 1 and 5 threads) instead of 1.16 s
with the CPU search at 5 threads; the event 5.2 -> 4.3 s at 5 threads. Every
check with the CPU's cell count, the energy through the surface within 1.9e-7;
the GPU's hadron files identical at 1 and 5 threads (deterministic);
`freeze_out_surface_gpu 0` identical to the code before. The unit test passes
with GCC (the double version bit for bit).

### The host's share of a check (2026-12-22)

On a discrete GPU the search's kernels are a small part of its time: on an RTX 3090
(Threadripper 3960X; two-stage 0–10 % Au+Au job, 1 background and 10 jet legs)
`advance.freezeout_surface_gpu` took 4.6 s of which the kernels 0.57 s. Most of the rest was
host work around the surface vector: `MUSIC::run_hydro` made a new `Evolve` for every run, so
every leg grew a new `std::vector<SurfaceCell>` to the surface's size again (~140 MB), with
its copies and the page faults of about twice that size: 0.28 s per leg there. The flags of
all cubes were also walked one by one (0.05 s per leg).

Now the new `Evolve` takes over the last run's surface storage, emptied
(`MUSIC::new_evolve`), and the flags are skipped eight at a time where they are zero. Both
give the same surface, cell for cell. The CPU search fills the same vector, so it is spared
the same growth (not timed). On the GB10 (same job, everything else on the GPU as well): the search 4.05 → 2.90 s
per job, 0.37 → 0.26 s per leg, the hydro part of a jet event 2.11 → 1.96 s. The background's
first run still grows its vector once.

Still on the host per leg: the pinned staging buffers of the GPU grid are allocated and freed
in every run (about 0.1 s per leg on the RTX 3090), and `resize` zeroes the new cells before
the copy from the device overwrites them.

### When to turn it on

**GB10, one job alone** (pTHat 30-40, MATTER + LBT, 10 iSS samples, 5
threads, `string_source_gpu 1`, events 2-8 of 8): 4.88 s per event with the
CPU surface, 4.00 s with the GPU surface (the surface 1.06 -> 0.20 s).

**GB10, 4 jobs side by side** (5 threads each, 8 events per job, two sets
each, in alternating order): 1,323 and 1,290 events/h with the CPU surface,
1,206 and 1,337 with the GPU surface, the GPU 84-92 % busy in steady state.
The difference is within the run-to-run drift: with several jobs per GPU the
GPU is the shared resource, and a job's CPU surface overlaps with the other
jobs' GPU work.

So, like the strings' source:

- **Several jobs sharing one GPU, CPU cores to spare:** keep the CPU (the
  default), or measure.
- **One job per GPU, few or slow CPU cores, a Mac, single-event tests:** turn
  it on (`freeze_out_surface_gpu 1`).

The GPU search on the M3 Max is ~1.8 ms per check (three kernels and two round trips), ~100
checks per event; the surface leaves the CPU cores free.

**Validation, 100 events** (`--bulk-only`, seed 7, 10 iSS samples per event;
GPU with `MUSIC_FREEZEOUT_GPU_CHECK=1`, then `freeze_out_surface_gpu 0`):

- 10,150 checks, every one with the CPU's cell count; 111,195,434 cells; no
  non-finite cell; no check left to the CPU. Per event: sums of d^3sigma_mu
  within 1.3e-7 (of sum |d^3sigma_mu|), u.d^3sigma within 2.0e-7, the energy
  through the surface (T^{tau mu} d^3sigma_mu) within 2.3e-7. Largest single
  differences: x^mu 9e-5 fm, d^3sigma_mu 1.4e-6, u^mu 1.0e-5, pi and Pi
  2.1e-5 GeV/fm^3.
- The surface cells per event (`units/n_cells`, with the first step's equal-tau
  cells) are the CPU's in all 100 events.
- Bulk hadrons, GPU minus CPU in units of the statistical error (over events):
  dN/dy (|y| < 0.5) of pi+ 0.02, pi- 0.16, K+ 0.16, K- 0.14, p 0.15, pbar 0.61;
  dNch/deta 0.09; <pT> pi 0.22, K 0.08, p 0.93; pi+ spectrum 0.2-3 GeV, five
  bins, at most 0.75; v2{2} 0.35, v3{2} 1.00 (charged, |eta| < 1, 0.2 < pT < 3
  GeV). The hydro is the same; the samples differ because iSS's draws follow
  the cells' values.
- `freeze_out_surface_gpu 0`: the hadron files are the CPU's bit for bit.
