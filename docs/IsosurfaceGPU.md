# X-SCAPE's SurfaceFinder on the GPU (`IsosurfaceGPU`)

> **Status:** built and tested (Metal on an M3 Max, CUDA on the GB10), opt-in:
> X-SCAPE's `SurfaceFinder::set_gpu(true)` (`SurfaceFinderParams::gpu`; pyglacier
> `find_freezeout_surface(..., gpu=True)`; glacier-contrib's FNO route
> `run_fno_live.py --surface-gpu`). Without it, the CPU search runs as before.

## What it does

X-SCAPE's `SurfaceFinder::Find_full_hypersurface_4D` finds a constant-temperature
surface in a stored evolution (the FNO route's, a hydro file's): it builds the
temperature at every node of its Cornelius lattice, tests every 4D cube
(`cube_intersects_4D`: crossed unless each of the 8 diagonals has both ends strictly
on one side of T_cut), runs Cornelius in the crossed cubes, and interpolates the fields
at each element's centroid. On the FNO grid (64 × 64 × 32 × 112) that is 13.7M cubes,
about 0.5M crossed.

`IsosurfaceGPU` (`src/gpu/IsosurfaceGPU.h`, `.mm`, `_cuda.cu`; kernels in
`isosurface_kernels.h`) does the middle part on the GPU:

1. `iso_classify`: every cube's crossing test, exactly. The node temperatures are
   stored floats; T_cut is a float too (`Jetscape::real`), and the test compares each
   corner with the floats around T_cut, so the cubes are the double test's.
2. The host lists the crossed cubes in increasing cube index (the CPU's order).
3. `iso_cornelius`: `cf_find_surface_4d<float>` (`cornelius_flat.h`, the same flat
   Cornelius as MUSIC's GPU freeze-out surface) in each listed cube; a corner exactly at
   T_cut enters as the next float on the side the double search sees it on. A cube
   Cornelius cannot do in float (count −1) is done on the CPU by the caller. CUDA
   compacts the elements on the device before copying them back.

The caller (SurfaceFinder) keeps the node table, the interpolation at the centroids
(`GetInterpolated`), `PrepareASurfaceCell` and the cells' order: cube by cube in
(τ, η, x, y), as the CPU search appends them.

The GPU search runs only where the lattice is the stored grid (its nodes the stored
cells, so their temperatures are floats exactly) and every node temperature is finite;
otherwise, and without a GPU build or device, SurfaceFinder says why and searches on
the CPU.

## Agreement

- `cf_find_surface_4d<double>` is X-SCAPE's `JetscapeCornelius::find_surface_4d` bit
  for bit (200,000 random hypercubes, corners on the surface value included), as it is
  MUSIC's `cornelius.cpp`.
- `src/cornelius_flat_unittest.cpp` ("IsosurfaceGPU finds the double search's cubes
  and elements"): on a lattice with 1 % of the nodes exactly at the isovalue (a stress
  case), the same cubes and element counts; the elements that carry flux within
  6e-6 of a lattice step (centroid) and 2e-5 of a face (normal); each cube's sum of
  normals within 2e-5 of a face.
- X-SCAPE `examples/unittests/surface_finder_gpu`: SurfaceFinder with and without
  `set_gpu`, the same cells to float precision.
- 100 FNO events on the M3 Max (MV_s2): the same cell count in every event, the energy
  through the surface within 3e-6 (median), the noise-free Cooper-Frye v2, v3 and pion
  yield of the two surfaces within 1e-8, bulk hadrons within sampling noise.
- GB10 (CUDA, nvcc 13.0, GCC 14.3): the unit tests pass (the stress case: the same 9,329
  cubes, 2 on the CPU, flux elements within 7e-6 of L); 5 FNO jet events, the same cell
  count in each, the energy through the surface within 5e-6.

## Speed

FNO grid, 5 OpenMP threads, per event:

| | SurfaceFinder, CPU | with the GPU search | of which: GPU search / cells on the CPU |
|---|---|---|---|
| M3 Max | 0.37–0.40 s | 0.16–0.17 s | ~55 ms / ~25 ms |
| GB10 | 0.52–0.54 s | 0.24 s | 61–122 ms / 41–52 ms |

On the GB10 one FNO jet job takes 3.60 → 3.33 s per event with it; 4 jobs sharing the GPU
made 1,706 and 1,738 events/h (within the run-to-run noise, the GPU then 77 → 87 % busy).
As for MUSIC's own GPU surface, it shortens a job's events more than it raises the
throughput of a shared GPU.
