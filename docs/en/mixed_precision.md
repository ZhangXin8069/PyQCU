# Mixed precision

PyQCU has three distinct mixed-precision routes.  A measurement must name the
route it used.

## 1. Standalone mixed-precision Clover BiCGStab (G40)

This is a **Clover BiCGStab** solver, independent of multigrid: the Krylov
vectors and recurrence run in complex64 on a sloppy operator mirror, while the
solution and the periodic true residual stay complex128; reliable-update
intervals refresh the true residual and restart the sloppy recurrence.  The
same standalone solver exists on all three backends (CUDA, Torch, KUPL).

### Torch root `pyqcu.mrhs` call (complete example)

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.1, 1.160920226
device = torch.device("cpu")
dtype = torch.complex128
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(b)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=1, dof=(12,), min_size=2, mixed_precision=True,
    t_boundary=-1, seed=7,
)
solver.init()
solver.run()
rows = solver.last_report["sources"]
solver.end()
residual = torch.zeros_like(b)
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=[residual],
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
relative = math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - b)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(b))
assert rows and rows[0]["stop_reason"] == "converged"
assert relative < 1e-5, relative
```

### Native KUPL / CUDA direct call (complete example)

The native backends run the same standalone `applyCloverBistabCgQcu` solver;
root `pyqcu.mrhs(mixed_precision=True, levels=1, ...)` enables the matching
native switch internally (`KUPL_CLOVER_MIXED=1` for KUPL,
`PYQCU_CLOVER_BISTABCG_MIXED=1` for CUDA).  This block is complete for KUPL;
switch `backend`/device for CUDA as in {doc}`usage`:

```python
# docs-skip: requires the native KUPL/CUDA library (and device for cuda)
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.1, 1.160920226
backend = "kupl"                 # "cuda" for CUDA/DCU
device = torch.device("cpu")
dtype = torch.complex128
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(b)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend=backend,
    mass=mass, csw=csw, atol=1e-8, max_iter=2000,
    levels=1, dof=(12,), mixed_precision=True, t_boundary=-1, seed=7,
)
solver.init()
solver.run()
solver.end()
residual = torch.zeros_like(b)
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=[residual],
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend=backend,
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
relative = math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - b)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(b))
assert relative < 1e-4, relative
```

Both native libraries support multi-rank MPI for this standalone G40 solver. CUDA multi-rank mixed precision requires local lattice extents of at least 4; smaller local shapes are rejected fail-closed in root `pyqcu.mrhs`.
The solution is expanded internally and its residual is verified with a
final-precision operator.  `KUPL_CLOVER_MIXED_DELTA` tunes the reliable-update
threshold (default 0.1).

Measured examples: KUPL L24 c128 31.795 s vs 42.080 s full c128 (1.32×, 31 vs
31 iterations); CUDA L24 c128 1.34× (native iterations increase: 914 full vs
1094 mixed, so do not claim iteration parity); AC9R CUDA 4-rank L8×16 c128
full 25 it / 1.979e-9 vs mixed 32 c64 it / 1.588e-9, solution difference
6.795e-9 (PASS, job 75876799).  On very small lattices the fixed c64 mirror
setup dominates (8³×16 CUDA mixed was slower than full); use L24 for
performance claims and small lattices only for correctness.

### Do not confuse this with Legacy-MG mixed hierarchy (I31 correction)

`LatticeCloverMultigrid::run_mixed()` / `mg_mixed_hierarchy` is a **Legacy-MG
mixed-hierarchy solver** (c128 fine + c64 coarse/fine64, BiCGStab outer), not
Clover BiCGStab.  Its historical config name `bicg_c128_mixed_mg` was a severe
test bug (I31); it must never be labelled or compared as mixed-precision
BiCGStab.

## 2. Two-stage refinement

A complete complex64 solve, an upcast solution, and a complex128 correction
warm-started from it:

1. solve `D x0 = b` in complex64 to a stage tolerance near the c64 floor;
2. set `x = cast(x0, complex128)`;
3. solve the complex128 correction to the production tolerance.

The c64 stage is only a preconditioner; the final c128 solve and its
independently recomputed residual are authoritative.  The stage tolerance
optimum is `1e-3`–`1e-4`; chasing the c64 floor deeper is wasted work.

## 3. Per-level mixed hierarchy (multigrid)

This is a **multigrid** option, not BiCGStab: a complex128 outer solve whose
coarse levels run in complex64 (QUDA `cuda_prec`/`sloppy` composition).  KUPL
supports a two-level complex128-fine/complex64-coarse Legacy hierarchy; Torch
exposes `LegacyCyclePreconditioner` and `MixedPrecisionVCycle`.  The outer
operator and every reported residual stay complex128.

## Acceptance

* The final residual is always `||D x - b|| / ||b||` recomputed with the
  final-precision operator.
* c64 results must not be compared with c128 iteration counts; the c64 floor
  stops the stage early by design.
* State the route (standalone mixed BiCGStab / two-stage / per-level MG),
  outer precision, coarse/fine precisions, hierarchy depth if any, and the
  wall-clock sample policy.  A single sample is not a speed-up.
