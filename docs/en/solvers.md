# Solvers

PyQCU's production API is the root shortcut layer (`pyqcu.mrhs`,
`pyqcu.matvec`, `pyqcu.laplace_matvec`, `pyqcu.laplace_eigen`,
`pyqcu.stout_smear`).  The lower-level selectors remain available for custom
linear-operator protocols.

| Task | Unified public call | Runs |
|---|---|---|
| Standalone Clover BiCGStab / CG | root `pyqcu.mrhs(solver="bicgstab", levels=1, ...)` or `pyqcu.solver.Krylov(...)` | shared setup over rank-local fields |
| Real Legacy multigrid (level >= 2) | root `pyqcu.mrhs(solver="multigrid", levels=2, ...)` (Torch/KUPL/CUDA) or native checkout driver | FGMRES(10) + MR-smoothed V-cycle |
| Multiple right-hand sides | root `pyqcu.mrhs(mrhs_batch=..., ...)` | one setup shared across the source list; CUDA `batch>1` reuses one persistent `QcuSession`/native `LatticeCloverMultigrid`, and for c128 two-level mixed hierarchies runs fused multi-RHS kernels via `applyCloverMultigridMultiRhsQcu` (fused fine Wilson/Clover/fine64-MR/FGMRES/vector kernels, batched Wilson halo send/recv, compact block-diagonal Clover and a batched guarded coarse BiCGStab with batched dots/vector/dslash/halo), with standalone c128 Clover BiCGStab on `applyCloverBistabCgMultiRhsQcu` (compact Clover, halo-overlap batch kernels/send-recv); Torch `batch>1` runs batched Torch operator/Krylov primitives (full/parity, BiCGStab/FGMRES, `mixed_bistabcg_batch`; `native_multi_rhs_kernel=False`); KUPL configurations use native fused `applyCloverBistabCgMultiRhsQcu` / `applyCloverMultigridMultiRhsQcu` (multi-rank, same- or mixed-precision two-level FGMRES/MR with optional fine64; `native_multi_rhs_kernel=True`), with per-source fallback otherwise; per-source iteration count and full-operator residual are reported |
| Torch mixed-precision BiCGStab | root `pyqcu.mrhs(solver="bicgstab", mixed_precision=True, levels=1, ...)` | standalone G40 c64 recurrence + c128 true residual |
| Lowest eigenvalues | root `pyqcu.laplace_eigen(backend="torch"|"kupl"|"cuda", ...)` | multi-batch 3D Laplacian Lanczos |

For production selection of the dtype-matched Clover BiCGStab (mixed for
c128, full for c64) or Legacy multigrid configuration together with
process-grid, CUDA launch block size and
KUPL thread count, use the source-checkout autotuner
`python -m pyqcu.tools.solver_tune`; see {doc}`production` for its CLI,
timeout/min-wall pruning and profile/record CSV contract.  The manual calls
below show how each solver is invoked for a fixed configuration.

Legacy multigrid is the production hierarchy (level >= 2).  The standalone
native Clover BiCGStab (`applyCloverBistabCgQcu`) is an independent solver and
must not be confused with the Legacy-MG mixed hierarchy
(`LatticeCloverMultigrid::run_mixed()`).  Native mixed-precision standalone
BiCGStab is selected with `KUPL_CLOVER_MIXED=1` or
`PYQCU_CLOVER_BISTABCG_MIXED=1` before the `Krylov` call; see
{doc}`mixed_precision`.

For native KUPL/CUDA operators the `operator` argument to `Krylov` is
`KuplLinearOperator` or `CudaLinearOperator` over a `QcuRuntime`; for Torch it
is `pyqcu.torch.dslash.TorchLinearOperator(operator, mode="full")`.  All
backends return the same `SolveResult` envelope (`converged`,
`krylov_iterations`, residual fields, timings).

## Torch fine-level solve with root `pyqcu.mrhs`

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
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
    levels=1, dof=(12,), min_size=2, t_boundary=-1, seed=7,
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
    matvec_batch=1, backend="torch",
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

The preallocated output list is filled in place; the printed/asserted number
is the independently recomputed root `pyqcu.matvec` residual `||D x - b||/||b||`.

## Three-backend operator via root `pyqcu.matvec`

```python
import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
out = [torch.zeros_like(b)]
facade = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=out,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=0.1, csw=1.160920226, t_boundary=-1,
)
facade.init()
facade.run()
facade.end()
image = out[0]
assert tuple(image.shape) == tuple(b.shape)
assert pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(image) > 0.0
assert facade.last_report["backend"] == "torch"
```

## Torch mixed-precision BiCGStab through root `pyqcu.mrhs`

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

`mixed_precision=True` selects the standalone G40 Clover BiCGStab (c64
sloppy recurrence + c128 solution/reliable true residual).  On native KUPL/CUDA
the same root option activates `KUPL_CLOVER_MIXED=1` /
`PYQCU_CLOVER_BISTABCG_MIXED=1`; all three backends support multi-rank MPI.

## Native standalone solve (KUPL / CUDA)

The root facade with `backend="kupl"` or `backend="cuda"` and `levels=1` wraps
the complete native call sequence (`QcuRuntime.from_lattice` → `make_clover` →
`KuplLinearOperator` / `CudaLinearOperator` → `Krylov`):

```python
# docs-skip: requires the native KUPL/CUDA library (and a device for cuda)
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.1, 1.160920226
backend = "kupl"                 # "cuda" for CUDA/DCU
device = torch.device("cpu")     # "cuda:0" or rank device for CUDA/DCU
dtype = torch.complex64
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
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=1, dof=(12,), t_boundary=-1, seed=7,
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

For CUDA use `backend="cuda"` and one device per MPI rank.  The facade
expands the compact parity solution and reports the full-lattice residual.
Mixed precision uses `mixed_precision=True`; do not confuse the standalone
G40 route with Legacy-MG `run_mixed()`.

## Real Legacy multigrid via root `pyqcu.mrhs` (level >= 2)

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
src = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(src)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[src],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=2, dof=(12, 4), mg_grid=(2, 2, 2, 2), min_size=2,
    support_parity=True, outer="fgmres", mu_pre=0, mu_post=20,
    t_boundary=-1, seed=11,
)
solver.init()
solver.run()
solver.end()
residual = torch.zeros_like(src)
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
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - src)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(src))
assert relative < 1e-4, relative
```

The root facade exposes `levels`, `dof`, `mg_grid`, `min_size`,
`support_parity`, `outer` (`bicgstab`/`ca-gcr`/`fgmres`), `mu_pre`/`mu_post`,
`coarse_assets`/`coarse_cache`, `restart`, `seed` and `t_boundary`.  Torch
FGMRES(10) defaults to `mu_pre=0, mu_post=20` with native-style MR smoothing
and supports parity cached 33-tensor assets.  Native level-2 Legacy multigrid
construction is in {doc}`true_mg` and [`guide/native_mg.py`](guide/native_mg.py).

## Eigenvalues via root `pyqcu.laplace_eigen`

```python
import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

device = torch.device("cpu")
lat4 = (4, 4, 4, 4)
lat3 = (4, 4, 4)
gauge4 = torch.zeros((3, 3, 4, *lat4), dtype=torch.complex64, device=device)
lattice.generate_gauge_field(gauge4, sigma=0.1, seed=7, verbose=False)
gauge3 = pyqcu.get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t(
    gauge4, 0)
outputs = [torch.zeros((1, 3, *lat3), dtype=torch.complex64, device=device)]
solver = pyqcu.laplace_eigen().give(
    local_laplace_eigen_out_list_in_ECxyz=outputs,
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=(1, 1, 1),
    laplace_eigen_batch=1, backend="torch",
    n_conv=1, ncv=64, tol=1e-5, atol=1e-5, max_iter=300, seed=7,
)
solver.init()
solver.run()
solver.end()
report = solver.last_report
assert tuple(outputs[0].shape) == (1, 3, *lat3)
assert report["backend"] == "torch" and report["batches"][0]["converged"]
assert report["batches"][0]["true_residuals"][0] < 1e-4
```

The facade solves one or more batches with global MPI reductions, explicit
deflation and an independent true residual.  `spectrum` accepts
`lowest`/`highest` (`SM`/`LM` aliases); `LI`/`SI` are rejected for the real
Laplacian spectrum.

## Choosing tolerances

* The recurrence tolerance is not the reported answer: always report the
  independently recomputed true residual.
* For complex64 the representable floor is about `max(atol, 2048*eps32)`
  (`2.44e-4`).  Production tolerances use complex128 (`1e-8` or tighter).
* State final precision, operator, source, residual scope and hierarchy depth
  together; a `SCHUR` residual and a full-lattice residual are different
  numbers.
