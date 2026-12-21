# User API usage

This page is the concise reference for the public Python API: unified solver
calls, file I/O and conversions, and multi-rank execution.  Complete production
drivers with CLI options are in {doc}`production`.

## 1. Unified solver invocation

All three execution layers expose the same public selectors:

| Task | Public call |
|---|---|
| Standalone Clover BiCGStab / CG | root facade `pyqcu.mrhs(solver="bicgstab", levels=1, backend="torch"|"kupl"|"cuda", ...)` or `pyqcu.solver.Krylov(...)` |
| Real Legacy multigrid (level >= 2) | root facade `pyqcu.mrhs(solver="multigrid", levels=2, backend="torch"|"cuda", outer="fgmres", ...)` or `pyqcu.solver.Multigrid(...)` |
| Multiple right-hand sides | root facade `pyqcu.mrhs(mrhs_batch=..., ...)` or `pyqcu.solver.solve_mrhs_shared(...)` |
| Torch mixed-precision BiCGStab | root facade `pyqcu.mrhs(solver="bicgstab", mixed_precision=True, levels=1, ...)` |

The root four-stage facades (`give -> init -> run -> end`) wrap the
unified lower-level selectors (`Krylov`, `Multigrid`, `solve_mrhs_shared`).
Inputs and outputs are caller-owned tensors held by reference; `*_batch` counts
must divide the current list length, and `PYQCU_PROCESS_GRID` is pinned and
validated at init.

### Torch fine-level solve through root `pyqcu.mrhs`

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

The finished solution is written in place into the preallocated output
list; a root `pyqcu.matvec` call independently recomputes the residual.

### Native KUPL / CUDA standalone solve

The same root facade with `backend="kupl"` or `backend="cuda"` and
`levels=1` runs the native standalone Clover BiCGStab on rank-local parity
layout internally and writes the expanded full-lattice solution to the
caller's output tensor.  For native mixed precision pass
`mixed_precision=True` (or set the native environment flag):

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

Standalone mixed-precision Clover BiCGStab is selected with
`mixed_precision=True` on the root facade (native backends set the same
`KUPL_CLOVER_MIXED` / `PYQCU_CLOVER_BISTABCG_MIXED` env switches internally;
see {doc}`mixed_precision`).  Real native level-2 Legacy multigrid setup uses
{doc}`true_mg` and {doc}`production`.

## 2. Data and input/output

Canonical HDF5 dataset `data` layouts (four spacetime axes last):

| Object | Shape | Dtype |
|---|---|---|
| Gauge | `[3, 3, 4, X, Y, Z, T]` | complex64 / complex128 |
| Source / solution | `[4, 3, X, Y, Z, T]` | same as solve |
| Batch source / solution | `[B, 4, 3, X, Y, Z, T]` | same as solve |
| Laplace eigenvector | `[3, X, Y, Z]` | complex64 / complex128 |

A complete read/write/convert example using root production helpers:

```python
import tempfile
from pathlib import Path

import numpy as np
import pyqcu

lat = (4, 4, 4, 8)
rng = np.random.default_rng(13)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    pyqcu.save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT(
        gauge, directory / "gauge.h5")
    pyqcu.save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC(
        gauge, directory / "gauge.lime", csw=1.160920226,
        reference_mass=-0.277)
    pyqcu.save_whole_gauge_in_CCDXYZT_to_npy_gauge_in_CCDXYZT(
        gauge, directory / "gauge.npy")
    pyqcu.save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT(
        source, directory / "source.h5")
    gauge_h5 = pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
        directory / "gauge.h5")
    gauge_lime = pyqcu.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
        directory / "gauge.lime")
    gauge_npy = pyqcu.get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT(
        directory / "gauge.npy")
    source_h5 = pyqcu.get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT(
        directory / "source.h5")
    assert np.array_equal(gauge_h5, gauge)
    assert np.allclose(gauge_lime, gauge)
    assert np.array_equal(gauge_npy, gauge)
    assert np.array_equal(source_h5, source)
```

The root helpers also read LIME gauge fields, eigen lists and
perambulator/propagator datasets; lower-level `pyqcu.tools` converters remain
available for custom layouts.  Conversion details and the CLI are in
{doc}`conversion`.

The native parity layout splits a full field into `[2, ..., X, Y, Z, T/2]`;
use root `get_parity_split_*_from_*` / `get_*_from_parity_split_*` helpers rather
than reshaping arrays by hand; a solve and its residual must use the same
boundary phase.

## 3. Multi-rank execution (MPI domain decomposition)

* One Python process == one MPI rank; for `cuda-qcu` one rank == one device.
* Set the process grid with `--grid` in the production drivers or
  `PYQCU_PROCESS_GRID=Gx,Gy,Gz,Gt` before importing PyQCU.
* `grid` product equals the MPI world size and divides the global lattice;
  every local extent must be even.
* Read/build global fields on rank 0 and scatter slabs with
  `tools.whole_xyzt2local_xyzt`; gather with `tools.local_xyzt2whole_xyzt`.
  HDF5 MPI-IO slabs use `tools.hdf5oooxyzt2gridoooxyzt` /
  `tools.gridoooxyzt2hdf5oooxyzt`.
* `tools.norm` and `tools.vdot` are MPI-global reductions.

Complete multi-rank root-helper example (runs as a single process too;
under `mpirun -np 4` it uses grid `2 2 1 1`):

```python
import numpy as np
from mpi4py import MPI
import pyqcu

comm = MPI.COMM_WORLD
size = comm.Get_size()
lat = (4, 4, 4, 8)
grid = (2, 2, 1, 1) if size == 4 else (1, 1, 1, 1)
rng = np.random.default_rng(31)
whole = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
local_shape = pyqcu.get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size(
    lat, grid)
local = pyqcu.get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT(
    whole, whole_lat_size=lat, grid_size=grid, comm=comm)
assert tuple(local.shape) == (3, 3, 4, *local_shape)
gathered = pyqcu.get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt(
    local, whole_lat_size=lat, grid_size=grid, comm=comm, root=0)
if comm.Get_rank() == 0:
    assert np.array_equal(gathered, whole)
fermion = (rng.normal(size=(4, 3, *lat))
           + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
local_fermion = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
    fermion, whole_lat_size=lat, grid_size=grid, comm=comm)
assert tuple(local_fermion.shape) == (4, 3, *local_shape)
gathered_fermion = pyqcu.get_whole_fermion_in_SCXYZT_from_local_fermion_in_SCxyzt(
    local_fermion, whole_lat_size=lat, grid_size=grid, comm=comm, root=0)
if comm.Get_rank() == 0:
    assert np.array_equal(gathered_fermion, fermion)
```

Launch multi-rank native solves with the complete production driver:

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c128 --gauge gauge.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-8 --source point --output solution.h5 --report report.json

mpirun -np 4 python docs/en/guide/production.py \
  --kernel cuda-qcu --device cuda:$SLURM_LOCALID --dtype c128 \
  --gauge gauge.h5 --lat 24 24 24 64 --grid 1 1 1 4 \
  --mass -0.277 --csw 1.160920226 --tol 1e-8 \
  --solver mg --levels 2 --mg-grid 4 4 4 4 --dof 12 4 \
  --source point --output solution.h5 --report report.json
```

Use `srun --mpi=pmix` when launching with Slurm `srun`; plain `srun` on some
sites starts independent singleton MPI processes.

## 4. Multiple right-hand sides (MRHS)

Root `pyqcu.mrhs` shares one setup across a source batch and supports
replacing the input/output list attributes between runs.  Root
`pyqcu.mrhs` defaults `mrhs_batch` to `4` on all backends; `mrhs_batch=1`
uses one independent runtime transaction per
source (`mode="single_source_fallback"`,
`batch_grouping="independent_single_source_transactions"`), while
`mrhs_batch>1` opens one persistent `QcuSession` per group
(`mode="mrhs_shared_setup"`, `batch_grouping="shared_qcu_session_per_group"`).
On CUDA the group also initializes one persistent native
`LatticeCloverMultigrid` object through
`applyCloverMultigridPreconditionerInitQcu` and releases it with
`applyCloverMultigridPreconditionerEndQcu`.  For c128 two-level mixed
hierarchies (`PYQCU_MG_COARSE_C64=1`, optional `PYQCU_MG_FINE64=1`) the group
runs the fused multi-RHS entry `applyCloverMultigridMultiRhsQcu`: fused batch
Wilson/Clover/fine64-MR/FGMRES/vector kernels process a native tile of RHS
columns in one launch (default tile 4, `PYQCU_MRHS_TILE`), together with
batched Wilson halo send/recv kernels, compact block-diagonal Clover matrices,
and a batched guarded coarse BiCGStab (batched dots/vector updates and
wide-stencil dslash plus one batched coarse halo exchange per direction).
`last_report` records `native_multi_rhs_kernel=True`,
`batch_kernel_granularity="fused_multi_rhs_kernel"`, `native_multi_rhs_scope`
and `native_rhs_tile`.  KUPL two-level FGMRES/MR configurations (single- or multi-rank, same
precision or c128/c64 mixed coarse with optional fine64) also use the native
fused entries `applyCloverMultigridPreconditionerInitQcu` /
`applyCloverMultigridMultiRhsQcu` /
`applyCloverMultigridPreconditionerEndQcu` (`native_multi_rhs_kernel=True`);
non-FGMRES/MR, fine64 without mixed coarse, experimental flags and other
unsupported configurations (or `PYQCU_MRHS_FUSED=0`) keep the persistent
per-source group path (CUDA `applyCloverMultigridGroupSolveQcu`, KUPL
`applyCloverMultigridQcu`, single-RHS; `native_multi_rhs_kernel=False`).
Torch `batch>1` uses batched Torch operator/Krylov primitives (full/parity
Legacy-MG BiCGStab/FGMRES and mixed-precision `mixed_bistabcg_batch`;
`fused_multi_rhs_kernel=True`, `native_multi_rhs_kernel=False`,
`batch_kernel_granularity="batched_torch_operator_krylov"`).  Standalone c128
Clover BiCGStab (`solver="bicgstab"`, `levels=1`) with `batch>1` uses
`applyCloverBistabCgMultiRhsQcu` on CUDA and KUPL
(CUDA scope prefix `standalone_clover_bicgstab_evenpc_fused_`; KUPL
`kupl_standalone_clover_bicgstab_fused_`), with the same persistent
per-source fallback for mixed/unsupported configurations.
Native MG per-source
`last_report` rows carry `iterations`, `relative_residual` (preferring the
native full-operator residual gate parsed from the log,
`residual_source="native_full_residual_gate"`; only outer modes without a
logged full residual fall back to the independent `applyCloverDiracQcu`
residual, `residual_source="independent_applyCloverDiracQcu"`),
`native_full_relative_residual` and `preconditioner_gate_events`;
`m.tune_solver(source)` sweeps outer/mu_pre/mu_post on the active hierarchy.
This complete example solves two right-hand sides and verifies both residuals
with root `pyqcu.matvec`:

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
inputs = [torch.randn((4, 3, *lat), dtype=dtype, device=device)
          for _ in range(2)]
outputs = [torch.zeros_like(item) for item in inputs]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=outputs,
    local_fermion_in_list_in_SCxyzt=inputs,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=2, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=1, dof=(12,), min_size=2, t_boundary=-1, seed=42,
)
solver.init()
returned = solver.run()
assert returned is outputs
assert solver.last_report["mode"] == "mrhs_shared_setup"
assert solver.last_report["batch_count"] == 1
solver.end()
residuals = [torch.zeros_like(item) for item in inputs]
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=residuals,
    local_fermion_in_list_in_SCxyzt=outputs,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=2, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
for residual, source in zip(residuals, inputs):
    relative = math.sqrt(
        pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - source)
        / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(source))
    assert relative < 1e-4, relative
```

Native `levels=1` standalone MRHS and real native `levels >= 2` Legacy
multigrid MRHS (`pyqcu.mrhs`: CUDA 2-4 levels and multi-rank, KUPL 2 levels) are
supported by root `pyqcu.mrhs`.  Batch HDF5 output and optional
`--compare-sequential` timing remain in the complete checkout program
[`guide/mrhs.py`](guide/mrhs.py).

## 5. Complete direct-call guides

* [`guide/production.py`](guide/production.py) — native/ Torch production
  solve CLI with HDF5/LIME I/O, stout smearing, level-2 MG and multi-rank.
* [`guide/mrhs.py`](guide/mrhs.py) — shared-setup MRHS production CLI.
* [`guide/native_mg.py`](guide/native_mg.py) — minimal complete native level-2
  Legacy multigrid program.
