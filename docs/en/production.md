# Production guide: native QCU, real multigrid and MRHS

Production PyQCU runs centre on four subjects:

| Subject | Main path | Implementation |
|---|---|---|
| `cuda-qcu` | GPU/DCU one process per rank/device | C++ CUDA/DCU library through the Cython bridge |
| `kupl-qcu` | CPU x86_64 / aarch64 | independent C++17 MPI+OpenMP library |
| Real multigrid | Legacy hierarchy, **level >= 2** | native C++ null-vector + 33-stencil Galerkin hierarchy |
| MRHS | shared setup over `B` right-hand sides | `pyqcu.mrhs` / `pyqcu.solver.solve_mrhs_shared` |

`torch-qcu` remains the reference/prototyping kernel and is useful on CPU,
NVIDIA GPU, Ascend NPU and small correctness checks.  When the native KUPL or
CUDA library is available it is the primary production backend.

All examples on this page use the public root shortcuts:

* `pyqcu.mrhs` / `pyqcu.dirac_mrhs` — four-stage shared-setup solve facade
  (`give -> init -> run -> end`);
* `pyqcu.matvec` / `pyqcu.dirac_matvec` — three-backend full Wilson-Clover
  dslash;
* `pyqcu.laplace_matvec`, `pyqcu.laplace_eigen`, `pyqcu.stout_smear` —
  three-backend Laplacian, eigenpair and stout-smearing facades;
* `pyqcu.solver.Krylov`, `pyqcu.solver.Multigrid` and
  `pyqcu.solver.solve_mrhs_shared` remain available as lower-level wrappers for
  custom linear-operator protocols.

The standalone native Clover BiCGStab (`applyCloverBistabCgQcu`) is **not**
multigrid: it solves one right-hand side with one operator setup.  The real
multigrid path is the Legacy hierarchy below, and mixed-precision Legacy MG
(`run_mixed`) must never be labelled standalone mixed BiCGStab.

## Complete production programs

Three complete, copy-paste runnable drivers ship with these docs:

* [`guide/production.py`](guide/production.py) — single right-hand side:
  reads HDF5/LIME/NPY gauge, optional stout smearing, point/wall/random/file
  source, standalone or real level-2 multigrid solve, independent residual,
  HDF5 solution + JSON report.
* [`guide/mrhs.py`](guide/mrhs.py) — `B` right-hand sides sharing one setup,
  per-RHS independent residual, batch HDF5 output `[B, 4, 3, X, Y, Z, T]`.
* [`guide/native_mg.py`](guide/native_mg.py) — minimal complete native level-2
  Legacy multigrid construction on KUPL or CUDA.
* [`guide/root_facades.py`](guide/root_facades.py) — all five root shortcuts and
  root helper I/O in one executable example.

Run `--help` on any script for every option.  Typical commands:

```bash
# 4 MPI ranks, native CPU KUPL standalone Clover BiCGStab
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c128 --mass -0.277 --csw 1.160920226 \
  --tol 1e-8 --gauge gauge_32x32x32x64.h5 --lat 32 32 32 64 --grid 2 2 1 1 \
  --source point --max-iter 2000 --output solution.h5 --report report.json

# 4 MPI ranks, 4 DCUs: real Legacy multigrid, one process per device
mpirun -np 4 python docs/en/guide/production.py \
  --kernel cuda-qcu --device cuda:$SLURM_LOCALID --dtype c128 \
  --gauge gauge_32x32x32x64.h5 --lat 32 32 32 64 --grid 1 1 1 4 \
  --mass -0.277 --csw 1.160920226 --tol 1e-8 \
  --solver mg --levels 2 --mg-grid 4 4 4 4 --dof 12 4 \
  --source wall --output solution.h5 --report report.json

# MRHS: one setup shared by 4 sources
mpirun -np 4 python docs/en/guide/mrhs.py \
  --kernel kupl-qcu --dtype c128 --gauge gauge_32x32x32x64.h5 \
  --lat 32 32 32 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-8 --batch 4 --source point --output solutions.h5 --report mrhs.json
```

The program exits `0` on PASS, `1` on FAIL (the independent residual missed the
acceptance gate; no solution file is published), and `2` on SKIP when the
requested native library or device is unavailable.  The acceptance gate is
`max(10*tol, 2048*eps)` for the chosen dtype, matching `pyqcu.test`.

The HDF5 gauge/fermion layouts are canonical (`[3,3,4,X,Y,Z,T]` and
`[4,3,X,Y,Z,T]`).  For a LIME/QDP file pass `--gauge` directly; the reader
detects LIME and returns canonical layout.  For an NPY/NPZ QDP array pass
`--gauge-layout qdp`.

## Solver autotuning

Use `pyqcu.tools.solver_tune` to measure the dtype-matched Clover BiCGStab
(mixed for c128, full for c64) and Legacy-Multigrid parameter presets together
with every legal process-grid
partition for the fixed rank count on one selected backend.  CUDA/DCU sweeps
runtime launch block sizes through `PYQCU_CUDA_BLOCK_SIZE` (powers of two from
16 to 256); KUPL sweeps per-rank OpenMP thread counts.  Each candidate runs in
an isolated process with a hard timeout and `min_wall_ms` pruning, and writes
its complete parameters, independent true residual, convergence-gate fields
and timings into the JSON cache plus `pyqcu.solver.profile.csv` and
`pyqcu.solver.record.csv`.  CUDA Multigrid candidates fail closed unless
`preconditioner_gate_events == 0` and `preconditioner_gate_disabled == False`.
Use `--dry-run` to inspect the plan and `--strategy staged` (default) for
production or `--strategy full` for exhaustive sweeps.

**Source checkout required**: the tuner executes the production solve drivers
in `pyqcu.testing.simple.mpi`, which are shipped only in the PyQCU source
checkout (the installed wheel/sdist excludes `pyqcu.testing`); the CLI checks
this up front and exits with an explicit message instead of failing inside a
candidate.  Other boundaries: KUPL BiCGStab consumes the gauge as given, so
`--backend kupl` with `--stout-nstep > 0` requires a pre-stouted gauge plus
`--stout-already-applied`; Torch standalone mixed BiCGStab requires one rank
and HDF5 inputs, while Torch Legacy-Multigrid and `pyqcu.mrhs` expose
`bicgstab`, `ca-gcr` and `fgmres` outers (`fgmres` defaults to FGMRES(10) with
native-style MR pre/post smoothing).  Keep one JSON cache per directory: the
profile/record CSV filenames are fixed next to it, matching the PyQCD einsum
profile-directory convention (`PYQCU_TUNE_CACHE` defaults to one shared cache
that accumulates every backend).  For noisy shared nodes or final confirmation,
pass `--repeat 3` (median/MAD over three timed solves per candidate) and
optionally `--min-wall-factor 1.05` so near-tied candidates are not pruned on
single-sample noise.

```bash
# CUDA/DCU: fixed rank count, automatic legal grid x block-size x solver preset
python -m pyqcu.tools.solver_tune --backend cuda \
  --lat 24 24 24 64 --ranks 4 --dtype c128 \
  --gauge conf.lime --source source.h5 --mass -0.277 --csw 1.160920226 \
  --t-boundary -1 --timeout 900 --budget 7200 --strategy staged

# KUPL: fixed rank count, automatic grid x per-rank threads x solver preset
python -m pyqcu.tools.solver_tune --backend kupl \
  --lat 24 24 24 64 --ranks 16 --dtype c128 \
  --gauge conf.lime --source source.h5 --threads 18 9 36 --timeout 900

# Torch: one rank, HDF5 or LIME input
python -m pyqcu.tools.solver_tune --backend torch --lat 8 8 8 16 --ranks 1 \
  --dtype c128 --gauge gauge.h5 --source source.h5 --quick --timeout 300
```

## File I/O and data-format conversion

Canonical layouts and public converters are exposed as root helpers in
`pyqcu` (backed by `pyqcu.tools`) and do **not** require a native backend or
MPI:

| Object | Canonical PyQCU / HDF5 `data` | QDP / PyQUDA |
|---|---|---|
| Gauge | `[3,3,4,X,Y,Z,T]` | `[dir,T,Z,Y,X,3,3]` |
| Fermion (full) | `[4,3,X,Y,Z,T]` | `[T,Z,Y,X,4,3]` |
| Fermion (parity-compressed) | — | `[2,T,Z,Y,X/2,4,3]` |
| Laplace eigenvector | `[3,X,Y,Z]` | `[Z,Y,X,3]` |

`tools.read_gauge` / `write_gauge`, `read_fermion` / `write_fermion` and
`read_laplace_eigen` / `write_laplace_eigen` select formats from the suffix
(HDF5, NPY, NPZ, LIME) and convert layouts explicitly.  This complete example
writes and reads HDF5, LIME, QDP NPY and parity-compressed NPZ and checks
round-trip equality:

```python
import tempfile
from pathlib import Path

import numpy as np
import pyqcu

lat = (4, 4, 4, 8)
rng = np.random.default_rng(7)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
eigen_list = [
    (rng.normal(size=(3, 4, 4, 4))
     + 1j * rng.normal(size=(3, 4, 4, 4))).astype(np.complex128)
    for _ in range(2)
]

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
    pyqcu.save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT(
        source, directory / "source.npy")
    pyqcu.save_whole_eigen_list_in_CXYZ_to_npy_eigen_list_in_CXYZ(
        eigen_list, directory / "eigen.npy")
    pyqcu.save_whole_eigen_list_in_CXYZ_to_hdf5_eigen_list_in_CXYZ(
        eigen_list, directory / "eigen.h5")

    gauge_h5 = pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
        directory / "gauge.h5")
    gauge_lime = pyqcu.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
        directory / "gauge.lime")
    gauge_npy = pyqcu.get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT(
        directory / "gauge.npy")
    source_h5 = pyqcu.get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT(
        directory / "source.h5")
    source_npy = pyqcu.get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT(
        directory / "source.npy")
    eigen_npy = pyqcu.get_whole_eigen_list_in_CXYZ_from_npy_eigen_list_in_CXYZ(
        directory / "eigen.npy")
    eigen_hdf5 = pyqcu.get_whole_eigen_list_in_CXYZ_from_hdf5_eigen_list_in_CXYZ(
        directory / "eigen.h5")
    assert np.array_equal(gauge_h5, gauge)
    assert np.allclose(gauge_lime, gauge)
    assert np.array_equal(gauge_npy, gauge)
    assert np.array_equal(source_h5, source)
    assert np.array_equal(source_npy, source)
    assert len(eigen_npy) == len(eigen_hdf5) == 2
    assert all(np.array_equal(saved, read)
               for saved, read in zip(eigen_list, eigen_npy))
    assert all(np.array_equal(saved, read)
               for saved, read in zip(eigen_list, eigen_hdf5))
```

The same conversions are available from the command line:

```bash
python -m pyqcu.tools.convert --kind gauge \
  --input conf.lime --output conf.h5
python -m pyqcu.tools.convert --kind source \
  --input src_qdp.npy --input-layout qdp --output src.h5
python -m pyqcu.tools.convert --kind laplace-eigen \
  --input eig_qdp.npz --input-layout qdp --output eig.h5
```

For native parity operators use the layout helpers.  `oooxyzt2poooxyzt`
splits a full field into `[2, ..., X, Y, Z, T/2]` (the time axis is
compressed); `poooxyzt2oooxyzt` restores the full `[..., X, Y, Z, T]` field:

```python
import pyqcu
import pyqcu.cann as torch

device = torch.device("cpu")
field = torch.randn((4, 3, 4, 4, 4, 8), dtype=torch.complex64,
                    device=device)
parity = pyqcu.get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt(
    field)
assert tuple(parity.shape) == (2, 4, 3, 4, 4, 4, 4)
restored = pyqcu.get_fermion_in_SCxyzt_from_parity_split_fermion_in_PSCxyzt(
    parity)
assert pyqcu.get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT(
    restored, field) == 0.0

gauge = torch.randn((3, 3, 4, 4, 4, 4, 8), dtype=torch.complex64,
                    device=device)
gauge_parity = pyqcu.get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt(
    gauge)
assert tuple(gauge_parity.shape) == (2, 3, 3, 4, 4, 4, 4, 4)
gauge_restored = pyqcu.get_gauge_in_CCDxyzt_from_parity_split_gauge_in_PCCDxyzt(
    gauge_parity)
assert float((gauge_restored - gauge).abs().max()) == 0.0
```

`tools.save_tensor_h5`/`load_tensor_h5` store an arbitrary tensor under HDF5
dataset `data` while preserving its shape; `tools.gridoooxyzt2hdf5oooxyzt` /
`hdf5oooxyzt2gridoooxyzt` read and write rank slabs of a global HDF5 file with
MPI-IO so each rank keeps only its local block.

## Multi-rank execution

One Python process is one MPI rank.  For `cuda-qcu` that rank owns one
GPU/DCU (never start multiple GPU workers inside one process).  The four
dimensional process grid is `Gx,Gy,Gz,Gt`:

* pass `--grid Gx Gy Gz Gt` to the production drivers, or set
  `PYQCU_PROCESS_GRID=Gx,Gy,Gz,Gt` before importing PyQCU;
* `Gx*Gy*Gz*Gt` must equal the MPI world size;
* every grid factor must divide the global lattice and every **local**
  extent must be even (the parity layout compresses `T/2`);
* launch with `mpirun -np N ...` or `srun --mpi=pmix ...` (plain `srun` can
  start singleton MPI processes).

The native kernels and Torch operators both expect the **rank-local slab**;
read a global HDF5/LIME/NPY file on rank 0 and scatter it with
`tools.whole_xyzt2local_xyzt`, or use `tools.hdf5oooxyzt2gridoooxyzt` for
MPI-IO HDF5.  The reverse (`tools.local_xyzt2whole_xyzt`) gathers the local
solution to rank 0.  This complete example works both as a single process and
under `mpirun -np 4` (the grid switches to `2,2,1,1`):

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

coord = pyqcu.get_rank_coord_in_xyzt_from_rank(comm.Get_rank(), grid)
assert pyqcu.get_rank_from_grid_coord_in_xyzt(coord, grid) == comm.Get_rank()
```

With 4 ranks use the complete production driver as:

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c64 --gauge gauge.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-6 --source point --output solution.h5 --report report.json
```

## Unified solver invocation

### Torch: root `pyqcu.mrhs` fine-level production solve

The root four-stage facade accepts a preallocated output list, builds one
shared hierarchy setup and writes the solution in place; an independent root
`pyqcu.matvec` call verifies the full-lattice residual:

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
    levels=1, dof=(12,), mg_grid=(2, 2, 2, 2), min_size=2,
    outer="bicgstab", t_boundary=-1, seed=7,
)
solver.init()
solver.run()
solved_iterations = solver.last_report["sources"][0]["iterations"]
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
assert solved_iterations is not None and solved_iterations > 0
assert relative < 1e-4, relative
print(f"root mrhs fine-level solve residual = {relative:.3e}")
```

### Native `kupl-qcu` / `cuda-qcu`: root standalone Clover solve

`pyqcu.mrhs` with `solver="bicgstab"` (`levels=1`) wraps the native `QcuRuntime`, parity gauge and
Clover assets, and the shared native Clover BiCGStab solve for KUPL or CUDA/DCU.
The facade converts to the compact parity layout internally and returns the
full-lattice solution in the caller-provided output tensor.  This block uses
KUPL; switch `backend` to `"cuda"` and `device` to the rank device for
CUDA/DCU.  Real native `levels >= 2` Legacy multigrid is also built into the
root `pyqcu.mrhs` (shipped native null-vector / 33-tensor stencil builders and
`applyCloverMultigridQcu`; CUDA supports 2-4 levels and multi-rank, KUPL
supports 2 levels); the checkout-only driver recipe below remains for full
parameter sweeps:

```python
# docs-skip: requires the native KUPL/CUDA library (and a device for cuda)
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.1, 1.160920226
backend = "kupl"                 # switch to "cuda" for CUDA/DCU
device = torch.device("cpu")     # "cuda:0" or the rank device for CUDA/DCU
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

Use the same root block with `backend="cuda"` and one device per MPI rank
for `cuda-qcu`.  For mixed-precision native standalone Clover BiCGStab set
`KUPL_CLOVER_MIXED=1` or `PYQCU_CLOVER_BISTABCG_MIXED=1` before creating the
facade (see {doc}`mixed_precision`).

## Real Legacy multigrid (level >= 2)

A one-level call (`--levels 1`) is only the fine-space Krylov solver and must
not be used as a multigrid result.  A real Legacy hierarchy has at least two
levels: the native C++ builders construct near-null vectors and the
33-tensor Galerkin stencil on each transition, and the solver runs
right-preconditioned FGMRES with MR smoothing around the hierarchy.

The production commands are `--solver mg --levels 2 ...` in
[`guide/production.py`](guide/production.py) and `--solver mg` in
[`guide/mrhs.py`](guide/mrhs.py).  The native hierarchy is configured in the
shared `params`/`argv` tables:

* `_MG_NUM_LEVEL_ = 2`;
* `_MG_LEVEL1_E_ = E` (coarse-space size from `--dof 12 E`), geometry
  `_MG_LEVEL1_X_/Y_/Z_/T_` = coarse extents `fine_odd / mg_grid`, where the fine
  odd lattice is `(X, Y, Z, T/2)`;
* `_MG_USE_OUTER_MODE_ = FGMRES | MR | encode_mu_post(12)`, `_MG_MU_PRE_ = 2`;
* coarse assets wired into `set_ptrs[30:34]` as
  `(null_vectors, hop_nn, hop_diag, sitting)` and kept alive for the hierarchy
  lifetime;
* the null-vector block is orthonormalised with
  `applyMultigridLocalOrthogonalizeQcu` before building the stencil (required by
  the KUPL builder and safe on CUDA).

[`guide/native_mg.py`](guide/native_mg.py) is a complete self-contained native
level-2 program.  On KUPL it builds the assets with the four ABI calls above,
solves through `Multigrid(variant="legacy", backend=...)`, and asserts the
independent full-lattice residual.  On CUDA/DCU switch `--backend cuda
--device cuda:0` (one process per device).

```{literalinclude} guide/native_mg.py
:language: python
:caption: guide/native_mg.py — complete native level-2 Legacy multigrid
```

The same level-2 hierarchy with parity cached assets and the native-style
FGMRES(10)+MR outer is available through root `pyqcu.mrhs` (useful for small
correctness checks and as the Torch numerical reference):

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
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(b)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[b],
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
report = solver.last_report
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
assert report["backend"] == "torch" and report["source_count"] == 1
```

## Multiple right-hand sides (MRHS)

The production MRHS route is **shared setup** through root `pyqcu.mrhs`:
build the Torch hierarchy or native standalone operator once, replace the
input/output list attributes between `init()` and `end()`, and solve every
right-hand side on that same setup.  Every source still gets its own
independently recomputed full-lattice true residual.  Native `pyqcu.mrhs`
supports `levels=1` standalone Clover BiCGStab; native `levels >= 2` real
multigrid is supported by root `pyqcu.mrhs` with the shipped native MG asset
builders (CUDA multi-rank uses distributed overlap-patch setup, CUDA 2-4
levels / KUPL 2 levels single rank; `PYQCU_MG_COARSE_C64=1`,
`PYQCU_MG_FINE64=1`).  On native backends `mrhs_batch>1` uses one persistent
`QcuSession` per group (`mode="mrhs_shared_setup"`,
`batch_grouping="shared_qcu_session_per_group"`); CUDA additionally
initializes one persistent native `LatticeCloverMultigrid` object per group
and releases it at group end.  For c128 two-level mixed hierarchies the group
runs the fused multi-RHS entry `applyCloverMultigridMultiRhsQcu` (fused batch
Wilson/Clover/fine64-MR/FGMRES/vector kernels per native tile, default 4 RHS
via `PYQCU_MRHS_TILE`, batched Wilson halo send/recv, compact block-diagonal
Clover matrices, and a batched guarded coarse BiCGStab with batched
dots/vector/dslash/halo), reported with
`native_multi_rhs_kernel=True`, `batch_kernel_granularity="fused_multi_rhs_kernel"`,
`native_multi_rhs_scope` and `native_rhs_tile`.  Single-rank same-precision
KUPL configurations (two-level FGMRES/MR) use the native fused entries
`applyCloverMultigridPreconditionerInitQcu` /
`applyCloverMultigridMultiRhsQcu` /
`applyCloverMultigridPreconditionerEndQcu` (`native_multi_rhs_kernel=True`);
non-FGMRES/MR, mixed precision, fine64/experimental flags, multi-rank and other
unsupported configurations (or `PYQCU_MRHS_FUSED=0`) keep the persistent
per-source group path (CUDA `applyCloverMultigridGroupSolveQcu`, KUPL
`applyCloverMultigridQcu`, `native_multi_rhs_kernel=False`).  Torch `batch>1`
runs batched Torch operator/Krylov primitives (full/parity Legacy-MG
BiCGStab/FGMRES and mixed-precision `mixed_bistabcg_batch`;
`fused_multi_rhs_kernel=True`, `native_multi_rhs_kernel=False`,
`batch_kernel_granularity="batched_torch_operator_krylov"`) and recomputes a
full-operator residual per source.  Standalone c128 Clover BiCGStab
(`solver="bicgstab"`, `levels=1`) with `batch>1` uses
`applyCloverBistabCgMultiRhsQcu` on CUDA and single-rank same-precision KUPL
(compact Clover, halo-overlapped/batched kernels and its own reported scope);
mixed-precision/unsupported configurations keep per-source solves.  Per-source
rows carry iteration counts and full-operator residuals, and
`m.tune_solver(source)` tunes outer/mu_pre/mu_post.  Historical
"shared setup vs fresh-per-source" ratios measure setup amortization, not
batch-kernel acceleration.  The complete checkout program `guide/mrhs.py`
remains for batch HDF5 output and `--compare-sequential` timing.  A complete
root shared-setup example with mutable input/output lists:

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
first = solver.run()
assert first is outputs
assert solver.last_report["mode"] == "mrhs_shared_setup"
assert solver.last_report["batch_count"] == 1

new_inputs = [torch.randn((4, 3, *lat), dtype=dtype, device=device)
              for _ in range(4)]
new_outputs = [torch.zeros_like(item) for item in new_inputs]
solver.local_fermion_in_list_in_SCxyzt = new_inputs
solver.local_fermion_out_list_in_SCxyzt = new_outputs
second = solver.run()
assert second is new_outputs
assert solver.last_report["batch_count"] == 2

residuals = [torch.zeros((4, 3, *lat), dtype=dtype, device=device)
             for _ in range(2)]
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=residuals,
    local_fermion_in_list_in_SCxyzt=new_outputs[:2],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=2, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
solver.end()
for residual, image, source in zip(residuals, new_outputs[:2], new_inputs[:2]):
    assert image is not source
    relative = math.sqrt(
        pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - source)
        / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(source))
    assert relative < 1e-4, relative
```

For native KUPL/CUDA and for real multigrid MRHS use
[`guide/mrhs.py`](guide/mrhs.py): its context builder constructs the native
runtime, Clover assets and optionally the level-2 hierarchy once; the `solve`
callback runs the native Krylov or multigrid solve per source; the `apply`
callback recomputes each full-lattice residual.  The output is written
atomically as HDF5 `data` with shape `[B, 4, 3, X, Y, Z, T]`.  Pass
`--compare-sequential` to also time `B` independent setups for amortisation
comparisons.
