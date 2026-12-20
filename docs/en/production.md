# Production guide: native QCU, real multigrid and MRHS

Production PyQCU runs centre on four subjects:

| Subject | Main path | Implementation |
|---|---|---|
| `cuda-qcu` | GPU/DCU one process per rank/device | C++ CUDA/DCU library through the Cython bridge |
| `kupl-qcu` | CPU x86_64 / aarch64 | independent C++17 MPI+OpenMP library |
| Real multigrid | Legacy hierarchy, **level >= 2** | native C++ null-vector + 33-stencil Galerkin hierarchy |
| MRHS | shared setup over `B` right-hand sides | `pyqcu.solver.solve_mrhs_shared` |

`torch-qcu` remains the reference/prototyping kernel and is useful on CPU,
NVIDIA GPU and Ascend NPU and for small correctness checks.  It is not the
primary production backend when the native KUPL or CUDA library is available.

All three backends are invoked through the same solver objects:

* `pyqcu.solver.Krylov(backend=..., method=..., operator=..., control=...)`
  for standalone Clover BiCGStab / CG;
* `pyqcu.solver.Multigrid(variant="legacy", backend=..., ...)` for a real
  multi-level hierarchy (`levels >= 2`);
* `pyqcu.solver.solve_mrhs_shared(...)` for multiple right-hand sides sharing
  one setup.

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
and HDF5 inputs, while Torch Legacy-Multigrid exposes `bicgstab`/`ca-gcr`
outers only (no FGMRES outer).  Keep one JSON cache per directory: the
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

Canonical layouts and public converters live in `pyqcu.tools` and do **not**
require a native backend or MPI:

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
from pyqcu import tools

lat = (4, 4, 4, 8)
rng = np.random.default_rng(7)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
eigen = (rng.normal(size=(3, 4, 4, 4))
         + 1j * rng.normal(size=(3, 4, 4, 4))).astype(np.complex128)

with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)

    # Canonical HDF5 with physics metadata.
    tools.write_gauge(directory / "gauge.h5", gauge,
                      metadata={"csw": 1.160920226,
                                "reference_mass": -0.277})
    gauge_h5, meta = tools.read_gauge(directory / "gauge.h5")
    assert np.array_equal(gauge_h5, gauge)
    assert abs(float(meta["csw"]) - 1.160920226) < 1e-12

    # LIME/QDP gauge round trip (LIME stores double precision).
    tools.write_gauge(directory / "gauge.lime", gauge,
                      csw=1.160920226, reference_mass=-0.277)
    gauge_lime, lime_meta = tools.read_gauge(directory / "gauge.lime")
    assert tuple(lime_meta["lattice_xyzt"]) == lat
    assert np.allclose(gauge_lime, gauge)

    # QDP NPY gauge round trip.
    tools.write_gauge(directory / "gauge_qdp.npy", gauge, layout="qdp")
    gauge_qdp, _ = tools.read_gauge(directory / "gauge_qdp.npy", layout="qdp")
    assert np.array_equal(gauge_qdp, gauge)

    # Fermion HDF5 and parity-compressed QDP NPZ round trips.
    tools.write_fermion(directory / "source.h5", source)
    source_h5, _ = tools.read_fermion(directory / "source.h5")
    assert np.array_equal(source_h5, source)
    tools.write_fermion(directory / "source_qdp_parity.npz", source,
                        layout="qdp_compressed")
    source_parity, _ = tools.read_fermion(
        directory / "source_qdp_parity.npz", layout="qdp_compressed")
    assert np.array_equal(source_parity, source)

    # Laplace eigenvector QDP NPZ round trip.
    tools.write_laplace_eigen(directory / "eig.npz", eigen, layout="qdp")
    eigen_out, _ = tools.read_laplace_eigen(
        directory / "eig.npz", layout="qdp")
    assert np.array_equal(eigen_out, eigen)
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
import pyqcu.cann as torch
from pyqcu import tools

device = torch.device("cpu")
field = torch.randn((4, 3, 4, 4, 4, 8), dtype=torch.complex64,
                    device=device)
parity = tools.oooxyzt2poooxyzt(field)
assert tuple(parity.shape) == (2, 4, 3, 4, 4, 4, 4)
restored = tools.poooxyzt2oooxyzt(parity)
assert tools.norm(restored - field) == 0.0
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
import os
from mpi4py import MPI

comm = MPI.COMM_WORLD
size = comm.Get_size()
grid = (2, 2, 1, 1) if size == 4 else (1, 1, 1, 1)
os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in grid)

import pyqcu.cann as torch
from pyqcu import lattice, tools

global_lat = (4, 4, 4, 8)
local_lat = tuple(global_lat[i] // grid[i] for i in range(4))
if comm.Get_rank() == 0:
    whole = torch.zeros((3, 3, 4, *global_lat), dtype=torch.complex64,
                        device=torch.device("cpu"))
    lattice.generate_gauge_field(whole, sigma=0.1, seed=7, verbose=False)
else:
    whole = None
local = tools.whole_xyzt2local_xyzt(
    torch.complex64, torch.device("cpu"), list(global_lat), whole, root=0)
assert tuple(local.shape[-4:]) == local_lat
gathered = tools.local_xyzt2whole_xyzt(local, root=0)
if comm.Get_rank() == 0:
    assert tools.norm(gathered - whole) == 0.0
```

With 4 ranks use the complete production driver as:

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c64 --gauge gauge.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-6 --source point --output solution.h5 --report report.json
```

## Unified solver invocation

### Torch: standalone BiCGStab through `Krylov`

`TorchLinearOperator(op, mode="full")` adapts the Torch Clover operator to the
same `Krylov` selector used by the native backends:

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.solver import Krylov
from pyqcu.torch import dslash
from pyqcu.torch.dslash import TorchLinearOperator

lat = (4, 4, 4, 8)
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
kappa = 1.0 / (2.0 * mass + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=float(csw))
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=phase, verbose=False)
result = Krylov(
    backend="torch", method="bicgstab",
    operator=TorchLinearOperator(operator, mode="full"),
    control=BiCGStabControl(rtol=1e-5, max_iter=500)).solve_result(b)
relative = float(tools.norm(operator.matvec(result.x) - b) / tools.norm(b))
assert result.converged and relative < 1e-4, (result, relative)
```

### Native `kupl-qcu` / `cuda-qcu`: complete standalone Clover solve

The native production path builds one `QcuRuntime`, parity gauge/Clover
fields, one linear-operator adapter, and one `Krylov` call.  The native result
residual scope is `SCHUR`; expand the compact solution with
`tools.poooxyzt2oooxyzt` and recompute the full-lattice residual with a final
precision operator before publishing.  This complete block uses KUPL; change
`backend` to `"cuda"`, `device` to `"cuda:0"` (or the rank device) and the
imports to `CudaLinearOperator`/`pyqcu.cuda.qcu` for CUDA/DCU:

```python
# docs-skip: requires the native KUPL/CUDA library (and a device for cuda)
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.kupl import qcu as kupl_qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
mass, csw, phase, tol = 0.1, 1.160920226, (1, 1, 1, -1), 1e-6
device = torch.device("cpu")                      # "cuda:0" for CUDA/DCU
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)

runtime = QcuRuntime.from_lattice(
    lat, mass=mass, csw=csw, atol=tol, dtype=dtype, device=device,
    plan=1, max_iter=500, qcu_module=kupl_qcu)
runtime.set_ptrs[tools.SET_PTRS_BOUNDARY_PHASE_] = (
    tools.encode_boundary_phase(phase))
compact = define.lat_shape(runtime.params)
gauge = torch.zeros((2, 3, 3, 4, *compact), dtype=dtype, device=device)
gauge.copy_(tools.oooxyzt2poooxyzt(U.contiguous()))
rhs = torch.zeros((2, 4, 3, *compact), dtype=dtype, device=device)
rhs.copy_(tools.oooxyzt2poooxyzt(b.contiguous()))
runtime.configure(plan=define._SET_PLAN2_)
ce, cei = runtime.make_clover(gauge, with_inverse=True, parity=0)
co, coi = runtime.make_clover(gauge, with_inverse=True, parity=1)
operator = KuplLinearOperator(
    runtime=runtime, gauge=gauge, parity=1, clover=(ce, co, cei, coi))
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=tol, max_iter=500)).solve_result(rhs)
assert result.converged
x = tools.poooxyzt2oooxyzt(result.x.contiguous()).to(device=device, dtype=dtype)
kappa = 1.0 / (2.0 * mass + 8.0)
reference = dslash.operator(
    U=U, clover_term=dslash.make_clover(
        U=U, kappa=float(kappa), csw=float(csw)),
    kappa=float(kappa), boundary_phase=phase, verbose=False)
relative = float(tools.norm(reference.matvec(x) - b) / tools.norm(b))
assert relative < 1e-4, relative
```

Use `CudaLinearOperator` and `from pyqcu.cuda import qcu as qcu_module` for
`cuda-qcu`.  For mixed-precision standalone Clover BiCGStab set
`KUPL_CLOVER_MIXED=1` or `PYQCU_CLOVER_BISTABCG_MIXED=1` before creating the
operator (see {doc}`mixed_precision`).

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

A runnable Torch Legacy hierarchy with the same public selector (useful for
small correctness checks; the native C++ hierarchy is the performance path):

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.solver import Multigrid
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
phase = (1, 1, 1, -1)
device = torch.device("cpu")
dtype = torch.complex128
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
source = torch.randn((4, 3, *lat), dtype=dtype, device=device)
with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[dtype] * 2, device_list=[device] * 2,
    U=U, clover_term=clover, kappa=float(kappa),
    max_level=2, min_size=2, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 4], tol=1e-6, max_iter=300, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as solver:
    solution = solver.solve(source)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=phase, verbose=False)
relative = float(tools.norm(operator.matvec(solution) - source)
                 / tools.norm(source))
assert relative < 1e-4, relative
```

## Multiple right-hand sides (MRHS)

The production MRHS route is **shared setup**: build one runtime / operator /
Clover pair (or one multigrid hierarchy) once and solve each right-hand side on
that same setup.  Every right-hand side still gets its own independently
recomputed final-precision true residual.  Native backends have no batched
block Krylov ABI; `solve_mrhs(backend="cuda"/"kupl")` fails closed instead of
silently looping, while `solve_mrhs_shared` is the supported shared-setup API
for all three backends.

A complete Torch shared-setup example:

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import MRHSControl
from pyqcu.solver import bistabcg, solve_mrhs_shared
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=(1, 1, 1, -1), verbose=False)
batch = torch.randn((2, 4, 3, *lat), dtype=dtype, device=device)
result = solve_mrhs_shared(
    backend="torch",
    setup=lambda: operator,
    solve=lambda op, rhs: bistabcg(
        b=rhs, matvec=op.matvec, tol=1e-5, max_iter=500,
        x0=torch.zeros_like(rhs), if_rtol=True, verbose=False),
    apply=lambda op, field: op.matvec(field),
    b_batch=batch,
    control=MRHSControl(rtol=1e-5, max_iter=500,
                        block_size=int(batch.shape[0])),
    norm=tools.norm,
)
assert result.converged and len(result.x) == 2, result
assert all(value < 1e-4 for value in result.relative_true_residual), result
```

For native KUPL/CUDA and for real multigrid MRHS use
[`guide/mrhs.py`](guide/mrhs.py): its context builder constructs the native
runtime, Clover assets and optionally the level-2 hierarchy once; the `solve`
callback runs the native Krylov or multigrid solve per source; the `apply`
callback recomputes each full-lattice residual.  The output is written
atomically as HDF5 `data` with shape `[B, 4, 3, X, Y, Z, T]`.  Pass
`--compare-sequential` to also time `B` independent setups for amortisation
comparisons.
