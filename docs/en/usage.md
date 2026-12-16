# User API usage

This page is the concise reference for the public Python API: unified solver
calls, file I/O and conversions, and multi-rank execution.  Complete production
drivers with CLI options are in {doc}`production`.

## 1. Unified solver invocation

All three execution layers expose the same public selectors:

| Task | Public call |
|---|---|
| Standalone Clover BiCGStab / CG | `pyqcu.solver.Krylov(backend="torch"|"kupl"|"cuda", method=..., operator=..., control=...).solve_result(rhs)` |
| Real Legacy multigrid (level >= 2) | `pyqcu.solver.Multigrid(variant="legacy", backend=..., ...)` |
| Multiple right-hand sides | `pyqcu.solver.solve_mrhs_shared(...)` |
| Torch mixed-precision BiCGStab | `pyqcu.solver.mixed_bistabcg(...)` |

Torch operators are adapted with `pyqcu.torch.dslash.TorchLinearOperator`;
native KUPL/CUDA operators are built from `QcuRuntime` plus
`KuplLinearOperator` / `CudaLinearOperator`.  The control object
(`BiCGStabControl`, `CGControl`, `MRHSControl`) and the result envelope
(`SolveResult`, `MRHSSolveResult`) are shared by every backend.

### Torch standalone solve through `Krylov`

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.solver import Krylov
from pyqcu.torch import dslash
from pyqcu.torch.dslash import TorchLinearOperator

lat = (4, 4, 4, 8)
device = torch.device("cpu")
dtype = torch.complex64
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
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

The Torch convenience wrapper `pyqcu.torch.solver.bistabcg(b, ...)` returns
the solution tensor directly; `Krylov` adds the common control/result contract
used by the native backends.

### Native KUPL / CUDA standalone solve

Native production code constructs one `QcuRuntime`, one parity gauge/Clover
set, one operator adapter, then calls `Krylov`.  `rhs` and `result.x` use the
parity-split layout `[2, 4, 3, X, Y, Z, T/2]`; expand with
`tools.poooxyzt2oooxyzt` and recompute the full-lattice residual before
publishing.  This block is complete for KUPL; for CUDA/DCU change `backend` to
`"cuda"`, `device` to the rank device, `qcu_module` to `pyqcu.cuda.qcu` and
the adapter to `CudaLinearOperator`:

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
device = torch.device("cpu")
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

`result.residual_scope` is `SCHUR`; the Schur recurrence residual is not the
full-lattice acceptance number.  For standalone mixed-precision Clover BiCGStab
set `KUPL_CLOVER_MIXED=1` or `PYQCU_CLOVER_BISTABCG_MIXED=1` before the solve
(see {doc}`mixed_precision`).  For real level-2 Legacy multigrid see
{doc}`true_mg` and {doc}`production`.

## 2. Data and input/output

Canonical HDF5 dataset `data` layouts (four spacetime axes last):

| Object | Shape | Dtype |
|---|---|---|
| Gauge | `[3, 3, 4, X, Y, Z, T]` | complex64 / complex128 |
| Source / solution | `[4, 3, X, Y, Z, T]` | same as solve |
| Batch source / solution | `[B, 4, 3, X, Y, Z, T]` | same as solve |
| Laplace eigenvector | `[3, X, Y, Z]` | complex64 / complex128 |

A complete read/write/convert example using public `pyqcu.tools` functions:

```python
import tempfile
from pathlib import Path

import numpy as np
from pyqcu import tools

lat = (4, 4, 4, 8)
rng = np.random.default_rng(13)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    tools.write_gauge(directory / "gauge.h5", gauge,
                      metadata={"csw": 1.160920226,
                                "reference_mass": -0.277})
    tools.write_gauge(directory / "gauge_qdp.npy", gauge, layout="qdp")
    tools.write_fermion(directory / "source.h5", source)
    tools.write_fermion(directory / "source_parity.npz", source,
                        layout="qdp_compressed")
    gauge_canon, meta = tools.read_gauge(directory / "gauge.h5")
    gauge_qdp, _ = tools.read_gauge(directory / "gauge_qdp.npy", layout="qdp")
    source_canon, _ = tools.read_fermion(directory / "source.h5")
    source_comp, _ = tools.read_fermion(
        directory / "source_parity.npz", layout="qdp_compressed")
    assert np.array_equal(gauge_canon, gauge)
    assert abs(float(meta["csw"]) - 1.160920226) < 1e-12
    assert np.array_equal(gauge_qdp, gauge)
    assert np.array_equal(source_canon, source)
    assert np.array_equal(source_comp, source)
```

`tools.read_gauge`/`read_fermion` also read LIME gauge fields and return the
canonical layout; `tools.read_laplace_eigen`/`write_laplace_eigen` handle
`[3,X,Y,Z]` eigenvectors.  `tools.save_tensor_h5`/`load_tensor_h5` persist an
arbitrary tensor under HDF5 `data` preserving its shape.  Conversion details
and the CLI are in {doc}`conversion`.

The native parity layout splits a full field into `[2, ..., X, Y, Z, T/2]`;
use `tools.oooxyzt2poooxyzt` and `tools.poooxyzt2oooxyzt` rather than reshaping
QDP/QDP-compressed arrays by hand.  The boundary phase is packed with
`tools.encode_boundary_phase(phase)` into `set_ptrs[100]`; a solve and its
residual must use the same phase.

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

Complete multi-rank slab example (runs as a single process too; under
`mpirun -np 4` it uses `--grid 2 2 1 1`):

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

`solve_mrhs_shared` runs one shared setup and one solve per right-hand side,
recomputing each residual independently through the `apply` callable.  This
complete Torch example solves two right-hand sides on one operator:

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

The native KUPL/CUDA shared-setup implementation, including real multigrid
context reuse, batch HDF5 output and optional `--compare-sequential` timing, is
the complete program [`guide/mrhs.py`](guide/mrhs.py).  Native backends do not
expose a batched block-Krylov ABI; `solve_mrhs(backend="kupl"/"cuda")` fails
closed, while `solve_mrhs_shared` is supported for all backends.

## 5. Complete direct-call guides

* [`guide/production.py`](guide/production.py) — native/ Torch production
  solve CLI with HDF5/LIME I/O, stout smearing, level-2 MG and multi-rank.
* [`guide/mrhs.py`](guide/mrhs.py) — shared-setup MRHS production CLI.
* [`guide/native_mg.py`](guide/native_mg.py) — minimal complete native level-2
  Legacy multigrid program.
