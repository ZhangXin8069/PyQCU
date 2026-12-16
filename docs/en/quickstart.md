# Quick start

This page gets one small solve running on each execution layer.  Every Python
block is self-contained: copy it into a file or the interactive prompt and run
it as-is.

## Install

```bash
pip install pyqcu
python -m pyqcu --json     # package location and backend availability
```

`SKIP` for KUPL or CUDA means the optional native library was not built (or
no device is visible); `FAIL` in a real solve means the independently
recomputed residual failed its gate.  See {doc}`install` for building the
native libraries.

## First solve: Torch Clover BiCGStab

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.torch import dslash, solver

lat = (8, 8, 8, 16)
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=(1, 1, 1, -1), verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = solver.bistabcg(
    b=b, matvec=operator.matvec, tol=1e-5, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
residual = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert residual < 1e-4, residual
print(f"Torch BiCGStab residual = {residual:.3e}")
```

The residual is recomputed independently from the returned solution; never
use the solver recurrence as the acceptance number.

## Unified solver call

The same `Krylov` selector drives Torch and the native backends.  Torch uses
`TorchLinearOperator`; native KUPL/CUDA builds a `QcuRuntime`, parity Clover
fields and a `KuplLinearOperator` / `CudaLinearOperator`.  This complete KUPL
block is the production call pattern (for CUDA/DCU switch `backend="cuda"`,
`device="cuda:0"`, `CudaLinearOperator` and `pyqcu.cuda.qcu`):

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

Production drivers for `cuda-qcu` and `kupl-qcu` — including stout smearing,
real level-2 Legacy multigrid, MRHS and multi-rank MPI — are
[`guide/production.py`](guide/production.py) and [`guide/mrhs.py`](guide/mrhs.py);
see {doc}`production` for the complete commands.

## File I/O and conversion

PyQCU HDF5 datasets store the four spacetime axes last: gauge
`[3,3,4,X,Y,Z,T]` and fermion `[4,3,X,Y,Z,T]`.  LIME/QDP `.lime`, `.npy` and
`.npz` files convert through `pyqcu.tools` without any backend:

```python
import tempfile
from pathlib import Path

import numpy as np
from pyqcu import tools

lat = (4, 4, 4, 8)
rng = np.random.default_rng(11)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    tools.write_gauge(directory / "gauge.h5", gauge)
    tools.write_gauge(directory / "gauge.lime", gauge)
    tools.write_fermion(directory / "source.h5", source)
    tools.write_fermion(directory / "source_qdp.npy", source, layout="qdp")
    gauge_h5, _ = tools.read_gauge(directory / "gauge.h5")
    gauge_lime, meta = tools.read_gauge(directory / "gauge.lime")
    source_qdp, _ = tools.read_fermion(
        directory / "source_qdp.npy", layout="qdp")
    assert np.array_equal(gauge_h5, gauge)
    assert np.allclose(gauge_lime, gauge)
    assert tuple(meta["lattice_xyzt"]) == lat
    assert np.array_equal(source_qdp, source)
```

More formats, parity layouts and the conversion CLI are covered in
{doc}`conversion`; complete production read/write steps are in
{doc}`production`.

## Multi-rank run

One Python process is one MPI rank.  With 4 ranks on a `24 x 24 x 24 x 64`
global lattice use `--grid 2 2 1 1` (local lattice `12 x 12 x 24 x 64`):

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c64 --gauge gauge_24x24x24x64.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-6 --source point --output solution.h5 --report report.json
```

On CUDA/DCU each rank owns one device and passes
`--device cuda:$SLURM_LOCALID`; see {doc}`production` and {doc}`usage` for the
rank-local slab scatter/gather pattern and MPI-IO helpers.

## Next

* {doc}`production` — complete production programs for cuda-qcu / kupl-qcu,
  real multigrid, MRHS, file I/O and multi-rank.
* {doc}`usage` — unified solver API, rank-local slabs and I/O reference.
* {doc}`solvers` — solver selection, controls and tolerances.
* {doc}`conversion` — gauge/source/eigenvector format conversions.
* {doc}`mixed_precision` — standalone mixed BiCGStab and two-stage refinement.
* {doc}`true_mg` — real Legacy multigrid hierarchies (level >= 2).
* {doc}`install` — native library builds and environment variables.
