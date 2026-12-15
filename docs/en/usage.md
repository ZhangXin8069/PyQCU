# Production usage

This page shows the direct Python calls used by PyQCU's production drivers.
There is no required command-line layer: import the operator/solver objects
below and call them in your own program.  The same calls are collected in
[`guide/production.py`](guide/production.py) (`solve_torch`, `solve_native`)
and [`guide/mrhs.py`](guide/mrhs.py) (`solve_shared`).

## 1. Torch Clover solve

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.torch import dslash, solver

lat = (8, 8, 8, 16)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=(1, 1, 1, -1), verbose=False)
b = torch.randn((4, 3, *lat), dtype=torch.complex64, device=device)
x = solver.bistabcg(
    b=b, matvec=operator.matvec, tol=1e-6, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
residual = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert residual < 1e-4, residual
```

For multi-rank Torch runs and multigrid, use the same operator objects with
`process_grid` and `pyqcu.solver.Multigrid`; the solver layer is backend-neutral.

## 2. Native KUPL / CUDA Clover BiCGStab

Native production code constructs one `QcuRuntime` and one linear-operator
adapter, then calls `Krylov` directly:

```python
# docs-skip: requires native KUPL/CUDA library (and DCU for CUDA)
import pyqcu.cann as torch
from pyqcu import tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.kupl import qcu as kupl_qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov

lat = (4, 4, 4, 8)
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
device = torch.device("cpu")                    # "cuda:0" for CUDA/DCU
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

runtime = QcuRuntime.from_lattice(
    lat, mass=mass, csw=csw, atol=1e-8, dtype=U.dtype, device=device,
    plan=1, max_iter=2000, qcu_module=kupl_qcu)
runtime.set_ptrs[tools.SET_PTRS_BOUNDARY_PHASE_] = (
    tools.encode_boundary_phase(phase))
compact = define.lat_shape(runtime.params)
gauge = torch.zeros((2, 3, 3, 4, *compact), dtype=U.dtype, device=device)
gauge.copy_(tools.oooxyzt2poooxyzt(U.contiguous()))
rhs = torch.zeros((2, 4, 3, *compact), dtype=U.dtype, device=device)
rhs.copy_(tools.oooxyzt2poooxyzt(b.contiguous()))
runtime.configure(plan=define._SET_PLAN2_)
ce, cei = runtime.make_clover(gauge, with_inverse=True, parity=0)
co, coi = runtime.make_clover(gauge, with_inverse=True, parity=1)
operator = KuplLinearOperator(
    runtime=runtime, gauge=gauge, parity=1, clover=(ce, co, cei, coi))
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=1e-8, max_iter=2000)).solve_result(rhs)
x = tools.poooxyzt2oooxyzt(result.x.contiguous())
assert result.converged
```

For `backend="cuda"` use `CudaLinearOperator` and `device=torch.device("cuda:0")`
(one process per device/rank; use MPI for multiple devices).  `result.residual_scope`
is `SCHUR`; expand the solution and recompute the full-lattice residual with a
final-precision operator before publishing a physics result.  For standalone
mixed-precision Clover BiCGStab set `KUPL_CLOVER_MIXED=1` or
`PYQCU_CLOVER_BISTABCG_MIXED=1` before calling `Krylov` (multi-rank supported;
this is not Legacy-MG `run_mixed()`).

## 3. Data and input/output

Canonical HDF5 data layout (four spacetime axes last):

| Object | Shape | Dtype |
|---|---|---|
| Gauge | `[3, 3, 4, X, Y, Z, T]` | complex64/128 |
| Source | `[4, 3, X, Y, Z, T]` | complex64/128 |
| Solution | `[4, 3, X, Y, Z, T]` | same as solve |

Read/write directly with `pyqcu.tools`:

```python
# docs-skip: reads external gauge/source files supplied by the user
from pyqcu import tools

gauge, meta = tools.read_gauge("conf.h5")
source, source_meta = tools.read_fermion("source.h5")
tools.write_fermion("solution.h5", x)
```

`tools.read_gauge`/`read_fermion` accept canonical HDF5 or the QDP/LIME
layouts selected by `layout=`.  Native parity operators use the t-parity
conversion helpers `tools.oooxyzt2poooxyzt` / `tools.poooxyzt2oooxyzt` (they
also carry the boundary phase word via `tools.encode_boundary_phase`).

Always compute the acceptance residual from the final-precision operator:

```python
residual = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert residual < 1e-4
```

## 4. Multiple right-hand sides (MRHS)

Build the operator/setup once and solve each source directly:

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import MRHSControl
from pyqcu.solver import bistabcg, solve_mrhs_shared
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=(1, 1, 1, -1), verbose=False)
batch = torch.randn((2, 4, 3, *lat), dtype=torch.complex64, device=device)
result = solve_mrhs_shared(
    backend="torch", setup=lambda: operator,
    solve=lambda op, rhs: bistabcg(
        b=rhs, matvec=op.matvec, tol=1e-5, max_iter=2000,
        x0=torch.zeros_like(rhs), if_rtol=True, verbose=False),
    apply=lambda op, field: op.matvec(field),
    b_batch=batch,
    control=MRHSControl(rtol=1e-5, max_iter=2000,
                        block_size=int(batch.shape[0])),
    norm=lambda field: float(tools.norm(field)))
assert result.converged
solutions = result.x                  # [B, 4, 3, X, Y, Z, T]
```

`pyqcu.solver.solve_mrhs` is the batched-recurrence alternative for Torch;
`solve_mrhs_shared` is the setup-amortising production path used for native
hierarchies as well.  Every per-RHS residual is recomputed by `apply`.

## 5. Complete direct-call examples

The runnable files below contain the same direct calls without any CLI
argument parser:

```{literalinclude} guide/production.py
:language: python
```

```{literalinclude} guide/mrhs.py
:language: python
```
