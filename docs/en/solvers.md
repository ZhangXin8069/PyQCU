# Solvers

PyQCU has one public solver control plane across its three execution layers.
Call the unified selectors when writing production code; the lower-level
convenience functions remain available for small scripts.

| Task | Unified public call | Runs |
|---|---|---|
| Standalone Clover BiCGStab / CG | `pyqcu.solver.Krylov(backend="torch"|"kupl"|"cuda", method="bicgstab"|"cg", operator=..., control=...).solve_result(rhs)` | Torch Python iteration, or one native C++ whole solve |
| Real Legacy multigrid (level >= 2) | `pyqcu.solver.Multigrid(variant="legacy", backend="torch"|"kupl"|"cuda", ...)` | Hierarchy setup/solve/close around Legacy V-cycle preconditioning |
| Multiple right-hand sides | `pyqcu.solver.solve_mrhs_shared(backend=..., setup=..., solve=..., apply=..., b_batch=..., control=...)` | One setup shared by `B` solves; per-RHS true residual |
| Torch mixed-precision BiCGStab | `pyqcu.solver.mixed_bistabcg(b, build_operator, ...)` | Standalone G40 Clover BiCGStab with c64 recurrence + c128 true residual |
| Lowest eigenvalues | `pyqcu.torch.solver.laplacian_eigenpairs(...)` | 3D Laplacian Lanczos |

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

## Torch standalone BiCGStab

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
    b=b, matvec=operator.matvec, tol=1e-6, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
relative = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert relative < 1e-5, relative
```

`bistabcg(b, matvec, tol=1e-6, max_iter=1000, x0=None, if_rtol=False,
verbose=True, history=None)` returns the solution.  The independently
recomputed `||D x - b|| / ||b||` is the number to report; a list passed as
`history` records the recurrence residual history.

## Unified `Krylov` selector (Torch shown; native uses the same call)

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
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
kappa = 1.0 / (2.0 * 0.1 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=(1, 1, 1, -1), verbose=False)
result = Krylov(
    backend="torch", method="bicgstab",
    operator=TorchLinearOperator(operator, mode="full"),
    control=BiCGStabControl(rtol=1e-5, max_iter=500)).solve_result(b)
relative = float(tools.norm(operator.matvec(result.x) - b) / tools.norm(b))
assert result.converged and relative < 1e-4, (result, relative)
```

## Torch mixed-precision BiCGStab (G40)

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.solver import mixed_bistabcg
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
b = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

def build_operator(dtype):
    return dslash.operator(
        U=U.to(dtype), clover_term=clover.to(dtype),
        kappa=float(kappa), boundary_phase=(1, 1, 1, -1), verbose=False)

x, report = mixed_bistabcg(
    b, build_operator, low_dtype=torch.complex64,
    high_dtype=torch.complex128, tol=1e-6, max_iter=2000, chunk=70)
high = build_operator(torch.complex128)
relative = float(tools.norm(high.matvec(x) - b) / tools.norm(b))
assert report["converged"] and relative < 1e-5, (report, relative)
```

This is the genuine standalone Clover BiCGStab mixed solver (c64 sloppy
recurrence + c128 solution/reliable residual).  The same solver on KUPL/CUDA
is enabled with `KUPL_CLOVER_MIXED=1` / `PYQCU_CLOVER_BISTABCG_MIXED=1` and
called directly with `Krylov` (see below); both native implementations support
multi-rank MPI.

## Native whole solve (KUPL / CUDA direct call)

The complete native call sequence is `QcuRuntime.from_lattice` →
`make_clover` → `KuplLinearOperator` / `CudaLinearOperator` → `Krylov`.  This
block is complete for KUPL (change `backend`/`device`/adapter/module for CUDA):

```python
# docs-skip: requires a native KUPL/CUDA library (and DCU/GPU for backend="cuda")
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.kupl import qcu as kupl_qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
device = torch.device("cpu")                   # "cuda:0" for backend="cuda"
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)

runtime = QcuRuntime.from_lattice(
    lat, mass=mass, csw=csw, atol=1e-8, dtype=dtype,
    device=device, plan=1, max_iter=2000, qcu_module=kupl_qcu)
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
    control=BiCGStabControl(rtol=1e-6, max_iter=2000)).solve_result(rhs)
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

For CUDA use `from pyqcu.cuda import qcu as qcu_module`,
`CudaLinearOperator`, and `device=torch.device("cuda:0")` (one process per
device/rank; multi-rank via MPI).  `result.residual_scope` is `SCHUR` for this
compact solve; expand with `tools.poooxyzt2oooxyzt` and recompute a
full-lattice residual before publishing.  For standalone mixed-precision
Clover BiCGStab set `KUPL_CLOVER_MIXED=1` (KUPL) or
`PYQCU_CLOVER_BISTABCG_MIXED=1` (CUDA) before calling `Krylov`; do not use
`run_mixed()` (Legacy-MG) for this purpose.

## Real Legacy multigrid (level >= 2)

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
src = torch.randn((4, 3, *lat), dtype=dtype, device=device)

with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[dtype] * 2,
    device_list=[device] * 2,
    U=U, clover_term=clover, kappa=float(kappa),
    max_level=2, min_size=2, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 4], tol=1e-6, max_iter=300, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as mg:
    x = mg.solve(src)

operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa), boundary_phase=phase,
    verbose=False)
relative = float(tools.norm(operator.matvec(x) - src) / tools.norm(src))
assert relative < 1e-4, relative
```

Constructor groups: geometry (`max_level`, `min_size`, `mg_grid_size`,
`dof_list`), solver (`tol`, `max_iter`, `num_restart`, `coarse_tol`,
`coarse_max_iter`), placement (`dtype_list`, `device_list`, `process_grid`),
assets (`coarse_assets`, `clover_ee_inv`, `clover_oo_inv`) and behavior
(`support_parity`, `deflate`, `seed`, `verbose`).  Native level-2 Legacy
multigrid construction (KUPL/CUDA) is in {doc}`true_mg` and
[`guide/native_mg.py`](guide/native_mg.py); production drivers are in
{doc}`production`.

## Eigenvalues

```python
from pyqcu.torch.solver import laplacian_eigenpairs

values, vectors, info = laplacian_eigenpairs(
    n_conv=4, spectrum="lowest", lattice=(6, 6, 6),
    backend="reference", max_iter=200, verbose=False)
assert len(values) == 4
assert all(value == value for value in values)
assert info["status"] in ("converged", "not_converged")
```

`spectrum` accepts `lowest`/`highest` (and QUDA aliases `SM`/`LM`);
`LI`/`SI` are rejected because the 3D Laplacian spectrum is real.

## Choosing tolerances

* The recurrence tolerance is not the reported answer: always report the
  independently recomputed true residual.
* For complex64 the representable floor is about `max(atol, 2048*eps32)`
  (`2.44e-4`).  Production tolerances use complex128 (`1e-8` or tighter).
* State final precision, operator, source, residual scope and hierarchy depth
  together; a `SCHUR` residual and a full-lattice residual are different
  numbers.
