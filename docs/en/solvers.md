# Solvers

PyQCU has three solver layers.  Call the smallest one that matches the job:

| Task | Direct call | What it runs |
|---|---|---|
| Prototype / small system | `pyqcu.torch.solver.bistabcg(b, operator.matvec, ...)` | Python BiCGStab iteration |
| Mixed-precision Clover BiCGStab | `pyqcu.solver.mixed_bistabcg(b, build_operator, ...)` (Torch), `KUPL_CLOVER_MIXED=1` / `PYQCU_CLOVER_BISTABCG_MIXED=1` + `applyCloverBistabCgQcu` (native) | Standalone G40 Clover BiCGStab, independent of multigrid |
| Production Clover, Torch | `pyqcu.solver.Multigrid(variant="legacy", backend="torch", ...)` | Legacy hierarchy with V-cycle preconditioner |
| Native whole solve | `pyqcu.solver.Krylov(backend="kupl"/"cuda", method="bicgstab", operator=..., control=...)` | One native C++ Clover BiCGStab call |
| Native multigrid | `Multigrid(variant="legacy", backend="cuda"/"kupl", ...)` | Lifecycle around a pre-built hierarchy |
| Lowest eigenvalues | `pyqcu.torch.solver.laplacian_eigenpairs(...)` | 3D Laplacian Lanczos |

Legacy multigrid is the production hierarchy (level >= 2).  The standalone
native Clover BiCGStab (`applyCloverBistabCgQcu`) is an independent solver and
must not be confused with the Legacy-MG mixed hierarchy
(`LatticeCloverMultigrid::run_mixed()`, I31 correction).

## Torch BiCGStab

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
relative = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert relative < 1e-5, relative
```

`bistabcg(b, matvec, tol=1e-6, max_iter=1000, x0=None, if_rtol=False,
verbose=True, history=None)` returns the solution.  The independently
recomputed `||D x - b|| / ||b||` is the number to report; a list passed as
`history` records the recurrence residual history.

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
called directly with `Krylov` (see below); both native implementations now
support multi-rank MPI.

## Torch Legacy multigrid (level >= 2)

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.solver import Multigrid
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
phase = (1, 1, 1, -1)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
src = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[torch.complex128] * 2,
    device_list=[device] * 2,
    U=U, clover_term=clover, kappa=kappa,
    max_level=2, min_size=2, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 4], tol=1e-6, max_iter=500, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as mg:
    x = mg.solve(src)

operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, boundary_phase=phase, verbose=False)
relative = float(tools.norm(operator.matvec(x) - src) / tools.norm(src))
assert relative < 1e-4, relative
```

Constructor groups: geometry (`max_level`, `min_size`, `mg_grid_size`,
`dof_list`), solver (`tol`, `max_iter`, `num_restart`, `coarse_tol`,
`coarse_max_iter`), placement (`dtype_list`, `device_list`, `process_grid`),
assets (`coarse_assets`, `clover_ee_inv`, `clover_oo_inv`) and behavior
(`support_parity`, `deflate`, `seed`, `verbose`).

## Native whole solve (KUPL / CUDA direct call)

```python
# docs-skip: requires a native KUPL/CUDA library (and DCU for backend="cuda")
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.cuda.linear_operator import CudaLinearOperator
from pyqcu.kupl import qcu as kupl_qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov

lat = (4, 4, 4, 8)
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
device = torch.device("cpu")                   # "cuda:0" for backend="cuda"
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

runtime = QcuRuntime.from_lattice(
    lat, mass=mass, csw=csw, atol=1e-8, dtype=U.dtype,
    device=device, plan=1, max_iter=2000, qcu_module=kupl_qcu)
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

For CUDA use `from pyqcu.cuda import qcu` and `CudaLinearOperator`, with
`device=torch.device("cuda:0")` (one process per device/rank; multi-rank via
MPI).  `result.residual_scope` is `SCHUR` for this compact solve; expand with
`tools.poooxyzt2oooxyzt` and recompute a full-lattice residual before
publishing.  For the standalone mixed-precision Clover BiCGStab set
`KUPL_CLOVER_MIXED=1` (KUPL) or `PYQCU_CLOVER_BISTABCG_MIXED=1` (CUDA) before
calling `Krylov`; do not use `run_mixed()` (Legacy-MG) for this purpose.

## Eigenvalues

```python
from pyqcu.torch.solver import laplacian_eigenpairs

values, vectors, info = laplacian_eigenpairs(
    n_conv=4, spectrum="lowest", lattice=(6, 6, 6),
    backend="reference", max_iter=200, verbose=False)
assert len(values) == 4
assert all(value == value for value in values)
```

`spectrum` accepts `lowest`/`highest` (and QUDA aliases `SM`/`LM`);
`LI`/`SI` are rejected because the 3D Laplacian spectrum is real.

## Choosing tolerances

* The recurrence tolerance is not the reported answer: always report the
  independently recomputed true residual.
* For complex64 the representable floor is about `max(atol, 2048*eps32)`.
  Asking for `1e-10` stops at the floor.
* For complex128 use `1e-8`–`1e-10` for production.
* State final precision, operator, source, and residual scope together; a
  `SCHUR` residual and a full-lattice residual are different numbers.
