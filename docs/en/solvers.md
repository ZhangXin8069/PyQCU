# Solvers

PyQCU has three solver layers. Pick the smallest one that matches the job:

| Task | Entry point | What it runs |
|---|---|---|
| Prototype / small system | `pyqcu.torch.solver.bistabcg` | Python iteration, explicit `matvec` |
| Production Clover, Torch | `pyqcu.solver.Multigrid(backend="torch", variant="legacy", ...)` | Legacy hierarchy with a V-cycle preconditioner |
| Native whole solve | `pyqcu.solver.Krylov` + `CudaLinearOperator` / `KuplLinearOperator` | One C++ BiCGStab call |
| Native multigrid | `pyqcu.solver.Multigrid(backend="cuda"/"kupl", ...)` | Lifecycle around a pre-built hierarchy |
| Lowest eigenvalues | `pyqcu.torch.solver.laplacian_eigenpairs` | 3D Laplacian Lanczos |

Legacy multigrid is the production hierarchy. The production qcu-mg outer
solver is FGMRES; deprecated outer-solver modes are not accepted by this
guide. The standalone native BiCGStab whole solve is a separate supported
path.

## Torch iterative solver

`bistabcg` is the general non-Hermitian choice for Wilson/Clover. It takes a
`matvec` callable and a right-hand side:

```python
import torch
from pyqcu import lattice
from pyqcu.torch import dslash, solver

lat = (8, 8, 8, 16)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
kappa = torch.tensor([0.125])
clover = dslash.make_clover(U=U, kappa=kappa)
operator = dslash.operator(U=U, clover_term=clover, kappa=kappa, verbose=False)

b = torch.randn((4, 3, *lat), dtype=torch.complex64)
x = solver.bistabcg(
    b=b, matvec=operator.matvec, tol=1e-6, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
relative = float(torch.linalg.vector_norm(operator.matvec(x) - b)
                 / torch.linalg.vector_norm(b))
assert relative < 1e-5
```

`bistabcg` signature:

```text
bistabcg(b, matvec, tol=1e-6, max_iter=1000, x0=None,
         if_rtol=False, verbose=True, history=None)
```

The solver returns the solution vector; the **independently recomputed**
`||D x - b|| / ||b||` is the number to report. Passing a list as `history`
records the residual history.

## Torch Legacy multigrid

```python
import torch
from pyqcu import lattice
from pyqcu.solver import Multigrid
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
phase = (1, 1, 1, -1)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = torch.tensor([0.125], dtype=torch.float64)
clover = dslash.make_clover(U=U, kappa=kappa)
src = torch.randn((4, 3, *lat), dtype=torch.complex128)

with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[torch.complex128] * 2,
    device_list=[torch.device("cpu")] * 2,
    U=U, clover_term=clover, kappa=kappa,
    max_level=2, min_size=2, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 4], tol=1e-6, max_iter=500, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as mg:
    x = mg.solve(src)
    report = mg.implementation.last_solve_report

operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, boundary_phase=phase, verbose=False)
relative = float(torch.linalg.vector_norm(operator.matvec(x) - src)
                 / torch.linalg.vector_norm(src))
print(f"iterations={report.get('iterations')} residual={relative:.3e}")
assert relative < 1e-4
```

Constructor groups:

| Group | Arguments | Meaning |
|---|---|---|
| Geometry | `max_level`, `min_size`, `mg_grid_size`, `dof_list` | Coarsening depth, minimum local extent, block size, null-vector counts |
| Solver | `tol`, `max_iter`, `num_restart`, `coarse_tol`, `coarse_max_iter` | Outer tolerance and coarse budget |
| Placement | `dtype_list`, `device_list`, `process_grid` | Per-level dtype/device and MPI grid |
| Assets | `coarse_assets`, `clover_ee_inv`, `clover_oo_inv` | Reuse a 33-stencil cache or identical Clover inverses |
| Behaviour | `support_parity`, `deflate`, `seed`, `verbose` | Parity layout, determinism, logging |

`Multigrid.solve_result()` is a compatibility envelope; for Torch Legacy the
authoritative numbers are `mg.implementation.last_solve_report` and the
independently recomputed residual.

## Native whole solve

The native path is one C++ solve call. The Python side builds the parity
operator and checks the returned evidence:

```python
# docs-skip: requires a native KUPL/CUDA library and prepared parity fields
from pyqcu import tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime
from pyqcu.kupl import qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov

runtime = QcuRuntime.from_lattice(
    local_lattice, mass=0.17, atol=1e-7, max_iter=200,
    device="cpu", plan=1, grid=grid, qcu_module=qcu)
gauge = tools.oooxyzt2poooxyzt(full_gauge).contiguous()
source = tools.oooxyzt2poooxyzt(full_source).contiguous()
operator = KuplLinearOperator(runtime=runtime, gauge=gauge, parity=1)
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=1e-6, max_iter=200),
).solve_result(source)
```

`result.residual_scope` is `SCHUR` for this compact solve. Expand the solution
with `tools.poooxyzt2oooxyzt` and recompute a full-lattice residual before
publishing a physics result. The complete program in {doc}`usage` does this.

## Eigenvalues

```python
from pyqcu.torch.solver import laplacian_eigenpairs

values, vectors, info = laplacian_eigenpairs(
    n_conv=4, spectrum="lowest", lattice=(6, 6, 6),
    backend="reference", max_iter=200, verbose=False)
assert len(values) == 4
assert all(value == value for value in values)
```

`spectrum` accepts `lowest`/`highest` (and the QUDA aliases `SM`/`LM`);
`LI`/`SI` are rejected because the 3D Laplacian spectrum is real.

## Choosing tolerances

* The solver tolerance is a recurrence norm; the independently recomputed true
  residual is usually a small multiple of it.
* For complex64 the representable floor is about `max(atol, 2048*eps32)`.
  Asking for `1e-10` in complex64 stops at the floor, not at `1e-10`.
* For complex128 use `1e-8`–`1e-10` for production.
* Report the final precision, the operator, the source, and the residual scope
  together; a `SCHUR` residual and a full-lattice residual are not the same
  number.
