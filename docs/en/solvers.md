# Solvers

PyQCU has three solver layers. Pick the smallest one that matches the job:

| Task | Entry point | What it runs |
|---|---|---|
| Prototype / small system | `pyqcu.torch.solver.bistabcg` | Python iteration, explicit `matvec` |
| Production Clover, Torch | `pyqcu.solver.Multigrid(backend="torch", variant="legacy", ...)` | Legacy hierarchy + V-cycle preconditioner |
| Native whole solve | `pyqcu.solver.Krylov` + `CudaLinearOperator` / `KuplLinearOperator` | One C++ BiCGStab/CG call |
| Native multigrid | `pyqcu.solver.Multigrid(backend="cuda"/"kupl", ...)` | Lifecycle around a pre-built hierarchy |
| Lowest eigenvalues | `pyqcu.torch.solver.laplacian_eigen` | 3D Laplacian Lanczos |
| Strict comparison | `Multigrid(variant="strict", ...)` | Explicit Strict hierarchy |

Legacy multigrid is the default and the production target. Strict multigrid is
selected only by name; it is a reference and comparison path, not an implicit
fallback.

## Torch iterative solvers

The Torch solvers take a `matvec` callable and a right-hand side. `bistabcg`
is the general non-Hermitian choice for Wilson/Clover; `cg` and `cacg` require
a Hermitian positive-definite operator; `fgmres` takes a preconditioner.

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

Function signatures (Torch):

| Function | Call | Use |
|---|---|---|
| `bistabcg` | `(b, matvec, tol=1e-6, max_iter=1000, x0=None, if_rtol=False, verbose=True, history=None)` | General non-Hermitian |
| `fgmres` | `(b, matvec, tol=1e-6, max_iter=1000, restart=30, precond=None, ...)` | Right-preconditioned flexible GMRES |
| `cg` / `cacg` | `(b, matvec, tol=..., max_iter=...)` | Hermitian positive definite |
| `mr` | `(b, matvec, tol=..., omega=1.0, ...)` | Minimal-residual smoothing |
| `multishift_cg` | `(b, matvec, shifts, ...)` | Several masses at once (HPD) |
| `tr_lanczos` | `(matvec, v0, ncv=32, k=6, tol=1e-8, ...)` | Lowest Hermitian eigenpairs |

## Torch Legacy multigrid

```python
import torch
from pyqcu import lattice
from pyqcu.solver import Multigrid
from pyqcu.torch import dslash

lat = (8, 8, 8, 16)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
lattice.generate_gauge_field(U, sigma=0.1, seed=42, verbose=False)
kappa = torch.tensor([0.125])
clover = dslash.make_clover(U=U, kappa=kappa)
src = torch.randn((4, 3, *lat), dtype=torch.complex64)

with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[torch.complex64] * 2,
    device_list=[torch.device("cpu")] * 2,
    U=U, clover_term=clover, kappa=kappa,
    max_level=2, min_size=4, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 24], tol=1e-6, max_iter=500, num_restart=5,
    support_parity=True, verbose=False,
) as mg:
    x = mg.solve(src)
    report = mg.implementation.last_solve_report

operator = dslash.operator(U=U, clover_term=clover, kappa=kappa, verbose=False)
relative = float(torch.linalg.vector_norm(operator.matvec(x) - src)
                 / torch.linalg.vector_norm(src))
assert relative < 1e-4
```

Constructor groups:

| Group | Arguments | Meaning |
|---|---|---|
| Geometry | `max_level`, `min_size`, `mg_grid_size`, `dof_list` | Coarsening depth, minimum local extent, block size, null-vector counts |
| Solver | `tol`, `max_iter`, `num_restart`, `coarse_tol`, `coarse_max_iter` | Outer tolerance and coarse budget |
| Placement | `dtype_list`, `device_list`, `process_grid` | Per-level dtype/device and MPI grid |
| Assets | `coarse_assets`, `clover_ee_inv`, `clover_oo_inv` | Reuse a 33-stencil cache or identical Clover inverses |
| Behaviour | `support_parity`, `adaptive_correction`, `deflate`, `seed`, `verbose` | Parity layout, adaptive correction, determinism, logging |

`Multigrid.solve_result()` is a compatibility envelope; for Torch Legacy the
authoritative numbers are `mg.implementation.last_solve_report` and the
independently recomputed residual.

## Strict multigrid

Strict is an explicit alternative for comparison and algorithm reference.
Select it by name (`variant="strict"` or `StrictMultigrid`) and pass a complete
Strict configuration; `CoarsenConfig(levels>=2)`, `MRConfig`,
`CycleConfig(kind in V/W/F/K)`, and `FGMRESControl` are the main groups.

```python
# docs-skip: requires a complete Strict hierarchy and backend assets
from pyqcu.solver import Multigrid
strict = Multigrid(variant="strict", backend="torch", **strict_options)
```

The Strict runtime currently requires spin-2 Wilson/Clover operators; a
standard staggered or Kahler-Dirac fine field is rejected explicitly. Legacy
multigrid remains the production default.

## Native CUDA/KUPL whole solve

The native path is one C++ solve call; Python only builds the operator and
checks the returned evidence. See {doc}`usage` for the complete KUPL example.

```python
# docs-skip: requires a native backend library
from pyqcu.api import BiCGStabControl
from pyqcu.solver import Krylov
result = Krylov(
    backend="kupl", method="bicgstab", operator=kupl_operator,
    control=BiCGStabControl(rtol=1e-6, max_iter=200),
).solve_result(parity_source)
```

`result.residual_scope` is `SCHUR` for the native Clover solve; recompute a
full-lattice residual before publishing a physics result. The CUDA/DCU worker
command is in {doc}`usage` section 4.

## Eigenvalues

```python
import torch
from pyqcu import lattice
from pyqcu.torch.solver import laplacian_eigen

lat = (6, 6, 6, 6)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
values, vectors = laplacian_eigen(
    U=U, lattice_shape=lat, k=4, which="lowest", max_iter=200)
assert values.shape == (4,)
assert torch.isfinite(values).all()
```

`which` accepts `lowest`/`highest` (and the QUDA aliases `SM`/`LM`); `LI`/`SI`
are rejected because the 3D Laplacian spectrum is real.

## Choosing tolerances

* The solver tolerance is a recurrence norm; the independently recomputed true
  residual is usually a small multiple of it.
* For complex64 the representable floor is about `max(atol, 2048*eps32)`.
  Asking for `1e-10` in complex64 stops at the floor, not at `1e-10`.
* For complex128 use `atol` in the `1e-8`–`1e-10` range for production.
* Report the final precision, the operator, the source, and the residual scope
  together; a `SCHUR` residual and a full-lattice residual are not the same
  number.
