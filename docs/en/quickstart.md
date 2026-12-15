# Quick start

This page shows direct Python calls to the production PyQCU API.  No
command-line test harness is needed: copy a snippet into your driver and call
the same functions the production solvers call.

## Install

```bash
pip install pyqcu
python -m pyqcu --json     # backend availability and library paths
```

`SKIP` for KUPL or CUDA means that the optional native library is not
installed; `FAIL` in a real solve means the independently recomputed residual
failed its gate.

## Direct Torch Clover solve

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
    b=b, matvec=operator.matvec, tol=1e-5, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
residual = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert residual < 1e-4, residual
print(f"Torch BiCGStab residual = {residual:.3e}")
```

The residual is recomputed independently from the returned solution; never
use the solver recurrence as the acceptance number.

## Direct native KUPL / CUDA solve

The native backends use the same pattern: build one `QcuRuntime`, prepare the
parity fields and Clover terms with `runtime.make_clover`, then call the
operator through `Krylov`.  A complete, tested helper is in
[`guide/production.py`](guide/production.py) (`solve_native`); the call site is:

```python
from guide.production import solve_native

x, iterations, residual = solve_native(
    "kupl", U, b, atol=1e-8)              # CPU KUPL
# x, iterations, residual = solve_native("cuda", U.to("cuda:0"), b.to("cuda:0"))
# x, iterations, residual = solve_native("kupl", U, b, atol=1e-8, mixed=True)
```

`mixed=True` enables the genuine mixed-precision Clover BiCGStab (c64 Krylov
recurrence + c128 solution and reliable residual) on the standalone solver; it
does not select multigrid.

## Mixed-precision BiCGStab call

```python
from pyqcu.solver import mixed_bistabcg

def build_operator(dtype):
    return dslash.operator(
        U=U.to(dtype), clover_term=clover.to(dtype),
        kappa=float(kappa), boundary_phase=(1, 1, 1, -1), verbose=False)

x, report = mixed_bistabcg(
    b, build_operator, low_dtype=torch.complex64,
    high_dtype=torch.complex128, tol=1e-8, max_iter=2000, chunk=70)
assert report["converged"]
```

## Next

* {doc}`usage` — direct calls for Torch, native KUPL/CUDA, HDF5 I/O and MRHS.
* {doc}`solvers` — solver selectors, tolerances and native whole solves.
* {doc}`mixed_precision` — standalone mixed BiCGStab and two-stage refinement.
* {doc}`true_mg` — real multigrid hierarchies (level >= 2).
* {doc}`install` — native library builds and environment variables.
