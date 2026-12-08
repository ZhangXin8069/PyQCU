# Quick start

This page is the shortest path from `pip install` to a verified Clover solve.
Every block is a complete program: copy it into a file, run it, and check the
printed residual. Larger production recipes are in {doc}`usage`.

## 1. Install and verify

```bash
pip install pyqcu
pyqcu --selftest        # Torch always runs; missing KUPL/CUDA shows SKIP
```

`pyqcu --selftest` solves a small system on every available layer and prints a
machine-readable report with `--json`. A `SKIP` for KUPL or CUDA means that
optional native backend is absent, not that the installation failed.

## 2. Generate a gauge field

PyQCU tensors put the four spacetime axes last:

```python
import torch
from pyqcu import lattice

lattice_shape = (8, 8, 8, 8)
U = torch.zeros((3, 3, 4, *lattice_shape), dtype=torch.complex64)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
assert lattice.check_su3(U, tol=1e-3)
```

Gauge: `[3, 3, 4, X, Y, Z, T]`; fermion: `[4, 3, X, Y, Z, T]`;
Clover: `[4, 3, 4, 3, X, Y, Z, T]`.

## 3. Build the Clover operator

`kappa = 1 / (2 * mass + 8)` and the Clover coefficient `csw` are independent.
For a complex128 field pass `kappa` as a Python float (or a `float64` tensor);
a default `torch.Tensor([...])` is float32 and rounds the coefficient.

```python
from pyqcu.torch import dslash

kappa = torch.tensor([0.125])
clover = dslash.make_clover(U=U, kappa=kappa, csw=1.0, verbose=False)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, u_0=torch.tensor([1.0]),
    support_parity=False, verbose=False)
```

`operator.matvec(x)` applies the full Wilson+Clover operator
`D = I + T_clover - (kappa/u_0) * hopping`.

## 4. Solve and verify the true residual

```python
from pyqcu.torch import solver

b = torch.randn((4, 3, *lattice_shape), dtype=torch.complex64)
x = solver.bistabcg(
    b=b, matvec=operator.matvec, tol=1e-5, max_iter=300,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)

residual = torch.linalg.vector_norm(operator.matvec(x) - b) \
    / torch.linalg.vector_norm(b)
print(f"true residual = {float(residual):.3e}")
assert residual < 1e-3
```

The solver returns the solution; the **independently recomputed**
`||D x - b|| / ||b||` is the number to report. Never quote the solver's
internal recurrence residual as the final answer.

## 5. Where to go next

* {doc}`usage` — production recipes: multigrid, native KUPL/CUDA solves,
  multiple right-hand sides, mixed precision, smearing, HDF5.
* {doc}`solvers` — which solver to use and the exact call signatures.
* {doc}`install` — native backend builds and environment variables.
* {doc}`troubleshooting` — installation and solver failures.
