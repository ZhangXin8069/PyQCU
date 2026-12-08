# MRHS shared setup: the second MRHS strategy

`docs/mrhs.md` defines the block-Krylov formulation (`solve_mrhs`, batched
matvec).  This document covers the **shared-setup** strategy
(`pyqcu.solver.solve_mrhs_shared`), which is the mechanism that accelerates
multiple right-hand sides on every backend, including those without a batch
kernel.

## What it does

`solve_mrhs_shared` calls a caller-provided `setup()` **exactly once**, then
one `solve()` per right-hand side, and recomputes every true residual with a
caller-provided `apply()`:

```python
from pyqcu.api import MRHSControl
from pyqcu.solver import solve_mrhs_shared

result = solve_mrhs_shared(
    backend="torch",
    setup=lambda: hierarchy.init(),
    solve=lambda context, rhs: context.solve(rhs),
    apply=lambda context, field: operator.matvec(field),
    iterations=lambda context, index: context.last_iterations,
    b_batch=block,
    control=MRHSControl(rtol=1e-8, atol=0.0, max_iter=2000,
                        block_size=B, convergence_policy="per_rhs"),
)
```

`result.diagnostics` contains `setup_seconds`, per-RHS `solve_seconds`,
`total_seconds` and `setup_calls=1`; `method="shared_setup"`.  The default norm
is local; a multi-rank caller must pass a global `norm` callable.

## Why it is the real CPU acceleration

A batched dslash contraction performs `B` times the flops of `B` sequential
applications (real Dirac, 8³×16 c128, B=4: `matvec_batch` 1.18 s versus
0.120 s for four sequential `matvec`; the rolling part is only 4 ms).  Batching
saves launches and collectives, not arithmetic.  Shared setup removes the
hierarchy/coarse-stencil construction outright, so it is a real speedup.

## Measured results

| backend | configuration | measured |
|---|---|---|
| Torch | 4⁴×8 c128, levels=2, min_size=2, B=4 | setup 2.2 s + solves 2.5 s = **4.76 s** vs 9.70 s fresh-per-source (**2.04×**); shared and independent solutions bit-identical (0.0); c06r2n07 rerun **2.02×** |
| KUPL | 8³×16 c128, levels=2, dof 12/24, B=4 | setup 15.1 s + solves 36.6 s vs 67.95 s (**1.86×**); independent residuals ≤9.9e-7; c06r2n07 with NUMA binding **2.66×** |
| CUDA/DCU | same lifecycle (build once, repeated `applyCloverMultigridQcu`); driver pending | not measured |

KUPL shared and independent solutions differ by ~5e-5 because each rebuilt
hierarchy advances the RNG state; both residuals pass.

## Cross-validation (KUPL vs Torch)

`pyqcu/testing/simple/mrhs_cross_check.py` gives both backends the same smeared
gauge and the same sources.  At 6³×12 c128, atol 1e-9:

- Torch residuals 4.5e-10 – 9.3e-10; KUPL 6.1e-10 – 1.0e-9;
- per-source solution relative difference **3.48e-8 – 4.51e-8** — PASS;
- cross-residuals (each backend's operator on the other's solution)
  **5.5e-9 – 6.1e-9**.  The script gates them with a separate
  `--cross-atol 1e-8`.  These numbers predate the 2026-12-08 kappa-precision
  fix (G23): the torch driver passed `kappa` as a float32 scalar, biasing the
  torch operator by 2**-27 and amplifying to ~6e-9 across operators.  With a
  float64 scalar the c128 Clover terms agree to 2.1e-16, so the cross
  residuals must be re-measured before quoting them as an inherent backend
  difference;
- the difference is the operator difference plus solver tolerance, not a
  backend defect.

At a loose tolerance (atol 1e-6) the solution difference is ~1e-5 purely
because each side stops at 1e-6; cross-validation must use a tight tolerance.

## Drivers and tests

| item | path |
|---|---|
| Torch shared-setup driver | `pyqcu/testing/simple/torch_mrhs.py` |
| KUPL shared-setup driver | `pyqcu/testing/simple/kupl_mrhs.py` |
| Same-input cross-check | `pyqcu/testing/simple/mrhs_cross_check.py` |
| Facade contract tests | `pyqcu/testing/python/test_mrhs_shared.py` |
| Formal port case | `python -m pyqcu.test --only torch/solver/mrhs-shared` |
| Native formal port case | `python -m pyqcu.test --only kupl/solver/mrhs-shared` — one native runtime, B=2 RHS, per-RHS true residual and a Torch Wilson reference solve (c64: 2.23e-7 / 6.57e-6; c128: 7.45e-12 / 8.14e-10; both PASS) |

## Known boundaries

- CUDA/DCU shared setup has no driver yet (G1/G7 in `logs/v20261208.txt`);
  mark it **未交叉验证** until a device run exists.
- Torch batched matvec now exchanges the whole block halo in one Sendrecv per
  direction on a partitioned axis (G3; 2-rank batch-vs-single 1.35e-15).  The
  parity path still loops per member (G4).
- KUPL assets must stay alive while the solver runs (`configure_mg` stores raw
  pointers) and `KUPL_BOUNDARY_PHASE` must be set before the first QCU call.
