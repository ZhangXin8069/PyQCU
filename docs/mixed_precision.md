# Mixed precision in PyQCU

PyQCU uses the term in two distinct senses.  They are **not** interchangeable,
and a measurement must say which one it used.

## 1. Solver-level two-stage refinement

A complete complex64 solve, an upcast of its solution, and a complex128
correction warm-started from it:

1. solve `D x0 = b` in complex64 to a stage tolerance that only needs to reach
   the c64 floor;
2. `x = x0` in complex128;
3. solve the c128 correction to the production tolerance.

The c64 stage is only a preconditioner: the final c128 solve and its
**independently recomputed** residual are authoritative.

| backend | entry point | validated result |
|---|---|---|
| CUDA/DCU | `pyqcu/testing/simple/mpi/worker.py --two-stage` | L32 c128 4 rank: 14.68 s + 16.75 s = **31.43 s** vs 38.46 s cold (1.22×) |
| KUPL | `pyqcu/testing/simple/kupl_two_stage.py` | 16³×16: **1.82×** (39 c64 iterations / 2.55 s + 29 c128 / 2.73 s) |
| Torch | `pyqcu.torch.solver.solve_two_stage` + `torch_two_stage.py` | 8³×16: 6.54 + 7.41 = 13.95 s vs 17.0 s cold (1.22×) |

Stage tolerance sweep: the optimum is 1e-3–1e-4; chasing the c64 floor deeper
is wasted work.  The c64 floor is ~2e-5 at L32 and ~2.5e-6 on small lattices.

## 2. Single-solve true mixed precision

One outer solve in complex128 whose preconditioner is a complex64 multigrid
hierarchy (QUDA's `cuda_prec` / `sloppy` composition): the outer operator and
every residual stay in c128; pre-smoothing, restriction, the coarse solve and
prolongation run in c64.

Implementations:

- **Torch**: `pyqcu.torch.solver` exports both
  `MixedPrecisionVCycle` (fixed MR V-cycle) and
  `LegacyCyclePreconditioner` (the adaptive cycle capped by
  `inner_tol`/`inner_iter`, the measured 1.17× configuration).  Driver:
  `pyqcu/testing/simple/torch_mixed_vcycle.py` (`--precond vcycle|cycle`).
  The cycle preconditioner mutates the hierarchy and is not reentrant; use one
  instance per concurrent solve.
- **CUDA/DCU**: not implemented yet — the fine-level MR smoother is fixed at
  the outer precision (`apply_mg_prec`); only the coarse levels can be c64.
  This is gap G9 in `logs/v20261208.txt` and the highest-value kernel work.
- **KUPL**: the native Legacy-MG explicitly rejects per-level mixed precision;
  the two-stage is the supported route (gap G10).

### Measured Torch result (8³×16 c128, mass 0.05, levels=2, min_size=4)

Three paired repeats, median wall:

| strategy | outer/cold iterations | wall | true residual |
|---|---|---|---|
| cold c128 BiCGStab | 84 | 7.88 s | 8.9e-7 |
| c128 FGMRES + fixed c64 V-cycle | 84 | 17.8 s | 9.3e-7 |
| c128 FGMRES + c64 adaptive cycle (inner tol 0.6 / 4 it) | **26** | **6.74 s (1.17×)** | 9.25e-7 |
| same, c06r2n07 compute node (3 paired repeats) | **26** | cold 18.01 s → **11.61 s (1.55×)** | PASS |


The fixed V-cycle is numerically correct but gives **no iteration reduction**
on the Torch Legacy hierarchy at this volume, so its 5–6 fine matvecs per
application make it slower.  The adaptive cycle reduces the outer count 84→26
and wins.  Production-scale acceleration depends on a hierarchy that reduces
iterations by ≥5–6×; the CUDA L32 hierarchy does (1340→110), which is why G9
is the production target.

## Cross-end check (Torch vs KUPL, same input)

`pyqcu/testing/simple/mixed_cross_check.py` gives both backends the same
stout-smeared gauge and source and runs the two-stage recipe on each.  At
6³×12, mass 0.05, stage_atol 1e-5, atol 1e-8:

- Torch: stage 63 iterations, correction 38, relative residual 8.42e-9;
- KUPL: 31 second-stage iterations, independent true residual 3.61e-10;
- solution relative difference **1.07e-7** — PASS.

The difference is the known cross-backend Clover-construction difference plus
the two solver tolerances.

## Acceptance rules

- The final residual is always `||D x - b|| / ||b||` recomputed with the
  **final-precision** operator; never the solver's recurrence residual.
- c64 results must not be compared with c128 iteration counts: the c64 floor
  stops the stage early by design.
- A mixed-precision claim must state the outer precision, the coarse/fine
  precisions, the hierarchy depth, and the measured wall-clock sample policy
  (warmup/repeats/median).

## Known boundaries

- Torch `support_parity=True` with `levels == 2` is fixed (2026-12-08):
  Schur-based null vectors, a lazy ``R S P`` coarse operator, and full-field
  reconstruction on both the normal and the ``initial_residual`` early exit.
  ``levels > 2`` and cached coarse assets are still refused explicitly.
- `operator.matvec` now requires `ndim == 6` for the canonical `[4,3,...]`
  layout; without that a coarse `[E=4, X=3, ...]` field was misidentified.
- KUPL `_MG_USE_OUTER_MODE_` does not implement CUDA's mu_post packing bits
  16..23 (G15).
