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

Genuine single-solve mixed-precision **Clover BiCGStab** (standalone solver,
independent of multigrid) exists on all three backends:

- **Torch**: `pyqcu.solver.mixed_bistabcg(b, build_operator, chunk=70)`
  (c64 sloppy BiCGStab recurrence + c128 reliable update/polish); direct call:
  ```python
  from pyqcu.solver import mixed_bistabcg
  x, report = mixed_bistabcg(
      b, lambda dtype: build_operator(dtype),
      tol=1e-8, max_iter=2000, chunk=70)
  assert report["converged"]
  ```
- **KUPL**: standalone `applyCloverBistabCgQcu` with `KUPL_CLOVER_MIXED=1`
  (c64 Krylov mirror `LatticeSet<float>` + c128 solution/reliable residual;
  multi-rank MPI supported; benchmark driver `benchmark_kupl_lime_mpi.py
  --mixed-precision`); L24 31.795 s vs 42.080 s (1.32×), 2-rank smoke PASS.
- **CUDA/DCU**: standalone `applyCloverBistabCgQcu` with
  `PYQCU_CLOVER_BISTABCG_MIXED=1` (c64 Krylov mirror + c128 solution/reliable
  residual; multi-rank MPI supported since 2026-12-16;
  `benchmark_qcu_lime_mpi.py --mixed-precision`); L24 1.34×, AC9R 4-rank L8
  full 25 it/1.979e-9 vs mixed 32 c64 it/1.588e-9, solution diff 6.795e-9 PASS.
- **Not to be confused (I31)**: `LatticeCloverMultigrid::run_mixed()` /
  Legacy-MG mixed hierarchy is a multigrid solver with BiCGStab outer, not
  Clover BiCGStab; never label its numbers as mixed-precision BiCGStab.

Implementations (MG mixed hierarchy, separate from the BiCGStab rows above):

- **Torch**: `pyqcu.torch.solver` exports both
  `MixedPrecisionVCycle` (fixed MR V-cycle) and
  `LegacyCyclePreconditioner` (the adaptive cycle capped by
  `inner_tol`/`inner_iter`, the measured 1.17× configuration).  Driver:
  `pyqcu/testing/simple/torch_mixed_vcycle.py` (`--precond vcycle|cycle`).
  The cycle preconditioner mutates the hierarchy and is not reentrant; use one
  instance per concurrent solve.
- **CUDA/DCU**: two distinct paths: (a) standalone Clover BiCGStab G40
  (`applyCloverBistabCgQcu`, `PYQCU_CLOVER_BISTABCG_MIXED=1`) implements true
  mixed precision with a c64 `LatticeSet<float>` mirror and c128 true residual/
  reliable updates; it is independent of Legacy-MG and supports multiple MPI
  ranks since 2026-12-16 (AC9R 4-rank L8 full 25 it/1.979e-9 vs mixed 32 c64 it/
  1.588e-9, solution diff 6.795e-9, job 75876799); (b) Legacy-MG mixed hierarchy
  `run_mixed()` is a separate MG solver, not Clover BiCGStab (I31 correction).
  The fine-level MR smoother in the MG hierarchy is still fixed at outer
  precision (gap G9).
- **KUPL**: the native Legacy-MG accepts one mixed shape: a two-level
  hierarchy with a c128 fine level and a c64 coarse level.  The c64 coarse
  hierarchy is built independently
  (`build_coarse_assets(dtype=np.complex64)`) and registered as its own
  `LatticeSet<float>`; the c128 solve references it through the registry-key
  slots 48/49 plus the c64 stencils in slots 50/51/52 (never a raw pointer —
  KUPL stores a `"KUPL"` slot token and resolves sets through
  `find_lattice_set`).  Driver:
  `pyqcu/testing/simple/kupl_mixed_mg.py`.  The float coarse Krylov is a
  BiCGStab whose non-finite iterate is replaced by a zero correction; the
  outer c128 FGMRES and the caller's true residual stay authoritative.
  Single-rank 8³×16 is a functional PASS (both true residuals ≤1e-6 and the
  verbose trace records the float coarse branch) but **not a reproducible
  speedup**: five single-sample runs gave 0.79–1.30×.  When the outer
  iteration counts line up (30/30) the mixed path is consistently slower
  (0.79–0.92×); the 1.29–1.30× samples came from runs where the homogeneous
  FGMRES took 46 iterations, and the count itself varies 30–46 because the
  OpenMP reduction order is not deterministic. Repeated measurements on an exclusive node, with the coarse
  BiCGStab iterations recorded separately, are required before making a
  performance claim at this volume.  Multi-rank is **not** validated yet: the c64 set is
  built on the fine geometry, so the coarse halo path must be measured
  before claiming distributed support.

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
stout-smeared gauge and source and runs the two-stage recipe on each.  With
`--torch-solver reliable` it compares the genuine standalone mixed
Clover BiCGStab on both sides (Torch `mixed_bistabcg` vs KUPL
`KUPL_CLOVER_MIXED=1`, 2026-12-16 4³×8 c128 smoke PASS: Torch 60 it /
KUPL 33 it, solution difference 5.545e-6).  At
6³×12, mass 0.05, stage_atol 1e-5, atol 1e-8:

- Torch: stage 63 iterations, correction 38, relative residual 8.42e-9;
- KUPL: 31 second-stage iterations, independent true residual 3.61e-10;
- solution relative difference **1.07e-7** — PASS.

These numbers predate the 2026-12-08 kappa-precision fix (G23): the torch
driver passed `kappa` as a default float32 scalar, which biased the torch
Clover coefficient by 2**-27.  With a float64 scalar the native and torch
Clover terms agree to 2.1e-16 in complex128, so re-measurement is expected to
shrink the solution difference; it is pending a working MPI environment (the
login node currently fails even a single-rank `Allreduce`).

## Acceptance rules

- The final residual is always `||D x - b|| / ||b||` recomputed with the
  **final-precision** operator; never the solver's recurrence residual.
- c64 results must not be compared with c128 iteration counts: the c64 floor
  stops the stage early by design.
- A mixed-precision claim must state the outer precision, the coarse/fine
  precisions, the hierarchy depth, and the measured wall-clock sample policy
  (warmup/repeats/median).

## Known boundaries

- Torch `support_parity=True` is fixed for any level count (2026-12-08):
  Schur-based null vectors, full-field reconstruction on both the normal and
  the ``initial_residual`` early exit.  Without cached assets it uses a lazy
  ``R S P`` coarse operator per level; with `coarse_assets` it consumes the
  shared 33-tensor `lonv/hnn/hdg/sit` cache (`_CachedLegacyCoarseOperator`).
  Two and three levels are measured (`test_parity_mg.py`,
  `torch_parity_mg.py`).
- `operator.matvec` now requires `ndim == 6` for the canonical `[4,3,...]`
  layout; without that a coarse `[E=4, X=3, ...]` field was misidentified.
- KUPL `_MG_USE_OUTER_MODE_` implements CUDA's mu_post packing bits 16..23
  (value+1, G15); `PYQCU_MG_MU_POST` is the environment fallback.
