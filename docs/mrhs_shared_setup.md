# MRHS shared setup and the production root facades

`docs/mrhs.md` defines the block-Krylov formulation (`solve_mrhs`, batched
matvec).  This document covers the **shared-setup** strategy
(`pyqcu.solver.solve_mrhs_shared`), the shipped four-stage production facades
(`pyqcu.mrhs`, `pyqcu.matvec`, `pyqcu.laplace_matvec`, `pyqcu.laplace_eigen`,
`pyqcu.stout_smear`) and the canonical layout helpers in `pyqcu.production`.

## What `solve_mrhs_shared` does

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

## What the historical "speedup" numbers actually compare

A batched dslash contraction performs `B` times the flops of `B` sequential
applications (real Dirac, 8³×16 c128, B=4: `matvec_batch` 1.18 s versus
0.120 s for four sequential `matvec`; the rolling part is only 4 ms).  Batching
saves launches and collectives, not arithmetic.

The 2.04×/1.86× figures below compare **one shared setup plus B solves against
rebuilding the whole hierarchy for every source**.  The ratio is therefore a
setup-amortization comparison, not evidence of a fused multi-RHS solve kernel,
and it must not be quoted as `mrhs_batch=12` vs `batch=1` acceleration.
The historical grouped path (`applyCloverMultigridGroupSolveQcu`) remains
single-RHS per call and `native_multi_rhs_kernel=False`.

**Fused multi-RHS native path (2026-12-21)**: CUDA `c128` two-level mixed
hierarchies (`PYQCU_MG_COARSE_C64=1`, optional `PYQCU_MG_FINE64=1`) with
`mrhs_batch>1` now route through the CUDA-only
`applyCloverMultigridMultiRhsQcu` entry on the same persistent
`LatticeCloverMultigrid` object.  The entry runs a fused multi-RHS FGMRES
over a native tile (default 4 RHS, `PYQCU_MRHS_TILE`; set
`PYQCU_MRHS_FUSED=0` to force the historical per-source group path):
fused batch Wilson hopping kernels (single-rank and multi-rank halo),
operator, batch restrict/prolong with affine null-vector indexing, batched
Wilson halo send/recv kernels, and batch FGMRES vector/dot/AXPY kernels that
process all tile columns in one launch (one global reduction per Gram/dot
across the tile).  Block-diagonal Clover matrices are packed once per native
call into the compact Hermitian format for both fine c128 and fine64 c64
operators.  The coarsest solve is a batched guarded BiCGStab over the tile:
batched dots and vector updates, batched wide-stencil dslash with one batched
coarse halo exchange per distributed direction, and per-column restart/stop
semantics matching `mixed_solve_typed` (reset shadow residual and continue on
small rho; stop a column cleanly on later breakdowns); unsupported
configuration width/iteration settings fall back to per-RHS
`mixed_solve_typed`.  The report records the exact scope
(`native_multi_rhs_kernel=True`,
`batch_kernel_granularity="fused_multi_rhs_kernel"`,
`native_multi_rhs_scope="fine_wilson_clover_fine64_mr_fgmres_vector_ops_fused;coarse_bicgstab_dslash_halo_vector_dots_batched;halo_send_recv_batched"`,
`native_rhs_tile`).  Unsupported configurations remain on the persistent
per-source group path with `native_multi_rhs_kernel=False` rather than
silently claiming fused execution.  Each fused RHS row still carries its own
iteration count and full-operator relative residual; the older L24
`140.478 s` vs `150.289 s` measurement is the pre-fusion group path and is
kept only as the setup/object-reuse baseline.

**2026-12-22 production status update**: (1) CUDA standalone mixed-precision
BiCGStab (`PYQCU_CLOVER_BISTABCG_MIXED=1`, c128 inputs) with `mrhs_batch>1`
now uses a true fused multi-RHS path: c64 gauge/Clover mirror, c64 batched
Krylov vectors/scalars, batched MPI halo/dots, and c128 reliable-update
true-residual batches; report rows carry `native_multi_rhs_kernel=True` and a
mixed scope string.  L8 2-rank and L16 4-rank batch=1/4/8/12 outputs agree
with single-source solves to ~1e-10.  (2) CUDA Legacy-MG `levels=2/3/4` with
`PYQCU_MG_COARSE_C64=1` and optional `PYQCU_MG_FINE64=1` is wired through the
same fused batch FGMRES/V-cycle path: generic `DeepBatchScratch` recursion
covers restrict/prolong, batched coarse MR smoothing and coarse BiCGStab for
all levels; multi-rank assets use the distributed overlap-patch level-1
builder plus either a global coarse gather or the opt-in rank-local deep
path (`PYQCU_MG_DEEP_LOCAL=1`).  Deep transition null vectors default to the
native coarse inner path (`_deep_null_vectors_cpp`: per-column inverse
iteration with `applyMultigridCoarseDslashWideQcu` /
`applyMultigridACoarseSolveQcu` on a temporary single-rank local ABI and
`local_orthogonalize`; opt out with `PYQCU_MG_DEEP_INNER_CPP=0` or
`PYQCU_MG_TRANSITION_INNER_CPP=0` to use batched torch null vectors), followed
by the C++ `applyMultigridBuildTransitionStencilQcu` builder.  On L16×32
2-rank levels=3 this cut local deep setup from 5.94 s to 0.55 s and
`mrhs_init` from 10.14 s to 3.77 s (levels=4 local deep 0.78 s, init
3.56 s); levels=2/3/4 setup+solve is 3.85/4.88/4.85 s, so the total-time
trend is still not decreasing.  On L24×64 2-rank (batch=4, mu_post=20) it cut
levels=3 local deep from 10.6–11.1 s to 4.05 s (`mrhs_init` 21.19→14.92 s,
solve 116.19 s) and levels=4 local deep from 11.4–11.6 s to 4.41 s
(`mrhs_init` 21.60→15.45 s, solve 120.55 s); mu_post=20 totals remain
105.08/131.11/136.00 s for levels=2/3/4.  L24 mu_post=4/8 sweeps and
coarse-level smoothing overrides (`PYQCU_MG_COARSE_MU_PRE/POST`) also failed
to lower the deeper-level totals (records in `logs/v20261223.txt`), so the
levels 2→3→4 total-time trend gate remains unmet.  Local coarse extents down
to 1 are supported after the Python geometry check was relaxed.  Measured
levels=3/4 totals did **not** decrease relative to levels=2 on L8/L16/L24/L32,
so the T6 total-time trend gate remains unmet (see
`logs/v20261223.txt`).  (3) Multi-rank setup optimizations migrated into the
shipped builder: `PYQCU_MG_NV_INNER_ATOL`, `PYQCU_MG_STENCIL_BATCH` (default
32), `PYQCU_MG_DEMUX_GPU=1` default for CUDA in-run builders
(`PYQCU_MG_INRUN_HOST_DEMUX=1` opt-out), and deep transition null iterations
defaulting to 1 (`PYQCU_MG_DEEP_NV_ITERS`).  (4) Remaining explicit gaps:
KUPL mixed hierarchies with levels>=3 use level-1 c64 assets with deeper
c128 transitions (the native KUPL class applies level 1 through the c64
coarse operator and deeper levels through the generic c128 stencil path).
L8×32 2-rank dof=(12,8,8,8) mixed levels=3/4 pass with init 8.591/8.425 s,
solve 2.618/2.602 s and residual ~2e-13; homogeneous c128 levels=3/4 also
pass (init 13.836/10.290 s, solve 2.483/2.468 s); Torch
levels>=3 multi-rank LegacyMultigrid is very slow on CPU but functional:
L8×32 2-rank levels=3 with dof=(12,8,8,8) completed init 81.761 s and
solve 96.182 s with residual 3.35e-10–3.98e-10; levels=4 with min_size=1
completed init 76.995 s and solve 99.743 s with residual 3.46e-10–4.12e-10.  Do not claim these gaps are production-ready.

`mrhs_batch=1` runs one independent native call per source
(`mode="single_source_fallback"`).  `mrhs_batch>1` opens one persistent
`QcuSession` per group (`mode="mrhs_shared_setup"`,
`batch_grouping="shared_qcu_session_per_group"`); on CUDA it initializes one
persistent `LatticeCloverMultigrid` object per group
(`applyCloverMultigridPreconditionerInitQcu`) and releases it at group end
(`applyCloverMultigridPreconditionerEndQcu`).  On KUPL configurations with the
fused entries available (single- or multi-rank, same precision or c128/c64
mixed coarse with optional fine64 mirror), the group uses native
`applyCloverMultigridPreconditionerInitQcu` /
`applyCloverMultigridMultiRhsQcu` / `applyCloverMultigridPreconditionerEndQcu`
(MG) or `applyCloverBistabCgMultiRhsQcu` (standalone, same precision, single-
or multi-rank).  Unsupported KUPL configurations (fine64 without mixed coarse,
experimental flags, non-FGMRES/MR MG outer modes, warm-start,
CA-GCR/BiCGStabL/Chebyshev, cold start only for standalone) and unsupported
CUDA configurations keep the honest persistent per-source group path
(`applyCloverMultigridGroupSolveQcu` / `applyCloverMultigridQcu`,
`native_multi_rhs_kernel=False`).

**Torch batched path (2026-12-21)**: `LegacyMultigrid.solve_batch` (Torch,
non-mixed) and `_TorchMixedMrhsAdapter.solve_batch` (mixed precision) process a
whole group with batched Torch primitives: batched parity/full operator
`matvec_batch`, one-Sendrecv-per-face halos, batched `restrict_batch` /
`prolong_batch` / 33-stencil application, per-RHS scalar recurrences in
FGMRES/BiCGStab (batched Givens/Arnoldi updates), batched MR smoothing and
`batch_vdot` / `batch_norm2` (one Allreduce per per-RHS bilinear form).
Each RHS keeps independent scalar state and stopping decisions; the final
reported residual is recomputed with the full operator.  This is an
operation-level Torch batch path, not a native fused kernel: reports use
`fused_multi_rhs_kernel=True`, `native_multi_rhs_kernel=False` and
`batch_kernel_granularity="batched_torch_operator_krylov"`, with scope
`torch_batched_operator_matvec_parity_batch_krylov_vector_ops;restrict_prolong_batched;mpi_halo_single_sendrecv_per_face`
(or the mixed standalone scope for `mixed_precision=True`).  CA-GCR remains on
the per-source path; unsupported paths fail open only to that explicit
per-source fallback.

**Three-backend consistency verification (2026-12-21, L8/L16)**: paired
single-rank tests (`grid=(1,1,1,1)`, `batch=2`, 2 random sources, `mrhs(mass=0.05,
csw=1.0, atol=1e-6, max_iter=500, t_boundary=-1, seed=42)`; MG additionally
`levels=2, dof=(12,12), outer="fgmres", smoother="mr", mu_pre=0, mu_post=20,
coarse_max_iter=8, coarse_tol_factor=1e5`; standalone `solver="bicgstab", levels=1`).
The gauge/source tensor is identical across backends and strictly SU(3) with
determinant +1 (QR-unitary rounded to det=+1; no `-1` multiplication of boundary
links).  Keep test gauges det=+1 because CUDA kernels reconstruct the third row
from the first two under det=1 unitarity; earlier U(3) or det=-1 twisted-link
probe runs were invalid and were discarded.  The anti-periodic phase is carried
only by the shared boundary-phase word (`t_boundary=-1`), not by twisted links.

| lattice | mode | backend | iterations | reported relative residual (src 0 / 1) | solution `rel_l2` vs CUDA (src 0 / 1) |
|---|---|---|---|---|---|
| L8 `8x8x8x16` | MG | CUDA | 1, 1 | 1.289e-10 / 1.322e-10 | — |
| | | Torch | 2, 2 | 1.828e-11 / 1.834e-11 | 1.511e-10 / 1.554e-10 |
| | | KUPL | 1, 1 | 1.308e-10 / 1.310e-10 | 1.891e-10 / 1.920e-10 |
| | standalone | CUDA | 6, 6 | 1.611e-07 / 1.749e-07 | — |
| | | Torch | 21, 21 | 9.615e-07 / 9.581e-07 | 1.339e-06 / 1.454e-06 |
| | | KUPL | 7, 8 | 4.727e-08 / 3.825e-09 | 1.793e-07 / 1.899e-07 |
| L16 `16x16x16x32` | MG | CUDA | 1, 1 | 1.279e-10 / 1.278e-10 | — |
| | | Torch | 2, 2 | 1.829e-11 / 1.816e-11 | 1.498e-10 / 1.497e-10 |
| | | KUPL | 1, 1 | 1.314e-10 / 1.312e-10 | 1.880e-10 / 1.873e-10 |
| | standalone | CUDA | 6, 6 | 9.519e-08 / 1.574e-07 | — |
| | | Torch | 21, 21 | 9.745e-07 / 9.751e-07 | 1.375e-06 / 1.472e-06 |
| | | KUPL | 7, 7 | 3.411e-08 / 2.932e-08 | 1.025e-07 / 1.779e-07 |

Torch-vs-KUPL standalone `rel_l2` was 1.405e-6/1.404e-6 (L8) and
1.398e-6/1.418e-6 (L16); iteration counts differ by solver and must not be
compared across backends.  These are small-lattice correctness gates, **not**
production performance claims: L16 wall clocks were Torch MG setup 344.1 s /
solve 100.7 s, KUPL MG init 117.2 s / solve 11.9 s, CUDA MG init 3.76 s /
solve 0.158 s on one 4-CPU task for the shared consistency job.

Current native measurement boundary (2026-12-21): the L24 2-DCU four-time-slice
run (`48` sources) measured `mrhs_batch=12` solve total `140.478 s` versus
`mrhs_batch=1` `150.289 s` on the pre-fusion grouped path; the roughly `6.5%`
difference is persistent session/object lifecycle amortization, not a fused
multi-RHS kernel speedup.  The fused multi-RHS path above implements the
required batch kernels; its independent validation/measurement is recorded in
`logs/v20261221.txt`.
**历史 L24 2-DCU 融合实测（2026-12-21 早期 v9，作业 76258312，1 node/2 tasks/2 CPU/2 DCU，grid 1112，mg 4444，c128+coarse-c64+fine64，in-run 无 MG cache，4 时间片 48 src，tune cache `fgmres-mu8`）：** main `pyqcu.mrhs` fused batch=12 solve slices **32.708 / 34.152 / 32.993 / 33.295 s**，合计 **133.148 s**（36–42 it，native full residual 3.60e-9–5.57e-9，均 <=1e-8）；同配置融合前分组基线作业 76252789 solve 合计 140.478 s （34.236/35.655/35.573/35.013 s），本融合实测 solve 时间少 7.330 s（约 **5.2%**，133.148/140.478 = 1.055×）；作业 COMPLETED Elapsed 00:04:12，输出目录 `data/refer_runs/huzc/L24/qcu_fused_b12_v9`，日志 `refer/huzc/runs/huzc_L24_qcu_2dcu_fused_b12_v9.log` 记录 `native_multi_rhs_kernel=True`、`batch_kernel_granularity=fused_multi_rhs_kernel`、`native_rhs_tile=4`。中间优化前融合作业 76258177 （v8）solve 合计 148.598 s，已由 v9 的批量粗层/设备端 MR/紧凑 halo/restrict-prolong 优化取代；融合前旧 batch=1 基线 76253022 solve 合计 150.289 s，同库 batch=1 对照作业 76258404 的 solve 四片 36.520/37.596/37.135/36.053 s（合计 147.304 s，single_source_fallback/native_multi_rhs_kernel=False，Elapsed 4:31）；fused batch=12 vs batch=1 solve 加速 147.304/133.148=1.106×（+10.6%），整段 driver 255.504→241.639 s 约 1.057×（init 95 s 未摊销）。

**Final fused multi-RHS kernel completion results (2026-12-21, final library sha256 `1f64cd479e262b64cd986a8af93bfaab145f92050e5282c87cf63617c9d03d96`)**:
The current fused path adds real batched coarse BiCGStab execution (batched
dots/vector updates, wide-stencil coarse dslash with NR=4 matrix-coefficient
reuse, one batched coarse halo exchange per direction, and per-column
restart/stop semantics matching `mixed_solve_typed`), batched Wilson halo
send/recv kernels, compact block-diagonal Clover matrices for MG fine/fine64,
affine null-vector indexing in batch restrict/prolong, and compiler
optimization/unroll/restrict fixes (`#pragma optimize(5)` now precedes the
fused kernel headers).  The reported scopes are
`fine_wilson_clover_fine64_mr_fgmres_vector_ops_fused;coarse_bicgstab_dslash_halo_vector_dots_batched;halo_send_recv_batched`
(MG) and
`standalone_clover_bicgstab_evenpc_fused_wilson_clover_vector_dot_reconstruct_true_residual;halo_send_recv_batched`
(standalone).  All numbers below were measured on the final library hash with
the fixed LIME gauge cfg9950, 2-DCU grid `1 1 1 2`, `mg_grid 4 4 4 4`,
in-run hierarchy (no MG cache), mu10/fgmres where applicable, and recorded
per-RHS full-operator residuals:

- **MG full four-slice 48-source (`mrhs_batch=12`, tile 4)** job 76267917
  (`COMPLETED`, 1 node / 2 tasks / 1 CPU per task / 2 DCU, Elapsed 00:03:25):
  solve slices 21.657598 / 22.426547 / 22.647032 / 22.039611 s = **88.770788 s**
  (iterations 33–37, native full residuals 3.60e-9–5.59e-9 PASS).  Same-config
  prior-library (`63a5…`, mu10, b12) full solve total was 105.014721 s:
  **1.183× faster (-15.5%)**.  Output `/work/home/ac9rhm6bgh/.claude/jobs/76162ff8/tmp/quick_ref/huzc/L24/quick_mg_b4_full_final`,
  log `refer/huzc/runs/huzc_L24_qcu_mg_mu10_b12_final_full.log`.
- **MG t0 12-source slice (`b4`, mu10)** job 76267676 (`COMPLETED`, 1 node /
  2 tasks / 2 CPU / 2 DCU, Elapsed 00:02:16): solve **22.110054 s** vs same
  config prior 26.109211 s (**-15.3%**, iterations 33–35, residuals
  3.92e-9–5.16e-9 PASS); log
  `refer/huzc/runs/huzc_L24_qcu_mg_mu10_b4_final_t0.log`.
- **Standalone fused c128 Clover BiCGStab full four-slice 48-source (`b4`)**
  job 76268052 (`COMPLETED`, 1 node / 2 tasks / 1 CPU per task / 2 DCU,
  Elapsed 00:04:51): solve slices 66.553392 / 67.479030 / 66.937167 /
  67.398258 s = **268.367847 s** (iterations 571–729, native full residuals
  5.78e-9–9.36e-9 PASS).  Old non-fused `batch=12` full solve total was
  282.184813 s (**-4.9%**, 1.0515×); log
  `refer/huzc/runs/huzc_L24_qcu_bicg_b4_final_full.log`.
- **Standalone fused t0 12-source slice (`b4`)** job 76267765 (`COMPLETED`,
  1 node / 2 tasks / 2 CPU / 2 DCU, Elapsed 00:01:28): solve **66.495021 s**
  (iterations 571–729, residuals 6.17e-9–9.19e-9 PASS) vs old fused
  81.504604 s (**-18.4%**) and old non-fused per-source `batch=12`
  71.292190 s (**-6.7%**); same-bitwise-convergence runs on shared nodes
  spanned 64.700–66.495 s; log
  `refer/huzc/runs/huzc_L24_qcu_bicg_b4_final_t0.log`.
- **Correctness smoke on final hash**: 2-rank MG smoke job 76267665 PASS
  (`rel_l2` 1.02e-13), standalone smoke job 76268028 PASS (`rel_l2`
  1.88e-16, worst), and 4-rank two-axis grid `2 1 1 2` (generic coarse halo
  path) smoke job 76268029 PASS.
- **Memory**: compact Clover buffers add 2×3·n·16 + 2×3·n·8 = 0.356 GiB per
  native MG call (n=2,654,208), so the tile-4 MG modeled peak becomes
  13.572+0.356 = 13.928 GiB < 15.984 GiB total HBM (~2.06 GiB headroom).
  Old v9/full-table results above retain their historical library hash and
  are not mixed with the final measurements.

Mixed fine64 stream synchronization was fixed in
`cpp/cuda/qcu/include/lattice_clover_multigrid.h` (library sha256
`960a39fa7c497978aacc8a4ff8a7804cf8e00efbe2e54fa85e5da51268965050`) and the
L32 four-DCU two-time-slice validation (`job 76255954`) converged with native
residuals `3.61e-9–5.52e-9` and `4.13e-9–5.36e-9`.

## Measured results (historical `solve_mrhs_shared` matrix)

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
| Production facade tests | `pyqcu/testing/python/test_production_mrhs.py` |
| Formal port case | `python -m pyqcu.test --only torch/solver/mrhs-shared` |
| Native formal port case | `python -m pyqcu.test --only kupl/solver/mrhs-shared` |
| New facades vs QUDA/QUDA-eigensolver | `pyqcu/testing/quda/compare_new_facades.py` |
| Root facade tests | `test_matvec_facade.py`, `test_laplace_facades.py`, `test_stout_smear_facade.py` |

## Shipped four-stage production facades

All five classes are lazy-exported from the top-level package and are
implemented in private modules (so importing `pyqcu` stays lightweight and
`pyqcu.mrhs`, `pyqcu.matvec`, etc. remain callable classes rather than module
attributes):

| root shortcut | private module | aliases |
|---|---|---|
| `pyqcu.mrhs` | `pyqcu/_mrhs.py` | `pyqcu.MRHS`, `pyqcu.dirac_mrhs` |
| `pyqcu.matvec` | `pyqcu/_matvec.py` | `pyqcu.Matvec`, `pyqcu.dirac_matvec`, `pyqcu.DiracMatvec` |
| `pyqcu.laplace_matvec` | `pyqcu/_laplace_matvec.py` | `pyqcu.LaplaceMatvec` |
| `pyqcu.laplace_eigen` | `pyqcu/_laplace_eigen.py` | `pyqcu.LaplaceEigen` |
| `pyqcu.stout_smear` | `pyqcu/_stout_smear.py` | `pyqcu.StoutSmear` |

Each class has the same lifecycle: `give(...) -> init() -> run() -> end()`.
`give` validates and stores the input/output **list references** (never copies
the caller's tensors); `run` reads the current list attributes fresh, so a
caller may replace them between `init()` and `end()`; `end()` releases solver
or native session resources but never clears or frees the caller's data.
`init()` and `run()` pin `PYQCU_PROCESS_GRID` to the supplied `grid_size` and
fail closed if it changed afterwards.  `last_report` records backend, mode,
batch count, timings and per-source rows.

### `pyqcu.mrhs` (Torch Legacy-MG production facade)

```python
import pyqcu

m = pyqcu.mrhs()
m.give(
    local_fermion_out_list_in_SCxyzt=outputs,   # list, [S=4,C=3,x,y,z,t]
    local_fermion_in_list_in_SCxyzt=inputs,     # list, [S=4,C=3,x,y,z,t]
    local_gauge_in_CCDxyzt=gauge,               # [C,C,D,x,y,z,t]
    whole_lat_size=(24, 24, 24, 64),
    grid_size=(1, 1, 1, 4),
    qcu_verbose=0, mrhs_verbose=0,
    mrhs_batch=2,                               # <= len(inputs); tail may be shorter
    backend="torch", mass=-0.277, csw=1.160920226,
    atol=5e-9, acceptance_atol=1e-8, max_iter=5000,
    levels=2, dof=(12, 20), mg_grid=(4, 4, 4, 4),
)
m.init()                                        # solver init + MG hierarchy setup
m.run()                                         # solve current inputs -> outputs in place
m.local_fermion_in_list_in_SCxyzt = next_inputs
m.local_fermion_out_list_in_SCxyzt = next_outputs
m.run()                                         # same hierarchy, rerun
m.end()                                         # release intermediates, NOT given data
```

`mrhs_batch` defaults to `4` and must be a positive integer <= the source-list length; groups of at most `mrhs_batch` are formed from the start and a non-divisible final group is allowed as a shorter tail (for example, 12 sources with `mrhs_batch=8` runs groups of 8 and 4; the report records `batch_sizes`). `1` selects the
single-source fallback (`mode="single_source_fallback"`).  Torch runs the
public Legacy-MG implementation with optional `support_parity=True`,
`outer="bicgstab"|"ca-gcr"|"fgmres"`, `mu_pre`/`mu_post`,
`coarse_assets`/`coarse_cache` (shared 33-tensor `lonv/hnn/hdg/sit`) and
`mixed_precision=True` standalone c128/c64 BiCGStab.  The solver family is
selected explicitly: `solver="bicgstab"` (`levels=1`) runs the standalone
Clover BiCGStab, while `solver="multigrid"` (`levels>=2`) builds the real
Legacy-MG hierarchy (omitting `solver` keeps the legacy levels-based spelling).
Native `backend="kupl"|"cuda"` BiCGStab wraps the shared native Clover
BiCGStab (and native `mixed_precision=True`); native multigrid builds a real
Legacy-MG hierarchy with the shipped native asset builders
(`applyMultigridBuildNullVectorsQcu` / `applyMultigridBuildStencilLocalQcu`)
and solves with `applyCloverMultigridQcu` (CUDA supports 2-4 levels, including
multi-rank distributed overlap-patch assembly; KUPL supports 2 levels, single
rank).  On CUDA the default `outer`/`smoother`/`mu_pre`/`mu_post` map to the
native Legacy-MG mode word; `restart` must be positive and `dof[0]=12`.  CUDA
multi-rank mixed precision requires every local extent >=4.
`PYQCU_MG_COARSE_C64=1` builds the hierarchy assets (null vectors, patch
Clovers, 33-tensor stencil) in complex64 while the fine solve stays complex128
and writes `_MG_LEVEL1_DATA_TYPE_=c64`; `PYQCU_MG_FINE64=1` enables the C++
c64 fine mirror.  `give()` accepts a CPU `local_gauge_in_CCDxyzt` for the
native CUDA path (`--cpu-gauge` in the reference scripts): the device-side
fine compact gauge and Clover terms are built after hierarchy setup, keeping
L48 inside 16 GB device memory.

Micro validation (2026-12-21 job 76251851, 8³×16, 4-rank CUDA, coarse-c64 + fine64,
in-run no cache): `mrhs_batch=2` used
`native_group_solver="persistent_LatticeCloverMultigrid"`, both sources matched
the batch=1 path bit-for-bit (`BATCH_DIFF=0`, source 0 and source 1), same-config
wall `0.824 s → 0.627 s`; `tune_solver` wrote `tune_rank0.json`; per-source
independent residual and iterations were populated (FGMRES `2.089e-7/2.443e-7`,
`iterations=2`; tuned BiCGStab `2.740e-7/2.666e-7`, `iterations=6`, gate 0).

Full-lattice reference validation (2026-12-21, L24 24^3×64, 2 DCU,
grid `1 1 1 2`, `mg_grid=(4,4,4,4)`, c128 with coarse-c64 + fine64 fine
mirror, in-run setup with no MG cache, four time slices `0 16 32 48` = 48
point sources, tuned `fgmres-mu8`):
job 76252789 (`mrhs_batch=12`, persistent native group object per slice)
solved the four slices in 34.236 / 35.655 / 35.573 / 35.013 s (total
140.478 s; 36–42 iterations, native full residuals 3.61e-9–5.47e-9;
driver-visible GPU free memory after solve matched the pre-solve value at
~8.55 GB); job 76253022 (`mrhs_batch=1`, independent per-source
`applyInitQcu/applyCloverMultigridQcu/applyEndQcu` transactions) solved them
in 37.171 / 38.159 / 37.702 / 37.258 s (total 150.289 s; 36–42 iterations,
residuals 3.55e-9–5.57e-9).  The two C2 pickle outputs agree at
`rel_l2=2.96e-9`, `rel_inf=3.62e-9`.  The ~6.5% solve-time difference is
session/object-lifecycle amortization only; every source still runs the
single-RHS native MG solver (`native_multi_rhs_kernel=False`).

`mrhs_batch` semantics (native and Torch): a positive integer <= the source
list length; the last group may be shorter than `mrhs_batch` (the report
exposes `batch_sizes`).  `mrhs_batch=1` keeps independent per-source runtime
transactions (`mode="single_source_fallback"`,
`batch_grouping="independent_single_source_transactions"`); `mrhs_batch > 1`
opens one persistent `QcuSession` per group (`mode="mrhs_shared_setup"`,
`batch_grouping="shared_qcu_session_per_group"`), so a 48-source list with
`batch=12` performs 4 grouped sessions while `batch=1` performs 48 independent
transactions.  On CUDA the group also initializes a persistent native
`LatticeCloverMultigrid` object once via
`applyCloverMultigridPreconditionerInitQcu`; for c128 two-level mixed
hierarchies it runs the fused multi-RHS entry
`applyCloverMultigridMultiRhsQcu` described above (`native_multi_rhs_kernel=True`,
fused fine kernels over a native tile, batched Wilson halo send/recv, compact
Clover, and batched coarse BiCGStab dots/vector/dslash/halo), while
unsupported configurations use `applyCloverMultigridGroupSolveQcu` per source
(`rebind_rhs` refreshes RHS pointers and resets per-RHS state/statistics while
reusing the hierarchy, fine64 mirror and coarse workspace,
`native_multi_rhs_kernel=False`,
`batch_kernel_granularity="per_source_single_rhs"`).  The object is released
with `applyCloverMultigridPreconditionerEndQcu` at group end.  KUPL retains the
session-grouped per-source `applyCloverMultigridQcu` path (no persistent full
solver entry).  Per-source reports
include `iterations`, `vcycles`, `relative_residual` (the native
full-operator residual gate parsed from the log when present,
`residual_source="native_full_residual_gate"`; otherwise independent
`applyCloverDiracQcu` fallback,
`residual_source="independent_applyCloverDiracQcu"`),
`native_full_relative_residual` (parsed from the native
`clover_multigrid.log` delta), `preconditioner_gate_events`, `stop_reason` and
`native_residual`; evidence is synchronized across ranks with MPI broadcast.
`mrhs.tune_solver(source, repeat=, budget=, cache=,
use_cache=, log=)` runs the 11-candidate outer/mu_pre/mu_post sweep with real
solves on the active hierarchy, ranks candidates by MPI-MAX wall time, stores
the winner in the `pyqcu.tools.tune` JSON/profile/record files, and applies it
to subsequent solves.

### `pyqcu.matvec` — three-backend full Wilson-Clover dslash

Interface mirrors `mrhs`: lists `local_fermion_out_list_in_SCxyzt` /
`local_fermion_in_list_in_SCxyzt`, gauge `local_gauge_in_CCDxyzt`, `grid_size`,
`whole_lat_size`, `matvec_batch`, `backend`, `mass`, `csw`, `kappa`, `u_0`,
`boundary_phase` or `t_boundary`.  The operator applied is the full
Wilson-Clover operator `I + T - (kappa/u_0)·hopping` on `[S=4,C=3,x,y,z,t]`.

- `backend="torch"` (default/`auto`/`reference`): public Torch operator;
  `matvec_batch > 1` uses the fused batch hopping/sitting path and records
  `batched_kernel=True`, `mode="matvec_batch"`; `matvec_batch=1` records
  `single_field_fallback`.
- `backend="cuda"` (alias `dcu`): requires CUDA/DCU tensors and even local
  extents; builds Clover terms/inverses and uses the persistent runtime
  session calling CUDA `applyCloverDiracQcu` on parity-compact fields
  (`[2,4,3,X,Y,Z,T/2]`).  A batch is issued field-by-field on one session.
- `backend="kupl"`: requires CPU tensors and even local extents; calls the
  KUPL `applyCloverDiracQcu` C ABI wrapper, which is a thin adapter around the
  existing `LatticeSet::clover_full_apply` (no new kernel).  The wrapper adds
  one CUDA-compatible name to KUPL (52 symbols total after the 2026-12-21
  fused multi-RHS batch entries and the 2026-12-22 physical A-version
  prolong/restrict, coarse A-solve, group solve, persistent V-cycle, and
  tagged transition stencil builder; full CUDA ABI parity, 0 CUDA-only).
  The KUPL fused multi-RHS kernels also support multi-rank execution,
  c128/c64 mixed coarse hierarchies, and the fine64 mirror.
- Native backends assume `u_0 == 1`; a non-unit `u_0` fails closed.

### `pyqcu.laplace_matvec` — three-backend 3D gauge-covariant Laplacian

Field layout `[C=3, x, y, z]` (colour only; no spin/time/parity), gauge layout
`[3, 3, 3, x, y, z]`, `whole_lat_size` 3D (or 4D with `grid[3]==1`),
`matvec_batch` divisor.  Operator:
`L x(n) = 6 x(n) - Σ_{μ=x,y,z}[U_μ(n)x(n+μ) + U_μ(n-μ)†x(n-μ)]`.

- `backend="torch"`: batched einsum with MPI face exchange on the three
  spatial axes and optional spatial `boundary_phase` (`+1/-1` per direction;
  the t component is accepted and unused by a 3D operator).
- `backend="cuda"` / `"kupl"`: native `applyLaplacianQcu` through a persistent
  `NativeLaplacianSession`; pure periodic spatial boundaries (non-periodic
  spatial phase fails closed).  Batches issue field-by-field on one session.
- `last_report` includes `operator="laplacian_3d"`, `mode`, `matvec_batch`,
  `batch_count`, `source_count`, timings and `batched_kernel`.

### `pyqcu.laplace_eigen` — three-backend multi-batch eigenpair solver

Output list `local_laplace_eigen_out_list_in_ECxyz` (keyword alias
`local_laplace_eigen_out_list_in_Cxyz`): either per-batch tensors
`[n_conv, 3, x, y, z]` or per-field `[3, x, y, z]` tensors grouped
`(batch, eigen)` with the eigen index fastest.  Optional start list
`local_laplace_eigen_in_list_in_Cxyz` (one per batch/field) or `v0`; otherwise
a deterministic seeded local random start per batch/rank.  Parameters:
`laplace_eigen_batch` divisor of batch count, `backend`, `n_conv`, `ncv`,
`tol`, `atol`, `spectrum` (`lowest`/`highest`), `max_iter`, `deflation_shift`,
`seed`, `v0`, `boundary_phase`/`t_boundary`.  It uses a global MPI-reduced
Lanczos with full reorthogonalization, explicit deflation (`A + σ Σ u u†`) and
independent true residuals under the original operator.  `last_report` records
per-batch `evals`, `true_residuals`, `accepted`, `converged`, `status`,
`iterations`, `matvecs`, `lanczos_steps`, `orthonormality_error` and
`deflation_shift`.  Native `cuda`/`kupl` use the persistent Laplacian session
and are spatially periodic.

### `pyqcu.stout_smear` — three-backend multi-field stout smearing

Lists `local_gauge_out_list_in_CCDxyzt` / `local_gauge_in_list_in_CCDxyzt`
with gauge layout `[3, 3, 4, x, y, z, t]`, `whole_lat_size`, `grid_size`,
`stout_smear_batch` divisor, `backend`, `nstep`, `rho`, `dir_ignore` (`0..3`
exclude that direction, anything else selects 4D), `staple_convention`
(`"quda"` default gauge-covariant, `"legacy"` historical only) and optional
`support_parallel` (defaults to `grid_size` product > 1; explicitly disabling
it on a multi-rank grid fails closed).  `nstep=0` copies input through to the
distinct output tensor.  Native `cuda`/`kupl` require an even local time extent;
CUDA distributed grids additionally require even local extents and even rank
origins (same constraints as the direct CUDA wrapper).  Input and output
gauge tensors must not alias.  `last_report` records backend, `mode`,
`stout_smear_batch`, `batch_count`, `source_count`, `nstep`, `rho`,
`dir_ignore`, `staple_convention`, `support_parallel` and per-field rows.

### Production layout helpers (`pyqcu.get_*`, `pyqcu.save_*`)

All helpers are lazy-exported from `pyqcu`, preserve Torch tensors/device where
the production path is Torch (NumPy accepted as a convenience), never mutate
inputs, and never use CuPy or `pyqcu.testing`.  Root names carry an explicit
`_in_<layout>` suffix:

| function | conversion / side effect |
|---|---|
| `get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC` | LIME/QIO `[T,Z,Y,X,D,C,C]` (or QDP `[D,T,Z,Y,X,3,3]`, or `.lime` path read via a rank-local mmap slab) → local `[C,C,D,x,y,z,t]` |
| `get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT` | global HDF5/array gauge `[C,C,D,X,Y,Z,T]` (or HDF5 path reading only the local slab) → local `[C,C,D,x,y,z,t]` |
| `get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt` | gather local gauge blocks → global `[C,C,D,X,Y,Z,T]` |
| `get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT` | slice global fermion `[S,C,X,Y,Z,T]` → local `[S,C,x,y,z,t]` |
| `get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt` | gather local fermion output(s) → global `[S,C,X,Y,Z,T]` (container preserved; root result) |
| `get_whole_fermion_in_SCXYZT_from_local_fermion_in_SCxyzt` | same gather for input fields |
| `get_local_fermion_out_list_in_SCxyzt_from_whole_fermion_out_in_SCXYZT` | slice a global field/stack into per-rank local list |
| `get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX` | global `[C,Z,Y,X]` / legacy `[Z,Y,X,C]` / `.npy` (mmap, local slice before transpose) / list → local `[C,x,y,z]` (list preserved) |
| `get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt` | local four-spin output list `(source,eigen,spin)` + local eigenvectors `[C,x,y,z]` → local partial perambulator `[spin,spin,eigen,source]` |
| `get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN` | `MPI.Allreduce(SUM)` local partial perambulators → global `[spin,spin,eigen,source]` on root |
| `save_local_perambulator_in_SSEN_to_npy_whole_perambulator_in_SSEN` | reduce + atomically write global `.npy` (root only) |
| `save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN` | reduce + atomically write HDF5 dataset `data` (`pyqcu.perambulator.v1`, `[spin,spin,eigen,source]`) |
| `get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt` | full `refer/sush` per-time perambulator: local outputs `(source_eigen, spin_slot)` + per-local-time sink eigenvectors → local `[t_local, spin_out, spin_in, eigen_sink, eigen_source]` |
| `get_whole_perambulator_in_TSSEE_from_local_perambulator_in_tSSEE` | gather/reduce local `tSSEE` → global `[T, spin, spin, eigen_sink, eigen_source]` on root |
| `save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE` | gather/reduce + atomic global `.npy` (`TSSEE`) |
| `save_local_perambulator_in_tSSEE_to_hdf5_whole_perambulator_in_TSSEE` | gather/reduce + atomic HDF5 dataset (`[T,spin,spin,eigen_sink,eigen_source]`) |
| `get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt` | stack exactly 12 homogeneous point-source solution fields → local propagator `[12, spin_sink=4, color_sink=3, x, y, z, t]` (`12SC`; source component `spin_src*3+color_src`) |
| `get_whole_propagator_in_12SCXYZT_from_local_propagator_in_12SCxyzt` | gather local 12SC propagators → global `[12,4,3,X,Y,Z,T]` on root |
| `save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT` | gather + atomic global `.npy` |
| `save_local_propagator_in_12SCxyzt_to_hdf5_whole_propagator_in_12SCXYZT` | gather + atomic HDF5 dataset (`pyqcu.propagator.v1`, `[source_component,spin,color,x,y,z,t]`) |

Layout distinctions, deliberately kept separate:

- `SSEN` is the single-source-time/single-sink-time partial perambulator
  `[spin_out, spin_in, eigen, source]`.
- `tSSEE` / `TSSEE` is the complete `refer/sush` distillation perambulator
  retaining **all sink times** and both sink/source eigen axes
  `[T, spin_out, spin_in, eigen_sink, eigen_source]`.
- `12SC` is the `refer/huzc` 12-point-source full propagator
  `[source_component, spin_sink, color_sink, x, y, z, t]`; it is not a
  perambulator and performs no eigenvector contraction.

Local partial contractions are reduced before file writing; writers use a
unique temporary file + `os.replace` and only the root rank publishes the
path.  `source_time` may be global (with `whole_lat_size`/`grid_size`) or
local; `_spatial_geometry` accepts a 4D grid with `grid[3] > 1` (t-split).

### Extended root helper set (2026-12-20)

The root production helper surface grew from 20 to **87** lazy shortcuts
(4.35×): the 20 original helpers above plus **67** new helpers mined from the
historical production scripts (`refer/huzc/unified_solver_common.py`,
`compare_solutions.py`, `make_point_source.py`,
`make_laplace_eigen_source.py`, `refer/sush` and the QUDA comparison runners).
All 67 are implemented in `pyqcu/production.py`, exported from
`pyqcu.__all__` lazily, validate inputs, preserve Torch/NumPy container type
and device where applicable, and write files atomically.

**Geometry / rank (4)**

| function | result |
|---|---|
| `get_rank_coord_in_xyzt_from_rank` | C-order 4D process coordinate of an MPI rank |
| `get_rank_from_grid_coord_in_xyzt` | inverse rank from a 4D process coordinate |
| `get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size` | `whole // grid` extents with divisibility checks |
| `get_local_starts_in_xyzt_from_whole_lat_size_and_grid_size` | this rank's global `(x0,y0,z0,t0)` origin |

**Layout conversions (14)**

| conversion pair | layouts |
|---|---|
| `get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_TZYXSCC` / `get_whole_gauge_in_TZYXSCC_from_whole_gauge_in_CCDXYZT` | SciDAC payload `[T,Z,Y,X,D,C,C]` ↔ canonical `[C,C,D,X,Y,Z,T]` |
| `get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DTZYXCC` / `get_whole_gauge_in_DTZYXCC_from_whole_gauge_in_CCDXYZT` | QDP `[D,T,Z,Y,X,C,C]` ↔ canonical |
| `get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DPTZYXCC` / `get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT` | PyQUDA/QUDA `[D,P,T,Z,Y,X/2,C,C]` ↔ canonical (checkerboard `(x+y+z+t)%2`) |
| `get_whole_fermion_in_SCXYZT_from_whole_fermion_in_TZYXSC` / `get_whole_fermion_in_TZYXSC_from_whole_fermion_in_SCXYZT` | QDP `[T,Z,Y,X,S,C]` ↔ canonical `[S,C,X,Y,Z,T]` |
| `get_whole_fermion_in_SCXYZT_from_whole_fermion_in_PTZYXSC` / `get_whole_fermion_in_PTZYXSC_from_whole_fermion_in_SCXYZT` | PyQUDA/QUDA `[P,T,Z,Y,X/2,S,C]` ↔ canonical |
| `get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt` / `get_gauge_in_CCDxyzt_from_parity_split_gauge_in_PCCDxyzt` | native fold-compact `[P,C,C,D,x,y,z,t/2]` ↔ canonical (same convention as `tools.oooxyzt2poooxyzt`, NumPy/Torch) |
| `get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt` / `get_fermion_in_SCxyzt_from_parity_split_fermion_in_PSCxyzt` | native fold-compact `[P,S,C,x,y,z,t/2]` ↔ canonical |

**LIME / NPY / HDF5 I/O and local slices (17)**

| function | behavior |
|---|---|
| `get_lime_metadata_in_xyzt_from_lime_file` | dims + `csw` / `reference_mass` |
| `get_lime_checksum_from_lime_file` | stored SciDAC checksum record or `None` |
| `get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC` | whole LIME read (shipped mmap reader) → NumPy canonical |
| `save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC` | atomic LIME write (`csw`/`reference_mass` metadata) |
| `get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT` / `save_whole_gauge_in_CCDXYZT_to_npy_gauge_in_CCDXYZT` | canonical gauge `.npy` read/atomic write |
| `get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT` / `save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT` | canonical gauge HDF5 dataset read/atomic write |
| `get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT` / `save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT` | canonical fermion `.npy` read/atomic write |
| `get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT` / `save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT` | canonical fermion HDF5 dataset read/atomic write |
| `get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT` | slice a global gauge array/tensor (or HDF5 path) to local block |
| `save_local_gauge_in_CCDxyzt_to_npy_whole_gauge_in_CCDXYZT` / `save_local_gauge_in_CCDxyzt_to_hdf5_whole_gauge_in_CCDXYZT` | gather local gauge blocks and atomically write global file on root |
| `save_local_fermion_in_SCxyzt_to_npy_whole_fermion_in_SCXYZT` / `save_local_fermion_in_SCxyzt_to_hdf5_whole_fermion_in_SCXYZT` | gather local fermion blocks and atomically write global file on root |

**Eigenvector lists and `ECxyz` (10)**

| function | behavior |
|---|---|
| `get_local_eigen_list_in_Cxyz_from_whole_eigen_list_in_CXYZ` | slice global `[3,X,Y,Z]` list/stack → local `[3,x,y,z]` list |
| `get_whole_eigen_list_in_CXYZ_from_local_eigen_list_in_Cxyz` | MPI `Gatherv` local eigen lists → global list on root (grid_t=1) |
| `save_local_eigen_list_in_Cxyz_to_npy_whole_eigen_list_in_CXYZ` / `save_local_eigen_list_in_Cxyz_to_hdf5_whole_eigen_list_in_CXYZ` | gather + atomic stacked write `[N,3,X,Y,Z]` |
| `get_whole_eigen_list_in_CXYZ_from_npy_eigen_list_in_CXYZ` / `get_whole_eigen_list_in_CXYZ_from_hdf5_eigen_list_in_CXYZ` | read stacked `[N,3,X,Y,Z]` as a list |
| `save_whole_eigen_list_in_CXYZ_to_npy_eigen_list_in_CXYZ` / `save_whole_eigen_list_in_CXYZ_to_hdf5_eigen_list_in_CXYZ` | atomic stacked eigen-list write |
| `get_local_laplace_eigen_list_in_Cxyz_from_local_laplace_eigen_in_ECxyz` | split `[n_conv,3,x,y,z]` → list of `[3,x,y,z]` |
| `get_local_laplace_eigen_in_ECxyz_from_local_laplace_eigen_list_in_Cxyz` | stack local `[3,x,y,z]` list → `[n_conv,3,x,y,z]` |

**Spatial gauge slices and sources (6)**

| function | behavior |
|---|---|
| `get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t` | `[3,3,4,X,Y,Z,T]` at `global_t` → `[3,3,3,X,Y,Z]` |
| `get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t` | local gauge at `local_t` → local `[3,3,3,x,y,z]` |
| `get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color` | deterministic point source; `spin`/`color` optional selection |
| `get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color` | wall source on one time slice |
| `get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype` | deterministic Gaussian complex source |
| `get_whole_laplace_eigen_source_in_SCXYZT_from_whole_laplace_eigen_in_CXYZ_and_spin_time` | embed `[3,X,Y,Z]` eigenvector into a spin-projected source at `time` |

**Spin basis, momentum, gamma, boundary, checks (10)**

| function | behavior |
|---|---|
| `get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V` | rotate spin axis by `V` (`out = V @ in`, historical `compare_solutions.apply_spin`) |
| `get_fermion_in_SCXYZT_from_spin_basis_transformed_fermion_in_SCXYZT_and_V` | inverse for unitary `V` (`V† @ in`) |
| `get_momentum_modes_in_pxyz_from_Q2` | integer `(px,py,pz)` triples, `include_momentum.get_pmodes` order mapped to standard pxyz |
| `get_momentum_phase_in_zyx_from_pxyz_and_lat_size` | `exp(-2πi p·x/L)` in `[Z,Y,X]` with optional global origin |
| `get_gamma_matrix_in_SS_from_gamma_index` | index 0..15 (`include_phys.gamma`/`lattice.gamma` basis, 15 = gamma5) |
| `get_boundary_phase_in_xyzt_from_t_boundary` | `t_boundary ±1` → `(1,1,1,±1)` |
| `get_boundary_phase_word_from_boundary_phase` | four-direction phase → 4-bit ABI word |
| `get_sha256_from_file` | streamed SHA-256 hex digest |
| `get_norm2_in_SCXYZT_from_fermion_in_SCXYZT` | squared L2 norm (Torch/NumPy) |
| `get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT` | `||a-b|| / max(||b||, 1e-300)` |

**Perambulator / propagator readers (6)**

| function | behavior |
|---|---|
| `get_whole_perambulator_in_SSEN_from_npy_whole_perambulator_in_SSEN` / `..._from_hdf5_...` | read `[spin,spin,eigen,source]` (validates square spin axes) |
| `get_whole_perambulator_in_TSSEE_from_npy_whole_perambulator_in_TSSEE` / `..._from_hdf5_...` | read `[T,spin,spin,eigen_sink,eigen_source]` |
| `get_whole_propagator_in_12SCXYZT_from_npy_whole_propagator_in_12SCXYZT` / `..._from_hdf5_...` | read `[12,4,3,X,Y,Z,T]` |

Tests: `pyqcu/testing/python/test_production_helpers_extended.py` (roundtrips,
error checks, LIME/HDF5/NPY, sources, spin/momentum/gamma, readers) and the
4-rank branch of `pyqcu/testing/python/new_facades_mpi.py` (geometry,
localization/gather, conversions, parity, spatial gauge, eigen gather, gather
I/O).


## Tune default

Autotune is **off by default** since 2026-12-20: `PYQCU_TUNE` unset/`0/false/
off/no` disables it; set `PYQCU_TUNE=1/true/on/yes` to enable.  The explicit
`python -m pyqcu.tools.solver_tune` CLI is unaffected, while
`solve_case.py --tune-solver` is also off unless requested.

## Non-regression references

`refer/sush/runs/perambulator_L24_L32-qcu.py`
and `refer/huzc/runs/main_pion_C2-qcu.py` are complete PyQCU replacements
for the corresponding PyQUDA reference scripts, using the shipped facades and
helpers above.  `pyqcu/testing/quda/compare_new_facades.py` compares `stout`,
`matvec`, `laplace`, `laplace_eigen` and `mrhs` against PyQUDA/QUDA on the same
canonical inputs (with the measured `V` spin-basis matrix for the
Wilson/Clover sectors and the exact `6×` Laplacian normalization); its
`comparison.json` is the machine-readable evidence.

### 2026-12-21 same-library L24 solver/batch sweep and packaging fix

Library sha256 `63a5b6489dee0cc9d4959c6eb7801929a366748434d40506667dfbfc65d04d16`
(grid `1 1 1 2`, mg `4 4 4 4`, c128 + coarse-c64 + fine64, in-run MG hierarchy,
tune cache worktree `data/refer_runs/huzc/L24/qcu_tune.json`, winner `fgmres-mu10`).
Halo copy-stream overlap + merged per-direction halo MPI messages cover the fused
multi-RHS Wilson batches and supersede the earlier v9 library (`...b24c...`,
133.148 s) numbers for current conclusions.

- **MG fused batch=12, full 48-source 4-slice (job 76262256, 1 node / 2 tasks /
  2 CPU / 2 DCU, Elapsed 00:03:43)**: solve slices 25.700421 / 26.510051 /
  26.767590 / 26.036659 s = **105.014721 s**; iterations 33–37; native full
  residuals 3.58e-9–5.59e-9 (all <=1e-8 PASS).  Output
  `data/refer_runs/huzc/L24/qcu_mg_new_b12`, log
  `refer/huzc/runs/huzc_L24_qcu_mg_new_b12.log`.
- **MG batch=1 same library/config, full 48-source (job 76262435, Elapsed
  00:04:22)**: solve slices 36.088486 / 37.030757 / 36.648424 / 36.620995 s =
  **146.388662 s**, iterations 33–39, residuals 3.42e-9–5.54e-9 PASS,
  `native_multi_rhs_kernel=False`.  **mrhs batching acceleration on MG =
  146.388662 / 105.014721 = 1.394× (+39.4%)**.
- **MG 12-source t0 batch sweep** (`PYQCU_MRHS_TILE=4`): b1 36.088 s (from
  full), b2 27.126 s, b3 26.454 s, b4 26.109 s, b6 25.920 s, b12 25.700 s;
  growth saturates at native width B=4.
- **Standalone c128 Clover BiCGStab**: nonfused batch=12 full 48-source
  baseline solve 282.185 s (t0 71.292 s, job 76263401, current lib); same-library fused
  implementation (`applyCloverBistabCgMultiRhsQcu`, ABI 52 total / 10
  CUDA-only) t0 b2/3/4/6/12 = 81.709 / 80.395 / 81.505 / 82.679 / 84.999 s,
  all residuals <=1e-8 PASS, iterations ~574–791; smoke B=12 solution rel_l2
  ~2e-16.  Thus the standalone fused path is correct but currently ~0.83–0.87×
  the existing single-RHS standalone solver on this 12-single-component-point-
  source protocol; do not claim positive standalone mrhs acceleration.
- **MG vs standalone solver (48-source solve)**: MG fused batch=12 105.015 s
  versus standalone nonfused batch=12 282.185 s = **2.69× faster** (algorithm
  comparison, distinct from the 1.394× batching gain).
- **Mixed-precision standalone Clover BiCGStab** (`PYQCU_CLOVER_BISTABCG_MIXED=1`,
  batch=1, t0, job 76263304, Elapsed 00:01:19): per-source 3.987–6.883 s
  (median 4.681 s, mean 4.911 s; sum 58.935 s; script wall 59.485 s),
  iterations 582–791 (median 679, mean 673.8), residuals 4.16e-9–9.19e-9 PASS.
  Log `refer/huzc/runs/huzc_L24_qcu_bicg_mixed_b1_t0.log`.
- **Packaging build fix**: NVIDIA nvcc on GCC 12.4 libstdc++ failed parsing
  `<bits/stl_algo.h>` because CUDA `.cu` files explicitly included `<algorithm>`.
  Removed the include from `multigrid.cu`, `apply_multigrid_strict.cu` and
  `mrhs_multigrid.cu` (`std::min/max/copy/fill` come from `<vector>`/`<string>`
  via `<bits/stl_algobase.h>`) and set `CMAKE_CUDA_STANDARD 11` in
  `CMakeLists-nv.txt`.  The fix is included in PyPI `pyqcu-0.4.0` and later
  releases; local DTK 25.04.2 builds pass.  0.4.1 additionally guards the
  float rounding helpers in `multigrid_quda_setup.h` to DTK/AMDGPU
  (`__AMDGCN__`/`__HIP_PLATFORM_AMD__`) and uses standard
  `__fmul_rn`/`__fadd_rn`/`__fsub_rn`/`__fmaf_rn` intrinsics on NVIDIA,
  removing the `unknown asm constraint letter 'v'` build failure and the
  KUPL-only pip fallback (`logs/v20261222.txt` §9).


### Device-memory accounting across mrhs_batch (L24 2-DCU, 16 GiB/DCU, total 15.984 GiB)

Per-device peak is modeled from the exact fused workspace allocations (bytes are
freed at the end of each tile/group, so the logged `after_solve` delta only
captures the PyTorch stack cache that remains allocated; both are listed):

| solver / setting | chunk width (tile=4 MG, tile=12 standalone) | modeled extra peak GiB | modeled total used GiB | logged `after_solve` retained GiB |
|---|---:|---:|---:|---:|
| MG batch=1 (single-source fallback) | 1, no fused workspace | n/a | n/a | 0.0008 |
| MG batch=2 | 2 | 2.887 | 10.684 | 0.376 |
| MG batch=3 | 3 | 4.331 | 12.128 | 0.537 |
| MG batch=4 | 4 | 5.775 | 13.572 | 0.693 |
| MG batch=6 (chunks 4+2) | 4 | 5.775 | 13.572 | 0.693 |
| MG batch=12 (chunks 4+4+4) | 4 | 5.775 | 13.572 | 0.693 |
| standalone batch=2 | 2 | 1.315 | 7.672 | 0.343 |
| standalone batch=3 | 3 | 1.854 | 8.211 | 0.503 |
| standalone batch=4 | 4 | 2.393 | 8.750 | 0.659 |
| standalone batch=6 | 6 | 3.471 | 9.828 | 0.975 |
| standalone batch=12 | 12 | 6.704 | 13.061 | 1.925 |
| standalone nonfused batch=12 | 1 sequential | ~0 (persistent solver only) | n/a | 0.810 |

- MG fused model per RHS = 29 c128 vectors + 5 half-width float vectors
  (31.5 x n=2,654,208 complex128 = 1.246 GiB) + c128 halo (0.025 GiB) + fine64
  float halo (0.012 GiB) + coarse state (0.003 GiB) = 1.286 GiB, plus PyTorch
  in/out stack 4 x n complex128 = 0.158 GiB => 1.444 GiB per active RHS.
  `fixed used before solve` = 15.984 - 8.188 = 7.797 GiB.
- Standalone fused per RHS = 9 c128 vectors (0.356 GiB) + halo (0.025 GiB) +
  PyTorch stack (0.158 GiB) = 0.539 GiB; plus fixed 2 compact Clover matrices
  (6 x n complex128 = 0.237 GiB) => `0.539*B + 0.237` GiB per call.
  `fixed used before solve` = 15.984 - 9.627 = 6.357 GiB.
- The modeled peak at MG direct B=6 with tile=4 would be 16.46 GiB > 15.984 GiB,
  so `PYQCU_MRHS_TILE=4` is the safe default; tile 4 chunks fit with ~2.4 GiB
  headroom.  Standalone `batch=12` leaves ~2.9 GiB headroom.
- `mixed_precision` standalone batch=1 logged `after_solve` retained 1.435 GiB
  (c64 mirror/workspace cache; `after_tsrc` 1.479 GiB) and still fits; its
  per-source timings are in §13.3.  Versus the same-library c128 standalone
  t0 (`source_seconds` sum 71.146 s, mean 5.929 s; iterations mean 639.4), mixed
  precision per-source sum 58.935 s / mean 4.911 s is **1.207× faster** on the
  same 12 single-component point sources (iterations mean 673.8; all PASS).

**2026-12-23 T7 measurement status**: the 12-source single-time-slice T7
protocol (huzc point/wall 12SC, sush laplace-eigen 3 time slices x 4 spin =
12 sources; L24 2-rank, L32 4-rank, L48 8-rank; c128; stout 1/0.125; tol 5e-9;
acceptance 1e-8; QCU batches 1/4/8/12) completed all 18 L24 and all 18 L32
cells (36 cells; QCU 72 batch runs + QUDA 18 cells) with all independent true
residual gates passing (`max_true_residual` <= 6.30e-9) and all 27+27 CPU
comparisons (QUDA vs QCU and same-side cross-solver) passing (max rel_l2
1.06e-7 / 4.88e-8).  L48 remains blocked by 16 GB/DCU memory at the full 12-source protocol: after
fixing the distributed stencil-builder argument order (`window=8`,
`batch_size=PYQCU_MG_STENCIL_BATCH`, L48 uses 1 plus
`PYQCU_MG_STENCIL_NO_DUAL_BATCH=1`) and deferring source fields under
`--cpu-gauge`, L48 QCU point/default batch-1 setup completed (`mrhs_init`
151.1-165.6 s), but solve with 12+12 c128 source/output fields OOMed in
`lattice_clover_multigrid.h:5075`/`5071` with only 208 MB free
(log archived under `data/tmp/t7/logs_failed/L48_qcu_point_default_mg_b1.solve_oom.log`).
QUDA L48 point/default completed tuning/load_gauge/warmup/invert (true
residual <=4.92e-9) but OOMed in postprocessing `propagator_assemble` while
QUDA holds ~9.97 GiB.  Failed logs are archived under
`data/tmp/t7/logs_failed/`.

Per the user's 2026-12-23 temporary-compromise decision ("暂时妥协"), T7/T8
L48 cells use fewer source components and skip propagator postprocessing
(`--skip-postprocess` skips propagator assembly, contraction and save).
huzc QCU/QUDA and sush QUDA drivers gained `--source-count`; QCU huzc uses
4 sources batch 1, sush laplace-eigen uses `--t-list 0` (1 task = 4 spin
fields), and QUDA huzc uses 4 sources while QUDA laplace-eigen uses 4
(mixed), 2 (default_mg), or 1 (best_mg) spin sources as required by 16 GB
memory.  All 18 L48 cells (9 QCU + 9 QUDA) now pass their independent true
residual gate (max 6.07e-9; QUDA max 4.98e-9) and produce parsed logs; L48
rows are marked "temporary compromise" in
`docs/PyQCU_final_measurements_20261223.xlsx` (168940 bytes, sha256
`1d704f52...`; generated by `refer/huzc/collect_t7.py` +
`refer/huzc/make_final_workbook.py`).  Known L48 compromise OOM evidence:
QCU point/default 4-source batch4 (`mrhs_multigrid.cu:29`), QCU best-MG
fresh-tune followed by solve (`lattice_clover_multigrid.h:7462/7463`; cached
winner reruns pass), QUDA laplace default source4 and best source2 warmup
OOM; logs archived under `data/tmp/t7/logs_failed/`.  Full 12-source L48 and
post-solve propagator operations remain documented 16 GB/DCU memory gaps.
L48 has no CPU solution comparison because postprocessing/save is skipped;
L24/L32 retain all 54 solution comparisons.  T6 levels 2->3->4 total-time
trend remains an open item per user decision.  The workbook lists explicit
`source_count` and `solve_s_per_source = solve_s / source_count`; ratios are
computed only for same-source-count, same-protocol pairs (L48 laplace-eigen
default 4 vs 2 and best 4 vs 1 are marked UNALIGNED with blank ratio), and
full 12-source charts are separated from L48 compromise charts.  QUDA MG rows
use `--mrhs 1` while QUDA mixed_bicgstab rows use `--mrhs 6` (huzc) and the
QUDA MG reference is 2-level GCR+MG (`nvec=6`, `nu_post=8/16`); therefore
mixed_bicgstab being faster than MG in this matrix is a batching/config
asymmetry, not a solver-algorithm ranking.
