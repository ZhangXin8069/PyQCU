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

## Production four-stage facade: `pyqcu.mrhs`

`pyqcu.mrhs` is the stateful production wrapper for repeated source groups on
one unchanged gauge/hierarchy.  It is a **shipped** top-level class (never
imports `pyqcu.testing`); the current implementation uses the public Torch
Legacy-MG backend (`pyqcu.torch.solver.LegacyMultigrid`) and rejects native
`backend="cuda"/"kupl"` fail-closed until their shared asset builders are in
the shipped package.

```python
import pyqcu

m = pyqcu.mrhs()
m.give(
    local_fermion_out_list_in_SCxyzt=outputs,   # list, [S,C,x,y,z,t]
    local_fermion_in_list_in_SCxyzt=inputs,     # list, [S,C,x,y,z,t]
    local_gauge_in_CCDxyzt=gauge,               # [C,C,D,x,y,z,t]
    whole_lat_size=(24, 24, 24, 64),
    grid_size=(1, 1, 1, 4),
    qcu_verbose=0, mrhs_verbose=0,
    mrhs_batch=2,                               # divisor of len(inputs)
    backend="torch", mass=-0.277, csw=1.160920226,
    atol=5e-9, acceptance_atol=1e-8, max_iter=5000,
    levels=2, dof=(12, 20), mg_grid=(4, 4, 4, 4),
)
m.init()                                        # solver init + MG hierarchy setup
m.run()                                         # solve current inputs -> outputs in place
# Replace Python data objects by reference (no copy into mrhs):
m.local_fermion_in_list_in_SCxyzt = next_inputs
m.local_fermion_out_list_in_SCxyzt = next_outputs
m.run()                                         # same hierarchy, rerun
m.end()                                         # release intermediates, NOT given data
```

- `give` enforces the exact layout/shape/contiguity/dtype/device form and
  stores the list and tensor objects **by reference**; it never copies input
  tensors.  `mrhs_batch` must divide the number of input sources; `1` disables
  MRHS grouping and runs the single-source fallback path (`mode=
  "single_source_fallback"`).  Invalid updates are rejected on `run`.
- `init()` takes no arguments and maps to solver init + MG setup.
- `run()` reads the current `local_fermion_in_list_in_SCxyzt` and
  `local_fermion_out_list_in_SCxyzt` attributes fresh, writes solutions in
  place into the caller-provided output tensors and records
  `m.last_report` (`mode`, `batch_count`, per-source timings/iterations).
- `end()` releases solver/hierarchy intermediates; it never clears or frees
  the tensors/lists passed to `give()` (gauge, inputs, outputs remain owned by
  the caller).

### Production layout helpers (`pyqcu.get_*`)

All helpers below are lazy-exported from `pyqcu`, work with Torch tensors where
the production path is Torch (preserving device/dtype) with NumPy accepted as a
convenience, and never use CuPy or `pyqcu.testing`:

| function | conversion |
|---|---|
| `get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC` | LIME/QIO gauge `[T,Z,Y,X,D,C,C]` (or QDP `[D,T,Z,Y,X,3,3]`, or a `.lime` path) → rank-local canonical `[C,C,D,x,y,z,t]` |
| `get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT` | global HDF5/array gauge `[C,C,D,X,Y,Z,T]` (or HDF5 path) → rank-local `[C,C,D,x,y,z,t]` |
| `get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt` | gather local gauge blocks to global `[C,C,D,X,Y,Z,T]` |
| `get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT` | slice global fermion `[S,C,X,Y,Z,T]` → local `[S,C,x,y,z,t]` |
| `get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt` | gather local fermion output(s) `[S,C,x,y,z,t]` → global `[S,C,X,Y,Z,T]` (list preserved; root result) |
| `get_whole_fermion_in_SCXYZT_from_local_fermion_in_SCxyzt` | same gather for input fields |
| `get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX` | global `[C,Z,Y,X]`/legacy `[Z,Y,X,C]` or `.npy` (or a list/stacked array of eigenvectors) → local `[C,x,y,z]` (list preserved) |
| `get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt` | local four-spin output list `(source,eigen,spin)` + local eigenvectors `[C,x,y,z]` list/array → local partial perambulator `[spin,spin,eigen,source]` (Torch complex128 on device, NumPy fallback) |
| `get_whole_perambulator_in_SSEN_from_local_perambulator` | `MPI.Allreduce(SUM)` local partial perambulators → global `[spin,spin,eigen,source]` on root |
| `write_whole_perambulator_npy_from_local_perambulator` | reduce + atomically write one global `.npy` (`root` only) |
| `write_whole_perambulator_hdf5_from_local_perambulator` | reduce + atomically write HDF5 dataset `data` (`pyqcu.perambulator.v1`, `[spin,spin,eigen,source]`) |
| aliases | `local_fermion_out_list_to_local_perambulator`, `local_perambulator_to_whole_perambulator_npy`, `local_perambulator_to_whole_perambulator_hdf5` |

The perambulator contraction is `P[i,j,e,s] = Σ_{x,y,z,c} conj(phi[e,c,x,y,z])
· psi[s,e,j][i,c,x,y,z,t_src]`, matching the reference perambulator convention;
`source_time` may be global (when `whole_lat_size`/`grid_size` are given) or
local.  Local partial contractions must be reduced before file writing; file
writes use unique temporary files + `os.replace` and only the root rank writes.

## Tune default

Autotune is **off by default** since 2026-12-20: `PYQCU_TUNE` unset/`0/false/
off/no` disables it; set `PYQCU_TUNE=1/true/on/yes` to enable.  The explicit
`python -m pyqcu.tools.solver_tune` CLI is unaffected, while
`solve_case.py --tune-solver` is also off unless requested.
