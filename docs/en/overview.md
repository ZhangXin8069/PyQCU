# Overview

This release is PyQCU 0.4.1.

PyQCU computes Wilson and Clover Dirac operators, stout/Wuppertal smearing,
Krylov solves, Legacy multigrid hierarchies, and 3D Laplacian eigenpairs on a
four-dimensional lattice. One Python process is one MPI rank. The same Python
program drives three kernels:

| `--kernel` | Runs on | Implementation |
|---|---|---|
| `torch-qcu` | CPU, NVIDIA GPU, Ascend NPU | PyTorch/CANN |
| `kupl-qcu` | CPU (x86_64 or aarch64) | independent C++17 MPI+OpenMP library |
| `cuda-qcu` | NVIDIA GPU / Hygon DCU | C++ CUDA/DCU library through a Cython bridge |

The Torch kernel is always available. KUPL and CUDA/DCU are optional native
libraries; `python -m pyqcu --json` reports whether each was found.

## What's new in 0.4.1

* **NVIDIA CUDA build fix**: the four float rounding helpers in
  `multigrid_quda_setup.h` (`qcu_mul_rn`, `qcu_add_rn`, `qcu_sub_rn`,
  `qcu_fma_rn`) now keep their DTK/AMDGPU inline asm only under
  `__AMDGCN__` / `__HIP_PLATFORM_AMD__`; NVIDIA nvcc uses the standard
  `__fmul_rn` / `__fadd_rn` / `__fsub_rn` / `__fmaf_rn` intrinsics, so
  `pip install` no longer fails with `unknown asm constraint letter 'v'` and
  no longer falls back to a KUPL-only wheel.  The DTK binary and the bitwise
  asset gate are unchanged (same library hash).
* **Validation**: the 0.4.0 gates still pass on the 0.4.1 tree (quick 30/30,
  docs examples 54 ok / 6 skipped / 0 failed, release_check 16/16); Torch/KUPL
  parity gaps remain tracked for the next stage.
* **Post-0.4.1 development snapshot (unreleased, main branch)**: KUPL adds
  physical prolong/restrict, A coarse solve, `GroupSolveQcu`, and the
  persistent `PreconditionerQcu` (52 KUPL declarations / 0 CUDA-only entries; tagged transition stencil
  builder and CUDA-vs-KUPL numerical cross-check PASS; fused multi-RHS
  supports multi-rank, c128/c64 mixed coarse, and fine64) and fixes KUPL MG
  iteration read-back.  The formal release
  remains PyPI 0.4.1 (46/6).

## What's new in 0.4.0

* **Fused multi-RHS kernels**: native CUDA fused batch kernels for the
  Legacy-MG group solve and standalone even-odd Clover BiCGStab (persistent
  preconditioner, batched halo exchange, batched coarse BiCGStab and
  restrict/prolong), Torch batched Legacy-MG driver/standalone batch, and KUPL
  native batch kernels with four new ABI entries (46 KUPL declarations, 6
  known CUDA-only).  `pyqcu.mrhs` reports `native_multi_rhs_kernel`,
  `fused_multi_rhs_kernel`, `native_rhs_tile`, and the batch scope; L24 2-DCU
  48-source MG solve dropped to 88.77 s (1.18x faster than the pre-fusion
  library).
* **C++ levels=3 transition builder**: the tagged Galerkin transition stencil
  and its inner null-basis/probe solve now run in CUDA C++ by default
  (`applyMultigridBuildTransitionStencilQcu`,
  `PYQCU_MG_TRANSITION_CPP` / `PYQCU_MG_TRANSITION_INNER_CPP` opt-outs),
  with a centre-block condition gate and recorded `stencil_backend` /
  `inner_solver` provenance; L32 block-2 build time dropped from 323 s to
  39-40 s.
* **MG in-run setup optimizations**: native cuBLAS bypass, device demux
  default, overlapped lonv local copy, single-stream distributed c64
  BiCGStab, null-builder probe reuse, fused dual-run stencil dslash,
  probe-source dedup with 2D `dual_null` grid, scalarized contract
  accumulators, and null/Clover AoS staging.  L24/L32 `stencil_seconds` are
  23.6% / 24.2% lower than the fed9 baseline (L24 setup 4.53 s, L32 setup
  10.83 s vs roughly 32 s / 50 s QUDA totals).
* **Bug fixes**: FGMRES restart `s[m]` reset, fine64 preconditioner
  cross-stream race (L32 NaN), coarse batch BiCGStab small-rho fallback,
  `#pragma optimize(5)` placement for fused kernels, `_SET_PTRS_LEGACY_LAYOUT_`
  in the KUPL path, and the CUDA packaging fix (no `<algorithm>` include in
  `.cu` files, `CMAKE_CUDA_STANDARD 11`; removes the GCC 12.4
  `bits/stl_algo.h` parse failure).
* **Known limitations (0.4.0; NVIDIA build fixed in 0.4.1)**: on NVIDIA GPUs the CUDA backend still fails
  to compile because `multigrid_quda_setup.h` uses DTK/AMDGPU inline asm
  (`v_fma_f32` with the `"v"` constraint), so `pip install` falls back to a
  KUPL-only wheel.  Torch and KUPL are not yet fully at parity with CUDA:
  six CUDA-only ABI entries at 0.4.0 (none on the current tree), Torch has no
  native fused multi-RHS kernels and slow MG setup, and KUPL fused mrhs supports multi-rank, mixed coarse, and fine64 (the L32 4-rank production test arms are
  recorded in the 2026-12-22 task book).
* **Validation**: quick port 30/30 PASS, docs examples 54 ok / 6 skipped /
  0 failed, KUPL/CUDA ABI gate 46 exports (6 known CUDA-only; 52/0 on the
  current tree), L8/L16
  three-backend parity, and L24 2-DCU / L32 4-DCU production measurements
  (default MG, best-MG, mixed-precision BiCGStab, tuned QUDA reference) with
  CPU solution comparison PASS.

## What's new in 0.3.1

* **Root-API documentation**: every user-facing guide, README and overview now
  uses the root shortcuts (`pyqcu.mrhs`, `pyqcu.matvec`, `pyqcu.laplace_matvec`,
  `pyqcu.laplace_eigen`, `pyqcu.stout_smear`, and root production helpers) as
  its runnable examples, with synchronized Chinese/English fenced code blocks.
* **Torch Legacy-MG gaps closed**: parity hierarchies now consume the shared
  33-tensor `lonv/hnn/hdg/sit` coarse cache (`coarse_assets`), and
  `LegacyMultigrid` exposes `outer_solver="fgmres"` — FGMRES(10) with
  native-style MR pre/post-smoothed V-cycle (`mu_pre=0, mu_post=20`).
* **Root `pyqcu.mrhs` expanded**: Torch `support_parity`, `outer="fgmres"`,
  `mu_pre/mu_post`, `coarse_assets`, and standalone `mixed_precision=True`;
  native `kupl`/`cuda` `levels=1` shared-setup Clover BiCGStab with optional
  `mixed_precision=True`, plus real native `levels>=2` Legacy multigrid (CUDA
  2-4 levels and multi-rank; KUPL 2 levels).
* **Cross-node validation**: 8 ranks over 2 nodes passed Torch, KUPL and CUDA
  facade comparisons, Laplacian eigenpairs, and native MRHS solves; 4-rank
  same-node facade gate and unit contracts passed.
* **Language convention**: first-party code comments/docstrings use English;
  docs/logs/skills remain Chinese-first; README and ReadTheDocs stay bilingual.
* **Audit ledger**: audited submodules carry the literal `[PASS-v20261220]`
  marker in `logs/v20261220.txt`; unaudited areas remain explicitly open.

## What's new in 0.3.0

* **Four-stage production facades** (`give -> init -> run -> end`): top-level
  `pyqcu.mrhs` (alias `dirac_mrhs`), `pyqcu.matvec` (alias `dirac_matvec`,
  `torch`/`cuda`/`kupl`), `pyqcu.laplace_matvec`, `pyqcu.laplace_eigen`, and
  `pyqcu.stout_smear`. Input/output lists are held by reference and may be
  replaced between `init()` and `end()`; `*_batch` divides the list length.
* **87 root production helpers** (lazy root exports): LIME/QDP/HDF5/NPY I/O,
  PyQUDA/QUDA parity layout conversions, rank/local/global gathers and atomic
  writes, Laplace eigen lists (`CXYZ/Cxyz/ECxyz`), spatial gauge slices,
  point/wall/random/eigen sources, spin-basis `V`, momentum modes/phases,
  gamma matrices, boundary phase words, norms/relative errors/SHA-256, and
  SSEN/tSSEE(TSSEE)/12SC readers (distinct perambulator/propagator forms).
* **Correctness and performance**: 8^3 x 16 c128 QUDA comparisons pass for
  stout (`~1.07e-14`), matvec (`~6e-16`), Laplacian `L = 6M` (`~1e-16`),
  Laplacian eigenpairs (`2.2e-13` eigenvalue, `4.4e-16` residual), and mrhs
  solutions (`1e-8`, solver tolerance 1e-8). Multi-rank 4-rank torch/KUPL/CUDA
  facade checks pass; L24x64 real-LIME CUDA production measurements are
  recorded in the 2026-12-20 task log.
* **Native fixes/optimizations**: CUDA Clover kernels now guard tail threads
  (`idx >= lat_xyzt`) for small local volumes; parity layout helpers cache
  checkerboard masks and accept preallocated `out=` buffers; the persistent
  native Laplacian session writes directly into caller outputs.
* **KUPL ABI**: thin `applyCloverDiracQcu` wrapper (reuses
  `LatticeSet::clover_full_apply`, no new kernel); 2026-12-21 added fused batch
  `applyCloverBistabCgMultiRhsQcu`, `applyCloverMultigridPreconditionerInitQcu`/
  `EndQcu`, and `applyCloverMultigridMultiRhsQcu`; 46 CUDA-compatible
  symbols and 6 CUDA-only at that time (52/0 on the 2026-12-22 tree).

## What's new in 0.2.0

* **Solver autotuning** (`python -m pyqcu.tools.solver_tune`): sweeps mixed-precision
  BiCGStab and Legacy multigrid configurations together with automatic 4D MPI grid
  decomposition, CUDA launch block size, and KUPL OpenMP threads; rejects failed or
  unvalidated candidates, enforces per-candidate timeouts and `min_wall_ms` pruning,
  and writes a JSON cache plus `pyqcu.solver.profile.csv` / `pyqcu.solver.record.csv`.
* **Runtime CUDA block size**: `PYQCU_CUDA_BLOCK_SIZE` selects a power-of-two launch
  block size in `[16,256]` at runtime for production kernels; Strict and fixed
  wide kernels keep their compile-time bounds.
* **Shared tune engine**: timeout, `min_wall_ms`, CSV profile/record sidecars, and
  `time_key` support are available to any backend through `pyqcu.tools.tune`.

See {doc}`production` for the CLI examples and {doc}`install` for the environment
variables.

## Root shortcut example

All five production facades and the production layout helpers are exported
directly on the top-level package.  They follow the same four-stage lifecycle
`give(...) -> init() -> run() -> end()`; input/output lists are held by
reference and may be replaced between `init()` and `end()`:

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
smeared = [torch.zeros_like(U)]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=[U],
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    stout_smear_batch=1, backend="torch", nstep=1, rho=0.125,
)
smear.init()
smear.run()
smear.end()
field = torch.randn((4, 3, *lat), dtype=dtype, device=device)
image = [torch.zeros_like(field)]
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=image,
    local_fermion_in_list_in_SCxyzt=[field],
    local_gauge_in_CCDxyzt=smeared[0],
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=0.05, csw=1.160920226, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
assert pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(image[0]) > 0.0
assert float((smeared[0] - U).abs().max()) > 0.0
```

## Root shortcut API

Every production entry point is a top-level shortcut on `pyqcu` with the
uniform four-stage lifecycle `give(...) -> init() -> run() -> end()`.  Input
and output tensors stay caller-owned; the facade holds the lists by reference
and `run()` reads their current contents, so inputs/outputs may be replaced
between `init()` and `end()`.

| Shortcut | Purpose |
|---|---|
| `pyqcu.mrhs` / `pyqcu.dirac_mrhs` | shared-setup multi-RHS Legacy multigrid solve (`torch` full/parity with batched Torch operator/Krylov; native `levels=1` standalone Clover BiCGStab; `outer="bicgstab"|"ca-gcr"|"fgmres"`; `mixed_precision=True`; CUDA/KUPL fused multi-RHS entries (multi-rank, mixed coarse, fine64), with honest per-source fallback otherwise) |
| `pyqcu.matvec` / `pyqcu.dirac_matvec` | full Wilson-Clover dslash, `backend="torch"|"kupl"|"cuda"` |
| `pyqcu.laplace_matvec` | 3D gauge-covariant Laplacian, three backends |
| `pyqcu.laplace_eigen` | multi-batch 3D Laplacian eigenpairs, three backends |
| `pyqcu.stout_smear` | multi-gauge stout smearing, three backends |

The 87 root production helpers (`pyqcu.get_*` / `pyqcu.save_*`) cover
LIME/QDP/PyQUDA/HDF5/NPY I/O, parity/layout conversion, local/global gathers,
rank geometry, sources, spatial gauge slices, Laplace eigen lists,
perambulators (`SSEN`, `tSSEE`/`TSSEE`) and 12SC propagators, spin-basis `V`,
momentum phases, gamma matrices, boundary phases, norms and file hashes.

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(b)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=1, dof=(12,), min_size=2, t_boundary=-1, seed=7,
)
solver.init()
solver.run()
solver.end()
residual = [torch.zeros_like(b)]
mv = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=residual,
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
mv.init()
mv.run()
mv.end()
difference = residual[0] - b
assert math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(difference)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(b)) < 1e-4
```

See {doc}`quickstart`, {doc}`production` and {doc}`usage` for complete root
examples across Torch, KUPL and CUDA/DCU.

## Data layout

Tensors are channel-first with the four spacetime axes last:

| Object | Shape |
|---|---|
| Gauge field | `[3, 3, 4, X, Y, Z, T]` |
| Fermion field | `[4, 3, X, Y, Z, T]` |
| Clover term | `[4, 3, 4, 3, X, Y, Z, T]` |
| Parity-split field | `[2, 4, 3, X, Y, Z, T/2]` |

Ward indices are negative (`wards["x"] == -4`, `wards["t"] == -1`) so they
remain valid when a tensor carries extra prefix axes.

`kappa = 1 / (2 * mass + 8)` and `csw` are independent. For complex128 fields
pass `kappa` as a Python float or a `float64` scalar; a default float32 tensor
scalar rounds the Clover coefficient.

## Verify the installation

```bash
python -m pyqcu           # version, paths, backend availability
python -m pyqcu --json    # machine-readable
python -m pyqcu --selftest
```

`--selftest` solves a small system on every available kernel. A missing KUPL
or CUDA library is reported as `SKIP`, not as a failure.

## Next

* {doc}`acknowledgements` — reference codes, workflows and open-source software.
* {doc}`quickstart` — install, first run, expected output.
* {doc}`production` — complete cuda-qcu / kupl-qcu, real multigrid and MRHS programs.
* {doc}`usage` — unified solver calls, file I/O and multi-rank execution.
* {doc}`solvers` — solver selection and exact call signatures.
* {doc}`install` — native builds and environment variables.
* {doc}`troubleshooting` — common failures and fixes.
