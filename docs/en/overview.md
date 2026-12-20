# Overview

This release is PyQCU 0.3.0.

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
  `LatticeSet::clover_full_apply`, no new kernel); 42 CUDA-compatible symbols,
  7 CUDA-only.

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
