# Overview

This release is PyQCU 0.2.0.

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
