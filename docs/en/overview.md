# Overview

PyQCU computes Wilson and Clover Dirac operators, stout/Wuppertal smearing,
Krylov solves, multigrid hierarchies, and 3D Laplacian eigenpairs on a
four-dimensional lattice. The same Python API drives three execution paths:

| Backend | Module | Runs on |
|---|---|---|
| Torch/CANN | `pyqcu.torch` | CPU, CUDA, Ascend NPU |
| KUPL CPU | `pyqcu.kupl` | CPU via an independent C++17 MPI+OpenMP library |
| CUDA/DCU | `pyqcu.cuda` | CUDA/DCU via a Cython bridge |

This release is `0.1.26`.  The Torch path is always available. KUPL and CUDA/DCU are optional native
libraries; `python -m pyqcu --json` reports whether each was found.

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
pass `kappa` as a Python float or a `float64` tensor; the default float32
tensor scalar rounds the Clover coefficient.

## Verify the installation

```bash
python -m pyqcu           # version, paths, backend availability
python -m pyqcu --json    # machine-readable
python -m pyqcu --selftest
```

`--selftest` solves a small system on every available layer. A missing KUPL or
CUDA library is reported as `SKIP`, not as a failure.

## Package layers

| Module | Purpose |
|---|---|
| `pyqcu.api` | Backend-neutral configuration, results, capabilities, Protocols |
| `pyqcu.lattice` | Gamma/Gell-Mann matrices, SU(3) checks, gauge/source generation |
| `pyqcu.torch` | Torch/CANN dslash, smearing, solvers, numerical helpers |
| `pyqcu.kupl` | `ctypes` binding and Legacy-MG wrapper for the KUPL CPU library |
| `pyqcu.cuda` | Cython bridge, runtime, and multigrid wrappers for CUDA/DCU |
| `pyqcu.solver` | Unified Krylov and Multigrid selectors across backends |
| `pyqcu.tools` | MPI/layout, HDF5, environment, budget, and plotting helpers |

## Next

* {doc}`quickstart` — install, first solve, expected output.
* {doc}`usage` — production recipes: multigrid, native solves, MRHS, mixed
  precision, smearing, HDF5.
* {doc}`solvers` — solver selection and exact call signatures.
* {doc}`install` — native builds and environment variables.
* {doc}`troubleshooting` — common failures and fixes.
