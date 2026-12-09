# PyQCU

**English** | [中文](README.zh-CN.md)

PyQCU solves lattice-QCD Dirac equations on CPUs and GPUs/DCUs. One Python
process is one MPI rank. The same input and the same Python program run on
three kernels:

| `--kernel` | Runs on | Implementation |
|---|---|---|
| `cuda-qcu` | NVIDIA GPU / Hygon DCU | C++ CUDA/DCU library through a Cython bridge |
| `kupl-qcu` | CPU (x86_64 or aarch64) | independent C++17 MPI+OpenMP library |
| `torch-qcu` | CPU, NVIDIA GPU, Ascend NPU | PyTorch/CANN |

## Install

```bash
pip install pyqcu
```

Requirements: Python 3.9+, Linux, `numpy`, `torch`, `mpi4py`, and `h5py`.
A C++17 compiler, CMake, and MPI are needed for the KUPL CPU library; `nvcc`
(or a DTK `nvcc`) is needed for the optional CUDA/DCU library. A missing
native toolchain leaves the Torch kernel usable; it does not fail the install.

Verify what this machine can run:

```bash
pyqcu --json        # package location and backend availability
pyqcu --selftest    # one small solve per available kernel
```

`SKIP` for KUPL or CUDA means that optional native library was not built (or
no device is visible); it is not a failed installation. `FAIL` means the
kernel ran and its independent residual check failed.

To build a native kernel explicitly:

```bash
PYQCU_BUILD_BACKEND=kupl pip install pyqcu                       # CPU only
PYQCU_BUILD_BACKEND=kupl PYQCU_REQUIRE_NATIVE=1 pip install pyqcu # hard error if KUPL is missing
PYQCU_BUILD_BACKEND=cuda pip install pyqcu                       # KUPL + CUDA/DCU
```

## Run a production solve

The user guide is one complete, runnable program:
[`docs/en/guide/production.py`](docs/en/guide/production.py). It reads an HDF5
gauge configuration, stout-smears it, builds a Laplace-eigenvector source,
solves with the selected kernel, recomputes the true residual independently,
and writes HDF5 + a JSON timing report.

```bash
# 4 MPI ranks, native CPU kernel
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c64 --device cpu \
  --gauge gauge_32x32x32x64_c64.h5 \
  --lat 32 32 32 64 --grid 2 2 1 1 \
  --mass -0.277 --csw 1.160920226 --tol 1e-9 \
  --solver mg --levels 1 \
  --stout-nstep 1 --stout-rho 0.125 \
  --source laplace-eigen \
  --output solution.h5 --report report.json
```

Switch the kernel with `--kernel cuda-qcu` (one process per GPU/DCU) or
`--kernel torch-qcu` (CPU/GPU/NPU). Omit `--grid` to derive the rank grid from
the MPI world size. `--dtype`, `--device`, `--tol`, `--mass`, `--csw`,
`--lat`, `--solver`, and the MG parameters are ordinary user inputs; see
`--help` and the guide page.

For several right-hand sides on the same operator, use
[`docs/en/guide/mrhs.py`](docs/en/guide/mrhs.py): one setup, `--batch B`
solves with `pyqcu.solver.solve_mrhs_shared`, an independent true residual per
source, and a shared-setup vs sequential wall-time comparison. The output is a
batch HDF5 dataset `[batch, spin, color, X, Y, Z, T]`.

The production solver in the source checkout is
`pyqcu/testing/simple/mpi/worker.py`; it adds LIME input, native multi-level
cache build/reuse, and the full JSON ledger.

## Input and output

PyQCU uses HDF5 dataset `data` with the four spacetime axes last:

| Object | Shape | Notes |
|---|---|---|
| Gauge configuration | `[3, 3, 4, X, Y, Z, T]` | complex64 or complex128 |
| Fermion source | `[4, 3, X, Y, Z, T]` | complex64 or complex128 |
| Solution | `[4, 3, X, Y, Z, T]` | same dtype as the solve |

`kappa = 1 / (2 * mass + 8)` is derived from `--mass`; `--csw` is independent.
For a complex128 field pass a Python float or a float64 scalar to the Clover
coefficient; a default float32 tensor scalar rounds it by about `2**-27`.

PyQUDA/QDP gauge, source, dest, and Laplace-eigenvector files (`.lime`, `.npy`,
`.npz`, full or parity-compressed) convert to/from the PyQCU HDF5 layout with
`pyqcu.tools.read_gauge`/`write_gauge`, `read_fermion`/`write_fermion`, and
`read_laplace_eigen`/`write_laplace_eigen`, or the
`python -m pyqcu.tools.convert` CLI. See the conversion and **true
multigrid (level >= 2)** pages in the user guide.

## Exit status, SKIP, and FAIL

In the production program:

| Status | Meaning |
|---|---|
| `PASS` | The independently recomputed `||D x - b|| / ||b||` is below the acceptance threshold (`max(10*tol, 2048*eps)` for the chosen dtype). |
| `FAIL` | The solve ran but the independent residual missed the threshold, or a non-finite value appeared. No solution file is published. |
| `SKIP` (exit 2) | The requested native kernel is not installed or no device is visible. Nothing was measured. |

For `pyqcu --selftest`, `SKIP` is reported per kernel and is not a failed
installation.

Common problems:

* **`grid does not divide lattice` / `local lattice must be even`** — choose a
  rank grid whose factors divide `--lat` and leave every local extent even.
* **KUPL `FileNotFoundError`** — no `libqcu.so`; reinstall with a C++/MPI
  toolchain or point `PYQCU_KUPL_LIB` at an existing library.
* **CUDA import fails after a successful build** — the library was built for a
  different architecture; rebuild on the target GPU/DCU.
* **c64 residual stuck near `2e-4`** — that is the complex64 floor
  (`2048*eps32 ≈ 2.44e-4`). Use `--dtype c128` for production tolerances.
* **One rank per device** — never create several GPU workers inside one
  process; use an MPI rank grid.
* **`srun` starts singleton MPI processes** — use `srun --mpi=pmix` (or
  `mpirun`) so the ranks see each other. The program refuses to run when it
  sees one MPI rank with a multi-task launcher, instead of silently writing
  the same output from every process.
* **Cross-kernel comparisons** — pass the same HDF5 source to every run.
  Generating `--source laplace-eigen` independently can select a different
  vector in a degenerate subspace, so the solutions are not comparable even
  though each residual is valid.

## Documentation

* English — https://pyqcu.readthedocs.io/en/latest/
* 中文 — https://pyqcu.readthedocs.io/zh-cn/latest/

The user guide covers installation, the complete production program, solver
selection, mixed precision, and troubleshooting. Both sites are built with
Sphinx from `docs/en/` and `docs/zh/`.

## Repositories

| Platform | Role | URL |
|---|---|---|
| GitLab (gitlab.itp.ac.cn) | 国内开发 — primary development | https://gitlab.itp.ac.cn/ZhangXin8069/PyQCU |
| Gitee | 国内发布 — China release mirror | https://gitee.com/zhangxin8069/PyQCU |
| GitHub | 国外发布 — global release mirror | https://github.com/zhangxin8069/PyQCU |

## License

MIT. See [LICENSE](LICENSE).

---

## For developers

The sections above are the user contract. Development material is deliberately
kept out of the first screen:

* `docs/dev/` — native build/ABI details, the performance measurement
  protocol, historical comparisons, and the test/benchmark map.
* `skills/` — the project skill library (environment recipes, backend
  internals, tuning, release process).
* `logs/` — current run logs and phase reports; archived reports are read from
  git tags.
* `pyqcu/testing/` — integration/performance/QUDA suites and production
  drivers; intentionally not shipped in the wheel. Formal quick gates are
  `python -m pyqcu.test --quick`.

Build from a checkout:

```bash
git clone git@gitlab.itp.ac.cn:zhangxin8069/PyQCU.git
cd PyQCU
source ./env.sh
bash ./install.sh kupl    # CPU KUPL backend
bash ./install.sh cuda    # CUDA backend + Cython bridge
QCU_DCU_CUDA_COMPILER=/path/to/dtk/nvcc bash ./install.sh dcu
```
