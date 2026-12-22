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

## Acknowledgements

PyQCU re-implements lattice-QCD algorithms and workflows published by others
and builds on open-source numerical, compiler and documentation software. The
reference codes archived under `refer/` (`refer/huzc`, `refer/sush`,
`refer/kunpeng`), the pinned Git repositories under `refer/git-rep/`
(DDalphaAMG, DDalphaAMG-SM, PyQUDA, quda, kuqcd), and all open-source
dependencies are acknowledged up front on the
[Acknowledgements](docs/en/acknowledgements.md) page and in the Read the Docs
site (English and Chinese). We thank the lattice-QCD groups and the authors and
maintainers of QUDA, PyQUDA, DDalphaAMG, MPI, HIP/CUDA, PyTorch/CANN, NumPy,
h5py, Cython, Sphinx and Read the Docs.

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

## Root shortcut API

Every production entry point is a top-level shortcut on `pyqcu` with the
uniform four-stage lifecycle `give(...) -> init() -> run() -> end()`.  Input
and output tensors stay caller-owned; the facade holds the lists by reference
and `run()` reads their current contents, so inputs/outputs may be replaced
between `init()` and `end()`.

| Shortcut | Purpose |
|---|---|
| `pyqcu.mrhs` / `pyqcu.dirac_mrhs` | shared-setup multi-RHS Legacy multigrid solve (`torch` full/parity; native `levels=1` standalone Clover BiCGStab; `outer="bicgstab"|"ca-gcr"|"fgmres"`; `mixed_precision=True`; CUDA c128 two-level mixed hierarchies with `batch>1` use the fused multi-RHS entry `applyCloverMultigridMultiRhsQcu` (fused Wilson/Clover/fine64-MR/FGMRES/vector kernels, batched Wilson halo send/recv, compact block-diagonal Clover, and a batched guarded coarse BiCGStab with batched dots/vector updates and wide-stencil dslash plus batched halo), and standalone c128 Clover BiCGStab `batch>1` routes to CUDA-only `applyCloverBistabCgMultiRhsQcu` (compact Clover, halo-overlapped batched Wilson hopping/send/recv, batch vectors/dots/residual); Torch `batch>1` runs batched Torch operator/Krylov primitives (`native_multi_rhs_kernel=False`, `batch_kernel_granularity="batched_torch_operator_krylov"`); KUPL single-rank homogeneous configurations `batch>1` use native fused `applyCloverBistabCgMultiRhsQcu` and `applyCloverMultigridMultiRhsQcu` (MG FGMRES/MR two-level; `native_multi_rhs_kernel=True`), with honest per-source fallback otherwise; `last_report` records the actual `fused_multi_rhs_kernel` / `native_multi_rhs_kernel` scope) |
| `pyqcu.matvec` / `pyqcu.dirac_matvec` | full Wilson-Clover dslash, `backend="torch"|"kupl"|"cuda"` |
| `pyqcu.laplace_matvec` | 3D gauge-covariant Laplacian, three backends |
| `pyqcu.laplace_eigen` | multi-batch 3D Laplacian eigenpairs, three backends |
| `pyqcu.stout_smear` | multi-gauge stout smearing, three backends |
| `pyqcu.gauss_gauge` / `pyqcu.GaussGauge` | deterministic multi-field Gaussian SU(3) gauge generation, three backends (native backends compress parity internally and return canonical `[3,3,4,x,y,z,t]` outputs) |

The 87 root production helpers (`pyqcu.get_*` / `pyqcu.save_*`) cover
LIME/QDP/PyQUDA/HDF5/NPY I/O, parity/layout conversion, local/global gathers,
rank geometry, sources, spatial gauge slices, Laplace eigen lists,
perambulators (`SSEN`, `tSSEE`/`TSSEE`) and 12SC propagators, spin-basis `V`,
momentum phases, gamma matrices, boundary phases, norms and file hashes.

```python
import math

import pyqcu
import pyqcu.cann as torch

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
raw = [torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)]
gauge_facade = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    gauss_gauge_batch=1, backend="torch", seed=7, sigma=0.1,
    dtype=dtype, device=device,
)
gauge_facade.init()
gauge_facade.run()
gauge_facade.end()
smeared = [torch.zeros_like(raw[0])]
smear_facade = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    stout_smear_batch=1, backend="torch",
    nstep=1, rho=0.125, dir_ignore=4,
)
smear_facade.init()
smear_facade.run()
smear_facade.end()
U = smeared[0]
torch.manual_seed(7)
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

See `docs/en/quickstart.md`, `docs/en/core.md` and `docs/en/auxiliary.md` for complete root
examples across Torch, KUPL and CUDA/DCU.

## Run a production solve

The user guide is complete, runnable programs:
[`docs/en/guide/production.py`](docs/en/guide/production.py) for one
right-hand side and [`docs/en/guide/mrhs.py`](docs/en/guide/mrhs.py) for a
batch, plus [`docs/en/guide/native_mg.py`](docs/en/guide/native_mg.py) for a
minimal real native level-2 Legacy multigrid program.  `production.py` reads an
HDF5/LIME/NPY gauge configuration (or generates one), optionally applies stout
smearing, builds a point/wall/random source (or reads one), solves with the
selected kernel and solver, recomputes the true residual independently, and
writes HDF5 + a JSON timing report.

```bash
# 4 MPI ranks, native CPU KUPL standalone Clover BiCGStab
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c128 --device cpu \
  --gauge gauge_32x32x32x64.h5 \
  --lat 32 32 32 64 --grid 2 2 1 1 \
  --mass -0.277 --csw 1.160920226 --tol 1e-8 \
  --source point \
  --output solution.h5 --report report.json

# Real level-2 Legacy multigrid (one process per GPU/DCU)
mpirun -np 4 python docs/en/guide/production.py \
  --kernel cuda-qcu --device cuda:$SLURM_LOCALID --dtype c128 \
  --gauge gauge_32x32x32x64.h5 --lat 32 32 32 64 --grid 1 1 1 4 \
  --mass -0.277 --csw 1.160920226 --tol 1e-8 \
  --solver mg --levels 2 --mg-grid 4 4 4 4 --dof 12 4 \
  --source point --output solution.h5 --report report.json
```

Switch the kernel with `--kernel cuda-qcu` (one process per GPU/DCU) or
`--kernel torch-qcu` (CPU/GPU/NPU). Omit `--grid` to derive the rank grid from
the MPI world size. `--dtype`, `--device`, `--tol`, `--mass`, `--csw`,
`--lat`, `--solver`, `--stout-nstep`/`--stout-rho`, and the MG parameters are
ordinary user inputs; see `--help` and the Core Features page. A real
multigrid solve requires `--levels >= 2` (`--levels 1` is fine-level Krylov
only).

For several right-hand sides on the same operator, use
[`docs/en/guide/mrhs.py`](docs/en/guide/mrhs.py) on `kupl-qcu`, `cuda-qcu` or
`torch-qcu`: one shared setup, `--batch B` solves through
`pyqcu.solver.solve_mrhs_shared`, an independent true residual per source, and
optional `--compare-sequential` timing of fresh setups. The output is an
atomic batch HDF5 dataset `[batch, spin, color, X, Y, Z, T]`.

The production solver in the source checkout is
`pyqcu/testing/simple/mpi/worker.py`; it adds LIME input, native multi-level
cache build/reuse, and the full JSON ledger.  Python embedding should use the
root shortcuts `pyqcu.mrhs`, `pyqcu.matvec`, `pyqcu.laplace_matvec`,
`pyqcu.laplace_eigen`, `pyqcu.stout_smear`, `pyqcu.gauss_gauge` and the
`pyqcu.get_*` / `pyqcu.save_*` helpers documented in the Quick Start, Core
Features and Auxiliary Features pages.

## Autotune the solver configuration

`pyqcu.tools.solver_tune` tunes one selected kernel at a time (CUDA/DCU, KUPL
or Torch) and runs from a source checkout (its solve drivers live under
`pyqcu.testing`, which is not shipped in the installed sdist).  It combines
a dtype-matched Clover BiCGStab (mixed for c128, full for c64) and
Legacy-Multigrid parameter presets with all legal 4D process-grid
decompositions for the fixed
rank count.  CUDA/DCU also searches runtime kernel block sizes
(`PYQCU_CUDA_BLOCK_SIZE`, powers of two 16..256), while KUPL searches per-rank
OpenMP thread counts.  Every candidate runs in its own process with a hard
timeout and `min_wall_ms` pruning; the complete intermediate parameters,
independent residuals, gate fields and timings are written to the JSON cache
plus `pyqcu.solver.profile.csv` and `pyqcu.solver.record.csv` (PyQCD-einsum
profile/record layout).  Unsupported backend/combination entries are skipped
or rejected; CUDA MG candidates must report `preconditioner_gate_events == 0`
and `preconditioner_gate_disabled == False`.

```bash
# CUDA/DCU: fixed rank count, automatic legal grid x block-size x solver preset
python -m pyqcu.tools.solver_tune --backend cuda \
  --lat 24 24 24 64 --ranks 4 --dtype c128 \
  --gauge conf.lime --source source.h5 --mass -0.277 --csw 1.160920226 \
  --t-boundary -1 --timeout 900 --budget 7200 --strategy staged

# KUPL: fixed rank count, automatic grid x per-rank threads x solver preset
python -m pyqcu.tools.solver_tune --backend kupl \
  --lat 24 24 24 64 --ranks 16 --dtype c128 \
  --gauge conf.lime --source source.h5 --threads 18 9 36 --timeout 900

# Torch: one rank, HDF5 or LIME input
python -m pyqcu.tools.solver_tune --backend torch --lat 8 8 8 16 --ranks 1 \
  --dtype c128 --gauge gauge.h5 --source source.h5 --quick --timeout 300
```

Add `--dry-run` to print the candidate plan, `--strategy full` for the complete
Cartesian product, `--metric total` to rank setup+solve time, and
`--quick` for a short smoke sweep.  The tuning skill documents the full
contract and publication gates.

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
`.npz`, full or parity-compressed) convert to/from PyQCU layouts with root
helpers such as `get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC`,
`save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT`,
`get_whole_fermion_in_SCXYZT_from_whole_fermion_in_TZYXSC` and the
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
* **Cross-kernel comparisons** — pass the same HDF5 source to every run
  (`--source file --source-file source.h5`).  Generating a random source
  independently on each run produces different right-hand sides, so solutions
  are not comparable even though each residual is valid.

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
