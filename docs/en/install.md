# Installation & Troubleshooting

## Requirements

- Python 3.9 or newer on Linux x86_64 or aarch64.
- `numpy`, `torch`, `mpi4py` and `h5py` (installed as dependencies).
- Optional native build toolchain: C++17 compiler, CMake and MPI for
  `kupl-qcu`; `nvcc` or a DTK `nvcc`-compatible compiler for `cuda-qcu`.

```bash
pip install pyqcu
```

PyQCU is published as a source archive. `pip install` builds the KUPL CPU
library when the toolchain is available and keeps the Torch fallback usable
when a native library is absent. Install the CPU or CUDA build of `torch` that
matches the machine before installing PyQCU. macOS is not supported for the
native backends.

## Choose the native backend

```bash
# CPU-only installation: build KUPL and skip the CUDA attempt
PYQCU_BUILD_BACKEND=kupl pip install pyqcu

# Require the KUPL build to succeed
PYQCU_BUILD_BACKEND=kupl PYQCU_REQUIRE_NATIVE=1 pip install pyqcu

# Build KUPL and CUDA where nvcc is available
PYQCU_BUILD_BACKEND=cuda pip install pyqcu

# Torch-only installation without native builds
PYQCU_SKIP_NATIVE_BUILD=1 pip install pyqcu
```

Optional extras: `pyqcu[plot]` (matplotlib), `pyqcu[monitor]` (psutil) and
`pyqcu[all]`.

From a source checkout:

```bash
git clone git@gitlab.itp.ac.cn:zhangxin8069/PyQCU.git
cd PyQCU
source ./env.sh

bash ./build-nv.sh          # C++ CUDA/DCU backend -> libqcu.so
bash ./install.sh           # Cython extension + package staging
cd cpp/kupl/qcu && bash make.sh   # independent KUPL CPU library
```

## Verify

```bash
pyqcu                    # console script
python -m pyqcu --json   # machine-readable backend report
python -m pyqcu --selftest
python -m pyqcu.test --quick
```

`--selftest` reports a missing native library or device as `SKIP`, not as a
failed installation. `python -m pyqcu.test --quick` runs the shipped 30-case
tier-0 cross-backend quick gate (8x8x8x16 c64, single rank) and makes no
performance claim.

```python
import json
import subprocess
import sys

report = json.loads(subprocess.run(
    [sys.executable, "-m", "pyqcu", "--json"],
    check=True, capture_output=True, text=True).stdout)
assert report["package"] == "pyqcu"
assert report["version"] == "0.5.3"
print("diagnostics OK", report["version"])
```

## Runtime variables

- `PYQCU_KUPL_LIB`: KUPL library fallback for source checkouts or when the
  packaged `pyqcu/kupl/libqcu.so` is absent. An installed package always
  prefers its bundled `pyqcu/kupl/libqcu.so`, even if another `libqcu.so`
  exists on the environment or `PYQCU_KUPL_LIB` points elsewhere.
- `PYQCU_CUDA_LIB`: last-resort diagnostic fallback only when no companion
  library exists next to the CUDA bridge. The Cython bridge loads its
  companion `pyqcu/cuda/libqcu.so` through `$ORIGIN` with `DT_RPATH`; ambient
  `LD_LIBRARY_PATH` libraries cannot replace it, and `pyqcu --selftest` fails
  closed if a different `libqcu.so` was mapped into the process.
- `PYQCU_CUDA_BLOCK_SIZE`: runtime launch block size `16`, `32`, `64`, `128`
  or `256` (default `256`) for CUDA/DCU production kernels.
- `PYQCU_MG_COARSE_C64=1`: c128-fine/c64-coarse mixed Legacy-MG hierarchy;
  add `PYQCU_MG_FINE64=1` for the c64 fine smoother mirror.
- `OMP_NUM_THREADS` / `KUPL_OMP_THREADS`: OpenMP threads in `kupl-qcu`.
- `PYQCU_MG_GATE_OFF`: never set for production; a valid MG run must have
  `preconditioner_gate_events == 0` and `preconditioner_gate_disabled == False`
  in `last_report`.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: Cython` | `--no-build-isolation` without Cython/numpy installed | Remove `--no-build-isolation`, or install `Cython` and `numpy` first |
| `cmake` or MPI headers not found | KUPL build toolchain missing | Install CMake and an MPI implementation, or use `PYQCU_SKIP_NATIVE_BUILD=1` for a Torch-only install |
| CUDA build skipped | `nvcc` missing or host compiler failed | Install the CUDA/DTK toolkit, or use `PYQCU_BUILD_BACKEND=kupl` |
| `pip install` appears frozen | Native compilation is silent under pip | Wait; progress is written to `/dev/tty` when available |
| `No space left on device` | `/tmp` is a small tmpfs | Set `TMPDIR` to a larger disk before installing |
| `python -m pyqcu --json` lacks `kupl`/`cuda` | Native library was not built or is not on the lookup path | Rebuild with the backend selected, or set `PYQCU_KUPL_LIB` / `PYQCU_CUDA_LIB` |
| `FileNotFoundError` for KUPL | Package-local `libqcu.so` missing | Reinstall with a toolchain or point `PYQCU_KUPL_LIB` at an existing library |
| CUDA import fails after build | Library built for a different GPU/DCU architecture | Rebuild on the target device or embed a compatible architecture |
| `process_grid ... does not match MPI size` | `prod(grid_size) != MPI size` | Fix `grid_size` or the number of ranks |
| `no Legacy levels` | `min_size` larger than local extent | Lower `min_size` or use a larger local lattice |
| `coarse_assets ... does not match` | Cache identity, shape or precision mismatch | Rebuild the cache with the same lattice/block/precision or use in-run assets |
| residual above acceptance | Wrong scope/precision or missing convergence | Check `last_report` (`converged`, `relative_residual`, `preconditioner_gate_events`) and recompute with `pyqcu.matvec`; c64 floor is `max(atol, 2048*eps32) ≈ 2.4414e-4` |
| `mpirun` exits 135 (`Bus error`) | OpenMPI shared-memory pool on a full `/tmp` | Point `TMPDIR` and `OMPI_MCA_orte_tmpdir_base` to writable space or remove stale MPI temp files |
| `Host key` / SSH failure to GitLab | Network or host-key issue | Use the Gitee mirror or retry; do not disable verification globally |

Additional known boundaries: one process per MPI rank per device; parity
layouts require even local extents; use the root helper
`pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT` or a tensor norm for
norms; pass `kappa` as a Python float or a float64 tensor for complex128
fields; a native library built on another host
may import but fail at the first call, so record its path and SHA-256 in
benchmarks. The 0.4.1 release fixes the NVIDIA CUDA build (`unknown asm
constraint letter 'v'` in `multigrid_quda_setup.h`); the DTK build and asset
hashes are unchanged.
