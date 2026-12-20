# Install

## Requirements

* Python 3.9 or newer, Linux on x86_64 or aarch64.
* `numpy`, `torch`, `mpi4py`, and `h5py` (installed automatically).
* Optional native builds: a C++17 compiler, CMake, and MPI for KUPL; `nvcc`
  (or a DTK `nvcc`-compatible compiler) for CUDA/DCU.

```bash
pip install pyqcu
```

PyQCU is distributed as a source archive. The first install builds the KUPL
CPU library when the toolchain is available; a missing toolchain leaves the
pure-Torch paths usable and does not fail the install.

Choose the CPU or CUDA build of `torch` that matches the machine **before**
installing PyQCU.

## Optional extras

| Extra | Adds |
|---|---|
| `pyqcu[plot]` | `matplotlib` for benchmark and convergence plots |
| `pyqcu[monitor]` | `psutil` for memory/process monitoring |
| `pyqcu[all]` | both |

## Choose the native backend

```bash
# CPU-only: build KUPL, skip the GPU attempt
PYQCU_BUILD_BACKEND=kupl pip install pyqcu

# Require the KUPL build to succeed
PYQCU_BUILD_BACKEND=kupl PYQCU_REQUIRE_NATIVE=1 pip install pyqcu

# Build KUPL and CUDA on a machine with nvcc
PYQCU_BUILD_BACKEND=cuda pip install pyqcu
```

The installer copies the produced libraries into `pyqcu/kupl/libqcu.so` and
`pyqcu/cuda/libqcu.so`, so the installed package does not depend on the source
tree or `LD_LIBRARY_PATH`. The full build-variable table and the native ABI are
in {doc}`dev/backends`.

## Verify

```bash
pyqcu                    # console script; python -m pyqcu is equivalent
pyqcu --json             # machine-readable version/backends
pyqcu --selftest         # solve one small system per available kernel
```

`--selftest` reports a missing KUPL or CUDA library as `SKIP`, not as a failed
installation. A `FileNotFoundError` for KUPL means the library was not built;
reinstall with a toolchain or point `PYQCU_KUPL_LIB` at an existing
`libqcu.so`.

```python
import json
import subprocess
import sys

report = json.loads(subprocess.run(
    [sys.executable, "-m", "pyqcu", "--json"],
    check=True, capture_output=True, text=True).stdout)
assert report["package"] == "pyqcu"
assert report["version"] == "0.3.0"
print("pyqcu", report["version"], "at", report["path"])
```

## From a source checkout

```bash
git clone git@gitlab.itp.ac.cn:zhangxin8069/PyQCU.git
cd PyQCU
source ./env.sh

bash ./install.sh kupl    # CPU KUPL backend
bash ./install.sh cuda    # CUDA backend + Cython bridge
QCU_DCU_CUDA_COMPILER=/path/to/dtk/nvcc bash ./install.sh dcu
```

The checkout additionally provides the test and benchmark drivers under
`pyqcu/testing/`; they are excluded from the wheel. Developer build and test
details are in {doc}`dev/backends` and {doc}`dev/testing`.

## Runtime tuning variables

- `PYQCU_CUDA_BLOCK_SIZE` selects the production CUDA/DCU launch block size at
  runtime (16, 32, 64, 128 or 256; default 256) when a new `LatticeSet` is
  initialized; Strict and fixed wide kernels keep their compile-time bounds.
- `PYQCU_TUNE_CACHE` points at the tune JSON table (default
  `$PYQCU_ROOT/data/tune/pyqcu-tune.json`); `pyqcu.solver.profile.csv` and
  `pyqcu.solver.record.csv` are written next to it.
- `PYQCU_TUNE=1` enables autotune; it is **off by default** (unset or
  `0/false/off/no` disables it). Explicit `python -m pyqcu.tools.solver_tune`
  runs are unaffected. `PYQCU_TUNE_BUDGET_MS` and `PYQCU_TUNE_TIMEOUT_S` set
  the generic search budget and per-call timeout.
- The production solver tuner `python -m pyqcu.tools.solver_tune` needs the
  source checkout for its solve drivers; see {doc}`production`.

For installation failures see {doc}`troubleshooting`.
