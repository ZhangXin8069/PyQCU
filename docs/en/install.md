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

## Optional extras

| Extra | Adds |
|---|---|
| `pyqcu[plot]` | `matplotlib` for benchmark and convergence plots |
| `pyqcu[monitor]` | `psutil` for memory/process monitoring |
| `pyqcu[all]` | both |

Choose the CPU or CUDA build of `torch` that matches the machine **before**
installing PyQCU.

## Native build variables

| Variable | Default | Meaning |
|---|---|---|
| `PYQCU_BUILD_BACKEND` | `cuda` | `kupl`, `cuda`, or `dcu`; controls the GPU attempt |
| `PYQCU_SKIP_NATIVE_BUILD` | unset | `1` skips every native build |
| `PYQCU_REQUIRE_NATIVE` | unset | `1` makes a missing requested backend a hard error |
| `PYQCU_KUPL_BUILD_DIR` | `cpp/kupl/qcu/build` | KUPL CMake build directory |
| `PYQCU_KUPL_LIB` | package library | Explicit KUPL runtime library path |
| `KUPL_BUILD_TESTS` | `OFF` for pip | Build the KUPL CTest executables |
| `KUPL_ENABLE_NATIVE` | `OFF` | Compile for the local CPU architecture |
| `KUPL_ENABLE_LTO` | `OFF` | Link-time optimization |

Examples:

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
tree or `LD_LIBRARY_PATH`.

## Verify

```bash
pyqcu                    # console script; python -m pyqcu is equivalent
pyqcu --json             # machine-readable version/backends
pyqcu --selftest         # solve one small system per available layer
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
assert report["version"] == "0.1.26"
kupl = report["backends"]["kupl"]
assert ("path" in kupl) or ("error" in kupl)  # native backends are optional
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
`pyqcu/testing/`; they are excluded from the PyPI package. The full test
workflow is documented in `docs/testing_workflow.md`.

## Which execution path runs

| Input | Path |
|---|---|
| Torch tensor, CPU/CUDA/NPU | `pyqcu.torch` (CPU/CUDA/NPU through `pyqcu.cann`) |
| NumPy host array | KUPL `ctypes` ABI (`pyqcu.kupl`) |
| Torch tensor with an explicit native operator | CUDA/DCU or KUPL bridge |
| No native library | Torch only |

For installation failures see {doc}`troubleshooting`; for solver failures see
the same checklist.
