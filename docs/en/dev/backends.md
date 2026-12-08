# Native backends and ABI

The Torch/CANN layer is always available. KUPL and CUDA/DCU are optional native
libraries; `python -m pyqcu --json` reports whether each was found.

## Library discovery

`pyqcu.kupl.qcu` searches, in order:

1. `PYQCU_KUPL_LIB`;
2. the installed `pyqcu/kupl/libqcu.so`;
3. the source checkout (`cpp/kupl/qcu/libqcu.so`).

The CUDA/DCU bridge (`pyqcu.cuda.qcu`) is a Cython extension built only when
the compiler and the CUDA/DCU library are available. It uses an `$ORIGIN`
rpath, so it loads `pyqcu/cuda/libqcu.so` from inside the package.

Build from a source checkout:

```bash
source ./env.sh
bash ./install.sh kupl    # CPU KUPL backend
bash ./install.sh cuda    # CUDA backend + Cython bridge
QCU_DCU_CUDA_COMPILER=/path/to/dtk/nvcc bash ./install.sh dcu
```

## Build variables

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

## Flat ABI

Three contiguous tensors bridge Python and C++:

| Array | Type | Contents |
|---|---|---|
| `params` | int32[58] | Geometry, rank grid, dtype, plan, parity, solver controls, current slot |
| `argv` | real[8] | Mass, tolerance, sigma, four MG tolerances, `csw` in slot 7 |
| `set_ptrs` | int64[101] | Backend resource pointers; slot 100 is the four-direction boundary-phase mask |

`pyqcu/cuda/define.py` and `cpp/cuda/qcu/include/define.h` must stay in sync.
`_SET_PLAN_` selects the operation: `-2` Laplacian, `-1` Gauss gauge, `0`
Wilson dslash, `1` BiStabCG/CG, `2` Clover dslash.

An ordinary transaction is:

```text
applyInitQcu -> operation and same-slot getters -> applyEndQcu
-> params[_SET_INDEX_] += 1
```

`applyEndQcu` releases the object at the **current** index; never increment
first. Ordinary scratch uses `set_ptrs[0:30]`; slots from 30 onward are
reserved for coarse/strict assets. New code should use
`pyqcu.cuda.QcuRuntime.call/operation()`.

## Execution topology

One Python process is one MPI rank and one GPU/DCU/GPGPU. Cross-device work
uses an MPI rank grid, never several devices inside one process. The native
backend is told the **rank-local** lattice in `params[_LAT_*]` and the process
grid in `params[_GRID_*]`; the product must equal the global lattice. Every
local extent must be even because the parity layout compresses `T` to `T/2`.

`pyqcu/cuda/_multi_gpu.py` (`MultiGpuMultigrid`) is an explicit opt-in test
driver; it is not a production template.

## Layout

| Object | Shape |
|---|---|
| Gauge field | `[3, 3, 4, X, Y, Z, T]` |
| Fermion field | `[4, 3, X, Y, Z, T]` |
| Parity-split fermion | `[2, 4, 3, X, Y, Z, T/2]` |
| Parity-split gauge | `[2, 3, 3, 4, X, Y, Z, T/2]` |
| Clover term | `[4, 3, 4, 3, X, Y, Z, T/2]` |

HDF5 files written by PyQCU use `zyxt` internally and convert at the boundary
through `ccdxyzt2ccdptzyx`/`scxyzt2psctzyx`.
