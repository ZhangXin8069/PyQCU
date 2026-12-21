# 安装

## 要求

* Python 3.9+，Linux x86_64 或 aarch64。
* `numpy`、`torch`、`mpi4py`、`h5py`（自动安装）。
* 可选原生构建：KUPL 需要 C++17 编译器、CMake 与 MPI；CUDA/DCU 需要
  `nvcc`（或 DTK 的 `nvcc` 兼容编译器）。

```bash
pip install pyqcu
```

PyQCU 以源码包发行。首次安装时若工具链可用会构建 KUPL CPU 库；缺少工具链
不会让安装失败，纯 Torch 路径仍可用。

安装 PyQCU **之前**，先选择与本机匹配的 CPU 或 CUDA 版 `torch`。

## 可选 extras

| Extra | 增加 |
|---|---|
| `pyqcu[plot]` | `matplotlib`，用于基准与收敛图 |
| `pyqcu[monitor]` | `psutil`，用于内存/进程监视 |
| `pyqcu[all]` | 两者 |

## 选择原生后端

```bash
# CPU-only: build KUPL, skip the GPU attempt
PYQCU_BUILD_BACKEND=kupl pip install pyqcu

# Require the KUPL build to succeed
PYQCU_BUILD_BACKEND=kupl PYQCU_REQUIRE_NATIVE=1 pip install pyqcu

# Build KUPL and CUDA on a machine with nvcc
PYQCU_BUILD_BACKEND=cuda pip install pyqcu
```

安装器把产出的库复制到 `pyqcu/kupl/libqcu.so` 与 `pyqcu/cuda/libqcu.so`，
因此安装包不依赖源码树或 `LD_LIBRARY_PATH`。完整构建变量表与原生 ABI 见
{doc}`dev/backends`。

## 验证

```bash
pyqcu                    # console script; python -m pyqcu is equivalent
pyqcu --json             # machine-readable version/backends
pyqcu --selftest         # solve one small system per available kernel
```

`--selftest` 把缺少的 KUPL 或 CUDA 库报告为 `SKIP`，不是安装失败。KUPL 的
`FileNotFoundError` 表示库没有构建；用工具链重装，或把 `PYQCU_KUPL_LIB`
指向已有的 `libqcu.so`。

```python
import json
import subprocess
import sys

report = json.loads(subprocess.run(
    [sys.executable, "-m", "pyqcu", "--json"],
    check=True, capture_output=True, text=True).stdout)
assert report["package"] == "pyqcu"
assert report["version"] == "0.4.1"
print("pyqcu", report["version"], "at", report["path"])
```

## 从源码 checkout 安装

```bash
git clone git@gitlab.itp.ac.cn:zhangxin8069/PyQCU.git
cd PyQCU
source ./env.sh

bash ./install.sh kupl    # CPU KUPL backend
bash ./install.sh cuda    # CUDA backend + Cython bridge
QCU_DCU_CUDA_COMPILER=/path/to/dtk/nvcc bash ./install.sh dcu
```

checkout 还提供 `pyqcu/testing/` 下的测试与基准驱动，它们不进入 wheel。
开发者构建/测试细节见 {doc}`dev/backends` 与 {doc}`dev/testing`。

## 运行时调优变量

- `PYQCU_CUDA_BLOCK_SIZE` 在初始化新的 `LatticeSet` 时选择 CUDA/DCU 生产内核
  的启动 block size（16、32、64、128 或 256；缺省 256）；Strict 与固定宽核
  保持编译期上限。
- `PYQCU_TUNE_CACHE` 指定 tune JSON 表路径（缺省
  `$PYQCU_ROOT/data/tune/pyqcu-tune.json`）；`pyqcu.solver.profile.csv` 与
  `pyqcu.solver.record.csv` 写在其同目录。
- `PYQCU_TUNE=1` 开启 autotune；**默认关闭**（未设置或
  `0/false/off/no` 均关闭）。显式运行 `python -m pyqcu.tools.solver_tune`
  不受该开关影响。`PYQCU_TUNE_BUDGET_MS` 与 `PYQCU_TUNE_TIMEOUT_S` 设置
  通用搜索预算与每次调用超时。
- 生产求解器调优器 `python -m pyqcu.tools.solver_tune` 需要源码 checkout
  提供的求解驱动；见 {doc}`production`。

安装失败见 {doc}`troubleshooting`。
