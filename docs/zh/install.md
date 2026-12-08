# 安装

## 要求

* Python 3.9+，Linux x86_64 或 aarch64。
* `numpy`、`torch`、`mpi4py`、`h5py`（自动安装）。
* 可选原生构建：KUPL 需要 C++17 编译器、CMake 与 MPI；CUDA/DCU 需要
  `nvcc`（或 DTK 的 `nvcc` 兼容编译器）。

```bash
pip install pyqcu
```

PyQCU 以源码包发行。首次安装在有工具链时构建 KUPL CPU 库；缺少工具链不会
让安装失败，纯 Torch 路径仍可用。

## 可选 extras

| Extra | 增加 |
|---|---|
| `pyqcu[plot]` | `matplotlib`，用于基准/收敛图 |
| `pyqcu[monitor]` | `psutil`，用于内存/进程监控 |
| `pyqcu[all]` | 两者 |

安装 PyQCU **之前**先选好与机器匹配的 CPU 或 CUDA 版 `torch`。

## 原生构建变量

| 变量 | 默认 | 含义 |
|---|---|---|
| `PYQCU_BUILD_BACKEND` | `cuda` | `kupl`、`cuda` 或 `dcu`；控制 GPU 尝试 |
| `PYQCU_SKIP_NATIVE_BUILD` | 未设 | `1` 跳过全部原生构建 |
| `PYQCU_REQUIRE_NATIVE` | 未设 | `1` 让缺失的请求后端成为硬错误 |
| `PYQCU_KUPL_BUILD_DIR` | `cpp/kupl/qcu/build` | KUPL CMake 构建目录 |
| `PYQCU_KUPL_LIB` | 包内库 | 显式 KUPL 运行库路径 |
| `KUPL_BUILD_TESTS` | pip 时 `OFF` | 构建 KUPL CTest 可执行文件 |
| `KUPL_ENABLE_NATIVE` | `OFF` | 为本机 CPU 架构编译 |
| `KUPL_ENABLE_LTO` | `OFF` | 链接时优化 |

示例：

```bash
# 仅 CPU：构建 KUPL，跳过 GPU
PYQCU_BUILD_BACKEND=kupl pip install pyqcu

# 要求 KUPL 构建成功
PYQCU_BUILD_BACKEND=kupl PYQCU_REQUIRE_NATIVE=1 pip install pyqcu

# 有 nvcc 的机器上同时构建 KUPL 与 CUDA
PYQCU_BUILD_BACKEND=cuda pip install pyqcu
```

安装器把产物复制到 `pyqcu/kupl/libqcu.so` 与 `pyqcu/cuda/libqcu.so`，
因此安装包不依赖源码树或 `LD_LIBRARY_PATH`。

## 验证

```bash
pyqcu                    # 控制台脚本；python -m pyqcu 等价
pyqcu --json             # 机器可读的版本/后端
pyqcu --selftest         # 每个可用后端解一个小系统
```

`--selftest` 把缺失的 KUPL/CUDA 库报告为 `SKIP`，不是安装失败。KUPL 的
`FileNotFoundError` 表示库未构建；用工具链重装，或让
`PYQCU_KUPL_LIB` 指向已有的 `libqcu.so`。

```python
import json
import subprocess
import sys

report = json.loads(subprocess.run(
    [sys.executable, "-m", "pyqcu", "--json"],
    check=True, capture_output=True, text=True).stdout)
assert report["package"] == "pyqcu"
kupl = report["backends"]["kupl"]
assert ("path" in kupl) or ("error" in kupl)  # 原生后端可选
print("pyqcu", report["version"], "at", report["path"])
```

## 从源码 checkout

```bash
git clone git@gitlab.itp.ac.cn:zhangxin8069/PyQCU.git
cd PyQCU
source ./env.sh

bash ./install.sh kupl    # CPU KUPL 后端
bash ./install.sh cuda    # CUDA 后端 + Cython 桥
QCU_DCU_CUDA_COMPILER=/path/to/dtk/nvcc bash ./install.sh dcu
```

checkout 额外提供 `pyqcu/testing/` 下的测试与基准驱动；它们不进入 PyPI 包。
完整测试流程见 `docs/testing_workflow.md`。

## 哪条执行路径会运行

| 输入 | 路径 |
|---|---|
| Torch 张量，CPU/CUDA/NPU | `pyqcu.torch`（CPU/CUDA/NPU 经 `pyqcu.cann`） |
| NumPy 主机数组 | KUPL `ctypes` ABI（`pyqcu.kupl`） |
| Torch 张量 + 显式原生算子 | CUDA/DCU 或 KUPL 桥 |
| 无原生库 | 仅 Torch |

安装失败见 {doc}`troubleshooting`；求解器失败见同一清单。
