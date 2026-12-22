# 安装与排错

## 环境要求

- Linux x86_64 或 aarch64，Python ≥ 3.9。
- `numpy`、`torch`、`mpi4py`、`h5py`（依赖自动安装）。
- 可选原生构建工具链：`kupl-qcu` 需要 C++17 编译器、CMake 与 MPI；
  `cuda-qcu` 需要 `nvcc` 或 DTK 兼容 `nvcc` 编译器。

```bash
pip install pyqcu
```

PyQCU 以源码包发行。`pip install` 在工具链可用时构建 KUPL CPU 库；缺少原生
库时保持 Torch 回退可用。安装 PyQCU 前先选择与机器匹配的 CPU 或 CUDA 版
`torch`。原生后端不支持 macOS（Torch 路径在 macOS 上可用）。

## 选择原生后端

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

可选 extras：`pyqcu[plot]`（matplotlib）、`pyqcu[monitor]`（psutil）、
`pyqcu[all]`。

源码检出构建：

```bash
git clone git@gitlab.itp.ac.cn:zhangxin8069/PyQCU.git
cd PyQCU
source ./env.sh

bash ./build-nv.sh          # C++ CUDA/DCU backend -> libqcu.so
bash ./install.sh           # Cython extension + package staging
cd cpp/kupl/qcu && bash make.sh   # independent KUPL CPU library
```

## 验证

```bash
pyqcu                    # console script
python -m pyqcu --json   # machine-readable backend report
python -m pyqcu --selftest
python -m pyqcu.test --quick
```

`--selftest` 将缺失原生库或设备报告为 `SKIP`，不视为安装失败。
`python -m pyqcu.test --quick` 运行随包发行的 30 项 tier-0 跨后端快速正确性
门（8x8x8x16 c64、单 rank），不承载性能结论。

```python
import json
import subprocess
import sys

report = json.loads(subprocess.run(
    [sys.executable, "-m", "pyqcu", "--json"],
    check=True, capture_output=True, text=True).stdout)
assert report["package"] == "pyqcu"
assert report["version"] == "0.5.2"
print("diagnostics OK", report["version"])
```

## 运行时变量

- `PYQCU_KUPL_LIB`：源码 checkout 或包内 `pyqcu/kupl/libqcu.so` 缺失时的
  KUPL 后备路径；pip 安装的包始终优先使用包内 `pyqcu/kupl/libqcu.so`，即使
  环境中存在其他 `libqcu.so` 或 `PYQCU_KUPL_LIB` 指向他处。
- `PYQCU_CUDA_LIB`：仅当 CUDA 桥旁没有伴随库时的诊断后备路径。Cython 桥通过
  `$ORIGIN` + `DT_RPATH` 加载包内 `pyqcu/cuda/libqcu.so`，环境中的
  `LD_LIBRARY_PATH` 不能替换它；若进程实际映射了其他 `libqcu.so`，
  `pyqcu --selftest` 会 fail-closed 报错。
- `PYQCU_CUDA_BLOCK_SIZE`：CUDA/DCU 生产内核运行时启动 block size，
  可选 `16/32/64/128/256`（默认 `256`）。
- `PYQCU_MG_COARSE_C64=1`：c128 细层/c64 粗层混合 Legacy-MG 层级；追加
  `PYQCU_MG_FINE64=1` 启用 c64 细层平滑镜像。
- `OMP_NUM_THREADS` / `KUPL_OMP_THREADS`：`kupl-qcu` 的 OpenMP 线程数。
- 生产运行不得设置 `PYQCU_MG_GATE_OFF`；有效 MG 运行在 `last_report` 中必须
  满足 `preconditioner_gate_events == 0` 且 `preconditioner_gate_disabled ==
  False`。

## 常见故障

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: Cython` | 使用 `--no-build-isolation` 但环境缺少 Cython/numpy | 去掉 `--no-build-isolation`，或先安装 `Cython` 与 `numpy` |
| 找不到 `cmake` 或 MPI 头文件 | 缺少 KUPL 构建工具链 | 安装 CMake 与 MPI，或用 `PYQCU_SKIP_NATIVE_BUILD=1` 做纯 Torch 安装 |
| CUDA 构建被跳过 | 缺少 `nvcc` 或主机编译器失败 | 安装 CUDA/DTK 工具链，或使用 `PYQCU_BUILD_BACKEND=kupl` |
| `pip install` 像卡住 | pip 下原生编译静默 | 等待；进度写入 `/dev/tty`（若可用） |
| `No space left on device` | `/tmp` 为小 tmpfs | 安装前将 `TMPDIR` 指向更大磁盘 |
| `python -m pyqcu --json` 无 `kupl`/`cuda` | 原生库未构建或不在查找路径 | 重新按后端构建，或设置 `PYQCU_KUPL_LIB` / `PYQCU_CUDA_LIB` |
| KUPL 报 `FileNotFoundError` | 包内 `libqcu.so` 缺失 | 用工具链重装，或把 `PYQCU_KUPL_LIB` 指向已有库 |
| CUDA 构建后 import 失败 | 库针对不同 GPU/DCU 架构构建 | 在目标设备上重编，或嵌入兼容架构 |
| `process_grid ... does not match MPI size` | `prod(grid_size) != MPI size` | 修正 `grid_size` 或 rank 数 |
| `no Legacy levels` | `min_size` 大于本地尺寸 | 降低 `min_size` 或使用更大的本地格点 |
| `coarse_assets ... does not match` | cache 身份/形状/精度不匹配 | 用同一格点/block/精度重建 cache，或使用 in-run assets |
| 残差高于验收门 | 口径/精度不对或未收敛 | 检查 `last_report`（`converged`、`relative_residual`、`preconditioner_gate_events`），并用 `pyqcu.matvec` 重算；c64 floor 为 `max(atol, 2048*eps32) ≈ 2.4414e-4` |
| `mpirun` 退出 135（`Bus error`） | OpenMPI 共享内存池所在 `/tmp` 已满 | 将 `TMPDIR` 与 `OMPI_MCA_orte_tmpdir_base` 指向可写空间，或清理过期 MPI 临时文件 |
| GitLab `Host key` / SSH 失败 | 网络或主机键问题 | 使用 Gitee 镜像或重试，不要全局关闭校验 |

其他已知边界：一个进程对应一个 MPI rank 与一张设备；奇偶布局要求本地格点各向
为偶数；范数请使用根辅助函数 `pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT`
或张量范数；complex128 场的 `kappa` 应传 Python float 或 float64 张量；在其他机器构建的
原生库可能 import 成功但首次调用失败，基准测试须记录库路径与 SHA-256。0.4.1
修复了 NVIDIA CUDA 构建问题（`multigrid_quda_setup.h` 的 `unknown asm
constraint letter 'v'`），DTK 库与资产 hash 保持不变。
