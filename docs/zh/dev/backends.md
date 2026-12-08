# 原生后端与 ABI

Torch/CANN 层始终可用；KUPL 与 CUDA/DCU 是可选原生库，`python -m pyqcu --json`
报告各自是否找到。

## 库查找顺序

`pyqcu.kupl.qcu` 依次查找：

1. `PYQCU_KUPL_LIB`；
2. 安装包内的 `pyqcu/kupl/libqcu.so`；
3. 源码 checkout（`cpp/kupl/qcu/libqcu.so`）。

CUDA/DCU 桥（`pyqcu.cuda.qcu`）是 Cython 扩展，只在编译器与 CUDA/DCU 库可用时
构建；扩展使用 `$ORIGIN` rpath，从包内加载 `pyqcu/cuda/libqcu.so`。

从源码 checkout 构建：

```bash
source ./env.sh
bash ./install.sh kupl    # CPU KUPL backend
bash ./install.sh cuda    # CUDA backend + Cython bridge
QCU_DCU_CUDA_COMPILER=/path/to/dtk/nvcc bash ./install.sh dcu
```

## 构建变量

| 变量 | 默认 | 含义 |
|---|---|---|
| `PYQCU_BUILD_BACKEND` | `cuda` | `kupl`、`cuda` 或 `dcu`；控制 GPU 构建尝试 |
| `PYQCU_SKIP_NATIVE_BUILD` | 未设 | `1` 跳过全部原生构建 |
| `PYQCU_REQUIRE_NATIVE` | 未设 | `1` 使请求的后端缺失成为硬错误 |
| `PYQCU_KUPL_BUILD_DIR` | `cpp/kupl/qcu/build` | KUPL CMake 构建目录 |
| `PYQCU_KUPL_LIB` | 包内库 | 显式 KUPL 运行时库路径 |
| `KUPL_BUILD_TESTS` | pip 时为 `OFF` | 构建 KUPL CTest 可执行文件 |
| `KUPL_ENABLE_NATIVE` | `OFF` | 按本机 CPU 架构编译 |
| `KUPL_ENABLE_LTO` | `OFF` | 链接时优化 |

## 扁平 ABI

三个连续张量桥接 Python 与 C++：

| 数组 | 类型 | 内容 |
|---|---|---|
| `params` | int32[58] | 几何、rank 网格、dtype、plan、parity、求解控制、当前槽位 |
| `argv` | real[8] | mass、容差、sigma、四个 MG 容差、槽 7 的 `csw` |
| `set_ptrs` | int64[101] | 后端资源指针；槽 100 是四方向边界相位掩码 |

`pyqcu/cuda/define.py` 与 `cpp/cuda/qcu/include/define.h` 必须同步。
`_SET_PLAN_` 选择操作：`-2` Laplacian、`-1` Gauss gauge、`0` Wilson dslash、
`1` BiStabCG/CG、`2` Clover dslash。

普通事务是：

```text
applyInitQcu -> operation 与同槽 getter -> applyEndQcu
-> params[_SET_INDEX_] += 1
```

`applyEndQcu` 按**当前**索引释放对象，不能先递增。普通 scratch 使用
`set_ptrs[0:30]`；30 之后保留给 coarse/strict 资产。新代码应使用
`pyqcu.cuda.QcuRuntime.call/operation()`。

## 执行拓扑

一个 Python 进程 = 一个 MPI rank = 一张 GPU/DCU/GPGPU。跨设备并行使用 MPI
rank 网格，绝不在一个进程内创建多个设备 worker。原生后端从
`params[_LAT_*]` 读取**本 rank 局部**格点，从 `params[_GRID_*]` 读取进程网格，
两者乘积必须等于全局格点。每个局部维度必须是偶数，因为奇偶布局把 `T`
压缩为 `T/2`。

`pyqcu/cuda/_multi_gpu.py`（`MultiGpuMultigrid`）是显式 opt-in 的测试驱动，
不是生产模板。

## 布局

| 对象 | 形状 |
|---|---|
| 规范场 | `[3, 3, 4, X, Y, Z, T]` |
| 费米子场 | `[4, 3, X, Y, Z, T]` |
| 奇偶拆分费米子 | `[2, 4, 3, X, Y, Z, T/2]` |
| 奇偶拆分规范场 | `[2, 3, 3, 4, X, Y, Z, T/2]` |
| Clover 项 | `[4, 3, 4, 3, X, Y, Z, T/2]` |

PyQCU 写出的 HDF5 内部使用 `zyxt` 序，在边界经
`ccdxyzt2ccdptzyx`/`scxyzt2psctzyx` 转换。
