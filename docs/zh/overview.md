# 概览

PyQCU 在四维格点上计算 Wilson/Clover Dirac 算子、stout/Wuppertal 涂抹、
Krylov 求解、多重网格层级与 3D Laplacian 本征对。同一套 Python API 驱动
三条执行路径：

| 后端 | 模块 | 运行位置 |
|---|---|---|
| Torch/CANN | `pyqcu.torch` | CPU、CUDA、昇腾 NPU |
| KUPL CPU | `pyqcu.kupl` | 独立的 C++17 MPI+OpenMP CPU 库 |
| CUDA/DCU | `pyqcu.cuda` | CUDA/DCU，经 Cython 桥 |

本版本为 0.1.26。Torch 路径总是可用。KUPL 与 CUDA/DCU 是可选原生库；
`python -m pyqcu --json` 会报告是否找到。

## 数据布局

张量采用 channel-first，四个时空轴在最后：

| 对象 | 形状 |
|---|---|
| 规范场 | `[3, 3, 4, X, Y, Z, T]` |
| 费米子场 | `[4, 3, X, Y, Z, T]` |
| Clover 项 | `[4, 3, 4, 3, X, Y, Z, T]` |
| 奇偶分离场 | `[2, 4, 3, X, Y, Z, T/2]` |

ward 索引为负数（`wards["x"] == -4`、`wards["t"] == -1`），张量带额外
前缀轴时仍正确。

`kappa = 1 / (2 * mass + 8)` 与 `csw` 相互独立。complex128 场请把 `kappa`
传成 Python float 或 float64 张量；默认 float32 张量标量会舍入 Clover
系数。

## 验证安装

```bash
python -m pyqcu           # version, paths, backend availability
python -m pyqcu --json    # machine-readable
python -m pyqcu --selftest
```

`--selftest` 在每个可用后端上解一个小系统。缺失 KUPL/CUDA 库会报告
`SKIP`，不是失败。

## 包层次

| 模块 | 用途 |
|---|---|
| `pyqcu.api` | 后端无关的配置、结果、能力与 Protocol |
| `pyqcu.lattice` | gamma/Gell-Mann 矩阵、SU(3) 检查、规范场/源生成 |
| `pyqcu.torch` | Torch/CANN dslash、涂抹、求解器与数值工具 |
| `pyqcu.kupl` | KUPL CPU 库的 `ctypes` 绑定与 Legacy-MG 包装 |
| `pyqcu.cuda` | CUDA/DCU 的 Cython 桥、runtime 与多重网格包装 |
| `pyqcu.solver` | 跨后端的统一 Krylov 与 Multigrid 选择器 |
| `pyqcu.tools` | MPI/布局、HDF5、环境、预算与绘图工具 |

## 下一步

* {doc}`quickstart` — 安装、首次求解、预期输出。
* {doc}`usage` — 生产用法：多重网格、原生求解、多右端项、混合精度、
  涂抹、HDF5。
* {doc}`solvers` — 求解器选择与精确调用签名。
* {doc}`install` — 原生构建与环境变量。
* {doc}`troubleshooting` — 常见故障与修复。
