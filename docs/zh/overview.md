# 概览

本版本为 PyQCU 0.3.0。

PyQCU 在四维格点上计算 Wilson/Clover Dirac 算子、stout/Wuppertal 涂抹、
Krylov 求解、Legacy 多重网格层级与 3D Laplacian 本征对。一个 Python 进程
对应一个 MPI rank；同一段 Python 程序驱动三种内核：

| `--kernel` | 运行平台 | 实现 |
|---|---|---|
| `torch-qcu` | CPU、NVIDIA GPU、昇腾 NPU | PyTorch/CANN |
| `kupl-qcu` | CPU（x86_64 或 aarch64） | 独立 C++17 MPI+OpenMP 库 |
| `cuda-qcu` | NVIDIA GPU / 海光 DCU | C++ CUDA/DCU 库，经 Cython 桥调用 |

Torch 内核始终可用；KUPL 与 CUDA/DCU 是可选原生库，
`python -m pyqcu --json` 报告各自是否找到。

## 0.3.0 更新要点

* **四段式生产门面**（`give -> init -> run -> end`）：顶层 `pyqcu.mrhs`（别名
  `dirac_mrhs`）、`pyqcu.matvec`（别名 `dirac_matvec`，三端 `torch`/`cuda`/`kupl`）、
  `pyqcu.laplace_matvec`、`pyqcu.laplace_eigen` 与 `pyqcu.stout_smear`。输入/输出列表
  按引用持有，可在 `init()`/`end()` 之间替换；`*_batch` 必须整除列表长度。
* **87 个根生产辅助函数**（lazy root 导出）：LIME/QDP/HDF5/NPY 读写、PyQUDA/QUDA
  parity 布局互转、rank/local/global gather 与原子写、Laplace eigen 列表
  （`CXYZ/Cxyz/ECxyz`）、空间规范场切片、点/墙/随机/本征源、旋量基 `V`、动量模式与
  相位、γ 矩阵、边界相位字、范数/相对误差/SHA-256，以及 SSEN/tSSEE(TSSEE)/12SC
  读取（不同 perambulator/propagator 形式严格区分）。
* **正确性与性能**：8³×16 c128 与 QUDA 对照全部通过：stout 约 `1.07e-14`、matvec
  约 `6e-16`、Laplacian `L = 6M` 约 `1e-16`、本征值 `2.2e-13`（残差 `4.4e-16`）、
  mrhs 解差 `1e-8`（求解容差 `1e-8`）；4-rank torch/KUPL/CUDA 门面检查通过；L24x64
  真实 LIME 的 CUDA 生产测量记录在 2026-12-20 任务日志。
* **原生修复与优化**：CUDA Clover 内核补齐尾部线程边界检查（`idx >= lat_xyzt`），
  修复小 local 体积越界；parity 布局工具增加掩码缓存与 `out=` 预分配复用；原生
  Laplacian 会话可直接写入调用方输出张量。
* **KUPL ABI**：新增 `applyCloverDiracQcu` 薄封装（复用
  `LatticeSet::clover_full_apply`，无新内核）；42 个 CUDA 兼容符号、7 个 CUDA-only。

## 0.2.0 更新要点

* **求解器自动调优**（`python -m pyqcu.tools.solver_tune`）：联合扫描混合精度
  BiCGStab 与 Legacy 多重网格配置、自动四维 MPI 网格分割、CUDA 启动 block size
  和 KUPL OpenMP 线程数；拒绝失败或未通过独立残差/BiCGStab 门控的候选，支持
  单候选超时与 `min_wall_ms` 剪枝，并输出 JSON 缓存与
  `pyqcu.solver.profile.csv` / `pyqcu.solver.record.csv`。
* **运行时 CUDA block size**：`PYQCU_CUDA_BLOCK_SIZE` 在运行时为生产内核选择
  `[16,256]` 内的 2 的幂启动块大小；Strict 与固定宽核保持编译期上限。
* **共享 tune 引擎**：超时、`min_wall_ms`、CSV profile/record 与 `time_key`
  通过 `pyqcu.tools.tune` 对所有后端可用。

CLI 示例见 {doc}`production`，环境变量见 {doc}`install`。

## 数据布局

张量采用 channel-first，四个时空维永远是最后四轴：

| 对象 | 形状 |
|---|---|
| 规范场 | `[3, 3, 4, X, Y, Z, T]` |
| 费米子场 | `[4, 3, X, Y, Z, T]` |
| Clover 项 | `[4, 3, 4, 3, X, Y, Z, T]` |
| 奇偶拆分场 | `[2, 4, 3, X, Y, Z, T/2]` |

ward 索引使用负整数（`wards["x"] == -4`、`wards["t"] == -1`），这样张量
带额外前缀轴时仍然有效。

`kappa = 1 / (2 * mass + 8)` 与 `csw` 独立。complex128 场请传 Python float
或 `float64` 标量；默认 float32 张量标量会带来 Clover 系数舍入。

## 验证安装

```bash
python -m pyqcu           # version, paths, backend availability
python -m pyqcu --json    # machine-readable
python -m pyqcu --selftest
```

`--selftest` 在每个可用内核上求解一个小系统。缺少 KUPL 或 CUDA 库会报告
`SKIP`，不是失败。

## 下一步

* {doc}`acknowledgements` — 参考代码、归档工作流与开源软件。
* {doc}`quickstart` — 安装、首次运行、预期输出。
* {doc}`production` — cuda-qcu / kupl-qcu、真实多重网格与 MRHS 完整程序。
* {doc}`usage` — 统一求解器调用、文件读写与多 rank 执行。
* {doc}`solvers` — 求解器选择与精确调用签名。
* {doc}`install` — 原生构建与环境变量。
* {doc}`troubleshooting` — 常见故障与修复。
