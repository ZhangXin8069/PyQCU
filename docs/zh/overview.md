# 概览

本版本为 PyQCU 0.4.1。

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

## 0.4.1 更新要点

* **NVIDIA CUDA 构建修复**：`multigrid_quda_setup.h` 的四个 float 舍入辅助函数
  （`qcu_mul_rn`、`qcu_add_rn`、`qcu_sub_rn`、`qcu_fma_rn`）仅在
  `__AMDGCN__` / `__HIP_PLATFORM_AMD__` 下保留 DTK/AMDGPU inline asm；NVIDIA nvcc
  改走标准 `__fmul_rn` / `__fadd_rn` / `__fsub_rn` / `__fmaf_rn` 内建，`pip install`
  不再因 `unknown asm constraint letter 'v'` 失败并回退为 KUPL-only wheel；
  DTK 路径与逐位资产门保持不变（库 hash 相同）。
* **验证**：0.4.1 源码树保持通过 0.4.0 门禁（快速门 30/30、文档示例 54 ok /
  6 skipped / 0 failed、release_check 16/16）；Torch/KUPL 同步缺口仍按下一阶段
  任务跟踪。
* **0.4.1 之后的开发增量（未发布，main 分支）**：KUPL 补齐 physical prolong/restrict、
  粗层 A 求解、`GroupSolveQcu`、持久 `PreconditionerQcu` 与 tagged transition stencil
  构建器（KUPL 52 声明 / 0 个 CUDA-only，与 CUDA 同输入数值对照 PASS），融合多右端
  支持多 rank、c128/c64 混合粗层与 fine64 镜像，并修复 KUPL MG 迭代数回读；正式发布版本仍以 PyPI 0.4.1
  （46/6）为准。

## 0.4.0 更新要点

* **融合多右端内核**：CUDA 原生 Legacy-MG group solve 与 standalone even-odd
  Clover BiCGStab 融合批量内核（持久预条件对象、批量 halo 交换、批量粗层
  BiCGStab 与 restrict/prolong）、Torch 批量 Legacy-MG 驱动与 standalone 批量、
  KUPL 原生批量内核并新增 4 个 ABI（KUPL 声明 46 个、6 个已知 CUDA-only）。
  `pyqcu.mrhs` 报告 `native_multi_rhs_kernel`、`fused_multi_rhs_kernel`、
  `native_rhs_tile` 与批处理 scope；L24 2-DCU 48 源 MG 求解降至 88.77 s
  （较融合前库 1.18×）。
* **C++ levels=3 transition builder**：tagged Galerkin transition stencil 与
  其中 null 基/内层 probe 求解在 CUDA 上默认走 C++ 路径
  （`applyMultigridBuildTransitionStencilQcu`，可用
  `PYQCU_MG_TRANSITION_CPP` / `PYQCU_MG_TRANSITION_INNER_CPP` 回退），增加中心块
  条件数门并记录 `stencil_backend` / `inner_solver` 来源；L32 block-2 构建时间
  由 323 s 降至 39–40 s。
* **MG in-run setup 优化**：native cuBLAS bypass、device demux 默认开启、lonv
  本地拷贝与通信重叠、分布式 c64 BiCGStab 单流循环、null builder 跨列复用探针、
  dual-run 融合 stencil dslash、probe-source 去重与 2D `dual_null` 网格、
  contract 累加器标量化、null/Clover AoS staging。L24/L32 `stencil_seconds`
  较 fed9 基线累计降低 23.6% / 24.2%（L24 setup 4.53 s、L32 setup 10.83 s，
  相对 QUDA 总量约 32 s / 50 s）。
* **缺陷修复**：FGMRES restart `s[m]` 归零、fine64 预条件跨 stream 竞态
  （L32 NaN 根因）、粗层批量 BiCGStab 小 rho 回退判定、`#pragma optimize(5)`
  位置、KUPL 路径 `_SET_PTRS_LEGACY_LAYOUT_` 设置，以及 CUDA 打包修复
  （`.cu` 不再显式 `#include <algorithm>`、`CMAKE_CUDA_STANDARD 11`，消除
  NVIDIA nvcc + GCC 12.4 的 `bits/stl_algo.h` 解析失败）。
* **已知限制（0.4.0；NVIDIA 构建已在 0.4.1 修复）**：NVIDIA GPU 上 CUDA 后端仍无法编译，因
  `multigrid_quda_setup.h` 使用 DTK/AMDGPU inline asm（`v_fma_f32` 与 `"v"`
  约束），`pip install` 会回退为 KUPL-only wheel；Torch 与 KUPL 尚未与 CUDA
  完全同步（0.4.0 当时为 6 个 CUDA-only ABI，当前树为 0 个；Torch 无原生融合
  多右端内核且 MG setup 慢、KUPL 融合 mrhs 已支持多 rank/混合粗层/fine64；L32 4-rank 生产
  测试组见 2026-12-22 任务书）。
* **验证**：快速门 30/30 PASS、文档示例 54 ok / 6 skipped / 0 failed、
  KUPL/CUDA ABI 门 46 导出（6 个已知 CUDA-only；当前树 52/0）、L8/L16 三端一致性、L24
  2-DCU 与 L32 4-DCU 生产实测（默认 MG / best-MG / 混合精度 BiCGStab / tuned
  QUDA 参考）及 CPU 解对照 PASS。

## 0.3.1 更新要点

* **根 API 文档**：所有面向用户的指南、README 与概览均改为根快捷入口
  （`pyqcu.mrhs`、`pyqcu.matvec`、`pyqcu.laplace_matvec`、`pyqcu.laplace_eigen`、
  `pyqcu.stout_smear` 及根生产辅助函数）的可运行实例，中英文代码块保持同步。
* **补齐 Torch Legacy-MG 缺口**：parity 层级支持共享 33-tensor
  `lonv/hnn/hdg/sit` 粗缓存（`coarse_assets`）；`LegacyMultigrid` 新增
  `outer_solver="fgmres"`（FGMRES(10) + 原生风格 MR pre/post 平滑 V-cycle，
  默认 `mu_pre=0, mu_post=20`）。
* **根 `pyqcu.mrhs` 扩展**：Torch 支持 `support_parity`、`outer="fgmres"`、
  `mu_pre/mu_post`、`coarse_assets` 与 `mixed_precision=True`；原生
  `kupl`/`cuda` 支持 `levels=1` 共享 setup 独立 Clover BiCGStab、可选
  `mixed_precision=True`，以及 `levels>=2` 真实原生 Legacy 多重网格（CUDA 2–4 层/
  多 rank；KUPL 2 层）。
* **跨节点验证**：2 节点 8 rank 通过 Torch/KUPL/CUDA 门面对照、Laplacian 本征对
  与原生 MRHS 求解；同节点 4 rank 综合门与单测契约通过。
* **语言规范**：第一方代码注释/docstring 使用英文；docs/logs/skills 以中文为主；
  README 与 ReadTheDocs 中英文并行。
* **审计台账**：通过彻底审查的子模块在 `logs/v20261220.txt` 中标记字面
  `[PASS-v20261220]`；未审计区域明确保留为待查。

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
  `LatticeSet::clover_full_apply`，无新内核）；2026-12-21 补齐融合批量
  `applyCloverBistabCgMultiRhsQcu`、`applyCloverMultigridPreconditionerInitQcu`/
  `EndQcu`、`applyCloverMultigridMultiRhsQcu`；当时 46 个 CUDA 兼容符号、6 个 CUDA-only
  （2026-12-22 当前树为 52/0）。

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

## 根快捷示例

五个生产门面与生产布局辅助函数均直接导出在顶层包上，统一采用四段式生命周期
`give(...) -> init() -> run() -> end()`；输入/输出列表按引用持有，可在
`init()` 与 `end()` 之间替换：

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
smeared = [torch.zeros_like(U)]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=[U],
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    stout_smear_batch=1, backend="torch", nstep=1, rho=0.125,
)
smear.init()
smear.run()
smear.end()
field = torch.randn((4, 3, *lat), dtype=dtype, device=device)
image = [torch.zeros_like(field)]
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=image,
    local_fermion_in_list_in_SCxyzt=[field],
    local_gauge_in_CCDxyzt=smeared[0],
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=0.05, csw=1.160920226, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
assert pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(image[0]) > 0.0
assert float((smeared[0] - U).abs().max()) > 0.0
```

## 根快捷 API

所有生产入口都是 `pyqcu` 顶层快捷类/函数，统一采用四段式生命周期
`give(...) -> init() -> run() -> end()`。输入与输出张量始终归调用方所有；
门面按引用持有列表，`run()` 每次读取当前列表内容，因此可在 `init()` 与
`end()` 之间替换输入/输出列表。

| 快捷入口 | 用途 |
|---|---|
| `pyqcu.mrhs` / `pyqcu.dirac_mrhs` | 共享 setup 的多右端项 Legacy 多重网格（`torch` 全格/奇偶与批量算子/Krylov；原生 `levels=1` 独立 Clover BiCGStab；`outer="bicgstab"|"ca-gcr"|"fgmres"`；`mixed_precision=True`；CUDA/KUPL 融合多右端入口（多 rank、混合粗层、fine64）；其余配置如实逐源回退） |
| `pyqcu.matvec` / `pyqcu.dirac_matvec` | 完整 Wilson-Clover dslash，`backend="torch"|"kupl"|"cuda"` |
| `pyqcu.laplace_matvec` | 三维规范协变 Laplacian，三端可选 |
| `pyqcu.laplace_eigen` | 多 batch 三维 Laplacian 本征对，三端可选 |
| `pyqcu.stout_smear` | 多规范场列表 stout 涂抹，三端可选 |

87 个根生产辅助函数（`pyqcu.get_*` / `pyqcu.save_*`）覆盖 LIME/QDP/PyQUDA/
HDF5/NPY 读写、奇偶与布局互转、local/global gather、rank 几何、源构造、空间
规范场切片、Laplace 本征列表、perambulator（`SSEN`、`tSSEE`/`TSSEE`）与
12SC propagator、旋量基 `V`、动量相位、γ 矩阵、边界相位、范数与文件哈希。

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(b)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=1, dof=(12,), min_size=2, t_boundary=-1, seed=7,
)
solver.init()
solver.run()
solver.end()
residual = [torch.zeros_like(b)]
mv = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=residual,
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
mv.init()
mv.run()
mv.end()
difference = residual[0] - b
assert math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(difference)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(b)) < 1e-4
```

完整 Torch、KUPL、CUDA/DCU 根示例见 {doc}`quickstart`、{doc}`production` 与
{doc}`usage`。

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
