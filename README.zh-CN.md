# PyQCU（中文）

[English](README.md) | **中文**

PyQCU 在 CPU 与 GPU/DCU 上求解格点 QCD Dirac 方程。一个 Python 进程对应
一个 MPI rank；同一份输入、同一段 Python 程序可在三种内核上运行：

| `--kernel` | 运行平台 | 实现 |
|---|---|---|
| `cuda-qcu` | NVIDIA GPU / 海光 DCU | C++ CUDA/DCU 库，经 Cython 桥调用 |
| `kupl-qcu` | CPU（x86_64 或 aarch64） | 独立 C++17 MPI+OpenMP 库 |
| `torch-qcu` | CPU、NVIDIA GPU、昇腾 NPU | PyTorch/CANN |

## 致谢

PyQCU 重新实现他人公开发表的格点 QCD 算法与工作流，并建立在开源数值、编译器
与文档软件之上。`refer/` 下归档的参考代码（`refer/huzc`、`refer/sush`、
`refer/kunpeng`）、`refer/git-rep/` 固定 commit 的 Git 仓库（DDalphaAMG、
DDalphaAMG-SM、PyQUDA、quda、kuqcd）以及全部开源依赖均在文档首页
[致谢](docs/zh/acknowledgements.md) 与 Read the Docs 中英文站点开头集中列出
并致谢。感谢格点 QCD 各课题组，以及 QUDA、PyQUDA、DDalphaAMG、MPI、
HIP/CUDA、PyTorch/CANN、NumPy、h5py、Cython、Sphinx 与 Read the Docs 的
作者与维护者。

## 安装

```bash
pip install pyqcu
```

要求：Python 3.9+、Linux，以及 `numpy`、`torch`、`mpi4py`、`h5py`。
KUPL CPU 库需要 C++17 编译器、CMake 与 MPI；可选的 CUDA/DCU 库需要
`nvcc`（或 DTK 的 `nvcc`）。缺少原生工具链不会让安装失败，Torch 内核仍然可用。

查看本机可运行的内核：

```bash
pyqcu --json        # 包位置与后端可用性
pyqcu --selftest    # 每个可用内核跑一次小规模求解
```

KUPL 或 CUDA 显示 `SKIP` 表示该可选原生库没有构建（或没有可见设备），不是
安装失败；`FAIL` 表示内核实际运行了，但独立残差检查未通过。

显式构建原生内核：

```bash
PYQCU_BUILD_BACKEND=kupl pip install pyqcu                        # 仅 CPU
PYQCU_BUILD_BACKEND=kupl PYQCU_REQUIRE_NATIVE=1 pip install pyqcu # KUPL 缺失即报错
PYQCU_BUILD_BACKEND=cuda pip install pyqcu                        # KUPL + CUDA/DCU
```

## 根快捷 API

所有生产入口都是 `pyqcu` 顶层快捷类/函数，统一采用四段式生命周期
`give(...) -> init() -> run() -> end()`。输入与输出张量始终归调用方所有；
门面按引用持有列表，`run()` 每次读取当前列表内容，因此可在 `init()` 与
`end()` 之间替换输入/输出列表。

| 快捷入口 | 用途 |
|---|---|
| `pyqcu.mrhs` / `pyqcu.dirac_mrhs` | 共享 setup 的多右端项 Legacy 多重网格（`torch` 全格/奇偶；原生 `levels=1` 独立 Clover BiCGStab；`outer="bicgstab"|"ca-gcr"|"fgmres"`；`mixed_precision=True`；CUDA c128 两层混合层级 `batch>1` 走融合多右端入口 `applyCloverMultigridMultiRhsQcu`（融合 Wilson/Clover/fine64-MR/FGMRES/向量内核、批量 Wilson halo send/recv、compact 块对角 Clover 与批量带保护粗层 BiCGStab（点积/向量/宽 stencil dslash/批量 halo）），standalone c128 Clover BiCGStab `batch>1` 走 CUDA-only `applyCloverBistabCgMultiRhsQcu`（compact Clover/halo-overlap 批量 Wilson/send/recv/向量/点积/真残差内核）；Torch `batch>1` 走批量 Torch 原生算子/Krylov（`native_multi_rhs_kernel=False`、`batch_kernel_granularity="batched_torch_operator_krylov"`）；KUPL 单 rank 同精度配置 `batch>1` 走 `applyCloverBistabCgMultiRhsQcu` 与 `applyCloverMultigridMultiRhsQcu`（MG FGMRES/MR 两层；`native_multi_rhs_kernel=True`），其余配置逐源回退并如实标注；`last_report` 记录 `fused_multi_rhs_kernel` 与 `native_multi_rhs_kernel` 实际范围） |
| `pyqcu.matvec` / `pyqcu.dirac_matvec` | 完整 Wilson-Clover dslash，`backend="torch"|"kupl"|"cuda"` |
| `pyqcu.laplace_matvec` | 三维规范协变 Laplacian，三端可选 |
| `pyqcu.laplace_eigen` | 多 batch 三维 Laplacian 本征对，三端可选 |
| `pyqcu.stout_smear` | 多规范场列表 stout 涂抹，三端可选 |
| `pyqcu.gauss_gauge` / `pyqcu.GaussGauge` | 确定性多场 Gaussian SU(3) 规范场生成，三端可选（原生后端内部奇偶压缩，返回规范 `[3,3,4,x,y,z,t]` 完整布局） |

87 个根生产辅助函数（`pyqcu.get_*` / `pyqcu.save_*`）覆盖 LIME/QDP/PyQUDA/
HDF5/NPY 读写、奇偶与布局互转、local/global gather、rank 几何、源构造、空间
规范场切片、Laplace 本征列表、perambulator（`SSEN`、`tSSEE`/`TSSEE`）与
12SC propagator、旋量基 `V`、动量相位、γ 矩阵、边界相位、范数与文件哈希。

```python
import math

import pyqcu
import pyqcu.cann as torch

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
raw = [torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)]
gauge_facade = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    gauss_gauge_batch=1, backend="torch", seed=7, sigma=0.1,
    dtype=dtype, device=device,
)
gauge_facade.init()
gauge_facade.run()
gauge_facade.end()
smeared = [torch.zeros_like(raw[0])]
smear_facade = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    stout_smear_batch=1, backend="torch",
    nstep=1, rho=0.125, dir_ignore=4,
)
smear_facade.init()
smear_facade.run()
smear_facade.end()
U = smeared[0]
torch.manual_seed(7)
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

完整 Torch、KUPL、CUDA/DCU 根示例见 `docs/zh/quickstart.md`、`docs/zh/core.md` 与
`docs/zh/auxiliary.md`。

## 运行一次生产求解

用户指南提供完整、可直接运行的程序：
[`docs/zh/guide/production.py`](docs/zh/guide/production.py)（单右端项）、
[`docs/zh/guide/mrhs.py`](docs/zh/guide/mrhs.py)（批量右端项）以及
[`docs/zh/guide/native_mg.py`](docs/zh/guide/native_mg.py)（最小完整原生
level-2 Legacy 多重网格）。`production.py` 读取 HDF5/LIME/NPY 规范场组态
（或生成随机规范场），可选 stout 涂抹，构造 point/wall/random 源（或读取已有
源），用选定内核与求解器求解，独立重算真残差，并写出 HDF5 解与 JSON 计时
报告。

```bash
# 4 个 MPI rank，原生 CPU KUPL 独立 Clover BiCGStab
mpirun -np 4 python docs/zh/guide/production.py \
  --kernel kupl-qcu --dtype c128 --device cpu \
  --gauge gauge_32x32x32x64.h5 \
  --lat 32 32 32 64 --grid 2 2 1 1 \
  --mass -0.277 --csw 1.160920226 --tol 1e-8 \
  --source point \
  --output solution.h5 --report report.json

# 真实 level-2 Legacy 多重网格（一个进程一张 GPU/DCU）
mpirun -np 4 python docs/zh/guide/production.py \
  --kernel cuda-qcu --device cuda:$SLURM_LOCALID --dtype c128 \
  --gauge gauge_32x32x32x64.h5 --lat 32 32 32 64 --grid 1 1 1 4 \
  --mass -0.277 --csw 1.160920226 --tol 1e-8 \
  --solver mg --levels 2 --mg-grid 4 4 4 4 --dof 12 4 \
  --source point --output solution.h5 --report report.json
```

用 `--kernel cuda-qcu` 切到 CUDA/DCU（一个进程一张卡），或
`--kernel torch-qcu` 切到 CPU/GPU/NPU。省略 `--grid` 时按 MPI rank 数自动
分配网格。`--dtype`、`--device`、`--tol`、`--mass`、`--csw`、`--lat`、
`--solver`、`--stout-nstep`/`--stout-rho` 与多重网格参数都是普通用户输入；
完整选项见 `--help` 与核心功能页。真正的多重网格求解要求 `--levels >= 2`
（`--levels 1` 只是细层 Krylov 求解）。

同一算符要解多个右端项时，用
[`docs/zh/guide/mrhs.py`](docs/zh/guide/mrhs.py)（`kupl-qcu`/`cuda-qcu`/
`torch-qcu`）：一次共享 setup、`--batch B` 个源经
`pyqcu.solver.solve_mrhs_shared` 求解、逐源独立真残差，并可加
`--compare-sequential` 对照独立 setup 的墙钟。输出为原子写入的批量 HDF5
数据集 `[batch, spin, color, X, Y, Z, T]`。

源码 checkout 中的生产驱动是 `pyqcu/testing/simple/mpi/worker.py`，它额外
提供 LIME 输入、原生多级 cache 构建/复用与完整 JSON 台账。Python 内嵌调用应
使用根快捷入口 `pyqcu.mrhs`、`pyqcu.matvec`、`pyqcu.laplace_matvec`、
`pyqcu.laplace_eigen`、`pyqcu.stout_smear`、`pyqcu.gauss_gauge` 以及
`pyqcu.get_*` / `pyqcu.save_*` 辅助函数，示例见快速开始、核心功能与辅助功能页。

## 自动调优求解器配置

`pyqcu.tools.solver_tune` 每次只调一端（CUDA/DCU、KUPL 或 Torch），需在源码
checkout 中运行（求解驱动位于不随安装包发行的 `pyqcu.testing`）。它把按 dtype
匹配的 Clover BiCGStab（c128 混合精度、c64 全精度）与 Legacy-Multigrid
参数预设，同固定 rank 数下的所有合法 4D 进程网格分解组合起来搜索。CUDA/DCU 还搜索运行时内核 block-size
（`PYQCU_CUDA_BLOCK_SIZE`，16..256 的 2 的幂），KUPL 搜索每个 rank 的 OpenMP
线程数。每个候选在独立进程中运行，带硬超时与 `min_wall_ms` 剪枝；全部中间参数、
独立残差、门控字段和计时写入 JSON 缓存以及 `pyqcu.solver.profile.csv`、
`pyqcu.solver.record.csv`（沿用 PyQCD-einsum 的 profile/record 记录方式）。
不支持的端/组合会跳过或拒绝；CUDA MG 候选必须报告
`preconditioner_gate_events == 0` 且 `preconditioner_gate_disabled == False`。

```bash
# CUDA/DCU: fixed rank count, automatic legal grid x block-size x solver preset
python -m pyqcu.tools.solver_tune --backend cuda \
  --lat 24 24 24 64 --ranks 4 --dtype c128 \
  --gauge conf.lime --source source.h5 --mass -0.277 --csw 1.160920226 \
  --t-boundary -1 --timeout 900 --budget 7200 --strategy staged

# KUPL: fixed rank count, automatic grid x per-rank threads x solver preset
python -m pyqcu.tools.solver_tune --backend kupl \
  --lat 24 24 24 64 --ranks 16 --dtype c128 \
  --gauge conf.lime --source source.h5 --threads 18 9 36 --timeout 900

# Torch: one rank, HDF5 or LIME input
python -m pyqcu.tools.solver_tune --backend torch --lat 8 8 8 16 --ranks 1 \
  --dtype c128 --gauge gauge.h5 --source source.h5 --quick --timeout 300
```

加 `--dry-run` 只打印候选计划，`--strategy full` 展开完整笛卡尔积，
`--metric total` 按 setup+solve 总时间排序，`--quick` 做短冒烟扫描。完整契约
与发布门见 `skills/pyqcu-tune/SKILL.md`。

## 输入与输出

PyQCU 使用 HDF5 数据集 `data`，时空维永远是最后四轴：

| 对象 | 形状 | 说明 |
|---|---|---|
| 规范场组态 | `[3, 3, 4, X, Y, Z, T]` | complex64 或 complex128 |
| 费米子源 | `[4, 3, X, Y, Z, T]` | complex64 或 complex128 |
| 解 | `[4, 3, X, Y, Z, T]` | 与求解精度相同 |

`kappa = 1 / (2 * mass + 8)` 由 `--mass` 导出；`--csw` 独立给出。complex128
场的 Clover 系数要用 Python float 或 float64 标量；默认 float32 张量标量会带来
约 `2**-27` 的舍入。

PyQUDA/QDP 的规范场、源、解与 Laplace 本征矢文件（`.lime`、`.npy`、`.npz`，
full 或 parity-compressed）与 PyQCU 布局之间的转换由根辅助函数完成，例如
`get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC`、
`save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT`、
`get_whole_fermion_in_SCXYZT_from_whole_fermion_in_TZYXSC`，也可使用
`python -m pyqcu.tools.convert` CLI。详见用户指南的“格式转换”与
“真正的多重网格（level >= 2）”页。

## 退出状态、SKIP 与 FAIL

生产程序中：

| 状态 | 含义 |
|---|---|
| `PASS` | 独立重算的 `||D x - b|| / ||b||` 低于验收线（所选精度的 `max(10*tol, 2048*eps)`）。 |
| `FAIL` | 求解运行了，但独立残差未达标，或出现非有限值；不发布解文件。 |
| `SKIP`（退出码 2） | 请求的原生内核未安装或没有可见设备；没有产生测量。 |

`pyqcu --selftest` 的 `SKIP` 是逐内核报告的，不是安装失败。

常见问题：

* **`grid does not divide lattice` / `local lattice must be even`** —
  选择能整除 `--lat`、且每个 rank 局部维度为偶数的 rank 网格。
* **KUPL `FileNotFoundError`** — 没有 `libqcu.so`；用 C++/MPI 工具链重装，
  或把 `PYQCU_KUPL_LIB` 指向已有库。
* **CUDA 构建成功后导入失败** — 库是为另一种架构编译的；在目标 GPU/DCU 上重建。
* **c64 残差停在 `2e-4` 附近** — 这是 complex64 的精度地板
  （`2048*eps32 ≈ 2.44e-4`）；生产容差请用 `--dtype c128`。
* **一个 rank 一张卡** — 不要在一个进程里创建多个 GPU worker；跨卡用 MPI 网格。
* **`srun` 会启动互相独立的单例 MPI 进程** — 用 `srun --mpi=pmix`（或
  `mpirun`）让 rank 互相可见。程序检测到“启动器请求多个任务、MPI 却只有
  1 个 rank”时会直接报错，避免每个进程都写同一个输出文件。
* **跨内核比较** — 给每次运行传同一个 HDF5 源（`--source file
  --source-file source.h5`）。每次独立生成随机源会产生不同右端项，此时解
  不可比，尽管各自的残差都有效。

## 文档

* English — https://pyqcu.readthedocs.io/en/latest/
* 中文 — https://pyqcu.readthedocs.io/zh-cn/latest/

用户指南覆盖安装、完整生产程序、求解器选择、混合精度与排错。两个站点都由
Sphinx 从 `docs/en/` 与 `docs/zh/` 构建。

## 代码托管

| 平台 | 用途 | 地址 |
|---|---|---|
| GitLab（gitlab.itp.ac.cn） | 国内开发——主开发仓库 | https://gitlab.itp.ac.cn/ZhangXin8069/PyQCU |
| Gitee | 国内发布——国内镜像 | https://gitee.com/zhangxin8069/PyQCU |
| GitHub | 国外发布——海外镜像 | https://github.com/zhangxin8069/PyQCU |

## 许可证

MIT。见 [LICENSE](LICENSE)。

---

## 开发者内容

以上是用户契约。开发材料刻意不放在首屏：

* `docs/dev/` — 原生构建/ABI 细节、性能测量协议、历史对照、测试与基准入口。
* `skills/` — 项目技能库（环境配方、后端内部、调优、发布流程）。
* `logs/` — 当前运行日志与阶段报告；归档报告通过 git tag 读取。
* `pyqcu/testing/` — 集成/性能/QUDA 套件与生产驱动，不随 wheel 发行；
  正式快速门是 `python -m pyqcu.test --quick`。

从源码构建：

```bash
git clone git@gitlab.itp.ac.cn:zhangxin8069/PyQCU.git
cd PyQCU
source ./env.sh
bash ./install.sh kupl    # CPU KUPL backend
bash ./install.sh cuda    # CUDA backend + Cython bridge
QCU_DCU_CUDA_COMPILER=/path/to/dtk/nvcc bash ./install.sh dcu
```
