# Simple MPI 完整用户指南

本文档详述 `pyqcu/testing/simple/mpi/` 的架构、输入、参数、OpenMPI 绑定、CUDA
设备选择、粗算子缓存、输出、报告、正确性门限和故障排查。

## 目录

1. 入口与设计目标
2. 文件结构
3. 端到端执行流程
4. 运行前提
5. LIME、HDF5、source 和物理参数
6. 公共启动器参数
7. 4D process grid
8. Multigrid 参数与缓存
9. KUPL 后端
10. CUDA 后端
11. OpenMPI 进程绑定
12. 工作目录与文件发布
13. JSON 报告字段
14. 状态、退出码和真残差
15. 完整命令示例
16. 故障排查
17. 已知限制
18. 验证清单

## 1. 入口与设计目标

生产求解公共入口：

```text
pyqcu/testing/simple/mpi/solve_case.py
```

内部 worker：

```text
pyqcu/testing/simple/mpi/worker.py
```

`worker.py` 的 `--verbose` 只用于内部调试：KUPL 会转发 verbose，CUDA 会把 verbose
写入 QCU params。日常用户应通过 `solve_case.py` 启动，不需要直接传该选项。
生产调优用的三个 worker 选项（2026-12-07）：

- `--two-stage [--two-stage-atol 1e-6 --two-stage-mu-post 8]`：同一进程先在
  同一 smeared gauge 上跑 c64 V-cycle（levels=1、MR 平滑），把解 upcast 作为
  c128 BiCGStab 的初值（`_MG_USE_INIT_GUESS_=1`）。c64 阶段只为预条件，
  最终 c128 解与独立真残差判据不变。
- `--init-guess PATH`：读取 HDF5 解（全局 `[4,3,x,y,z,t]`）作为 x0；
  跨进程两段式用。
- `--gauge-sha256 HEX`：LIME 规范场走 slab 读取路径（rank 0 校验整文件
  SHA256 后广播）。不传时保持旧的整文件读取 + SciDAC CRC；L48 上用旧路径
  setup 会超过 10 分钟。
- `--residual-only`：跳过求解，只对 `--init-guess` 给出的解重算独立真残差
  （用于求解已写出解、但残差步骤因内存上限被杀的场合）。解的写出现已排在
  残差之前，残差错杀不再丢解。

`simple/` 的每个公开脚本在本目录都有同名 MPI 特化入口。完整的 source→MPI
模式、后端和输出映射见 [`MAPPING.md`](MAPPING.md)。其中 `check_*`、`prepare_case`
和纯格式转换是 rank0-root；`*_bistabcg`、`quda_multigrid` 委托现有 native MPI
benchmark；`build_full_mg_cache.py` 使用 native MPI 分布式 slab 构建；
`qcu_multigrid`、`kupl_multigrid` 复用 `solve_case.py`/`worker.py`；
`compare_*` 仅作为隔离 MPI job 的串行编排器；`test_coarse_cache.py` 使用
rank-slab。所有入口统一拒绝非 2 次幂 rank 数。

设计目标：

- 从 PyQUDA 常用 LIME 直接启动。
- 默认只跑小格点 `8x8x8x16`。
- 由同一启动器管理输入准备、source、coarse cache、mpirun 和 JSON 汇总。
- KUPL 与 CUDA 都使用真实四维 MPI process grid，而不是每 rank 复制整题。
- CUDA 生产拓扑固定为一 Python 进程 = 一 MPI rank = 一 GPU/DCU/GPGPU。
- 求解后用独立 NumPy Wilson-Clover 重构计算相对真残差。
- 让用户可通过 `--dry-run` 检查实际 `mpirun` 命令和绑定。

非目标：

- 不替代大格点生产性能测量。
- 不自动跨节点调度。
- 不实现单进程多 GPU 的整题复制；`MultiGpuMultigrid` 仅是显式调用的测试专用
  例外，不属于生产拓扑。
- 不把 LIME 子体积解释为物理周期组态。

## 2. 文件结构

| 文件 | 职责 |
|---|---|
| `solve_case.py` | 用户入口；LIME 读取、切片、source、coarse cache、mpirun、报告合并 |
| `worker.py` | MPI 子进程入口；KUPL delegate 或 CUDA 分布式 MG |
| `_common.py` | LIME/HDF5、grid、local geometry、coarse hyperslab、layout 转换 |
| `_entrypoint.py` | rank-0 集体退出、原子发布、rank 校验、trace 清理和 delegated launcher |
| `_compare.py` | 后端隔离编排和聚合报告 |
| `check_*.py`、`prepare_case.py`、`*2*` | rank0-root 检查、准备与格式转换 |
| `qcu_*`、`quda_*`、`kupl_*` | 对应后端的 delegated/native MPI 入口 |
| `build_full_mg_cache.py` | native MPI null-vector、overlap stencil 和全局 cache 原子发布 |
| `test_coarse_cache.py` | 多 rank HDF5 slab、shape/dtype/hash 和 fail-closed 校验 |
| `MAPPING.md` | 全部公开父入口的逐项映射 |
| `test_mpi_contract.py` | grid、LIME magic、切片、库选择和 mpirun 命令契约测试 |
| `test_counterparts.py` | 入口覆盖、rank 拒绝、DRY_RUN、trace 和原子发布契约测试 |
| `README.md` | 快速入口和绑定摘要 |
| `USER_GUIDE.md` | 本详细指南 |

## 3. 端到端执行流程

```text
LIME/HDF5
   |
   v
solve_case.py
   |-- 读取 metadata，解析 mass/csw
   |-- 切出 --lat 前缀块
   |-- 生成/读取 source
   |-- 计算 case tag 和 work dir
   |-- levels>1 且 restart!=0: 以相同 ranks/grid 分布式构建 coarse cache
   |-- 构造 mpirun 和 env
   v
mpirun -np N
   |
   v
worker.py
   |-- 校验 grid == N
   |-- 计算 rank coordinate/local lattice/local starts
   |-- KUPL: 调用 kupl_multigrid.py 路径
   |-- CUDA: rank-local gauge/source/clover/MG solve
   |-- 分布式独立 NumPy true residual
   |-- rank 0 gather solution
   |-- rank 0 写 report
   v
solve_case.py
   |-- 检查 worker exit code 和 report
   |-- 合并原始 LIME 与启动命令信息
   v
solution_mpi_*.h5 + report_mpi.json
```

## 4. 运行前提

### 4.1 Python 与 MPI

需要：

- Python >= 3.10。
- `mpi4py`。
- 可执行 `mpirun`。
- NumPy、h5py。
- 对应后端依赖。

从仓库根目录执行：

```bash
source ./env.sh
python -c 'from mpi4py import MPI; print(MPI.COMM_WORLD.size)'
mpirun --version
```

`solve_case.py` 不只修改父进程环境；它还会在 `mpirun -np ...` 后显式加入
`/usr/bin/env PYTHONPATH=<current-repo>:... PYQCU_ROOT=<current-repo>`，再启动
worker Python。即使 HMPI/OpenMPI 未可靠继承父进程 `PYTHONPATH`，所有 rank 仍从当前
仓库导入，不会混用旧 `PyQCU-test*` 的 worker 和当前仓库的输入。

### 4.2 KUPL

需要：

- `cpp/kupl/qcu/libqcu.so`，或 `PYQCU_KUPL_LIB` 指向其他库。
- OpenMP runtime。
- MPI 库与 `mpi4py` 匹配。

检查：

```bash
test -f cpp/kupl/qcu/libqcu.so
```

### 4.3 CUDA

需要：

- `pyqcu.cuda.qcu` Cython 扩展。
- `libqcu.so`。
- 至少一个 visible CUDA GPU。
- 与 GPU 架构匹配的 native library。

检查：

```bash
python - <<'PY'
import torch
from pyqcu.cuda import qcu
print('cuda', torch.cuda.is_available(), torch.cuda.device_count())
print('applyCloverMultigridQcu', hasattr(qcu, 'applyCloverMultigridQcu'))
PY
```

## 5. LIME、HDF5、source 和物理参数

### 5.1 gauge 输入优先级

- `--gauge` 非空：使用该 LIME/HDF5。
- 否则使用 `--lime`。
- 默认 `--lime` 为 `~/data/beta6.20...L24x64_cfg_9950.lime`。

### 5.2 LIME 兼容

`_common.is_lime_file()` 读取文件前 4 字节 magic：

```text
45 67 89 ab
```

因此：

- 扩展名大小写不影响识别。
- 即使文件没有 `.lime` 后缀，只要 magic 正确也会按 LIME 读取。

读取支持：

- `scidac-private-file-xml`
- `scidac-file-xml`
- `scidac-record-xml`
- `scidac-private-record-xml`
- `ildg-binary-data`
- `scidac-checksum`
- `clovCoeff`
- `Mass`

payload 必须：

- `datacount=4`
- `colors=3`
- precision `F` 或 `D`
- 长度严格等于 `X*Y*Z*T*4*3*3*itemsize`

### 5.3 子体积

若 LIME 为 `[24,24,24,64]`，而 `--lat 8 8 8 16`：

```text
gauge = full[:, :, :, 0:8, 0:8, 0:8, 0:16]
```

该前缀块保留原始 link。边界缝不是原格点的周期 seam，因此：

- 真残差可检验求解器和 MPI halo 实现。
- 结果不应作为物理论文数据。
- 不同子体积之间没有周期一致性要求。

### 5.4 source

未提供 `--source` 时，启动器用：

```python
numpy.random.default_rng(seed)
real = rng.normal(...)
imag = rng.normal(...)
source = (real + 1j*imag).astype(complex64/128)
```

shape：

```text
[spin,color,X,Y,Z,T]
```

提供 `--source` 时：

- HDF5 dataset `data` 或 `.npy`。
- 可以大于目标格点，启动器取同一前缀子体积。
- dtype 会转换到 `--dtype`。

#### KUPL 逐层混合（`--mixed-coarse`）

`--mixed-coarse` 让 KUPL worker 构建 **c128 细 / c64 粗**的 Legacy 层级
（G10）：细层算子与真残差保持 c128，最粗层用 c64 stencil 与 float
BiCGStab。当前限制：`--levels 2`、单 rank、文件 gauge（slab-dir 的 c64
粗层构建未接线）。verbose 下会看到
`PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG: mixed c64 coarse converged=1`。

#### 多右端项（`--num-src N`）

`--num-src N`（默认 1）让一个 worker 进程/一次 setup 求解 N 个 RHS：

- `N > 1` 时 `--source` 必须是 HDF5，`data` 形状
  `[N,4,3,X,Y,Z,T]`（第一轴为源编号），每个 rank 读取自己的空间 slab；
  不支持 `--num-src` 与 `--source-slab-dir`/`--init-guess` 组合。
- Torch/KUPL/CUDA 路径都在**同一个 gauge/Clover/层级上下文**上逐个 RHS
  调用求解器；每个 RHS 都有独立的真残差、迭代数与墙钟，报告新增
  `num_src`、`per_source`、`wall_seconds_per_source`、
  `iterations_per_source`、`wall_seconds_total`。
- 解文件：`N > 1` 时 `--output out.h5` 写成 `out.src1.h5 … out.srcN.h5`
  （`N == 1` 仍写 `out.h5`，旧行为不变）。
- CUDA 路径实测（L24x64、4 rank/4 DCU、c64 E20/grid4 cache）：4 自旋源
  合计 solve 15.4 s，真残差 5.0–6.3e-10；同一作业一次 setup 对比 4 次
  独立运行约 2.6× 作业墙钟。

`--mrhs-warm`（实验，默认关）：每个额外源以上一源解为初值
（`_MG_USE_INIT_GUESS_=1`）。4 自旋源实测**无收益**（迭代 234 vs 234，
墙钟 15.50 vs 15.53 s），仅作为 Krylov recycling 的实验入口保留；
报告新增逐源 `fgmres_iterations` 与 `fgmres_iterations_total`。

#### 源列表批处理（`--source-list FILE`，P4）

`--source-list FILE` 让**一个作业/进程**处理多个单源文件，把每个文件
`[4,3,X,Y,Z,T]` 依次流式写入批源 `[N,4,3,X,Y,Z,T]`，随后走上面的 MRHS
循环：

- 列表文件每行一个 HDF5/NPY 源路径（相对路径按列表文件所在目录解析），
  空行与 `#` 注释忽略；与 `--source`/`--source-direct` 互斥，不能再传
  `--num-src`（数量由列表决定）。
- 收益：进程启动（~25 s）、gauge 装载、Clover 构建、cache 读取与层级
  只在作业开始时付一次；perambulator 式"每时间片一个源文件"的生产
  不必为每个源单独提交作业。
- 实测（作业 75562483，同作业/主机/环境，4 rank/4 DCU）：两个独立单源
  进程 37+38=**75 s**，一个 2 源 campaign **44 s（1.70×）**；第二个源的
  边际成本 **~9.5 s**（独立运行时 ~37 s）。N 源模型
  ≈ 44 + (N−2)×9.5 s。
- 解文件与报告行与 `--num-src` 相同（`out.srcK.h5` + `sources` 行）。

```bash
python -m pyqcu.testing.simple.mpi.worker --backend kupl \
  --gauge gauge.h5 --source sources_batch.h5 --num-src 4 \
  --lat 8 8 8 16 --grid 1 1 1 1 --mass 0.05 --csw 1.160920226 \
  --dtype c64 --levels 1 --dof 12 --mg-grid 2 2 2 2 --restart 0 \
  --atol 1e-6 --output out.h5 --report report.json
```

### 5.5 mass 和 csw

优先级：

1. CLI `--mass` / `--csw`。
2. LIME/HDF5 metadata 中的 `reference_mass`/`mass` 和 `csw`。
3. common default mass `0.05`、csw `1.160920226`。

内部：

```text
kappa = 1 / (2*mass + 8)
```

Clover onsite：

```text
A = I + T, T_onsite coefficient = -kappa*csw/8
```

### 5.6 dtype

- `--dtype c64`：NumPy/Torch complex64，QCU code 2。
- `--dtype c128`：complex128，QCU code 3。

启动器的 gauge/source case 文件分别带 `_c64` 或 `_c128` 后缀。

## 6. 公共启动器参数

### 6.1 后端与输入

| 参数 | 默认 | 说明 |
|---|---|---|
| `--backend kupl|cuda` | `kupl` | 选择后端 |
| `--lime` | home reference LIME | gauge 输入 |
| `--gauge` | 无 | LIME/HDF5，覆盖 `--lime` |
| `--source` | 自动生成 | source HDF5/NPY |
| `--source-list` | 无 | P4：每行一个单源文件；一个作业批处理 N 个源（与 `--source`/`--num-src` 互斥） |
| `--num-src` | `1` | 多 RHS 数；>1 需 HDF5 `[N,4,3,X,Y,Z,T]`（Torch/KUPL/CUDA worker） |
| `--mixed-coarse` | 关 | **KUPL only**：c128 细 + c64 粗的逐层混合层级；需 `--levels 2`、单 rank、文件 gauge（生产接线；4⁴×8 实测真残差 1.86e-7） |
| `--lat X Y Z T` | `8 8 8 16` | 小验证格点，必须为正且 T 偶数 |
| `--mass` | metadata/default | 质量 |
| `--csw` | metadata/default | Clover 系数 |
| `--t-boundary 1|-1` | `1` | 全局时间边界相位；`-1` 为有限温反周期，写入 native set_ptrs 槽 100、KUPL 环境以及 coarse-cache identity。QUDA 对照同样传 `--t-boundary` |
| `--dtype c64|c128` | `c64` | 精度 |
| `--seed` | `42` | source seed |

### 6.2 solver/MG

`--backend cuda`（qcu-mg）默认使用 2026-12-17 aligned AC9R v3 测得的
**`mg_best`** 配置：E20（`--dof 12 20`）、`--mg-grid 4 4 4 4`、`--nv-iters 3`、
FGMRES+MR、`--mu-pre 0 --mu-post 20`、`--coarse-max-iter 8
--coarse-tol-factor 1e9 --restart 5`、in-run 层级、可选 `--tune-solver`
（`pyqcu.tools.tune` 11 候选、默认关闭、缓存复用）、`--max-iter 5000`；solver target 与
验收 gate 分离：c64 5e-7 / 1e-6，c128 5e-9 / 1e-8；c128 还默认启用
`PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`（显式设 `=0` 关闭）。
`--backend kupl` / `torch` 保持历史小格点默认。未给 `--grid` 时默认网格同时要求
local 偶数和 local odd-Schur 各轴可被 `--mg-grid` 整除（例如 `8 8 8 16`
4 rank + `4 4 4 4` 选 `1 1 2 2`，而不是 `1 1 1 4`）。

| 参数 | `--backend cuda` 默认（mg_best） | `kupl`/`torch` 默认 | 说明 |
|---|---|---|---|
| `--atol` | `5e-7`（c64）/`5e-9`（c128） | `1e-6` | 后端目标容差 |
| `--acceptance-atol` | `1e-6`（c64）/`1e-8`（c128） | 跟随 `--atol` | 独立真残差验收 gate |
| `--max-iter` | `5000` | `1000` | 外层迭代上限 |
| `--levels 1|2` | `2` | `2` | hierarchy 层数 |
| `--dof` | `12 20` | `12 12` | 每层 E，数量至少等于 levels |
| `--mg-grid` | `4 4 4 4` | `2 2 2 2` | 粗化 block |
| `--restart` | `5` | `5` | coarse correction interval；0 关闭 |
| `--coarse-max-iter` | `8` | `5` | 粗层迭代上限 |
| `--coarse-tol-factor` | `1e9` | `1e4` | 粗层 atol 倍率 |
| `--nv-iters` | `3` | `1` | null-space inverse iteration |
| `--nv-tol` | `1e-2` | `1e-2` | null-vector inverse iteration tolerance（KUPL test50 用 `0.05`） |
| `--outer` / `--smoother` | `fgmres` / `mr` | `fgmres` / `mr` | 外层 Krylov 与平滑器（Torch 仅 `bicgstab`/`ca-gcr`） |
| `--mu-pre` / `--mu-post` | `0` / `20` | `0` / `20` | MR pre/post 步数 |
| `--mixed-coarse` | 关 | 关 | KUPL：c128 细 + c64 粗 Legacy 层级（test50 配方） |
| `--skip-export-galerkin` | 关 | 关 | KUPL：跳过 coarse builder 的 Galerkin 导出自检（test50 配方） |
| `--skip-solution-output` | 关 | 关 | 跳过解 HDF5 写出（tune 候选不落盘解） |
| `--tune-solver` | 关（`--tune-solver` 显式开启，仅 CUDA worker 使用） | 关 | 11 候选 outer/mu autotune |
| `--tune-budget` / `--tune-repeat` | `600` / `1` | 同左 | 调优预算与重复 |
| `--build-device` | `cuda` | `cpu` | coarse cache 构建设备 |
| `--build-batch-size` | `4`（mg_best 记录值） | `33` | in-run stencil 构建 batch；L48 16 GB DCU 用 `1` |

`--tune-solver` 首次运行按 `--tune-budget` 搜索并把 winner 写入
`--tune-cache`（缺省 `data/tune/pyqcu-tune.json`），后续同 operator 命中缓存；
`--tune-force` 强制重搜。发布 CUDA MG 结果前仍须按 `AGENTS.md` 核对
`preconditioner_gate_events==0` / `gate_disabled==False` 与显式 cache A/B。

### 6.3 MPI 与绑定

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ranks` | `4` | MPI world size |
| `--grid` | 自动（`--mg-grid` 感知） | process grid，乘积必须等于 ranks；levels>1 时还要求 local odd-Schur 各轴可被 `--mg-grid` 整除 |
| `--omp-threads` | `8` | OMP/KUPL 线程数 |
| `--bind-to numa|none` | 自动 | OpenMPI `--bind-to` |
| `--map-by` | 自动 | OpenMPI `--map-by` |
| `--kupl-numa-bind scheduler|library` | `scheduler` | MPI 先绑定或 KUPL 库内绑定 |
| `--kupl-memory-policy preferred|bind` | 无 | library 模式的 NUMA 内存策略 |
| `--kupl-memory-node local|N|local+N` | 无 | library 模式显式/片上内存节点 |
| `--kupl-profile generic|kunpeng|kunpeng-2numa` | `generic` | 严格拓扑预检 |
| `--kupl-hugepage` | 关闭 | 内部 scratch 请求 THP advice |
| `--kupl-topology-report` | 关闭 | 每 rank 输出实际 cpuset/内存策略 |
| `--oversubscribe/--no-oversubscribe` | 开启 | 允许超过 slot |
| `--allow-run-as-root/--no-allow-run-as-root` | root 自动 | OpenMPI root |
| `--mpirun` | `mpirun` | 可替换可执行文件 |

自动策略：

- KUPL，且 `ranks <= local online NUMA count`：`--bind-to numa --map-by ppr:1:numa`。
- 其他 KUPL：`--bind-to none`，`binding_fallback=true`。
- `--kupl-numa-bind library`：强制 `--bind-to none --map-by ppr:1:numa`，库在
  `applyInitQcu` 内选择 NUMA-local CPU 和内存策略。
- CUDA：`--bind-to none`。

鲲鹏/HMPI、片上内存、LTO 和详细证据模板见
[`docs/kupl_kunpeng_guide.md`](../../../../docs/kupl_kunpeng_guide.md)。

### 6.4 CUDA library

| 参数 | 默认 | 说明 |
|---|---|---|
| `--libqcu auto|sm60|sm70|default` | `auto` | native library 目录 |

- `auto`：按 logical `cuda:0` 对应物理卡 compute capability 选择。
- `sm60/sm70`：强制目录。
- `default`：保留调用者环境。

混合 GPU 架构下，`auto` 只依据首张 visible GPU。跨架构作业应确保库同时支持所有卡，
或限制 ranks 到同架构 GPU。

### 6.5 缓存和路径

| 参数 | 默认 | 说明 |
|---|---|---|
| `--build-device cpu|cuda` | cuda: `cuda`；kupl/torch: `cpu` | coarse cache 构建设备 |
| `--build-batch-size` | cuda: `4`；kupl/torch: `33` | 每批 coarse stencil 构建站点数（bit-identical；L48 16 GB 用 `1`） |
| `--work-dir` | `data/mpi_simple/<case-tag>` | case 输出目录 |
| `--coarse-cache` | work dir 内自动名 | 自定义全局 cache |
| `--rebuild-coarse-cache` | 关闭 | 强制重建 cache |
| `--output` | work dir/solution_mpi_<dtype>.h5 | 解路径 |
| `--report` | work dir/report_mpi.json | 报告路径 |
| `--skip-independent-residual` | 关闭 | 跳过 NumPy 真残差 |
| `--dry-run` | 关闭 | 只打印命令，不写文件 |

## 7. 4D process grid

### 7.1 rank 坐标

使用 C order：

```python
coordinate = np.unravel_index(rank, grid, order="C")
```

例如：

```text
grid = [1,4,1,1]
rank 0 -> [0,0,0,0]
rank 1 -> [0,1,0,0]
rank 2 -> [0,2,0,0]
rank 3 -> [0,3,0,0]
```

### 7.2 local geometry

```text
local[axis] = global[axis] / grid[axis]
start[axis] = coordinate[axis] * local[axis]
```

硬性要求：

- 每个 global extent 必须能被 grid 整除。
- 每个 local extent 必须为正偶数。
- 若使用二层级 MG，local odd-Schur 格点 `(Lx/gx, Ly/gy, Lz/gz, T/(2*gt))`
  （时间先按奇偶压缩折半）每个轴都还必须能被 `--mg-grid` 整除；启动器用
  `legacy_mg_geometry(local, mg_grid)` 校验。

### 7.3 自动 grid

未给 `--grid` 时，`pyqcu.testing.simple._common.choose_balanced_grid()` 枚举所有
满足约束的四维分解，并取 `max(local)/min(local)` 最小的那个；比值相同时按
`x→y→z→t` 比较，优先不切靠前的轴。`levels>1, restart!=0` 时还会传入
`--mg-grid` 约束（local odd-Schur 各轴可整除）。

约束（缺一即不作为候选）：

- `prod(grid) == ranks`，且每个 `grid[axis]` 整除 `lattice[axis]`；
- 每个 local extent 为正偶数（KUPL 的 time checkerboard 要求）；
- `grid_t` 整除奇偶压缩后的时间长度 `T/2`，保证 `--mg-grid` 块仍整除 local 时间轴；
- 给了 `--mg-grid` 时，local odd-Schur 各轴都能被 `--mg-grid` 整除。

`8x8x8x16, ranks=4` 的默认结果：

```text
--mg-grid 2 2 2 2  -> [1,1,1,4]   # 四个单轴切分 aspect=2 并列，tie-break 取 t
--mg-grid 4 4 4 4  -> [1,1,2,2]   # [1,1,1,4] 的 local odd-Schur t=2 被 4 拒绝
```

若无法形成满足约束的分解（例如 `T` 为奇数、rank 数不能分解、或 `--mg-grid` 过大），
启动器报错，要求显式 `--grid`。

> **默认值只保证几何均匀，不是性能选择。** 已发布的测量必须显式写 `--grid`：
> L24（`24³×64`）KUPL 当前最优 `0.154883 s` 用的是纯时间切分 `--grid 1 1 1 32`
> （32 rank，local t=2，命中 t2 lane/共享 halo 快路径），均匀分解给的是
> `2 2 2 4`，两者不可互换，也不可把默认值当成绩效对照。

## 8. Multigrid 参数与缓存

### 8.1 levels

- `--levels 1`：fine-level solve，无粗网格 correction。
- `--levels 2`：一个 coarse level。
- `--dof` 必须有至少 `levels` 项。

### 8.2 restart

- `--restart 5`：每 5 次外层迭代执行 coarse correction。
- `--restart 0`：关闭 coarse hierarchy，KUPL 使用 optimized parity-Schur BiCGStab；
  CUDA worker 把 `levels` 报告为 1。

对 KUPL，生产选路必须写成显式组合：

- 真正 Legacy-MG：`--levels 2 --restart 5`，有身份匹配的全局 cache，且
  `verify_status=0`；
- BiStabCG：`--levels 1 --restart 0`，没有 coarse cache/correction。

`levels=2,restart=0` 的 `iterations` 是 BiStabCG 迭代，不是 MG V-cycle 次数。
`levels=2,restart=5` 的当前生产入口是 Legacy additive correction，不是
Strict-MG 持久 V-cycle/FGMRES；后者必须显式接入
`pyqcu.kupl.multigrid.StrictMultigrid` 并使用专用资产/harness。
KUPL BiStabCG 本身有独立原生实现：`solve_compact_bistabcg()`/`solve_clover()` 与
直接 ABI `applyCloverBistabCgQcu`。`restart=0` 的共享 MG 入口只是转发到
`clover_bistabcg()`；当前缺的是独立多 rank CLI，并非缺少求解器。

### 8.3 cache 构建条件

启动器在以下条件构建 cache：

```text
levels > 1 and restart != 0
```

cache 路径默认包含：

```text
coarse_<dtype>_lv<levels>_E<dof>_mg<grid>_nvi<nv_iters>_s<seed>.h5
```

case tag 已包含原始输入 stat、mass、csw、seed 和 dtype；cache 文件名包含 MG 参数。

### 8.4 cache 数据集

| dataset | 含义 |
|---|---|
| `lonv` | null-vector basis |
| `hnn` | nearest-neighbor hopping tensors |
| `hdg` | diagonal hopping tensors |
| `sit` | sitting/onsite term |

### 8.5 rank-local 切片

worker 不读取完整全局 cache 到每个 rank。其 coarse axes 使用：

| dataset | HDF5 lattice axes |
|---|---|
| `lonv` | `(2,4,6,8)` |
| `hnn` | `(4,5,6,7)` |
| `hdg` | `(5,6,7,8)` |
| `sit` | `(2,3,4,5)` |

coarse starts：

```text
coarse_start[axis] = fine_start[axis] / mg_grid[axis]
coarse_local[axis] = local_lattice[axis] / mg_grid[axis]
```

### 8.6 `--build-device`

- `--backend cuda` 默认 `cuda`（对齐 mg_best 实测命令）；`kupl`/`torch` 默认 `cpu`。
- `cuda`：用 `cuda:0` 的逻辑 PyTorch 设备构建；需要 PyTorch kernel 支持该 GPU。

如果目标卡是 P100 而系统 PyTorch 不支持 sm_60，优先用 `--build-device cpu`。
`--build-batch-size` 的 `--backend cuda` 默认是 mg_best 记录的 `4`（L48 16 GB
DCU 用 `1`）；`kupl`/`torch` 保持 `33`。两者只改变构建分块，资产数值逐位一致。

## 9. KUPL 后端

### 9.1 执行方式

`worker.py --backend kupl` 将参数转发给成熟的
`pyqcu/testing/simple/kupl_multigrid.py`。

该路径负责：

- 四维 MPI rank halo。
- parity-compressed canonical 转换。
- Clover prepare/inverse。
- legacy recursive MG 或 parity-Schur BiCGStab。
- 分布式 NumPy 真残差。
- rank 0 gather solution。

### 9.2 环境

启动器设置：

```text
OMP_NUM_THREADS=<omp-threads>
KUPL_OMP_THREADS=<omp-threads>
KUPL_NUMA_BIND=0   # --kupl-numa-bind scheduler（默认）
OMP_DYNAMIC=FALSE
```

并清除：

```text
OMP_PROC_BIND
OMP_PLACES
GOMP_CPU_AFFINITY
KMP_AFFINITY
```

原因：

- 默认由 MPI/OpenMPI 负责进程和 CPU 放置，KUPL 不得二次绑定。
- `--kupl-numa-bind library` 时改为 `KUPL_NUMA_BIND=1`；此时 MPI 必须
  `--bind-to none`，并可用 `KUPL_MEMORY_POLICY/NODE` 设置库内分配策略。
- library 模式会在读取 gauge/source 和构建 coarse 资产前执行一次私有
  `applyInitQcu/applyEndQcu` prebind，使输入页在 affinity/memory policy 建立后
  first-touch；耗时单列为 `input_prebind_seconds`。
- KUPL 由大量短并行区组成，OpenMP runtime 重复线程绑定会造成明显性能回退。

生产前先运行 MPI-free 环境检测器：

```bash
python -B pyqcu/testing/kupl/kupl_env.py \
  --ranks 4 --threads-per-rank 32 \
  --lattice 24 24 24 64 --dtype c64 --grid 1 1 2 2
```

默认报告为 `logs/kupl_env-vYYYY-MM-DD-HH-MM-SS.txt`。只有报告给出唯一
`detected_offset` 时才使用 `--kupl-memory-node local+N --kupl-memory-policy bind`；
没有 HBM 证据时使用 `local`。`preferred` 允许回退 DDR，不能证明实际使用 HBM。
运行中还必须对每个 rank 检查 `numastat -p <pid>` 或 `/proc/<pid>/numa_maps`。

### 9.3 library

加载顺序由 `pyqcu.kupl.qcu` 决定：

1. `PYQCU_KUPL_LIB`。
2. `cpp/kupl/qcu/libqcu.so`。

MPI 启动器目前没有单独 `--kupl-lib` 参数；需要 LTO 或其他库时设置：

```bash
export PYQCU_KUPL_LIB=/absolute/path/libqcu.so
```

### 9.4 多 rank MG

要求：

- `grid` 乘积等于 rank 数。
- local extent 偶数且 local odd-Schur（t 轴 `local_t/2`）各轴能被 `mg-grid` 整除。
- `levels>1, restart!=0` 时存在全局 cache。
- 所有 rank 使用同一 mass、csw、dtype、seed 和 cache。

## 10. CUDA 后端

### 10.1 GPU 选择

生产约束是一个 Python 进程对应一个 MPI rank、对应一张 GPU/DCU/GPGPU。
跨设备协同必须使用 MPI 格点分域；不得在单进程内创建多设备求解 worker。
完整规则见
[`docs/cuda_execution_topology.md`](../../../../docs/cuda_execution_topology.md)。

worker 调用：

```text
MPI.COMM_TYPE_SHARED split -> local rank
PYQCU_MPI_DEVICE_ID = local_rank
device_index = local_rank % torch.cuda.device_count()
```

`pyqcu.cuda.qcu` 的 native 层读取 `PYQCU_MPI_DEVICE_ID` 选择设备。

推荐：

- 设置 `CUDA_VISIBLE_DEVICES` 明确可见卡。
- rank 数不超过 GPU 数。
- 若 rank 数更多，多个 rank 会共享 GPU；这可以用于正确性冒烟，但不是吞吐加速。

### 10.2 distributed solve

CUDA code 0/1/2/3 分别设置本地 lattice、grid、rank、size 和 dtype：

- `params[0:4]`：local physical `[X,Y,Z,T]`。
- `params[5:9]`：4D process grid。
- `params[10:12]`：node rank/size。
- `params[14]`：complex precision code。
- `params[17:51]`：MG hierarchy controls。
- `set_ptrs[30:...]`：coarse 33-tensor pointers。

它调用 `applyCloverMultigridQcu`，由 C++ 后端完成 rank 间 halo。

### 10.3 native library

`--libqcu auto` 使用父目录 `_runner.libqcu_environment()`：

- P100 节点：`data/libqcu-sm60`。
- V100 节点：`data/libqcu-sm70`。
- 显式 variant 强制 A/B。
- `default` 不改变 `LD_LIBRARY_PATH`。

若 library 只含单架构 SASS，混合 P100/V100 作业会失败。使用兼容 PTX 的 default build，
或拆分为同架构作业。

## 11. OpenMPI 进程绑定

### 11.1 推荐生产式多 NUMA 命令

```bash
export OMP_NUM_THREADS=8
export KUPL_OMP_THREADS=8
export KUPL_NUMA_BIND=0
unset OMP_PROC_BIND OMP_PLACES

mpirun \
  --bind-to numa \
  --map-by ppr:1:numa \
  -np 4 \
  python -m pyqcu.testing.simple.mpi.worker ...
```

每个 NUMA 域一个 rank，每 rank 最多 8 个 OpenMP 线程。实际可用线程仍受 cpuset 和
NUMA 核数限制。

### 11.2 为什么不用 `--map-by ppr:1:numa:pe=8`

OpenMPI 4.1 将 `pe=8` 解释为每进程 8 个 processing elements，并要求相应 binding
策略。与 `--bind-to numa` 同时使用时可能报：

```text
A request for multiple cpus-per-proc was given, but a conflicting binding
policy was specified
```

替代：

```bash
# 推荐：线程数由 OMP_NUM_THREADS 控制
mpirun --bind-to numa --map-by ppr:1:numa -np 4 ...

# 若需要 OpenMPI 分 8 个 PE
mpirun --bind-to core --map-by ppr:1:numa:pe=8 -np 4 ...
```

### 11.3 单 NUMA 或容器

如果：

```text
local online NUMA = 1
ranks = 4
```

`ppr:1:numa` 只能放 1 个 rank。启动器自动回退：

```bash
mpirun --allow-run-as-root --oversubscribe --bind-to none -np 4 ...
```

这适合快速正确性测试，但不是有效 NUMA 性能测量。

### 11.4 调度器已提供 cpuset

如果 Slurm/MPI 已给每 rank 独立 cpuset：

```bash
mpirun --bind-to none -np 4 ...
```

保持：

```bash
KUPL_NUMA_BIND=0
```

不要让 KUPL 再次迁移线程或内存。

### 11.5 验证 affinity

查看每 rank CPU 集：

```bash
mpirun --bind-to numa --map-by ppr:1:numa -np 4 \
  python -c 'import os; print(sorted(os.sched_getaffinity(0)))'
```

期望每 rank 打印对应 NUMA 的不同 CPU 集。报告中的 `ranks[].affinity_cpus` 也记录该值。

## 12. 工作目录与文件发布

### 12.1 默认 case tag

case tag 包含：

- 输入文件 stem。
- lattice。
- mass。
- source seed。
- 输入路径、size、mtime、mass、csw、dtype 的 SHA256 前 12 位。

因此：

- 同一输入和参数复用同一目录。
- 输入文件变化会产生新 tag。
- 不同 mass/csw/seed/dtype 不共用 case。

### 12.2 文件覆盖

启动器会：

- 覆盖 case gauge/source 文件，内容由当前参数确定。
- 删除旧 report 后启动 worker，避免 stale report 冒充成功。
- 复用有效 coarse cache，除非 `--rebuild-coarse-cache`。
- CUDA 解先写 `.partial`，完成 H5 后 `os.replace()` 发布。
- KUPL 解由既有 `kupl_multigrid.py` 在 rank 0 写正式 H5。

### 12.3 自定义路径

```bash
--work-dir data/my_case
--coarse-cache data/my_case/cache.h5
--output data/my_case/solution.h5
--report data/my_case/report.json
```

当 `--coarse-cache` 指向外部 cache 时，启动器会校验 gauge identity、lattice、
dtype、mass、csw、dof、mg-grid、
nv-iters 和 seed 组成的 cache identity。校验失败会重建或拒绝外部 cache；不得通过
改文件名绕过身份校验。

## 13. JSON 报告字段

### 13.1 两种后端共有

| 字段 | 含义 |
|---|---|
| `status` | `PASS` 或 `FAIL` |
| `backend` | `kupl` 或 `cuda` |
| `solver` | 调用的 ABI 入口；KUPL `restart=0` 仍记录 `applyCloverMultigridQcu`，实际算法由 `restart`/`coarse_source` 判定 |
| `lattice` | 全局 `[X,Y,Z,T]` |
| `grid` | process grid |
| `dtype` | c64/c128 |
| `mass`、`kappa`、`csw`、`atol` | 物理/容差 |
| `levels`、`dof`、`mg_grid`、`restart` | MG 配置 |
| `wall_seconds` | 所有 rank 最大 solve wall |
| `residual_seconds` | 所有 rank 最大残差 wall |
| `solution_io` | 解发布证据列表：`writer`（`mpio` 或 `gather`）、`path`、`seconds`、`bytes`（rank 0 统计）；无 `--output` 时省略 |
| `final_true_residual` | 全局相对真残差；独立检查被跳过时省略 |
| `residual_acceptance` | Python 验收门限 |
| `residual_source` | 独立残差或 skip 说明 |
| `converged` | 是否满足验收 |
| `ranks` | 每 rank geometry、affinity 和后端环境 |
| `launcher` | 启动器追加的命令、LIME、manifest 和子体积说明 |

### 13.2 KUPL 额外字段

| 字段 | 含义 |
|---|---|
| `local_lattice`、`local_starts`、`grid_coordinate` | rank 0 geometry |
| `mpi_rank`、`mpi_size` | 当前/全局 rank |
| `builder_seconds` | 各 rank 最大 cache load/build time |
| `coarse_source` | cache 路径或 `unused: restart=0` |
| `deflate` | initial coarse correction |
| `iterations` | restart=0 时后端 native iteration；后端未提供时省略 |
| `verify_status` | KUPL MG verify 返回码，0 为通过 |
| `memory` | rank 0 RSS 和 OMP 环境 |

生产 JSON 不写 `null`；当前后端不适用的可选字段直接省略。`ranks[]` 还包含：

- `rank`
- `coordinate`
- `local_lattice`
- `local_starts`
- `affinity_cpus`
- `omp_num_threads`
- `kupl_omp_threads`
- `kupl_numa_bind`
- `kupl_memory_policy`：库内 memory policy；未指定时省略
- `kupl_memory_node`：显式内存节点/`local+N`；未指定时省略
- `kupl_require_memory_bind`：memory policy 失败是否必须中止
- `kupl_disable_clover_cache`：是否禁用跨调用 Clover/gauge cache
- `kupl_fused_bicg_dots`：是否启用成对 BiCGStab 点积
- `kupl_hugepage`：THP advice 请求值；未指定时省略
- `pyqcu_kupl_profile`：严格拓扑 profile；generic/未指定时省略

### 13.3 CUDA 额外字段

| 字段 | 含义 |
|---|---|
| `mpi_size` | rank 数 |
| `coarse_cache` | cache 路径 |
| `ranks[].gpu` | logical GPU index |
| `ranks[].gpu_name` | GPU 型号 |
| `ranks[].local_lattice` / `local_starts` | rank geometry |
| `ranks[].affinity_cpus` | MPI绑定后的 CPU 集 |

### 13.4 `launcher` 字段

启动完成后，父进程把以下信息加入报告：

```text
launcher.exit_code
launcher.command
launcher.lime
launcher.input_format
launcher.case_manifest
launcher.small_lattice
launcher.sub_volume_note
```

因此报告可以直接用于复现实验，不需要推断实际 mpirun 参数。

## 14. 状态、退出码和真残差

### 14.1 验收公式

```text
acceptance = max(atol, precision_floor)
```

- c64：`max(atol, 2048*eps32)`，默认约 `2.4414e-4`。
- c128：`max(atol, 128*eps64)`。

### 14.2 状态

- `PASS`：求解完成，true residual 有限且不超过 acceptance。
- `FAIL`：未收敛、非有限、MPI/后端异常或没有 report。

MPI 启动器只把 `PASS` 视为成功。

### 14.3 退出码

| 情况 | 退出码 |
|---|---:|
| `--dry-run` 成功 | 0 |
| worker 与 report 都 PASS | 0 |
| worker 非零 | 非零 |
| worker 无 report | 非零 |
| report `FAIL` | 1 |
| report 被启动器改成 `FAIL` | 1 |

### 14.4 `--skip-independent-residual`

开启后：

- 不执行分布式 NumPy 真残差。
- 报告省略 `final_true_residual`。
- 状态只代表 native solver 完成，不代表独立正确性验证。

该选项只应用于计时或临时调试，不建议用于正确性验收。

## 15. 完整命令示例

### 15.1 KUPL 4 rank × 32 threads

以下命令是真正执行 coarse correction 的 Legacy-MG；第一次运行会构建全局 cache。
目标机没有 HBM 时把内存节点改成 `local`。

```bash
: "${hbm_offset:?set this to kupl_env.py detected_offset}"
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend kupl \
  --gauge data/production_L24/gauge_24x24x24x64_c64.h5 \
  --source data/production_L24/source_24x24x24x64_c64.h5 \
  --lat 24 24 24 64 --dtype c64 --atol 1e-6 \
  --grid 1 1 2 2 --ranks 4 --omp-threads 32 \
  --levels 2 --dof 12 12 --mg-grid 2 2 2 2 \
  --restart 5 --coarse-max-iter 200 \
  --coarse-tol-factor 1e4 --nv-iters 2 \
  --kupl-numa-bind library \
  --kupl-memory-policy bind --kupl-memory-node "local+${hbm_offset}" \
  --kupl-topology-report \
  --work-dir data/production_L24/legacy-mg
```

MG 报告必须包含 `coarse_source` 实际路径、`verify_status=0` 和独立真残差。
cache-hit 稳态比较不得混入第一次 `builder_seconds`。

### 15.2 高效 KUPL BiStabCG

生产多 rank BiStabCG 使用同一启动器，但明确选择 `levels=1,restart=0`：

```bash
: "${hbm_offset:?set this to kupl_env.py detected_offset}"
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend kupl \
  --gauge data/production_L24/gauge_24x24x24x64_c64.h5 \
  --source data/production_L24/source_24x24x24x64_c64.h5 \
  --lat 24 24 24 64 --dtype c64 --atol 1e-6 \
  --grid 1 1 2 2 --ranks 4 --omp-threads 32 \
  --levels 1 --restart 0 \
  --kupl-numa-bind library \
  --kupl-memory-policy bind --kupl-memory-node "local+${hbm_offset}" \
  --kupl-topology-report \
  --work-dir data/production_L24/bistabcg
```

`kupl_bistabcg.py` 只用于单 rank ABI/数值冒烟，不是多 NUMA 生产模板。
`KUPL_FUSED_BICG_DOTS=1` 是默认；用同题 A/B 决定是否回退 `0`。

### 15.3 单 rank KUPL

```bash
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend kupl \
  --lime ~/data/reference.lime \
  --lat 8 8 8 16 \
  --grid 1 1 1 1 \
  --ranks 1 \
  --omp-threads 4 \
  --levels 2 --dof 12 2 --mg-grid 2 2 2 2
```

单 rank 的 8⁴×16 只用于 smoke；生产大格的真实 MG/BiStabCG 选择应使用前述
`24³×64` 多 rank 配方。

### 15.4 无粗网格 correction

```bash
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend kupl \
  --lime ~/data/reference.lime \
  --lat 8 8 8 16 \
  --grid 1 2 1 1 --ranks 2 --omp-threads 4 \
  --levels 1 \
  --restart 0
```

该路径复用 KUPL optimized parity-Schur BiCGStab，不构建 coarse cache。

### 15.5 c128

```bash
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend kupl \
  --lime ~/data/reference.lime \
  --lat 4 4 4 8 \
  --grid 1 2 1 1 --ranks 2 --omp-threads 2 \
  --dtype c128 \
  --levels 2 --dof 12 2 --mg-grid 2 2 2 2
```

c128 需要后端和 cache 都使用 complex128。

### 15.6 CUDA 2 ranks

```bash
CUDA_VISIBLE_DEVICES=0,1 \
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend cuda \
  --libqcu auto \
  --lime ~/data/reference.lime \
  --lat 8 8 8 16 \
  --grid 1 2 1 1 \
  --ranks 2 --omp-threads 1
```

不传 MG 参数时使用实测最佳 `mg_best` 默认（E20/grid 4 4 4 4/nv3/FGMRES+MR/
mu-pre 0/mu-post 20/coarse-max-iter 8/coarse-tol 1e9/restart 5/in-run +
`--tune-solver`，atol 5e-7、gate 1e-6，max-iter 5000）。

### 15.7 复用 cache

```bash
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend cuda \
  --lime ~/data/reference.lime \
  --lat 8 8 8 16 \
  --grid 1 2 1 1 --ranks 2 \
  --coarse-cache data/mpi_smoke/coarse_c64_lv2_E12_20_mg4x4x4x4_nvi3_s42.h5
```

cache 文件名/身份必须与本次 `--dtype`、`--levels`、`--dof`、`--mg-grid`、
`--nv-iters`、`--seed` 等一致（默认 mg_best 为 `E12_20_mg4x4x4x4_nvi3_s42`）；
复用旧的小格点 cache（E12_12/mg2x2x2x2/nvi1）时必须同时显式传对应旧参数。

### 15.8 强制重建 cache

```bash
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend kupl \
  --lime ~/data/reference.lime \
  --rebuild-coarse-cache \
  --work-dir data/mpi_rebuild
```

### 15.9 Dry run

```bash
python pyqcu/testing/simple/mpi/solve_case.py \
  --dry-run --backend kupl --ranks 4 --omp-threads 8 \
  --lime ~/data/reference.lime
```

## 16. 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `--grid product != MPI size` | grid 与 `-np` 不一致 | 让 grid 乘积等于 `--ranks` |
| local extent 奇数 | checkerboard 压缩要求 | 改 grid 或 global lattice |
| local lattice 不能被 mg-grid 整除 | coarse geometry 不合法 | 改 `--mg-grid` 或 grid |
| `MPI_COMM_WORLD size` 错 | 手动直接运行 worker 但未用 mpirun | 通过 `solve_case.py` 启动 |
| LIME checked mismatch | 文件损坏或不是目标格式 | 先用 `../check_gauge.py` |
| requested lattice 超过 LIME | `--lat` 太大 | 调整为不大于 LIME 的偶数格点 |
| OpenMPI `pe=N` binding conflict | numa 和 pe 策略冲突 | `ppr:1:numa` 或 `--bind-to core` |
| `ppr:1:numa` 进程过多 | rank > NUMA 域 | `--bind-to none --oversubscribe` |
| 每 rank affinity 都是全部 CPU | 回退到 bind none 或未绑定 | 检查多 NUMA 拓扑和 `--map-by` |
| KUPL 极慢 | 多重 CPU 绑定 | `KUPL_NUMA_BIND=0`，清 OMP bind vars |
| cache E mismatch | `--dof[1]` 与 cache 不同 | 使用匹配 cache 或 rebuild |
| CUDA `no kernel image` | libqcu 架构不匹配 | `--libqcu sm60/sm70/default` |
| CUDA rank 选错卡 | `CUDA_VISIBLE_DEVICES` 映射不一致 | 统一使用 logical device 和可见列表 |
| 多 rank 共享 GPU | ranks > visible GPUs | 明确拒绝；生产路径要求一 rank 一 device |
| report 不存在 | worker 崩溃或旧 report 被删除 | 查看 mpirun stderr 和退出码 |
| `status=FAIL` 但 native residual 很小 | Python 验收 floor/配置不可比 | 检查 acceptance 和 residual source |
| 缺少 `final_true_residual` | 使用了 skip 选项或独立检查被跳过 | 去掉 `--skip-independent-residual` |
| LIME 子体积边界不满足原周期条件 | 原 link 在切口不闭合 | 只用于代码/MPI 正确性验证 |

## 17. 已知限制

1. 只支持两级 MG。
2. 不支持层间改变 process grid 或 rank agglomeration。
3. LIME 子体积是固定原点前缀块，不支持任意 offset。
4. 启动器会自动构建 cache，但大格点构建可能耗时很长。
5. 外部 `--coarse-cache` 必须通过统一 cache identity 校验，不能只检查 E 维度。
6. CUDA `auto` 只依据首张 visible GPU，不保证混合架构。
7. KUPL 绑定策略依赖本机 `/sys/devices/system/node/online`；容器看不到拓扑时会回退。
8. 当前不提供跨节点专用 launcher；多节点需要站点 MPI/Slurm 参数。
9. 独立残差用 NumPy 重构，适合小格点；大格点应使用父目录分布式 production 路径。
10. 报告不承诺给性能加速结论；它首先是一个正确性门。

## 18. 验证清单

### 18.1 文档/接口改动

```bash
source ./env.sh
python -m compileall -q pyqcu/testing/simple/mpi
python -m pytest -q -p no:cacheprovider \
  pyqcu/testing/simple/mpi/test_mpi_contract.py \
  pyqcu/testing/simple/mpi/test_counterparts.py
python pyqcu/testing/simple/mpi/solve_case.py --help
python -m pyqcu.testing.simple.mpi.worker --help
git diff --check
bash skills/pyqcu-form/form-audit.sh
```

### 18.2 KUPL smoke

```bash
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend kupl \
  --lime ~/data/reference.lime \
  --lat 8 8 8 16 \
  --grid 1 2 1 1 --ranks 2 --omp-threads 2 \
  --levels 2 --dof 12 12
```

验收：

- 进程返回 0。
- `report_mpi.json` 的 `status=PASS`。
- `final_true_residual <= residual_acceptance`。
- `ranks` 数量和 rank coordinate 正确。

### 18.3 CUDA smoke

```bash
CUDA_VISIBLE_DEVICES=0,1 \
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend cuda --libqcu auto \
  --lime ~/data/reference.lime \
  --lat 8 8 8 16 \
  --grid 1 2 1 1 --ranks 2 --omp-threads 1
```

验收：

- 两 rank 都进入不同 logical GPU。
- 每 rank local starts 不同。
- 两项 independent residual 路径均报告 `PASS`。

设备不满足时明确记录“未验证”，不能用 KUPL 结果替代 CUDA smoke。
