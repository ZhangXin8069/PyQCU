# PyQCU Simple 用户入口

`pyqcu/testing/simple/` 提供可直接运行的小型与生产求解示例，覆盖：

- CUDA QCU 后端。
- MPI + OpenMP 的 KUPL CPU 后端。
- QUDA / PyQUDA 参考后端。
- QCU、QDP、QIO/LIME、NumPy/HDF5 之间的格式转换与检查。
- BiStabCG、Clover BiStabCG、legacy Clover Multigrid。
- 单后端求解、双后端数值对照、三方性能测量和缓存构建。

本目录不是库的公共 C++ ABI，也不是完整生产工作流框架。它的目标是让用户能用
最少的前置知识验证输入、运行求解器、检查真残差，并得到可复现的 JSON 报告。

## 文档导航

| 文档 | 内容 |
|---|---|
| `README.md` | 最短上手、常用命令、目录职责和结果位置 |
| [`USER_GUIDE.md`](USER_GUIDE.md) | 完整用户指南：格式、归一化、后端、缓存、报告、限制和排错 |
| [`COMMAND_REFERENCE.md`](COMMAND_REFERENCE.md) | 全部主要脚本的逐项命令参考 |
| [`mpi/README.md`](mpi/README.md) | MPI 小格点快速入口 |
| [`mpi/USER_GUIDE.md`](mpi/USER_GUIDE.md) | MPI 架构、绑定、LIME、缓存、报告和故障排查 |
| [`docs/cuda_execution_topology.md`](../../../docs/cuda_execution_topology.md) | CUDA 生产拓扑与测试专用多 GPU 例外 |

## 最短上手

所有命令默认从仓库根目录执行：

```bash
source ./env.sh
```

不依赖 CUDA、QUDA 或 KUPL 的自检：

```bash
python pyqcu/testing/simple/check_gauge.py
python pyqcu/testing/simple/check_fermion.py
python pyqcu/testing/simple/check_clover.py
```

检查一个 PyQUDA/QIO LIME 组态：

```bash
python pyqcu/testing/simple/check_gauge.py \
  --input ~/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime
```

将 LIME 转为 canonical PyQCU HDF5：

```bash
python pyqcu/testing/simple/quda_gauge2qcu_gauge.py \
  --input ~/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime \
  --output data/gauge_24x24x24x64_c64.h5
```

## 推荐生产流程

### 1. 准备共享输入

```bash
python pyqcu/testing/simple/prepare_case.py \
  --lime ~/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime \
  --lat 24 24 24 64 \
  --out-dir data/production_L24
```

该命令生成：

```text
data/production_L24/
├── gauge_24x24x24x64_c64.h5
├── source_24x24x24x64_c64.h5
└── case_manifest.json
```

`case_manifest.json` 记录输入 LIME、mass、csw、seed、shape、文件大小和 SHA256。
如果 `--lat` 小于 LIME 格点，会取从原点开始的前缀子体积。子体积的切口缝不满足
原始周期边界，只能用于尺寸研究、并行扩展和代码验证，不应作为物理论文结果。

### 2. 选择后端执行一次冷求解

CUDA QCU：

```bash
python pyqcu/testing/simple/solve_case.py \
  --backend cuda \
  --lat 24 24 24 64 \
  --device cuda:2 \
  --libqcu auto \
  --out-dir data/production_L24
```

KUPL QCU，8 MPI rank × 2 OpenMP 线程：

先生成宿主报告，确认 NUMA/线程/HBM 建议：

```bash
python -B pyqcu/testing/kupl/kupl_env.py \
  --ranks 8 --threads-per-rank 2 \
  --lattice 24 24 24 64 --grid 1 4 2 1
```

```bash
python pyqcu/testing/simple/solve_case.py \
  --backend kupl \
  --lat 24 24 24 64 \
  --kupl-ranks 8 \
  --kupl-threads 2 \
  --kupl-lib default \
  --out-dir data/production_L24
```

该 KUPL 单次默认路线实际是 `levels=1,restart=0` 的 parity-Schur BiStabCG，不是
coarse MG。需要真正 Legacy-MG 时使用
`simple/mpi/solve_case.py --levels 2 --restart 5`；需要高效多 rank BiStabCG 时
显式使用 `--levels 1 --restart 0`。
完整 cache、HBM 和 A/B 规则见 `USER_GUIDE.md` 第 7.5 节。

QUDA / PyQUDA：

```bash
python pyqcu/testing/simple/solve_case.py \
  --backend quda \
  --lat 24 24 24 64 \
  --device cuda:2 \
  --quda-variant auto \
  --out-dir data/production_L24
```

生产驱动默认执行一次冷求解。显式给出 `--warmup > 0` 或 `--repeat > 1` 时，
CUDA 与 QUDA worker 会执行相应 warmup/timed solves；CUDA 报告逐次样本、median
和 MAD。KUPL 仍按自身入口的采样协议执行。三个后端使用同一份 HDF5 gauge/source。

### 3. 检查产物

```text
data/production_L24/
├── solution_24x24x24x64_<backend>_c64.h5
├── report_<backend>.json
└── last_solve_<backend>.json
```

- `solution_*.h5` 的 dataset 为 `data`，布局 `[spin,color,x,y,z,t]`。
- `report_<backend>.json` 是后端原始报告，字段随后端不同。
- `last_solve_<backend>.json` 是统一摘要，包含状态、迭代、耗时、真残差、MPI 几何和错误。
- 解文件先写 `.partial`，仅当后端报告 `PASS` 时原子替换为正式文件。

## 术语说明（slab / sub-volume / sublattice）

- **rank-local block / rank-local slab**：MPI 进程网格切给当前 rank 的四维局部块
  （起点 `starts`、尺寸 `local_lattice`/`local_shape`），不是一维时间片；
  `--gauge-slab-dir` / `--source-slab-dir` 中的 `rank_XXXX.h5` 就是该块。
- **prefix sub-volume**：`prepare_case.py` 或 `mpi/solve_case.py --lat` 从输入全局
  格点截取的前缀小块，保留原 links、seams 非周期；不是 MPI rank 分块。
- **sublattice**：偶/奇 checkerboard 或粗层 checkerboard/block 子格，与 MPI 分块无关。
- HDF5 读取的 `slab` 模式（`mpio` vs `slab`）只是 rank 独立 hyperslab 读取的 I/O
  路径名。完整定义见 [`docs/dims.md`](../../../docs/dims.md)。

## 自动调优（solver_tune）

`python -m pyqcu.tools.solver_tune` 以本目录的 MPI 求解驱动为执行后端，对指定
后端自动搜索「按 dtype 匹配的 BiCGStab（c128 混合精度 / c64 全精度）/
Legacy-Multigrid 参数预设 × 合法 4D MPI
grid × CUDA block-size 或 KUPL 每 rank 线程数」，带子进程硬超时、`min_wall_ms`
剪枝、独立真残差与 CUDA 预条件门控，并把完整中间参数写入 JSON 缓存、
`pyqcu.solver.profile.csv` 与 `pyqcu.solver.record.csv`。每个目录只放一个 JSON
缓存（CSV 文件名固定在其旁）。

```bash
# CUDA/DCU（--stout-already-applied 表示输入已经 stout 涂抹）
python -m pyqcu.tools.solver_tune --backend cuda --lat 24 24 24 64 --ranks 4 \
  --dtype c128 --gauge conf.lime --source source.h5 --mass -0.277 \
  --csw 1.160920226 --t-boundary -1 --stout-nstep 1 --stout-already-applied \
  --strategy staged --timeout 300 --mpirun refer/huzc/srun_mpi_wrapper.sh
# KUPL（--stout-nstep>0 时必须预先涂抹并加 --stout-already-applied）
python -m pyqcu.tools.solver_tune --backend kupl --lat 24 24 24 64 --ranks 16 \
  --dtype c128 --gauge conf.lime --source source.h5 --threads 18 9 36
# Torch（standalone mixed BiCGStab 仅单 rank HDF5；MG 外层仅 bicgstab/ca-gcr）
python -m pyqcu.tools.solver_tune --backend torch --lat 8 8 8 16 --ranks 1 \
  --dtype c128 --gauge gauge.h5 --source source.h5 --quick
```

该 CLI 需要源码 checkout（驱动在 `pyqcu.testing`，安装包不含）；`--dry-run`
可在无后端时查看候选计划。

## 快速数值对照

QCU CUDA 与 QUDA BiStabCG 同 RHS 对照：

```bash
python pyqcu/testing/simple/compare_bistabcg.py \
  --gauge ~/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime \
  --lat 8 8 8 16 \
  --qcu-device cuda:0
```

KUPL CPU 与 QUDA BiStabCG 对照：

```bash
python pyqcu/testing/simple/compare_kupl_bistabcg.py \
  --lat 8 8 8 16 \
  --mass 0.17 --csw 0.8 \
  --kupl-threads 2
```

KUPL MG 与 QUDA BiStabCG 对照：

```bash
python pyqcu/testing/simple/compare_kupl_multigrid.py \
  --lat 8 8 8 16 \
  --mass 0.17 --csw 0.8 \
  --levels 2 --dof 12 2 --mg-grid 2 2 2 2 \
  --kupl-threads 2
```

这些对照脚本会自动生成同一 gauge/source、隔离后端进程、比较 mass/csw/归一化、
检查两边 `PASS` 和真实解差，并输出固定结构的 JSON。

## 三方性能对照

```bash
python pyqcu/testing/simple/compare_three_way.py \
  --lat 24 24 24 64 \
  --device cuda:2 \
  --kupl-ranks 8 \
  --kupl-threads 2 \
  --kupl-lib default \
  --warmup 1 \
  --repeats 3
```

默认运行：

- CUDA QCU standalone BiStabCG。
- CUDA QCU fine-only legacy MG。
- KUPL parity-Schur BiStabCG。
- QUDA Clover BiStabCG。

这里的三方表是 Clover BiStabCG 性能对照，不是“完整多层级 MG 等价性证明”。
结果默认写到 `data/benchmark_three_way/`：

```text
summary.json
summary.md
cuda_bicg.json
cuda_mg_fine_only.json
kupl_bicg_r*.json
quda_bicg.json
```

## MPI 小格点快速入口

CUDA 生产约定固定为“一个 Python 进程 = 一个 MPI rank = 一张
GPU/DCU/GPGPU”。本目录的生产入口和 MPI 路径不启用
`MultiGpuMultigrid`；该驱动只允许显式发起的测试、一致性或吞吐任务使用。

需要验证四维 MPI 分域、halo、LIME 切体积、粗算子缓存和真残差时，使用：

```bash
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend kupl \
  --lime ~/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime \
  --lat 8 8 8 16 \
  --grid 1 4 1 1 \
  --ranks 4 \
  --omp-threads 8
```

详见 [`mpi/README.md`](mpi/README.md) 和 [`mpi/USER_GUIDE.md`](mpi/USER_GUIDE.md)。

OpenMPI 4.1 下的推荐混合绑定是每 NUMA 一个 rank：

```bash
export OMP_NUM_THREADS=8
export KUPL_NUMA_BIND=0
mpirun --bind-to numa --map-by ppr:1:numa -np 4 ...
```

`KUPL_NUMA_BIND=0` 表示 CPU 放置由 MPI 负责。`--bind-to numa` 与
`--map-by ...:pe=8` 在 OpenMPI 4.1 中会冲突；完整解释见
[`USER_GUIDE.md`](USER_GUIDE.md) 的 OpenMPI 绑定章节。

## 目录职责

| 路径 | 职责 |
|---|---|
| `prepare_case.py` | LIME/HDF5 输入准备、子体积切片、共享 source、manifest |
| `prepare_mpi_slab.py` | 固定 lattice/grid 的连续 rank-local gauge/source slab 缓存 |
| `solve_case.py` | 生产单次冷求解入口 |
| `qcu_bistabcg.py` / `qcu_multigrid.py` | CUDA QCU 直接示例（BiCGStab standalone G40 支持 `--mixed-precision`；`qcu_multigrid.py` 与 `mpi/qcu_multigrid.py`、`mpi/solve_case.py --backend cuda` 默认均为实测最佳 `mg_best`：E20/grid 4444/nv3/FGMRES+MR/mu-pre 0/mu-post 20/coarse-max-iter 8/coarse-tol 1e9/restart 5/atol 5e-7(c64) 或 5e-9(c128)/max-iter 5000） |
| `kupl_bistabcg.py` / `kupl_multigrid.py` | KUPL CPU 直接示例（BiCGStab standalone G40 支持 `--mixed-precision`） |
| `kupl_two_stage.py` | KUPL 单命令两段式（c64 预解 + c128 热启动；支持 `--stage-atol`，粗空间参数只作用于 stage1） |
| `torch_two_stage.py` | Torch 两段式验证/驱动（`solve_two_stage`；`--stage-mg` 用 LegacyMultigrid 作 c64 stage，须显式 `init()` 且注意 CPU setup 成本） |
| `torch_mixed_bistabcg.py` | Torch reliable-update 真混合精度（`mixed_bistabcg`：c64 sloppy 递推 + c128 真残差刷新/收尾；全 c128 基线、独立残差、median/min/max、gauge SHA256、JSON） |
| `torch_mrhs.py` | Torch 共享 setup 多 RHS（真实 stout+Clover 算子；共享 vs 每源重建，独立残差与解差） |
| `kupl_mrhs.py` | KUPL 原生共享 setup 多 RHS（层级资产建一次、solve B 次；注意 `KUPL_BOUNDARY_PHASE` 与资产存活） |
| `mrhs_cross_check.py` | 同 gauge/源 KUPL vs Torch 交叉验证（解差、本端残差、互算对方解的交叉残差） |
| `torch_mixed_vcycle.py` | Torch 真混合精度（c128 外层 FGMRES + c64 MG 预条件；固定 V-cycle 与自适应 cycle 两模式） |
| `kupl_mixed_mg.py` | KUPL 原生逐层混合（c128 细 + c64 粗两层；c64 层级独立构建并经注册表槽 48/49 引用；同构基线、独立真残差、解差、槽位结构证据） |
| `torch_parity_mg.py` | Torch parity（Schur）多层 Legacy MG vs full-field：同源真残差/解差/墙钟 |
| `mixed_cross_check.py` | 同一 gauge/源的 Torch vs KUPL 混合精度对照（残差/解差）；`--torch-solver reliable` 用 Torch `mixed_bistabcg` 与 KUPL 真混合 BiCGStab `KUPL_CLOVER_MIXED=1`（`--kupl-solver` 可选 reliable/two-stage） |
| `kupl_tune.py` | KUPL Legacy-MG autotune：同层级扫 `mu_post`，JSON 缓存复跑命中 |
| `torch_tune.py` | Torch 真混合 autotune：同层级扫 `(inner_tol, inner_iter)`，缓存复跑命中 |
| `quda_bistabcg.py` / `quda_multigrid.py` | QUDA/PyQUDA 直接示例 |
| `compare_*` | 双后端正确性或三方性能对照 |
| `benchmark_kupl*.py` | KUPL C++ 算子或 LIME MPI setup/solve 测量 |
| `build_full_mg_cache.py` | 构建两级 33-tensor MG 缓存 |
| `nv_ritz_cuda.py` | CUDA null 基的 Ritz 谱诊断（H=V†γ5SV；eigCG/deflation 前提检查，只读，单 task 单 DCU） |
| `qcu_*2quda_*` / `quda_*2qcu_*` | 显式格式转换 |

### 共享 setup MRHS 与真混合精度（2026-12-08）

```bash
# Torch：真实 stout+Clover 算子上共享层级 vs 每源重建
python pyqcu/testing/simple/torch_mrhs.py --lat 4 4 4 8 --batch 4 \
  --levels 2 --min-size 2 --mass 0.05

# KUPL：原生层级资产建一次、solve B 次（先设 KUPL_BOUNDARY_PHASE）
PYQCU_KUPL_LIB="$PWD/cpp/kupl/qcu/libqcu.so" \
  python pyqcu/testing/simple/kupl_mrhs.py --lat 8 8 8 16 --batch 4 \
  --levels 2 --dof 12 24 --atol 1e-6

# 同 gauge/源交叉验证（KUPL vs Torch，必须用紧容差）
python pyqcu/testing/simple/mrhs_cross_check.py --lat 6 6 6 12 \
  --batch 4 --levels 2 --torch-dof 12 4 --kupl-dof 12 8 --atol 1e-9

# 真混合精度：c128 外层 FGMRES + c64 MG 预条件
python pyqcu/testing/simple/torch_mixed_vcycle.py --lat 8 8 8 16 \
  --levels 2 --min-size 4 --precond cycle --inner-tol 0.6 --inner-iter 4 \
  --repeat 3

# Torch parity（Schur）多层 MG vs full-field（同一算符/源）
python pyqcu/testing/simple/torch_parity_mg.py --lat 8 8 8 16 \
  --levels 3 --min-size 2 --dof 12 4 4
```

判据：残差一律独立重算；交叉验证用 1e-9（松容差下 ~1e-5 的解差是容差
效应，不是后端差异）；KUPL 的粗层 BiCGStab 在 6³×12 + dof 12/8 偶发 NaN，
交叉验证脚本需重试或改 8³×16/dof 12/24。
| `check_*.py` | 输入自检与往返布局验证 |
| `give_gauss_gauge.py` | 生成 Gaussian SU(3) gauge |
| `_common.py` | 兼容门面、路径/默认值、HDF5/JSON、残差与状态共享工具 |
| `_lime.py` | 单文件 SciDAC/LIME 元数据与 gauge payload |
| `_layouts.py` | QCU/QDP/KUPL 与 Clover 布局转换 |
| `_runner.py` | 子进程、GPU 架构、KUPL 启动和报告共享工具 |
| `mpi/` | MPI 小格点快速验收入口 |
| `slurm_lime_backend_matrix.sh` | 集群环境下的 QCU/QUDA LIME 矩阵测量 |

## 状态与退出码

后端报告状态通常为：

| 状态 | 含义 |
|---|---|
| `PASS` | 后端完成求解，真残差满足验收，配置可比 |
| `WARN` | 数值完成但存在非致命可比性警告，例如显式 csw 与 gauge 元数据不同 |
| `FAIL` | 非有限结果、未收敛、配置错误、布局错误或后端运行失败 |
| `SKIP` | 直接示例检测到依赖缺失；聚合脚本会把 `SKIP` 视为不可通过 |

聚合入口 `solve_case.py`、`compare_*`、`mpi/solve_case.py` 的退出码：

- `0`：最终状态为 `PASS`。
- 非 `0`：失败、错误、超时、缺失依赖或没有发布报告。

## 必须先读的限制

1. QCU 内部使用 `kappa=1/(2*mass+8)`；`csw` 单独存放在 `argv[7]`。不要把
   QUDA asymmetric normalization 的解直接与 QCU 比较。
2. QUDA/QDP fermion 沿 x 做奇偶压缩；QCU parity 张量沿 t 压缩。禁止直接
   `reshape` 替代转换函数。
3. `solve_case.py` 是单次生产求解；`compare_three_way.py` 才是重复计时。
4. CUDA 与 QUDA 库不应在同一 Python 进程中同时加载。
5. LIME 子体积不是周期格点；它的真残差用于实现正确性，不是物理测量。

完整的输入、报告字段、环境变量、缓存和故障排查见
[`USER_GUIDE.md`](USER_GUIDE.md)，全部脚本参数见
[`COMMAND_REFERENCE.md`](COMMAND_REFERENCE.md)。
