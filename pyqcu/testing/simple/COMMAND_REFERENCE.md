# PyQCU Simple 命令参考

本文档逐项列出 `pyqcu/testing/simple/` 的主要用户命令。所有示例默认从仓库根目录
执行，并假定已运行：

```bash
source ./env.sh
```

每个 Python 脚本都支持：

```bash
python <script> --help
```

## 1. 输入准备

### `prepare_case.py`

用途：从 LIME 生成 production case；写 canonical HDF5 gauge/source 与 manifest。

```bash
python pyqcu/testing/simple/prepare_case.py \
  --lime ~/data/reference.lime \
  --lat 24 24 24 64 \
  --mass -0.277 \
  --csw 1.160920226 \
  --seed 42 \
  --out-dir data/production_L24
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--lime` | `~/data/beta6.20...cfg_9950.lime` | 输入 LIME |
| `--lat X Y Z T` | `24 24 24 64` | 目标格点，可为 LIME 前缀子体积 |
| `--mass` | LIME `Mass` 或 `0.05` | 写入 metadata 并用于后续检查 |
| `--csw` | LIME `clovCoeff` 或 `1.160920226` | Clover 系数 |
| `--seed` | `42` | NumPy PCG64 source seed |
| `--out-dir` | `data/production_<lat>` | 输出目录 |

输出：

- `gauge_<lat>_c64.h5`
- `source_<lat>_c64.h5`
- `case_manifest.json`

## 2. 生产求解

### `solve_case.py`

用途：选择 CUDA QCU、KUPL QCU 或 QUDA，执行一次冷求解。

```bash
python pyqcu/testing/simple/solve_case.py --backend <cuda|quda|kupl> [options]
```

通用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--backend` | 必填 | `cuda`、`quda`、`kupl` |
| `--lime` | home 路径的 reference LIME | 输入 LIME |
| `--gauge` | 无 | LIME/HDF5 gauge；覆盖 `--lime` |
| `--source` | 自动生成 | canonical source HDF5 `[4,3,X,Y,Z,T]` |
| `--lat` | `24 24 24 64` | 目标格点 |
| `--mass` | LIME 或默认 | 质量 |
| `--csw` | LIME 或默认 | Clover 系数 |
| `--atol` | `1e-6` | 后端容差 |
| `--seed` | `42` | source seed |
| `--out-dir` | `data/production_<lat>` | 输出目录 |
| `--output` | `solution_<lat>_<backend>_c64.h5` | 解路径 |
| `--report` | `report_<backend>.json` | 后端报告路径 |

CUDA 参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--device` | `cuda:0` | 目标 GPU |
| `--libqcu` | `auto` | `auto/sm60/sm70/default` |

QUDA 参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--device` | `cuda:0` | 目标 GPU |
| `--quda-variant` | `auto` | `auto/sm60/sm70/default` |

KUPL 参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--kupl-ranks` | `4` | MPI rank 数 |
| `--kupl-threads` | `4` | 每 rank OpenMP 线程数 |
| `--kupl-grid` | 自动（`choose_balanced_grid`，均匀分解） | 4D process grid |
| `--kupl-lib` | `default` | `default/lto` 或 `.so` 路径 |
| `--skip-independent-residual` | 关闭 | 信任后端 fail-closed 真残差检查 |

行为：

- 先调用 `prepare_case` 逻辑准备输入。
- CUDA/QUDA 子进程通过隔离环境选择架构库。
- KUPL 通过 `mpirun --bind-to none` 启动。
- 解先写 `.partial`，仅 `PASS` 时发布正式文件。
- 总是写 `last_solve_<backend>.json` 摘要；不适用于当前后端的字段直接省略，不写
  JSON `null`。
- 只有最终状态 `PASS` 返回 0。

## 2.1 自动调优（`pyqcu.tools.solver_tune`）

```bash
python -m pyqcu.tools.solver_tune --backend cuda|kupl|torch [options]
```

- `--backend` 指定单端；`--ranks` 固定 rank 总数，自动枚举合法 4D grid
  （局部格点每轴偶数且 `>= --min-local`，MG odd-Schur 局部维度被 `--mg-grid`
  整除；CUDA 还要求局部 parity 体积 `>= max(--block-sizes)`）。
- CUDA 候选 `--block-sizes` 默认 `256 128 64`，经 `PYQCU_CUDA_BLOCK_SIZE` 注入
  每个独立子进程；`--block-sizes` 必须是 `[16,256]` 内 2 的幂。KUPL 用
  `--threads`（或按 `SLURM_CPUS_PER_TASK`/affinity 推导）调每 rank 线程数。
- `--strategy staged`（默认）先扫求解器预设，再对胜出（`--top-k`）配置扫
  grid × block/threads；`--strategy full` 展开完整乘积；`--quick` 缩小预设。
  独立 BiCGStab 预设按 dtype 二选一：c128 只测 `bistabcg-mixed`，c64 只测
  `bistabcg-full`（不测另一项以节约 tune 时间）。
- `--timeout` 是单候选进程组硬超时；`--min-wall-ms` 为剪枝初始上界；
  `--budget` 为总预算。结果写 `--cache`（JSON）及同目录
  `pyqcu.solver.profile.csv`、`pyqcu.solver.record.csv`，`--summary` 写完整样本。
- 验收：`status=PASS`、独立真残差、迭代数 > 0；CUDA MG 必须
  `preconditioner_gate_events==0` 且 `preconditioner_gate_disabled==False`。
- 需要源码 checkout 中的 `pyqcu.testing.simple.mpi` 驱动；KUPL
  `--stout-nstep>0` 需预涂抹规范场并加 `--stout-already-applied`；Torch
  独立混合 BiCGStab 仅单 rank HDF5，Torch MG 外层仅 `bicgstab`/`ca-gcr`。
- 完整参数、记录字段与注意事项见 `skills/pyqcu-tune/SKILL.md`。

## 3. 直接 CUDA QCU 示例

### `qcu_bistabcg.py`

```bash
python pyqcu/testing/simple/qcu_bistabcg.py [options]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--lat` | `8 8 8 16` | 正确性格点 |
| `--mass` | LIME 或 `0.05` | 质量 |
| `--csw` | LIME 或 `1.160920226` | Clover 系数 |
| `--atol` | `1e-6` | 容差 |
| `--max-iter` | `1000` | 最大迭代 |
| `--device` | `cuda:0` | CUDA 设备 |
| `--gauge` | 无 | LIME/HDF5 gauge；无则生成 Gaussian gauge |
| `--source` | 自动生成 | full fermion HDF5 |
| `--seed` | `42` | 随机种子 |
| `--warmup` | `1` | 不计时求解次数 |
| `--repeats` | `3` | 计时次数，报告 median |
| `--output` | 无 | 可选解 HDF5 |
| `--report` | `performance_qcu_bistabcg.json` | 报告路径 |

### `qcu_multigrid.py`

```bash
python pyqcu/testing/simple/qcu_multigrid.py [options]
```

默认配置为 2026-12-17 aligned v3 实测最佳 `mg_best`（`params[54]` 写入
FGMRES|MR|post20，`params[56]=-1` 显式 0 pre）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--levels` | `2` | hierarchy 层数 |
| `--outer` | `fgmres` | 外层 Krylov |
| `--smoother` | `mr` | 内层平滑器 |
| `--mu-pre` / `--mu-post` | `0` / `20` | MR pre/post 步数 |
| `--dof` | `12 20 24 24` | 每层块自由度（level 1 E=20） |
| `--mg-grid` | `4 4 4 4` | 粗化 block size |
| `--restart` | `5` | coarse-correction interval |
| `--coarse-max-iter` | `8` | 粗层最大迭代 |
| `--coarse-tol-factor` | `1e9` | 粗层容差倍率 |
| `--nv-iters` | `3` | null-vector inverse iteration 次数 |
| `--atol` | `5e-7`（c64）/`5e-9`（c128） | solver target |
| `--max-iter` | `5000` | 外层迭代上限 |
| `--no-cache` | 关闭 | 禁用 null-vector/coarse cache |

注意：该脚本的完整 coarse hierarchy 在 Python/CUDA 主进程中构建；`--levels 1`
只是 fine-only 路径。MPI 入口 `mpi/qcu_multigrid.py` / `mpi/solve_case.py
--backend cuda` 默认同一 `mg_best`，并可显式加 `--tune-solver`（默认关闭）、c128 默认
`PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`（见 `mpi/USER_GUIDE.md` §6.2）。

## 4. 直接 KUPL 示例

### `kupl_bistabcg.py`

```bash
KUPL_OMP_THREADS=8 OMP_NUM_THREADS=8 \
python pyqcu/testing/simple/kupl_bistabcg.py [options]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--lat` | `8 8 8 16` | 正确性格点 |
| `--mass` | 自动/LIME | 质量 |
| `--csw` | 自动/LIME | csw |
| `--atol` | `1e-6` | 容差 |
| `--max-iter` | `1000` | 最大迭代 |
| `--dtype` | `c64` | `c64/c128` |
| `--gauge` | 单位 gauge | LIME/HDF5 gauge |
| `--source` | 自动生成 | source HDF5 |
| `--seed` | `42` | source seed |
| `--output` | 无 | 解 HDF5 |
| `--report` | `performance_kupl_bistabcg.json` | 报告路径 |

该脚本为单 MPI rank 的 ABI/数值示例，不是多 NUMA 生产入口。生产多 rank
BiStabCG 使用 `mpi/solve_case.py --levels 1 --restart 0`；真正 Legacy-MG 使用
`--levels 2 --restart 5` 并复用身份匹配的全局 cache。

### `kupl_two_stage.py`

```bash
python pyqcu/testing/simple/kupl_two_stage.py --output SOL.h5 --report SOL.json \
  [kupl_multigrid.py 的其余参数]
```

单进程两段式：先按 `--dtype c64`、`--stage-atol`（默认 1e-6）求解，再把解
作为 `--dtype c128`、`--atol` 会话的初值。`--levels/--dof/--coarse-cache/
--write-coarse-cache` 只作用于 c64 stage；c128 stage 固定 `--levels 1`。
stage1 报告写 `<report>.stage1.json`。

### `kupl_multigrid.py`

```bash
mpirun [OpenMPI options] -np <ranks> \
  python pyqcu/testing/simple/kupl_multigrid.py [options]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--lat` | `8 8 8 16` | 正确性格点 |
| `--grid` | `(MPI size,1,1,1)` | process grid；乘积必须等于 MPI size |
| `--mass` / `--csw` | 自动/LIME | 物理参数 |
| `--atol` | `1e-6` | 容差 |
| `--max-iter` | `1000` | 最大迭代 |
| `--dtype` | `c64` | `c64/c128` |
| `--levels` | `2` | 只支持 1 或 2 |
| `--dof` | `12 2 2 2 2` | 每层 E |
| `--mg-grid` | `2 2 2 2` | 粗化 block |
| `--restart` | `5` | `0` 关闭 coarse correction |
| `--coarse-max-iter` | `200` | 粗层迭代上限 |
| `--coarse-tol-factor` | `1e4` | 粗层容差倍率 |
| `--nv-iters` | `2` | null-space iter |
| `--coarse-cache` | 无 | 全局 33-tensor 缓存 |
| `--write-coarse-cache` | 无 | 单 rank 导出缓存 |
| `--build-device` | `cpu` | `cpu/cuda` |
| `--no-deflate` | 关闭 | 禁用初始 coarse correction |
| `--outer` | `default` | 外层模式字（与 CUDA worker 对齐）：`default` 写 0（零字 → C++ 回填 FGMRES(10)\|MR\|post20，pre=0）；`fgmres` 写 `FGMRES`（1）；`ca-gcr` 写 `CA_GCR`（8，块 GCR）；`bicgstab-l` 写 `BICGSTABL`（128，BiCGStab(2)）；非零字与 `--smoother`/`--cycle` 位组合。报告记录 `outer`/`outer_solver_mode`/`outer_solver`。CG 由 C++ 门拒绝；FGMRES/CA-GCR/BiCGStabL 互斥 |
| `--smoother` | `mr` | 模式字中的平滑器：`mr` 写 `_MG_MODE_MR_SMOOTHER_`(2)；`chebyshev` 写 `_MG_MODE_CHEBYSHEV_`(4)（替换 fine pre-smoothing 与内层 pre/post smoother，fine post 仍为 MR，与 CUDA 一致）；二者互斥 |
| `--cycle` | `v` | 粗循环类型写入模式字：`w`=16、`f`=32、`k`=64（互斥；`v` 不写位）。W/F 递归两次粗修正，K 用 FGMRES(2)+递归 K-cycle |
| `--mu-pre` | 省略 | MR pre 步数（params[56]，CUDA `_MG_MU_PRE_`）：省略写 0（显式模式为 4，零字为 0）；0 写 -1（关闭 pre，CUDA worker 哨兵）；正值按原值 |
| `--mu-post` | 省略 | MR post 步数（outer-mode bits 16..23，N+1 编码）：省略不写（零字→20，显式→0）；给定 0..254 显式编码，`--outer default` 时同时写出隐含的 FGMRES\|MR 位 |
| `--verbose` | 关闭 | 运行时 verbose |
| `--verbose-build` | 关闭 | 粗算子构建 verbose |
| `--local-stencil` | 关闭 | local stencil builder |
| `--local-stencil-batch` | `4` | local builder batch |
| `--gauge` / `--source` | 自动 | 输入 |
| `--num-src` | `1` | 多 RHS：`--source` 为 `[N,4,3,X,Y,Z,T]` 批源 |
| `--source-list` | 无 | 每行一个单源文件；一个作业批处理 N 个源（与 `--source`/`--num-src` 互斥） |
| `--gauge-slab-dir` | 无 | `prepare_mpi_slab.py` 生成的 gauge rank slab 目录 |
| `--source-slab-dir` | 无 | `prepare_mpi_slab.py` 生成的 source rank slab 目录 |
| `--seed` | `42` | source/随机 gauge |
| `--skip-independent-residual` | 关闭 | 跳过 NumPy 真残差 |
| `--output` / `--report` | 解/报告路径 | 输出 |

多 rank 约束：

- `grid` 乘积等于 MPI rank 数。
- 每维 local extent 必须为偶数。
- `levels>1, restart!=0` 时多 rank 必须提供 `--coarse-cache`。

`kupl_multigrid.py` 的 `--grid` 默认仍是 `(MPI size,1,1,1)`（单轴 x 分解），
其余入口（`solve_case.py`、`compare_three_way.py`、`mpi/*`、`benchmark_kupl_lime_mpi.py`）
未给 grid 时调用 `pyqcu.testing.simple._common.choose_balanced_grid()` 做**均匀分解**：
`prod(grid)=size`、local 偶数、`grid_t | T/2`，并取 `max(local)/min(local)` 最小。
该默认只保证几何均匀；任何已发布的测量都要显式写 `--grid`（L24 最优是
`1 1 1 32`，不是均匀分解给出的 `2 2 2 4`）。

固定 `(lattice, grid)` 的多 rank 计时可用连续 slab 缓存，避免所有 rank 同时解析
一个全局 HDF5 的非连续 hyperslab：

```bash
python pyqcu/testing/simple/prepare_mpi_slab.py \
  --input data/production_L24/gauge_24x24x24x64_c64.h5 \
  --lat 24 24 24 64 --grid 1 1 1 16 \
  --output-dir data/production_L24/gauge_slabs_11116 \
  --kind gauge --dtype c64

python pyqcu/testing/simple/prepare_mpi_slab.py \
  --input data/production_L24/source_24x24x24x64_c64.h5 \
  --lat 24 24 24 64 --grid 1 1 1 16 \
  --output-dir data/production_L24/source_slabs_11116 \
  --kind source --dtype c64
```

随后给 `kupl_multigrid.py` 同时传 `--gauge-slab-dir` 和 `--source-slab-dir`。
slab 目录绑定 process grid；改变 rank 数或 `grid` 后必须重新生成，不能复用。
- 多 rank 不支持 `--write-coarse-cache`。

推荐生产编排使用 `mpi/solve_case.py`，它会自动构建/校验全局 cache、记录每 rank
NUMA/内存环境和独立真残差。`simple/solve_case.py` 与 `mpi/solve_case.py` 都在
内部启动 `mpirun`，外层不得再次嵌套。

环境检测与生产变量建议：

```bash
python -B pyqcu/testing/kupl/kupl_env.py \
  --ranks 4 --threads-per-rank 32 \
  --lattice 24 24 24 64 --dtype c64 --grid 1 1 2 2
```

默认输出 `logs/kupl_env-vYYYY-MM-DD-HH-MM-SS.txt`。没有唯一 HBM NUMA offset
证据时只建议 `KUPL_MEMORY_NODE=local`；`preferred` 不能作为实际使用 HBM 的保证。

## 5. 直接 QUDA 示例

### `quda_bistabcg.py`

```bash
python pyqcu/testing/simple/quda_bistabcg.py [options]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--lat` | `8 8 8 16` | 正确性格点 |
| `--mass` | LIME 或默认 | 质量 |
| `--tol` | `1e-6` | QUDA tolerance |
| `--max-iter` | `1000` | 最大迭代 |
| `--csw` | LIME 或默认 | clover |
| `--gauge` | 无 | LIME/HDF5 |
| `--source` | 自动 | source |
| `--seed` | `42` | 随机种子 |
| `--warmup` | `1` | 不计时次数 |
| `--repeats` | `3` | 计时次数 |
| `--output` | 无 | QCU HDF5 解 |
| `--report` | `performance_quda_bistabcg.json` | 报告 |

相关环境变量：

- `QUDA_INSTALL`
- `QUDA_KAPPA_NORMALIZATION=1`
- `QUDA_VERBOSE`
- `QUDA_USE_INIT_GUESS_NO`
- `QUDA_BICGSTAB_INVERTER`

### `quda_multigrid.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--lat` | `8 8 8 16` | 正确性格点 |
| `--mass` | 自动 | 质量 |
| `--tol` | `1e-6` | tolerance |
| `--max-iter` | `1000` | 最大迭代 |
| `--csw` | 自动 | csw |
| `--gauge` / `--source` | 自动 | 输入 |
| `--num-src` | `1` | 多 RHS：`--source` 为 `[N,4,3,X,Y,Z,T]` 批源 |
| `--source-list` | 无 | 每行一个单源文件；一个作业批处理 N 个源（与 `--source`/`--num-src` 互斥） |
| `--seed` | `42` | seed |
| `--output` | 无 | 解 |
| `--levels` | `2` | MG levels |
| `--nvec` | `24` | null-vector 数 |
| `--block` | `2 2 2 2` | geometric block |
| `--report` | `performance_quda_multigrid.json` | 报告 |

## 6. 双后端正确性对照

### `compare_bistabcg.py`

```bash
python pyqcu/testing/simple/compare_bistabcg.py \
  --gauge <lime-or-h5> --lat X Y Z T [options]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--gauge` | 必填 | 共享 gauge |
| `--lat` | 必填 | 格点 |
| `--mass` / `--csw` | 自动 | 物理参数 |
| `--atol` | `1e-6` | 两侧容差 |
| `--max-iter` | `1000` | 两侧最大迭代 |
| `--qcu-device` | `cuda:0` | QCU GPU |
| `--seed` | `42` | source seed |
| `--timeout` | `3600` s | 每后端超时 |
| `--solution-rtol` | `5e-3` | 解相对 L2 差上限 |
| `--output` | `performance_simple_bistabcg_pair.json` | 汇总报告 |

输出目录还包含每次运行的 source、两侧报告和两侧解文件。

### `compare_kupl_bistabcg.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--gauge` | 自动生成 | LIME/HDF5 gauge |
| `--lat` | `8 8 8 16` | 正确性格点 |
| `--mass` | `0.17` | 质量 |
| `--csw` | `0.8` | csw |
| `--atol` | `1e-6` | 容差 |
| `--max-iter` | `500` | 最大迭代 |
| `--seed` | `42` | gauge/source seed |
| `--kupl-threads` | `2` | KUPL OpenMP |
| `--timeout` | `3600` s | 后端超时 |
| `--solution-rtol` | `5e-3` | 解差上限 |
| `--output` | `performance_simple_kupl_quda_bistabcg.json` | 汇总 |

### `compare_kupl_multigrid.py`

在上一组参数基础上增加：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--levels` | `2` | 只支持 1/2 |
| `--dof` | `12 2` | level E |
| `--mg-grid` | `2 2 2 2` | block |
| `--restart` | `5` | coarse correction |
| `--coarse-max-iter` | `200` | coarse iterations |
| `--nv-iters` | `2` | null-space iteration |
| `--solution-rtol` | `5e-3` | 解差门限 |
| `--output` | `performance_simple_kupl_quda_multigrid.json` | 汇总 |

除解差外还要求 KUPL `verify_status=0`。

## 7. 三方性能测量

### `compare_three_way.py`

```bash
python pyqcu/testing/simple/compare_three_way.py [options]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--lat` | `24 24 24 64` | 格点 |
| `--lime` | home reference LIME | 输入 |
| `--gauge` | 无 | HDF5 gauge，覆盖 LIME |
| `--source` | 自动 | source HDF5 |
| `--mass` / `--csw` | LIME/default | 参数 |
| `--atol` | `1e-6` | 容差 |
| `--seed` | `42` | source seed |
| `--warmup` | `1` | 不计时次数 |
| `--repeats` | `3` | 计时次数 |
| `--device` | `cuda:0` | CUDA/QUDA 设备 |
| `--libqcu` | `auto` | native库选择 |
| `--quda-variant` | `auto` | QUDA选择 |
| `--gpu-warmup-seconds` | `3.0` | GPU 时钟预热；0 关闭 |
| `--backends` | `cuda,quda,kupl` | 可传 `all` 或逗号子集 |
| `--kupl-ranks` | `4` | rank 数 |
| `--kupl-threads` | `4` | OpenMP |
| `--kupl-grid` | 自动（`choose_balanced_grid`，均匀分解） | process grid |
| `--kupl-lib` | `default` | KUPL library |
| `--out-dir` | `data/benchmark_three_way` | 输出 |

输出 `summary.json`、`summary.md` 和每后端独立 JSON。

## 8. KUPL benchmark 与缓存

### `bench_hw_ratio.py`

CPU/DCU 同 ABI 微基准、硬件比 `R_hw` 判定、以及跨后端中间量逐元素对照：
`measure --backend cpu|dcu --kernel wilson|clover|schur|coarse-wide --dump <prefix>`
（每 rank 写 `<prefix>_rankN.npz`；`--gauge-input <prefix>_rank{rank}.npz`
固定同字节 gauge；coarse-wide 可加 `--dump-minimal` 只写 output/source），
`compare --left <prefix> --right <prefix> --dtype c64|c128 [--ranks N]`；
E1/E2 结果见 `logs/v202612150438.txt`、`logs/v202612150447.txt`。

### `benchmark_kupl.py`

用途：重复运行 C++ operator benchmark。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--binary` | 自动查找 build binary | benchmark 可执行文件 |
| `--lat` | `16 16 16 32` | 格点 |
| `--grid` | `(1,1,1,1)` | process grid |
| `--iterations` | `10` | 每轮 kernel iteration |
| `--repeats` | `5` | 进程重复次数 |
| `--threads` | `16` | OpenMP threads |
| `--timeout` | 后端超时 | 秒 |
| `--output` | `performance_kupl_benchmark.json` | 汇总 |

### `benchmark_kupl_lime_mpi.py`

必须由外部 `mpirun` 启动：

```bash
mpirun --bind-to numa --map-by ppr:1:numa -np 4 \
  python pyqcu/testing/simple/benchmark_kupl_lime_mpi.py \
  --gauge reference.lime \
  --lat 24 24 24 64 \
  --grid 1 4 1 1 \
  --threads 8 \
  --warmups 1 --repeats 5
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--gauge` | 必填 | LIME/HDF5 |
| `--lat` | `24 24 24 64` | 全局格点 |
| `--grid` | 自动（`choose_balanced_grid`，均匀分解） | 乘积必须匹配 MPI size |
| `--mass` / `--csw` | 文件 metadata | 参数 |
| `--dtype` | `c64` | c64/c128 |
| `--atol` | `1e-6` | 容差 |
| `--max-iter` | `1000` | solver iterations |
| `--threads` | `1` | OpenMP |
| `--warmups` | `1` | warmup |
| `--repeats` | `5` | timed repeats |
| `--source` | 自动 | global source |
| `--seed` | `42` | seed |
| `--report` | `performance_kupl_lime_mpi.json` | 报告 |

### `build_full_mg_cache.py`

```bash
mpirun --allow-run-as-root --oversubscribe --bind-to none -np 4 \
  python -B -m pyqcu.testing.simple.mpi.build_full_mg_cache \
  --gauge gauge.h5 --lat X Y Z T \
  --mass M --csw C \
  --dof 12 12 --mg-grid 2 2 2 2 \
  --grid GX GY GZ GT \
  --output cache.h5
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--gauge` | 必填 | 目标格点 canonical HDF5 |
| `--lat` | 必填 | 四维格点 |
| `--mass` / `--csw` | 必填 | 物理参数 |
| `--dtype` | `c64` | c64/c128 |
| `--dof` | `12 12` | 两层 E |
| `--mg-grid` | `2 2 2 2` | coarse block |
| `--nv-iters` | `1` | null-space iteration |
| `--seed` | `42` | builder seed |
| `--build-device` | `cuda` | `cpu/cuda` |
| `--batch-size` | `4` | local stencil probe batch |
| `--grid` | 按 rank 自动 | 4D MPI process grid，乘积必须等于 rank 数 |
| `--ranks` | `MPI_COMM_WORLD` | 可选预期 rank 数校验 |
| `--output` | 必填 | cache HDF5 |
| `--report` | 无 | setup 和 SHA256 报告 |

MPI 入口固定构建 2-level 33-tensor cache。每个 rank 生成自己的 null-vector、
计算 coarse slab，并通过周期 overlap patch 完成 local stencil；rank 0 只负责
全局组装、manifest 和原子发布。父目录的 `build_full_mg_cache.py` 保留单进程
兼容行为。

## 9. Gaussian gauge 生成

### `give_gauss_gauge.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--lat` | `8 8 8 16` | 四维必须为正偶数 |
| `--seed` | `42` | random seed |
| `--sigma` | `0.1` | Gaussian width |
| `--mass` | `0.05` | 写入 metadata/kappa |
| `--device` | `cpu` | torch device |
| `--backend` | `auto` | `auto/qcu/torch` |
| `--output` | `data/gauge_gauss_<lat>_seed<seed>_c64.h5` | 输出 |

需要 QCU 路径时应显式指定 `--backend qcu --device cuda:N`，避免 auto 在 CPU device 上
选择 QCU。

## 10. 格式转换与检查

### gauge

| 命令 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `quda_gauge2qcu_gauge.py` | LIME/QDP | QCU HDF5 | QDP `[dir,t,z,y,x,3,3]` -> QCU |
| `qcu_gauge2quda_gauge.py` | QCU HDF5 | QDP `.npy/.h5/.lime` | QCU -> QDP/QIO |

共同参数：`--input`、`--output`、`--dry-run`。

### fermion

| 命令 | 输入 | 输出 |
|---|---|---|
| `qcu_fermion2quda_fermion.py` | QCU `[4,3,x,y,z,t]` | QDP compressed `[2,t,z,y,x/2,4,3]` |
| `quda_fermion2qcu_fermion.py` | QDP compressed | QCU full |

共同参数：`--input`、`--output`、`--dry-run`。

### clover

| 命令 | 输入 | 输出 |
|---|---|---|
| `qcu_clover2quda_clover.py` | QCU `[4,3,4,3,x,y,z,t]` | packed `[2,t,z,y,x/2,2,36]` |
| `quda_clover2qcu_clover.py` | packed QUDA | QCU clover |

`quda_clover2qcu_clover.py` 额外支持 `--dtype complex64|complex128`。

### check 工具

| 命令 | 无输入时 | 有输入时 |
|---|---|---|
| `check_gauge.py` | 单位 gauge self-test | finite、roundtrip、unitarity |
| `check_fermion.py` | 零场 self-test | finite、roundtrip、norm |
| `check_clover.py` | Hermitian block self-test | finite、clover roundtrip |

共同参数：`--input`、`--backend auto|qcu|quda`、`--dataset data`。

## 11. 集群矩阵脚本

### `slurm_lime_backend_matrix.sh`

用途：在站点特定 Slurm/BSCC 环境中构建 QCU/QUDA 并运行 LIME rank/precision 矩阵。

常用环境变量：

| 变量 | 作用 |
|---|---|
| `PYQCU_ROOT` | 仓库根 |
| `PYQCU_CUDA_LIB` | CUDA native `libqcu.so` 路径 |
| `PYQCU_DCU_LIB` | DCU native `libqcu.so` 路径 |
| `PYQCU_KUPL_LIB` | KUPL 稳定 `libqcu.so` 路径 |
| `PYQCU_REFERENCE_LIME` | 输入 LIME |
| `PYQCU_LIME_SCOPE=smoke|formal` | smoke 或正式矩阵 |
| `PYQCU_LIME_BACKENDS` | `qcu quda` |
| `PYQCU_LIME_PRECISIONS` | `c64 c128` |
| `PYQCU_LIME_RANKS` | `1 2 4` |
| `PYQCU_LIME_WARMUPS` | warmup 次数 |
| `PYQCU_LIME_REPEATS` | timed repeat 次数 |
| `PYQCU_LIME_MAX_ITER` | solver 最大迭代 |
| `PYQCU_LIME_TIMEOUT` | 每次 mpirun 超时 |
| `PYQCU_LIME_RESULT_ROOT` | 结果根目录 |
| `PYQCU_SKIP_BUILD=1` | 跳过 build/install |
| `PYQCU_MPI_DEVICE_AWARE` | CUDA-aware MPI 开关，默认 0 |

该脚本不是通用 local quickstart；先检查站点路径和 `BSCC_ENV`。

## 12. MPI 小格点入口

```bash
python pyqcu/testing/simple/mpi/solve_case.py --help
```

完整参数、示例和报告字段见 [`mpi/USER_GUIDE.md`](mpi/USER_GUIDE.md)。

## 13. 内部模块

以下文件不是日常用户 CLI：

| 文件 | 职责 |
|---|---|
| `_common.py` | 兼容门面、路径/默认值、HDF5/JSON、残差与状态共享函数 |
| `_lime.py` | 单文件 SciDAC/LIME 元数据与 gauge payload |
| `_layouts.py` | QCU/QDP/KUPL 与 Clover 布局转换 |
| `_runner.py` | GPU 隔离、library variant、KUPL 命令构造 |
| `kupl_residual.py` | KUPL/CUDA MPI 分布式独立真残差 |
| `test_coarse_cache.py` | coarse cache alias regression |
| `compare_three_way.py` | 三方重复计时与报告入口；旧 `bench_three_way.py` 转发壳已删除 |

## 14. 推荐帮助命令

```bash
python pyqcu/testing/simple/prepare_case.py --help
python pyqcu/testing/simple/solve_case.py --help
python pyqcu/testing/simple/qcu_bistabcg.py --help
python pyqcu/testing/simple/qcu_multigrid.py --help
python pyqcu/testing/simple/kupl_bistabcg.py --help
python pyqcu/testing/simple/kupl_multigrid.py --help
python pyqcu/testing/simple/quda_bistabcg.py --help
python pyqcu/testing/simple/quda_multigrid.py --help
python pyqcu/testing/simple/compare_three_way.py --help
python pyqcu/testing/simple/build_full_mg_cache.py --help
```
