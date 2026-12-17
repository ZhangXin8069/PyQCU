> **⚠ 2026-12-17 晚第三次严重错误警示**：CUDA in-run MG null builder 的
> `clover_odd_inv=clover_even_inv` 别名被默认 symmetric BiCGStab 当 A_oo^{-1}，
> 使 aligned v2 的 qcu_mg in-run 数据（mu10 1934 it/9.34 s vs 显式 cache
> 51 it/1.943 s；tuner 选 mu35 4.28 s）作废；KUPL 历史数据不受影响。
> 修复（null builder 强制 `SYMMETRIC=0/EVEN=0` + C++ alias fail-closed）与
> v3 重测见 `logs/v202612172050.txt`；发布 MG 数据前必须 gate_events=0 +
> 显式 cache A/B；历史 5.68× 与 KUPL 5.813× 的 CUDA 基线是真实旧 cache 数据。

## 当前边界

已实现 Wilson/Clover dslash、Wilson BiStabCG/CG、Clover 构造/逆、
supplied Clover dslash、Clover Schur prepare/reconstruct、Clover BiStabCG、
3D Laplacian、Gaussian gauge、legacy 递归 Clover-MG/verify（外层
FGMRES(10)、CA-GCR、BiCGStab(2)；MR/Chebyshev 平滑；V/W/F/K 循环；
cuache 语义、门控与粗层语义按 CUDA 对齐，见 logs/v202612150001..150005.txt）、
strict coarse/MATPC/R-P、持久 V-cycle 与右预条件 FGMRES。
Legacy MG 支持 c128-fine/c64-coarse `--mixed-coarse`（可用 c64 ranked
cache 驱动，多 rank verify0）与 c128 outer 的 `PYQCU_MG_FINE64=1`
c64 fine 平滑镜像；同精度 c64/c128 仍为默认。
CG 模式仍显式拒绝；LIME/HDF5 I/O 与 GPU 执行不属于 KUPL。

`levels=1`（无粗空间）走全格点 parity-Schur BiCGStab，不调用 coarse hierarchy；
c128 全格点 `24^3x64` 的 `10.282 s / 21 it` 就是该路径，不能写成 c128 coarse 性能。

## 多 RHS 共享 setup（2026-12-08，真加速路线）

KUPL 的 Legacy-MG 把**层级构建**（`build_coarse_assets` 的 null-vector +
33-stencil）与**求解**（`applyCloverMultigridQcu`）分开：构建一次，之后每个
右端项只调用 solve。这是 CPU 上唯一真实的 MRHS 加速机理——批量 dslash 在
CPU 上是 B 倍浮点，不会更快（Torch 端实测 8³×16 c128 B=4：批量 1.18 s 对
顺序 0.120 s）。

**驱动**：`pyqcu/testing/simple/kupl_mrhs.py`

```bash
env -i HOME="$HOME" PATH="$HOME/miniforge3/bin:/usr/local/bin:/usr/bin:/bin" \
  PYTHONPATH="$PWD" OMP_NUM_THREADS=4 \
  PYQCU_KUPL_LIB="$PWD/cpp/kupl/qcu/libqcu.so" \
  python3 pyqcu/testing/simple/kupl_mrhs.py \
    --lat 8 8 8 16 --mass 0.05 --batch 4 --levels 2 --dof 12 24 --atol 1e-6
```

流程（单 rank）：

1. `make_params` → `applyInitQcu` → `applyCloversQcu`（parity 0/1）→
   `applyEndQcu`，并**递增 `SET_INDEX`**（`set_ptrs[idx]=0; idx+=1`）。
2. `build_coarse_assets(..., gauge_parity=gauge, clover_assets=clovers,
   boundary_phase=(1,1,1,-1))` → **资产数组**。
3. `configure_mg(params, argv, set_ptrs, ...)` 把资产指针写进 `set_ptrs`。
4. `LegacyMultigrid(...).setup()` → `params[SET_PLAN]=PLAN_SOLVER`。
5. 每个源一次 `solver.solve(rhs)`；最后 `solver.close()`。

**实测（8³×16 c128、mass 0.05、levels=2、dof 12/24、B=4，登录节点）**：
setup 15.1 s；共享求解 8.6–9.6 s/源，总 36.6–51.8 s；每源重建 14.1–21.1 s/源，
总 68.0–82.7 s → **1.60–1.86×**（登录节点）；c06r2n07 独占 4 CPU +
NUMA 绑定时测得 **2.66×**；独立 `relative_full_residual` 全部 ≤9.9e-7。
共享与独立重建的解差 ~5e-5（重建时层级 RNG 状态推进，预条件器略有不同；
残差都过门），这与 Torch 端逐位相同不同。
粗层 BiCGStab 未收敛不再 `MPI_Abort`（2026-12-08）：非有限解→零粗修正，
有限未达标→保留部分修正，均打印 WARNING；最终由外层与独立真残差判定。
6³×12 cross-check 两次 PASS，4⁴×8 + dof 12/2 亦 PASS。

**两个必须遵守的坑**：

1. `KUPL_BOUNDARY_PHASE` 必须在**第一次 QCU 调用前**设置。后端在
   `applyInitQcu` 建几何时读取它；事后设置会得到“细层周期、粗层反周期”
   的错配，粗层 BiCGStab 发散。
2. `build_coarse_assets` 返回的 NumPy 资产数组必须在求解期间**保持存活**
   （返回值或挂到对象上）。`configure_mg` 只写裸指针；数组被 GC 后 C++ 读
   悬空指针，实测在 `applyCloverMultigridQcu` 内 SIGSEGV。

**交叉验证状态**：KUPL 独立残差 PASS；尚未与 Torch 在**同一 gauge/源**上
逐项对照，按 `pyqcu-three-backend-parity` 标记为 **未交叉验证**。
下一步：给两个驱动加 `--gauge-file/--source-file`，同输入对比解与残差。

## mu_post 后平滑（G15，2026-12-08）

KUPL 现在接受 CUDA 的 `_MG_USE_OUTER_MODE_` 编码：**bits 16..23 = 值+1**
（0=未设置），`mg_mu_post()` 读取它（环境变量 `PYQCU_MG_MU_POST` 仅作回退），
在预条件器的粗修正之后按 `r = in - A x` 做 N 步 MR 后平滑。CLI：

```bash
python pyqcu/testing/simple/kupl_multigrid.py ... --levels 2 --outer fgmres --mu-post 8
```

实测（8³×16 c64、levels=2、dof 12/24、同 gauge；墙钟为纯求解）：

| mu_post | wall (s) | 真残差 |
|---|---|---|
| 0 | 7.57 | 4.16e-7 |
| 4 | 4.01 | 2.87e-7 |
| 8 | 3.06–3.50 | 5.9e-7 |
| 32 | 3.04 | 1.32e-7 |

**推荐 `--mu-post 8`（~2.4×）或 32（残差更低）**；默认 0 保持旧行为。
C++ `tests/test_mg_arithmetic.cpp` 已加 mode-bit 用例，`kupl_qcu_tests` PASS。

## 真混合精度 Clover BiCGStab（G40，2026-12-09）

KUPL 原生 `applyCloverBistabCgQcu` 现在支持**单次求解内**的逐精度混合（不是
两段式 c64 预解 + c128 热启动）：

- **c64**：Krylov 递推向量 `r/rhat/p/v/t` 与 Schur 补 matvec。算子用 c64 镜像
  的 gauge / `clover[parity]` / `inverse[1-parity]`，走已有的
  `LatticeSet<float>` 代码路径（dslash、clover onsite、halo、OpenMP 分块），
  不是第二套 kernel。
- **c128**：解 `x`（每次迭代 `x += alpha p + omega r`，乘积在 double 形成）与
  reliable update 的真残差 `r = b - S_c128 x`。
- 标量与归约都用 **double** 累加（QUDA BiCGstab 的 scalar 也是 double）。
- reliable update 照 `quda/lib/inv_bicgstab_quda.cpp` 非 pipeline 路径：
  `rNorm < delta*maxrr` 时用 c128 重算真残差并替换递推残差、重置
  `maxrr/maxrx`，然后用同一 `x` 继续；默认 `delta=0.1`（QUDA
  `reliable_delta` 默认）。最终仍用 c128 Schur 真残差和全场真残差 fail-closed。

开关（ABI 不变：58 int params / 8 argv / 101 set_ptrs）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `KUPL_CLOVER_MIXED` | 未设置=关 | 显式启用；`0/false/no/off` 也关闭。关闭时 c128 路径与改动前等价（仅日志多 `mixed=0`），c64 求解忽略该开关 |
| `KUPL_CLOVER_MIXED_DELTA` | `0.1` | reliable update 阈值；越小更新越少（0.01 = 每两阶） |

实现：`cpp/kupl/qcu/src/lattice_solver.cpp` 的 `mixed_clover_enabled()` /
`ensure_mixed_precision_state()` / `solve_clover_mixed()`；c64 镜像
`LatticeSet<float>` 在首次混合求解时惰性构建；`backend.cpp` 保存 101 项
`set_ptrs` 表副本，使镜像集合同样读到边界相位字（`set_ptrs[100]`）。

驱动：

```bash
python -m pyqcu.testing.simple.benchmark_kupl_lime_mpi \
  --gauge <LIME/H5> --source <point.h5> --lat 24 24 24 64 --dtype c128 \
  --mass -0.277 --csw 1.160920226 --atol 1e-9 --t-boundary -1 \
  --threads 4 --warmups 1 --repeats 3 --mixed-precision \
  --export-solution data/tmp/g40/mixed_c128_l24_solution.h5
```

`--t-boundary/--boundary-phase` 同时写 `set_ptrs[100]` 并传给独立真残差的
torch 算符；两处必须一致，否则独立残差会假失败（2026-12-09 实测：只给 KUPL
反周期而 torch 用周期，L24 独立残差 0.31，求解本身正确）。

**实测（2026-12-09，作业 75319643，c10r3n00；1 rank × 4 OMP，
`KUPL_NUMA_BIND=0`；L24 24³×64 真实 LIME、点源 [0,0,0,0]、t 反周期、
c128、atol 1e-9、库 sha256 `946b04f3…`）**：

| 档 | iters | 独立真残差 | steady median (min/max) | 相对全 c128 |
|---|---|---|---|---|
| 全 c128（混合关） | 31 | 6.083e-11 | 42.080 s（42.045/42.085） | 1.000× |
| 混合 c128（delta 0.1） | 31 | 4.103e-11 | 31.795 s（31.748/31.839） | **0.756×（1.32× 加速）** |

混合解与全 c128 解相对差 **9.55e-11**；迭代数不变（31 vs 31）；峰值 RSS
10,967,024 KiB（10.46 GiB，14 GB 配额内）。注意该节点当时 CPUAlloc=20/32，绝对值比空闲节点
慢约 1.7×（同库同输入在 c06r2n07 全 c128 为 24.74 s）；**加速比取自同一
作业内相邻两档**，clover setup 两档均为 3.43 s，说明负载稳定。

8³×16 c128 正确性（登录节点，仅正确性；墙钟受共享登录节点负载影响不可比）：
点源/反周期 mixed vs full 解相对差 2.13e-10、独立残差 8.57e-11 vs
9.79e-11、迭代 60/60；点源/周期 1.33e-11；随机源/周期 5.27e-10、迭代 64/63。

**多 rank**：2 rank（grid 1,1,1,2）8³×16 c128 反周期冒烟 PASS（full 9.79e-11 /
mixed 9.15e-11，各 60 迭代）；KUPL 2 rank 解与 1 rank 解逐位一致（≤2.6e-16）。
排查中发现并修复的是**驱动参考算符**的相位缺陷：`give_wilson` 用
`wrap_slice_is_global()` 按 MPI 进程网格判断 wrap 是否全局，对 root-gather
后的全局场在 2 rank 时 rank 0 会跳过反周期符号（独立残差假 FAIL 0.2286）；
驱动现在先把符号乘到 gauge 副本再以平凡相位调用。**未做**：4 rank、多 rank
性能、L32/L48。默认关闭，因此生产 c128 行为不受影响。
**2026-12-16 补充**：`mixed_cross_check.py` 已改为在 Torch reliable 模式下
对照 KUPL 真混合 BiCGStab（`KUPL_CLOVER_MIXED=1` 子进程），不再误用
`kupl_two_stage`；4³×8 c128 冒烟 PASS（Torch 60 it / KUPL 33 it，解相对差
5.545e-6）。CUDA 的 G40 独立 Clover BiCGStab 同日也已实现多 rank 并在 AC9R
4-rank L8 验证 PASS（full 25 it/1.979e-9 vs mixed 32 c64 it/1.588e-9，解差
6.795e-9，作业 75876799，`logs/v202612160420.txt`）；与 KUPL 一样属于
standalone Clover BiCGStab，绝不是 Legacy-MG `run_mixed()`。

## 反模式

- 不要用 site-major 索引读写 PyQCU 的 fermion/Clover 外部张量。
- 不要把 `applyCloverQcu` 实现为裸 `T`。
- 不要在 `KUPL_NUMA_BIND=1` 时同时让 MPI 或 OpenMP 做 CPU binding。
- 不要用进程当前 cpuset 覆盖显式 `KUPL_OMP_THREADS`；OpenMP runtime 可能已把
  master thread 临时绑定到单核。
- 不要让 MPI 集合调用依赖 rank 的提前返回。
- 不要把 clover 的 `40.24 GB/s·rank` 与 STREAM triad 探针峰值直接比较：clover 有
  cache 复用、探针不命中缓存；也不要跨层相除（见 `pyqcu-benchmark` 带宽四级口径）。
- 不要把旧 `KUPL_PROFILE_DSLASH` 的 halo/wait/boundary 分解当作生产 split-boundary
  路径的分解（旧实现用 `!profile` 跳过该路径）。生产路径就地计时：作业 `2114720`
  rank 0 为 halo `0.007918`、interior `0.018824`、wait `0.022757`、
  boundary `0.008081 s`（28 次），wait 仍占约 40%。
- 不要用单一节点的绝对值跨节点外推：同为 PASSIVE 基线，`cn19650` `0.319600 s` 对
  `cn19699` `0.266416 s`（约 `20%`），硬件/负载/cpuset 未逐项对齐，只能作上界。
- 不要据单次样本宣称 `-ffast-math` 或 block-dslash 加速：cn19699 同 lane 上
  `0.204288 s` 对 `0.207077 s`（约 1.4%）、cn19650 `0.244864 s` 对
  `0.249223 s`（约 1.8%）均在噪声级。
- 不要用 `wrapped_site = site` 处理多 block 的 +z 周期；z-block 累加必须给
  内点/上界 wrap 传目标 lane 偏移；时间 backward gauge 在 backward 远端时
  取 halo。
- 真实 MG（`levels=2`）多 rank 仍必须预置全局 `--coarse-cache`；`kupl_multigrid.py`
  的多 rank 导出仍以 `multi-rank coarse-cache export is not implemented` 拒绝。
  1-rank 构建的 L24 cache 已被 32 rank 复用（`setup_seconds=493.63817879895214`、
  `143,335,424 B`），但 cache 构建仍 `493.6 s`（>30 s 目标）且 L32 因源文件不可读
  没有可复用 cache。早前作业 2112385 的 25 分钟 `dkill` 属旧构建器失败，不是算法
  结论。

## 历史性能与运行时证据

2026-10 至 2026-11 的 cache builder、Clover 6×6、rank scaling、鲲鹏运行时、HMPI 记录见
[`references/kupl-history-2026.md`](kupl-history-2026.md)；与 CUDA 的算法取向
对照与“不可照搬”清单见
[`references/kupl-vs-cuda-algorithms.md`](kupl-vs-cuda-algorithms.md)；节点
频率/拓扑核验记录见 [`docs/kupl_kunpeng_node_survey_20261114.md`](../../../docs/kupl_kunpeng_node_survey_20261114.md)。

## 2026-12-04 stout MPI 复核（当前库）

- `pyqcu/testing/kupl/test_stout_mpi.py` 必须让 `PYQCU_PROCESS_GRID` 与 `--grid` 一致
  （脚本 docstring 已写明）。只给 `--grid` 而库默认分解不同（2 rank `[1,1,1,2]`、
  4 rank `[1,1,2,2]`）会报
  `library process grid ... does not match --grid` 并段错误；这是运行配置，不是
  stout/库缺陷。
- 当前 `cpp/kupl/qcu/build/libqcu.so.0.1.0`，8³×16、dir_ignore=4：
  c64/c128 × 1/2/4 rank 全部 `PASS`；2/4 rank 与 1 rank **逐位一致**
  （`max_abs_vs_np1 = 0.0`）；torch 独立对照 `rel_vs_torch = 9.19e-8`（c64）/
  `1.63e-16`（c128）。证据 `data/tmp/kupl_stout_rerun/*_gridenv.json`。
- 进程写出 JSON 后的 `rc=139` 是 AC9R 的 MPI/UCX teardown 段错误；数值判据看 JSON
  的 `status`，不能只看 srun 退出码。

## 2026-12-04 四方向边界相位（KUPL 端实测）

- 激活：`KUPL_BOUNDARY_PHASE="p_x,p_y,p_z,p_t"`，
  `lattice_geometry.cpp::read_boundary_phase` 解析；`0` = 未设 = 周期，
  非 ±1 抛 `runtime_error`；`set_ptrs[81..84]` 通道已实现但
  `applyInitQcu` 尚未接线（INACTIVE）。
- 正式端口：`kupl/dslash/wilson` 在 `8×8×8×16`、c64、1 rank 下，周期与
  `KUPL_BOUNDARY_PHASE=1,1,1,-1` 均 PASS（`relative_error=0.0`，
  `relative_error_full_wilson=5.99e-08`）。
- 决定性探针（`4×4×4×8`，`OMP_NUM_THREADS=2`）：同进程切换 env 并新建
  runtime，native 周期/反周期输出相对差 `0.3480 / 0.3435`，两相位对 torch
  参考误差 `6.45e-08 ~ 6.60e-08` —— env 确实进入 native，且
  `make_geometry()` 每次事务重建（同进程切换有效）。
- 与 CUDA 的判据一致性：`boundary_phase_trivial()` 的 `!= 1` 与 CUDA
  `hop_signs_trivial()` 的 `< 0` 等价，因为两侧解析器都把值域钳制为 ±1
  （CUDA 额外允许 0 = 未设）。

## 表驱动边界相位（2026-12-04）与「加载了哪个库」的陷阱

### 表驱动语义

相位不再是进程级环境变量，而是 **set_ptrs 表**的一项：

- 表长度 **100 → 101**；槽位 `set_ptrs[100] = kSetPtrsBoundaryPhase`
  （Python 侧 `pyqcu.tools.SET_PTRS_BOUNDARY_PHASE_` / `SET_PTRS_SIZE`）。
- 编码：**四位符号掩码**，bit `d` 置位 ⇔ `p_d = -1`（反周期），方向序 `(x,y,z,t)`。
  `0` = 全周期，所以零表与引入相位前的算子逐位相同。
- 解码器拒绝四方向之外的位（`word & ~0xF`），避免把野指针值当相位。
- 优先级：**表非零 > `KUPL_BOUNDARY_PHASE` 环境变量 > 周期**。环境变量保留为
  兼容回退。
- 四层调用链已打通：`applyInitQcu → register_lattice_set(..., table) →
  make_lattice_set → create_lattice_set<T> → LatticeSet ctor → make_geometry`。

### 两个必须知道的实现细节

1. **`slot_key` 是槽位地址，不是表首地址。**
   `register_lattice_set` 的第一个参数是 `table + index`（注册表键，让多个 set
   共存），而相位词在**表首偏移 100** 处。把槽键当表传进去会读到越界内存，
   而且不会崩——只是相位恒为 0。正确做法是**额外传一个 `table` 参数**。

2. **`pyqcu/kupl/qcu.py` 优先加载 `pyqcu/kupl/libqcu.so`，不是源码树产物。**
   查找顺序是 `PYQCU_KUPL_LIB` → 包内 `pyqcu/kupl/libqcu.so` →
   包内 `build/libqcu.so` → 源码树 `cpp/kupl/qcu/libqcu.so`。
   改完 `cpp/kupl/qcu` 后**必须把新库拷到 `pyqcu/kupl/libqcu.so`**，否则跑的是
   旧库：`make.sh: SUCCESS`、`cpp/kupl/qcu/libqcu.so` 时间戳更新，但 Python 侧
   行为完全不变。本次实测症状是"相位词写进去了、`decode` 也对、但 dslash 输出
   逐位不变"，排查了很久。
   **判据**：`strings pyqcu/kupl/libqcu.so | grep <新符号/新字符串>`，或
   `sha256sum` 对比 `cpp/kupl/qcu/build/libqcu.so.0.1.0`。

### 验证记录

`data/tmp/phase-table/verify_kupl_table.py`（走官方 `kupl_bistabcg.make_params`
的布局）：同一 gauge/源，只改表里的相位词：

| 表相位词 | `geometry.boundary_phase` | `‖Dψ‖` |
|---|---|---|
| `0`（周期） | `{1,1,1,1}` | 315.354 |
| `8`（t 反周期） | `{1,1,1,-1}` | 314.317 |

相对差 **0.351** —— 相位真实改变了算子。

### 硬编码长度的坑

`kupl_bistabcg.py` 与 `benchmark_kupl_lime_mpi.py` 曾把 `SET_PTRS_SIZE = 100`
写死。表扩到 101 后，这些脚本既会把真实表判短，又会在写 `[100]` 时越界。
两处已改为从 `pyqcu.kupl.define._SET_PTRS_SIZE_` 导入。**新增脚本不要写死长度。**

### 两段式混合精度与 NUMA（2026-12-07 实测）

- **NUMA 绑定是性能硬前提**：无调度器/MPI 绑核时设 `KUPL_NUMA_BIND=1`
  （可加 `KUPL_MEMORY_NODE=local`），库会做进程 CPU 亲和 + 每 OpenMP 线程
  绑核 + 内存策略；此时必须清空 `OMP_PROC_BIND/OMP_PLACES/GOMP_CPU_AFFINITY/
  KMP_AFFINITY`（env.sh 在 `KUPL_NUMA_BIND=1` 时自动清，库检测到残留会
  直接报错）。16³×16 实测：5.58 → 2.74（仅绑定）→ 2.55 s（+内存策略），
  **2.04–2.19×**；1/2/4 线程扩展 8.97/4.60/2.72 s（3.30×@4）。
- **两段式（单命令）**：`kupl_two_stage.py --output ... --report ...`
  在同一进程跑 c64 预解 + c128 热启动（自动拆 `--dtype/--atol`，stage1
  报告写 `<report>.stage1.json`）。也可分两步用 `kupl_multigrid.py
  --init-guess PATH`。C++ 的
  `kUseInitialGuess`/`params[57]` 两条路径都已支持，无需改 C++）。
  16³×16/mass 0.05：c64 预解 39 次/2.55 s + c128 热启动 **29 次/2.73 s**
  （冷启动 57 次/4.95 s）。8³×16 的 c64 **levels=2 V-cycle** 预解
  （builder 11.1 s，可用 `--coarse-cache` 复用为 0.2 s）把 c128 从
  38 次降到 26 次。生产 mass −0.277 时 c64 阶段会跑满 max-iter
  （c64 全残差地板 ~2.5e-6），用 `--max-iter 300` 限深即可。
- **levels≥2 的 dtype 校验缺陷（已修）**：`kupl_bistabcg.NumpyTensor`
  原先没有 `dtype` 属性，`applyMultigridBuildNullVectorsQcu` 的
  “blocked null vectors must be complex64 ... got None” 即由此产生；
  已补 `dtype` property。KUPL 的 Legacy MG 现支持两层级 c128/c64
  `--mixed-coarse`（含 c64 cache 共享基路径，多 rank verify0）与
  `PYQCU_MG_FINE64=1` 的 c64 fine 平滑镜像；更深混合层次仍拒绝。

## 4-rank mg2 `--mixed-coarse` Galerkin 缺陷（2026-12-13 修复，12-14 HEAD 复跑确认闭合）

**状态：已闭合**。4.9e-2 是边界相位修复（`PYQCU_MG_BOUNDARY_POS`
位置判定）**之前**的状态；2026-12-13 的回归（75608475 mixed_reg 行
verify 0 / 8.580793e-13）已通过，2026-12-14 在 HEAD `b5813625` 上原样
复跑 `task3-kupl-mixed.sbatch` 的 build/mixed/plain 三行也全部 PASS
（verify_status 0、真残差 8.58e-13，作业 75747463，
`logs/v2026121403.txt` §5）。下面的失败证据链保留为历史，不要当成
未闭合项引用。回归矩阵（作业 75748375）：mg2 `--mixed-coarse` 在
1/2/4 rank 全 PASS（verify 0、真残差 8.5808e-13、wall
0.234/0.113/0.065 s）；`kupl_multigrid.py --levels` 上限 2，mg4 需走
`python -m pyqcu.test --mg-levels N --cache-dir ... --coarse-cache-level ...`
的 transition 链（`mg_transition` 探测父级 33-张量 stencil），归
H3/H4 层级链回归。

**现象（修复前）**：8³×16 c128、`--mixed-coarse`、4 rank、`--mg-grid 2` 的 verify 报
Galerkin ≈ **4.9e-2**（solve 本身收敛、真残差 8.6e-13）；1 rank 与 mg4
（生产配置）均 PASS。缺陷与分维无关（z+t `1,1,2,2` 与 t-only `1,1,1,4`
相同），且对窗口回绕/ghost 收紧/push 槽位三项修复**逐位不变**。

**已排除（2026-12-14 实测）**：
- **粗 halo 交换**：`KUPL_COARSE_HALO_DUMP=<path>`（`exchange_coarse_halo`
  Waitall 后、每进程首调一次）导出全部 **32 个分布式方向（含 24 对角）**
  的 send/recv 面；`pyqcu/testing/kupl/compare_coarse_halo.py` 做全 rank 对
  的 send(d)↔recv(d^1) 比较——**所有方向 maxabs=0.000e+00**，对端映射
  （r0↔r2 z、r0↔r1 t、r0↔r3 z+t）与 grid 完全一致。
- **pack↔read 消费**：`pack_coarse_direction` 的 HALO_PACK 打印与
  `neighbor_view` 的 HALO_READ 打印值逐项吻合（(1,0) 是两 rank 在 t=0
  角点的同一输入值，非错位）。

**剩余候选（2026-12-14 晚更新）**：现成合成 A/B 已在 4 rank 跑通
（`logs/v2026121403.txt`，作业 75746926/75746972）：
`--stage coarse` 三档 `coarse=0`、`coarse_wide≤1.79e-07`；
`--stage null` 三档 `null_galerkin=0`、`null_gram=5.96e-07`。
即 **coarse 窄/宽算术、局部 stencil 的 Galerkin 恒等、null Gram/确定性
在 4 rank 下都精确**。随后的整链复跑（本节开头，75747463）确认真实
MG 的 `--mixed-coarse` 路径同样 PASS——4.9e-2 是修复前历史，本节
不再有未闭合候选。
注意源码里有**两套 combination 编号**（各自自洽）：交换方向用
`coarse_shift_component`/`halo_direction` 的 0=(+,+) 1=(-,-)
2=(+,-) 3=(-,+)；张量系数用 `diagonal_shift` 的 0=(+,+) 1=(+,-)
2=(-,+) 3=(-,-)（与 CUDA demux 一致）。改动任何一侧前先确认属于哪套。

**运行器（已解决，勿再写 C++ harness 复刻原语）**：
`cpp/kupl/qcu/tests/test_multigrid.py --stage coarse|null` 在
`srun --mpi=pmix -n N` + `env.sh`（`OMPI_MCA_mca_base_component_path`）
下 1/2/4 rank 全部 PASS；旧「裸 python 打印前段错误」是 conda
`mpirun` + HPC-X MCA 组件混用，不是脚本问题。PASS 打印后进程在 MPI
finalize/解释器退出阶段仍会 SIGSEGV（exit 139，三档均如此），作业里
加 `|| echo "rank=$n exit=$?"` 继续；结果在打印前已算完。
`--stage null` 的 `short_time_stencil` 在 1 rank 报 9.27e+01、2/4 rank
报 0，未参与判据，含义待查。
**已闭合（2026-12-14 晚）**：真实 MG 的 `--mixed-coarse` 路径已随
整链复跑确认 PASS（`logs/v2026121403.txt` §5/§6，mg2 1/2/4 rank 全
PASS；mg4 超出 `kupl_multigrid.py --levels≤2`，归 transition 链）。

**诊断开关**（均为 env，默认关闭，用于上一轮定位）：
`KUPL_MG_STENCIL_FORCE_DISTRIBUTED=1`（1 rank 走分布式）、
`KUPL_MG_SKIP_GALERKIN=1`、`KUPL_MG_STENCIL_DUMP[_CENTER|_HOP]`、
`KUPL_DSLASH_DEBUG_SITE=1`。注意 dump 的串行/分布式两侧读值在早前会话
出现过自相矛盾（14:5x 记录），据此下结论前必须带阶段标记（build=1/0）
重新建立基线。

### 多节点（2026-12-14，已闭环）

- **跨节点 solve 曾 iterations=0（残差 4.94e-1）**：根因是环境里
  HPC-X Open MPI 4.1 的 `OPAL_PREFIX`/`OMPI_MCA_pml` 污染 conda
  Open MPI 5.0.11，使 `MPI_Allreduce` 返回 `MPI_ERR_OTHER`；不是
  solver/halo/SHM（`KUPL_SHM_HALO=0` 同样失败）。修复与完整二分见
  `logs/v2026121414.txt` 与 `pyqcu-env-ac9r` 硬约束 10。**2026-12-15
  补**：归一化 unset 后必须显式导出 `OMPI_MCA_pml=ob1`、
  `OMPI_MCA_btl=self,sm,tcp`（仅 unset 的裸默认会让 4-rank CUDA MG
  L32 FGMRES 1 iter/NaN）；2 节点 Allreduce/Dup 探针与单节点 CUDA MG
  L32 已 PASS（`logs/v202612151817.txt`）。
- **复验矩阵（正式 runner，L8 8³×16 点源）**：2 节点 × 2 rank
  （grid 2 1 1 1）、2 节点 × 4 rank（2 2 1 1）、1 节点 × 2/4 rank
  全 **PASS、36 it、2.15–2.24e-07**；L16 8 rank（2 2 2 1）2 节点
  **31 it / 0.629 s**、`iterations_all_ranks` 全 31；fine Wilson
  5.947 ms（单节点历史 6.4397 ms）。
- **启动方式**：作业 `--nodes=2 --ntasks=N --cpus-per-task=4
  --gres=dcu:1`。**CPU 步骤** `srun --gres=none --mpi=pmix -n N`；
  **DCU/DCU 对照步骤必须 `srun --gres=dcu:1`**（每 task 恰好一张
  设备）：`--gres=none` 会隔离步内设备 cgroup，`torch.cuda.is_available()`
  为 False；省略 gres 则把作业全部设备暴露给每个 task（CVD=0,1，
  破坏一进程一设备）。步骤 `--gres=dcu:4` 在 8-task 步骤上会被拒
  （超出单节点配额），`dcu:1` 在 2-task 步骤实测可用。1 节点步骤要
  单独 `--cpus-per-task`，否则 4×4 CPU 会超出单节点 8 CPU 配额
  （`More processors requested than permitted`）。
- **调试打印（全部 env 门控）**：`KUPL_DEBUG_SOLVE=1` 打开
  `COMM_DEBUG`（建几何时的探针 Allreduce + MPI 版本）、
  `INPUT_DEBUG`（ABI 入口指针/奇偶本地范数）、`STAGE_DEBUG`
  （bistabcg 填充前后/裸 dslash）、`SOLVE_DEBUG`（初残差/停机）；
  Python 侧同时打印 `PYQCU::KUPL::PY_INPUT_DEBUG`。
- **集合通信失败不再静默**：`global_norm2` 检查 `MPI_Allreduce`
  返回码，失败打印 `PYQCU::KUPL::MPI_ERROR`（rank/rc/错误串/
  local/comm）。任何新 collective 也应按此 fail-closed。

### 构建杠杆：`KUPL_ENABLE_NATIVE=ON`（已测，已回退）

- **结论：不要在生产构建默认开启。** L8 单 rank 的收益
  （builder −7.94%、solve −24.6%，`logs/v2026121417.txt`）不泛化到
  分布式大格：回退投影后 L16 8-rank A/B（作业 75798566）为
  builder 204.8→282.1 s、stencil 183.8→213.4 s（**+38%**）。
- AC9R 规范构建恢复 `KUPL_ENABLE_NATIVE=OFF`（通用指令集）。native
  仅保留为已测候选；若再引入，必须以 **L16/L24 8-rank** 为门，并
  注明构建类型与库 SHA256。
- 报告规范：AC9R 的 KUPL 数字必须注明构建是否 native，并与库
  SHA256、CPU 型号一起引用；不得把 native 收益外推到通用构建。

### stencil coefficient projection 的 E 折叠（已回退，负结果）

- 曾把投影改成 `(slot, component)` 外扫、E 个 out 内层独立累加
  （`720e6734`），L8 单 rank 显示 −5.31%；但 **L16 8-rank、dof 12 20
  三库二分显示 +49%**（builder 211.3→315.4 s，stencil
  183.7→271.9 s），投影+native 更差（374.1 s）。新内层对 `out` 的
  跨步 projector 访问在分布式大粗层上损失大于节省的 `schur` 重载。
- 已回退（`df3ff023`）。**教训：此类投影/内层重排的判据床必须是
  L16 8-rank（或更大）分布式构建，L8 单 rank 会给出反号结论。**

## R_hw 判据工具（2026-12-14，H0）

`pyqcu/testing/kupl/bench_hw_ratio.py`：DCU/CPU 两端跑**同一 ABI**
（多 rank 中间量对照：`--gauge-input <prefix>_rank{rank}.npz` +
`compare --ranks N`；L8 2/4 rank Wilson/Clover/Schur 全 PASS，
c64 2.9e-7–4.2e-7、c128 1e-16–6e-16，`logs/v202612150438.txt`；
coarse-wide 固定输入 DCU 复跑 c64 PASS/1.74e-6，用 `--dump-minimal`
避免 4.7 GB dump，`logs/v202612150447.txt`；E3 解向量门：L8 匹配配置
KUPL 7it/3.85e-7 vs CUDA 8it/5.47e-6，解相对差 5.27e-6，门阈值
1e-4，`logs/v202612150450.txt`）
（`applyWilsonDslashQcu`，单宇称目标、原点 spin/color 全填点源、
parity-compact gauge），`measure` 落硬件/库 SHA256/逐 rank 样本，
`judge` 计算 `R_hw=(DCU FLOP/s)/(CPU 全核 FLOP/s)` 并按
`kupl_wall ≤ cuda_wall × R_hw` 判定 wall 行（`--ratio bytes` 可换带宽）。

- L32（16³×32）c64 实测：1 DCU 551.44 GF/s（0.274 ms/call）vs
  8 rank×4 线程 CPU 23.45 GF/s（6.44 ms/call）→ **R_hw=23.52**；
  4 DCU 237.34 GF/s → **R_hw=10.12**。**wall 行必须取同 rank 数的
  比值**：4 rank 的 local 面小，0.56 ms/call 是 halo 往返，不是
  kernel 退化。
- 运行模板：CPU 侧 8 task×4 CPU（32 核）；DCU 侧 `--gres=dcu:4`、
  8 task×4 CPU（xahdtest 按 8 核/卡切片）、`srun --mpi=pmix -n N`、
  DCU 端必须 `~/quda-build/venv-torch/bin/python`（base PyPI CUDA
  torch 会在 `cudaGetDeviceCount` 段错误）；conda `mpirun` 在 batch
  内报 `prterun-exec-failed`。完整记录 `logs/v2026121402.txt`。
- 判据 JSON 的 `per_rank` 给出逐 rank 设备号与中位时间；引用前核对
  `device_index=cuda:0..3` 与 rank 散布，否则会把绑核/halo 误读成
  硬件比。

### 相位行（2026-12-14，H2）

- `--kernel schur`（`applyWilsonBistabCgDslashQcu`）：plan 1、target
  parity 1、同宇称 in/out、`csw=0`、点源 `[1,0,0,0]`；plan 0 下会
  MPI_ABORT（`logs/v2026121404.txt` §5）。L32 c64 1/4 DCU **FAIL**
  −3.52%/−2.73%，c128 1/4 DCU **PASS** +10.65%/+9.59%（R_hw 用
  Wilson 参考；`logs/v2026121405.txt`）。差额来源：KUPL Schur 是两次
  `bare_dslash` 扫描，DCU 融合入口在 c64 相对更省、c128 相对更贵。
  复跑漂移 ≤1.25%，两端判定都不是噪声。
- `--kernel clover` 行同样必须用 `--hw-cpu/--hw-dcu` 指定 Wilson 参考；
  `--cpu/--dcu` 只是被测相位，拿相位记录自己给自己算 R_hw 会得到
  错误比值（clover 曾得 0.39）。
- 合约测试 `test_dslash_block_mpi.py` 依赖 `test_new_abi.params_for` 的
  101 槽 `set_ptrs`（槽 100 = 边界相位掩码）；100 槽数组会让
  `make_geometry` 越界读并在 2/4 rank MPI_ABORT（"bits outside the
  four directions"），1 rank 可能碰巧通过。该尺寸已修为 101。
- `--kernel coarse-wide`（`applyMultigridCoarseDslashWideQcu`）：原始 MG
  合约 `params[_MG_LEVEL1_E_]=E`、`params[20:24]`=coarse local、
  `_SET_PLAN0_`，张量形状 sitting[E,E,...]、hop_nn[2,4,E,E,...]、
  hop_diag[2,2,6,E,E,...]（`--coarse-lattice 8 8 8 16 --coarse-e 48`
  对应 L32/2× 粗化、12×4 null vectors）。L32 粗层四行
  （`logs/v2026121406.txt`）：自适应 tile 优化前 c64 1/4 DCU PASS
  +43.6% / FAIL −36.7%，c128 PASS +65.5% / +16.6%；c64-4dcu 的 FAIL
  是**参考伪影**（同 kernel 相对速度 13.33×/13.84×，判定差全来自
  halo 主导的 4 卡 Wilson 比值）。优化后（`logs/v2026121407.txt`）：
  c64 143.9→84.8 ms（1.70×）、c128 133.1→102.3 ms（1.30×），四行
  全部 PASS（+66.8%/+19.4%/+73.5%/+35.9%）。
- wide 内核的 tile 不是常量：`apply_multigrid_coarse_dslash_wide` 取
  `tile=min(512, ceil(volume/threads))`（每线程至少 1 block）。固定
  512 在小粗层（volume/rank=1024）只给 4 线程 2 个 block，实测 c64
  慢 1.70×、c128 慢 1.30×；每线程 2 块的中间档还会让 c128 回退 16%。
- `test_legacy_mg.py` 的 verify 断言语义：库端
  `clover_multigrid_verify` 对 `kMgNumLevel<2` 返回 2（“nothing to
  verify ... not a pass”，自 `87fb9507`）；测试必须用
  `expected_verify = 2 if levels < 2 else 0`，不能一律要求 0。4 rank
  运行需 `KUPL_LEGACY_TEST_GRID="2 1 1 2"`（默认 `(size,1,1,1)` 的
  x 分域无法整除 coarse_dims x=2，是既有测试配置缺陷）。
- `--kernel solve-wilson`（`applyWilsonBistabCgQcu`，plan 1、冷启动、
  `params[57]=0`）：一次完整 BiStabCG 求解的墙钟包含每迭代 dslash、
  halo 与全局归约，用作 halo/归约相位的生产形态行。L32 四行全 PASS
  （`logs/v2026121408.txt`：c64 +40.7%/+55.0%，c128 +36.7%/+49.2%）。
  **注意**：CUDA 的 Wilson 求解路径不更新 `last_iterations`，
  `getCloverBistabCgIterationsQcu` 在 DCU 侧返回 0；KUPL 返回真实
  迭代数（c64 31、c128 35，逐 rank 一致）。迭代数一致性在 CUDA 补
  该字段前不可观测。

## setup / cache 构建（H3，2026-12-14）

**格点命名**（全任务书统一）：L8=8³×16、L16=16³×32（R_hw/H2 用）、
**L24=24³×64（生产迭代床）**、**L32=32³×64（近生产收口）**。
开发顺序（用户 2026-12-14）：先在 L24 快速迭代，再用 L32 收口。

- 生产配置：`data/l24-prod/gauge_L24x64_stout1_rho0.125_c128.h5`
  （或 `data/l32-prod/` 同名 L32），mass -0.277、csw 1.160920226、
  t-boundary -1、levels 2、mg-grid 4×4×4×4、nv-iters 3、
  c128 dof `[12,20]`（L24 亦用 E24 变体）。
- **CUDA 生产 setup 实测**（既有资产，作 H3 目标）：
  L24（dof 12 20）86.6/121.1/175.4 s（`data/mgsetup24/cache_*.json`），
  L24 E24 **269.0 s**（`data/l24-prod/..._E24...json`）；
  **L32 137.5 s**（c128 E20 mg4，分布式）、L32 c64 E20 mg2 507.8 s。
  KUPL 历史 L24 build **493.6 s**（143 MB cache）——差距约 1.8–5.7×。
- L8 微基线：builder 6.19/5.93/5.85 s（1/2/4 rank），stencil 占
  ~90%，几乎不随 rank 扩展；null 向量按列串行。数据
  `data/mgsetup-test/h1m_mg2mixed_r*_build.json`。
- **builder 预算解耦（2026-12-14 已实现）**：内层
  `solve_compact_bistabcg` 的迭代上限原取 `params[13]`
  （`--max-iter`），小上限会让 L16/L24 的 null 向量逆迭代自检失败
  （"non-finite or out-of-tolerance true residual"）。新增
  **`KUPL_MG_NV_MAX_ITER`** 环境变量与 `solve_compact_bistabcg`
  的 `max_iter_override` 参数；未设置时行为与原来逐位一致。
  **该变量必须各 rank 一致**（它改变内层求解的 MPI 归约次数）：
  实现先本地解析、再 MIN/MAX allreduce，非法或取值不一致时所有 rank
  统一抛错；同时校验 ERANGE/`INT_MAX`，不做 `static_cast<int>` 截断。
  2-rank 探针（作业 75756829）验证不一致值会双端报错且不挂起。
- **多 rank 分布式 stencil 构建（2026-12-15 D1 已闭合，
  `logs/v202612150310.txt`）**：修复 `stencil_exchange_halo` 发送/接收
  区间、even-window 分布式塌缩（ghost 2 / `window_max` 缓冲）、push
  消费 `spec.slot` 读取与 33 槽对角 +8 命名空间、双轴分布式
  “一轴跨界一轴同 rank” mailbox 坐标（跨界保留 producer ghost，否则
  写 `mc`）。1-rank 参考对照覆盖 grid 1,2,1,1/2,2,1,1/1,2,4,1/
  2,1,1,1/2,2,2,1/4,1,2,1（四类资产 worst rel ≤5.94e-7），多 rank
  Galerkin r2/r4/r8 rc=0；`pyqcu.test --native mg` 多 rank 1/2/4/8 rank
  全 PASS（真残差 2.49–2.85e-7，`pyqcu/test/native.py` 已解锁多 rank
  本地 shapes；multi-rank auto 跳过单文件 cache）。**D2 时间维分区已闭合
  （2026-12-15，`logs/v202612151532.txt`）**：`dslash_at`/`dslash_core` 的
  压缩时间 hop 改为保留原始坐标 `stencil_floor_half(full_t ± 1)`，越界
  `-1`/`Tf` 落到时间 ghost 槽（`grid_t==1` 仍按 `Tf` 回卷等价）；5 种含
  `grid_t>1` grid 资产对照 worst rel ≤5.60e-7，Galerkin r2/r4 rc=0，
  native MG t-grid 三行真残差 2.49–2.84e-7 PASS，CTest t_only_2rank 等
  9/9 PASS。
- **A4b 粗层实验开关移植（2026-12-15，`logs/v202612151557.txt`）**：
  `PYQCU_MG_WARM_COARSE`（two-level 非 mixed V-cycle 热启动）、
  `PYQCU_MG_COARSE_JACOBI`（粗 sit E×E 块求逆 + 左预条件粗 BiCGStab）、
  `PYQCU_MG_COARSE_WARM`（mixed c64 粗解热启动）逐项对齐 CUDA，默认全关；
  L8 4 rank default/warm/jacobi/both 四臂 PASS（真残差 2.478e-7 量级），
  mixed 单 rank `--coarse-max-iter 1`、atol 1e-12 两外层 warm 2.93177e-15
  vs cold 2.93190e-15 PASS；默认冷启动不变；CTest 7/7、docs/skills 同步。
- **L24 生产 MG 加速比达标（2026-12-15，`logs/v202612150426.txt`）**：
  同配置（c128 外层 + mixed c64 cache + fine64、nv3、pre0/post6/
  ctol1e9、atol5e-10、grid 2 2 2 1、8 rank×4 线程）KUPL
  **speedup 5.813×（median，三次 23.845/23.315/23.149 s，49 外层，
  真残差 3.968–3.969e-10 PASS）≥ CUDA 5.68×**；同库 BiCGStab 新基线
  135.534 s（938 it）。关键优化：`KUPL_BLOCK_DSLASH_MIN_HALF_SITES`
  默认 65536→32768（L24 local half 55296 走 block/lane，−12.8%）；
  prolong/restrict blocked 布局（4.5→0.75 / 1.3→0.74 s）；mixed c64
  restrict/prolong（对齐 CUDA mixed_restrict_typed<float,double>，
  再降约 0.6 s）；wide coarse matvec 按 E_out 对齐整切片流式
  （coarse_solve 2.86→2.3 s）；FGMRES dot_many/axpy 融合；fine64
  pre0 跳过零 dslash、setup 仅建 target clover + other inverse
  （0.6→0.115 s，Clover 数组直接由 c128 cast 到 c64，rounding 级差）。
  `PYQCU_KUPL_MG_PROFILE=1` 新增 `MG_PROFILE_FINE64` /
  `MG_PROFILE_FINE64_DSLASH` / `MG_SETUP_PROFILE` 诊断行。
- 结构要点：null 向量**按列串行**（每列 nv_iters 次 Schur 逆迭代 +
  两遍 Gram-Schmidt）；stencil 已按粗块 OpenMP 并行，但每 rank 只建
  自有块，块数减少不降墙钟 → 每块固定成本主导。
- 优化路径：null 向量列批处理（对齐 CUDA `give_null_vecs_mt`）、
  tagged/增量 stencil。验收：L24 build 进入 CUDA 同量级
  （86.6–269 s），L32 收口（对照 137.5 s c128）。
- **L24 实测（2026-12-14）**：生产配方（nv3/1e-2）8 rank×4 线程
  构建 27 min 未完成；`KUPL_MG_DEBUG=1` 显示每列 3 趟 ~520 次内层
  BiCGStab 迭代（median 205），如 `logs/v2026121411.txt` 所示。
  **快速配方 `--nv-iters 2 --nv-tol 0.05` 已跑通**：null ~5.5 min
  （每列 2 趟、median 32 次，约 5× 加速），完整分层缓存 PASS、
  `setup_seconds=959.55 s`（16.0 min，985 MB ranked cache）；
  stencil+Galerkin+export 现为最大阶段（~10.5 min）。**质量门已
  PASS**：复用快速缓存的完整求解收敛到独立真残差 7.61e-7（atol
  1e-6，55.2 s）。
- **L32 近生产（2026-12-14）**：32³×64、c64、dof 12 20、
  mg 4×4×4×4、nv2/5e-2 → 缓存 PASS、setup **2657.2 s**（44.3 min，
  `.d/` 2.3 GB）；求解 PASS、真残差 7.394e-7、168.1 s。null ≈15 min、
  stencil+Galerkin+export ≈29 min（主成本）。L24→L32 标度 2.77×
  （体积比 2.37×）。CUDA 对照：L32 c64 mg2 507.8 s（5.2×）、
  c128 mg4 137.5 s（19.3×）。
- **stencil 分节（L24 剖析）**：step1 dslash+inverse ~57%、step2
  dslash ~32%、`even_window_clear` ~10.7%（纯清零，可直接消除）、
  project/write 合计 <1%。优化顺序：窗口清零 → inverse 应用
  向量化/列批处理 → tagged/增量探针。
- **L8 快速迭代床（用户 2026-12-14 指定）**：L24 构建压力过大，
  快速迭代统一用 L8（8³×16），每次同作业跑 CUDA-QCU 实时对照；
  L24/L32 只作生产实测。L8 生产配置：构建 4.72 s、求解 1.27e-7；
  对照用良态质量 0.05 的 solve A/B（KUPL 36 it/0.296 s vs CUDA
  48 it/0.022 s，13.5× < R_hw 23.52）。mass -0.277 的 plain
  BiStabCG 在 CUDA 侧近临界停滞，不作对照点。见
  `logs/v2026121413.txt`。
- **热路径 getenv 审计**：`compute_dslash_site` 与 wide 粗算子的
  `neighbor_view`/pack 曾在每站点调用 `std::getenv`；改为函数内
  `static const bool` 后 L8 构建 −12.1%、求解 −7.3%，coarse c64
  −2.7%、c128 −8.7%，数值不变。新代码的热路径禁止每站点
  `getenv`/重复解析。
- **AC9R NUMA 口径**（同日志）：节点 32 核 = 4 NUMA×8，调度器
  4-CPU cpuset 天然 NUMA 对齐；最优绑定
  `srun --distribution=block:block --cpu-bind=cores --mem-bind=local`
  （每 rank 4 核单 NUMA、membind 本地；2×2×2 网格 z 邻居同 node）。
  并发 srun step 共享 CPU；并发时不要设 `OMP_PROC_BIND`（会触发
  KUPL 的亲和检查），并加 `KUPL_ALLOW_OVERSUBSCRIBE=1`。

- **C1 serial stencil builder step2 优化（2026-12-15，`logs/v202612152026.txt`）**：
  rank 本地 patch 导出路径（`build_local_stencil_serial`）的 step2 中
  非中心粗邻居块 probe source 恒零，跳过其 12×12 Clover onsite 乘，
  仅保留 `-kappa^2 D(even)`。L16 8-rank real gauge（c64/dof 12 20/
  mg4/grid 2 2 2 1）stencil **212.958 → 112.431 s（−47.2%）**、builder
  236.894 → 178.370 s；`--reuse-lonv` 固定 basis 后 8 rank 资产逐位
  相同（maxabs 0.0）、Galerkin 1.364975e-6、solve PASS 且层级迭代
  4/56 不变。L8 8-rank stencil 5.612 → 2.823 s；L8 单 rank
  2.443 → 1.496 s。固件库 `cpp/kupl/qcu/build-native/libqcu.so`
  sha256 `049f8a7b…`。
- **C1 续作：支撑窗口裁剪 + even 壳层清零（2026-12-15，`logs/v202612152044.txt`）**：
  step2 裁剪到中心块 ±2 细站点 `[base-2, base+block+2)`、投影复用同一
  窗口、even 清零缩到 `[base-3, base+block+3)`（`coarse<3`/奇数 fine
  回退完整块）。L16 8-rank real gauge 同库 base 109.711→48.090 s
  （−56.2%）、builder 141.200→64.191 s，`--reuse-lonv` 固定 basis 后
  8 rank `lonv/hnn/hdg/sit` 逐位相同；相对原始 HEAD 212.958 s
  **4.43×**。clean MPI conda 重编库 sha256 `84647ef8…`，CTest 子集
  7/7 PASS；L24 reuse-lonv 验证（`logs/v202612152057.txt`）stencil
  848.192→285.601 s（2.97×）、solve PASS、真残差 7.002e-7，资产对
  旧库缓存 max_rel ≤5.3e-7（c64 舍入级）；L24/L32 完整 setup 复测
  仍归 C2 未闭合。
- **F5 L32 多节点生产行（2026-12-15 21:56，`logs/v202612152156.txt`）**：
  自建 L32 c64 nv3 KUPL cache（setup 4100.896 s = null 2373.125 +
  stencil 1698.842，Galerkin 1.3309e-6），2 节点/8 task×4 CPU、
  grid 2 2 2 1、c128+mixed c64+fine64、atol 5e-10、pre0/post6/ctol1e9、
  随机源 seed42 两样本 **PASS** 3.132959/3.133020e-10、58 it、
  105.900/103.085 s、verify_status=0（作业 75864661）。source_eig 因
  奇数 RHS 范数/全源范数=1.266 使停机目标偏松，残留 5.68–6.25e-10
  FAIL；随机源 ratio=0.807 稳定通过。
- **C1 续作 L32 验证（2026-12-15 22:33，`logs/v202612152233.txt`）**：
  L32 reuse-lonv 裁剪导出 cache PASS，stencil **1698.842→542.154 s
  （3.13×）**、Galerkin 1.330929e-6 一致，8 rank `lonv/hnn/hdg/sit`
  与基线缓存**逐位相同**（作业 75865397，1 节点/8×4，Elapsed 12:09）；
  沿用同 null 的 L32 nv3 setup 估算 2935.4 s（null 占 ~81%），C2 仍开放。
- **A2b/B3b L24 多级 A/B 闭合（2026-12-15 23:26，`logs/v202612152326.txt`）**：
  新建 L24 c64 E16 mg2 KUPL L1 cache（setup **576.74 s** = null 373.961 +
  stencil 199.400，Galerkin 6.536e-7；作业 75865959，Elapsed 10:43）。
  从新 L1 重建 transition-2（Galerkin 1.147e-5、Gram 1.550e-6、33
  offsets；历史 L24L2 canonical `3966…` 与新 L1 `b6f13…` 错配会
  verify galerkin 0.118 并触发 FGMRES 门控，必须重建）。8 rank×4 线程、
  levels=3/dof12 16 8/mg-grid2/pre0/post6/ctol1e9、t-boundary −1 折叠
  gauge 下：V(atol1e-6) PASS 75 it/7.689e-7/39.07 s；atol5e-7 下
  V 81 it/42.07 s、W 74 it/44.23 s、F 74 it/43.56 s（W/F 三级等价，
  外层 −8.6% 但粗层工作 1184 vs 648、wall +3.5–5.1%，保留 V）；
  K-cycle iter18 门控停用（mean 0.93697）与 BiCGStabL(2)（120 it
  residual 183.344/target 3.7175e-3；max500 未达）均为负结果。
  native runner 非周期边界参考/transition2 identity/dir layout 的夹具
  边界已在日志 §1 记录。
- **C2 最终库 L24/L32 fast2 全量 setup（2026-12-16 00:03，
  `logs/v202612160003.txt`，00:33 订正）**：clean native `84647ef8…`、
  nv2/tol0.05、c64/dof12 20/mg4、8 rank×4 下，旧 halo2 的 manifest
  `setup_seconds`：L24 **558.670 s**（timings 458.573 s，差 100.097 s
  慢 rank barrier；1.72× vs 959.5，Galerkin 1.3223e-6）、L32
  **1259.350 s**（timings 1253.481 s，差 5.869 s；2.11× vs 2657.2，
  Galerkin 1.3248e-6），两 cache PASS。**halo1 裁剪优化**
  （`_patch_axis` 空间 halo 2→1 block；`logs/v202612160045.txt`）：
  L24 stencil 285.601→105.833 s（2.70×，patch24³→20³）、L32
  618.353→300.664 s（2.06×，patch32³→24³），同库同 lonv 8 rank 资产
  逐位相同；halo1 全量 setup manifest `setup_seconds`：L24 **248.051 s**
  （null 141.140+stencil 102.818+其他3.166；3.87× vs 959.5，
  Galerkin 1.340e-6）、L32 **882.204 s**（null 616.943+stencil 255.766+
  其他9.345；3.01× vs 2657.2，Galerkin 1.328e-6），两 cache PASS。
  R_hw 界：L24 ≤679.81 s（c128 4-DCU）/≤2722.28 s（c64），L32
  ≤1079.375 s（c128 4-DCU）/≤5138.94 s（c64 mg2），均通过；
  **C2 已闭合**（未完成项 4→3：A6b、F1、F6）；L32 null 616.943 s（70%）
  仍占主，绝对墙钟仍为 CUDA setup 的 2.87–0.92× / 6.42–1.74×。

- **A6b 闭合（2026-12-16 02:45，`logs/v202612160245.txt`）**：KUPL C++
  null-vector builder 默认改为 CUDA 对齐 block-subspace rounds
  （`block-subspace/1`：随机 E 列 → 每轮逐列 `solve_compact_bistabcg`
  解 `S x=v` → 每 coarse block 两遍 MGS CGS2，共 `nv_iters` 轮；最终
  wrapper CGS2 flat→blocked；`nv_iters=0` 随机列直接 CGS2）；
  `KUPL_NV_BUILDER=block`（未设默认）/`inverse`（旧逐列 inverse
  iteration，`inverse-iteration/2`）/`legacy`（`legacy-residual/1`）；
  C++ `nv_builder_code_global()` 要求各 rank 一致，Python
  `cache.py`/`_legacy_mg_cache.py` 同步三 revision 与解析集合；
  transition-2+ Python probe 显式 `TRANSITION_NULL_VECTOR_BUILDER=
  inverse-iteration/2`。最终库 `c8a76ba2…`（native），halo1 裁剪下
  L24/L32 block nv3 生产 cache PASS：manifest `setup_seconds`
  **485.921 / 2177.036 s**（timings 合计 483.677 / 1953.160，
  L32 差 223.876 s 为慢 rank barrier；null 377.527 / 1760.779 +
  stencil 102.817 / 184.244；Galerkin 1.3339e-6 / 1.3309e-6）。
  生产行（2 节点/8 task×4 CPU，c128+mixed c64+fine64，pre0/post6/
  ctol1e9，atol5e-10，随机源 seed42）PASS：L24 54 it/27.605、27.363 s
  （3.8201e-10/3.8201e-10），L32 61 it/104.005、101.883 s
  （3.8589e-10/3.8584e-10），verify 0；旧 inverse cache L24 行
  49 it/24.937 s、F5 L32 inverse 58 it/105.900、103.085 s。同最终库
  L24 inverse nv3 重建（作业 75874251，Elapsed 00:10:19）：setup
  **579.463 s**（null 471.032 + stencil 101.030 + 其他 3.472，
  Galerkin 1.3382e-6），block setup 快 93.54 s（1.19×）/null 1.25×。
  RNG 对齐实验：初始列改 CUDA 风格 uniform 后 L24 cache setup
  488.662 s、生产 53 it/26.846 s（PASS），仅 −1 it/未恢复 inverse，
  已回退 normal RNG（native 库恢复 c8a76ba2…），取消 L32 uniform
  重建作业 75874045 并删除 1.17 GB 临时数据。测试：CTest
  mg_arithmetic/pure_kupl_contract/abi_surface/python_failure_modes
  4/4 + legacy_mg_1rank/2rank/t_only PASS（4rank 因登录节点 PRRTE
  slot=2 环境限制未跑）；pytest guards/cache_reuse 49 passed,
  2 skipped, 1 deselected；`pyqcu.test --quick` 30/30 PASS 182.45 s
  （作业 75874615，Elapsed 00:03:08）；A6b 闭合，未完成项 3→2
  （F1、F6）。

## NSLS 0.1.35 新版生产实测（2026-12-17，C 级时点）

- NSLS 同步 0.1.35（HEAD 14b1914d）后登录节点重建：库 sha256
  `47a38c4d…`，41 导出符号；16 rank×18 线程 HBM preferred + hugepage 实测：
  - L24 c128 BiCGStab：1055 it / 109.8 s / 9.04e-11 PASS（平滑 HDF5 + eigen 源；
    共享节点 cn12042 单步 0.104 s/it，与旧 0.039 s/it 的差异待同节点 A/B）；
  - L32 c128 BiCGStab：1420 it / 157.5 s / 1.17e-10 PASS（cn12043）；
  - L48 c128 BiCGStab：29 it / 87.8 s / 4.28e-10 PASS（atol 1e-8，旧 canonical
    HDF5 全量读使 Elapsed 12:26；cn12040）；
  - L64 c128 BiCGStab：32 it / 51.11 s / 5.42e-11 PASS（grid 2 2 2 2，raw LIME
    + source-random，cn12041，3:26；相对旧 NSLS 68.91 s −25.8%）；
  - L24 c128 Legacy-MG（grid 2 2 2 2 / mg-grid 4 4 4 4 / mixed-coarse + fine64）：
    19:51 后 **FAIL** `KUPL C++ stencil Galerkin error 9.684e-02 worst=(1,2,2,1)`，
    报错在 `export_ranked_coarse_cache` 重建 patch assets；待后续排查，MG 子项
    按止损规则暂停。详见 `logs/nsls-v20261217.txt` 与
    `docs/kupl_kunpeng_guide.md` §12。

### NSLS 0.1.35 首轮配置纠错（2026-12-17）

首轮 5 项结果因误用 `KUPL_MEMORY_POLICY=preferred`/`KUPL_REQUIRE_MEMORY_BIND=0`、
共享分配未用 `-x job`、L64 落在 `HUGE_PAGES=0` 的 cn12041、驱动缺少
`prebind_kupl_inputs` 输入预绑定、以及用平滑 HDF5 + eigen 源而非参考 raw LIME
+ point 源，全部作废且撤回“50× 止损/528×”等结论。已在 `kupl_bistabcg.py`
补输入预绑定与 `KUPL_VERBOSE=1` 开关；正确配置重测记录见当前任务书
`logs/nsls-v20261217.txt` §6。教训：NSLS 上异常慢先查 HBM/独占/大页/预绑定/
输入是否对齐，而不是解释为硬件差异。

### 2026-12-17 NSLS 修正后重测（raw LIME + point + 严格 HBM）

- 驱动修复：`kupl_bistabcg.py` 增加 `KUPL_NUMA_BIND` 下的 `prebind_kupl_inputs`
  调用（必须在加载输入前、传 rank-local lattice）与 `KUPL_VERBOSE=1` 开关；
  `benchmark_kupl_lime_mpi.py` 同处全局 lattice 传参错误一并修为 `local`。
- 修正配置：LIME raw + point `[0,0,0,0]`，mass=-0.2770，csw=1.160920226，
  c128 atol=1e-8，`KUPL_CLOVER_MIXED=1`、`bind`+`REQUIRE_MEMORY_BIND=1`、
  `KUPL_HUGEPAGE=1`、`KUPL_TOPOLOGY_REPORT=1`、`KUPL_VERBOSE=1`，16r×18t。
  共享 cn12043 L24：28 it / 13.5171 s / 4.313e-10 PASS（`reliable_updates=8`）；
  共享 cn12040 L32：29 it / 7.3192 s / 4.627e-10 PASS（`reliable_updates=7`）。
- 已知陷阱：cn12257/12260 HBM NUMA 普通 MemFree 仅 2–5 MB（严格 bind 在
  scratch 分配即 SIGKILL）；cn145xx 节点亲和力仅 16 CPU（每 NUMA 末核）且
  HugePages_Total=0，不等价于 cn120xx；独占 cn1204x 整节点未取得，L48/L64
  需多节点 16N 才能严格 HBM（单节点峰值 8.46/24.2 GB）。

### 2026-12-17 严重错误警告（性能结论）

- 不得把不同配置（如 dof12 2、mu-pre4 无 mu-post6、无 fine64/mixed-coarse、
  `PYQCU_MG_GATE_OFF=1`）或共享争用节点得到的慢结果当作“MG 无加速”或“新版
  回退”：L24 MG 5.813× 的生产配置与数据见 `logs/v202612150426.txt`；L24
  BiCGStab 39.83 s 生产基线见 `logs/nsls-v20261217.txt` §8 与
  `docs/kupl_kunpeng_guide.md` §12.4。

### 2026-12-18 L24 生产 MG 有效加速（NSLS）

stout1（Torch CPU 生成，sha `5969cbb6…`）+ random seed42 输入，16r×18t，
`--grid 2 2 2 2 --mg-grid 4 4 4 4 --dof 12 20 --nv-iters 3 --nv-tol 0.05
--outer default --mu-pre 0 --mu-post 6 --coarse-tol-factor 1e9 --mixed-coarse
--restart 5 --seed 42 --skip-export-galerkin`、`PYQCU_MG_FINE64=1`、atol1e-9、
preferred+HUGEPAGE=1：MG build 412.912 s、solve 12.6279 s、残差 6.571e-10 PASS；
BiCGStab mixed 51.1406 s/full 60.3204 s → **4.050× / 4.777×**（参考 5.813×）。
详见 `references/l24-mg-success-20261218.md` 与 `logs/nsls-v20261217.txt` §7.4/7.5。
