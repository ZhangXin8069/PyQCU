# 昆山 PyQCU vs PyQUDA/QUDA 实测基线（持续更新）

> **⚠ 2026-12-17 口径警示（历史 Kunshan 基线）**：本文件 Kunshan stab74/75 的
> QUDA 行均按 `QUDA_ENABLE_TUNING=0` tune-off 采集，不是满血 tuned QUDA；
> AC9R 填充/旧 MG 行含 tune-off/small-E 口径问题。对齐最佳配置 + 满血 tuned
> QUDA 主数据见 `logs/v202612170615.txt`、
> `docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx`、
> `docs/kunshan_pyquda_pyqucu_benchmark.md` §6.10.1。此外 2026-12-17 PM 第二次
> 纠正记录：旧 aligned 的 max-iter 1000 过低、qcu_mg_smallE 是假 MG 已剔除、
> qcu-mg 配置须逐 cell 展开、汇总须含 true_final_residual/final_iterations。
> **2026-12-17 晚第三次严重错误**：v2 AC9R `qcu_mg_best` in-run 行因
> null-builder `clover_odd_inv=clover_even_inv` 别名被 symmetric BiCGStab 当
> A_oo^{-1} 而作废（FGMRES-GATE 关闭，mu10 1934 it/9.34 s vs 显式 cache
> 51 it/1.943 s；tuner 选 mu35 4.28 s）。修复：null builder 强制
> `SYMMETRIC=0/EVEN=0` + C++ alias fail-closed；v3 重测见
> `logs/v202612172050.txt`；发布前必须 gate_events=0 + 显式 cache A/B。

> 由 `skills/pyqcu-env-kunshan/SKILL.md` 的「实测基线」节迁出以保持
> SKILL.md < 500 行；完整任务书与全部表格见
> `docs/kunshan_pyquda_pyqucu_benchmark.md`；全部逐档 JSON 数据汇总为
> `docs/kunshan_pyquda_pyqucu_measurements.xlsx`（真实 Excel，29 sheets，含逐列表头批注/说明/注释/筛选；28 表仅真正 G40 Clover BiCGStab 同实例对照 + 实测缺口,待补齐；严重测试bug I31 更正 MG 混入；同源 Markdown `-xlsx.md`；脚本
> `refer/huzc/make_measurements_workbook.py`）。
> 最近更新：2026-12-16（新增 28 表 QCU 混合精度 BiCGStab 全部实例同实例对照）。


> 本节只写本次会话实际跑出的作业号、命令与数字；未跑通的条目标
> “未验证”，不得引用为结论。

- 2026-12-14：登录节点 `login10`，`source ~/env.sh` 后
  `pyquda 0.10.51 / pyquda_utils 0.10.51.post26 / cupy 12.3.0 / mpi4py 4.1.1`；
  `pyquda_use_torch` 后 `torch 2.1.0a0 / HIP 5.4.23453 / Python 3.8.13`；
  `python -c "import torch"` 在登录节点不给设备，属正常。
- `libquda.so` sha256 见硬约束 5。
- PyQCU DCU 构建（登录节点，2026-12-14）：CMake 3.25.0 + DTK 25.04.4
  配置与全量编译成功；`data/build/cuda-qcu-dcu/libqcu.so` 6,184,104 B，
  sha256 `14c8d143bb9f87513f353df58284a493be043e8945dfbbbd831134f78bdd37fe`，
  `nm -D | grep -c " T apply"` = 45；手工 Cython 桥
  `pyqcu/cuda/qcu.cpython-38-x86_64-linux-gnu.so` 537,240 B，导入成功。
- **PyQUDA venv 是 cupy-only**：没有 torch、没有 h5py。QUDA 基准必须设
  `PYQCU_QUDA_ARRAY_BACKEND=cupy`；HDF5 源不可用，改用 `.npy`/`.npz`
  （`benchmark_quda_lime_mpi.py` 已把 h5py 改为惰性导入，且去掉了对
  `pyqcu.tools` 的依赖）。
- **PyQCU 在 python3.8 下的代码兼容**：仓库有 6 个 Torch 模块使用
  PEP 585 `dict[...]`/`tuple[...]` 注解且未 postponed evaluation，
  3.8 下 `import pyqcu.testing.simple.mpi.solve_case` 会
  `TypeError: 'type' object is not subscriptable`。补
  `from __future__ import annotations` 后导入正常；这是代码兼容修复，
  不是环境缺陷。
- 冒烟（作业 `131296482`，1 DCU，L24×64 真实 LIME，点源 [0,0,0,0]，
  t=−1，PyQCU DCU 后端）：c64 BiCGStab 1 rank solve
  **0.346947 s**、独立真残差 **2.0456e-07**、PASS；
  c64 fine-only FGMRES + MR post20 1 rank solve **0.442652 s**、
  **2 次 FGMRES**、真残差 **3.92297e-07**、PASS。2-level MG 与
  c128 档见作业日志后续。
- 预 smearing（作业 `131294929`）：PyQCU `stout_smear(1, 0.125,
  dir_ignore=4)` 写回的 L24 LIME PASS——单位性 ≤1e-10、SciDAC 校验和
  通过、读回与内存场逐位一致。
- QUDA 1-rank 实测（作业 `131298248`，L24 点源，t=−1，cupy，
  `QUDA_ENABLE_TUNING=0`）：c64 BiCGStab **0.184175 s / 17 it**、
  c128 BiCGStab **1.113742 s / 23 it**、c64 MG n6 post8
  **0.359178 s / 4 it**、c128 混合 MG n6 post8 **0.460601 s / 5 it**；
  独立真残差分别 8.21e-7 / 7.97e-9 / 1.39e-7 / 3.23e-9，全部 PASS。
  c128 MG 的混合精度路径在本机实测可用。
- **4-rank 必须用 `srun` 逐 task 绑定**（2026-12-14 更正，最重要）：
  batch 脚本内 `mpirun` 会继承 batch step 的单 CPU cpuset，四个 rank
  的 `affinity_cpus` 全为 `[0]`，PyQCU c64 假慢到 9.8 s。用
  `refer/huzc/srun_mpi_wrapper.sh`（`srun --mpi=pmix --ntasks=N
  --cpu-bind=cores`）后，探针 `131303448` 的 affinity 为
  `[[0],[8],[16],[24]]`，c64 BiCGStab 0.2916 s（满载后 0.1266 s）。
  **全 `[0]` 的 4-rank 结果一律作废。**
- 修正后的 4-rank L24（作业 `131304480`，t-only `[1,1,1,4]`，4 DCU）：
  QUDA c64 BiCGStab **0.0749 s / 17 it/rank**、c128 BiCGStab
  **0.3134 s / 23 it/rank**、c64 MG n6 post8 **0.1501 s / 4 it/rank**、
  c128 混合 MG n6 **0.1886 s / 5 it/rank**；PyQCU c64 BiCGStab
  **0.1266 s / 20 it/解**、fine-only FGMRES **0.3262 s / 7 it/解**、
  2-level MG（旧 grid2/E12 非最佳）**0.4907 s / 7 it/解**、c128
  BiCGStab **0.2204 s / 25 it/解**。两侧真残差都 <1e-6（c128 <1e-8）；
  c64 最佳对最佳 1.69×、c128 1.17×（QUDA 快）。旧作业 `131298006`
  的 9.8-19.5 s 是 CPU 0 绑定伪影，**不要引用**。PyQCU 1-rank c64
  0.347 s；4-rank 0.1266 s 是正向强扩展。**旧 MG 是 grid2/E12/mu20，
  不是文档最佳 MG；最佳 MG 补测见 `run_kunshan_best_mg_l24.sh`**。
- **L32×64 4-rank（作业 `131305986`，`--qcu-gauge-direct --qcu-source-direct`，
  raw LIME、无 stout、t=−1）**：PyQCU c64 BiCGStab **0.2249 s / 20 it/解**
  （真残差 2.702e-7）、fine FGMRES 0.6528 s / **7 it/解**、2-level MG
  （旧 grid2/E12 非最佳）1.0384 s / **7 it/解**（`in_run_setup` 89.51 s，
  其中 stencil 66.63 s）；QUDA c64 BiCGStab **0.1398 s / 17 it/rank**、
  c64 MG n6 0.2946 s / 4 it/rank、c128 混合 MG n6 **0.3413 s / 5 it/rank**、
  c128 BiCGStab 0.6663 s / 22 it/rank。c64 最佳对最佳 **1.61×**、
  c64 MG **3.52×**（均 QUDA 快）。`[007]` PyQCU c128 BiCG 因
  `srun` 套接字超时未启动；重跑（作业 `131309968` 的 `l32_c128` 段）：
  PyQCU c128 BiCG **0.4512 s / 26 it/解**（真残差 2.591e-9，61.74 s
  端到端）、QUDA c128 BiCG **0.7357 s / 22 it/rank**（8.262e-9；
  sweep 同一臂为 0.6663 s，样本波动约 10%）；c128 最佳对最佳 QUDA
  混合 MG 0.3413 s vs PyQCU 均匀 c128 BiCG 0.4512 s → QUDA 1.32×。
- **L24 1-rank c128 BiCGStab 混合精度（作业 `131309435`，standalone
  `applyCloverBistabCgQcu`，`PYQCU_CLOVER_BISTABCG_MIXED=1`）**：
  PyQCU 均匀 c128 **0.8854 s / 34 it**（独立真残差 1.847e-9，PASS）；
  PyQCU 混合 **0.3867 s / 32 c64 it + 0 polish / 5 reliable updates**
  （5.359e-9，PASS）→ **2.29×**；QUDA 均匀 double 1.1131 s / 23 it
  （7.970e-9），QUDA `--sloppy-precision single` 混合 **0.2821 s / 23 it**
  （7.970e-9）→ 3.95×。混合对混合 QUDA 快 **1.37×**。
  注意 `solve_case.py` 的 MG entry（levels=1）不实现 G40（作业 `131307986`
  中 `bicg_c128_mixed` 与 full 同为 0.7155 s，是 no-op）。
  **严重测试bug I31 更正**：`applyCloverMultigridQcu` 的混合层级
  `run_mixed()`（2 层 c128 fine + c64 coarse/fine64，BiCGStab 外层；历史
  误名 `bicg_c128_mixed_mg`，现名 `mg_mixed_hierarchy`）是 Legacy-MG 求解器，
  **不是 Clover BiCGStab 求解器**；L24/L32 r2 补测与既有 L24/L32/L48
  `mg_best_c128`（tune=bicgstab）都是 MG 数据，不得当作多 rank 混合精度
  BiCGStab 或与 `bicg_c128` 比较；工作簿 28 表已全部移出这些 MG 行。
  真正 G40 Clover BiCGStab 混合精度只有 standalone `applyCloverBistabCgQcu`
  （CUDA 当前单 rank，`_should_run` 要求 world_size==1）；Kunshan 仅 L24 r1
  一档，其余格点/多 rank 标记 **实测缺口,待补齐**（不重测）。AC9R 多 rank
  G40 实测为 KUPL 2-rank smoke job 75320465（8³×16，full 0.514 s/60 it/
  9.788e-11 vs mixed 0.405 s/60 it/9.151e-11；logs/v202612090617.txt），
  非 CUDA、不属 Kunshan 工作簿。工作簿 `28_QCU_MixedPrecision_BiCGStab`
  现仅含真正 G40 L24 r1 同实例对照 + 5 行 实测缺口,待补齐。
  - 统一 I/O 独立驱动脚本：`refer/huzc/{quda_bicg,qcu_bicg,qcu_mg}.py`
    + `unified_solver_common.py`（LIME/数组 gauge、QUDA/PyQUDA 布局源场、
    统一 `solution` + `pyqcu.unified_solver.v1` report；QCU 侧显式
    `quda_gauge_to_pyqcu`/`quda_fermion_to_pyqcu`/`pyqcu_fermion_to_quda`）。
- **L24 4-rank standalone/two-stage/c128 MG（作业 `131309968`，`--omp-threads 1`）**：
  - standalone `applyCloverBistabCgQcu` c128 **0.2302 s / 33 it/rank**、
    真残差 1.610e-9 PASS（略慢于 solve_case `bicg_c128` 0.2204 s）；
  - standalone c64 0.1202 s / 27 it/rank 但独立真残差 **6.575e-5**，严格门
    c64 1e-6 **FAIL**（benchmark 自报 PASS 用的是放宽门 2.441e-4；
    `applyCloverBistabCgQcu` c64 按递推残差停机、无 reliable update）；
  - two-stage + `PYQCU_MG_COARSE_C64=1` + in-run：c128 polish
    **0.2636 s / 2 it/解**（累计 8）、真残差 1.599e-9 PASS；一次性
    stage **0.4425 s**（stage 6 it 一次）、`in_run_setup` 32.43 s
    （c64 粗层）；单次冷求解 ≈0.706 s，慢于纯 c128 0.2204 s，只有
    多 RHS 共享 stage 才摊薄；
  - 均匀 c128 2-level MG **0.8554 s / 8 it/解**（累计 32）、1.724e-9、
    `in_run_setup` 38.61 s。
- **2026-12-15 补全输入与最佳 MG（实测结果）**：
  - 文档最佳 Legacy-MG 层级（E20、mg-grid 4 4 4 4、nv3、in-run；c128
    `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`）+ `--tune-solver`：
    旧 `grid2/E12/mu20` MG 不是最佳，不能作为“PyQCU 最佳 MG”结论。
  - **L32 最佳 MG（`131325785`，00:04:44，4-rank raw LIME point 源）**：
    c64 **0.2458 s / 20 it/解**（真残差 2.410e-7，setup 47.03 s，tune
    `bicgstab` 0.2468 s）；c128 **0.8131 s / 24 fine it/解**（真残差
    2.720e-9，setup 43.11 s，tune `bicgstab` 0.8164 s；原生日志
    `Mixed-precision BiCGStab: 24 fine iterations`）。c64 MG 快于 QUDA
    c64 MG 0.2946 s（1.20×）；c128 MG 慢于 PyQCU 均匀 c128 BiCG
    0.4512 s 及 QUDA 混合 MG 0.3413 s。
  - **L24 raw×point 矩阵格（`131324513` 首格 rc=0，4-rank）**：
    c64 PyQCU `bicg_c64` **0.1150 s / 20 it**（2.098e-7）vs QUDA
    `bicg_c64` **0.0727 s / 17 it**（5.569e-7）→ QUDA 1.58×；PyQCU
    `mg_best_c64` 0.1340 s / 20 it（tune `bicgstab`，2.022e-7）vs
    QUDA `mg_n6_post8_c64` 0.1470 s / 4 it（1.432e-7）→ PyQCU MG 1.10×；
    c128 PyQCU 均匀 `bicg_c128` **0.2083 s / 25 it**（3.272e-9）vs
    QUDA **`bicg_c128_mixed`（`--sloppy-precision single`）0.1100 s /
    23 it**（7.969e-9）→ QUDA 1.89×（QUDA c128 新最优；比其混合 MG
    0.1794 s / 5 it 快 1.63×）；PyQCU `mg_best_c128` 0.8522 s / 10 it
    （tune `fgmres-mu6`，7.643e-10）慢于 QUDA 混合 MG 0.1794 s。
    公平性：QUDA 该档是 double 外层 + single sloppy Krylov；PyQCU
    4-rank standalone G40 混合不可用（仅单 rank），多 rank 混合精度
    `run_mixed()` 是 Legacy-MG 混合层级不是 BiCGStab（I31）；按两侧都
    均匀 double 对比是 PyQCU 0.2083 s vs QUDA 0.3134 s。
  - **解析器缺口（已修）**：混合外层 BiCGStab 日志是
    `Mixed-precision BiCGStab: N fine iterations, final residual: ...`
    （`lattice_clover_multigrid.h:5730`），`_outer_iters` 原先只认
    `Total FGMRES iters`/`Total iterations`；worker 与 orchestrator
    stdout 兜底已补该正则。`run_kunshan_matrix.sh` 支持 `CELLS` 子集
    （L32 拆 raw/stout 两个 ≤2h 作业）。
  - 输入已生成（`data/tmp/kunshan-bench/`）：wall 源 L24/L32；
    stout 1×0.125 LIME L24 sha `c8fea067…`、L32 sha `dbf005f3…`；
    refer/sush 式 laplace-eigen 源（eigen gauge stout 10×0.12，
    dir_ignore=4，quda；t=0 3D 协变色 Laplacian 最低 Ritz，ncv=300，
    spin0/t0）：L24 λ=0.07657117 / Ritz 9.96e-7 / converged；L32
    λ=0.07155152 / Ritz 1.61e-4 / partial（参考 λ=0.071553985、
    Ritz 8.45e-4）；10 步 stout 的 `U†U−I` ~5e-10，单位性阈值用 1e-7；
    L48 point 源 h5 sha `f0aebb59…`、npy sha `8ef6efd3…`。
  - 1-DCU tune/迭代/stout 冒烟 `131323324` COMPLETED（8³×16 子体积）：
    c64 tune 选 `bicgstab`（0.0187 s，14 it/解，真残差 2.376e-7）；
    c128 + `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1` +
    `--stout-already-applied` 选 `fgmres-mu24`（0.1196 s，8 it/解，
    真残差 5.458e-11）；报告含 11 个 tune 候选与 `iterations_per_solve`；
    affinity `[8,9,10,11]`（wrapper 传 `--cpus-per-task=$SLURM_CPUS_PER_TASK`
    后 4 核/任务）。6 格矩阵 `run_kunshan_matrix.sh l24|l32` 用
    `--no-solution-output` 避免每 run 写 solution.h5；`131323559`
    因 bash 4.2 空数组 `"${arr[@]}"` + `set -u` 失败，已修并重提
    `131324513`（L24，运行中）；L32 矩阵拆 `131329790`（raw 3 格，
    RUNNING）与待提的 stout 3 格；L48 最佳配置对比 `131330190`（2 节点/
    8 task/8 DCU，PD）。
- **2026-12-15 03:xx 补测（stout/L32 wall/L48）**：
  - L24 `stout×point`：PyQCU/QUDA c64 BiCG 1.9944/1.6882 s（482/474 it，
    真残差 9.494e-7/9.334e-7）；c128 均匀 4.6695 s（698 it，5.332e-9）
    vs QUDA mixed 2.3672 s（661 it，9.536e-9）；MG 成对 PyQCU
    `mg_best_c64` **0.8979 s / 26 it**（5.846e-7，tune `fgmres-mu8`，
    setup total 53.63 s）vs QUDA 1.1262 s / 26 it；c128 PyQCU 1.6386 s
    / 39 it vs QUDA 1.8137 s / 39 it。
  - L24 `stout×wall`（前 6 档）：PyQCU c64 BiCG 2000 it 未收敛
    （真残差 2.061e-6，严格门 FAIL）；PyQCU MG c64 **0.9022 s / 23 it**
    （7.920e-7）vs QUDA MG 1.2037 s / 27 it、QUDA BiCG 1.8228 s / 498 it；
    c128 PyQCU 4.6389 s / 693 it vs QUDA mixed 2.4248 s / 671 it；
    `[007]`–`[008]` 由 resume `131333164` 续跑。
  - L32 `raw×wall`：PyQCU/QUDA c64 0.2144/0.1380 s（20/17 it）；
    c128 0.4367/0.2174 s（25/24 it）；MG c64 PyQCU 0.2482 vs QUDA
    0.2643 s；c128 PyQCU 0.8865 vs QUDA 0.3729 s。L32 `raw×laplace`
    前 3 档：PyQCU c64 0.2478 s / 24 it / 7.765e-7；QUDA c64 0.1511 s
    / 19 it；PyQCU c128 0.5068 s / 30 it / 6.748e-10；其余由
    `131333742` resume（首个 resume 作业 `131333166` 未启动即失败）。
  - L48 grid [1,1,1,8] 首轮 `131330190`：PyQCU `bicg_c64` **0.4812 s /
    20 it / 1.849e-7**、`bicg_c128` **1.0128 s / 26 it / 1.168e-9**；
    MG 因 `fine_odd_t=6` 不被 mg_grid_t=4 整除而 VMFault（详见失败表
    与几何校验）；QUDA 5 档 exit 1 原因待 grid [2,1,1,4] 作业
    `131333169` 的每档日志确认。grid214 `bicg_c64` 已 PASS（grid
    [2,1,1,4] 同 LIME/源）。
- **2026-12-15 04:xx 补测（L24 6 格完成、L32 stout、L48 grid214）**：
  - L24 `stout×wall` 完成：PyQCU MG c64 0.9022 s/23 it（7.920e-7）
    vs QUDA MG 1.1741 s/27 it、QUDA BiCG 1.7731 s/498 it；PyQCU 均匀
    c64 BiCG 2000 it 严格门 FAIL（2.061e-6）。c128 PyQCU MG 1.6193 s
    /38 it vs QUDA MG 1.8147 s/39 it；QUDA 混合 BiCG 2.3736 s/671 it
    vs PyQCU 均匀 4.6389 s/693 it。
  - L24 `stout×laplace`：c64 两侧**无严格门通过档**（BiCG 2000 it；
    MG 真残差 PyQCU 2.739e-6 / QUDA 1.439e-6）；c128 通过者：QUDA MG
    2.2473 s/47 it（7.300e-9）、QUDA 混合 BiCG 2.7827 s/776 it
    （9.347e-9）、PyQCU 均匀 BiCG 5.5829 s/833 it（9.780e-9）；
    PyQCU MG 3.9963 s/45 it 真残差 1.166e-8 严格门 FAIL。
  - L24 ABBA（`131336625`）：c64 qcu 0.1153–0.1156 s vs quda
    0.0726–0.0728 s（1.586×）；c128 qcu 0.2086–0.2097 s vs quda mixed
    0.1084–0.1086 s（首个 0.1366 离群，中位 1.92×）。
  - L32 `raw×laplace` 完成：c64 qcu 0.2478 vs quda 0.1675（QUDA 1.48×）；
    c128 qcu 0.5068 vs quda mixed 0.2256（2.25×）；MG c64 PyQCU 0.2838
    vs QUDA 0.3210；c128 PyQCU 1.4427 vs QUDA 0.3891。L32 `stout×point`：
    c64 PyQCU MG 2.3289 s/38 it（严格门最快）vs QUDA BiCG 4.5907 s/664 it
    vs QUDA MG 3.1138 s/36 it；c128 QUDA MG 4.4670 s/52 it（最快）vs
    QUDA mixed 6.5059 s/913 it vs PyQCU MG 7.1786 s/47 it vs PyQCU BiCG
    13.87 s/954 it；PyQCU MG setup 128 s。L32 `stout_wall`/`stout_laplace`
    随后完成（见下）。
  - L32 `stout×wall`/`stout×laplace`：wall PyQCU MG c64 2.0737 s
    （严格门最快）vs QUDA MG 2.8135/QUDA BiCG 4.2123；c128 QUDA MG
    4.3866 s 最快 vs QUDA mixed 5.8055 vs PyQCU MG 6.9073 vs PyQCU BiCG
    13.20；laplace c64 两侧无严格门通过档（BiCG 2000 it；MG 真残差
    PyQCU 2.450e-6/QUDA 1.305e-6），c128 仅 QUDA MG 5.0025 s、
    QUDA mixed 7.3289 s、PyQCU BiCG 16.32 s PASS（PyQCU MG 8.7449 s
    真残差 1.242e-8 FAIL）。L32 6 格矩阵完成。
  - L48 grid [2,1,1,4]（`131334604`）：PyQCU BiCG c64 0.4147 s/20 it /
    c128 0.8720 s/26 it；QUDA BiCG c64 **0.3601 s/17 it/8.609e-7**、
    mixed c128 **0.5969 s/26 it/2.582e-9**、uniform c128 2.1424 s/26 it、
    MG c64 0.6485 s/4 it、MG c128 0.8190 s/5 it；grid1118 首轮 PyQCU
    BiCG 为 0.4812/1.0128 s。PyQCU in-run MG（E20/grid4/nv3/tune）：
    c64 **0.7019 s/20 it/1.883e-7**（batch4，setup 152.8 s，`bicgstab`）；
    c128 **1.2977 s/24 it/4.421e-9**（batch2，**无 PYQCU_MG_FINE64=1**，
    setup 160.1 s，`bicgstab` 1.314）。带 fine64 时 stencil 可过但
    FGMRES tune 在 `lattice_clover_multigrid.h:7137` OOM（22 个 c128
    向量 2.8 GB + fine64 mirror 2 GB）。
  - L24/L32 ABBA：L24 c64 qcu 0.1153–0.1156 vs quda 0.0726–0.0728
    （1.586×）；c128 qcu 0.2086–0.2097 vs quda mixed 0.1084–0.1086
    （首个 0.1366 离群，中位 1.92×）；L32 ABBA `131342714` c64 qcu
    0.2129–0.2132 vs quda 0.1369–0.1539（中位 1.54×），c128 qcu
    0.4463–0.4491 vs quda mixed 0.2058–0.2336（中位 2.08×）。
  - 2-rank `131343043`（L24/L32 最佳配置）：L24 c64 0.1594 vs 0.1193
    （1.34×）、c128 0.3108 vs 0.1820（1.71×）；L32 c64 0.3134 vs
    0.2551（1.23×）、c128 0.7166 vs 0.3691（1.94×）。1/2/4-rank 全覆盖。
- 基准与完整结果：见 `docs/kunshan_pyquda_pyqucu_benchmark.md` 的
  「实测结果」与 `logs/` 归档；逐档原始值（含 FAIL、330 条 tune 候选、
  37 行 setup 分项、71 行 sacct 台账）见
  `docs/kunshan_pyquda_pyqucu_measurements.xlsx`（真实 Excel，含批注；Markdown 镜像 `-xlsx.md`）。
- **解向量直接比对（2026-12-15 验收补验）**：`refer/huzc/compare_solutions.py`
  逐点比较 PyQCU `.h5` 与 QUDA `.npy`（PyQUDA venv 无 h5py，所以 benchmark
  解输出用 `.npy`）canonical `[spin,color,x,y,z,t]` 解；当前生产入口两侧同基，
  **不要**加历史 `--spin-transform V`。L24 r1 raw point：c64 rel L2 `2.601e-6`、
  c128 `2.688e-8`（加 V 为 `0.712`/`1.414` 诊断失败）。主验收配对（各验证组
  各侧最快严格门通过配置）阈值 c64 `1e-4`、c128 `1e-6`，结果见工作簿
  `26_SolutionComparison`（`is_best_pair` 列；同组其余候选对保留为诊断）。
  最终验收汇总（2026-12-15）：累计 103 对逐点达标 99/103，主验收 best 对 **36/36 PASS**；4 个 stout 非 best 诊断对超阈，严格门未通过/缺失臂见任务书 §6.7（表 `26_SolutionComparison`）。
- 读数口径注意：工作簿 setup 表的 `fine_odd`/`coarse` 是
  `build_coarse_assets(gauge_patch, patch_extent, ...)` 重叠 patch 几何，
  不是 rank 本地格点（L48 grid214 patch extent (40,48,48,40) → 报告
  `fine_odd=[40,48,48,20]`，rank local odd 为 `[24,48,48,12]`）；严格门
  只看独立真残差 `<=1.05*tol`，报告 `residual_acceptance` 的
  dtype-floor 放宽值（c64 `2.44140625e-4`）不是 benchmark 门槛。

- **多节点 tune cache 修复（2026-12-15）**：`pyqcu/tools/tune.py` 的
  `TuneCache.save` 原临时文件名仅含 PID，L48 2 节点/8 rank 上跨节点 PID
  冲突导致 `FileNotFoundError`（验证作业 131410501）；已改为
  `tempfile.mkstemp` 唯一临时文件。L48 解向量验证改用 bicg/mg 分组重提。
  后续 `131420859` mg 组仍出现 8 rank 并发 `os.replace(tune.json)` 在 ParaStor
  上报 `FileExistsError`/`FileNotFoundError`；已改为 worker 仅 rank 0 保存
  （`TuneCache(save_enabled=(rank==0))`）+ `save` 重试/直接写回退，重提
  `L48_GROUPS=mg` 作业 `131429478`（bicg 组 3/3 PASS 已保留）。
- **磁盘配额与解文件迁移（2026-12-15）**：L48 canonical 解 c64 约 1 GB、
  c128 约 2 GB/份；L48 分组验证首次 `131414833` 因 `/public` 用户配额 99%
  （约余 0.96 GB）在 run004 失败。将 33 个旧/部分解文件（约 17.4 GB）迁移到
  `~/tmp/kunshan-migrated-20261215/`（`MANIFEST.txt` 记录，仅迁移不删除；
  失败目录在 `L48/r8_grid214/failed_and_old_partial/`），释放后约余 19 GB，
  重提 `131420859`（后因 mg 组 tune save 并发 race 取消，改以 `L48_GROUPS=mg`
  重提 `131429478`）；运行 L48 解向量验证前应保持 `data/tmp` ≥20 GB 可用。
