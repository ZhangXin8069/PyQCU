# refer/huzc — PyQCU vs PyQUDA 生产性能对照

本目录原先只保存外部提供的两张 PyQUDA 参考脚本（`main_pion_C2.py`、
`quda_mg.py`，来源与依赖保持原样，未修改）。本任务在此新增**昆山超算
DCU 上的同输入生产性能对照**所需的实测编排代码与提交脚本。

## 文件

| 文件 | 作用 |
|---|---|
| `main_pion_C2.py` / `quda_mg.py` | 外部参考：PyQUDA multigrid → pion 两点关联函数。保留来源名称，不作为本库构建或测试入口。 |
| `quda_bicg.py` / `qcu_bicg.py` / `qcu_mg.py` | 统一输入/输出契约的独立求解脚本（MPI 启动）：QUDA BiCGStab、PyQCU CUDA BiCGStab、PyQCU CUDA Legacy-MG；统一 LIME/数组 gauge、QUDA/PyQUDA-layout 源场、统一 `solution.npy/.h5` 与 `pyqcu.unified_solver.v1` JSON report；QCU 脚本含 `quda_gauge_to_pyqcu` / `quda_fermion_to_pyqcu` / `pyqcu_fermion_to_quda` 维度转换以兼容 `quda_mg.py`/PyQUDA 布局。 |
| `unified_solver_common.py` | 上述三脚本共享的统一 CLI/输入解析、PyQCU↔PyQUDA 维度转换（x-parity 与 tzyx 排布）、原子解/report 写出与 schema。 |
| `bench_pyqcu_pyquda.py` | **编排器**：同一条 LIME、同一个源，分别调用两侧官方生产入口，解析报告、计时、做 PASS/FAIL 门与 ABBA 复测。 |
| `prestout_lime.py` | 可选的预 smearing：用 PyQCU 的 QUDA 对齐 stout 核把 LIME 规范场 smearing 一次并写回 LIME，供两侧读取同一份 smearing 场。 |
| `run_kunshan_bench.sh` | Slurm 提交入口（`sweep24`/`abba24`/`abba24_both`/`sweep32`/`abba32`/`l32_c128`/`mixed_bicg`/`l48`）。 |
| `srun_mpi_wrapper.sh` | **批量作业内多 rank 必需**：把 OpenMPI 风格调用翻译成 `srun --mpi=pmix --ntasks=N --cpu-bind=cores`，避免 batch step 单 CPU cpuset 把所有 rank 绑到 CPU 0。 |
| `probe_mixed_precision.sh` | L24 4-rank 混合精度补测：two-stage c128（`PYQCU_MG_COARSE_C64=1` + in-run c64 粗层，无需 cache）→ 纯 c128 2-level MG。 |
| `run_qcu_bistabcg_mixed.sh` | L24 1-rank standalone `applyCloverBistabCgQcu` c128 全精度 vs G40 混合精度（`PYQCU_CLOVER_BISTABCG_MIXED=1`）。 |
| `run_kunshan_mixed_bicg.sh` | Legacy-MG `run_mixed()` 混合层级补测（历史误名脚本，配置现名 `mg_mixed_hierarchy`；**不是 Clover BiCGStab**，严重测试bug I31）；L24 r2/L32 r2 为 MG 数据；L24 r4 实测缺口,待补齐；不进 28 表 BiCGStab 对照。 |
| `run_kunshan_l24_extra.sh` | L24 4-rank：standalone c64/c128 BiCGStab、two-stage in-run、c128 MG（omp1）与 L32 c128 重跑。 |
| `run_kunshan_best_mg_l24.sh` / `_l32.sh` / `_l48.sh` | 文档最佳 Legacy-MG 层级（E20/grid4/nv3/fine64/in-run）+ `--tune-solver` 的 L24/L32/L48 补测。 |
| `run_kunshan_best_mg_l48_grid214.sh` | L48 8-rank 2 节点 grid [2,1,1,4]（fine_odd 可被 mg-grid 4 整除）最佳配置具体脚本；`ONLY_PYCU_MG=1`、`SKIP_MG_C64=1`、`USE_FINE64=0`、`BUILD_BATCH_SIZE[_C128]` 开关；每档日志在 `L48/r8_grid214/logs/`。 |
| `run_kunshan_2rank.sh` | L24/L32 2-rank 最佳配置对照（grid [1,1,1,2]；1/2/4-rank 覆盖）。 |
| `run_ac9r_aligned.sh` / `run_ac9r_aligned_l48.sh` | 对齐 stab74-Kunshan 的 AC9R 重测 runner（L24/L32 6-cell 与 L48 raw_point）：cuda-qcu `mg_best` E20/grid4444/nv3 + `--tune-solver`（11 候选）、其他配置全记录；full QUDA `QUDA_ENABLE_TUNING=1` + `--quda-tuning`（warmup≥1、保留 tunecache/日志）。证据 `logs/v202612170615.txt`；2026-12-17 晚第三次纠正/v3 见 `logs/v202612172050.txt`。 |
| `summarize_ac9r_aligned.py` | 解析 `ac9r-aligned-results-v3` 原始 report JSON/日志（v2 standalone/QUDA + 已修复的 v3 qcu MG）：剔除 smallE 假 MG、导出精确 qcu-mg/quda 配置、`true_final_residual`、`final_iterations`（+median/per-solve 列表）、严格门（max_iter 5000；solver 5e-7/5e-9，gate 1e-6/1e-8）与 `preconditioner_gate_events/disabled`；产出 `aligned_summary.json`。 |
| `make_ac9r_aligned_workbook.py` | 生成 `docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx`（00_README + 7 数据表：10 arm 配置定义、130 行 matrix rows、26 行 summary 含精确配置/真残差/真迭代、286 行 mg_best tune 候选、65 行 QUDA tuning 证据、job ledger、三次严重错误更正/协议）。 |
| `make_measurements_workbook.py` | 从 `data/tmp/kunshan-bench` 的 JSON/TSV 自动生成 `docs/kunshan_pyquda_pyqucu_measurements.xlsx`（真实 Excel，29 sheets，含逐列批注/说明/注释/筛选/冻结/着色；28 表仅真正 G40 Clover BiCGStab 同实例对照；5 个多 rank 缺口行已用 2026-12-16 AC9R full-build QUDA（该批 `QUDA_ENABLE_TUNING=0` tune-off 历史口径）同实例实测填充，静态数据块 `AC9R_MIXED_FILL`；严重测试bug I31 更正）与同源 Markdown 镜像（无手填耗时/残差；含解向量比对与自旋基诊断；2026-12-17 加历史 tune-off 口径警示）。 |
| `workbook_xlsx.py` | 真实 `.xlsx` 写出模块（openpyxl）：00_README 读数口径/图例/目录、每表 title/desc/note 行、691 个表头 Comment（合计 864 个批注，含说明/FAIL/best/缺口状态注释）、冻结窗格、自动筛选与状态着色。 |
| `compare_solutions.py` | 逐点比较 PyQCU HDF5 与 QUDA `.npy`/HDF5 canonical `[spin,color,x,y,z,t]` 解：relative_l2 / relative_max_abs / norm ratio / cosine；默认不加 spin transform（当前生产入口两侧同基），`--transform-quda` 仅历史诊断。 |
| `run_kunshan_solution_check.sh` | L24 1-rank 解向量与 spin 基诊断（PyQCU vs QUDA raw / `--spin-transform V`），结果在 `data/tmp/kunshan-bench/solution-compare/L24_r1/`。 |
| `run_kunshan_solution_verify.sh` | 4-rank/2-rank L24/L32 解向量验收：core24/core32/r2/matrix{24,32}_{raw,stout}，启用 orchestrator `--solution-compare --delete-solutions`。 |
| `run_kunshan_solution_verify_l48.sh` | L48 8-rank 2 节点 grid [2,1,1,4] 解向量验收（QCU MG batch 4/2、c128 无 fine64，符合 131342259 口径）。 |
| `run_kunshan_quda_mg_l24.sh` | QUDA 4-rank MG 参数（post4/8/12/16、pre1、levels3）与 c128 mixed BiCGStab 对照。 |
| `smoke_tune_matrix.sh` | 1-DCU 代码路径冒烟：`--tune-solver`、每解迭代字段、in-run MG、`--stout-already-applied`。 |
| `make_point_source.py` | 生成 point / wall `[4,3,x,y,z,t]` 源（HDF5 + npy）。 |
| `make_laplace_eigen_source.py` | refer/sush 式 Laplace-eigen 源：本征 gauge stout 10×0.12、t0 空间 3D 协变 Laplacian 最低 Ritz（ncv 300）、仅 spin0/t0 非零。 |
| `run_kunshan_sources_stout_l24_l32.sh` | 准备 L24/L32 的 wall 源、stout 1×0.125 LIME、laplace-eigen 源。 |
| `run_kunshan_eigen_l24_l32.sh` | 仅重跑 L24/L32 laplace-eigen 源（10 步 stout 单位性阈值 1e-7）。 |
| `run_kunshan_matrix.sh` | `[stout]×[point,wall,laplace-eigen]` 6 格实测矩阵（L24/L32）。 |
| `run_make_l48_source.sh` | L48 point source 准备（HDF5 + npy）。 |
| `probe_mpi_binding.sh` | 4-rank 绑定/affinity 探针。 |
| `reparse_summary.py` | 用最终解析器重读已有 `report.json` 并重写 `summary.json`/`summary.md`。 |
| `smoke_kunshan.sh` / `smoke_quda.sh` | 1 卡冒烟（PyQCU / QUDA-only）。 |

两侧调用的官方入口（不复制物理实现）：

- PyQCU：`pyqcu/testing/simple/mpi/solve_case.py`（`--backend cuda`，
  python3.8 + DTK torch）。
- PyQUDA：`pyqcu/testing/quda/benchmark_quda_lime_mpi.py`
  （python3.9 + cupy + PyQUDA 0.10.51）。

## 最短用法

```bash
# 登录节点：准备规范点源（本任务已生成 L24/L32 两份）
python3 - <<'PY'
import h5py, numpy as np
lat=(24,24,24,64)
src=np.zeros((4,3,*lat),dtype=np.complex128)
src[:,:,0,0,0,0]=1.0
with h5py.File("data/tmp/kunshan-bench/source_point_24x24x24x64_c128.h5","w") as h:
    h.create_dataset("data",data=src)
PY

# 1 卡冒烟
sbatch refer/huzc/smoke_kunshan.sh

# 4 卡全候选 sweep（L24x64）
BENCH_RANKS=4 PHASE=sweep24 sbatch --gres=dcu:4 --ntasks=4 \
    --cpus-per-task=4 refer/huzc/run_kunshan_bench.sh

# 单 rank c128 BiCGStab：均匀 double vs PyQCU/QUDA 混合精度
BENCH_RANKS=1 PHASE=mixed_bicg sbatch --gres=dcu:1 --ntasks=1 \
    --cpus-per-task=4 refer/huzc/run_kunshan_bench.sh

# 混合精度补测（c64 cache + two-stage + 纯 c128 MG）
sbatch refer/huzc/probe_mixed_precision.sh

# 文档最佳 MG 层级 + pyqcu.tools.tune（L24/L32/L48）
sbatch refer/huzc/run_kunshan_best_mg_l24.sh   # 已合并进 6 格矩阵 raw_point
sbatch refer/huzc/run_kunshan_best_mg_l32.sh
sbatch refer/huzc/run_kunshan_best_mg_l48.sh   # 2 节点/8 task/8 DCU；含 QUDA c128 mixed BiCG

# 输入（wall/stout/laplace-eigen/L48 源）与 6 格矩阵
sbatch refer/huzc/run_kunshan_sources_stout_l24_l32.sh
sbatch refer/huzc/run_kunshan_eigen_l24_l32.sh
sbatch refer/huzc/run_kunshan_matrix.sh l24
# L32 6 格拆成两个 <=2h 作业（raw / stout）：
CELLS="raw:point raw:wall raw:laplace" sbatch refer/huzc/run_kunshan_matrix.sh l32
CELLS="stout:point stout:wall stout:laplace" sbatch refer/huzc/run_kunshan_matrix.sh l32

# c128 混合外层 BiCGStab 的每解迭代数来自原生日志
# "Mixed-precision BiCGStab: N fine iterations"（worker `_outer_iters` 已解析）。

# 最佳配置 ABBA 复测
BENCH_RANKS=4 PHASE=abba24 QCU_BEST=fgmres_l1_post20_c64 \
    QUDA_BEST=mg_n6_post8_c64 \
    sbatch --gres=dcu:4 --ntasks=4 --cpus-per-task=4 \
    refer/huzc/run_kunshan_bench.sh
```

产物在 `data/tmp/kunshan-bench/<lattice>/r<ranks>/<phase>/`：
`summary.json`、`summary.md`、每次运行的 `report.json`、`stdout.txt`、
`stderr.txt`，以及 PyQCU 的 `solution.h5`（解向量验证时 QUDA 输出
`solution.npy`，因 PyQUDA venv 无 h5py；`--solution-compare` 比较后删除大解
文件）；L48 每档日志在 `data/tmp/kunshan-bench/L48/r8_grid214/logs/`。
L48 c128 解约 2 GB/份：运行解向量验证前保持 `data/tmp` ≥20 GB 余量；磁盘紧张
时把旧/部分解文件迁移到 `~/tmp/kunshan-migrated-20261215/` 并保留
`MANIFEST.txt`（仅迁移，不删除证据）。

## ⚠ 2026-12-17 严重实测错误与对齐协议（必读）

AC9R 6 格矩阵（`logs/v202612170320.txt`）的旧 MG 行使用 raw-point 小 E 固定
配置 `mg_fgmres_mr_p2m12_E{1,2}_cmi1_grid4444`，**不是** stab74-Kunshan 对齐的
`mg_best`（E20/`--dof 12 20`、`--mg-grid 4 4 4 4`、`--nv-iters 3`、FGMRES+MR、
`--mu-pre 0 --mu-post 20`、`--coarse-max-iter 8 --coarse-tol-factor 1e9
--restart 5`、in-run、`--tune-solver`；c128
`PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`）；QUDA 侧全部
`QUDA_ENABLE_TUNING=0` tune-off，**没有经过 QUDA tune**，不能称为“满血 tuned
QUDA”。旧 MG/QUDA 行只能作为“其他配置（小 E 固定、QUDA tune-off）”保留，
不得用来宣称最佳配置。

> **⚠ 2026-12-17 PM 第二次严重实测错误与纠正（必读）**：上一轮 aligned 数据
> 还有四项错误：(1) `--max-iter 1000` 太低，许多行在 1000 上限/边界未收敛；
> (2) qcu-mg 只显示 `best` arm，没有具体配置；(3) `qcu_mg_smallE_*` 是假 MG，
> 不应作为 MG 测量/展示；(4) 汇总缺独立真最终残差与真最终迭代次数，且旧日志
> 混用造成迭代聚合污染。纠正：max_iter=5000；c64/c128 solver target
> 5e-7/5e-9（gate 仍 1e-6/1e-8）；smallE 从 runner/矩阵/汇总/工作簿/文档完全
> 剔除（13 cell × 10 arms = 130 行）；qcu-mg 每 cell 展开精确配置；每行/汇总
> 导出 true_final_residual 与 final_iterations；旧 02f6a27b aligned 数据仅历史
> 保留，新数据见 `logs/v202612170959.txt` 与 aligned 工作簿（v2）。
>
> **⚠ 2026-12-17 晚第三次严重实测错误与纠正（必读）**：v2 的 `qcu_mg_best_*`
> **in-run** 行被静默别名 bug 污染：CUDA null-vector builder 只构建 A_ee^{-1}
> 与 A_oo，`clover_odd_inv` 被别名为 `clover_even_inv`；`92b889cb` 后默认开启
> 的 symmetric BiCGStab 预条件把它当真实 A_oo^{-1}，粗空间变成垃圾 →
> FGMRES-GATE 关闭预条件（window factor ~0.90），mu8/10 需 1600–1900 it /
> 8–9 s，tuner 被迫选 `mu35`（L24 stout_laplace c128 4.28 s）。同一当前库
> 显式历史 cache 仅 **51 it / 1.943 s**（mu10，gate_events=0），强制
> `SYMMETRIC=0` 的 in-run 为 50 it / 1.97 s。修复：`multigrid.cu` null builder
> 强制旧 odd-Schur 内层求解（`SYMMETRIC=0/EVEN=0`）；`lattice_clover_bistabcg.h`
> 对 alias fail-closed；v3 用重编库重测全部 qcu MG 臂并强制 gate_events=0 +
> 显式 cache 对照。**v2 qcu MG 数据作废**；完整诊断/重测见
> `logs/v202612172050.txt` 与 `ac9r-aligned-results-v3`。判据：`mu35` 胜出、
> `preconditioner_gate_disabled=True` 或 mu8/10 数千迭代都是层级损坏信号，
> 不得发布。standalone BiCG（当前优化后 3.78 s）与 QUDA 数据未受此 bug 影响。

对齐重测协议（`run_ac9r_aligned.sh` / `run_ac9r_aligned_l48.sh`；`ac9r-aligned-results-v3`）：
- `cuda-qcu` 最佳 MG：`mg_best` + `--tune-solver`（逐格 tune，报告保留全部
  11 候选 `report["tuning"]["samples"]`）；每 cell 必须展开具体配置
  (`outer/mu_pre/mu_post/dof(E)/mg_grid/nv_iters/coarse_max_iter/coarse_tol_factor/
  restart/build_batch_size/coarse_c64/fine64/tune winner`)；**`smallE` 是假 MG，已彻底剔除**。
- `--max-iter 5000`（旧 1000 过低）；solver target c64 5e-7 / c128 5e-9，严格 gate
  c64 1e-6 / c128 1e-8（QCU `--atol`/`--acceptance-atol`；QUDA `--solve-tol`/`--tol`）；
  每 arm 独立 `QCU_LOG_DIR`，汇总导出独立 `true_final_residual` / `final_iterations`
  （+median/per-solve）。
- QUDA 满血 + tune：`QUDA_PATH=$HOME/quda-build/quda-install-full`、
  `QUDA_ENABLE_TUNING=1`，benchmark 传 `--quda-tuning --solve-tol 5e-7|5e-9
  --tol 1e-6|1e-8 --max-iter 5000`（`pyquda.init(enable_tuning=True)`，`--warmups >= 1`；
  首轮 warmup 完成/加载 autotune，steady 为 post-tune）；每臂保留 `tunecache.tsv`
  与日志 `Cache file not found...Saving N sets` / `Loaded N sets of cached parameters`，
  报告 `tuning.enabled=true`、`parameter_contract.tuning_enabled=true`、
  `environment_tuning_enabled=true`。
- 禁止把 tune-off 的旧行写成“满血 tuned QUDA”；禁止用 small-E 固定配置冒充
  `mg_best`；禁止跳过其他有效配置记录（standalone c64/c128 full/c128 mixed、
  QUDA 五档）。
- **MG 发布前强制自检（2026-12-17 晚第三次严重错误）**：每个 qcu-mg 报告
  必须有 `preconditioner_gate_events == 0` 且 `preconditioner_gate_disabled ==
  False`，native log 不得出现 `FGMRES-GATE: preconditioner disabled`；
  `in_run_setup.null_vector_seconds` 必须与 `null_vector_total_seconds` 同量级
  （不能是 ~1e-6 s no-op 覆盖值）。若 tuner 选 `mu_post >= 20` 而 mu8/10
  数千迭代/被门控关闭，立即按 in-run null basis 损坏处理：与显式历史 cache
  同配置 A/B（L24 stout_laplace c128 应 ~51–60 it / ~2 s），不得发布。

## 全量数据工作簿

**2026-12-17 对齐最佳配置 + 满血 tuned QUDA 重测主数据**：
`docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx`（由
`summarize_ac9r_aligned.py` + `make_ac9r_aligned_workbook.py` 生成，00_README +
7 数据表：10 arm configs、130 行 matrix rows、26 行 summary、286 行 mg_best
tune 候选、65 行 QUDA tuning 证据、job ledger、三次严重错误更正/协议；
max_iter=5000、solver target 5e-7/5e-9、gate 1e-6/1e-8、smallE 已剔除；每行/
汇总含精确配置、true_final_residual、final_iterations）；旧 `ac9r_latest...` / 合并对比
`ac9r_kunshan...` 的旧 AC9R small-E/tune-off 行已加警示，仅作历史/其他配置。

全部实测 JSON 汇总为真实 Excel 工作簿
`docs/kunshan_pyquda_pyqucu_measurements.xlsx`（29 sheets = 00_README + 28
数据表；每列 header 批注、每表说明/注释行、冻结窗格、自动筛选、状态着色、
FAIL/best 单元格注释；28 表仅真正 G40 Clover BiCGStab 同实例对照，
5 个多 rank 缺口行已于 2026-12-16 用 AC9R full-build QUDA（该批
`QUDA_ENABLE_TUNING=0` tune-off，非满血 tuned）同实例实测填充；
严重测试bug I31 更正 MG 混入）以及同源 Markdown 镜像
`docs/kunshan_pyquda_pyqucu_measurements-xlsx.md`（最佳对照、环境/输入/配置、
矩阵汇总、ABBA、2-rank、L48、330 条 tune 候选、setup 分项、冒烟/验证、71 行
sacct 台账、事故修复与源文件索引、解向量比对、自旋基诊断与混合精度 BiCGStab
全部实例对照；真实 xlsx 需 `openpyxl`），随时可由脚本重建：

```bash
python3 -m pip install --target data/tmp/kunshan-bench/pydeps openpyxl
python3 -B refer/huzc/make_measurements_workbook.py
```

注（AC9R 2026-12-16）：`data/tmp/kunshan-bench` 原始 JSON 树不在 AC9R 上，
在 AC9R 不能整本重跑生成器。sheet 28 的 5 个多 rank 缺口行（cuda-qcu vs
full-build tune-off QUDA，L24 r2/r4、L32 r2/r4、L48 r8 raw point）已按生成器里新增的
静态数据块 `AC9R_MIXED_FILL`（与 `docs/...xlsx` / `-xlsx.md` 当前内容一致）
用 openpyxl 就地填充；数据证据见 `logs/v202612161952.txt`、
`docs/kunshan_pyquda_pyqucu_benchmark.md` §6.9，原始报告在
`$CLAUDE_JOB_DIR/tmp/ac9r-compare/` 的 `L24_r2_final`、`L24_r4_final2`、
`L32_r2_final`、`L32_r4_final2`、`L48_r8_opt`（旧汇总脚本
`summarize_ac9r_final.py`）；纠正后 v2/v3 使用 `summarize_ac9r_aligned.py` 与
`ac9r-aligned-results-v3`（v2 MG 行因 in-run null-basis 别名 bug 作废，见上文）。

验收补充：PyQCU 与 QUDA 的 canonical 解向量已在 `run_kunshan_solution_verify*.sh`
中逐点比对（`compare_solutions.py`，主验收配对为各组各侧最快通过配置，阈值
c64 `relative_l2 <= 1e-4`、c128 `<= 1e-6`；同组其余候选对作为诊断保留）；
当前 `solve_case.py` + `benchmark_quda_lime_mpi.py` 路径默认输出同一 spin 基，
**不要**加历史 `--spin-transform V`（L24 r1 实测 raw c64 2.60e-6 / c128 2.69e-8，
加 V 变 0.71）。

最终验收（2026-12-15）：累计 103 对 `relative_l2` 达标 99/103，主验收 best 对 **36/36 PASS**；非 best 诊断失败 4 对为 stout 近奇异工况（见工作簿 26 表与任务书 §6.7）。

注意：工作簿 setup 表中的 `fine_odd_reported`/`coarse_reported` 是
`build_coarse_assets(gauge_patch, patch_extent, ...)` 的重叠 patch 几何
（L48 grid214 patch extent (40,48,48,40) → fine_odd [40,48,48,20]），
同时给出 `rank0_local_lattice` 与 `rank0_local_fine_odd` 供核对；严格门以
独立真残差 `<=1.05*tol` 为准（报告 `residual_acceptance` 的 dtype-floor
放宽值不是 benchmark 门槛）。

### 统一独立求解脚本（quda_bicg.py / qcu_bicg.py / qcu_mg.py）

三个脚本共享 `unified_solver_common.py` 的统一输入/输出契约，均按 MPI 启动
（一进程一 rank 一设备）：

```bash
# 统一输入：LIME gauge + 同一套 CLI（--source 可省略，按 --source-type/--source-coord 生成）
# 输出：统一 JSON report（pyqcu.unified_solver.v1）+ 统一 solution.npy
# 默认 --output-layout quda = PyQUDA/QUDA [parity,t,z,y,x/2,spin,color]（兼容 quda_mg.py）
mpirun -np 4 $PYQUDA_VENV/bin/python refer/huzc/quda_bicg.py \
    --gauge <gauge.lime> --source <source.npy> --lat 24 24 24 64 \
    --grid 1 1 1 4 --mass -0.277 --csw 1.160920226 --t-boundary -1 \
    --dtype c128 --tol 1e-8 --out-dir data/tmp/unified/quda_bicg
mpirun -np 4 /public/home/jiangxy_1/.venv/bin/python refer/huzc/qcu_bicg.py \
    --gauge <gauge.lime> --source <source.npy> --lat 24 24 24 64 \
    --grid 1 1 1 4 --mass -0.277 --csw 1.160920226 --t-boundary -1 \
    --dtype c128 --tol 1e-8 --out-dir data/tmp/unified/qcu_bicg
mpirun -np 4 /public/home/jiangxy_1/.venv/bin/python refer/huzc/qcu_mg.py \
    --gauge <gauge.lime> --source <source.npy> --lat 24 24 24 64 \
    --grid 1 1 1 4 --mass -0.277 --csw 1.160920226 --t-boundary -1 \
    --dtype c128 --tol 1e-8 --out-dir data/tmp/unified/qcu_mg
```

- 输入数组布局自动识别：gauge/fermion 的 PyQUDA/QUDA 布局
  （gauge `[d,parity,t,z,y,x/2,c,c]`、fermion `[parity,t,z,y,x/2,s,c]`）与
  PyQCU canonical 布局（gauge `[c,c,d,x,y,z,t]`、fermion `[s,c,x,y,z,t]`）都可；
  QCU 脚本用 `quda_gauge_to_pyqcu` / `quda_fermion_to_pyqcu` 转换到 PyQCU
  内部布局，并在写出时用 `pyqcu_fermion_to_quda` 转回统一 PyQUDA 布局；
  LIME 路径直接传给两侧官方入口。
- `--output-layout canonical` 可输出 PyQCU canonical `[s,c,x,y,z,t]`；
  `--dry-run` 只解析输入并打印后端 argv，不启动 GPU。
- 统一报告字段：`schema_version`、`backend`、`solver`、`status`、`gate_pass`、
  `input`、`solver_parameters`、`results`（iterations/true_residual/solve_seconds/
  samples/setup）、`solution`（path/format/layout/shape/sha256）、
  `layout_conversion`、`backend_report`。

# 判据

- 两侧读**同一条 LIME**（summary 记录 sha256）和**同一个源 HDF5**；当前主表是
  **raw LIME、无 stout smearing**（报告 `stout.nstep=0`），t 方向反周期
  （`--t-boundary -1`，报告 `boundary_phase=[1,1,1,-1]`）。
- 同质量、同 csw、同精度/容差（c64 1e-6，c128 1e-8）。
- 精度口径：QUDA c128 MG 默认混合（double 外层 + single MG），
  `bicg_c128_mixed` 用 `--sloppy-precision single`；PyQCU c128 BiCG
  默认均匀 double。**严重测试bug I31 更正**：PyQCU CUDA 真正的混合精度
  Clover BiCGStab 只有 standalone `applyCloverBistabCgQcu` 的 G40
  `PYQCU_CLOVER_BISTABCG_MIXED=1`（c64 Krylov + c128 reliable updates；
  Kunshan 实测时仅单 rank；2026-12-16 AC9R 已实现多 rank 并通过 4-rank L8
  验证，见 `logs/v202612160420.txt`）；`applyCloverMultigridQcu`
  的 `run_mixed()`（Legacy-MG 混合层级：2 层 c128 fine + c64 coarse/fine64，
  BiCGStab 外层；历史误名配置 `bicg_c128_mixed_mg`，现名
  `mg_mixed_hierarchy`）/`mg_best_c128` **不是 Clover BiCGStab 求解器**，
  绝不能当作多 rank 混合精度 BiCGStab 数据或与 `bicg_c128` 比较；L24/L32 r2
  补测与其行均按 Legacy-MG 保留并标注。Kunshan 真正 G40 仅 L24 r1 一档，
  其余格点/多 rank 统一标记 **实测缺口,待补齐**（不重测、不编造）；工作簿
  28 表仅保留真正 G40 同实例对照（full/mixed vs QUDA full/mixed）与 5 行
  缺格状态。AC9R 上早期多 rank G40 实测为 KUPL 端 2-rank smoke（作业 75320465，
  8³×16，full 0.514 s/60 it/9.788e-11 vs mixed 0.405 s/60 it/9.151e-11；
  `logs/v202612090617.txt`）；2026-12-16 CUDA 端也已完成 4-rank L8 验证
  （作业 75876799，`logs/v202612160420.txt`）；Kunshan 多 rank 仍属实测缺口。
  `two_stage_c128` 是另一条 c64 阶段 + c128 抛光路线。
- standalone QCU benchmark 对 c64 的独立残差放宽到 2.44140625e-4；本任务
  仍按严格门 `≤1.05×tol` 判定（其 c64 真残差 6.575e-5 记 FAIL）。
- 每侧报告自己的真残差；`true_residual <= 1.05 × tol` 才是 PASS。
- Solve median 是每个 steady 样本的 max-rank 墙钟再取中位数，**不含**
  gauge/Clover/MG setup；end-to-end 是子进程墙钟，含启动、读场、setup。
- c64 与 c128 的行不能当作“精度等价”的加速比。

## AC9R 2026-12-17 Legacy-MG 小 E 优化（**假 MG 历史错误记录，已彻底剔除；不得再测/引用**）

> **⚠ 2026-12-17 PM 口径限定**：small-E 固定配置是假 MG，没有测量/展示意义，已从
> runner/矩阵/汇总/工作簿/文档彻底删除（旧 02f6a27b aligned 数据仅历史保留）；
> 本节 QUDA 数值为 `QUDA_ENABLE_TUNING=0` tune-off，不是满血 tuned QUDA；
> 对齐 `mg_best` + 满血 tuned QUDA 主数据见 `logs/v202612172050.txt`（第三次纠正/v3）、
> `logs/v202612170959.txt`（v2 历史）、aligned 工作簿 v3 与 benchmark §6.10.1。

在 `logs/v20261216.txt` §0.6 后续中扫描 `--dof 12 E`：L24/L32 小 E 迭代数不变、
setup 降 55–90%，c64 达 QUDA MG 的 1.35–1.45×、c128 L24 1.11×、L32 持平
（1.00×，误差内）；L48 需 E12，c128 仍落后 1.18×、c64 1.12–1.29×。
详见 `logs/v202612170057.txt`、`docs/kunshan_pyquda_pyqucu_benchmark.md` §6.9（历史口径）。

## AC9R 2026-12-16 后续优化负结果（数字不变）

AC9R 5 个缺口行对照与工作簿 sheet 28 静态块以最终库 `d48247b2…`（`5e13ac8e…`
+ 大格点双精度 full 默认对称 odd-Schur，2026-12-17）全部 5 场景复测为准
（作业 75961846/75954769/75954764；L48 r8 c128 full 23 it / 1.23849 s vs QUDA
1.42010 s = 1.15×，原 even-even 1.38025 s 1.03×；full/mixed/c64 范围
1.15–1.78×/1.09–1.24×/1.15–1.27×，**该批 QUDA 为 `QUDA_ENABLE_TUNING=0` tune-off
历史，不是满血 tuned QUDA；对齐 tuned 重测见 aligned 工作簿与 logs/v202612170615.txt**）；工作簿 5 行与生成器静态块
`AC9R_MIXED_FILL` 已同步。晚间在基线之上尝试的
Clover epilogue 融合、MG compact 绑定、多 rank BiCGStab 真残差核验/预触发
因子均实测后退回；显存池评估 standalone steady ≈0、Legacy-MG ≤0.6–4%；MG
小 E 优化见 `logs/v202612170057.txt`，EVEN=0 默认优化见
`logs/v202612170154.txt`。不要重复这些负方向或用非满血 QUDA 对比。

## 环境

见 `skills/pyqcu-env-kunshan/SKILL.md`。要点：PyQUDA 用
`$PYQUDA_VENV/bin/python`（无 torch），PyQCU 用
`/public/home/jiangxy_1/.venv/bin/python`（有 DTK torch）；登录节点无 DCU，
设备运算必须 `sbatch kshdnormal`。

## 2026-12-20：新增运行依赖与 PyQCU 平替实例

- 运行实例新增 `EasyDistillation`（指向上游参考树）与 `lqcd_analysis/` 依赖目录：
  `lqcd_analysis/include/include_phys.py::gamma(n)` 是 16 个 gamma 矩阵的权威约定
  （bit 0..3 依次选 `gamma_x`、`gamma_y`、`gamma_z`、`gamma_t`，index 15 = `gamma_5`）；
  `lqcd_analysis/include/hadspec/include_momentum.py::get_pmodes(Q2)` 是动量模式的
  权威顺序（按 x→y→z 枚举并返回 `[x,y,z]`，调用方解包为 `Pz,Py,Px`）。
- 对照 PyQCU 平替脚本 `runs/main_pion_C2-pyqcu.py`：
  * 只在 shipped `pyqcu` + 这两个 numpy-only 依赖上运行（不 import `pyquda`/`pyqcu.testing`）；
  * 优先从 `refer/huzc/lqcd_analysis`（或 `PYQCU_HUZC_REFER_DIR` / cwd 的
    `refer/huzc`）加载上述 `gamma` 与 `get_pmodes`，与 PyQCU `lattice.gamma` 逐元素
    核对一致后再构造 16 通道收缩；依赖不在当前目录时退化到同约定实现；
  * gauge LIME 读取 → `pyqcu.stout_smear`（torch/cuda/kupl）→ 12 个点源
    `pyqcu.mrhs` 共享 setup 求解（`mrhs_batch` 分组）→
    `pyqcu.get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt`
    组装 12SC → 本地收缩后 MPI 归约/收集时间轴，按参考格式写出每个动量
    `[16,4,4,T,T]` 的 pickle。
