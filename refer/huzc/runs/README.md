# refer/huzc/runs — pion C2 实例（QUDA / QCU）

本目录保留 huzc pion 两点关联函数的 PyQUDA/QUDA 与 PyQCU 参考实例、CPU
数值对照脚本和 L24/L32/L48 sbatch。2026-12-21 起统一采用 **4 个时间片**
（huzc 每时间片 4 spin × 3 color = 12 个点源，L24/L32/L48 每格共 **48 src**）
与 **qcu-tune / 满血 tuned QUDA** 协议；旧 2026-12-20 数据使用的配置缺少
`PYQCU_MG_COARSE_C64/PYQCU_MG_FINE64`、`--tune-solver`、正确 grid/mg-grid 与
4 时间片，仅保留为历史运行证据，**不能**作为「best QCU vs 满血 tuned QUDA」的结论。

| 文件 | 作用 |
|---|---|
| `main_pion_C2-qcu.py` | PyQCU 实例：`pyqcu.mrhs(solver="multigrid")`；支持 `--dtype c64/c128`、`--cpu-gauge`、`--tune-solver/--tune-budget/--tune-repeat/--tune-cache/--tune-force`、`--t-list`、`--mrhs-batch`；每源 `last_report` 输出 `iterations`/独立残差（`applyCloverDiracQcu`）/native log 残差/gate 事件，并在 `mrhs_solve` 后执行残差门控 |
| `main_pion_C2-quda.py` | PyQUDA/QUDA 实例（AC9R torch/HIP；自旋基 `V` 旋转；`--mg-block 2 2 2 2 --nvec 6 --nu-pre 0 --nu-post 8 --enable-tuning`；`--solve-tol` 独立于验收 `--tol`；`--mrhs` 12/1；`--t-list` 4 时间片；`quda_tuning_warmup` 与 `quda_invert` 分阶段记录） |
| `quda_spin_basis_V.json` | 实测 QUDA/PyQCU Wilson 自旋基矩阵 `V`（`P_py = V^dagger P_q V`） |
| `compare_quda_qcu_cpu.py` | CPU-only（NumPy）数值对照：按文件名配对、检查 shape/finite、报告 `rel_l2`/`rel_inf`，`≤rtol` 为 PASS |
| `main_pion_C2-L24-qcu.sbatch`, `main_pion_C2-L32-qcu.sbatch`, `main_pion_C2-L48-qcu.sbatch` | QCU 三档资源 sbatch：L24 1 node×2 tasks×2 DCU（grid `1 1 1 2`，mg `4 4 4 4`）；L32 1 node×4 tasks×4 DCU（grid `1 1 1 4`，mg `4 4 4 4`）；L48 2 nodes×4 tasks×4 DCU/node（8 DCU，`cpus-per-task=4`，grid `2 1 1 4`，mg `4 4 4 4`，`--cpu-gauge`，预涂抹 H5 gauge）；t-list L24/L32 `0 16 32 48`、L48 `0 24 48 72` |
| `main_pion_C2-L24-quda.sbatch`, `main_pion_C2-L32-quda.sbatch`, `main_pion_C2-L48-quda.sbatch` | QUDA 同资源档/t-list sbatch；`QUDA_ENABLE_TUNING=1` + `--enable-tuning --resource-path $OUT_ROOT/quda_tunecache`；`--solve-tol 5e-9`，验收 `--tol 1e-8` |
| `huzc_L24_qcu.log`, `huzc_L24_quda.log`, `huzc_L32_qcu.log`, `huzc_L32_quda.log` | 旧 8-DCU 历史日志（未 tuned/mixed/4-slice；仅历史参考） |
| `huzc_L24_qcu_2dcu_b12.log`, `huzc_L24_qcu_2dcu_b12_4t.log` | 2026-12-21 2-DCU 过渡日志（12-src 与 48-src 未 tuned 基线；不用于 best 结论） |
| `huzc_compare_L24.log/.json`, `huzc_compare_L32.log/.json` | 旧 CPU 数值对照日志与 JSON（对应旧未 tuned 实例） |

## 统一协议（2026-12-21 修订）

- **时间片/源**：L24/L32 用 `--t-list 0 16 32 48`，L48 用 `--t-list 0 24 48 72`；
  每时间片 12 个 spin×color 点源，共 **48 src**。
- **QCU mg_best + tune**：`solver="multigrid"`, `levels=2`, `dof=(12,20)`,
  `mg_grid=(4,4,4,4)`, `nv_iters=3`, `nv_tol=1e-2`, `restart=5`,
  `coarse_max_iter=8`, `coarse_tol_factor=1e9`, `outer="fgmres"`, `smoother="mr"`,
  `mu_pre=0`, `mu_post=20`，随后用 `m.tune_solver` 在真实源上实测 11 个候选
  （`fgmres-mu20/35/24/16/10/8/6/mu6-pre4/mu8-pre4/mu0/bicgstab`）并应用 winner。
  层级 **in-run 构建，无 MG cache**。
  - L24/L32：`PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`（c64 粗层级资产 + c64
    fine mirror，c128 外部解）。
  - L48：`PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=0`（v3 16 GB DCU 边界），
    `--cpu-gauge`，host 侧 patch 内存通过 `cpus-per-task=4` 满足（28→56 GB/node）。
  - solver target `--tol 5e-9`，验收门 `--precise 1e-8`（c128）；脚本逐源检查
    独立残差 `<= precise`，缺失即报错。
- **mrhs_batch 语义（诚实边界）**：`--mrhs-batch 12` 每组 12 源共用一个持久
  `QcuSession`（48 src 共 4 组事务），`--mrhs-batch 1` 每源独立 transaction
  （48 次独立事务）。原生 C++ `applyCloverMultigridQcu` ABI 只接受单 RHS，
  **组内仍逐源调用，没有融合多右端内核**；`last_report` 明确记录
  `native_multi_rhs_kernel=False`、`batch_kernel_granularity="per_source_single_rhs"`。
  两种 batch 数值解应一致（同一求解序列），只能比较分组事务开销差，不能宣称
  多右端批内核加速。
- **满血 tuned QUDA**：`QUDA_ENABLE_TUNING=1`、`pyquda.init(enable_tuning=True)`、
  `--enable-tuning --resource-path $OUT_ROOT/quda_tunecache`；MG 配置
  `--multigrid reference --mg-block 2 2 2 2 --nvec 6 --nu-pre 0 --nu-post 8`；
  c128 外层 double + sloppy/precondition single；`--solve-tol 5e-9` / 验收
  `--tol 1e-8`；tunecache 保留为 tuning 证据；`quda_tuning_warmup` 与
  `quda_invert` 分开计时。

## 运行

```bash
# 在仓库根提交（Slurm 批处理，自动从 SLURM_SUBMIT_DIR 定位 checkout）
sbatch refer/huzc/runs/main_pion_C2-L24-qcu.sbatch
sbatch refer/huzc/runs/main_pion_C2-L24-quda.sbatch
sbatch refer/huzc/runs/main_pion_C2-L32-qcu.sbatch
sbatch refer/huzc/runs/main_pion_C2-L32-quda.sbatch
sbatch refer/huzc/runs/main_pion_C2-L48-qcu.sbatch
sbatch refer/huzc/runs/main_pion_C2-L48-quda.sbatch
# 同一配置的 batch=1 对照（复用 tune cache，不重扫）：
PYQCU_MRHS_BATCH=1 PYQCU_RUN_TAG=qcu_b1 PYQCU_TUNE_FORCE=0 \
  PYQCU_REF_LOG=$PWD/refer/huzc/runs/huzc_L24_qcu_2dcu_b1.log \
  sbatch --export=ALL refer/huzc/runs/main_pion_C2-L24-qcu.sbatch
# QUDA --mrhs 1 对照：
PYQCU_QUDA_MRHS=1 PYQCU_RUN_TAG=quda_mrhs1 \
  PYQCU_REF_LOG=$PWD/refer/huzc/runs/huzc_L24_quda_mrhs1.log \
  sbatch --export=ALL refer/huzc/runs/main_pion_C2-L24-quda.sbatch

# CPU 对照（NumPy）
python refer/huzc/runs/compare_quda_qcu_cpu.py \
  --quda-dir $HOME/PyQCU/data/refer_runs/huzc/L24/quda \
  --qcu-dir  $HOME/PyQCU/data/refer_runs/huzc/L24/qcu
```

## 验证与当前状态

- 2026-12-21 微格验证（作业 76247971，1 node/4 tasks/4 DCU，8³×16，grid
  `2 2 1 1`，coarse_c64+fine64，in-run 无 cache）PASS：
  - FGMRES per-source `iterations=2`、独立残差 `2.089e-7/2.443e-7`（与原生 log
    full relative 一致）；
  - tuned BiCGStab outer `iterations=6`、独立残差 `2.740e-7/2.666e-7`，
    `preconditioner_gate_events=0`；`tune_rank0.json` 已写出；
  - `mrhs_batch=1` vs `2` 同配置解逐位一致（`BATCH_DIFF=0`），墙钟
    `0.8187 s` vs `0.6643 s`。
- 旧 2026-12-20 表中的 8-DCU 结果（huzc L24/L32 QCU/QUDA）是未 tuned、未开
  mixed flags、未 4 时间片的旧协议，不用于「QCU 显著超越满血 QUDA」结论；
  新协议 L24/L32/L48 QCU（batch=12/1）与 QUDA（mrhs=12/1）实测在缺口闭合与
  文档/技能检查完成后执行并更新本文件。
- 已知边界：AC9R 原生 CUDA 纯时间维跨节点 grid `1 1 1 8` 数值错误，本目录
  一律使用 2-DCU/grid1112、4-DCU/grid1114 或跨节点 8-DCU/grid2114（两个分布式轴）。
