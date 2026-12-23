# refer/huzc/runs — pion C2 实例（QUDA / QCU）

本目录保留 huzc pion 两点关联函数的 PyQUDA/QUDA 与 PyQCU 参考实例、CPU
数值对照脚本和 L24/L32/L48 sbatch。2026-12-21 起统一采用 **4 个时间片**
（huzc 每时间片 4 spin × 3 color = 12 个点源，L24/L32/L48 每格共 **48 src**）
与 **qcu-tune / 满血 tuned QUDA** 协议；旧 2026-12-20 数据使用的配置缺少
`PYQCU_MG_COARSE_C64/PYQCU_MG_FINE64`、`--tune-solver`、正确 grid/mg-grid 与
4 时间片，仅保留为历史运行证据，**不能**作为「best QCU vs 满血 tuned QUDA」的结论。

| 文件 | 作用 |
|---|---|
| `main_pion_C2-qcu.py` | PyQCU 实例：统一 `pyqcu.mrhs`；支持 `--solver multigrid|bicgstab`、`--source-type point|wall`、`--dtype c64/c128`、`--cpu-gauge`、`--tune-solver/--tune-budget/--tune-repeat/--tune-cache/--tune-force`、`--t-list`、`--mrhs-batch`、`--skip-postprocess`、`--source-count 1..12`（小于 12 需同时 `--skip-postprocess`，用于 T7/T8 L48 暂时妥协）（`PYQCU_SOLVER=... sbatch` 选择 solver；`--no-tune-solver` 用于 standalone；日志含每源 `source_seconds`）；每源 `last_report` 输出 `iterations`/`relative_residual`（优先 native full residual gate，缺失时回退 `applyCloverDiracQcu` 独立残差）/gate 事件，并在 `mrhs_solve` 后执行残差门控 |
| `main_pion_C2-quda.py` | PyQUDA/QUDA 实例（AC9R torch/HIP；自旋基 `V` 旋转；`--source-type point|wall`；`--solver auto|bicgstab|mg`、`--sloppy-precision auto|single|double`、`--levels`、`--smoother auto|mr|cg|cagcr`；`--mg-block 2 2 2 2 --nvec 6 --nu-pre 0 --nu-post 8 --enable-tuning`；`--solve-tol` 独立于验收 `--tol`；`--mrhs` 6/12/1；`--t-list` 4 时间片；`--skip-postprocess`、`--source-count 1..12`（T7/T8 L48 暂时妥协，跳过传播子组装/收缩/保存并只解前 N 个 spin*color 分量）；`quda_tuning_warmup` 与 `quda_invert` 分阶段记录） |
| `quda_spin_basis_V.json` | 实测 QUDA/PyQCU Wilson 自旋基矩阵 `V`（`P_py = V^dagger P_q V`） |
| `compare_quda_qcu_cpu.py` | CPU-only（NumPy）数值对照：按文件名配对、检查 shape/finite、报告 `rel_l2`/`rel_inf`，`≤rtol` 为 PASS |
| `main_pion_C2-L24-qcu.sbatch`, `main_pion_C2-L32-qcu.sbatch`, `main_pion_C2-L48-qcu.sbatch` | QCU 三档资源 sbatch：L24 1 node×2 tasks×2 DCU（grid `1 1 1 2`，mg `4 4 4 4`）；L32 1 node×4 tasks×4 DCU（grid `1 1 1 4`，mg `4 4 4 4`）；L48 2 nodes×4 tasks×4 DCU/node（8 DCU，`cpus-per-task=4`，grid `2 1 1 4`，mg `4 4 4 4`，`--cpu-gauge`，预涂抹 H5 gauge）；t-list L24/L32 `0 16 32 48`、L48 `0 24 48 72` |
| `main_pion_C2-L24-quda.sbatch`, `main_pion_C2-L32-quda.sbatch`, `main_pion_C2-L48-quda.sbatch` | QUDA 同资源档/t-list sbatch；`QUDA_ENABLE_TUNING=1` + `--enable-tuning --resource-path $OUT_ROOT/quda_tunecache`；`--solve-tol 5e-9`，验收 `--tol 1e-8` |
| `huzc_L24_qcu.log`, `huzc_L24_quda.log`, `huzc_L32_qcu.log`, `huzc_L32_quda.log` | 旧 8-DCU 历史日志（未 tuned/mixed/4-slice；仅历史参考） |
| `huzc_L24_qcu_2dcu_b12.log`, `huzc_L24_qcu_2dcu_b12_4t.log` | 2026-12-21 2-DCU 过渡日志（12-src 与 48-src 未 tuned 基线；不用于 best 结论） |
| `huzc_compare_L24.log/.json`, `huzc_compare_L32.log/.json` | 旧 CPU 数值对照日志与 JSON（对应旧未 tuned 实例） |
| `huzc_L24_qcu_mg_new_b12.log`, `huzc_L24_qcu_mg_new_b1.log`, `huzc_L24_qcu_bicg_*.log`, `huzc_L24_qcu_bicg_mixed_b1_t0.log` | 2026-12-21 新库（`63a5b648…`）L24 2-DCU MG/standalone BiCGStab batch 扫描与混合精度单源结果 |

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
- **mrhs_batch 语义（2026-12-21 05:xx 融合入口更新）**：`--mrhs-batch 12`
  每组 12 源共用一个持久 `QcuSession`（48 src 共 4 组事务），`--mrhs-batch 1`
  每源独立 transaction（48 次独立事务）。CUDA 组用
  `applyCloverMultigridPreconditionerInitQcu` 初始化一次持久原生
  `LatticeCloverMultigrid` 对象，c128 两层混合层级（`PYQCU_MG_COARSE_C64=1`）
  的 `batch>1` 组走 CUDA-only `applyCloverMultigridMultiRhsQcu` 融合多右端入口：
  每个原生 tile（默认 `PYQCU_MRHS_TILE=4`）用融合 Wilson/Clover/fine64-MR/
  FGMRES/向量/点积、批量 Wilson halo send/recv、compact 块对角 Clover 与批量
  带保护粗层 BiCGStab（批量点积/向量/宽 stencil dslash/批量 halo）一次求解多个 RHS；
  `last_report` 记 `native_multi_rhs_kernel=True`、
  `batch_kernel_granularity="fused_multi_rhs_kernel"`、`native_rhs_tile` 与
  `native_multi_rhs_scope`。`PYQCU_MRHS_FUSED=0` 或不支持配置回退逐源
  `applyCloverMultigridGroupSolveQcu`（`native_multi_rhs_kernel=False`、
  `batch_kernel_granularity="per_source_single_rhs"`）；`batch=1` 仍逐源
  `applyInitQcu/applyCloverMultigridQcu/applyEndQcu`。小格 2-rank 融合 smoke
  76257421 PASS（见 `skills/pyqcu-env-ac9r/SKILL.md`）；L24 融合 batch=12 作业
  76257495 记录见 `logs/v20261221.txt`。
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
- **2026-12-21 L24 QCU 实测（新协议，4 时间片 48 src，2 DCU）**：
  - `mrhs_batch=12` 作业 76252789（`COMPLETED`, Elapsed `00:06:46`, 1 node/2 tasks/
    2 DCU/2 CPU，grid `1 1 1 2`，mg `4 4 4 4`，c128 + coarse-c64/fine64，in-run
    无 cache；fresh tune 76.925 s，11 候选 winner `fgmres-mu8`，mrhs_init 94.731 s）：
    4 片 solve 34.236 / 35.655 / 35.573 / 35.013 s（合计 140.478 s；36–42 it，
    native full residual 3.61e-9–5.47e-9，全 <= 1e-8；`PYQCU_REF_MEM` tsrc0
    before 8,577,699,840 → after_solve 8,577,679,360 → after_tsrc 8,550,277,120，
    之后稳定到 8,550,137,856，无逐片增长）；输出 `data/refer_runs/huzc/L24/qcu_b12_v4`，日志
    `huzc_L24_qcu_2dcu_b12_tuned_v4.log`。
  - `mrhs_batch=1` 作业 76253022（`COMPLETED`, Elapsed `00:04:28`, 同资源档，
    tune cache 命中 `fgmres-mu8` cached=True searched=False，mrhs_init 93.575 s）：
    4 片 solve 37.171 / 38.159 / 37.702 / 37.258 s（合计 150.289 s；36–42 it，
    residuals 3.55e-9–5.57e-9；48 次逐源独立事务）；输出
    `data/refer_runs/huzc/L24/qcu_b1_v4`，日志
    `huzc_L24_qcu_2dcu_b1_tuned_v4.log`。
  - batch=12 比 batch=1 solve 合计少 9.81 s（约 6.5%，0.20 s/源），来自每组持久
    `LatticeCloverMultigrid` 对象/缓冲与 session 复用（仍为单 RHS 求解，无融合
    多右端内核）；两份 C2 pickle 相对差 `rel_l2=2.96e-9`、`rel_inf=3.62e-9`。
- **2026-12-21 L24 QUDA 2-DCU 尝试记录（必须连同资源档读）**：
  - `mrhs=12` 作业 76253327（`FAILED`, Elapsed `00:03:45`, 2 CPU/1 node/
    2 DCU）在 `load_gauge 182.541 s` 成功后第一次 MG warmup 求解
    `hipMalloc failed ... 21233664`（local `24×24×24×32`，c128 MG 多 RHS
    workspace 超出 16 GB DCU；`MPI_ABORT`）；因此 2-DCU 档**没有**
    QUDA mrhs=12 结果，不能伪称。
  - `mrhs=1` 首次尝试 76253445（`OUT_OF_MEMORY`, Elapsed `00:11:13`）：
    solve 成功（tsrc=0 12 个单源 GCR 7.8–10.5 s，true residual 4.77e-9–4.96e-9，
    warmup 149.116 s，load_gauge 8.781 s），但 host 侧 spin-basis 整块
    einsum 约 5.4 GB/rank 被 Slurm OOM kill；已改 chunk=8192 原地分块
    （`maxdiff=0.0`）。
  - `mrhs=1` 重试 **76253809**（`COMPLETED`, Elapsed `00:10:35`, 2 CPU/
    1 node/2 DCU, step MaxRSS `2,203,176K`）：load_gauge 8.946 s、
    warmup 117.776 s，4 片 `quda_invert` 117.735/113.501/117.178/111.770 s
    （合计 **460.184 s**），propagator_assemble 4.08–4.14 s，contraction
    1.53–1.56 s，total 611.086 s；每个单源 GCR 171–233 it，true residual
    4.77e-9–4.96e-9；tunecache 600 行（sha256 e2a0d1ec…）。
  - CPU 对照：QUDA mrhs1 vs QCU `qcu_b12_v4` `rel_l2=2.919631e-8`,
    `rel_inf=3.249185e-8` PASS；vs QCU `qcu_b1_v4`
    `rel_l2=2.929816e-8`, `rel_inf=3.252359e-8` PASS（compare JSON 见
    `huzc_compare_L24_quda_mrhs1_vs_qcu_b12.json` / `_b1.json`）。注意 QUDA
    mrhs=12 在该 2-DCU 档 GPU OOM（76253327），不能伪称 QUDA batch=12 对照；
    solve 总时 QCU batch12 140.478 s / batch1 150.289 s vs QUDA mrhs1
    460.184 s（算法迭代与 batch 档位不同，需按绝对墙钟/配置记录）。
  - 旧 2026-12-20 表中的 8-DCU 结果（huzc L24/L32 QCU/QUDA）是未 tuned、未开
    mixed flags、未 4 时间片的旧协议，不用于「QCU 显著超越满血 QUDA」结论。
- **2026-12-21 L32 QCU 4-DCU 记录（grid `1 1 1 4`，mg `4 4 4 4`，c128 外层 +
  coarse-c64/fine64，无 MG cache）**：
  - 首次 batch=12 作业 76254197（`COMPLETED`, Elapsed `00:07:58`, 1 node/
    4 tasks/4 CPU/4 DCU）数据作废：tsrc=0 solve 120.285 s 有效，但
    tsrc=16/32/48 返回 `iters=1`、`relative_residual=nan`，C++ 日志
    `Final res: 0 / full relative: inf`。
  - 调试作业 76254828（t-list 0/16，tsrc0 成功 82.835 s）、76254934（仅
    tsrc16 成功 80.740 s，42–76 it）、76255062（source/compact 总和正确仍
    复现 NaN）定位为原生 mixed fine64 预处理跨 CUDA stream 竞态：
    `fine64_pre_smooth`/`fine64_post_smooth` 与外层 stream 无同步，且
    `fine64_mr_inplace` 对自身 `fine64_r` 自拷贝。修复见
    `cpp/cuda/qcu/include/lattice_clover_multigrid.h`：先同步
    `set_ptr->stream`，所有 memset/cast/MR 工作放到 `fine64_set->stream`
    并在返回前同步，去掉自拷贝；重建库 sha256
    `960a39fa7c497978aacc8a4ff8a7804cf8e00efbe2e54fa85e5da51268965050`。
  - 修复后验证作业 **76255954**（`COMPLETED`, Elapsed `00:06:17`, 1 node/
    4 tasks/4 CPU/4 DCU，t-list `0 16`，cache winner `fgmres-mu8-pre4`）：
    mrhs_init 183.085 s；tsrc0 solve 61.299 s（39–44 it，residual
    3.61e-9–5.52e-9），tsrc16 solve 60.834 s（39–42 it，4.13e-9–5.36e-9），
    contraction 7.499/1.683 s，RC=0；日志
    `huzc_L32_qcu_4dcu_streamfix_v5.log`。**L32 完整 4 时间片 batch=12/
    batch=1 对照、L32 QUDA、L48 QCU/QUDA 尚未完成**（旧 76254197 作废）。
- **历史 mrhs 分组边界（2026-12-21 04:33 纠正；05:xx 起融合入口更新见上）**：
  上述 L24 batch=12/batch=1 数据用的是**融合前**的持久 `QcuSession`/原生
  `LatticeCloverMultigrid` 对象复用路径，每次 native 求解仍为单 RHS 内核；
  L24 batch=12 比 batch=1 solve 合计少 9.81 s（约 6.5%）来自对象/session
  生命周期开销，不是融合内核加速。2026-12-21 05:xx 已新增并接入真实融合
  多右端内核 `applyCloverMultigridMultiRhsQcu`（fine Wilson/Clover、fine64 MR、
  FGMRES/向量/点积按 tile 融合；早期版本粗层逐 RHS，已由后续补全取代）；融合路径的 L24
  实测与旧基线比较见 `logs/v20261221.txt` 与 `skills/pyqcu-env-ac9r/SKILL.md`。
- **2026-12-21 融合内核补全最终实测（库 `1f64cd47…`）**：批量粗层 BiCGStab
  修复小 rho 回退后真正执行（批量 dslash/halo/dots/向量）；批量 halo
  send/recv 覆盖细层 Wilson；compact 块对角 Clover 接入 MG fine/fine64；
  `#pragma optimize(5)` 置前与 unroll 修复 fused 内核代码生成。L24 2-DCU t0
  （12 single-component point sources，固定 LIME cfg9950）：MG mu10 b4 solve
  **22.110 s**（旧 26.109 s，-15.3%，iters 33–35，residual 3.92e-9–5.16e-9
  PASS，job 76267676，Elapsed 2:16）；完整 48-source 4 片 MG mu10 b12 solve
  21.658/22.427/22.647/22.040 s 合计 **88.771 s**（旧同配置 105.015 s，
  **-15.5%**，job 76267917，Elapsed 3:25，iters 33–37，residual
  3.60e-9–5.59e-9 PASS）；standalone fused b4 t0 solve **66.495 s**（旧 fused
  81.505 s，-18.4%，旧非融合 71.292 s，job 76267765，Elapsed 1:28，iters
  571–729，residual 6.17e-9–9.19e-9 PASS）；完整 48-source 4 片 standalone
  fused b4 solve 66.553/67.479/66.937/67.398 s 合计 **268.368 s**（job
  76268052，Elapsed 4:51，旧非融合完整 282.185 s，-4.9%）。2-rank/4-rank 多轴
  smoke 与 standalone smoke PASS。
- **2026-12-21 融合多右端内核实现与 L24 实测（历史 v9，库 `b24c…`）**：
  - 代码：CUDA-only `applyCloverMultigridMultiRhsQcu`（`mrhs_multigrid.cu` +
    `lattice_clover_mrhs_kernels.h`/`_ext.h`，库 sha256
    `b24c302443e8ca8fd035db78576f43585bd85776a13ad8c67e34172386aa477b`）；
    `pyqcu.mrhs` CUDA c128 两层混合层级 `mrhs_batch>1` 路由到该入口（默认
    `PYQCU_MRHS_TILE=4`，`PYQCU_MRHS_FUSED=0` 关闭）；融合 tile 内
    Wilson/Clover/fine64 MR/FGMRES/向量/点积，以及批量粗层 BiCGStab
    向量/点积更新（逐列粗 dslash/halo 走既有路径；breakdown/非 8 迭代回退
    逐 RHS `mixed_solve_typed`）；报告 scope
    `fine_wilson_clover_fine64_mr_fgmres_vector_ops_fused;coarse_bicgstab_vector_dots_batched_dslash_halo_per_column`。
  - 2-rank 正确性 smoke 76257421（grid1112，lat 8x8x8x32，batch=4，coarse-c64
    +fine64）：两次运行 iterations=3，fused residual 2.51–2.71e-10 vs 基线
    2.64–3.11e-10，解 `rel_l2` 9.8e-11–1.8e-10 PASS；墙钟 0.398 vs 0.826 s。
  - L24 2-DCU 4 时间片 48-src 融合 batch=12 作业 **76258312**
    （`COMPLETED`, Elapsed 00:04:12, 1 node/2 tasks/2 CPU/2 DCU，grid 1112，
    mg 4444，c128+coarse-c64+fine64，in-run 无 MG cache，tune cache
    `fgmres-mu8`）：4 片 solve **32.708 / 34.152 / 32.993 / 33.295 s**
    合计 **133.148 s**（36–42 it，native full residual 3.60e-9–5.57e-9，
    均 <=1e-8）；融合前同配置旧分组基线 76252789 solve 合计 140.478 s
    （34.236/35.655/35.573/35.013 s）→ 融合 solve 少 7.330 s，约
    **1.055× / +5.2%**；输出 `data/refer_runs/huzc/L24/qcu_fused_b12_v9`，
    日志 `refer/huzc/runs/huzc_L24_qcu_2dcu_fused_b12_v9.log`。中间优化前
    融合 v8（76258177）solve 合计 148.598 s，已被 v9 取代；同库 batch=1
    对照作业 76258404 的最终结果记录在 `logs/v20261221.txt`。**该加速仅为
    L24 2-DCU 的 solve 阶段实测；L32/L48 融合与单 rank 融合仍待实测。**
- 已知边界：AC9R 原生 CUDA 纯时间维跨节点 grid `1 1 1 8` 数值错误，本目录
  一律使用 2-DCU/grid1112、4-DCU/grid1114 或跨节点 8-DCU/grid2114（两个分布式轴）。
- **参考脚本显存生命周期（2026-12-21 实测修正）**：QCU 脚本复用一份
  rank-local 12-source `fields_in/fields_out`（4 个时间片与 tune 共用，
  `_prepare_source` 清除上一片点源），每片 contraction 后
  `del local_prop` + `torch.cuda.empty_cache()`；QUDA 脚本每片后
  `del prop, local_prop` + `torch.cuda.empty_cache()`。此外 QUDA 的
  spin-basis 变换按 site chunk=8192 原地分块（整块 1 GiB 级 einsum 在
  2-DCU local 24^3×32 上每 rank ~5 GB host 临时量，作业 76253445 触发
  Slurm `OUT_OF_MEMORY`；分块与整块 `maxdiff=0.0`）。此前的 per-slice
  新建字段/传播子与 tune 张量同时驻留会让 PyTorch caching allocator 占住
  DCU 显存、原生 C++ `cudaMallocAsync` 无法复用，在 tsrc=1 触发 OOM；
  QCU 日志新增 `PYQCU_REF_MEM stage=... free=... total=...` 记录每片显存。

### 2026-12-21 新库 L24 2-DCU solver/batch 实测与打包修复（`63a5b648…`）

同一 L24 实例（`grid 1 1 1 2`，mg `4 4 4 4`，c128+coarse-c64+fine64，in-run 无
MG cache，tune cache `data/refer_runs/huzc/L24/qcu_tune.json` winner `fgmres-mu10`）：

| 配置 | solve 结果（48 src 4 片或标注 t0） | 说明 |
|---|---|---|
| MG fused batch=12（作业 76262256，1 node/2 tasks/2 CPU/2 DCU，Elapsed 00:03:43） | 25.700/26.510/26.768/26.037 = **105.015 s** | it 33–37，残差 3.58e-9–5.59e-9 PASS，`native_rhs_tile=4` |
| MG batch=1（作业 76262435，同资源，Elapsed 00:04:22） | 36.088/37.031/36.648/36.621 = **146.389 s** | it 33–39，残差 3.42e-9–5.54e-9 PASS |
| MG t0 batch 扫描 | b2=27.126、b3=26.454、b4=26.109、b6=25.920、b12=25.700 s（b1=36.088） | 12-src t0；B≥4 后饱和 |
| standalone c128 BiCGStab 非融合 batch=12 | 4 片 solve 合计 **282.185 s**（t0=71.292 s） | it 574–749，残差门 PASS；旧库/新库基线一致 |
| standalone c128 fused BiCGStab t0 | b2=81.709、b3=80.395、b4=81.505、b6=82.679、b12=84.999 s | 新入口 `applyCloverBistabCgMultiRhsQcu`，residual PASS；本协议下 ~0.83–0.87× 基线 |
| mixed-precision standalone BiCGStab batch=1 t0（作业 76263304，Elapsed 00:01:19） | 每源 3.987–6.883 s（中位 4.681，mean 4.911；sum 58.935 s） | it 582–791（中位 679），残差 4.16e-9–9.19e-9 PASS；比同库 c128 单源 t0 sum 71.146 s 快 1.207× |

- **mrhs 批处理加速（MG）** = 146.389/105.015 = **1.394×（+39.4%）**；旧 v9
  （133.148 s / 1.106×，库 `b24c…`）为历史，已由 halo overlap 新版取代。
- **MG vs standalone** 48-src solve = 105.015/282.185 = **2.69×**（算法对照，
  与 batching 加速分开报告）；standalone fused 尚无正加速，不得混写。
- 打包构建修复：CUDA `.cu` 不显式 `#include <algorithm>`（NVIDIA nvcc +
  GCC 12.4 `stl_algo.h` 解析失败）并加 `CMAKE_CUDA_STANDARD 11`；PyPI 0.3.1
  不可变，需新 release。


## 2026-12-22 L32 4-DCU 补测与矩阵口径

- QUDA 混合精度 BiCGStab（`--solver bicgstab --sloppy-precision single --mrhs 6`，
  作业 76337374，日志 `huzc_L32_quda_bicg_mixed_m6_040.log`）：48 src 纯 solve
  179.218 s（total 304.273 s），true residual 4.75e-10–4.99e-9，CPU 对照 PASS；
  原单一 QUDA MG 参考 697.550 s 并非最优；QUDA MG 配置扫描作业 76337906 正在
  `data/refer_runs/huzc/L32/quda_mg_sweep_040/` 逐档运行。
- 完整测试矩阵（任务书 `logs/v20261222.txt` §27.4）要求 QUDA/QCU × c128 ×
  wall/point/laplace-eigen × stout × L24/L32/L48 × 默认 MG/best MG/混合
  BiCGStab，QCU 统一 `pyqcu.mrhs` 且测试 `mrhs_batch=1,4,8,12`（超显存跳过）。
