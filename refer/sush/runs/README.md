# refer/sush/runs — perambulator 实例（QUDA / QCU）

本目录保留 sush 全 perambulator（`tSSEE`，输出
`[T, spin_out, spin_in, eigen_sink, eigen_source]`）的 QUDA/PyQUDA 与 PyQCU
平替实例；同一实例支持真实 L24（`cfg_9950`）、L32（`cfg_11000`）与 L48
（`cfg_7000`，预涂抹 H5 gauge + `eigvec_L48_t0_c128.npy`）格点。
2026-12-21 起统一按 **4 个时间片**、tuned/mixed 协议更新脚本与 sbatch；旧
2026-12-20 数据是未 tuned/未开 mixed flags/单时间片配置，仅作历史记录，不能
作为 best QCU vs 满血 tuned QUDA 结论。

| 文件 | 作用 |
|---|---|
| `perambulator_L24_L32-quda.py` | PyQUDA/QUDA 实例（AC9R torch/HIP；源 `V`、解 `V†` 自旋基旋转；`--mg-block 2 2 2 2 --nvec 6 --nu-pre 0 --nu-post 8 --enable-tuning`；`--solve-tol` 独立于 `--tol`；支持 `--skip-postprocess`、`--source-count 1..4`（T7/T8 L48 暂时妥协，跳过 contraction/save，小于 4 需同时 `--skip-postprocess`）；支持 `--t-list` 与 `--eigen-file`（省略 `--eigen-file-time` 时同一空间本征矢复制到所有 t）） |
| `perambulator_L24_L32-qcu.py` | PyQCU 平替实例（只依赖 shipped `pyqcu`；支持 `--backend torch/kupl/cuda`、`--dtype c64/c128`、`--cpu-gauge`、`--tune-solver/--tune-budget/--tune-repeat/--tune-cache/--tune-force`、`--mrhs-batch`、`--skip-postprocess`（T7/T8 L48 暂时妥协，跳过 contraction/save）；每源 `last_report` 输出 `iterations`/`relative_residual`（native full residual gate 优先，缺失时回退独立 `applyCloverDiracQcu` 残差）并在 `mrhs_solve` 后过残差门） |
| `quda_spin_basis_V.json` | 实测 QUDA/PyQCU Wilson 自旋基矩阵 `V` |
| `compare_quda_qcu_cpu.py` | CPU-only（NumPy）一致性对照脚本（shape/finite/相对 L2 与 max 范数） |
| `perambulator_remote_original.sh` | 原用户提供的远程 sush 集群 QUDA 启动脚本（保留原样） |
| `perambulator-{L24,L32,L48}-{qcu,quda}.sbatch` | 三档资源 sbatch：L24 1 node×2 tasks×2 DCU（grid `1 1 1 2`）；L32 1 node×4 tasks×4 DCU（grid `1 1 1 4`）；L48 2 nodes×4 tasks×4 DCU/node（8 DCU，`cpus-per-task=4`，grid `2 1 1 4`，H5 预涂抹 gauge + `--cpu-gauge`）；t-list L24/L32 `0 16 32 48`、L48 `0 24 48 72`；`ulimit -c 0` |
| `sush_L24_{qcu,quda}.log`, `sush_L32_{qcu,quda}.log` | 旧单时间片/未 tuned 历史日志（仅供历史参考） |
| `sush_compare_L24.log/.json`, `sush_compare_L32.log/.json` | 旧 CPU 数值一致性对照日志与 JSON |

## 统一协议（2026-12-21 修订）

- **时间片/源**：4 个源时间片（L24/L32 `0 16 32 48`，L48 `0 24 48 72`）；每个
  时间片 1 个源本征矢 × 4 个 spin 场（每场 3 color 分量，共 48 个 spin-color
  分量）。本地仅保存 t=0 空间本征矢，sbatch 省略 `--eigen-file-time`，按测试
  约定把该空间本征矢复制到所有 t（QCU/QUDA 一致），文档与日志明示。
- **QCU mg_best + tune**：`solver="multigrid"`, `levels=2`, `dof=(12,20)`,
  `mg_grid=(4,4,4,4)`, `nv_iters=3`, `nv_tol=1e-2`, `restart=5`,
  `coarse_max_iter=8`, `coarse_tol_factor=1e9`；`m.tune_solver` 实测 11 候选；
  in-run 构建层级，**无 MG cache**。L24/L32 开
  `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`；L48 开 `COARSE_C64=1`,
  `FINE64=0`、`--cpu-gauge`、`cpus-per-task=4`。solver target `--tol 5e-9`，
  验收 `--acceptance-tol 1e-8`；逐源独立残差门控。
- **满血 tuned QUDA**：`QUDA_ENABLE_TUNING=1`、`pyquda.init(enable_tuning=True)`、
  `--enable-tuning --resource-path $OUT_ROOT/quda_tunecache`；`--mg-block 2 2 2 2
  --nvec 6 --nu-pre 0 --nu-post 8`，c128 double 外层 + single sloppy/precondition；
  `--solve-tol 5e-9`，验收 `--tol 1e-8`；`quda_tuning_warmup` 分开计时。
- **mrhs_batch 语义（2026-12-21 融合入口更新）**：`--mrhs-batch 4` 每组 4 个
  spin 源共用一个持久 `QcuSession`，`--mrhs-batch 1` 每源独立 transaction；
  原生 CUDA 组初始化一次持久原生 `LatticeCloverMultigrid` 对象。c128 两层混合
  层级（`PYQCU_MG_COARSE_C64=1`）的 `batch>1` 组走 CUDA-only
  `applyCloverMultigridMultiRhsQcu` 融合多右端入口（默认 `PYQCU_MRHS_TILE=4`；
  融合 Wilson/Clover/fine64-MR/FGMRES/向量/点积；粗层仍按活跃 RHS 求解），
  `last_report` 记 `native_multi_rhs_kernel=True`、`native_multi_rhs_scope`；
  `PYQCU_MRHS_FUSED=0` 或不支持配置回退逐源
  `applyCloverMultigridGroupSolveQcu`（`native_multi_rhs_kernel=False`）。历史
  “shared setup vs fresh-per-source” 数字仍只表示 setup 摊销。

## 运行

```bash
sbatch refer/sush/runs/perambulator-L24-qcu.sbatch
sbatch refer/sush/runs/perambulator-L24-quda.sbatch
sbatch refer/sush/runs/perambulator-L32-qcu.sbatch
sbatch refer/sush/runs/perambulator-L32-quda.sbatch
sbatch refer/sush/runs/perambulator-L48-qcu.sbatch
sbatch refer/sush/runs/perambulator-L48-quda.sbatch

python refer/sush/runs/compare_quda_qcu_cpu.py \
  --quda-dir $HOME/PyQCU/data/refer_runs/sush/L24/quda/light/9950 \
  --qcu-dir  $HOME/PyQCU/data/refer_runs/sush/L24/qcu/light/9950
```

## 验证状态

- 微格验证（作业 76247971）覆盖：mixed coarse-c64/fine64、`m.tune_solver` 11 候选
  与 cache、FGMRES/BiCGStab 每源 `iterations`/独立残差、`mrhs_batch=1 vs 2`
  分组会话（解一致、事务墙钟差）。大格 4 时间片 L24/L32/L48 实测尚未产生；
  原生 mixed fine64 跨 stream 竞态已于 2026-12-21 修复（库 sha256
  `960a39fa7c497978aacc8a4ff8a7804cf8e00efbe2e54fa85e5da51268965050`），
  L32 huzc 两时间片验证作业 76255954 通过（详见 `refer/huzc/runs/README.md`）。
- **mrhs 诚实边界（2026-12-21）**：融合前路径只复用持久 `QcuSession`/CUDA
  持久原生 `LatticeCloverMultigrid`，每次求解仍单 RHS 内核
  （`native_multi_rhs_kernel=False`）；2026-12-21 05:xx 起 CUDA c128 两层混合
  层级已接入真实融合多右端 `applyCloverMultigridMultiRhsQcu`（fine 核融合，
  粗层逐 RHS）；报告必须保留实际 `native_multi_rhs_kernel`、scope 与 tile，
  不得把旧 shared-setup 2× 或对象复用差写成融合内核加速。sush 4 时间片大格
  融合实测尚未执行。
- 旧 2026-12-20 表格（2 节点×4 DCU、grid 2 2 2 1、单时间片、未 tuned/未 mixed）
  仅作历史，不能用于新协议结论。
- **参考脚本显存生命周期（2026-12-21 实测修正）**：QCU perambulator 脚本复用
  一份 rank-local 4-spin `fields_in/fields_out`（每个 `(t, eigen)` 只清零并
  写点源，不重复分配），每步 contraction 后释放 `local_partial` 并
  `torch.cuda.empty_cache()`；QUDA 脚本每个 `(t, eigen)` 后释放 `solution`
  并清缓存，避免相邻源两份 multi-source 解同时占用 16 GiB DCU。


## 2026-12-22 矩阵扩展（进行中）

- 任务书 `logs/v20261222.txt` §27.4 定义完整矩阵：QUDA/QCU × c128 ×
  wall/point/laplace-eigen × stout × L24(2rank)/L32(4rank)/L48(8rank) ×
  默认 MG/best MG/混合 BiCGStab；QCU 统一 `pyqcu.mrhs` 并测试
  `mrhs_batch=1,4,8,12`（超显存跳过；sush 单任务 4 spin 场时仅 1/4 整除
  4，8/12 需跨任务分组扩展）。
- 本目录驱动已扩展：`perambulator_L24_L32-qcu.py` 支持
  `--solver multigrid|bicgstab`、`--mixed-precision`；
  `perambulator_L24_L32-quda.py` 支持 `--solver auto|bicgstab|mg`、
  `--levels`、`--sloppy-precision`、`--smoother`。

### 多 rank / batch 语义补充

- `perambulator_L24_L32-qcu.py` 的 `--mrhs-batch` 支持 1/4（单任务 4 spin
  场）以及 8/12（跨 `(t,eigen)` 任务分组，batch>4 时把全部任务作为一个
  multi-RHS source 列表交给 `pyqcu.mrhs`，按尾批语义记录
  `mrhs_solve[tasks=all]` 与 `batch_sizes`）；所有后端与配置都必须满足
  多 rank 完整支持要求。
