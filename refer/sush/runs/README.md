# refer/sush/runs — perambulator 实例（QUDA / QCU）

本目录保留 sush 全 perambulator（`tSSEE`，输出
`[T, spin_out, spin_in, eigen_sink, eigen_source]`）的 QUDA/PyQUDA 与 PyQCU
平替实例；同一实例支持真实 L24（`cfg_9950`）与 L32（`cfg_11000`）格点。

| 文件 | 作用 |
|---|---|
| `perambulator.beta6.41_mu-0.2334_ms-0.2030_L64x128.async-quda.py` | PyQUDA/QUDA 实例（AC9R 使用 torch/HIP；源 `V`、解 `V†` 自旋基旋转；支持 `--multigrid reference/none`；本地 L24/L32 sbatch 用 `--multigrid none`） |
| `perambulator.beta6.41_mu-0.2334_ms-0.2030_L64x128.async-qcu.py` | PyQCU 平替实例（只依赖 shipped `pyqcu`；支持 `--backend torch/kupl/cuda`、单 `--eigen-file` 或按时间 eigen 目录） |
| `quda_spin_basis_V.json` | 实测 QUDA/PyQCU Wilson 自旋基矩阵 `V` |
| `compare_quda_qcu_cpu.py` | CPU-only（NumPy）一致性对照脚本（shape/finite/相对 L2 与 max 范数） |
| `perambulator.beta6.41_mu-0.2334_ms-0.2030_L64x128.async-quda.sh` | 原用户提供的远程 sush 集群 QUDA 启动脚本（保留原样） |
| `perambulator.async-L24-{qcu,quda}.sbatch`, `perambulator.async-L32-{qcu,quda}.sbatch` | L24/L32 实际运行 sbatch：2 节点×4 tasks×4 DCU、grid `2 2 2 1`、`ulimit -c 0` |
| `sush_L24_{qcu,quda}.log`, `sush_L32_{qcu,quda}.log` | 真实运行日志（gauge_load、stout_smear、eigen_load、mrhs_init/load_gauge、mrhs_solve/quda_invert、contraction、save_perambulator 全阶段计时及摘要 JSON） |
| `sush_compare_L24.log/.json`, `sush_compare_L32.log/.json` | CPU 数值一致性对照日志与 JSON |

## 运行

```bash
sbatch refer/sush/runs/perambulator.async-L24-qcu.sbatch
sbatch refer/sush/runs/perambulator.async-L24-quda.sbatch
sbatch refer/sush/runs/perambulator.async-L32-qcu.sbatch
sbatch refer/sush/runs/perambulator.async-L32-quda.sbatch

python refer/sush/runs/compare_quda_qcu_cpu.py \
  --quda-dir $HOME/PyQCU/data/refer_runs/sush/L24/quda/light/9950 \
  --qcu-dir  $HOME/PyQCU/data/refer_runs/sush/L24/qcu/light/9950
# 当前实例范围：--t-list 0 --source-range 0 --eigen-file-time 0（eigen0 单基）
```

## 终态实测结果（2026-12-20，AC9R 2 节点 × 4 DCU = 8 ranks，grid `2 2 2 1`）

| 实例 | Slurm 作业 | Elapsed | 求解/总耗时 | 迭代与残差 | CPU 对照 (`rel_l2` / `rel_inf`) |
|---|---|---|---|---|---|
| sush L24 QCU | 76235612 | 1:11 | 53.607 s / 61.123 s | 4 源迭代 751–803 | `2.393e-9` / `2.234e-9` **PASS** |
| sush L24 QUDA | 76236800 | 1:03 | 41.645 s / 43.132 s | 4 源 BiCGStab 791 it，residual 2.81e-9–9.39e-9 | 同上（`sush_compare_L24.log/.json`） |
| sush L32 QCU | 76236998 | 2:06 | 97.857 s / 113.624 s | 4 源迭代 992–1039 | `3.246e-9` / `3.804e-9` **PASS** |
| sush L32 QUDA | 76237320 | 1:45 | 81.919 s / 85.582 s | 4 源 BiCGStab 1045 it，residual 5.09e-9–9.67e-9 | 同上（`sush_compare_L32.log/.json`） |

分阶段耗时（秒，日志 `sush_L{24,32}_{qcu,quda}.log` 的 `*_REF_TIMING_SUMMARY`）：
- L24 QCU：`gauge_load 1.729`, `stout_smear 0.232`, `eigen_load 0.006`,
  `mrhs_init 0.397`, `mrhs_solve 53.607`, `contraction 5.117`, `save 0.021`。
- L24 QUDA：`pyquda_init 5.054`, `gauge_load 0.691`, `stout_smear 0.383`,
  `load_gauge 0.115`, `eigen_load 0.053`, `quda_invert 41.645`,
  `contraction 0.223`, `save 0.010`。
- L32 QCU：`gauge_load 8.403`, `stout_smear 0.639`, `eigen_load 0.047`,
  `mrhs_init 1.499`, `mrhs_solve 97.857`, `contraction 5.029`, `save 0.017`。
- L32 QUDA：`pyquda_init 4.982`, `gauge_load 2.010`, `stout_smear 0.656`,
  `load_gauge 0.180`, `eigen_load 0.006`, `quda_invert 81.919`,
  `contraction 0.589`, `save 0.209`。

注意事项同 `refer/huzc/runs/README.md`：使用空间跨节点 grid `2 2 2 1`（避免
AC9R 原生 CUDA 纯时间跨节点切分的数值错误）；QUDA torch/HIP 后端；c128 MG 用
double 外层 + single sloppy/precondition；输出默认写
`$HOME/PyQCU/data/refer_runs/sush/<LAT>/{quda,qcu}/light/<conf>/`。
