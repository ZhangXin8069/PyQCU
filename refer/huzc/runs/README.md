# refer/huzc/runs — pion C2 实例（QUDA / QCU）

本目录保留 huzc pion 两点关联函数的 QUDA/PyQUDA 与 PyQCU 平替实例，供后续
用户按 L24/L32 真实格点复现数值一致性与关键阶段耗时：

| 文件 | 作用 |
|---|---|
| `main_pion_C2-quda.py` | PyQUDA/QUDA 实例（AC9R 使用 torch/HIP backend；默认读取相邻 `quda_spin_basis_V.json` 做自旋基旋转；输出 `[16,4,4,T,T]` pickle 与阶段计时） |
| `main_pion_C2-qcu.py` | PyQCU 平替实例（只依赖 shipped `pyqcu` 与 `lqcd_analysis` 的 gamma/get_pmodes 约定；支持 `--backend torch/kupl/cuda`） |
| `quda_spin_basis_V.json` | 实测 QUDA/PyQCU Wilson 自旋基矩阵 `V`（`P_py = V^dagger P_q V`；sush 实例源乘 `V`、解乘 `V^dagger`） |
| `compare_quda_qcu_cpu.py` | CPU-only（NumPy）数值一致性对照脚本：按文件名配对、检查 shape/finite、报告 `rel_l2`/`rel_inf`，`≤rtol` 为 PASS |
| `main_pion_C2-L24-qcu.sbatch`, `main_pion_C2-L24-quda.sbatch` | L24 真实输入（`cfg_9950`）2 节点×4 tasks×4 DCU 跨节点实例，grid `2 2 2 1`，`ulimit -c 0`；QUDA 本地实例用 `--multigrid none`（规避空间 grid 下 QUDA 固定 geo-block 几何不匹配并减少 setup） |
| `main_pion_C2-L32-qcu.sbatch`, `main_pion_C2-L32-quda.sbatch` | L32 真实输入（`cfg_11000`）同上资源与 grid |
| `huzc_L24_qcu.log`, `huzc_L24_quda.log`, `huzc_L32_qcu.log`, `huzc_L32_quda.log` | 真实运行日志（包含 `PYQCU_REF_STAGE_TIMING` / `QUDA_REF_STAGE_TIMING` 与 `*_REF_TIMING_SUMMARY` 逐阶段耗时：gauge_load、stout_smear、gamma_phase_setup、mrhs_init/load_gauge、quda_invert 或 mrhs_solve、propagator_assemble、contraction、save） |
| `huzc_compare_L24.log/.json`, `huzc_compare_L32.log/.json` | CPU 数值一致性对照实例日志与 JSON 结果 |

## 运行

```bash
# 在仓库根提交（Slurm 批处理，自动从 SLURM_SUBMIT_DIR 定位 checkout）
sbatch refer/huzc/runs/main_pion_C2-L24-qcu.sbatch
sbatch refer/huzc/runs/main_pion_C2-L24-quda.sbatch
sbatch refer/huzc/runs/main_pion_C2-L32-qcu.sbatch
sbatch refer/huzc/runs/main_pion_C2-L32-quda.sbatch

# CPU 对照（默认输出目录为 $HOME/PyQCU/data/refer_runs/huzc/<LAT>/{quda,qcu}）
python refer/huzc/runs/compare_quda_qcu_cpu.py \
  --quda-dir $HOME/PyQCU/data/refer_runs/huzc/L24/quda \
  --qcu-dir  $HOME/PyQCU/data/refer_runs/huzc/L24/qcu
# 当前实例范围：--t-list 0 --mom 0（12 源/格点，LIME 原始场经 1 次 stout 0.125 dir_ignore=4）
```

注意事项：
（终态实测结果与资源台账见本节末尾）

## 终态实测结果（2026-12-20，AC9R 2 节点 × 4 DCU = 8 ranks，grid `2 2 2 1`）

| 实例 | Slurm 作业 | Elapsed | 求解/总耗时 | 迭代与残差 | CPU 对照 (`rel_l2` / `rel_inf`) |
|---|---|---|---|---|---|
| huzc L24 QCU | 76236069 | 2:31 | 133.638 s / 140.738 s | 12 源迭代 574–700 | `3.635e-8` / `3.133e-8` **PASS** |
| huzc L24 QUDA | 76236614 | 1:43 | 77.291 s / 81.912 s | 12 源 BiCGStab 669 it，residual 1.49e-9–9.16e-9 | 同上（`huzc_compare_L24.log/.json`） |
| huzc L32 QCU | 76237615 | 4:27 | 247.029 s / 256.533 s | 12 源迭代 806–932 | `4.536e-8` / `3.737e-8` **PASS** |
| huzc L32 QUDA | 76238239 | 4:40 | 192.319 s / 253.740 s | 12 源 BiCGStab 936 it，residual 1.67e-9–7.20e-9 | 同上（`huzc_compare_L32.log/.json`） |

分阶段耗时（秒，日志 `huzc_L{24,32}_{qcu,quda}.log` 的 `*_REF_TIMING_SUMMARY`）：
- L24 QCU：`gauge_load 0.667`, `stout_smear 0.238`, `gamma_phase_setup 0.041`,
  `mrhs_init 0.493`, `mrhs_solve 133.638`, `propagator_assemble 0.0022`,
  `contraction 5.612`, `mrhs_end 0.00007`, `pickle_save 0.011`。
- L24 QUDA：`pyquda_init 4.976`, `gauge_load 0.668`, `stout_smear 0.379`,
  `load_gauge 0.115`, `gamma_phase_setup 0.062`, `quda_invert 77.291`,
  `propagator_assemble 2.849`, `contraction 0.513`, `pickle_save 0.021`。
- L32 QCU：`gauge_load 1.985`, `stout_smear 0.296`, `gamma_phase_setup 0.068`,
  `mrhs_init 0.645`, `mrhs_solve 247.029`, `propagator_assemble 0.0046`,
  `contraction 6.470`, `mrhs_end 0.00007`, `pickle_save 0.0064`。
- L32 QUDA：`pyquda_init 4.967`, `gauge_load 1.409`, `stout_smear 0.531`,
  `load_gauge 0.166`, `gamma_phase_setup 0.0044`, `quda_invert 192.319`,
  `propagator_assemble 57.724`, `contraction 1.567`, `pickle_save 0.0060`。

多卡跨节点请使用空间切分 `grid=2 2 2 1`。在当前 AC9R 原生 CUDA 上，纯时间维
  跨节点切分 `grid=1 1 1 8` 的 QCU 解与单节点 grid4 参考相差 ~0.38（cuda/torch
  stout 路径相同，非 smearing 问题），因此本目录实例统一采用已验证的空间切分
  （QCU grid2221 与 grid4 单节点 propagator 相对差 `1.71e-16`）。
- `-quda.py` 在 AC9R 上使用 PyQUDA torch/HIP 后端（CuPy 与当前 DTK 不兼容）；
  QUDA 未启用 double MG，因此 c128 MG 采用外层 double + sloppy/precondition
  单精度（与 `pyqcu/testing/quda/benchmark_quda_lime_mpi.py` 一致）。
- LIME/eigen 数据路径默认读取 `$HOME/data` 与 `$HOME/PyQCU/data/{l24,l32}-prod`；
  可用 `PYQCU_LIME_DIR`、`PYQCU_PROD_DATA_ROOT`、`PYQCU_REF_OUT_ROOT` 覆盖。
