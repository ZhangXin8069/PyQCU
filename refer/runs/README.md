# refer/runs — 多 rank PyQCU 简单示例

本目录留下 **12 个独立 `pyqcu` 示例脚本**、对应的 **12 个同名 sbatch 脚本**，
以及本环境实跑日志 `logs/`：

```
多 rank（4 ranks, grid 1 2 2 1）
× {cuda-qcu, kupl-qcu}
× {point, wall, laplace-eigen}
× {multigrid, bistabcg}
× stout-smear × complex128
```

文件为 `mpi4_{cuda|kupl}_{point|wall|laplace_eigen}_{multigrid|bistabcg}.{py,sbatch}`。
示例输出数据文件不记录在 `runs/` 中（写到仓库 `data/tmp/refer-runs/`）。

## 示例约定

- **无 CLI**：参数集中在 `.py` 顶部预设块（与 RTD 示例形式一致）。
- **统一格点**：`lat_size=(8,16,16,16)`、`grid_size=(1,2,2,1)`、4 ranks、
  `gauss_gauge`（sigma=0.12）、`stout_smear`（1×0.125, dir_ignore=4）、
  `complex128`、`mass=0.05`、`csw=1.160920226`、`boundary_phase=(1,1,1,-1)`。
- **gauge**：默认 `pyqcu.gauss_gauge`；只保留两行注释的 LIME/HDF5 导入替代
  代码；所有规范场均先经 `pyqcu.stout_smear`。
- **源与传播子约定**：
  - `point` / `wall` 按 **refer/huzc** 约定：`S*C=12` 个源（每个
    `(spin,color)` 一个场；point 为 `[0,0,0,0]` 单位源，wall 为 `t=0` 单位源），
    `mrhs_batch=12`；求解后调用
    `pyqcu.get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt`
    拼接，再由
    `pyqcu.save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT`
    转化/保存为全局 `[12,4,3,X,Y,Z,T]` 的 `data/tmp/refer-runs/<script>.npy`。
  - `laplace-eigen` 按 **refer/sush** 约定：`eigen_count=2`（E≥2），源数为
    `S*E*T = 4*2*16 = 128`；对每个时间片用 10×0.12 stout 本征规范场上的
    `pyqcu.laplace_eigen` 求最低 `E=2` 个本征向量（`ncv=300, tol=1e-6`），
    对每个源时间 `t`、源本征 `e` 构造 4 个 spin-diagonal 源，`mrhs_batch=8`；
    求解后对每个源时间 `t` 调用
    `pyqcu.get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt`
    与
    `pyqcu.save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE`
    保存 `[T,4,4,E_sink,E_source] = [16,4,4,2,2]` 的
    `data/tmp/refer-runs/<script>_tXXX.npy`（共 16 个文件）。
- **matvec 独立检验**：所有源对应的解都用 `pyqcu.matvec` 重算独立残差并断言
  `<= acceptance_atol`（1e-8），同时检查逐源 `converged`（MG 另检查
  `preconditioner_gate_events == 0`）。
- **耗时统计**：每个根门面调用通过 `run_stage()` 打印 `init`/`run` 耗时
  （`gauss_gauge`、`stout_smear`、`laplace_eigen`、`mrhs`、`matvec`），
  传播子根辅助函数调用打印 `propagator save: ...s`。
- **`bistabcg` 硬性约定**：默认混合精度 BiCGStab（`mixed_precision=True`，
  断言 `KUPL_CLOVER_MIXED=1` 或 `PYQCU_CLOVER_BISTABCG_MIXED=1`）。
- **L24 生产**：脚本 docstring/注释说明使用两行注释中的 LIME/HDF5 导入，
  并设 `mass=-0.277`、`atol=5e-9` 等。

## sbatch 用法

sbatch 保持简单：只加载环境并用 `mpirun -np 4 python <脚本>.py`（不含 `srun`）：

```bash
cd refer/runs
sbatch mpi4_cuda_point_multigrid.sbatch
```

日志默认写到 `refer/runs/logs/<script>-<jobid>.log`（本环境实跑 12 份日志已保存）。

## 实际运行结果（L8, gauss-gauge, E=2）

12 个脚本全部实跑 PASS（`squeue -u $USER` 为空），每作业 1 node / 4 tasks /
2 CPU per task；cuda-qcu `--gres=dcu:4`，kupl-qcu `--gres=dcu:1`：

| backend | source | solver | sources | job | Elapsed | max independent residual |
|---|---|---|---:|---|---|---:|
| cuda | point | multigrid | 12 | 76330359 | 00:01:27 | 1.929e-09 |
| cuda | point | bistabcg (mixed) | 12 | 76331441 | 00:00:13 | 4.801e-09 |
| cuda | wall | multigrid | 12 | 76330488 | 00:00:30 | 5.452e-09 |
| cuda | wall | bistabcg (mixed) | 12 | 76330499 | 00:00:13 | 6.114e-09 |
| cuda | laplace-eigen | multigrid | 128 | 76331572 | 00:02:26 | 6.104e-09 |
| cuda | laplace-eigen | bistabcg (mixed) | 128 | 76331632 | 00:00:51 | 6.189e-09 |
| kupl | point | multigrid | 12 | 76330775 | 00:02:40 | 3.301e-09 |
| kupl | point | bistabcg (mixed) | 12 | 76330537 | 00:00:44 | 4.992e-10 |
| kupl | wall | multigrid | 12 | 76330911 | 00:02:49 | 4.539e-09 |
| kupl | wall | bistabcg (mixed) | 12 | 76330565 | 00:00:41 | 5.914e-10 |
| kupl | laplace-eigen | multigrid | 128 | 76332013 | 00:16:53 | 4.907e-09 |
| kupl | laplace-eigen | bistabcg (mixed) | 128 | 76331666 | 00:06:55 | 6.194e-10 |

- 运行日志：`refer/runs/logs/<script>-<jobid>.log`（12 个）。
- 输出数据文件（不记录在 `refer/runs/`）：`data/tmp/refer-runs/`
  - point / wall（refer/huzc 12SC）：8 个 `<script>.npy`，全局形状
    `[12,4,3,8,16,16,16]` complex128；
  - laplace-eigen（refer/sush tSSEE）：4 组 × 16 个 `<script>_t000.npy ... _t015.npy`，
    全局形状 `[16,4,4,2,2]` complex128。
- 注意：`gauss_gauge` 在 CUDA 与 KUPL 使用不同 RNG，同 seed 两侧不是同一规范场。
