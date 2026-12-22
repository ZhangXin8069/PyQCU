# refer/runs — 多 rank PyQCU 实际运行脚本

本目录留下 **12 个独立 `pyqcu` 运行脚本**及其 **12 个 sbatch 脚本**，
矩阵维度为：

```
多 rank（4 ranks, grid 2 2 1 1）
× {cuda-qcu, kupl-qcu}
× {point, wall, laplace-eigen}
× {multigrid, bistabcg}
× stout-smear（1 步, rho=0.125, dir_ignore=4）
× complex128
```

共 2×3×2×1×1 = **12** 组，每组一个独立的 `.py`（不共享 helper 模块）
和一个同名 `.sbatch`：

| Source \ Backend+Solver | `cuda-qcu` multigrid | `cuda-qcu` bistabcg | `kupl-qcu` multigrid | `kupl-qcu` bistabcg |
|---|---|---|---|---|
| point | `mpi4_cuda_point_multigrid.*` | `mpi4_cuda_point_bistabcg.*` | `mpi4_kupl_point_multigrid.*` | `mpi4_kupl_point_bistabcg.*` |
| wall | `mpi4_cuda_wall_multigrid.*` | `mpi4_cuda_wall_bistabcg.*` | `mpi4_kupl_wall_multigrid.*` | `mpi4_kupl_wall_bistabcg.*` |
| laplace-eigen | `mpi4_cuda_laplace_eigen_multigrid.*` | `mpi4_cuda_laplace_eigen_bistabcg.*` | `mpi4_kupl_laplace_eigen_multigrid.*` | `mpi4_kupl_laplace_eigen_bistabcg.*` |

## 硬性约定

- **`bistabcg` 即默认混合精度 BiCGStab**：脚本传
  `solver="bistabcg"`（规范化为 `bicgstab`）且 `levels=1`、
  `mixed_precision=True`，并在 `init()` 后断言
  `PYQCU_CLOVER_BISTABCG_MIXED=1`（cuda-qcu）或
  `KUPL_CLOVER_MIXED=1`（kupl-qcu）。所有字段为 complex128。
- 所有规范场除 `--gauge lime` 导入分支外均由 `pyqcu.gauss_gauge` 生成
  （**含奇偶压缩的规范实现**，输出规范 `[3,3,4,x,y,z,t]`）；所有规范场
  （含 LIME 导入）均先经 `pyqcu.stout_smear` 涂抹后才作为 `gauge` 使用。
- 每个脚本顶部集中预设 `BACKEND`/`SOURCE_KIND`/`SOLVER_KIND`/`LAT_SIZE`/
  `GRID_SIZE`/`GAUGE_MODE`/`GAUSS_SIGMA`/`SEED`/`STOUT_*`/`ATOL` 等参数，
  并支持命令行覆盖。
- `laplace-eigen` 源遵循 refer/sush 约定：在 raw gauge 另做 10 步
  `rho=0.12, dir_ignore=4` 的 `pyqcu.stout_smear`，取 `t0=0` 空间切片
  （`grid_size[3] == 1`），用 `pyqcu.laplace_eigen`（`ncv=300`,
  `tol=atol=1e-6`, `spectrum="lowest"`）求最低本征向量并归一化，源仅
  `spin=0, t=0` 非零。

## 实际运行（L8, gauss-gauge）

默认脚本实际运行配置：L8 `lat=(8,16,16,16)`，`grid=(2,2,1,1)`，4 MPI
ranks，`gauss_gauge` `sigma=0.12`，`stout_smear` 1×0.125 dir_ignore=4，
`mass=0.05`，`csw=1.160920226`，`boundary_phase=(1,1,1,-1)`，c128，
`atol=acceptance_atol=1e-8`；Legacy-MG `levels=2, dof=(12,12),
mg_grid=(2,2,2,2), fgmres/mr, mu_pre=0, mu_post=20`。独立真残差用根
`pyqcu.matvec` 重算。

提交方式（仓库根目录）：

```bash
mkdir -p data/tmp/refer-runs/slurm
sbatch refer/runs/mpi4_cuda_point_multigrid.sbatch
```

12 个脚本全部已在 AC9R `xahdtest` 实跑（1 node / 4 tasks / 2 CPU per task；
cuda-qcu `--gres=dcu:4`，kupl-qcu `--gres=dcu:1`），全部 **PASS**，逐源报告
见 `data/tmp/refer-runs/<script>_<jobid>.json`，日志在
`data/tmp/refer-runs/slurm/`：

| backend | source | solver | job | Elapsed | it | independent residual |
|---|---|---|---|---:|---:|---:|
| cuda | point | multigrid | 76325400 | 00:00:29 | 12 | 2.6127e-09 |
| cuda | point | bistabcg (mixed) | 76325419 | 00:00:11 | 82 | 8.6891e-09 |
| cuda | wall | multigrid | 76325425 | 00:00:16 | 14 | 5.7762e-09 |
| cuda | wall | bistabcg (mixed) | 76325444 | 00:00:10 | 94 | 6.1259e-09 |
| cuda | laplace-eigen | multigrid | 76325447 | 00:00:20 | 14 | 3.2523e-09 |
| cuda | laplace-eigen | bistabcg (mixed) | 76325459 | 00:00:17 | 100 | 7.9794e-09 |
| kupl | point | multigrid | 76325381 | 00:01:13 | 9 | 1.9779e-09 |
| kupl | point | bistabcg (mixed) | 76325462 | 00:00:18 | 82 | 4.1570e-10 |
| kupl | wall | multigrid | 76325475 | 00:01:14 | 10 | 5.4207e-09 |
| kupl | wall | bistabcg (mixed) | 76325522 | 00:00:18 | 82 | 1.1270e-09 |
| kupl | laplace-eigen | multigrid | 76325581 | 00:01:12 | 10 | 7.0831e-09 |
| kupl | laplace-eigen | bistabcg (mixed) | 76325697 | 00:00:20 | 89 | 9.7034e-10 |

注：`gauss_gauge` 在 CUDA 与 KUPL 使用不同 RNG，同 seed 两侧不是同一规范场；
因此 `laplace-eigen` 本征值两侧不同（cuda λ≈4.2478e-3，kupl λ≈1.9649e-4）
属预期，不是跨端对照量。`multigrid` 行 `preconditioner_gate_events==0`。

## L24 lime-gauge 调用注释

每个 `.py` 文件头 docstring 和每个 `.sbatch` 顶部/`PY_ARGS` 处都保留了
L24 生产调用注释（未实际执行；L8 gate 默认不读 LIME）：

```bash
mpirun -np 4 python refer/runs/<script>.py \
    --lat 24 24 24 64 --grid 2 2 1 1 --gauge lime \
    --lime $HOME/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime \
    --mass -0.277 --csw 1.160920226 \
    --atol 5e-9 --acceptance-atol 1e-8 --max-iter 5000 \
    --stout-nstep 1 --stout-rho 0.125 --stout-dir-ignore 4 \
    [--dof 12 20 --mg-grid 4 4 4 4 --mu-pre 0 --mu-post 20 \
     --coarse-max-iter 8 --coarse-tol-factor 1e9]   # multigrid scripts only
```

L24 的 c128 Legacy-MG 生产层级如需混合粗层/fine64 镜像，按仓库约定另设
`PYQCU_MG_COARSE_C64=1` 与 `PYQCU_MG_FINE64=1`（脚本注释中已注明）。
