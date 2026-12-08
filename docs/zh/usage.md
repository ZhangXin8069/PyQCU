# 生产程序

本页是用户指南的主体：一段完整、可直接运行的多 rank 生产程序。它端到端覆盖
正常生产流程——HDF5 规范场输入、stout 涂抹、Laplace 本征矢源、三种内核上的
Wilson-Clover 求解、独立真残差检查，以及带热点计时的 HDF5/JSON 输出。

程序源文是 [`docs/zh/guide/production.py`](guide/production.py)。把它复制到
任何位置即可运行，不需要仓库中的其他文件。它是 pyquda 风格生产驱动的
PyQCU 对应物：一份程序、一种输入格式、一份报告，覆盖三种内核。

## 运行

原生 CPU 内核，4 个 MPI rank：

```bash
mpirun -np 4 python production.py \
  --kernel kupl-qcu --dtype c64 --device cpu \
  --gauge gauge_32x32x32x64_c64.h5 \
  --lat 32 32 32 64 --grid 2 2 1 1 \
  --mass -0.277 --csw 1.160920226 --tol 1e-9 \
  --solver mg --levels 1 \
  --stout-nstep 1 --stout-rho 0.125 \
  --source laplace-eigen \
  --output solution.h5 --report report.json
```

CUDA/DCU 内核，一个进程一张卡（本示例 1 rank）：

```bash
mpirun -np 1 python production.py \
  --kernel cuda-qcu --dtype c64 --device cuda:0 \
  --gauge gauge_8x8x8x16_c64.h5 \
  --lat 8 8 8 16 --mass 0.05 --csw 1.160920226 \
  --tol 1e-6 --solver bicgstab \
  --stout-nstep 1 --source laplace-eigen \
  --output solution_cuda.h5 --report report_cuda.json
```

Torch 内核（CPU）：

```bash
python production.py --kernel torch-qcu --dtype c64 --device cpu \
  --gauge gauge_8x8x8x16_c64.h5 --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226 --tol 1e-6 \
  --solver mg --levels 2 --dof 12 12 \
  --stout-nstep 1 --source laplace-eigen \
  --output solution_torch.h5 --report report_torch.json
```

省略 `--gauge` 时，程序在 rank 0 生成一个确定性的小规范场并广播。它适合
冒烟测试，不是生产输入。

Slurm 上用 `srun --mpi=pmix -n N` 启动；裸 `srun` 会启动互相独立的单例 MPI
进程。程序会检测这种情况（启动器请求多个任务但 MPI 只有 1 个 rank）并退出，
避免每个进程都写同一个输出文件。

跨内核比较时，把源写一次，给每个内核传同一个 HDF5 文件。独立生成的
`--source laplace-eigen` 可能在简并子空间里选到不同向量，此时解不可比，
尽管各自的独立残差都有效。

`--source laplace-eigen` 在 rank 0 上求解 3D 本征问题并物化完整四维源，
再广播 slab。冒烟测试和中等体积没问题；大体积生产请先把源写成 HDF5，
再传 `--source source.h5`。

## 用户输入

| 选项 | 含义 | 默认 |
|---|---|---|
| `--kernel` | `cuda-qcu`、`kupl-qcu` 或 `torch-qcu` | `torch-qcu` |
| `--dtype` | `c64` 或 `c128` | `c64` |
| `--device` | Torch 设备字符串 | `cpu`；`cuda-qcu` 为 `cuda:<local-rank>` |
| `--gauge` | HDF5 规范场 `[3,3,4,X,Y,Z,T]` | 生成的冒烟测试场 |
| `--source` | `laplace-eigen` 或 HDF5 源 `[4,3,X,Y,Z,T]` | `laplace-eigen` |
| `--lat` | 全局格点 `X Y Z T` | `8 8 8 16` |
| `--grid` | MPI rank 网格 `X Y Z T` | 按 world size 自动导出 |
| `--mass`、`--csw` | Clover 参数（`kappa = 1/(2*mass+8)`） | `0.05`、`1.160920226` |
| `--tol` | 相对求解容差 | `1e-6` |
| `--max-iter` | 迭代预算 | `1000` |
| `--solver` | `auto`、`bicgstab` 或 `mg` | `auto` |
| `--outer` | `auto` 或 `fgmres`（原生 MG） | `auto` |
| `--levels`、`--dof`、`--mg-grid`、`--min-size`、`--restart` | MG 几何与控制 | `--levels`：torch 2 / 原生 1 |
| `--stout-nstep`、`--stout-rho`、`--stout-dir-ignore` | stout 涂抹 | `1`、`0.125`、`4` |
| `--boundary-phase` | 四方向边界相位 | `1 1 1 -1` |
| `--output`、`--report` | HDF5 解与 JSON 报告 | `<output-dir>/solution.h5`、`report.json` |

`--solver auto` 表示 `torch-qcu` 用 Legacy-MG，`kupl-qcu`/`cuda-qcu` 用原生
BiCGStab。原生多级 MG 需要生产 worker 构建的粗层 cache；本样例在原生端支持
`--solver mg --levels 1`，即原生单层 legacy 路径。`--outer fgmres` 设置原生
qcu-mg 外层模式；已弃用的多重网格外层模式不被接受。

## 输入输出格式

HDF5 数据集 `data`，时空维最后四轴，规范 `xyzt` 序：

| 对象 | 形状 | dtype |
|---|---|---|
| 规范场 | `[3, 3, 4, X, Y, Z, T]` | complex64/128 |
| 源 | `[4, 3, X, Y, Z, T]` | complex64/128 |
| 解 | `[4, 3, X, Y, Z, T]` | 与求解精度相同 |

JSON 报告包含：

* `status`：`PASS`/`FAIL`，退出码 0/1；`SKIP` 与退出码 2 表示请求的原生
  内核不存在、没有产生测量；
* `kernel`、`solver`、`dtype`、`device`、`mass`、`csw`、`kappa`、`tol`；
* `iterations`、`converged`、`true_residual`、`acceptance`；
* `timers_seconds`：`read_gauge`/`generate_gauge`、`stout_smear`、`source`、
  `solve`、`residual`、`write_solution`、`total`；
* MPI 几何（`lattice`、`grid`、`local_lattice`、`local_starts`）；
* 原生库路径与 SHA-256，以及相关环境变量。

权威残差始终用最终精度的 Torch 算符重算：

```text
||D x - b|| / ||b||
```

求解器递推残差只是停机诊断。c64 求解无法突破可表示地板
`max(10*tol, 2048*eps32) ≈ 2.44e-4`；生产容差请用 c128。

## 多右端项（MRHS）

同一个算符要解多个源时，不要为每个源重建 gauge/Clover setup。把批量交给
[`guide/mrhs.py`](guide/mrhs.py)，它用
`pyqcu.solver.solve_mrhs_shared`：一次 setup，然后逐右端项求解，并为每个源
用独立 Torch 算符重算真残差。

```bash
python mrhs.py --kernel kupl-qcu --dtype c128 --device cpu \
  --lat 8 8 8 16 --mass 0.05 --csw 1.160920226 --tol 1e-6 \
  --batch 4 --source random --stout-nstep 1 \
  --output mrhs_solution.h5 --report mrhs_report.json
```

程序同时运行顺序基线（每个源重新 setup），报告 `setup_seconds`、
`shared_total_seconds`、`sequential_total_seconds`、`speedup`，以及逐 RHS 的
`residual`/`iterations`。所有残差都是
`||D x_i - b_i|| / ||b_i||`，由独立的最终精度 Torch 算符重算，而不是求解器
递推残差。

单节点实测（`8^3x16`、c128、mass 0.05、B=4）：

| 内核 | 共享 setup | 顺序 | 加速 | 逐 RHS 残差 |
|---|---:|---:|---:|---|
| kupl-qcu | 3.331 s | 3.773 s | 1.133x | 2.7e-8 … 7.2e-8 |
| torch-qcu | 67.900 s | 68.222 s | 1.005x | 8.9e-7 … 9.8e-7 |

共享与顺序解在 KUPL 上相对差 `8.5e-16`，Torch 上逐位相同。Torch 的 setup
相对求解很便宜，所以收益小；原生端的 runtime/Clover 构建才是较大的固定
开销。在很小的 `4^3x8` c64 CUDA 档上，设备/Clover setup 占主导
（shared 0.285 s vs sequential 0.202 s，该尺寸仅 0.71x），因此共享 setup
应视为大体积或已有 cache 层级的优化。Torch 端若需要真正的批量递推，也可
直接用 `pyqcu.solver.solve_mrhs`（块 BiCGStab）；默认不用它，是因为 CPU
上批量收缩仍要做 `B` 倍浮点运算。

输出是批量 HDF5 数据集 `[batch, spin, color, X, Y, Z, T]`，一个文件保存
全部右端项。

```{literalinclude} guide/mrhs.py
:language: python
```

## 完整程序

```{literalinclude} guide/production.py
:language: python
```
