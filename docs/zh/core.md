# 核心功能

PyQCU 的生产主体是根快捷入口背后的原生 `cuda-qcu`（NVIDIA GPU / 海光
DCU）与 `kupl-qcu`（x86_64/aarch64 CPU）实现。所有示例均使用按 rank 切分的
本地张量与统一的 `give -> init -> run -> end` 生命周期。

## `pyqcu.mrhs` — 生产求解器

`pyqcu.mrhs`（别名 `pyqcu.dirac_mrhs`）在四维格点上求解 Clover Dirac 方程。
必需输入：

- `local_fermion_out_list_in_SCxyzt`、`local_fermion_in_list_in_SCxyzt`：
  非空的本地 `[4,3,x,y,z,t]` 张量列表（complex64 或 complex128，与后端
  设备一致）；
- `local_gauge_in_CCDxyzt`：本地规范场 `[3,3,4,x,y,z,t]`；
- `whole_lat_size`、`grid_size`：全局格点尺寸与 MPI 进程网格。

主要生产参数：

| 参数 | 含义 |
|---|---|
| `backend` | `"cuda"`（别名 `"dcu"`）或 `"kupl"`（生产）；`"torch"` 为参考后端 |
| `solver` / `levels` | `"multigrid"` + `levels=2` 为真实 Legacy-MG；`"bicgstab"` + `levels=1` 为独立 Clover BiCGStab |
| `mass` / `kappa`、`csw`、`u_0` | Dirac 算符参数（省略 `kappa` 时按 `1/(2 mass + 8)`） |
| `boundary_phase` 或 `t_boundary` | 四方向 ±1 相位或时间边界符号 |
| `atol`、`acceptance_atol`、`max_iter` | 求解目标与独立验收门 |
| `mrhs_batch` | 列表长度因子；`>1` 时每组共享一次 setup，并在支持时启用原生融合多右端 |
| `dof`、`mg_grid`、`min_size`、`nv_iters`、`nv_tol`、`seed` | Legacy-MG null space 与层级几何 |
| `outer`、`smoother`、`mu_pre`、`mu_post`、`restart`、`coarse_max_iter`、`coarse_tol_factor` | 外层 Krylov 与平滑/粗层控制 |
| `mixed_precision` | `levels=1` 时选择 c128/c64 混合精度 BiCGStab |

生产 MG 配置：

- 真实 Legacy-MG：`solver="multigrid", levels=2, dof=(12, 12),
  mg_grid=(2, 2, 2, 2), outer="fgmres", smoother="mr", mu_pre=0, mu_post=20,
  restart=5, coarse_max_iter=8, coarse_tol_factor=1e5`；
- 混合粗层层级：设置 `PYQCU_MG_COARSE_C64=1`（c128 细层 + c64 粗层）；
  追加 `PYQCU_MG_FINE64=1` 启用 c64 细层平滑镜像；
- 共享 setup 多右端：传入 `mrhs_batch=B` 与 `B` 对本地源/输出；`last_report`
  记录 `native_multi_rhs_kernel`、`fused_multi_rhs_kernel`、
  `native_multi_rhs_scope` 及逐源 `iterations`、`relative_residual` 与
  `converged`；
- 多 rank：每个 MPI rank/设备一个进程，满足 `prod(grid_size) == MPI size`；
  `cuda-qcu` 每 rank 一张设备；两个原生后端均支持多 rank 融合多右端。

`pyqcu.mrhs` 生产路径不使用隐式 MG cache：除非显式传入
`coarse_assets`/`coarse_cache`，两层资产在运行内构建。发布解前应检查
`report["sources"][i]["converged"]` 并用 `pyqcu.matvec` 独立重算真残差。

## `pyqcu.matvec` — 完整 Wilson-Clover dslash

`pyqcu.matvec` 对本地 `[4,3,x,y,z,t]` 张量列表应用完整 Clover Dirac 算符
`(I + T) - (kappa / u_0) D`。`cuda-qcu` 使用设备张量，`kupl-qcu` 使用 CPU
张量；`matvec_batch` 必须整除列表长度。`mass`/`kappa`、`csw`、`u_0`、
`boundary_phase`/`t_boundary`、`whole_lat_size` 与 `grid_size` 共同定义算符
身份。

```python
# docs-skip: requires the native KUPL/CUDA library and matching device tensors
import torch
import pyqcu

lat = (8, 8, 8, 16)
grid = (1, 1, 1, 1)
gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
for direction in range(4):
    for color in range(3):
        gauge[color, color, direction] = 1.0   # replace with rank-local gauge
field = torch.randn((4, 3, *lat), dtype=torch.complex128)
images = [torch.zeros_like(field)]
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=images,
    local_fermion_in_list_in_SCxyzt=[field],
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat, grid_size=grid,
    matvec_batch=1, backend="kupl",   # or backend="cuda"
    mass=-0.277, csw=1.160920226, t_boundary=-1,
)
operator.init()
operator.run()
operator.end()
assert bool(torch.isfinite(images[0]).all())
```

## `pyqcu.stout_smear` — 规范场 stout smearing

`pyqcu.stout_smear` 对本地 `[3,3,4,x,y,z,t]` 规范场列表做 stout smearing：
`nstep`、`rho`、`dir_ignore`（4 表示四维，0..3 表示忽略该方向）与
`staple_convention`（默认 `"quda"`，或 `"legacy"`）；`stout_smear_batch`
整除列表长度。

```python
# docs-skip: requires the native KUPL/CUDA library and matching device tensors
smeared = [torch.zeros_like(gauge)]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=[gauge],
    whole_lat_size=lat, grid_size=grid,
    stout_smear_batch=1, backend="kupl",   # or backend="cuda"
    nstep=1, rho=0.125, dir_ignore=4,
)
smear.init()
smear.run()
smear.end()
assert bool(torch.isfinite(smeared[0]).all())
```

## `pyqcu.laplace_matvec` — 三维规范协变 Laplacian

`pyqcu.laplace_matvec` 对本地 `[3,x,y,z]` 颜色场应用三维规范协变 Laplacian，
空间规范场为 `[3,3,3,x,y,z]`；`whole_lat_size` 为三维（或四维且
`grid_size[3] == 1`）。边界相位语义相同。

```python
# docs-skip: requires the native KUPL/CUDA library and matching device tensors
lat3 = (8, 8, 8)
gauge3 = torch.zeros((3, 3, 3, *lat3), dtype=torch.complex128)
for direction in range(3):
    for color in range(3):
        gauge3[color, color, direction] = 1.0
color_field = torch.randn((3, *lat3), dtype=torch.complex128)
lap_out = [torch.zeros_like(color_field)]
lap = pyqcu.laplace_matvec().give(
    local_fermion_out_list_in_Cxyz=lap_out,
    local_fermion_in_list_in_Cxyz=[color_field],
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="kupl",   # or backend="cuda"
    boundary_phase=(1, 1, 1, 1),
)
lap.init()
lap.run()
lap.end()
assert bool(torch.isfinite(lap_out[0]).all())
```

## `pyqcu.laplace_eigen` — Laplacian 本征对

`pyqcu.laplace_eigen` 计算同一三维协变 Laplacian 的最低（或指定谱段）
本征对。输出是预先分配的本地 `[n_conv,3,x,y,z]`（或 `[3,x,y,z]`）张量列表
`local_laplace_eigen_out_list_in_ECxyz`；可选初始向量放入
`local_laplace_eigen_in_list_in_Cxyz`。控制参数包括 `n_conv`、`ncv`、`tol`、
`atol`、`spectrum`、`max_iter`、`deflation_shift`、`seed` 与
`boundary_phase`；`last_report` 给出各批本征值、真残差与 `converged`。

```python
# docs-skip: requires the native KUPL/CUDA library and matching device tensors
eigen_out = [torch.zeros((2, 3, *lat3), dtype=torch.complex128)]
eigen = pyqcu.laplace_eigen().give(
    local_laplace_eigen_out_list_in_ECxyz=eigen_out,
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=(1, 1, 1, 1),
    laplace_eigen_batch=1, backend="kupl",   # or backend="cuda"
    n_conv=2, ncv=16, tol=1e-8, atol=1e-8,
    spectrum="lowest", max_iter=200, seed=42,
    boundary_phase=(1, 1, 1, 1),
)
eigen.init()
eigen.run()
eigen.end()
assert eigen.last_report["converged"] is True
```

## 生产拓扑与混合精度

- **一进程一 rank 一设备**：多 rank 通过 MPI 表达；单次求解不得在一个
  Python 进程内创建多个 GPU/DCU worker。
- **cuda-qcu**：通过 C++ CUDA/DCU kernel 运行在 NVIDIA GPU 或海光 DCU；
  设备选择 `torch.device("cuda", local_rank)`，配合 `SLURM_LOCALID` 等调度
  变量。
- **kupl-qcu**：通过独立 C++17 MPI+OpenMP 代码运行在 CPU；用
  `OMP_NUM_THREADS` / `KUPL_OMP_THREADS` 控制线程，避免超订。
- **混合精度**为显式选项：`mixed_precision=True` 在 `levels=1` 选择 c128/c64
  混合精度 BiCGStab；`PYQCU_MG_COARSE_C64=1` 选择 c128 细层/c64 粗层
  Legacy-MG，`PYQCU_MG_FINE64=1` 启用 c64 细层平滑镜像。两个原生后端对多
  rank 混合/fine64 MG 实现同一融合多右端路径。
- **fail-closed**：dtype/device 不匹配、奇偶布局本地 L 向长度为奇数、
  `*_batch` 不能整除列表或 `prod(grid_size) != MPI size` 均直接报错，不静默
  回退到其他精度或设备。
