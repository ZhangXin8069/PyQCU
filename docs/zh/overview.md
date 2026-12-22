# 概括

本文档描述 PyQCU 0.5.1。PyQCU 在四维格点上提供格点 QCD Dirac 算子与求解器。对外公开的 Python 用户端口
只有直接导出在 `pyqcu` 根上的快捷入口：

- 六个四段式生产门面：`pyqcu.mrhs`（`dirac_mrhs`）、`pyqcu.matvec`
  （`dirac_matvec`）、`pyqcu.laplace_matvec`、`pyqcu.laplace_eigen`、
  `pyqcu.stout_smear`、`pyqcu.gauss_gauge`（`GaussGauge`）；
- 根生产辅助函数：`pyqcu.get_*` 与 `pyqcu.save_*`，覆盖布局转换、
  LIME/HDF5/NPY 读写、源构造、边界相位、自旋基、本征列表、perambulator 与
  propagator。

内部子模块与原生绑定属于实现细节，不作为用户端口。

## 生产后端

| 后端 | 目标硬件 | 实现 | 定位 |
|---|---|---|---|
| `cuda-qcu` | NVIDIA GPU / 海光 DCU | C++ CUDA/DCU kernel + Cython 桥 | **生产主体** |
| `kupl-qcu` | x86_64 / aarch64 CPU | 独立 C++17 MPI + OpenMP 库 | **生产主体** |
| `torch-qcu` | CPU / NVIDIA GPU / 昇腾 NPU | PyTorch/CANN | 参考对照、CPU/可移植检查与兼容回退 |

`cuda-qcu` 与 `kupl-qcu` 实现同一套 52 项原生 C ABI（52/0 全对等，包含
tagged transition-stencil 构建器），两者均支持多 rank 融合多右端内核、
c128/c64 混合粗层层级与 fine64 镜像。生产运行时一个 Python 进程对应一个
MPI rank 与一张设备；分布式并行通过 `grid_size` 与进程间 MPI 表达。

## 根 API 契约

六个门面共享同一生命周期：

1. `give(...)` 按引用保存调用方拥有的输入/输出张量与参数（不复制张量）；
2. `init()` 打开原生层级/会话；
3. `run()` 按当前输入/输出列表执行并原地写入输出张量；
4. `end()` 释放中间资源与原生资源，不释放调用方张量。

输入输出张量均为**按 rank 切分后的本地张量**：规范场 `[3,3,4,x,y,z,t]`，
费米子 `[4,3,x,y,z,t]`；`whole_lat_size` 为全局 `[X,Y,Z,T]`，`grid_size` 为
进程网格 `[Gx,Gy,Gz,Gt]`，其乘积必须等于 MPI communicator 大小。批量选项
（`mrhs_batch`、`matvec_batch`、`stout_smear_batch` 等）必须整除列表长度；
列表可在 `init()` 与 `end()` 之间替换。

## 生产范围

- `pyqcu.mrhs`：真实 Legacy 多重网格（`solver="multigrid"`、`levels=2`、
  FGMRES + MR 平滑、in-run setup、无 MG cache）与独立 Clover BiCGStab
  （`solver="bicgstab"`、`levels=1`），支持共享 setup 多右端与混合精度，
  在 `cuda-qcu` 与 `kupl-qcu` 上可用。
- `pyqcu.matvec`：完整 Wilson-Clover dslash；`pyqcu.laplace_matvec`：三维
  规范协变 Laplacian；`pyqcu.laplace_eigen`：多批 Laplacian 本征对；
  `pyqcu.stout_smear`：多规范场 stout smearing；`pyqcu.gauss_gauge`：三端
  确定性多场 Gaussian SU(3) 规范场生成（原生后端内部奇偶压缩，输出规范
  `[3,3,4,x,y,z,t]` 完整布局）。
- 根生产辅助函数负责 rank 分块、格式转换、源构造、收缩计算以及
  HDF5/LIME/NPY 输出。

## 生产基线（L32，4 DCU）

输入：LIME cfg11000，格点 `32x32x32x64`，grid `1 1 1 4`（本地
`32x32x32x16`），1 节点 4 rank / 4 DCU，mass `-0.277`，csw `1.160920226`，
`t_boundary=-1`，c128 + `PYQCU_MG_COARSE_C64=1` + `PYQCU_MG_FINE64=1`，
48 个源，solver target `5e-9`，验收门 `1e-8`，无 MG cache。每组均通过独立
真残差门与 CPU 解对照（与 QUDA 的 `rel_l2` 为 5.0e-8–5.5e-8）。

| 组 | solve 时间 (s) | 迭代数 | 独立真残差 | 相对 tuned QUDA |
|---|---:|---:|---|---:|
| 默认 MG（`fgmres`+`mr`，`mu_post=20`） | 187.456 | 35–39 | 1.745e-9–2.719e-9 | 3.72× |
| best MG（`fgmres-mu10`） | 166.915 | 43–56 | 1.751e-9–2.823e-9 | 4.18× |
| 混合精度 BiCGStab | 475.194 | 856–1156 | 2.962e-9–4.841e-9 | 1.47× |
| tuned QUDA MG（`--mrhs 1`） | 697.550（invert） | 253–297 | 4.791e-9–4.996e-9 | 1× |

墙钟数字依赖补页记录的硬件、输入与环境身份；比较前必须逐项核对配置与输入。

## 文档结构

- 快速开始 — 安装与一次 `pyqcu.mrhs` 生产求解。
- 核心功能 — `cuda-qcu` / `kupl-qcu` 生产门面与配置配方。
- 辅助功能 — 根生产辅助函数、可移植验证与诊断命令。
- 安装与排错 — 原生构建选择、运行时变量与常见故障。
- 补充 — 布局约定、ABI/对等性说明、验证门与生产证据细节。
