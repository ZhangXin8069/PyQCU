# AGENTS.md — pyqcu.torch

Torch/CANN 执行后端。

- `dslash/`：Wilson/Clover 算子实现。
- `smear/`：stout 与 Wuppertal smearing。
- `solver/`：BiCGStab、GMRES、MR、CA-CG、Lanczos 与 strict/legacy multigrid 实现。
- `tools/`：仅服务 Torch 实现的 eigensum、批量 multigrid、strict Galerkin、分层存储等工具。

公共物理与布局定义仍在 `pyqcu.lattice`；公共 MPI/HDF5/env/budget 工具仍在
`pyqcu.tools`；三后端 `Multigrid` 选择器仍在 `pyqcu.solver.multigrid`。
新 Torch 实现代码必须放在本目录，顶层同名包只作为兼容门面。

## 与 CUDA-qcu / KUPL-qcu 的算法差异注释（2026-12-18）

Torch 后端与原生两端的**数学定义一致**（Wilson/Clover 方程、奇偶 Schur MATPC、
`kappa/csw`、边界相位、Stout `staple_convention="quda"` 约定），但**不是同一份
算法实现**：数值比较时迭代数、残差轨迹甚至默认外层流程都可能不同。已知差异点
都在源码中以 `BACKEND-DIVERGENCE:` 注释标明，修改相关代码时必须保留并同步说明：

```bash
grep -rn "BACKEND-DIVERGENCE" pyqcu/torch
```

主要差异（排查"数值对不上"时先读对应注释）：

- `dslash/_operator.py`、`_wilson.py`、`_clover.py`：einsum 矩阵乘 vs CUDA 融合
  kernel / KUPL site-lane；Torch halo 为阻塞 Sendrecv + host NumPy staging，
  KUPL 单节点共享内存窗口、CUDA device-aware/pinned；Torch Clover 逆为批量
  `torch.linalg.inv`，KUPL 是 6×6 带主元 Gauss-Jordan，CUDA 是 12×12 无主元 +
  运行时 6×6 快路；Torch `operator` 的 Galerkin 探针只支持 2 倍粗化，原生 builder
  支持 batched window/overlap patch。结果只是舍入级等价，**不要期望逐位相同**。
- `tools/_multigrid.py`：`give_null_vecs` 是逐列随机逆迭代（`bistabcg` 相对容差），
  原生 CUDA/KUPL 默认是 block-subspace + 每 coarse block 两遍 MGS CGS2；Lazy
  Galerkin 与 stored 33-tensor 不同；`load_legacy_mg_assets` 可为 full-field 与
  parity 两条 Torch hierarchy 路径提供共享 33-tensor 缓存（同端 setup 规则不变）。
- `solver/_bistabcg.py`、`_mixed_bistabcg.py`：Torch 每次迭代查递推残差且不验真
  残差（调用方负责）；CUDA 单 rank 每 2 迭代/多 rank 有一迭代滞后；KUPL 每轮
  归约并在末尾强制真残差。Torch 混合精度固定 `chunk=70`，CUDA 默认 interval 48 /
  delta 1e-5，KUPL delta 0.1 → 迭代数不可跨端直接比较。
- `solver/_legacy_multigrid.py`：Torch Legacy 默认外层是 **BiCGStab + 周期粗修正 +
  自适应校正门**，并新增 `outer_solver="fgmres"`（FGMRES(10) + 原生风格 MR
  pre/post 平滑 V-cycle，默认 `mu_pre=0, mu_post=20`）；`ca-gcr` 保留为对照。
  parity 路径无缓存时使用 lazy Galerkin `R S P`，传入 `coarse_assets` 时与
  full-field 路径一样消费共享 33-tensor `lonv/hnn/hdg/sit` 缓存。CUDA/KUPL 生产
  默认是 FGMRES(10)+MR V-cycle + 同端构建的 33-tensor stencil，迭代数仍不可直接
  互推，需比较独立真残差与解差。
- `solver/_multigrid_core.py`：Strict-MG 是 Python 参考实现且**事实弃用**；与
  CUDA/KUPL Strict 的平滑器/halo 实现不同，不得作为性能或迭代基线。

排查口径：先固定 gauge/source、`kappa/csw`、boundary phase、dtype、操作布局、
`atol` 与严格 gate，再比较**独立真残差**与解向量相对差；不得只凭迭代数或
默认配置的下发参数判断一致性。差异的源码级依据见
`docs/kupl_vs_cuda_algorithms_20261114.md`、`skills/pyqcu-solver/SKILL.md`
（"Torch 外层与 CUDA 的 2×3 消融"）与 `docs/mixed_precision.md`。
