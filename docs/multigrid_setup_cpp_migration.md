# MultiGrid Setup C++ Migration

日期：2026-10-27

> 2026-10-29 状态更新：C++ null-vector、局部正交化和 33-tensor stencil 内核已经接入
> `pyqcu.testing.simple.mpi.build_full_mg_cache`；Python 仍负责 MPI 编排、HDF5 MPI-IO、
> manifest 和认证，但不再调用 Torch-QCU 求解器生成这些数值资产。L24 4-rank DCU cache
> 已完成 4/4 slab reconstruction。下文的“迁移完成前”只用于理解历史阶段，不是当前状态。

> **2026-12-06 状态更新（重要）：还有一条入口没有遵守上面的规则。**
> `pyqcu/testing/simple/qcu_multigrid.py` 一直在调
> `pyqcu.torch.tools.build_schur_levels` 为一个**原生 CUDA solve** 生成粗空间资产，
> 违反本文档第 1–3 条。后果是量化过的：那个 builder 逐粗格点循环、每个点分配整个
> 细层缓冲并只填一个粗块（`pyqcu/torch/tools/_multigrid.py:943`），L24×64 两级需要
> `Nc = 12×12×12×16 = 27648` 次细层 matvec，**约 97% 的算力在零区上**。这曾被误读成
> “setup 需要 900 s 以上、装不进作业时限”，实际是走错后端，不是资源约束。
>
> 现在 transition 1 走 `applyMultigridBuildNullVectorsQcu` +
> `applyMultigridBuildStencilLocalQcu`（C++ 内核），transition ≥2 走
> `_build_native_schur_levels_deep`：null vector 由 `CudaCoarseSchurOp`
> （`multigrid_coarse_dslash_wide`）生成，stencil 由 `build_schur_levels` 在
> `matvec_ops` 指定时走 C++。**三层及以上 MG 此前在 CUDA 端根本建不出来**，
> 因为 C++ builder 要求父层是 gauge+Clover，而 L≥2 的父层是 33-tensor stencil。
>
> 实现上有两个必须遵守的约束（都会静默失败）：
> 1. 两个 builder 必须在**同一个 QCU 事务**里调用（`runtime.session()`）。它们读
>    `set_ptrs[params[_SET_INDEX_]]` 并解引用成 `LatticeSet`
>    （`cpp/cuda/qcu/src/multigrid.cu:2447-2471`），事务外该槽位是 0，返回 status 1。
> 2. `applyMultigridBuildNullVectorsQcu` **不做形状校验**（对比
>    `applyMultigridBuildStencilLocalQcu` 有 `expected_sit`/`expected_null` 检查），
>    形状错了会越界而不是报错，所以调用方要自己校验几何。
>
> 状态：代码已提交，**尚未在硬件上验证**（`xahdtest` 分区 2026-12-06 01:16 起
> `State=INACTIVE`）。分区恢复后第一件事是量 L24 两级 setup 的实际耗时。

## 目标

Legacy MultiGrid 的以下三个 setup 阶段必须由 CUDA-QCU 或 KUPL-QCU 的 C++
实现拥有，而不是由 Torch-QCU 求解路径承担：

1. near-null-vector 逆迭代；
2. 每个 coarse site 的局部正交化；
3. Galerkin 33-tensor stencil 的数值生成。

Cache 的 HDF5 MPI-IO、manifest 与认证由 Python 编排层负责；这不会把数值生成重新
下放给 Torch-QCU。

求解计时仍只属于 `applyCloverMultigridQcu`。Torch-QCU 和 KUPL-QCU 的
独立求解行不作为本迁移的实现替代。

## 当前状态

| 阶段 | CUDA-QCU | KUPL-QCU |
|---|---|---|
| 局部 CGS2 正交化 | 已完成，`applyMultigridLocalOrthogonalizeQcu` | 已完成，同名 C++/OpenMP ABI |
| near-null-vector 逆迭代 | 已完成 C++ CUDA 实现 | 已完成 C++ MPI/OpenMP 实现 |
| stencil 探测 | 已完成 C++ CUDA 33-tensor 实现 | 已完成 C++/OpenMP 33-tensor 实现 |
| cache 发布与认证 | Python/h5py + HDF5 MPI-IO | Python/h5py + HDF5 MPI-IO |

已完成 ABI 的共同约束：

- 输入为 flat `[E,e,Xf,Yf,Zf,Tf]`；
- 输出为 blocked `[E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt]`；
- 使用 two-pass modified Gram-Schmidt；
- 每个 coarse site 的 `E` 列必须满足 `Q^H Q = I`；
- 线性相关或非有限结果必须 fail closed。
- Legacy 的时间维已经 parity 压缩，生产配置允许 `bt=1`；局部窗口按
  `3*block+dim_padding` 计算，不得再次除以 2。
- 最近邻系数必须存放在目标点并使用相反位移编码；对角项按
  `[sign1,sign2,pair]` 写入。仅用粗空间维 2 的测试无法区分 `+1/-1`。

## 已验证证据

- CUDA，`24x24x24x32 -> 12x12x12x16`、E=6：27,648 blocks，
  5 次中位 `0.03358 s`，Gram 最大误差 `1.19e-6`。
- KUPL，相同几何、OMP=8：中位 `3.95 s`，Gram 最大误差
  `9.54e-7`。
- C++ ABI 符号集合检查通过：`pyqcu.h`、`qcu_api.pxd`、
  `qcu.pyx` 三者闭合。
- KUPL CTest 的非退化 `4^3x8` 粗格回归覆盖 `bt=1`、E=3；1-rank 与
  2-rank（x-only）全部通过。抽样基向量和随机向量的 Galerkin 相对误差门为
  `2e-5`，Gram 误差门为 `1e-4`。
- KUPL 集成 smoke（本地物理格 `8^3x16`、parity 格 `8^3x8`、粗格
  `4^3x8`、E=3）实测 null-vector `8.07 s`、stencil `10.36 s`、
  Galerkin 校验 `0.385 s`，Gram `7.15e-7`，Galerkin `3.28e-7`。
- CUDA 原生库与 Cython 扩展已用 DTK 23.10 重编译并导出 3 个新 C ABI；
  DCU 数值 smoke 仍在等待 `kshdnormal` 的 1 卡调度，不能把它写成已验证。

历史 `24^3x64` 日志中的 `orthogonalize done 0.208 s` 证明 601 秒超时并非停在
正交化；后续阶段是 Python local-stencil/HDF5 路径。新 C++ builder 必须分别记录
`null_vector_seconds`、`stencil_seconds`、`galerkin_validation_seconds`、
`host_transfer_seconds` 和上层 cache 发布耗时。不得只报告总 setup 时间。

## 未完成项的验收门

当前生产 builder 是“C++ 数值 kernel + Python MPI/HDF5 编排”的混合实现，不要简写成
纯 C++ 单进程 builder，也不要把 Python 编排误解为仍由 Torch 计算资产。验收边界为：

1. 不调用 `pyqcu.torch.solver` 或 Torch-QCU operator 生成 null vectors；
2. 不调用 Torch-QCU operator 构造 coarse stencil；
3. CUDA 与 KUPL 使用各自 C++ 算子，并保持相同 blocked cache schema；
4. 输出 cache 与现有已验证 cache 在同一 gauge/source identity 下通过
   Gram、Galerkin consistency、独立 full true residual 和 MG 收敛回归；
5. cold setup 单进程不超过 10 分钟；超过时终止并保留阶段日志；
6. cache-hit 的 1/2/4-rank solve 分别记录实际 `n_vcycles`、
   coarse iterations、独立真残差和 MPI geometry。

## 运行边界

在迁移完成前，允许使用 PyQCU helper 准备 cache，但必须把该阶段标记为
legacy setup，并与 C++ MG solve 分开计时。cache 构建可拆为独立作业，
避免 cache builder 与 solve 总墙钟被误算为单次 MG 求解时间。
