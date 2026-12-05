---
name: pyqcu-multigrid
description: 当任务涉及 multigrid 的 setup、cache 生成与复用、三后端（CUDA/KUPL/torch）之间的一致性要求、MG 加速效果评估，或要判断 MG 的瓶颈在 setup 还是 solve 时使用。
---
# MultiGrid：setup 与 cache 的硬性要求

## 硬性要求 1：同端 solve 必须用同端 cache 生成器

**这是原则问题，不是性能优化。** 任何后端的 MG solve 只能消费**该后端自己的**
setup 产物。不得用 Torch 的 Python builder 生成 CUDA/KUPL solve 的粗空间
资产，也不得反向。

| 后端 | 唯一允许的 setup 入口 |
|---|---|
| **CUDA / DCU** | `pyqcu.cuda.qcu.applyMultigridBuildNullVectorsQcu` + `applyMultigridBuildStencilLocalQcu`（C++ 内核） |
| **KUPL** | `pyqcu.kupl.qcu.applyMultigridBuildNullVectorsQcu`（同 ABI，KUPL 的 C++ 实现） |
| **Torch** | `pyqcu.torch.tools.build_schur_levels` / `give_null_vecs`（Python） |

### 为什么这条是硬性的

1. **算法不同端**：Torch 的 `build_schur_levels` 在 Python 里逐粗格点跑 matvec
   （`pyqcu/torch/tools/_multigrid.py:943` 的 `for c_idx in range(Nc)` 内层分配整个
   细层缓冲、只填一个粗块）。L24×64 的两级 MG 需要 `Nc = 12×12×12×16 = 27648`
   次细层 matvec，**97% 的算力花在零区上**。C++ builder 用批量探测内核 +
   batched window，量级完全不同。
2. **精度/边界不同端**：C++ builder 读的是 `params`/`argv` 里的真实算符配置
   （含 `set_ptrs[100]` 的边界相位掩码），Python 路径要调用方手工保证一致。
   历史上已经因此出过一个真实 bug：粗空间用周期算符构建、solve 用反周期，
   MG 直接 `rc=1`。
3. **MPI 语义不同端**：C++ builder 走 `params` 里的 process grid/rank/size，
   逆迭代的 halo 交换与全局归约与串行全局构建**逐位等价**；Python 路径在
   多 rank 下需要调用方自己拼 patch。

### 已知的豁免

**Transition ≥ 2 无法用 C++ builder 构建。** 原生入口
（`lattice_solver.cpp:898-899`、`lattice_multigrid.cpp:1653-1657`）要求父层算符
是 gauge + Clover 对、且父层细格点尺寸等于 LatticeSet 几何。而 L≥2 的父层是
33-tensor Galerkin stencil（onsite + one hop 的表示装不下 33 点模板）。
所以：

- `--levels 2`（只有 transition 1）→ **必须**走同端 C++ builder
- `--levels ≥3` 的更高层 → 只能走 `pyqcu.testing.simple.mg_transition`
  的 Python builder，这是**唯一**的合法跨端点，且该模块自带两道发布前闸门
  （Galerkin `≤2e-5`、`lonv` Gram `≤1e-4`，失败不写 cache）

## 硬性要求 2：setup 慢是缺陷，不是约束

不要用"setup 太慢、装不进作业时限"来解释 MG 跑不出来。QUDA 的 MG setup 在
同样尺度上是秒级到几十秒级；我们的 setup 慢说明走错了路径或缺了批处理，
应该去修，不应该下调格点或放宽时限。

**判据**：`--levels 2` 的 setup 应该与一次 solve 同量级（秒到几十秒）。
若 setup 需要几百秒以上，先检查是不是误用了 Python builder。

## MG 加速效果的正确评估

### 必须做 2×3 消融

只测 MG 一侧没有意义——必须同时测 fine-only（`--levels 1`）的同样三种外层，
否则无法区分"MG 起作用"和"换了更强的外层算法"。

三端的外层能力**不同**，不要跨端照抄 `--outer` 的取值：

| 后端 | `--outer` 可取值 | 默认 | 说明 |
|---|---|---|---|
| **CUDA / DCU** | `bicgstab` / `cg` / `fgmres` / `ca-gcr` | **`ca-gcr`** | `cg` 在参数解析阶段 fail-fast |
| **KUPL** | `default` / `fgmres` | `default`（= FGMRES(10)+MR） | 只有一种外层；写 `_MG_MODE_CA_GCR_` 会被 fail-closed 拒绝 |
| **Torch** | 由 `solver.LegacyMultigrid` 的选择器决定 | — | 不走 `_MG_USE_OUTER_MODE_` 模式字 |

`_MG_MODE_CA_GCR_`(8) 是 **CUDA 专属**：KUPL 的
`mg_kupl_rejected_mode_bits()` 明确拒绝它（`pyqcu/kupl/define.py:125-141`）。
CUDA 的 `_MG_MODE_CG_`(256) 则三端都不接受。

下面的实测数据全部来自 **CUDA/DCU**。

`8³×16`、c128 + stout + t 反周期、`atol=1e-9`、单 DCU（作业 74933732）：

| 外层 | fine-only | MG | **MG 纯收益** |
|---|---:|---:|---:|
| `bicgstab` | 107 | 83 | 1.29× |
| `fgmres` | 326 | 36 | **9.06×** |
| **`ca-gcr`** | **82** | **19** | **4.32×** |

c64 无 stout、t 周期、`atol=1e-6`（作业 74937217）：`85/291/48` vs `60/24/12`，
同样排序。

### 推荐的默认

**`--outer ca-gcr`**：两个精度下迭代都最少（c128 19、c64 12），真残差最稳。
`fgmres` 的相对收益更大但基线本身最差；`bicgstab` 只有 1.3×，**不能用它
判断 MG 有没有用**。

`ca-gcr` 的 `block_dim=4` 让一次外层迭代做 8 次 fine dslash + 4 次 V-cycle
（实测 121 ms/迭代 vs BiCGStab 的 0.58 ms），所以它赢在迭代数、暂未赢在墙钟。
这属于单步性能工作，与上面的算法结论分开记。

### 不要用 CG

Clover Schur 补只是 γ5-Hermitian（`S† = γ5 S γ5`），`γ5S` 虽 Hermitian 但
**不定**（稠密谱：`eig(γ5S) ∈ [−1.243731, +1.244085]`）。CG 要求正定，
必然发散。`_MG_MODE_CG_` 已 fail-closed。

## cache 复用

- CUDA：`use_cache=True` 按 lattice/dof/nv_iters/nv_tol 缓存，首次慢后续复用
- KUPL：`data/logs/nullvec_cache/`，`export_ranked_coarse_cache` 按 rank 切片发布
- 评估时必须**分开报 setup 与 solve**，并写明缓存是否命中

## 相关技能

- `pyqcu-null-vec`：null vector 的质量判据（`verify_nullvecs` 四重诊断）与调参结论
- `pyqcu-cpp-qcu`：CUDA 后端的内核与 ABI
- `pyqcu-kupl`：KUPL 后端的 setup 与多 rank 分片
