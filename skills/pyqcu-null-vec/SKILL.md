---
name: pyqcu-null-vec
description: 当任务涉及 multigrid 的 null vector 生成、质量评估、`nv_iters`/`nv_tol` 调参、粗空间是否够用的判定，或要把 QCU 的 null vector 与 QUDA 对照时使用。
---
# null vector：生成、质量判据与调参

Legacy-MG 的粗空间由 `E` 个 null vector 张成。它们的近零程度决定粗校正
能否吸收低模，进而决定 MG 能不能真的减少外层迭代。

## 生成入口

> **生成器版本（2026-12-18 核对）**：下面的 `build_schur_levels` / `give_null_vecs`
> 是 Torch 侧逐列逆迭代入口（cache revision `inverse-iteration/2`，该函数默认
> `nv_iters=2`）。CUDA/KUPL 原生生产 builder 自 2026-12-16 起默认是
> `block-subspace/1`：随机 E 列一起做 `nv_iters` 轮（每轮逐列解 `S x=v` 后对全部
> E 列按 coarse block 做两遍 MGS CGS2，最后写 blocked layout），cache identity
> 记录 `nv_builder` 版本；生产 `mg_best` 用 `--nv-iters 3 --nv-tol 1e-2`。
> 原生 builder 与 Torch builder 的基不同，不可互换做 solve cache，也不能把本文
> 对 `build_schur_levels` 的调参表外推到 `block-subspace/1`（见 `pyqcu-multigrid`）。

```python
from pyqcu.cuda._multi_gpu import build_schur_levels

lonvs, hop_nn, hop_diag, sitting = build_schur_levels(
    fine, schur, levels, dof_list, mg_grid, lat_full, E, dtype, device,
    nv_iters=2, nv_tol=1e-2, use_cache=True, ...)
```

`lonvs[level]` 是 10 维块结构 `[E, E_prev, X, x, Y, y, Z, z, T, t]`——
**不要**把它 reshape 成物理布局，`verify_nullvecs` 的 Gram 分支按块约定索引。

## 质量判据：`verify_nullvecs`

```python
from pyqcu.testing import verify_nullvecs

res = verify_nullvecs(S, lonv, lat_fine_odd, lat_coarse_odd,
                      n_sample=4, stencil=(hnn, hdg, sit))
```

它返回四条独立诊断：

| 键 | 含义 | 健康值 |
|---|---|---|
| `null_ratios` | `‖S v‖ / ‖v‖`，越小越接近零空间 | **< 0.1** |
| `S_lambda_max` | 幂迭代谱半径估计 | 与算符尺度一致即可 |
| `ortho_offdiag_max` | 块内 Gram 非对角 | **~1e-07** |
| `ortho_diag_min/max` | 块内 Gram 对角 | **~1.000000** |
| `galerkin_rel_diff` | `‖A_c − PᵀSP‖` 相对差（给了 stencil 才有） | **~1e-06**（fp32 极限） |

`S` 的调用约定：`verify_nullvecs` 传进来的是展平的
`[12, X, Y, Z, T/2]`，而 torch 的 `matvec_parity4fermion` 要
`[4, 3, X, Y, Z, T/2]`，需要包一层：

```python
def S4(v):
    return S(v.reshape([4, 3] + lat_fine_odd))
```

## 调参：旧逐列逆迭代生成器（`build_schur_levels`）的实测

> 下表是 `8³×16`、c64、stout 1 步、`--dof 12 24`（E=24）、`--mg-grid 2 2 2 2`、
> 作业 74935814 在**旧逐列逆迭代生成器**（`build_schur_levels`，默认
> `nv_iters=2, nv_tol=1e-2`）上的结果；不是原生 `block-subspace/1` 的普适最优。
> 原生 builder 的 `nv_iters` 是块子空间轮数、每轮带块 CGS2，`nv_tol` 是内层
> 求解容差（生产 `mg_best` 取 nv3/1e-2）；更换 builder 后必须重测，不可直接套用。

| `nv_iters` | `nv_tol` | `null_ratios` 均值 | 最大 | 构建时间 |
|---:|---:|---:|---:|---:|
| 1 | 1e-2 | 0.341 | 0.377 | 5.5 s |
| **2** | **1e-2** | **0.0777** | 0.107 | 8.3 s |
| 2 | 1e-4 | 0.171 | 0.202 | 12.5 s |
| 5 | 1e-4 | 0.159 | 0.276 | **395 s** |

### 两条反直觉结论（只对旧逐列逆迭代生成器成立）

**1. 在该旧生成器上加大 `nv_iters` 是负收益。**
`2 → 5` 只把均值从 0.171 微降到 0.159（−7%），构建时间从 12.5 s 涨到
**395 s（32 倍）**。`build_schur_levels` 默认的 `nv_iters=2` 已接近该生成器上限；
原生 `block-subspace/1` 的轮数语义不同（每轮都做块 CGS2），不能用这个表推断其
最优轮数。

**2. 在该旧生成器上收紧 `nv_tol` 会让质量变差。**
`nv_tol` 从 `1e-2` 收到 `1e-4`（其余不变），均值从 **0.078 恶化到 0.171**
（2.2 倍）。原因是更严的容差让每次逆迭代收敛到**同一个**主导模，
损害了基的多样性与整体近零性。

> **不要凭"容差越严越好"的直觉把 `nv_tol` 调小，也不要把这张表的
> `nv_iters=2` 当成原生 builder 的默认。** 想改善粗空间，优先增大 `E`
> （`--dof`），并在当前 builder 上重测；不要混用不同 `nv_builder` 的 cache。

## 诊断顺序

粗校正被拒绝或 MG 无效时，按这个顺序查：

1. **先看外层求解器**。BiCGStab 外层的 MG 只有 1.3× 收益，长递推
   （FGMRES / CA-GCR）才有 4–12×。**这一步比 null vector 重要得多。**
2. 再看 `ortho_*` 与 `galerkin_rel_diff`——若它们超标，是正交化或
   stencil 构建的缺陷，不是 null vector 质量。
3. 最后才考虑增大 `E`。

`null_ratios ≈ 0.078`（旧生成器 8³×16 实测）配合 2×3 消融矩阵（CA-GCR：fine-only
82 → MG 19）说明**当时默认粗空间是有效的**；把 MG 无效归咎于 null vector 通常是
误判，但原生 cache 的质量仍须按当前 builder 与 `verify_nullvecs` 复核。

## c128 stencil 构建：共享内存与条件数门（2026-12-13 实测）

**症状**：L32 c128（E20、mg4、patch builder、4 rank）发布的 cache 让
V-cycle 完全无效（FGMRES 2000 it 不收敛、preconditioner gate 关闭），
而 verify 的 `projection`/`transfer`/`preconditioned_operator`/
`normal_operator` 全 PASS，只有 `galerkin` FAIL（误差 O(1)）。
同一代码在 c64、L8、L24 上均正常。

**根因**：tagged S-basis contraction 的动态共享内存请求按 33-run 布局
计算（c128 E20 = **47,040 B**），逼近 48 KB 默认上限；DTK 接受 launch
但共享 staging 失效，contraction 读到未写/零区，`q` 变成垃圾或全零。
c64 的请求只有 23,520 B，所以从不触发。症状因此**随进程的分配历史
变化**（同一作业内两次构建逐位相同，跨作业不同；rank 间量级差
10–100×），极易误判成「粗空间质量」问题。

**修复**（`multigrid.cu`，commit `66d0269a`）：

- `contract_runs_shared` 按**实际分组** `run_group = min(batch_size, 33)`
  计算（batch 4 → 19,200 B），不再按 33-run 上限申请；
- **无条件**设置 `cudaFuncAttributeMaxDynamicSharedMemorySize`（取
  33-run 上限，作为 per-kernel 最大值），不要只在 `> 48 KB` 时设置。

**构建期门**（`_distributed_mg_cache.py`，commit `7a8763d3`）：patch
构建在写出前对中心 `sit` 采样 16 个 E×E 块做 SVD，要求
`smin/smax ≥ 0.1`。已验证：健康 cache（L24 c128 E12、L32 c64 E20）
逐点 `smin/smax ∈ [0.36, 0.61]`；坏 cache ≤ 0.055（含全零块）。
lonv slab 重建校验对 stencil 损坏**完全无感**，这个门是唯一廉价的
兜底（`PYQCU_MG_SKIP_STENCIL_CONDITION_GATE=1` 可显式跳过）。

**验收**：修复后 L32 c128 4 rank：verify 五段全 PASS（galerkin
2.36e-12），solve 81 it / 5.83e-10 / 9.60 s（混合 c64 为 76 it /
6.39 s / 5.10e-10）。

**诊断开关**：`PYQCU_MG_SETUP_DEBUG=1`（每 rank 打印
`q_max/sit_max/nn_max/dg_max`）、`PYQCU_MG_PATCH_NORMS=1`（每 rank
打印 patch 资产与 Clover 范数）、`PYQCU_MG_SETUP_ZERO_BUFFERS=1`
（清零工作缓冲：若输出全零，说明有内核没写入或读未写区）。

## 粗层 wide dslash 的 launch grid 必须乘 E（2026-12-13 实测）

**症状**：C++ transition builder（levels=3 的 Galerkin 桥）在 L8 上
sit/hnn/hdg 全错（galerkin 8.079e-01），但 fill 与父级 dslash 的
**前两个分量**与 torch 参考逐位相同，看起来像 contraction 内部
(out,in) 配对错误。

**根因**：`multigrid_coarse_dslash_wide` 的输出是 `E * vol`
（`total_output = E * vol`，每个粗分量一个输出），而 transition
launcher 用 `dslash_blocks = (sites + threads - 1) / threads` 只覆盖
`sites` 个全局下标——**只有分量 0 被写**，分量 1..e-1 保留
`cudaMalloc` 未初始化内存。contraction 在全部 `e` 个分量上求和，
对角项被 3/4 的垃圾淹没，只剩随机量级的块间项（对角小、非对角大、
幅值 ~1/e）。

**修复**（commit `508518d6`）：
`dslash_blocks = (sites * e + threads - 1) / threads`。

**教训**：对照打印必须覆盖**非零分量**。只比分量 0（site 0/1 的
`src`/`schur`）会把“grid 少乘 E”误判成 contraction 索引错误；
`PYQCU_MG_TRANSITION_DEBUG=1` 现在同时打印分量 1。另外 q 的布局是
`((run*E + out)*E + in)*coarse_volume + site`，取 `in=1` 的偏移是
`coarse_volume`（不是 `E*coarse_volume`，后者是 `out=1`），
四值表用错偏移会把正确结果看成“转置”。

**验收**：L8 E4→E2 c128 block-2，sit 1.364e-15 / hnn 1.895e-14 /
hdg 1.221e-13，C++ 自检 galerkin 1.078e-15。

## deflation/eigCG 路线关闭（2026-12-13 生产尺寸复核）

null 构建占 MG setup 主体（L24 8.8 s / L32 18.5 s），deflation 是最直接的
候选，但**四次实现全部负结果**（投影 RHS、零初值、残差形式、Ritz 重建；
详见任务书 §0.0.4），根因是 Schur 补的投影谱没有可用的低 Ritz 谱隙。

2026-12-13 用 `pyqcu/testing/simple/nv_ritz_cuda.py` 在**生产 L24**
（24³×64、c128、E16、block 4、nv3/1e-2、inner 2e-1、t 反周期）复核：
Ritz 值跨 `[-6.68, +7.22]`、最小间距 ≈0.27、`|min|/|max| = 0.925`，
列残差 `‖Sv‖/‖v‖` 全部 0.764–0.770（均匀）——**无谱隙，eigCG 的
"孤立低 Ritz 值"前提不成立**（此前 8³×16 KUPL 的结论在真实尺寸上
成立）。H 的厄米性 3.3e-13 说明 γ5 内积实现正确。

**布局陷阱**：blocked lonv 元组 `[E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt]` 与
plain `[E,e,Xf,Yf,Zf,Tf]` 是**同一内存序**（混合基数恒等式
`((x*Yf+y)*Zf+z)*Tf+t` 完全相等），映射就是 reshape。早期诊断脚本
多做了一次转置，谱是置换基的谱（±10、残差 1.04）；判定实验（L8）：
plain 的逐块 Gram 偏差 8.9e-16、转置版 0.31。写任何 lonv 消费者时
**不要转置**。

**不要再尝试 deflation/eigCG**；诊断脚本注意：`applyInitQcu` 必须在
`params[_SET_PLAN_] = 2` 下调用（LatticeSet 按 plan 分配 Clover
send/recv 缓冲；plan 0 初始化后 `pick_up_u_t` 会 VMFault）。

**多项式滤波（固定步 `--nv-smooth-steps`）同样是负结果**
（2026-12-13，作业 75685339，L24 E16/2e-1 block-4，已打通到生产
in-run 路径）：

| steps | build | null | 外层 it | solve |
|---:|---:|---:|---:|---:|
| 0 | 15.0 s | 8.8 s | 103 | 3.87 s |
| 8 | 11.5 s | 5.3 s | 2000（FAIL） | 12.92 s |
| 16 | 12.7 s | 6.6 s | 1444 | 10.92 s |
| 32 | 14.0 s | 7.8 s | 116 | 4.28 s |

能省时间的 8/16 步质量崩溃；质量恢复的 32 步只省 1 s 且 solve 慢 10%。
**null-build 的算法优化只剩"不同粗空间"**（更深改动），当前生产前沿
E16/2e-1 = 15.0 s / 102–103 it 是已证明的局部最优。

**内层 Schur 求解的零初值候选也是负结果**（2026-12-16，L32
c128 E16/g4/nv3，`logs/v202612152206.txt` §36，代码已回退）：将
`applyCloverBistabCgQcu` 的随机 x0 改为零初值后，`--nv-solve-atol 2e-1`
使 null 14.027→6.984 s，但外层 2000 it / 8.563e-8 FAIL；收紧内层容差
（1e-1/5e-2/2e-2/1e-2）质量恢复且优于基线（外层 91/85/82/80 it vs
随机基线 129 it）但 null 26.3/43.1/65.4/85.0 s。原因是近临界 Schur
补的小特征值会放大残差误差：零初值在松容差下停止过早，基向量低模质量
崩溃；要恢复质量必须把残差压到远低于 2e-1，成本高于原随机初值。**不要
再用零初值替代随机 x0；也不要通过缩放随机初值去"折中"，除非重新做
质量门实测。**

**2026-12-16 setup 正结果链**（L32 c128 in-run，`logs/v202612152206.txt`
§37–49，库 `ab2c7c2a…`）：保留随机 x0 但只生成一次并缓存
（`cached_x0`，经 `_MG_USE_INIT_GUESS_=1` D2D 复用）、`!a_basis` 内层
奇数 RHS 跳过 even 半初始化/重建（`PYQCU_BISTABCG_ODD_ONLY`）、多 rank
BiCGStab 把 rho+norm2 与 ts+tt 合并为两次往返（cuBLAS 本地和保持顺序）、
tagged stencil dslash1+even inverse 融合、fill 一站点一线程循环分量、
lonv 本地连续层合并拷贝。L32 in-run `total_seconds` 30.491 → **18.80–18.87 s**
（null 13.45–13.49 / lonv 0.54 / stencil_total 4.60–4.64），L24 生产行
**8.998 s**（QUDA 总量 0.28×）。

## 缓存

`build_schur_levels(use_cache=True)` 按 lattice/dof/nv_iters/nv_tol 缓存到
`data/logs/nullvec_cache/`。**首次构建慢、后续复用**，评估 MG 时必须把
setup 与 solve 分开报，并写明缓存是否命中。

原生 Legacy-MG cache 的 identity 还记录 `nv_builder` revision：当前原生默认
`block-subspace/1`；旧逐列逆迭代为 `inverse-iteration/2`，KUPL 历史 residual
路径为 `legacy-residual/1`。不同 revision 的 lonv 不能混用（loader 会按
`nv_builder` fail-closed 拒绝），旧 cache 需要按当前 builder 重建；transition≥2
的 `mg_transition` 仍声称 `inverse-iteration/2`（见 `pyqcu-multigrid`）。

`--no-cache` 会强制重建；调参实验应该用它，避免读到旧配置的缓存。

## 与 QUDA 的对照（未完成）

**当前状态：没有可用的 QCU↔QUDA null-vector 数值对照。**

两条路都受阻：

| 路径 | 障碍 |
|---|---|
| 本库导出 → QUDA QIO | `convert_full_nullvec_to_quda_qio.py` 需要 QUDA 带 **QMP+QIO**；当前 `~/quda-build/quda-install/lib/libquda.so` 里 `write_spinor_field` **零符号**，需重建 QUDA |
| QUDA 生成 → 本库读 | QUDA MG 在当前构建下 `nvec=24` 即 `MPI_ABORT`：`Double precision multigrid has not been enabled`（`block_orthogonalize_launch.hpp:27`）。`QUDA_PRECISION=14` 含 double 标量，但 **MG 的 double 支持是独立开关** |

**可用的间接证据**：QUDA 日志显示它用 **CGNR** 生成 null vector，且其内部
CG 在生成过程中**先降后升**（9 次到 `1.9e-03`，16 次反弹到 `6.6e-03`），
最终在 30 次收敛到 `3.08e-07`（`Reliable updates = 6`）。这与本库稠密谱
测得的 `eig(γ5S) ∈ [−1.244, +1.244]`（Hermitian 但不定）一致——裸 CG
在不定的 Schur 补上必然振荡。

**要真正做对比**，需要先用启用 double-precision multigrid 的选项重建 QUDA。

## 复现命令

```bash
PY=$HOME/quda-build/venv-torch/bin/python   # 必须，见 pyqcu-env-ac9r 硬约束 0
# 探针脚本见 logs/v20261205220000.txt 附录 F 与
# /work/home/ac9rhm6bgh/.claude/jobs/246b92fc/tmp/nullvec-probe.py
```

`nv_iters=5` 以上的档位单次构建约 400 s，放在 `--time=00:30:00` 的作业里
只能跑 3–4 档；需要更多档位时请分批提交。
