---
name: pyqcu-null-vec
description: 当任务涉及 multigrid 的 null vector 生成、质量评估、`nv_iters`/`nv_tol` 调参、粗空间是否够用的判定，或要把 QCU 的 null vector 与 QUDA 对照时使用。
---
# null vector：生成、质量判据与调参

Legacy-MG 的粗空间由 `E` 个 null vector 张成。它们的近零程度决定粗校正
能否吸收低模，进而决定 MG 能不能真的减少外层迭代。

## 生成入口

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

## 调参：默认值就是最优的

`8³×16`、c64、stout 1 步、`--dof 12 24`（E=24）、`--mg-grid 2 2 2 2`、
作业 74935814 实测：

| `nv_iters` | `nv_tol` | `null_ratios` 均值 | 最大 | 构建时间 |
|---:|---:|---:|---:|---:|
| 1 | 1e-2 | 0.341 | 0.377 | 5.5 s |
| **2** | **1e-2** | **0.0777** | 0.107 | 8.3 s |
| 2 | 1e-4 | 0.171 | 0.202 | 12.5 s |
| 5 | 1e-4 | 0.159 | 0.276 | **395 s** |

### 两条反直觉结论

**1. 加大 `nv_iters` 是负收益。**
`2 → 5` 只把均值从 0.171 微降到 0.159（−7%），构建时间从 12.5 s 涨到
**395 s（32 倍）**。默认的 `nv_iters=2` 已接近这套生成器的上限。

**2. 收紧 `nv_tol` 会让质量变差。**
`nv_tol` 从 `1e-2` 收到 `1e-4`（其余不变），均值从 **0.078 恶化到 0.171**
（2.2 倍）。原因是更严的容差让每次逆迭代收敛到**同一个**主导模，
损害了基的多样性与整体近零性。

> **不要凭"容差越严越好"的直觉把 `nv_tol` 调小。**
> 想改善粗空间，优先增大 `E`（`--dof`），不是收紧 `nv_tol`。

## 诊断顺序

粗校正被拒绝或 MG 无效时，按这个顺序查：

1. **先看外层求解器**。BiCGStab 外层的 MG 只有 1.3× 收益，长递推
   （FGMRES / CA-GCR）才有 4–12×。**这一步比 null vector 重要得多。**
2. 再看 `ortho_*` 与 `galerkin_rel_diff`——若它们超标，是正交化或
   stencil 构建的缺陷，不是 null vector 质量。
3. 最后才考虑增大 `E`。

`null_ratios ≈ 0.078` 配合 2×3 消融矩阵（CA-GCR：fine-only 82 → MG 19）
说明**默认粗空间是有效的**；把 MG 无效归咎于 null vector 通常是误判。

## 缓存

`build_schur_levels(use_cache=True)` 按 lattice/dof/nv_iters/nv_tol 缓存到
`data/logs/nullvec_cache/`。**首次构建慢、后续复用**，评估 MG 时必须把
setup 与 solve 分开报，并写明缓存是否命中。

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
