# 多右端（MRHS）与奇偶（MATPC）求解契约

本文给出 PyQCU 中「一次求解多个右端项」与「奇偶预处理」的形式化定义、三端能力
边界与判据。所有数字均为本机实测（AC9R，Z100SM，2026-12-04/05）。

---

## 1. 两个独立的维度

MRHS 与奇偶是**正交**的两件事，容易被混为一谈：

| 维度 | 含义 | 缺了它意味着什么 |
|---|---|---|
| **MRHS（批量）** | 一次 Krylov 里解 `B` 个右端项 `A x_i = b_i` | 只能逐个解，归约次数随 `B` 线性增长 |
| **奇偶（MATPC）** | 在压缩半格上解 Schur 补 `S_o = D_oo - D_oe D_ee^{-1} D_eo` | 在全格上解，条件数更差、未知数约 2 倍 |

**三端的单源 clover 求解器本来就是奇偶的**：

- KUPL `lattice_solver.cpp::solve_clover`：
  `prepare_clover_schur` → `solve_compact_bistabcg(apply_schur)` →
  `reconstruct_clover_schur`。
- CUDA `lattice_clover_bistabcg.h`：同样是 Schur 系统
  （`argv[_ATOL_]` 注释写明是 "relative tolerance for the Schur-system solve"）。
- torch `operator.matvec_parity` / `give_b_parity` / `give_x_e` 提供同一套。

所以「带奇偶的 MRHS」= 把**已有的奇偶单源求解**扩展到**块**。

---

## 2. torch 端：已完成

`MRHSControl.parity_preconditioned=True` 时，`solve_mrhs` 走：

```
b_e, b_o = split(b)                          # 全格 -> 压缩奇偶
b'_o     = b_o - D_oe D_ee^{-1} b_e          # give_b_parity
x_o      = block_bicgstab(S_o, b'_o)         # 压缩半格上的块 Krylov
x_e      = D_ee^{-1}(b_e - D_eo x_o)         # give_x_e
x        = join(x_e, x_o)
```

### 2.1 残差永远在全格算符上重算

`S_o` 的残差是**预条件量**，用它报收敛会高估精度。`solve_mrhs` 在两条路径上都用
`b - A x`（`A` 为全格算符）计算 `relative_true_residual`，并在
`diagnostics.true_residual_operator` 写明这一点。

### 2.2 能力位与 fail-closed

`MRHSBackendCapabilities.parity_preconditioned`：

| 后端 | `batch_matvec` | `parity_preconditioned` |
|---|---|---|
| torch | True | **True** |
| cuda | False | False |
| kupl | False | False |

向原生后端请求奇偶路径抛 `MRHSNotSupportedError`，**不静默退回全场**。
理由：调用方要的是半格公式化（一半未知数、更好条件数），静默换掉等于改了测量口径。

奇偶路径还要求 `convergence_policy='per_rhs'`：锁定后的 RHS 被冻结，
joint 停机表达不了。

### 2.3 实测（4⁴×8、clover csw=1.16）

| dtype | B | 满算子迭代 | 奇偶迭代 | 满算子残差 | 奇偶残差 | 解相对差 |
|---|---|---:|---:|---:|---:|---:|
| c64 | 1 | 50 | **25** | 9.09e-07 | 7.47e-07 | 2.46e-06 |
| c64 | 2 | 52/49 | **25/25** | 8.42e-07 | 7.06e-07 | 4.84e-06 |
| c64 | 4 | 51/49/49/49 | **26/26/26/25** | 9.94e-07 | 7.22e-07 | 7.63e-06 |
| c64 | 8 | 48–52 | **24–26** | 9.93e-07 | 7.91e-07 | 5.77e-06 |
| c128 | 1 | 93 | **45** | 5.64e-11 | 6.23e-11 | 5.63e-10 |
| c128 | 2 | 88/90 | **44/45** | 9.55e-11 | 6.72e-11 | 6.87e-10 |
| c128 | 4 | 86–92 | **45–47** | 9.25e-11 | 7.32e-11 | 9.03e-10 |
| c128 | 8 | 84–89 | **45–47** | 9.78e-11 | 7.72e-11 | 6.97e-10 |

**迭代数近似减半**，且在两个精度、四个批大小上稳定 → 收益与 `B` 无关。
解相对差在 c64 为 1e-06、c128 为 1e-09 量级，是两条路径停止点不同，不是不一致。

---

## 3. 原生后端：缺的是批量，不是奇偶

`applyCloverBistabCgQcu(out, in, gauge, clover_even, clover_odd,
clover_even_inv, clover_odd_inv, set_ptrs, params)` 是**单源**签名。

**关键澄清**：`solve_compact_bistabcg(solution, rhs, count, apply_operator,
label, tol)` 的 `count` 是**格点分量数**（`12 × half_sites`），不是 RHS 数。
把 `count` 乘以 `B` 不会得到多源求解，只会解一个错的单源。

### 3.1 ABI 草案

```
applyCloverBistabCgMultiSrcQcu(
    out, in, gauge, clover_even, clover_odd,
    clover_even_inv, clover_odd_inv, set_ptrs, params, int n_rhs)
```

- `out`/`in` 布局 `[n_rhs, 4, 3, X, Y, Z, T/2]`。
- `n_rhs` 走**函数参数**：`set_ptrs` 已扩到 101 且只留相位词，
  标量不得再塞进指针表。
- 同步 `pyqcu/kupl/qcu.py`（ctypes）与 `pyqcu/testing/kupl/` 的 ABI 符号表。

### 3.2 两条实现路线

| 路线 | 归约次数 | 难度 | 风险 |
|---|---|---|---|
| (a) 块 Krylov（共享搜索空间） | 与 `B` 无关 | 高（块点积、块正交化、锁定） | 多 rank 需块 halo |
| (b) 逐 RHS 独立 Krylov，共享预条件与 halo | 线性于 `B` | 低（复用现有单源内核） | 收益有限 |

建议先做 (b) 打通 ABI 与正确性门，再用同一套门评估 (a)。
**不得**把 (b) 报告成"块 Krylov 的加速"。

---

## 4. 已知坑

- `invertMultiSrc`（QUDA）对四个**满旋量** RHS 不等价于四次 `invert`
  （slot 0 差 2.5e-1）。单分量源时两者一致，但 perambulator 必须喂 `S e_j`。
- `matMultiSrc` **原地覆写输入**，复核残差必须克隆。
- 块 Krylov 的 `lock=False`（joint 停机）历史上从未真正实现、恒定跑满
  `max_iter`；现已在 torch 修复，新增后端不要复制旧逻辑。
- 停机判据必须用**真残差**刷新，不能用递推残差（历史上 7 轮声称收敛而真残差
  6e-02）。
- 奇偶路径在**多 rank 分域**下尚未验证：`matvec_parity` 依赖 eo/oe 的 halo
  交换（`support_parity=True` 已有），但批量 Schur 的多 rank 一致性没有实测证据。
  当前的多 rank 检查只证明"各 rank 全格副本给出相同结果"，
  **不构成分布式奇偶 MRHS 的证据**。
