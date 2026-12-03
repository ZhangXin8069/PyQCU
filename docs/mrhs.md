# MRHS（multi-right-hand-side）的形式化定义

本文给出 PyQCU 多右端项（MRHS）求解的形式化定义：块 BiCGStab 的矩阵系数递推、
停机判据的严格语义、`per_rhs` 与 `joint` 两种策略的等价性论证、后端能力契约，
以及与 QUDA `invertMultiSrc` 的对照口径。公式与
`pyqcu/solver/_mrhs.py`、`pyqcu/torch/solver/_block_krylov.py`、
`pyqcu/torch/tools/_linalg.py` 逐项对应，每条公式标注源码位置。

**一句话结论**：PyQCU 的 MRHS 是**真块 BiCGStab**（`variant="block"`）加一条
**保守路径**（`variant="diagonal"`，迭代轨迹与 B 次独立单源 BiCGStab 逐位相同）。
生产默认是保守路径；两条路径的收敛结论一律以**门面独立重算的真残差**为准，
不以递推残差为准。CUDA/KUPL 后端没有批量能力，**拒绝**而不是静默降级。

---

## 1. 问题陈述

### 1.1 定义

给定线性算子 $A \in \mathbb{C}^{N\times N}$ 与 $K$ 个右端项，求 $K$ 个解向量：

$$
A\,X = B,
\qquad X = [x_1,\dots,x_K],\;\; B = [b_1,\dots,b_K],
\qquad X, B \in \mathbb{C}^{N\times K}
$$

纯文本：

```text
A X = B          A: C^{N x N}
X = [x_1 .. x_K] 每列一个解       X, B in C^{N x K}
B = [b_1 .. b_K] 每列一个右端项
等价于 K 个独立方程: A x_i = b_i,  i = 1..K
```

源码位置：`pyqcu/solver/_mrhs.py:421`（`"""Solve ``A x_i = b_i`` for every ``i``
in one block Krylov invocation."""`）。

批大小 $K$ 在实现里叫 `batch`，也是 `MRHSSolveResult.block_size`
（`pyqcu/solver/_mrhs.py:497`、`:561`）。

### 1.2 逐个求解 vs 块求解的代价

逐个求解（B 次独立单源 BiCGStab）的代价由两部分构成：

$$
\text{Cost}_{\text{seq}} \;=\;
\underbrace{B \cdot I \cdot C_{\text{matvec}}}_{\text{算子应用}}
\;+\;
\underbrace{B \cdot I \cdot n_{\text{coll}} \cdot C_{\text{Allreduce}}}_{\text{集合通信}}
$$

纯文本：

```text
Cost_seq = B * I * C_matvec  +  B * I * n_coll * C_allreduce
  B       = 右端项个数
  I       = 单源 BiCGStab 迭代数
  n_coll  = 每次迭代的集合通信次数（标量路径约 5 次，见 _linalg.py:69-82）
  C_*     = 单次算子应用 / 单次 Allreduce 的代价
```

`n_coll ≈ 5` 的依据：`pyqcu/torch/tools/_linalg.py:74-79` 的记录——"Each BiCGStab
iteration calls vdot ~5 times"。集合通信的**延迟**项在小格点/多 rank 下常与
matvec 同量级，所以 $B \cdot I \cdot n_{\text{coll}}$ 不是可忽略项。

块求解把两处 $B$ 因子分别压掉：

$$
\text{Cost}_{\text{block}} \;=\;
\underbrace{I_{\text{blk}} \cdot C_{\text{matvec}}^{\text{batch}}}_{\text{批量算子应用}}
\;+\;
\underbrace{I_{\text{blk}} \cdot 3 \cdot C_{\text{Allreduce}}}_{\text{3 次归约，与 } B \text{ 无关}}
\;+\;
\underbrace{I_{\text{blk}} \cdot C_{\text{small}}}_{\text{[a,a] 小系统}}
$$

纯文本：

```text
Cost_block = I_blk * C_matvec_batch + I_blk * 3 * C_allreduce + I_blk * C_small
  I_blk    = 块迭代轮数
  3        = 每轮 3 次 block_vdot -> 3 次 Allreduce，与 B 无关
  C_small  = 一个 [a,a] 稠密小系统的求解代价，a <= 活跃 RHS 数
```

源码位置：`pyqcu/torch/solver/_block_krylov.py:71-76`：

```text
每轮 3 次 block_vdot -> 3 次 Allreduce，与 B 无关（O(1) in B）：
(R~^H R, R^H R) 打包一次、R~^H V 一次、(T^H S, T^H T) 打包一次。
朴素逐对标量实现要 3*B^2 次（B=4 时 48 次），旧单源路径要 5*B 次（B=4 时 20 次）。
末轮真残差复核再加 1 次。
```

单次 `block_vdot` 只有一次 Allreduce，见 `pyqcu/torch/tools/_linalg.py:194`
（`_allreduce_flat(local.reshape(-1), comm=comm)`）与 `:39`（`_allreduce_flat`
的唯一定义）。

### 1.3 块方法的收益与代价

**收益（共享搜索空间）**：$B$ 个右端项共享一个 Krylov 子空间。块的耦合**不是**
来自"一次批量 matvec 处理 B 个向量"（那只是发射摊销），而是来自四个
$[a,a]$ Gram 进入递推：

$$
\rho_k = \tilde R_k^{H} R_k,\quad
\tilde R^{H} V_k,\quad
T_k^{H} T_k,\quad
T_k^{H} S_k
\;\;\in\;\; \mathbb{C}^{a\times a}
$$

纯文本：

```text
rho_k    = R~_k^H R_k         [a,a] Gram
gram_rv  = R~^H V_k           [a,a]
gram_tt  = T_k^H T_k          [a,a]
gram_ts  = T_k^H S_k          [a,a]
  a = 当前活跃右端项数
```

源码位置：`pyqcu/torch/solver/_block_krylov.py:48-49`（"不是...一次批量 matvec
处理 B 个向量..."），以及 `_linalg.py:124-144` 的成本模型注释。

**代价（正交化与小系统）**：三处必须付的账。

| 代价 | 内容 | 源码 |
|---|---|---|
| 正交化 | 每轮一个 $[a,a]$ Hermitian Gram 的 Cholesky 回代（块 QR 的上三角因子） | `_block_krylov.py:249-262` |
| 小系统 | $\beta$ 构造要 2 次小系统求解、$\alpha$ 与 $\omega$ 各 1 次，共 4 次/轮 | `_block_krylov.py:280-304` |
| 残差递推漂移 | 块 BiCGStab **没有残差极小化性质**；宽谱上块 $\omega$ 步失效 | `_block_krylov.py:91-93` |

最后一条是**算法性质而非缺陷**：`pyqcu/solver/_mrhs.py:60-68` 记录实测——在
$\mathrm{cond}=10^4$ 的对角系统上 `variant="block"` **完全不收敛**（800 轮后真残差
0.43）。因此生产默认是 `variant="diagonal"`。

---

## 2. 块 BiCGStab

### 2.1 标量 BiCGStab 回顾

标量 BiCGStab（Sleijpen–van der Vorst 1993）每轮的三个标量系数：

$$
\rho_k = \big(\tilde r,\, r_k\big),\qquad
\alpha_k = \frac{\rho_k}{\big(\tilde r,\, v_k\big)},\qquad
\omega_k = \frac{\big(t_k,\, s_k\big)}{\big(t_k,\, t_k\big)}
$$

纯文本：

```text
rho_k   = <r~, r_k>               影子内积（r~ 固定不变）
alpha_k = rho_k / <r~, v_k>       双正交步长, v_k = A p_k
omega_k = <t_k, s_k> / <t_k, t_k>  最小二乘步长, t_k = A s_k, s_k = r_k - alpha_k v_k
```

源码位置：标量版在旧实现 `pyqcu/torch/tools/_multigrid.py:417` 的
`_bistabcg_batch`；保守路径 `variant="diagonal"` 的同式实现在
`pyqcu/torch/solver/_block_krylov.py:320-340`：

```python
# _block_krylov.py:335-336
def _diagonal_alpha(gram_rv: Any, rho: Any, _rcond: float = 1e-12) -> Any:
    return _diag_matrix(_safe_div(_diagonal_of(rho), _diagonal_of(gram_rv)))
```

递推中的 $\beta$（搜索方向修正）：

$$
\beta_k = \frac{\rho_k}{\rho_{k-1}}\cdot\frac{\alpha_{k-1}}{\omega_{k-1}},
\qquad
p_k = r_k + \beta_k\,\big(p_{k-1} - \omega_{k-1} v_{k-1}\big)
$$

纯文本：

```text
beta_k = (rho_k / rho_{k-1}) * (alpha_{k-1} / omega_{k-1})
p_k    = r_k + beta_k * (p_{k-1} - omega_{k-1} * v_{k-1})
```

源码位置：`_block_krylov.py:322-332`（`_diagonal_beta`），第 0 轮
`rho_prev = alpha = omega = ones([B])` 使 $\beta_0 = \rho_0$（`:324-325`）。

### 2.2 块化：标量 → $B \times B$ 矩阵，除法 → 小矩阵求逆

块版把每个标量系数升级为 $[a,a]$ 矩阵，把除法升级为小系统求解：

$$
\begin{aligned}
\rho_k &= \tilde R_k^{H} R_k && [a,a] \\
\beta_k &= \rho_{k-1}^{-1}\,\rho_k\,\alpha_{k-1}\,\omega_{k-1}^{-1} && [a,a] \\
P_k &= R_k + \big(P_{k-1} - V_{k-1}\omega_{k-1}\big)\beta_k && [a,\cdot] \\
V_k &= A P_k && \text{一次批量 matvec} \\
\alpha_k &= \big(\tilde R^{H} V_k\big)^{-1}\rho_k && [a,a] \\
S_k &= R_k - V_k\alpha_k && [a,\cdot] \\
T_k &= A S_k && \text{一次批量 matvec} \\
\omega_k &= \big(T_k^{H}T_k\big)^{-1}\big(T_k^{H}S_k\big) && [a,a] \\
X_{k+1} &= X_k + P_k\alpha_k + S_k\omega_k && [a,\cdot] \\
R_{k+1} &= S_k - T_k\omega_k && [a,\cdot]
\end{aligned}
$$

纯文本：

```text
rho_k   = R~_k^H R_k                          [a,a]
beta_k  = inv(rho_{k-1}) rho_k alpha_{k-1} inv(omega_{k-1})   [a,a]
P_k     = R_k + (P_{k-1} - V_{k-1} omega_{k-1}) beta_k        [a,inner]
V_k     = A P_k                               一次批量 matvec
alpha_k = inv(R~^H V_k) rho_k                 [a,a]
S_k     = R_k - V_k alpha_k                   [a,inner]
T_k     = A S_k                               一次批量 matvec
omega_k = inv(T_k^H T_k) (T_k^H S_k)          [a,a]  块最小二乘
X_{k+1} = X_k + P_k alpha_k + S_k omega_k     [a,inner]
R_{k+1} = S_k - T_k omega_k                   [a,inner]
  a = 活跃 RHS 数;  inner = 单列自由度总数
```

源码位置：`pyqcu/torch/solver/_block_krylov.py:24-34`（同一组公式的文档形式），
实现分散在 `:280-294`（`_block_beta`）、`:297-299`（`_block_alpha`）、
`:302-304`（`_block_omega`）、主循环 `:552-588`。

行形式块向量右乘的实现约定是 $y_i = \sum_j \text{coeff}[j,i]\,x_j$：

$$
y = \mathrm{coeff}^{T} X
$$

纯文本：

```text
y_i = sum_j coeff[j,i] * x_j        即 y = coeff^T @ X
a = 1 时退化为标量乘 y = coeff * x
```

源码位置：`_block_krylov.py:118-125`（`_apply`）。

**$a=1$ 时必须逐项还原为点 BiCGStab**：这是 B=1 与旧实现走同一条数值轨迹的
依据（`_block_krylov.py:36-37`），也是 tier-0 门 `single_block_relative`
（`pyqcu/test/policy.py:436`，阈值 $10^{-4}$）检查的对象。

### 2.3 rcond 保护

块系数矩阵只有 $[a,a]$（$a \lesssim 16$），稠密直接法没有性能顾虑；但秩亏
必须显式识别，否则 $1/\varepsilon$ 会把整块污染成 NaN。四条路径按优先级：

$$
\text{solve}(M, Y) =
\begin{cases}
0, & M \text{ 或 } Y \text{ 含非有限元} \\
0, & \mathrm{rank}(M) = 0 \\
M^{+}_{\text{trunc}}\,Y, & \mathrm{rank}(M) < a \\
R^{-1}R^{-H}Y,\; M = RR^{H}, & \text{满秩且 hermitian} \\
M^{-1}Y, & \text{满秩（LU）}
\end{cases}
$$

纯文本：

```text
solve(M, Y) 的优先级（_block_krylov.py:219-274）:
  1. M 或 Y 非有限            -> 返回 0（该 RHS 随后冻结/标记未收敛）
  2. rank(M) == 0             -> 返回 0
  3. rank(M) < a              -> 截断 SVD 伪逆 M^+_trunc @ Y（= deflation）
  4. 满秩且 hermitian=True    -> Cholesky 回代 M = R R^H, Y = R^-1 (R^-H Y)
  5. 满秩（其余）             -> LU 直接解（B=1 与旧实现同轨迹依赖这一条）
  兜底: M + rcond*I 的 LU，再失败返回 0
```

数值秩判定用相对阈值：

$$
\mathrm{rank}(M) = \#\{\, s_i : s_i > \tau\,\},\qquad
\tau = \mathrm{rcond}\cdot s_{\max}
$$

纯文本：

```text
rank(M) = #{ s_i : s_i > rcond * s_max }        s_i = M 的奇异值
tau     = rcond * s_max
```

源码位置：`_block_krylov.py:184-201`（`_rank_cut`），截断伪逆在 `:204-216`
（`_pinv_apply`），Cholesky 分支在 `:249-262`。

**为什么必须有截断而不是纯 LU**：LU 面对秩亏矩阵会返回"有限但巨大"的垃圾解。
`_block_krylov.py:189-192` 记录实测——条件数 $2\times10^{18}$ 的
$\omega_{\text{prev}}$ 求逆后，第 5 轮残差从 $10^{-3}$ 跳到 $10^{0}$，第 6 轮崩成
$10^{10}$。

$\omega$ 一步用 Hermitian Gram 的 Cholesky 有明确数学含义：$T^{H}T = R^{H}R$ 的
$R$ 正是 $T$ 块 QR 的上三角因子，$\omega = R^{-1}(R^{-H}T^{H}S)$ 等价于把 $S$
对 $T$ 张成的块空间做正交投影，即 $T^{H}R_{k+1} = 0$ 的块最小二乘
（`_block_krylov.py:53-55`）。

**明确不做的**：不显式对整个活跃块做 MGS 正交化——那会把 $a$ 个右端项混合成
新的正交基，"逐 RHS 收敛锁定"（冻结某个 $b_i$ 的 $x_i$）就失去定义了
（`_block_krylov.py:59-61`）。

### 2.4 伪代码（含 lock 分支）

```text
block_bicgstab(b[B, ...], matvec_batch, tol, max_iter, atol, if_rtol=True,
               lock=True, variant="block", rcond=1e-12,
               reliable_update=None, comm=None)

  X = 0;  R = B;  R~ = B;  P = V = S = T = 0
  rho_prev = alpha_prev = omega_prev = I[a]
  thresholds[i] = max(tol*||b_i||, atol)        # if_rtol=True
  active = { i : ||b_i|| > thresholds[i] }      # 零右端项直接算收敛
  replace_every = (20 if variant=="block" else 0) if reliable_update is None
                  else max(0, reliable_update)

  for it in 0 .. max_iter-1:
      if active is empty: break

      # -- 1. 打包块内积：1 次 Allreduce 同时拿 rho 与各 RHS 残差范数
      packed      = block_vdot([R~_act; R_act], [R_act; R_act])
      rho         = packed[:a, :a]
      norm_active = sqrt(diag(packed[a:, a:]))

      # -- 2a. lock=False 的联合停机（早期版本曾完全缺失这一分支）
      if not lock and all(norm_active <= thresholds[active]):
          recompute  true_residual = B - A X        # 必须用真残差确认
          if all(true_norm[active] <= thresholds[active]):
              mark all active converged;  active = {};  break

      # -- 2b. lock=True 的逐 RHS 锁定：先用递归残差筛选, 再真残差确认
      suspect = { p : norm_active[p] <= thresholds[active[p]] }
      if suspect:
          recompute true_residual = B - A X
      confirmed = { active[p] : true_norm[active[p]] <= thresholds[active[p]] }
      for p in 0..a-1:
          if lock and active[p] in confirmed: mark converged; drop
          else:                               keep
      if dropped:  shrink active / rho / rho_prev / alpha_prev / omega_prev
                   if a == 0: break

      # -- 3..9. 块系数与递推（见 2.2）
      beta  = make_beta(rho, rho_prev, alpha_prev, omega_prev, first)
      P_new = R_act + apply(beta, P_act - apply(omega_prev, V_act))
      V_new = matvec_batch(P_new)                    # 批量 matvec #1
      alpha = make_alpha(block_vdot(R~_act, V_new), rho)     # 1 Allreduce
      S_new = R_act - apply(alpha, V_new)
      T_new = matvec_batch(S_new)                    # 批量 matvec #2
      omega = make_omega(block_vdot(T_new,T_new).upper,
                         block_vdot(T_new,S_new))    # 1 Allreduce
      X[active] += apply(alpha, P_new) + apply(omega, S_new)
      R[active]  = S_new - apply(omega, T_new)

      # -- 9b. reliable update：每 replace_every 轮用真残差覆盖递推残差
      if replace_every and (it+1) % replace_every == 0:
          R[active] = B - A X                        # 真残差
          R~[active] = R[active]
          P = V = S = T = 0  (active 行)
          rho_prev = alpha_prev = omega_prev = I[a];  first = True

      else: rho_prev, alpha_prev, omega_prev = rho, alpha, omega; first = False

      iterations[active] += 1                        # 逐 RHS 计数
      if X 或 R_new 非有限: 标记未收敛; break         # 冻结, 交调用方回退

  # -- 末轮真残差复核（不信任递推残差）
  true_norm     = sqrt(diag(block_vdot(B - A X)))    # 1 Allreduce
  converged[i]  = true_norm[i] <= thresholds[i]
  return X, iterations, converged
```

源码位置逐段对应：`pyqcu/torch/solver/_block_krylov.py:414-464`（初始化与阈值）、
`:482-486`（打包 Gram）、`:497-510`（`lock=False` 联合停机）、`:515-534`
（`lock=True` 真残差确认）、`:552-588`（主体递推）、`:596-609`（reliable update）、
`:618-627`（计数与非有限冻结）、`:646-650`（末轮真残差）。

**注意 `lock=False` 分支的历史缺陷**：早期版本只写了 `lock and ...` 分支，
`lock=False` 时 `keep` 恒为全体、`dropped` 恒为空，于是 `if a == 0: break`
永不触发，**恒定跑满 `max_iter`**。同一良条件数系统的实测对比是
`lock=True` 7/6 轮 vs `lock=False` 200 轮（`_block_krylov.py:492-496`）。

---

## 3. 停机判据（重点）

### 3.1 递归残差 vs 真残差

BiCGStab 的残差是**递推出来的**，不是算出来的：

$$
r_{k+1}^{\text{rec}} \;=\; s_k - T_k\omega_k,
\qquad
r_{k+1}^{\text{true}} \;=\; b - A x_{k+1}
$$

纯文本：

```text
r_rec  = s_k - omega_k * t_k       递推更新, 每轮免费
r_true = b - A x_{k+1}            需要额外一次 matvec
理想上 r_rec ≈ r_true; 实际上 r_rec 会因为舍入累积而"漂移"——报得比真残差好
```

源码位置：递推更新 `_block_krylov.py:587`（`r_new = s_new - _apply(omega, t_new)`），
真残差在 `:501-502` / `:519-520` / `:646-647` 三处独立重算。

**这是本模块最重要的一条实测事实**：旧实现直接信递归残差，结果

```text
7  轮就"收敛"       <- 递归残差已过闸
真残差   6e-02      <- 比门槛大 8 个量级
```

源码位置：`_block_krylov.py:511-514`。改真残差确认后（同一用例）：

```text
101 轮 / 真残差 2.7e-11     <- 真收敛
```

`reliable_update` 默认 20 轮，所以"7 轮假收敛"发生在**第一次残差替换之前**
（`:513-514` 明确指出这一点）——递推残差在那时候从未被校正过。

因此**锁定判据必须是真残差**，`_block_krylov.py:511-517` 的设计是两级筛：
先用免费的递归残差找出 `suspect`（可能已收敛者），只为这几个付出一次
$b - Ax$ 的代价做确认。这样"真残差确认"的开销只在真正可能停机的轮次发生，
而不是每轮每 RHS。

### 3.2 reliable-update

Sleijpen–van der Vorst 的 residual replacement：周期性用真残差覆盖递推残差，
并**重置块系数状态**（否则被替换的残差与旧的 $\rho/\alpha/\omega$ 不自洽）。

$$
R_k \leftarrow b - A X_k,\quad
\tilde R_k \leftarrow R_k,\quad
P_k = V_k = S_k = T_k = 0,\quad
\rho_{k-1},\alpha_{k-1},\omega_{k-1} \leftarrow I
$$

纯文本：

```text
每 N 轮:
  R  <- b - A X          用真残差覆盖
  R~ <- R                影子块同步重置
  P = V = S = T = 0      清空方向块
  rho_prev = alpha_prev = omega_prev = I    折叠状态重置, first = True
  N = replace_every, 每次替换多 1 次批量 matvec
```

源码位置：`_block_krylov.py:596-609`。

**默认值依赖路径，这不是不一致而是有意的**：

$$
N_{\text{default}} =
\begin{cases}
20, & \text{variant="block"} \\
0\;(\text{关闭}), & \text{variant="diagonal"}
\end{cases}
$$

纯文本：

```text
reliable_update=None（默认）时:
  variant="block"    -> replace_every = 20   （不开会停在假收敛）
  variant="diagonal" -> replace_every = 0    （显式关闭）
reliable_update=0  -> 明确关闭，用于对照实验
```

源码位置：`_block_krylov.py:430-431`，理由在 `:428-429` 与 `:390-395`：
保守路径的逐 RHS 系数与单源 BiCGStab 逐位同轨迹，**加上替换反而破坏这个等价性**；
块路径不开替换会停在假收敛（实测：B=4 SPD 系统递归残差 $5\times10^{-9}$ 时真残差
仍 $2\times10^{-6}$；替换后 36 轮达到真残差 $7.4\times10^{-9}$，`:590-595`）。

### 3.3 joint vs per_rhs 的严格定义

两个策略由 `MRHSControl.convergence_policy` 选择
（`pyqcu/api/config.py:142`，字面量校验在 `:151-155`）。

**`"joint"`（联合停机）**：所有右端项一起迭代，直到**最慢**的那个满足自己的判据。

$$
\text{stop} \iff \forall i \in \{1..K\}:\;
\big\|b_i - A x_i^{(k)}\big\| \le \tau_i,
\qquad \tau_i = \max(\text{rtol}\cdot\|b_i\|,\; \text{atol})
$$

纯文本：

```text
stop  <=>  对全部 i=1..K:  ||b_i - A x_i^(k)|| <= tau_i
tau_i =  max(rtol * ||b_i||, atol)          逐 RHS 阈值, 不是全局阈值
循环轮数 = max_i(该 RHS 需要的轮数)          最慢者决定
```

源码位置：`_block_krylov.py:497-510`（`not lock and all(...)` 分支），文档在
`pyqcu/api/config.py:123-127`。

**`"per_rhs"`（逐 RHS 锁定）**：某个右端项的真残差达标后，其 $x_i$ **冻结**并从
活跃集摘除；剩余块继续迭代，$[a,a]$ 小系统只在剩余活跃列上求解，批量 matvec
也只跑活跃块。

$$
\text{active}_{k+1} = \text{active}_k \setminus
\{\, i : \|b_i - A x_i^{(k)}\| \le \tau_i \,\},
\qquad
x_i^{(k+1)} = x_i^{(k)} \;\; \text{for dropped } i
$$

纯文本：

```text
active_{k+1} = active_k 去掉 { i : ||b_i - A x_i^(k)|| <= tau_i }
被摘除的 i: x_i 从此不再更新（冻结）
剩余活跃列构成新的 [a,a] 小系统, a 逐轮可能变小
iterations[i] 只数 i 仍在活跃集的轮次, 所以 sum(iterations) = 总向量 matvec 工作量
```

源码位置：`_block_krylov.py:535-550`（drop 后的 index_select 收缩）、
`:618-619`（逐 RHS 计数），文档在 `pyqcu/api/config.py:129-136`。

两个策略的**阈值**是同一个逐 RHS 公式：门面在 `pyqcu/solver/_mrhs.py:533-535`
独立重算一遍：

```python
# _mrhs.py:533-535
thresholds = tuple(
    max(float(control.rtol) * value, float(control.atol))
    for value in rhs_norm)
```

`if_rtol=False` 时判据退化为绝对量 $\tau = \max(\text{tol}, \text{atol})$
（`_block_krylov.py:453-456`）。默认 `if_rtol=True`，且门面固定传 `True`
（`_mrhs.py:517`）。

### 3.4 为什么两者产出同一解（论证）

**命题**：在同一算子、同一初值 $x_0=0$、同一组阈值下，`joint` 与 `per_rhs`
收敛到**同一个解**（$Ax_i=b_i$ 的唯一解，误差在 $\tau_i$ 内）。

论证要分成两条路径，因为"同一"的严格性**不同**。

#### 路径 A：`variant="diagonal"`（生产默认）——递推逐位解耦

diagonal 路径下所有系数都是**对角** $[a,a]$ 矩阵，即
$\beta = \mathrm{diag}(\beta_1..\beta_a)$、$\alpha = \mathrm{diag}(\alpha_1..\alpha_a)$、
$\omega = \mathrm{diag}(\omega_1..\omega_a)$（`_block_krylov.py:151-156`、`:320-340`）。
代入 $y_i = \sum_j \text{coeff}[j,i]\,x_j$（`:118-125`）得：

$$
\big(\beta P\big)_i = \beta_{ii} P_i,\qquad
\big(\alpha V\big)_i = \alpha_{ii} V_i,\qquad
\big(\omega S\big)_i = \omega_{ii} S_i
$$

纯文本：

```text
diagonal 路径：系数是对角矩阵 => 逐 RHS 完全解耦
  (beta P)_i   = beta_ii   * P_i
  (alpha V)_i  = alpha_ii  * V_i
  (omega S)_i  = omega_ii  * S_i
即第 i 列的递推只含第 i 列，不含任何 j != i 的项
```

于是第 $i$ 列的完整递推是

$$
\begin{aligned}
p_i &\leftarrow r_i + \beta_{ii}\big(p_i - \omega_{ii}^{\text{prev}} v_i\big), &
v_i &\leftarrow A p_i,\\
\alpha_{ii} &= \rho_{ii} \big/ (\tilde r_i, v_i), &
s_i &\leftarrow r_i - \alpha_{ii} v_i,\\
t_i &\leftarrow A s_i, &
\omega_{ii} &= (t_i,s_i)/(t_i,t_i),\\
x_i &\leftarrow x_i + \alpha_{ii} p_i + \omega_{ii} s_i, &
r_i &\leftarrow s_i - \omega_{ii} t_i
\end{aligned}
$$

纯文本：

```text
第 i 列的递推（与其它列无关）：
  p_i       = r_i + beta_ii * (p_i - omega_ii_prev * v_i)
  v_i       = A p_i
  alpha_ii  = rho_ii / <r~_i, v_i>
  s_i       = r_i - alpha_ii * v_i
  t_i       = A s_i
  omega_ii  = <t_i, s_i> / <t_i, t_i>
  x_i      += alpha_ii * p_i  +  omega_ii * s_i
  r_i       = s_i - omega_ii * t_i
这正是标量 BiCGStab 的逐项还原。
```

这就是 `_block_krylov.py:41-43` 所说的"迭代轨迹与 B 次独立单源 BiCGStab
**逐位相同**"。既然各列完全解耦：

1. **drop 第 $i$ 列不改变任何 $j \ne i$ 列的任何一位**。`index_select` 只取行/列
   子集（`_block_krylov.py:539-544`），被取走的行不参与剩余列的任何算式。
2. **drop 的第 $i$ 列 $x_i$ 恒定**。收缩后没有任何就地写入指向它。
3. 所以两条策略对第 $j$ 列产生**完全相同的迭代序列**。差别只在 **$j$ 何时停止
   更新**：`per_rhs` 在 $I_j$（$j$ 达标那一轮）冻结，`joint` 把它继续改到
   第 $I_{\max}=\max_i I_i$ 轮。

因为 $\{x_j^{(k)}\}$ 是同一条序列，两者取的是**同一条轨迹上的两个点**，
且两者都满足判据 $\|b_j - Ax_j\|\le\tau_j$。$\square$

纯文本：

```text
路径 A 的严格结论（diagonal）：
  同一轨迹上的两个点：
    per_rhs: x_j = 轨迹第 I_j 轮      （j 达标即冻结）
    joint:   x_j = 轨迹第 I_max 轮    （全部跑完才停）
  两者都是同一算子同一方程的解，误差都在 tau_j 内。
  per_rhs 的 sum(iterations) 更小；joint 的 x_j 通常更精确（多迭代 I_max-I_j 轮）。
  => "同一解" = 同一轨迹上收敛到同一解的两个近似；不是逐位相同的浮点数组。
```

**注意**：连 `per_rhs` 与 `joint` 的 $x_j$ **逐位相等这件事本身也不成立**，
因为停止轮数不同。逐位相等只在 $I_j = I_{\max}$（所有 RHS 同时达标）时发生。

#### 路径 B：`variant="block"`——递推不解耦

块路径的 $\beta,\alpha,\omega$ 是**满** $[a,a]$ 矩阵，Gram 只在**当前活跃集**上取
（`_block_krylov.py:280-304`、`:483-486`、`:567`、`:578-582`）。于是

$$
\beta_k = \rho_{k-1}^{-1}\,\rho_k\,\alpha_{k-1}\,\omega_{k-1}^{-1}
\quad\text{建立在 } a = |\text{active}_k| \text{ 之上}
$$

纯文本：

```text
块路径：rho / gram_rv / gram_tt / gram_ts 都只在活跃集上取 => 尺寸 a 随 drop 变化
drop 一列后 a 变小 => beta/alpha/omega 都变成另一个 [a-1,a-1] 小系统的解
=> 剩余列的递推系数真的变了（不是只少了被 drop 的那一列）
```

**因此块路径下两条策略不必给出同一轨迹**：drop 会改变剩余列的
$\beta,\alpha,\omega$。两者仍然收敛到**同一方程的解**（$Ax_i=b_i$ 的唯一解），
但那是"解同一问题"意义上的同一，不是"同一迭代序列"意义上的同一。

`MRHSControl` 的文档表述是 "Yields the same solution as ``joint`` (locking changes
only when work stops, not the recurrence)"（`pyqcu/api/config.py:132-135`）。精确读法：

$$
\texttt{"same solution"} \;=\; \text{同一方程的解（误差在 } \tau_i \text{ 内）}
\;\;\ne\;\; \text{逐位相同的浮点数组}
$$

纯文本：

```text
"Yields the same solution as joint" 的精确读法：
  = 同一个方程 A x_i = b_i 的解，误差在 tau_i 内
  != 逐位相同的浮点数组
  严格逐位等价只存在于 diagonal 路径的"同一轨迹"（且要求 I_j == I_max）
  block 路径连"同一轨迹"都不成立（drop 改变剩余列的 beta/alpha/omega）
```

#### 已被验证 / 未验证

**已验证**（与策略选择正交的事实）：`variant="diagonal"` 的迭代轨迹与 B 次独立
单源 BiCGStab 逐位相同，且 `iterations` 序列也相同。tier-0 门
`diagonal_relative`（`pyqcu/test/policy.py:435`，阈值 $10^{-4}$）与
`diagonal_iterations_match`（`pyqcu/test/torch_qcu.py:2778-2780`）正是检查这两条。

**未验证**：`joint` 与 `per_rhs` 的 $x$ 在**同一用例**下的数值差没有专门的
tier-0 门。`block_vs_diagonal`（`pyqcu/test/torch_qcu.py:2781`）比的是 variant
之间，不是策略之间。

### 3.5 per_rhs 的冻结语义与后端拒绝义务

**冻结语义**（必须同时满足三条，缺一条就不是 `per_rhs`）：

| 条件 | 含义 | 源码 |
|---|---|---|
| $x_i$ 不再被写 | drop 后无任何就地写入指向该行 | `_block_krylov.py:539-544` |
| $i$ 不参与小系统 | `rho`/`rho_prev`/`alpha_prev`/`omega_prev` 同步 `index_select` 收缩 | 同上 |
| $i$ 不参与 matvec | 只对活跃块调用 `matvec_batch`，批大小 $a$ 可变化 | `_block_krylov.py:370-371` |

最后一条对调用方是**硬性接口约束**：`matvec_batch` **必须支持任意前导批大小**
（`_block_krylov.py:370-371`："**必须支持任意前导批大小 a**——收敛锁定之后活跃块
会变小，传进来的是原块的一个子集"）。

**后端拒绝义务**：后端无法实现 `per_rhs` 时必须**拒绝**，不得静默降级为 `joint`。

$$
\text{backend} \not\Rightarrow \text{per\_rhs}
\;\Longrightarrow\;
\text{raise MRHSNotSupportedError}
\quad(\text{never silently run joint})
$$

纯文本：

```text
若 backend 无 per_rhs 能力:
    必须抛 MRHSNotSupportedError(declared.explain("per_rhs_locking"))
    禁止静默按 joint 跑完后报告成功
```

源码位置：`pyqcu/solver/_mrhs.py:490-491`：

```python
# _mrhs.py:490-491
if want_lock and not declared.per_rhs_locking:
    raise MRHSNotSupportedError(declared.explain("per_rhs_locking"))
```

`MRHSNotSupportedError` 同时继承 `NotImplementedError` 与 `ValueError`
（`_mrhs.py:115`），并且文档明确它"never a silent fallback trigger"
（`:121-124`）：捕获它再循环单源求解，是**调用方**的显式决定，而且那个决定
重新定义了请求。

`lock` 参数与策略互相校验，矛盾即报错（`_mrhs.py:480-489`）：

$$
\text{lock} \in \{\text{None}\} \;\to\; \text{lock} :=
[\text{policy} = \texttt{"per\_rhs"}],
\qquad
\text{lock} \ne [\text{policy} = \texttt{"per\_rhs"}] \Rightarrow \text{ValueError}
$$

纯文本：

```text
lock=None       -> 取 control.locks_per_rhs  (per_rhs => True, joint => False)
lock 显式给出   -> 若与 policy 推导值不同，抛 ValueError（不静默覆盖）
```

---

## 4. 接口

### 4.1 MRHSControl 字段与校验

`MRHSControl` 是 `SolverControl` 的冻结 dataclass 子类
（`pyqcu/api/config.py:112-163`）。

| 字段 | 类型 | 默认 | 校验 | 源码 |
|---|---|---|---|---|
| `rtol` | float | `1e-8` | 有限且 $\ge 0$，与 `atol` 不得同时为 0 | `config.py:25`, `:36-41` |
| `atol` | float | `0.0` | 有限且 $\ge 0$ | `config.py:26`, `:38-39` |
| `max_iter` | int | `1000` | $> 0$ | `config.py:27`, `:44-45` |
| `min_iter` | int | `0` | $0 \le$ `min_iter` $\le$ `max_iter` | `config.py:28`, `:46-47` |
| `true_residual_every` | Optional[int] | `None` | 若给出须 $>0$ | `config.py:29`, `:48-52` |
| `require_true_residual` | bool | `False` | — | `config.py:30` |
| `residual_scope` | ResidualScope | `FULL` | 合法枚举 | `config.py:31`, `:53-55` |
| `block_size` | Optional[int] | `None` | `None` 或正整数 | `config.py:141`, `:146-150` |
| `convergence_policy` | str | `"joint"` | `"joint"` / `"per_rhs"` | `config.py:142`, `:151-155` |

`locks_per_rhs` 是派生属性，不是字段：

$$
\text{locks\_per\_rhs} \;=\; [\,\text{convergence\_policy} = \texttt{"per\_rhs"}\,]
$$

纯文本：

```text
locks_per_rhs = (convergence_policy == "per_rhs")     只读属性, 不是字段
```

源码位置：`config.py:159-163`。

**`block_size` 的语义**（`config.py:116-119`）：`None` 表示"从数组取";
声明值时**必须**与实际批校验，否则一个被静默截断的块会被当成完整块求解。

$$
\text{declared} \ne \text{None} \Rightarrow
\text{declared} = K_{\text{batch}},
\quad\text{else raise ValueError}
$$

纯文本：

```text
block_size=None        -> B 取自 b_batch.shape[0]
block_size=<int>       -> 必须等于 b_batch.shape[0]，不等就 ValueError
                          目的: 防止静默截断的块被当成完整块求解
```

源码位置：门面侧的校验 `pyqcu/solver/_mrhs.py:498-501`。

### 4.2 solve_mrhs 签名与返回

```python
# pyqcu/solver/_mrhs.py:410-420（签名原文）
def solve_mrhs(
        *,
        backend: str,
        operator: Any,
        b_batch: Any,
        control: MRHSControl,
        variant: str = "diagonal",
        lock: Optional[bool] = None,
        comm: Any = None,
        verbose: bool = False,
) -> MRHSSolveResult:
```

**关键字专用**（前置 `*`）：所有参数都必须按名字传，避免
`backend`/`operator`/`b_batch` 位置混淆。

| 参数 | 契约 | 源码 |
|---|---|---|
| `backend` | `"torch"` / `"cuda"` / `"kupl"`；未知值 `ValueError` | `_mrhs.py:465-468` |
| `operator` | 暴露 `apply_batch` / `matvec_batch` / `block_apply`；或裸可调用（不带 `apply`） | `_mrhs.py:112`, `:393-407` |
| `b_batch` | `[B, ...]`，前导轴是批维 | `_mrhs.py:494-503` |
| `control` | 必须是 `MRHSControl`，否则 `TypeError` | `_mrhs.py:473-474` |
| `variant` | `"diagonal"`（默认）/ `"block"`；`-` 归一为 `_` | `_mrhs.py:475-478` |
| `lock` | `None` 取 policy；矛盾即 `ValueError` | `_mrhs.py:480-491` |
| `comm` | 转发给块内积；MPI 下每次归约一次 Allreduce | `_mrhs.py:449-452` |
| `verbose` | 转发求解器逐轮 trace | `_mrhs.py:453-454` |

`backend` 在**触碰 operator 或数据之前**先做能力门（`_mrhs.py:469-472`：
"Fail closed, loudly, before touching the operator or the data."）。

### 4.3 MRHSSolveResult 字段

`MRHSSolveResult` 是冻结 dataclass，逐 RHS 结果按给定顺序排成元组
（`pyqcu/solver/_mrhs.py:262-390`）。

| 字段 | 类型 | 含义 |
|---|---|---|
| `x` | Any | `[B, ...]` 解块 |
| `backend` | str | 归一化后的后端名 |
| `variant` | str | `"diagonal"` / `"block"` |
| `method` | str | 固定 `"bicgstab"`（`_mrhs.py:551`） |
| `status` | SolveStatus | 全部收敛才 `CONVERGED` |
| `converged` | bool | `all(converged_per_rhs)` |
| `iterations` | Tuple[int, ...] | 第 `i` 项**只数** $i$ 仍在活跃集的轮次 |
| `true_residual` | Tuple[float, ...] | 门面独立重算的 $\|b_i - A x_i\|$ |
| `relative_true_residual` | Tuple[float, ...] | $\|b_i - A x_i\| / \|b_i\|$ |
| `converged_per_rhs` | Tuple[bool, ...] | 逐 RHS 收敛标志（真残差判据） |
| `thresholds` | Tuple[float, ...] | $\tau_i = \max(\text{rtol}\|b_i\|, \text{atol})$ |
| `rhs_norm` | Tuple[float, ...] | $\|b_i\|$ |
| `residual_scope` | ResidualScope | 固定 `FULL`（`_mrhs.py:560`） |
| `block_size` | int | 批大小 $B$ |
| `convergence_policy` | str | 实际策略 |
| `solve_seconds` | Optional[float] | 门面内计时（**含**真残差复算） |
| `diagnostics` | Mapping | 只读字典，见下 |

`iterations` 的语义有精确后果：

$$
\sum_{i=1}^{K} \text{iterations}[i] \;=\;
\text{总向量 matvec 工作量}
$$

纯文本：

```text
sum(iterations) = 总向量 matvec 工作量
  per_rhs 策略: 各 RHS 早期冻结 => sum < K * I_blk
  joint 策略:   全部跑到最后    => sum = K * I_blk
所以 sum(iterations) 是两种策略唯一有意义的"工作量"口径，不是 max(iterations)。
```

源码位置：`_mrhs.py:268-271`（字段文档）、`_block_krylov.py:408-412`
（`iterations_per_rhs[i]` 的定义）。

`diagnostics` 的键（`_mrhs.py:564-572`）：`block_iterations`、
`iterations_per_rhs`、`solver_converged_mask`、`mask_mismatch_rhs`、
`collective_per_reduction`、`true_residual_recomputed`、`batch_matvec_calls`
（值为 `None`——"由调用方的 operator 计量，门面不插桩"，有意不填）。

**`mask_mismatch_rhs`** 是求解器自报收敛集与门面真残差收敛集的差集：

$$
\text{mismatch} = \{\, i : \text{solver\_mask}_i \ne \text{converged\_per\_rhs}_i \,\}
$$

纯文本：

```text
mismatch = { i : solver_mask[i] != converged_per_rhs[i] }
非空即说明求解器自报的收敛与独立真残差判据不一致——这是必须调查的信号，
不是可以忽略的噪声。
```

源码位置：`_mrhs.py:545-546`。

两个投影方法：`per_rhs(i)` 把单个右端项投到 `SolveResult`
（`_mrhs.py:332-361`），`solve_result()` 给块聚合，其 `final_residual` 取
**最大**真残差（`_mrhs.py:376-380`）——

$$
\text{final\_residual}^{\text{agg}} = \max_i \|b_i - A x_i\|
$$

纯文本：

```text
solve_result().final_residual = max_i ||b_i - A x_i||
聚合视图只有全部 RHS 收敛才 converged=True
```

### 4.4 fail-closed 策略

后端能力矩阵是单向的常量表，未知后端**拒绝而非猜测**
（`pyqcu/solver/_mrhs.py:104-108`）。

| backend | batch matvec | per-RHS locking | block Krylov | 状态 |
|---|---|---|---|---|
| `torch` | yes（`[B, ...]`） | yes（active set） | yes | supported |
| `cuda` | no | n/a | no | fail-closed |
| `kupl` | no | n/a | no | fail-closed |

源码位置：`_mrhs.py:39-45`（表）、`:104-108`（`_BACKEND_MATRIX`）、
`:169-182`（`mrhs_capabilities`）、`:185-198`（`mrhs_backend_matrix`）。

**为什么 cuda/kupl 必须失败而不是循环单源**：C++ ABI 只有单场入口，
`_fermion_out`/`_fermion_in` 是单指针，整个 ABI 头与 Python 绑定里
**没有 `num_src`**（`_mrhs.py:20-27`）。静默循环会报一个"批量"耗时，实际是
N 次顺序求解，并且掩盖了一个事实：所请求的能力不存在。

拒绝消息本身是契约的一部分（`_mrhs.py:153-158`）：

```text
backend='cuda' 没有批量（block/MRHS）能力：C++ ABI 只有单场入口，
_fermion_out/_fermion_in 单指针、无 num_src，multigrid.cu 里的 batch 是格点分块
而非右端项批。当前后端不支持批量，请用 backend='torch'
（不会静默回退成 N 次循环单源）。
```

**一个容易混淆的点**：`cpp/*/qcu/src/multigrid.cu` 里的 `batch` 是**格点分块**
（lattice blocking），不是右端项批（`_mrhs.py:47-49`）。两者不可混用。

### 4.5 张量布局 `[B, ...]` 与生产实例 `[4,3,X,Y,Z,T/2]`

块张量的**前导轴恒为批维**，其余维度任意（会被展平）：

$$
b \in \mathbb{C}^{B \times n},\qquad
n = \prod_{d \ge 1} \text{shape}[d]
$$

纯文本：

```text
b: [B, ...] -> 展平成 [B, n],  n = prod(shape[1:])
前导轴 = 批维（右端项序号）
其余维度 = 单列自由度, 顺序无关（只影响 reshape, 不影响内积）
```

源码位置：`_mrhs.py:434-436`、`pyqcu/torch/tools/_linalg.py:145-155`
（`_as_block_matrix`）、`_block_krylov.py:111-115`（`_inner_size`）。

**生产布局** `[B, e, X, Y, Z, T/2]`（`_mrhs.py:436`、`_block_krylov.py:366-367`）：

| 轴 | 含义 | 典型值 |
|---|---|---|
| `B` | 右端项批（MRHS 槽） | 4（4 个 spin 槽） |
| `e` | spin（Dirac 指标） | 4 |
| 第 2 轴 | color | 3 |
| `X, Y, Z` | 空间 | 16, 16, 16 |
| `T/2` | 时间的一半（奇偶压缩） | 16（$T=32$） |

perambulator 用例的实例是 `(ns, ns, 3, lx, ly, lz, lt)`，`ns = 4`
（`pyqcu/testing/simple/perambulator_case.py:844-845`、`:859-860`），即
`[4, 4, 3, ...]`——第一个 4 是 MRHS 槽，第二个 4 是场自身的 spin 轴。两者的
区别在源码里有明确注释（`perambulator_case.py:856-858`："Four RHS, each with one
spin component filled... the field's own spin axis `i` is free"）。

`matvec_batch` 必须接受**任意**前导批大小（`_block_krylov.py:370-371`），
因为锁定后传入的是原块的子集。Torch `dslash.operator` 实现了这个入口
（`pyqcu/torch/dslash/_operator.py:277`，另见 `:183`、`:424` 的两个同类实现）。

---

## 5. 精度与数值行为

### 5.1 c64 / c128 极限

真残差的可达下限由工作精度决定，不是由容差决定：

| 精度 | 真残差下限 | 与 eps 的关系 |
|---|---|---|
| c64（complex64） | $8.8\times10^{-8}$ | $0.74\,\varepsilon_{32}$（$\varepsilon_{32}=1.19\times10^{-7}$） |
| c128（complex128） | $5.56\times10^{-16}$ | $2.5\,\varepsilon_{64}$（$\varepsilon_{64}=2.22\times10^{-16}$） |

纯文本：

```text
c64 : 真残差下限 8.8e-08      0.74 * eps32   (eps32 = 1.19e-07)
c128: 真残差下限 5.56e-16     2.5  * eps64   (eps64 = 2.22e-16)
两个都是"相对真残差" ||b - A x|| / ||b|| 的可达下限。
c128 的下限高于 eps64 一个因子 2.5，是 Krylov 递推累积舍入的正常量级。
```

这是**下限**，不是浪费：把 `rtol` 设到下限以下，求解器只会跑满 `max_iter` 并
报告未收敛。tier-0 的 `solve` 门据此定档（`pyqcu/test/policy.py:275-289`）：

$$
\text{gate}_{\text{solve}} =
\begin{cases}
10^{-3}, & \texttt{c64} \\
10^{-6}, & \texttt{c128}
\end{cases}
$$

纯文本：

```text
solve 门: c64 = 1e-3, c128 = 1e-6        （policy.py:278, :284）
compare 门: c64 = 1e-5, c128 = 1e-10     （policy.py:277, :283）
```

`compare` 相对 `solve` 紧两个量级，因为它比的是**同一条路径的两份实现**
（如 `diagonal` vs 单源），而 `solve` 比的是相对算子残差。

### 5.2 rcond 与小矩阵求逆

`rcond` 是相对阈值，与矩阵的**绝对尺度无关**：

$$
\tau = \mathrm{rcond} \cdot s_{\max}(M),
\qquad \text{默认 } \mathrm{rcond} = 10^{-12}
$$

纯文本：

```text
tau  = rcond * s_max(M)        相对阈值，随矩阵尺度缩放
rcond 默认 1e-12               （_block_krylov.py:355, _solve_small :219）
截断: s_i <= tau 的奇异值视为 0 -> 该方向被 deflate, 不放大成 1/eps
```

源码位置：`_block_krylov.py:355`（`block_bicgstab` 的形参默认值）、
`:219-220`（`_solve_small` 的 `rcond: float = 1e-12`）、`:199`、`:208`
（两处 `cutoff` 计算）。

三处 `rcond` 消费者，语义一致：`_rank_cut`（`:184`）、`_pinv_apply`（`:204`）、
`_solve_small` 的兜底 `M + rcond·I`（`:272`）。**`rcond` 不是一个"容差"**，
它没有"收敛"含义——它只决定哪个块方向算数值零。

**为什么 $10^{-12}$ 是合理默认**：$[a,a]$ 的 Gram 是块内积，其相对奇异值低于
$10^{-12}$ 意味着两个方向在双精度下已线性相关（或某列已收敛到机器精度）。
这时继续求解只会在 $10^{12}$ 量级上放大舍入误差；deflate 掉才是对的。
c64 下 $10^{-12}$ 远低于 $\varepsilon_{32}\approx1.2\times10^{-7}$，所以
**c64 上的有效阈值实际由单精度舍入主导**，`rcond` 很少成为约束。

### 5.3 宽谱块为何用 `block_finite` 而非 `block_residual` 判据

tier-0 门 `block_krylov` 组里两条判据的地位是**不对等**的
（`pyqcu/test/policy.py:434-447`）：

| 观测 | 判据 | 门槛 | 作用 |
|---|---|---|---|
| `block_residual` | `le: "solve"` | dtype solve 门（c64 1e-3） | 记录 $\max_i\|Ax_i-b_i\|/\|b_i\|$ |
| `block_finite` | `eq: True` | 有限即过 | **正确性门** |
| `block_converged` | `eq: True` | 全 RHS 收敛 | 收敛门 |
| `block_iterations_max` | `gt: 0` | 至少 1 轮 | 防空跑 |

纯文本：

```text
block_residual      <= solve 门（c64 1e-3 / c128 1e-6）  —— 记录, 可回归捕获
block_finite        == True                              —— 正确性门（不是残差门）
block_converged     == True                              —— 收敛门
block_iterations_max >  0                                —— 防空跑
```

源码位置：`pyqcu/test/policy.py:443-446`（判据表）、
`pyqcu/test/torch_qcu.py:2808-2812`（赋值与注释）。

**理由链**（这是必须写清的三段，不能只写结论）：

1. 块 BiCGStab **没有残差极小化性质**。$\omega$ 一步是块最小二乘
   $\min_\omega \|S - T\omega\|$，块下它不是逐列极小化，宽谱上会失效
   （`_block_krylov.py:91-93`、`:53-58`）。
2. 因此"块路径残留大"**不构成实现缺陷的证据**——它是算法性质。把
   `block_residual` 设成正确性门，会把一个正确的宽谱失败判成实现回归。
3. 但也不能不设上限：否则该门**恒真、捕获不了回归**。所以保留
   `block_residual le: solve`（在 tier-0 的良条件数小格点上它确实可达），
   同时把**正确性**交给 `diagonal_relative` / `single_block_relative`
   （`policy.py:435-436`，阈值 $10^{-4}$）——那两条比的是"同一路径的两种实现"，
   与算子条件数无关。

**一个真实的历史判据缺陷**（`policy.py:437-442` 记录）：早先观察到的
`block_residual = 4.2` 不是块方法的失败，而是 `per_rhs` 判据写成
$\|Ax - x\|$ 而非 $\|Ax - b\|$ 造成的**度量错误**。修正后 c64 实测
$9.99\times10^{-7}$（`tol=1e-6`，44 轮）。

**这条教训的通用形式**：残差度量必须写成 $\|Ax-b\|$；任何
$\|Ax - \text{其它东西}\|$ 的形式都是一个可以在小格点上"通过"的 bug。

---

## 6. 与 QUDA invertMultiSrc 的对照

### 6.1 算法对应

| 维度 | QUDA `invertMultiSrc` | PyQCU `solve_mrhs` |
|---|---|---|
| 入口 | `invertMultiSrcQuda(void **_hp_x, void **_hp_b, QudaInvertParam*)` | `solve_mrhs(backend=..., operator=..., b_batch=..., control=...)` |
| 块内积 | 块 BLAS（`blas::norm2`、`blas::xmyNorm`）一次处理 N 个场 | `block_vdot` 一次 Allreduce 给完整 Gram |
| 递推 | 真块 BiCGStab（`cvector_ref<ColorSpinorField>&`） | 真块 BiCGStab（`variant="block"`） |
| 收敛 | QUDA 自身停机 + 可选真残差 | 求解器自报 + 门面独立真残差 |
| 预处理 | `QUDA_DIRECT_PC_SOLVE`（even-odd Schur） | 取决于传入的 operator |

源码位置：PyQCU 侧 `pyqcu/solver/_mrhs.py:410`、`pyqcu/torch/tools/_linalg.py:158`；
QUDA 侧的算法对应关系记录在 `pyqcu/torch/solver/_block_krylov.py:9-15`
（`lib/inv_bicgstab_quda.cpp:80` 的 `BiCGstab::operator()`、`:85` 的
`blas::norm2(b)`、`:122` 的 `blas::xmyNorm(b, r)`）。

### 6.2 实测（`[16,16,16,32]`，两端真残差）

perambulator 实测，格点 $[16,16,16,32]$、c128、`ne=4`：

| 实现 | 入口 | rank | 迭代 | 秒 | 真残差 |
|---|---|---|---|---|---|
| QUDA | `invertMultiSrc` | 4 | **57** | **2.68** | $5.73\times10^{-9}$ ~ $6.93\times10^{-9}$ |
| PyQCU | `solve_mrhs`（Torch） | — | **111** | **1318.91** | 同量级 |

纯文本：

```text
格点 [16,16,16,32]  c128  ne=4
QUDA  invertMultiSrc   4 rank    57 iter     2.68 s     真残差 5.73e-09 ~ 6.93e-09
PyQCU solve_mrhs       Torch     111 iter  1318.91 s     真残差 同量级
```

**两端真残差同量级（$5.73\times10^{-9}$ ~ $6.93\times10^{-9}$）**，这排除了
"某一端没真收敛"这一解释。迭代数差约 $1.95\times$、墙钟差约 $492\times$：
**这两个倍数必须分开讨论**，墙钟差里含后端实现效率（Torch vs CUDA 内核）与
单 rank 规模的差异，不能只归因于算法。

### 6.3 三个候选原因（必须同时列出）

迭代数 $111$ vs $57$ 有**三个独立候选原因**，只归一个都是错的。三个都成立时，
迭代数差异在数值上**不可分配权重**——必须先逐项对齐才能归因。

---

#### 候选 1：预处理不同

QUDA 用 `QUDA_DIRECT_PC_SOLVE`，即 even-odd Schur 预处理：先解
$M_{\text{oo}} - M_{\text{oe}}M_{\text{ee}}^{-1}M_{\text{eo}}$ 上的 $2N$ 维系统，
再回代。同一算子、同一迭代法，Schur 化后的条件数更小，迭代数就更少。

**同时**：PyQCU 的 perambulator 用例走的是 `dslash.operator(...)`，是**完整 4D 算符**：

```python
# pyqcu/testing/simple/perambulator_case.py:805-806
op = dslash.operator(U=U, clover_term=clover, kappa=kappa, u_0=u0,
                     verbose=False)
```

```text
# pyqcu/torch/dslash/_operator.py:295-296
class operator:
    """Full ``D = D_hop + D_sit`` Wilson/Clover operator.
```

纯文本：

```text
QUDA:   QUDA_DIRECT_PC_SOLVE   -> even-odd Schur 约化后的 2N 维系统
PyQCU:  dslash.operator(...)   -> 完整 4D 算符 D = D_hop + D_sit（4N 维）
两者解同一个物理问题的不同等价形式，Krylov 迭代数不可直接相减。
```

源码位置：`perambulator_case.py:805-806`、`_operator.py:295-297`。

**但必须同时写清一个反驳**：这不等于"PyQCU 没有 Schur 路径"。PyQCU **有**：

```text
pyqcu/torch/solver/__init__.py:21            ParitySchurOperator as ParitySchurOperator
pyqcu/torch/solver/_multigrid_core.py:2139   class ParitySchurOperator
pyqcu/torch/solver/_krylov_drivers.py:95     CGOperator.SCHUR: "schur_cg"
```

纯文本：

```text
PyQCU 已具备、但 perambulator 用例未使用：
  ParitySchurOperator            pyqcu/torch/solver/__init__.py:21
                                 pyqcu/torch/solver/_multigrid_core.py:2139
  schur_cg（CGOperator.SCHUR）   pyqcu/torch/solver/_krylov_drivers.py:95
正确表述：不是"PyQCU 没有 Schur"，而是"该用例没走 Schur"。
```

所以候选 1 是一个**可对齐的配置差异**，不是能力缺失。

---

#### 候选 2：`t_boundary` 不一致

两端的默认时间边界**符号相反**：

```text
# pyqcu/testing/simple/perambulator_case.py:1230
parser.add_argument("--t-boundary", type=int, choices=(1, -1), default=-1,
                    help="-1 anti-periodic time (reference default), 1 periodic")

# pyqcu/testing/simple/perambulator_quda_bench.py:162
parser.add_argument("--t-boundary", type=int, choices=(1,), default=1,
                    help="periodic time boundary. Only 1 is accepted: ...")
```

纯文本：

```text
perambulator_case.py       --t-boundary choices=(1,-1)  default=-1  反周期（时间）
perambulator_quda_bench.py --t-boundary choices=(1,)    default= 1  周期（时间）
两者默认值不同 => 解的是不同的算符（时间方向差一个边界相位）
=> 迭代数不可比。这与候选 1 是独立的两件事。
```

QCU 侧反周期通过把 $t=T-1$ 的 $\mu=3$ link 取负实现
（`perambulator_case.py:790-797`）：

$$
U_3(x,y,z,T-1) \;\longleftarrow\; -\,U_3(x,y,z,T-1)
$$

纯文本：

```text
t_boundary == -1 时:  U[:, :, 3, :, :, :, -1] *= -1      （在 smear 之后执行）
顺序不可交换：PyQUDA loadGauge 先 copy、再 setAntiPeriodicT()、再交给 QUDA，
所以必须先 smear 再取负；反过来会改变边界 staple，两端解不同算符。
```

源码位置：`perambulator_case.py:790-797`（取负）、`:1230`（默认值）；
`perambulator_quda_bench.py:162`（只接受 $+1$）。相位语义的完整定义见
`docs/boundary_phase.md`。

---

#### 候选 3：块 vs 单 RHS 的口径不同

即使预处理与边界都对齐，两端的"迭代数"定义仍可能不是同一件事：

| 项 | QUDA `invertMultiSrc` | PyQCU `solve_mrhs` |
|---|---|---|
| 块大小 | Ns = 4（4 个 spin 分量打包） | `block_size` = 4（`MRHSControl.block_size`） |
| 策略 | QUDA 自身 | `convergence_policy="per_rhs"`（`perambulator_case.py:841-842`） |
| 迭代数取法 | QUDA 报告的单值 | `max(iterations)`（`perambulator_case.py:898`） |

纯文本：

```text
perambulator_case.py:841-842
  MRHSControl(rtol=tol, atol=0.0, max_iter=maxiter,
              block_size=ns, convergence_policy="per_rhs")
perambulator_case.py:898
  "iterations": int(max(iterations) if iterations else 0)

=> PyQCU 报的是 max(iterations_per_rhs)，不是 sum，也不是 block_iterations。
   per_rhs 策略下 max(iterations) = 最慢 RHS 的轮数 = block_iterations
   （_mrhs.py:565 的 "block_iterations": max(iterations)）。
   若 QUDA 报的是"块迭代轮数"，两者同口径；若 QUDA 报的是"总 matvec 次数"
   或"每 RHS 平均"，则口径不同，差值里就有一部分是定义差而非算法差。

   注意：迭代/向量 matvec 总工作量应该用 sum(iterations_per_rhs)
   （_mrhs.py:268-271），而 sum 在 per_rhs 下严格小于 block_size * max。
```

源码位置：`perambulator_case.py:841-842`、`:898`、`pyqcu/solver/_mrhs.py:565`、
`_mrhs.py:268-271`。

**三个候选的独立性**：候选 1 改变系统维度与条件数、候选 2 改变算符本身、
候选 3 改变计数定义。三者的效应**可叠加且无法从单组数字分离**，所以
$111/57 \approx 1.95$ 这个比值本身没有解释力。

### 6.4 结论：先对齐再归因

**结论**：$111$ vs $57$ 这个差异**目前不可归因**。三个候选必须逐项对齐后
才允许比较迭代数：

1. **预处理**：让 PyQCU 侧也走 `ParitySchurOperator` + `schur_cg`
   （`pyqcu/torch/solver/__init__.py:21`、`_krylov_drivers.py:95`），或反过来让
   QUDA 侧关掉 `QUDA_DIRECT_PC_SOLVE`。
2. **边界**：两端的 `t_boundary` 必须相同（当前默认值 $-1$ vs $+1$ 不同）。
3. **计数口径**：确认两端报的"迭代数"是同一件事（块轮数 / max / per-RHS 平均 /
   总 matvec）。

纯文本：

```text
对齐顺序（前三步不可交换）:
  step 1  统一 t_boundary（当前 PyQCU 默认 -1、QUDA bench 默认 +1）
  step 2  统一预处理（Schur vs 完整 4D）
  step 3  统一迭代数口径（block_iterations / max / sum / 总 matvec）
  step 4  才允许比较迭代数
  step 5  墙钟比较还需硬件与后端身份（见 AGENTS.md「性能对比口径」）

在对齐之前，只允许说：
  - 两端真残差同量级（5.73e-09 ~ 6.93e-09）  <- 唯一可比的结论
  - 迭代数与墙钟不可比                      <- 必须显式声明
```

**为什么这个顺序不能省**：step 1 与 step 2 改变的是**算符**，step 3 改变的是
**计数定义**。若 step 3 未对齐，即使 step 1/2 都对齐了，$111$ 与 $57$ 仍可能是
两个不同的量；若 step 1/2 未对齐，即使计数口径一致，比的是两个不同的算子。

墙钟的 $492\times$ **尤其不能**作为"PyQCU 慢 492 倍"的结论：它混入了 Torch
逐算子实现与 QUDA 手写 CUDA 内核的差异、rank 数差异（4 rank vs 单 rank 规模），
以及上述三个算法/口径级差异。按 `AGENTS.md` 的「性能对比口径」，硬件信息缺失的
墙钟只能标注为"不可比"。

---

## 7. 已知限制

本节列出的都是**未验证**或**已定位未修复**的问题，不是"待优化项"。

### 7.1 域分解 MPI 未验证

**只测过 replicated + 全局 Gram**。多 rank 实测到 2 rank：

```text
python3 data/tmp/quda-pyqcu/test_block_krylov.py   （2 rank, ALL PASS）
```

源码位置：`_block_krylov.py:86-90`。

**`n_rank > 2` 未跑。** 具体未覆盖的路径：

| 项 | 状态 |
|---|---|
| 2 rank（replicated 布局 + 全局 Gram） | 已验证 ALL PASS |
| `n_rank > 2` | **未验证** |
| 域分解（每 rank 只拥有格点的一个子域）下的批量 matvec | **未验证** |
| 多 rank + `variant="block"` | **未验证**（2 rank 测的是哪条 variant 见测试脚本，本文不做推断） |
| 多 rank 的真实残差复核开销 | **未验证** |

**能说的**：本模块**没有任何 rank 局部内积**，所有标量都走 `block_vdot`
（单次 Allreduce 的全局 Gram），所以**系数与判停在 2 rank 下逐位一致**
（`_block_krylov.py:86-88`）。这是"设计上多 rank 正确"的必要条件，
不是充分条件——域分解还要求每 rank 的算子正确，而 7.3 说明这一条**当前不成立**。

### 7.2 `per_rhs` 多 rank 下各 rank 的锁定集合一致性未验证

**风险**：`per_rhs` 的活跃集是可变的，且各 rank 依据 `block_vdot` 的**全局**
Gram 判停——判据本身是全局的，所以各 rank 的 `confirmed` 集合**在数值上应当
相同**。但以下三点使"应当"不等于"已验证"：

| 风险点 | 后果 | 状态 |
|---|---|---|
| 各 rank 的锁定集合若不一致 | `index_select` 后批大小 $a$ 在不同 rank 上不同 | **未验证** |
| $a$ 不一致 + 批量 matvec 跨 rank 通信 | **死锁**（collective 参与方形状/次数不同） | **未验证** |
| $a$ 不一致但不死锁 | **错解**（各 rank 解不同的块） | **未验证** |

$$
a^{(\text{rank } r)} = |\text{active}^{(r)}|
\;\text{ 必须跨 } r \text{ 相同，否则 } \texttt{index\_select} \text{ 后的集合通信不对称}
$$

纯文本：

```text
a^(r) = |active^(r)|          第 r 个 rank 的活跃批大小
前向路径要求: 对全部 r, a^(r) 相同
若不同:
  - 批量 matvec 走跨 rank 通信 -> 集合通信对称性破裂 -> 死锁
  - 不走通信                 -> 各 rank 解不同的块 -> 错解
当前状态: 未验证（没有 n_rank>2 的 per_rhs 实测）
```

**为什么"判据是全局的"不足以证明安全**：真残差确认走 `block_vdot`，返回的是
全局 Gram，所以**置信区间内**各 rank 看到同一个 $\|b_i - Ax_i\|$。但：

1. 浮点比 `<=` 在阈值**边界**上可能因最后一次 Allreduce 的归约顺序不同而在
   不同 rank 上给出不同结论。归约顺序在同一 communicator 内通常一致，
   但**这一点未在多 rank `per_rhs` 下验证过**。
2. 7.3 的分域算符错误会让不同 rank 的 $Ax_i$ 不同，从而真残差不同，
   从而锁定集合**必然**不同。

**当前建议**：多 rank 下只用 `convergence_policy="joint"`（或 `variant="diagonal"`
+ `joint`）。这不是"已验证的安全"，是"已知风险更少"。

### 7.3 跨 rank 迭代数不一致（已知缺陷）

**这是已知缺陷，不是测量噪声。**

L24×64、c64、同一 gauge：

| rank 数 | 迭代 | 真残差 |
|---|---|---|
| 1 | **18** | $4.510691\times10^{-7}$ |
| 2 | **19** | $2.357883\times10^{-7}$ |
| 4 | **20** | $1.111820\times10^{-7}$ |

纯文本：

```text
L24x64  c64  同一 gauge
1 rank:  18 iter   真残差 4.510691e-07
2 rank:  19 iter   真残差 2.357883e-07
4 rank:  20 iter   真残差 1.111820e-07
```

**这不是可接受的扩展性差异**。Krylov 迭代序列只由**算子与右端项**决定，
与分域方式无关：

$$
A x = b \;\Longrightarrow\;
\{x_k\} \text{ 只依赖 } (A, b, x_0, \text{精度}),\;
\text{不依赖 rank 划分}
$$

纯文本：

```text
Krylov 迭代序列由 (A, b, x_0, 工作精度) 唯一决定
分域方式只影响每个 rank 算哪一块，不改变数学上的迭代序列
所以 1r=18 / 2r=19 / 4r=20 说明多 rank 下 A 的实现与单 rank 不同
```

**根因已定位**：**split 路径算符错误**，"与 $\gamma_5$ 破缺同源"——即多 rank
把算符拆到各 rank 计算时，$\gamma_5$ 相关的符号/相位处理与单 rank 不一致。
这是**实现缺陷**，不是算法差异，也不是浮点噪声（18→20 轮是单调的，
且真残差同时变好，说明多 rank 下解的是一个**略有不同**的算子）。

**影响范围**（诚实边界）：

| 结论 | 是否仍成立 |
|---|---|
| 单 rank 迭代数是该算子的真实 Krylov 迭代数 | 是 |
| 多 rank 迭代数**不可**与单 rank 比较 | 是 |
| 多 rank 迭代数**不可**跨 rank 数比较 | 是 |
| 多 rank 解是真解 | 需要独立真残差确认；真残差已在表中（$10^{-7}$ 量级） |
| 多 rank 与单 rank 解的是同一算子 | **否**（这就是缺陷） |

因此任何"多 rank 加速比"或"扩展性"结论都不能用迭代数作为不变量；
`AGENTS.md` 要求"迭代数与独立真残差是机器无关的强判据"——在当前状态下，
**迭代数只在同一 rank 数内是强判据**。这一条必须显式降级，直到 split 路径修复。

**未验证**：修复后的回归不存于此工作区；本文不声称该缺陷已修。

---

## 8. 与其它三份文档的关系

| 文档 | 关系 |
|---|---|
| `docs/boundary_phase.md` | 定义 $t$ 方向边界相位（周期 $+1$ / 反周期 $-1$）。**§6.3 候选 4 与 §6.4 step 1 直接依赖它**：本文的 QUDA 对照因两端 `t_boundary` 默认值不同而不可比，相位语义与实现位置以该文档为准。 |
| `docs/stout_smear.md` | 定义 stout smearing 的 SU(3) 指数化与约定。**§6 的 perambulator 用例先 smear 再取负边界 link**（`perambulator_case.py:782-797`），涂抹约定与 link 顺序由该文档负责；本文只引用其结论。 |
| `docs/laplacian_eigen.md` | 定义 3D 色空间 Laplacian 的形式化与 `tr_lanczos(atol)` 本征求解。与本文同属"Krylov 停机判据"家族：该文档的 `zero_mode_residual` 门同样落在 dtype 求解门上（`pyqcu/test/policy.py:410-415`），本文 §5.1 的 c64/c128 下限是同一套口径。 |

区域划分（避免重叠）：

```text
boundary_phase.md     边界相位的形式化与实现位置      <- 本文 §6.3/§6.4 引用
stout_smear.md        SU(3) 指数化 / staple / 三后端   <- 本文 §6.2 用例的前处理
laplacian_eigen.md    3D Laplacian 与 Lanczos 停机     <- 本文 §5.1 的判据同源
mrhs.md（本文）       块 Krylov 递推 / 停机 / 后端契约  <- 不含以上三者的定义
```

**本文刻意不重复的内容**：$t$ 边界相位的定义、staple 与 $\exp(Q)$ 的闭式算法、
Laplacian 的离散形式与解析谱。需要这些定义时请读对应文档，本文只做引用。

---

## 附：源码位置索引

| 主题 | 文件:行号 |
|---|---|
| `solve_mrhs` 入口 | `pyqcu/solver/_mrhs.py:410-420` |
| `MRHSSolveResult` | `pyqcu/solver/_mrhs.py:262-390` |
| `MRHSNotSupportedError` | `pyqcu/solver/_mrhs.py:115-124` |
| 后端能力矩阵 | `pyqcu/solver/_mrhs.py:104-108` |
| 能力拒绝消息 | `pyqcu/solver/_mrhs.py:144-158` |
| 独立真残差复核 | `pyqcu/solver/_mrhs.py:524-540` |
| `MRHSControl` | `pyqcu/api/config.py:112-163` |
| `locks_per_rhs` | `pyqcu/api/config.py:159-163` |
| `block_bicgstab` 入口 | `pyqcu/torch/solver/_block_krylov.py:346-360` |
| 块递推公式（文档） | `pyqcu/torch/solver/_block_krylov.py:24-34` |
| `_apply`（$\text{coeff}^T X$） | `pyqcu/torch/solver/_block_krylov.py:118-125` |
| `_rank_cut`（rcond 秩判定） | `pyqcu/torch/solver/_block_krylov.py:184-201` |
| `_pinv_apply`（截断伪逆） | `pyqcu/torch/solver/_block_krylov.py:204-216` |
| `_solve_small`（四路优先级） | `pyqcu/torch/solver/_block_krylov.py:219-274` |
| `_block_beta` / `_block_alpha` / `_block_omega` | `pyqcu/torch/solver/_block_krylov.py:280-304` |
| `_diagonal_beta` / `_alpha` / `_omega` | `pyqcu/torch/solver/_block_krylov.py:320-340` |
| reliable-update 默认值 | `pyqcu/torch/solver/_block_krylov.py:430-431` |
| 打包 Gram（1 Allreduce） | `pyqcu/torch/solver/_block_krylov.py:482-486` |
| `lock=False` 联合停机 | `pyqcu/torch/solver/_block_krylov.py:497-510` |
| 真残差锁定判据 | `pyqcu/torch/solver/_block_krylov.py:511-534` |
| drop 后 index 收缩 | `pyqcu/torch/solver/_block_krylov.py:535-550` |
| 主体递推 | `pyqcu/torch/solver/_block_krylov.py:552-588` |
| residual replacement | `pyqcu/torch/solver/_block_krylov.py:596-609` |
| 非有限冻结 | `pyqcu/torch/solver/_block_krylov.py:620-627` |
| 末轮真残差复核 | `pyqcu/torch/solver/_block_krylov.py:645-650` |
| `block_vdot` | `pyqcu/torch/tools/_linalg.py:158-195` |
| `block_norm_many` | `pyqcu/torch/tools/_linalg.py:198-209` |
| `_allreduce_flat`（唯一集合通信原语） | `pyqcu/torch/tools/_linalg.py:39-54` |
| `block_krylov` 判据组 | `pyqcu/test/policy.py:434-447` |
| `block_residual` / `block_finite` 观测赋值 | `pyqcu/test/torch_qcu.py:2808-2812` |
| dtype 求解门 | `pyqcu/test/policy.py:275-289` |
| 完整 4D 算符 | `pyqcu/torch/dslash/_operator.py:295-297` |
| `ParitySchurOperator` | `pyqcu/torch/solver/__init__.py:21`、`pyqcu/torch/solver/_multigrid_core.py:2139` |
| `schur_cg`（`CGOperator.SCHUR`） | `pyqcu/torch/solver/_krylov_drivers.py:95` |
| perambulator 走完整 4D 算符 | `pyqcu/testing/simple/perambulator_case.py:805-806` |
| perambulator 反周期边界 | `pyqcu/testing/simple/perambulator_case.py:790-797` |
| `--t-boundary` 默认值（PyQCU / QUDA bench） | `perambulator_case.py:1230` / `perambulator_quda_bench.py:162` |
