# Stout smearing 的形式化定义

本文给出 PyQCU stout smearing 的数学定义、SU(3) 指数化的闭式算法、数值保护项
以及四个后端（Torch / KUPL / CUDA / DCU）的一致性约束。公式与
`cpp/kupl/qcu/src/lattice_stout.cpp`（399 行）、`cpp/cuda/qcu/src/lattice_stout.cu`（511 行）、
`pyqcu/torch/smear/_stout.py` 逐项对应。行号于 2026-12-03 在当前工作树逐条核对；
KUPL 侧行号已计入 `stout_su3_exponential`（`:146-237`）之前新增的
small-$\lvert Q\rvert$ 分支（`:179-190`，约 +24 行）。

---

## 1. 基本记号

| 记号 | 含义 |
|---|---|
| $U_\mu(x) \in SU(3)$ | $\mu$ 方向、位置 $x$ 的规范 link |
| $\mu \in \{0,1,2,3\}$ | 方向，对应 $x,y,z,t$ |
| $\rho$ | 涂抹参数（step size） |
| $n_{\text{step}}$ | 迭代步数 |
| $d_{\text{ignore}}$ | 忽略的方向（`dir_ignore`） |
| $S_\mu(x)$ | $\mu$ 方向的 staple 和 |
| $Q_\mu(x)$ | 反厄米化后的旋转生成元 |
| `staple_convention` | `"quda"`（默认）或 `"legacy"`，见第 2 节 |

一次 stout 步定义为

$$
U_\mu(x) \;\longleftarrow\; \exp\!\big(Q_\mu(x)\big)\, U_\mu(x)
$$

其中 $Q_\mu$ 由 staple 构造。这一步保持 $U_\mu \in SU(3)$（因为
$\exp(Q) \in SU(3)$ 当 $Q$ 反厄米且无迹）。

---

## 2. Staple 和

### 2.1 定义

用两个待定的共轭因子 $F^{(f)}$、$F^{(b)}$ 写出 staple 的骨架：

$$
S_\mu(x) \;=\; \sum_{\substack{\nu \neq \mu \\ \nu \neq d_{\text{ignore}}}}
\Big[\;
\underbrace{U_\nu(x)\,U_\mu(x+\hat\nu)\,F_\nu^{(f)}}_{\text{forward}}
\;+\;
\underbrace{F_\nu^{(b)}\,U_\mu(x-\hat\nu)\,U_\nu(x-\hat\nu+\hat\mu)}_{\text{backward}}
\Big]
$$

两个因子**由 `staple_convention` 一起决定**，且必须同时切换
（只改一个会把 staple 劈成两种约定，实测残留 $1.6\times10^{-1}$）：

| 约定 | $F_\nu^{(f)}$（forward 第三因子） | $F_\nu^{(b)}$（backward 第一因子） | 规范协变 |
|---|---|---|---|
| `"quda"`（**默认**） | $U_\nu(x+\hat\mu)^{\dagger}$ | $U_\nu(x-\hat\nu)^{\dagger}$ | ✅ |
| `"legacy"` | $\overline{U_\nu(x+\hat\mu)}$ | $\overline{U_\nu(x-\hat\nu)}$ | ❌ |

代入后即得两支完整的 staple 和：

$$
S_\mu^{\text{quda}}(x) \;=\; \sum_{\nu}' \Big[\;
U_\nu(x)\,U_\mu(x+\hat\nu)\,U_\nu(x+\hat\mu)^{\dagger}
\;+\;
U_\nu(x-\hat\nu)^{\dagger}\,U_\mu(x-\hat\nu)\,U_\nu(x-\hat\nu+\hat\mu)
\Big]
$$

$$
S_\mu^{\text{legacy}}(x) \;=\; \sum_{\nu}' \Big[\;
U_\nu(x)\,U_\mu(x+\hat\nu)\,\overline{U_\nu(x+\hat\mu)}
\;+\;
\overline{U_\nu(x-\hat\nu)}\,U_\mu(x-\hat\nu)\,U_\nu(x-\hat\nu+\hat\mu)
\Big]
$$

其中 $\sum_\nu'$ 是 $\nu \neq \mu$ 且 $\nu \neq d_{\text{ignore}}$ 的求和。

$\overline{A}$ 表示**逐元素复共轭**（不是厄米共轭 $A^\dagger$）。
$A^\dagger = \overline{A}^{T}$，所以两支之间只差**一个转置**——
而正是这个转置决定了规范协变性的有无。

源码：`cpp/kupl/qcu/src/lattice_stout.cpp:108-116`（forward）与 `:123-132`（backward），
选择器是 `quda_staple ? StapleFactor::kAdjoint : StapleFactor::kConjugate`
（`StapleFactor` 定义见 `:59`，`kAdjoint` 语义见 `:53`）。
注意两处的三元条件表达式**字面相同**（`:115` 与 `:131`），这是「必须同时切换」的代码保证。

### 2.2 为什么这取决于布局

在 PyQCU 的规范布局 `[row, column, direction, x, y, z, t]` 下，Torch 实现先选方向、
再按 `einsum` 的收缩顺序处理因子。该因子被 `einsum` 以 `...dcxyzt->adxyzt`
消费，即**在第二个指标上收缩、在第一个指标上输出**——这个指标顺序本身已经含一次转置，
所以：

- 只做 `.conj()` → 该因子贡献 $U_\nu(x+\hat\mu)^\dagger$（`"quda"`）；
- 再做 `.permute(1,0)` 后 `.conj()` → 贡献 $\overline{U_\nu(x+\hat\mu)}$（`"legacy"`）。

对应 `pyqcu/torch/smear/_stout.py:137-140`：

```python
if legacy_staple:
    U_nu_conj = U[:, :, nu, :, :, :, :].permute(1, 0, 2, 3, 4, 5).conj()
else:
    U_nu_conj = U[:, :, nu, :, :, :, :].conj()
```

**QUDA 的约定与 `"quda"` 相同**：`include/kernels/gauge_utils.cuh` 里 staple 累加
形如 `staple += U_mu * U_nu * conj(U_mu)`，而 QUDA 的 `quda_matrix.h` 中 `conj()` 是
完整厄米共轭，因此 QUDA 的前向因子就是 $U_\nu^\dagger$。

### 2.3 当前状态：`"quda"` 是默认且正确

`staple_convention` 的默认值是 **`"quda"`**，三段代码一致：
`pyqcu/torch/smear/_stout.py:13`、`pyqcu/kupl/qcu.py:341`、`pyqcu/cuda/stout.py:102`。

| 判据（$4^4$ 随机 SU(3)，$n_{\text{step}}=1$，$\rho=0.12$） | `"quda"` | `"legacy"` |
|---|---|---|
| 规范协变性破坏（相对误差） | **$3.115\times10^{-16}$**（c128） | $2.613\times10^{-1}$ |
| 与 Torch 参考的差 | $O(10^{-16})$（c128）/ $O(10^{-7})$（c64） | 同量级（两后端同用 legacy 时自洽） |
| 单位 link 是不动点 | ✅ $\max|S-I| = 0$（$n_{\text{step}}=1,2,3$，Torch/KUPL；CUDA 覆盖到 $n_{\text{step}}=2$） | ✅ 同左（两支都精确不动点） |

表中规范协变性两列直接取自 CUDA 门 88 断言中的 `rel_err_covariance`
（c128 `convention=quda` = 3.1148e-16，`convention=legacy` = 2.6131e-01），
不是另一次独立测量。注意 `"legacy"` 的最小二乘拟合对**两后端自洽**，
所以「与 Torch 参考的差」在 legacy 下依然很小——这正是它危险的地方：
错得一致，就不会被跨实现对照发现。

**结论**：`"quda"` 是默认值，也是物理上正确的那一支；`"legacy"` 保留只是为了能
逐位复现历史结果（它仍与 Torch 的 `legacy_staple` 路径逐位一致）。新代码不应使用
`"legacy"`，跨实现对照 stout 时必须显式确认双方用的是同一支。

---

## 3. 旋转生成元 $Q_\mu$

### 3.1 构造

$$
Q_\mu(x) \;=\; \rho\, S_\mu(x)\, U_\mu(x)^{\dagger}
$$

随后做两步投影：

$$
Q_\mu \;\longleftarrow\; \frac{i}{2}\big(Q_\mu^{\dagger} - Q_\mu\big)
\qquad\text{（反厄米化）}
$$

$$
Q_\mu \;\longleftarrow\; Q_\mu - \frac{\operatorname{Tr}(Q_\mu)}{3}\,I
\qquad\text{（去迹）}
$$

反厄米 + 无迹 ⇒ $\exp(Q_\mu) \in SU(3)$。

### 3.2 源码

`cpp/kupl/qcu/src/lattice_stout.cpp:301-310`（$Q = \rho S U^\dagger$）、
`:311-317`（反厄米化）、`:318-325`（去迹）。

### 3.3 Aliasing 陷阱（已修）

$Q = \rho S U^\dagger$ 对每个输出列都要读 **整行** $S[\text{row}][\cdot]$。
若把乘积写回 `staple` 缓冲，第 0 列算对、第 1/2 列读到已被污染的行。

这不是"竞态"——循环是串行的，污染是**确定性**的。实测后果：

| 场景 | 错误缓冲 | 独立缓冲 |
|---|---|---|
| 4D, nstep=1 | 1.13e-1 | 1.3e-7 (c64) / 4.7e-16 (c128) |
| 3D, nstep=1 | 8.09e-2 | 同上 |

**必须使用独立的 `rotated` 缓冲**（声明在 `lattice_stout.cpp:261`，
与 `staple`（`:260`）、`hermitian`（`:262`）分开；写入见 `:301-310`）。

---

## 4. SU(3) 指数化的闭式算法

$\exp(Q)$ 用 Cayley–Hamilton 定理写成 $Q$ 的二次多项式：

$$
\exp(Q) \;=\; g_0 I \;+\; g_1 Q \;+\; g_2 Q^2
$$

### 4.1 不变量

$$
c_0 = \frac{\operatorname{Re}\operatorname{Tr}(Q^3)}{3},
\qquad
c_1 = \frac{\operatorname{Re}\operatorname{Tr}(Q^2)}{2}
$$

### 4.2 中间量

记 $c_0 = |c_0|$（符号另存为 `parity`，`lattice_stout.cpp:193`），

$$
c_0^{\max} = 2\left(\frac{c_1}{3}\right)^{3/2},
\qquad
\theta = \arccos\!\left(\frac{c_0}{c_0^{\max}}\right)
$$

$$
u = \sqrt{\frac{c_1}{3}}\,\cos\frac{\theta}{3},
\qquad
w = \sqrt{c_1}\,\sin\frac{\theta}{3}
$$

### 4.3 三个系数

$$
f_0 = \frac{(u^2-w^2)e^{2iu} + e^{iu}\big[8u^2\cos w + 2u(3u^2+w^2)\operatorname{sinc}w\big]}{9u^2-w^2}
$$

$$
f_1 = \frac{2u\,e^{2iu} - e^{iu}\big[2u\cos w - (3u^2-w^2)\operatorname{sinc}w\big]}{9u^2-w^2}
$$

$$
f_2 = \frac{e^{2iu} - e^{iu}\big[\cos w + 3u\operatorname{sinc}w\big]}{9u^2-w^2}
$$

### 4.4 $c_0 < 0$ 分支

$$
(g_0, g_1, g_2) =
\begin{cases}
(f_0,\; f_1,\; f_2), & c_0 \geq 0 \\[2pt]
(f_0^{*},\; -f_1^{*},\; f_2^{*}), & c_0 < 0
\end{cases}
$$

**注意 $f_2$ 跟随 $f_0$、不跟随 $f_1$**——$f_2$ 在 $j$ 中是偶函数。
依据：QUDA `include/quda_matrix.h` 中 `su3_exp` 的 $c_0<0$ 分支。

> 这里曾有一个真实缺陷：NPU 分支写成 `f2.conj()` 但配错了符号归属，
> 造成 1970/1970 样本错、最大误差 5.26（$c_0<0$ 占场点 50.7%）。
> 修正后与标准分支逐位相同（$\Delta = 0$）。

### 4.5 源码

`lattice_stout.cpp:146-237`（`stout_su3_exponential` 全函数）。
`sinc w` 在 $|w| \le 0.05$ 时用 Taylor 展开（`:207-214`），避免 $w \to 0$ 时的 $0/0$。

---

## 5. 数值保护项

实现里有一组**必须复现**的护栏，否则与 Torch 后端不一致：

| 保护 | 值 | 作用 | 位置（`lattice_stout.cpp`） |
|---|---|---|---|
| **small-$\lvert Q\rvert$ 分支** | $c_1 < 10^{-12}$ | 直接用 Taylor 极限，见下 | `:179-190` |
| `c1` 下钳 | $\max(c_1, 10^{-15})$ | 防止 $c_0^{\max} \to 0$ | `:192` |
| $\arccos$ 自变量钳位 | $\pm(1 - 10^{-15})$ | 防止浮点越界 | `:197-198` |
| 分母 $\varepsilon$ | $9u^2 - w^2 + 10^{-15}$ | 防止除零 | `:215` |

### small-$\lvert Q\rvert$ 分支（原"$c_1$ clamp 伪影"已认定为缺陷并修复）

闭式解的分母 $9u^2-w^2$ 在 $Q \to 0$ 时消失。**只钳 $c_1$ 并不能回到极限**：
它给出 $(f_0,f_1,f_2) = (2/3,\,2i/3,\,-1/3)$ 而不是 $(1,\,i,\,-1/2)$，
于是 $Q = 0$（纯规范场，或被 `dir_ignore` 跳过的方向）会得到
$\exp(iQ) = (2/3)I$ 而不是 $I$，单位 link 被压成 $(2/3)^{n_{\text{step}}}$。

**这曾被当成"参考实现伪影"，现在明确是缺陷。** 修复方式是在闭式解之前插入
small-$\lvert Q\rvert$ 分支，用

$$
\exp(iQ) \;=\; I + iQ - \tfrac{1}{2}Q^2 + O(\lvert Q\rvert^3)
$$

的三个系数 $(f_0,f_1,f_2) \to (1,\,i,\,-1/2)$：

```cpp
const bool small_q = c1 < Real(1e-12);
if (small_q) {
  ...  output = (row == column ? C(1) : C(0)) + C(0, 1) * q[index]
                 - C(Real(0.5)) * square[index];
  return;
}
```

（`lattice_stout.cpp:179-190` 是上面这段的完整形态；Torch 侧的对应实现是
`_stout.py:233` 的 `small_q = c1 < torch.tensor(1e-12, ...)` 与 `:259-266` 的
`torch.where(small_q, ...)`，其中 `:266` 的 `parity = parity & ~small_q`
保证 $c_0<0$ 的共轭分支不去翻转这些格点。）

**实测（当前工作树，c64，$4^4$ 与 $8^3\times16$ 单位 link）**：

| 后端 | $n_{\text{step}}=1$ | $n_{\text{step}}=2$ | $n_{\text{step}}=3$ |
|---|---|---|---|
| Torch（`quda` 与 `legacy` 各测） | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| KUPL（`quda`） | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| CUDA（`quda`，来自 88 断言门） | `0.000e+00` | `0.000e+00` | 未覆盖 |

CUDA 一行取自 `gate.json` 的 `max_abs_vs_input`（c64 / c128、
$d_{\text{ignore}} \in \{3,4\}$、$n_{\text{step}} \in \{1,2\}$，全为 `0.0`，
判据 `== 1e-30`）；该门没有跑 $n_{\text{step}}=3$，故该格标"未覆盖"而不臆测。

即单位 link 现在是**精确不动点**，Torch / KUPL / CUDA 三者逐位相同。
历史上"单位场 → $2/3$"的观测
（例如 `logs/v202612031641.txt` 的 `identity gauge -> 2/3` 一条）属于修复前的行为，
已被本表取代，不应再作为验收判据。

**`dir_ignore` 方向仍需显式复制**：理由已不再是 $c_1$ clamp（small-$\lvert Q\rvert$
分支已让 $\exp(0)=I$），而是与 `"quda"` / `_stout.py` 的语义对齐——QUDA 的
`stoutDim=3` 从不写被忽略的方向，`_stout.py` 从步输入恢复该方向。显式复制保留为
契约对齐 + 双重保险，源码在 `lattice_stout.cpp:269-281`（`if (mu == dir_ignore)`）。

---

## 6. 多步与 `dir_ignore`

### 6.1 迭代

$$
U^{(0)} = U, \qquad
U^{(k+1)}_\mu = \exp\!\big(Q_\mu[U^{(k)}]\big)\,U^{(k)}_\mu,
\quad k = 0,\dots,n_{\text{step}}-1
$$

`nstep = 0` 时返回输入的副本（`lattice_stout.cpp:358-363` / `_stout.py` 一致）。
KUPL 侧的两个 scratch 缓冲交替（`lattice_stout.cpp:376-389`），并且**每步都要
作废 halo 缓存**（`:385` 的 `gauge_halo_.ready = false`）——指针比较会在两个
缓冲地址重复出现时误判复用。

### 6.2 `dir_ignore` 语义

| 值 | 含义 |
|---|---|
| $0,1,2,3$ | 该方向**不参与** stout，原样保留（3D 涂抹） |
| $\geq 4$ 或其他 | 4D 涂抹，所有方向参与 |

**PyQCU 默认 4（4D），QUDA 默认 3（忽略时间方向）。** 这个差异是有意的，
为保持既有行为。归一化见 `lattice_stout.cpp:355`（`dir_ignore` 落在 $[0,3]$ 之外
即视为"不忽略任何方向"）。

`dir_ignore` 同时作用于两处：从 staple 求和中排除（`:101-104`，`if (nu == mu ||
nu == dir_ignore) continue;`），以及该方向的 link 原样复制（`:269-281`）。

---

## 7. 内部布局：奇偶压缩

KUPL 内部把规范场存成**奇偶压缩**形式：

$$
[3,3,4,x,y,z,t] \;\longrightarrow\; [2,3,3,4,x,y,z,t/2]
$$

其中首维是宇称、末维是时间的一半。时间范围必须是偶数。

Python 侧的转换在 `pyqcu/kupl/qcu.py` 的 `_kupl_gauge_from_qcu` /
`_qcu_gauge_from_kupl`，用 `torch.meshgrid` 展开 `(x+y+z)` 的宇称与
$t$ 的对应关系（CUDA 侧同构，见 `pyqcu/cuda/stout.py` 的
`_qcu_gauge_from_torch` / `_torch_gauge_from_qcu`）：

$$
t = 2\,t_2 + \big((x+y+z)\ \&\ 1\big) \oplus \text{parity}
$$

**注意**：这些函数在 $64^3\times128$ 上有 2 次全网格 `torch.meshgrid` +
高级索引，是 Python 侧的固定开销，不计入 kernel 时间。

---

## 8. 四端一致性

### 8.1 契约

| 后端 | 角色 | 多 rank |
|---|---|---|
| **Torch**（`_stout.py`） | **参考实现**，约定以此为准 | ✅ |
| **KUPL**（`lattice_stout.cpp`） | 必须与 Torch 数值一致 | ✅（`gauge_halo_` 每步重建） |
| **CUDA**（`cpp/cuda/qcu/src/lattice_stout.cu`） | **已实现**，`applyStoutSmearQcu` 符号可见；多 rank 由 kernel 直接读 `u_1dim/u_2dim` 面/角 halo（`stout_load_at`） | ✅ `support_parallel=True` 默认走原生 halo；`PYQCU_CUDA_STOUT_GHOST_PATCH=1` 保留逐轴 face 交换的 padded-patch A/B |
| **DCU** | 与 CUDA 同一份源码（`build-dcu.sh` 走 `cpp/cuda/qcu/make-dcu.sh`），能力同 CUDA | ✅ 同 CUDA |

CUDA 侧现在是**真实现**，不是 ABI 占位。`nm -D pyqcu/cuda/libqcu.so | grep -ci stout`
= **7**（`grep` 需带 `-i`：`applyStoutSmearQcu` 的 S 是大写，纯 `grep -c stout` 只得 **6**）。
七个符号分别是 `applyStoutSmearQcu`、`apply_stout_smear<float|double>`、
`stout_smear_step<float|double>`、两个 `__device_stub__` 实例：

```
T applyStoutSmearQcu
W qcu::apply_stout_smear<double>   W qcu::apply_stout_smear<float>
V qcu::stout_smear_step<double>    V qcu::stout_smear_step<float>
W qcu::__device_stub__stout_smear_step<double>
W qcu::__device_stub__stout_smear_step<float>
```

KUPL 侧为 1（`applyStoutSmearQcu`，`nm -D pyqcu/kupl/libqcu.so | grep -c Stout`）。
历史文档中"CUDA/DCU 无 stout kernel（有意缺失）"与 `nm -D | grep -c stout = 0`
的说法已失效，不应再引用。

**CUDA stout 的多 rank 实现：kernel 直接读 rank 面/角 halo（2026-12-09，G16）。**
分解网格上 `apply_stout_smear` 每步调用
`LatticeCloverDslash::_make_mpi(gauge, compute_clover=false)` 刷新
`device_u_1dim/u_2dim_recv_vec`（与 Clover dslash 同一套 MPI 面/角交换），
kernel 的 `stout_load_at` 从这些缓冲读取越界 link；`LatticeSet` 为
gauge-only plan (-1) 在分解网格上新增 `owns_gauge_halo_`，分配同一组缓冲与
`stream_dims`。局部 x/y/z 必须为偶数（`stout_neighbour` 用未 wrap 的 -1/lat
坐标计算 t 方向奇偶），入口显式检查并抛错；不再有 `1x1x1x1` 限制。

`pyqcu/cuda/stout.py` 的 `support_parallel=True` 默认走这条原生路径；
`PYQCU_CUDA_STOUT_GHOST_PATCH=1` 选旧的 padded-patch 参考路径（按
x→y→z→t 逐轴与前后邻居交换 `max(2, nstep)` 向上取偶个面层并拼接 patch，
再调用串行 kernel 后裁掉 halo），用于 A/B。两条路径在 2/4 rank ×
c64/c128 × nstep 1/2 的 8 组中**逐位一致（0.0）**，与 torch 分布式参考差
1.7e-16（c128）/9.1e-8–1.3e-7（c64）；补充 grid `2,2,1,1`、`1,2,1,2`、
`1,2,2,1`、`1,1,2,2` 后，四个面与六个角（xy/xz/xt/yz/yt/zt）全部
覆盖，xy/yt 另测 c128 nstep=2（vs torch 2.4e-16）。正式端口：tier-0
`cuda/smear/stout` 4.19e-07、tier-1 `cuda/smear/stout-mpi`（4 rank，
grid 2,1,1,2）9.23e-08。证据 `logs/v20261209185906.txt`。

### 8.2 CUDA vs Torch（当前有效数据）

CUDA 门的实测：**88 项断言全过，`failures` 为空**
（记录 `data/tmp/quda-pyqcu/stoutgate/gate.json`，判据
`status=PASS, assertions=88`；该文件里的 88 条 `records` 与汇总行的
`assertions: 88` 一致，且每条都是 `status: PASS`）。

按 `metric` 分布：`rel_err_cuda_vs_torch` 24、`unitarity_max` 24、
`max_abs_vs_input` 20、`rel_err_covariance` 8、`rel_err_vs_torch` 8、
`max_abs_mu3` 4。

| 精度 | 场景 | CUDA vs Torch `rel_err` | 判据 |
|---|---|---|---|
| c64 | $4^4$ 与 $8^3\times16$ | 9.58e-08 ~ 1.88e-07 | < 1e-05 |
| **c128** | $4^4$ 与 $8^3\times16$ | **1.71e-16 ~ 3.44e-16** | < 1e-12 |

其余三组断言：规范协变性（`"quda"`）1.56e-07 ~ 1.57e-07（c64）/
3.11e-16 ~ 3.14e-16（c128）；`"legacy"` 对照为 2.59e-01 ~ 2.61e-01
——**按设计就该很大**（该项判据是 `> 0.01`，即「确认它确实破坏协变性」）；
单位 link 逐位保留（`max_abs_vs_input == 0`，判据 `== 1e-30`，共 20 项全为 `0.0`）；
`dir_ignore=3` 的被忽略方向逐位透传（`max_abs_mu3 == 0.0`，4 项）。

覆盖矩阵：$d_{\text{ignore}} \in \{3,4\} \times n_{\text{step}} \in \{1,2\}
\times \rho \in \{0.12, 0.2\}$（$8^3\times16$ 只跑 $\rho=0.12$），
c64 与 c128 各一遍。另有 `nstep=0` 与 `nstep=2` 的边界项。

### 8.3 KUPL vs Torch（待重跑）

本节此前的"151 项断言全过"及其 c64 / c128 数值**已失效**：
那批测量早于 small-$\lvert Q\rvert$ 分支的引入（`lattice_stout.cpp` 因此增加了
约 24 行，`stout_su3_exponential` 从 `:146` 起、全函数到 `:237`），
行号与结论都需要重新生成。**不要把 151 这个数字再当作当前证据**——
目前唯一有完整记录且可复引的是第 8.2 节的 **CUDA 88 项断言**。

**当前可引用的 KUPL 数据只有**：单位 link 不动点 `max|S-I| = 0.000e+00`
（$n_{\text{step}}=1,2,3$，c64，见第 5 节）。完整的 KUPL vs Torch 对照表
（$4^4$ / $6\times4^4$ / real-L24×64，c64 与 c128）标注为 **待重跑**，
重跑入口是 `pyqcu/testing/kupl/test_stout_mpi.py`，
重跑后应把 `assertions` / `failures` 与本节的表一起更新。

参考量级（修复前的旧值，仅供判断重跑是否合理，**不得作为验收判据**）：
c64 约 1e-07、c128 约 1e-16。

### 8.4 幺正性

CUDA 门的 88 项断言里，`unitarity_max` 共 24 项（c64 / c128 各 12 项），
即 $\max|U^\dagger U - I|$，全部 PASS（判据 c64 < 1e-05、c128 < 1e-12）：

| 精度 | 实测（`unitarity_max`） | 判据 |
|---|---|---|
| c64 | 4.77e-07 ~ 9.54e-07 | < 1e-05 |
| c128 | 4.57e-14 ~ 8.10e-13 | < 1e-12 |

（此表取自 `data/tmp/quda-pyqcu/stoutgate/gate.json` 的同一批 88 项断言。
早前此处写的 5.96e-07 ~ 1.07e-06（c64）与 5.75e-14 ~ 8.32e-13（c128）
来自已被 small-$\lvert Q\rvert$ 分支取代的旧批次，不再引用。）

---

## 9. 复杂度

单步、单格点的代价（设 $N_c = 3$）：

| 项 | 运算量 |
|---|---|
| staple 求和 | $3 \times 2 \times 2$ 个矩阵乘 = $12 \times 27$ 次复乘 |
| $Q = \rho S U^\dagger$ | 1 次矩阵乘 = 27 次复乘 |
| $Q^2$, $Q^3$ | 2 次矩阵乘 |
| $\exp(Q)$ 组装 | 27 次复乘 |
| 更新 $U \leftarrow \exp(Q)U$ | 1 次矩阵乘 |

**可观测量**：stout 是访存密集型（staple 每次要读 3 个方向的 link），
而非计算密集。实际吞吐更受 halo 交换与内存带宽限制。

---

## 10. 与边界相位的关系

**stout 不使用 hop sign 通道。**

stout 只操作规范 link，不涉及费米子边界条件；`KUPL_BOUNDARY_PHASE`
环境变量与 `params[58..65]` 对 stout **无影响**。

若要反周期时间边界，它作用在**费米子**算符上（dslash / 求解器），
作用在 stout 之后——即先涂抹周期 link，再在费米子跳跃时施加相位。

---

## 8. 顶层四段式门面 `pyqcu.stout_smear`（2026-12-20）

`pyqcu.stout_smear`（别名 `pyqcu.StoutSmear`，实现于 `pyqcu/_stout_smear.py`）
把三端 stout smearing 统一到与 `pyqcu.mrhs` 相同的四段式生命周期：

```python
sm = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=[out],
    local_gauge_in_list_in_CCDxyzt=[gauge],
    whole_lat_size=lat, grid_size=grid,
    stout_smear_batch=1, backend="torch",   # torch / cuda / kupl
    nstep=1, rho=0.125, dir_ignore=4, staple_convention="quda",
).init()
sm.run()
sm.end()
```

- 输入/输出均是 `[3,3,4,x,y,z,t]` gauge 列表，必须同 dtype/device、不得互相别名；
  `give` 与 `run` 只持有/读取列表引用，可在 `init()` 与 `end()` 之间替换列表。
- `stout_smear_batch` 必须整除列表长度；每 chunk 逐场调用对应后端函数并在同一
  会话上输出到预分配 tensor；`last_report` 记录 backend/mode/batch 与耗时。
- `backend="torch"` 走 `pyqcu.torch.smear.stout_smear`（`support_parallel` 在
  多 rank 网格自动开启 MPI halo）；`backend="cuda"` 走 `pyqcu.cuda.stout.stout_smear`
  （原生 rank halo；`PYQCU_CUDA_STOUT_GHOST_PATCH=1` 保留参考路径）；
  `backend="kupl"` 走 `pyqcu.kupl.qcu.stout_smear`（CPU、每步重建 MPI halo）。
- 原生后端要求本地时间轴偶整（parity-compressed `[2,3,3,4,x,y,z,t/2]`），CUDA 多 rank
  还要求本地空间偶整与 rank 起点偶整；`nstep=0` 将输入原样复制到独立输出 tensor。
- QUDA 对照正确性（2026-12-20 AC9R，8³×16 c128，`dir_ignore=4, nstep=1, rho=0.125`）：
  torch/KUPL/CUDA 三端输出相对差均约 `1.07e-14`（QUDA `GaugeField.stoutSmear`）。
  实测证据见 `data/tmp/new-facades-compare/comparison.json` 与 `logs/v20261220.txt`。
