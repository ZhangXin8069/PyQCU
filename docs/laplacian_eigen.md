# Laplacian 算符与特征向量生成的形式化定义

本文给出 PyQCU 中 3D 色空间 Laplacian 的数学定义、张量布局、三个后端的实现差异，
以及在其上生成特征向量的 end-to-end 路径。**所有公式都与源码逐一对应**，行号以当前
工作树（`HEAD = 7e651b34` 加上未提交的 stout/边界相位改动）为准。凡是只有代码、
没有实测数字的断言，都显式标注「未验证」。

本文与 [`boundary_phase.md`](boundary_phase.md) 的关系：那篇讲 4D Wilson dslash 的
hop sign 通道；本文讲 3D Laplacian，它**不使用** hop sign 通道（见 §2.3）。

---

## 1. 算符定义

### 1.1 离散形式

设 $L_x, L_y, L_z$ 为三个空间方向的格点数，$\hat\mu$ 为 $\mu$ 方向的单位步长。
PyQCU 的 3D Laplacian 定义为

$$
(\mathcal{L}\,x)(n) \;=\; 6\, x(n) \;-\; \sum_{\mu \in \{x,y,z\}}
\Big[\, U_\mu(n)\, x(n+\hat\mu) \;+\; U_\mu^{\dagger}(n-\hat\mu)\, x(n-\hat\mu) \,\Big]
$$

纯文本写法（终端兜底）：

```text
L x (n) = 6 * x(n) - sum_{mu in {x,y,z}} [ U_mu(n) x(n+mu) + U_mu^dag(n-mu) x(n-mu) ]
```

其中 $x(n) \in \mathbb{C}^3$ 是三色向量，$U_\mu(n) \in SU(3)$ 是 $\mu$ 方向的
规范 link。**没有** spin 指标、**没有**时间方向、**没有**奇偶（parity）分解。

对角项 `6` 与负号在 CUDA 的完成内核里是一行写死的：

```cpp
/* cpp/cuda/qcu/src/laplacian.cu:719 */
for (int i = 0; i < _LAT_C_ * volume; i += volume) {
  dest[i] = src[i] * 6.0 - dest[i];
}
```

`dest` 在进入这一行之前已经累积了 $\sum_\mu(U x_{+} + U^\dagger x_{-})$
（`laplacian_inside`，`laplacian.cu:43-158`，累加在 `:62`、`:79`、`:99`、`:116`、
`:136`、`:153`），所以 `src*6 - dest` 正是上式。`_LAT_C_ = 3`
（`cpp/cuda/qcu/include/define.h:251`）。

规范协变形式在 KUPL 侧可逐项对照：

```cpp
/* cpp/kupl/qcu/src/lattice_laplacian.cpp:156-159 —— 对角项 */
for (int color = 0; color < kColor; ++color) {
  result[color] = Real(6) * source[static_cast<int64_t>(color) * count + site];
}
/* :160-179 —— 前向 hop：U(n) 取 n 处，场取 n+mu 处 */
const Complex<Real> link = gauge[laplacian_gauge_index(row, column, dim, x, y, z)];
value += link * source[column * count + plus_site];
result[row] -= value;
/* :181-202 —— 后向 hop：U^dag(n-mu)，即 conj(U(column,row,mu,n-mu)) */
const Complex<Real> link = std::conj(
    gauge[laplacian_gauge_index(column, row, dim, minus[0], minus[1], minus[2])]);
value += link * source[column * count + minus_site];
result[row] -= value;
```

规范场的单位取值退化为 `single_qcu_laplacian.py:9-14` 的 `laplace_ref`，两者逐项相同：

```python
# pyqcu/testing/qcu/single_qcu_laplacian.py:9-14
def laplace_ref(src: torch.Tensor) -> torch.Tensor:
    # Unit-gauge 3D stencil used by the CUDA kernel: 6I - nearest neighbours.
    y = 6.0 * src
    for dim in range(-3, 0):
        y = y - torch.roll(src, 1, dim) - torch.roll(src, -1, dim)
    return y
```

`torch.roll(src, 1, dim)` 给出 $x(n-\hat\mu)$、`torch.roll(src, -1, dim)` 给出
$x(n+\hat\mu)$，`range(-3, 0)` = 最后三个轴 = $(x,y,z)$。与 §1.1 的公式在
$U_\mu \equiv I$ 下逐项一致。

### 1.2 符号约定：这是**负**定拉普拉斯

$\mathcal{L}$ 的谱恒非负：对任意 $x$，

$$
\langle x, \mathcal{L} x\rangle
= \sum_{n,\mu}\Big(2\,\mathrm{Re}\big[x(n)^\dagger U_\mu(n) x(n+\hat\mu)\big]\Big)
\;+\; 6\sum_n \|x(n)\|^2
\;\ge\; 0
$$

纯文本：

```text
<x, L x> = sum_{n,mu} 2 Re[ x(n)^dag U_mu(n) x(n+mu) ] + 6 sum_n |x(n)|^2  >= 0
```

因为 $|2\,\mathrm{Re}(\cdot)| \le 2\|x(n)\|\|x(n+\hat\mu)\|$，而每对相邻点被两个方向
各计一次，`6` 恰好等于 `2×3`（3 个方向）。

这是**连续算子 $-\nabla^2$ 的格点化**，而不是 $+\nabla^2$。选负定形式的三个原因：

1. $\mathcal{L}$ 于是**厄米且半正定**，可以用 Lanczos 直接求**代数最小**本征值；
   若取 $+\nabla^2$，最小本征值对应最高频模，须求最大本征值再取负。
2. 零模（常数色向量）对应 $\lambda = 0$ 而**不是**负值——本征值不会穿过零点，
   停机判据不需要额外的符号保护。
3. 与 QUDA 的 `gauge_laplace` 在 `(a, b) = (-1, 6)` 时等价：PyQCU 就是
   QUDA 的 `dir=3, a=-1, b=6`。参见
   `docs/quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md:276-285`。

厄米性在 reference 后端已实测：$L=4$ 稠密矩阵 $\|A - A^H\|_{\max} = 0.000\mathrm{e}{+}00$；
反周期下同（本文实测，见 §6.2）。

### 1.3 与连续算符的关系

设格距 $a$，$\nabla^2 = \sum_\mu \partial_\mu^2$，标准中心差分

$$
\partial_\mu^2 f(n) \;=\; \frac{f(n+\hat\mu) - 2f(n) + f(n-\hat\mu)}{a^2}
\;+\; O(a^2)
$$

纯文本：

```text
d_mu^2 f(n) = [ f(n+mu) - 2 f(n) + f(n-mu) ] / a^2 + O(a^2)
```

在**单位规范**下，把 3 个方向加起来：

$$
-a^2 \sum_\mu \partial_\mu^2 f(n) \;=\; 6f(n) - \sum_\mu\big[f(n+\hat\mu)+f(n-\hat\mu)\big] + O(a^4)
\;=\; (\mathcal{L}f)(n) + O(a^4)
$$

纯文本：

```text
-a^2 sum_mu d_mu^2 f(n) = 6 f(n) - sum_mu [ f(n+mu) + f(n-mu) ] + O(a^4) = (L f)(n) + O(a^4)
```

即：

$$
\mathcal{L} \;=\; -a^2 \nabla^2 \;+\; O(a^4), \qquad a = 1 \ \Rightarrow\ \mathcal{L} = -\nabla^2 + O(a^2)
$$

纯文本：

```text
L = -a^2 lap + O(a^4);  with a = 1:  L = -lap + O(a^2)
```

**截断阶数的口径必须小心。** 单方向差分的误差是 $O(a^2)$（相对 $\partial_\mu^2$），
但 $-\nabla^2$ 的离散化误差在取 $a\to 0$ 时的**相对**阶数就是 $O(a^2)$；
写成 $O(a^4)$ 是"绝对量纲"口径（左右两边都乘了 $a^2$）。本文两种写法都给出，
以免混淆：以 $-\nabla^2$ 为基准是 $O(a^2)$，以 $\mathcal{L}$ 本身为基准是 $O(a^4)$。

**规范场的情形未做截断分析（未验证）**：上式在 $U_\mu \equiv I$ 下严格成立；
一般 $U_\mu(n)$ 时 $\mathcal{L}$ 是 $-\nabla^2$ 的**规范协变**离散化，其 $a\to0$
极限是 $-D_\mu D_\mu$，但本库没有做过格距外推验证，也没有 $a \ne 1$ 的入口
（格点数即坐标，见 §3.1）。

---

## 2. 边界条件

### 2.1 周期（原生 kernel 唯一支持）

CUDA 与 KUPL 的 3D Laplacian kernel 是**纯周期**的：越界的 hop 一律取模。

前向/后向的取模写死在两个宏里（`cpp/cuda/qcu/include/define.h:330-337`）：

```cpp
#define move_backward(move, o, lat_o) { move = -1 + (o == 0) * lat_o; }
#define move_forward(move, o, lat_o)  { move =  1 - (o == lat_o - 1) * lat_o; }
```

即 $o=0$ 时后向偏移为 $-1 + L = L-1$，$o=L-1$ 时前向偏移为 $1 - L = -(L-1)$——
纯模运算，没有任何符号。CUDA 侧全文件 `grep hop` 无命中：`laplacian.cu` 里
**不存在** `HopPhase` 之类的通道。

KUPL 同样纯周期：对 $-1$ 用 `(minus[dim] - 1 + local[dim]) % local[dim]`
（`lattice_laplacian.cpp:185-187`），对 $+1$ 用 `(plus[dim] + 1) % local[dim]`
（`:166`）。

### 2.2 反周期（仅 reference 后端）

反周期只能由纯 PyTorch 的 reference 后端提供：

$$
\text{fwd hop}: \ \tilde x(n+\hat\mu) = p_\mu\, x(n+\hat\mu)
\quad\text{（仅当 } n_\mu = L_\mu - 1\text{）}
$$

$$
\text{bwd hop}: \ \tilde x(n-\hat\mu) = p_\mu\, x(n-\hat\mu)
\quad\text{（仅当 } n_\mu = 0\text{）}
$$

纯文本：

```text
fwd: x_tilde(n+mu) = p_mu * x(n+mu)   only when n_mu == L_mu - 1  (last plane)
bwd: x_tilde(n-mu) = p_mu * x(n-mu)   only when n_mu == 0         (first plane)
```

$p_\mu \in \{+1,-1\}$，$p_\mu=+1$ 周期、$p_\mu=-1$ 反周期；4 分量入口
`boundary_phase=[px, py, pz, pt]`（`_laplacian.py:49-59`），时间分量在本算符里
**不参与**，保留只是为了与 QUDA/MILC 的 `boundary_phase[4]` 约定对齐
（`_laplacian.py:66-70`）。

#### 源码与 **roll 方向陷阱**

```python
# pyqcu/torch/tools/_laplacian.py:74-89
phase = _normalize_phase(boundary_phase)
out = 6.0 * x
for axis in range(3):
    ward = x.ndim - 3 + axis
    forward = _torch.roll(x, -1, ward)
    backward = _torch.roll(x, 1, ward)
    if phase[axis] < 0:
        # 反周期：跨越该方向全局边界的那个 hop 乘 -1。
        # roll(x,-1)[i] = x[i+1]，故 roll(x,-1)[末位] = x[0]：前向 hop 只在**末位**跨边界。
        # roll(x,+1)[i] = x[i-1]，故 roll(x,+1)[首位] = x[末位]：后向 hop 只在**首位**跨边界。
        forward = _apply_boundary_sign(forward, ward, at_start=False)
        backward = _apply_boundary_sign(backward, ward, at_start=True)
    out = out - forward - backward
```

`_apply_boundary_sign`（`_laplacian.py:93-101`）在 `at_start=True` 时取 `index = 0`、
否则取 `index = -1`，只翻转该切片。

**陷阱就在这两个布尔上。** 因为

- `roll(x, -1)` 是**前向**移位：`roll(x,-1)[i] = x[i+1]`，所以它只在**末位**绕回，
  符号必须加在 `at_start=False`；
- `roll(x, +1)` 是**后向**移位：`roll(x,+1)[i] = x[i-1]`，所以它只在**首位**绕回，
  符号必须加在 `at_start=True`。

反过来写（前向加在首位、后向加在末位）**不会报错**，只会给出一个**非厄米**的算子。
本文实测（$L=4$，c128 稠密矩阵，§6.2）：

| 变体 | $\|A - A^H\|_{\max}$ | $\lambda_{\min}$（$L=4$，反周期 x） | 解析值 |
|---|---|---|---|
| 正确（`at_start=False`/`True`） | **0.000e+00** | 5.857864376269e-01 | 5.857864376269e-01 |
| 方向写反 | **2.000e+00** | 3.767483e-15 | 5.857864376269e-01 |

写反后 $\lambda_{\min}$ 落到 0 附近（约为 1e-15，即数值零），相对误差 100%——
与"反周期根本没有生效"难以区分。作者本人在 $L=6$ 上实测到的黄金判据是
`2.679460e-01` vs 解析 `2.679492e-01`（
`docs/quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md:348-350`、
`logs/v202612022331.txt:68-69`）；本文在 $L=6$ 上按正确方向复算的 Rayleigh 商为
`2.679491924311e-01`、残差 `‖Av − λv‖ = 1.126e-14`（§6.2）。

**判据的推荐用法**：不要用"反周期与周期结果不同"作为正确性判据（写反也会不同）。
用**解析本征值**：一维反周期最低模 $k = \pi/L$，三维因另两轴取 $k=0$：

$$
\lambda_{\min} \;=\; 6 - 2\cos\!\frac{\pi}{L} - 2 - 2 \;=\; 2 - 2\cos\!\frac{\pi}{L}
$$

纯文本：

```text
lambda_min = 6 - 2 cos(pi/L) - 4 = 2 - 2 cos(pi/L)
```

更紧凑的等价写法 $3\cdot 4\sin^2\!\big(\pi/(2L)\big)$，即
`pyqcu/test/torch_qcu.py:2632` 的
`analytic = 3.0 * 4.0 * math.sin(math.pi / (2.0 * extents[0])) ** 2`。
两者在 $p=\pi/L$ 时恒等（$1-\cos p = 2\sin^2(p/2)$）。

### 2.3 与 Wilson dslash hop sign 通道的关系

**Laplacian 完全不用 hop sign 通道。**

| 项 | Wilson dslash | 3D Laplacian |
|---|---|---|
| 相位槽 | `params[58..65]`（`_HOP_SIGN_BASE_`，8 个槽） | **不读** |
| 环境变量 | — | `KUPL_BOUNDARY_PHASE`，**对 Laplacian 无效** |
| 符号施加对象 | 邻居旋量 `src`（见 `boundary_phase.md:§4.2`） | 不施加 |
| 方向数 | 4（含时间） | 3（无时间） |

KUPL 的 `read_boundary_phase()`（`cpp/kupl/qcu/src/lattice_geometry.cpp:36-90`）
确实会把相位读进 `geometry_.boundary_phase`，但 `lattice_laplacian.cpp` 全文件
**没有引用** `boundary_phase` / `phase_sign`（只引用 `boundary` 作为面索引参数，
`:39`、`:50`、`:231`、`:233`）。所以设置 `KUPL_BOUNDARY_PHASE` 对
`applyLaplacianQcu` 是**静默无效**的——不报错，也不生效。

CUDA 侧同理：`laplacian.cu` 无 `hop` 字样，`lattice_laplacian.h` 也不读
`params[58..65]`。

因此跨后端做反周期实验只有一条路：`backend="reference"`。要验证原生后端的
反周期行为，必须先给 kernel 加 hop sign 通道——当前**未实现**。

---

## 3. 张量与布局

### 3.1 场：`[3, Lx, Ly, Lz]`

| 项 | 值 |
|---|---|
| 形状 | `[colour, Lx, Ly, Lz]`，`colour == 3` |
| 时空维 | **最后 3 轴**，顺序 `x, y, z` |
| dtype | `complex64`（c64）或 `complex128`（c128） |
| 元素数 | $3 L_x L_y L_z$ |

校验在 `_laplacian.py:136-142`：

```python
if x.ndim != 4:
    raise ValueError(f"原生 Laplacian 需要 [3, Lx, Ly, Lz]，收到 {tuple(x.shape)}")
...
color, lx, ly, lz = x.shape
if color != 3:
    raise ValueError(f"色维必须是 3，收到 {color}")
```

reference 后端通过 `ward = x.ndim - 3 + axis`（`_laplacian.py:78`）**动态**定位
时空轴，所以它接受任意前导维（例如已带批维 `[B, 3, Lx, Ly, Lz]`）；
原生后端只接受严格的 4 维。这条差异是**有意的**：原生 kernel 的索引算术把
`_LAT_XYZT_` 当作 `Lx*Ly*Lz`，多一个前导维会静默错解。

### 3.2 gauge：`[cout, cin, dir, x, y, z]` —— **direction 是第 3 个轴**

这是本文最容易写错的一处，必须强调。

| 轴 | 索引 | 含义 |
|---|---|---|
| 0 | `colour_out` (row) | 输出色指标 |
| 1 | `colour_in` (column) | 输入色指标 |
| 2 | **`direction`** | $\mu \in \{0,1,2\}$ 对应 $x,y,z$ |
| 3-5 | `x, y, z` | 三个空间坐标 |

形状校验在 `_laplacian.py:143-147`：`tuple(gauge.shape) != (3, 3, 3, lx, ly, lz)`
即报错。注意三个 `3` 里**中间那个才是方向**，不是第一个。

单位规范的正确写法：

```python
# 正确：[colour_out, colour_in, direction, x, y, z]
eye = torch.eye(3, dtype=dtype, device=device)
gauge[...] = eye.view(3, 3, 1, 1, 1, 1)
```

依据：`pyqcu/testing/qcu/single_qcu_laplacian.py:33-35`

```python
# Axes are [colour_out, colour_in, direction, x, y, z].
gauge[...] = eye.view(3, 3, 1, 1, 1, 1)
```

`eye.view(3,3,1,1,1,1)` 把 $I$ 播到全部方向与全部格点。这是唯一正确的单位规范：
**`U[c][c][mu] = 1.0`**，即三个轴上的三个对角元同时为 1。

#### 写成 `U[mu][c][c]` 会怎样

如果按"方向最外层"的心智模型构造（`gauge[mu][c][c] = 1`，等价于把正确张量
的第 0 与第 2 轴互换），每个方向的 link 就变成一个**只在一行/一列上非零**的
矩阵，于是：

1. **规范非对角**：前向 hop 变成 `out[row] -= U[row, column] * x[column]`，
   `U` 只有 `U[mu][mu] = 1` 非零，因此输入色 `column` 只在 `column == mu` 时才被
   读到——**颜色混合**；
2. **对称性破坏**：后向 hop 读 `conj(U(column, row, mu, n-mu))`，轴互换后
   `conj(U[row, column])` 与 `U` 不再互为厄米共轭配对，算子**非厄米**；
3. 结果**不报错**，只是数值错。

本文实测（$L=6$，c128，delta 源 `src[0,0,0,0]=1`，`backend="kupl"`）：

| gauge 构造 | 每色非零格点数 | 与单位规范解的 `maxdiff` |
|---|---|---|
| `eye.view(3,3,1,1,1,1)`（正确） | `[7, 0, 0]` | **0.000000e+00** |
| 轴 0/2 互换（方向放第一轴） | `[3, 2, 2]` | **1.000000e+00** |

正确解只有色 0 非零（单位规范下色指标是恒等作用）；错误构造把信号漏到了
色 1 与色 2——**这就是颜色混合的直接证据**。非零格点数 `7` 而非 `6` 是因为
delta 源自己的位置也非零（`6x - Σ邻居` 在源点等于 6，在 6 个最近邻各等于 -1）。

原生 kernel 的索引算术证实了这个布局（`lattice_laplacian.cpp:16-27`）：

```cpp
std::size_t LatticeSet<Real>::laplacian_gauge_index(
    int row, int column, int direction, int x, int y, int z) const {
  int64_t index = row;
  index = index * kColor + column;      // ← 轴 1
  index = index * 3 + direction;        // ← 轴 2
  index = index * geometry_.local[0] + x;
  ...
}
```

阅读顺序即内存顺序：`row`（轴 0）→ `column`（轴 1）→ `direction`（轴 2）→ `x,y,z`。

CUDA 侧的对应证据是方向常量的乘子：`tmp_U = origin_U + _X_ * lat_xyzt`
（`laplacian.cu:68`）、`_Y_ * lat_xyzt`（`:105`）、`_Z_ * lat_xyzt`（`:142`），
其中 `_X_=0, _Y_=1, _Z_=2`（`define.h:39-41`）——方向偏移是**在坐标偏移之上再乘
`lat_xyzt` 的第三个 stride**，与 `[cout][cin][dir][x][y][z]` 的行优先布局一致。

### 3.3 `params` 的必要覆盖

`_laplacian.py:173-185` 从 `define.params` 模板克隆后覆盖 5 个槽：

```python
params = define.params.clone()
params[define._LAT_X_] = lx
params[define._LAT_Y_] = ly
params[define._LAT_Z_] = lz
# 独立 Laplacian kernel 内部是 T=1 的 3D 色场，必须显式覆盖这两项。
params[define._LAT_T_] = 1
params[define._LAT_XYZT_] = lx * ly * lz
params[define._SET_PLAN_] = define._SET_PLAN_N_2_
# ...
params[define._DATA_TYPE_] = int(define.epytd(x.dtype).item())
```

| 槽 | 常量 | 值 | 不覆盖会怎样 |
|---|---|---|---|
| 0-2 | `_LAT_X_/_Y_/_Z_` | `lx, ly, lz` | 按模板的 32³ 解引用 → 越界 |
| 3 | `_LAT_T_` | **`1`** | kernel 会把 `lat_t` 当 32，坐标解码错位 |
| 4 | `_LAT_XYZT_` | **`lx*ly*lz`** | 内核的线程上界与 stride 全错 |
| 16 | `_SET_PLAN_` | **`-2`** | KUPL 直接抛"Laplacian operation requires params[_SET_PLAN_]=-2" |
| 14 | `_DATA_TYPE_` | 按 `x.dtype` | **c128 被按 c64 reinterpret，实测相对误差 8.3e158** |

`_LAT_T_ = 1` 的语义在 CUDA 内核里显式注释：`int lat_t = params[_LAT_T_]; // in
laplacian, lat_t = 1`（`laplacian.cu:16`）。`_LAT_XYZT_` 是内核的 `volume`
（`laplacian.cu:17`、`:711`）。`plan = -2` 对应 `_SET_PLAN_N_2_`
（`pyqcu/cuda/define.py:43`、`define.h:71`），KUPL 侧对应
`kSetPlanLaplacian = -2`（`cpp/kupl/qcu/include/kupl/define.h:32`）。

#### `_DATA_TYPE_` 为什么必须覆盖

`pyqcu/cuda/define.py:215` 的模块级模板恒为 `params[_DATA_TYPE_] = _LAT_C64_`。
原生 kernel 用**同一个** `_DATA_TYPE_` 解释 gauge 与场指针；若调用方传 c128 场却
保留 `_LAT_C64_`，C++ 侧会按 8 字节元素遍历 16 字节数据——不是舍入噪声，是
**静默的错解**（实测相对误差 8.3e158，`_laplacian.py:182-185` 的注释）。

同一原因导出一条 fail-closed 约束（`_laplacian.py:149-157`）：

```python
if gauge.dtype != x.dtype:
    raise ValueError(
        f"backend={backend!r} 需要 gauge 与场的 dtype 一致，"
        f"收到 gauge={gauge.dtype} / x={x.dtype}")
```

**不允许**用 dtype 转换"帮忙对齐"：conversion 会让指针大小与 `_DATA_TYPE_` 再次
脱钩，正是这个缺陷的成因。

---

## 4. 三个后端的实现

### 4.1 reference（纯 torch，单位规范）

`laplacian_reference_matvec`（`_laplacian.py:61-91`）：

$$
(\mathcal{L}_{\text{ref}}\,x)(n) \;=\; 6\,x(n) \;-\; \sum_{\mu<3}\big(p_\mu^{(+)} \cdot x(n+\hat\mu) + p_\mu^{(-)} \cdot x(n-\hat\mu)\big)
$$

纯文本：

```text
L_ref x (n) = 6 x(n) - sum_{mu<3} [ p_mu_fwd * x(n+mu) + p_mu_bwd * x(n-mu) ]
```

$p^{(\pm)}$ 是 §2.2 的边界符号，在周期时恒为 1。实现要点：

| 项 | 位置 | 说明 |
|---|---|---|
| 对角项 | `_laplacian.py:76` | `out = 6.0 * x` |
| 轴定位 | `:78` | `ward = x.ndim - 3 + axis`，动态支持前导批维 |
| 前向移位 | `:79` | `roll(x, -1, ward)` |
| 后向移位 | `:80` | `roll(x, 1, ward)` |
| 边界符号 | `:85-86` | 只在 `phase[axis] < 0` 时施加 |
| 累减 | `:87` | `out = out - forward - backward` |

reference 后端**只支持单位规范**——它完全不接受 `gauge` 参数
（`_laplacian.py:130-131` 直接 `return laplacian_reference_matvec(...)`，不看
`gauge`）。这是一条硬限制：带规范场的反周期实验**当前无法做**。

复杂度：每步 6 次 `roll`（3 轴 × 2 方向）+ 7 次逐元素复数乘加，全部是带宽受限的
整场遍历，不涉及 halo（`roll` 在整格上绕回，因此 reference 后端只对
**每 rank 持整格副本**有效，见 §7）。

### 4.2 CUDA / DCU（kernel 结构、生命周期）

#### kernel 结构

8 个 kernel 覆盖 3 个方向 × {内部, 前向面, 后向面} + 完成项：

| kernel | 行 | 作用 |
|---|---|---|
| `laplacian_inside` | `laplacian.cu:8-159` | 内部点：6 个 hop 累加到 `dest` |
| `laplacian_{x,y,z}_send` | `:161-249`（x）等 | 面打包 + 预乘 link，送 halo |
| `laplacian_{x,y,z}_recv` | `:251-340`（x）等 | 接收 halo 并累加到边界点 |
| `laplacian_give_complete` | `:708-721` | **对角项**：`dest = src*6 - dest` |

`_LAT_C_ = 3` 的色向量在寄存器数组里展开：`dest[_LAT_C_]`、`src[_LAT_C_]`、
`U[_LAT_CC_]`（`_LAT_CC_ = 9`，`define.h:251-253`）。

内部 kernel 的分支技巧：`for (int c0 = 0; c0 < _LAT_C_ * (move == -1); c0++)`
（`laplacian.cu:57`）——当 `move == -1`（即该 hop 绕回了全局边界）时循环长度为 0，
于是内部 kernel 只处理"真内部"的 hop，绕回的 hop 留给 send/recv 路径。这是把
"边界检测"编码进循环上界，不产生额外分支。

顺序（`LatticeLaplacian::run_mpi`，`cpp/cuda/qcu/include/lattice_laplacian.h:11-...`）：
`*_send` → (d2h + `MPI_Sendrecv` + h2d) → `laplacian_inside` → `*_recv` →
`cudaStreamSynchronize`；最后 `_run`（`:216-226`）再调 `laplacian_give_complete`。

#### 生命周期：**两个后端都必须走事务**

Cython 桥 `qcu.pyx:197-205` **只转 5 个指针**，不做任何生命周期管理：

```python
# pyqcu/cuda/qcu/qcu.pyx:197-205
def applyLaplacianQcu(_laplacian_out, _laplacian_in, _gauge, _set_ptrs, _params):
    cdef long long laplacian_out, laplacian_in, gauge, set_ptrs, params
    laplacian_out = _contiguous_pointer(_laplacian_out, "laplacian_out")
    laplacian_in = _contiguous_pointer(_laplacian_in, "laplacian_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyLaplacianQcu(laplacian_out, laplacian_in, gauge, set_ptrs, params)
```

而 C++ 侧在 `apply_laplacian.cu:14-19` 用 `_SET_INDEX_` 去 `set_ptrs` 里取
`LatticeSet*`：

```cpp
int set_index = static_cast<int *>(params)[_SET_INDEX_];
/* ... */
LatticeSet<float> *set_ptr =
    static_cast<LatticeSet<float> *>((void *)(static_cast<long long *>(
        set_ptrs)[set_index]));
```

**因此必须先 `applyInitQcu` 填好 `set_ptrs[index]`。** 早先的 CUDA 分支直接调用
`applyLaplacianQcu`，`set_ptrs` 全零 → C++ 侧解引用空指针 → SIGSEGV
（实测 job 74786529，`define_set_ptrs_absmax: 0`，见 `_laplacian.py:187-193`）。

正确事务（`_laplacian.py:200-204`）：

```python
native.applyInitQcu(set_ptrs, params, argv)
try:
    native.applyLaplacianQcu(out, x, gauge, set_ptrs, params)
finally:
    native.applyEndQcu(set_ptrs, params)
```

`try/finally` 是必需的：`applyLaplacianQcu` 抛异常时若不 `applyEndQcu`，该
`_SET_INDEX_` 槽位就会泄漏，后续调用会在错误的索引上取对象。

KUPL 侧是同一条事务（`pyqcu/kupl/qcu.py:333-337` 的 ctypes 绑定 + 同一段调用代码）。
KUPL 还额外在 C++ 侧做模式校验（`cpp/kupl/qcu/src/backend.cpp:551-560`）：

```cpp
void LatticeSet<Real>::require_laplacian_mode() const {
  if (!geometry_.laplacian) {
    throw std::runtime_error("Laplacian operation requires applyInitQcu with plan -2");
  }
  if (parameters_.get(kSetPlan) != kSetPlanLaplacian) {
    throw std::runtime_error("Laplacian operation requires params[_SET_PLAN_]=-2");
  }
}
```

即**两处**都要 `-2`：`applyInitQcu` 时的 `geometry.laplacian`
（`lattice_geometry.cpp:107`）与运行时的 `params[_SET_PLAN_]`。CUDA 侧没有这条
校验（`apply_laplacian.cu` 只看 `_DATA_TYPE_`），所以 CUDA 上漏设 plan 会走到
错误的几何上而不报错。

### 4.3 KUPL

KUPL 是独立的 C++17 MPI+OpenMP 实现，不引用 CUDA 源码（`AGENTS.md`
「三个执行层级」第 3 条）。

| 层 | 位置 |
|---|---|
| C API 声明 | `cpp/kupl/qcu/include/kupl/qcu.h:57-59` |
| C API 实现 | `cpp/kupl/qcu/src/apply_laplacian.cpp:6-18`（`api::guarded` 包裹） |
| 模式校验 | `cpp/kupl/qcu/src/backend.cpp:551-560` |
| 虚函数转发 | `cpp/kupl/qcu/src/backend.cpp:307-313` → `apply_laplacian` |
| kernel | `cpp/kupl/qcu/src/lattice_laplacian.cpp:143-208` |
| 驱动 | `lattice_laplacian.cpp:258-273` |
| Python ctypes | `pyqcu/kupl/qcu.py:333-337`，签名表 `:92` |

驱动顺序（`lattice_laplacian.cpp:258-273`）：

```cpp
void LatticeSet<Real>::apply_laplacian(Complex<Real> *output,
                                       const Complex<Real> *input,
                                       const Complex<Real> *gauge) {
  if (output == nullptr || input == nullptr || gauge == nullptr) {
    throw std::runtime_error("Laplacian received a null pointer");
  }
  post_laplacian_halo(input, gauge);          // Irecv/Isend 全部 3 方向
  compute_laplacian_local(input, gauge, output);  // 6x - 内部 hop（defer 边界面）
  if (!laplacian_requests_.empty()) {
    MPI_Waitall(...);
  }
  subtract_laplacian_boundary(gauge, output);  // 把 halo 结果减到边界点
}
```

`defer_plus` / `defer_minus`（`lattice_laplacian.cpp:161-163`、`:181-182`）负责跳过
跨 rank 的 hop，交由 `subtract_laplacian_boundary`（`:211-256`）补上。这一步是
**串行循环套 OpenMP 内层并行**（`:215` 的 `for (int dim...)` 在外，`:217` 的
`#pragma omp parallel for` 在内），每个方向一次并行区——与 `compute_laplacian_local`
的单次并行区不同。

`laplacian_site` 直接退化为 `site_linear(x, y, z, 0)`（`lattice_laplacian.cpp:11-14`），
因为 Laplacian 模式下 `local[3]` 被强制为 1（`lattice_geometry.cpp:119-122`）。

实测一致性（本文，单 rank，$L=4$，delta 源，单位规范，`backend="kupl"`）：

| dtype | `maxdiff` vs reference | 每色非零格点 |
|---|---|---|
| c64 | **0.000000e+00** | `[7, 0, 0]` |
| c128 | **0.000000e+00** | `[7, 0, 0]` |

即**逐位一致**，不是"在容差内一致"：两者都是"6 乘输入 − 2 个邻居"的同一串
浮点运算，Kahan 意义上的加法顺序也相同。

---

## 5. 特征向量生成

### 5.1 本征问题形式

求 Hermitian 半正定算子 $\mathcal{L}$ 的 $k$ 个最低（或最高）本征对：

$$
\mathcal{L}\, u_i \;=\; \lambda_i\, u_i, \qquad
0 \le \lambda_0 \le \lambda_1 \le \cdots, \qquad
\langle u_i, u_j\rangle = \delta_{ij}
$$

纯文本：

```text
L u_i = lambda_i u_i,  0 <= lambda_0 <= lambda_1 <= ...,  <u_i,u_j> = delta_ij
```

入口是 `laplacian_eigenpairs`（`pyqcu/torch/solver/_laplacian_eigen.py:268`），
从 `pyqcu.solver`（`pyqcu/solver/__init__.py:23`）与 `pyqcu.torch.solver`
（`pyqcu/torch/solver/__init__.py:11`）两处导出。它对应 QUDA 的 `eigensolveQuda`。

**谱的结构**（重要，踩过）：色指标在 reference 后端是恒等作用，所以

$$
\mathcal{L}_{3\otimes L^3} \;=\; \mathcal{L}_{\text{scalar}} \otimes I_3
$$

纯文本：

```text
L (on colour x space) = L_scalar (x) I_3
```

即**每个**标量本征值都是 **3 重**简并。$4^3$ 周期格点的前 3 个本征值是
`0, 0, 0`，而不是标量谱的 `0, 2, 2`。拿标量谱逐项比对会得到全 1 的相对误差
（`skills/pyqcu-solver/SKILL.md:836-841` 记录了这次的教训）。本文实测零空间维数
= 3（$L=4$ 稠密对角化，§6.2）。

### 5.2 `tr_lanczos` 的接口（`matvec`, `atol`）

```
tr_lanczos(matvec, v0, ncv=32, k=6, tol=1e-8, max_iter=400,
           verbose=True, atol=None) -> (evals, evecs)
```
（签名见 `_lanczos.py:20-24`）

| 参数 | 含义 |
|---|---|
| `matvec` | $A\cdot v$，形状即算子定义域（`_lanczos.py:36`） |
| `v0` | 初始向量，**必填**（`:48-49` 抛 `ValueError`） |
| `ncv` | 基容量 $m$，要求 `ncv >= 2k+2`（`:50-51`） |
| `k` | 请求的本征对数 |
| `tol` | 相对残差容差 |
| `max_iter` | matvec 步数上限 |
| `atol` | **绝对残差容差**，`None` = 纯相对（旧行为，逐位不变） |

#### 收敛判据

$$
\text{估计闸门}: \ r_i = |\beta\, S_{m-1,i}| \ <\ \max\big(\text{tol}\cdot\max(|\theta_i|, 10^{-30}),\ \text{atol}\big)
$$

$$
\text{真残差闸门}: \ \|A y_i - \lambda_i y_i\| \ \le\ \max\big(100\cdot\text{tol}\cdot\max(|\lambda_i|,10^{-30}),\ \text{atol}\big)
$$

纯文本：

```text
estimate gate: r_i = |beta * S[-1,i]| < max( tol*max(|theta_i|,1e-30), atol )
true-residual gate: ||A y_i - lambda_i y_i|| <= max( 100*tol*max(|lambda_i|,1e-30), atol )
```

源码：`_lanczos.py:80-95`（两个闭包）、`:119`（残差估计
`res = [abs(beta * float(S[-1, i])) for i in range(k)]`）、`:123`（估计闸门）、
`:129-131`（真残差核验）。

`atol=None` 分支（`_lanczos.py:80-85`）：

```python
def _est_tol(lam: float) -> float:
    return tol * max(abs(lam), 1e-30)
def _true_tol(lam: float) -> float:
    return 100.0 * tol * max(abs(lam), 1e-30)
```

`atol` 给定时（`:90-95`）：

```python
_atol = float(atol)
if _atol < 0.0:
    raise ValueError("PYQCU::SOLVER::TRLANCZOS:\n atol must be >= 0 (None = pure relative)")
def _est_tol(lam: float) -> float:
    return max(tol * max(abs(lam), 1e-30), _atol)
def _true_tol(lam: float) -> float:
    return max(100.0 * tol * max(abs(lam), 1e-30), _atol)
```

**注意绝对项不乘 100。** `atol` 对调用方的语义必须是"真残差 ≤ atol"，否则传
`1e-8` 实际放行 `1e-6`（`_lanczos.py:78-79` 的注释）。相对项保留历史的 100× 松量，
所以非零模算符的行为不变。

`atol = 0.0` 与 `atol = None` **逐位相同**：`max(x, 0.0) == x` 对
$x \ge 0$ 恒成立。这条已被 `pyqcu/test/torch_qcu.py:2519-2521` 的
`legacy_bitwise` 断言覆盖（`legacy == zero_floor` 且 `torch.equal` 比较 Ritz 向量）。

### 5.3 零模处理与判据

周期边界的 $\lambda_{\min}$ **精确为 0**（本征向量是常数色向量）。纯相对判据在
$\lambda = 0$ 处退化成

$$
\text{tol}\cdot\max(0, 10^{-30}) \;=\; \text{tol}\cdot 10^{-30} \;\approx\; 10^{-38}
$$

纯文本：

```text
tol * max(0, 1e-30) = tol * 1e-30 ~ 1e-38
```

这个阈值达不到，因此零模算符上会出现两种病态之一（调用方无法预知是哪一种）：
跑满 `max_iter`（但 $\theta$ 其实已精确），或者"收敛"但 $\lambda$ 带 $O(\epsilon)$
符号噪声。两次独立实测见 `skills/pyqcu-solver/SKILL.md:700-734`。

因此 `laplacian_eigenpairs` **默认 `atol=1e-8`**（`_laplacian_eigen.py:273`），
传 `None` 会发 `RuntimeWarning`（`:368-374`）。

#### 判据

`zero_mode_matvecs` 是"零模算符能在预算内终止"的**代理指标**：单次调用消耗的
matvec 数。判据是

$$
\texttt{zero\_mode\_matvecs} \;<\; 2000
$$

纯文本：

```text
zero_mode_matvecs < 2000
```

实测值 **804**（任务书口径）。这个数字在本文**无法独立复核**：当前
`pyqcu/test/policy.py:428` 的正式门是 `{"lt": 200}`，与任务书的 `2000` 不同；
`skills/pyqcu-testing/SKILL.md:516` 记录的是 c64 的 `22`、`SKILL.md:566` 也写
`< 200`。`804` 应当来自另一组配置（`ncv`/`tol`/格点规模不同）。**本文只按任务书
记录 804 与 2000 这个口径，正式门是 200**——两者不要混用（§7 列为未验证项）。

对照的失败模式是"预算耗尽"：`max_iter=400` 而返回 401 matvec
（`policy.py:425-427` 的注释："旧实现因 atol=1e-6 在 c64 上不可达而耗尽预算，报 401"）。
`< 200` 的门正是为了把 401 判红。

#### 退化与 deflation

单向量 Lanczos 在精确算术下每个**不同**本征值只给一个向量，重数信息会丢。
`laplacian_eigenpairs` 用**显式 deflation** 逐个解锁：

$$
A_j \;=\; A \;+\; \sigma \sum_{i<j} u_i u_i^{\dagger},
\qquad \sigma = 4\,|\lambda|_{\max} + 1
$$

纯文本：

```text
A_j = A + sigma * sum_{i<j} |u_i><u_i|,   sigma = 4 * |lambda|_max + 1
```

源码：`_laplacian_eigen.py:425-431`（`deflated_matvec`）、`:412-420`（$\sigma$ 的取定；
`|lambda|_max` 由 24 次幂迭代估计，`_spectral_norm_estimate`，`:254`）。
$\sigma$ 对谱宽恒有 $\sigma > \lambda_{\max} - \lambda_{\min}$，于是 $A_j$ 的最低
本征值就是下一个待求值（含重数）。`deflation_shift=` 可显式覆盖 $\sigma$。

每次调用 `tr_lanczos(k=1)`（`:454-463`），新的随机起点经 `orthonormalize`
（`:433-438`）与已找到的向量正交。

**代价**：`n_conv` 大时 matvec 数**线性增长**——QUDA 用 block Lanczos
（`BLKTRLM`/`TRLM3D`）一次性解析重数，本实现没有（§7）。

### 5.4 收敛判据与实测迭代数

#### 算子级的最终判据

`laplacian_eigenpairs` 在返回前独立重算每对的真残差（`_laplacian_eigen.py:480-486`）：

```python
for lam, vec in zip(evals, evecs):
    residual = laplacian_matvec(vec, backend=backend, gauge=gauge,
                                boundary_phase=boundary_phase,
                                device=device, dtype=None) - lam * vec
    counters["matvecs"] += 1
    true_residuals.append(float(tools.norm(residual)))
```

闸门（`:494-498`）：

$$
\text{converged} \;\Longleftrightarrow\; \forall i:\ \|Av_i - \lambda_i v_i\| \le
\max\big(\text{tol}\cdot\max(|\lambda_i|,10^{-30}),\ \text{atol}\big)
$$

纯文本：

```text
converged  <=>  for all i: ||A v_i - lambda_i v_i|| <= max(tol*max(|lambda_i|,1e-30), atol)
```

注意与 §5.2 的真残差闸门差一个因子 100——Lanczos 内部用的是历史松量，
算子级判据用的是**严格**闸门。所以 `info["converged"]=True` 是比"Lanczos 自报收敛"
更强的断言。

#### 实测迭代数

| 场景 | 配置 | matvec | 出处 |
|---|---|---|---|
| $4^3$ 周期，`n_conv=3` | `ncv=24 tol=1e-10 atol=1e-10` | **56** | `skills/pyqcu-solver/SKILL.md:861` |
| $6^3$ 周期，`n_conv=3` | 同上 | **74** | `:862` |
| $4^3$ 周期，`n_conv=6`（跨简并） | 同上 | **85** | `:863` |
| $6^3$ 周期，`n_conv=6` | 同上 | **124** | `:864` |
| $6^3$ 周期，`n_conv=6`（另一轮） | — | **222** | `:933` |
| $4^3$ 零模（`tr_lanczos` 直接调） | `ncv=16 k=2 tol=1e-8 atol=1e-8` | **10** | `:747` |
| $8^3$ 零模（同上） | 同上 | **49** | `:748` |

`n_conv=3` 的 56→74（$4^3$→$6^3$）说明 matvec 数随体积增长但**不是**线性爆炸；
`n_conv=6` 的 85/124 相对 `n_conv=3` 的 56/74 大致翻倍，符合 deflation 的线性代价。

`info["iterations"]`（`_laplacian_eigen.py:502`）与 `info["matvecs_lanczos"]`（`:513`）
**当前是同一个计数器**（`counters["matvecs"]`，两者都读它）——包括 deflation 的
幂迭代与最终真残差重算。名字暗示的"Lanczos 专属 matvec"并不存在独立计数，
这是命名上的不精确，不是缺陷。

---

## 6. 实测验证

本节区分三种证据等级：**历史实测**（有记录、本轮未复跑）、**本文实测**
（本轮在本机跑过）、**未验证**。

### 6.1 delta 源逐位对照（`maxdiff = 0.0`）

配置：单 rank，$L=4$（$4^3$），delta 源 `src[0, 1, 2, 3] = 1`（单色），
单位规范 `gauge[...] = eye.view(3,3,1,1,1,1)`。

| dtype | `backend="kupl"` vs `backend="reference"` `maxdiff` | 相对 |
|---|---|---|
| c64 | **0.000000e+00** | 0.000e+00 |
| c128 | **0.000000e+00** | 0.000e+00 |

`maxdiff` 是逐元素 `max|a - b|`，`rel` 是 `maxdiff / max|ref|`。两者都是 0，
说明**逐位一致**而不是"在浮点容差内一致"。

CUDA 侧的 `maxdiff = 0.0`（c64 与 c128）来自任务书口径的实测；本机
`torch.cuda.is_available() == False`（`device_count == 0`），**本文无法复跑**，
按历史实测记录（§7 列为未验证项）。CUDA 与 reference 逐项一致的结构性依据是
§4.2 的 kernel 与 §1.1 的 `laplace_ref` 逐项相同；KUPL 的 0.0 是它的强旁证
（两个独立原生实现给出同一个 0.0，说明 reference 侧没有隐藏约定）。

另有一项历史实测（`backend="reference"`，$L=6$，c64）：与库内 `laplace_ref`
`rel = 1.03e-07`（`docs/quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md:341`）。
这个非零来自两处实现**减法顺序不同**（`laplace_ref` 先 `roll(+1)`，适配器先
`roll(-1)`），是 fp32 的结合律差异，不是契约差异；本文的 `maxdiff=0.0` 是在
同一顺序下得到的。

### 6.2 解析本征值对照（`2.679492e-01`）

黄金判据：x 方向反周期，最低模 $k = \pi/L$，另两轴取 $k=0$，则

$$
\lambda_{\min} \;=\; 6 - 2\cos\!\big(\pi/L\big) - 4
$$

纯文本：

```text
lambda_min = 6 - 2 cos(pi/L) - 4
```

$L=6$ 时 $= 2.679491924311\mathrm{e}{-}01$。

| 项 | 值 | 来源 |
|---|---|---|
| 解析值 | `2.679492e-01` | 本节公式，$L=6$ |
| 历史实测（`_laplacian_eigen` 端到端） | `2.679460e-01` | `docs/quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md:348-350`、`logs/v202612022331.txt:68-69` |
| 本文实测（reference Rayleigh 商，$L=6$） | `2.679491924311e-01` | 本轮 |
| 本文实测残差 $\|Av-\lambda v\|$ | `1.126e-14` | 本轮 |

历史实现在第 5 位有效数字上对上（`2.679460` vs `2.679492`，相对差
$1.2\mathrm{e}{-}05$）；本文用精确的反周期平面波做 Rayleigh 商，对上 12 位。
差异的解释：历史那次跑的是端到端 Lanczos（`tol=1e-6` 级别的收敛），本文用的是
解析本征向量（无迭代误差）。**两者不冲突**：历史值证明"反周期确实接上了"，
本文值证明"接上后的算子就是解析算子"。

#### roll 方向陷阱的量化

同一 $L=4$ 问题，稠密矩阵（c128，basis 逐列构造）：

| 变体 | $\|A - A^H\|_{\max}$ | $\lambda_{\min}$ | 与解析值 `5.857864376269e-01` 的相对误差 |
|---|---|---|---|
| 正确切片 | **0.000e+00** | `5.857864376269e-01` | `7.581e-15` |
| 方向写反 | **2.000e+00** | `3.767483e-15` | `1.000e+00` |

写反后算子**非厄米**（差 2.0，恰好是"一个 hop 的两次取负"的量级），$\lambda_{\min}$
落到数值零。这就是"方向搞反过一次"那次的失效形态：结果看起来像"反周期没生效"，
而实际上算子已经不厄米了——任何基于"最小本征值应 > 0"的断言都会红。

在 $L=6$ 上对**解析本征向量**做 Rayleigh 商复核同一陷阱：

| 变体 | Rayleigh 商 | 相对解析值 |
|---|---|---|
| 正确 | `2.679491924311e-01` | `0.000e+00` |
| 写反 | `2.000000000000e+00` | `6.464e+00`（相对误差 646%） |

写反后 Rayleigh 商变成 2.0 而不是接近 0——因为解析平面波在该（错误）算子下
根本不是本征向量。**这两种失效形态不同**（$L=4$ 稠密谱落到 0、$L=6$ 的 Rayleigh
商落到 2），取决于比较的是谱还是固定向量。所以判据要选"**对固定向量算 Rayleigh
商并与解析值比对**"：它对方向错误最敏感（646% vs 100%），且不依赖 eigensolver。

#### 零模维数

$L=4$ 周期，稠密对角化：$|\lambda| < 10^{-10}$ 的本征值**恰好 3 个**，
与 §5.1 的"3 重色简并"一致。$\lambda_{\min} = -8.882\mathrm{e}{-}16$（数值零），
次低谱为 `2.000e+00`（3 重）。

### 6.3 精度极限

| 精度 | 可达下限 | 理论 $\epsilon$ | 推荐 `tol` 上限 | 出处 |
|---|---|---|---|---|
| c64 | **8.8e-08** | 1.19e-7（fp32） | 1e-7（常规 1e-6） | `docs/quda_pyqcu_completion_ledger_20261202.md:743` |
| c128 | **5.56e-16** | 2.22e-16（fp64） | 1e-15（常规 1e-8~1e-10） | `:744` |

两者都与机器 $\epsilon$ **同量级**，这是"实现没有引入额外误差"的强证据：
`8.8e-08 / 1.19e-7 = 0.74`，`5.56e-16 / 2.22e-16 = 2.50`。若是算法缺陷，
下限会落在 $\epsilon$ 的远上方（如 1e-4）。

**这条极限直接决定 `tol` 的可选范围**：`_lanczos.py:60-62` 的 `_ritz()` 用
float64 `eigh`，但 $H$ 的元素来自场 dtype 的内积（c64 时只有约 1e-7 的有效位数）。
因此 c64 上把 `tol` 设到 `1e-8` 以下没有意义——阈值比可达精度还严，结果是跑满
`max_iter`。

`pyqcu/test/policy.py` 的门按 dtype 分档而不是写死一个绝对值
（`"zero_mode_residual": {"le": "solve"}`，`:424`）：`atol` 是绝对量，其可达值由
工作精度决定，写死 `1e-4` 在 c64 + `atol=1e-3` 时不可达（实测 8.90e-04）。

---

## 7. 已知限制

### 7.1 边界条件

| 限制 | 后果 | 状态 |
|---|---|---|
| 原生 kernel（CUDA/KUPL）**只支持周期** | `KUPL_BOUNDARY_PHASE` 对 Laplacian **静默无效** | 设计如此 |
| reference 后端**只支持单位规范** | 带规范场的反周期实验**做不了** | 未实现 |
| 原生 kernel 无 hop sign 通道 | 要支持反周期必须改 kernel | 未实现 |

### 7.2 后端覆盖

| 能力 | reference | KUPL | CUDA/DCU |
|---|---|---|---|
| 3D Laplacian（单位规范） | ✅ | ✅ | ✅（历史实测，本文未复跑） |
| 3D Laplacian（一般规范） | ❌ | ✅ | ✅ |
| 反周期 | ✅ | ❌ | ❌ |
| 特征向量 | ✅ | 未验证（matvec ✅，`laplacian_eigenpairs` 未跑） | 未验证（未跑） |
| 域分解（每 rank 持部分格点） | ❌ | **matvec ✅**（2026-12-04 实测：2 rank KUPL vs 1 rank gather `rel=6.93e-17`） | 理论可行（有 `MPI_Sendrecv`） |

`laplacian_eigenpairs(backend="cuda"|"kupl")` 会把 `laplacian_matvec` 的对应后端
喂给 Lanczos，但这两个后端上的**本征求解**仍未真实运行过
（`skills/pyqcu-solver/SKILL.md:945-947` 记录同一结论）。**2026-12-04 更新：**
原生 `laplacian_matvec` 的 KUPL 2 rank 域分解已实测（8³、c128、`max|diff|=3.55e-15`、
`rel=6.93e-17`）；这是 matvec 的结论，不能外推到 `laplacian_eigenpairs`/Lanczos。

### 7.3 `_lanczos.py` 的归约口径是**混的**

- `beta = tools.norm(w)`（`_lanczos.py:110`）、`v0` 归一化（`:53`）、真残差（`:129`）
  走 `pyqcu.tools.norm` → `_linalg.py:102-110` → `_allreduce_flat`（`:39-54`）
  → **全局** MPI Allreduce；
- $H$ 的列 `_torch.matmul(Vm, Av...)`（`:101`、`:177`）、重正交化
  `_torch.vdot(u, w)`（`:106-109`）、`H[0][0]`（`:56`）是**本地** torch 内积。

在**真正做域分解**时这个组合是错的：$H$ 会被算成全局内积的一个 rank 部分和
（$\approx$ 真值的 $1/N$），而 $\beta$ 仍是全局量，两者不成比例。`_lanczos.py`
属禁改文件，`_laplacian_eigen.py` 用 `mpi_mode` 显式限定语义：

| `mpi_mode` | 行为 |
|---|---|
| `"auto"`（默认） | `size==1` → `strict`；`size>1` → `replicated`（`_laplacian_eigen.py:382-383`） |
| `"replicated"` | 往 `_mpi_roll` 上下文栈压一个 size-1 communicator，`_linalg._communicator()` 优先取它（`_linalg.py:15-26`），Allreduce 退化为恒等拷贝 ⇒ 全部归约变 rank 本地 |
| `"strict"` | 不动归约；`size>1` 时发 `RuntimeWarning` |

`replicated` 模式下检测到活动的**分布式** roll 上下文会直接
`NotImplementedError`（`_laplacian_eigen.py:194-201`），不静默出错。

**`laplacian_eigenpairs`/Lanczos 的域分解当前不支持。** 这是 §7 里最实质的限制。
**2026-12-04 限定**：这条只针对本征求解的归约口径；`laplacian_matvec` 的原生 3D 分域
本身已可用（2 rank KUPL 对 1 rank gather 实测 `rel=6.93e-17`，见 §7.2），不能把两者混为一谈。

### 7.4 与 QUDA `eigensolveQuda` 的差距

未实现的字段（逐条，不要假设有）：

| QUDA `QudaEigParam` 字段 | 状态 |
|---|---|
| `eig_type` = `BLKTRLM`/`TRLM3D`（block Lanczos） | ❌ 只有单向量 TR-Lanczos + deflation |
| `use_poly_acc`/`a_min`/`a_max`/`poly_deg`（Chebyshev） | ❌ |
| `max_restarts`/`check_interval` | 仅粗对应 `max_iter` |
| `qr_tol` | ❌ 用 `torch.linalg.eigh`（float64） |
| `require_convergence` | ❌ 不抛错，只报 `info["status"] = "not_converged"` |
| `preserve_deflation`/`n_ev_deflate` | ❌ deflation 只在单次调用内有效 |
| `use_dagger`/`use_norm_op`/`use_pc` | ❌ 固定用裸 Laplacian |
| `spectrum` = LI/SI/LM/SM | ❌ 只支持 SR/LR（Laplacian 谱全实，缺的本来也没意义） |
| `QUDA_EIG_IRAM` | ❌ 无 ARPACK |

细节见 `skills/pyqcu-solver/SKILL.md:929-947`。

### 7.5 其他

| 限制 | 说明 |
|---|---|
| `_LAT_T_` 必须手动设为 1 | 不是从形状推断的；漏设会静默错解（§3.3） |
| `_DATA_TYPE_` 必须按 dtype 覆盖 | 漏设 → c128 被当 c64，实测 8.3e158（§3.3） |
| 两侧 `_SET_PLAN_=-2` 校验只有 KUPL 做 | CUDA 上漏设会走到错误几何而无报错（§4.2） |
| `info["iterations"]` 与 `info["matvecs_lanczos"]` 是同一个计数器 | 命名不精确，不是缺陷（§5.4） |
| 每 rank 必须持完整格点（reference 后端） | `roll` 不做 halo（§4.1） |
| `n_conv` 大时 matvec 线性增长 | 无 block Lanczos（§5.3） |
| 本文未复跑 CUDA/DCU | 本机无设备（`device_count == 0`） |

---

## 附录 A：公式 → 源码位置索引

| 公式 | 位置 |
|---|---|
| $\mathcal{L}x = 6x - \sum_\mu(U_\mu x_+ + U_\mu^\dagger x_-)$ | `cpp/cuda/qcu/src/laplacian.cu:719`（对角）；`cpp/kupl/qcu/src/lattice_laplacian.cpp:156-202`（完整协变形式） |
| 单位规范 $6x - \sum_\mu(x_+ + x_-)$ | `pyqcu/testing/qcu/single_qcu_laplacian.py:9-14`；`pyqcu/torch/tools/_laplacian.py:76-87` |
| 半正定 / 厄米性 | `lattice_laplacian.cpp:193-195`（后向用 `conj`）+ `:172` 前向 $\Rightarrow$ 厄米配对 |
| 截断误差 $O(a^2)$ | 无源码（解析推导，§1.3）；离散形式以 `laplacian.cu:719` 为准 |
| 周期性取模 `move_backward`/`move_forward` | `cpp/cuda/qcu/include/define.h:330-337` |
| 前向/后向边界符号 | `pyqcu/torch/tools/_laplacian.py:79-81`、`:85-86`、`:93-101` |
| $\lambda_{\min} = 6 - 2\cos(\pi/L) - 4$ | 测试侧 `pyqcu/test/torch_qcu.py:2632`（等价 $3\cdot4\sin^2(\pi/2L)$ 形式） |
| $[3,L_x,L_y,L_z]$ 场形状 | `_laplacian.py:136-142` |
| gauge $[c_{out},c_{in},\mu,x,y,z]$ | `_laplacian.py:143-147`；`lattice_laplacian.cpp:16-27` |
| 方向 stride（`_X_*lat_xyzt`） | `cpp/cuda/qcu/src/laplacian.cu:68`、`:105`、`:142` |
| `params[_LAT_T_]=1` | `_laplacian.py:178`；`laplacian.cu:16` |
| `params[_LAT_XYZT_]=Lx*Ly*Lz` | `_laplacian.py:179`；`laplacian.cu:17`、`:711` |
| `params[_DATA_TYPE_]` 覆盖 | `_laplacian.py:185`；`define.py:215`（模板恒 c64） |
| dtype 一致性 fail-closed | `_laplacian.py:153-157` |
| 生命周期 init→op→end | `_laplacian.py:200-204`；`qcu.pyx:197-205`（桥不做管理） |
| KUPL 双 `-2` 校验 | `cpp/kupl/qcu/src/backend.cpp:551-560`；`lattice_geometry.cpp:107` |
| 估计闸门 $r_i = \|\beta S_{m-1,i}\|$ | `_lanczos.py:119`、`:123` |
| $\text{atol}$ 混合判据 | `_lanczos.py:90-95` |
| 真残差闸门（Lanczos 内） | `_lanczos.py:129-131` |
| 算子级真残差 + 闸门 | `_laplacian_eigen.py:480-486`、`:494-498` |
| deflation $A + \sigma\sum uu^\dagger$ | `_laplacian_eigen.py:425-431` |
| $\sigma = 4\|\lambda\|_{\max}+1$ | `_laplacian_eigen.py:412-420`、`:254` |
| 全局 Allreduce 单次打包 | `pyqcu/torch/tools/_linalg.py:39-54` |
| 块 Gram $G_{ij} = \langle a_i, b_j\rangle$ | `_linalg.py:158-195`（`block_vdot`）、`:198-211`（`block_norm_many`） |
