# 边界相位（hop sign）的形式化定义

本文给出 PyQCU 中「四方向作用量周期性条件」的数学定义、存储布局与各后端的接线状态。
所有公式都与源码逐一对应，行号于 2026-12-03 在当前工作树逐条核对
（`wilson_dslash.cu` 1588 行、`wilson_dslash.h` 103 行、`lattice_wilson_dslash.h` 835 行、
`boundary_phase.h` 162 行）。

---

## 1. 物理约定

每个方向 $\mu \in \{x, y, z, t\}$ 有一个相位

$$
p_\mu \in \{+1, -1\}
$$

| 值 | 边界 |
|---|---|
| $p_\mu = +1$ | 周期 |
| $p_\mu = -1$ | 反周期 |

常见配置：

$$
p = (1, 1, 1, -1) \quad\Longleftrightarrow\quad \text{QUDA 的 \texttt{t\_boundary} = -1}
$$

时间方向反周期是有限温度费米子的标准选择；三个空间方向保持周期。

---

## 2. Wilson 跳跃项

Wilson–Clover 算符

$$
(D\psi)(n) \;=\; \psi(n)
\;-\;\kappa \sum_{\mu}\Big[
(1-\gamma_\mu)\,U_\mu(n)\,\psi(n+\hat\mu)
\;+\;(1+\gamma_\mu)\,U_\mu^{\dagger}(n-\hat\mu)\,\psi(n-\hat\mu)
\Big]
$$

边界相位**只乘在跨越全局边界的那个跳跃上**：内部跳跃（包括 MPI 进程之间的 halo
交换）不受影响。这一点是理解整个设计的关键——相位属于「拓扑边界」，不属于
「数据分布边界」。

---

## 3. hop sign 的定义

设

- $G_\mu$ —— $\mu$ 方向的**网格进程数**（`params[_GRID_X_ + mu]`）
- $r_\mu$ —— 当前 rank 在 $\mu$ 方向的**坐标**（由 `params[_NODE_RANK_]` 解码得到）

定义后向与前向的两个符号：

$$
s_\mu^{\text{back}}(r) \;=\;
\begin{cases}
p_\mu, & G_\mu = 1 \ \text{或}\ r_\mu = 0 \\[2pt]
+1, & \text{否则}
\end{cases}
$$

$$
s_\mu^{\text{fwd}}(r) \;=\;
\begin{cases}
p_\mu, & G_\mu = 1 \ \text{或}\ r_\mu = G_\mu - 1 \\[2pt]
+1, & \text{否则}
\end{cases}
$$

$G_\mu = 1$ 时该方向没有分域，两个边界都是全局边界，所以两个符号都取 $p_\mu$。

### 源码

`cpp/cuda/qcu/include/boundary_phase.h:115` `fill_params_hop_signs()`：

```cpp
const int last            = grid[dim] - 1;
const bool back_at_edge   = grid[dim] == 1 || coord[dim] == 0;
const bool forward_at_edge= grid[dim] == 1 || coord[dim] == last;
const int  value          = phase[dim] < 0 ? -1 : 1;

params[_HOP_SIGN_BASE_ + 2 * dim + _HOP_BACK_]    = back_at_edge    ? value : 1;
params[_HOP_SIGN_BASE_ + 2 * dim + _HOP_FORWARD_] = forward_at_edge ? value : 1;
```

（变量声明在 `:128-129`，`value` 在 `:131`，两条写入在 `:132-135`。）

---

## 4. 施加方式

本节分两部分：**物理定义**（边界条件属于哪一段跳跃）与**实现**（代码实际修改哪个量）。
两者在代数上等价，但不是同一件事，混起来讲会导出错误的心智模型。

### 4.1 物理定义：相位属于 link

边界条件是**规范 link 的属性**，不是费米子的属性。在第 2 节的跳跃项中代入

$$
U_\mu(n) \;\longrightarrow\; \tilde U_\mu(n) \;=\; \sigma_\mu^{\text{fwd}}(n)\cdot U_\mu(n),
\qquad
U_\mu^{\dagger}(n-\hat\mu) \;\longrightarrow\; \sigma_\mu^{\text{back}}(n)\cdot U_\mu^{\dagger}(n-\hat\mu)
$$

其中 $\sigma$ 只在该 link 跨越全局边界时取 $p_\mu$。等价写法是定义**有效 link**

$$
\tilde U_\mu(n) \;=\; \sigma^{\text{fwd}}_\mu(n)\,U_\mu(n)
$$

于是整条 dslash 用 $\tilde U$ 当作普通周期算符即可。

**$\tilde U$ 不被写回存储**。规范场数据在任何情况下都保持原始值——相位是
**访问时施加**的，同一个 `U_mu(n)` 在周期与反周期下是同一份字节。

### 4.2 实现：符号被搬到费米子上

因为 $\sigma \in \{+1,-1\}$，有

$$
\tilde U_\mu(n)\,\psi(n+\hat\mu)
\;=\;\sigma_\mu^{\text{fwd}}(n)\cdot\big(U_\mu(n)\,\psi(n+\hat\mu)\big)
\;=\;U_\mu(n)\cdot\big(\sigma_\mu^{\text{fwd}}(n)\,\psi(n+\hat\mu)\big)
$$

即「对 link 取负」与「对邻居旋量取负」给出同一个数。内核选择后者：
`get_u()` 读出的 U 原样进入矩阵乘法，**被取负的是 `src`**（邻居旋量缓冲）。

这一选择的代价更低：一次 `negate_vals(src, 12)`（12 个复分量）覆盖该邻居
对所有色指标的贡献，而改 U 需要在每次 `get_u()` 之后、或在共享缓冲上做。

### 4.3 前向与后向的索引不对称（易错点）

从 **dest 点 $n$** 看，两个方向的 U 与 ψ 位置**不同**。
下表按方向 $\mu \in \{x,y,z,t\}$ 给出同一套规则，`lat_μ` 指该方向的局部长度
（源码里分别是 `lat_x` / `lat_y` / `lat_z` / `lat_t`）：

| 方向 | 读取的 link | 读取的 ψ | 后向取负条件 | 前向取负条件 |
|---|---|---|---|---|
| 通用 | 后向 $U_\mu(n-\hat\mu)$ / 前向 $U_\mu(n)$ | 后向 $\psi(n-\hat\mu)$ / 前向 $\psi(n+\hat\mu)$ | `move == lat_μ - 1` | `move == 1 - lat_μ` |

四个方向在 `wilson_dslash.cu` 里各有一份，**代价常数与条件形式完全相同，
只有长度变量与 `t` 方向的绕回计算不同**：

| $\mu$ | 后向取负条件 | 前向取负条件 | 时间方向的特例 |
|---|---|---|---|
| $x$ | `:78` `hop_b_x < 0 && move == lat_x - 1` | `:106` `hop_f_x < 0 && move == 1 - lat_x` | — |
| $y$ | `:138` `hop_b_y < 0 && move == lat_y - 1` | `:166` `hop_f_y < 0 && move == 1 - lat_y` | — |
| $z$ | `:198` `hop_b_z < 0 && move == lat_z - 1` | `:226` `hop_f_z < 0 && move == 1 - lat_z` | — |
| $t$ | `:258` `hop_b_t < 0 && move == lat_t - 1` | `:286` `hop_f_t < 0 && move == 1 - lat_t` | `move_backward_t`（`:253`）/ `move_forward_t`（`:281`）额外带 `eo, parity`——时间方向是奇偶压缩的，绕回还依赖空间棋盘宇称 |

**后向时 U 与 ψ 同在 $n-\hat\mu$；前向时 U 在 $n$ 而 ψ 在 $n+\hat\mu$。**

这段不对称来自 dslash 的常规写法：前向项用 $U_\mu(n)$，后向项用 $U_\mu^\dagger(n-\hat\mu)$。
两个取负条件描述的都是**被读取的那个邻居索引是否绕回**，而不是 link 的索引。
写代码或写文档时若把两者当成同一个索引，会在分域边界上取错符号。

### 4.4 源码

符号读取（`cpp/cuda/qcu/src/wilson_dslash.cu:42-49`，4 个方向 × 后向/前向两路）：

```cpp
const int hop_b_x = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_BACK_] : 1;
const int hop_f_x = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_FORWARD_] : 1;
// ... y, z, t 同理（:44-49）
```

后向分支（`wilson_dslash.cu:71-81`）：

```cpp
move_backward(move, x, lat_x);                                          // move = (x-1+L) % L
tmp_U   = (origin_U + move * lat_y * lat_z * lat_t
           + (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);              // U 在 n-mu
tmp_src = (origin_src + move * lat_y * lat_z * lat_t);                  // psi 在 n-mu
if (hop_b_x < 0 && move == lat_x - 1) {
  negate_vals(src, _LAT_SC_);                                          // 对 psi 取负，U 不动
}
```

前向分支（`wilson_dslash.cu:99-109`）：

```cpp
move_forward(move, x, lat_x);                                          // move = (x+1) - L 若绕回
tmp_U   = (origin_U + (_X_ + (parity) * _LAT_CCD_) * lat_xyzt);         // U 在 n（无 move！）
tmp_src = (origin_src + move * lat_y * lat_z * lat_t);                  // psi 在 n+mu
if (hop_f_x < 0 && move == 1 - lat_x) {
  negate_vals(src, _LAT_SC_);                                          // 对 psi 取负，U 不动
}
```

`HopPhase` 是**编译期模板参数**，签名见 `cpp/cuda/qcu/include/wilson_dslash.h:6`：

```cpp
template <typename T, bool ApplyClover, bool HopPhase = false>
__global__ void wilson_dslash(void *device_U, void *device_src, ...);
```

第二个模板实参是 **Clover 耦合开关**，不是奇偶（宇称由调用方传入的偏移处理，
不是模板参数）。`HopPhase` 带默认值 `false`，周期路径（`HopPhase = false`）
不承担任何运行时分支开销，且符号表达式退化为 `? 1 : 1`，编译期即消去。

四个 `_recv` 内核用的是同一套模板参数形态（`wilson_dslash.h:17 / 25 / 33 / 41`，
依次是 x / y / z / t），但它们只有 `template <typename T, bool HopPhase = false>`
**两个**参数——跨界 hop 从不施加 Clover 项，所以没有 `ApplyClover`。
`_send` 与 `_inside`（`wilson_dslash.h:10-16 / 21-24 / 29-32 / 37-40`）则只有一个
`typename T`。

### 4.5 一句话总结

物理上边界条件乘在 **link** 上；内核利用 $\pm 1$ 把它搬到**邻居旋量**上，
**规范场数据从不被修改**，且前向/后向读取的 U 与 ψ 索引位置并不相同。

---

## 5. 存储布局与 ABI 约束

8 个符号 = 4 个方向 × {后向, 前向}。

| 项 | 值 |
|---|---|
| 位置 | `params[58 + 2*dim + {_HOP_BACK_=0, _HOP_FORWARD_=1}]` |
| 值域 | $\{-1, +1\}$ |
| `_HOP_SIGN_BASE_` | `58` |
| `_HOP_SIGN_COUNT_` | `8` |
| `_HOP_PARAMS_SIZE_` | `66` |

宏定义在 `cpp/cuda/qcu/include/define.h:159-163`（`_HOP_PARAMS_SIZE_` 写作
`(_PARAMS_SIZE_ + _HOP_SIGN_COUNT_)`，`_PARAMS_SIZE_ = 58` 见 `:144`）。

**公开的 `params[58]` ABI 不变**——8 个槽追加在既有 58 槽之后。
这是刻意的设计约束：`pyqcu/cuda/define.py` 与
`cpp/cuda/qcu/include/define.h` 的既有约定不能被破坏。

---

## 6. 周期路径的等价性判据

$$
\text{trivial} \;\Longleftrightarrow\; \forall \mu,\ \forall\, \text{dir} \in \{\text{back}, \text{fwd}\}:\ s_\mu^{\text{dir}} = +1
$$

### 源码

`cpp/cuda/qcu/include/boundary_phase.h:151` `hop_signs_trivial()`：

```cpp
inline bool hop_signs_trivial(const int params[_HOP_PARAMS_SIZE_]) {
  for (int i = 0; i < _HOP_SIGN_COUNT_; ++i) {
    if (params[_HOP_SIGN_BASE_ + i] < 0) {   // ← 只看 "< 0"，不比较 "!= +1"
      return false;
    }
  }
  return true;
}
```

> **隐含假设（必须满足）**：判据是 `params[...] < 0`，**不是** `!= +1`
> （`boundary_phase.h:151-158`）。因此任何**非负**值（`0`、`+1`、`2`…）都会被
> 当成周期。当前它成立只因为三个写入口自己保证了值域：
>
> | 写入口 | 位置 | 保证的值域 |
> |---|---|---|
> | `normalise_boundary_phase()` | `boundary_phase.h:50-59` | 只接受 `0/±1`，其余抛 `std::runtime_error` |
> | `fill_params_hop_signs()` | `:115-137` | 写入 `phase[dim] < 0 ? -1 : 1`（`:131`），恒为 `±1` |
>
> `set_periodic_hop_signs()` 已于 2026-12-04 删除（零调用点的死代码，D5）；MG
> 本地窗口现在由 `hop_signs_trivial()` 守卫拒绝非周期 params（D3）。
>
> 其中 `normalise_boundary_phase()` 是上游闸门：它把 `0` 归一成 `+1`，把
> `±1` 原样放过；`fill_params_hop_signs()` 只在归一化后的 `phase[]` 上取符号，
> 所以 `params[58..65]` 的实际值域被夹在 $\{-1,+1\}$ 内，`< 0` 与 `!= +1`
> 在这三个入口同时成立的前提下等价。
>
> 任何**新增**的 `params[58..65]` 写入通道——尤其是跨进程/跨 ABI 直接复制裸
> buffer 的路径——都必须经由这三者之一，否则 `hop_signs_trivial()` 会静默地把
> 非法值当作周期，而错误符号在残差里是看不见的。换言之：`< 0` 这个写法把
> 「值域正确性」的全部责任推给了写入侧，读取侧不做任何自我防御。

成立时走模板实参 `HopPhase = false`：

```cpp
if (qcu::hop_signs_trivial(set_ptr->host_params)) {
  wilson_dslash<T, false, false><<<...>>>(...);   // 与加相位前的代码逐位相同
} else {
  wilson_dslash<T, false, true><<<...>>>(...);    // 读 params[58..65]
}
```

分派点在 `cpp/cuda/qcu/include/lattice_wilson_dslash.h:389`
——`if (qcu::hop_signs_trivial(set_ptr->host_params))` 正好落在这一行，
两个实例分别在第 `390` 行（`HopPhase = false`）与第 `394` 行（`HopPhase = true`）。
它位于 `run()` 的单 rank 快路径（`:383` 的 `if (single_rank)`）内；
多 rank 走 `_send` / `_inside` / `_recv` 三段拆分，相位由第 7 节所述
`launch_wilson_recv<T>(phase, ...)` 承担。

> 注意 **fused Wilson-Clover 路径不做相位分派**：
> `run_eo_clover` / `run_oe_clover` / `run_eo_dag_clover` / `run_oe_dag_clover`
> 直接写死 `wilson_dslash<T, true, false>`（`:784 / 794 / 804 / 814`），
> 即 `HopPhase = false`。这些入口本身已由 `require_single_rank_clover()`
> （`:775-780`）限制为单 rank；若将来要在 Clover 算符上支持反周期边界，
> 需要在这四处补上同样的 `hop_signs_trivial()` 分派。

**硬约束**：`HopPhase = false` 的实例必须与引入相位之前的代码逐位相同。
任何回归都必须在这里暴露。

---

## 7. 各后端的接线状态

| 后端 | 相位入口 | 状态 |
|---|---|---|
| **Torch** | `t_boundary=` / `boundary_phase=` | ✅ 完整（`pyqcu/torch/dslash/_wilson.py:10` `normalize_boundary_phase`，5 项判据） |
| **KUPL** | 环境变量 `KUPL_BOUNDARY_PHASE="p_x,p_y,p_z,p_t"` | ✅ 完整（`cpp/kupl/qcu/src/lattice_geometry.cpp:52`）；`set_ptrs[81..84]` 通道**代码已实现但 INACTIVE**（见下） |
| **CUDA / DCU** | `params[58..65]` | ✅ 完整：单 rank 快路径与多 rank `_recv` 都按 `hop_signs_trivial()` 分派 |

### CUDA 多 rank 已接通

多 rank 不再有硬编码 `false` 的内核。所有跨界 `_recv` 启动都经由
`launch_wilson_recv<T>(phase, dim, ...)`（`cpp/cuda/qcu/include/wilson_dslash.h:73`，
内部用 `_QCU_LAUNCH_RECV_` 宏在 `wilson_dslash_<dim>_recv<T, true/false>` 之间选择）。
`phase` 在唯一的 `run_mpi` 入口算一次
（`lattice_wilson_dslash.h:18`）：`phase = !qcu::hop_signs_trivial(set_ptr->host_params)`。
`run_mpi_non_block` 与它逐行重复，已于 2026-12-04 删除（D10）；单 rank 快路径保留在
`run_mpi` 内（`grid == 1` 且 `!force_mpi` 时走 "no comm" 分支）。

`lattice_wilson_dslash.h` 内共 **8 个** `launch_wilson_recv` 调用点，`phase` 一律作为
第一个实参（下表行号是 `qcu::launch_wilson_recv<T>(` 所在行）：

| 路径组（`run_mpi` 内） | 行号（x / y / z / t） |
|---|---|
| 单 rank 快路径 "no comm" | `195 / 229 / 263 / 297` |
| MPI 收端（`edge recv part`） | `378 / 385 / 392 / 399` |

`_send` 与 `_inside` 不需要相位，这是有意的：`_send` 只是把已应用 gamma 结构的
旋量拷进 halo buffer，`_inside` 整段跳过跨界 hop，故边界 hop 的 link 乘法只发生在
`_recv`（见 `lattice_wilson_dslash.h:25-29` 的注释）。

### `set_ptrs[81..84]` 通道：代码已实现，但当前 INACTIVE

`read_boundary_phase()`（`cpp/kupl/qcu/src/lattice_geometry.cpp:36-78`）**确实实现了**
三档优先级（源码注释 `:32-35` 与实现一致）：

| 优先级 | 来源 | 判定 | 代码 |
|---|---|---|---|
| 1（最高） | `set_ptrs[81..84]` | 表非空**且四槽中任一非零**（`any_set_ptr`） | `:39-51` |
| 2 | `KUPL_BOUNDARY_PHASE` 环境变量 | 上一档未命中且变量非空 | `:52-77` |
| 3 | 全周期 | 以上皆未命中 | `:45` 的初值 `{1,1,1,1}` |

槽位常量 `kSetPtrsBoundaryPhaseBase = 81`，见
`cpp/kupl/qcu/include/kupl/lattice_geometry.h:248`。

**但它当前是死代码**，原因只剩一处：唯一的调用点不传表。
`cpp/kupl/qcu/src/backend.cpp:34` 写的是

```cpp
geometry_ = make_geometry(params);
```

而 `make_geometry` 的第二参数 `const long long *set_ptrs` 默认为 `nullptr`
（`lattice_geometry.h:244-245`），于是 `:39` 的 `if (set_ptrs != nullptr)` 从不进入，
`any_set_ptr` 恒为 `false`，`phase` 直接退化到环境变量路径。
`lattice_geometry.h:240-242` 的注释也承认「`applyInitQcu` 尚未把表传进 `LatticeSet`」。

次要约束：`81..84` 落在 MG 的 set_ptrs 区间内（`kSetPtrsCoarseBase = 30`、
`kSetPtrsStrictCoarseBase = 60`、`kSetPtrsStrictHierarchy = 80`、
`kSetPtrsLegacyLayout = 99`，见 `cpp/kupl/qcu/include/kupl/define.h:61-69`），
启用前需要先确认它与粗层表布局不冲突。

因此**当前可用的相位入口**只有：KUPL 的环境变量，
与 CUDA/DCU 的 `params[58..65]`。`set_ptrs` 通道要变成权威入口，
还差把 `set_ptrs` 从 `applyInitQcu` 一路传到 `make_geometry`。
在那之前，任何「KUPL 走 set_ptrs」的说法都不成立——代码路径存在但不可达。

### 测试端口的入口（`pyqcu.test`，2026-12-04）

正式端口**不新增 `--boundary-phase` CLI 选项**：公开 `params[58]` 没有空闲槽
（hop sign 在 58..65 的内部扩展），而相位与 `KUPL_OMP_THREADS` 一样是库级环境
配置。`cuda/dslash/wilson` 与 `kupl/dslash/wilson` 的 runner 用
`pyqcu.test.common.boundary_phase_from_env()` 读取进程环境（CUDA 变量
`QCU_BOUNDARY_PHASE`，KUPL 变量 `KUPL_BOUNDARY_PHASE`），把同一四分量传给
torch 参考，并在 `_common_observations` 记录 `boundary_phase`。四档实测
（周期 / `1,1,1,-1`，CUDA 与 KUPL）见 `skills/pyqcu-testing/SKILL.md`
「2026-12-04 边界相位进入正式端口」。

---

## 8. 与 Laplacian 的区别

3D Laplacian 的原生 kernel：**CUDA 仍是纯周期的**（`move_forward` /
`move_backward` 只做取模）；**KUPL 自 2026-12-08 起读取与 dslash 相同的
四方向相位（G22）**：

- 本地 wrap 在 global last/first 站点乘 `phase_sign(dim)`；
- 多 rank 的 deferred halo 只有拥有全局边界的 rank 乘符号，其余 rank 的
  跨 rank 邻居因子为 1；
- 相位来源与 dslash 相同：`set_ptrs[100]` 优先、`KUPL_BOUNDARY_PHASE` 回退。

`pyqcu/torch/tools/_laplacian.py` 的 `boundary_phase` 参考与 KUPL 现在**逐位
一致**（`pyqcu/testing/python/test_kupl_laplacian_phase.py`：周期、x/y/z
反周期、全反周期 5 组，max relative error 0.0）；CUDA 仍不接受非周期相位。

---

## 9. 实现要点小结

1. 相位只作用于**全局边界**，不作用于 MPI 内部 halo。
2. 符号值域是 $\{-1,+1\}$，所以实现为「取负」而非复数乘法。
3. `HopPhase` 是编译期模板参数，周期路径零运行时开销。
4. 8 个槽追加在 `params[58]` 之后，公开 ABI 不变。
5. `hop_signs_trivial()` 为真时必须与引入相位前逐位相同——这是回归的判定标准。
6. `hop_signs_trivial()` 用 `< 0` 判断，靠写入口保证值域；新增写入通道必须复用
   `normalise_boundary_phase()` 或 `fill_params_hop_signs()`。KUPL 的
   `boundary_phase_trivial()` 用 `!= 1`，在 `make_geometry()` 归一化后的 ±1 值域上
   与 `< 0` 完全等价（D6）。
7. CUDA 多 rank 已全程接通：16 个跨界 `_recv` 调用点统一走
   `launch_wilson_recv<T>(phase, ...)`，`_send` / `_inside` 不需要相位。
8. **例外**：fused Wilson-Clover 的四个入口（`:784 / 794 / 804 / 814`）仍写死
   `HopPhase = false`，只在单 rank 下可用；它们不支持非周期边界。
9. `set_ptrs[81..84]` 在 KUPL 侧代码已实现但**不可达**（`backend.cpp:34` 不传表），
   实际可用的 KUPL 入口仍只有 `KUPL_BOUNDARY_PHASE` 环境变量。
