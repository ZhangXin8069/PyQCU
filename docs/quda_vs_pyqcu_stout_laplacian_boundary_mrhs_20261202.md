# QUDA 与 PyQCU 对照分析：stout / Laplacian-eigenvector / 边界周期性 / MRHS

分析对象：上游 QUDA（`/work/home/ac9rhm6bgh/quda`，commit `af7e15080`）与本地 PyQCU。
全部结论附 `文件:行号`。状态分三级：**确证**（直接读到源码）/ **推断**（由源码推出）/
**未验证**（未运行验证）。

---

## 0. 结论速览

| # | 主题 | 结论 | 状态 |
|---|---|---|---|
| 1 | QUDA stout | 用 `exp(iQ)` 的 Cayley–Hamilton 闭式（`f0·I + f1·Q + f2·Q²`），parity 修正 `f0→f0*`、`f1→-f1*`、`f2→f2*` | 确证 |
| 2 | PyQCU stout | 算法与 QUDA 等价，但**NPU 分支 `f2` 符号写错**，已在本次修复 | 确证（已数值验证） |
| 3 | QUDA Laplacian | 规范协变、无对角常数、`nDim=4` 但 `dir=3` 退化为空间 3D；`dir=4` 全 4D | 确证 |
| 4 | PyQCU Laplacian | 3D、规范协变、`6I − Σ`；**无任何特征向量求解路径** | 确证（**12-02 时点；2026-12-04 更新：`pyqcu.torch.solver.laplacian_eigenpairs` 已存在并实测，见 `docs/laplacian_eigen.md`**） |
| 5 | QUDA 边界 | `QudaTboundary` 只有 {-1,+1} 两个值，**只作用于时间方向**；空间方向无原生反周期 | 确证 |
| 6 | PyQCU 边界 | **完全缺失**方向性边界相位；全部路径均为纯周期 | 确证（**12-02 时点；2026-12-04 更新：已实现，部分 PASS——CUDA t 方向多 rank 相位已接线并 2 rank 实测 PASS（2r vs 1r `5.24e-8–5.27e-8`），KUPL 四方向相位经环境变量实现；x/y/z、c128、4 rank 未测**） |
| 7 | QUDA MRHS | `invertMultiSrcQuda` → `cvector_ref` + 块 BLAS，是**真块 Krylov** | 确证 |
| 8 | PyQCU MRHS | `_bistabcg_batch` 是**批内独立**（对角内积、无共享子空间）；C++ 后端**无批量能力** | 确证 |

---

## 1. QUDA 的 stout smearing

### 1.1 数学形式（确证）

单步 stout 的核心在 `include/kernels/gauge_stout.cuh:56-77`：

```
Stap    = S_{mu,nu}(x)                                  // 长度 3 的 staple 和
Q       = (rho * Stap) * conj(U)                        // Omega = rho*S*U^dagger
makeHerm(Q)                                             // Q = i/2[Omega^dag - Omega - 1/3 Tr(...)]
exp_iQ  = exponentiate_iQ(Q)
U_out   = exp_iQ * U
```

决定性代码行：
- `include/kernels/gauge_stout.cuh:68` `Q = (arg.rho * Stap) * conj(U);`
- `include/kernels/gauge_stout.cuh:71` `makeHerm(Q);`
- `include/kernels/gauge_stout.cuh:74` `Link exp_iQ = exponentiate_iQ(Q);`
- `include/kernels/gauge_stout.cuh:75` `U = exp_iQ * U;`

`makeHerm` 的精确形式（`include/quda_matrix.h:680-694`）：
```
am = conj(m) - m                     // 反厄米部分
imag_trace = sum_i am(i,i).y
am(i,i).y -= imag_trace / N          // 去迹
m = (i/2) * am
```
即 `Q = i/2[(Omega^dag - Omega) - (1/3)Tr(Omega^dag - Omega)·I]`，与 PyQCU 的
`0.5j*(Q^dag - Q) - 1/3 Tr(Q)·I` 形式一致（迹项写法不同但等价：`Tr(am)` 的实部为 0，
只有虚部参与，两边都是"取反厄米部分再去掉虚迹"）。

### 1.2 `exponentiate_iQ`：Cayley–Hamilton 闭式（确证）

`include/quda_matrix.h:867-985`，实现论文 hep-lat/0311018 的 [eq 14][15][17][23][24][25][29-34]：

```
c0 = det(Q) = (1/3) Tr(Q^3)                          // [14]
c1 = (1/2) Tr(Q^2)                                   // [15]
c0_max = 2 * (c1/3)^(3/2)                            // [17]
if c0 < 0: c0 = |c0|; parity = 1                     // [34]
theta = acos(c0 / c0_max)                            // [25]
u = sqrt(c1/3) * cos(theta/3)                        // [23]
w = sqrt(c1)   * sin(theta/3)                        // [24]
f0,f1,f2 = h_j / (9u^2 - w^2)                        // [29]
if parity: f0.imag = -f0.imag
           f1.real = -f1.real
           f2.imag = -f2.imag                        // [34] fj(-c0,c1) = (-1)^j f*_j(c0,c1)
exp_iQ = f0*I + f1*Q + f2*Q^2                        // [19]
```

**关键点**：parity 变换是 `(-1)^j f*_j`，因此 j=0 与 j=2（偶）同号、j=1（奇）反号：

| 系数 | 变换 | 实部 | 虚部 |
|---|---|---|---|
| f0 | `f0.conj()` | 不变 | 取负 |
| f1 | `-f1.conj()` | 取负 | **不变**（取负两次抵消） |
| f2 | `f2.conj()` | 不变 | 取负 |

决定性行：`include/quda_matrix.h:955-959`：
```cpp
if (parity == 1) {
  f0.imag(-f0.imag());
  f1.real(-f1.real());
  f2.imag(-f2.imag());
}
```

### 1.3 staple 构造（确证）

`include/kernels/gauge_utils.cuh:24-78`，对每个 `mu != nu && mu != dir_ignore` 累加两个
三项式：

```
前向: U_mu(x) * U_nu(x+mu) * U^dag_mu(x+nu)          // :55
后向: U^dag_mu(x-mu) * U_nu(x-mu) * U_mu(x-mu+nu)    // :75
```
各向异性因子：`coeff = (mu == 3) ? anisotropy^2 : 1`（`:37`）。

### 1.4 多步与 halo（确证）

`lib/gauge_stout.cpp:12-28` 的 `STOUTStep`：
```cpp
copyExtendedGauge(in, out, QUDA_CUDA_FIELD_LOCATION);
in.exchangeExtendedGhost(in.R(), false);      // 每步重新交换
applyGaugeSTOUT<Float, recon>(out, in, ...);
out.exchangeExtendedGhost(out.R(), false);    // 出口再交换
```
多步循环在 `lib/interface_quda.cpp:5408-5420`，每步调用一次 `STOUTStep`，
**每步都重新做 ghost 交换**——与 PyQCU 的 BUGFIX 2026-07-28 语义一致。

`dir_ignore` 语义（`lib/gauge_stout.cpp:18`）：`if (dir_ignore < 0 || dir_ignore > 3) dir_ignore = 4;`
即 **4 = 不忽略任何方向（4D smearing）**，0/1/2/3 = 忽略该方向（3D smearing）。
默认值：`lib/interface_quda.cpp:5396-5399` 给 APE/STOUT 设 `dir_ignore = 3`（忽略时间，
即空间 smearing），与 `refer/sush` 中 `stout_smear(1, 0.125, 4)` 显式传 4（全 4D）不同。

### 1.5 QUDA 与 PyQCU stout 逐条对照

| 环节 | QUDA | PyQCU `_stout.py` | 等价性 |
|---|---|---|---|
| staple 求和 | `mu != nu && mu != dir_ignore` | `mu != nu`（无 `dir_ignore`） | **功能缺失**（PyQCU 无 3D 模式） |
| `Omega = rho*S*U^dag` | `:68` | `:104` `Q = einsum("ab...,cb...->ac...", rho*Q, U.conj())` | 等价 |
| 厄米化 + 去迹 | `makeHerm` | `0.5j*(Q^dag) - Q) - 1/3 Tr(Q)` | 等价 |
| c0/c1 | `:891-898` | `:117-118` | 等价 |
| `c1` 下限保护 | 无（依赖输入） | `clamp(c1, min=1e-15)` | PyQCU 更稳健 |
| `acos` 域保护 | 无显式 clamp | `clamp(ratio, -1+1e-15, 1-1e-15)` | PyQCU 更稳健 |
| `sinc_w` | `w<0.05` 用 4 阶 Taylor | 同（`|w|>0.05` 分支） | 等价 |
| `f_denom` 除零 | `1/(9u²-w²)` 无 epsilon | `+1e-15` | PyQCU 更稳健 |
| parity 修正 | `f0.imag=-`、`f1.real=-`、`f2.imag=-` | **标准分支正确；NPU 分支曾错** | 已修复（见 §2） |
| 更新式 | `U = exp_iQ * U` | `U = einsum(f0+f1+f2, U)` | 等价 |
| 多步 halo | 每步重交换 | 每步重交换（BUGFIX） | 等价 |

**核心差异只有两条**：PyQCU 缺 `dir_ignore`（不支持空间 3D stout），以及已修复的 NPU
parity 分支。

---

## 2. 本次修复的 PyQCU stout 缺陷（确证，已数值验证）

### 2.1 缺陷

`pyqcu/torch/smear/_stout.py:159-189`（修复前）的 NPU 分支把 `f2` 按 `f1` 处理：

```python
f2.real[parity] = -f2.real[parity]   # 错：f2 是偶次，应与 f0 同号
f2.imag[parity] =  f2.imag[parity]
```

而权威公式（QUDA `include/quda_matrix.h:955-959`）要求 `f2 -> f2.conj()`，即
只取负**虚部**。等价地 `(-1)^j f*_j` 中 j=2 为偶，与 f0 同号。

### 2.2 数值证据

对 1970 个 `c0 < 0` 的随机无迹厄米矩阵，与 `exp(iQ)` 的直接数值结果比对：

| 分支 | 错误样本数 | 最大误差 |
|---|---|---|
| 标准分支（`f0.conj()`, `-f1.conj()`, `f2.conj()`） | **0 / 1970** | 3.34e-15 |
| NPU 分支（修复前） | **1970 / 1970** | **5.26e+00** |

错误率 100%，误差量级 O(1)——不是舍入问题，是公式错误。

### 2.3 触发频率

用真实 staple 在 `[2,2,2,2]` 随机 SU(3) 场上统计 `c0 < 0` 的比例：

| rho | c0<0 比例 | \|c0\| 中位 |
|---|---|---|
| 0.045 | 50.68% | 7.93e-05 |
| 0.12 | 50.68% | 1.50e-03 |
| 0.125 | 50.68% | 1.70e-03 |
| 0.15 | 50.68% | 2.94e-03 |
| 0.20 | 50.68% | 6.96e-03 |

**约一半的场点会走该分支**（比例接近 50% 是因为 `c0 = Tr(Q³)/3` 对随机矩阵的符号近似对称）。
因此任何 NPU 上的 stout smearing 都会在约 50% 的 link 上产生错误结果。

### 2.4 修复与验证

修复（`pyqcu/torch/smear/_stout.py:159-172`）：
```python
f0.imag[parity] = -f0.imag[parity]
f1.real[parity] = -f1.real[parity]
f2.imag[parity] = -f2.imag[parity]
```

验证结果（`data/tmp/quda-pyqcu/verify_fix.py`，rho ∈ {0.12, 0.125, 0.2} × nstep ∈ {1,2}）：

| rho | nstep | max\|NPU−标准\| | 幺正偏差 |
|---|---|---|---|
| 0.12 | 1 | **0.000e+00** | 4.77e-07 |
| 0.12 | 2 | **0.000e+00** | 7.15e-07 |
| 0.125 | 1 | **0.000e+00** | 3.58e-07 |
| 0.125 | 2 | **0.000e+00** | 5.96e-07 |
| 0.2 | 1 | **0.000e+00** | 4.77e-07 |
| 0.2 | 2 | **0.000e+00** | 7.15e-07 |

两分支现在**逐位相同**，幺正偏差在 fp32 舍入水平。

**门禁**：该缺陷能逃过现有测试的原因是 `pyqcu/testing/npu/conftest.py:13` 虽然设了
`_stout.force_use_npu = True`，但 `conftest.py:34-44` 只调 `test_solver(...)`，
**从未调用 stout**。建议补一条 NPU 路径的 stout 等价性断言（见 §9）。

---

## 3. QUDA 的 Laplacian

### 3.1 维度与模式（确证）

- `lib/laplace.hpp:150` `constexpr int nDim = 4;` —— 模板固定 4D。
- `include/kernels/laplace.cuh:84-85` 遍历 `d < Arg::nDim`，跳过 `d == dir`。
- `include/kernels/laplace.cuh:167-169`：`case 3` → 空间 3D（omit t）；`default`（4）→ 全 4D。
- 注释原文 `include/kernels/laplace.cuh:163-165`：
  `// case 4 is an operator in all x,y,z,t dimensions` / `// case 3 is a spatial operator only`
- flops 区分：`lib/laplace.hpp:54` `int num_dir = (arg.dir == 4 ? 2*4 : 2*3);`

`dir` 的合法值只有 **3 和 4**（`include/kernels/laplace.cuh:59`），
尽管 `include/quda.h:142` 的注释写成 "x,y,z,t -> 0,1,2,3 (-1 is full 4D)"——**文档与实现不一致**。

### 3.2 规范协变与符号（确证）

`lib/laplace.cpp:13` 的官方注释：
```
out(x) = M*in = -a * sum_{mu != dir} [ U_{-mu}(x) in(x+mu) + U^dag_mu(x-mu) in(x-mu) ] + b*in(x)
```
kernel 只做邻接累加，**没有任何 2d/6/4 对角常数**：
- 前向 `include/kernels/laplace.cuh:100-103` `U = arg.U(d, coord.x_cb, parity); out += U * in;`
- 后向 `include/kernels/laplace.cuh:124-127` `U = arg.U(d, gauge_idx, 1-parity); out += conj(U) * in;`
- 对角项由调用方以 `a`, `b` 传入（`include/kernels/laplace.cuh:173-176` `out = a*out + b*x`）。

默认 Dirac 归一化：`lib/gauge_laplace.cpp:52` `DslashXpay(out, in, QUDA_INVALID_PARITY, in, -kappa)`
→ `M = 1 - kappa * Σ_mu(...)`。

Wuppertal 的 `6*alpha` 出现在 **host 侧标量**：`lib/interface_quda.cpp:5226-5227`
```cpp
double a = alpha / (1. + 6. * alpha);
double b = 1. / (1. + 6. * alpha);
```
即对角 6 被吸收进 `a`/`b`，kernel 里仍然没有 6。

### 3.3 奇偶（确证）

`include/kernels/laplace.cuh:81` `const int their_spinor_parity = (arg.nParity == 2) ? 1 - parity : 0;`
—— 单奇偶场时邻居必须取互补 parity；整场时固定 0。支持 nParity=1 与 2 两种。

### 3.4 边界条件（确证）

kernel 不接收 `tBoundary`，但 **reconstruct=12/13 时它会隐式进入 U**：
- `include/gauge_field_order.h:1188` `const real tBoundary;`
- `include/gauge_field_order.h:1222` `const real u0 = dir < 3 ? anisotropy : timeBoundary<...>(idx, X, R, tBoundary, 1.0, ...);`
- `include/gauge_field_order.h:1231` `out[6] = u0 * conj(out[6]);`

即 **空间方向乘 anisotropy，时间方向乘 t_boundary**。reconstruct=18（无重构）时
`Unpack` 不做任何缩放，**不受 t_boundary 影响**（`include/gauge_field_order.h:1100-1108`）。

---

## 4. PyQCU 的 Laplacian

### 4.1 定义（确证）

**3D、规范协变、`6I − Σ`，T 被强制为 1。**

- `cpp/cuda/qcu/src/laplacian.cu:16` `int lat_t = params[_LAT_T_]; // in laplacian, lat_t = 1`
- `cpp/cuda/qcu/src/laplacian.cu:711-719` `dest[i] = src[i] * 6.0 - dest[i];`
- `cpp/kupl/qcu/src/lattice_laplacian.cpp:11-14` `laplacian_site(x,y,z) = site_linear(x,y,z,0)`
- `cpp/kupl/qcu/src/lattice_laplacian.cpp:158` `result[color] = Real(6) * source[...]`
- `cpp/kupl/qcu/src/lattice_laplacian.cpp:160` `for (int dim = 0; dim < 3; ++dim)`
- 前向 link `:172`，后向 `conj(...)` `:193-194` —— 规范协变且厄米

场布局是 `[3, Lx, Ly, Lz]`（色向量，**无 spin**），与 fermion 的奇偶布局不同：
`pyqcu/testing/qcu/single_qcu_laplacian.py:23-26, 31-38`。

### 4.2 与 QUDA 的符号差异（确证）

| | QUDA | PyQCU |
|---|---|---|
| 形式 | `a * Σ_{mu!=dir}(U·shift + U†·shift) + b*x` | `6*x - Σ_{mu<3}(shift)` |
| 对角 | 无（由 a,b 吸收） | 硬编码 6 |
| 符号 | `a = -kappa`（默认）→ `1 - kappa*Σ` | `6 - Σ`（等价于 `a=-1, b=6`） |

即 **PyQCU 的 Laplacian 等价于 QUDA 的 `dir=3, a=-1, b=6`**。这一点此前没有文档记录，
是本次新增的知识点。

### 4.3 Python 入口（确证）

| 层 | 位置 |
|---|---|
| Cython | `pyqcu/cuda/qcu/qcu.pyx:197-205` `def applyLaplacianQcu(out, in, gauge, set_ptrs, params)` |
| pxd 声明 | `pyqcu/cuda/qcu/qcu_api.pxd:12`、`qcu.pxd:12`（两处重复） |
| KUPL ctypes | `pyqcu/kupl/qcu.py:332-337`，签名表 `:92` |
| C API（推） | `applyLaplacianQcu(long long ×5)` |
| plan | `pyqcu/cuda/define.py:43` `_SET_PLAN_N_2_ = -2` |

入参 5 个裸指针：`out, in, gauge, set_ptrs, params`；**没有 argv**，MPI 走内部 `MPI_COMM_WORLD`。

### 4.4 特征向量：12-02 时点完全缺失（2026-12-04 已补齐）

> **2026-12-04 更新**：`pyqcu.torch.solver.laplacian_eigenpairs` 已存在并实测；
> 下面保留 12-02 的检索证据，作为“当时没有该路径”的历史记录，不再是当前状态。

全库 `eigen` 命中逐条判定后，**唯一与本征求解相关的是 `pyqcu/torch/solver/_lanczos.py`**，
且它从未接到 Laplacian 上：

| 命中 | 判定 |
|---|---|
| `pyqcu/torch/solver/_lanczos.py:15` docstring 提到 "Laplacian" | 仅注释，无代码、无测试 |
| `pyqcu/test/torch_matrix.py:1957` "constant field is an exact eigenvector" | smear 测试，非 Laplacian |
| `pyqcu/test/torch_qcu.py:1482` `(1-6σ)+6σ=1` | Wuppertal 不变量，非 Laplacian |
| `pyqcu/testing/quda/test_pion_c2.py:59,537` `eigensolver=precision` | QUDA **精度枚举**，非本征求解 |

`grep -rn "laplacian" pyqcu/torch/` 只命中 `_lanczos.py:15` 的 docstring。

### 4.5 `tr_lanczos` 复用于 Laplacian 的四个缺口（确证）

1. **零模使相对判据退化（实测比预想温和，但仍需注意）**
   `pyqcu/torch/solver/_lanczos.py:82` `if all(r < tol * max(abs(theta[i]), 1e-30) ...)`，
   `:90` 真残差校验 `rv <= 100.0*tol*max(abs(lam), 1e-30)`。
   周期边界下 Laplacian 的 `λ_min = 0` **精确为零**（常数色向量），
   阈值形式上退化为 `tol*1e-30 ≈ 1e-38`。

   **实测校正（2026-12-02，`L=6`、`ncv=24`、`k=3`、`tol=1e-6`、`max_iter=300`）**：
   tr_lanczos 实际**能收敛**并返回
   `λ = [-1.512e-06, -1.387e-06, -8.230e-07]`（相对误差约 2.5e-7），
   并没有跑满 max_iter。原因是 Ritz 值虽接近 0 但不精确为 0，
   且 `-1e-30` 的下限只在 `λ` 恰好为 0 时才生效；实践上三角化误差使 `|θ|` 保持在
   `~1e-7` 量级，阈值 `tol*1e-7 = 1e-13` 仍可达。

   → 结论修正：**零模不是硬阻塞**，但得到的 `λ` 会带 `O(eps)` 量级的符号噪声
   （本例三个值全为负，物理上应 ≥ 0）。若需要干净的零模信号，
   仍建议传绝对容差或改用 `A + σI` 移位。这一点需在调用侧按精度要求决定。

2. **无 matvec 适配器 —— 已补齐（2026-12-02）**
   新增 `pyqcu/torch/tools/_laplacian.py`，提供 `laplacian_matvec(x, backend=...)`
   与 `laplacian_reference_matvec(...)`。它把 `plan=-2`、`params[_LAT_T_]=1`、
   `params[_LAT_XYZT_]=x*y*z`、`gauge` 形状 `(3,3,3,x,y,z)`、场形状 `(3,x,y,z)`
   这些约定收敛到一个 callable，并支持 `reference`/`cuda`/`kupl` 三种后端。

   实测（`data/tmp/quda-pyqcu/test_laplacian_adapter.py`，L=6）：
   | 检验 | 结果 |
   |---|---|
   | 与库内 `laplace_ref` 一致 | rel=1.03e-07（fp32 精度，减法顺序不同） |
   | 常数色向量＝精确零模 | norm=0.000e+00 |
   | 厄米性 | 3.41e-05 |
   | 空间反周期生效 | max\|diff\|=6.15e+00 |
   | 反周期下常数向量非零模 | norm=1.70e+01 |
   | t 相位不影响 3D 算符 | max\|diff\|=0 |

   端到端（`test_lap_eig.py`）：反周期 x 方向的最低本征值实测
   **2.679460e-01**，与解析 `6-2cos(π/L)-4 = 2.679492e-01` 吻合到 5 位有效数字。
   该判据可作为"边界相位是否正确"的黄金检验。

3. **精度不匹配**
   `_lanczos.py:48-50` 的 `_ritz()` 用 float64 `eigh`，但 `H` 的元素来自
   `:43 _torch.vdot(...).real` 与 `:60 _torch.matmul(...)`——dtype 是场 dtype（c64），
   有效位数约 1e-7。`tol` 设到 1e-8 以下没有意义。

4. **device 混用**
   `:5` 用 `pyqcu.cann as _torch` 做复数/ NPU 兼容，但 `:48 torch.tensor`、`:49 torch.linalg.eigh`、
   `:104 torch.stack` 用**裸 torch**。NPU 路径上 `:104` 会把 device 上的张量直接 stack，
   与 `:42` 的 `_torch` 语义不一致。

---

## 5. QUDA 的边界周期性

### 5.1 枚举值与作用范围（确证）

`include/enum_quda.h:54-58`：
```c
typedef enum QudaTboundary_s {
  QUDA_ANTI_PERIODIC_T = -1,
  QUDA_PERIODIC_T = 1,
  QUDA_INVALID_T_BOUNDARY = QUDA_INVALID_ENUM
} QudaTboundary;
```

**只有两个有效值，且只描述时间方向。** 名字里的 `T` 不是泛指，是 temporal。

### 5.2 相位施加位置（确证）

`include/gauge_field_order.h:1129-1155` 的 `timeBoundary()`，关键分支：
```cpp
const bool isFirstTimeSlice = ...
const bool isLastTimeSlice = ...
// shifted=false 时（第 1143-1144 行）：
} else if (!shifted && idx >= lastTimeSliceBound) {
    return isLastTimeSlice ? tBoundary : scale;
}
```
即 **相位乘在最后一个时间片的那条时间 link 上**（`shifted=false`），
`scale` 为 1（空间）或 `anisotropy`（时间）。

调用点：`include/gauge_field_order.h:1222` 与 `:1391-1401`（后者是 complex 版本，
把 tBoundary 存成复数以便存逆值）。

**宿主层**：`include/gauge_field.h:58` `QudaTboundary t_boundary`，
`:370` `QudaTboundary TBoundary() const { return t_boundary; }`。

### 5.3 空间方向反周期：不支持（确证）

QUDA 没有 `boundary_phase[4]` 之类的四方向接口。唯一带四方向相位的是 **MILC 接口**
（`include/quda_milc_interface.h:44` `double boundary_phase[4];`），它是 MILC 自己的
调用约定，进入 QUDA 后仍只映射到时间方向。

**因此 `[1,1,1,-1]` 这套表示法不是 QUDA 原生的。** 它来自：
- MILC 的 `boundary_phase[4]` 惯例（`include/quda_milc_interface.h:44`），或
- PyQUDA / EasyDistillation 的 `LatticeInfo(t_boundary=...)` 封装
  （`refer/sush/perambulator...py:129` 用 `t_boundary=-1`）。

`refer/sush/README.md:30` 的 `t_boundary=-1` 与 `[1,1,1,-1]` 是**同一件事的两种写法**：
前者是 QUDA/PyQUDA 的单值接口，后者是 MILC 的四方向数组。**物理上只作用于时间方向，
空间三个分量必须恒为 +1**，否则 QUDA 不接受。

### 5.4 多 rank 情形（确证）

相位只施加在**全局**时间边界（`isFirstTimeSlice`/`isLastTimeSlice` 由全局坐标判定），
rank 内部的时间方向 halo 交换是纯周期的（`include/communicator_quda.h:141` 的注释
描述的是"跨全局边界才用 shifted 相位"）。

---

## 6. PyQCU 的边界周期性：12-02 时点完全缺失（2026-12-04 已实现，部分 PASS）

> **2026-12-04 更新**：CUDA 的 t 方向多 rank 边界相位已接线并 2 rank 实测 PASS
> （2r vs 1r `5.24e-8–5.27e-8`）；KUPL 四方向相位已实现（`KUPL_BOUNDARY_PHASE`
> 环境变量入口）。x/y/z、c128、4 rank 仍未测。下面的 12-02 检索结果保留为历史证据。

### 6.1 证据（确证）

| 检索 | 结果 |
|---|---|
| `grep -rn "boundary_phase"` | **0 命中** |
| `grep -rn "ANTI_PERIODIC"` | **0 命中** |
| `grep -rn "antiperiodic\|anti_periodic"` 非测试源码 | **0 命中** |
| params 相位槽 | 无（58 槽全占满，见 §6.2） |

带 "anti_periodic" 的只有**测试/对比脚本**，且语义都是"PyQCU 没有这个功能"：
- `pyqcu/testing/pyquda/run_pyquda.py:29`
  `# LatticeInfo 默认 t_boundary=+1，与 PyQCU 的周期 T 边界一致。`
- `pyqcu/testing/quda/test_pion_c2.py:62`
  `* QCU C++ 后端时间方向为周期边界，故 QUDA 默认 t_boundary=+1；`
- `pyqcu/testing/quda/benchmark_quda_lime_mpi.py:1144`、`simple/quda_bistabcg.py:200`
  显式传 `anti_periodic_t=False`

### 6.2 默认纯周期（确证）

四条独立证据链：

1. **CUDA 侧卷绕宏无相位**（`cpp/cuda/qcu/include/define.h:317-323`）：
   ```c
   #define move_backward_t(move, t, lat_t, eo, parity)  { move = (-1 + (t == 0) * lat_t) * (eo == parity); }
   #define move_forward_t(move, t, lat_t, eo, parity)   { move = (1 - (t == lat_t - 1) * lat_t) * (eo != parity); }
   ```
   纯取模回绕，**不乘 -1**。`cpp/cuda/qcu/src/wilson_dslash.cu:1339` 的
   `add_dest_t(..., (move == lat_t - 1))` 只切目标奇偶。

2. **KUPL halo 用 `(coord ± 1 + grid) % grid`**（`cpp/kupl/qcu/src/lattice_geometry.cpp:98-107`），
   周期环面，无方向符号。

3. **torch roll 是纯周期**：`pyqcu/torch/tools/_mpi_roll.py:1` 模块 docstring 即
   "Distributed, **periodic** roll"；`pyqcu/cann/__init__.py:102` 回落到 `torch.roll`。

4. **smear 更不涉及**：Wuppertal 只做空间 3 方向（`pyqcu/torch/smear/_wuppertal.py:70-73`
   `wards=[-4,-3,-2]`，注释明确"仅空间…时间切片保持局域"）；stout 用裸 `_torch.roll`。

### 6.3 ABI 约束（确证）

| 数组 | 尺寸 | 最后占用槽 | 空闲 |
|---|---|---|---|
| `params` (int32) | 58 | 57 (`_MG_USE_INIT_GUESS_`) | **0** |
| `argv` (float) | 8 | 7 (`_CSW_`) | **0** |
| `set_ptrs` (int64) | 100 | 宏区 30–46 / 60–79 / 80 / 99 | **0（原判断有误，见下）** |

决定性证据：
- `cpp/cuda/qcu/include/define.h:144` `_PARAMS_SIZE_ 58`；`:153` `_ARGV_SIZE_ 8`
- `cpp/kupl/qcu/include/kupl/define.h:8-10` `kParamsSize 58 / kArgvSize 8 / kSetPtrsSize 100`
- `cpp/kupl/qcu/src/backend.cpp:36-37` **写死拷贝 58 个 int + 8 个 float**
- `cpp/kupl/qcu/src/lattice_solver.cpp:84-85` 注释已记过这件事：
  *"the flat params ABI has no free word: kParamsSize is 58 … backend.cpp:36,69 copy exactly 58 entries"*
- **`set_ptrs` 无空闲整数区（2026-12-02 巡查纠正了本文早期结论）**：
  早期用"字面量下标 grep"得出结论 `81–98` 未被认领，**这是错的**。
  `cpp/kupl/qcu/src/lattice_clover_multigrid.cpp:1810` 的层数上限是
  `1 + (kSetPtrsSize - kSetPtrsCoarseBase)/4` = `1 + (100-30)/4` = **18 层**，
  每层按 `kSetPtrsCoarseBase + 4*(level-1)`（`:334`、`:1814`）写 quartet，
  最后落在 `30 + 4*17 = 98`。也就是说 **`30..98` 每一格都可能被 MG 粗层占用**，
  只是下标运行时算出、字面量 grep 看不到。
  Strict 侧另有 `60..79`（stride 4）与 `80`（hierarchy）已硬占。

  因此在 `set_ptrs` 里找"安全槽"这条路不成立；要给边界相位一个通道，
  必须先收紧 MG 层数上限或在 `params/argv` 之外另立通道，并用 `static_assert` 锁住。

### 6.4 引入边界相位的最小设计（建议，非确证）

三个候选，按侵入成本排序：

**候选 A（已实现于 KUPL，但 INACTIVE）：几何层加 `boundary_phase[4]`**
- 落点：`cpp/kupl/qcu/include/kupl/lattice_geometry.h:22-40` 的 `struct LatticeGeometry`
  （已有 `bool laplacian` 在 `:26` 可作模板），填充点 `cpp/kupl/qcu/src/lattice_geometry.cpp:10`
  的 `make_geometry(const int32_t *params)`。
- 消费点只有两处 t-hop 累加器：`cpp/kupl/qcu/src/lattice_wilson_dslash.cpp:663-675`
  （`forward_time`/`backward_time`）与 `:1434`/`:1475` 的 `compute_dslash_boundary`。
- 优点：Wilson/Clover/BiCGStab/CG/MG 的**全部** dslash 变体都汇聚到这两族累加器，
  改 2 处覆盖整个栈；**零 params ABI 改动**。
- **阻塞**：相位通道原本设想用 `set_ptrs[81..84]`，但该区间与 MG 粗层资产冲突（见 §6.3）。
  当前实现退化为只认环境变量 `KUPL_BOUNDARY_PHASE`，且 `backend.cpp:34` 未透传 `set_ptrs`，
  故默认恒为全 +1（INACTIVE）。

**候选 B：torch 层 `_mpi_roll.roll` 加相位**
- 落点：`pyqcu/torch/tools/_mpi_roll.py:351` 的 `roll()` + `:285 _roll_axis_once()`。
- 优点：一处 API 覆盖 torch 层。
- 缺点：树内 smear/dslash 当前用**裸 `_torch.roll`** 而非 `mpi_roll.roll`
  （`_wuppertal.py:88,92`、`_stout.py:72-120`、`_clover.py:157-184`、`_operator.py:196`），
  只有 `pyqcu/test/native.py:2505-2521` 走 `_mpi_roll`，实际还得逐个改调用点。

**候选 C（不推荐）：CUDA kernel 宏层**
- `define.h:317-323` 看似一个点，但每个 kernel 家族各自展开时间回绕
  （`clover_dslash_multi.cu:75-123`、`clover_dslash_comm.cu:167/338/456/514/520`、
  `wilson_dslash.cu:530/1235/1339/1344`），实际要改十余处，成本最高。

---

## 7. QUDA 的 MRHS

### 7.1 概念辨析（确证，本任务最关键的一点）

"MRHS" 在实践中至少有三种含义：

| 含义 | 说明 | QUDA 是否为此 |
|---|---|---|
| (a) 逐 RHS 循环复用预条件器 | 一个 for 循环 N 次单源求解 | **否** |
| (b) 块 Krylov | N 个 RHS 共享子空间，块内积（B×B Gram）、块正交化 | **是** |
| (c) 单源多分量打包 | num_src 把 4 个 spin 打包进一个多分量场 | 部分（接口层） |

**证据：`invertMultiSrcQuda` 底层走块 BLAS。**

- 入口 `lib/interface_quda.cpp:3641-3649`：
  ```cpp
  void invertMultiSrcQuda(void **_hp_x, void **_hp_b, QudaInvertParam *param) {
    auto op = [](const std::vector<void *> &_x, const std::vector<void *> &_b, QudaInvertParam &param) {
      GaugeField *gauge = checkGauge(&param);
      solve(_x, _b, param, *gauge);
    };
    callMultiSrcQuda(_hp_x, _hp_b, param, op);
  }
  ```
  `solve` 的签名是 `const std::vector<void*>&`（`lib/solve.cpp:325`），
  内部 `int n_src = hp_b.size();`（`:330`），构造 `std::vector<ColorSpinorField> b, x`（`:355-370`），
  然后**一次** `solve(x, b, *dirac, ...)`（`:390`）。

- 底层 solver 是块版本：`lib/inv_bicgstab_quda.cpp:80`
  `void BiCGstab::operator()(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b)`
  - `:85` `auto b2 = blas::norm2(b);` —— **块**范数，返回 `std::vector<real_t>`
  - `:122` `r2 = blas::xmyNorm(b, r);` —— **块** axpy+norm
  - `:139-141` `for (auto i = 0u; i < b.size(); i++) if (b2[i] == 0) b2[i] = r2[i];`
  - 所有 `rho/alpha/omega` 都是 `std::vector<real_t>` 或按块推进

  这些 `blas::*` 调到 `lib/multi_blas_quda.cpp` 的批量实现，一次 kernel 处理 N 个场。

### 7.2 与 multi-shift 的区别（确证）

`lib/inv_multi_cg_quda.cpp`（498 行）**不是多右端项**，是**多质量移位**：
- 注释 `:32` "multi-shift solver"
- `param.num_offset`、`param.offset[i]`（`:131, :147, :178, :203, :223`）
- 一次 matvec 序列同时解 `(A + σ_i)x_i = b`，共享同一 Krylov 空间

这与 `invertMultiShiftQuda`（`lib/interface_quda.cpp:3671` 起）对应。
**把两者混为一谈是常见误解**：multi-shift 共享 Krylov 空间（因为是同一算符的不同移位），
多右端项则是不同源向量。

### 7.3 PyQUDA 封装（推断）

`refer/sush/perambulator...py:281-289`：
```python
v = core.MultiLatticeFermion(self.latt_info, Ns)     # Ns=4
v.data[...] = 0
# 把 4 个 spin 的源分别填入 v[spin]
solution = self.dirac.invertMultiSrc(v)
```
即 PyQUDA 的 `MultiLatticeFermion` 把 4 个 spin 打包，`invertMultiSrc` 一次调用完成——
这正是 §7.1 的 (b)+(c) 组合。

### 7.4 refer/sush 的生产用法（确证）

`refer/sush/perambulator...py` 展示了三件事：

1. **4 个 spin 的 MRHS 反演**：`:281-289`，`Ns=4` 个源分量一次反演。
2. **GPU/CPU 异步流水线**：`:151-155` 注释 "Two host result slots permit CPU contraction
   while the GPU advances"；`:301-317` 每个源反演完立刻 `self._SV.get(out=self.slots[slot][1], blocking=True)`
   然后 `self.tasks.put(("contract", ...))` 交给 CPU 子进程，
   **不等 CPU 收缩完成就进入下一次反演**（`:306` 注释明确）。
3. **背压机制**：`:293-300` 用 `free_slots` 队列限制在飞的任务数；
   `:195-201` 用 `mp.get_context("spawn")` 避免 fork 已初始化的 MPI/CUDA。

这解释了 MRHS 的真实价值：**不是让单次反演更快，而是让 GPU 保持忙碌**
（CPU 收缩与 GPU 反演重叠）。

---

## 8. PyQCU 的 MRHS

### 8.1 `_bistabcg_batch` 的真实归属（确证）

**是 (c) 的变体：批量 matvec + N 条互不相干的 Krylov 序列（"批内独立"）。**

决定性代码（`pyqcu/torch/tools/_multigrid.py`）：

| 判据 | 结论 | 行号 |
|---|---|---|
| 批维 | 第 0 轴 | `:429` `B = b_batch.shape[0]`；`:421` `b_batch: [B, e, X, Y, Z, T/2]` |
| matvec | 每迭代 2 次**批量** matvec（非循环 B 次） | `:465` `v = matvec_batch(p)`；`:469` `t = matvec_batch(s)` |
| 内积 | **对角**，`einsum("Bk,Bk->B")` → `[B]`，**不是 B×B Gram** | `:480-485` |
| 系数 | `rho/alpha/omega` 全是 `[B]` 向量 | `:447-449`、`:462`、`:467`、`:471` |
| 停机 | **联合**（`.all()`），无收敛锁定 | `:475` `if bool((r_norm < conv_tol).all()): break` |

因为没有 B×B 内积、没有块正交化、没有跨 RHS 信息传递，
**逐批的迭代轨迹恒等于 N 个独立单源求解**。

### 8.2 收益来源（确证，纯结构判断）

| 收益项 | 是否存在 | 依据 |
|---|---|---|
| 迭代数减少 | **否** | 系数逐 RHS 独立（`:447-449`），无耦合 |
| 内存带宽复用 | **是** | `_schur_matvec_batch:749` `einsum("Eexyzt,Bexyzt->BExyzt")` 把 GEMV 变 GEMM |
| halo/发射摊销 | **是** | `:779-780` 每方向一次 `_mpi_roll`，而非逐 B 次 |
| 收敛锁定 | **否（且是浪费）** | `:475` 联合停机，先收敛的 RHS 被拖到最后一个收敛为止 |

代价侧（代码自述，非估计）：`:508` `bytes_per_vector = field_numel * itemsize * 14`；
`:500-503` 记载 batch=12 曾撑爆 32 GiB 且比 batch=6 慢 4–5 倍。

### 8.3 实际用途（确证）

**唯一真实调用：MG 粗空间 null-vector 的逆迭代构造。**

- 全库 3 处命中：定义 `:417`、docstring `:533`、真实调用 `:611`
- `:611` 位于 `give_null_vecs_mt` 的批量分支（`:581-623`）
- `:613` `vb = vb - xb` —— **逆迭代**语义（`v ← v − A⁻¹(Av)`），不是物理求解
- 唯一生产调用点：`pyqcu/cuda/_multi_gpu.py:173-179`，由 `:137-142` 与 `:173` 双重门控
- `build_schur_levels(..., batch_build=True)` 是默认（`_multi_gpu.py:87`）

**没有**用于 propagator、多点关联、warm-start 数组——这些仍逐个 RHS 走单场路径。

### 8.4 C++ 后端无批量能力（确证）

| 证据 | 内容 |
|---|---|
| 导出签名 | `apply_clover_bistabcg.cu:6` `applyCloverBistabCgQcu(long long _fermion_out, long long _fermion_in, ...)` —— 单场 |
| 内部指针 | `lattice_clover_bistabcg.h:276` `x_o = _x + lat_4dim_SC` —— 偶奇由单基址加固定偏移，**无批步长** |
| 归约 | `lattice_clover_bistabcg.h:313` `_dot_mpi(void*, void*, ...)` —— 单标量 |
| ABI | `grep num_src` 在 `pyqcu/cuda/define.py`、`cpp/cuda/qcu/include/define.h` → **0 命中**（只有 `get_src` 宏，是格点取样） |
| 命名 | `grep -rn "invertMultiSrc\|MultiSrc" pyqcu/` → **0 命中** |
| `batch` 字样 | `cpp/cuda/qcu/src/multigrid.cu:248,300,341,390,2582` 是**格点**分块，不是右端项批 |

---

## 9. 缺口清单与可执行判据

### 9.1 缺口总表

| # | 缺口 | 严重度 | 现状 |
|---|---|---|---|
| G1 | stout NPU parity 分支 `f2` 符号错 | **已修复** | 本次修复，1970 样本验证 |
| G2 | stout 缺 `dir_ignore`（无空间 3D 模式） | 中 | QUDA 有，PyQCU 无 |
| G3 | Laplacian 特征向量路径完全缺失 | **高** | **12-02 时点**：`tr_lanczos` 存在但未接通，且有零模问题。**2026-12-04 已补齐**：`laplacian_eigenpairs` 已存在并实测；多 rank 仍只走 replicated，见 `docs/laplacian_eigen.md` §7 |
| G4 | 边界相位完全缺失 | **高** | **12-02 时点**：全库 0 命中。**2026-12-04 已实现（部分 PASS）**：CUDA t 方向多 rank 2 rank PASS；KUPL 四方向经环境变量；x/y/z、c128、4 rank 未测 |
| G5 | MRHS 只有"批内独立"，无真块 Krylov | 中 | C++ 后端无批量能力 |
| G6 | 测试未覆盖 NPU stout 路径 | 中 | `npu/conftest.py` 只测 solver |

### 9.2 可执行判据（用于验证 G4 修复）

**判据 D1（最廉价）：零模是否消失**

周期边界下，3D Laplacian 的常数色向量是**精确零模**（`λ = 0`）；
反周期边界下最低模严格为正。一维近似给出：

| L_t | 周期 λ_min | 反周期 λ_min |
|---|---|---|
| 16 | 0 | 3.8429e-02 |
| 32 | 0 | 9.6305e-03 |
| 64 | 0 | 2.4091e-03 |
| 128 | 0 | 6.0236e-04 |

判据：对单位规范场、常数源做 Laplacian，周期下结果范数应为 0（机器精度），
反周期下应明显非零且随 `L_t` 按 `1/L_t²` 缩放。**这条判据不依赖任何求解器**，
可在最小格点上 1 秒内判定。

**判据 D2：与 QUDA 逐元素比对**
用同一 gauge、同一 source、`t_boundary=-1`，比较 PyQCU 与 QUDA 的 dslash 输出。
需注意：QUDA 的相位乘在**最后一个时间片的 link** 上（`include/gauge_field_order.h:1143-1144`），
因此等价做法是在加载 gauge 时把 `U_t(t=L_t-1)` 乘 -1，**而不是在 kernel 里改回绕逻辑**。

**判据 D3：最小本征值移动**
`tr_lanczos` 在周期下应报 `λ_min ≈ 0`（但因 §4.5 的零模问题会跑到 max_iter），
反周期下应报 `λ_min > 0` 且随 `L_t` 按 `1/L_t²` 缩放。

### 9.3 建议的落地顺序

1. **G6（测试）**：给 NPU stout 补等价性断言——成本最低，防止 G1 复发。
2. **G2（dir_ignore）**：stout 加一个 `dir_ignore=4` 参数，默认行为不变。
3. **G3（特征向量）**：先修 `tr_lanczos` 的零模判据（改绝对+相对混合），
   再写 Laplacian matvec 适配器。
4. **G4（边界相位）**：KUPL 侧几何层与 kernel 已实现（环境变量可激活），但 **ABI 通道受阻**——
   `set_ptrs[81..84]` 与 MG 粗层冲突，需先解决槽位分配才能接入生产路径。
   **2026-12-04 更新**：CUDA 的 t 方向多 rank 相位已接线并 2 rank PASS；KUPL 四方向仍走
   环境变量，ABI 槽位问题未变。
5. **G5（真块 Krylov）**：先扩 `_linalg` 的块内积，再改 driver；C++ 批量留到最后。

---

## 10. 证据索引

### QUDA — stout
```
include/kernels/gauge_stout.cuh:56-77   | STOUT operator()：staple→Q→makeHerm→exp_iQ→U
include/kernels/gauge_stout.cuh:68      | Q = (arg.rho * Stap) * conj(U)
include/kernels/gauge_stout.cuh:71,74,75| makeHerm(Q); exp_iQ = exponentiate_iQ(Q); U = exp_iQ*U
include/quda_matrix.h:680-694           | makeHerm：conj(m)-m、去虚迹、×(i/2)
include/quda_matrix.h:867-985           | exponentiate_iQ：Cayley-Hamilton 闭式
include/quda_matrix.h:955-959           | parity 修正 f0.imag=-、f1.real=-、f2.imag=-
include/kernels/gauge_utils.cuh:24-78   | computeStaple 前向/后向三项式
lib/gauge_stout.cpp:12-28               | STOUTStep：copy→exchangeGhost→apply→exchangeGhost
lib/gauge_stout.cpp:18                  | dir_ignore 越界→4（4=不忽略）
lib/interface_quda.cpp:5396-5399        | APE/STOUT 默认 dir_ignore=3
lib/interface_quda.cpp:5408-5420        | 多步循环，每步一次 STOUTStep
```

### QUDA — Laplacian / eigensolve
```
lib/laplace.cpp:13                      | 官方公式注释（-a*Σ + b*x）
lib/laplace.hpp:150                     | constexpr int nDim = 4
lib/laplace.hpp:54                      | num_dir = (dir==4 ? 8 : 6)
include/kernels/laplace.cuh:59          | dir 合法值只有 3 和 4
include/kernels/laplace.cuh:81          | their_spinor_parity = (nParity==2) ? 1-parity : 0
include/kernels/laplace.cuh:100-103     | 前向 U*in
include/kernels/laplace.cuh:124-127     | 后向 conj(U)*in
include/kernels/laplace.cuh:163-169     | case 3=3D, case 4/default=4D
include/kernels/laplace.cuh:173-176     | out = a*out + b*x
lib/gauge_laplace.cpp:52                | M = 1 - kappa*Σ
lib/interface_quda.cpp:5226-5227        | Wuppertal a=alpha/(1+6alpha), b=1/(1+6alpha)
include/quda.h:142                      | laplace3D 字段（注释与实现不符）
include/dslash_quda.h:778-780           | ApplyLaplace 签名
include/eigensolve_quda.h:21-22         | solver 只持有 DiracMatrix& 与 QudaEigParam*
include/eigensolve_quda.h:84            | operator()(vector<ColorSpinorField>&, vector<complex_t>&)
lib/eigensolve_quda.cpp:99-118          | 工厂：TRLM/BLKTRLM/TRLM3D/IRAM
lib/interface_quda.cpp:2847-2860        | DiracM/Mdag/MdagM/MMdag/G5M 选择
lib/eig_trlm.cpp:106-111                | check_norm: LR→mat_norm, 否则→Ritz 值
lib/eig_trlm.cpp:337                    | residua = |beta * evec[-1]|
lib/eig_trlm.cpp:129                    | 收敛判据 residua < tol*check_norm
lib/eig_iram.cpp:491-499                | IRAM 判据 residua < tol*max(eps^(2/3), |λ|)
lib/multigrid.cpp:1646-1702             | generateEigenVectors → 直接填 param.B
include/quda.h:801,806-807              | use_eig_solver / generate_all_levels
```

### QUDA — 边界 / MRHS
```
include/enum_quda.h:54-58               | QUDA_ANTI_PERIODIC_T=-1, QUDA_PERIODIC_T=1
include/gauge_field.h:58,370            | t_boundary 字段与 TBoundary()
include/gauge_field_order.h:1129-1155   | timeBoundary()：first/last slice 判定
include/gauge_field_order.h:1143-1144   | !shifted && idx>=lastTimeSliceBound → isLastTimeSlice ? tBoundary
include/gauge_field_order.h:1188,1222   | reconstruct 的 tBoundary 与 u0
include/gauge_field_order.h:1231        | out[6] = u0 * conj(out[6])
include/gauge_field_order.h:1100-1108   | reconstruct=18 时 Unpack 无缩放
include/quda_milc_interface.h:44        | double boundary_phase[4]
lib/interface_quda.cpp:3641-3649        | invertMultiSrcQuda → solve(vector)
lib/interface_quda.cpp:3471-3497        | callMultiSrcQuda（num_sub_partition==1 直接 op）
lib/solve.cpp:325-390                   | solve(vector)：n_src、批量 b/x、一次 solve
lib/inv_bicgstab_quda.cpp:80-141        | 块 BLAS：norm2(b)、xmyNorm(b,r)、按 b.size() 循环
lib/inv_multi_cg_quda.cpp:32,131,178    | 这是 multi-SHIFT（num_offset），不是多右端
```

### PyQCU
```
pyqcu/torch/smear/_stout.py:159-172     | 【已修复】NPU parity 三分支
pyqcu/torch/smear/_stout.py:72-120      | 裸 _torch.roll 做 staple（纯周期）
pyqcu/cuda/qcu/qcu.pyx:197-205          | applyLaplacianQcu Cython 绑定
pyqcu/cuda/qcu/qcu_api.pxd:12           | C API 声明
pyqcu/cuda/define.py:43                 | _SET_PLAN_N_2_ = -2
pyqcu/cuda/define.py:111,120            | _PARAMS_SIZE_=58, _ARGV_SIZE_=8
pyqcu/testing/qcu/single_qcu_laplacian.py:10-14,23-26,31 | 3D 6I-Σ 参考实现
cpp/cuda/qcu/src/laplacian.cu:16,711-719| lat_t=1；dest = src*6 - dest
cpp/kupl/qcu/src/lattice_laplacian.cpp:11-14,158,160,172,193-194 | 3D、6I、前向 U、后向 U†
cpp/cuda/qcu/include/define.h:144,153   | _PARAMS_SIZE_ 58、_ARGV_SIZE_ 8
cpp/cuda/qcu/include/define.h:111-117   | params 尾部槽 51-57 全占
cpp/cuda/qcu/include/define.h:120-130   | set_ptrs 宏区 30/60/80/99
cpp/cuda/qcu/include/define.h:317-323   | move_forward_t/move_backward_t：纯取模
cpp/kupl/qcu/src/backend.cpp:36-37,68-69| 写死拷贝 58 int + 8 float
cpp/kupl/qcu/src/lattice_solver.cpp:84-85,118 | ABI 无空槽的既有记录 + 环境变量旁路先例
cpp/kupl/qcu/src/lattice_geometry.cpp:98-107  | neighbor_± = (coord±1+grid)%grid
pyqcu/torch/solver/_lanczos.py:15,82,90,48-50,104 | tr_lanczos 与 Laplacian 的四个缺口
pyqcu/torch/tools/_multigrid.py:417,429,447-449,465,469,475,480-485,611,613 | _bistabcg_batch 全貌
pyqcu/cuda/_multi_gpu.py:87,137-142,173-179 | 唯一生产调用点
cpp/cuda/qcu/include/lattice_clover_bistabcg.h:276,313 | 单基址无批步长、单标量归约
pyqcu/torch/tools/_mpi_roll.py:1,285,351 | "periodic roll"，无相位
pyqcu/testing/npu/conftest.py:13,34-44  | 设了 force_use_npu 但只调 test_solver
```

---

## 11. 本次分析复用的既有经验

以下结论在本次分析前已存在于库内，本次直接复用未重复推导：

| 既有资产 | 复用的内容 |
|---|---|
| `skills/pyqcu-smear/SKILL.md` | stout 三步公式、MPI halo 每步重算、NPU parity 的实虚分解、`nstep>1` 未更新 U 的历史 bug |
| `skills/pyqcu-solver/SKILL.md` | `_SET_INDEX_` 生命周期、Strict/Legacy MG 边界、c64/c128 口径 |
| `cpp/kupl/qcu/src/lattice_solver.cpp:84-85` | params ABI 无空槽、环境变量旁路的既往决策 |
| `pyqcu/testing/qcu/strict/quda_comparison/comparison_matrix.md:9.5` | "PyQCU 无 C++ 批量"的既有记录（本次确认并补充了 `_bistabcg_batch` 的真实归属） |
| `pyqcu/testing/pyquda/run_pyquda.py:29`、`testing/quda/test_pion_c2.py:62` | "PyQCU 时间方向为周期边界"的既有事实（本次给出完整证据链） |
| `docs/ORGANIZATION.md` | 文档/日志/数据的落点约定 |
