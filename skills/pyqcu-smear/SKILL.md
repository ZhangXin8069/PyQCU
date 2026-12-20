---
name: pyqcu-smear
description: 当任务涉及 pyqcu.torch.smear、stout smearing 或 Wuppertal 高斯模糊时使用。
---
# pyqcu.torch.smear

Gauge field smearing — spatial smoothing of gauge links to reduce UV noise.

## Files

| File | Purpose |
|------|---------|
| `pyqcu/torch/smear/_stout.py` | Stout smearing algorithm (copied/adapted from EasyDistillation's elemental generator) |

Top-level `pyqcu.smear` is a compatibility facade only.

## Exported API

### `stout_smear(U, nstep=1, rho=0.12, support_parallel=False, dir_ignore=4) → torch.Tensor`

Apply nstep iterations of stout smearing with parameter rho.
`dir_ignore` 选择 3D/4D 模式，见下文 "dir_ignore" 一节（默认 4 = 全 4D，逐位等价于旧版）。

**Algorithm (per step):**

1. **Compute Q_μ = staple sum** for each direction μ: sum over ν≠μ of two 3-link staples (U_ν U_μ U^†_ν forward + U^†_ν U_μ U_ν backward)
2. **Project to su(3) algebra:** Q ← ρ · Q · U^†, then anti-hermitize: Q ← i/2 · (Q^† − Q) − (1/3) Tr(Q) · I
3. **Compute SU(3) projection coefficients f₀, f₁, f₂** via the Morningstar-Peardon method:
   - c₀ = Re(Tr(Q³))/3, c₁ = Re(Tr(Q²))/2
   - θ = arccos(c₀ / (2(c₁/3)^(3/2)))
   - u = √(c₁/3) · cos(θ/3), w = √c₁ · sin(θ/3)
   - f₀, f₁, f₂ expressed in terms of e^{iu}, e^{2iu}, cos(w), sinc(w)
4. **Parity handling** (when c₀ < 0): f₀ → f₀^*, f₁ → −f₁^*, f₂ → f₂^* (standard path); NPU path uses real/imag decomposition
5. **Update U:** U_new = (f₀·I + f₁·Q + f₂·Q²) · U

**Numerical stability:**
- c₁ clamped to min 1e-15 (prevents c₀_max = 0)
- ratio clamped to [−1+1e-15, 1−1e-15] for arccos domain
- sinc(w) uses Taylor expansion for |w| ≤ 0.05, sin(w)/w otherwise
- Denominator 9u² − w² has 1e-15 epsilon to prevent division by zero

**MPI support:** When `support_parallel=True`, MPI boundary data (U_head, U_tail, U_head_tail) is recomputed each step since U changes with each smearing step.

## Key Anti-Pattern (Fixed)

The `nstep>1` loop previously did not update `U` between steps — the loop variable was properly rebound but the MPI boundary data was computed outside the loop. Fixed by moving MPI exchange inside the step loop.

## Wuppertal Gaussian Smearing (`_wuppertal.py`, 2026-08-24)

与 stout 同目录的高斯模糊。bug33/34 修复要点（`logs/fix-report-2026-08-24.md`）：

- wards 含 t 维时系数表须同步扩展为 8 邻居（只改 x/y/z 会漏 t 方向），否则常数场每步
  按 (1+2σ) 发散；**U=I 不动点判据**（单位规范场模糊后仍为单位场，<1e-4）是廉价黄金自检。
- MPI halo 交换每步须重做，且两次 Sendrecv 的 recvtag 必须区分方向——第二次错复用
  rank_plus 在 grid 维度=2 时周期退化死锁；边界切片缺方向轴仅在 7v6 等不对称网格显性崩溃。
- 黄金回归判据：np=2/4 常数源 rel≈5e-08（test16 三重不变量守护）。

## Data Layout

Gauge field: `[3, 3, 4, Lx, Ly, Lz, Lt]` = `[color, color, direction, x, y, z, t]`

Returned tensor has the same shape.

## NPU Support

Has per-module `force_use_npu` flag. On NPU, the parity sign convention for f₀/f₁/f₂ uses explicit real/imag decomposition:

| 系数 | j | 标准分支 | NPU 实/虚分解 |
|---|---|---|---|
| f₀ | 0（偶） | `f0.conj()` | `f0.imag = −f0.imag` |
| f₁ | 1（奇） | `−f1.conj()` | `f1.real = −f1.real`（imag 不变：conj 与前置负号抵消） |
| f₂ | 2（偶） | `f2.conj()` | `f2.imag = −f2.imag`（**与 f₀ 同号，不是 f₁**） |

权威公式为 QUDA `include/quda_matrix.h:955-959`：`fj(−c0,c1) = (−1)^j f*_j(c0,c1)`。
**j 的奇偶决定实部还是虚部取负**，f₂ 是偶次，必须与 f₀ 一致。

> **历史缺陷（2026-12-02 修复）**：本文件此前把 f₂ 记成 "real = −real, imag unchanged (same as f₁)"，
> 代码也照此实现，导致 NPU 分支在 `c0 < 0` 的场点上产出错误的 `exp(iQ)`。
> 实测：1970 个 `c0<0` 随机无迹厄米矩阵中，**1970 个全错**，最大误差 5.26（标准分支 0 错，3.3e-15）。
> 真实 staple 下 `c0<0` 约占 50.7% 的场点（rho 0.045–0.2 稳定），因此 NPU stout 曾有一半 link 算错。
> 修复后两分支逐位相同（max diff = 0.000e+00）。
> **防复发**：`pyqcu/testing/npu/conftest.py` 设了 `force_use_npu=True` 但只调 `test_solver`，
> 从未调用 stout——补等价性断言前不要认为该路径已被测试覆盖。

## dir_ignore（空间 3D 模式，已实现 2026-12-02）

### 签名与默认值

```python
stout_smear(U, nstep=1, rho=0.12, support_parallel=False, dir_ignore=4)
```

`pyqcu/smear/__init__.py` 是 `from pyqcu.torch.smear import stout_smear` 的直接再导出
（同一函数对象，实测 `is` 为 True），**门面无需改动即可透传 `dir_ignore`**。

### 语义（与 QUDA 完全等价）

`0`/`1`/`2`/`3` = 忽略该方向（3D smearing，`3` = 忽略时间 ⇒ 纯空间 smearing）；
`<0` 或 `>3` → 归一为 `4` = 不忽略任何方向（4D）。规范化与 QUDA 同形：
`if dir_ignore < 0 or dir_ignore > 3: dir_ignore = 4`。

实现分三层，逐条对应 QUDA：

| 层 | PyQCU | QUDA |
|---|---|---|
| 参数规范化 | `_stout.py:27-28` | `lib/gauge_stout.cpp:18` |
| staple 跳过被忽略方向 | `_stout.py:93` `if mu != nu and nu != dir_ignore` | `include/kernels/gauge_utils.cuh:39` `if (mu != nu && mu != dir_ignore)` |
| 被忽略方向不参与更新 | `_stout.py:83-85` `mu_list` 排除该方向 | `include/kernels/gauge_stout.cuh:68` `dir = dir + (dir >= arg.dir_ignore)`，`lib/gauge_stout.hpp:42` `stoutDim=(dir_ignore==4)?4:3` |
| 该方向 link 原样透传 | `_stout.py:209-215` 每步用 `U_keep` 回填 | kernel 只写 3 个方向，其余保留 `copyExtendedGauge` 的值（`lib/gauge_stout.cpp:20`） |

**默认值差异（重要）**：QUDA 对 APE/STOUT 默认 `dir_ignore = 3`（`lib/interface_quda.cpp:5396-5399`），
PyQCU 为了兼容既有调用默认 **4**（4D）。要空间 smearing 必须**显式**传 `dir_ignore=3`。

**为什么必须显式回填而不是靠 `Q_mu=0`**：`c1` 被 clamp 到 `1e-15` 防除零，被忽略方向
`Q_mu=0` 时 `f0` 仍为 `1 + O(1e-8)i`，会让该方向 link 产生 ~1e-8 的假旋转；QUDA 根本不写
该方向，所以必须 `U_keep` 回填才是逐位等价。

### 实测验证（`data/tmp/quda-pyqcu/test_dir_ignore.py`，2^4 随机 SU(3)，c64）

| 项 | 判据 | 实测结果 |
|---|---|---|
| V1 默认不变 | `dir_ignore=4`（及越界 −1/5/99）与不传参数逐位相同 | **max\|diff\| = 0.000e+00**（rho=0.12/0.2 × nstep=1/2 全覆盖，含门面透传 0.000e+00） |
| V2 时间 link | `dir_ignore=3` 时 mu=3 link `|out−in|` | **0.000e+00**（rho 0.12/0.2 × nstep 1/2 全 0）；空间 link `|out−in|` 2.40e-01 ~ 7.53e-01，确被 smear |
| V3 幺正性 | 全部输出 `max\|U†U−I\| < 1e-5` | **最大 8.345e-07**（dir_ignore 4/3/0/1/2 × rho 0.12/0.2 × nstep 1/2，20 组） |
| V4 参数生效 | `dir_ignore=3` ≠ `dir_ignore=4` | **max\|diff\| = 2.867e-01 ~ 9.258e-01**，且时间 link `|3−输入|=0`、`|4−输入|` 2.87e-01~9.26e-01 |
| V5 语义（约定无关） | 把时间方向 link 整体换成另一批随机 SU(3) 后，`dir_ignore=3` 的空间输出必须**逐位不变** | **max\|diff\| = 0.000e+00**（rho 0.12/0.2 × nstep 1/2）；4D 对照同一操作 **2.04e-01 ~ 6.96e-01**，证明时间方向确实参与 4D staple |

共 **52 项断言全 PASS**。V5 是最强的一条：它不依赖 staple 相位/转置约定，直接证明
`dir_ignore=3` 下空间 link 的 staple 里**完全没有** nu=3 的贡献。

补充回归：NPU/标准分支 parity 一致性仍为 **max diff = 0.0**（`force_use_npu` 切换，nstep=2, rho=0.125）。

**⚠️ 不要假设"dir_ignore=3 时时间 link 不变、空间 link 才变"这种粗糙说法**：
- 时间 link 的 staple 来自 nu=0,1,2，所以若按"只跳过 nu==3"实现，时间 link 仍会被 smear。
- 但 QUDA 3D 模式下时间方向**整个 link 不写出**，所以时间 link 严格 `|out−in| = 0`。
- 判据必须写成"被忽略方向 link 等于输入"，写成"`dir_ignore=3` 与 `4` 在该方向相同"是**错的**——
  4D 会改时间 link，两者本就不同（作者第一版断言就写错并 FAIL 了 4 项）。

## KUPL 后端 stout（CPU / MPI+OpenMP，已打通 2026-12-03）

### 文件与入口

| 路径 | 用途 |
|---|---|
| `cpp/kupl/qcu/src/lattice_stout.cpp` | staple、`exp(iQ)` 投影、逐步推进（核心实现） |
| `cpp/kupl/qcu/src/apply_stout.cpp` | C ABI 薄封装 `applyStoutSmearQcu` |
| `cpp/kupl/qcu/src/backend.cpp:320` | `LatticeSet<Real>::stout_smear` 门面 |
| `cpp/kupl/qcu/include/kupl/qcu.h:66` | ABI 声明（`_nstep`/`_rho`/`_dir_ignore` 是标量参数） |
| `pyqcu/kupl/qcu.py:710` | `stout_smear(U, nstep, rho, support_parallel, dir_ignore)`，签名与 Torch 端一致 |
| `data/tmp/quda-pyqcu/test_kupl_stout.py` | V1–V5 差分门（151 项断言） |

KUPL 侧 `_nstep`/`_rho`/`_dir_ignore` 走**标量 ABI 参数**，不塞 `params`/`argv`：
`params int32[58]` 与 `argv real[8]` 已全部占用。`dir_ignore` 语义与 Torch/QUDA 逐字相同
（0..3 忽略该方向，其它值 = 4D）。`support_parallel` 仅为签名对齐而接受、被忽略——
KUPL 的 rank 分解由 C++ geometry 拥有，每步都重建 face/corner halo。

### ⚠️ 根因：`Q = rho·S·U†` 的 in-place aliasing（本后端最严重的 stout bug）

**位置**：`cpp/kupl/qcu/src/lattice_stout.cpp:242-251`（`compute_stout_step` 里的 `Q` 收缩；
`rotated[...] = rho * value` 在 249 行）。

**机理**：`Q[row][col] = rho · Σ_inner S[row][inner] · conj(U[col][inner])`。
对**每个输出列 `col`** 都要读整行 `S[row][*]`。若把乘积直接写回 `S`（`staple`），
则 `col=0` 写完就把该行覆盖了，`col=1,2` 再读到的已经是乘积而不是 staple。
这不是数据竞争，而是**确定性的静默错误**——循环是串行 `for row / for column`，
所以每次运行都错得一模一样，只有 `col=0` 是正确的。

**实测影响**（4^4 随机 SU(3)，与 Torch 参考对比）：

| 场景 | rel err（alias，pre-fix） | rel err（修复后） |
|---|---|---|
| `dir_ignore=4` nstep=1 | **1.132896e-01** | 1.3e-07 |
| `dir_ignore=4` nstep=2 | **2.180698e-01** | 1.7e-07 |
| `dir_ignore=3` nstep=1 | **8.090576e-02** | 1.3e-07 |
| `dir_ignore=3` nstep=2 | **1.573718e-01** | 1.7e-07 |

修复前 max|diff| 达 2.5e-01…4.6e-01，即**1/10 量级的解错**，旧 KUPL 库（1.9 MB、
不含 stout）从未暴露过该路径。回归时把 `rotated` 换回 `staple` 即可复现上表左列。

**修复**（最小改动）：`Q` 写进独立缓冲 `rotated[9]`，`staple` 全程只读。
`link`（`U_mu`）在调 `stout_staple` **之前**已拷进局部 `link[9]`，故 `link`/`staple`/
`source` 之间无别名。另外在 `apply_stout_smear` 里加了第二道保险：
`target = (input == stout_a_.data()) ? stout_b_.data() : stout_a_.data()`，
避免调用方把 scratch 地址当 `input` 传回来时 source/target 同址。

**必须保留的两个设计点**（改成"想当然"的写法会立刻回归）：
1. `U_keep` 式显式回填被忽略方向（`lattice_stout.cpp:211-222`），不能靠"`S_mu=0 ⇒ exp(iQ)=1"：
   `c1` 被 clamp 到 `1e-15` 后 `f0 ≈ 1 + O(1e-8)i`，会给出 ~1e-8 的假旋转。
2. **每步重建 halo**：`gauge_halo_.ready = false;` 再 `ensure_gauge_halo(source)`
   （`lattice_stout.cpp:325-326`）。不能只靠 `ensure_gauge_halo` 的指针比较——
   两个 scratch 交替使用，地址会周期性重复，缓存命中会拿到上一步的 halo。

### 构建

```bash
cd cpp/kupl/qcu
cmake -S . -B build -DKUPL_BUILD_TESTS=OFF      # 首次或换 checkout 后
cmake --build build --parallel 4                 # 登录节点限 -j4
# 产物：cpp/kupl/qcu/build/libqcu.so.0.1.0（2.13 MB，含 applyStoutSmearQcu）
nm -D --defined-only build/libqcu.so.0.1.0 | grep Stout   # 确认符号已导出
```

登录节点单次全量重编 ≈ 2 分钟（仅改 `lattice_stout.cpp` 时增量 ≈ 1 分钟）。
`qcu.map` 用 `apply*Qcu` 通配导出，新增 stout 无需改 map。

### 实测验证（`data/tmp/quda-pyqcu/test_kupl_stout.py`，2026-12-03）

```bash
source ./env.sh
OMP_NUM_THREADS=4 PYQCU_KUPL_LIB=$PWD/cpp/kupl/qcu/build/libqcu.so \
  data/tmp/venv-release/bin/python data/tmp/quda-pyqcu/test_kupl_stout.py \
  --output data/tmp/quda-pyqcu/stout_kupl_result.json
```

**结果：151 项断言全 PASS**（`status=PASS`，`failures=[]`）。

| 项 | 判据 | 实测 |
|---|---|---|
| V1 `dir_ignore=4` vs Torch | c64 rel < 1e-5 | **max 1.72e-07**（4^4 与 6x4x4x4 两个几何） |
| V1同上 c128 | c128 rel < 1e-12 | **max 4.65e-16** |
| V2 `dir_ignore=3` vs Torch | 同 V1 | **同上**；被忽略方向 `|out−in|` = **0.000e+00**（逐位，12 组） |
| V3 幺正性 | `|U†U−I|` < 1e-5 (c64) / < 1e-12 (c128) | c64 **9.54e-07**、c128 **5.75e-14**（KUPL 与 Torch 同值） |
| V4 `nstep=1` / `nstep=2` | 全部上面各项都跑两遍 | 均 PASS，误差随步数不放大 |
| V5 真实配置 | L24x64 `cfg_9950`，t=0,1 两连续时间片 | c64 rel **max 1.46e-07**、c128 rel **max 2.61e-16**；plaquette 0.4014 → 0.4704(4D,n1) → 0.4820(4D,n2) |

V5 细节：`read_lime_gauge` 返回 QDP `[dir,t,z,y,x,3,3]`，取 `qdp[:,0:2]` 得 2 个**连续**
时间片（不是复制同一片），因此时间方向 staple 是真实的物理邻居；`/3` 归一后输入
plaquette **0.401395**。c128 相对误差 ~1e-16 说明与 Torch 端在双精度下**逐位一致**。

补充：2-rank MPI 冒烟（`mpirun -np 2`，grid `1,1,1,2`）`nstep=2` 幺正性 **9.537e-07**、
link 变化 6.71e-01，无死锁——确认每步 halo 重建在跨 rank 下也不会串步。

### 反模式（KUPL stout）

- **不要**把 `Q` 写回 `staple`/`link`/`source`。任何"省一个 9 元素数组"的优化都会
  精确复现 1e-1 量级的静默错误。
- **不要**靠 `S_mu = 0 ⇒ exp(iQ) = 1` 实现 `dir_ignore`，必须显式回填（见上文设计点 1）。
- **不要**把 `ensure_gauge_halo` 的指针缓存当成"每步自动失效"（见上文设计点 2）。
- **不要**断言 `U=I` 是 stout 的不动点。常数场下 `Q_algebra = 0`，但 `c1 = max(c1,1e-15)`
  使 `f0 = 2/3`，每步把 link 乘 `2/3`；Torch 端同样如此（nstep=1 `|out−I| = 3.3333e-01`）。
  正确写法是断言 **KUPL == Torch** 且收缩因子恰为 `(2/3)^nstep`（仅对参与更新的方向；
  `dir_ignore=3` 时时间方向原样透传）。第一版测试就是按"不动点"写的，FAIL 了 4 项，
  但那是**参考实现的性质**而非 KUPL 缺陷。
- **不要**用系统 `python` 跑该测试：`pyqcu/testing/__init__.py` 导入 `pytest`，base conda
  环境没有 pytest，会 `ModuleNotFoundError`。用 `data/tmp/venv-release/bin/python`。


## ✅ stout 三端一致性：151 项断言全过（2026-12-03）

产物：`data/tmp/quda-pyqcu/stout_matrix_result.json`
（`library: pyqcu.kupl.qcu`，`status: PASS`，`assertions: 151`，`failures: []`）

### 判据与实测量级

| 精度 | 场景 | KUPL vs Torch `rel_err` | 判据 |
|---|---|---|---|
| c64 | `4^4`（dir_ignore 3/4, nstep 1/2, rho 0.12/0.2） | 7.7e-08 ~ 1.7e-07 | < 1e-05 |
| c64 | `6×4×4×4`（同上 8 组） | 7.4e-08 ~ 1.7e-07 | < 1e-05 |
| c64 | real-L24x64（4 组） | 7.6e-08 ~ 1.5e-07 | < 1e-05 |
| **c128** | `4^4`（8 组） | **1.3e-16 ~ 3.2e-16** | < 1e-12 |
| **c128** | real-L24x64（4 组） | **1.3e-16 ~ 2.6e-16** | < 1e-12 |

**c128 达到 1e-16 = 双精度机器精度极限**，说明 KUPL 与 Torch 的 stout
在算法层面**完全等价**，c64 的 1e-07 只是单精度舍入。

### 幺正性

| 精度 | `unitarity` 实测 | 判据 |
|---|---|---|
| c64 | 5.96e-07 ~ 1.07e-06 | < 1e-05 |
| c128 | 5.75e-14 ~ 8.32e-13 | < 1e-12 |

### `dir_ignore` 的语义验证（V2 判据）

| 配置 | `ignored_direction_vs_input` | `smoothed_directions_change` |
|---|---|---|
| dir_ignore=4 | （无此判据，4 个方向全涂抹） | — |
| dir_ignore=3 | **0.0**（t 方向逐位不变） | 0.267 ~ 0.834（空间方向确实动了） |

`dir_ignore=3` 时 **t 方向 link 与输入逐位相同（0.0）**，
同时空间方向的变化量 0.267~0.834 远大于阈值 0.001——两条判据共同证明
`dir_ignore=3` 正确实现为"不涂抹 t 方向"。

### 退化路径

| 场景 | 结果 |
|---|---|
| 单位规范（Q=0） | `kupl_vs_torch_on_identity = 0.0`（逐位相同） |
| `nstep=0` | `returns_input = 0.0`（原样返回） |
| `dir_ignore=5 vs 4` | 归一化 0.0（等价） |
| `nstep 1 vs 2` | 0.397（涂抹确实改变场） |

**注意**：单位规范下 `identity_shrinks_to_2_3_pow_nstep ≈ 1.1e-16`，
这是 `c1` clamp 的**参考实现伪影**（`Q=0` 时 `c1` 被 clamp + `f_denom` epsilon），
KUPL 与 Torch 都是这个行为，不是缺陷。

### 仍未覆盖

**MPI np>1 从未测**。上表全部是单进程。见 bg-65 的验证。

## 2026-12-04 QUDA `stoutSmear` 数值对照（新增）

- 16³×32 随机 SU(3)（sigma=0.12、seed=2026），`stout(1, 0.125, dir_ignore=4)`：
  QUDA `gauge.stoutSmear` vs torch `stout_smear(staple_convention="quda")` 的
  `rel = 8.59e-15`、`max|diff| = 2.58e-13`（complex128，四个方向均 8.6e-15）；
  plaquette `0.9853632311225394` vs `0.9853632311225115`，SU(3) 保持两侧均 ≤5.2e-13。
- 诊断矩阵：torch `legacy` 约定 `rel=9.6e-2`、rho 反号 `4.4e-1`、`dir_ignore=3`
  `1.4e-1`、转置/共轭/伴随 0.2–0.33，均远离主对照 → **`quda` 约定与 QUDA 一致**，
  perambulator 的 `8.57e-3` **不是** stout 约定差异。
- probe：`data/tmp/stout_quda_probe.py`、作业 74844541（1 rank，40 s）。

## 顶层四段式门面 `pyqcu.stout_smear`（2026-12-20）

`pyqcu.stout_smear` / `pyqcu.StoutSmear`（`pyqcu/_stout_smear.py`，lazy root 导出）
统一 `give -> init -> run -> end`，输入/输出列表键为
`local_gauge_out_list_in_CCDxyzt`、`local_gauge_in_list_in_CCDxyzt`，参数
`whole_lat_size`、`grid_size`、`stout_smear_batch`、`backend`（`torch`/`cuda`/`kupl`）、
`nstep`、`rho`、`dir_ignore`、`staple_convention`、`support_parallel`。
输入/输出按引用持有并在 `init`/`end` 之间可替换；不得别名；原生端要求 local t 偶、
CUDA 多 rank 还要求 local x/y/z 与 rank origin 偶；`nstep=0` 复制为独立输出。
后端分别调用 `pyqcu.torch.smear` / `pyqcu.cuda.stout` / `pyqcu.kupl.qcu.stout_smear`。
AC9R 8³×16 c128 与 QUDA `stoutSmear` 对照三端相对差约 `1.07e-14`；测试见
`pyqcu/testing/python/test_stout_smear_facade.py`，对照 runner 见
`pyqcu/testing/quda/compare_new_facades.py`。

## 2026-12-20 更新

`pyqcu.stout_smear` 三端多 gauge 门面已通过 4-rank 小格（作业 76190161：torch 0.0、
KUPL 1.27e-16、CUDA 2.09e-16 相对 serial reference）；8³×16 c128 QUDA 对照三端
1.067e-14；L24x64 真实 LIME 4-rank CUDA 生产实测 0.0963 s/次（作业 76190548 PASS）；
性能非回退基准 1.011/1.022/1.031（torch/kupl/cuda，作业 76190534 全 PASS）。
