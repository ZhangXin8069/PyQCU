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
