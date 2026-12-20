---
name: pyqcu-dslash
description: 当任务涉及 pyqcu.torch.dslash、Wilson/Clover dslash、hopping/sitting/operator 或奇偶预处理时使用。
---
# pyqcu.torch.dslash

Wilson and Clover Dirac operators — the core linear operators of lattice QCD.

CUDA/DCU/GPGPU execution keeps one Python process = one MPI rank = one device;
cross-device dslash uses MPI halos. `MultiGpuMultigrid` is a test-only driver,
not a dslash production topology. See
[`pyqcu-cuda/SKILL.md`](../pyqcu-cuda/SKILL.md#cuda-production-topology).

## Files

| File | Purpose |
|------|---------|
| `pyqcu/torch/dslash/_wilson.py` | Wilson hopping term D_w: spatial derivative with γ_μ matrices and parallel transport. Has per-module `force_use_npu` flag. |
| `pyqcu/torch/dslash/_clover.py` | Clover term (chromo-magnetic field strength F_{μν} contribution). Four-plaquette clover construction with MPI boundary exchange. |
| `pyqcu/torch/dslash/_operator.py` | Composed Dirac operator = hopping + sitting, with even-odd preconditioning, coarse-grid Galerkin projection, and MPI halo exchange. |
| `pyqcu/torch/dslash/_adapter.py` | `TorchLinearOperator`: full/Schur protocol view and γ5-Hermitian adjoint. |

Top-level `pyqcu.dslash` is a compatibility facade only.

## Exported API

### Wilson (`_wilson.py`)

| Function | Purpose |
|----------|---------|
| `give_wilson(src, U, kappa, u_0, with_I, verbose)` | Full Wilson operator D_w = I − κ/u_0 · Σ_μ [(1−γ_μ)U_μ δ_{x+μ,y} + (1+γ_μ)U^†_{x−μ,μ} δ_{x−μ,y}] |
| `give_wilson_eo(src_o, U_eo, kappa, u_0, verbose)` | Even-odd Wilson (even dest from odd src) |
| `give_wilson_oe(src_e, U_eo, kappa, u_0, verbose)` | Odd-even Wilson (odd dest from even src) |
| `give_hopping_plus(ward, U, kappa, u_0, verbose)` | Directional hopping matrix M_μ^+ = −κ/u_0 · (I−γ_μ) ⊗ U_μ, shape `[12, 12, Lx, Ly, Lz, Lt]` |
| `give_hopping_minus(ward, U, U_head, kappa, u_0, verbose)` | Directional hopping matrix M_μ^- = −κ/u_0 · (I+γ_μ) ⊗ U^†_{x−μ,μ}, with halo exchange via `U_head` |
| `give_wilson_plus(ward, src, hopping, src_tail, parity, verbose)` | Apply hopping_plus to src: einsum("Eexyzt,exyzt→Exyzt", M_plus, rolled_src). Handles MPI `src_tail` boundary and parity masking. |
| `give_wilson_minus(ward, src, hopping, src_head, parity, verbose)` | Apply hopping_minus to src: einsum("Eexyzt,exyzt→Exyzt", M_minus, rolled_src). Handles MPI `src_head` boundary and parity masking. |

The eo/oe variants use `ward_p_keys` (x, y, z, t_p) — the `t_p` direction handles parity-split temporal hopping with even/odd masks.

### Clover (`_clover.py`)

| Function | Purpose |
|----------|---------|
| `make_clover(U, kappa, u_0, support_parallel, verbose, csw=1.0)` | Build clover term from four-plaquette F_{μν} construction with 12 shifted gauge links per μν pair. Returns `[4,3,4,3,Lx,Ly,Lz,Lt]`; `csw` follows the PyQUDA/QUDA convention. |
| `add_I(clover_term, verbose)` | Add identity: M = I + clover_term. Reshapes to `[12,12,N]`, adds I, reshapes back. |
| `cut_I(clover_term, verbose)` | Remove identity: M = clover_term − I |
| `inverse(clover_term, verbose)` | Batched 12×12 matrix inversion via `torch.linalg.inv` (NOT per-site loop!) |
| `give_clover(src, clover_term, verbose)` | Apply clover term: einsum("SCscxyzt,scxyzt→SCxyzt", clover, src) |
| `give_clover_ee(src_e, clover_e)` | Even-even clover application (delegates to `give_clover`) |
| `give_clover_oo(src_o, clover_o)` | Odd-odd clover application (delegates to `give_clover`) |

**Clover coefficient:** Uses `_clover_factor = −0.125 · c_sw · κ/u_0`.
The default `c_sw=1` matches the existing QUDA differential anchor; `c_sw=0`
is a valid pure-Wilson request and must not be used as a sentinel.

When `support_parallel=True`, `make_clover` performs MPI halo exchange for all 4 corners and edges of each μν plaquette (head, tail, head-tail, head-head, tail-tail).

### Operator (`_operator.py`)

`TorchLinearOperator(fine_operator, mode="full"|"schur")` is the public
`pyqcu.api.LinearOperator` adapter. Full mode preserves the input
`[4,3,...]`/`[12,...]` layout; Schur mode acts on compact odd parity. The
adapter uses `D† = γ5 D γ5` and does not claim an HPD CG operator.

Three classes compose the Dirac operator:

#### `hopping` class
- **Init:** Precomputes `M_plus_list[4]` and `M_minus_list[4]` via `give_hopping_plus`/`give_hopping_minus`. Performs MPI halo exchange for gauge field boundaries at init time. If `support_parity=True`, also splits into even/odd sub-blocks (`M_e_plus_list`, `M_o_plus_list`, etc.).
- **`matvec_plus(ward, src)` / `matvec_minus(ward, src)`:** Apply directional hopping with MPI halo exchange for fermion boundaries (send head to minus rank, receive tail from plus rank, and vice versa).
- **`matvec(src)`:** Sum over all 4 directions: Σ_μ (matvec_plus(μ) + matvec_minus(μ))

#### `sitting` class
- **Init:** Takes `clover_term` (can be None for pure Wilson). Adds I to get M = I + T. If `support_parity=True`, splits M into even/odd (`M_e`, `M_o`) and optionally precomputes inverses (`M_e_inv`, `M_o_inv`) unless provided externally.
- **`matvec(src)`:** Apply sitting term. If `clover_term is None`, returns `src` unchanged (identity).

#### `operator` class
- **Init:** Creates `hopping` and `sitting` instances. If `fine_hopping`, `fine_sitting`, and `local_ortho_null_vecs` are provided, builds a coarse-grid operator via Galerkin projection P^T D_fine P.
- **`matvec(src)`:** hopping.matvec + sitting.matvec. Auto-detects `[4,3,...]` vs `[12,...]` layout.
- **`matvec_eo(src_o)`:** Even-dest from odd-src hopping (used in preconditioned solves)
- **`matvec_oe(src_e)`:** Odd-dest from even-src hopping
- **`matvec_ee(src_e)` / `matvec_oo(src_o)`:** Even/odd sitting application
- **`matvec_ee_inv(src_e)` / `matvec_oo_inv(src_o)`:** Even/odd sitting inverse
- **`matvec_parity(src_o)`:** Parity-preconditioned operator: M_oo − M_oe · M_ee^{-1} · M_eo
- **`matvec_parity4fermion(fermion_in_o)`:** Same but auto-reshapes `[4,3,...]` ↔ `[12,...]`
- **`give_b_parity(b_e, b_o)`:** Preconditioned RHS: −M_oe · M_ee^{-1} · b_e + b_o
- **`give_x_e(b_e, x_o)`:** Recover even solution: M_ee^{-1} · (b_e − M_eo · x_o)
- **`matvec_eeo(src_e, src_o)` / `matvec_oeo(src_e, src_o)`:** Combined e→e+o→e and e→o+o→o
- **`matvec_all(src)`:** Full operator via parity-split/recombine: split src, apply eeo+oeo, recombine

**MPI halo exchange** in `matvec_eo`/`matvec_oe` is guarded by `grid_size[ward] != 1` — no MPI overhead for single-process directions.

## Coarse-Grid Operator (Galerkin Projection)

When `fine_hopping`, `fine_sitting`, and `local_ortho_null_vecs` are all provided, the operator builds a coarse-grid operator via P^T D_fine P:

1. For each null-space basis vector `e` and each direction `ward`:
   - Prolong a delta-source from coarse to fine grid
   - Apply the fine hopping operator (plus and minus directions)
   - Restrict the result back to coarse grid
   - Even/odd separation uses step=2 along the current direction
2. Also project the fine sitting operator: prolong → sitting.matvec → restrict

## Scalar parameter device consistency

`kappa` and `u_0` are scalars, but their defaults stay on CPU while callers usually
move only `kappa` to the field device. Dividing the tensors directly raises
`RuntimeError: Tensor on device cpu is not on the expected device <device>!`,
independent of lattice size, MPI grid or precision.

Always convert each scalar before dividing:

```python
_factor = float(kappa) / float(u_0)                  # Wilson hopping: -kappa/u_0
_coeff = (float(kappa) / float(u_0)) * float(csw)    # Clover: -0.125*csw*kappa/u_0
```

Both conversions happen once per call, so there is no per-site cost; do not write
the result back into a tensor. `None` keeps the existing semantics: Wilson-family
functions fall back to `1.0`, `make_clover` raises. Applies to `give_wilson`,
`give_wilson_eo`, `give_wilson_oe`, `give_hopping_plus`, `give_hopping_minus` and
`make_clover`. Source: `docs/torch_backend_layout.md`.

## Anti-Patterns

- **Never** divide `kappa` by `u_0` as tensors; convert each to `float` first (see above)
- **Never** use `self.sitting` (an object) as a truthy check; use `self.sitting.clover_term is not None`
- **Never** loop `torch.linalg.inv` per-site; use batched inversion (permute to batch dim, invert all at once, permute back)
- **Never** add `MPI.Barrier()` before/after blocking `Sendrecv` — it's redundant and slows down execution

## 四方向边界相位（Torch 4D，2026-12-03 实测通过）

### API

`pyqcu.torch.dslash._wilson.give_wilson(...)` 与 `_operator.operator.__init__`
都接受两个等价参数：

```python
give_wilson(src, U, kappa=k, boundary_phase=[1, 1, 1, -1])
give_wilson(src, U, kappa=k, t_boundary=-1)      # 等价写法
```

解析函数 `normalize_boundary_phase(boundary_phase, t_boundary)`（`_wilson.py:10`）
把两者统一成 4 元组，**采用 QUDA/MILC 的 `boundary_phase[4]` 约定**：
一维对应一个方向 `(x, y, z, t)`，`-1` 表示**全局**反周期。

```python
normalize_boundary_phase(None)            -> (1.0, 1.0, 1.0, 1.0)
normalize_boundary_phase([1,1,1,-1])      -> (1.0, 1.0, 1.0, -1.0)
normalize_boundary_phase(None, -1)        -> (1.0, 1.0, 1.0, -1.0)
```

### 实测（`4^4×8`，单位 gauge，c64）

| 判据 | 结果 | 判定 |
|---|---|---|
| V1 默认 与 `t_boundary=+1` 逐位相同 | `0.0` | 默认路径不变 ✓ |
| V2 `t_boundary=-1` 改变结果 | `0.9011` | 相位生效 ✓ |
| V3 `t_boundary=-1` == `boundary_phase=[1,1,1,-1]` | `0.0` | 两种写法等价 ✓ |
| V4 全反周期 `[-1,-1,-1,-1]` | `1.8864` | 各方向独立 ✓ |
| **V5 零模判据** | 周期 `‖Dψ‖=0.0`<br>反周期 `‖Dψ‖=0.25` | **通过** ✓ |

**V5 是最硬的判据**：单位 gauge 下常数旋量在**周期**边界是精确零模（`‖Dψ‖ = 0`），
反周期时非零。不依赖任何参考实现。

### 与 KUPL 的一致性

KUPL 侧用环境变量 `KUPL_BOUNDARY_PHASE="px,py,pz,pt"`，Torch 侧用函数参数，
**语义相同**（都是全局反周期）。两者都用 V5 零模判据验证过。

### 注意

- `boundary_phase` 与 `t_boundary` 同时给出且矛盾时会抛错（由
  `normalize_boundary_phase` 校验），不会静默覆盖。
- 相位只作用于**全局**边界；MPI 分域时的 rank 间 hop 不受影响。

## 顶层四段式生产门面（2026-12-20）

- `pyqcu.matvec` / `dirac_matvec`（`pyqcu/_matvec.py`）：列表接口
  `local_fermion_out_list_in_SCxyzt` / `local_fermion_in_list_in_SCxyzt`、gauge
  `local_gauge_in_CCDxyzt`、`whole_lat_size`、`grid_size`、`matvec_batch`（整除列表长度）、
  `backend="torch"|"cuda"|"kupl"`、`mass/csw/kappa/u_0/boundary_phase|t_boundary`；
  `give/init/run/end`，可变列表按引用读取；torch 批走 `matvec_batch` 融合路径，原生
  cuda/kupl 走 parity-compact `[2,4,3,X,Y,Z,T/2]` 的 `applyCloverDiracQcu`（KUPL 新薄
  ABI 封装复用 `LatticeSet::clover_full_apply`，不新增内核；原生要求偶 local extent、
  `u_0==1`）。8³×16 c128 与 QUDA `MatQuda(KAPPA)` 对照原始相对差约 `6e-16`（三端）。
- `pyqcu.laplace_matvec`（`pyqcu/_laplace_matvec.py`）：场 `[3,x,y,z]`、gauge
  `[3,3,3,x,y,z]`，三端可选；torch 批 einsum+三轴 MPI halo 与可选空间相位，原生走
  `NativeLaplacianSession`（周期）；`matvec_batch` 整除列表长度。与 QUDA
  `GaugeDirac.laplace` 对照满足 `PyQCU L = 6 × QUDA M`，相对差约 `1e-16`。
- `pyqcu.laplace_eigen`（`pyqcu/_laplace_eigen.py`）：多 batch 输出
  `local_laplace_eigen_out_list_in_ECxyz`（`[n_conv,3,x,y,z]` 或逐场 `[3,x,y,z]` 列表，
  eigen 最快）、三端、全局 MPI Lanczos + 全重正交 + 显式 deflation + 原算符真残差；
  参数 `laplace_eigen_batch`、`n_conv/ncv/tol/atol/spectrum/max_iter/seed/v0`。
  8³×16 c128 与 QUDA `eigensolveQuda` 本征值相对差 `2.2e-13`、本征矢 QUDA 算子残差
  `4.4e-16`（三端一致；注意 QuDA 本征值乘 6 后才等于 PyQCU 的 λ）。

对照 runner：`pyqcu/testing/quda/compare_new_facades.py`（prepare/qcu/quda/compare
角色，spin-basis 用 `data/tmp/quda-pyqcu/t_dir_V_correct.json`）。测试：
`pyqcu/testing/python/test_matvec_facade.py`、`test_laplace_facades.py`。

## 2026-12-20 根辅助函数扩展与原生优化

- 根 lazy 生产辅助函数由 20 扩到 87（`pyqcu/production.py`，详见
  `docs/mrhs_shared_setup.md`）：新增几何/rank、QDP/SciDAC/PyQUDA parity 布局互转、
  LIME/NPY/HDF5 读写、eigen `CXYZ↔Cxyz`/`ECxyz`、空间规范场切片、点/墙/随机/本征源、
  旋量基 V/动量模式与相位/γ/边界相位/范数/相对误差/文件摘要、SSEN/TSSEE/12SC 读取；
  全部带 `_in_<layout>` 且不依赖 `pyqcu.testing`/CuPy。
- `tools.oooxyzt2poooxyzt`/`poooxyzt2oooxyzt` 增加棋盘掩码缓存与 `out=` 复用；
  `pyqcu.matvec` 原生端复用源/目标 compact scratch 并直接回写连续 output 张量；
  `NativeLaplacianSession.matvec_into` 去除 clone+copy，`pyqcu.laplace_matvec` 原生端
  直接写入输出。
- `pyqcu.laplace_eigen` `_solve_batch` 的批量正交化在单 rank 保持 Torch 张量内积
  （不再每步 D2H→NumPy），MPI 路径仍在宿主 allreduce。
- CUDA 内核边界修复（`cpp/cuda/qcu/src/clover_dslash_{single,multi}.cu`）：`make_clover`,
  `make_clover_all`, `inverse_clover`, `give_clover*`, `give_clover_subtract*`,
  `give_clover_inv_subtract*` 增加 `if (idx >= lat_xyzt) return;`。此前 local 体积不是
  256 倍数时尾部线程越界写，导致 4-rank 小格 CUDA `matvec` 相对差 ~0.93（4³×8 grid
  2×2×1×1 local=(2,2,4,8)）；修复后同配置 4-rank 三端全 PASS，CUDA `matvec` 对 torch
  相对差 ~2e-16。库重建后 sha256 `ce2399799b6dfb99...`（worktree/main 同步记录）。
