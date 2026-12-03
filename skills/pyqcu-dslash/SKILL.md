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
