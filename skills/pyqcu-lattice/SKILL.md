---
name: pyqcu-lattice
description: 当任务涉及 pyqcu.lattice、gamma/Gell-Mann、SU(3) 检查、规范场生成或 Ward 索引时使用。
---
# pyqcu.lattice

Lattice QCD fundamentals: gamma matrices, Gell-Mann matrices, SU(3) group utilities, and gauge field generation.

## Module-level Data (computed at import time, on CPU, complex64)

- **`gamma`** — 4×4×4 gamma matrices γ₀, γ₁, γ₂, γ₃ in the Dirac-Pauli representation (γ₀ anti-hermitian, γ_i hermitian). Shape `[4, 4, 4]`.
- **`gamma_5`** — γ₅ = γ₀γ₁γ₂γ₃. Shape `[4, 4]`.
- **`gamma_gamma`** — six γ_μ γ_ν products: [γ_x,γ_y], [γ_x,γ_z], [γ_x,γ_t], [γ_y,γ_z], [γ_y,γ_t], [γ_z,γ_t]. Shape `[6, 4, 4]`. Used as σ_{μν} matrices in the clover term.
- **`I`** — 4×4 identity matrix (complex64)
- **`minus_I`** — −I (precomputed)
- **`gell_mann`** — eight Gell-Mann matrices λ₁…λ₈ (SU(3) generators, traceless hermitian). Shape `[8, 3, 3]`. λ₁,λ₄,λ₆ are real; λ₂,λ₅,λ₇ are i×real.

## Ward Index Convention

Ward indices use **negative indexing** because spacetime dimensions are always the last four axes (`...xyzt` layout):

```python
wards['x'] = -4    # last 4th axis
wards['y'] = -3    # last 3rd axis
wards['z'] = -2    # last 2nd axis
wards['t'] = -1    # last axis
wards['t_p'] = -1  # parity-split temporal (same index as t)
```

This makes indexing robust regardless of prefix dimensions (spin, color, parity, etc.).

### Ward key lists
- **`ward_keys`** = `['x', 'y', 'z', 't']` — standard 4D directions
- **`ward_p_keys`** = `['x', 'y', 'z', 't_p']` — parity-aware (t_p for temporal with even/odd mask)
- **`ward_ward_keys`** = `['xy', 'xz', 'xt', 'yz', 'yt', 'zt']` — 6 plane directions for clover

### Ward mapping for gamma_gamma indexing
```python
ward_wards['xy'] = {'mu': -4, 'nu': -3, 'ward': -6}  # gamma_gamma index 0
ward_wards['xz'] = {'mu': -4, 'nu': -2, 'ward': -5}  # gamma_gamma index 1
# ... etc.
```

## 边界条件与周期性（2026-12-02 核实：PyQCU 无方向性相位）

### 现状：纯周期，无任何边界相位

全库检索结论（已逐条复核）：

| 检索 | 结果 |
|---|---|
| `grep -rn "boundary_phase"` | **0 命中** |
| `grep -rn "ANTI_PERIODIC"` | **0 命中** |
| 非测试源码中 `antiperiodic\|anti_periodic` | **0 命中** |

带 "anti_periodic" 的只出现在测试脚本里，且语义都是"PyQCU 没有这个功能"：
`pyqcu/testing/pyquda/run_pyquda.py:29`（"LatticeInfo 默认 t_boundary=+1，
与 PyQCU 的周期 T 边界一致"）、`pyqcu/testing/quda/test_pion_c2.py:62`
（"QCU C++ 后端时间方向为周期边界，故 QUDA 默认 t_boundary=+1"）、
`testing/quda/benchmark_quda_lime_mpi.py:1144`、`simple/quda_bistabcg.py:200`
（显式 `anti_periodic_t=False`）。

默认纯周期的四条证据：
- CUDA 卷绕宏无相位（`cpp/cuda/qcu/include/define.h:317-323`）：
  `move_backward_t`/`move_forward_t` 只是 `(-1 + (t==0)*lat_t)` 与 `(1 - (t==lat_t-1)*lat_t)`，
  **不乘 -1**；`wilson_dslash.cu:1339` 的 `add_dest_t(..., (move==lat_t-1))` 只切奇偶。
- KUPL halo 用 `(coord ± 1 + grid) % grid`（`lattice_geometry.cpp:98-107`），周期环面。
- torch roll 是纯周期：`_mpi_roll.py:1` docstring 即 "periodic roll"；
  `pyqcu/cann/__init__.py:102` 回落到 `torch.roll`。
- smear 不涉及：Wuppertal 只做空间 3 方向（`_wuppertal.py:70-73` `wards=[-4,-3,-2]`）。

### 物理约定：`t_boundary = -1` 与 `[1,1,1,-1]` 是同一件事

- **QUDA 只支持时间方向**：`include/enum_quda.h:54-58`
  `QUDA_ANTI_PERIODIC_T = -1, QUDA_PERIODIC_T = 1`，两个值，名字里的 `T` 是 temporal，
  不是泛指。没有四方向相位接口。
- 相位施加点：`include/gauge_field_order.h:1129-1155` 的 `timeBoundary()`，
  在 `!shifted && idx >= lastTimeSliceBound` 时返回 `isLastTimeSlice ? tBoundary : scale`
  ——即乘在**最后一个时间片的那条时间 link** 上。调用点 `:1222`（实数）、`:1391-1401`（复数版）。
- 只在 `reconstruct=12/13` 生效；`reconstruct=18` 时 `Unpack` 不缩放
  （`gauge_field_order.h:1100-1108`），**不受 t_boundary 影响**。
- `[1,1,1,-1]` 是 **MILC 接口的四方向惯例**（`include/quda_milc_interface.h:44`
  `double boundary_phase[4]`），进入 QUDA 后仍只映射到时间方向。
  `refer/sush/README.md:30` 的 `t_boundary=-1` 是同一语义的单值写法。
  **空间三个分量必须恒为 +1**。

### ABI 约束（引入相位时的硬门槛）

| 数组 | 尺寸 | 最后占用槽 | 空闲 |
|---|---|---|---|
| `params` (int32) | 58 | 57 (`_MG_USE_INIT_GUESS_`) | **0** |
| `argv` (float) | 8 | 7 (`_CSW_`) | **0** |
| `set_ptrs` (int64) | 100 | 宏区 30–46 / 60–79 / 80 / 99 | **无安全整数区（见下）** |

**⚠️ `set_ptrs[81..98]` 不是空闲区——这是 2026-12-02 巡查推翻的错误结论。**

`cpp/kupl/qcu/src/lattice_clover_multigrid.cpp:1810` 的层数上限是
`num_levels > 1 + (kSetPtrsSize - kSetPtrsCoarseBase) / 4` = `1 + (100-30)/4` = **18 层**，
每层用 `kSetPtrsCoarseBase + 4*(level-1)`（`:334`、`:1814`）写 quartet。
即 `30 + 4*17 = 98` 是最后一层的末槽：**MG 粗层资产可合法占用 30..98 的每一格**。

因此 transition 13 写 `[82..85]`、transition 14 写 `[86..89]`……与"81..84 给边界相位"直接冲突。
字面量 grep 之所以看不到 `81`，是因为下标是**运行时算出来的**，不是硬编码常量。

Strict 侧另有 `60..79`（`_SET_PTRS_STRICT_COARSE_BASE_` + stride 4）与 `80`（hierarchy）已硬占。

**结论：不能把边界相位塞进 `set_ptrs` 的任何 30..99 槽。** 正确做法是把 `num_levels` 上限
与相位槽放在同一张常量表里一起约束（例如先收紧 MG 层数上限腾出确定区间，或改用 `params`
以外的新增通道如环境变量/独立小张量），并加 `static_assert` 锁 ABI。

`cpp/kupl/qcu/src/backend.cpp:36-37,68-69` **写死拷贝 58 int + 8 float**，
扩 params 是全局 ABI 改动；`lattice_solver.cpp:84-85` 已记录过这件事，
`:118` 的 `nv_builder_code()` 是"无空槽就用环境变量"的先例。
`set_ptrs[81..98]` 经字面量实测（全库只用到 `0 1 29 60 62 63 80 99 100 109`）
确认未被认领，是安全区。


### `set_ptrs` 通道为何是 INACTIVE：证据链（2026-12-03 完整核实）

这不是"漏了一行"，而是**通道在三个环节都被有意或无意截断**：

| 环节 | 位置 | 现状 |
|---|---|---|
| 1. `applyInitQcu` 拿到 `_set_ptrs` | `apply_init.cpp:12` | ✅ 收到，并转成 `table`（`:24`） |
| 2. `register_lattice_set` 收到 `set_ptrs` | `lattice_cpu.cpp:862` | ✅ 收到，用于 registry 的 key |
| 3. **`make_lattice_set(params, argv)`** | `lattice_cpu.cpp:864` | ❌ **丢弃 `set_ptrs`** |
| 4. `LatticeSet` 构造 | `backend.cpp:17` | ❌ 签名只有 `(params, argv)` |
| 5. `make_geometry(params)` | `backend.cpp:34` | ❌ 只传 `params` |

即：`applyInitQcu` → registry 拿到了表，但**构造 `LatticeSet` 时表被丢掉了**，
所以 `make_geometry` 永远看到 `set_ptrs == nullptr`。

**要打通需要改 3 处签名**（`make_lattice_set`、`create_lattice_set<T>`、
`LatticeSet` 构造），属连锁改动；当前实现选择**不打通**，只保留环境变量通道。

### 因此：环境变量是唯一生效通道，且它是完整的

`lattice_geometry.cpp:33-69` 的 `read_boundary_phase()` 优先级：
`set_ptrs[81..84]`（当前恒为 nullptr，永不生效）→ **`KUPL_BOUNDARY_PHASE="px,py,pz,pt"`** → 全 +1。

实测（`data/tmp/quda-pyqcu/test_boundary_phase.py --precision c64`，11/12 PASS）：

```
V1b: periodic vs numpy reference           rel=9.543e-08   PASS
V2 : p_t=-1 changes result                 max|diff|=9.061  PASS
V2b: p_t=-1 vs QUDA-style negated last-t   rel=9.362e-08   PASS
V2c-x/y/z: 各空间方向独立生效              rel≈9.4e-08     PASS
V3 : 4D Wilson, 单位 gauge, 常数旋量
     ‖Dψ‖_periodic=0.0000  ‖Dψ‖_anti_t=2.8284             PASS
V4 : gamma5-厄米性 p_t=-1                  rel=2.274e-07   PASS
V5 : 全反周期 vs 全取负link                rel=9.452e-08   PASS
V1 : NOT RUN（缺 --baseline-library）       ——            FAIL(非缺陷)
```

**V3 是最硬的判据**：4D 无质量 Wilson 算符在单位 gauge 下，
周期边界时常数旋量是**精确零模**（`‖Dψ‖ = 0`），反周期时 `‖Dψ‖ = 2.8284`。
这条不依赖任何参考实现，纯解析。

### 引入相位的最小设计（推荐候选）

**在几何层加 `boundary_phase[4]`**（KUPL 侧已实现，见 `lattice_geometry.h` 的
`boundary_phase` / `boundary_phase_trivial()` / `phase_sign()`）：

> **当前状态：INACTIVE。** `backend.cpp:34` 调用的是 `make_geometry(params)`，
> 从不把 `set_ptrs` 表传进 `LatticeSet` 构造，所以几何层的相位恒为全 +1。
> 唯一生效通道是环境变量 `KUPL_BOUNDARY_PHASE="px,py,pz,pt"`。
>
> **已发现并需先解决的问题**：若把 `set_ptrs` 接进来，`[81..84]` 会与 MG 粗层资产冲突
> （见上表说明）。所以"一行 plumbing"这条路**不成立**，必须先解决槽位冲突。
- 落点 `cpp/kupl/qcu/include/kupl/lattice_geometry.h:22-40`（`struct LatticeGeometry`，
  已有 `bool laplacian` 可作模板）+ 填充点 `lattice_geometry.cpp:10` 的 `make_geometry()`。
- 消费点只需两处 t-hop 累加器：`lattice_wilson_dslash.cpp:663-675` 与
  `:1434`/`:1475` 的 `compute_dslash_boundary*`。Wilson/Clover/BiCGStab/CG/MG 全部
  dslash 变体都汇聚于此。
- 优点：零 params ABI 改动；缺点：`set_ptrs` 需在 Python 侧写入打包值。

不要改 CUDA 宏层（`define.h:317-323`）：每个 kernel 家族各自展开时间回绕
（`clover_dslash_multi.cu:75-123`、`clover_dslash_comm.cu:167/338/456/514/520`、
`wilson_dslash.cu:530/1235/1339/1344`），实际要改十余处。

### 黄金判据：零模是否消失（最廉价，不依赖求解器）

周期边界下 3D Laplacian 的常数色向量是**精确零模**（`λ = 0`）；反周期下严格为正，
且随 `L_t` 按 `1/L_t²` 缩放。一维近似：

| L_t | 周期 λ_min | 反周期 λ_min |
|---|---|---|
| 16 | 0 | 3.8429e-02 |
| 32 | 0 | 9.6305e-03 |
| 64 | 0 | 2.4091e-03 |
| 128 | 0 | 6.0236e-04 |

用法：单位规范场 + 常数源跑一次 Laplacian，周期下范数应 ≈0（机器精度），
反周期下明显非零。1 秒内可判定，适合作为回归门。

## Exported Functions

### `check_su3(U, tol=1e-3, verbose=True) → bool`

Verifies SU(3) properties of a gauge field:
1. **Unitarity:** U^H U ≈ I (uses `_torch.allclose` with `atol=tol`)
2. **Determinant:** det(U) ≈ 1 (uses raw `torch.linalg.det` — no NPU equivalent needed)
3. **Minor identities:** Each column is the cross product of the other two (with conjugation)

Returns `True` only if all three checks pass.

### `generate_gauge_field(U, sigma=0.1, seed=None, verbose=False) → torch.Tensor`

Generates random SU(3) gauge links via exponential map:
1. Sample 8 random Gaussian coefficients per site per direction
2. Form Hermitian matrix H = Σ_a c_a λ_a
3. Compute U = exp(i · σ · H) via `torch.matrix_exp`
4. Rearrange to `[3, 3, 4, Lx, Ly, Lz, Lt]` layout

Writes result in-place into `U`. Returns `U`.

### `give_support_multi() → bool`

Returns `True` if `MPI.COMM_WORLD.size > 1` (multi-process run).

## Data Layout

Gauge field `U`: shape `[3, 3, 4, Lx, Ly, Lz, Lt]` = `[color, color, direction, x, y, z, t]`

## Other Module-Level Data

In addition to the matrix data above, the module imports `mpi4py.MPI`, `pyqcu.cann as _torch`, and raw `torch` (for `torch.linalg.det` and `torch.matrix_exp` which have no NPU wrappers).
