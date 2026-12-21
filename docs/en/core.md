# Core Features

The production body of PyQCU is the native `cuda-qcu` (NVIDIA GPU / Hygon
DCU) and `kupl-qcu` (x86_64/aarch64 CPU) implementation behind the root
shortcuts. All examples use rank-local tensors and the uniform
`give -> init -> run -> end` lifecycle.

## `pyqcu.mrhs` — production solver

`pyqcu.mrhs` (alias `pyqcu.dirac_mrhs`) solves Clover Dirac systems on a
4D lattice. Required inputs:

- `local_fermion_out_list_in_SCxyzt`, `local_fermion_in_list_in_SCxyzt`:
  non-empty lists of rank-local `[4,3,x,y,z,t]` tensors (complex64 or
  complex128, matching the backend device);
- `local_gauge_in_CCDxyzt`: rank-local gauge `[3,3,4,x,y,z,t]`;
- `whole_lat_size`, `grid_size`: global extent and MPI process grid.

Key production options:

| Option | Meaning |
|---|---|
| `backend` | `"cuda"` (alias `"dcu"`) or `"kupl"` (production); `"torch"` reference |
| `solver` / `levels` | `"multigrid"` with `levels=2` real Legacy-MG; `"bicgstab"` with `levels=1` standalone Clover BiCGStab |
| `mass` / `kappa`, `csw`, `u_0` | Dirac operator parameters (`kappa = 1/(2 mass + 8)` when `kappa` is omitted) |
| `boundary_phase` or `t_boundary` | four-direction ±1 phases or temporal boundary sign |
| `atol`, `acceptance_atol`, `max_iter` | solver target and independent acceptance gate |
| `mrhs_batch` | list length divisor; `>1` opens one shared setup per group and enables native fused multi-RHS when supported |
| `dof`, `mg_grid`, `min_size`, `nv_iters`, `nv_tol`, `seed` | Legacy-MG null space and hierarchy geometry |
| `outer`, `smoother`, `mu_pre`, `mu_post`, `restart`, `coarse_max_iter`, `coarse_tol_factor` | outer Krylov and smoothing/coarse controls |
| `mixed_precision` | standalone c128/c64 mixed BiCGStab when `levels=1` |

Production MG configurations:

- real Legacy-MG: `solver="multigrid", levels=2, dof=(12, 12),
  mg_grid=(2, 2, 2, 2), outer="fgmres", smoother="mr", mu_pre=0, mu_post=20,
  restart=5, coarse_max_iter=8, coarse_tol_factor=1e5`;
- mixed coarse hierarchy: set `PYQCU_MG_COARSE_C64=1` (c128 fine + c64 coarse);
  add `PYQCU_MG_FINE64=1` for the c64 fine smoother mirror;
- shared-setup multi-RHS: pass `mrhs_batch=B` and `B` rank-local source/output
  pairs; `last_report` records `native_multi_rhs_kernel`,
  `fused_multi_rhs_kernel`, `native_multi_rhs_scope`, per-source `iterations`,
  `relative_residual` and `converged`;
- multi-rank: run one process per MPI rank/device with
  `prod(grid_size) == MPI size`; `cuda-qcu` requires one device per rank, and
  both native backends support fused multi-RHS on multi-rank grids.

`pyqcu.mrhs` never uses a hidden MG cache in production: level-2 assets are
built in-run unless explicitly passed via `coarse_assets`/`coarse_cache`.
Check `report["sources"][i]["converged"]` and recompute the true residual with
`pyqcu.matvec` before publishing a solution.

## `pyqcu.matvec` — full Wilson-Clover dslash

`pyqcu.matvec` applies the complete Clover Dirac operator
`(I + T) - (kappa / u_0) D` to a list of rank-local `[4,3,x,y,z,t]` fields.
Use `backend="cuda"` on DCU/GPU tensors or `backend="kupl"` on CPU tensors;
`matvec_batch` divides the list length. `mass`/`kappa`, `csw`, `u_0`,
`boundary_phase`/`t_boundary`, `whole_lat_size` and `grid_size` define the
operator identity.

```python
# docs-skip: requires the native KUPL/CUDA library and matching device tensors
import torch
import pyqcu

lat = (8, 8, 8, 16)
grid = (1, 1, 1, 1)
gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
for direction in range(4):
    for color in range(3):
        gauge[color, color, direction] = 1.0   # replace with rank-local gauge
field = torch.randn((4, 3, *lat), dtype=torch.complex128)
images = [torch.zeros_like(field)]
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=images,
    local_fermion_in_list_in_SCxyzt=[field],
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat, grid_size=grid,
    matvec_batch=1, backend="kupl",   # or backend="cuda"
    mass=-0.277, csw=1.160920226, t_boundary=-1,
)
operator.init()
operator.run()
operator.end()
assert bool(torch.isfinite(images[0]).all())
```

## `pyqcu.stout_smear` — gauge smearing

`pyqcu.stout_smear` smears a list of rank-local `[3,3,4,x,y,z,t]` gauge
fields with `nstep`, `rho`, `dir_ignore` (4 = four-dimensional, 0..3 = ignore
one direction) and `staple_convention` (`"quda"` default or `"legacy"`).
`stout_smear_batch` divides the list length.

```python
# docs-skip: requires the native KUPL/CUDA library and matching device tensors
smeared = [torch.zeros_like(gauge)]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=[gauge],
    whole_lat_size=lat, grid_size=grid,
    stout_smear_batch=1, backend="kupl",   # or backend="cuda"
    nstep=1, rho=0.125, dir_ignore=4,
)
smear.init()
smear.run()
smear.end()
assert bool(torch.isfinite(smeared[0]).all())
```

## `pyqcu.laplace_matvec` — 3D covariant Laplacian

`pyqcu.laplace_matvec` applies the 3D gauge-covariant Laplacian to rank-local
`[3,x,y,z]` color fields with spatial gauge `[3,3,3,x,y,z]`.
`whole_lat_size` is 3D (or 4D with `grid_size[3] == 1`). The same
`boundary_phase`/`t_boundary` convention applies.

```python
# docs-skip: requires the native KUPL/CUDA library and matching device tensors
lat3 = (8, 8, 8)
gauge3 = torch.zeros((3, 3, 3, *lat3), dtype=torch.complex128)
for direction in range(3):
    for color in range(3):
        gauge3[color, color, direction] = 1.0
color_field = torch.randn((3, *lat3), dtype=torch.complex128)
lap_out = [torch.zeros_like(color_field)]
lap = pyqcu.laplace_matvec().give(
    local_fermion_out_list_in_Cxyz=lap_out,
    local_fermion_in_list_in_Cxyz=[color_field],
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="kupl",   # or backend="cuda"
    boundary_phase=(1, 1, 1, 1),
)
lap.init()
lap.run()
lap.end()
assert bool(torch.isfinite(lap_out[0]).all())
```

## `pyqcu.laplace_eigen` — Laplacian eigenpairs

`pyqcu.laplace_eigen` computes the lowest (or configured spectrum)
eigenpairs of the same 3D covariant Laplacian. Outputs are preallocated
rank-local `[n_conv,3,x,y,z]` (or `[3,x,y,z]`) tensors in
`local_laplace_eigen_out_list_in_ECxyz`; optional initial vectors go in
`local_laplace_eigen_in_list_in_Cxyz`. Controls include `n_conv`, `ncv`,
`tol`, `atol`, `spectrum`, `max_iter`, `deflation_shift`, `seed` and
`boundary_phase`. `last_report` contains per-batch eigenvalues, true residuals
and `converged`.

```python
# docs-skip: requires the native KUPL/CUDA library and matching device tensors
eigen_out = [torch.zeros((2, 3, *lat3), dtype=torch.complex128)]
eigen = pyqcu.laplace_eigen().give(
    local_laplace_eigen_out_list_in_ECxyz=eigen_out,
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=(1, 1, 1, 1),
    laplace_eigen_batch=1, backend="kupl",   # or backend="cuda"
    n_conv=2, ncv=16, tol=1e-8, atol=1e-8,
    spectrum="lowest", max_iter=200, seed=42,
    boundary_phase=(1, 1, 1, 1),
)
eigen.init()
eigen.run()
eigen.end()
assert eigen.last_report["converged"] is True
```

## Production topology and mixed precision

- **One process, one rank, one device.** Use MPI for multi-rank runs; never
  create multiple GPU/DCU workers inside one Python process for a single
  solve.
- **cuda-qcu** runs on NVIDIA GPU or Hygon DCU through the C++ CUDA/DCU
  kernels; choose the device as `torch.device("cuda", local_rank)` and set
  `SLURM_LOCALID` or the scheduler equivalent.
- **kupl-qcu** runs on CPU through independent C++17 MPI+OpenMP code; control
  threads with `OMP_NUM_THREADS` / `KUPL_OMP_THREADS` and avoid
  oversubscription.
- **Mixed precision** is opt-in: `mixed_precision=True` selects standalone
  c128/c64 mixed BiCGStab for `levels=1`; `PYQCU_MG_COARSE_C64=1` selects
  c128-fine/c64-coarse Legacy-MG and `PYQCU_MG_FINE64=1` enables the c64 fine
  smoother mirror. Both native backends implement the same fused multi-RHS
  path for multi-rank mixed/fine64 MG.
- **Fail closed:** wrong dtype/device, odd local extents for parity layouts,
  `*_batch` not dividing the list, or `prod(grid_size) != MPI size` raise
  instead of silently falling back to another precision or device.
