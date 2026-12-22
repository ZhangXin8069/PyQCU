# Core Features

The production body of PyQCU is the native `cuda-qcu` (NVIDIA GPU / Hygon
DCU) and `kupl-qcu` (x86_64/aarch64 CPU) implementation behind the root
shortcuts. All examples use rank-local tensors and the uniform
`give -> init -> run -> end` lifecycle. Every complete script starts with a
preset block (`backend`, `device`, `dtype`, `lat_size`, `grid_size`, `seed`,
`sigma`, `stout_*`, operator/solver options, ...); every gauge is generated
with `pyqcu.gauss_gauge` (or imported from LIME/HDF5) and always passes
through `pyqcu.stout_smear` before it is used as `gauge`.

## `pyqcu.mrhs` — production solver

`pyqcu.mrhs` (alias `pyqcu.dirac_mrhs`) solves Clover Dirac systems on a
4D lattice. Required inputs:

- `local_fermion_out_list_in_SCxyzt`, `local_fermion_in_list_in_SCxyzt`:
  non-empty lists of rank-local `[4,3,x,y,z,t]` tensors (complex64 or
  complex128, matching the backend device);
- `local_gauge_in_CCDxyzt`: rank-local gauge `[3,3,4,x,y,z,t]` (use the
  `pyqcu.stout_smear` output);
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

The Quick Start page contains the complete single-source production script.
Below is a complete shared-setup multi-RHS script (`mrhs_batch=2`) that also
generates its gauge with `pyqcu.gauss_gauge` and smears it with
`pyqcu.stout_smear`:

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "kupl"              # "kupl" (CPU), "cuda" (GPU/DCU), or "torch" (reference)
device = "cpu"                # "cpu" for kupl/torch; "cuda:0" for cuda
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)       # production L32 example: (32, 32, 32, 64)
grid_size = (1, 1, 1, 1)      # e.g. (1, 1, 1, 4) with 4 MPI ranks
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
source_site = (0, 0, 0, 0)
source_spin_colors = ((0, 0), (1, 1))   # two point sources, shared setup
mrhs_batch = 2
mass = 0.05
csw = 1.160920226
boundary_phase = (1, 1, 1, -1)
solver = "multigrid"          # "multigrid" (levels=2) or "bicgstab" (levels=1)
levels = 2 if solver == "multigrid" else 1
dof = (12, 12)
mg_grid = (2, 2, 2, 2)
outer = "fgmres"
smoother = "mr"
mu_pre = 0
mu_post = 20
restart = 5
coarse_max_iter = 8
coarse_tol_factor = 1e5
atol = 1e-5
acceptance_atol = 1e-4
max_iter = 500

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))

raw = [torch.zeros((3, 3, 4, *local_shape),
                   dtype=torch_dtype, device=device_obj)]
generator = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=1, backend=backend, seed=seed, sigma=sigma,
    dtype=dtype, device=device)
generator.init()
generator.run()
generator.end()
smeared = [torch.zeros_like(raw[0])]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=1, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear.end()
gauge = smeared[0]

sources = []
for spin, color in source_spin_colors:
    whole = pyqcu.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
        lat_size, source_site, spin=spin, color=color, dtype=dtype)
    local = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
        whole, whole_lat_size=lat_size, grid_size=grid_size, comm=comm)
    sources.append(
        torch.as_tensor(local, device=device_obj).to(torch_dtype).contiguous())
outputs = [torch.zeros_like(source) for source in sources]

problem = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=outputs,
    local_fermion_in_list_in_SCxyzt=sources,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    mrhs_batch=mrhs_batch, backend=backend,
    solver=solver, levels=levels, dof=dof, mg_grid=mg_grid,
    outer=outer, smoother=smoother, mu_pre=mu_pre, mu_post=mu_post,
    restart=restart, coarse_max_iter=coarse_max_iter,
    coarse_tol_factor=coarse_tol_factor,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    atol=atol, max_iter=max_iter, seed=seed,
    dtype=dtype, device=device)
problem.init()
problem.run()
report = dict(problem.last_report)
problem.end()
assert len(report["sources"]) == len(sources)
for row in report["sources"]:
    if backend != "torch":
        assert row["converged"] is True, row
    if solver == "multigrid" and row.get("preconditioner_gate_events") is not None:
        assert row["preconditioner_gate_events"] == 0, row

images = [torch.zeros_like(output) for output in outputs]
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=images,
    local_fermion_in_list_in_SCxyzt=outputs,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    matvec_batch=mrhs_batch, backend=backend,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    dtype=dtype, device=device)
operator.init()
operator.run()
operator.end()
for index, source in enumerate(sources):
    num = comm.allreduce(float(((images[index] - source).abs() ** 2).sum().item()))
    den = comm.allreduce(float((source.abs() ** 2).sum().item()))
    relative = math.sqrt(num / max(den, 1e-300))
    assert relative <= acceptance_atol, (index, relative)
print(backend, "sources=", len(sources),
      "iterations=", [row["iterations"] for row in report["sources"]])
```

`pyqcu.mrhs` never uses a hidden MG cache in production: level-2 assets are
built in-run unless explicitly passed via `coarse_assets`/`coarse_cache`.
Check `report["sources"][i]["converged"]` and recompute the true residual with
`pyqcu.matvec` before publishing a solution; the script above performs both
checks for every source.

## Gauge preparation: `pyqcu.gauss_gauge` and `pyqcu.stout_smear`

`pyqcu.gauss_gauge` (alias `pyqcu.GaussGauge`) generates deterministic
Gaussian SU(3) gauge fields through the same four-stage lifecycle. Output
tensors are canonical rank-local `[3,3,4,x,y,z,t]`; `gauss_gauge_batch` divides
the output list length, field `i` uses `seed + i`, and `sigma` sets the
Lie-algebra Gaussian width. Backends are `"torch"`, `"kupl"` and `"cuda"`
(alias `"dcu"`). Native backends internally use the parity-compressed layout
and restore the canonical full layout before returning; they require even
local lattice extents. The same seed gives the same field per backend, while
CUDA and KUPL use different RNG/rounding implementations.

`pyqcu.stout_smear` smears a list of rank-local `[3,3,4,x,y,z,t]` gauge
fields with `nstep`, `rho`, `dir_ignore` (4 = four-dimensional, 0..3 = ignore
one direction) and `staple_convention` (`"quda"` default or `"legacy"`).
`stout_smear_batch` divides the list length. The smeared tensor is the actual
`gauge` passed to all other facades. Complete two-field generation and
smearing recipe:

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "kupl"              # "kupl" (CPU), "cuda" (GPU/DCU), or "torch" (reference)
device = "cpu"                # "cpu" for kupl/torch; "cuda:0" for cuda
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)       # global [X, Y, Z, T]
grid_size = (1, 1, 1, 1)      # must satisfy prod(grid_size) == MPI size
n_fields = 2                  # number of gauge fields generated and smeared
seed = 42
sigma = 0.12
gauss_gauge_batch = 2
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
stout_smear_batch = 2

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
assert n_fields % gauss_gauge_batch == 0 and n_fields % stout_smear_batch == 0
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))
gauge_shape = (3, 3, 4, *local_shape)

raw = [torch.zeros(gauge_shape, dtype=torch_dtype, device=device_obj)
       for _ in range(n_fields)]
generator = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=gauss_gauge_batch, backend=backend,
    seed=seed, sigma=sigma, dtype=dtype, device=device)
generator.init()
generator.run()
gauss_report = dict(generator.last_report)
generator.end()
assert gauss_report["operator"] == "gauss_gauge"
assert gauss_report["source_count"] == n_fields
assert all(bool(torch.isfinite(field.real).all()) and
           bool(torch.isfinite(field.imag).all()) for field in raw)

smeared = [torch.zeros_like(field) for field in raw]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=stout_smear_batch, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear_report = dict(smear.last_report)
smear.end()
gauge = smeared[0]
assert smear_report["operator"] == "stout_smear"
assert all(bool(torch.isfinite(field.real).all()) and
           bool(torch.isfinite(field.imag).all()) for field in smeared)
print(backend, "fields=", n_fields,
      "gauss_seconds=", gauss_report["seconds"],
      "stout_seconds=", smear_report["seconds"])
```

## `pyqcu.matvec` — full Wilson-Clover dslash

`pyqcu.matvec` applies the complete Clover Dirac operator
`(I + T) - (kappa / u_0) D` to a list of rank-local `[4,3,x,y,z,t]` fields.
Use `backend="cuda"` on DCU/GPU tensors or `backend="kupl"` on CPU tensors;
`matvec_batch` divides the list length. `mass`/`kappa`, `csw`, `u_0`,
`boundary_phase`/`t_boundary`, `whole_lat_size` and `grid_size` define the
operator identity:

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "kupl"              # "kupl" (CPU), "cuda" (GPU/DCU), or "torch" (reference)
device = "cpu"                # "cpu" for kupl/torch; "cuda:0" for cuda
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)
grid_size = (1, 1, 1, 1)
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
mass = 0.05
csw = 1.160920226
boundary_phase = (1, 1, 1, -1)
matvec_batch = 1

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))

# Generate the gauge with gauss_gauge, then smear it with stout_smear.
raw = [torch.zeros((3, 3, 4, *local_shape),
                   dtype=torch_dtype, device=device_obj)]
generator = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=1, backend=backend, seed=seed, sigma=sigma,
    dtype=dtype, device=device)
generator.init()
generator.run()
generator.end()
smeared = [torch.zeros_like(raw[0])]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=1, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear.end()
gauge = smeared[0]

# A rank-local fermion field [4, 3, x, y, z, t].
gen = torch.Generator().manual_seed(seed + 100)
field = (torch.randn((4, 3, *local_shape), dtype=torch.float32, generator=gen)
         + 1j * torch.randn((4, 3, *local_shape), dtype=torch.float32, generator=gen))
field = field.to(dtype=torch_dtype, device=device_obj).contiguous()
images = [torch.zeros_like(field)]

operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=images,
    local_fermion_in_list_in_SCxyzt=[field],
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    matvec_batch=matvec_batch, backend=backend,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    dtype=dtype, device=device)
operator.init()
operator.run()
operator.end()
assert bool(torch.isfinite(images[0]).all())
assert float(torch.abs(images[0]).max()) > 0.0
print(backend, "matvec maxabs=", float(torch.abs(images[0]).max()))
```

## `pyqcu.laplace_matvec` — 3D covariant Laplacian

`pyqcu.laplace_matvec` applies the 3D gauge-covariant Laplacian to rank-local
`[3,x,y,z]` color fields with spatial gauge `[3,3,3,x,y,z]`.
`whole_lat_size` is 3D (or 4D with `grid_size[3] == 1`). The same
`boundary_phase`/`t_boundary` convention applies (four boundary entries are
accepted; the spatial three are used):

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "kupl"              # "kupl" (CPU), "cuda" (GPU/DCU), or "torch" (reference)
device = "cpu"                # "cpu" for kupl/torch; "cuda:0" for cuda
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)       # global [X, Y, Z, T]; T must be 1 on the grid
grid_size = (1, 1, 1, 1)      # grid_size[3] must be 1 for the 3D Laplacian
local_t = 0                   # local time slice used for the spatial gauge
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
boundary_phase = (1, 1, 1, 1)  # four boundary phases; spatial three used
matvec_batch = 1

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
assert grid_size[3] == 1
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))
lat3 = tuple(lat_size[:3])
local3 = tuple(local_shape[:3])

# Generate the gauge with gauss_gauge and smear it with stout_smear.
raw = [torch.zeros((3, 3, 4, *local_shape),
                   dtype=torch_dtype, device=device_obj)]
generator = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=1, backend=backend, seed=seed, sigma=sigma,
    dtype=dtype, device=device)
generator.init()
generator.run()
generator.end()
smeared = [torch.zeros_like(raw[0])]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=1, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear.end()
gauge = smeared[0]

# Extract the local 3D spatial gauge [3, 3, 3, x, y, z] at local_t.
gauge3 = pyqcu.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
    gauge, local_t)
gauge3 = torch.as_tensor(gauge3, device=device_obj).to(torch_dtype).contiguous()

gen = torch.Generator().manual_seed(seed + 100)
color_field = (torch.randn((3, *local3), dtype=torch.float32, generator=gen)
               + 1j * torch.randn((3, *local3), dtype=torch.float32, generator=gen))
color_field = color_field.to(dtype=torch_dtype, device=device_obj).contiguous()
lap_out = [torch.zeros_like(color_field)]

lap = pyqcu.laplace_matvec().give(
    local_fermion_out_list_in_Cxyz=lap_out,
    local_fermion_in_list_in_Cxyz=[color_field],
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=grid_size,
    matvec_batch=matvec_batch, backend=backend,
    boundary_phase=boundary_phase, dtype=dtype, device=device)
lap.init()
lap.run()
lap.end()
assert bool(torch.isfinite(lap_out[0]).all())
assert float(torch.abs(lap_out[0]).max()) > 0.0
print(backend, "laplace maxabs=", float(torch.abs(lap_out[0]).max()))
```

## `pyqcu.laplace_eigen` — Laplacian eigenpairs

`pyqcu.laplace_eigen` computes the lowest (or configured spectrum)
eigenpairs of the same 3D covariant Laplacian. Outputs are preallocated
rank-local `[n_conv,3,x,y,z]` (or `[3,x,y,z]`) tensors in
`local_laplace_eigen_out_list_in_ECxyz`; optional initial vectors go in
`local_laplace_eigen_in_list_in_Cxyz`. Controls include `n_conv`, `ncv`,
`tol`, `atol`, `spectrum`, `max_iter`, `deflation_shift`, `seed` and
`boundary_phase`. `last_report` contains per-batch eigenvalues, true residuals
and `converged`. `ncv` is the Lanczos subspace depth (and caps the number of
steps); tiny lattices with c64 need a relaxed tolerance (`tol` above follows
`dtype`) and larger lattices need a larger `ncv`:

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "kupl"              # "kupl" (CPU), "cuda" (GPU/DCU), or "torch" (reference)
device = "cpu"                # "cpu" for kupl/torch; "cuda:0" for cuda
dtype = "complex128"          # complex128 for tight tol; complex64 needs tol ~1e-4
lat_size = (4, 4, 4, 8)       # global [X, Y, Z, T]; T must be 1 on the grid
grid_size = (1, 1, 1, 1)      # grid_size[3] must be 1 for the 3D Laplacian
local_t = 0                   # local time slice used for the spatial gauge
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
boundary_phase = (1, 1, 1, 1)
n_conv = 2                    # eigenpairs per batch
ncv = 64                      # Lanczos subspace depth; too small may not converge
tol = 1e-8 if dtype == "complex128" else 1e-4
atol = tol
spectrum = "lowest"
max_iter = 300
laplace_eigen_batch = 1

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
assert grid_size[3] == 1
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))
lat3 = tuple(lat_size[:3])
local3 = tuple(local_shape[:3])

# Generate the gauge with gauss_gauge and smear it with stout_smear.
raw = [torch.zeros((3, 3, 4, *local_shape),
                   dtype=torch_dtype, device=device_obj)]
generator = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=1, backend=backend, seed=seed, sigma=sigma,
    dtype=dtype, device=device)
generator.init()
generator.run()
generator.end()
smeared = [torch.zeros_like(raw[0])]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=1, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear.end()
gauge = smeared[0]

gauge3 = pyqcu.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
    gauge, local_t)
gauge3 = torch.as_tensor(gauge3, device=device_obj).to(torch_dtype).contiguous()

eigen_out = [torch.zeros((n_conv, 3, *local3),
                         dtype=torch_dtype, device=device_obj)]
eigen = pyqcu.laplace_eigen().give(
    local_laplace_eigen_out_list_in_ECxyz=eigen_out,
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=grid_size,
    laplace_eigen_batch=laplace_eigen_batch, backend=backend,
    n_conv=n_conv, ncv=ncv, tol=tol, atol=atol,
    spectrum=spectrum, max_iter=max_iter, seed=seed,
    boundary_phase=boundary_phase, dtype=dtype, device=device)
eigen.init()
eigen.run()
report = dict(eigen.last_report)
eigen.end()
assert report["converged"] is True, report
assert bool(torch.isfinite(eigen_out[0]).all())
print(backend, "eigenvalues=", report["results"][0]["evals"])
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
- **Fail closed:** wrong dtype/device, odd local extents for parity layouts
  (including `gauss_gauge` and all native operators), `*_batch` not dividing
  the list, or `prod(grid_size) != MPI size` raise instead of silently falling
  back to another precision or device.
