# True multigrid (level >= 2)

A one-level "MG" call (`--levels 1`) is the fine-space Krylov solver without a
coarse space; it is **not** a multigrid example and must never be reported as
one.  Real Legacy multigrid builds a hierarchy with at least two levels:
near-null vectors and a 33-tensor Galerkin coarse operator are constructed on
each transition, and the solver applies the hierarchy as a preconditioner.

Native production hierarchies are built and solved by the checkout native
Legacy driver in `cuda-qcu` and `kupl-qcu`.  The root `pyqcu.mrhs` facade exposes
the Torch Legacy hierarchy (including parity cached 33-tensor assets and the
native-style FGMRES(10)+MR outer) for small correctness checks, CPU/NPU
prototyping and cross-backend numerical baselines.

## Native `cuda-qcu` / `kupl-qcu`: complete level-2 program

[`guide/native_mg.py`](guide/native_mg.py) is a complete self-contained
program that builds a real two-level Legacy hierarchy on the native backend
and checks the independently recomputed full-lattice residual.  It uses the
same production configuration as
[`guide/production.py`](guide/production.py) `--solver mg --levels 2`:

1. Build one `QcuRuntime`, the parity gauge, parity Clover terms and parity
   right-hand side.
2. Configure `_MG_NUM_LEVEL_ = 2`, `_MG_LEVEL1_E_ = E`,
   `_MG_LEVEL1_X_/Y_/Z_/T_` = `fine_odd / mg_grid` with
   `fine_odd = (X, Y, Z, T/2)`, `_MG_LEVEL1_MAX_ITER_`, `_MG_LEVEL1_DATA_TYPE_`,
   `_MG_LEVEL1_NUM_RESTART_`, `argv[_MG_LEVEL1_ATOL_]`, outer mode
   `FGMRES | MR | encode_mu_post(12)`, `_MG_MU_PRE_ = 2`,
   `_MG_USE_DEFLATE_ = 1`.
3. Inside one `runtime.session()` with `_SET_PLAN_ = _SET_PLAN1_` and
   `_PARITY_ = 1`: call `applyMultigridBuildNullVectorsQcu`, orthonormalise the
   null vectors with `applyMultigridLocalOrthogonalizeQcu`, then call
   `applyMultigridBuildStencilLocalQcu`.
4. Wire `(null_vectors, hop_nn, hop_diag, sitting)` into
   `set_ptrs[30:34]` and keep the tensors alive for the hierarchy lifetime.
5. Solve with `Multigrid(variant="legacy", backend="kupl"|"cuda", ...)`, expand
   the parity solution with `tools.poooxyzt2oooxyzt`, and recompute the
   residual on the full final-precision operator.

```{literalinclude} guide/native_mg.py
:language: python
:caption: guide/native_mg.py — complete native level-2 Legacy multigrid
```

Run it directly (default KUPL CPU; switch `--backend cuda --device cuda:0` on
a CUDA/DCU device):

```bash
python docs/en/guide/native_mg.py
python docs/en/guide/native_mg.py --backend cuda --device cuda:0 \
  --lat 24 24 24 64 --dtype c128 --mass -0.277 --csw 1.160920226 \
  --tol 1e-8 --mg-grid 4 4 4 4 --dof 12 4
```

For production multi-rank runs use the complete driver:

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c128 --gauge gauge.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-8 --solver mg --levels 2 --mg-grid 4 4 4 4 --dof 12 4 \
  --source point --output solution.h5 --report report.json
```

The coarse-space size `E = --dof[1]` and block grid `--mg-grid` are the main
setup/cost knobs.  Smaller `E` cuts setup time and memory; measure the
iteration count and independent residual for each new gauge/lattice because
the best `E` depends on the lattice size and precision.  The null-vector
builder, stencil builder and solve must run on the **same backend** (a CUDA
solve must consume CUDA-built assets); `LegacyMultigrid` and the production
scripts enforce this.  The cache identity in production drivers covers
lattice, dtype, mass, csw, dof, `mg_grid`, seed, stout and boundary phase so
stale coarse assets are rejected instead of silently reused.

## Torch: two-level Legacy hierarchy through root `pyqcu.mrhs`

This complete block builds a level-2 Torch Legacy hierarchy on parity fields
with FGMRES(10)+MR smoothing and independently verifies the full-lattice
residual:

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
src = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(src)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[src],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=2, dof=(12, 4), mg_grid=(2, 2, 2, 2), min_size=2,
    support_parity=True, outer="fgmres", mu_pre=0, mu_post=20,
    t_boundary=-1, seed=11,
)
solver.init()
solver.run()
solver.end()
residual = torch.zeros_like(src)
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=[residual],
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
relative = math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - src)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(src))
assert relative < 1e-4, relative
```

The root facade exposes `levels`, `dof`, `mg_grid`, `min_size`,
`support_parity`, `outer` (`bicgstab`/`ca-gcr`/`fgmres`), `mu_pre`/`mu_post`,
`coarse_assets`/`coarse_cache`, `restart`, `seed` and `t_boundary`.  Torch
FGMRES(10) defaults to `mu_pre=0, mu_post=20`, uses native-style MR smoothing,
and can consume native-style shared 33-tensor `lonv/hnn/hdg/sit` caches.  Use
native hierarchies for large-lattice production timings and Torch for
cross-checks.

## Validity rules

* Level 1 (`--levels 1`, `max_level=1`) has no coarse operator and must not be
  reported as multigrid.
* The Clover Schur complement is gamma5-Hermitian but indefinite
  (`eig(gamma5 S)` spans negative and positive values); CG is rejected for the
  multigrid outer solver.  The default outer solver is right-preconditioned
  FGMRES with MR smoothing.
* Do not report QA/setup wall time as solve time; both `production.py` and
  `mrhs.py` report `setup_seconds` and solve timings separately.
* Every reported residual must be independently recomputed on the final
  precision full operator; a preconditioner residual is not an acceptance
  number.
