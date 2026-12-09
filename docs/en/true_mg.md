# True multigrid (level >= 2)

A one-level "MG" call is the fine-space Krylov solver dressed as multigrid; it
has no coarse space and must not be used as an MG example. The examples below
all build a **real hierarchy with at least two levels** (`--levels 2`):

* Torch exposes the hierarchy directly through `pyqcu.solver.Multigrid`;
* KUPL builds a native c128 hierarchy (optionally c64 coarse) and keeps the
  coarse assets alive while solving;
* CUDA/DCU loads a prebuilt 33-tensor coarse cache into `set_ptrs` and runs the
  native Legacy-MG outer solver.

## Torch: two-level Legacy hierarchy

```python
# pseudo-code: gauge/clover/dtype/device come from the surrounding program
from pyqcu.solver import Multigrid

mg = Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[dtype, dtype], device_list=[device, device],
    U=gauge, clover_term=clover, kappa=kappa, u_0=u_0,
    max_level=2, min_size=2,
    mg_grid_size=[2, 2, 2, 2], dof_list=[12, 4],
    tol=1e-6, max_iter=300, num_restart=5,
    support_parity=True, boundary_phase=phase,
    verbose=False, process_grid=grid)
mg.setup()
solution = mg.solve(source)
```

A complete CLI version is the production guide program:

```bash
python production.py --kernel torch-qcu --solver mg --levels 2 \
  --dof 12 4 --lat 4 4 4 8 --mass 0.05 --tol 1e-6
```

Measured (4³×8, c64, one CPU rank): 68 outer iterations, solve 1.843 s,
independent residual 1.09e-6 (PASS at the c64 acceptance floor).

## KUPL: native level-2 hierarchy

```bash
python pyqcu/testing/simple/kupl_mrhs.py --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226 --levels 2 --dof 12 24 \
  --atol 1e-6 --max-iter 300 --dtype c128 --batch 1
```

The driver builds the c128 fine operator, the c64/c128 coarse assets, and one
native hierarchy, then solves each right-hand side on that hierarchy. It
prints `setup_seconds`, per-RHS `seconds`, and an independent
`relative_residual` (not the recurrence residual).

Measured (8³×16, c128, one CPU rank): setup 21.45 s, solve 6.16 s,
residual 9.83e-7 (PASS).

## CUDA/DCU: level-2 with a coarse cache

Build the coarse 33-tensor cache once, then load it in the solver:

```bash
python pyqcu/testing/simple/build_full_mg_cache.py \
  --gauge gauge_8x8x8x16_c128.h5 --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160587196 --dtype c128 \
  --dof 12 24 --mg-grid 2 2 2 2 --nv-iters 2 --seed 42 \
  --build-device cpu --output cache-8x8x8x16-c128.h5

python -m pyqcu.testing.simple.mpi.worker \
  --backend cuda --torch-device cuda \
  --gauge gauge_8x8x8x16_c128.h5 --source source_8x8x8x16_c128.h5 \
  --lat 8 8 8 16 --grid 1 1 1 1 --mass 0.05 --csw 1.160587196 \
  --dtype c128 --levels 2 --dof 12 24 --mg-grid 2 2 2 2 \
  --coarse-cache cache-8x8x8x16-c128.h5 --stout-nstep 0 --stout-rho 0 \
  --boundary-phase 1 1 1 1 --atol 1e-6 --max-iter 300 \
  --outer fgmres --smoother mr --mu-pre 0 --mu-post 20
```

Measured (8³×16, c128, one Z100SM): level 2, native Legacy-MG outer FGMRES+MR,
solve 0.0916 s, independent residual 3.16e-8 (PASS). The cache identity checks
lattice, dtype, mass, csw, dof, `mg_grid`, seed, stout and boundary phase; a
cache from another operator is rejected rather than silently reused.

## Level-1 is not an MG example

`--levels 1` calls the fine-space solver and is useful as a baseline, but it
has no coarse operator, no restriction/prolongation, and no coarse solve. It
must never be described as multigrid in a user example or a performance table.
