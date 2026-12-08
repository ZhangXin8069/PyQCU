# Production usage

This page contains complete, runnable recipes for the workflows PyQCU is used
for in production. Each Python block is self-contained; copy it into a file
and run it. Blocks that need a native backend or site data are marked
`# docs-skip:` and show the exact command instead.

## Conventions

| Object | Layout |
|---|---|
| Gauge field | `[3, 3, 4, X, Y, Z, T]` |
| Fermion field | `[4, 3, X, Y, Z, T]` |
| Clover term | `[4, 3, 4, 3, X, Y, Z, T]` |
| Parity-split field | `[2, 4, 3, X, Y, Z, T/2]` (time compressed) |

`kappa = 1 / (2 * mass + 8)` and `csw` are separate. For a complex128 field
pass `kappa` as a Python float or a `float64` tensor: a default
`torch.Tensor([...])` is float32 and silently rounds the Clover coefficient by
about `2**-27`.

The authoritative residual is always recomputed with the final-precision
operator, `||D x - b|| / ||b||`. The solver's internal recurrence residual is a
stopping diagnostic, not a result.

## 1. Torch: Clover solve with an independent residual

```python
import torch
from pyqcu import lattice
from pyqcu.torch import dslash, solver

lat = (8, 8, 8, 16)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)

kappa_value = 1.0 / (2.0 * 0.05 + 8.0)
kappa = torch.tensor([kappa_value])          # c64 field: float32 is exact enough
clover = dslash.make_clover(U=U, kappa=kappa, csw=1.160920226, verbose=False)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, u_0=torch.tensor([1.0]),
    support_parity=False, verbose=False)

b = torch.randn((4, 3, *lat), dtype=torch.complex64)
x = solver.bistabcg(
    b=b, matvec=operator.matvec, tol=1e-6, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
residual = float(torch.linalg.vector_norm(operator.matvec(x) - b)
                 / torch.linalg.vector_norm(b))
print(f"true residual = {residual:.3e}")
assert residual < 1e-5
```

For a complex128 solve use `dtype=torch.complex128` for `U`, `clover`, `b`,
and pass `kappa` as a Python float (see {doc}`mixed_precision` for why).

## 2. Torch: Legacy multigrid through the backend-neutral facade

`pyqcu.solver.Multigrid` selects the backend, calls `setup()` on entry and
`close()` on exit. Legacy is the default and the production target; Strict is
opt-in with `variant="strict"`.

```python
import torch
from pyqcu import lattice
from pyqcu.solver import Multigrid
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
phase = (1, 1, 1, -1)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = torch.tensor([0.125], dtype=torch.float64)
clover = dslash.make_clover(U=U, kappa=kappa)
src = torch.randn((4, 3, *lat), dtype=torch.complex128)

with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[torch.complex128] * 2,
    device_list=[torch.device("cpu")] * 2,
    U=U, clover_term=clover, kappa=kappa,
    max_level=2, min_size=2, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 4], tol=1e-6, max_iter=500, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as mg:
    x = mg.solve(src)
    report = mg.implementation.last_solve_report

operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, boundary_phase=phase, verbose=False)
residual = float(torch.linalg.vector_norm(operator.matvec(x) - src)
                 / torch.linalg.vector_norm(src))
print(f"iterations={report.get('iterations')} residual={residual:.3e}")
assert residual < 1e-4
```

`support_parity=True` runs the Schur (odd-parity) hierarchy on the compact
field; the returned solution is full-lattice. Coarse 33-stencil assets can be
reused with `coarse_assets=[...]`; otherwise every `setup()` rebuilds them.

## 3. Native KUPL: whole-solve and the unified Krylov facade

The KUPL backend is one native solve call. `QcuRuntime` owns the ABI tables;
`KuplLinearOperator` binds the parity-Schur operator.

```python
# docs-skip: requires a KUPL libqcu.so built for this machine
import torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl, ResidualScope
from pyqcu.cuda import QcuRuntime
from pyqcu.kupl import qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov
from pyqcu.torch import dslash

lat = (8, 8, 8, 16)
compact = (*lat[:3], lat[3] // 2)
full_gauge = torch.empty((3, 3, 4, *lat), dtype=torch.complex64)
lattice.generate_gauge_field(full_gauge, sigma=0.1, seed=59, verbose=False)
gauge = tools.oooxyzt2poooxyzt(full_gauge).contiguous()
g = torch.Generator().manual_seed(61)
source = torch.complex(
    torch.randn((2, 4, 3, *compact), generator=g),
    torch.randn((2, 4, 3, *compact), generator=g))

runtime = QcuRuntime.from_lattice(
    lat, mass=0.17, atol=1e-7, max_iter=200,
    device="cpu", plan=1, grid=(1, 1, 1, 1), qcu_module=qcu)
operator = KuplLinearOperator(runtime=runtime, gauge=gauge, parity=1)
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=1e-6, max_iter=200),
).solve_result(source)

full_source = tools.poooxyzt2oooxyzt(source)
full_solution = tools.poooxyzt2oooxyzt(result.x)
residual = dslash.give_wilson(
    full_solution, full_gauge, runtime.kappa, with_I=True) - full_source
relative = float(torch.linalg.vector_norm(residual)
                 / torch.linalg.vector_norm(full_source))
print(f"converged={result.converged} iters={result.krylov_iterations} "
      f"residual={relative:.3e}")
assert result.converged and relative < 2e-4
```

The KUPL library search order is `PYQCU_KUPL_LIB`, the installed
`pyqcu/kupl/libqcu.so`, and the source checkout. `python -m pyqcu --json`
reports which library was loaded.

## 4. Native CUDA/DCU: scheduled production worker

The production topology is **one Python process per MPI rank per device**.
The worker reads a LIME/HDF5 gauge and source, applies stout smearing,
builds the Clover hierarchy and writes an atomic HDF5 solution plus a JSON
report.

```bash
# docs-skip: requires a DCU/GPU node and a built pyqcu.cuda bridge
mpirun -np 4 python -m pyqcu.testing.simple.mpi.worker \
  --backend cuda --torch-device cuda \
  --gauge beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime \
  --source laplace_e0_L32x64_c128.h5 \
  --lat 32 32 32 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --boundary-phase 1 1 1 -1 --atol 5e-10 --acceptance-atol 1e-9 \
  --max-iter 4000 --dtype c128 --levels 1 --dof 12 --mg-grid 2 2 2 2 \
  --restart 5 --outer bicgstab --smoother mr --nv-iters 1 \
  --stout-nstep 1 --stout-rho 0.125 --seed 42 \
  --output out.h5 --report report.json
```

The report's `final_true_residual` is the independent NumPy full Wilson-Clover
reconstruction, not the native recurrence residual. `--two-stage` adds a c64
pre-solve warm start; `--num-src N` solves an HDF5 batch
`[N,4,3,X,Y,Z,T]` on one setup (Torch/KUPL worker paths; CUDA is fail-closed).

## 5. Multiple right-hand sides (true shared setup)

One setup, B right-hand sides, per-RHS independent residual. The CPU
production mechanism is the shared hierarchy; batching the matvec is **not**
an acceleration route on CPUs.

```bash
# Torch
python pyqcu/testing/simple/torch_mrhs.py --lat 4 4 4 8 --batch 4 --levels 2

# KUPL (native hierarchy built once)
python pyqcu/testing/simple/kupl_mrhs.py --lat 8 8 8 16 --batch 4 \
  --levels 2 --dof 12 24 --mg-grid 2 2 2 2 --dtype c128
```

Both drivers print per-RHS residuals, the shared-vs-separate wall time, and
the solution difference. Same-input cross-validation is in
`pyqcu/testing/simple/mrhs_cross_check.py`.

## 6. Mixed precision

Two supported forms:

**Two-stage refinement** — a c64 solve supplies the initial guess for a c128
solve:

```bash
python pyqcu/testing/simple/kupl_two_stage.py --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226 --stage-atol 1e-5 --atol 1e-8
python pyqcu/testing/simple/torch_two_stage.py --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226
```

**Native per-level mixed hierarchy** — c128 fine + c64 coarse (KUPL):

```bash
python pyqcu/testing/simple/kupl_mixed_mg.py --lat 8 8 8 16 \
  --dof 12 24 --mg-grid 2 2 2 2 --atol 1e-6
```

The driver reports both homogeneous c128 and mixed solves with independent
residuals. `--mixed-coarse` on the KUPL worker enables the same hierarchy in
the production worker path (single rank, levels=2). See {doc}`mixed_precision`.

## 7. Smearing and HDF5

```python
import os, tempfile
import torch
from pyqcu import lattice
from pyqcu.torch import smear
from pyqcu.tools import load_tensor_h5, save_tensor_h5

lat = (8, 8, 8, 16)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
lattice.generate_gauge_field(U, seed=7, sigma=0.1, verbose=False)
U_smeared = smear.stout_smear(U=U, nstep=1, rho=0.125)
assert U_smeared.shape == U.shape
assert lattice.check_su3(U_smeared, tol=1e-2)

with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "gauge.h5")
    save_tensor_h5(U_smeared, path)
    assert torch.equal(load_tensor_h5(path), U_smeared)
```

`save_tensor_h5`/`load_tensor_h5` preserve the tensor layout; HDF5 files
written by PyQCU use `zyxt` internally and are converted at the boundary.

## 8. MPI and device rules

* One Python process = one MPI rank = one GPU/DCU. Cross-device work uses an
  MPI rank grid (`--grid X Y Z T`), not multiple devices inside one process.
* Every rank-local extent must be even for the parity-compressed native
  layouts, and the rank grid must divide the lattice.
* `pyqcu/cuda/_multi_gpu.py` is a test-only driver and is not a production
  path.
* On a shared cluster, submit through the scheduler and keep the job within
  the site limits; the examples above use one process per device.
