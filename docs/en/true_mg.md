# True multigrid (level >= 2)

A one-level "MG" call is the fine-space Krylov solver without a coarse space;
it is not a multigrid example.  Real multigrid builds a hierarchy with at
least two levels and calls the solver directly through the public API.

## Torch: two-level Legacy hierarchy

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.solver import Multigrid
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
phase = (1, 1, 1, -1)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
src = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[torch.complex128] * 2,
    device_list=[device] * 2,
    U=U, clover_term=clover, kappa=kappa,
    max_level=2, min_size=2, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 4], tol=1e-6, max_iter=300, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as mg:
    x = mg.solve(src)

operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, boundary_phase=phase, verbose=False)
residual = float(tools.norm(operator.matvec(x) - src) / tools.norm(src))
assert residual < 1e-4, residual
```

## KUPL / CUDA: native level-2 hierarchy

The native Legacy-MG entry is `LegacyMultigrid` over a `QcuRuntime` prepared
exactly like the direct native solve in {doc}`usage`: the runtime creates
`params`, `argv`, `set_ptrs`, the parity gauge and Clover fields, and the
production cache loader fills the coarse 33-stencil slots in `set_ptrs`.
After that setup the direct calls are:

```python
# docs-skip: requires native KUPL/CUDA library, prepared runtime and coarse slots
from pyqcu.kupl.multigrid import LegacyMultigrid   # or pyqcu.cuda.multigrid
from pyqcu.kupl import qcu as kupl_qcu             # or pyqcu.cuda.qcu

# runtime, gauge, clover_* and coarse stencil slots prepared as in usage.md
mg = LegacyMultigrid(
    runtime.params, runtime.argv, runtime.set_ptrs,
    gauge, clover_even, clover_odd, clover_even_inv, clover_odd_inv,
    cache_layout="full-site-wilson-clover-33-stencil")
mg.setup()
solution = mg.solve(fermion)
mg.close()
```

`LegacyMultigrid` validates the outer-mode word (`FGMRES`, `MR`,
`Chebyshev`, `CA-GCR`, W/F/K, `BiCGStabL`) and the cache layout; the coarse
stencil pointers must stay alive for the lifetime of the hierarchy.  The
production scripts use the same object and lifecycle
(`setup() -> solve() -> close()`) with a coarse cache whose identity checks
lattice, dtype, mass, csw, dof, `mg_grid`, seed, stout and boundary phase.

The native level-2 validation row on AC9R (8³×16, c128, one DCU, cache
identity checked) gives independent residual 3.16e-8 PASS.  A level-1 call
has no coarse operator and must never be reported as multigrid.
