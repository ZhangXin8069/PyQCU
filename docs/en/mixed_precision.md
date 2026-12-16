# Mixed precision

PyQCU has three distinct mixed-precision routes.  A measurement must name the
route it used.

## 1. Standalone mixed-precision Clover BiCGStab (G40)

This is a **Clover BiCGStab** solver, independent of multigrid: the Krylov
vectors and recurrence run in complex64 on a sloppy operator mirror, while the
solution and the periodic true residual stay complex128; reliable-update
intervals refresh the true residual and restart the sloppy recurrence.  The
same standalone solver exists on all three backends (CUDA, Torch, KUPL).

### Torch direct call (complete example)

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.solver import mixed_bistabcg
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
kappa = 1.0 / (2.0 * mass + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=float(csw))
b = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

def build_operator(dtype):
    return dslash.operator(
        U=U.to(dtype), clover_term=clover.to(dtype),
        kappa=float(kappa), boundary_phase=phase, verbose=False)

x, report = mixed_bistabcg(
    b, build_operator, low_dtype=torch.complex64,
    high_dtype=torch.complex128, tol=1e-8, max_iter=2000, chunk=70)
assert report["converged"], report
residual = float(tools.norm(build_operator(torch.complex128).matvec(x) - b)
                 / tools.norm(b))
assert residual < 1e-5, residual
```

### Native KUPL / CUDA direct call (complete example)

The native backends run the same standalone `applyCloverBistabCgQcu` solver;
the switch is read at solve time (`KUPL_CLOVER_MIXED=1` for KUPL,
`PYQCU_CLOVER_BISTABCG_MIXED=1` for CUDA).  This block is complete for KUPL;
switch the imports/device/backend for CUDA as in {doc}`usage`:

```python
# docs-skip: requires the native KUPL/CUDA library (and device for cuda)
import os
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.kupl import qcu as kupl_qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
mass, csw, phase, tol = 0.1, 1.160920226, (1, 1, 1, -1), 1e-8
device = torch.device("cpu")
dtype = torch.complex128
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)

runtime = QcuRuntime.from_lattice(
    lat, mass=mass, csw=csw, atol=tol, dtype=dtype, device=device,
    plan=1, max_iter=2000, qcu_module=kupl_qcu)
runtime.set_ptrs[tools.SET_PTRS_BOUNDARY_PHASE_] = (
    tools.encode_boundary_phase(phase))
compact = define.lat_shape(runtime.params)
gauge = torch.zeros((2, 3, 3, 4, *compact), dtype=dtype, device=device)
gauge.copy_(tools.oooxyzt2poooxyzt(U.contiguous()))
rhs = torch.zeros((2, 4, 3, *compact), dtype=dtype, device=device)
rhs.copy_(tools.oooxyzt2poooxyzt(b.contiguous()))
runtime.configure(plan=define._SET_PLAN2_)
ce, cei = runtime.make_clover(gauge, with_inverse=True, parity=0)
co, coi = runtime.make_clover(gauge, with_inverse=True, parity=1)
operator = KuplLinearOperator(
    runtime=runtime, gauge=gauge, parity=1, clover=(ce, co, cei, coi))

os.environ["KUPL_CLOVER_MIXED"] = "1"
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=tol, max_iter=2000)).solve_result(rhs)
assert result.converged
x = tools.poooxyzt2oooxyzt(result.x.contiguous()).to(device=device, dtype=dtype)
kappa = 1.0 / (2.0 * mass + 8.0)
reference = dslash.operator(
    U=U, clover_term=dslash.make_clover(
        U=U, kappa=float(kappa), csw=float(csw)),
    kappa=float(kappa), boundary_phase=phase, verbose=False)
relative = float(tools.norm(reference.matvec(x) - b) / tools.norm(b))
assert relative < 1e-4, relative
```

Both native libraries support multi-rank MPI for this standalone G40 solver.
For CUDA the driver flag is `benchmark_qcu_lime_mpi.py --mixed-precision`; for
KUPL it is `benchmark_kupl_lime_mpi.py --mixed-precision`
(`KUPL_CLOVER_MIXED_DELTA` tunes the reliable-update threshold, default 0.1).
The solution is expanded with `tools.poooxyzt2oooxyzt` and its residual
recomputed with a final-precision operator.

Measured examples: KUPL L24 c128 31.795 s vs 42.080 s full c128 (1.32×, 31 vs
31 iterations); CUDA L24 c128 1.34× (native iterations increase: 914 full vs
1094 mixed, so do not claim iteration parity); AC9R CUDA 4-rank L8×16 c128
full 25 it / 1.979e-9 vs mixed 32 c64 it / 1.588e-9, solution difference
6.795e-9 (PASS, job 75876799).  On very small lattices the fixed c64 mirror
setup dominates (8³×16 CUDA mixed was slower than full); use L24 for
performance claims and small lattices only for correctness.

### Do not confuse this with Legacy-MG mixed hierarchy (I31 correction)

`LatticeCloverMultigrid::run_mixed()` / `mg_mixed_hierarchy` is a **Legacy-MG
mixed-hierarchy solver** (c128 fine + c64 coarse/fine64, BiCGStab outer), not
Clover BiCGStab.  Its historical config name `bicg_c128_mixed_mg` was a severe
test bug (I31); it must never be labelled or compared as mixed-precision
BiCGStab.

## 2. Two-stage refinement

A complete complex64 solve, an upcast solution, and a complex128 correction
warm-started from it:

1. solve `D x0 = b` in complex64 to a stage tolerance near the c64 floor;
2. set `x = cast(x0, complex128)`;
3. solve the complex128 correction to the production tolerance.

The c64 stage is only a preconditioner; the final c128 solve and its
independently recomputed residual are authoritative.  The stage tolerance
optimum is `1e-3`–`1e-4`; chasing the c64 floor deeper is wasted work.

## 3. Per-level mixed hierarchy (multigrid)

This is a **multigrid** option, not BiCGStab: a complex128 outer solve whose
coarse levels run in complex64 (QUDA `cuda_prec`/`sloppy` composition).  KUPL
supports a two-level complex128-fine/complex64-coarse Legacy hierarchy; Torch
exposes `LegacyCyclePreconditioner` and `MixedPrecisionVCycle`.  The outer
operator and every reported residual stay complex128.

## Acceptance

* The final residual is always `||D x - b|| / ||b||` recomputed with the
  final-precision operator.
* c64 results must not be compared with c128 iteration counts; the c64 floor
  stops the stage early by design.
* State the route (standalone mixed BiCGStab / two-stage / per-level MG),
  outer precision, coarse/fine precisions, hierarchy depth if any, and the
  wall-clock sample policy.  A single sample is not a speed-up.
