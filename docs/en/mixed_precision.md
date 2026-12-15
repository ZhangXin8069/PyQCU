# Mixed precision

PyQCU has three distinct mixed-precision routes.  A measurement must name the
route it used.

## 1. Standalone mixed-precision Clover BiCGStab (G40)

This is a **Clover BiCGStab** solver, independent of multigrid: the Krylov
vectors and recurrence run in complex64 on a sloppy operator mirror, while the
solution and the periodic true residual stay complex128; reliable-update
intervals refresh the true residual and restart the sloppy recurrence.  The
same standalone solver exists on all three backends (CUDA, Torch, KUPL).

### Torch direct call

```python
import pyqcu.cann as torch
from pyqcu import tools
from pyqcu.solver import mixed_bistabcg
from pyqcu.torch import dslash

def build_operator(dtype):
    return dslash.operator(
        U=U.to(dtype), clover_term=clover.to(dtype),
        kappa=float(kappa), boundary_phase=(1, 1, 1, -1), verbose=False)

x, report = mixed_bistabcg(
    b, build_operator, low_dtype=torch.complex64,
    high_dtype=torch.complex128, tol=1e-8, max_iter=2000, chunk=70)
assert report["converged"]
residual = float(tools.norm(build_operator(torch.complex128).matvec(x) - b)
                 / tools.norm(b))
```

### Native KUPL / CUDA direct call

The native backends run the same standalone `applyCloverBistabCgQcu` solver;
the switch is read at solve time:

```python
import os
from pyqcu.api import BiCGStabControl
from pyqcu.solver import Krylov

# operator is KuplLinearOperator/CudaLinearOperator over a QcuRuntime and the
# parity gauge/Clover fields (see guide/production.py: solve_native).
os.environ["KUPL_CLOVER_MIXED"] = "1"              # KUPL
# os.environ["PYQCU_CLOVER_BISTABCG_MIXED"] = "1"  # CUDA / DCU
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=1e-8, max_iter=2000)).solve_result(rhs)
```

Both native libraries support multi-rank MPI for this standalone G40 solver.
For CUDA the driver flag is
`benchmark_qcu_lime_mpi.py --mixed-precision`; for KUPL it is
`benchmark_kupl_lime_mpi.py --mixed-precision` (`KUPL_CLOVER_MIXED_DELTA`
tunes the reliable-update threshold, default 0.1).  The solution is expanded
with `tools.poooxyzt2oooxyzt` and its residual recomputed with a final-precision
operator.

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
2. set `x = x0` in complex128;
3. solve the c128 correction to the production tolerance.

The c64 stage is only a preconditioner; the final c128 solve and its
independently recomputed residual are authoritative.  The stage tolerance
optimum is `1e-3`–`1e-4`; chasing the c64 floor deeper is wasted work.

## 3. Per-level mixed hierarchy (multigrid)

This is a **multigrid** option, not BiCGStab: a c128 outer solve whose coarse
levels run in c64 (QUDA `cuda_prec`/`sloppy` composition).  KUPL supports a
two-level c128-fine/c64-coarse Legacy hierarchy; Torch exposes
`LegacyCyclePreconditioner` and `MixedPrecisionVCycle`.  The outer operator
and every reported residual stay c128.

## Acceptance

* The final residual is always `||D x - b|| / ||b||` recomputed with the
  final-precision operator.
* c64 results must not be compared with c128 iteration counts; the c64 floor
  stops the stage early by design.
* State the route (standalone mixed BiCGStab / two-stage / per-level MG),
  outer precision, coarse/fine precisions, hierarchy depth if any, and the
  wall-clock sample policy.  A single sample is not a speed-up.
