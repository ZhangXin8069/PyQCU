# Mixed precision

PyQCU uses "mixed precision" in two different senses. A measurement must say
which one it used.

## 1. Two-stage refinement

A complete complex64 solve, an upcast of its solution, and a complex128
correction warm-started from it:

1. solve `D x0 = b` in complex64 to a stage tolerance near the c64 floor;
2. set `x = x0` in complex128;
3. solve the c128 correction to the production tolerance.

The c64 stage is only a preconditioner; the final c128 solve and its
independently recomputed residual are authoritative.

```bash
python pyqcu/testing/simple/kupl_two_stage.py --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226 --stage-atol 1e-5 --atol 1e-8
python pyqcu/testing/simple/torch_two_stage.py --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226
```

The stage tolerance optimum is `1e-3`–`1e-4`; chasing the c64 floor deeper is
wasted work. The c64 floor is roughly `2e-5` at L32 and `2.5e-6` on small
lattices.

## 2. Per-level mixed hierarchy

One c128 outer solve whose coarse level is a c64 hierarchy: the outer
operator and every residual stay c128, while the coarse solve runs in c64.
This is the QUDA `cuda_prec`/`sloppy` composition.

**KUPL** supports a two-level c128-fine/c64-coarse Legacy hierarchy. The c64
coarse level is an independent `LatticeSet<float>` referenced through the
`set_ptrs` extension slots; the float coarse Krylov is a BiCGStab.

```bash
python pyqcu/testing/simple/kupl_mixed_mg.py --lat 8 8 8 16 \
  --dof 12 24 --mg-grid 2 2 2 2 --atol 1e-6
```

The production worker path exposes the same hierarchy:

```bash
python -m pyqcu.testing.simple.mpi.worker --backend kupl \
  --gauge gauge.h5 --source source.h5 --mixed-coarse \
  --lat 8 8 8 16 --grid 1 1 1 1 --mass 0.05 --csw 1.160920226 \
  --dtype c128 --levels 2 --dof 12 24 --mg-grid 2 2 2 2 \
  --restart 5 --atol 1e-6 --output out.h5 --report report.json
```

The current `--mixed-coarse` path is single-rank and file-gauge only. A
distributed shared-basis variant (c128 coarse assets downcast to c64) exists
in the code but has not been exercised on more than one rank.

**Torch** supports single-solve mixed precision through
`pyqcu.torch.solver.LegacyCyclePreconditioner` (adaptive c64 cycle) and
`MixedPrecisionVCycle` (fixed V-cycle):

```bash
python pyqcu/testing/simple/torch_mixed_vcycle.py --lat 8 8 8 16 \
  --precond cycle --repeat 3
```

The fixed V-cycle is numerically correct but gives no iteration reduction on
the Torch Legacy hierarchy; the adaptive cycle reduces the outer count and is
the measured win.

## Acceptance and honest performance

* The final residual is always `||D x - b|| / ||b||` recomputed with the
  final-precision operator.
* c64 results must not be compared with c128 iteration counts: the c64 floor
  stops the stage early by design.
* A mixed-precision claim must state the outer precision, the coarse/fine
  precisions, the hierarchy depth, and the wall-clock sample policy.
* Single-sample wall-clock differences are not a speed-up. Repeated
  measurements on an exclusive node, with the coarse Krylov iterations
  recorded separately, are required for a production claim.

On `8×8×16`, the KUPL mixed hierarchy is a functional PASS with both true
residuals below `1e-6`; its measured wall-clock ratio ranged from `0.79×` to
`1.30×` across runs, so it does **not** establish a reproducible speed-up at
that volume. The two-stage recipe has the clearer production evidence.
