# Mixed precision

PyQCU uses "mixed precision" in two different senses. A measurement must say
which one it used.

## 1. Two-stage refinement

A complex64 solve, an upcast of its solution, and a complex128 correction
warm-started from it:

1. solve `D x0 = b` in complex64 to a stage tolerance near the c64 floor;
2. set `x = x0` in complex128;
3. solve the c128 correction to the production tolerance.

The c64 stage is only a preconditioner; the final c128 solve and its
independently recomputed residual are authoritative.

The production program supports this through `--dtype c128` plus an initial
guess. On the public API:

```python
# x64 is the finished complex64 solution on the same gauge/source
x128 = solve_c128(b=b128, x0=x64.to(torch.complex128))
residual = norm(apply_D(x128) - b128) / norm(b128)
```

The stage tolerance optimum is `1e-3`–`1e-4`; chasing the c64 floor deeper is
wasted work.

## 2. Per-level mixed hierarchy

One c128 outer solve whose coarse level is a c64 hierarchy: the outer operator
and every residual stay c128, while the coarse solve runs in c64. This is the
QUDA `cuda_prec`/`sloppy` composition.

KUPL supports a two-level c128-fine/c64-coarse Legacy hierarchy. The coarse
c64 level is an independent native lattice set; the outer solve and the
reported residual remain c128. Torch exposes the same idea through
`pyqcu.torch.solver.LegacyCyclePreconditioner` and
`MixedPrecisionVCycle`.

This is an advanced option: it needs a complete hierarchy, and the coarse
precision is a solver choice, not a way to relax the final residual.

## Acceptance

* The final residual is always `||D x - b|| / ||b||` recomputed with the
  final-precision operator.
* c64 results must not be compared with c128 iteration counts: the c64 floor
  stops the stage early by design.
* A mixed-precision claim must state the outer precision, the coarse/fine
  precisions, the hierarchy depth, and the wall-clock sample policy.
* Single-sample wall-clock differences are not a speed-up. Repeated
  measurements on an exclusive node, with the coarse iterations recorded
  separately, are required for a production claim.

The exact native hierarchy knobs and measured ratios are developer material;
see {doc}`dev/performance`.
