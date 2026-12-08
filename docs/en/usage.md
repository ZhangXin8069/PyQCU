# Production program

This page is the user guide's main body: one complete, runnable multi-rank
program. It covers the normal production path end to end — HDF5 gauge input,
stout smearing, a Laplace-eigenvector source, the Wilson-Clover solve on any of
the three kernels, an independent true-residual check, and HDF5/JSON output
with hotspot timers.

The source of the program is
[`docs/en/guide/production.py`](guide/production.py). Copy it anywhere and run
it; no other file from this repository is required. It is the PyQCU
counterpart of a pyquda-style production driver: one program, one input
format, and one report across the three kernels.

## Run it

Native CPU kernel, four MPI ranks:

```bash
mpirun -np 4 python production.py \
  --kernel kupl-qcu --dtype c64 --device cpu \
  --gauge gauge_32x32x32x64_c64.h5 \
  --lat 32 32 32 64 --grid 2 2 1 1 \
  --mass -0.277 --csw 1.160920226 --tol 1e-9 \
  --solver mg --levels 1 \
  --stout-nstep 1 --stout-rho 0.125 \
  --source laplace-eigen \
  --output solution.h5 --report report.json
```

CUDA/DCU kernel, one process per device (one rank in this example):

```bash
mpirun -np 1 python production.py \
  --kernel cuda-qcu --dtype c64 --device cuda:0 \
  --gauge gauge_8x8x8x16_c64.h5 \
  --lat 8 8 8 16 --mass 0.05 --csw 1.160920226 \
  --tol 1e-6 --solver bicgstab \
  --stout-nstep 1 --source laplace-eigen \
  --output solution_cuda.h5 --report report_cuda.json
```

Torch kernel on CPU:

```bash
python production.py --kernel torch-qcu --dtype c64 --device cpu \
  --gauge gauge_8x8x8x16_c64.h5 --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226 --tol 1e-6 \
  --solver mg --levels 2 --dof 12 12 \
  --stout-nstep 1 --source laplace-eigen \
  --output solution_torch.h5 --report report_torch.json
```

If `--gauge` is omitted the program generates a small deterministic gauge
field on rank 0 and broadcasts it. That is convenient for a smoke test, not a
production input.

On Slurm, launch with `srun --mpi=pmix -n N`; a plain `srun` starts
independent singleton MPI processes. The program detects that case (one MPI
rank with a multi-task launcher) and exits instead of letting every process
write the same output file.

For a cross-kernel comparison, write the source once and pass the same HDF5
file to every kernel. Independently generated `--source laplace-eigen` vectors
can differ in a degenerate subspace, so the solutions are then not
comparable even though each independent residual is valid.

`--source laplace-eigen` solves the 3D eigenproblem on rank 0 and materializes
the full four-dimensional source there before broadcasting slabs. It is fine
at the smoke-test and medium volumes; for large production volumes, write the
source to HDF5 once and pass `--source source.h5`.

## User inputs

| Option | Meaning | Default |
|---|---|---|
| `--kernel` | `cuda-qcu`, `kupl-qcu`, or `torch-qcu` | `torch-qcu` |
| `--dtype` | `c64` or `c128` | `c64` |
| `--device` | Torch device string | `cpu`, or `cuda:<local-rank>` for `cuda-qcu` |
| `--gauge` | HDF5 gauge `[3,3,4,X,Y,Z,T]` | generated smoke-test field |
| `--source` | `laplace-eigen` or an HDF5 source `[4,3,X,Y,Z,T]` | `laplace-eigen` |
| `--lat` | global lattice `X Y Z T` | `8 8 8 16` |
| `--grid` | MPI rank grid `X Y Z T` | derived from the world size |
| `--mass`, `--csw` | Clover parameters (`kappa = 1/(2*mass+8)`) | `0.05`, `1.160920226` |
| `--tol` | relative solver tolerance | `1e-6` |
| `--max-iter` | iteration budget | `1000` |
| `--solver` | `auto`, `bicgstab`, or `mg` | `auto` |
| `--outer` | `auto` or `fgmres` (native MG) | `auto` |
| `--levels`, `--dof`, `--mg-grid`, `--min-size`, `--restart` | MG geometry and controls | `--levels`: 2 torch / 1 native |
| `--stout-nstep`, `--stout-rho`, `--stout-dir-ignore` | stout smearing | `1`, `0.125`, `4` |
| `--boundary-phase` | four-direction phase | `1 1 1 -1` |
| `--output`, `--report` | HDF5 solution and JSON report | `<output-dir>/solution.h5`, `report.json` |

`--solver auto` means Legacy-MG on `torch-qcu` and native BiCGStab on
`kupl-qcu`/`cuda-qcu`. Native multi-level MG needs coarse caches built by the
production worker; this sample supports `--solver mg --levels 1` there, which
is the native one-level legacy path. `--outer fgmres` sets the native qcu-mg
outer mode; deprecated multigrid outer modes are not accepted.

## Input and output formats

HDF5 dataset `data`, four spacetime axes last, canonical `xyzt` order:

| Object | Shape | Dtype |
|---|---|---|
| Gauge | `[3, 3, 4, X, Y, Z, T]` | complex64/128 |
| Source | `[4, 3, X, Y, Z, T]` | complex64/128 |
| Solution | `[4, 3, X, Y, Z, T]` | same as the solve |

The JSON report contains:

* `status`: `PASS`/`FAIL`, with exit code 0/1; `SKIP` and exit code 2 mean the
  requested native kernel is absent and nothing was measured;
* `kernel`, `solver`, `dtype`, `device`, `mass`, `csw`, `kappa`, `tol`;
* `iterations`, `converged`, `true_residual`, `acceptance`;
* `timers_seconds`: `read_gauge`/`generate_gauge`, `stout_smear`, `source`,
  `solve`, `residual`, `write_solution`, `total`;
* MPI geometry (`lattice`, `grid`, `local_lattice`, `local_starts`);
* the native library path and SHA-256, plus the relevant environment.

The authoritative residual is always recomputed with the final-precision
Torch operator:

```text
||D x - b|| / ||b||
```

The solver's recurrence residual is only a stopping diagnostic. A c64 solve
cannot beat the representable floor `max(10*tol, 2048*eps32) ≈ 2.44e-4`; use
c128 for production tolerances.

## Multiple right-hand sides (MRHS)

Many measurements need the same operator for several sources. Do **not** rebuild
the gauge/Clover setup for every source. Pass a batch to
[`guide/mrhs.py`](guide/mrhs.py), which uses
`pyqcu.solver.solve_mrhs_shared`: one setup, then one solve per right-hand side,
with an independent Torch true residual for every source.

```bash
python mrhs.py --kernel kupl-qcu --dtype c128 --device cpu \
  --lat 8 8 8 16 --mass 0.05 --csw 1.160920226 --tol 1e-6 \
  --batch 4 --source random --stout-nstep 1 \
  --output mrhs_solution.h5 --report mrhs_report.json
```

The program also runs the sequential baseline (a fresh setup for every source)
and reports `setup_seconds`, `shared_total_seconds`, `sequential_total_seconds`,
`speedup`, and the per-RHS `residual`/`iterations`. Every residual is
`||D x_i - b_i|| / ||b_i||` recomputed by an independent final-precision Torch
operator, not the solver recurrence.

Measured on one node (`8^3x16`, c128, mass 0.05, B=4):

| Kernel | Shared setup | Sequential | Speedup | Per-RHS residual |
|---|---:|---:|---:|---|
| kupl-qcu | 3.331 s | 3.773 s | 1.133x | 2.7e-8 … 7.2e-8 |
| torch-qcu | 67.900 s | 68.222 s | 1.005x | 8.9e-7 … 9.8e-7 |

The shared and sequential solutions agree to `8.5e-16` (KUPL) and bitwise
(Torch). The Torch setup is cheap relative to its solve, so the gain is small;
the native runtime/Clover build is the larger fixed cost. On a small
`4^3x8` c64 CUDA run the device/Clover setup dominates (`0.285 s` shared vs
`0.202 s` sequential, 0.71x at that size), so treat shared setup as a
large-volume or cached-hierarchy optimization. For a true batched Torch
recurrence, `pyqcu.solver.solve_mrhs` (block BiCGStab) is also public; it is
not the default because a batched contraction performs `B` times the flops on
a CPU.

The output is a batch HDF5 dataset `[batch, spin, color, X, Y, Z, T]`, so one
file holds all right-hand sides.

```{literalinclude} guide/mrhs.py
:language: python
```

## The complete program

```{literalinclude} guide/production.py
:language: python
```
