# Performance measurement

PyQCU does not ship a benchmark promise. It ships the measurement protocol
that makes a result comparable. A number is only meaningful together with the
hardware identity, the operator, the precision, the source, and the
independently recomputed residual.

## What to record

Every performance row must state:

* **Hardware**: CPU model and core count, or GPU/DCU model, compute capability,
  memory, driver, and CUDA/DTK version. For CPU rows also record the NUMA
  binding and `OMP_NUM_THREADS`.
* **Build**: PyQCU version, native library path and SHA256, compiler flags
  (`sm_XX` for CUDA), and whether the library was built for this machine.
* **Physics**: lattice, mass/`kappa`, `csw`, boundary phase, smearing, gauge
  identity (file SHA256 or seed), and source type/site.
* **Solver**: backend, solver, tolerance, `max_iter`, multigrid levels/dof/MG
  grid, and restart.
* **Result**: iteration count, independent true residual, and the wall-clock
  sample policy (warmup, repeats, median/min/max).

The iteration count and the independent residual are machine-independent
criteria and must match item by item across machines. Wall-clock seconds may
be compared only between rows with the same hardware identity; CPU and GPU
rows are never combined into one speed-up.

## Acceptance

For complex64, the representable floor is about
`max(atol, 2048 * eps32) ≈ 2.4414e-4`. A `1e-10` request in complex64 stops at
the floor. For complex128, production solves use `1e-8`–`1e-10`.

The authoritative residual is always

```text
||D x - b|| / ||b||
```

recomputed with the final-precision operator, never the solver's recurrence
residual. The native KUPL/CUDA workers write this number into
`final_true_residual` in their JSON report.

## Reference configurations

These rows are examples of complete, reproducible setups, not a ranking. The
absolute seconds belong to the listed hardware only.

| Setup | Hardware | Lattice / dtype | Result |
|---|---|---|---|
| KUPL parity-Schur BiCGStab, 1 rank × 4 OpenMP threads | Intel i7-13620H, 1 NUMA node | `8×8×16×16`, c64 | 26 iterations, true residual 2.28e-7, solve 0.127 s |
| CUDA Clover BiCGStab, 1 process / 1 device | RTX 4060 Laptop, sm_89, CUDA 12.4 | `8×8×16×16`, c64 | 26 iterations, true residual 2.96e-7, solve 0.039 s |
| CUDA Legacy-MG vs QUDA GCR-MG | A100-PCIE-40GB | `32³×64`, c64 | QCU 0.2145 / 0.2195 / 0.2183 s at 1/2/4 ranks; QUDA 0.4824 / 0.3144 / 0.2875 s |

The third row is a historical GPU comparison and is reproducible only on the
same A100 class; see the developer reports under `docs/` for provenance.

## How to measure

Use the source-checkout drivers, not a hand-written timer. They separate the
solve window from the independent residual and report JSON.

```bash
# Generate a deterministic gauge field
python pyqcu/testing/simple/give_gauss_gauge.py \
  --lat 8 8 16 16 --seed 42 --sigma 0.1 --backend torch \
  --output gauge.h5

# KUPL whole solve + independent full-lattice residual
python pyqcu/testing/simple/kupl_bistabcg.py \
  --lat 8 8 16 16 --dtype c64 --mass 0.17 --csw 1.0 \
  --atol 1e-6 --max-iter 1000 --seed 42 --gauge gauge.h5 \
  --output solution.h5 --report report_kupl.json

# Torch MRHS shared-setup comparison (shared vs per-source hierarchy)
python pyqcu/testing/simple/torch_mrhs.py --lat 4 4 4 8 --batch 4 --levels 2
```

For scheduler runs use the production worker (see {doc}`../usage`); it
records the MPI grid, ranks, affinity, and the independent residual in one
JSON file.

## Memory

For `8×8×16×16` complex64 (16,384 sites):

| Object | Bytes |
|---|---|
| Gauge `[3,3,4,X,Y,Z,T]` | 4.72 MB |
| Fermion `[4,3,X,Y,Z,T]` | 1.57 MB |
| One parity Clover `[4,3,4,3,X,Y,Z,T/2]` | 9.44 MB |

The KUPL single-rank driver keeps four Clover tensors (about 52 MB) plus a
transient complex128 copy for the independent residual. The CUDA device
working set is the same order; the context and allocator dominate on such a
small lattice.

## Caveats

* Historical reports were produced on hardware and checkouts that are not
  available in this tree. Their absolute seconds are not a specification.
* A native library built for a different architecture can import but fail at
  the first call; record its path and SHA256.
* A single sample is not a measurement. Use warmup plus several repeats and
  report the median and spread.
* Cross-backend parity is checked with `python -m pyqcu.test` and the
  same-input drivers, not by comparing unrelated benchmark rows.

## Historical measurements (developer reference only)

These rows are retained as provenance. The hardware and checkouts are not part
of this tree; absolute seconds are not a user-facing specification, and CPU
and GPU rows are never combined into one speed-up.

| Case | Platform | Lattice / precision | Result | Comparison |
|---|---|---|---|---|
| CUDA BiCGStab vs QUDA | Tesla V100-SXM2-32GB, sm_70 | 24³×64, c64 | 0.147801 s / 18 iterations | QUDA 0.156680 s / 19 → 1.060× |
| KUPL parity-Schur BiCGStab | Intel Xeon E5-2696 v3, 18 cores | 24³×64, c64 | 8 ranks×2 threads: 7.532 s / 19 iterations | 1 rank×4 threads 19.229 s → 2.553× |
| CUDA Legacy-MG vs QUDA GCR-MG | A100-PCIE-40GB | 32³×64, c64 | 1/2/4 ranks: 0.2145 / 0.2195 / 0.2183 s | QUDA 0.4824 / 0.3144 / 0.2875 s → 2.2495× / 1.4323× / 1.3166× |
| CUDA native BiCGStab | A100-PCIE-40GB | 32³×64, c64 | 1 rank 0.1224 s; 2 ranks 0.1154 s | QUDA 0.1304 / 0.0961 s → 1.065× / 0.833× |
| CUDA Strict-MG vs QUDA aligned MG (historical, Strict is de facto deprecated) | Tesla V100-SXM2-32GB | 8×8×8×16, c64 | 0.021693 s / 10 iterations | QUDA 0.144755 s / 8 outer GCR → 6.673× |
| CUDA(HIP) Legacy-MG | DCU Pre-Wukong D160A1, gfx906 | 24³×64, c64 | 1/2/4 ranks: 0.3017 / 0.4619 / 1.0247 s | QUDA blocked; no ratio |

The release-time local measurement (`8x8x16x16`, c64) is in the reference
configuration table above.
