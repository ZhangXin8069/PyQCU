# Testing and benchmarks

There are two test ports, split by whether they ship in the wheel.

## Formal quick port: `python -m pyqcu.test`

Shipped in sdist/wheel and runnable from an installed package. It uses
stdlib-only imports at module load and covers 31 tier-0 cross-backend
correctness gates (`[8,8,8,16]`, c64, single rank, no data files).

```bash
python -m pyqcu.test --quick
python -m pyqcu.test --list          # cases and effective configuration
python -m pyqcu.test --json
python -m pyqcu.test --only kupl/solve/bistabcg \
  --lattice-size 8 8 8 16 --backend kupl --solver bicgstab
```

The expansion options (`--lattice-size`, `--lattice-grid`, `--mg-grid`,
`--gauge`, `--source`, `--mass`/`--kappa`/`--csw`, `--solver`/`--dslash`,
`--device`, and the `cpu`/`dcu`/`npu` backend aliases) change parameters and
case selection only. `--mode list/prepare/prewarm/solve/merge/run/validate`
is the full-mode ledger with resumable rows/CSV. `--threads` is applied by the
Torch runner and recorded by the KUPL/CUDA runners.

Cross-backend correctness claims — iteration counts, true residuals, solution
vectors, dslash outputs — should be produced by this port, not by an ad-hoc
script: it has unified criteria (`policy.py`), independent residual
recomputation, explicit SKIP vs PASS, and CSV/JUnit/Markdown ledgers.

## Source-only suites: `pyqcu/testing/`

Integration, performance, QUDA/PyQUDA, HPC, and historical regression suites.
This package is intentionally excluded from the wheel.

```bash
cd pyqcu/testing && pytest .
mpirun -np 4 python pyqcu/testing/python/conftest.py
```

The `conftest.py` files are manual entry points; uncomment the functions to
run. The production drivers live under `pyqcu/testing/simple/`:

| Driver | Purpose |
|---|---|
| `simple/solve_case.py` | One cold solve on CUDA/KUPL/QUDA with an atomic HDF5 solution |
| `simple/mpi/worker.py` | Production MPI worker: LIME/HDF5 input, stout, native MG caches, JSON ledger |
| `simple/qcu_multigrid.py` | CUDA Worker launcher with rank/grid automation |
| `simple/kupl_multigrid.py` | KUPL native MG/BiCGStab worker |
| `simple/torch_mrhs.py`, `simple/kupl_mrhs.py` | Shared-setup multiple right-hand sides |
| `simple/compare_three_way.py` | Performance measurement, not correctness |

`docs/examples.md` in the source checkout maps every migrated path and lists
the common commands. `docs/testing_workflow.md` documents the full workflow,
including environment setup, native builds, and failure reproduction.

## SKIP is not PASS

`SKIP` means an input or backend was absent (for example, a source tree
without an in-place CUDA bridge). It must not enter a comparison table, a
speed-up, or a "both backends agree" statement. A numeric mismatch is `FAIL`;
it is never converted into a skip.

## Resource discipline

On a shared cluster, read `skills/pyqcu-env-*/SKILL.md` before running native
or DCU/GPU jobs. Submit through the scheduler, respect the job-size limits,
and cancel leftovers. Do not run the full suite on a shared login node.
