# Quick start

This page is the shortest path from installation to a verified production
solve. The full program is in {doc}`usage`; this page only shows how to start
it.

## 1. Install and verify

```bash
pip install pyqcu
pyqcu --json        # package location and backend availability
pyqcu --selftest    # one small solve per available kernel
```

`SKIP` for KUPL or CUDA means that optional native library is not installed,
not that the installation failed. `FAIL` means the kernel ran and its
independent residual check failed.

## 2. Run the production program

Copy [`docs/en/guide/production.py`](guide/production.py) and run it. It reads
or generates a gauge field, stout-smears it, builds a Laplace-eigenvector
source, solves, verifies the true residual, and writes HDF5 + JSON:

```bash
# Torch kernel on CPU, small lattice
python production.py --kernel torch-qcu --dtype c64 --device cpu \
  --lat 8 8 8 16 --mass 0.05 --csw 1.160920226 --tol 1e-6 \
  --solver mg --levels 2 --dof 12 12 \
  --stout-nstep 1 --source laplace-eigen \
  --output solution.h5 --report report.json
```

Switch `--kernel` to `kupl-qcu` (CPU) or `cuda-qcu` (one process per
GPU/DCU). Omit `--grid` to derive the MPI rank grid from the world size.

## 3. Read the result

The program prints one summary line and writes `report.json`:

```text
kernel=torch-qcu solver=legacy-mg residual=9.8e-07 acceptance=2.4e-04 status=PASS
iters=50 timers=... total=4.5s
```

* `status=PASS` means the independently recomputed
  `||D x - b|| / ||b||` is below `max(10*tol, 2048*eps)`.
* `status=FAIL` means it is not; no solution file is published.
* Exit code 2 with `SKIP` means the requested native kernel is absent.

## 4. Where to go next

* {doc}`usage` — the complete annotated program, input/output formats, and
  every user option.
* {doc}`solvers` — solver selection and MG controls.
* {doc}`mixed_precision` — c64/c128 refinement.
* {doc}`install` — optional native builds.
* {doc}`troubleshooting` — common errors.
