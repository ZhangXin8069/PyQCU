#!/bin/bash
# Short 1-DCU smoke for the new code paths before the 4-DCU best-MG/matrix jobs:
#   --tune-solver (pyqcu.tools.tune) + per-solve iteration fields + in-run MG
#   + --stout-already-applied (presmeared LIME) + the tune candidate mu_pre.
# Uses an 8x8x8x16 prefix sub-volume of the L24 geometries (non-periodic
# seams; code-path smoke only, not a physics/performance result).
#
#SBATCH --job-name=kunshan-smoke-tune
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --time=00:15:00
#SBATCH --output=data/tmp/kunshan-bench/smoke-tune-%j.out

set -uo pipefail
REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/smoke_tune"
mkdir -p "$OUT"
RAW_LIME="/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime"
STOUT_LIME="$REPO/data/tmp/kunshan-bench/stout1_rho0.125_L24x64_cfg_9950.lime"
SRC="$REPO/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.h5"
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PY=$(command -v python)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:${LD_LIBRARY_PATH:-}"
export PYQCU_CUDA_LIB="$REPO/cpp/cuda/qcu/libqcu.so"
export PYQCU_MPI_DEVICE_AWARE=0
export OMP_NUM_THREADS=1

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
"$PY" -V 2>&1
squeue -u "$USER" 2>&1 | head -5

BASE=(
    -B "$REPO/pyqcu/testing/simple/mpi/solve_case.py"
    --backend cuda
    --lat 8 8 8 16 --grid 1 1 1 1 --ranks 1
    --mass -0.277 --csw 1.160920226 --t-boundary -1
    --levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20
    --dof 12 12 --mg-grid 2 2 2 2 --nv-iters 1
    --coarse-max-iter 5 --coarse-tol-factor 1e4 --restart 5
    --warmup 0 --repeat 1 --omp-threads 1
    --bind-to none --map-by slot --libqcu default --build-device cuda
    --tune-solver --tune-budget 120 --tune-repeat 1 --tune-force
    --mpirun "$WRAP"
)

run() {
    local name=$1
    shift
    echo "=== $name ==="
    "$@"
    echo "=== $name rc=$? ==="
}

run tune_c64_raw "$PY" "${BASE[@]}" \
    --gauge "$RAW_LIME" --source "$SRC" \
    --dtype c64 --atol 1e-6 --acceptance-atol 1e-6 \
    --tune-cache "$OUT/tune_cache_c64.json" \
    --report "$OUT/report_c64.json" --output "$OUT/tune_c64.h5"

PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1 \
    run tune_c128_stout "$PY" "${BASE[@]}" \
    --gauge "$STOUT_LIME" --source "$SRC" \
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 \
    --stout-nstep 1 --stout-rho 0.125 --stout-dir-ignore 4 \
    --stout-already-applied \
    --tune-cache "$OUT/tune_cache_c128.json" \
    --report "$OUT/report_c128.json" --output "$OUT/tune_c128.h5"

echo "=== smoke tune finished ==="
python3 - <<EOF
import json
from pathlib import Path
for n in ("report_c64", "report_c128"):
    p = Path("$OUT") / f"{n}.json"
    if not p.is_file():
        print(n, "NO REPORT"); continue
    r = json.loads(p.read_text())
    t = r.get("tuning") or {}
    print(n, "status", r.get("status"), "outer", r.get("outer"),
          "mu_pre", r.get("mu_pre"), "mu_post", r.get("mu_post"),
          "iters", r.get("iterations"), "per", r.get("iterations_per_solve"),
          "stout", r.get("stout"), "tres", r.get("final_true_residual"),
          "best", t.get("best_label"), t.get("best_seconds"))
EOF
