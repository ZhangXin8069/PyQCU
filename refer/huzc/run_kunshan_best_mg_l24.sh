#!/bin/bash
# L24x64 4-rank PyQCU best-config Legacy-MG run using PyQCU's own tuner
# (pyqcu.tools.tune via worker --tune-solver) on the documented production
# hierarchy (docs/mg_legacy_tune_20261212.md + skills/pyqcu-multigrid/SKILL.md):
#   E20 (--dof 12 20), --mg-grid 4 4 4 4, --nv-iters 3, FGMRES + MR,
#   --coarse-max-iter 8, --coarse-tol-factor 1e9, --restart 5,
#   in-run hierarchy (no coarse cache; PYQCU_MG_COARSE_C64=1 for the c128
#   run with PYQCU_MG_FINE64=1).  The tuner measures the outer/mu_pre/mu_post
#   candidates on this exact operator and writes the winner to the tune cache.
#
# The earlier sweep used grid2/E12/mu_post20 (in-run), which is NOT the
# documented best MG set; this job measures the best set and records the
# per-solve iteration counts of both FGMRES and the native BiCGStab outer.
#
#SBATCH --job-name=kunshan-best-mg-l24
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=00:40:00
#SBATCH --output=data/tmp/kunshan-bench/best-mg-l24-%j.out

set -uo pipefail

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/L24/r4/best_mg"
mkdir -p "$OUT"
LIME="${LIME_L24:-/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime}"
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
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "PY=$PY"
"$PY" -V 2>&1
sha256sum "$REPO/cpp/cuda/qcu/libqcu.so"
squeue -u "$USER" 2>&1 | head -5

BASE=(
    -B "$REPO/pyqcu/testing/simple/mpi/solve_case.py"
    --backend cuda
    --gauge "$LIME" --source "$SRC"
    --lat 24 24 24 64 --grid 1 1 1 4 --ranks 4
    --mass -0.277 --csw 1.160920226 --t-boundary -1
    --levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20
    --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3
    --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5
    --warmup 1 --repeat 3 --omp-threads 4
    --bind-to none --map-by slot --libqcu default --build-device cuda
    --tune-solver --tune-cache "$OUT/tune.json" --tune-budget 600
    --tune-repeat 1 --tune-force
    --mpirun "$WRAP"
)

run() {
    local name=$1
    shift
    echo "=== $name ==="
    "$@"
    echo "=== $name rc=$? ==="
}

run tune_c64 "$PY" "${BASE[@]}" \
    --dtype c64 --atol 1e-6 --acceptance-atol 1e-6 \
    --report "$OUT/tune_c64.json" --output "$OUT/tune_c64.h5"

PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1 \
    run tune_c128 "$PY" "${BASE[@]}" \
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 \
    --report "$OUT/tune_c128.json" --output "$OUT/tune_c128.h5"

echo "=== best MG L24 finished ==="
python3 - <<EOF
import json
from pathlib import Path
for name in ("tune_c64", "tune_c128"):
    p = Path("$OUT") / f"{name}.json"
    if not p.is_file():
        print(name, "NO REPORT")
        continue
    r = json.loads(p.read_text())
    t = r.get("tuning") or {}
    print(name, "status", r.get("status"),
          "outer", r.get("outer"), "mu_pre", r.get("mu_pre"),
          "mu_post", r.get("mu_post"),
          "solve", r.get("wall_seconds"),
          "iters", r.get("iterations"),
          "tres", r.get("final_true_residual"),
          "setup", (r.get("in_run_setup") or {}).get("total_seconds"),
          "best", t.get("best_label"), t.get("best_seconds"),
          "cached", t.get("cached"))
EOF
