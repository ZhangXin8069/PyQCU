#!/bin/bash
# PyQCU mixed-precision probe on L24x64 (4 DCU, srun-bound ranks).
#
# Working path (job 131309968 / 131306996 lessons):
#   1. two-stage c128 with the IN-RUN c64 hierarchy: PYQCU_MG_COARSE_C64=1
#      makes build_in_run_mg_assets() build complex64 coarse assets and sets
#      the stage runtime's _MG_NUM_LEVEL_; no --coarse-cache is needed.
#      (The cold build_full_mg_cache.py path OOMed on 16 GiB at L24 4-rank in
#      job 131306996; the in-run builder is the proven L24 path.)
#   2. homogeneous c128 2-level MG with --omp-threads 1 (the probe's first
#      run silently used the solve_case default omp-threads=8).
#
# The standalone applyCloverBistabCgQcu c128 mixed path (G40) is a separate
# single-rank entry: see run_qcu_bistabcg_mixed.sh.
#
#SBATCH --job-name=kunshan-mixed-probe
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=00:30:00
#SBATCH --output=data/tmp/kunshan-bench/mixed-probe-%j.out

set -uo pipefail

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/L24/r4/mixed"
mkdir -p "$OUT"
CASE="$REPO/data/mpi_simple/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950_24x24x24x64_mm0p277_s42_47ecc1736d9e"
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PY=$(command -v python)

COMMON=(
    -B "$REPO/pyqcu/testing/simple/mpi/solve_case.py"
    --backend cuda
    --gauge "$CASE/gauge_global_c128.h5"
    --source "$CASE/source_global_c128.h5" --source-direct
    --lat 24 24 24 64 --grid 1 1 1 4 --ranks 4
    --mass -0.277 --csw 1.160920226 --t-boundary -1
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 --max-iter 2000
    --levels 2 --outer fgmres --mu-pre 0 --mu-post 20
    --dof 12 12 --mg-grid 2 2 2 2 --coarse-max-iter 5
    --warmup 1 --repeat 3 --omp-threads 1 --bind-to none --map-by slot
    --libqcu default --build-device cuda --mpirun "$WRAP"
)

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
echo "PY=$PY"
squeue -u "$USER" 2>&1 | head -5

run() {
    local name=$1
    shift
    echo "=== $name ==="
    "$@"
    echo "=== $name rc=$? ==="
}

PYQCU_MG_COARSE_C64=1 run two_stage_inrun "$PY" "${COMMON[@]}" \
    --two-stage --two-stage-atol 1e-5 --two-stage-max-iter 2000 \
    --report "$OUT/two_stage_inrun.json" --output "$OUT/two_stage_inrun.h5"

run mg_l2_c128 "$PY" "${COMMON[@]}" \
    --report "$OUT/mg_l2_c128_omp1.json" --output "$OUT/mg_l2_c128_omp1.h5"

echo "=== mixed probe finished ==="
python3 - <<EOF
import json
from pathlib import Path
for name in ("two_stage_inrun", "mg_l2_c128_omp1"):
    p = Path("$OUT") / f"{name}.json"
    if not p.is_file():
        print(name, "NO REPORT")
        continue
    r = json.loads(p.read_text())
    print(name, "status", r.get("status"), "wall", r.get("wall_seconds"),
          "tres", r.get("final_true_residual"),
          "two_stage_s", r.get("two_stage_seconds"))
EOF
