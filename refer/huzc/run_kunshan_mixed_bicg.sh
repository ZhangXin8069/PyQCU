#!/bin/bash
# Supplement: multi-rank Legacy-MG mixed-hierarchy measurements
# (applyCloverMultigridQcu run_mixed(): c128 fine + c64 coarse/fine64, fixed
# --outer bicgstab, no tuning; log "Mixed-precision BiCGStab: N fine iterations").
# SEVERE TEST BUG CORRECTION (I31): this is a Legacy-MG solver, NOT the
# standalone Clover BiCGStab solver (applyCloverBistabCgQcu G40).  The old
# config name bicg_c128_mixed_mg was a misnomer; use mg_mixed_hierarchy.
# Historical filename and report directory (mixed_bicg_cuda) are retained for
# evidence; do not label these results as QCU mixed-precision BiCGStab.
#
# PHASE: l24_r4 | r2  (l24_r4 = L24 4-rank raw point; r2 = L24 and L32
# 2-rank raw point on grid [1,1,1,2])
#
#SBATCH --job-name=kunshan-mixed-bicg
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=00:40:00
#SBATCH --output=data/tmp/kunshan-bench/mixed-bicg-%j.out

set -uo pipefail
ulimit -c 0 2>/dev/null || true
REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT_ROOT=${OUT_ROOT:-$REPO/data/tmp/kunshan-bench}
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"
LIME_L24="${LIME_L24:-/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime}"
LIME_L32="${LIME_L32:-/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime}"
PHASE=${1:-${PHASE:-l24_r4}}

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PYQCU_PY=$(command -v python)
pyquda_activate >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} phase=$PHASE ==="
echo "PYQCU_PY=$PYQCU_PY PYQUDA_PY=$PYQUDA_PY"
"$PYQCU_PY" -V 2>&1
sha256sum "$REPO/cpp/cuda/qcu/libqcu.so" 2>&1
squeue -u "$USER" 2>&1 | head -5

run_mixed() {
    local tag=$1 lat_a=$2 lime=$3 ranks=$4 repeat=$5
    local lat_name=${tag}
    local out="$OUT_ROOT/${lat_name}/r${ranks}/mixed_bicg_cuda"
    local src_h5="$OUT_ROOT/source_point_${lat_a// /x}_c128.h5"
    local src_npy="$OUT_ROOT/source_point_${lat_a// /x}_c128.npy"
    echo "=== MG run_mixed mixed hierarchy (NOT Clover BiCGStab) $tag r$ranks -> $out ==="
    python3 -B "$REPO/refer/huzc/bench_pyqcu_pyquda.py" \
        --pyqcu-python "$PYQCU_PY" --pyquda-python "$PYQUDA_PY" \
        --mpirun "$WRAP" \
        --lime "$lime" --source "$src_h5" --quda-source "$src_npy" \
        --lat $lat_a --mass -0.277 --csw 1.160920226 --t-boundary -1 \
        --ranks "$ranks" --grid-mode t --mode sweep \
        --qcu-configs mg_mixed_hierarchy --quda-configs none \
        --qcu-gauge-direct --qcu-source-direct \
        --no-solution-output \
        --warmup 1 --repeat "$repeat" \
        --notes "supplement: multi-rank Legacy-MG run_mixed mixed hierarchy (NOT Clover BiCGStab; c128 fine + c64 coarse/fine64, fixed outer=bicgstab; no tuning)" \
        --out-dir "$out"
    echo "=== MG run_mixed mixed hierarchy (NOT Clover BiCGStab) $tag r$ranks rc=$? ==="
}

if [ "$PHASE" = "l24_r4" ]; then
    run_mixed L24 "24 24 24 64" "$LIME_L24" 4 3
elif [ "$PHASE" = "r2" ]; then
    run_mixed L24 "24 24 24 64" "$LIME_L24" 2 3
    run_mixed L32 "32 32 32 64" "$LIME_L32" 2 2
else
    echo "unknown phase $PHASE (l24_r4|r2)" >&2
    exit 2
fi
echo "=== MG run_mixed mixed-hierarchy supplement finished (NOT Clover BiCGStab) ==="
