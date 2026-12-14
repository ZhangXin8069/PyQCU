#!/bin/bash
# 2-rank (2 DCU, grid [1,1,1,2]) best-config comparison, L24x64 and L32x64.
# Completes the 1/2/4-rank coverage required by the task book; raw LIME,
# point source [0,0,0,0], t=-1, each side's measured best config:
#   PyQCU: bicg_c64, bicg_c128
#   QUDA : bicg_c64, bicg_c128_mixed (--sloppy-precision single)
#
#SBATCH --job-name=kunshan-2rank
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:2
#SBATCH --time=02:00:00
#SBATCH --output=data/tmp/kunshan-bench/2rank-%j.out

set -uo pipefail
ulimit -c 0 2>/dev/null || true
REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT_ROOT="$REPO/data/tmp/kunshan-bench"
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"
source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PYQCU_PY=$(command -v python)
pyquda_activate >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"
echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
squeue -u "$USER" 2>&1 | head -5

run_case() {
    local tag=$1 lat=$2 lime=$3 src_h5=$4 src_npy=$5 repeat=$6
    local out="$OUT_ROOT/${tag}/r2/best"
    echo "=== 2-rank $tag -> $out ==="
    python3 -B "$REPO/refer/huzc/bench_pyqcu_pyquda.py" \
        --pyqcu-python "$PYQCU_PY" --pyquda-python "$PYQUDA_PY" \
        --mpirun "$WRAP" \
        --lime "$lime" --source "$src_h5" --quda-source "$src_npy" \
        --lat $lat --mass -0.277 --csw 1.160920226 --t-boundary -1 \
        --ranks 2 --grid-mode t --mode sweep \
        --qcu-configs bicg_c64,bicg_c128 \
        --quda-configs bicg_c64,bicg_c128_mixed \
        --qcu-gauge-direct --qcu-source-direct \
        --no-solution-output \
        --warmup 1 --repeat "$repeat" \
        --out-dir "$out"
    echo "=== 2-rank $tag rc=$? ==="
}

run_case L24 "24 24 24 64" \
    /public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime \
    "$OUT_ROOT/source_point_24x24x24x64_c128.h5" \
    "$OUT_ROOT/source_point_24x24x24x64_c128.npy" 3
run_case L32 "32 32 32 64" \
    /public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime \
    "$OUT_ROOT/source_point_32x32x32x64_c128.h5" \
    "$OUT_ROOT/source_point_32x32x32x64_c128.npy" 2
echo "=== 2-rank finished ==="
