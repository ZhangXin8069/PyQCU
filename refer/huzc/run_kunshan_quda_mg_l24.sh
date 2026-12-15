#!/bin/bash
# L24x64 4-rank QUDA MG / mixed-BiCGStab best-config sweep on the raw LIME
# + point source, to make sure the QUDA side is also at its best MG setting:
#   nvec6 post8/4/12/16, pre1+post8, levels3 post8 (c64 and c128),
#   plus c128 BiCGStab with sloppy=single (mixed) and homogeneous double.
#
#SBATCH --job-name=kunshan-quda-mg-l24
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=00:40:00
#SBATCH --output=data/tmp/kunshan-bench/quda-mg-l24-%j.out

set -uo pipefail
REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/L24/r4/quda_mg_sweep"
mkdir -p "$OUT"
LIME="/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime"
SRC="$REPO/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.npy"
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_activate >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"
export QUDA_ENABLE_TUNING=0
export PYQCU_QUDA_ARRAY_BACKEND=cupy

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
echo "PYQUDA_PY=$PYQUDA_PY"
squeue -u "$USER" 2>&1 | head -5

BASE=(
    -B "$REPO/pyqcu/testing/quda/benchmark_quda_lime_mpi.py"
    --gauge "$LIME" --lat 24 24 24 64 --grid 1 1 1 4
    --mass -0.277 --csw 1.160920226 --t-boundary -1
    --max-iter 2000 --source "$SRC" --warmups 1 --repeats 3
)

run() {
    local name=$1
    shift
    echo "=== $name ==="
    env PYTHONPATH= "$WRAP" -np 4 --oversubscribe --bind-to none \
        "$PYQUDA_PY" "${BASE[@]}" --report "$OUT/${name}.json" "$@"
    echo "=== $name rc=$? ==="
}

for spec in "c64 1e-6 2 6 0 8" "c64 1e-6 2 6 0 4" "c64 1e-6 2 6 0 12" \
            "c64 1e-6 2 6 1 8" "c64 1e-6 3 6 0 8" \
            "c128 1e-8 2 6 0 8" "c128 1e-8 2 6 0 4" "c128 1e-8 2 6 0 12" \
            "c128 1e-8 2 6 1 8" "c128 1e-8 3 6 0 8"; do
    set -- $spec
    dtype=$1; tol=$2; levels=$3; nvec=$4; pre=$5; post=$6
    run "mg_${dtype}_l${levels}_n${nvec}_pre${pre}_post${post}" \
        --dtype "$dtype" --tol "$tol" --solver mg \
        --levels "$levels" --nvec "$nvec" --mg-block 2 2 2 2 \
        --nu-pre "$pre" --nu-post "$post"
done

run "bicg_c128_mixed" --dtype c128 --tol 1e-8 --solver bicgstab \
    --sloppy-precision single
run "bicg_c128_full" --dtype c128 --tol 1e-8 --solver bicgstab

echo "=== QUDA MG L24 sweep finished ==="
