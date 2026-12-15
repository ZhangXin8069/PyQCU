#!/bin/bash
# QUDA-only smoke through the same orchestrator used by the production sweep.
# It checks that the PyQUDA venv (no torch, no h5py) can run the stock QUDA
# benchmark with a .npy source, including c64 BiCGStab/MG and the c128
# mixed-precision MG path.
#
#SBATCH --job-name=kunshan-quda-smoke
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=dcu:1
#SBATCH --time=00:20:00
#SBATCH --output=data/tmp/kunshan-bench/quda-smoke-%j.out

set -uo pipefail

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/quda-smoke"
LIME="/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime"
SOURCE="$REPO/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.h5"
SOURCE_NPY="$REPO/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.npy"

source "$HOME/env.sh" >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"
PYQCU_PY="/public/home/jiangxy_1/.venv/bin/python"

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
"$PYQUDA_PY" -V 2>&1
squeue -u "$USER" 2>&1 | head -5

python3 -B "$REPO/refer/huzc/bench_pyqcu_pyquda.py" \
    --lime "$LIME" --lat 24 24 24 64 \
    --source "$SOURCE" --quda-source "$SOURCE_NPY" \
    --mass -0.277 --csw 1.160920226 --t-boundary -1 \
    --ranks 1 --grid-mode t --mode sweep \
    --qcu-configs none --quda-configs all \
    --warmup 1 --repeat 2 \
    --pyqcu-python "$PYQCU_PY" --pyquda-python "$PYQUDA_PY" \
    --out-dir "$OUT" \
    --notes "raw LIME, point source [0,0,0,0], t=-1, QUDA-only smoke"
rc=$?
echo "=== orchestrator rc=$rc ==="
squeue -u "$USER" 2>&1 | head -5
