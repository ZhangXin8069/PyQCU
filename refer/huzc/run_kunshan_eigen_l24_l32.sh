#!/bin/bash
# Build the refer/sush-style Laplace-eigen sources for L24 and L32 only
# (the wall sources and stout 1x0.125 LIMEs were already written by job
# 131316072; the eigen step failed only because the 10-step stout unitarity
# check threshold was 1e-10 while 10 steps round off to ~5e-10).
#
#SBATCH --job-name=kunshan-eigen-src
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --time=00:30:00
#SBATCH --output=data/tmp/kunshan-bench/eigen-src-%j.out

set -uo pipefail
REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PY=$(command -v python)
OUT="$REPO/data/tmp/kunshan-bench"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:${LD_LIBRARY_PATH:-}"
export PYQCU_CUDA_LIB="$REPO/cpp/cuda/qcu/libqcu.so"
export OMP_NUM_THREADS=1

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
"$PY" -V 2>&1
squeue -u "$USER" 2>&1 | head -5

run() {
    local name=$1
    shift
    echo "=== $name ==="
    "$@"
    echo "=== $name rc=$? ==="
}

run eigen_l24 "$PY" -B "$REPO/refer/huzc/make_laplace_eigen_source.py" \
    --lime /public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime \
    --lat 24 24 24 64 \
    --out-h5 "$OUT/laplace_e0_L24x64_c128.h5" \
    --out-npy "$OUT/laplace_e0_L24x64_c128.npy" \
    --report "$OUT/laplace_e0_L24x64_c128.json" \
    --stout-nstep 10 --stout-rho 0.12 --stout-dir-ignore 4 \
    --t0 0 --spin 0 --ncv 300 --tol 1e-6 --atol 1e-6 --max-iter 400 \
    --seed 42 --backend cuda
run eigen_l32 "$PY" -B "$REPO/refer/huzc/make_laplace_eigen_source.py" \
    --lime /public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime \
    --lat 32 32 32 64 \
    --out-h5 "$OUT/laplace_e0_L32x64_c128.h5" \
    --out-npy "$OUT/laplace_e0_L32x64_c128.npy" \
    --report "$OUT/laplace_e0_L32x64_c128.json" \
    --stout-nstep 10 --stout-rho 0.12 --stout-dir-ignore 4 \
    --t0 0 --spin 0 --ncv 300 --tol 1e-6 --atol 1e-6 --max-iter 400 \
    --seed 42 --backend cuda

echo "=== eigen sources finished ==="
ls -l "$OUT"/laplace_e0_*.h5 "$OUT"/laplace_e0_*.npy "$OUT"/laplace_e0_*.json 2>&1
