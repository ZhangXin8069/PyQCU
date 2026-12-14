#!/bin/bash
# Build the [stout x source] matrix inputs for L24/L32:
#   - wall sources (t=0, all spin/color/spatial) HDF5 + npy;
#   - stout 1x0.125 (dir_ignore=4, staple_convention=quda) presmeared LIME
#     via refer/huzc/prestout_lime.py (one gauge for both solvers);
#   - refer/sush-style Laplace-eigen source: eigen gauge = raw LIME stout
#     10x0.12 dir_ignore=4, 3D covariant color Laplacian on the t=0 spatial
#     links, lowest Ritz (ncv=300), source only spin0/t0 nonzero, HDF5+npy.
#
# 1 DCU, 1 task; the heavy parts are 10-step GPU stout and the Lanczos solve.
#
#SBATCH --job-name=kunshan-sources
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --time=00:40:00
#SBATCH --output=data/tmp/kunshan-bench/sources-%j.out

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

# ---- wall sources ----
run wall_l24 "$PY" -B "$REPO/refer/huzc/make_point_source.py" \
    --kind wall --lat 24 24 24 64 --site 0 0 0 0 \
    --out-dir "$OUT" --name source_wall_24x24x24x64_t0_c128
run wall_l32 "$PY" -B "$REPO/refer/huzc/make_point_source.py" \
    --kind wall --lat 32 32 32 64 --site 0 0 0 0 \
    --out-dir "$OUT" --name source_wall_32x32x32x64_t0_c128

# ---- stout 1x0.125 presmeared LIME (same file for both solvers) ----
run stout_l24 "$PY" -B "$REPO/refer/huzc/prestout_lime.py" \
    --input /public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime \
    --output "$OUT/stout1_rho0.125_L24x64_cfg_9950.lime" \
    --mass -0.277 --csw 1.160920226 --nstep 1 --rho 0.125 \
    --dir-ignore 4 --device cuda \
    --report "$OUT/stout1_rho0.125_L24x64_cfg_9950.json"
run stout_l32 "$PY" -B "$REPO/refer/huzc/prestout_lime.py" \
    --input /public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime \
    --output "$OUT/stout1_rho0.125_L32x64_cfg_11000.lime" \
    --mass -0.277 --csw 1.160920226 --nstep 1 --rho 0.125 \
    --dir-ignore 4 --device cuda \
    --report "$OUT/stout1_rho0.125_L32x64_cfg_11000.json"

# ---- refer/sush-style Laplace-eigen sources ----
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

echo "=== sources job finished ==="
ls -l "$OUT"/source_wall_*.h5 "$OUT"/source_wall_*.npy \
      "$OUT"/stout1_*.lime "$OUT"/laplace_e0_*.h5 "$OUT"/laplace_e0_*.npy 2>&1
