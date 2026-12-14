#!/bin/bash
# Standalone PyQCU Clover BiCGStab benchmark (applyCloverBistabCgQcu) on L24,
# 1 rank: homogeneous c128 vs the opt-in G40 mixed-precision path
# (PYQCU_CLOVER_BISTABCG_MIXED=1: c64 Krylov recursion + c128 reliable updates).
#
# The solve_case.py MG entry (applyCloverMultigridQcu) does NOT implement the
# G40 mixed switch; the standalone benchmark is the entry that calls
# applyCloverBistabCgQcu directly.  QUDA's comparator is
# benchmark_quda_lime_mpi.py --dtype c128 --sloppy-precision single.
#
#SBATCH --job-name=kunshan-qcu-bistabcg-mixed
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --time=00:30:00
#SBATCH --output=data/tmp/kunshan-bench/qcu-bistabcg-mixed-%j.out

set -uo pipefail

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/L24/r1/standalone"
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
export QUDA_ENABLE_TUNING=0

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
echo "PY=$PY"
"$PY" -V 2>&1
sha256sum "$REPO/cpp/cuda/qcu/libqcu.so"
squeue -u "$USER" 2>&1 | head -5

COMMON=(
    -B "$REPO/pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py"
    --gauge "$LIME"
    --lat 24 24 24 64 --grid 1 1 1 1
    --mass -0.277 --csw 1.160920226 --t-boundary -1
    --dtype c128 --atol 1e-8 --max-iter 2000
    --warmups 1 --repeats 3
    --source "$SRC"
)

run() {
    local name=$1
    shift
    echo "=== $name ==="
    "$@"
    echo "=== $name rc=$? ==="
}

run bicg_c128_full "$WRAP" -np 1 "$PY" "${COMMON[@]}" \
    --report "$OUT/bicg_c128_full.json"

PYQCU_CLOVER_BISTABCG_MIXED=1 PYQCU_CLOVER_BISTABCG_MIXED_VERBOSE=1 \
    run bicg_c128_mixed "$WRAP" -np 1 "$PY" "${COMMON[@]}" \
    --report "$OUT/bicg_c128_mixed.json"

echo "=== standalone 1-rank finished ==="
