#!/bin/bash
# L48x96 (48^3x96) best-config comparison on 2 nodes / 8 tasks / 8 DCU.
# PyQCU: BiCGStab c64/c128 + best Legacy-MG c64/c128 with the documented
# hierarchy (E20, mg-grid 4x4x4x4, nv3, in-run; c128 uses
# PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1) and pyqcu.tools.tune.
# QUDA: BiCGStab c64/c128 + MG n6 post8 c64/c128 (c128 mixed).
# Both sides read the same LIME and the same point source [4,3,48,48,48,96].
#
# Resource exception (AGENTS.md): L48 production MG jobs may use up to
# 16 tasks / 4 nodes; this job uses 2 nodes / 8 tasks (4 tasks/node,
# 4 CPUs/task, 4 DCU/node), within the standard single-job <=8 tasks limit.
#
#SBATCH --job-name=kunshan-l48-best-mg
#SBATCH --partition=kshdnormal
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=02:00:00
#SBATCH --output=data/tmp/kunshan-bench/l48-best-mg-%j.out

set -uo pipefail

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/L48/r8"
mkdir -p "$OUT"
LIME="${LIME_L48:-/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2400_L48x96_cfg_7000.lime}"
SRC_H5="$REPO/data/tmp/kunshan-bench/source_point_48x48x48x96_c128.h5"
SRC_NPY="$REPO/data/tmp/kunshan-bench/source_point_48x48x48x96_c128.npy"
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"

if [ ! -f "$SRC_H5" ] || [ ! -f "$SRC_NPY" ]; then
    echo "missing L48 source: $SRC_H5 or $SRC_NPY" >&2
    exit 2
fi
if [ ! -f "$LIME" ]; then
    echo "missing L48 LIME: $LIME" >&2
    exit 2
fi

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PY=$(command -v python)
pyquda_activate >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:${LD_LIBRARY_PATH:-}"
export PYQCU_CUDA_LIB="$REPO/cpp/cuda/qcu/libqcu.so"
export PYQCU_MPI_DEVICE_AWARE=0
export OMP_NUM_THREADS=1
export QUDA_ENABLE_TUNING=0
export PYQCU_QUDA_ARRAY_BACKEND=cupy

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "PY=$PY"
"$PY" -V 2>&1
sha256sum "$REPO/cpp/cuda/qcu/libqcu.so"
LIME_SHA=$(sha256sum "$LIME" | awk '{print $1}')
echo "LIME_SHA=$LIME_SHA"
squeue -u "$USER" 2>&1 | head -5

run() {
    local name=$1
    shift
    echo "=== $name ==="
    "$@"
    echo "=== $name rc=$? ==="
}

COMMON=(
    -B "$REPO/pyqcu/testing/simple/mpi/solve_case.py"
    --backend cuda
    --gauge "$LIME" --gauge-direct --gauge-sha256 "$LIME_SHA"
    --source "$SRC_H5" --source-direct
    --lat 48 48 48 96 --grid 1 1 1 8 --ranks 8
    --mass -0.277 --csw 1.160920225783 --t-boundary -1
    --warmup 1 --repeat 1 --omp-threads 4
    --bind-to none --map-by slot --libqcu default --build-device cuda
    --skip-solution-output
    --mpirun "$WRAP"
)

run bicg_c64 "$PY" "${COMMON[@]}" \
    --dtype c64 --atol 1e-6 --acceptance-atol 1e-6 \
    --levels 1 --outer bicgstab \
    --report "$OUT/bicg_c64.json"

run bicg_c128 "$PY" "${COMMON[@]}" \
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 \
    --levels 1 --outer bicgstab \
    --report "$OUT/bicg_c128.json"

MG_COMMON=(
    --levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20
    --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3
    --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5
    --tune-solver --tune-cache "$OUT/tune.json" --tune-budget 900
    --tune-repeat 1 --tune-force
)

run best_mg_c64 "$PY" "${COMMON[@]}" \
    --dtype c64 --atol 1e-6 --acceptance-atol 1e-6 \
    "${MG_COMMON[@]}" \
    --report "$OUT/best_mg_c64.json"

PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1 \
    run best_mg_c128 "$PY" "${COMMON[@]}" \
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 \
    "${MG_COMMON[@]}" \
    --report "$OUT/best_mg_c128.json"

QUDA_COMMON=(
    -B "$REPO/pyqcu/testing/quda/benchmark_quda_lime_mpi.py"
    --gauge "$LIME" --lat 48 48 48 96 --grid 1 1 1 8
    --mass -0.277 --csw 1.160920225783 --t-boundary -1
    --max-iter 2000 --source "$SRC_NPY" --warmups 1 --repeats 1
)

quda_run() {
    local name=$1
    shift
    env PYTHONPATH= PYQCU_QUDA_ARRAY_BACKEND=cupy QUDA_ENABLE_TUNING=0 \
        "$WRAP" -np 8 --oversubscribe --bind-to none \
        "$PYQUDA_PY" "${QUDA_COMMON[@]}" --report "$OUT/${name}.json" "$@"
}

run quda_bicg_c64 quda_run quda_bicg_c64 \
    --dtype c64 --tol 1e-6 --solver bicgstab
run quda_mg_c64 quda_run quda_mg_c64 \
    --dtype c64 --tol 1e-6 --solver mg --levels 2 --nvec 6 \
    --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8
run quda_mg_c128 quda_run quda_mg_c128 \
    --dtype c128 --tol 1e-8 --solver mg --levels 2 --nvec 6 \
    --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8
run quda_bicg_c128 quda_run quda_bicg_c128 \
    --dtype c128 --tol 1e-8 --solver bicgstab
run quda_bicg_c128_mixed quda_run quda_bicg_c128_mixed \
    --dtype c128 --tol 1e-8 --solver bicgstab --sloppy-precision single

echo "=== L48 best MG finished ==="
