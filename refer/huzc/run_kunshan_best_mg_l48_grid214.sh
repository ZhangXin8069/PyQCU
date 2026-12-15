#!/bin/bash
# L48x96 (48^3x96) best-config comparison on 2 nodes / 8 tasks / 8 DCU with
# PROCESS GRID [2,1,1,4].  Reason: Legacy in-run MG builds null vectors on the
# t/2 checkerboard extent fine_odd = (local_x, local_y, local_z, local_t/2),
# which must be divisible by mg_grid = (4,4,4,4).  Grid [1,1,1,8] gives
# local_t=12 -> fine_odd_t=6, not divisible by 4; build_in_run_mg_assets used
# to floor coarse_t to 1 and the native orthogonalization kernel faulted
# (KERNEL VMFault, job 131330190 steps .2/.3; guard added).  Grid [2,1,1,4]
# gives local [24,48,48,24] -> fine_odd [24,48,48,12] -> coarse [6,12,12,3].
# Same 8 ranks / 2 nodes / 8 DCU; both sides use the identical grid.
# PyQCU: BiCGStab c64/c128 + best Legacy-MG c64/c128 (E20, mg-grid 4x4x4x4,
# nv3, in-run; c128 PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1) + tune.
# QUDA: BiCGStab c64/c128 + MG n6 post8 c64/c128 + c128 mixed BiCGStab.
# Per-config logs go to $OUT/logs/<name>.log; ulimit -c 0 avoids multi-GB DCU
# crash core dumps filling the 50 GB /public quota.
# Final successful runs: c64 with --build-batch-size 4 (job 131340371);
# c128 with USE_FINE64=0 (PYQCU_MG_COARSE_C64=1 only, PYQCU_MG_FINE64 unset),
# --build-batch-size 2 (job 131342259) because the c64 fine mirror (~2 GB) plus
# FGMRES tune vectors (~2.8 GB) exceeds the 16 GB DCU (job 131341528 OOM).
# All rows are aggregated in docs/kunshan_pyquda_pyqucu_measurements-xlsx.md.
#
#SBATCH --job-name=kunshan-l48-g214
#SBATCH --partition=kshdnormal
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=02:00:00
#SBATCH --output=data/tmp/kunshan-bench/l48-g214-%j.out

set -uo pipefail
ulimit -c 0 2>/dev/null || true

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/L48/r8_grid214"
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
    mkdir -p "$OUT/logs"
    "$@" 2>&1 | tee "$OUT/logs/${name}.log"
    local rc=${PIPESTATUS[0]}
    echo "=== $name rc=$rc ==="
    return 0
}

COMMON=(
    -B "$REPO/pyqcu/testing/simple/mpi/solve_case.py"
    --backend cuda
    --gauge "$LIME" --gauge-direct --gauge-sha256 "$LIME_SHA"
    --source "$SRC_H5" --source-direct
    --lat 48 48 48 96 --grid 2 1 1 4 --ranks 8
    --mass -0.277 --csw 1.160920225783 --t-boundary -1
    --warmup 1 --repeat 1 --omp-threads 4
    --bind-to none --map-by slot --libqcu default --build-device cuda
    --skip-solution-output
    --mpirun "$WRAP"
)

if [ "${ONLY_PYCU_MG:-0}" != "1" ]; then
run bicg_c64 "$PY" "${COMMON[@]}" \
    --dtype c64 --atol 1e-6 --acceptance-atol 1e-6 \
    --levels 1 --outer bicgstab \
    --report "$OUT/bicg_c64.json"

run bicg_c128 "$PY" "${COMMON[@]}" \
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 \
    --levels 1 --outer bicgstab \
    --report "$OUT/bicg_c128.json"
fi

MG_COMMON=(
    --levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20
    --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3
    --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5
    --tune-solver --tune-cache "$OUT/tune.json" --tune-budget 900
    --tune-repeat 1 --tune-force
)

if [ "${SKIP_MG_C64:-0}" != "1" ]; then
run best_mg_c64 "$PY" "${COMMON[@]}" \
    --dtype c64 --atol 1e-6 --acceptance-atol 1e-6 \
    "${MG_COMMON[@]}" --build-batch-size "${BUILD_BATCH_SIZE:-4}" \
    --report "$OUT/best_mg_c64.json"
fi

if [ "${USE_FINE64:-1}" = "1" ]; then
PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1 \
    run best_mg_c128 "$PY" "${COMMON[@]}" \
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 \
    "${MG_COMMON[@]}" --build-batch-size "${BUILD_BATCH_SIZE_C128:-2}" \
    --report "$OUT/best_mg_c128.json"
else
PYQCU_MG_COARSE_C64=1 \
    run best_mg_c128 "$PY" "${COMMON[@]}" \
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 \
    "${MG_COMMON[@]}" --build-batch-size "${BUILD_BATCH_SIZE_C128:-2}" \
    --report "$OUT/best_mg_c128.json"
fi

QUDA_COMMON=(
    -B "$REPO/pyqcu/testing/quda/benchmark_quda_lime_mpi.py"
    --gauge "$LIME" --lat 48 48 48 96 --grid 2 1 1 4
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

if [ "${ONLY_PYCU_MG:-0}" != "1" ]; then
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
fi

echo "=== L48 grid [2,1,1,4] best MG finished ==="
