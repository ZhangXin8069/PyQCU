#!/bin/bash
# Smoke test for the PyQCU-vs-PyQUDA production benchmark on Kunshan (SCNet).
#
# One DCU, one MPI rank.  It answers the questions the benchmark depends on:
#   1. Does the PyQUDA venv run c64 BiCGStab and c64 MG on a real LIME gauge?
#   2. Does the same build accept a c128 MG request (mixed precision path)?
#   3. Does the freshly built PyQCU DCU bridge run fine-only FGMRES/BiCGStab?
#   4. Does the PyQCU two-level in-run MG hierarchy build and solve?
#   5. Does PyQCU's stout kernel produce a valid, unitary LIME file?
#
# Every step is allowed to fail without stopping the job; the exit code is
# printed as "STEP <name> rc=<n>" so the log is the evidence.
#
#SBATCH --job-name=kunshan-bench-smoke
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --time=00:40:00
#SBATCH --output=data/tmp/kunshan-bench/smoke-%j.out

set -uo pipefail

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2

OUT="$REPO/data/tmp/kunshan-bench/smoke"
mkdir -p "$OUT/native-logs"
LIME="/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime"
SOURCE="$REPO/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.h5"
SOURCE_NPY="$REPO/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.npy"
MASS="-0.277"
CSW="1.160920226"
LAT="24 24 24 64"

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PYQCU_PY=$(command -v python)
pyquda_activate >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
echo "SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "ROCM_PATH=${ROCM_PATH:-unset}"
echo "QUDA_PATH=${QUDA_PATH:-unset}"
echo "PYQCU_PY=$PYQCU_PY"
echo "PYQUDA_PY=$PYQUDA_PY"
echo "UCX_MODULES=${UCX_MODULES:-unset}"
"$PYQUDA_PY" -V 2>&1
"$PYQCU_PY" -V 2>&1
module list 2>&1 || true
rocm-smi -L 2>&1 || true
sha256sum "$REPO/cpp/cuda/qcu/libqcu.so" "$QUDA_PATH/lib/libquda.so" 2>&1
squeue -u "$USER" 2>&1 | head -5

run_step() {
    local name=$1
    shift
    echo "=== STEP $name ==="
    "$@"
    local rc=$?
    echo "STEP $name rc=$rc"
    return 0
}

# ---------------------------------------------------------------------------
# PyQUDA / QUDA side
# ---------------------------------------------------------------------------
run_step quda_import env PYTHONPATH="" "$PYQUDA_PY" -c \
    'import pyquda, pyquda_utils, cupy, mpi4py; print("pyquda", pyquda.__version__, "utils", pyquda_utils.__version__, "cupy", cupy.__version__)'

run_step quda_bicg_c64 env PYTHONPATH="" PYQCU_QUDA_ARRAY_BACKEND=cupy QUDA_ENABLE_TUNING=0 \
    mpirun -np 1 --oversubscribe --bind-to none \
    "$PYQUDA_PY" -B pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge "$LIME" --lat $LAT --grid 1 1 1 1 \
    --mass "$MASS" --csw "$CSW" --t-boundary -1 \
    --dtype c64 --solver bicgstab --tol 1e-6 --max-iter 2000 \
    --source "$SOURCE_NPY" --warmups 1 --repeats 1 \
    --report "$OUT/quda_bicg_c64.json"

run_step quda_mg_c64 env PYTHONPATH="" PYQCU_QUDA_ARRAY_BACKEND=cupy QUDA_ENABLE_TUNING=0 \
    mpirun -np 1 --oversubscribe --bind-to none \
    "$PYQUDA_PY" -B pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge "$LIME" --lat $LAT --grid 1 1 1 1 \
    --mass "$MASS" --csw "$CSW" --t-boundary -1 \
    --dtype c64 --solver mg --levels 2 --nvec 6 \
    --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8 \
    --tol 1e-6 --max-iter 2000 \
    --source "$SOURCE_NPY" --warmups 1 --repeats 1 \
    --report "$OUT/quda_mg_c64_n6.json"

run_step quda_bicg_c128 env PYTHONPATH="" PYQCU_QUDA_ARRAY_BACKEND=cupy QUDA_ENABLE_TUNING=0 \
    mpirun -np 1 --oversubscribe --bind-to none \
    "$PYQUDA_PY" -B pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge "$LIME" --lat $LAT --grid 1 1 1 1 \
    --mass "$MASS" --csw "$CSW" --t-boundary -1 \
    --dtype c128 --solver bicgstab --tol 1e-8 --max-iter 2000 \
    --source "$SOURCE_NPY" --warmups 1 --repeats 1 \
    --report "$OUT/quda_bicg_c128.json"

run_step quda_mg_c128 env PYTHONPATH="" PYQCU_QUDA_ARRAY_BACKEND=cupy QUDA_ENABLE_TUNING=0 \
    mpirun -np 1 --oversubscribe --bind-to none \
    "$PYQUDA_PY" -B pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge "$LIME" --lat $LAT --grid 1 1 1 1 \
    --mass "$MASS" --csw "$CSW" --t-boundary -1 \
    --dtype c128 --solver mg --levels 2 --nvec 6 \
    --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8 \
    --tol 1e-8 --max-iter 2000 \
    --source "$SOURCE_NPY" --warmups 0 --repeats 1 \
    --report "$OUT/quda_mg_c128_n6.json"

# ---------------------------------------------------------------------------
# PyQCU / QCU side
# ---------------------------------------------------------------------------
QCU_ENV=(env "PYTHONPATH=$REPO" "QCU_LOG_DIR=$OUT/native-logs" \
    "PYQCU_CUDA_LIB=$REPO/cpp/cuda/qcu/libqcu.so" \
    "LD_LIBRARY_PATH=$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:${LD_LIBRARY_PATH:-}")

run_step qcu_torch "${QCU_ENV[@]}" "$PYQCU_PY" -c \
    'import torch; print("torch", torch.__version__, "hip", torch.version.hip, "avail", torch.cuda.is_available(), "count", torch.cuda.device_count())'

run_step qcu_json "${QCU_ENV[@]}" "$PYQCU_PY" -B -m pyqcu --json

run_step qcu_bicg_c64 "${QCU_ENV[@]}" "$PYQCU_PY" -B \
    pyqcu/testing/simple/mpi/solve_case.py \
    --backend cuda --gauge "$LIME" --source "$SOURCE" \
    --lat $LAT --grid 1 1 1 1 --ranks 1 \
    --mass "$MASS" --csw "$CSW" --t-boundary -1 \
    --dtype c64 --atol 1e-6 --acceptance-atol 1e-6 --max-iter 2000 \
    --levels 1 --outer bicgstab --omp-threads 1 --bind-to none --map-by slot \
    --libqcu default --build-device cuda --warmup 0 --repeat 1 \
    --report "$OUT/qcu_bicg_c64.json" \
    --output "$OUT/qcu_bicg_c64.h5"

run_step qcu_fgmres_c64 "${QCU_ENV[@]}" "$PYQCU_PY" -B \
    pyqcu/testing/simple/mpi/solve_case.py \
    --backend cuda --gauge "$LIME" --source "$SOURCE" \
    --lat $LAT --grid 1 1 1 1 --ranks 1 \
    --mass "$MASS" --csw "$CSW" --t-boundary -1 \
    --dtype c64 --atol 1e-6 --acceptance-atol 1e-6 --max-iter 2000 \
    --levels 1 --outer fgmres --mu-pre 0 --mu-post 20 \
    --omp-threads 1 --bind-to none --map-by slot \
    --libqcu default --build-device cuda --warmup 0 --repeat 1 \
    --report "$OUT/qcu_fgmres_l1_c64.json" \
    --output "$OUT/qcu_fgmres_l1_c64.h5"

run_step qcu_mg_l2_c64 "${QCU_ENV[@]}" "$PYQCU_PY" -B \
    pyqcu/testing/simple/mpi/solve_case.py \
    --backend cuda --gauge "$LIME" --source "$SOURCE" \
    --lat $LAT --grid 1 1 1 1 --ranks 1 \
    --mass "$MASS" --csw "$CSW" --t-boundary -1 \
    --dtype c64 --atol 1e-6 --acceptance-atol 1e-6 --max-iter 2000 \
    --levels 2 --outer fgmres --mu-pre 0 --mu-post 20 \
    --dof 12 12 --mg-grid 2 2 2 2 --coarse-max-iter 5 \
    --omp-threads 1 --bind-to none --map-by slot \
    --libqcu default --build-device cuda --warmup 0 --repeat 1 \
    --report "$OUT/qcu_mg_l2_c64.json" \
    --output "$OUT/qcu_mg_l2_c64.h5"

run_step qcu_bicg_c128 "${QCU_ENV[@]}" "$PYQCU_PY" -B \
    pyqcu/testing/simple/mpi/solve_case.py \
    --backend cuda --gauge "$LIME" --source "$SOURCE" \
    --lat $LAT --grid 1 1 1 1 --ranks 1 \
    --mass "$MASS" --csw "$CSW" --t-boundary -1 \
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 --max-iter 2000 \
    --levels 1 --outer bicgstab --omp-threads 1 --bind-to none --map-by slot \
    --libqcu default --build-device cuda --warmup 0 --repeat 1 \
    --report "$OUT/qcu_bicg_c128.json" \
    --output "$OUT/qcu_bicg_c128.h5"

# ---------------------------------------------------------------------------
# Stout preprocessing (same gauge for both sides later)
# ---------------------------------------------------------------------------
run_step prestout_l24 "${QCU_ENV[@]}" "$PYQCU_PY" -B \
    refer/huzc/prestout_lime.py \
    --input "$LIME" \
    --output "$REPO/data/tmp/kunshan-bench/L24_stout1_rho0.125.lime" \
    --mass "$MASS" --csw "$CSW" --nstep 1 --rho 0.125 --dir-ignore 4 \
    --device cuda \
    --report "$OUT/prestout_l24.json"

echo "=== smoke finished; artifacts in $OUT ==="
ls -l "$OUT"/*.json 2>&1 | tail -20
