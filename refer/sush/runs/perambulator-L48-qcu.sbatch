#!/bin/bash
#SBATCH --job-name=ref-sush-L48-qcu
#SBATCH --partition=xahdtest
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=02:00:00
#SBATCH --output=/work/home/ac9rhm6bgh/PyQCU/data/tmp/slurm/ref-sush-L48-qcu-%j.log
set -uo pipefail
ulimit -c 0
# Slurm executes a spooled copy of this script, so locate the checkout from
# the submission directory (or climb from the current working directory).
REPO="${PYQCU_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
while [ "$REPO" != "/" ] && [ ! -f "$REPO/pyproject.toml" ]; do
    REPO=$(dirname "$REPO")
done
if [ ! -f "$REPO/pyproject.toml" ]; then
    REPO="$HOME/PyQCU"
fi
RUNS_DIR="$REPO/refer/sush/runs"
. "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate base
source "$HOME/env.sh" >/dev/null 2>&1
source "$REPO/env.sh" >/dev/null 2>&1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:$REPO/cpp/kupl/qcu:${LD_LIBRARY_PATH:-}"
export PYQCU_CUDA_LIB="$REPO/cpp/cuda/qcu/libqcu.so"
export PYQCU_KUPL_LIB="$REPO/cpp/kupl/qcu/libqcu.so"
export UCX_MODULES=-cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYQCU_MPI_DEVICE_AWARE=0
PY="${PYQUDA_VENV:-/work/home/ac9rhm6bgh/quda-build/venv-torch}/bin/python"
PROD_ROOT="${PYQCU_PROD_DATA_ROOT:-$HOME/PyQCU/data}"
if [ ! -d "$PROD_ROOT/l48-prod" ] && [ -d "$REPO/data/l48-prod" ]; then
    PROD_ROOT="$REPO/data"
fi
LIME_DIR="${PYQCU_LIME_DIR:-$HOME/data}"
LAT="48 48 48 96"
LATTAG=L48
GAUGE_H5="$PROD_ROOT/l48-prod/gauge_L48x96_stout1_rho0.125_c128.h5"
EIG="$PROD_ROOT/l48-prod/eigvec_L48_t0_c128.npy"
CONF_ID=7000
OUT_ROOT="${PYQCU_REF_OUT_ROOT:-$HOME/PyQCU/data/refer_runs}"
RUN_TAG="${PYQCU_RUN_TAG:-qcu}"
OUT="$OUT_ROOT/sush/${LATTAG}/$RUN_TAG"
LOG="${PYQCU_REF_LOG:-$RUNS_DIR/sush_${LATTAG}_${RUN_TAG}.log}"
TUNE_CACHE="${PYQCU_TUNE_CACHE_FILE:-$OUT_ROOT/sush/$LATTAG/qcu_tune.json}"
mkdir -p "$OUT" "$(dirname "$LOG")" "$(dirname "$TUNE_CACHE")"
exec > >(tee "$LOG") 2>&1
echo "=== ref sush ${LATTAG} qcu host=$(hostname) job=${SLURM_JOB_ID:-local} nodes=${SLURM_JOB_NUM_NODES:-1} tasks=${SLURM_NTASKS:-1} date=$(date -Is) ==="
echo "repo=$REPO gauge_h5=$GAUGE_H5 eigen=$EIG out=$OUT"
echo "python=$PY"
echo "libs cuda=$(sha256sum "$PYQCU_CUDA_LIB" | cut -d' ' -f1) kupl=$(sha256sum "$PYQCU_KUPL_LIB" | cut -d' ' -f1)"
MRHS_BATCH="${PYQCU_MRHS_BATCH:-4}"
DTYPE="${PYQCU_DTYPE:-c128}"
T_LIST="${PYQCU_T_LIST:-0 24 48 72}"
export PYQCU_MG_COARSE_C64="${PYQCU_MG_COARSE_C64:-1}"
export PYQCU_MG_FINE64="${PYQCU_MG_FINE64:-0}"
TUNE_FORCE="${PYQCU_TUNE_FORCE:-1}"
if [ "$TUNE_FORCE" = "1" ]; then TUNE_FORCE_FLAG="--tune-force"; else TUNE_FORCE_FLAG=""; fi
cd "$REPO"
timeout 6900 srun --mpi=pmix --ntasks=8 --ntasks-per-node=4 --cpus-per-task=4 --gres=dcu:4 --kill-on-bad-exit=1 \
  "$PY" -u -B "$RUNS_DIR/perambulator_L24_L32-qcu.py" \
  --conf-id $CONF_ID --lat $LAT --grid 2 1 1 4 \
  --gauge-h5 "$GAUGE_H5" --gauge-already-smeared --cpu-gauge --eigen-file "$EIG" \
  --eigen-name e0 --t-list $T_LIST --source-range 0 \
  --mass -0.277 --csw 1.160920226 --tol 5e-9 --max-iter 5000 \
  --levels 2 --dof 12 20 --mg-grid 4 4 4 4 --min-size 2 \
  --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 \
  --restart 5 --coarse-max-iter 8 --coarse-tol-factor 1e9 \
  --nv-iters 3 --nv-tol 1e-2 \
  --acceptance-tol 1e-8 --mrhs-batch "$MRHS_BATCH" --tune-solver --tune-budget 600 --tune-repeat 1 --tune-cache "$TUNE_CACHE" $TUNE_FORCE_FLAG \
  --backend cuda --stout-backend cuda --device cuda \
  --out-prefix "$OUT"
rc=$?
echo "SUSH_L48_QCU_RC=$rc out=$OUT log=$LOG"
exit $rc
