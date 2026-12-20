#!/bin/bash
#SBATCH --job-name=ref-huzc-L32-quda
#SBATCH --partition=xahdtest
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --gres=dcu:4
#SBATCH --time=01:00:00
#SBATCH --output=/work/home/ac9rhm6bgh/PyQCU/data/tmp/slurm/ref-huzc-L32-quda-%j.log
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
RUNS_DIR="$REPO/refer/huzc/runs"
. "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate base
source "$HOME/env.sh" >/dev/null 2>&1
source "$REPO/env.sh" >/dev/null 2>&1
export QUDA_PATH="$HOME/quda-build/quda-install-full"
export PYTHONPATH="$HOME/quda-build/pyquda-full-site:$REPO:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$HOME/quda-build/quda-install-full/lib:$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:$REPO/cpp/kupl/qcu:${LD_LIBRARY_PATH:-}"
export PYQCU_CUDA_LIB="$REPO/cpp/cuda/qcu/libqcu.so"
export PYQCU_KUPL_LIB="$REPO/cpp/kupl/qcu/libqcu.so"
export UCX_MODULES=-cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYQCU_MPI_DEVICE_AWARE=0
PY="${PYQUDA_VENV:-/work/home/ac9rhm6bgh/quda-build/venv-torch}/bin/python"
PROD_ROOT="${PYQCU_PROD_DATA_ROOT:-$HOME/PyQCU/data}"
if [ ! -d "$PROD_ROOT/l24-prod" ] && [ -d "$REPO/data/l24-prod" ]; then
    PROD_ROOT="$REPO/data"
fi
LIME_DIR="${PYQCU_LIME_DIR:-$HOME/data}"
LAT="32 32 32 64"
LATTAG=L32
LIME="$LIME_DIR/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime"
CONF_ID=11000
OUT_ROOT="${PYQCU_REF_OUT_ROOT:-$HOME/PyQCU/data/refer_runs}"
OUT="$OUT_ROOT/huzc/$LATTAG/quda"
LOG="${PYQCU_REF_LOG:-$RUNS_DIR/huzc_${LATTAG}_quda.log}"
mkdir -p "$OUT" "$(dirname "$LOG")"
exec > >(tee "$LOG") 2>&1
echo "=== ref huzc L32 quda host=$(hostname) job=${SLURM_JOB_ID:-local} nodes=${SLURM_JOB_NUM_NODES:-1} tasks=${SLURM_NTASKS:-1} date=$(date -Is) ==="
echo "repo=$REPO lime=$LIME out=$OUT"
echo "python=$PY quda_path=$QUDA_PATH"
echo "libs cuda=$(sha256sum "$PYQCU_CUDA_LIB" | cut -d' ' -f1) kupl=$(sha256sum "$PYQCU_KUPL_LIB" | cut -d' ' -f1)"
cd "$REPO"
timeout 3200 srun --mpi=pmix --ntasks=8 --ntasks-per-node=4 --cpus-per-task=1 --gres=dcu:4 --kill-on-bad-exit=1 \
  "$PY" -u -B "$RUNS_DIR/main_pion_C2-quda.py" \
  --lime "$LIME" --lat $LAT --grid 2 2 2 1 \
  --mass -0.277 --mq -0.277 --csw 1.160920226 --precise 1e-8 --tol 1e-8 \
  --t-list 0 --mom 0 --mrhs 12 --max-iter 1000 --multigrid none \
  --out-dir "$OUT" --lqcd-root "$REPO/refer/huzc/lqcd_analysis"
rc=$?
echo "HUZC_L32_QUDA_RC=$rc out=$OUT log=$LOG"
exit $rc
