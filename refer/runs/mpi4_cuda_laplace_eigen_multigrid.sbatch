#!/bin/bash
# Multi-rank PyQCU run: cuda-qcu x laplace-eigen x multigrid (stout-smear, complex128).
# Actual L8 gate defaults inside the Python script: lattice 8 16 16 16,
# grid 2 2 1 1, 4 MPI ranks, gauss gauge, stout 1 x 0.125, complex128.
# Submit from the repository root:
#   mkdir -p data/tmp/refer-runs/slurm
#   sbatch refer/runs/mpi4_cuda_laplace_eigen_multigrid.sbatch
# L24 lime-gauge production invocation (comment only; replace PY_ARGS below):
#   PY_ARGS=(--lat 24 24 24 64 --grid 2 2 1 1 --gauge lime \
#     --lime "$HOME/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime" --mass -0.277 --csw 1.160920226 \
#     --atol 5e-9 --acceptance-atol 1e-8 --max-iter 5000 \
#     --stout-nstep 1 --stout-rho 0.125 --stout-dir-ignore 4 \
#     --dof 12 20 --mg-grid 4 4 4 4 --mu-pre 0 --mu-post 20 --coarse-max-iter 8 --coarse-tol-factor 1e9)
#SBATCH --job-name=r4-cuda-lapl-mu
#SBATCH --partition=xahdtest
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=2
#SBATCH --gres=dcu:4
#SBATCH --time=00:30:00
#SBATCH --output=data/tmp/refer-runs/slurm/mpi4_cuda_laplace_eigen_multigrid-%j.log
set -uo pipefail
ulimit -c 0
REPO="${PYQCU_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
while [ "$REPO" != "/" ] && [ ! -f "$REPO/pyproject.toml" ]; do
  REPO=$(dirname "$REPO")
done
if [ ! -f "$REPO/pyproject.toml" ]; then
  REPO="$HOME/PyQCU"
fi
. "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate base
source "$HOME/env.sh" >/dev/null 2>&1
source "$REPO/env.sh" >/dev/null 2>&1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:$REPO/cpp/kupl/qcu:${LD_LIBRARY_PATH:-}"
export PYQCU_CUDA_LIB="$REPO/cpp/cuda/qcu/libqcu.so"
export PYQCU_KUPL_LIB="$REPO/cpp/kupl/qcu/libqcu.so"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=1
# For the production L24 c128 Legacy-MG hierarchy (if desired):
# export PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1
PY="${PYQUDA_VENV:-$HOME/quda-build/venv-torch}/bin/python"
SCRIPT="$REPO/refer/runs/mpi4_cuda_laplace_eigen_multigrid.py"
mkdir -p "$REPO/data/tmp/refer-runs"
# L24 lime-gauge production override (comment only):
# PY_ARGS=(--lat 24 24 24 64 --grid 2 2 1 1 --gauge lime \
#   --lime "$HOME/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime" --mass -0.277 --csw 1.160920226 \
#   --atol 5e-9 --acceptance-atol 1e-8 --max-iter 5000 \
#   --stout-nstep 1 --stout-rho 0.125 --stout-dir-ignore 4 \
#     --dof 12 20 --mg-grid 4 4 4 4 --mu-pre 0 --mu-post 20 --coarse-max-iter 8 --coarse-tol-factor 1e9)
PY_ARGS=()
cd "$REPO"
echo "host=$(hostname) job=${SLURM_JOB_ID} date=$(date -Is) script=$SCRIPT"
timeout 1500 srun --mpi=pmix --ntasks=4 --ntasks-per-node=4 --cpus-per-task=2 --gres=dcu:4 --kill-on-bad-exit=1 \
  "$PY" -u -B "$SCRIPT" ${PY_ARGS[@]+"${PY_ARGS[@]}"}
rc=$?
echo "REFER_RUN_RC=$rc script=$SCRIPT"
exit "$rc"
