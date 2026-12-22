#!/bin/bash
# Multi-rank PyQCU example: cuda-qcu x laplace-eigen x multigrid.
# L8 (8, 16, 16, 16), grid (1, 2, 2, 1), 4 ranks, gauss gauge, stout-smear,
# complex128; L24 lime/HDF5 gauge imports are commented in the Python script.
# Submit from refer/runs (or from the repo root):
#   cd refer/runs && sbatch mpi4_cuda_laplace_eigen_multigrid.sbatch
#SBATCH --job-name=r4-cuda-lapl-mu
#SBATCH --partition=xahdtest
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --gres=dcu:4
#SBATCH --time=00:30:00
#SBATCH --output=logs/mpi4_cuda_laplace_eigen_multigrid-%j.log
set -euo pipefail
ulimit -c 0
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f mpi4_cuda_laplace_eigen_multigrid.py ] || cd refer/runs
source "$HOME/env.sh" >/dev/null 2>&1
source ../../env.sh >/dev/null 2>&1
export OMP_NUM_THREADS=2
PY="${PYQUDA_VENV:-$HOME/quda-build/venv-torch}/bin/python"
mpirun -np 4 "$PY" -u mpi4_cuda_laplace_eigen_multigrid.py
