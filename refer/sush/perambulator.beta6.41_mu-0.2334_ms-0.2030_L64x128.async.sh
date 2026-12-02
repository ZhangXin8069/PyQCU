#!/bin/bash
#SBATCH --job-name=peram-async
#SBATCH --array=0,6,18,22-30,32,34-37
#SBATCH --partition=h20-nettr
#SBATCH --reservation=sush_235
#SBATCH --nodes=2
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:8
#SBATCH --time=3-00:00:00
#SBATCH -x gpu049,gpu050
#SBATCH --output=/public/home/sush/EasyDistillation/work/new/perambulator-async-%A_%a.log

# Slurm starts a non-login shell; initialize module before sourcing env.sh.
set -eo pipefail
if ! type module >/dev/null 2>&1; then
    if [ -r /opt/apps/lmod/lmod/init/bash ]; then
        source /opt/apps/lmod/lmod/init/bash
    elif [ -r /etc/profile.d/modules.sh ]; then
        source /etc/profile.d/modules.sh
    else
        echo "Cannot initialize the module system" >&2
        exit 1
    fi
fi
source /public/home/zhangxin/env_sush-h20/env.sh
# mpi4py requests MPI_THREAD_MULTIPLE. Load matching MPI and multithreaded
# UCX together, including the runtime prefixes needed on the remote node.
module use /public/home/sunp/hpcx_sun/hpcx-v2.20-gcc-mlnx_ofed-redhat9-cuda12-x86_64/modulefiles
module load hpcx-mt-ompi
peram_python=$(command -v python3.13)
set -euo pipefail
cd /public/home/sush/EasyDistillation/work/new

# Same range as the original submission script: 2760,2780,...,3080.
# One array task computes one configuration; edit these two values and --array.
conf_start=2340
conf_gap=20
conf_id=$((conf_start + conf_gap * SLURM_ARRAY_TASK_ID))

mkdir -p output
output_path="output/output_${conf_id}_peram.beta6.41_mu-0.2334_ms-0.2030_L64x128.log"
exec > "$output_path" 2>&1
echo "Configuration=${conf_id}, job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

# Check NumPy complex matrix multiplication before loading gauge/eigenvector data.
if ! "$peram_python" -c 'import numpy as np; np.matmul(np.eye(1, dtype=np.complex128), np.eye(1, dtype=np.complex128))'; then
    echo "NumPy complex matrix multiplication is unavailable for $peram_python." >&2
    exit 1
fi

if mpirun --mca pml ucx -np 16 --map-by ppr:8:node:PE=8 --bind-to core \
    "$peram_python" -u perambulator.beta6.41_mu-0.2334_ms-0.2030_L64x128.async.py "$conf_id"; then
    echo "Python 程序执行成功，组态 ${conf_id}"
else
    peram_status=$?
    echo "Python 程序执行失败，组态 ${conf_id}，退出码 ${peram_status}"
    exit "$peram_status"
fi
