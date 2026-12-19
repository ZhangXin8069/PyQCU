#!/bin/bash
#SBATCH --job-name=ctc_chroma
#SBATCH --partition=cpu6248R
##SBATCH --partition=cpu6248R,cpueicc,i72c512g,gpu-debug
#SBATCH --output=out_py.txt
#SBATCH --error=out_py.txt
#SBATCH --nodes=1
#SBATCH -n 1
##SBATCH --time=30:00 

module purge
module load openmpi/4.1.5-gcc-10.3.0 
# mpirun -np 1 python3 iog2pkl_data.py
mpirun -np 1 python3 plot_effE.py
