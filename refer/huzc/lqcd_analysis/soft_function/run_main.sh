#!/bin/bash

#SBATCH --job-name=PDF_distl_pion
#SBATCH --partition=cpu6248R,cpueicc,gpu-debug
#SBATCH --output=outcpu.txt
#SBATCH --error=outcpu.txt
#SBATCH --nodes=1
#SBATCH -n 2

module purge
module load openmpi/4.1.5-gcc-10.3.0 
mpirun -n 2  --oversubscribe python3 -u main_soft.py ini_soft.xml
