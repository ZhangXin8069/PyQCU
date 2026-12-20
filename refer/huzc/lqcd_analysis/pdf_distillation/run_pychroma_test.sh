#!/bin/bash 
## SBATCH --partition=cpu6248R,cpueicc

#SBATCH --partition=cpu6248R,cpueicc,i72c512g,gpu-debug
#SBATCH --output=outcpu.txt
#SBATCH --error=outcpu.txt
#SBATCH -n 1 \
#SBATCH --nodes=1 \
#SBATCH --job-name=qusiqdf \
##SBATCH --array=0-$array \


#env
module purge
module load openmpi/4.1.5-gcc-10.3.0 
# end env


# python3 wrt_ini_nuc_2pt.py "./${log_path}/ini_out/ini_pion_$1.xml" "$1"

mpirun -n 1 python3 -u ../pychroma.py ini_test_qusipdf.xml > log_test.txt

