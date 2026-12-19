#!/bin/bash 

#SBATCH --partition=kshdexclu07
#SBATCH -n 2
#SBATCH --nodes=1
#SBATCH --error=test.sh.err
#SBATCH --ntasks-per-node=4
#SBATCH --ntasks-per-socket=1
##SBATCH --exclusive
#SBATCH --gres=dcu:4
#SBATCH --mem=100G


module purge
source /public/home/huzhch/chroma_folder/chroma_ex_jit/Env_run_ex.sh
# mpirun -n 2 ./chroma_jit -i ./ini_test.xml -o ./out.xml -geom 1 1 1 2 > log_test.txt 2>&1
mpirun -n 2 ./chroma_jit -i ./ini_10000.xml -o ./out.xml -geom 1 1 1 2 > log_test.txt 2>&1

