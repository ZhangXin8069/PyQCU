#!/bin/bash
#
#SBATCH --job-name=mpi_test
#SBATCH --partition=kshcnormal
#SBATCH --output=huoutcpu.txt
#SBATCH --error=huoutcpu.txt
#SBATCH --nodes=1
#SBATCH -n 3
##SBATCH --time=2:00:00 


mpirun -n 3  python3 -u test.py 
