#!/bin/bash
#
#SBATCH --job-name=PDF_distl_pion
#SBATCH --partition=cpu6248R,cpueicc,i72c512g
##SBATCH --partition=normal
#SBATCH --output=huoutcpu.txt
#SBATCH --error=huoutcpu.txt
#SBATCH --nodes=1
#SBATCH -n 48
##SBATCH --time=30:00 


module purge
module load openmpi/4.1.5-gcc-10.3.0 
# module load mpi/mpi-2020.1.217
# module load compiler/gcc/7.3.1
# mpirun -n 1  python3 -u main.py ini.xml
python3 wrt_ini_pion_2pt.py  "ini.xml" 9000
mpirun -n 12  python3 -u ../pychroma.py ini.xml
