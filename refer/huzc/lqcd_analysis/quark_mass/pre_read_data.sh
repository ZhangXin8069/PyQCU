#!/bin/bash

#SBATCH -n 1
#SBATCH --nodes=1
#SBATCH --job-name=pre_data
#SBATCH --partition=kshdexclu07
#SBATCH --output=pre_out.txt
#sbatch --error=pre_err.txt
##SBATCH --ntasks-per-node=1
##SBATCH --ntasks-per-socket=1
##SBATCH --mem=100G

echo "module load"
module load apps/anaconda3/5.2.0
echo "python3"
mpirun -n 1 python3 pre_read_origin_data.py ini_sh.xml
# python3 pre_read_origin_data.py ini_sh_kyon.xml
