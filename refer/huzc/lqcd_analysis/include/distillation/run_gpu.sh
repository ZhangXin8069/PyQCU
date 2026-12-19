#!/bin/bash

#SBATCH --job-name=easyPI
#SBATCH --partition=gpu-debug
#SBATCH --mail-type=end
#SBATCH --output=lap.12250.out
#SBATCH --error=lap.12250.out
#SBATCH --nodes=1
#SBATCH -n 1
##SBATCH --cpus-per-task=4
##SBATCH --time=2:00:00 
#SBATCH --gres=gpu:1
##SBATCH --exclude=gpu01
##SBATCH --nodelist=dcu001

python3 Corr_twopoint.py
