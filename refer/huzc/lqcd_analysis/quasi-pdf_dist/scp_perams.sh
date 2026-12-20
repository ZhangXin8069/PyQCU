#!/bin/bash

#SBATCH --job-name=scp_peram
#SBATCH --partition=cpu6248R,cpueicc,i72c512g
##SBATCH --partition=gpu-debug
##SBATCH --partition=normal
##SBATCH --partition=normal
#SBATCH --output=scp_perm.out
#SBATCH --error=scp_perm.err
#SBATCH --nodes=1
#SBATCH -n 1


list_file="./list_folder/list_beta6.20_mu-0.2770_ms-0.2400_L24x72"
cfg_list=$(cat $list_file)

for ic in $cfg_list
do
   echo $ic
   # eig_folder="/public/home/huzc/Applications/lqcd_analysis/qusi-pdf_dist/input/eigensystem/beta6.20_mu-0.2770_ms-0.2400_L24x72/${ic}"
   peram_folder="./input/perambulators/beta6.20_mu-0.2770_ms-0.2400_L24x72/light/${ic}"
   tag_path="/public/home/huzhch/data/distillation/perambulators/beta6.20_mu-0.2770_ms-0.2400_L24x72/light/"
   scp -r $peram_folder Kunshan:$tag_path/
done
