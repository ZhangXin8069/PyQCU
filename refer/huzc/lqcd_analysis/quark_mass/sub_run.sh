#!/bin/bash 

module load apps/anaconda3/5.2.0

n_dcu=4
n_cpu=32
node=1
job_name='jft'
max_array=0

ens_arr=( 10 )
echo ${ens_arr[@]}
for ens in ${ens_arr[@]}
do
   sbatch  -n ${n_dcu} \
            --nodes=${node} \
            --job-name=${job_name} --array=0-${max_array} \
            --partition=kshdexclu07 \
            --output="./log/log_ens${ens}.txt" \
            --error="./log/log_ens${ens}_err.txt" \
                ./run_joint_fit.sh ${ens}
     echo ${ens}
done

