#!/bin/bash 
## SBATCH --partition=cpu6248R,cpueicc
#SBATCH --partition=cpu6248R,cpueicc,i72c512g
#SBATCH --output=outcpu.txt
#SBATCH --error=outcpu.txt

source ./sbatch_run_array.sh
#env
module purge
module load openmpi/4.1.5-gcc-10.3.0 
# end env
# input parameters
No_ensemble=$1                                          ##the number of config
n_mpi=$2
hadron=$3
prm_path=$4
eigs_path=$5
mom=$6
out_path=$7
prm_curt_path=$8
## end input parameters

run_job(){
    echo "applying run_job"
    :>./${log_path}/ini_out/ini_pion_$1.xml
    # python3 wrt_ini.py "./${log_path}/ini_out/ini_pion_$1.xml" "$1"
    python3 wrt_ini_nuc_2pt.py "./${log_path}/ini_out/ini_pion_$1.xml" "$1"

#     cat << EOF | tee ./${log_path}/ini_out/ini_pion_$1.xml
# <?xml version="1.0" encoding="UTF-8"?>
#     <ele>
#         <ens>${No_ensemble}</ens>
#         <cfg_list>$1</cfg_list>
#         <prm_path>${prm_path}</prm_path>
#         <eigs_path>${eigs_path}</eigs_path>
#         <hadron>${hadron}</hadron>
#         <output_path>${out_path}</output_path>
#         <data_path>./output/</data_path>
#         <quark_mass>${ml_arr[$No_ensemble]}</quark_mass>
#         <mom>${mom}</mom>
#         <read_origin>0</read_origin>
#         <Pion_3pt>
#             <prm_path>${prm_path}</prm_path>
#             <prm_curt>${prm_curt_path}</prm_curt>
#             <eigs_path>${eigs_path}</eigs_path>
#         </Pion_3pt>       
#         <Nuc_3pt>
#             <prm_path>./input/peram_sun/</prm_path>
#             <prm_curt>./input/peram_curt_8.3/</prm_curt>
#             <eigs_path>./input/eigen_sun/</eigs_path>
#         </Nuc_3pt>
#     </ele>
# EOF
     mpirun -n ${n_mpi} python3 -u ../pychroma.py \
        "./${log_path}/ini_out/ini_pion_$1.xml" \
        > ./${log_path}/log.$1
     exit
}


ns_arr=(24 24 32 32 48 48 32 48 32 48 48)
nt_arr=(64 72 64 64 96 96 96 96 64 96 144)
beta_arr=(6.20 6.20 6.20 6.20 6.20 6.20 6.41 6.41 6.41 6.41 6.72)
ml_arr=(-0.2770 -0.2770 -0.2770 -0.2790 -0.2790 -0.2825 -0.2295 -0.2295 -0.2320 -0.2320 -0.1850)
ms_arr=(-0.2310 -0.2400 -0.2400 -0.2400 -0.2400 -0.2310 -0.2050 -0.2050 -0.2050 -0.2050 -0.1700)
vI0_arr=(0.951479 0.951479 0.951479 0.951545 0.951545 0.951570
         0.956942 0.956984 0.957017 0.957006 
         0.963137)


ns=${ns_arr[${No_ensemble}]}
nt=${nt_arr[${No_ensemble}]}
beta=${beta_arr[${No_ensemble}]}
ml=${ml_arr[${No_ensemble}]}
ms=${ms_arr[${No_ensemble}]}
vI0=${vI0_arr[${No_ensemble}]}
tag="beta${beta}_mu${ml}_ms${ms}_L${ns}x${nt}"         ##the name of configration

################ link-file path ##################
#log
prefix_log=log
if [ ! -e "$log_path" ];then
	mkdir "./log/"
	mkdir "./log/log_${tag}/"
	mkdir "./log/log_${tag}/${hadron}"
fi
log_path="./log/log_${tag}/${hadron}/"
##log end


file_list=list_folder/list_${tag}
output_link="./output/"
output_path="./${output_link}/${tag}/"

################ link-file path ##################

# func_RunArray ${output_path} ${log_path} ${file_list} "CHROMA: ran successfully" ${SLURM_ARRAY_TASK_ID} ${prefix_log}
func_RunArray ${output_path} ${log_path} ${file_list}  "pychroma run successfully!"  ${SLURM_ARRAY_TASK_ID} ${prefix_log}
