#!/bin/bash 

#SBATCH -p kshdexclu07 
#SBATCH --output=out.txt
#SBATCH --error=err.txt
#SBATCH --gres=dcu:4
#SBATCH --mem=100G
#SBATCH --exclusive
##SBATCH --exclude=dcu001
# source ./sbatch_run_array_atodead.sh

#Env
module purge
source /public/home/huzhch/chroma_folder/chroma_ex_jit/Env_run_ex.sh
module load mpi/hpcx/2.11.0/gcc-7.3.1
module load apps/anaconda3/5.2.0
source sbatch_run_array.sh
##------


run_job(){
echo "applying run_job"

    cfg=$1
    log_file="./${log_path}/log.${cfg}"
    python3 $py_wrt "${No_ensemble}" "${cfg}" "${output_path}" > "./${log_path}/ini_out/ini_${cfg}.xml" 2>"./${log_path}/ini_out/ini_${cfg}.xml.err"

    if [  $? -eq 0 ]; then
        mpirun -n ${n_mpi} ./chroma \
                -i ./${log_path}/ini_out/ini_${cfg}.xml \
                -o ./${log_path}/ini_out/out_${cfg}.xml \
                -geom ${geom} \
                >./${log_path}/log.${cfg}   2>&1

                # 2>$4 | tee -a  ./${log_path}/log.${cfg}  >> $4
                # > log_test.txt 2>&1
                
    else
        echo " python3 prop_wri_ini.py encountered error". >> ${log_file}
        exit
    fi
    # exit
	
}





ns_arr=(24 24 32 32 48 48 32 48 32 48 48)
nt_arr=(64 72 64 64 96 96 96 96 64 96 144)
beta_arr=(6.20 6.20 6.20 6.20 6.20 6.20 6.41 6.41 6.41 6.41 6.72)
ml_arr=(-0.2770 -0.2770 -0.2770 -0.2790 -0.2790 -0.2825 -0.2295 -0.2295 -0.2320 -0.2320 -0.1850)
ms_arr=(-0.2310 -0.2400 -0.2400 -0.2400 -0.2400 -0.2310 -0.2050 -0.2050 -0.2050 -0.2050 -0.1700)
vI0_arr=(0.951479 0.951479 0.951479 0.951545 0.951545 0.951570
         0.956942 0.956984 0.957017 0.957006 
         0.963137)

#v0I=0.951479  1.1609;  v0= 0.951275  1.1606

lmass_arr=(
                "-0.2770 -0.2760 -0.2750 1 3e-6"
                "-0.2770 -0.2760 -0.2750 1 3e-6"
                "-0.2780 -0.2770 -0.2760 1 3e-6"
                "-0.2790 -0.2780 -0.2770 1 3e-6"
                "-0.2790 -0.2780 -0.2770 1 3e-6"
                "-0.2825 -0.2820 -0.2815 1 3e-6"
                "-0.2295 -0.2288 -0.2275 1 3e-6"
                "-0.2307 -0.2295 -0.2288 1 3e-6"
                "-0.2320 -0.2307 -0.2295 1 3e-6"
                "-0.2320 -0.2307 -0.2295 1 3e-6"
                "-0.1850 -0.1845 -0.1840 1 3e-6"
                
)

smass_arr=(
                "-0.2400 -0.2355 -0.2310 1 3e-8"
                "-0.2400 -0.2355 -0.2310 1 3e-8" 
                "-0.2400 -0.2355 -0.2310 1 3e-8" 
                "-0.2400 -0.2355 -0.2310 1 3e-8" 
                "-0.2400 -0.2355 -0.2310 1 3e-8" 
                "-0.2400 -0.2355 -0.2310 1 3e-8" 
                "-0.2050 -0.2030 -0.2010 1 3e-8" 
                "-0.2050 -0.2030 -0.2010 1 3e-8" 
                "-0.2050 -0.2030 -0.2010 1 3e-8" 
                "-0.2050 -0.2030 -0.2010 1 3e-8" 
                "-0.1700 -0.1694 -0.1687 1 3e-8"
)

cmass_arr=(
                "0.4780 0.4800 0.4820 0 1e-14"
                "0.4780 0.4800 0.4820 0 1e-14" 
                "0.4780 0.4800 0.4820 0 1e-14" 
                "0.4780 0.4800 0.4820 0 1e-14" 
                "0.4780 0.4800 0.4820 0 1e-14" 
                "0.4780 0.4800 0.4820 0 1e-14" 
                "0.2326 0.2340 0.2354 0 1e-14" 
                "0.2326 0.2340 0.2354 0 1e-14" 
                "0.2326 0.2340 0.2354 0 1e-14" 
                "0.2326 0.2340 0.2354 0 1e-14" 
                "0.0770 0.0780 0.0790 0 1e-14"       
)




No_ensemble=$1                                          ##the number of config
echo "No_ensemble=$No_ensemble"
n_mpi=$2
echo "n_mpi=$n_mpi"
py_wrt=$3
class=$4
geom=$5

ns=${ns_arr[${No_ensemble}]}
nt=${nt_arr[${No_ensemble}]}
beta=${beta_arr[${No_ensemble}]}
ml=${ml_arr[${No_ensemble}]}
ms=${ms_arr[${No_ensemble}]}
vI0=${vI0_arr[${No_ensemble}]}
tag="beta${beta}_mu${ml}_ms${ms}_L${ns}x${nt}"         ##the name of configration

################ link-file path ##################
log_path="./log/${class}/log_${tag}/"
if [ ! -e "./log/" ];then
	mkdir "./log/"
	mkdir "./log/${class}/"
fi
if [ ! -e "${log_path}" ];then
	mkdir "${log_path}"
fi
if [ ! -e "${log_path}/ini_out/" ];then
	mkdir "${log_path}/ini_out/"
fi

prefix_log=log
file_list="./list_folder/${tag}.list"
echo file_list=$file_list
output_path="./output/${class}/"
mkdir "${output_path}/"

################ link-file path ##################
func_RunArray ${output_path} ${log_path} ${file_list} "CHROMA: ran successfully" ${SLURM_ARRAY_TASK_ID} ${prefix_log}
