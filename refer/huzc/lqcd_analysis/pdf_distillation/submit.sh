#!/bin/bash 
###hand in tast
###
#source ~ybyang/env-3.3.sh
#export LD_LIBRARY_PATH="/public/software/compiler/rocm/rocm-3.3.0/lib":$LD_LIBRARY_PATH
# module unload compiler/rocm/dtk-21.04
# module load compiler/rocm/2.9

function job_submit(){
    nodes=$(((${4}-1)/48+1))
    echo "nodes=$nodes j_name=$2 cpus=$3 array=$4"
    nodes=$nodes
    j_name=$2
    array=$4
    
    ### input parameters
    ens=$1
    cpus=$3
    hadron="Nuc_2pt"
    # hadron="Pion_2pt"
    prm_path="./input/peram_sun/"
    prm_curt_path="./input/peram_curt_8.3/"
    eigs_path="./input/eigen_sun/"
    mom="000000"
    out_path="./output/out_test_8.3"

    j_name="${ens}${hadron}"

    sbatch \
        -n $cpus \
        --nodes=${nodes} \
        --job-name=${j_name} \
        --array=0-$array \
        ./had_template.sh "$ens" "$cpus" "$hadron" "$prm_path" "$eigs_path" "$mom" "$out_path" "$prm_curt_path"
        # ./had_template_pion_v2.sh "$ens" "$cpus" "$hadron" "$prm_path" "$eigs_path" "$mom" "$out_path" "$prm_curt_path"
            #
}

job_submit "1" "Nuc_2pt" "36" "15"                                                         ###32x 96    GPU:12
#job_submit 0 prp_0 "3 3 3 2" 8 "1 1 2 4" 0 ${conf_path} "wrtini_Coulomb_wall.pl"        ###24x 64    GPU:4
# job_submit 1 seq_pop "3 2 3 3" 4 "1 1 2 2" 130 ${conf_path} "wrtini_sqtprop.pl"    ###24x 72    GPU:4 
# job_submit 2 seq_pop "2 2 2 2"  8 "1 1 2 4" 1 ${conf_path} "wrtini_sqtprop.pl"        ###32x 64    GPU:8
# job_submit 3 seq_pop "2 2 2 2"  8 "1 1 2 4" 0 ${conf_path}  "wrtini_sqtprop.pl"       ###32x 64    GPU:8
# job_submit 4 seq_pop "2 3 2 3" 32 "2 2 2 4" 0 ${conf_path}  "wrtini_sqtprop.pl"       ###48x 96    GPU:32 
#job_submit 5 all_ts_5 "2 3 2 3" 32 "2 2 2 4" 0 ${conf_path}  "wrtini_Coulomb_wall.pl"         ###48x 96    GPU:32 
# job_submit "1" "pdf_ens1" "3" "5"                                                         ###32x 96    GPU:12
# job_submit 7 seq_pop "2 3 2 3" 32 "2 2 2 4" 0 ${conf_path}  "wrtini_sqtprop.pl"       ###48x 96    GPU:32 
# job_submit 8 seq_pop "2 2 2 2"  8 "1 1 2 4" 100 ${conf_path}   "wrtini_Coulomb_wall.pl"        ###32x 64    GPU:8
# job_submit 9 seq_pop "2 3 2 3" 32 "2 2 2 4" 100 ${conf_path}   "wrtini_Coulomb_wall.pl"      ###48x 96    GPU:32 
# job_submit 10 seq_pop "6 3 2 4" 24 "1 2 2 6" 0 ${conf_path}  "wrtini_Coulomb_wall.pl"       ###48x144    GPU:48 
##--------------##

##--------------##
#job_submit 10 seq_pop "4 4 4 4" 24 "1 2 2 6" 0 ${conf_path}  "wrtini_Coulomb_wall.pl"       ###48x144    GPU:48 
