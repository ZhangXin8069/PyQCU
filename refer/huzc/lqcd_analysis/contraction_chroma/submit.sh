#!/bin/bash 
#


function job_submit(){

    ens=$1
    job_name="ctct_chroma"
    if [ "$ens" == "0" ];then
        cpus=1
    elif [ "$ens" == "1" ]; then
        cpus=12
    elif [ "$ens" == "2" ]; then
        cpus=8
    fi
    nodes=$(((${gpus}-1)/4+1))
    array_max=$2
    

    sbatch \
         -n ${cpus} \
         --nodes=${nodes} \
         --job-name="$job_name" \
         --array=0-$array_max \
            ./had_template.sh "$ens" "$cpus"

}
   
job_submit "1" "5"

#job_submit 0 prp_0 "3 3 3 2" 8 "1 1 2 4" 0 ${conf_path} "wrtini_Coulomb_wall.pl"        ###24x 64    GPU:4
# job_submit 1 seq_pop "3 2 3 3" 4 "1 1 2 2" 130 ${conf_path} "wrtini_sqtprop.pl"    ###24x 72    GPU:4 
# job_submit "2" "prop" "2 2 2 2" "8" "1 1 1 8" "0" "${conf_path}"         ###32x 64    GPU:8
# job_submit 3 seq_pop "2 2 2 2"  8 "1 1 2 4" 0 ${conf_path}  "wrtini_sqtprop.pl"       ###32x 64    GPU:8
# job_submit 4 seq_pop "2 3 2 3" 32 "2 2 2 4" 0 ${conf_path}  "wrtini_sqtprop.pl"       ###48x 96    GPU:32 
#job_submit 5 all_ts_5 "2 3 2 3" 32 "2 2 2 4" 0 ${conf_path}  "wrtini_Coulomb_wall.pl"         ###48x 96    GPU:32 
# job_submit 6 seq_pop "2 2 2 2" 12 "1 2 2 3" 0 ${conf_path} "wrtini_sqtprop.pl"         ###32x 96    GPU:12
# job_submit 7 seq_pop "2 3 2 3" 32 "2 2 2 4" 0 ${conf_path}  "wrtini_sqtprop.pl"       ###48x 96    GPU:32 
# job_submit 8 seq_pop "2 2 2 2"  8 "1 1 2 4" 100 ${conf_path}   "wrtini_Coulomb_wall.pl"        ###32x 64    GPU:8
# job_submit 9 seq_pop "2 3 2 3" 32 "2 2 2 4" 100 ${conf_path}   "wrtini_Coulomb_wall.pl"      ###48x 96    GPU:32 
# job_submit 10 seq_pop "6 3 2 4" 24 "1 2 2 6" 0 ${conf_path}  "wrtini_Coulomb_wall.pl"       ###48x144    GPU:48 
##--------------##

##--------------##
#job_submit 10 seq_pop "4 4 4 4" 24 "1 2 2 6" 0 ${conf_path}  "wrtini_Coulomb_wall.pl"       ###48x144    GPU:48 



