#!/bin/bash 




function job_submit(){

    ens=$1
    job_name="${ens}prop_chroma"
    if [ "$ens" == "0" ];then
        cpus=1
    elif [ "$ens" == "1" ]; then
        cpus=4
        geom="1 1 2 2"
    elif [ "$ens" == "2" ]; then
        cpus=8
    fi

    nodes=$(((${cpus}-1)/4+1))
    array_max=$2
    py_wrt="main_wrt_chroma_quasi-pdf.py"
    class="quasi-pdf"

    sbatch \
         -n ${cpus} \
         --nodes=${nodes} \
         --job-name="$job_name" \
         --array=0-$array_max \
            ./had_template.sh "$ens" "$cpus" "${py_wrt}" "$class" "${geom}"
}

   
job_submit "1" "0"
