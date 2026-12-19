#!/bin/bash
#SBATCH --job-name=ctc_chroma
#SBATCH --partition=cpu6248R,cpueicc,i72c512g,gpu-debug
#SBATCH --output=huoutcpu.txt
#SBATCH --error=huoutcpu.txt
#SBATCH --nodes=1
#SBATCH -n 12
##SBATCH --time=30:00 

source /public/home/huzc/chroma_folder/chroma_cpu_ex/env_chroma_cpu.sh

echo "write xml file"
python3 write_xml.py  1 10000  > ./test.xml


echo "excute chroma"
# mpirun \
#     -np 1 \
#     ./chroma \
#         -i ${ini_out}/ini.col_${conf_num}.xml  \
#         -o ./outtest.xml > ./${log_path2}   2>&1
mpirun \
    -np 12 \
    ./chroma \
        -i ./test.xml  \
        -o ./outtest.xml \
        > ./log.test   2>&1
