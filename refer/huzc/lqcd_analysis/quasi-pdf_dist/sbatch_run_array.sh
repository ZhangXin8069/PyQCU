#!/bin/bash -

#source ~ybyang/env-3.3.sh

function rand(){
    min=$1
    max=$(($2-$min+1))
    num=$(date +%s%N)
    echo $(($num%$max+$min))
}

function get_next_job()
{
if mkdir $1 &>/dev/null
then
  if [ $3 -eq "0" ]; then
       jobnum=$(ls $2 | head -1)
  else
       jobnum=$(ls $2 | tail -1)
  fi
  if [ "$jobnum" != "" ]
  then
       rmdir $2/$jobnum
  fi
  echo "$jobnum"
rm -r $1
else
  echo $(get_next_job $1 $2 $3)
fi
}


func_RunArray0(){
dir=$1
log=$2
echo "log = ${log}"
ini_out="${log}/ini_out"
file_list=$3
keyword=$4
TASK_ID=$5
log_prefix=$6

if [ ! -d "./${dir}/" ]; then
        mkdir ${dir} 
else
        echo file exist
fi

if [ ! -d "./${log}/" ]; then
        mkdir ${log} 
else
        echo file exist
fi

if [ ! -d "./${ini_out}/" ]; then
        mkdir ${ini_out} 
else
        echo file exist
fi

if [ ${SLURM_ARRAY_TASK_ID} -eq "0" ]; then
	if [ ${file_list} != "_continue_" ]; then
        	rm -rf "./${log}/jobs/"
        	for i in $(cat ${file_list}); 
        	do 
                        grep -q  "${keyword}" ./${log}/${log_prefix}.${i}
                        if [ $? -eq "0"  ]; then
                                continue
                        else
                                mkdir -p "./${log}/jobs/${i}"
                        fi
        	done
        else
                echo "continue"
	fi
else
        sleep $((10+${SLURM_ARRAY_TASK_ID}*1))
        echo ${SLURM_ARRAY_TASK_ID}, begin: ./${log}/err.${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.${i}
fi

rm -r ./${log}/locker

loop=0
while true
do
    loop=$((${loop}+1))
	i=$(get_next_job ./${log}/locker ./${log}/jobs $7)
	if [ "$i" == "" ]; then
	    echo "Nothing to do"
	    break
	fi

    echo "------------------------------------------" >>./${log}/${log_prefix}.${i}
    echo "Start time: `date`" >>./${log}/${log_prefix}.${i}
    echo "SLURM_JOB_ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" >>./${log}/${log_prefix}.${i}
    echo "SLURM_NODEs: $SLURM_JOB_NODELIST" >>./${log}/${log_prefix}.${i}

    run_job ${i} ./${log}/${log_prefix}.${i} ${ini_out} ./${log}/err.${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.${i}
    grep -q  "${keyword}" ./${log}/${log_prefix}.${i}
    if [ $? -eq "1"  ]; then
            mkdir -p "./${log}/jobs/${i}"
    fi
#     break
    echo "loop is ${loop}"
        
done
}


func_RunArray() {
	func_RunArray0 $1 $2 $3 "$4" $5 $6 0
}

func_RunArray_tail() {
	func_RunArray0 $1 $2 $3 "$4" $5 $6 1
}
