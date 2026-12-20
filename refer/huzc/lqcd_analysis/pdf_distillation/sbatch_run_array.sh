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

function check_update (){
    echo "huzhch:$5 $6 $7 $8"
    run_job $5 $6 $7 $8 &

    start=$(date +%s)

    while true
    do
            sleep $2

            current=$(date +%s)
            filetime=$(stat -c %Y $6)

    #        echo $current $filetime >> $8

            if [ $[ $current-$start ] -gt $1 ]; then
                if [ $[ $current-$filetime ] -gt $3 ]; then
                        echo "Time out, kill the job" >> $8
                        killall mpirun >> $8
                        echo "Rerun the job" >> $8
                        return 1
                else
                        echo "Continue, " $[ $current-$filetime ] >> $8
                fi
            fi

            grep -q  "$4" $6 
            if [ $? -eq "0"  ]; then
                    echo "keyword found" $[ $current-$filetime ] >> $8
                    return 0;
            else
                    echo "keyword not found" $[ $current-$filetime ] >>$8
            fi

            top -b -n 1 | grep -q mpirun
            if [ $? -eq "1"  ]; then
                    echo "mpirun ended" $[ $current-$filetime ]>> $8
                    return 2;
            else
                    echo "mpirun is runing" $[ $current-$filetime ] >> $8
            fi

    done
}

func_RunArray0(){
dir=$1
log=$2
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

count=0;

while true
do
	i=$(get_next_job ./${log}/locker ./${log}/jobs ${10})
	if [ "$i" == "" ]; then
	    echo "Nothing to do"
	    break
	fi

echo "------------------------------------------" >>./${log}/${log_prefix}.${i}
echo "Start time: `date`" >>./${log}/${log_prefix}.${i}
echo "SLURM_JOB_ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" >>./${log}/${log_prefix}.${i}
echo "SLURM_NODEs: $SLURM_JOB_NODELIST" >>./${log}/${log_prefix}.${i}

    check_update $7 $8 $9 "${keyword}" ${i} ./${log}/${log_prefix}.${i} ${ini_out} ./${log}/err.${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.${i}
    flag=$?
    if [ $flag -eq 0 ]; then
            echo "Job finished" >> ./${log}/err.${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.${i}
    fi
    if [ $flag -eq 1 ]; then
            echo "Job restart" >> ./${log}/err.${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.${i}
            mkdir -p "./${log}/jobs/${i}"
    fi
    if [ $flag -eq 2 ]; then
            echo "Job abort" >> ./${log}/err.${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.${i}
            break;
    fi

    count=$(($count+1))
    if [ ${count} -ge ${11}  ]; then
            echo "counting break!" >> ./${log}/err.${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.${i}
            break;
    fi

    # break
done
}


func_RunArray_timer() {
	func_RunArray0 $1 $2 $3 "$4" $5 $6 $7 $8 $9 0 0
}

func_RunArray_timer_tail() {
	func_RunArray0 $1 $2 $3 "$4" $5 $6 $7 $8 $9 1 0
}

t_wait=600
t_check=100
t_dead=1800

func_RunArray() {
	func_RunArray0 $1 $2 $3 "$4" $5 $6 $t_wait $t_check $t_dead 0 200
}

func_RunArray_tail() {
	func_RunArray0 $1 $2 $3 "$4" $5 $6 $t_wait $t_check $t_dead 1 0
}

func_RunArray_all() {
	func_RunArray0 $1 $2 $3 "$4" $5 $6 $t_wait $t_check $t_dead 0 65535
}

func_RunArray_all_tail() {
	func_RunArray0 $1 $2 $3 "$4" $5 $6 $t_wait $t_check $t_dead 1 65535
}
