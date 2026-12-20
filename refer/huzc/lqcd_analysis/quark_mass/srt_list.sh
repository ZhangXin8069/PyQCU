#!/bin/bash

mid_words()
{
    local name1=$1
    local name2=$2
    local str=$3
    local information=$(echo $str |sed "s/.*${name1}//g"|sed "s/${name2}.*//g")
    echo $information
}

# Function to generate a random number
function generate_random_number() {
  local num
  while true; do
    num=$(shuf -i "$min"-"$max" -n 1)
    local unique=true
    for i in "${random_numbers[@]}"; do
      if [ "$num" -eq "$i" ]; then
        unique=false
        break
      fi
    done
    if "$unique"; then
      echo "$num"
      return
    fi
  done
}

# Function to generate a random integer array
function generate_random_array() {
  local min=$1
  local max=$2
  local count=$3
  local input_array=("${@:4}")

  # Check whether the input array contains duplicate elements
  if [ ${#input_array[@]} -ne "$(echo "${input_array[@]}" | tr ' ' '\n' | sort -u | wc -l)" ]; then
    echo "输入数组中存在重复元素，请确保输入数组中的元素互不相同。"
    return
  fi

  # Generate the random number array
  local random_numbers=()
  while [ ${#random_numbers[@]} -lt "$count" ]; do
    random_numbers+=("$(generate_random_number)")
  done

  # Ensure the array contains all numbers from the manually provided array
  for num in "${input_array[@]}"; do
    if ! [[ " ${random_numbers[@]} " =~ " $num " ]]; then
      random_numbers+=("$num")
    fi
  done

  # Sort the array
  sorted_numbers=($(printf "%s\n" "${random_numbers[@]}" | sort -n))

  # Output the requested number of random integers
  echo "${sorted_numbers[@]:0:$count}"
}

generate_random_numbers() {
  local start=$1
  local end=$2
  local count=$3

  # Check whether the input parameters are valid
  if [[ $start -gt $end ]]; then
    echo "错误：起始值大于结束值！"
    return 1
  fi

  if [[ $count -gt $((end - start + 1)) ]]; then
    echo "错误：生成的随机数数量超过区间范围！"
    return 1
  fi

  # Generate random numbers with the shuf command and sort them with sort
  local numbers=$(shuf -i $start-$end -n $count | sort -n | tr '\n' ' ' | awk '!a[$0]++')

  echo "${numbers}"
}

# Define the quicksort function
function quick_sort() {
  local arr=("$@")
  local len=${#arr[@]}
  if [ $len -le 1 ]; then
    echo "${arr[*]}"
    return
  fi

  local pivot=${arr[0]}
  local lesser=()
  local greater=()

  for ((i = 1; i < len; i++)); do
    if [ "${arr[i]}" -lt "$pivot" ]; then
      lesser+=("${arr[i]}")
    else
      greater+=("${arr[i]}")
    fi
  done

  echo "$(quick_sort "${lesser[@]}") $pivot $(quick_sort "${greater[@]}")"
}

#------------------------------------------------------------------------------------------
cfg_name=(          "beta6.20_mu-0.2770_ms-0.2310_L24x64" "beta6.20_mu-0.2770_ms-0.2400_L24x72" "beta6.20_mu-0.2770_ms-0.2400_L32x64" "beta6.20_mu-0.2790_ms-0.2400_L32x64" "beta6.20_mu-0.2790_ms-0.2400_L48x96" "beta6.20_mu-0.2825_ms-0.2310_L48x96"\
                    "beta6.41_mu-0.2295_ms-0.2050_L32x96" "beta6.41_mu-0.2295_ms-0.2050_L48x96" "beta6.41_mu-0.2320_ms-0.2050_L32x64" "beta6.41_mu-0.2320_ms-0.2050_L48x96"\
                    "beta6.72_mu-0.1850_ms-0.1700_L48x144"\
)
#------------------------------------------------------------------------------------------

No_ensemble=10
cfg=${cfg_name[${No_ensemble}]}
cfg_list=($(cat "./list_folder_old/list_${cfg}"))


# prop_path="/public/home/huzhch/data/public_share/beta6.20_mu-0.2770_ms-0.2310_L24x64/Propagators/"
prop_path="/home/huzhch/LQCD_analysis/quark_mass_joint_fit/input/hubl_result_old/${cfg}/"
# prop_path="/home/huzhch/LQCD_analysis/quark_mass_joint_fit/input/hubl_result/${cfg}/"
for list in ${cfg_list[@]}
do
    echo "checking cfg:${list}"
    prop=($(ls ${prop_path}/${list}/ds100000715_psk/Twopt_*))
    echo "${#prop[@]} props exist!"
    if [ ${#prop[@]} != 0 ]; then
        declare -i i=0
        for prop_file in ${prop[@]};
        do
            arr[$i]=$(mid_words "_t" "_m" ${prop_file})
            if [ $i != 0 ]; then
                if [[ ${arr[$i]} != ${arr[$(($i-1))]} ]];then
                    i=$(($i+1))
                fi
            else
                i=$(($i+1))
            fi
        done
        if [[ ${arr[$i]} = ${arr[$i-1]} ]];then
            arr_new=${arr[*]:0:$i}
        fi
        arr_new2=($(echo ${arr_new[*]} |tr ' ' '\n' |sort -n))
        num=$(($i+1))
        # ${num}
        # echo "i:"$i
        echo "there are ${arr_new2[@]} exist!"
        # arr_result=($(generate_random_array 0 $((nt-1)) $((${num_tsource})) ${arr_new2[@]}))
    else
        # arr_result=($(generate_random_numbers 0 $((${nt}-1)) ${num_tsource}))
        echo "error! some wrong"
    fi


    echo ${arr_result[@]}
    # if [ ${#arr_result[@]} != ${num_tsource} ];then
    #     echo "${#arr_result[@]} != ${num_tsource}"
    #     exit
    # fi



    # list_cfg_folder="./srt_list_folder_2pt_old/srt_list_${cfg}/"
    # list_cfg_folder="./srt_list_folder_2pt_light/srt_list_${cfg}/"
    list_cfg_folder="./srt_list_folder_2pt_strange/srt_list_${cfg}/"




    mkdir ${list_cfg_folder}
    list_file="${list_cfg_folder}/${list}"
    # if [ ! -e ${list_file} ]; then
    if [ 1 ]; then
        :>$list_file
        for ii in ${arr_new2[@]};
        do
            echo $ii >> $list_file
        done
        echo "input random time source done!"
    else
        echo "Time source list exist!exit!"
    fi
    # break
    echo "------------------"
done






