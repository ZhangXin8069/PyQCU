#!/bin/bash

# 定义函数
process_arrays() {
  # 接收两个数组作为参数
  local array1=("${!1}")
  local array2=("${!2}")
  
  local result=()  # 存储结果的数组
  
  # 遍历第一个数组
  for element in "${array1[@]}"; do
    local found=false
    
    # 遍历第二个数组，检查是否存在相同的元素
    for item in "${array2[@]}"; do
      if [[ "$item" == "$element" ]]; then
        found=true
        break
      fi
    done
    
    # 如果在第二个数组中找不到元素，则将其添加到结果数组中
    if [[ $found == false ]]; then
      result+=("$element")
    fi
  done
  
  # 输出结果数组
  echo "${result[@]}"
}

# 测试
cfg_list=($(cat "./list_folder/list_beta6.72_mu-0.1850_ms-0.1700_L48x144"))

for li in ${cfg_list[@]}
do
    echo "${li}---------------------------------------------------------------"
    array1=($(cat "./srt_list_folder_2pt_light/srt_list_beta6.72_mu-0.1850_ms-0.1700_L48x144/${li}"))
    echo "arr1=" ${array1[@]}
    array2=($(cat "./srt_list_folder_2pt_strange/srt_list_beta6.72_mu-0.1850_ms-0.1700_L48x144/${li}"))
    echo "arr2=" ${array2[@]}
    result_array=($(process_arrays array1[@] array2[@]))
    echo "new arr=" ${result_array[@]}
    echo ${result_array[@]}
    :>./srt_list_folder_2pt_check05/srt_list_beta6.72_mu-0.1850_ms-0.1700_L48x144/${li}
    for ii in ${result_array[@]};
        do
            echo $ii >> "./srt_list_folder_2pt_check05/srt_list_beta6.72_mu-0.1850_ms-0.1700_L48x144/${li}"
        done
    # echo ${result_array[@]} > "./srt_list_folder_2pt_check05/srt_list_beta6.72_mu-0.1850_ms-0.1700_L48x144/${li}"
done

# array1=( 1  4 95 30 2 4 5)
# array2=( 1 4 )

# result_array=($(process_arrays array1[@] array2[@]))

# echo "结果数组: ${result_array[@]}"