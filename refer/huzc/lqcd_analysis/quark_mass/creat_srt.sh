#!/bin/bash

# Define function
process_arrays() {
  # Accept two arrays as arguments
  local array1=("${!1}")
  local array2=("${!2}")

  local result=()  # Array to store results

  # Iterate over the first array
  for element in "${array1[@]}"; do
    local found=false

    # Iterate over the second array and check whether an identical element exists
    for item in "${array2[@]}"; do
      if [[ "$item" == "$element" ]]; then
        found=true
        break
      fi
    done

    # If the element is not found in the second array, add it to the result array
    if [[ $found == false ]]; then
      result+=("$element")
    fi
  done

  # Output the result array
  echo "${result[@]}"
}

# Test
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

# echo "Result array: ${result_array[@]}"