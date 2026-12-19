#!/bin/sh


set_parameters(){
    nt_arr=(64 72 64 64 96 96 96 96 64 96 144)
}




set_parameters
xmlfile="ini_sh.xml"

for ((i=0;i<=10;i++))
do
    No_ensemble=$i
    # No_ensemble="0 1 2 3 4 5 6 7 8 9 10"
    # particle="0 1 2"
    # fit_windows_start="5 5 5"
    # declare -i t_end=${nt_arr[${No_ensemble}]}/2-2
    # fit_windows_end="${t_end} ${t_end} ${t_end}"
    if [ $i == "5" ];then
        fit_correlation="False"
    else
        fit_correlation="True"
    fi
    echo ${fit_correlation}

    :>${xmlfile}
    cat << EFO | tee ./${xmlfile}
<?xml version="1.0" encoding="UTF-8"?>
    <ele>
    <!-- shell parameter -->
        <No_ensemble>${i}</No_ensemble>
        <hardron>Pion</hardron>
        <particle>3 4 5</particle>
        <resample_type>Bootstrap</resample_type>        
        <!-- Bootstrap Jackknife -->
        <input_path>./input/hubl_result/</input_path>
        <!-- ./input/hubl_result_old/ -->
        <list_folder>./list_folder_old</list_folder>
        <!-- ./list_folder_old -->
        <src_folder>./srt_list_folder_2pt</src_folder>
        <!-- ./srt_list_folder_2pt_old -->
        <num_srt>3</num_srt>
        <fit_correlation>${fit_correlation}</fit_correlation>
        <output_path>./output/</output_path>
        <!-- ./output_normal/    ./output_test_vI/ -->
        <!-- <print_date_list>0</print_date_list> -->
        <!-- <tsrc>0</tsrc> -->
        <!-- python parameter -->
        <fit_mod>Fix_Windows</fit_mod>
        <!-- Find_Windows ; Fix_Windows -->
        <fit_windows_start>10 10 10</fit_windows_start>
        <fit_windows_end>40 40 40</fit_windows_end>
        <one2E>1 1 1 1 1 1 1 1 1</one2E>
    </ele>

EFO

    ./run_joint_fit.sh
    ./plot.sh
done