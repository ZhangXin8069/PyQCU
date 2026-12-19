#!/bin/sh


set_parameters(){
    nt_arr=(64 72 64 64 96 96 96 96 64 96 144)
}




set_parameters
xmlfile="ini_sh_kyon.xml"




particle_arr=( "0 1 2" "3 4 5" "6 7 8" )


for ((i=0;i<=10;i++))
do
    No_ensemble=$i
    # No_ensemble="0 1 2 3 4 5 6 7 8 9 10"
    
    # fit_windows_start="5 5 5 5 5 5 5 5 5"
    # declare -i t_end=${nt_arr[${No_ensemble}]}/2-4
    # fit_windows_end="${t_end} ${t_end} ${t_end} ${t_end} ${t_end} ${t_end} ${t_end} ${t_end} ${t_end}"

    for((j=1;j<2;j++))
    do
        pars=${particle_arr[$j]}
        # echo ${pars}
        :>${xmlfile}
        cat << EFO | tee ./${xmlfile}
<?xml version="1.0" encoding="UTF-8"?>
    <ele>
    <!-- shell parameter -->
        <No_ensemble>${No_ensemble}</No_ensemble>
        <hardron>Kaon</hardron>
        <particle>${pars}</particle>
        <resample_type>Bootstrap</resample_type>        
        <!-- Bootstrap Jackknife -->
        <!-- ./input/hubl_result_old/ -->
        <!-- ./list_folder_old -->
        <input_path>./input/kyon_hubl_result/</input_path>
        <src_folder>./srt_list/srt_list_folder_2pt_kaon/</src_folder>
        <list_folder>./list_folder_Kaon/</list_folder>
        <output_path>./output/</output_path>
        <!-- ./srt_list_folder_2pt_old -->
        <num_srt>3</num_srt>
        <fit_correlation>True</fit_correlation>
        <!-- ./output_normal/    ./output_test_vI/ ./output_check_c05/out_4_new/ -->
        <!-- <print_date_list>0</print_date_list> -->
        <!-- <tsrc>0</tsrc> -->
        <!-- python parameter -->
        <fit_mod>Fix_Windows</fit_mod>
        <!-- Find_Windows ; Fix_Windows -->
        <fit_windows_start>10</fit_windows_start>
        <fit_windows_end>30</fit_windows_end>.
        <one2E>1 1 1 1 1 1 1 1 1</one2E>
    </ele>

EFO

    ./run_joint_fit4kyon.sh
    done
    # ./plot_kyon.sh
done