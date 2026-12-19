#!/bin/bash

##sbatch --partition=kshdnormal,kshdexclu07,
##sbatch --output=test.sh.out
##sbatch --error=test.sh.err
##sbatch --ntasks-per-node=32
####sbatch --ntasks-per-socket=1
##sbatch --exclusive
###sbatch --exclude=j20r1n[09-19]
##sbatch --gres=dcu:4
##sbatch --mem=100g

#SBATCH --partition=kshdnormal
##SBATCH --output=test.sh.out
##SBATCH --error=test.sh.err
#SBATCH --ntasks-per-node=32
##SBATCH --ntasks-per-socket=1
#SBATCH --exclusive
##SBATCH --exclude=j20r1n[09-19]
#SBATCH --gres=dcu:4
##SBATCH --mem=100G

module load apps/anaconda3/5.2.0

##########################################################################
#####                                read me                          #####
#####     the shell is used to give main.py the initail data file     #####   
#####                             py_ini.xml                          #####  
###########################################################################
# export OMPI_MCA_regx=naive
mid_words()
{
    local name1=$1
    local name2=$2
    local str=$3
    local information=$(echo $str |sed "s/.*${name1}//g"|sed "s/${name2}.*//g")
    echo $information
}
#-----------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------
extra_arr()
{
    local arr=( $1 )    
    local num=( $2 )
    local new_arr
    declare -i j=0
    for i in ${num[@]}
    do
        new_arr[$j]=${arr[$i]}
        j=$j+1
    done
    echo ${new_arr[@]}
}
#-----------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------
readxml()
{
    local name=$1
    local xmlfile=$2
    local information=$(grep -E -o -e "<${name}>.+</${name}>" ${xmlfile}|sed "s/<${name}>//g"|sed "s/<\/${name}>//g")
    echo $information
 }
#-----------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------
set_para(){
    cfg_bfn_arr=( "0.C11P29Ss" "1.C11P29S" "2.C11P29M" "3.C11P22M" "4.C11P22L"
                  "5.C11P14L" "6.C08P30S" "7.C08P30M" "8.C08P22S" "9.C08P22M" 
                  "10.C06P30S" )
    ns_arr=(24 24 32 32 48 48 32 48 32 48 48)
    nt_arr=(64 72 64 64 96 96 96 96 64 96 144)
    beta_arr=(6.20 6.20 6.20 6.20 6.20 6.20 6.41 6.41 6.41 6.41 6.72)
    ml_arr=(-0.2770 -0.2770 -0.2770 -0.2790 -0.2790 -0.2825 -0.2295 -0.2295 -0.2320 -0.2320 -0.1850)
    ms_arr=(-0.2310 -0.2400 -0.2400 -0.2400 -0.2400 -0.2310 -0.2050 -0.2050 -0.2050 -0.2050 -0.1700)
    vI0_arr=(0.951479 0.951479 0.951479 0.951545 0.951545 0.951570 0.956942 0.956984 0.957017 0.957006 0.963137)
# "-0.2770 -0.2760 -0.2750  -0.2400 -0.2355 -0.2310 0.4780 0.4800 0.4820" 0 1
    lmass_arr=(
                    "-0.2770 -0.2760 -0.2750  -0.2400 -0.2355 -0.2310 0.4780 0.4800 0.4820"
                    "-0.2770 -0.2760 -0.2750  -0.2400 -0.2355 -0.2310 0.4780 0.4800 0.4820"
                    "-0.2780 -0.2770 -0.2760  -0.2400 -0.2355 -0.2310 0.4780 0.4800 0.4820"
                    "-0.2790 -0.2780 -0.2770  -0.2400 -0.2355 -0.2310 0.4780 0.4800 0.4820"
                    "-0.2790 -0.2780 -0.2770  -0.2400 -0.2355 -0.2310 0.4780 0.4800 0.4820"
                    "-0.2825 -0.2820 -0.2815  -0.2400 -0.2355 -0.2310 0.4780 0.4800 0.4820"
                    "-0.2295 -0.2288 -0.2275  -0.2050 -0.2030 -0.2010 0.2326 0.2340 0.2354"
                    "-0.2307 -0.2295 -0.2288  -0.2050 -0.2030 -0.2010 0.2326 0.2340 0.2354"
                    "-0.2320 -0.2307 -0.2295  -0.2050 -0.2030 -0.2010 0.2326 0.2340 0.2354"
                    "-0.2320 -0.2307 -0.2295  -0.2050 -0.2030 -0.2010 0.2326 0.2340 0.2354"
                    "-0.1850 -0.1845 -0.1840  -0.1700 -0.1694 -0.1687 0.0770 0.0780 0.0790"
    )
    #   correlated windows
    fit_windows_start_arr=(
        " 20 20 20 11 11 11 15 15 15"                                            #0
        " 11 11 11 17 17 16 15 15 15"                                            #1
        " 10 10 10 14 14 14 17 17 17"                                            #2
        " 15 15 15 12 12 12 15 15 15"                                            #3
        " 30 30 30 20 20 20 21 21 21"                                            #4
        " 10 10 10 14 14 14 18 18 18"                                            #5
        " 28 28 28 12 12 12 20 20 20"                                            #6
        " 14 14 14 12 14 14 22 22 22"                                            #7
        " 14 14 14 10 10 10 15 15 15"                                            #8
        " 15 15 15 21 21 21 18 18 18"                                            #9
        " 20 20 20 20 20 20 20 20 20"                                            #10
    )
    
    fit_windows_end_arr=(
        " 30 30 30 24 24 24 29 29 29"                                            #0
        " 29 29 29 32 32 27 30 30 30"                                            #1
        " 25 25 25 24 24 24 29 29 29"                                            #2
        " 25 25 25 29 29 29 28 28 28"                                            #3
        " 40 40 40 35 35 35 37 37 37"                                            #4
        " 40 40 40 28 28 28 30 30 30"                                            #5
        " 46 46 46 26 26 26 35 35 35"                                            #6
        " 26 26 26 23 24 24 36 36 36"                                            #7
        " 26 26 26 29 28 28 26 26 26"                                            #8
        " 28 28 28 31 31 31 32 32 32"                                            #9
        " 50 50 50 50 50 50 50 50 50"                                            #10
    )

    #   uncorrelated windows
    # fit_windows_start_arr=(
    #                     " 11 11 11 "            #0 18 18 18
    #                     " 11 11 11"          #1
    #                     " 10 10 10"          #2
    #                     " 10 10 10 10 10 10"          #3
    #                     " 15 15 15 15 15 15"          #4
    #                     " 20 20 20"          #5
    #                     " 10 10 10"          #6
    #                     " 14 14 14"          #7
    #                     " 10 10 10"          #8
    #                     " 15 15 15"          #9
    #                     " 30 30 30"          #10
    #                     )
    
    # fit_windows_end_arr=(
    #                     " 28 28 28 "        #0 28 28 28
    #                     " 29 29 29"         #1
    #                     " 25 25 25"         #2
    #                     " 25 25 25 25 25 25"         #3
    #                     " 35 35 35 35 35 35"         #4
    #                     " 40 40 40"         #5
    #                     " 35 35 35"         #6
    #                     " 40 40 40"         #7
    #                     " 25 25 25"         #8
    #                     " 40 40 40"         #9
    #                     " 60 60 60"         #10
    #                     )




    Z_V=( "0.79676(32)" "0.79814(23)" "0.79810(13)" "0.79957(13)" "0.79954(05)" "0.79957(06)" "0.83548(12)" "0.83511(04)" "0.83579(09)" "0.83567(05)" "0.86855(04)" )

    # Z_S=( "0.889(25)" "0.889(25)  "  "0.900(13)  "   "0.900(14)  "   "0.892(19) "   "0.894(23) "   "0.879(13)   " " 0.871(15) "   "0.8740(90)" " 0.867(13)  "  "0.8203(64) " ) 

    # old
    # Z_A=( "0.8362(30)" "0.8362(30) "  "0.8351(23) "   "0.83838(98)"   "0.8387(16)"   "0.8373(14)"   "0.8732(12)  " " 0.8717(12)"   "0.8715(10)  " " 0.8735(16) "  "0.89825(34)" ) 
    # Z_P=( "0.726(24)"  "0.726(24)  "  "0.723(13)  "   "0.721(11)  "   "0.722(13) "   "0.724(17) "   "0.7200(86)  " " 0.717(11) "   "0.717(12)   " " 0.720(12)  "  "0.6968(74) " )

    #new date:July 10
    Z_A=("0.85793(79)" "0.85596(74)"  "0.85878(66)"   "0.85854(42)"   "0.85804(70)"  "0.85834(65)"
         "0.88182(57)" "0.88260(66)" "0.88106(51)" "0.88108(88)"
         "0.90161(29)")      
    Z_P=("0.713(11)"   "0.717(14)"    "0.709(10)"     "0.715(10)"     "0.714(10)"    "0.709(12)"\
         "0.685(09)" "0.691(06)" "0.692(07)" "0.690(09)"\
         "0.677(07)")
    # date:July 12
    Z_A=("0.85793(79)" "0.85596(74)"  "0.85878(66)"   "0.85854(42)"   "0.85804(70)"  "0.85834(65)"
         "0.88182(57)" "0.88260(66)" "0.88106(51)" "0.88108(88)"
         "0.90161(29)")
    Z_P=("0.713(11)"   "0.717(14)"    "0.709(10)"     "0.715(10)"     "0.714(10)"    "0.709(12)"\
         "0.685(09)" "0.691(06)" "0.692(07)" "0.690(09)"\
         "0.677(07)")
    #old
    Z_S=("0.934(10)"   "0.929(12)"    "0.933(13)"    "0.930(12)"   "0.939(11)"   "0.937(10)"   "0.853(12)" "0.863(09)" "0.852(10)" "0.864(08)" "0.786(12)")
    Z_T=("0.874(03)"   "0.873(02)"    "0.875(02)"    "0.876(02)"   "0.875(02)"   "0.876(02)"   "0.929(02)" "0.929(02)" "0.927(01)" "0.928(01)" "0.982(03)")
    # Z_T=( "0.8587(30)" "0.8587(30) "  "0.8588(24) "   "0.8604(25) "   "0.8603(25)"   "0.8597(27)"   "0.9151(27)  " " 0.9140(27)"   "0.9159(34)  " " 0.9183(30) "  "0.9720(29) " )
    


    # alttc_arr=( 0.10541 0.10541 0.10541 0.10541 0.10541 0.10541 0.07690 0.07690 0.07690 0.07690 0.05113 )
    alttc_arr=( 0.10530 0.10530 0.10530 0.10530 0.10530 0.10530 0.07746 0.07746 0.07746 0.07746 0.05187 )   
    # err_alttc=( 0.00012 0.00012 0.00012 0.00012 0.00012 0.00011 0.00018 0.00018 0.00018 0.00014 )
    # alttc_arr=( 0.10995 0.106285 0.106717 0.104396 0.104360  0.103806  0.079084 0.078885 0.076270 0.076768 0.053718 )
    # err_alttc_arr=( 0.00015 0.000057 0.000049 0.000061 0.000028 0.000046 0.000059 0.000024  0.000066 0.000030 0.000036 )
    err_alttc_arr=( 0 0 0 0 0 0 0 0 0 0 0 0 )
}



#-----------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------
initial()
{
    if [ ! -e ./output/ ];then
        mkdir ./output/
    fi

    if [ ! -e ./input/ ];then
        mkdir ./input/
    fi

    if [ ! -e ./temp_folder ];then
        mkdir ./temp_folder/
    fi
}


main(){
        
    initial
    set_para
    echo "run.sh: Start read xml"
    ens=$1
    ini_file="./ini_folder/ini_ens${ens}.xml"
    echo $ini_file
    echo $(date) >> log_ini
    cat ${ini_file} >> log_ini
    printf "\n\n\n" >> log_ini

    No_ensemble=$(readxml No_ensemble ${ini_file})
    echo "run.sh: No_ensemble=${No_ensemble}."
    particle=( $(readxml particle ${ini_file}) )
    echo "particle ${particle[@]}"
    input_path=$(readxml input_path ${ini_file})
    echo "run.sh: input_path=${input_path}."
    output_path=$(readxml output_path ${ini_file})
    echo "run.sh: output_path=${output_path}."
    resample_type=$(readxml resample_type ${ini_file})
    fit_correlation=$(readxml fit_correlation ${ini_file})
    list_folder=$(readxml list_folder ${ini_file})
    # print_date_list=$(readxml print_date_list ${ini_file})
    # echo "run.sh: print_date_list=${print_date_list}."
    fit_mod=$(readxml fit_mod ${ini_file})
    printf "fit_mod is ${fit_mod}\n"
    if [ ${fit_mod} == "Find_Windows" ];then
        fit_windows_start=$(readxml fit_windows_start ${ini_file})
        fit_windows_end=$(readxml fit_windows_end ${ini_file})
        # printf "$fit_windows_start \n"
        # printf "$fit_windows_end \n"
    else
        fit_windows_start=$( extra_arr "${fit_windows_start_arr[${No_ensemble}]}" "$(echo ${particle[@]})" )
        fit_windows_end=$( extra_arr "${fit_windows_end_arr[${No_ensemble}]}" "$(echo ${particle[@]})" )
    fi
    printf "run.sh: fit_windows_start: $fit_windows_start \n"
    printf "run.sh: fit_windows_end: $fit_windows_end \n"
    one2E=$(readxml one2E ${ini_file})

    cfg_bfn="${cfg_bfn_arr[${No_ensemble}]}"
    quark_mass_array=( $(extra_arr "${lmass_arr[${No_ensemble}]}" "$(echo ${particle[@]})") )
    ns=${ns_arr[${No_ensemble}]}
    nt=${nt_arr[${No_ensemble}]}
    beta=${beta_arr[${No_ensemble}]}
    ml=${ml_arr[${No_ensemble}]}
    ms=${ms_arr[${No_ensemble}]}
    vI0=${vI0_arr[${No_ensemble}]}
    cfg_name="beta${beta}_mu${ml}_ms${ms}_L${ns}x${nt}"         ##the name of configration
    echo "run.sh: ${cfg_name}"
    alttc=${alttc_arr[${No_ensemble}]}
    err_alttc=${err_alttc_arr[${No_ensemble}]}

    echo "run.sh: input_path=\"${input_path}\""

    # output="./output_test_vI"

    if [ ! -e "${output_path}/2pt_${cfg_name}/" ]; then
        mkdir "${output_path}/2pt_${cfg_name}/"
    fi
    if [ ! -e "${output_path}/chipt_${cfg_name}/" ]; then
        mkdir "${output_path}/chipt_${cfg_name}/"
    fi

    input_path=( "${input_path}/${cfg_name}/ds100001515_psk/" "${input_path}/${cfg_name}/ds100000715_psk/" "${input_path}/${cfg_name}/ds100001515_wsk/" )
    output_link="${output_path}/2pt_${cfg_name}/"

    declare -i i=0
    for quark_mass in ${quark_mass_array[@]}
    do
        echo "run.sh: quark_mass=$quark_mass"
        array_data_list_PPwp[$i]="${output_path}/2pt_${cfg_name}/m_p_${quark_mass}/data_list_PPwp_m${quark_mass}.txt"
        array_data_list_APwp[$i]="${output_path}/2pt_${cfg_name}/m_p_${quark_mass}/data_list_APwp_m${quark_mass}.txt"
        array_data_list_PPww[$i]="${output_path}/2pt_${cfg_name}/m_p_${quark_mass}/data_list_PPww_m${quark_mass}.txt"
        array_outpath[i]="${output_path}/2pt_${cfg_name}/m_p_${quark_mass}/"
        if [ ! -e ${array_outpath[i]} ]; then
            mkdir ${array_outpath[i]}
            echo "mkdir ${array_outpath[i]}"
        fi
        # keys_PPwp[$i]="${cfg_name} p0 ds100001515 psk iog m${quark_mass_array[$i]};"
        # keys_APwp[$i]="${cfg_name} p0 ds100000715 psk iog m${quark_mass_array[$i]};"
        # keys_PPww[$i]="${cfg_name} p0 ds100001515 wsk iog m${quark_mass_array[$i]};"
        keys_PPwp[$i]="${output_link}/origin_data/ds100001515_psk_p505050_m${quark_mass_array[$i]}.pickle"
        keys_APwp[$i]="${output_link}/origin_data/ds100000715_psk_p505050_m${quark_mass_array[$i]}.pickle"
        keys_PPww[$i]="${output_link}/origin_data/ds100001515_wsk_p505050_m${quark_mass_array[$i]}.pickle"
        declare i=${i}+1
    done

    ##write python initail.xml file
    cat << EFO | tee ${output_path}/2pt_${cfg_name}/py_ini.xml
<?xml version="1.0" encoding="UTF-8"?>
    <elm>
        <cfg_name>${cfg_name}</cfg_name>
        <cfg_bfn>${cfg_bfn}</cfg_bfn>
        <particle>${particle[@]}</particle>
        <resample_type>${resample_type}</resample_type>
        <input_path>${input_path[@]}</input_path>
        <keys_PPwp>${keys_PPwp[@]}</keys_PPwp>
        <keys_APwp>${keys_APwp[@]}</keys_APwp>
        <keys_PPww>${keys_PPww[@]}</keys_PPww>
        <quark_mass>${quark_mass_array[@]}</quark_mass>
        <alttc>${alttc} ${err_alttc}</alttc>
        <RC>1 1</RC>
        <output_link>${output_link}</output_link>
        <outpath>${array_outpath[@]}</outpath>
        <size>${ns} ${ns} ${ns} ${nt}</size>
        <fit_mod>${fit_mod}</fit_mod>
        <fit_correlation>${fit_correlation}</fit_correlation>
        <fit_windows_start>${fit_windows_start}</fit_windows_start>
        <fit_windows_end>${fit_windows_end}</fit_windows_end>
        <one2E>${one2E}</one2E>
        <list_path>${list_folder}/list_${cfg_name}</list_path>
    </elm>
EFO

    echo "run.sh: excute python"
    # taskset -c 0-7 mpirun -n 8 python3 main_joint_fit.py "./${output_path}/2pt_${cfg_name}/py_ini.xml" | tee "./${output_path}/2pt_${cfg_name}/logfile_${cfg_name}"
    # taskset -c 0-9 mpirun -n 5 python3 main_joint_fit.py "./${output_path}/2pt_${cfg_name}/py_ini.xml" | tee "./${output_path}/2pt_${cfg_name}/logfile_${cfg_name}"
    # mpirun -n 10 python3 main_joint_fit.py "${output_path}/2pt_${cfg_name}/py_ini.xml" | tee "${output_path}/2pt_${cfg_name}/logfile_${cfg_name}"
    # mpirun -n 1 python3 pre_read_origin_data.py "${ini_file}"
    # mpirun -np 10 python3 main_joint_fit.py "${output_path}/2pt_${cfg_name}/py_ini.xml" | tee "${output_path}/2pt_${cfg_name}/logfile_${cfg_name}"
    taskset -c 0-9 mpirun -n 10  --oversubscribe python3 main_joint_fit.py "${output_path}/2pt_${cfg_name}/py_ini.xml" | tee "${output_path}/2pt_${cfg_name}/logfile_${cfg_name}"
    # mpirun --oversubscribe -np 5 python3 ./main_bin.py "./${output_path}/2pt_${cfg_name}/py_ini.xml" | tee "./${output_path}/2pt_${cfg_name}/logbin_file_${cfg_name}"
#    taskset -c 8-10 mpirun -n 3 python3 main_joint_fit.py "./output/2pt_${cfg_name}/py_ini.xml" | tee "./output/2pt_${cfg_name}/logfile_${cfg_name}"
    # taskset -c 10 mpirun -n 0-9 python3 main_joint_fit.py "./output/2pt_${cfg_name}/py_ini.xml"
    # python3 main_joint_fit.py "./output/2pt_${cfg_name}/py_ini.xml"
    # mpirun -n 2 python3 main_joint_fit.py "./output/2pt_${cfg_name}/py_ini.xml"
    # mpirun -n 1 python3 main_joint_fit_fixwindows.py "./output/2pt_${cfg_name}/py_ini.xml" | tee "./output/2pt_${cfg_name}/logfile_${cfg_name}"
    # echo "run.sh: python run seccessfully"
    # echo "./plot.sh"
    ./plot.sh $ens
}

main $1
