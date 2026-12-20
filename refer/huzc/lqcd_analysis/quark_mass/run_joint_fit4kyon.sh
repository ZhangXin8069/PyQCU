#!/bin/sh
###########################################################################
#####                                read me                          #####
#####     the shell is used to give main.py the initail data file     #####   
#####                             py_ini.xml                          #####  
###########################################################################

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
readxml()
{
    local name=$1
    local xmlfile=$2
    local information=$(grep -E -o -e "<${name}>.+</${name}>" ${xmlfile}|sed "s/<${name}>//g"|sed "s/<\/${name}>//g")
    echo $information
 }

# extra_arr()
# {
#     local arr=( $1 )  
#     # echo ${arr}  
#     local num=( $2 )
#     local new_arr
#     declare -i j=0
#     for i in ${num[@]}
#     do
#         new_arr[$j]=${arr[$i]}
#         j=$j+1
#     done
#     echo ${new_arr[@]}
# }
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
                    "-0.2770 -0.2760 -0.2750"
                    "-0.2770 -0.2760 -0.2750"
                    "-0.2780 -0.2770 -0.2760"
                    "-0.2790 -0.2780 -0.2770"
                    "-0.2790 -0.2780 -0.2770"
                    "-0.2825 -0.2820 -0.2815"
                    "-0.2295 -0.2288 -0.2275"
                    "-0.2307 -0.2295 -0.2288"
                    "-0.2320 -0.2307 -0.2295"
                    "-0.2320 -0.2307 -0.2295"
                    "-0.1850 -0.1845 -0.1840"
                    
                    )

    smass_arr=(
                    "-0.2400 -0.2355 -0.2310"
                    "-0.2400 -0.2355 -0.2310"
                    "-0.2400 -0.2355 -0.2310"
                    "-0.2400 -0.2355 -0.2310"
                    "-0.2400 -0.2355 -0.2310"
                    "-0.2400 -0.2355 -0.2310"
                    "-0.2050 -0.2030 -0.2010"
                    "-0.2050 -0.2030 -0.2010"
                    "-0.2050 -0.2030 -0.2010"
                    "-0.2050 -0.2030 -0.2010"
                    "-0.1700 -0.1694 -0.1687"
                    
                    )


    fit_windows_start_arr=(
                        " 18 13 13 13 13 13 13 13 13"                           #0
                        " 11 11 11 11 11 11 11 11 11"                           #1
                        "  8  8  8  8  8  8  8  8  8"                                            #2
                        " 10 10 10 10 10 10 10 10 10"                                            #3
                        " 25 25 25 25 25 25 25 25 25"                                            #4
                        " 15 15 15 15 15 15 15 15 15"                                            #5
                        " 18 18 18 18 18 18 18 18 18"                                            #6
                        " 14 14 14 14 14 14 14 14 14"                                            #7
                        " 12 12 12 12 12 12 12 12 12"                                            #8
                        " 14 14 14 14 14 14 14 14 14"                                            #9
                        " 25 25 25 25 25 25 25 25 25 "                                            #10
                        )
    
    fit_windows_end_arr=(
                        " 28 24 24 24 24 24 24 24 24"                           #0
                        " 30 30 30 30 30 30 30 30 30"                           #1
                        " 22 22 22 22 22 22 22 22 22"                                            #2
                        " 29 29 29 29 29 29 29 29 29"                                            #3
                        " 35 35 35 35 35 35 35 35 35"                                            #4
                        " 30 30 30 30 30 30 30 30 30"                                            #5
                        " 30 30 30 30 30 30 30 30 30"                           #6
                        " 26 26 26 26 26 26 26 26 26"                                            #7
                        " 28 28 28 29 29 29 29 29 29"                           #8
                        " 25 25 25 25 25 25 25 25 25"                           #9
                        " 51 51 51 51 51 51 51 51 51"                                            #10
                        )

# '12--28', '12--28', '12--28', '12--29', '12--29', '12--29', '12--29', '12--29', '12--29'


    Z_V=( "0.79814(23)" "0.79814(23)"  "0.79810(13)"   "0.79957(13)"   "0.79954(5)"   "0.79957(6)"   "0.83548(12) " " 0.83511(4)"   " 0.83579(9) " " 0.83567(5) "  "0.86855(4) " )
    Z_S=( "0.889(25)" "0.889(25)  "  "0.900(13)  "   "0.900(14)  "   "0.892(19) "   "0.894(23) "   "0.879(13)   " " 0.871(15) "   "0.8740(90)  " " 0.867(13)  "  "0.8203(64) " ) 
    Z_P=( "0.726(24)" "0.726(24)  "  "0.723(13)  "   "0.721(11)  "   "0.722(13) "   "0.724(17) "   "0.7200(86)  " " 0.717(11) "   "0.717(12)   " " 0.720(12)  "  "0.6968(74) " )
    Z_T=( "0.8587(30)" "0.8587(30) "  "0.8588(24) "   "0.8604(25) "   "0.8603(25)"   "0.8597(27)"   "0.9151(27)  " " 0.9140(27)"   "0.9159(34)  " " 0.9183(30) "  "0.9720(29) " )
    Z_A=( "0.8362(30)" "0.8362(30) "  "0.8351(23) "   "0.83838(98)"   "0.8387(16)"   "0.8373(14)"   "0.8732(12)  " " 0.8717(12)"   "0.8715(10)  " " 0.8735(16) "  "0.89825(34)" ) 


    alttc_arr=( 0.10541 0.10541 0.10541 0.10541 0.10541 0.10541 0.07690 0.07690 0.07690 0.07690 0.05113 )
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

    ini_file="./ini_sh_kyon.xml"
    echo $(date) >> log_ini
    cat ${ini_file} >> log_ini
    printf "\n\n\n" >> log_ini

    No_ensemble=$(readxml No_ensemble ${ini_file})
    echo "run.sh: No_ensemble=${No_ensemble}."
    particle=( $(readxml particle ${ini_file}) )
    echo "particle ${particle[@]}"
    input_path=$(readxml input_path ${ini_file})
    echo "run.sh: input_path=${input_path}."
    resample_type=$(readxml resample_type ${ini_file})
    fit_correlation=$(readxml fit_correlation ${ini_file})
    list_folder=$(readxml list_folder ${ini_file})
    # print_date_list=$(readxml print_date_list ${ini_file})
    # echo "run.sh: print_date_list=${print_date_list}."
    fit_mod=$(readxml fit_mod ${ini_file})
    if [ ${fit_mod} == "Find_Windows" ];then
        fit_windows_start=$(readxml fit_windows_start ${ini_file})
        fit_windows_end=$(readxml fit_windows_end ${ini_file})
    else
        fit_windows_start=$(extra_arr "${fit_windows_start_arr[${No_ensemble}]}" "$(echo ${particle[@]})")
        fit_windows_end=$(extra_arr "${fit_windows_end_arr[${No_ensemble}]}" "$(echo ${particle[@]})")
    fi
    printf "${fit_windows_start_arr[${No_ensemble}]}\n"
    printf "run.sh: fit_windows_start: $fit_windows_start \n"
    printf "run.sh: fit_windows_end: $fit_windows_end \n"
    one2E=$(readxml one2E ${ini_file})

    cfg_bfn="${cfg_bfn_arr[${No_ensemble}]}"
    lquark_mass_array=( ${lmass_arr[${No_ensemble}]} )
    squark_mass_array=( ${smass_arr[${No_ensemble}]} )
    # echo "huzhch ${squark_mass_array}"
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


    if [ ! -e "./output/kyon_${cfg_name}/" ]; then
        mkdir "./output/kyon_${cfg_name}/"
    fi
    if [ ! -e "./output/chipt4kyon_${cfg_name}/" ]; then
        mkdir "./output/chipt4kyon_${cfg_name}/"
    fi

    quark_mass_order=(
        "00" "01" "02" 
        "10" "11" "12" 
        "20" "21" "22" 
    )

    echo ${quark_mass_order[@]}

    quark_mass_array=( $(extra_arr "$(echo ${quark_mass_order[@]})" "$(echo ${particle[@]})") )
    echo "huzhch ${quark_mass_array[@]}"


    # declare -i i=0
    # for lquark_mass in ${lmass_arr[${No_ensemble}]}
    # do
    # for squark_mass in ${smass_arr[${No_ensemble}]}
    # do
    # for ((i=0;i<3;i++));do
    # for ((j=0;j<3;j++));do
        # echo "run.sh: quark_mass=$quark_mass"
        # array_data_list_PPwp[$i]="./output/kyon_${cfg_name}/ml${lquark_mass_array[$i]}_ms${squark_mass[$i]}/data_list_PPwp_ml${lquark_mass_array[$i]}_ms${squark_mass[$i]}.txt"
        # array_data_list_APwp[$i]="./output/kyon_${cfg_name}/ml${lquark_mass_array[$i]}_ms${squark_mass[$i]}/data_list_APwp_ml${lquark_mass_array[$i]}_ms${squark_mass[$i]}.txt"
        # array_data_list_PPww[$i]="./output/kyon_${cfg_name}/ml${lquark_mass_array[$i]}_ms${squark_mass[$i]}/data_list_PPww_ml${lquark_mass_array[$i]}_ms${squark_mass[$i]}.txt"
    #     array_outpath[$i]="./output/kyon_${cfg_name}/ml${lquark_mass_array[$i]}_ms${squark_mass_array[$i]}/"
    #     if [ ! -e ${array_outpath[$i]} ]; then
    #         mkdir ${array_outpath[$i]}
    #         echo "mkdir ${array_outpath[$i]}"
    #     fi
        
    #     if [ "${print_date_list}" = "1" ];then
    #         for list in $(cat ./list_folder/list_${cfg_name});
    #         do
    #             # Twopt_beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg36100_p0_ds_t36_m-0.2770_psk.iog
    #                 # filename="${input_path}Twopt_${cfg_name}_cfg${list}_p0_ds_t${t}_m${quark_mass}_psk.iog"
    #             tpc_path="Twopt_${cfg_name}_cfg${list}_p0_ds100001515_t*_m${quark_mass}_psk.iog"
    #             str=$(find ${input_path} -name "${tpc_path}")
    #             # echo $str
    #             if [ ! -z "${str}" ]; then
    #                 for tpc in $(find ${input_path} -name "${tpc_path}")
    #                 do
    #                     t=$(mid_words "_t" "_m" ${tpc})
    #                     echo "${tpc}    ${t}" >> ${array_data_list_PPwp[i]}
    #                 done
    #             else
    #                 echo "run:sh: error! ${tpc_path} does not exsit, stop!"
    #                 exit
    #             fi

    #             tpc_path="Twopt_${cfg_name}_cfg${list}_p0_ds100000715_t*_m${quark_mass}_psk.iog"
    #             str=$(find ${input_path} -name "${tpc_path}")
    #             # echo $str
    #             if [ ! -z "${str}" ]; then
    #                 for tpc in $(find ${input_path} -name "${tpc_path}")
    #                 do
    #                     t=$(mid_words "_t" "_m" ${tpc})
    #                     echo "${tpc}    ${t}" >> ${array_data_list_APwp[i]}
    #                 done
    #             else
    #                 echo "run:sh: error! ${tpc_path} does not exsit, stop!"
    #                 exit
    #             fi

    #             tpc_path="Twopt_${cfg_name}_cfg${list}_p0_ds100001515_t*_m${quark_mass}_wsk.iog"
    #             str=$(find ${input_path} -name "${tpc_path}")
    #             # echo $str
    #             if [ ! -z "${str}" ]; then
    #                 for tpc in $(find ${input_path} -name "${tpc_path}")
    #                 do
    #                     t=$(mid_words "_t" "_m" ${tpc})
    #                     echo "${tpc}    ${t}" >> ${array_data_list_PPww[i]}
    #                 done
    #             else
    #                 echo "run:sh: error! ${tpc_path} does not exsit, stop!"
    #                 exit
    #             fi
    #         done
    #     fi
    # done
    # done


    echo "run.sh: outpath=\"${outpath}\""
    if [ ! -e ${outpath} ]; then
        mkdir ${outpath}
        echo "mkdir ${outpath}"
    fi

    input_path=( "${input_path}/${cfg_name}/ds100001515_psk/" "${input_path}/${cfg_name}/ds100000715_psk/" "${input_path}/${cfg_name}/ds100001515_wsk/" )
    output_link="./output/Kaon_${cfg_name}/"
    # declare -i idix=0
    # for ((i=0;i<3;i++));do
    # for ((j=0;j<3;j++));do
    #     array_outpath[${idix}]="${output_link}/ml${lquark_mass_array[$i]}_ms${squark_mass_array[$j]}/"
    #     if [ ! -e ${array_outpath[${idix}]} ]; then
    #         mkdir ${array_outpath[${idix}]}
    #         echo "mkdir ${array_outpath[$i]}"
    #     fi
    #     keys_PPwp[$idix]="${cfg_name} kyon p0 ds100001515 psk iog ml${lquark_mass_array[$i]}_ms${squark_mass_array[$j]};"
    #     keys_APwp[$idix]="${cfg_name} kyon p0 ds100000715 psk iog ml${lquark_mass_array[$i]}_ms${squark_mass_array[$j]};"
    #     keys_PPww[$idix]="${cfg_name} kyon p0 ds100001515 wsk iog ml${lquark_mass_array[$i]}_ms${squark_mass_array[$j]};"
    #     quark_mass[$idix]="-1${i}${j}"
    #     declare -i idix=${idix}+1
    # done    
    # done


    declare -i i=0
    # for quark_mass in ${quark_mass_array[@]}
    # do
    # for ((l=0;l<3;l++));do      
    # for ((s=0;s<3;s++));do
    for quark_mass in ${quark_mass_array[@]}
    do
        # echo "run.sh: quark_mass=$quark_mass"
        # array_data_list_PPwp[$i]="./${output_path}/2pt_${cfg_name}/m_p_${quark_mass}/data_list_PPwp_m${quark_mass}.txt"
        # array_data_list_APwp[$i]="./${output_path}/2pt_${cfg_name}/m_p_${quark_mass}/data_list_APwp_m${quark_mass}.txt"
        # array_data_list_PPww[$i]="./${output_path}/2pt_${cfg_name}/m_p_${quark_mass}/data_list_PPww_m${quark_mass}.txt"
        array_outpath[$i]="./${output_link}/m_p_${quark_mass}/"
        if [ ! -e ${array_outpath[$i]} ]; then
            mkdir ${array_outpath[$i]}
            echo "mkdir ${array_outpath[$i]}"
        fi
        # quark_mass_array[$i]="$l$s"
        keys_PPwp[$i]="./${output_link}/origin_data/ds100001515_psk_p505050_m${quark_mass}.pickle"
        keys_APwp[$i]="./${output_link}/origin_data/ds100000715_psk_p505050_m${quark_mass}.pickle"
        keys_PPww[$i]="./${output_link}/origin_data/ds100001515_wsk_p505050_m${quark_mass}.pickle"
        i=$(($i+1))
    done
        # declare i=${i}+1
    # done
    # done


    ##write python initail.xml file
    cat << EFO | tee "./${output_link}/py_ini.xml"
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
        <list_path>./${list_folder}/list_${cfg_name}</list_path>
    </elm>
EFO

    echo "run.sh: excute python"
    taskset -c 0-9 mpirun -n 10 python3 main_joint_fit.py "./${output_link}/py_ini.xml" | tee "./output/kyon_${cfg_name}/logfile_${cfg_name}"
    # ./plot_kyon.sh
    # python3 main_joint_fit.py "./output/kyon_${cfg_name}/py_ini.xml"
    echo "run.sh: python run seccessfully"
}

main