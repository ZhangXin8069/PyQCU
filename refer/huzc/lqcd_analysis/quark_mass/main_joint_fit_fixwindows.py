def main():
    from mpi4py import MPI
    import numpy as np                         
    import math
    import matplotlib.pyplot as plt
    import include.include_object as object 
    import gvar as gv
    import sys
    import random
    import pickle
    from timeit import default_timer as timer
    import pandas
    from include.include_MPI_tool import MPI_task_distribution
    import  xml.dom.minidom as xmldom
    import warnings

    warnings.filterwarnings("ignore")
    #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>function<<<<<<<<<<<<<<<<<<<<<<<<
    comm = MPI.COMM_WORLD
    # global rank,mpisize
    rank = comm.Get_rank()
    mpisize = comm.Get_size()


    # np.set_printoptions(threshold = 1000000)

    if(rank==0):
        cprint("py: (part1) I am reading the initial file data.")
    xml_path            = sys.argv[1]
    ini_file            = xmldom.parse(xml_path)
    ini_file_root       = ini_file.documentElement
    cfg_bfn             = ini_file_root.getElementsByTagName("cfg_bfn")[0].firstChild.data
    cfg_name            = ini_file_root.getElementsByTagName("cfg_name")[0].firstChild.data
    arr_input_path      = ini_file_root.getElementsByTagName("input_path")[0].firstChild.data.split()
    keys_PPwp           = ini_file_root.getElementsByTagName("keys_PPwp")[0].firstChild.data
    keys_APwp           = ini_file_root.getElementsByTagName("keys_APwp")[0].firstChild.data
    keys_PPww           = ini_file_root.getElementsByTagName("keys_PPww")[0].firstChild.data
    quark_mass          = ini_file_root.getElementsByTagName("quark_mass")[0].firstChild.data.split(' ')
    quark_mass = quark_mass[:3]
    arr_alttc           = ini_file_root.getElementsByTagName("alttc")[0].firstChild.data.split(' ')
    size                = ini_file_root.getElementsByTagName("size")[0].firstChild.data.split()
    outpath             = ini_file_root.getElementsByTagName("outpath")[0].firstChild.data.split()
    z_p,z_a             = ini_file_root.getElementsByTagName("RC")[0].firstChild.data.split()
    fit_correlation     = ini_file_root.getElementsByTagName("fit_correlation")[0].firstChild.data
    if (fit_correlation=="True"):
        fit_correlation=bool(1)
    elif (fit_correlation=="False"):
        fit_correlation=bool(0)
    # print(fit_correlation)
    fit_windows_start   = ini_file_root.getElementsByTagName("fit_windows_start")[0].firstChild.data.split()
    fit_windows_end     = ini_file_root.getElementsByTagName("fit_windows_end")[0].firstChild.data.split()
    resample_type       = ini_file_root.getElementsByTagName("resample_type")[0].firstChild.data

    nB = 4000
    if (rank==0):
        print("resample_type=",resample_type)
        if resample_type=="Bootsrap":
            print("Bootsrap resample statistics is nB")

    # print(fit_windows_start)
    # print(fit_windows_end)
    # if (fit_windows_start =='auto'):
    #     fit_windows_start=[]
    #     for i in np.array(range(len(quark_mass))):
    #         fit_windows_start.append(5)
    # else:
    #     fit_windows_start = fit_windows_start.split()

    # fit_windows_start   = ini_file_root.getElementsByTagName("fit_windows_start")[0].firstChild.data
    # if (fit_windows_start =='auto'):
    #     fit_windows_start=[]
    #     for i in np.array(range(len(quark_mass))):
    #         fit_windows_start.append(5)
    # else:
    #     fit_windows_start = fit_windows_start.split()

    # fit_windows_start = []
    # fit_windows_end   = []
    # for i in np.array(range(len(quark_mass))):
    #     fit_windows_start.append(5)
    #     fit_windows_end.append(int(size[3])//2)
    z_p      = gv.gvar(z_p)
    z_a      = gv.gvar(z_a)
    fm2GeV   = 0.197
    alttc    = gv.gvar(arr_alttc[0],arr_alttc[1])
    lat2Gev  = fm2GeV/alttc
    size     = [int(a) for a in size]
    cfg_list = [line.strip("\n") for line in open(f"list_folder/list_{cfg_name}","r")]

    cfg_list = cfg_list[:] 
    if (rank==0):
        j=0
        print("{:^100}".format("Cfg List"))
        for i in range(len(cfg_list)): 
            print("{:^10}".format(cfg_list[i]),end="")
            j=j+1
            if (j ==10):
                print("\n",end="")
                j=0

        cprint(f'>>>>>>>>>>>>>>>>num_cfg={len(cfg_list)}<<<<<<<<<<<<<<<<<<<<<')
    # input_path='/root/LQCD_analysis/quark_mass_joint_fit/input/hubl_date/beta6.20_mu-0.2770_ms-0.2400_L24x72/Twopt'

    #part2 reading 2pt function
    if (rank==0):
        cprint("----------py: (part2) I am reading iogfile.----------")
    key_PPwp =[]
    key_APwp =[]
    key_PPww =[]
    for m in range(len(quark_mass)):
        # words like "beta6.20_mu-0.2770_ms-0.2400_L24x72 cfg29750 p0 ds100001515 m-0.2750 psk iog"
        key_PPwp.append(f'{keys_PPwp} m{quark_mass[m]}')
        key_APwp.append(f'{keys_APwp} m{quark_mass[m]}')
        key_PPww.append(f'{keys_PPww} m{quark_mass[m]}')

    def readpart(keys,symmetry): 
        two_pt = object.Correlator()
        two_pt.resample_type = resample_type
        two_pt.initial(comm, keys, cfg_list, size, input_path)
        two_pt.ave_fwd_bcwd(comm,symmetry)
        if (two_pt.resample_type == "Jackknife"):                                                               #0:symmetry; 1:anti-symmetry
            two_pt.jackknife(comm)
        elif (two_pt.resample_type == "Bootstrap"):
            random.seed(0)
            two_pt.bootstrop(comm,nB)
        if rank==0:
            return two_pt
        else:
            return 0

    
    
    # readpart(key_PPwp[0], symmetry=0) 
    input_path = arr_input_path[0]
    if (rank==0):
        tic = timer()
        print("----------py: I am reading array_2pt_PP_wp----------")
        # np.save(f"./output/2pt_{cfg_name}/outpath.npy",outpath)
    array_2pt_PP_wp = []

    for qm in range(len(quark_mass)):
        array_2pt_PP_wp.append(readpart(key_PPwp[qm], symmetry=0))
    if (rank==0):
        toc = timer()
        cprint(f"py: reading array_2pt_PP_wp iog used time:{toc-tic}")

    input_path = arr_input_path[1]
    if (rank==0):
        tic = timer()
        print("----------py: I am reading array_2pt_AP_wp----------")
        # np.save(f"./output/2pt_{cfg_name}/outpath.npy",outpath)
    array_2pt_AP_wp = []
    for qm in range(len(quark_mass)):
        array_2pt_AP_wp.append(readpart(key_APwp[qm], symmetry=1))
    if (rank==0):
        toc = timer()
        cprint(f"py: reading array_2pt_AP_wp iog used time:{toc-tic}")
    if (rank==0):
        tic = timer()
        # np.save(f"./output/2pt_{cfg_name}/outpath.npy",outpath)

    input_path = arr_input_path[2]
    if (rank==0):
        tic = timer()
        print("----------py: I am reading array_2pt_PP_ww----------")
        # np.save(f"./output/2pt_{cfg_name}/outpath.npy",outpath)
    array_2pt_PP_ww = []

    for qm in range(len(quark_mass)):
        array_2pt_PP_ww.append(readpart(key_PPww[qm], symmetry=0))
    if (rank==0):
        toc = timer()
        cprint(f"py: reading array_2pt_PP_ww iog used time:{toc-tic}")

    # if (rank==0):
    #     tic = timer()
    #     print("----------py: I am reading array_2pt_PP_wp----------")
    #     # np.save(f"./output/2pt_{cfg_name}/outpath.npy",outpath)
    #     array_2pt_PP_wp.extend( readpart(key_PPwp[int(t)], symmetry=0) for t in loc_task[0] )
    #     for process in range(1, mpisize):
    #         if (loc_task[process] != 'none'):
    #             array_2pt_PP_wp = array_2pt_PP_wp + comm.recv(source=process, tag=0)
    #     toc = timer()
    #     cprint(f"py: reading iog used time:{toc-tic}")
    # elif (loc_task[rank] != 'none'):
    #     array_2pt_PP_wp.extend(readpart(key_PPwp[t], symmetry=0) for t in loc_task[rank])
    #     comm.send( array_2pt_PP_wp, dest=0, tag=0 )
    # array_2pt_PP_wp = comm.bcast(array_2pt_PP_wp,root =0)

    # array_2pt_AP_wp=[]
    # input_path = arr_input_path[1]
    # if (rank==0):
    #     tic = timer()
    #     print("----------py: I am reading array_2pt_AP_wp----------")
    #     array_2pt_AP_wp.extend(readpart(key_APwp[t], symmetry=1) for t in loc_task[rank])
    #     for process in range(1, mpisize):
    #         if (loc_task[process] != 'none'):
    #             array_2pt_AP_wp = array_2pt_AP_wp + comm.recv(source=process, tag=0) 
    #     toc = timer()
    #     cprint(f"py: reading iog used time:{toc-tic}")
    # elif (loc_task[rank] != 'none'):
    #     array_2pt_AP_wp.extend(readpart(key_APwp[t], symmetry=1) for t in loc_task[rank])
    #     comm.send( array_2pt_AP_wp, dest=0, tag=0 )
    # array_2pt_AP_wp = comm.bcast(array_2pt_AP_wp,root =0)

    # array_2pt_PP_ww = []
    # input_path = arr_input_path[2]
    # if (rank==0):
    #     tic = timer()
    #     print("----------py: I am reading array_2pt_PP_ww----------")
    #     array_2pt_PP_ww.extend(readpart(key_PPww[t], symmetry=0) for t in loc_task[rank])
    #     for process in range(1, mpisize):
    #         if (loc_task[process] != 'none'):
    #             array_2pt_PP_ww = array_2pt_PP_ww + comm.recv(source=process, tag=0) 
    #     toc = timer()
    #     cprint(f"py: reading iog used time:{toc-tic}")
    # elif (loc_task[rank] != 'none'):
    #     array_2pt_PP_ww.extend(readpart(key_PPww[t], symmetry=0) for t in loc_task[rank])
    #     comm.send( array_2pt_PP_ww, dest=0, tag=0 )
    # array_2pt_PP_ww = comm.bcast(array_2pt_PP_ww,root =0)
    ##end read data

    #calculate effective mass 
    if (rank==0):
        print("----------py: I am calculating effective mass----------")
        t0 = timer()
    from include_meff import meff_arcch_sample_pall
    array_m_eff=[]
    for qm in range(len(quark_mass)):
        array_m_eff.append(meff_arcch_sample_pall(comm, Correlator=array_2pt_PP_wp[qm])        )
    if (rank==0):
        tf = timer()
        cprint(f"------------effective mass use {tf-t0}---------------------",)

    if (rank==0):
        t0 = timer()
        cprint("py: (part2) I am doing joint fiting.")
        fitresult=[]
        win_start=[]
        win_end  =[]



    ##fit the data
    from include_joint_fit import joint_fit,joint_fit_2E,joint_fit_jack_pall,joint_fit_jack_2E_pall,joint_fit_jack_fixwindows_pall
    from func.fit2pt_jack  import min_chi2_win,min_chi2_win_2E,min_chi2_win_pall,min_chi2_win_2E_pall
    # for list_m in range(len(quark_mass)):
    fit_result = []
    chi_data   = []
    for list_m in range(len(quark_mass)):
        ##find the windows
        
        if (float(quark_mass[list_m])<0):
            if (rank==0):
                cprint(f"{list_m}:quark mass=={quark_mass[list_m]}")
            # fit_result.append(
            #     joint_fit_jack_fixwindows_pall(
            #         comm,
            #         array_2pt_PP_wp[list_m], array_2pt_PP_ww[list_m], array_2pt_AP_wp[list_m],
            #         int(fit_windows_start[list_m]), int(fit_windows_end[list_m]),fit_correlation,
            #         z_p,z_a
            #                                             )
            #                     )
            output_1,output_2 = \
                joint_fit_jack_fixwindows_pall(
                    comm,
                    array_2pt_PP_wp[list_m],        array_2pt_PP_ww[list_m],    array_2pt_AP_wp[list_m], 
                    int(fit_windows_start[list_m]), int(fit_windows_end[list_m]), fit_correlation,
                    z_p,                            z_a                        
                                                )
            fit_result.append(output_1)
            chi_data.append(output_2)
            del output_1,output_2

        else:
            if (rank==0):
                cprint(f"{list_m}:quark mass=={quark_mass[list_m]}")
            output_1,output_2 = \
                joint_fit_jack_2E_pall(
                    comm,
                    array_2pt_PP_wp[list_m],        array_2pt_PP_ww[list_m],    array_2pt_AP_wp[list_m], 
                    int(fit_windows_start[list_m]), int(fit_windows_end[list_m]),
                    z_p,                            z_a,                        
                                        )
            fit_result.append(output_1)
            chi_data.append(output_2)

            
    # print(chi_data[0].m_quark.shape)
    # print(chi_data[0].m_quark.shape)
    # print(chi_data[0].m_quark.shape)
    # length = np.array(range(int(fit_windows_start[0]),int(fit_windows_end[0])-8)).shape[0]
    # fit_result = []


    # for list_m in range(len(quark_mass)):
    #     for t0 in np.array(range(int(fit_windows_start[list_m]),int(fit_windows_end[list_m])-8)):
    #         for tf in np.array(range(t0+8,int(fit_windows_end[list_m]))):
    #             fit_result.append( joint_fit_jack_fixwindows_pall_withZ(
    #                                 comm,array_2pt_PP_wp[list_m], array_2pt_PP_ww[list_m], array_2pt_AP_wp[list_m],
    #                                 t0, tf,
    #                                 z_p,z_a
    #                                             ))
                # fit_result[-1]['fit_ave'] = 0
    # if (rank==0):
    #     print("print(fit_result)")
    #     for i in range(len(fit_result)):
    #         print(fit_result[i])
    #     pickle.dump(fit_result,open("./win_pi/fitresult.pickle",'wb'))
    #     # f=open("./win_pi/ens3.txt",'wb')
    #     # print(fit_result,file=f)
    #     # f.close
    #     tf = timer()
    #     for i in range(len(quark_mass)):
    #         print(fit_result[i])
    #         print(fit_result[i]['fit_ave'].format(True))
    #     cprint(f"----------fit time {tf-t0}---------------")

    #     fitresult=[]
    #     win_start=[]
    #     win_end  =[]
    #     for list_m in range(len(quark_mass)):
    #         if (float(quark_mass[list_m])<0):
    #             print(f'\n\npy:q_mass={quark_mass[list_m]}')
    #             [start,end] = min_chi2_win(array_2pt_PP_wp[list_m], int(fit_windows_start[list_m]), int(fit_windows_end[list_m]))
    #             win_start.append(start)
    #             win_end.append(end)
    #             fitresult.append(
    #                 joint_fit(array_2pt_PP_wp[list_m], array_2pt_PP_ww[list_m], array_2pt_AP_wp[list_m], int(start), int(end),z_p,z_a))
    #         else:
    #             print(">>>>>>>>>>>>>py:quark_mass>0,fit two states situation<<<<<<<<<<<<<<<")
    #             [start,end,c0,E0,c1,E1] =\
    #                 min_chi2_win_2E(array_2pt_PP_wp[list_m], int(fit_windows_start[list_m]), int(fit_windows_end[list_m]))
    #             [a1,b2,c3] =\
    #                 joint_fit_2E( array_2pt_PP_wp[list_m], array_2pt_PP_ww[list_m], array_2pt_AP_wp[list_m],
    #                              int(start), int(end),int(fit_windows_start[list_m]), int(fit_windows_end[list_m]),
    #                              c0,E0,c1,E1,
    #                              z_p,z_a)
    #             fitresult.append(a1)
    #             win_start.append(b2)
    #             win_end.append(c3)

    if (rank==0):
        cprint(f"m_pi={[fit_result[i]['p0']['m_pi']*lat2Gev.mean for i in range(len(fit_result))]}")
        cprint(f"m_q= {[fit_result[i]['p0']['m_q']*lat2Gev.mean  for i in range(len(fit_result))]}")
        cprint(f"f_pi={[fit_result[i]['p0']['f_pi']*lat2Gev.mean for i in range(len(fit_result))]}")
        cprint(f"Z_wp={[fit_result[i]['p0']['zwp']          for i in range(len(fit_result))]}")
        cprint(f"chi2={[fit_result[i]['chi2']               for i in range(len(fit_result))]}")
        print(
            "fit_win=",
            [
                f"{str(fit_result[i]['windows'][0]) }--{str(fit_result[i]['windows'][1])}" for i in range(len(quark_mass))
            ]
        )

    #>>>>>>>>>>>>>>>>>>>>>>>>>print date to excel<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
        excel={}
        excel['m_pi']    = [fit_result[i]['p0']['m_pi']*lat2Gev.mean for i in range(len(fit_result))]
        excel['m_q']     = [fit_result[i]['p0']['m_q']*lat2Gev.mean  for i in range(len(fit_result))]
        excel['f_pi']    = [fit_result[i]['p0']['f_pi']*lat2Gev.mean for i in range(len(fit_result))]
        excel['Z_wp']    = [fit_result[i]['p0']['zwp']               for i in range(len(fit_result))]
        excel['chi2']    = [fit_result[i]['chi2']                    for i in range(len(fit_result))]
        excel['fit_win'] = [
                f"{str(fit_result[i]['windows'][0]) }--{str(fit_result[i]['windows'][1])}" for i in range(len(quark_mass))
            ]

        df = pandas.DataFrame(excel)
        df.to_excel(f'./output/2pt_{cfg_name}/jf_result{cfg_name}.xlsx', index=False)
        print(f"py: save these results to excel file -->>   ./output/2pt_{cfg_name}/jf_result{cfg_name}.xlsx")





    #? fitted function values
    from include_meff import meff_arcch_single
    if (rank==0):
        t_lst = np.linspace(start=0,stop=(size[3]-1),num=(10*size[3]))
        func_meff = {'t_lst':[],'func_mean':[],'func_up':[],'func_down':[]}                                    #[3*i+j] i:quark mass, j in (0,1,2,3), 0:time, 1:mean, 2:up, 3:down
        for qm in range(len(quark_mass)):
            c2pt_fit_fcn_gvar = fit_result[qm]['fit_ave'].fcn( {'c2pt':t_lst}, fit_result[qm]['p0'] )['joint']             ##fit function results

            func_mean = meff_arcch_single( t_lst, np.array([i.mean for i in c2pt_fit_fcn_gvar]) )
            func_up   = meff_arcch_single( t_lst, np.array([i.mean+i.sdev for i in c2pt_fit_fcn_gvar]) )
            func_down = meff_arcch_single( t_lst, np.array([i.mean-i.sdev for i in c2pt_fit_fcn_gvar]) )

            func_meff['t_lst'].extend([t_lst])
            func_meff['func_mean'].extend(func_mean*lat2Gev.mean)
            func_meff['func_up'].extend(func_up*lat2Gev.mean)
            func_meff['func_down'].extend(func_down*lat2Gev.mean)


    if (rank==0):
        np.save(f"./output/2pt_{cfg_name}/array_m_eff_arcch_mean.npy",[ [(arr[i]*lat2Gev.mean).mean for i in range( len(arr) )] for arr in array_m_eff] )
        np.save(f"./output/2pt_{cfg_name}/array_m_eff_arcch_sdev.npy",[ [(arr[i]*lat2Gev.mean).sdev for i in range( len(arr) )] for arr in array_m_eff] )
        print(f"py: save array_m_eff -->>   ./output/2pt_{cfg_name}/array_m_eff_arcch_mean.npy")
        print(f"py: save array_m_eff -->>   ./output/2pt_{cfg_name}/array_m_eff_arcch_sdev.npy")

        np.save(f"./output/2pt_{cfg_name}/energy_mean.npy", [(fit_result[i]['p0']['m_pi']*lat2Gev.mean).mean for i in range(len(fit_result))] )
        np.save(f"./output/2pt_{cfg_name}/energy_sdev.npy", [(fit_result[i]['p0']['m_pi']*lat2Gev.mean).sdev for i in range(len(fit_result))] )
        print(f"py: save pion mass -->>   ./output/2pt_{cfg_name}/energy_mean.npy")
        print(f"py: save pion mass -->>   ./output/2pt_{cfg_name}/energy_sdev.npy")

        np.save(f"./output/2pt_{cfg_name}/outpath.npy",outpath)
        print(f"py: save outpath -->>   ./output/2pt_{cfg_name}/outpath.npy")

        np.save(f"./output/2pt_{cfg_name}/win_start.npy",[fit_result[i]['windows'][0] for i in range(len(quark_mass))])
        np.save(f"./output/2pt_{cfg_name}/win_end.npy",  [fit_result[i]['windows'][1] for i in range(len(quark_mass))])
        print(f"py: save win_start -->>   ./output/2pt_{cfg_name}/win_start.npy")
        print(f"py: save win_end -->>   ./output/2pt_{cfg_name}/win_end.npy")

        np.save(f"./output/2pt_{cfg_name}/quark_mass.npy",quark_mass)
        print(f"py: save quark_mass -->>   ./output/2pt_{cfg_name}/quark_mass.npy")

        np.save(f"./output/2pt_{cfg_name}/cfg_name.npy",cfg_name)
        print(f"py: save cfg_name -->>   ./output/2pt_{cfg_name}/cfg_name.npy")

        pickle.dump(func_meff,open(f"./output/2pt_{cfg_name}/func_meff.npy",'wb'))
        print(f"py: save func_meff -->>   ./output/2pt_{cfg_name}/func_meff.npy")



#save the chipt data
    if (rank == 0):
        for i in range(len(quark_mass)):
            pickle.dump(chi_data[i],open(f"./output/chipt_{cfg_name}/chiptdata_m{quark_mass[i]}.pickle",'wb'))
            print(f"py: save chipt data with mass {cfg_name} -->>   ./output/chipt_{cfg_name}/chiptdata_m{quark_mass[i]}.pickle")


def cprint(strs):           #print with colors
    print("\n\033[0;30;46m", strs,"\033[0m")
    #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>function<<<<<<<<<<<<<<<<<<<<<<<<




if __name__ == '__main__':
    main()
