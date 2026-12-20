from mpi4py import MPI
import numpy as np        
import h5py  as h5    
import math
import matplotlib.pyplot as plt
import include.include_object as object 
import gvar as gv
import sys
import random
import pickle
from timeit import default_timer as timer
import pandas 
import gc


def main():
    t000 = timer()
    import warnings
    warnings.filterwarnings("ignore")
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    mpisize = comm.Get_size()

    func_name="main_joint_fit"


    # np.set_printoptions(threshold = 1000000)
    if(rank==0):
        cprint("py: (part1) I am reading the initial file data.")
    import  xml.dom.minidom as xmldom
    xml_path            = sys.argv[1]
    ini_file            = xmldom.parse(xml_path)
    ini_file_root       = ini_file.documentElement
    cfg_bfn             = ini_file_root.getElementsByTagName("cfg_bfn")[0].firstChild.data
    cfg_name            = ini_file_root.getElementsByTagName("cfg_name")[0].firstChild.data
    arr_input_path      = ini_file_root.getElementsByTagName("input_path")[0].firstChild.data.split()
    keys_PPwp           = ini_file_root.getElementsByTagName("keys_PPwp")[0].firstChild.data.split()
    keys_APwp           = ini_file_root.getElementsByTagName("keys_APwp")[0].firstChild.data.split()
    keys_PPww           = ini_file_root.getElementsByTagName("keys_PPww")[0].firstChild.data.split()
    quark_mass          = ini_file_root.getElementsByTagName("quark_mass")[0].firstChild.data.split(' ')
    particle            = ini_file_root.getElementsByTagName("particle")[0].firstChild.data.split()
    if rank==0:
        cprint(particle)
    arr_alttc           = ini_file_root.getElementsByTagName("alttc")[0].firstChild.data.split(' ')
    size                = ini_file_root.getElementsByTagName("size")[0].firstChild.data.split()
    fit_mod             = ini_file_root.getElementsByTagName("fit_mod")[0].firstChild.data
    if rank ==0:
        print(func_name,"--"," fit_mod:",fit_mod)
    outpath             = ini_file_root.getElementsByTagName("outpath")[0].firstChild.data.split()
    z_p,z_a             = ini_file_root.getElementsByTagName("RC")[0].firstChild.data.split()
    output_link         = ini_file_root.getElementsByTagName("output_link")[0].firstChild.data
    fit_correlation     = ini_file_root.getElementsByTagName("fit_correlation")[0].firstChild.data
    if (fit_correlation=="True"):
        fit_correlation=bool(1)
    elif (fit_correlation=="False"):
        fit_correlation=bool(0)
    fit_windows_start   = ini_file_root.getElementsByTagName("fit_windows_start")[0].firstChild.data.split()
    fit_windows_end     = ini_file_root.getElementsByTagName("fit_windows_end")[0].firstChild.data.split()
    one2E               = ini_file_root.getElementsByTagName("one2E")[0].firstChild.data.split()
    list_path           = ini_file_root.getElementsByTagName("list_path")[0].firstChild.data
    resample_type       = ini_file_root.getElementsByTagName("resample_type")[0].firstChild.data

    if (rank==0):
        print("resample_type=",resample_type)

    z_p      = gv.gvar("1.0(1.0)")
    z_a      = gv.gvar("1.0(1.0)")
    lat2Gev  = gv.gvar("1.0(1.0)")

    size     = [int(a) for a in size]
    print(list_path)
    cfg_list = [line.strip("\n") for line in open(f"{list_path}","r")]
    cfg_list = cfg_list[:]
    if (rank==0):
        print('cfg_list=',cfg_list)
        cprint(f'>>>>>>>>>>>>>>>>num_cfg={len(cfg_list)}<<<<<<<<<<<<<<<<<<<<<')
    # input_path='/root/LQCD_analysis/quark_mass_joint_fit/input/hubl_date/beta6.20_mu-0.2770_ms-0.2400_L24x72/Twopt'    
##--------------------------------------------------------------------------------------------------------------------------
##--------------------------------------------------------------------------------------------------------------------------
    if (rank==0):
        cprint("----------py: (part2) I am reading iogfile.----------")

    def readpart(keys,symmetry): 
        # two_pt = object.Correlator()
        if rank==0:
            print("read origin file:","\"",keys,"\"")
        two_pt = pickle.load(open(keys,"rb"))
        # print(two_pt.cfunc_re.shape)
        two_pt.resample_type = resample_type
        # two_pt.initial(comm, keys, cfg_list, size, input_path)
        two_pt.ave_fwd_bcwd(comm,symmetry)
        if (two_pt.resample_type == "Jackknife"):                                                               #0:symmetry; 1:anti-symmetry
            two_pt.jackknife(comm)
        elif (two_pt.resample_type == "Bootstrap"):
            random.seed(0)
            two_pt.bootstrop(comm,nb=4000)
        if rank==0:
            return two_pt
        else:
            del two_pt
            return 0
    
    # readpart(key_PPwp[0], symmetry=0) 
    input_path = arr_input_path[0]
    if (rank==0):
        tic = timer()
        print("----------py: I am reading array_2pt_PP_wp----------")
    array_2pt_PP_wp = [object.Correlator()]*len(quark_mass)
    for qm in range(len(quark_mass)):
        array_2pt_PP_wp[qm]=readpart(keys_PPwp[qm], symmetry=0)
    if (rank==0):
        toc = timer()
        cprint(f"py: reading array_2pt_PP_wp iog used time:{toc-tic}")
        pickle.dump(array_2pt_PP_wp,open(f"{output_link}/array_2pt_PP_wp.pickle","wb"))
        # file_name = "./to_zqa/C11P14L/data_m0.h5"
        # f =  h5.File(file_name,"w")
        # f["c_PP_WP"] = array_2pt_PP_wp[0].cfunc_re
    comm.Barrier()

    input_path = arr_input_path[1]
    if (rank==0):
        tic = timer()
        print("----------py: I am reading array_2pt_AP_wp----------")
    array_2pt_AP_wp = [object.Correlator()]*len(quark_mass)
    for qm in range(len(quark_mass)):
        array_2pt_AP_wp[qm] = readpart(keys_APwp[qm], symmetry=1)
    if (rank==0):
        print(array_2pt_AP_wp)
        toc = timer()
        cprint(f"py: reading array_2pt_AP_wp iog used time:{toc-tic}")
        pickle.dump(array_2pt_AP_wp,open(f"{output_link}/array_2pt_AP_wp.pickle","wb"))
        # f["c_AP_WP"] = array_2pt_AP_wp[0].cfunc_re
    if (rank==0):
        tic = timer()
    comm.Barrier()

    input_path = arr_input_path[2]
    if (rank==0):
        tic = timer()
        print("----------py: I am reading array_2pt_PP_ww----------")
    array_2pt_PP_ww = [object.Correlator()]*len(quark_mass)
    for qm in range(len(quark_mass)):
        array_2pt_PP_ww[qm] = readpart(keys_PPww[qm], symmetry=0)
    if (rank==0):
        print(array_2pt_PP_ww)
        toc = timer()
        cprint(f"py: reading array_2pt_PP_ww iog used time:{toc-tic}")
        pickle.dump(array_2pt_PP_ww,open(f"{output_link}/array_2pt_PP_ww.pickle","wb"))
        # f["c_PP_WW"] = array_2pt_PP_ww[0].cfunc_re
        # f.close()

    comm.Barrier()
    # exit()
    ##--------------------------------------------------------------------------------------------------------------------------
    #calculate effective mass 
    if (rank==0):
        print("----------py: I am calculating effective mass----------")
        t0 = timer()
    from include.quark_mass.include_meff import meff_arcch_sample_pall
    array_m_eff = [np.array(0.0)]*len(quark_mass)
    for qm in range(len(quark_mass)):
        array_m_eff[qm] = meff_arcch_sample_pall(comm, Correlator = array_2pt_PP_wp[qm])
    if (rank==0):
        tf = timer()
        cprint(f"------------effective mass use {tf-t0}---------------------",)
    comm.Barrier()
    
##--------------------------------------------------------------------------------------------------------------------------
##--------------------------------------------------------------------------------------------------------------------------
    if (rank==0):
        t0 = timer()
        cprint("py: (part2) I am doing joint fiting.")

    from include.quark_mass.include_joint_fit import joint_fit_jack_pall,joint_fit_jack_2E_pall,joint_fit_jack_fixwindows_pall,joint_fit_fixwindows_2E_pall,creat_joint_data
    for list_m in range(len(particle)):
        comm.Barrier()
        comm.Barrier()

        if rank == 0:
            PP_wp = array_2pt_PP_wp[list_m]
            PP_ww = array_2pt_PP_ww[list_m]
            AP_wp = array_2pt_AP_wp[list_m]
        else:
            PP_wp = []
            PP_ww = []
            AP_wp = []
        if (fit_mod == "Find_Windows"):        
            if (one2E[int(particle[list_m])]=="1"):
                if (rank==0):
                    cprint(f"{list_m}:quark mass=={quark_mass[list_m]}")
                output_1 =  joint_fit_jack_pall(
                                comm,
                                PP_wp, PP_ww, AP_wp,
                                int(fit_windows_start[list_m]), int(fit_windows_end[list_m]),fit_correlation,
                                z_p,z_a,
                                rq_chi2=1.0
                            )
            else:
                if (rank==0):
                    cprint(f"{list_m}:quark mass=={quark_mass[list_m]}")
                comm.Barrier()
                output_1 =  joint_fit_jack_2E_pall(
                                comm,
                                PP_wp, PP_ww, AP_wp,
                                int(fit_windows_start[list_m]), int(fit_windows_end[list_m]),
                                z_p,                            z_a,                        rq_chi2=1.0
                            )
            if list_m == 0:
                fit_result = [output_1]*len(particle)
            else:
                fit_result[list_m] = output_1

        elif(fit_mod == "Fix_Windows"):
            if (one2E[int(particle[list_m])]=="1"):
                if (rank==0):
                    cprint(f"{list_m}:quark mass=={quark_mass[list_m]}")
                comm.Barrier()
                output_1,output_2 = \
                    joint_fit_jack_fixwindows_pall(
                        comm,
                        PP_wp, PP_ww, AP_wp,
                        int(fit_windows_start[list_m]), int(fit_windows_end[list_m]), fit_correlation,
                        z_p,                            z_a                        
                    )
            else:
                if (rank==0):
                    cprint(f"{list_m}:quark mass=={quark_mass[list_m]}")
                comm.Barrier()
                output_1,output_2 = \
                    joint_fit_fixwindows_2E_pall(
                        comm,
                        PP_wp, PP_ww, AP_wp,
                        int(fit_windows_start[list_m]), int(fit_windows_end[list_m]),
                        z_p,                            z_a               
                    )
            if list_m == 0:
                fit_result = [output_1]*len(particle)
                chi_data   = [output_2]*len(particle)
            else:
                fit_result[list_m] = output_1
                chi_data[list_m]   = output_2
            del output_1,output_2
            if (rank == 0):
                pickle.dump(chi_data[list_m],open(f"{output_link}/../chipt_{cfg_name}/chiptdata_m{quark_mass[list_m]}.pickle",'wb'))
                print(f"py: save chipt data with mass {cfg_name} -->>   {output_link}/../chipt_{cfg_name}/chiptdata_m{quark_mass[list_m]}.pickle")
            gc.collect()
        if rank==0:
            if resample_type =='Jackknife':
                err_fac = (PP_wp.jack_cfunc_re.shape[0]**2/(PP_wp.jack_cfunc_re.shape[0]-1))**(1/2)
                joint_data = creat_joint_data(fit_correlation=0,
                                      r_cfunc_PP_wp=PP_wp.jack_cfunc_re,
                                      r_cfunc_AP_wp=AP_wp.jack_cfunc_re,
                                      r_cfunc_PP_ww=PP_ww.jack_cfunc_re,
                                      err_factor=err_fac)
            else:
                err_fac = (PP_wp.btstrp_cfunc_re.shape[0]/(PP_wp.btstrp_cfunc_re.shape[0]-1))**(1/2)
                joint_data = creat_joint_data(
                    fit_correlation=0,
                    r_cfunc_PP_wp=PP_wp.btstrp_cfunc_re,
                    r_cfunc_AP_wp=AP_wp.btstrp_cfunc_re,
                    r_cfunc_PP_ww=PP_ww.btstrp_cfunc_re,
                    err_factor=err_fac
                )
            pickle.dump(joint_data,open(f"{output_link}/m_p_{quark_mass[list_m]}/joint_data_m{quark_mass[list_m]}.pickle","wb"))
            print("write,joint data to",f"{output_link}/m_p_{quark_mass[list_m]}/joint_data_m{quark_mass[list_m]}.pickle")
    comm.Barrier()
##---------------------------------------------------------------------------------------------------------------------------------------------------
##---------------------------------------------------------------------------------------------------------------------------------------------------
##-- save and output our results

    if (rank==0):
        cprint(f"m_pi/GeV={[fit_result[i]['p0']['m_pi']*lat2Gev.mean for i in range(len(fit_result))]}")
        cprint(f"m_q/GeV= {[fit_result[i]['p0']['m_q']*lat2Gev.mean  for i in range(len(fit_result))]}")
        cprint(f"f_pi/GeV={[fit_result[i]['p0']['f_pi']*lat2Gev.mean for i in range(len(fit_result))]}")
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
        excel['m_pi']    = [fit_result[i]['p0']['m_pi'] for i in range(len(fit_result))]
        excel['m_q']     = [fit_result[i]['p0']['m_q']  for i in range(len(fit_result))]
        excel['f_pi']    = [fit_result[i]['p0']['f_pi'] for i in range(len(fit_result))]
        excel['m_pi(GeV)']    = [fit_result[i]['p0']['m_pi']*lat2Gev.mean for i in range(len(fit_result))]
        excel['m_q(GeV)']     = [fit_result[i]['p0']['m_q']*lat2Gev.mean  for i in range(len(fit_result))]
        excel['f_pi(GeV)']    = [fit_result[i]['p0']['f_pi']*lat2Gev.mean for i in range(len(fit_result))]
        excel['Z_wp']    = [fit_result[i]['p0']['zwp']               for i in range(len(fit_result))]
        excel['chi2']    = [fit_result[i]['chi2']                    for i in range(len(fit_result))]
        excel['fit_win'] = [
                f"{str(fit_result[i]['windows'][0]) }--{str(fit_result[i]['windows'][1])}" for i in range(len(quark_mass))
        ]

        df = pandas.DataFrame(excel)
        df.to_excel(f'{output_link}/jf_result{cfg_name}.xlsx', index=False)
        print(f"py: save these results to excel file -->>   {output_link}/jf_result{cfg_name}.xlsx")

    #? fitted function values
    from include.quark_mass.include_meff import meff_arcch_single,meff_arcch_multi
    
#save effective mass 
    func_meff = {'t_lst':[],'func_mean':[],'func_up':[],'func_down':[]}                                                         #[3*i+j] i:quark mass, j in (0,1,2,3), 0:time, 1:mean, 2:up, 3:down
    for qm in range(len(quark_mass)):
        if rank == 0:
            func_t,func_meff_ori = meff_arcch_multi(comm,fit_result[qm]['func2pt'],fit_result[qm]['functl'],1,size[3])
        else:
            func_t,func_meff_ori = meff_arcch_multi(comm,[],[],1,size[3])
        if rank ==0:
            func_meff['t_lst'].append(func_t)
            func_meff['func_mean'].append([a.mean for a in func_meff_ori*lat2Gev.mean])
            func_meff['func_up'].append([a.mean+a.sdev for a in func_meff_ori*lat2Gev.mean])
            func_meff['func_down'].append([a.mean-a.sdev for a in func_meff_ori*lat2Gev.mean])
        
    if (rank==0):
        np.save(f"{output_link}/array_m_eff_arcch_mean.npy",[ [(arr[i]*lat2Gev.mean).mean for i in range( len(arr) )] for arr in array_m_eff] )
        np.save(f"{output_link}/array_m_eff_arcch_sdev.npy",[ [(arr[i]*lat2Gev.mean).sdev for i in range( len(arr) )] for arr in array_m_eff] )
        print(f"py: save array_m_eff -->>   {output_link}/array_m_eff_arcch_mean.npy")
        print(f"py: save array_m_eff -->>   {output_link}/array_m_eff_arcch_sdev.npy")

        np.save(f"{output_link}/energy_mean.npy", [(fit_result[i]['p0']['m_pi']*lat2Gev.mean).mean for i in range(len(fit_result))] )
        np.save(f"{output_link}/energy_sdev.npy", [(fit_result[i]['p0']['m_pi']*lat2Gev.mean).sdev for i in range(len(fit_result))] )
        print(f"py: save pion mass -->>   {output_link}/energy_mean.npy")
        print(f"py: save pion mass -->>   {output_link}/energy_sdev.npy")

        np.save(f"{output_link}/outpath.npy",outpath)
        print(f"py: save outpath -->>   {output_link}/outpath.npy")

        np.save(f"{output_link}/win_start.npy",[fit_result[i]['windows'][0] for i in range(len(quark_mass))])
        np.save(f"{output_link}/win_end.npy",  [fit_result[i]['windows'][1] for i in range(len(quark_mass))])
        print(f"py: save win_start -->>   {output_link}/win_start.npy")
        print(f"py: save win_end -->>   {output_link}/win_end.npy")

        np.save(f"{output_link}/quark_mass.npy",quark_mass)
        print(f"py: save quark_mass -->>   {output_link}/quark_mass.npy")

        np.save(f"{output_link}/cfg_name.npy",cfg_name)
        print(f"py: save cfg_name -->>   {output_link}/cfg_name.npy")

        pickle.dump(func_meff,open(f"{output_link}/func_meff.npy",'wb'))
        print(f"py: save func_meff -->>   {output_link}/func_meff.npy")

    tfff = timer()

    if rank == 0:
        print("the total time be use is", tfff-t000,".")

def cprint(strs):           #print with colors
    print("\n\033[0;30;46m", strs,"\033[0m")
    #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>function<<<<<<<<<<<<<<<<<<<<<<<<

if __name__ == '__main__':
    main()


