from mpi4py import MPI
import numpy as np,numpy                         
import math
import matplotlib.pyplot as plt
plt.switch_backend('Agg')
import include.include_object as objt
import gvar as gv, gvar
import sys
import random
import pickle
from timeit import default_timer as timer
import pandas
import warnings
import include.include_xmlread as xmlread
import os
import include.MPI.include_MPI_tool as mpi_tool
import include.include_general as general

def main():
    
    warnings.filterwarnings("ignore")
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)

    if root:
        t_start = timer()
    xml_path = sys.argv[1]
    xml_info = xmlread.Xmltable()
    xml_info.ini_path(xml_path)
    if root:
        print("xml table --------------------------------------")
    # xml_info.print_element()
    xml_info.element_to_dir()
    xml_info.dir_split()
    if root:
        print("xml dirction--------------------------------")
    import include.clover.include_information_clover as info_clover
    clover_info = info_clover.Information_clover()
    if root:
        for keys in list(xml_info.dir.keys()):
            print("{:^15}".format(keys),":",xml_info.dir[keys])
        print("End xml dirction--------------------------------")	
        print(xml_info.dir["ens"])

    No_ens = int( xml_info.dir["ens"] )
    if root:
        print("No_ens=", No_ens,"::",clover_info.setup["cfg_name"][No_ens],"::",clover_info.setup["cfg_bfn_arr"][No_ens]) 
        cfg_list=get_cfg_list(f"./list_folder/list_{clover_info.setup['cfg_name'][No_ens]}")
            # print(cfg_list)

        ############
        ##read iog##
        ############
    
    

    if (int(xml_info.dir['read_origin'])):
        tmdwf = objt.Tmdwf(comm,No_ens,4,10,10,10)
        input_path=f"{xml_info.dir['input_path']}/{No_ens}.{clover_info.setup['cfg_name'][No_ens]}/"
        file_list =file_tmdwv_list(input_path,cfg_list,xml_info.dir['quark_mass'],4,10,10,10) if root else None
        tmdwf.read_2darray(comm,file_list)
        if root:
            if ( not os.path.exists(f"{xml_info.dir['output_path']}/{clover_info.setup['cfg_bfn_arr'][No_ens]}/")):
                os.mkdir(f"{xml_info.dir['output_path']}/{clover_info.setup['cfg_bfn_arr'][No_ens]}/")
            pickle.dump(tmdwf,open(f"{xml_info.dir['output_path']}/{clover_info.setup['cfg_bfn_arr'][No_ens]}/tmd_p4_l10_b10_z10.pickle",'wb'))
        del file_list,input_path
    else:
        tmdwf = objt.Tmdwf(comm,No_ens,4,10,10,10)
        if root:
            tmdwf=pickle.load(open(f"{xml_info.dir['output_path']}/{clover_info.setup['cfg_bfn_arr'][No_ens]}/tmd_p4_l10_b10_z10.pickle",'rb'))
    p=1
    z=0
    l_loop = [0,1,2,3,4,5,6]
    b_loop = [0,1,2,3,4,5,6]
    wf_list=[ [ 404 for b in range(len(b_loop)) ] for l in range(len(l_loop))]
    il=-1
    ib=-1
    wf0 = tmdwf.get_wf(comm,p,0,0,0,0,2000)
    if root:
        print(wf0.btstrp_cfunc_re)
        print(wf0.bar_cfunc_re)
    for l in l_loop:
        il=il+1
        for b in b_loop:
            ib=ib+1
            wf =  tmdwf.get_wf(comm,p,l,b,z,0,2000)
            # wf.eff_mass(comm,tcut=36,type='arcch')
            if root:
                wf.ini_bstrp_2Darr(comm, wf.btstrp_cfunc_re/wf0.btstrp_cfunc_re,wf.btstrp_cfunc_im/wf.btstrp_cfunc_im)
            wf_list[il][ib] = wf
            if root:
                general.cprint(f"l={l},b={b}")
                print(wf.bar_cfunc_re)
        ib=-1
    if root:
        pickle.dump(wf_list,open("./wf_list.pickle","wb"))

    if root:
        general.cprint(general.get_func_name(),f": run successfully with {timer()-t_start} seconds.")
        general.cprint(general.get_func_name(),f":main:run successfully!")
    return 0

def get_cfg_list(path):     
    # cfg_list = [line.strip("\n") for line in open(f"{xml_info.dir['list_folder']}/list_{cfg_name}","r")]
    cfg_list = [int(line.strip("\n")) for line in open(path,"r")]
    return cfg_list

def file_tmdwv_list(input_path,cfg_list,qm,p_max,lmax,bmax,zmax):
    # print(len(cfg_list))
    file_list = [["{i}" for i in range(p_max+1)] for j in range(len(cfg_list))]
    i=0
    for li in cfg_list:
        j=0
        for p in range(p_max+1):
            file_name =str( f"{input_path}/tmdwf/{li}/Tmdwf_qm{qm}_mom{p}_l{lmax}_b{bmax}_z{zmax}.iog")
            # print(file_name)
            if os.path.exists(file_name):
                file_list[i][j] = file_name 
            else:
                print(file_name,"does not exist!")
                exit()
            j=j+1
        i=i+1
    return file_list




if __name__ == '__main__':
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()  
    import traceback
    try:
        main()
    except Exception as e:
        general.cprint(f"Error in process {rank}: {str(e)}")
        traceback.print_exc()
        comm.Abort(1)


