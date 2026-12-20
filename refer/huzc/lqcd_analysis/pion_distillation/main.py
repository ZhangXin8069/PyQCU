from mpi4py import MPI
from mpi4py.util import pkl5
import numpy as np,numpy                         
import math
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
import include.distillation.include_distillation as distillation
import include.distillation.include_hadron as hadron
def main():
    
    warnings.filterwarnings("ignore")
    # comm = MPI.COMM_WORLD
    comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)

    xml_info = xmlread.Xmltable() if root else None
    if root:
        t_start = timer()
        xml_path = sys.argv[1]
        xml_info = xmlread.Xmltable()
        xml_info.ini_path(xml_path)
        print("xml table --------------------------------------")
        # xml_info.print_element()
        xml_info.element_to_dir()
        xml_info.dir_split()
        print("xml dirction--------------------------------")
    xml_info = comm.bcast(xml_info,root=0)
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
        cfg_list=general.get_cfg_list(f"./list_folder/list_{clover_info.setup['cfg_name'][No_ens]}")
         
    hadron_cls= xml_info.dir['hadron']

    #check the outfile weather exsit
    if root:
        out_link = mk_outpath(
            f"{xml_info.dir['output_path']}",
            clover_info.setup['cfg_bfn_arr'][No_ens],
            hadron_cls,
            f"{xml_info.dir['cfg_list']}"
        )
        outfile = "{out_link}/Two_{hadron_cls}_cfg{xml_info.dir['cfg_list']}_m{xml_info.dir['quark_mass']}_P{xml_info.dir['mom']}.pickle"
        if os.path.exists(outfile):
            print(outfile,"exist. exit")
            general.cprint(f"main:run successfully!")
            exit()
    comm.Barrier()
    
    if isinstance(xml_info.dir['mom'],list):
        list_mom = xml_info.dir['mom']
    elif isinstance(xml_info.dir['mom'],str):
        list_mom = [ xml_info.dir['mom'] ]
    else:
        print(general.get_func_name(),"the momentum list creator wrong." )
    
    if root:
        print(general.get_func_name(),f"there are {len(list_mom)} momentun:{xml_info.dir['mom']}")
    for str_mom in list_mom:
        mom =[0,0,0]
        mom[0] = int(str_mom[0:2])
        mom[1] = int(str_mom[2:4])
        mom[2] = int(str_mom[4:6])
        if root:
            print(general.get_func_name(),f": momentun case: {mom}")
        ## start caculation
        if hadron_cls=='Pion':
            twopt = hadron.pion(
                comm, 
                xml_info.dir['prm_path']+clover_info.setup["cfg_name"][No_ens]+'/light/'+xml_info.dir['cfg_list']+'/',
                xml_info.dir['eigs_path']+clover_info.setup["cfg_name"][No_ens]+'/'+xml_info.dir['cfg_list']+'/',
                int(xml_info.dir['cfg_list']),
                clover_info.setup['nt'][No_ens],
                clover_info.setup['nx'][No_ens],
                int(xml_info.dir['NeV']),
                mom[0],mom[1],mom[2]
            )
        elif hadron_cls=='Nucleon':
            twopt = hadron.nucleon(
                comm, 
                xml_info.dir['prm_path']+clover_info.setup["cfg_name"][No_ens]+'/light/'+xml_info.dir['cfg_list']+'/',
                # xml_info.dir['eigs_path']+clover_info.setup["cfg_name"][No_ens]+'/'+xml_info.dir['cfg_list']+'/VVV/',
                xml_info.dir['eigs_path']+clover_info.setup["cfg_name"][No_ens]+'/'+xml_info.dir['cfg_list'],
                int(xml_info.dir['cfg_list']),
                clover_info.setup['nt'][No_ens],
                clover_info.setup['nx'][No_ens],
                int(xml_info.dir['NeV']),
                mom[0],mom[1],mom[2]
            )
        else:
            general.cprint(general.get_func_name,"error! there is no hadron class:",hadron_cls)
            comm.Barrier()
            exit()
        if root:
            general.cprint(general.get_func_name(),":calculate ",hadron_cls,":")
        if root:
            print(twopt)
            pickle.dump(
                twopt,
                open(f"{out_link}/Two_{hadron_cls}_cfg{xml_info.dir['cfg_list']}_m{xml_info.dir['quark_mass']}_P{str_mom}.pickle","wb")
            )
            print(
                general.get_func_name(),
                f":save 2pt in [{out_link}/Two_{hadron_cls}_cfg{xml_info.dir['cfg_list']}_m{xml_info.dir['quark_mass']}_P{str_mom}.pickle]"
            )





    if root:
        general.cprint(f"main finished with {timer()-t_start} seconds.")
        general.cprint(f"main:run successfully!")
    return 0




def file_tmdwv_list(input_path,cfg_list,qm,p_max,lmax,bmax,zmax):
    # print(len(cfg_list))
    file_list = [["{i}" for i in range(p_max+1)] for j in range(len(cfg_list))]
    i=0
    for li in cfg_list:
        j=0
        for p in range(p_max+1):
            file_name =str( f"{input_path}/tmdwf/{li}/Tmdwf_qm{qm}_mom{p}_l{lmax}_b{bmax}_z{zmax}.iog")
            if os.path.exists(file_name):
                file_list[i][j] = file_name 
            else:
                print(file_name,"does not exist!")
                exit()
            j=j+1
        i=i+1
    return file_list

def mk_outpath(*para):
    import os
    out = "./"
    for f1 in para: 
        out = out +"/"+ f1
        if not os.path.exists(out):
            os.mkdir(out)
    return out
        
            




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


