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
import include.distillation.include_read_peram as read_peram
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

    if root:
        for keys in list(xml_info.dir.keys()):
            print("{:^15}".format(keys),":",xml_info.dir[keys])
        print("End xml dirction--------------------------------")	
        print(xml_info.dir["ens"])

    if isinstance(xml_info.dir["measurement"]['ele'],dict):
        print("there are 1 measurements.")
        xml_info.dir["measurement"]['ele'] = [ xml_info.dir["measurement"]['ele'] ]
    elif isinstance(xml_info.dir["measurement"]['ele'],list):
        print("there are ",len(xml_info.dir["measurement"]['ele']),"measurements.")

    print(xml_info.dir["measurement"]['ele'])
    global_value = {}

    from include.include_pychroma import pychroma_port 
    for im in range( len(xml_info.dir["measurement"]['ele']) ):
        general.cprint("\n",general.get_func_name(), f":begin {im} measurement.---------------------------------")
        dir_mear = xml_info.dir["measurement"]['ele'][im]
        
        for keys in list(dir_mear.keys()):
            print( "{:^15}".format(keys),":",dir_mear[keys] )

        if "global_inp" in list(dir_mear.keys()):
            list_id_global_value  = list( global_value.keys() )
            inp_global_inp = []
            for keys in list( dir_mear['global_inp'].keys() ):
                obj_id = dir_mear['global_inp'][keys]
                if obj_id in list_id_global_value:
                    inp_global_inp[keys] = global_value[obj_id] 
                else:
                    print(get_func_name(), f": global value doesn't have id '{obj_id}'")
                    raise TypeError
        else:
            inp_func_global = [] 

        
        out_func_global = [ 
            pychroma_port(comm,dir_mear['Name'],dir_mear['parameter'],inp_func_global) 
        ]

        ik = -1
        for keys in dir_mear['global_out']:
            ik=ik+1
            obj_id = dir_mear['global_out'][keys]
            global_value[obj_id] = out_func_global[ik]
        del dir_mear
        del inp_func_global
        del out_func_global  
    print(global_value)

    general.cprint("pychroma run successfully!")
    comm.Barrier()
    exit()

    import include.clover.include_information_clover as info_clover
    clover_info = info_clover.Information_clover()

    exit()
    No_ens = int( xml_info.dir["ens"] )
    if root:
        print("No_ens=", No_ens,"::",clover_info.setup["cfg_name"][No_ens],"::",clover_info.setup["cfg_bfn_arr"][No_ens]) 
        cfg_list=general.get_cfg_list(f"./list_folder/list_{clover_info.setup['cfg_name'][No_ens]}")
         
    hadron_cls= xml_info.dir['hadron']


    # parm = distillation.readin_peram(comm,xml_info.dir['prm_path']+clover_info.setup["cfg_name"][No_ens]+'/light/'+xml_info.dir['cfg_list']+'/',int(xml_info.dir['cfg_list']),clover_info.setup['nt'][No_ens],100) # read parmetur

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
    ## start caculation
    if hadron_cls=='Pion':
        twopt = hadron.pion_v2(
            comm, 
            xml_info.dir['prm_path']+clover_info.setup["cfg_name"][No_ens]+'/light/',
            xml_info.dir['eigs_path']+clover_info.setup["cfg_name"][No_ens]+'/',
            int(xml_info.dir['cfg_list']),
            clover_info.setup['nt'][No_ens],
            clover_info.setup['nx'][No_ens],
            100,
            mom[0],mom[1],mom[2]
        )
    elif hadron_cls=='Nucleon':
        
        twopt = hadron.nucleon_v2(
            comm, 
            xml_info.dir['prm_path']+clover_info.setup["cfg_name"][No_ens]+'/light/',
            xml_info.dir['eigs_path']+clover_info.setup["cfg_name"][No_ens]+'/',
            # xml_info.dir['eigs_path']+clover_info.setup["cfg_name"][No_ens]+'/'+xml_info.dir['cfg_list'],
            int(xml_info.dir['cfg_list']),
            clover_info.setup['nt'][No_ens],
            clover_info.setup['nx'][No_ens],
            100,
            mom[0],mom[1],mom[2]
        )

    elif hadron_cls=='Pion_3pt':

        inp_dir = xml_info.dir['Pion_3pt']

        peram_file = inp_dir['prm_path']+'/'+clover_info.setup["cfg_name"][No_ens]+'/light/'+xml_info.dir['cfg_list']+'.peram.light.npy'
        if not os.path.exists(peram_file):
            print(peram_file,"does not exist!")
            exit()
        peram = None
        if root:
            peram = np.load(peram_file)
        if root:
            print(general.get_func_name(),f":load peram data with shape {peram.shape} in path [{peram_file}] ")

        # peram_curt_file = inp_dir['prm_curt']+clover_info.setup["cfg_name"][No_ens]+'/'+xml_info.dir['cfg_list']+'.peram.gamma8.tsep10.tstep1.tstar0.npy'
        # if not os.path.exists(peram_curt_file):
        #     print(peram_curt_file,"does not exist!")
        #     exit()
        # peram_curt = None
        # if root:
        #     peram_curt = np.load(peram_curt_file) 
        #     # print(peram_curt)
        # if root:
        #     print(
        #         general.get_func_name(),
        #         f":load peram data with shape {peram_curt.shape} in path [{peram_curt_file}] "
        #     )
        ntsc = 62
        list_peram_path = [
            f"{inp_dir['prm_curt']+clover_info.setup['cfg_name'][No_ens]}/{xml_info.dir['cfg_list']}.peram.gamma8.tsep10.tstep1.tstar0.ti{t}.npy" 
            for t in range(ntsc)
        ]
        peram_curt = read_peram.read_peram_tsrc(comm,list_peram_path,100,ntsc,11,25)

        # peram_file = inp_dir['prm_path']+'/'+clover_info.setup["cfg_name"][No_ens]+'/light/'+xml_info.dir['cfg_list']+'.peram.light.npy'
        # if not os.path.exists(peram_file):
        #     print(peram_file,"does not exist!")
        #     exit()
        # print()
        # peram_curt_file = inp_dir['prm_curt']+clover_info.setup["cfg_name"][No_ens]+'/'+xml_info.dir['cfg_list']+'.peram.gamma8.tsep10.tstep1.tstar0.npy'
        # if not os.path.exists(peram_curt_file):
        #     print(peram_curt_file,"does not exist!")
        #     exit()
        mom =[0,0,0]
        mom[0] = int(xml_info.dir['mom'][0:2])
        mom[1] = int(xml_info.dir['mom'][2:4])
        mom[2] = int(xml_info.dir['mom'][4:6])
        twopt = hadron.pion_3pt(
            comm, 
            peram, peram_curt,
            xml_info.dir['eigs_path']+clover_info.setup["cfg_name"][No_ens]+'/',
            int(xml_info.dir['cfg_list']),
            clover_info.setup['nt'][No_ens],
            clover_info.setup['nx'][No_ens],
            100,
            mom[0],mom[1],mom[2]
        )
        twopt=numpy.mean(twopt,axis=0) if root else None
        print(general.get_func_name(),f"the two piont function is : {twopt}")

    elif hadron_cls=='Nuc_3pt':
        ntsc = 62
        inp_dir = xml_info.dir['Nuc_3pt']
        peram_file = inp_dir['prm_path']+'/'+clover_info.setup["cfg_name"][No_ens]+'/light/'+xml_info.dir['cfg_list']+'.peram.light.npy'
        if not os.path.exists(peram_file):
            print(peram_file,"does not exist!")
            exit()
        peram = None
        if root:
            peram = np.load(peram_file)
        if root:
            print(general.get_func_name(),f":load peram data with shape {peram.shape} in path [{peram_file}] ")

        # peram_curt_file = inp_dir['prm_curt']+clover_info.setup["cfg_name"][No_ens]+'/'+xml_info.dir['cfg_list']+'.peram.gamma8.tsep10.tstep1.tstar0.npy'
        # if not os.path.exists(peram_curt_file):
        #     print(peram_curt_file,"does not exist!")
        #     exit()
        # peram_curt = None
        # if root:
        #     peram_curt = np.load(peram_curt_file) 
        #     print(peram_curt)
        # if root:
        #     print(
        #         general.get_func_name(),
        #         f":load peram data with shape {peram_curt.shape} in path [{peram_curt_file}] "
        #     )
        list_peram_path = [
            f"{inp_dir['prm_curt']+clover_info.setup['cfg_name'][No_ens]}/{xml_info.dir['cfg_list']}.peram.gamma8.tsep10.tstep1.tstar0.ti{t}.npy" 
            for t in range(ntsc)
        ]
        peram_curt = read_peram.read_peram_tsrc(comm,list_peram_path,100,62,11,25)


        comm.Barrier()
        twopt = hadron.nuc_3pt(
            comm, 
            peram, peram_curt,
            xml_info.dir['eigs_path']+clover_info.setup["cfg_name"][No_ens]+'/',
            int(xml_info.dir['cfg_list']),
            clover_info.setup['nt'][No_ens],
            clover_info.setup['nx'][No_ens],
            100,
            0,0,0
        )

    else:
        general.cprint(general.get_func_name(),"error! there is no hadron class:",hadron_cls)
        comm.Barrier()
        exit()

    if root:
        general.cprint(general.get_func_name(),":calculate ",hadron_cls,":")
    if root:
        pickle.dump(
            twopt,
            open(f"{out_link}/Two_{hadron_cls}_cfg{xml_info.dir['cfg_list']}_m{xml_info.dir['quark_mass']}_P{xml_info.dir['mom']}.pickle","wb")
        )
        print(general.get_func_name(),f"save the two piont function in [{out_link}/Two_{hadron_cls}_cfg{xml_info.dir['cfg_list']}_m{xml_info.dir['quark_mass']}_P{xml_info.dir['mom']}.pickle]")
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


