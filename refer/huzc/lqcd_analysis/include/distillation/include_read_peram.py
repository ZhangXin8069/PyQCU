import include.include_general as general
import numpy as np,numpy
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr
from timeit import default_timer as timer

def read_peram(comm,*para,**k_para):

    rank    = comm.Get_rank()
    mpisize = comm.Get_size()
    root    = (rank==0)
    t0 = timer() if root else None

    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    inp = {}
    inp['path']  = str('0') 
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)
    peram = np.load(inp['path']) if root else None
    if root:
        print(general.get_func_name(),f"load perambulator with shape {peram.shape} from path [{inp['path']}]")

    tf = timer() if root else None
    if root:
        print(general.get_func_name(),f": used time {tf-t0} totally.")
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n")
    comm.Barrier()

    return peram


def read_peram_tsrc(comm,*para,**k_para):
    "funcion be use to read the perambulator and return it.Should give it a list of path."
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    t0 = timer() if root else None
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    inp = {}
    inp['list_peram']    = list([])
    inp['Nev1']          = int(0)
    inp['Ntsc']          = int(0)
    inp['Ntsk']          = int(0)
    inp['Ncurt']         = int(0)
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)
    loc_task_list = MPI_task_distribution(len(inp['list_peram']) , mpisize,rank)

    shape_peram_all = [inp['Ntsc'], inp['Ncurt'],inp['Ntsk'], 4, 4, inp['Nev1'],inp['Nev1']]  if root else None              # t_source, t_sink, d_sink, d_source, ev_sink, ev_source,  complex

    peram_loc = np.zeros(
        ( inp['Ncurt'], len(loc_task_list),inp['Ntsk'], 4, 4, inp['Nev1'],inp['Nev1'] ), dtype=complex
    )              #

    i=-1
    for ip in loc_task_list:
        i=i+1
        # if root:
        #     print(inp['list_peram'][ip])
        peram_loc[:,i,:,:,:,:,:] = np.load(inp['list_peram'][ip])
        if root:
            print(general.get_func_name(),f":load the peram file [{inp['list_peram'][ip]}]")
    
    if rank == 0:
        for process in range(1, mpisize):
            t_pass0 = timer()
            peram_loc = np.concatenate( (peram_loc,comm.recv(source=process, tag=19)),axis=1)
            t_passf = timer()
            print(general.get_func_name(),f": receive data from {process} process with time {t_pass0-t_passf} s.")

        print(general.get_func_name(),f": return peram shape is {peram_loc.shape}.")
    else:
        comm.send(peram_loc,dest=0,tag=19)

    tf = timer() if root else None
    if root:
        print(general.get_func_name(),f": used time {tf-t0} totally.")
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n")
    comm.Barrier()
    return peram_loc

def read_peram_sun_cur(comm,*para,**k_para):
    "funcion be use to read the perambulator and return it.Should give it a list of path."
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    t0 = timer() if root else None
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    inp = {}
    inp['folder_path']   = str('0')
    inp['cfg_list']      = int('0')
    inp['Nev1']          = int(0)
    inp['Ntsc']          = int(0)
    inp['Ncurt']         = int(0)
    inp['Nz']            = int(0)
    inp['Nmpi']          = int(0)

    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)
    
    openmpi = (rank<inp['Nmpi'])
    list_peram_path = [
        f"{inp['folder_path']}/{inp['cfg_list']}.peram.gamma8.tsep10.tstep1.tstar0.ti{t}.npy" 
        for t in range(inp['Ntsc'])
    ]

    if openmpi:
        loc_task_list = MPI_task_distribution(len(list_peram_path) , inp['Nmpi'], rank)
        peram_loc = np.zeros(
            ( inp['Nz'], len(loc_task_list),inp['Ncurt'], 4, 4, inp['Nev1'],inp['Nev1'] ), dtype=complex
        )              #


        i=-1
        for ip in loc_task_list:
            i=i+1
            # if root:
            #     print(list_peram_path[ip])
            peram_loc[:,i,:,:,:,:,:] = np.load(list_peram_path[ip])
            if root:
                print(general.get_func_name(),f":load the peram file [{list_peram_path[ip]}]")
    
        if rank == 0:
            if inp['Nmpi'] >1:
                for process in range(1, inp['Nmpi']):
                    t_pass0 = timer()
                    peram_loc = np.concatenate( (peram_loc,comm.recv(source=process, tag=19)),axis=1)
                    t_passf = timer()
                    print(general.get_func_name(),f": receive data from {process} process with time {t_passf-t_pass0} s.")
            print(general.get_func_name(),f": return peram shape is {peram_loc.shape}.")
        else:
            comm.send(peram_loc,dest=0,tag=19)

        tf = timer() if root else None
        if root:
            print(general.get_func_name(),f": used time {tf-t0} totally.")
            print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n")
    else:
        peram_loc =None
    comm.Barrier()
    return peram_loc

# def find_file_list():


