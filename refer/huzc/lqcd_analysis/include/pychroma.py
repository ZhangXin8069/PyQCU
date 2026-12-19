from mpi4py import MPI
from mpi4py.util import pkl5
import numpy as np,numpy                         
from timeit import default_timer as timer
from include.include_pychroma import pychroma_port 

def pychroma():

    warnings.filterwarnings("ignore")
    # comm = MPI.COMM_WORLD
    comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    general.cprint(f'pychroma launch with {mpisize} mpi processes.-------------------------------------------\n')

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

    general.cprint(f"main finished with {timer()-t_start} seconds.")

    general.cprint("pychroma run successfully!")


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


