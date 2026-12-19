from mpi4py import MPI
from mpi4py.util import pkl5
import numpy as np,numpy                         
from timeit import default_timer as timer
import warnings
import sys
import os


import include
from include.include_pychroma import pychroma_port 
import include.include_general as general
import include.include_xmlread as xmlread

def pychroma():

    warnings.filterwarnings("ignore")
    # comm = MPI.COMM_WORLD
    comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    if root:
        general.cprint(f'pychroma launch with {mpisize} mpi processes.-------------------------------------------')
        print('-------------------------------------------')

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
        # print(xml_info.dir["ens"])

    if isinstance(xml_info.dir["measurement"]['ele'],dict):
        if root:
            print("there are 1 measurements.")
        xml_info.dir["measurement"]['ele'] = [ xml_info.dir["measurement"]['ele'] ]
    elif isinstance(xml_info.dir["measurement"]['ele'],list):
        if root:
            print("there are ",len(xml_info.dir["measurement"]['ele']),"measurements.")
    if root:
        print(xml_info.dir["measurement"]['ele'])
    global_value = {}

    for im in range( len(xml_info.dir["measurement"]['ele']) ):
        if root:
            general.cprint("\n",general.get_func_name(), f":begin {im} measurement.---------------------------------")
        dir_mear = xml_info.dir["measurement"]['ele'][im]
        
        for keys in list(dir_mear.keys()):
            if root:
                if keys=="parameter":
                    print("parameter:--------")
                    for pa in list(dir_mear["parameter"].keys()):
                        print( "{:^15}".format(pa),":",dir_mear["parameter"][pa] )
                else:
                    print( "{:^15}".format(keys),":",dir_mear[keys] )

        if "global_input" in list(dir_mear.keys()):
            list_id_global_value  = list( global_value.keys() )
            inp_func_global = {}
            for keys in list( dir_mear['global_input'].keys() ):
                obj_id = dir_mear['global_input'][keys]
                if obj_id in list_id_global_value:
                    inp_func_global[keys] = global_value[obj_id] 
                else:
                    if root:
                        print(general.get_func_name(), f": global value doesn't have id '{obj_id}'")
                    comm.Barrier()
                    raise TypeError
        else:
            inp_func_global = {}

        out_func_global = [ 
            pychroma_port(comm,dir_mear['Name'],dir_mear['parameter'],inp_func_global) 
        ]

        if "global_out" in list(dir_mear.keys()):
            ik = -1
            for keys in dir_mear['global_out']:
                ik=ik+1
                obj_id = dir_mear['global_out'][keys]
                global_value[obj_id] = out_func_global[ik]
                if root:
                    print(general.get_func_name(),f":global_value get object with ID \"{obj_id}\" and type {type(global_value[obj_id])}")
        if root:
            print(general.get_func_name(),f":up to now, the global value has ID:")
            if len(global_value.keys())!=0:
                for key in global_value.keys():
                    print(general.get_func_name(),":",key,", whose type is \"",type(global_value[key]),"\".")
            else:
                print("there is empty in global_value,now.")
        comm.Barrier()
        del dir_mear
        del inp_func_global
        del out_func_global 
        if root:
            print(general.get_func_name(),f": finish the {im} measurement.")
    # print(global_value)

    if root:
        general.cprint(general.get_func_name(), f"finished with {timer()-t_start} seconds.")
        general.cprint("pychroma run successfully!")


if __name__ == '__main__':
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()  
    import traceback
    try:
        pychroma()
    except Exception as e:
        general.cprint(f"Error in process {rank}: {str(e)}")
        traceback.print_exc()
        comm.Abort(1)


