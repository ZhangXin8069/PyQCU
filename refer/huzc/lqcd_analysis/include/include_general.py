import include
from .MPI.include_MPI_tool import (MPI_init,MPI_task_distribution,MPI_gather_np,MPI_scatter_np,MPI_get_nparr,MPI_print)
# def check_list_element_types(list1, list2):
#     'check every element of list1 and list2 has the same type.'
#     if len(list1) != len(list2):
#         print(get_func_name(),":","error!","list1 and list2 don't have same length")
#         raise TypeError
#     if isinstance(list1,list) and isinstance(list2,list):
#         types_list1 = [type(item) for item in list1]
#         types_list2 = [type(item) for item in list2]
#     else:
#         print(get_func_name(),":error! Both list1 and list2 should be list type.")
#         raise TypeError
#     if types_list1 == types_list2:
#         return True
#     else:
#         print(get_func_name(),":error!the elements from list1 and list2 have not the same type")
#         return False

def get_func_name():
    import inspect
    caller_frame = inspect.currentframe().f_back
    caller_function_name = caller_frame.f_code.co_name
    return caller_function_name

def cprint(*para, **k_para):           #print with colors
    print("\n\033[0;30;46m",end='')
    # all_para = list(para)+list(k_para.values())
    print(*para,**k_para,end='')
    print("\033[0m")

def check_list_element_types(list1, list2):
    'check every element of list1 and list2 has the same type.'
    if isinstance(list1,list) and isinstance(list2,list):
        types_list1 = [type(item) for item in list1]
        types_list2 = [type(item) for item in list2]
    else:
        print(get_func_name(),":error! Both list1 and list2 should be list type.")
        raise TypeError

    if len(list1) == len(list2) and types_list1 == types_list2:
        return True
    else:
        cprint(get_func_name(), f"{types_list1}!={types_list2}")
        return False

def pass_para(inp_dir,inp_list):
    para ={}
    if isinstance(inp_dir,dict) and isinstance(inp_list,list):
        if check_list_element_types([value for value in inp_dir.values()],inp_list):
            k=0
            for key in inp_dir.keys():
                para[key] = inp_list[k]
                k=k+1
        else:
            print(get_func_name(),"errors!input parameters is wrong!")
            raise TypeError
    else:
        print(get_func_name(),"errors!input varibles should be dictionary and list.")
        raise TypeError
    return para

def get_cfg_list(path):
    cfg_list = [ int(line.strip("\n")) for line in open(path,"r") ]
    return cfg_list

def get_slice(array, dim, a):
    "this function be used to get a slice of numpy array"
    # print('huzhch:',array)
    slices = [slice(None)] * array.ndim
    slices[dim] = a
    sliced_array = array[tuple(slices)]
    return sliced_array

def mk_outpath(*para,mpiopen=True):
    import os
    from mpi4py import MPI
    from mpi4py.util import pkl5
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    root = (rank==0)
    mpisize = comm.Get_size()

    out = ""
    ip = -1
    for f1 in para:
        ip = ip+1
        out = str(f1) if (ip==0) else (str(out) +"/"+ str(f1))
        if mpiopen==True:
            if root:
                if not os.path.exists(out):
                    os.mkdir(out)
                # print(general.get_func_name(),":mkdir",out)
        else:
            if not os.path.exists(out):
                os.mkdir(out)
    out = out + '/'
    return out


def get_memory(open_print=1,MPIprint=0):
    import psutil
    comm,mpisize, rank = MPI_init(0)
    # Get system memory information
    mem = psutil.virtual_memory()
    # Get used memory size (in bytes)
    used_memory = mem.used
    # Get available memory size (in bytes)
    available_memory = mem.available
    # Convert bytes to more readable formats like MB or GB
    def convert_bytes_to_readable(bytes_value):
        if bytes_value > 1024 ** 3:   return f"{bytes_value / (1024 ** 3):.2f} GB"
        elif bytes_value > 1024 ** 2: return f"{bytes_value / (1024 ** 2):.2f} MB"
        elif bytes_value > 1024:      return f"{bytes_value / 1024:.2f} KB"
        else: return f"{bytes_value} bytes"
    # Convert to readable format
    used_memory_readable      = convert_bytes_to_readable(used_memory)
    available_memory_readable = convert_bytes_to_readable(available_memory)
    if open_print==1:
        if MPIprint==0:
            if rank==0: print("Used memory:", used_memory_readable,".","Available memory:", available_memory_readable,".")
        else:
            MPI_print(  "Used memory:", used_memory_readable,".","Available memory:", available_memory_readable,"." )
    return used_memory_readable, available_memory_readable

def get_gpu_memory(MPIprint=1):
    from include import MPI_init
    comm,mpisize, rank = MPI_init(0)
    import cupy
    free, total = cupy.cuda.runtime.memGetInfo()
    if MPIprint==0:
        if rank==0: print(f"MPI-RANK{rank}:device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB.")
    else: MPI_print(f"MPI-RANK{rank}:device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB.")
    return 0

# def GPU_clear():
#     comm,mpisize, rank = MPI_init(0)
#     import cupy
#     MPI_print(get_func_name(), ": clear ALL GPU BLOCK.")
#     cupy.get_default_memory_pool().free_all_blocks()
#     cupy.get_default_pinned_memory_pool().free_all_blocks()
#     get_gpu_memory()
#     comm.Barrier()
#     return 0

def GPU_clear():
    comm, mpisize, rank = MPI_init(0)
    import gc
    import cupy

    cupy.cuda.get_current_stream().synchronize()
    gc.collect()

    cupy.get_default_memory_pool().free_all_blocks()
    cupy.get_default_pinned_memory_pool().free_all_blocks()

    get_gpu_memory()
    comm.Barrier()


# def bind_gpu_auto():
#     import cupy as cp
#     import include
#     from mpi4py import MPI
#     comm,mpisize, rank = MPI_init(0)
#     backend = include.get_backend()
#     node_name = MPI.Get_processor_name()
#     def check_gpu_id_range():
#         """Check the valid range of gpu_id"""
#         if not cp.cuda.is_available():
#             return []
#         device_count = cp.cuda.runtime.getDeviceCount()
#         valid_ids = []
#         # Test each possible gpu_id
#         for gpu_id in range(device_count):
#             try:
#                 # Try to create a Device object
#                 device = cp.cuda.Device(gpu_id)
#                 # Try to use the device (verify it is actually usable)
#                 with device:
#                     test_array = cp.ones(1)
#                 valid_ids.append(gpu_id)
#                 # print(f"gpu_id {gpu_id}: valid")
#             except Exception as e:
#                 pass
#                 # print(f"gpu_id {gpu_id}: invalid - {e}")
#         return valid_ids

#     if backend==cp:
#         valid_gpu_ids = check_gpu_id_range()
#         gpu_num_each_note = len(valid_gpu_ids )
#         if mpisize%gpu_num_each_note != 0: raise ValueError("mpisize could not be division by gups.")
#         gpu_id = rank % gpu_num_each_note
#         cp.cuda.Device(gpu_id).use()
#         # device = cp.cuda.Device(gpu_id)
#         MPI_print(f"Bind to GPU device {gpu_id} on Note [{node_name}]")
#     else: pass

#     return 0


def bind_gpu_auto():
    import os
    import cupy as cp
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    device_count = cp.cuda.runtime.getDeviceCount()

    local_rank = int(
        os.environ.get(
            "OMPI_COMM_WORLD_LOCAL_RANK",
            os.environ.get("SLURM_LOCALID", rank)
        )
    )

    gpu_id = local_rank % device_count
    cp.cuda.Device(gpu_id).use()

    MPI_print(
        f"Bind local rank {local_rank} to GPU {gpu_id} "
        f"on node {MPI.Get_processor_name()}"
    )





