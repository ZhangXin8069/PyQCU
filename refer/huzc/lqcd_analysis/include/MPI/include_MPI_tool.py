from mpi4py import MPI
import numpy as np,numpy
import include.include_general as general
import threading
import atexit
import time

# def MPI_init(open_pkl5=0):
#     from mpi4py import MPI
#     if open_pkl5==0:
#         comm = MPI.COMM_WORLD
#     else:
#         from mpi4py.util import pkl5
#         comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
#     mpisize = comm.Get_size()
#     rank = comm.Get_rank()
#     return comm,mpisize,rank

def MPI_init(open_pkl5=0, thread_level=MPI.THREAD_SERIALIZED):
    from mpi4py import MPI
    from mpi4py.util import pkl5
    
    # 初始化MPI（如果尚未初始化）
    if not MPI.Is_initialized():
        # 请求线程支持
        provided = MPI.Init_thread(thread_level)
        if provided < thread_level:
            print(f"Warning: MPI thread support level {provided} is lower than requested {thread_level}")
    
    if open_pkl5 == 0:
        comm = MPI.COMM_WORLD
    else:
        comm = pkl5.Intracomm(MPI.COMM_WORLD)
    
    mpisize = comm.Get_size()
    rank = comm.Get_rank()
    return comm, mpisize, rank

def MPI_init(open_pkl5=0, thread_level=MPI.THREAD_SERIALIZED, comm = None):
    from mpi4py import MPI
    from mpi4py.util import pkl5
    
    # 初始化MPI（如果尚未初始化）
    if comm is None:
        if not MPI.Is_initialized():
            # 请求线程支持
            provided = MPI.Init_thread(thread_level)
            if provided < thread_level:
                print(f"Warning: MPI thread support level {provided} is lower than requested {thread_level}")
        if open_pkl5 == 0: comm = MPI.COMM_WORLD
        else:  comm = pkl5.Intracomm(MPI.COMM_WORLD)
    mpisize = comm.Get_size()
    rank = comm.Get_rank()
    return comm, mpisize, rank







def MPI_print(*para,**k_para):
    comm,mpisize,rank = MPI_init(0)
    for pro in range(0,mpisize):
        if pro == rank: 
            print(f"RANK{rank}-INFO:",end='')
            print(*para,**k_para)
            if rank==0: time.sleep(0.1)
            if rank == (mpisize-1): print("\n")
        else:pass

        time.sleep(0.002)
        comm.Barrier()
    time.sleep(0.005)
    comm.Barrier()
    return 0




def MPI_task_distribution(num_task,size,mpi_rank):           ## size=mpisize
    if (num_task <= size):
        loc_task=[['none']]*size
        for c in range(size):
            if (c<num_task):
                loc_task[c] = [c]
    else:
        n1 = num_task/size                          #number of tasks for per cpu
        n2 = int(num_task/size)                     #number of tasks for per cpu la least
        residual = num_task%size
        if (residual==0):
            loc_task = [np.array( range(int(c*n1),int((c+1)*n1)) ) for c in range(size)]
        else:
            loc_task=[]
            start = 0
            for rank in range(size):
                if (rank<residual):
                    end = start+n2+1
                else:
                    end = start+n2
                loc_task.append(np.array(range(start,end)))
                start = end
    return loc_task[mpi_rank]

def MPI_get_eqv_task(comm,num_task,size,openprint=False):
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)

    loc_task_list = MPI_task_distribution(num_task,mpisize,rank)
    task_num_loc = len(loc_task_list)
    if (int(num_task)%int(size)==0):
        task_num_tot = int(int(num_task)/int(size))
    else:
        task_num_tot = int(int(num_task)/int(size)) + 1
    if task_num_loc<task_num_tot:
        loc_task_list=numpy.append( loc_task_list, -1 )
    
    if openprint:
        if root:
            print(general.get_func_name(),
                    f":all task number is {num_task}, mpisize is {size}, every rank excute {task_num_tot} times."
            )
        for i in range(size):
            if rank==i:
                print(general.get_func_name(),f":{rank}--,{loc_task_list}.")
            comm.Barrier()
    return loc_task_list,task_num_loc

def MPI_pass_numarr(comm,*para,**k_para):
    "the function be used to get numpy array slice from root rank."
    rank    = comm.Get_rank()
    mpisize = comm.Get_size()
    root    = (rank==0)
    ##### parameter#####
    inp = {}
    inp['array'] = numpy.zeros((1)) if root else None
    inp['task_list'] = int(0)
    inp['axis']      = int(0)
    all_para = list(para) + list(k_para.values())
    inp = general.pass_para(inp,all_para)
    ## param ##
    def get_slice(array, dim, a):
        "this function be used to get a slice of numpy array"
        # print('huzhch:',array)
        slices = [slice(None)] * array.ndim
        slices[dim] = a
        sliced_array = array[tuple(slices)]
        return sliced_array


    if root:
        for process in range(1,mpisize):
            task = comm.recv(source=process, tag=111)
            if not (task == -1):
                comm.send( general.get_slice(array=inp['array'],dim=inp['axis'],a=task), dest=process,tag=222) 
            else:
                pass
        ret_data =  general.get_slice( array=inp['array'], dim=inp['axis'], a=inp['task_list'] )
    else:
        comm.send( inp['task_list'], dest=0, tag=111 )
        ret_data = comm.recv( source=0,tag=222 ) if not (inp['task_list'] ==-1) else None
    comm.Barrier()
    return ret_data

# def MPI_get_nparr(nparr,dim:int,tag:list):
#     "the function be used to get numpy array slice from root rank."
#     comm,mpisize,rank = MPI_init(1)
#     root = (rank==0)
#     def get_slice(array, dim, a):
#         "this function be used to get a slice of numpy array"
#         # print('huzhch:',array)
#         slices       = [slice(None)] * array.ndim
#         slices[dim]  = a
#         sliced_array = array[tuple(slices)]
#         return sliced_array
#     # def get_slice_list( array,dim,alist):
#     #     ia = -1
#     #     for a in alist:
#     #         ia = ia + 1
#     #         if ia == 0: 
#     #             new_narr =np.array( get_slice( array, dim, a ) )
#     #             # print(new_narr)
#     #         else:       new_narr = np.concatenate((new_narr, get_slice( array, dim, a )),axis=dim)
#     #     return new_narr 

#     if root:
#         for process in range(1,mpisize):
#             task = comm.recv(source=process, tag=111)
#             assert type(task) == list
#             if not (task ==[-1]):            # for some mpi processes, there is no data exchange
#                 comm.send( get_slice(nparr, dim,task), dest=process,tag=222) 
#             else:
#                 pass
#         ret_data =  get_slice( nparr, dim, tag )
#     else:
#         comm.send( tag, dest=0, tag=111 )
#         ret_data = comm.recv( source=0,tag=222 ) if not (tag ==[-1]) else None
#     comm.Barrier()
#     return ret_data

def MPI_get_nparr(nparr,dim:int,tag:list):
    "the function be used to get numpy array slice from root rank."
    comm,mpisize,rank = MPI_init(1)
    root = (rank==0)
    def get_slice(array, dim, a):
        "this function be used to get a slice of numpy array"
        # print('huzhch:',array)
        slices = [slice(None)] * array.ndim
        slices[dim] = a
        sliced_array = array[tuple(slices)]
        return sliced_array
    # def get_slice_list( array,dim,alist):
    #     ia = -1
    #     for a in alist:
    #         ia = ia + 1
    #         if ia == 0: 
    #             new_narr =np.array( get_slice( array, dim, a ) )
    #             # print(new_narr)
    #         else:       new_narr = np.concatenate((new_narr, get_slice( array, dim, a )),axis=dim)
    #     return new_narr 

    if root:
        for process in range(1,mpisize):
            task = comm.recv(source=process, tag=111)
            assert type(task) == list
            if not (task ==[-1]):            # for some mpi processes, there is no data exchange
                comm.send( get_slice(nparr, dim,task), dest=process,tag=222) 
            else:
                pass
        ret_data =  get_slice( nparr, dim, tag )
    else:
        comm.send( tag, dest=0, tag=111 )
        ret_data = comm.recv( source=0,tag=222 ) if not (tag ==[-1]) else None
    comm.Barrier()
    return ret_data

def MPI_gather_np(narr,axis=0,comm=None):
    """
        gather numpy array to root process
    """
    if comm is None:  comm,mpisize,rank = MPI_init(1)
    else: 
        mpisize = comm.Get_size()
        rank    = comm.Get_rank()
    if rank == 0:
        new_narr = narr
        for process in range(1, mpisize):
            new_narr = np.concatenate((new_narr, comm.recv(source=process, tag=290)),axis=axis)
    else:
        comm.send(narr,dest=0, tag=290)
        new_narr = None
    return new_narr

# def MPI_scatter_np(narr,axis,root=0):
#     """
#         scatter numpy array to root process
#     """
#     comm,mpisize,rank = MPI_init(1)
#     if rank == root:
#         # Check if the array can be evenly split along the specified dimension
#         if narr.shape[axis] % mpisize != 0:
#             raise ValueError(f"Array cannot be evenly divided along dimension {axis} among {mpisize} processes.")
#         # Calculate the size of each chunk
#         tot_size = narr.shape[axis]
#         chunk_size = tot_size // mpisize
#         # Split the array along the specified dimension
#         indices = [i for i in range(tot_size)]

#     # if :
#     if rank==0:
#         for iproc in range(0, mpisize):
#             if iproc == root: 
#                 sub_arrays = narr.take(indices[iproc*chunk_size : iproc*chunk_size+chunk_size], axis=axis) 
#             else: 
#                 comm.send(   narr.take(indices[iproc*chunk_size : iproc*chunk_size+chunk_size], axis=axis),dest=iproc, tag=290)
#     else:  
#         MPI_print("huzhch")
#         sub_arrays = comm.recv(source=root, tag=290)

#     return sub_arrays

def MPI_scatter_np(narr, axis, root=0):
    """
    Scatter a numpy array to all processes from the root process.
    
    Args:
        narr: numpy array to scatter
        axis: axis along which to split the array
        root: rank of the root process (default: 0)
    
    Returns:
        Local portion of the array for each process
    """
    comm, mpisize, rank = MPI_init(1)
    
    if rank == root:
        # Check if the array can be evenly split along the specified dimension
        if narr.shape[axis] % mpisize != 0:
            raise ValueError(f"Array cannot be evenly divided along dimension {axis} among {mpisize} processes.")
        
        # Calculate chunk size
        chunk_size = narr.shape[axis] // mpisize
        
        # Prepare sub-arrays using slicing (more efficient than take())
        sub_arrays = []
        for i in range(mpisize):
            # Create slice object for the specified axis
            slice_obj = [slice(None)] * narr.ndim
            slice_obj[axis] = slice(i * chunk_size, (i + 1) * chunk_size)
            sub_arrays.append(narr[tuple(slice_obj)])
    else:
        sub_arrays = None
        chunk_size = None

    # Broadcast chunk size first so all processes know what to expect
    chunk_size = comm.bcast(chunk_size, root=root)
    
    # Scatter the array
    if rank == root:
        # Root process keeps its portion directly
        local_array = sub_arrays[root]
        print(local_array.shape)
        
        # Send portions to other processes
        for iproc in range(mpisize):
            if iproc != root:
                comm.send(sub_arrays[iproc], dest=iproc, tag=290)
    else:
        # Receive portion from root
        local_array = comm.recv(source=root, tag=290)
    
    return local_array





def MPI_excute(comm,func, *args,**kwargs):
    if comm.Get_rank() == 0:
        return func(comm,*args, **kwargs)
    else:
        return func(comm)



def slice_extract2_1rank(data, global_slice:list, axis:int,des:int):

    comm,mpisize,rank = MPI_init(1)
    root = (rank==0)
    local_size = data.shape[axis]         

    if rank == des: gather_data = []
    for idex in global_slice:
        send_rank   = idex // local_size
        local_slize = idex %  local_size
        if send_rank > (mpisize-1):  raise ValueError
        # if root:
        #     print("idex=",idex)
        #     print("send_rank=",send_rank)
        #     print("local_slize=",local_slize)
        #     print("des=",des)
        if send_rank == des:
            if rank == des: gather_data.append(np.take(data,indices=[local_slize],axis=axis))
        else:
            if rank == send_rank: comm.send( np.take(data,indices=[local_slize],axis=axis), dest=des, tag=999+idex) 
            if rank == des:  gather_data.append( comm.recv(source=send_rank,tag = 999+idex) )
        comm.Barrier()
    if rank == des: 
        # if len(global_slice) == 1: return np.expand_dims(gather_data, axis=axis)
        # else:                      return np.concatenate(gather_data, axis=axis)
        return np.concatenate(gather_data, axis=axis)
    else: return None

def MPI_slice_extract(data, global_slice_rank:list, axis:int):
    comm,mpisize,rank = MPI_init(1)
    local_size = data.shape[axis]
    
    for pro in range(mpisize):
        # if rank: print(pro)
        global_slice_temp = comm.bcast(global_slice_rank,root=pro)
        # print(global_slice_temp)
        if pro == rank:  
            result = slice_extract2_1rank(data,global_slice_temp,axis,pro)
            # print(result.shape)
        else:                     slice_extract2_1rank(data,global_slice_temp,axis,pro)
        comm.Barrier()
    comm.Barrier()

    return  result

#huzhch
# class Comm_data_exchange:
#     def __init__(self,data,axis=0) -> None:
#         self.listener_running = False
#         self.listener_thread  = None
#         self.pending_requests = {}
#         self.request_lock     = threading.Lock()
#         self.exit_event       = threading.Event()
#         self.local_data = data
#         self.dim = self.local_data.shape[axis]
#         self.axis = axis
#         self.request_tag = 8542
#         self.respond_tag = 2955
#         atexit.register(self.safe_shutdown)

#     def start_listener(self):
#         """Start the continuous listening thread"""
#         comm,mpisize,rank = MPI_init(1)
        
#         if self.listener_running:
#             return
            
#         self.listener_running = True
        
#         def listener_loop():
#             """Listening loop"""
#             while self.listener_running and not self.exit_event.is_set():
#                 # Handle incoming requests
#                 status = MPI.Status()
#                 if comm.Iprobe(source=MPI.ANY_SOURCE, tag=self.request_tag, status=status):
#                     try:
#                         message = comm.recv(source=status.Get_source(), tag=self.request_tag)
#                         msg_type, request_id, global_x, local_x = message
#                         # print(f"rank{rank} reseive request from {status.Get_source()}")
                        
#                         if msg_type == 'REQUEST':
#                             # send response
#                             # response_data = local_data[local_x, :].copy()
#                             response_data = np.take(self.local_data,indices=local_x,axis=self.axis)
#                             # time.sleep(rank*0.0003)
#                             comm.send(('RESPONSE', request_id, response_data), dest=status.Get_source(), tag=self.respond_tag)
#                             # print(f"rank{rank} send response to {status.Get_source()}")
                            
#                     except Exception as e:
#                         print(f"process {rank} error listening: {e}")
                
#                 # Handle incoming response
#                 status = MPI.Status()
#                 if comm.Iprobe(source=MPI.ANY_SOURCE, tag=self.respond_tag, status=status):
#                     try:
#                         message = comm.recv(source=status.Get_source(), tag=self.respond_tag)
#                         msg_type, request_id, response_data = message
                        
#                         if msg_type == 'RESPONSE':
#                             with self.request_lock:
#                                 if request_id in self.pending_requests:
#                                     self.pending_requests[request_id]['data'] = response_data
#                                     self.pending_requests[request_id]['event'].set()
                                    
#                     except Exception as e:
#                         print(f"Process {rank} responds error: {e}")
                
#                 threading.Event().wait(0.00000001)  # sleep a litter
        
#         self.listener_thread = threading.Thread(target=listener_loop, daemon=True)
#         self.listener_thread.start()


#     def stop_listener(self):
#         """stop listener thread"""
#         self.listener_running = False
#         atexit.register(self.safe_shutdown)


#     def safe_shutdown(self):
#         """save shutdown listener thread"""
#         self.listener_running
#         self.listener_running = False
#         self.exit_event.set()

#         # clear pending_requests
#         with self.request_lock:
#             self.pending_requests.clear()

#         # wait for thread to finish
#         if self.listener_thread and self.listener_thread.is_alive():
#             self.listener_thread.join(timeout=1.0)

#     def cleanup_unexpected_messages(self):
#         """清理未预期的消息"""
#         comm,mpisize,rank = MPI_init(1)
#         try:
#             # 清理所有可能的消息标签
#             tags_to_clean = [self.request_tag,self.respond_tag]  # 你使用的标签
#             for tag in tags_to_clean:
#                 status = MPI.Status()
#                 while comm.Iprobe(source=MPI.ANY_SOURCE, tag=tag, status=status):
#                     try:
#                         comm.recv(source=status.Get_source(), tag=tag)
#                         # print(f"清理未匹配的消息: tag={tag}")
#                     except:
#                         break
#         except Exception as e:
#             print(f"清理消息错误: {e}")



#     def get_data(self, global_x, timeout=30.0):
#         """get data """
#         comm,mpisize,rank = MPI_init(1)
#         if global_x < 0 or global_x >= self.dim * mpisize: raise ValueError(f"global_x {global_x} out of range [0,{self.dim * mpisize})")

#         if not self.listener_running:  self.start_listener()

#         target_rank = global_x // self.dim
#         local_x = global_x % self.dim

#         if rank == target_rank:
#             # return np.take(self.local_data,indices=local_x,axis=self.axis)
#             _data = np.take(self.local_data,indices=local_x,axis=self.axis)
#             # MPI_print(f"Get data from self rank.{global_x}")
#         else:

#             # create request
#             request_id = f"{rank}_{time.time()}"
#             event = threading.Event()

#             max_pending = 10
#             with self.request_lock:
#                 while len(self.pending_requests) >= max_pending: time.sleep(0.01)
#                 self.pending_requests[request_id] = {'event': event, 'data': None}

#             # send request
#             time.sleep(rank*0.01)
#             comm.send(('REQUEST', request_id, global_x, local_x), dest=target_rank, tag=self.request_tag)

#             # waiting request complete
#             if event.wait(timeout=timeout):
#                 with self.request_lock:
#                     _data = self.pending_requests[request_id]['data']
#                     # MPI_print(f"get data from rank {target_rank}")
#                     del self.pending_requests[request_id]
#             else:
#                 with self.request_lock:
#                     del self.pending_requests[request_id]
#                 raise TimeoutError(f"get data {global_x} out of time")
#         comm.Barrier()
#         return _data
        

class Comm_data_exchange:
    def __init__(self,data,axis=0,listenSleepTime=0.01) -> None:
        comm,mpisize,rank = MPI_init(1)
        self.listener_running = False
        # self.listener_thread  = None
        self.responder_thread= None
        self.receiver_thread = None
        self.pending_requests = {}
        self.request_lock     = threading.Lock()
        self.exit_event       = threading.Event()
        self.local_data = data
        self.dim = self.local_data.shape[axis]
        self.axis = axis
        self.request_tag = 8542
        self.respond_tag = 2955
        self.listenSleepTime = listenSleepTime
        atexit.register(self.safe_shutdown)

        MIN_TAG = 0
        MAX_TAG = 99999

        if rank == 0:
            self.request_tag = np.random.randint(MIN_TAG, MAX_TAG)
            self.respond_tag = np.random.randint(MIN_TAG, MAX_TAG)

            while self.respond_tag == self.request_tag:
                self.respond_tag = np.random.randint(MIN_TAG, MAX_TAG)
            tag_data = np.array([self.request_tag, self.respond_tag], dtype=np.int32)

            comm.Bcast(tag_data, root=0)
        else:
            tag_data = np.empty(2, dtype=np.int32)

            comm.Bcast(tag_data, root=0)

            self.request_tag = tag_data[0]
            self.respond_tag = tag_data[1]

        MPI_print(f"Comm_data_exchange : tag - Request: {self.request_tag}, Respond: {self.respond_tag}")



    def start_listener(self):
        """Start the continuous listening thread"""
        comm,mpisize,rank = MPI_init(1)
        
        if self.listener_running:
            return
            
        self.listener_running = True
        
        def responder_loop():
            """Listening loop"""
            while self.listener_running and not self.exit_event.is_set():
                # Handle incoming requests
                status = MPI.Status()
                if comm.Iprobe(source=MPI.ANY_SOURCE, tag=self.request_tag, status=status):
                    try:
                        message = comm.recv(source=status.Get_source(), tag=self.request_tag)
                        msg_type, request_id, global_x, local_x = message
                        # print(f"rank{rank} reseive request from {status.Get_source()}")
                        
                        if msg_type == 'REQUEST':
                            # send response
                            response_data = np.take(self.local_data,indices=local_x,axis=self.axis)
                            comm.send(('RESPONSE', request_id, response_data), dest=status.Get_source(), tag=self.respond_tag)
                            # print(f"rank{rank} send response to {status.Get_source()}")
                            
                    except Exception as e:
                        print(f"process {rank} error listening: {e}")
                # threading.Event().wait(0.0001)  # sleep a litter
                threading.Event().wait(self.listenSleepTime)  # sleep a litter
                
        def receiver_loop():
            """Handle incoming response"""
                # Handle incoming response
            while self.listener_running and not self.exit_event.is_set():
                status = MPI.Status()
                if comm.Iprobe(source=MPI.ANY_SOURCE, tag=self.respond_tag, status=status):
                    try:
                        message = comm.recv(source=status.Get_source(), tag=self.respond_tag)
                        msg_type, request_id, response_data = message
                        
                        if msg_type == 'RESPONSE':
                            with self.request_lock:
                                if request_id in self.pending_requests:
                                    self.pending_requests[request_id]['data'] = response_data
                                    self.pending_requests[request_id]['event'].set()
                                    
                    except Exception as e:
                        print(f"Process {rank} responds error: {e}")
                
                # threading.Event().wait(0.0001)  # sleep a litter
                threading.Event().wait(self.listenSleepTime)  # sleep a litter
        
        self.responder_thread= threading.Thread(target=responder_loop, daemon=True)
        self.receiver_thread = threading.Thread(target=receiver_loop, daemon=True)
        self.responder_thread.start()
        self.receiver_thread.start()


    def stop_listener(self):
        """stop listener thread"""
        self.listener_running = False
        atexit.register(self.safe_shutdown)


    def safe_shutdown(self):
        """save shutdown listener thread"""
        self.listener_running
        self.listener_running = False
        self.exit_event.set()

        # clear pending_requests
        with self.request_lock:
            self.pending_requests.clear()

        # wait for thread to finish
        if self.responder_thread and self.responder_thread.is_alive():
            self.responder_thread.join(timeout=1.0)
        if self.receiver_thread and self.responder_thread.is_alive():
            self.receiver_thread.join(timeout=1.0)

    def cleanup_unexpected_messages(self):
        """清理未预期的消息"""
        comm,mpisize,rank = MPI_init(1)
        try:
            # 清理所有可能的消息标签
            tags_to_clean = [self.request_tag,self.respond_tag]  # 你使用的标签
            for tag in tags_to_clean:
                status = MPI.Status()
                while comm.Iprobe(source=MPI.ANY_SOURCE, tag=tag, status=status):
                    try:
                        comm.recv(source=status.Get_source(), tag=tag)
                        # print(f"清理未匹配的消息: tag={tag}")
                    except:
                        break
        except Exception as e:
            print(f"清理消息错误: {e}")



    def get_data(self, global_x, timeout=30.0):
        """get data """
        comm,mpisize,rank = MPI_init(1)
        if global_x < 0 or global_x >= self.dim * mpisize: raise ValueError(f"global_x {global_x} out of range [0,{self.dim * mpisize})")

        if not self.listener_running:  self.start_listener()

        target_rank = global_x // self.dim
        local_x = global_x % self.dim

        if rank == target_rank:
            # return np.take(self.local_data,indices=local_x,axis=self.axis)
            _data = np.take(self.local_data,indices=local_x,axis=self.axis)
            # MPI_print(f"Get data from self rank.{global_x}")
        else:

            # create request
            request_id = f"{rank}_{time.time()}"
            event = threading.Event()

            max_pending = 10
            with self.request_lock:
                while len(self.pending_requests) >= max_pending: time.sleep(0.01)
                self.pending_requests[request_id] = {'event': event, 'data': None}

            # send request
            # time.sleep(rank*0.003)
            comm.send(('REQUEST', request_id, global_x, local_x), dest=target_rank, tag=self.request_tag)

            # waiting request complete
            if event.wait(timeout=timeout):
                with self.request_lock:
                    _data = self.pending_requests[request_id]['data']
                    # MPI_print(f"get data from rank {target_rank}")
                    del self.pending_requests[request_id]
            else:
                with self.request_lock:
                    del self.pending_requests[request_id]
                raise TimeoutError(f"get data {global_x} out of time")
        return _data








def main(): 
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    # if str(type(comm))== "<class 'mpi4py.MPI.Intracomm'>":
    #     print("right")
    mpisize = comm.Get_size()
    rank = comm.Get_rank()
    root = (rank==0)
    data = rank
    data_gather = comm.gather(data,root=0) 
    if root:  print(data_gather)
    # array = numpy.array([0,1,2,3,4,5])  if root else None
    # MPI_pass_numarr(comm,array)
if __name__ == '__main__':
    main()
