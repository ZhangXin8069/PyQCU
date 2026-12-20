# from readQIOGauge import readGaugeLime
import numpy
import include
import include.include_general as general

from opt_einsum import contract
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_print

def shift(gf, obj, direc,len):
    il = 0
    obj_c = obj
    while (il < len):
        obj_c = numpy.roll( obj_c, shift=-1, axis=1 )
        obj_c = contract("tzyxab,tzyxb->tzyxa",gf[2],obj_c)
        il=il+1
    return obj_c

def shift_3d(gf, obj, direc,_len):
    backend =include.get_backend()
    il = 0
    gf    = backend.asarray(gf)
    obj_c = backend.asarray(obj)
    if direc in  ["x","X"]:
        mu = 0
    elif direc in  ["y","Y"]:
        mu = 1
    elif direc in  ["z","Z"]:
        mu = 2
    else:
        print(general.get_func_name(),": input pameter 'direc' is wrong, please input one of \{'X','Y','Z' \}")
        raise ValueError

    if _len>0:
        while (il < abs(_len)):
            obj_c = backend.roll( obj_c, shift=-1, axis=2-mu )
            obj_c = contract("zyxab,zyxb->zyxa",gf[mu],obj_c)
            il=il+1
    elif _len<0:
        while (il < abs(_len)):
            obj_c = contract("zyxba,zyxb->zyxa", gf[mu].conj() ,obj_c)
            obj_c = backend.roll( obj_c, shift=1, axis=2-mu )
            il=il+1
    else:
        pass 
    return obj_c

def shift_T(gf, obj, direc,_len):
    backend =include.get_backend()
    il = 0
    gf    = backend.asarray(gf)
    obj_c = backend.asarray(obj)
    mu = 3

    if _len>0:
        while (il < abs(_len)):
            # obj_c = backend.roll( obj_c, shift=-1, axis=2-mu )
            obj_c = contract("zyxab,zyxb->zyxa",gf[mu],obj_c)
            il=il+1
    elif _len<0:
        while (il < abs(_len)):
            obj_c = contract("zyxba,zyxb->zyxa", gf[mu].conj() ,obj_c)
            # obj_c = backend.roll( obj_c, shift=1, axis=2-mu )
            il=il+1
    else:  pass 
    return obj_c



def shift_3d_MPIT(gf, obj, direc,_len):
    backend =include.get_backend()
    il = 0
    gf    = backend.asarray(gf)
    # print(obj.shape)
    obj_c = backend.asarray(obj)
    if direc in  ["x","X"]:
        mu = 0
    elif direc in  ["y","Y"]:
        mu = 1
    elif direc in  ["z","Z"]:
        mu = 2
    else:
        print(general.get_func_name(),": input pameter 'direc' is wrong, please input one of \{'X','Y','Z' \}")
        raise ValueError

    
    if _len>0:
        while (il < abs(_len)):
            obj_c = backend.roll( obj_c, shift=-1, axis=3-mu )
            obj_c = contract("tzyxab,tzyxb -> tzyxa",gf[mu],obj_c)
            il=il+1
    elif _len<0:
        while (il < abs(_len)):
            obj_c = contract("tzyxba,tzyxb->tzyxa", gf[mu].conj() ,obj_c)
            obj_c = backend.roll( obj_c, shift=1, axis=3-mu )
            il=il+1
    else:
        pass 

    return obj_c


def roll_MPI(local_data, direction,axis):
    """
    local_data : np.ndarray
    global_size : int
    direction : str
    return:  np.ndarray
    """
    comm,mpisize,rank = MPI_init(1)
    root = (rank==0)

    def put_data(data,axis,indices,value):
        slc              = [slice(None)] * len(data.shape)  
        slc[axis]        = indices
        data[tuple(slc)] = value

    if direction == 'forward':
        send_to   = (rank - 1) % mpisize
        recv_from = (rank + 1) % mpisize

        send_data = local_data.take(0,axis=axis,mode="raise")   
        recv_data = numpy.zeros_like(send_data)               

    elif direction == 'backward':
        send_to   = (rank + 1) % mpisize
        recv_from = (rank - 1) % mpisize

        send_data = local_data.take(-1,axis=axis,mode="raise")          
        recv_data = numpy.zeros_like(send_data) 

    else: raise ValueError(" 'forward' or 'backward' ")

    comm.Sendrecv(
        sendbuf=send_data, dest=send_to,
        recvbuf=recv_data, source=recv_from
    )

    if  direction == 'forward':
        local_data = numpy.roll(local_data, shift=-1,axis=axis)
        put_data(local_data,axis=axis,indices=-1,value=recv_data)

    elif direction == 'backward':
        local_data = numpy.roll(local_data, shift=1, axis=axis)        
        put_data(local_data,axis=axis,indices=0,value=recv_data)

    return local_data

def shift_4d_MPIT(gf, obj, direc,_len):
    backend =include.get_backend()
    il = 0
    gf    = backend.asarray(gf)
    obj_c = numpy.asarray(obj)
    if direc in  ["x","X"]:
        mu = 0
        raxis = 3
    elif direc in  ["y","Y"]:
        mu = 1
        raxis = 2
    elif direc in  ["z","Z"]:
        mu = 2
        raxis = 1
    elif direc in  ["t","T"]:
        mu = 3
        raxis = 0
    else:
        print(general.get_func_name(),": input pameter 'direc' is wrong, please input one of \{'X','Y','Z','T' \}")
        raise ValueError
    
    if _len>0:   #"forward"
        while (il < abs(_len)):
            if raxis ==0: obj_c =  roll_MPI(obj_c, "forward", axis=0)
            else:         obj_c =  numpy.roll( obj_c, shift=-1, axis=raxis )
            obj_c = contract("tzyxab,tzyxb -> tzyxa",gf[mu],backend.asarray(obj_c)).get()
            il=il+1
    elif _len<0:  #"backward"
        while (il < abs(_len)):
            obj_c = contract("tzyxba,tzyxb->tzyxa", gf[mu].conj() ,backend.asarray(obj_c)).get()
            if raxis ==0: obj_c =  roll_MPI(obj, "backward", axis=raxis)
            else:         obj_c =  numpy.roll( obj_c, shift=1, axis=raxis )
            # obj_c = backend.roll( obj_c, shift=1, axis=2-mu )
            il=il+1
    else:
        pass 

    return obj_c

