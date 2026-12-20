import sys
lqcd_analysis = "../"
sys.path.append(lqcd_analysis) 

import include
from mpi4py import MPI
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_print
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np
import os
import cupy as cp




comm,mpisize,rank = MPI_init(1)
include.set_backend('cupy')
include.general.bind_gpu_auto()

dim = rank + 1
data = cp.zeros((dim*30,dim*50,dim*100))
include.general.get_gpu_memory()

