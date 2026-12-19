import numpy 
import cupy
import sys
# lqcd_analysis = "/home/wsl/application/lqcd_analysis/"
lqcd_analysis = "PATH_TO_LQCD_ANALYSIS" # Please replace with the actual path to lqcd_analysis
sys.path.append(lqcd_analysis) 
import include
from include import distillation as dist
from include.MPI.include_MPI_tool import  MPI_print
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np,Comm_data_exchange

comm,mpisize,rank = include.MPI_init()

lattice_shape = [24,24,24,64]
ne    = 10

Lt = lattice_shape[3]// mpisize

vvv_p0     = numpy.random.rand(Lt,ne,ne,ne) # vector vertex
MPI_print(vvv_p0.shape)
vvv_p0_comm =Comm_data_exchange(data = vvv_p0,axis = 0)

t = numpy.random.randint(0,Lt-1)

get_vvv_t = vvv_p0_comm.get_data(t)


MPI_print(get_vvv_t.shape, get_vvv_t[0,0,:10],)

