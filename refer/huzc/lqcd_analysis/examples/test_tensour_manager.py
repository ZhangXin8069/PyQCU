import numpy 
import cupy
import sys
lqcd_analysis = "/public/home/huzhch_p/application/lqcd_analysis/"
sys.path.append(lqcd_analysis) 
import include
from include import distillation as dist
from include.MPI.include_MPI_tool import  MPI_print


eig_path   = '/public/home/huzhch_p/work/eigenField/output/beta6.20_mu-0.2770_ms-0.2400_L24x72/EigenField_50_StoutSmear_20_0.12'
conf_id    =  40000
save_eig   =  dist.Salo_eigen(50,24,24,24,72,eig_path,conf_id)
bld_ope    =  dist.BLD_Operator(save_eig,50,0)
vvv_p0     =  bld_ope.vvv( ne=10,Plist=[1,1,0],gather=0,memory=16 )
v_mg_p0    = dist.NucleonME( 1, conf_id,  save_eig,[])  # vector manege
v_mg_p0.Comm_add_VVV(vvv_p0.conj(),"SRC")
MPI_print(v_mg_p0.Comm_get_VVV(3,'SRC').shape)


##?? new version
vmg = dist.Vtensor_manager(cla="VVV",Ne=10,bld_ope=bld_ope,mom_list=[[0,0,0],[1,1,0],[0,2,0]])
vmg.build_Vtensor()
data_new = vmg.get_tensor(mom=[1,1,0],t=3,src2snk="SRC",timeout=10)
MPI_print("data_origin=",data_new[0,0,:10])

data_old = v_mg_p0.Comm_get_VVV(3,'SRC') 
MPI_print(data_old[0,0,:10])


MPI_print("difference=",numpy.max(numpy.abs(data_new - data_old)))

