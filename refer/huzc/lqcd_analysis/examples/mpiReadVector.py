from mpi4py import MPI
import numpy as np
import threading
import sys
lqcd_analysis = "/home/wsl//application/lqcd_analysis/"
sys.path.append(lqcd_analysis)

from include.MPI.include_MPI_tool import MPI_init,MPI_task_distribution,MPI_pass_numarr,MPI_slice_extract,MPI_print,Comm_data_exchange
from include import Inform_clover_U
from include import distillation as dist
from include import general as general

def main():
    #! Clover initial
    cfg_ens         = 0
    clover         = Inform_clover_U(cfg_ens)
    latt_size      = clover.size
    grid_size      = [1,1,1,8]

    confID  = 20000
    conf_id = confID
    cfg_ens =  0
    Neig = 20
    Nrv  = 20

    Gx, Gy, Gz, Gt = grid_size
    Lx, Ly, Lz, Lt = latt_size
    Lx, Ly, Lz, Lt = [Lx // Gx, Ly // Gy, Lz // Gz, Lt // Gt]

    comm,mpisize,rank = MPI_init(0)

    #! initial MPI
    comm,mpisize, rank = MPI_init()
    root = (rank==0)
    assert mpisize  == Gx*Gy*Gz*Gt
    MPI_print(clover.cfg_name)
    MPI_print(clover.size)
    cfg_name = clover.cfg_name

    eigen_vec_link  =  f"/home/wsl/work/CloverWork/CloverBlendingSystem/eigenField/output/{cfg_name}/EigenField_20_StoutSmear_20_0.12/"
    eigenField      =  dist.Salo_eigen(Neig,Lx*Gx,Ly*Gy,Lz*Gz,Lt*Gt,eigen_vec_link,conf_id)
    #!##############################################################################
    #!   for Nrv==0, the varies eigranV need to be equal to eigenField
    #!##############################################################################
    if not (Nrv ==0):
        ranV_link = f"/home/wsl/work/CloverWork/CloverBlendingSystem/randomV/output/{cfg_name}/randV_eig{Neig}_rand{Nrv}_StoutSmear_20_0.12_GaussianDIS/"
        ranV    = dist.Random_vector(
                    Nrv,Neig,
                    latt_size[0],latt_size[1],latt_size[2],latt_size[3],
                    eigenField,
                    save_path=ranV_link,
                    cfg=conf_id,
        )
        eigranV = dist.EigRan_vector( Neig = Neig,Nrv=Nrv,eigenField=eigenField,randField=ranV )
    else: eigranV = eigenField
    data_each = eigranV.load_eigenField_t( t=(1+rank*Lt)//(latt_size[3]) )  # Each process loads eigenField data for a different time slice
    print(data_each.shape)
    data_shape = (Lt,Neig+Nrv,Lz,Ly,Lx,3)

    vector_allt = np.zeros(data_shape, dtype=complex)

    for it in range(Lt):   vector_allt[it] = eigranV.load_eigenField_t( t=(it+rank*Lt) )
    print(vector_allt.shape)

    vecCommExchange = Comm_data_exchange(data = vector_allt, axis = 0)
    eigranV.InitVectorCommExchange(nw = 40)
    tList = [2,30,15,10,23]
    for t in tList:
        if root:
            vecLoad = eigranV.load_eigenField_t(t)
            print(vecLoad[10,4,5,4,:])
        beGot  = vecCommExchange.get_data(t).copy()
        beGot2 = eigranV.getVComm(t)
        MPI_print(beGot2[10,4,5,4,:])
        del beGot
    return 0



if __name__ == "__main__":
    main()