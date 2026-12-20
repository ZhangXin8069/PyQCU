import numpy 
import cupy
import sys
import os
import pickle
lqcd_analysis = "./lqcd_analysis/"
sys.path.append(lqcd_analysis) 

path_PyLatticeIO = "/public/home/huzhicheng/application/PyLatticeIO/"
sys.path.append( path_PyLatticeIO ) 

import pylatticeio as pyIO



import include
from include import get_backend,set_backend
from include import general as general
from time import time as timer
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np
from opt_einsum import contract
from time import time as timer,time 


def main(conf_id,gm,grid_size,Neig,Nrv):

    
    comm,mpisize,rank = MPI_init()
    root = (rank==0)
    if root:
        print(f"INFO: conf_id=={conf_id}")
        print(f"INFO: Neig=={Neig}")
        print(f"INFO: Nrv=={Nrv}")
        print(f"INFO: gm=={gm}")

    from include import get_backend,set_backend
    set_backend("cupy")
    backend = get_backend()

    from include import distillation as dist
    comm,mpisize,rank = MPI_init()
    root = (rank==0)

    general.get_gpu_memory()

    cfg_ens  = 1
    clover = include.Inform_clover(cfg_ens)
    print(clover.cfg_name)
    print(clover.size)
    Lx, Ly, Lz, Lt = clover.size
    Gx,Gy,Gz,Gt = grid_size
    
    ne_cur_max = Neig + Nrv


    gt = grid_size[3]
    Lt = Lt//gt

    pyIO.setGrid(grid_size)

    #load eigen
    eig_path = f"/public/home/huzhicheng/work/eigenField/output/eigenField_1000_StoutSmear_20_0.12/{clover.cfg_name}"
    _Ne = 1000
    save_eig = dist.Salo_eigen(_Ne,Lx,Ly,Lz,int(gt*Lt),eig_path,conf_id)

    #load random
    # randV_path = f"/public/home/huzhicheng/work/eigenField/output/randV_eig{Neig}_rand{Nrv}_StoutSmear_20_0.12/{clover.cfg_name}"
    randV_path = f"/public/home/huzhicheng/work/eigenField/output/randV_eig100_rand200_StoutSmear_20_0.12_MIX1000_200/{clover.cfg_name}"
    salo_randV = dist.Random_vector(Nrv, Neig, Lx,Ly,Lz,int(gt*Lt),save_eig,randV_path,conf_id)

    #load eig-ran
    eigranV    = dist.EigRan_vector(Neig=Neig,Nrv=Nrv,eigenField=save_eig,randField=salo_randV)

    #load parambulator
    # out_path   = f"/public/home/huzhicheng/work/IPV_peram/output/IPV_peram_Neig{Neig}_Nrv{Nrv}_StoutSmear_20_0.12/{clover.cfg_name}"
    out_path   = f"/public/home/huzhicheng/work/IPV_peram/output/IPV_peram_Neig100_Nrv200_StoutSmear_20_0.12_MIXRAND5/{clover.cfg_name}"
    peram_save = dist.Salo_IPV_peram(Neig,Nrv,Lx*Gx,Ly*Gy,Lz*Gz,Lt*Gt,out_path,conf_id)

    #define correlator
    corre = dist.Corre_Dist( cfg_ens, conf_id, eigranV,peram_save )

    ## External State Setting
    ne_ex  = 100
    Px,Py,Pz = [0,0,0]
    # vdv_src = eigranV.eigField.vdv_allt_mpi(ne_ex, -Px, -Py, -Pz, gather=0) 
    vdv_src = eigranV.eigField.vdv_load(ne_ex, -Px, -Py, -Pz) 
    corre.add_VDV(vdv_src,"SRC")
    if [Px,Py,Pz] == [0,0,0]:
        vdv_snk = vdv_src  
    else:
        vdv_snk = eigranV.eigField.vdv_load(ne_ex, Px, Py, Pz)
    corre.add_VDV(vdv_snk,"SNK")

    cfg_path = f"/public/home/huzhicheng/data/configure_HMC/{clover.cfg_name}/{clover.cfg_name}_cfg_{conf_id}.lime"
    eig_ranv = corre.eigen.load_eigenField_MPI()


    zlink_list = list(range(0,10))
    operator_list = numpy.zeros((len(zlink_list),Lt,ne_cur_max,ne_cur_max),dtype=complex)
    # print(operator_list.shape)
    for zlink in zlink_list:
        comm.Barrier()
        t_Oi = timer()
        vdzv_ori   = corre.eigen.cal_VDV_link_CUPY_MPIT(
            eig_ranv,zlink,direc="Z",gauge_field_path=cfg_path, nw=ne_cur_max,gather=0
        )
        # vdzv_ori   = corre.eigen.cal_VDV_PZ_CUPY_MPIT(
        #     eig_ranv,zlink,direc="Z",gauge_field_path=cfg_path, nw=ne_cur_max,gather=0
        # )
        comm.Barrier()
        t_Of = timer()
        if root:
            print(general.get_func_name(),f":calculate VZDV with ZLINK={zlink} using time {t_Of-t_Oi}.\n")
        operator_list[zlink] = vdzv_ori
    general.GPU_clear()

        # print( general.get_func_name(),f":vdzv dimension in rank {rank}:", vdzv.shape)

    delt = 18
    # nsrc = 100
    # nsnk = 100

    outc3path = "/public/home/huzhicheng/work/quasi-pdf_Pion_DIST/output/pion_StoutSmear_20_0.12_MIX1000_200/c3/"
    outlink = general.mk_outpath(outc3path,conf_id)

    no          = len(zlink_list)
    ne_cur_list = [Neig,Neig+Nrv]
    nc          = len(ne_cur_list)

    c3 =  numpy.zeros((no,nc,clover.size[3]), dtype=complex)  if root else None
    for tsrc in range(Lt*gt):
        tsnk =( tsrc + delt )%(gt*Lt)
        peram_tsrc      = corre.peram.load_t(tsrc)     if root else None         
        peram_tsrc2tsnk = peram_tsrc[tsnk]             if root else None   
        peram_tsrc2tsnk = comm.bcast(peram_tsrc2tsnk,root=0)
        peram_tsrc      = MPI_scatter_np(peram_tsrc,0)                  #
        # peram_tsrc      = backend.asarray(peram_tsrc)
        print( general.get_func_name(),f":peram dimension in rank {rank}:", peram_tsrc.shape )

        peram_tsnk        = corre.peram.load_t(tsnk)  if root else None 
        peram_tsnk        = MPI_scatter_np(peram_tsnk,0)                  #
        # peram_tsnk        = backend.asarray(peram_tsnk)

        print(f"peram_tsnk shape :  {peram_tsnk.shape} for produce current.")
        general.get_gpu_memory()

        comm.Barrier()

        ino = -1
        for zlink in zlink_list:
            ino = ino + 1
            ine = -1
            for ne_cur in ne_cur_list:
                ine = ine + 1
                if ne_cur >= Neig:
                    _neig = Neig
                    _nrv  = ne_cur - Neig
                else:
                    _neig  = ne_cur
                    _nrv  = 0

                if root:
                    print(general.get_func_name(),f": Case ZLINK={zlink}, Neig={_neig}, Nrv={_nrv}-----------------------------")


                ope_vdzv = operator_list[zlink]
                vdzv   = corre.eigen.add_wight(ope_vdzv , Neig=_neig, Nrv=_nrv ) 
                t0 = timer()

                tcur_conc0 = timer()
                peram_curt = corre.cur_peram_v2(ne_ex,ne_cur,ne_ex,peram_tsrc,peram_tsnk,vdzv,gcur=gm)
                tcur_concf = timer()
                comm.Barrier()
                print( general.get_func_name(),f":calculate peram_curt use time {tcur_concf-tcur_conc0} and curt dimension in rank {rank} is ", peram_curt.shape,".")

                tcont_0 = timer()
                _c3 = corre.quasiPDF_pion_MPIT(tsrc,tsnk,peram_curt,peram_tsrc2tsnk,ne=ne_ex)
                tcont_f = timer()
                _c3 = MPI_gather_np( _c3, axis=0  )

                if root:
                    c3[ino,ine] = c3[ino,ine] + numpy.roll( _c3, shift=-tsrc, axis=0)
                tf = timer()
                if root:
                    print(general.get_func_name(), f":calcualtion 3pt in tsrc {tsrc} for necur {ne_cur} use time {tf-t0} secs; contraction use time {tcont_f-tcont_0 } secs.")
            # general.get_gpu_memory()
        print("\n",end='')
        # break
    comm.Barrier()
    if root:
        ino = -1
        for zlink in zlink_list:
            ino = ino + 1
            ine = -1
            for ne_cur in ne_cur_list:
                ine = ine + 1
                if ne_cur >= Neig:
                    _neig = Neig
                    _nrv  = ne_cur - Neig
                else:
                    _neig = ne_cur
                    _nrv  = 0
                c3_file = outlink + f"C3pion_Px{Px}Py{Py}Pz{Pz}_Tsep{delt}_GM{gm}_Zlink{zlink}_Nex{ne_ex}_Neig{_neig}_Nrv{_nrv}_IPV_MIX1000_200.pkl"
                # if os.path.exists(c3_file):
                #     print(f"{c3_file} has existed! Continue")
                #     continue
                pickle.dump(c3[ino,ine],open(c3_file,"wb"))
                print(general.get_func_name(), f":save c3 to [{c3_file}]" )
                print(c3[ino,ine])
    comm.Barrier()

    print(general.get_func_name(),f": rank {rank} run successfully.")
    return 0



if __name__ == '__main__':

    comm,mpisize,rank = MPI_init()
    root = (rank==0)

    import traceback
    from include import bash2py
    try:
        import argparse
        parser = argparse.ArgumentParser(description='Process some integers.')
        parser.add_argument('-cfg',      type=int,             help='conf_id')
        parser.add_argument('-grid',     type=bash2py.IntList, help='[Gx,Gy,Gz,Gt]')
        parser.add_argument('-Neig',     type=int,             help='number for eigen_vectors')
        parser.add_argument('-Nrv',      type=int,             help='number for eigen_vectors')
        parser.add_argument('-gm',       type=int,             help='gamma matrix')
        args = parser.parse_args()

        main(conf_id=args.cfg, gm=args.gm, grid_size=args.grid,Neig=args.Neig,Nrv=args.Nrv)

    except Exception as e:
        general.cprint(f"Error in process {rank}: {str(e)}")
        traceback.print_exc()
        comm.Abort(1)
