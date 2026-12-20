import numpy 
import cupy
import sys
import os
import pickle
lqcd_analysis = "./lqcd_analysis/"
sys.path.append(lqcd_analysis) 

path_PyLatticeIO = "/public/home/huzhch_p/application/PyLatticeIO/"
sys.path.append( path_PyLatticeIO ) 

import pylatticeio as pyIO



import include
from include import get_backend,set_backend
from include import general as general
import EasyDist_extent  as ED_ext
from time import time as timer
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np
from opt_einsum import contract
from time import time as timer,time 


def main(cfg_ens,conf_id,grid_size,Nex,Neig,Nrv,tsep,gmList,zlinkMax):

    tstart = timer() 
    comm,mpisize,rank = MPI_init()
    root = (rank==0)

    if root:
        print(f"INFO: conf_id=={conf_id}")
        print(f"INFO: Nex=={Nex}")
        print(f"INFO: Neig=={Neig}")
        print(f"INFO: Nrv=={Nrv}")
        print(f"INFO: gm=={gmList}")
        print(f"INFO: zlinkMax=={zlinkMax}")

    from include import get_backend,set_backend
    set_backend("cupy")
    backend = get_backend()

    from include import distillation as dist
    comm,mpisize,rank = MPI_init()
    root = (rank==0)

    general.get_gpu_memory()

    clover = include.Inform_clover(cfg_ens)
    print(clover.cfg_name)
    print(clover.size)
    Lx, Ly, Lz, Lt = clover.size
    Gx,Gy,Gz,Gt = grid_size

    if gmList==[-1]:
        gmList = list(range(16))
    for gm in gmList:
        if gm<0 or gm>=16:
            raise ValueError("gm must need [0 <= gm < 16]")
    
    ne_cur_list = [Neig,Neig+100,Neig+200,Neig+400,Neig+Nrv]
    # ne_cur_list = [Neig]
    ne_cur_max  = max(ne_cur_list)


    gt = grid_size[3]
    Lt = Lt//gt

    pyIO.setGrid(grid_size)

    #load eigen
    # _Ne = 200
    # eig_path = f"/public/home/huzhicheng/work/eigenField/output/eigenField_1000_StoutSmear_20_0.12/{clover.cfg_name}"
    _Ne = Neig
    eig_path = f"/public/home/huzhch_p/work/eigenField/output//{clover.cfg_name}/EigenField_{_Ne}_StoutSmear_20_0.12"
    save_eig = dist.Salo_eigen(_Ne,Lx,Ly,Lz,int(gt*Lt),eig_path,conf_id)

    #load random
    randV_path = f"/public/home/huzhch_p/work/randomV/output/{clover.cfg_name}/randV_eig{Neig}_rand{Nrv}_StoutSmear_20_0.12/"
    salo_randV = dist.Random_vector(Nrv, Neig, Lx,Ly,Lz,int(gt*Lt),save_eig,randV_path,conf_id)

    #load eig-ran
    eigranV    = dist.EigRan_vector(Neig=Neig,Nrv=Nrv,eigenField=save_eig,randField=salo_randV)

    #load parambulator
    out_path   = f"/public/home/huzhch_p/work/IPV_peram/output/{clover.cfg_name}/IPV_peram_Neig200_Nrv600_StoutSmear_20_0.12_Precise_1e-7_qm-0.2770/"
    peram_save = dist.Salo_IPV_peram(Neig,Nrv,Lx*Gx,Ly*Gy,Lz*Gz,Lt*Gt,out_path,conf_id)

    #define correlator
    corre = dist.Corre_Dist( cfg_ens, conf_id, eigranV,peram_save )

    ## External State Setting
    ne_ex    = Nex
    Px,Py,Pz = [0,0,0]
    vvv_test = save_eig.vvv_load(ne=ne_ex,Px=0,Py=0,Pz=0,losa=1)
    corre.add_VVV(vvv_test)

    eig_ranv = corre.eigen.load_eigenField_MPI()
    general.get_memory(open_print=1)

    zlink_list = list(range(0,zlinkMax+1))
    operator_list = numpy.zeros((len(zlink_list),Lt,ne_cur_max,ne_cur_max),dtype=complex)

    cfg_path       = f"/public/home/huzhch_p/data/public_cfg/{clover.cfg_name}/{clover.cfg_name}_cfg_{conf_id}.lime"
    gauge          = ED_ext.Gauge_PYQUDA(cfg_path,grid_size)
    gauge_data     = gauge.smearHYP()

    for zlink in zlink_list:
        comm.Barrier()
        t_Oi = timer()
        vdzv_ori   = corre.eigen.cal_VDV_link_CUPY_MPIT(
            eig_ranv,zlink,direc="Z",gauge_field=gauge_data, nw=ne_cur_max,gather=0
        )
        comm.Barrier()
        t_Of = timer()
        if root:
            print(general.get_func_name(),f":calculate VZDV with ZLINK={zlink} using time {t_Of-t_Oi}.\n")
        operator_list[zlink] = vdzv_ori
    general.GPU_clear()

    delt = tsep
    # outc3path = "/public/home/huzhicheng/work/quasi-pdf_Nuc_DIST/output/Nuc_StoutSmear_20_0.12/c3/"
    # outc3path = "/public/home/huzhicheng/work/quasi-pdf_Nuc_DIST/output/Nuc_StoutSmear_20_0.12/c3/"
    # outc3path = "/public/home/huzhicheng/work/quasi-pdf_Nuc_DIST/output/QuasiPDFNuc_ZlinkStoutSmear_20_0.12/"
    # outc3path = f"/public/home/huzhicheng/work/quasi-pdf_Nuc_DIST/output/QuasiPDFNuc_ZlinkStoutSmear_{stout_step}_{stout_rho}/"
    outc3path = f"/public/home/huzhch_p/work/quasiPDF_Nuc_BLD/output/"
    outlink   = general.mk_outpath(outc3path,clover.cfg_name,'QuasiPDFNuc_HYPSM_Zlink',conf_id)

    no          = len(zlink_list)
    nc          = len(ne_cur_list)
    n_gm        = len(gmList)

    c3 =  numpy.zeros((2,no,nc,n_gm,clover.size[3]), dtype=complex)  if root else None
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

                ig = -1
                for gm in gmList:
                    ig = ig + 1

                    if root:
                        print(general.get_func_name(),f": Case ZLINK={zlink},GammaMaxrix={gm} Neig={_neig}, Nrv={_nrv}-----------------------------")


                    ope_vdzv = operator_list[zlink]
                    vdzv   = corre.eigen.add_wight(ope_vdzv , Neig=_neig, Nrv=_nrv ) 
                    t0 = timer()

                    tcur_conc0 = timer()
                    peram_curt = corre.cur_peram_v2(ne_ex,ne_cur,ne_ex,peram_tsrc,peram_tsnk,vdzv,gcur=gm)
                    tcur_concf = timer()
                    comm.Barrier()
                    print( general.get_func_name(),f":calculate peram_curt use time {tcur_concf-tcur_conc0} and curt dimension in rank {rank} is ", peram_curt.shape,".")

                    tcont_0 = timer()

                    _c3_d = corre.Nuc_c3_MPIT(tsrc,delt,peram_tsrc2tsnk,peram_curt,nex=ne_ex)
                    _c3_d = MPI_gather_np( _c3_d, axis=0  )

                    if root:
                        c3[0,ino,ine,ig] = c3[0,ino,ine,ig] + numpy.roll( _c3_d, shift=-tsrc, axis=0)

                    _c3_u = corre.Nuc_Uquark_c3_MPIT(tsrc,delt,peram_tsrc2tsnk,peram_curt,nex=ne_ex)
                    _c3_u = MPI_gather_np( _c3_u, axis=0  )
                    tcont_f = timer()
                    if root:
                        c3[1,ino,ine,ig] = c3[1,ino,ine,ig] + numpy.roll( _c3_u, shift=-tsrc, axis=0)
                    tf = timer()
                    if root:
                        print(general.get_func_name(), f":calcualtion 3pt in tsrc {tsrc} for necur {ne_cur} use time {tf-t0} secs; contraction use time {tcont_f-tcont_0 } secs.")
            # general.get_gpu_memory()
        print("\n",end='')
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

                ig = -1
                for gm in gmList:
                    ig = ig + 1
                    # for gm in gmList:
                    # c3_file = outlink + f"C3Nuc-D_Px{Px}Py{Py}Pz{Pz}_Tsep{delt}_GM{gm}_StoutSM_{stout_step}_{stout_rho}_Zlink{zlink}_Nex{ne_ex}_Neig{_neig}_Nrv{_nrv}_IPV.pkl"
                    # if os.path.exists(c3_file):
                    #     print(f"{c3_file} has existed! Continue")
                    #     continue
                    c3_file = outlink + f"C3Nuc-D_Px{Px}Py{Py}Pz{Pz}_Tsep{delt}_GM{gm}_HYPSM_Zlink{zlink}_Nex{ne_ex}_Neig{_neig}_Nrv{_nrv}_IPV.pkl"
                    pickle.dump(c3[0,ino,ine,ig],open(c3_file,"wb"))
                    print(general.get_func_name(), f":save c3 to [{c3_file}]" )
                    print(c3[0,ino,ine,ig])

                    c3_file = outlink + f"C3Nuc-U_Px{Px}Py{Py}Pz{Pz}_Tsep{delt}_GM{gm}_HYPSM_Zlink{zlink}_Nex{ne_ex}_Neig{_neig}_Nrv{_nrv}_IPV.pkl"
                    pickle.dump(c3[1,ino,ine,ig],open(c3_file,"wb"))

                    print(general.get_func_name(), f":save c3 to [{c3_file}]" )
                    print(c3[1,ino,ine,ig])
    comm.Barrier()

    tend = timer() 
    print(general.get_func_name(),f": End all calculation with time {tend-tstart} secs.")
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
        parser.add_argument('-ens',          type=int,             help='conf_id')
        parser.add_argument('-cfg',          type=int,             help='conf_id')
        parser.add_argument('-grid',         type=bash2py.IntList, help='[Gx,Gy,Gz,Gt]')
        parser.add_argument('-Nex',          type=int,             help='number for eigen_vectors')
        parser.add_argument('-Neig',         type=int,             help='number for eigen_vectors')
        parser.add_argument('-Nrv',          type=int,             help='number for eigen_vectors')
        parser.add_argument('-tsep',         type=int,             help='tsep')
        parser.add_argument('-gmList',       type=bash2py.IntList, help='gamma matrix list')
        parser.add_argument('-linkMax',      type=int,             help='length of link max')
        args = parser.parse_args()

        main(
            cfg_ens=args.ens,
            conf_id=args.cfg, grid_size=args.grid,
            Nex=args.Nex,Neig=args.Neig,Nrv=args.Nrv,
            tsep=args.tsep,
            gmList=args.gmList,
            zlinkMax=args.linkMax,
        )

    except Exception as e:
        general.cprint(f"Error in process {rank}: {str(e)}")
        traceback.print_exc()
        comm.Abort(1)
