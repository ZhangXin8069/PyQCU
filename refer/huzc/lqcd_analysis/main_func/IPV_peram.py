import os 
import sys
# from mpi4py import MPI

easy_dist = "./EasyDistillation/"
sys.path.append(easy_dist) 
lqcd_analysis = "./lqcd_analysis/"
sys.path.append(lqcd_analysis) 
import include
from include import MPI_init,MPI_gather_np
from include import distillation as dist

from time import perf_counter
from timeit import default_timer as timer
from lattice import GaugeFieldIldg, EigenvectorNpy, EigenvectorGenerator, Nc, Nd
from lattice import set_backend, get_backend, check_QUDA
from lattice import PerambulatorGenerator, PerambulatorNpy
from pyquda import enum_quda, getMPIRank
from pyquda.core import gatherLattice
import numpy as np,numpy

from include import distillation as dist
from include import general as general
import EasyDist_extent  as ED_ext
from opt_einsum import contract

def main(grid_size,Neig,Nrv,conf_id,vI0,quark_mass):
    import cupy as cp

    _ne = 200
    comm,mpisize, rank = MPI_init()

    cfg_ens  = 6
    clover = include.Inform_clover(cfg_ens)
    print(clover.cfg_name)
    print(clover.size)

    root = (rank==0)

    # check and init PyQuda & MPI
    if not check_QUDA(grid_size=grid_size, backend="cupy", resource_path=None): 
        raise ImportError("Please install PyQuda")


    Ns = 4
    Nc = 3
    latt_size = clover.size
    Lx, Ly, Lz, Lt = latt_size
    Gx, Gy, Gz, Gt = grid_size
    Lx, Ly, Lz, Lt = [Lx // Gx, Ly // Gy, Lz // Gz, Lt // Gt]
    
    set_backend("cupy")
    backend = get_backend()
    
    from lattice import GaugeFieldIldg, EigenvectorNpy, Nc, Nd
    cfg_name = clover.cfg_name
    if root:
        print(general.get_func_name(),":cfg_name:",cfg_name)
    # cfg_path = f"/public/home/huzhch_p/data/public_cfg/{cfg_name}/"
    cfg_path = f"/public/home/chenchen/configuration/{cfg_name}/"
    # out_path = f"./output/peram_{_ne}x{_ne}/"
    out_path = f"./output/IPV_peram_Neig{Neig}_Nrv{Nrv}_StoutSmear_20_0.12/"
    if root:
        out_path = general.mk_outpath(out_path , cfg_name)
    comm.Barrier()
    if not root: 
        out_path = general.mk_outpath(out_path , cfg_name)
    print(out_path)

    gauge_field = GaugeFieldIldg(
        f"{cfg_path}/{cfg_name}_cfg_", ".lime", [Gt*Lt, Gz*Lz, Gy*Ly, Gx*Lx, Nd, Nc, Nc]
    )

    _neig = 200
    # eigen_vec_link = f"/public/home/huzhicheng/work/eigenField/output/eigenField_{Ne_eig}/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
    eigen_vec_link = f"/public/home/huzhicheng/work/eigenField/output/EigenField_{_neig}_StoutSmear_20_0.12/{cfg_name}"
    eigenField     = dist.Salo_eigen(
        _neig,Lx*Gx,Ly*Gy,Lz*Gz,Lt*Gt,eigen_vec_link,conf_id
    )

    # peram_save = dist.Salo_peram(_ne,_ne,Lx*Gx,Ly*Gy,Lz*Gz,Lt*Gt,out_path,conf_id)
    peram_save = dist.Salo_IPV_peram(Neig,Nrv,Lx*Gx,Ly*Gy,Lz*Gz,Lt*Gt,out_path,conf_id)


    # Neig = _nsnk
    # _neig = 200
    # _nrv  = 400
    ranV_link = f"/public/home/huzhicheng/work/eigenField/output/randV_eig{Neig}_rand{Nrv}_StoutSmear_20_0.12/{cfg_name}/"
    ranV = dist.Random_vector(
                    Nrv,Neig,
                    latt_size[0],latt_size[1],latt_size[2],latt_size[3],
                    eigenField,
                    save_path=ranV_link,
                    cfg=conf_id,
            )

    eigranV = dist.EigRan_vector(
        Neig = Neig,Nrv=Nrv,eigenField=eigenField,randField=ranV
    )

    # data_eigranV = eigranV.load_eigenField_t(0)
    # data_eigranV = eigranV.load_eigenField_MPI(0)
    # print(data_eigranV.shape)
    # exit()


    # perambulator = ED_ext.Peram_v2(
    #     latt_size=latt_size,
    #     gauge_field=gauge_field,
    #     eigenvector=eigenField,
    #     mass=-0.2770,
    #     tol=1e-9,
    #     maxiter=5000,
    #     xi_0=1.0,
    #     nu=1.0,
    #     clover_coeff_t=1.160920226 ,
    #     clover_coeff_r=1.160920226 ,
    #     t_boundary=-1,  # for this test lattice, use t_boundary=-1
    #     multigrid=False
    # )                                       # arbitrary dirac parameters
    clover = vI0**(-3)
    perambulator = ED_ext.Peram_v2(
            latt_size=latt_size,
            gauge_field=gauge_field,
            eigenvector=eigranV,
            mass=quark_mass,
            tol=1e-9,
            maxiter=5000,
            xi_0=1.0,
            nu=1.0,
            clover_coeff_t=clover,    #1.160920226 
            clover_coeff_r=clover,    #1.160920226 ,
            t_boundary=-1,  # for this test lattice, use t_boundary=-1
            multigrid=[ [4,4,4,3], [4,4,4,2] ]
        )


        
    perambulator.dirac.invert_param.verbosity = enum_quda.QudaVerbosity.QUDA_SUMMARIZE
    # peramb = numpy.zeros((Lt, Ns, Ns, _ne, _ne), "<c16")
    # perambulator.load(conf_id,_ne)
    perambulator.load_gaugeF(conf_id)
    perambulator.load_eigV()
    perambulator.stout_smear(1,0.125,4)
    comm.Barrier()

    # for t in tlist: # Lt * Gt
    for t in range(Lt * Gt): # Lt * Gt

        if peram_save.exist_t(t):
            print("peram in tsrc has existed! exit. ")
            continue
            # exit(0)

        if root:
            t0 = timer()
        peramb_t    = (perambulator.calc(t).get())
        # peramb_h  = gatherLattice(peramb, axes = [0, -1, -1, -1], reduce_op="sum", root=0)
        peramb_t    = MPI_gather_np(peramb_t,axis=0)
        if root:
            peram_save.save_t(peramb_t,t)
            # numpy.save(f"peram_test", peramb_h)
            print(f'******************************************complete trsc task {t} with {timer() - t0} secs%d******************************************\n\n')
        # break
    
    perambulator.dirac.destroy()

    return 0
    
if __name__ == '__main__':

    comm,mpisize, rank = MPI_init()

    from include import bash2py
    import traceback
    try:

        import argparse
        parser = argparse.ArgumentParser(description='Process some integers.')
        parser.add_argument('-grid',     type=bash2py.IntList, help='[Gx,Gy,Gz,Gt]')
        parser.add_argument('-Neig',     type=int,             help='number for eigen_vectors')
        parser.add_argument('-Nrv',      type=int,             help='number for eigen_vectors')
        parser.add_argument('-cfg',      type=int,             help='conf_id')
        parser.add_argument('-vI0',      type=float,           help='vI0')
        parser.add_argument('-qm',       type=float,           help='quark mass')
        # parser.add_argument('-cla',    type=str,             help='name of calculation')

        args = parser.parse_args()
        # print(args)
        main( args.grid, args.Neig,args.Nrv, args.cfg,args.vI0,args.qm)
        print("Main Running Successfully!!!")

    except Exception as e:
        general.cprint(f"Error in process {rank}: {str(e)}")
        traceback.print_exc()
        comm.Abort(1)
