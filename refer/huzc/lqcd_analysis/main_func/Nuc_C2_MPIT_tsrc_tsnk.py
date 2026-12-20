import numpy 
import cupy
import sys
lqcd_analysis = "./lqcd_analysis/"
sys.path.append(lqcd_analysis) 

# path_PyLatticeIO = "/public/home/huzhicheng/application/PyLatticeIO/"
path_PyLatticeIO = "/public/home/huzhicheng/application/PyLatticeIO/"
sys.path.append( path_PyLatticeIO ) 

import pylatticeio as pyIO


import include
import pickle
from include import get_backend,set_backend
from include import general as general
from time import time as timer
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np
from opt_einsum import contract
from time import time as timer,time 



def main(conf_id):


    from include import get_backend,set_backend
    set_backend("cupy")
    backend = get_backend()

    from include import distillation as dist
    comm,mpisize,rank = MPI_init(1)
    root = (rank==0)

    cfg_ens  = 1
    clover = include.Inform_clover(cfg_ens)
    print(clover.cfg_name)
    print(clover.size)
    Lx, Ly, Lz, Lt = clover.size
    grid_size   =  [1,1,1,1]
    
    ne_ex_list  = [50,100,200]

    gt = grid_size[3]
    Lt = Lt//gt

    pyIO.setGrid(grid_size)


    eig_path = f"/public/home/huzhicheng/work/eigenField/output/eigenField_1000_StoutSmear_20_0.12/{clover.cfg_name}/"
    _Ne = 1000
    save_eig = dist.Salo_eigen(_Ne,Lx,Ly,Lz,int(gt*Lt),eig_path,conf_id)

    _ne = 500
    peram_path = f"/public/home/huzhicheng/work/IPV_peram/output/IPV_peram_Neig400_Nrv400_StoutSmear_20_0.12/{clover.cfg_name}/"
    # peram_save = dist.Salo_peram(_ne,_ne,Lx,Ly,Lz,int(gt*Lt),peram_path,conf_id)
    peram_save = dist.Salo_IPV_peram(400,400,Lx,Ly,Lz,int(gt*Lt),peram_path,conf_id)

    vvv_test = save_eig.vvv_load(ne=200,Px=0,Py=0,Pz=0)
    corre = dist.Corre_Dist( cfg_ens, conf_id,  save_eig,peram_save  )
    corre.add_VVV(vvv_test)

    num_ne = len(ne_ex_list)
    c2 = numpy.zeros( (num_ne,clover.size[3],clover.size[3]), dtype=complex )
    for tsrc in range(Lt*gt):

        peram_tsrc      = corre.peram.load_t(tsrc)              if root else None   #read narr
        peram_tsrc      = MPI_scatter_np(peram_tsrc,0)                  #
        print( general.get_func_name(),f":peram dimension in rank {rank}:", peram_tsrc.shape)
        peram_tsrc      = backend.asarray(peram_tsrc)

        # anti_peram_tsrc = corre.anti_peram(peram_tsrc)
        ine = -1
        for ne in ne_ex_list:
            t0 = timer()
            ine = ine + 1
            tcont_0 = timer()
            _c2 =  corre.Nuc_c2_tsnk(tsrc,peram_tsrc,ne=ne)
            tcont_f = timer()
            _c2 = MPI_gather_np( _c2, axis=0  )
            if root:
                c2[ine,tsrc] = _c2
                print(c2[ine,tsrc])
            tf = timer()
            if root:
                print(general.get_func_name(), f":calcualtion 2pt in tsrc {tsrc} for neig {ne} use time {tf-t0} secs; contraction use time {tcont_f-tcont_0 } secs"   )
                general.get_gpu_memory()
                print("\n",end="")
        # break

    if root:
        outc2path = f"./output/{clover.cfg_name}/"
        ine = -1
        for ne in ne_ex_list:
            ine = ine + 1
            outlink = general.mk_outpath(outc2path,conf_id)
            c2_file = outlink + f"C2Nuc_Px0Py0Pz0_Neig{ne}_tsrc_tsink.pkl"
            pickle.dump(c2[ine],open(c2_file,"wb"))
            print(c2[ine])
            print(general.get_func_name(), f":save c2 to [{c2_file}]" )

    return 0



if __name__ == '__main__':


    comm,mpisize,rank = MPI_init()
    import traceback
    try:
        import argparse
        parser = argparse.ArgumentParser(description='Process some integers.')
        parser.add_argument('-cfg', type=int, help='conf_id')
        args = parser.parse_args()
        main( args.cfg )
    except Exception as e:
        general.cprint(f"Error in process {rank}: {str(e)}")
        traceback.print_exc()
        comm.Abort(1)
