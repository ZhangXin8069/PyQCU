import numpy 
import cupy
import sys
lqcd_analysis = "/home/wsl//application/lqcd_analysis/"
sys.path.append(lqcd_analysis) 

# path_PyLatticeIO = "/public/home/huzhicheng/application/PyLatticeIO/"
path_PyLatticeIO = "/home/wsl/application/PyLatticeIO/"
sys.path.append( path_PyLatticeIO ) 

# import pylatticeio as pyIO

import include
import pickle
from include import get_backend,set_backend
from include import general as general
from time import time as timer
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_print
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np,Comm_data_exchange
from opt_einsum import contract
import time
from include.include_phys import gamma
from include import distillation as dist
from functools import partial
# import pyquda


def print_dict_structure_with_types(d, indent=0):
    for key, value in d.items():
        print("  " * indent + f"{key}: ", end="")
        if isinstance(value, dict):
            print("dict")
            print_dict_structure_with_types(value, indent + 1)
        elif isinstance(value, (list, tuple, set)):
            print(f"{type(value).__name__}[{len(value)}]")
            if value and isinstance(value[0], (dict, list, tuple, set)):  # 如果元素仍可递归
                print_dict_structure_with_types({f"[{i}]": v for i, v in enumerate(value)}, indent + 1)
        else:
            print(type(value).__name__)  

def set2list(branch):
    squenlist = []
    for pair in branch:
        a,b = pair
        squenlist+= [a,b]
    return squenlist



def passPams():
    import argparse
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument( "-opeth",      type=int,             help="this is the operator index, 0")
    parser.add_argument('-ens',          type=int,             help='ens id')
    parser.add_argument('-conf_id',       type=int,            help='conf_id')
    parser.add_argument('-grid',         type=bash2py.IntList, help='[Gx,Gy,Gz,Gt]')
    parser.add_argument('-Neig',         type=int,             help='number for eigen_vectors')
    parser.add_argument('-Nrv',          type=int,             help='number for eigen_vectors')
    parser.add_argument('-Nex',          type=int,             help='number for eigen_vectors in external state')
    parser.add_argument('-Nst',          type=int,             help='number for noise vectors in current operator')
    parser.add_argument('-tsep',         type=int,             help='number for noise vectors in current operator')
    parser.add_argument('-eig_path',     type=str,             help='path of eigen vector')
    parser.add_argument('-randV_path',   type=str,             help='path of noise vector')
    parser.add_argument('-peramL_path',  type=str,             help='Peramb of light   quark')
    parser.add_argument('-peramS_path',  type=str,             help='Peramb of strange quark')
    args = parser.parse_args()
    return args


def main( ):


    args=passPams()

    # cfg_ens,
    # conf_id,
    # grid_size,
    # Neig,
    # Nrv, 
    # Nex,
    # Nst,
    # eig_path,
    # randV_path,
    # peramL_path,
    # peramS_path,


    comm,mpisize,rank = MPI_init(1)
    root = (rank==0)

    # feynman_path = f"./feynman/Fey_total.fyfig"
    feynman_path = f"./feynman/FeynmanOPEth_{args.opeth}.fyfig"


    cb_feynman =  pickle.load(open(feynman_path,'rb'))
    MPI_print(f"load feynman figure from [{feynman_path}]")
    if root:
        print("Hadron Operator List:")
        cb_feynman.show_operator()
    vdv_mom_list = cb_feynman.get_momlist(tensor_cla="VDV")
    vvv_mom_list = cb_feynman.get_momlist(tensor_cla="VVV")

    if root: cb_feynman.show_branches()
    branches = cb_feynman.get_branches()
    comm.Barrier()
    
    # set_backend("cupy")
    set_backend("numpy")
    backend = get_backend()
    if backend==cupy:include.general.bind_gpu_auto()


    clover = include.Inform_clover_U(args.ens)
    if root:
        print(clover.cfg_name)
        print(clover.size)
        print("INFO: args.Nex=",args.Nex)
    Lx, Ly, Lz, Lt = clover.size

    gt = args.grid[3]
    Lt = Lt//gt

    # pyIO.setGrid(args.grid_size)
    # tsep = 10

    # args.NexList=[args.Nex+Nst,args.Nex+Nst]
    NexList=[args.Nex,args.Nex]
    N0,N1 = NexList

    save_eig   =  dist.Salo_eigen(args.Neig,Lx,Ly,Lz,int(gt*Lt),args.eig_path,args.conf_id)
    salo_randV =  dist.Random_vector(args.Nrv, args.Neig, Lx,Ly,Lz,int(gt*Lt),save_eig,args.randV_path,args.conf_id)
    eigranV    =  dist.EigRan_vector(Neig=args.Neig,Nrv=args.Nrv,eigenField=save_eig,randField=salo_randV)
    bld_ope    =  dist.BLD_Operator(eigranV,args.Neig,args.Nrv)


    
    vvv_mg = dist.Vtensor_manager(cla="VVV",Ne=args.Nex, bld_ope=bld_ope,mom_list=vvv_mom_list)
    vvv_mg.build_Vtensor()
    vdv_mg = dist.Vtensor_manager(cla="VDV",Ne=args.Nex, bld_ope=bld_ope,mom_list=vdv_mom_list)
    vdv_mg.build_Vtensor()

    get_VVV_nodes={
        0: partial(vvv_mg.get_tensor,src2snk="SRC"),
        1: partial(vvv_mg.get_tensor,src2snk="SNK")
    }
    get_VDV_nodes={
        0: partial(vdv_mg.get_tensor,src2snk="SRC"),
        1: partial(vdv_mg.get_tensor,src2snk="SNK")
    }

    include.general.get_memory()
    comm.Barrier()
    #! load perambulator
    peramL_save = dist.Salo_IPV_peram(args.Neig,args.Nrv,Lx,Ly,Lz,int(gt*Lt),args.peramL_path,args.conf_id)
    peramL_save.load_allT_MPI(nw=max(NexList))
    include.general.get_memory()
    func_get_data_L = partial(peramL_save.com_get_peram,timeout=30) 

    peramS_save = dist.Salo_IPV_peram(args.Neig,args.Nrv,Lx,Ly,Lz,int(gt*Lt),args.peramS_path,args.conf_id)
    peramS_save.load_allT_MPI(nw=max(NexList))

    include.general.get_memory()
    func_get_data_S = partial(peramS_save.com_get_peram,timeout=30) 

    ii = -1
    for it in range(Lt):                            #!tsrc loop
        tsrc = (rank*Lt + it)%(gt*Lt)
        for delt in range(0,args.tsep+1):                #!tsnk loop
            ii +=1
            tsnk= (tsrc+delt)%(gt*Lt)

            auto_cal = include.Contract_BLD(nodes=[0,1],NexList=NexList)
            if root: print(f"tsrc = {tsrc},tsnk={tsnk}")
            tlist    = [tsrc,tsnk]
            
            auto_cal.add_perambulator_auto(func_get_data_L,'u',tlist)
            auto_cal.add_perambulator_auto(func_get_data_L,'d',tlist)
            auto_cal.add_perambulator_auto(func_get_data_S,'s',tlist)

            if root and ii ==0 : auto_cal.check_peram()
            def add_ope_auto():
                for k in cb_feynman.tensor_set.keys():
                    _dir =  cb_feynman.tensor_set[k]
                    _gm  =  cb_feynman.gamma_set[k]
                    ope_name = _dir['hadron']+"_"+_dir['TensorClass']+"_mom"+str(_dir['mom'])+"_"+_dir['src2snk']
                    # auto_cal.add_operator( ope,  vvv_mg.get_tensor(mom=[0,0,0], t=tsrc,src2snk="SRC"),  'Au1Ad2Au3',   t=0)
                    node = _dir['node']
                    t    = tlist[ _dir['node'] ]
                    if _dir['TensorClass'] == "VDV":
                        auto_cal.add_operator( 
                            ope_name, 
                            get_VDV_nodes[node]( t=t, mom=_dir['mom'] ),
                            k,   
                            t=node  
                        )
                    elif _dir['TensorClass'] == "VVV":
                        auto_cal.add_operator( 
                            ope_name, 
                            get_VVV_nodes[node]( t=t, mom=_dir['mom'] ),
                            k,   
                            t=node  
                        )
                    auto_cal.add_dirac_contract(_gm[0],gamma(_gm[1]))
                if root: auto_cal.check_operator()
                return  None
            add_ope_auto()

            tcont_0 = timer()
            if ii ==  0:
                _re = {  }
                for ib in branches: 
                    sqlist = set2list(ib)
                    _cc = auto_cal.contract_by_indices(sqlist,memory=16)
                    # exit()
                    _re[ib] = numpy.zeros(_cc.shape + (args.tsep+1,Lt,), dtype=complex)
                    _re[ib][...,delt,it] = _cc
            else:   
                for ib in branches: 
                    sqlist = set2list(ib)
                    _re[ib][...,delt,it] = auto_cal.contract_by_indices(sqlist,memory=16)
            del auto_cal
            tcont_f = timer()
            MPI_print(general.get_func_name(), f":Contraction {len(branches)} figures in tsrc {tsrc} use time {tcont_f-tcont_0 } secs"   )
        if backend==cupy: include.general.get_gpu_memory()
        include.general.get_memory()
    #! gather data
    comm.Barrier()

    result = {}
    for ib in branches:  result[ib] = MPI_gather_np( _re[ib], axis=-1  )

    #! save data
    if root:
        outlink   = general.mk_outpath('output',clover.cfg_bfn,f"OPETH_{args.opeth}",args.conf_id)
        c2_file   = outlink + f"Sigma_C2_Components_OPETH{args.opeth}_Nex{args.Nex}_tsep{args.tsep}.pkl"
        pickle.dump(result,open(c2_file,"wb"))
        print(f":save c2 to [{c2_file}]" )
    # peramS_save.close_comm()

    return 0



if __name__ == '__main__':
    comm,mpisize,rank = MPI_init()
    import traceback
    from include import bash2py
    try:
        main()
        # main(
        #     cfg_ens=args.ens, conf_id=args.cfg, 
        #     grid_size=args.grid,
        #     Neig=args.Neig,Nrv=args.Nrv, Nex = args.Nex, Nst = args.Nst,
        #     eig_path=args.eig_path,
        #     randV_path=args.randV_path,
        #     peramL_path=args.peramL_path,
        #     peramS_path=args.peramS_path,
        # )
        comm.Barrier()
        comm.Abort(0)
    except Exception as e:
        general.cprint(f"Error in process {rank}: {str(e)}")
        traceback.print_exc()
        comm.Abort(1)
