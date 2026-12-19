import sys
lqcd_analysis = "./lqcd_analysis/"
sys.path.append(lqcd_analysis) 
import include
from include import distillation as dist
from include import general as general
# import cupy




def main(ens, conf_id,Neig,Nrv,key ):
    

    # a=cupy.array([100])
    print( general.get_func_name(), f"Neig={Neig}, Nrv={Nrv}" )
    cfg_ens=ens
    clover         = include.Inform_clover(cfg_ens)
    Lx, Ly, Lz, Lt = clover.size
    cfg_name       = clover.cfg_name
    include.set_backend("cupy")
    backend        = include.get_backend()
    
    _neig = 200
    eig_path = f"/public/home/huzhicheng/work/randomV/output/EigenField_{_neig}_StoutSmear_20_0.12/{cfg_name}/"
    save_eig = dist.Salo_eigen(
        _neig,
        Lx,Ly,Lz,Lt,
        eig_path,
        conf_id
    )
    
    outpath = general.mk_outpath("./output/",key,cfg_name)
    ran_vec = dist.Random_vector(
                Nrv,Neig,
                Lx,Ly,Lz,Lt,
                save_eig,
                save_path=outpath,
                cfg=conf_id,
              )
    ran_vec.general_random_vector_MPI()


    return 0
    

if __name__ == '__main__':
    comm,mpisize,rank =include.MPI_init()
    import traceback
    try:
        import argparse
        parser = argparse.ArgumentParser(description='Process some integers.')
        parser.add_argument('-ens',     type=int, help='conf_id')
        parser.add_argument('-cfg',     type=int, help='conf_id')
        parser.add_argument('-Neig',    type=int, help='number for eigen_vectors')
        parser.add_argument('-Nrv',     type=int, help='number for eigen_vectors')
        # parser.add_argument('-output',  type=str, help='conf_id')
        parser.add_argument('-cla',     type=str, help='name of calculation')

        args = parser.parse_args()
        print(args)
        main(ens= args.ens,conf_id = args.cfg, Neig=args.Neig, Nrv = args.Nrv,key = args.cla)

    except Exception as e:
        general.cprint(f"Error in process {rank}: {str(e)}")
        traceback.print_exc()
        comm.Abort(1)



