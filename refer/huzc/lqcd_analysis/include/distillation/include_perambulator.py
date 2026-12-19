import os
import sys

from opt_einsum import contract
import numpy as np,numpy
from include import include_general as general
from time import perf_counter
from timeit import default_timer as timer
# from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_print,
from include import MPI_init,MPI_gather_np
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_slice_extract,MPI_print,Comm_data_exchange
import pickle


class Salo_peram():
    def __init__( self,ne_snk,ne_src,nx,ny,nz,nt, save_path,cfg,status="r" ):
        from mpi4py import MPI
        from mpi4py.util import pkl5

        # comm = MPI.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        rank = comm.Get_rank()
        root = (rank==0)
        mpisize = comm.Get_size()
        
        self.size  = [nx,ny,nz,nt]
        self.NeSrc = ne_src
        self.NeSnk = ne_snk
        self.status = status



        if (root and self.status=="w"): save_link  = general.mk_outpath(save_path,cfg)
        else:                           save_link  = f"{save_path}/{cfg}/"
        comm.Barrier()

        self.rshp       =  ( self.size[3], 4, 4, self.NeSnk,self.NeSrc)                 #[Ntsk,spin,spin,NeSnk,NeSrc]
        self.rshp_allt  =  ( self.size[3],self.size[3],4,4,self.NeSnk,self.NeSrc )      #[Ntnk,Ntsc,spin,spin,NeSnk,NeSrc]
        self.peram_pathes =  [ f"{save_link}/perams_cfg{cfg}_tsrc{t}_NeSnk{self.NeSnk}xNeSrc{self.NeSrc}.pkl" for t in range(nt)]

    def save_t(self,inp_peram,t):
        """
           The function is use to save perambulator to file. 
           You should give us shape of numpy array data as  [Ntsk,NeSnk,NeSrc,spin,spin].
        """
        # rshp = [ self.size[3],4,4,self.NeSnk,self.NeSrc]                     #[Ntsk,NeSnk,NeSrc,spin,spin]
        if ( inp_peram.shape != self.rshp ):                                       #[Ne,z,y,x,Nc,2]
            print(general.get_func_name(),":", f"eigen_fields has wrong dimensions.{self.rshp}  required, not", inp_peram.shape,".")
            raise TypeError
        
        # inp_peram = np.concatenate( (  np.real(inp_peram).reshape(self.rshp+(1,)), np.imag(inp_peram).reshape(self.rshp+(1,))  ), axis=5 ) 
        # inp_peram.tofile(self.peram_pathes[t])
        pickle.dump( inp_peram,open(self.peram_pathes[t],'wb') )
        print(general.get_func_name(),f":save perambulator to [{self.peram_pathes[t]}]")
        return 0 

    # def load_eigenField_t(self,t:int, ne=-1):
    def exist_t(self,t:int):
        import os
        return os.path.exists(self.peram_pathes[t])


    def load_t(self,t:int):
        t0 = timer()
        # peram  = pickle.load(open(self.peram_pathes[t],'rb'))[...,:nw,:nw]
        peram  = pickle.load(open(self.peram_pathes[t],'rb'))
        print(f": load data of timeslice {t} from [{self.peram_pathes[t]}] with time {timer()-t0} secs.")
        return peram 

    def load_all(self):
        t0 = timer()
        # peram_allt = numpy.zeros(( int(num) for num in self.rshp_allt),dtype=complex)
        peram_allt = numpy.zeros(( self.size[3],self.size[3],4,4,self.NeSnk,self.NeSrc ),dtype=complex)
        for t in range(self.size[3]):
            print(general.get_func_name(),f": load data of timeslice {t}")
            peram_allt[:,t,...] = self.load_t(t)
        tf = timer()
        print(general.get_func_name(),f":return perambulator with shape [NtSnk,Ntsrc,spin,spin,NeSnk,NeSrc]={peram_allt.shape} with {tf-t0} secs!")
        return  peram_allt


    def load_all_MPI(self, gather=0):
        from mpi4py import MPI
        from mpi4py.util import pkl5
        comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        rank = comm.Get_rank()
        root = (rank==0)
        mpisize = comm.Get_size()
        if root:
            t0 = timer()

        Nt = self.size[3]
        loc_task_list = MPI_task_distribution(Nt,mpisize, rank)
        _nt = len(loc_task_list)    #the number of tslice in this prosess

        # peram_allt = numpy.zeros( (ne, _nt, self.size[2], self.size[1], self.size[0],3),dtype=complex)
        peram_allt = numpy.zeros( ( self.size[3],_nt,4,4,self.NeSnk,self.NeSrc ),dtype=complex)
        it = -1
        for t in loc_task_list:
            it = it+1
            # print(general.get_func_name(),f": load data of timeslice {t}")
            peram_allt[:,it,...] = self.load_t(t)
        comm.Barrier()
        if gather==1:
            if rank == 0:
                for process in range(1, mpisize):
                    peram_allt = np.concatenate( (peram_allt, comm.recv(source=process, tag=159)),axis=1)
            else:
                comm.send(peram_allt,dest=0,tag=159)
                peram_allt = None
        if root:
            tf=timer()
            # print(general.get_func_name(),f":return Eigen-Field with shape [Ne,Nt,Nz,Ny,Nx,Nc]={eigField_allt.shape} with {tf-t0} secs!")
            print(general.get_func_name(),f":return perambulator with shape [NtSnk,Ntsrc,spin,spin,NeSnk,NeSrc]={peram_allt.shape} with {tf-t0} secs!")
        comm.Barrier()
        return peram_allt

    def load_allT_MPI(self, nw=100,gather=0,):
        # from mpi4py import MPI
        # from mpi4py.util import pkl5

        comm,mpisize,rank = MPI_init(1)
        # comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        # rank = comm.Get_rank()
        # root = (rank==0)
        # mpisize = comm.Get_size()
        self.nw = nw

        t0 = timer()

        Nt  = self.size[3]
        _nt = Nt//mpisize 
        Lt  = Nt//mpisize 

        peram_allt = numpy.zeros( (_nt, self.size[3], 4,4, self.nw,self.nw ),dtype=complex)
        for t in range(_nt): 
            t_g = t + rank*Lt
            peram_allt[t,...] = self.load_t(t_g)[...,:nw,:nw]                   #[Ntsrc,Ntsk,spin,spin,NeSnk,NeSrc]
            comm.Barrier()
        # peram_allt = peram_allt.transpose(1,0,2,3,4,5)                        #[Ntsrc,Ntsnk,spin,spin,NeSnk,NeSrc]
        peram_allt = peram_allt.reshape(_nt*self.size[3],4,4,self.nw,self.nw)   #[Ntsrc,Ntsk,spin,spin,NeSnk,NeSrc]

        tf=timer()
        MPI_print(f": Load perambulator with shape [Lt*NtSnk,spin,spin,NeSnk,NeSrc]={peram_allt.shape} with {tf-t0} secs!")
        comm.Barrier()
        self.peram_allt = Comm_data_exchange(data=peram_allt,axis=0)
        self.peram_allt.start_listener()
        return 0

    def com_get_peram(self,tsrc:int,tsnk:int,timeout=10):
        comm,mpisize,rank = MPI_init(1)
        tsrc = tsrc % self.size[3]
        tsnk = tsnk % self.size[3]
        global_x = tsrc*self.size[3]+ tsnk
        data = self.peram_allt.get_data(global_x,timeout=timeout)
        return data 
    
    def close_comm(self):
        self.peram_allt.stop_listener()
        return 0


class Salo_peram_ranV(Salo_peram):
    def __init__( self,Nrv,ne_snk,ne_src,nx,ny,nz,nt, save_path,cfg,status="r" ):
        from mpi4py import MPI
        from mpi4py.util import pkl5

        # comm = MPI.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        rank = comm.Get_rank()
        root = (rank==0)
        mpisize = comm.Get_size()
        
        self.size  = [nx,ny,nz,nt]
        self.NeSrc = ne_src
        self.NeSnk = ne_snk
        self.Nrv   =  Nrv
        self.status = status    

        if (root and self.status=="w"): save_link  = general.mk_outpath(save_path,cfg)
        else:                           save_link  = f"{save_path}/{cfg}/"

        comm.Barrier()

        self.rshp       =  ( self.size[3], 4, 4, self.Nrv,self.NeSrc)                    #[Ntsk,NeSnk,NeSrc,spin,spin]
        self.rshp_allt  =  ( self.size[3],self.size[3],4,4,self.Nrv,self.NeSrc )                     #[Ntsk,NeSnk,NeSrc,spin,spin]
        self.peram_pathes =  [ f"{save_link}/perams_ranV_cfg{cfg}_tsrc{t}_Nrv{self.Nrv}xNeSnk{self.NeSnk}xNeSrc{self.NeSrc}.pkl" for t in range(nt)]
        

class Salo_IPV_peram(Salo_peram):
    def __init__( self,Neig,Nrv,nx,ny,nz,nt, save_path,cfg,status="r" ):
        """
            Impoved(IPV) perambulator include Neig eigen-vectors and Nrv random vectors.
            In the source and sink, we both have (Neig+Nrv) vectors.
        """
        from mpi4py import MPI
        from mpi4py.util import pkl5

        # comm = MPI.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        rank = comm.Get_rank()
        root = (rank==0)
        mpisize = comm.Get_size()
        
        self.Neig  = Neig
        self.Nrv   = Nrv
        self.size  = [nx,ny,nz,nt]
        self.Nsrc  = Neig + Nrv
        self.Nsnk  = Neig + Nrv
        self.NeSrc = Neig + Nrv
        self.NeSnk = Neig + Nrv
        self.status = status


        if (root and self.status=="w"): save_link  = general.mk_outpath(save_path,cfg)
        else:                           save_link  = f"{save_path}/{cfg}/"
        comm.Barrier()

        self.rshp         =  ( self.size[3], 4, 4, self.Nsnk,self.Nsrc)                                #[Ntsk,NeSnk,NeSrc,spin,spin]
        self.rshp_allt    =  ( self.size[3],self.size[3],4,4,self.Nsnk,self.Nsrc )                     #[Ntsk,NeSnk,NeSrc,spin,spin]
        self.peram_pathes =  [ f"{save_link}/IPV_perams_cfg{cfg}_tsrc{t}_Neig{self.Neig}_Nrv{self.Nrv}_Nsnk{self.Nsnk}xNsrc{self.Nsrc}.pkl" for t in range(nt)]
 





