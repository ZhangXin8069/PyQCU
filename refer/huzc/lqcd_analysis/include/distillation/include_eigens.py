import os
import sys
import include
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np
from include import include_general as general
# from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_print
from include.MPI.include_MPI_tool import MPI_init,MPI_task_distribution,MPI_pass_numarr,MPI_slice_extract,MPI_print,Comm_data_exchange

import math
import numpy as np,numpy
# import cupy
from time import time as timer,time
from opt_einsum import contract
import pickle


script_path = os.path.dirname(os.path.abspath(__file__))
text_file_path = os.path.join(script_path, "../../EasyDist_extent/path_ED.txt")
easy_dist=open(text_file_path,'r').readline().strip('\n')
sys.path.append(easy_dist) 

class Salo_eigen():
    def __init__(self,Ne,nx,ny,nz,nt, save_path,cfg,status="r"):

        # comm = MPI.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        comm,mpisize,rank = MPI_init()
        root = (rank==0)

        self.size = [nx,ny,nz,nt]
        self.Ne = Ne
        self.eigField_path  = ["str" for t in range(int(nt)) ]
        self.eigVal_path    = ["str" for t in range(int(nt)) ]
        # save_link = general.mk_outpath(save_path,cfg)
        self.status         = status

        if (root and self.status=="w"): save_link  = general.mk_outpath(save_path,cfg)
        else:                           save_link  = f"{save_path}/{cfg}/"
        self.save_path      = save_link
        self.commExchange = 0


        for t in range(nt):
            self.eigField_path[t] =  f"{save_link}/eigField_t{str(t).zfill(3)}_cfg{cfg}_Ne{self.Ne}.pkl"   
            self.eigVal_path[t]   =  f"{save_link}/eigVal_t{str(t).zfill(3)}_cfg{cfg}_Ne{self.Ne}.pkl"   

    def save(self,eigen_fields,eigen_vals,t):
        if (eigen_fields.shape != (self.Ne, self.size[2], self.size[1], self.size[0], 3)):   #[Ne,z,y,x,Nc,2]
            print(general.get_func_name(),":", f" {(self.Ne, self.size[2], self.size[1], self.size[0], 3)}  required, not", eigen_fields.shape,".")
            raise TypeError
        if eigen_vals.shape != ( self.Ne ,):
            print(general.get_func_name(),":", "eigen_Ne is wrong.",f"it should be {self.Ne}, not {eigen_vals.shape}")
            raise TypeError

        pickle.dump(eigen_fields,open(self.eigField_path[t],'wb'))
        # eigen_fields.tofile(self.eigField_path[t])
        print(general.get_func_name(),f":save eigen-field to [{self.eigField_path[t]}]")
        pickle.dump(eigen_vals,open(self.eigVal_path[t],'wb'))
        # eigen_vals.tofile(self.eigVal_path[t])
        print(general.get_func_name(),f":save eigen-field to [{self.eigVal_path[t]}]")
        return 0

    def load_eigenField_t(self,t:int, nw=-1,printSwitch=1):
        "nw: neig want"
        comm,mpisize,rank = MPI_init()
        t0 = timer()
        if nw ==-1:  nw =self.Ne
        if nw > self.Ne:
            print("EIGEN_LAP:",f"nw{nw}>self.Ne{self.Ne}")
            raise ValueError
        eigField  =  pickle.load(open(self.eigField_path[t],"rb"))
        # MPI_print(general.get_func_name(),f": load data of timeslice {t} from [{self.eigField_path[t]}] with time {timer()-t0} secs.")
        if printSwitch==1:
            print(general.get_func_name(),f": load data of timeslice {t} from [{self.eigField_path[t]}] with time {timer()-t0} secs.")
        if nw ==-1: return eigField
        else:       return eigField[:nw,...]
    
    def InitVectorCommExchange(self,nw = -1):
        """
            nw = number of eigenvectors want to exchange, default is all, w=want
        """ 
        if nw ==-1: nw = self.Ne
        assert nw <= self.Ne
        comm,mpisize,rank = MPI_init(0)
        Lx, Ly, Lz, Lt = self.size 
        Lt = Lt// mpisize
        data_shape = (Lt,nw,Lz,Ly,Lx,3)  

        vector_allt = np.zeros(data_shape, dtype=complex)
        for it in range(Lt):   vector_allt[it] = self.load_eigenField_t( t=(it+rank*Lt),nw=nw )  
        self.vecCommExchange = Comm_data_exchange(data = vector_allt, axis = 0)
        self.commExchange = 1
        MPI_print("Initialize VectorCommExchange with data shape [Lt,nw,Lz,Ly,Lx,Nc]=",data_shape)

    def getVComm(self,t,timeout=30): 
        return self.vecCommExchange.get_data(t,timeout).copy()
    def delVComm(self): 
        self.vecCommExchange.stop_listener()
        self.vecCommExchange.cleanup_unexpected_messages()
        del self.vecCommExchange.local_data
        del self.vecCommExchange
        self.commExchange = 0
   
    def load_eigenVal_t(self,t,nw=-1):
        if nw ==-1:
            nw =self.Ne
        if nw > self.Ne:
            print("EIGEN_LAP:",f"nw{nw}>self.Ne{self.Ne}")
            raise ValueError
        # f = open(self.eigVal_path[t])
        # eigVal = np.fromfile(f, dtype="f8")
        # print(general.get_func_name(),f": load data of timeslice {t} from [{self.eigVal_path[t]}] with time {timer()-t0} secs.")
        eigVal = pickle.load(open(self.eigVal_path[t],'rb'))
        return eigVal[:nw]

    # def load_eigenField(self,ne=-1):
    #     t0 = timer()
    #     if ne ==-1:
    #         ne =self.Ne
    #     if ne ==-1:
    #         ne =self.Ne
    #     eigField_allt = numpy.zeros((ne,self.size[3], self.size[2], self.size[1], self.size[0],3),dtype=complex)
    #     for t in range(self.size[3]):
    #         print(general.get_func_name(),f": load data of timeslice {t}")
    #         eigField_allt[:,t,...] = self.load_eigenField_t(t,ne)
    #     tf = timer()
    #     print(general.get_func_name(),f":return Eigen-Field with shape [Ne,Nt,Nz,Ny,Nx,Nc]={eigField_allt.shape} with {tf-t0} secs!")
    #     return  eigField_allt

    def load_eigenField_MPI(self,ne=-1,gather=0):

        if ne ==-1:
            ne =self.Ne

        from mpi4py import MPI
        from mpi4py.util import pkl5

        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)
        if root:
            t0 = timer()

        Nt = self.size[3]
        loc_task_list = MPI_task_distribution(Nt,mpisize, rank)
        _nt = len(loc_task_list)    #the number of tslice in this prosess

        eigField_allt = numpy.zeros( (ne, _nt, self.size[2], self.size[1], self.size[0],3),dtype=complex)
        it = -1
        for t in loc_task_list:
            it = it+1
            # print(general.get_func_name(),f": load data of timeslice {t}")
            eigField_allt[:,it,...] = self.load_eigenField_t(t,ne)
        comm.Barrier()
        if gather==1:
            if rank == 0:
                for process in range(1, mpisize):
                    eigField_allt = np.concatenate( (eigField_allt , comm.recv(source=process, tag=159)),axis=1)
            else:
                comm.send(eigField_allt,dest=0,tag=159)
                eigField_allt = None
        if root:
            tf=timer()
            print(general.get_func_name(),f":return Eigen-Field with shape [Ne,Nt,Nz,Ny,Nx,Nc]={eigField_allt.shape} with {tf-t0} secs!")
        comm.Barrier()
        return eigField_allt


    def vdv_t(self,ne,t, Px, Py, Pz):
        backend =include.get_backend()

        Nx = self.size[0]
        Ny = self.size[1]
        Nz = self.size[2]
        Nc = 3

        eig_vc = backend.asarray( self.load_eigenField_t( t,ne ) )

        def VDV_contrac( ):
            mom = np.array([Pz, Py, Px])
            # coordinates vector 
            z,y,x = np.meshgrid(np.arange(Nz), np.arange(Ny), np.arange(Nx), indexing='ij')
            cords = np.stack((z,y,x), axis=-1)
            phase = np.exp(-2*1j*math.pi/Nx*contract("zyxv,v->zyx", cords, mom)) 
            phase_x = np.concatenate((phase.reshape(Nz,Ny,Nx,1),phase.reshape(Nz,Ny,Nx,1),phase.reshape(Nz,Ny,Nx,1)),axis=3)

            vdv_t = contract("azyxc,zyxc,bzyxc->ab", eig_vc.conj(),backend.asarray(phase_x),eig_vc ) 
            import cupy
            if backend==cupy:
                vdv_t = vdv_t.get()
            return vdv_t

        return VDV_contrac()


    
    def vdv_allt(self,ne, Px, Py, Pz):
        t0 = timer()
        Nt = self.size[3]
        vdv = numpy.zeros( (Nt,ne,ne), dtype=complex  )
        for t in range(Nt):
            vdv[t] = self.vdv_t(ne,t,Px,Py,Pz)
        tf = timer()
        print(general.get_func_name(),":Return vdv with shape ",vdv.shape,f" with time {tf-t0} secs.")
        return vdv
    
    def vdv_allt_mpi(self,ne, Px, Py, Pz,gather=0):

        from include import MPI_init,MPI_gather_np
        comm,mpisize,rank = MPI_init(1)
        root = (rank==0)
        if ne ==-1:
            ne = self.Ne
        if root:
            t0 = timer()
        def calc():
            Nt = self.size[3]
            loc_task_list = MPI_task_distribution(Nt,mpisize, rank)
            vdv_allt = numpy.zeros( (len(loc_task_list),ne,ne),  dtype=complex )
            it = -1
            for t in loc_task_list:
                it=it+1
                vdv_allt[it,:,:] = self.vdv_t(ne,t,Px,Py,Pz)
            return  vdv_allt
        vdv_allt = calc()
        ##gather data to root
        if gather==1:
            if rank == 0:
                for process in range(1, mpisize):
                    vdv_allt = np.concatenate( (vdv_allt , comm.recv(source=process, tag=159)),axis=0)
                tf=timer()
            else:
                comm.send(vdv_allt,dest=0,tag=159)
                vdv_allt = None
        if root:
            tf=timer()
            print(general.get_func_name(),":Return vdv with shape ",vdv_allt.shape,f" with time {tf-t0} secs.\n")
        return vdv_allt

    def vdv_load(self,ne,Px,Py,Pz,losa=0):
        comm,mpisize,rank = MPI_init(1)
        root = (rank==0)
        comm.Barrier()
        vdv_link = general.mk_outpath(self.save_path,'VDV')
        vdv_file =  f"{vdv_link}/VDV_Px{Px}_Py{Py}_Pz{Pz}.pkl"   
        def cal_save():
            vdv = self.vdv_allt_mpi(self.Ne,Px,Py,Pz,gather=1)
            if root:
                if not losa ==0:
                    pickle.dump(vdv,open(vdv_file,'wb'))
                    print(general.get_func_name(),": save vdv to [",vdv_file,"]")
            return vdv

        open_cal=0
        vdv = None
        if root:
            if losa==0:
                open_cal=1
            else:
                if os.path.exists(vdv_file):
                    vdv = pickle.load(open(vdv_file,'rb'))
                    print(general.get_func_name(),":load ndarray with shape ", vdv.shape," from ",vdv_file)
                    open_cal = 0
                    if isinstance(vdv,numpy.ndarray):
                        if not vdv.shape==(self.size[3],self.Ne,self.Ne):
                            open_cal=1
                    else:
                        open_cal=1
                else:
                    open_cal=1
        comm.Barrier()
        open_cal = comm.bcast(open_cal,root=0)
        if open_cal ==1:
            vdv = cal_save()
        vdv = MPI_scatter_np(vdv,0)
        # print(rank,"huzhch--check_v2")
        return vdv[...,:ne,:ne]

    def VDV_link_onet_CUPY(self,t,z,direc,gauge_field_path,nw,gather=0):

        t0=timer()
        from mpi4py import MPI
        from mpi4py.util import pkl5
        import cupy
        comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        rank = comm.Get_rank()
        root = (rank==0)
        mpisize = comm.Get_size()

        import include.gauge_field.shift as shift
        import include.gauge_field.read_gauge as read_gauge

        gt = rank
        nt = self.size[3]
        Lt = nt//mpisize
        nx = self.size[0]

        gauge_field =  read_gauge.readGaugeLime(gauge_field_path) #if root else None ###(Nd, Lt, Lz, Ly, Lx, Nc, Nc)
        gauge_field = cupy.asarray(gauge_field[:,t,...])
        VdzV = numpy.zeros((nw,nw), dtype=complex) 

        import include.gauge_field.shift as shift
        # for it in range(Lt):
        #     t = it + gt*Lt
        vec_field = cupy.asarray(self.load_eigenField_t(t,nw))
        vec_sf = cupy.zeros_like(vec_field)
        for ie in range(nw):
            vec_sf[ie] = shift.shift_3d( gauge_field, vec_field[ie], direc, int(z) )
        VdzV = contract("azyxc,bzyxc->ab",numpy.conj(vec_field),vec_sf).get()
        # print(VdzV.shape)
        tf=timer()
        comm.Barrier()
        print(general.get_func_name(), f":MPI-RANK{rank}:shift vectors use {tf-t0} secs.")
        # for process in range(mpisize):
        #     if rank==process:
        #         print(general.get_func_name(), f":MPI-RANK{rank}:shift vectors use {tf-t0} secs.")
        #     else:
        #         pass
        #     comm.Barrier()

        # if gather==1:
        #     if rank == 0:
        #         for process in range(1, mpisize):
        #             VdzV = np.concatenate( ( VdzV, comm.recv(source=process, tag=159)),axis=0)
        #     else:
        #         comm.send(VdzV,dest=0,tag=159)
        #         VdzV = None
        if root: 
            print("\n\n")
        return VdzV 

    def VDV_link_CUPY(self,z,direc,gauge_field_path,nw,gather=0):

        t0=timer()
        import cupy
        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)

        import include.gauge_field.shift as shift
        import include.gauge_field.read_gauge as read_gauge
        backend =include.get_backend()

        gt = rank
        nt = self.size[3]
        Lt = nt//mpisize
        nx = self.size[0]

        gauge_field =  read_gauge.readGaugeLime(gauge_field_path) #if root else None ###(Nd, Lt, Lz, Ly, Lx, Nc, Nc)
        print(gauge_field.shape)
        VdzV = backend.zeros((Lt,nw,nw), dtype=complex) 

        import include.gauge_field.shift as shift

        for it in range(Lt):
            t = it + gt*Lt
            vec_field = cupy.asarray( self.load_eigenField_t(t,nw) )
            vec_sf = cupy.zeros_like(vec_field)
            for ie in range(nw):
                vec_sf[ie] = shift.shift_3d( gauge_field[:,it,...], vec_field[ie], direc, int(z) )
            VdzV[it]   = contract("azyxc,bzyxc->ab",vec_field.conj(),vec_sf)
        tf=timer()
        comm.Barrier()
        for process in range(mpisize):
            if rank==process:
                print(general.get_func_name(), f":MPI-RANK{rank}:shift vectors use {tf-t0} secs.")
            else:
                pass
            comm.Barrier()

        if gather==1:
            if rank == 0:
                for process in range(1, mpisize):
                    VdzV = np.concatenate( ( VdzV, comm.recv(source=process, tag=159)),axis=0)
            else:
                comm.send(VdzV,dest=0,tag=159)
                VdzV = None
        if root: 
            print("\n\n")
        return VdzV 

    def cal_VDV_link_CUPY_MPIT(self,vec_field,z,direc,gauge_field,nw,gather=0):
        t0=timer()

        import cupy
        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)
        comm.Barrier()
        if root:
            print("\n",general.get_func_name(),f": calculate VzdV with {direc} direction and ZLINK={z} under {nw} vectors......")

        import include.gauge_field.shift as shift
        import include.gauge_field.read_gauge as read_gauge
        backend = include.get_backend()

        gt = rank
        nt = self.size[3]
        Lt = nt//mpisize
        nx = self.size[0]

        # gauge_field =  read_gauge.readGaugeLime(gauge_field_path) #if root else None ###(Nd, Lt, Lz, Ly, Lx, Nc, Nc)
        # gauge_field =  read_gauge.readGaugeLime(gauge_field_path) #if root else None ###(Nd, Lt, Lz, Ly, Lx, Nc, Nc)
        # print(gauge_field.shape)
        # if not stout_smear[0] == 0:

        # t_sm_0      = timer()
        # gauge_field = self.stout_smear(gauge_field_path,stout_smear[0],stout_smear[1])[:4]
        # t_sm_f      = timer()
        
        # print(
        #     general.get_func_name(),
        #     f"read gauge and Stout-link Smear {stout_smear[0]} step with rho={stout_smear[1]} using time {t_sm_f-t_sm_0} secs.",
        #     ". Gauge_Filed dimension is",
        #     gauge_field.shape
        # )

        VzdV = backend.zeros((Lt,nw,nw), dtype=complex) 
        for it in range(Lt):
            _vec_field = cupy.asarray( vec_field[:nw,it]  )
            _vec_sf    = cupy.zeros_like(_vec_field)
            for ie in range(nw):
                _vec_sf[ie] = shift.shift_3d( gauge_field[:,it,...], _vec_field[ie,...], direc, int(z) )
            VzdV[it]  = contract("azyxc,bzyxc->ab",_vec_field.conj(),_vec_sf)

        tf=timer()
        comm.Barrier()

        for process in range(mpisize):
            if rank==process:
                print(general.get_func_name(), f":MPI-RANK{rank}: calculate VzdV with shape [Lt, Ne, Ne] = {VzdV.shape} use {tf-t0} secs.")
            comm.Barrier()
        comm.Barrier()

        if gather==1:
            if rank == 0:
                for process in range(1, mpisize):
                    VzdV = np.concatenate( ( VzdV, comm.recv(source=process, tag=159)),axis=0)
            else:
                comm.send(VdzV,dest=0,tag=159)
                VzdV = None
        # if root: 
        #     print("\n",end='')
        import cupy
        if backend==cupy: VzdV = VzdV.get()
        return VzdV

    def stout_smear(self,gauge_field_path,step,rho):
        """
            Don't suppose MPI 
        """
        import cupy
        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)
        comm.Barrier()

        from lattice import GaugeFieldIldg, EigenvectorNpy, EigenvectorGenerator, Nc, Nd
        from lattice import set_backend as ED_set_backend
        # from lattice import set_backend, get_backend
        # if (include.get_backend() == cupy):
        ED_set_backend("cupy")
        gt = rank
        nt = self.size[3]
        Lt = nt//mpisize
        nx = self.size[0]

        gauge_field    = GaugeFieldIldg(gauge_field_path, "", [self.size[3], nx,nx,nx, 4, 3, 3])
        # print(gauge_field.shape)
        eigenvector    = EigenvectorGenerator([nx,nx,nx,Lt], gauge_field, 1, 1e-9)
        eigenvector.load("")
        eigenvector.stout_smear(step, rho)
        print(general.get_func_name(),eigenvector._U.shape)

        return eigenvector._U[:,gt*Lt:(gt+1)*Lt,...]


    # def cal_VDV_PZ_CUPY_MPIT(self,vec_field,z,direc,gauge_field_path,nw,gather=0,stout_smear=[0,0.12]):
    #     t0=timer()

    #     import cupy
    #     comm,mpisize, rank = MPI_init(1)
    #     root = (rank==0)
    #     comm.Barrier()
    #     if root:
    #         print("\n",general.get_func_name(),f": calculate VzdV with {direc} direction and ZLINK={z} under {nw} vectors......")
    #     print(vec_field.shape)

    #     import include.gauge_field.shift as shift
    #     import include.gauge_field.read_gauge as read_gauge
    #     backend =include.get_backend()

    #     gt = rank
    #     nt = self.size[3]
    #     Lt = nt//mpisize
    #     nx = self.size[0]
    #     gauge_field_ori   =  read_gauge.readGaugeLime(gauge_field_path) #if root else None ###(Nd, Lt, Lz, Ly, Lx, Nc, Nc)
    #     gauge_field       =  numpy.zeros_like(gauge_field)

    #     print(gauge_field.shape)
    #     # if not stout_smear[0] == 0:
    #     gauge_field[:4] = self.stout_smear(gauge_field_ori[:4],stout_smear[0],stout_smear[1])
    #     gauge_field[4]  = gauge_field_ori[4]
    #     print(gauge_field.shape)

    #     import include.gauge_field.shift as shift

    #     VzdV = backend.zeros((Lt,nw,nw), dtype=complex) 
    #     for it in range(Lt):
    #         _vec_field = cupy.asarray( vec_field[:nw,it]  )
    #         _vec_sf    = cupy.zeros_like(_vec_field)
    #         for ie in range(nw):
    #             _vec_sf[ie] = shift.shift_3d( gauge_field[:,it,...], _vec_field[ie,...], direc, int(z) )
    #         VzdV[it]   = contract("azyxc,bzyxc->ab",_vec_field.conj(),(_vec_sf-_vec_field))

    #     tf=timer()
    #     comm.Barrier()

    #     for process in range(mpisize):
    #         if rank==process:
    #             print(general.get_func_name(), f":MPI-RANK{rank}: calculate VzdV with shape [Lt, Ne, Ne] = {VzdV.shape} use {tf-t0} secs.")
    #         comm.Barrier()
    #     comm.Barrier()

    #     if gather==1:
    #         if rank == 0:
    #             for process in range(1, mpisize):
    #                 VzdV = np.concatenate( ( VzdV, comm.recv(source=process, tag=159)),axis=0)
    #         else:
    #             comm.send(VdzV,dest=0,tag=159)
    #             VzdV = None
    #     # if root: 
    #     #     print("\n",end='')
    #     if backend==cupy:
    #         VzdV = VzdV.get()
    #     return VzdV




    def VDV_link_CUPY_MPIT(self,z,direc,gauge_field_path,nw,gather=0):

        vec_field  = numpy.asarray(self.load_eigenField_MPI(nw,gather=0))
        return self.cal_VDV_link_CUPY_MPIT(vec_field,z,direc,gauge_field_path,nw,gather)
    
    def vector_glue(self,vec1,vec2):
        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)
        if root: print(general.get_func_name(),f":vec1 with shape {vec1.shape}; vec2 with shape {vec2.shape}")
        vec2 = numpy.concatenate( (vec1,vec2 ),axis=0)
        if root: print(general.get_func_name(),f": return vec1 + vec2 --> vec3 with shape [{vec2.shape}]")
        return vec2


    def add_wight(self, vzdv,Neig,Nrv):

        if not len(vzdv.shape) ==3: raise ValueError("vzdv shape not equal to 3")
        Nv = self.size[0]*self.size[1]*self.size[2]*3

        vzdv_new = numpy.zeros_like(vzdv,dtype=complex)

        if Nrv==0:
            w0 = 0           
            w1 = 0
        elif Nrv==1:
            w0 = (Nv - Neig)/Nrv
            w1 = 0
        elif Nrv>1:
            w0 = (Nv - Neig)/Nrv
            w1 = (Nv - Neig - 1)/( Nrv - 1 )

            
        for i in range(Neig+Nrv):
            for j in range(Neig+Nrv):
                if i<Neig and j<Neig:
                    w = 1
                elif ( (i>=Neig and j<Neig ) or (i<Neig and j>=Neig) or (i>=Neig and j==i) ):
                    w = w0
                elif ( (i>=Neig and j>=Neig and i!=j )):
                    w = w0*w1
                else:
                    raise ValueError
                vzdv_new[:,i,j] = w * vzdv[:,i,j]  

        return vzdv_new


    def vvv_t(self,ne,t, Px, Py, Pz):

        backend =include.get_backend()

        Nx = self.size[0]
        Ny = self.size[1]
        Nz = self.size[2]
        Nc = 3

        eigvecs = backend.asarray( self.load_eigenField_t( t,ne ) )
        print(eigvecs.shape)

        def VVV_contrac():
            mom = np.array([Pz, Py, Px])
            # coordinates vector 
            # z,y,x = np.meshgrid(np.arange(Nz), np.arange(Ny), np.arange(Nx), indexing='ij')
            # cords = np.stack((z,y,x), axis=-1)
            # phase = np.exp(-2*1j*math.pi/Nx*contract("zyxv,v->zyx", cords, mom)) 

            def phase_calc():
                phase_factor = np.zeros((Nz , Ny , Nx), dtype=complex)
                for z in range(0, Nz):
                    for y in range(0, Ny):
                        for x in range(0, Nx):
                            pos = np.array([z, y, x])
                            phase_factor[z,y,x ] = np.exp(
                        -2j * np.pi * np.dot(mom, pos)   / Nx
                            )
                return phase_factor


            phase = phase_calc()

            vvv_t = backend.zeros((ne,ne,ne),dtype=complex)
            for x in range(Nx):
                vvv_t += (
                    contract(
                        "zy,azy,bzy,czy->abc",
                        phase[...,x],eigvecs[...,x, 0],eigvecs[...,x, 1],eigvecs[...,x, 2],
                    )
                    +contract(
                        "zy,azy,bzy,czy->abc",
                        phase[...,x],eigvecs[...,x, 1],eigvecs[...,x, 2],eigvecs[...,x, 0],
                    )
                    +contract(
                        "zy,azy,bzy,czy->abc",
                        phase[...,x],eigvecs[...,x, 2],eigvecs[...,x, 0],eigvecs[...,x, 1],
                    )
                    -contract(
                        "zy,azy,bzy,czy->abc",
                        phase[...,x],eigvecs[...,x, 0],eigvecs[...,x, 2],eigvecs[...,x, 1],
                    )
                    -contract(
                        "zy,azy,bzy,czy->abc",
                        phase[...,x],eigvecs[...,x, 2],eigvecs[...,x, 1],eigvecs[...,x, 0],
                    )
                    -contract(
                        "zy,azy,bzy,czy->abc",
                        phase[...,x],eigvecs[...,x, 1],eigvecs[...,x, 0],eigvecs[...,x, 2],
                    )
            )

            import cupy
            if backend==cupy:
                vvv_t = vvv_t.get()
            return vvv_t
        # general.get_gpu_memory()
        

        return VVV_contrac()

    def vvv_allt_mpi(self,ne, Px, Py, Pz,gather=0):

        from include import MPI_init,MPI_gather_np
        comm,mpisize,rank = MPI_init(1)
        root = (rank==0)
        if ne ==-1:
            ne = self.Ne
        if root:
            t0 = timer()

        def calc():
            vvv_allt = numpy.zeros( (len(loc_task_list),ne,ne,ne),  dtype=complex )
            it = -1
            for t in loc_task_list:
                it=it+1
                vvv_allt[it] = self.vvv_t(ne,t,Px,Py,Pz)
            return  vvv_allt


        loc_task_list = MPI_task_distribution(self.size[3],mpisize, rank)
        vvv_allt = calc()
        ##gather data to root
        if gather==1:
            if rank == 0:
                for process in range(1, mpisize):
                    if (loc_task_list[0] != 'none'):
                        vvv_allt = np.concatenate( (vvv_allt , comm.recv(source=process, tag=159)),axis=0)
                tf=timer()
            else:
                comm.send(vvv_allt,dest=0,tag=159)
                vvv_allt = None
        if root:
            tf=timer()
            print(general.get_func_name(),":Return vvv with shape ",vvv_allt.shape,f" with time {tf-t0} secs.\n")
        return vvv_allt

    def vvv_load(self,ne,Px,Py,Pz,losa=0):
        comm,mpisize,rank = MPI_init(0)
        root = (rank==0)
        comm.Barrier()
        vvv_link = self.save_path+'/VVV/'
        if not losa ==0:
            general.mk_outpath(vvv_link)
        vvv_file =  f"{vvv_link}/VVV_Px{Px}_Py{Py}_Pz{Pz}_Neig{ne}.pkl"   
        def cal_save():
            vvv = self.vvv_allt_mpi(ne,Px,Py,Pz,gather=1)
            if root:
                if not losa==0:
                    pickle.dump(vvv,open(vvv_file,'wb'))
                    print(general.get_func_name(),": save vvv to [",vvv_file,"]")
            return vvv

        open_cal=0
        vvv = None
        if root:
            if not losa ==0:
                if os.path.exists(vvv_file):
                    vvv = pickle.load(open(vvv_file,'rb'))
                    print(general.get_func_name(),":load ndarray with shape ", vvv.shape," from ",vvv_file)
                    open_cal = 0
                    if isinstance(vvv,numpy.ndarray):
                        if not vvv.shape==(self.size[3],ne,ne,ne):
                            open_cal=1
                    else:
                        open_cal=1
                else:
                    open_cal=1
            else: open_cal=1
        open_cal = comm.bcast(open_cal,root=0)
        if open_cal ==1:
            vvv = cal_save()
        vvv = MPI_scatter_np(vvv,0)
        return vvv


def check_orthonormality(V):
    """check orthonormal"""
    inner_products = np.dot(V, V.T.conj())
    #check normal
    norms = np.diag(inner_products)
    is_orthonormal = np.allclose(norms, 1.0)
    #check ortho
    is_orthogonal = np.allclose(inner_products - np.diag(norms), 0.0)
    return is_orthonormal and is_orthogonal

def gram_schmidt(V):

    backend =include.get_backend()
    # Gram-Schmidt
    # V = backend.asarray(V)
    U = backend.asarray(V)
    n,m = V.shape
    for i in range(n):
        for j in range(i): 
            U[i] -= backend.dot( np.conj(U[j]), U[i].T ) * U[j]
        if backend.linalg.norm(U[i]) < 1e-10:
            # U[i][np.abs(U[i]) < 1e-10] =0.0
            return -1
            raise ValueError(general.get_func_name(),":Enconter 0 vectors.")
        else: U[i] = U[i] / backend.linalg.norm(U[i])
    import cupy
    if backend==cupy: U=U.get()
    return U

def extend_orthonormal_basis(vectors, nrv):
    """ 
        generate a set of vectors orthogonal to an existing orthonormal basis. 
        vectors dimension should be 2-dims numpy array [Neig, dim ]
    """

    print(general.get_func_name(),": input vectors shape is", vectors.shape)
    Neig = vectors.shape[0]         # number of input eigens 
    dim = vectors.shape[1]          # dimension

    if not check_orthonormality(vectors):
        raise ValueError("Input vectors are not orthonormal.")
    else:
        print(general.get_func_name(),":Eigen-vectors is orthonormal.")

    ### stochastical new vectors
    ### new_vectors = np.random.randn(  nrv, dim) + 1j * np.random.randn( nrv, dim)                                #Uniform distribution
    print(general.get_func_name(),": use Gaussion DIST random number to creat noise vector.")
    new_vectors  = np.random.normal(0, 1, size=(nrv,dim)) + 1j * np.random.normal(0, 1, size=(nrv,dim))   #mu=0, sigma=1,Gaussion DIST

    combined_vectors = np.vstack( [vectors, new_vectors] )
    # Gram-Schmidt
    check_zore=-1
    number = 0
    while check_zore==-1:
        orthonormal_basis = gram_schmidt(combined_vectors)
        # if (orthonormal_basis == -1):
        if  isinstance(orthonormal_basis,int) :
            if (orthonormal_basis==0):
                print(general.get_func_name(),":Enconter 0 vectors.Try anagin.")
                check_zore=-1
        else:
            check_zore=0
        number =number + 1
        if number >100:
            raise ValueError(general.get_func_name(),":Enconter 0 vectors.")

    if not check_orthonormality(vectors):
        raise ValueError("Out vectors are not orthonormal.")
    else:
        print(general.get_func_name(),":Out-vectors is orthonormal.")

    print(general.get_func_name(),f"Out-vector shape is {orthonormal_basis[Neig:].shape}." )
    return orthonormal_basis[Neig:]

def spasen_noiseV(Nst,dim,mu,sigma):
    ## generate spasening vector....
    def generate_accept_vector(N, mu, sigma):
        # Compute discrete probabilities for S = 0, 1, ..., N
        k_values = np.arange(0, N + 1)
        probs    = np.exp(-(k_values - mu)**2 / (2 * sigma**2))
        probs    /= probs.sum()  # Normalize
        # Sample S from the discrete distribution
        S = np.random.choice(k_values, p=probs)
        # Generate a random binary array with S ones
        choice_ME = np.zeros(N, dtype=int)
        ones_indices = np.random.choice(N, size=S, replace=False)
        choice_ME[ones_indices] = 1
        while True: 
            sum = np.sum(choice_ME)
            if sum > 0: break
            else: choice_ME  =  generate_accept_vector(N, mu, sigma)
        return  choice_ME
    backend = include.get_backend()
    new_vectors  = np.random.normal(0, 1, size=(Nst,dim)) + 1j * np.random.normal(0, 1, size=(Nst,dim))   #mu=0, sigma=1,Gaussion DIST
    new_vectors  = backend.asarray(new_vectors)
    choice_ME    = backend.zeros((Nst,dim),dtype=int)
    for n in range(Nst): choice_ME[n,:] = backend.asarray( generate_accept_vector(dim, mu, sigma) )
    new_vectors  =  contract("na,na->na",choice_ME,new_vectors) 
    nor_fac      =  contract("na,na->n", new_vectors.conj(),new_vectors)**(-0.5)
    new_vectors  =  contract("na,n->na", new_vectors, nor_fac)
    return new_vectors

def smearing_NoiseV(t,Nst,eigsys,vec,mu=10,sigma=5,min_step=2,max_step=18):
    def random_nstep():
        nstep   = np.random.normal(mu, sigma, 1)
        nstep   = np.round(np.clip(nstep, min_step, max_step)).astype(int)[0]
        # print("smearing nstep=",nstep)
        # print(nst)
        return nstep
    
    import numpy as np
    backend = include.get_backend()
    assert len(vec.shape) == 2
    assert vec.shape[0]   == Nst
    Nv = vec.shape[1]
    sm_vec  = backend.zeros_like(vec)
    for n in range(Nst):
        sm_vec[n,:]  = backend.asarray(vec[n,:])
        nstep = random_nstep()
        for ns in range(nstep):  
            sm_vec[n,:] = (eigsys.Laplacian(sm_vec[n,:],t)).reshape(Nv)
    nor_fac   =  contract("na,na->n", sm_vec.conj(),sm_vec)**(-0.5)
    sm_vec    =  contract("na,n->na", sm_vec, nor_fac)
    return sm_vec

def extend_orthonormal_basis_SmearingSpasening(t,vectors,eigensys, nrv,mu_spa,sigma_spa,mu_GS,sigma_GS,ntsepmax=3,nstepmin=18):
    """ 
        generate a set of vectors orthogonal to an existing orthonormal basis. 
        vectors dimension should be 2-dims numpy array [Neig, dim ]
    """

    MPI_print( general.get_func_name(),": input vectors shape is", vectors.shape)
    Neig = vectors.shape[0]         # number of input eigens 
    dim  = vectors.shape[1]         # dimension

    if not check_orthonormality(vectors):
        raise ValueError("Input vectors are not orthonormal.")
    else:
        MPI_print(general.get_func_name(),":Eigen-vectors is orthonormal.")

    ### stochastical new vectors
    ### new_vectors = np.random.randn(  nrv, dim) + 1j * np.random.randn( nrv, dim)                                #Uniform distribution
    MPI_print(general.get_func_name(),": useing Spasen+GaussionSmearing to generate noise vector.")
    spasen_noise_vec  =  spasen_noiseV(nrv,dim,mu_spa,sigma_spa)
    new_vectors       =  smearing_NoiseV(t,nrv,eigensys,spasen_noise_vec.reshape(nrv,dim)) 

    combined_vectors = np.vstack( [vectors, new_vectors] )
    # Gram-Schmidt
    check_zore=-1
    number = 0
    while check_zore==-1:
        orthonormal_basis = gram_schmidt(combined_vectors)
        if (orthonormal_basis == -1):
            print(general.get_func_name(),":Enconter 0 vectors.Try anagin.")
            check_zore=-1
        else:
            check_zore=0
        number =number + 1
        if number >100:
            raise ValueError(general.get_func_name(),":Enconter 0 vectors.")

    if not check_orthonormality(vectors):
        raise ValueError("Out vectors are not orthonormal.")
    else:
        print(general.get_func_name(),":Out-vectors is orthonormal.")

    print(general.get_func_name(),f"Out-vector shape is {orthonormal_basis[Neig:].shape}." )
    return orthonormal_basis[Neig:]



class Random_vector(Salo_eigen):
    # def __init__(self,Ne,nx,ny,nz,nt, save_path,cfg):
    def __init__(self,Nrv,Neig,nx,ny,nz,nt, eig_field:Salo_eigen, save_path,cfg,status="r"):

        comm,mpisize,rank = MPI_init()
        root = (rank==0)
        self.status = status
        self.size = [nx,ny,nz,nt]
        self.Neig = Neig
        self.Nrv  = Nrv                                          #random vector number
        self.Ne   = Nrv
        self.vol = nx*ny*nz
        self.eigField = eig_field

        self.eigField_path  = ["str" for t in range(nt) ]
        save_link = general.mk_outpath(save_path,cfg)

        if (root and self.status=="w"): save_link  = general.mk_outpath(save_path,cfg)
        else:                           save_link  = f"{save_path}/{cfg}/"

        for t in range(nt):
            self.eigField_path[t] =  f"{save_link}/randomVector_t{str(t).zfill(3)}_cfg{cfg}_Neig{self.Neig}_Nrv{self.Nrv}.pkl"   


    def general_random_vector(self,t:int):
        "nw: eigen number want we want."
        feixs = os.path.exists(self.eigField_path[t])         
        if not feixs:
            _eig_vec = self.eigField.load_eigenField_t(t,self.Neig)
            ran_vec = extend_orthonormal_basis( 
                        _eig_vec.reshape(self.Neig,3*self.vol),self.Nrv
                      ).reshape(self.Nrv, self.size[2], self.size[1], self.size[0],3)
            self.save(ran_vec,t) 
            return ran_vec
        else:
            print(general.get_func_name(),f": WARNING!! [{self.eigField_path[t]}] exist.",)
            return  self.load_eigenField_t(t)
             
    def general_random_vector_MPI(self):
        "MPI paraller in tslices."

        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)

        
        loc_task_list = MPI_task_distribution(self.size[3], mpisize, rank)
        for t in loc_task_list:
            if root:
                t0 = timer()
            self.general_random_vector(t)
            comm.Barrier()
            if root:
                tf=timer()
                print(general.get_func_name(),f": use time {tf-t0} secs.\n\n")
        return 0

    def generate_random_vector_SmearingSpasening(self,global_t:int,eigensys,mu_spa,sigma_spa,mu_GS,sigma_GS):
        "nw: eigen number want we want."
        comm,mpisize, rank = MPI_init(0)      #
        Lt = self.size[3]//mpisize
        local_t = global_t%Lt
        MPI_print("global_t=",global_t)
        MPI_print("local_t=", local_t )
        feixs = os.path.exists(self.eigField_path[global_t])         
        if not feixs:
            _eig_vec = self.eigField.load_eigenField_t(global_t,self.Neig)
            ran_vec = extend_orthonormal_basis_SmearingSpasening( 
                        local_t,  
                        _eig_vec.reshape(self.Neig,3*self.vol),
                        eigensys,
                        self.Nrv,
                        mu_spa,sigma_spa,mu_GS,sigma_GS
                      ).reshape(self.Nrv, self.size[2], self.size[1], self.size[0],3)
            self.save(ran_vec,global_t) 
            return ran_vec
        else:
            print(general.get_func_name(),f": WARNING!! [{self.eigField_path[global_t]}] exist.",)
            return  self.load_eigenField_t(global_t)
 
    def generate_random_vector_SpaGS_MPI(self,eigensys,mu_spa,sigma_spa,mu_GS,sigma_GS):
        "MPI paraller in tslices."

        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)
        
        loc_task_list = MPI_task_distribution(self.size[3], mpisize, rank)
        for global_t in loc_task_list:   ##t is global t
            if root: t0 = timer()
            self.generate_random_vector_SmearingSpasening(global_t,eigensys,mu_spa,sigma_spa,mu_GS,sigma_GS)
            comm.Barrier()
            if root: 
                tf=timer()
                print(general.get_func_name(),f": use time {tf-t0} secs.\n\n")
        return 0

    def save(self,vecs,t):
        req_shape = (self.Nrv, self.size[2], self.size[1], self.size[0], 3)


        feixs = os.path.exists(self.eigField_path[t])         
        if not feixs:
            if (vecs.shape != req_shape):                   #[Ne,z,y,x,Nc,2]
                # print( general.get_func_name(),":", f"vecs has wrong dimensions.{req_shape} or {req_shape_v2}  required, not", eigen_fields.shape,".")
                print( general.get_func_name(),":", f"vecs has wrong dimensions.{req_shape}   required, not", vecs.shape,".")
                raise TypeError
            pickle.dump(vecs,open(self.eigField_path[t],'wb'))
            print(general.get_func_name(),f":save eigen-field to [{self.eigField_path[t]}]")
        else:
            print(general.get_func_name(),f": WARNING!! [{self.eigField_path[t]}] exist. Don't save again",)
            raise TypeError("ERROR:[{self.eigField_path[t]}] exist. Don't save again.EXIT!")
        return 0

class Plane_wave(Salo_eigen):
    def __init__(self,Neig,Nst,nx,ny,nz,nt, save_path,cfg):

        self.size = [nx,ny,nz,nt]
        self.Neig  = Neig
        self.Nst = Nst
        self.Ne  = Neig + Nst
        self.cfg = cfg
        self.eigField_path    = ["str" for t in range(int(nt)) ]
        self.vectorPmode_path = ["str" for t in range(int(nt)) ]
        # self.eigVal_path    = ["str" for t in range(int(nt)) ]
        save_link = general.mk_outpath(save_path,cfg)
        self.save_path      = save_link

        for t in range(nt):
            self.eigField_path[t]    =  f"{self.save_path}/PlaneWave_t{str(t).zfill(3)}_cfg{cfg}_Neig{self.Neig}_Nst{self.Nst}.pkl"   
            self.vectorPmode_path[t] =  f"{self.save_path}/PlaneMode_t{str(t).zfill(3)}_cfg{cfg}_Neig{self.Neig}_Nst{self.Nst}.pkl"   

        print("INFO:Place_wave Object initial successful.")
            # self.eigVal_path[t]   =  f"{save_link}/eigVal_t{str(t).zfill(3)}_cfg{cfg}_Ne{self.Ne}.pkl"   


    def get_momentum_modes(self,p2):
        """
            pmod = numpy.zeros((Neig,4),dtype=int)
            pmod[ne]=[pz,py,pz,ic] 
        """
        max_value = int(p2**0.5) + 1
        modes = []

        inp=0

        for x in range(-max_value - 1, max_value + 1):
            for y in range(-max_value - 1, max_value + 1):
                for z in range(-max_value - 1, max_value + 1):
                    p_squared = x**2 + y**2 + z**2
                    if p_squared <= p2:
                        modes.append((p_squared, x, y, z))
                        inp = inp + 1
    
        modes.sort()
        modes_array = np.array(modes)
        modes_array_new = modes_array[...,1:]
        neig = modes_array_new.shape[0]

        pmode = numpy.zeros((3*neig,4),dtype=int)
        for e in range(neig):
            for ic in range(3):
               pmode[3*e+ic,:3]  = modes_array_new[e]
               pmode[3*e+ic,3]   = ic

        self.pmode_low  = pmode
        self.Neig       = pmode.shape[0]
    
        return pmode

    def get_random_modes(self,Nst):
        """
            pmod = numpy.zeros((Neig,4),dtype=int)
            pmod[ne]=[pz,py,pz,ic] 
        """
        import random
        self.Nrv = Nst

        pmode_low_set  = set()
        pmode_high_set = set()

        for e in range(self.Neig):
            pmode_low_set.add(tuple(self.pmode_low[e]))
        print(pmode_low_set)
            
        while len(pmode_high_set) < (self.Nrv):
            assert self.size[0]%2 ==0
            z = random.randint(-self.size[0]/2+1,self.size[0]/2)
            y = random.randint(-self.size[0]/2+1,self.size[0]/2)
            x = random.randint(-self.size[0]/2+1,self.size[0]/2)
            c = random.randint(0,2)
            ele = (z,y,x,c)
            if not ele in pmode_low_set:
                pmode_high_set.add(ele)

        

        self.pmode_high = numpy.array( [ a for a in  pmode_high_set])
    
        return  self.pmode_high



    def generate_plane(self,pmode):

        assert len(pmode.shape) == 2
        assert pmode.shape[1]   ==4
        
        ne = pmode.shape[0]
        p_field = numpy.zeros((ne,self.size[2],self.size[1],self.size[0],3),dtype=complex)
        for e in range(ne):
            for z in range(self.size[2]):
                for y in range(self.size[2]):
                    for x in range(self.size[2]):
                        p_field[e,z,y,x,pmode[e,3]] = numpy.exp(
                            (-1j*2*numpy.pi/self.size[2]) * (z*pmode[e,0] +  y*pmode[e,1] + x*pmode[e,2])
                        )/(self.size[2]**(3/2))

        return p_field

    def generate_plane_NeNst(self,Nst):

        pmode_high = self.get_random_modes(Nst)
        pmodes     = np.concatenate((self.pmode_low,pmode_high),axis=0)
        self.Neig  = self.pmode_low.shape[0]
        self.Nst   = pmode_high.shape[0] 
        self.Ne    = self.Neig + self.Nst
        print(pmodes)
        print(pmodes.shape)

        for t in range(self.size[3]):
            self.eigField_path[t]    =  f"{self.save_path}/PlaneWave_t{str(t).zfill(3)}_cfg{self.cfg}_Neig{self.Neig}_Nst{self.Nst}.pkl"   
            self.vectorPmode_path[t] =  f"{self.save_path}/PlaneMode_t{str(t).zfill(3)}_cfg{self.cfg}_Neig{self.Neig}_Nst{self.Nst}.pkl"   

        data_planeField = self.generate_plane(pmodes)
        return data_planeField,pmodes

    def save(self,eigen_fields,pmodes,t):
        if (eigen_fields.shape != (self.Ne, self.size[2], self.size[1], self.size[0], 3)):   #[Ne,z,y,x,Nc,2]
            print(general.get_func_name(),":", f" {(self.Ne, self.size[2], self.size[1], self.size[0], 3)}  required, not", eigen_fields.shape,".")
            raise TypeError
        if pmodes.shape != ( self.Ne, 4):
            print(general.get_func_name(),":", "pmodes shape is wrong.",f"it should be {self.Ne}, not {eigen_vals.shape}")
            raise TypeError

        import os
        if os.path.exists(self.eigField_path[t]):
            print(general.get_func_name(),f"WARNING! PlaneField {self.eigField_path[t]} have existed.")
        else:
            pickle.dump(eigen_fields,open(self.eigField_path[t],'wb'))
            print(general.get_func_name(),f":save eigen-field to [{self.eigField_path[t]}]")

        if os.path.exists(self.vectorPmode_path[t]):
            print(general.get_func_name(),"WARNING! Pmodes have existed.")
        else:
            pickle.dump(pmodes,open(self.vectorPmode_path[t],'wb'))
            print(general.get_func_name(),f":save pmodes to [{self.vectorPmode_path[t]}]")
        return 0










class EigRan_vector(Salo_eigen):
    def __init__(self,Neig,Nrv,eigenField:Salo_eigen,randField:Random_vector):
        self.eigField  = eigenField
        self.randField = randField 
        self.size      = self.randField.size
        self.Neig      = Neig
        self.Nrv       = Nrv                                          
        self.Ne        = Neig + Nrv

        assert self.Neig == self.randField.Neig
        assert self.Neig <= self.eigField.Ne
        assert self.Nrv  <= self.randField.Nrv

    # def load_eigenField_t(self,t:int,nw=-1):
    #     """
    #         t: time source.
    #         nw: useless, just for funcion interface.
    #     """
    #     eigF    = self.eigField.load_eigenField_t(t,nw = self.Neig)
    #     ranV    = self.randField.load_eigenField_t(t,nw = self.Nrv)
    #     eigranV = self.eigField.vector_glue(eigF,ranV)
    #     if nw ==-1: return eigranV
    #     else:       return eigranV[:nw]


    def load_eigenField_t(self, t: int, nw=-1,printSwitch=1):
        if nw == -1:
            nw = self.Neig + self.Nrv

        if nw <= self.Neig:
            # 本次 Nex=150、Neig=150 会直接走这里
            return self.eigField.load_eigenField_t(t, nw=nw,printSwitch=printSwitch)

        if nw > self.Neig + self.Nrv:
            raise ValueError(
                f"nw={nw} > Neig+Nrv={self.Neig + self.Nrv}"
            )

        eigF = self.eigField.load_eigenField_t(
            t, nw=self.Neig,printSwitch=printSwitch
        )
        ranV = self.randField.load_eigenField_t(
            t, nw=nw - self.Neig,printSwitch=printSwitch
        )
        return numpy.concatenate((eigF, ranV), axis=0)


    def load_eigenField_MPI(self,nw=-1,gather=0):
        eigF    = self.eigField.load_eigenField_MPI(ne=self.Neig,  gather=gather)
        ranV    = self.randField.load_eigenField_MPI(ne=self.Nrv,  gather=gather)
        eigranV = self.eigField.vector_glue(eigF,ranV)
        # return eigranV

        if nw ==-1: return eigranV
        else:       return eigranV[:nw]
    






