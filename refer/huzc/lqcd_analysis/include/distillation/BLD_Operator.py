import include
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np
from include import include_general as general
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_print
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np,Comm_data_exchange
import numpy as np,numpy
import opt_einsum
from opt_einsum import contract
from time import time as timer,time


class BLD_Operator():
    def __init__(self,SaloVec,Neig,Nrv,Lx = 0):
        comm,mpisize, rank = MPI_init(1)
        self.Neig = Neig
        self.Nrv  = Nrv
        if SaloVec is None: 
            self.Lx =  Lx
            self.size = [Lx, Lx, Lx, Lx]
        else:
            self.vec = SaloVec
            self.size = self.vec.size
        MPI_print("BLD_Operator INITIAL successfully.")

    def load_gauge(self,cfg_path:str,grid_size:list):
        import EasyDist_extent  as ED_ext
        self.gauge = ED_ext.Gauge_PYQUDA(cfg_path,grid_size)
        return 0

    def add_wight_2d(self, vzdv, Neig,Nrv):

        if not len(vzdv.shape) ==3: raise ValueError("vzdv shape not equal to 3,[t,ne,ne]")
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

    def add_wight_2d_sub(self, vzdv, Neig,Nrv):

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
                    w = 0
                else:
                    raise ValueError
                vzdv_new[:,i,j] = w * vzdv[:,i,j]  

        return vzdv_new

    def add_wight_2d_Tdir(self, vzdv, Neig,Nrv):

        if not len(vzdv.shape) ==3: raise ValueError("vzdv shape not equal to 3")
        Nv = self.size[0]*self.size[1]*self.size[2]*3
        vzdv_new = numpy.zeros_like(vzdv,dtype=complex)

        MPI_print(f"===>add wight \t Nv={Nv} \t Neig={Neig} \t Nrv={Nrv}<===")

        if Nrv==0:
            w0 = 0           
            w1 = 0
        else: 
            w0 = (Nv - Neig)/Nrv
        for i in range(Neig+Nrv):
            for j in range(Neig+Nrv):
                if i<Neig and j<Neig: w = 1
                elif ( (i>=Neig and j<Neig ) or (i<Neig and j>=Neig) ):  w = w0
                else: w = w0**2
                vzdv_new[:,i,j] = w * vzdv[:,i,j]  
        return vzdv_new[:,:(Neig+Nrv),:(Neig+Nrv)]






    def vdv_singleT(self,ne,t_global, Px, Py, Pz, field=None):
        """Contract a time slice; an optional loaded field avoids disk I/O."""
        import cupy
        comm,mpisize, rank = MPI_init(1)

        backend =include.get_backend()

        Nx = self.size[0]
        Ny = self.size[1]
        Nz = self.size[2]
        Nc = 3

        eig_cp = self.vec.load_eigenField_t(t_global, ne) if field is None else field[:ne]

        def VDV_contract( ):
            mom = np.array([Pz, Py, Px])
            # coordinates vector 
            z,y,x = np.meshgrid(np.arange(Nz), np.arange(Ny), np.arange(Nx), indexing='ij')
            cords = np.stack((z,y,x), axis=-1)
            phase = np.exp(-2*1j*np.pi/Nx*contract("zyxv,v->zyx", cords, mom)) 
            phase_x = np.concatenate( (phase.reshape(Nz,Ny,Nx,1),phase.reshape(Nz,Ny,Nx,1),phase.reshape(Nz,Ny,Nx,1)),axis=3)
            # vdv_t = contract("azyxc,zyxc,bzyxc->ab", backend.asarray(eig_cp).conj(),backend.asarray(phase_x),backend.asarray(eig_cp)) 
            vdv_t = backend.zeros((ne,ne),dtype=complex)
            for x in range(Nx):
                vx = backend.asarray(eig_cp[...,x,:])
                vdv_t += contract(
                            "azyc,zyc,bzyc->ab", 
                            vx.conj(),
                            backend.asarray(phase_x[...,x,:]),
                            vx
                        ) 
            if backend==cupy: vdv_t = vdv_t.get()
            return vdv_t

        return VDV_contract()



    def vdv(self, Plist:list=[0,0,0],nw:int=10,gather=1):  #[Px,Py,Pz]
        import cupy
        backend =include.get_backend()

        t0=timer()
        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)
        comm.Barrier()

        gt = rank
        nt = self.size[3]
        Lt = nt//mpisize
        nx = self.size[0]

        def vdv_t(ne,t, Px, Py, Pz):
            backend =include.get_backend()

            Nx = self.size[0]
            Ny = self.size[1]
            Nz = self.size[2]
            Nc = 3

            eig_cp =  self.vec.load_eigenField_t( t,ne )

            def VDV_contrac( ):
                mom = np.array([Pz, Py, Px])
                # coordinates vector 
                z,y,x = np.meshgrid(np.arange(Nz), np.arange(Ny), np.arange(Nx), indexing='ij')
                cords = np.stack((z,y,x), axis=-1)
                phase = np.exp(-2*1j*np.pi/Nx*contract("zyxv,v->zyx", cords, mom)) 
                phase_x = np.concatenate((phase.reshape(Nz,Ny,Nx,1),phase.reshape(Nz,Ny,Nx,1),phase.reshape(Nz,Ny,Nx,1)),axis=3)
                phase_x_backend = backend.asarray(phase_x)
                # vdv_t = contract("azyxc,zyxc,bzyxc->ab", backend.asarray(eig_cp).conj(),backend.asarray(phase_x),backend.asarray(eig_cp)) 
                vdv_t = backend.zeros((ne,ne),dtype=complex)
                for x in range(Nx):
                    vx = backend.asarray(eig_cp[...,x,:])
                     
                    # vdv_t += contract(
                    #             "azyc,zyc,bzyc->ab", 
                    #             backend.asarray(eig_cp[...,x,:]).conj(),
                    #             backend.asarray(phase_x[...,x,:]),
                    #             backend.asarray(eig_cp[...,x,:])
                    #         ) 

                    vdv_t += contract(
                                "azyc,            zyc,                bzyc->ab", 
                                vx.conj(),  phase_x_backend[...,x,:],   vx
                            ) 

                if backend==cupy: vdv_t = vdv_t.get()
                return vdv_t

            vdv= VDV_contrac()
            del eig_cp
            return  vdv

        vdv = numpy.zeros((Lt,nw,nw), dtype=complex) 
        for it in range(Lt):
            t = rank*Lt+it
            vdv[it] = vdv_t( nw, t, Px=Plist[0],Py=Plist[1],Pz=Plist[2])

        if backend==cupy:general.GPU_clear()
        if gather==1:
            if rank == 0:
                for process in range(1, mpisize):
                    vdv = np.concatenate( ( vdv, comm.recv(source=process, tag=85690)),axis=0)
                tf = timer()
                print( "INFO:",general.get_func_name(), f": calculate vdv with shape [ Lt, Ne, Ne] = {vdv.shape} using {tf-t0} secs.\n")
                return vdv
            else:
                comm.send(vdv,dest=0,tag=85690)
            return None
        else: return vdv

    def vvv_singleT(self,ne,t, Px, Py, Pz):

        import cupy
        backend = include.get_backend()

        Nx = self.size[0]
        Ny = self.size[1]
        Nz = self.size[2]
        Nc = 3

        eigvecs =  backend.asarray(self.vec.load_eigenField_t( t,ne ))

        def VVV_contrac():
            mom = np.array([Pz, Py, Px])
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

            vvv_data = backend.zeros((ne,ne,ne),dtype=complex)
            MPI_print("contraction now:")
            if backend==cupy: general.get_gpu_memory()
            for x in range(Nx):
                vvv_data += (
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
            if backend==cupy: vvv_data = vvv_data.get()
            MPI_print(f"get vvv in t={t} with shape=", vvv_data.shape)
            return vvv_data

        return VVV_contrac()

    def vvv(self,ne:int =-1, Plist:list=[0,0,0],gather:int=1,wightMG=0,memory=15):
        import cupy
        backend = include.get_backend()

        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)
        comm.Barrier()

        gt = rank
        nt = self.size[3]
        Lt = nt//mpisize
        nx = self.size[0]
        
        t0 = timer()
        MPI_print(general.get_func_name(),f": calculate VVV with mpisize={mpisize} under {ne} vectors......\n")
        if ne ==-1: ne = self.Ne

        faker_phase =  backend.zeros((nx,nx),dtype=complex)
        faker_vec   =  backend.zeros((ne,nx,nx),dtype=complex)
        optimal_path, path_info = opt_einsum.contract_path(
            "zy,azy,bzy,czy->abc", faker_phase, faker_vec,faker_vec,faker_vec, 
            optimize='optimal'  # 'greedy'，'optimal'
        )

        def vvv_t(ne,t, Px, Py, Pz):

            Nx = self.size[0]
            Ny = self.size[1]
            Nz = self.size[2]
            Nc = 3

            t0 = timer()
            eigvecs =  backend.asarray(self.vec.load_eigenField_t( t,ne,printSwitch=0 ))
            tf = timer()
            comm.Barrier()
            if root: print(f"VVV:load vector of tsrc={t} use time {tf-t0:.3f}s,",end='')
            # MPI_print(f"contraction vvv in time slice {t}:")
            def VVV_contrac():
                mom = np.array([Pz, Py, Px])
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

                vvv_data = backend.zeros((ne,ne,ne),dtype=complex)

                for x in range(Nx):
                    vvv_data += (
                        contract(
                            "zy,azy,bzy,czy->abc",
                            phase[...,x],eigvecs[...,x, 0],eigvecs[...,x, 1],eigvecs[...,x, 2], optimize=optimal_path,
                        )
                        +contract(
                            "zy,azy,bzy,czy->abc",
                            phase[...,x],eigvecs[...,x, 1],eigvecs[...,x, 2],eigvecs[...,x, 0],optimize=optimal_path,
                        )
                        +contract(
                            "zy,azy,bzy,czy->abc",
                            phase[...,x],eigvecs[...,x, 2],eigvecs[...,x, 0],eigvecs[...,x, 1],optimize=optimal_path,
                        )
                        -contract(
                            "zy,azy,bzy,czy->abc",
                            phase[...,x],eigvecs[...,x, 0],eigvecs[...,x, 2],eigvecs[...,x, 1],optimize=optimal_path,
                        )
                        -contract(
                            "zy,azy,bzy,czy->abc",
                            phase[...,x],eigvecs[...,x, 2],eigvecs[...,x, 1],eigvecs[...,x, 0],optimize=optimal_path,
                        )
                        -contract(
                            "zy,azy,bzy,czy->abc",
                            phase[...,x],eigvecs[...,x, 1],eigvecs[...,x, 0],eigvecs[...,x, 2],optimize=optimal_path,
                        )
                    )
                if backend==cupy: vvv_data = vvv_data.get()
                # MPI_print(f"get vvv in t={t} with shape=", vvv_data.shape)
                return vvv_data
            # del eigvecs
            # general.get_gpu_memory()

            t0 = timer()
            _vvv =  VVV_contrac()
            tf = timer()
            comm.Barrier()
            if root: print(f".   Contraction use time {tf-t0:.3f}s.")

            return  _vvv

        vvv_allt = numpy.zeros( (Lt,ne,ne,ne),  dtype=complex )
        for it in range(Lt):
            t = Lt*rank + it
            if wightMG==0: vvv_allt[it] = vvv_t(ne,t,Plist[0],Plist[1],Plist[2])
            else:          vvv_allt[it] = contract( "abc,abc->abc", vvv_t(ne,t,Plist[0],Plist[1],Plist[2]), wightMG)
            comm.Barrier()
            # if root: print('\n')
            # break
        ##gather data to root
        if gather==1:
            if rank == 0: 
                for process in range(1, mpisize): 
                    vvv_allt = np.concatenate( (vvv_allt , comm.recv(source=process, tag=284)),axis=0)
            else: 
                comm.send(vvv_allt,dest=0,tag=284)
                vvv_allt = None
        MPI_print("Return vvv with shape ",vvv_allt.shape,f" with time {timer()-t0} secs.")
        if backend ==cupy:  
            general.get_gpu_memory()
            general.GPU_clear()

        return vvv_allt


    def vvv_opt(self,ne:int =-1, Plist:list=[0,0,0],gather:int=1,wightMG=0,memory=15):
        """Optimized VVV with the same arguments and MPI layout as ``vvv``.

        Uses complex128 CUDA/HIP pair kernels and BLAS, or NumPy on CPU.
        ``memory`` is a decimal GB device budget, capped at 15 GB. A private
        workspace is reused across time slices and repeated calls; eigenfields
        and results are not cached. The original Nx phase convention is kept.
        Call ``self._vvv_opt_plan.close()`` to release the cached workspace;
        the next vvv_opt call will recreate it. Do not call one object concurrently.
        """
        import operator
        from ._vvv_opt import VVVPlan

        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(1)
        root = (rank == 0)
        comm.Barrier()
        t0 = timer()
        ne = operator.index(ne)
        if ne == -1:
            # BLD_Operator.__init__ stores Neig/Nrv, while some callers set Ne.
            if hasattr(self, "Ne"):
                ne = self.Ne
            elif hasattr(self.vec, "Ne"):
                ne = self.vec.Ne
            else:
                ne = self.Neig + self.Nrv
        ne = operator.index(ne)
        if ne <= 0:
            raise ValueError("ne must be positive, or -1 for all available vectors")
        limit = float(memory)
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("memory must be finite and positive (decimal GB)")
        limit = min(limit, 15.0)
        momentum = tuple(Plist)
        if len(momentum) != 3:
            raise ValueError("Plist must contain (Px, Py, Pz)")

        backend_name = backend.__name__
        device,stream = None,None
        if backend_name == "cupy":
            device = backend.cuda.runtime.getDevice()
            stream = backend.cuda.get_current_stream().ptr
        shape = tuple(self.size[2::-1])
        key = (ne,shape,backend_name,device,stream,limit)
        plan = getattr(self, "_vvv_opt_plan", None)
        if (plan is None or plan._closed or
                getattr(self, "_vvv_opt_plan_key", None) != key):
            if plan is not None:
                plan.close()
            plan = VVVPlan(ne, shape, backend=backend_name,
                           memory_limit_gb=limit, phase_convention="legacy")
            self._vvv_opt_plan = plan
            self._vvv_opt_plan_key = key

        unweighted = np.isscalar(wightMG) and wightMG == 0
        weight = None if unweighted else np.asarray(wightMG)
        if weight is not None and weight.shape != (ne,ne,ne):
            raise ValueError("wightMG must be 0 or have shape (ne,ne,ne)")
        Lt = self.size[3] // mpisize
        vvv_allt = numpy.empty((Lt,ne,ne,ne), dtype=numpy.complex128)
        MPI_print("vvv_opt", f": calculate VVV with mpisize={mpisize} under {ne} vectors...")
        for it in range(Lt):
            t = Lt * rank + it

            t0 = timer()
            # eigvecs =  backend.asarray(self.vec.load_eigenField_t( t,ne,printSwitch=0 ))
            field = self.vec.load_eigenField_t(t, ne,printSwitch=0)
            tf = timer()
            comm.Barrier()
            if root: print(f"VVV_cuda:load vector of tsrc={t} use time {tf-t0:.3f}s,",end='')

            t0 = timer()
            vvv_allt[it] = plan.contract(field, momentum=momentum, return_numpy=True)
            tf = timer()
            comm.Barrier()
            if root: print(f"   Contraction use time {tf-t0:.3f}s.")

            if weight is not None:
                vvv_allt[it] *= weight
            del field
            comm.Barrier()
            # if root:
            #     print()
        if gather == 1:
            if root:
                parts = [vvv_allt]
                for process in range(1, mpisize):
                    parts.append(comm.recv(source=process, tag=284))
                if mpisize > 1:
                    vvv_allt = numpy.concatenate(parts, axis=0)
            else:
                comm.send(vvv_allt, dest=0, tag=284)
                vvv_allt = None
        # MPI_print itself is collective: all ranks must call it after gather,
        # including non-root ranks whose return value is None.
        result_shape = None if vvv_allt is None else vvv_allt.shape
        MPI_print("Return vvv_opt with shape ", result_shape,
                  f" with time {timer()-t0} secs.")
        return vvv_allt

    def add_weight_VVV(self,vvv,weightMG,ne):

        comm, mpisize, rank = MPI_init(1)
        Lt = self.size[3]//mpisize
        vvv_allt = numpy.zeros( (Lt,ne,ne,ne),  dtype=complex )
        for it in range(Lt):
            t = Lt*rank + it
            vvv_allt[it] = contract( "abc,abc->abc", vvv[it,:ne,:ne,:ne], weightMG)
            comm.Barrier()
            # if root: print('\n')
            # break
        # general.GPU_clear()
        MPI_print("INFO:",general.get_func_name(),":Return vvv with shape ",vvv_allt.shape)
        return vvv_allt


    def VlinkV_updata( self,z:int,direc:str,gauge_field:np.array,nw:int ):
        """
            This operator is used to calculate the quasi-PDF OF LAMET.
            OUTPUT: vzdv [NT,Nw,Nw]
        """
        import cupy
        t0=timer()
        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)
        comm.Barrier()
        if root: print("\nINFO:",general.get_func_name(),f": calculate VzdV with {direc} direction and LINK={z} under {nw} vectors......\n")

        import include.gauge_field.shift as shift
        backend = include.get_backend()

        gt = rank
        nt = self.size[3]
        Lt = nt//mpisize
        nx = self.size[0]

        VOV = backend.zeros((Lt,nw,nw), dtype=complex) 
        _vec_field  = numpy.zeros((nw,Lt,nx,nx,nx,3),dtype=complex)
        for it in range(Lt):
            t_g = rank*Lt + it
            _vec_field[:,it,:] = self.vec.load_eigenField_t(t_g)[:nw]
        
        _vec_sf    = numpy.zeros_like(_vec_field)
        for ie in range(nw):  _vec_sf[ie] = shift.shift_4d_MPIT( gauge_field, _vec_field[ie,...], direc, int(z) )
        for it in range(Lt):
            VOV[it]  = contract(
                    "azyxc,bzyxc->ab",
                    backend.asarray(_vec_field[:,it]).conj(),backend.asarray(_vec_sf[:,it])
            )
        comm.Barrier()

        tf=timer()
        MPI_print(general.get_func_name(), f":MPI-RANK{rank}: calculate VzdV with shape [Lt, Ne, Ne] = {VOV.shape} use {tf-t0} secs.")
        if backend==cupy: return VOV.get()
        else: return VOV

    def VlinkV( self,z:int,direc:str,gauge_field:np.array,nw:int,gather=0 ):
        """
            This operator is used to calculate the quasi-PDF OF LAMET.
            OUTPUT: vzdv [NT,Nw,Nw]
        """
        import cupy
        t0=timer()
        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)
        comm.Barrier()
        if root: print("\nINFO:",general.get_func_name(),f": calculate VzdV with {direc} direction and LINK={z} under {nw} vectors......\n")

        import include.gauge_field.shift as shift
        backend = include.get_backend()

        gt = rank
        nt = self.size[3]
        Lt = nt//mpisize
        nx = self.size[0]

        VzdV = backend.zeros((Lt,nw,nw), dtype=complex) 
        for it in range(Lt):
            t = rank*Lt+it
            _vec_field = self.vec.load_eigenField_t(t)[:nw]
            # _vec_field = cupy.asarray( vec_field[:nw,t]  )
            _vec_sf    = backend.zeros_like(_vec_field)
            for ie in range(nw):
                _vec_sf[ie] = shift.shift_3d( 
                    gauge_field[:,it,...], _vec_field[ie,...], direc, int(z) 
                )
            VzdV[it]  = contract(
                    "azyxc,bzyxc->ab",
                    backend.asarray(_vec_field).conj(),backend.asarray(_vec_sf)
            )
            comm.Barrier()
            if root: print('\n')
            comm.Barrier()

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
                comm.send(VzdV,dest=0,tag=159)
                VzdV = None
            if backend==cupy:
                if rank==0:   VzdV = VzdV.get()
                else:         pass
        return VzdV.get()



    def quasiPDF_VlinkV(
            self,zmax:int,direc:str,gauge_field:np.array,nw:int
        ):
        """
            This operator is used to calculate the quasi-PDF OF LAMET.
            OUTPUT: vzdv [NT,Nw,Nw]
        """
        import cupy
        t0=timer()

        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)
        comm.Barrier()
        if root: print("\n",general.get_func_name(),f": calculate VzdV with {direc} direction and LINKMAX={zmax} under {nw} vectors......\n")

        import include.gauge_field.shift as shift
        backend = include.get_backend()

        gt = rank
        nt = self.size[3]
        Lt = nt//mpisize
        nx = self.size[0]

        z_list = list(range(-zmax,zmax+1))

        VzdV = numpy.zeros((len(z_list),Lt,nw,nw), dtype=complex) 
        for it in range(Lt):
            t = rank*Lt+it
            _vec_field = self.vec.load_eigenField_t(t)[:nw]
            iz = -1
            for z in z_list:
                iz = iz + 1
                _vec_sf    = backend.zeros_like(_vec_field)
                for ie in range(nw):  _vec_sf[ie] = shift.shift_3d( gauge_field[:,it,...], _vec_field[ie,...], direc, z )
                VzdV_temp  = contract(
                        "azyxc,bzyxc->ab", backend.asarray(_vec_field).conj(),backend.asarray(_vec_sf)
                )
                VzdV[iz,it] = VzdV_temp.get()  if (backend==cupy) else  VzdV_temp
            comm.Barrier()
            if root: print('\n')
            comm.Barrier()
            # break

        comm.Barrier()

        if rank == 0:
            for process in range(1, mpisize):
                VzdV = np.concatenate( ( VzdV, comm.recv(source=process, tag=159)),axis=1)
        else:
            comm.send(VzdV,dest=0,tag=159)
            VzdV = None

        tf=timer()
        if root: print( "INFO:",general.get_func_name(), f": calculate VzdV with shape [nz, Lt, Ne, Ne] = {VzdV.shape} use {tf-t0} secs.\n")

        comm.Barrier()
        return VzdV

    def weight(self,D,nst):

        def filter_greater_than_b(arr, b):
            import numpy as np
            np_arr = np.array(arr)  
            return np_arr[np_arr >= b].flatten()  

        ne = self.Neig

        nv = (3* self.size[0]**3-ne)
        if nst ==0:
            w0,w1,w2,w3 = 0,0,0,0             
        else:
            w0 =  nv/nst
            w1 =  (nv-1)/(nst-1)
            w2 =  (nv-2)/(nst-2)
            w3 =  (nv-3)/(nst-3)

        def w1d(i): return  w0

        def w2d(i,j):
            if i==j: return w0
            else:    return w0*w1

        # def w3d(i,j,k):
        #     if   (i==j and j==k): return w0
        #     elif (i==j and j!=k) or (i==k and j!=k) or (j==k and i!=j): return w0*w1
        #     else:    return w0*w1*w2
        def w3d(i,j,k):
            if   (i==j and j==k): return w0
            elif (i!=j and j!=k and i!=k): return w0*w1*w2
            else:    return w0*w1*w2
        
        def w4d(i,j,k,l):

            def classify_four_dim_indices():
                # import collections
                from collections import Counter
                # Then use collections.Counter()
                counts = Counter([i, j, k, l])
                freq = sorted(counts.values(), reverse=True)  # 按出现次数降序排列

                if freq[0] == 4:                                       return 1  #? i=j=k=l
                elif freq[0] == 3:                                     return 2  #? i=j=k!=l
                elif freq[0] == 2 and freq[1] == 2:                    return 3  #? i=j!=k=l
                elif freq[0] == 2 and freq[1] == 1 and freq[2] == 1:   return 4  #? i=j!=k!=l
                else:                                                  return 5  #? i!=j!=k!=l
            ca = classify_four_dim_indices()
            if   ca == 1: return w0
            elif (ca == 2 or ca ==3): return w0*w1
            elif (ca==4): return w0*w1*w2
            else: return w0*w1*w2*w3
        
        if D == 1: 
            rw_matrix = numpy.zeros((ne+nst),dtype=float)
            for i in range(ne+nst):
                index = [i]
                _index  = filter_greater_than_b(index,ne)
                if    _index.shape[0] == 0:  rw_matrix[i] = 1
                elif  _index.shape[0] == 1:  rw_matrix[i] = w1d(_index[0])
        elif D == 2: 
            rw_matrix = numpy.zeros((ne+nst,ne+nst),dtype=float)
            for i in range(ne+nst):
                for j in range(ne+nst):
                    index = [i,j]
                    _index  = filter_greater_than_b(index,ne)
                    if    _index.shape[0] == 0:  rw_matrix[i,j] = 1
                    elif  _index.shape[0] == 1:  rw_matrix[i,j] = w1d(_index[0])
                    elif  _index.shape[0] == 2:  rw_matrix[i,j] = w2d(_index[0],_index[1])
            return rw_matrix
        elif D == 3: 
            rw_matrix = numpy.zeros((ne+nst,ne+nst,ne+nst),dtype=float)
            for i in range(ne+nst):
                for j in range(ne+nst):
                    for k in range(ne+nst):
                        index = [i,j,k]
                        _index  = filter_greater_than_b(index,ne)
                        if    _index.shape[0] == 0:  rw_matrix[i,j,k] = 1
                        elif  _index.shape[0] == 1:  rw_matrix[i,j,k] = w1d(_index[0])
                        elif  _index.shape[0] == 2:  rw_matrix[i,j,k] = w2d(_index[0],_index[1])
                        elif  _index.shape[0] == 3:  rw_matrix[i,j,k] = w3d(_index[0],_index[1],_index[2])
        elif D == 4: 
            rw_matrix = numpy.zeros((ne+nst,ne+nst,ne+nst,ne+nst),dtype=float)
            for i in range(ne+nst):
                for j in range(ne+nst):
                    for k in range(ne+nst):
                        for l in range(ne+nst):
                            index = [i,j,k,l]
                            _index  = filter_greater_than_b(index,ne)
                            if    _index.shape[0] == 0:  rw_matrix[i,j,k,l] = 1
                            elif  _index.shape[0] == 1:  rw_matrix[i,j,k,l] = w1d(_index[0])
                            elif  _index.shape[0] == 2:  rw_matrix[i,j,k,l] = w2d(_index[0],_index[1])
                            elif  _index.shape[0] == 3:  rw_matrix[i,j,k,l] = w3d(_index[0],_index[1],_index[2])
                            elif  _index.shape[0] == 4:  rw_matrix[i,j,k,l] = w4d(_index[0],_index[1],_index[2],_index[3])
        return rw_matrix
    

class Vtensor_manager:
    def __init__(self, cla,Ne, bld_ope:BLD_Operator,mom_list=set()):
        assert isinstance(bld_ope, BLD_Operator)
        assert  ( cla=="VDV" or cla=="VVV" )
        self.cla = cla
        self.Ne  = Ne
        MPI_print(f"Vtensor_manager class initilized as [{self.cla}] and Ne={self.Ne}")
        self.bld_ope  = bld_ope 
        self.mom_list = mom_list

    def build_Vtensor(self,):
        comm,mpisize,rank = MPI_init(1)
        MPI_print(f"Begin Building Vtensor for class [{self.cla}] ...")
        self.VT = {}
        self.klist = []
        if len(self.mom_list) ==0:
            MPI_print(f"There is No Vtensor for class [{self.cla}] need to be built.")
            pass
        else:
            for mom in self.mom_list:
                key = (mom[0],mom[1],mom[2])
                self.klist.append(key)
                if   self.cla=="VVV":
                    # vt = self.bld_ope.vvv( ne=self.Ne,Plist=mom,gather=0,memory=16 )
                    vt = self.bld_ope.vvv_opt( ne=self.Ne,Plist=mom,gather=0,memory=16 )
                elif self.cla=="VDV":
                    if self.Ne <=self.bld_ope.Neig:
                        vt = self.bld_ope.vdv( nw=self.Ne,Plist=mom,gather=0 )
                    else:
                        _vt = self.bld_ope.vdv( nw=self.Ne,Plist=mom,gather=0 )
                        vt  = self.bld_ope.add_wight_2d( _vt, Neig=self.bld_ope.Neig, Nrv=self.Ne-self.bld_ope.Neig)
                else:
                    raise ValueError(f"Class type [{self.cla}] not supported in Vtensor_manager.")
                self.VT[key] = Comm_data_exchange(data=vt,axis=0)
                # MPI_print("get tensor with shape ", vt.shape, f" for momentum {mom}")
                if rank==0: print("get tensor with shape ", vt.shape, f" for momentum {mom}")
                comm.Barrier()
                del vt
            MPI_print(f"Finish Vtensor for class [{self.cla}] built.")
            # include.general.GPU_clear()
        include.general.GPU_clear()
        include.general.get_memory()
        if rank==0:
            print("data with momentum list")
            for k in self.VT.keys(): print(k)
        comm.Barrier()
        return 0

    def get_tensor(self, mom,t,src2snk,timeout=10):
        key  = (mom[0],mom[1],mom[2])
        data = self.VT[key].get_data(t,timeout=timeout)
        if    src2snk == "SRC":  
            if   self.cla=="VVV": return data.conj()
            elif self.cla=="VDV": return data.conj().transpose(1,0)
            # return data.conj()
        else: return data


class Vtensor_managerOPT:
    def __init__(self, cla,Ne, bld_ope:BLD_Operator,mom_list=set()):
        assert isinstance(bld_ope, BLD_Operator)
        assert  ( cla=="VDV" or cla=="VVV" )
        self.cla = cla
        self.Ne  = Ne
        MPI_print(f"Vtensor_managerOPT class initilized as [{self.cla}] and Ne={self.Ne}")
        self.bld_ope  = bld_ope 
        self.mom_list = mom_list

    def build_Vtensor(self):
        """Build all momenta, loading only one eigenfield per local time slice."""
        return self.build_Vtensors(self)

    @staticmethod
    def build_Vtensors(*managers, memory=15):
        """Build VVV/VDV tensors together, loading vectors once per time slice.

        Usage: Vtensor_managerOPT.build_Vtensors(vvv_mg, vdv_mg)

        Args:
            managers: Managers sharing the same BLD_Operator. All MPI ranks
                      must supply managers in the same order, with matching
                      momentum sets for each manager.
            memory:   VVVPlan device memory budget in decimal GB, capped at 15.

        Stages: allocate results, create VVV plans, load and contract each
        time slice, then wrap results for MPI access. All managers and momenta
        share the current vector field, which is released before the next load.
        VVV uses the existing chunked VVVPlan; VDV transfers spatial slices
        to the GPU. Results are stored in each manager.VT and remain accessible
        through the existing get_tensor() interface.
        """
        build_start = timer()
        from ._vvv_opt import VVVPlan

        if not managers:
            return 0

        # 1. Validate shared inputs and determine this rank's time range.
        bld_ope = managers[0].bld_ope
        for manager in managers:
            if manager.bld_ope is not bld_ope:
                raise ValueError("Joint tensor managers must share one BLD_Operator")
        if len({id(manager) for manager in managers}) != len(managers):
            raise ValueError("Pass each tensor manager only once")
        if not np.isfinite(memory) or memory <= 0:
            raise ValueError("memory must be finite and positive (decimal GB)")

        comm, mpisize, rank = MPI_init(1)
        total_time_slices = bld_ope.size[3]
        if total_time_slices % mpisize:
            raise ValueError("Temporal extent must be divisible by MPI size")
        local_time_slices = total_time_slices // mpisize
        first_global_time = rank * local_time_slices
        backend = include.get_backend()

        # 2. Allocate host result arrays for each manager and momentum.
        # results[manager][momentum] has shape:
        #   VVV: (local_time_slices, Ne, Ne, Ne)
        #   VDV: (local_time_slices, Ne, Ne)
        # Store contracted tensors here, not vector fields for all time slices.
        results = {}
        active_managers = []
        for manager in managers:
            if manager.Ne <= 0:
                raise ValueError("Ne must be positive")
            manager.VT = {}
            # Sort set-valued momenta so MPI objects are created in the same order.
            manager.klist = sorted(set(tuple(mom) for mom in manager.mom_list))
            if any(len(momentum) != 3 for momentum in manager.klist):
                raise ValueError("Momenta must contain (Px, Py, Pz)")

            ne = manager.Ne
            if manager.cla == "VVV":
                result_shape = (local_time_slices, ne, ne, ne)
            else:
                result_shape = (local_time_slices, ne, ne)

            results[manager] = {}
            for momentum in manager.klist:
                results[manager][momentum] = np.empty(result_shape, dtype=np.complex128)
            if manager.klist:
                active_managers.append(manager)

        # 3. Reuse VVVPlan workspaces across momenta and time slices.
        # VVV managers with the same Ne share a plan; VDV needs no such plan.
        # The finally block releases workspaces even if contraction fails.
        vvv_plans = {}
        try:
            nx, ny, nz = bld_ope.size[:3]
            for manager in active_managers:
                if manager.cla == "VVV" and manager.Ne not in vvv_plans:
                    vvv_plans[manager.Ne] = VVVPlan(
                        manager.Ne,
                        (nz, ny, nx),
                        backend=backend.__name__,
                        memory_limit_gb=min(float(memory), 15.0),
                        phase_convention="legacy",
                    )

            # 4. Loop over time slices first, then managers and momenta.
            # Load the largest requested Ne once; smaller managers use a prefix.
            # Skip vector loading entirely when every momentum list is empty.
            if active_managers:
                vectors_to_load = max(manager.Ne for manager in active_managers)
                for local_t in range(local_time_slices):
                    global_t = first_global_time + local_t

                    load_start = timer()
                    field = bld_ope.vec.load_eigenField_t(
                        global_t, vectors_to_load, printSwitch=0)
                    load_seconds = timer() - load_start

                    contraction_start = timer()
                    try:
                        for manager in active_managers:
                            momentum_results = results[manager]
                            for momentum in manager.klist:
                                if manager.cla == "VVV":
                                    plan = vvv_plans[manager.Ne]
                                    momentum_results[momentum][local_t] = plan.contract(
                                        field[:manager.Ne],
                                        momentum=momentum,
                                        return_numpy=True,
                                    )
                                else:
                                    px, py, pz = momentum
                                    momentum_results[momentum][local_t] = bld_ope.vdv_singleT(
                                        manager.Ne, global_t, px, py, pz, field=field)
                    finally:
                        # Release this field before loading the next time slice.
                        del field

                    contraction_seconds = timer() - contraction_start
                    if rank == 0:
                        print(f"Vtensor: tsrc={global_t}, "
                              f"load vector once {load_seconds:.3f}s, "
                              f"all momenta contraction {contraction_seconds:.3f}s")
        finally:
            for plan in vvv_plans.values():
                plan.close()

        # 5. Apply the existing VDV random-vector weights and wrap for MPI access.
        # axis=0 remains local time, preserving the get_tensor() interface.
        for manager in managers:
            for momentum in manager.klist:
                tensor = results[manager].pop(momentum)
                if manager.cla == "VDV" and manager.Ne > bld_ope.Neig:
                    random_vector_count = manager.Ne - bld_ope.Neig
                    tensor = bld_ope.add_wight_2d(
                        tensor, Neig=bld_ope.Neig, Nrv=random_vector_count)
                manager.VT[momentum] = Comm_data_exchange(data=tensor, axis=0)
                if rank == 0:
                    print(f"get {manager.cla} tensor with shape {tensor.shape} "
                          f"for momentum {momentum}")

        if backend.__name__ == "cupy":
            include.general.GPU_clear()
        comm.Barrier()
        # Count each manager's distinct momenta once, regardless of time slices.
        # Report after the barrier so elapsed time includes waiting for all ranks.
        if rank == 0:
            total_modes = sum(len(manager.klist) for manager in managers)
            mode_details = ", ".join(
                f"{manager.cla}: {len(manager.klist)}" for manager in managers)
            print(f"Vtensor build complete: {total_modes} momentum modes "
                  f"({mode_details}), total time {timer()-build_start:.3f}s.")
        return 0

    def get_tensor(self, mom,t,src2snk,timeout=10):
        key  = (mom[0],mom[1],mom[2])
        data = self.VT[key].get_data(t,timeout=timeout)
        if    src2snk == "SRC":  
            if   self.cla=="VVV": return data.conj()
            elif self.cla=="VDV": return data.conj().transpose(1,0)
            # return data.conj()
        else: return data  



   



