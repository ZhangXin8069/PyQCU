import os
import sys
script_path = os.path.dirname(os.path.abspath(__file__))
text_file_path = os.path.join(script_path, "path_ED.txt")
easy_dist=open(text_file_path,'r').readline().strip('\n')
# easy_dist = "/public/home/huzhch_p/application/EasyDistillation/"
sys.path.append(easy_dist) 

lqcd_analysis = "../"
sys.path.append(lqcd_analysis) 
import include
from include import MPI_init,MPI_gather_np,MPI_print
from include import distillation as dist
# from include import MPI_init,MPI_gather_np
# comm,mpisize, rank = MPI_init()


from opt_einsum import contract
from lattice import PerambulatorGenerator
import numpy as np,numpy
from include import include_general as general
from time import perf_counter
from timeit import default_timer as timer


class Peram_v2(PerambulatorGenerator):
    from pyquda import enum_quda, getMPIRank
    from pyquda_utils import core
    from pyquda_utils.core import gatherLattice
    from lattice import GaugeFieldIldg, EigenvectorNpy, EigenvectorGenerator, Nc, Nd
    from lattice import set_backend, get_backend, check_QUDA
    from lattice import PerambulatorGenerator, PerambulatorNpy


    def add_ranV(self,ranV:dist.Random_vector):
        self.ranV = ranV
        return 0

    def load_gaugeF(self,key:str):
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        import numpy as np
        from pyquda_utils import core
        from pyquda_utils import io

        backend = get_backend()
        set_backend("numpy")

        Lx, Ly, Lz, Lt = self.latt_info.size
        gx, gy, gz, gt = self.latt_info.grid_coord

        self.gauge_field_smear = io.readQIOGauge(self.gauge_field.load(key).file)
        set_backend(backend)
        return 0

    def pass_gaugeF(self,gauge):
        self.gauge_field_smear = gauge
        MPI_print("Peram load gauge directly")
        self.gauge_field_smear.hypSmear(0, 0.75,0.6,0.3,4,compute_qcharge=True)
        return 0

    def load_gauge_QED(self,gauge):
        self.gauge_field_smear = gauge
        self.gauge_field_smear.hypSmear(0, 0.75,0.6,0.3,4,compute_qcharge=True)
        MPI_print("Peram load gauge")
        self.QED = 1
        return 0
 
    def add_gauge_phase(self,phase):

        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        self.gauge_field_smear.data = contract(
            "dwtzyxab,dwtzyx->dwtzyxab", 
            self.gauge_field_smear.data, 
            backend.asarray(phase)
        )
        return 0


    def load_eigV(self,ne=-1):
        """
            Input ne is a turning parameter. Number of eigen-vectors be considered. 
            We have calculate Salo_eigen.Ne vector. 
            However, we should consider to many eig-vecs.
            So, we just load ne eig-vecs when calculation.
            ne <= Salo_eigen.Ne
        """                 # comm = MPI.COMM_WORLD
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        import numpy as np,numpy

        from pyquda_utils import core
        from pyquda_utils import io

        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)

        backend = get_backend()
        Lx, Ly, Lz, Lt = self.latt_info.size
        gx, gy, gz, gt = self.latt_info.grid_coord

        if ne ==-1:  Ne = self.eigenvector.Ne
        else      :  Ne = ne 

        self.Ne = Ne
        # print(self.Ne)
        # self._VSV = backend.zeros((Lt, Ns, Ns, self.Ne, self.Ne), self.contract_prec)
        # self._VSV = numpy.zeros((Lt, Ns, Ns, self.Ne, self.Ne), self.contract_prec)
        comm.Barrier()
        set_backend("numpy")

        # for pro in range(mpisize//4):
        for pro in range(mpisize):
            if rank == pro:
                print(f"INFO:RANK {rank} begin loading vectors...............................................")
                eigenvector_data_dagger = np.zeros((Ne, Lt, Lz, Ly, Lx, Nc), self.contract_prec)
                for it in range(Lt):
                    t = gt*Lt + it
                    eigen_tem = self.eigenvector.load_eigenField_t(t=t)  ##[Ne,Nz,Ny,Nx,3]
                    eigenvector_data_dagger[:,it] = eigen_tem[:, gz * Lz : (gz + 1) * Lz, gy * Ly : (gy + 1) * Ly, gx * Lx : (gx + 1) * Lx].conj()
                print(general.get_func_name(), f":MpiRank{rank}: load eigenvector with shape {eigenvector_data_dagger.shape} ")
                self._eigenvector_data_dagger = numpy.asarray(core.cb2(eigenvector_data_dagger, [1, 2, 3, 4]))
                del eigen_tem
                del eigenvector_data_dagger
                print(f"INFO:RANK {rank} finish loading vectors...............................................\n")
            comm.Barrier()

        for process in range(mpisize):
            if rank==process:
                # print(general.get_func_name(),":rank-",rank,":End Load.")
                print(general.get_func_name(),":rank-",rank,"::load eig-vecs and shape is ",self._eigenvector_data_dagger.shape)
            comm.Barrier()
        set_backend(backend)
        return 0

    def loadEigVComm(self,ne=-1,timeout=30.0):
        """
            Input ne is a turning parameter. Number of eigen-vectors be considered. 
            We have calculate Salo_eigen.Ne vector. 
            However, we should consider to many eig-vecs.
            So, we just load ne eig-vecs when calculation.
            ne <= Salo_eigen.Ne
        """                 # comm = MPI.COMM_WORLD
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        import numpy as np,numpy

        from pyquda_utils import core
        from pyquda_utils import io

        comm,mpisize, rank = MPI_init(1)
        root = (rank==0)

        backend = get_backend()
        Lx, Ly, Lz, Lt = self.latt_info.size
        gx, gy, gz, gt = self.latt_info.grid_coord

        if ne ==-1:  Ne = self.eigenvector.Ne
        else      :  Ne = ne 

        self.Ne = Ne
        comm.Barrier()
        set_backend("numpy")
        assert (self.eigenvector.commExchange == 1), "Error: the eigenvector should be loaded with commExchange = 1 for InitVectorCommExchange() .Please perfermance initial CommExchange function and try again."

        MPI_print(f"INFO:RANK {rank} begin loading vectors...............................................")
        eigenvector_data_dagger = np.zeros((Ne, Lt, Lz, Ly, Lx, Nc), self.contract_prec)
        for it in range(Lt):
            t = gt*Lt + it
            eigen_tem = self.eigenvector.getVComm(t=t,timeout=timeout)  ##[Ne,Nz,Ny,Nx,3]
            eigenvector_data_dagger[:,it] = eigen_tem[:, gz * Lz : (gz + 1) * Lz, gy * Ly : (gy + 1) * Ly, gx * Lx : (gx + 1) * Lx].conj()
        print(general.get_func_name(), f":MpiRank{rank}: load eigenvector with shape {eigenvector_data_dagger.shape} ")
        self._eigenvector_data_dagger = numpy.asarray(core.cb2(eigenvector_data_dagger, [1, 2, 3, 4]))
        del eigen_tem
        del eigenvector_data_dagger
        MPI_print(f"INFO:RANK {rank} finish loading vectors...............................................\n")
        comm.Barrier()
        MPI_print("load eig-vecs and shape is ",self._eigenvector_data_dagger.shape)
        set_backend(backend)
        return 0

    def addVec(self,vec):
        comm, mpisize, rank = MPI_init(0)
        self.Ne = vec.shape[0]
        self._eigenvector_data_dagger = vec
        MPI_print(f"INFO:RANK {rank} add vector with shape {vec.shape} ")
        return 0 


    def load_ranV(self,ne=-1):
        """
            Input ne is a turning parameter. Number of eigen-vectors be considered. 
            We have calculate Salo_eigen.Ne vector. 
            However, we should consider to many eig-vecs.
            So, we just load ne eig-vecs when calculation.
            ne <= Salo_eigen.Ne
        """                     # comm = MPI.COMM_WORLD
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        import numpy as np,numpy
        from pyquda_utils import core
        from pyquda_utils import io
        


        comm,mpisize, rank = MPI_init(1)
        root    = (rank==0)

        backend = get_backend()
        set_backend("numpy")

        Lx, Ly, Lz, Lt = self.latt_info.size
        gx, gy, gz, gt = self.latt_info.grid_coord

        self._eigenvector_data_dagger = numpy.asarray( self._eigenvector_data_dagger.get()   )

        if ne ==-1:
            # Ne = self.ranV.Ne      # number of rand vectors be considered
            self.Nrv  = self.ranV.Nrv
        else:
            self.Nrv = ne

        self._VSV = backend.zeros((Lt, Ns, Ns, self.Nrv, self.Ne), self.contract_prec)
        comm.Barrier()

        rvec_data = self.ranV.load_eigenField_MPI(ne,gather=0) 
        rvec_data = rvec_data.transpose(1,0,2,3,4,5)                        #(Nt, Ne, Nz, Ny, Nx,3)
        print(general.get_func_name(), f":MpiRank{rank}: load rand vector with shape {rvec_data.shape} ")

        rvec_data_dagger = np.zeros((self.Nrv, Lt, Lz, Ly, Lx, Nc), self.contract_prec)
        set_backend("numpy")
        for e in range(self.Nrv):
            for t in range(Lt):
                rvec_data_dagger[e, t] = rvec_data[
                    t,           e, gz * Lz : (gz + 1) * Lz, gy * Ly : (gy + 1) * Ly, gx * Lx : (gx + 1) * Lx
                ].conj()
    
        set_backend(backend)
        self._rvec_data_dagger = backend.asarray(core.cb2(rvec_data_dagger, [1, 2, 3, 4]))

        for process in range(mpisize):
            if rank==process:
                print(general.get_func_name(),":rank-",rank,"::load rand-vecs and shape is ",self._rvec_data_dagger.shape)
            comm.Barrier()
        set_backend(backend)

        return 0


    def load(self, key: str, ne=-1):
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        from mpi4py import MPI
        from mpi4py.util import pkl5
        import numpy as np
        from pyquda_utils import core
        from pyquda_utils import io


        # comm = MPI.COMM_WORLD
        comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
        rank = comm.Get_rank()
        mpisize = comm.Get_size()
        root    = (rank==0)

        backend = get_backend()
        set_backend("numpy")

        Lx, Ly, Lz, Lt = self.latt_info.size
        gx, gy, gz, gt = self.latt_info.grid_coord
        if ne ==-1:
            Ne = self.eigenvector.Ne       
        else:
            Ne = ne 
        self.Ne = Ne          # the Ne is eigen_vectors Ne
        self._VSV = backend.zeros((Lt, Ns, Ns, self.Ne, self.Ne), self.contract_prec)
        self.gauge_field_smear = io.readQIOGauge(self.gauge_field.load(key).file)

        comm.Barrier()

        eigenvector_data = self.eigenvector.load_eigenField_MPI(ne,gather=0) 
        eigenvector_data = eigenvector_data.transpose(1,0,2,3,4,5)  

        eigenvector_data_cb2  = np.zeros((Ne, Lt, Lz, Ly, Lx, Nc), self.contract_prec)
        _eigenvector_data_cb2 = np.zeros((Ne, Lt, Lz, Ly, Lx, Nc), self.contract_prec)
        for e in range(Ne):
            for t in range(Lt):
                _eigenvector_data_cb2[e, t] = eigenvector_data[
                    t, e, gz * Lz : (gz + 1) * Lz, gy * Ly : (gy + 1) * Ly, gx * Lx : (gx + 1) * Lx
                ]

    
        # set eigenvector_data_cb2 on cpu mem
        eigenvector_data_cb2   = _eigenvector_data_cb2
        eigenvector_data_cb2   = np.asarray(core.cb2(eigenvector_data_cb2.reshape(Ne, Lt, Lz, Ly, Lx, Nc), [1, 2, 3, 4]))
        self._eigenvector_data = eigenvector_data_cb2
        del eigenvector_data_cb2 
        del _eigenvector_data_cb2

        for process in range(mpisize):
            if rank==process:
                print("rank-",rank,":End Load.")
                print(self._eigenvector_data.shape)
            comm.Barrier()
        set_backend(backend)
        return 0


    def calc(self, t: int,QED=0 ):
        import cupy as cp
        from pyquda.field import LatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        comm,mpisize, rank = MPI_init()
        import cupy as cp


        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        Ne = self.Ne    
        eigenvector_dagger = cp.asarray(self._eigenvector_data_dagger)
        dirac = self.dirac

        if QED==1:  
            self.gauge_field_smear.hypSmear(0, 0.75,0.6,0.3,4,compute_qcharge=True)
            dirac.setReconstruct(cuda=18, sloppy=18, precondition=18, eigensolver=18)
            MPI_print("QED setting:  Dirac Reconstruct!!")
        dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

        gx, gy, gz, gt = self.latt_info.grid_coord

        SV  = self._SV
        VSV = self._VSV

        from time import perf_counter
        # for eigen in range(Ne):
        with dirac.useGauge(self.gauge_field_smear):                    # loadGauge after
            for eigen in range(Ne):

                cp.cuda.runtime.deviceSynchronize()
                s = perf_counter()

                for spin in range(Ns):
                    V = LatticeFermion(latt_info)  # V.data is double prec.
                    data = V.data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
                    if gt * Lt <= t and (gt + 1) * Lt > t:
                        data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                            eigenvector_dagger[eigen, :, t % Lt, :, :, :, :].conj()
                        )  # [Ne, etzyx, Nc]
                    SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc)  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)

                cp.cuda.runtime.deviceSynchronize()
                invert_time = perf_counter() - s

                s = perf_counter()

                VSV[:, :, :, :, eigen] = contract(
                    "ketzyxa,etzyxija->tijk", cp.asarray(eigenvector_dagger), cp.asarray(SV), optimize=True
                )
                contraction_time = perf_counter() - s

                # print for check device mem
                free, total = cp.cuda.runtime.memGetInfo()
                if rank==0: print(
                    f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
                )
                comm.Barrier()

                used_memory, available_memory = general.get_memory(1)

                if eigen==0:
                    used_memory, available_memory = general.get_memory()
                    MPI_print("Used memory:", used_memory,".","Available memory:", available_memory,".\n")

                # print("Used memory:", used_memory,".","Available memory:", available_memory,".\n")
        return VSV                          ##(NtSnk,spin,spin,NeSnk,NeSrc)

    def calc_mrhs(self, t: int,Tcupy:int=0, QED:bool=False, restart=0):
        import cupy as cp
        from pyquda.field import LatticeFermion,MultiLatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        comm,mpisize, rank = MPI_init()
        import cupy as cp

        dirac = self.dirac
        if QED==1:  
            self.gauge_field_smear.hypSmear(0, 0.75,0.6,0.3,4,compute_qcharge=True)
            dirac.setReconstruct(cuda=18, sloppy=18, precondition=18, eigensolver=18)
            if rank==0:  print("QED setting:  Dirac Reconstruct!!")
        # self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after  last pyquda version
        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        Ne = self.Ne                                                    # huzhch

        if Tcupy==1: eigenvector_dagger = cp.asarray(self._eigenvector_data_dagger)
        else:        eigenvector_dagger = numpy.asarray(self._eigenvector_data_dagger)
        gx, gy, gz, gt = self.latt_info.grid_coord

        SV  = self._SV
        VSV = self._VSV

        with dirac.useGauge(self.gauge_field_smear):                    # loadGauge after
            for eigen in range(Ne):
                cp.cuda.runtime.deviceSynchronize()
                s = perf_counter()

                #! inversion
                V_MRHS =MultiLatticeFermion(latt_info,4)         # V.data is double prec.
                for spin in range(Ns):
                    data = V_MRHS[spin].data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
                    if gt * Lt <= t and (gt + 1) * Lt > t:
                        data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                            eigenvector_dagger[eigen, :, t % Lt, :, :, :, :].conj()
                        )       # [Ne, etzyx, Nc]
                if restart==0:  SV_MRHS = dirac.invertMultiSrc(V_MRHS)
                else:           SV_MRHS = dirac.invertMultiSrcRestart(V_MRHS,restart)
                for spin in range(Ns):  SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] =  SV_MRHS[spin].data.reshape(Vol,Ns,Nc) 

                cp.cuda.runtime.deviceSynchronize()
                invert_time = perf_counter() - s
                s = perf_counter()

                #! projection to eigen-vector
                for ne in range(Ne):
                    _eigField = backend.asarray(eigenvector_dagger[ne,...])
                    VSV[..., ne,eigen] = contract(
                        "etzyxa,etzyxija->tij", cp.asarray(_eigField), cp.asarray(SV), optimize=True
                    )

                #! print for check device mem
                free, total = cp.cuda.runtime.memGetInfo()
            #     MPI_print(
            # f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
            #     )
                comm.Barrier()
                contraction_time = perf_counter() - s
                if rank==0: print(
            f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
                )


                if eigen==0:
                    used_memory, available_memory = general.get_memory()
                    MPI_print("Used memory:", used_memory,".","Available memory:", available_memory,".\n")
        return VSV                          ##(NtSnk,spin,spin,NeSnk,NeSrc)





    def calc_contraForT(self, t: int,Tcupy:int):
        import cupy as cp
        from pyquda.field import LatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        comm,mpisize, rank = MPI_init()
        import cupy as cp

        self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        # Ne = self.eigenvector.Ne
        Ne = self.Ne    # huzhch

        # eigenvector = self._eigenvector_data
        if Tcupy==1: eigenvector_dagger = cp.asarray(self._eigenvector_data_dagger)
        else:        eigenvector_dagger = numpy.asarray(self._eigenvector_data_dagger)
        dirac = self.dirac
        gx, gy, gz, gt = self.latt_info.grid_coord

        SV  = self._SV
        VSV = self._VSV

        from time import perf_counter
        # for eigen in range(Ne):
        for eigen in range(Ne):

            cp.cuda.runtime.deviceSynchronize()
            s = perf_counter()

            for spin in range(Ns):
                V = LatticeFermion(latt_info)  # V.data is double prec.
                data = V.data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
            if gt * Lt <= t and (gt + 1) * Lt > t:
                    data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                        eigenvector_dagger[eigen, :, t % Lt, :, :, :, :].conj()
                    )  # [Ne, etzyx, Nc]
            SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc)  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)

            cp.cuda.runtime.deviceSynchronize()
            invert_time = perf_counter() - s

            s = perf_counter()

            for t in range(Lt):
                VSV[t, :, :, :, eigen] = contract(
                    "kezyxa,ezyxija->ijk", cp.asarray(eigenvector_dagger[:,:,t,...]), cp.asarray(SV[:,t,...]), optimize=True
                )
            contraction_time = perf_counter() - s

            # print for check device mem
            free, total = cp.cuda.runtime.memGetInfo()
            print(
                f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
            )
            if rank == 0:
                used_memory, available_memory = general.get_memory()
                print("Used memory:", used_memory,".","Available memory:", available_memory,".\n")

        return VSV                          ##(NtSnk,spin,spin,NeSnk,NeSrc)

    def calc_contraForNe(self, t: int,Tcupy:int=0):
        import cupy as cp
        from pyquda.field import LatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        comm,mpisize, rank = MPI_init()

        self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        # Ne = self.eigenvector.Ne
        Ne = self.Ne    # huzhch

        # eigenvector = self._eigenvector_data
        if Tcupy==1: eigenvector_dagger = cp.asarray(    self._eigenvector_data_dagger )
        else:        eigenvector_dagger = numpy.asarray( self._eigenvector_data_dagger )
        dirac = self.dirac
        gx, gy, gz, gt = self.latt_info.grid_coord

        # SV  = self._SV
        SV = backend.zeros(
             (2, Lt, Lz, Ly, Lx // 2, Ns, Ns, Nc), self.contract_prec
        ) 
        # VSV = self._VSV
        # VSV = numpy.zeros((Lt, Ns, Ns, self.Ne, self.Ne), self.contract_prec)
        VSV = backend.zeros((Lt, Ns, Ns, self.Ne, self.Ne), self.contract_prec)

        from time import perf_counter
        for eigen in range(Ne):

            backend.cuda.runtime.deviceSynchronize()

            s = perf_counter()
            for spin in range(Ns):
                V = LatticeFermion(latt_info)  # V.data is double prec.
                data = V.data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
                if gt * Lt <= t and (gt + 1) * Lt > t:
                    data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                        eigenvector_dagger[eigen, :, t % Lt, :, :, :, :].conj()
                    )  # [Ne, etzyx, Nc]
                # SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc)  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)
                SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc)  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)

            cp.cuda.runtime.deviceSynchronize()
            invert_time = perf_counter() - s

            s = perf_counter()
            for ne in range(Ne):
                _eigField = backend.asarray(eigenvector_dagger[ne,...])
                VSV[..., ne,eigen] = contract(
                    "etzyxa,etzyxija->tij",_eigField, SV, optimize = True
                )
                # VSV[..., ne,eigen] = contract(
                #     "etzyxa,etzyxija->tij",_eigField, SV, optimize = True
                # ).get()
            contraction_time = perf_counter() - s

            # print for check device mem
            free, total = cp.cuda.runtime.memGetInfo()
            MPI_print(
                f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
            )
            general.get_memory()
            comm.Barrier()

        return VSV.get()                          ##(NtSnk,spin,spin,NeSnk,NeSrc)


    def calc_contraGroup(self, t: int,Tcupy:int=0,ng:int=5):
        import cupy as cp
        from pyquda.field import LatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        comm,mpisize, rank = MPI_init()
        import cupy as cp

        self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        # Ne = self.eigenvector.Ne
        Ne = self.Ne    # huzhch

        # eigenvector = self._eigenvector_data
        if Tcupy==1: eigenvector_dagger = cp.asarray(self._eigenvector_data_dagger)
        else:        eigenvector_dagger = numpy.asarray(self._eigenvector_data_dagger)
        dirac = self.dirac
        gx, gy, gz, gt = self.latt_info.grid_coord

        # SV  = self._SV
        VSV = self._VSV

        from time import perf_counter
        # for eigen in range(Ne):

        assert Ne%ng==0
        Ng = int(Ne/ng)
        # SVg = backend.zeros((ng,2, Lt, Lz, Ly, Lx // 2, Ns, Ns, Nc), self.contract_prec)
        SVg = numpy.zeros((ng,2, Lt, Lz, Ly, Lx // 2, Ns, Ns, Nc), self.contract_prec)

        for IG in range(Ng):
            for ig in range(ng):
                eigen = IG*ng+ig
            # for eigen in range(Ne):

                cp.cuda.runtime.deviceSynchronize()
                s = perf_counter()

                for spin in range(Ns):
                    V = LatticeFermion(latt_info)  # V.data is double prec.
                    data = V.data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
                    if gt * Lt <= t and (gt + 1) * Lt > t:
                        data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                            eigenvector_dagger[eigen, :, t % Lt, :, :, :, :].conj()
                        )  # [Ne, etzyx, Nc]
                    SVg[ig].reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc).get()  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)

                cp.cuda.runtime.deviceSynchronize()
                invert_time = perf_counter() - s
                s = perf_counter()

                free, total = cp.cuda.runtime.memGetInfo()
                print(
                    f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
                )

            for t in range(Lt):
                eig_dagger_cp = cp.asarray(eigenvector_dagger[:,:,t,...]) 
                for ig in range(ng):
                    eigen = IG*ng+ig
                    VSV[t, :, :, :, eigen] = contract(
                        "kezyxa,ezyxija->ijk",eig_dagger_cp , cp.asarray(SVg[ig,:,t,...]), optimize=True
                    )
                contraction_time = perf_counter() - s

                # print for check device mem
                free, total = cp.cuda.runtime.memGetInfo()
            print(
                f"contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
            )

            if rank == 0:
                used_memory, available_memory = general.get_memory()
                print("Used memory:", used_memory,".","Available memory:", available_memory,".\n")

        return VSV                          ##(NtSnk,spin,spin,NeSnk,NeSrc)

    def calc_contraGroupNe(self, t: int,Tcupy:int=0,ng:int=5):
        import cupy as cp
        from pyquda.field import LatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        comm,mpisize, rank = MPI_init()
        import cupy as cp

        print(f"INFO:Contraction with Ne.......")

        self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        Ne = self.Ne                        

        if Tcupy==1: eigenvector_dagger = cp.asarray(self._eigenvector_data_dagger)
        else:        eigenvector_dagger = numpy.asarray(self._eigenvector_data_dagger)

        dirac = self.dirac
        gx, gy, gz, gt = self.latt_info.grid_coord

        VSV = self._VSV

        from time import perf_counter

        assert Ne%ng==0
        Ng  = int(Ne/ng)
        # SVg = backend.zeros((ng,2, Lt, Lz, Ly, Lx // 2, Ns, Ns, Nc), self.contract_prec)
        SVg = numpy.zeros((ng,2, Lt, Lz, Ly, Lx // 2, Ns, Ns, Nc), self.contract_prec)

        for IG in range(Ng):
            ##Inv
            for ig in range(ng):
                eigen = IG*ng+ig
            # for eigen in range(Ne):
                cp.cuda.runtime.deviceSynchronize()
                s = perf_counter()

                for spin in range(Ns):
                    V = LatticeFermion(latt_info)                   # V.data is double prec.
                    data = V.data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
                    if gt * Lt <= t and (gt + 1) * Lt > t:
                        data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                            eigenvector_dagger[eigen, :, t % Lt, :, :, :, :].conj()
                        )                                           # [Ne, etzyx, Nc]
                    # SVg[ig].reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc)  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)
                    SVg[ig].reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc).get()  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)

                cp.cuda.runtime.deviceSynchronize()
                invert_time = perf_counter() - s
                s = perf_counter()

                free, total = cp.cuda.runtime.memGetInfo()
                print(
                    f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
                )

            #Contraction in a group
            for ne in range(Ne):        #nesink
                eig_dagger_cp = backend.asarray(eigenvector_dagger[ne,...]) 
                for ig in range(ng):    #loop ig, a contraction group
                    ie = IG*ng+ig
                    VSV[..., ne, ie] = contract(
                        # "etzyxa,etzyxija->tij",eig_dagger_cp , backend.asarray(SVg[ig,...]), optimize=True
                        "etzyxa,etzyxija->tij",eig_dagger_cp , backend.asarray(SVg[ig,...]), optimize=True
                    )
                contraction_time = perf_counter() - s
            free, total = cp.cuda.runtime.memGetInfo()
            MPI_print(
                f"contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
            )
            used_memory, available_memory = general.get_memory()
            MPI_print("Used memory:", used_memory,".","Available memory:", available_memory,".\n")

        return VSV                          ##(NtSnk,spin,spin,NeSnk,NeSrc)

    def calc_ansym(self, t: int,nsrc:int):
        import cupy as cp
        from pyquda.field import LatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        comm,mpisize, rank = MPI_init()
        import cupy as cp

        self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        # Ne = self.eigenvector.Ne
        Ne = self.Ne    # huzhch
        # eigenvector = self._eigenvector_data
        eigenvector_dagger = self._eigenvector_data_dagger
        dirac = self.dirac
        gx, gy, gz, gt = self.latt_info.grid_coord

        SV  = self._SV
        VSV = self._VSV

        from time import perf_counter
        for eigen in range(nsrc):

            cp.cuda.runtime.deviceSynchronize()
            s = perf_counter()

            for spin in range(Ns):
                V = LatticeFermion(latt_info)  # V.data is double prec.
                data = V.data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
                if gt * Lt <= t and (gt + 1) * Lt > t:
                    data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                        eigenvector_dagger[eigen, :, t % Lt, :, :, :, :].conj()
                    )  # [Ne, etzyx, Nc]
                SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc)  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)

            cp.cuda.runtime.deviceSynchronize()
            invert_time = perf_counter() - s

            s = perf_counter()

            VSV[:, :, :, :, eigen] = contract(
                "ketzyxa,etzyxija->tijk", cp.asarray(eigenvector_dagger), cp.asarray(SV), optimize=True
            )
            contraction_time = perf_counter() - s

            # print for check device mem
            free, total = cp.cuda.runtime.memGetInfo()
            print(
                f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
            )
            if rank == 0:
                used_memory, available_memory = general.get_memory()
                print("Used memory:", used_memory,".","Available memory:", available_memory,".\n")
        return VSV  ##(NtSnk,spin,spin,NeSnk,NeSrc)

    def calc_randV(self, t: int,nsrc:int):
        import cupy as cp
        from pyquda.field import LatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        comm,mpisize, rank = MPI_init()
        import cupy as cp

        self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        # Ne = self.eigenvector.Ne
        Ne = self.Ne    # huzhch
        # eigenvector = self._eigenvector_data
        eigenvector_dagger = self._eigenvector_data_dagger
        # ranv_dagger        = self._r
        dirac = self.dirac
        gx, gy, gz, gt = self.latt_info.grid_coord

        SV  = self._SV
        VSV = self._VSV

        from time import perf_counter
        for eigen in range(nsrc):

            cp.cuda.runtime.deviceSynchronize()
            s = perf_counter()

            for spin in range(Ns):
                V = LatticeFermion(latt_info)  # V.data is double prec.
                data = V.data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
                if gt * Lt <= t and (gt + 1) * Lt > t:
                    data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                        eigenvector_dagger[eigen, :, t % Lt, :, :, :, :].conj()
                    )  # [Ne, etzyx, Nc]
                SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc)  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)

            cp.cuda.runtime.deviceSynchronize()
            invert_time = perf_counter() - s

            s = perf_counter()

            VSV[:, :, :, :, eigen] = contract(
                "ketzyxa,etzyxija->tijk", cp.asarray(self._rvec_data_dagger), cp.asarray(SV), optimize=True
            )
            contraction_time = perf_counter() - s

            # print for check device mem
            free, total = cp.cuda.runtime.memGetInfo()
            print(
                f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
            )
            if rank == 0:
                used_memory, available_memory = general.get_memory()
                print("Used memory:", used_memory,".","Available memory:", available_memory,".\n")
        return VSV  ##(NtSnk,spin,spin,NeSnk,NeSrc)






    # def calc_contractRanV(self,t, Nsrc):
    #     import cupy as cp
    #     from pyquda.field import LatticeFermion
    #     from lattice import set_backend, get_backend, Ns, Nc,Nd
    #     backend = get_backend()

    #     self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

    #     latt_info = self.latt_info
    #     Lx, Ly, Lz, Lt = latt_info.size
    #     Vol = Lx * Ly * Lz * Lt
    #     # Ne = self.eigenvector.Ne
    #     Ne = self.Ne    # huzhch
    #     eigenvector = self._eigenvector_data
    #     ranV        = self._ranV_data
    #     dirac = self.dirac
    #     gx, gy, gz, gt = self.latt_info.grid_coord

    #     SV  = self._SV
    #     # self._VSV_ranV = backend.zeros((Lt, Ns, Ns, self.Nrv, self.Ne), self.contract_prec)
    #     # VSV =  self._VSV_ranV 
    #     VSV = backend.zeros((Lt, Ns, Ns, self.Nrv, Nsrc), self.contract_prec)  #(tsnk, spin, spin, Netsk, Netsc)

    #     for eigen in range(Nsrc):
    #         s = perf_counter()
    #         for spin in range(Ns):
    #             V = LatticeFermion(latt_info)  # V.data is double prec.
    #             data = V.data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
    #             if gt * Lt <= t and (gt + 1) * Lt > t:
    #                 data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
    #                     eigenvector[eigen, :, t % Lt, :, :, :, :]
    #                 )  # [Ne, etzyx, Nc]
    #             SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc)  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)

    #         invert_time = perf_counter() - s
    #         s = perf_counter()
    #         # VSV[:, :, :, :, eigen] = contract(
    #         #     "ketzyxa,etzyxija->tijk", eigenvector[:, :, :, :, :, :, :].conj(), SV, optimize=True
    #         # )   

    #         VSV[:, :, :, :, eigen] = contract(
    #             "ketzyxa,etzyxija->tijk", self._ranV_data[:, :, :, :, :, :, :].conj(), SV, optimize=True
    #             )            #SV: (ne,2,t,z,y,x,c) + V:(ne,2,t,z,y,x,c) -->  VSV:  ( tsnk,spin,spin,nsnk,nsrc)
    #         contraction_time = perf_counter() - s

    #         # print for check device mem
    #         free, total = cp.cuda.runtime.memGetInfo()
    #         print(
    #             f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
    #         )
    #     return VSV  ##(NtSnk,spin,spin,NeSnk,NeSrc)

    def calc_LattFerm(self, t: int,eigen:int):
        import cupy as cp
        from pyquda.field import LatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()

        self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        # Ne = self.eigenvector.Ne
        Ne = self.Ne    # huzhch
        eigenvector = self._eigenvector_data
        dirac = self.dirac
        gx, gy, gz, gt = self.latt_info.grid_coord

        SV  = self._SV
        VSV = self._VSV

        s = perf_counter()
        for spin in range(Ns):
            V = LatticeFermion(latt_info)  # V.data is double prec.
            data = V.data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
            if gt * Lt <= t and (gt + 1) * Lt > t:
                data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                    eigenvector[eigen, :, t % Lt, :, :, :, :]
                )  # [Ne,2,t,z,y,x, Nc]
            SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] = dirac.invert(V).data.reshape(Vol, Ns, Nc)  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)
            invert_time = perf_counter() - s

        lattFerm = SV.reshape(Lt, Lz, Ly, Lx, Ns, Ns, Nc)
        # print for check device mem
        free, total = cp.cuda.runtime.memGetInfo()
        print(f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB.")
        return lattFerm      ##(NtSnk,spin,spin,NeSnk,NeSrc)




    def calc_mrhs_MultiDiracSrc2(self, t: int,Tcupy:int=0):
        import cupy as cp
        from pyquda.field import LatticeFermion,MultiLatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        comm,mpisize, rank = MPI_init()
        import cupy as cp

        self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        # Ne = self.eigenvector.Ne
        Ne = self.Ne    # huzhch

        # eigenvector = self._eigenvector_data
        if Tcupy==1: eigenvector_dagger = cp.asarray(self._eigenvector_data_dagger)
        else:        eigenvector_dagger = numpy.asarray(self._eigenvector_data_dagger)
        dirac = self.dirac
        gx, gy, gz, gt = self.latt_info.grid_coord

        SV  = self._SV
        # VSV = self._VSV
        # VSV = numpy.zeros((Lt, Ns, Ns, self.Ne, self.Ne), self.contract_prec)
        VSV = cp.zeros((Lt, Ns, Ns, self.Ne, self.Ne), self.contract_prec)

        from time import perf_counter
        for eigen in range(Ne):

            cp.cuda.runtime.deviceSynchronize()
            s = perf_counter()

            V =MultiLatticeFermion(latt_info,2)  # V.data is double prec.
            for ispin in range(2):
                for i in range(2):
                    spin = 2*ispin + i
                    data = V[i].data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
                    if gt * Lt <= t and (gt + 1) * Lt > t:
                        data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                            eigenvector_dagger[eigen, :, t % Lt, :, :, :, :].conj()
                        )  # [Ne, etzyx, Nc]
                snk = dirac.invertMultiSrc(V)
                for i in range(2):
                    spin = 2*ispin + i
                    SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] =  snk[i].data.reshape(Vol,Ns,Nc) 

            cp.cuda.runtime.deviceSynchronize()
            invert_time = perf_counter() - s

            cp.cuda.runtime.deviceSynchronize()
            s = perf_counter()
            for ne in range(Ne):
                VSV[..., ne,eigen] = contract(
                    "etzyxa,etzyxija->tij", cp.asarray(eigenvector_dagger[ne,...]), cp.asarray(SV), optimize=True
                )
            cp.cuda.runtime.deviceSynchronize()
            contraction_time = perf_counter() - s

            free, total = cp.cuda.runtime.memGetInfo()
            MPI_print(
                f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
            )
            general.get_memory()
            comm.Barrier()

        return VSV.get()                          ##(NtSnk,spin,spin,NeSnk,NeSrc)


    def calc_mrhs_Ne2(self, t: int,Tcupy:int=0):
        import cupy as cp
        from pyquda.field import LatticeFermion,MultiLatticeFermion
        from lattice import set_backend, get_backend, Ns, Nc,Nd
        backend = get_backend()
        comm,mpisize, rank = MPI_init()
        import cupy as cp

        self.dirac.loadGauge(self.gauge_field_smear)  # loadGauge after

        latt_info = self.latt_info
        Lx, Ly, Lz, Lt = latt_info.size
        Vol = Lx * Ly * Lz * Lt
        # Ne = self.eigenvector.Ne
        Ne = self.Ne    # huzhch

        # eigenvector = self._eigenvector_data
        if Tcupy==1: eigenvector_dagger = cp.asarray(self._eigenvector_data_dagger)
        else:        eigenvector_dagger = numpy.asarray(self._eigenvector_data_dagger)
        dirac = self.dirac
        gx, gy, gz, gt = self.latt_info.grid_coord

        SV  = self._SV
        # VSV = self._VSV
        # VSV = numpy.zeros((Lt, Ns, Ns, self.Ne, self.Ne), self.contract_prec)
        VSV = cupy.zeros((Lt, Ns, Ns, self.Ne, self.Ne), self.contract_prec)

        from time import perf_counter
        for ie in range(Ne//2):

            cp.cuda.runtime.deviceSynchronize()
            s = perf_counter()

            V = MultiLatticeFermion(latt_info,8)  # V.data is double prec.
            for i in range(2):
                eigen = 2*ie + i
                for spin in range(Ns):
                    data = V[i*4+spin].data.reshape(2, Lt, Lz, Ly, Lx // 2, Ns, Nc)
                    if gt * Lt <= t and (gt + 1) * Lt > t:
                        data[:, t % Lt, :, :, :, spin, :] = backend.asarray(
                            eigenvector_dagger[eigen, :, t % Lt, :, :, :, :].conj()
                        )  # [Ne, etzyx, Nc]
            snk = dirac.invertMultiSrc(V)

            cp.cuda.runtime.deviceSynchronize()
            invert_time = perf_counter() - s
            s = perf_counter()

            for i in range(2):
                eigen = 2*ie + i
                for spin in range(Ns):
                    # SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] =  dirac.invert(V).data.reshape(Vol, Ns, Nc)  # .get()  #(2,Nt,Nz,Ny,Nx/2,Ns,Ns,Nc)
                    SV.reshape(Vol, Ns, Ns, Nc)[:, :, spin, :] =  snk[i*4+spin].data.reshape(Vol,Ns,Nc) 


                for ne in range(Ne):
                    VSV[..., ne,eigen] = contract(
                        "etzyxa,etzyxija->tij", cp.asarray(eigenvector_dagger[ne,...]), SV, optimize=True
                    )
            contraction_time = perf_counter() - s

            # print for check device mem
            free, total = cp.cuda.runtime.memGetInfo()
            print(
        f"Ne = {eigen}:  inv t = {invert_time:.4f} sec, contraction t = {contraction_time:.4f} sec, device mem: {(total - free) / 1024**3} GB, free:{free / 1024**3} GB."
            )
            if rank == 0:
                used_memory, available_memory = general.get_memory()
                print("Used memory:", used_memory,".","Available memory:", available_memory,".\n")

        return VSV                          ##(NtSnk,spin,spin,NeSnk,NeSrc)






class Peram_v2_hisq(Peram_v2):
    # def load_gaugeF(self,key:str):
    #     from lattice import set_backend, get_backend, Ns, Nc,Nd
    #     import numpy as np
    #     from pyquda_utils import core
    #     from pyquda_utils import io

    #     backend = get_backend()
    #     set_backend("numpy")

    #     Lx, Ly, Lz, Lt = self.latt_info.size
    #     gx, gy, gz, gt = self.latt_info.grid_coord

    #     # self.gauge_field_smear = io.readMILCGauge(self.gauge_field.load(key).file)
    #     self.gauge_field_smear = io.readMILCGauge()
    #     set_backend(backend)
    #     return 0

    def load_gaugeF(self,gaugeField):
        # from lattice import set_backend, get_backend, Ns, Nc,Nd
        # import numpy as np
        # from pyquda_utils import core
        # from pyquda_utils import io

        # backend = get_backend()
        # set_backend("numpy")

        # Lx, Ly, Lz, Lt = self.latt_info.size
        # gx, gy, gz, gt = self.latt_info.grid_coord

        # self.gauge_field_smear = io.readMILCGauge(self.gauge_field.load(key).file)
        self.gauge_field_smear = gaugeField
        # set_backend(backend)
        return 0




