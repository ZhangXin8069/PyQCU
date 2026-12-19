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

from lattice import set_backend, get_backend, check_QUDA

from opt_einsum import contract
import numpy as np,numpy
from include import include_general as general
from time import perf_counter
from timeit import default_timer as timer


from lattice import EigenvectorGenerator

# from ..constant import Nc, Nd
from lattice import Nc, Nd


import functools

##operator:
def _Laplacian(F, U, U_dag, latt_size):
    backend = get_backend()
    Lx, Ly, Lz, Lt = latt_size
    F = backend.asarray(F.reshape(Lz, Ly, Lx, Nc, -1))
    # MPI_print("check U\n",U[0,0,0,0])
    return (
        # - for SA with evals , + for LA with (12 - evals)
        6 * F
        - (
            contract("zyxab,zyxbc->zyxac", U[0], backend.roll(F, -1, 2))
            + contract("zyxab,zyxbc->zyxac", U[1], backend.roll(F, -1, 1))
            + contract("zyxab,zyxbc->zyxac", U[2], backend.roll(F, -1, 0))
            + backend.roll(contract("zyxab,zyxbc->zyxac", U_dag[0], F), 1, 2)
            + backend.roll(contract("zyxab,zyxbc->zyxac", U_dag[1], F), 1, 1)
            + backend.roll(contract("zyxab,zyxbc->zyxac", U_dag[2], F), 1, 0)
        )
    ).reshape(Lz * Ly * Lx * Nc, -1)

def _cI_mins_Laplacian(c:float, F, U, U_dag, latt_size):
    Lx, Ly, Lz, Lt = latt_size
    F = F.reshape(Lz * Ly * Lx * Nc, -1)
    return c*F-_Laplacian(F, U, U_dag, latt_size)

# def _cI_mins_Laplacian(c:float, F, U, U_dag, latt_size):
#     Lx, Ly, Lz, Lt = latt_size
#     F = F.reshape(Lz * Ly * Lx * Nc, -1)
#     return c*F-_Laplacian(F, U, U_dag, latt_size)

def _cI_mins_Laplacian_SQUARE(c:float,F, U, U_dag, latt_size):
    Lx, Ly, Lz, Lt = latt_size
    F  = F.reshape(Lz * Ly * Lx * Nc, -1)
    F1 =  _cI_mins_Laplacian(c, F,  U, U_dag, latt_size)
    F2 =  _cI_mins_Laplacian(c, F1, U, U_dag, latt_size)
    return F2







def get_OPERATOR(case:"str"):
    operator = {
        "0":_Laplacian,
        "I-0":cI_mins_Laplacian,
        "I-0^2":cI_mins_Laplacian_SQUARE
    }
    return operator.get(case)



class EigenvectorGenerator_EXT(EigenvectorGenerator):


    # operator
    def get_U(self,U_data):
        print("get gauge configuration data with dimension:",U_data.shape)
        self._U = numpy.asarray(U_data)
        return 0

    def Laplacian(self,F,t):
        backend = get_backend()
        U     = backend.asarray(self._U[: Nd - 1, t])
        U_dag = U.transpose(0, 1, 2, 3, 5, 4).conj()
        return _Laplacian(F,U,U_dag,self.latt_size)

    def cI_mins_Laplacian(self,F,c,t):
        backend = get_backend()
        U       = backend.asarray(self._U[: Nd - 1, t])
        U_dag   = U.transpose(0, 1, 2, 3, 5, 4).conj()
        return _cI_mins_Laplacian(c,F, U, U_dag, self.latt_size)


    def cI_mins_Laplacian_SQUARE(self,F,c,t):
        backend = get_backend()
        U       = backend.asarray(self._U[: Nd - 1, t])
        U_dag   = U.transpose(0, 1, 2, 3, 5, 4).conj()
        return _cI_mins_Laplacian_SQUARE(c,F, U, U_dag, self.latt_size)

    def Solver_OPERATOR(self,operator,  apply_renorm_phase: bool):
        backend = get_backend()
        if backend.__name__ == "numpy":
            from scipy.sparse import linalg
        elif backend.__name__ == "cupy":
            from cupyx.scipy.sparse import linalg
        Lx, Ly, Lz, Lt = self.latt_size
        A = linalg.LinearOperator((Lz * Ly * Lx * Nc, Lz * Ly * Lx * Nc), matvec=operator, matmat=operator)
        evals, evecs = linalg.eigsh(A, self.Ne, which="SA", tol=self.tol)  # from low eigen value to high
        evecs = evecs.transpose(1, 0).reshape(self.Ne, -1)
        if apply_renorm_phase:
            renorm_phase = backend.angle(evecs[:, 0])
            evecs *= backend.exp(-1.0j * renorm_phase)[:, None]
        return evecs.reshape(self.Ne, Lz, Ly, Lx, Nc), evals

    def calc_OPERATOR(self,operator, apply_renorm_phase: bool = True,):
        backend = get_backend()
        # Don't use QUDA's eigensolver because of some performance regression.
        # if backend.__name__ == "cupy" and check_QUDA():
        #     print("Using QUDA Laplacian solver.")
        #     return self.laplacian_quda(t, apply_renorm_phase)
        if backend.__name__ == "cupy" or backend.__name__ == "numpy":
            print(f"Using {backend.__name__} Operator solver.")
            return self.Solver_OPERATOR(operator,apply_renorm_phase)
        else:
            raise NotImplementedError(f"Unsupport backend = {backend.__name__}.")









