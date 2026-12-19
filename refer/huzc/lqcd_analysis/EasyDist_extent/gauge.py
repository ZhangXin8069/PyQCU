import sys
import os

lqcd_analysis = "../"
sys.path.append(lqcd_analysis) 
import include
from include import MPI_init,MPI_gather_np


class Gauge_PYQUDA():
    def __init__(self,gauge_file:str,grid_size:list=[1,1,1,1]):
        import pyquda
        from pyquda_utils import io
        # pyquda.init(grid_size=grid_size,backend="cupy",resource_path=None)
        pyquda.init(grid_size=grid_size,backend="cupy")
        self.gauge = io.readQIOGauge(gauge_file)

    def get(self):
        return self.gauge.lexico()

    def smearSTOUT(self,step=0,rho=0.12,dim=4):
        comm,mpisize,rank = MPI_init()
        if rank==0:
            print(
                include.general.get_func_name(),":",
                "step=",step,
                ",rho",rho,
                ",dim",dim,
                "."
            )
        self.gauge_stout = self.gauge.copy()
        # self.gauge_stout.smearSTOUT(step, rho, dim)
        self.gauge_stout.stoutSmear(step, rho, dim)
        return self.gauge_stout.lexico()

    def smearHYP(self, n_steps: int=1, alpha1: float=0.75, alpha2: float=0.6, alpha3: float=0.3, dir_ignore: int=-1):
        comm,mpisize,rank = MPI_init()
        if rank==0:
            print(
                include.general.get_func_name(),":",
                "nstep=",n_steps,
                ",alpha1=",alpha1,
                ",alpha2=",alpha1,
                ",alpha3=",alpha1,
                ",dir_ignore=",dir_ignore,
                "."
                )
        self.gauge_HYP = self.gauge.copy()
        self.gauge_HYP.smearHYP(n_steps, alpha1, alpha2, alpha3, dir_ignore)
        return  self.gauge_HYP.lexico()




from pyquda_utils import core
class LaplaceLatticeInfo_v2(core.LaplaceLatticeInfo):
    from typing import Any, List, Literal, Sequence, Tuple, Union
    def __init__(self, latt_size: List[int]):
        self._setLattice(latt_size, 1, 1.0)


