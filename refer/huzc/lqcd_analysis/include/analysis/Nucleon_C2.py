import numpy as np,numpy                         
import gvar as gv, gvar
import pickle
import include.include_general as general
import include.hadspec.include_fit_E0 as fit
from . import include_resample as resample
import include.include_object

from include.include_phys import gamma
from opt_einsum import contract



def get_numpy_slice(data,ax:int, s:int):
    if ax < 0 or ax >= data.ndim: raise ValueError(f"ax should be in [0, {data.ndim - 1}] ")
    slices = [slice(None)] * data.ndim
    slices[ax] = s
    return data[tuple(slices)]

class C2_Nec_NoTrace():

    def __init__(self,ens,c2):

        self.clover = include.Inform_clover(ens)
        assert len(c2.shape)==5    # [cfg,4,4,tlen,tlen]
        self.cfg_num = c2.shape[0]
        self.c2_ori = c2
        self.cal_unpol_c2()

    def get_ori_data(self):
        # print(general.get_func_name())
        return self.c2_ori

    def check(self,c2):
        assert len(c2.shape)==5    # [cfg,4,4,tlen,tlen]
        assert (c2.shape == (self.cfg_num,4,4,self.clover.size[3],self.clover.size[3]))
        return 0
    

    def positive_parity(self,c2):
        self.check(c2)
        T = self.clover.size[3]

        matrix_pplus   =  0.5 * (gamma(0) + gamma(8))   # positive parity projection
        # matrix_pminus  =  0.5 * (gamma(0) - gamma(8))   # positive parity projection

        sys_t = numpy.zeros((T,T))
        for tsrc in range(T):
            for tsnk in range(T): sys_t[tsrc,tsnk] = -1 if tsnk<tsrc else 1
        c2_out = contract("ab,sbcTt,Tt->sacTt", matrix_pplus,c2,sys_t)
        return c2_out
    
    def positive_parity_v2(self,c2):
        self.check(c2)
        T = self.clover.size[3]

        # matrix_pplus   =  0.5 * (gamma(0) + gamma(8))   # positive parity projection
        matrix_pminus  =  0.5 * (gamma(0) - gamma(8))   # positive parity projection

        sys_t = numpy.zeros((T,T))
        for tsrc in range(T):
            for tsnk in range(T):
                sys_t[tsrc,tsnk] = -1 if tsnk<tsrc else 1
        c2_out = contract("ab,scbtT,Tt->sacTt", matrix_pminus,c2,sys_t)

        return c2_out
 



    def polarization(self,c2,_pm):
        self.check(c2)
        def get_Polarize_matrix(pm:int):
            """
                there are 8 kinds of Nulear ME don't equal to 0.
                PM is polarize gamma matrix.
                (0) scalar >>     I     >>    gamma(0);
                (1) vector >>     I     >>    gamma(4);
                (2) AV1    >>  i*g5*g1  >> -i*gamma(14)
                (3) AV2    >>  i*g5*g2  >>  i*gamma(13)
                (4) AV3    >>  i*g5*g3  >> -i*gamma(11)
                (5) T1     >>  i*g2*g3  >>  i*gamma(6)
                (6) T2     >> -i*g1*g3  >> -i*gamma(5)
                (7) T3     >>  i*g1*g2  >>  i*gamma(3)
            """

            if   pm == 0:   mtr =     gamma(0)
            elif pm == 1:   mtr =     gamma(0)

            elif pm == 2:   mtr = -1j*gamma(14)
            elif pm == 3:   mtr =  1j*gamma(13)
            elif pm == 4:   mtr = -1j*gamma(11)

            elif pm == 5:   mtr = -1j*gamma(14)
            elif pm == 6:   mtr =  1j*gamma(13)
            elif pm == 7:   mtr = -1j*gamma(11)

            elif pm == 12:   mtr = (gamma(0) -1j*gamma(14))/2
            elif pm == 13:   mtr = (gamma(0) +1j*gamma(13))/2
            elif pm == 14:   mtr = (gamma(0) -1j*gamma(11))/2

            elif pm==-1:
                mtr = numpy.zeros((8,4,4),dtype=complex)
                for ig in range(8): mtr[ig] = self.get_Polarize_matrix(pm=ig)
            else: raise ValueError("Input should in range -1<=pm<=7")
            return mtr
        
        polar_max = get_Polarize_matrix(_pm)
        c2_out    = contract("ab,sbcTt->sacTt", polar_max,c2)
        
        return c2_out
        
    def trace(self,c2):
        self.check(c2)
        c2_out =  contract("sbbTt->sTt", c2)
        return c2_out

    def mean_tsrc(self,c2,ax):
        assert (c2.shape[ax] == self.clover.size[3])
        T = self.clover.size[3]
        c2_out = numpy.zeros_like(get_numpy_slice(c2,ax,0))
        for tsrc in range(self.clover.size[3]):
            c2_out += numpy.roll(get_numpy_slice(c2,ax,tsrc),shift=-tsrc,axis=ax)
        return c2_out/T

    def cal_unpol_c2(self,):
        c2_data = self.positive_parity(self.c2_ori)
        c2_data = self.trace(c2_data)
        self.unpol_c2 = self.mean_tsrc(c2_data,1)
        return 0

    def get_unpolc2(self):
        return self.unpol_c2
    def get_unpolc2_jack(self):
        return resample.jackknife(self.unpol_c2,0)
        