import numpy as np,numpy                         
import gvar as gv, gvar
import pickle
import include.include_general as general
import include.hadspec.include_fit_E0 as fit
from . import include_resample as resample
import include.include_object
import include.clover as info_clover

from include.include_phys import gamma
from opt_einsum import contract

from .Nucleon_C2 import  C2_Nec_NoTrace


def statis(data,efac,axis):
    import gvar
    return  gvar.gvar(  
                numpy.mean(     numpy.real(data) ,axis=axis),
                efac*numpy.std( numpy.real(data) ,axis=axis)
            )



class NucME_CI:
    
    def __init__(self, cfg_size:list, c2, c3,tsep,infor={}):
        self.nx = cfg_size[0]
        self.nt = cfg_size[3]
        if not ( len(c2.shape)==1  ):   #cfg
            print("Error: data dimension wrong.")
            raise ValueError
        self.cfg_num = c2.shape[0]
        self.c3 = c3.reshape(self.cfg_num,tsep+1)
        if not ( len(c3.shape)==2  ):   #cfg
            print("Error: data dimension wrong.",c3.shape)
            raise ValueError
        self.c2 = c2    
        self.c3 = c3
        self.tsep = tsep
        self.cfg_num = self.c2.shape[0]

        self.infor = infor
        self.infor.update({"cfg_num":self.cfg_num})
        self.infor.update({"tsep":self.tsep})

    def jack(self):
        self.jackC2  = resample.jackknife(self.c2,0)   #jack,time
        self.jackC3  = resample.jackknife(self.c3,0)   #jack,time
        self.jackC32 = numpy.zeros_like(self.jackC3)
        for ic in range(self.cfg_num):  self.jackC32[ic] = self.jackC3[ic] / self.jackC2[ic]
        return 0

    def bootstrop( self ,nB, seed=0):
        self.nB = nB
        self.bostC2  = resample.bootstrop(self.c2,0,nB,seed)
        self.bostC3  = resample.bootstrop(self.c3,0,nB,seed)
        print(self.bostC3.shape)
        self.bostR32 = numpy.zeros_like(self.bostC2)
        for ic in range(nB):  self.bostR32[ic] = self.bostC3[ic] / self.bostC2[ic]
        return 0

class QuarkLoop_unpol:
    def __init__(self, cfg_size:list, Nuc2:C2_Nec_NoTrace, qloop,tsep, hadron:str):
        self.nx = cfg_size[0]
        self.nt = cfg_size[3]

        assert (type(Nuc2) == C2_Nec_NoTrace )
        if not (len(qloop.shape)==2):
            print("Error: data dimension wrong.")
            raise ValueError
        self.qloop = qloop                          #[cfg_num, tslice]
        self.Nuc2 = Nuc2
        self.cfg_num = self.Nuc2.cfg_num
        self.hadron = hadron 
        self.tsep   = tsep

    def jack(self):
        self.jackC2      = resample.jackknife(self.Nuc2.get_unpolc2(),0)                   #jack,time
        self.jackQl      = resample.jackknife(self.qloop,0)                              #jack,time
        self.jackQl_aveT = resample.jackknife(numpy.mean(self.qloop,axis=1),0)          #jack,time
        return 0

    def correlation(self):

        c3    = numpy.zeros((self.cfg_num,self.nt,self.nt),dtype=complex)           #[cfg, pol, tsrc, tcur]
        c3_ave= numpy.zeros((self.cfg_num,self.nt),dtype=complex)                   #[cfg, pol, tcur]

        c2 =self.Nuc2.trace( 
                self.Nuc2.positive_parity(
                    # self.Nuc2.polarization(self.Nuc2.get_ori_data(),3)
                    self.Nuc2.polarization(self.Nuc2.get_ori_data(),0)
                )
        )
        for tsrc in range(self.nt):
            tsnk = (tsrc + self.tsep) % self.nt
            for ic in range(self.cfg_num):
                c3[ic,tsrc] = -(
                    (self.qloop[ic,:]  - numpy.mean(self.qloop[:,:],axis=0)) 
                    * 
                    (c2[ic,tsrc,tsnk] - numpy.mean(c2[:,tsrc,tsnk],axis=0))
                )
        #average of t source
        for tsrc in range(self.nt): c3_ave += numpy.roll(c3[:,tsrc,:],shift=-tsrc,axis=1)/self.nt
        self.c3 = c3_ave
        self.cal_jackC32()
        return statis(numpy.real(self.ratio),self.cfg_num**0.5,0),statis(numpy.imag(self.ratio),self.cfg_num**0.5,0)

    def cal_jackC32(self):
        self.ratio  = numpy.zeros((self.cfg_num,self.nt),dtype=complex)
        c2_ave      = self.Nuc2.get_unpolc2()[:,self.tsep]   #[cfg_num]
        jackC3      = resample.jackknife(self.c3,0)
        self.jackC3 = jackC3 
        jackC2 = resample.jackknife(c2_ave,0)              #[cfg_num]
        for ic in range(self.cfg_num):  self.ratio[ic] = jackC3[ic] / jackC2[ic] 
        self.jackC32 = self.ratio
        return 0
    
    # def cal_bostC32(self,nB,seef=0):


class Nucleon_Spin_loop:
    def __init__(self, cfg_size:list, Nuc2:C2_Nec_NoTrace, qloop,tsep, hadron:str):
        self.nx = cfg_size[0]
        self.nt = cfg_size[3]

        assert (type(Nuc2) == C2_Nec_NoTrace )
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

        if not (len(qloop.shape)==3):
            print("Error: data dimension wrong.")
            raise ValueError
        self.qloop = qloop   #[cfg_num, 3, tslice]
        self.Nuc2 = Nuc2

        self.cfg_num = self.Nuc2.cfg_num
        self.hadron = hadron 
        self.tsep   = tsep

    def jack(self):
        self.jackC2 = resample.jackknife(self.c2,0)            #jack,time
        self.jackQl = resample.jackknife(self.qloop,0)         #jack,time
        self.jackQl_aveT = anas.jackknife(numpy.mean(self.qloop,axis=1),0)         #jack,time
        return 0
 
    def correlation(self):

        self.ratio = numpy.zeros((self.cfg_num,4,self.nt),dtype=complex)
        c3    = numpy.zeros((self.cfg_num,4,self.nt,self.nt),dtype=complex)   #[cfg, pol, tsrc, tcur]
        c3_ave= numpy.zeros((self.cfg_num,4,self.nt),dtype=complex)           #[cfg, pol, tcur]

        for i in range(3):
            c2 =self.Nuc2.trace( 
                    self.Nuc2.positive_parity(
                        self.Nuc2.polarization(self.Nuc2.get_ori_data(),i+2)
                    )
            )
            for tsrc in range(self.nt):
                tsnk = (tsrc + self.tsep) % self.nt
                for ic in range(self.cfg_num):
                    c3[ic,i,tsrc] = -(
                        (self.qloop[ic,i,:]  - numpy.mean(self.qloop[:,i,:],axis=0)) 
                        * 
                        (c2[ic,tsrc,tsnk] - numpy.mean(c2[:,tsrc,tsnk],axis=0))
                    )
        c3[:,3,:,:] = numpy.mean(c3[:,0:3,...],axis=1)   #(x+y+z)/3
        #average of t source
        for tsrc in range(self.nt): c3_ave += numpy.roll(c3[:,:,tsrc,:],shift=-tsrc,axis=2)/self.nt

        c2_ave = self.Nuc2.get_unpolc2()[:,self.tsep]   #[cfg_num]

        jackC3 = resample.jackknife(c3_ave,0)
        jackC2 = resample.jackknife(c2_ave,0)              #[cfg_num]
        for ic in range(self.cfg_num):  self.ratio[ic] += jackC3[ic] / jackC2[ic] 
            
        return statis(numpy.real(self.ratio),self.cfg_num**0.5,0),statis(numpy.imag(self.ratio),self.cfg_num**0.5,0)



class Sigma_PiN:
    def __init__(self,ens,tsep,nuc2:C2_Nec_NoTrace,data_ql,data_CI_U,data_CI_D):
        self.ens     = ens
        self.clover  = info_clover.Inform_clover(ens)
        self.tsep    = tsep
        self.nuc2    = nuc2
        self.cfg_num = nuc2.cfg_num

        c2_ave = self.nuc2.get_unpolc2()[:,self.tsep]                #[cfg_num]

        self.CI_U =  NucME_CI( self.clover.size,c2 = c2_ave, c3=data_CI_U, tsep=self.tsep )
        self.CI_D =  NucME_CI( self.clover.size,c2 = c2_ave, c3=data_CI_D, tsep=self.tsep )
        self.DI   =  QuarkLoop_unpol(self.clover.size,self.nuc2,data_ql,tsep,"Nucleon_Scalar")
        self.DI.correlation()
    

    def cal_CI(self):
        self.CI_U.jack()
        self.CI_D.jack()
        c3 = self.CI_U.jackC3 + self.CI_D.jackC3
        c2 = self.CI_U.jackC2
        self.jack_ratio_CI = numpy.zeros_like(c3)
        for ic in range(self.cfg_num):  self.jack_ratio_CI[ic] = c3[ic] / c2[ic]
        return statis(numpy.real(self.jack_ratio_CI),self.cfg_num**0.5,0)

    
    def get_CI(self):
        return statis(numpy.real(self.jack_ratio_CI),self.cfg_num**0.5,0)
    def get_CI_jack(self):
        return self.jack_ratio_CI
    
    def cal_DI(self):
        self.jack_ratio_DI = self.DI.jackC32
        return statis(numpy.real(self.jack_ratio_DI),self.cfg_num**0.5,0)
    def get_DI(self):
        return statis(numpy.real(self.jack_ratio_DI),self.cfg_num**0.5,0)
    def get_DI_jack(self):
        return  self.jack_ratio_DI 
    
    def cal_sigma(self):
        self.get_CI()
        self.get_DI()
        self.jack_sigma = self.jack_ratio_CI + 2 * self.jack_ratio_DI[:,:self.tsep+1]
        return statis(numpy.real(self.jack_sigma),self.cfg_num**0.5,0)
    def get_sigma(self):
        return statis(numpy.real(self.jack_sigma),self.cfg_num**0.5,0)
    def get_sigma_jack(self):
        return self.jack_sigma
        


class Twostate_fit:
    def __init__(self, ens):
        self.ens = ens

    def func_c2(self,p:dir,tsep_list):
        import numpy as np
        return {'c2': np.asarray( p['a0'] * np.exp(-p['E0']*tsep_list)  + p['a1']* np.exp(-(p['E1']+p['E0'])*tsep_list)  )  }

    def func_Two(self,p:dir,tsep:int):
        import numpy as np
        t = np.array(range(1,tsep,1))
        return {f'tsep={tsep}':np.asarray( p['c0'] + p['c1']*np.exp(-p['E1']*(tsep-t) ) + p['c2']*np.exp(-p['E1']*t ) + p['c3'] * np.exp(-p['E1'] * tsep) )}

    def func_packge_Two(self,inp_list,p):
        tsep_list = inp_list['tsep']
        assert isinstance(tsep_list,list)
        out = {}
        out.update(self.func_c2(p,numpy.asarray(tsep_list)))
        for tsep in tsep_list:  out.update( self.func_Two(p,tsep) )
        return out









