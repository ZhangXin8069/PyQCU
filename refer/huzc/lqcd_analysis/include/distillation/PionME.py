import os
import sys

import include
# from include import get_backend,set_backend
from include import include_general as general
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_get_nparr,MPI_print,MPI_slice_extract
from include import MPI_init,MPI_gather_np

import math
import numpy as np,numpy
# import cupy
from time import time as timer,time
import pickle
from opt_einsum import contract

from include.include_phys import gamma

from .include_corre4dist import Corre_Dist


class PionOperator():
    def __init__(self):
        pass
    def PionC2(self,VDV_src,VDV_snk,peram,anti_peram,ne,gm=15):
        """
            Contration Pion in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()

        peram1   = backend.asarray(peram[...,:ne,:ne])
        peram2   = backend.asarray(anti_peram[...,:ne,:ne])
        # g15      = backend.asarray(gamma(gm))
        gM      = backend.asarray(gamma(gm))

        # core = contract(
        #     "ab, bcij,cd,jk,dekl,li->ae",
        #     g15, 
        #     peram2[tsnk], 
        #     g15,
        #     backend.asarray(self.VDV_snk[:ne,:ne]),
        #     peram1[tsnk],
        #     backend.asarray(self.VDV_src[:ne,:ne])
        # )
        core = contract(
            # "ab, bcij,cd,jk,dekl,li->ae",
            "ab, bcij,cd,jk,dekl,il->ae",
            # "ab, bcij,cd,jk,dakl,il->",
            gM, 
            peram2[tsnk], 
            gM,
            backend.asarray(self.VDV_snk[:ne,:ne]),
            peram1[tsnk],
            backend.asarray(self.VDV_src[:ne,:ne]).conj()
        )
        return core


    def PionC2_includeT(self,VDV_src,VDV_snk,peram,anti_peram,ne,gm=15):
        """
            Contration Pion in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()

        peram1  = backend.asarray(peram[...,:ne,:ne])
        peram2  = backend.asarray(anti_peram[...,:ne,:ne])
        # g15      = backend.asarray(gamma(15))
        gM      = backend.asarray(gamma(gm))
        core = contract(
            # "ab, Tbcij,cd,Tjk,Tdekl,li->aeT",
            "ab, Tbcij,cd,Tjk,Tdekl,il->aeT",
            gM, 
            peram2, 
            gM,
            backend.asarray(VDV_snk[...,:ne,:ne]),
            peram1,
            backend.asarray(VDV_src[:ne,:ne]).conj()
        )
        return core

    def MesonC2_includeT(self,VDV_src,VDV_snk,peram,anti_peram,gm_src=15,gm_snk=15):
        """
            Contration Pion in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()

        peram1  = backend.asarray(peram)
        peram2  = backend.asarray(anti_peram)
        # g15      = backend.asarray(gamma(15))
        gM_src      = backend.asarray(gamma(gm_src))
        gM_snk      = backend.asarray(gamma(gm_snk))
        core = contract(
            # "ab, Tbcij,cd,Tjk,Tdekl,li->aeT",
            "ab, Tbcij,cd,Tjk,Tdekl,il->aeT",
            gM_src, 
            peram2, 
            gM_snk,
            backend.asarray(VDV_snk),
            peram1,
            backend.asarray(VDV_src).conj()
        )
        return core



    def PionC2_includeT_traced(self,VDV_src,VDV_snk,peram,anti_peram,ne,gm=15):
        """
            Contration Pion in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()

        peram1  = backend.asarray(peram[...,:ne,:ne])
        peram2  = backend.asarray(anti_peram[...,:ne,:ne])
        # g15      = backend.asarray(gamma(15))
        gM      = backend.asarray(gamma(gm))
        core = contract(
            # "ab, Tbcij,cd,Tjk,Tdekl,li->aeT",
            "ab, Tbcij,cd,Tjk,Tdakl,il->T",
            gM, 
            peram2, 
            gM,
            backend.asarray(VDV_snk[...,:ne,:ne]),
            peram1,
            backend.asarray(VDV_src[:ne,:ne]).conj()
        )
        return core
    
    def PionC3(self,VDV_src,VDV_snk,peram_cur,anti_peram,nex,gm=15,trace=False):

        backend = include.get_backend()
        # g15     = backend.asarray(gamma(15))
        gM     = backend.asarray(gamma(gm))
        backend = include.get_backend()
        if trace:
            core = contract(
                "ab, bcij,cd,jk,Odakl,il->O",
                gM,
                backend.asarray(anti_peram[...,:nex,:nex]), 
                gM,
                backend.asarray(VDV_snk[:nex,:nex]),
                backend.asarray(peram_cur[...,:nex,:nex]),
                backend.asarray(VDV_src[:nex,:nex]).conj()
            )
        else:
            core = contract(
                # "ab, bcij,cd,jk,Odekl,li->Oae",
                "ab, bcij,cd,jk,Odekl,il->Oae",
                # g15, 
                gM,
                backend.asarray(anti_peram[...,:nex,:nex]), 
                gM,
                backend.asarray(VDV_snk[:nex,:nex]),
                backend.asarray(peram_cur[...,:nex,:nex]),
                backend.asarray(VDV_src[:nex,:nex]).conj()
            )
        return core.get()



class PionME(Corre_Dist):

    def Pion_C2_MPI(self,tsrc,peram,ne,gm=15):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        vdv_src = self.bcast_VDV(real_t=tsrc,src2snk="SRC")[:ne,:ne]   #[Ne,Ne]
        vdv_snk = self.vdv_snk                          #[T,Ne,Ne]

        peram_tsrc = backend.asarray(peram)
        anti_peram = backend.asarray(self.anti_peram(peram_tsrc))

        contrac_nucl_matrix = backend.zeros((4,4,Lt),dtype=complex)
        calc = PionOperator()

        contrac_nucl_matrix = calc.PionC2_includeT(
            backend.asarray(vdv_src),
            backend.asarray(vdv_snk),
            peram=peram_tsrc,
            anti_peram=anti_peram,
            ne=ne,
            gm=gm
        )

        comm.Barrier()
        return  contrac_nucl_matrix.get()




    def Pion_C2_MPI_NoTrace(self,tsrc,peram,ne,gm=15):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        vdv_src = self.bcast_VDV(real_t=tsrc,src2snk="SRC")[:ne,:ne]   #[Ne,Ne]
        vdv_snk = self.vdv_snk                          #[T,Ne,Ne]

        peram_tsrc = backend.asarray(peram)
        anti_peram = backend.asarray(self.anti_peram(peram_tsrc))

        contrac_nucl_matrix = backend.zeros((4,4,Lt),dtype=complex)
        calc = PionOperator()

        contrac_nucl_matrix = calc.PionC2_includeT(
            backend.asarray(vdv_src),
            backend.asarray(vdv_snk),
            peram=peram_tsrc,
            anti_peram=anti_peram,
            ne=ne,
            gm=gm
        )

        comm.Barrier()
        return  contrac_nucl_matrix.get()

    def Pion_C2_MPI_NoTrace_GB(self,tsrc,peram_GB,peram,ne,gm=15):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        vdv_src = self.bcast_VDV(real_t=tsrc,src2snk="SRC")[:ne,:ne]   #[Ne,Ne]
        vdv_snk = self.vdv_snk                          #[T,Ne,Ne]

        peram = backend.asarray(peram)
        anti_peram = backend.asarray(self.anti_peram(peram))

        contrac_nucl_matrix = backend.zeros((4,4,Lt),dtype=complex)
        calc = PionOperator()

        contrac_nucl_matrix = calc.PionC2_includeT(
            backend.asarray(vdv_src),
            backend.asarray(vdv_snk),
            peram=peram_GB,
            anti_peram=anti_peram,
            ne=ne,
            gm=gm
        )

        comm.Barrier()
        return  contrac_nucl_matrix.get()


    def MesonC2_MPI_NoTrace(self,tsrc,peram,gm_src=15,gm_snk=15):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        vdv_src = self.bcast_VDV(real_t=tsrc,src2snk="SRC")            #[Ne,Ne]
        vdv_snk = self.vdv_snk                                         #[T,Ne,Ne]

        peram = backend.asarray(peram)
        anti_peram = backend.asarray(self.anti_peram(peram))

        contrac_nucl_matrix = backend.zeros((4,4,Lt),dtype=complex)
        calc = PionOperator()

        contrac_nucl_matrix = calc.MesonC2_includeT(
            backend.asarray(vdv_src),
            backend.asarray(vdv_snk),
            peram=peram,
            anti_peram=anti_peram,
            gm_src=gm_src,
            gm_snk=gm_snk
        )

        comm.Barrier()
        return  contrac_nucl_matrix.get()







    def Pion_C2_MPI_Traced(self,tsrc,peram,ne,gm=15):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        ## VVV_src
        # rot_src     = tsrc // Lt 
        # _tsrc       = tsrc % Lt
        # vdv   = comm.bcast( self.VDV[_tsrc,:ne,:ne,:ne], root=rot_src   )
        # vdv   = backend.asarray(VVV_src)

        vdv_src = self.bcast_VDV(real_t=tsrc,src2snk="SRC")[:ne,:ne]   #[Ne,Ne]
        vdv_snk = self.vdv_snk                          #[T,Ne,Ne]

        peram_tsrc = backend.asarray(peram)
        anti_peram = backend.asarray(self.anti_peram(peram_tsrc))

        contrac_nucl_matrix = backend.zeros((Lt),dtype=complex)
        calc = PionOperator()

        contrac_nucl_matrix = calc.PionC2_includeT_traced(
            backend.asarray(vdv_src),
            backend.asarray(vdv_snk),
            peram=peram_tsrc,
            anti_peram=anti_peram,
            ne=ne,
            gm=gm
        )
        comm.Barrier()

        return  contrac_nucl_matrix.get()

    def cur_peram(self,Nex,Nvcur,peram_tsrc,peram_tsnk,vzdv):
        comm,mpisize,rank = MPI_init(0)
        # Lt = self.size[3]//mpisize
        assert vzdv.shape[0] == peram_tsrc.shape[0]
        assert vzdv.shape[0] == peram_tsnk.shape[0]
        to_len = peram_tsrc.shape[0]

        backend           = include.get_backend()

        gms = backend.zeros((16,4,4),dtype=complex)
        for ig in range(16): gms[ig] = backend.asarray(gamma(ig))

        _peram_tsrc           = peram_tsrc
        _anti_peram_tsnk      = self.anti_peram(peram_tsnk[...,:Nvcur,:])
        _vzdv                 = vzdv

        peram_curt      = numpy.zeros((16,to_len,4,4,Nex,Nex),dtype=complex)

        for ig in range(16):
            for it in range(to_len):
                peram_curt[ig,it]  = contract(
                    "abln,ns,be,ezsx->azlx",
                    backend.asarray(_anti_peram_tsnk[it,...,:Nex,:Nvcur]),
                    backend.asarray(_vzdv[it,:Nvcur,:Nvcur]),
                    gms[ig],
                    backend.asarray(_peram_tsrc[it,...,:Nvcur,:Nex])
                ).get()
        if rank==0: print(general.get_func_name(),":return peram_curt with shape",peram_curt.shape,'.\n')
        comm.Barrier()
        return peram_curt
    
    def cur_peram_4point(self, peram_tsrc,peram_tsnk,ope12,tsrc_global=0,tsep=0):


        comm,mpisize,rank = MPI_init(0)
        comm.Barrier()
        MPI_print(f"RANK{rank}-INFO: Calculating Current Perambulator for 4-Point Function.")
        comm.Barrier()
        
        backend         = include.get_backend()
        gms = backend.zeros((16,4,4),dtype=complex)
        for ig in range(16): gms[ig] = backend.asarray(gamma(ig))
        anti_peram_tsnk = self.anti_peram(peram_tsnk)

        no  = int((tsep+1)*(tsep+2)/2)    ## to1 and to2   to1>=to2
        Nex = peram_tsrc.shape[-1]
        peram_curt      = numpy.zeros( (16,no,4,4,Nex,Nex), dtype=complex)

        for ig in range(16):
            ino = -1
            for to1 in range(tsep+1):
                to1_global =  (tsrc_global + to1) % self.size[3]
                # MPI_print(to1_global)
                _vdv = backend.asarray(MPI_slice_extract(ope12,[to1_global],axis=0)[0])
                _peram_tsrc = backend.asarray(peram_tsrc[to1])
                for to2 in range(to1,tsep+1):
                    ino = ino + 1
                    deltaT = to2 - to1

                    peram_curt[ig,ino] = contract(
                        "ab ln  ,  bc  ,  cd ns  ,  de  ,  ef sx  -> af lx",
                        backend.asarray(anti_peram_tsnk[to2]),
                        gms[ig],
                        _vdv[deltaT],
                        gms[ig],
                        _peram_tsrc
                    ).get()
                    # peram_curt[ig,ino] = contract(
                    #     "ab ln  ,  bc  ,  cd ns  ,  de  ,  ef sx  -> af lx",
                    #     backend.asarray(anti_peram_tsnk[to2]),
                    #     gms[ig],
                    #     backend.asarray(_vdv[deltaT]),
                    #     gms[ig],
                    #     backend.asarray(peram_tsrc[to1])
                    # ).get()

                comm.Barrier()
        comm.Barrier()
        MPI_print(
            general.get_func_name(),"return current perambulators with shape ",peram_curt.shape,"."
        )

        return peram_curt

    def cur_peram_4point_singleGM(self, peram_tsrc,peram_tsnk,ope12,tsrc_global=0,tsep=0,gm=8):


        comm,mpisize,rank = MPI_init(0)
        comm.Barrier()
        MPI_print(f"RANK{rank}-INFO: Calculating Current Perambulator for 4-Point Function.")
        comm.Barrier()
        
        backend         = include.get_backend()
        gmat = backend.asarray(gamma(gm))
        anti_peram_tsnk = self.anti_peram(peram_tsnk)

        no  = int((tsep+1)*(tsep+2)/2)    ## to1 and to2   to1>=to2
        Nex = peram_tsrc.shape[-1]
        peram_curt      = numpy.zeros( (1,no,4,4,Nex,Nex), dtype=complex)

        ino = -1
        for to1 in range(tsep+1):
            to1_global =  (tsrc_global + to1) % self.size[3]
            _vdv = backend.asarray(MPI_slice_extract(ope12,[to1_global],axis=0)[0])
            _peram_tsrc = backend.asarray(peram_tsrc[to1])
            for to2 in range(to1,tsep+1):
                ino = ino + 1
                deltaT = to2 - to1

                peram_curt[0, ino] = contract(
                    "ab ln  ,  bc  ,  cd ns  ,  de  ,  ef sx  -> af lx",
                    backend.asarray(anti_peram_tsnk[to2]),
                    gmat,
                    _vdv[deltaT],
                    gmat,
                    _peram_tsrc
                ).get()
            comm.Barrier()
        comm.Barrier()
        MPI_print(
            general.get_func_name(),"return current perambulators with shape ",peram_curt.shape,"."
        )

        return peram_curt

    def c3(self,tsrc_g,tsnk_g,peram_cur,peram_src2snk,nex,trace=False):
        """
            peram_cur shape should be [gm,to,4,4,ne,ne];
            gm: gamma matrix;

        """
        comm,mpisize,rank = MPI_init(0)
        root = (rank==0)
        backend = include.get_backend()
        VDV_snk  = self.com_get_VDV(global_t=tsnk_g,src2snk="SNK")
        if root: print("check: snk vdv\n",VDV_snk[5,:10])
        print("INFO:VDV_snk shape=",VDV_snk.shape)
        VDV_src  = self.com_get_VDV(global_t=tsrc_g,src2snk="SRC")
        if root: print("check: src vdv\n",VDV_src[5,:10])

        anti_peram = self.anti_peram(peram_src2snk)
        calc = PionOperator()
        lenG = peram_cur.shape[0]
        lenO = peram_cur.shape[1]
        if trace:
            core = numpy.zeros((lenG,lenO),dtype=complex)
            for iG in range(peram_cur.shape[0]):
                core[iG] = calc.PionC3( VDV_src=VDV_src,VDV_snk=VDV_snk,peram_cur=peram_cur[iG],anti_peram=anti_peram,nex = nex, trace = trace )
        else:
            core = numpy.zeros((lenG,lenO,4,4),dtype=complex)
            for iG in range(peram_cur.shape[0]):
                core[iG] = calc.PionC3( VDV_src=VDV_src,VDV_snk=VDV_snk,peram_cur=peram_cur[iG],anti_peram=anti_peram,nex = nex, trace = trace )
        return np.array(core)





    def GammaBoost_Source(self,tsrc,peram,ne,gm=8):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        vdv_src = self.bcast_VDV(real_t=tsrc,src2snk="SRC")[:ne,:ne]   #[Ne,Ne]
        vdv_snk = self.vdv_snk                          #[T,Ne,Ne]

        peram_tsrc = backend.asarray(peram)
        anti_peram = backend.asarray(self.anti_peram(peram_tsrc))

        contrac_nucl_matrix = backend.zeros((4,4,Lt),dtype=complex)
        calc = PionOperator()

        contrac_nucl_matrix = calc.PionC2_includeT(
            backend.asarray(vdv_src),
            backend.asarray(vdv_snk),
            peram=peram_tsrc,
            anti_peram=anti_peram,
            ne=ne,
            gm=gm
        )

        comm.Barrier()
        return  contrac_nucl_matrix.get()