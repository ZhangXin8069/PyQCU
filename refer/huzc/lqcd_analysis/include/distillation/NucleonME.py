import os
import sys

import include
# from include import get_backend,set_backend
from include import include_general as general
from include.MPI.include_MPI_tool import (MPI_init,MPI_gather_np,MPI_task_distribution,MPI_pass_numarr,MPI_get_nparr,MPI_print,MPI_slice_extract)

import math
import numpy as np,numpy
# import cupy
from time import time as timer,time
import pickle
from opt_einsum import contract

from include.include_phys import gamma

from .include_corre4dist import Corre_Dist


class NucleonOperator():
    def __init__(self):
        pass

    def nuc_c2(self,vvv_src,vvv_snk,peram1,peram2,peram3,ne=0):
        """
            Contration nucleon in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))

        c2 = backend.zeros((4,4),dtype=complex)
        ne = vvv_snk.shape[0]
        # for a in range(ne):                 ##for GPU Memory
        #     c2  += contract(
        #             "zt,ys,bc,tse,xybf,zrcg,efg->xr",
        #             g5,g5,
        #             vvv_snk[a],
        #             peram1[:,:,a,:],
        #             peram2,
        #             peram3,
        #             vvv_src.conj(),
        #         ) - contract(
        #             "zt,ys,bc,tse,xrbg,zycf,efg->xr",
        #             g5,g5,
        #             vvv_snk[a],
        #             peram1[:,:,a,:],
        #             peram2,
        #             peram3,
        #             vvv_src.conj(),
        #         )
        # for a in range(ne):                 ##for GPU Memory
        c2  = contract(
                    "zt,ys,abc,tsae,xybf,zrcg,efg->xr",
                    g5,g5,
                    vvv_snk,
                    peram1,                                 #d
                    peram2,                                 #u
                    peram3,                                 #u
                    vvv_src.conj(),
                ) - contract(
                    "zt,ys,abc,tsae,xrbg,zycf,efg->xr",
                    g5,g5,
                    vvv_snk,
                    peram1,                                 #d
                    peram2,                                 #u
                    peram3,                                 #u
                    vvv_src.conj(),
                )
 
        return c2

    def nuc_c2_NeGEVP(self,VVV_src,VVV_snk,peram1,peram2,peram3,Nsrc,Nsnk):
        """
            Contration nucleon in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))

        c2 = backend.zeros((4,4),dtype=complex)
        for a in range(Nsnk):                 ##for GPU Memory
            c2  += contract(
                    "zt,ys,bc,tse,xybf,zrcg,efg->xr",
                    g5,g5,
                    VVV_snk[a,:Nsnk,:Nsnk],
                    peram1[...,a,:Nsrc],
                    peram2[...,:Nsnk,:Nsrc],
                    peram3[...,:Nsnk,:Nsrc],
                    VVV_src[:Nsrc,:Nsrc,:Nsrc].conj(),
                ) - contract(
                    "zt,ys,bc,tse,xrbg,zycf,efg->xr",
                    g5,g5,
                    VVV_snk[a,:Nsnk,:Nsnk],
                    peram1[...,a,:Nsrc],
                    peram2[...,:Nsnk,:Nsrc],
                    peram3[...,:Nsnk,:Nsrc],
                    VVV_src[:Nsrc,:Nsrc,:Nsrc].conj(),
                )
        return c2
 

    
        
    def nuc_c3_D(self,VVV_src,VVV_snk,peram_curt,peram,ne):
        """
            Contration nucleon in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))
        assert len(peram_curt.shape) == 5
        assert len(peram.shape) == 4

        c2 = backend.zeros((4,4),dtype=complex)
        for a in range(ne):                 ##for GPU Memory
            c2  += contract(
                    "zt,ys,bc,Ttse,xybf,zrcg,efg->Txr",
                    g5,g5,
                    VVV_snk[a],
                    peram_curt[...,a,:],
                    peram,
                    peram,
                    VVV_src.conj(),
                ) - contract(
                    "zt,ys,bc,Ttse,xrbg,zycf,efg->Txr",
                    g5,g5,
                    VVV_snk[a],
                    peram_curt[...,a,:],
                    peram,
                    peram,
                    VVV_src.conj(),
                )
        return c2

    def nuc_c3_U(self,VVV_src,VVV_snk,peram_curt,peram,ne):
        """
            Contration nucleon in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))
        assert len(peram_curt.shape) == 5
        assert len(peram.shape) == 4

        c2 = backend.zeros((4,4),dtype=complex)
        for a in range(ne):                 ##for GPU Memory
            c2  += contract(
                    "zt,ys,bc,Ttse,xybf,zrcg,efg->Txr",
                    g5,g5,
                    VVV_snk[a],
                    peram[...,a,:],
                    peram_curt,
                    peram,
                    VVV_src.conj(),
                ) - contract(
                    "zt,ys,bc,Ttse,xrbg,zycf,efg->Txr",
                    g5,g5,
                    VVV_snk[a],
                    peram[...,a,:],
                    peram_curt,
                    peram,
                    VVV_src.conj(),
                )
            c2  += contract(
                    "zt,ys,bc,tse,xybf,Tzrcg,efg->Txr",
                    g5,g5,
                    VVV_snk[a],
                    peram1[...,a,:],
                    peram2,
                    peram3_curt,
                    VVV_src.conj(),
                ) - contract(
                    "zt,ys,bc,tse,xrbg,Tzycf,efg->Txr",
                    g5,g5,
                    VVV_snk[a],
                    peram1[...,a,:],
                    peram2,
                    peram3_curt,
                    VVV_src.conj(),
                )
        return c2

class NucleonME(Corre_Dist):

    def get_cur_matrix(self,pm:int):
        """
            there are 8 kinds of Nulear ME don't equal to 0.
            PM is polarize gamma matrix.
            (0) scalar >>     I     >>    gamma(0);
            (1) vector >>     I     >>    gamma(4);

            (2) AV1    >>    g5*g1  >> -1*gamma(14)
            (3) AV2    >>    g5*g2  >>    gamma(13)
            (4) AV3    >>    g5*g3  >> -1*gamma(11)

            (5) T1     >>  i*g2*g3  >>  i*gamma(6)
            (6) T2     >> -i*g1*g3  >> -i*gamma(5)
            (7) T3     >>  i*g1*g2  >>  i*gamma(3)
        """
        #S
        if pm==0:     mtr =   gamma(0)
        #V
        elif pm ==1:  mtr =   gamma(8)
        #AV
        elif pm == 2: mtr = -1*gamma(14)
        elif pm == 3: mtr =  1*gamma(13)
        elif pm == 4: mtr = -1*gamma(11)
        #T
        elif pm == 5: mtr =  1j*gamma(6)
        elif pm == 6: mtr = -1j*gamma(5)
        elif pm == 7: mtr =  1j*gamma(3)

        elif pm ==-1:
            mtr = numpy.zeros((8,4,4),dtype=complex)
            for i in range(8):
                mtr[i] = self.get_cur_matrix(pm=i)
        else: raise ValueError("Input should in range -1<=pm<=7")
        return mtr


    def get_Polarize_matrix(self,pm:int):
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
        elif pm==-1:
            mtr = numpy.zeros((8,4,4),dtype=complex)
            for ig in range(8): mtr[ig] = self.get_Polarize_matrix(pm=ig)
        else: raise ValueError("Input should in range -1<=pm<=7")
        return mtr

    def cur_peram_polarize(self,Nex,Nvcur,peram_tsrc,peram_tsnk,vzdv):
        comm,mpisize,rank = MPI_init(0)
        # Lt = self.size[3]//mpisize
        assert vzdv.shape[0] == peram_tsrc.shape[0]
        assert vzdv.shape[0] == peram_tsnk.shape[0]
        Lt = peram_tsrc.shape[0]

        backend           = include.get_backend()

        gms = backend.asarray(self.get_cur_matrix(-1))

        _peram_tsrc           = backend.asarray(peram_tsrc)
        _anti_peram_tsnk      = backend.asarray(self.anti_peram(peram_tsnk[...,:Nvcur,:]))
        _vzdv                 = backend.asarray(vzdv)

        # peram_curt      = backend.zeros((8,Lt,4,4,Nex,Nex),dtype=complex)   #[gammat, insertion time : tsep+1]
        peram_curt      = backend.zeros((8,Lt,4,4,Nex,Nex),dtype=complex)   #[gammat, insertion time : tsep+1]
        for ig in range(8):
            # peram_curt[ig]  = contract(
            #      "tabln,tns,be,tezsx->tazlx",
            #      _anti_peram_tsnk[...,:Nex,:Nvcur],
            #      _vzdv[...,:Nvcur,:Nvcur],
            #      gms[ig],
            #      _peram_tsrc[...,:Nvcur,:Nex]
            #                 )
            for it in range(Lt):
                peram_curt[ig,it]  = contract(
                    "abln,ns,be,ezsx->azlx",
                    _anti_peram_tsnk[it,...,:Nex,:Nvcur],
                    _vzdv[it,...,:Nvcur,:Nvcur],
                    gms[ig],
                    _peram_tsrc[it,...,:Nvcur,:Nex]
                )
        if rank==0: print(general.get_func_name(),":return peram_curt with shape",peram_curt.shape,'.\n')
        comm.Barrier()
        # general.GPU_clear()
        return peram_curt.get()


    # def c2_polarize(self,)
    #     calc = NucleonOperator()
    def Nuc_c2_MPItsnk_Polarize(self,tsrc,peram,ne):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

    ## VVV_src
        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt
        VVV_src     = comm.bcast( self.VVV[_tsrc,:ne,:ne,:ne], root=rot_src   )
        VVV_src     = backend.asarray(VVV_src)
        ## VVV_snk
        VVV_snk     =  self.VVV[...,:ne,:ne,:ne]

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )  # positive parity projection
        matrix_pminus = backend.asarray( 0.5 * (gamma(0) - gamma(8)) )  # negative parity projection
        g5 = backend.asarray(gamma(5))
        peram_tsrc = backend.asarray(peram[...,:ne,:ne])

        contrac_nucl_matrix = backend.zeros((Lt,4,4),dtype=complex)
        calc = NucleonOperator()
        for tsnk in range(Lt):
            contrac_nucl_matrix[tsnk]  = calc.nuc_c2(
                VVV_src,backend.asarray(VVV_snk[tsnk]),
                peram1=peram_tsrc[tsnk],
                peram2=peram_tsrc[tsnk],
                peram3=peram_tsrc[tsnk],
                ne=ne
            )
           
        sys_t = backend.zeros(Lt)
        for it in range(Lt):
            tsnk = rank*Lt+it
            sys_t[it] = -1 if tsnk<tsrc else 1
        print(sys_t)
        pmts =  backend.asarray( self.get_Polarize_matrix(-1) )

        twopt_pp = contract("xa,gar,trx,t->gt", matrix_pplus, pmts,contrac_nucl_matrix,sys_t)
        # twopt_pp[0,ig] = contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)
        comm.Barrier()
        return twopt_pp.get()

    def Nuc_c2_MPItsnk_NoTrace(self,tsrc,peram,nsrc,nsnk):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        ## VVV_src
        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt

        # vvv_src   = backend.asarray( self.bcast_VVV(real_t=tsrc,src2snk="SRC")[:nsrc,:nsrc])
        # vvv_src   = backend.asarray( self.bcast_VVV(real_t=tsrc,src2snk="SRC")[:nsrc,:nsrc])
        vvv_src   = backend.asarray( self.com_get_VVV(global_t=tsrc,src2snk="SRC")[:nsrc,:nsrc,:nsrc] )
        vvv_snk   = self.vvv_snk[...,:nsnk,:nsnk,:nsnk]

        g5 = backend.asarray(gamma(5))
        peram_tsrc = backend.asarray(peram[...,:nsnk,:nsrc])

        contrac_nucl_matrix = backend.zeros((4,4,Lt),dtype=complex)
        calc = NucleonOperator()
        for tsnk in range(Lt):
            contrac_nucl_matrix[...,tsnk]  = calc.nuc_c2(
                backend.asarray(vvv_src),backend.asarray(vvv_snk[tsnk]),
                peram1=peram_tsrc[tsnk],
                peram2=peram_tsrc[tsnk],
                peram3=peram_tsrc[tsnk],
                ne=nsnk
            )
        comm.Barrier()
        return  contrac_nucl_matrix.get()

    def Nuc_c2_MPItsnk_NoTrace_Scan(self,tsrc,peram,Nemax,Ndelta):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        ## VVV_src
        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt
        VVV_src     = comm.bcast( self.VVV[_tsrc,:Nemax,:Nemax,:Nemax], root=rot_src   )
        VVV_src     = backend.asarray(VVV_src)


        ## VVV_snk
        VVV_snk     =  self.VVV[...,:Nemax,:Nemax,:Nemax]

        g5 = backend.asarray(gamma(5))
        peram_tsrc = backend.asarray(peram[...,:Nemax,:Nemax])

        Nscan = Nemax - Ndelta + 1

        contrac_nucl_matrix = backend.zeros((Nscan,4,4,Lt),dtype=complex)
        calc = NucleonOperator()

        for ins in range(Nscan):   ##scan loop
            ns   = ins
            nend = ins+Ndelta
            for tsnk in range(Lt):
                contrac_nucl_matrix[ins,...,tsnk]  = calc.nuc_c2(
                    VVV_src[ns:nend,ns:nend,ns:nend], backend.asarray(VVV_snk[tsnk,ns:nend,ns:nend,ns:nend]),
                    peram1=peram_tsrc[tsnk,:,:,ns:nend,ns:nend],
                    peram2=peram_tsrc[tsnk,:,:,ns:nend,ns:nend],
                    peram3=peram_tsrc[tsnk,:,:,ns:nend,ns:nend],
                    ne=Ndelta
                )
        comm.Barrier()
        return  contrac_nucl_matrix.get()

    def Nuc_c2_MPItsnk_NoTrace_Scan_V2(self,tsrc,peram,Nemax,Ndelta):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        ## VVV_src
        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt
        VVV_src     = comm.bcast( self.VVV[_tsrc,:Nemax,:Nemax,:Nemax], root=rot_src   )
        VVV_src     = backend.asarray(VVV_src)
        ## VVV_snk
        VVV_snk     =  self.VVV[...,:Nemax,:Nemax,:Nemax]

        g5 = backend.asarray(gamma(5))
        peram_tsrc = backend.asarray(peram[...,:Nemax,:Nemax])

        Nscan = Nemax - Ndelta + 1

        contrac_nucl_matrix = backend.zeros((Nscan,4,4,Lt),dtype=complex)
        calc = NucleonOperator()

        for ins in range(Nscan):   ##scan loop
            ns   = ins
            nend = ins+Ndelta
            for tsnk in range(Lt):
                contrac_nucl_matrix[ins,...,tsnk]  = calc.nuc_c2(
                    VVV_src[ns:nend,ns:nend,ns:nend], backend.asarray(VVV_snk[tsnk]),
                    peram1=peram_tsrc[tsnk,:,:,  :Nemax,  ns:nend],
                    peram2=peram_tsrc[tsnk,:,:,  :Nemax,  ns:nend],
                    peram3=peram_tsrc[tsnk,:,:,  :Nemax,  ns:nend],
                    ne=Nemax
                )
        comm.Barrier()
        return  contrac_nucl_matrix.get()

    def Nuc_c2_MPItsnk_NoTrace_Scan_V3(self,tsrc,peram,Nemax):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        ## VVV_src
        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt
        VVV_src     = comm.bcast( self.VVV[_tsrc,:Nemax,:Nemax,:Nemax], root=rot_src   )
        VVV_src     = backend.asarray(VVV_src)
        ## VVV_snk
        VVV_snk     =  self.VVV[...,:Nemax,:Nemax,:Nemax]

        g5 = backend.asarray(gamma(5))
        peram_tsrc = backend.asarray(peram[...,:Nemax,:Nemax])

        contrac_nucl_matrix = backend.zeros((Nemax,4,4,Lt),dtype=complex)
        calc = NucleonOperator()
        
        for ins in range(1,Nemax):   ##scan loop
            for tsnk in range(Lt):
                contrac_nucl_matrix[ins,...,tsnk]  = calc.nuc_c2(
                    VVV_src[:ins,:ins,:ins], backend.asarray(VVV_snk[tsnk,:ins,:ins,:ins]),
                    peram1=peram_tsrc[tsnk,:,:,  :ins,  :ins],
                    peram2=peram_tsrc[tsnk,:,:,  :ins,  :ins],
                    peram3=peram_tsrc[tsnk,:,:,  :ins,  :ins],
                    ne=ins
                )
        comm.Barrier()
        return  contrac_nucl_matrix.get()



   

    def Nuc_c2_NeGEVP_NoTrace(self,tsrc,peram,Nelist:list):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        root = (rank==0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        if root: t0 = timer()
        if root: print("INFO: Begin function:",general.get_func_name(),".")
        if root: print("INFO: ","NeList=",Nelist)

        ## VVV_src
        rot_src    = tsrc // Lt 
        _tsrc      = tsrc % Lt
        ne_max     = max(Nelist)
        VVV_src    = comm.bcast( self.VVV[_tsrc,:ne_max,:ne_max,:ne_max], root=rot_src   )
        VVV_src    = backend.asarray(VVV_src)
        ## VVV_snk
        VVV_snk    =  self.VVV[...,:ne_max,:ne_max,:ne_max]

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )              # positive parity projection
        matrix_pminus = backend.asarray( 0.5 * (gamma(0) - gamma(8)) )              # negative parity projection
        g5 = backend.asarray(gamma(5))
        peram_tsrc    = backend.asarray(peram[...,:ne_max,:ne_max])

        num_ne = len(Nelist)
        c2 = numpy.zeros( (num_ne,num_ne,4,4,Lt), dtype=complex )       #NeSrc,NeSnk,dirac,dirac,tsrc,tsnk

        def calcfunc(Nsrc,Nsnk):
            calc = NucleonOperator()
            contrac_nucl_matrix = backend.zeros((4,4,Lt),dtype=complex)
            for tsnk in range(Lt):
                contrac_nucl_matrix[...,tsnk]  = calc.nuc_c2_NeGEVP(
                    VVV_src,backend.asarray(VVV_snk[tsnk]),
                    peram1=peram_tsrc[tsnk],
                    peram2=peram_tsrc[tsnk],
                    peram3=peram_tsrc[tsnk],
                    Nsrc=Nsrc, Nsnk=Nsnk
                )
            return  contrac_nucl_matrix.get()

        for ins in range(num_ne):
            for ink in range(num_ne):
                if ins == ink:
                    c2[ins,ink] = calcfunc(Nelist[ins],Nelist[ink])
                if ins > ink:
                    c2[ins,ink] = calcfunc(Nelist[ins],Nelist[ink])
                    c2[ink,ins] = c2[ins,ink]
                if ins < ink: pass
          
        comm.Barrier()
        if root:  tf = timer()
        if root:  print(general.get_func_name(), f":calcualtion NeGEVP Nucleon C2 contraction use time {tf-t0} secs"   )
        return  c2

    def Nuc_c3_Polarize_MPIT(self,tsrc,tsep,peram_tsrc2tsnk,peram_curt,nex):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        root=(rank==0)
        # gt           = mpisize
        # Lt      = self.size[3]//gt

        assert vzdv.shape[0] == peram_tsrc.shape[0]
        assert vzdv.shape[0] == peram_tsnk.shape[0]
        Lt = peram_tsrc.shape[0]

        contrac_nucl_matrix = backend.zeros((Lt,4,4),dtype=complex)

        ## VVV_src
        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt
        VVV_src     = comm.bcast( self.VVV[_tsrc,:nex,:nex,:nex], root=rot_src   )
        VVV_src     = backend.asarray(VVV_src)

        ## VVV_snk
        tsnk        = (tsrc + tsep)%self.size[3]
        rot_snk     = tsnk // Lt 
        _tsnk       = tsnk % Lt
        VVV_snk     = comm.bcast( self.VVV[_tsnk,:nex,:nex,:nex], root=rot_snk   )
        VVV_snk     = backend.asarray( VVV_snk )

        sys_t = -1 if tsnk<tsrc else 1                                  ##Counterperiodic boundary conditions

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )  # positive parity projection
        g5 = backend.asarray(gamma(5))

        peram_tsrc2tsnk = backend.asarray(peram_tsrc2tsnk[...,:nex,:nex])
        peram_curt      = backend.asarray(peram_curt[...,:nex,:nex])

        twopt_pp = backend.zeros( (2,8,Lt), dtype=complex )  ##(ud:0->d,1->u,gm,Nt)

        ## D-quark
        for ig in range(8):
            contrac_nucl_matrix = contract(
                    "zt,ys,abc,Ttsae,xybf,zrcg,efg->Txr",
                    g5,g5,
                    VVV_snk,
                    peram_curt[ig],
                    peram_tsrc2tsnk,
                    peram_tsrc2tsnk,
                    VVV_src.conj(),
                ) - contract(
                    "zt,ys,abc,Ttsae,xrbg,zycf,efg->Txr",
                    g5,g5,
                    VVV_snk,
                    peram_curt[ig],
                    peram_tsrc2tsnk,
                    peram_tsrc2tsnk,
                    VVV_src.conj(),
                )
            # pmt   = self.get_Polarize_matrix(ig)
            pmt   = backend.asarray(self.get_Polarize_matrix(ig))
            twopt_pp[0,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)

        ## U-quark
        for ig in range(8):
            contrac_nucl_matrix = contract(
                    "zt,ys,abc,tsae,Txybf,zrcg,efg->Txr",
                    g5,g5,
                    VVV_snk,
                    peram_tsrc2tsnk,
                    peram_curt[ig],
                    peram_tsrc2tsnk,
                    VVV_src.conj(),
                ) + contract(
                    "zt,ys,abc,tsae,xybf,Tzrcg,efg->Txr",
                    g5,g5,
                    VVV_snk,
                    peram_tsrc2tsnk,
                    peram_tsrc2tsnk,
                    peram_curt[ig],
                    VVV_src.conj(),
                ) - contract(
                    "zt,ys,abc,tsae,Txrbg,zycf,efg->Txr",
                    g5,g5,
                    VVV_snk,
                    peram_tsrc2tsnk,
                    peram_curt[ig],
                    peram_tsrc2tsnk,
                    VVV_src.conj(),
                )- contract(
                    "zt,ys,abc,tsae,xrbg,Tzycf,efg->Txr",
                    g5,g5,
                    VVV_snk,
                    peram_tsrc2tsnk,
                    peram_tsrc2tsnk,
                    peram_curt[ig],
                    VVV_src.conj(),
                )

            pmt   = backend.asarray(self.get_Polarize_matrix(ig))
            twopt_pp[1,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)

        return twopt_pp.get()    ##(ud:0->d,1->u,gm,Nt)


    def Nuc_c3_Polarize(self,tsrc,tsep,peram_tsrc2tsnk,peram_curt,nex):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        root=(rank==0)

        Lt = tsep+1
        # peram_curt      = backend.zeros((8,Lt,4,4,Nex,Nex),dtype=complex)
        assert peram_curt.shape[1] == Lt

        contrac_nucl_matrix = backend.zeros((Lt,4,4),dtype=complex)

        tsnk        = (tsrc + tsep)%self.size[3]
        sys_t = -1 if tsnk<tsrc else 1          ##Counterperiodic boundary conditions

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )                  # positive parity projection
        g5 = backend.asarray(gamma(5))

        # nsrc = vvv_src.shape[0]
        # nsnk = vvv_snk.shape[0]

        # nsrc = peram_curt.shape[5]
        # nsnk = peram_curt.shape[4]

        ## VVV

        vvv_src     = backend.asarray( self.com_get_VVV(global_t=tsrc,src2snk="SRC") )[:nex,:nex,:nex]
        vvv_snk     = backend.asarray( self.com_get_VVV(global_t=tsnk,src2snk="SNK") )[:nex,:nex,:nex]


        peram_tsrc2tsnk = backend.asarray(peram_tsrc2tsnk[...,:nex,:nex])
        peram_curt      = backend.asarray(peram_curt[...,:nex,:nex])

        twopt_pp = backend.zeros( (2,8,Lt), dtype=complex )                             ##(ud:0->d,1->u,gm,Nt)

        if nex <=150:
        ## D-quark
            for ig in range(8):
                contrac_nucl_matrix = contract(
                        "zt,ys,abc,Ttsae,xybf,zrcg,efg->Txr",
                        g5,g5,
                        vvv_snk,
                        peram_curt[ig],
                        peram_tsrc2tsnk,
                        peram_tsrc2tsnk,
                        vvv_src.conj(),
                    ) - contract(
                        "zt,ys,abc,Ttsae,xrbg,zycf,efg->Txr",
                        g5,g5,
                        vvv_snk,
                        peram_curt[ig],
                        peram_tsrc2tsnk,
                        peram_tsrc2tsnk,
                        vvv_src.conj(),
                    )
                pmt   = backend.asarray(self.get_Polarize_matrix(ig))
                twopt_pp[0,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)

            ## U-quark
            for ig in range(8):
                contrac_nucl_matrix = contract(
                        "zt,ys,abc,tsae,Txybf,zrcg,efg->Txr",
                        g5,g5,
                        vvv_snk,
                        peram_tsrc2tsnk,
                        peram_curt[ig],
                        peram_tsrc2tsnk,
                        vvv_src.conj(),
                    ) + contract(
                        "zt,ys,abc,tsae,xybf,Tzrcg,efg->Txr",
                        g5,g5,
                        vvv_snk,
                        peram_tsrc2tsnk,
                        peram_tsrc2tsnk,
                        peram_curt[ig],
                        vvv_src.conj(),
                    ) - contract(
                        "zt,ys,abc,tsae,Txrbg,zycf,efg->Txr",
                        g5,g5,
                        vvv_snk,
                        peram_tsrc2tsnk,
                        peram_curt[ig],
                        peram_tsrc2tsnk,
                        vvv_src.conj(),
                    )- contract(
                        "zt,ys,abc,tsae,xrbg,Tzycf,efg->Txr",
                        g5,g5,
                        vvv_snk,
                        peram_tsrc2tsnk,
                        peram_tsrc2tsnk,
                        peram_curt[ig],
                        vvv_src.conj(),
                    )
                pmt   = backend.asarray(self.get_Polarize_matrix(ig))
                twopt_pp[1,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)
        else:
            contrac_nucl_matrix  = backend.zeros( (Lt,4,4), dtype=complex )
            for t in peram_curt.shape[1]:
                for ig in range(8):
                    contrac_nucl_matrix[t] = contract(
                            "zt,ys,abc,tsae,xybf,zrcg,efg->xr",
                            g5,g5,
                            vvv_snk,
                            peram_curt[ig,t],
                            peram_tsrc2tsnk,
                            peram_tsrc2tsnk,
                            vvv_src.conj(),
                        ) - contract(
                            "zt,ys,abc,tsae,xrbg,zycf,efg->xr",
                            g5,g5,
                            vvv_snk,
                            peram_curt[ig,t],
                            peram_tsrc2tsnk,
                            peram_tsrc2tsnk,
                            vvv_src.conj(),
                        )
                    pmt   = backend.asarray(self.get_Polarize_matrix(ig))
                    twopt_pp[0,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)

                ## U-quark
            contrac_nucl_matrix  = backend.zeros( (Lt,4,4), dtype=complex )
            for t in peram_curt.shape[1]:
                for ig in range(8):
                    contrac_nucl_matrix[t] = contract(
                            "zt,ys,abc,tsae,xybf,zrcg,efg->xr",
                            g5,g5,
                            vvv_snk,
                            peram_tsrc2tsnk,
                            peram_curt[ig,t],
                            peram_tsrc2tsnk,
                            vvv_src.conj(),
                        ) + contract(
                            "zt,ys,abc,tsae,xybf,Tzrcg,efg->Txr",
                            g5,g5,
                            vvv_snk,
                            peram_tsrc2tsnk,
                            peram_tsrc2tsnk,
                            peram_curt[ig,t],
                            vvv_src.conj(),
                        ) - contract(
                            "zt,ys,abc,tsae,Txrbg,zycf,efg->Txr",
                            g5,g5,
                            vvv_snk,
                            peram_tsrc2tsnk,
                            peram_curt[ig,t],
                            peram_tsrc2tsnk,
                            vvv_src.conj(),
                        )- contract(
                            "zt,ys,abc,tsae,xrbg,Tzycf,efg->Txr",
                            g5,g5,
                            vvv_snk,
                            peram_tsrc2tsnk,
                            peram_tsrc2tsnk,
                            peram_curt[ig,t],
                            vvv_src.conj(),
                        )


                    pmt   = backend.asarray(self.get_Polarize_matrix(ig))
                    twopt_pp[1,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)
        if root: print("INFO:return 3-point correlator with shape ",twopt_pp.shape,'\n')
        return twopt_pp.get()    ##(ud:0->d,1->u,gm,Nt)






class XiOperator():
    """
        XiOperator  class for Nucleon 2-point function and 3-point function contraction.
        ======================================
            Sigma baryon operator:  s[su]
        ======================================
    """
    def __init__(self):  pass

    def c2(self,vvv_src,vvv_snk,peram_u,peram_s,ne=50):
        """

            Contration nucleon in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))

        c2 = backend.zeros((4,4),dtype=complex)
        ne = vvv_snk.shape[0]
        c2  = contract(
                    "zt,ys,abc,tsae,xybf,zrcg,efg->xr",
                    g5,g5,
                    vvv_snk,
                    peram_u,                                 #u
                    peram_s,                                 #s
                    peram_s,                                 #s
                    vvv_src.conj(),
                ) - contract(
                    "zt,ys,abc,tsae,xrbg,zycf,efg->xr",
                    g5,g5,
                    vvv_snk,
                    peram_u,                                 #u
                    peram_s,                                 #s
                    peram_s,                                 #s
                    vvv_src.conj(),
                )
 
        return c2

class XiME(NucleonME):

    def Xi_c2_Naive_MPItsnk_NoTrace(self,tsrc,peramS,peramL,nsrc,nsnk):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        ## VVV_src
        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt

        vvv_src   = backend.asarray( self.com_get_VVV(global_t=tsrc,src2snk="SRC")[:nsrc,:nsrc,:nsrc] )
        vvv_snk   = self.vvv_snk[...,:nsnk,:nsnk,:nsnk]

        peramS_tsrc = backend.asarray(peramS[...,:nsnk,:nsrc])
        peramL_tsrc = backend.asarray(peramL[...,:nsnk,:nsrc])

        contrac_nucl_matrix = backend.zeros((4,4,Lt),dtype=complex)
        calc = XiOperator()
        for tsnk in range(Lt):
            contrac_nucl_matrix[...,tsnk]  = calc.c2(
                backend.asarray(vvv_src),
                backend.asarray(vvv_snk[tsnk]),
                peram_u=peramL_tsrc[tsnk],
                peram_s=peramS_tsrc[tsnk],
                ne=nsnk
            )
        comm.Barrier()
        return  contrac_nucl_matrix.get()


    def Xi_c3_Polarize(self,tsrc,tsep,peram_tsrc2tsnk_S,peram_tsrc2tsnk_L,peram_curt_S,peram_curt_L,nex):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        root=(rank==0)

        Ltcur = tsep+1
        # peram_curt      = backend.zeros((8,Lt,4,4,Nex,Nex),dtype=complex)
        assert peram_curt_L.shape[1] == Ltcur
        assert peram_curt_S.shape[1] == Ltcur

        contrac_nucl_matrix = backend.zeros((Ltcur,4,4),dtype=complex)

        tsnk        = (tsrc + tsep)%self.size[3]
        sys_t = -1 if tsnk<tsrc else 1          ##Counterperiodic boundary conditions

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )                  # positive parity projection
        g5 = backend.asarray(gamma(5))

        vvv_src     = backend.asarray( self.com_get_VVV(global_t=tsrc,src2snk="SRC") )[:nex,:nex,:nex]
        vvv_snk     = backend.asarray( self.com_get_VVV(global_t=tsnk,src2snk="SNK") )[:nex,:nex,:nex]

        peram_tsrc2tsnk_L = backend.asarray(peram_tsrc2tsnk_L[...,:nex,:nex])
        peram_tsrc2tsnk_S = backend.asarray(peram_tsrc2tsnk_S[...,:nex,:nex])

        peram_curt_L      = backend.asarray(peram_curt_L[...,:nex,:nex])
        peram_curt_S      = backend.asarray(peram_curt_S[...,:nex,:nex])

        twopt_pp = backend.zeros( (2,8,Ltcur), dtype=complex )                             ##(ud:0->d,1->u,gm,Nt)

        ## U-quark
        for ig in range(8):
            contrac_nucl_matrix = contract(
                    "zt,ys,abc,Ttsae,xybf,zrcg,efg->Txr",
                    g5,g5,
                    vvv_snk,
                    peram_curt_L[ig],
                    peram_tsrc2tsnk_S,
                    peram_tsrc2tsnk_S,
                    vvv_src.conj(),
                ) - contract(
                    "zt,ys,abc,Ttsae,xrbg,zycf,efg->Txr",
                    g5,g5,
                    vvv_snk,
                    peram_curt_L[ig],
                    peram_tsrc2tsnk_S,
                    peram_tsrc2tsnk_S,
                    vvv_src.conj(),
                )
            pmt   = backend.asarray(self.get_Polarize_matrix(ig))
            twopt_pp[0,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)

        ## S-quark
        for ig in range(8):
            contrac_nucl_matrix = contract(
                    "zt,ys,abc,tsae,Txybf,zrcg,efg->Txr",
                    g5,g5,
                    vvv_snk,
                    peram_tsrc2tsnk_L,
                    peram_curt_S[ig],
                    peram_tsrc2tsnk_S,
                    vvv_src.conj(),
                ) + contract(
                    "zt,ys,abc,tsae,xybf,Tzrcg,efg->Txr",
                    g5,g5,
                    vvv_snk,
                    peram_tsrc2tsnk_L,
                    peram_tsrc2tsnk_S,
                    peram_curt_S[ig],
                    vvv_src.conj(),
                ) - contract(
                    "zt,ys,abc,tsae,Txrbg,zycf,efg->Txr",
                    g5,g5,
                    vvv_snk,
                    peram_tsrc2tsnk_L,
                    peram_curt_S[ig],
                    peram_tsrc2tsnk_S,
                    vvv_src.conj(),
                )- contract(
                    "zt,ys,abc,tsae,xrbg,Tzycf,efg->Txr",
                    g5,g5,
                    vvv_snk,
                    peram_tsrc2tsnk_L,
                    peram_tsrc2tsnk_S,
                    peram_curt_S[ig],
                    vvv_src.conj(),
                )
            pmt   = backend.asarray(self.get_Polarize_matrix(ig))
            twopt_pp[1,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)

        if root: print("INFO:return 3-point correlator with shape ",twopt_pp.shape,'\n')
        return twopt_pp.get()    ##(ud:0->d,1->u,gm,Nt)



