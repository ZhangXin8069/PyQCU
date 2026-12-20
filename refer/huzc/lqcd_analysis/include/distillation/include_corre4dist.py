import os
import sys

import include
# from include import get_backend,set_backend
from include import MPI_init,MPI_gather_np
from include import include_general as general
# from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_slice_extract,MPI_print
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_slice_extract,MPI_print,Comm_data_exchange
from include import MPI_init,MPI_gather_np

import math
import numpy as np,numpy
# import cupy
from time import time as timer,time
from opt_einsum import contract
import pickle
from opt_einsum import contract

from include.include_phys import gamma

class Corre_Dist():
    def __init__(self,cfg_ens,conf_id, salo_eigen, salo_peram,action_setup=None): 
        if action_setup is None:  self.cfg    = include.Inform_clover_U(cfg_ens)
        else:                     self.cfg    = action_setup
        self.size   = self.cfg.size
        self.eigen  = salo_eigen
        self.peram  = salo_peram

    
    def add_vdv(self,px,py,pz,nw=-1):
        # backend =include.get_backend()
        # vdv_src = self.eigen.vdv_load(nw,-px,-py,-pz)
        # # vdv_src      = self.eigen.vdv_allt_mpi(nw,-px,-py,-pz,gather=0)
        # self.vdv_src = backend.asarray( vdv_src )
        # vdv_snk = self.eigen.vdv_load(nw, px, py, pz) 
        # # vdv_snk      = self.eigen.vdv_allt_mpi(nw,px,py,pz,gather=0)
        # self.vdv_snk = backend.asarray(vdv_snk)
        pass
        return 0
    
    def add_VDV(self,vdv,src2snk:str):
        backend = include.get_backend()
        if   src2snk=="SRC": 
            self.vdv_src = numpy.asarray(vdv)
            MPI_print(f"Add source vdv with shape {self.vdv_src.shape} to self.vsv_src.")
        elif src2snk=="SNK": 
            self.vdv_snk = numpy.asarray(vdv)
            MPI_print(f"Add sink vdv with shape {self.vdv_snk.shape} to self.vsv_snk.")
        else:   raise ValueError("src2snk should be \"SRC\".")
        return 0
    
    def get_VDV(self,real_t,src2snk="SRC"):    ##waring: there is errors.

        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        _rot_rank   = real_t // Lt 
        _tsrc       = real_t % Lt

        if    src2snk=="SRC":   vdv = self.vdv_src 
        elif  src2snk=="SNK":   vdv = self.vdv_snk 
        vdv_bcast = comm.bcast( vdv[_tsrc], root=_rot_rank   )

        return vdv_bcast

    def bcast_VDV(self,real_t,src2snk="SRC"):

        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        _rot_rank   = real_t // Lt 
        _tsrc       = real_t % Lt


        if    src2snk=="SRC":   vdv = self.vdv_src 
        elif  src2snk=="SNK":   vdv = self.vdv_snk 
        try:
            vdv_bcast = comm.bcast( vdv[_tsrc], root=_rot_rank   )
        except:
            MPI_print(f"RANK{rank}-ERROR: bcast VDV failed at real_t={real_t}, src2snk={src2snk}, _rot_rank={_rot_rank}, _tsrc={_tsrc}.")
            raise ValueError
            
        

        return vdv_bcast


    def com_get_VDV(self,global_t:int,src2snk:str):
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt
        tlist = [global_t]
        if src2snk == "SRC":  return MPI_slice_extract(self.vdv_src,tlist,axis=0)[0]
        if src2snk == "SNK":  return MPI_slice_extract(self.vdv_snk,tlist,axis=0)[0]

    def Comm_add_VDV(self,vdv,src2snk:str):
        backend = include.get_backend()
        if   src2snk=="SRC": 
            self.vdv_src_comm = Comm_data_exchange(data=vdv,axis=0)
            self.vdv_src_comm.start_listener()
            MPI_print(f"Add source vdv with shape {vdv.shape} to self.vsv_src_comm .")
        elif src2snk=="SNK": 
            self.vdv_snk_comm = Comm_data_exchange(data=vdv,axis=0)
            self.vdv_snk_comm.start_listener()
            MPI_print(f"Add snk vdv with shape {vdv.shape} to self.vsv_snk_comm .")
        else:   raise ValueError("src2snk should be \"SRC\".")
        return 0

    def Comm_get_VDV(self,global_t:int,src2snk:str, timeout=10):
        t = global_t % self.size[3]
        if   src2snk == "SRC":  data = self.vdv_src_comm.get_data(t,timeout=timeout)
        elif src2snk == "SNK":  data = self.vdv_snk_comm.get_data(t,timeout=timeout)
        else: raise ValueError("src2snk should be \"SRC\" or \"SNK\" .")
        return data 







    def add_VVV(self,vvv,src2snk:str):
        backend = include.get_backend()
        if src2snk=="SRC": 
            self.vvv_src = numpy.asarray(vvv)
            MPI_print("Add source vvv to self.vvv_src with shape ",self.vvv_src.shape)
        elif src2snk=="SNK": 
            self.vvv_snk = numpy.asarray(vvv)
            MPI_print("Add sink vvv to self.vvv_snk with shape ",  self.vvv_snk.shape)
        else:   raise ValueError("src2snk should be \"SRC\" or \"SNK\".")
        return 0

    def bcast_VVV(self,real_t,src2snk="SRC"):

        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        _rot_rank   = real_t // Lt 
        _tsrc       = real_t % Lt

        if    src2snk=="SRC":   vvv = self.vvv_src 
        elif  src2snk=="SNK":   vvv = self.vvv_snk 
        vvv_bcast = comm.bcast( vvv[_tsrc], root=_rot_rank   )

        return vvv_bcast

    def com_get_VVV(self,global_t,src2snk):
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt
        tlist = [global_t]
        # print(self.vvv_src.shape)
        # print(self.vvv_snk.shape)
        if src2snk == "SRC":  return MPI_slice_extract(self.vvv_src,tlist,axis=0)[0]
        if src2snk == "SNK":  return MPI_slice_extract(self.vvv_snk,tlist,axis=0)[0]

    def Comm_add_VVV(self,vvv,src2snk:str):
        backend = include.get_backend()
        if   src2snk=="SRC": 
            self.vvv_src_comm = Comm_data_exchange(data=vvv,axis=0)
            self.vvv_src_comm.start_listener()
            MPI_print(f"Add source vvv with shape {vvv.shape} to self.vvv_src_comm .")
        elif src2snk=="SNK": 
            self.vvv_snk_comm = Comm_data_exchange(data=vvv,axis=0)
            self.vvv_snk_comm.start_listener()
            MPI_print(f"Add snk vvv with shape {vvv.shape} to self.vvv_snk_comm .")
        else:   raise ValueError("src2snk should be \"SRC\".")
        return 0

    def Comm_get_VVV(self,global_t:int,src2snk:str, timeout=10):
        t = global_t % self.size[3]
        if   src2snk == "SRC":  data = self.vvv_src_comm.get_data(t,timeout=timeout)
        elif src2snk == "SNK":  data = self.vvv_snk_comm.get_data(t,timeout=timeout)
        else: raise ValueError("src2snk should be \"SRC\" or \"SNK\" .")
        return data 

    def anti_peram(self,peram):
        backend = include.get_backend()
        g15     = backend.asarray(gamma(15))
        peram   = backend.asarray(peram)

        if len(peram.shape) == 5:
            tlen = peram.shape[0]
            _anti_peram = numpy.zeros(peram.shape,dtype=complex).transpose(0,1,2,4,3)
            for t in range(tlen): _anti_peram[t]= contract( "ab,cblm,cd->adml",g15, peram[t].conj(),g15).get()

        elif len(peram.shape) == 4: _anti_peram = contract( "ab,cblm,cd->adml", g15, backend.asarray(peram).conj(),g15).get()
        else:
            raise TypeError
            return -1
        return  _anti_peram

    def cur_peram(self, Nvcur,peram_tsrc,peram_tsnk,vzdv,gcur=8):
        backend           = include.get_backend()
        gm                = backend.asarray(gamma(gcur))
        _peram_tsrc       = backend.asarray(peram_tsrc)
        _anti_peram_tsnk_temp = self.anti_peram(peram_tsnk[...,:Nvcur,:])
        _anti_peram_tsnk  = backend.asarray(_anti_peram_tsnk_temp)
        _vzdv             = backend.asarray(vzdv)

        peram_curt      = contract(
                                "tabln,tns,be,tezsx->tazlx",
                                _anti_peram_tsnk[...,:,:Nvcur],
                                _vzdv[...,:Nvcur,:Nvcur],
                                gm,
                                _peram_tsrc[...,:Nvcur,:]
                            )

        return peram_curt.get()

    def cur_peram_4point(self, peram_tsrc,peram_tsnk,ope12,gcur=8,tsrc_global=0,tsep=0):


        comm,mpisize,rank = MPI_init(0)
        comm.Barrier()
        MPI_print(f"RANK{rank}-INFO: Calculating Current Perambulator for 4-Point Function.")
        comm.Barrier()
        
        backend         = include.get_backend()
        gm              = backend.asarray(gamma(gcur))
        anti_peram_tsnk = self.anti_peram(peram_tsnk)

        no  = int((tsep+1)*(tsep+2)/2)    ## to1 and to2   to1>=to2
        Nex = peram_tsrc.shape[-1]
        peram_curt      = numpy.zeros( (no,4,4,Nex,Nex), dtype=complex)

        ino = -1
        for to1 in range(tsep+1):
            to1_global =  (tsrc_global + to1) % self.size[3]
            # MPI_print(to1_global)
            _vdv = MPI_slice_extract(ope12,[to1_global],axis=0)[0]
            for to2 in range(to1,tsep+1):
                ino = ino + 1
                deltaT = to1 - to1
                
                # print(anti_peram_tsnk[to2].shape)
                # print(_vdv[deltaT].shape)
                # print(peram_tsrc[to1].shape)

                peram_curt[ino] = contract(
                    "ab ln  ,  bc  ,  cd ns  ,  de  ,  ef sx  -> af lx",
                    backend.asarray(anti_peram_tsnk[to2]),
                    gm,
                    backend.asarray(_vdv[deltaT]),
                    gm,
                    backend.asarray(peram_tsrc[to1])
                ).get()
            comm.Barrier()
        comm.Barrier()
        MPI_print(
            general.get_func_name(),"return current perambulators with shape ",peram_curt.shape
        )

        return peram_curt


    # def cur_peram_polarize(self, Nvcur,peram_tsrc,peram_tsnk,vzdv,pgm):
    #     backend           = include.get_backend()
    #     gm                = backend.asarray(get_Polarize_matrix(pgm))
    #     _peram_tsrc       = backend.asarray(peram_tsrc)
    #     _anti_peram_tsnk_temp = self.anti_peram(peram_tsnk[...,:Nvcur,:])
    #     _anti_peram_tsnk  = backend.asarray(_anti_peram_tsnk_temp)
    #     _vzdv             = backend.asarray(vzdv)

    #     Lt = _anti_peram_tsnk.shape[0]
    #     peram_curt = backend.zeros((Lt,4,4,_anti_peram_tsnk.shape[3],_peram_tsrc.shape[4]))
    #     # peram_curt  = contract(
    #     #                         "tabln,tns,be,tezsx->tazlx",
    #     #                         _anti_peram_tsnk[it,...,:,:Nvcur],
    #     #                         _vzdv[...,:Nvcur,:Nvcur],
    #     #                         gm,
    #     #                         _peram_tsrc[...,:Nvcur,:]
    #     #                     )
    #     for it in range(_anti_peram_tsnk.shape[0]):
    #         peram_curt[it]  = contract(
    #                             "abln,ns,be,ezsx->azlx",
    #                             _anti_peram_tsnk[it,...,:Nvcur],
    #                             _vzdv[it,...,:Nvcur,:Nvcur],
    #                             gm,
    #                             _peram_tsrc[it,...,:Nvcur,:]
    #                         )

    #     return peram_curt.get()

    def cur_peram_v2(self,Nsrc, Nvcur,Nsnk,peram_tsrc,peram_tsnk,vzdv,gcur=8):
        peram_tsrc      = peram_tsrc[...,:Nvcur,:Nsrc]
        peram_tsnk      = peram_tsnk[...,:Nvcur,:Nsnk]
        return self.cur_peram(Nvcur,peram_tsrc,peram_tsnk,vzdv,gcur)
 
    def cur_peram_disConnec(self,gcur,Nvcur):
        backend  = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        Lt       = self.size[3]//mpisize
        # gm       = backend.asarray(gamma(gcur))
        peram_curt_disc = backend.zeros((Lt,Nvcur),dtype=complex)
        for it in range(Lt):
            tsrc                = rank * Lt + it
            peram               = self.peram.load_t(tsrc)[tsrc]        
            peram_curt_disc[it] = contract(
                "abnn,ab -> n",
                backend.asarray(peram[...,:Nvcur,:Nvcur]),backend.asarray(gamma(gcur))
            )     # tcur
        print(include.general.get_func_name(), ": return Quark Loop dimension",peram_curt_disc.shape)
        return peram_curt_disc

    def quarkLoop(self,peramTOself,gcur,Nvcur,vzdv):
        """
            program is used to contraction quark loop for local current.
        """
        assert len(peramTOself.shape) == 5
        backend         = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        Lt              = self.size[3]//mpisize
        peram_curt_disc = backend.zeros(Lt,dtype=complex)
        for it in range(Lt):
            tsrc                = rank * Lt + it
            # peram               = self.peram.load_t(tsrc)[tsrc]        
            peram_curt_disc[it] = contract(
                "abnl,ln,ab ->",
                backend.asarray(peramTOself[it,...,:Nvcur,:Nvcur]),backend.asarray(vzdv[it,:Nvcur,:Nvcur]), backend.asarray(gamma(gcur))
            )     # tcur
        print(include.general.get_func_name(), ": return Quark Loop dimension",peram_curt_disc.shape)
        return peram_curt_disc

    def quarkLoop_old(self,peramTOself,gcur,Nvcur,vzdv):
        """
            program is used to contraction quark loop for local current.
        """
        assert len(peramTOself.shape) == 5
        backend         = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        Lt              = self.size[3]//mpisize
        peram_curt_disc = backend.zeros(Lt,dtype=complex)
        for it in range(Lt):
            tsrc                = rank * Lt + it
            # peram               = self.peram.load_t(tsrc)[tsrc]        
            peram_curt_disc[it] = contract(
                "abnn,nn,ab ->",
                backend.asarray(peramTOself[it,...,:Nvcur,:Nvcur]),backend.asarray(vzdv[it,:Nvcur,:Nvcur]), backend.asarray(gamma(gcur))
            )     # tcur
        print(include.general.get_func_name(), ": return Quark Loop dimension",peram_curt_disc.shape)
        return peram_curt_disc


    def c2_pion_tsrc(self,tsrc, Neig):
        backend         = include.get_backend()
        g15             = backend.asarray(gamma(15))
        peram_tsrc      = backend.asarray( self.peram.load_t(tsrc)[...,:Neig,:Neig] )
        anti_peram_tsrc = self.anti_peram(peram_tsrc)

        C2 = backend.zeros(self.size[3],dtype=complex)
        for tsnk in range(self.size[3]):
            C2[tsnk] = contract(
                        "ab, bcij,cd,jk,dakl,li->",
                        g15, 
                        anti_peram_tsrc[tsnk], 
                        g15,backend.asarray(self.vdv_snk[tsnk]),
                        peram_tsrc[tsnk],
                        backend.asarray(self.vdv_src[tsrc])
                    )
        return C2



    def corre_exPion(self,tsrc,peram,anti_peram,ne=-1):

        comm,mpisize,rank = MPI_init(0)
        backend = include.get_backend()
        
        peram        = backend.asarray(peram[...,:ne,:ne])
        anti_peram   = backend.asarray(anti_peram[...,:ne,:ne])
        g15          = backend.asarray(gamma(15))

        cor = backend.zeros(self.size[3],dtype=complex)
        for tsnk in range(self.size[3]):
            cor[tsnk] = contract(
                        "ab, bcij,cd,jk,dakl,li->",
                        g15, 
                        anti_peram[tsnk], 
                        g15,
                        backend.asarray(self.vdv_snk[tsnk,:ne,:ne]),
                        peram[tsnk],
                        backend.asarray(self.vdv_src[tsrc,:ne,:ne])
                    )
        import cupy
        if backend == cupy: cor=cor.get()
        return cor

    def corre_exPion_MPIT(self,tsrc,peram,anti_peram,ne=-1):
        comm,mpisize,rank = MPI_init(0)
        gt = mpisize

        backend = include.get_backend()
        
        peram        = backend.asarray(peram[...,:ne,:ne])
        anti_peram   = backend.asarray(anti_peram[...,:ne,:ne])
        g15          = backend.asarray(gamma(15))

        # cor = backend.zeros(self.size[3],dtype=complex)
        # Lt = self.size[3]/gt
        # rot = tsrc // Lt 
        # t   = tsrc % Lt
        # print(self.vdv_src[t].shape)
        # _vdv_src = comm.bcast( self.vdv_src[t],root=rot   )
        _vdv_src = self.bcast_VDV(tsrc,"SRC") 
        print(_vdv_src)

        cor = contract(
                "ab,tbcij,cd,tjk,tdakl,il->t",
                g15, 
                anti_peram, 
                g15,
                self.vdv_snk[...,:ne,:ne],
                peram,
                _vdv_src[:ne,:ne]
        )

        import cupy
        if backend == cupy:
            cor=cor.get()
        return cor

    def quasiPDF_pion(self, tsrc,tsnk, peram_curt, peram_src2snk,ne=-1):

        comm,mpisize,rank = MPI_init(0)
        gt = mpisize

        backend      = include.get_backend()
        anti_peram   = backend.asarray(self.anti_peram(peram_src2snk))
        g15          = backend.asarray(gamma(15))
        cor = contract(
                        "ab, bcij,cd,jk,tdakl,li->t",
                        g15, 
                        anti_peram[...,:ne,:ne], 
                        g15,
                        backend.asarray(self.vdv_snk[tsnk,:ne,:ne]),
                        backend.asarray(peram_curt[...,:ne,:ne]),
                        backend.asarray(self.vdv_src[tsrc,:ne,:ne])
                    )

        import cupy
        if backend == cupy:
            cor=cor.get()
        return cor

    def quasiPDF_pion_MPIT( self, tsrc, tsnk, peram_curt, peram_src2snk, ne=-1):

        backend      = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt           = mpisize
        Lt      = self.size[3]/gt

        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt
        _vdv_src    = comm.bcast( self.vdv_src[_tsrc],root=rot_src   )

        rot_snk     = tsnk // Lt 
        _tsnk       = tsnk % Lt
        _vdv_snk = comm.bcast( self.vdv_snk[_tsnk],root=rot_snk   )

        anti_peram   = backend.asarray(self.anti_peram(peram_src2snk))
        g15          = backend.asarray(gamma(15))

        cor = contract(
                        "ab, bcij,cd,jk,tdakl,li->t",
                        g15, 
                        anti_peram[...,:ne,:ne], 
                        g15,
                        backend.asarray(_vdv_snk[:ne,:ne]),
                        backend.asarray(peram_curt[...,:ne,:ne]),
                        backend.asarray(_vdv_src[:ne,:ne])
                    )

        if backend == cupy:
            cor=cor.get()
        return cor




    def Nuc_C2_MPIT(self,tsrc,peram_tsrc,ne):

        comm,mpisize,rank = MPI_init(0)
        gt = mpisize
        backend = include.get_backend()

        Lt = self.size[3] // gt

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )  # positive parity projection
        matrix_pminus = backend.asarray( 0.5 * (gamma(0) - gamma(8)) )  # negative parity projection

        sys_t = backend.zeros(Lt)
        g5 = backend.asarray(gamma(5))
        for it in range(Lt):
            tsnk = rank*Lt+it
            sys_t[it] = -1 if tsnk<tsrc else 1
        print(sys_t)

        peram_tsrc = backend.asarray(peram_tsrc[...,:ne,:ne])   
        ## VVV_src
        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt
        VVV_src     = comm.bcast( self.VVV[_tsrc,:ne,:ne,:ne], root=rot_src   )
        VVV_src     = backend.asarray(VVV_src)
        ## VVV_snk
        VVV_snk     =backend.asarray( self.VVV[...,:ne,:ne,:ne] )

        def nucleon_tsrc():
            twopt_pp    = backend.zeros(Lt,dtype=complex)
            # twopt_pm    = backend.zeros(Lt,dtype=complex)
            contrac_nucl_matrix = numpy.zeros((Lt,4,4),dtype=complex)

            time_tsk = timer()

            contrac_nucl_matrix = contract(
                        "zq,ys,tabc,tqsae,txybf,tzrcg,efg->txr",
                        g5,g5,
                        VVV_snk,
                        peram_tsrc,peram_tsrc,peram_tsrc,
                        VVV_src.conj(),
                    ) - contract(
                        "zq,ys,tabc,tqsae,txrbg,tzycf,efg->txr",
                        g5,g5,
                        VVV_snk,
                        peram_tsrc,peram_tsrc,peram_tsrc,
                        VVV_src.conj(),
                    )

            twopt_pp = contract("xr,trx,t->t", matrix_pplus, contrac_nucl_matrix,sys_t)
            return twopt_pp.get()
        return nucleon_tsrc()

    def Nuc_c2_tsnk(self,tsrc,peram,ne):

        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt           = mpisize
        Lt      = self.size[3]//gt

        twopt               = backend.zeros((Lt),dtype=complex)
        contrac_nucl_matrix = backend.zeros((Lt,4,4),dtype=complex)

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

        for tsk in range(Lt):
            time_tsk = timer()
            contrac_nucl_matrix[tsk] = contract(
                    "zt,ys,abc,tsae,xybf,zrcg,efg->xr",
                    g5,g5,
                    backend.asarray(VVV_snk[tsk]),
                    peram_tsrc[tsk],
                    peram_tsrc[tsk],
                    peram_tsrc[tsk],
                    VVV_src.conj(),
                ) - contract(
                    "zt,ys,abc,tsae,xrbg,zycf,efg->xr",
                    g5,g5,
                    backend.asarray(VVV_snk[tsk]),
                    peram_tsrc[tsk],
                    peram_tsrc[tsk],
                    peram_tsrc[tsk],
                    VVV_src.conj(),
                )

        sys_t = backend.zeros(Lt)
        for it in range(Lt):
            tsnk = rank*Lt+it
            sys_t[it] = -1 if tsnk<tsrc else 1
        print(sys_t)
        twopt_pp = contract("xr,trx,t->t", matrix_pplus, contrac_nucl_matrix,sys_t)
        return twopt_pp.get()
    
 
    def Nuc_c2_MPItsnk(self,tsrc,peram,ne):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt           = mpisize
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
        twopt_pp = contract("xr,trx,t->t", matrix_pplus, contrac_nucl_matrix,sys_t)

        comm.Barrier()
        return twopt_pp.get()


    def Nuc_c2_tsnk_GEVPvsEig(self,tsrc,peram,Neig,dimGEVP=1):
        
        assert Neig%dimGEVP==0
        ne = Neig//dimGEVP  
        
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        twopt_GEVP          = numpy.zeros((Lt,dimGEVP,dimGEVP),dtype=complex)
        contrac_nucl_matrix = backend.zeros((Lt,4,4),dtype=complex)
        ## VVV_src
        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )  # positive parity projection
        matrix_pminus = backend.asarray( 0.5 * (gamma(0) - gamma(8)) )  # negative parity projection
        g5 = backend.asarray(gamma(5))

        peram = backend.asarray(peram)
        for i in range(dimGEVP):      #src
            for j in range(dimGEVP):  #snk
                peram_tsrc = backend.asarray(peram[..., j*ne:(j+1)*ne, i*ne:(i+1)*ne])

                VVV_src     = backend.asarray(comm.bcast( 
                    self.VVV[_tsrc,i*ne:(i+1)*ne,i*ne:(i+1)*ne,i*ne:(i+1)*ne], root=rot_src
                ))
                VVV_snk     = backend.asarray( self.VVV[..., j*ne:(j+1)*ne, j*ne:(j+1)*ne, j*ne:(j+1)*ne] )

                for tsk in range(Lt):
                    time_tsk = timer()
                    contrac_nucl_matrix[tsk] = contract(
                            "zt,ys,abc,tsae,xybf,zrcg,efg->xr",
                            g5,g5,
                            VVV_snk[tsk],
                            peram_tsrc[tsk],
                            peram_tsrc[tsk],
                            peram_tsrc[tsk],
                            VVV_src.conj(),
                        ) - contract(
                            "zt,ys,abc,tsae,xrbg,zycf,efg->xr",
                            g5,g5,
                            VVV_snk[tsk],
                            peram_tsrc[tsk],
                            peram_tsrc[tsk],
                            peram_tsrc[tsk],
                            VVV_src.conj(),
                        )

                sys_t = backend.zeros(Lt)
                for it in range(Lt):
                    tsnk = rank*Lt+it
                    sys_t[it] = -1 if tsnk<tsrc else 1
                print(sys_t)
                twopt_pp = contract("xr,trx,t->t", matrix_pplus, contrac_nucl_matrix,sys_t)
                twopt_GEVP[:,j,i] = twopt_pp.get()
        return twopt_GEVP

    def Nuc_c2_tsnk_GEVPvsEig_v2(self,tsrc,peram,Neig,dimGEVP=1):
        
        assert Neig%dimGEVP==0

        calc = NucleonOperator()
        ne = Neig//dimGEVP  
        
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        twopt_GEVP          = numpy.zeros((Lt,dimGEVP,dimGEVP),dtype=complex)
        contrac_nucl_matrix = backend.zeros((Lt,4,4),dtype=complex)
        ## VVV_src
        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )  # positive parity projection
        matrix_pminus = backend.asarray( 0.5 * (gamma(0) - gamma(8)) )  # negative parity projection
        g5 = backend.asarray(gamma(5))

        peram = backend.asarray(peram)
        for i in range(dimGEVP):      #src
            for j in range(dimGEVP):  #snk
                peram_tsrc = backend.asarray(peram[..., :(j+1)*ne, :(i+1)*ne])

                VVV_src     = backend.asarray(comm.bcast( 
                    self.VVV[_tsrc,:(i+1)*ne,:(i+1)*ne,:(i+1)*ne], root=rot_src
                ))
                VVV_snk     = backend.asarray( self.VVV[..., :(j+1)*ne, :(j+1)*ne, :(j+1)*ne] )

                for tsnk in range(Lt):

                    contrac_nucl_matrix[tsnk]  = calc.nuc_c2(
                        VVV_src,VVV_snk[tsnk],
                        peram1=peram_tsrc[tsnk],
                        peram2=peram_tsrc[tsnk],
                        peram3=peram_tsrc[tsnk],
                        ne=ne
                    )

                    # contrac_nucl_matrix[tsk] = contract(
                    #         "zt,ys,abc,tsae,xybf,zrcg,efg->xr",
                    #         g5,g5,
                    #         VVV_snk[tsk],
                    #         peram_tsrc[tsk],
                    #         peram_tsrc[tsk],
                    #         peram_tsrc[tsk],
                    #         VVV_src.conj(),
                    #     ) - contract(
                    #         "zt,ys,abc,tsae,xrbg,zycf,efg->xr",
                    #         g5,g5,
                    #         VVV_snk[tsk],
                    #         peram_tsrc[tsk],
                    #         peram_tsrc[tsk],
                    #         peram_tsrc[tsk],
                    #         VVV_src.conj(),
                    #     )

                sys_t = backend.zeros(Lt)
                for it in range(Lt):
                    tsnk = rank*Lt+it
                    sys_t[it] = -1 if tsnk<tsrc else 1
                # print(sys_t)
                twopt_pp = contract("xr,trx,t->t", matrix_pplus, contrac_nucl_matrix,sys_t)
                twopt_GEVP[:,j,i] = twopt_pp.get()
        return twopt_GEVP





    def Nuc_c3_MPIT(self,tsrc,tsep,peram_tsrc2tsnk,peram_curt,nex):

        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt           = mpisize
        Lt      = self.size[3]//gt

        twopt               = backend.zeros((Lt),dtype=complex)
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

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )  # positive parity projection
        g5 = backend.asarray(gamma(5))

        peram_tsrc2tsnk = backend.asarray(peram_tsrc2tsnk[...,:nex,:nex])
        peram_curt      = backend.asarray(peram_curt[...,:nex,:nex])


        contrac_nucl_matrix = contract(
                "zt,ys,abc,Ttsae,xybf,zrcg,efg->Txr",
                g5,g5,
                VVV_snk,
                peram_curt,
                peram_tsrc2tsnk,
                peram_tsrc2tsnk,
                VVV_src.conj(),
            ) - contract(
                "zt,ys,abc,Ttsae,xrbg,zycf,efg->Txr",
                g5,g5,
                VVV_snk,
                peram_curt,
                peram_tsrc2tsnk,
                peram_tsrc2tsnk,
                VVV_src.conj(),
            )

        sys_t = -1 if tsnk<tsrc else 1
        twopt_pp = sys_t * contract("xr,Trx->T", matrix_pplus, contrac_nucl_matrix)

        return twopt_pp.get()


    def Nuc_Dquark_c3_Polarize_MPIT(self,tsrc,tsep,peram_tsrc2tsnk,peram_curt,nex,PM:int):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt           = mpisize
        Lt      = self.size[3]//gt

        twopt               = backend.zeros((Lt),dtype=complex)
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

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )  # positive parity projection
        g5 = backend.asarray(gamma(5))

        peram_tsrc2tsnk = backend.asarray(peram_tsrc2tsnk[...,:nex,:nex])
        peram_curt      = backend.asarray(peram_curt[...,:nex,:nex])

        time_tsk = timer()
        contrac_nucl_matrix = contract(
                "zt,ys,abc,Ttsae,xybf,zrcg,efg->Txr",
                g5,g5,
                VVV_snk,
                peram_curt,
                peram_tsrc2tsnk,
                peram_tsrc2tsnk,
                VVV_src.conj(),
            ) - contract(
                "zt,ys,abc,Ttsae,xrbg,zycf,efg->Txr",
                g5,g5,
                VVV_snk,
                peram_curt,
                peram_tsrc2tsnk,
                peram_tsrc2tsnk,
                VVV_src.conj(),
            )

        sys_t = -1 if tsnk<tsrc else 1
        pmt   = get_Polarize_matrix(PM)
        twopt_pp = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)

        return twopt_pp.get()


    def Nuc_Uquark_c3_MPIT(self,tsrc,tsep,peram_tsrc2tsnk,peram_curt,nex):

        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt           = mpisize
        Lt      = self.size[3]//gt

        twopt               = backend.zeros((Lt),dtype=complex)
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

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )  # positive parity projection
        g5 = backend.asarray(gamma(5))

        peram_tsrc2tsnk = backend.asarray(peram_tsrc2tsnk[...,:nex,:nex])
        peram_curt      = backend.asarray(peram_curt[...,:nex,:nex])


        time_tsk = timer()

        contrac_nucl_matrix = contract(
                "zt,ys,abc,tsae,Txybf,zrcg,efg->Txr",
                g5,g5,
                VVV_snk,
                peram_tsrc2tsnk,
                peram_curt,
                peram_tsrc2tsnk,
                VVV_src.conj(),
            ) + contract(
                "zt,ys,abc,tsae,xybf,Tzrcg,efg->Txr",
                g5,g5,
                VVV_snk,
                peram_tsrc2tsnk,
                peram_tsrc2tsnk,
                peram_curt,
                VVV_src.conj(),
            ) - contract(
                "zt,ys,abc,tsae,Txrbg,zycf,efg->Txr",
                g5,g5,
                VVV_snk,
                peram_tsrc2tsnk,
                peram_curt,
                peram_tsrc2tsnk,
                VVV_src.conj(),
            )- contract(
                "zt,ys,abc,tsae,xrbg,Tzycf,efg->Txr",
                g5,g5,
                VVV_snk,
                peram_tsrc2tsnk,
                peram_tsrc2tsnk,
                peram_curt,
                VVV_src.conj(),
            )



        sys_t = -1 if tsnk<tsrc else 1
        twopt_pp = sys_t * contract("xr,Trx->T", matrix_pplus, contrac_nucl_matrix)

        return twopt_pp.get()







    def Nuc_c3_disc_MPIT(self,tsrc,tsep,peram_tsrc2tsnk,quark_loop,vzdv,nex):

        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt           = mpisize
        Lt      = self.size[3]//gt

        twopt               = backend.zeros((Lt),dtype=complex)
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

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )  # positive parity projection
        g5 = backend.asarray(gamma(5))

        peram_tsrc2tsnk = backend.asarray(peram_tsrc2tsnk[...,:nex,:nex])
        # peram_curt      = backend.asarray(peram_curt[...,:nex,:nex])


        time_tsk = timer()
        contrac_nucl_matrix = contract(
                "zt,ys,abc,tsae,xybf,zrcg,efg->xr",
                g5,g5,
                VVV_snk,
                peram_tsrc2tsnk,
                peram_tsrc2tsnk,
                peram_tsrc2tsnk,
                VVV_src.conj(),
            ) - contract(
                "zt,ys,abc,tsae,xrbg,zycf,efg->xr",
                g5,g5,
                VVV_snk,
                peram_tsrc2tsnk,
                peram_tsrc2tsnk,
                peram_tsrc2tsnk,
                VVV_src.conj(),
            )

        sys_t       = -1 if tsnk<tsrc else 1
        twopt_pp    = sys_t * contract("xr,rx->", matrix_pplus, contrac_nucl_matrix)
        n_cur       = vzdv.shape[-1]+1
        _quark_loop  = contract("Tn,Tnn->T",quark_loop[:,:n_cur],vzdv)
        c3_discon   = twopt_pp * _quark_loop   #Tcur,Nsrc
        print(c3_discon)

        return c3_discon.get()



    def cur_c4_peram(self,t1,t2, Nvcur,peram_tsrc,peram_tsnk,vzdv,gcur1=8,gcur2=8):
        backend               = include.get_backend()
        gm1                   = backend.asarray(gamma(gcur1))
        gm2                   = backend.asarray(gamma(gcur2))
        _peram_tsrc           = backend.asarray(peram_tsrc[t1])
        _anti_peram_tsnk_temp = self.anti_peram(peram_tsnk[t2,...,:Nvcur,:])
        _anti_peram_tsnk      = backend.asarray(_anti_peram_tsnk_temp)
        _vzdv                 = backend.asarray(vzdv)

        peram_mid = backend.asarray(self.peram.load_t(t1)[t2])

        peram_curt1      = contract(
                                "abln,ns,be,ezsx->azlx",
                                peram_mid[...,:,:Nvcur],
                                _vzdv[t1,:Nvcur,:Nvcur],
                                gm1,
                                _peram_tsrc[...,:Nvcur,:]
                            )

        # peram_curt      = contract(
        #                         "tabln,tns,be,tezsx->tazlx",
        #                         _anti_peram_tsnk[...,:,:Nvcur],
        #                         _vzdv[...,:Nvcur,:Nvcur],
        #                         gm,
        #                         _peram_tsrc[...,:Nvcur,:]
        #                     )

        peram_curt = contract(
            "abln,ns,be,ezsx->azlx",
            _anti_peram_tsnk[...,:,:Nvcur],
            _vzdv[t2,:Nvcur,:Nvcur],
            gm2,
            peram_curt1[...,:Nvcur,:]
        )

        return peram_curt.get()

    def c4_pion_MPIT( self, tsrc, tsnk, peram_curt, peram_src2snk, ne=-1):

        backend      = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt           = mpisize
        Lt           = self.size[3]/gt

        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt
        _vdv_src    = comm.bcast( self.vdv_src[_tsrc],root=rot_src   )

        rot_snk     = tsnk // Lt 
        _tsnk       = tsnk % Lt
        _vdv_snk    = comm.bcast( self.vdv_snk[_tsnk],root=rot_snk   )



        anti_peram  = backend.asarray(self.anti_peram(peram_src2snk))
        g15         = backend.asarray(gamma(15))

        cor = contract(
                        "ab, bcij,cd,jk,dakl,li->",
                        g15, 
                        anti_peram[...,:ne,:ne], 
                        g15,
                        backend.asarray(_vdv_snk[:ne,:ne]),
                        backend.asarray(peram_curt[...,:ne,:ne]),
                        backend.asarray(_vdv_src[:ne,:ne])
                    )

        import cupy
        if backend == cupy: cor=cor.get()
        return cor

    def c2Nuc_GEVPvsEigen( self, peram_curt, peram_src2snk, ne=-1):

        backend      = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt           = mpisize
        Lt           = self.size[3]/gt

        rot_src     = tsrc // Lt 
        _tsrc       = tsrc % Lt
        _vdv_src    = comm.bcast( self.vdv_src[_tsrc],root=rot_src   )

        rot_snk     = tsnk // Lt 
        _tsnk       = tsnk % Lt
        _vdv_snk = comm.bcast( self.vdv_snk[_tsnk],root=rot_snk   )



        anti_peram   = backend.asarray(self.anti_peram(peram_src2snk))
        g15          = backend.asarray(gamma(15))

        cor = contract(
                        "ab, bcij,cd,jk,dakl,li->",
                        g15, 
                        anti_peram[...,:ne,:ne], 
                        g15,
                        backend.asarray(_vdv_snk[:ne,:ne]),
                        backend.asarray(peram_curt[...,:ne,:ne]),
                        backend.asarray(_vdv_src[:ne,:ne])
                    )

        import cupy
        if backend == cupy:
            cor=cor.get()
        return cor





class NucleonOperator():
    def __init__(self):
        pass

    def nuc_c2(self,VVV_src,VVV_snk,peram1,peram2,peram3,ne):
        """
            Contration nucleon in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))

        c2 = backend.zeros((4,4),dtype=complex)
        for a in range(ne):                 ##for GPU Memory
            c2  += contract(
                    "zt,ys,bc,tse,xybf,zrcg,efg->xr",
                    g5,g5,
                    VVV_snk[a],
                    peram1[:,:,a,:],
                    peram2,
                    peram3,
                    VVV_src.conj(),
                ) - contract(
                    "zt,ys,bc,tse,xrbg,zycf,efg->xr",
                    g5,g5,
                    VVV_snk[a],
                    peram1[:,:,a,:],
                    peram2,
                    peram3,
                    VVV_src.conj(),
                )
        return c2
        
    def nuc_c3_D(self,VVV_src,VVV_snk,peram_curt,peram,ne):
        return self.nuc_c2(VVV_src,VVV_snk,peram_curt,peram,peram,ne)

    def nuc_c3_U(self,VVV_src,VVV_snk,peram_curt,peram,ne):
        return self.nuc_c2(VVV_src,VVV_snk,peram,peram_curt,peram,ne) + self.nuc_c2(VVV_src,VVV_snk,peram,peram,peram_curt,ne)





