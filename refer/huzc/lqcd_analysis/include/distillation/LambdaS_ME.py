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
from .NucleonME  import  NucleonME

class LambdaSOperator():
    def __init__(self):
        pass

    def c2_naive(self,vvv_src,vvv_snk,peramL,peramS,ne=0):
        """
            Contration Lambda_s in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))

        c2 = backend.zeros((4,4),dtype=complex)
        ne = vvv_snk.shape[0]

        for a in range(ne):                 ##for GPU Memory
            c2  += contract(
    "zt,   ys,  bc,              tse,              xrbg,      zycf,      efg->         xr",
    g5,    g5,  vvv_snk[a],    peramL[:,:,a,:],    peramS,   peramL, vvv_src.conj(),
                )
        return c2

    def c2(self,vvv_src,vvv_snk,peramL,peramS,ne=0):
        """
            Contration Lambda_s in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))

        c2 = backend.zeros((4,4),dtype=complex)
        ne = vvv_snk.shape[0]

        # for a in range(ne):                 ##for GPU Memory
        c2  = ( 
        #? source type 1 (ud)s
            -4 * contract(
        #!                       u                     d            s
    "      lmn,        fd,     fe mi,      ec,       dc nj,      ba lk,      ijk->          ba",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
           +2 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femi,      ec,        dc lj,      ba nk,      ijk->         da",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
           +2 * contract(
        #!                       u                     d            s
    "        lmn,      db,      feni,      ec,        dc lj,      ba mk,      ijk->         fa",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        #? source type 2 (us)d
           +2 * contract(
        #!                       u                     d            s
    "        lmn,      fd,      femi,      ea,        dc nk,      ba lj,      ijk->         bc",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
           -1 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femi,      ea,        dc lk,      ba nj,      ijk->         dc",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
           -1 * contract(
        #!                       u                     d            s
    "        lmn,      db,      feni,      ea,        dc lk,      ba mj,      ijk->         fc",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        #? source type 3 (ds)u
           +2 * contract(
        #!                       u                     d            s
    "        lmn,      fd,      femk,      ca,        dc ni,      ba lj,      ijk->         be",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
           -1 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femi,      ca,        dc lk,      ba nj,      ijk->         de",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
           -1 * contract(
        #!                       u                     d            s
    "        lmn,      db,      feni,      ca,        dc lk,      ba mj,      ijk->         fe",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        )

        return c2

    def c2_split(self,vvv_src,vvv_snk,peramL,peramS,ne=0):
        """
            Contration Lambda_s in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))

        c2 = backend.zeros((9,4,4),dtype=complex)
        ne = vvv_snk.shape[0]

        # for a in range(ne):                 ##for GPU Memory
        c2[0]  = ( 
        #? source type 1 (ud)s
           +4 * contract(
        #!                       u                     d            s
    "      lmn,        fd,     fe mi,      ec,       dc nj,      ba lk,      ijk->          ba",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        )
        c2[1] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femi,      ec,        dc lj,      ba nk,      ijk->         da",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        )
        c2[2] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      db,      feni,      ec,        dc lj,      ba mk,      ijk->         fa",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        )
        #? source type 2 (us)d
        c2[3] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      fd,      femi,      ea,        dc nk,      ba lj,      ijk->         bc",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        )
        c2[4] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femi,      ea,        dc lk,      ba nj,      ijk->         dc",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        )
        c2[5] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      db,      feni,      ea,        dc lk,      ba mj,      ijk->         fc",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        )
        #? source type 3 (ds)u
        c2[6] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      fd,      femk,      ca,        dc ni,      ba lj,      ijk->         be",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        )
        c2[7] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femk,      ca,        dc li,      ba nj,      ijk->         de",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        )
        c2[8] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      db,      fenk,      ca,        dc li,      ba mj,      ijk->         fe",
          vvv_snk,     g5,     peramL,     g5,       peramL ,    peramS,  vvv_src.conj(),
                )
        )

        return c2

    def c2_uds(self,vvv_src,vvv_snk,u_peram,d_peram,s_peram):
        """
            Contration Lambda_s in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))

        c2 = backend.zeros((9,4,4),dtype=complex)
        c2[0]  = ( 
        #? source type 1 (ud)s
           +4 * contract(
        #!                       u                     d            s
    "      lmn,        fd,     fe mi,      ec,       dc nj,      ba lk,      ijk->          ba",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[1] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femi,      ec,        dc lj,      ba nk,      ijk->         da",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[2] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      db,      feni,      ec,        dc lj,      ba mk,      ijk->         fa",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        #? source type 2 (us)d
        c2[3] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      fd,      femi,      ea,        dc nk,      ba lj,      ijk->         bc",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[4] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femi,      ea,        dc lk,      ba nj,      ijk->         dc",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[5] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      db,      feni,      ea,        dc lk,      ba mj,      ijk->         fc",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        #? source type 3 (ds)u
        c2[6] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      fd,      femk,      ca,        dc ni,      ba lj,      ijk->         be",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[7] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femk,      ca,        dc li,      ba nj,      ijk->         de",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[8] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      db,      fenk,      ca,        dc li,      ba mj,      ijk->         fe",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        return c2

    def c2_uds_U(self,vvv_src,vvv_snk,u_peram,d_peram,s_peram):
        """
            Contration Lambda_s in source and sink. 
            There is no any prejection even parity.
            peram1 is d-quark propagator, while peram2 peram3 means u-quark.
        """
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))

        c2 = backend.zeros((9,4,4),dtype=complex)
        c2[0]  = ( 
        #? source type 1 (ud)s
           +4 * contract(
        #!                       u                     d            s
    "      lmn,        fd,     fe mi,      ec,       dc nj,      ba lk,      ijk->          ba",
          vvv_snk,     g5,     u_peram,    g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[1] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femi,      ec,        dc lj,      ba nk,      ijk->         da",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[2] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      db,      feni,      ec,        dc lj,      ba mk,      ijk->         fa",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        #? source type 2 (us)d
        c2[3] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      fd,      femi,      ea,        dc nk,      ba lj,      ijk->         bc",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[4] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femi,      ea,        dc lk,      ba nj,      ijk->         dc",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[5] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      db,      feni,      ea,        dc lk,      ba mj,      ijk->         fc",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        #? source type 3 (ds)u
        c2[6] = (
           -2 * contract(
        #!                       u                     d            s
    "        lmn,      fd,      femk,      ca,        dc ni,      ba lj,      ijk->         be",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[7] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      fb,      femk,      ca,        dc li,      ba nj,      ijk->         de",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c2[8] = (
           +1 * contract(
        #!                       u                     d            s
    "        lmn,      db,      fenk,      ca,        dc li,      ba mj,      ijk->         fe",
          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        return c2
    
    def  c3_cur_uds(self,vvv_src,vvv_snk,u_peram,d_peram,s_peram,tsep):
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))
        c3 = backend.zeros((9,tsep+1,4,4),dtype=complex)
        if     (len(u_peram.shape)==5 and u_peram.shape[0] == (tsep+1)  ): cur_q = "u"
        elif   (len(d_peram.shape)==5 and d_peram.shape[0] == (tsep+1)  ): cur_q = "d"
        elif   (len(s_peram.shape)==5 and s_peram.shape[0] == (tsep+1)  ): cur_q = "s"
        else:  raise  ValueError

        #? 0:
        if cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index =  "      lmn,        fd,    Tfe mi,     ec,       dc nj,       ba lk,      ijk->   Tba"
        elif cur_q == "d":
            index =  "      lmn,        fd,     fe mi,     ec,      Tdc nj,       ba lk,      ijk->   Tba"
        elif cur_q == "s":
            index =  "      lmn,        fd,     fe mi,     ec,       dc nj,      Tba lk,      ijk->   Tba"
        c3[0] = 4 * contract(index,
                            vvv_snk,    g5,     u_peram,   g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        #? 1st:
        if cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index = "       lmn,        fb,    Tfe mi,     ec,        dc lj,      ba nk,      ijk->    Tda"
        elif cur_q == "d":
            index = "       lmn,        fb,     fe mi,     ec,       Tdc lj,      ba nk,      ijk->    Tda"
        elif cur_q == "s":
            index = "       lmn,        fb,     fe mi,     ec,        dc lj,     Tba nk,      ijk->    Tda"
        c3[1] = (
           -2 * contract( index,
                           vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c3[2] = c3[1]
        c3[3] = c3[1]
        c3[6] = c3[1]

        #? 4th:

        if   cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index ="        lmn,        fb,     Tfemi,      ea,        dc lk,      ba nj,      ijk->  Tdc"
        elif cur_q == "d":
            index ="        lmn,        fb,      femi,      ea,       Tdc lk,      ba nj,      ijk->  Tdc"
        elif cur_q == "s":
            index ="        lmn,        fb,      femi,      ea,        dc lk,     Tba nj,      ijk->  Tdc"

        c3[4] = (
           +1 * contract( index,
                         vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c3[8] = c3[4]

        #? 5th:
        if   cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index = "       lmn,        db,     Tfeni,      ea,        dc lk,      ba mj,      ijk->  Tfc"
        elif cur_q == "d":
            index = "       lmn,        db,      feni,      ea,       Tdc lk,      ba mj,      ijk->  Tfc"
        elif cur_q == "s":
            index = "       lmn,        db,      feni,      ea,        dc lk,     Tba mj,      ijk->  Tfc"
        c3[5] = (
           1 * contract( index, 
                           vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        c3[7] = c3[5]
        return  c3

    def  c3_cur_uds_FullO(self,vvv_src,vvv_snk,u_peram,d_peram,s_peram,tsep):
        backend = include.get_backend()
        g5 = backend.asarray(gamma(5))
        c3 = backend.zeros((9,tsep+1,4,4),dtype=complex)
        if     (len(u_peram.shape)==5 and u_peram.shape[0] == (tsep+1)  ): cur_q = "u"
        elif   (len(d_peram.shape)==5 and d_peram.shape[0] == (tsep+1)  ): cur_q = "d"
        elif   (len(s_peram.shape)==5 and s_peram.shape[0] == (tsep+1)  ): cur_q = "s"
        else:  raise  ValueError

        #? 0:
        if cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index =  "      lmn,        fd,    Tfe mi,     ec,       dc nj,       ba lk,      ijk->   Tba"
        elif cur_q == "d":
            index =  "      lmn,        fd,     fe mi,     ec,      Tdc nj,       ba lk,      ijk->   Tba"
        elif cur_q == "s":
            index =  "      lmn,        fd,     fe mi,     ec,       dc nj,      Tba lk,      ijk->   Tba"
        c3[0] = 4 * contract(index,
                            vvv_snk,    g5,     u_peram,   g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        #? 1st:
        if cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index = "       lmn,        fb,    Tfe mi,     ec,        dc lj,      ba nk,      ijk->    Tda"
        elif cur_q == "d":
            index = "       lmn,        fb,     fe mi,     ec,       Tdc lj,      ba nk,      ijk->    Tda"
        elif cur_q == "s":
            index = "       lmn,        fb,     fe mi,     ec,        dc lj,     Tba nk,      ijk->    Tda"
        c3[1] = (
           -2 * contract( index,
                           vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )
        #? 2nd:
        if cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index =  "      lmn,        db,     Tfeni,      ec,        dc lj,      ba mk,      ijk->   Tfa"
        elif cur_q == "d":
            index =  "      lmn,        db,      feni,      ec,       Tdc lj,      ba mk,      ijk->   Tfa"
        elif cur_q == "s":
            index =  "      lmn,        db,      feni,      ec,        dc lj,     Tba mk,      ijk->   Tfa"
        c3[2] = (
           -2 * contract( index,
                           vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )

        #? 3nd:
        if cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index =  "      lmn,        fd,     Tfemi,      ea,        dc nk,      ba lj,      ijk-> Tbc"  
        elif cur_q == "d":
            index =  "      lmn,        fd,      femi,      ea,       Tdc nk,      ba lj,      ijk-> Tbc"  
        elif cur_q == "s":
            index =  "      lmn,        fd,      femi,      ea,        dc nk,     Tba lj,      ijk-> Tbc"  
        c3[3] = (
            -2 * contract( index,
                          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
            )
        )

        #? 4th
        if cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index ="        lmn,        fb,     Tfemi,      ea,        dc lk,      ba nj,      ijk->  Tdc"
        elif cur_q == "d":
            index ="        lmn,        fb,      femi,      ea,       Tdc lk,      ba nj,      ijk->  Tdc"
        elif cur_q == "s":
            index ="        lmn,        fb,      femi,      ea,        dc lk,     Tba nj,      ijk->  Tdc"
        c3[4] = (
            1 * contract( index,
                          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
            )
        )

        #? 5th
        if cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index ="        lmn,        db,     Tfeni,      ea,        dc lk,      ba mj,      ijk->    Tfc"
        elif cur_q == "d":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index ="        lmn,        db,      feni,      ea,       Tdc lk,      ba mj,      ijk->    Tfc"
        elif cur_q == "s":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index ="        lmn,        db,      feni,      ea,        dc lk,     Tba mj,      ijk->    Tfc"
        c3[5] = (
            1 * contract( index,
                          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
            )
        )

        #? 6th
        if cur_q == "u":
        #!                  vvv         Cg5       u        Cg5          d            s        vvv
            index ="        lmn,        fd,     Tfemk,      ca,        dc ni,      ba lj,      ijk->  Tbe"
        elif cur_q == "d":
            index ="        lmn,        fd,      femk,      ca,       Tdc ni,      ba lj,      ijk->  Tbe"
        elif cur_q == "s":
            index ="        lmn,        fd,      femk,      ca,        dc ni,     Tba lj,      ijk->  Tbe"
        c3[6] = (
            -2 *  contract( index,
                          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
            )
        )

        #? 7th
        if cur_q == "u":
        #!                  vvv        Cg5       u        Cg5          d            s        vvv
            index ="        lmn,       fb,     Tfemk,      ca,        dc li,      ba nj,      ijk-> Tde"
        elif cur_q == "d":
            index ="        lmn,       fb,      femk,      ca,       Tdc li,      ba nj,      ijk-> Tde"
        elif cur_q == "s":
            index ="        lmn,       fb,      femk,      ca,        dc li,     Tba nj,      ijk-> Tde"

        c3[7] = (
            1 *  contract( index,
                          vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
            )
        )

        #? 8th
        if cur_q == "u":
        #!                  vvv       Cg5       u        Cg5          d            s        vvv
            index="         lmn,      db,     Tfenk,      ca,        dc li,      ba mj,      ijk->   Tfe"
        elif cur_q == "d":
            index="         lmn,      db,      fenk,      ca,       Tdc li,      ba mj,      ijk->   Tfe"
        elif cur_q == "s":
            index="         lmn,      db,      fenk,      ca,        dc li,     Tba mj,      ijk->   Tfe"
        c3[8] = (
           +1 * contract( index,
                        vvv_snk,     g5,     u_peram,     g5,      d_peram ,  s_peram,  vvv_src.conj(),
                )
        )

        return  c3














class LambdaME(NucleonME):

    def Lambda_c2_Naive_MPItsnk_NoTrace(self,tsrc,peramS,peramL,nsrc,nsnk):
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
        peramS_tsrc = backend.asarray(peramS[...,:nsnk,:nsrc])
        peramL_tsrc = backend.asarray(peramL[...,:nsnk,:nsrc])

        contrac_nucl_matrix = backend.zeros((4,4,Lt),dtype=complex)
        calc = LambdaSOperator()
        for tsnk in range(Lt):
            contrac_nucl_matrix[...,tsnk]  = calc.c2_naive(
                backend.asarray(vvv_src),
                backend.asarray(vvv_snk[tsnk]),
                peramL=peramL_tsrc[tsnk],
                peramS=peramS_tsrc[tsnk],
                ne=nsnk
            )
        comm.Barrier()
        return  contrac_nucl_matrix.get()

    def Lambda_c2_MPItsnk_NoTrace(self,tsrc,peramS,peramL,nsrc,nsnk):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        gt      = mpisize
        Lt      = self.size[3]//gt

        #vvv
        vvv_src     = backend.asarray( self.com_get_VVV(global_t=tsrc,src2snk="SRC")[:nsrc,:nsrc,:nsrc] )
        vvv_snk     = self.vvv_snk[...,:nsnk,:nsnk,:nsnk]

        #peram
        peramS_tsrc = backend.asarray(peramS[...,:nsnk,:nsrc])
        peramL_tsrc = backend.asarray(peramL[...,:nsnk,:nsrc])

        contrac_nucl_matrix = backend.zeros((9,4,4,Lt),dtype=complex)
        calc = LambdaSOperator()
        for tsnk in range(Lt):
            contrac_nucl_matrix[...,tsnk]  = calc.c2_uds(
                vvv_src=backend.asarray(vvv_src),
                vvv_snk=backend.asarray(vvv_snk[tsnk]),
                u_peram=peramL_tsrc[tsnk],
                d_peram=peramL_tsrc[tsnk],
                s_peram=peramS_tsrc[tsnk],
            )
        comm.Barrier()
        return  contrac_nucl_matrix.get()

    def LambdaS_c3_Polarize(self,tsrc,tsep,peram_tsrc2tsnk_S,peram_tsrc2tsnk_L,peram_curt_S,peram_curt_L,nex):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        root=(rank==0)

        Lt = tsep+1
        # peram_curt      = backend.zeros((8,Lt,4,4,Nex,Nex),dtype=complex)
        assert peram_curt_L.shape[1] == Lt
        assert peram_curt_S.shape[1] == Lt

        contrac_nucl_matrix = backend.zeros((Lt,4,4),dtype=complex)

        tsnk        = (tsrc + tsep)%self.size[3]
        sys_t = -1 if tsnk<tsrc else 1          ##Counterperiodic boundary conditions

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )                  # positive parity projection
        g5 = backend.asarray(gamma(5))

        ## VVV

        vvv_src     = backend.asarray( self.com_get_VVV(global_t=tsrc,src2snk="SRC") )[:nex,:nex,:nex]
        vvv_snk     = backend.asarray( self.com_get_VVV(global_t=tsnk,src2snk="SNK") )[:nex,:nex,:nex]

        # peram_tsrc2tsnk = backend.asarray(peram_tsrc2tsnk[...,:nex,:nex])
        # peram_curt      = backend.asarray(peram_curt[...,:nex,:nex])

        twopt_pp = backend.zeros( (3,8,Lt), dtype=complex )               #sud              ##(ud:0->d,1->u,gm,Nt)

        #! S-quark
        peram_tsrc2tsnk_L_cp  = backend.asarray(peram_tsrc2tsnk_L[...,:nex,:nex])
        peram_curt_S_cp       = backend.asarray(peram_curt_S[...,:nex,:nex])
        for ig in range(8):
            # contrac_nucl_matrix = contract(
            #         "zt,ys,abc,Ttsae,xybf,zrcg,efg->Txr",
            #         g5,g5,
            #         vvv_snk,
            #         peram_curt[ig],
            #         peram_tsrc2tsnk,
            #         peram_tsrc2tsnk,
            #         vvv_src.conj(),
            #     ) 

            contrac_nucl_matrix = contract(
    "zt,   ys,    abc,        tsae,                         Txrbg,            zycf,                   efg->          Txr",
    g5,    g5,  vvv_snk,    peram_tsrc2tsnk_L_cp,    peram_curt_S_cp[ig],   peram_tsrc2tsnk_L_cp, vvv_src.conj(),
                )
            pmt   = backend.asarray(self.get_Polarize_matrix(ig))
            twopt_pp[0,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)
        del peram_curt_S_cp

        #! u-quark
        peram_tsrc2tsnk_S_cp  = backend.asarray(peram_tsrc2tsnk_S[...,:nex,:nex])
        peram_curt_L_cp       = backend.asarray(peram_curt_S[...,:nex,:nex])
        for ig in range(8):
            contrac_nucl_matrix = contract(
    "zt,   ys,    abc,              Ttsae,                    xrbg,                     zycf,                   efg->          Txr",
    g5,    g5,  vvv_snk,    peram_curt_L_cp[ig],   peram_tsrc2tsnk_S_cp,                  peram_tsrc2tsnk_L_cp, vvv_src.conj(),
                )
            pmt   = backend.asarray(self.get_Polarize_matrix(ig))
            twopt_pp[1,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)
        #! d-quark
        for ig in range(8):
            contrac_nucl_matrix = contract(
    "zt,   ys,    abc,              tsae,                    xrbg,                     Tzycf,                   efg->          Txr",
    g5,    g5,  vvv_snk, peram_tsrc2tsnk_L_cp ,   peram_tsrc2tsnk_S_cp,               peram_curt_L_cp[ig] , vvv_src.conj(),
                )
            pmt   = backend.asarray(self.get_Polarize_matrix(ig))
            twopt_pp[2,ig] = sys_t * contract("xa,ar,Trx->T", matrix_pplus,pmt, contrac_nucl_matrix)
        MPI_print("INFO:return 3-point correlator with shape ",twopt_pp.shape,'\n')
        return twopt_pp.get()    ##(ud:0->d,1->u,gm,Nt)


    def LambdaS_c3_Polarize_fullO(self,tsrc,tsep,peram_tsrc2tsnk_S,peram_tsrc2tsnk_L,peram_curt_S,peram_curt_L,nex):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        root=(rank==0)

        tlen = tsep+1
        assert peram_curt_L.shape[1] == tlen
        assert peram_curt_S.shape[1] == tlen

        contrac_nucl_matrix = backend.zeros((tlen,9,4,4),dtype=complex)

        tsnk        = (tsrc + tsep)%self.size[3]
        sys_t = -1 if tsnk<tsrc else 1          ##Counterperiodic boundary conditions

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )                  # positive parity projection

        ## VVV
        vvv_src     = backend.asarray( self.com_get_VVV(global_t=tsrc,src2snk="SRC") )[:nex,:nex,:nex]
        vvv_snk     = backend.asarray( self.com_get_VVV(global_t=tsnk,src2snk="SNK") )[:nex,:nex,:nex]

        c3 = backend.zeros( (3,9,8,tlen), dtype=complex )     #3:sud 9:operator 8:current        ##(ud:0->d,1->u,gm,Nt)


        contrac_nucl_matrix  =  backend.zeros( (9,4,4,tlen), dtype=complex ) 
        calc = LambdaSOperator()
        #! S-quark
        peram_tsrc2tsnk_L_cp  = backend.asarray(peram_tsrc2tsnk_L[...,:nex,:nex])
        peram_curt_S_cp       = backend.asarray(peram_curt_S[...,:nex,:nex])
        for ig in range(8):
            for t in range(tlen):
                contrac_nucl_matrix[...,t] =  calc.c2_uds( 
                    vvv_src,vvv_snk,
                    u_peram=peram_tsrc2tsnk_L_cp,
                    d_peram=peram_tsrc2tsnk_L_cp,
                    s_peram=peram_curt_S_cp[ig,t]
                )
            pmt      = backend.asarray(self.get_Polarize_matrix(ig))
            c3[2,:,ig,:] = sys_t * contract("xa,ar,O rx T-> OT", matrix_pplus,pmt, contrac_nucl_matrix)
        del peram_curt_S_cp

        #! d-quark
        peram_tsrc2tsnk_S_cp  = backend.asarray(peram_tsrc2tsnk_S[...,:nex,:nex])
        peram_curt_L_cp       = backend.asarray(peram_curt_L[...,:nex,:nex])
        for ig in range(8):
            for t in range(tlen):
                contrac_nucl_matrix[...,t] =  calc.c2_uds( 
                    vvv_src,vvv_snk,
                    u_peram=peram_tsrc2tsnk_L_cp,
                    d_peram=peram_curt_L_cp[ig,t],
                    s_peram=peram_tsrc2tsnk_S_cp
                )
            pmt      = backend.asarray(self.get_Polarize_matrix(ig))
            c3[1,:,ig,:] = sys_t * contract("xa,ar,O rx T -> OT", matrix_pplus,pmt, contrac_nucl_matrix)


        #! u-quark
        for ig in range(8):
            for t in range(tlen):
                contrac_nucl_matrix[...,t] =  calc.c2_uds( 
                    vvv_src,vvv_snk,
                    u_peram=peram_curt_L_cp[ig,t],
                    d_peram=peram_tsrc2tsnk_L_cp,
                    s_peram=peram_tsrc2tsnk_S_cp
                )
            pmt      = backend.asarray(self.get_Polarize_matrix(ig))
            c3[0,:,ig,:] = sys_t * contract("xa,ar,O rx T -> OT", matrix_pplus,pmt, contrac_nucl_matrix)

        MPI_print("INFO:return 3-point correlator with shape [quarks,Lambda_O,Cureent,tsep] ",c3.shape,'\n')
        return c3.get()                     

    def LambdaS_c3_Polarize_fullO_OPT(self,tsrc,tsep,peram_tsrc2tsnk_S,peram_tsrc2tsnk_L,peram_curt_S,peram_curt_L,nex):
        backend = include.get_backend()
        comm,mpisize,rank = MPI_init(0)
        root=(rank==0)

        tlen = tsep+1
        assert peram_curt_L.shape[1] == tlen
        assert peram_curt_S.shape[1] == tlen

        contrac_nucl_matrix = backend.zeros((tlen,9,4,4),dtype=complex)

        tsnk  = (tsrc + tsep)%self.size[3]
        sys_t = -1 if tsnk<tsrc else 1          ##Counterperiodic boundary conditions

        matrix_pplus  = backend.asarray( 0.5 * (gamma(0) + gamma(8)) )                  # positive parity projection

        ## VVV
        vvv_src     = backend.asarray( self.com_get_VVV(global_t=tsrc,src2snk="SRC") )[:nex,:nex,:nex]
        vvv_snk     = backend.asarray( self.com_get_VVV(global_t=tsnk,src2snk="SNK") )[:nex,:nex,:nex]

        c3 = backend.zeros( (3,9,8,tlen), dtype=complex )     #3:sud 9:operator 8:current        ##(ud:0->d,1->u,gm,Nt)

        # contrac_nucl_matrix  =  backend.zeros( (9,tlen,4,4), dtype=complex ) 
        calc = LambdaSOperator()
        #! S-quark
        peram_tsrc2tsnk_L_cp  = backend.asarray(peram_tsrc2tsnk_L[...,:nex,:nex])
        peram_curt_S_cp       = backend.asarray(peram_curt_S[...,:nex,:nex])
        for ig in range(8):
            contrac_nucl_matrix =  calc.c3_cur_uds_FullO( 
                    vvv_src,vvv_snk,
                    u_peram=peram_tsrc2tsnk_L_cp,
                    d_peram=peram_tsrc2tsnk_L_cp,
                    s_peram=peram_curt_S_cp[ig],
                    tsep=tsep
                )
            pmt      = backend.asarray(self.get_Polarize_matrix(ig))
            c3[2,:,ig,:] = sys_t * contract("xa,ar,O T rx -> OT", matrix_pplus,pmt, contrac_nucl_matrix)
        del peram_curt_S_cp

        #! d-quark
        peram_tsrc2tsnk_S_cp  = backend.asarray(peram_tsrc2tsnk_S[...,:nex,:nex])
        peram_curt_L_cp       = backend.asarray(peram_curt_L[...,:nex,:nex])
        for ig in range(8):
            contrac_nucl_matrix =  calc.c3_cur_uds_FullO( 
                vvv_src,vvv_snk,
                u_peram=peram_tsrc2tsnk_L_cp,
                d_peram=peram_curt_L_cp[ig],
                s_peram=peram_tsrc2tsnk_S_cp,
                tsep=tsep
            )
            pmt      = backend.asarray(self.get_Polarize_matrix(ig))
            c3[1,:,ig,:] = sys_t * contract("xa,ar, O T rx -> OT", matrix_pplus,pmt, contrac_nucl_matrix)

        #! u-quark
        for ig in range(8):
            contrac_nucl_matrix =  calc.c3_cur_uds_FullO( 
                    vvv_src,vvv_snk,
                    u_peram=peram_curt_L_cp[ig],
                    d_peram=peram_tsrc2tsnk_L_cp,
                    s_peram=peram_tsrc2tsnk_S_cp,
                    tsep=tsep
                )
            pmt      = backend.asarray(self.get_Polarize_matrix(ig))
            c3[0,:,ig,:] = sys_t * contract("xa,ar,O T rx  -> OT", matrix_pplus,pmt, contrac_nucl_matrix)

        MPI_print("INFO:return 3-point correlator with shape [quarks,Lambda_O,Cureent,tsep] ",c3.shape,'\n')
        return c3.get()                     






    










    









    









