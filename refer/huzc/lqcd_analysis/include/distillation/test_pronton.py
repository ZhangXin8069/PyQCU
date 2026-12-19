##!/public/home/xinghy/anaconda3-2023.03/bin/python

import os
import sys
from typing import Any
from typing import List
import numpy as np
import time
from gamma_matrix_cupy_DP import *
from opt_einsum import contract

# import torch

import cupy as cp
import fileinput

import copy

# test_dir = os.path.dirname(os.path.abspath(__file__))
# sys.path.insert(0, os.path.join(test_dir, "/public/home/gengyq/Proton_v/insertion"))


from insertion.backend import set_backend, get_backend

set_backend("cupy")
Lt = 64
Lx = 32
conf_id = 17500
Nev1 = 100
Ne = 100


###############################################################################

from insertion.mom_dict import momDict_mom1
from insertion import (
    Insertion,
    Operator,
    GammaName,
    DerivativeName,
    ProjectionName,
)

ins_P = Insertion(GammaName.B1, DerivativeName.IDEN, ProjectionName.T1, momDict_mom1)
op_P = Operator("proton", [ins_P[1](0, 0, 0)], [1])
print("ins_P", ins_P.rows)

###############################################################################

from insertion.quark_diagram import (
    compute_diagrams_multitime,
    BaryonDiagram,
    Baryon,
    PerambNpy,
    readin_VVV_all_device,
    readin_peram_all_cpu,
)

VVV_dir = (
    f"/public/group/lqcd/eigensystem/beta6.20_mu-0.2770_ms-0.2400_L32x64/{conf_id}/VVV"
)

Px = [0]
Py = [0]
Pz = [0]
Nmom = len(Px)
st = time.time()

VVV = np.zeros([Nmom, Lt, 100, 100, 100], "<c16")
for p in range(Nmom):
    VVV[p] = readin_VVV_all_device(VVV_dir, Nev1, Lt, conf_id, Px[p], Py[p], Pz[p])
print(VVV.shape, VVV.flat[0])
# VVV = np.transpose(VVV, 0, 1)  # Lt,id,Ne,Ne,Ne

ed = time.time()
print("element load done, time used: %.3f s" % (ed - st))

###############################################################################

st = time.time()
# peram_u_dir = f"/public/home/sunp/distillation/work_2023_09_17/beta6.20_mu-0.2770_ms-0.2400_L32x64_mom0/light/{conf_id}.peram.light.npy"
# peramb_all = np.array(np.load(peram_u_dir), dtype="complex")

peram_u_dir = f"/public/group/lqcd/perambulators/beta6.20_mu-0.2770_ms-0.2400_L32x64/light/{conf_id}"
peramb_all_u = readin_peram_all_cpu(peram_u_dir, conf_id, Lt, Nev1)  # t_source,delta_t

Utran_dagger=cp.asnumpy(Utran_dagger)
Utran=cp.asnumpy(Utran)
peramb_all_u = contract("nm,tTmpab,po->tTnoab", Utran_dagger, peramb_all_u, Utran)

# if haven't shift t_sink, can use below:
# for t_src in range(Lt):
#     peramb_all[t_src] = np.roll(peramb_all[t_src], -t_src, 1)

peramb_u = PerambNpy(peramb_all_u, Lt, 100)

ed = time.time()
print("read peram_u done, time used: %.3f s" % (ed - st))

###############################################################################
P_P1 = BaryonDiagram(
    [
        [0, 0],
        [[1, 2, 3], 0],
    ],
    None,
)

P_P2 = BaryonDiagram(
    [
        [0, 0],
        [[1, 2, 3], 0],
    ],
    [1, 3],
)

print("diagram set done")
###############################################################################
# if one want to cauculate per source to all sink, please use t_snk below and delete loop of t_snk
# t_snk = np.arange(Lt)

P_snk = Baryon(VVV, op_P, False)
P_src = Baryon(VVV, op_P, True)
P_src.load(Ne)
P_snk.load(Ne)

backend = get_backend()
twopt = np.zeros((1, Lt), "<c16")
for t_src in range(Lt):
    st1 = time.time()
    # peram_all_light[t_src] = np.roll(peram_all_light[t_src], t_src, 0)
    for t_snk in range(Lt):
        tmp = compute_diagrams_multitime(
            [P_P1],
            [t_snk, t_src],
            [P_snk, P_src],
            [None, peramb_u, peramb_u, peramb_u],
            "pp",
        ) - compute_diagrams_multitime(
            [P_P2],
            [t_snk, t_src],
            [P_snk, P_src],
            [None, peramb_u, peramb_u, peramb_u],
            "pp",
        )

        if t_snk < t_src:
            tmp = -tmp
        twopt[0, (t_snk - t_src) % Lt] += tmp

    ed1 = time.time()
    print(f"time{t_src} caululate done, time used: %.3f s" % (ed1 - st1))
print(twopt)
np.save(f"/public/home/gengyq/laph/Lambda/result/proton_{conf_id}.npy", twopt)
