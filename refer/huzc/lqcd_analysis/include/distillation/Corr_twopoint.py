#

import numpy as np
import torch
import os
import fileinput
from gamma_matrix_DR_torch import *
from input_output_4_torch import *
from opt_einsum import contract
import time

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

infile = fileinput.input()
for line in infile:
    tmp = line.split()
    if tmp[0] == "Nt":
        Nt = int(tmp[1])
    if tmp[0] == "Nx":
        Nx = int(tmp[1])
    if tmp[0] == "conf_id":
        conf_id = tmp[1]
    if tmp[0] == "Nev1":  # number of eigenvectors used in contraction
        Nev1 = int(tmp[1])
    if tmp[0] == "Px":
        Px = int(tmp[1])
    if tmp[0] == "Py":
        Py = int(tmp[1])
    if tmp[0] == "Pz":
        Pz = int(tmp[1])
    if tmp[0] == "peram_u_dir":
        peram_u_dir = tmp[1]
    if tmp[0] == "VVV_dir":
        VVV_dir = tmp[1]
    if tmp[0] == "corr_nucl_dir":
        corr_nucl_dir = tmp[1]
# peram_size=Nt*4*Nev*Nev*2

st00 = time.time()

matrix_pplus = 0.5 * (gamma(0) + gamma(4))  # positive parity projection
matrix_pplus = matrix_pplus.cpu().numpy()
matrix_pminus = 0.5 * (gamma(0) - gamma(4))  # negative parity projection
matrix_pminus = matrix_pminus.cpu().numpy()

corr_nucl_pp = np.zeros((1, Nt), dtype=complex)
corr_nucl_pm = np.zeros((1, Nt), dtype=complex)

contrac_nucl_matrix = torch.zeros((Nt, Nt, 4, 4), device=device, dtype=torch.cdouble)

st = time.time()
VVV_sink = readin_VVV_all_device(VVV_dir, Nev1, Nt, conf_id, Px, Py, Pz)
ed = time.time()
print("read VVV_sink done, time used: %.3f s" % (ed - st))

# st = time.time()
# peram_cpu_all_light = readin_peram_all_cpu(peram_u_dir, conf_id, Nt, Nev1)
# ed = time.time()
# print("read peram_u done, time used: %.3f s" % (ed - st))

st = time.time()
peram_cpu_all = np.load(peram_u_dir)
peram_cpu_all = np.array(peram_cpu_all, dtype="complex")
peram_cpu_all_light = torch.from_numpy(peram_cpu_all)
print(peram_cpu_all_light.shape)
ed = time.time()
print("read peram_u done, time used: %.3f s" % (ed - st))

# ------------------------------------------------------------------------------------------------
st = time.time()
for t_source in range(0, Nt):
    st0 = time.time()

    # peram_u=readin_peram_v2(peram_u_dir, conf_id, Nt, Nev, Nev1, t_source)
    peram_u = peram_cpu_all_light[t_source].cuda()
    print(peram_u.shape)

    CG5peram_uCG5 = contract("gh,thkbe,jk->tgjbe", gamma(7), peram_u, gamma(7))
    VVV_source = torch.conj(VVV_sink[t_source])

    for deltat in range(0, Nt):
        contrac_nucl_matrix[deltat, t_source] = contract(
            "abc,gjad,gjbe,ilcf,def->il",
            VVV_sink[(deltat + t_source) % Nt],
            peram_u[deltat],
            CG5peram_uCG5[deltat],
            peram_u[deltat],
            VVV_source,
        ) - contract(
            "abc,glaf,gjbe,ijcd,def->il",
            VVV_sink[(deltat + t_source) % Nt],
            peram_u[deltat],
            CG5peram_uCG5[deltat],
            peram_u[deltat],
            VVV_source,
        )

    del peram_u

    torch.cuda.synchronize()
    ed0 = time.time()
    print(
        "****************all complete for t_source %d, time used: %.3f s****************"
        % (t_source, ed0 - st0)
    )

contrac_nucl_matrix = contrac_nucl_matrix.cpu().numpy()
ed = time.time()
print("All calculation on GPU done, time used: %.3f s" % (ed - st))

# ------------------------------------------------------------------------------------------------
st0 = time.time()
contrac_nucl_pp = contract("li,yxil->yx", matrix_pplus,  contrac_nucl_matrix)
contrac_nucl_pm = contract("li,yxil->yx", matrix_pminus, contrac_nucl_matrix)


for deltat in range(0, Nt):
    for t_source in range(0, Nt):
        if deltat > Nt - t_source - 1:
            contrac_nucl_pp[deltat, t_source] = -1.0 * contrac_nucl_pp[deltat, t_source]

        if deltat < Nt - t_source - 1:
            contrac_nucl_pm[deltat, t_source] = -1.0 * contrac_nucl_pm[deltat, t_source]

        # print(deltat, t_source, contrac_nucl_pp[deltat, t_source])

        corr_nucl_pp[0, deltat] = (
            corr_nucl_pp[0, deltat] + contrac_nucl_pp[deltat, t_source]
        )
        corr_nucl_pm[0, deltat] = (
            corr_nucl_pm[0, deltat] + contrac_nucl_pm[deltat, t_source]
        )

ed0 = time.time()
print(
    "****************final calculation on CPU done, time used: %.3f s****************"
    % (ed0 - st0)
)

# ------------------------------------------------------------------------------------------------

ed00 = time.time()
print("All io and calculation done, time used: %.3f s" % (ed00 - st00))


write_data_ascii(
    corr_nucl_pp,
    Nt,
    Nx,
    "%s/corr_Nucleon_pp_Px%sPy%sPz%s.conf%s.dat" % (corr_nucl_dir, Px, Py, Pz, conf_id),
)
write_data_ascii(
    corr_nucl_pm,
    Nt,
    Nx,
    "%s/corr_Nucleon_pm_Px%sPy%sPz%s.conf%s.dat" % (corr_nucl_dir, Px, Py, Pz, conf_id),
)
