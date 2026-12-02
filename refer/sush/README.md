from pyquda_utils import io
self.gauge_field_smear = io.readQIOGauge(f"{file_path}{key}.lime")
self.gauge_field_smear.stoutSmear(nstep, rho, dir_ignore)
stout_smear(1, 0.125, 4)


/public/home/sush/EasyDistillation/work/new/perambulator.beta6.41_mu-0.2334_ms-0.2030_L64x128.async.py


v = core.MultiLatticeFermion(self.latt_info, Ns)


/public/group/lqcd/sush/eigenvectors/beta6.41_mu-0.2334_ms-0.2030_L64x128
/public/group/lqcd/sush/perambulators/beta6.41_mu-0.2334_ms-0.2030_L64x128
/public/group/lqcd/configurations/CLOVER/beta6.41_mu-0.2334_ms-0.2030_L64x128
/public/group/lqcd/sush


perambulator = PerambulatorGenerator(
latt_size=latt_size,
gauge_field=gauge_field,
eigenvector=eigenvector,
mass=-0.2825,
tol=1e-8,
maxiter=5000,
xi_0=1.0,
nu=1.0
clover_coeff_t=1.160587196,
clover_coeff_r=1.160587196,
t_boundary=-1, # for this test lattice, use t_boundary=-1
multigrid=[[6, 6, 6, 3], [2, 2, 2, 2], [4,4,4,4]],
contract_prec="<c16",
#MRHS = True
)
