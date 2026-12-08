"""Lattice constants, SU(3) helpers, and gauge/source generation.

This module is backend-neutral: every tensor is a ``torch`` tensor, and the
four spacetime axes are always last (``...xyzt``).  Ward indices are negative
on purpose, so they stay correct when a tensor carries prefix axes such as
spin, color, or parity:

===========================  ==========================================
``wards["x"] == -4``         first spacetime axis
``wards["t"] == -1``         last spacetime axis
===========================  ==========================================

Generating and validating a gauge field
---------------------------------------

>>> import torch
>>> from pyqcu import lattice
>>> shape = (4, 4, 4, 4)
>>> U = torch.zeros((3, 3, 4, *shape), dtype=torch.complex64)
>>> _ = lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
>>> bool(lattice.check_su3(U, tol=1e-3, verbose=False))
True

The layout is ``[color, color, direction, X, Y, Z, T]``.

Building a source
-----------------

>>> src = lattice.point_source([4, 4, 4, 4], [0, 0, 0, 0],
...                            dtype=torch.complex64)
>>> tuple(src.shape)
(4, 3, 4, 4, 4, 4)

``spin=None``/``color=None`` fill every component; pass an integer to select a
single spin or color.  Random sources live in the test drivers; a point source
is the fixed, reproducible choice for performance measurements because it
excites every eigenmode.

Gamma matrices
--------------

``gamma`` and ``gamma_gamma`` are the 4x4 Dirac matrices in the PyQCU basis;
``gamma_gamma[ward]`` is the commutator used by the Clover term.  They are
complex64 by construction (entries are 0/±1/±i, exactly representable); cast
them to the field dtype before multiplying a complex128 field.
"""

from typing import Optional
import mpi4py.MPI as MPI
# BUGFIX 2026-07-28: removed duplicate `from typing import Optional` import.
import pyqcu.cann as _torch
# Note: torch is imported for det() which doesn't have an NPU equivalent.
import torch
from math import sqrt
# Ward indices use negative indexing by convention: the spatial/temporal dimensions
# are always the last four axes of any tensor in this library (layout "...xyzt").
# Using negative indices (e.g., -4 for x, -3 for y, -2 for z, -1 for t) makes
# indexing robust to arbitrary prefix dimensions (spin, color, parity, etc.).
# For 4-dim tensors, ward -4 == index 0; for higher-dim tensors, the ward
# correctly indexes into the last 4 axes regardless of the prefix shape.
wards = dict()
wards['x'] = 0 - 4       # -4 → last 4th axis (x)
wards['y'] = 1 - 4       # -3 → last 3rd axis (y)
wards['z'] = 2 - 4       # -2 → last 2nd axis (z)
wards['t'] = 3 - 4       # -1 → last axis (t)
wards['t_p'] = 3 - 4     # -1 → last axis (t, parity-split variant)
wards['xy'] = 0 - 6      # gamma_gamma index for xy commutator
wards['xz'] = 1 - 6      # gamma_gamma index for xz commutator
wards['xt'] = 2 - 6      # gamma_gamma index for xt commutator
wards['yz'] = 3 - 6      # gamma_gamma index for yz commutator
wards['yt'] = 4 - 6      # gamma_gamma index for yt commutator
wards['zt'] = 5 - 6      # gamma_gamma index for zt commutator
wards['xyz'] = 0 - 4     # 3D ward index
wards['xyt'] = 1 - 4     # 3D ward index
wards['xzt'] = 2 - 4     # 3D ward index
wards['yzt'] = 3 - 4     # 3D ward index
ward_keys = ['x', 'y', 'z', 't']
ward_p_keys = ['x', 'y', 'z', 't_p']
ward_wards = dict()
ward_wards['xy'] = {'mu': wards['x'], 'nu': wards['y'], 'ward': wards['xy']}
ward_wards['xz'] = {'mu': wards['x'], 'nu': wards['z'], 'ward': wards['xz']}
ward_wards['xt'] = {'mu': wards['x'], 'nu': wards['t'], 'ward': wards['xt']}
ward_wards['yz'] = {'mu': wards['y'], 'nu': wards['z'], 'ward': wards['yz']}
ward_wards['yt'] = {'mu': wards['y'], 'nu': wards['t'], 'ward': wards['yt']}
ward_wards['zt'] = {'mu': wards['z'], 'nu': wards['t'], 'ward': wards['zt']}
ward_ward_keys = ['xy', 'xz', 'xt', 'yz', 'yt', 'zt']


def give_support_multi() -> bool:
    comm = MPI.COMM_WORLD
    return comm.Get_size() > 1


I = _torch.eye(4, dtype=torch.complex64, device=torch.device('cpu'))
minus_I = -1 * I
gamma = torch.zeros(4, 4, 4, dtype=torch.complex64,
                    device=torch.device('cpu'))
# gamma_0 (x-direction)
gamma[wards['x']] = torch.tensor([
    [0, 0, 0, 1j],
    [0, 0, 1j, 0],
    [0, -1j, 0, 0],
    [-1j, 0, 0, 0]
])
# gamma_1 (y-direction)
gamma[wards['y']] = torch.tensor([
    [0, 0, 0, -1],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [-1, 0, 0, 0]
])
# gamma_2 (z-direction)
gamma[wards['z']] = torch.tensor([
    [0, 0, 1j, 0],
    [0, 0, 0, -1j],
    [-1j, 0, 0, 0],
    [0, 1j, 0, 0]
])
# gamma_3 (t-direction)
gamma[wards['t']] = torch.tensor([
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [1, 0, 0, 0],
    [0, 1, 0, 0]
])
gamma_5 = torch.matmul(gamma[wards['x']], torch.matmul(
    gamma[wards['y']], torch.matmul(gamma[wards['z']], gamma[wards['t']])))
gamma_gamma = torch.zeros(
    6, 4, 4, dtype=torch.complex64,  device=torch.device('cpu'))
# gamma_gamma0 xy-direction)
gamma_gamma[wards['xy']] = torch.einsum(
    'ab,bc->ac', gamma[wards['x']], gamma[wards['y']])
# gamma_gamma1 xz-direction)
gamma_gamma[wards['xz']] = torch.einsum(
    'ab,bc->ac', gamma[wards['x']], gamma[wards['z']])
# gamma_gamma2 xt-direction)
gamma_gamma[wards['xt']] = torch.einsum(
    'ab,bc->ac', gamma[wards['x']], gamma[wards['t']])
# gamma_gamma3 yz-direction)
gamma_gamma[wards['yz']] = torch.einsum(
    'ab,bc->ac', gamma[wards['y']], gamma[wards['z']])
# gamma_gamma4 yt-direction)
gamma_gamma[wards['yt']] = torch.einsum(
    'ab,bc->ac', gamma[wards['y']], gamma[wards['t']])
# gamma_gamma5 zt-direction)
gamma_gamma[wards['zt']] = torch.einsum(
    'ab,bc->ac', gamma[wards['z']], gamma[wards['t']])
gell_mann = torch.zeros(8, 3, 3, dtype=torch.complex64,
                        device=torch.device('cpu'))
gell_mann[0] = torch.tensor([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
# Will multiply by 1j later
gell_mann[1] = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
gell_mann[2] = torch.tensor([[1, 0, 0], [0, -1, 0], [0, 0, 0]])
gell_mann[3] = torch.tensor([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
# Will multiply by 1j later
gell_mann[4] = torch.tensor([[0, 0, -1], [0, 0, 0], [1, 0, 0]])
gell_mann[5] = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
# Will multiply by 1j later
gell_mann[6] = torch.tensor([[0, 0, 0], [0, 0, -1], [0, 1, 0]])
gell_mann[7] = torch.tensor(
    [[1/sqrt(3), 0, 0], [0, 1/sqrt(3), 0], [0, 0, -2/sqrt(3)]])
# Apply imaginary factors where needed
gell_mann[1] = gell_mann[1] * 1j
gell_mann[4] = gell_mann[4] * 1j
gell_mann[6] = gell_mann[6] * 1j


def check_su3(U: torch.Tensor, tol: float = 1e-3, verbose: bool = True) -> bool:
    U_mat = U.permute(*range(2, U.ndim), 0,
                      1).reshape(-1, 3, 3)  # N x 3 x 3
    N = U_mat.shape[0]
    # Precompute the identity matrix for unitary check
    eye = _torch.eye(3, dtype=U_mat.dtype,
                     device=U_mat.device).expand(N, -1, -1)
    # 1 Unitarity check: Uᴴ U ≈ I
    UH_U = _torch.matmul(U_mat.conj().transpose(-1, -2), U_mat)
    # BUGFIX 2026-07-28 R2: add atol=tol to all allclose calls.
    # The default atol=1e-8 is too tight for float32/complex64 precision:
    # off-diagonal elements of U^H@U have numerical errors ~6e-8 to 8e-8
    # which exceeds the default atol, causing always-False unitary checks.
    unitary_ok = _torch.allclose(UH_U, eye, rtol=tol, atol=tol)
    # 2 Determinant check: det(U) ≈ 1
    det_U = torch.linalg.det(U_mat)
    det_ok = _torch.allclose(det_U, torch.ones_like(det_U), rtol=tol, atol=tol)
    # 3 Minor identities check
    # Flatten matrices to shape (N, 9) for easy indexing
    Uf = U_mat.reshape(N, 9)
    c6 = (Uf[:, 1] * Uf[:, 5] - Uf[:, 2] * Uf[:, 4]).conj()
    c7 = (Uf[:, 2] * Uf[:, 3] - Uf[:, 0] * Uf[:, 5]).conj()
    c8 = (Uf[:, 0] * Uf[:, 4] - Uf[:, 1] * Uf[:, 3]).conj()
    minors_ok = (_torch.allclose(Uf[:, 6], c6, rtol=tol, atol=tol) and
                 _torch.allclose(Uf[:, 7], c7, rtol=tol, atol=tol) and
                 _torch.allclose(Uf[:, 8], c8, rtol=tol, atol=tol))
    # --- Optional verbose output ---
    if verbose:
        print(
            f"PYQCU::TESTING::LATTICE:\n [check_su3] Total matrices checked: {N}")
        print(f"PYQCU::TESTING::LATTICE:\n Unitary check   : {unitary_ok}")
        print(f"PYQCU::TESTING::LATTICE:\n Determinant=1   : {det_ok}")
        print(f"PYQCU::TESTING::LATTICE:\n Minor identities: {minors_ok}")
        try:
            if not unitary_ok:
                max_err = (UH_U - eye).abs().max().item()
                print(
                    f"PYQCU::TESTING::LATTICE:\n Max unitary deviation: {max_err:e}")
            if not det_ok:
                max_det_err = (det_U - 1).abs().max().item()
                print(
                    f"PYQCU::TESTING::LATTICE:\n Max det deviation: {max_det_err:e}")
        except Exception as e:
            print(f"Error:{e}")
    return unitary_ok and det_ok and minors_ok


def generate_gauge_field(U: torch.Tensor, sigma: float = 0.1, seed: Optional[int] = None, verbose: bool = False) -> torch.Tensor:
    if verbose:
        print(
            f"PYQCU::TESTING::LATTICE:\n Generating gauge field with sigma={sigma}")
    # Random seed
    generator = None
    if seed is not None:
        if verbose:
            print(f"PYQCU::TESTING::LATTICE:\n Setting random seed: {seed}")
        torch.manual_seed(seed)
        if U.device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
        # Draw from a dedicated generator as well.  The global CPU generator
        # is *not* reproducible across ``pyquda.init`` on the DTK stack: the
        # same seed produced maxabs 0.76 different SU(3) fields before vs after
        # init (measured 2026-12-04).  A private generator seeded identically
        # reproduces the standard stream bit for bit pre-init, so existing
        # seeds keep their historical fields while post-init callers (QUDA
        # perambulator/bench) now see the QCU backend's gauge.
        generator = torch.Generator(device=U.device).manual_seed(int(seed))
    # Random Gaussian coefficients: shape [4, Lx, Ly, Lz, Lt, 8]
    a = torch.normal(
        0.0, 1.0,
        size=(4, U.shape[-4], U.shape[-3], U.shape[-2], U.shape[-1], 8),
        dtype=_torch.real_dtype(U.dtype),
        device=U.device,
        generator=generator,
    )
    if verbose:
        print(
            f"PYQCU::TESTING::LATTICE:\n Coefficient tensor shape: {a.shape}")
        print(f"PYQCU::TESTING::LATTICE:\n Coefficient dtype: {a.dtype}")
    # Expand gell_mann basis for broadcasting
    # gell_mann: (8, 3, 3) -> (1, 1, 1, 1, 1, 8, 3, 3)
    gell_mann_expanded = gell_mann.view(
        1, 1, 1, 1, 1, 8, 3, 3).to(U.dtype).to(U.device)
    # Compute all Hermitian matrices H in one go: shape [4, Lx, Ly, Lz, Lt, 3, 3]
    H = _torch.einsum('...i,...ijk->...jk',
                      a.to(U.dtype), gell_mann_expanded)
    # Apply exponential map: shape stays [4, Lx, Ly, Lz, Lt, 3, 3]
    U_all = torch.matrix_exp(1j * sigma * H)
    # Rearrange to [3, 3, 4, Lx, Ly, Lz, Lt]
    U[:] = U_all.permute(5, 6, 0, 1, 2, 3, 4).contiguous()
    if verbose:
        print("PYQCU::TESTING::LATTICE:\n Gauge field generation complete")
        print(
            f"PYQCU::TESTING::LATTICE:\n Gauge field norm: {_torch.norm(U).item()}")
    return U
from ._source import point_source as point_source
from ._source import wall_source as wall_source
from ._source import volume_source as volume_source
from ._source import z2_source as z2_source
from ._source import momentum_source as momentum_source
from ._source import fermion_source as fermion_source
