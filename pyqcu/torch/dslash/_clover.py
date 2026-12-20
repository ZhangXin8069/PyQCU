"""Clover-term construction, inversion, and application.

``make_clover`` returns ``T`` without the identity; the coefficient is
``-0.125 * kappa/u_0 * csw`` times the anti-Hermitian plaquette combination.
``add_I``/``cut_I`` add or remove the identity and ``inverse`` inverts the
12x12 on-site matrices in one batched call.  ``kappa``/``u_0`` are read with
``float``: pass a Python float or a ``float64`` tensor for a complex128 field,
because a default ``torch.Tensor([...])`` is float32 and rounds the coefficient
by about ``2**-27``.
"""
# BACKEND-DIVERGENCE (CUDA-qcu / KUPL-qcu, 2026-12-18):
# 1) Coefficient: Torch `_clover_factor = -0.125 * (kappa/u_0) * csw` matches CUDA
#    `clover *= -kappa*csw*0.125; diagonal += 1` and KUPL
#    `coefficient = -0.125*kappa*csw` exactly (shared anti-Hermitian F convention);
#    csw=0 must give an exactly zero Clover term.
#    Note the precision of kappa/u_0 (see the module header and
#    _wilson._kappa_over_u0): legacy drivers passed kappa as the default float32
#    tensor, biasing c128 Clover by 2^-27. This is the measured primary cause of
#    "torch and native numerics do not match" (G23). Before cross-checking,
#    confirm the input is a Python float or float64 scalar.
# 2) Inversion: Torch inverts 12x12 matrices directly with batched
#    `torch.linalg.inv` (batched on GPU, CPU/CANN fallback); KUPL exploits the
#    even/odd 6x6 block diagonal in this gamma basis and runs two 6x6
#    Gauss-Jordan eliminations with partial pivoting (throws on singular input);
#    CUDA runs in-place 12x12 [A|I] Gauss-Jordan without pivoting and probes at
#    runtime whether the off-blocks are zero to select a 6x6 fast path. The
#    mathematical inverse is identical, but c64 rounding or near-singular points
#    may differ by ~1e-7; when cross-checking true residuals, recompute with c128
#    or the final-precision operator instead of comparing only intermediate
#    inverse tensors.
# 3) Halo: Torch `support_parallel=True` exchanges face and 2D corner gauge data
#    on the Python side with blocking Sendrecv (4 face products and 4 diagonal
#    corners); CUDA reads face/corner data directly from device halo buffers
#    (clover_dslash_comm.cu); KUPL uses host OpenMP with a `gauge_halo_` cache.
#    Same mathematics, different communication/summation order.
# See docs/kupl_vs_cuda_algorithms_20261114.md §4 and docs/stout_smear.md §8.
from __future__ import annotations

import torch
import numpy as np
import math
import mpi4py.MPI as MPI
from pyqcu import lattice, tools
from typing import Optional
import pyqcu.cann as _torch


def make_clover(U: torch.Tensor,
                kappa: Optional[torch.Tensor] = torch.Tensor([0.1]),
                u_0: Optional[torch.Tensor] = torch.Tensor([1.0]),
                support_parallel: bool = False, verbose: bool = False,
                csw: float = 1.0) -> torch.Tensor:
    r"""
    Give the Clover term:
    $$
    \frac{a^2 c_{sw}\kappa}{u_0^4}
    \sum_{\mu<\nu}\sigma_{\mu \nu}F_{\mu \nu}\delta_{x,y}
    $$

    ``csw`` follows the PyQUDA/QUDA convention and is independent of
    ``kappa = 1 / (2 * mass + 8)``.  The historical default ``csw=1`` keeps
    existing callers bit-compatible.

    ``kappa`` and ``u_0`` are read with :func:`float`, so pass a Python float
    or a ``float64`` tensor for complex128 fields.  The default float32 tensor
    scalar rounds the coefficient to ~2^-27 relative — the measured cause of
    the c128 torch-vs-native Clover difference (G23 in the task book).
    """
    if verbose:
        print("PYQCU::DSLASH::CLOVER:\n Applying Dirac operator...")
        print(f"PYQCU::DSLASH::CLOVER:\n Gauge field shape: {U.shape}")
    if support_parallel:
        grid_size = tools.give_grid_size()
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        rank_plus_list = [tools.give_rank_plus(
            ward=ward) for ward in range(4)]
        rank_minus_list = [tools.give_rank_minus(
            ward=ward) for ward in range(4)]
        U_head_list = [torch.zeros([]), torch.zeros(
            []), torch.zeros([]), torch.zeros([])]  # xyzt
        U_tail_list = [torch.zeros([]), torch.zeros(
            []), torch.zeros([]), torch.zeros([])]  # xyzt
        for ward in range(4):
            if grid_size[ward] != 1:
                U_tail4send = U[tools.slice_dim(
                                dims_num=7, ward=ward, point=-1)].cpu().contiguous().numpy()
                U_head4recv = np.zeros_like(U_tail4send)
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                comm.Sendrecv(sendbuf=U_tail4send, dest=rank_plus_list[ward], sendtag=rank,
                              recvbuf=U_head4recv, source=rank_minus_list[ward], recvtag=rank_minus_list[ward])
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                U_head_list[ward] = torch.from_numpy(U_head4recv).to(
                    device=U.device)
                U_head4send = U[tools.slice_dim(
                                dims_num=7, ward=ward, point=0)].cpu().contiguous().numpy()
                U_tail4recv = np.zeros_like(U_head4send)
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                comm.Sendrecv(sendbuf=U_head4send, dest=rank_minus_list[ward], sendtag=rank_minus_list[ward],
                              recvbuf=U_tail4recv, source=rank_plus_list[ward], recvtag=rank)
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                U_tail_list[ward] = torch.from_numpy(U_tail4recv).to(
                    device=U.device)
        U_head_tail_list = [[torch.zeros([]), torch.zeros(
            []), torch.zeros([]), torch.zeros([])], [torch.zeros([]), torch.zeros(
                []), torch.zeros([]), torch.zeros([])], [torch.zeros([]), torch.zeros(
                    []), torch.zeros([]), torch.zeros([])], [torch.zeros([]), torch.zeros(
                        []), torch.zeros([]), torch.zeros([])]]
        U_head_head_list = [[torch.zeros([]), torch.zeros(
            []), torch.zeros([]), torch.zeros([])], [torch.zeros([]), torch.zeros(
                []), torch.zeros([]), torch.zeros([])], [torch.zeros([]), torch.zeros(
                    []), torch.zeros([]), torch.zeros([])], [torch.zeros([]), torch.zeros(
                        []), torch.zeros([]), torch.zeros([])]]
        U_tail_tail_list = [[torch.zeros([]), torch.zeros(
            []), torch.zeros([]), torch.zeros([])], [torch.zeros([]), torch.zeros(
                []), torch.zeros([]), torch.zeros([])], [torch.zeros([]), torch.zeros(
                    []), torch.zeros([]), torch.zeros([])], [torch.zeros([]), torch.zeros(
                        []), torch.zeros([]), torch.zeros([])]]
        #  NEVER NEVER USE THE SHIT LIKE THAT "[[torch.zeros([]), torch.zeros([]), torch.zeros([]), torch.zeros([])]]*4"
        for mu in range(4):
            for nu in range(4):
                if mu != nu and grid_size[mu] != 1 and grid_size[nu] != 1:
                    U_tail_head4send = U[tools.slice_dim_dim(
                        dims_num=7, ward_a=mu, point_a=-1, ward_b=nu, point_b=0)].cpu().contiguous().numpy()
                    U_head_tail4recv = np.zeros_like(U_tail_head4send)
                    # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                    comm.Sendrecv(sendbuf=U_tail_head4send, dest=tools.give_rank_plus_minus(ward_a=mu, ward_b=nu, rank=rank), sendtag=rank,
                                  recvbuf=U_head_tail4recv, source=tools.give_rank_minus_plus(ward_a=mu, ward_b=nu, rank=rank), recvtag=tools.give_rank_minus_plus(ward_a=mu, ward_b=nu, rank=rank))
                    # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                    U_head_tail_list[mu][nu] = torch.from_numpy(U_head_tail4recv).to(
                        device=U.device)
                    U_tail_tail4send = U[tools.slice_dim_dim(
                        dims_num=7, ward_a=mu, point_a=-1, ward_b=nu, point_b=-1)].cpu().contiguous().numpy()
                    U_head_head4recv = np.zeros_like(U_tail_tail4send)
                    # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                    comm.Sendrecv(sendbuf=U_tail_tail4send, dest=tools.give_rank_plus_plus(ward_a=mu, ward_b=nu, rank=rank), sendtag=rank,
                                  recvbuf=U_head_head4recv, source=tools.give_rank_minus_minus(ward_a=mu, ward_b=nu, rank=rank), recvtag=tools.give_rank_minus_minus(ward_a=mu, ward_b=nu, rank=rank))
                    # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                    U_head_head_list[mu][nu] = torch.from_numpy(U_head_head4recv).to(
                        device=U.device)
                    U_head_head4send = U[tools.slice_dim_dim(
                        dims_num=7, ward_a=mu, point_a=0, ward_b=nu, point_b=0)].cpu().contiguous().numpy()
                    U_tail_tail4recv = np.zeros_like(U_head_head4send)
                    # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                    comm.Sendrecv(sendbuf=U_head_head4send, dest=tools.give_rank_minus_minus(ward_a=mu, ward_b=nu, rank=rank), sendtag=tools.give_rank_minus_minus(ward_a=mu, ward_b=nu, rank=rank),
                                  recvbuf=U_tail_tail4recv, source=tools.give_rank_plus_plus(ward_a=mu, ward_b=nu, rank=rank), recvtag=rank)
                    # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                    U_tail_tail_list[mu][nu] = torch.from_numpy(U_tail_tail4recv).to(
                        device=U.device)
    # Compute adjoint gauge field (dagger conjugate)
    U_dag = U.permute(1, 0, 2, 3, 4, 5, 6).conj()
    # Initialize clover term tensor
    clover = torch.zeros(
        (4, 3, 4, 3, U.shape[-4], U.shape[-3], U.shape[-2], U.shape[-1]), dtype=U.dtype, device=U.device)
    # Define directions with corresponding axes and gamma_gamma matrices
    ward_ward_keys = ['xy', 'xz', 'xt', 'yz', 'yt', 'zt']
    # Precompute sigma matrices on target device/dtype
    _device = U.device
    _dtype = U.dtype
    _sigma = {wk: lattice.gamma_gamma[lattice.ward_wards[wk]['ward']].to(_device).type(_dtype)
              for wk in ward_ward_keys}
    # The Python reference and C++ backend both use -kappa*csw/8 after their
    # shared anti-Hermitian F convention.  Keep csw explicit so csw=0 is not
    # mistaken for an omitted parameter.
    if kappa is None or u_0 is None:
        raise ValueError("kappa and u_0 are required for a Clover term")
    if float(u_0) == 0.0:
        raise ValueError("u_0 must be nonzero")
    if not math.isfinite(float(csw)):
        raise ValueError("csw must be finite")
    # BACKEND-DIVERGENCE (CLOVER COEFF): anti-Hermitian convention shared with
    # CUDA `-kappa*csw/8` and KUPL `-0.125*kappa*csw`; read with float() so a
    # float32 scalar cannot bias c128 coefficients by 2^-27 (G23). Changing this
    # breaks three-backend Clover cross-checks.
    _coeff = (float(kappa) / float(u_0)) * float(csw)
    _clover_factor = -0.125 * _coeff
    # Give clover term for each direction
    for ward_ward_key in ward_ward_keys:
        r'''
        \begin{align*}
        F_{\mu \nu} = \frac{1}{a^2*8*i}\gamma_{\mu}\gamma_{\nu}[\\
        & u(x,\mu)u(x+\mu,\nu)u^{\dag}(x+\nu,\mu)u^{\dag}(x,\nu)\\
        &+ u(x,\nu)u^{\dag}(x-\mu+\nu,\mu)u^{\dag}(x-\mu,\nu)u(x-\mu,\mu)\\
        &+ u^{\dag}(x-\mu,\mu)u^{\dag}(x-\mu-\nu,\nu)u(x-\mu-\nu,\mu)u(x-\nu,\nu)\\
        &+ u^{\dag}(x-\nu,\nu)u(x-\nu,\mu)u(x-\nu+\mu,\nu)u^{\dag}(x,\mu)-BEFORE^{\dag}]
        \end{align*}
        '''
        ward_ward = lattice.ward_wards[ward_ward_key]
        F = torch.zeros((3, 3, U.shape[-4], U.shape[-3], U.shape[-2],
                        U.shape[-1]), dtype=U.dtype, device=U.device)
        mu = ward_ward['mu']
        nu = ward_ward['nu']
        # $$ \sigma_{\mu,\nu} &= -i/2*(\gamma_{\mu}\gamma_{\nu} - \gamma_{\nu}\gamma_{\mu}) &= -i/2*2\gamma_{\mu}\gamma_{\nu}\\ $$
        sigma = _sigma[ward_ward_key]
        if verbose:
            print(
                f"PYQCU::DSLASH::CLOVER:\n Processing {ward_ward_key}-direction (mu={mu},nu={nu})...")
        # Extract gauge field for current direction
        U_mu = U[..., mu, :, :, :, :]  # [c1, c2, t, z, y, x]
        U_nu = U[..., nu, :, :, :, :]  # [c1, c2, t, z, y, x]
        U_dag_mu = U_dag[..., mu, :, :, :, :]  # [c1, c2, t, z, y, x]
        U_dag_nu = U_dag[..., nu, :, :, :, :]  # [c1, c2, t, z, y, x]
        if support_parallel:
            roll_u0 = _torch.roll(U_nu, shifts=-1, dims=mu)
            if grid_size[mu] != 1:
                roll_u0[tools.slice_dim(
                    dims_num=6, ward=mu, point=-1)] = U_tail_list[mu][:, :, nu, :, :, :]
            roll_u1 = _torch.roll(U_dag_mu, shifts=-1, dims=nu)
            if grid_size[nu] != 1:
                roll_u1[tools.slice_dim(
                    dims_num=6, ward=nu, point=-1)] = U_tail_list[nu][:, :, mu, :, :, :].permute(1, 0, 2, 3, 4).conj()
            roll_u2 = _torch.roll(_torch.roll(
                U_dag_mu, shifts=1, dims=mu), shifts=-1, dims=nu)
            if grid_size[mu] != 1:
                roll_u2[tools.slice_dim(dims_num=6, ward=mu, point=0)] = _torch.roll(
                    U_head_list[mu][:, :, mu, :, :, :].permute(1, 0, 2, 3, 4).conj(), -1, nu+(nu < mu))
            if grid_size[nu] != 1:
                roll_u2[tools.slice_dim(dims_num=6, ward=nu, point=-1)] = _torch.roll(
                    U_tail_list[nu][:, :, mu, :, :, :].permute(1, 0, 2, 3, 4).conj(), +1, mu+(mu < nu))
            if grid_size[mu] != 1 and grid_size[nu] != 1:
                roll_u2[tools.slice_dim_dim(
                        dims_num=6, ward_a=mu, ward_b=nu, point_a=0, point_b=-1)] = U_head_tail_list[mu][nu][:, :, mu, :, :].permute(1, 0, 2, 3).conj()
            roll_u3 = _torch.roll(U_dag_nu, shifts=1, dims=mu)
            if grid_size[mu] != 1:
                roll_u3[tools.slice_dim(
                    dims_num=6, ward=mu, point=0)] = U_head_list[mu][:, :, nu, :, :, :].permute(1, 0, 2, 3, 4).conj()
            roll_u4 = _torch.roll(U_mu, shifts=1, dims=mu)
            if grid_size[mu] != 1:
                roll_u4[tools.slice_dim(
                    dims_num=6, ward=mu, point=0)] = U_head_list[mu][:, :, mu, :, :, :]
            roll_u5 = _torch.roll(U_dag_mu, shifts=1, dims=mu)
            if grid_size[mu] != 1:
                roll_u5[tools.slice_dim(
                    dims_num=6, ward=mu, point=0)] = U_head_list[mu][:, :, mu, :, :, :].permute(1, 0, 2, 3, 4).conj()
            roll_u6 = _torch.roll(_torch.roll(
                U_dag_nu, shifts=1, dims=mu), shifts=1, dims=nu)
            if grid_size[mu] != 1:
                roll_u6[tools.slice_dim(dims_num=6, ward=mu, point=0)] = _torch.roll(
                    U_head_list[mu][:, :, nu, :, :, :].permute(1, 0, 2, 3, 4).conj(), +1, nu+(nu < mu))
            if grid_size[nu] != 1:
                roll_u6[tools.slice_dim(dims_num=6, ward=nu, point=0)] = _torch.roll(
                    U_head_list[nu][:, :, nu, :, :, :].permute(1, 0, 2, 3, 4).conj(), +1, mu+(mu < nu))
            if grid_size[mu] != 1 and grid_size[nu] != 1:
                roll_u6[tools.slice_dim_dim(
                        dims_num=6, ward_a=mu, ward_b=nu, point_a=0, point_b=0)] = U_head_head_list[mu][nu][:, :, nu, :, :].permute(1, 0, 2, 3).conj()
            roll_u7 = _torch.roll(_torch.roll(
                U_mu, shifts=1, dims=mu), shifts=1, dims=nu)
            if grid_size[mu] != 1:
                roll_u7[tools.slice_dim(dims_num=6, ward=mu, point=0)] = _torch.roll(
                    U_head_list[mu][:, :, mu, :, :, :], +1, nu+(nu < mu))
            if grid_size[nu] != 1:
                roll_u7[tools.slice_dim(dims_num=6, ward=nu, point=0)] = _torch.roll(
                    U_head_list[nu][:, :, mu, :, :, :], +1, mu+(mu < nu))
            if grid_size[mu] != 1 and grid_size[nu] != 1:
                roll_u7[tools.slice_dim_dim(
                        dims_num=6, ward_a=mu, ward_b=nu, point_a=0, point_b=0)] = U_head_head_list[mu][nu][:, :, mu, :, :]
            roll_u8 = _torch.roll(U_nu, shifts=1, dims=nu)
            if grid_size[nu] != 1:
                roll_u8[tools.slice_dim(
                    dims_num=6, ward=nu, point=0)] = U_head_list[nu][:, :, nu, :, :, :]
            roll_u9 = _torch.roll(U_dag_nu, shifts=1, dims=nu)
            if grid_size[nu] != 1:
                roll_u9[tools.slice_dim(
                    dims_num=6, ward=nu, point=0)] = U_head_list[nu][:, :, nu, :, :, :].permute(1, 0, 2, 3, 4).conj()
            roll_u10 = _torch.roll(U_mu, shifts=1, dims=nu)
            if grid_size[nu] != 1:
                roll_u10[tools.slice_dim(
                    dims_num=6, ward=nu, point=0)] = U_head_list[nu][:, :, mu, :, :, :]
            roll_u11 = _torch.roll(_torch.roll(
                U_nu, shifts=-1, dims=mu), shifts=1, dims=nu)
            if grid_size[mu] != 1:
                roll_u11[tools.slice_dim(dims_num=6, ward=mu, point=-1)] = _torch.roll(
                    U_tail_list[mu][:, :, nu, :, :, :], +1, nu+(nu < mu))
            if grid_size[nu] != 1:
                roll_u11[tools.slice_dim(dims_num=6, ward=nu, point=0)] = _torch.roll(
                    U_head_list[nu][:, :, nu, :, :, :], -1, mu+(mu < nu))
            if grid_size[mu] != 1 and grid_size[nu] != 1:
                roll_u11[tools.slice_dim_dim(
                    dims_num=6, ward_a=mu, ward_b=nu, point_a=-1, point_b=0)] = U_head_tail_list[nu][mu][:, :, nu, :, :]
            temp1 = _torch.einsum('abxyzt,bcxyzt->acxyzt', U_mu, roll_u0)
            temp2 = _torch.einsum('abxyzt,bcxyzt->acxyzt', temp1, roll_u1)
            F += _torch.einsum('abxyzt,bcxyzt->acxyzt', temp2, U_dag_nu)
            temp1 = _torch.einsum('abxyzt,bcxyzt->acxyzt', U_nu, roll_u2)
            temp2 = _torch.einsum('abxyzt,bcxyzt->acxyzt', temp1, roll_u3)
            F += _torch.einsum('abxyzt,bcxyzt->acxyzt', temp2, roll_u4)
            temp1 = _torch.einsum('abxyzt,bcxyzt->acxyzt', roll_u5, roll_u6)
            temp2 = _torch.einsum('abxyzt,bcxyzt->acxyzt', temp1, roll_u7)
            F += _torch.einsum('abxyzt,bcxyzt->acxyzt', temp2, roll_u8)
            temp1 = _torch.einsum('abxyzt,bcxyzt->acxyzt', roll_u9, roll_u10)
            temp2 = _torch.einsum('abxyzt,bcxyzt->acxyzt', temp1, roll_u11)
            F += _torch.einsum('abxyzt,bcxyzt->acxyzt', temp2, U_dag_mu)
        else:
            # $$U_1 &= u(x,\mu)u(x+\mu,\nu)u^{\dag}(x+\nu,\mu)u^{\dag}(x,\nu)                \\$$
            temp1 = _torch.einsum('abxyzt,bcxyzt->acxyzt', U_mu,
                                  _torch.roll(U_nu, shifts=-1, dims=mu))
            temp2 = _torch.einsum('abxyzt,bcxyzt->acxyzt', temp1,
                                  _torch.roll(U_dag_mu, shifts=-1, dims=nu))
            F += _torch.einsum('abxyzt,bcxyzt->acxyzt', temp2, U_dag_nu)
            # $$U_2 &= u(x,\nu)u^{\dag}(x-\mu+\nu,\mu)u^{\dag}(x-\mu,\nu)u(x-\mu,\mu)        \\$$
            temp1 = _torch.einsum('abxyzt,bcxyzt->acxyzt', U_nu,
                                  _torch.roll(_torch.roll(U_dag_mu, shifts=1, dims=mu), shifts=-1, dims=nu))
            temp2 = _torch.einsum('abxyzt,bcxyzt->acxyzt', temp1,
                                  _torch.roll(U_dag_nu, shifts=1, dims=mu))
            F += _torch.einsum('abxyzt,bcxyzt->acxyzt', temp2,
                               _torch.roll(U_mu, shifts=1, dims=mu))
            # $$U_3 &= u^{\dag}(x-\mu,\mu)u^{\dag}(x-\mu-\nu,\nu)u(x-\mu-\nu,\mu)u(x-\nu,\nu)\\$$
            temp1 = _torch.einsum('abxyzt,bcxyzt->acxyzt', _torch.roll(U_dag_mu, shifts=1, dims=mu),
                                  _torch.roll(_torch.roll(U_dag_nu, shifts=1, dims=mu), shifts=1, dims=nu))
            temp2 = _torch.einsum('abxyzt,bcxyzt->acxyzt', temp1,
                                  _torch.roll(_torch.roll(U_mu, shifts=1, dims=mu), shifts=1, dims=nu))
            F += _torch.einsum('abxyzt,bcxyzt->acxyzt', temp2,
                               _torch.roll(U_nu, shifts=1, dims=nu))
            # $$U_4 &= u^{\dag}(x-\nu,\nu)u(x-\nu,\mu)u(x-\nu+\mu,\nu)u^{\dag}(x,\mu)        \\$$
            temp1 = _torch.einsum('abxyzt,bcxyzt->acxyzt', _torch.roll(U_dag_nu, shifts=1, dims=nu),
                                  _torch.roll(U_mu, shifts=1, dims=nu))
            temp2 = _torch.einsum('abxyzt,bcxyzt->acxyzt', temp1,
                                  _torch.roll(_torch.roll(U_nu, shifts=-1, dims=mu), shifts=1, dims=nu))
            F += _torch.einsum('abxyzt,bcxyzt->acxyzt', temp2, U_dag_mu)
        # Give whole F
        F -= F.permute(1, 0, 2, 3, 4, 5).conj()  # -BEFORE^{\dag}
        # Multiply F with sigma
        sigmaF = _torch.einsum(
            'Ss,Ccxyzt->SCscxyzt', sigma, F)
        # Make Clover term
        clover += _clover_factor * sigmaF  # -0.125 * kappa/u_0 * sigmaF
        if verbose:
            print(
                f"PYQCU::DSLASH::CLOVER:\n sigmaF term norm: {_torch.norm(sigmaF).item()}")
    if verbose:
        print("PYQCU::DSLASH::CLOVER:\n Clover term complete")
        print(
            f"PYQCU::DSLASH::CLOVER:\n clover norm: {_torch.norm(clover).item()}")
    return clover


def add_I(clover_term: torch.Tensor, verbose: bool = False) -> torch.Tensor:
    # BUGFIX 2026-08-02: do NOT modify the input tensor in place.
    # `_clover_term = clover_term.reshape(12,12,-1)` is a VIEW; the old
    # `_clover_term += eye` wrote I+T back into the caller's clover_term,
    # corrupting any later reuse of that tensor (e.g. recomputing the
    # residual with `give_clover(x, clover_term)` after the operator was
    # built). Build a fresh tensor instead.
    _clover_term = clover_term.reshape(12, 12, -1)
    if verbose:
        print('PYQCU::DSLASH::CLOVER:\n Clover is adding I......')
        print(
            f"PYQCU::DSLASH::CLOVER:\n _clover_term.shape:{_clover_term.shape}")
    eye = _torch.eye(12, dtype=_clover_term.dtype,
                     device=_clover_term.device)
    dest = (_clover_term + eye.unsqueeze(-1)).reshape(clover_term.shape)
    if verbose:
        print(f"PYQCU::DSLASH::CLOVER:\n dest.shape:{dest.shape}")
    return dest


def cut_I(clover_term: torch.Tensor, verbose: bool = False) -> torch.Tensor:
    # BUGFIX 2026-08-02: do NOT modify the input tensor in place (same reason
    # as add_I — the reshape is a view, `-=` would corrupt the caller's data).
    _clover_term = clover_term.reshape(12, 12, -1)
    if verbose:
        print('PYQCU::DSLASH::CLOVER:\n Clover is cutting I......')
        print(
            f"PYQCU::DSLASH::CLOVER:\n _clover_term.shape:{_clover_term.shape}")
    eye = _torch.eye(12, dtype=_clover_term.dtype,
                     device=_clover_term.device)
    dest = (_clover_term - eye.unsqueeze(-1)).reshape(
        clover_term.shape).contiguous()
    if verbose:
        print(f"PYQCU::DSLASH::CLOVER:\n dest.shape:{dest.shape}")
    return dest


def inverse(clover_term: torch.Tensor, verbose: bool = False) -> torch.Tensor:
    # BACKEND-DIVERGENCE (CLOVER-INVERSE): Torch uses batched 12x12
    # torch.linalg_inv (full inverse); KUPL is 6x6 block Gauss-Jordan with
    # partial pivoting, throwing on singular input; CUDA is unpivoted 12x12
    # [A|I] Gauss-Jordan with a runtime 6x6 fast path. Same mathematical inverse,
    # different c64 rounding; near-singular c64 inverses need not match bitwise,
    # so judge by the final true residual.
    _clover_term = clover_term.reshape(12, 12, -1)
    if verbose:
        print('PYQCU::DSLASH::CLOVER:\n Clover is inversing......')
        print(
            f"PYQCU::DSLASH::CLOVER:\n _clover_term.shape:{_clover_term.shape}")
    # Batched inversion: move site dim to batch, invert all 12x12 matrices at once
    # ``_torch.linalg_inv`` routes a complex NPU inverse through CPU; a bare
    # ``torch.linalg.inv`` fails on NPU, which is the whole reason the CANN
    # wrapper exists.
    _clover_term = _torch.linalg_inv(
        _clover_term.permute(2, 0, 1)
    ).permute(1, 2, 0)
    # The two permutes above leave a non-contiguous view, and reshape can
    # therefore return a tensor whose memory layout differs from the input's.
    # Callers hand this result straight to the QCU bridge, which rejects
    # non-contiguous tensors ("QCU clover_ee_inv must be contiguous"), so make
    # the layout explicit here instead of at every call site.
    dest = _clover_term.reshape(clover_term.shape).contiguous()
    if verbose:
        print(f"dest.shape:{dest.shape}")
    return dest


def give_clover(src: torch.Tensor, clover_term: torch.Tensor, verbose: bool = False) -> torch.Tensor:
    if verbose:
        print('PYQCU::DSLASH::CLOVER:\n Clover is giving......')
        print(f"PYQCU::DSLASH::CLOVER:\n src.shape:{src.shape}")
    dest = _torch.einsum('SCscxyzt,scxyzt->SCxyzt', clover_term, src)
    if verbose:
        print(f"PYQCU::DSLASH::CLOVER:\n dest.shape:{dest.shape}")
    return dest


def give_clover_ee(src_e: torch.Tensor, clover_e: torch.Tensor) -> torch.Tensor:
    return give_clover(src=src_e, clover_term=clover_e)


def give_clover_oo(src_o: torch.Tensor, clover_o: torch.Tensor) -> torch.Tensor:
    return give_clover(src=src_o, clover_term=clover_o)
