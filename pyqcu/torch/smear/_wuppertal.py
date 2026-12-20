"""Wuppertal (APE-like) smearing kernel.

The kernel projects the weighted staple sum onto SU(3) and updates the links;
``alpha`` controls the staple weight and ``nstep`` the number of iterations.
As with stout, the parallel halo is handled by the public wrapper, not by the
kernel.
"""
from __future__ import annotations

import numpy as np
import torch
import mpi4py.MPI as MPI
from pyqcu import tools
import pyqcu.cann as _torch

"""Wuppertal Gaussian smearing on fermion fields (PyQUDA/QUDA convention).

Iteration (Chroma convention, sigma = rho^2 / (4 * nstep)):
    x'(x) = (1 - 6 sigma) x(x)
            + sigma * sum_mu [ U_mu(x) x(x + mu_hat)
                               + U_mu(x - mu_hat)^dagger x(x - mu_hat) ]

The gauge field stays fixed during the iteration, so its halo is exchanged
once per call; the fermion field changes each step, so its boundary slices
must be refreshed every step (same lesson as the 2026-07-28 stout fix).
"""

force_use_npu = False


def _exchange_boundaries(field: torch.Tensor, dims_num: int):
    """Exchange ±1 halos along the last 4 axes (xyzt) of a tensor.

    Returns:
        (head_list, tail_list): head_list[w] = tail slice of the negative
        neighbor, tail_list[w] = head slice of the positive neighbor (only
        non-placeholder where grid_size>1).
    """
    grid_size = tools.give_grid_size()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    rank_plus_list = [tools.give_rank_plus(ward=w) for w in range(4)]
    rank_minus_list = [tools.give_rank_minus(ward=w) for w in range(4)]
    head_list = [torch.zeros([])] * 4
    tail_list = [torch.zeros([])] * 4
    for w in range(4):
        if grid_size[w] != 1:
            tail4send = field[tools.slice_dim(dims_num=dims_num, ward=w, point=-1)].cpu().contiguous().numpy()
            head4recv = np.zeros_like(tail4send)
            comm.Sendrecv(sendbuf=tail4send, dest=rank_plus_list[w], sendtag=rank,
                          recvbuf=head4recv, source=rank_minus_list[w], recvtag=rank_minus_list[w])
            head_list[w] = torch.from_numpy(head4recv).to(device=field.device)
            head4send = field[tools.slice_dim(dims_num=dims_num, ward=w, point=0)].cpu().contiguous().numpy()
            tail4recv = np.zeros_like(head4send)
            # Tag semantics: #1 tag=sender rank; #2 sendtag=minus (sender) ==
            # receiver rank, so the receiver's recvtag must equal this rank
            # (= the peer's minus). The old recvtag=rank_plus crosses/misaligns
            # when grid=2 degenerates (plus==minus), leaving both sides waiting
            # forever for a message that never arrives (Sendrecv deadlock).
            comm.Sendrecv(sendbuf=head4send, dest=rank_minus_list[w], sendtag=rank_minus_list[w],
                          recvbuf=tail4recv, source=rank_plus_list[w], recvtag=rank)
            tail_list[w] = torch.from_numpy(tail4recv).to(device=field.device)
    return head_list, tail_list


def wuppertal_smear(src: torch.Tensor, U: torch.Tensor, rho: float = 4.0,
                    nstep: int = 40, support_parallel: bool = False,
                    verbose: bool = False) -> torch.Tensor:
    """Wuppertal Gaussian smearing.

    Args:
        src: Fermion field [4, 3, Lx, Ly, Lz, Lt]
        U: Gauge field [3, 3, 4, Lx, Ly, Lz, Lt], fixed during iterations
        rho: Gaussian width rho; sigma = rho^2/(4*nstep)
        nstep: Number of iterations N
        support_parallel: MPI multi-process support (exchange src boundaries each step)
    Returns:
        Smeared field (same shape as src)
    """
    assert src.ndim == 6 and src.shape[0] == 4 and src.shape[1] == 3, \
        "PYQCU::SMEAR::WUPPERTAL:\n src must be [4, 3, Lx, Ly, Lz, Lt]"
    assert nstep >= 1, \
        "PYQCU::SMEAR::WUPPERTAL:\n nstep must be >= 1 (sigma = rho^2/(4*nstep) divides by nstep)"
    sigma = rho * rho / (4.0 * nstep)
    # Spatial 3D (x,y,z) smearing, 6 neighbors — self-consistent with the
    # central coefficient (1-6*sigma) (literature Wuppertal/QUDA wuppertalSmear
    # is spatial-only; time slices stay local). Including t would make 8
    # neighbors and amplify a constant field by (1+2*sigma) per step, diverging
    # exponentially after nstep steps (measured U=I constant field
    # dev=44@nstep=10, rho=4).
    wards = [-4, -3, -2]
    x = src.clone()
    grid_size = tools.give_grid_size()
    u_head_list, u_tail_list = [torch.zeros([])] * 4, [torch.zeros([])] * 4
    if support_parallel:
        u_head_list, u_tail_list = _exchange_boundaries(U, dims_num=7)
    for step in range(nstep):
        s_head_list, s_tail_list = [torch.zeros([])] * 4, [torch.zeros([])] * 4
        if support_parallel:
            s_head_list, s_tail_list = _exchange_boundaries(x, dims_num=x.ndim)
        acc = _torch.zeros_like(x)
        for mu in range(len(wards)):
            w = wards[mu]
            U_mu = U[:, :, mu]
            # Forward: U_mu(x) * x(x+mu_hat)
            x_plus = _torch.roll(x, -1, w)
            # Backward: U_mu^dag(x-mu_hat) * x(x-mu_hat); V[a,b](y)=conj(U[b,a](y))
            V = U_mu.conj().permute(1, 0, *range(2, U_mu.ndim))
            V_roll = _torch.roll(V, +1, w)
            x_minus = _torch.roll(x, +1, w)
            if support_parallel and grid_size[mu] != 1:
                x_plus[tools.slice_dim(dims_num=x.ndim, ward=mu, point=-1)] = \
                    s_tail_list[mu].to(x_plus.dtype)
                x_minus[tools.slice_dim(dims_num=x.ndim, ward=mu, point=0)] = \
                    s_head_list[mu].to(x_minus.dtype)
                V_roll[tools.slice_dim(dims_num=V_roll.ndim, ward=mu, point=0)] = \
                    u_head_list[mu][:, :, mu].conj().permute(
                        1, 0, *range(2, u_head_list[mu].ndim - 1)).to(V_roll.dtype)
            acc = acc + _torch.einsum("abxyzt,mbxyzt->maxyzt", U_mu, x_plus)
            acc = acc + _torch.einsum("abxyzt,mbxyzt->maxyzt", V_roll, x_minus)
        x = (1.0 - 6.0 * sigma) * x + sigma * acc
        if verbose:
            print(f"PYQCU::SMEAR::WUPPERTAL:\n step {step}: norm={_torch.norm(x)}")
    return x
