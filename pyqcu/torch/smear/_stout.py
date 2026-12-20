"""Stout smearing kernel.

Links are ``[3, 3, 4, X, Y, Z, T]``.  Each step builds the four forward/back
staples, projects the weighted sum onto SU(3), and applies the exponential
update.  ``dir_ignore`` leaves that many directions untouched (4 = none).
Parallel halo exchange is the caller's responsibility
(``pyqcu.torch.smear.stout_smear``) so the kernel stays a pure tensor
operation.
"""
# BACKEND-DIVERGENCE (CUDA-qcu / KUPL-qcu, 2026-12-18):
# Torch is the **reference convention** for Stout (docs/stout_smear.md §8):
# default `staple_convention="quda"` (forward staple uses U_nu(x+mu)^dagger,
# QUDA gauge_utils.cuh semantics, gauge-covariance error 6.3e-16; `"legacy"`
# uses conj(U) only to preserve bitwise historical results, is not covariant,
# and must not be used as a cross-backend reference). CUDA `lattice_stout.cu`
# and KUPL `lattice_stout.cpp` must use the same `"quda"` convention and the
# same `rho`/`dir_ignore`; implementation paths differ: Torch uses einsum/torch
# batched matrix multiplication plus caller-side halo (blocking Sendrecv), CUDA
# uses a device kernel reading face/corner halos directly (`stout_load_at`), and
# KUPL uses host OpenMP rebuilding `gauge_halo_` each step. Different
# floating-point summation order means output is only guaranteed to agree at the
# rounding level (c64 ~1e-7; c128 usually at double rounding level); if a
# difference above O(1e-2) appears, first check `staple_convention`,
# `dir_ignore`, rho, and gauge `[3,3,4,x,y,z,t]` axis order/phase conventions
# rather than suspecting precision. Also, docs measurements show that the wrong
# transpose in `staple_convention` breaks gauge covariance (legacy 1.3 vs quda
# 6e-16); this was corrected historically and must not be reverted.
# See docs/stout_smear.md §8 for four-backend consistency.
from __future__ import annotations

import torch
import numpy as np
from pyqcu import tools
import pyqcu.cann as _torch
import mpi4py.MPI as MPI
force_use_npu = False
"""
    Copy from https://github.com/IHEP-LQCD/EasyDistillation/blob/master/lattice/generator/elemental.py
"""


def stout_smear(U: torch.Tensor, nstep: int = 1, rho: float = 0.12, support_parallel: bool = False,
                dir_ignore: int = 4, staple_convention: str = "quda"):
    """Stout smearing, with QUDA-compatible ``dir_ignore`` (3D / spatial-only mode).

    staple_convention
        Which forward factor the staple uses.  This is **not** cosmetic: the two
        choices differ by a transpose on a single factor, and only one of them
        produces a gauge-covariant smear.

        ``"quda"`` (default)
            Forward factor is ``U_nu(x+mu)^dagger`` (the full adjoint), matching
            QUDA's ``include/kernels/gauge_utils.cuh:39-45``.  Measured gauge
            covariance on a 4^4 random SU(3) field: ``6.3e-16``.

        ``"legacy"``
            Forward factor is the elementwise conjugate ``conj(U_nu(x+mu))``,
            i.e. the previous behaviour of this function.  It is **not**
            gauge-covariant: measured ``1.3e+00`` on the same field, and the
            pure-gauge fixed point is broken at ``3.3e-01``.  Keep only to
            reproduce historical numbers.

        The difference is confined to that one factor, so a field smeared with
        ``"legacy"`` cannot be converted into a ``"quda"`` result after the fact.

    dir_ignore semantics match QUDA exactly:
      * 0/1/2/3 = ignore that direction (3D smearing, typically to smear only
        spatial links):
        - skip nu == dir_ignore in the staple sum;
        - the link in that direction is not updated and is returned unchanged
          (QUDA stoutDim=3 writes only 3 directions).
      * Any other value (including the default 4) = ignore no direction (4D),
        bitwise identical to omitting the parameter.
    QUDA reference: lib/gauge_stout.cpp:18 `if (dir_ignore < 0 || dir_ignore > 3) dir_ignore = 4;`
              include/kernels/gauge_utils.cuh:39 `if (mu != nu && mu != dir_ignore)`
              include/kernels/gauge_stout.cuh:68 `dir = dir + (dir >= arg.dir_ignore)`
    Note QUDA's APE/STOUT default is 3 (lib/interface_quda.cpp:5396-5399), while
    this function defaults to 4 (4D) for compatibility with existing callers;
    for spatial smearing, pass dir_ignore=3 explicitly.
    """
    if staple_convention not in ("quda", "legacy"):
        raise ValueError(
            "staple_convention must be 'quda' or 'legacy', got "
            f"{staple_convention!r}")
    if dir_ignore < 0 or dir_ignore > 3:
        dir_ignore = 4
    # `"quda"` uses the adjoint of the forward neighbour link; `"legacy"` used
    # the elementwise conjugate, which is the adjoint of its *transpose*.  The
    # only difference in the code below is whether `U_nu_conj` is transposed.
    # `U_nu_conj` is already built as permute(...).conj(), i.e. the adjoint, so
    # the legacy path un-permutes it back to `conj(U_nu)`.
    legacy_staple = staple_convention == "legacy"
    # BUGFIX 2026-07-28: MPI boundary data must be recomputed each step
    # since the gauge field U changes with each smearing step.
    for step in range(nstep):
        # In 3D mode, retain this step's input to pass ignored-direction links
        # through unchanged (QUDA stoutDim=3).
        # When dir_ignore==4 keep None to avoid extra copies/branches.
        U_keep = None if dir_ignore == 4 else U.clone()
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
                    comm.Sendrecv(sendbuf=U_tail4send, dest=rank_plus_list[ward], sendtag=rank,
                                  recvbuf=U_head4recv, source=rank_minus_list[ward], recvtag=rank_minus_list[ward])
                    U_head_list[ward] = torch.from_numpy(U_head4recv).to(
                        device=U.device)
                    U_head4send = U[tools.slice_dim(
                                    dims_num=7, ward=ward, point=0)].cpu().contiguous().numpy()
                    U_tail4recv = np.zeros_like(U_head4send)
                    comm.Sendrecv(sendbuf=U_head4send, dest=rank_minus_list[ward], sendtag=rank_minus_list[ward],
                                  recvbuf=U_tail4recv, source=rank_plus_list[ward], recvtag=rank)
                    U_tail_list[ward] = torch.from_numpy(U_tail4recv).to(
                        device=U.device)
            U_head_tail_list = [[torch.zeros([]), torch.zeros(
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
                        comm.Sendrecv(sendbuf=U_tail_head4send, dest=tools.give_rank_plus_minus(ward_a=mu, ward_b=nu, rank=rank), sendtag=rank,
                                      recvbuf=U_head_tail4recv, source=tools.give_rank_minus_plus(ward_a=mu, ward_b=nu, rank=rank), recvtag=tools.give_rank_minus_plus(ward_a=mu, ward_b=nu, rank=rank))
                        U_head_tail_list[mu][nu] = torch.from_numpy(U_head_tail4recv).to(
                            device=U.device)
        Q = torch.zeros_like(U)
        # QUDA 3D mode: stoutDim=3 uses `dir = dir + (dir >= dir_ignore)` to
        # remap 0..2 to actual mu values that skip one direction, so the ignored
        # direction enters neither the staple nor the update
        # (include/kernels/gauge_stout.cuh:68). Reproduce that behavior with
        # mu_list here.
        mu_list = list(range(4)) if dir_ignore == 4 else \
            [mu for mu in range(4) if mu != dir_ignore]
        for mu in mu_list:
            # for mu in range(4 - 1):
            Q_mu = torch.zeros_like(Q[:, :, mu, :, :, :, :])
            for nu in range(4):
                # for nu in range(4 - 1):
                # Skip diagonal and ignored directions: QUDA
                # include/kernels/gauge_utils.cuh:39
                # `if (mu != nu && mu != dir_ignore)`. When dir_ignore==4,
                # `nu != 4` is always true, so default behavior is bitwise
                # unchanged.
                if mu != nu and nu != dir_ignore:
                    U_mu = U[:, :, mu, :, :, :, :]
                    U_nu = U[:, :, nu, :, :, :, :]
                    # This factor is consumed by einsum as `...dcxyzt->adxyzt`,
                    # i.e. it is contracted on its **second** index and emitted
                    # on its first.  That index order already transposes the
                    # factor, so:
                    #   elementwise `.conj()` here  ->  the staple contributes
                    #       `U_nu(x) U_mu(x+nu) U_nu(x+mu)^dagger`  ("quda")
                    #   `.permute(1,0).conj()`      ->  it contributes
                    #       `U_nu(x) U_mu(x+nu) conj(U_nu(x+mu))`    ("legacy")
                    # The second form is what this function used historically;
                    # it is not gauge-covariant (measured 2.6e-01 vs 6.3e-16).
                    if legacy_staple:
                        U_nu_conj = U[:, :, nu, :, :, :, :].permute(
                            1, 0, 2, 3, 4, 5).conj()
                    else:
                        U_nu_conj = U[:, :, nu, :, :, :, :].conj()
                    if support_parallel:
                        # The MPI halo slabs above replace the rolled
                        # `U_nu_conj`, so they must be built with the SAME
                        # convention as `U_nu_conj` itself.  They used to
                        # hard-code `permute(1,0).conj()` (the legacy factor),
                        # which mixed two conventions inside one tensor as soon
                        # as `staple_convention="quda"` became the default --
                        # `U_nu_conj` is then plain `.conj()`, but the halo
                        # assignment still transposed the boundary slab.  Only
                        # reachable with `support_parallel=True` and a
                        # distributed grid, which no tier-0 case exercises
                        # (they all run 1x1x1x1).
                        def _halo_conj(value):
                            if legacy_staple:
                                return value.permute(1, 0, 2, 3, 4).conj()
                            return value.conj()

                        roll_u0 = _torch.roll(U_mu, -1, -4+nu)
                        if grid_size[nu] != 1:
                            roll_u0[tools.slice_dim(
                                dims_num=6, ward=nu, point=-1)] = U_tail_list[nu][:, :, mu, :, :, :]
                        roll_u1 = _torch.roll(U_nu_conj, -1, -4+mu)
                        if grid_size[mu] != 1:
                            roll_u1[tools.slice_dim(
                                dims_num=6, ward=mu, point=-1)] = _halo_conj(U_tail_list[mu][:, :, nu, :, :, :])
                        roll_u2 = _torch.roll(U_nu_conj, +1, -4+nu)
                        if grid_size[nu] != 1:
                            roll_u2[tools.slice_dim(
                                dims_num=6, ward=nu, point=0)] = _halo_conj(U_head_list[nu][:, :, nu, :, :, :])
                        roll_u3 = _torch.roll(U_mu, +1, -4+nu)
                        if grid_size[nu] != 1:
                            roll_u3[tools.slice_dim(
                                dims_num=6, ward=nu, point=0)] = U_head_list[nu][:, :, mu, :, :, :]
                        roll_u4 = _torch.roll(_torch.roll(
                            U_nu, +1, -4+nu), -1, -4+mu)
                        if grid_size[nu] != 1:
                            roll_u4[tools.slice_dim(dims_num=6, ward=nu, point=0)] = _torch.roll(
                                U_head_list[nu][:, :, nu, :, :, :], -1, -4+mu+(mu < nu))
                        if grid_size[mu] != 1:
                            roll_u4[tools.slice_dim(dims_num=6, ward=mu, point=-1)] = _torch.roll(
                                U_tail_list[mu][:, :, nu, :, :, :], +1, -4+nu+(nu < mu))
                        if grid_size[mu] != 1 and grid_size[nu] != 1:
                            roll_u4[tools.slice_dim_dim(
                                    dims_num=6, ward_a=nu, ward_b=mu, point_a=0, point_b=-1)] = U_head_tail_list[nu][mu][:, :, nu, :, :]
                        Q_mu += _torch.einsum(
                            "abxyzt,bcxyzt,dcxyzt->adxyzt",
                            U_nu,
                            roll_u0,
                            roll_u1,
                        )
                        Q_mu += _torch.einsum(
                            "baxyzt,bcxyzt,cdxyzt->adxyzt",
                            roll_u2,
                            roll_u3,
                            roll_u4,
                        )
                    else:
                        Q_mu += _torch.einsum(
                            "abxyzt,bcxyzt,dcxyzt->adxyzt",
                            U_nu,
                            _torch.roll(U_mu, -1, -4+nu),
                            _torch.roll(U_nu_conj, -1, -4+mu),
                        )
                        Q_mu += _torch.einsum(
                            "baxyzt,bcxyzt,cdxyzt->adxyzt",
                            _torch.roll(U_nu_conj, +1, -4+nu),
                            _torch.roll(U_mu, +1, -4+nu),
                            _torch.roll(_torch.roll(
                                U_nu, +1, -4+nu), -1, -4+mu),
                        )
            Q[:, :, mu, :, :, :, :] = Q_mu.clone()
        Q = _torch.einsum("abDxyzt,cbDxyzt->acDxyzt", rho * Q, U.conj())
        Q = 0.5j * (_torch.einsum("abDxyzt->baDxyzt", Q.conj()) - Q)
        Q -= 1 / 3 * _torch.einsum("aaDxyzt,bc->bcDxyzt", Q,
                                   torch.eye(3).to(dtype=U.dtype, device=U.device))
        c0 = _torch.einsum("abDxyzt,bcDxyzt,caDxyzt->Dxyzt", Q, Q, Q).real / 3
        c1 = _torch.einsum("abDxyzt,baDxyzt->Dxyzt", Q, Q).real / 2
        # Small-|Q| guard.  The closed form below divides by `9u^2 - w^2`,
        # which vanishes as `Q -> 0`; the historical workaround was to clamp
        # `c1 >= 1e-15`, but that does not recover the limit -- it returns
        # `(f0,f1,f2) = (2/3, 2i/3, -1/3)` instead of `(1, i, -1/2)`, so a
        # zero `Q` (pure gauge, or the `dir_ignore` direction) came out as
        # `exp(iQ) = (2/3) I` rather than `I`.  Measured consequence: the
        # identity shrinks to `(2/3)^nstep` and the pure-gauge fixed point is
        # broken at 3.3e-01.
        #
        # `small_q` selects those sites and replaces the coefficients by the
        # Taylor limit of `exp(iQ) = I + iQ - Q^2/2 + O(Q^3)`:
        #   f0 -> 1,  f1 -> i,  f2 -> -1/2
        # which is exact to O(|Q|^3) and is what the closed form approaches as
        # `|Q| -> 0` (verified numerically: at c1 = 1e-8 the closed form gives
        # 1.000000, 1.000000i, -0.500000).
        small_q = c1 < torch.tensor(1e-12, dtype=c1.dtype, device=c1.device)
        c1 = torch.clamp(c1, min=1e-15)  # keep c0_max / domain guards finite
        parity = c0 < 0
        c0 = torch.abs(c0)
        c0_max = 2 * (c1 / 3) ** (3 / 2)
        ratio = torch.clamp(c0 / c0_max, -1.0 + 1e-15, 1.0 - 1e-15)  # arccos domain
        theta = torch.arccos(ratio)
        u = (c1 / 3) ** 0.5 * torch.cos(theta / 3)
        w = c1**0.5 * torch.sin(theta / 3)
        u_sq = u**2
        w_sq = w**2
        e_iu = torch.exp(-1j * u)
        e_2iu = torch.exp(2j * u)
        cos_w = torch.cos(w)
        sinc_w = 1 - w_sq / 6 * \
            (1 - w_sq / 20 * (1 - w_sq / 42 * (1 - w_sq / 72)))
        large = torch.abs(w) > 0.05
        w_large = w[large]
        sinc_w[large] = torch.sin(w_large) / w_large
        # BUGFIX 2026-07-28 R2: add epsilon to prevent division by zero when 9*u^2 == w^2
        f_denom = 1 / (9 * u_sq - w_sq + 1e-15)
        f0 = ((u_sq - w_sq) * e_2iu + e_iu * (8 * u_sq * cos_w +
              2j * u * (3 * u_sq + w_sq) * sinc_w)) * f_denom
        f1 = (2 * u * e_2iu - e_iu * (2 * u * cos_w -
              1j * (3 * u_sq - w_sq) * sinc_w)) * f_denom
        f2 = (e_2iu - e_iu * (cos_w + 3j * u * sinc_w)) * f_denom
        if bool(small_q.any()):
            # Taylor limit for the sites where the closed form is ill-conditioned.
            f0 = torch.where(small_q, torch.ones_like(f0), f0)
            f1 = torch.where(small_q, torch.full_like(f1, 1j), f1)
            f2 = torch.where(small_q, torch.full_like(f2, -0.5), f2)
            # The c0<0 conjugation below must not touch these sites: the limit
            # already has the right sign and `f1 -> -conj(f1)` would flip it.
            parity = parity & ~small_q
        if (U.device.type == 'npu' or force_use_npu) and torch.is_complex(U):
            # NPU has no complex tensors; split into real/imag parts as in the
            # standard branch below. Authoritative formula is QUDA
            # include/quda_matrix.h:955-959 (for c0<0, fj(-c0,c1)=(-1)^j f*_j(c0,c1)):
            #   f0 ->  f0.conj()        = ( a, -b)
            #   f1 -> -f1.conj()        = (-a,  b)
            #   f2 ->  f2.conj()        = ( a, -b)   <- j=2 is even, same sign as f0
            # f2 was once mistakenly handled like f1 (negating real), producing a
            # wrong exp(iQ) matrix.
            f0.imag[parity] = -f0.imag[parity]
            f1.real[parity] = -f1.real[parity]
            f2.imag[parity] = -f2.imag[parity]
        else:
            f0[parity] = f0[parity].conj()
            f1[parity] = -f1[parity].conj()
            f2[parity] = f2[parity].conj()
        f0 = _torch.einsum("Dxyzt,ab->abDxyzt", f0,
                           torch.eye(3).to(dtype=U.dtype, device=U.device))
        f1 = _torch.einsum("Dxyzt,abDxyzt->abDxyzt", f1, Q)
        f2 = _torch.einsum("Dxyzt,abDxyzt,bcDxyzt->acDxyzt", f2, Q, Q)
        # BUGFIX 2026-07-28: rebind local U to the smeared gauge field so
        # the next iteration uses the updated field. Note this is NOT an
        # in-place update of the caller's tensor — the function returns
        # the new tensor, and the loop body rebinds the local variable.
        U = _torch.einsum("abDxyzt,bcDxyzt->acDxyzt", f0 + f1 + f2, U)
        if dir_ignore != 4 and U_keep is not None:
            # Matches QUDA exactly: with stoutDim=3 the ignored-direction link is
            # never written (lib/gauge_stout.hpp:42 +
            # include/kernels/gauge_stout.cuh:68), so the output for that
            # direction equals the input (QUDA copies extended gauge at the start
            # of every STOUTStep).
            # Do not rely on "Q_mu=0 => f0=1" implicitly: after c1 is clamped to
            # 1e-15, f0 ~ 1 + O(1e-8)i, giving that direction a spurious ~1e-8
            # rotation.
            U[:, :, dir_ignore, :, :, :, :] = U_keep[:, :, dir_ignore, :, :, :, :]
    return U
