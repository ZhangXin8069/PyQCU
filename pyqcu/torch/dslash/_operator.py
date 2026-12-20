"""Wilson/Clover Dirac-operator internals.

Canonical fermion fields use ``[spin=4, color=3, x, y, z, t]``; the flattened
form is ``[E=12, x, y, z, t]`` with spin-major index ``spin * 3 + color``.
The legacy parity helpers group sites with ``(x + y + z) % 2 == 0/1`` and
compact the time axis, so an eo/oe/ee/oo block is ``[E, x, y, z, t // 2]``.
"""
# BACKEND-DIVERGENCE (CUDA-qcu / KUPL-qcu, 2026-12-18):
# Mathematical definition matches both native backends: the same Wilson/Clover
# operator (hopping + sitting), the same odd Schur complement
# S_o = D_oo - D_oe D_ee^{-1} D_eo, the same gamma/kappa/csw convention, and
# the same four-direction boundary_phase (negating links at the global
# boundary, equivalent to the QUDA/CUDA/KUPL implementation).
# But the implementation is not the same algorithm; when numerics disagree,
# first check the following points rather than changing the math definition:
#   1. Torch contracts precomputed per-site [12,12] stencils with torch.einsum;
#      CUDA is a thread-per-site fused kernel (and reconstructs gauge on device
#      from 6 complex values for the third row; single-rank c64 folds
#      A_ee^{-1} into the Wilson kernel); KUPL is site-lane SIMD (pre-projected
#      gamma, 18 MAC/direction). Floating-point summation order differs
#      completely, so results are only equivalent at the rounding level; c64
#      differences ~1e-7-1e-6 and c128 ~1e-14-1e-16 are normal, not bugs.
#   2. Halo: Torch uses blocking MPI Sendrecv per direction staged through CPU
#      NumPy; KUPL uses MPI_Win_allocate_shared shared-memory windows plus a
#      face/corner cache on a single node; the CUDA production path uses
#      blocking MPI_Sendrecv (device-aware/pinned staging). Same math, different
#      accumulation order and boundary implementation.
#   3. Parity compression: Torch splits full 12x12 hopping by target parity into
#      M_e/M_o (halving the time axis to t//2); CUDA/KUPL Schur solves consume
#      compact parity blocks/dedicated kernels directly. Before compressing, the
#      local extent on every MPI-decomposed axis must be even, otherwise the
#      global checkerboard parity flips at rank boundaries (hopping.__init__
#      explicitly rejects that case).
#   4. Torch's Galerkin coarse-operator construction (the fine_hopping branch of
#      operator.__init__) uses Python column-by-column probing with a fixed
#      factor-2 coarsening; CUDA/KUPL native builders are batched-window/
#      overlap-patch builders (supporting non-2x coarsening, subject to each
#      backend's geometry divisibility constraints). All should mathematically be
#      P^H D P, and same-backend setup must feed same-backend solves (hint: see
#      the "same-backend cache builder" note in skills/pyqcu-multigrid).
# Detailed source comparison: docs/kupl_vs_cuda_algorithms_20261114.md
# (CUDA vs KUPL) and skills/pyqcu-solver/SKILL.md (Torch outer loop vs CUDA
# 2x3 ablation).
# All such comments carry the "BACKEND-DIVERGENCE" marker and can be found with
# grep -rn.
from __future__ import annotations

import torch
import numpy as np
from pyqcu import tools
import pyqcu.cann as _torch
import mpi4py.MPI as MPI
from typing import Optional
from ._clover import add_I, inverse
from ._wilson import (
    give_hopping_minus,
    give_hopping_plus,
    give_wilson_minus,
    give_wilson_plus,
    normalize_boundary_phase,
)


class hopping:
    """Nearest-neighbor Wilson hopping contribution to the Dirac operator.

    For flattened fields this implements
    ``D_hop psi(x) = sum_mu(M_mu^+(x) psi(x + mu)
    + M_mu^-(x) psi(x - mu))``. ``M_plus_list`` and ``M_minus_list`` contain
    the corresponding ``[12, 12, x, y, z, t]`` blocks, including the
    ``-kappa/u_0`` factor and gauge links. With ``support_parity`` the blocks
    are additionally stored as two compact target-parity sectors.

    ``boundary_phase`` / ``t_boundary`` (see
    :func:`pyqcu.torch.dslash._wilson.normalize_boundary_phase`) fold the
    global-boundary phase into the link at the wrap site, which is exactly the
    QUDA construction (``QudaTboundary`` negates ``U[..., L-1, t]``).  The
    default ``None`` reproduces the historical periodic operator **bit for
    bit** because no tensor is touched at all in that branch.
    """

    def __init__(self,  U: Optional[torch.Tensor] = None, kappa: Optional[torch.Tensor] = torch.Tensor([0.1]), u_0: Optional[torch.Tensor] = torch.Tensor([1.0]), support_parity: bool = False, parity_only: bool = False, boundary_phase=None, t_boundary=None):
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.support_parity = bool(support_parity)
        self.parity_only = bool(parity_only and support_parity)
        # Resolved once so every stencil below uses the same 4-tuple.
        self.boundary_phase = normalize_boundary_phase(
            boundary_phase, t_boundary)
        self.rank_plus_list = [tools.give_rank_plus(
            ward=ward) for ward in range(4)]
        self.rank_minus_list = [tools.give_rank_minus(
            ward=ward) for ward in range(4)]
        self.M_plus_list = [torch.zeros([]), torch.zeros(
            []), torch.zeros([]), torch.zeros([])]  # xyzt
        self.M_minus_list = [torch.zeros([]), torch.zeros(
            []), torch.zeros([]), torch.zeros([])]  # xyzt
        if self.support_parity:
            self.M_e_plus_list = [torch.zeros([]), torch.zeros(
                []), torch.zeros([]), torch.zeros([])]  # xyzt
            self.M_e_minus_list = [torch.zeros([]), torch.zeros(
                []), torch.zeros([]), torch.zeros([])]  # xyzt
            self.M_o_plus_list = [torch.zeros([]), torch.zeros(
                []), torch.zeros([]), torch.zeros([])]  # xyzt
            self.M_o_minus_list = [torch.zeros([]), torch.zeros(
                []), torch.zeros([]), torch.zeros([])]  # xyzt
        self.U = U
        self.grid_size = tools.give_grid_size()
        self.grid_index = tools.give_grid_index()
        # BACKEND-DIVERGENCE:
        # How parity splitting/layout differs from both native backends (check
        # these first when numerics disagree):
        # - Here parity is the global (x+y+z+t) checkerboard, and because parity
        #   along t is determined by t = 2*t2 + ((x+y+z)&1)^parity, M_e/M_o
        #   compress the t axis to t//2; KUPL parity compression also halves t2
        #   (component-major), while CUDA uses host_params[_LAT_T_]/=2 half-T
        #   compression plus parity gating in move_*_t. The three layouts/inner
        #   contiguous axes differ, but span the same physical space.
        # - Torch first builds full [12,12,x,y,z,t] M_plus/M_minus, then splits
        #   blocks by target parity (M_e_*/M_o_*); CUDA/KUPL Schur solves do not
        #   depend on this block-split form.
        # - Below, if MPI decomposes an axis with odd local extent, the
        #   oooxyzt2poooxyzt local-coordinate checkerboard misaligns with global
        #   parity, silently mixing the neighbor's complementary parity into the
        #   operator; therefore fail closed explicitly before transfer (this is
        #   not a performance check but a bug found by cross-checking).
        if self.support_parity and self.comm.Get_size() > 1 and self.U is not None:
            # The checkerboard is defined on global coordinates, while
            # ``oooxyzt2poooxyzt``/``give_eo_mask`` use local coordinates.  A
            # decomposed axis with an odd local extent flips the parity at the
            # rank boundary, so the one-slab Sendrecv would mix the neighbour's
            # complementary global parity into the local ghost (silent wrong
            # Schur operator).  An odd *global* extent on a single rank is
            # still fine and stays allowed.
            local_extents = tuple(int(value) for value in self.U.shape[-4:])
            for axis, count in enumerate(self.grid_size):
                if count > 1 and local_extents[axis] % 2:
                    raise ValueError(
                        "domain-decomposed parity requires an even local "
                        f"extent on every split axis: axis {axis} has "
                        f"{local_extents[axis]} sites for a {count}-way split")
        if self.U is not None:
            # BACKEND-DIVERGENCE (halo):
            # Torch uses blocking comm.Sendrecv during stencil construction and
            # every matvec, first copying the peer slice to CPU NumPy
            # (.cpu().contiguous().numpy()) and then back to the device; one
            # Sendrecv per direction per matvec. The native CUDA production path
            # is also blocking but uses device-aware/pinned staging
            # (clover_dslash_comm.cu / lat_multi); KUPL makes faces shared-memory
            # windows (MPI_Win_allocate_shared) on one node, uses Isend/Irecv
            # across nodes, and caches face+corner. Mathematically the same
            # halo, but communication/accumulation order differs, so bitwise
            # equality is not required; compare multi-rank and single-rank
            # results by relative norm (experience: c64 1e-7-1e-6, c128 ~1e-14).
            for ward in range(4):  # xyzt
                if self.grid_size[ward] != 1:
                    # Building M_minus needs U(x - mu) at the local head. That
                    # boundary link is the preceding rank's tail; source halos
                    # are exchanged later by matvec_plus/matvec_minus. On an
                    # unpartitioned axis torch.roll already enforces periodicity.
                    U_tail4send = self.U[tools.slice_dim(
                        dims_num=7, ward=ward, point=-1)].cpu().contiguous().numpy()
                    U_head4recv = np.zeros_like(U_tail4send)
                    # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                    self.comm.Sendrecv(sendbuf=U_tail4send, dest=self.rank_plus_list[ward], sendtag=self.rank,
                                       recvbuf=U_head4recv, source=self.rank_minus_list[ward], recvtag=self.rank_minus_list[ward])
                    # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                    U_head = torch.from_numpy(U_head4recv).to(
                        device=self.U.device)
                else:
                    U_head = None
                M_plus = give_hopping_plus(
                    ward=ward, U=self.U, kappa=kappa, u_0=u_0,
                    boundary_phase=self.boundary_phase)
                M_minus = give_hopping_minus(
                    ward=ward, U=self.U, U_head=U_head, kappa=kappa, u_0=u_0,
                    boundary_phase=self.boundary_phase)
                if self.support_parity:
                    # Split each [12, 12, ...] stencil by destination parity.
                    # The compact sectors retain spin-color rows/columns and
                    # x,y,z, while time is compacted to t // 2.
                    # BACKEND-DIVERGENCE: this is Torch's parity-block layout
                    # [E,x,y,z,t//2]; CUDA/KUPL compact Schur operators in C++
                    # use the same t//2 compression but different block order/
                    # cache layout (CUDA [2,4,3,...] half-T + parity gating;
                    # KUPL component-major + t2 innermost). Before exchanging
                    # arrays, use explicit layout conversion (_layouts.py);
                    # do not fake it with a direct reshape.
                    plus_parity = tools.oooxyzt2poooxyzt(
                        input_array=M_plus)
                    minus_parity = tools.oooxyzt2poooxyzt(
                        input_array=M_minus)
                    self.M_e_plus_list[ward] = plus_parity[0]
                    self.M_o_plus_list[ward] = plus_parity[1]
                    self.M_e_minus_list[ward] = minus_parity[0]
                    self.M_o_minus_list[ward] = minus_parity[1]
                    del plus_parity, minus_parity
                    if self.parity_only:
                        # Cached Legacy hierarchies consume only the compact
                        # Schur blocks. Releasing each full stencil immediately
                        # cuts the L32 construction peak by about 9.6 GiB.
                        M_plus = None
                        M_minus = None
                self.M_plus_list[ward] = M_plus
                self.M_minus_list[ward] = M_minus

    def matvec_plus(self, ward: int, src: torch.Tensor) -> torch.Tensor:
        """Apply the ``+mu`` stencil using ``src(x + mu)``.

        A source tail halo is received from the rank in the ``+mu`` direction
        only when that lattice axis is partitioned across MPI ranks.
        """
        if self.parity_only:
            raise RuntimeError(
                "full hopping stencils were released by parity_only=True")
        dtype = src.dtype
        device = src.device
        _dtype = self.M_plus_list[ward].dtype
        _device = self.M_plus_list[ward].device
        if dtype != _dtype or device != _device:
            src = src.to(dtype=_dtype, device=_device)
        if self.grid_size[ward] != 1:
            src_head4send = src[tools.slice_dim(
                dims_num=5, ward=ward, point=0)].cpu().contiguous().numpy()
            src_tail4recv = np.zeros_like(src_head4send)
            # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
            self.comm.Sendrecv(sendbuf=src_head4send, dest=self.rank_minus_list[ward], sendtag=self.rank_minus_list[ward],
                               recvbuf=src_tail4recv, source=self.rank_plus_list[ward], recvtag=self.rank)
            # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
            src_tail = torch.from_numpy(src_tail4recv).to(
                device=src.device)
        else:
            src_tail = None
        return give_wilson_plus(ward=ward, src=src, hopping=self.M_plus_list[ward], src_tail=src_tail).to(dtype=dtype, device=device)

    def matvec_minus(self, ward: int, src: torch.Tensor) -> torch.Tensor:
        """Apply the ``-mu`` stencil using ``src(x - mu)``.

        A source head halo is received from the rank in the ``-mu`` direction
        only when that lattice axis is partitioned across MPI ranks.
        """
        if self.parity_only:
            raise RuntimeError(
                "full hopping stencils were released by parity_only=True")
        dtype = src.dtype
        device = src.device
        _dtype = self.M_minus_list[ward].dtype
        _device = self.M_minus_list[ward].device
        if dtype != _dtype or device != _device:
            src = src.to(dtype=_dtype, device=_device)
        if self.grid_size[ward] != 1:
            src_tail4send = src[tools.slice_dim(
                dims_num=5, ward=ward, point=-1)].cpu().contiguous().numpy()
            src_head4recv = np.zeros_like(src_tail4send)
            # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
            self.comm.Sendrecv(sendbuf=src_tail4send, dest=self.rank_plus_list[ward], sendtag=self.rank,
                               recvbuf=src_head4recv, source=self.rank_minus_list[ward], recvtag=self.rank_minus_list[ward])
            # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
            src_head = torch.from_numpy(src_head4recv).to(
                device=src.device)
        else:
            src_head = None
        return give_wilson_minus(ward=ward, src=src, hopping=self.M_minus_list[ward], src_head=src_head).to(dtype=dtype, device=device)

    def matvec(self, src: torch.Tensor) -> torch.Tensor:
        """Apply the complete four-dimensional Wilson hopping sum."""
        dest = torch.zeros_like(src)
        for ward in range(4):
            dest += self.matvec_plus(ward=ward, src=src)
            dest += self.matvec_minus(ward=ward, src=src)
        return dest

    #: MPI tag offset for the batched halo, so a batched exchange cannot be
    #: mistaken for a single-source one (which tags by the destination rank).
    _BATCH_HALO_TAG_OFFSET = 1000

    def _batch_halo(self, src: torch.Tensor, ward: int, plus: bool):
        """Exchange one batched halo face; ``None`` on a non-partitioned axis.

        ``src`` is ``[B,E,X,Y,Z,T]``.  The single-source ``matvec_plus`` /
        ``matvec_minus`` send one face and receive one face; this does the same
        with the leading batch axis included in the message, so one Sendrecv
        moves all B fields instead of B Sendrecv pairs.
        """
        if int(self.grid_size[ward]) == 1:
            return None
        index = [slice(None)] * src.ndim
        index[ward - 4] = 0 if plus else -1
        face = src[tuple(index)]
        partner = (self.rank_minus_list[ward] if plus
                   else self.rank_plus_list[ward])
        source = (self.rank_plus_list[ward] if plus
                  else self.rank_minus_list[ward])
        sendtag = ((self.rank_minus_list[ward] if plus else self.rank)
                   + self._BATCH_HALO_TAG_OFFSET)
        recvtag = ((self.rank if plus else self.rank_minus_list[ward])
                   + self._BATCH_HALO_TAG_OFFSET)
        send = face.cpu().contiguous().numpy()
        recv = np.zeros_like(send)
        # Sendrecv is already blocking; the single-source path records that a
        # Barrier here was redundant (OPT 2026-07-28).
        self.comm.Sendrecv(sendbuf=send, dest=partner, sendtag=sendtag,
                           recvbuf=recv, source=source, recvtag=recvtag)
        return torch.from_numpy(recv).to(device=src.device)

    def _batch_hop(self, ward: int, src: torch.Tensor, stencil: torch.Tensor,
                   plus: bool) -> torch.Tensor:
        dim = ward - 4
        shifted = _torch.roll(src, shifts=-1 if plus else 1, dims=dim)
        halo = self._batch_halo(src, ward, plus)
        if halo is not None:
            index = [slice(None)] * src.ndim
            index[dim] = -1 if plus else 0
            shifted[tuple(index)] = halo
        return _torch.einsum(
            "Eexyzt,bexyzt->bExyzt", stencil, shifted)

    def matvec_batch(self, src: torch.Tensor) -> torch.Tensor:
        """Apply the hopping term to independent ``[B,E,X,Y,Z,T]`` fields.

        Galerkin probes are independent along ``B``.  The contraction fuses
        them into the einsum batch dimension, and on a partitioned axis the
        halo exchange moves the whole face block in **one** Sendrecv (the
        message carries the leading batch axis), so the collective count is
        independent of B.
        """
        if src.ndim != 6:
            raise ValueError(
                "batch hopping source 应为 [B,E,X,Y,Z,T]，"
                f"得到 {tuple(src.shape)}")

        # BACKEND-DIVERGENCE (batch path): this fused batch einsum + single
        # Sendrecv per face is a Torch-only probe path; native CUDA/KUPL
        # builders evaluate the same mathematical probe with their own window/
        # patch kernels.  Results are only roundoff-equivalent, and the Torch
        # batch halo still stages faces through host NumPy.
        dtype = src.dtype
        device = src.device
        matrix = self.M_plus_list[0]
        work = src
        if work.dtype != matrix.dtype or work.device != matrix.device:
            work = work.to(dtype=matrix.dtype, device=matrix.device)
        dest = _torch.zeros_like(work)
        for ward in range(4):
            # Spacetime is always the final xyzt quartet, hence x..t map to
            # negative dimensions -4..-1 independently of the batch axis.
            dest += self._batch_hop(ward, work, self.M_plus_list[ward], True)
            dest += self._batch_hop(ward, work, self.M_minus_list[ward], False)
        return dest.to(dtype=dtype, device=device)


class sitting:
    """On-site (sitting) Wilson/Clover block ``D_sit = I + T``.

    A Clover term in ``[4, 3, 4, 3, x, y, z, t]`` layout is flattened to a
    pointwise ``[12, 12, x, y, z, t]`` matrix and receives the identity term
    here. For pure Wilson fermions the block is exactly the identity.
    """

    def __init__(self, clover_term: Optional[torch.Tensor] = None, clover_ee_inv: Optional[torch.Tensor] = None, clover_oo_inv: Optional[torch.Tensor] = None, support_parity: bool = False, parity_only: bool = False):
        self.M = torch.zeros([])
        self.clover_term = clover_term
        self.has_clover = clover_term is not None
        self.parity_only = bool(parity_only and support_parity)
        if self.has_clover:
            # Flatten spin-color into 12x12 pointwise matrices, then add the
            # Wilson identity contribution I.
            self.M = add_I(clover_term=self.clover_term).reshape(
                [12, 12]+list(self.clover_term.shape[-4:]))  # A = I + T
            if support_parity:
                self.M_e = torch.zeros([])
                self.M_o = torch.zeros([])
                _ = tools.oooxyzt2poooxyzt(input_array=self.M)
                self.M_e = _[0]
                self.M_o = _[1]
                if clover_ee_inv is None and clover_oo_inv is None:
                    # The Clover block is checkerboard diagonal, so inverting
                    # the two compact sectors is equivalent to inverting the
                    # full 12x12 field and avoids a second full-size peak.
                    # BACKEND-DIVERGENCE (inverse): Torch `inverse` is batched
                    # torch.linalg.inv on the 12x12 blocks; KUPL uses two 6x6
                    # partial-pivot Gauss-Jordan blocks and throws on singular;
                    # CUDA uses 12x12 no-pivot Gauss-Jordan with a runtime 6x6
                    # fast path.  Same mathematical inverse, c64 roundoff can
                    # differ (see _clover.py module comment).
                    self.M_e_inv = inverse(clover_term=self.M_e)
                    self.M_o_inv = inverse(clover_term=self.M_o)
                else:
                    self.M_e_inv = clover_ee_inv
                    self.M_o_inv = clover_oo_inv
                if self.parity_only:
                    self.M = None
                    self.clover_term = None

    def matvec(self, src: torch.Tensor) -> torch.Tensor:
        """Apply the pointwise sitting block to an ``[E,x,y,z,t]`` field."""
        # BUGFIX 2026-07-28: when clover_term is None (pure Wilson fermions),
        # the sitting operator acts as identity. Return src unchanged.
        if not self.has_clover:
            return src
        dtype = src.dtype
        device = src.device
        _dtype = self.M.dtype
        _device = self.M.device
        if dtype != _dtype or device != _device:
            src = src.to(dtype=_dtype, device=_device)
        return _torch.einsum(
            "EeXYZT, eXYZT->EXYZT", self.M, src).to(dtype=dtype, device=device)

    def matvec_batch(self, src: torch.Tensor) -> torch.Tensor:
        """Apply the local Wilson/Clover block to ``[B,E,X,Y,Z,T]``."""
        if src.ndim != 6:
            raise ValueError(
                "batch sitting source 应为 [B,E,X,Y,Z,T]，"
                f"得到 {tuple(src.shape)}")
        if not self.has_clover:
            return src
        dtype = src.dtype
        device = src.device
        work = src
        if work.dtype != self.M.dtype or work.device != self.M.device:
            work = work.to(dtype=self.M.dtype, device=self.M.device)
        return _torch.einsum(
            "EeXYZT,beXYZT->bEXYZT", self.M, work
        ).to(dtype=dtype, device=device)


class operator:
    """Full ``D = D_hop + D_sit`` Wilson/Clover operator.

    ``matvec`` accepts either canonical ``[4, 3, x, y, z, t]`` fields or
    flattened ``[12, x, y, z, t]`` fields. The eo/oe/ee/oo methods operate on
    compact parity blocks and are used for Schur-complement solves. When fine
    hopping/sitting data and orthogonal null vectors are supplied, construction
    instead materializes a Galerkin coarse operator on ``[E, X, Y, Z, T]``.
    """

    def __init__(self,  U: Optional[torch.Tensor] = None, clover_term: Optional[torch.Tensor] = None, clover_ee_inv: Optional[torch.Tensor] = None, clover_oo_inv: Optional[torch.Tensor] = None, fine_hopping: Optional[hopping] = None, fine_sitting: Optional[sitting] = None, local_ortho_null_vecs: Optional[torch.Tensor] = None, kappa: Optional[torch.Tensor] = torch.Tensor([0.1]), u_0: Optional[torch.Tensor] = torch.Tensor([1.0]), support_parity: bool = False, parity_only: bool = False, verbose: bool = True, boundary_phase=None, t_boundary=None):
        """Build a fine operator, or materialize coarse ``P^H D_fine P``.

        Coarse construction is selected only when ``fine_hopping``,
        ``fine_sitting``, and ``local_ortho_null_vecs`` are all provided.
        Partial coarse inputs leave an ordinary fine operator in place.

        ``boundary_phase`` (4 components, ``(x, y, z, t)``) and its
        ``t_boundary`` convenience alias select the global fermion boundary
        condition; ``None`` (the default) is fully periodic and reproduces the
        historical operator bit for bit.
        """
        self.hopping = hopping(U=U, kappa=kappa, u_0=u_0,
                               support_parity=support_parity,
                               parity_only=parity_only,
                               boundary_phase=boundary_phase,
                               t_boundary=t_boundary)
        self.boundary_phase = self.hopping.boundary_phase
        self.sitting = sitting(clover_term=clover_term,
                               clover_ee_inv=clover_ee_inv,
                               clover_oo_inv=clover_oo_inv,
                               support_parity=support_parity,
                               parity_only=parity_only)
        self.parity_only = self.hopping.parity_only
        self.verbose = verbose
        if fine_hopping is not None and fine_sitting is not None and local_ortho_null_vecs is not None:
            # BACKEND-DIVERGENCE (coarse Galerkin operator, 2026-12-18):
            # This Python branch probes P^H D P column by column (one
            # prolong -> fine matvec -> restrict per coarse basis column) and
            # stores the result as blocked stencils (sitting/hopping); it is
            # used only in full-field Torch hierarchies with coarsening factor 2
            # (see the fixed step=2 restriction below).
            # The native backends do something else:
            #   * CUDA: batched local-window builder in
            #     cpp/cuda/qcu/src/multigrid.cu, using 66-int local/parity params
            #     and windowed dslash, supporting non-2x mg_grid (subject to
            #     geometry divisibility; there is also a C++ tagged transition
            #     builder);
            #   * KUPL: overlap-patch builder in
            #     cpp/kupl/qcu/src/lattice_multigrid.cpp, same container
            #     semantics but multi-rank uses 1-coarse-block halo patches.
            # All three target P^H D P mathematically and share the same storage
            # convention (hnn/hdg/sit 33-tensor), but probing implementation,
            # summation order, and supported coarsening factors differ: do not
            # feed assets generated by the Torch builder to CUDA/KUPL solvers
            # (same-backend setup rule), and do not treat "Torch can build
            # non-2x2x2x2 grids" as a native capability. The parity (Schur) path
            # does not take this branch; LegacyMultigrid's _LazyGalerkinOperator
            # composes R S P per coarse matvec without materializing 33 tensors.
            # Restriction is the Hermitian adjoint of prolongation (R = P^H).
            # Probing each coarse basis column computes one column of
            # A_c = P^H D_fine P; the result is stored in the same
            # sitting-plus-nearest-neighbor hopping representation as D_fine.
            #
            # This blocked representation assumes a coarsening factor of two
            # on every axis (fine extent = 2 * coarse extent). Its fixed
            # step=2 reclassification is not generalized or validated for
            # other factors, so non-[2,2,2,2] coarsening is unsupported here.
            shape = local_ortho_null_vecs.shape  # EeXxYyZzTt
            coarse_shape = [shape[-8], shape[-6],
                            shape[-4], shape[-2]]  # XYZT
            coarse_dof = shape[0]  # E
            self.sitting.M = torch.zeros(
                size=[coarse_dof, coarse_dof]+coarse_shape, dtype=local_ortho_null_vecs.dtype, device=local_ortho_null_vecs.device)  # EEXYZT
            for ward in range(4):  # xyzt
                self.hopping.M_plus_list[ward] = torch.zeros_like(
                    self.sitting.M)
                self.hopping.M_minus_list[ward] = torch.zeros_like(
                    self.sitting.M)
            for e in range(coarse_dof):
                for ward in range(4):  # xyzt
                    # Probe the even coarse sublattice on this axis. Output on
                    # the same sublattice stays in sitting; output on the odd
                    # sublattice is a nearest-neighbor hopping block.
                    _src_c = torch.zeros_like(self.sitting.M[0])
                    _src_c[e][tools.slice_dim(ward=ward, start=0)] = 1.0
                    _src_f = tools.prolong(
                        local_ortho_null_vecs=local_ortho_null_vecs, coarse_vec=_src_c)
                    _dest_f_plus = fine_hopping.matvec_plus(
                        ward=ward, src=_src_f)
                    _dest_f_minus = fine_hopping.matvec_minus(
                        ward=ward, src=_src_f)
                    _dest_c_plus = tools.restrict(
                        local_ortho_null_vecs=local_ortho_null_vecs, fine_vec=_dest_f_plus)
                    _dest_c_minus = tools.restrict(
                        local_ortho_null_vecs=local_ortho_null_vecs, fine_vec=_dest_f_minus)
                    self.sitting.M[:, e][tools.slice_dim(dims_num=5,
                                                         ward=ward, start=0)] += _dest_c_plus[tools.slice_dim(dims_num=5, ward=ward, start=0)].clone()
                    self.sitting.M[:, e][tools.slice_dim(dims_num=5,
                                                         ward=ward, start=0)] += _dest_c_minus[tools.slice_dim(dims_num=5, ward=ward, start=0)].clone()
                    self.hopping.M_plus_list[ward][:, e][tools.slice_dim(dims_num=5,
                                                                         ward=ward, start=1)] = _dest_c_plus[tools.slice_dim(dims_num=5, ward=ward, start=1)].clone()
                    self.hopping.M_minus_list[ward][:, e][tools.slice_dim(dims_num=5,
                                                                          ward=ward, start=1)] = _dest_c_minus[tools.slice_dim(dims_num=5, ward=ward, start=1)].clone()
                    # Repeat for the odd coarse sublattice. Its same-sublattice
                    # output also belongs to sitting; cross-sublattice output
                    # supplies the remaining hopping directions.
                    _src_c = torch.zeros_like(self.sitting.M[0])
                    _src_c[e][tools.slice_dim(ward=ward, start=1)] = 1.0
                    _src_f = tools.prolong(
                        local_ortho_null_vecs=local_ortho_null_vecs, coarse_vec=_src_c)
                    _dest_f_plus = fine_hopping.matvec_plus(
                        ward=ward, src=_src_f)
                    _dest_f_minus = fine_hopping.matvec_minus(
                        ward=ward, src=_src_f)
                    _dest_c_plus = tools.restrict(
                        local_ortho_null_vecs=local_ortho_null_vecs, fine_vec=_dest_f_plus)
                    _dest_c_minus = tools.restrict(
                        local_ortho_null_vecs=local_ortho_null_vecs, fine_vec=_dest_f_minus)
                    self.sitting.M[:, e][tools.slice_dim(dims_num=5,
                                                         ward=ward, start=1)] += _dest_c_plus[tools.slice_dim(dims_num=5, ward=ward, start=1)].clone()
                    self.sitting.M[:, e][tools.slice_dim(dims_num=5,
                                                         ward=ward, start=1)] += _dest_c_minus[tools.slice_dim(dims_num=5, ward=ward, start=1)].clone()
                    self.hopping.M_plus_list[ward][:, e][tools.slice_dim(dims_num=5,
                                                                         ward=ward, start=0)] = _dest_c_plus[tools.slice_dim(dims_num=5, ward=ward, start=0)].clone()
                    self.hopping.M_minus_list[ward][:, e][tools.slice_dim(dims_num=5,
                                                                          ward=ward, start=0)] = _dest_c_minus[tools.slice_dim(dims_num=5, ward=ward, start=0)].clone()
                # The fine sitting term contributes to coarse on-site blocks
                # for every coarse basis vector, independently of direction.
                _src_c = torch.zeros_like(self.sitting.M[0])
                _src_c[e] = 1.0
                _src_f = tools.prolong(
                    local_ortho_null_vecs=local_ortho_null_vecs, coarse_vec=_src_c)
                _dest_f = fine_sitting.matvec(src=_src_f)
                _dest_c = tools.restrict(
                    local_ortho_null_vecs=local_ortho_null_vecs, fine_vec=_dest_f)
                self.sitting.M[:, e] += _dest_c.clone()
            # The coarse sitting block was just materialized into
            # ``self.sitting.M``.  ``sitting.matvec`` short-circuits to the
            # identity when ``has_clover`` is false, which is exactly the state
            # of a Galerkin operator built with clover_term=None - so without
            # this flag the entire on-site P^H D_sit P contribution (and the
            # same-sublattice hopping probe) is silently dropped.
            self.sitting.has_clover = True

    def matvec(self, src: torch.Tensor) -> torch.Tensor:
        """Apply ``D = D_hop + D_sit`` without changing the input layout."""
        # Heuristic: detect [spin=4, color=3, ...] layout vs [12, ...] (flattened spin×color).
        # This is safe because spin=4 and color=3 are physical constants in lattice QCD,
        # and spacetime dimensions are even (needed for parity splitting), so coarse-grid
        # DOF values (12, 24, ...) will never match the (4, 3) signature.
        # A canonical full field is [spin=4, color=3, x, y, z, t] -- six
        # dimensions.  The old test used only the first two extents, which is
        # ambiguous for a coarse operator whose dof E=4 and whose first coarse
        # extent is 3 (e.g. a 6^3x12 lattice coarsened to [4,3,3,3,6]): the
        # coarse field was reshaped to [12,...] and the stencil einsum then
        # failed with "the number of subscripts (5) does not match the number
        # of dimensions (4)".  Requiring ndim==6 removes the ambiguity.
        canonical = (src.ndim == 6 and src.shape[0] == 4
                     and src.shape[1] == 3)
        flat = src.reshape([12] + list(src.shape)[2:]) if canonical else src
        if self.parity_only:
            dest = self.matvec_all(flat)
            return dest.reshape([4, 3] + list(src.shape)[2:]) if canonical else dest
        if canonical:
            return (self.hopping.matvec(src=flat) + self.sitting.matvec(src=flat)).reshape([4, 3]+list(src.shape)[2:])
        else:
            return self.hopping.matvec(src=src)+self.sitting.matvec(src=src)

    def matvec_batch(self, src: torch.Tensor) -> torch.Tensor:
        """Apply the full operator to batched flattened or spin/color fields."""
        if self.parity_only:
            return _torch.stack([self.matvec(item) for item in src], dim=0)
        if src.ndim == 7 and src.shape[1] == 4 and src.shape[2] == 3:
            flat = src.reshape([src.shape[0], 12] + list(src.shape)[3:])
            dest = (self.hopping.matvec_batch(src=flat) +
                    self.sitting.matvec_batch(src=flat))
            return dest.reshape([src.shape[0], 4, 3] + list(src.shape)[3:])
        if src.ndim != 6:
            raise ValueError(
                "batch dslash source 应为 [B,E,X,Y,Z,T] 或 "
                f"[B,4,3,X,Y,Z,T]，得到 {tuple(src.shape)}")
        return (self.hopping.matvec_batch(src=src) +
                self.sitting.matvec_batch(src=src))

    batch_apply = matvec_batch

    def matvec_eo(self, src_o: torch.Tensor) -> torch.Tensor:
        """Apply ``D_eo``: even destination from a compact odd source block."""
        dest_e = torch.zeros_like(src_o)
        for ward in range(4):
            # OPT 2026-07-28: MPI halo exchange is only needed when grid_size > 1.
            # The original condition forced MPI communication even for single-process
            # directions. Halo exchange is purely about process boundaries.
            if self.hopping.grid_size[ward] != 1:
                src_head4send = src_o[tools.slice_dim(
                    dims_num=5, ward=ward, point=0)].cpu().contiguous().numpy()
                src_tail4recv = np.zeros_like(src_head4send)
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                self.hopping.comm.Sendrecv(sendbuf=src_head4send, dest=self.hopping.rank_minus_list[ward], sendtag=self.hopping.rank_minus_list[ward],
                                           recvbuf=src_tail4recv, source=self.hopping.rank_plus_list[ward], recvtag=self.hopping.rank)
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                src_tail = torch.from_numpy(src_tail4recv).to(
                    device=src_o.device)
                src_tail4send = src_o[tools.slice_dim(
                    dims_num=5, ward=ward, point=-1)].cpu().contiguous().numpy()
                src_head4recv = np.zeros_like(src_tail4send)
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                self.hopping.comm.Sendrecv(sendbuf=src_tail4send, dest=self.hopping.rank_plus_list[ward], sendtag=self.hopping.rank,
                                           recvbuf=src_head4recv, source=self.hopping.rank_minus_list[ward], recvtag=self.hopping.rank_minus_list[ward])
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                src_head = torch.from_numpy(src_head4recv).to(
                    device=src_o.device)
            else:
                src_tail = None
                src_head = None
            dest_e += give_wilson_plus(ward=ward,
                                              src=src_o, hopping=self.hopping.M_e_plus_list[ward], parity=1 if ward == 3 else None, src_tail=src_tail)
            dest_e += give_wilson_minus(ward=ward,
                                               src=src_o, hopping=self.hopping.M_e_minus_list[ward], parity=1 if ward == 3 else None, src_head=src_head)
        return dest_e

    def matvec_oe(self, src_e: torch.Tensor) -> torch.Tensor:
        """Apply ``D_oe``: odd destination from a compact even source block."""
        dest_o = torch.zeros_like(src_e)
        for ward in range(4):
            # OPT 2026-07-28: MPI halo exchange is only needed when grid_size > 1.
            # The original condition forced MPI communication even for single-process
            # directions. Halo exchange is purely about process boundaries.
            if self.hopping.grid_size[ward] != 1:
                src_head4send = src_e[tools.slice_dim(
                    dims_num=5, ward=ward, point=0)].cpu().contiguous().numpy()
                src_tail4recv = np.zeros_like(src_head4send)
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                self.hopping.comm.Sendrecv(sendbuf=src_head4send, dest=self.hopping.rank_minus_list[ward], sendtag=self.hopping.rank_minus_list[ward],
                                           recvbuf=src_tail4recv, source=self.hopping.rank_plus_list[ward], recvtag=self.hopping.rank)
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                src_tail = torch.from_numpy(src_tail4recv).to(
                    device=src_e.device)
                src_tail4send = src_e[tools.slice_dim(
                    dims_num=5, ward=ward, point=-1)].cpu().contiguous().numpy()
                src_head4recv = np.zeros_like(src_tail4send)
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                self.hopping.comm.Sendrecv(sendbuf=src_tail4send, dest=self.hopping.rank_plus_list[ward], sendtag=self.hopping.rank,
                                           recvbuf=src_head4recv, source=self.hopping.rank_minus_list[ward], recvtag=self.hopping.rank_minus_list[ward])
                # OPT: removed redundant Barrier() — Sendrecv is already blocking (2026-07-28)
                src_head = torch.from_numpy(src_head4recv).to(
                    device=src_e.device)
            else:
                src_tail = None
                src_head = None
            dest_o += give_wilson_plus(ward=ward,
                                              src=src_e, hopping=self.hopping.M_o_plus_list[ward], parity=0 if ward == 3 else None, src_tail=src_tail)
            dest_o += give_wilson_minus(ward=ward,
                                               src=src_e, hopping=self.hopping.M_o_minus_list[ward], parity=0 if ward == 3 else None, src_head=src_head)
        return dest_o

    def matvec_ee(self, src_e: torch.Tensor) -> torch.Tensor:
        """Apply the even-even sitting block; it never needs a halo exchange."""
        # BUGFIX 2026-07-28: when clover_term is None (pure Wilson),
        # sitting = I, so M_e * src_e = src_e (identity).
        if not self.sitting.has_clover:
            return src_e
        return _torch.einsum(
            "EeXYZT, eXYZT->EXYZT", self.sitting.M_e, src_e)

    def matvec_oo(self, src_o: torch.Tensor) -> torch.Tensor:
        """Apply the odd-odd sitting block; it never needs a halo exchange."""
        if not self.sitting.has_clover:
            return src_o
        return _torch.einsum(
            "EeXYZT, eXYZT->EXYZT", self.sitting.M_o, src_o)

    def matvec_ee_inv(self, src_e: torch.Tensor) -> torch.Tensor:
        """Apply the cached inverse of the pointwise even-even block."""
        if not self.sitting.has_clover:
            return src_e
        return _torch.einsum(
            "EeXYZT, eXYZT->EXYZT", self.sitting.M_e_inv, src_e)

    def matvec_oo_inv(self, src_o: torch.Tensor) -> torch.Tensor:
        """Apply the cached inverse of the pointwise odd-odd block."""
        if not self.sitting.has_clover:
            return src_o
        return _torch.einsum(
            "EeXYZT, eXYZT->EXYZT", self.sitting.M_o_inv, src_o)

    def matvec_parity(self, src_o: torch.Tensor) -> torch.Tensor:
        """Apply the odd-sector Schur complement of the full Dirac operator.

        For ``D = [[D_ee, D_eo], [D_oe, D_oo]]``, eliminating the even field
        gives ``S_o = D_oo - D_oe D_ee^-1 D_eo``. This maps a compact odd
        source ``[12, x, y, z, t // 2]`` to a compact odd destination; the
        eo/oe steps perform any MPI halo exchange required by their hopping.
        """
        # BACKEND-DIVERGENCE (Schur application, 2026-12-18):
        # Formula is identical to CUDA lattice_clover_bistabcg.h (run_eo ->
        # run_oe -> clover_dslash_oo.give_with_subtract) and KUPL
        # lattice_solver.cpp (apply_schur / solve_compact_bistabcg); all are
        # odd-Schur MATPC. But each Torch call does three matrix-free hoppings
        # (eo/oe/inv/oo) plus one pointwise M_e_inv multiply (precomputed with
        # torch.linalg.inv): namely
        #   S psi = M_oo psi - M_oe M_ee^{-1} M_eo psi
        # Single-rank c64 CUDA folds A_ee^{-1} into the Wilson kernel (c128 does
        # not), KUPL has a dedicated compact Schur path; meanwhile Torch M_e_inv
        # is a full 12x12 inverse (complex batched inv), KUPL uses two 6x6 block
        # partial-pivot eliminations, and CUDA uses unpivoted 12x12 Gauss-Jordan
        # (with a runtime 6x6 fast path). Thus matvec output roundoff differs for
        # identical input; compare S*v across backends by relative difference
        # (c64 ~1e-7, c128 ~1e-15). Also note: the compact time axis here is
        # t//2 and parity is based on global coordinates; odd local extent on a
        # decomposed axis misaligns parity across ranks (see the fail-closed
        # check in hopping.__init__).
        return self.matvec_oo(src_o=src_o)-self.matvec_oe(src_e=self.matvec_ee_inv(src_e=self.matvec_eo(src_o=src_o)))

    # ------------------------------------------------------------------
    # Batched parity (Schur) kernels.  The compact fields carry a leading
    # batch axis: ``[B, 12, X, Y, Z, T//2]``.  The hopping halo moves the
    # whole face block in one Sendrecv per direction, exactly like the
    # full-field ``matvec_batch``; the time-direction parity mask broadcasts
    # over the batch axis.
    # ------------------------------------------------------------------
    _PARITY_BATCH_TAG_OFFSET = 2000

    def _parity_batch_halo(self, src: torch.Tensor, ward: int, plus: bool):
        if int(self.hopping.grid_size[ward]) == 1:
            return None
        index = [slice(None)] * src.ndim
        index[ward - 4] = 0 if plus else -1
        face = src[tuple(index)]
        partner = (self.hopping.rank_minus_list[ward] if plus
                   else self.hopping.rank_plus_list[ward])
        source = (self.hopping.rank_plus_list[ward] if plus
                  else self.hopping.rank_minus_list[ward])
        sendtag = ((self.hopping.rank_minus_list[ward] if plus
                    else self.hopping.rank)
                   + self._PARITY_BATCH_TAG_OFFSET)
        recvtag = ((self.hopping.rank if plus
                    else self.hopping.rank_minus_list[ward])
                   + self._PARITY_BATCH_TAG_OFFSET)
        send = face.cpu().contiguous().numpy()
        recv = np.zeros_like(send)
        self.hopping.comm.Sendrecv(sendbuf=send, dest=partner,
                                   sendtag=sendtag, recvbuf=recv,
                                   source=source, recvtag=recvtag)
        return torch.from_numpy(recv).to(device=src.device)

    def _parity_batch_hop(self, src: torch.Tensor, ward: int,
                          stencil: torch.Tensor, plus: bool,
                          parity: Optional[int]):
        dim = ward - 4
        shifted = _torch.roll(src, shifts=-1 if plus else 1, dims=dim)
        halo = self._parity_batch_halo(src, ward, plus)
        if halo is not None:
            index = [slice(None)] * src.ndim
            index[dim] = -1 if plus else 0
            shifted[tuple(index)] = halo
        if parity is not None:
            # The time-hop mask is direction-dependent: ``give_wilson_plus``
            # keeps even sites for parity=1 (odd for parity=0), while
            # ``give_wilson_minus`` keeps the opposite.  Using the plus rule
            # for both left a 0.69 error in the minus t-hop.
            if plus:
                mask_eo = 0 if parity == 1 else 1
            else:
                mask_eo = 1 if parity == 1 else 0
            mask = tools.give_eo_mask(oootzy_t_p=src, eo=mask_eo)
            shifted[..., mask] = src[..., mask]
        return _torch.einsum("Eexyzt,bexyzt->bExyzt", stencil, shifted)

    def _sitting_batch(self, matrix, src: torch.Tensor) -> torch.Tensor:
        if matrix is None or not self.sitting.has_clover:
            return src
        return _torch.einsum("EeXYZT,beXYZT->bEXYZT", matrix, src)

    def matvec_eo_batch(self, src_o: torch.Tensor) -> torch.Tensor:
        dest = _torch.zeros_like(src_o)
        for ward in range(4):
            dest += self._parity_batch_hop(
                src_o, ward, self.hopping.M_e_plus_list[ward], True,
                1 if ward == 3 else None)
            dest += self._parity_batch_hop(
                src_o, ward, self.hopping.M_e_minus_list[ward], False,
                1 if ward == 3 else None)
        return dest

    def matvec_oe_batch(self, src_e: torch.Tensor) -> torch.Tensor:
        dest = _torch.zeros_like(src_e)
        for ward in range(4):
            dest += self._parity_batch_hop(
                src_e, ward, self.hopping.M_o_plus_list[ward], True,
                0 if ward == 3 else None)
            dest += self._parity_batch_hop(
                src_e, ward, self.hopping.M_o_minus_list[ward], False,
                0 if ward == 3 else None)
        return dest

    def matvec_ee_batch(self, src_e: torch.Tensor) -> torch.Tensor:
        return self._sitting_batch(self.sitting.M_e, src_e)

    def matvec_oo_batch(self, src_o: torch.Tensor) -> torch.Tensor:
        return self._sitting_batch(self.sitting.M_o, src_o)

    def matvec_ee_inv_batch(self, src_e: torch.Tensor) -> torch.Tensor:
        return self._sitting_batch(self.sitting.M_e_inv, src_e)

    def matvec_oo_inv_batch(self, src_o: torch.Tensor) -> torch.Tensor:
        return self._sitting_batch(self.sitting.M_o_inv, src_o)

    def matvec_parity_batch(self, src_o: torch.Tensor) -> torch.Tensor:
        """Batched odd Schur complement on ``[B,12,X,Y,Z,T//2]`` fields."""
        return self.matvec_oo_batch(src_o=src_o) - self.matvec_oe_batch(
            src_e=self.matvec_ee_inv_batch(src_e=self.matvec_eo_batch(
                src_o=src_o)))

    def give_b_parity_batch(self, b_e: torch.Tensor,
                            b_o: torch.Tensor) -> torch.Tensor:
        return -self.matvec_oe_batch(
            src_e=self.matvec_ee_inv_batch(src_e=b_e)) + b_o

    def give_x_e_batch(self, b_e: torch.Tensor,
                       x_o: torch.Tensor) -> torch.Tensor:
        return self.matvec_ee_inv_batch(
            src_e=b_e - self.matvec_eo_batch(src_o=x_o))

    def matvec_parity4fermion(self, fermion_in_o: torch.Tensor) -> torch.Tensor:
        """Apply the odd Schur complement to ``[4, 3, x, y, z, t // 2]``."""
        return self.matvec_parity(src_o=fermion_in_o.reshape([12]+list(fermion_in_o.shape)[2:])).reshape(fermion_in_o.shape)

    def give_b_parity(self, b_e: torch.Tensor, b_o: torch.Tensor) -> torch.Tensor:
        """Form the Schur right-hand side ``b_o - D_oe D_ee^-1 b_e``."""
        return -self.matvec_oe(src_e=self.matvec_ee_inv(src_e=b_e))+b_o

    def give_b_parity4fermion(self, fermion_in_e: torch.Tensor, fermion_in_o: torch.Tensor) -> torch.Tensor:
        return self.give_b_parity(b_e=fermion_in_e.reshape([12]+list(fermion_in_e.shape)[2:]), b_o=fermion_in_o.reshape([12]+list(fermion_in_o.shape)[2:])).reshape(fermion_in_e.shape)

    def give_x_e(self, b_e: torch.Tensor, x_o: torch.Tensor) -> torch.Tensor:
        """Recover ``x_e = D_ee^-1 (b_e - D_eo x_o)`` after an odd solve."""
        return self.matvec_ee_inv(src_e=(b_e-self.matvec_eo(src_o=x_o)))

    def give_x_e4fermion(self, fermion_in_e: torch.Tensor, fermion_out_o: torch.Tensor) -> torch.Tensor:
        return self.give_x_e(b_e=fermion_in_e.reshape([12]+list(fermion_in_e.shape)[2:]), x_o=fermion_out_o.reshape([12]+list(fermion_out_o.shape)[2:])).reshape(fermion_in_e.shape)

    def matvec_eeo(self, src_e: torch.Tensor, src_o: torch.Tensor) -> torch.Tensor:
        """Apply ``D_ee x_e + D_eo x_o`` (the even output block)."""
        return self.matvec_eo(src_o=src_o)+self.matvec_ee(src_e=src_e)

    def matvec_oeo(self, src_e: torch.Tensor, src_o: torch.Tensor) -> torch.Tensor:
        """Apply ``D_oe x_e + D_oo x_o`` (the odd output block)."""
        return self.matvec_oe(src_e=src_e)+self.matvec_oo(src_o=src_o)

    def matvec_all(self, src: torch.Tensor) -> torch.Tensor:
        """Apply the full operator through the compact even/odd decomposition."""
        src_eo = tools.oooxyzt2poooxyzt(input_array=src)
        src_e = src_eo[0]
        src_o = src_eo[1]
        dest_e = self.matvec_eeo(src_e=src_e, src_o=src_o)
        dest_o = self.matvec_oeo(src_e=src_e, src_o=src_o)
        return tools.poooxyzt2oooxyzt(input_array=torch.stack([dest_e, dest_o], dim=0))
