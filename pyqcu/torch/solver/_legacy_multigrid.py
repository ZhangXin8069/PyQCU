# [PASS-v20261220]
"""Torch Legacy-MultiGrid hierarchy.

The hierarchy owns per-level null vectors, Galerkin coarse operators, and the
V-cycle machinery used by its outer solver.  Without cached assets the
parity/Schur path composes a lazy ``R A P`` operator; with ``coarse_assets``
both the full-field and compact-parity paths consume the same shared 33-tensor
``lonv/hnn/hdg/sit`` cache format.  The default outer solver is BiCGStab plus
periodic additive coarse correction with an adaptive correction gate (not
FGMRES(10) plus MR V-cycle; see BACKEND-DIVERGENCE below).
``support_parity=True`` works on the compact odd-Schur field
``[12, X, Y, Z, T/2]`` and reconstructs the full solution.  The Legacy
hierarchy is the production default; Strict is opt-in.
"""
# BACKEND-DIVERGENCE (CUDA-qcu / KUPL-qcu; the easiest place for numerical
# mismatch):
# Torch LegacyMultigrid shares the mathematical target with native CUDA/KUPL
# Legacy-MG (Galerkin coarse correction, block-local orthonormal null basis,
# 33-point coarse stencil, FGMRES/BiCGStab/CA-GCR class outer solvers), but
# the default control flow and some builders are not the same implementation:
#   1. Outer solver: this class still defaults to ``outer_solver="bicgstab"``
#      (BiCGStab + periodic additive coarse correction + adaptive gate;
#      ``outer="ca-gcr"`` mirrors CUDA ``_MG_MODE_CA_GCR_``; ``outer="fgmres"``
#      now provides right-preconditioned FGMRES(10) with MR pre/post-smoothed
#      V-cycle preconditioning, matching the native production default when
#      requested).  ``mu_pre`` defaults to 0 and ``mu_post`` defaults to 20 for
#      FGMRES(10) and 0 for the historical BiCGStab/CA-GCR paths; the native
#      zero-word default is FGMRES(10)|MR|post20 and mu_pre=0.
#      Iteration counts are not comparable across algorithms or backends; use
#      independent true residuals and solution differences.
#   2. Coarse operator: without cached assets the parity path uses
#      ``_LazyGalerkinOperator`` (matrix-free R S P on every coarse matvec).
#      With ``coarse_assets`` both full-field and parity paths consume the
#      shared 33-tensor ``lonv/hnn/hdg/sit`` cache via
#      ``_CachedLegacyCoarseOperator``; the native wide-stencil kernel has a
#      different summation order, so arrays are mathematically equivalent but
#      not bitwise identical.
#   3. Null vectors: the default builder is ``tools.give_null_vecs``
#      (per-column random inverse iteration), while native CUDA/KUPL defaults
#      to ``block-subspace/1`` (per-column S x = v followed by per-block two-pass
#      MGS CGS2).  Resulting bases differ; do not compare lonv arrays or expect
#      identical coarse spaces across backends.
#   4. Default parameters and stopping: Torch defaults to
#      ``coarse_tol=1e-4, coarse_max_iter=200, adaptive_correction=True,
#      deflate=False``; native production typically uses
#      ``coarse_max_iter=8, coarse_tol_factor=1e9, mu_pre=0, mu_post=20,
#      FGMRES(10), deflate=1``.  The Torch adaptive gate is not the native
#      FGMRES-GATE.
#   5. Mixed precision: this class does not implement
#      ``PYQCU_MG_COARSE_C64``/``PYQCU_MG_FINE64`` mirrors (see ``_mixed_mg.py``
#      and ``_two_stage.py`` for separate tools), so it cannot replace a native
#      mixed-hierarchy solve.
#   6. With ``with_cuda_qcu=True`` (clover_ee_inv/clover_oo_inv supplied),
#      level-0 matvec calls ``applyCloverBistabCgDslashQcu``, level-1 coarse
#      matvec calls ``applyMultigridCoarseDslashQcu``, transfers call
#      ``applyMultigridRestrictQcu``/``applyMultigridProLongQcu``, and the
#      null-vector inner solve calls ``applyCloverBistabCgQcu``; the numerics
#      then follow the native CUDA kernels while the outer loop remains this
#      class's control flow.
# To diagnose a Torch vs CUDA/KUPL mismatch: first verify whether outer,
# smoother, cache source, and coarse representation agree; then fix gauge,
# source, kappa/csw, boundary phase, dtype and atol and compare independent
# true residuals and solution relative differences.
from __future__ import annotations

from pathlib import Path
from math import prod
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import pyqcu.cann as _torch
from pyqcu import tools
from pyqcu.torch import dslash
from pyqcu.torch.tools._multigrid import (
    load_legacy_mg_assets, prolong_batch, restrict_batch)
from pyqcu.torch.tools import _mpi_roll, norm_many, vdot_many
import mpi4py.MPI as MPI
from time import perf_counter
from pyqcu._multigrid_warnings import warn_excessive_multigrid_levels


torch = _torch.torch


class _LazyCudaBinding:
    """Load a CUDA binding only when the accelerated path is first used."""

    def __init__(self, name: str):
        self._name = name
        self._module = None

    def _load(self):
        if self._module is None:
            from pyqcu.cuda import define, qcu

            self._module = qcu if self._name == "qcu" else define
        return self._module

    def __getattr__(self, name: str):
        return getattr(self._load(), name)


qcu = _LazyCudaBinding("qcu")
define = _LazyCudaBinding("define")


class _CachedLegacyCoarseOperator:
    """Torch action of a cached 33-tensor Legacy coarse operator."""

    def __init__(self, hop_nn: torch.Tensor, hop_diag: torch.Tensor,
                 sitting: torch.Tensor, *, comm, process_grid: Sequence[int],
                 local_extents: Sequence[int]):
        self.hop_nn = hop_nn
        self.hop_diag = hop_diag
        self.sitting = SimpleNamespace(M=sitting)
        self.comm = comm
        self.process_grid = tuple(int(value) for value in process_grid)
        self.local_extents = tuple(int(value) for value in local_extents)
        self.hopping = SimpleNamespace(
            M_plus_list=[hop_nn[0, direction] for direction in range(4)],
            M_minus_list=[hop_nn[1, direction] for direction in range(4)],
        )

    def matvec(self, src: torch.Tensor) -> torch.Tensor:
        with _mpi_roll.distributed_roll(
                self.comm, self.process_grid, self.local_extents):
            return tools.apply_stencil(
                self.hop_nn, self.hop_diag, self.sitting.M, src)

    def matvec_batch(self, src: torch.Tensor) -> torch.Tensor:
        with _mpi_roll.distributed_roll(
                self.comm, self.process_grid, self.local_extents):
            return tools.apply_stencil(
                self.hop_nn, self.hop_diag, self.sitting.M, src)


class _LazyGalerkinOperator:
    """Lazy coarse operator ``A_c = R A_fine P`` for a parity hierarchy.

    The full-field hierarchy stores its Galerkin operator as hopping+sitting
    blocks.  The odd Schur complement ``S = D_oo - D_oe D_ee^-1 D_eo`` is not
    of that form, so the level-1 operator applies ``S`` through the compact
    basis (prolong, one fine ``matvec_parity``, restrict); deeper levels use
    the previous lazy operator's ``matvec`` in the same composition.  It is the
    correctness-first form (one coarse application costs one fine-level
    matvec); a stored 33-stencil is the performance follow-up.
    """

    def __init__(self, fine_matvec: Any, null_vectors: Any, *,
                 fine_dtype: Any, fine_device: Any,
                 fine_matvec_batch: Any = None):
        self.fine_matvec = fine_matvec
        self.fine_matvec_batch = (
            fine_matvec_batch if fine_matvec_batch is not None
            else fine_matvec)
        self.null_vectors = null_vectors
        self.fine_dtype = fine_dtype
        self.fine_device = fine_device

    def matvec(self, coarse_vec: Any) -> Any:
        fine = tools.prolong(
            local_ortho_null_vecs=self.null_vectors,
            coarse_vec=coarse_vec).to(dtype=self.fine_dtype,
                                      device=self.fine_device)
        image = self.fine_matvec(fine)
        return tools.restrict(
            local_ortho_null_vecs=self.null_vectors,
            fine_vec=image.to(dtype=self.null_vectors.dtype))

    def matvec_batch(self, coarse_vec: Any) -> Any:
        fine = prolong_batch(
            local_ortho_null_vecs=self.null_vectors,
            coarse_vec=coarse_vec).to(dtype=self.fine_dtype,
                                      device=self.fine_device)
        image = self.fine_matvec_batch(fine)
        return restrict_batch(
            local_ortho_null_vecs=self.null_vectors,
            fine_vec=image.to(dtype=self.null_vectors.dtype))


class LegacyMultigrid:
    """Adaptive 33-stencil Legacy multigrid hierarchy.

    The outer solver defaults to BiCGStab plus periodic coarse-grid
    correction: ``cycle(level=0)`` runs BiCGStab at the finest level and
    every ``num_restart`` steps tries ``x += P A_c^{-1} R r``; a correction
    is accepted only when the recomputed residual decreases.  ``outer_solver``
    also accepts ``"ca-gcr"`` (block GCR) and ``"fgmres"`` (right-preconditioned
    FGMRES(10) with the MR-smoothed V-cycle as right preconditioner).

    The default BiCGStab path is a short-recurrence outer solver: after an
    accepted coarse correction the BiCGStab recurrence resets.  Do not infer
    native CUDA/KUPL multigrid gains from Torch BiCGStab iteration counts; use
    matching outer solvers and compare independent true residuals.

    CG is intentionally rejected for the outer solve: the Clover Schur
    complement ``S`` is gamma5-Hermitian but indefinite
    (``eig(gamma5 S) in [-1.040, +1.041]`` measured on 2x2x2x4 odd vectors),
    so ``<p, A p>`` changes sign and CG diverges.  The FGMRES path uses the
    native-style MR recurrence ``alpha = <A r, r> / <A r, A r>`` inside the
    V-cycle preconditioner; the parity path also supports shared 33-tensor
    cached coarse assets when supplied through ``coarse_assets``.
    """

    variant = "legacy"

    def __init__(self, dtype_list: List[torch.dtype], device_list: List[torch.device],  U: torch.Tensor, clover_term: torch.Tensor, kappa: Optional[torch.Tensor] = torch.Tensor([0.1]), u_0: Optional[torch.Tensor] = torch.Tensor([1.0]), clover_ee_inv: Optional[torch.Tensor] = None, clover_oo_inv: Optional[torch.Tensor] = None, min_size: int = 4, max_level: int = 4, mg_grid_size: List[int] = [2, 2, 2, 2], num_convergence_sample: int = 50, dof_list: List[int] = [12, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24], tol: float = 1e-6, max_iter: int = 1000, num_restart: int = 5, root: int = 0, support_parity: bool = False, verbose: bool = True, seed: Optional[int] = None, coarse_assets: Optional[Sequence[Union[str, Path, Mapping[str, Any]]]] = None, coarse_tol: float = 1e-4, coarse_max_iter: int = 200, deflate: bool = False, adaptive_correction: bool = True, correction_calibration: int = 30, correction_window: int = 12, process_grid: Optional[Sequence[int]] = None, outer_solver: str = "bicgstab", ca_gcr_block_dim: int = 4, boundary_phase=None, t_boundary=None, mu_pre: Optional[int] = None, mu_post: Optional[int] = None):
        """Adaptive multigrid V-cycle solver.

        seed: optional deterministic seed; when given, initial b/x0 use an
            independent local Generator so parallel instances do not race on
            the global RNG.  ``None`` keeps historical global-RNG behavior.
        coarse_assets: one HDF5 path or loaded asset mapping per coarse
            transition.  Both full-field and parity paths consume the shared
            native-style ``lonv/hnn/hdg/sit`` 33-tensor cache rather than
            building a second hierarchy.
        outer_solver: ``"bicgstab"`` (default historical path, unchanged),
            ``"ca-gcr"`` (CUDA ``_MG_MODE_CA_GCR_``-aligned block GCR), or
            ``"fgmres"`` (FGMRES(10) + MR-smoothed V-cycle, native default
            when selected).
        mu_pre / mu_post: MR smoothing steps in the V-cycle preconditioner.
            ``None`` selects 0 / (20 when outer is fgmres else 0).
        ca_gcr_block_dim: power-basis direction count per CA-GCR block
            (CUDA uses 4).
        """
        # BACKEND-DIVERGENCE (see module header): the default outer remains
        # BiCGStab + periodic additive correction + adaptive gate; ``fgmres``
        # and ``ca-gcr`` are explicit alternatives.  Null vectors still come
        # from per-column inverse iteration unless cached assets are supplied.
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        outer_name = str(outer_solver).strip().lower().replace("_", "-")
        if outer_name in {"bicgstab", "bistabcg", "bicgstab-default"}:
            outer_name = "bicgstab"
        elif outer_name in {"ca-gcr", "cagcr", "gcr"}:
            outer_name = "ca-gcr"
        elif outer_name in {"fgmres", "gmres"}:
            outer_name = "fgmres"
        else:
            raise ValueError(
                "outer_solver must be 'bicgstab', 'ca-gcr' or 'fgmres', got "
                f"{outer_solver!r}.  CG is not an option: the Clover Schur "
                "complement is gamma5-Hermitian but indefinite, so CG "
                "diverges (measured eig(gamma5 S) in [-1.24, +1.24]).")
        self.outer_solver = outer_name
        self.ca_gcr_block_dim = int(ca_gcr_block_dim)
        # Native apply_mg_prec semantics: negative or unset pre-smoothing is
        # zero; the zero-word native default for FGMRES(10) uses mu_pre=0 and
        # mu_post=20.  Preserve the historical zero-smoothing V-cycle for
        # BiCGStab/CA-GCR unless the caller supplies explicit counts.
        if mu_pre is None:
            mu_pre = 0
        if mu_post is None:
            mu_post = 20 if self.outer_solver == "fgmres" else 0
        self.mu_pre = max(0, int(mu_pre))
        self.mu_post = max(0, int(mu_post))
        # Global fermion boundary condition.  The level-0 operator must carry
        # it explicitly: dslash.operator defaults to fully periodic, which is a
        # *different* operator near the t-boundary (measured 0.157 relative
        # difference on a 4^4x8 random field -- the production t anti-periodic
        # solve would otherwise converge to the wrong operator).  Coarse
        # operators inherit the phase through the fine hopping/sitting
        # stencils, so only the level-0 build needs the argument.
        self.boundary_phase = boundary_phase
        self.t_boundary = t_boundary
        if self.ca_gcr_block_dim < 1:
            raise ValueError("ca_gcr_block_dim must be >= 1")
        self.process_grid = tuple(
            int(value) for value in (
                tools.give_grid_size() if process_grid is None else process_grid))
        if len(self.process_grid) != 4 or any(
                value <= 0 for value in self.process_grid):
            raise ValueError("process_grid must contain four positive integers")
        if int(prod(self.process_grid)) != int(
                self.comm.Get_size()):
            raise ValueError(
                f"process_grid {self.process_grid} does not match MPI size "
                f"{self.comm.Get_size()}")
        self.lat_size = list(U.shape[-4:])  # xyzt
        self.min_size = min_size
        self.max_level = max_level
        self.kappa = kappa if kappa is not None else torch.Tensor([0.1])
        self.clover_ee_inv = clover_ee_inv
        self.clover_oo_inv = clover_oo_inv
        self.mass = (1/self.kappa - 8)/2  # just for plot......
        self.u_0 = u_0
        self.tol = tol
        self.max_iter = max_iter
        self.num_restart = num_restart
        self.coarse_tol = float(coarse_tol)
        self.coarse_max_iter = int(coarse_max_iter)
        self.deflate = bool(deflate)
        self.adaptive_correction = bool(adaptive_correction)
        self.correction_calibration = max(0, int(correction_calibration))
        self.correction_window = max(1, int(correction_window))
        self.coarse_assets: List[Union[str, Path, Mapping[str, Any]]] = (
            list(coarse_assets) if coarse_assets is not None else [])
        self.root = root
        self.with_cuda_qcu = True if self.clover_ee_inv is not None and self.clover_oo_inv is not None else False
        self.support_parity = support_parity
        self.verbose = verbose
        # Build grid list
        self.lat_size_list = []
        self.mg_grid_size = mg_grid_size
        _lat_size = self.lat_size
        while all(_ >= self.min_size for _ in _lat_size) and len(self.lat_size_list) < self.max_level:
            self.lat_size_list.append(_lat_size)
            _lat_size = [_lat_size[d] // self.mg_grid_size[d]
                         for d in range(4)]
        self.num_level = len(self.lat_size_list)
        if self.num_level == 0:
            raise ValueError(
                f"local lattice {tuple(self.lat_size)} has no Legacy levels "
                f"at min_size={self.min_size}; lower min_size to at most "
                f"{min(self.lat_size)}")
        self.multigrid_depth_warning = warn_excessive_multigrid_levels(
            self.num_level, variant="legacy", backend="torch",
            context="Torch LegacyMultigrid", lattice=self.lat_size,
            block=self.mg_grid_size)
        self.dof_list = dof_list[:self.num_level]
        self.dtype_list = dtype_list[:self.num_level]
        self.device_list = device_list[:self.num_level]
        if self.rank == self.root:
            print(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n self.dof_list:{self.dof_list}")
            print(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n self.dtype_list:{self.dtype_list}")
            print(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n self.device_list:{self.device_list}")
            print(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n self.lat_size_list:{self.lat_size_list}")
        for device in self.device_list:
            tools.set_device(device=device)
        self.op_list = [dslash.operator(
            U=U,
            clover_term=clover_term,
            verbose=self.verbose,
            kappa=self.kappa,
            u_0=self.u_0,
            support_parity=self.support_parity,
            parity_only=bool(self.coarse_assets),
            clover_ee_inv=self.clover_ee_inv,
            clover_oo_inv=self.clover_oo_inv,
            boundary_phase=self.boundary_phase,
            t_boundary=self.t_boundary,
        )]
        if seed is not None:
            # bug40 follow-up: with parallel multithreaded instances, racing on
            # the global RNG makes the initial b/x0 non-deterministic; when seed
            # is given explicitly, use a local Generator (per-instance independent
            # stream) so residuals are reproducible.
            # Real randn needs no cann complex split; cann.randn does not forward
            # generator, so use torch directly.
            g_b = torch.Generator(device=self.device_list[0]).manual_seed(seed)
            self.b = torch.randn(size=[12]+self.lat_size,
                                 dtype=self.dtype_list[0],
                                 device=self.device_list[0],
                                 generator=g_b)
            g_x = torch.Generator(device=self.device_list[0]).manual_seed(seed + 1_000_000)
            self.x0 = torch.randn(
                size=[12]+self.lat_size, dtype=self.dtype_list[0],
                device=self.device_list[0], generator=g_x)
        else:
            self.b = _torch.randn(size=[12]+self.lat_size,
                                  dtype=self.dtype_list[0], device=self.device_list[0])
            self.x0 = _torch.randn(
                size=[12]+self.lat_size, dtype=self.dtype_list[0], device=self.device_list[0])
        # ``self.x0`` is the hierarchy's fixed random template; the per-solve
        # warm start is kept separately so solve(x0=None) stays a cold start.
        self._warm_x0: Optional[torch.Tensor] = None
        self.b_list = [self.b.clone()]
        self.nv_list = []  # null_vecs_list
        self.lonv_list = []  # local_ortho_null_vecs_list
        self.num_convergence_sample = num_convergence_sample
        self.convergence_history = []
        self.convergence_tol = 0
        # Pre-allocated CUDA tensors for restrict/prolong (level 0 -> 1)
        self._mg_restrict_out = None
        self._mg_prolong_out = None
        self._mg_coarse_dslash_out = None
        self._mg_coarse_hopping_packed = None
        self._mg_coarse_hopping_packed_level = None  # track which level is cached
        self._max_set_index = -1  # highest C++ LatticeSet slot created by init (released in end)
        self._setup_done = False
        self.asset_identities: List[Dict[str, Any]] = []
        self.last_solve_report: Dict[str, Any] = {}

    def _restrict_cuda(self, fine_vec: torch.Tensor, level: int) -> torch.Tensor:
        """CUDA-accelerated restriction using C++ backend."""
        lonv = self.lonv_list[level]
        E = lonv.shape[0]
        e = fine_vec.shape[0]
        Xf, Yf, Zf, Tf = fine_vec.shape[1:]
        Xc, Yc, Zc, Tc = self.lat_size_list[level+1]
        # Set multigrid params
        self.params[define._LAT_X_] = Xf
        self.params[define._LAT_Y_] = Yf
        self.params[define._LAT_Z_] = Zf
        self.params[define._LAT_T_] = Tf
        self.params[define._MG_LEVEL1_X_] = Xc
        self.params[define._MG_LEVEL1_Y_] = Yc
        self.params[define._MG_LEVEL1_Z_] = Zc
        self.params[define._MG_LEVEL1_T_] = Tc
        self.params[define._MG_LEVEL1_E_] = E
        self.params[define._MG_NUM_LEVEL_] = e  # fine DOF
        # Allocate or reuse output tensor
        if self._mg_restrict_out is None or self._mg_restrict_out.shape != torch.Size([E, Xc, Yc, Zc, Tc]):
            self._mg_restrict_out = torch.zeros(
                [E, Xc, Yc, Zc, Tc], dtype=fine_vec.dtype, device=fine_vec.device)
        qcu.applyMultigridRestrictQcu(
            self._mg_restrict_out, fine_vec, lonv, self.set_ptrs, self.params)
        torch.cuda.synchronize()  # wait for the C++ private stream before returning (fixed buffer reuse)
        return self._mg_restrict_out

    def _prolong_cuda(self, coarse_vec: torch.Tensor, level: int) -> torch.Tensor:
        """CUDA-accelerated prolongation using C++ backend."""
        lonv = self.lonv_list[level]
        E = coarse_vec.shape[0]
        e = lonv.shape[1]
        Xc, Yc, Zc, Tc = coarse_vec.shape[1:]
        Xf = Xc * self.mg_grid_size[0]
        Yf = Yc * self.mg_grid_size[1]
        Zf = Zc * self.mg_grid_size[2]
        Tf = Tc * self.mg_grid_size[3]
        # Set multigrid params
        self.params[define._LAT_X_] = Xf
        self.params[define._LAT_Y_] = Yf
        self.params[define._LAT_Z_] = Zf
        self.params[define._LAT_T_] = Tf
        self.params[define._MG_LEVEL1_X_] = Xc
        self.params[define._MG_LEVEL1_Y_] = Yc
        self.params[define._MG_LEVEL1_Z_] = Zc
        self.params[define._MG_LEVEL1_T_] = Tc
        self.params[define._MG_LEVEL1_E_] = E
        self.params[define._MG_NUM_LEVEL_] = e  # fine DOF
        # Allocate or reuse output tensor
        if self._mg_prolong_out is None or self._mg_prolong_out.shape != torch.Size([e, Xf, Yf, Zf, Tf]):
            self._mg_prolong_out = torch.zeros(
                [e, Xf, Yf, Zf, Tf], dtype=coarse_vec.dtype, device=coarse_vec.device)
        qcu.applyMultigridProLongQcu(
            self._mg_prolong_out, coarse_vec, lonv, self.set_ptrs, self.params)
        torch.cuda.synchronize()
        return self._mg_prolong_out

    def _coarse_dslash_cuda(self, src: torch.Tensor, level: int) -> torch.Tensor:
        """CUDA-accelerated coarse-grid dslash using C++ backend.

        Applies the coarse-grid Dirac operator D_coarse = sitting + hopping_plus + hopping_minus.
        Data layout:
          - fermion:  [E, Xc, Yc, Zc, Tc]
          - hopping:  [2, 4, E, E, Xc, Yc, Zc, Tc] (pm × dir × Eout × Ein × XYZT)
          - sitting:  [E, E, Xc, Yc, Zc, Tc]
        """
        op = self.op_list[level]
        E, Xc, Yc, Zc, Tc = src.shape
        # NOTE: SET_INDEX_ is reset to 0 for coarse dslash. This is safe because
        # the coarse dslash operates at a different multigrid level and does not
        # overlap with fine-level BiCGStab iterations that increment SET_INDEX_.
        # If coarse dslash were ever called concurrently with fine-level ops,
        # a dedicated SET_INDEX_ per level would be required.
        self.params[define._SET_INDEX_] = 0
        # Pack hopping matrices: [2, 4, E, E, Xc, Yc, Zc, Tc]
        # dim0: 0=plus, 1=minus; dim1: 0=X, 1=Y, 2=Z, 3=T
        target_shape = torch.Size([2, 4, E, E, Xc, Yc, Zc, Tc])
        if (self._mg_coarse_hopping_packed is None or
                self._mg_coarse_hopping_packed.shape != target_shape or
                self._mg_coarse_hopping_packed.device != src.device or
                self._mg_coarse_hopping_packed_level != level):
            hopping_packed = torch.zeros(
                target_shape, dtype=src.dtype, device=src.device)
            for ward in range(4):
                hopping_packed[0, ward] = op.hopping.M_plus_list[ward].to(
                    dtype=src.dtype, device=src.device)
                hopping_packed[1, ward] = op.hopping.M_minus_list[ward].to(
                    dtype=src.dtype, device=src.device)
            self._mg_coarse_hopping_packed = hopping_packed
            self._mg_coarse_hopping_packed_level = level
        # Set multigrid params for the C++ backend
        self.params[define._MG_LEVEL1_X_] = Xc
        self.params[define._MG_LEVEL1_Y_] = Yc
        self.params[define._MG_LEVEL1_Z_] = Zc
        self.params[define._MG_LEVEL1_T_] = Tc
        self.params[define._MG_NUM_LEVEL_] = E  # coarse DOF (repurposed)
        # Ensure sitting tensor is on the correct device and dtype
        sitting = op.sitting.M.to(dtype=src.dtype, device=src.device)
        # Allocate or reuse output tensor
        if (self._mg_coarse_dslash_out is None or
                self._mg_coarse_dslash_out.shape != src.shape or
                self._mg_coarse_dslash_out.device != src.device):
            self._mg_coarse_dslash_out = torch.zeros_like(src)
        qcu.applyMultigridCoarseDslashQcu(
            self._mg_coarse_dslash_out, src.contiguous(),
            self._mg_coarse_hopping_packed, sitting,
            self.set_ptrs, self.params)
        torch.cuda.synchronize()
        return self._mg_coarse_dslash_out

    def _verify_coarse_dslash(self, level: int = 1, tol: float = 1e-3) -> bool:
        """Debug helper: verify CUDA coarse dslash against Python einsum version.

        Generates random input, compares CUDA output with Python reference.
        Returns True if max absolute difference < tol.
        """
        op = self.op_list[level]
        Xc, Yc, Zc, Tc = self.lat_size_list[level]
        E = self.dof_list[level]
        dtype = self.dtype_list[level]
        device = self.device_list[level]
        src = torch.randn([E, Xc, Yc, Zc, Tc], dtype=dtype, device=device)
        # Python reference (einsum-based)
        ref = op.matvec(src)
        # CUDA path
        cu = self._coarse_dslash_cuda(src, level=level)
        diff = (ref - cu).abs().max().item()
        if self.rank == self.root:
            print(f"PYQCU::SOLVER::LEGACY_MULTIGRID::VERIFY:\n "
                  f"level={level}, max|ref-cuda| = {diff:.6e}")
        return diff < tol

    def init(self):
        if self._setup_done:
            return self
        # Build local-orthonormal near-null space vectors
        comm = MPI.COMM_WORLD
        comm.Barrier()
        if self.with_cuda_qcu:
            from pyqcu.cuda.define import params, argv, set_ptrs
            params[define._LAT_X_] = self.lat_size[define._LAT_X_]
            params[define._LAT_Y_] = self.lat_size[define._LAT_Y_]
            params[define._LAT_Z_] = self.lat_size[define._LAT_Z_]
            params[define._LAT_T_] = self.lat_size[define._LAT_T_]
            params[define._LAT_XYZT_] = params[define._LAT_X_] * \
                params[define._LAT_Y_]*params[define._LAT_Z_] * \
                params[define._LAT_T_]
            params[define._GRID_X_], params[define._GRID_Y_], params[define._GRID_Z_], params[
                define._GRID_T_] = tools.give_grid_size()
            params[define._PARITY_] = 0
            params[define._NODE_RANK_] = self.comm.Get_rank()
            params[define._NODE_SIZE_] = self.comm.Get_size()
            params[define._DAGGER_] = 0
            params[define._MAX_ITER_] = self.max_iter
            params[define._DATA_TYPE_] = define.epytd(
                torch_dtype=self.dtype_list[0])
            params[define._SET_INDEX_] = 0
            params[define._SET_PLAN_] = 1
            params[define._VERBOSE_] = 0
            params[define._SEED_] = 42
            argv = argv.to(dtype=define.real_dtype(
                define.dtype(params[define._DATA_TYPE_])))
            argv[define._MASS_] = self.mass
            argv[define._ATOL_] = self.tol
            argv[define._SIGMA_] = 0.1
            self.set_ptrs = set_ptrs.clone()
            self.params = params.clone()
            self.argv = argv.clone()
            qcu.applyInitQcu(self.set_ptrs, self.params, self.argv)
            self._max_set_index = max(
                self._max_set_index, int(self.params[define._SET_INDEX_]))
            self.gauge_eo = tools.oooxyzt2poooxyzt(
                input_array=self.op_list[0].hopping.U)  # type: ignore
            self.clover_ee = self.op_list[0].sitting.M_e
            self.clover_oo = self.op_list[0].sitting.M_o
            self.fermion_in_eo = torch.zeros(size=[2, 4, 3]+define.lat_shape(params)).to(
                dtype=define.dtype(params[define._DATA_TYPE_]), device=torch.device('cuda'))
            self.fermion_out_eo = torch.zeros(size=[2, 4, 3]+define.lat_shape(params)).to(
                dtype=define.dtype(params[define._DATA_TYPE_]), device=torch.device('cuda'))
            self.dest_o = self.fermion_out_eo[1]

        transitions = len(self.lat_size_list) - 1
        if self.coarse_assets and len(self.coarse_assets) < transitions:
            raise ValueError(
                f"coarse_assets provides {len(self.coarse_assets)} transitions, "
                f"but the hierarchy requires {transitions}")
        self._use_cached_assets = bool(self.coarse_assets)

        parity_fine = None
        for i in range(1, len(self.lat_size_list)):
            if self.support_parity:
                # The parity hierarchy lives on the compact odd (Schur) field
                # [12, Lx, Ly, Lz, Lt//2], not on the full lattice.  Building
                # the level-1 null vectors from the full operator (the old
                # behaviour) made the lonv 9-D product twice the Schur
                # residual size and tools.restrict raised a shape error.
                # BACKEND-DIVERGENCE (parity coarse operator):
                # Without cached assets this path composes a lazy R S P
                # operator instead of materializing a 33-tensor stencil.
                # With coarse_assets it consumes the same shared
                # lonv/hnn/hdg/sit cache format as the full-field path and
                # native CUDA/KUPL caches; float summation order still
                # differs from the native wide-stencil kernel, so compare
                # independent true residuals, not bitwise array equality.
                fine = ([self.lat_size[0], self.lat_size[1],
                         self.lat_size[2], self.lat_size[3] // 2]
                        if i == 1 else parity_fine)
                coarse = [fine[axis] // self.mg_grid_size[axis]
                          for axis in range(4)]
                if self.coarse_assets:
                    expected_shape = tuple(int(v) for v in coarse)
                    asset = load_legacy_mg_assets(
                        self.coarse_assets[i - 1],
                        dtype=self.dtype_list[i],
                        device=self.device_list[i])
                    lonv_shape = tuple(int(v) for v in asset["lonv"].shape)
                    if len(lonv_shape) != 10:
                        raise ValueError(
                            f"Legacy parity cache level {i} lonv must be "
                            f"10-D blocked layout, got {lonv_shape}")
                    if (lonv_shape[0] != int(self.dof_list[i]) or
                            lonv_shape[1] != int(self.dof_list[i - 1])):
                        raise ValueError(
                            f"Legacy parity cache level {i} dofs "
                            f"({lonv_shape[0]}, {lonv_shape[1]}) != expected "
                            f"({self.dof_list[i]}, {self.dof_list[i - 1]})")
                    if tuple(asset["coarse_shape"]) != expected_shape:
                        raise ValueError(
                            f"Legacy parity cache level {i} coarse shape "
                            f"{asset['coarse_shape']} != expected "
                            f"{expected_shape}")
                    blocked_fine = (
                        lonv_shape[2] * lonv_shape[3],
                        lonv_shape[4] * lonv_shape[5],
                        lonv_shape[6] * lonv_shape[7],
                        lonv_shape[8] * lonv_shape[9],
                    )
                    if blocked_fine != tuple(int(v) for v in fine):
                        raise ValueError(
                            f"Legacy parity cache level {i} blocked fine "
                            f"shape {blocked_fine} != expected {tuple(fine)}")
                    self.nv_list.append(None)
                    self.lonv_list.append(asset["lonv"])
                    self.b_list.append(torch.zeros(
                        size=[int(self.dof_list[i]), *expected_shape],
                        dtype=self.dtype_list[i],
                        device=self.device_list[i]))
                    self.op_list.append(_CachedLegacyCoarseOperator(
                        asset["hnn"], asset["hdg"], asset["sit"],
                        comm=self.comm, process_grid=self.process_grid,
                        local_extents=expected_shape))
                    self.asset_identities.append({
                        key: asset[key]
                        for key in ("path", "file_sha256",
                                    "dataset_sha256", "coarse_shape")
                    })
                    parity_fine = coarse
                    continue
                _null_vecs = _torch.randn(
                    size=[self.dof_list[i], self.dof_list[i - 1]] + fine,
                    dtype=self.dtype_list[i - 1],
                    device=self.device_list[i - 1])
                fine_matvec = (self.op_list[0].matvec_parity if i == 1
                               else self.op_list[i - 1].matvec)
                # BACKEND-DIVERGENCE (null vectors): Torch uses per-column
                # random inverse iteration via tools.give_null_vecs (fresh
                # randn columns, torch bistabcg relative tol); CUDA/KUPL
                # native default is block-subspace/1 with nv_iters rounds of
                # per-column S x = v then per-block two-pass MGS CGS2.  The
                # resulting basis differs from native caches -> do not compare
                # lonv arrays or expect identical coarse spaces/iteration
                # counts across backends.
                _null_vecs = tools.give_null_vecs(
                    null_vecs=_null_vecs,
                    matvec=fine_matvec,
                    verbose=self.verbose).to(
                        dtype=self.dtype_list[i],
                        device=self.device_list[i])
                self.nv_list.append(_null_vecs)
                _local_ortho_null_vecs = tools.local_orthogonalize(
                    null_vecs=_null_vecs,
                    coarse_lat_size=coarse,
                    verbose=self.verbose)
                self.lonv_list.append(_local_ortho_null_vecs)
                self.b_list.append(torch.zeros(
                    size=[self.dof_list[i]] + coarse,
                    dtype=self.dtype_list[i],
                    device=self.device_list[i]))
                fine_matvec_batch = (
                    self.op_list[0].matvec_parity_batch if i == 1
                    else self.op_list[i - 1].matvec_batch)
                self.op_list.append(_LazyGalerkinOperator(
                    fine_matvec, _local_ortho_null_vecs,
                    fine_dtype=self.dtype_list[i - 1],
                    fine_device=self.device_list[i - 1],
                    fine_matvec_batch=fine_matvec_batch))
                parity_fine = coarse
                continue
            if self.coarse_assets:
                # BACKEND-DIVERGENCE (cached 33-tensor, full-field path):
                # This is the only Torch path (support_parity=False) that shares
                # the same lonv/hnn/hdg/sit cache with native CUDA/KUPL.  Assets
                # are built by the native C++ builder, with blocked layout
                # matching Torch apply_stencil's convention; however, Torch
                # applies them with einsum/roll while CUDA/KUPL use wide
                # stencil/predecoded kernels, so summation order differs →
                # operator output is equivalent only to roundoff; do not make
                # bitwise assertions on cached arrays.  A native solve must
                # never consume assets produced by the Torch builder in reverse
                # (same-backend setup rule).
                asset = load_legacy_mg_assets(
                    self.coarse_assets[i - 1],
                    dtype=self.dtype_list[i], device=self.device_list[i])
                expected_shape = tuple(self.lat_size_list[i - 1][axis] // self.mg_grid_size[axis]
                                       for axis in range(4))
                expected_shape = (*expected_shape[:3], expected_shape[3] // 2)
                if tuple(asset["coarse_shape"]) != expected_shape:
                    raise ValueError(
                        f"Legacy cache level {i} coarse shape "
                        f"{asset['coarse_shape']} != expected {expected_shape}")
                if int(asset["lonv"].shape[1]) != int(self.dof_list[i - 1]):
                    raise ValueError(
                        f"Legacy cache level {i} input dof "
                        f"{asset['lonv'].shape[1]} != {self.dof_list[i - 1]}")
                _null_vecs = None
                _local_ortho_null_vecs = asset["lonv"]
                self.nv_list.append(None)
                self.lonv_list.append(_local_ortho_null_vecs)
                self.b_list.append(torch.zeros(
                    size=[asset["lonv"].shape[0], *expected_shape],
                    dtype=self.dtype_list[i], device=self.device_list[i]))
                self.op_list.append(_CachedLegacyCoarseOperator(
                    asset["hnn"], asset["hdg"], asset["sit"],
                    comm=self.comm, process_grid=self.process_grid,
                    local_extents=expected_shape))
                self.asset_identities.append({
                    key: asset[key]
                    for key in ("path", "file_sha256", "dataset_sha256",
                                "coarse_shape")
                })
                continue

            _null_vecs = _torch.randn(size=[self.dof_list[i], self.dof_list[i-1]] +
                                      self.lat_size_list[i-1], dtype=self.dtype_list[i-1], device=self.device_list[i-1])
            if self.with_cuda_qcu and i == 1:
                def _bistabcg(b: torch.Tensor, tol: float = 1e-6, max_iter: int = 1000, x0:  Optional[torch.Tensor] = None, if_rtol: bool = False, verbose: bool = True) -> torch.Tensor:
                    if if_rtol:
                        _tol = tools.norm(b)*tol
                    else:
                        _tol = tol
                    self.fermion_in_eo = tools.oooxyzt2poooxyzt(input_array=b)
                    self.params[define._MAX_ITER_] = max_iter
                    self.params[define._SET_INDEX_] += 1
                    self.argv[define._ATOL_] = _tol
                    qcu.applyInitQcu(self.set_ptrs, self.params, self.argv)
                    self._max_set_index = max(
                        self._max_set_index, int(self.params[define._SET_INDEX_]))
                    qcu.applyCloverBistabCgQcu(self.fermion_out_eo, self.fermion_in_eo, self.gauge_eo, self.clover_ee,  # type: ignore
                                               self.clover_oo, self.clover_ee_inv, self.clover_oo_inv,  self.set_ptrs, self.params)  # type: ignore
                    return tools.poooxyzt2oooxyzt(input_array=self.fermion_out_eo).reshape(b.shape)
                bistabcg = _bistabcg
            else:
                bistabcg = None
            _null_vecs = tools.give_null_vecs(
                null_vecs=_null_vecs,
                matvec=self.op_list[i-1].matvec,
                bistabcg=bistabcg,
                verbose=self.verbose).to(dtype=self.dtype_list[i], device=self.device_list[i])
            self.nv_list.append(_null_vecs)
            _local_ortho_null_vecs = tools.local_orthogonalize(
                null_vecs=_null_vecs,
                coarse_lat_size=self.lat_size_list[i],
                verbose=self.verbose)
            self.lonv_list.append(_local_ortho_null_vecs)
            self.b_list.append(torch.zeros(
                size=[self.dof_list[i]]+self.lat_size_list[i], dtype=self.dtype_list[i], device=self.device_list[i]))
            self.op_list.append(dslash.operator(fine_hopping=self.op_list[i-1].hopping, fine_sitting=self.op_list[i -
                                1].sitting, local_ortho_null_vecs=_local_ortho_null_vecs,  verbose=self.verbose))
        if not self.coarse_assets:
            self._use_cached_assets = False
        comm.Barrier()
        self._setup_done = True
        return self

    def end(self):
        """Release C++ LatticeSet resources (prevents VRAM leak OOM across multiple instances or repeated calls).

        All LatticeSets created by init (slots 0.._max_set_index, including the
        inverse-iteration instances of _bistabcg) are released with
        applyEndQcu; after this call the instance cannot solve again.
        """
        if self.with_cuda_qcu and self._max_set_index >= 0:
            for _idx in range(self._max_set_index + 1):
                self.params[define._SET_INDEX_] = _idx
                try:
                    qcu.applyEndQcu(self.set_ptrs, self.params)
                except Exception:
                    pass
            self._max_set_index = -1
        self._setup_done = False

    def setup(self):
        """Build the hierarchy; canonical lifecycle name for all backends."""
        return self.init()

    def close(self) -> None:
        """Release backend resources; safe to call more than once."""
        self.end()

    def __enter__(self) -> "LegacyMultigrid":
        self.setup()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __del__(self):
        # Implicit GC timing is uncontrollable: synchronize the device before
        # releasing to reduce interference with concurrent C++ operations.
        # For multi-instance loops call end() + del + gc.collect() explicitly
        # (see AGENTS.md).
        try:
            torch.cuda.synchronize()
            self.end()
        except Exception:
            pass

    def levels_back(self):
        self.convergence_tol = 0
        self.num_level = len(self.op_list) if len(
            self.op_list) <= self.max_level else self.max_level

    def adaptive(self, iter: int = 0):
        if self.convergence_tol > 3:
            self.num_level = 1
        if (iter+1)*2 < self.num_convergence_sample+1:
            return
        convergence_now = self.convergence_history[-1]
        convergence_sample = self.convergence_history[-(
            self.num_convergence_sample+1):-1]
        count = 0
        for convergence in convergence_sample:
            if convergence < convergence_now:
                count += 1
        if count >= self.num_convergence_sample//2:
            self.convergence_tol += 1

    def _level0_warm_start(self, b: Any) -> Any:
        """Return the warm start in the level-0 working layout.

        A parity level-0 solve works on the compact odd block, so a full-field
        ``_warm_x0`` must be split before it can be used as ``x``.
        """
        warm = self._warm_x0.to(b.device).clone()
        if self.support_parity:
            warm = tools.oooxyzt2poooxyzt(input_array=warm)[1]
        return warm

    def _finalize_parity_solution(self, x: Any, b_e: Any, b_origin: Any) -> Any:
        """Recover the even block and return the full-field solution.

        Both the normal exit and the ``initial_residual`` early return must
        call this: returning the compact odd block from the early path made a
        warm-started parity solve look like a half-lattice field (measured:
        the caller's full-operator residual then failed with t=4 vs t=8).
        """
        x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
        x_origin = tools.poooxyzt2oooxyzt(
            input_array=torch.stack([x_e, x], dim=0))
        r_origin = b_origin - self.op_list[0].matvec(src=x_origin)
        r_origin_norm, b_origin_norm = norm_many((r_origin, b_origin))
        self._cycle_stats["full_residual_norm"] = r_origin_norm
        self._cycle_stats["full_relative_residual"] = (
            r_origin_norm / max(b_origin_norm, 1e-30))
        return x_origin.clone()

    def cycle(self, level: int = 0) -> torch.Tensor:
        """Run the CUDA-aligned Legacy BiCGStab/V-cycle control path."""
        matvec = self.op_list[level].matvec
        if self.with_cuda_qcu and level == 1 and not self._use_cached_assets:
            # BACKEND-DIVERGENCE (with_cuda_qcu): when clover inverses are
            # supplied, level-1 coarse matvec and (below) level-0 dslash call
            # the native CUDA C++ ABI (applyMultigridCoarseDslashQcu /
            # applyCloverBistabCgDslashQcu).  Then those levels follow CUDA
            # kernel rounding, while the outer control loop remains this
            # class's Torch BiCGStab + additive correction; it is neither a
            # pure-Torch run nor the native Legacy-MG FGMRES solver.
            def _coarse_matvec(src: torch.Tensor) -> torch.Tensor:
                return self._coarse_dslash_cuda(src=src, level=level)
            matvec = _coarse_matvec

        b = self.b_list[level].clone()
        b_origin = None
        b_e = None
        if level == 0 and self.support_parity:
            b_origin = b.clone()
            b_eo = tools.oooxyzt2poooxyzt(b)
            b_e = b_eo[0]
            b = self.op_list[0].give_b_parity(b_e=b_e, b_o=b_eo[1])
            if not self.with_cuda_qcu:
                matvec = self.op_list[0].matvec_parity
            else:
                def _matvec(src_o: torch.Tensor) -> torch.Tensor:
                    self.params[define._SET_INDEX_] = 0
                    # src_o is a Krylov working vector; the CA-GCR/BiCGStab
                    # recurrences build it with axpy/scal and it can be a
                    # non-contiguous view. The Cython bridge validates
                    # contiguity at the boundary ("QCU fermion_in must be
                    # contiguous"), so pin the layout here rather than relying
                    # on every recurrence to produce canonical storage.
                    qcu.applyCloverBistabCgDslashQcu(
                        self.dest_o, src_o.contiguous(), self.gauge_eo,
                        self.clover_ee, self.clover_oo,
                        self.clover_ee_inv, self.clover_oo_inv,
                        self.set_ptrs, self.params)  # type: ignore
                    torch.cuda.synchronize()
                    return self.dest_o.reshape(src_o.shape)
                matvec = _matvec

        if level == 0:
            self._cycle_stats = {
                "iterations": 0,
                "vcycles": 0,
                "corrections": [],
                "deflation": None,
                "iteration_samples": [],
                "stop_reason": None,
            }
            self._coarse_r0_ref = {}

        # BACKEND-DIVERGENCE (outer control flow):
        # Default path below is BiCGStab + periodic additive coarse correction
        # (`num_restart` interval, accepted only if the post-correction
        # residual drops, else corrections are disabled) + adaptive correction
        # calibration (30 iterations) / window (12) gate.  It resets the whole
        # BiCGStab recurrence after each accepted correction (short-recurrence
        # outer cannot retain Krylov directions across corrections).  CUDA/KUPL
        # production uses right-preconditioned FGMRES(10) with MR pre/post
        # V-cycle smoothing and a *different* FGMRES-GATE preconditioner guard;
        # a "gate disabled" outcome in Torch is not the same event as native
        # FGMRES-GATE.  CA-GCR below mirrors native run_ca_gcr() but still has
        # outer_solver='fgmres' is handled by _fgmres_cycle; CA-GCR breakdown
        # does not auto-retry FGMRES here.  Never compare raw iteration counts
        # between this loop and native Legacy-MG; compare independent true residuals.
        if level == 0 and self.outer_solver == "ca-gcr":
            return self._ca_gcr_cycle(b=b, matvec=matvec, b_origin=b_origin,
                                      b_e=b_e)
        if level == 0 and self.outer_solver == "fgmres":
            return self._fgmres_cycle(b=b, matvec=matvec, b_origin=b_origin,
                                      b_e=b_e)

        if level == 0 and self._warm_x0 is not None:
            x = self._level0_warm_start(b)
        else:
            x = torch.zeros_like(b)
        r = b - matvec(x)
        b_norm, r_norm = norm_many((b, r))
        if level == 0:
            # Match CUDA Legacy's relative Schur-residual stopping rule.
            tolerance = self.tol * max(float(b_norm), 1e-30)
            iteration_limit = self.max_iter
            self.convergence_history.append(r_norm)
        else:
            # CUDA anchors a level's target to its first incoming RHS norm.
            self._coarse_r0_ref.setdefault(level, float(r_norm))
            tolerance = self.coarse_tol * max(
                float(self._coarse_r0_ref[level]), 1e-30)
            iteration_limit = self.coarse_max_iter
            if r_norm < 1e-4:
                return x

        if self.verbose:
            print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of b:{b_norm}")
            print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of r:{r_norm}")
            print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of x0:{tools.norm(x)}")
        if r_norm < tolerance:
            if level == 0:
                self._cycle_stats["stop_reason"] = "initial_residual"
                if self.support_parity:
                    return self._finalize_parity_solution(x, b_e, b_origin)
            return x

        def coarse_correct(current_x: torch.Tensor, current_r: torch.Tensor,
                           reason: str) -> tuple[torch.Tensor, torch.Tensor]:
            pre_correction = float(tools.norm(current_r))
            self._cycle_stats["vcycles"] += 1
            if self.with_cuda_qcu and level == 0:
                restricted = self._restrict_cuda(
                    fine_vec=current_r, level=level)
            else:
                restricted = tools.restrict(
                    local_ortho_null_vecs=self.lonv_list[level],
                    fine_vec=current_r)
            self.b_list[level + 1] = restricted.to(
                dtype=self.dtype_list[level + 1],
                device=self.device_list[level + 1])
            coarse_error = self.cycle(level=level + 1).to(
                dtype=self.dtype_list[level],
                device=self.device_list[level])
            if self.with_cuda_qcu and level == 0:
                fine_error = self._prolong_cuda(
                    coarse_vec=coarse_error, level=level)
            else:
                fine_error = tools.prolong(
                    local_ortho_null_vecs=self.lonv_list[level],
                    coarse_vec=coarse_error)
            # G39: in parity mode the level-0 null vectors live on the compact
            # odd field [12, Lx, Ly, Lz, Lt/2], so tools.prolong already
            # returns that compact shape.  Applying the full-field
            # oooxyzt2poooxyzt split here compressed the time axis a second
            # time, so current_x + fine_error failed (8 vs 4 at dim 4).
            updated_x = current_x + fine_error
            updated_r = b - matvec(updated_x)
            post_correction = float(tools.norm(updated_r))
            record = {
                "reason": reason,
                "pre_residual": pre_correction,
                "post_residual": post_correction,
                "accepted": post_correction < pre_correction,
                "applied": False,
                "acceptance_policy": "post_residual_must_improve",
            }
            self._cycle_stats["corrections"].append(record)
            return updated_x, updated_r

        def full_residual_relative() -> tuple[float, float]:
            x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
            x_origin = tools.poooxyzt2oooxyzt(
                input_array=torch.stack([x_e, x], dim=0))
            residual = b_origin - self.op_list[0].matvec(src=x_origin)
            absolute, b_origin_norm = norm_many((residual, b_origin))
            relative = absolute / max(b_origin_norm, 1e-30)
            return absolute, relative

        corrections_enabled = (
            level < self.num_level - 1 and self.num_restart > 0)

        if (level == 0 and self.deflate and corrections_enabled and
                r_norm > tolerance):
            previous_x, previous_r = x, r
            candidate_x, candidate_r = coarse_correct(x, r, "deflation")
            record = self._cycle_stats["corrections"][-1]
            if record["accepted"]:
                x, r = candidate_x, candidate_r
                record["applied"] = True
            else:
                corrections_enabled = False
                x, r = previous_x, previous_r
            r_norm = tools.norm(r)
            self._cycle_stats["deflation"] = dict(
                self._cycle_stats["corrections"][-1])

        r_tilde = r.clone()
        p = torch.zeros_like(b)
        v = torch.zeros_like(b)
        s = torch.zeros_like(b)
        t = torch.zeros_like(b)
        rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        start_time = perf_counter()
        iter_times: List[float] = []
        since_correction = 0
        calibration_done = not (level == 0 and self.adaptive_correction)
        check_stride = 4
        stopped_by_tolerance = False
        full_gate_checks = 0
        full_gate_passed = False
        near_tolerance = False
        breakdown_restarts = 0
        if self.verbose:
            print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n {level}:Starting Iterations")

        for i in range(iteration_limit):
            iter_start_time = perf_counter()
            try:
                rho = tools.vdot(r_tilde, r)
                if abs(rho) < 1e-20:
                    raise RuntimeError("rho")
                beta = (rho / rho_prev) * (alpha / omega)
                rho_prev = rho
                p = r + beta * (p - omega * v)
                v = matvec(p)
                rtv = tools.vdot(r_tilde, v)
                if abs(rtv) < 1e-20:
                    raise RuntimeError("rtv")
                alpha = rho / rtv
                if not torch.isfinite(alpha):
                    raise RuntimeError("alpha non-finite")
                s = r - alpha * v
                t = matvec(s)
                tts, ts = vdot_many(((t, t), (t, s)))
                if abs(tts) < 1e-20:
                    raise RuntimeError("tts")
                omega = ts / tts
                if not torch.isfinite(omega):
                    raise RuntimeError("omega non-finite")
            except RuntimeError:
                breakdown_restarts += 1
                if self.verbose:
                    print(
                        f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n {level}:"
                        f"BiCGStab breakdown at iter {i}, restarting...")
                r_tilde = r.clone()
                p = torch.zeros_like(b)
                v = torch.zeros_like(b)
                s = torch.zeros_like(b)
                t = torch.zeros_like(b)
                rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                continue

            x = x + alpha * p + omega * s
            r = s - omega * t
            r_norm = tools.norm(r)
            since_correction += 1
            total = i + 1
            if level == 0:
                self.convergence_history.append(r_norm)
                self._cycle_stats["iterations"] = total
                self._cycle_stats["iteration_samples"].append({
                    "iteration": total,
                    "residual": float(r_norm),
                    "relative_residual": float(
                        r_norm / max(float(b_norm), 1e-30)),
                    "since_correction": since_correction,
                })
            if self.verbose:
                print(
                    f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n "
                    f"B-{level}-bistabcg-Iteration {i}: Residual = {r_norm:.6e}")

            # CUDA's single-rank path performs a reliable update every 48
            # Schur iterations.  It is part of the convergence control flow,
            # not just diagnostics: the true residual replaces the recurrence
            # residual and all BiCGStab scalars are reset.
            # BACKEND-DIVERGENCE (reliable refresh): the 48-step cadence is
            # copied from CUDA single-rank historical control flow; KUPL's
            # native Clover solver uses a different forced true-residual check
            # (and per-iteration reduction).  This emulation only triggers when
            # `comm.Get_size() == 1` at level 0; multi-rank Torch has no
            # refresh (native multi-rank CUDA/KUPL have their own rules).
            if (level == 0 and total % 48 == 0 and
                    self.comm.Get_size() == 1):
                r = b - matvec(x)
                r_norm = tools.norm(r)
                r_tilde = r.clone()
                p = torch.zeros_like(b)
                v = torch.zeros_like(b)
                s = torch.zeros_like(b)
                t = torch.zeros_like(b)
                rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                since_correction = 0
                self.convergence_history[-1] = r_norm
                sample = self._cycle_stats["iteration_samples"][-1]
                sample["residual"] = float(r_norm)
                sample["relative_residual"] = float(
                    r_norm / max(float(b_norm), 1e-30))
                sample["reliable_refresh"] = True

            near_tolerance = (
                near_tolerance or r_norm <= 4.0 * tolerance)
            do_check = near_tolerance or total % check_stride == 0
            if level == 0 and corrections_enabled and not calibration_done:
                if total >= self.correction_calibration:
                    calibration_done = True

            if do_check and r_norm <= tolerance:
                if level == 0 and self.support_parity:
                    full_absolute, full_relative = full_residual_relative()
                    full_gate_checks += 1
                    self._cycle_stats["last_full_gate"] = {
                        "iteration": total,
                        "absolute_residual": full_absolute,
                        "relative_residual": full_relative,
                    }
                    if full_relative <= self.tol:
                        full_gate_passed = True
                        stopped_by_tolerance = True
                        self._cycle_stats["stop_reason"] = "full_residual"
                        break
                else:
                    stopped_by_tolerance = True
                    self._cycle_stats["stop_reason"] = "native_tolerance"
                    break

            correction_due = (
                corrections_enabled and do_check and
                since_correction >= self.num_restart and
                r_norm > 100.0 * tolerance)
            if level == 0 and self.adaptive_correction:
                correction_due = correction_due and calibration_done
            if correction_due:
                previous_x, previous_r = x, r
                candidate_x, candidate_r = coarse_correct(
                    x, r, "periodic")
                record = self._cycle_stats["corrections"][-1]
                if record["accepted"]:
                    x, r = candidate_x, candidate_r
                    record["applied"] = True
                    r_tilde = r.clone()
                    p = torch.zeros_like(b)
                    v = torch.zeros_like(b)
                    s = torch.zeros_like(b)
                    t = torch.zeros_like(b)
                    rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                    rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                    alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                    omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                else:
                    corrections_enabled = False
                    x, r = previous_x, previous_r
                r_norm = tools.norm(r)
                since_correction = 0
                if level == 0:
                    self.convergence_history.append(r_norm)
                    self._cycle_stats["iteration_samples"][-1][
                        "post_correction_residual"] = float(r_norm)

            iter_times.append(perf_counter() - iter_start_time)
            if self.verbose:
                print(
                    f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n "
                    f"F-{level}-bistabcg-Iteration {i}: Residual = "
                    f"{r_norm:.6e}, Time = {iter_times[-1]:.6f} s")

        if level == 0:
            if self._cycle_stats["stop_reason"] is None:
                self._cycle_stats["stop_reason"] = (
                    "full_residual" if stopped_by_tolerance else
                    "iteration_limit")
            corrections = self._cycle_stats["corrections"]
            self._cycle_stats["correction_gate_disabled"] = not corrections_enabled
            self._cycle_stats["calibration_done"] = calibration_done
            self._cycle_stats["full_gate_checks"] = full_gate_checks
            self._cycle_stats["full_gate_passed"] = full_gate_passed
            self._cycle_stats["corrections_accepted"] = sum(
                bool(item.get("accepted")) for item in corrections)
            self._cycle_stats["corrections_rejected"] = sum(
                not bool(item.get("accepted")) for item in corrections)
            self._cycle_stats["breakdown_restarts"] = breakdown_restarts
            self._cycle_stats["native_residual"] = float(r_norm)
            self._cycle_stats["native_relative_residual"] = float(
                r_norm / max(float(b_norm), 1e-30))

        total_time = perf_counter() - start_time
        if self.verbose:
            avg_iter_time = sum(iter_times) / len(iter_times) if iter_times else 0.0
            print("PYQCU::SOLVER::LEGACY_MULTIGRID:\n Performance Statistics:")
            print(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Total iterations: {len(iter_times)}")
            print(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Total time: {total_time:.6f} seconds")
            print(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Average time per iteration: {avg_iter_time:.6f} s")
            print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Final residual: {r_norm:.2e}")

        if level == 0 and self.support_parity:
            x = self._finalize_parity_solution(x, b_e, b_origin)
            if self.verbose:
                print(
                    f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n "
                    f"Final residual(origin): "
                    f"{self._cycle_stats['full_residual_norm']:.2e}")
        return x

    def _vcycle_preconditioner(self, level: int = 0, matvec=None,
                               mu_pre: Optional[int] = None,
                               mu_post: Optional[int] = None):
        """Right preconditioner ``M^-1`` used by CA-GCR and FGMRES.

        Mirrors the native ``apply_mg_prec`` sequence: zero initial solution,
        ``mu_pre`` MR smoothing steps, restrict the remaining residual to the
        coarse grid, one coarse solve, prolong and add the coarse correction
        with weight one, then ``mu_post`` MR steps on the residual recomputed
        as ``in - A x``.  The flexible outer solvers absorb the data-dependent
        coarse-map behavior; MR steps use the native
        ``alpha = <A r, r>/<A r, A r>`` recurrence.
        """
        if mu_pre is None:
            mu_pre = self.mu_pre
        if mu_post is None:
            mu_post = self.mu_post
        if matvec is None:
            matvec = self.op_list[level].matvec

        def mr_steps(rhs: torch.Tensor, start: torch.Tensor,
                     steps: int) -> torch.Tensor:
            x = start
            residual = rhs - matvec(x)
            for _ in range(max(0, int(steps))):
                image = matvec(residual)
                denominator = tools.vdot(image, image)
                if not bool(torch.isfinite(denominator)) or abs(denominator) < 1e-30:
                    break
                alpha = tools.vdot(image, residual) / denominator
                if not bool(torch.isfinite(alpha)):
                    break
                x = x + alpha * residual
                residual = residual - alpha * image
            return x

        def apply(residual: torch.Tensor) -> torch.Tensor:
            x = mr_steps(residual, torch.zeros_like(residual), mu_pre)
            if mu_pre:
                residual_for_coarse = residual - matvec(x)
            else:
                residual_for_coarse = residual
            if self.with_cuda_qcu and level == 0:
                restricted = self._restrict_cuda(
                    fine_vec=residual_for_coarse, level=level)
            else:
                restricted = tools.restrict(
                    local_ortho_null_vecs=self.lonv_list[level],
                    fine_vec=residual_for_coarse)
            self.b_list[level + 1] = restricted.to(
                dtype=self.dtype_list[level + 1],
                device=self.device_list[level + 1])
            coarse_error = self.cycle(level=level + 1).to(
                dtype=self.dtype_list[level],
                device=self.device_list[level])
            if self.with_cuda_qcu and level == 0:
                x = x + self._prolong_cuda(
                    coarse_vec=coarse_error, level=level)
            else:
                x = x + tools.prolong(
                    local_ortho_null_vecs=self.lonv_list[level],
                    coarse_vec=coarse_error)
            if mu_post:
                x = mr_steps(residual, x, mu_post)
            return x
        return apply

    def _ca_gcr_cycle(self, b: torch.Tensor, matvec, b_origin,
                      b_e) -> torch.Tensor:
        """Level-0 CA-GCR outer solve, mirroring CUDA ``run_ca_gcr``."""
        from ._ca_gcr import ca_gcr

        history: List[float] = []
        stats: Dict[str, Any] = {}
        tolerance = self.tol * max(float(tools.norm(b)), 1e-30)
        self.convergence_history.append(float(tools.norm(b - matvec(b * 0))))
        precond = (self._vcycle_preconditioner(
            level=0, matvec=matvec, mu_pre=self.mu_pre,
            mu_post=self.mu_post) if self.num_level > 1 else None)
        x = ca_gcr(
            b, matvec, tol=tolerance, max_iter=self.max_iter,
            block_dim=self.ca_gcr_block_dim,
            x0=(self._level0_warm_start(b) if self._warm_x0 is not None
                else None),
            precond=precond,
            if_rtol=False, verbose=self.verbose, history=history, stats=stats)
        self._cycle_stats.update(stats)
        self._cycle_stats["outer_solver"] = "ca-gcr"
        self._cycle_stats["block_dim"] = int(self.ca_gcr_block_dim)
        self._cycle_stats["preconditioner"] = (
            "v-cycle" if precond is not None else "none")
        self._cycle_stats["iteration_samples"] = [
            {"block": index + 1, "residual": float(value)}
            for index, value in enumerate(stats.get("block_residual_samples", []))]
        self.convergence_history.extend(
            float(value) for value in history)
        if stats.get("stop_reason") == "breakdown":
            # The CUDA path re-enters FGMRES from a clean state on a singular
            # Gram block.  This CA-GCR path records the honest outcome and lets
            # the caller's true-residual gate decide (use outer_solver='fgmres'
            # explicitly for the FGMRES outer) rather than silently returning a
            # half-converged iterate.
            if self.verbose:
                print("PYQCU::SOLVER::LEGACY_MULTIGRID:\n CA-GCR block "
                      "breakdown (use outer_solver='fgmres' for FGMRES outer; "
                      "CA-GCR path has no automatic FGMRES retry)")
        if self.support_parity:
            x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
            x_origin = tools.poooxyzt2oooxyzt(
                input_array=torch.stack([x_e, x], dim=0))
            r_origin = b_origin - self.op_list[0].matvec(src=x_origin)
            r_origin_norm, b_origin_norm = norm_many((r_origin, b_origin))
            self._cycle_stats["full_residual_norm"] = r_origin_norm
            self._cycle_stats["full_relative_residual"] = (
                r_origin_norm / max(b_origin_norm, 1e-30))
            x = x_origin.clone()
        else:
            r_origin = b - matvec(x)
            r_origin_norm, b_origin_norm = norm_many((r_origin, b))
            self._cycle_stats["full_residual_norm"] = r_origin_norm
            self._cycle_stats["full_relative_residual"] = (
                r_origin_norm / max(b_origin_norm, 1e-30))
        return x

    def _fgmres_cycle(self, b: torch.Tensor, matvec, b_origin,
                      b_e) -> torch.Tensor:
        """Level-0 right-preconditioned FGMRES(10) outer solve.

        Mirrors the native CUDA/KUPL default outer algorithm: restarted
        flexible GMRES with m=10 and a V-cycle right preconditioner.  The
        native driver hard-codes m=10 (its restart CLI knob does not alter the
        FGMRES outer); this path uses the same fixed m=10.  The Torch coarse
        solve and null basis still differ from native setup, so compare
        independent true residuals and solution differences rather than raw
        iteration counts.
        """
        from ._gmres import fgmres

        history: List[float] = []
        stats: Dict[str, Any] = {}
        tolerance = self.tol * max(float(tools.norm(b)), 1e-30)
        self.convergence_history.append(float(tools.norm(b - matvec(b * 0))))
        precond = (self._vcycle_preconditioner(
            level=0, matvec=matvec, mu_pre=self.mu_pre,
            mu_post=self.mu_post) if self.num_level > 1 else None)
        x = fgmres(
            b, matvec, tol=self.tol, max_iter=self.max_iter, restart=10,
            x0=(self._level0_warm_start(b) if self._warm_x0 is not None
                else None),
            precond=precond,
            if_rtol=True, verbose=self.verbose, history=history, stats=stats)
        self._cycle_stats.update(stats)
        self._cycle_stats["outer_solver"] = "fgmres"
        self._cycle_stats["restart"] = 10
        self._cycle_stats["restart_cycles"] = int(stats.get("restart_cycles", 0))
        self._cycle_stats["preconditioner"] = (
            "v-cycle" if precond is not None else "none")
        self._cycle_stats["iteration_samples"] = [
            {"iteration": index + 1, "residual": float(value)}
            for index, value in enumerate(
                stats.get("estimated_residual_samples", []))]
        self.convergence_history.extend(
            float(value) for value in history)
        if self.support_parity:
            x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
            x_origin = tools.poooxyzt2oooxyzt(
                input_array=torch.stack([x_e, x], dim=0))
            r_origin = b_origin - self.op_list[0].matvec(src=x_origin)
            r_origin_norm, b_origin_norm = norm_many((r_origin, b_origin))
            self._cycle_stats["full_residual_norm"] = r_origin_norm
            self._cycle_stats["full_relative_residual"] = (
                r_origin_norm / max(b_origin_norm, 1e-30))
            x = x_origin.clone()
        else:
            r_origin = b - matvec(x)
            r_origin_norm, b_origin_norm = norm_many((r_origin, b))
            self._cycle_stats["full_residual_norm"] = r_origin_norm
            self._cycle_stats["full_relative_residual"] = (
                r_origin_norm / max(b_origin_norm, 1e-30))
        return x

    def _cycle_absolute_tolerance_reference(self, level: int = 0) -> torch.Tensor:
        """Regression oracle for the pre-parity absolute-tolerance control path."""
        matvec = self.op_list[level].matvec
        if self.with_cuda_qcu and level == 1:
            def _coarse_matvec(src: torch.Tensor) -> torch.Tensor:
                return self._coarse_dslash_cuda(src=src, level=level)
            matvec = _coarse_matvec
        b = self.b_list[level].clone()
        if level == 0 and self.support_parity:
            b_origin = b.clone()
            b_eo = tools.oooxyzt2poooxyzt(b)
            b_e = b_eo[0]
            b_o = b_eo[1]
            b = self.op_list[0].give_b_parity(b_e=b_e, b_o=b_o)
            if self.with_cuda_qcu is False:
                matvec = self.op_list[0].matvec_parity
            else:
                def _matvec(src_o: torch.Tensor) -> torch.Tensor:
                    self.params[define._SET_INDEX_] = 0
                    qcu.applyCloverBistabCgDslashQcu(self.dest_o, src_o, self.gauge_eo,
                                                     self.clover_ee, self.clover_oo, self.clover_ee_inv, self.clover_oo_inv,  self.set_ptrs, self.params)  # type: ignore
                    torch.cuda.synchronize()  # wait for the C++ private stream before reading the fixed buffer
                    return self.dest_o.reshape(src_o.shape)
                matvec = _matvec
        x = torch.zeros_like(b)
        r = b - matvec(x)
        r_norm = tools.norm(r)
        _tol = r_norm*0.5 if level != self.num_level - 1 else r_norm*0.1
        if self.verbose:
            print(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of b:{tools.norm(b)}")
            print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of r:{r_norm}")
            print(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of x0:{tools.norm(x)}")
        if level == 0:
            self.convergence_history.append(r_norm)
            _tol = self.tol
        if r_norm < _tol:
            print("PYQCU::SOLVER::LEGACY_MULTIGRID:\n x0 is just right!")
            return x
        r_tilde = r.clone()
        p = torch.zeros_like(b)
        v = torch.zeros_like(b)
        s = torch.zeros_like(b)
        t = torch.zeros_like(b)
        rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        start_time = perf_counter()
        iter_times = []
        count_restart = 0
        print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n {level}:Starting Iterations")
        for i in range(self.max_iter):
            iter_start_time = perf_counter()
            # BUGFIX 2026-07-28 R2: BiCGStab breakdown detection (same as _bistabcg.py).
            # 2026-08-14: breakdown now restarts automatically (keeping the
            # current x/r, resetting the shadow vector and scalars) instead of
            # raising -- BiCGStab can legitimately break down mid-iteration for
            # some right-hand sides, and usually continues converging after a
            # restart; the iteration budget is unchanged.
            try:
                rho = tools.vdot(r_tilde, r)
                if abs(rho) < 1e-20:
                    raise RuntimeError("rho")
                beta = (rho / rho_prev) * (alpha / omega)
                rho_prev = rho
                p = r + beta * (p - omega * v)
                v = matvec(p)
                rtv = tools.vdot(r_tilde, v)
                if abs(rtv) < 1e-20:
                    raise RuntimeError("rtv")
                alpha = rho / rtv
                if not torch.isfinite(alpha):
                    raise RuntimeError("alpha non-finite")
                s = r - alpha * v
                t = matvec(s)
                tts, ts = vdot_many(((t, t), (t, s)))
                if abs(tts) < 1e-20:
                    raise RuntimeError("tts")
                omega = ts / tts
                if not torch.isfinite(omega):
                    raise RuntimeError("omega non-finite")
            except RuntimeError:
                if self.verbose:
                    print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n {level}:BiCGStab breakdown "
                          f"at iter {i}, restarting...")
                r_tilde = r.clone()
                p = torch.zeros_like(b)
                v = torch.zeros_like(b)
                s = torch.zeros_like(b)
                t = torch.zeros_like(b)
                rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                r_norm = tools.norm(r)
                if level == 0:
                    self.convergence_history.append(r_norm)
                continue
            x = x + alpha * p + omega * s
            r = s - omega * t
            r_norm = tools.norm(r)
            if level == 0:
                self.convergence_history.append(r_norm)
            if self.verbose:
                # print(f"alpha,beta,omega:{alpha,beta,omega}\n")
                print(
                    f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n B-{level}-bistabcg-Iteration {i}: Residual = {r_norm:.6e}")
            count_restart += 1
            # cycle start
            if level < self.num_level-1 and count_restart > self.num_restart:
                if level == 0 and self.support_parity:
                    x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
                    x_origin = tools.poooxyzt2oooxyzt(
                        input_array=torch.stack([x_e, x], dim=0))
                    r = b_origin-self.op_list[0].matvec(src=x_origin)
                if self.with_cuda_qcu and level == 0:
                    r_coarse = self._restrict_cuda(fine_vec=r, level=level)
                else:
                    r_coarse = tools.restrict(
                        local_ortho_null_vecs=self.lonv_list[level], fine_vec=r)
                self.b_list[level+1] = r_coarse.to(dtype=self.dtype_list[level+1],
                                                   device=self.device_list[level+1])
                e_coarse = self.cycle(level=level+1).to(dtype=self.dtype_list[level],
                                                        device=self.device_list[level])
                if self.with_cuda_qcu and level == 0:
                    e_fine = self._prolong_cuda(coarse_vec=e_coarse, level=level)
                else:
                    e_fine = tools.prolong(
                        local_ortho_null_vecs=self.lonv_list[level], coarse_vec=e_coarse)
                if level == 0 and self.support_parity:
                    e_fine_eo = tools.oooxyzt2poooxyzt(e_fine)
                    e_fine = e_fine_eo[1]
                x = x + e_fine
                r = b - matvec(x)
                count_restart = 0
                # BUGFIX 2026-07-28 R3: BiCGStab state must be fully reset after
                # a coarse-grid correction. The residual r has changed, so the
                # shadow vector r_tilde, the search directions p/v/s/t, and the
                # scalar coefficients rho_prev/alpha/omega must all be reinitialized.
                # Without this, rho = vdot(r_tilde_old, r_new) gives meaningless
                # results, causing convergence degradation or divergence.
                r_tilde = r.clone()
                p = torch.zeros_like(b)
                v = torch.zeros_like(b)
                s = torch.zeros_like(b)
                t = torch.zeros_like(b)
                rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
            r_norm = tools.norm(r)
            if level == 0:
                self.convergence_history.append(r_norm)
                self.adaptive(iter=i)
            # cycle end
            iter_time = perf_counter() - iter_start_time
            iter_times.append(iter_time)
            if self.verbose:
                # print(f"alpha,beta,omega:{alpha,beta,omega}\n")
                print(
                    f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n F-{level}-bistabcg-Iteration {i}: Residual = {r_norm:.6e}, Time = {iter_time:.6f} s")
            if r_norm < _tol:
                if self.verbose:
                    print(
                        f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Converged at iteration {i} with residual {r_norm:.6e}")
                break
        else:
            print(
                "PYQCU::SOLVER::LEGACY_MULTIGRID:\n Warning: Maximum iterations reached, may not have converged")
        total_time = perf_counter() - start_time
        avg_iter_time = sum(iter_times) / len(iter_times)
        print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Performance Statistics:")
        print(
            f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Total iterations: {len(iter_times)}")
        print(
            f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Total time: {total_time:.6f} seconds")
        print(
            f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Average time per iteration: {avg_iter_time:.6f} s")
        print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Final residual: {r_norm:.2e}")
        if level == 0 and self.support_parity:
            x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
            x_origin = tools.poooxyzt2oooxyzt(
                input_array=torch.stack([x_e, x], dim=0))
            r_origin = b_origin-self.op_list[0].matvec(src=x_origin)
            r_norm_origin, _ = norm_many((r_origin, b_origin))
            print(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Final residual(origin): {r_norm_origin:.2e}")
            x = x_origin.clone()
        return x

    def fused_batch_available(self) -> bool:
        """Whether the batched Torch Legacy-MG path can serve ``mrhs``.

        Requires a pure Torch hierarchy (no native ``with_cuda_qcu`` side
        calls) and an outer solver implemented as a batched Torch recurrence
        (BiCGStab or FGMRES).  CA-GCR remains on the honest per-source path.
        """
        if self.with_cuda_qcu:
            return False
        if self.outer_solver not in ("bicgstab", "fgmres"):
            return False
        return True

    def solve_batch(self, sources: Any, outputs: Any, *,
                    source_indices: Sequence[int], batch_index: int,
                    tolerance: float) -> List[Dict[str, Any]]:
        """Solve one right-hand-side group through batched Torch operations."""
        from ._legacy_batch import solve_batch_sources
        return solve_batch_sources(
            self, sources, outputs, source_indices=source_indices,
            batch_index=batch_index, tolerance=tolerance)

    def solve(self, b: Optional[torch.Tensor] = None, x0: Optional[torch.Tensor] = None) -> torch.Tensor:
        # .contiguous() after the reshape: a non-contiguous b makes reshape
        # return a view, and the QCU bridge rejects non-contiguous fermion
        # arguments ("QCU fermion_in must be contiguous"). Guaranteeing the
        # layout here keeps every caller from having to know about it.
        if b is not None:
            self.b = b.reshape([12]+list(b.shape)[2:]).contiguous().clone()  # sc->e
            self.b_list[0] = self.b.clone()
        if x0 is not None:
            self._warm_x0 = x0.reshape(
                [12]+list(x0.shape)[2:]).contiguous().clone()  # sc->e
        else:
            self._warm_x0 = None
        self.levels_back()
        start_time = perf_counter()
        x = self.cycle()
        total_time = perf_counter() - start_time
        self.last_solve_report = {
            **self._cycle_stats,
            "backend": "torch",
            "variant": "legacy",
            "device": str(self.device_list[0]),
            "outer_solver": (
                "CA-GCR" if self.outer_solver == "ca-gcr" else
                "FGMRES(10)" if self.outer_solver == "fgmres" else
                "BiCGStab"),
            "outer_solver_selection": self.outer_solver,
            "residual_scope": "schur",
            "stop_criterion": (
                "native_absolute_residual"
                if self.outer_solver == "ca-gcr"
                else "relative_true_residual"
                if self.outer_solver == "fgmres"
                else "relative_schur_residual"),
            # CUDA ablation (8^3x16 c128, job 74933732): MG-only iteration
            # gain is BiCGStab 1.29x, FGMRES 9.06x, CA-GCR 4.32x.  The torch
            # hierarchy cannot reproduce those gains yet -- its 33-stencil
            # coarse hopping blocks are ~0.71x the norm of P^H A P and its
            # coarse solve has data-dependent early exits -- so this field
            # records the selected algorithm, not a performance claim.
            "outer_solver_note": (
                "Selected outer solver is recorded verbatim. The Torch "
                "Legacy hierarchy has not been shown to reproduce the CUDA "
                "MG-only iteration gains."),
            "tolerance": float(self.tol),
            "restart": int(self.num_restart),
            "coarse_max_iter": int(self.coarse_max_iter),
            "coarse_tolerance": float(self.coarse_tol),
            "initial_guess": "zero",
            "trace": False,
            "asset_identities": list(self.asset_identities),
            "solve_seconds": total_time,
        }
        print(f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Performance Statistics:")
        print(
            f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Total time: {total_time:.6f} seconds")
        print(
            f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n Final residual: {self.convergence_history[-1]:.2e}")
        return x.reshape([4, 3]+list(x.shape[-4:]))

    def plot(self, save_path=None):
        if self.rank == self.root:
            import matplotlib.pyplot as plt
            import numpy as np
            plt.figure(figsize=(10, 6))
            plt.title(
                f"PYQCU::SOLVER::LEGACY_MULTIGRID:\n convergence_history(mass={self.mass})\n self.dof_list:{self.dof_list}\n self.lat_size_list:{self.lat_size_list}\n self.dtype_list:{self.dtype_list}\n self.device_list:{self.device_list}", fontsize=12)
            plt.semilogy(range(1, len(self.convergence_history) + 1),
                         self.convergence_history, 'b-o', markersize=4, linewidth=2)
            plt.xlabel(
                f"Iteration*2(record two r_norm between x changes in one iteration)", fontsize=12)
            plt.ylabel('Residual Norm', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            if save_path is None:
                save_path = "convergence_history.png"
            plt.savefig(save_path, dpi=300)
            plt.close()
