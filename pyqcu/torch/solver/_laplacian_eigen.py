"""End-to-end solver for Laplacian eigenpairs -- connects ``laplacian_matvec``
to ``tr_lanczos``.

This module fills the previously missing link: ``pyqcu/torch/tools/_laplacian.py``
already provides the ``matvec``-level adapter and ``tr_lanczos`` provides the
Krylov base, but **no API** connected them into a usable entry point for "give
me n_conv lowest eigenpairs" (the QUDA counterpart is ``eigensolveQuda``). This
module provides that entry point.

## Field correspondence with QUDA ``eigensolveQuda`` / ``QudaEigParam``

Relevant fields in ``QudaEigParam`` (``include/quda.h:474-644``):

===============  ==========================  =================================
QUDA field       This function parameter     Description
===============  ==========================  =================================
``n_conv``       ``n_conv``                  How many **converged** eigenpairs
``n_kr``         ``ncv``                     Krylov space size (single-vector trajectory)
``tol``          ``tol``                     Relative residual tolerance
``spectrum``     ``spectrum``                ``QUDA_SPECTRUM_SR_EIG``/``LR_EIG``
``invert_param`` ``backend``/``gauge``/``boundary_phase``
                                             determines the operator; Laplacian-specific here
===============  ==========================  =================================

``eig_type`` (TRLM/BLKTRLM/TRLM3D/IRAM) is fixed in this function to
**single-vector thick-restart Lanczos** (equivalent to QUDA
``QUDA_EIG_TR_LANCZOS``, non-block); multiplicity of degenerate clusters is
unlocked one by one via explicit deflation (see below). ``use_poly_acc``/
``a_min``/``a_max`` (Chebyshev polynomial acceleration), ``max_restarts``,
``qr_tol``, ``require_convergence``, ``preserve_deflation``, ``use_dagger``/
``use_norm_op``/``use_pc`` are **not implemented**, and "not implemented" here
is an intentional boundary:

- ``max_restarts`` is covered by ``max_iter`` (matvec limit per Lanczos call);
  thick-restart is done by ``tr_lanczos``'s own ``ncv``/deflation.
- ``qr_tol`` is not applicable: this implementation does no QR iteration
  (single-vector Lanczos + explicit deflation).
- ``use_pc``/``use_poly_acc``/``a_min``/``a_max``: Chebyshev acceleration needs
  a **spectral cut point** (mapping the unwanted spectral segment to [-1,1] and
  placing the target segment outside the interval); the public API only has
  spectral lower/upper bounds and no cut-point semantics, so forcing it would
  amount to a fake acceleration where "parameters look active but actually only
  scale the starting point", and is therefore not provided.
- ``spectrum`` QUDA aliases: ``SR/LR/SM/LM`` are supported (SM/LM map to
  lowest/highest under the PSD Laplacian convention); ``LI/SI`` are degenerate
  on a real spectrum and are explicitly rejected.

## Why default ``atol`` is not None -- zero-mode operators

The lowest eigenvalue of a periodic 3D Laplacian is **exactly 0** (eigenvector
is the constant color vector). ``tr_lanczos``'s pure relative criterion is
``tol*max(|theta|, 1e-30)``, which degrades at lambda=0 to ``tol*1e-30 ~
1e-38``: either it runs the full ``max_iter`` (even though theta is already
exact), or it "converges" with lambda carrying O(eps) sign noise (physically
should be >= 0) -- **the caller cannot predict which side it lands on** (two
independent measurements are in the "tr_lanczos zero-mode criterion" section of
``skills/pyqcu-solver/SKILL.md``).

Zero modes are the norm rather than the exception for Laplacian (periodic
boundaries), so this function **defaults to ``atol=1e-8``**, turning the
criterion into ``max(tol*|lambda|, atol)`` and directly removing this
uncertainty. Passing ``atol=None`` reverts to the pure relative criterion and
issues a ``RuntimeWarning`` -- do this only when you explicitly know the
spectrum has no zero eigenvalue.

## Degeneracy: single-vector Lanczos resolves only "distinct" eigenvalues

In exact arithmetic single-vector Lanczos gives only one vector per distinct
eigenvalue. For the periodic 4^3 Laplacian the first three eigenvalues by
multiplicity are ``0, 2, 2`` (the second value has multiplicity 6), while bare
``tr_lanczos(k=3)`` returns ``0, 2, 4`` -- the third slot is filled by the next
**distinct** value and multiplicity information is lost. QUDA solves this with
block Lanczos (BLKTRLM/TRLM3D); here we use **explicit deflation**:

    A_j = A + sigma * sum_{i<j} u_i u_i^dag

shifting already-found directions up by sigma (sigma is set automatically from
``|lambda|_max`` estimated by repeated power iterations, ``sigma =
4*|lambda|_max + 1`` always satisfies sigma > lambda_max - lambda_min for the
spectral width), so the lowest eigenvalue of A_j is the next value to find
(including multiplicity). Each call starts a fresh Lanczos from a new random
start vector, independently.

## MPI

**Reduction conventions are inconsistent, and this is what this module must
handle explicitly.** Inside ``tr_lanczos``:

- ``beta = tools.norm(w)`` (``_lanczos.py:110``), the normalization of ``v0``
  (``:53``), and the true-residual verification (``:129``) use
  ``pyqcu.tools.norm``, which is a **global** MPI Allreduce
  (``pyqcu/torch/tools/_linalg.py:102-110``);
- but the H-matrix column ``col_all = _torch.matmul(Vm, Av...)`` (``:101``,
  ``:177``), the reorthogonalization coefficient ``_torch.vdot(u, w)``
  (``:108``), and ``H[0][0] = _torch.vdot(...)`` (``:56``) use **local** torch
  inner products.

In other words, ``_lanczos.py`` mixes "local projection matrix + global beta".
This combination is wrong under **true domain decomposition** (each rank holds
only part of the lattice): H is computed as one rank's partial sum of a global
inner product (~1/N of the true value), while beta remains global, so the two
are not on the same scale. On ranks with r>1, ``_torch.randn_like`` breakdown
injection also makes bases diverge across ranks. **This is not something this
module can fix** (``_lanczos.py`` is a no-edit file).

Therefore this module constrains multi-rank semantics explicitly with
``mpi_mode``:

``mpi_mode="auto"`` (default)
    Single rank: do nothing. Multiple ranks: use **replicated mode** -- at the
    call level, temporarily reduce ``pyqcu.tools.norm``/``vdot`` reductions to
    local (method below), so each rank independently runs the same computation
    on its own **full-lattice copy**, producing bitwise identical results to
    single rank and consistent across ranks. Prerequisite: **every rank holds
    the full lattice** (the only correct usage of the ``reference`` backend, see
    above).

``mpi_mode="replicated"``
    Explicitly request replicated mode (harmless even when size==1).

``mpi_mode="strict"``
    Do not touch reductions. Use only when you are sure you run on a single
    rank; with ``size > 1`` it issues a ``RuntimeWarning`` -- per the analysis
    above, results under domain decomposition are **untrustworthy**.

Replicated mode implementation: push a local context with
``process_grid=(1,1,1,1)`` and communicator size 1 onto the context stack of
``pyqcu.torch.tools._mpi_roll``. ``_linalg._communicator()`` prefers that
context's comm (``_linalg.py:15-26``), so Allreduce in
``tools.norm``/``tools.vdot`` degenerates to an identity copy and all
reductions become rank-local -- consistent with the already-local
``torch.matmul`` convention in ``_lanczos.py``.

**Domain decomposition (each rank holds only part of the lattice) is currently
unsupported**: ``lat_size`` is determined by ``x.shape``; although the
``cuda``/``kupl`` backends of ``laplacian_matvec`` include
``LatticeLaplacian::run_mpi`` (``cpp/cuda/qcu/include/lattice_laplacian.h:11``)
with ``MPI_Sendrecv`` halo exchange, ``_lanczos.py``'s local projection still
makes H wrong. Multi-rank measured numbers are in
``skills/pyqcu-solver/SKILL.md``.

**The caller's inner-product convention must also change in replicated mode.**
After reductions are lowered to local, the "physical inner product" is the
rank-local ``torch.vdot``; if the caller also uses ``pyqcu.tools.vdot`` (global
Allreduce) to compute ``<v_i, v_j>``, it will repeatedly accumulate size
full-lattice copies, pushing diagonal entries to ``size`` instead of 1.
``info["mpi_local_reductions"]`` is the switch for callers: when ``True`` use
local inner products, when ``False`` use ``pyqcu.tools.vdot``.

Replicated mode also requires all ranks to have bitwise identical start vectors,
so ``seed=None`` is pinned to ``_DEFAULT_MPI_SEED``; when passing ``v0``
explicitly, ensure ``v0`` matches across ranks yourself.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Deliberate exception for bare torch (the library normally requires
# `import pyqcu.cann as _torch` for NPU complex compatibility):
#   - `torch.Generator` / `randn(..., generator=...)` are used for
#     **reproducible fixed start vectors**, while `pyqcu.cann.randn`'s signature
#     (pyqcu/cann/__init__.py:254) does not accept a generator.
#   - Generation always happens on CPU before `.to(device)`, so it does not touch
#     NPU complex decomposition and does not violate "complex tensors must not
#     be created directly on NPU".
import torch

import pyqcu.cann as _torch
from pyqcu import tools

from ._lanczos import tr_lanczos
from ..tools._laplacian import laplacian_matvec

__all__ = ["laplacian_eigenpairs"]


_LOWEST_ALIASES = ("lowest", "smallest", "sr", "smallest_real",
                   "quda_spectrum_sr_eig", "sm", "smallest_magnitude",
                   "quda_spectrum_sm_eig")
_HIGHEST_ALIASES = ("highest", "largest", "lr", "largest_real",
                    "quda_spectrum_lr_eig", "lm", "largest_magnitude",
                    "quda_spectrum_lm_eig")
_IMAGINARY_ALIASES = ("li", "si", "largest_imaginary", "smallest_imaginary",
                      "quda_spectrum_li_eig", "quda_spectrum_si_eig")
_MPI_MODES = ("auto", "replicated", "strict")
# Across ranks all ranks must use the same start vector, otherwise Ritz
# trajectories diverge between ranks.
_DEFAULT_MPI_SEED = 20261202


class _LocalReductionComm:
    """Size-1 communicator: Allreduce degenerates to an identity copy.

    Used only to temporarily lower ``pyqcu.tools.norm``/``vdot`` reductions to
    rank-local, making ``tr_lanczos``'s "local H + global beta" convention
    self-consistent under replicated mode.
    """

    @staticmethod
    def Get_size() -> int:
        return 1

    @staticmethod
    def Get_rank() -> int:
        return 0

    @staticmethod
    def Allreduce(sendbuf=None, recvbuf=None, op=None) -> None:
        if recvbuf is not None and sendbuf is not None:
            recvbuf[...] = sendbuf


def _mpi_size() -> int:
    try:
        from mpi4py import MPI
    except Exception:                     # pragma: no cover - single host without mpi4py
        return 1
    try:
        return int(MPI.COMM_WORLD.Get_size())
    except Exception:                     # pragma: no cover
        return 1


@contextmanager
def _reduction_scope(mpi_mode: str, verbose: bool):
    """Configure the ``tools.norm``/``tools.vdot`` reduction convention according to ``mpi_mode``."""
    from pyqcu.torch.tools import _mpi_roll

    size = _mpi_size()
    if mpi_mode == "strict":
        if size > 1:
            warnings.warn(
                "PYQCU::SOLVER::LAPLACIENEIGEN: mpi_mode='strict' 且 size>1。"
                "tr_lanczos 的 H 矩阵列走本地 torch 内积、beta 走全局 tools.norm，"
                "域分解下这对组合不成比例；除非每个 rank 都持整格副本否则结果不可信。",
                RuntimeWarning, stacklevel=3)
        yield {"mpi_mode": "strict", "mpi_size": size, "local_reductions": False}
        return

    if size <= 1:
        yield {"mpi_mode": "single", "mpi_size": size, "local_reductions": False}
        return

    # size > 1 and replicated requested: refuse to fail silently under a context
    # that actually performs domain decomposition.
    active = _mpi_roll.current_context()
    if active is not None and getattr(active, "distributed", False):
        raise NotImplementedError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
            "检测到活动的分布式（域分解）roll 上下文。tr_lanczos 的投影矩阵列用本地 "
            "torch 内积、beta 用全局 MPI 范数，域分解下不成立，本模块无法在不改 "
            "_lanczos.py 的前提下修好。请用 mpi_mode='strict' 自行承担，"
            "或每个 rank 持整格副本并去掉该上下文。")

    if verbose:
        print("PYQCU::SOLVER::LAPLACIENEIGEN:\n "
              f"replicated 模式：size={size}，归约降为 rank 本地，"
              "要求每个 rank 持完整格点。")
    with _mpi_roll.distributed_roll(comm=_LocalReductionComm(),
                                   process_grid=(1, 1, 1, 1)):
        yield {"mpi_mode": "replicated", "mpi_size": size, "local_reductions": True}



def _normalize_spectrum(spectrum: str) -> str:
    token = str(spectrum).strip().lower().replace("-", "_").replace(" ", "_")
    if token in _LOWEST_ALIASES:
        return "lowest"
    if token in _HIGHEST_ALIASES:
        return "highest"
    if token in _IMAGINARY_ALIASES:
        # QUDA's LI/SI select by the imaginary part.  The gauge Laplacian is
        # Hermitian with a real spectrum, so every eigenvector has imaginary
        # part exactly zero and the two selectors are degenerate; returning a
        # real extremum under an imaginary-part name would silently redefine
        # the request.
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
            f"spectrum={spectrum!r}（QUDA LI/SI）不适用于实谱："
            "gauge Laplacian 是 Hermitian 且本征值全为实数，所有本征向量的"
            "虚部恒为 0，LI/SI 选择器退化。请用 'lowest'/'highest'。"
            "（SM/LM 已按 PSD 规范 Laplacian 映射到 lowest/highest。）")
    raise ValueError(
        "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
        f"spectrum={spectrum!r} 不支持；支持 'lowest'/'highest' 及其别名 "
        "SR/LR/SM/LM；QUDA 的 LI/SI 在实谱上退化，显式拒绝")


def _resolve_field(lattice: Any, dtype: Any, device: Any, seed: Optional[int]):
    """Normalize ``lattice`` into a random start vector of shape
    ``[3, Lx, Ly, Lz]``."""
    if lattice is None:
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n lattice 或 v0 必须给一个（定义算符作用域）")
    if isinstance(lattice, (int,)):
        extents = (3, int(lattice), int(lattice), int(lattice))
    else:
        extents = tuple(int(item) for item in lattice)
        if len(extents) == 3:
            extents = (3,) + extents
        elif len(extents) != 4:
            raise ValueError(
                "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
                f"lattice 必须是 int / [Lx,Ly,Lz] / [3,Lx,Ly,Lz]，收到 {tuple(lattice)}")
    if extents[0] != 3:
        raise ValueError(
            f"PYQCU::SOLVER::LAPLACIENEIGEN:\n 色维必须是 3，收到 {extents[0]}")
    out_dtype = _torch.complex128 if dtype is None else dtype
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
    # Generate on CPU (use an explicit generator only when seed is given;
    # cann.randn does not accept that parameter), then move to the target
    # device, ensuring cuda/npu backends get the same start vector.
    field = torch.randn(tuple(extents), dtype=out_dtype, generator=generator)
    if device is not None:
        field = field.to(device)
    return field


def _spectral_norm_estimate(matvec, v0, n_iter: int = 24) -> float:
    """Power iteration estimate of ``|lambda|_max`` (only magnitude needed, to
    bound the deflation shift sigma)."""
    v = v0 / tools.norm(v0)
    estimate = 0.0
    for _ in range(max(1, n_iter)):
        w = matvec(v)
        norm_w = tools.norm(w)
        if norm_w == 0.0:
            return estimate
        v = w / norm_w
        estimate = norm_w
    return float(estimate)


def _plain_lanczos_lowest(matvec, v0, *, max_iter: int, tol: float,
                          atol: Optional[float], verbose: bool = False):
    """Single-vector three-term-recurrence Lanczos, finding only the lowest
    eigenpair (no full reorthogonalization, no restart).

    Added for CPU large-lattice eigenvector generation. ``tr_lanczos`` does
    O(ncv) full reorthogonalizations per step; c128 complex matmul measured
    6-8 s/step on Kunpeng/torch 1.12.1 (L64, j~50), so 300 steps is
    unacceptable. The three-term recurrence needs only one matvec and a
    constant number of vector operations per step (~0.5 s/step), at the cost of
    basis vectors gradually losing orthogonality (producing ghost Ritz values)
    -- the effect on the **lowest** eigenpair is guarded by a direct true-
    residual verification at the end: a candidate Ritz vector is accepted only
    if it passes the independent ``matvec(vec) - lam*vec`` check.

    Used only for ``n_conv == 1``; multiple eigenpairs/multiplicity still go
    through ``tr_lanczos``.
    """
    if v0 is None:
        raise ValueError("PYQCU::SOLVER::PLAINLANCZOS:\n v0 is required")
    norm = tools.norm
    v = v0 / norm(v0)
    basis: List[Any] = [v]
    alphas: List[float] = []
    betas: List[float] = []
    n_mv = 1

    def _ritz():
        # torch.linalg.eigh on the tridiagonal Hessenberg: the same LAPACK
        # path `tr_lanczos._ritz` already uses, so no new dependency.  (Do not
        # use numpy.linalg.eigh here: it measured unusably slow in this
        # Kunpeng venv — a 400x400 real symmetric matrix did not return within
        # two minutes, which was the growing per-step cost of the eigensolve.)
        m = len(alphas)
        matrix = torch.zeros((m, m), dtype=torch.float64)
        for i in range(m):
            matrix[i, i] = float(alphas[i])
            if i + 1 < m:
                matrix[i, i + 1] = float(betas[i])
                matrix[i + 1, i] = float(betas[i])
        theta, vectors = torch.linalg.eigh(matrix)
        return float(theta[0]), vectors[:, :1].cpu().numpy()

    def _combine(vectors) -> Any:
        coeff = vectors[:, 0]
        out = basis[0] * float(coeff[0])
        for i in range(1, len(alphas)):
            out = out + float(coeff[i]) * basis[i]
        return out

    def _threshold(lam: float, factor: float) -> float:
        rel = factor * tol * max(abs(lam), 1e-30)
        return rel if atol is None else max(rel, float(atol))

    for j in range(int(max_iter)):
        w = matvec(basis[-1])
        n_mv += 1
        alpha = float(_torch.vdot(basis[-1], w).real)
        alphas.append(alpha)
        w = w - alpha * basis[-1]
        if j > 0:
            w = w - betas[-1] * basis[-2]
        beta = float(norm(w))
        betas.append(beta)
        if beta < 1e-14:
            break
        basis.append(w / beta)
        if (j + 1) % 10 == 0 and len(alphas) >= 5:
            lam, vectors = _ritz()
            estimate = abs(beta * float(vectors[-1, 0]))
            if verbose and ((j + 1) % 50 == 0 or estimate <= _threshold(lam, 1.0)):
                print(f"PYQCU::SOLVER::PLAINLANCZOS:\n mv={n_mv} "
                      f"lambda={lam:.12e} est_res={estimate:.3e}", flush=True)
            if estimate <= _threshold(lam, 1.0):
                vec = _combine(vectors)
                true_res = float(norm(matvec(vec) - lam * vec))
                n_mv += 1
                if true_res <= _threshold(lam, 100.0):
                    return ([lam], [vec],
                            {"matvecs": n_mv, "iterations": j + 2})
    if not alphas:
        raise RuntimeError("PYQCU::SOLVER::PLAINLANCZOS:\n no Lanczos steps ran")
    lam, vectors = _ritz()
    vec = _combine(vectors)
    return ([lam], [vec], {"matvecs": n_mv + 1, "iterations": len(alphas)})


def laplacian_eigenpairs(
    *,
    n_conv: int = 1,
    ncv: int = 32,
    tol: float = 1e-8,
    atol: Optional[float] = 1e-8,
    spectrum: str = "lowest",
    boundary_phase: Optional[Sequence[float]] = None,
    backend: str = "reference",
    gauge=None,
    device=None,
    dtype=None,
    lattice=None,
    v0=None,
    seed: Optional[int] = None,
    max_iter: int = 400,
    deflation_shift: Optional[float] = None,
    mpi_mode: str = "auto",
    verbose: bool = True,
    method: str = "tr_lanczos",
) -> Tuple[List[float], List[Any], Dict[str, Any]]:
    """Find the ``n_conv`` lowest (or highest) eigenpairs of the 3D Laplacian.

    This is the PyQCU counterpart of ``eigensolveQuda``: the operator is fixed
    to the 3D color-space Laplacian (``6x - sum_mu(forward + backward hop)``),
    and the remaining parameters align with ``QudaEigParam``'s
    ``n_conv``/``n_kr``/``tol``/``spectrum``.

    Args:
        n_conv: number of converged eigenpairs to find (QUDA ``QudaEigParam.n_conv``).
        ncv: Krylov space size (QUDA ``n_kr``). Used by each single-vector
            Lanczos call; must be ``>= 4`` (``tr_lanczos`` requires
            ``ncv >= 2k+2``, here ``k=1``). With heavily degenerate clusters
            ``ncv >= 2*n_conv + 2`` is recommended.
        tol: relative residual tolerance; criterion ``max(tol*|lambda|, atol)``.
        atol: absolute residual tolerance. **Default 1e-8, not None.** See the
            module docstring for the rationale: under periodic boundaries the
            Laplacian has lambda_min exactly 0, and the pure relative criterion
            ``tol*max(|lambda|,1e-30)`` degrades at lambda=0 to ~1e-38, causing
            the solver either to run the full ``max_iter`` or to return lambda
            with O(eps) sign noise. Passing ``None`` restores the old behavior
            and issues a ``RuntimeWarning`` (safe only when the spectrum truly
            has no zero eigenvalue).
        spectrum: ``"lowest"`` (default; aliases ``"smallest"``/``"sr"``) or
            ``"highest"`` (aliases ``"largest"``/``"lr"``). ``"highest"`` is
            implemented by solving the lowest spectrum of ``-A`` and negating,
            introducing no extra approximation.
        boundary_phase: four-direction boundary phases ``[px,py,pz,pt]``,
            ``+1`` periodic / ``-1`` antiperiodic. **Supported only by
            ``backend="reference"``** (native kernels are purely periodic, see
            ``_laplacian.py``); the time component does not enter the 3D operator.
        backend: ``"reference"`` (default) / ``"cuda"`` / ``"kupl"``.
        gauge: gauge field required by native backends
            ``[3,3,3,Lx,Ly,Lz]``.
        device: output device; defaults to follow the start vector.
        dtype: field dtype; defaults to ``complex128`` when ``lattice`` is given.
        lattice: used to build a random start vector: ``int``, ``[Lx,Ly,Lz]``
            or ``[3,Lx,Ly,Lz]``. Mutually exclusive with ``v0``.
        v0: explicit start vector (its shape defines the operator domain). When
            given, ``lattice`` is ignored.
        seed: seed for building the random start vector (reproducible).
        max_iter: matvec limit per Lanczos call (rough counterpart of QUDA
            ``max_restarts``).
        deflation_shift: deflation lifting amount sigma; default ``4*|lambda|_max + 1``
            (``|lambda|_max`` estimated by 24 power iterations). When given
            explicitly, the spectral norm is not estimated.
        mpi_mode: ``"auto"`` (default) / ``"replicated"`` / ``"strict"``, see
            the MPI section of the module docstring. In multi-rank + replicated
            mode all ranks must see the same start vector, so ``seed=None`` is
            pinned to ``_DEFAULT_MPI_SEED``.
        verbose: passed through to ``tr_lanczos`` (and additionally prints
            per-pair progress).

    Returns:
        ``(evals, evecs, info)``:

        - ``evals``: ``list[float]``, sorted by ``spectrum`` (``lowest``
          ascending, ``highest`` descending).
        - ``evecs``: ``list[Tensor]``, same shape as the operator domain, global
          norm 1, satisfying ``<v_i, v_j> = delta_ij`` (Gram-Schmidt +
          renormalization against existing vectors).
        - ``info``: dict. Primary keys follow this library's ``SolveResult``
          (``pyqcu/api/models.py:134``) snake_case style:

          - ``converged`` (bool): all eigenpair true residuals pass the gate.
          - ``iterations`` (int): cumulative matvec count (including deflation
            power iterations).
          - ``true_residuals`` (list[float]): per-pair ``||Av - lambda*v||``.
          - ``status`` (str): ``"converged"`` / ``"not_converged"``.
          - ``orthonormality_error`` (float): ``max|<v_i,v_j> - delta_ij|``.
          - plus ``spectrum``/``backend``/``n_conv``/``ncv``/``tol``/``atol``/
            ``deflation_shift``/``matvecs_lanczos``/``max_iter``.

          **Compatibility aliases**: the task-convention CamelCase keys
          ``Converged``/``Iterations``/``TrueResiduals`` also exist, with values
          bitwise identical to the snake_case primary keys.

    Raises:
        ValueError: invalid parameters (``n_conv < 1``, ``ncv`` too small,
            unknown ``spectrum``, neither ``v0`` nor ``lattice``, etc.).

    Notes:
        In exact arithmetic single-vector Lanczos gives one vector per
        **distinct** eigenvalue; this function unlocks multiplicity one by one
        via explicit deflation of ``A + sigma*sum u_i u_i^dag``. See the module
        docstring.
    """
    if int(n_conv) < 1:
        raise ValueError("PYQCU::SOLVER::LAPLACIENEIGEN:\n n_conv 必须 >= 1")
    n_conv = int(n_conv)
    if int(ncv) < 4:
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n ncv 必须 >= 4（tr_lanczos: ncv >= 2k+2, k=1）")
    if v0 is None and lattice is None:
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n lattice 或 v0 必须给一个")
    if atol is None:
        warnings.warn(
            "PYQCU::SOLVER::LAPLACIENEIGEN: atol=None 恢复纯相对判据；"
            "Laplacian 的零模（周期边界 λ_min = 0）在该判据下可能跑满 max_iter "
            "或返回带 O(eps) 符号噪声的本征值。除明确知道谱里没有 0 本征值外请传 atol。",
            RuntimeWarning,
            stacklevel=2,
        )

    method_token = str(method).strip().lower()
    if method_token not in ("tr_lanczos", "plain"):
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
            f"method={method!r} 不支持；只支持 'tr_lanczos' / 'plain'")
    if method_token == "plain" and int(n_conv) != 1:
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
            "method='plain' 只实现 n_conv == 1（三项递推不带 deflation 基）")
    mpi_mode_token = str(mpi_mode).strip().lower()
    if mpi_mode_token not in _MPI_MODES:
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
            f"mpi_mode={mpi_mode!r} 不支持；只支持 {list(_MPI_MODES)}")
    if mpi_mode_token == "auto":
        mpi_mode_token = "replicated" if _mpi_size() > 1 else "strict"
    if seed is None and _mpi_size() > 1:
        seed = _DEFAULT_MPI_SEED      # all ranks must share the same start vector

    spectrum_token = _normalize_spectrum(spectrum)
    sign = 1.0 if spectrum_token == "lowest" else -1.0

    # ---- Start vector ----
    start = v0 if v0 is not None else _resolve_field(lattice, dtype, device, seed)
    if dtype is not None and start.dtype != dtype:
        start = start.to(dtype)
    if device is not None and getattr(start, "device", None) != device:
        start = start.to(device)

    counters = {"matvecs": 0, "lanczos": 0}

    session = None
    if str(backend) != "reference":
        from pyqcu.torch.tools._laplacian import laplacian_matvec_session
        session = laplacian_matvec_session(
            start, backend=backend, gauge=gauge, device=device, dtype=None)

    def base_matvec(x):
        counters["matvecs"] += 1
        out = (session.matvec(x) if session is not None else
               laplacian_matvec(
                   x,
                   backend=backend,
                   gauge=gauge,
                   boundary_phase=boundary_phase,
                   device=device,
                   dtype=None,
               ))
        return out if sign > 0.0 else -out

    with _reduction_scope(mpi_mode_token, verbose) as reduction:
        # ---- Deflation sigma ----
        if n_conv > 1:
            if deflation_shift is not None:
                sigma = float(deflation_shift)
            else:
                estimate = _spectral_norm_estimate(base_matvec, start)
                sigma = 4.0 * abs(estimate) + 1.0
        else:
            sigma = 0.0

        kept: List[Any] = []
        evals: List[float] = []

        def deflated_matvec(x):
            out = base_matvec(x)
            if kept:
                # A + sigma*sum|u><u|: Hermitian, lifts already-found directions by sigma.
                for u in kept:
                    out = out + sigma * tools.vdot(u, x) * u
            return out

        def orthonormalize(x):
            y = x
            for _ in range(2):
                for u in kept:
                    y = y - tools.vdot(u, y) * u
            return y / tools.norm(y)

        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(int(seed) + 977)

        for index in range(n_conv):
            if index == 0:
                start_i = start
            else:
                start_i = torch.randn(tuple(start.shape), dtype=start.dtype,
                                      generator=generator)
                if start.device.type != "cpu":
                    start_i = start_i.to(start.device)
                start_i = orthonormalize(start_i)
            counters["lanczos"] += 1
            if method_token == "plain":
                theta, ritz, _plain_info = _plain_lanczos_lowest(
                    deflated_matvec, start_i, max_iter=int(max_iter),
                    tol=float(tol), atol=atol, verbose=verbose)
            else:
                theta, ritz = tr_lanczos(
                    matvec=deflated_matvec,
                    v0=start_i,
                    ncv=int(ncv),
                    k=1,
                    tol=float(tol),
                    max_iter=int(max_iter),
                    verbose=verbose,
                    atol=atol,
                )
            lam = float(theta[0])
            vec = orthonormalize(ritz[0])
            kept.append(vec)
            evals.append(-lam if sign < 0.0 else lam)
            if verbose:
                print(f"PYQCU::SOLVER::LAPLACIENEIGEN:\n pair {index + 1}/{n_conv} "
                      f"lambda={evals[-1]:.12e} matvecs={counters['matvecs']}")

        # Final convention: sort by requested spectral order (permuting evecs together)
        order = sorted(range(len(evals)), key=lambda i: evals[i],
                       reverse=(spectrum_token == "highest"))
        evals = [evals[i] for i in order]
        evecs = [kept[i] for i in order]

        # ---- True residuals / orthonormality ----
        true_residuals: List[float] = []
        for lam, vec in zip(evals, evecs):
            residual = (session.matvec(vec) if session is not None else
                        laplacian_matvec(
                            vec, backend=backend, gauge=gauge,
                            boundary_phase=boundary_phase,
                            device=device, dtype=None)) - lam * vec
            counters["matvecs"] += 1
            true_residuals.append(float(tools.norm(residual)))

        ortho_error = 0.0
        for i in range(len(evecs)):
            for j in range(len(evecs)):
                overlap = abs(complex(tools.vdot(evecs[i], evecs[j])))
                target = 1.0 if i == j else 0.0
                ortho_error = max(ortho_error, abs(overlap - target))

    if session is not None:
        session.close()

    def gate(lam: float) -> float:
        relative = float(tol) * max(abs(lam), 1e-30)
        return relative if atol is None else max(relative, float(atol))

    converged = all(res <= gate(lam) for res, lam in zip(true_residuals, evals))

    info: Dict[str, Any] = {
        "converged": bool(converged),
        "iterations": int(counters["matvecs"]),
        "true_residuals": true_residuals,
        "status": "converged" if converged else "not_converged",
        "orthonormality_error": float(ortho_error),
        "spectrum": spectrum_token,
        "backend": str(backend),
        "n_conv": n_conv,
        "ncv": int(ncv),
        "tol": float(tol),
        "atol": None if atol is None else float(atol),
        "deflation_shift": float(sigma),
        "matvecs_lanczos": int(counters["matvecs"]),
        "max_iter": int(max_iter),
        "mpi_mode": reduction["mpi_mode"],
        "mpi_size": int(reduction["mpi_size"]),
        "mpi_local_reductions": bool(reduction["local_reductions"]),
    }
    # Task-convention CamelCase aliases: bitwise identical to the snake_case primary keys
    info["Converged"] = info["converged"]
    info["Iterations"] = info["iterations"]
    info["TrueResiduals"] = list(info["true_residuals"])
    return evals, evecs, info
