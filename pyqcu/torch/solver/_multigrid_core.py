"""Strict aggregation multigrid reference implementation.

This module corresponds to the algorithmic skeleton of QUDA ``Transfer``,
``DiracCoarse``, and ``MG``, implemented with PyTorch tensors as a
verifiable reference path on CPU/CUDA. It coexists with
``LegacyMultigrid``: the Legacy path retains the original flat ``E``
degree-of-freedom / 33-point implementation, while this module explicitly
retains

* the fine-spin -> coarse-spin mapping (Wilson/Clover: 4 -> 2);
* repeated CGS orthogonalization per aggregate and per coarse-spin block;
* ``P``, ``R=P^dagger`` and ``D_c=R D_f P``;
* local ``X``, forward/backward ``Y``, ``X^{-1}``, and ``Yhat``;
* the even/odd Schur complement at each level;
* MR smoothing, recursive V-cycle, and flexible GMRES outer iteration.

When ``setup_operator="schur"`` is explicitly set, the first level uses
QUDA MATPC's compact odd layout ``[dof, X, Y, Z, T/2]``, and subsequent
levels perform Galerkin coarsening directly on ``R S_o P``; this new path
coexists with the retained old ``use_parity=True`` full-coarse
implementation.

The canonical tensor layout is ``[dof, X, Y, Z, T]``, with the last four
axes always spacetime. For compatibility with PyQCU's existing
``[spin, color, ...]`` input, the public solver also accepts and returns
``[spin, color, X, Y, Z, T]``. Coarse-operator materialization can be
disabled by default because column-by-column ``RDP`` probing on large
lattices costs O(coarse_grid_volume * coarse_dof); when disabled,
``apply`` still strictly executes the matrix-free ``R(D(P(x)))``.
"""
# BACKEND-DIVERGENCE (Strict-MG, 2026-12-18):
# Strict-MultiGrid was **factually deprecated on 2026-12-09** (construction
# emits StrictMultigridDeprecationWarning; for reference/comparison only, never
# a default or production-optimization target). This file is the Torch/Python
# reference implementation: explicit Spin 4->2 mapping, Y/X/Yhat assets,
# full-field/Schur dual layouts; native CUDA/KUPL Strict implementations share
# the mathematical skeleton but differ in engineering: CUDA uses native kernels
# + mr_smooth + non-blocking halo/event overlap, KUPL uses 1D optimal-step
# Richardson smoothing + blocking Sendrecv (see
# docs/kupl_vs_cuda_algorithms_20261114.md §7). Therefore Torch Strict and
# native Strict iteration counts, residual trajectories, and setup assets
# cannot be compared item by item; do not use Torch Strict numbers to judge
# native Strict or Legacy-MG performance/convergence. Legacy-MG is the current
# default route (and Torch Legacy itself differs from native Legacy, see the
# header of _legacy_multigrid.py).

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import wraps
from itertools import product
from math import prod
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pyqcu.cann as _torch
from pyqcu import lattice, tools
from pyqcu.torch import dslash
from pyqcu._multigrid_warnings import (
    warn_excessive_multigrid_levels,
    warn_strict_multigrid_deprecated,
)


Tensor = Any
Coord = Tuple[int, int, int, int]
Shape4 = Tuple[int, int, int, int]
BlockKey = Tuple[int, int, int, int]
_QCU_DIAGONAL_PAIRS = (
    (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)
)


def _distributed_roll_method(method: Callable[..., Any]) -> Callable[..., Any]:
    """Run a hierarchy method inside its distributed roll context."""
    @wraps(method)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute the wrapped hierarchy method inside its distributed roll context."""
        with self._distributed_roll_scope():
            return method(self, *args, **kwargs)

    return wrapped


class QcuStrictAssetBinding:
    """Own strict CUDA assets and bind stable pointers into ``set_ptrs``.

    The owner's lifetime must cover all backend calls. By default it retains
    only runtime-required ``Yhat/(X,X^-1)`` plus recursive inter-level ``V``;
    raw ``Y`` remains a setup/diagnostic asset and does not enter solve-time
    device memory. ``close`` clears only slots still pointing to this object,
    avoiding overwriting later owners.
    """

    def __init__(self, set_ptrs: Tensor, assets: Sequence[Dict[str, Any]],
                 start_level: int = 1, retain_raw_links: bool = False):
        from pyqcu.cuda import define

        self.set_ptrs = set_ptrs
        self.start_level = int(start_level)
        self.retain_raw_links = bool(retain_raw_links)
        self._owned: List[Tensor] = []
        self._bound: List[Tuple[int, int]] = []
        self._closed = False
        self.omitted_raw_bytes = 0

        level_count = len(assets) + 1
        if (level_count < 2 or level_count > 5 or self.start_level < 1 or
                self.start_level >= level_count):
            raise ValueError(
                "strict QCU binding 要求 2..5 层且 start_level 指向 coarse 层")
        if int(set_ptrs.numel()) < define._SET_PTRS_SIZE_:
            raise ValueError("set_ptrs 长度不足 strict 四槽资产区")
        if getattr(set_ptrs.device, "type", str(set_ptrs.device)) != "cpu":
            raise ValueError("set_ptrs 必须是 CPU int64 张量")

        first_transition = self.start_level - 1
        for transition in range(first_transition, len(assets)):
            base = (define._SET_PTRS_STRICT_COARSE_BASE_ +
                    transition * define._SET_PTRS_STRICT_STRIDE_)
            for slot in range(define._SET_PTRS_STRICT_STRIDE_):
                set_ptrs[base + slot] = 0

        def bind(slot: int, tensor: Optional[Tensor], label: str) -> None:
            if tensor is None:
                raise ValueError(f"strict QCU 资产 {label} 缺失")
            if getattr(tensor.device, "type", str(tensor.device)) != "cuda":
                raise ValueError(
                    f"strict QCU 资产 {label} 必须在 CUDA 设备上，"
                    f"得到 {tensor.device}")
            if not tensor.is_contiguous():
                raise ValueError(f"strict QCU 资产 {label} 必须 contiguous")
            pointer = int(tensor.data_ptr())
            if pointer == 0:
                raise ValueError(f"strict QCU 资产 {label} 指针为空")
            set_ptrs[slot] = pointer
            self._owned.append(tensor)
            self._bound.append((slot, pointer))

        for transition in range(first_transition, len(assets)):
            asset = assets[transition]
            base = (define._SET_PTRS_STRICT_COARSE_BASE_ +
                    transition * define._SET_PTRS_STRICT_STRIDE_)
            preconditioned = asset.get("preconditioned_links")
            onsite = asset.get("onsite_pair")
            bind(base + define._SET_PTRS_STRICT_PRECONDITIONED_LINKS_,
                 preconditioned, f"transition {transition} Yhat")
            bind(base + define._SET_PTRS_STRICT_ONSITE_PAIR_,
                 onsite, f"transition {transition} onsite_pair")
            raw = asset.get("raw_links")
            if self.retain_raw_links:
                bind(base + define._SET_PTRS_STRICT_RAW_LINKS_, raw,
                     f"transition {transition} raw Y")
            else:
                # raw Y and Yhat have identical shape/dtype, so the latter
                # exactly quantifies the device memory saved.
                self.omitted_raw_bytes += (
                    int(preconditioned.numel()) *
                    int(preconditioned.element_size()))
            # C++ reads transition L's V when recursing from level L to L+1.
            if transition >= self.start_level:
                bind(base + define._SET_PTRS_STRICT_NULL_,
                     asset.get("null_vectors"),
                     f"transition {transition} null_vectors")

        unique = {int(tensor.data_ptr()): tensor for tensor in self._owned}
        self.resident_bytes = sum(
            int(tensor.numel()) * int(tensor.element_size())
            for tensor in unique.values())

    @property
    def closed(self) -> bool:
        """True after :meth:`close`; the binding owns native strict asset slots."""
        return self._closed

    def memory_report(self) -> Dict[str, int]:
        """Return a snapshot of the binding's memory accounting."""
        return {
            "resident_bytes": int(self.resident_bytes),
            "omitted_raw_bytes": int(self.omitted_raw_bytes),
            "bound_tensor_count": len(self._owned),
        }

    def close(self) -> None:
        """Release the native strict assets; safe to call more than once."""
        if self._closed:
            return
        for slot, pointer in self._bound:
            if int(self.set_ptrs[slot]) == pointer:
                self.set_ptrs[slot] = 0
        self._bound.clear()
        self._owned.clear()
        self._closed = True

    def __enter__(self) -> "QcuStrictAssetBinding":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _shape4(shape: Sequence[int]) -> Shape4:
    if len(shape) != 4:
        raise ValueError(f"需要四维时空尺寸，得到 {tuple(shape)}")
    result = tuple(int(x) for x in shape)
    if any(x <= 0 for x in result):
        raise ValueError(f"时空尺寸必须为正数，得到 {result}")
    return result  # type: ignore[return-value]


def _site_index(coord: Coord, shape: Shape4) -> int:
    index = 0
    for value, extent in zip(coord, shape):
        index = index * extent + value
    return index


def _all_coords(shape: Shape4) -> Iterable[Coord]:
    return product(*(range(extent) for extent in shape))  # type: ignore[return-value]


def _zero_key(ndim: int = 4) -> BlockKey:
    return (0,) * ndim  # type: ignore[return-value]


def _signed_displacement(value: int, extent: int) -> int:
    """Fold a displacement modulo ``extent`` into a readable signed displacement."""
    if extent == 1:
        return 0
    value %= extent
    if value > extent // 2:
        value -= extent
    return value


def _roll_field(field: Tensor, displacement: BlockKey) -> Tensor:
    """Periodic shift returning ``out[c] = field[c + displacement]``."""
    result = field
    for dim, delta in enumerate(displacement):
        if delta:
            from pyqcu.torch.tools import _mpi_roll
            result = _mpi_roll.roll(
                result, shifts=-delta, dims=1 + dim)
    return result


def _roll_field_batch(field: Tensor, displacement: BlockKey) -> Tensor:
    """Batched variant for ``[B,dof,X,Y,Z,T]`` fields."""
    result = field
    for dim, delta in enumerate(displacement):
        if delta:
            from pyqcu.torch.tools import _mpi_roll
            result = _mpi_roll.roll(
                result, shifts=-delta, dims=2 + dim)
    return result


def _roll_site_tensor(field: Tensor, shift: BlockKey) -> Tensor:
    """Shift an ``[*, X, Y, Z, T]`` tensor by output index ``c <- c-shift``."""
    result = field
    for dim, delta in enumerate(shift):
        if delta:
            from pyqcu.torch.tools import _mpi_roll
            result = _mpi_roll.roll(
                result, shifts=delta, dims=2 + dim)
    return result


def _active_global_shape(shape: Shape4) -> Shape4:
    """Return the global coarse shape when a distributed setup is active."""
    from pyqcu.torch.tools import _mpi_roll
    return _mpi_roll.global_shape(shape)


def _callable_is_distributed(value: Any) -> bool:
    """Inspect a callable/object chain for a distributed halo marker."""
    seen: set[int] = set()
    candidates = [value]
    for _ in range(4):
        next_candidates: List[Any] = []
        for candidate in candidates:
            if candidate is None or id(candidate) in seen:
                continue
            seen.add(id(candidate))
            if bool(getattr(candidate, "is_distributed", False)):
                return True
            owner = getattr(candidate, "__self__", None)
            if owner is not None:
                next_candidates.append(owner)
            next_candidates.append(getattr(candidate, "operator", None))
        candidates = next_candidates
    return False


def _matvec_block(matrix: Tensor, vector: Tensor) -> Tensor:
    """Batched local matrix application with matrix layout ``[out, in, X, Y, Z, T]``."""
    return _torch.einsum("ijxyzt,jxyzt->ixyzt", matrix, vector)


def _matvec_block_batch(matrix: Tensor, vector: Tensor) -> Tensor:
    """Site-matrix action on ``[B,dof,X,Y,Z,T]`` fields."""
    return _torch.einsum("ijxyzt,bjxyzt->bixyzt", matrix, vector)


def _matvec_block_chunked(matrix: Tensor, vector: Tensor,
                          extent: int, chunk: int = 4096) -> Tensor:
    """Apply a site matrix in flattened-site chunks."""
    matrix_flat = matrix.reshape(*(int(x) for x in matrix.shape[:2]), -1)
    vector_flat = vector.reshape(int(vector.shape[0]), -1)
    result = _torch.zeros_like(vector_flat)
    for start in range(0, int(matrix_flat.shape[-1]), chunk):
        stop = min(int(matrix_flat.shape[-1]), start + chunk)
        local = matrix_flat[:, :, start:stop]
        if local.dtype != vector_flat.dtype:
            local = local.to(dtype=vector_flat.dtype)
        result[:, start:stop] = _torch.einsum(
            "ijn,jn->in", local, vector_flat[:, start:stop])
    return result.reshape(vector.shape)


def _matvec_block_batch_chunked(matrix: Tensor, vector: Tensor,
                                extent: int, chunk: int = 4096) -> Tensor:
    """Batched variant of :func:`_matvec_block_chunked`."""
    matrix_flat = matrix.reshape(
        *(int(x) for x in matrix.shape[:2]), -1)
    vector_flat = vector.reshape(
        int(vector.shape[0]), int(vector.shape[1]), -1)
    result = _torch.zeros_like(vector_flat)
    for start in range(0, int(matrix_flat.shape[-1]), chunk):
        stop = min(int(matrix_flat.shape[-1]), start + chunk)
        local = matrix_flat[:, :, start:stop]
        if local.dtype != vector_flat.dtype:
            local = local.to(dtype=vector_flat.dtype)
        result[:, :, start:stop] = _torch.einsum(
            "ijn,bjn->bin", local, vector_flat[:, :, start:stop])
    return result.reshape(vector.shape)


def _matvec_block_adjoint_chunked(matrix: Tensor, vector: Tensor,
                                  extent: int, chunk: int = 4096) -> Tensor:
    """Adjoint site-matrix action in last-axis chunks."""
    matrix_flat = matrix.reshape(
        *(int(x) for x in matrix.shape[:2]), -1)
    vector_flat = vector.reshape(int(vector.shape[0]), -1)
    result = _torch.zeros_like(vector_flat)
    for start in range(0, int(matrix_flat.shape[-1]), chunk):
        stop = min(int(matrix_flat.shape[-1]), start + chunk)
        local = _adjoint_site(matrix_flat[:, :, start:stop])
        if local.dtype != vector_flat.dtype:
            local = local.to(dtype=vector_flat.dtype)
        result[:, start:stop] = _torch.einsum(
            "ijn,jn->in", local, vector_flat[:, start:stop])
    return result.reshape(vector.shape)


def _matmul_site(left: Tensor, right: Tensor) -> Tensor:
    """Batched local matrix multiplication; both matrices use layout ``[row, col, X, Y, Z, T]``."""
    return _torch.einsum("ijxyzt,jkxyzt->ikxyzt", left, right)


def _adjoint_site(matrix: Tensor) -> Tensor:
    return matrix.conj().transpose(0, 1)


def _sum_block_axes(value: Tensor) -> Tensor:
    """Sum over intra-block axes of ``[Cx,bx,Cy,by,Cz,bz,Ct,bt]``."""
    result = value
    for dim in (7, 5, 3, 1):
        result = result.sum(dim=dim)
    return result


def _relative_norm(numerator: Tensor, denominator: Tensor, floor: float = 1e-30) -> float:
    num = float(_torch.norm(numerator).item())
    den = float(_torch.norm(denominator).item())
    return num / max(den, floor)


def _call_matvec(operator: Any, value: Tensor) -> Tensor:
    if hasattr(operator, "apply"):
        return operator.apply(value)
    if hasattr(operator, "matvec"):
        return operator.matvec(value)
    return operator(value)


def _global_orthogonalise(vectors: Tensor, normalize: bool = True) -> Tensor:
    """Global repeated-CGS orthogonalization of a set of full-field vectors.

    QUDA can perform global orthogonalization in ``generateNullVectors`` and
    by default does it once more after the setup solve; this is a different
    level from the aggregate-local orthogonalization inside
    ``StrictTransfer``. Here we use ``tools.vdot``, so under MPI the inner
    product remains global rather than orthogonalizing only on the current
    rank.
    """
    if vectors.ndim < 2:
        raise ValueError("null vectors 至少需要 [Nvec, ...] 两个维度")
    result = vectors.clone()
    eps = 1e-30
    for current_index in range(int(result.shape[0])):
        vector = result[current_index].clone()
        for previous_index in range(current_index):
            coefficient = tools.vdot(result[previous_index], vector)
            vector = vector - coefficient * result[previous_index]
        if normalize:
            norm = float(tools.norm(vector))
            if norm <= eps:
                raise ValueError(
                    f"null vector {current_index} 在全局正交化后退化，无法归一化")
            vector = vector / norm
        result[current_index] = vector
    return result


def _normalise_null_shape(null_vectors: Tensor, fine_spin: int,
                          fine_color: int, fine_shape: Shape4) -> Tensor:
    """Normalize to ``[Nvec, fine_spin, fine_color, X, Y, Z, T]``."""
    expected = tuple(fine_shape)
    if null_vectors.ndim == 6:
        if tuple(null_vectors.shape[-4:]) != expected:
            raise ValueError(
                f"null vectors 时空尺寸 {tuple(null_vectors.shape[-4:])} != {expected}")
        if int(null_vectors.shape[1]) != fine_spin * fine_color:
            raise ValueError(
                f"null vectors 自由度 {null_vectors.shape[1]} != "
                f"{fine_spin}*{fine_color}")
        return null_vectors.reshape(
            int(null_vectors.shape[0]), fine_spin, fine_color, *expected)
    if null_vectors.ndim == 7:
        if tuple(null_vectors.shape[-4:]) != expected:
            raise ValueError(
                f"null vectors 时空尺寸 {tuple(null_vectors.shape[-4:])} != {expected}")
        if tuple(int(x) for x in null_vectors.shape[1:3]) != (fine_spin, fine_color):
            raise ValueError(
                f"null vectors spin/color={tuple(null_vectors.shape[1:3])} != "
                f"({fine_spin}, {fine_color})")
        return null_vectors
    raise ValueError(
        "null vectors 必须是 [Nvec, fine_dof, X,Y,Z,T] 或 "
        "[Nvec, fine_spin, fine_color, X,Y,Z,T]")


def _cg_orthogonalise(matrix: Tensor, passes: int,
                      normalize: bool = True) -> Tensor:
    """Repeated-CGS core of QUDA block_orthogonalize.cuh.

    ``matrix`` is ``[n_block, local_dim, nvec]``. The first pass uses B; later
    passes use the previous pass's V; each vector first undergoes CGS against
    preceding vectors, then normalization.
    """
    if passes < 1:
        raise ValueError(f"n_block_ortho 必须 >= 1，得到 {passes}")
    n_block, local_dim, nvec = (int(matrix.shape[0]), int(matrix.shape[1]),
                                int(matrix.shape[2]))
    # Reuse the caller's matrix as the first read-only source and keep only
    # one destination buffer per CGS pass.  The previous implementation kept
    # both a cloned source and a cloned work matrix, which doubled the peak
    # allocation for the large c128 hierarchy setup.
    source = matrix
    eps = 1e-30
    for _ in range(passes):
        new = _torch.zeros_like(source)
        for j in range(nvec):
            vector = source[:, :, j].clone()
            for i in range(j):
                coefficient = _torch.einsum(
                    "nk,nk->n", new[:, :, i].conj(), vector)
                vector = vector - coefficient.unsqueeze(1) * new[:, :, i]
            if normalize:
                norm = _torch.norm(vector, dim=1)
                safe_norm = norm.clone()
                safe_norm[safe_norm < eps] = 1.0
                new[:, :, j] = vector / safe_norm.unsqueeze(1)
            else:
                new[:, :, j] = vector
        source = new
    return source


class StrictTransfer:
    """QUDA aggregate transfer ``P/R``.

    For Wilson/Clover, typical parameters are ``fine_spin=4``,
    ``fine_color=3``, ``coarse_spin=2``, ``spin_block_size=2``. ``nvec`` is
    the number of colors per coarse-spin block, so the total coarse DOF is
    ``2*nvec``, unlike the old implementation's convention of calling it
    directly ``E``.
    """

    def __init__(self, null_vectors: Tensor, fine_shape: Sequence[int],
                 fine_spin: int = 4, fine_color: int = 3,
                 coarse_spin: Optional[int] = None,
                 block_size: Sequence[int] = (2, 2, 2, 2),
                 spin_block_size: Optional[int] = None,
                 n_block_ortho: int = 2,
                 normalize: bool = True,
                 offload_basis: bool = False,
                 verbose: bool = False):
        self.fine_shape = _shape4(fine_shape)
        self.fine_spin = int(fine_spin)
        self.fine_color = int(fine_color)
        if self.fine_spin <= 0 or self.fine_color <= 0:
            raise ValueError("fine_spin/fine_color 必须为正数")
        self.block_size = _shape4(block_size)
        if any(n % b for n, b in zip(self.fine_shape, self.block_size)):
            raise ValueError(
                f"fine_shape={self.fine_shape} 不能被 block_size={self.block_size} 整除")
        self.coarse_shape = tuple(n // b for n, b in
                                  zip(self.fine_shape, self.block_size))
        if coarse_spin is None:
            coarse_spin = 2 if self.fine_spin >= 2 else 2
        self.coarse_spin = int(coarse_spin)
        if self.coarse_spin <= 0:
            raise ValueError("coarse_spin 必须为正数")
        if spin_block_size is None:
            spin_block_size = 0 if self.fine_spin == 1 and self.coarse_spin == 2 else self.fine_spin // self.coarse_spin
        self.spin_block_size = int(spin_block_size)
        self.spin_map_table = [
            [self.spin_map(spin, parity) for parity in (0, 1)]
            for spin in range(self.fine_spin)
        ]
        if self.spin_block_size == 0:
            if not (self.fine_spin == 1 and self.coarse_spin == 2):
                raise ValueError("spin_block_size=0 只用于 staggered 1->2 映射")
        elif self.fine_spin != self.coarse_spin * self.spin_block_size:
            raise ValueError(
                f"fine_spin={self.fine_spin} != coarse_spin*spin_block_size="
                f"{self.coarse_spin * self.spin_block_size}")

        self.B = _normalise_null_shape(
            null_vectors, self.fine_spin, self.fine_color, self.fine_shape)
        self.nvec = int(self.B.shape[0])
        if self.nvec <= 0:
            raise ValueError("至少需要一个 null vector")
        if self.spin_block_size == 0:
            aggregate_volume = prod(self.block_size)
            if aggregate_volume % 2:
                raise ValueError(
                    "staggered 1->2 聚合要求 block 内 fine site 数为偶数")
            local_dim = self.fine_color * (aggregate_volume // 2)
        else:
            local_dim = (self.spin_block_size * self.fine_color *
                         prod(self.block_size))
        if self.nvec > local_dim:
            raise ValueError(
                f"nvec={self.nvec} 超过每个 coarse-spin aggregate 的局部维数 "
                f"{local_dim}")
        self.coarse_dof = self.coarse_spin * self.nvec
        self.fine_dof = self.fine_spin * self.fine_color
        if self.coarse_spin > 2 and self.spin_block_size == 0:
            raise ValueError("staggered coarse_spin 目前必须为 2")

        self.fine_to_coarse: List[int] = []
        self.coarse_to_fine: List[List[int]] = [
            [] for _ in range(prod(self.coarse_shape))]
        for coord in _all_coords(self.fine_shape):
            coarse_coord = tuple(c // b for c, b in zip(coord, self.block_size))
            coarse_index = _site_index(coarse_coord, self.coarse_shape)  # type: ignore[arg-type]
            fine_index = _site_index(coord, self.fine_shape)
            self.fine_to_coarse.append(coarse_index)
            self.coarse_to_fine[coarse_index].append(fine_index)

        self.V = self._block_orthogonalise(
            passes=int(n_block_ortho), normalize=normalize)
        self.basis_offloaded = bool(offload_basis)
        if self.basis_offloaded:
            self.B = self.B.cpu()
        self.n_block_ortho = int(n_block_ortho)
        self.verbose = bool(verbose)
        if self.verbose:
            print(
                "PYQCU::SOLVER::STRICT_MG::TRANSFER:\n "
                f"fine={self.fine_shape}, coarse={self.coarse_shape}, "
                f"spin {self.fine_spin}->{self.coarse_spin}, nvec={self.nvec}, "
                f"block={self.block_size}, CGS passes={self.n_block_ortho}")

    def spin_map(self, fine_spin: int, parity: int = 0) -> int:
        """Map a fine spin index (and parity when ``spin_block_size==0``) to coarse spin."""
        if self.spin_block_size == 0:
            return int(parity)
        return int(fine_spin) // self.spin_block_size

    def _block_orthogonalise(self, passes: int, normalize: bool) -> Tensor:
        """Organize B by QUDA aggregate/chirality and perform repeated CGS."""
        dtype = self.B.dtype
        device = self.B.device
        bx, by, bz, bt = self.block_size
        cx, cy, cz, ct = self.coarse_shape
        # Allocate the C++ blocked layout once and expose the Python
        # [fine_spin, fine_color, coarse_spin, nvec, X, Y, Z, T] view over
        # the same storage.  This removes the hierarchy-sized copy that
        # to_qcu_blocked() previously made for every transfer.
        blocked = _torch.zeros(
            size=[self.coarse_dof, self.fine_dof,
                  cx, bx, cy, by, cz, bz, ct, bt],
            dtype=dtype, device=device)
        self._qcu_blocked_storage = blocked
        V = blocked.reshape(
            self.coarse_spin, self.nvec, self.fine_spin, self.fine_color,
            *self.coarse_shape, bx, by, bz, bt).reshape(
                self.coarse_spin, self.nvec, self.fine_spin, self.fine_color,
                *self.fine_shape).permute(2, 3, 0, 1, 4, 5, 6, 7)

        # Wilson/Clover fast path: all fine spin within the same coarse-spin
        # block belong to the same aggregate, so reshape/permute directly into
        # a batched matrix.
        if self.spin_block_size != 0:
            for coarse_spin in range(self.coarse_spin):
                s0 = coarse_spin * self.spin_block_size
                s1 = s0 + self.spin_block_size
                block = self.B[:, s0:s1].reshape(
                    self.nvec, self.spin_block_size, self.fine_color,
                    cx, bx, cy, by, cz, bz, ct, bt)
                block = block.permute(
                    3, 5, 7, 9, 0, 1, 2, 4, 6, 8, 10).contiguous()
                local_dim = self.spin_block_size * self.fine_color * prod(self.block_size)
                matrix = block.reshape(-1, self.nvec, local_dim).transpose(1, 2)
                # The transpose above turns [block,nvec,local] into
                # [block,local,nvec], matching the CGS core.
                matrix = _cg_orthogonalise(matrix, passes, normalize=normalize)
                matrix = matrix.transpose(1, 2).reshape(
                    cx, cy, cz, ct, self.nvec, self.spin_block_size,
                    self.fine_color, bx, by, bz, bt)
                block = matrix.permute(
                    4, 5, 6, 0, 7, 1, 8, 2, 9, 3, 10).contiguous()
                block = block.reshape(
                    self.nvec, self.spin_block_size, self.fine_color,
                    *self.fine_shape)
                V[s0:s1, :, coarse_spin] = block.permute(
                    1, 2, 0, 3, 4, 5, 6)
            return V

        # Staggered 1->2 slow reference path: each coarse-spin collects only
        # fine sites of the corresponding checkerboard parity in the aggregate.
        for coarse_coord in _all_coords(self.coarse_shape):
            ranges = [
                range(c * b, (c + 1) * b)
                for c, b in zip(coarse_coord, self.block_size)
            ]
            fine_sites = list(product(*ranges))
            for coarse_spin in range(self.coarse_spin):
                entries: List[Tensor] = []
                for coord in fine_sites:
                    parity = sum(coord) & 1
                    if parity != coarse_spin:
                        continue
                    for color in range(self.fine_color):
                        entries.append(self.B[(slice(None), 0, color, *coord)])
                if not entries:
                    continue
                matrix = _torch.stack(entries, dim=0).unsqueeze(0)
                matrix = _cg_orthogonalise(
                    matrix, passes, normalize=normalize)[0]
                cursor = 0
                for coord in fine_sites:
                    if (sum(coord) & 1) != coarse_spin:
                        continue
                    for color in range(self.fine_color):
                        V[(0, color, coarse_spin, slice(None), *coord)] = matrix[cursor]
                        cursor += 1
        return V

    def _coarse_structured(self, coarse: Tensor) -> Tensor:
        if coarse.ndim == 5 and int(coarse.shape[0]) == self.coarse_dof:
            return coarse.reshape(self.coarse_spin, self.nvec, *self.coarse_shape)
        if (coarse.ndim == 6 and
                tuple(int(x) for x in coarse.shape[:2]) ==
                (self.coarse_spin, self.nvec) and
                tuple(int(x) for x in coarse.shape[-4:]) == self.coarse_shape):
            return coarse
        raise ValueError(
            f"coarse field 应为 [{self.coarse_dof},*coarse_shape] 或 "
            f"[{self.coarse_spin},{self.nvec},*coarse_shape]，得到 {tuple(coarse.shape)}")

    def _fine_structured(self, fine: Tensor) -> Tensor:
        if fine.ndim == 5 and int(fine.shape[0]) == self.fine_dof:
            return fine.reshape(self.fine_spin, self.fine_color, *self.fine_shape)
        if (fine.ndim == 6 and
                tuple(int(x) for x in fine.shape[:2]) ==
                (self.fine_spin, self.fine_color) and
                tuple(int(x) for x in fine.shape[-4:]) == self.fine_shape):
            return fine
        raise ValueError(
            f"fine field 应为 [{self.fine_dof},*fine_shape] 或 "
            f"[{self.fine_spin},{self.fine_color},*fine_shape]，得到 {tuple(fine.shape)}")

    def prolong_spin_color(self, coarse: Tensor) -> Tensor:
        """Expand coarse spin-color components into the fine spin-color basis."""
        dtype = coarse.dtype
        device = coarse.device
        coarse_sc = self._coarse_structured(coarse)
        if coarse_sc.dtype != self.V.dtype or coarse_sc.device != self.V.device:
            coarse_sc = coarse_sc.to(dtype=self.V.dtype, device=self.V.device)
        expanded = coarse_sc
        for dim, block in enumerate(self.block_size):
            expanded = expanded.repeat_interleave(block, dim=2 + dim)
        fine = _torch.zeros(
            size=[self.fine_spin, self.fine_color, *self.fine_shape],
            dtype=coarse_sc.dtype, device=coarse_sc.device)
        for spin in range(self.fine_spin):
            coarse_spin = self.spin_map(spin, 0)
            if self.spin_block_size == 0:
                # The coarse-spin of full-field staggered P is determined by
                # fine-site parity; its slow path uses explicit site assignment
                # to keep the semantics clear.
                for coord in _all_coords(self.fine_shape):
                    for color in range(self.fine_color):
                        fine[(spin, color, *coord)] = _torch.einsum(
                            "v,v->", self.V[(spin, color, sum(coord) & 1,
                                              slice(None), *coord)],
                            expanded[(sum(coord) & 1, slice(None), *coord)])
            else:
                for color in range(self.fine_color):
                    fine[spin, color] = _torch.einsum(
                        "vxyzt,vxyzt->xyzt",
                        self.V[spin, color, coarse_spin], expanded[coarse_spin])
        return fine.to(dtype=dtype, device=device)

    def prolong(self, coarse: Tensor) -> Tensor:
        """Prolong a coarse field to the fine field (``P``)."""
        return self.prolong_spin_color(coarse).reshape(self.fine_dof, *self.fine_shape)

    P = prolong

    def to_qcu_blocked(self, dtype: Any = None, device: Any = None) -> Tensor:
        """Export the blocked ``V`` layout required by C++ QCU transfer kernels.

        The Python reference stores the orthogonalized basis as
        ``[fine_spin, fine_color, coarse_spin, nvec, X, Y, Z, T]``, while
        ``multigrid_restrict/prolong`` read C-order
        ``[E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt]``. Here ``E`` is
        ``coarse_spin*nvec`` and ``e`` is ``fine_spin*fine_color``; only axis
        reordering and per-physical-axis splitting are performed, without
        changing values or conjugation conventions.

        The result is always contiguous and can be passed directly as the
        ``null_vecs`` argument of ``qcu.applyMultigridRestrictQcu``/
        ``qcu.applyMultigridProLongQcu``. By default it keeps the
        orthogonalized basis dtype/device; explicit arguments are used for
        cross-precision or cross-device export.
        """
        blocked = getattr(self, "_qcu_blocked_storage", None)
        if blocked is None:
            cx, cy, cz, ct = self.coarse_shape
            bx, by, bz, bt = self.block_size
            blocked = self.V.permute(2, 3, 0, 1, 4, 5, 6, 7).reshape(
                self.coarse_dof, self.fine_dof,
                cx, bx, cy, by, cz, bz, ct, bt).contiguous()
        if dtype is not None or device is not None:
            blocked = blocked.to(
                dtype=blocked.dtype if dtype is None else dtype,
                device=blocked.device if device is None else device)
        return blocked

    @property
    def qcu_blocked_shape(self) -> Tuple[int, ...]:
        """Return the static shape of ``to_qcu_blocked`` for C++ ABI guards."""
        cx, cy, cz, ct = self.coarse_shape
        bx, by, bz, bt = self.block_size
        return (self.coarse_dof, self.fine_dof,
                cx, bx, cy, by, cz, bz, ct, bt)

    # Semantic aliases: callers may view this as "export QCU null vector" or
    # "convert layout".
    as_qcu_null_vectors = to_qcu_blocked

    def offload_qcu_blocked(self) -> None:
        """Move the canonical blocked basis to CPU and rebuild ``V`` there."""
        blocked = getattr(self, "_qcu_blocked_storage", None)
        if blocked is None:
            blocked = self.to_qcu_blocked()
        if str(blocked.device) == "cpu":
            return
        blocked = blocked.cpu()
        self._qcu_blocked_storage = blocked
        cx, cy, cz, ct = self.coarse_shape
        bx, by, bz, bt = self.block_size
        self.V = blocked.reshape(
            self.coarse_spin, self.nvec,
            self.fine_spin, self.fine_color,
            cx, bx, cy, by, cz, bz, ct, bt).reshape(
                self.coarse_spin, self.nvec,
                self.fine_spin, self.fine_color,
                *self.fine_shape).permute(2, 3, 0, 1, 4, 5, 6, 7)

    def restrict_spin_color(self, fine: Tensor) -> Tensor:
        """Project fine spin-color components onto the coarse basis."""
        dtype = fine.dtype
        device = fine.device
        fine_sc = self._fine_structured(fine)
        if fine_sc.dtype != self.V.dtype or fine_sc.device != self.V.device:
            fine_sc = fine_sc.to(dtype=self.V.dtype, device=self.V.device)
        coarse = _torch.zeros(
            size=[self.coarse_spin, self.nvec, *self.coarse_shape],
            dtype=fine_sc.dtype, device=fine_sc.device)
        bx, by, bz, bt = self.block_size
        cx, cy, cz, ct = self.coarse_shape
        if self.spin_block_size != 0:
            # Batch the vector axis: each spin/color pair contracts all Nvec
            # components in one einsum-like broadcast instead of rebuilding the
            # same aggregate blocks once per vector.  This matters for
            # recursive strict setup, where R is applied to every coarse basis.
            for coarse_spin in range(self.coarse_spin):
                spins = [s for s in range(self.fine_spin)
                         if self.spin_map(s, 0) == coarse_spin]
                for spin in spins:
                    for color in range(self.fine_color):
                        product_field = (
                            self.V[spin, color, coarse_spin].conj() *
                            fine_sc[spin, color])
                        blocked = product_field.reshape(
                            self.nvec, cx, bx, cy, by, cz, bz, ct, bt)
                        coarse[coarse_spin] = (
                            coarse[coarse_spin] +
                            blocked.sum(dim=(2, 4, 6, 8)))
            return coarse.to(dtype=dtype, device=device)

        # Staggered 1->2 slow path: a coarse-spin component owns only one
        # checkerboard parity inside each aggregate.  Keep the explicit site
        # loop because its parity map is not a pure block sum.
        for coarse_spin in range(self.coarse_spin):
            for vector in range(self.nvec):
                accum: Optional[Tensor] = None
                for spin in range(self.fine_spin):
                    for color in range(self.fine_color):
                        product_field = self.V[
                            spin, color, coarse_spin, vector].conj() * fine_sc[
                                spin, color]
                        value = _torch.zeros(
                            size=self.coarse_shape, dtype=product_field.dtype,
                            device=product_field.device)
                        for coarse_coord in _all_coords(self.coarse_shape):
                            ranges = [
                                range(c * b, (c + 1) * b)
                                for c, b in zip(
                                    coarse_coord, self.block_size)
                            ]
                            for coord in product(*ranges):
                                if (sum(coord) & 1) == coarse_spin:
                                    value[coarse_coord] = (
                                        value[coarse_coord] +
                                        product_field[coord])
                        accum = value if accum is None else accum + value
                if accum is not None:
                    coarse[coarse_spin, vector] = accum
        return coarse.to(dtype=dtype, device=device)

    def restrict(self, fine: Tensor) -> Tensor:
        """Restrict a fine field to the coarse field (``R``)."""
        return self.restrict_spin_color(fine).reshape(self.coarse_dof, *self.coarse_shape)

    R = restrict

    def prolong_parity(self, coarse: Tensor, parity: int) -> Tensor:
        """Prolong a full coarse field to the specified fine parity.

        This corresponds to ``P`` after QUDA
        ``Transfer::setSiteSubset(PARITY, parity)``: ``V`` and the input coarse
        field are still defined on the full lattice, and only the output fine
        field is single-parity. Returns checkerboard compact layout
        ``[fine_dof, fine_volume/2]``.
        """
        parity = int(parity)
        if parity not in (0, 1):
            raise ValueError(f"parity 必须是 0/1，得到 {parity}")
        checkerboard = Checkerboard(self.fine_shape)
        return checkerboard.extract(self.prolong(coarse), parity)

    def restrict_parity(self, fine: Tensor, parity: int) -> Tensor:
        """Restrict the specified fine parity to a full coarse field.

        ``fine`` may be full ``[fine_dof,*fine_shape]`` or checkerboard
        compact layout ``[fine_dof,fine_volume/2]``. Full input reads only the
        specified parity; output is always ``[coarse_dof,*coarse_shape]`` and
        does not permanently shrink the coarse-grid geometry.
        """
        parity = int(parity)
        if parity not in (0, 1):
            raise ValueError(f"parity 必须是 0/1，得到 {parity}")
        checkerboard = Checkerboard(self.fine_shape)
        if (fine.ndim == 2 and int(fine.shape[0]) == self.fine_dof and
                int(fine.shape[1]) == checkerboard.volume):
            full = checkerboard.embed(fine, parity, self.fine_dof)
        elif (fine.ndim == 5 and int(fine.shape[0]) == self.fine_dof and
              tuple(int(x) for x in fine.shape[-4:]) == self.fine_shape):
            compact = checkerboard.extract(fine, parity)
            full = checkerboard.embed(compact, parity, self.fine_dof)
        else:
            raise ValueError(
                "single-parity fine field 应为 "
                f"[{self.fine_dof},{checkerboard.volume}] 或 "
                f"[{self.fine_dof},*{self.fine_shape}]，得到 {tuple(fine.shape)}")
        return self.restrict(full)

    def orthogonality_error(self) -> float:
        """Return the maximum non-identity error over all aggregate/coarse-spin Gram matrices."""
        worst = 0.0
        for coarse in _all_coords(self.coarse_shape):
            ranges = [
                range(c * b, (c + 1) * b)
                for c, b in zip(coarse, self.block_size)
            ]
            sites = list(product(*ranges))
            for coarse_spin in range(self.coarse_spin):
                gram = _torch.zeros(
                    size=[self.nvec, self.nvec], dtype=self.V.dtype,
                    device=self.V.device)
                if self.spin_block_size == 0:
                    sites_for_spin = [site for site in sites
                                      if (sum(site) & 1) == coarse_spin]
                    spins = range(self.fine_spin)
                else:
                    sites_for_spin = sites
                    spins = [spin for spin in range(self.fine_spin)
                             if self.spin_map(spin, 0) == coarse_spin]
                for spin in spins:
                    for color in range(self.fine_color):
                        local = _torch.stack([
                            self.V[(spin, color, coarse_spin, vector, *site)]
                            for vector in range(self.nvec)
                            for site in sites_for_spin
                        ]).reshape(self.nvec, len(sites_for_spin))
                        gram = gram + _torch.einsum(
                            "ik,jk->ij", local.conj(), local)
                identity = _torch.eye(
                    self.nvec, dtype=self.V.dtype, device=self.V.device)
                worst = max(worst, float(_torch.norm(gram - identity).item()))
        return worst


@dataclass
class _Level:
    index: int
    operator: Any
    transfer: Optional[StrictTransfer]
    spin: int
    color: int
    shape: Shape4


class _FineOperator:
    """Normalize a PyQCU fine dslash or user callable into a flat-field operator."""

    def __init__(self, matvec: Callable[[Tensor], Tensor], shape: Shape4,
                 spin: int, color: int,
                 diagonal: Optional[Tensor] = None,
                 adjoint: Optional[Callable[[Tensor], Tensor]] = None,
                 batch_matvec: Optional[Callable[[Tensor], Tensor]] = None,
                 diagonal_inv_dtype: Optional[Any] = None):
        self._matvec = matvec
        self.shape = shape
        self.spin = int(spin)
        self.color = int(color)
        self.dof = self.spin * self.color
        self._diagonal = diagonal
        self._adjoint = adjoint
        self._batch_matvec = batch_matvec
        self._diagonal_inv_dtype = diagonal_inv_dtype
        self._diagonal_inv: Dict[Tuple[Any, Any], Tensor] = {}
        self.is_distributed = bool(
            _callable_is_distributed(matvec) or
            _callable_is_distributed(batch_matvec))

    def apply(self, value: Tensor) -> Tensor:
        """Apply the operator to one field."""
        return _call_matvec(self._matvec, value)

    matvec = apply

    def batch_apply(self, value: Tensor) -> Tensor:
        """Apply to a ``[B, dof, ...]`` block.

        Falls back to a per-member loop when the operator has no batch callable;
        the output shape always matches the input block.
        """
        expected = (self.dof, *self.shape)
        if value.ndim != 6 or tuple(int(x) for x in value.shape[1:]) != expected:
            raise ValueError(
                f"batch fine field 应为 [B,{self.dof},*{self.shape}]，"
                f"得到 {tuple(value.shape)}")
        if self._batch_matvec is None:
            return _torch.stack([self.apply(item) for item in value], dim=0)
        result = _call_matvec(self._batch_matvec, value)
        if tuple(int(x) for x in result.shape) != tuple(int(x) for x in value.shape):
            raise ValueError("fine_batch_matvec 必须保持输入 shape")
        return result

    matvec_batch = batch_apply

    def adjoint_apply(self, value: Tensor) -> Tensor:
        """Apply the adjoint; raises when the operator did not provide one."""
        if self._adjoint is None:
            raise RuntimeError("fine operator 未提供 adjoint")
        return _call_matvec(self._adjoint, value)

    def diagonal(self, reference: Optional[Tensor] = None) -> Tensor:
        """Return the on-site diagonal (identity when not provided)."""
        if self._diagonal is not None:
            return self._diagonal
        if reference is None:
            raise RuntimeError("缺少 reference，无法构造 fine identity diagonal")
        return _torch.eye(self.dof, dtype=reference.dtype,
                          device=reference.device).reshape(
                              self.dof, self.dof, 1, 1, 1, 1).expand(
                                  self.dof, self.dof, *self.shape)

    def diagonal_apply(self, value: Tensor) -> Tensor:
        """Apply the on-site diagonal block to a field."""
        dtype = value.dtype
        device = value.device
        matrix = self.diagonal(value)
        work = value
        if work.dtype != matrix.dtype or work.device != matrix.device:
            work = work.to(dtype=matrix.dtype, device=matrix.device)
        return _matvec_block(matrix, work).to(dtype=dtype, device=device)

    def diagonal_inverse(self, reference: Tensor) -> Tensor:
        """Return the batched inverse of the on-site diagonal.

        The inverse is cached per device/dtype and computed in chunks so a full
        complex128 temporary does not dominate setup memory.
        """
        matrix = self.diagonal(reference)
        key = (matrix.device, matrix.dtype)
        if key not in self._diagonal_inv:
            site_matrix = matrix.permute(2, 3, 4, 5, 0, 1).reshape(-1, self.dof, self.dof)
            target_dtype = (
                matrix.dtype if self._diagonal_inv_dtype is None
                else self._diagonal_inv_dtype)
            # Chunk the batched inverse: a single full-lattice temporary is
            # larger than the inverse itself and is the limiting allocation
            # for c128 16x32x32x48 setup.  The optional compact cache dtype
            # avoids retaining a second full complex128 diagonal.
            inverse = _torch.zeros(
                site_matrix.shape, dtype=target_dtype, device=site_matrix.device)
            chunk = 4096
            for start in range(0, int(site_matrix.shape[0]), chunk):
                stop = min(int(site_matrix.shape[0]), start + chunk)
                inverse[start:stop] = _torch.linalg_inv(
                    site_matrix[start:stop]).to(dtype=target_dtype)
            self._diagonal_inv[key] = inverse.reshape(
                *self.shape, self.dof, self.dof).permute(4, 5, 0, 1, 2, 3).contiguous()
        return self._diagonal_inv[key]

    def diagonal_inv_apply(self, value: Tensor) -> Tensor:
        """Apply the cached inverse of the on-site diagonal."""
        dtype = value.dtype
        device = value.device
        matrix = self.diagonal_inverse(value)
        work = value
        if work.dtype != matrix.dtype or work.device != matrix.device:
            return _matvec_block_chunked(
                matrix, value, self.shape[3]).to(dtype=dtype, device=device)
        return _matvec_block(matrix, work).to(dtype=dtype, device=device)

    def diagonal_inv_apply_batch(self, value: Tensor) -> Tensor:
        """Apply the inverse diagonal to a batch block."""
        dtype = value.dtype
        device = value.device
        matrix = self.diagonal_inverse(value)
        work = value
        if work.dtype != matrix.dtype or work.device != matrix.device:
            return _matvec_block_batch_chunked(
                matrix, value, self.shape[3]).to(dtype=dtype, device=device)
        return _matvec_block_batch(matrix, work).to(dtype=dtype, device=device)

    def diagonal_adjoint_apply(self, value: Tensor) -> Tensor:
        """Apply the adjoint of the local diagonal block."""
        dtype = value.dtype
        device = value.device
        matrix = _adjoint_site(self.diagonal(value))
        work = value
        if work.dtype != matrix.dtype or work.device != matrix.device:
            work = work.to(dtype=matrix.dtype, device=matrix.device)
        return _matvec_block(matrix, work).to(dtype=dtype, device=device)

    def diagonal_inverse_adjoint_apply(self, value: Tensor) -> Tensor:
        """Apply ``(D_diag^{-1})^dagger``, used for the compact Schur adjoint."""
        dtype = value.dtype
        device = value.device
        matrix = self.diagonal_inverse(value)
        return _matvec_block_adjoint_chunked(
            matrix, value, self.shape[3]).to(dtype=dtype, device=device)


class _LeftPreconditionedOperator:
    """Full-field ``X^{-1}D``, the first-order object QUDA uses for coarse PC
    operators.

    It still acts on the full lattice; unlike the parity Schur
    ``I-Hhat_pq Hhat_qp``, its support is only one hop, so ``R (X^{-1}D) P``
    can still be stored as coarse ``X/Y``.
    """

    def __init__(self, operator: Any):
        self.operator = operator
        self.shape = _shape4(operator.shape)
        self.spin = int(operator.spin)
        self.color = int(operator.color)
        self.dof = int(operator.dof)
        self.is_distributed = bool(
            getattr(operator, "is_distributed", False))

    def apply(self, value: Tensor) -> Tensor:
        if hasattr(self.operator, "preconditioned_full_apply"):
            return self.operator.preconditioned_full_apply(value)
        return self.operator.diagonal_inv_apply(
            _call_matvec(self.operator, value))

    matvec = apply
    preconditioned_full_apply = apply

    def batch_apply(self, value: Tensor) -> Tensor:
        if hasattr(self.operator, "preconditioned_full_apply_batch"):
            return self.operator.preconditioned_full_apply_batch(value)
        if hasattr(self.operator, "batch_apply"):
            image = self.operator.batch_apply(value)
        else:
            image = _torch.stack([
                _call_matvec(self.operator, item) for item in value], dim=0)
        if hasattr(self.operator, "diagonal_inv_apply_batch"):
            return self.operator.diagonal_inv_apply_batch(image)
        return _torch.stack([
            self.operator.diagonal_inv_apply(item) for item in image], dim=0)

    matvec_batch = batch_apply

    def adjoint_apply(self, value: Tensor) -> Tensor:
        if not hasattr(self.operator, "adjoint_apply"):
            raise RuntimeError("源算子未提供 adjoint")
        if not hasattr(self.operator, "diagonal_inverse_adjoint_apply"):
            raise RuntimeError("源算子未提供 diagonal inverse adjoint")
        transformed = self.operator.diagonal_inverse_adjoint_apply(value)
        return self.operator.adjoint_apply(transformed)

    def diagonal_apply(self, value: Tensor) -> Tensor:
        return value

    diagonal_inv_apply = diagonal_apply
    diagonal_adjoint_apply = diagonal_apply
    diagonal_inverse_adjoint_apply = diagonal_apply


class StrictCoarseOperator:
    """Galerkin coarse operator and QUDA-style ``X/Y/Yhat`` metadata.

    ``blocks[d]`` uses the target-site convention
    ``(D_c x)(q) += blocks[d](q) x(q+d)``. Hence ``Y_forward`` and
    ``Y_backward`` are target-site coefficients convenient for matrix-free
    action verification; ``Yhat_backward`` is additionally converted to
    QUDA's link storage position ``q-d`` so ``preconditioned_apply`` can take
    its adjoint via backward gather. This preserves both the Python
    reference's direct ``RDP`` semantics and QUDA's backward-link coordinate
    and left/right multiplication conventions.
    """

    def __init__(self, transfer: StrictTransfer, fine_operator: Any,
                 materialize: bool = False, support_tol: float = 1e-12,
                 max_materialize_elements: int = 50_000_000,
                 verbose: bool = False):
        self.transfer = transfer
        self.fine_operator = fine_operator
        self.shape = transfer.coarse_shape
        self.spin = transfer.coarse_spin
        self.color = transfer.nvec
        self.dof = transfer.coarse_dof
        self.support_tol = float(support_tol)
        self.max_materialize_elements = int(max_materialize_elements)
        if self.max_materialize_elements <= 0:
            raise ValueError("max_materialize_elements 必须为正数")
        self.verbose = bool(verbose)
        self.is_distributed = bool(
            getattr(fine_operator, "is_distributed", False))
        self.blocks: Optional[Dict[BlockKey, Tensor]] = None
        self.X: Optional[Tensor] = None
        self.X_inv: Optional[Tensor] = None
        self.Y_forward: Optional[List[Tensor]] = None
        self.Y_backward: Optional[List[Tensor]] = None
        self.Y_backward_storage: Optional[List[Tensor]] = None
        self.Yhat_forward: Optional[List[Tensor]] = None
        self.Yhat_backward: Optional[List[Tensor]] = None
        self._strict_packed_assets: Optional[Dict[str, Any]] = None
        self._distributed_roll_context: Optional[Tuple[Any, Shape4]] = None
        self._dense: Optional[Tensor] = None
        if materialize:
            self.build()
        self._remember_distributed_roll_context()

    def _remember_distributed_roll_context(self) -> None:
        """Retain setup geometry so raw-link export can rebuild correctly."""
        if not self.is_distributed:
            return
        from pyqcu.torch.tools import _mpi_roll

        context = _mpi_roll.current_context()
        if context is not None and context.distributed:
            self._distributed_roll_context = (
                context.comm, tuple(context.process_grid))

    def _ensure_materialized(self) -> None:
        """Materialize blocks inside the original distributed roll context."""
        if self.blocks is not None:
            return
        record = self._distributed_roll_context
        if record is None:
            self.build()
            return
        from pyqcu.torch.tools import _mpi_roll

        comm, grid = record
        with _mpi_roll.distributed_roll(comm, grid, None):
            self.build()

    def _asset_reference(self) -> Tensor:
        """Return a resident asset that defines the operator dtype/device."""
        cached = self._strict_packed_assets
        if cached is not None and cached.get("preconditioned_links") is not None:
            return cached["preconditioned_links"]
        if self.Yhat_forward:
            return self.Yhat_forward[0]
        if self.X is not None:
            return self.X
        if self.blocks:
            return next(iter(self.blocks.values()))
        return self.transfer.V

    def apply(self, value: Tensor) -> Tensor:
        if value.ndim != 5 or int(value.shape[0]) != self.dof:
            raise ValueError(
                f"粗场应为 [{self.dof}, X,Y,Z,T]，得到 {tuple(value.shape)}")
        if self.blocks is None:
            if self._strict_packed_assets is not None:
                return self.diagonal_apply(
                    self.preconditioned_full_apply(value))
            fine = self.transfer.prolong(value)
            result = _call_matvec(self.fine_operator, fine)
            return self.transfer.restrict(result)
        return self.apply_decomposed(value)

    matvec = apply

    def batch_apply(self, value: Tensor) -> Tensor:
        expected = (self.dof, *self.shape)
        if value.ndim != 6 or tuple(int(x) for x in value.shape[1:]) != expected:
            raise ValueError(
                f"batch coarse field 应为 [B,{self.dof},*{self.shape}]，"
                f"得到 {tuple(value.shape)}")
        if self.blocks is None:
            if self._strict_packed_assets is not None:
                return self.diagonal_apply_batch(
                    self.preconditioned_full_apply_batch(value))
            return _torch.stack([self.apply(item) for item in value], dim=0)
        dtype = value.dtype
        device = value.device
        work = value
        reference = self._asset_reference()
        if work.dtype != reference.dtype or work.device != reference.device:
            work = work.to(dtype=reference.dtype, device=reference.device)
        result = _torch.zeros_like(work)
        for displacement, block in self.blocks.items():
            result = result + _matvec_block_batch(
                block, _roll_field_batch(work, displacement))
        return result.to(dtype=dtype, device=device)

    matvec_batch = batch_apply

    def apply_decomposed(self, value: Tensor) -> Tensor:
        """Apply the decomposed (link-wise) form of the coarse operator."""
        if self.blocks is None:
            raise RuntimeError("coarse operator 尚未 materialize")
        dtype = value.dtype
        device = value.device
        work = value
        reference = self._asset_reference()
        if work.dtype != reference.dtype or work.device != reference.device:
            work = work.to(dtype=reference.dtype, device=reference.device)
        result = _torch.zeros_like(work)
        for displacement, block in self.blocks.items():
            result = result + _matvec_block(block, _roll_field(work, displacement))
        return result.to(dtype=dtype, device=device)

    def adjoint_apply(self, value: Tensor) -> Tensor:
        if self.blocks is None:
            if not hasattr(self.fine_operator, "adjoint_apply"):
                raise RuntimeError("fine operator 未提供 adjoint，且 coarse 未 materialize")
            fine = self.transfer.prolong(value)
            result = self.fine_operator.adjoint_apply(fine)
            return self.transfer.restrict(result)
        dtype = value.dtype
        device = value.device
        work = value
        reference = self._asset_reference()
        if work.dtype != reference.dtype or work.device != reference.device:
            work = work.to(dtype=reference.dtype, device=reference.device)
        result = _torch.zeros_like(work)
        for displacement, block in self.blocks.items():
            coefficient = _roll_site_tensor(_adjoint_site(block), displacement)
            result = result + _matvec_block(
                coefficient, _roll_field(work, tuple(-x for x in displacement)))
        return result.to(dtype=dtype, device=device)

    Mdag = adjoint_apply

    def build(self) -> "StrictCoarseOperator":
        """Probe ``RDP`` column by column and organize blocks by coarse displacement."""
        if self.blocks is not None:
            return self
        one_block_elements = self.dof * self.dof * prod(self.shape)
        if one_block_elements > self.max_materialize_elements:
            raise MemoryError(
                "逐列 materialize coarse operator 的一个位移块需要 "
                f"{one_block_elements:,} 个元素，超过上限 "
                f"{self.max_materialize_elements:,}；请使用 "
                "materialize_coarse=False 且 use_parity=False，或提高 "
                "max_materialize_elements")
        dtype = self.transfer.V.dtype
        device = self.transfer.V.device
        blocks: Dict[BlockKey, Tensor] = {}
        zero = _zero_key()
        blocks[zero] = _torch.zeros(
            size=[self.dof, self.dof, *self.shape], dtype=dtype, device=device)
        stored_elements = one_block_elements
        from pyqcu.torch.tools import _mpi_roll

        context = _mpi_roll.current_context()
        global_shape = (
            tuple(self.shape) if context is None
            else context.global_shape(self.shape))
        nsite = prod(global_shape)
        local_targets = list(_all_coords(self.shape))
        probes = 0
        for global_source in _all_coords(global_shape):
            source_index = _site_index(global_source, global_shape)
            local_source = (
                tuple(global_source) if context is None
                else context.local_coordinate(global_source, self.shape))
            for source_dof in range(self.dof):
                probe = _torch.zeros(
                    size=[self.dof, *self.shape], dtype=dtype, device=device)
                if local_source is not None:
                    probe[(source_dof, *local_source)] = 1.0
                image = self._apply_matrix_free(probe)
                for target_coord in local_targets:
                    vector = image[(slice(None), *target_coord)]
                    if float(_torch.norm(vector).item()) <= self.support_tol:
                        continue
                    global_target = tuple(
                        int(target_coord[d]) + (
                            int(context.rank_coordinate[d]) *
                            int(self.shape[d])
                            if context is not None else 0)
                        for d in range(4))
                    displacement = tuple(
                        _signed_displacement(
                            global_source[d] - global_target[d],
                            global_shape[d])
                        for d in range(4))
                    key = displacement  # type: ignore[assignment]
                    if key not in blocks:
                        if stored_elements + one_block_elements > self.max_materialize_elements:
                            raise MemoryError(
                                "materialize coarse operator 的位移块总存储量将达到 "
                                f"{stored_elements + one_block_elements:,} 个元素，"
                                f"超过上限 {self.max_materialize_elements:,}；请使用 "
                                "materialize_coarse=False 且 use_parity=False，或提高 "
                                "max_materialize_elements")
                        blocks[key] = _torch.zeros(
                            size=[self.dof, self.dof, *self.shape],
                            dtype=image.dtype, device=image.device)
                        stored_elements += one_block_elements
                    blocks[key][(slice(None), source_dof, *target_coord)] = vector
                probes += 1
            if (self.verbose and
                    (source_index + 1) % max(1, nsite // 8) == 0):
                print(
                    "PYQCU::SOLVER::STRICT_MG::COARSE:\n "
                    f"Galerkin probes {probes}/{nsite * self.dof}")
        self.blocks = blocks
        self.X = blocks[zero]
        self._build_links()
        if self.verbose:
            print(
                "PYQCU::SOLVER::STRICT_MG::COARSE:\n "
                f"support displacements={sorted(blocks)}, probes={probes}")
        return self

    def _apply_matrix_free(self, value: Tensor) -> Tensor:
        fine = self.transfer.prolong(value)
        image = _call_matvec(self.fine_operator, fine)
        return self.transfer.restrict(image)

    def to_qcu_stencil(self, dtype: Any = None, device: Any = None,
                       strict: bool = True) -> Tuple[Tensor, Tensor, Tensor]:
        """Export the QCU wide 33-point coarse operator as ``(sit, hop_nn, hop_diag)``.

        The ``blocks[d]`` convention is
        ``(D_c x)(q) += blocks[d](q) x(q+d)``. QCU wide-kernel storage order
        is:

        * ``sit[E,E,X,Y,Z,T]``: ``d=(0,0,0,0)``;
        * ``hop_nn[2,4,E,E,X,Y,Z,T]``: ``pm=0`` reads ``q+mu``, ``pm=1``
          reads ``q-mu``;
        * ``hop_diag[2,2,6,E,E,X,Y,Z,T]``: signs 0/1 denote ``+1/-1``,
          pair order ``xy,xz,xt,yz,yt,zt``.

        When a coarse dimension is 2, ``+1`` and ``-1`` point to the same
        neighbor; the same coefficient is split evenly across all equivalent
        slots, so the QCU kernel sum still matches ``blocks`` exactly.
        Dimensions of size 1 are folded directly into equivalent lower-order
        displacements (all-zero displacement goes into ``sit``).

        With ``strict=True``, a nonzero displacement not representable by the
        33-point stencil raises an exception, avoiding silent loss of a wider
        Galerkin support. Returned tensors are all contiguous and can be passed
        directly to ``qcu.applyMultigridCoarseDslashWideQcu``; their order
        matches ``CudaCoarseSchurOp`` stencil parameters.
        """
        if self.blocks is None:
            self.build()
        assert self.blocks is not None

        reference = self._asset_reference()
        base_dtype = reference.dtype if dtype is None else dtype
        base_device = reference.device if device is None else device
        shape = self.shape
        global_shape = _active_global_shape(shape)
        E = self.dof
        sit = _torch.zeros(
            size=[E, E, *shape], dtype=base_dtype, device=base_device)
        hop_nn = _torch.zeros(
            size=[2, 4, E, E, *shape], dtype=base_dtype, device=base_device)
        hop_diag = _torch.zeros(
            size=[2, 2, 6, E, E, *shape], dtype=base_dtype, device=base_device)
        pair_index = {pair: index for index, pair in
                      enumerate(_QCU_DIAGONAL_PAIRS)}

        def nonzero_block(block: Tensor) -> bool:
            # build() already filters at support_tol, but an explicitly supplied
            # blocks dictionary may contain zero/near-zero unsupported entries.
            return float(_torch.abs(block).max().item()) > self.support_tol

        for displacement, block in self.blocks.items():
            canonical = tuple(
                _signed_displacement(value, global_shape[dim])
                for dim, value in enumerate(displacement))
            if not nonzero_block(block):
                continue

            axes = [dim for dim, value in enumerate(canonical) if value != 0]
            if any(abs(canonical[dim]) != 1 for dim in axes) or len(axes) > 2:
                if strict:
                    raise ValueError(
                        "QCU 宽 33 点 stencil 无法表示非零位移 "
                        f"{displacement}（canonical={canonical}）")
                continue

            value = block.to(dtype=base_dtype, device=base_device)
            if not axes:
                # This also handles a dimension of extent one: all physical
                # shifts along that axis are the same site and are already
                # combined in the materialized block.
                sit += value
                continue

            # For an extent-two periodic dimension both signs are the same
            # physical neighbour.  Split one block across the duplicate QCU
            # sign slots; for larger dimensions the sign is unique.
            sign_options = []
            for dim in axes:
                if global_shape[dim] == 2:
                    sign_options.append((0, 1))
                else:
                    sign_options.append((0 if canonical[dim] == 1 else 1,))
            multiplicity = 1
            for options in sign_options:
                multiplicity *= len(options)
            value = value / multiplicity

            for choices in product(*sign_options):
                if len(axes) == 1:
                    hop_nn[choices[0], axes[0]] += value
                else:
                    first, second = axes
                    pair = pair_index[(first, second)]
                    hop_diag[choices[0], choices[1], pair] += value

        return sit.contiguous(), hop_nn.contiguous(), hop_diag.contiguous()

    # Short alias used by callers that treat the result as a packed asset.
    qcu_stencil = to_qcu_stencil

    def _link(self, displacement: BlockKey) -> Tensor:
        if self.blocks is None:
            raise RuntimeError("coarse operator 尚未 materialize")
        global_shape = _active_global_shape(self.shape)
        canonical = tuple(
            _signed_displacement(value, global_shape[dim])
            for dim, value in enumerate(displacement))
        if canonical in self.blocks:
            return self.blocks[canonical]  # type: ignore[index]
        reference = self._asset_reference()
        return _torch.zeros(
            size=[self.dof, self.dof, *self.shape], dtype=reference.dtype,
            device=reference.device)

    def _validate_strict_nearest_neighbor_support(self) -> None:
        """Reject support that the strict X/Y ABI cannot represent."""
        if self.blocks is None:
            return
        global_shape = _active_global_shape(self.shape)
        for displacement, block in self.blocks.items():
            if float(_torch.abs(block).max().item()) <= self.support_tol:
                continue
            canonical = tuple(
                _signed_displacement(value, global_shape[dim])
                for dim, value in enumerate(displacement))
            axes = [dim for dim, value in enumerate(canonical) if value != 0]
            if (len(axes) > 1 or
                    any(abs(canonical[dim]) != 1 for dim in axes)):
                raise ValueError(
                    "strict X/Y 仅支持 onsite 与 ±axis 最近邻；"
                    f"检测到 displacement={displacement} "
                    f"(canonical={canonical})")

    def _build_links(self) -> None:
        if self.blocks is None or self.X is None:
            raise RuntimeError("coarse blocks 未构造")
        self._validate_strict_nearest_neighbor_support()
        self.Y_forward = []
        self.Y_backward = []
        for dim in range(4):
            plus = [0, 0, 0, 0]
            minus = [0, 0, 0, 0]
            plus[dim] = 1
            minus[dim] = -1
            plus_key = tuple(plus)  # type: ignore[assignment]
            minus_key = tuple(minus)  # type: ignore[assignment]
            forward = self._link(plus_key)
            backward = self._link(minus_key)
            # When a coarse extent is 2, +1/-1 are the same neighbor; QUDA
            # holds one link in each of the two directions to avoid
            # double-counting merged RDP blocks during apply.
            global_extent = _active_global_shape(self.shape)[dim]
            if (global_extent == 2 and
                    plus_key == tuple(-x for x in minus_key)):
                forward = 0.5 * forward
                backward = 0.5 * backward
            self.Y_forward.append(forward)
            self.Y_backward.append(backward)

        matrix = self.X.permute(2, 3, 4, 5, 0, 1).reshape(-1, self.dof, self.dof)
        inverse = _torch.linalg_inv(matrix)
        self.X_inv = inverse.reshape(
            *self.shape, self.dof, self.dof).permute(4, 5, 0, 1, 2, 3).contiguous()
        self.Yhat_forward = []
        self.Yhat_backward = []
        self.Y_backward_storage = []
        for dim in range(4):
            assert self.Y_forward is not None and self.Y_backward is not None
            self.Yhat_forward.append(_matmul_site(self.X_inv, self.Y_forward[dim]))
            # QUDA stores a backward link at q-mu.  ``Y_backward`` below is
            # kept in the action-coefficient convention (indexed by the
            # destination q), so its equivalent stored link is obtained by
            # moving the coefficient to q-mu and taking the adjoint.  The
            # right factor is X^{-dagger}(q), not X^{-dagger}(q-mu).
            backward_storage = _roll_site_tensor(
                _adjoint_site(self.Y_backward[dim]), tuple(
                    -1 if i == dim else 0 for i in range(4)))
            self.Y_backward_storage.append(backward_storage)
            source_xinv = _roll_site_tensor(self.X_inv, tuple(
                -1 if i == dim else 0 for i in range(4)))
            self.Yhat_backward.append(_matmul_site(
                backward_storage, _adjoint_site(source_xinv)))

    def to_qcu_strict_assets(self, dtype: Any = None,
                             device: Any = None,
                             include_raw_links: bool = True
                             ) -> Dict[str, Any]:
        """Export the QUDA ``X/Y/Yhat`` four-slot assets of a strict coarse
        level.

        Returned tensors all use C-order with spacetime axes last:

        * ``raw_links[2,4,E,E,X,Y,Z,T]``: raw ``Y``;
        * ``preconditioned_links[2,4,E,E,X,Y,Z,T]``: ``Yhat``;
        * ``onsite_pair[2,E,E,X,Y,Z,T]``: ``X``, ``X^{-1}`` in that order.

        ``pm=0`` is the forward link at target site ``q``. ``pm=1`` is QUDA's
        backward-link storage: the backward action at target site ``q`` reads
        the link at ``q-mu`` and takes its matrix adjoint. This lets CUDA
        reproduce ``DiracCoarse`` and ``DiracCoarsePC`` non-dagger gather
        conventions directly without transposing the whole field after setup.
        """
        if (self._strict_packed_assets is not None and
                (not include_raw_links or
                 self._strict_packed_assets.get("raw_links") is not None)):
            cached = self._strict_packed_assets
            preconditioned = cached["preconditioned_links"]
            onsite = cached["onsite_pair"]
            target_dtype = preconditioned.dtype if dtype is None else dtype
            target_device = preconditioned.device if device is None else device
            return {
                "raw_links": (
                    cached.get("raw_links").to(
                        dtype=target_dtype, device=target_device).contiguous()
                    if include_raw_links else None),
                "preconditioned_links": preconditioned.to(
                    dtype=target_dtype, device=target_device).contiguous(),
                "onsite_pair": onsite.to(
                    dtype=target_dtype, device=target_device).contiguous(),
            }
        if (self.X is None or self.X_inv is None or
                self.Y_forward is None or self.Y_backward_storage is None or
                self.Yhat_forward is None or self.Yhat_backward is None):
            self._ensure_materialized()
        assert self.X is not None and self.X_inv is not None
        assert self.Y_forward is not None
        assert self.Y_backward_storage is not None
        assert self.Yhat_forward is not None and self.Yhat_backward is not None

        preconditioned_links = _torch.stack([
            _torch.stack(self.Yhat_forward, dim=0),
            _torch.stack(self.Yhat_backward, dim=0),
        ], dim=0)
        onsite_pair = _torch.stack([self.X, self.X_inv], dim=0)

        target_dtype = preconditioned_links.dtype if dtype is None else dtype
        target_device = preconditioned_links.device if device is None else device
        result: Dict[str, Any] = {
            "raw_links": None,
            "preconditioned_links": preconditioned_links.to(
                dtype=target_dtype, device=target_device).contiguous(),
            "onsite_pair": onsite_pair.to(
                dtype=target_dtype, device=target_device).contiguous(),
        }
        if include_raw_links:
            raw_links = _torch.stack([
                _torch.stack(self.Y_forward, dim=0),
                _torch.stack(self.Y_backward_storage, dim=0),
            ], dim=0)
            result["raw_links"] = raw_links.to(
                dtype=target_dtype, device=target_device).contiguous()
        return result

    @property
    def dense_matrix(self) -> Tensor:
        """Materialize the on-site dense matrix representation."""
        if self.blocks is None:
            self.build()
        if self._dense is not None:
            return self._dense
        assert self.blocks is not None
        n = self.dof * prod(self.shape)
        reference = self._asset_reference()
        dense = _torch.zeros(
            size=[n, n], dtype=reference.dtype, device=reference.device)
        for displacement, block in self.blocks.items():
            for target in _all_coords(self.shape):
                source = tuple((target[d] + displacement[d]) % self.shape[d]
                               for d in range(4))
                target_site = _site_index(target, self.shape)
                source_site = _site_index(source, self.shape)
                row = slice(target_site, n, prod(self.shape))
                col = slice(source_site, n, prod(self.shape))
                dense[row, col] = block[(slice(None), slice(None), *target)]
        self._dense = dense
        return dense

    def diagonal_apply(self, value: Tensor) -> Tensor:
        if self.X is None:
            self.build()
        assert self.X is not None
        dtype = value.dtype
        device = value.device
        work = value
        if work.dtype != self.X.dtype or work.device != self.X.device:
            work = work.to(dtype=self.X.dtype, device=self.X.device)
        return _matvec_block(self.X, work).to(dtype=dtype, device=device)

    def diagonal_apply_batch(self, value: Tensor) -> Tensor:
        if self.X is None:
            self.build()
        assert self.X is not None
        dtype = value.dtype
        device = value.device
        work = value
        if work.dtype != self.X.dtype or work.device != self.X.device:
            work = work.to(dtype=self.X.dtype, device=self.X.device)
        return _matvec_block_batch(
            self.X, work).to(dtype=dtype, device=device)

    def diagonal_inv_apply(self, value: Tensor) -> Tensor:
        if self.X_inv is None:
            self.build()
        assert self.X_inv is not None
        dtype = value.dtype
        device = value.device
        work = value
        if work.dtype != self.X_inv.dtype or work.device != self.X_inv.device:
            work = work.to(dtype=self.X_inv.dtype, device=self.X_inv.device)
        return _matvec_block(self.X_inv, work).to(dtype=dtype, device=device)

    def diagonal_inv_apply_batch(self, value: Tensor) -> Tensor:
        if self.X_inv is None:
            self.build()
        assert self.X_inv is not None
        dtype = value.dtype
        device = value.device
        work = value
        if work.dtype != self.X_inv.dtype or work.device != self.X_inv.device:
            work = work.to(dtype=self.X_inv.dtype, device=self.X_inv.device)
        return _matvec_block_batch(
            self.X_inv, work).to(dtype=dtype, device=device)

    def diagonal_adjoint_apply(self, value: Tensor) -> Tensor:
        if self.X is None:
            self.build()
        assert self.X is not None
        dtype = value.dtype
        device = value.device
        matrix = _adjoint_site(self.X)
        work = value
        if work.dtype != matrix.dtype or work.device != matrix.device:
            work = work.to(dtype=matrix.dtype, device=matrix.device)
        return _matvec_block(matrix, work).to(dtype=dtype, device=device)

    def diagonal_inverse_adjoint_apply(self, value: Tensor) -> Tensor:
        if self.X_inv is None:
            self.build()
        assert self.X_inv is not None
        dtype = value.dtype
        device = value.device
        matrix = _adjoint_site(self.X_inv)
        work = value
        if work.dtype != matrix.dtype or work.device != matrix.device:
            work = work.to(dtype=matrix.dtype, device=matrix.device)
        return _matvec_block(matrix, work).to(dtype=dtype, device=device)

    def preconditioned_apply(self, value: Tensor) -> Tensor:
        """Apply the off-diagonal part of QUDA ``DiracCoarsePC::Dslash``.

        This reference implementation's ``Y_forward/Y_backward`` are
        action coefficients stored at ``D_c`` target sites and already
        include the original operator coefficient, rather than QUDA's internal
        ``Y[d]``/``Y[d+4]`` gauge-link naming. Therefore, after connecting the
        two storage conventions here, the result must satisfy

        ``preconditioned_apply(x) = X^{-1} (D_c-X) x``.

        This is exactly the nearest-neighbor action expressed by QUDA's
        ``DiracCoarsePC::Dslash`` on the non-dagger path; the local ``X`` is
        not added again in this interface.
        """
        if self.X is None or self.Yhat_forward is None or self.Yhat_backward is None:
            self.build()
        assert self.Yhat_forward is not None and self.Yhat_backward is not None
        dtype = value.dtype
        device = value.device
        work = value
        reference = self._asset_reference()
        if work.dtype != reference.dtype or work.device != reference.device:
            work = work.to(dtype=reference.dtype, device=reference.device)
        result = _torch.zeros_like(work)
        for dim in range(4):
            displacement = tuple(1 if i == dim else 0 for i in range(4))
            result = result + _matvec_block(
                self.Yhat_forward[dim], _roll_field(work, displacement))
            # Yhat_backward is stored at q-mu and the coarse dslash uses its
            # adjoint at the target q.  The roll therefore first fetches the
            # link at q-mu, then the site adjoint restores the action
            # coefficient X^{-1}(q) Y_backward(q).
            storage_shift = tuple(1 if i == dim else 0 for i in range(4))
            backward_coefficient = _adjoint_site(_roll_site_tensor(
                self.Yhat_backward[dim], storage_shift))
            result = result + _matvec_block(
                backward_coefficient,
                _roll_field(work, tuple(-x for x in displacement)))
        return result.to(dtype=dtype, device=device)

    preconditioned_hopping_apply = preconditioned_apply

    def preconditioned_apply_batch(self, value: Tensor) -> Tensor:
        """Batched ``X^{-1}(D-X)`` action for colored Galerkin setup."""
        if (self.X is None or self.Yhat_forward is None or
                self.Yhat_backward is None):
            self.build()
        assert self.Yhat_forward is not None and self.Yhat_backward is not None
        dtype = value.dtype
        device = value.device
        work = value
        reference = self._asset_reference()
        if work.dtype != reference.dtype or work.device != reference.device:
            work = work.to(dtype=reference.dtype, device=reference.device)
        result = _torch.zeros_like(work)
        for dim in range(4):
            displacement = tuple(1 if i == dim else 0 for i in range(4))
            result = result + _matvec_block_batch(
                self.Yhat_forward[dim],
                _roll_field_batch(work, displacement))
            storage_shift = tuple(1 if i == dim else 0 for i in range(4))
            backward_coefficient = _adjoint_site(_roll_site_tensor(
                self.Yhat_backward[dim], storage_shift))
            result = result + _matvec_block_batch(
                backward_coefficient,
                _roll_field_batch(
                    work, tuple(-x for x in displacement)))
        return result.to(dtype=dtype, device=device)

    def preconditioned_full_apply(self, value: Tensor) -> Tensor:
        """Return ``X^{-1}D_c``, i.e. the local term plus PC hopping."""
        # X^{-1} X is the identity, while preconditioned_apply contains
        # X^{-1}(D_c-X).
        return value + self.preconditioned_apply(value)

    def preconditioned_full_apply_batch(self, value: Tensor) -> Tensor:
        return value + self.preconditioned_apply_batch(value)



class Checkerboard:
    """Deterministic mapping between full fields and compact even/odd fields."""

    def __init__(self, shape: Sequence[int]):
        self.shape = _shape4(shape)
        self.indices = {
            0: [_site_index(c, self.shape) for c in _all_coords(self.shape)
                if (sum(c) & 1) == 0],
            1: [_site_index(c, self.shape) for c in _all_coords(self.shape)
                if (sum(c) & 1) == 1],
        }
        if len(self.indices[0]) != len(self.indices[1]):
            raise ValueError(
                f"checkerboard 要求偶数体积，shape={self.shape} 的两 parity 数目不同")

    @property
    def volume(self) -> int:
        """Number of sites in the local lattice block."""
        return len(self.indices[0])

    def extract(self, field: Tensor, parity: int) -> Tensor:
        if field.ndim != 5 or tuple(int(x) for x in field.shape[1:]) != self.shape:
            raise ValueError(f"field shape 应为 [dof,{self.shape}]，得到 {tuple(field.shape)}")
        return field.reshape(int(field.shape[0]), -1)[:, self.indices[int(parity)]]

    def embed(self, compact: Tensor, parity: int, dof: int) -> Tensor:
        if compact.ndim != 2 or int(compact.shape[0]) != dof or int(compact.shape[1]) != self.volume:
            raise ValueError(
                f"compact field 应为 [{dof},{self.volume}]，得到 {tuple(compact.shape)}")
        field = _torch.zeros(
            size=[dof, *self.shape], dtype=compact.dtype, device=compact.device)
        field.reshape(dof, -1)[:, self.indices[int(parity)]] = compact
        return field


class StrictMatPCOperator:
    """Per-level symmetric even/odd Schur operator of QUDA ``DiracCoarsePC``.

    For ``D=X+H``, first define the full-field left-preconditioned operator
    ``Dhat=X^{-1}D=I+Hhat``, then act on target parity ``p`` as

    ``M_p = I - Hhat_pq Hhat_qp``, ``q=1-p``.

    This object is responsible only for the current level's solve/smoothing;
    its underlying ``operator`` and next-level transfer still retain the full
    lattice geometry. This is exactly the semantic separation of
    ``DiracCoarse`` and ``DiracCoarsePC`` in QUDA.
    """

    def __init__(self, operator: Any, parity: int = 0):
        self.operator = operator
        self.shape = _shape4(operator.shape)
        self.spin = int(operator.spin)
        self.color = int(operator.color)
        self.dof = int(operator.dof)
        self.parity = int(parity)
        if self.parity not in (0, 1):
            raise ValueError(f"parity 必须是 0/1，得到 {self.parity}")
        self.other_parity = 1 - self.parity
        self.checkerboard = Checkerboard(self.shape)
        self._dense: Optional[Tensor] = None

    def _validate_compact(self, value: Tensor) -> Tensor:
        if (value.ndim != 2 or int(value.shape[0]) != self.dof or
                int(value.shape[1]) != self.checkerboard.volume):
            raise ValueError(
                f"MATPC field 应为 [{self.dof},{self.checkerboard.volume}]，"
                f"得到 {tuple(value.shape)}")
        return value

    def _preconditioned_full(self, value: Tensor) -> Tensor:
        if hasattr(self.operator, "preconditioned_full_apply"):
            return self.operator.preconditioned_full_apply(value)
        return self.operator.diagonal_inv_apply(
            _call_matvec(self.operator, value))

    def _hopping(self, compact: Tensor, source_parity: int,
                 target_parity: int) -> Tensor:
        """Apply ``X_target^{-1} H_target,source``."""
        full = self.checkerboard.embed(
            self._validate_compact(compact), source_parity, self.dof)
        image = self._preconditioned_full(full)
        return self.checkerboard.extract(image, target_parity)

    def apply(self, value: Tensor) -> Tensor:
        value = self._validate_compact(value)
        first = self._hopping(
            value, self.parity, self.other_parity)
        second = self._hopping(
            first, self.other_parity, self.parity)
        return value - second

    matvec = apply

    def adjoint_apply(self, value: Tensor) -> Tensor:
        """Exact adjoint of the reference path; small-lattice setup is implemented via an explicit MATPC matrix."""
        value = self._validate_compact(value)
        dense = self.dense_matrix
        return (dense.conj().transpose(0, 1) @ value.reshape(-1)).reshape_as(value)

    @property
    def dense_matrix(self) -> Tensor:
        if self._dense is not None:
            return self._dense
        reference = self.reference_field()
        n = int(reference.numel())
        dense = _torch.zeros(
            size=[n, n], dtype=reference.dtype, device=reference.device)
        for column in range(n):
            probe = _torch.zeros_like(reference)
            probe.reshape(-1)[column] = 1.0
            dense[:, column] = self.apply(probe).reshape(-1)
        self._dense = dense
        return dense

    def rhs(self, full_rhs: Tensor) -> Tensor:
        """Construct the symmetric preconditioned RHS ``X_p^-1(b_p-H_pq X_q^-1 b_q)``."""
        if (full_rhs.ndim != 5 or int(full_rhs.shape[0]) != self.dof or
                tuple(int(x) for x in full_rhs.shape[-4:]) != self.shape):
            raise ValueError(
                f"full rhs 应为 [{self.dof},*{self.shape}]，得到 {tuple(full_rhs.shape)}")
        b_target = self.checkerboard.extract(full_rhs, self.parity)
        b_other = self.checkerboard.extract(full_rhs, self.other_parity)

        other_full = self.checkerboard.embed(
            b_other, self.other_parity, self.dof)
        other_inverse = self.operator.diagonal_inv_apply(other_full)
        other_inverse_compact = self.checkerboard.extract(
            other_inverse, self.other_parity)
        correction = self._hopping(
            other_inverse_compact, self.other_parity, self.parity)

        target_full = self.checkerboard.embed(
            b_target, self.parity, self.dof)
        target_inverse = self.operator.diagonal_inv_apply(target_full)
        return (self.checkerboard.extract(target_inverse, self.parity) -
                correction)

    def reconstruct(self, full_rhs: Tensor, target_solution: Tensor) -> Tensor:
        """Recover the other parity from the target-parity solution and
        satisfy the eliminated equation exactly."""
        target_solution = self._validate_compact(target_solution)
        if (full_rhs.ndim != 5 or int(full_rhs.shape[0]) != self.dof or
                tuple(int(x) for x in full_rhs.shape[-4:]) != self.shape):
            raise ValueError(
                f"full rhs 应为 [{self.dof},*{self.shape}]，得到 {tuple(full_rhs.shape)}")

        target_full = self.checkerboard.embed(
            target_solution, self.parity, self.dof)
        coupling = self.checkerboard.extract(
            _call_matvec(self.operator, target_full), self.other_parity)
        b_other = self.checkerboard.extract(full_rhs, self.other_parity)
        other_rhs = self.checkerboard.embed(
            b_other - coupling, self.other_parity, self.dof)
        other_solution = self.operator.diagonal_inv_apply(other_rhs)

        result = target_full
        result.reshape(self.dof, -1)[:, self.checkerboard.indices[self.other_parity]] = (
            other_solution.reshape(self.dof, -1)[:,
                           self.checkerboard.indices[self.other_parity]])
        return result

    def reference_field(self) -> Tensor:
        if isinstance(self.operator, _FineOperator) and self.operator._diagonal is not None:
            dtype = self.operator._diagonal.dtype
            device = self.operator._diagonal.device
        elif isinstance(self.operator, StrictCoarseOperator):
            dtype = self.operator.transfer.V.dtype
            device = self.operator.transfer.V.device
        else:
            raise RuntimeError("无法推断 MATPC reference field 的 dtype/device")
        return _torch.zeros(
            size=[self.dof, self.checkerboard.volume],
            dtype=dtype, device=device)

    def solve(self, rhs: Tensor, tol: float = 1e-8,
              max_iter: int = 100, restart: int = 20,
              direct_solve_max: int = 4096,
              verbose: bool = False) -> Tensor:
        rhs = self._validate_compact(rhs)
        if int(rhs.numel()) <= int(direct_solve_max):
            solution = _torch.linalg_solve(self.dense_matrix, rhs.reshape(-1))
            return solution.reshape_as(rhs)
        from ._gmres import fgmres
        return fgmres(
            rhs, self.apply, tol=tol, max_iter=max_iter,
            restart=min(int(restart), max(1, int(max_iter))),
            if_rtol=True, verbose=verbose)


class CompactParityLayout:
    """Map one checkerboard of the full lattice to ``[X,Y,Z,T/2]``.

    PyQCU/QCU's odd-sublattice layout does not simply truncate the full field
    by half; it fixes the first three coordinates and pairs along the last
    coordinate:

    ``t_full = 2*t_compact + ((parity - x - y - z) mod 2)``.

    This order matches the mask flattening order of
    ``tools.oooxyzt2poooxyzt``, so it connects to the full Wilson/Clover
    operator and can also be passed directly to QCU's odd-sublattice
    interface.
    """

    def __init__(self, full_shape: Sequence[int]):
        self.full_shape = _shape4(full_shape)
        if self.full_shape[-1] % 2:
            raise ValueError(
                "compact parity 布局要求最后一个格点维度为偶数，"
                f"得到 full_shape={self.full_shape}")
        self.compact_shape = (self.full_shape[0], self.full_shape[1],
                              self.full_shape[2], self.full_shape[3] // 2)
        self.indices: Dict[int, List[int]] = {}
        for parity in (0, 1):
            indices: List[int] = []
            for x, y, z, t_compact in _all_coords(self.compact_shape):
                t_full = 2 * t_compact + ((parity - x - y - z) & 1)
                indices.append(_site_index((x, y, z, t_full), self.full_shape))
            self.indices[parity] = indices

    @property
    def volume(self) -> int:
        return prod(self.compact_shape)

    def extract(self, field: Tensor, parity: int) -> Tensor:
        parity = int(parity)
        if parity not in self.indices:
            raise ValueError(f"parity 必须为 0 或 1，得到 {parity}")
        if field.ndim != 5 or tuple(int(x) for x in field.shape[1:]) != self.full_shape:
            raise ValueError(
                f"完整 field shape 应为 [dof,{self.full_shape}]，得到 {tuple(field.shape)}")
        return field.reshape(int(field.shape[0]), -1)[:, self.indices[parity]].reshape(
            int(field.shape[0]), *self.compact_shape)

    def extract_vectors(self, fields: Tensor, parity: int) -> Tensor:
        parity = int(parity)
        if parity not in self.indices:
            raise ValueError(f"parity 必须为 0 或 1，得到 {parity}")
        if fields.ndim != 6 or tuple(int(x) for x in fields.shape[-4:]) != self.full_shape:
            raise ValueError(
                f"完整 null vectors shape 应为 [Nvec,dof,{self.full_shape}]，"
                f"得到 {tuple(fields.shape)}")
        nvec, dof = int(fields.shape[0]), int(fields.shape[1])
        return fields.reshape(nvec * dof, -1)[:, self.indices[parity]].reshape(
            nvec, dof, *self.compact_shape)

    def embed(self, compact: Tensor, parity: int, dof: int) -> Tensor:
        parity = int(parity)
        if parity not in self.indices:
            raise ValueError(f"parity 必须为 0 或 1，得到 {parity}")
        if (compact.ndim != 5 or int(compact.shape[0]) != int(dof) or
                tuple(int(x) for x in compact.shape[1:]) != self.compact_shape):
            raise ValueError(
                f"compact field 应为 [{dof},{self.compact_shape}]，得到 {tuple(compact.shape)}")
        field = _torch.zeros(
            size=[int(dof), *self.full_shape], dtype=compact.dtype,
            device=compact.device)
        field.reshape(int(dof), -1)[:, self.indices[parity]] = compact.reshape(
            int(dof), -1)
        return field


class CompactParityOperator:
    """Single odd-sublattice Schur complement of the full operator in QCU
    compact layout.

    Given the full block matrix

    ``D = [[D_ee, D_eo], [D_oe, D_oo]]``, eliminate even by default to expose
    ``S_o = D_oo - D_oe D_ee^{-1} D_eo``, with input and output both
    ``[dof, X, Y, Z, T/2]``. This has the same algebraic semantics as
    ``dslash.operator.matvec_parity`` and ``CudaSchurOp``, while retaining the
    four-dimensional compact geometry usable by Python-level Galerkin
    transfers.
    """

    def __init__(self, operator: Any, parity: int = 1):
        self.operator = operator
        self.full_shape = _shape4(operator.shape)
        self.layout = CompactParityLayout(self.full_shape)
        self.parity = int(parity)
        if self.parity not in (0, 1):
            raise ValueError(f"parity 必须为 0 或 1，得到 {parity}")
        self.eliminated_parity = 1 - self.parity
        self.shape = self.layout.compact_shape
        self.dof = int(operator.dof)
        # Enter StrictTransfer with spin=1/color=dof to avoid introducing
        # another coarse chirality block; the 12 components of compact Wilson
        # Schur form one unit.
        self.spin = 1
        self.color = self.dof

    def _validate(self, value: Tensor) -> Tensor:
        if value.ndim != 5 or int(value.shape[0]) != self.dof or tuple(
                int(x) for x in value.shape[1:]) != self.shape:
            raise ValueError(
                f"compact field 应为 [{self.dof},{self.shape}]，得到 {tuple(value.shape)}")
        return value

    def _diag_adjoint_apply(self, value: Tensor) -> Tensor:
        if hasattr(self.operator, "diagonal_adjoint_apply"):
            return self.operator.diagonal_adjoint_apply(value)
        matrix = _adjoint_site(self.operator.diagonal(value))
        return _matvec_block(matrix, value)

    def _diag_inverse_adjoint_apply(self, value: Tensor) -> Tensor:
        if hasattr(self.operator, "diagonal_inverse_adjoint_apply"):
            return self.operator.diagonal_inverse_adjoint_apply(value)
        matrix = _adjoint_site(self.operator.diagonal_inverse(value))
        return _matvec_block(matrix, value)

    def _coupling(self, compact: Tensor, source_parity: int,
                  target_parity: int) -> Tensor:
        full = self.layout.embed(compact, source_parity, self.dof)
        return self.layout.extract(self.operator.apply(full), target_parity)

    def apply(self, value: Tensor) -> Tensor:
        value = self._validate(value)
        eliminated_image = self._coupling(
            value, self.parity, self.eliminated_parity)
        eliminated_full = self.layout.embed(
            eliminated_image, self.eliminated_parity, self.dof)
        eliminated_inverse = self.operator.diagonal_inv_apply(eliminated_full)
        cross = self.layout.extract(
            self.operator.apply(eliminated_inverse), self.parity)
        target_full = self.layout.embed(value, self.parity, self.dof)
        diagonal = self.layout.extract(
            self.operator.diagonal_apply(target_full), self.parity)
        return diagonal - cross

    matvec = apply

    def adjoint_apply(self, value: Tensor) -> Tensor:
        """Apply the exact adjoint of the Schur complement instead of assuming ``S`` is Hermitian."""
        value = self._validate(value)
        target_full = self.layout.embed(value, self.parity, self.dof)
        # (D_pq)^dagger v: apply full D^dagger on the p sublattice, then take
        # the q component.
        pq_adjoint = self.layout.extract(
            self.operator.adjoint_apply(target_full), self.eliminated_parity)
        pq_adjoint_full = self.layout.embed(
            pq_adjoint, self.eliminated_parity, self.dof)
        eliminated_inverse_adjoint = self._diag_inverse_adjoint_apply(
            pq_adjoint_full)
        result = self.layout.extract(
            self.operator.adjoint_apply(eliminated_inverse_adjoint),
            self.parity)
        diagonal_adjoint = self.layout.extract(
            self._diag_adjoint_apply(target_full), self.parity)
        return diagonal_adjoint - result

    Mdag = adjoint_apply

    def rhs(self, full_rhs: Tensor) -> Tensor:
        if (full_rhs.ndim != 5 or int(full_rhs.shape[0]) != self.dof or
                tuple(int(x) for x in full_rhs.shape[1:]) != self.full_shape):
            raise ValueError(
                f"完整 rhs 应为 [{self.dof},{self.full_shape}]，得到 {tuple(full_rhs.shape)}")
        target_rhs = self.layout.extract(full_rhs, self.parity)
        eliminated_rhs = self.layout.extract(full_rhs, self.eliminated_parity)
        eliminated_full = self.layout.embed(
            eliminated_rhs, self.eliminated_parity, self.dof)
        eliminated_inverse = self.operator.diagonal_inv_apply(eliminated_full)
        correction = self.layout.extract(
            self.operator.apply(eliminated_inverse), self.parity)
        return target_rhs - correction

    def reconstruct(self, full_rhs: Tensor, target_solution: Tensor) -> Tensor:
        target_solution = self._validate(target_solution)
        rhs = full_rhs
        if (rhs.ndim != 5 or int(rhs.shape[0]) != self.dof or
                tuple(int(x) for x in rhs.shape[1:]) != self.full_shape):
            raise ValueError(
                f"完整 rhs 应为 [{self.dof},{self.full_shape}]，得到 {tuple(rhs.shape)}")
        eliminated_rhs = self.layout.extract(rhs, self.eliminated_parity)
        target_full = self.layout.embed(target_solution, self.parity, self.dof)
        coupling = self.layout.extract(
            self.operator.apply(target_full), self.eliminated_parity)
        eliminated_input = self.layout.embed(
            eliminated_rhs - coupling, self.eliminated_parity, self.dof)
        eliminated_solution = self.layout.extract(
            self.operator.diagonal_inv_apply(eliminated_input),
            self.eliminated_parity)
        return (self.layout.embed(target_solution, self.parity, self.dof) +
                self.layout.embed(eliminated_solution,
                                  self.eliminated_parity, self.dof))

    def reference_field(self) -> Tensor:
        diagonal = getattr(self.operator, "_diagonal", None)
        if diagonal is None:
            raise RuntimeError(
                "compact parity 随机 null vectors 需要 fine_diagonal")
        return _torch.zeros(
            size=[self.dof, *self.shape], dtype=diagonal.dtype,
            device=diagonal.device)


class ParitySchurOperator:
    """Even/odd Schur complement of an arbitrary full coarse operator.

    By convention the even component is eliminated, returning the odd Schur
    system:

    ``S_o = D_oo - D_oe X_e^{-1} D_eo``,
    ``b_o^S = b_o - D_oe X_e^{-1} b_e``.
    """

    def __init__(self, operator: Any):
        self.operator = operator
        self.shape = _shape4(operator.shape)
        self.dof = int(operator.dof)
        self.checkerboard = Checkerboard(self.shape)

    def _coupling(self, compact: Tensor, source_parity: int,
                  target_parity: int) -> Tensor:
        full = self.checkerboard.embed(compact, source_parity, self.dof)
        image = self.operator.apply(full)
        return self.checkerboard.extract(image, target_parity)

    def apply(self, odd: Tensor) -> Tensor:
        deo = self._coupling(odd, 1, 0)
        even_input = self.checkerboard.embed(deo, 0, self.dof)
        even_inverse = self.operator.diagonal_inv_apply(even_input)
        doe = self._coupling(
            self.checkerboard.extract(even_inverse, 0), 0, 1)
        odd_full = self.checkerboard.embed(odd, 1, self.dof)
        doo = self.checkerboard.extract(
            self.operator.diagonal_apply(odd_full), 1)
        return doo - doe

    matvec = apply

    def rhs(self, full_rhs: Tensor) -> Tensor:
        b_even = self.checkerboard.extract(full_rhs, 0)
        b_odd = self.checkerboard.extract(full_rhs, 1)
        even_input = self.checkerboard.embed(b_even, 0, self.dof)
        even_inverse = self.operator.diagonal_inv_apply(even_input)
        correction = self._coupling(
            self.checkerboard.extract(even_inverse, 0), 0, 1)
        return b_odd - correction

    def reconstruct(self, full_rhs: Tensor, odd_solution: Tensor) -> Tensor:
        b_even = self.checkerboard.extract(full_rhs, 0)
        odd_full = self.checkerboard.embed(odd_solution, 1, self.dof)
        deo = self.checkerboard.extract(self.operator.apply(odd_full), 0)
        even_input = self.checkerboard.embed(b_even - deo, 0, self.dof)
        even_solution = self.operator.diagonal_inv_apply(even_input)
        result = _torch.zeros_like(full_rhs)
        result.reshape(self.dof, -1)[:, self.checkerboard.indices[0]] = even_solution.reshape(self.dof, -1)[:, self.checkerboard.indices[0]]
        result.reshape(self.dof, -1)[:, self.checkerboard.indices[1]] = odd_solution
        return result

    def mr_correction(self, full_rhs: Tensor, steps: int = 1) -> Tensor:
        """Run ``steps`` MR iterations on the compact odd Schur complement and return a full correction."""
        rhs = self.rhs(full_rhs)
        odd = _torch.zeros_like(rhs)
        for _ in range(max(0, int(steps))):
            residual = rhs - self.apply(odd)
            image = self.apply(residual)
            denominator = tools.vdot(image, image)
            if float(_torch.abs(denominator).item()) < 1e-30:
                break
            alpha = tools.vdot(image, residual) / denominator
            odd = odd + alpha * residual
        return self.reconstruct(full_rhs, odd)

    def solve(self, full_rhs: Tensor, tol: float = 1e-8,
              max_iter: int = 100, restart: int = 20,
              verbose: bool = False) -> Tensor:
        from ._gmres import fgmres
        rhs = self.rhs(full_rhs)
        odd = fgmres(rhs, self.apply, tol=tol, max_iter=max_iter,
                     restart=restart, if_rtol=True, verbose=verbose)
        return self.reconstruct(full_rhs, odd)


class _MultigridHierarchy:
    """Switchable QUDA-style recursive aggregation MG.

    QCU's default development, debugging, and optimization target is
    Legacy-MultiGrid; this base class therefore keeps
    ``hierarchy_mode`` as ``legacy``. Strict-MultiGrid is only for explicit
    comparison, algorithmic reference, or special alternatives, and must not
    be an implicit fallback or default production path.

    Parameter highlights:

    ``fine_matvec`` takes flat ``[fine_spin*fine_color, ...]`` input; you may
    alternatively pass ``U``/``clover_term`` directly, in which case PyQCU's
    Wilson/Clover dslash is reused.
    ``null_vectors`` is a per-transition list whose elements are
    ``[Nvec, fine_dof, ...]``; when explicitly passed they are assumed to be
    prepared vectors. When no vectors are supplied, random start vectors are
    generated according to ``nvec_list``; if ``setup_method`` is explicitly
    selected, those starts are iteratively updated per QUDA's
    ``NULL_VECTOR_SETUP``/``TEST_VECTOR_SETUP`` semantics.
    ``setup_method`` supports ``random``, ``inverse``, ``test``, ``cg``,
    ``ca-cg``, ``krylov``/``gcr``. ``cg`` and ``ca-cg`` default to acting on
    the normal operator ``D^dagger D``; other Krylov setups default to the
    original operator.
    ``setup_operator="schur"`` switches to a QUDA MATPC-style compact
    odd-sublattice hierarchy: the first level builds ``S_o``, then each level
    performs ``R S_o P`` directly on the current coarse Schur operator; in
    this mode ``null_vectors`` has shape ``[Nvec, fine_dof, X,Y,Z,T/2]`` and
    also accepts full fields, automatically extracting the odd component.
    ``solve`` still takes a full RHS and reconstructs the eliminated parity
    before returning.
    ``dof_list`` may still use the old project's total coarse DOF convention,
    e.g. ``[12,24,24]``; full mode divides the coarse total DOF by 2 to get
    ``Nvec`` per coarse-spin block, while compact Schur mode treats each entry
    directly as the coarse DOF.
    ``materialize_coarse=True`` is a small-lattice validation mode that
    explicitly saves ``RDP`` displacement blocks column by column; large
    lattices should disable it to use matrix-free actions (and disable
    ``use_parity`` at the same time, since parity Schur needs the constructed
    per-level ``X/Y``).
    """

    def __init__(self, U: Optional[Tensor] = None,
                 clover_term: Optional[Tensor] = None,
                 fine_matvec: Optional[Callable[[Tensor], Tensor]] = None,
                 fine_batch_matvec: Optional[Callable[[Tensor], Tensor]] = None,
                 fine_adjoint: Optional[Callable[[Tensor], Tensor]] = None,
                 fine_diagonal: Optional[Tensor] = None,
                 kappa: Optional[Tensor] = None,
                 u_0: Optional[Tensor] = None,
                 lat_size: Optional[Sequence[int]] = None,
                 fine_spin: int = 4, fine_color: int = 3,
                 null_vectors: Optional[Sequence[Tensor] | Tensor] = None,
                 nvec_list: Optional[Sequence[int]] = None,
                 dof_list: Optional[Sequence[int]] = None,
                 block_size: Sequence[int] | Sequence[Sequence[int]] = (2, 2, 2, 2),
                 max_level: Optional[int] = None,
                 n_block_ortho: int = 2,
                 materialize_coarse: bool = True,
                 use_parity: bool = True,
                 nu_pre: int = 2, nu_post: int = 2,
                 coarse_max_iter: int = 100,
                 coarse_tol: float = 1e-8,
                 tol: float = 1e-8, max_iter: int = 100,
                 restart: int = 20,
                 setup_method: str = "random",
                 setup_iters: Optional[int] = None,
                 propagate_null_vectors: bool = False,
                 setup_tol: float = 5e-6,
                 setup_max_iter: int = 500,
                 setup_krylov: int = 4,
                 setup_operator: str = "auto",
                 setup_type: Optional[str] = None,
                 setup_pre_orthonormalize: bool = False,
                 setup_post_orthonormalize: bool = True,
                 direct_solve_max: int = 4096,
                 max_materialize_elements: int = 50_000_000,
                 strict_galerkin_mode: str = "column",
                 strict_galerkin_column_batch: int = 4,
                 strict_galerkin_projection_batch: int = 4,
                 strict_galerkin_block_dtype: Optional[Any] = None,
                 strict_galerkin_block_device: Optional[Any] = None,
                 strict_offload_null_basis: bool = False,
                 strict_galerkin_max_workspace_bytes: Optional[int] = 512 << 20,
                 strict_galerkin_check_support: bool = True,
                 strict_galerkin_include_raw_links: bool = False,
                 seed: int = 42, verbose: bool = False,
                 hierarchy_mode: str = "legacy",
                 coarse_grid_solution_type: str | Sequence[str] = "matpc",
                 smoother_solve_type: str | Sequence[str] = "direct_pc",
                 target_parity: int = 0,
                 process_grid: Optional[Sequence[int]] = None,
                 comm: Optional[Any] = None):
        if U is None and fine_matvec is None:
            raise ValueError("U 与 fine_matvec 至少提供一个")
        if U is not None:
            inferred_shape = tuple(int(x) for x in U.shape[-4:])
        elif lat_size is not None:
            inferred_shape = tuple(int(x) for x in lat_size)
        else:
            raise ValueError("使用 fine_matvec 时必须提供 lat_size")
        self.fine_shape = _shape4(inferred_shape)
        self.fine_spin = int(fine_spin)
        self.fine_color = int(fine_color)
        self.fine_dof = self.fine_spin * self.fine_color
        self.U = U
        self.clover_term = clover_term
        self.kappa = kappa
        self.u_0 = u_0
        self.fine_dslash = None
        self.verbose = bool(verbose)
        self.materialize_coarse = bool(materialize_coarse)
        self.use_parity = bool(use_parity)
        self.n_block_ortho = int(n_block_ortho)
        if self.n_block_ortho < 1:
            raise ValueError("n_block_ortho 必须 >= 1")
        self.nu_pre = max(0, int(nu_pre))
        self.nu_post = max(0, int(nu_post))
        self.coarse_max_iter = int(coarse_max_iter)
        self.coarse_tol = float(coarse_tol)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.restart = int(restart)
        self.setup_method = self._normalise_setup_method(setup_method)
        if setup_iters is None:
            # Keep the old interface default behavior: random does no
            # iterations; explicitly selecting a setup algorithm runs one
            # QUDA-style setup by default.
            setup_iters = 0 if self.setup_method == "random" else 1
        self.setup_iters = int(setup_iters)
        self.propagate_null_vectors = bool(propagate_null_vectors)
        self.setup_tol = float(setup_tol)
        self.setup_max_iter = int(setup_max_iter)
        self.setup_krylov = int(setup_krylov)
        self.setup_operator = self._normalise_setup_operator(setup_operator)
        self.setup_type = self._normalise_setup_type(setup_type)
        self.hierarchy_mode = self._normalise_hierarchy_mode(hierarchy_mode)
        self._strict_mode = self.hierarchy_mode == "strict"
        if self.propagate_null_vectors and not self._strict_mode:
            raise ValueError(
                "propagate_null_vectors 当前只用于 strict full-coarse hierarchy")
        self.target_parity = int(target_parity)
        if self.target_parity not in (0, 1):
            raise ValueError(
                f"target_parity 必须是 0/1，得到 {self.target_parity}")
        if process_grid is None:
            if comm is not None and int(comm.Get_size()) != 1:
                raise ValueError(
                    "传入多 rank comm 时必须同时传入 process_grid")
            self.comm = comm
            self.process_grid = (1, 1, 1, 1)
        else:
            if comm is None:
                try:
                    from mpi4py import MPI
                except ModuleNotFoundError as exc:
                    raise RuntimeError(
                        "process_grid 需要 mpi4py 或显式 comm") from exc
                comm = MPI.COMM_WORLD
            try:
                grid = tuple(int(value) for value in process_grid)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    "process_grid 必须是四个正整数") from exc
            if len(grid) != 4 or any(value <= 0 for value in grid):
                raise ValueError(
                    f"process_grid 必须是四个正整数，得到 {grid}")
            if int(prod(grid)) != int(comm.Get_size()):
                raise ValueError(
                    f"process_grid={grid} 的乘积 {prod(grid)} != "
                    f"comm size {comm.Get_size()}")
            self.comm = comm
            self.process_grid = grid  # type: ignore[assignment]
        self._distributed_process_grid = any(
            value > 1 for value in self.process_grid)
        # ``setup_operator='schur'`` is the entry to the old compact RSP
        # hierarchy. Strict QUDA mode separates setup operator choice from
        # hierarchy geometry, always retaining full fields.
        self._compact_parity = (
            self.setup_operator == "schur" and not self._strict_mode)
        if self._compact_parity and not self.use_parity:
            raise ValueError(
                "setup_operator='schur' 要求 use_parity=True，以固定 odd Schur 语义")
        if self._strict_mode and not self.use_parity:
            raise ValueError(
                "hierarchy_mode='strict' 要求 use_parity=True")
        self.setup_pre_orthonormalize = bool(setup_pre_orthonormalize)
        self.setup_post_orthonormalize = bool(setup_post_orthonormalize)
        if self.setup_iters < 0:
            raise ValueError("setup_iters 必须 >= 0")
        if self.setup_tol <= 0:
            raise ValueError("setup_tol 必须 > 0")
        if self.setup_max_iter <= 0:
            raise ValueError("setup_max_iter 必须 > 0")
        if self.setup_krylov <= 0:
            raise ValueError("setup_krylov 必须 > 0")
        self.direct_solve_max = int(direct_solve_max)
        self.max_materialize_elements = int(max_materialize_elements)
        if self.max_materialize_elements <= 0:
            raise ValueError("max_materialize_elements 必须为正数")
        galerkin_mode = str(strict_galerkin_mode).strip().lower().replace("_", "-")
        galerkin_aliases = {
            "auto": "auto",
            "column": "column",
            "legacy": "column",
            "site": "site-batch",
            "site-batch": "site-batch",
            "colored": "colored",
            "colour": "colored",
        }
        if galerkin_mode not in galerkin_aliases:
            raise ValueError(
                "strict_galerkin_mode 可选 auto/column/site-batch/colored")
        self.strict_galerkin_mode = galerkin_aliases[galerkin_mode]
        self.strict_galerkin_column_batch = int(strict_galerkin_column_batch)
        self.strict_galerkin_projection_batch = int(
            strict_galerkin_projection_batch)
        self.strict_galerkin_block_dtype = strict_galerkin_block_dtype
        self.strict_galerkin_block_device = strict_galerkin_block_device
        self.strict_offload_null_basis = bool(strict_offload_null_basis)
        if min(self.strict_galerkin_column_batch,
               self.strict_galerkin_projection_batch) <= 0:
            raise ValueError("strict Galerkin batch size 必须为正数")
        self.strict_galerkin_max_workspace_bytes = (
            None if strict_galerkin_max_workspace_bytes is None else
            int(strict_galerkin_max_workspace_bytes))
        if (self.strict_galerkin_max_workspace_bytes is not None and
                self.strict_galerkin_max_workspace_bytes <= 0):
            raise ValueError(
                "strict_galerkin_max_workspace_bytes 必须为正数或 None")
        self.strict_galerkin_check_support = bool(
            strict_galerkin_check_support)
        self.strict_galerkin_include_raw_links = bool(
            strict_galerkin_include_raw_links)
        self.seed = int(seed)
        self._setup_done = False
        self.setup_history: List[Dict[str, Any]] = []
        self._fine_adjoint_kind = "explicit" if fine_adjoint is not None else None

        if fine_matvec is None:
            assert U is not None
            if self._distributed_process_grid:
                from pyqcu.torch.tools._distributed_setup import (
                    DistributedFineOperator,
                )
                # Do not construct the ordinary dslash first: its hopping
                # constructor uses tools.give_grid_size(), which can select a
                # different process-grid factorisation and would perform
                # unrelated MPI exchanges.
                fine_dslash = DistributedFineOperator(
                    U=U,
                    clover_term=clover_term,
                    kappa=kappa,
                    u_0=u_0,
                    lat_size=self.fine_shape,
                    process_grid=self.process_grid,
                    comm=self.comm,
                    verbose=verbose,
                )
                if clover_term is None:
                    diagonal = _torch.eye(
                        12, dtype=U.dtype, device=U.device).reshape(
                            12, 12, 1, 1, 1, 1).expand(
                                12, 12, *self.fine_shape).clone()
                else:
                    diagonal = dslash.sitting(
                        clover_term=clover_term).M
                fine_batch_matvec = fine_dslash.matvec_batch
            else:
                dslash_kwargs: Dict[str, Any] = {"U": U, "verbose": verbose}
                if clover_term is not None:
                    dslash_kwargs["clover_term"] = clover_term
                if kappa is not None:
                    dslash_kwargs["kappa"] = kappa
                if u_0 is not None:
                    dslash_kwargs["u_0"] = u_0
                fine_dslash = dslash.operator(**dslash_kwargs)
                diagonal = self._fine_diagonal_from_dslash(fine_dslash, U)
                if fine_batch_matvec is None:
                    fine_batch_matvec = getattr(
                        fine_dslash, "matvec_batch", None)
            self.fine_dslash = fine_dslash
            fine_matvec = fine_dslash.matvec
            if fine_adjoint is None and self.fine_spin == 4:
                # Wilson/Clover satisfies gamma5-Hermiticity: D^dagger = gamma5
                # D gamma5. Thus CG/CA-CG setup does not require the user to
                # write the adjoint operator again.
                fine_adjoint = self._gamma5_hermitian_adjoint(
                    fine_matvec, self.fine_spin, self.fine_color,
                    self.fine_shape)
                self._fine_adjoint_kind = "gamma5"
        else:
            if self._distributed_process_grid:
                if not _callable_is_distributed(fine_matvec):
                    raise ValueError(
                        "process_grid 分布式模式要求 U 或带 "
                        "is_distributed=True 标记的 fine_matvec")
                if fine_batch_matvec is None:
                    raise ValueError(
                        "分布式自定义 fine_matvec 必须同时提供 "
                        "fine_batch_matvec")
            diagonal = fine_diagonal
            if diagonal is not None:
                expected = (self.fine_dof, self.fine_dof, *self.fine_shape)
                if tuple(int(x) for x in diagonal.shape) != expected:
                    raise ValueError(
                        f"fine_diagonal shape 应为 {expected}，得到 {tuple(diagonal.shape)}")
            elif self.use_parity:
                raise ValueError(
                    "自定义 fine_matvec 在 use_parity=True 时必须提供 "
                    "fine_diagonal；否则无法定义局部块的逆")
        self._fine = _FineOperator(
            fine_matvec, self.fine_shape, self.fine_spin, self.fine_color,
            diagonal=diagonal, adjoint=fine_adjoint,
            batch_matvec=fine_batch_matvec,
            diagonal_inv_dtype=(
                _torch.complex64
                if (self.strict_galerkin_block_dtype is _torch.float32 and
                    diagonal is not None and
                    diagonal.dtype == _torch.complex128)
                else None))
        self._null_vectors = self._normalise_null_list(null_vectors)
        self._fine_full = self._fine
        self._fine_compact: Optional[CompactParityOperator] = None
        if self._compact_parity:
            self._fine_compact = CompactParityOperator(self._fine_full, parity=1)
            self._null_vectors = self._normalise_compact_null_list(
                self._null_vectors)
        self._hierarchy_fine = (
            self._fine_compact if self._fine_compact is not None else self._fine)
        self._nvec_list = self._infer_nvec_list(nvec_list, dof_list)
        self._block_sizes = self._normalise_block_sizes(block_size)
        transitions = self._number_of_transitions(max_level)
        self.multigrid_depth_warning = warn_excessive_multigrid_levels(
            transitions + 1, variant=self.hierarchy_mode, backend="torch",
            context=f"Torch {type(self).__name__}", lattice=self.fine_shape,
            block=self._block_sizes, process_grid=self.process_grid)
        self._transition_count = transitions
        if self._strict_mode:
            if self.fine_spin == 1:
                # The strict runtime is built around a spin-2 fine operator: its
                # null vectors are [Nv, 12, ...], the fine adjoint is
                # gamma5-Hermitian, and the coarse matpc/direct_pc structure is
                # the 12x12 Wilson/Clover one.  A standard staggered or
                # Kahler-Dirac fine field is spin-1 and needs a different
                # taste/adjoint construction; running it through this path
                # would produce a silently wrong operator, so refuse instead.
                # LegacyMultigrid (variant="legacy") or a dedicated staggered
                # hierarchy is the correct entry point for that discretisation.
                raise ValueError(
                    "strict standard-staggered/KD 语义未实现：strict runtime 的 "
                    "null 向量按 [Nv,12,...]、细层伴随按 gamma5-Hermitian、"
                    "粗层按 12x12 matpc/direct_pc 构造，均以 spin-2 "
                    "Wilson/Clover 为前提；spin-1 staggered/KD 需要不同的 "
                    "taste/伴随/粗层结构，强行复用会得到静默错误的算符。"
                    "请使用 variant='legacy' 或专门的 staggered 层级")
            self._validate_strict_geometry(transitions)
        level_count = max(1, transitions + 1)
        self.coarse_grid_solution_types = self._normalise_level_modes(
            coarse_grid_solution_type, level_count, "coarse_grid_solution_type",
            {"mat": "mat", "full": "mat", "matpc": "matpc", "pc": "matpc"})
        self.smoother_solve_types = self._normalise_level_modes(
            smoother_solve_type, level_count, "smoother_solve_type",
            {"direct": "direct", "full": "direct",
             "direct-pc": "direct_pc", "direct_pc": "direct_pc",
             "pc": "direct_pc", "matpc": "direct_pc"})
        for level in range(level_count):
            if (self.coarse_grid_solution_types[level] == "matpc" and
                    self.smoother_solve_types[level] != "direct_pc"):
                raise ValueError(
                    "coarse_grid_solution_type='matpc' 要求同层 "
                    f"smoother_solve_type='direct_pc'（level={level}）")
            if (self._strict_mode and
                    (self.coarse_grid_solution_types[level] != "matpc" or
                     self.smoother_solve_types[level] != "direct_pc")):
                raise ValueError(
                    "当前 strict runtime 仅完整实现全层 "
                    "coarse_grid_solution_type='matpc' + "
                    "smoother_solve_type='direct_pc'；"
                    f"level={level} 得到 "
                    f"{self.coarse_grid_solution_types[level]}/"
                    f"{self.smoother_solve_types[level]}")
        if (self.use_parity and not self._compact_parity and transitions and
                not self.materialize_coarse):
            raise ValueError(
                "use_parity=True 需要已 materialize 的每层 X/Y；对于大格点请 "
                "设置 materialize_coarse=True，或关闭 use_parity 使用矩阵自由模式")
        if len(self._block_sizes) < transitions:
            raise ValueError("block_size 数量少于层间过渡数")
        if len(self._nvec_list) < transitions:
            raise ValueError("nvec_list/dof_list 数量少于层间过渡数")

        self.levels: List[_Level] = []
        self.transfers: List[StrictTransfer] = []
        self.operators: List[Any] = []
        self.parity_operators: List[ParitySchurOperator] = []
        self.matpc_operators: List[StrictMatPCOperator] = []
        self.coarsening_operators: List[Any] = []
        self.strict_setup_stats: List[Dict[str, Any]] = []
        self._cuda_runtime_sealed = False
        self._cuda_runtime_seal_report: Dict[str, Any] = {}
        self._python_setup_assets_released = False
        self._python_setup_assets_release_report: Dict[str, Any] = {}

    @staticmethod
    def _normalise_hierarchy_mode(mode: str) -> str:
        value = str(mode).strip().lower().replace("_", "-")
        aliases = {
            "legacy": "legacy",
            "compact": "legacy",
            "rsp": "legacy",
            "strict": "strict",
        }
        if value not in aliases:
            raise ValueError(
                f"不支持的 hierarchy_mode={mode!r}；可选 legacy/strict")
        return aliases[value]

    @staticmethod
    def _normalise_level_modes(value: str | Sequence[str], count: int,
                               name: str,
                               aliases: Dict[str, str]) -> List[str]:
        raw = [value] if isinstance(value, str) else list(value)
        if not raw:
            raise ValueError(f"{name} 不能为空")
        if len(raw) == 1:
            raw = raw * count
        if len(raw) < count:
            raise ValueError(
                f"{name} 数量 {len(raw)} 少于层数 {count}")
        result: List[str] = []
        for item in raw[:count]:
            key = str(item).strip().lower().replace("_", "-")
            if key not in aliases:
                raise ValueError(
                    f"不支持的 {name}={item!r}；可选 {sorted(set(aliases.values()))}")
            result.append(aliases[key])
        return result

    def _validate_strict_geometry(self, transitions: int) -> None:
        """Apply the strict checkerboard-safe coarse-extent invariant."""
        shape = self.fine_shape
        for level in range(transitions):
            if level >= len(self._block_sizes):
                raise ValueError("block_size 数量少于层间过渡数")
            block = self._block_sizes[level]
            if any(extent % width for extent, width in zip(shape, block)):
                raise ValueError(
                    f"strict level {level}: shape={shape} 不能被 "
                    f"block_size={block} 整除")
            coarse = tuple(
                extent // width for extent, width in zip(shape, block))
            invalid = [
                (axis, extent) for axis, extent in enumerate(coarse)
                if extent < 2 or extent % 2
            ]
            if invalid:
                raise ValueError(
                    "strict 每次粗化后的各维 extent 必须为偶数且至少 2；"
                    f"level={level}, coarse_shape={coarse}, invalid={invalid}")
            shape = coarse  # type: ignore[assignment]

    @staticmethod
    def _normalise_setup_method(method: str) -> str:
        value = str(method).strip().lower().replace("_", "-")
        aliases = {
            "null": "inverse",
            "null-vector": "inverse",
            "null-vector-setup": "inverse",
            "bicgstab": "inverse",
            "test-vector": "test",
            "test-vector-setup": "test",
            "cacg": "ca-cg",
            "ca-cg": "ca-cg",
            "fgmres": "krylov",
        }
        value = aliases.get(value, value)
        allowed = {"random", "inverse", "test", "cg", "ca-cg", "krylov", "gcr"}
        if value not in allowed:
            raise ValueError(
                f"不支持的 setup_method={method!r}；可选值为 "
                "random/inverse/test/cg/ca-cg/krylov/gcr")
        return value

    @staticmethod
    def _normalise_setup_operator(operator: str) -> str:
        value = str(operator).strip().lower().replace("_", "-")
        aliases = {
            "d": "full",
            "dirac": "full",
            "normal-op": "normal",
            "dagger-d": "normal",
            "dd": "normal",
            "matpc": "schur",
            "pc": "schur",
        }
        value = aliases.get(value, value)
        if value not in {"auto", "full", "normal", "schur"}:
            raise ValueError(
                f"不支持的 setup_operator={operator!r}；可选值为 auto/full/normal/schur")
        return value

    @staticmethod
    def _normalise_setup_type(setup_type: Optional[str]) -> str:
        if setup_type is None:
            return "auto"
        value = str(setup_type).strip().lower().replace("_", "-")
        aliases = {
            "null-vector": "null",
            "null-vector-setup": "null",
            "test-vector": "test",
            "test-vector-setup": "test",
        }
        value = aliases.get(value, value)
        if value not in {"auto", "null", "test"}:
            raise ValueError(
                f"不支持的 setup_type={setup_type!r}；可选值为 auto/null/test")
        return value

    @staticmethod
    def _gamma5_apply(value: Tensor, spin: int, color: int,
                      shape: Shape4) -> Tensor:
        if spin != 4:
            raise ValueError("gamma5-Hermiticity 目前只支持 fine_spin=4")
        matrix = lattice.gamma_5.to(device=value.device, dtype=value.dtype)
        structured = value.reshape(spin, color, *shape)
        result = _torch.einsum("ab,bcxyzt->acxyzt", matrix, structured)
        return result.reshape(spin * color, *shape)

    @classmethod
    def _gamma5_hermitian_adjoint(cls, matvec: Callable[[Tensor], Tensor],
                                  spin: int, color: int,
                                  shape: Shape4) -> Callable[[Tensor], Tensor]:
        def adjoint(value: Tensor) -> Tensor:
            transformed = cls._gamma5_apply(value, spin, color, shape)
            result = _call_matvec(matvec, transformed)
            return cls._gamma5_apply(result, spin, color, shape)
        return adjoint

    @staticmethod
    def _fine_diagonal_from_dslash(operator: Any, U: Tensor) -> Tensor:
        if getattr(operator.sitting, "clover_term", None) is None:
            identity = _torch.eye(12, dtype=U.dtype, device=U.device)
            return identity.reshape(12, 12, 1, 1, 1, 1).expand(12, 12, *U.shape[-4:]).clone()
        return operator.sitting.M

    @staticmethod
    def _normalise_null_list(null_vectors: Optional[Sequence[Tensor] | Tensor]) -> List[Tensor]:
        if null_vectors is None:
            return []
        if hasattr(null_vectors, "ndim"):
            return [null_vectors]  # type: ignore[list-item]
        return list(null_vectors)

    def _normalise_compact_null_list(self, null_vectors: List[Tensor]) -> List[Tensor]:
        """Normalize both compact and full inputs to ``[Nvec,dof,X,Y,Z,T/2]``."""
        if self._fine_compact is None:
            return null_vectors
        layout = self._fine_compact.layout
        normalised: List[Tensor] = []
        for index, vectors in enumerate(null_vectors):
            # Only the first transition is defined on the original full
            # lattice.  Vectors for later transitions already live on the
            # preceding compact coarse lattice and have a different DOF;
            # leave their per-level layout to StrictTransfer validation.
            if index != 0:
                normalised.append(vectors)
                continue
            value = vectors
            if value.ndim == 7:
                if tuple(int(x) for x in value.shape[1:3]) != (
                        self.fine_spin, self.fine_color):
                    raise ValueError(
                        f"compact null_vectors[{index}] 的 spin/color 不匹配："
                        f"得到 {tuple(value.shape[1:3])}，期望 "
                        f"({self.fine_spin},{self.fine_color})")
                value = value.reshape(
                    int(value.shape[0]), self.fine_dof, *value.shape[-4:])
            if value.ndim != 6 or int(value.shape[1]) != self.fine_dof:
                raise ValueError(
                    f"compact null_vectors[{index}] 必须为 [Nvec,{self.fine_dof},...]")
            tail = tuple(int(x) for x in value.shape[-4:])
            if tail == layout.compact_shape:
                normalised.append(value)
            elif tail == self.fine_shape:
                normalised.append(layout.extract_vectors(value, self._fine_compact.parity))
            else:
                raise ValueError(
                    f"compact null_vectors[{index}] 时空尺寸 {tail} 不匹配 "
                    f"compact={layout.compact_shape} 或 full={self.fine_shape}")
        return normalised

    def _infer_nvec_list(self, nvec_list: Optional[Sequence[int]],
                         dof_list: Optional[Sequence[int]]) -> List[int]:
        if nvec_list is not None:
            values = [int(x) for x in nvec_list]
        elif dof_list is not None:
            values = []
            for total in list(dof_list)[1:]:
                total = int(total)
                if self._compact_parity:
                    values.append(total)
                else:
                    if total % 2:
                        raise ValueError(f"strict Wilson/Clover coarse 总 DOF 必须为偶数，得到 {total}")
                    values.append(total // 2)
        elif self._null_vectors:
            values = [int(v.shape[0]) for v in self._null_vectors]
        else:
            values = [4]
        if any(value <= 0 for value in values):
            raise ValueError(f"nvec_list 必须为正数，得到 {values}")
        return values

    def _normalise_block_sizes(self, block_size: Sequence[int] | Sequence[Sequence[int]]) -> List[Shape4]:
        values = list(block_size)
        if not values:
            return []
        if isinstance(values[0], int):
            one = _shape4(values)  # type: ignore[arg-type]
            return [one]
        return [_shape4(value) for value in values]  # type: ignore[arg-type]

    def _number_of_transitions(self, max_level: Optional[int]) -> int:
        available = max(len(self._null_vectors), len(self._nvec_list))
        if max_level is None:
            return max(1, available) if available else 1
        transitions = max(0, int(max_level) - 1)
        return transitions

    def _random_null(self, operator: Any, nvec: int,
                     dtype: Any, device: Any) -> Tensor:
        shape = [nvec, operator.spin, operator.color, *operator.shape]
        # cann.randn currently does not accept a generator; per-level fixed-
        # seed CPU/CUDA global calls ensure single-thread setup reproducibility,
        # while the MultiGPU path has callers pass null_vectors explicitly to
        # manage independent RNGs.
        return _torch.randn(size=shape, dtype=dtype, device=device)

    def _setup_solver_kind(self) -> str:
        if self.setup_method in {"inverse", "test"}:
            return "bicgstab"
        if self.setup_method == "cg":
            return "cg"
        if self.setup_method == "ca-cg":
            return "ca-cg"
        if self.setup_method in {"krylov", "gcr"}:
            return "fgmres"
        return "random"

    def _setup_operator_kind(self, solver_kind: str, level: int = 0) -> str:
        if self.setup_operator == "schur":
            # The first level is already compact S_o; subsequent operators are
            # recursively generated Galerkin coarse operators on the odd
            # geometry and must not be checkerboarded again.
            if level == 0:
                return "normal" if solver_kind in {"cg", "ca-cg"} else "schur"
            return "normal" if solver_kind in {"cg", "ca-cg"} else "full"
        if self.setup_operator == "normal":
            return "normal"
        if self.setup_operator == "full":
            return "full"
        # QUDA's CG/CA-CG setup uses DiracMdagM; BiCGStab/GCR acts directly on
        # the non-Hermitian Dirac operator. auto is exactly this default mapping
        # by solver type.
        return "normal" if solver_kind in {"cg", "ca-cg"} else "full"

    @staticmethod
    def _cg_setup_solve(rhs: Tensor, matvec: Callable[[Tensor], Tensor],
                        tol: float, max_iter: int,
                        x0: Optional[Tensor] = None) -> Tensor:
        """Robust complex CG for ``D^dagger D`` null-vector setup."""
        x = _torch.zeros_like(rhs) if x0 is None else x0.clone()
        residual = rhs - matvec(x)
        initial_norm = float(_torch.norm(residual).item())
        if initial_norm <= max(float(tol), 1e-30):
            return x
        direction = residual.clone()
        rr = tools.vdot(residual, residual)
        for _ in range(max(0, int(max_iter))):
            image = matvec(direction)
            denominator = tools.vdot(direction, image)
            if float(_torch.abs(denominator).item()) <= 1e-30:
                break
            alpha = rr / denominator
            x = x + alpha * direction
            residual = residual - alpha * image
            residual_norm = float(_torch.norm(residual).item())
            if residual_norm <= float(tol):
                break
            rr_next = tools.vdot(residual, residual)
            if float(_torch.abs(rr).item()) <= 1e-30:
                break
            beta = rr_next / rr
            direction = residual + beta * direction
            rr = rr_next
        return x

    def _setup_linear_solve(self, rhs: Tensor, matvec: Callable[[Tensor], Tensor],
                            solver_kind: str, tol: float) -> Tensor:
        """Invoke a setup solver with a unified absolute threshold.

        For a zero RHS, QUDA's NULL_VECTOR_SETUP uses the initial ``||A B||``
        as the relative-residual baseline. Here null setup is rewritten as
        solving ``A delta = A B``, so every solver receives a nonzero RHS and
        the same absolute threshold; numerically identical to ``B <- B-delta``,
        and it avoids special early-stop paths in generic FGMRES/CG for zero
        RHS.
        """
        if solver_kind == "cg":
            return self._cg_setup_solve(
                rhs, matvec, tol=tol, max_iter=self.setup_max_iter)
        if solver_kind == "ca-cg":
            from ._cacg import cacg
            try:
                return cacg(
                    rhs, matvec, tol=tol, max_iter=self.setup_max_iter,
                    x0=None, n_krylov=self.setup_krylov,
                    if_rtol=False, verbose=False)
            except RuntimeError:
                # The power basis may collapse on ill-conditioned/low-dimensional
                # toy operators; CG is a stable fallback for the same normal
                # operator, so setup must not fail due to the representation.
                return self._cg_setup_solve(
                    rhs, matvec, tol=tol, max_iter=self.setup_max_iter)
        if solver_kind == "fgmres":
            from ._gmres import fgmres
            return fgmres(
                rhs, matvec, tol=tol, max_iter=self.setup_max_iter,
                restart=min(self.setup_krylov, max(1, self.setup_max_iter)),
                x0=None, if_rtol=False, verbose=False)

        from ._bistabcg import bistabcg
        try:
            return bistabcg(
                rhs, matvec, tol=tol, max_iter=self.setup_max_iter,
                x0=None, if_rtol=False, verbose=False)
        except RuntimeError:
            # BiCGStab encounters a t=0 breakdown when converging in one exact
            # step (e.g. identity); QUDA treats it as lucky convergence. Finish
            # the same linear problem with GMRES to keep the setup result
            # instead of discarding that vector.
            from ._gmres import fgmres
            return fgmres(
                rhs, matvec, tol=tol, max_iter=self.setup_max_iter,
                restart=min(self.setup_krylov, max(1, self.setup_max_iter)),
                x0=None, if_rtol=False, verbose=False)

    def _setup_vectors(self, operator: Any, vectors: Tensor,
                       level: int, solver_kind: str,
                       operator_kind: str, setup_type: str) -> Tensor:
        """Perform strict null-vector setup for one level."""
        if self.setup_iters == 0:
            return vectors

        if operator_kind == "normal":
            if (not hasattr(operator, "adjoint_apply") or
                    (isinstance(operator, _FineOperator) and
                     operator._adjoint is None)):
                raise RuntimeError(
                    "正规算子 setup 需要 fine_adjoint 或可构造的 coarse adjoint；"
                    "自定义 fine_matvec 不会自动假定 gamma5-Hermiticity")

            def apply_setup(value: Tensor) -> Tensor:
                image = _call_matvec(operator, value)
                return _call_matvec(operator.adjoint_apply, image)
        else:
            apply_setup = lambda value: _call_matvec(operator, value)

        current = vectors.clone()
        for iteration in range(self.setup_iters):
            if self.setup_pre_orthonormalize:
                current = _global_orthogonalise(current)
            updated = _torch.zeros_like(current)
            relative_residuals: List[float] = []
            for vector_index in range(int(current.shape[0])):
                basis = current[vector_index]
                field = basis.reshape(operator.dof, *operator.shape)
                if setup_type == "test":
                    rhs = field
                    rhs_norm = float(_torch.norm(rhs).item())
                    if rhs_norm <= 1e-30:
                        solution = _torch.zeros_like(field)
                        relative_residuals.append(0.0)
                    else:
                        threshold = self.setup_tol * rhs_norm
                        solution = self._setup_linear_solve(
                            rhs, apply_setup, solver_kind, threshold)
                        residual = rhs - apply_setup(solution)
                        relative_residuals.append(
                            float(_torch.norm(residual).item()) / rhs_norm)
                else:
                    # NULL_VECTOR_SETUP: solve A*delta=A*B from zero and
                    # retain the relaxed residual B-delta. This is the same
                    # initial-guess relaxation used by QUDA's solver.
                    image = apply_setup(field)
                    image_norm = float(_torch.norm(image).item())
                    if image_norm <= 1e-30:
                        solution = field.clone()
                        relative_residuals.append(0.0)
                    else:
                        threshold = self.setup_tol * image_norm
                        correction = self._setup_linear_solve(
                            image, apply_setup, solver_kind, threshold)
                        solution = field - correction
                        residual = image - apply_setup(correction)
                        relative_residuals.append(
                            float(_torch.norm(residual).item()) / image_norm)
                updated[vector_index] = solution.reshape_as(basis)
            current = updated
            if self.setup_post_orthonormalize:
                current = _global_orthogonalise(current)
            self.setup_history.append({
                "level": level,
                "iteration": iteration + 1,
                "method": self.setup_method,
                "solver": solver_kind,
                "operator": operator_kind,
                "setup_type": setup_type,
                "relative_residual": relative_residuals,
            })
        return current

    def setup(self) -> "_MultigridHierarchy":
        if not self._distributed_process_grid:
            return self._setup_impl()
        from pyqcu.torch.tools import _mpi_roll
        with _mpi_roll.distributed_roll(
                self.comm, self.process_grid, self.fine_shape):
            return self._setup_impl()

    def _distributed_roll_scope(self):
        """Return the hierarchy's active distributed roll scope, if needed."""
        if not self._distributed_process_grid:
            return nullcontext()
        from pyqcu.torch.tools import _mpi_roll

        current = _mpi_roll.current_context()
        if (current is not None and current.comm is self.comm and
                tuple(current.process_grid) == tuple(self.process_grid) and
                (current.local_extents is None or
                 tuple(current.local_extents) == tuple(self.fine_shape))):
            return nullcontext()
        return _mpi_roll.distributed_roll(
            self.comm, self.process_grid, self.fine_shape)

    def _setup_impl(self) -> "_MultigridHierarchy":
        if self._cuda_runtime_sealed or self._python_setup_assets_released:
            raise RuntimeError(
                "hierarchy 已 seal 或移交 runtime ownership；"
                "Python setup 资产已释放")
        if self._setup_done:
            return self
        # ``cann`` hides NPU/complex differences; keep the seed inside the
        # compatibility layer too, avoiding new direct torch dependencies in
        # the pure Python solver. With explicit null_vectors no random vectors
        # are generated, but later random diagnostics still keep a reproducible
        # starting point.
        _torch.manual_seed(self.seed)
        self.setup_history = []
        solver_kind = self._setup_solver_kind()
        if solver_kind != "random":
            if self.setup_type == "auto":
                setup_type = "test" if self.setup_method == "test" else "null"
            else:
                setup_type = self.setup_type
        else:
            setup_type = "null"
        current: Any = self._hierarchy_fine
        self.operators = [current]
        self.levels = []
        self.transfers = []
        self.coarsening_operators = []
        self.strict_setup_stats = []
        for level in range(self._transition_count):
            if self._distributed_process_grid:
                from pyqcu.torch.tools import _mpi_roll
                _mpi_roll.set_local_extents(current.shape)
            nvec = self._nvec_list[level]
            if level < len(self._null_vectors):
                # Transfer construction only reads the supplied basis.  Avoid
                # an extra full-field clone in the common random/zero-iteration
                # setup path; iterative setup mutates its working vectors, so
                # keep the defensive clone there.
                null = self._null_vectors[level]
                if solver_kind != "random":
                    null = null.clone()
            elif self.propagate_null_vectors and level > 0 and solver_kind == "random":
                previous = self.transfers[level - 1]
                restricted = []
                for vector in previous.B:
                    if vector.device != previous.V.device:
                        vector = vector.to(device=previous.V.device)
                    fine = vector.reshape(
                        previous.fine_dof, *previous.fine_shape)
                    restricted.append(previous.restrict(fine))
                null = _torch.stack(restricted, dim=0)
                reference = self._reference_field(current)
                if (null.dtype != reference.dtype or
                        null.device != reference.device):
                    null = null.to(
                        dtype=reference.dtype, device=reference.device)
            else:
                reference = self._reference_field(current)
                null = self._random_null(current, nvec, reference.dtype, reference.device)
            if solver_kind != "random":
                operator_kind = self._setup_operator_kind(solver_kind, level=level)
                null = self._setup_vectors(
                    current, null, level, solver_kind, operator_kind, setup_type)
                # Save logical vectors after setup for later diagnostics/caller
                # inspection; StrictTransfer additionally performs one
                # aggregate-local orthogonalization internally.
                if level < len(self._null_vectors):
                    self._null_vectors[level] = null
                else:
                    self._null_vectors.append(null)
            else:
                operator_kind = (
                    "schur" if self._compact_parity else "full")
            transfer = StrictTransfer(
                null_vectors=null, fine_shape=current.shape,
                fine_spin=current.spin, fine_color=current.color,
                coarse_spin=1 if self._compact_parity else 2,
                spin_block_size=1 if self._compact_parity else None,
                block_size=self._block_sizes[level],
                n_block_ortho=self.n_block_ortho,
                offload_basis=self.strict_offload_null_basis,
                verbose=self.verbose)
            if transfer.basis_offloaded:
                if level < len(self._null_vectors):
                    self._null_vectors[level] = None
                del null
            coarsening_operator: Any = current
            if (self._strict_mode and
                    self.coarse_grid_solution_types[level] == "matpc" and
                    self.smoother_solve_types[level] == "direct_pc"):
                # QUDA coarsens the full-field first-order operator X^{-1}D;
                # parity Schur is created separately for smoothing/solving.
                coarsening_operator = _LeftPreconditionedOperator(current)
            batched_strict_setup = (
                self._strict_mode and self.materialize_coarse and
                self.strict_galerkin_mode != "column")
            coarse = StrictCoarseOperator(
                transfer, coarsening_operator,
                materialize=(self.materialize_coarse and
                             not batched_strict_setup),
                max_materialize_elements=self.max_materialize_elements,
                verbose=self.verbose)
            if batched_strict_setup:
                from pyqcu.torch.tools._strict_galerkin import (
                    build_strict_galerkin,
                    build_strict_galerkin_colored,
                    strict_galerkin_colored_memory_model,
                    strict_galerkin_memory_model,
                )
                if hasattr(coarsening_operator, "batch_apply"):
                    batch_apply = coarsening_operator.batch_apply
                else:
                    batch_apply = lambda values: _torch.stack([
                        _call_matvec(coarsening_operator, item)
                        for item in values
                    ], dim=0)
                setup_mode = self.strict_galerkin_mode
                if setup_mode == "auto":
                    site_batch = min(
                        self.strict_galerkin_projection_batch,
                        prod(transfer.coarse_shape))
                    common_model = {
                        "coarse_dof": transfer.coarse_dof,
                        "fine_dof": transfer.fine_dof,
                        "fine_shape": transfer.fine_shape,
                        "coarse_shape": transfer.coarse_shape,
                        "block_size": transfer.block_size,
                        "element_size": int(transfer.V.element_size()),
                        "include_raw_links": False,
                        "retain_blocks": False,
                    }
                    site_model = strict_galerkin_memory_model(
                        **common_model, site_batch_size=site_batch)
                    colored_model = strict_galerkin_colored_memory_model(
                        **common_model,
                        column_batch_size=min(
                            transfer.coarse_dof,
                            self.strict_galerkin_column_batch),
                        projection_site_batch_size=site_batch)
                    budget = self.strict_galerkin_max_workspace_bytes
                    site_fits = (
                        budget is None or
                        site_model["workspace_upper_bytes"] <= budget)
                    setup_mode = (
                        "site-batch" if site_fits and
                        site_model["operator_calls"] <=
                        colored_model["operator_calls"] else "colored")
                if setup_mode == "colored":
                    setup_result = build_strict_galerkin_colored(
                        transfer,
                        batch_apply,
                        column_batch_size=self.strict_galerkin_column_batch,
                        projection_site_batch_size=(
                            self.strict_galerkin_projection_batch),
                        check_fine_support=self.strict_galerkin_check_support,
                        include_raw_links=(
                            self.strict_galerkin_include_raw_links),
                        retain_blocks=False,
                        max_workspace_bytes=(
                            self.strict_galerkin_max_workspace_bytes),
                        verbose=self.verbose,
                        block_dtype=self.strict_galerkin_block_dtype,
                        block_device=self.strict_galerkin_block_device,
                        offload_blocked=self.strict_offload_null_basis,
                    )
                else:
                    setup_result = build_strict_galerkin(
                        transfer,
                        batch_apply,
                        site_batch_size=self.strict_galerkin_projection_batch,
                        check_fine_support=self.strict_galerkin_check_support,
                        include_raw_links=(
                            self.strict_galerkin_include_raw_links),
                        retain_blocks=False,
                        max_workspace_bytes=(
                            self.strict_galerkin_max_workspace_bytes),
                        verbose=self.verbose,
                        block_dtype=self.strict_galerkin_block_dtype,
                        block_device=self.strict_galerkin_block_device,
                    )
                setup_result.install(coarse)
                setup_result.stats["requested_probe_mode"] = (
                    self.strict_galerkin_mode)
                setup_result.stats["effective_probe_mode"] = setup_mode
                setup_result.stats["requested_column_batch_size"] = (
                    self.strict_galerkin_column_batch)
                setup_result.stats["requested_projection_site_batch_size"] = (
                    self.strict_galerkin_projection_batch)
                setup_result.stats["max_workspace_bytes"] = (
                    self.strict_galerkin_max_workspace_bytes)
                self.strict_setup_stats.append(dict(setup_result.stats))
            self.transfers.append(transfer)
            self.coarsening_operators.append(coarsening_operator)
            self.operators.append(coarse)
            self.levels.append(_Level(
                index=level, operator=current, transfer=transfer,
                spin=current.spin, color=current.color, shape=current.shape))
            current = coarse
        self.levels.append(_Level(
            index=self._transition_count, operator=current, transfer=None,
            spin=current.spin, color=current.color, shape=current.shape))
        if self._strict_mode:
            self.matpc_operators = [
                StrictMatPCOperator(op, parity=self.target_parity)
                for op in self.operators]
            # Retain the raw Schur object only for comparison with the old
            # full-coarse path; the strict V-cycle uses the symmetric
            # left-preconditioned MATPC object above.
            self.parity_operators = [ParitySchurOperator(op)
                                     for op in self.operators]
        elif self.use_parity and not self._compact_parity:
            self.parity_operators = [ParitySchurOperator(op)
                                     for op in self.operators]
        elif self._compact_parity:
            # Retain the original full Schur entry for solve_parity/diagnostics;
            # the compact hierarchy itself no longer checkerboards the coarse
            # operator a second time.
            self.parity_operators = [ParitySchurOperator(self._fine_full)]
        self._setup_done = True
        return self

    @staticmethod
    def _unique_tensor_storage_bytes(values: Iterable[Any]) -> Tuple[int, int]:
        """Return unique storage bytes/count for tensor-like values."""
        storages: Dict[Tuple[str, int], int] = {}
        for value in values:
            if value is None or not hasattr(value, "data_ptr"):
                continue
            try:
                storage = value.untyped_storage()
                pointer = int(storage.data_ptr())
                nbytes = int(storage.nbytes())
            except (AttributeError, RuntimeError):
                pointer = int(value.data_ptr())
                nbytes = int(value.numel()) * int(value.element_size())
            device = str(getattr(value, "device", "unknown"))
            storages[(device, pointer)] = max(
                storages.get((device, pointer), 0), nbytes)
        return sum(storages.values()), len(storages)

    def _detach_python_setup_assets(self) -> Dict[str, Any]:
        """Drop Python hierarchy references while callers own exported assets."""
        if self._python_setup_assets_released:
            return dict(self._python_setup_assets_release_report)
        if not self._strict_mode or not self._setup_done:
            raise RuntimeError("释放 Python setup assets 要求已 setup 的 strict hierarchy")

        detached: List[Any] = list(self._null_vectors)
        for transfer in self.transfers:
            detached.extend((getattr(transfer, "B", None),
                             getattr(transfer, "V", None),
                             getattr(transfer, "_qcu_blocked_storage", None)))
        detached.append(getattr(self._fine, "_diagonal", None))
        detached.extend(getattr(self._fine, "_diagonal_inv", {}).values())
        detached_bytes, detached_count = self._unique_tensor_storage_bytes(detached)

        for transfer in self.transfers:
            transfer.B = None
            transfer.V = None
            transfer._qcu_blocked_storage = None
        self._null_vectors = []
        self._fine._diagonal = None
        self._fine._diagonal_inv.clear()
        self._fine._matvec = None
        self._fine._adjoint = None
        self._fine._batch_matvec = None
        self.U = self.clover_term = self.kappa = self.u_0 = None
        self.fine_dslash = None
        for operator in self.operators[1:]:
            if isinstance(operator, StrictCoarseOperator):
                operator.blocks = None
                operator.X = operator.X_inv = None
                operator.Y_forward = operator.Y_backward = None
                operator.Y_backward_storage = None
                operator.Yhat_forward = operator.Yhat_backward = None
                operator._strict_packed_assets = None
                operator._dense = None
                operator.fine_operator = None
        self.levels = []
        self.transfers = []
        self.operators = []
        self.coarsening_operators = []
        self.parity_operators = []
        self.matpc_operators = []
        self._python_setup_assets_released = True
        self._python_setup_assets_release_report = {
            "released": True,
            "detached_setup_storage_bytes": int(detached_bytes),
            "detached_setup_storage_count": int(detached_count),
            "note": "allocator delta may be smaller when caller retains aliases",
        }
        return dict(self._python_setup_assets_release_report)

    def release_python_setup_assets(self) -> Dict[str, Any]:
        """Release duplicate hierarchy storage after exporting runtime assets.

        The caller must retain the exported ``V/Yhat/(X,X^-1)`` tensors (for
        example in a ``QcuStrictAssetBinding``) before calling this method.
        This is the safe pre-runtime release used by the cold c128 path.
        """
        return self._detach_python_setup_assets()

    def seal_cuda_runtime(self, *, runtime_assets_bound: bool = False
                          ) -> Dict[str, Any]:
        """Detach Python setup tensors after QCU has bound stable packed assets.

        This is intentionally destructive: Python ``apply/solve/verify`` and a
        second asset export are disabled.  The C++ binding must already own the
        packed ``V/Yhat/(X,X^-1)`` tensors, hence the explicit acknowledgement.
        The returned byte count describes detached storage references; actual
        allocator reduction can be smaller when the caller retains aliases.
        """
        if self._cuda_runtime_sealed:
            return dict(self._cuda_runtime_seal_report)
        if not runtime_assets_bound:
            raise RuntimeError(
                "seal_cuda_runtime 要求 runtime_assets_bound=True，"
                "避免释放仍未绑定的 QCU 资产")
        if not self._strict_mode or not self._setup_done:
            raise RuntimeError("seal_cuda_runtime 要求已 setup 的 strict hierarchy")
        release_report = self._detach_python_setup_assets()
        self._cuda_runtime_sealed = True
        self._cuda_runtime_seal_report = {
            **release_report,
            "sealed": True,
        }
        return dict(self._cuda_runtime_seal_report)

    init = setup

    @staticmethod
    def _reference_field(operator: Any) -> Tensor:
        if isinstance(operator, _FineOperator) and operator._diagonal is not None:
            dtype = operator._diagonal.dtype
            device = operator._diagonal.device
        elif isinstance(operator, CompactParityOperator):
            return operator.reference_field()
        elif isinstance(operator, StrictCoarseOperator):
            reference = operator._asset_reference()
            dtype = reference.dtype
            device = reference.device
        else:
            dtype = device = None
        if dtype is None:
            # The coarse transfer can always obtain dtype/device from the
            # parent V; a fine user callable without diagonal needs
            # null_vectors supplied before the first solve.
            raise ValueError("随机 null vectors 需要显式 null_vectors 或 fine operator diagonal")
        return _torch.zeros(size=[operator.dof, *operator.shape], dtype=dtype, device=device)

    @_distributed_roll_method
    def apply(self, value: Tensor) -> Tensor:
        self.setup()
        flat, shape_kind = self._to_flat(value, self._fine)
        # ``operators[0]`` is compact ``S_o`` in MATPC mode, whereas the
        # public ``apply`` API has historically meant the full fine operator.
        # Keep that contract stable; the compact action is exposed separately
        # through ``apply_compact`` and is used internally by ``v_cycle``.
        if self._compact_parity:
            result = self._fine_full.apply(flat)
        else:
            result = self.operators[0].apply(flat)
        return self._from_flat(result, shape_kind, self.fine_spin, self.fine_color)

    matvec = apply

    @_distributed_roll_method
    def apply_compact(self, value: Tensor) -> Tensor:
        """Apply the current MATPC hierarchy's compact ``S_o``.

        This entry point is meaningful only when
        ``setup_operator='schur'``; full mode should still use ``apply``. Input
        and output layouts are both ``[fine_dof, X, Y, Z, T/2]``.
        """
        self.setup()
        if not self._compact_parity or self._fine_compact is None:
            raise RuntimeError(
                "apply_compact 要求 setup_operator='schur'")
        return self._fine_compact.apply(value)

    matvec_compact = apply_compact

    def _to_flat(self, value: Tensor, level_operator: Any) -> Tuple[Tensor, str]:
        if value.ndim == 5 and int(value.shape[0]) == level_operator.dof:
            return value, "flat"
        if (value.ndim == 6 and int(value.shape[0]) == level_operator.spin and
                int(value.shape[1]) == level_operator.color):
            return value.reshape(level_operator.dof, *level_operator.shape), "spin_color"
        raise ValueError(
            f"场应为 [{level_operator.dof},*shape] 或 "
            f"[{level_operator.spin},{level_operator.color},*shape]，得到 {tuple(value.shape)}")

    @staticmethod
    def _from_flat(value: Tensor, shape_kind: str, spin: int = 4,
                   color: int = 3) -> Tensor:
        if shape_kind == "flat":
            return value
        return value.reshape(spin, color, *value.shape[-4:])

    @staticmethod
    def _strict_mr_smooth(matpc: StrictMatPCOperator, rhs: Tensor,
                          solution: Tensor, steps: int) -> Tensor:
        """Run a fixed number of MR steps in the current level's compact MATPC space."""
        x = solution
        for _ in range(max(0, int(steps))):
            residual = rhs - matpc.apply(x)
            image = matpc.apply(residual)
            denominator = tools.vdot(image, image)
            if float(_torch.abs(denominator).item()) < 1e-30:
                break
            alpha = tools.vdot(image, residual) / denominator
            x = x + alpha * residual
        return x

    def _strict_v_cycle(self, rhs: Tensor, level: int) -> Tensor:
        """Reproduce QUDA's MATPC V-cycle field semantics.

        The current level accepts either a full RHS (recursive-level entry) or
        an already-prepared single-parity RHS (outermost MATPC preconditioner
        entry). Restriction reads only the target parity, but the next level
        RHS is always restored to the full coarse lattice.
        """
        matpc = self.matpc_operators[level]
        full_input = (
            rhs.ndim == 5 and int(rhs.shape[0]) == matpc.dof and
            tuple(int(x) for x in rhs.shape[-4:]) == matpc.shape)
        if full_input:
            prepared_rhs = matpc.rhs(rhs)
        else:
            prepared_rhs = matpc._validate_compact(rhs)

        if level == len(self.operators) - 1:
            target_solution = matpc.solve(
                prepared_rhs, tol=self.coarse_tol,
                max_iter=self.coarse_max_iter, restart=self.restart,
                direct_solve_max=self.direct_solve_max,
                verbose=self.verbose)
        else:
            target_solution = _torch.zeros_like(prepared_rhs)
            target_solution = self._strict_mr_smooth(
                matpc, prepared_rhs, target_solution, self.nu_pre)
            residual = prepared_rhs - matpc.apply(target_solution)

            transfer = self.transfers[level]
            coarse_rhs = transfer.restrict_parity(
                residual, self.target_parity)
            coarse_error = self._strict_v_cycle(coarse_rhs, level + 1)
            correction = transfer.prolong_parity(
                coarse_error, self.target_parity)
            target_solution = target_solution + correction
            target_solution = self._strict_mr_smooth(
                matpc, prepared_rhs, target_solution, self.nu_post)

        if full_input:
            return matpc.reconstruct(rhs, target_solution)
        return target_solution

    def _mr_smooth(self, level: int, rhs: Tensor, solution: Tensor,
                   steps: int) -> Tensor:
        operator = self.operators[level]
        x = solution
        for _ in range(max(0, steps)):
            residual = rhs - operator.apply(x)
            if self._compact_parity:
                # Every operator in a compact MATPC hierarchy already acts on
                # the target odd geometry.  Applying another checkerboard
                # Schur complement here would halve the coarse lattice a
                # second time and is not QUDA's recursive MATPC path.
                image = operator.apply(residual)
                denominator = tools.vdot(image, image)
                if float(_torch.abs(denominator).item()) < 1e-30:
                    break
                alpha = tools.vdot(image, residual) / denominator
                x = x + alpha * residual
                continue
            if self.use_parity:
                correction = self.parity_operators[level].mr_correction(residual, steps=1)
                x = x + correction
                continue
            image = operator.apply(residual)
            denominator = tools.vdot(image, image)
            if float(_torch.abs(denominator).item()) < 1e-30:
                break
            alpha = tools.vdot(image, residual) / denominator
            x = x + alpha * residual
        return x

    def _coarse_solve(self, level: int, rhs: Tensor) -> Tensor:
        operator = self.operators[level]
        if self._compact_parity:
            # Compact mode has already eliminated the fine even sites.  Coarse
            # levels are Galerkin operators on that odd geometry, so solve
            # them directly instead of constructing a second checkerboard
            # Schur complement.
            n = int(rhs.numel())
            if (isinstance(operator, StrictCoarseOperator) and
                    operator.blocks is not None and n <= self.direct_solve_max):
                dense = operator.dense_matrix
                solution = _torch.linalg_solve(dense, rhs.reshape(-1))
                return solution.reshape(rhs.shape)
            from ._gmres import fgmres
            return fgmres(rhs, operator.apply, tol=self.coarse_tol,
                          max_iter=self.coarse_max_iter,
                          restart=min(self.restart, max(1, self.coarse_max_iter)),
                          if_rtol=True, verbose=self.verbose)
        if self.use_parity:
            # When MATPC is enabled, QUDA also lands each level's coarse solve
            # on the target-parity Schur system; thus with max_level=1 the
            # finest level likewise follows the full parity path instead of
            # using checkerboard only in smoothing.
            return self.parity_operators[level].solve(
                rhs, tol=self.coarse_tol, max_iter=self.coarse_max_iter,
                restart=min(self.restart, max(1, self.coarse_max_iter)),
                verbose=self.verbose)
        n = int(rhs.numel())
        if (isinstance(operator, StrictCoarseOperator) and
                operator.blocks is not None and n <= self.direct_solve_max):
            dense = operator.dense_matrix
            solution = _torch.linalg_solve(dense, rhs.reshape(-1))
            return solution.reshape(rhs.shape)
        from ._gmres import fgmres
        return fgmres(rhs, operator.apply, tol=self.coarse_tol,
                      max_iter=self.coarse_max_iter,
                      restart=min(self.restart, max(1, self.coarse_max_iter)),
                      if_rtol=True, verbose=self.verbose)

    @_distributed_roll_method
    def v_cycle(self, rhs: Tensor, level: int = 0) -> Tensor:
        self.setup()
        if self._strict_mode:
            return self._strict_v_cycle(rhs, level)
        operator = self.operators[level]
        if level == len(self.operators) - 1:
            return self._coarse_solve(level, rhs)
        x = _torch.zeros_like(rhs)
        x = self._mr_smooth(level, rhs, x, self.nu_pre)
        residual = rhs - operator.apply(x)
        coarse_rhs = self.transfers[level].restrict(residual)
        coarse_error = self.v_cycle(coarse_rhs, level + 1)
        x = x + self.transfers[level].prolong(coarse_error)
        x = self._mr_smooth(level, rhs, x, self.nu_post)
        return x

    def qcu_transition_assets(self, dtype: Any = None, device: Any = None,
                              strict: bool = True,
                              materialize: bool = False) -> List[Dict[str, Any]]:
        """Export QCU-consumable assets for every fine-to-coarse transition.

        Each returned item contains ``null_vectors`` (QCU blocked ``P``
        layout), ``sitting``, ``hop_nn``, ``hop_diag`` (wide 33-point coarse
        operator), plus metadata for both endpoint geometries/DOFs. The item's
        ``level`` starts at 0 and corresponds to ``operators[level] ->
        operators[level + 1]``; in compact mode ``operator_kind`` is
        ``compact_schur`` for the first level and ``compact_galerkin``
        thereafter, avoiding mistaking coarse levels for another checkerboard
        Schur.

        While ``StrictCoarseOperator`` is matrix-free, this export is
        read-only by default and does not trigger column-wise materialization;
        if exact 33-point assets really must be generated from a generic fine
        operator, the caller must explicitly pass ``materialize=True``. For
        large lattices prefer the batched/local builders in
        ``pyqcu.torch.tools.build_stencil_mt`` to generate stencils for the
        CUDA driver, so O(N_site*N_dof) reference probing is not mistaken for a
        scalable setup path.
        """
        self.setup()
        assets: List[Dict[str, Any]] = []
        for level, transfer in enumerate(self.transfers):
            coarse = self.operators[level + 1]
            if not isinstance(coarse, StrictCoarseOperator):
                raise RuntimeError(
                    f"transition {level} 的 coarse operator 类型不支持 QCU 导出")
            if coarse.blocks is None and not materialize:
                raise RuntimeError(
                    f"transition {level} 仍是 matrix-free；QCU stencil 导出会触发"
                    "逐列 materialize。请显式设置 materialize=True，或使用"
                    " tools.build_stencil_mt/build_stencil_local 构建批量 stencil")
            sitting, hop_nn, hop_diag = coarse.to_qcu_stencil(
                dtype=dtype, device=device, strict=strict)
            null_vectors = transfer.to_qcu_blocked(dtype=dtype, device=device)
            assets.append({
                "level": level,
                "fine_shape": transfer.fine_shape,
                "fine_full_shape": self.fine_shape,
                "coarse_shape": transfer.coarse_shape,
                "fine_dof": transfer.fine_dof,
                "coarse_dof": transfer.coarse_dof,
                "compact_parity": self._compact_parity,
                "parity": (self._fine_compact.parity
                            if self._fine_compact is not None else None),
                "eliminated_parity": (
                    self._fine_compact.eliminated_parity
                    if self._fine_compact is not None else None),
                "operator_kind": (
                    "compact_schur" if self._compact_parity and level == 0
                    else "compact_galerkin" if self._compact_parity
                    else "full"),
                "null_vectors": null_vectors,
                "sitting": sitting,
                "hop_nn": hop_nn,
                "hop_diag": hop_diag,
                "stencil": (sitting, hop_nn, hop_diag),
            })
        return assets

    # Caller-facing synonymous entry point; keep one explicit primary name to
    # avoid confusion with the old MG API.
    export_qcu_assets = qcu_transition_assets

    def qcu_strict_transition_assets(
            self, dtype: Any = None, device: Any = None,
            materialize: bool = False, include_raw_links: bool = True,
            runtime_start_level: Optional[int] = None
            ) -> List[Dict[str, Any]]:
        """Export the four-slot backend assets of a strict hierarchy.

        The fixed slot order per transition is ``V/raw Y/Yhat/(X,Xinv)``.
        Unlike the old 33-point compact-Schur four slots, both endpoint
        geometries here are the full lattice; single-parity only selects fine
        sites when running ``R/P`` and does not change asset sizes.
        """
        self.setup()
        if not self._strict_mode:
            raise RuntimeError(
                "qcu_strict_transition_assets 仅适用于 hierarchy_mode='strict'")
        slot_order = (
            "null_vectors", "raw_links", "preconditioned_links",
            "onsite_pair")
        assets: List[Dict[str, Any]] = []
        for level, transfer in enumerate(self.transfers):
            coarse = self.operators[level + 1]
            if not isinstance(coarse, StrictCoarseOperator):
                raise RuntimeError(
                    f"transition {level} 的 coarse operator 类型不支持 strict 导出")
            if (coarse.blocks is None and
                    coarse._strict_packed_assets is None and not materialize):
                raise RuntimeError(
                    f"transition {level} 仍是 matrix-free；strict 资产导出会触发"
                    "逐列 materialize。请显式设置 materialize=True，或使用"
                    "批量 Galerkin 构建器生成 X/Y/Yhat")
            coarse_assets = coarse.to_qcu_strict_assets(
                dtype=dtype, device=device,
                include_raw_links=include_raw_links)
            include_null = (
                runtime_start_level is None or level >= runtime_start_level)
            assets.append({
                "level": level,
                "fine_shape": transfer.fine_shape,
                "coarse_shape": transfer.coarse_shape,
                "fine_dof": transfer.fine_dof,
                "coarse_dof": transfer.coarse_dof,
                "fine_full_geometry": True,
                "coarse_full_geometry": True,
                "target_parity": self.target_parity,
                "operator_kind": "strict_full_preconditioned",
                "slot_order": slot_order,
                "null_vectors": (transfer.to_qcu_blocked(
                    dtype=dtype, device=device) if include_null else None),
                **coarse_assets,
            })
        return assets

    export_qcu_strict_assets = qcu_strict_transition_assets

    def bind_qcu_strict_assets(
            self, set_ptrs: Tensor, dtype: Any = None, device: Any = None,
            start_level: int = 1, retain_raw_links: bool = False,
            materialize: bool = False) -> QcuStrictAssetBinding:
        """Export and bind strict CUDA runtime assets, returning an explicit
        lifetime handle.

        ``start_level=1`` means recursion enters from the first coarse level;
        thus the fine->level-1 ``V`` is not resident in this coarse hierarchy.
        Raw ``Y`` is omitted by default; pass ``retain_raw_links=True``
        explicitly when diagnostic primitives need it.
        """
        assets = self.qcu_strict_transition_assets(
            dtype=dtype, device=device, materialize=materialize,
            include_raw_links=retain_raw_links,
            runtime_start_level=int(start_level))
        return QcuStrictAssetBinding(
            set_ptrs, assets, start_level=start_level,
            retain_raw_links=retain_raw_links)

    def solve(self, b: Tensor, x0: Optional[Tensor] = None) -> Tensor:
        self.setup()
        if not self._distributed_process_grid:
            return self._solve_impl(b, x0=x0)
        from pyqcu.torch.tools import _mpi_roll

        with _mpi_roll.distributed_roll(
                self.comm, self.process_grid, self.fine_shape):
            return self._solve_impl(b, x0=x0)

    def _solve_impl(self, b: Tensor, x0: Optional[Tensor] = None) -> Tensor:
        b_flat, shape_kind = self._to_flat(b, self._fine_full)
        guess = None
        if x0 is not None:
            guess, guess_kind = self._to_flat(x0, self._fine_full)
            if guess_kind != shape_kind:
                raise ValueError("b 与 x0 的 spin/color 布局必须一致")
        from ._gmres import fgmres
        history: List[float] = []
        solver_stats: Dict[str, Any] = {}
        vcycle_calls = {"top_level": 0}

        def strict_precondition(residual: Tensor) -> Tensor:
            vcycle_calls["top_level"] += 1
            return self._strict_v_cycle(residual, 0)

        def legacy_precondition(residual: Tensor) -> Tensor:
            vcycle_calls["top_level"] += 1
            return self.v_cycle(residual)

        if self._strict_mode:
            matpc = self.matpc_operators[0]
            pc_rhs = matpc.rhs(b_flat)
            pc_guess = None
            if guess is not None:
                pc_guess = matpc.checkerboard.extract(
                    guess, self.target_parity)
            target_solution = fgmres(
                pc_rhs, matpc.apply,
                tol=self.tol, max_iter=self.max_iter, restart=self.restart,
                x0=pc_guess,
                precond=strict_precondition,
                if_rtol=True, verbose=self.verbose, history=history,
                stats=solver_stats)
            solution = matpc.reconstruct(b_flat, target_solution)
        elif self._compact_parity:
            assert self._fine_compact is not None
            odd_rhs = self._fine_compact.rhs(b_flat)
            odd_guess = None
            if guess is not None:
                odd_guess = self._fine_compact.layout.extract(
                    guess, self._fine_compact.parity)
            odd_solution = fgmres(
                odd_rhs, self._fine_compact.apply,
                tol=self.tol, max_iter=self.max_iter, restart=self.restart,
                x0=odd_guess,
                precond=legacy_precondition,
                if_rtol=True, verbose=self.verbose, history=history,
                stats=solver_stats)
            solution = self._fine_compact.reconstruct(b_flat, odd_solution)
        else:
            solution = fgmres(
                b_flat, self.operators[0].apply,
                tol=self.tol, max_iter=self.max_iter, restart=self.restart,
                x0=guess,
                precond=legacy_precondition,
                if_rtol=True, verbose=self.verbose, history=history,
                stats=solver_stats)
        self.convergence_history = history
        tolerance_absolute = solver_stats.get("tolerance_absolute")
        native_relative = (
            float(solver_stats.get("final_residual", float("inf"))) /
            max(float(tolerance_absolute), 1e-30) * self.tol
            if tolerance_absolute is not None else None)
        residual_scope = getattr(
            self, "residual_scope",
            "matpc" if self._strict_mode else
            "schur" if self._compact_parity else "full")
        self.last_solve_report = {
            **solver_stats,
            "backend": "torch",
            "variant": "strict" if self._strict_mode else self.hierarchy_mode,
            "device": str(b_flat.device),
            "outer_solver": "FGMRES",
            "residual_scope": residual_scope,
            "stop_criterion": "relative_native_residual",
            "native_relative_residual": native_relative,
            "tolerance": float(self.tol),
            "restart": int(self.restart),
            "coarse_max_iter": int(self.coarse_max_iter),
            "coarse_tolerance": float(self.coarse_tol),
            "initial_guess": "provided" if x0 is not None else "zero",
            "trace": False,
            "vcycle_calls": vcycle_calls,
        }
        if shape_kind == "spin_color":
            return solution.reshape(self.fine_spin, self.fine_color, *self.fine_shape)
        return solution

    @_distributed_roll_method
    def solve_parity(self, b: Tensor, tol: Optional[float] = None,
                     max_iter: Optional[int] = None) -> Tensor:
        """Solve directly with the finest Schur complement and reconstruct a full solution, for parity comparison validation."""
        self.setup()
        if not self.use_parity:
            raise RuntimeError("solve_parity 要求 use_parity=True")
        b_flat, shape_kind = self._to_flat(b, self._fine_full)
        if self._strict_mode:
            schur = self.matpc_operators[0]
        elif self._compact_parity:
            assert self._fine_compact is not None
            schur: Any = self._fine_compact
        else:
            schur = self.parity_operators[0]
        from ._gmres import fgmres
        parity_rhs = schur.rhs(b_flat)
        parity_solution = fgmres(
            parity_rhs, schur.apply,
            tol=self.tol if tol is None else float(tol),
            max_iter=self.max_iter if max_iter is None else int(max_iter),
            restart=self.restart, if_rtol=True, verbose=self.verbose)
        result = schur.reconstruct(b_flat, parity_solution)
        if shape_kind == "spin_color":
            return result.reshape(self.fine_spin, self.fine_color, *self.fine_shape)
        return result

    @_distributed_roll_method
    def diagnostics(self, seed_field: Optional[Tensor] = None) -> Dict[str, float]:
        """Run P/R, Galerkin, adjoint, and Schur diagnostics needed for small-lattice validation."""
        self.setup()
        if not self.transfers:
            raise RuntimeError("至少需要一个 coarse 层才能运行 MG diagnostics")
        if seed_field is None:
            if self._fine_full._diagonal is not None:
                dtype = self._fine_full._diagonal.dtype
                device = self._fine_full._diagonal.device
            else:
                dtype = self.transfers[0].V.dtype
                device = self.transfers[0].V.device
            seed_field = _torch.randn(
                size=[self.fine_dof, *self.fine_shape],
                dtype=dtype, device=device)
        if self._compact_parity:
            assert self._fine_compact is not None
            if (seed_field.ndim == 5 and
                    int(seed_field.shape[0]) == self.fine_dof and
                    tuple(int(x) for x in seed_field.shape[1:]) == self.fine_shape):
                full_seed = seed_field
                fine = self._fine_compact.layout.extract(
                    full_seed, self._fine_compact.parity)
            elif (seed_field.ndim == 5 and
                  int(seed_field.shape[0]) == self.fine_dof and
                  tuple(int(x) for x in seed_field.shape[1:]) == self._fine_compact.shape):
                full_seed = self._fine_compact.layout.embed(
                    seed_field, self._fine_compact.parity, self.fine_dof)
                fine = seed_field
            else:
                raise ValueError(
                    "compact diagnostics seed_field 应为 full 或 odd compact 布局")
        else:
            full_seed = seed_field
            fine = seed_field
        result: Dict[str, float] = {}
        transfer = self.transfers[0]
        coarse = _torch.randn(
            size=[transfer.coarse_dof, *transfer.coarse_shape],
            dtype=fine.dtype, device=fine.device)
        result["transfer_RP"] = _relative_norm(
            transfer.restrict(transfer.prolong(coarse)) - coarse, coarse)
        lhs = tools.vdot(transfer.prolong(coarse), fine)
        rhs = tools.vdot(coarse, transfer.restrict(fine))
        result["transfer_adjoint"] = float(
            _torch.abs(lhs - rhs).item()) / max(
                float(_torch.norm(transfer.prolong(coarse)).item()) *
                float(_torch.norm(fine).item()), 1e-30)
        projected = transfer.prolong(transfer.restrict(fine))
        projected_twice = transfer.prolong(transfer.restrict(projected))
        result["transfer_projection"] = _relative_norm(
            projected_twice - projected, projected)
        result["transfer_projection_capture"] = (
            float(_torch.norm(projected).item()) /
            max(float(_torch.norm(fine).item()), 1e-30))
        coarse_operator = self.operators[1]
        galerkin_source = (
            self.coarsening_operators[0]
            if self._strict_mode else self.operators[0])
        direct = transfer.restrict(
            galerkin_source.apply(transfer.prolong(coarse)))
        result["galerkin_RDP"] = _relative_norm(coarse_operator.apply(coarse) - direct, direct)
        if self.use_parity:
            result["transfer_block_ortho"] = transfer.orthogonality_error()
            # Schur reconstruction error uses a random full RHS; it only tests
            # block algebra and does not require outer iteration convergence.
            if self._strict_mode:
                schur = self.matpc_operators[0]
                target_trial = _torch.randn(
                    size=[self.fine_dof, schur.checkerboard.volume],
                    dtype=fine.dtype, device=fine.device)
                reconstructed = schur.reconstruct(full_seed, target_trial)
                residual = full_seed - self._fine_full.apply(reconstructed)
                eliminated = schur.checkerboard.extract(
                    residual, schur.other_parity)
                result["schur_reconstruct_even"] = _relative_norm(
                    eliminated, full_seed)
            elif self._compact_parity:
                assert self._fine_compact is not None
                schur: Any = self._fine_compact
                odd_trial = _torch.randn(
                    size=[self.fine_dof, *schur.shape],
                    dtype=fine.dtype, device=fine.device)
                reconstructed = schur.reconstruct(full_seed, odd_trial)
                residual = full_seed - self._fine_full.apply(reconstructed)
                eliminated = schur.layout.extract(
                    residual, schur.eliminated_parity)
                result["schur_reconstruct_even"] = _relative_norm(
                    eliminated, full_seed)
            else:
                schur = self.parity_operators[0]
                odd_trial = _torch.randn(
                    size=[self.fine_dof, schur.checkerboard.volume],
                    dtype=fine.dtype, device=fine.device)
                reconstructed = schur.reconstruct(full_seed, odd_trial)
                residual = full_seed - self.operators[0].apply(reconstructed)
                result["schur_reconstruct_even"] = float(
                    _torch.norm(schur.checkerboard.extract(residual, 0)).item())
        return result


class StrictMultigrid(_MultigridHierarchy):
    """Public entry point strictly preserving full-coarse/per-level MATPC
    semantics.

    ``_MultigridHierarchy`` keeps its legacy/compact behavior; this class only
    fixes ``hierarchy_mode='strict'``, with all other constructor parameters
    identical. Constructing this class directly or using
    ``Multigrid(variant='strict')`` are the two ways to explicitly select
    Strict.

    **Factually deprecated (2026-12-09)**: the interface is retained for
    comparison/reference only; construction emits
    :class:`pyqcu._multigrid_warnings.StrictMultigridDeprecationWarning`.
    Unless the user explicitly requires touching Strict-MG, future batches do
    not update or optimize this class.
    """

    residual_scope = "matpc"

    def __init__(self, *args: Any, **kwargs: Any):
        warn_strict_multigrid_deprecated(backend="torch",
                                         context="StrictMultigrid")
        requested = kwargs.pop("hierarchy_mode", "strict")
        if self._normalise_hierarchy_mode(requested) != "strict":
            raise ValueError(
                "StrictMultigrid 不接受非 strict hierarchy_mode")
        kwargs.setdefault("strict_galerkin_mode", "auto")
        super().__init__(*args, hierarchy_mode="strict", **kwargs)
        self._closed = False

    def setup(self) -> "StrictMultigrid":
        if self._closed:
            raise RuntimeError("StrictMultigrid 已关闭")
        super().setup()
        return self

    def solve(self, b: Tensor, x0: Optional[Tensor] = None) -> Tensor:
        if self._closed:
            raise RuntimeError("StrictMultigrid 已关闭")
        return super().solve(b, x0=x0)

    def close(self) -> None:
        """Release Python setup hierarchies no longer in use."""
        if self._setup_done and not self._python_setup_assets_released:
            self.release_python_setup_assets()
        self._closed = True

    def __enter__(self) -> "StrictMultigrid":
        return self.setup()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


__all__ = [
    "StrictTransfer", "StrictCoarseOperator", "StrictMatPCOperator", "Checkerboard",
    "CompactParityLayout", "CompactParityOperator", "ParitySchurOperator",
    "QcuStrictAssetBinding", "StrictMultigrid",
]
