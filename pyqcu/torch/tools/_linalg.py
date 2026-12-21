"""Batched complex linear algebra for Torch fields.

``vdot_many``/``norm_many`` compute many inner products in one collective, and
the reduction helpers route through the backend-neutral MPI layer so the same
code works on one rank or a partitioned lattice.  Scalars are returned as
Python floats where the API says so.
"""
from __future__ import annotations

import os
from typing import Any, Sequence, Tuple

import numpy as np
from mpi4py import MPI

import pyqcu.cann as _torch


_BATCH_REDUCTIONS_ENV = "PYQCU_TORCH_BATCH_REDUCTIONS"


def _communicator(comm: Any = None) -> Any:
    """Return the active distributed context communicator when available."""
    if comm is not None:
        return comm
    # Local import avoids a tools-package import cycle.  Strict-MG executes
    # reductions inside this context so an explicit communicator is honored.
    from . import _mpi_roll

    context = _mpi_roll.current_context()
    if context is not None and hasattr(context.comm, "Allreduce"):
        return context.comm
    return MPI.COMM_WORLD


def _local_vdot_pair(pair: Tuple[Any, Any]) -> Any:
    try:
        left, right = pair
    except (TypeError, ValueError) as exc:
        raise TypeError("vdot_many entries must be (a, b) pairs") from exc
    if left.device != right.device:
        raise ValueError("vdot_many a/b must be on the same device")
    return _torch.vdot(left.flatten(), right.flatten())


def _allreduce_flat(values: Any, comm: Any = None) -> Any:
    """One blocking Allreduce for an already-flattened local tensor.

    This is the single collective primitive of the whole module: callers pack
    every scalar they own into a 1-D buffer, so N independent reductions cost
    one collective instead of N.  Complex buffers go through mpi4py/numpy
    natively (``numpy.complex128`` is a valid MPI datatype pairing), which is
    why no real/imag split is needed here.
    """
    device = values.device
    dtype = values.dtype
    sendbuf = values.detach().cpu().contiguous().numpy()
    recvbuf = np.empty_like(sendbuf)
    _communicator(comm).Allreduce(sendbuf=sendbuf, recvbuf=recvbuf, op=MPI.SUM)
    return _torch.as_tensor(recvbuf, dtype=dtype, device=device)


def _allreduce_scalars(
        local_values: Sequence[Any], comm: Any = None) -> Tuple[Any, ...]:
    if not local_values:
        return ()
    device = local_values[0].device
    dtype = local_values[0].dtype
    if any(value.device != device or value.dtype != dtype
           for value in local_values[1:]):
        raise ValueError("batched reduction scalars must share device/dtype")
    result = _allreduce_flat(_torch.stack(list(local_values)), comm=comm)
    return tuple(result[index] for index in range(len(local_values)))


def vdot(a: Any, b: Any, *, comm: Any = None) -> Any:
    """
    Multi-process dot product using mpi4py with buffer mode.
    Args:
        a, b: local tensors on GPU (per process)
    Returns:
        global dot product as a complex scalar (torch.Tensor)
    """
    assert a.device == b.device, "a and b must be on the same device"
    # OPT 2026-07-28 R2: removed redundant Barrier() — Allreduce is already blocking.
    # Each BiCGStab iteration calls vdot ~5 times; removing these saves ~10
    # unnecessary global synchronizations per iteration.
    return _allreduce_scalars([_local_vdot_pair((a, b))], comm=comm)[0]


def vdot_many(pairs: Sequence[Tuple[Any, Any]], *,
              comm: Any = None) -> Tuple[Any, ...]:
    """Evaluate independent global inner products with one collective.

    ``PYQCU_TORCH_BATCH_REDUCTIONS=0`` restores the scalar-by-scalar path for
    A/B measurements.  Callers remain responsible for using only products that
    are mathematically independent at that point in the recurrence.
    """
    items = tuple(pairs)
    if not items:
        return ()
    if os.environ.get(_BATCH_REDUCTIONS_ENV, "1").strip() == "0":
        return tuple(vdot(left, right, comm=comm) for left, right in items)
    communicator = _communicator(comm)
    return _allreduce_scalars(
        [_local_vdot_pair(pair) for pair in items], comm=communicator)


def norm(a: Any) -> float:
    """
    Multi-process norm with buffer mode.
    Args:
        a: local tensor
    Returns:
        global norm
    """
    return float(_torch.torch.sqrt(vdot(a=a, b=a).real).item())


def norm_many(values: Sequence[Any]) -> Tuple[float, ...]:
    """Evaluate independent global norms with at most one collective."""
    items = tuple(values)
    if not items:
        return ()
    squared = vdot_many(tuple((value, value) for value in items))
    return tuple(
        float(_torch.torch.sqrt(value.real).item()) for value in squared)


# ---------------------------------------------------------------------------
# Block (Gram) inner products — the first step towards a true block Krylov.
#
# Why block inner products are needed: a diagonal inner product
# (``vdot_many`` / ``_vdot_batch``) only ever couples vector i with vector i,
# so a batched solve degenerates into B independent single-source Krylov runs
# that happen to share one matvec launch.  Nothing in the recurrence can see
# the other right-hand sides, so B sums over B vectors and the iteration count
# is exactly the single-source count.  A block Krylov space is built once for
# the whole block, which requires the full B x B Gram matrix G[i, j] =
# <a_i, b_j>: G supplies (a) the block Rayleigh quotients / block coefficients
# that mix all B directions in one step, and (b) the Gram matrix that block
# orthogonalization (block CG / block BiCGStab / block GMRES) factors to keep
# the block basis orthonormal.  Without G there is no shared subspace.
#
# The cost model is the reason this lives here rather than in the caller: B^2
# scalars reduced one at a time would be B^2 blocking collectives, i.e. the
# latency of a batched solve would grow quadratically in the block size and
# eat all the bandwidth/launch-amortization gains.  ``block_vdot`` packs the
# whole local Gram into one contiguous buffer and issues exactly ONE Allreduce,
# so the collective count is O(1) in B.
# ---------------------------------------------------------------------------
def _as_block_matrix(value: Any, name: str) -> Any:
    """Validate a ``[B, ...]`` block operand and flatten it to ``[B, n]``."""
    if value.ndim < 1:
        raise ValueError(f"{name} requires a leading batch dimension [B, ...]")
    batch = int(value.shape[0])
    # ``reshape(0, -1)`` is ambiguous for an empty block, so compute the
    # inner size explicitly.
    inner = 1
    for extent in value.shape[1:]:
        inner *= int(extent)
    return value.reshape(batch, inner)


def block_vdot(a: Any, b: Any = None, *, comm: Any = None) -> Any:
    """Block inner product (full Gram matrix) with one MPI reduction.

    ``a``/``b`` have shape ``[B, ...]`` (leading axis is the batch dimension,
    remaining dimensions arbitrary and flattened), returning the ``[Ba, Bb]``
    Gram matrix::

        G[i, j] = <a_i, b_j> = sum_k conj(a_i[k]) * b_j[k]

    When ``b`` is omitted, ``b = a``, giving the Hermitian Gram ``G = A A^H``
    (diagonal entries are per-vector squared norms). When ``comm`` is omitted
    it falls back per ``_communicator`` rules.

    Difference from ``vdot_many``: ``vdot_many`` computes only the
    **diagonal** (returns ``[B]``, entry i is ``<a_i, b_i>``, unable to couple
    different RHS); ``block_vdot`` returns the **full** ``[B, B]`` Gram on
    which block coefficients and block orthogonalization are built. The two
    agree diagonally when ``a=b`` (see ``block_norm_many``).

    Reduction count: regardless of B there is **only one** Allreduce (B^2
    scalars packed into one contiguous buffer); the scalar-by-scalar fallback
    ``PYQCU_TORCH_BATCH_REDUCTIONS=0`` is deliberately not offered, because
    B^2 collective communications are exactly the overhead being eliminated.
    """
    if b is None:
        b = a
    if a.device != b.device:
        raise ValueError("block_vdot a/b must be on the same device")
    a_flat = _as_block_matrix(a, "a")
    b_flat = _as_block_matrix(b, "b")
    if a_flat.shape[1] != b_flat.shape[1]:
        raise ValueError(
            "block_vdot a/b trailing dimensions must match: "
            f"{tuple(a.shape)} vs {tuple(b.shape)}")
    if a_flat.shape[0] == 0 or b_flat.shape[0] == 0:
        return _torch.zeros(
            a_flat.shape[0], b_flat.shape[0], dtype=a_flat.dtype,
            device=a.device)
    # G = conj(A) B^T via one GEMM; matmul keeps the NPU complex split path.
    local = _torch.matmul(a_flat.conj(), b_flat.transpose(0, 1))
    reduced = _allreduce_flat(local.reshape(-1), comm=comm)
    return reduced.reshape(a_flat.shape[0], b_flat.shape[0])


def batch_vdot(a: Any, b: Any, *, comm: Any = None) -> Any:
    """Per-RHS inner products for a batched ``[B, ...]`` field.

    Returns a ``[B]`` complex tensor with ``out[i] = <a[i], b[i]>`` using one
    global Allreduce for all right-hand sides.  Unlike ``block_vdot`` this is
    the diagonal (independent-RHS) reduction used by batched Krylov recurrences
    and batched multigrid smoothers.
    """
    if a.device != b.device:
        raise ValueError("batch_vdot a/b must be on the same device")
    if a.ndim < 1 or b.ndim < 1:
        raise ValueError("batch_vdot inputs require a leading batch dimension [B, ...]")
    batch = int(a.shape[0])
    if int(b.shape[0]) != batch:
        raise ValueError(
            f"batch_vdot batch dimensions differ: {tuple(a.shape)} vs {tuple(b.shape)}")
    a_flat = a.reshape(batch, -1)
    b_flat = b.reshape(batch, -1)
    if int(a_flat.shape[1]) != int(b_flat.shape[1]):
        raise ValueError(
            "batch_vdot trailing dimensions must match: "
            f"{tuple(a.shape)} vs {tuple(b.shape)}")
    local = _torch.torch.sum(a_flat.conj() * b_flat, dim=1)
    return _allreduce_flat(local, comm=comm)


def batch_norm2(a: Any, *, comm: Any = None) -> Any:
    """Per-RHS squared 2-norms ``||a[i]||^2`` as float64 with one Allreduce."""
    if a.ndim < 1:
        raise ValueError("batch_norm2 input requires a leading batch dimension [B, ...]")
    batch = int(a.shape[0])
    a_flat = a.reshape(batch, -1)
    local = _torch.torch.sum((a_flat.conj() * a_flat).real, dim=1).to(
        _torch.torch.float64)
    return _allreduce_flat(local, comm=comm)


def block_norm_many(a: Any, *, comm: Any = None) -> Tuple[float, ...]:
    """Global 2-norm of each component, taken from the diagonal of
    ``block_vdot(a, a)``.

    Returns a float tuple of length ``B``; numerically equivalent to
    ``norm_many``, but reuses ``block_vdot``'s Gram computation so block
    Krylov obtains both ``||a_i||`` and block-coupling coefficients in the same
    collective communication.
    """
    gram = block_vdot(a, a, comm=comm)
    diagonal = _torch.torch.diagonal(gram)
    squared = diagonal.real.clamp(min=0.0)
    return tuple(
        float(_torch.sqrt(value).item()) for value in squared.reshape(-1))


__all__ = [
    "batch_norm2",
    "batch_vdot",
    "block_norm_many",
    "block_vdot",
    "norm",
    "norm_many",
    "vdot",
    "vdot_many",
]
