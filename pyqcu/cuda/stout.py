"""Stout smearing of a gauge field on the CUDA/DCU backend.

`stout_smear` mirrors :func:`pyqcu.torch.smear.stout_smear` and
:func:`pyqcu.kupl.qcu.stout_smear` so the three backends are interchangeable:

    U : complex64/complex128 ``[3, 3, 4, x, y, z, t]`` torch tensor on ``cuda``
    returns the same shape/dtype

``staple_convention="quda"`` (default) uses ``U_nu(x+mu)^dagger`` as the
forward factor and is gauge covariant; ``"legacy"`` uses the elementwise
conjugate, which is not.  ``dir_ignore`` 0..3 excludes that direction from the
staple sum and copies its links through unchanged (3D mode); any other value is
4D.

Multi-rank (``support_parallel=True``) uses the native rank halos: every rank
hands its own slab to ``applyStoutSmearQcu`` with the real process grid, the
C++ side refreshes the ``u_1dim``/``u_2dim`` gauge face/corner buffers and the
kernel reads out-of-rank links from them.  ``PYQCU_CUDA_STOUT_GHOST_PATCH=1``
selects the older padded-patch reference path (per-axis face exchanges plus a
serial kernel on a ghost-bordered patch) for A/B comparison.  Without
``support_parallel`` a process grid larger than ``1x1x1x1`` keeps the
historical ``RuntimeError``.
"""

import os

import numpy as np
import torch

from . import define, qcu

__all__ = ["stout_smear"]


def _qcu_gauge_from_torch(gauge: torch.Tensor) -> torch.Tensor:
    """``[3,3,4,x,y,z,t]`` -> parity-compressed ``[2,3,3,4,x,y,z,t/2]``.

    Identical mapping to :func:`pyqcu.kupl.qcu._kupl_gauge_from_qcu`; the
    compression is a property of the backend ABI, not of a particular kernel.
    """
    if tuple(gauge.shape[:3]) != (3, 3, 4) or gauge.dim() != 7:
        raise ValueError("CUDA stout gauge must be [3,3,4,x,y,z,t]")
    x, y, z, t = (int(value) for value in gauge.shape[3:])
    if t % 2:
        raise ValueError("CUDA stout requires an even time extent")
    xs, ys, zs, t2s = torch.meshgrid(
        torch.arange(x, device=gauge.device),
        torch.arange(y, device=gauge.device),
        torch.arange(z, device=gauge.device),
        torch.arange(t // 2, device=gauge.device),
        indexing="ij")
    output = torch.empty((2, 3, 3, 4, x, y, z, t // 2),
                         dtype=gauge.dtype, device=gauge.device)
    for parity in range(2):
        times = 2 * t2s + (((xs + ys + zs) & 1) ^ parity)
        output[parity] = gauge[:, :, :, xs, ys, zs, times]
    return output.contiguous()


def _torch_gauge_from_qcu(gauge: torch.Tensor) -> torch.Tensor:
    """Parity-compressed ``[2,3,3,4,x,y,z,t/2]`` -> ``[3,3,4,x,y,z,t]``."""
    if tuple(gauge.shape[:4]) != (2, 3, 3, 4):
        raise ValueError("CUDA stout gauge must be [2,3,3,4,x,y,z,t/2]")
    _, _, _, _, x, y, z, ht = (int(value) for value in gauge.shape)
    xs, ys, zs, t2s = torch.meshgrid(
        torch.arange(x, device=gauge.device),
        torch.arange(y, device=gauge.device),
        torch.arange(z, device=gauge.device),
        torch.arange(ht, device=gauge.device),
        indexing="ij")
    output = torch.empty((3, 3, 4, x, y, z, 2 * ht),
                         dtype=gauge.dtype, device=gauge.device)
    for parity in range(2):
        times = 2 * t2s + (((xs + ys + zs) & 1) ^ parity)
        output[:, :, :, xs, ys, zs, times] = gauge[parity]
    return output.contiguous()


def _stout_params(lattice, data_type: int, grid, rank: int, size: int):
    """Flat ``params``/``argv`` triple for a stout transaction.

    Stout reads only the geometry slots ``[0:4]`` (lattice), ``[5:9]`` (process
    grid), ``[10:11]`` (rank/size) and ``[14]`` (data type).
    ``_SET_PLAN_ = _SET_PLAN_N_1_`` selects the gauge-only plan: `LatticeSet`
    halves ``_LAT_T_`` (the parity-compressed time extent) and allocates no
    dslash/solver scratch.
    """
    params = np.zeros(58, dtype=np.int32)
    params[0:4] = lattice
    params[4] = int(np.prod(lattice))
    params[5:9] = grid
    params[9] = 0             # _PARITY_
    params[10] = int(rank)
    params[11] = int(size)
    params[13] = 0            # _MAX_ITER_
    params[14] = int(data_type)
    params[15] = 0            # _SET_INDEX_
    params[16] = define._SET_PLAN_N_1_   # gauge-only plan
    params[51] = 0            # _VERBOSE_
    real_dtype = np.float32 if data_type == define._LAT_C64_ else np.float64
    argv = np.zeros(8, dtype=real_dtype)
    # ``applyInitQcu`` validates the shared control block even for the
    # gauge-only plan: atol must be finite and positive.  Stout itself reads
    # neither mass nor atol, but leaving them zero makes init fail closed.
    argv[0] = 0.1            # _MASS_ (unused by stout)
    argv[1] = 1e-6           # _ATOL_ (validation only)
    argv[7] = 1.0            # _CSW_ (stout does not read it)
    return params, argv, np.zeros(define._SET_PTRS_SIZE_, dtype=np.int64)


def stout_smear(U: torch.Tensor, nstep: int = 1, rho: float = 0.12,
                support_parallel: bool = False, dir_ignore: int = 4,
                staple_convention: str = "quda") -> torch.Tensor:
    """Stout-smear a PyQCU gauge field on the CUDA/DCU backend.

    Signature and semantics are identical to
    :func:`pyqcu.torch.smear.stout_smear`.  With ``support_parallel=True`` and a
    process grid larger than ``1x1x1x1`` each rank hands its own slab to the
    native kernel and the C++ side exchanges the gauge face/corner halos;
    ``PYQCU_CUDA_STOUT_GHOST_PATCH=1`` selects the padded-patch reference path
    for A/B.  Without it, a distributed grid keeps the historical
    ``RuntimeError``.
    """
    if not isinstance(U, torch.Tensor):
        raise TypeError("CUDA stout_smear expects a torch.Tensor gauge field")
    if U.device.type != "cuda":
        raise ValueError("CUDA stout_smear requires a CUDA/DCU tensor")
    if U.dtype not in (torch.complex64, torch.complex128):
        raise TypeError("CUDA stout_smear requires complex64/complex128")
    if staple_convention not in ("quda", "legacy"):
        raise ValueError(
            "staple_convention must be 'quda' or 'legacy', got "
            f"{staple_convention!r}")
    nstep = int(nstep)
    if nstep < 0:
        raise ValueError("CUDA stout_smear requires nstep >= 0")
    rho = float(rho)
    dir_ignore = int(dir_ignore)
    if tuple(U.shape[:3]) != (3, 3, 4) or U.dim() != 7:
        raise ValueError("CUDA stout_smear gauge must be [3,3,4,x,y,z,t]")
    if nstep == 0:
        return U.clone()

    lattice = tuple(int(value) for value in U.shape[3:])
    if lattice[3] % 2:
        raise ValueError("CUDA stout_smear requires an even time extent")
    contiguous = U if U.is_contiguous() else U.contiguous()

    try:
        from pyqcu.tools import give_grid_size
    except ImportError as exc:  # pragma: no cover - repository guarantee
        raise RuntimeError("pyqcu.tools.give_grid_size is unavailable") from exc
    grid = [int(value) for value in give_grid_size()]
    if grid != [1, 1, 1, 1]:
        if not support_parallel:
            raise RuntimeError(
                "CUDA stout smearing on more than one rank requires "
                "support_parallel=True; the multi-rank path exchanges ghost "
                "faces with the rank neighbours (process grid "
                f"{grid})")
        if os.environ.get("PYQCU_CUDA_STOUT_GHOST_PATCH", "0").lower() in (
                "1", "on", "true", "yes"):
            # A/B reference path: padded local patch + serial kernel.
            return _smear_multi_rank(
                contiguous, nstep=nstep, rho=rho, dir_ignore=dir_ignore,
                staple_convention=staple_convention, grid=grid)
        return _smear_native_multi(
            contiguous, nstep=nstep, rho=rho, dir_ignore=dir_ignore,
            staple_convention=staple_convention, grid=grid)
    return _smear_serial(contiguous, nstep=nstep, rho=rho,
                         dir_ignore=dir_ignore,
                         staple_convention=staple_convention)


def _smear_serial(U: torch.Tensor, *, nstep: int, rho: float,
                  dir_ignore: int, staple_convention: str) -> torch.Tensor:
    """One serial ``applyStoutSmearQcu`` transaction on a whole lattice."""
    lattice = tuple(int(value) for value in U.shape[3:])
    compressed = _qcu_gauge_from_torch(U)
    output = torch.empty_like(compressed)
    data_type = define._LAT_C64_ if U.dtype == torch.complex64 \
        else define._LAT_C128_
    params, argv, set_ptrs = _stout_params(
        lattice, data_type, [1, 1, 1, 1], 0, 1)
    params_tensor = torch.from_numpy(params)
    argv_tensor = torch.from_numpy(argv)
    set_ptrs_tensor = torch.from_numpy(set_ptrs)
    qcu.applyInitQcu(set_ptrs_tensor, params_tensor, argv_tensor)
    try:
        qcu.applyStoutSmearQcu(output, compressed, set_ptrs_tensor,
                               params_tensor, nstep, rho, dir_ignore,
                               staple_convention)
    finally:
        qcu.applyEndQcu(set_ptrs_tensor, params_tensor)
    return _torch_gauge_from_qcu(output)


def _smear_native_multi(U: torch.Tensor, *, nstep: int, rho: float,
                        dir_ignore: int, staple_convention: str,
                        grid: list[int]) -> torch.Tensor:
    """Distributed stout where the native kernel reads the rank halos.

    Each rank passes **its own** gauge slab to ``applyStoutSmearQcu`` with the
    real process grid in ``params``.  ``LatticeSet`` (gauge-only plan -1,
    decomposed grid) allocates the same ``u_1dim``/``u_2dim`` face and corner
    buffers the clover dslash uses, ``apply_stout_smear`` refreshes them from
    the current step's gauge with ``LatticeCloverDslash::_make_mpi(...,
    false)`` and the kernel reads out-of-rank links from them.  No padded
    patch and no global gauge are built.

    The decomposition follows ``np.unravel_index(rank, grid, order="C")`` —
    the same C-order (t-fastest) map as ``LatticeSet``'s ``grid_index_1dim``
    and ``pyqcu.tools.give_grid_index``.
    """
    from mpi4py import MPI

    grid_tuple = tuple(int(value) for value in grid)
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    expected = 1
    for value in grid_tuple:
        expected *= value
    if size != expected:
        raise RuntimeError(
            f"process grid {list(grid_tuple)} needs {expected} ranks, but "
            f"MPI_COMM_WORLD has {size}")
    local_shape = tuple(int(value) for value in U.shape[3:])
    coordinate = tuple(int(value) for value in np.unravel_index(
        rank, grid_tuple, order="C"))
    starts = tuple(coordinate[axis] * local_shape[axis] for axis in range(4))
    if any(start % 2 for start in starts) or any(
            extent % 2 for extent in local_shape):
        raise RuntimeError(
            "CUDA stout native multi-rank requires even local extents and "
            f"even rank origins; got shape {local_shape}, starts {starts}")

    compressed = _qcu_gauge_from_torch(U)
    output = torch.empty_like(compressed)
    data_type = (define._LAT_C64_ if U.dtype == torch.complex64
                 else define._LAT_C128_)
    params, argv, set_ptrs = _stout_params(
        local_shape, data_type, list(grid_tuple), rank, size)
    params_tensor = torch.from_numpy(params)
    argv_tensor = torch.from_numpy(argv)
    set_ptrs_tensor = torch.from_numpy(set_ptrs)
    # The C++ side derives rank/size from MPI_COMM_WORLD in LatticeSet::init;
    # the params copies are written for symmetry and never win over that.
    qcu.applyInitQcu(set_ptrs_tensor, params_tensor, argv_tensor)
    try:
        qcu.applyStoutSmearQcu(output, compressed, set_ptrs_tensor,
                               params_tensor, nstep, rho, dir_ignore,
                               staple_convention)
    finally:
        qcu.applyEndQcu(set_ptrs_tensor, params_tensor)
    return _torch_gauge_from_qcu(output)


def _smear_multi_rank(U: torch.Tensor, *, nstep: int, rho: float,
                      dir_ignore: int, staple_convention: str,
                      grid: list[int]) -> torch.Tensor:
    """Distributed stout via a periodic ghost-bordered local patch.

    The native kernel wraps inside one lattice, so this path builds a patch
    extending ``max(2, nstep)`` sites (rounded up to an even width) beyond
    the rank-local slab on every axis, runs the serial kernel on the patch
    and keeps the inner slab.  Every kept site is at least one full staple
    away from the patch boundary, and the even border preserves the global
    checkerboard parity of the parity-compressed native layout.

    The border is ``max(2, nstep)`` rounded up to an even width (production
    ``nstep`` is 1 or 2).  Axes are expanded one at a time with face
    exchanges, so later exchanges carry the earlier halos along and the edge
    and corner blocks are filled without diagonal messages: a kept site at a
    corner needs the full ``nstep``-site neighbourhood in every axis.

    This replaces the earlier ``allgather``-based patch, which replicated the
    entire global gauge on every rank (L48: ~6.1 GB per rank) with O(surface)
    traffic and a ``(local + 4)^4`` buffer.
    """
    import numpy as np

    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    if int(comm.Get_size()) != int(define.size) or rank != int(define.rank):
        raise RuntimeError(
            "CUDA stout multi-rank path sees a different MPI rank/size than "
            f"pyqcu.cuda.define ({rank}/{comm.Get_size()} vs "
            f"{define.rank}/{define.size})")
    local = np.ascontiguousarray(U.detach().cpu().numpy())
    local_shape = tuple(int(value) for value in local.shape[3:])
    if any(value < 2 for value in local_shape):
        raise RuntimeError(
            "CUDA stout multi-rank patch requires every local extent >= 2; "
            f"got {local_shape}")
    grid_tuple = tuple(int(value) for value in grid)
    coordinate = [int(value)
                  for value in np.unravel_index(rank, grid_tuple, order="C")]
    origin = tuple(coordinate[axis] * local_shape[axis] for axis in range(4))
    if any(int(value) % 2 for value in origin):
        raise RuntimeError(
            "CUDA stout multi-rank patch requires even rank-local origins; "
            f"got {origin} for local shape {local_shape}")

    halo = 2 * ((max(2, nstep) + 1) // 2)
    if halo > min(local_shape):
        raise RuntimeError(
            "CUDA stout multi-rank patch needs a border of "
            f"{halo} sites, larger than the smallest local extent "
            f"{min(local_shape)}; use a coarser process grid or fewer steps")

    def planes(array: "np.ndarray", axis: int, side: int) -> "np.ndarray":
        extent = array.shape[3 + axis]
        index = [slice(None)] * array.ndim
        index[3 + axis] = (
            slice(0, halo) if side == 0 else slice(extent - halo, extent))
        return np.ascontiguousarray(array[tuple(index)])

    def neighbor(axis: int, delta: int) -> int:
        target = list(coordinate)
        target[axis] = (target[axis] + delta) % grid_tuple[axis]
        return int(np.ravel_multi_index(target, grid_tuple, order="C"))

    # Expand one axis at a time.  After axis ``a`` is expanded, the next
    # exchange sends faces of the *expanded* buffer, so a neighbour's plane
    # already contains its own halos in the earlier axes.  That is what fills
    # edge and corner blocks without a second, diagonal exchange: nested
    # smearing reaches one site per axis per step, and kept sites near two
    # boundaries read exactly those corners.
    buffer = local
    for axis in range(4):
        if grid_tuple[axis] == 1:
            # This rank owns the whole axis: the global periodic wrap is
            # local.
            buffer = np.concatenate(
                (planes(buffer, axis, 1), buffer, planes(buffer, axis, 0)),
                axis=3 + axis)
            continue
        previous = neighbor(axis, -1)
        following = neighbor(axis, +1)
        # Each plane is sent and received by matching roles: my low planes go
        # to my previous rank and become its high halo, while my high halo is
        # my following rank's low planes.  Pairing send with the opposite
        # neighbour in the same Sendrecv keeps the ring deadlock-free.
        low_tag = 10 + 2 * axis
        high_tag = low_tag + 1
        low = planes(buffer, axis, 0)
        high = planes(buffer, axis, 1)
        from_following = np.empty_like(low)
        comm.Sendrecv(low, dest=previous,
                      sendtag=low_tag, recvbuf=from_following,
                      source=following, recvtag=low_tag)
        from_previous = np.empty_like(high)
        comm.Sendrecv(high, dest=following,
                      sendtag=high_tag, recvbuf=from_previous,
                      source=previous, recvtag=high_tag)
        buffer = np.concatenate(
            (from_previous, buffer, from_following), axis=3 + axis)

    patch = buffer
    patch_tensor = torch.from_numpy(patch).to(U.device)
    patched = _smear_serial(patch_tensor, nstep=nstep, rho=rho,
                            dir_ignore=dir_ignore,
                            staple_convention=staple_convention)
    inner_result = patched[..., halo:halo + local_shape[0],
                           halo:halo + local_shape[1],
                           halo:halo + local_shape[2],
                           halo:halo + local_shape[3]]
    return inner_result.contiguous()
