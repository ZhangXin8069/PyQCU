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

Multi-rank uses a correctness-first ghost-bordered patch: with
``support_parallel=True`` the wrapper rebuilds the global gauge with one
``allgather``, cuts a periodic patch extending two sites beyond the rank-local
slab, runs the serial native kernel on it and keeps the inner slab.  This
replicates the global gauge on every rank; a native halo path is still the
production target.  Without ``support_parallel`` a process grid larger than
``1x1x1x1`` keeps the historical ``RuntimeError``.
"""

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
    process grid larger than ``1x1x1x1`` the call takes the ghost-bordered
    patch path (global gauge replicated per rank); without it, a distributed
    grid keeps the historical ``RuntimeError``.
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
                "support_parallel=True; the multi-rank path replicates the "
                f"global gauge on every rank (process grid {grid})")
        return _smear_multi_rank(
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


def _smear_multi_rank(U: torch.Tensor, *, nstep: int, rho: float,
                      dir_ignore: int, staple_convention: str,
                      grid: list[int]) -> torch.Tensor:
    """Distributed stout via a periodic ghost-bordered local patch.

    The current native kernel wraps inside one lattice, so this path rebuilds
    the global gauge with one ``allgather``, cuts a periodic patch that extends
    **two** sites beyond the rank-local slab on every axis, runs the serial
    kernel on that patch, and keeps the inner local slab.  The two-site border
    keeps every kept site at least one full staple away from the patch
    boundary; the even border also preserves the global checkerboard parity of
    the parity-compressed native layout.

    This is a correctness-first implementation: it replicates the global gauge
    on every rank.  A later native halo path should replace it for production
    volumes; the API and the exact serial kernel stay the same.
    """
    import numpy as np

    from mpi4py import MPI
    from pyqcu import tools

    comm = MPI.COMM_WORLD
    if int(comm.Get_size()) != int(define.size):
        raise RuntimeError(
            "CUDA stout multi-rank path sees a different MPI size than "
            f"pyqcu.cuda.define ({comm.Get_size()} vs {define.size})")
    local = np.ascontiguousarray(U.detach().cpu().numpy())
    parts = comm.allgather(local)
    local_shape = tuple(int(value) for value in local.shape[3:])
    global_shape = tuple(local_shape[axis] * int(grid[axis])
                         for axis in range(4))
    full = np.zeros((3, 3, 4, *global_shape), dtype=local.dtype)
    origin = None
    for rank, part in enumerate(parts):
        coordinate = tools.give_grid_index(rank)
        starts = tuple(int(coordinate[axis]) * local_shape[axis]
                       for axis in range(4))
        if rank == int(define.rank):
            origin = starts
        full[..., starts[0]:starts[0] + local_shape[0],
             starts[1]:starts[1] + local_shape[1],
             starts[2]:starts[2] + local_shape[2],
             starts[3]:starts[3] + local_shape[3]] = part
    assert origin is not None
    if any(int(value) % 2 for value in origin):
        raise RuntimeError(
            "CUDA stout multi-rank patch requires even rank-local origins; "
            f"got {origin} for local shape {local_shape}")
    halo = 2
    patch = full
    for axis in range(4):
        first = int(origin[axis]) - halo
        indices = np.arange(first, first + local_shape[axis] + 2 * halo)
        indices %= int(global_shape[axis])
        patch = np.take(patch, indices, axis=3 + axis)
    patch_tensor = torch.from_numpy(np.ascontiguousarray(patch)).to(U.device)
    patched = _smear_serial(patch_tensor, nstep=nstep, rho=rho,
                            dir_ignore=dir_ignore,
                            staple_convention=staple_convention)
    inner = patched[..., halo:halo + local_shape[0],
                    halo:halo + local_shape[1],
                    halo:halo + local_shape[2],
                    halo:halo + local_shape[3]]
    return inner.contiguous()
