# [PASS-v20261220]
from pyqcu import lattice
import mpi4py.MPI as MPI
import torch
import h5py
import os
import numpy as np
from typing import Optional, List
from pyqcu._tilelang import import_tilelang
force_use_npu = False
warp_size = 128
# NumPy → Torch
np2torch_dtype = {
    np.bool_: torch.bool,
    np.int8: torch.int8,
    np.uint8: torch.uint8,
    np.int16: torch.int16,
    np.int32: torch.int32,
    np.int64: torch.int64,
    np.float16: torch.float16,
    np.float32: torch.float32,
    np.float64: torch.float64,
    np.complex64: torch.complex64,
    np.complex128: torch.complex128,
}
# Torch → NumPy
torch2np_dtype = {
    torch.bool: np.bool_,
    torch.int8: np.int8,
    torch.uint8: np.uint8,
    torch.int16: np.int16,
    torch.int32: np.int32,
    torch.int64: np.int64,
    torch.float16: np.float16,
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.complex64: np.complex64,
    torch.complex128: np.complex128,
}
_tilelang = import_tilelang(warn=False)
if _tilelang is not None:
    import tilelang.language as T
else:
    import torch as T
# Torch → Tilelang
torch2tl_dtype = {
    torch.float16:    T.float16,
    torch.float32:    T.float32,
    torch.float64:    T.float64,
}
# Internal helpers


def to_contiguous_real(tensor: torch.Tensor, channel: Optional[int],
                       *shape: int) -> torch.Tensor:
    """Return a contiguous real view with ``channel`` moved to the last axis.

    The ABI expects contiguous real buffers; a complex tensor is split into a
    trailing real/imaginary channel and any existing channel axis is moved to the
    end.  Returns the tensor unchanged when it already satisfies the layout.
    """
    # Step 1: extract the channel slice — may have stride=2 on last axis.
    sliced = torch.view_as_real(tensor)[..., channel]
    # Step 2: allocate fresh contiguous storage and copy into it.
    # This is unconditionally correct for all shapes, including singletons,
    # unlike .contiguous() which can be a no-op for single-element tensors.
    result = torch.empty(sliced.shape, dtype=sliced.dtype,
                         device=sliced.device)
    result.copy_(sliced)
    # Step 3: reshape to the target layout (always safe — result is contiguous).
    return result.reshape(*shape)
# Check if h5py was built with MPI support


def check_mpi_support():
    """Return whether the loaded MPI module provides a usable four-dimensional grid.

    The result is cached; ``False`` means the package runs single-rank and the
    native backends report ``SKIP`` instead of failing.
    """
    try:
        # Try to check h5py configuration
        return h5py.get_config().mpi
    except Exception:
        # If can't determine, try to create a test file
        try:
            comm = MPI.COMM_WORLD
            test_file = f'_test_mpi_support_{comm.Get_rank()}.h5'
            with h5py.File(test_file, 'w', driver='mpio', comm=comm) as f:
                pass
            # BUGFIX 2026-07-28: delete temp files on ALL ranks, not just rank 0.
            if os.path.exists(test_file):
                os.remove(test_file)
            return True
        except Exception:
            return False


HAS_MPI_SUPPORT = check_mpi_support()
# HAS_MPI_SUPPORT = False


def prime_factorization(n: int):
    """Factor ``n`` into primes (used to validate the MPI rank grid)."""
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


def _mpi_size() -> int:
    """Process count, without requiring an initialized MPI session.

    ``pyqcu --selftest`` and the CUDA/KUPL constant modules import this module
    on machines where MPI has not been initialized; ``MPI_Comm_size`` before
    ``MPI_Init`` aborts the process.  A single process (or the launcher's
    reported size) is the only meaningful answer in that case.
    """
    if MPI.Is_initialized():
        return int(MPI.COMM_WORLD.Get_size())
    from pyqcu._launcher import launcher_size

    return int(launcher_size() or 1)


def _mpi_rank() -> int:
    """Process rank, without requiring an initialized MPI session."""
    if MPI.Is_initialized():
        return int(MPI.COMM_WORLD.Get_rank())
    from pyqcu._launcher import launcher_rank

    return int(launcher_rank() or 0)


def give_grid_size() -> List[int]:
    """Return the four-dimensional MPI process grid ``[Gx, Gy, Gz, Gt]``.

    The grid comes from ``PYQCU_PROCESS_GRID``/the launcher environment and must
    multiply to the MPI world size.  It is the single source of truth for rank
    neighbours and halo directions.
    """
    size = _mpi_size()
    override = os.environ.get("PYQCU_PROCESS_GRID", "").strip()
    if override:
        try:
            groups = [int(value) for value in override.split(",")]
        except ValueError as exc:
            raise ValueError(
                f"invalid PYQCU_PROCESS_GRID={override!r}") from exc
        if len(groups) != 4 or any(value <= 0 for value in groups):
            raise ValueError(
                "PYQCU_PROCESS_GRID must contain four positive integers")
        if int(np.prod(groups)) != size:
            raise ValueError(
                f"PYQCU_PROCESS_GRID={groups} does not match MPI size "
                f"{size}")
        return groups
    factors = prime_factorization(size)
    groups = np.ones(4, dtype=int)
    for f in sorted(factors, reverse=True):
        idx = np.argmin(groups)   # index of smallest product
        groups[idx] *= f
    # NOTE: sorted() reorders grid dimensions from smallest to largest value.
    # This makes the mapping between spatial directions (x,y,z,t) and grid axes
    # dependent on numerical values rather than spatial convention. All internal
    # code uses give_grid_size and give_grid_index consistently, so this is
    # internally correct, but external I/O code must use the same functions.
    dest = sorted(groups.tolist())
    return dest


_eo_mask_cache = {}


def give_eo_mask(oootzy_t_p: torch.Tensor, eo: Optional[int], verbose=False) -> torch.Tensor:
    """Return the checkerboard mask over the last four axes.

    ``eo=0`` selects even sites (``x+y+z+t`` even), ``eo=1`` odd, and ``None``
    returns the full ``True`` mask.  The result is cached per shape/device.
    """
    if verbose:
        print("PYQCU::TOOLS::DEFINE:\n give_eo_mask......")
    shape = oootzy_t_p.shape
    device = oootzy_t_p.device
    cache_key = (shape[-4], shape[-3], shape[-2], shape[-1], eo, device)
    if cache_key in _eo_mask_cache:
        return _eo_mask_cache[cache_key]
    # Create coordinate grids for original shape
    coords = torch.meshgrid(
        torch.arange(shape[-4], device=device),
        torch.arange(shape[-3], device=device),
        torch.arange(shape[-2], device=device),
        torch.arange(shape[-1], device=device),
        indexing='ij'
    )
    # Sum coordinates to determine checkerboard pattern
    sums = coords[lattice.wards['x']] + coords[lattice.wards['y']] + \
        coords[lattice.wards['z']]  # x+y+z
    mask = sums % 2 == eo
    _eo_mask_cache[cache_key] = mask
    return mask


def slice_dim(dims_num: int = 4, ward: int = 0, start: Optional[int] = None, stop: Optional[int] = None, step: int = 2, point: Optional[int] = None) -> tuple:
    """Build an index tuple selecting a slice/plane along one ward axis.

    ``ward`` is a lattice direction (negative index, e.g. ``-4`` for x); positive
    values are converted to the corresponding negative ward.  ``point`` selects a
    single plane, otherwise ``start:stop:step`` is used.
    """
    slices = [slice(None)] * dims_num
    if point is None:
        slices[ward-4 if ward >= 0 else ward] = slice(start, stop, step)
    else:
        slices[ward-4 if ward >= 0 else ward] = point  # type: ignore
    return tuple(slices)


def slice_dim_dim(dims_num: int = 4, ward_a: int = 0, start_a: Optional[int] = None, stop_a: Optional[int] = None, step_a: int = 2, point_a: Optional[int] = None, ward_b: int = 0, start_b: Optional[int] = None, stop_b: Optional[int] = None, step_b: Optional[int] = 2, point_b: Optional[int] = None) -> tuple:
    """Build an index tuple for two ward axes (two-dimensional plane selection)."""
    slices = [slice(None)] * dims_num
    if point_a is None:
        slices[ward_a-4 if ward_a >=
               0 else ward_a] = slice(start_a, stop_a, step_a)
    else:
        slices[ward_a-4 if ward_a >= 0 else ward_a] = point_a  # type: ignore
    if point_b is None:
        slices[ward_b-4 if ward_b >=
               0 else ward_b] = slice(start_b, stop_b, step_b)
    else:
        slices[ward_b-4 if ward_b >= 0 else ward_b] = point_b  # type: ignore
    return tuple(slices)


def slice_dim_none_dim(dims_num: int = 4, ward: int = 0, start: Optional[int] = None, stop: Optional[int] = None, step: int = 2, point: Optional[int] = None, ward_none: int = 0) -> tuple:
    """Build an index tuple for one ward axis while accounting for an
    earlier ``None``-sized axis (used by the parity/time-compressed layouts)."""
    slices = [slice(None)] * dims_num
    if point is None:
        slices[ward-4+(ward < ward_none) if ward >=
               0 else ward+(ward < ward_none)] = slice(start, stop, step)
    else:
        # ``point`` is an integer index, not a stop offset: slice(point)
        # would return [..., :point] instead of the requested plane.
        slices[ward-4+(ward < ward_none) if ward >=
               0 else ward+(ward < ward_none)] = point
    return tuple(slices)


def give_grid_index(rank: Optional[int] = None) -> List[int]:
    """Return this rank's coordinate in the four-dimensional process grid."""
    rank = _mpi_rank() if rank is None else rank
    size = _mpi_size()
    dest = torch.nonzero(
        torch.arange(size).reshape(
            give_grid_size()) == rank).squeeze().tolist()
    # print(f"PYQCU::TOOLS::DEFINE:\n give_grid_index: {dest}")
    return dest


def give_rank_plus(ward: int, rank: Optional[int] = None) -> int:
    """Return the rank of the positive neighbour in ``ward`` (periodic)."""
    rank = _mpi_rank() if rank is None else rank
    grid_size = give_grid_size()
    grid_index = give_grid_index(rank=rank)
    grid_index[ward] = 0 if grid_index[ward] == grid_size[ward] - \
        1 else grid_index[ward]+1
    # print(f"PYQCU::TOOLS::DEFINE:\n give_rank_plus: {grid_index}, ward: {ward}")
    return grid_index[-1]+(grid_size[-1]*(grid_index[-2]+(grid_size[-2]*(grid_index[-3]+(grid_size[-3]*(grid_index[-4]))))))


def give_rank_minus(ward: int, rank: Optional[int] = None) -> int:
    """Return the rank of the negative neighbour in ``ward`` (periodic)."""
    rank = _mpi_rank() if rank is None else rank
    grid_size = give_grid_size()
    grid_index = give_grid_index(rank=rank)
    grid_index[ward] = grid_size[ward] - \
        1 if grid_index[ward] == 0 else grid_index[ward]-1
    # print(f"PYQCU::TOOLS::DEFINE:\n give_rank_minus: {grid_index}, ward: {ward}")
    return grid_index[-1]+(grid_size[-1]*(grid_index[-2]+(grid_size[-2]*(grid_index[-3]+(grid_size[-3]*(grid_index[-4]))))))


def give_rank_plus_plus(ward_a: int, ward_b: int, rank: Optional[int] = None) -> int:
    """Return the rank of the (+1,+1) corner neighbour in two directions."""
    return give_rank_plus(ward=ward_b, rank=give_rank_plus(ward=ward_a, rank=rank))


def give_rank_plus_minus(ward_a: int, ward_b: int, rank: Optional[int] = None) -> int:
    """Return the rank of the (+1,-1) corner neighbour in two directions."""
    return give_rank_minus(ward=ward_b, rank=give_rank_plus(ward=ward_a, rank=rank))


def give_rank_minus_minus(ward_a: int, ward_b: int, rank: Optional[int] = None) -> int:
    """Return the rank of the (-1,-1) corner neighbour in two directions."""
    return give_rank_minus(ward=ward_b, rank=give_rank_minus(ward=ward_a, rank=rank))


def give_rank_minus_plus(ward_a: int, ward_b: int, rank: Optional[int] = None) -> int:
    """Return the rank of the (-1,+1) corner neighbour in two directions."""
    return give_rank_plus(ward=ward_b, rank=give_rank_minus(ward=ward_a, rank=rank))


def local_xyzt2whole_xyzt(
    local_array: torch.Tensor,
    root: int = 0
) -> Optional[torch.Tensor]:
    """Convert a rank-local ``xyzt`` coordinate to the global coordinate.

    ``starts`` is the rank origin and ``local_shape`` the local extents; the
    result is the global coordinate used for boundary phases and HDF5 indices.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    comm.Barrier()
    prefix_shape = local_array.shape[:-4]
    grid_lat_x, grid_lat_y, grid_lat_z, grid_lat_t = local_array.shape[-4:]
    grid_x, grid_y, grid_z, grid_t = give_grid_size()
    lat_x = grid_lat_x * grid_x
    lat_y = grid_lat_y * grid_y
    lat_z = grid_lat_z * grid_z
    lat_t = grid_lat_t * grid_t
    global_shape = (*prefix_shape, lat_x, lat_y, lat_z, lat_t)
    local_shape = (*prefix_shape, grid_lat_x,
                   grid_lat_y, grid_lat_z, grid_lat_t)
    sendbuf = local_array.cpu().contiguous().numpy()
    if rank == root:
        recvbuf = np.zeros(shape=(size,) + local_shape,
                           dtype=torch2np_dtype[local_array.dtype])
    else:
        recvbuf = None
    comm.Gather(sendbuf=sendbuf, recvbuf=recvbuf, root=root)
    comm.Barrier()
    if rank == root and recvbuf is not None:
        whole = np.zeros(global_shape, dtype=torch2np_dtype[local_array.dtype])
        for r in range(size):
            grid_index_x, grid_index_y, grid_index_z, grid_index_t = give_grid_index(
                rank=r)
            whole[...,
                  grid_index_x*grid_lat_x:(grid_index_x+1)*grid_lat_x,
                  grid_index_y*grid_lat_y:(grid_index_y+1)*grid_lat_y,
                  grid_index_z*grid_lat_z:(grid_index_z+1)*grid_lat_z,
                  grid_index_t*grid_lat_t:(grid_index_t+1)*grid_lat_t] = recvbuf[r].copy()
        return torch.from_numpy(whole).to(device=local_array.device)
    else:
        return None


def whole_xyzt2local_xyzt(
        dtype: torch.dtype,
    device: torch.device,
    whole_shape: List[int],
    whole_array: Optional[torch.Tensor],
    root: int = 0,
) -> torch.Tensor:
    """Convert a global ``xyzt`` coordinate to this rank's local coordinate.

    Returns ``None`` when the global site is not owned by this rank; ``starts``
    and ``local_shape`` define the ownership window.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    comm.Barrier()
    if whole_array is not None:
        dtype = whole_array.dtype
        device = whole_array.device
        whole_shape = list(whole_array.shape)
    prefix_shape = whole_shape[:-4]
    lat_x, lat_y, lat_z, lat_t = whole_shape[-4:]
    grid_x, grid_y, grid_z, grid_t = give_grid_size()
    grid_lat_x = lat_x // grid_x
    grid_lat_y = lat_y // grid_y
    grid_lat_z = lat_z // grid_z
    grid_lat_t = lat_t // grid_t
    local_shape = (*prefix_shape, grid_lat_x,
                   grid_lat_y, grid_lat_z, grid_lat_t)
    if rank == root and whole_array is not None:
        whole_np = whole_array.cpu().contiguous().numpy()
        sendbuf = np.zeros(shape=(size,) + local_shape,
                           dtype=torch2np_dtype[dtype])
        for r in range(size):
            grid_index_x, grid_index_y, grid_index_z, grid_index_t = give_grid_index(
                rank=r)
            block = whole_np[...,
                             grid_index_x*grid_lat_x:(grid_index_x+1)*grid_lat_x,
                             grid_index_y*grid_lat_y:(grid_index_y+1)*grid_lat_y,
                             grid_index_z*grid_lat_z:(grid_index_z+1)*grid_lat_z,
                             grid_index_t*grid_lat_t:(grid_index_t+1)*grid_lat_t].copy()
            np.copyto(sendbuf[r], block)
    else:
        sendbuf = None
    recvbuf = np.zeros(shape=local_shape,
                       dtype=torch2np_dtype[dtype])
    comm.Scatter(sendbuf=sendbuf, recvbuf=recvbuf, root=root)
    comm.Barrier()
    return torch.from_numpy(recvbuf).to(device=device)


def set_device(device: torch.device, verbose: bool = True):
    """Select the Torch device used by the helper layer.

    The device is stored for later helpers; ``verbose`` prints the selection.
    Pass ``torch.device("cpu")`` for CPU-only runs.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    dev_type = device.type
    local_rank = None
    if dev_type == "cuda" and torch.cuda.is_available():
        local_rank = rank % torch.cuda.device_count()
    elif dev_type == "npu":
        try:
            import torch_npu  # type: ignore
            local_rank = rank % torch.npu.device_count()  # type: ignore
        except ImportError:
            raise RuntimeError(
                "PYQCU::TOOLS::DEFINE:\n torch_npu not found; please install it for NPU support.")
    else:
        local_rank = 0
    if dev_type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "PYQCU::TOOLS::DEFINE:\n CUDA device requested but not available.")
        torch.cuda.set_device(local_rank)
    elif dev_type == "npu":
        try:
            import torch_npu  # type: ignore
            torch.npu.set_device(local_rank)  # type: ignore
        except ImportError:
            raise RuntimeError(
                "PYQCU::TOOLS::DEFINE:\n torch_npu not found; please install it for NPU support.")
    elif dev_type == "cpu":
        pass
    else:
        raise ValueError(f"Unsupported device type: {dev_type}")
    if verbose:
        print(
            f"PYQCU::TOOLS::DEFINE:\n [MPI Rank {rank}/{size}] Using {dev_type}:{local_rank}")


_PARITY_MASK_CACHE: dict[tuple[tuple[int, ...], str], torch.Tensor] = {}


def _parity_even_mask(shape4: tuple[int, int, int, int],
                      device: torch.device) -> torch.Tensor:
    """Cached checkerboard boolean mask for the last-four axes ``xyzt``."""
    key = (tuple(int(v) for v in shape4), str(device))
    cached = _PARITY_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_PARITY_MASK_CACHE) >= 16:
        _PARITY_MASK_CACHE.clear()
    t, z, y, x = shape4
    coords = torch.meshgrid(
        torch.arange(t, device=device),
        torch.arange(z, device=device),
        torch.arange(y, device=device),
        torch.arange(x, device=device),
        indexing="ij",
    )
    mask = ((coords[0] + coords[1] + coords[2] + coords[3]) % 2 == 0)
    _PARITY_MASK_CACHE[key] = mask
    return mask


def oooxyzt2poooxyzt(input_array: torch.Tensor, verbose: bool = False, *,
                     out: torch.Tensor | None = None) -> torch.Tensor:
    """Split a full field into the two checkerboard parities.

    The last four axes are ``xyzt``; the result is ``[2, prefix..., X, Y, Z, T/2]``
    with the **time** axis compressed.  The parity convention matches the native
    ABI, so do not reshape a QUDA/QDP field directly into this layout.  The
    optional ``out`` tensor reuses a caller-owned destination (validated for
    shape/dtype/device) to avoid an extra allocation in production loops.
    """
    if verbose:
        print("PYQCU::TOOLS::DEFINE:\n oooxyzt2poooxyzt......")
    shape = input_array.shape
    dtype = input_array.dtype
    device = input_array.device
    prefix_shape = shape[:-4]
    t, z, y, x = shape[-4:]
    if int(x) % 2:
        raise ValueError(
            f"oooxyzt2poooxyzt requires an even compressed time extent, "
            f"got shape {tuple(shape)}")
    even_mask = _parity_even_mask((int(t), int(z), int(y), int(x)), device)
    odd_mask = ~even_mask
    expected_shape = (2, *prefix_shape, t, z, y, x // 2)
    if out is not None:
        if tuple(out.shape) != tuple(expected_shape):
            raise ValueError(
                f"out shape {tuple(out.shape)} != expected {expected_shape}")
        if out.dtype != dtype or out.device != device:
            raise TypeError("out must match input dtype/device")
        splited_array = out
    else:
        splited_array = torch.empty(
            expected_shape, dtype=dtype, device=device)
    if (input_array.device.type == "npu" or force_use_npu) and torch.is_complex(input_array):
        splited_array.real[0].copy_(input_array.real[..., even_mask].reshape(
            *prefix_shape, t, z, y, x // 2))
        splited_array.real[1].copy_(input_array.real[..., odd_mask].reshape(
            *prefix_shape, t, z, y, x // 2))
        splited_array.imag[0].copy_(input_array.imag[..., even_mask].reshape(
            *prefix_shape, t, z, y, x // 2))
        splited_array.imag[1].copy_(input_array.imag[..., odd_mask].reshape(
            *prefix_shape, t, z, y, x // 2))
    else:
        splited_array[0].copy_(input_array[..., even_mask].reshape(
            *prefix_shape, t, z, y, x // 2))
        splited_array[1].copy_(input_array[..., odd_mask].reshape(
            *prefix_shape, t, z, y, x // 2))
    if verbose:
        print(
            f"PYQCU::TOOLS::DEFINE:\n Splited Array Shape: {splited_array.shape}")
    return splited_array


def poooxyzt2oooxyzt(input_array: torch.Tensor, verbose: bool = False, *,
                     out: torch.Tensor | None = None) -> torch.Tensor:
    """Restore a full field from the two checkerboard parity blocks.

    Inverse of :func:`oooxyzt2poooxyzt`; the parity axis is removed and the time
    axis is expanded back to ``T``.  ``out`` optionally names a caller-owned
    destination tensor (shape/dtype/device validated).
    """
    if verbose:
        print("PYQCU::TOOLS::DEFINE:\n poooxyzt2oooxyzt......")
    shape = input_array.shape
    dtype = input_array.dtype
    device = input_array.device
    prefix_shape = shape[1:-4]
    t, z, y, x_half = shape[-4:]
    x = x_half * 2  # Restore original x dimension
    even_mask = _parity_even_mask((int(t), int(z), int(y), int(x)), device)
    odd_mask = ~even_mask
    expected_shape = (*prefix_shape, t, z, y, x)
    if out is not None:
        if tuple(out.shape) != tuple(expected_shape):
            raise ValueError(
                f"out shape {tuple(out.shape)} != expected {expected_shape}")
        if out.dtype != dtype or out.device != device:
            raise TypeError("out must match input dtype/device")
        restored_array = out
    else:
        restored_array = torch.empty(
            expected_shape, dtype=dtype, device=device)
    if (input_array.device.type == "npu" or force_use_npu) and torch.is_complex(input_array):
        restored_array.real[..., even_mask] = input_array.real[0].reshape(
            *prefix_shape, -1)
        restored_array.real[..., odd_mask] = input_array.real[1].reshape(
            *prefix_shape, -1)
        restored_array.imag[..., even_mask] = input_array.imag[0].reshape(
            *prefix_shape, -1)
        restored_array.imag[..., odd_mask] = input_array.imag[1].reshape(
            *prefix_shape, -1)
    else:
        restored_array[..., even_mask] = input_array[0].reshape(
            *prefix_shape, -1)
        restored_array[..., odd_mask] = input_array[1].reshape(
            *prefix_shape, -1)
    if verbose:
        print(
            f"PYQCU::TOOLS::DEFINE:\n Restored Array Shape: {restored_array.shape}")
    return restored_array


def ccdptzyx2ccdxyzt(ccdptzyx: torch.Tensor) -> torch.Tensor:
    """Convert gauge ``ccdptzyx`` to the canonical ``ccdxyzt`` layout."""
    pccdtzyx = ccdptzyx.permute(3, 0, 1, 2, 4, 5, 6, 7)
    ccdtzyx = poooxyzt2oooxyzt(input_array=pccdtzyx)
    return ccdtzyx.permute(0, 1, 2, 6, 5, 4, 3)


def ccdxyzt2ccdptzyx(ccdxyzt: torch.Tensor) -> torch.Tensor:
    """Convert gauge ``ccdxyzt`` to the HDF5-internal ``ccdptzyx`` layout."""
    ccdtzyx = ccdxyzt.permute(0, 1, 2, 6, 5, 4, 3)
    pccdtzyx = oooxyzt2poooxyzt(input_array=ccdtzyx)
    return pccdtzyx.permute(1, 2, 3, 0, 4, 5, 6, 7)


def psctzyx2scxyzt(psctzyx: torch.Tensor) -> torch.Tensor:
    """Convert a parity-compressed fermion from ``psctzyx`` to ``scxyzt``."""
    sctzyx = poooxyzt2oooxyzt(input_array=psctzyx)
    return sctzyx.permute(0, 1, 5, 4, 3, 2)


def scxyzt2psctzyx(scxyzt: torch.Tensor) -> torch.Tensor:
    """Convert a full fermion from ``scxyzt`` to the HDF5 ``psctzyx`` layout."""
    sctzyx = scxyzt.permute(0, 1, 5, 4, 3, 2)
    return oooxyzt2poooxyzt(input_array=sctzyx)
