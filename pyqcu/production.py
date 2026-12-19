"""Production layout helpers for local/global gauge and fermion fields.

These functions are the single, named conversions used by production scripts
so callers do not hand-roll axis permutations or MPI gathers:

* :func:`get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC`
* :func:`get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT`
* :func:`get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt`
* :func:`get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX`

Layout notation is the project-wide convention from ``docs/dims.md``:

* ``SCxyzt``: local fermion ``[spin=4, color=3, x, y, z, t]``.
* ``SCXYZT``: global fermion ``[spin=4, color=3, X, Y, Z, T]``.
* ``CCDxyzt`` / ``CCDXYZT``: gauge ``[color=3, color=3, dir=4, x, y, z, t]``
  (local / global).
* ``TZYXSCC``: the SciDAC/LIME payload order
  ``[t, z, y, x, dir=4, color=3, color=3]`` (also accepted: QDP
  ``[dir, t, z, y, x, 3, 3]`` when unambiguous).
* ``CZYX`` / ``Cxyz``: one Laplace eigenvector in QDP spatial order
  ``[color, z, y, x]`` (global) and canonical local order
  ``[color, x, y, z]`` (local).  The ``*_list_*`` helpers accept a Python
  list of such fields (the list carries the eigenvector count without a
  layout prefix); legacy ``[Z, Y, X, color]`` inputs and stacked
  ``[N, color, Z, Y, X]`` arrays are also accepted for convenience.

The four-dimensional spacetime axes are always the last four axes; local
fields contain only the current MPI rank's block (``starts`` and
``local_shape`` derived from ``whole_lat_size`` and ``grid_size``).  The
helpers preserve the input container type (NumPy or Torch tensor, including
tuple/list for the ``*_list_*`` helpers) and never mutate their inputs.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = [
    "get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC",
    "get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT",
    "get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt",
    "get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt",
    "get_whole_fermion_in_SCXYZT_from_local_fermion_in_SCxyzt",
    "get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT",
    "get_local_fermion_out_list_in_SCxyzt_from_whole_fermion_out_in_SCXYZT",
    "get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX",
    "get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt",
    "get_whole_perambulator_in_SSEN_from_local_perambulator",
    "write_whole_perambulator_npy_from_local_perambulator",
    "write_whole_perambulator_hdf5_from_local_perambulator",
    "local_fermion_out_list_to_local_perambulator",
    "local_perambulator_to_whole_perambulator_npy",
    "local_perambulator_to_whole_perambulator_hdf5",
]


def _is_torch(value: Any) -> bool:
    return (hasattr(value, "detach") and hasattr(value, "is_contiguous")
            and hasattr(value, "device") and hasattr(value, "dtype"))


def _is_path(value: Any) -> bool:
    return isinstance(value, (str, os.PathLike))


def _torch_module():
    import pyqcu.cann as _cann
    return _cann.torch


def _complex_array(value: Any, name: str) -> None:
    if _is_torch(value):
        if str(value.dtype) not in ("torch.complex64", "torch.complex128"):
            raise TypeError(f"{name} must be complex64 or complex128, got {value.dtype}")
        return
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array or Torch tensor, got {type(value)!r}")
    if np.dtype(value.dtype) not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise TypeError(f"{name} must be complex64 or complex128, got {value.dtype}")


def _contiguous(value: Any) -> Any:
    return value.contiguous() if _is_torch(value) else np.ascontiguousarray(value)


def _transpose(value: Any, axes: Sequence[int]) -> Any:
    if _is_torch(value):
        return value.permute(*axes).contiguous()
    return np.ascontiguousarray(np.transpose(value, tuple(axes)))


def _tuple4(values: Sequence[int], name: str) -> tuple[int, int, int, int]:
    try:
        result = tuple(int(value) for value in values)
    except TypeError as exc:
        raise TypeError(f"{name} must be a four-integer sequence") from exc
    if len(result) != 4:
        raise ValueError(f"{name} must contain four extents, got {result}")
    if any(value <= 0 for value in result):
        raise ValueError(f"{name} extents must be positive, got {result}")
    return result  # type: ignore[return-value]


def _mpi_state(comm: Any = None) -> tuple[Any, int, int]:
    try:
        import mpi4py.MPI as MPI
    except Exception:
        if comm is not None:
            return comm, int(comm.Get_rank()), int(comm.Get_size())
        return None, 0, 1
    if comm is None:
        if not MPI.Is_initialized():
            return None, 0, 1
        comm = MPI.COMM_WORLD
    return comm, int(comm.Get_rank()), int(comm.Get_size())


def _geometry(
        whole_lat_size: Sequence[int],
        grid_size: Sequence[int] | None,
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None,
        name: str = "whole_lat_size",
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int],
           tuple[int, int, int, int], tuple[int, int, int, int],
           tuple[int, int, int, int], Any]:
    """Resolve ``whole``/``grid`` into local extents, starts and rank coord."""
    whole = _tuple4(whole_lat_size, name)
    active, mpi_rank, size = _mpi_state(comm)
    if grid_size is None:
        if active is not None and size > 1:
            from pyqcu import tools
            grid = _tuple4(tools.give_grid_size(), "grid_size")
        else:
            grid = (1, 1, 1, 1)
    else:
        grid = _tuple4(grid_size, "grid_size")
    if grid_coord is not None:
        coord = _tuple4(grid_coord, "grid_coord")
        if any(coord[axis] >= grid[axis] for axis in range(4)):
            raise ValueError(f"grid_coord {coord} is outside grid_size {grid}")
    else:
        rank_value = mpi_rank if rank is None else int(rank)
        if rank_value < 0 or rank_value >= math.prod(grid):
            raise ValueError(
                f"rank {rank_value} is outside process grid {grid}")
        coord = tuple(int(v) for v in np.unravel_index(
            rank_value, grid, order="C"))
    for axis in range(4):
        if whole[axis] % grid[axis]:
            raise ValueError(
                f"whole_lat_size {whole} is not divisible by grid_size {grid}")
    local = tuple(whole[axis] // grid[axis] for axis in range(4))
    starts = tuple(coord[axis] * local[axis] for axis in range(4))
    return whole, grid, local, starts, coord, active  # type: ignore[return-value]


def _spatial_geometry(
        whole_lat_size: Sequence[int] | None,
        grid_size: Sequence[int] | None,
        source_xyz: tuple[int, int, int],
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int],
           tuple[int, int, int]]:
    """Resolve 3D spatial extents for the Laplace-eigenvector helpers."""
    if whole_lat_size is None:
        whole = source_xyz
    else:
        values = tuple(int(value) for value in whole_lat_size)
        if len(values) == 4:
            values = values[:3]
        elif len(values) != 3:
            raise ValueError(
                "whole_lat_size must contain three or four extents, got "
                f"{values}")
        if any(value <= 0 for value in values):
            raise ValueError(f"whole_lat_size extents must be positive: {values}")
        if tuple(values) != tuple(source_xyz):
            raise ValueError(
                f"whole_lat_size {values} does not match eigenvector spatial "
                f"shape {source_xyz} (expected [X,Y,Z])")
        whole = tuple(int(value) for value in values)
    active, mpi_rank, size = _mpi_state(comm)
    if grid_size is None:
        grid3 = (1, 1, 1)
        grid4 = (1, 1, 1, 1)
    else:
        values = tuple(int(value) for value in grid_size)
        if len(values) == 4:
            if values[3] != 1:
                raise ValueError(
                    "3D Laplace eigenvector helpers require grid_size[3] == 1, "
                    f"got {values}")
            grid4 = values
            grid3 = values[:3]
        elif len(values) == 3:
            grid4 = values + (1,)
            grid3 = values
        else:
            raise ValueError(
                "grid_size must contain three or four extents, got "
                f"{values}")
        if any(value <= 0 for value in grid3):
            raise ValueError(f"grid_size extents must be positive: {grid3}")
    if grid_coord is not None:
        values = tuple(int(value) for value in grid_coord)
        if len(values) == 4:
            values = values[:3]
        elif len(values) != 3:
            raise ValueError(f"grid_coord must contain three or four extents: {grid_coord}")
        coord = values
        if any(coord[axis] >= grid3[axis] for axis in range(3)):
            raise ValueError(f"grid_coord {coord} is outside grid_size {grid3}")
    else:
        rank_value = mpi_rank if rank is None else int(rank)
        if rank_value < 0 or rank_value >= math.prod(grid4):
            raise ValueError(
                f"rank {rank_value} is outside process grid {grid4}")
        full_coord = tuple(int(v) for v in np.unravel_index(
            rank_value, grid4, order="C"))
        coord = full_coord[:3]
    for axis in range(3):
        if whole[axis] % grid3[axis]:
            raise ValueError(
                f"whole_lat_size {whole} is not divisible by grid_size {grid3}")
    local = tuple(whole[axis] // grid3[axis] for axis in range(3))
    starts = tuple(coord[axis] * local[axis] for axis in range(3))
    return whole, local, starts  # type: ignore[return-value]


def _validate_gauge_local(gauge: Any) -> tuple[int, int, int, int]:
    _complex_array(gauge, "local_gauge_in_CCDxyzt")
    if getattr(gauge, "ndim", None) != 7:
        raise ValueError(
            "local_gauge_in_CCDxyzt must be [C,C,D,x,y,z,t] (7 axes), got "
            f"{tuple(gauge.shape)}")
    if tuple(int(v) for v in gauge.shape[:3]) != (3, 3, 4):
        raise ValueError(
            "local_gauge_in_CCDxyzt must start with [3,3,4], got "
            f"{tuple(gauge.shape)}")
    return tuple(int(v) for v in gauge.shape[-4:])  # type: ignore[return-value]


def get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC(
        lime_gauge_in_TZYXSCC: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None) -> Any:
    """Extract this rank's canonical ``CCDxyzt`` gauge from a LIME gauge field.

    ``lime_gauge_in_TZYXSCC`` is either a path to a ``.lime`` file or an array
    in SciDAC/QIO payload order ``[T, Z, Y, X, dir=4, C=3, C=3]``.  An
    already-QDP ``[dir, T, Z, Y, X, 3, 3]`` array is accepted when the shape is
    unambiguously QDP (i.e. the TZYXDCC interpretation does not also fit).
    The returned block has canonical layout ``[C, C, dir, x, y, z, t]`` and
    preserves NumPy/Torch input type and device.
    """
    source = lime_gauge_in_TZYXSCC
    if _is_path(source):
        path = Path(source).expanduser()
        if path.suffix.lower() != ".lime":
            raise ValueError(f"expected a .lime file, got {path}")
        from pyqcu.tools._lime import lime_metadata, read_lime_gauge
        metadata = lime_metadata(path)
        qdp = read_lime_gauge(path)  # [dir, T, Z, Y, X, 3, 3]
        dims = tuple(int(v) for v in metadata.get("lattice_xyzt", ()))
        full_expected = (dims[3], dims[2], dims[1], dims[0],
                         4, 3, 3)
        if tuple(qdp.shape) != (4, *full_expected[:4], 3, 3):
            raise ValueError(
                f"LIME payload shape {tuple(qdp.shape)} does not match "
                f"metadata {dims}")
        data = np.ascontiguousarray(
            np.transpose(qdp, (1, 2, 3, 4, 0, 5, 6)))
        if whole_lat_size is None:
            whole_lat_size = dims
    else:
        _complex_array(source, "lime_gauge_in_TZYXSCC")
        shape = tuple(int(v) for v in source.shape)
        if len(shape) != 7 or shape[-2:] != (3, 3):
            raise ValueError(
                "lime_gauge_in_TZYXSCC must be [T,Z,Y,X,4,3,3] "
                f"(or QDP [4,T,Z,Y,X,3,3]), got {shape}")
        if shape[4] == 4:
            data = source
        elif shape[0] == 4:
            data = _transpose(source, (1, 2, 3, 4, 0, 5, 6))
        else:
            raise ValueError(
                "lime_gauge_in_TZYXSCC must have direction extent 4 on axis 4 "
                f"(TZYXSCC) or axis 0 (QDP), got {shape}")
    shape = tuple(int(v) for v in data.shape)
    inferred = (shape[3], shape[2], shape[1], shape[0])
    if whole_lat_size is None:
        whole_lat_size = inferred
    whole, _grid, local, starts, _coord, _active = _geometry(
        whole_lat_size, grid_size, rank=rank, grid_coord=grid_coord,
        comm=comm)
    expected = (whole[3], whole[2], whole[1], whole[0], 4, 3, 3)
    if shape != expected:
        raise ValueError(
            f"LIME gauge shape {shape} does not match whole_lat_size {whole} "
            f"(expected TZYXSCC {expected})")
    x0, y0, z0, t0 = starts
    lx, ly, lz, lt = local
    if x0 + lx > whole[0] or y0 + ly > whole[1] or z0 + lz > whole[2] or t0 + lt > whole[3]:
        raise ValueError(
            f"local block {local} at starts {starts} exceeds whole {whole}")
    block = data[
        slice(t0, t0 + lt),
        slice(z0, z0 + lz),
        slice(y0, y0 + ly),
        slice(x0, x0 + lx),
        slice(None), slice(None), slice(None),
    ]
    block = _contiguous(block)
    # Reuse the public NumPy/QDP conversion for NumPy inputs; Torch tensors
    # (possibly on a device) keep the equivalent permutation in-place on
    # their device.
    qdp_local = _transpose(block, (4, 0, 1, 2, 3, 5, 6))
    if _is_torch(qdp_local):
        return _transpose(qdp_local, (5, 6, 0, 4, 3, 2, 1))
    from pyqcu import tools as _tools
    return _tools.qdp_gauge_to_qcu(qdp_local)


def get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT(
        hdf5_gauge_in_CCDXYZT: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None,
        *,
        dataset: str = "data",
        dtype: Any = None) -> Any:
    """Extract this rank's canonical ``CCDxyzt`` gauge from a global gauge.

    ``hdf5_gauge_in_CCDXYZT`` may be an HDF5 path (dataset ``dataset``) or an
    array/tensor in global canonical layout ``[C, C, D, X, Y, Z, T]``.  Only
    this rank's ``[.:,.:,.:, x, y, z, t]`` hyperslab is read/sliced.  The
    returned block is contiguous and preserves the input container type
    (paths return a NumPy array).
    """
    source = hdf5_gauge_in_CCDXYZT
    if _is_path(source):
        import h5py
        path = Path(source).expanduser()
        with h5py.File(path, "r") as handle:
            if dataset not in handle:
                raise KeyError(f"HDF5 file {path} has no dataset {dataset!r}")
            data = handle[dataset]
            shape = tuple(int(v) for v in data.shape)
            if len(shape) != 7 or shape[:3] != (3, 3, 4):
                raise ValueError(
                    f"HDF5 gauge dataset {dataset!r} must be "
                    f"[3,3,4,X,Y,Z,T], got {shape}")
            inferred = (shape[3], shape[4], shape[5], shape[6])
            if whole_lat_size is None:
                whole_lat_size = inferred
            whole, _grid, local, starts, _coord, _active = _geometry(
                whole_lat_size, grid_size, rank=rank, grid_coord=grid_coord,
                comm=comm)
            if tuple(whole) != inferred:
                raise ValueError(
                    f"whole_lat_size {whole} does not match HDF5 gauge shape "
                    f"{inferred}")
            x0, y0, z0, t0 = starts
            lx, ly, lz, lt = local
            selection = (
                slice(None), slice(None), slice(None),
                slice(x0, x0 + lx), slice(y0, y0 + ly),
                slice(z0, z0 + lz), slice(t0, t0 + lt),
            )
            block = np.ascontiguousarray(data[selection])
        if dtype is not None:
            block = block.astype(dtype, copy=False)
        _complex_array(block, "local_gauge_in_CCDxyzt")
        return block

    _complex_array(source, "hdf5_gauge_in_CCDXYZT")
    shape = tuple(int(v) for v in source.shape)
    if len(shape) != 7 or shape[:3] != (3, 3, 4):
        raise ValueError(
            "hdf5_gauge_in_CCDXYZT must be [3,3,4,X,Y,Z,T], got "
            f"{shape}")
    inferred = shape[3:]
    if whole_lat_size is None:
        whole_lat_size = inferred
    whole, _grid, local, starts, _coord, _active = _geometry(
        whole_lat_size, grid_size, rank=rank, grid_coord=grid_coord, comm=comm)
    if tuple(whole) != inferred:
        raise ValueError(
            f"whole_lat_size {whole} does not match gauge shape {inferred}")
    x0, y0, z0, t0 = starts
    lx, ly, lz, lt = local
    selection = (
        slice(None), slice(None), slice(None),
        slice(x0, x0 + lx), slice(y0, y0 + ly),
        slice(z0, z0 + lz), slice(t0, t0 + lt),
    )
    result = _contiguous(source[selection])
    if dtype is not None:
        if _is_torch(result):
            result = result.to(dtype=dtype)
        else:
            result = result.astype(dtype, copy=False)
    return result


def _validate_fermion(value: Any, name: str, prefix: tuple[int, int] = (4, 3)) -> tuple[int, ...]:
    _complex_array(value, name)
    if getattr(value, "ndim", None) != 6:
        raise ValueError(
            f"{name} must be [S=4,C=3,x,y,z,t] (6 axes), got "
            f"{tuple(value.shape)}")
    if tuple(int(v) for v in value.shape[:2]) != prefix:
        raise ValueError(
            f"{name} must start with {prefix}, got {tuple(value.shape)}")
    return tuple(int(v) for v in value.shape[-4:])  # type: ignore[return-value]


def _gather_block_one(
        local: Any,
        *,
        prefix: tuple[int, int] | tuple[int, int, int],
        whole: tuple[int, int, int, int],
        grid: tuple[int, int, int, int],
        local_shape: tuple[int, int, int, int],
        coord: tuple[int, int, int, int],
        active: Any,
        root: int,
        label: str,
) -> Any:
    _complex_array(local, label)
    expected = tuple(prefix) + tuple(local_shape)
    if tuple(int(v) for v in local.shape) != expected:
        raise ValueError(
            f"{label} must have shape {expected}, got {tuple(local.shape)}")
    if active is None or acting_size(active) == 1:
        if math.prod(grid) != 1:
            raise ValueError(
                f"{label}: whole-field gather with grid_size {grid} needs an "
                "active MPI communicator matching the grid")
        if tuple(local_shape) != tuple(whole):
            raise ValueError(
                f"{label}: local shape {local_shape} != whole {whole} without "
                "an MPI communicator")
        return local
    size = int(active.Get_size())
    rank = int(active.Get_rank())
    if size != math.prod(grid):
        raise ValueError(
            f"grid_size {grid} contains {math.prod(grid)} ranks but the "
            f"communicator has {size} ranks")
    if root < 0 or root >= size:
        raise ValueError(f"root rank {root} is outside communicator size {size}")
    shapes = active.allgather(tuple(int(v) for v in local.shape))
    if len(set(shapes)) != 1:
        raise ValueError(f"all ranks must have the same {label} shape, got {shapes}")
    local_np = local.detach().cpu().numpy() if _is_torch(local) else np.asarray(local)
    local_np = np.ascontiguousarray(local_np)
    raw = local_np.view(np.uint8).reshape(-1)
    recv = (np.empty(size * raw.size, dtype=np.uint8)
            if rank == root else None)
    active.Gatherv(raw, recv, root=root)
    if rank != root:
        return None
    blocks = recv.view(local_np.dtype).reshape((size,) + local_np.shape)
    global_array = np.empty(tuple(prefix) + whole, dtype=local_np.dtype)
    lx, ly, lz, lt = local_shape
    for source_rank in range(size):
        source_coord = tuple(int(v) for v in np.unravel_index(
            source_rank, grid, order="C"))
        gx, gy, gz, gt = source_coord
        global_array[
            (slice(None),) * len(prefix) +
            (slice(gx * lx, (gx + 1) * lx),
             slice(gy * ly, (gy + 1) * ly),
             slice(gz * lz, (gz + 1) * lz),
             slice(gt * lt, (gt + 1) * lt))
        ] = blocks[source_rank]
    if _is_torch(local):
        torch = _torch_module()
        return torch.from_numpy(global_array).to(
            device=local.device, dtype=local.dtype)
    return global_array


def acting_size(comm: Any) -> int:
    return int(comm.Get_size())


def _gather_fermion_one(
        local: Any,
        *,
        whole: tuple[int, int, int, int],
        grid: tuple[int, int, int, int],
        local_shape: tuple[int, int, int, int],
        coord: tuple[int, int, int, int],
        active: Any,
        root: int,
        label: str,
) -> Any:
    return _gather_block_one(
        local, prefix=(4, 3), whole=whole, grid=grid,
        local_shape=local_shape, coord=coord, active=active, root=root,
        label=label)


def _gather_with_container(
        value: Any,
        *,
        whole_lat_size: Sequence[int] | None,
        grid_size: Sequence[int] | None,
        comm: Any,
        root: int,
        rank: int | None,
        grid_coord: Sequence[int] | None,
        kind: str,
) -> Any:
    is_container = isinstance(value, (list, tuple))
    if is_container:
        items = list(value)
        if not items:
            return value
        for index, item in enumerate(items):
            _validate_fermion(item, f"{kind}[{index}]")
        local_shape = tuple(int(v) for v in items[0].shape[-4:])
        for index, item in enumerate(items[1:], start=1):
            shape = tuple(int(v) for v in item.shape[-4:])
            if shape != local_shape:
                raise ValueError(
                    f"{kind}[{index}] local shape {shape} != {local_shape}")
            if str(item.dtype) != str(items[0].dtype) or item.device != items[0].device:
                raise TypeError(
                    f"{kind}[{index}] must share dtype/device with {kind}[0]")
    else:
        local_shape = _validate_fermion(value, kind)
    if whole_lat_size is None:
        # Derive the global lattice as local * grid when no explicit whole
        # extent was supplied (single-rank => grid = 1, whole == local).
        active_tmp, _rank_tmp, size_tmp = _mpi_state(comm)
        if grid_size is None:
            if active_tmp is not None and size_tmp > 1:
                from pyqcu import tools
                grid_tmp = tuple(int(v) for v in tools.give_grid_size())
            else:
                grid_tmp = (1, 1, 1, 1)
        else:
            grid_tmp = _tuple4(grid_size, "grid_size")
        whole_inferred = tuple(local_shape[axis] * grid_tmp[axis]
                               for axis in range(4))
    else:
        whole_inferred = None
    whole, grid, local_shape, starts, coord, active = _geometry(
        whole_inferred if whole_inferred is not None else whole_lat_size,
        grid_size, rank=rank, grid_coord=grid_coord, comm=comm)
    if is_container:
        if active is not None and int(active.Get_size()) > 1:
            lengths = active.allgather(len(items))
            if len(set(lengths)) != 1:
                raise ValueError(
                    f"all ranks must pass the same number of {kind} items, "
                    f"got {lengths}")
        results = [
            _gather_fermion_one(
                item, whole=whole, grid=grid, local_shape=local_shape,
                coord=coord, active=active, root=root,
                label=f"{kind}[{index}]")
            for index, item in enumerate(items)
        ]
        if active is not None and int(active.Get_size()) > 1 and int(active.Get_rank()) != root:
            return None
        if isinstance(value, tuple):
            return tuple(results)
        return results
    return _gather_fermion_one(
        value, whole=whole, grid=grid, local_shape=local_shape,
        coord=coord, active=active, root=root, label=kind)


def get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt(
        local_fermion_out_in_SCxyzt: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None,
        root: int = 0,
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> Any:
    """Gather rank-local ``SCxyzt`` fermion(s) into global ``SCXYZT``.

    Accepts one ``[4,3,x,y,z,t]`` tensor/array or a list/tuple of such fields;
    the container type is preserved.  On the root rank the result has shape
    ``[4,3,X,Y,Z,T]`` (same dtype/device as the input); non-root ranks return
    ``None``.  With a single rank and ``grid_size=(1,1,1,1)`` the input is
    returned unchanged.
    """
    return _gather_with_container(
        local_fermion_out_in_SCxyzt,
        whole_lat_size=whole_lat_size, grid_size=grid_size,
        comm=comm, root=root, rank=rank, grid_coord=grid_coord,
        kind="local_fermion_out_list_in_SCxyzt")


def get_whole_fermion_in_SCXYZT_from_local_fermion_in_SCxyzt(
        local_fermion_in_SCxyzt: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None,
        root: int = 0,
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> Any:
    """Same as :func:`get_whole_fermion_out...` for input fermion fields."""
    return _gather_with_container(
        local_fermion_in_SCxyzt,
        whole_lat_size=whole_lat_size, grid_size=grid_size,
        comm=comm, root=root, rank=rank, grid_coord=grid_coord,
        kind="local_fermion_in_list_in_SCxyzt")


def _slice_fermion_value(value: Any, *, kind: str,
                         whole_lat_size: Sequence[int] | None,
                         grid_size: Sequence[int] | None,
                         comm: Any,
                         rank: int | None,
                         grid_coord: Sequence[int] | None) -> Any:
    if isinstance(value, (list, tuple)):
        items = list(value)
        if not items:
            return value
        results = [
            _slice_fermion_value(
                item, kind=f"{kind}[{index}]", whole_lat_size=whole_lat_size,
                grid_size=grid_size, comm=comm, rank=rank,
                grid_coord=grid_coord)
            for index, item in enumerate(items)
        ]
        return tuple(results) if isinstance(value, tuple) else results
    _validate_fermion(value, kind)
    inferred = tuple(int(v) for v in value.shape[-4:])
    if whole_lat_size is not None and tuple(int(v) for v in whole_lat_size) != inferred:
        raise ValueError(
            f"whole_lat_size {tuple(whole_lat_size)} does not match {kind} "
            f"global shape {inferred}")
    whole, _grid, local, starts, _coord, _active = _geometry(
        inferred, grid_size, rank=rank, grid_coord=grid_coord, comm=comm)
    x0, y0, z0, t0 = starts
    lx, ly, lz, lt = local
    selection = (
        slice(None), slice(None),
        slice(x0, x0 + lx), slice(y0, y0 + ly),
        slice(z0, z0 + lz), slice(t0, t0 + lt),
    )
    return _contiguous(value[selection])


def get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
        whole_fermion_in_SCXYZT: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None) -> Any:
    """Slice global ``SCXYZT`` fermion(s) down to this rank's ``SCxyzt``."""
    return _slice_fermion_value(
        whole_fermion_in_SCXYZT, kind="whole_fermion_in_SCXYZT",
        whole_lat_size=whole_lat_size, grid_size=grid_size, comm=comm,
        rank=rank, grid_coord=grid_coord)


def get_local_fermion_out_list_in_SCxyzt_from_whole_fermion_out_in_SCXYZT(
        whole_fermion_out_in_SCXYZT: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None) -> Any:
    """Slice global ``SCXYZT`` output field(s) down to local ``SCxyzt``."""
    return _slice_fermion_value(
        whole_fermion_out_in_SCXYZT, kind="whole_fermion_out_in_SCXYZT",
        whole_lat_size=whole_lat_size, grid_size=grid_size, comm=comm,
        rank=rank, grid_coord=grid_coord)


def get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt(
        local_gauge_in_CCDxyzt: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None,
        root: int = 0,
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> Any:
    """Gather rank-local ``CCDxyzt`` gauge blocks into global ``CCDXYZT``."""
    local_shape = _validate_gauge_local(local_gauge_in_CCDxyzt)
    if whole_lat_size is None:
        active_tmp, _rank_tmp, size_tmp = _mpi_state(comm)
        if grid_size is None:
            if active_tmp is not None and size_tmp > 1:
                from pyqcu import tools
                grid_tmp = tuple(int(v) for v in tools.give_grid_size())
            else:
                grid_tmp = (1, 1, 1, 1)
        else:
            grid_tmp = _tuple4(grid_size, "grid_size")
        whole_inferred = tuple(local_shape[axis] * grid_tmp[axis]
                               for axis in range(4))
    else:
        whole_inferred = None
    whole, grid, local, starts, coord, active = _geometry(
        whole_inferred if whole_inferred is not None else whole_lat_size,
        grid_size, rank=rank, grid_coord=grid_coord, comm=comm)
    return _gather_block_one(
        local_gauge_in_CCDxyzt, prefix=(3, 3, 4), whole=whole, grid=grid,
        local_shape=local, coord=coord, active=active, root=root,
        label="local_gauge_in_CCDxyzt")


def _load_eigen_source(item: Any) -> Any:
    if _is_path(item):
        path = Path(item).expanduser()
        if path.suffix.lower() not in (".npy", ".npz"):
            raise ValueError(f"expected a .npy/.npz eigen file, got {path}")
        loaded = np.load(path, allow_pickle=False)
        if path.suffix.lower() == ".npz":
            if "data" in loaded:
                return np.asarray(loaded["data"])
            keys = list(loaded.keys())
            if len(keys) != 1:
                raise ValueError(
                    f"npz {path} has multiple keys {keys}; pass a single array")
            return np.asarray(loaded[keys[0]])
        return np.asarray(loaded)
    return item


def _localize_laplace_item(
        item: Any,
        *,
        whole_lat_size: Sequence[int] | None,
        grid_size: Sequence[int] | None,
        rank: int | None,
        grid_coord: Sequence[int] | None,
        comm: Any,
        dtype: Any,
) -> Any:
    value = _load_eigen_source(item)
    _complex_array(value, "npy_laplace_eigen_list_in_CZYX")
    ndim = int(getattr(value, "ndim"))
    if ndim == 5:
        shape = tuple(int(v) for v in value.shape)
        if shape[1] == 3:
            normalized = value  # [N, C, Z, Y, X]
        elif shape[-1] == 3:
            normalized = _transpose(value, (0, 4, 1, 2, 3))
        else:
            raise ValueError(
                "npy_laplace_eigen_list_in_CZYX must be [C,Z,Y,X] or "
                f"[Z,Y,X,C] (or a stacked [N,...] array), got {shape}")
        # normalized spatial shape is [Z,Y,X]; canonical spatial order is XYZ.
        source_xyz = (
            int(normalized.shape[4]), int(normalized.shape[3]),
            int(normalized.shape[2]))
        whole, local, starts = _spatial_geometry(
            whole_lat_size, grid_size, source_xyz, rank=rank,
            grid_coord=grid_coord, comm=comm)
        xs, ys, zs = starts
        lx, ly, lz = local
        selection = (
            slice(None), slice(None),
            slice(zs, zs + lz), slice(ys, ys + ly), slice(xs, xs + lx),
        )
        selected = _contiguous(normalized[selection])
        # Shear off the local block first, then reuse the public QDP->QCU
        # eigenvector conversion: [N,lz,ly,lx,C] -> each [C,lx,ly,lz].
        from pyqcu import tools as _tools
        local_qdp = _transpose(selected, (0, 2, 3, 4, 1))
        if _is_torch(local_qdp):
            converted = np.stack([
                _tools.qdp_eigenvector_to_qcu(
                    local_qdp[index].detach().cpu().numpy())
                for index in range(local_qdp.shape[0])])
            result = _torch_module().from_numpy(
                np.ascontiguousarray(converted)).to(
                    device=selected.device, dtype=selected.dtype)
        else:
            result = np.ascontiguousarray(np.stack([
                _tools.qdp_eigenvector_to_qcu(local_qdp[index])
                for index in range(local_qdp.shape[0])]))
    elif ndim == 4:
        shape = tuple(int(v) for v in value.shape)
        if shape[0] == 3:
            normalized = value  # [C, Z, Y, X]
        elif shape[-1] == 3:
            normalized = _transpose(value, (3, 0, 1, 2))
        else:
            raise ValueError(
                "npy_laplace_eigen_list_in_CZYX must be [C,Z,Y,X] or "
                f"[Z,Y,X,C] (or a stacked [N,...] array), got {shape}")
        source_xyz = (
            int(normalized.shape[3]), int(normalized.shape[2]),
            int(normalized.shape[1]))
        whole, local, starts = _spatial_geometry(
            whole_lat_size, grid_size, source_xyz, rank=rank,
            grid_coord=grid_coord, comm=comm)
        xs, ys, zs = starts
        lx, ly, lz = local
        selection = (
            slice(None),
            slice(zs, zs + lz), slice(ys, ys + ly), slice(xs, xs + lx),
        )
        selected = _contiguous(normalized[selection])
        from pyqcu import tools as _tools
        local_qdp = _transpose(selected, (1, 2, 3, 0))  # [lz,ly,lx,C]
        if _is_torch(local_qdp):
            converted = _tools.qdp_eigenvector_to_qcu(
                local_qdp.detach().cpu().numpy())
            result = _torch_module().from_numpy(
                np.ascontiguousarray(converted)).to(
                    device=selected.device, dtype=selected.dtype)
        else:
            result = np.ascontiguousarray(
                _tools.qdp_eigenvector_to_qcu(local_qdp))
    else:
        raise ValueError(
            "npy_laplace_eigen_list_in_CZYX must have 4 axes [C,Z,Y,X] or "
            f"stacked 5 axes [N,C,Z,Y,X], got shape {tuple(value.shape)}")
    if dtype is not None:
        if _is_torch(result):
            result = result.to(dtype=dtype)
        else:
            result = result.astype(dtype, copy=False)
    return result


def get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX(
        npy_laplace_eigen_list_in_CZYX: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None,
        *,
        dtype: Any = None) -> Any:
    """Convert global ``CZYX`` Laplace eigenvectors to local ``Cxyz``.

    Accepts a single array/tensor/path (5D ``[N,C,Z,Y,X]`` or legacy
    ``[N,Z,Y,X,C]``; 4D ``[C,Z,Y,X]``/``[Z,Y,X,C]`` for one eigenvector) or a
    list/tuple of such items.  The spatial slice is taken from the caller's
    process grid; the output order is canonical ``[N,C,x,y,z]`` (or
    ``[C,x,y,z]`` for a single unbatched eigenvector).  Container type and
    NumPy/Torch device are preserved.
    """
    if isinstance(npy_laplace_eigen_list_in_CZYX, (list, tuple)):
        results = [
            _localize_laplace_item(
                item, whole_lat_size=whole_lat_size, grid_size=grid_size,
                rank=rank, grid_coord=grid_coord, comm=comm, dtype=dtype)
            for item in npy_laplace_eigen_list_in_CZYX
        ]
        return (tuple(results) if isinstance(
            npy_laplace_eigen_list_in_CZYX, tuple) else results)
    return _localize_laplace_item(
        npy_laplace_eigen_list_in_CZYX, whole_lat_size=whole_lat_size,
        grid_size=grid_size, rank=rank, grid_coord=grid_coord, comm=comm,
        dtype=dtype)


# ---------------------------------------------------------------------------
# Perambulator helpers (local contraction / global reduction / writers)
# ---------------------------------------------------------------------------

def _as_complex_numpy(value: Any, name: str) -> np.ndarray:
    _complex_array(value, name)
    if _is_torch(value):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    return np.ascontiguousarray(array)


def _normalize_local_eigens(
        local_laplace_eigen_list_in_Cxyz: Any,
        *,
        torch_module: Any = None,
        device: Any = None,
        dtype: Any = None) -> list[Any]:
    """Normalize ``Cxyz`` input to a list of ``[C, x, y, z]`` arrays/tensors.

    When ``torch_module`` is given, all returned entries are Torch tensors on
    ``device`` with ``dtype``; otherwise they are NumPy arrays.
    """
    source = local_laplace_eigen_list_in_Cxyz

    def _one(value: Any, label: str) -> Any:
        _complex_array(value, label)
        if torch_module is not None:
            if _is_torch(value):
                arr = value.to(device=device, dtype=dtype)
            else:
                arr = torch_module.from_numpy(
                    np.ascontiguousarray(value)).to(device=device, dtype=dtype)
            if int(arr.ndim) != 4 or int(arr.shape[0]) != 3:
                raise ValueError(
                    f"{label} must be [C=3,x,y,z], got {tuple(arr.shape)}")
            return arr
        arr = _as_complex_numpy(value, label)
        if arr.ndim != 4 or arr.shape[0] != 3:
            raise ValueError(
                f"{label} must be [C=3,x,y,z], got {arr.shape}")
        return arr

    if isinstance(source, (list, tuple)):
        items = list(source)
        if not items:
            raise ValueError("local_laplace_eigen_list_in_Cxyz must be non-empty")
        return [_one(_load_eigen_source(item),
                     f"local_laplace_eigen_list_in_Cxyz[{index}]")
                for index, item in enumerate(items)]
    loaded = _load_eigen_source(source)
    _complex_array(loaded, "local_laplace_eigen_list_in_Cxyz")
    ndim = int(getattr(loaded, "ndim"))
    shape = tuple(int(v) for v in loaded.shape)
    if ndim == 4 and shape[0] == 3:
        return [_one(loaded, "local_laplace_eigen_list_in_Cxyz")]
    if ndim == 5 and shape[1] == 3:
        if torch_module is not None:
            if _is_torch(loaded):
                value = loaded.to(device=device, dtype=dtype)
            else:
                value = torch_module.from_numpy(
                    np.ascontiguousarray(loaded)).to(
                        device=device, dtype=dtype)
            return [value[index] for index in range(int(value.shape[0]))]
        arr = _as_complex_numpy(loaded, "local_laplace_eigen_list_in_Cxyz")
        return [np.ascontiguousarray(arr[index])
                for index in range(arr.shape[0])]
    raise ValueError(
        "local_laplace_eigen_list_in_Cxyz must be [C=3,x,y,z] or "
        f"[N,C=3,x,y,z], got {shape}")


def _local_time_slice(
        source_time: int | None,
        local_t: int,
        whole_lat_size: Sequence[int] | None,
        grid_size: Sequence[int] | None,
        rank: int | None,
        grid_coord: Sequence[int] | None,
        comm: Any) -> int | None:
    if source_time is None:
        source_time = 0
    t = int(source_time)
    if whole_lat_size is not None or grid_size is not None:
        if whole_lat_size is None:
            # Without a global T, treat source_time as a local index below.
            if 0 <= t < local_t:
                return t
            return None
        whole, _grid, local, starts, _coord, _active = _geometry(
            whole_lat_size, grid_size, rank=rank, grid_coord=grid_coord,
            comm=comm)
        local_t_from_geometry = local[3]
        if local_t_from_geometry != local_t:
            raise ValueError(
                f"fermion time extent {local_t} != geometry local t "
                f"{local_t_from_geometry}")
        local_index = t - starts[3]
        if 0 <= local_index < local_t:
            return local_index
        if 0 <= t < local_t and not (starts[3] <= t < starts[3] + local_t):
            # The caller may already have passed a local time index; avoid a
            # silently wrong contraction by accepting it only when it is
            # explicitly inside this rank's local range.
            return t
        return None
    if 0 <= t < local_t:
        return t
    return None


def get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt(
        local_fermion_out_list_in_SCxyzt: Any,
        local_laplace_eigen_list_in_Cxyz: Any,
        *,
        source_time: int | None = 0,
        spin_count: int = 4,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None) -> Any:
    """Contract local fermion outputs into a rank-local perambulator.

    The output layout is ``SSEN`` = ``[out_spin, source_spin, eigen, source]``
    (``[Ns, Ns, Ne, Nsources]``), matching the perambulator convention used by
    ``perambulator_case.py`` after its parity/axis conversion.  The contraction
    is

    ``P[i, j, e, s] = sum_{x,y,z,c} conj(phi[e, c, x, y, z]) *
                       psi[s, e, j][i, c, x, y, z, t_src]``

    ``local_fermion_out_list_in_SCxyzt`` is ordered
    ``(source, eigen, spin_slot)`` with the spin slot fastest, each element
    ``[S,C,x,y,z,t]``.  ``local_laplace_eigen_list_in_Cxyz`` is either a
    list/stack ``[N,C,x,y,z]`` or one ``[C,x,y,z]`` eigenvector.  The result
    contains only this rank's partial spatial sum and is intended to be
    reduced by :func:`get_whole_perambulator_in_SSEN_from_local_perambulator`
    before writing a global file.  Inputs are never mutated.

    Torch inputs (the production path) run the contraction in Torch on their
    device and return a Torch ``complex128`` tensor; pure NumPy inputs return a
    NumPy ``complex128`` array.  No CuPy path is used.
    """
    if not isinstance(local_fermion_out_list_in_SCxyzt, (list, tuple)):
        raise TypeError(
            "local_fermion_out_list_in_SCxyzt must be a list/tuple of "
            "[S,C,x,y,z,t] fields")
    fields = list(local_fermion_out_list_in_SCxyzt)
    if not fields:
        raise ValueError("local_fermion_out_list_in_SCxyzt must be non-empty")
    if isinstance(spin_count, bool) or int(spin_count) <= 0:
        raise ValueError("spin_count must be a positive integer")
    spin_count = int(spin_count)
    use_torch = any(_is_torch(field) for field in fields)
    torch_module = _torch_module() if use_torch else None
    if use_torch:
        device = None
        any_c128 = False
        for field in fields:
            if _is_torch(field):
                _complex_array(field, "local_fermion_out_list_in_SCxyzt")
                if device is None:
                    device = field.device
                elif field.device != device:
                    raise ValueError(
                        "all torch fermion outputs must be on the same device")
                if str(field.dtype) == "torch.complex128":
                    any_c128 = True
        if device is None:
            device = torch_module.device("cpu")
        dtype = torch_module.complex128 if any_c128 else torch_module.complex64
        eigs = _normalize_local_eigens(
            local_laplace_eigen_list_in_Cxyz, torch_module=torch_module,
            device=device, dtype=dtype)
    else:
        eigs = _normalize_local_eigens(local_laplace_eigen_list_in_Cxyz)
        dtype = np.complex128
    ne = len(eigs)
    if len(fields) % (spin_count * ne):
        raise ValueError(
            f"fermion output list length {len(fields)} must be a multiple of "
            f"spin_count*Ne = {spin_count}*{ne}")
    sources = len(fields) // (spin_count * ne)
    fields_checked: list[Any] = []
    for index, field in enumerate(fields):
        label = f"local_fermion_out_list_in_SCxyzt[{index}]"
        _complex_array(field, label)
        if use_torch:
            if _is_torch(field):
                arr = field.to(device=device, dtype=dtype)
            else:
                arr = torch_module.from_numpy(
                    np.ascontiguousarray(field)).to(device=device, dtype=dtype)
            shape = tuple(int(v) for v in arr.shape)
            if len(shape) != 6 or shape[:2] != (spin_count, 3):
                raise ValueError(
                    f"{label} must be [S={spin_count},C=3,x,y,z,t], "
                    f"got {shape}")
        else:
            arr = _as_complex_numpy(field, label)
            shape = tuple(int(v) for v in arr.shape)
            if len(shape) != 6 or shape[:2] != (spin_count, 3):
                raise ValueError(
                    f"{label} must be [S={spin_count},C=3,x,y,z,t], "
                    f"got {shape}")
        fields_checked.append(arr)
    local_shape = tuple(int(v) for v in fields_checked[0].shape[-4:])
    for index, arr in enumerate(fields_checked[1:], start=1):
        if tuple(int(v) for v in arr.shape[-4:]) != local_shape:
            raise ValueError(
                f"local_fermion_out_list_in_SCxyzt[{index}] spatial shape "
                f"{tuple(arr.shape[-4:])} != {local_shape}")
    lx, ly, lz, lt = local_shape
    for index, eig in enumerate(eigs):
        if tuple(int(v) for v in eig.shape[1:]) != (lx, ly, lz):
            raise ValueError(
                f"eigenvector[{index}] spatial shape {tuple(eig.shape[1:])} "
                f"does not match fermion spatial shape {(lx, ly, lz)}")
    local_t_index = _local_time_slice(
        source_time, lt, whole_lat_size, grid_size, rank, grid_coord, comm)
    if use_torch:
        result = torch_module.zeros(
            (spin_count, spin_count, ne, sources), dtype=dtype, device=device)
    else:
        result = np.zeros(
            (spin_count, spin_count, ne, sources), dtype=dtype)
    if local_t_index is None:
        return result  # this rank owns no source-time slice
    for source in range(sources):
        for eigen in range(ne):
            phi_conj = (torch_module.conj(eigs[eigen]) if use_torch
                        else np.conj(eigs[eigen]))  # [C,x,y,z]
            for slot in range(spin_count):
                index = (source * ne + eigen) * spin_count + slot
                field = fields_checked[index][
                    :, :, :, :, :, local_t_index]  # [S,C,x,y,z]
                # Contract colour+space: P[i, j, e, s].
                if use_torch:
                    result[:, slot, eigen, source] = torch_module.einsum(
                        "cxyz,scxyz->s", phi_conj, field)
                else:
                    result[:, slot, eigen, source] = np.einsum(
                        "cxyz,scxyz->s", phi_conj, field, optimize=True)
    if use_torch:
        return result.contiguous()
    return np.ascontiguousarray(result)


def get_whole_perambulator_in_SSEN_from_local_perambulator(
        local_perambulator_in_SSEN: Any,
        comm: Any = None,
        root: int = 0) -> np.ndarray | None:
    """Sum per-rank local perambulators into the global ``SSEN`` result.

    The reduction is a global ``MPI.Allreduce(SUM)`` over the ``[Ns,Ns,Ne,
    Nsources]`` array; each rank's local perambulator is its spatial partial
    contraction.  Returns the contiguous complex128 global array on ``root``
    (all ranks participate in the collective) and ``None`` on other ranks.
    """
    was_torch = _is_torch(local_perambulator_in_SSEN)
    torch_device = (local_perambulator_in_SSEN.device if was_torch else None)
    local = _as_complex_numpy(
        local_perambulator_in_SSEN, "local_perambulator_in_SSEN")
    if local.dtype != np.complex128:
        local = local.astype(np.complex128, copy=False)
    active, rank_value, size = _mpi_state(comm)
    if active is None or size == 1:
        if root != 0:
            return None
        global_array: Any = np.ascontiguousarray(local.copy())
    else:
        if root < 0 or root >= size:
            raise ValueError(f"root {root} is outside communicator size {size}")
        import mpi4py.MPI as MPI
        global_array = np.ascontiguousarray(local.copy())
        active.Allreduce(MPI.IN_PLACE, global_array, op=MPI.SUM)
        if rank_value != root:
            return None
    if was_torch:
        torch = _torch_module()
        return torch.from_numpy(global_array).to(
            device=torch_device, dtype=torch.complex128)
    return global_array


def _atomic_write_npy(path: Path, array: np.ndarray) -> None:
    import os
    import uuid
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with temporary.open("xb") as stream:
            np.save(stream, np.ascontiguousarray(array), allow_pickle=False)
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _atomic_write_h5(path: Path, array: np.ndarray) -> None:
    import os
    import uuid
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with h5py.File(temporary, "w") as handle:
            handle.create_dataset("data", data=np.ascontiguousarray(array))
            handle.attrs["format"] = "pyqcu.perambulator.v1"
            handle.attrs["layout"] = "[spin,spin,eigen,source]"
            handle.attrs["dtype"] = str(array.dtype)
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def write_whole_perambulator_npy_from_local_perambulator(
        local_perambulator_in_SSEN: Any,
        output_path: str | os.PathLike[str],
        comm: Any = None,
        root: int = 0) -> str | None:
    """Reduce local ``SSEN`` perambulators and write one global ``.npy``.

    All ranks participate in the reduction; only ``root`` writes atomically
    (temporary file + ``os.replace``) and the final path is returned on
    ``root``.
    """
    path = Path(output_path).expanduser()
    global_array = get_whole_perambulator_in_SSEN_from_local_perambulator(
        local_perambulator_in_SSEN, comm=comm, root=root)
    active, rank_value, _size = _mpi_state(comm)
    if global_array is not None:
        _atomic_write_npy(
            path, _as_complex_numpy(global_array, "whole_perambulator"))
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


def write_whole_perambulator_hdf5_from_local_perambulator(
        local_perambulator_in_SSEN: Any,
        output_path: str | os.PathLike[str],
        comm: Any = None,
        root: int = 0) -> str | None:
    """Reduce local ``SSEN`` perambulators and write one global HDF5 file.

    Dataset ``data`` holds the global ``[Ns,Ns,Ne,Nsources]`` complex128
    array; attributes record the layout/schema.  The write is atomic on
    ``root``; all ranks participate in the reduction.
    """
    path = Path(output_path).expanduser()
    global_array = get_whole_perambulator_in_SSEN_from_local_perambulator(
        local_perambulator_in_SSEN, comm=comm, root=root)
    active, rank_value, _size = _mpi_state(comm)
    if global_array is not None:
        _atomic_write_h5(
            path, _as_complex_numpy(global_array, "whole_perambulator"))
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


# Descriptive aliases for production scripts.
local_fermion_out_list_to_local_perambulator = (
    get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt)
local_perambulator_to_whole_perambulator_npy = (
    write_whole_perambulator_npy_from_local_perambulator)
local_perambulator_to_whole_perambulator_hdf5 = (
    write_whole_perambulator_hdf5_from_local_perambulator)

