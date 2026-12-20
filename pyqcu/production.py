# [PASS-v20261220]
"""Production layout helpers for local/global gauge and fermion fields.

These functions are the single, named conversions used by production scripts
so callers do not hand-roll axis permutations or MPI gathers:

* :func:`get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC`
* :func:`get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT`
* :func:`get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt`
* :func:`get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt`
* :func:`get_whole_fermion_in_SCXYZT_from_local_fermion_in_SCxyzt` / local slice
* :func:`get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX`
* SSEN perambulator contraction/Allreduce/atomic writers
* ``refer/sush`` full-time ``tSSEE``/``TSSEE`` perambulator contraction/gather/writers
* ``refer/huzc`` 12-point-source ``12SC``/``12SCXYZT`` propagator gather/writers

Every root shortcut and helper name carries an explicit ``_in_<layout>`` suffix
where meaningful so local/global layouts cannot be confused.  The perambulator
families are deliberately distinct: ``SSEN`` is one source-time/sink-time
partial, ``tSSEE``/``TSSEE`` keeps all sink times and both sink/source eigen
axes, and ``12SC`` stacks the 12 point-source propagator rows without any
eigenvector contraction.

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
* ``SSEN``: distillation perambulator ``[spin_out, spin_in, eigen, source]``
  produced by contracting local fermion outputs with Laplace eigenvectors
  (the ``refer/sush``-style eigenbasis object; see
  :func:`get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt`).
* ``12SCxyzt`` / ``12SCXYZT``: the ``refer/huzc`` point-source full
  propagator ``prop`` in canonical local/global layout
  ``[source_component=spin_src*3+color_src, spin_sink=4, color_sink=3, x, y,
  z, t]``.  This is a different object from the ``SSEN`` distillation
  perambulator: no eigenvector contraction is performed, and all 12 source
  spin/color components are stacked on the leading axis
  (:func:`get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt`).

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
    "get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN",
    "save_local_perambulator_in_SSEN_to_npy_whole_perambulator_in_SSEN",
    "save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN",
    "get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt",
    "get_whole_perambulator_in_TSSEE_from_local_perambulator_in_tSSEE",
    "save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE",
    "save_local_perambulator_in_tSSEE_to_hdf5_whole_perambulator_in_TSSEE",
    "get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt",
    "get_whole_propagator_in_12SCXYZT_from_local_propagator_in_12SCxyzt",
    "save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT",
    "save_local_propagator_in_12SCxyzt_to_hdf5_whole_propagator_in_12SCXYZT",
    "get_rank_coord_in_xyzt_from_rank",
    "get_rank_from_grid_coord_in_xyzt",
    "get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size",
    "get_local_starts_in_xyzt_from_whole_lat_size_and_grid_size",
    "get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_TZYXSCC",
    "get_whole_gauge_in_TZYXSCC_from_whole_gauge_in_CCDXYZT",
    "get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DTZYXCC",
    "get_whole_gauge_in_DTZYXCC_from_whole_gauge_in_CCDXYZT",
    "get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT",
    "get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DPTZYXCC",
    "get_whole_fermion_in_SCXYZT_from_whole_fermion_in_TZYXSC",
    "get_whole_fermion_in_TZYXSC_from_whole_fermion_in_SCXYZT",
    "get_whole_fermion_in_PTZYXSC_from_whole_fermion_in_SCXYZT",
    "get_whole_fermion_in_SCXYZT_from_whole_fermion_in_PTZYXSC",
    "get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt",
    "get_gauge_in_CCDxyzt_from_parity_split_gauge_in_PCCDxyzt",
    "get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt",
    "get_fermion_in_SCxyzt_from_parity_split_fermion_in_PSCxyzt",
    "get_lime_metadata_in_xyzt_from_lime_file",
    "get_lime_checksum_from_lime_file",
    "get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC",
    "save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC",
    "get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT",
    "get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT",
    "save_whole_gauge_in_CCDXYZT_to_npy_gauge_in_CCDXYZT",
    "save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT",
    "get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT",
    "get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT",
    "save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT",
    "save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT",
    "get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT",
    "save_local_gauge_in_CCDxyzt_to_npy_whole_gauge_in_CCDXYZT",
    "save_local_gauge_in_CCDxyzt_to_hdf5_whole_gauge_in_CCDXYZT",
    "save_local_fermion_in_SCxyzt_to_npy_whole_fermion_in_SCXYZT",
    "save_local_fermion_in_SCxyzt_to_hdf5_whole_fermion_in_SCXYZT",
    "get_local_eigen_list_in_Cxyz_from_whole_eigen_list_in_CXYZ",
    "get_whole_eigen_list_in_CXYZ_from_local_eigen_list_in_Cxyz",
    "save_local_eigen_list_in_Cxyz_to_npy_whole_eigen_list_in_CXYZ",
    "save_local_eigen_list_in_Cxyz_to_hdf5_whole_eigen_list_in_CXYZ",
    "get_whole_eigen_list_in_CXYZ_from_npy_eigen_list_in_CXYZ",
    "get_whole_eigen_list_in_CXYZ_from_hdf5_eigen_list_in_CXYZ",
    "save_whole_eigen_list_in_CXYZ_to_npy_eigen_list_in_CXYZ",
    "save_whole_eigen_list_in_CXYZ_to_hdf5_eigen_list_in_CXYZ",
    "get_local_laplace_eigen_list_in_Cxyz_from_local_laplace_eigen_in_ECxyz",
    "get_local_laplace_eigen_in_ECxyz_from_local_laplace_eigen_list_in_Cxyz",
    "get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t",
    "get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t",
    "get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color",
    "get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color",
    "get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype",
    "get_whole_laplace_eigen_source_in_SCXYZT_from_whole_laplace_eigen_in_CXYZ_and_spin_time",
    "get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V",
    "get_fermion_in_SCXYZT_from_spin_basis_transformed_fermion_in_SCXYZT_and_V",
    "get_momentum_modes_in_pxyz_from_Q2",
    "get_momentum_phase_in_zyx_from_pxyz_and_lat_size",
    "get_gamma_matrix_in_SS_from_gamma_index",
    "get_boundary_phase_in_xyzt_from_t_boundary",
    "get_boundary_phase_word_from_boundary_phase",
    "get_sha256_from_file",
    "get_norm2_in_SCXYZT_from_fermion_in_SCXYZT",
    "get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT",
    "get_whole_perambulator_in_SSEN_from_npy_whole_perambulator_in_SSEN",
    "get_whole_perambulator_in_SSEN_from_hdf5_whole_perambulator_in_SSEN",
    "get_whole_perambulator_in_TSSEE_from_npy_whole_perambulator_in_TSSEE",
    "get_whole_perambulator_in_TSSEE_from_hdf5_whole_perambulator_in_TSSEE",
    "get_whole_propagator_in_12SCXYZT_from_npy_whole_propagator_in_12SCXYZT",
    "get_whole_propagator_in_12SCXYZT_from_hdf5_whole_propagator_in_12SCXYZT",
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


def _coord4(values: Sequence[int], name: str) -> tuple[int, int, int, int]:
    """Validate a four-axis grid coordinate (nonnegative, zero allowed)."""
    try:
        result = tuple(int(value) for value in values)
    except TypeError as exc:
        raise TypeError(f"{name} must be a four-integer sequence") from exc
    if len(result) != 4:
        raise ValueError(f"{name} must contain four coordinates, got {result}")
    if any(value < 0 for value in result):
        raise ValueError(f"{name} coordinates must be nonnegative, got {result}")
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
        coord = _coord4(grid_coord, "grid_coord")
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
            if values[3] <= 0:
                raise ValueError(
                    "grid_size[3] must be positive, got "
                    f"{values}")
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
        from pyqcu.tools._lime import (
            lime_metadata, read_lime_gauge_slab)
        metadata = lime_metadata(path)
        dims = tuple(int(v) for v in metadata.get("lattice_xyzt", ()))
        if len(dims) != 4:
            raise ValueError(
                f"LIME metadata lattice_xyzt is invalid: {dims}")
        if whole_lat_size is None:
            whole_lat_size = dims
        whole_lat, _grid, local_shape, starts, _coord, _active = _geometry(
            whole_lat_size, grid_size, rank=rank, grid_coord=grid_coord,
            comm=comm)
        if tuple(whole_lat) != dims:
            raise ValueError(
                f"whole_lat_size {whole_lat} does not match LIME lattice "
                f"{dims}")
        x0, y0, z0, t0 = starts
        lx, ly, lz, lt = local_shape
        qdp_local = read_lime_gauge_slab(
            path, starts, (lx, ly, lz, lt))  # [dir,lt,lz,ly,lx,3,3]
        from pyqcu import tools as _tools
        return _tools.qdp_gauge_to_qcu(qdp_local)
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
    """Return the number of ranks in an MPI communicator (0 for None)."""
    if comm is None:
        return 0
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
        first_is_torch = _is_torch(items[0])
        first_device = items[0].device if first_is_torch else None
        for index, item in enumerate(items[1:], start=1):
            shape = tuple(int(v) for v in item.shape[-4:])
            if shape != local_shape:
                raise ValueError(
                    f"{kind}[{index}] local shape {shape} != {local_shape}")
            if _is_torch(item) != first_is_torch:
                raise TypeError(
                    f"{kind}[{index}] must not mix Torch and NumPy entries")
            item_device = item.device if first_is_torch else None
            if str(item.dtype) != str(items[0].dtype) or item_device != first_device:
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
        if path.suffix.lower() == ".npy":
            # Memory-map so a global eigenvector file can be sliced to this
            # rank's spatial block without copying the full lattice.
            return np.load(path, mmap_mode="r", allow_pickle=False)
        loaded = np.load(path, allow_pickle=False)
        if "data" in loaded:
            return np.asarray(loaded["data"])
        keys = list(loaded.keys())
        if len(keys) != 1:
            raise ValueError(
                f"npz {path} has multiple keys {keys}; pass a single array")
        return np.asarray(loaded[keys[0]])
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
            c_first = True   # [N, C, Z, Y, X]
            source_xyz = (shape[4], shape[3], shape[2])
        elif shape[-1] == 3:
            c_first = False  # [N, Z, Y, X, C]
            source_xyz = (shape[3], shape[2], shape[1])
        else:
            raise ValueError(
                "npy_laplace_eigen_list_in_CZYX must be [C,Z,Y,X] or "
                f"[Z,Y,X,C] (or a stacked [N,...] array), got {shape}")
        whole, local, starts = _spatial_geometry(
            whole_lat_size, grid_size, source_xyz, rank=rank,
            grid_coord=grid_coord, comm=comm)
        xs, ys, zs = starts
        lx, ly, lz = local
        if c_first:
            # Slice before any transpose: path inputs are memmapped global
            # files; only this rank's local spatial block is copied.
            selected = _contiguous(
                value[:, :, zs:zs + lz, ys:ys + ly, xs:xs + lx])
            local_qdp = _transpose(selected, (0, 2, 3, 4, 1))
        else:
            local_qdp = _contiguous(
                value[:, zs:zs + lz, ys:ys + ly, xs:xs + lx, :])
        from pyqcu import tools as _tools
        if _is_torch(local_qdp):
            converted = np.stack([
                _tools.qdp_eigenvector_to_qcu(
                    local_qdp[index].detach().cpu().numpy())
                for index in range(local_qdp.shape[0])])
            result = _torch_module().from_numpy(
                np.ascontiguousarray(converted)).to(
                    device=local_qdp.device, dtype=local_qdp.dtype)
        else:
            result = np.ascontiguousarray(np.stack([
                _tools.qdp_eigenvector_to_qcu(local_qdp[index])
                for index in range(local_qdp.shape[0])]))
    elif ndim == 4:
        shape = tuple(int(v) for v in value.shape)
        if shape[0] == 3:
            c_first = True   # [C, Z, Y, X]
            source_xyz = (shape[3], shape[2], shape[1])
        elif shape[-1] == 3:
            c_first = False  # [Z, Y, X, C]
            source_xyz = (shape[2], shape[1], shape[0])
        else:
            raise ValueError(
                "npy_laplace_eigen_list_in_CZYX must be [C,Z,Y,X] or "
                f"[Z,Y,X,C] (or a stacked [N,...] array), got {shape}")
        whole, local, starts = _spatial_geometry(
            whole_lat_size, grid_size, source_xyz, rank=rank,
            grid_coord=grid_coord, comm=comm)
        xs, ys, zs = starts
        lx, ly, lz = local
        if c_first:
            selected = _contiguous(
                value[:, zs:zs + lz, ys:ys + ly, xs:xs + lx])
            local_qdp = _transpose(selected, (1, 2, 3, 0))  # [lz,ly,lx,C]
        else:
            local_qdp = _contiguous(
                value[zs:zs + lz, ys:ys + ly, xs:xs + lx, :])
        from pyqcu import tools as _tools
        if _is_torch(local_qdp):
            converted = _tools.qdp_eigenvector_to_qcu(
                local_qdp.detach().cpu().numpy())
            result = _torch_module().from_numpy(
                np.ascontiguousarray(converted)).to(
                    device=local_qdp.device, dtype=local_qdp.dtype)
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
    reduced by :func:`get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN`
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


def get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN(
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


def _atomic_write_h5(path: Path, array: np.ndarray, *,
                     layout: str = "[spin,spin,eigen,source]") -> None:
    import os
    import uuid
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with h5py.File(temporary, "w") as handle:
            handle.create_dataset("data", data=np.ascontiguousarray(array))
            handle.attrs["format"] = "pyqcu.perambulator.v1"
            handle.attrs["layout"] = layout
            handle.attrs["dtype"] = str(array.dtype)
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def save_local_perambulator_in_SSEN_to_npy_whole_perambulator_in_SSEN(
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
    global_array = get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN(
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


def save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN(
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
    global_array = get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN(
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


# ---------------------------------------------------------------------------
# refer/sush full distillation perambulator (TSSEE)
# ---------------------------------------------------------------------------
# The SSEN helper above is the single-source-time/single-sink-time partial
# contraction used by ``perambulator_case.py``.  ``refer/sush/runs`` writes a
# complete per-source-time file with layout
# ``[T_sink, spin_out, spin_in, eigen_sink, eigen_source]``: every eigenvector
# source at one source time is solved (spin-diagonal four-spin RHS), then the
# solutions are contracted with *all* sink eigenvectors at *every* sink time
# slice.  The helpers below implement that full SST form and are intentionally
# separate from both SSEN and the refer/huzc 12SC point-source propagator.

def _normalize_tSSEE_eigens(
        local_laplace_eigen_list_in_Cxyz: Any,
        *,
        local_t: int,
        spatial_shape: tuple[int, int, int],
        torch_module: Any = None,
        device: Any = None,
        dtype: Any = None,
) -> Any:
    """Normalize local sink eigenvectors to ``[Ne, C, x, y, z]``."""
    if torch_module is not None and _is_torch(local_laplace_eigen_list_in_Cxyz):
        eigs = _normalize_local_eigens(
            local_laplace_eigen_list_in_Cxyz,
            torch_module=torch_module, device=device, dtype=dtype)
    else:
        eigs = _normalize_local_eigens(
            local_laplace_eigen_list_in_Cxyz,
            torch_module=torch_module, device=device, dtype=dtype)
    if not eigs:
        raise ValueError(
            f"local_laplace_eigen_list_in_Cxyz[{local_t}] must be non-empty")
    lx, ly, lz = spatial_shape
    for index, eig in enumerate(eigs):
        shape = tuple(int(v) for v in eig.shape)
        if shape != (3, lx, ly, lz):
            raise ValueError(
                f"local_laplace_eigen_list_in_Cxyz[{local_t}][{index}] "
                f"must be [3,{lx},{ly},{lz}], got {shape}")
    if torch_module is not None:
        return torch_module.stack(list(eigs), dim=0).contiguous()
    return np.ascontiguousarray(np.stack(eigs, axis=0))


def _stack_local_tSSEE_eigens(
        local_laplace_eigen_list_in_Cxyz: Any,
        *,
        local_t: int,
        spatial_shape: tuple[int, int, int],
        torch_module: Any = None,
        device: Any = None,
        dtype: Any = None,
) -> Any:
    """Return per-local-time sink eigenvectors as ``[t, Ne, C, x, y, z]``."""
    if not isinstance(local_laplace_eigen_list_in_Cxyz, (list, tuple)):
        loaded = _load_eigen_source(local_laplace_eigen_list_in_Cxyz)
        is_array = _is_torch(loaded) or isinstance(loaded, np.ndarray)
        if is_array and int(getattr(loaded, "ndim", 0)) == 6:
            shape = tuple(int(v) for v in loaded.shape)
            lx, ly, lz = spatial_shape
            if shape[0] != local_t or shape[2:] != (3, lx, ly, lz):
                raise ValueError(
                    "stacked local eigenvectors must be "
                    f"[{local_t},Ne,3,{lx},{ly},{lz}], got {shape}")
            if torch_module is not None:
                if _is_torch(loaded):
                    value = loaded.to(device=device, dtype=dtype)
                else:
                    value = torch_module.from_numpy(
                        np.ascontiguousarray(loaded)).to(
                            device=device, dtype=dtype)
                return value.contiguous()
            arr = _as_complex_numpy(loaded, "local_laplace_eigen_list_in_Cxyz")
            return np.ascontiguousarray(arr.astype(dtype, copy=False))
        if isinstance(loaded, (list, tuple)):
            items = list(loaded)
        else:
            raise ValueError(
                "local_laplace_eigen_list_in_Cxyz must be a per-time list "
                f"of length {local_t} or a stacked [t,Ne,3,x,y,z] array")
    else:
        items = list(local_laplace_eigen_list_in_Cxyz)
    if len(items) != local_t:
        raise ValueError(
            f"local_laplace_eigen_list_in_Cxyz must contain {local_t} "
            f"time-slice entries, got {len(items)}")
    by_time = [
        _normalize_tSSEE_eigens(
            item, local_t=t, spatial_shape=spatial_shape,
            torch_module=torch_module, device=device, dtype=dtype)
        for t, item in enumerate(items)
    ]
    ne = int(by_time[0].shape[0])
    for t, value in enumerate(by_time[1:], start=1):
        if int(value.shape[0]) != ne:
            raise ValueError(
                "all local time slices must have the same sink eigen count; "
                f"t=0 has {ne}, t={t} has {int(value.shape[0])}")
    if torch_module is not None:
        return torch_module.stack(by_time, dim=0).contiguous()
    return np.ascontiguousarray(np.stack(by_time, axis=0))


def get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt(
        local_fermion_out_list_in_SCxyzt: Any,
        local_laplace_eigen_list_in_Cxyz: Any,
        *,
        spin_count: int = 4,
        color_count: int = 3) -> Any:
    """Contract local fermion outputs into the full refer/sush perambulator.

    Layout is local ``tSSEE`` = ``[t_local, spin_out, spin_in, eigen_sink,
    eigen_source]`` and the corresponding global form is ``TSSEE`` =
    ``[T, spin_out, spin_in, eigen_sink, eigen_source]``.  This is the
    complete ``refer/sush/runs`` perambulator: all eigenvector sink
    projections are retained at every time slice.

    Parameters
    ----------
    local_fermion_out_list_in_SCxyzt
        List/tuple of ``[spin_out=4, color=3, x, y, z, t]`` local solution
        fields ordered ``(source_eigen, spin_in_slot)`` with the source spin
        slot fastest.  Each group of ``spin_count`` fields is the four-spin
        spin-diagonal RHS solution for one source eigenvector at the fixed
        source time.  The list length is ``ne_source * spin_count``.
    local_laplace_eigen_list_in_Cxyz
        Sink eigenvectors for every local time slice.  Pass a list/tuple of
        length ``t_local`` whose item ``t`` is a list/stacked array of local
        ``[C=3, x, y, z]`` vectors (or a single vector), or one stacked local
        ``[t_local, Ne_sink, 3, x, y, z]`` array/tensor.

    The contraction is
    ``P[t, i, j, k, s] = sum_{x,y,z,c} conj(phi_k(t,c,x,y,z)) *
    solution[s, j][i, c, x, y, z, t]``, where ``i`` is the solution field
    spin, ``j`` is the source spin slot, ``k`` is the sink eigen index and
    ``s`` is the source eigen index.  Torch inputs run on their device and
    return Torch; NumPy inputs return NumPy.  The result is a local spatial
    partial contraction; reduce/gather with
    :func:`get_whole_perambulator_in_TSSEE_from_local_perambulator_in_tSSEE`.
    """
    if not isinstance(local_fermion_out_list_in_SCxyzt, (list, tuple)):
        raise TypeError(
            "local_fermion_out_list_in_SCxyzt must be a list/tuple of "
            "[4,3,x,y,z,t] solution fields")
    if isinstance(spin_count, bool) or int(spin_count) != 4:
        raise ValueError("refer/sush perambulator requires spin_count=4")
    if isinstance(color_count, bool) or int(color_count) != 3:
        raise ValueError("refer/sush perambulator requires color_count=3")
    spin_count = int(spin_count)
    color_count = int(color_count)
    fields = list(local_fermion_out_list_in_SCxyzt)
    if not fields or len(fields) % spin_count:
        raise ValueError(
            "local_fermion_out_list_in_SCxyzt length must be a positive "
            f"multiple of spin_count={spin_count}, got {len(fields)}")
    ne_source = len(fields) // spin_count
    use_torch = any(_is_torch(field) for field in fields)
    torch_module = _torch_module() if use_torch else None
    device = None
    any_c128 = False
    local_shape = None
    for index, field in enumerate(fields):
        label = f"local_fermion_out_list_in_SCxyzt[{index}]"
        _complex_array(field, label)
        if int(getattr(field, "ndim", -1)) != 6:
            raise ValueError(
                f"{label} must be [4,3,x,y,z,t], got {tuple(field.shape)}")
        shape = tuple(int(v) for v in field.shape)
        if shape[:2] != (spin_count, color_count):
            raise ValueError(
                f"{label} must start with [{spin_count},{color_count}], "
                f"got {shape}")
        if local_shape is None:
            local_shape = shape[2:]
        elif shape[2:] != local_shape:
            raise ValueError(
                f"{label} local shape {shape[2:]} != {local_shape}")
        if use_torch and _is_torch(field):
            if device is None:
                device = field.device
            elif field.device != device:
                raise ValueError(
                    "all torch fermion outputs must be on the same device")
        if str(field.dtype) in ("torch.complex128",
                                "complex128"):
            any_c128 = True
    lx, ly, lz, local_t = local_shape
    if use_torch and device is None:
        for field in fields:
            if _is_torch(field):
                device = field.device
                break
    if use_torch and device is None:
        device = torch_module.device("cpu")
    dtype = ((torch_module.complex128 if any_c128 else torch_module.complex64)
             if use_torch else
             (np.complex128 if any_c128 else np.complex64))
    converted_fields: list[Any] = []
    for index, field in enumerate(fields):
        label = f"local_fermion_out_list_in_SCxyzt[{index}]"
        if use_torch:
            if _is_torch(field):
                value = field.to(device=device, dtype=dtype)
            else:
                value = torch_module.from_numpy(
                    np.ascontiguousarray(field)).to(
                        device=device, dtype=dtype)
            converted_fields.append(value.contiguous())
        else:
            if _is_torch(field):
                raise TypeError(
                    "local_fermion_out_list_in_SCxyzt must not mix Torch and "
                    f"NumPy fields (index {index})")
            converted_fields.append(
                np.ascontiguousarray(field, dtype=dtype))
    eigs = _stack_local_tSSEE_eigens(
        local_laplace_eigen_list_in_Cxyz, local_t=local_t,
        spatial_shape=(lx, ly, lz), torch_module=torch_module,
        device=device, dtype=dtype)
    ne_sink = int(eigs.shape[1])
    if use_torch:
        eig_conj = torch_module.conj(eigs).contiguous()  # [t,K,C,x,y,z]
        out = torch_module.zeros(
            (local_t, spin_count, spin_count, ne_sink, ne_source),
            dtype=dtype, device=device)
        for source in range(ne_source):
            sol = torch_module.stack(
                [converted_fields[source * spin_count + slot]
                 for slot in range(spin_count)], dim=0)
            # sol: [j=spin_in, i=spin_out, c, x, y, z, t]
            chunk = torch_module.einsum(
                "tkcxyz,jicxyzt->tijk", eig_conj, sol)
            out[:, :, :, :, source] = chunk
        return out.contiguous()
    eig_conj = np.ascontiguousarray(np.conj(eigs))
    out = np.zeros(
        (local_t, spin_count, spin_count, ne_sink, ne_source),
        dtype=dtype)
    for source in range(ne_source):
        sol = np.stack(
            [converted_fields[source * spin_count + slot]
             for slot in range(spin_count)], axis=0)
        chunk = np.einsum("tkcxyz,jicxyzt->tijk", eig_conj, sol,
                          optimize=True)
        out[:, :, :, :, source] = chunk
    return np.ascontiguousarray(out)


def get_whole_perambulator_in_TSSEE_from_local_perambulator_in_tSSEE(
        local_perambulator_in_tSSEE: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None,
        root: int = 0,
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> Any:
    """Gather/reduce local ``tSSEE`` perambulators into global ``TSSEE``.

    The local tensor is ``[t_local, spin_out, spin_in, eigen_sink,
    eigen_source]``.  Spatial ranks contribute partial contractions of the
    same sink time slice and are summed; t-split ranks contribute disjoint
    sink-time blocks which are gathered into ``[T, spin_out, spin_in,
    eigen_sink, eigen_source]`` on ``root``.  Non-root ranks return ``None``.
    """
    _complex_array(local_perambulator_in_tSSEE,
                   "local_perambulator_in_tSSEE")
    if int(getattr(local_perambulator_in_tSSEE, "ndim", -1)) != 5:
        raise ValueError(
            "local_perambulator_in_tSSEE must be "
            "[t,spin,spin,eigen_sink,eigen_source], got "
            f"{tuple(local_perambulator_in_tSSEE.shape)}")
    shape = tuple(int(v) for v in local_perambulator_in_tSSEE.shape)
    local_t, spin_out, spin_in, ne_sink, ne_source = shape
    if spin_out != spin_in:
        raise ValueError(
            f"spin_out {spin_out} must equal spin_in {spin_in}")
    was_torch = _is_torch(local_perambulator_in_tSSEE)
    device = local_perambulator_in_tSSEE.device if was_torch else None
    local_np = _as_complex_numpy(
        local_perambulator_in_tSSEE, "local_perambulator_in_tSSEE")
    if local_np.dtype != np.complex128:
        local_np = local_np.astype(np.complex128, copy=False)
    local_np = np.ascontiguousarray(local_np)
    active, rank_value, size = _mpi_state(comm)
    if grid_size is None:
        if active is not None and size > 1:
            from pyqcu import tools
            grid = _tuple4(tools.give_grid_size(), "grid_size")
        else:
            grid = (1, 1, 1, 1)
    else:
        grid = _tuple4(grid_size, "grid_size")
    if grid_coord is not None:
        coord = _coord4(grid_coord, "grid_coord")
        if any(coord[axis] >= grid[axis] for axis in range(4)):
            raise ValueError(f"grid_coord {coord} is outside grid {grid}")
    else:
        rank_for_coord = rank_value if rank is None else int(rank)
        if rank_for_coord < 0 or rank_for_coord >= math.prod(grid):
            raise ValueError(
                f"rank {rank_for_coord} is outside process grid {grid}")
        coord = tuple(int(v) for v in np.unravel_index(
            rank_for_coord, grid, order="C"))
    if whole_lat_size is not None:
        whole = _tuple4(whole_lat_size, "whole_lat_size")
        if whole[3] % grid[3]:
            raise ValueError(
                f"whole_lat_size {whole} is not divisible by grid {grid}")
        if local_t != whole[3] // grid[3]:
            raise ValueError(
                f"local time extent {local_t} != whole_t/grid_t "
                f"{whole[3] // grid[3]}")
        global_t = whole[3]
    else:
        global_t = local_t * grid[3]
    if active is not None and size > 1:
        if size != math.prod(grid):
            raise ValueError(
                f"grid_size {grid} contains {math.prod(grid)} ranks but "
                f"communicator has {size}")
        shapes = active.allgather(shape)
        if len(set(shapes)) != 1:
            raise ValueError(
                "all ranks must have the same local tSSEE shape, got "
                f"{shapes}")
        dtypes = active.allgather(str(local_np.dtype))
        if len(set(dtypes)) != 1:
            raise ValueError(
                "all ranks must have the same tSSEE dtype, got "
                f"{dtypes}")
        raw = local_np.view(np.uint8).reshape(-1)
        recv = (np.empty(size * raw.size, dtype=np.uint8)
                if rank_value == root else None)
        active.Gatherv(raw, recv, root=root)
        if rank_value != root:
            return None
        blocks = recv.view(np.complex128).reshape((size,) + shape)
        global_array = np.zeros(
            (global_t, spin_out, spin_in, ne_sink, ne_source),
            dtype=np.complex128)
        for source_rank in range(size):
            source_coord = tuple(int(v) for v in np.unravel_index(
                source_rank, grid, order="C"))
            t0 = source_coord[3] * local_t
            global_array[t0:t0 + local_t] += blocks[source_rank]
    else:
        if rank_value != root:
            return None
        global_array = np.ascontiguousarray(local_np.copy())
        if global_t != local_t:
            raise ValueError(
                f"global T {global_t} != local T {local_t} without MPI")
    if was_torch:
        torch = _torch_module()
        return torch.from_numpy(global_array).to(
            device=device, dtype=torch.complex128)
    return global_array


def save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE(
        local_perambulator_in_tSSEE: Any,
        output_path: str | os.PathLike[str],
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None,
        root: int = 0,
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> str | None:
    """Gather/reduce local ``tSSEE`` perambulators and atomically write ``.npy``.

    Root writes one global ``[T,spin,spin,eigen_sink,eigen_source]`` array.
    """
    path = Path(output_path).expanduser()
    global_array = get_whole_perambulator_in_TSSEE_from_local_perambulator_in_tSSEE(
        local_perambulator_in_tSSEE, whole_lat_size=whole_lat_size,
        grid_size=grid_size, comm=comm, root=root, rank=rank,
        grid_coord=grid_coord)
    active, rank_value, _size = _mpi_state(comm)
    if global_array is not None:
        _atomic_write_npy(
            path, _as_complex_numpy(global_array, "whole_perambulator"))
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


def save_local_perambulator_in_tSSEE_to_hdf5_whole_perambulator_in_TSSEE(
        local_perambulator_in_tSSEE: Any,
        output_path: str | os.PathLike[str],
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None,
        root: int = 0,
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> str | None:
    """Gather/reduce local ``tSSEE`` perambulators and atomically write HDF5.

    Dataset ``data`` is the global ``[T,spin,spin,eigen_sink,eigen_source]``
    array with ``pyqcu.perambulator.v1`` attributes.
    """
    path = Path(output_path).expanduser()
    global_array = get_whole_perambulator_in_TSSEE_from_local_perambulator_in_tSSEE(
        local_perambulator_in_tSSEE, whole_lat_size=whole_lat_size,
        grid_size=grid_size, comm=comm, root=root, rank=rank,
        grid_coord=grid_coord)
    active, rank_value, _size = _mpi_state(comm)
    if global_array is not None:
        _atomic_write_h5(
            path, _as_complex_numpy(global_array, "whole_perambulator"),
            layout="[T,spin,spin,eigen_sink,eigen_source]")
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


# ---------------------------------------------------------------------------
# refer/huzc point-source full propagator (12SC), distinct from the SSEN
# refer/sush distillation perambulator above.
# ---------------------------------------------------------------------------

def _validate_propagator_local(value: Any, name: str) -> tuple[int, int, int, int]:
    _complex_array(value, name)
    if int(getattr(value, "ndim", -1)) != 7:
        raise ValueError(
            f"{name} must be [12,spin=4,color=3,x,y,z,t] (7 axes), got "
            f"{tuple(getattr(value, 'shape', ()))}")
    shape = tuple(int(v) for v in value.shape)
    if shape[:3] != (12, 4, 3):
        raise ValueError(
            f"{name} must start with [12,4,3] (source spin-color, sink "
            f"spin, sink color), got {shape}")
    return shape[-4:]  # type: ignore[return-value]


def get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt(
        local_fermion_out_list_in_SCxyzt: Any,
        *,
        spin_count: int = 4,
        color_count: int = 3,
        source_components: int | None = None) -> Any:
    """Stack the 12 point-source solutions into a local ``12SCxyzt`` propagator.

    This is the ``refer/huzc`` point-source ``prop`` form (``core.invert(...,
    source_type="point")``), **not** the ``refer/sush`` distillation
    perambulator: the list has one rank-local ``[S,C,x,y,z,t]`` solution per
    source spin-color component, ordered row-major as
    ``source = spin_source * color_count + color_source``.  The result is
    ``[source=12, spin_sink=4, color_sink=3, x, y, z, t]`` (``12SCxyzt``),
    preserving Torch device/dtype or NumPy.  No momentum/gamma contraction or
    eigenvector projection is performed.
    """
    if isinstance(spin_count, bool) or int(spin_count) != 4:
        raise ValueError("12SC propagator requires spin_count=4")
    if isinstance(color_count, bool) or int(color_count) != 3:
        raise ValueError("12SC propagator requires color_count=3")
    spin_count = int(spin_count)
    color_count = int(color_count)
    expected_components = spin_count * color_count
    if source_components is None:
        source_components = expected_components
    if int(source_components) != expected_components:
        raise ValueError(
            "source_components must equal spin_count*color_count = "
            f"{expected_components}, got {source_components}")
    if not isinstance(local_fermion_out_list_in_SCxyzt, (list, tuple)):
        raise TypeError(
            "local_fermion_out_list_in_SCxyzt must be a list/tuple of "
            "[S,C,x,y,z,t] fields")
    items = list(local_fermion_out_list_in_SCxyzt)
    if len(items) != expected_components:
        raise ValueError(
            f"local_fermion_out_list_in_SCxyzt must contain exactly "
            f"{expected_components} point-source solutions, got {len(items)}")
    first_torch = _is_torch(items[0])
    for index, item in enumerate(items):
        if _is_torch(item) != first_torch:
            raise TypeError(
                "local_fermion_out_list_in_SCxyzt must not mix Torch and "
                f"NumPy fields (index {index})")
        _complex_array(item, f"local_fermion_out_list_in_SCxyzt[{index}]")
        if int(getattr(item, "ndim", -1)) != 6:
            raise ValueError(
                f"local_fermion_out_list_in_SCxyzt[{index}] must be "
                f"[4,3,x,y,z,t], got {tuple(item.shape)}")
        if tuple(int(v) for v in item.shape[:2]) != (spin_count, color_count):
            raise ValueError(
                f"local_fermion_out_list_in_SCxyzt[{index}] must start with "
                f"[{spin_count},{color_count}], got {tuple(item.shape)}")
    local_shape = tuple(int(v) for v in items[0].shape[-4:])
    dtype = items[0].dtype
    if first_torch:
        device = items[0].device
        for index, item in enumerate(items):
            if tuple(int(v) for v in item.shape[-4:]) != local_shape:
                raise ValueError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] spatial "
                    f"shape {tuple(item.shape[-4:])} != {local_shape}")
            if item.dtype != dtype or item.device != device:
                raise TypeError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must match "
                    "dtype/device of item 0")
        torch = _torch_module()
        return torch.stack([item.contiguous() for item in items], dim=0).contiguous()
    for index, item in enumerate(items):
        if tuple(int(v) for v in item.shape[-4:]) != local_shape:
            raise ValueError(
                f"local_fermion_out_list_in_SCxyzt[{index}] spatial shape "
                f"{tuple(item.shape[-4:])} != {local_shape}")
        if np.dtype(item.dtype) != np.dtype(dtype):
            raise TypeError(
                f"local_fermion_out_list_in_SCxyzt[{index}] dtype differs "
                "from item 0")
    return np.ascontiguousarray(
        np.stack([np.ascontiguousarray(item) for item in items], axis=0))


def get_whole_propagator_in_12SCXYZT_from_local_propagator_in_12SCxyzt(
        local_propagator_in_12SCxyzt: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None,
        root: int = 0,
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> Any:
    """Gather rank-local ``12SCxyzt`` propagators into global ``12SCXYZT``.

    Each rank contributes its spatial/time block; the root rank receives the
    global array ``[12,spin,color,X,Y,Z,T]`` (Torch/NumPy preserving input
    type/device), non-root ranks return ``None``.  This is the ``refer/huzc``
    point-source propagator form, not the ``SSEN`` distillation perambulator.
    """
    local_shape = _validate_propagator_local(
        local_propagator_in_12SCxyzt, "local_propagator_in_12SCxyzt")
    active_tmp, _rank_tmp, size_tmp = _mpi_state(comm)
    if whole_lat_size is None:
        if grid_size is None:
            if active_tmp is not None and size_tmp > 1:
                from pyqcu import tools
                grid_tmp = _tuple4(tools.give_grid_size(), "grid_size")
            else:
                grid_tmp = (1, 1, 1, 1)
        else:
            grid_tmp = _tuple4(grid_size, "grid_size")
        whole_lat_size = tuple(
            local_shape[axis] * grid_tmp[axis] for axis in range(4))
    whole, grid, local_shape, _starts, coord, active = _geometry(
        whole_lat_size, grid_size, rank=rank, grid_coord=grid_coord, comm=comm)
    return _gather_block_one(
        local_propagator_in_12SCxyzt, prefix=(12, 4, 3), whole=whole,
        grid=grid, local_shape=local_shape, coord=coord, active=active,
        root=root, label="local_propagator_in_12SCxyzt")


def _atomic_write_h5_propagator(path: Path, array: np.ndarray) -> None:
    import os
    import uuid
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with h5py.File(temporary, "w") as handle:
            handle.create_dataset("data", data=np.ascontiguousarray(array))
            handle.attrs["format"] = "pyqcu.propagator.v1"
            handle.attrs["layout"] = "[source_component,spin,color,x,y,z,t]"
            handle.attrs["dtype"] = str(array.dtype)
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT(
        local_propagator_in_12SCxyzt: Any,
        output_path: str | os.PathLike[str],
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None,
        root: int = 0,
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> str | None:
    """Gather local ``12SCxyzt`` propagators and atomically write one global ``.npy``.

    All ranks participate in the gather; only ``root`` writes and returns the
    path.  The output shape is ``[12,4,3,X,Y,Z,T]``.
    """
    path = Path(output_path).expanduser()
    global_array = get_whole_propagator_in_12SCXYZT_from_local_propagator_in_12SCxyzt(
        local_propagator_in_12SCxyzt, whole_lat_size=whole_lat_size,
        grid_size=grid_size, comm=comm, root=root, rank=rank,
        grid_coord=grid_coord)
    active, rank_value, _size = _mpi_state(comm)
    if global_array is not None:
        _atomic_write_npy(
            path, _as_complex_numpy(global_array, "whole_propagator"))
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


def save_local_propagator_in_12SCxyzt_to_hdf5_whole_propagator_in_12SCXYZT(
        local_propagator_in_12SCxyzt: Any,
        output_path: str | os.PathLike[str],
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None,
        root: int = 0,
        *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> str | None:
    """Gather local ``12SCxyzt`` propagators and atomically write global HDF5.

    Dataset ``data`` holds ``[12,4,3,X,Y,Z,T]``; attributes record
    ``pyqcu.propagator.v1`` and the canonical layout.  Only ``root`` writes.
    """
    path = Path(output_path).expanduser()
    global_array = get_whole_propagator_in_12SCXYZT_from_local_propagator_in_12SCxyzt(
        local_propagator_in_12SCxyzt, whole_lat_size=whole_lat_size,
        grid_size=grid_size, comm=comm, root=root, rank=rank,
        grid_coord=grid_coord)
    active, rank_value, _size = _mpi_state(comm)
    if global_array is not None:
        _atomic_write_h5_propagator(
            path, _as_complex_numpy(global_array, "whole_propagator"))
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


# ---------------------------------------------------------------------------
# Extended reusable production helpers (root shortcuts)
# ---------------------------------------------------------------------------
# The helpers below follow the same rules as the original block above:
# every name states the input/output layout explicitly (``_in_<layout>``),
# they never call into the non-shipped testing package or CuPy, they preserve NumPy/Torch
# container type and device where applicable, and every writer is atomic.  The
# conventions come from the historical production scripts in
# ``refer/sush``, ``refer/huzc`` (``unified_solver_common.py``,
# ``compare_solutions.py``, ``make_point_source.py``,
# ``make_laplace_eigen_source.py``) and the QUDA comparison runners.

def _validate_whole_gauge(value: Any, name: str) -> tuple[int, int, int, int]:
    _complex_array(value, name)
    if int(getattr(value, "ndim", -1)) != 7:
        raise ValueError(
            f"{name} must be [C=3,C=3,D=4,X,Y,Z,T] (7 axes), got "
            f"{tuple(getattr(value, 'shape', ()))}")
    shape = tuple(int(v) for v in value.shape)
    if shape[:3] != (3, 3, 4):
        raise ValueError(f"{name} must start with [3,3,4], got {shape}")
    if any(v <= 0 for v in shape[3:]):
        raise ValueError(f"{name} lattice extents must be positive: {shape[3:]}")
    return shape[3:]  # type: ignore[return-value]


def _validate_whole_fermion(value: Any, name: str) -> tuple[int, int, int, int]:
    _complex_array(value, name)
    if int(getattr(value, "ndim", -1)) != 6:
        raise ValueError(
            f"{name} must be [S=4,C=3,X,Y,Z,T] (6 axes), got "
            f"{tuple(getattr(value, 'shape', ()))}")
    shape = tuple(int(v) for v in value.shape)
    if shape[:2] != (4, 3):
        raise ValueError(f"{name} must start with [4,3], got {shape}")
    if any(v <= 0 for v in shape[2:]):
        raise ValueError(f"{name} lattice extents must be positive: {shape[2:]}")
    return shape[2:]  # type: ignore[return-value]


def _atomic_write_h5_data(path: Path, array: np.ndarray, *,
                          dataset: str = "data",
                          attrs: dict[str, Any] | None = None) -> None:
    import os
    import uuid
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with h5py.File(temporary, "w") as handle:
            handle.create_dataset(dataset, data=np.ascontiguousarray(array))
            for key, value in (attrs or {}).items():
                if value is not None:
                    handle.attrs[str(key)] = value
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _read_npy_array(path_value: Any, name: str) -> np.ndarray:
    path = Path(path_value).expanduser()
    if path.suffix.lower() != ".npy":
        raise ValueError(f"{name} expects a .npy file, got {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")
    return np.asarray(np.load(path, allow_pickle=False))


def _read_h5_array(path_value: Any, name: str, *,
                   dataset: str = "data") -> np.ndarray:
    path = Path(path_value).expanduser()
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(f"{name} expects an .h5/.hdf5 file, got {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")
    import h5py
    with h5py.File(path, "r") as handle:
        key = dataset if dataset in handle else "data"
        if key not in handle:
            raise KeyError(
                f"{name} file {path} has no dataset {dataset!r} or 'data'")
        return np.asarray(handle[key][...])


# ---------------------------------------------------------------------------
# Geometry / rank helpers
# ---------------------------------------------------------------------------

def get_rank_coord_in_xyzt_from_rank(
        rank: int, grid_size: Sequence[int]) -> tuple[int, int, int, int]:
    """Return the C-order 4D process coordinate of an MPI ``rank``."""
    grid = _tuple4(grid_size, "grid_size")
    if isinstance(rank, bool) or int(rank) != rank:
        raise TypeError(f"rank must be an integer, got {rank!r}")
    value = int(rank)
    if value < 0 or value >= math.prod(grid):
        raise ValueError(f"rank {value} is outside grid_size {grid}")
    return tuple(int(v) for v in np.unravel_index(
        value, grid, order="C"))  # type: ignore[return-value]


def get_rank_from_grid_coord_in_xyzt(
        grid_coord: Sequence[int], grid_size: Sequence[int]) -> int:
    """Return the MPI rank of a C-order 4D process coordinate."""
    grid = _tuple4(grid_size, "grid_size")
    coord = _coord4(grid_coord, "grid_coord")
    if any(coord[axis] >= grid[axis] for axis in range(4)):
        raise ValueError(f"grid_coord {coord} is outside grid_size {grid}")
    return int(np.ravel_multi_index(coord, grid, order="C"))


def get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size(
        whole_lat_size: Sequence[int],
        grid_size: Sequence[int] | tuple[int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Return rank-local extents ``whole // grid`` after divisibility checks."""
    whole = _tuple4(whole_lat_size, "whole_lat_size")
    grid = _tuple4(grid_size if grid_size is not None else (1, 1, 1, 1),
                   "grid_size")
    for axis in range(4):
        if whole[axis] % grid[axis]:
            raise ValueError(
                f"whole_lat_size {whole} is not divisible by grid_size {grid}")
    return tuple(whole[axis] // grid[axis] for axis in range(4))  # type: ignore[return-value]


def get_local_starts_in_xyzt_from_whole_lat_size_and_grid_size(
        whole_lat_size: Sequence[int],
        grid_size: Sequence[int] | None = None,
        *, rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None) -> tuple[int, int, int, int]:
    """Return this rank's global origin ``start_xyzt`` from the geometry."""
    _whole, _grid, _local, starts, _coord, _active = _geometry(
        whole_lat_size, grid_size, rank=rank, grid_coord=grid_coord, comm=comm)
    return starts


# ---------------------------------------------------------------------------
# Layout conversions: gauge/fermion canonical <-> QDP/QUDA/parity compact
# ---------------------------------------------------------------------------

def _spatial_dims_from_canonical(shape: tuple[int, ...], prefix: int,
                                 name: str) -> tuple[int, int, int, int]:
    if len(shape) != prefix + 4:
        raise ValueError(f"{name} must have {prefix + 4} axes, got {shape}")
    return tuple(int(v) for v in shape[prefix:])  # type: ignore[return-value]


def get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_TZYXSCC(
        whole_gauge_in_TZYXSCC: Any) -> Any:
    """Convert SciDAC/QIO payload ``TZYXSCC`` to canonical ``CCDXYZT``.

    ``TZYXSCC`` is ``[t,z,y,x,dir,color,color]``; the result is
    ``[color,color,dir,x,y,z,t]`` (Torch/NumPy and device preserved).
    """
    _complex_array(whole_gauge_in_TZYXSCC, "whole_gauge_in_TZYXSCC")
    shape = tuple(int(v) for v in whole_gauge_in_TZYXSCC.shape)
    if len(shape) != 7 or shape[-3:] != (4, 3, 3):
        raise ValueError(
            "whole_gauge_in_TZYXSCC must be [t,z,y,x,4,3,3], got "
            f"{shape}")
    return _transpose(whole_gauge_in_TZYXSCC, (5, 6, 4, 3, 2, 1, 0))


def get_whole_gauge_in_TZYXSCC_from_whole_gauge_in_CCDXYZT(
        whole_gauge_in_CCDXYZT: Any) -> Any:
    """Convert canonical ``CCDXYZT`` gauge to SciDAC payload ``TZYXSCC``."""
    _validate_whole_gauge(whole_gauge_in_CCDXYZT, "whole_gauge_in_CCDXYZT")
    return _transpose(whole_gauge_in_CCDXYZT, (6, 5, 4, 3, 2, 0, 1))


def get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DTZYXCC(
        whole_gauge_in_DTZYXCC: Any) -> Any:
    """Convert QDP ``[dir,t,z,y,x,C,C]`` gauge to canonical ``CCDXYZT``."""
    _complex_array(whole_gauge_in_DTZYXCC, "whole_gauge_in_DTZYXCC")
    shape = tuple(int(v) for v in whole_gauge_in_DTZYXCC.shape)
    if len(shape) != 7 or shape[:1] != (4,) or shape[-2:] != (3, 3):
        raise ValueError(
            "whole_gauge_in_DTZYXCC must be [4,t,z,y,x,3,3], got "
            f"{shape}")
    return _transpose(whole_gauge_in_DTZYXCC, (5, 6, 0, 4, 3, 2, 1))


def get_whole_gauge_in_DTZYXCC_from_whole_gauge_in_CCDXYZT(
        whole_gauge_in_CCDXYZT: Any) -> Any:
    """Convert canonical ``CCDXYZT`` gauge to QDP ``DTZYXCC``."""
    _validate_whole_gauge(whole_gauge_in_CCDXYZT, "whole_gauge_in_CCDXYZT")
    return _transpose(whole_gauge_in_CCDXYZT, (2, 6, 5, 4, 3, 0, 1))


def _spatial_module_arrays(array: Any, shape_xyz: tuple[int, int, int],
                           shape_t: int):
    if _is_torch(array):
        torch = _torch_module()
        device = array.device
        x = torch.arange(shape_xyz[0], device=device)
        y = torch.arange(shape_xyz[1], device=device)
        z = torch.arange(shape_xyz[2], device=device)
        t = torch.arange(shape_t, device=device)
        return torch, x, y, z, t
    return np, np.arange(shape_xyz[0]), np.arange(shape_xyz[1]), \
        np.arange(shape_xyz[2]), np.arange(shape_t)


def _parity_split_x(array: Any, lattice: tuple[int, int, int, int],
                    x_axis: int) -> Any:
    """PyQUDA/QUDA checkerboard split of the X axis (time axis last four).

    Turns ``[..., parity, T, Z, Y, X//2, ...]`` into a new array; the parity
    axis is inserted at ``x_axis - 3`` (before T).  Works on NumPy and Torch.
    """
    lx, ly, lz, lt = lattice
    t_axis = x_axis - 3
    if t_axis < 0 or x_axis >= array.ndim:
        raise ValueError(f"invalid x_axis {x_axis} for array ndim {array.ndim}")
    shape = tuple(int(v) for v in array.shape)
    expected = (lt, lz, ly, lx)
    if tuple(shape[t_axis:t_axis + 4]) != expected:
        raise ValueError(
            f"array spatial axes at {t_axis}:{t_axis + 4} have "
            f"{shape[t_axis:t_axis + 4]}, expected {expected} for lattice {lattice}")
    if lx % 2:
        raise ValueError(f"X extent {lx} must be even for parity split")
    slice_even = [slice(None)] * array.ndim
    slice_even[x_axis] = slice(0, None, 2)
    slice_odd = list(slice_even)
    slice_odd[x_axis] = slice(1, None, 2)
    even = array[tuple(slice_even)]
    odd = array[tuple(slice_odd)]
    module, _x, y, z, t = _spatial_module_arrays(array, (lx, ly, lz), lt)
    positive = ((t[:, None, None] + z[None, :, None] + y[None, None, :]) % 2 == 0)
    mask_shape = ((1,) * t_axis + (lt, lz, ly) +
                  (1,) * (1 + array.ndim - (x_axis + 1)))
    mask = positive.reshape(mask_shape)
    if _is_torch(array):
        q0 = module.where(mask, even, odd)
        q1 = module.where(mask, odd, even)
        return module.stack((q0, q1), dim=t_axis).contiguous()
    q0 = np.where(mask, even, odd)
    q1 = np.where(mask, odd, even)
    return np.ascontiguousarray(np.stack((q0, q1), axis=t_axis))


def _parity_merge_x(array: Any, lattice: tuple[int, int, int, int],
                    x_axis: int) -> Any:
    """Inverse of :func:`_parity_split_x` (PyQUDA/QUDA layout -> canonical)."""
    lx, ly, lz, lt = lattice
    t_axis = x_axis - 3
    shape = tuple(int(v) for v in array.shape)
    if t_axis + 4 >= array.ndim or shape[t_axis] != 2:
        raise ValueError(
            f"quda-layout array must have parity extent 2 at axis {t_axis}, "
            f"got shape {shape}")
    expected = (lt, lz, ly, lx // 2)
    if tuple(shape[t_axis + 1:t_axis + 5]) != expected:
        raise ValueError(
            f"quda-layout spatial axes have {shape[t_axis + 1:t_axis + 5]}, "
            f"expected {expected} for lattice {lattice}")
    if lx % 2:
        raise ValueError(f"X extent {lx} must be even for parity merge")
    prefix = shape[:t_axis]
    suffix = shape[t_axis + 5:]
    idx0 = [slice(None)] * array.ndim
    idx1 = [slice(None)] * array.ndim
    idx0[t_axis] = 0
    idx1[t_axis] = 1
    q0 = array[tuple(idx0)]
    q1 = array[tuple(idx1)]
    module, _x, y, z, t = _spatial_module_arrays(array, (lx, ly, lz), lt)
    positive = ((t[:, None, None] + z[None, :, None] + y[None, None, :]) % 2 == 0)
    mask_shape = ((1,) * t_axis + (lt, lz, ly, 1) +
                  (1,) * len(suffix))
    mask = positive.reshape(mask_shape)
    if _is_torch(array):
        even = module.where(mask, q0, q1)
        odd = module.where(mask, q1, q0)
        stacked = module.stack((even, odd), dim=t_axis + 4)
        return stacked.reshape(prefix + (lt, lz, ly, lx) + suffix).contiguous()
    even = np.where(mask, q0, q1)
    odd = np.where(mask, q1, q0)
    stacked = np.stack((even, odd), axis=t_axis + 4)
    return np.ascontiguousarray(
        stacked.reshape(prefix + (lt, lz, ly, lx) + suffix))


def get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT(
        whole_gauge_in_CCDXYZT: Any) -> Any:
    """Convert canonical gauge to the PyQUDA/QUDA parity layout ``DPTZYXCC``.

    ``DPTZYXCC`` is ``[dir,parity,t,z,y,x/2,color,color]`` with parity
    ``(x+y+z+t) % 2`` (0 even, 1 odd), exactly the layout used by PyQUDA
    fields and QUDA comparisons.
    """
    lattice = _validate_whole_gauge(
        whole_gauge_in_CCDXYZT, "whole_gauge_in_CCDXYZT")
    u = _transpose(whole_gauge_in_CCDXYZT, (2, 6, 5, 4, 3, 0, 1))
    return _parity_split_x(u, lattice, x_axis=4)


def get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DPTZYXCC(
        whole_gauge_in_DPTZYXCC: Any) -> Any:
    """Convert PyQUDA/QUDA ``DPTZYXCC`` gauge to canonical ``CCDXYZT``."""
    _complex_array(whole_gauge_in_DPTZYXCC, "whole_gauge_in_DPTZYXCC")
    shape = tuple(int(v) for v in whole_gauge_in_DPTZYXCC.shape)
    if (len(shape) != 8 or shape[0] != 4 or shape[1] != 2 or
            shape[-2:] != (3, 3)):
        raise ValueError(
            "whole_gauge_in_DPTZYXCC must be "
            f"[4,2,t,z,y,x/2,3,3], got {shape}")
    lx = 2 * shape[5]
    lattice = (lx, shape[4], shape[3], shape[2])
    u = _parity_merge_x(whole_gauge_in_DPTZYXCC, lattice, x_axis=4)
    return _transpose(u, (5, 6, 0, 4, 3, 2, 1))


def get_whole_fermion_in_SCXYZT_from_whole_fermion_in_TZYXSC(
        whole_fermion_in_TZYXSC: Any) -> Any:
    """Convert QDP ``[t,z,y,x,spin,color]`` fermion to canonical ``SCXYZT``."""
    _complex_array(whole_fermion_in_TZYXSC, "whole_fermion_in_TZYXSC")
    shape = tuple(int(v) for v in whole_fermion_in_TZYXSC.shape)
    if len(shape) != 6 or shape[-2:] != (4, 3):
        raise ValueError(
            f"whole_fermion_in_TZYXSC must be [t,z,y,x,4,3], got {shape}")
    return _transpose(whole_fermion_in_TZYXSC, (4, 5, 3, 2, 1, 0))


def get_whole_fermion_in_TZYXSC_from_whole_fermion_in_SCXYZT(
        whole_fermion_in_SCXYZT: Any) -> Any:
    """Convert canonical ``SCXYZT`` fermion to QDP ``TZYXSC``."""
    _validate_whole_fermion(whole_fermion_in_SCXYZT, "whole_fermion_in_SCXYZT")
    return _transpose(whole_fermion_in_SCXYZT, (5, 4, 3, 2, 0, 1))


def get_whole_fermion_in_PTZYXSC_from_whole_fermion_in_SCXYZT(
        whole_fermion_in_SCXYZT: Any) -> Any:
    """Convert canonical fermion ``SCXYZT`` to PyQUDA parity ``PTZYXSC``."""
    lattice = _validate_whole_fermion(
        whole_fermion_in_SCXYZT, "whole_fermion_in_SCXYZT")
    b = _transpose(whole_fermion_in_SCXYZT, (5, 4, 3, 2, 0, 1))
    return _parity_split_x(b, lattice, x_axis=3)


def get_whole_fermion_in_SCXYZT_from_whole_fermion_in_PTZYXSC(
        whole_fermion_in_PTZYXSC: Any) -> Any:
    """Convert PyQUDA parity ``PTZYXSC`` fermion to canonical ``SCXYZT``."""
    _complex_array(whole_fermion_in_PTZYXSC, "whole_fermion_in_PTZYXSC")
    shape = tuple(int(v) for v in whole_fermion_in_PTZYXSC.shape)
    if (len(shape) != 7 or shape[0] != 2 or shape[-2:] != (4, 3)):
        raise ValueError(
            "whole_fermion_in_PTZYXSC must be "
            f"[2,t,z,y,x/2,4,3], got {shape}")
    lattice = (2 * shape[4], shape[3], shape[2], shape[1])
    b = _parity_merge_x(whole_fermion_in_PTZYXSC, lattice, x_axis=3)
    return _transpose(b, (4, 5, 3, 2, 1, 0))


def _parity_time_split(array: Any) -> Any:
    """Split canonical ``[..., X,Y,Z,T]`` -> ``[2, ..., X,Y,Z,T/2]`` (t-fold)."""
    _complex_array(array, "parity_time_split_input")
    shape = tuple(int(v) for v in array.shape)
    if len(shape) < 4:
        raise ValueError(f"array must have at least 4 axes, got {shape}")
    lx, ly, lz, lt = shape[-4:]
    if lt % 2:
        raise ValueError(f"T extent {lt} must be even for parity split")
    prefix = shape[:-4]
    module, x, y, z, t = _spatial_module_arrays(array, (lx, ly, lz), lt)
    positive = ((x[:, None, None, None] + y[None, :, None, None] +
                 z[None, None, :, None] + t[None, None, None, :]) % 2 == 0)
    mask = positive.reshape(-1)
    flat = array.reshape(*prefix, lx * ly * lz * lt)
    even = flat[..., mask].reshape(*prefix, lx, ly, lz, lt // 2)
    odd = flat[..., ~mask].reshape(*prefix, lx, ly, lz, lt // 2)
    if _is_torch(array):
        return module.stack((even, odd), dim=0).contiguous()
    return np.ascontiguousarray(np.stack((even, odd), axis=0))


def _parity_time_merge(array: Any) -> Any:
    """Inverse of :func:`_parity_time_split`."""
    _complex_array(array, "parity_time_merge_input")
    shape = tuple(int(v) for v in array.shape)
    if len(shape) < 5 or shape[0] != 2:
        raise ValueError(
            "parity compact array must start with [2,...,X,Y,Z,T/2], got "
            f"{shape}")
    prefix = shape[1:-4]
    lx, ly, lz, lt_half = shape[-4:]
    lt = lt_half * 2
    module, x, y, z, t = _spatial_module_arrays(array, (lx, ly, lz), lt)
    positive = ((x[:, None, None, None] + y[None, :, None, None] +
                 z[None, None, :, None] + t[None, None, None, :]) % 2 == 0)
    mask = positive.reshape(-1)
    if _is_torch(array):
        out = module.zeros((*prefix, lx, ly, lz, lt), dtype=array.dtype,
                           device=array.device)
    else:
        out = np.zeros((*prefix, lx, ly, lz, lt), dtype=array.dtype)
    flat = out.reshape(*prefix, lx * ly * lz * lt)
    flat[..., mask] = array[0].reshape(*prefix, lx * ly * lz * lt_half)
    flat[..., ~mask] = array[1].reshape(*prefix, lx * ly * lz * lt_half)
    if _is_torch(array):
        return out.contiguous()
    return np.ascontiguousarray(out)


def get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt(
        gauge_in_CCDxyzt: Any) -> Any:
    """Split canonical gauge into the fold-compact PyQCU parity layout.

    Result layout is ``PCCDxyzt`` = ``[parity, color, color, dir, x, y, z, t/2]``
    (the same convention as ``pyqcu.tools.oooxyzt2poooxyzt`` but NumPy/Torch
    agnostic).
    """
    _validate_whole_gauge(gauge_in_CCDxyzt, "gauge_in_CCDxyzt")
    return _parity_time_split(gauge_in_CCDxyzt)


def get_gauge_in_CCDxyzt_from_parity_split_gauge_in_PCCDxyzt(
        parity_split_gauge_in_PCCDxyzt: Any) -> Any:
    """Merge ``PCCDxyzt`` parity gauge blocks back to canonical ``CCDxyzt``."""
    _complex_array(parity_split_gauge_in_PCCDxyzt,
                   "parity_split_gauge_in_PCCDxyzt")
    shape = tuple(int(v) for v in parity_split_gauge_in_PCCDxyzt.shape)
    if shape[:4] != (2, 3, 3, 4):
        raise ValueError(
            "parity_split_gauge_in_PCCDxyzt must be [2,3,3,4,x,y,z,t/2], got "
            f"{shape}")
    return _parity_time_merge(parity_split_gauge_in_PCCDxyzt)


def get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt(
        fermion_in_SCxyzt: Any) -> Any:
    """Split canonical fermion into fold-compact ``PSCxyzt`` parity layout."""
    _validate_whole_fermion(fermion_in_SCxyzt, "fermion_in_SCxyzt")
    return _parity_time_split(fermion_in_SCxyzt)


def get_fermion_in_SCxyzt_from_parity_split_fermion_in_PSCxyzt(
        parity_split_fermion_in_PSCxyzt: Any) -> Any:
    """Merge fold-compact ``PSCxyzt`` fermion blocks back to ``SCxyzt``."""
    _complex_array(parity_split_fermion_in_PSCxyzt,
                   "parity_split_fermion_in_PSCxyzt")
    shape = tuple(int(v) for v in parity_split_fermion_in_PSCxyzt.shape)
    if shape[:3] != (2, 4, 3):
        raise ValueError(
            "parity_split_fermion_in_PSCxyzt must be [2,4,3,x,y,z,t/2], got "
            f"{shape}")
    return _parity_time_merge(parity_split_fermion_in_PSCxyzt)


# ---------------------------------------------------------------------------
# LIME / HDF5 / NPY production I/O
# ---------------------------------------------------------------------------

def get_lime_metadata_in_xyzt_from_lime_file(lime_file: Any) -> dict[str, Any]:
    """Read LIME lattice dimensions and optional ``csw``/``reference_mass``."""
    path = Path(lime_file).expanduser()
    if path.suffix.lower() != ".lime":
        raise ValueError(f"expected a .lime file, got {path}")
    if not path.is_file():
        raise FileNotFoundError(f"LIME file not found: {path}")
    from pyqcu.tools._lime import lime_metadata
    return dict(lime_metadata(path))


def get_lime_checksum_from_lime_file(lime_file: Any) -> dict[str, int] | None:
    """Return the stored SciDAC checksum record of a LIME file, if present."""
    path = Path(lime_file).expanduser()
    if path.suffix.lower() != ".lime":
        raise ValueError(f"expected a .lime file, got {path}")
    if not path.is_file():
        raise FileNotFoundError(f"LIME file not found: {path}")
    from pyqcu.tools._lime import lime_checksum
    value = lime_checksum(path)
    return None if value is None else dict(value)


def get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
        lime_file_in_TZYXSCC: Any) -> np.ndarray:
    """Read a whole LIME/QIO gauge file into canonical NumPy ``CCDXYZT``."""
    path = Path(lime_file_in_TZYXSCC).expanduser()
    if path.suffix.lower() != ".lime":
        raise ValueError(f"expected a .lime file, got {path}")
    if not path.is_file():
        raise FileNotFoundError(f"LIME file not found: {path}")
    from pyqcu.tools._lime import read_lime_gauge
    qdp = read_lime_gauge(path)
    return get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DTZYXCC(qdp)


def save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC(
        whole_gauge_in_CCDXYZT: Any,
        output_path: str | os.PathLike[str],
        *,
        csw: float | None = None,
        reference_mass: float | None = None,
        metadata: dict[str, Any] | None = None) -> str:
    """Atomically write canonical gauge as a single-file LIME/QIO gauge."""
    import os
    import uuid
    _validate_whole_gauge(whole_gauge_in_CCDXYZT, "whole_gauge_in_CCDXYZT")
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".lime":
        raise ValueError(f"output_path must end in .lime, got {path}")
    qdp = get_whole_gauge_in_DTZYXCC_from_whole_gauge_in_CCDXYZT(
        whole_gauge_in_CCDXYZT)
    meta = dict(metadata or {})
    if csw is not None:
        meta["csw"] = float(csw)
    if reference_mass is not None:
        meta["reference_mass"] = float(reference_mass)
    from pyqcu.tools._lime import write_lime_gauge
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial.lime")
    try:
        write_lime_gauge(temporary, _as_complex_numpy(qdp, "qdp_gauge"),
                         metadata=meta)
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return str(path)


def get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT(
        npy_path: str | os.PathLike[str]) -> np.ndarray:
    """Read one canonical ``CCDXYZT`` gauge NumPy ``.npy`` file."""
    array = _read_npy_array(npy_path, "npy_gauge_in_CCDXYZT")
    _validate_whole_gauge(array, "npy_gauge_in_CCDXYZT")
    return np.ascontiguousarray(array)


def get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
        hdf5_path: str | os.PathLike[str], *,
        dataset: str = "data") -> np.ndarray:
    """Read one canonical ``CCDXYZT`` gauge HDF5 dataset."""
    array = _read_h5_array(hdf5_path, "hdf5_gauge_in_CCDXYZT",
                           dataset=dataset)
    _validate_whole_gauge(array, "hdf5_gauge_in_CCDXYZT")
    return np.ascontiguousarray(array)


def save_whole_gauge_in_CCDXYZT_to_npy_gauge_in_CCDXYZT(
        whole_gauge_in_CCDXYZT: Any,
        output_path: str | os.PathLike[str]) -> str:
    """Atomically write canonical gauge to a NumPy ``.npy`` file."""
    _validate_whole_gauge(whole_gauge_in_CCDXYZT, "whole_gauge_in_CCDXYZT")
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".npy":
        raise ValueError(f"output_path must end in .npy, got {path}")
    _atomic_write_npy(
        path, _as_complex_numpy(whole_gauge_in_CCDXYZT, "whole_gauge"))
    return str(path)


def save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT(
        whole_gauge_in_CCDXYZT: Any,
        output_path: str | os.PathLike[str], *,
        dataset: str = "data") -> str:
    """Atomically write canonical gauge to an HDF5 dataset."""
    _validate_whole_gauge(whole_gauge_in_CCDXYZT, "whole_gauge_in_CCDXYZT")
    path = Path(output_path).expanduser()
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(f"output_path must end in .h5/.hdf5, got {path}")
    array = _as_complex_numpy(whole_gauge_in_CCDXYZT, "whole_gauge")
    _atomic_write_h5_data(
        path, array, dataset=dataset,
        attrs={"format": "pyqcu.gauge.v1",
               "layout": "[color,color,dir,x,y,z,t]",
               "dtype": str(array.dtype)})
    return str(path)


def get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT(
        npy_path: str | os.PathLike[str]) -> np.ndarray:
    """Read one canonical ``SCXYZT`` fermion ``.npy`` file."""
    array = _read_npy_array(npy_path, "npy_fermion_in_SCXYZT")
    _validate_whole_fermion(array, "npy_fermion_in_SCXYZT")
    return np.ascontiguousarray(array)


def get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT(
        hdf5_path: str | os.PathLike[str], *,
        dataset: str = "data") -> np.ndarray:
    """Read one canonical ``SCXYZT`` fermion HDF5 dataset."""
    array = _read_h5_array(hdf5_path, "hdf5_fermion_in_SCXYZT",
                           dataset=dataset)
    _validate_whole_fermion(array, "hdf5_fermion_in_SCXYZT")
    return np.ascontiguousarray(array)


def save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT(
        whole_fermion_in_SCXYZT: Any,
        output_path: str | os.PathLike[str]) -> str:
    """Atomically write canonical fermion to a NumPy ``.npy`` file."""
    _validate_whole_fermion(
        whole_fermion_in_SCXYZT, "whole_fermion_in_SCXYZT")
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".npy":
        raise ValueError(f"output_path must end in .npy, got {path}")
    _atomic_write_npy(
        path, _as_complex_numpy(whole_fermion_in_SCXYZT, "whole_fermion"))
    return str(path)


def save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT(
        whole_fermion_in_SCXYZT: Any,
        output_path: str | os.PathLike[str], *,
        dataset: str = "data") -> str:
    """Atomically write canonical fermion to an HDF5 dataset."""
    _validate_whole_fermion(
        whole_fermion_in_SCXYZT, "whole_fermion_in_SCXYZT")
    path = Path(output_path).expanduser()
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(f"output_path must end in .h5/.hdf5, got {path}")
    array = _as_complex_numpy(whole_fermion_in_SCXYZT, "whole_fermion")
    _atomic_write_h5_data(
        path, array, dataset=dataset,
        attrs={"format": "pyqcu.fermion.v1",
               "layout": "[spin,color,x,y,z,t]",
               "dtype": str(array.dtype)})
    return str(path)


def get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT(
        whole_gauge_in_CCDXYZT: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None, *,
        dtype: Any = None) -> Any:
    """Slice canonical global gauge to this rank's local ``CCDxyzt`` block.

    Accepts a NumPy/Torch gauge array or an HDF5 path; preserves container
    type, device and dtype (unless ``dtype`` is explicitly requested).
    """
    if _is_path(whole_gauge_in_CCDXYZT):
        return get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT(
            whole_gauge_in_CCDXYZT, whole_lat_size=whole_lat_size,
            grid_size=grid_size, rank=rank, grid_coord=grid_coord,
            comm=comm, dtype=dtype)
    inferred = _validate_whole_gauge(
        whole_gauge_in_CCDXYZT, "whole_gauge_in_CCDXYZT")
    if whole_lat_size is not None:
        whole_given = _tuple4(whole_lat_size, "whole_lat_size")
        if whole_given != inferred:
            raise ValueError(
                f"whole_lat_size {whole_given} does not match gauge shape "
                f"{inferred}")
    whole, _grid, _local, starts, _coord, _active = _geometry(
        inferred, grid_size, rank=rank, grid_coord=grid_coord, comm=comm)
    if whole != inferred:
        raise ValueError(
            f"whole_lat_size {whole} does not match gauge shape {inferred}")
    local = tuple(int(v) for v in _local)
    x0, y0, z0, t0 = starts
    lx, ly, lz, lt = local
    selection = (
        slice(None), slice(None), slice(None),
        slice(x0, x0 + lx), slice(y0, y0 + ly),
        slice(z0, z0 + lz), slice(t0, t0 + lt),
    )
    result = _contiguous(whole_gauge_in_CCDXYZT[selection])
    if dtype is not None:
        if _is_torch(result):
            result = result.to(dtype=dtype)
        else:
            result = result.astype(dtype, copy=False)
    return result


def _gather_local_to_whole(
        local_value: Any,
        kind: str,
        whole_lat_size: Sequence[int] | None,
        grid_size: Sequence[int] | None,
        comm: Any,
        root: int,
        rank: int | None,
        grid_coord: Sequence[int] | None,
        prefix: tuple[int, ...],
        validator,
) -> Any:
    validator(local_value, f"local_{kind}")
    local_shape = tuple(int(v) for v in local_value.shape[-4:])
    active_tmp, _rank_tmp, size_tmp = _mpi_state(comm)
    if whole_lat_size is None:
        grid_tmp = (1, 1, 1, 1) if grid_size is None else _tuple4(
            grid_size, "grid_size")
        if grid_size is None and active_tmp is not None and size_tmp > 1:
            from pyqcu import tools
            grid_tmp = _tuple4(tools.give_grid_size(), "grid_size")
        whole_lat_size = tuple(
            local_shape[axis] * grid_tmp[axis] for axis in range(4))
    whole, grid, local_shape, _starts, coord, active = _geometry(
        whole_lat_size, grid_size, rank=rank, grid_coord=grid_coord, comm=comm)
    return _gather_block_one(
        local_value, prefix=prefix, whole=whole, grid=grid,
        local_shape=local_shape, coord=coord, active=active, root=root,
        label=f"local_{kind}")


def save_local_gauge_in_CCDxyzt_to_npy_whole_gauge_in_CCDXYZT(
        local_gauge_in_CCDxyzt: Any,
        output_path: str | os.PathLike[str],
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None, root: int = 0, *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> str | None:
    """Gather local gauge blocks and atomically write canonical ``.npy``."""
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".npy":
        raise ValueError(f"output_path must end in .npy, got {path}")
    global_array = _gather_local_to_whole(
        local_gauge_in_CCDxyzt, "gauge_in_CCDxyzt", whole_lat_size,
        grid_size, comm, root, rank, grid_coord, (3, 3, 4),
        _validate_whole_gauge)
    active, rank_value, _size = _mpi_state(comm)
    if global_array is not None:
        _atomic_write_npy(
            path, _as_complex_numpy(global_array, "whole_gauge"))
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


def save_local_gauge_in_CCDxyzt_to_hdf5_whole_gauge_in_CCDXYZT(
        local_gauge_in_CCDxyzt: Any,
        output_path: str | os.PathLike[str],
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None, root: int = 0, *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        dataset: str = "data") -> str | None:
    """Gather local gauge blocks and atomically write canonical HDF5."""
    path = Path(output_path).expanduser()
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(f"output_path must end in .h5/.hdf5, got {path}")
    global_array = _gather_local_to_whole(
        local_gauge_in_CCDxyzt, "gauge_in_CCDxyzt", whole_lat_size,
        grid_size, comm, root, rank, grid_coord, (3, 3, 4),
        _validate_whole_gauge)
    active, rank_value, _size = _mpi_state(comm)
    if global_array is not None:
        array = _as_complex_numpy(global_array, "whole_gauge")
        _atomic_write_h5_data(
            path, array, dataset=dataset,
            attrs={"format": "pyqcu.gauge.v1",
                   "layout": "[color,color,dir,x,y,z,t]",
                   "dtype": str(array.dtype)})
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


def save_local_fermion_in_SCxyzt_to_npy_whole_fermion_in_SCXYZT(
        local_fermion_in_SCxyzt: Any,
        output_path: str | os.PathLike[str],
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None, root: int = 0, *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> str | None:
    """Gather local fermion blocks and atomically write canonical ``.npy``."""
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".npy":
        raise ValueError(f"output_path must end in .npy, got {path}")
    global_array = _gather_local_to_whole(
        local_fermion_in_SCxyzt, "fermion_in_SCxyzt", whole_lat_size,
        grid_size, comm, root, rank, grid_coord, (4, 3),
        _validate_whole_fermion)
    active, rank_value, _size = _mpi_state(comm)
    if global_array is not None:
        _atomic_write_npy(
            path, _as_complex_numpy(global_array, "whole_fermion"))
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


def save_local_fermion_in_SCxyzt_to_hdf5_whole_fermion_in_SCXYZT(
        local_fermion_in_SCxyzt: Any,
        output_path: str | os.PathLike[str],
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None, root: int = 0, *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        dataset: str = "data") -> str | None:
    """Gather local fermion blocks and atomically write canonical HDF5."""
    path = Path(output_path).expanduser()
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(f"output_path must end in .h5/.hdf5, got {path}")
    global_array = _gather_local_to_whole(
        local_fermion_in_SCxyzt, "fermion_in_SCxyzt", whole_lat_size,
        grid_size, comm, root, rank, grid_coord, (4, 3),
        _validate_whole_fermion)
    active, rank_value, _size = _mpi_state(comm)
    if global_array is not None:
        array = _as_complex_numpy(global_array, "whole_fermion")
        _atomic_write_h5_data(
            path, array, dataset=dataset,
            attrs={"format": "pyqcu.fermion.v1",
                   "layout": "[spin,color,x,y,z,t]",
                   "dtype": str(array.dtype)})
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


# ---------------------------------------------------------------------------
# Eigenvector list helpers (whole CXYZ <-> local Cxyz, files, ECxyz)
# ---------------------------------------------------------------------------

def _validate_eigen_Cxyz(item: Any, name: str) -> tuple[int, int, int]:
    _complex_array(item, name)
    if int(getattr(item, "ndim", -1)) != 4:
        raise ValueError(
            f"{name} must be [C=3,x,y,z] (4 axes), got "
            f"{tuple(getattr(item, 'shape', ()))}")
    shape = tuple(int(v) for v in item.shape)
    if shape[0] != 3:
        raise ValueError(f"{name} must start with color extent 3, got {shape}")
    if any(v <= 0 for v in shape[1:]):
        raise ValueError(f"{name} spatial extents must be positive: {shape}")
    return shape[1:]  # type: ignore[return-value]


def _validate_eigen_CXYZ(item: Any, name: str) -> tuple[int, int, int]:
    _complex_array(item, name)
    if int(getattr(item, "ndim", -1)) != 4:
        raise ValueError(
            f"{name} must be [C=3,X,Y,Z] (4 axes), got "
            f"{tuple(getattr(item, 'shape', ()))}")
    shape = tuple(int(v) for v in item.shape)
    if shape[0] != 3:
        raise ValueError(f"{name} must start with color extent 3, got {shape}")
    if any(v <= 0 for v in shape[1:]):
        raise ValueError(f"{name} spatial extents must be positive: {shape}")
    return shape[1:]  # type: ignore[return-value]


def _eigen_list_items(value: Any, *, whole: bool, name: str) -> list[Any]:
    if isinstance(value, (list, tuple)):
        items = list(value)
        if not items:
            raise ValueError(f"{name} must be non-empty")
        validator = _validate_eigen_CXYZ if whole else _validate_eigen_Cxyz
        first_shape = validator(items[0], f"{name}[0]")
        for index in range(1, len(items)):
            shape = validator(items[index], f"{name}[{index}]")
            if shape != first_shape:
                raise ValueError(
                    f"{name}[{index}] spatial shape {shape} != {first_shape}")
        return items
    _complex_array(value, name)
    ndim = int(getattr(value, "ndim", -1))
    shape = tuple(int(v) for v in value.shape)
    if ndim == 5 and shape[1] == 3:
        return [value[index] for index in range(shape[0])]
    if ndim == 4 and shape[0] == 3:
        return [value]
    raise ValueError(
        f"{name} must be a list/tuple of [3,X,Y,Z] or [3,x,y,z] fields, "
        f"or a stacked [N,3,X,Y,Z] / [N,3,x,y,z] tensor/array, got {shape}")


def _stack_eigen_items(items: list[Any], name: str) -> Any:
    if not items:
        raise ValueError(f"{name} must be non-empty")
    first_torch = _is_torch(items[0])
    shapes = []
    for index, item in enumerate(items):
        shape = _validate_eigen_CXYZ(item, f"{name}[{index}]")
        if _is_torch(item) != first_torch:
            raise TypeError(
                f"{name} must not mix Torch and NumPy entries (index {index})")
        if first_torch and (item.dtype != items[0].dtype or
                            item.device != items[0].device):
            raise TypeError(
                f"{name}[{index}] must share dtype/device with {name}[0]")
        if not first_torch and np.dtype(item.dtype) != np.dtype(items[0].dtype):
            raise TypeError(
                f"{name}[{index}] dtype differs from {name}[0]")
        shapes.append(shape)
    if len(set(shapes)) != 1:
        raise ValueError(f"{name} entries must share spatial shape, got {shapes}")
    if first_torch:
        torch = _torch_module()
        return torch.stack(
            [item.contiguous() for item in items], dim=0).contiguous()
    return np.ascontiguousarray(
        np.stack([np.ascontiguousarray(item) for item in items], axis=0))


def get_local_eigen_list_in_Cxyz_from_whole_eigen_list_in_CXYZ(
        whole_eigen_list_in_CXYZ: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        comm: Any = None, *,
        dtype: Any = None) -> list[Any]:
    """Slice global ``CXYZ`` Laplace eigenvectors to this rank's ``Cxyz``."""
    items = _eigen_list_items(
        whole_eigen_list_in_CXYZ, whole=True,
        name="whole_eigen_list_in_CXYZ")
    source_xyz = _validate_eigen_CXYZ(items[0], "whole_eigen_list_in_CXYZ[0]")
    whole, local, starts = _spatial_geometry(
        whole_lat_size, grid_size, source_xyz, rank=rank,
        grid_coord=grid_coord, comm=comm)
    xs, ys, zs = starts
    lx, ly, lz = local
    results: list[Any] = []
    for item in items:
        selected = _contiguous(
            item[:, xs:xs + lx, ys:ys + ly, zs:zs + lz])
        if dtype is not None:
            if _is_torch(selected):
                selected = selected.to(dtype=dtype)
            else:
                selected = selected.astype(dtype, copy=False)
        results.append(selected)
    return results


def get_whole_eigen_list_in_CXYZ_from_local_eigen_list_in_Cxyz(
        local_eigen_list_in_Cxyz: Any,
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None, root: int = 0, *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> list[Any] | None:
    """Gather distributed local ``Cxyz`` eigen lists into global ``CXYZ``."""
    items = _eigen_list_items(
        local_eigen_list_in_Cxyz, whole=False,
        name="local_eigen_list_in_Cxyz")
    local_xyz = _validate_eigen_Cxyz(items[0], "local_eigen_list_in_Cxyz[0]")
    was_torch = _is_torch(items[0])
    orig_dtype = items[0].dtype
    orig_device = items[0].device if was_torch else None
    for index, item in enumerate(items):
        _validate_eigen_Cxyz(item, f"local_eigen_list_in_Cxyz[{index}]")
        if _is_torch(item) != was_torch:
            raise TypeError(
                "local_eigen_list_in_Cxyz must not mix Torch and NumPy")
        if _is_torch(item):
            if item.dtype != orig_dtype or item.device != orig_device:
                raise TypeError(
                    f"local_eigen_list_in_Cxyz[{index}] dtype/device mismatch")
        elif np.dtype(item.dtype) != np.dtype(orig_dtype):
            raise TypeError(
                f"local_eigen_list_in_Cxyz[{index}] dtype mismatch")
    ne = len(items)
    local_stack = _stack_eigen_items(
        items, "local_eigen_list_in_Cxyz")  # [Ne,3,x,y,z]
    active, rank_value, size = _mpi_state(comm)
    if grid_size is None:
        if active is not None and size > 1:
            from pyqcu import tools
            grid4 = _tuple4(tools.give_grid_size(), "grid_size")
        else:
            grid4 = (1, 1, 1, 1)
    else:
        values = tuple(int(v) for v in grid_size)
        if len(values) == 3:
            grid4 = values + (1,)
        elif len(values) == 4:
            grid4 = values
        else:
            raise ValueError(
                f"grid_size must contain three or four extents, got {values}")
    if grid4[3] != 1:
        raise ValueError(
            "gather of spatial Cxyz eigen lists requires grid_size[3] == 1, "
            f"got {grid4}")
    grid3 = grid4[:3]
    local_shape = tuple(int(v) for v in local_stack.shape[-3:])
    if tuple(local_shape) != tuple(local_xyz):
        raise ValueError(
            f"local eigen spatial shape {local_xyz} != {local_shape}")
    if whole_lat_size is None:
        whole_xyz = tuple(local_shape[axis] * grid3[axis]
                          for axis in range(3))
    else:
        values = tuple(int(v) for v in whole_lat_size)
        if len(values) == 4:
            whole_xyz = values[:3]
        elif len(values) == 3:
            whole_xyz = values
        else:
            raise ValueError(
                "whole_lat_size must contain three or four extents, got "
                f"{values}")
    for axis in range(3):
        if whole_xyz[axis] % grid3[axis]:
            raise ValueError(
                f"whole_lat_size {whole_xyz} is not divisible by grid {grid3}")
        if whole_xyz[axis] // grid3[axis] != local_shape[axis]:
            raise ValueError(
                f"local eigen shape {local_shape} does not match "
                f"whole {whole_xyz} / grid {grid3}")
    if active is None or size == 1:
        if root != 0:
            return None
        if was_torch:
            torch = _torch_module()
            return [torch.from_numpy(
                _as_complex_numpy(local_stack[index], "eigen")
            ).to(device=orig_device, dtype=orig_dtype).contiguous()
                for index in range(ne)]
        return [np.ascontiguousarray(local_stack[index]) for index in range(ne)]
    if size != math.prod(grid3):
        raise ValueError(
            f"grid_size {grid4} contains {math.prod(grid4)} ranks but the "
            f"communicator has {size}")
    if root < 0 or root >= size:
        raise ValueError(f"root {root} is outside communicator size {size}")
    local_np = _as_complex_numpy(local_stack, "local_eigen_list_in_Cxyz")
    if local_np.dtype != np.complex128:
        local_np = local_np.astype(np.complex128, copy=False)
    local_np = np.ascontiguousarray(local_np)
    shape = tuple(int(v) for v in local_np.shape)  # (Ne,3,lx,ly,lz)
    shapes = active.allgather(shape)
    if len(set(shapes)) != 1:
        raise ValueError(
            f"all ranks must have the same local eigen shape, got {shapes}")
    raw = local_np.view(np.uint8).reshape(-1)
    recv = (np.empty(size * raw.size, dtype=np.uint8)
            if rank_value == root else None)
    active.Gatherv(raw, recv, root=root)
    if rank_value != root:
        return None
    blocks = recv.view(np.complex128).reshape((size,) + shape)
    whole_arr = np.zeros((ne, 3, *whole_xyz), dtype=np.complex128)
    lx, ly, lz = local_shape
    for source_rank in range(size):
        c = tuple(int(v) for v in np.unravel_index(
            source_rank, grid3, order="C"))
        xs, ys, zs = c[0] * lx, c[1] * ly, c[2] * lz
        whole_arr[:, :, xs:xs + lx, ys:ys + ly, zs:zs + lz] = blocks[source_rank]
    if was_torch:
        torch = _torch_module()
        tensor = torch.from_numpy(whole_arr).to(
            device=orig_device, dtype=orig_dtype)
        return [tensor[index].contiguous() for index in range(ne)]
    cast = whole_arr.astype(orig_dtype, copy=False)
    return [np.ascontiguousarray(cast[index]) for index in range(ne)]


def save_local_eigen_list_in_Cxyz_to_npy_whole_eigen_list_in_CXYZ(
        local_eigen_list_in_Cxyz: Any,
        output_path: str | os.PathLike[str],
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None, root: int = 0, *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None) -> str | None:
    """Gather local eigen lists and atomically write stacked ``.npy``."""
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".npy":
        raise ValueError(f"output_path must end in .npy, got {path}")
    gathered = get_whole_eigen_list_in_CXYZ_from_local_eigen_list_in_Cxyz(
        local_eigen_list_in_Cxyz, whole_lat_size=whole_lat_size,
        grid_size=grid_size, comm=comm, root=root, rank=rank,
        grid_coord=grid_coord)
    active, rank_value, _size = _mpi_state(comm)
    if gathered is not None:
        stacked = _stack_eigen_items(
            gathered, "whole_eigen_list_in_CXYZ")
        _atomic_write_npy(path, _as_complex_numpy(stacked, "eigen_list"))
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


def save_local_eigen_list_in_Cxyz_to_hdf5_whole_eigen_list_in_CXYZ(
        local_eigen_list_in_Cxyz: Any,
        output_path: str | os.PathLike[str],
        whole_lat_size: Sequence[int] | None = None,
        grid_size: Sequence[int] | None = None,
        comm: Any = None, root: int = 0, *,
        rank: int | None = None,
        grid_coord: Sequence[int] | None = None,
        dataset: str = "data") -> str | None:
    """Gather local eigen lists and atomically write stacked HDF5."""
    path = Path(output_path).expanduser()
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(f"output_path must end in .h5/.hdf5, got {path}")
    gathered = get_whole_eigen_list_in_CXYZ_from_local_eigen_list_in_Cxyz(
        local_eigen_list_in_Cxyz, whole_lat_size=whole_lat_size,
        grid_size=grid_size, comm=comm, root=root, rank=rank,
        grid_coord=grid_coord)
    active, rank_value, _size = _mpi_state(comm)
    if gathered is not None:
        stacked = _stack_eigen_items(
            gathered, "whole_eigen_list_in_CXYZ")
        array = _as_complex_numpy(stacked, "eigen_list")
        _atomic_write_h5_data(
            path, array, dataset=dataset,
            attrs={"format": "pyqcu.eigen_list.v1",
                   "layout": "[N,color,X,Y,Z]",
                   "dtype": str(array.dtype)})
    if active is not None and int(active.Get_size()) > 1:
        active.Barrier()
    if rank_value != root:
        return None
    return str(path)


def get_whole_eigen_list_in_CXYZ_from_npy_eigen_list_in_CXYZ(
        npy_path: str | os.PathLike[str]) -> list[np.ndarray]:
    """Read a stacked global ``CXYZ`` eigen ``.npy`` file as a list."""
    array = _read_npy_array(npy_path, "npy_eigen_list_in_CXYZ")
    if int(array.ndim) == 4 and array.shape[0] == 3:
        array = array[None, ...]
    if int(array.ndim) != 5 or array.shape[1] != 3:
        raise ValueError(
            "npy_eigen_list_in_CXYZ must be [N,3,X,Y,Z], got "
            f"{tuple(array.shape)}")
    _complex_array(array, "npy_eigen_list_in_CXYZ")
    return [np.ascontiguousarray(array[index]) for index in range(array.shape[0])]


def get_whole_eigen_list_in_CXYZ_from_hdf5_eigen_list_in_CXYZ(
        hdf5_path: str | os.PathLike[str], *,
        dataset: str = "data") -> list[np.ndarray]:
    """Read a stacked global ``CXYZ`` eigen HDF5 dataset as a list."""
    array = _read_h5_array(hdf5_path, "hdf5_eigen_list_in_CXYZ",
                           dataset=dataset)
    if int(array.ndim) == 4 and array.shape[0] == 3:
        array = array[None, ...]
    if int(array.ndim) != 5 or array.shape[1] != 3:
        raise ValueError(
            "hdf5_eigen_list_in_CXYZ must be [N,3,X,Y,Z], got "
            f"{tuple(array.shape)}")
    _complex_array(array, "hdf5_eigen_list_in_CXYZ")
    return [np.ascontiguousarray(array[index]) for index in range(array.shape[0])]


def save_whole_eigen_list_in_CXYZ_to_npy_eigen_list_in_CXYZ(
        whole_eigen_list_in_CXYZ: Any,
        output_path: str | os.PathLike[str]) -> str:
    """Atomically write global ``CXYZ`` eigenvectors as stacked ``.npy``."""
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".npy":
        raise ValueError(f"output_path must end in .npy, got {path}")
    items = _eigen_list_items(
        whole_eigen_list_in_CXYZ, whole=True,
        name="whole_eigen_list_in_CXYZ")
    stacked = _stack_eigen_items(items, "whole_eigen_list_in_CXYZ")
    _atomic_write_npy(path, _as_complex_numpy(stacked, "eigen_list"))
    return str(path)


def save_whole_eigen_list_in_CXYZ_to_hdf5_eigen_list_in_CXYZ(
        whole_eigen_list_in_CXYZ: Any,
        output_path: str | os.PathLike[str], *,
        dataset: str = "data") -> str:
    """Atomically write global ``CXYZ`` eigenvectors as stacked HDF5."""
    path = Path(output_path).expanduser()
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(f"output_path must end in .h5/.hdf5, got {path}")
    items = _eigen_list_items(
        whole_eigen_list_in_CXYZ, whole=True,
        name="whole_eigen_list_in_CXYZ")
    stacked = _stack_eigen_items(items, "whole_eigen_list_in_CXYZ")
    array = _as_complex_numpy(stacked, "eigen_list")
    _atomic_write_h5_data(
        path, array, dataset=dataset,
        attrs={"format": "pyqcu.eigen_list.v1",
               "layout": "[N,color,X,Y,Z]",
               "dtype": str(array.dtype)})
    return str(path)


def get_local_laplace_eigen_list_in_Cxyz_from_local_laplace_eigen_in_ECxyz(
        local_laplace_eigen_in_ECxyz: Any) -> list[Any]:
    """Split a stacked ``ECxyz`` = ``[n_conv,C=3,x,y,z]`` result into fields."""
    if isinstance(local_laplace_eigen_in_ECxyz, (list, tuple)):
        items = list(local_laplace_eigen_in_ECxyz)
        if not items:
            raise ValueError(
                "local_laplace_eigen_in_ECxyz must be non-empty")
        for index, item in enumerate(items):
            _validate_eigen_Cxyz(
                item, f"local_laplace_eigen_in_ECxyz[{index}]")
        return items
    _complex_array(local_laplace_eigen_in_ECxyz,
                   "local_laplace_eigen_in_ECxyz")
    shape = tuple(int(v) for v in local_laplace_eigen_in_ECxyz.shape)
    if len(shape) == 5 and shape[1] == 3:
        return [_contiguous(local_laplace_eigen_in_ECxyz[index])
                for index in range(shape[0])]
    if len(shape) == 4 and shape[0] == 3:
        return [_contiguous(local_laplace_eigen_in_ECxyz)]
    raise ValueError(
        "local_laplace_eigen_in_ECxyz must be [n_conv,3,x,y,z] or "
        f"[3,x,y,z], got {shape}")


def get_local_laplace_eigen_in_ECxyz_from_local_laplace_eigen_list_in_Cxyz(
        local_laplace_eigen_list_in_Cxyz: Any) -> Any:
    """Stack local ``Cxyz`` eigen fields into one ``ECxyz`` tensor/array."""
    if not isinstance(local_laplace_eigen_list_in_Cxyz, (list, tuple)):
        raise TypeError(
            "local_laplace_eigen_list_in_Cxyz must be a list/tuple of "
            "[3,x,y,z] fields")
    items = list(local_laplace_eigen_list_in_Cxyz)
    if not items:
        raise ValueError(
            "local_laplace_eigen_list_in_Cxyz must be non-empty")
    first_torch = _is_torch(items[0])
    first_shape = _validate_eigen_Cxyz(
        items[0], "local_laplace_eigen_list_in_Cxyz[0]")
    first_dtype = items[0].dtype
    first_device = items[0].device if first_torch else None
    for index, item in enumerate(items[1:], start=1):
        shape = _validate_eigen_Cxyz(
            item, f"local_laplace_eigen_list_in_Cxyz[{index}]")
        if shape != first_shape:
            raise ValueError(
                f"local_laplace_eigen_list_in_Cxyz[{index}] spatial shape "
                f"{shape} != {first_shape}")
        if _is_torch(item) != first_torch:
            raise TypeError(
                "local_laplace_eigen_list_in_Cxyz must not mix Torch/NumPy")
        if _is_torch(item):
            if item.dtype != first_dtype or item.device != first_device:
                raise TypeError(
                    f"local_laplace_eigen_list_in_Cxyz[{index}] dtype/device "
                    "mismatch")
        elif np.dtype(item.dtype) != np.dtype(first_dtype):
            raise TypeError(
                f"local_laplace_eigen_list_in_Cxyz[{index}] dtype mismatch")
    if first_torch:
        torch = _torch_module()
        return torch.stack(
            [item.contiguous() for item in items], dim=0).contiguous()
    return np.ascontiguousarray(
        np.stack([np.ascontiguousarray(item) for item in items], axis=0))


# ---------------------------------------------------------------------------
# Spatial gauge slices, sources, spin/momentum/gamma, boundary, checks
# ---------------------------------------------------------------------------

def get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t(
        whole_gauge_in_CCDXYZT: Any, global_t: int) -> Any:
    """Extract the 3D spatial-link gauge ``[3,3,3,X,Y,Z]`` at ``global_t``."""
    _validate_whole_gauge(whole_gauge_in_CCDXYZT, "whole_gauge_in_CCDXYZT")
    t = int(global_t)
    if isinstance(global_t, bool) or t != global_t:
        raise TypeError(f"global_t must be an integer, got {global_t!r}")
    extent_t = int(whole_gauge_in_CCDXYZT.shape[6])
    if t < 0 or t >= extent_t:
        raise ValueError(f"global_t {t} outside T={extent_t}")
    return _contiguous(whole_gauge_in_CCDXYZT[:, :, :3, :, :, :, t])


def get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
        local_gauge_in_CCDxyzt: Any, local_t: int) -> Any:
    """Extract local 3D spatial links ``[3,3,3,x,y,z]`` at local time."""
    _validate_whole_gauge(local_gauge_in_CCDxyzt, "local_gauge_in_CCDxyzt")
    t = int(local_t)
    if isinstance(local_t, bool) or t != local_t:
        raise TypeError(f"local_t must be an integer, got {local_t!r}")
    extent_t = int(local_gauge_in_CCDxyzt.shape[6])
    if t < 0 or t >= extent_t:
        raise ValueError(f"local_t {t} outside local T={extent_t}")
    return _contiguous(local_gauge_in_CCDxyzt[:, :, :3, :, :, :, t])


def _source_selection(spin: int | None, color: int | None):
    spins = list(range(4)) if spin is None else [int(spin)]
    colors = list(range(3)) if color is None else [int(color)]
    if spin is not None and not 0 <= int(spin) < 4:
        raise ValueError(f"spin must be in [0,4), got {spin}")
    if color is not None and not 0 <= int(color) < 3:
        raise ValueError(f"color must be in [0,3), got {color}")
    return spins, colors


def get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
        whole_lat_size: Sequence[int], site: Sequence[int], *,
        spin: int | None = None, color: int | None = None,
        dtype: Any = np.complex128) -> np.ndarray:
    """Build canonical ``[4,3,X,Y,Z,T]`` point source at global ``site``."""
    whole = _tuple4(whole_lat_size, "whole_lat_size")
    if len(tuple(site)) != 4:
        raise ValueError(f"site must have four extents, got {site}")
    x, y, z, t = (int(v) for v in site)
    lx, ly, lz, lt = whole
    if not (0 <= x < lx and 0 <= y < ly and 0 <= z < lz and 0 <= t < lt):
        raise ValueError(f"site {site} outside lattice {whole}")
    spins, colors = _source_selection(spin, color)
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise TypeError(f"dtype must be complex64 or complex128, got {dtype}")
    source = np.zeros((4, 3, lx, ly, lz, lt), dtype=dt)
    for s in spins:
        for c in colors:
            source[s, c, x, y, z, t] = 1.0
    return np.ascontiguousarray(source)


def get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color(
        whole_lat_size: Sequence[int], time: int, *,
        spin: int | None = None, color: int | None = None,
        dtype: Any = np.complex128) -> np.ndarray:
    """Build canonical ``[4,3,X,Y,Z,T]`` wall source on the ``time`` slice."""
    whole = _tuple4(whole_lat_size, "whole_lat_size")
    t = int(time)
    if t < 0 or t >= whole[3]:
        raise ValueError(f"time {t} outside T={whole[3]}")
    spins, colors = _source_selection(spin, color)
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise TypeError(f"dtype must be complex64 or complex128, got {dtype}")
    source = np.zeros((4, 3, *whole), dtype=dt)
    for s in spins:
        for c in colors:
            source[s, c, :, :, :, t] = 1.0
    return np.ascontiguousarray(source)


def get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype(
        whole_lat_size: Sequence[int], seed: int, *,
        dtype: Any = np.complex128, spin: int | None = None,
        color: int | None = None) -> np.ndarray:
    """Build deterministic Gaussian random source in canonical ``SCXYZT``."""
    whole = _tuple4(whole_lat_size, "whole_lat_size")
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise TypeError(f"dtype must be complex64 or complex128, got {dtype}")
    _spins, _colors = _source_selection(spin, color)
    if spin is not None or color is not None:
        raise ValueError(
            "random source fills all spin/color components; omit spin/color")
    rng = np.random.default_rng(int(seed))
    real = rng.standard_normal((4, 3, *whole))
    imag = rng.standard_normal((4, 3, *whole))
    return np.ascontiguousarray((real + 1j * imag).astype(dt))


def get_whole_laplace_eigen_source_in_SCXYZT_from_whole_laplace_eigen_in_CXYZ_and_spin_time(
        whole_laplace_eigen_in_CXYZ: Any,
        whole_lat_size: Sequence[int], *, spin: int, time: int,
        dtype: Any = np.complex128) -> np.ndarray:
    """Embed a global ``CXYZ`` Laplacian eigenvector as a spin-projected source."""
    _complex_array(whole_laplace_eigen_in_CXYZ,
                   "whole_laplace_eigen_in_CXYZ")
    spatial = _validate_eigen_CXYZ(
        whole_laplace_eigen_in_CXYZ, "whole_laplace_eigen_in_CXYZ")
    whole = _tuple4(whole_lat_size, "whole_lat_size")
    if spatial != whole[:3]:
        raise ValueError(
            f"eigenvector spatial shape {spatial} != whole spatial {whole[:3]}")
    if not 0 <= int(spin) < 4:
        raise ValueError(f"spin must be in [0,4), got {spin}")
    t = int(time)
    if t < 0 or t >= whole[3]:
        raise ValueError(f"time {t} outside T={whole[3]}")
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise TypeError(f"dtype must be complex64 or complex128, got {dtype}")
    source = np.zeros((4, 3, *whole), dtype=dt)
    source[int(spin), :, :, :, :, t] = np.asarray(
        whole_laplace_eigen_in_CXYZ, dtype=dt)
    return np.ascontiguousarray(source)


def get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V(
        fermion_in_SCXYZT: Any, spin_basis_matrix_V: Any) -> Any:
    """Rotate the spin axis of a canonical fermion by ``V`` (``out = V @ in``)."""
    _validate_whole_fermion(fermion_in_SCXYZT, "fermion_in_SCXYZT")
    if _is_torch(fermion_in_SCXYZT):
        torch = _torch_module()
        if _is_torch(spin_basis_matrix_V):
            matrix = spin_basis_matrix_V.to(
                device=fermion_in_SCXYZT.device,
                dtype=fermion_in_SCXYZT.dtype)
        else:
            matrix = torch.as_tensor(
                np.asarray(spin_basis_matrix_V,
                           dtype=np.complex128 if str(fermion_in_SCXYZT.dtype)
                           == "torch.complex128" else np.complex64),
                device=fermion_in_SCXYZT.device,
                dtype=fermion_in_SCXYZT.dtype)
        if tuple(int(v) for v in matrix.shape) != (4, 4):
            raise ValueError(
                f"spin_basis_matrix_V must be [4,4], got {tuple(matrix.shape)}")
        result = torch.tensordot(
            matrix, fermion_in_SCXYZT, dims=([1], [0]))
        return result.contiguous()
    matrix = np.asarray(
        spin_basis_matrix_V.detach().cpu().numpy()
        if _is_torch(spin_basis_matrix_V) else spin_basis_matrix_V,
        dtype=fermion_in_SCXYZT.dtype)
    if matrix.shape != (4, 4):
        raise ValueError(
            f"spin_basis_matrix_V must be [4,4], got {matrix.shape}")
    result = np.einsum("ij,j...->i...", matrix, fermion_in_SCXYZT,
                       optimize=True)
    return np.ascontiguousarray(result)


def get_fermion_in_SCXYZT_from_spin_basis_transformed_fermion_in_SCXYZT_and_V(
        transformed_fermion_in_SCXYZT: Any, spin_basis_matrix_V: Any) -> Any:
    """Inverse spin-basis rotation: apply ``V^dagger`` and return canonical."""
    _validate_whole_fermion(
        transformed_fermion_in_SCXYZT, "transformed_fermion_in_SCXYZT")
    if _is_torch(transformed_fermion_in_SCXYZT):
        torch = _torch_module()
        if _is_torch(spin_basis_matrix_V):
            matrix = spin_basis_matrix_V.to(
                device=transformed_fermion_in_SCXYZT.device,
                dtype=transformed_fermion_in_SCXYZT.dtype)
        else:
            matrix = torch.as_tensor(
                np.asarray(spin_basis_matrix_V,
                           dtype=np.complex128 if str(
                               transformed_fermion_in_SCXYZT.dtype)
                           == "torch.complex128" else np.complex64),
                device=transformed_fermion_in_SCXYZT.device,
                dtype=transformed_fermion_in_SCXYZT.dtype)
        if tuple(int(v) for v in matrix.shape) != (4, 4):
            raise ValueError(
                f"spin_basis_matrix_V must be [4,4], got {tuple(matrix.shape)}")
        matrix = matrix.conj().transpose(0, 1)
        return torch.tensordot(
            matrix, transformed_fermion_in_SCXYZT,
            dims=([1], [0])).contiguous()
    matrix = np.conj(np.asarray(
        spin_basis_matrix_V.detach().cpu().numpy()
        if _is_torch(spin_basis_matrix_V) else spin_basis_matrix_V,
        dtype=transformed_fermion_in_SCXYZT.dtype)).T
    if matrix.shape != (4, 4):
        raise ValueError(
            f"spin_basis_matrix_V must be [4,4], got {matrix.shape}")
    result = np.einsum("ij,j...->i...", matrix,
                       transformed_fermion_in_SCXYZT, optimize=True)
    return np.ascontiguousarray(result)


def get_momentum_modes_in_pxyz_from_Q2(Q2: int) -> list[tuple[int, int, int]]:
    """Return integer momentum triples ``(px,py,pz)`` with ``px^2+py^2+pz^2=Q2``.

    Order matches the historical ``include_momentum.get_pmodes`` traversal
    (outer loop is the component used as ``pz`` in the old scripts); each
    triple is returned in standard ``(px,py,pz)`` order.
    """
    q2 = int(Q2)
    if isinstance(Q2, bool) or q2 != Q2 or q2 < 0:
        raise ValueError(f"Q2 must be a nonnegative integer, got {Q2!r}")
    max_value = int(math.sqrt(q2)) + 1
    modes: list[tuple[int, int, int]] = []
    for pz in range(-max_value - 1, max_value + 1):
        for py in range(-max_value - 1, max_value + 1):
            for px in range(-max_value - 1, max_value + 1):
                if pz * pz + py * py + px * px == q2:
                    modes.append((px, py, pz))
    return modes


def get_momentum_phase_in_zyx_from_pxyz_and_lat_size(
        p_in_pxyz: Sequence[int], lat_size_in_xyz: Sequence[int],
        origin_in_xyz: Sequence[int] | None = None, *,
        dtype: Any = np.complex128) -> np.ndarray:
    """Momentum phase field ``exp(-2*pi*i * p.x / L)`` in ``[Z,Y,X]`` order.

    ``origin_in_xyz`` is the global coordinate of local index ``(0,0,0)`` so
    distributed ranks get the correct global phase.
    """
    if len(tuple(p_in_pxyz)) != 3:
        raise ValueError(f"p_in_pxyz must have three components, got {p_in_pxyz}")
    px, py, pz = (int(v) for v in p_in_pxyz)
    if len(tuple(lat_size_in_xyz)) != 3:
        raise ValueError(
            f"lat_size_in_xyz must have three extents, got {lat_size_in_xyz}")
    lx, ly, lz = (int(v) for v in lat_size_in_xyz)
    if min(lx, ly, lz) <= 0:
        raise ValueError(f"lat_size_in_xyz must be positive, got {(lx, ly, lz)}")
    origin = (0, 0, 0) if origin_in_xyz is None else tuple(
        int(v) for v in origin_in_xyz)
    if len(origin) != 3:
        raise ValueError(f"origin_in_xyz must have three extents, got {origin}")
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise TypeError(f"dtype must be complex64 or complex128, got {dtype}")
    x = origin[0] + np.arange(lx, dtype=np.float64)
    y = origin[1] + np.arange(ly, dtype=np.float64)
    z = origin[2] + np.arange(lz, dtype=np.float64)
    phase = np.exp(
        -2.0j * np.pi * (
            px * x[None, None, :] / lx
            + py * y[None, :, None] / ly
            + pz * z[:, None, None] / lz))
    return np.ascontiguousarray(phase.astype(dt))


def get_gamma_matrix_in_SS_from_gamma_index(
        gamma_index: int, *, dtype: Any = np.complex128) -> np.ndarray:
    """Return one of the 16 ``4x4`` gamma matrices in historical index order.

    Index 0 is the identity, bits 0..3 select ``gamma_x, gamma_y, gamma_z,
    gamma_t`` and index 15 is ``gamma_5`` (the ``include_phys.gamma`` /
    ``pyqcu.lattice.gamma`` convention).
    """
    value = int(gamma_index)
    if isinstance(gamma_index, bool) or value != gamma_index or not 0 <= value < 16:
        raise ValueError(f"gamma_index must be in [0,16), got {gamma_index!r}")
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise TypeError(f"dtype must be complex64 or complex128, got {dtype}")
    from pyqcu import lattice
    singles = [
        lattice.gamma[lattice.wards[axis]].detach().cpu().numpy().astype(
            np.complex128)
        for axis in ("x", "y", "z", "t")
    ]
    matrix = np.eye(4, dtype=np.complex128)
    for bit, single in enumerate(singles):
        if value & (1 << bit):
            matrix = matrix @ single
    return np.ascontiguousarray(matrix.astype(dt))


def get_boundary_phase_in_xyzt_from_t_boundary(
        t_boundary: int | float) -> tuple[int, int, int, int]:
    """Expand a single ``t_boundary`` (+1/-1) to the 4D boundary phase."""
    value = float(t_boundary)
    if value not in (-1.0, 1.0):
        raise ValueError(f"t_boundary must be +1 or -1, got {t_boundary!r}")
    return (1, 1, 1, int(value))


def get_boundary_phase_word_from_boundary_phase(
        boundary_phase: Sequence[int] | None) -> int:
    """Encode a four-direction ±1 boundary phase into the 4-bit ABI word."""
    from pyqcu import tools as _tools
    return int(_tools.encode_boundary_phase(boundary_phase))


def get_sha256_from_file(path_value: str | os.PathLike[str]) -> str:
    """Return the lowercase SHA-256 digest of a file (streamed)."""
    import hashlib
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(fermion_in_SCXYZT: Any) -> float:
    """Return the squared L2 norm ``sum |x|^2`` of a canonical fermion."""
    _validate_whole_fermion(fermion_in_SCXYZT, "fermion_in_SCXYZT")
    if _is_torch(fermion_in_SCXYZT):
        torch = _torch_module()
        value = torch.sum(
            fermion_in_SCXYZT.real * fermion_in_SCXYZT.real
            + fermion_in_SCXYZT.imag * fermion_in_SCXYZT.imag)
        return float(value.detach().cpu().item())
    return float(np.sum(
        np.abs(fermion_in_SCXYZT) ** 2))


def get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT(
        fermion_a_in_SCXYZT: Any, fermion_b_in_SCXYZT: Any) -> float:
    """Return ``||a-b|| / max(||b||, 1e-300)`` for two canonical fermions."""
    shape_a = _validate_whole_fermion(
        fermion_a_in_SCXYZT, "fermion_a_in_SCXYZT")
    shape_b = _validate_whole_fermion(
        fermion_b_in_SCXYZT, "fermion_b_in_SCXYZT")
    if shape_a != shape_b:
        raise ValueError(
            f"fermion spatial shapes differ: {shape_a} vs {shape_b}")
    if _is_torch(fermion_a_in_SCXYZT) != _is_torch(fermion_b_in_SCXYZT):
        raise TypeError("fermion_a and fermion_b must both be Torch or NumPy")
    if _is_torch(fermion_a_in_SCXYZT):
        if fermion_a_in_SCXYZT.device != fermion_b_in_SCXYZT.device:
            raise TypeError("fermion_a and fermion_b must share device")
        torch = _torch_module()
        a = fermion_a_in_SCXYZT.to(dtype=torch.complex128)
        b = fermion_b_in_SCXYZT.to(dtype=torch.complex128)
        diff = torch.sum((a - b).real * (a - b).real
                         + (a - b).imag * (a - b).imag)
        base = torch.sum(b.real * b.real + b.imag * b.imag)
        return float(torch.sqrt(diff / torch.clamp(base, min=1e-300)).detach().cpu().item())
    a = np.asarray(fermion_a_in_SCXYZT, dtype=np.complex128)
    b = np.asarray(fermion_b_in_SCXYZT, dtype=np.complex128)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


# ---------------------------------------------------------------------------
# Whole perambulator / propagator file readers (writers are above)
# ---------------------------------------------------------------------------

def _validate_whole_SSEN(array: np.ndarray, name: str) -> np.ndarray:
    _complex_array(array, name)
    arr = np.ascontiguousarray(array)
    if arr.ndim != 4:
        raise ValueError(
            f"{name} must be [spin_out,spin_in,eigen,source], got {arr.shape}")
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(
            f"{name} spin_out {arr.shape[0]} != spin_in {arr.shape[1]}")
    return arr


def get_whole_perambulator_in_SSEN_from_npy_whole_perambulator_in_SSEN(
        npy_path: str | os.PathLike[str]) -> np.ndarray:
    """Read a global ``SSEN`` perambulator ``.npy`` file."""
    return _validate_whole_SSEN(
        _read_npy_array(npy_path, "npy_whole_perambulator_in_SSEN"),
        "npy_whole_perambulator_in_SSEN")


def get_whole_perambulator_in_SSEN_from_hdf5_whole_perambulator_in_SSEN(
        hdf5_path: str | os.PathLike[str], *,
        dataset: str = "data") -> np.ndarray:
    """Read a global ``SSEN`` perambulator HDF5 dataset."""
    return _validate_whole_SSEN(
        _read_h5_array(hdf5_path, "hdf5_whole_perambulator_in_SSEN",
                       dataset=dataset),
        "hdf5_whole_perambulator_in_SSEN")


def _validate_whole_TSSEE(array: np.ndarray, name: str) -> np.ndarray:
    _complex_array(array, name)
    arr = np.ascontiguousarray(array)
    if arr.ndim != 5:
        raise ValueError(
            f"{name} must be [T,spin_out,spin_in,eigen_sink,eigen_source], "
            f"got {arr.shape}")
    if arr.shape[1] != arr.shape[2]:
        raise ValueError(
            f"{name} spin_out {arr.shape[1]} != spin_in {arr.shape[2]}")
    return arr


def get_whole_perambulator_in_TSSEE_from_npy_whole_perambulator_in_TSSEE(
        npy_path: str | os.PathLike[str]) -> np.ndarray:
    """Read a global ``TSSEE`` perambulator ``.npy`` file."""
    return _validate_whole_TSSEE(
        _read_npy_array(npy_path, "npy_whole_perambulator_in_TSSEE"),
        "npy_whole_perambulator_in_TSSEE")


def get_whole_perambulator_in_TSSEE_from_hdf5_whole_perambulator_in_TSSEE(
        hdf5_path: str | os.PathLike[str], *,
        dataset: str = "data") -> np.ndarray:
    """Read a global ``TSSEE`` perambulator HDF5 dataset."""
    return _validate_whole_TSSEE(
        _read_h5_array(hdf5_path, "hdf5_whole_perambulator_in_TSSEE",
                       dataset=dataset),
        "hdf5_whole_perambulator_in_TSSEE")


def _validate_whole_12SC(array: np.ndarray, name: str) -> np.ndarray:
    _complex_array(array, name)
    arr = np.ascontiguousarray(array)
    if arr.ndim != 7 or arr.shape[:3] != (12, 4, 3):
        raise ValueError(
            f"{name} must be [12,spin=4,color=3,X,Y,Z,T], got {arr.shape}")
    return arr


def get_whole_propagator_in_12SCXYZT_from_npy_whole_propagator_in_12SCXYZT(
        npy_path: str | os.PathLike[str]) -> np.ndarray:
    """Read a global ``12SCXYZT`` point-source propagator ``.npy`` file."""
    return _validate_whole_12SC(
        _read_npy_array(npy_path, "npy_whole_propagator_in_12SCXYZT"),
        "npy_whole_propagator_in_12SCXYZT")


def get_whole_propagator_in_12SCXYZT_from_hdf5_whole_propagator_in_12SCXYZT(
        hdf5_path: str | os.PathLike[str], *,
        dataset: str = "data") -> np.ndarray:
    """Read a global ``12SCXYZT`` point-source propagator HDF5 dataset."""
    return _validate_whole_12SC(
        _read_h5_array(hdf5_path, "hdf5_whole_propagator_in_12SCXYZT",
                       dataset=dataset),
        "hdf5_whole_propagator_in_12SCXYZT")
