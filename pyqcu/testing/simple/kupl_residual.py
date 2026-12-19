#!/usr/bin/env python3
"""Distributed, independent true residual for multi-rank KUPL fields.

KUPL distributes a periodic 4D lattice over an MPI process grid.  Each rank
owns one **rank-local block** (also called a *rank-local slab* in the I/O and
native-test code; see ``docs/dims.md``) and stores fermions/gauge links in the
parity-compressed layout ``[parity, ..., x, y, z, t/2]``.  This is not the
``prefix sub-volume`` used by prepare_case/solve_case to truncate an input
lattice, nor a parity/coarse ``sublattice``.  This module reconstructs the
full Wilson-Clover operator on every rank using only NumPy: it assembles the
local full-site fields, exchanges the one-site boundary planes and the
backward gauge links through MPI, applies the operator in a vectorised way,
and finally Allreduces the local residual norms.

The operator convention matches ``kupl_bistabcg.relative_full_residual`` and
therefore the single-rank independent check::

    M psi = C psi - kappa * D_bare psi,
    D_bare psi = sum_mu [(I - gamma_mu) U_mu(x) psi(x+mu)
                         + (I + gamma_mu) U_mu(x-mu)^dag psi(x-mu)].

All directions are periodic, as in the single-rank reference.  The half-time
indexing and parity selection require even local extents along every axis;
``kupl_multigrid._rank_geometry`` already enforces that for KUPL.

Observed (remote L48, 2026-11-17): being independent makes this expensive --
complex128, single-threaded NumPy and 12 blocking ``sendrecv`` halo exchanges.
It cost 139.8 s against a 183.0 s solve and 161.7 s against a 110.4 s MG
solve, so the reported ``residual_seconds`` can dominate a row.  It is not part
of the solver and must not be added to the solver ``wall_seconds``.
"""

from __future__ import annotations

import numpy as np

try:
    from ._common import kupl_fermion_to_qcu, kupl_gauge_to_qcu
    from .kupl_bistabcg import gamma_matrix
except ImportError:  # pragma: no cover - direct script execution
    from _common import kupl_fermion_to_qcu, kupl_gauge_to_qcu
    from kupl_bistabcg import gamma_matrix


SPIN_AXIS = 0
LATTICE_AXES = (1, 2, 3, 4)
# Gauge links carry two colour axes before the four lattice axes.
LINK_AXES = (2, 3, 4, 5)


def _neighbor(coordinate: tuple[int, int, int, int],
              grid: tuple[int, int, int, int], axis: int,
              offset: int) -> int:
    target = list(coordinate)
    target[axis] = (target[axis] + offset) % grid[axis]
    return int(np.ravel_multi_index(target, grid, order="C"))


def _plane(array: np.ndarray, axis: int, side: int,
           axes: tuple[int, int, int, int] = LATTICE_AXES) -> np.ndarray:
    """Return the first (``side=0``) or last (``side=-1``) lattice plane."""
    index = [slice(None)] * array.ndim
    index[axes[axis]] = side
    return np.ascontiguousarray(array[tuple(index)])


def _shift_plus(array: np.ndarray, axis: int, halo: np.ndarray,
                axes: tuple[int, int, int, int] = LATTICE_AXES) -> np.ndarray:
    """Shift ``array`` one site towards +axis, inserting a neighbour plane."""
    out = np.empty_like(array)
    index = [slice(None)] * array.ndim
    source = [slice(None)] * array.ndim
    index[axes[axis]] = slice(0, -1)
    source[axes[axis]] = slice(1, None)
    out[tuple(index)] = array[tuple(source)]
    index[axes[axis]] = -1
    out[tuple(index)] = halo
    return out


def _shift_minus(array: np.ndarray, axis: int, halo: np.ndarray,
                 axes: tuple[int, int, int, int] = LATTICE_AXES) -> np.ndarray:
    """Shift ``array`` one site towards -axis, inserting a neighbour plane."""
    out = np.empty_like(array)
    index = [slice(None)] * array.ndim
    source = [slice(None)] * array.ndim
    index[axes[axis]] = slice(1, None)
    source[axes[axis]] = slice(0, -1)
    out[tuple(index)] = array[tuple(source)]
    index[axes[axis]] = 0
    out[tuple(index)] = halo
    return out


def _exchange_planes(array: np.ndarray, axis: int,
                     coordinate: tuple[int, int, int, int],
                     grid: tuple[int, int, int, int],
                     comm,
                     axes: tuple[int, int, int, int] = LATTICE_AXES
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Exchange the first and last planes with the two axis neighbours.

    Returns ``(halo_plus, halo_minus)`` where ``halo_plus`` is the first plane
    of the +axis neighbour and ``halo_minus`` is the last plane of the -axis
    neighbour.  With a single rank along ``axis`` the local periodic planes are
    returned directly.
    """
    first = _plane(array, axis, 0, axes)
    last = _plane(array, axis, -1, axes)
    if grid[axis] == 1:
        return first, last
    plus = _neighbor(coordinate, grid, axis, +1)
    minus = _neighbor(coordinate, grid, axis, -1)
    # Our first plane belongs to the - neighbour; receive the + neighbour's
    # first plane.  Then our last plane belongs to the + neighbour; receive the
    # - neighbour's last plane.  When a process-grid axis has size 2 the + and
    # - neighbours are the same rank, so the two exchanges must carry distinct
    # tags or the second pickled plane can match the first receive and fail to
    # unpickle ("invalid load key").
    halo_plus = comm.sendrecv(first, dest=minus, sendtag=7000 + 2 * axis,
                              source=plus, recvtag=7000 + 2 * axis)
    halo_minus = comm.sendrecv(last, dest=plus, sendtag=7001 + 2 * axis,
                               source=minus, recvtag=7001 + 2 * axis)
    return np.ascontiguousarray(halo_plus), np.ascontiguousarray(halo_minus)


def _apply_hop(psi: np.ndarray, gauge: np.ndarray,
               coordinate: tuple[int, int, int, int],
               grid: tuple[int, int, int, int], comm,
               phase: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Apply ``D_bare`` to a local full-site field ``[12,x,y,z,t]``.

    ``phase`` is the four-direction global boundary phase.  A hop crossing the
    global boundary is negated exactly when this rank sits on that edge; the
    halo exchange supplies the wrapped neighbour, so only the sign differs
    from the periodic operator.
    """
    if psi.shape[0] != 12:
        raise ValueError(f"expected 12 spin-color components, got {psi.shape}")
    dims = psi.shape[1:]
    boundary_phase = (1, 1, 1, 1) if phase is None else tuple(int(v) for v in phase)
    if len(boundary_phase) != 4 or any(v not in (-1, 1) for v in boundary_phase):
        raise ValueError("phase must be four components of +1/-1")
    output = np.zeros((12, *dims), dtype=np.complex128)

    for direction in range(4):
        # ``gauge`` is [color_out,color_in,dir,x,y,z,t].
        link = gauge[:, :, direction]
        psi_plus, psi_minus = _exchange_planes(
            psi, direction, coordinate, grid, comm)
        link_minus = _exchange_planes(
            link, direction, coordinate, grid, comm, LINK_AXES)[1]

        # Forward: (I - gamma_mu) U_mu(x) psi(x+mu).
        shifted = _shift_plus(psi, direction, psi_plus)
        transported = np.einsum(
            "abn,sbn->san", link.reshape(3, 3, -1),
            shifted.reshape(12, -1).reshape(4, 3, -1))
        if (boundary_phase[direction] < 0 and
                coordinate[direction] == grid[direction] - 1):
            mask = np.ones(dims, dtype=np.float64)
            mask[(slice(None),) * direction + (dims[direction] - 1,)] = -1.0
            transported = transported * mask.reshape(-1)[None, None, :]
        gamma = np.eye(4, dtype=np.complex128) - gamma_matrix(direction)
        output += np.einsum(
            "st,tcn->scn", gamma, transported).reshape(12, *dims)

        # Backward: (I + gamma_mu) U_mu(x-mu)^dag psi(x-mu).
        shifted = _shift_minus(psi, direction, psi_minus)
        link_b = _shift_minus(link, direction, link_minus, LINK_AXES)
        transported = np.einsum(
            "ban,sbn->san", np.conj(link_b.reshape(3, 3, -1)),
            shifted.reshape(12, -1).reshape(4, 3, -1))
        if (boundary_phase[direction] < 0 and coordinate[direction] == 0):
            mask = np.ones(dims, dtype=np.float64)
            mask[(slice(None),) * direction + (0,)] = -1.0
            transported = transported * mask.reshape(-1)[None, None, :]
        gamma = np.eye(4, dtype=np.complex128) + gamma_matrix(direction)
        output += np.einsum(
            "st,tcn->scn", gamma, transported).reshape(12, *dims)
    return output


def distributed_relative_residual(
        solution: np.ndarray, source: np.ndarray, gauge: np.ndarray,
        clover_even: np.ndarray, clover_odd: np.ndarray, kappa: float,
        comm, coordinate: tuple[int, int, int, int],
        grid: tuple[int, int, int, int],
        phase: tuple[int, int, int, int] | None = None) -> float:
    """Return the global relative true residual on an MPI process grid.

    ``solution``/``source`` are KUPL parity blocks
    ``[2,12,lx,ly,lz,lt/2]``; ``gauge`` is
    ``[2,3,3,4,lx,ly,lz,lt/2]``; the clover arrays are
    ``[4,3,4,3,lx,ly,lz,lt/2]``.  The result is identical to the single-rank
    NumPy reference up to floating-point reduction order.
    """
    return distributed_relative_residual_streaming(
        solution, source, gauge,
        lambda target: clover_even if target == 0 else clover_odd,
        kappa, comm, coordinate, grid, phase=phase)


def distributed_relative_residual_streaming(
        solution: np.ndarray, source: np.ndarray, gauge: np.ndarray,
        clover_provider, kappa: float, comm,
        coordinate: tuple[int, int, int, int],
        grid: tuple[int, int, int, int],
        phase: tuple[int, int, int, int] | None = None) -> float:
    """Compute the true residual while materializing one Clover parity at a time."""
    psi = kupl_fermion_to_qcu(solution).astype(np.complex128)
    rhs = kupl_fermion_to_qcu(source).astype(np.complex128)
    links = kupl_gauge_to_qcu(gauge).astype(np.complex128)
    dims = psi.shape[2:]
    psi = np.ascontiguousarray(psi.reshape(12, *dims))
    rhs = np.ascontiguousarray(rhs.reshape(12, *dims))
    links = np.ascontiguousarray(links)

    dslash = _apply_hop(psi, links, coordinate, grid, comm, phase=phase)

    xs, ys, zs, ts = np.indices(dims, dtype=np.int16)
    parity = ((xs + ys + zs + ts) & 1).reshape(-1)
    flat_psi = psi.reshape(12, -1)
    flat_rhs = rhs.reshape(12, -1)
    flat_dslash = dslash.reshape(12, -1)

    numerator = 0.0
    denominator = 0.0
    for target in range(2):
        mask = parity == target
        onsite = np.asarray(clover_provider(target)).reshape(12, 12, -1)
        matrix = np.ascontiguousarray(onsite.astype(np.complex128))
        solution_block = np.ascontiguousarray(flat_psi[:, mask])
        source_block = flat_rhs[:, mask]
        residual = (np.einsum("rsn,sn->rn", matrix, solution_block) -
                    kappa * flat_dslash[:, mask] - source_block)
        numerator += float(np.linalg.norm(residual) ** 2)
        denominator += float(np.linalg.norm(source_block) ** 2)
        del onsite, matrix, solution_block, residual
    if comm is not None:
        numerator = float(comm.allreduce(numerator))
        denominator = float(comm.allreduce(denominator))
    return float(np.sqrt(numerator) /
                 max(np.sqrt(denominator), np.finfo(float).tiny))


def publish_solution(solution: np.ndarray, lattice: tuple[int, int, int, int],
                     grid: tuple[int, int, int, int],
                     starts: tuple[int, int, int, int], comm, path,
                     metadata=None) -> str:
    """Write one domain-local KUPL solution as a global HDF5 artifact.

    ``solution`` is the native parity-compact block
    ``[2, 12, X, Y, Z, T/2]`` (the same layout the C++ returns).  With an
    MPI-enabled ``h5py`` and more than one rank, every rank expands its own
    block and writes its slab through ``driver='mpio'`` into
    ``<path>.partial``; rank 0 renames it after a barrier.  That removes the
    whole-solution gather to rank 0 (L32 c128 ~1.6 GB, L48 ~4 GB).

    Without MPI-enabled ``h5py`` (or on one rank) the historical path is kept:
    :func:`gather_solution` assembles the field on rank 0 and ``write_h5``
    writes it.  Returns ``"mpio"`` or ``"gather"`` for the caller's report.
    """
    import os
    from pathlib import Path

    import h5py

    local_full = kupl_fermion_to_qcu(solution)
    local_shape = tuple(int(v) for v in local_full.shape[-4:])
    lattice = tuple(int(v) for v in lattice)
    grid = tuple(int(v) for v in grid)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    rank = 0 if comm is None else int(comm.Get_rank())
    size = 1 if comm is None else int(comm.Get_size())
    attributes = {"format": "pyqcu.simple.v1", "source_path": str(partial)}
    if metadata:
        attributes.update(metadata)

    def rename_published() -> None:
        """Move the staged file into place on rank 0, releasing every rank.

        A rank-0 rename failure must not leave the others blocked in a
        barrier; the error text is allgathered so every rank raises the same
        exception.
        """
        if comm is None:
            os.replace(partial, target)
            return
        rename_error = None
        if rank == 0:
            try:
                os.replace(partial, target)
            except OSError as exc:
                rename_error = f"{type(exc).__name__}: {exc}"
                try:
                    partial.unlink()
                except OSError:
                    pass
        errors = comm.allgather(rename_error)
        first_error = next((text for text in errors if text), None)
        if first_error:
            raise RuntimeError(f"publishing {target} failed: {first_error}")

    if size > 1 and h5py.get_config().mpi:
        coordinate = tuple(
            int(v) for v in np.unravel_index(rank, grid, order="C"))
        expected = tuple(
            coordinate[axis] * local_shape[axis] for axis in range(4))
        passed = tuple(int(v) for v in starts)
        problem = ""
        if passed != expected:
            problem = (
                f"rank {rank} local_starts {list(passed)} disagree with the "
                f"grid placement {list(expected)}; a slab written there would "
                f"be permuted")
        elif local_shape != tuple(
                lattice[axis] // grid[axis] for axis in range(4)):
            problem = (
                f"local block {list(local_shape)} is not lattice "
                f"{list(lattice)} // grid {list(grid)}")
        # Fail on every rank together: a rank that raises alone would leave
        # the others blocked inside the collective file open.
        problems = comm.allgather(problem)
        first_problem = next((text for text in problems if text), "")
        if first_problem:
            raise RuntimeError(first_problem)
        try:
            # Chunk aligned to one (spin,color) plane of this rank's slab.
            # A contiguous dataset makes a t-split slab strided in the file
            # (t is the fastest axis) and MPI-IO then needs minutes for
            # 170 MB, while an x/y/z slab is contiguous (CUDA-side fix
            # 2026-12-12: 0.175 s with slab-aligned chunks).  With
            # slab-aligned chunks every rank writes whole, disjoint chunks
            # for every decomposition; the on-disk data is unchanged.
            local_shape_tuple = tuple(int(v) for v in local_shape)
            with h5py.File(partial, "w", driver="mpio", comm=comm) as handle:
                dataset = handle.create_dataset(
                    "data", shape=(4, 3, *lattice), dtype=local_full.dtype,
                    chunks=(1, 1, *local_shape_tuple))
                selection = (slice(None), slice(None)) + tuple(
                    slice(expected[axis], expected[axis] + local_shape[axis])
                    for axis in range(4))
                dataset[selection] = local_full
                for key, value in attributes.items():
                    if value is not None:
                        handle.attrs[key] = value
        except BaseException:
            if rank == 0:
                try:
                    partial.unlink()
                except OSError:
                    pass
            raise
        comm.Barrier()
        rename_published()
        return "mpio"

    try:
        from ._common import write_h5
    except ImportError:  # pragma: no cover - direct script execution
        from _common import write_h5

    full = gather_solution(solution, lattice, grid, starts, comm)
    if rank == 0:
        write_h5(partial, full, metadata=metadata)
    rename_published()
    return "gather"


def gather_solution(solution: np.ndarray, lattice: tuple[int, int, int, int],
                    grid: tuple[int, int, int, int],
                    starts: tuple[int, int, int, int], comm):
    """Gather local KUPL solution blocks into one full QCU field on rank 0."""
    local = kupl_fermion_to_qcu(solution)
    local_shape = local.shape[-4:]
    if comm is None:
        return local
    parts = comm.gather(local, root=0)
    if comm.Get_rank() != 0:
        return None
    full = np.zeros((4, 3, *lattice), dtype=local.dtype)
    for rank, part in enumerate(parts):
        coordinate = tuple(
            int(value) for value in np.unravel_index(rank, grid, order="C"))
        rank_starts = tuple(
            coordinate[axis] * local_shape[axis] for axis in range(4))
        slices = tuple(
            slice(rank_starts[axis], rank_starts[axis] + local_shape[axis])
            for axis in range(4))
        full[(slice(None), slice(None)) + slices] = part
    return full
