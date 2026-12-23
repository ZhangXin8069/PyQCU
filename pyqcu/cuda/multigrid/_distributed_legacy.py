"""Distributed Legacy-MG overlap-patch setup for the shipped mrhs facade.

This ports the production distributed patch assembly (per-rank blocked
null-vector exchange, periodic gauge patch, local tagged 33-tensor Galerkin
stencil, rank-local slab extraction) into the shipped package so
``pyqcu.mrhs`` no longer repeats the full global stencil build on every rank.
It never reads or writes an MG cache.  Patch null vectors are copied to the
device before gauge-patch assembly and released after block
orthonormalization; patch Clover/gauge staging is released before slab
slicing so L32/L48 setups fit 16 GB DCUs.  ``local_gauge_full`` may be a CPU
tensor (the ``--cpu-gauge`` path) to avoid keeping a full c128 gauge copy on
device during setup.
"""
from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np


def _local_geometry(lattice: Sequence[int], grid: Sequence[int], rank: int
                    ) -> tuple[tuple[int, int, int, int],
                               tuple[int, int, int, int],
                               tuple[int, int, int, int]]:
    """Return (local_shape, starts, coordinate) in the native QCU rank order."""
    lattice = tuple(int(v) for v in lattice)
    grid = tuple(int(v) for v in grid)
    rank = int(rank)
    if rank < 0 or rank >= int(np.prod(grid)):
        raise ValueError(f"rank {rank} is outside process grid {grid}")
    if any(lattice[axis] % grid[axis] for axis in range(4)):
        raise ValueError(f"lattice {lattice} is not divisible by grid {grid}")
    local = tuple(lattice[axis] // grid[axis] for axis in range(4))
    if any(extent % 2 for extent in local):
        raise ValueError(f"local lattice must be even in every axis: {local}")
    coordinate = tuple(
        int(value) for value in np.unravel_index(rank, grid, order="C"))
    starts = tuple(coordinate[axis] * local[axis] for axis in range(4))
    return local, starts, coordinate  # type: ignore[return-value]


local_geometry = _local_geometry


def _asset_coarse_step(mg_grid: Sequence[int], axis: int) -> int:
    """Return the physical-fine to cache-coarse stride for one axis."""
    return int(mg_grid[axis]) * (2 if axis == 3 else 1)


def _periodic_dataset_ranges(start: int, extent: int, global_extent: int,
                             *, max_extent: int | None = None
                             ) -> list[tuple[slice, slice]]:
    """Split a cyclic dataset interval into bounded contiguous reads."""
    if extent <= 0 or extent > global_extent:
        raise ValueError(
            f"invalid periodic interval start={start} extent={extent} "
            f"global={global_extent}")
    source = int(start) % global_extent
    destination = 0
    remaining = int(extent)
    ranges: list[tuple[slice, slice]] = []
    while remaining:
        width = min(remaining, global_extent - source)
        if max_extent is not None:
            width = min(width, int(max_extent))
        ranges.append((
            slice(source, source + width),
            slice(destination, destination + width),
        ))
        source = (source + width) % global_extent
        destination += width
        remaining -= width
    return ranges


def _patch_axis(global_extent: int, local_extent: int, coordinate: int,
                block: int) -> tuple[int, int, int]:
    """Return (start, extent, center) of the cyclic overlap patch."""
    halo = 2 * block
    desired = local_extent + 2 * halo
    if desired <= global_extent:
        start = (coordinate * local_extent - halo) % global_extent
        center = halo
        return start, desired, center
    if global_extent % block == 0:
        center = coordinate * local_extent
        return 0, global_extent, center
    raise ValueError(
        f"cannot build aligned overlap patch for global={global_extent} "
        f"local={local_extent} block={block}")


def _phase_safe_patch_axis(global_extent: int, local_extent: int,
                           coordinate: int, block: int, phase: int
                           ) -> tuple[int, int, int]:
    del phase
    return _patch_axis(global_extent, local_extent, coordinate, block)


def _boundary_sign_positions(patch_starts: Sequence[int],
                             patch_extent: Sequence[int],
                             lattice: Sequence[int],
                             phase: Sequence[int]) -> tuple[int, ...]:
    """Patch-local hop-sign positions for the tagged stencil build."""
    positions: list[int] = []
    for axis in range(4):
        extent = int(patch_extent[axis])
        if int(phase[axis]) == 1:
            positions.extend((-1, -1))
            continue
        index = ((int(lattice[axis]) - 1 - int(patch_starts[axis]))
                 % int(lattice[axis]))
        if index < extent:
            positions.extend(((index + 1) % extent, index))
        else:
            positions.extend((-1, -1))
    return tuple(positions)


def _lonv_block_view(lonv: np.ndarray, coord: Sequence[int]) -> np.ndarray:
    """Strided view of one blocked coarse block ``[E, 12, bx, by, bz, bt]``."""
    return lonv[:, :, coord[0], :, coord[1], :, coord[2], :, coord[3], :]


def _exchange_lonv_patch(
        local_lonv: np.ndarray,
        lattice: Sequence[int],
        grid: Sequence[int],
        mg_grid: Sequence[int],
        patch_starts: Sequence[int],
        patch_extent: Sequence[int],
        comm: Any,
        dtype: np.dtype,
        phase: Sequence[int] | None = None) -> np.ndarray:
    """Assemble the cyclic blocked-lonv patch from the rank-local tensors.

    In-run replacement for the dev cache builder's write-then-read file round
    trip: the blocked layout is ``[E, 12, Xc, bx, Yc, by, Zc, bz, Tc, bt]``
    with the local coarse extents on the even axes, and the patch is the
    cyclic coarse window ``[patch_starts, patch_starts + patch_extent)``.
    The exchange is an Alltoallv of whole coarse blocks; the block data is
    copied (the blocked layout makes a block a strided slice).

    The geometry is symmetric: every rank can enumerate every rank's patch,
    so no request metadata needs to be exchanged first.
    """
    E, sc = int(local_lonv.shape[0]), int(local_lonv.shape[1])
    block = tuple(int(local_lonv.shape[3 + 2 * axis]) for axis in range(4))
    local_coarse = tuple(
        int(local_lonv.shape[2 + 2 * axis]) for axis in range(4))
    step = tuple(_asset_coarse_step(mg_grid, axis) for axis in range(4))
    coarse_global = tuple(
        int(lattice[axis]) // step[axis] for axis in range(4))
    grid = tuple(int(value) for value in grid)
    size = int(comm.Get_size())
    rank = int(comm.Get_rank())
    my_coord = tuple(
        int(value) for value in np.unravel_index(rank, grid, order="C"))
    my_starts = tuple(my_coord[axis] * local_coarse[axis] for axis in range(4))
    block_elems = E * sc
    for value in block:
        block_elems *= value

    def owner_of(global_coord: tuple[int, ...]) -> int:
        coord = tuple(
            global_coord[axis] // local_coarse[axis] for axis in range(4))
        return int(np.ravel_multi_index(coord, grid, order="C"))

    def patch_spec(target_rank: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Coarse patch window of one rank, from the shared halo convention.

        Every rank must enumerate every rank's window, otherwise the send and
        receive block counts disagree and MPI aborts with MPI_ERR_TRUNCATE
        (the partial-t window is rank-dependent: rank r starts at
        (r*local_t - 2*mg_grid) mod lattice_t).
        """
        target_local, _, target_coord = local_geometry(
            lattice, grid, target_rank)
        signs = (tuple(int(value) for value in phase)
                 if phase is not None else (1, 1, 1, 1))
        spec = tuple(
            _phase_safe_patch_axis(
                int(lattice[axis]), int(target_local[axis]),
                int(target_coord[axis]), int(mg_grid[axis]), signs[axis])
            for axis in range(4))
        starts = tuple(
            int(item[0]) // step[axis] for axis, item in enumerate(spec))
        extent = tuple(
            int(item[1]) // step[axis] for axis, item in enumerate(spec))
        return starts, extent

    my_spec = patch_spec(rank)
    if (my_spec[0] != tuple(int(value) for value in patch_starts)
            or my_spec[1] != tuple(int(value) for value in patch_extent)):
        raise ValueError(
            f"lonv patch window {tuple(patch_starts)}/{tuple(patch_extent)} "
            f"does not match the shared geometry {my_spec}")

    def patch_blocks(target_rank: int) -> list[tuple[int, ...]]:
        starts, extent = patch_spec(target_rank)
        ranges = [
            _periodic_dataset_ranges(
                starts[axis] % coarse_global[axis],
                extent[axis], coarse_global[axis])
            for axis in range(4)
        ]
        blocks: list[tuple[int, ...]] = []
        for xs, _ in ranges[0]:
            for ys, _ in ranges[1]:
                for zs, _ in ranges[2]:
                    for ts, _ in ranges[3]:
                        for gx in range(xs.start, xs.stop):
                            for gy in range(ys.start, ys.stop):
                                for gz in range(zs.start, zs.stop):
                                    for gt in range(ts.start, ts.stop):
                                        blocks.append((gx, gy, gz, gt))
        return blocks

    patch_shape = (
        E, sc, int(patch_extent[0]), block[0], int(patch_extent[1]), block[1],
        int(patch_extent[2]), block[2], int(patch_extent[3]), block[3])
    spatial_direct = all(
        int(patch_extent[axis]) == local_coarse[axis]
        and int(my_starts[axis]) == int(patch_starts[axis])
        for axis in range(3))
    # The whole-layer spatial_direct path below computes its own layer
    # metadata; skip the per-block enumeration/sort on that path (the block
    # lists are only consumed by the fallback exchange).
    patches = None
    send_blocks = None
    recv_blocks = None
    if not spatial_direct:
        patches = [patch_blocks(target) for target in range(size)]
        send_blocks = [[] for _ in range(size)]
        recv_blocks = [[] for _ in range(size)]
        for target in range(size):
            if target == rank:
                continue
            for global_coord in patches[target]:
                if owner_of(global_coord) == rank:
                    send_blocks[target].append(global_coord)
        for global_coord in patches[rank]:
            owner = owner_of(global_coord)
            if owner != rank:
                recv_blocks[owner].append(global_coord)

        # Stream the exchange in bounded chunks.  A single Alltoallv with
        # every send and receive block resident needs ~2 GB at L48 (patch 2 GB
        # + send ~0.5 GB + recv ~1.5 GB), which pushed the 13.5 GB per-task
        # cgroup over the limit and OOM-killed the 8-rank L48 sample.  Both
        # sides sort the intersection by global block coordinate so chunk k
        # carries the same blocks on both ends (the send and receive lists are
        # the same set, but they are enumerated in different patch orders).
        for values in send_blocks:
            values.sort()
        for values in recv_blocks:
            values.sort()
    patch = np.empty(patch_shape, dtype=dtype)
    if spatial_direct:
        # When the patch carries the full spatial coarse extent at the rank's
        # origin (t-only decomposition), every spatial block is aligned.
        # Exchange whole local t layers instead of per-block chunks: each
        # layer is one contiguous payload and one strided assignment at both
        # ends (bitwise identical).
        layer_elems = int(patch.size // int(patch_extent[3]))
        layer_shape = patch_shape[:8] + (patch_shape[9],)
        import pyqcu.cann as _cann
        _torch = _cann.torch
        torch_local = _torch.from_numpy(local_lonv)
        torch_patch = _torch.from_numpy(patch)
        if os.environ.get("PYQCU_LONV_MERGE_LOCAL", "1") not in ("0", ""):
            # Copy consecutive local t layers as one strided run: the local
            # layout has Tc adjacent to bt, so a run of k layers is one
            # contiguous k*bt block per coarse site instead of k separate
            # 1*bt transfers (bitwise identical).
            runs: list[tuple[int, int, int]] = []
            run_layer = -1
            run_patch = -1
            run_count = 0
            for layer in range(local_coarse[3]):
                patch_t = (my_starts[3] + layer
                           - int(patch_starts[3])) % coarse_global[3]
                if patch_t >= int(patch_extent[3]):
                    if run_count:
                        runs.append((run_layer, run_patch, run_count))
                        run_count = 0
                    continue
                if (run_count and layer == run_layer + run_count
                        and patch_t == run_patch + run_count):
                    run_count += 1
                else:
                    if run_count:
                        runs.append((run_layer, run_patch, run_count))
                    run_layer, run_patch, run_count = layer, patch_t, 1
            if run_count:
                runs.append((run_layer, run_patch, run_count))
            for layer_start, patch_start, count in runs:
                torch_patch.narrow(8, patch_start, count).copy_(
                    torch_local.narrow(8, layer_start, count))
        else:
            for layer in range(local_coarse[3]):
                patch_t = (my_starts[3] + layer
                           - int(patch_starts[3])) % coarse_global[3]
                if patch_t >= int(patch_extent[3]):
                    continue
                torch_patch.select(8, patch_t).copy_(
                    torch_local.select(8, layer))
        my_global_layers = [
            (int(my_starts[3]) + layer) % coarse_global[3]
            for layer in range(local_coarse[3])]
        send_layers: list[list[int]] = [[] for _ in range(size)]
        recv_layers: list[list[tuple[int, int]]] = [[] for _ in range(size)]
        for target in range(size):
            if target == rank:
                continue
            tstarts, textent = patch_spec(target)
            tbase = int(tstarts[3]) % coarse_global[3]
            wanted = {
                (tbase + index) % coarse_global[3]
                for index in range(int(textent[3]))}
            pairs = sorted(
                (global_t, layer)
                for layer, global_t in enumerate(my_global_layers)
                if global_t in wanted
                and owner_of((0, 0, 0, global_t)) == rank)
            send_layers[target] = [layer for _, layer in pairs]
        for index in range(int(patch_extent[3])):
            global_t = (int(patch_starts[3]) + index) % coarse_global[3]
            owner = owner_of((0, 0, 0, global_t))
            if owner != rank:
                patch_t = (global_t - int(patch_starts[3])) % coarse_global[3]
                recv_layers[owner].append((global_t, patch_t))
        for owner in range(size):
            recv_layers[owner].sort(key=lambda item: item[0])
        send_counts = [
            len(layers) * layer_elems for layers in send_layers]
        recv_counts = [
            len(layers) * layer_elems for layers in recv_layers]
        send_displs = [0] * size
        recv_displs = [0] * size
        for index in range(1, size):
            send_displs[index] = (
                send_displs[index - 1] + send_counts[index - 1])
            recv_displs[index] = (
                recv_displs[index - 1] + recv_counts[index - 1])
        unpack_plan = None
        if (os.environ.get("PYQCU_LONV_PERMUTE_UNPACK", "1")
                not in ("0", "") and layer_elems > 0
                and all(len(layers) <= 1 for layers in recv_layers)):
            slots = []
            for owner in range(size):
                for _global_t, patch_t in recv_layers[owner]:
                    slots.append((patch_t, owner))
            if slots:
                slots.sort()
                positions = [patch_t for patch_t, _owner in slots]
                step = positions[1] - positions[0] if len(positions) > 1 else 1
                ok = step > 0 and positions[0] >= 0 and all(
                    positions[index] == positions[0] + index * step
                    for index in range(len(positions)))
                if ok:
                    recv_displs = [0] * size
                    for slot_index, (_patch_t, owner) in enumerate(slots):
                        recv_displs[owner] = slot_index * layer_elems
                    unpack_plan = (positions[0], step, len(positions))
        sendbuf = np.empty(sum(send_counts), dtype=dtype)
        torch_send = _torch.from_numpy(sendbuf)
        for target in range(size):
            offset = send_displs[target]
            for layer in send_layers[target]:
                torch_send.narrow(0, offset, layer_elems).view(
                    layer_shape).copy_(torch_local.select(8, layer))
                offset += layer_elems
        recvbuf = np.empty(sum(recv_counts), dtype=dtype)
        comm.Alltoallv(
            [sendbuf, (send_counts, send_displs)],
            [recvbuf, (recv_counts, recv_displs)])
        torch_recv = _torch.from_numpy(recvbuf)
        if unpack_plan is not None:
            first, step, count = unpack_plan
            src = torch_recv.view(
                (count,) + layer_shape).permute(1, 2, 3, 4, 5, 6, 7, 8, 0, 9)
            stop = first + step * (count - 1) + 1
            torch_patch[..., first:stop:step, :].copy_(src)
        else:
            for owner in range(size):
                offset = recv_displs[owner]
                for _global_t, patch_t in recv_layers[owner]:
                    torch_patch.select(8, patch_t).copy_(
                        torch_recv.narrow(0, offset, layer_elems).view(
                            layer_shape))
                    offset += layer_elems
        return patch
    else:
        for global_coord in patches[rank]:
            if owner_of(global_coord) != rank:
                continue
            patch_coord = tuple(
                (global_coord[axis] - int(patch_starts[axis]))
                % coarse_global[axis] for axis in range(4))
            local_coord = tuple(
                global_coord[axis] - my_starts[axis] for axis in range(4))
            patch[:, :, patch_coord[0], :, patch_coord[1], :,
                  patch_coord[2], :, patch_coord[3], :] = (
                      _lonv_block_view(local_lonv, local_coord))
    chunk_blocks = 16
    longest = max(
        [len(values) for values in send_blocks]
        + [len(values) for values in recv_blocks] + [0])
    # The chunk count must be identical on every rank (Alltoallv is
    # collective); the per-rank list lengths differ, so take the global max.
    from mpi4py import MPI as _MPI
    longest = int(comm.allreduce(longest, op=_MPI.MAX))
    for start in range(0, longest, chunk_blocks):
        send_counts = [
            (min(chunk_blocks, len(values) - start) * block_elems
             if len(values) > start else 0)
            for values in send_blocks]
        recv_counts = [
            (min(chunk_blocks, len(values) - start) * block_elems
             if len(values) > start else 0)
            for values in recv_blocks]
        send_displs = [0] * size
        recv_displs = [0] * size
        for index in range(1, size):
            send_displs[index] = (
                send_displs[index - 1] + send_counts[index - 1])
            recv_displs[index] = (
                recv_displs[index - 1] + recv_counts[index - 1])
        sendbuf = np.empty(sum(send_counts), dtype=dtype)
        for target in range(size):
            offset = send_displs[target]
            for global_coord in send_blocks[target][start:start + chunk_blocks]:
                local_coord = tuple(
                    global_coord[axis] - my_starts[axis] for axis in range(4))
                send_view = sendbuf[offset:offset + block_elems].reshape(
                    E, sc, block[0], block[1], block[2], block[3])
                send_view[...] = _lonv_block_view(local_lonv, local_coord)
                offset += block_elems
        recvbuf = np.empty(sum(recv_counts), dtype=dtype)
        comm.Alltoallv(
            [sendbuf, (send_counts, send_displs)],
            [recvbuf, (recv_counts, recv_displs)])
        for owner in range(size):
            offset = recv_displs[owner]
            for global_coord in recv_blocks[owner][start:start + chunk_blocks]:
                patch_coord = tuple(
                    (global_coord[axis] - int(patch_starts[axis]))
                    % coarse_global[axis] for axis in range(4))
                patch[:, :, patch_coord[0], :, patch_coord[1], :,
                      patch_coord[2], :, patch_coord[3], :] = recvbuf[
                          offset:offset + block_elems].reshape(
                              E, sc, block[0], block[1], block[2], block[3])
                offset += block_elems
    return patch



def _gauge_to_parity(gauge_full: np.ndarray) -> np.ndarray:
    """Convert full canonical gauge ``[3,3,4,x,y,z,t]`` to parity compact."""
    array = np.asarray(gauge_full)
    if array.ndim != 7 or array.shape[:3] != (3, 3, 4):
        raise ValueError("QCU gauge must be [color,color,dir,x,y,z,t]")
    x, y, z, t = array.shape[-4:]
    if t % 2:
        raise ValueError("parity gauge requires an even time extent")
    t2 = t // 2
    paired = array.reshape(3, 3, 4, x, y, z, t2, 2)
    output = np.empty((2, 3, 3, 4, x, y, z, t2), dtype=array.dtype)
    import pyqcu.cann as _cann
    torch = _cann.torch
    paired_t = torch.from_numpy(paired)
    output_t = torch.from_numpy(output)
    for xp in (0, 1):
        for yp in (0, 1):
            for zp in (0, 1):
                parity = (xp + yp + zp) & 1
                spatial = (
                    slice(None), slice(None), slice(None),
                    slice(xp, None, 2), slice(yp, None, 2),
                    slice(zp, None, 2), slice(None))
                if parity == 0:
                    output_t[0][spatial].copy_(paired_t[spatial + (0,)])
                    output_t[1][spatial].copy_(paired_t[spatial + (1,)])
                else:
                    output_t[0][spatial].copy_(paired_t[spatial + (1,)])
                    output_t[1][spatial].copy_(paired_t[spatial + (0,)])
    return output


def _gauge_patch_from_local(local_gauge_full: np.ndarray,
                            lattice: Sequence[int], grid: Sequence[int],
                            local_shape: Sequence[int],
                            patch_starts: Sequence[int],
                            patch_extent: Sequence[int],
                            comm: Any) -> np.ndarray:
    """Assemble one rank's periodic full-site gauge patch from local tensors."""
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    local_np = np.ascontiguousarray(local_gauge_full)
    if rank == 0:
        shape = tuple(int(v) for v in local_shape)
        if tuple(local_np.shape[-4:]) != shape:
            raise ValueError(
                f"local gauge shape {local_np.shape[-4:]} != {shape}")
    indices = [
        (int(patch_starts[axis]) + np.arange(int(patch_extent[axis])))
        % int(lattice[axis])
        for axis in range(4)
    ]
    patch = np.empty((3, 3, 4, *(int(v) for v in patch_extent)),
                     dtype=local_np.dtype)
    recv = np.empty_like(local_np) if size > 1 else None
    for source in range(size):
        if source == rank:
            buf = local_np
        else:
            buf = recv
        if size > 1:
            comm.Bcast(buf, root=source)
        source_local, source_starts, _ = _local_geometry(
            lattice, grid, source)
        positions = []
        source_positions = []
        for axis in range(4):
            owned = ((indices[axis] >= source_starts[axis])
                     & (indices[axis] < source_starts[axis] + source_local[axis]))
            pos = np.flatnonzero(owned)
            positions.append(pos)
            source_positions.append(
                indices[axis][pos] - source_starts[axis])
        if any(len(pos) == 0 for pos in positions):
            continue
        dst = (slice(None), slice(None), slice(None),
               *np.ix_(*positions))
        src = (slice(None), slice(None), slice(None),
               *np.ix_(*source_positions))
        patch[dst] = buf[src]
    return patch


def build_distributed_cuda_assets(
        *, runtime: Any, qcu_module: Any, define: Any,
        local_fields: tuple[Any, Any, Any, Any, Any],
        local_null: Any, local_gauge_full: Any,
        lattice: Sequence[int], grid: Sequence[int],
        local_shape: Sequence[int], mass: float, csw: float,
        dof: Sequence[int], mg_grid: Sequence[int], seed: int,
        atol: float, restart: int, coarse_max_iter: int,
        coarse_tol_factor: float, backend: str = "cuda"
        ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Build one two-level CUDA Legacy-MG hierarchy with the distributed
    overlap-patch setup and return the rank-local asset slabs."""
    import time
    from mpi4py import MPI

    import pyqcu.cann as _cann
    torch = _cann.torch
    from pyqcu import tools as _tools

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if size <= 1:
        raise ValueError("distributed patch builder requires MPI size > 1")
    lattice = tuple(int(v) for v in lattice)
    grid = tuple(int(v) for v in grid)
    local_shape = tuple(int(v) for v in local_shape)
    mg = tuple(int(v) for v in mg_grid)
    local_coarse0, _, coord = _local_geometry(lattice, grid, rank)
    if tuple(local_coarse0) != local_shape:
        raise ValueError(
            f"local_shape {local_shape} != lattice/grid {local_coarse0}")
    fine_odd_local = (local_shape[0], local_shape[1], local_shape[2],
                      local_shape[3] // 2)
    coarse_local = tuple(fine_odd_local[a] // mg[a] for a in range(4))
    if any(fine_odd_local[a] % mg[a] for a in range(4)):
        raise ValueError(
            f"fine odd lattice {fine_odd_local} is not divisible by {mg}")
    phase_word = int(runtime.set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_])
    phase = _tools.decode_boundary_phase(phase_word)

    patch_spec = tuple(
        _phase_safe_patch_axis(lattice[a], local_shape[a], coord[a], mg[a],
                               phase[a])
        for a in range(4))
    patch_starts = tuple(int(item[0]) for item in patch_spec)
    patch_extent = tuple(int(item[1]) for item in patch_spec)
    patch_centers = tuple(int(item[2]) for item in patch_spec)
    coarse_centers = tuple(
        patch_centers[a] // _asset_coarse_step(mg, a) for a in range(4))
    lonv_patch_starts = tuple(
        patch_starts[a] // _asset_coarse_step(mg, a) for a in range(4))
    lonv_patch_extent = tuple(
        patch_extent[a] // _asset_coarse_step(mg, a) for a in range(4))
    fine_odd_patch = (patch_extent[0], patch_extent[1], patch_extent[2],
                      patch_extent[3] // 2)
    coarse_patch = tuple(fine_odd_patch[a] // mg[a] for a in range(4))
    if any(fine_odd_patch[a] % mg[a] for a in range(4)):
        raise ValueError(
            f"patch fine odd lattice {fine_odd_patch} is not divisible by {mg}")

    device = local_fields[0].device
    dtype = local_fields[0].dtype
    backend_name = str(backend).strip().lower()
    if backend_name not in ("cuda", "kupl"):
        raise ValueError(f"unsupported distributed MG backend {backend!r}")
    E = int(dof[1])
    e = 12

    def _sync() -> None:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)

    def _check(status: Any, name: str) -> None:
        if isinstance(status, int) and status != 0:
            raise RuntimeError(f"{name} failed with status {status}")

    null_holder = None
    if isinstance(local_null, (list, tuple)) and len(local_null) == 1:
        null_holder = local_null
        local_null = local_null[0]
    # 1) Exchange local blocked null vectors into this rank's cyclic patch.
    t0 = time.perf_counter()
    local_null_np = local_null.detach().cpu().contiguous().numpy()
    lonv_patch = _exchange_lonv_patch(
        np.ascontiguousarray(local_null_np, dtype=np.dtype(
            np.complex128 if dtype == getattr(torch, "complex128")
            else np.complex64)),
        lattice, grid, mg, lonv_patch_starts, lonv_patch_extent,
        comm, np.dtype(np.complex128 if dtype == getattr(torch, "complex128")
                       else np.complex64), phase=phase)
    exchange_seconds = time.perf_counter() - t0
    # Copy the patch to the device immediately and release the host copy:
    # keeping both alive during gauge-patch assembly exceeded the 14 GB
    # per-node host memory budget at L48 (4 ranks x ~5.9 GB).
    lonv_patch_t = torch.from_numpy(
        np.ascontiguousarray(lonv_patch)).to(device=device,
                                              dtype=dtype).contiguous()
    del lonv_patch, local_null_np
    local_null = None
    if null_holder is not None:
        null_holder.clear()
        null_holder = None
    import gc as _gc_null
    _gc_null.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2) Assemble the periodic full-site gauge patch and parity conversion.
    t0 = time.perf_counter()
    gauge_local_np = local_gauge_full.detach().cpu().contiguous().numpy()
    gauge_patch_np = _gauge_patch_from_local(
        gauge_local_np, lattice, grid, local_shape, patch_starts,
        patch_extent, comm)
    del gauge_local_np
    gauge_patch_np = _gauge_to_parity(gauge_patch_np)
    gauge_patch = torch.from_numpy(
        np.ascontiguousarray(gauge_patch_np)).to(device=device, dtype=dtype)
    del gauge_patch_np
    gauge_seconds = time.perf_counter() - t0

    # 3) Build patch Clover terms and the tagged 33-tensor stencil with a
    #    temporary single-process ABI state on the patch geometry.
    t0 = time.perf_counter()
    tmp_params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    tmp_params[define._LAT_X_], tmp_params[define._LAT_Y_] = (
        patch_extent[0], patch_extent[1])
    tmp_params[define._LAT_Z_], tmp_params[define._LAT_T_] = (
        patch_extent[2], patch_extent[3])
    tmp_params[define._LAT_XYZT_] = int(np.prod(patch_extent))
    tmp_params[define._GRID_X_] = tmp_params[define._GRID_Y_] = 1
    tmp_params[define._GRID_Z_] = tmp_params[define._GRID_T_] = 1
    tmp_params[define._NODE_RANK_] = 0
    tmp_params[define._NODE_SIZE_] = 1
    tmp_params[define._MAX_ITER_] = 1000
    data_type = int(define._LAT_C64_ if dtype == getattr(
        torch, "complex64") else define._LAT_C128_)
    tmp_params[define._DATA_TYPE_] = data_type
    tmp_params[define._SET_INDEX_] = 0
    tmp_params[define._SET_PLAN_] = define._SET_PLAN2_
    tmp_params[define._MG_LEVEL1_E_] = E
    tmp_params[define._MG_LEVEL1_X_] = coarse_patch[0]
    tmp_params[define._MG_LEVEL1_Y_] = coarse_patch[1]
    tmp_params[define._MG_LEVEL1_Z_] = coarse_patch[2]
    tmp_params[define._MG_LEVEL1_T_] = coarse_patch[3]
    tmp_params[define._SEED_] = int(seed)
    tmp_argv = define.make_argv(
        float(mass), atol=1.0e-7, csw=float(csw), data_type=data_type)
    tmp_set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
    tmp_set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = phase_word

    # Block-orthonormalize the patch null vectors (production
    # build_coarse_assets step, same as the distributed setup driver).
    t_ortho0 = time.perf_counter()
    flat_null = lonv_patch_t.reshape(E, e, *fine_odd_patch)
    lonv_patch_ortho = torch.empty_like(lonv_patch_t)
    _sync()
    _status = qcu_module.applyMultigridLocalOrthogonalizeQcu(
        flat_null, lonv_patch_ortho, E, e, *fine_odd_patch, *coarse_patch,
        data_type)
    _check(_status, "applyMultigridLocalOrthogonalizeQcu")
    # Drop the flat input as well as its view: the flat tensor owns the
    # 6.4 GB (c128) / 3.2 GB (c64) L48 buffer until it is released here.
    del flat_null, lonv_patch_t
    _sync()
    # Return the released patch buffer to the HIP allocator before the C++
    # stencil builder issues raw cudaMalloc allocations; without this release
    # the L48 16 GB device can OOM although the tensor is already freed.
    import gc as _gc
    _gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    ortho_seconds = time.perf_counter() - t_ortho0

    positions = _boundary_sign_positions(
        patch_starts, patch_extent, lattice, phase)
    previous_kpl_phase = os.environ.get("KUPL_BOUNDARY_PHASE")
    previous_pos = os.environ.get("PYQCU_MG_BOUNDARY_POS")
    previous_setup = os.environ.get("PYQCU_MG_QUDA_SETUP")
    previous_sync = os.environ.get("PYQCU_MG_SETUP_SYNC_ALLOC")
    previous_demux = os.environ.get("PYQCU_MG_DEMUX_GPU")
    demux_defaulted = False
    if (backend_name == "cuda" and previous_demux is None
            and os.environ.get("PYQCU_MG_INRUN_HOST_DEMUX", "0").strip().lower()
            not in ("1", "true", "yes", "on")):
        os.environ["PYQCU_MG_DEMUX_GPU"] = "1"
        demux_defaulted = True
    if backend_name == "kupl":
        os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(
            str(int(v)) for v in phase)
        os.environ["PYQCU_MG_BOUNDARY_POS"] = ",".join(
            str(int(v)) for v in positions)
    t_setup0 = time.perf_counter()
    qcu_module.applyInitQcu(tmp_set_ptrs, tmp_params, tmp_argv)
    try:
        onsite_shape = (4, 3, 4, 3, *fine_odd_patch)
        if backend_name == "cuda":
            even_inv = torch.empty(onsite_shape, dtype=dtype, device=device)
            odd = torch.empty(onsite_shape, dtype=dtype, device=device)
            tmp_params[define._PARITY_] = 0
            qcu_module.applyCloversQcu(
                even_inv, even_inv, gauge_patch, tmp_set_ptrs, tmp_params)
            tmp_params[define._PARITY_] = 1
            previous_make_only = os.environ.get("PYQCU_CLOVER_MAKE_ONLY")
            os.environ["PYQCU_CLOVER_MAKE_ONLY"] = "1"
            try:
                qcu_module.applyCloversQcu(
                    odd, odd, gauge_patch, tmp_set_ptrs, tmp_params)
            finally:
                if previous_make_only is None:
                    os.environ.pop("PYQCU_CLOVER_MAKE_ONLY", None)
                else:
                    os.environ["PYQCU_CLOVER_MAKE_ONLY"] = previous_make_only
            _sync()
            clover_args = (even_inv, odd, even_inv, odd)
        else:
            even = torch.empty(onsite_shape, dtype=dtype, device=device)
            odd = torch.empty(onsite_shape, dtype=dtype, device=device)
            even_inv = torch.empty_like(even)
            odd_inv = torch.empty_like(even)
            tmp_params[define._PARITY_] = 0
            qcu_module.applyCloversQcu(
                even, even_inv, gauge_patch, tmp_set_ptrs, tmp_params)
            tmp_params[define._PARITY_] = 1
            qcu_module.applyCloversQcu(
                odd, odd_inv, gauge_patch, tmp_set_ptrs, tmp_params)
            clover_args = (even, odd, even_inv, odd_inv)

        clover_seconds = time.perf_counter() - t_setup0
        t_stencil0 = time.perf_counter()
        sitting = torch.zeros((E, E, *coarse_patch), dtype=dtype,
                              device=device)
        hop_nn = torch.zeros((2, 4, E, E, *coarse_patch), dtype=dtype,
                             device=device)
        hop_diag = torch.zeros((2, 2, 6, E, E, *coarse_patch), dtype=dtype,
                               device=device)
        tmp_params[define._SET_PLAN_] = define._SET_PLAN1_
        if backend_name == "cuda":
            os.environ["PYQCU_MG_QUDA_SETUP"] = "1"
        os.environ.setdefault("PYQCU_MG_SETUP_SYNC_ALLOC", "1")
        os.environ["PYQCU_MG_BOUNDARY_POS"] = ",".join(
            str(int(v)) for v in positions)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if bool(os.environ.get("PYQCU_MG_SETUP_PROFILE") == "1"):
            try:
                _free, _total = torch.cuda.mem_get_info(device)
                print(
                    "PYQCU::MG_SETUP_PROFILE: level1_builder_before "
                    f"free={int(_free)} total={int(_total)} "
                    f"alloc={int(torch.cuda.memory_allocated(device))} "
                    f"reserved={int(torch.cuda.memory_reserved(device))} "
                    f"patch={patch_extent} coarse={coarse_patch} "
                    f"E={E} e={e}", flush=True)
            except Exception:
                pass
        _status = qcu_module.applyMultigridBuildStencilLocalQcu(
            sitting, hop_nn, hop_diag, lonv_patch_ortho, gauge_patch,
            *clover_args, tmp_set_ptrs, tmp_params,
            E, e, *fine_odd_patch, *coarse_patch, 8,
            int(os.environ.get("PYQCU_MG_STENCIL_BATCH", "32")))
        _check(_status, "applyMultigridBuildStencilLocalQcu")
        _sync()
        stencil_seconds = time.perf_counter() - t_stencil0
    finally:
        try:
            qcu_module.applyEndQcu(tmp_set_ptrs, tmp_params)
        finally:
            for name, old in (
                    ("PYQCU_MG_QUDA_SETUP", previous_setup),
                    ("PYQCU_MG_SETUP_SYNC_ALLOC", previous_sync),
                    ("PYQCU_MG_BOUNDARY_POS", previous_pos),
                    ("KUPL_BOUNDARY_PHASE", previous_kpl_phase)):
                if old is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = old
            if demux_defaulted:
                os.environ.pop("PYQCU_MG_DEMUX_GPU", None)
    build_seconds = time.perf_counter() - t0

    # Release the patch Clover/gauge staging (up to ~5 GB at L48 c64) before
    # slicing so the slab copies stay inside the 16 GB DCU budget.
    del clover_args
    if backend_name == "cuda":
        del even_inv, odd
    else:
        del even, odd, even_inv, odd_inv
    del gauge_patch
    _sync()

    # 4) Slice the patch assets down to this rank's local coarse slab.
    def _slice_tensor(tensor: Any, axes: tuple[int, ...]) -> Any:
        selection = [slice(None)] * tensor.ndim
        for axis, storage_axis in enumerate(axes):
            start = int(coarse_centers[axis])
            selection[storage_axis] = slice(
                start, start + int(coarse_local[axis]))
        return tensor[tuple(selection)].contiguous()

    lonv_local = _slice_tensor(lonv_patch_ortho, (2, 4, 6, 8))
    hop_nn_local = _slice_tensor(hop_nn, (4, 5, 6, 7))
    hop_diag_local = _slice_tensor(hop_diag, (5, 6, 7, 8))
    sitting_local = _slice_tensor(sitting, (2, 3, 4, 5))
    _sync()
    del (sitting, hop_nn, hop_diag, lonv_patch_ortho)
    import gc
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if bool(os.environ.get("PYQCU_MG_PATCH_DEBUG") == "1") and rank == 0:
        print(
            f"PYQCU::DISTRIBUTED_MG_SETUP:\n patch={patch_extent} "
            f"coarse={coarse_patch} local={coarse_local} "
            f"exchange={exchange_seconds:.3f}s gauge={gauge_seconds:.3f}s "
            f"build={build_seconds:.3f}s", flush=True)
    if bool(os.environ.get("PYQCU_MG_SETUP_PROFILE") == "1"):
        print(
            "PYQCU::MG_SETUP_PROFILE: level1 "
            f"patch={patch_extent} coarse={coarse_patch} "
            f"exchange={exchange_seconds:.3f}s gauge={gauge_seconds:.3f}s "
            f"ortho={ortho_seconds:.3f}s clover={clover_seconds:.3f}s "
            f"stencil={stencil_seconds:.3f}s build={build_seconds:.3f}s",
            flush=True)
    return [lonv_local], [hop_nn_local], [hop_diag_local], [sitting_local]
