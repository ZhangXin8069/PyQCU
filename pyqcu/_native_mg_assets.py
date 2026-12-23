"""Native Legacy-MG hierarchy builders shared by the shipped mrhs facade.

The CUDA and KUPL C ABI expose the same native null-vector and 33-tensor
Galerkin stencil builders.  This module turns the flat ``params/argv/set_ptrs``
runtime into a ready-to-use coarse hierarchy so ``pyqcu.mrhs`` can run real
native multigrid without importing the checkout-only testing drivers.
``PYQCU_MG_COARSE_C64=1`` builds and wires c64 coarse assets with a c64 level
descriptor while the fine operator stays c128; ``build_legacy_assets`` accepts
an optional separate asset runtime/fields for that mixed path.  Hierarchies
are always built in-run (no MG cache).
"""
from __future__ import annotations

import os
from typing import Any, Sequence

import pyqcu.cann as _cann

torch = _cann.torch


def _check_level_geometry(fine_odd: tuple[int, int, int, int],
                          mg_grid: Sequence[int], levels: int) -> list[tuple[int, int, int, int]]:
    """Return the coarse geometry for levels 1..levels-1."""
    grid = tuple(int(value) for value in mg_grid)
    if len(grid) != 4 or any(value < 1 for value in grid):
        raise ValueError(f"mg_grid must contain four positive extents, got {mg_grid}")
    layering: list[tuple[int, int, int, int]] = []
    dims = [int(value) for value in fine_odd]
    for level in range(1, int(levels)):
        if any(dims[axis] % grid[axis] for axis in range(4)):
            raise ValueError(
                f"mg_grid {grid} does not divide the level-{level - 1} "
                f"odd-Schur geometry {tuple(dims)}")
        dims = [dims[axis] // grid[axis] for axis in range(4)]
        if any(value < 1 for value in dims):
            raise ValueError(
                "native Legacy 33-tensor MG requires every coarse extent >= 1; "
                f"got {tuple(dims)} at level {level} (mg_grid={grid}, "
                f"fine_odd={fine_odd})")
        layering.append(tuple(dims))  # type: ignore[arg-type]
    return layering


def configure_legacy_mg(params: Any, argv: Any, define: Any,
                        local_shape: Sequence[int], levels: int,
                        dof: Sequence[int], mg_grid: Sequence[int],
                        atol: float, restart: int, coarse_max_iter: int,
                        coarse_tol_factor: float,
                        coarse_data_type: int | None = None,
                        coarse_data_types: Sequence[int] | None = None) -> None:
    """Write the native Legacy-MG level descriptors into ``params/argv``.

    ``coarse_data_type`` optionally selects a mixed-precision coarse level
    (``define._LAT_C64_`` with a c128 fine operator, the production
    ``PYQCU_MG_COARSE_C64=1`` hierarchy); ``None`` keeps the fine dtype.
    """
    fine_odd = (int(local_shape[0]), int(local_shape[1]),
                int(local_shape[2]), int(local_shape[3]) // 2)
    layering = _check_level_geometry(fine_odd, mg_grid, int(levels))
    params[define._MG_NUM_LEVEL_] = int(levels)
    data_type = (int(params[define._DATA_TYPE_])
                 if coarse_data_type is None
                 else int(coarse_data_type))
    if coarse_data_types is not None:
        type_list = [int(v) for v in coarse_data_types]
        if len(type_list) < int(levels) - 1:
            raise ValueError(
                f"coarse_data_types needs {int(levels) - 1} entries, got "
                f"{type_list}")
    for index in range(1, int(levels)):
        base = define._MG_LEVEL1_E_ + 8 * (index - 1)
        coarse = layering[index - 1]
        params[base + 0] = int(dof[index])
        params[base + 1] = int(coarse[0])
        params[base + 2] = int(coarse[1])
        params[base + 3] = int(coarse[2])
        params[base + 4] = int(coarse[3])
        params[base + 5] = int(coarse_max_iter)
        params[base + 6] = (int(type_list[index - 1])
                            if coarse_data_types is not None else data_type)
        params[base + 7] = int(restart) if index == 1 else int(max(2, int(restart) // 2))
        atol_slot = define._MG_LEVEL1_ATOL_ + (index - 1)
        if atol_slot >= define._CSW_:
            raise ValueError(
                f"native Legacy-MG supports at most {define._CSW_ - define._MG_LEVEL1_ATOL_} "
                "levels")
        argv[atol_slot] = float(atol * coarse_tol_factor * (3.0 ** (index - 1)))


def _native_null_vectors(runtime: Any, qcu_module: Any, define: Any, *,
                         fields: tuple[Any, Any, Any, Any, Any],
                         fine_odd: tuple[int, int, int, int],
                         coarse: tuple[int, int, int, int],
                         dof_parent: int, dof_coarse: int,
                         mg_grid: Sequence[int], nv_iters: int, seed: int,
                         nv_tol: float) -> Any:
    """Build the native blocked null vectors on the active MPI runtime."""
    import time
    g, ce, co, cei, coi = fields
    dtype = g.dtype
    device = g.device
    E = int(dof_coarse)
    e = int(dof_parent)
    null_vectors = torch.zeros(
        (E, e, coarse[0], int(mg_grid[0]), coarse[1], int(mg_grid[1]),
         coarse[2], int(mg_grid[2]), coarse[3], int(mg_grid[3])),
        dtype=dtype, device=device)
    old_plan = int(runtime.params[define._SET_PLAN_])
    old_parity = int(runtime.params[define._PARITY_])
    t_null = time.perf_counter()
    try:
        runtime.params[define._PARITY_] = 1
        runtime.params[define._SET_PLAN_] = define._SET_PLAN1_
        with runtime.session():
            status = qcu_module.applyMultigridBuildNullVectorsQcu(
                null_vectors, g, ce, co, cei, coi,
                runtime.set_ptrs, runtime.params, E, e,
                *fine_odd, *coarse, max(1, int(nv_iters)), int(seed),
                float(nv_tol))
            if int(status) != 0:
                raise RuntimeError(
                    "native applyMultigridBuildNullVectorsQcu failed with "
                    f"status {status} (fine_odd={fine_odd}, coarse={coarse}, "
                    f"E={E}, e={e})")
    finally:
        runtime.params[define._SET_PLAN_] = old_plan
        runtime.params[define._PARITY_] = old_parity
    if bool(os.environ.get("PYQCU_MG_SETUP_PROFILE") == "1"):
        print(
            "PYQCU::MG_SETUP_PROFILE: null_vectors "
            f"E={E} e={e} seconds={time.perf_counter() - t_null:.3f}",
            flush=True)
    return null_vectors


def _native_transition(runtime: Any, qcu_module: Any, define: Any, *,
                       fields: tuple[Any, Any, Any, Any, Any],
                       fine_odd: tuple[int, int, int, int],
                       coarse: tuple[int, int, int, int],
                       dof_parent: int, dof_coarse: int,
                       mg_grid: Sequence[int], nv_iters: int, seed: int,
                       nv_tol: float, backend: str = "cuda") -> tuple[Any, Any, Any, Any]:
    """Build one transition with the native C++ null-vector and stencil ABI."""
    g, ce, co, cei, coi = fields
    dtype = g.dtype
    device = g.device
    E = int(dof_coarse)
    e = int(dof_parent)
    null_vectors = _native_null_vectors(
        runtime, qcu_module, define, fields=fields, fine_odd=fine_odd,
        coarse=coarse, dof_parent=dof_parent, dof_coarse=dof_coarse,
        mg_grid=mg_grid, nv_iters=nv_iters, seed=seed, nv_tol=nv_tol)
    sitting = torch.zeros((E, E, *coarse), dtype=dtype, device=device)
    hop_nn = torch.zeros((2, 4, E, E, *coarse), dtype=dtype, device=device)
    hop_diag = torch.zeros((2, 2, 6, E, E, *coarse), dtype=dtype, device=device)

    old_plan = int(runtime.params[define._SET_PLAN_])
    old_parity = int(runtime.params[define._PARITY_])
    old_setup = None
    if str(backend) == "cuda":
        old_setup = os.environ.get("PYQCU_MG_QUDA_SETUP")
        os.environ["PYQCU_MG_QUDA_SETUP"] = "1"
    try:
        runtime.params[define._PARITY_] = 1
        runtime.params[define._SET_PLAN_] = define._SET_PLAN1_
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        with runtime.session():
            status = qcu_module.applyMultigridBuildStencilLocalQcu(
                sitting, hop_nn, hop_diag, null_vectors,
                g, ce, co, cei, coi, runtime.set_ptrs, runtime.params,
                E, e, *fine_odd, *coarse)
            if int(status) != 0:
                raise RuntimeError(
                    "native applyMultigridBuildStencilLocalQcu failed with "
                    f"status {status} (fine_odd={fine_odd}, coarse={coarse}, "
                    f"E={E}, e={e}; CUDA multi-rank requires the distributed "
                    "patch builder path)")
    finally:
        runtime.params[define._SET_PLAN_] = old_plan
        runtime.params[define._PARITY_] = old_parity
        if str(backend) == "cuda":
            if old_setup is None:
                os.environ.pop("PYQCU_MG_QUDA_SETUP", None)
            else:
                os.environ["PYQCU_MG_QUDA_SETUP"] = old_setup
    return null_vectors, hop_nn, hop_diag, sitting


def _mpi_bcast_to_global(local_tensor: Any, global_shape: tuple[int, ...],
                         grid: tuple[int, int, int, int],
                         coord: tuple[int, int, int, int],
                         placement: tuple[tuple[slice, ...], ...],
                         *, device: Any) -> Any:
    """Gather equal-sized local slices into a global tensor with MPI_Bcast.

    ``placement[source_rank]`` gives the destination slices in ``global_shape``
    for the source rank's local slice.  Host staging is bounded by one local
    slice per rank regardless of the global tensor size.
    """
    import numpy as np
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if size == 1:
        return local_tensor.contiguous()
    local_cpu = local_tensor.detach().cpu().contiguous().numpy()
    recv = np.empty_like(local_cpu)
    if str(device).startswith("cuda"):
        global_tensor = torch.empty(
            global_shape, dtype=local_tensor.dtype, device=device)
        for source in range(size):
            buf = local_cpu if source == rank else recv
            comm.Bcast(buf, root=source)
            selection = placement[source]
            global_tensor[selection].copy_(
                torch.from_numpy(np.ascontiguousarray(buf)).to(device))
        return global_tensor
    global_cpu = np.empty(global_shape, dtype=local_cpu.dtype)
    for source in range(size):
        buf = local_cpu if source == rank else recv
        comm.Bcast(buf, root=source)
        global_cpu[placement[source]] = buf
    return torch.from_numpy(global_cpu)


def _build_global_cuda_assets(*, runtime: Any, qcu_module: Any, define: Any,
                              local_fields: tuple[Any, Any, Any, Any, Any],
                              local_null: Any, full_gauge: Any,
                              grid: tuple[int, int, int, int],
                              whole_lat: tuple[int, int, int, int],
                              local_shape: tuple[int, int, int, int],
                              levels: int, dof: Sequence[int],
                              mg_grid: Sequence[int], nv_iters: int,
                              seed: int, nv_tol: float, atol: float,
                              restart: int, coarse_max_iter: int,
                              coarse_tol_factor: float,
                              mass: float | None, csw: float | None
                              ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Build a CUDA hierarchy on the global lattice and slice ranks.

    The native stencil builder is a single-process tagged Galerkin assembly.
    For a multi-rank job every rank gathers the global compact gauge and the
    globally blocked null vectors, runs the single-process builder on the
    global geometry with ``PYQCU_MG_QUDA_SETUP=1``, builds deeper transitions
    on the global coarse operators when requested, and keeps only its
    rank-local coarse slabs.  Works for both c128 and the mixed c64 coarse
    asset runtime.
    """
    import numpy as np

    X, Y, Z, T = (int(v) for v in whole_lat)
    lx, ly, lz, lt = (int(v) for v in local_shape)
    mg = tuple(int(v) for v in mg_grid)
    fine_odd_local = (lx, ly, lz, lt // 2)
    fine_odd_global = (X, Y, Z, T // 2)
    local_coarse = tuple(fine_odd_local[a] // mg[a] for a in range(4))
    global_coarse = tuple(fine_odd_global[a] // mg[a] for a in range(4))
    E = int(dof[1])
    e = 12
    device = local_fields[0].device
    dtype = local_fields[0].dtype

    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    coord = tuple(
        int(v) for v in np.unravel_index(rank, tuple(int(v) for v in grid),
                                         order="C"))
    coord_x, coord_y, coord_z, coord_t = coord

    # Gather the parity-compressed global gauge [2,3,3,4,X,Y,Z,T/2].
    gauge_local_compact = local_fields[0]
    gauge_global_shape = (2, 3, 3, 4, X, Y, Z, T // 2)
    if size == 1:
        gauge_global = gauge_local_compact.contiguous()
    else:
        placement = []
        for source in range(size):
            cx, cy, cz, ct = (int(v) for v in np.unravel_index(
                source, tuple(int(v) for v in grid), order="C"))
            placement.append((
                slice(None), slice(None), slice(None), slice(None),
                slice(cx * lx, (cx + 1) * lx),
                slice(cy * ly, (cy + 1) * ly),
                slice(cz * lz, (cz + 1) * lz),
                slice(ct * (lt // 2), (ct + 1) * (lt // 2))))
        gauge_global = _mpi_bcast_to_global(
            gauge_local_compact, gauge_global_shape, tuple(int(v) for v in grid),
            coord, tuple(placement), device=device)

    # Gather globally blocked null vectors
    # [E, 12, gcx, mg0, gcy, mg1, gcz, mg2, gct, mg3].
    null_global_shape = (
        E, e, global_coarse[0], mg[0], global_coarse[1], mg[1],
        global_coarse[2], mg[2], global_coarse[3], mg[3])
    if size == 1:
        null_global = local_null.contiguous()
    else:
        null_placement = []
        for source in range(size):
            cx, cy, cz, ct = (int(v) for v in np.unravel_index(
                source, tuple(int(v) for v in grid), order="C"))
            null_placement.append((
                slice(None), slice(None),
                slice(cx * local_coarse[0], (cx + 1) * local_coarse[0]),
                slice(None),
                slice(cy * local_coarse[1], (cy + 1) * local_coarse[1]),
                slice(None),
                slice(cz * local_coarse[2], (cz + 1) * local_coarse[2]),
                slice(None),
                slice(ct * local_coarse[3], (ct + 1) * local_coarse[3]),
                slice(None)))
        null_global = _mpi_bcast_to_global(
            local_null, null_global_shape, tuple(int(v) for v in grid),
            coord, tuple(null_placement), device=device)

    # The gather copies run on the torch default stream; the native builders
    # run on the QCU private stream.  Order them before any kernel launch.
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    # Temporary single-process ABI state on the full global lattice.
    tmp_params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    tmp_params[define._LAT_X_], tmp_params[define._LAT_Y_] = X, Y
    tmp_params[define._LAT_Z_], tmp_params[define._LAT_T_] = Z, T
    tmp_params[define._LAT_XYZT_] = X * Y * Z * T
    tmp_params[define._GRID_X_] = tmp_params[define._GRID_Y_] = 1
    tmp_params[define._GRID_Z_] = tmp_params[define._GRID_T_] = 1
    tmp_params[define._NODE_RANK_] = 0
    tmp_params[define._NODE_SIZE_] = 1
    tmp_params[define._MAX_ITER_] = 1000
    data_type = int((dtype == torch.complex64) and define._LAT_C64_
                    or define._LAT_C128_)
    tmp_params[define._DATA_TYPE_] = data_type
    tmp_params[define._SET_INDEX_] = 0
    tmp_params[define._SET_PLAN_] = define._SET_PLAN2_
    tmp_params[define._MG_LEVEL1_E_] = E
    tmp_params[define._MG_LEVEL1_X_] = global_coarse[0]
    tmp_params[define._MG_LEVEL1_Y_] = global_coarse[1]
    tmp_params[define._MG_LEVEL1_Z_] = global_coarse[2]
    tmp_params[define._MG_LEVEL1_T_] = global_coarse[3]
    tmp_params[define._SEED_] = int(seed)
    tmp_argv = define.make_argv(
        float(mass if mass is not None else 0.05),
        atol=1.0e-7, csw=float(csw if csw is not None else 1.0),
        data_type=data_type)
    tmp_set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
    tmp_set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
        runtime.set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_])
    qcu_module.applyInitQcu(tmp_set_ptrs, tmp_params, tmp_argv)
    try:
        onsite_shape = (4, 3, 4, 3, *fine_odd_global)
        even_inv = torch.empty(onsite_shape, dtype=dtype, device=device)
        odd = torch.empty(onsite_shape, dtype=dtype, device=device)
        tmp_params[define._PARITY_] = 0
        qcu_module.applyCloversQcu(
            even_inv, even_inv, gauge_global, tmp_set_ptrs, tmp_params)
        tmp_params[define._PARITY_] = 1
        previous_make_only = os.environ.get("PYQCU_CLOVER_MAKE_ONLY")
        os.environ["PYQCU_CLOVER_MAKE_ONLY"] = "1"
        try:
            qcu_module.applyCloversQcu(
                odd, odd, gauge_global, tmp_set_ptrs, tmp_params)
        finally:
            if previous_make_only is None:
                os.environ.pop("PYQCU_CLOVER_MAKE_ONLY", None)
            else:
                os.environ["PYQCU_CLOVER_MAKE_ONLY"] = previous_make_only
        torch.cuda.synchronize(device)

        sitting = torch.zeros((E, E, *global_coarse), dtype=dtype,
                              device=device)
        hop_nn = torch.zeros((2, 4, E, E, *global_coarse), dtype=dtype,
                             device=device)
        hop_diag = torch.zeros((2, 2, 6, E, E, *global_coarse), dtype=dtype,
                               device=device)
        tmp_params[define._SET_PLAN_] = define._SET_PLAN1_
        previous_setup = os.environ.get("PYQCU_MG_QUDA_SETUP")
        previous_sync = os.environ.get("PYQCU_MG_SETUP_SYNC_ALLOC")
        os.environ["PYQCU_MG_QUDA_SETUP"] = "1"
        os.environ.setdefault("PYQCU_MG_SETUP_SYNC_ALLOC", "1")
        try:
            qcu_module.applyMultigridBuildStencilLocalQcu(
                sitting, hop_nn, hop_diag, null_global, gauge_global,
                even_inv, odd, even_inv, odd, tmp_set_ptrs, tmp_params,
                E, e, *fine_odd_global, *global_coarse, 8,
                int(os.environ.get("PYQCU_MG_STENCIL_BATCH", "1")))
        finally:
            if previous_setup is None:
                os.environ.pop("PYQCU_MG_QUDA_SETUP", None)
            else:
                os.environ["PYQCU_MG_QUDA_SETUP"] = previous_setup
            if previous_sync is None:
                os.environ.pop("PYQCU_MG_SETUP_SYNC_ALLOC", None)
            else:
                os.environ["PYQCU_MG_SETUP_SYNC_ALLOC"] = previous_sync
    finally:
        qcu_module.applyEndQcu(tmp_set_ptrs, tmp_params)

    global_lonvs = [null_global]
    global_hnn = [hop_nn]
    global_hdg = [hop_diag]
    global_sit = [sitting]
    if int(levels) > 2:
        # Deeper transitions are built on the global coarse operator.  A
        # single-process view of the global params/argv lets the shipped
        # wide-stencil builder run without MPI decomposition.
        deep_params = tmp_params.clone()
        deep_params[define._SET_PLAN_] = define._SET_PLAN1_
        deep_params[define._MG_NUM_LEVEL_] = int(levels)
        deep_argv = tmp_argv.clone()

        class _GlobalAssetRuntime:
            pass

        view = _GlobalAssetRuntime()
        view.params = deep_params
        view.argv = deep_argv
        view.device = device
        global_lonvs, global_hnn, global_hdg, global_sit = _build_deep_cuda(
            view, qcu_module, define, fields=(None, None, None, None, None),
            local_shape=tuple(int(v) for v in whole_lat),
            levels=int(levels), dof=dof, mg_grid=mg_grid,
            nv_iters=nv_iters, seed=seed, nv_tol=nv_tol,
            mass=mass, csw=csw, coarse_max_iter=coarse_max_iter,
            coarse_tol_factor=coarse_tol_factor, atol=atol, restart=restart,
            transition1=(global_lonvs, global_hnn, global_hdg, global_sit))

    # Keep only this rank's coarse slabs; the global patch and temporary Clover
    # tensors are released before the solve allocates its own fields.
    local_level_coarse = []
    current_local = list(local_coarse)
    for _level_index in range(int(levels) - 1):
        local_level_coarse.append(tuple(current_local))
        current_local = [current_local[a] // mg[a] for a in range(4)]
    lonv_local, hnn_local, hdg_local, sit_local = [], [], [], []
    for level_index in range(int(levels) - 1):
        lc = local_level_coarse[level_index]
        starts = [coord[a] * lc[a] for a in range(4)]
        coarse_slices = tuple(
            slice(starts[a], starts[a] + lc[a]) for a in range(4))
        lonv_t = global_lonvs[level_index]
        lonv_local.append(lonv_t[
            (slice(None), slice(None),
             coarse_slices[0], slice(None),
             coarse_slices[1], slice(None),
             coarse_slices[2], slice(None),
             coarse_slices[3], slice(None))].contiguous())
        hnn_t = global_hnn[level_index]
        hnn_local.append(hnn_t[
            (slice(None), slice(None), slice(None), slice(None),
             *coarse_slices)].contiguous())
        hdg_t = global_hdg[level_index]
        hdg_local.append(hdg_t[
            (slice(None), slice(None), slice(None), slice(None),
             slice(None), *coarse_slices)].contiguous())
        sit_t = global_sit[level_index]
        sit_local.append(sit_t[
            (slice(None), slice(None), *coarse_slices)].contiguous())
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    del (sitting, hop_nn, hop_diag, null_global, gauge_global, even_inv, odd,
         global_lonvs, global_hnn, global_hdg, global_sit)
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (lonv_local, hnn_local, hdg_local, sit_local)


def _build_distributed_deep_cuda_assets(
        *, runtime: Any, qcu_module: Any, define: Any,
        local_fields: tuple[Any, ...], local_null: Any,
        local_gauge_full: Any, lattice: Sequence[int], grid: Sequence[int],
        local_shape: Sequence[int], mass: float | None, csw: float | None,
        dof: Sequence[int], mg_grid: Sequence[int], seed: int, atol: float,
        restart: int, coarse_max_iter: int, coarse_tol_factor: float,
        backend: str = "cuda", levels: int = 2, nv_iters: int = 3,
        nv_tol: float = 1e-2
        ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Build a multi-level CUDA hierarchy using the distributed level-1 patch.

    The expensive level-1 transition uses the same overlap-patch builder as a
    two-level hierarchy.  Only the (much smaller) global coarse stencil is
    assembled for building deeper transitions, then every transition is
    sliced back to the rank-local coarse slabs.  This keeps the level-1 setup
    cost independent of the hierarchy depth and avoids allocating the full
    global fine-grid stencil.
    """
    import time
    import numpy as np
    from mpi4py import MPI

    from pyqcu.cuda.multigrid._distributed_legacy import (
        build_distributed_cuda_assets)

    levels = int(levels)
    t_l1 = time.perf_counter()
    lonvs_l, hnn_l, hdg_l, sit_l = build_distributed_cuda_assets(
        runtime=runtime, qcu_module=qcu_module, define=define,
        local_fields=local_fields, local_null=local_null,
        local_gauge_full=local_gauge_full, lattice=lattice, grid=grid,
        local_shape=local_shape,
        mass=float(mass if mass is not None else 0.05),
        csw=float(csw if csw is not None else 1.0),
        dof=dof, mg_grid=mg_grid, seed=seed, atol=atol, restart=restart,
        coarse_max_iter=coarse_max_iter,
        coarse_tol_factor=coarse_tol_factor, backend=str(backend))
    t_l1_done = time.perf_counter()
    if levels <= 2:
        return lonvs_l, hnn_l, hdg_l, sit_l

    if bool(os.environ.get("PYQCU_MG_DEEP_LOCAL") == "1"):
        t_local0 = time.perf_counter()
        local_params = runtime.params.clone()
        local_params[define._LAT_X_] = int(local_shape[0])
        local_params[define._LAT_Y_] = int(local_shape[1])
        local_params[define._LAT_Z_] = int(local_shape[2])
        local_params[define._LAT_T_] = int(local_shape[3])
        local_params[define._LAT_XYZT_] = int(
            local_shape[0] * local_shape[1] * local_shape[2] * local_shape[3])
        local_params[define._GRID_X_] = 1
        local_params[define._GRID_Y_] = 1
        local_params[define._GRID_Z_] = 1
        local_params[define._GRID_T_] = 1
        local_params[define._NODE_RANK_] = 0
        local_params[define._NODE_SIZE_] = 1
        local_params[define._SET_PLAN_] = define._SET_PLAN1_
        local_params[define._MG_NUM_LEVEL_] = levels

        class _LocalAssetRuntime:
            pass

        lview = _LocalAssetRuntime()
        lview.params = local_params
        lview.argv = runtime.argv.clone()
        lview.device = runtime.device
        lonvs_g, hnn_g, hdg_g, sit_g = _build_deep_cuda(
            lview, qcu_module, define,
            fields=(None, None, None, None, None),
            local_shape=tuple(int(v) for v in local_shape),
            levels=levels, dof=dof, mg_grid=mg_grid, nv_iters=nv_iters,
            seed=seed, nv_tol=nv_tol, mass=mass, csw=csw,
            coarse_max_iter=coarse_max_iter,
            coarse_tol_factor=coarse_tol_factor, atol=atol,
            restart=restart,
            transition1=(lonvs_l, hnn_l, hdg_l, sit_l))
        if bool(os.environ.get("PYQCU_MG_SETUP_PROFILE") == "1"):
            print(
                "PYQCU::MG_SETUP_PROFILE: local deep "
                f"levels={levels} seconds={time.perf_counter() - t_local0:.3f}",
                flush=True)
        return lonvs_g, hnn_g, hdg_g, sit_g

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    lattice = tuple(int(v) for v in lattice)
    grid = tuple(int(v) for v in grid)
    local_shape = tuple(int(v) for v in local_shape)
    mg = tuple(int(v) for v in mg_grid)
    device = local_fields[0].device
    dtype = local_fields[0].dtype
    coord = tuple(int(v) for v in np.unravel_index(rank, grid, order="C"))
    local_fine_odd = (local_shape[0], local_shape[1], local_shape[2],
                      local_shape[3] // 2)
    local_coarse = tuple(local_fine_odd[a] // mg[a] for a in range(4))
    global_fine_odd = (lattice[0], lattice[1], lattice[2], lattice[3] // 2)
    global_coarse = tuple(global_fine_odd[a] // mg[a] for a in range(4))
    E = int(dof[1])

    def _gather_level1(local_tensor: Any, global_shape: tuple[int, ...],
                       axes: tuple[int, ...]) -> Any:
        placements = []
        for source in range(size):
            sc = tuple(int(v) for v in np.unravel_index(source, grid,
                                                         order="C"))
            selection = [slice(None)] * len(global_shape)
            for axis, storage_axis in enumerate(axes):
                start = int(sc[axis]) * int(local_coarse[axis])
                selection[storage_axis] = slice(
                    start, start + int(local_coarse[axis]))
            placements.append(tuple(selection))
        return _mpi_bcast_to_global(
            local_tensor.contiguous(), global_shape, grid, coord,
            tuple(placements), device=device)

    t_gather0 = time.perf_counter()
    lonv_global = _gather_level1(
        lonvs_l[0],
        (E, 12, global_coarse[0], mg[0], global_coarse[1], mg[1],
         global_coarse[2], mg[2], global_coarse[3], mg[3]),
        (2, 4, 6, 8))
    hnn_global = _gather_level1(
        hnn_l[0], (2, 4, E, E, *global_coarse), (4, 5, 6, 7))
    hdg_global = _gather_level1(
        hdg_l[0], (2, 2, 6, E, E, *global_coarse), (5, 6, 7, 8))
    sit_global = _gather_level1(
        sit_l[0], (E, E, *global_coarse), (2, 3, 4, 5))
    t_gather1 = time.perf_counter()

    data_type = int(define._LAT_C64_ if dtype == torch.complex64
                    else define._LAT_C128_)
    tmp_params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    tmp_params[define._LAT_X_], tmp_params[define._LAT_Y_] = lattice[0], lattice[1]
    tmp_params[define._LAT_Z_], tmp_params[define._LAT_T_] = lattice[2], lattice[3]
    tmp_params[define._LAT_XYZT_] = int(np.prod(lattice))
    tmp_params[define._GRID_X_] = tmp_params[define._GRID_Y_] = 1
    tmp_params[define._GRID_Z_] = tmp_params[define._GRID_T_] = 1
    tmp_params[define._NODE_RANK_] = 0
    tmp_params[define._NODE_SIZE_] = 1
    tmp_params[define._MAX_ITER_] = 1000
    tmp_params[define._DATA_TYPE_] = data_type
    tmp_params[define._SET_INDEX_] = 0
    tmp_params[define._SET_PLAN_] = define._SET_PLAN1_
    tmp_params[define._MG_NUM_LEVEL_] = levels
    tmp_params[define._SEED_] = int(seed)
    tmp_argv = define.make_argv(
        float(mass if mass is not None else 0.05),
        atol=1.0e-7, csw=float(csw if csw is not None else 1.0),
        data_type=data_type)

    class _GlobalAssetRuntime:
        pass

    view = _GlobalAssetRuntime()
    view.params = tmp_params
    view.argv = tmp_argv
    view.device = device
    t_deep0 = time.perf_counter()
    lonvs_g, hnn_g, hdg_g, sit_g = _build_deep_cuda(
        view, qcu_module, define, fields=(None, None, None, None, None),
        local_shape=lattice, levels=levels, dof=dof, mg_grid=mg_grid,
        nv_iters=nv_iters, seed=seed, nv_tol=nv_tol, mass=mass, csw=csw,
        coarse_max_iter=coarse_max_iter,
        coarse_tol_factor=coarse_tol_factor, atol=atol, restart=restart,
        transition1=([lonv_global], [hnn_global], [hdg_global], [sit_global]))
    t_deep1 = time.perf_counter()

    local_levels = []
    cur = list(local_coarse)
    for _ in range(levels - 1):
        local_levels.append(tuple(cur))
        cur = [cur[a] // mg[a] for a in range(4)]
    lonvs_out, hnn_out, hdg_out, sit_out = [], [], [], []
    for lev_index in range(levels - 1):
        lc = local_levels[lev_index]
        starts = [coord[a] * lc[a] for a in range(4)]
        cs = tuple(slice(starts[a], starts[a] + lc[a]) for a in range(4))
        lonvs_out.append(lonvs_g[lev_index][
            (slice(None), slice(None), cs[0], slice(None), cs[1],
             slice(None), cs[2], slice(None), cs[3], slice(None))].contiguous())
        hnn_out.append(hnn_g[lev_index][
            (slice(None), slice(None), slice(None), slice(None), *cs)]
            .contiguous())
        hdg_out.append(hdg_g[lev_index][
            (slice(None), slice(None), slice(None), slice(None), slice(None),
             *cs)].contiguous())
        sit_out.append(sit_g[lev_index][
            (slice(None), slice(None), *cs)].contiguous())
    t_slice1 = time.perf_counter()
    if bool(os.environ.get("PYQCU_MG_SETUP_PROFILE") == "1") and rank == 0:
        print(
            "PYQCU::MG_SETUP_PROFILE: "
            f"levels={levels} level1={t_l1_done - t_l1:.3f}s "
            f"gather={t_gather1 - t_gather0:.3f}s "
            f"deep={t_deep1 - t_deep0:.3f}s "
            f"slice={t_slice1 - t_deep1:.3f}s "
            f"total={t_slice1 - t_l1:.3f}s", flush=True)
    del (lonv_global, hnn_global, hdg_global, sit_global,
         lonvs_g, hnn_g, hdg_g, sit_g)
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return lonvs_out, hnn_out, hdg_out, sit_out


def _build_kupl_mixed_deep_assets(
        *, level1_assets: tuple[list[Any], list[Any], list[Any], list[Any]],
        runtime: Any, qcu_module: Any, define: Any,
        local_shape: Sequence[int], dof: Sequence[int],
        mg_grid: Sequence[int], seed: int, levels: int, nv_iters: int,
        nv_tol: float, mass: float | None, csw: float | None, atol: float,
        restart: int, coarse_max_iter: int,
        coarse_tol_factor: float) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Build KUPL deeper mixed transitions in c128 from a c64 level-1 stencil."""
    lonvs1, hnn1, hdg1, sit1 = level1_assets
    local_params = runtime.params.clone()
    local_params[define._LAT_X_] = int(local_shape[0])
    local_params[define._LAT_Y_] = int(local_shape[1])
    local_params[define._LAT_Z_] = int(local_shape[2])
    local_params[define._LAT_T_] = int(local_shape[3])
    local_params[define._LAT_XYZT_] = int(
        local_shape[0] * local_shape[1] * local_shape[2] * local_shape[3])
    local_params[define._GRID_X_] = 1
    local_params[define._GRID_Y_] = 1
    local_params[define._GRID_Z_] = 1
    local_params[define._GRID_T_] = 1
    local_params[define._NODE_RANK_] = 0
    local_params[define._NODE_SIZE_] = 1
    local_params[define._DATA_TYPE_] = define._LAT_C128_
    local_params[define._SET_PLAN_] = define._SET_PLAN1_
    local_params[define._MG_NUM_LEVEL_] = int(levels)

    class _KuplDeepRuntime:
        pass

    view = _KuplDeepRuntime()
    view.params = local_params
    view.argv = runtime.argv.clone()
    view.device = runtime.device
    parent_hnn = hnn1[0].to(dtype=torch.complex128).contiguous()
    parent_hdg = hdg1[0].to(dtype=torch.complex128).contiguous()
    parent_sit = sit1[0].to(dtype=torch.complex128).contiguous()
    lonvs_g, hnn_g, hdg_g, sit_g = _build_deep_cuda(
        view, qcu_module, define, fields=(None, None, None, None, None),
        local_shape=tuple(int(v) for v in local_shape), levels=int(levels),
        dof=dof, mg_grid=mg_grid, nv_iters=nv_iters, seed=seed,
        nv_tol=nv_tol, mass=mass, csw=csw, coarse_max_iter=coarse_max_iter,
        coarse_tol_factor=coarse_tol_factor, atol=atol, restart=restart,
        transition1=([None], [parent_hnn], [parent_hdg], [parent_sit]))
    return ([lonvs1[0]] + lonvs_g[1:], [hnn1[0]] + hnn_g[1:],
            [hdg1[0]] + hdg_g[1:], [sit1[0]] + sit_g[1:])


def _deep_null_vectors_cpp(
        qcu_module: Any, define: Any, *,
        parent_sit: Any, parent_hnn: Any, parent_hdg: Any,
        e_child: int, e_parent: int,
        current_fine: Sequence[int], current_coarse: Sequence[int],
        device: Any, rounds: int, seed: int, tol: float) -> Any:
    """Build deeper-level null vectors with the native coarse operator.

    Runs inverse iteration ``v <- v - A^{-1}(A v)`` with the fused native
    coarse wide-stencil dslash (``applyMultigridCoarseDslashWideQcu``) and
    coarse BiCGStab (``applyMultigridACoarseSolveQcu``), then block CGS2
    orthonormalization, matching ``pyqcu.testing.simple.mg_transition``.
    The temporary ABI uses a single-rank lattice set over ``current_fine`` so
    the wide-stencil kernel stays on the local patch path for every MPI rank.
    """
    from pyqcu.torch.tools._multigrid import local_orthogonalize

    E = int(e_child)
    e = int(e_parent)
    Xf, Yf, Zf, Tf = (int(value) for value in current_fine)
    parent_sit = parent_sit.contiguous()
    parent_hnn = parent_hnn.contiguous()
    parent_hdg = parent_hdg.contiguous()
    dtype = parent_sit.dtype
    torch.manual_seed(int(seed))
    vectors = torch.randn(
        (E, e, Xf, Yf, Zf, Tf), dtype=dtype, device=device)
    params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    params[define._LAT_X_], params[define._LAT_Y_] = Xf, Yf
    params[define._LAT_Z_], params[define._LAT_T_] = Zf, Tf
    params[define._LAT_XYZT_] = Xf * Yf * Zf * Tf
    params[define._GRID_X_] = params[define._GRID_Y_] = 1
    params[define._GRID_Z_] = params[define._GRID_T_] = 1
    params[define._NODE_RANK_] = 0
    params[define._NODE_SIZE_] = 1
    params[define._DATA_TYPE_] = int(define.epytd(dtype).item())
    params[define._SET_INDEX_] = 0
    params[define._SET_PLAN_] = define._SET_PLAN1_
    params[define._MG_LEVEL1_E_] = e
    params[define._MG_LEVEL1_X_] = Xf
    params[define._MG_LEVEL1_Y_] = Yf
    params[define._MG_LEVEL1_Z_] = Zf
    params[define._MG_LEVEL1_T_] = Tf
    argv = define.make_argv(
        0.0, csw=1.0, atol=1.0e-7,
        data_type=int(params[define._DATA_TYPE_]))
    set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
    Xc, Yc, Zc, Tc = (int(value) for value in current_coarse)
    data_type = int(params[define._DATA_TYPE_])
    native_ortho = hasattr(qcu_module, "applyMultigridLocalOrthogonalizeQcu")
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    qcu_module.applyInitQcu(set_ptrs, params, argv)
    try:
        for round_index in range(max(1, int(rounds))):
            if round_index > 0:
                # local_orthogonalize returns the blocked 10-D layout; its
                # memory order equals the plain 6-D layout, so reshape back
                # for the next inverse-iteration pass.
                vectors = vectors.reshape(E, e, Xf, Yf, Zf, Tf)
            corrected = []
            for index in range(E):
                vector = vectors[index].contiguous()
                product = torch.zeros_like(vector)
                qcu_module.applyMultigridCoarseDslashWideQcu(
                    product, vector, parent_sit, parent_hnn, parent_hdg,
                    set_ptrs, params)
                solution = torch.zeros_like(vector)
                qcu_module.applyMultigridACoarseSolveQcu(
                    solution, product, parent_sit, parent_hnn, parent_hdg,
                    set_ptrs, params, 1000, float(tol))
                corrected.append(vector - solution)
            flat = torch.stack(corrected).contiguous()
            if native_ortho:
                blocked = torch.empty(
                    (E, e, Xc, Xf // Xc, Yc, Yf // Yc, Zc, Zf // Zc, Tc,
                     Tf // Tc), dtype=dtype, device=device)
                status = qcu_module.applyMultigridLocalOrthogonalizeQcu(
                    flat, blocked, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                    data_type)
                if status not in (None, 0):
                    raise RuntimeError(
                        "applyMultigridLocalOrthogonalizeQcu failed with "
                        f"status {status}")
                vectors = blocked
            else:
                vectors = local_orthogonalize(
                    null_vecs=flat, coarse_lat_size=list(current_coarse),
                    verbose=False)
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(device)
    finally:
        qcu_module.applyEndQcu(set_ptrs, params)
    return vectors


def _build_deep_cuda(runtime: Any, qcu_module: Any, define: Any, *,
                     fields: tuple[Any, Any, Any, Any, Any],
                     local_shape: tuple[int, int, int, int],
                     levels: int, dof: Sequence[int],
                     mg_grid: Sequence[int], nv_iters: int, seed: int,
                     nv_tol: float, mass: float | None, csw: float | None,
                     coarse_max_iter: int, coarse_tol_factor: float,
                     atol: float, restart: int,
                     transition1: tuple[Any, Any, Any, Any, Any]) -> tuple[
                         list[Any], list[Any], list[Any], list[Any]]:
    """Build transitions >= 2 with the shipped CUDA wide-stencil operator."""
    from pyqcu.cuda._multi_gpu import build_schur_levels
    from pyqcu.cuda._schur_op import CudaCoarseSchurOp
    import time

    g, ce, co, cei, coi = fields
    del g, ce, co, cei, coi
    lonvs, hnn_l, hdg_l, sit_l = transition1
    fine_odd = (int(local_shape[0]), int(local_shape[1]),
                int(local_shape[2]), int(local_shape[3]) // 2)
    current_fine = [fine_odd[axis] // int(mg_grid[axis]) for axis in range(4)]
    use_batch_env = (os.environ.get("PYQCU_MG_DEEP_BATCH_BUILD", "1")
                     != "0")
    deep_inner_cpp = (
        os.environ.get("PYQCU_MG_DEEP_INNER_CPP",
                       os.environ.get("PYQCU_MG_TRANSITION_INNER_CPP", "1"))
        != "0")
    try:
        deep_nv_iters = int(os.environ.get("PYQCU_MG_DEEP_NV_ITERS", "1"))
    except ValueError:
        deep_nv_iters = 1
    deep_nv_iters = max(1, deep_nv_iters)
    tmp_set_ptrs = tmp_params = tmp_argv = None
    tmp_abi_active = False
    if use_batch_env:
        try:
            tmp_set_ptrs = torch.zeros(
                define._SET_PTRS_SIZE_, dtype=torch.int64)
            tmp_params = runtime.params.clone()
            tmp_params[define._SET_INDEX_] = 0
            tmp_params[define._SET_PLAN_] = define._SET_PLAN1_
            tmp_argv = runtime.argv.clone()
            if hasattr(runtime, "set_ptrs"):
                tmp_set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
                    runtime.set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_])
            qcu_module.applyInitQcu(tmp_set_ptrs, tmp_params, tmp_argv)
            tmp_abi_active = True
        except Exception:
            tmp_set_ptrs = tmp_params = tmp_argv = None
            use_batch_env = False
    for level in range(2, int(levels)):
        current_coarse = [current_fine[axis] // int(mg_grid[axis])
                          for axis in range(4)]
        dt = (runtime.params[define._DATA_TYPE_] == define._LAT_C128_
              and torch.complex128 or torch.complex64)
        t_level_start = time.perf_counter()
        use_batch = (os.environ.get("PYQCU_MG_DEEP_BATCH_BUILD", "1")
                     != "0")
        built = False
        if use_batch:
            try:
                from pyqcu.torch.tools._multigrid import (
                    _stencil_matvec_batch, build_stencil_mt,
                    give_null_vecs_mt)
                from pyqcu import tools as _tools_mg
                if (deep_inner_cpp
                        and hasattr(qcu_module,
                                   "applyMultigridCoarseDslashWideQcu")
                        and hasattr(qcu_module,
                                   "applyMultigridACoarseSolveQcu")):
                    lonv = _deep_null_vectors_cpp(
                        qcu_module, define,
                        parent_sit=sit_l[-1], parent_hnn=hnn_l[-1],
                        parent_hdg=hdg_l[-1],
                        e_child=int(dof[level]),
                        e_parent=int(dof[level - 1]),
                        current_fine=current_fine,
                        current_coarse=current_coarse,
                        device=runtime.device, rounds=deep_nv_iters,
                        seed=seed, tol=float(nv_tol))
                else:
                    stencil = (sit_l[-1], hnn_l[-1], hdg_l[-1])
                    matvec_batch = (
                        lambda x, _st=stencil: _stencil_matvec_batch(_st, x))
                    null_vecs = give_null_vecs_mt(
                        None, int(dof[level]), int(dof[level - 1]),
                        list(current_fine), dt, runtime.device,
                        nv_iters=deep_nv_iters, verbose=False,
                        nv_tol=float(nv_tol), batch_matvec=matvec_batch,
                        seed=seed)
                    lonv = _tools_mg.local_orthogonalize(
                        null_vecs=null_vecs,
                        coarse_lat_size=list(current_coarse), verbose=False)
                t_null_done = time.perf_counter()
                E_c = int(dof[level])
                E_p = int(dof[level - 1])
                sit_t = torch.zeros(
                    (E_c, E_c, *current_coarse), dtype=dt,
                    device=runtime.device)
                hnn_t = torch.zeros(
                    (2, 4, E_c, E_c, *current_coarse), dtype=dt,
                    device=runtime.device)
                hdg_t = torch.zeros(
                    (2, 2, 6, E_c, E_c, *current_coarse), dtype=dt,
                    device=runtime.device)
                if runtime.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(runtime.device)
                status = qcu_module.applyMultigridBuildTransitionStencilQcu(
                    sit_t, hnn_t, hdg_t, lonv, sit_l[-1], hnn_l[-1],
                    hdg_l[-1], tmp_set_ptrs, tmp_params, E_c, E_p,
                    int(current_fine[0]), int(current_fine[1]),
                    int(current_fine[2]), int(current_fine[3]),
                    int(current_coarse[0]), int(current_coarse[1]),
                    int(current_coarse[2]), int(current_coarse[3]), 8)
                if int(status) != 0:
                    raise RuntimeError(
                        "applyMultigridBuildTransitionStencilQcu failed with "
                        f"status {int(status)} (level={level})")
                if bool(os.environ.get("PYQCU_MG_SETUP_PROFILE") == "1"):
                    t_stencil_done = time.perf_counter()
                    print(
                        "PYQCU::MG_SETUP_PROFILE: deep "
                        f"level={level} null={t_null_done - t_level_start:.3f}s "
                        f"stencil={t_stencil_done - t_null_done:.3f}s",
                        flush=True)
                nv = [lonv]
                hnn = [hnn_t]
                hdg = [hdg_t]
                sit = [sit_t]
                built = True
            except Exception as exc:
                built = False
                if bool(os.environ.get("PYQCU_MG_SETUP_PROFILE") == "1"):
                    print("PYQCU::MG_SETUP_PROFILE: batched deep build "
                          f"fallback level={level}: {exc!r}", flush=True)
        if not built:
            old_plan = int(runtime.params[define._SET_PLAN_])
            runtime.params[define._SET_PLAN_] = define._SET_PLAN1_
            try:
                n_threads = int(os.environ.get("PYQCU_MG_DEEP_THREADS",
                                               "1"))
            except ValueError:
                n_threads = 1
            n_threads = max(1, min(n_threads, int(dof[level]), 8))
            parent_ops = [
                CudaCoarseSchurOp(
                    runtime.argv, int(dof[level - 1]),
                    [int(value) for value in current_fine],
                    (sit_l[-1], hnn_l[-1], hdg_l[-1]), runtime.device,
                    runtime.params)
                for _ in range(n_threads)
            ]
            try:
                nv, hnn, hdg, sit = build_schur_levels(
                    None, None, 2, [int(dof[level - 1]),
                                    int(dof[level])],
                    [int(value) for value in mg_grid],
                    [current_fine[0], current_fine[1], current_fine[2],
                     current_fine[3] * 2], int(dof[level]), dt,
                    runtime.device, nv_iters=deep_nv_iters,
                    use_cache=False, nv_tol=float(nv_tol),
                    matvec_ops=parent_ops, nthreads=n_threads,
                    av=runtime.argv, params_template=runtime.params,
                    batch_build=False, E_parent=int(dof[level - 1]),
                    cache_tag=f"parentE{int(dof[level - 1])}",
                    mass=mass, csw=csw, verbose=False)
            finally:
                for parent_op in parent_ops:
                    parent_op.release()
                runtime.params[define._SET_PLAN_] = old_plan
        lonvs.extend(list(nv))
        hnn_l.extend(list(hnn))
        hdg_l.extend(list(hdg))
        sit_l.extend(list(sit))
        current_fine = current_coarse
    if tmp_abi_active:
        try:
            qcu_module.applyEndQcu(tmp_set_ptrs, tmp_params)
        except Exception:
            pass
    return lonvs, hnn_l, hdg_l, sit_l


def build_legacy_assets(*, runtime: Any, qcu_module: Any, define: Any,
                        fields: tuple[Any, Any, Any, Any, Any],
                        local_shape: Sequence[int], levels: int,
                        dof: Sequence[int], mg_grid: Sequence[int],
                        nv_iters: int, seed: int, nv_tol: float,
                        atol: float, restart: int, coarse_max_iter: int,
                        coarse_tol_factor: float, backend: str,
                        mass: float | None = None,
                        csw: float | None = None,
                        full_gauge: Any = None,
                        grid: Sequence[int] | None = None,
                        whole_lat: Sequence[int] | None = None,
                        asset_runtime: Any = None,
                        asset_fields: tuple[Any, Any, Any, Any, Any] | None = None,
                        asset_full_gauge: Any = None,
                        coarse_data_type: int | None = None) -> tuple[
                            list[Any], list[Any], list[Any], list[Any]]:
    """Build every coarse transition for a native Legacy-MG solve.

    Returns per-transition lists ``(lonvs, hop_nn, hop_diag, sitting)``.
    The first transition uses the native C++ builders on both backends.
    Deeper CUDA transitions use the shipped wide-stencil operator; KUPL
    currently supports two-level native hierarchies (one transition).
    """
    levels_value = int(levels)
    if levels_value < 2:
        raise ValueError("native Legacy-MG requires levels >= 2")
    if levels_value > 4:
        raise ValueError(
            "native Legacy-MG supports at most 4 levels (params ABI has "
            "four level descriptors)")
    dof_values = tuple(int(value) for value in dof)
    if len(dof_values) < levels_value:
        raise ValueError(
            f"dof needs {levels_value} entries for levels={levels_value}, "
            f"got {dof_values}")
    if int(dof_values[0]) != 12:
        raise ValueError(
            "native Legacy-MG fine-level dof must be 12 (spin x color), "
            f"got dof[0]={dof_values[0]}")
    fine_odd = (int(local_shape[0]), int(local_shape[1]),
                int(local_shape[2]), int(local_shape[3]) // 2)
    coarse1 = _check_level_geometry(fine_odd, mg_grid, 2)[0]
    configure_legacy_mg(runtime.params, runtime.argv, define, local_shape,
                        levels_value, dof_values, mg_grid, atol, restart,
                        coarse_max_iter, coarse_tol_factor,
                        coarse_data_type=coarse_data_type)
    active_runtime = asset_runtime if asset_runtime is not None else runtime
    if (str(backend) == "kupl" and asset_runtime is not None
            and levels_value > 2):
        fine_type = int(runtime.params[define._DATA_TYPE_])
        first_type = int(coarse_data_type
                         if coarse_data_type is not None else fine_type)
        for index in range(1, levels_value):
            base = define._MG_LEVEL1_E_ + 8 * (index - 1)
            runtime.params[base + 6] = (
                first_type if index == 1 else fine_type)
    active_fields = asset_fields if asset_fields is not None else fields
    active_full_gauge = (asset_full_gauge if asset_full_gauge is not None
                         else full_gauge)
    grid_tuple = tuple(int(runtime.params[define._GRID_X_ + a]) for a in range(4))
    if (str(backend) in ("cuda", "kupl")
            and (active_full_gauge is not None and whole_lat is not None
                 and any(v != 1 for v in grid_tuple))):
        local_null = _native_null_vectors(
            active_runtime, qcu_module, define, fields=active_fields,
            fine_odd=fine_odd, coarse=coarse1, dof_parent=12,
            dof_coarse=int(dof_values[1]), mg_grid=mg_grid,
            nv_iters=nv_iters, seed=seed, nv_tol=nv_tol)
        if levels_value == 2:
            from pyqcu.cuda.multigrid._distributed_legacy import (
                build_distributed_cuda_assets)
            return build_distributed_cuda_assets(
                runtime=active_runtime, qcu_module=qcu_module, define=define,
                local_fields=active_fields, local_null=local_null,
                local_gauge_full=active_full_gauge, lattice=whole_lat,
                grid=grid_tuple, local_shape=tuple(int(v) for v in local_shape),
                mass=float(mass if mass is not None else 0.05),
                csw=float(csw if csw is not None else 1.0),
                dof=dof_values, mg_grid=mg_grid, seed=seed, atol=atol,
                restart=restart, coarse_max_iter=coarse_max_iter,
                coarse_tol_factor=coarse_tol_factor, backend=str(backend))
        if str(backend) == "kupl" and active_runtime is not runtime:
            from pyqcu.cuda.multigrid._distributed_legacy import (
                build_distributed_cuda_assets)
            level1_assets = build_distributed_cuda_assets(
                runtime=active_runtime, qcu_module=qcu_module,
                define=define, local_fields=active_fields,
                local_null=local_null, local_gauge_full=active_full_gauge,
                lattice=whole_lat, grid=grid_tuple,
                local_shape=tuple(int(v) for v in local_shape),
                mass=float(mass if mass is not None else 0.05),
                csw=float(csw if csw is not None else 1.0),
                dof=dof_values, mg_grid=mg_grid, seed=seed, atol=atol,
                restart=restart, coarse_max_iter=coarse_max_iter,
                coarse_tol_factor=coarse_tol_factor, backend=str(backend))
            return _build_kupl_mixed_deep_assets(
                level1_assets=level1_assets, runtime=runtime,
                qcu_module=qcu_module, define=define,
                local_shape=tuple(int(v) for v in local_shape),
                dof=dof_values, mg_grid=mg_grid, seed=seed,
                levels=levels_value, nv_iters=nv_iters, nv_tol=nv_tol,
                mass=mass, csw=csw, atol=atol, restart=restart,
                coarse_max_iter=coarse_max_iter,
                coarse_tol_factor=coarse_tol_factor)
        return _build_distributed_deep_cuda_assets(
            runtime=runtime, qcu_module=qcu_module, define=define,
            local_fields=active_fields, local_null=local_null,
            local_gauge_full=active_full_gauge,
            lattice=tuple(int(v) for v in whole_lat), grid=grid_tuple,
            local_shape=tuple(int(v) for v in local_shape), mass=mass,
            csw=csw, dof=dof_values, mg_grid=mg_grid, seed=seed, atol=atol,
            restart=restart, coarse_max_iter=coarse_max_iter,
            coarse_tol_factor=coarse_tol_factor, backend=str(backend),
            levels=levels_value, nv_iters=nv_iters, nv_tol=nv_tol)
    first = _native_transition(
        active_runtime, qcu_module, define, fields=active_fields,
        fine_odd=fine_odd, coarse=coarse1, dof_parent=12,
        dof_coarse=int(dof_values[1]), mg_grid=mg_grid,
        nv_iters=nv_iters, seed=seed, nv_tol=nv_tol, backend=str(backend))
    lonvs, hnn_l, hdg_l, sit_l = ([first[0]], [first[1]], [first[2]], [first[3]])
    if levels_value == 2:
        return lonvs, hnn_l, hdg_l, sit_l
    if str(backend) == "kupl" and active_runtime is not runtime:
        return _build_kupl_mixed_deep_assets(
            level1_assets=(lonvs, hnn_l, hdg_l, sit_l), runtime=runtime,
            qcu_module=qcu_module, define=define, local_shape=local_shape,
            dof=dof_values, mg_grid=mg_grid, seed=seed,
            levels=levels_value, nv_iters=nv_iters, nv_tol=nv_tol,
            mass=mass, csw=csw, atol=atol, restart=restart,
            coarse_max_iter=coarse_max_iter,
            coarse_tol_factor=coarse_tol_factor)
    return _build_deep_cuda(
        active_runtime, qcu_module, define, fields=active_fields,
        local_shape=local_shape, levels=levels_value, dof=dof_values,
        mg_grid=mg_grid, nv_iters=nv_iters, seed=seed, nv_tol=nv_tol,
        mass=mass, csw=csw, coarse_max_iter=coarse_max_iter,
        coarse_tol_factor=coarse_tol_factor, atol=atol, restart=restart,
        transition1=(lonvs, hnn_l, hdg_l, sit_l))


def outer_mode_word(define: Any, *, outer: str, smoother: str,
                    mu_post: int = 20, backend: str = "cuda") -> int:
    """Encode the native ``_MG_USE_OUTER_MODE_`` word."""
    outer_name = str(outer).strip().lower().replace("_", "-")
    if outer_name == "bicgstab":
        if str(backend) == "kupl":
            return int(define._MG_MODE_BICGSTABL_)
        return int(define._MG_MODE_BICGSTAB_)
    mapping = {
        "fgmres": "_MG_MODE_FGMRES_",
        "gmres": "_MG_MODE_FGMRES_",
        "ca-gcr": "_MG_MODE_CA_GCR_",
        "cagcr": "_MG_MODE_CA_GCR_",
        "gcr": "_MG_MODE_CA_GCR_",
    }
    if outer_name not in mapping or not hasattr(define, mapping[outer_name]):
        raise ValueError(f"unsupported native MG outer solver {outer!r}")
    word = int(getattr(define, mapping[outer_name]))
    smoother_name = str(smoother).strip().lower()
    if smoother_name in ("", "default", "mr"):
        word |= int(define._MG_MODE_MR_SMOOTHER_)
    elif smoother_name == "chebyshev":
        word |= int(define._MG_MODE_CHEBYSHEV_)
    else:
        raise ValueError(f"unsupported native MG smoother {smoother!r}")
    word |= int(define.encode_mu_post(int(mu_post)))
    return word


def fill_set_ptrs(runtime: Any, assets: tuple[list[Any], list[Any],
                                               list[Any], list[Any]]) -> None:
    """Write coarse tensor addresses into ``set_ptrs[30 + 4*level + slot]``."""
    lonvs, hop_nn, hop_diag, sitting = assets
    count = len(lonvs)
    for level in range(count):
        base = 30 + 4 * level
        tensors = (lonvs[level], hop_nn[level], hop_diag[level], sitting[level])
        for slot, tensor in enumerate(tensors):
            runtime.set_ptrs[base + slot] = int(tensor.data_ptr())


def clear_set_ptrs(runtime: Any, count: int) -> None:
    """Clear the coarse pointer slots owned by a native MG instance."""
    for level in range(int(count)):
        base = 30 + 4 * level
        for slot in range(4):
            runtime.set_ptrs[base + slot] = 0
