# [PASS-v20261220]
"""3D Laplacian matvec adapter -- connects ``applyLaplacianQcu`` to ``tr_lanczos``.

This module only handles shape and backend adaptation, not the Laplacian
itself.

## Why it is needed

`pyqcu.torch.solver.tr_lanczos` has interface ``matvec(v: Tensor) -> Tensor``
and assumes ``v``'s shape is exactly the operator domain
(`_lanczos.py:36,41-42,54`). PyQCU's 3D Laplacian (``applyLaplacianQcu``) has
several special layout constraints:

- The field is a ``[3, Lx, Ly, Lz]`` **color vector**, with no spin dimension
  and not a parity-split layout (compare
  ``pyqcu/testing/qcu/single_qcu_laplacian.py:23-26``);
- ``params[_LAT_T_]`` must be set to 1 and ``params[_LAT_XYZT_]`` to
  ``Lx*Ly*Lz`` (``single_qcu_laplacian.py:31``);
- Gauge shape is ``[3, 3, 3, Lx, Ly, Lz]``, i.e.
  ``[colour_out, colour_in, direction, ...]``;
- Each call goes through a complete QCU lifecycle (init -> operation -> end).

Hand-rolling these details is error-prone and spreads test-script temporary
conventions into production code. Here they are consolidated into a reusable
callable.

## Three backends

``backend="reference"`` (default)
    Pure PyTorch reference implementation
    ``6*x - sum_{mu in {x,y,z}}(shift)`` with unit gauge field. Identical to
    ``laplace_ref`` in ``single_qcu_laplacian.py:10-14``. Independent of
    CUDA/KUPL, runs on any device, and is suitable for first validating
    tr_lanczos algorithm behavior.

``backend="cuda"`` / ``backend="kupl"``
    Calls native ``applyLaplacianQcu``. Requires the corresponding backend to
    be built and the device to be available. Non-unit gauge fields are passed
    via the ``gauge`` argument.

## Boundary conditions

Native Laplacian kernels are **purely periodic**
(``move_forward``/``move_backward`` only take modulo), and PyQCU currently has
no directional boundary phase. This adapter therefore also defaults to
periodic; the ``reference`` backend provides ``boundary_phase`` for pure
Python antiperiodic comparison experiments (the only place boundary effects
can be validated, since native backends do not yet support them).
"""

from __future__ import annotations

from typing import Optional, Sequence

import pyqcu.cann as _torch

__all__ = ["laplacian_matvec", "laplacian_reference_matvec"]


def _normalize_phase(boundary_phase: Optional[Sequence[float]]) -> tuple:
    if boundary_phase is None:
        return (1.0, 1.0, 1.0, 1.0)
    phase = tuple(float(p) for p in boundary_phase)
    if len(phase) != 4:
        raise ValueError(f"boundary_phase 必须是 4 个方向的分量，收到 {len(phase)} 个")
    for value in phase:
        if value not in (-1.0, 1.0):
            raise ValueError(f"boundary_phase 的分量只能是 +1 或 -1，收到 {value}")
    return phase


def laplacian_reference_matvec(x, *, boundary_phase=None, dtype=None):
    """Unit-gauge 3D Laplacian reference matvec:
    ``6*x - sum_{mu<3}(x_{mu+} + x_{mu-})``.

    Args:
        x: ``[3, Lx, Ly, Lz]``, with spacetime as the last 3 axes.
        boundary_phase: four-direction phase ``[p_x, p_y, p_z, p_t]``, default
            all +1 (periodic). Spatial antiperiodicity is implemented by
            multiplying the wrapped slice by ``-1``; the time component does
            not participate in this function (Laplacian is 3D) and is retained
            only to align with the QUDA/MILC ``boundary_phase[4]`` convention.
        dtype: output dtype; defaults to preserving ``x``'s dtype.

    Returns:
        Tensor of the same shape as ``x``.
    """
    phase = _normalize_phase(boundary_phase)
    out = 6.0 * x
    for axis in range(3):
        ward = x.ndim - 3 + axis
        forward = _torch.roll(x, -1, ward)
        backward = _torch.roll(x, 1, ward)
        if phase[axis] < 0:
            # Antiperiodic: the single hop crossing the global boundary in
            # this direction is multiplied by -1.
            # roll(x,-1)[i] = x[i+1], so roll(x,-1)[last] = x[0]: the forward
            # hop crosses the boundary only at the **last** slice.
            # roll(x,+1)[i] = x[i-1], so roll(x,+1)[first] = x[last]: the
            # backward hop crosses the boundary only at the **first** slice.
            forward = _apply_boundary_sign(forward, ward, at_start=False)
            backward = _apply_boundary_sign(backward, ward, at_start=True)
        out = out - forward - backward
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    return out


def _apply_boundary_sign(field, axis: int, *, at_start: bool):
    """Multiply the start or end slice along ``axis`` by -1 (for antiperiodic boundaries)."""
    index = 0 if at_start else -1
    selector = [slice(None)] * field.ndim
    selector[axis] = index
    result = field.clone()
    result[tuple(selector)] = -result[tuple(selector)]
    return result


def _native_process_grid(define) -> tuple[int, int, int, int]:
    """Return a valid 3D process grid for the native Laplacian.

    ``tools.give_grid_size()`` factors the 4D lattice and sorts the axes
    ascending, so two ranks become ``[1, 1, 1, 2]``: the factor sits on t,
    which a 3D Laplacian cannot use.  Fold the time factor into x
    (``[2, 1, 1, 1]``), matching the historical MPI probe, and keep t = 1.
    For four ranks the same fold gives ``(2, 1, 2, 1)`` (the factoriser puts
    the second 2 on z); a caller that splits x into four slabs must pass
    ``grid=(4, 1, 1, 1)`` explicitly.  The default is a deterministic 3D
    factorisation, not an x-split convention; the caller's local slicing and
    rank-to-coordinate mapping must use exactly the same grid.
    """
    from pyqcu import tools

    grid = [int(value) for value in tools.give_grid_size()]
    grid[0] *= grid[3]
    grid[3] = 1
    return tuple(grid)


def laplacian_matvec(
    x,
    *,
    backend: str = "reference",
    gauge=None,
    boundary_phase=None,
    device=None,
    dtype=None,
    grid=None,
):
    """Wrap ``applyLaplacianQcu`` or the pure-torch reference implementation
    into a matvec usable by ``tr_lanczos``.

    Args:
        x: ``[3, Lx, Ly, Lz]`` color-vector field.
        backend: ``"reference"`` (default) / ``"cuda"`` / ``"kupl"``.
        gauge: gauge field used by native backends, shape
            ``[3, 3, 3, Lx, Ly, Lz]``; ignored for
            ``backend="reference"``.
        boundary_phase: supported only by the ``reference`` backend (see
            :func:`laplacian_reference_matvec`).
        device: output device; defaults to follow ``x``.
        dtype: output dtype; defaults to follow ``x``.
        grid: 3D process grid for native backends, a 4-tuple with
            ``grid[3]`` required to be 1. By default the t factor from
            ``give_grid_size()`` is folded into x (2 ranks ->
            ``[2,1,1,1]``, 4 ranks -> ``[2,1,2,1]``); the MPI caller's local
            slicing and rank coordinates must use the same grid; pass
            ``grid=(4,1,1,1)`` explicitly if splitting x into four parts.

    Returns:
        Tensor of the same shape as ``x``.

    Raises:
        ValueError: unknown ``backend``, wrong ``x`` shape, or missing
            ``gauge`` for native backends.
        RuntimeError: native backend unavailable (not built or device missing).
    """
    if backend == "reference":
        return laplacian_reference_matvec(x, boundary_phase=boundary_phase, dtype=dtype)

    if backend not in ("cuda", "kupl"):
        raise ValueError(f"未知 backend={backend!r}，只支持 'reference' / 'cuda' / 'kupl'")

    if x.ndim != 4:
        raise ValueError(f"原生 Laplacian 需要 [3, Lx, Ly, Lz]，收到 {tuple(x.shape)}")
    if gauge is None:
        raise ValueError(f"backend={backend!r} 需要传入 gauge（形状 [3,3,3,Lx,Ly,Lz]）")

    color, lx, ly, lz = x.shape
    if color != 3:
        raise ValueError(f"色维必须是 3，收到 {color}")
    if tuple(gauge.shape) != (3, 3, 3, lx, ly, lz):
        raise ValueError(
            f"gauge 形状应为 {(3, 3, 3, lx, ly, lz)}，收到 {tuple(gauge.shape)}"
        )

    from pyqcu.cuda import define

    # Native kernels interpret gauge and field pointers with the **same**
    # _DATA_TYPE_, so both must have the same dtype; on mismatch, reinterpreting
    # would silently give an O(1e158) wrong answer, so fail closed.
    if gauge.dtype != x.dtype:
        raise ValueError(
            f"backend={backend!r} 需要 gauge 与场的 dtype 一致，"
            f"收到 gauge={gauge.dtype} / x={x.dtype}")

    if backend == "cuda":
        from pyqcu.cuda import qcu as native
    else:
        # Must import the qcu submodule, not the pyqcu.kupl package itself:
        # `from pyqcu import kupl` gets the package, and `kupl.applyLaplacianQcu`
        # goes through the package __getattr__ whitelist (only qcu/define/
        # multigrid/Legacy/Strict), raising AttributeError instead of forwarding
        # to the binding layer.
        from pyqcu.kupl import qcu as native

    if device is not None and getattr(x, "device", None) != device:
        x = x.to(device)
    out = _torch.zeros_like(x)

    # define.py provides module-level templates (params/argv/set_ptrs), not
    # factory functions; copy to avoid polluting global conventions (AGENTS.md
    # parameter protocol).
    params = define.params.clone()
    params[define._LAT_X_] = lx
    params[define._LAT_Y_] = ly
    params[define._LAT_Z_] = lz
    # The standalone Laplacian kernel internally uses a T=1 3D color field;
    # these two entries must be overridden explicitly.
    params[define._LAT_T_] = 1
    params[define._LAT_XYZT_] = lx * ly * lz
    params[define._SET_PLAN_] = define._SET_PLAN_N_2_

    # The module-level template is built at import time with the process
    # grid, but the native Laplacian is a 3D operator and the C++ LatticeSet
    # compares the params grid to MPI_COMM_WORLD.  Refresh the grid and the
    # node identity on every call; otherwise a 2-rank invocation sends
    # give_grid_size()'s t factor [1,1,1,2] and aborts with
    # "process-grid product does not equal MPI_COMM_WORLD size".
    selected_grid = (tuple(int(value) for value in grid)
                     if grid is not None else _native_process_grid(define))
    if len(selected_grid) != 4 or any(value <= 0 for value in selected_grid):
        raise ValueError("grid must contain four positive integers")
    if int(selected_grid[3]) != 1:
        raise ValueError(
            "the native 3D Laplacian requires grid[3] == 1, "
            f"got {selected_grid}")
    grid_product = (int(selected_grid[0]) * int(selected_grid[1]) *
                    int(selected_grid[2]) * int(selected_grid[3]))
    if grid_product != int(define.size):
        raise ValueError(
            f"grid {selected_grid} does not match MPI_COMM_WORLD size "
            f"{int(define.size)}")
    params[define._GRID_X_], params[define._GRID_Y_], \
        params[define._GRID_Z_], params[define._GRID_T_] = selected_grid
    params[define._NODE_RANK_] = int(define.rank)
    params[define._NODE_SIZE_] = int(define.size)

    # The module-level template's _DATA_TYPE_ is always _LAT_C64_
    # (pyqcu/cuda/define.py params initialization) and must be overridden to
    # the actual field dtype: otherwise a c128 caller's 16-byte elements are
    # reinterpreted as 8-byte by KUPL, measured relative error 8.3e158 (not
    # roundoff noise).
    params[define._DATA_TYPE_] = int(define.epytd(x.dtype).item())

    set_ptrs = define.set_ptrs.clone()

    # **Both backends must use the applyInitQcu -> operation -> applyEndQcu
    # transaction** (AGENTS.md "call lifecycle"). The Cython bridge's
    # applyLaplacianQcu only forwards 5 pointers to the C API
    # (`qcu.pyx:197-205`) and **does not manage lifecycle**.
    # Earlier the CUDA branch called it directly with all-zero `set_ptrs` ->
    # C++ dereferenced null pointers -> SIGSEGV (measured job 74786529:
    # `define_set_ptrs_absmax: 0`).
    argv = define.make_argv(
        float(define.argv[define._MASS_]),
        atol=float(define.argv[define._ATOL_]),
        sigma=float(define.argv[define._SIGMA_]),
        csw=float(define.argv[define._CSW_]),
        data_type=int(params[define._DATA_TYPE_]))
    native.applyInitQcu(set_ptrs, params, argv)
    try:
        native.applyLaplacianQcu(out, x, gauge, set_ptrs, params)
    finally:
        native.applyEndQcu(set_ptrs, params)

    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    return out


class NativeLaplacianSession:
    """One ``applyInitQcu`` / many ``applyLaplacianQcu`` / one ``applyEndQcu``.

    The eigensolver applies the same native Laplacian hundreds of times with
    one fixed gauge.  Re-entering the single-operation transaction per matvec
    re-initialises the backend and copies the full gauge each time (measured
    ~17 s per matvec at L64 on one rank, which makes eigensolves at scale
    infeasible).  A session keeps the native set alive across the iteration
    and is closed explicitly by the caller; the one-shot ``laplacian_matvec``
    behaviour is unchanged.
    """

    def __init__(self, x, *, backend: str = "kupl", gauge=None, grid=None,
                 device=None, dtype=None):
        if backend not in ("cuda", "kupl"):
            raise ValueError(
                f"NativeLaplacianSession 只支持 'cuda'/'kupl'，收到 {backend!r}")
        if x.ndim != 4:
            raise ValueError(f"原生 Laplacian 需要 [3, Lx, Ly, Lz]，收到 {tuple(x.shape)}")
        if gauge is None:
            raise ValueError(f"backend={backend!r} 需要传入 gauge（形状 [3,3,3,Lx,Ly,Lz]）")
        color, lx, ly, lz = x.shape
        if color != 3:
            raise ValueError(f"色维必须是 3，收到 {color}")
        if tuple(gauge.shape) != (3, 3, 3, lx, ly, lz):
            raise ValueError(
                f"gauge 形状应为 {(3, 3, 3, lx, ly, lz)}，收到 {tuple(gauge.shape)}")
        if gauge.dtype != x.dtype:
            raise ValueError(
                f"backend={backend!r} 需要 gauge 与场的 dtype 一致，"
                f"收到 gauge={gauge.dtype} / x={x.dtype}")

        from pyqcu.cuda import define
        if backend == "cuda":
            from pyqcu.cuda import qcu as native
        else:
            from pyqcu.kupl import qcu as native

        if device is not None and getattr(x, "device", None) != device:
            x = x.to(device)
        self._out = _torch.zeros_like(x)
        self._gauge = gauge
        self._out_dtype = dtype
        self._native = native

        params = define.params.clone()
        params[define._LAT_X_] = lx
        params[define._LAT_Y_] = ly
        params[define._LAT_Z_] = lz
        params[define._LAT_T_] = 1
        params[define._LAT_XYZT_] = lx * ly * lz
        params[define._SET_PLAN_] = define._SET_PLAN_N_2_
        selected_grid = (tuple(int(value) for value in grid)
                         if grid is not None else _native_process_grid(define))
        if len(selected_grid) != 4 or any(value <= 0 for value in selected_grid):
            raise ValueError("grid must contain four positive integers")
        if int(selected_grid[3]) != 1:
            raise ValueError(
                "the native 3D Laplacian requires grid[3] == 1, "
                f"got {selected_grid}")
        grid_product = (int(selected_grid[0]) * int(selected_grid[1]) *
                        int(selected_grid[2]) * int(selected_grid[3]))
        if grid_product != int(define.size):
            raise ValueError(
                f"grid {selected_grid} does not match MPI_COMM_WORLD size "
                f"{int(define.size)}")
        params[define._GRID_X_], params[define._GRID_Y_], \
            params[define._GRID_Z_], params[define._GRID_T_] = selected_grid
        params[define._NODE_RANK_] = int(define.rank)
        params[define._NODE_SIZE_] = int(define.size)
        params[define._DATA_TYPE_] = int(define.epytd(x.dtype).item())
        self._set_ptrs = define.set_ptrs.clone()
        self._params = params
        self._argv = define.make_argv(
            float(define.argv[define._MASS_]),
            atol=float(define.argv[define._ATOL_]),
            sigma=float(define.argv[define._SIGMA_]),
            csw=float(define.argv[define._CSW_]),
            data_type=int(params[define._DATA_TYPE_]))
        self._closed = False
        native.applyInitQcu(self._set_ptrs, self._params, self._argv)

    def matvec(self, x):
        if self._closed:
            raise RuntimeError("NativeLaplacianSession is closed")
        if tuple(x.shape) != tuple(self._out.shape):
            raise ValueError(
                f"session matvec shape {tuple(x.shape)} != "
                f"{tuple(self._out.shape)}")
        self._native.applyLaplacianQcu(
            self._out, x, self._gauge, self._set_ptrs, self._params)
        out = self._out.clone()
        if self._out_dtype is not None and out.dtype != self._out_dtype:
            out = out.to(self._out_dtype)
        return out

    def matvec_into(self, x, out):
        """Apply the Laplacian writing directly into caller-owned ``out``.

        Avoids the extra clone/copy of :meth:`matvec` when the caller already
        owns a preallocated output tensor (the four-stage facade path).
        """
        if self._closed:
            raise RuntimeError("NativeLaplacianSession is closed")
        if tuple(x.shape) != tuple(self._out.shape):
            raise ValueError(
                f"session matvec shape {tuple(x.shape)} != "
                f"{tuple(self._out.shape)}")
        if tuple(out.shape) != tuple(self._out.shape):
            raise ValueError(
                f"out shape {tuple(out.shape)} != {tuple(self._out.shape)}")
        if (out.dtype != x.dtype or out.device != x.device or
                not out.is_contiguous() or not x.is_contiguous()):
            raise ValueError(
                "matvec_into requires contiguous x/out with matching "
                "dtype/device")
        self._native.applyLaplacianQcu(
            out, x, self._gauge, self._set_ptrs, self._params)
        if self._out_dtype is not None and out.dtype != self._out_dtype:
            converted = out.to(self._out_dtype)
            out.copy_(converted)
        return out

    def close(self) -> None:
        if not self._closed:
            self._native.applyEndQcu(self._set_ptrs, self._params)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


def laplacian_matvec_session(x, *, backend: str = "kupl", gauge=None,
                             grid=None, device=None, dtype=None):
    """Open a reusable native-Laplacian session (see :class:`NativeLaplacianSession`)."""
    return NativeLaplacianSession(
        x, backend=backend, gauge=gauge, grid=grid, device=device, dtype=dtype)
