"""3D Laplacian matvec 适配器 —— 把 ``applyLaplacianQcu`` 接到 ``tr_lanczos``。

本模块只负责"形状与后端适配"，不实现 Laplacian 本身。

## 为什么需要它

`pyqcu.torch.solver.tr_lanczos` 的接口是 ``matvec(v: Tensor) -> Tensor``，
且它假设 ``v`` 的形状就是算符定义域（`_lanczos.py:36,41-42,54`）。
而 PyQCU 的 3D Laplacian（``applyLaplacianQcu``）有几个特殊的布局约束：

- 场是 ``[3, Lx, Ly, Lz]`` 的**色向量**，没有 spin 维，也不是 parity-split 布局
  （对照 ``pyqcu/testing/qcu/single_qcu_laplacian.py:23-26``）；
- 必须把 ``params[_LAT_T_]`` 设为 1、``params[_LAT_XYZT_]`` 设为 ``Lx*Ly*Lz``
  （``single_qcu_laplacian.py:31``）；
- gauge 形状是 ``[3, 3, 3, Lx, Ly, Lz]``，即 ``[colour_out, colour_in, direction, ...]``；
- 每次调用要走一个完整的 QCU 生命周期（init → operation → end）。

直接手搓这些细节容易出错，而且会把测试脚本的临时约定扩散到生产代码里。
这里把它们收敛成一个可复用的 callable。

## 三种后端

``backend="reference"``（默认）
    纯 PyTorch 参考实现 ``6*x - Σ_{mu∈{x,y,z}}(shift)``，单位规范场。
    与 ``single_qcu_laplacian.py:10-14`` 的 ``laplace_ref`` 完全一致。
    不依赖 CUDA/KUPL，可在任何设备上跑，适合先用它验证 tr_lanczos 的算法行为。

``backend="cuda"`` / ``backend="kupl"``
    调用原生 ``applyLaplacianQcu``。需要对应后端已构建且设备可用。
    非单位规范场时通过 ``gauge`` 参数传入。

## 边界条件

原生 Laplacian kernel 是**纯周期**的（``move_forward``/``move_backward`` 只做取模），
PyQCU 目前没有任何方向性边界相位。因此本适配器也默认周期；
``reference`` 后端提供 ``boundary_phase`` 参数以便在纯 Python 侧做反周期对照实验
（这是唯一能验证边界效应的地方，因为原生后端还不支持）。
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
    """单位规范场的 3D Laplacian 参考 matvec：``6*x - Σ_{mu<3}(x_{mu+} + x_{mu-})``。

    Args:
        x: ``[3, Lx, Ly, Lz]``，时空维是最后 3 轴。
        boundary_phase: 4 方向相位 ``[p_x, p_y, p_z, p_t]``，默认全 +1（周期）。
            空间方向的反周期通过在被环绕的那一层乘 ``-1`` 实现；时间方向在本函数里
            不参与（Laplacian 是 3D 的），保留该分量只是为了与 QUDA/MILC 的
            ``boundary_phase[4]`` 约定对齐。
        dtype: 输出 dtype，默认保持 ``x`` 的 dtype。

    Returns:
        与 ``x`` 同形状的张量。
    """
    phase = _normalize_phase(boundary_phase)
    out = 6.0 * x
    for axis in range(3):
        ward = x.ndim - 3 + axis
        forward = _torch.roll(x, -1, ward)
        backward = _torch.roll(x, 1, ward)
        if phase[axis] < 0:
            # 反周期：跨越该方向全局边界的那个 hop 乘 -1。
            # roll(x,-1)[i] = x[i+1]，故 roll(x,-1)[末位] = x[0]：前向 hop 只在**末位**跨边界。
            # roll(x,+1)[i] = x[i-1]，故 roll(x,+1)[首位] = x[末位]：后向 hop 只在**首位**跨边界。
            forward = _apply_boundary_sign(forward, ward, at_start=False)
            backward = _apply_boundary_sign(backward, ward, at_start=True)
        out = out - forward - backward
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    return out


def _apply_boundary_sign(field, axis: int, *, at_start: bool):
    """在 ``axis`` 的起始或末尾切片上乘 -1（用于反周期边界）。"""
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
    """把 ``applyLaplacianQcu`` 或纯 torch 参考实现包装成 ``tr_lanczos`` 可用的 matvec。

    Args:
        x: ``[3, Lx, Ly, Lz]`` 色向量场。
        backend: ``"reference"``（默认）/ ``"cuda"`` / ``"kupl"``。
        gauge: 原生后端使用的规范场，形状 ``[3, 3, 3, Lx, Ly, Lz]``；
            ``backend="reference"`` 时忽略。
        boundary_phase: 仅 ``reference`` 后端支持（见 :func:`laplacian_reference_matvec`）。
        device: 输出设备，默认跟随 ``x``。
        dtype: 输出 dtype，默认跟随 ``x``。
        grid: 原生后端的 3D 进程网格，四元组且 ``grid[3]`` 必须为 1。
            默认把 ``give_grid_size()`` 的 t 因子折入 x（2 rank →
            ``[2,1,1,1]``，4 rank → ``[2,1,2,1]``）；MPI 调用方的本地切片
            与 rank 坐标必须使用同一个网格，若采用 x 四等分请显式传
            ``grid=(4,1,1,1)``。

    Returns:
        与 ``x`` 同形状的张量。

    Raises:
        ValueError: ``backend`` 未知、``x`` 形状不对、或原生后端缺 ``gauge``。
        RuntimeError: 原生后端不可用（未构建或设备缺失）。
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

    # 原生 kernel 用**同一个** _DATA_TYPE_ 解释 gauge 与场指针，所以两者必须同
    # dtype；不匹配时若靠 reinterpret 会静默给出 O(1e158) 的错解，必须失败关闭。
    if gauge.dtype != x.dtype:
        raise ValueError(
            f"backend={backend!r} 需要 gauge 与场的 dtype 一致，"
            f"收到 gauge={gauge.dtype} / x={x.dtype}")

    if backend == "cuda":
        from pyqcu.cuda import qcu as native
    else:
        # 必须取子模块 qcu，而不是包 pyqcu.kupl 本身：
        # `from pyqcu import kupl` 拿到的是包，`kupl.applyLaplacianQcu` 会走包的
        # __getattr__ 白名单（只放行 qcu/define/multigrid/Legacy/Strict），
        # 于是抛 AttributeError 而不是转发到绑定层。
        from pyqcu.kupl import qcu as native

    if device is not None and getattr(x, "device", None) != device:
        x = x.to(device)
    out = _torch.zeros_like(x)

    # define.py 提供的是模块级模板（params/argv/set_ptrs），不是工厂函数；
    # 复制一份以免污染全局约定（AGENTS.md 的参数协议）。
    params = define.params.clone()
    params[define._LAT_X_] = lx
    params[define._LAT_Y_] = ly
    params[define._LAT_Z_] = lz
    # 独立 Laplacian kernel 内部是 T=1 的 3D 色场，必须显式覆盖这两项。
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

    # 模块级模板的 _DATA_TYPE_ 恒为 _LAT_C64_（pyqcu/cuda/define.py 的 params
    # 初始化），必须按实际场 dtype 覆盖：否则 c128 调用方的 16 字节元素会被
    # KUPL 按 8 字节 reinterpret，实测相对误差 8.3e158（不是舍入噪声）。
    params[define._DATA_TYPE_] = int(define.epytd(x.dtype).item())

    set_ptrs = define.set_ptrs.clone()

    # **两个后端都必须走 applyInitQcu -> 操作 -> applyEndQcu 的事务**
    # （AGENTS.md「调用生命周期」）。Cython 桥的 applyLaplacianQcu 只是
    # 把 5 个指针直接转给 C API（`qcu.pyx:197-205`），**不管理生命周期**。
    # 早先 CUDA 分支直接调用它，`set_ptrs` 全零 -> C++ 侧解引用空指针
    # -> SIGSEGV（实测 job 74786529：`define_set_ptrs_absmax: 0`）。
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
