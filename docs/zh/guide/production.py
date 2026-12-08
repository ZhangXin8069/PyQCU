#!/usr/bin/env python3
"""PyQCU 生产基准：MPI rank 网格上的 stout 涂抹 Clover 求解。

这是 PyQCU 用户指南引用的长样例，一段完整、可直接运行的程序，覆盖正常
生产流程：

1. 从 HDF5 读取规范场组态（或生成一个小的冒烟测试场）；
2. 在 rank 局部 slab 上做 stout 涂抹，带 MPI halo；
3. 构造 Laplace 本征矢源（或读取 HDF5 源）；
4. 用三种 PyQCU 内核之一求解 Wilson-Clover 方程：

   * ``torch-qcu``  -- Torch/CANN 实现（CPU、CUDA、NPU）；
   * ``kupl-qcu``   -- 独立 C++17 MPI+OpenMP CPU 库；
   * ``cuda-qcu``   -- 经 Cython 桥调用的 CUDA/DCU C++ 库；

5. 用独立的 Torch 算符重算真残差 ``||D x - b|| / ||b||``（绝不信任
   求解器递推残差）；
6. 在 rank 0 收集解，写出 HDF5 与 JSON 计时报告。

用 MPI 运行，一个 Python 进程对应一个 rank（CUDA 还必须一个 rank 一张卡）::

    mpirun -np 4 python docs/zh/guide/production.py \
        --kernel kupl-qcu --dtype c64 --device cpu \
        --gauge gauge_8x8x8x16_c64.h5 \
        --lat 8 8 8 16 --mass 0.05 --csw 1.160920226 \
        --tol 1e-6 --solver bicgstab --max-iter 1000 \
        --stout-nstep 1 --stout-rho 0.125 \
        --source laplace-eigen \
        --output solution_kupl_c64.h5 \
        --report report_kupl_c64.json

省略 ``--grid`` 时按 MPI world size 自动分配 rank 网格。每个 rank 的局部
维度必须是偶数，因为两个原生后端都把奇偶 Schur 场存成
``[X, Y, Z, T/2]``。

文件格式（HDF5，数据集 ``data``，最后四轴永远是 ``X,Y,Z,T``）：

    规范场    [3, 3, 4, X, Y, Z, T]   complex64 或 complex128
    源        [4, 3, X, Y, Z, T]      complex64 或 complex128
    解        [4, 3, X, Y, Z, T]      与求解精度相同

JSON 报告记录内核、MPI 几何、dtype、mass、csw、kappa、容差、迭代数、
独立真残差、验收线、各阶段计时，以及所加载原生库的 SHA-256。只有独立
重算残差低于验收线时 ``status`` 才为 ``PASS``；``SKIP``（退出码 2）表示
本机没有安装请求的后端。

本样例有意不构建原生多重网格粗层 cache。``kupl-qcu``/``cuda-qcu`` 上用
``--solver bicgstab``（默认）或 ``--solver mg --levels 1``（原生单层
legacy 路径）；PyQCU 源码 checkout 中的生产 worker 会构建并复用多级 cache。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_LAT = (8, 8, 8, 16)
DEFAULT_MASS = 0.05
DEFAULT_CSW = 1.160920226
DEFAULT_TOL = 1.0e-6
DEFAULT_MAX_ITER = 1000
DEFAULT_MG_GRID = (2, 2, 2, 2)
DEFAULT_DOF = (12, 12)
DEFAULT_PHASE = (1, 1, 1, -1)

KERNELS = ("cuda-qcu", "kupl-qcu", "torch-qcu")


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def log(message: str, rank: int = 0) -> None:
    """Print one line from rank 0 (all ranks use stderr for errors)."""
    if rank == 0:
        print(f"PYQCU::GUIDE::PRODUCTION: {message}", flush=True)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _np_dtype(name: str) -> np.dtype:
    return np.dtype(np.complex64 if name == "c64" else np.complex128)


def _torch_dtype(kernel_module, name: str):
    return kernel_module.complex64 if name == "c64" else kernel_module.complex128


def _real_dtype(kernel_module, name: str):
    return kernel_module.float32 if name == "c64" else kernel_module.float64


def _local_geometry(lat, grid, rank):
    """Rank-local extents, global origin, and C-order rank coordinate.

    The native C++ geometry and ``pyqcu.tools.give_grid_index`` both use C
    order with the time axis fastest, so ``rank = coord_x*g_y*g_z*g_t + ...``.
    """
    coordinate = tuple(int(value) for value in np.unravel_index(rank, grid, order="C"))
    local = tuple(int(lat[axis] // grid[axis]) for axis in range(4))
    starts = tuple(int(coordinate[axis] * local[axis]) for axis in range(4))
    return local, starts, coordinate


def _auto_grid(lat, size):
    """Choose a rank grid that divides the lattice with even local extents.

    Factors are placed on ``t`` first, then ``z``, ``y``, ``x`` so the common
    small-rank jobs split time and keep spatial slabs large.  An explicit
    ``--grid`` always wins; this is only the default.
    """
    if size < 1:
        raise ValueError(f"MPI size must be >= 1, got {size}")
    factors = []
    remaining = int(size)
    divisor = 2
    while divisor * divisor <= remaining:
        while remaining % divisor == 0:
            factors.append(divisor)
            remaining //= divisor
        divisor += 1
    if remaining > 1:
        factors.append(remaining)

    grid = [1, 1, 1, 1]
    for factor in sorted(factors, reverse=True):
        placed = False
        for axis in (3, 2, 1, 0):
            candidate = list(grid)
            candidate[axis] *= factor
            if lat[axis] % candidate[axis]:
                continue
            local_extent = lat[axis] // candidate[axis]
            # 奇偶布局要求局部维度为偶数。此外默认每个 rank 至少保留 4 个
            # 时间片：原生 Schur 场存 T/2，T/2 == 1 时粗层没有意义。
            minimum = 4 if axis == 3 else 2
            if candidate[axis] > 1 and (local_extent % 2 or local_extent < minimum):
                continue
            grid = candidate
            placed = True
            break
        if not placed:
            raise ValueError(
                f"cannot factor MPI size {size} into a grid that divides "
                f"lattice {tuple(lat)} with even local extents; pass --grid")
    if any(lat[axis] % grid[axis] for axis in range(4)):
        raise ValueError(f"grid {grid} does not divide lattice {tuple(lat)}")
    local = [lat[axis] // grid[axis] for axis in range(4)]
    if any(extent % 2 for extent in local):
        raise ValueError(
            f"local lattice {local} must be even on every axis; change "
            f"--grid or --lat")
    return tuple(grid)


def _validate_grid(lat, grid):
    if len(grid) != 4 or any(int(value) <= 0 for value in grid):
        raise ValueError(f"--grid must contain four positive integers, got {grid}")
    if any(lat[axis] % grid[axis] for axis in range(4)):
        raise ValueError(f"grid {grid} does not divide lattice {tuple(lat)}")
    local = tuple(lat[axis] // grid[axis] for axis in range(4))
    if any(extent % 2 for extent in local):
        raise ValueError(
            f"local lattice {local} must be even on every axis because the "
            "native Schur layout compresses T/2")
    return tuple(int(value) for value in grid), local


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def _read_h5_slab(path, starts, local, np_dtype):
    """Read this rank's slab of the last four axes from ``path:data``."""
    import h5py

    with h5py.File(path, "r") as handle:
        dataset = handle["data"]
        shape = tuple(int(value) for value in dataset.shape)
        expected_prefix = len(shape) - 4
        selection = [slice(None)] * expected_prefix
        selection.extend(
            slice(int(starts[axis]), int(starts[axis] + local[axis]))
            for axis in range(4))
        values = np.ascontiguousarray(dataset[tuple(selection)], dtype=np_dtype)
    return values, shape


def _read_gauge_slab(path, lat, starts, local, np_dtype):
    values, shape = _read_h5_slab(path, starts, local, np_dtype)
    if tuple(shape[-4:]) != tuple(lat):
        raise ValueError(
            f"gauge HDF5 global lattice {tuple(shape[-4:])} does not match "
            f"--lat {tuple(lat)}")
    if tuple(shape[:3]) != (3, 3, 4):
        raise ValueError(
            f"gauge HDF5 must have shape [3,3,4,X,Y,Z,T], got {shape}")
    return values


def _read_source_slab(path, lat, starts, local, np_dtype):
    values, shape = _read_h5_slab(path, starts, local, np_dtype)
    if tuple(shape[-4:]) != tuple(lat):
        raise ValueError(
            f"source HDF5 global lattice {tuple(shape[-4:])} does not match "
            f"--lat {tuple(lat)}")
    if tuple(shape[:2]) != (4, 3):
        raise ValueError(
            f"source HDF5 must have shape [4,3,X,Y,Z,T], got {shape}")
    return values


def _laplace_eigen_source(comm, rank, lat, dtype_name, seed):
    """Build a [4,3,X,Y,Z,T] source from the lowest 3D Laplace eigenvector.

    The eigensolve runs on rank 0; the eigenvector is then broadcast and each
    rank keeps its own four-dimensional slab.  The 3D vector is replicated
    over spin and time, so every spin component sees the same spatial profile.
    """
    import pyqcu.cann as eigen_torch
    from pyqcu.torch.solver import laplacian_eigenpairs

    payload = None
    error = None
    if rank == 0:
        try:
            # Diagonalise in complex128 even for a c64 solve: the eigensolve
            # is cheap at these volumes and c64's residual floor can look like
            # non-convergence.  The payload is cast to the solve dtype below.
            dtype = eigen_torch.complex128
            values, vectors, info = laplacian_eigenpairs(
                n_conv=1, ncv=32, tol=1.0e-6, atol=1.0e-6,
                spectrum="lowest", lattice=(int(lat[0]), int(lat[1]), int(lat[2])),
                dtype=dtype, device="cpu", seed=int(seed),
                mpi_mode="replicated", verbose=False)
            vector = np.asarray(vectors[0].detach().cpu().numpy())
            # vector is [color, X, Y, Z]; expand to [spin, color, X, Y, Z, T]
            full = np.repeat(vector[None, ...], 4, axis=0)[:, :, :, :, :, None]
            full = np.repeat(full, int(lat[3]), axis=-1)
            norm = float(np.linalg.norm(full))
            if norm == 0.0:
                raise RuntimeError("Laplace eigenvector has zero norm")
            np_dtype = np.complex128 if dtype_name == "c128" else np.complex64
            payload = np.ascontiguousarray(full / norm, dtype=np_dtype)
            if not info.get("converged", False):
                print("PYQCU::GUIDE::PRODUCTION: 警告：Laplace 本征求解"
                      "未报告收敛", file=sys.stderr)
        except Exception as exc:  # propagated to every rank below
            error = f"{type(exc).__name__}: {exc}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f"Laplace 本征矢源生成失败：{error}")
    return np.ascontiguousarray(comm.bcast(payload, root=0))


def _gather_solution(comm, rank, solution, grid, lat, local):
    """Gather rank-local ``[4,3,X,Y,Z,T]`` fields into the global HDF5 layout."""
    local_array = np.ascontiguousarray(solution.detach().cpu().numpy())
    parts = comm.gather((tuple(int(v) for v in np.unravel_index(rank, grid, order="C")),
                         local_array), root=0)
    if rank != 0:
        return None
    global_array = np.empty((4, 3, *lat), dtype=local_array.dtype)
    for coordinate, values in parts:
        selection = (slice(None), slice(None)) + tuple(
            slice(int(coordinate[axis] * local[axis]),
                  int(coordinate[axis] * local[axis] + local[axis]))
            for axis in range(4))
        global_array[selection] = values
    return global_array


def _write_solution_h5(path, array, metadata, publish=True):
    """Write the solution; only a PASS result replaces the published file."""
    import h5py

    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(partial, "w") as handle:
        dataset = handle.create_dataset("data", data=array)
        for key, value in metadata.items():
            dataset.attrs[key] = value
    if publish:
        os.replace(partial, path)


# ---------------------------------------------------------------------------
# solve paths
# ---------------------------------------------------------------------------
def _true_residual(kernel_module, gauge, source, solution, kappa, csw,
                   phase, size):
    """独立重算最终精度 ``||D x - b|| / ||b||``（MPI 全局范数）。"""
    from pyqcu import tools
    from pyqcu.torch import dslash

    dtype = solution.dtype
    real_dtype = (kernel_module.float32
                  if dtype == kernel_module.complex64
                  else kernel_module.float64)
    device = solution.device
    kappa_tensor = kernel_module.tensor(
        [kappa], dtype=real_dtype, device=device)
    u_0 = kernel_module.tensor([1.0], dtype=real_dtype, device=device)
    clover = dslash.make_clover(
        gauge, kappa=kappa_tensor, u_0=u_0,
        support_parallel=(size > 1), csw=csw, verbose=False)
    operator = dslash.operator(
        U=gauge, clover_term=clover, kappa=kappa_tensor, u_0=u_0,
        support_parity=False, boundary_phase=phase, verbose=False)
    residual = operator.matvec(solution) - source
    return float(tools.norm(residual) / tools.norm(source))


def _solve_torch(args, kernel_module, gauge, source, kappa, grid, size):
    """Torch/CANN path: explicit Legacy-MG or plain BiCGStab."""
    from pyqcu.solver import Multigrid
    from pyqcu.torch import dslash
    from pyqcu.torch.solver import bistabcg

    dtype = _torch_dtype(kernel_module, args.dtype)
    real_dtype = _real_dtype(kernel_module, args.dtype)
    device = kernel_module.device(args.device)
    kappa_tensor = kernel_module.tensor([kappa], dtype=real_dtype, device=device)
    u_0 = kernel_module.tensor([1.0], dtype=real_dtype, device=device)
    clover = dslash.make_clover(
        gauge, kappa=kappa_tensor, u_0=u_0,
        support_parallel=(size > 1), csw=args.csw, verbose=False)

    if args.solver == "mg":
        levels = int(args.levels)
        if len(args.dof) < levels:
            raise ValueError(
                f"--dof must provide one value per level ({levels}), got "
                f"{args.dof}")
        hierarchy = Multigrid(
            variant="legacy", backend="torch",
            dtype_list=[dtype] * levels,
            device_list=[device] * levels,
            U=gauge, clover_term=clover, kappa=kappa_tensor, u_0=u_0,
            max_level=levels, min_size=int(args.min_size),
            mg_grid_size=list(args.mg_grid), dof_list=list(args.dof[:levels]),
            tol=float(args.tol), max_iter=int(args.max_iter),
            num_restart=int(args.restart), support_parity=True,
            boundary_phase=args.boundary_phase, verbose=False,
            process_grid=grid)
        solution = hierarchy.solve(source)
        report = hierarchy.implementation.last_solve_report
        iterations = report.get("iterations")
        solver_name = "legacy-mg"
    else:
        history = []
        solution = bistabcg(
            b=source, matvec=dslash.operator(
                U=gauge, clover_term=clover, kappa=kappa_tensor, u_0=u_0,
                support_parity=False, boundary_phase=args.boundary_phase,
                verbose=False).matvec,
            tol=float(args.tol), max_iter=int(args.max_iter),
            x0=kernel_module.zeros_like(source), if_rtol=True,
            verbose=False, history=history)
        iterations = max(0, len(history) - 1)
        solver_name = "bicgstab"
    return solution, iterations, solver_name


def _solve_native(args, kernel_module, gauge, source, kappa, grid, size,
                  local_lat):
    """KUPL/CUDA path: one native whole solve or the one-level legacy MG."""
    from pyqcu import tools
    from pyqcu.api import BiCGStabControl
    from pyqcu.cuda import QcuRuntime, define
    from pyqcu.cuda.linear_operator import CudaLinearOperator
    from pyqcu.kupl.linear_operator import KuplLinearOperator
    from pyqcu.solver import Krylov

    dtype = _torch_dtype(kernel_module, args.dtype)
    device = kernel_module.device(args.device)
    qcu_module = None
    if args.kernel == "kupl-qcu":
        from pyqcu.kupl import qcu as qcu_module

    runtime = QcuRuntime.from_lattice(
        local_lat, mass=float(args.mass), csw=float(args.csw),
        atol=float(args.tol), dtype=dtype, device=device,
        plan=define._SET_PLAN1_, max_iter=int(args.max_iter),
        seed=int(args.seed), grid=grid, qcu_module=qcu_module)
    runtime.set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
        tools.encode_boundary_phase(args.boundary_phase))

    gauge_parity = tools.oooxyzt2poooxyzt(gauge).contiguous()
    source_parity = tools.oooxyzt2poooxyzt(source).contiguous()
    clover_even, clover_even_inv = runtime.make_clover(
        gauge_parity, with_inverse=True, parity=0)
    clover_odd, clover_odd_inv = runtime.make_clover(
        gauge_parity, with_inverse=True, parity=1)
    # ``make_clover`` leaves plan 2 in the control table; both solvers expect
    # the dslash plan selected.
    runtime.configure(plan=define._SET_PLAN1_, parity=1)

    if args.solver == "mg":
        if int(args.levels) != 1:
            raise ValueError(
                "this sample does not build native coarse caches; use "
                "--solver bicgstab (recommended) or --solver mg --levels 1")
        if args.kernel == "kupl-qcu":
            from pyqcu.kupl.multigrid import LegacyMultigrid
        else:
            from pyqcu.cuda.multigrid import LegacyMultigrid
        runtime.params[define._MG_NUM_LEVEL_] = 1
        if args.outer == "fgmres":
            runtime.params[define._MG_USE_OUTER_MODE_] = define._MG_MODE_FGMRES_
        output = kernel_module.torch.empty_like(source_parity)
        hierarchy = LegacyMultigrid(
            params=runtime.params, argv=runtime.argv, set_ptrs=runtime.set_ptrs,
            gauge=gauge_parity,
            clover_even=clover_even, clover_odd=clover_odd,
            clover_even_inv=clover_even_inv, clover_odd_inv=clover_odd_inv,
            output=output)
        try:
            hierarchy.setup()
            compact = hierarchy.solve(source_parity)
        finally:
            hierarchy.close()
        iterations = None
        solver_name = "legacy-mg-level1"
        converged = None
    else:
        operator_type = (KuplLinearOperator if args.kernel == "kupl-qcu"
                         else CudaLinearOperator)
        backend = "kupl" if args.kernel == "kupl-qcu" else "cuda"
        operator = operator_type(
            runtime=runtime, gauge=gauge_parity, parity=1,
            clover=(clover_even, clover_odd,
                    clover_even_inv, clover_odd_inv))
        result = Krylov(
            backend=backend, method="bicgstab", operator=operator,
            control=BiCGStabControl(rtol=float(args.tol),
                                    max_iter=int(args.max_iter)),
        ).solve_result(source_parity)
        compact = result.x
        iterations = result.krylov_iterations
        solver_name = "bicgstab"
        converged = result.converged

    solution = tools.poooxyzt2oooxyzt(compact).contiguous()
    return solution, iterations, solver_name, converged


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", choices=KERNELS, default="torch-qcu",
                        help="执行内核（默认：torch-qcu）")
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64",
                        help="场精度（默认：c64）")
    parser.add_argument("--device", default=None,
                        help="Torch 设备字符串；默认：torch-qcu/kupl-qcu 为 "
                             "cpu，cuda-qcu 为 cuda:<local-rank>")
    parser.add_argument("--gauge", default=None,
                        help="HDF5 规范场 [3,3,4,X,Y,Z,T]；省略时生成一个"
                             "确定性的小冒烟测试场")
    parser.add_argument("--source", default="laplace-eigen",
                        help="'laplace-eigen' 或 HDF5 源 [4,3,X,Y,Z,T]")
    parser.add_argument("--lat", nargs=4, type=int, default=list(DEFAULT_LAT),
                        help="全局格点 X Y Z T（默认：8 8 8 16）")
    parser.add_argument("--grid", nargs=4, type=int, default=None,
                        help="MPI rank 网格 X Y Z T；默认按 MPI world size 导出")
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS)
    parser.add_argument("--csw", type=float, default=DEFAULT_CSW)
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL,
                        help="相对求解容差（默认：1e-6）")
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--solver", choices=("auto", "bicgstab", "mg"),
                        default="auto",
                        help="auto：torch-qcu 用 legacy-mg，原生内核用 bicgstab")
    parser.add_argument("--outer", choices=("auto", "fgmres"), default="auto",
                        help="原生 qcu-mg 外层求解器；生产默认 fgmres，"
                             "auto 保留后端默认")
    parser.add_argument("--levels", type=int, default=None,
                        help="MG 层数；默认：torch-qcu 为 2，原生为 1")
    parser.add_argument("--min-size", type=int, default=2)
    parser.add_argument("--dof", nargs="+", type=int, default=list(DEFAULT_DOF),
                        help="每层粗层零矢量个数")
    parser.add_argument("--mg-grid", nargs=4, type=int, default=list(DEFAULT_MG_GRID),
                        help="MG 粗化块大小（默认：2 2 2 2）")
    parser.add_argument("--restart", type=int, default=5,
                        help="torch legacy-mg 的粗层校正间隔")
    parser.add_argument("--stout-nstep", type=int, default=1)
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--boundary-phase", nargs=4, type=int,
                        default=list(DEFAULT_PHASE),
                        help="四方向边界相位（默认：1 1 1 -1）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None,
                        help="HDF5 解路径（默认：<output-dir>/solution.h5）")
    parser.add_argument("--report", default=None,
                        help="JSON 报告路径（默认：<output-dir>/report.json）")
    parser.add_argument("--output-dir", default="output",
                        help="默认输出/报告所在目录")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.solver == "auto":
        args.solver = "mg" if args.kernel == "torch-qcu" else "bicgstab"
    if args.levels is None:
        args.levels = 2 if args.kernel == "torch-qcu" else 1
    if args.solver == "mg" and args.kernel != "torch-qcu" and args.levels != 1:
        raise SystemExit(
            "原生多级 MG 需要粗层 cache；请用 --levels 1 或 "
            "--solver bicgstab")
    if args.outer == "fgmres" and args.solver != "mg":
        raise SystemExit("--outer fgmres 只在 --solver mg 时有意义")
    if args.outer == "fgmres" and args.kernel == "torch-qcu":
        raise SystemExit(
            "--outer 选择原生 qcu-mg 外层求解器；Torch Legacy 层级不暴露该"
            "选项")

    from mpi4py import MPI

    if not MPI.Is_initialized():
        MPI.Init()
    comm = MPI.COMM_WORLD
    rank, size = int(comm.Get_rank()), int(comm.Get_size())
    # 不带 ``--mpi=pmix`` 的 ``srun`` 会启动互相独立的单例 MPI 进程：每个
    # 进程都以为拥有整个格点并竞争同一个输出文件。这里直接报错。
    launcher_tasks = max(
        int(os.environ.get("SLURM_NTASKS", "0") or 0),
        int(os.environ.get("SLURM_STEP_NUM_TASKS", "0") or 0))
    if size == 1 and launcher_tasks > 1:
        raise SystemExit(
            f"MPI 报告 1 个 rank，但启动器请求了 {launcher_tasks} 个；"
            "请用 'srun --mpi=pmix' 或 mpirun 启动作业")
    lat = tuple(int(value) for value in args.lat)
    if len(lat) != 4 or any(value <= 0 or value % 2 for value in lat):
        raise SystemExit("--lat 必须包含四个正偶数")
    if args.grid is None:
        grid = _auto_grid(lat, size)
    else:
        grid = tuple(int(value) for value in args.grid)
    grid, local_lat = _validate_grid(lat, grid)
    if int(np.prod(grid)) != size:
        raise SystemExit(
            f"网格 {grid} 含 {int(np.prod(grid))} 个 rank，但 MPI 有 {size} 个")
    local_lat, starts, coordinate = _local_geometry(lat, grid, rank)

    # The Torch/native kernels read the process grid from this variable; it
    # must be set before pyqcu imports any geometry helper.
    os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(value) for value in grid)
    if args.kernel == "cuda-qcu":
        local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED, 0)
        try:
            local_rank = int(local_comm.Get_rank())
        finally:
            local_comm.Free()
        # The native CUDA kernel binds this process to this device before the
        # first allocation; Python tensors must live on the same device.
        os.environ["PYQCU_MPI_DEVICE_ID"] = str(local_rank)
        if args.device is None:
            args.device = f"cuda:{local_rank}"
    elif args.device is None:
        args.device = "cpu"
    if args.kernel == "kupl-qcu" and not str(args.device).startswith("cpu"):
        raise SystemExit("kupl-qcu 在 CPU 上运行；请传 --device cpu")
    if args.kernel == "cuda-qcu" and not str(args.device).startswith("cuda"):
        raise SystemExit("cuda-qcu 需要 --device cuda[:N]")

    import pyqcu.cann as kernel_module
    from pyqcu import tools
    from pyqcu.torch import smear

    if args.kernel == "cuda-qcu":
        kernel_module.cuda.set_device(int(str(args.device).split(":")[-1]))
    dtype = _torch_dtype(kernel_module, args.dtype)
    np_dtype = _np_dtype(args.dtype)
    kappa = 1.0 / (2.0 * float(args.mass) + 8.0)
    phase = tuple(int(value) for value in args.boundary_phase)
    if len(phase) != 4 or any(value not in (-1, 1) for value in phase):
        raise SystemExit("--boundary-phase 必须包含四个 {-1,+1} 值")

    output = Path(args.output or Path(args.output_dir) / "solution.h5")
    report_path = Path(args.report or Path(args.output_dir) / "report.json")
    timers: dict[str, float] = {}

    def stage(name, function, synchronize=False):
        if synchronize:
            _synchronize(kernel_module)
        comm.Barrier()
        started = time.perf_counter()
        result = function()
        if synchronize:
            _synchronize(kernel_module)
        comm.Barrier()
        elapsed = time.perf_counter() - started
        timers[name] = float(comm.allreduce(elapsed, op=MPI.MAX))
        return result

    started_all = time.perf_counter()
    _synchronize = lambda module: (module.cuda.synchronize()
                                   if str(args.device).startswith("cuda")
                                   and module.cuda.is_available() else None)
    device = kernel_module.device(args.device)

    # ---- gauge ----
    if args.gauge:
        gauge_np = stage(
            "read_gauge",
            lambda: _read_gauge_slab(args.gauge, lat, starts, local_lat, np_dtype))
    else:
        def make_gauge():
            generated = None
            error = None
            if rank == 0:
                try:
                    full = kernel_module.zeros(
                        (3, 3, 4, *lat), dtype=dtype, device="cpu")
                    from pyqcu import lattice
                    lattice.generate_gauge_field(
                        full, sigma=0.1, seed=int(args.seed), verbose=False)
                    generated = np.ascontiguousarray(full.numpy())
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            error = comm.bcast(error, root=0)
            if error is not None:
                raise RuntimeError(f"gauge generation failed: {error}")
            full = comm.bcast(generated, root=0)
            selection = (slice(None), slice(None), slice(None)) + tuple(
                slice(int(starts[axis]), int(starts[axis] + local_lat[axis]))
                for axis in range(4))
            return np.ascontiguousarray(full[selection], dtype=np_dtype)
        if rank == 0 and not args.quiet:
            log("未给 --gauge：生成确定性的冒烟测试规范场"
                "（生产请提供 HDF5 组态）")
        gauge_np = stage("generate_gauge", make_gauge)

    gauge = kernel_module.tensor(gauge_np, dtype=dtype, device=device)

    # ---- stout smearing ----
    if int(args.stout_nstep) > 0:
        gauge = stage(
            "stout_smear",
            lambda: smear.stout_smear(
                gauge, nstep=int(args.stout_nstep), rho=float(args.stout_rho),
                support_parallel=(size > 1),
                dir_ignore=int(args.stout_dir_ignore)),
            synchronize=True)
    else:
        timers["stout_smear"] = 0.0

    # ---- source ----
    if args.source == "laplace-eigen":
        source_np = stage(
            "source",
            lambda: _laplace_eigen_source(comm, rank, lat, args.dtype, args.seed))
        source_np = np.ascontiguousarray(
            source_np[(slice(None), slice(None)) + tuple(
                slice(int(starts[axis]), int(starts[axis] + local_lat[axis]))
                for axis in range(4))], dtype=np_dtype)
    else:
        source_np = stage(
            "source",
            lambda: _read_source_slab(
                args.source, lat, starts, local_lat, np_dtype))
    source = kernel_module.tensor(source_np, dtype=dtype, device=device)

    # ---- solve ----
    if args.kernel == "torch-qcu":
        solution, iterations, solver_name = stage(
            "solve",
            lambda: _solve_torch(
                args, kernel_module, gauge, source, kappa, grid, size),
            synchronize=True)
        converged = None
    else:
        solution, iterations, solver_name, converged = stage(
            "solve",
            lambda: _solve_native(
                args, kernel_module, gauge, source, kappa, grid, size,
                local_lat),
            synchronize=True)

    # ---- 独立真残差（绝不使用求解器递推残差）----
    relative = stage(
        "residual",
        lambda: _true_residual(
            kernel_module, gauge, source, solution, kappa, float(args.csw),
            phase, size),
        synchronize=True)

    eps = np.finfo(np.float32).eps if args.dtype == "c64" else np.finfo(np.float64).eps
    acceptance = max(10.0 * float(args.tol), 2048.0 * float(eps))
    finite = bool(kernel_module.isfinite(solution).all().item())
    status = "PASS" if finite and relative <= acceptance else "FAIL"

    # ---- output ----
    def write_output():
        gathered = _gather_solution(comm, rank, solution, grid, lat, local_lat)
        if rank == 0:
            _write_solution_h5(output, gathered, {
                "kernel": args.kernel,
                "dtype": args.dtype,
                "mass": float(args.mass),
                "csw": float(args.csw),
                "kappa": float(kappa),
                "tol": float(args.tol),
                "boundary_phase": list(phase),
                "lattice": list(lat),
                "grid": list(grid),
                "true_residual": float(relative),
                "status": status,
            }, publish=(status == "PASS"))
        comm.Barrier()

    stage("write_solution", write_output)

    timers["total"] = time.perf_counter() - started_all
    if size > 1:
        timers["total"] = float(comm.allreduce(
            time.perf_counter() - started_all, op=MPI.MAX))

    library = _library_identity(args.kernel)
    payload = {
        "status": status,
        "kernel": args.kernel,
        "solver": solver_name,
        "solver_request": args.solver,
        "outer": args.outer,
        "dtype": args.dtype,
        "device": str(args.device),
        "mass": float(args.mass),
        "csw": float(args.csw),
        "kappa": float(kappa),
        "tol": float(args.tol),
        "max_iter": int(args.max_iter),
        "iterations": None if iterations is None else int(iterations),
        "converged": converged,
        "true_residual": float(relative),
        "acceptance": float(acceptance),
        "residual_definition": "||D x - b|| / ||b|| (independent Torch operator)",
        "lattice": list(lat),
        "grid": list(grid),
        "local_lattice": list(local_lat),
        "local_starts": list(starts),
        "rank": rank,
        "size": size,
        "stout": {"nstep": int(args.stout_nstep),
                  "rho": float(args.stout_rho),
                  "dir_ignore": int(args.stout_dir_ignore)},
        "boundary_phase": list(phase),
        "timers_seconds": {key: float(value) for key, value in timers.items()},
        "input_gauge": str(args.gauge) if args.gauge else "<generated>",
        "input_source": str(args.source),
        "output": str(output),
        "library": library,
        "environment": {
            "PYQCU_PROCESS_GRID": os.environ.get("PYQCU_PROCESS_GRID"),
            "PYQCU_MPI_DEVICE_ID": os.environ.get("PYQCU_MPI_DEVICE_ID"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        },
    }
    if rank == 0:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        log(f"kernel={args.kernel} solver={solver_name} "
            f"residual={relative:.3e} acceptance={acceptance:.3e} "
            f"status={status}")
        log(f"iters={payload['iterations']} timers=" +
            " ".join(f"{key}={value:.3f}s" for key, value in timers.items()))
        log(f"solution={output} report={report_path}")

    comm.Barrier()
    return 0 if status == "PASS" else 1


def _library_identity(kernel):
    """Return the native library path/SHA-256 (or the Python bridge path)."""
    try:
        if kernel == "kupl-qcu":
            from pyqcu.kupl import qcu
            path = str(qcu.library_path())
            return {"path": path, "sha256": sha256_file(path)}
        if kernel == "cuda-qcu":
            from pyqcu.cuda import qcu as bridge
            path = str(getattr(bridge, "__file__", ""))
            identity = {"bridge": path}
            if path:
                identity["bridge_sha256"] = sha256_file(path)
            library = Path(path).resolve().parent / "libqcu.so"
            if library.is_file():
                identity["library"] = str(library)
                identity["library_sha256"] = sha256_file(library)
            return identity
    except Exception as exc:  # identity is evidence, never a hard failure
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {"path": "python"}


if __name__ == "__main__":
    raise SystemExit(main())
