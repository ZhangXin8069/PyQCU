# [PASS-v20261220]
"""Four-stage multi-RHS production solver facade (``pyqcu.mrhs``).

The public class :class:`mrhs` manages a shared-setup solve over a mutable
group of right-hand sides:

1. :meth:`mrhs.give` stores the production inputs and parameters.  The
   expected, hard-checked input form is

   * ``local_fermion_out_list_in_SCxyzt`` — list of preallocated rank-local
     output tensors, each ``[spin=4, color=3, x, y, z, t]``;
   * ``local_fermion_in_list_in_SCxyzt`` — list of rank-local source tensors
     with the same shapes/dtype/device;
   * ``local_gauge_in_CCDxyzt`` — rank-local canonical gauge
     ``[color=3, color=3, dir=4, x, y, z, t]``;
   * ``whole_lat_size`` and ``grid_size`` — global ``[X,Y,Z,T]`` and 4D
     process grid; every local tensor must match ``whole // grid``;
   * ``qcu_verbose``, ``mrhs_verbose`` and ``mrhs_batch`` — verbosity and the
     source-group size (must be a positive integer <= the current input list
     length).  ``mrhs_batch`` defaults to 4; groups are formed from the start
     in chunks of at most ``mrhs_batch`` sources, and a non-divisible final
     group is allowed as a shorter tail (for example, 12 sources with
     ``mrhs_batch=8`` runs groups of 8 and 4).  ``mrhs_batch=1`` runs one
     independent runtime transaction per source
     (``mode="single_source_fallback"``), while ``mrhs_batch>1`` opens one
     persistent ``QcuSession`` per group (``mode="mrhs_shared_setup"``,
     ``batch_grouping="shared_qcu_session_per_group"``).  On CUDA that group
     also initializes one persistent native ``LatticeCloverMultigrid`` object
     (``applyCloverMultigridPreconditionerInitQcu``).  For the supported
     c128 two-level mixed hierarchy (``PYQCU_MG_COARSE_C64=1``) the group is
     solved by the fused multi-RHS entry
     ``applyCloverMultigridMultiRhsQcu``: Wilson/Clover Schur applications,
     fine64 MR smoothing, FGMRES (fused multi-RHS Arnoldi/vector/dot kernels),
     batched Wilson halo send/recv kernels, and the batched coarse BiCGStab
     (batched dots/vector updates, wide-stencil dslash and one coarse halo
     exchange per direction for the whole tile) run across all RHS columns of
     a native tile in fused kernel launches; compact block-diagonal Clover
     matrices are packed once per native call when applicable, and the report
     records this scope explicitly (``native_multi_rhs_kernel=True``,
     ``batch_kernel_granularity="fused_multi_rhs_kernel"``,
     ``native_multi_rhs_scope``, ``native_rhs_tile``; default tile 4,
     ``PYQCU_MRHS_TILE``).  Unsupported configurations fall back to the
     persistent per-source group path through
     ``applyCloverMultigridGroupSolveQcu`` (reusing hierarchy, fine64 mirror
     and coarse workspace; released by the End entry) with
     ``native_multi_rhs_kernel=False``.  KUPL two-level FGMRES/MR
     configurations (single- or multi-rank, same precision or c128/c64 mixed
     coarse, with optional fine64 mirror) run the native fused entries
     ``applyCloverMultigridPreconditionerInitQcu`` /
     ``applyCloverMultigridMultiRhsQcu`` /
     ``applyCloverMultigridPreconditionerEndQcu``
     (``native_multi_rhs_kernel=True``); unsupported KUPL configurations
     (fine64 without mixed coarse, experimental flags, non-FGMRES/MR outer
     modes) keep the persistent per-source ``applyCloverMultigridQcu`` path.
     Standalone c128 Clover BiCGStab (``solver="bicgstab"``, ``levels=1``)
     with ``mrhs_batch>1`` routes through the fused entry
     ``applyCloverBistabCgMultiRhsQcu`` on CUDA and KUPL (multi-rank
     supported; compact block-diagonal Clover, halo-overlapped/batched hopping,
     send/recv, batch vectors/dots and per-RHS full-operator residual); its
     row scope begins with ``standalone_clover_bicgstab_evenpc_fused_`` on
     CUDA or ``kupl_standalone_clover_bicgstab_fused_`` on KUPL.
     Mixed-precision c128 multi-RHS (c64 mirror, c64 Krylov, c128
     reliable-update true-residual batch) is supported by the fused native
     path; odd-only and otherwise unsupported configurations keep the
     persistent per-source standalone path.

2. :meth:`mrhs.init` (no arguments) initializes the solver once.  Torch uses
   the public Legacy-MG hierarchy (full field, or compact parity with
   ``support_parity=True``; ``coarse_assets``/``coarse_cache`` consume the
   shared 33-tensor ``lonv/hnn/hdg/sit`` cache; ``outer`` accepts
   ``bicgstab``, ``ca-gcr`` and ``fgmres``; ``mixed_precision=True`` selects
   standalone complex128/complex64 ``mixed_bistabcg`` at ``levels=1``).
   Torch ``mrhs_batch>1`` runs the batched Torch path implemented in
   ``pyqcu/torch/solver/_legacy_batch.py`` (and ``mixed_bistabcg_batch`` for
   mixed precision): batched operator/parity applications, restrict/prolong,
   33-stencil, MR smoothing and per-RHS Krylov recurrences with
   ``fused_multi_rhs_kernel=True``, ``native_multi_rhs_kernel=False`` and
   ``batch_kernel_granularity="batched_torch_operator_krylov"``.
   ``solver="bicgstab"`` selects the standalone naive Clover BiCGStab
   (``levels=1``); ``solver="multigrid"`` selects the real Legacy-MG
   hierarchy (``levels>=2``).  Native ``kupl``/``cuda`` BiCGStab wraps the
   shared-setup native Clover BiCGStab through ``QcuRuntime`` and ``Krylov``
   (and enables native mixed precision via ``mixed_precision=True``); native
   multigrid builds a real hierarchy with the shipped native asset builders
   and solves with ``applyCloverMultigridQcu`` (CUDA supports 2-4 levels and
   multi-rank; KUPL supports 2 levels multi-rank and deeper mixed levels are
   currently rejected explicitly by the native KUPL C++ hierarchy).
3. :meth:`mrhs.run` (no arguments) solves the **current** contents of
   ``local_fermion_in_list_in_SCxyzt`` into the **current** contents of
   ``local_fermion_out_list_in_SCxyzt``.  The attributes may be replaced
   between ``init()`` and ``end()``; ``run()`` always reads them afresh.  The
   class never copies the caller's input tensors into private storage — only
   references are retained, and solutions are written in place into the
   caller-provided output tensors.
4. :meth:`mrhs.end` (no arguments) destroys the underlying solver and releases
   intermediate hierarchy/device resources; it never clears or frees the data
   objects passed to :meth:`give` or stored in the list attributes.

The class is deliberately strict about the tensor layout and device checks so
a wrong layout is rejected at :meth:`give` instead of corrupting a later
solve.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

__all__ = ["MRHS", "dirac_mrhs", "mrhs"]


def _torch_module():
    import pyqcu.cann as _cann
    return _cann.torch


def _is_tensor(value: Any) -> bool:
    return (hasattr(value, "detach") and hasattr(value, "is_contiguous")
            and hasattr(value, "device") and hasattr(value, "dtype"))


def _require_tensor(value: Any, name: str) -> Any:
    if not _is_tensor(value):
        raise TypeError(
            f"{name} must be a torch.Tensor (complex64/complex128), got "
            f"{type(value)!r}")
    dtype = str(value.dtype)
    if dtype not in ("torch.complex64", "torch.complex128"):
        raise TypeError(f"{name} must be complex64 or complex128, got {value.dtype}")
    if not bool(value.is_contiguous()):
        raise ValueError(f"{name} must be contiguous")
    return value


def _tuple4(values: Sequence[int], name: str) -> tuple[int, int, int, int]:
    try:
        result = tuple(int(value) for value in values)
    except TypeError as exc:
        raise TypeError(f"{name} must be four positive integers") from exc
    if len(result) != 4:
        raise ValueError(f"{name} must contain four extents, got {result}")
    if any(value <= 0 for value in result):
        raise ValueError(f"{name} extents must be positive, got {result}")
    return result  # type: ignore[return-value]


def _mpi_state() -> tuple[int, int]:
    try:
        from mpi4py import MPI
    except Exception:
        return 0, 1
    if MPI.Is_initialized():
        comm = MPI.COMM_WORLD
        return int(comm.Get_rank()), int(comm.Get_size())
    return 0, 1


class _TorchMixedMrhsAdapter:
    """One-setup c128/c64 standalone mixed BiCGStab adapter for ``mrhs``."""

    def __init__(self, *, gauge: Any, mass: float, csw: float, kappa: float,
                 u_0: float, phase: tuple[int, int, int, int],
                 support_parallel: bool, atol: float, max_iter: int,
                 torch: Any, dslash_module: Any, mixed_solver: Any) -> None:
        self.gauge = gauge
        self.mass = float(mass)
        self.csw = float(csw)
        self.kappa = float(kappa)
        self.u_0 = u_0
        self.phase = tuple(int(v) for v in phase)
        self.support_parallel = bool(support_parallel)
        self.atol = float(atol)
        self.max_iter = int(max_iter)
        self.torch = torch
        self.dslash = dslash_module
        self.mixed_solver = mixed_solver
        self._operators: dict[Any, Any] = {}
        self.last_solve_report: dict[str, Any] = {}

    def _build_operator(self, dtype: Any) -> Any:
        cached = self._operators.get(dtype)
        if cached is not None:
            return cached
        gauge = self.gauge.to(dtype)
        clover = self.dslash.make_clover(
            gauge, kappa=self.kappa, u_0=self.u_0, csw=self.csw,
            support_parallel=self.support_parallel)
        operator = self.dslash.operator(
            U=gauge, clover_term=clover, kappa=self.kappa, u_0=self.u_0,
            boundary_phase=self.phase, verbose=False)
        self._operators[dtype] = operator
        return operator

    def solve(self, source: Any) -> Any:
        solution, report = self.mixed_solver(
            source, self._build_operator,
            low_dtype=self.torch.complex64,
            high_dtype=self.torch.complex128,
            tol=self.atol, max_iter=self.max_iter, chunk=70)
        self.last_solve_report = {
            **report,
            "backend": "torch",
            "variant": "mixed_standalone",
            "stop_reason": ("converged" if report.get("converged")
                            else "iteration_limit"),
        }
        return solution

    def fused_batch_available(self) -> bool:
        """Return True when the batched Torch mixed-precision path is usable."""
        if os.environ.get("PYQCU_MRHS_FUSED", "1").lower() in (
                "0", "false", "off", "no"):
            return False
        return True

    def solve_batch(self, sources: list[Any], outputs: list[Any], *,
                    source_indices: list[int], batch_index: int,
                    tolerance: float) -> list[dict[str, Any]]:
        """Solve a group through the batched mixed-precision Torch solver."""
        if not self.fused_batch_available():
            raise RuntimeError("torch batched mixed path is not available")
        count = len(sources)
        if len(outputs) != count or len(source_indices) != count:
            raise RuntimeError("solve_batch input/output/index mismatch")
        if count == 0:
            return []
        from pyqcu.torch.solver._mixed_bistabcg import mixed_bistabcg_batch
        local_shape = tuple(int(v) for v in sources[0].shape[2:])
        for src in sources:
            if tuple(int(v) for v in src.shape) != (4, 3, *local_shape):
                raise RuntimeError("torch mixed batch source shape mismatch")
        b_batch = self.torch.stack(
            [src.reshape([4, 3, *local_shape]) for src in sources], dim=0)
        started = perf_counter()
        x_batch, report = mixed_bistabcg_batch(
            b_batch, self._build_operator,
            low_dtype=self.torch.complex64,
            high_dtype=self.torch.complex128,
            tol=self.atol, max_iter=self.max_iter, chunk=70)
        elapsed = perf_counter() - started
        per_source = elapsed / float(count)
        rel_list = report["relative_true_residuals"]
        iter_list = report["iterations"]
        stop_list = report["stop_reasons"]
        rows: list[dict[str, Any]] = []
        for offset in range(count):
            output = outputs[offset]
            if tuple(int(v) for v in output.shape) != tuple(
                    int(v) for v in sources[offset].shape):
                raise RuntimeError("solve_batch output shape mismatch")
            output.copy_(x_batch[offset].reshape(output.shape))
            relative = float(rel_list[offset])
            row: dict[str, Any] = {
                "source_index": int(source_indices[offset]),
                "batch_index": int(batch_index),
                "seconds": float(per_source),
                "batch_seconds": float(elapsed),
                "iterations": int(iter_list[offset]),
                "vcycles": None,
                "relative_residual": relative,
                "full_relative_residual": relative,
                "independent_relative_residual": relative,
                "native_full_relative_residual": None,
                "native_relative_residual": None,
                "residual_source": "torch_batched_high_precision_true_residual",
                "preconditioner_gate_events": 0,
                "stop_reason": str(stop_list[offset]),
                "native_residual": None,
                "converged": bool(relative <= float(tolerance)),
                "fused_multi_rhs_kernel": True,
                "native_multi_rhs_kernel": False,
                "batch_kernel_granularity": "batched_torch_operator_krylov",
                "fused_rhs_width": int(count),
                "fused_rhs_total": int(count),
                "fused_multi_rhs_scope": (
                    "torch_batched_mixed_standalone_low_c64_high_c128_"
                    "bicgstab_matvec_vector_ops;reliable_update_batched"),
                "native_group_solver": "torch_mixed_bistabcg_batched",
            }
            rows.append(row)
        self.last_solve_report = {
            **report,
            "backend": "torch",
            "variant": "mixed_standalone_batched",
            "fused_multi_rhs_kernel": True,
            "native_multi_rhs_kernel": False,
            "batch_kernel_granularity": "batched_torch_operator_krylov",
            "fused_multi_rhs_scope": (
                "torch_batched_mixed_standalone_low_c64_high_c128_"
                "bicgstab_matvec_vector_ops;reliable_update_batched"),
            "source_reports": rows,
        }
        return rows

    def close(self) -> None:
        self._operators.clear()


def _independent_residual(runtime: Any, qcu_module: Any, define: Any,
                          gauge_compact: Any, clover: Any,
                          solution_compact: Any, rhs_compact: Any, *,
                          torch: Any, session: Any = None, comm: Any = None,
                          ax_scratch: Any = None) -> tuple[float, float]:
    """Compute ``||b - A x|| / ||b||`` with the native full Clover operator.

    The operator ``applyCloverDiracQcu`` is the same full-site Clover-Dirac
    action used by the native MG/standalone solvers; evaluating it here after
    the timed solve gives an independent true residual without trusting the
    solver's recursive estimate.
    """
    import math
    ce, co, cei, coi = clover
    ax = (torch.empty_like(solution_compact) if ax_scratch is None
          else ax_scratch)
    if session is not None:
        session("applyCloverDiracQcu", ax, solution_compact, gauge_compact,
                ce, co, cei, coi)
    else:
        runtime.params[define._SET_PLAN_] = define._SET_PLAN1_
        runtime.params[define._PARITY_] = 0
        runtime.call("applyCloverDiracQcu", ax, solution_compact,
                     gauge_compact, ce, co, cei, coi)

    def _sumsq(tensor: Any) -> float:
        flat = tensor.reshape(-1)
        total = 0.0
        step = 1 << 20
        for start in range(0, int(flat.numel()), step):
            chunk = flat[start:start + step].to(torch.complex128)
            total += float(torch.sum(
                chunk.real * chunk.real + chunk.imag * chunk.imag).item())
        return total

    diff = rhs_compact - ax
    residual2 = _sumsq(diff)
    rhs2 = _sumsq(rhs_compact)
    if comm is not None:
        from mpi4py import MPI as _MPI
        residual2 = float(comm.allreduce(residual2, op=_MPI.SUM))
        rhs2 = float(comm.allreduce(rhs2, op=_MPI.SUM))
    absolute = math.sqrt(max(residual2, 0.0))
    denominator = math.sqrt(max(rhs2, 0.0))
    if denominator > 0.0:
        relative = absolute / denominator
    else:
        relative = 0.0 if absolute == 0.0 else float("inf")
    return relative, absolute


class _NativeMrhsAdapter:
    """One-setup native whole-solve adapter used by :class:`mrhs`."""

    def __init__(self, *, backend: str, operator: Any, runtime: Any,
                 atol: float, max_iter: int,
                 local_shape: tuple[int, int, int, int], dtype: Any,
                 device: Any, tools: Any, Krylov: Any,
                 BiCGStabControl: Any, torch: Any,
                 define: Any = None) -> None:
        self.backend = backend
        self.operator = operator
        self.runtime = runtime
        self.define = define
        self.atol = float(atol)
        self.max_iter = int(max_iter)
        self.local_shape = tuple(int(v) for v in local_shape)
        self.dtype = dtype
        self.device = device
        self.tools = tools
        self.Krylov = Krylov
        self.BiCGStabControl = BiCGStabControl
        self.torch = torch
        self.last_solve_report: dict[str, Any] = {}
        compact_shape = (2, 4, 3, *self.local_shape[:3],
                         self.local_shape[3] // 2)
        self._compact_rhs = torch.empty(
            compact_shape, dtype=dtype, device=device)
        self._compact_out = torch.empty(
            compact_shape, dtype=dtype, device=device)
        self._full_out = torch.empty(
            (4, 3, *self.local_shape), dtype=dtype, device=device)
        self._compact_solution: Any = None
        self._verify_ax: Any = None
        self._has_solution = False
        self._closed = False
        self._batch_session: Any = None
        self._group_mode = False
        self._group_started = False
        self._comm: Any = None
        try:
            from mpi4py import MPI as _MPI
            _comm = _MPI.COMM_WORLD
            if int(_comm.Get_size()) > 1:
                self._comm = _comm
        except Exception:
            self._comm = None

    def begin_batch(self, *, grouped: bool) -> None:
        """Open one persistent native transaction for a standalone source group."""
        if not grouped or self._closed:
            return
        params = self.runtime.params
        self.runtime.argv[self.define._ATOL_] = self.atol
        params[self.define._MAX_ITER_] = self.max_iter
        params[self.define._SET_PLAN_] = self.define._SET_PLAN1_
        params[self.define._PARITY_] = 0
        params[self.define._MG_USE_INIT_GUESS_] = 0
        session = self.runtime.session()
        session.__enter__()
        self._batch_session = session
        self._group_mode = True
        self._group_started = False

    def end_batch(self) -> None:
        session = self._batch_session
        self._batch_session = None
        self._group_mode = False
        self._group_started = False
        if session is not None:
            session.__exit__(None, None, None)

    def fused_batch_available(self) -> bool:
        """Return True for the native fused standalone BiCGStab path."""
        if self._closed:
            return False
        if os.environ.get("PYQCU_MRHS_FUSED", "1").lower() in (
                "0", "false", "off", "no"):
            return False
        operator = self.operator
        if operator is None or getattr(operator, "_clover_assets", None) is None:
            return False
        if self.backend == "kupl":
            if os.environ.get("KUPL_CLOVER_MIXED", "0").lower() not in (
                    "", "0", "false", "off", "no"):
                return False
            return str(self.dtype) in ("torch.complex64", "torch.complex128")
        if self.backend != "cuda":
            return False
        if str(self.dtype) != "torch.complex128":
            return False
        if os.environ.get("PYQCU_BISTABCG_ODD_ONLY") is not None:
            return False
        # Mixed-precision fused multi-RHS is implemented by the native
        # c64-mirror/c128-reliable-update path in mrhs_multigrid.cu.
        if os.environ.get("PYQCU_CLOVER_BISTABCG_SYMMETRIC") == "0":
            return False
        return True

    def solve_batch(self, sources: list[Any], outputs: list[Any], *,
                    source_indices: list[int], batch_index: int,
                    tolerance: float) -> list[dict[str, Any]]:
        """Solve a group through ``applyCloverBistabCgMultiRhsQcu``."""
        if not self.fused_batch_available():
            raise RuntimeError("fused standalone BiCGStab path is not available")
        session = self._batch_session
        if session is None:
            raise RuntimeError("standalone solve_batch requires begin_batch")
        count = len(sources)
        if len(outputs) != count or len(source_indices) != count:
            raise RuntimeError("solve_batch input/output/index length mismatch")
        try:
            tile = int(os.environ.get("PYQCU_MRHS_TILE", "12"))
        except ValueError:
            tile = 12
        tile = max(1, min(tile, count))
        # Bound the native [9 vectors]*B + [4 parity blocks]*B allocation by
        # currently free device memory; leave 1.4 GiB for runtime/control.
        try:
            free_bytes, _total = self.torch.cuda.mem_get_info(self.device)
            n_vec = int(self._compact_rhs[0].numel())
            per_rhs = 13 * int(n_vec) * 16
            avail = max(0, int(free_bytes) - int(1.4 * (1 << 30)))
            tile = max(1, min(tile, avail // max(1, per_rhs)))
        except Exception:
            pass
        compact_inner = tuple(int(v) for v in self._compact_rhs.shape[1:])
        operator = self.operator
        gauge = operator.gauge
        ce, co, cei, coi = operator._clover_assets
        runtime = session.runtime
        require_ready = getattr(session, "_require_ready", None)
        qcu_module = runtime._qcu()
        rows: list[dict[str, Any]] = []
        for chunk_start in range(0, count, tile):
            chunk_count = min(tile, count - chunk_start)
            chunk_sources = sources[chunk_start:chunk_start + chunk_count]
            started = perf_counter()
            in_stack = self.torch.empty(
                (2, chunk_count, *compact_inner),
                dtype=self.dtype, device=self.device)
            for offset, src in enumerate(chunk_sources):
                self.tools.oooxyzt2poooxyzt(src, out=self._compact_rhs)
                in_stack[0, offset].copy_(self._compact_rhs[0])
                in_stack[1, offset].copy_(self._compact_rhs[1])
            out_stack = self.torch.empty_like(in_stack)
            iterations_cpu = self.torch.empty(
                (chunk_count,), dtype=self.torch.int32, device="cpu")
            relative_cpu = self.torch.empty(
                (chunk_count,), dtype=self.torch.float64, device="cpu")
            if require_ready is not None:
                require_ready()
            if session.poisoned:
                raise RuntimeError(
                    f"QCU session is poisoned: {session._poison_reason}")
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            status = qcu_module.applyCloverBistabCgMultiRhsQcu(
                out_stack, in_stack, iterations_cpu, relative_cpu,
                gauge, ce, co, cei, coi, runtime.set_ptrs, runtime.params,
                int(chunk_count), int(chunk_count))
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            if status is not None and int(status) != 0:
                raise RuntimeError(
                    "applyCloverBistabCgMultiRhsQcu failed with status "
                    f"{int(status)}")
            self._group_started = True
            elapsed = perf_counter() - started
            per_source_seconds = elapsed / float(chunk_count)
            for offset in range(chunk_count):
                out_index = chunk_start + offset
                self._compact_out[0].copy_(out_stack[0, offset])
                self._compact_out[1].copy_(out_stack[1, offset])
                self.tools.poooxyzt2oooxyzt(
                    self._compact_out, out=outputs[out_index])
                iterations = int(iterations_cpu[offset].item())
                relative = float(relative_cpu[offset].item())
                row: dict[str, Any] = {
                    "source_index": int(source_indices[out_index]),
                    "batch_index": int(batch_index),
                    "seconds": float(per_source_seconds),
                    "batch_seconds": float(elapsed),
                    "iterations": iterations,
                    "vcycles": None,
                    "relative_residual": relative,
                    "independent_relative_residual": None,
                    "native_full_relative_residual": relative,
                    "native_relative_residual": relative,
                    "residual_source": "native_batch_full_residual_gate",
                    "preconditioner_gate_events": 0,
                    "stop_reason": "native_batch_bicgstab",
                    "native_residual": None,
                    "converged": bool(math.isfinite(relative)
                                      and relative <= float(tolerance)),
                    "fused_multi_rhs_kernel": True,
                    "native_multi_rhs_kernel": True,
                    "mixed_precision": bool(
                        os.environ.get(
                            "PYQCU_CLOVER_BISTABCG_MIXED", "").lower()
                        not in ("", "0", "false", "off", "no")),
                    "fused_rhs_width": int(chunk_count),
                    "fused_rhs_total": int(count),
                    "fused_multi_rhs_scope": (
                        ("standalone_clover_bicgstab_evenpc_fused_"
                         "c64_mirror_c64_krylov_c128_reliable_update_"
                         "wilson_clover_vector_dot_reconstruct_"
                         "true_residual;halo_send_recv_batched"
                         if os.environ.get(
                             "PYQCU_CLOVER_BISTABCG_MIXED", "").lower()
                         not in ("", "0", "false", "off", "no") else
                         "standalone_clover_bicgstab_evenpc_fused_"
                         "wilson_clover_vector_dot_reconstruct_"
                         "true_residual;halo_send_recv_batched")
                        if self.backend == "cuda" else
                        "kupl_standalone_clover_bicgstab_fused_"
                        "onsite_dslash_schur_vector_dot_reconstruct_"
                        "true_residual;multi_rank"),
                    "native_group_solver": (
                        "native_CloverBistabCg_fused_batch"
                        if self.backend == "cuda" else
                        "kupl_CloverBistabCg_fused_batch"),
                }
                rows.append(row)
            del in_stack, out_stack, iterations_cpu, relative_cpu
        return rows

    def solve(self, source: Any) -> Any:
        self.tools.oooxyzt2poooxyzt(source, out=self._compact_rhs)
        if self._batch_session is not None:
            session = self._batch_session
            self._compact_out.zero_()
            gauge = self.operator.gauge
            ce, co, cei, coi = self.operator._clover_assets
            session("applyCloverBistabCgQcu", self._compact_out,
                    self._compact_rhs, gauge, ce, co, cei, coi)
            iterations = session.read("getCloverBistabCgIterationsQcu")
            expanded = self.torch.empty(
                (4, 3, *self.local_shape), dtype=self.dtype, device=self.device)
            self.tools.poooxyzt2oooxyzt(self._compact_out, out=expanded)
            self._compact_solution = self._compact_out
            self._has_solution = True
            self.last_solve_report = {
                "backend": self.backend,
                "variant": "native_standalone_grouped",
                "iterations": int(iterations) if iterations is not None else None,
                "converged": None,
                "native_relative_residual": None,
                "relative_true_residual": None,
                "relative_residual": None,
                "stop_reason": "native_group_solve",
                "report_source": "native_getter",
            }
            return expanded
        result = self.Krylov(
            backend=self.backend, method="bicgstab", operator=self.operator,
            control=self.BiCGStabControl(
                rtol=self.atol, max_iter=self.max_iter)).solve_result(
                    self._compact_rhs)
        expanded = self.torch.empty(
            (4, 3, *self.local_shape), dtype=self.dtype, device=self.device)
        self.tools.poooxyzt2oooxyzt(result.x.contiguous(), out=expanded)
        iterations = getattr(result, "krylov_iterations", None)
        if iterations is None:
            iterations = getattr(result, "iterations", None)
        relative = getattr(result, "relative_true_residual", None)
        if relative is None:
            relative = getattr(result, "final_residual", None)
        self._compact_solution = result.x
        self._has_solution = True
        self.last_solve_report = {
            "backend": self.backend,
            "variant": "native_standalone",
            "iterations": iterations,
            "converged": bool(getattr(result, "converged", False)),
            "native_relative_residual": relative,
            "relative_true_residual": relative,
            "relative_residual": relative,
            "stop_reason": str(getattr(getattr(result, "status", None),
                                       "value", getattr(result, "status", ""))),
            "report_source": "native_solver_result",
        }
        return expanded

    def verify_solution(self, *, tolerance: float | None = None) -> dict[str, Any]:
        if self._closed or not self._has_solution:
            raise RuntimeError("no native solve available to verify")
        if self.define is None:
            raise RuntimeError("native adapter has no define for verification")
        operator = self.operator
        clover = getattr(operator, "_clover_assets", None)
        gauge_compact = getattr(operator, "gauge", None)
        if not clover or gauge_compact is None:
            raise RuntimeError("native operator lacks Clover/gauge assets")
        qcu_module = self.runtime._qcu()
        if self._verify_ax is None:
            self._verify_ax = self.torch.empty_like(self._compact_solution)
        relative, absolute = _independent_residual(
            self.runtime, qcu_module, self.define, gauge_compact, clover,
            self._compact_solution, self._compact_rhs, torch=self.torch,
            session=self._batch_session, comm=self._comm,
            ax_scratch=self._verify_ax)
        report = dict(self.last_solve_report)
        report["native_relative_residual"] = (
            report.get("native_relative_residual")
            if report.get("native_relative_residual") is not None
            else report.get("relative_residual"))
        report["independent_relative_residual"] = relative
        report["independent_absolute_residual"] = absolute
        report["relative_residual"] = relative
        report["full_relative_residual"] = relative
        limit = float(self.atol if tolerance is None else tolerance)
        report["converged"] = bool(relative <= limit)
        report["residual_source"] = "independent_applyCloverDiracQcu"
        self.last_solve_report = report
        return report

    def close(self) -> None:
        # Drop the adapter/operator references; the persistent session (if
        # still open) is ended by the caller's end_batch in a finally block.
        self.operator = None
        self.runtime = None
        self._compact_rhs = None
        self._compact_out = None
        self._full_out = None
        self._compact_solution = None
        self._verify_ax = None
        self._batch_session = None
        self._closed = True


class _NativeMrhsMultigridAdapter:
    """One-setup native Legacy-MG adapter used by :class:`mrhs`."""

    def __init__(self, *, backend: str, runtime: Any, qcu_module: Any,
                 define: Any, gauge_compact: Any, clover: tuple[Any, Any, Any, Any],
                 assets: tuple[list[Any], list[Any], list[Any], list[Any]],
                 levels: int, atol: float, max_iter: int,
                 local_shape: tuple[int, int, int, int], dtype: Any,
                 device: Any, tools: Any, torch: Any) -> None:
        self.backend = backend
        self.runtime = runtime
        self.qcu_module = qcu_module
        self.define = define
        self.gauge_compact = gauge_compact
        self.clover = clover
        self.assets = assets
        self.levels = int(levels)
        self.atol = float(atol)
        self.max_iter = int(max_iter)
        self.local_shape = tuple(int(v) for v in local_shape)
        self.dtype = dtype
        self.device = device
        self.tools = tools
        self.torch = torch
        self.last_solve_report: dict[str, Any] = {}
        compact_shape = (2, 4, 3, *self.local_shape[:3],
                         self.local_shape[3] // 2)
        self._compact_rhs = torch.empty(
            compact_shape, dtype=dtype, device=device)
        self._compact_out = torch.empty(
            compact_shape, dtype=dtype, device=device)
        self._full_out = torch.empty(
            (4, 3, *self.local_shape), dtype=dtype, device=device)
        self._log_offset = 0
        self._batch_session: Any = None
        self._group_mode = False
        self._group_started = False
        self._group_solver_used = False
        self._closed = False
        self._verify_ax: Any = None
        self._has_solution = False
        self._comm: Any = None
        try:
            from mpi4py import MPI as _MPI
            _comm = _MPI.COMM_WORLD
            if int(_comm.Get_size()) > 1:
                self._comm = _comm
        except Exception:
            self._comm = None

    @staticmethod
    def _native_log_path() -> Path:
        base = os.environ.get("QCU_LOG_DIR") or "logs"
        return Path(base) / "clover_multigrid.log"

    def begin_batch(self, *, grouped: bool) -> None:
        """Open a persistent group lifecycle for a multi-source batch.

        ``mrhs_batch=1`` keeps the per-source transactional lifecycle (each
        source initializes/tears down its own native MG call).  ``mrhs_batch>
        1`` opens one persistent QCU session per group; on CUDA it also
        initializes one persistent native ``LatticeCloverMultigrid`` object
        (hierarchy, fine64 mirror and coarse workspace reused for all group
        sources through ``applyCloverMultigridGroupSolveQcu``); KUPL uses the
        same persistent ``applyCloverMultigridPreconditionerInitQcu`` /
        ``applyCloverMultigridGroupSolveQcu`` / ``PreconditionerEndQcu``
        lifecycle when its fused batch path is available.
        """
        if not grouped or self._closed:
            return
        params = self.runtime.params
        self.runtime.argv[self.define._ATOL_] = self.atol
        params[self.define._MAX_ITER_] = self.max_iter
        params[self.define._SET_PLAN_] = self.define._SET_PLAN1_
        params[self.define._PARITY_] = 0
        params[self.define._MG_USE_INIT_GUESS_] = 0
        session = self.runtime.session()
        session.__enter__()
        self._batch_session = session
        self._group_mode = (self.backend == "cuda" or
                            (self.backend == "kupl" and
                             self.fused_batch_available()))
        self._group_started = False
        self._group_solver_used = False

    def end_batch(self) -> None:
        session = self._batch_session
        group_mode = self._group_mode
        group_started = self._group_started
        self._batch_session = None
        self._group_mode = False
        self._group_started = False
        if session is not None:
            try:
                if group_mode and group_started:
                    session("applyCloverMultigridPreconditionerEndQcu")
            finally:
                session.__exit__(None, None, None)

    def fused_batch_available(self) -> bool:
        """Return True when the native fused multi-RHS MG path is supported."""
        if self._closed:
            return False
        if os.environ.get("PYQCU_MRHS_FUSED", "1").lower() in (
                "0", "false", "off", "no"):
            return False
        if self.backend == "kupl":
            if self.levels != 2:
                return False
            if os.environ.get("KUPL_CLOVER_MIXED", "0").lower() not in (
                    "", "0", "false", "off", "no"):
                return False
            for flag in ("PYQCU_MG_ADAPTIVE_ACCEPT",
                         "PYQCU_MG_COARSE_PROJECT", "PYQCU_MG_WARM_COARSE",
                         "PYQCU_MG_COARSE_WARM"):
                if os.environ.get(flag, "").lower() not in (
                        "", "0", "false", "off", "no"):
                    return False
            fine64 = os.environ.get("PYQCU_MG_FINE64", "").lower() not in (
                "", "0", "false", "off", "no")
            coarse_c64 = os.environ.get("PYQCU_MG_COARSE_C64") == "1"
            if fine64 and not coarse_c64:
                return False
            mode = int(self.runtime.params[self.define._MG_USE_OUTER_MODE_])
            if mode != 0:
                if (mode & (self.define._MG_MODE_CA_GCR_ |
                            self.define._MG_MODE_BICGSTABL_ |
                            self.define._MG_MODE_CHEBYSHEV_ |
                            self.define._MG_MODE_CYCLE_MASK_)) != 0:
                    return False
            return str(self.dtype) in ("torch.complex64", "torch.complex128")
        if self.backend != "cuda":
            return False
        if str(self.dtype) != "torch.complex128":
            return False
        if os.environ.get("PYQCU_MG_COARSE_C64") != "1":
            return False
        return True

    def solve_batch(self, sources: list[Any], outputs: list[Any], *,
                    source_indices: list[int], batch_index: int,
                    tolerance: float) -> list[dict[str, Any]]:
        """Solve a group of right-hand sides through the fused native path.

        Sources are packed in planar compact layout [even RHS block][odd RHS
        block] and passed to ``applyCloverMultigridMultiRhsQcu`` in tiles (the
        default tile is 4 to stay within 16 GB DCU memory; override with
        PYQCU_MRHS_TILE).  Each native call runs one fused multi-RHS FGMRES
        over its tile of right-hand sides.  Per-RHS iteration counts and
        full-operator relative residuals come back from the C++ path.
        """
        if not self.fused_batch_available():
            raise RuntimeError("fused multi-RHS MG path is not available")
        session = self._batch_session
        ce, co, cei, coi = self.clover
        ce_etc = (ce, co, cei, coi)
        if not self._group_started:
            self.tools.oooxyzt2poooxyzt(sources[0], out=self._compact_rhs)
            self._compact_out.zero_()
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            status = session(
                "applyCloverMultigridPreconditionerInitQcu",
                self._compact_out, self._compact_rhs, self.gauge_compact,
                *ce_etc)
            if status is not None and int(status) != 0:
                raise RuntimeError(
                    "applyCloverMultigridPreconditionerInitQcu failed with "
                    f"status {int(status)}")
            self._group_started = True
            self._group_solver_used = True
        count = len(sources)
        if len(outputs) != count or len(source_indices) != count:
            raise RuntimeError("solve_batch input/output/index length mismatch")
        try:
            tile = int(os.environ.get("PYQCU_MRHS_TILE", "4"))
        except ValueError:
            tile = 4
        tile = max(1, min(tile, count))
        compact_inner = tuple(int(v) for v in self._compact_rhs.shape[1:])
        rows: list[dict[str, Any]] = []
        for chunk_start in range(0, count, tile):
            chunk_count = min(tile, count - chunk_start)
            chunk_sources = sources[chunk_start:chunk_start + chunk_count]
            started = perf_counter()
            in_stack = self.torch.empty(
                (2, chunk_count, *compact_inner),
                dtype=self.dtype, device=self.device)
            for offset, src in enumerate(chunk_sources):
                self.tools.oooxyzt2poooxyzt(src, out=self._compact_rhs)
                in_stack[0, offset].copy_(self._compact_rhs[0])
                in_stack[1, offset].copy_(self._compact_rhs[1])
            out_stack = self.torch.empty_like(in_stack)
            iterations_cpu = self.torch.empty(
                (chunk_count,), dtype=self.torch.int32, device="cpu")
            relative_cpu = self.torch.empty(
                (chunk_count,), dtype=self.torch.float64, device="cpu")
            runtime = session.runtime
            require_ready = getattr(session, "_require_ready", None)
            if require_ready is not None:
                require_ready()
            if session.poisoned:
                raise RuntimeError(
                    f"QCU session is poisoned: {session._poison_reason}")
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            qcu_module = runtime._qcu()
            status = qcu_module.applyCloverMultigridMultiRhsQcu(
                out_stack, in_stack, iterations_cpu, relative_cpu,
                runtime.set_ptrs, runtime.params, int(chunk_count),
                int(chunk_count))
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            if status is not None and int(status) != 0:
                raise RuntimeError(
                    "applyCloverMultigridMultiRhsQcu failed with status "
                    f"{int(status)}")
            elapsed = perf_counter() - started
            per_source_seconds = elapsed / float(chunk_count)
            for offset in range(chunk_count):
                out_index = chunk_start + offset
                self._compact_out[0].copy_(out_stack[0, offset])
                self._compact_out[1].copy_(out_stack[1, offset])
                self.tools.poooxyzt2oooxyzt(
                    self._compact_out, out=outputs[out_index])
                iterations = int(iterations_cpu[offset].item())
                relative = float(relative_cpu[offset].item())
                row: dict[str, Any] = {
                    "source_index": int(source_indices[out_index]),
                    "batch_index": int(batch_index),
                    "seconds": float(per_source_seconds),
                    "batch_seconds": float(elapsed),
                    "iterations": iterations,
                    "vcycles": None,
                    "relative_residual": relative,
                    "independent_relative_residual": None,
                    "native_full_relative_residual": relative,
                    "native_relative_residual": relative,
                    "residual_source": "native_batch_full_residual_gate",
                    "preconditioner_gate_events": 0,
                    "stop_reason": "native_batch_fgmres",
                    "native_residual": None,
                    "converged": bool(math.isfinite(relative)
                                      and relative <= float(tolerance)),
                    "fused_multi_rhs_kernel": True,
                    "native_multi_rhs_kernel": True,
                    "fused_rhs_width": int(chunk_count),
                    "fused_rhs_total": int(count),
                    "fused_multi_rhs_scope": (
                        "fine_wilson_clover_fine64_mr_fgmres_vector_ops_fused;"
                        "coarse_bicgstab_dslash_halo_vector_dots_batched;"
                        "all_levels_vcycle_mr_batch;"
                        "halo_send_recv_batched"
                        if self.backend == "cuda" else
                        "kupl_clover_schur_mr_fgmres_vector_ops_fused;"
                        "restrict_prolong_coarse_stencil_batched;"
                        "multi_rank"),
                    "native_group_solver": (
                        "native_CloverMultigrid_fused_batch"
                        if self.backend == "cuda" else
                        "kupl_LegacyCloverMultigrid_fused_batch"),
                }
                rows.append(row)
            del in_stack, out_stack, iterations_cpu, relative_cpu
        return rows

    def solve(self, source: Any) -> Any:
        if self._closed:
            raise RuntimeError("native Legacy-MG adapter is closed")
        self.tools.oooxyzt2poooxyzt(source, out=self._compact_rhs)
        if os.environ.get("PYQCU_SOURCE_DEBUG") == "1":
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            dbg_rank = (int(self._comm.Get_rank())
                        if self._comm is not None else 0)
            print(
                "PYQCU_COMPACT_DEBUG "
                f"rank={dbg_rank} "
                f"source_sum={float(source.abs().sum().item()):.1f} "
                f"compact_sum={float(self._compact_rhs.abs().sum().item()):.1f}",
                flush=True)
        self._compact_out.zero_()
        ce, co, cei, coi = self.clover
        log_path = self._native_log_path()
        try:
            start = int(log_path.stat().st_size)
        except OSError:
            start = 0
        if start < self._log_offset:
            start = 0
        grouped_entry = "applyCloverMultigridQcu"
        native_iterations: int | None = None
        if self._batch_session is not None:
            if self._group_mode:
                if not self._group_started:
                    status = self._batch_session(
                        "applyCloverMultigridPreconditionerInitQcu",
                        self._compact_out, self._compact_rhs,
                        self.gauge_compact, ce, co, cei, coi)
                    if status is not None and int(status) != 0:
                        raise RuntimeError(
                            "applyCloverMultigridPreconditionerInitQcu "
                            f"failed with status {int(status)}")
                    self._group_started = True
                    self._group_solver_used = True
                status = self._batch_session(
                    "applyCloverMultigridGroupSolveQcu",
                    self._compact_out, self._compact_rhs)
                if status is not None and int(status) != 0:
                    raise RuntimeError(
                        "applyCloverMultigridGroupSolveQcu failed with "
                        f"status {int(status)}")
                grouped_entry = "applyCloverMultigridGroupSolveQcu"
                if self.backend == "kupl":
                    try:
                        value = self._batch_session.read(
                            "getCloverBistabCgIterationsQcu")
                        native_iterations = (
                            int(value) if value is not None else None)
                    except Exception:
                        native_iterations = None
            else:
                self._batch_session(
                    "applyCloverMultigridQcu", self._compact_out,
                    self._compact_rhs, self.gauge_compact, ce, co, cei, coi)
                if self.backend == "kupl":
                    try:
                        value = self._batch_session.read(
                            "getCloverBistabCgIterationsQcu")
                        native_iterations = (
                            int(value) if value is not None else None)
                    except Exception:
                        native_iterations = None
        else:
            params = self.runtime.params
            self.runtime.argv[self.define._ATOL_] = self.atol
            params[self.define._MAX_ITER_] = self.max_iter
            params[self.define._SET_PLAN_] = self.define._SET_PLAN1_
            params[self.define._PARITY_] = 0
            params[self.define._MG_USE_INIT_GUESS_] = 0
            with self.runtime.operation("applyCloverMultigridQcu") as op:
                op(self._compact_out, self._compact_rhs, self.gauge_compact,
                   ce, co, cei, coi)
                if self.backend == "kupl":
                    try:
                        value = op.read("getCloverBistabCgIterationsQcu")
                        native_iterations = (
                            int(value) if value is not None else None)
                    except Exception:
                        native_iterations = None
        self.tools.poooxyzt2oooxyzt(self._compact_out, out=self._full_out)
        delta = ""
        try:
            if log_path.is_file():
                size = int(log_path.stat().st_size)
                if size > start:
                    with log_path.open("r", encoding="utf-8",
                                       errors="replace") as handle:
                        handle.seek(start)
                        delta = handle.read()
                self._log_offset = size
        except OSError:
            delta = ""
        import re as _re
        fg = _re.findall(r"Total FGMRES iters:\s*(\d+)", delta)
        total = _re.findall(r"Total iterations:\s*(\d+)", delta)
        mixed = _re.findall(
            r"Mixed-precision BiCGStab:\s*(\d+)\s+fine iterations",
            delta)
        iterations: int | None = None
        if fg:
            iterations = int(fg[-1])
        elif total:
            iterations = int(total[-1])
        elif mixed:
            iterations = int(mixed[-1])
        if iterations is None and self.backend == "kupl":
            iterations = native_iterations
        full_rel_values = _re.findall(
            r"(?:full relative:|full_relative=|relative =)\s*"
            r"([-+0-9.eE]+)", delta)
        final_res_values = _re.findall(
            r"(?:Final res:|FINAL TRUE residual \(full-op\) =)\s*"
            r"([-+0-9.eE]+)", delta)
        full_rel = (float(full_rel_values[-1])
                    if full_rel_values else None)
        final_res = (float(final_res_values[-1])
                     if final_res_values else None)
        vcycles = _re.findall(r"n_vcycles=(\d+)", delta)
        gates = (delta.count("FGMRES-GATE") + delta.count("GCR-GATE"))
        vcycles_value = int(vcycles[-1]) if vcycles else None
        if self._comm is not None:
            payload = (
                iterations, vcycles_value, full_rel, final_res, int(gates))
            if int(self._comm.Get_rank()) != 0:
                payload = None
            payload = self._comm.bcast(payload, root=0)
            (iterations, vcycles_value, full_rel, final_res,
             gates) = payload
        relative = full_rel if full_rel is not None else final_res
        self._has_solution = True
        self.last_solve_report = {
            "backend": self.backend,
            "variant": "native_legacy_mg",
            "levels": self.levels,
            "iterations": iterations,
            "vcycles": vcycles_value,
            "relative_residual": relative,
            "full_relative_residual": full_rel,
            "native_full_relative_residual": full_rel,
            "native_relative_residual": relative,
            "native_residual": final_res,
            "converged": (None if relative is None
                          else bool(relative <= self.atol)),
            "preconditioner_gate_events": int(gates),
            "preconditioner_gate_disabled": bool(gates),
            "stop_reason": "native_applyCloverMultigridQcu",
            "report_source": ("native_full_residual_gate"
                              if full_rel is not None
                              else "native_clover_multigrid_log"),
            "solve_entry": grouped_entry,
        }
        return self._full_out

    def verify_solution(self, *, tolerance: float | None = None) -> dict[str, Any]:
        if self._closed or not self._has_solution:
            raise RuntimeError("no native MG solve available to verify")
        report = dict(self.last_solve_report)
        native_full = report.get("native_full_relative_residual")
        if native_full is None:
            native_full = report.get("full_relative_residual")
        limit = float(self.atol if tolerance is None else tolerance)
        if native_full is not None:
            # FGMRES (and any outer that logs the full-operator residual gate)
            # already provides the full relative residual from the native
            # residual gate; use it directly and avoid an extra native matvec.
            report["native_full_relative_residual"] = native_full
            report["relative_residual"] = native_full
            report["full_relative_residual"] = native_full
            report["converged"] = bool(float(native_full) <= limit)
            report["residual_source"] = "native_full_residual_gate"
            self.last_solve_report = report
            return report
        if self._verify_ax is None:
            self._verify_ax = self.torch.empty_like(self._compact_out)
        relative, absolute = _independent_residual(
            self.runtime, self.qcu_module, self.define, self.gauge_compact,
            self.clover, self._compact_out, self._compact_rhs,
            torch=self.torch, session=self._batch_session,
            comm=self._comm, ax_scratch=self._verify_ax)
        report["native_full_relative_residual"] = None
        report["independent_relative_residual"] = relative
        report["independent_absolute_residual"] = absolute
        report["relative_residual"] = relative
        report["full_relative_residual"] = relative
        report["converged"] = bool(relative <= limit)
        report["residual_source"] = "independent_applyCloverDiracQcu"
        self.last_solve_report = report
        return report

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.end_batch()
        except Exception:
            pass
        from pyqcu._native_mg_assets import clear_set_ptrs
        try:
            clear_set_ptrs(self.runtime, len(self.assets[0]))
        except Exception:
            pass
        coarse64 = getattr(self, "_coarse64_runtime", None)
        if coarse64 is not None:
            try:
                self.qcu_module.applyEndQcu(
                    coarse64.set_ptrs, coarse64.params)
            except Exception:
                pass
            if self.runtime is not None:
                from pyqcu.kupl import define as _kupl_define
                for slot in (
                        _kupl_define._SET_PTRS_COARSE64_SET_PTRS_,
                        _kupl_define._SET_PTRS_COARSE64_PARAMS_,
                        _kupl_define._SET_PTRS_COARSE64_HNN_,
                        _kupl_define._SET_PTRS_COARSE64_HDG_,
                        _kupl_define._SET_PTRS_COARSE64_SIT_):
                    self.runtime.set_ptrs[slot] = 0
            self._coarse64_runtime = None
        self._closed = True
        self.assets = ([], [], [], [])
        self.clover = None
        self.gauge_compact = None
        self.runtime = None
        self._compact_rhs = None
        self._compact_out = None
        self._full_out = None
        self._verify_ax = None
        self._has_solution = False


class mrhs:
    """Stateful shared-setup multi-RHS solver (``give -> init -> run -> end``).

    See the module docstring for the four-stage contract and input forms.
    """

    def __init__(self) -> None:
        self._given = False
        self._initialized = False
        self._ended = False
        self._solver: Any = None
        self._clover_term: Any = None
        self._native_runtime: Any = None
        self._native_operator: Any = None
        self._init_gauge_ref: Any = None
        self._gauge_id: int | None = None
        self._last_report: dict[str, Any] | None = None
        self._last_run_seconds: float | None = None

    # ------------------------------------------------------------------
    # Stage 1: give
    # ------------------------------------------------------------------
    def give(
            self,
            local_fermion_out_list_in_SCxyzt: Any = None,
            local_gauge_in_CCDxyzt: Any = None,
            whole_lat_size: Sequence[int] | None = None,
            grid_size: Sequence[int] | None = None,
            qcu_verbose: Any = False,
            mrhs_verbose: Any = False,
            *,
            local_fermion_in_list_in_SCxyzt: Any = None,
            mrhs_batch: int = 4,
            backend: str = "torch",
            mass: float | None = 0.05,
            csw: float = 1.0,
            kappa: float | None = None,
            atol: float | None = 1.0e-6,
            acceptance_atol: float | None = None,
            max_iter: int = 1000,
            solver: str | None = None,
            levels: int | None = None,
            dof: Sequence[int] | int = (12, 24),
            mg_grid: Sequence[int] = (2, 2, 2, 2),
            nv_iters: int = 3,
            nv_tol: float = 1.0e-2,
            restart: int = 5,
            coarse_max_iter: int = 200,
            coarse_tol: float = 1.0e-4,
            coarse_tol_factor: float = 1.0e4,
            min_size: int = 4,
            outer: str = "bicgstab",
            smoother: str = "default",
            mu_pre: int | None = None,
            mu_post: int | None = None,
            support_parity: bool = False,
            mixed_precision: bool = False,
            boundary_phase: Sequence[int] | None = None,
            t_boundary: int | None = None,
            seed: int = 42,
            u_0: Any = 1.0,
            coarse_assets: Any = None,
            coarse_cache: Any = None,
            dtype: Any = None,
            device: Any = None,
            **extra: Any) -> "mrhs":
        """Store production inputs and parameters (no tensor copies).

        The two fermion list attributes are stored by reference; replacing
        them before :meth:`run` is the supported production pattern.  The
        exact input form is enforced here.
        """
        if self._initialized:
            raise RuntimeError("mrhs is already initialized; call end() before give()")
        if local_fermion_in_list_in_SCxyzt is None:
            raise ValueError(
                "give() requires local_fermion_in_list_in_SCxyzt (list of "
                "rank-local [S,C,x,y,z,t] source tensors)")
        if local_fermion_out_list_in_SCxyzt is None:
            raise ValueError(
                "give() requires local_fermion_out_list_in_SCxyzt (list of "
                "rank-local [S,C,x,y,z,t] output tensors)")
        if local_gauge_in_CCDxyzt is None:
            raise ValueError(
                "give() requires local_gauge_in_CCDxyzt "
                "([C,C,D,x,y,z,t] rank-local gauge tensor)")
        if whole_lat_size is None or grid_size is None:
            raise ValueError(
                "give() requires whole_lat_size and grid_size ([X,Y,Z,T] and "
                "[Gx,Gy,Gz,Gt])")
        if not isinstance(local_fermion_in_list_in_SCxyzt, (list, tuple)):
            raise TypeError(
                "local_fermion_in_list_in_SCxyzt must be a non-empty list of "
                "torch.Tensors")
        if not isinstance(local_fermion_out_list_in_SCxyzt, (list, tuple)):
            raise TypeError(
                "local_fermion_out_list_in_SCxyzt must be a non-empty list of "
                "torch.Tensors")
        inputs = local_fermion_in_list_in_SCxyzt
        outputs = local_fermion_out_list_in_SCxyzt
        if not inputs or not outputs:
            raise ValueError(
                "local_fermion_in_list_in_SCxyzt and "
                "local_fermion_out_list_in_SCxyzt must be non-empty")
        if len(inputs) != len(outputs):
            raise ValueError(
                f"input and output source lists differ in length: "
                f"{len(inputs)} != {len(outputs)}")
        if isinstance(mrhs_batch, bool):
            raise TypeError("mrhs_batch must be a positive integer")
        try:
            batch = int(mrhs_batch)
        except (TypeError, ValueError) as exc:
            raise TypeError("mrhs_batch must be a positive integer") from exc
        if batch < 1:
            raise ValueError(f"mrhs_batch must be >= 1, got {mrhs_batch}")
        if batch > len(inputs):
            raise ValueError(
                f"mrhs_batch={batch} must be <= the number of input sources "
                f"({len(inputs)})")

        whole = _tuple4(whole_lat_size, "whole_lat_size")
        grid = _tuple4(grid_size, "grid_size")
        _rank, size = _mpi_state()
        if math.prod(grid) != size:
            raise ValueError(
                f"grid_size {grid} contains {math.prod(grid)} ranks but the "
                f"MPI communicator has {size} ranks")
        for axis in range(4):
            if whole[axis] % grid[axis]:
                raise ValueError(
                    f"whole_lat_size {whole} is not divisible by grid_size {grid}")
        local_shape = tuple(whole[axis] // grid[axis] for axis in range(4))

        gauge = _require_tensor(local_gauge_in_CCDxyzt, "local_gauge_in_CCDxyzt")
        if tuple(int(v) for v in gauge.shape) != (3, 3, 4, *local_shape):
            raise ValueError(
                "local_gauge_in_CCDxyzt must have shape "
                f"[3,3,4,{local_shape[0]},{local_shape[1]},{local_shape[2]},"
                f"{local_shape[3]}], got {tuple(gauge.shape)}")
        expected_fermion = (4, 3, *local_shape)
        backend_hint = str(backend).strip().lower()
        if backend_hint == "dcu":
            backend_hint = "cuda"
        cpu_gauge_ok = (backend_hint == "cuda"
                        and gauge.device.type == "cpu")
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor, f"local_fermion_in_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_fermion:
                raise ValueError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must have "
                    f"shape {expected_fermion}, got {tuple(tensor.shape)}")
            device_ok = (tensor.device == gauge.device
                         or (cpu_gauge_ok and tensor.device.type == "cuda"))
            if tensor.dtype != gauge.dtype or not device_ok:
                raise TypeError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must match "
                    "gauge dtype/device")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor, f"local_fermion_out_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_fermion:
                raise ValueError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must have "
                    f"shape {expected_fermion}, got {tuple(tensor.shape)}")
            device_ok = (tensor.device == gauge.device
                         or (cpu_gauge_ok and tensor.device.type == "cuda"))
            if tensor.dtype != gauge.dtype or not device_ok:
                raise TypeError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must match "
                    "gauge dtype/device")
        if dtype is not None:
            if isinstance(dtype, str):
                aliases = {"c64": "torch.complex64", "c128": "torch.complex128",
                           "complex64": "torch.complex64",
                           "complex128": "torch.complex128"}
                wanted = aliases.get(dtype.lower(), dtype)
            else:
                wanted = str(dtype)
            if str(gauge.dtype) != wanted:
                raise TypeError(
                    f"dtype {dtype!r} does not match gauge dtype {gauge.dtype}")
        if device is not None:
            from_device = str(gauge.device)
            if str(device) != from_device:
                raise ValueError(
                    f"device {device!r} does not match gauge device {from_device}")

        backend_name = str(backend).strip().lower()
        if backend_name in ("auto", "reference"):
            backend_name = "torch"
        if backend_name == "dcu":
            backend_name = "cuda"
        if backend_name not in ("torch", "kupl", "cuda"):
            raise ValueError(
                "backend must be 'torch', 'kupl', 'cuda' ('dcu' alias) or "
                f"'auto', got {backend!r}")
        if not math.isfinite(float(csw)):
            raise ValueError("csw must be finite")
        mass_value = 0.05 if mass is None else float(mass)
        if kappa is None:
            if not math.isfinite(mass_value) or 2.0 * mass_value + 8.0 == 0.0:
                raise ValueError("mass must be finite and kappa must be finite")
            kappa_value = 1.0 / (2.0 * mass_value + 8.0)
        else:
            kappa_value = float(kappa)
        if not math.isfinite(kappa_value) or kappa_value <= 0.0:
            raise ValueError("kappa must be finite and positive")
        if atol is None:
            atol = 1.0e-6
        if not math.isfinite(float(atol)) or float(atol) <= 0.0:
            raise ValueError("atol must be finite and positive")
        if acceptance_atol is None:
            acceptance_atol = float(atol)
        if int(max_iter) <= 0:
            raise ValueError("max_iter must be positive")
        # Separate BiCGStab and Legacy multigrid through explicit input
        # parameters: solver="bicgstab" vs solver="multigrid".  The legacy
        # levels-only spelling remains accepted when solver is omitted.
        solver_raw = solver
        if solver_raw is None:
            levels_value = 2 if levels is None else int(levels)
            if levels_value <= 0:
                raise ValueError("levels must be positive")
            solver_name = "multigrid" if levels_value >= 2 else "bicgstab"
        else:
            solver_name = str(solver_raw).strip().lower().replace("_", "-")
            solver_aliases = {
                "bicgstab": "bicgstab", "bistabcg": "bicgstab",
                "clover-bicgstab": "bicgstab", "cg": "bicgstab",
                "multigrid": "multigrid", "mg": "multigrid",
                "legacy-mg": "multigrid", "legacy-multigrid": "multigrid",
            }
            if solver_name not in solver_aliases:
                raise ValueError(
                    "solver must be 'bicgstab' or 'multigrid' "
                    f"(aliases: bistabcg, mg, legacy-mg), got {solver_raw!r}")
            solver_name = solver_aliases[solver_name]
            if solver_name == "bicgstab":
                if levels is not None and int(levels) != 1:
                    raise ValueError(
                        "solver='bicgstab' requires levels=1 (or omit levels); "
                        f"got levels={levels}")
                levels_value = 1
            else:
                levels_value = 2 if levels is None else int(levels)
                if levels_value < 2:
                    raise ValueError(
                        "solver='multigrid' requires levels>=2; "
                        f"got levels={levels_value}")
        if levels_value <= 0:
            raise ValueError("levels must be positive")
        if isinstance(dof, (int, np.integer)):
            dof_values = (int(dof),)
        else:
            dof_values = tuple(int(v) for v in dof)
        if not dof_values or any(v <= 0 for v in dof_values):
            raise ValueError("dof must contain positive extents")
        if len(dof_values) < levels_value:
            dof_values = dof_values + (dof_values[-1],) * (
                levels_value - len(dof_values))
        else:
            dof_values = dof_values[:levels_value]
        mg_grid_values = _tuple4(mg_grid, "mg_grid")
        if int(min_size) <= 0:
            raise ValueError("min_size must be positive")
        if int(nv_iters) < 0:
            raise ValueError("nv_iters must be nonnegative")
        if float(nv_tol) <= 0.0 or not math.isfinite(float(nv_tol)):
            raise ValueError("nv_tol must be finite and positive")
        if int(restart) < 0:
            raise ValueError("restart must be nonnegative")
        if int(coarse_max_iter) <= 0:
            raise ValueError("coarse_max_iter must be positive")
        if not math.isfinite(float(coarse_tol)) or float(coarse_tol) <= 0.0:
            raise ValueError("coarse_tol must be finite and positive")
        if not math.isfinite(float(coarse_tol_factor)) or float(coarse_tol_factor) <= 0.0:
            raise ValueError("coarse_tol_factor must be finite and positive")
        outer_name = str(outer).strip().lower().replace("_", "-")
        if outer_name in {"bistabcg", "bicgstab-default"}:
            outer_name = "bicgstab"
        elif outer_name in {"cagcr", "gcr"}:
            outer_name = "ca-gcr"
        elif outer_name in {"gmres"}:
            outer_name = "fgmres"
        if outer_name not in ("bicgstab", "ca-gcr", "fgmres"):
            raise ValueError(
                "Torch Legacy-MG supports outer 'bicgstab', 'ca-gcr' or "
                f"'fgmres', got {outer!r}")
        if mu_pre is not None and int(mu_pre) < 0:
            raise ValueError("mu_pre must be nonnegative or None")
        if mu_post is not None and int(mu_post) < 0:
            raise ValueError("mu_post must be nonnegative or None")
        if boundary_phase is not None:
            phase = tuple(int(v) for v in boundary_phase)
            if len(phase) != 4 or any(v not in (-1, 1) for v in phase):
                raise ValueError(
                    "boundary_phase must contain four entries in {-1, +1}, "
                    f"got {boundary_phase}")
        else:
            phase = None
        if t_boundary is not None:
            if int(t_boundary) not in (-1, 1):
                raise ValueError("t_boundary must be +1 or -1")
            if phase is not None:
                raise ValueError("pass either boundary_phase or t_boundary, not both")
            phase = (1, 1, 1, int(t_boundary))
        if coarse_assets is None and coarse_cache is not None:
            coarse_assets = ([coarse_cache] if isinstance(
                coarse_cache, (str, Path)) else list(coarse_cache))

        # Store references exactly: no copies of the caller's input tensors.
        self.local_fermion_in_list_in_SCxyzt = local_fermion_in_list_in_SCxyzt
        self.local_fermion_out_list_in_SCxyzt = local_fermion_out_list_in_SCxyzt
        self.local_gauge_in_CCDxyzt = local_gauge_in_CCDxyzt
        self.whole_lat_size = whole
        self.grid_size = grid
        self.qcu_verbose = qcu_verbose
        self.mrhs_verbose = mrhs_verbose
        self.mrhs_batch = batch
        self.backend = backend_name
        self.mass = mass_value
        self.csw = float(csw)
        self.kappa = kappa_value
        self.atol = float(atol)
        self.acceptance_atol = float(acceptance_atol)
        self.max_iter = int(max_iter)
        self.solver = solver_name
        self.levels = levels_value
        self.dof = dof_values
        self.mg_grid = mg_grid_values
        self.nv_iters = int(nv_iters)
        self.nv_tol = float(nv_tol)
        self.restart = int(restart)
        self.coarse_max_iter = int(coarse_max_iter)
        self.coarse_tol = float(coarse_tol)
        self.coarse_tol_factor = float(coarse_tol_factor)
        self.min_size = int(min_size)
        self.outer = outer_name
        self.smoother = str(smoother)
        self.mu_pre = None if mu_pre is None else int(mu_pre)
        self.mu_post = None if mu_post is None else int(mu_post)
        self.support_parity = bool(support_parity)
        self.mixed_precision = bool(mixed_precision)
        self.boundary_phase = phase
        self.t_boundary = (None if t_boundary is None else int(t_boundary))
        self.seed = int(seed)
        self.u_0 = u_0
        self.coarse_assets = coarse_assets
        self.dtype = gauge.dtype
        self.device = gauge.device
        self.extra_params = dict(extra)
        for name, value in extra.items():
            if not hasattr(self, name):
                setattr(self, name, value)
        self._given = True
        self._initialized = False
        self._ended = False
        self._solver = None
        self._clover_term = None
        self._init_gauge_ref = None
        self._gauge_id = None
        self._last_report = None
        if bool(mrhs_verbose):
            print(
                "PYQCU::MRHS::GIVE:\n"
                f" solver={self.solver} backend={self.backend} "
                f"local_lattice={local_shape} "
                f"grid={grid} nsrc={len(inputs)} mrhs_batch={batch} "
                f"dtype={self.dtype} device={self.device}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Active-input validation (called by init/run from current attributes)
    # ------------------------------------------------------------------
    def _validate_current_fields(self, *, label: str) -> tuple[
            list[Any], list[Any], tuple[int, int, int, int], tuple[int, int, int, int]]:
        if not self._given:
            raise RuntimeError(f"{label}: give() must be called first")
        gauge = self.local_gauge_in_CCDxyzt
        _require_tensor(gauge, "local_gauge_in_CCDxyzt")
        whole = _tuple4(self.whole_lat_size, "whole_lat_size")
        grid = _tuple4(self.grid_size, "grid_size")
        _rank, size = _mpi_state()
        if math.prod(grid) != size:
            raise ValueError(
                f"grid_size {grid} contains {math.prod(grid)} ranks but the MPI "
                f"communicator has {size} ranks")
        for axis in range(4):
            if whole[axis] % grid[axis]:
                raise ValueError(
                    f"whole_lat_size {whole} is not divisible by grid_size {grid}")
        local_shape = tuple(whole[axis] // grid[axis] for axis in range(4))
        if tuple(int(v) for v in gauge.shape) != (3, 3, 4, *local_shape):
            raise ValueError(
                f"local_gauge_in_CCDxyzt shape {tuple(gauge.shape)} does not "
                f"match local lattice {local_shape}")
        inputs = self.local_fermion_in_list_in_SCxyzt
        outputs = self.local_fermion_out_list_in_SCxyzt
        if not isinstance(inputs, (list, tuple)) or not isinstance(outputs, (list, tuple)):
            raise TypeError(
                "local_fermion_in_list_in_SCxyzt and "
                "local_fermion_out_list_in_SCxyzt must be lists of torch.Tensors")
        if not inputs or not outputs:
            raise ValueError("fermion input/output lists must be non-empty")
        if len(inputs) != len(outputs):
            raise ValueError(
                f"input/output list length mismatch: {len(inputs)} != {len(outputs)}")
        batch = self.mrhs_batch
        if isinstance(batch, bool) or not isinstance(batch, (int, np.integer)):
            raise TypeError("mrhs_batch must be a positive integer")
        batch = int(batch)
        if batch < 1:
            raise ValueError(f"mrhs_batch must be >= 1, got {batch}")
        if batch > len(inputs):
            raise ValueError(
                f"mrhs_batch={batch} must be <= the number of input sources "
                f"({len(inputs)})")
        expected = (4, 3, *local_shape)
        cpu_gauge_ok = (self.backend == "cuda"
                        and gauge.device.type == "cpu")
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor, f"local_fermion_in_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must have shape "
                    f"{expected}, got {tuple(tensor.shape)}")
            device_ok = (tensor.device == gauge.device
                         or (cpu_gauge_ok and tensor.device.type == "cuda"))
            if tensor.dtype != gauge.dtype or not device_ok:
                raise TypeError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must match gauge "
                    "dtype/device")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor, f"local_fermion_out_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must have shape "
                    f"{expected}, got {tuple(tensor.shape)}")
            device_ok = (tensor.device == gauge.device
                         or (cpu_gauge_ok and tensor.device.type == "cuda"))
            if tensor.dtype != gauge.dtype or not device_ok:
                raise TypeError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must match gauge "
                    "dtype/device")
        return list(inputs), list(outputs), local_shape, grid  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Stage 2: init
    # ------------------------------------------------------------------
    def init(self) -> "mrhs":
        """Initialize the solver and build its MG hierarchy (no arguments)."""
        if not self._given:
            raise RuntimeError("give() must be called before init()")
        if self._ended:
            raise RuntimeError("this mrhs instance has ended; call give() again")
        if self._initialized:
            return self
        _inputs, _outputs, _local_shape, grid = self._validate_current_fields(
            label="init")
        gauge = self.local_gauge_in_CCDxyzt
        torch = _torch_module()
        started = perf_counter()
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(
            str(int(value)) for value in grid)
        if self.backend != "torch":
            self._init_native(gauge, grid, _local_shape)
            self._init_gauge_ref = gauge
            self._gauge_id = id(gauge)
            self._initialized = True
            self._init_seconds = perf_counter() - started
            if bool(self.mrhs_verbose):
                print(
                    "PYQCU::MRHS::INIT:\n"
                    f" backend={self.backend} mode=native_standalone "
                    f"levels={self.levels} local_lattice={_local_shape} grid={grid} "
                    f"seconds={self._init_seconds:.3f}",
                    flush=True)
            return self
        from pyqcu.torch import dslash as _dslash
        if self.mixed_precision:
            if gauge.dtype != torch.complex128:
                raise ValueError(
                    "mixed_precision requires complex128 gauge/fermion inputs "
                    "(the low-precision mirror is derived internally)")
            if self.solver != "bicgstab" or self.levels != 1 \
                    or self.support_parity:
                raise ValueError(
                    "mixed_precision standalone BiCGStab requires "
                    "solver='bicgstab' (levels=1) and support_parity=False")
            from pyqcu.torch.solver import mixed_bistabcg
            self._solver = _TorchMixedMrhsAdapter(
                gauge=gauge, mass=self.mass, csw=self.csw, kappa=self.kappa,
                u_0=float(self.u_0) if not _is_tensor(self.u_0)
                else float(self.u_0.reshape(-1)[0].item()),
                phase=self._pinned_phase(),
                support_parallel=(math.prod(grid) > 1),
                atol=self.atol, max_iter=self.max_iter, torch=torch,
                dslash_module=_dslash, mixed_solver=mixed_bistabcg)
            self._clover_term = None
            self._init_gauge_ref = gauge
            self._gauge_id = id(gauge)
            self._initialized = True
            self._init_seconds = perf_counter() - started
            if bool(self.mrhs_verbose):
                print(
                    "PYQCU::MRHS::INIT:\n"
                    f" backend=torch mode=mixed_standalone levels=1 "
                    f"local_lattice={_local_shape} grid={grid} "
                    f"seconds={self._init_seconds:.3f}", flush=True)
            return self
        from pyqcu.torch.solver import LegacyMultigrid

        # Torch dslash/hopping and make_clover resolve the MPI geometry from
        # ``PYQCU_PROCESS_GRID``.  ``give(grid_size=...)`` is the authoritative
        # process grid, so pin the environment before constructing the
        # operator; otherwise the default factorisation for 4 ranks is
        # [1,1,2,2] and rank data/halos would silently disagree with grid
        # [1,1,1,4].
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(
            str(int(value)) for value in grid)
        from pyqcu import tools as _tools
        observed_grid = tuple(int(value) for value in _tools.give_grid_size())
        if observed_grid != tuple(grid):
            raise RuntimeError(
                f"process grid {observed_grid} does not match grid_size "
                f"{grid}")

        real_dtype = torch.float64 if gauge.dtype == torch.complex128 else torch.float32
        kappa = float(self.kappa)
        csw = float(self.csw)
        # Multi-rank Clover construction must exchange face/corner gauge
        # halos; a local-only clover term is the wrong operator at rank seams.
        _clover = _dslash.make_clover(
            gauge, kappa=kappa, u_0=self.u_0, csw=csw,
            support_parallel=(math.prod(grid) > 1))
        dtype_list = [gauge.dtype] * self.levels
        device_list = [gauge.device] * self.levels
        solver_kwargs: dict[str, Any] = dict(
            dtype_list=dtype_list,
            device_list=device_list,
            U=gauge,
            clover_term=_clover,
            kappa=kappa,
            min_size=self.min_size,
            max_level=self.levels,
            mg_grid_size=list(self.mg_grid),
            dof_list=list(self.dof),
            tol=self.atol,
            max_iter=self.max_iter,
            num_restart=self.restart,
            support_parity=self.support_parity,
            verbose=bool(self.qcu_verbose),
            seed=self.seed,
            coarse_assets=self.coarse_assets,
            coarse_tol=self.coarse_tol,
            coarse_max_iter=self.coarse_max_iter,
            process_grid=list(grid),
            outer_solver=self.outer,
            boundary_phase=self.boundary_phase,
            t_boundary=self.t_boundary,
        )
        if self.mu_pre is not None:
            solver_kwargs["mu_pre"] = self.mu_pre
        if self.mu_post is not None:
            solver_kwargs["mu_post"] = self.mu_post
        # ``u_0`` is accepted as a Python scalar or tensor; the Torch wrapper
        # expects a tensor (or leaves its default).
        u0 = self.u_0
        if _is_tensor(u0):
            solver_kwargs["u_0"] = u0.to(device=gauge.device, dtype=real_dtype)
        elif u0 is not None:
            solver_kwargs["u_0"] = torch.tensor(
                [float(u0)], dtype=real_dtype, device=gauge.device)
        else:
            solver_kwargs.pop("u_0", None)
        if "u_0" not in solver_kwargs:
            solver_kwargs["u_0"] = torch.tensor(
                [1.0], dtype=real_dtype, device=gauge.device)
        started = perf_counter()
        solver = LegacyMultigrid(**solver_kwargs)
        solver.init()
        self._solver = solver
        self._clover_term = _clover
        self._init_gauge_ref = gauge
        self._gauge_id = id(gauge)
        self._initialized = True
        self._init_seconds = perf_counter() - started
        if bool(self.mrhs_verbose):
            print(
                "PYQCU::MRHS::INIT:\n"
                f" backend={self.backend} levels={self.levels} "
                f"dof={self.dof} mg_grid={self.mg_grid} "
                f"seconds={self._init_seconds:.3f}",
                flush=True)
        return self

    def _pinned_phase(self) -> tuple[int, int, int, int]:
        if self.boundary_phase is not None:
            return tuple(int(v) for v in self.boundary_phase)  # type: ignore[return-value]
        if self.t_boundary is not None:
            return (1, 1, 1, int(self.t_boundary))
        return (1, 1, 1, 1)

    def _init_native(self, gauge: Any, grid: tuple[int, int, int, int],
                     local_shape: tuple[int, int, int, int]) -> None:
        """Initialize a native KUPL/CUDA shared-setup solve.

        ``levels=1`` uses the native whole-solve Clover BiCGStab ABI
        (``applyCloverBistabCgQcu``).  ``levels>=2`` builds a real native
        Legacy-MG hierarchy with the shipped native asset builders
        (``applyMultigridBuildNullVectorsQcu`` and
        ``applyMultigridBuildStencilLocalQcu``) and solves through
        ``applyCloverMultigridQcu``.
        """
        if (self.backend == "cuda" and self.mixed_precision
                and math.prod(grid) > 1
                and any(int(extent) < 4 for extent in local_shape)):
            raise ValueError(
                "CUDA mixed-precision multi-rank requires every local extent "
                f">= 4; got local_shape={tuple(local_shape)} grid={grid}. "
                "The tiny-local c64-mirror path is not validated and is "
                "rejected fail-closed; use a larger local lattice.")
        if self.coarse_assets:
            raise NotImplementedError(
                "coarse_assets are only consumed by the Torch Legacy-MG "
                "backend in pyqcu.mrhs")
        if self.solver == "multigrid":
            if self.mixed_precision:
                raise NotImplementedError(
                    "native Legacy-MG does not consume mixed_precision=True; "
                    "use the Torch backend for mixed-precision MG")
            if int(self.restart) <= 0:
                raise ValueError(
                    "native Legacy-MG requires restart > 0 to enable the "
                    f"coarse correction cadence, got restart={self.restart}")
        from pyqcu import tools as _tools
        from pyqcu.api import BiCGStabControl
        from pyqcu.cuda import QcuRuntime, define
        from pyqcu.solver import Krylov
        torch = _torch_module()
        if self.backend == "kupl":
            from pyqcu.kupl import qcu as qcu_module
            from pyqcu.kupl.linear_operator import KuplLinearOperator as Operator
            device = torch.device("cpu")
            if gauge.device.type != "cpu":
                raise ValueError(
                    "KUPL backend requires CPU tensors, got gauge device "
                    f"{gauge.device}")
            gauge_device = gauge
        else:
            from pyqcu.cuda import qcu as qcu_module
            from pyqcu.cuda.linear_operator import CudaLinearOperator as Operator
            if gauge.device.type == "cpu":
                from pyqcu.cuda._runtime import _expected_process_device
                index = _expected_process_device()
                if index is None:
                    if not torch.cuda.is_available():
                        raise RuntimeError(
                            "CUDA backend requires a CUDA device")
                    index = int(torch.cuda.current_device())
                device = torch.device("cuda", index)
                gauge_device = None
            else:
                device = gauge.device
                gauge_device = gauge
        runtime_mass = float(self.mass)
        if abs(1.0 / float(self.kappa) - 8.0 - 2.0 * runtime_mass) > 1e-12 * max(
                1.0, abs(runtime_mass)):
            runtime_mass = 0.5 * (1.0 / float(self.kappa) - 8.0)
        if self.mixed_precision:
            os.environ[
                "KUPL_CLOVER_MIXED" if self.backend == "kupl"
                else "PYQCU_CLOVER_BISTABCG_MIXED"] = "1"
        runtime = QcuRuntime.from_lattice(
            tuple(int(v) for v in local_shape), mass=runtime_mass,
            csw=float(self.csw), atol=float(self.atol),
            dtype=gauge.dtype, device=device, plan=define._SET_PLAN2_,
            max_iter=int(self.max_iter), seed=int(self.seed), grid=grid,
            qcu_module=qcu_module)
        phase_word = int(_tools.encode_boundary_phase(self._pinned_phase()))
        runtime.set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = phase_word

        def _fine_gauge_on_device() -> Any:
            if gauge_device is not None:
                return gauge_device
            return gauge.to(device=device, dtype=gauge.dtype)

        if self.solver != "multigrid":
            gauge_fine = _fine_gauge_on_device()
            gauge_compact = _tools.oooxyzt2poooxyzt(gauge_fine).contiguous()
            ce, cei = runtime.make_clover(
                gauge_compact, with_inverse=True, parity=0)
            co, coi = runtime.make_clover(
                gauge_compact, with_inverse=True, parity=1)
            if gauge_device is None:
                del gauge_fine
            runtime.params[define._SET_PLAN_] = define._SET_PLAN1_
            operator = Operator(
                runtime=runtime, gauge=gauge_compact, parity=1,
                clover=(ce, co, cei, coi))
            self._native_runtime = runtime
            self._native_operator = operator
            self._solver = _NativeMrhsAdapter(
                backend=self.backend, operator=operator, runtime=runtime,
                atol=float(self.atol), max_iter=int(self.max_iter),
                local_shape=local_shape, dtype=gauge.dtype, device=device,
                tools=_tools, Krylov=Krylov, BiCGStabControl=BiCGStabControl,
                torch=torch, define=define)
            return

        from pyqcu._native_mg_assets import (
            build_legacy_assets, fill_set_ptrs, outer_mode_word)
        whole_lat = tuple(int(local_shape[a]) * int(grid[a])
                          for a in range(4))
        distributed = (
            self.backend in ("cuda", "kupl") and self.levels == 2
            and any(int(v) != 1 for v in grid))
        coarse_c64 = (
            self.backend in ("cuda", "kupl")
            and os.environ.get("PYQCU_MG_COARSE_C64") == "1")
        coarse64_runtime = None
        if coarse_c64:
            from pyqcu._native_mg_assets import (
                _check_level_geometry, _native_null_vectors,
                configure_legacy_mg)
            fine_odd = (
                int(local_shape[0]), int(local_shape[1]),
                int(local_shape[2]), int(local_shape[3]) // 2)
            coarse1 = _check_level_geometry(fine_odd, self.mg_grid, 2)[0]
            _coarse_types = None
            if self.backend == "kupl" and self.levels > 2:
                _coarse_types = (
                    [define._LAT_C64_]
                    + [define._LAT_C128_] * (self.levels - 2))
            configure_legacy_mg(
                runtime.params, runtime.argv, define, local_shape,
                self.levels, self.dof, self.mg_grid, self.atol,
                self.restart, self.coarse_max_iter,
                self.coarse_tol_factor,
                coarse_data_type=define._LAT_C64_,
                coarse_data_types=_coarse_types)
            asset_dtype = torch.complex64
            asset_runtime = QcuRuntime.from_lattice(
                tuple(int(v) for v in local_shape), mass=runtime_mass,
                csw=float(self.csw), atol=float(self.atol),
                dtype=asset_dtype, device=device, plan=define._SET_PLAN2_,
                max_iter=int(self.max_iter), seed=int(self.seed), grid=grid,
                qcu_module=qcu_module)
            asset_runtime.set_ptrs[
                define._SET_PTRS_BOUNDARY_PHASE_] = phase_word
            if gauge.device.type == "cpu":
                gauge_c64_cpu = gauge.to(dtype=asset_dtype)
                gauge_c64_compact = _tools.oooxyzt2poooxyzt(
                    gauge_c64_cpu.to(device=device)).contiguous()
            else:
                gauge_c64_compact = _tools.oooxyzt2poooxyzt(
                    gauge.to(device=device, dtype=asset_dtype)).contiguous()
                gauge_c64_cpu = gauge.to(device="cpu", dtype=asset_dtype)
            ace, acei = asset_runtime.make_clover(
                gauge_c64_compact, with_inverse=True, parity=0)
            aco, acoi = asset_runtime.make_clover(
                gauge_c64_compact, with_inverse=True, parity=1)
            asset_fields = (gauge_c64_compact, ace, aco, acei, acoi)
            import gc
            if any(int(v) != 1 for v in grid):
                local_null = _native_null_vectors(
                    asset_runtime, qcu_module, define, fields=asset_fields,
                    fine_odd=fine_odd, coarse=coarse1, dof_parent=12,
                    dof_coarse=int(self.dof[1]), mg_grid=self.mg_grid,
                    nv_iters=self.nv_iters, seed=self.seed,
                    nv_tol=self.nv_tol)
                if self.levels > 2:
                    from pyqcu._native_mg_assets import (
                        _build_kupl_mixed_deep_assets,
                        _build_distributed_deep_cuda_assets,
                        configure_legacy_mg as _configure_mixed_mg)
                    _configure_mixed_mg(
                        asset_runtime.params, asset_runtime.argv, define,
                        local_shape, self.levels, self.dof, self.mg_grid,
                        self.atol, self.restart, self.coarse_max_iter,
                        self.coarse_tol_factor,
                        coarse_data_type=define._LAT_C64_)
                    if self.backend == "kupl":
                        from pyqcu.cuda.multigrid._distributed_legacy import (
                            build_distributed_cuda_assets)
                        device_marker = torch.empty(
                            1, dtype=asset_dtype, device=device)
                        level1_assets = build_distributed_cuda_assets(
                            runtime=runtime, qcu_module=qcu_module,
                            define=define,
                            local_fields=(device_marker,),
                            local_null=local_null,
                            local_gauge_full=gauge_c64_cpu,
                            lattice=whole_lat, grid=grid,
                            local_shape=local_shape, mass=runtime_mass,
                            csw=self.csw, dof=self.dof,
                            mg_grid=self.mg_grid, seed=self.seed,
                            atol=self.atol, restart=self.restart,
                            coarse_max_iter=self.coarse_max_iter,
                            coarse_tol_factor=self.coarse_tol_factor,
                            backend=self.backend)
                        assets = _build_kupl_mixed_deep_assets(
                            level1_assets=level1_assets, runtime=runtime,
                            qcu_module=qcu_module, define=define,
                            local_shape=local_shape, dof=self.dof,
                            mg_grid=self.mg_grid, seed=self.seed,
                            levels=self.levels, nv_iters=self.nv_iters,
                            nv_tol=self.nv_tol, mass=runtime_mass,
                            csw=self.csw, atol=self.atol,
                            restart=self.restart,
                            coarse_max_iter=self.coarse_max_iter,
                            coarse_tol_factor=self.coarse_tol_factor)
                        del local_null, device_marker
                    else:
                        assets = _build_distributed_deep_cuda_assets(
                            runtime=asset_runtime, qcu_module=qcu_module,
                            define=define,
                            local_fields=(gauge_c64_compact,),
                            local_null=local_null,
                            local_gauge_full=gauge_c64_cpu,
                            lattice=whole_lat, grid=grid,
                            local_shape=local_shape, mass=runtime_mass,
                            csw=self.csw, dof=self.dof,
                            mg_grid=self.mg_grid, seed=self.seed,
                            atol=self.atol, restart=self.restart,
                            coarse_max_iter=self.coarse_max_iter,
                            coarse_tol_factor=self.coarse_tol_factor,
                            backend=self.backend, levels=self.levels,
                            nv_iters=self.nv_iters, nv_tol=self.nv_tol)
                    del ace, acei, aco, acoi, asset_fields, asset_runtime
                    gc.collect()
                    if device.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    # The same-size asset Clovers are no longer needed once
                    # the local null vectors exist; release them before the
                    # overlap patch setup allocates its own patch Clover/
                    # workspace buffers.
                    del ace, acei, aco, acoi, asset_fields, asset_runtime
                    gauge_c64_compact = None
                    gc.collect()
                    if device.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    from pyqcu.cuda.multigrid._distributed_legacy import (
                        build_distributed_cuda_assets)
                    device_marker = torch.empty(
                        1, dtype=asset_dtype, device=device)
                    null_holder = [local_null]
                    del local_null
                    assets = build_distributed_cuda_assets(
                        runtime=runtime, qcu_module=qcu_module, define=define,
                        local_fields=(device_marker,), local_null=null_holder,
                        local_gauge_full=gauge_c64_cpu, lattice=whole_lat,
                        grid=grid, local_shape=local_shape, mass=runtime_mass,
                        csw=self.csw, dof=self.dof, mg_grid=self.mg_grid,
                        seed=self.seed, atol=self.atol, restart=self.restart,
                        coarse_max_iter=self.coarse_max_iter,
                        coarse_tol_factor=self.coarse_tol_factor,
                        backend=self.backend)
                    del null_holder, device_marker
            else:
                assets = build_legacy_assets(
                    runtime=runtime, qcu_module=qcu_module, define=define,
                    fields=asset_fields, local_shape=local_shape,
                    levels=self.levels, dof=self.dof, mg_grid=self.mg_grid,
                    nv_iters=self.nv_iters, seed=self.seed,
                    nv_tol=self.nv_tol, atol=self.atol,
                    restart=self.restart,
                    coarse_max_iter=self.coarse_max_iter,
                    coarse_tol_factor=self.coarse_tol_factor,
                    backend=self.backend, mass=runtime_mass, csw=self.csw,
                    full_gauge=gauge_c64_cpu, grid=grid,
                    whole_lat=whole_lat, asset_runtime=asset_runtime,
                    asset_fields=asset_fields,
                    coarse_data_type=define._LAT_C64_)
                del ace, acei, aco, acoi, asset_fields, asset_runtime
            del gauge_c64_cpu, gauge_c64_compact
            gc.collect()
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            gauge_fine = _fine_gauge_on_device()
            gauge_compact = _tools.oooxyzt2poooxyzt(gauge_fine).contiguous()
            ce, cei = runtime.make_clover(
                gauge_compact, with_inverse=True, parity=0)
            co, coi = runtime.make_clover(
                gauge_compact, with_inverse=True, parity=1)
            if gauge_device is None:
                del gauge_fine
            if self.backend == "kupl":
                coarse64_runtime = QcuRuntime.from_lattice(
                    tuple(int(v) for v in local_shape), mass=runtime_mass,
                    csw=float(self.csw), atol=float(self.atol),
                    dtype=torch.complex64, device=device,
                    plan=define._SET_PLAN1_, max_iter=int(self.max_iter),
                    seed=int(self.seed), grid=grid, qcu_module=qcu_module)
                coarse64_runtime.set_ptrs[
                    define._SET_PTRS_BOUNDARY_PHASE_] = phase_word
                qcu_module.applyInitQcu(
                    coarse64_runtime.set_ptrs, coarse64_runtime.params,
                    coarse64_runtime.argv)
        else:
            gauge_fine = _fine_gauge_on_device()
            gauge_compact = _tools.oooxyzt2poooxyzt(gauge_fine).contiguous()
            ce, cei = runtime.make_clover(
                gauge_compact, with_inverse=True, parity=0)
            co, coi = runtime.make_clover(
                gauge_compact, with_inverse=True, parity=1)
            if distributed:
                from pyqcu.cuda.multigrid._distributed_legacy import (
                    build_distributed_cuda_assets)
                from pyqcu._native_mg_assets import (
                    _check_level_geometry, _native_null_vectors,
                    configure_legacy_mg)
                fine_odd = (
                    int(local_shape[0]), int(local_shape[1]),
                    int(local_shape[2]), int(local_shape[3]) // 2)
                coarse1 = _check_level_geometry(
                    fine_odd, self.mg_grid, 2)[0]
                configure_legacy_mg(
                    runtime.params, runtime.argv, define, local_shape,
                    self.levels, self.dof, self.mg_grid, self.atol,
                    self.restart, self.coarse_max_iter,
                    self.coarse_tol_factor)
                local_null = _native_null_vectors(
                    runtime, qcu_module, define,
                    fields=(gauge_compact, ce, co, cei, coi),
                    fine_odd=fine_odd, coarse=coarse1, dof_parent=12,
                    dof_coarse=int(self.dof[1]), mg_grid=self.mg_grid,
                    nv_iters=self.nv_iters, seed=self.seed,
                    nv_tol=self.nv_tol)
                # Release the rank-local Clover terms while the overlap-patch
                # builder runs, then rebuild them for the solve phase.
                del ce, co, cei, coi
                import gc
                gc.collect()
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                assets = build_distributed_cuda_assets(
                    runtime=runtime, qcu_module=qcu_module, define=define,
                    local_fields=(gauge_compact,), local_null=local_null,
                    local_gauge_full=gauge_fine, lattice=whole_lat,
                    grid=grid, local_shape=local_shape, mass=runtime_mass,
                    csw=self.csw, dof=self.dof, mg_grid=self.mg_grid,
                    seed=self.seed, atol=self.atol, restart=self.restart,
                    coarse_max_iter=self.coarse_max_iter,
                    coarse_tol_factor=self.coarse_tol_factor,
                    backend=self.backend)
                ce, cei = runtime.make_clover(
                    gauge_compact, with_inverse=True, parity=0)
                co, coi = runtime.make_clover(
                    gauge_compact, with_inverse=True, parity=1)
            else:
                assets = build_legacy_assets(
                    runtime=runtime, qcu_module=qcu_module, define=define,
                    fields=(gauge_compact, ce, co, cei, coi),
                    local_shape=local_shape, levels=self.levels,
                    dof=self.dof, mg_grid=self.mg_grid,
                    nv_iters=self.nv_iters, seed=self.seed,
                    nv_tol=self.nv_tol, atol=self.atol,
                    restart=self.restart,
                    coarse_max_iter=self.coarse_max_iter,
                    coarse_tol_factor=self.coarse_tol_factor,
                    backend=self.backend, mass=runtime_mass, csw=self.csw,
                    full_gauge=gauge_fine, grid=grid, whole_lat=whole_lat)
            if gauge_device is None:
                del gauge_fine
        mu_post = 20 if self.mu_post is None else int(self.mu_post)
        runtime.params[define._MG_USE_OUTER_MODE_] = outer_mode_word(
            define, outer=self.outer, smoother=self.smoother,
            mu_post=mu_post, backend=self.backend)
        runtime.params[define._MG_MU_PRE_] = (
            -1 if self.mu_pre is None or int(self.mu_pre) <= 0
            else int(self.mu_pre))
        fill_set_ptrs(runtime, assets)
        if self.backend == "kupl":
            from pyqcu.kupl import define as _kupl_define
            runtime.set_ptrs[_kupl_define._SET_PTRS_LEGACY_LAYOUT_] = (
                _kupl_define._LEGACY_LAYOUT_ODD_SCHUR_)
            if coarse64_runtime is not None:
                runtime.set_ptrs[
                    _kupl_define._SET_PTRS_COARSE64_SET_PTRS_] = int(
                        coarse64_runtime.set_ptrs.data_ptr())
                runtime.set_ptrs[
                    _kupl_define._SET_PTRS_COARSE64_PARAMS_] = int(
                        coarse64_runtime.params.data_ptr())
                runtime.set_ptrs[
                    _kupl_define._SET_PTRS_COARSE64_HNN_] = int(
                        assets[1][0].data_ptr())
                runtime.set_ptrs[
                    _kupl_define._SET_PTRS_COARSE64_HDG_] = int(
                        assets[2][0].data_ptr())
                runtime.set_ptrs[
                    _kupl_define._SET_PTRS_COARSE64_SIT_] = int(
                        assets[3][0].data_ptr())
        runtime.params[define._SET_PLAN_] = define._SET_PLAN1_
        runtime.params[define._PARITY_] = 0
        self._native_runtime = runtime
        self._native_operator = None
        self._solver = _NativeMrhsMultigridAdapter(
            backend=self.backend, runtime=runtime,
            qcu_module=qcu_module, define=define,
            gauge_compact=gauge_compact, clover=(ce, co, cei, coi),
            assets=assets, levels=self.levels, atol=float(self.atol),
            max_iter=int(self.max_iter), local_shape=local_shape,
            dtype=gauge.dtype, device=device, tools=_tools,
            torch=torch)
        if coarse64_runtime is not None:
            self._solver._coarse64_runtime = coarse64_runtime
        return

    # ------------------------------------------------------------------
    # Optional solver autotuning on the active shared hierarchy
    # ------------------------------------------------------------------
    def tune_solver(self, source: Any, *, repeat: int = 1,
                    budget: float = 600.0, cache: Any = None,
                    use_cache: bool = True,
                    log: Any = None) -> dict[str, Any]:
        """Tune outer/mu_pre/mu_post with real solves on the active hierarchy.

        Mirrors the production ``--tune-solver`` candidate set (11 arms,
        first arm fgmres-mu20) and stores the winner in the ``TuneCache``
        JSON/profile/record files.  The winning configuration is applied to
        this instance (and reported by :attr:`last_report` rows).  Native
        Legacy-MG per-source iterations/residuals are parsed from the C++
        ``clover_multigrid.log`` delta, so tuning samples carry independent
        evidence too.
        """
        if not self._initialized or self._solver is None:
            raise RuntimeError("init() must be called before tune_solver()")
        if (self.solver != "multigrid" or self.backend != "cuda"
                or not isinstance(self._solver, _NativeMrhsMultigridAdapter)):
            raise NotImplementedError(
                "tune_solver requires the native CUDA Legacy-MG adapter")
        _require_tensor(source, "source")
        import pyqcu.tools.tune as _tune
        from pyqcu._native_mg_assets import outer_mode_word
        adapter = self._solver
        runtime = adapter.runtime
        define = adapter.define
        torch = _torch_module()
        candidates = [
            ("fgmres-mu20", {"outer": "fgmres", "mu_post": 20, "mu_pre": 0}),
            ("fgmres-mu35", {"outer": "fgmres", "mu_post": 35, "mu_pre": 0}),
            ("fgmres-mu24", {"outer": "fgmres", "mu_post": 24, "mu_pre": 0}),
            ("fgmres-mu16", {"outer": "fgmres", "mu_post": 16, "mu_pre": 0}),
            ("fgmres-mu10", {"outer": "fgmres", "mu_post": 10, "mu_pre": 0}),
            ("fgmres-mu8", {"outer": "fgmres", "mu_post": 8, "mu_pre": 0}),
            ("fgmres-mu6", {"outer": "fgmres", "mu_post": 6, "mu_pre": 0}),
            ("fgmres-mu6-pre4",
             {"outer": "fgmres", "mu_post": 6, "mu_pre": 4}),
            ("fgmres-mu8-pre4",
             {"outer": "fgmres", "mu_post": 8, "mu_pre": 4}),
            ("fgmres-mu0", {"outer": "fgmres", "mu_post": 0, "mu_pre": 0}),
            ("bicgstab", {"outer": "bicgstab", "mu_post": 0, "mu_pre": 0}),
        ]

        def _apply(config: dict[str, Any]) -> None:
            outer = str(config["outer"])
            mu_post = int(config.get("mu_post", 0))
            mu_pre = int(config.get("mu_pre", 0))
            runtime.params[define._MG_USE_OUTER_MODE_] = outer_mode_word(
                define, outer=outer, smoother=self.smoother,
                mu_post=mu_post, backend=self.backend)
            runtime.params[define._MG_MU_PRE_] = mu_pre if mu_pre > 0 else -1

        comm = getattr(adapter, "_comm", None)

        def _measure(config: dict[str, Any]) -> dict[str, Any]:
            _apply(config)
            if comm is not None:
                comm.Barrier()
            started = perf_counter()
            adapter.solve(source)
            local_seconds = perf_counter() - started
            if comm is not None:
                from mpi4py import MPI as _MPI
                seconds = float(comm.allreduce(local_seconds, op=_MPI.MAX))
            else:
                seconds = float(local_seconds)
            verify = getattr(adapter, "verify_solution", None)
            report = (verify(tolerance=max(self.atol, self.acceptance_atol))
                      if verify is not None else adapter.last_solve_report)
            if (report.get("iterations") is None
                    or report.get("relative_residual") is None):
                raise RuntimeError(
                    "tuning candidate produced no native log evidence: "
                    f"{report}")
            if int(report.get("preconditioner_gate_events") or 0) != 0:
                raise RuntimeError(
                    "tuning candidate tripped the MG residual gate: "
                    f"{report}")
            if float(report["relative_residual"]) > max(self.atol,
                                                        self.acceptance_atol):
                raise RuntimeError(
                    "tuning candidate exceeded acceptance tolerance: "
                    f"{report}")
            return {
                "solve_seconds": seconds,
                "iterations": report.get("iterations"),
                "relative_residual": report.get("relative_residual"),
                "preconditioner_gate_events": report.get(
                    "preconditioner_gate_events"),
            }

        device_name = "cpu"
        tune_device = getattr(adapter, "device", self.device)
        if tune_device.type == "cuda" and torch.cuda.is_available():
            device_name = str(torch.cuda.get_device_name(tune_device))
        key = _tune.TuneKey(
            backend=self.backend,
            operation="clover-solve",
            geometry=("lat" + "x".join(str(int(v)) for v in self.whole_lat_size)
                      + "_grid" + "x".join(str(int(v)) for v in self.grid_size)),
            dtype=str(self.dtype).replace("torch.", ""),
            device=device_name,
            aux=("mass=%.10g;csw=%.10g;levels=%d;dof=%s;mg_grid=%s;"
                 "nv_iters=%d;coarse_c64=%d;fine64=%d;smoother=%s") % (
                     float(self.mass), float(self.csw), int(self.levels),
                     ",".join(str(int(v)) for v in self.dof),
                     "x".join(str(int(v)) for v in self.mg_grid),
                     int(self.nv_iters),
                     int(os.environ.get("PYQCU_MG_COARSE_C64") == "1"),
                     int(os.environ.get("PYQCU_MG_FINE64") == "1"),
                     str(self.smoother)),
        )
        cache_path = (Path(cache).expanduser() if cache is not None
                      else _tune.default_cache_path())
        is_rank0 = (comm is None or int(comm.Get_rank()) == 0)
        tune_cache = _tune.TuneCache(cache_path, save_enabled=is_rank0)
        if not use_cache:
            # Force a fresh sweep while still persisting the new winner row
            # on rank 0 (search only stores results when cache lookup is on).
            tune_cache.rows.pop(key.row_id(), None)
        result = _tune.search(
            key, candidates, _measure, repeat=int(repeat),
            budget=float(budget), cache=tune_cache,
            use_cache=True, log=log)
        best = dict(result.best_config)
        _apply(best)
        self.outer = str(best.get("outer", self.outer))
        self.mu_pre = int(best.get("mu_pre", 0))
        self.mu_post = int(best.get("mu_post", 0))
        payload = result.as_dict()
        payload["cache_path"] = str(cache_path)
        self._last_tune_result = payload
        if bool(self.mrhs_verbose) and is_rank0:
            print(
                "PYQCU::MRHS::TUNE:"
                f"\n best={result.best_label} seconds={result.best_seconds}"
                f" cached={result.cached} searched={result.searched}",
                flush=True)
        return payload

    # ------------------------------------------------------------------
    # Stage 3: run
    # ------------------------------------------------------------------
    def _solve_one(self, source: Any, output: Any, *, batch_index: int,
                   source_index: int) -> dict[str, Any]:
        started = perf_counter()
        solution = self._solver.solve(source)
        seconds = perf_counter() - started
        if tuple(int(v) for v in solution.shape) != tuple(
                int(v) for v in output.shape):
            raise RuntimeError(
                f"mrhs solve returned shape {tuple(solution.shape)}, expected "
                f"{tuple(output.shape)}")
        # Write the result into the caller's preallocated output tensor.  This
        # is the only tensor update; the caller's input tensor is untouched.
        output.copy_(solution)
        verify = getattr(self._solver, "verify_solution", None)
        if verify is not None:
            report = verify(tolerance=self.acceptance_atol) or {}
        else:
            report = getattr(self._solver, "last_solve_report", None) or {}
        relative = report.get("full_relative_residual")
        if relative is None:
            relative = report.get("native_relative_residual")
        if relative is None:
            samples = report.get("iteration_samples")
            if isinstance(samples, list) and samples:
                relative = samples[-1].get("relative_residual")
        if relative is None:
            history = report.get("convergence_history")
            if isinstance(history, list) and history:
                history_value = history[-1]
                if isinstance(history_value, (int, float)):
                    relative = float(history_value)
        row: dict[str, Any] = {
            "source_index": int(source_index),
            "batch_index": int(batch_index),
            "seconds": float(seconds),
            "iterations": report.get("iterations"),
            "vcycles": report.get("vcycles"),
            "relative_residual": relative,
            "independent_relative_residual": report.get(
                "independent_relative_residual"),
            "native_full_relative_residual": report.get(
                "native_full_relative_residual"),
            "residual_source": report.get("residual_source"),
            "converged": report.get("converged"),
            "preconditioner_gate_events": report.get(
                "preconditioner_gate_events"),
            "stop_reason": report.get("stop_reason"),
            "native_residual": report.get("native_residual"),
        }
        return row

    def run(self) -> Any:
        """Solve current ``local_fermion_in_list_in_SCxyzt`` into output list.

        Reads both list attributes fresh so callers may replace them after
        ``init()`` without rebuilding the hierarchy.  Returns the current
        output list (solutions are written in place).
        """
        if not self._initialized or self._solver is None:
            raise RuntimeError("init() must be called before run()")
        inputs, outputs, _local_shape, _grid = self._validate_current_fields(
            label="run")
        pinned = os.environ.get("PYQCU_PROCESS_GRID", "")
        try:
            pinned_grid = tuple(int(value) for value in pinned.split(","))
        except ValueError:
            pinned_grid = ()
        if pinned_grid != tuple(_grid):
            raise RuntimeError(
                "PYQCU_PROCESS_GRID changed after init(); the Torch "
                "operator/hierarchy is tied to the grid given to give()")
        if self.local_gauge_in_CCDxyzt is not self._init_gauge_ref:
            raise RuntimeError(
                "local_gauge_in_CCDxyzt changed after init(); call end() and "
                "give() again (the hierarchy is tied to the gauge identity)")
        batch = int(self.mrhs_batch)
        count = len(inputs)
        batch_count = (count + batch - 1) // batch
        batch_sizes = [
            min(batch, count - index * batch)
            for index in range(batch_count)
        ]
        started = perf_counter()
        rows: list[dict[str, Any]] = []
        begin_batch = getattr(self._solver, "begin_batch", None)
        end_batch = getattr(self._solver, "end_batch", None)
        if batch == 1:
            # Explicit rollback: one ordinary single-source solve per item,
            # each with its own runtime transaction (no grouping).
            mode = "single_source_fallback"
            for index in range(count):
                rows.append(self._solve_one(
                    inputs[index], outputs[index], batch_index=index,
                    source_index=index))
        else:
            mode = "mrhs_shared_setup"
            fused_available = getattr(
                self._solver, "fused_batch_available", None)
            use_fused = bool(fused_available is not None
                             and fused_available())
            for batch_index in range(batch_count):
                begin = batch_index * batch
                end = min(begin + batch, count)
                if begin_batch is not None:
                    begin_batch(grouped=True)
                try:
                    if use_fused:
                        batch_rows = self._solver.solve_batch(
                            inputs[begin:end], outputs[begin:end],
                            source_indices=list(range(begin, end)),
                            batch_index=batch_index,
                            tolerance=self.acceptance_atol)
                        for row in batch_rows:
                            if tuple(int(v) for v in outputs[
                                    row["source_index"]].shape) != tuple(
                                    int(v) for v in inputs[
                                    row["source_index"]].shape):
                                raise RuntimeError(
                                    "fused batch solve output shape mismatch")
                        rows.extend(batch_rows)
                    else:
                        for index in range(begin, end):
                            rows.append(self._solve_one(
                                inputs[index], outputs[index],
                                batch_index=batch_index, source_index=index))
                finally:
                    if end_batch is not None:
                        end_batch()
        elapsed = perf_counter() - started
        self._last_run_seconds = elapsed
        fused_used = any(bool(row.get("fused_multi_rhs_kernel"))
                         for row in rows)
        native_used = any(
            bool(row.get("native_multi_rhs_kernel",
                         row.get("fused_multi_rhs_kernel")))
            for row in rows)
        fused_widths = [int(row.get("fused_rhs_width") or 0)
                        for row in rows if row.get("fused_rhs_width")]
        row_granularities = [
            str(row.get("batch_kernel_granularity")) for row in rows
            if row.get("batch_kernel_granularity")]
        fused_scopes = []
        for row in rows:
            scope = (row.get("fused_multi_rhs_scope")
                     or row.get("native_multi_rhs_scope"))
            if scope and scope not in fused_scopes:
                fused_scopes.append(scope)
        row_solvers = [row.get("native_group_solver") for row in rows
                       if row.get("native_group_solver")]
        if hasattr(self._solver, "_group_solver_used"):
            native_group_solver = (
                ("persistent_LatticeCloverMultigrid_fused_batch"
                 if fused_used else "persistent_LatticeCloverMultigrid")
                if (fused_used or getattr(
                    self._solver, "_group_solver_used", False))
                else "per_call_applyCloverMultigridQcu")
        elif row_solvers:
            native_group_solver = row_solvers[-1]
        else:
            native_group_solver = None
        self._last_report = {
            "backend": self.backend,
            "mode": mode,
            "mrhs_batch": batch,
            "batch_count": batch_count,
            "batch_sizes": batch_sizes,
            "source_count": count,
            "batch_grouping": ("shared_qcu_session_per_group" if batch > 1
                               else "independent_single_source_transactions"),
            "fused_multi_rhs_kernel": bool(fused_used),
            "native_multi_rhs_kernel": bool(native_used),
            "batch_kernel_granularity": (
                row_granularities[-1] if row_granularities else
                ("fused_multi_rhs_kernel" if fused_used
                 else "per_source_single_rhs")),
            "fused_multi_rhs_scope": (
                ";".join(fused_scopes) if fused_used and fused_scopes
                else None),
            "native_multi_rhs_scope": (
                ";".join(fused_scopes) if native_used and fused_scopes
                else None),
            "native_rhs_tile": (max(fused_widths) if fused_widths else None),
            "native_group_solver": native_group_solver,
            "seconds": float(elapsed),
            "sources": rows,
        }
        if bool(self.mrhs_verbose):
            print(
                "PYQCU::MRHS::RUN:\n"
                f" mode={mode} mrhs_batch={batch} batches={batch_count} "
                f"sources={count} seconds={elapsed:.3f}",
                flush=True)
        return self.local_fermion_out_list_in_SCxyzt

    # ------------------------------------------------------------------
    # Stage 4: end
    # ------------------------------------------------------------------
    def end(self) -> None:
        """Release solver/intermediate resources; never free given inputs."""
        if self._solver is not None:
            try:
                close = getattr(self._solver, "close", None)
                if close is not None:
                    close()
                else:
                    end = getattr(self._solver, "end", None)
                    if end is not None:
                        end()
            finally:
                self._solver = None
                self._clover_term = None
                self._init_gauge_ref = None
                self._gauge_id = None
                self._initialized = False
                self._ended = True
        elif self._given:
            self._initialized = False
            self._ended = True
        # Deliberately do NOT clear/mutate:
        #   self.local_fermion_in_list_in_SCxyzt
        #   self.local_fermion_out_list_in_SCxyzt
        #   self.local_gauge_in_CCDxyzt
        # Those objects belong to the caller.
        if bool(getattr(self, "mrhs_verbose", False)):
            print("PYQCU::MRHS::END:\n intermediate solver resources released",
                  flush=True)

    @property
    def initialized(self) -> bool:
        return bool(self._initialized)

    @property
    def last_report(self) -> dict[str, Any] | None:
        return self._last_report

    @property
    def last_run_seconds(self) -> float | None:
        return self._last_run_seconds

    def __enter__(self) -> "mrhs":
        return self.init()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.end()


# CamelCase alias for callers that prefer project type naming.
MRHS = mrhs
# Alias used by the paired production facades (dirac_mrhs/
# dirac_matvec and laplace_eigen/laplace_matvec).
dirac_mrhs = mrhs
