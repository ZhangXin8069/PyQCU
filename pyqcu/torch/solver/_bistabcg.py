"""BiCGStab for a general non-Hermitian Torch operator.

``bistabcg`` iterates until the recurrence residual satisfies
``max(rtol*||b||, atol)`` and returns the solution; ``history`` optionally
collects the residual norms.  The solver never claims a true residual: the
caller must recompute ``||D x - b|| / ||b||`` with the final-precision
operator.  A lucky breakdown is reported, not masked; ``x0`` is an optional
warm start.
"""
# BACKEND-DIVERGENCE (CUDA-qcu / KUPL-qcu, 2026-12-18):
# Torch `bistabcg` 是**通用、矩阵自由**的 BiCGStab（对传入的 matvec，可以是全
# Dirac、Schur 或粗算子）；CUDA/KUPL 的 standalone Clover BiCGStab 是写死的
# 奇偶 Schur 原生求解器，细节不同。若同一题上迭代数/残差轨迹对不上，先对齐：
#   1. 初值：Torch 默认 `_torch.randn_like(b)`（全局 RNG，未显式 seed 时不可复现；
#      `bistabcg_history` 用零初值）。CUDA 原生 standalone Clover BiCGStab
#      cold start 置零（lattice_clover_bistabcg.h `_run_init`，对标 QUDA
#      use_init_guess=NO；`_MG_USE_INIT_GUESS_` 时 x0 预填于 fermion_out 奇半）；
#      CUDA Wilson BiCGStab 使用固定 seed=23333 随机初值
#      （lattice_wilson_bistabcg.h:130）；KUPL 冷启动置零（solve_clover）。
#      要复现原生轨迹请传 x0=zeros；要比较迭代数请用相同 tolerance 并在同一端
#      重跑，不能直接搬 Torch 迭代数。
#   2. 停机检查：Torch 每次迭代用 `norm(r)` 判 `_tol`（if_rtol=False 时是绝对
#      容差！调用者通常要传 if_rtol=True 才等价于原生相对容差）；CUDA 单 rank
#      每 2 迭代查一次 `dot(r,r)`、多 rank 用**上一轮**残差判停（一迭代滞后，
#      `convergence_chunk=2`）；KUPL 每轮做 `global_norm_and_dot(rhat, r)`，
#      并容忍递推残差 max(rel_tol,4ε)‖b‖。
#   3. 真残差：Torch 求解器内从不重算真残差（文档要求调用方重算）；KUPL 循环
#      后强制完整真残差复查，超容差直接 throw；CUDA solver 内不做，靠驱动/verify。
#   4. breakdown：Torch 在 |rho|<1e-30 / |<rhat,v>|<1e-30 / |<t,t>|<1e-30 时
#      抛 RuntimeError（仅当 t 消失且 ||s||<tol 时作为 lucky breakdown 返回）；
#      KUPL 不收敛/breakdown 抛错；CUDA 有自己的 restart/回退。
#   5. 混合精度不在这里：Torch 侧为 `_mixed_bistabcg.py`；CUDA G40 / KUPL
#      `*_CLOVER_MIXED=1` 是各自原生实现（chunk/interval/delta 不同）。
# 结论：跨端只比较**独立真残差**与解向量差（同一 tolerance、同一最终精度算符）；
# 不要把原始迭代数当等价，也不要因为迭代数不同就认定算法实现有 bug。
import torch
from time import perf_counter
from typing import Callable, Optional, List
from pyqcu import tools
from pyqcu.torch.tools import norm_many, vdot_many
import pyqcu.cann as _torch


def bistabcg(b: torch.Tensor, matvec: Callable[[torch.Tensor], torch.Tensor], tol: float = 1e-6, max_iter: int = 1000, x0:  Optional[torch.Tensor] = None, if_rtol: bool = False, verbose: bool = True, history: Optional[List[float]] = None) -> torch.Tensor:
    # BACKEND-DIVERGENCE (initial guess): default is random like CUDA's seed=23333
    # start, but Torch uses the unseeded global RNG; pass x0 explicitly (zeros for
    # KUPL-like cold start, or a seeded generator result) for reproducible tests.
    x = x0.clone() if x0 is not None else _torch.randn_like(b)
    r = b - matvec(x)
    r_norm, b_norm = norm_many((r, b))
    if history is not None:
        history.append(float(r_norm))
    if if_rtol:
        _tol = b_norm*tol
    else:
        _tol = tol
    # BACKEND-DIVERGENCE (tolerance / stopping): if_rtol defaults to False here
    # (absolute tolerance), while native CUDA/KUPL solver tolerances are relative
    # to ||b||.  Callers comparing against native runs must pass if_rtol=True.
    # Torch checks this recurrence residual every iteration; CUDA single-rank checks
    # every 2 iterations and multi-rank uses the previous-iteration residual; KUPL
    # reduces (rhat,r) every iteration and additionally enforces a full true-
    # residual check after the loop.  Never compare raw iteration counts alone.
    if verbose:
        print(f"PYQCU::SOLVER::BISTABCG:\n Norm of b:{b_norm}")
        print(f"PYQCU::SOLVER::BISTABCG:\n Norm of r:{r_norm}")
        print(f"PYQCU::SOLVER::BISTABCG:\n Norm of x0:{tools.norm(x)}")
    if r_norm < _tol:
        print("PYQCU::SOLVER::BISTABCG:\n x0 is just right!")
        return x
    r_tilde = r.clone()
    p = torch.zeros_like(b)
    v = torch.zeros_like(b)
    s = torch.zeros_like(b)
    t = torch.zeros_like(b)
    rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    start_time = perf_counter()
    # BUGFIX 2026-07-28: always track iter_times to avoid ZeroDivisionError when verbose=False
    iter_times = []
    for i in range(max_iter):
        iter_start_time = perf_counter()
        # BUGFIX 2026-07-28 R2: BiCGStab breakdown detection.
        # rho ≈ 0 means r_tilde ⟂ r (method has lost orthogonality).
        # vdot(r_tilde, v) ≈ 0 is a pivot breakdown (division by zero).
        # vdot(t, t) ≈ 0 means t ≈ 0 (rare lucky breakdown, or stagnation).
        rho = tools.vdot(r_tilde, r)
        if abs(rho) < 1e-30:
            raise RuntimeError(
                f"BiCGStab breakdown at iter {i}: rho ≈ 0 "
                f"(r_tilde orthogonal to r). The method cannot continue.")
        beta = (rho / rho_prev) * (alpha / omega)
        rho_prev = rho
        p = r + beta * (p - omega * v)
        v = matvec(p)
        rtv = tools.vdot(r_tilde, v)
        if abs(rtv) < 1e-30:
            raise RuntimeError(
                f"BiCGStab breakdown at iter {i}: vdot(r_tilde, v) ≈ 0 "
                f"(pivot breakdown). The method cannot continue.")
        alpha = rho / rtv
        s = r - alpha * v
        t = matvec(s)
        tts, ts = vdot_many(((t, t), (t, s)))
        if abs(tts) < 1e-30:
            # Lucky breakdown: t = A*s has vanished.  When the shadow residual
            # s is already at or below the target this is convergence, not a
            # failure -- the x + alpha*p update is the solution.  This fires
            # for warm-started solves whose start residual sits just above the
            # target and whose first BiCGStab step overshoots to machine
            # precision; the old unconditional raise turned a converged solve
            # into an exception.
            # BACKEND-DIVERGENCE (breakdown): Torch raises RuntimeError here
            # (unless ||s|| < tol); native CUDA/KUPL breakdown/restart handling
            # differs (KUPL throws; CUDA may restart or return status).  A Torch
            # exception is not evidence of a different operator or bad gauge.
            s_norm = tools.norm(s)
            if s_norm < _tol:
                x = x + alpha * p
                r = s
                r_norm = s_norm
                if history is not None:
                    history.append(float(r_norm))
                if verbose:
                    print(
                        f"PYQCU::SOLVER::BISTABCG:\n Lucky breakdown at "
                        f"iteration {i} with residual {r_norm:.6e}")
                break
            raise RuntimeError(
                f"BiCGStab breakdown at iter {i}: vdot(t, t) ≈ 0 "
                f"(t is zero or near-zero). The method cannot continue.")
        omega = ts / tts
        x = x + alpha * p + omega * s
        r = s - omega * t
        r_norm = tools.norm(r)
        iter_time = perf_counter() - iter_start_time
        iter_times.append(iter_time)
        if history is not None:
            history.append(float(r_norm))
        if verbose:
            # print(f"alpha,beta,omega:{alpha,beta,omega}\n")
            print(
                f"PYQCU::SOLVER::BISTABCG:\n Iteration {i}: Residual = {r_norm:.6e}, Time = {iter_time:.6f} s")
        if r_norm < _tol:
            if verbose:
                print(
                    f"PYQCU::SOLVER::BISTABCG:\n Converged at iteration {i} with residual {r_norm:.6e}")
            break
    else:
        if verbose:
            print("PYQCU::SOLVER::BISTABCG:\n Warning: Maximum iterations reached, may not have converged")
    total_time = perf_counter() - start_time
    # BUGFIX 2026-07-28: guard against empty iter_times and only print stats when verbose
    if verbose and len(iter_times) > 0:
        avg_iter_time = sum(iter_times) / len(iter_times)
        print(f"PYQCU::SOLVER::BISTABCG:\n Performance Statistics:")
        print(f"PYQCU::SOLVER::BISTABCG:\n Total iterations: {len(iter_times)}")
        print(f"PYQCU::SOLVER::BISTABCG:\n Total time: {total_time:.6f} seconds")
        print(
            f"PYQCU::SOLVER::BISTABCG:\n Average time per iteration: {avg_iter_time:.6f} s")
        print(f"PYQCU::SOLVER::BISTABCG:\n Final residual: {r_norm:.2e}")
    return x


def bistabcg_history(b: torch.Tensor, matvec: Callable[[torch.Tensor], torch.Tensor], tol: float = 1e-6, max_iter: int = 2000, if_rtol: bool = False) -> List[float]:
    """零初始解复现 BiCGStab 逐迭代残差历史（返回 [||r0||, ||r1||, ...]）。

    整合自 logs/dev78_2/main.py::_bistabcg_history 与
    pyqcu/testing/qcu/multigrid/legacy/reference_benchmark.py::bistabcg_history
    （legacy 套件已于 2026-10-15 删除）：
    用于给只输出收敛点的 C++ 求解路径补参考收敛曲线（同一 matvec、
    同一 BiCGStab 算法在 torch 上数学等价复现，零 C++ 改动）。
    breakdown 时打印提示并返回已收集的部分历史（不抛异常，画图友好）。
    """
    hist: List[float] = []
    try:
        bistabcg(b, matvec, tol=tol, max_iter=max_iter,
                 x0=_torch.zeros_like(b), if_rtol=if_rtol,
                 verbose=False, history=hist)
    except RuntimeError as e:
        print(f"PYQCU::SOLVER::BISTABCG_HISTORY:\n breakdown: partial history returned ({e})")
    return hist
