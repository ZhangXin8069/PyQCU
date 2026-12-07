"""Distributed 3D-Laplacian eigenpairs for the native (KUPL/CUDA) operator.

``_laplacian_eigen.laplacian_eigenpairs`` drives the *reference* (torch)
operator and only supports several ranks in **replicated** mode; its
``tr_lanczos`` mixes local H columns with a global ``beta``, which is not a
valid domain-decomposed Lanczos.  The native Laplacian is genuinely
domain-decomposed (``applyLaplacianQcu`` exchanges halos), so every inner
product in the Lanczos must be a global MPI reduction.

This module implements that driver:

* vectors are the rank-local slabs the native operator expects;
* ``alpha``/``beta``, re-orthogonalization coefficients and the true
  residuals are global reductions;
* Ritz pairs come from ``numpy.linalg.eigh`` of the real symmetric
  tridiagonal matrix (all ranks compute it from identical coefficients);
* the returned vectors are the rank-local slabs — the caller gathers them if
  a global vector is needed.

It intentionally does **not** reuse ``tr_lanczos``: that module is shared with
the replicated reference path and its local-H/global-beta split is documented
as unfixable there.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
from mpi4py import MPI

import pyqcu.cann as _torch


def _comm_of(comm: Any = None) -> Any:
    return MPI.COMM_WORLD if comm is None else comm


def _global_dot(comm: Any, a: Any, b: Any) -> complex:
    local = complex((a.conj() * b).sum().item())
    return complex(comm.allreduce(local, op=MPI.SUM))


def _global_norm(comm: Any, a: Any) -> float:
    local = float((a.conj() * a).real.sum().item())
    return math.sqrt(max(0.0, float(comm.allreduce(local, op=MPI.SUM))))


def _global_norm_of(comm: Any, a: Any) -> float:
    return _global_norm(comm, a)


def _tridiagonal(alphas: Sequence[float], betas: Sequence[float]) -> np.ndarray:
    size = len(alphas)
    matrix = np.diag(np.asarray(alphas, dtype=np.float64))
    for index in range(size - 1):
        matrix[index, index + 1] = betas[index]
        matrix[index + 1, index] = betas[index]
    return matrix


def laplacian_eigenpairs_mpi(
    *,
    backend: str,
    gauge: Any,
    lattice: Sequence[int],
    grid: Sequence[int],
    n_conv: int = 6,
    ncv: int = 60,
    tol: float = 1e-8,
    atol: float = 1e-8,
    dtype: Any = None,
    device: Any = None,
    v0: Any = None,
    seed: Optional[int] = None,
    comm: Any = None,
    verbose: bool = False,
):
    """Return ``(evals, evecs, info)`` for the domain-decomposed Laplacian.

    Args:
        backend: ``"kupl"`` or ``"cuda"``.
        gauge: the **local** gauge slab ``[3,3,3,lx,ly,lz]`` (U=I is the
            free Laplacian).
        lattice: the **global** ``[Lx,Ly,Lz]``.
        grid: the 4D process grid used by the native operator; ``grid[3]``
            must be 1.  ``grid[i]`` must divide ``lattice[i]``.
        n_conv / ncv: sought Ritz pairs / Lanczos steps.
        tol / atol: acceptance is ``residual <= max(tol*|lambda|, atol)``.
        v0: optional local start vector; otherwise a seeded random one.
        seed: seed for the random start (ignored when ``v0`` is given).
        comm: MPI communicator used for the Lanczos reductions.  The native
            Laplacian itself derives its process grid from
            ``MPI.COMM_WORLD`` (``pyqcu.torch.tools._laplacian``), so the
            current implementation supports ``MPI.COMM_WORLD`` only; a
            sub-communicator raises the grid/size mismatch there.
    """
    from pyqcu.torch.tools._laplacian import laplacian_matvec

    comm = _comm_of(comm)
    grid = tuple(int(value) for value in grid)
    if len(grid) == 3:
        grid = (grid[0], grid[1], grid[2], 1)
    if len(grid) != 4 or int(grid[3]) != 1:
        raise ValueError(f"grid must be 3D with grid[3]==1, got {grid}")
    lattice = tuple(int(value) for value in lattice)
    if len(lattice) != 3:
        raise ValueError(f"lattice must be [Lx,Ly,Lz], got {lattice}")
    if any(lattice[axis] % grid[axis] for axis in range(3)):
        raise ValueError(f"grid {grid} does not divide lattice {lattice}")
    if int(n_conv) <= 0 or int(ncv) <= 0:
        raise ValueError("n_conv and ncv must be positive")
    if int(ncv) < int(n_conv):
        raise ValueError("ncv must be at least n_conv")
    if int(np.prod(grid)) != int(comm.Get_size()):
        raise ValueError(
            f"grid {grid} product does not match communicator size {comm.Get_size()}")

    local = tuple(lattice[axis] // grid[axis] for axis in range(3))

    def matvec(vector: Any) -> Any:
        return laplacian_matvec(
            vector, backend=backend, gauge=gauge, grid=grid, dtype=dtype)

    if v0 is None:
        # The cann layer's randn takes no generator; a numpy RNG keeps the
        # start reproducible per rank without touching the global torch RNG.
        rng = np.random.default_rng(
            None if seed is None else int(seed) + int(comm.Get_rank()) * 7919)
        flat = rng.standard_normal((3, *local)).astype(np.complex128)
        start = (_torch.tensor(flat) if dtype is None
                 else _torch.tensor(flat, dtype=dtype))
        if device is not None:
            start = start.to(device)
    else:
        start = v0

    norm0 = _global_norm(comm, start)
    if norm0 <= 0.0:
        raise RuntimeError("zero Lanczos start vector")
    vectors = [start / norm0]
    alphas: list[float] = []
    betas: list[float] = []

    w = matvec(vectors[0])
    for step in range(int(ncv)):
        if step > 0:
            w = w - betas[step - 1] * vectors[step - 1]
        alpha = _global_dot(comm, vectors[step], w).real
        w = w - alpha * vectors[step]
        # Full re-orthogonalization (two passes: classical Gram-Schmidt twice).
        for _ in range(2):
            for basis in vectors:
                coefficient = _global_dot(comm, basis, w)
                w = w - coefficient * basis
        beta = _global_norm(comm, w)
        alphas.append(float(alpha))
        betas.append(float(beta))
        if verbose:
            print(
                f"PYQCU::SOLVER::LAPLACIENEIGENMPI:\n step={step} "
                f"alpha={alpha:.6e} beta={beta:.3e}",
                flush=True,
            )
        if beta <= 1e-14 or step == int(ncv) - 1:
            break
        vectors.append(w / beta)
        w = matvec(vectors[-1])

    matrix = _tridiagonal(alphas, betas[:-1])
    theta, rotation = np.linalg.eigh(matrix)
    count = min(int(n_conv), len(theta))
    evals: list[float] = []
    evecs: list[Any] = []
    residuals: list[float] = []
    for index in range(count):
        coefficients = rotation[:, index]
        vector = None
        for weight, basis in zip(coefficients, vectors):
            term = basis * float(weight)
            vector = term if vector is None else vector + term
        image = matvec(vector)
        difference = image - float(theta[index]) * vector
        # ``residuals`` is the absolute true residual ||A v - theta v||, the
        # quantity the acceptance gate below compares.  Scaling it by
        # max(|theta|, 1) made |theta|>1 accept up to tol*theta^2 while
        # reporting a smaller number under the same name.
        residual = _global_norm(comm, difference)
        evals.append(float(theta[index]))
        evecs.append(vector)
        residuals.append(float(residual))

    accepted = [
        residual <= max(float(tol) * abs(value), float(atol))
        for value, residual in zip(evals, residuals)
    ]
    info = {
        "status": "converged" if all(accepted) else "partial",
        "backend": backend,
        "lattice": list(lattice),
        "grid": list(grid),
        "local": list(local),
        "n_conv": int(n_conv),
        "ncv": int(ncv),
        "lanczos_steps": len(alphas),
        "converged": accepted,
        "true_residuals": residuals,
        "matvecs": len(alphas) + count,
    }
    return evals, evecs, info
