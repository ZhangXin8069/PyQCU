#!/usr/bin/env python3
"""Direct multi-RHS calls: build the Clover operator once, solve B sources.

Production code shares one operator setup across right-hand sides instead of
rebuilding it for every source.  The call below is ``solve_mrhs_shared`` from
the public solver facade; every residual is recomputed independently.
"""
from __future__ import annotations

import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import MRHSControl
from pyqcu.solver import bistabcg, solve_mrhs_shared
from pyqcu.torch import dslash

DEFAULT_MASS = 0.05
DEFAULT_CSW = 1.160920226
DEFAULT_PHASE = (1, 1, 1, -1)


def make_operator(U, mass=DEFAULT_MASS, csw=DEFAULT_CSW,
                  phase=DEFAULT_PHASE):
    kappa = 1.0 / (2.0 * float(mass) + 8.0)
    clover = dslash.make_clover(U=U, kappa=float(kappa), csw=float(csw))
    return dslash.operator(
        U=U, clover_term=clover, kappa=float(kappa),
        boundary_phase=tuple(phase), verbose=False)


def solve_shared(U, sources, *, mass=DEFAULT_MASS, csw=DEFAULT_CSW,
                 phase=DEFAULT_PHASE, atol=1e-8):
    """One operator setup, one BiCGStab solve per source."""
    batch = torch.stack(list(sources), dim=0)

    def solve(operator, rhs):
        return bistabcg(
            b=rhs, matvec=operator.matvec, tol=atol, max_iter=2000,
            x0=torch.zeros_like(rhs), if_rtol=True, verbose=False)

    result = solve_mrhs_shared(
        backend="torch",
        setup=lambda: make_operator(U, mass, csw, phase),
        solve=solve,
        apply=lambda operator, x: operator.matvec(x),
        b_batch=batch,
        control=MRHSControl(rtol=atol, max_iter=2000,
                            block_size=int(batch.shape[0])),
        norm=lambda field: float(tools.norm(field)),
    )
    return result.x, result.relative_true_residual, result.converged


if __name__ == "__main__":
    lat = (4, 4, 4, 8)
    device = torch.device("cpu")
    U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64, device=device)
    lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
    batch = torch.randn((2, 4, 3, *lat), dtype=torch.complex64, device=device)
    solutions, residuals, converged = solve_shared(U, [batch[0], batch[1]],
                                                   atol=1e-5)
    print("converged=", converged, "residuals=", residuals)
