# [PASS-v20261220]
"""KUPL whole-solve Krylov driver adapters.

Each driver binds a :class:`pyqcu.solver.krylov.WholeSolveKrylovDriver` to the
KUPL whole-solve ABI, so :class:`pyqcu.solver.Krylov` can run a native
BiCGStab or CG call without iterating in Python.  The native solve stops on its
own recurrence residual; the authoritative residual is recomputed by the
caller with the final-precision operator.
"""

from __future__ import annotations

from typing import Any

from pyqcu.api import BiCGStabControl, CGControl, WholeSolveKrylovDriver
from pyqcu.kupl.linear_operator import KuplLinearOperator


class KuplBiCGStabDriver(WholeSolveKrylovDriver):
    def __init__(self, operator: Any, control: BiCGStabControl):
        if not isinstance(operator, KuplLinearOperator):
            raise TypeError("KUPL Krylov drivers require KuplLinearOperator")
        super().__init__(
            backend="kupl", method="bicgstab", operator=operator,
            control=control)


class KuplCGDriver(WholeSolveKrylovDriver):
    def __init__(self, operator: Any, control: CGControl):
        if not isinstance(operator, KuplLinearOperator):
            raise TypeError("KUPL Krylov drivers require KuplLinearOperator")
        if not bool(getattr(operator, "capabilities", {}).get("cg", False)):
            raise ValueError("KUPL operator must declare cg=True")
        super().__init__(
            backend="kupl", method="cg", operator=operator, control=control)


__all__ = ["KuplBiCGStabDriver", "KuplCGDriver"]
