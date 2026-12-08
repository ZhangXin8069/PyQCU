"""CUDA/DCU Strict-MultiGrid wrappers.

Binds the Strict hierarchy lifecycle and its per-level assets for the Torch-side
Strict reference path.  Strict is opt-in; the production default remains
Legacy-MultiGrid.
"""

from pyqcu.cuda._strict_multigrid import StrictMultigrid

__all__ = ["StrictMultigrid"]
