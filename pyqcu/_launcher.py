"""MPI launcher geometry from environment variables.

Importing this module has no side effects and does not require ``mpi4py``: the
diagnostics path and the per-backend constant modules need rank/size even on
machines where MPI has not been initialized.  When mpi4py is initialized the
authoritative values still come from ``MPI.COMM_WORLD``; these helpers are the
fallback for a launcher-provided geometry before/without ``MPI_Init``.
"""

from __future__ import annotations

import os


RANK_VARIABLES = (
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "I_MPI_RANK",
    "MV2_COMM_WORLD_RANK",
    "SLURM_PROCID",
)
SIZE_VARIABLES = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "I_MPI_SIZE",
    "MV2_COMM_WORLD_SIZE",
    "SLURM_NTASKS",
)


def _first_int(names: tuple[str, ...]) -> int | None:
    for name in names:
        raw = os.environ.get(name)
        if raw is None:
            continue
        try:
            return int(raw)
        except ValueError:
            continue
    return None


def launcher_rank() -> int | None:
    """Return the rank reported by the launcher, or ``None`` when absent."""
    return _first_int(RANK_VARIABLES)


def launcher_size() -> int | None:
    """Return the size reported by the launcher, or ``None`` when absent."""
    return _first_int(SIZE_VARIABLES)


__all__ = ["RANK_VARIABLES", "SIZE_VARIABLES", "launcher_rank", "launcher_size"]
