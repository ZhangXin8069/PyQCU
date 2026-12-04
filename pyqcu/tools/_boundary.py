"""Four-direction boundary phase: the shared table encoding.

Every native backend reads the phase from one word in the ``set_ptrs`` table
(``_SET_PTRS_BOUNDARY_PHASE_`` = the appended 101st entry), so the phase is
per-transaction configuration rather than a process-global environment
variable.  The word is a four-bit sign mask:

    bit ``d`` set      -> ``p_d = -1`` (antiperiodic in direction ``d``)
    bit ``d`` clear    -> ``p_d = +1`` (periodic)

Direction order is ``(x, y, z, t)``.  ``0`` is the fully periodic default, so a
zeroed table reproduces the pre-phase operator bit for bit.

The C++ side mirrors this in ``cpp/cuda/qcu/include/boundary_phase.h``
(``decode_boundary_phase_word``) and
``cpp/kupl/qcu/src/lattice_geometry.cpp`` (``decode_phase_word``); keep the two
in sync with this module.
"""

from __future__ import annotations

from typing import Iterable, Sequence

#: ``set_ptrs`` slot of the phase word.  Kept in one place so the three
#: ``define`` modules, the drivers and the tests cannot drift.
SET_PTRS_BOUNDARY_PHASE_ = 100

#: Total table length: the historical 100 entries plus the phase word.
SET_PTRS_SIZE = 101

PHASE_DIRECTIONS = ("x", "y", "z", "t")
_PERIODIC = (1, 1, 1, 1)


def normalize_boundary_phase(phase: Iterable[float] | None) -> tuple[int, int, int, int]:
    """Validate a four-component phase and return it as ``+1``/``-1`` ints.

    ``None`` means fully periodic.  Zero is accepted as the "unset" spelling and
    normalises to ``+1``, matching the native decoders; anything other than
    ``0``, ``+1`` or ``-1`` is a caller bug and raises instead of being silently
    coerced, because a wrong sign is invisible in a residual.
    """
    if phase is None:
        return _PERIODIC
    values = [float(value) for value in phase]
    if len(values) != 4:
        raise ValueError(
            "boundary_phase must have four components (x, y, z, t), "
            f"got {len(values)}")
    out: list[int] = []
    for index, value in enumerate(values):
        if value == 0.0:
            out.append(1)
        elif value in (1.0, -1.0):
            out.append(int(value))
        else:
            raise ValueError(
                f"boundary_phase[{index}] ({PHASE_DIRECTIONS[index]}) must be "
                f"+1 or -1, got {value!r}")
    return tuple(out)  # type: ignore[return-value]


def encode_boundary_phase(phase: Iterable[float] | None = None, *,
                          t_boundary: float | None = None) -> int:
    """Encode a phase into the four-bit table word.

    ``t_boundary`` is QUDA's single-direction convenience spelling; it must not
    contradict an explicit ``phase[3]``.
    """
    values = normalize_boundary_phase(phase)
    if t_boundary is not None:
        alias = normalize_boundary_phase((1, 1, 1, t_boundary))
        explicit = phase is not None
        if explicit and values[3] != alias[3]:
            raise ValueError(
                f"t_boundary={t_boundary} contradicts boundary_phase[3]="
                f"{values[3]}")
        values = (values[0], values[1], values[2], alias[3])
    word = 0
    for dim, value in enumerate(values):
        if value < 0:
            word |= 1 << dim
    return word


def decode_boundary_phase(word: int) -> tuple[int, int, int, int]:
    """Decode a table word back to ``(p_x, p_y, p_z, p_t)``.

    Bits outside the four directions are rejected so a stray pointer value is
    never read as a phase.
    """
    word = int(word)
    if word < 0 or (word & ~0xF):
        raise ValueError(
            "boundary phase word has bits outside the four directions: "
            f"{word:#x}")
    return tuple(-1 if (word >> dim) & 1 else 1 for dim in range(4))  # type: ignore[return-value]


def write_boundary_phase(set_ptrs: Sequence[int] | object, phase=None, *,
                         t_boundary: float | None = None) -> int:
    """Store the encoded phase in ``set_ptrs[SET_PTRS_BOUNDARY_PHASE_]``.

    Accepts anything supporting item assignment (a NumPy array, a Torch tensor).
    Returns the encoded word so callers can log exactly what they wrote.
    """
    word = encode_boundary_phase(phase, t_boundary=t_boundary)
    set_ptrs[SET_PTRS_BOUNDARY_PHASE_] = word  # type: ignore[index]
    return word


__all__ = [
    "PHASE_DIRECTIONS",
    "SET_PTRS_BOUNDARY_PHASE_",
    "SET_PTRS_SIZE",
    "decode_boundary_phase",
    "encode_boundary_phase",
    "normalize_boundary_phase",
    "write_boundary_phase",
]
