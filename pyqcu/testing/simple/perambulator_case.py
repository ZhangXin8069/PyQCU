#!/usr/bin/env python3
"""Build a distillation perambulator on QUDA or PyQCU and compare the two.

This is the correctness-oriented counterpart of
``refer/sush/perambulator.beta6.41_mu-0.2334_ms-0.2030_L64x128.async.py``: the
same physics steps (stout smear -> four-spin MRHS inversion -> CPU contraction
into ``[Ns, Ns, Ne, Nsources]``) without the asynchronous shared-memory
pipeline, which upstream is a pure performance optimisation.

Physics loop per source time ``t_s`` and eigenvector ``e``
---------------------------------------------------------
1. Build one four-spin MRHS right-hand side: spin ``a`` receives the
   eigenvector ``e`` restricted to time slice ``t_s``, spins ``b != a`` stay
   zero.  This is exactly the reference's
   ``core.MultiLatticeFermion(latt_info, 4)`` source (there the source is
   ``conj(eigen_dagger)``, which is the un-conjugated eigenvector).
2. Invert all four spin components in a single multi-source solve.
3. Contract with the *conjugated* eigenvector on that time slice,
   ``P[a, b, e] = sum_x conj(phi_e(x)) S_ab(x)`` -- the reference's
   ``np.matmul(eigen_dagger, ...)`` with ``eigen_dagger = conj(eigen)``.

``perambulator[t]`` has shape ``[Ns, Ns, Ne, Nsources]``; the whole array is
``[T, Ns, Ns, Ne, Nsources]``, the reference's ``output_shape`` with the last
axis indexed by source time instead of by eigenvector (for one source time
only its own column is physical).

Backends
--------
``--backend quda``  PyQUDA/QUDA ``dirac.invertMultiSrc`` (true MRHS).
``--backend qcu``   ``pyqcu.torch.solver.block_bicgstab`` over the batched
                    PyQCU operator; the four right-hand sides are one block.
``--backend kupl``  Rejected with an explicit reason: the KUPL ctypes ABI has
                    no multi-RHS entry point.

Inputs
------
``--gauge random`` (default) builds a deterministic SU(3) random field with
:func:`pyqcu.lattice.generate_gauge_field`.  ``--gauge lime`` takes the
origin-anchored sub-block of a real SciDAC/LIME configuration (down-sampling a
configuration would no longer be a gauge field of the same ensemble).
Eigenvectors are deterministic normalised random spin-colour fields, so both
backends see bit-identical sources.

Layouts
-------
Eigenvectors live in parity-compressed QDP ``[t, e, q, z, y, x/2, Nc]`` -- what
``LatticeFermion.data`` returns and what ``refer/sush`` loads from ``.npy``.
:func:`expand_qdp_vector` / :func:`compress_qcu_slice` convert to and from the
full-x QCU ordering with the same row arithmetic as
``pyqcu/testing/simple/_layouts.py``.

Only run this on a compute node; it initialises MPI and, for ``quda``, QUDA.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np


REPO = Path(__file__).resolve().parents[3]
SIMPLE_DIR = REPO / "pyqcu" / "testing" / "simple"
# Run against this checkout, not against whatever ``pyqcu`` the interpreter's
# site-packages happens to carry (the DCU venv has an older PyQCU installed).
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SCHEMA_VERSION = "pyqcu.perambulator-case.v1"
DEFAULT_LAT = (16, 16, 16, 32)
DEFAULT_NE = 8
#: ``mass = +0.1`` gives ``kappa = 1/(2*(0.1+4)) = 0.1219512 < kappa_c = 0.125``,
#: i.e. a **non-singular** Dirac operator.  This default is deliberate: the
#: historical ``mass = -0.277`` maps to ``kappa = 0.13430 > kappa_c`` and the
#: operator has an exact zero mode at ``cos p_x = 1/(2*kappa) - 3 = 0.7230``, so
#: the solution is not unique and no cross-backend *element-wise* comparison is
#: meaningful there (see ``skills/pyqcu-testing-pyquda/SKILL.md``, "near-singular trap").
DEFAULT_MASS = 0.1
DEFAULT_CSW = 1.160587196
DEFAULT_TOL = 1.0e-8
DEFAULT_MAX_ITER = 5000
DEFAULT_SEED = 2026
DEFAULT_STOUT_STEPS = 1
DEFAULT_STOUT_RHO = 0.125
#: ``dir_ignore`` 4 = smeared in all four directions, matching the reference's
#: ``stout_smear(1, 0.125, 4)``.  QUDA maps anything outside 0..3 to 4.
DEFAULT_STOUT_DIR_IGNORE = 4


class PerambulatorFailure(RuntimeError):
    """A fatal, already-explained perambulator failure."""


# ---------------------------------------------------------------------------
# NumPy-only helper loading.  Importing ``pyqcu.testing.simple`` would execute
# ``pyqcu/testing/__init__.py`` (which imports pytest), so the shared helpers
# are loaded by file path exactly like ``benchmark_*_lime_mpi.py`` does.
# ---------------------------------------------------------------------------
def _load_simple_helper(stem: str):
    module_name = f"_pyqcu_peramb_{stem}"
    module = sys.modules.get(module_name)
    if module is not None:
        return module
    simple_path = str(SIMPLE_DIR)
    if simple_path not in sys.path:
        sys.path.insert(0, simple_path)
    spec = importlib.util.spec_from_file_location(
        module_name, SIMPLE_DIR / f"{stem}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SIMPLE_DIR / (stem + '.py')}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def parse_lattice(values: Sequence[int]) -> tuple[int, int, int, int]:
    lattice = tuple(int(value) for value in values)
    if len(lattice) != 4 or any(value <= 0 for value in lattice):
        raise PerambulatorFailure(f"lattice must be four positive ints: {lattice}")
    if lattice[3] % 2:
        raise PerambulatorFailure(f"time extent must be even: {lattice}")
    return lattice  # type: ignore[return-value]


def parse_grid(values: Sequence[int], ranks: int) -> tuple[int, int, int, int]:
    grid = tuple(int(value) for value in values)
    if len(grid) != 4 or any(value <= 0 for value in grid):
        raise PerambulatorFailure(f"grid must be four positive ints: {grid}")
    if math.prod(grid) != ranks:
        raise PerambulatorFailure(
            f"grid {grid} holds {math.prod(grid)} ranks but MPI has {ranks}")
    return grid  # type: ignore[return-value]


def grid_coord(grid: Sequence[int], rank: int) -> tuple[int, int, int, int]:
    """Rank -> ``(x, y, z, t)`` coordinate, **t varying fastest**.

    Both backends of this driver use the same rank order: PyQUDA's default MPI
    grid map is ``_defaultCoordFromRank`` ("lexicographical with t varying
    fastest", ``pyquda_comm/__init__.py``), and PyQCU's torch halo helpers use
    the identical C-order convention (``pyqcu.tools.give_grid_index`` is
    ``nonzero(arange(size).reshape(grid) == rank)``).

    This is **not** the x-fastest convention of the C++ ``LatticeSet``.  The
    mix-up is invisible while at most one grid axis is split -- for
    ``[2,1,1,1]`` both conventions put rank 1 at x=1 -- but for
    ``[2,1,2,1]`` t-fastest gives rank 1 -> z=1 and rank 2 -> x=1 while
    x-fastest swaps them.  The 2026-12-04 1632 run (job 74848555) used the
    x-fastest variant, so ranks 1/2 loaded each other's gauge slab and the
    4-rank perambulator differed from 1 rank by 3.9e-3 (QUDA) and 4.5e-3
    (torch), while the 2-rank x split stayed at 2.5e-15/2.1e-4.
    """
    return (rank // (grid[1] * grid[2] * grid[3]),
            (rank // (grid[2] * grid[3])) % grid[1],
            (rank // grid[3]) % grid[2],
            rank % grid[3])


def local_extent(grid: Sequence[int], coord: Sequence[int],
                 lattice: Sequence[int]) -> tuple[int, int, int, int]:
    """This rank's ``(lx, ly, lz, lt)``, i.e. the ``x, y, z, t`` extent."""
    out = []
    for axis in range(4):  # x, y, z, t
        axis_grid = int(grid[axis])
        if lattice[axis] % axis_grid:
            raise PerambulatorFailure(
                f"lattice axis {lattice[axis]} is not divisible by grid "
                f"{axis_grid}")
        out.append(int(lattice[axis]) // axis_grid)
    return tuple(out)  # type: ignore[return-value]


def local_slice(grid: Sequence[int], coord: Sequence[int],
                lattice: Sequence[int]) -> tuple[slice, slice, slice, slice]:
    """``(t, z, y, x)`` local slab of a global t-major array."""
    extents = []
    for axis in range(4):  # x, y, z, t
        axis_grid = int(grid[axis])
        if lattice[axis] % axis_grid:
            raise PerambulatorFailure(
                f"lattice axis {lattice[axis]} is not divisible by grid "
                f"{axis_grid}")
        local = lattice[axis] // axis_grid
        start = int(coord[axis]) * local
        extents.append(slice(start, start + local))
    return (extents[3], extents[2], extents[1], extents[0])


def local_slice_half_x(grid: Sequence[int], coord: Sequence[int],
                       lattice: Sequence[int]) -> tuple[slice, slice, slice, slice]:
    """``(t, z, y, xh)`` slab for a **parity-compressed** QDP array.

    The QDP fermion layout is ``[..., t, z, y, x/2, ...]``: the x axis already
    has half the extent, so slicing it with the full-x range from
    :func:`local_slice` either runs past the end or (for ``x0 > 0``) selects the
    wrong half.  In the half-x indexing ``i`` the full coordinate is
    ``x = ((q - z - y) & 1) + 2*i``, so a local slab ``[x0, x0 + lx)`` with
    ``x0`` and ``lx`` even is exactly ``i in [x0/2, x0/2 + lx/2)`` for **both**
    parities.

    Observed failure when this is skipped (job 74783713, 2 rank, grid 2 1 1 1):
    ``RuntimeError: The expanded size of the tensor (2) must match the existing
    size (4) at non-singleton dimension 3.  Target sizes: [2, 8, 8, 2, 3].
    Tensor sizes: [2, 8, 8, 4, 3]`` -- the local target wanted ``xh=2`` while the
    un-narrowed eigenvector still carried the global ``xh=4``.
    """
    t_slice, z_slice, y_slice, x_slice = local_slice(grid, coord, lattice)
    if x_slice.start % 2:
        raise PerambulatorFailure(
            f"local x start {x_slice.start} must be even for the QDP half-x axis")
    xh_slice = slice(x_slice.start // 2, x_slice.stop // 2)
    return (t_slice, z_slice, y_slice, xh_slice)


def gauge_local_slice(grid: Sequence[int], coord: Sequence[int],
                      lattice: Sequence[int]) -> tuple[slice, ...]:
    """Slice a QDP gauge ``[dir, t, z, y, x, c, c]``; the ``dir`` axis is kept.

    ``read_lime_gauge`` returns seven axes and the **first one is the direction**,
    so the spatial slice tuple from :func:`local_slice` (``t, z, y, x``) must be
    shifted by one and the two colour axes appended.  Applying ``local_slice``
    directly to the gauge would slice ``(dir, t, z, y)`` and silently drop the
    direction axis -- that was the defect this function exists to prevent.
    """
    return (slice(None), *local_slice(grid, coord, lattice), slice(None),
            slice(None))


def slice_local_gauge(global_gauge: np.ndarray, grid: Sequence[int],
                      coord: Sequence[int],
                      lattice: Sequence[int]) -> np.ndarray:
    """Take this rank's local gauge slab, asserting the QDP layout survived.

    The result is ``[dir=4, t, z, y, x, 3, 3]`` with ``dir`` still leading: the
    subsequent ``LatticeInfo.evenodd(slab, multi=True)`` interprets ``shape[0]``
    as the multi-field index (``L5``) and ``shape[1:5]`` as ``(t, z, y, x)``, so
    a dropped ``dir`` axis would both change ``L5`` and shift every lattice axis.
    """
    array = np.asarray(global_gauge)
    if array.ndim != 7 or array.shape[0] != 4 or array.shape[-2:] != (3, 3):
        raise PerambulatorFailure(
            f"global gauge must be [dir,t,z,y,x,3,3]; got {array.shape}")
    slab = array[gauge_local_slice(grid, coord, lattice)]
    lx, ly, lz, lt = (int(value) for value in lattice)
    expected = (4, lt // int(grid[3]), lz // int(grid[2]),
                ly // int(grid[1]), lx // int(grid[0]), 3, 3)
    if slab.shape != expected:
        raise PerambulatorFailure(
            f"local gauge slab {slab.shape} != expected {expected} "
            "(the direction axis must lead at all times)")
    return np.ascontiguousarray(slab)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def build_global_gauge(lattice: Sequence[int], *, kind: str,
                       lime_path: Path | None, sigma: float,
                       seed: int) -> np.ndarray:
    """Global QDP gauge ``[dir, t, z, y, x, color, color]``."""
    if kind == "random":
        import torch
        from pyqcu.lattice import generate_gauge_field
        lx, ly, lz, lt = lattice
        # QCU layout [3, 3, 4, x, y, z, t].  Generated on the host so the field
        # cannot depend on how many DCUs happen to be visible.  ``device="cpu"``
        # is explicit: after ``pyquda.init`` the default torch device can be
        # HIP, and a CUDA tensor would draw from a different RNG stream even
        # with the same seed (job 74854271, maxabs 0.76).
        host = torch.zeros((3, 3, 4, lx, ly, lz, lt), dtype=torch.complex128,
                           device="cpu")
        gauge = generate_gauge_field(host, sigma=float(sigma), seed=int(seed))
        qcu = gauge.detach().cpu().numpy()
        return np.ascontiguousarray(qcu.transpose(2, 6, 5, 4, 3, 0, 1))
    if kind == "lime":
        if lime_path is None:
            raise PerambulatorFailure("--lime is required with --gauge lime")
        lime = _load_simple_helper("_lime")
        meta = lime.lime_metadata(lime_path)
        full = lime.read_lime_gauge(lime_path)
        dims = tuple(int(value) for value in meta["lattice_xyzt"])
        if any(dims[axis] < lattice[axis] for axis in range(4)):
            raise PerambulatorFailure(
                f"LIME lattice {dims} is smaller than requested {tuple(lattice)}")
        return np.ascontiguousarray(
            full[:, :lattice[3], :lattice[2], :lattice[1], :lattice[0], :, :])
    raise PerambulatorFailure(f"unknown --gauge {kind!r}")


def build_global_eigenvectors(lattice: Sequence[int], ne: int, seed: int,
                              ) -> np.ndarray:
    """Deterministic normalised random basis, QDP ``[t, e, q, z, y, x/2, Nc]``."""
    lx, ly, lz, lt = lattice
    rng = np.random.default_rng([int(seed), 0x9E3779B9, int(ne)])
    shape = (lt, int(ne), 2, lz, ly, lx // 2, 3)
    raw = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    norm = np.sqrt(np.sum(np.abs(raw) ** 2, axis=(2, 3, 4, 5, 6), keepdims=True))
    return (raw / norm).astype(np.complex128)


def expand_qdp_vector(vector: np.ndarray, t: int = 0) -> np.ndarray:
    """``[q, z, y, x/2, Nc]`` at time ``t`` -> ``[x, y, z, Nc]``.

    PyQUDA's parity is ``(x + y + z + t) % 2``, so for a **fixed time slice**
    the x parity of checkerboard ``q`` is ``(q + y + z + t) % 2``.  The
    ``t`` term is not optional: omitting it flips the x parity on every odd
    time slice.  This was dormant while every run used ``--sources 0`` (the
    source lives at t=0), but any source at odd ``t`` would have been expanded
    into the wrong x sites; ``roundtrip_probe`` cannot see it because
    ``compress_qcu_slice`` had the same omission and the pair round-trips.
    """
    array = np.asarray(vector)
    if array.ndim != 5 or array.shape[0] != 2:
        raise PerambulatorFailure(f"expected [q,z,y,x/2,Nc], got {array.shape}")
    _, z, y, xh, nc = array.shape
    x = 2 * xh
    output = np.empty((z, y, x, nc), dtype=array.dtype)
    zz = np.arange(z)[:, None, None]
    yy = np.arange(y)[None, :, None]
    phase = int(t) & 1
    for q in range(2):
        rows = ((zz * y + yy) * x) + ((q - (zz + yy + phase)) & 1) \
            + 2 * np.arange(xh)[None, None, :]
        output.reshape(-1, nc)[rows] = array[q].reshape(z, y, xh, nc)
    return np.ascontiguousarray(output.transpose(2, 1, 0, 3))


def compress_qcu_slice(field: np.ndarray, t: int = 0) -> np.ndarray:
    """``[color, x, y, z]`` at time ``t`` -> QDP ``[q, z, y, x/2, color]``."""
    color, x, y, z = field.shape
    source = field.transpose(3, 2, 1, 0)  # z, y, x, color
    rows = np.empty((2, z, y, x // 2), dtype=np.int64)
    zz = np.arange(z)[:, None, None]
    yy = np.arange(y)[None, :, None]
    phase = int(t) & 1
    for q in range(2):
        rows[q] = (((zz * y + yy) * x) + ((q - (zz + yy + phase)) & 1)
                   + 2 * np.arange(x // 2)[None, None, :])
    return np.ascontiguousarray(source.reshape(-1, color)[rows])


def roundtrip_probe(lattice: Sequence[int], ne: int = 2, seed: int = 7) -> None:
    """Fail early if the QDP<->full-x conversion is not an exact inverse."""
    probe = build_global_eigenvectors(lattice, ne, seed)
    for t in range(min(2, int(lattice[3]))):
        for e in range(ne):
            full = expand_qdp_vector(probe[t, e], t=t)
            back = compress_qcu_slice(full.transpose(3, 0, 1, 2), t=t)
            if not np.array_equal(back, probe[t, e]):
                raise PerambulatorFailure(
                    "QDP<->full-x eigenvector conversion is not an identity")


# ---------------------------------------------------------------------------
# Contraction, shared by both backends
# ---------------------------------------------------------------------------
#: Internal solution layout shared by both backends:
#: ``[src, e, q, z, y, xh, i, j, Nc]`` where ``i`` is the **field** spin of the
#: solution and ``j`` is the **MRHS slot** (which spin component carried the
#: source).  This is the reference's ``sv_shape = (2, lt, lz, ly, lx // 2, Ns,
#: Ns, Nc)`` ordering: there ``i`` is filled from ``solution[spin].data``'s own
#: spin axis and ``j`` from the loop index ``spin``.  Both backends write into
#: this view, so the contraction below is index-unambiguous.
SOLUTION_LAYOUT = "[src, e, q, z, y, xh, i=field_spin, j=MRHS_slot, Nc]"

#: Wilson spin-basis matrix S between the PyQCU (DeGrand-Rossi) and QUDA
#: (``{gamma_x, -gamma_y, gamma_z, gamma_5}``) bases, S^2 = -I, S^T = -S.
#: Same values as ``pyqcu.test.quda_qcu._SPIN_BASIS``; duplicated because
#: ``pyqcu.testing`` must not import the shipped ``pyqcu.test`` package.
_SPIN_BASIS = (
    (0.0, 1.0, 0.0, 1.0),
    (-1.0, 0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0, -1.0),
    (-1.0, 0.0, 1.0, 0.0),
)


def contract_source_time(eigen_dagger: np.ndarray,
                         solution_stack: np.ndarray) -> np.ndarray:
    """``[i, j, e, Nsources]`` for one source time.

    ``eigen_dagger[e, q, z, y, xh, Nc]`` is the *conjugated* eigenvector
    ``conj(phi_e)``; ``solution_stack`` follows :data:`SOLUTION_LAYOUT`.

    Reproduces ``refer/sush``'s ``cpu_contraction`` exactly:
    ``sv[:, t].transpose(0, 1, 2, 3, 6, 4, 5)`` turns ``(q, z, y, xh, i, j,
    Nc)`` into ``(q, z, y, xh, Nc, i, j)``, ``.reshape(-1, 16)`` makes the 16
    ``(i, j)`` slots the trailing axis, ``np.matmul(eigen_dagger, b)``
    contracts ``(q, z, y, xh, Nc)``, and ``.reshape(-1, 4, 4).transpose(1, 2,
    0)`` yields ``[i, j, e]``.
    """
    ne = int(eigen_dagger.shape[0])
    ns = int(solution_stack.shape[6])
    nsources = int(solution_stack.shape[0])
    # [e, K] with K = q*z*y*xh*Nc, the same K the reference's eigen_dagger has.
    a_mat = np.ascontiguousarray(eigen_dagger.reshape(ne, -1))
    output = np.zeros((ns, ns, ne, nsources), dtype=np.complex128)
    for src in range(nsources):
        block = solution_stack[src]  # [e, q, z, y, xh, i, j, Nc]
        # The reference's transpose(0, 1, 2, 3, 6, 4, 5) on (q,z,y,xh,i,j,Nc)
        # gives (q,z,y,xh,Nc,i,j); the trailing 16 slots are then (i, j) in
        # C order, exactly what reshape(-1, 16) produces there.
        b_mat = np.ascontiguousarray(
            block.transpose(0, 1, 2, 3, 4, 7, 5, 6).reshape(
                ne, -1, ns * ns))
        if a_mat.shape[1] != b_mat.shape[1]:
            raise PerambulatorFailure(
                f"contraction mismatch K={a_mat.shape[1]} vs {b_mat.shape[1]}")
        c = np.einsum("nk,nkj->nj", a_mat, b_mat, optimize=True)
        output[:, :, :, src] = c.reshape(ne, ns, ns).transpose(1, 2, 0)
    return output


# ---------------------------------------------------------------------------
# QUDA backend
# ---------------------------------------------------------------------------
def _configure_quda_device(comm: Any, allow_share: bool) -> dict[str, Any]:
    """Pick each rank's DCU and initialise it *explicitly* before ``import pyquda``.

    Why explicit ``initDevice(device=...)`` and not ``pyquda.init(...)`` alone:
    ``pyquda.init`` calls ``initDevice(device=-1)``, which counts how many ranks
    share the hostname and demands ``device_count >= local_rank``.  Under
    ``srun --gpu-bind=per_task:1`` every rank sees exactly **one** device
    (``CUDA_VISIBLE_DEVICES=0``, its own physical card), so rank 1 would fail
    with ``Too few GPUs available on <host>`` even though the cards are
    genuinely separate -- verified in job 74774693, where the probe showed
    ``visible_device_count=1`` and four distinct PCI bus ids
    (04:00.0 / 26:00.0 / 43:00.0 / 63:00.0).  Passing ``device`` explicitly
    sets ``gpuid >= 0``, which skips that assertion in *both* ``pyquda_comm``
    and QUDA's ``comm_init_common`` (``communicator_quda.h:570``
    ``if (gpuid < 0) { ... }``).
    """
    from mpi4py import MPI
    import torch

    shared = comm.Split_type(MPI.COMM_TYPE_SHARED)
    local_rank = int(shared.Get_rank())
    shared.Free()
    count = int(torch.cuda.device_count())
    if count <= 0:
        raise PerambulatorFailure("no visible DCU")
    device = local_rank % count
    share = local_rank >= count
    if share and not allow_share:
        raise PerambulatorFailure(
            f"local rank {local_rank} exceeds {count} visible DCU; pass --mps "
            "to time-share one device across ranks")
    torch.cuda.set_device(device)

    import pyquda_comm
    pyquda_comm.initDevice("torch", "hip", device, False)
    return {"local_rank": local_rank, "device": device,
            "visible_device_count": count, "shares_device": share}


def _install_legacy_torch_dtype_shim() -> bool:
    """DTK torch 2.1 lacks uint16/32/64; PyQUDA's dtype table touches them."""
    import torch
    try:
        import pyquda_comm.array as array_module
    except ImportError:
        return False
    if getattr(array_module.arrayDType, "_pyqcu_dtype_shim", False):
        return True
    original = array_module.arrayDType

    def array_dtype(dtype: Any, backend: str) -> Any:
        if backend != "torch":
            return original(dtype, backend)
        return torch.from_numpy(np.empty((), dtype=np.dtype(dtype))).dtype

    array_dtype._pyqcu_dtype_shim = True
    array_module.arrayDType = array_dtype
    field_module = sys.modules.get("pyquda_comm.field")
    if field_module is not None:
        field_module.arrayDType = array_dtype
    return True


def run_quda(args: argparse.Namespace, lattice: tuple[int, int, int, int],
             sources: Sequence[int]) -> tuple[np.ndarray | None, dict[str, Any]]:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    ranks = int(comm.Get_size())
    grid = parse_grid(args.grid, ranks)
    coord = grid_coord(grid, rank)

    # **Generate the gauge before any PyQUDA/torch.cuda initialization.**  The
    # peer ``gauge-order`` probe (job 74854271) measured different fields from
    # ``generate_gauge_field`` before and after ``pyquda.init`` (checksum
    # 5908.67 vs 5907.75, maxabs 0.76) even though the function calls
    # ``torch.manual_seed`` itself: initialising the HIP/torch device changes
    # what the seeded RNG produces on this stack.  The QCU backend never calls
    # ``pyquda.init``; if this branch builds the gauge afterwards, the two
    # backends solve different gauge configurations and the perambulator
    # differs by ~1% with no solver error.
    global_gauge = build_global_gauge(
        lattice, kind=args.gauge, lime_path=args.lime,
        sigma=args.gauge_sigma, seed=args.seed)
    slab = slice_local_gauge(global_gauge, grid, coord, lattice)

    device = _configure_quda_device(comm, bool(args.mps))
    _install_legacy_torch_dtype_shim()

    import torch
    import pyquda
    from pyquda_utils import core
    from pyquda import enum_quda
    from pyquda.field import LatticeGauge

    # Initialization parameters match benchmark_quda_lime_mpi.py:960-970.
    # Key point: enable_device_memory_pool / enable_pinned_memory_pool = False.
    # With the memory pool enabled, DTK's libgalaxyhip / libhsa-runtime64 aborts
    # on the first allocation (measured in job 74784400:
    # libgalaxyhip.so.5 -> libhsa-runtime64 -> Aborted).
    pyquda.init(list(grid), backend="torch", backend_target="hip",
                enable_mps=bool(args.mps),
                enable_tuning=False,
                enable_device_memory_pool=False,
                enable_pinned_memory_pool=False)
    if tuple(int(item) for item in pyquda.getGridSize()) != grid:
        raise PerambulatorFailure(
            f"PyQUDA grid {pyquda.getGridSize()} != requested {grid}")
    observed_coord = tuple(int(item) for item in pyquda.getGridCoord())
    if observed_coord != coord:
        raise PerambulatorFailure(
            f"PyQUDA grid coordinate {observed_coord} != driver coordinate "
            f"{coord}; the gauge/eigenvector slabs would be cut on a different "
            "rank map (PyQUDA's default is t-fastest)")

    info = core.LatticeInfo(list(lattice), t_boundary=int(args.t_boundary),
                            anisotropy=1.0)
    lx, ly, lz, lt = (int(value) for value in info.size)

    # ---- gauge: pre-generated global QDP -> local slab -> parity-compressed --
    # ``global_gauge``/``slab`` were built before ``pyquda.init`` (see the top
    # of this function); only the parity compression needs ``info``.
    # ``slice_local_gauge`` keeps ``dir`` leading and asserts the result is
    # [4, lt, lz, ly, lx, 3, 3].
    # PyQUDA's host contract is complex128 only: every host buffer reaches QUDA
    # through ``pyquda_comm.pointer._NDArray``, which rejects anything but
    # <i4/<f8/<c16, and ``QudaGaugeParam.cpu_prec`` is pinned to
    # QUDA_DOUBLE_PRECISION by ``pyquda/dirac/general.py``.  ``c64`` is a
    # *device* precision and must only ever appear in ``cuda_prec``; scaling the
    # host array to complex64 makes loadGauge raise
    # ``ValueError: _NDArray: untyped ndarray has unexpected dtype=<c8``.
    parity_gauge = info.evenodd(
        slab.astype(np.complex128, copy=False), True).astype(
            np.complex128, copy=False)
    gauge = LatticeGauge(info, 4, torch.from_numpy(parity_gauge).to("cuda"))
    if tuple(gauge.data.shape)[:2] != (4, 2):
        raise PerambulatorFailure(
            f"parity gauge {tuple(gauge.data.shape)} does not start with "
            "(dir=4, parity=2); the direction axis was dropped")
    del global_gauge, slab, parity_gauge

    # ---- stout smear: same QUDA kernel and arguments as the reference --------
    torch.cuda.synchronize()
    smear_start = time.perf_counter()
    if int(args.stout_steps) > 0:
        gauge.stoutSmear(int(args.stout_steps), float(args.stout_rho),
                         int(args.stout_dir_ignore))
        torch.cuda.synchronize()
    smear_seconds = time.perf_counter() - smear_start

    # ---- Dirac -------------------------------------------------------------
    tol = float(args.tol)
    maxiter = int(args.max_iter)
    # One acceptance definition shared with the simple QCU/QUDA drivers
    # (c64 gets the fp32 floor, c128 uses the requested tol).
    common = _load_simple_helper("_common")
    acceptance = common.solver_acceptance(
        tol, dtype=np.dtype(np.complex64 if args.dtype == "c64"
                            else np.complex128))
    multigrid = None
    if args.multigrid:
        multigrid = [[6, 6, 6, 3], [2, 2, 2, 2], [4, 4, 4, 4]]
    clover = float(args.csw)
    # Build the Dirac exactly like pyqcu.test._quda_child._dirac (the
    # construction the single-RHS clover check validated against the torch
    # operator).  core.getDirac(..., 1.0, csw, csw, ...) with KAPPA
    # normalisation diverged in this QUDA build ("Solver appears to have
    # diverged") and left a 1.5%-different solution; see the 2026-12-04 log.
    from pyquda.dirac import CloverWilsonDirac, WilsonDirac
    if clover != 0.0:
        dirac = CloverWilsonDirac(
            info, float(args.mass), tol, maxiter,
            clover_csw=clover, clover_xi=1.0, multigrid=multigrid)
    else:
        dirac = WilsonDirac(info, float(args.mass), tol, maxiter)
    precision = (enum_quda.QudaPrecision.QUDA_DOUBLE_PRECISION
                 if args.dtype == "c128"
                 else enum_quda.QudaPrecision.QUDA_SINGLE_PRECISION)
    dirac.setPrecision(cuda=precision, sloppy=precision,
                       refinement_sloppy=precision, precondition=precision,
                       eigensolver=precision)
    # Host precision is *not* a free choice: PyQUDA pins cpu_prec to double
    # (pyquda/dirac/general.py ``precision_cpu``) and pyquda_comm's _NDArray
    # rejects <c8.  Lowering it here is exactly what makes ``--dtype c64`` fail
    # at loadGauge, so cpu_prec stays double and c64 lives only in cuda_prec.
    dirac.gauge_param.cpu_prec = enum_quda.QudaPrecision.QUDA_DOUBLE_PRECISION
    dirac.invert_param.cpu_prec = enum_quda.QudaPrecision.QUDA_DOUBLE_PRECISION
    param = dirac.invert_param
    # I - kappa D form: the same equation as PyQCU's I + T - kappa * hop.
    param.mass_normalization = enum_quda.QudaMassNormalization.QUDA_KAPPA_NORMALIZATION
    # ``core.getDirac`` derives kappa from the mass at construction time; make
    # the KAPPA-normalisation value explicit (the same 1/(2m+8) the torch
    # operator uses).  Without this the two sides solved slightly different
    # operators (0.75% in P, 1.5% in the raw solution).
    kappa_value = 1.0 / (2.0 * float(args.mass) + 8.0)
    param.kappa = kappa_value
    # Report the effective operator parameters in the JSON payload instead of
    # printing them: the old debug ``print`` ran on every production solve.
    reports_param = {
        "mass": float(getattr(param, "mass", float("nan"))),
        "kappa": float(getattr(param, "kappa", float("nan"))),
        "mass_normalization": int(param.mass_normalization),
        "csw": float(args.csw),
    }
    param.inv_type = enum_quda.QudaInverterType.QUDA_BICGSTAB_INVERTER
    param.solve_type = enum_quda.QudaSolveType.QUDA_DIRECT_PC_SOLVE
    param.use_init_guess = enum_quda.QudaUseInitGuess.QUDA_USE_INIT_GUESS_NO
    param.compute_true_res = 1
    param.tol = tol
    param.maxiter = maxiter
    if hasattr(param, "tune"):
        param.tune = enum_quda.QudaTune.QUDA_TUNE_NO
    # loadGauge applies setAntiPeriodicT() itself when t_boundary == -1.
    dirac.loadGauge(gauge)

    # ---- eigenvectors: identical basis to the QCU backend -------------------
    global_eigen = build_global_eigenvectors(lattice, args.ne, args.seed)
    # **half-x** slab: the QDP eigenvector axis is x/2, not x.  Using the
    # full-x ``local_slice`` here makes rank>0 either overrun the axis or take
    # the wrong half; with x/2=4 and lx/2=2 the assignment then raises
    # `expanded size (2) must match existing size (4)` (job 74783713).
    ts, zs, ys, xhs = local_slice_half_x(grid, coord, lattice)
    # eigen_local[t, e, q, z, y, xh, Nc]; eigen_dagger == conj(eigen).
    eigen_local = np.ascontiguousarray(global_eigen[ts, :, :, zs, ys, xhs, :])

    ns = 4
    shape = (int(lattice[3]), ns, ns, int(args.ne), len(sources))
    perambulator = np.zeros(shape, dtype=np.complex128)
    records: list[dict[str, Any]] = []
    gt = int(coord[3])
    owned: list[int] = []

    for src_idx, source_t in enumerate(sources):
        local_t = int(source_t) - gt * lt
        if not 0 <= local_t < lt:
            continue  # this rank does not carry this time slice
        owned.append(int(source_t))
        solution_stack = np.zeros(
            (len(sources), int(args.ne), 2, lz, ly, lx // 2, ns, ns, 3),
            dtype=np.complex128)
        for eigen in range(args.eigen_start, args.eigen_stop):
            # ``invertMultiSrc(b: MultiLatticeFermion)`` requires a
            # MultiLatticeFermion. Note that pyquda_utils 0.10.54 constructs it as
            #   MultiLatticeFermion(latt_info, L5, value=None, init_data=True)
            # where the second argument is the **fifth-dimension length**, not
            # the spin count -- `MultiLatticeFermion(latt_info, Ns)` in
            # `refer/sush` is the old API. Passing L5=ns creates a 5D field,
            # after which slicing by spin triggers
            # "expanded size (2) ... existing size (4)" (measured in job
            # 74783713). Here L5=1 gives a single-layer field that can still be
            # passed to invertMultiSrc as a multi-source field.
            # ``invertMultiSrc`` takes a MultiLatticeFermion whose L5 axis is
            # the number of right-hand sides; each RHS is a full four-component
            # field.  The old code passed L5=1 and filled the four *spin*
            # components with the same vector, i.e. solved one source whose
            # spinor was (1,1,1,1) and then copied that one solution into all
            # four slots -- the perambulator was rank one in the source slot.
            v = core.MultiLatticeFermion(info, ns)
            v.data[...] = 0
            # Host buffers are complex128 unconditionally; ``--dtype`` only
            # describes the device precision (see the cpu_prec note above).
            vector = torch.from_numpy(
                np.ascontiguousarray(eigen_local[local_t, eigen]).astype(
                    np.complex128, copy=False)).to("cuda")
            # **Rotate the source, not the solution.**  ``gpaths``/``peramb-
            # both-sides`` verified in-process that feeding ``S b_p`` and
            # rotating the result back with ``S^T`` solves the PyQCU operator
            # (residual 1.3e-10 against the torch solve).  The old strategy --
            # solve four q-basis unit-spin sources and combine them with
            # ``S[m, j] S^T y_m`` -- is algebraically equivalent but measured
            # 2.5e-1 off on this clover operator (jobs 74852066/74852136):
            # the sum reproduces the direct solve only for slot 0's own unit
            # source, not for the physical four-spin RHS.  Keep the direct
            # path; it is the one with independent evidence.
            spin_basis = np.asarray(_SPIN_BASIS, dtype=np.complex128) / np.sqrt(
                2.0)
            spin_basis_t = torch.from_numpy(spin_basis).to("cuda")
            for slot in range(ns):
                for field_spin in range(ns):
                    # Layout [L5, q, t, z, y, x/2, Ns, Nc]; the q-basis image
                    # of the p-basis unit source e_slot is S e_slot, i.e.
                    # component ``field_spin`` carries S[field_spin, slot].
                    v.data[slot, :, local_t, :, :, :, field_spin, :] = \
                        spin_basis_t[field_spin, slot] * vector
            del vector, spin_basis_t
            if args.save_solutions is not None and eigen == args.eigen_start:
                args.save_solutions.mkdir(parents=True, exist_ok=True)
                np.save(
                    args.save_solutions / ("quda_rhs_t%d.npy" % int(source_t)),
                    v.data.cpu().numpy())

            torch.cuda.synchronize()
            start = time.perf_counter()
            # **Per-slot single solves.**  QUDA's ``invertMultiSrc`` is not
            # equivalent to four independent solves for these full four-spinor
            # (S-rotated) right-hand sides: slot 0 differed from
            # ``dirac.invert(v[0])`` by 2.5e-1 (job 74852669), while the
            # single-solve path matches the torch operator at 1.3e-10.  Unit
            # single-spin sources did agree, so the defect is specific to the
            # block/multi-RHS path and must not be used for the perambulator.
            solution = core.MultiLatticeFermion(info, ns)
            slot_iterations: list[int] = []
            for slot in range(ns):
                solution[slot] = dirac.invert(v[slot])
                slot_iterations.append(
                    int(getattr(dirac.invert_param, "iter", 0) or 0))
            torch.cuda.synchronize()
            invert_seconds = time.perf_counter() - start

            # Independent true residual: one extra MRHS matvec.
            # ``sum(...)`` over the per-slot Python floats returns a *float*, so
            # this must be ``math.sqrt``; ``torch.sqrt`` rejects a float input
            # with `TypeError: sqrt(): argument 'input' (position 1) must be
            # Tensor, not float` (observed in job 74783702).
            # ``matMultiSrc`` overwrites its input in this QUDA build (job
            # 74854639): calling it on ``solution`` would corrupt the field
            # that is saved and contracted below.  Matvec a clone.
            check_input = core.MultiLatticeFermion(info, ns)
            check_input.data[...] = solution.data.clone()
            check = dirac.matMultiSrc(check_input)
            # ``v.data`` covers every RHS at once: the L5 axis is the number
            # of right-hand sides (``ns``), so the norm over the whole array is
            # exactly the block ``b`` norm the residual is measured against.
            # Both sums are squared norms: under MPI they are rank-local, so
            # reduce them before taking the square root, otherwise the
            # "independent" residual is only a slab norm.
            b2 = float(torch.sum(torch.abs(v.data) ** 2))
            diff = v.data - check.data
            r2 = float(torch.sum(torch.abs(diff) ** 2))
            del diff
            if comm.Get_size() > 1:
                b2 = float(comm.allreduce(b2, op=MPI.SUM))
                r2 = float(comm.allreduce(r2, op=MPI.SUM))
            b_norm = math.sqrt(b2)
            r_norm = math.sqrt(r2)

            # ``solution.data[slot]`` is the full four-component solution of
            # the already-rotated RHS ``slot`` (source S e_slot).  The physical
            # PyQCU-basis solution is therefore just S^T acting on the field
            # spin axis; no cross-slot combination is needed.  This is the
            # path independently checked in-process against the torch solve
            # (1.3e-10), unlike the old unit-source combination.
            if args.save_solutions is not None and eigen == args.eigen_start:
                args.save_solutions.mkdir(parents=True, exist_ok=True)
                np.save(
                    args.save_solutions / ("quda_solfull_t%d.npy" % int(source_t)),
                    np.asarray(solution.data.cpu().numpy()))
            for slot in range(ns):
                data = solution.data[slot].reshape(2, lt, lz, ly, lx // 2, ns, 3)
                block = np.asarray(data[:, local_t].cpu().numpy())
                # block is [q, z, y, xh, field_spin, Nc]; rotate the
                # second-to-last (field-spin) axis back to the PyQCU basis.
                solution_stack[src_idx, eigen, :, :, :, :, :, slot, :] = \
                    np.einsum("im,...mn->...in", spin_basis.conj().T, block)
            residual = (r_norm / b_norm) if b_norm else 0.0
            records.append({
                "t_source": int(source_t),
                "eigen": int(eigen),
                "residual": residual,
                "invert_seconds": invert_seconds,
                # Four independent single-slot solves per eigenvector; report
                # the sum, not just the last slot's count.
                "iterations": int(sum(slot_iterations)),
                "iterations_per_slot": slot_iterations,
                "converged": bool(math.isfinite(residual)
                                  and residual <= acceptance
                                  and max(slot_iterations, default=0) < maxiter),
                "gflops": float(getattr(param, "gflops", 0.0) or 0.0),
                "quda_seconds": float(getattr(param, "secs", 0.0) or 0.0),
            })
            del solution, check, v
        if args.save_solutions is not None:
            args.save_solutions.mkdir(parents=True, exist_ok=True)
            np.save(args.save_solutions / ("quda_t%d.npy" % int(source_t)),
                    solution_stack[src_idx])
        perambulator[int(source_t)] = contract_source_time(
            np.conj(eigen_local[local_t]), solution_stack)
        del solution_stack

    # A source time may be split across ranks on an x/y/z decomposition, so
    # every rank contributes a partial contraction and the sum is global.
    comm.Allreduce(MPI.IN_PLACE, perambulator, op=MPI.SUM)
    dirac.freeGauge()

    # Device memory high-water mark.  PyQUDA's torch backend allocates through
    # torch's caching allocator, so ``torch.cuda.max_memory_*`` sees the gauge,
    # clover and solver buffers.  Reporting only -- nothing below changes the
    # numbers, this is read after every solve has finished.
    device_memory = {"max_memory_allocated_mib": None,
                     "max_memory_reserved_mib": None}
    try:
        device_memory["max_memory_allocated_mib"] = round(
            float(torch.cuda.max_memory_allocated()) / 2 ** 20, 3)
        reserved = getattr(torch.cuda, "max_memory_reserved", None)
        if reserved is not None:
            device_memory["max_memory_reserved_mib"] = round(
                float(reserved()) / 2 ** 20, 3)
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        device_memory["error"] = f"{type(exc).__name__}: {exc}"
    # Only rank 0 writes the report, but the peak belongs to whichever rank
    # holds the biggest slab; take the global maximum so the number is not a
    # silent rank-0-only sample.
    try:
        if ranks > 1:
            peak = float(device_memory.get("max_memory_allocated_mib") or 0.0)
            device_memory["max_memory_allocated_mib_global_max"] = round(
                float(comm.allreduce(peak, op=MPI.MAX)), 3)
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        device_memory["reduce_error"] = f"{type(exc).__name__}: {exc}"

    # Convergence is a global property: a rank with no unconverged record must
    # not report PASS while another rank's RHS exceed acceptance.
    local_unconverged = [item for item in records if not item.get("converged")]
    local_ok = int(not local_unconverged)
    total_records = len(records)
    unconverged_count = len(local_unconverged)
    if ranks > 1:
        local_ok = int(comm.allreduce(local_ok, op=MPI.MIN))
        total_records = int(comm.allreduce(len(records), op=MPI.SUM))
        unconverged_count = int(comm.allreduce(len(local_unconverged),
                                               op=MPI.SUM))
    all_converged_global = bool(total_records) and bool(local_ok)
    report = {
        "schema": SCHEMA_VERSION,
        "backend": "quda",
        "lattice_xyzt": list(lattice),
        "local_lattice_xyzt": [lx, ly, lz, lt],
        "process_grid_xyzt": list(grid),
        "mpi_rank": rank,
        "mpi_size": ranks,
        "grid_coord_xyzt": list(coord),
        "owned_sources": owned,
        "dtype": args.dtype,
        "ne": int(args.ne),
        "eigen_range": [int(args.eigen_start), int(args.eigen_stop)],
        "mass": float(args.mass),
        "csw": clover,
        "t_boundary": int(args.t_boundary),
        "tol": tol,
        "max_iter": maxiter,
        "multigrid": bool(args.multigrid),
        "quda_operator": reports_param,
        "stout": {"steps": int(args.stout_steps), "rho": float(args.stout_rho),
                  "dir_ignore": int(args.stout_dir_ignore),
                  "seconds": smear_seconds},
        "gauge_source": args.gauge,
        "seed": int(args.seed),
        "gauge_sigma": float(args.gauge_sigma),
        "device": device,
        "device_memory": device_memory,
        "sources": [int(value) for value in sources],
        "records": records,
        "max_residual": max((item["residual"] for item in records), default=None),
        "mean_residual": (float(np.mean([item["residual"] for item in records]))
                          if records else None),
        "residual_acceptance": acceptance,
        "rhs_convergence": {
            "all_converged": all_converged_global,
            "records_total": int(total_records),
            "unconverged_count": int(unconverged_count),
            # Rank-local detail; ``unconverged_count`` is the global count.
            "unconverged_records": [
                {"t_source": item["t_source"], "eigen": item["eigen"],
                 "iterations": item["iterations"],
                 "iterations_per_slot": item.get("iterations_per_slot"),
                 "relative_true_residual": item["residual"]}
                for item in local_unconverged],
        },
        "iterations_total": sum(item["iterations"] for item in records),
        "invert_seconds_total": sum(item["invert_seconds"] for item in records),
        "perambulator_shape": list(shape),
    }
    return (perambulator if rank == 0 else None), report


# ---------------------------------------------------------------------------
# PyQCU (torch) backend
# ---------------------------------------------------------------------------
def run_qcu(args: argparse.Namespace, lattice: tuple[int, int, int, int],
            sources: Sequence[int]) -> tuple[np.ndarray, dict[str, Any]]:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    ranks = int(comm.Get_size())
    grid = parse_grid(args.grid, ranks)
    coord = grid_coord(grid, rank)

    import torch
    from pyqcu.torch import dslash, smear
    from pyqcu.tools import give_grid_size
    from pyqcu.api.config import MRHSControl
    from pyqcu.solver import solve_mrhs
    layouts = _load_simple_helper("_layouts")

    if not torch.cuda.is_available():
        raise PerambulatorFailure("torch reports no visible DCU")
    # One card per rank: with ``--gres=dcu:N --ntasks=N`` and no ``--gpu-bind``
    # every rank sees all N cards, so ``local_rank`` picks a distinct physical
    # one (the same rule ``benchmark_quda_lime_mpi._configure_cuda_device``
    # uses).  ``COMM_TYPE_SHARED`` gives the per-node index even on >1 node.
    shared = comm.Split_type(MPI.COMM_TYPE_SHARED)
    local_rank = int(shared.Get_rank())
    shared.Free()
    visible = int(torch.cuda.device_count())
    if visible < 1:
        raise PerambulatorFailure("torch reports no visible DCU")
    device = torch.device(f"cuda:{local_rank % visible}")
    torch.cuda.set_device(device)
    real_dtype = torch.float32 if args.dtype == "c64" else torch.float64
    cplx_dtype = torch.complex64 if args.dtype == "c64" else torch.complex128

    # PyQCU's own process grid decides which axis the halo exchange runs on.
    # ``give_grid_size`` auto-factorises the rank count (4 ranks -> [1,1,2,2]),
    # which would not match ``--grid``; ``PYQCU_PROCESS_GRID`` pins it.  Both
    # must agree or the stencil wraps along a different axis than the gauge
    # slab was cut on, silently solving a different operator per rank.
    if tuple(int(value) for value in give_grid_size()) != grid:
        raise PerambulatorFailure(
            f"PyQCU process grid {tuple(int(v) for v in give_grid_size())} != "
            f"--grid {grid}; export PYQCU_PROCESS_GRID="
            f"{','.join(str(int(v)) for v in grid)}")
    # PyQCU's halo helpers derive the coordinate from the same C-order map
    # (``give_grid_index``); assert it instead of trusting that both sides
    # keep the convention after a future refactor.
    from pyqcu.tools import give_grid_index
    observed_coord = tuple(int(value) for value in give_grid_index(rank))
    if observed_coord != coord:
        raise PerambulatorFailure(
            f"PyQCU grid coordinate {observed_coord} != driver coordinate "
            f"{coord} (t-fastest); the gauge slab would be cut on the wrong rank")

    lx, ly, lz, lt = lattice
    lx_l, ly_l, lz_l, lt_l = local_extent(grid, coord, lattice)
    gt = int(coord[3])
    global_gauge = build_global_gauge(
        lattice, kind=args.gauge, lime_path=args.lime,
        sigma=args.gauge_sigma, seed=args.seed)
    # This rank's slab, ``dir`` axis kept leading: [dir, t, z, y, x, c, c].
    slab = slice_local_gauge(global_gauge, grid, coord, lattice)
    # QCU canonical gauge layout [color_out, color_in, dir, x, y, z, t]; the
    # QCU stencil rolls the *full* local extent, so the periodic wrap is local
    # and the MPI halo exchange lives in ``hopping``/``sitting``.
    qcu_gauge = np.ascontiguousarray(slab.transpose(5, 6, 0, 4, 3, 2, 1))
    if not np.array_equal(layouts.qcu_gauge_to_qdp(qcu_gauge),
                          np.ascontiguousarray(slab)):
        raise PerambulatorFailure("gauge layout round-trip is not an identity")
    del global_gauge, slab
    U = torch.from_numpy(qcu_gauge.astype(np.complex128)).to(
        device=device, dtype=cplx_dtype).contiguous()
    del qcu_gauge

    torch.cuda.synchronize()
    smear_start = time.perf_counter()
    if int(args.stout_steps) > 0:
        U = smear.stout_smear(U, nstep=int(args.stout_steps),
                              rho=float(args.stout_rho),
                              support_parallel=ranks > 1,
                              dir_ignore=int(args.stout_dir_ignore))
        torch.cuda.synchronize()
    smear_seconds = time.perf_counter() - smear_start

    # QUDA applies the antiperiodic time boundary to the **dslash gauge only**:
    # ``loadGauge`` copies the field, calls ``setAntiPeriodicT()`` on the copy,
    # and ``loadClover`` forces ``QUDA_PERIODIC_T`` because the Clover term is
    # built from the periodic plaquettes.  Reproduce that ordering exactly by
    # leaving ``U`` periodic and passing ``boundary_phase`` to the operator.
    # The old manual ``U[..., -1] *= -1`` did two wrong things: it built the
    # Clover term from a t-negated gauge (operator mismatch with QUDA at the
    # t = T-1 boundary), and it flipped every rank's local last t link, so a
    # ``grid_t > 1`` run also negated internal rank faces.
    phase = ((1, 1, 1, -1) if int(args.t_boundary) == -1 else None)

    kappa = torch.tensor([1.0 / (2.0 * float(args.mass) + 8.0)],
                         dtype=real_dtype, device=device)
    u0 = torch.ones(1, dtype=real_dtype, device=device)
    torch.cuda.synchronize()
    build_start = time.perf_counter()
    # The clover plaquette straddles rank boundaries on a partitioned axis;
    # without support_parallel every rank uses a local-only staple and the
    # operator is wrong at the faces (measured: 4-rank z split differed from
    # 1 rank by 4.5e-3 in c128, job 74848555).
    clover = dslash.make_clover(U, kappa=kappa, u_0=u0,
                                support_parallel=ranks > 1,
                                csw=float(args.csw))
    op = dslash.operator(U=U, clover_term=clover, kappa=kappa, u_0=u0,
                         boundary_phase=phase, verbose=False)
    torch.cuda.synchronize()
    operator_seconds = time.perf_counter() - build_start

    global_eigen = build_global_eigenvectors(lattice, args.ne, args.seed)
    ts, zs, ys, xs = local_slice(grid, coord, lattice)
    # The QDP basis is [t, e, q, z, y, x/2, Nc]: its x axis is the **halved**
    # x/2 axis, so the full-x slice from ``local_slice`` would select 2x too many
    # columns (grid [2,1,1,1], lx=16 -> local x 8 but local x/2 4).  Same defect
    # and same fix as ``perambulator_quda_bench.eigen_bounds``.
    xh = slice(xs.start // 2, xs.start // 2 + (xs.stop - xs.start) // 2)
    eigen_local = np.ascontiguousarray(global_eigen[ts, :, :, zs, ys, xh, :])
    full = np.empty((int(args.ne), lt_l, lx_l, ly_l, lz_l, 3),
                    dtype=np.complex128)
    for eigen in range(int(args.ne)):
        for t in range(lt_l):
            # eigen_local[t, e] is [q, z, y, xh, Nc]; expand_qdp_vector wants
            # exactly that, so no transpose is needed.  ``t`` is required:
            # PyQUDA's parity is (x+y+z+t)%2 and the local time parity equals
            # the global one because every local t extent is even.
            full[eigen, t] = expand_qdp_vector(eigen_local[t, eigen], t=t)
    full_dev = torch.from_numpy(full).to(device=device, dtype=cplx_dtype)

    ns = 4
    # Global time axis: every rank owns a contiguous t slab (grid t is 1 here,
    # but the layout below keeps working if it is not) and the Allreduce at the
    # end sums the partial rows into the full perambulator.
    shape = (lt, ns, ns, int(args.ne), len(sources))
    perambulator = np.zeros(shape, dtype=np.complex128)
    records: list[dict[str, Any]] = []
    owned: list[int] = []
    tol = float(args.tol)
    maxiter = int(args.max_iter)
    common = _load_simple_helper("_common")
    acceptance = common.solver_acceptance(
        tol, dtype=np.dtype(np.complex64 if args.dtype == "c64"
                            else np.complex128))
    # ``solve_mrhs`` is the public MRHS facade.  It is called with the same four
    # right-hand sides as QUDA's ``invertMultiSrc`` and returns an independently
    # recomputed ``b - A x`` per RHS, so the residual column of the comparison
    # table is measured the same way on both sides.
    control = MRHSControl(rtol=tol, atol=0.0, max_iter=maxiter,
                          block_size=ns, convergence_policy="per_rhs")
    # Warm the operator once so JIT/first-touch cost does not land in a record.
    op.matvec_batch(torch.zeros((ns, ns, 3, lx_l, ly_l, lz_l, lt_l),
                                dtype=cplx_dtype, device=device))

    for src_idx, source_t in enumerate(sources):
        local_t = int(source_t) - gt * lt_l
        if not 0 <= local_t < lt_l:
            continue  # this rank does not carry this time slice
        owned.append(int(source_t))
        solution_stack = np.zeros(
            (len(sources), int(args.ne), 2, lz_l, ly_l, lx_l // 2, ns, ns, 3),
            dtype=np.complex128)
        for eigen in range(args.eigen_start, args.eigen_stop):
            # Four RHS, each with one spin component filled: the exact analogue
            # of the reference's four-spin MultiLatticeFermion.  ``rhs[j]`` is
            # the MRHS slot; the field's own spin axis ``i`` is free.
            rhs = torch.zeros((ns, ns, 3, lx_l, ly_l, lz_l, lt_l),
                              dtype=cplx_dtype, device=device)
            for spin in range(ns):
                # ``expand_qdp_vector`` yields the **QCU** axis order
                # ``[x, y, z, Nc]``, while ``rhs[slot, field_spin]`` is
                # ``[Nc, x, y, z]``.  Assigning without the permutation raises
                # "expanded size ... must match the existing size ... at
                # dimension 3" (16 vs 3) -- they are the same data seen through
                # two axis orders.
                rhs[spin, spin, :, :, :, :, local_t] = \
                    full_dev[eigen, local_t].permute(3, 0, 1, 2)
            if args.save_solutions is not None and eigen == args.eigen_start:
                args.save_solutions.mkdir(parents=True, exist_ok=True)
                np.save(
                    args.save_solutions / ("qcu_rhs_t%d.npy" % int(source_t)),
                    rhs.cpu().numpy())
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = solve_mrhs(backend="torch", operator=op, b_batch=rhs,
                                control=control, verbose=False, comm=comm)
            torch.cuda.synchronize()
            solve_seconds = time.perf_counter() - start
            solution = result.x
            iterations = list(result.iterations)
            converged = list(result.converged_per_rhs)
            # Report the facade's own independent |b - A x| / |b|, not a
            # recalculation, so the two backends' residual columns share one
            # definition (``solve_mrhs`` recomputes the true residual).
            relative = list(result.relative_true_residual)
            sol = solution.detach().to("cpu", torch.complex128).numpy()
            if args.save_solutions is not None and eigen == args.eigen_start:
                args.save_solutions.mkdir(parents=True, exist_ok=True)
                np.save(
                    args.save_solutions / ("qcu_solfull_t%d.npy" % int(source_t)),
                    sol)
            for slot in range(ns):
                for field_spin in range(ns):
                    # ``field_spin`` = field spin i, ``slot`` = MRHS slot j.
                    # ``solve_mrhs`` returns the same layout as ``b_batch``:
                    # ``[slot, field_spin, color, x, y, z, t]``.  Indexing the
                    # first axis with ``field_spin`` (the old code) swapped
                    # i/j and produced P^T.
                    solution_stack[src_idx, eigen, :, :, :, :,
                                   field_spin, slot, :] = compress_qcu_slice(
                        sol[slot, field_spin, :, :, :, :, local_t],
                        t=local_t)
            records.append({
                "t_source": int(source_t),
                "eigen": int(eigen),
                "residual": float(max(relative)) if relative else 0.0,
                "invert_seconds": solve_seconds,
                "iterations": int(max(iterations) if iterations else 0),
                "iterations_per_rhs": [int(value) for value in iterations],
                "converged": bool(all(converged)) if converged else False,
                "relative_true_residual": [float(v) for v in relative],
                "solver": "solve_mrhs(backend='torch', variant='diagonal', "
                          "convergence_policy='per_rhs')",
            })
            del rhs, solution
        if args.save_solutions is not None:
            args.save_solutions.mkdir(parents=True, exist_ok=True)
            np.save(args.save_solutions / ("qcu_t%d.npy" % int(source_t)),
                    solution_stack[src_idx])
        perambulator[int(source_t)] = contract_source_time(
            np.conj(eigen_local[local_t]), solution_stack)
        del solution_stack

    # A source time may be split across ranks on an x/y/z decomposition, so
    # every rank contributes a partial contraction and the sum is global.
    comm.Allreduce(MPI.IN_PLACE, perambulator, op=MPI.SUM)

    # Device memory high-water mark, same reporting-only probe as the QUDA
    # backend above.  Read after the last solve, before the buffers are freed.
    device_memory = {"max_memory_allocated_mib": None,
                     "max_memory_reserved_mib": None}
    try:
        device_memory["max_memory_allocated_mib"] = round(
            float(torch.cuda.max_memory_allocated()) / 2 ** 20, 3)
        reserved = getattr(torch.cuda, "max_memory_reserved", None)
        if reserved is not None:
            device_memory["max_memory_reserved_mib"] = round(
                float(reserved()) / 2 ** 20, 3)
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        device_memory["error"] = f"{type(exc).__name__}: {exc}"

    # Global convergence: see the identical block in ``run_quda``.
    local_unconverged = [
        item for item in records
        if not item.get("converged")
        or float(item.get("residual", float("inf"))) > acceptance]
    local_ok = int(not local_unconverged)
    total_records = len(records)
    unconverged_count = len(local_unconverged)
    if ranks > 1:
        local_ok = int(comm.allreduce(local_ok, op=MPI.MIN))
        total_records = int(comm.allreduce(len(records), op=MPI.SUM))
        unconverged_count = int(comm.allreduce(len(local_unconverged),
                                               op=MPI.SUM))
    all_converged_global = bool(total_records) and bool(local_ok)
    report = {
        "schema": SCHEMA_VERSION,
        "backend": "qcu-torch",
        "lattice_xyzt": list(lattice),
        "local_lattice_xyzt": [lx_l, ly_l, lz_l, lt_l],
        "process_grid_xyzt": list(grid),
        "mpi_rank": rank,
        "mpi_size": ranks,
        "grid_coord_xyzt": list(coord),
        "owned_sources": owned,
        "dtype": args.dtype,
        "ne": int(args.ne),
        "eigen_range": [int(args.eigen_start), int(args.eigen_stop)],
        "mass": float(args.mass),
        "csw": float(args.csw),
        "t_boundary": int(args.t_boundary),
        "tol": tol,
        "max_iter": maxiter,
        "stout": {"steps": int(args.stout_steps), "rho": float(args.stout_rho),
                  "dir_ignore": int(args.stout_dir_ignore),
                  "seconds": smear_seconds},
        "operator_build_seconds": operator_seconds,
        "gauge_source": args.gauge,
        "seed": int(args.seed),
        "gauge_sigma": float(args.gauge_sigma),
        "device": {"device": int(device.index or 0),
                   "local_rank": local_rank,
                   "visible_device_count": int(torch.cuda.device_count())},
        "device_memory": device_memory,
        "sources": [int(value) for value in sources],
        "records": records,
        "max_residual": max((item["residual"] for item in records), default=None),
        "mean_residual": (float(np.mean([item["residual"] for item in records]))
                          if records else None),
        # ``main()`` gates PASS on this block: every record must be flagged
        # converged by the solver *and* its independent true residual must sit
        # at or below the shared acceptance (requested tol, with the dtype
        # floor for c64).  Measured: c64 @ 8^3x16 ne=4 tol=1e-6 hits
        # max_iter=5000 on 2 of 4 eigenvectors (residual floor ~1e-6, i.e.
        # ~8 eps32) while c128 on the same lattice converges in ~97 iterations
        # at 9.7e-09.  That is the single-precision floor, not a solver defect;
        # such a run is now reported FAILED instead of silently PASS.
        "residual_acceptance": acceptance,
        "rhs_convergence": {
            "all_converged": all_converged_global,
            "records_total": int(total_records),
            "unconverged_count": int(unconverged_count),
            # Rank-local detail; ``unconverged_count`` is the global count.
            "unconverged_records": [
                {"t_source": item["t_source"], "eigen": item["eigen"],
                 "iterations": item["iterations"],
                 "iterations_per_rhs": item.get("iterations_per_rhs"),
                 "relative_true_residual": item.get("relative_true_residual")}
                for item in local_unconverged],
        },
        "iterations_total": sum(item["iterations"] for item in records),
        "invert_seconds_total": sum(item["invert_seconds"] for item in records),
        "perambulator_shape": list(shape),
    }
    del U, clover, op, full_dev
    torch.cuda.empty_cache()
    return perambulator, report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_sources(values: Sequence[int] | None, lattice: Sequence[int],
                  count: int) -> list[int]:
    if not values:
        step = max(1, int(lattice[3]) // int(count))
        return [min(int(lattice[3]) - 1, index * step) for index in range(int(count))]
    result = sorted({int(value) for value in values})
    for value in result:
        if not 0 <= value < int(lattice[3]):
            raise PerambulatorFailure(
                f"source time {value} is outside [0, {lattice[3]})")
    return result


def compare_reports(quda_paths: Sequence[Path], qcu_paths: Sequence[Path],
                    saved: dict[str, Path], out: Path | None) -> int:
    """Build the rank x ``t_source`` comparison table from real artifacts only.

    Every number printed is read back from a JSON report that a *finished* run
    wrote (``status == "PASS"``) and, for the perambulator columns, from the
    ``.npy`` those runs saved.  A missing or failed artifact makes the row say
    ``not provided`` / ``FAILED`` -- nothing is ever inferred or filled in.

    Rows are keyed by ``(mpi_size of the QUDA report, t_source)`` so a run with
    1/2/4 ranks produces three distinguishable rows instead of collapsing onto
    the last report read.  ``saved`` keys may carry a rank suffix
    (``quda_2r=<file>.npy``) and are then matched only against that rank; a bare
    ``quda=<file>.npy`` matches every rank.
    """
    def load_reports(paths: Sequence[Path]) -> list[dict[str, Any]]:
        """One entry per (report file, record) -- never merged across files."""
        result: list[dict[str, Any]] = []
        for path in paths:
            if not path.exists():
                print(f"missing report: {path}")
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            for record in payload.get("records") or []:
                result.append({
                    **record,
                    "_rank_report": str(path),
                    "_status": payload.get("status"),
                    "_grid": payload.get("process_grid_xyzt"),
                    "_mpi_size": payload.get("mpi_size"),
                    "_backend": payload.get("backend") or payload.get("backend_requested"),
                })
        return result

    quda = load_reports(quda_paths)
    qcu = load_reports(qcu_paths)

    arrays: dict[str, np.ndarray] = {}
    for tag, path in saved.items():
        if path.exists():
            arrays[tag] = np.load(path, allow_pickle=False)
        else:
            print(f"missing perambulator: {path}")

    def pick_array(ref_rank: int, prefix: str) -> np.ndarray | None:
        """``prefix_<N>r`` first (rank-exact), then bare ``prefix``."""
        for key in (f"{prefix}_{ref_rank}r", prefix, f"{prefix}_1r"):
            if key in arrays:
                return arrays[key]
        return None

    # PyQCU is normally run single-rank (the torch MRHS path solves the whole
    # lattice), so its reference rank is the smallest available.
    qcu_rank = min((item["_mpi_size"] or 1 for item in qcu), default=0)

    lines = [
        "## 每 rank / 每 t_source（残差与 perambulator 逐点相对差）",
        "",
        "| rank | t_source | PyQCU 残差 | QUDA 残差 | 相对差 | 状态 |",
        "|---|---|---|---|---|---|",
    ]
    rows: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
    for u_d in quda:
        t = int(u_d["t_source"])
        # Match the PyQCU record with the same t_source (prefer same eigen).
        q_d = next((item for item in qcu
                    if int(item["t_source"]) == t
                    and int(item.get("eigen", -1)) == int(u_d.get("eigen", 0))),
                   None)
        if q_d is None:
            q_d = next((item for item in qcu if int(item["t_source"]) == t), {})
        rows.append((int(u_d.get("_mpi_size") or 0), t, u_d, q_d))
    rows.sort(key=lambda item: (item[0], item[1], int(item[2].get("eigen", 0))))
    for rank, t, u_d, q_d in rows:
        q_res = q_d.get("residual")
        u_res = u_d.get("residual")
        cell_q = "未提供" if q_res is None else f"{float(q_res):.3e}"
        cell_u = "未提供" if u_res is None else f"{float(u_res):.3e}"
        notes = []
        rel = None
        ref = pick_array(rank, "quda")
        got = pick_array(int(qcu_rank or 1), "qcu")
        if ref is not None and got is not None and ref.shape == got.shape:
            if 0 <= t < ref.shape[0]:
                denominator = float(np.linalg.norm(ref[t].ravel()))
                numerator = float(np.linalg.norm((ref[t] - got[t]).ravel()))
                if denominator:
                    rel = numerator / denominator
                elif numerator:
                    # Both slices are empty on one side only -> a real mismatch.
                    rel = float("inf")
                    notes.append("空切片 vs 非空")
                else:
                    # A perambulator is nonzero only at its own source time:
                    # every other t slice is structurally zero on both sides.
                    # Reporting that as rel_diff = 0 is exact, not a bypass.
                    rel = 0.0
                    notes.append("空切片（t≠t_source），两侧均为 0")
        elif ref is not None and got is not None:
            notes.append(f"shape {got.shape} != {ref.shape}")
        cell_p = "未提供" if rel is None else f"{rel:.3e}"
        if rel is not None:
            # 1e-6 is the same threshold summarize_comparison.py uses for
            # "same solution".  For a perambulator this **cannot** be met across
            # backends: the two spin bases differ (γμ^PyQCU = i·γμ^QUDA), so the
            # nonzero off-diagonal spin entries differ by O(1) even though the
            # diagonal matches to ~1e-3.  Hence 1e-6 is reported honestly as
            # MISMATCH and the basis-invariant table below carries the verdict.
            notes.append("PASS" if rel < 1.0e-6 else "MISMATCH")
        for name, record in (("PyQCU", q_d), ("QUDA", u_d)):
            if record and record.get("_status") not in (None, "PASS"):
                notes.append(f"{name} status={record['_status']}")
        status = "; ".join(notes) if notes else "未提供"
        if q_res is None and u_res is None and rel is None:
            status = "FAILED（无报告）"
        lines.append(
            f"| QUDA {rank} | {t} | {cell_q} | {cell_u} | {cell_p} | {status} |")

    # ---- Basis-independent criteria ----------------------------------------
    # A perambulator's two leading indices are **spin** indices, so any spin
    # basis change acts as ``P[i,j] -> (S P S^-1)[i,j]`` at fixed (e, source).
    # Two combinations survive that: ``Tr_s P`` (tr(S P S^-1) = tr P) and the
    # eigenvalue spectrum of ``P[..., e, source]``.  The Frobenius norm is only
    # invariant if S is unitary, so it is reported separately with that caveat.
    lines += [
        "",
        "## 基无关判据（自旋基变换下不变）",
        "",
        "| 量 | 定义 | 结果 | 说明 |",
        "|---|---|---|---|",
    ]
    if quda and qcu:
        ref = pick_array(rows[0][0] if rows else 1, "quda")
        got = pick_array(int(qcu_rank or 1), "qcu")
    else:
        ref = got = None
    if ref is not None and got is not None and ref.shape == got.shape:
        tr_ref = np.einsum("ij...->...", ref)
        tr_got = np.einsum("ij...->...", got)
        den = float(np.linalg.norm(tr_ref.ravel()))
        tr_rel = (float(np.linalg.norm((tr_got - tr_ref).ravel()) / den)
                  if den else float("nan"))
        n_ref = float(np.linalg.norm(ref.ravel()))
        ratio = float(np.linalg.norm(got.ravel()) / n_ref) if n_ref else float("nan")
        lines.append(
            f"| Tr_s P | `einsum('ij...->...')` 后相对差 | {tr_rel:.6e} | "
            "正交 S 下严格不变 |")
        lines.append(
            f"| ‖P‖ 比值 | PyQCU / QUDA Frobenius | {ratio:.9f} | "
            "仅当自旋变换 S 酉时不变 |")
        # Eigenvalue spectra per (t, e, source): invariant under *any*
        # invertible spin basis change, not just unitary ones.
        # Layout is ``[t, i, j, e, source]`` (see ``perambulator_shape``):
        # axis 0 = t, 1..2 = spin, 3 = eigen, 4 = source.
        worst = 0.0
        for t in range(ref.shape[0]):
            for e in range(ref.shape[3]):
                for s in range(ref.shape[4]):
                    if not np.any(ref[t, :, :, e, s]):
                        continue   # this (t, e, source) carries no data
                    ra = np.linalg.eigvals(ref[t, :, :, e, s])
                    rb = np.linalg.eigvals(got[t, :, :, e, s])
                    ra = ra[np.argsort(-np.abs(ra))]
                    rb = rb[np.argsort(-np.abs(rb))]
                    worst = max(worst,
                                float(np.linalg.norm(rb - ra) / np.linalg.norm(ra)))
        lines.append(
            f"| 谱 | 逐 (t, e, source) 排序后复本征值相对差，取最大 | "
            f"{worst:.6e} | 任意可逆自旋变换下不变 |")
        # Singular-value spectra: invariant under the *unitary* two-sided
        # action ``P -> S^-1 P S^T`` that a spin basis change induces.
        worst_sv = 0.0
        for t in range(ref.shape[0]):
            for e in range(ref.shape[3]):
                for s in range(ref.shape[4]):
                    if not np.any(ref[t, :, :, e, s]):
                        continue
                    sa = np.linalg.svd(ref[t, :, :, e, s], compute_uv=False)
                    sb = np.linalg.svd(got[t, :, :, e, s], compute_uv=False)
                    worst_sv = max(worst_sv, float(np.linalg.norm(sb - sa)
                                                   / np.linalg.norm(sa)))
        lines.append(
            f"| 奇异值谱 | 逐 (t, e, source) 的 SVD 奇异值相对差，取最大 | "
            f"{worst_sv:.6e} | 酉自旋换基 `P -> S^-1 P S^T` 下不变（最硬判据） |")
        # Diagonal vs off-diagonal split: the diagonal of P is the
        # spin-singlet projection (phi^+ X_s)^{(j)} -- it survives a basis
        # change up to the *magnitude* of the rotation, while the off-diagonal
        # entries are exactly where the two spin bases differ by O(1).
        dq = np.diag(ref[0, :, :, 0, 0]) if ref.shape[0] else None
        dg = np.diag(got[0, :, :, 0, 0]) if got.shape[0] else None
        if dq is not None and np.linalg.norm(dq):
            lines.append(
                f"| 对角分量 | t=0,e=0,src=0 的 `diag(P)` 相对差 | "
                f"{np.linalg.norm(dg - dq) / np.linalg.norm(dq):.6e} | "
                "自旋单态投影，基依赖最弱 |")
    elif ref is not None and got is not None:
        lines.append(f"| — | — | — | shape {got.shape} != {ref.shape} |")
    else:
        lines.append("| — | — | — | 缺 perambulator |")
    text = "\n".join(lines)
    print(text, flush=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Perambulator (four-spin MRHS + contraction) for QUDA/PyQCU")
    parser.add_argument("--backend", choices=("quda", "qcu", "kupl"),
                        default="quda")
    parser.add_argument("--lattice", nargs=4, type=int, default=list(DEFAULT_LAT),
                        metavar=("LX", "LY", "LZ", "LT"))
    parser.add_argument("--grid", nargs=4, type=int, default=[1, 1, 1, 1],
                        metavar=("GX", "GY", "GZ", "GT"))
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128",
                        help="device precision only; host buffers stay "
                             "complex128 (PyQUDA's _NDArray rejects <c8). "
                             "c128 is the default because --tol 1e-8 is beyond "
                             "single precision, so a c64 comparison would "
                             "measure rounding, not agreement.")
    parser.add_argument("--ne", type=int, default=DEFAULT_NE,
                        help="number of eigenvector basis fields")
    parser.add_argument(
        "--eigen-range", nargs=2, type=int, default=None,
        metavar=("START", "STOP"),
        help="build only eigenvectors [START, STOP).  The saved perambulator "
             "keeps the full --ne axis with the other eigen slots zero, so "
             "several range jobs add up to the full array.  This exists so a "
             "16^3x32 ne=4 qcu run can be split into 30-minute-budget jobs "
             "(see logs/v20261204194627.txt, option A).")
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS)
    parser.add_argument("--csw", type=float, default=DEFAULT_CSW)
    parser.add_argument("--t-boundary", type=int, choices=(1, -1), default=-1,
                        help="-1 anti-periodic time (reference default), "
                             "1 periodic")
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--multigrid", action="store_true",
                        help="QUDA multigrid (Beta6.41 block sizes)")
    parser.add_argument("--mps", action="store_true",
                        help="allow several ranks to time-share one DCU")
    parser.add_argument("--gauge", choices=("random", "lime"), default="random")
    parser.add_argument("--lime", type=Path, default=None)
    parser.add_argument("--gauge-sigma", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--stout-steps", type=int, default=DEFAULT_STOUT_STEPS)
    parser.add_argument("--stout-rho", type=float, default=DEFAULT_STOUT_RHO)
    parser.add_argument("--stout-dir-ignore", type=int,
                        default=DEFAULT_STOUT_DIR_IGNORE)
    parser.add_argument("--sources", nargs="*", type=int, default=None,
                        help="explicit source times; default spreads over T")
    parser.add_argument("--source-count", type=int, default=4)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--save-solutions", type=Path, default=None,
        help="debug: save each eigenvector's pre-contraction solution_stack")
    parser.add_argument("--save-perambulator", type=Path, default=None)
    parser.add_argument("--compare-quda", type=Path, nargs="*", default=None,
                        help="compare mode: QUDA JSON report(s) to read")
    parser.add_argument("--compare-qcu", type=Path, nargs="*", default=None,
                        help="compare mode: PyQCU JSON report(s) to read")
    parser.add_argument("--compare-saved", nargs="*", default=None,
                        metavar="TAG=PATH",
                        help="compare mode: saved perambulators, e.g. "
                             "quda=q.npy qcu=p.npy")
    parser.add_argument("--compare-out", type=Path, default=None,
                        help="compare mode: write the markdown table here")
    return parser


def default_report_path(args: argparse.Namespace) -> Path:
    """Where the JSON report goes when ``--report`` is not given.

    Rationale: a run that finished must never lose its numbers.  The historical
    behaviour was "no ``--report`` => nothing written", so the DCU job that
    first completed ``--backend quda`` (2026-12-03) left no JSON at all and the
    only file under ``data/tmp/peramb`` was a stale ``qcu_torch.json`` from a
    failed PyQCU attempt.  The default is fully derived from the CLI so two
    different configurations can never overwrite each other.
    """
    lat = "x".join(str(int(value)) for value in (args.lattice or ()))
    grid = "x".join(str(int(value)) for value in (args.grid or ()))
    suffix = ""
    if getattr(args, "eigen_range", None) is not None:
        suffix = f"_e{int(args.eigen_start)}-{int(args.eigen_stop)}"
    return (REPO / "data" / "tmp" / "peramb"
            / f"{args.backend}_{lat}_g{grid}_ne{int(args.ne)}{suffix}"
              f"_{args.dtype}.json")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.compare_quda or args.compare_qcu or args.compare_saved:
        saved: dict[str, Path] = {}
        for item in args.compare_saved or []:
            tag, _, path = str(item).partition("=")
            if not path:
                raise SystemExit(f"--compare-saved expects TAG=PATH, got {item!r}")
            saved[tag] = Path(path)
        return compare_reports(args.compare_quda or [], args.compare_qcu or [],
                               saved, args.compare_out)
    # Resolve the eigen range once, before any backend runs.  Keeping the
    # output shape at the full ``--ne`` (with unselected slots zero) is what
    # makes the per-range perambulators add: the contraction is a linear sum
    # over e, and a zero solution block contributes exactly zero.
    ne = int(args.ne)
    if args.eigen_range is None:
        args.eigen_start, args.eigen_stop = 0, ne
    else:
        args.eigen_start, args.eigen_stop = (int(v) for v in args.eigen_range)
    if not 0 <= args.eigen_start < args.eigen_stop <= ne:
        raise SystemExit(
            f"--eigen-range must satisfy 0 <= START < STOP <= ne ({ne}), "
            f"got {args.eigen_start} {args.eigen_stop}")
    lattice = parse_lattice(args.lattice)
    sources = parse_sources(args.sources, lattice, args.source_count)
    # Resolve the report path *before* the run so a crash still lands in a file
    # with a predictable name (``main`` writes in ``finally``, after the
    # Allreduce, so even the ERROR branch is persisted).
    if args.report is None:
        args.report = default_report_path(args)
    if args.save_perambulator is None:
        args.save_perambulator = args.report.with_suffix(".npy")
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "backend_requested": args.backend,
        "lattice_xyzt": list(lattice),
        "sources": [int(value) for value in sources],
        "report_path": str(args.report),
        "perambulator_output": str(args.save_perambulator),
        "status": "started",
    }
    exit_code = 0
    perambulator: np.ndarray | None = None
    try:
        roundtrip_probe(lattice)
        if args.backend == "kupl":
            raise PerambulatorFailure(
                "the KUPL ctypes ABI exposes no multi-RHS inversion entry "
                "point; a KUPL perambulator would need four independent "
                "single-source solves per eigenvector. Not implemented.")
        if args.backend == "quda":
            perambulator, payload = run_quda(args, lattice, sources)
        else:
            perambulator, payload = run_qcu(args, lattice, sources)
        report.update(payload)
        # PASS requires every RHS to be converged: the solver flag and the
        # independent true residual (against the shared dtype-aware
        # acceptance).  Saving the perambulator is PASS-only, like solve_case's
        # atomic solution publish, so a numerically unconverged run never leaves
        # a production-named .npy behind to be mistaken for evidence.
        rhs = report.get("rhs_convergence") or {}
        all_converged = bool(rhs.get("all_converged"))
        report["all_converged"] = all_converged
        if all_converged:
            report["status"] = "PASS"
        else:
            report["status"] = "FAILED"
            report["error"] = (
                "not all perambulator RHS converged: "
                f"{len(rhs.get('unconverged_records', []))} of "
                f"{len(report.get('records', []))} record(s) exceed "
                f"acceptance={report.get('residual_acceptance')}")
            exit_code = 3
        # Only rank 0 writes: ``run_qcu`` returns its perambulator on *every*
        # rank (the Allreduce makes them identical), so letting all ranks
        # ``np.save`` to the same path would be a write race that can leave a
        # truncated .npy behind (``run_quda`` already returns None off rank 0).
        if (all_converged and perambulator is not None
                and args.save_perambulator is not None
                and int(report.get("mpi_rank", 0) or 0) == 0):
            args.save_perambulator.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.save_perambulator, perambulator)
            report["perambulator_path"] = str(args.save_perambulator)
    except PerambulatorFailure as exc:
        report["status"] = "FAILED"
        report["error"] = str(exc)
        exit_code = 3
    except BaseException as exc:  # noqa: BLE001 - report, never swallow silently
        report["status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        exit_code = 4
    finally:
        from mpi4py import MPI
        rank = int(MPI.COMM_WORLD.Get_rank())
        if rank == 0:
            text = json.dumps(report, indent=2, default=str)
            print(text, flush=True)
            if args.report is not None:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(text + "\n")
        if exit_code:
            MPI.COMM_WORLD.Abort(exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
