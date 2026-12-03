"""Tier-0 case registry of the formal :mod:`pyqcu.test` port.

This module is **declarative**: it names the 28 tier-0 cases, the runner that
produces each one's observations and the ``expect`` gates that decide the
verdict.  It imports no backend (no torch, numpy, mpi4py or pytest), so
``python -m pyqcu.test --list`` can print the whole matrix in an interpreter
that has none of them installed.

Runner contract
---------------
``Case.runner`` is ``"<module>:<function>"``.  A module part without a dot is
resolved inside :mod:`pyqcu.test` (``torch_qcu`` -> ``pyqcu.test.torch_qcu``)
with :func:`importlib.import_module`, lazily, at the moment the case runs.

The harness calls the function with the keyword arguments it actually
declares, chosen from::

    lattice        tuple[int, int, int, int]  e.g. (8, 8, 8, 16)
    lattice_grid   tuple[int, int, int, int]  MPI rank grid, e.g. (1, 1, 1, 1)
    mg_grid        tuple[int, int, int, int]  multigrid block grid
    dtype          "c64" | "c128"
    seed           int                        deterministic source/gauge seed
    repeat         int >= 1                   timing samples
    warmup         int >= 1                   discarded timings
    atol           float | None               relative-comparison override
    source         "point" | "ones" | "random"
    gauge          "random" | "unit" | "ones"
    gauge_sigma    float                      Gaussian width of the background
    mass/kappa     float | None               fermion mass / hopping parameter
    csw            float                      clover coefficient (0 = Wilson)
    solver         "all" | "bicgstab" | "cg" | "multigrid" | "mg"
    dslash         "all" | "wilson" | "clover" | "both"
    device         str | None                 runner-facing device (None: auto)
    max_iter       int | None                 solver iteration budget
    restart        int | None                 Krylov restart length
    mg_levels      int | None                 multigrid level count
    mg_nu_pre      int | None                 pre-smoothing steps
    mg_nu_post     int | None                 post-smoothing steps
    threads        int | None                 native thread count
    device_id      int | None                 accelerator index

Fields the user did not set are **not** forwarded (``None`` means "runner
default"), so a runner's own default always applies.  A runner that declares
``options``/``ctx``/``context``/``config`` (or ``**kwargs``) also receives the
frozen :class:`pyqcu.test.common.Options` object.  Nothing else is passed: a
runner owns its backend import, its device probe, its skip decision and its
own timing (``pyqcu.test.common.timed``).

Return value: a **mapping of observations** - numbers, booleans, strings and
lists of those.  A runner must never return ``PASS``/``FAIL``; ``expect``
decides the verdict after the call, so a runner cannot claim success.
Optional keys with harness meaning:

``seconds``   float   median of the timed core operation (else harness wall time)
``skip``      str     skip the case; the string is the mandatory reason,
                      preferably ``"<token>: <reason>"`` with a token from
                      :data:`pyqcu.test.policy.SKIP_TOKENS`
``token``     str     explicit skip token
``reason``    str     reason accompanying ``skip: True`` or ``status: SKIP``

Raising :class:`pyqcu.test.common.Skip` is the preferred way to skip.  Any
other exception is reported as ``ERROR`` (never a traceback out of the CLI),
and ``TimeoutError`` as ``TIMEOUT``.  A skip without a non-empty reason is an
``ERROR``: an unexplained skip is indistinguishable from a broken probe.

Expected observations per case
------------------------------
==========================  ==================================================
tag                         required observation keys
==========================  ==================================================
``torch/lattice``           ``su3`` (bool), ``gamma_deviation`` (float)
``torch/dslash/wilson``     ``relative_error`` (float)
``torch/dslash/parity``     ``relative_error`` (float)
``torch/dslash/clover``     ``relative_error`` (float)
``torch/smear/stout``       ``su3`` (bool), ``relative_error`` (float)
``torch/smear/wuppertal``   ``su3`` (bool), ``relative_error`` (float)
``torch/gauge/random``      ``su3`` (bool)
``torch/solve/bistabcg``    ``relative_residual``, ``iterations``
``torch/solve/cg``          ``relative_residual``, ``iterations``
``torch/mg/legacy``         ``variant="legacy"``, ``converged``,
                            ``relative_residual``
``torch/mg/strict``         ``variant="strict"``, ``converged``,
                            ``relative_residual``
``kupl/abi/symbols``        ``count`` (int, 40), ``set_match`` (bool)
``kupl/dslash/wilson``      ``relative_error`` (float)
``kupl/dslash/clover``      ``relative_error`` (float)
``kupl/solve/bistabcg``     ``relative_residual``, ``iterations``,
                            ``max_iter``
``kupl/solve/cg``           ``relative_residual``, ``iterations``,
                            ``max_iter``
``cuda/smoke/init_end``     ``init_ok`` (bool)
``cuda/dslash/wilson``      ``relative_error`` (float)
``cuda/dslash/clover``      ``relative_error`` (float)
``cuda/solve/bistabcg``     ``relative_residual``, ``iterations``,
                            ``max_iter``
``cuda/solve/cg``           ``relative_residual``, ``iterations``,
                            ``max_iter``
``torch/smear/stout-dir-ignore``  ``su3``, ``default_bitwise``,
                            ``normalized_bitwise``, ``ignored_direction_dev``,
                            ``active_direction_delta``,
                            ``three_vs_four_relative``
``torch/smear/stout-npu-parity``  ``su3``, ``parity_deviation``,
                            ``flag_restored``, ``smeared_delta``
``torch/tools/block-vdot``  ``hermitian_error``, ``gram_relative``,
                            ``conjugate_relative``, ``diagonal_relative``,
                            ``norm_relative``
``torch/tools/laplacian-matvec``  ``periodic_relative``, ``anti_relative``,
                            ``analytic_relative``,
                            ``rejects_unknown_backend``, ``native_failures``
``torch/solver/laplacian-eigen``  ``converged``, ``info_complete``,
                            ``eigen_relative``, ``orthonormality``,
                            ``periodic_zero``, ``recomputed_residual``
``torch/solver/lanczos-atol``  ``legacy_bitwise``,
                            ``rejects_negative_atol``,
                            ``zero_mode_eigenvalue``, ``zero_mode_residual``,
                            ``zero_mode_matvecs``
``torch/solver/block-krylov``  ``diagonal_relative``,
                            ``single_block_relative``, ``block_residual``,
                            ``block_converged``, ``block_iterations_max``
==========================  ==================================================

``relative_error`` is the relative error against an independent reference path
(:func:`pyqcu.test.common.relative_error`); ``relative_residual`` is the
independently reconstructed ``||D x - b|| / ||b||`` of the **full** Wilson
operator (:func:`pyqcu.test.common.relative_residual`), never the solver's own
recurrence.  The spellings used by the backend runners and the legacy
``pyqcu/testing`` reports are accepted as aliases
(``policy.OBSERVATION_ALIASES``): ``relative`` for ``relative_error``,
``rel_res``/``true_residual`` for ``relative_residual`` and ``gamma_dev`` for
``gamma_deviation``.

Skip tokens declared by each case (``Case.requires``) are metadata for
``--list`` and the report.  Enforcing them - probing the KUPL library, the
CUDA bridge, the device or the MPI size - is the runner module's job, because
only it knows how to probe its backend without disturbing it.  Two tokens are
*conditional* and therefore not listed as a requirement: ``mpi_grid`` (the
native runners skip when ``prod(--lattice-grid)`` does not match the MPI size;
the torch path ignores the grid and must not fail) and ``device_unavailable``
(the requested ``--device`` is not usable on this machine).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from . import policy
from .common import Case

__all__ = ["CASES", "BY_TAG", "TAGS", "cases", "get", "tags"]

#: Default per-case wall-clock budget (seconds).  Tier-0 cases are second-scale
#: at ``8x8x8x16``; the budget is a runaway guard, not a performance gate.
_QUICK = 120.0
_SOLVE = 300.0
_MG = 600.0
_ABI = 60.0


def _case(tag: str, runner: str, kind: str, *,
          requires: tuple[str, ...] = (),
          expect: Mapping[str, Mapping[str, object]],
          timeout: float) -> Case:
    """Build one tier-0 case, deriving ``backend`` from the tag prefix."""
    return Case(
        tag=tag,
        backend=tag.split("/", 1)[0],
        kind=kind,
        runner=runner,
        lattice=policy.QUICK_LATTICE,
        dtype=policy.QUICK_DTYPE,
        tier=0,
        requires=requires,
        expect=expect,
        timeout=timeout,
    )


#: The 28 tier-0 cases, in plan order.  The first 14 are the original matrix,
#: the next 5 are the gauge/Wuppertal/CG/clover additions, and the last 7
#: (2026-12-02) cover stout ``dir_ignore``, the NPU parity branch, the block
#: linear algebra, the Laplacian matvec/eigensolver and ``tr_lanczos(atol=...)``.
#: Runner strings are part of the public contract (``policy.TIER0_RUNNERS``
#: restates them; ``selfcheck`` compares).
CASES: tuple[Case, ...] = (
    _case(
        "torch/lattice", "torch_qcu:run_lattice", "lattice",
        expect=policy.RESIDUAL_GATES["lattice"],
        timeout=_QUICK,
    ),
    _case(
        "torch/dslash/wilson", "torch_qcu:run_dslash_wilson", "dslash",
        expect=policy.RESIDUAL_GATES["operator"],
        timeout=_QUICK,
    ),
    _case(
        "torch/dslash/parity", "torch_qcu:run_dslash_parity", "dslash",
        expect=policy.RESIDUAL_GATES["operator"],
        timeout=_QUICK,
    ),
    _case(
        "torch/dslash/clover", "torch_qcu:run_dslash_clover", "dslash",
        expect=policy.RESIDUAL_GATES["operator"],
        timeout=_QUICK,
    ),
    _case(
        "torch/smear/stout", "torch_qcu:run_smear_stout", "smear",
        expect=policy.RESIDUAL_GATES["smear"],
        timeout=_QUICK,
    ),
    _case(
        "torch/solve/bistabcg", "torch_qcu:run_solve_bistabcg", "solve",
        expect=policy.RESIDUAL_GATES["solver"],
        timeout=_SOLVE,
    ),
    _case(
        "torch/mg/legacy", "torch_qcu:run_mg_legacy", "mg",
        # The variant is explicit in the gate: a runner that silently falls
        # back to the default variant must not pass as a legacy check.
        expect={**policy.RESIDUAL_GATES["mg"], "variant": {"eq": "legacy"}},
        timeout=_MG,
    ),
    _case(
        "torch/mg/strict", "torch_qcu:run_mg_strict", "mg",
        expect={**policy.RESIDUAL_GATES["mg"], "variant": {"eq": "strict"}},
        timeout=_MG,
    ),
    _case(
        "kupl/abi/symbols", "kupl_qcu:run_abi_symbols", "abi",
        requires=("kupl_library",),
        expect=policy.RESIDUAL_GATES["abi"],
        timeout=_ABI,
    ),
    _case(
        "kupl/dslash/wilson", "kupl_qcu:run_dslash_wilson", "dslash",
        requires=("kupl_library", "mpi_single_rank"),
        expect=policy.RESIDUAL_GATES["operator"],
        timeout=_QUICK,
    ),
    _case(
        "kupl/solve/bistabcg", "kupl_qcu:run_solve_bistabcg", "solve",
        requires=("kupl_library", "mpi_single_rank"),
        expect=policy.RESIDUAL_GATES["native_solver"],
        timeout=_SOLVE,
    ),
    _case(
        "cuda/smoke/init_end", "cuda_qcu:run_smoke_init_end", "smoke",
        requires=("cuda_bridge", "cuda_device"),
        expect=policy.RESIDUAL_GATES["smoke"],
        timeout=_QUICK,
    ),
    _case(
        "cuda/dslash/wilson", "cuda_qcu:run_dslash_wilson", "dslash",
        requires=("cuda_bridge", "cuda_device"),
        expect=policy.RESIDUAL_GATES["operator"],
        timeout=_QUICK,
    ),
    _case(
        "cuda/solve/bistabcg", "cuda_qcu:run_solve_bistabcg", "solve",
        requires=("cuda_bridge", "cuda_device"),
        expect=policy.RESIDUAL_GATES["native_solver"],
        timeout=_SOLVE,
    ),
    _case(
        "torch/gauge/random", "torch_qcu:run_gauge_random", "gauge",
        expect=policy.RESIDUAL_GATES["gauge"],
        timeout=_QUICK,
    ),
    _case(
        "torch/smear/wuppertal", "torch_qcu:run_smear_wuppertal", "smear",
        expect=policy.RESIDUAL_GATES["smear"],
        timeout=_QUICK,
    ),
    _case(
        "torch/solve/cg", "torch_qcu:run_solve_cg", "solve",
        expect=policy.RESIDUAL_GATES["solver"],
        timeout=_SOLVE,
    ),
    _case(
        "kupl/dslash/clover", "kupl_qcu:run_dslash_clover", "dslash",
        requires=("kupl_library", "mpi_single_rank"),
        expect=policy.RESIDUAL_GATES["operator"],
        timeout=_QUICK,
    ),
    _case(
        "kupl/solve/cg", "kupl_qcu:run_solve_cg", "solve",
        requires=("kupl_library", "mpi_single_rank"),
        expect=policy.RESIDUAL_GATES["native_solver"],
        timeout=_SOLVE,
    ),
    # -- QUDA reference ------------------------------------------------------
    # The comparison object, not a fourth implementation: these rows answer
    # "what does QUDA produce for this gauge/source/mass/csw".  Both skip with
    # a named token when the PyQUDA wheel or the device is absent, so a
    # checkout without QUDA still runs the other three backends unchanged.
    _case(
        "quda/solve/bistabcg", "quda_qcu:run_solve_bistabcg", "quda_solve",
        requires=("quda_library", "quda_device", "mpi_single_rank"),
        expect=policy.RESIDUAL_GATES["quda_solve"],
        timeout=_SOLVE,
    ),
    _case(
        "quda/dslash/wilson", "quda_qcu:run_dslash_wilson", "quda_dslash",
        requires=("quda_library", "quda_device", "mpi_single_rank"),
        expect=policy.RESIDUAL_GATES["quda_dslash"],
        timeout=_QUICK,
    ),
    # -- 2026-12-02 capabilities ---------------------------------------------
    # Everything below covers a feature added this session that had no shipped
    # gate.  The kinds are new on purpose: a distinct ``kind`` gives each case
    # its own gate shape (``selfcheck._good_observation`` is keyed by kind) and
    # keeps them out of the ``--solver``/``--dslash`` tag filters, which are
    # documented to select solve/mg and dslash cases only.
    _case(
        "torch/smear/stout-dir-ignore",
        "torch_qcu:run_smear_stout_dir_ignore", "smear_dir_ignore",
        expect=policy.RESIDUAL_GATES["smear_dir_ignore"],
        timeout=_QUICK,
    ),
    _case(
        "torch/smear/stout-npu-parity",
        "torch_qcu:run_smear_stout_npu_parity", "smear_parity",
        expect=policy.RESIDUAL_GATES["smear_parity"],
        timeout=_QUICK,
    ),
    _case(
        "torch/tools/block-vdot", "torch_qcu:run_tools_block_vdot",
        "block_linalg",
        expect=policy.RESIDUAL_GATES["block_linalg"],
        timeout=_QUICK,
    ),
    _case(
        "torch/tools/laplacian-matvec",
        "torch_qcu:run_tools_laplacian_matvec", "laplacian",
        expect=policy.RESIDUAL_GATES["laplacian"],
        timeout=_QUICK,
    ),
    _case(
        "torch/solver/laplacian-eigen",
        "torch_qcu:run_solve_laplacian_eigen", "laplacian_eigen",
        expect=policy.RESIDUAL_GATES["laplacian_eigen"],
        timeout=_SOLVE,
    ),
    _case(
        "torch/solver/lanczos-atol", "torch_qcu:run_solve_lanczos_atol",
        "lanczos_atol",
        expect=policy.RESIDUAL_GATES["lanczos_atol"],
        timeout=_SOLVE,
    ),
    _case(
        "torch/solver/block-krylov", "torch_qcu:run_solve_block_krylov",
        "block_krylov",
        expect=policy.RESIDUAL_GATES["block_krylov"],
        timeout=_SOLVE,
    ),
)

# ---------------------------------------------------------------------------
# Why KUPL four-direction boundary phase is not a tier-0 case
# ---------------------------------------------------------------------------
# ``KUPL_BOUNDARY_PHASE="p_x,p_y,p_z,p_t"`` is read by
# ``cpp/kupl/qcu/src/lattice_geometry.cpp:52`` (declared in
# ``include/kupl/lattice_geometry.h``) with ``std::getenv`` on the first
# geometry construction of a process.  There *is* a second, in-process channel -
# a non-zero ``set_ptrs[81..84]`` wins over the environment
# (``lattice_geometry.cpp:36-51``, ``kSetPtrsBoundaryPhaseBase``) - but the file's
# own comment records that ``applyInitQcu -> LatticeSet`` does not yet thread
# that table into ``make_geometry()``, which is exactly why the environment path
# exists.  It cannot be exercised from this port:
#
# 1. **Process-level, one-shot.**  ``getenv`` is read once per process (the
#    geometry is cached), so a runner cannot flip it between the ``+1`` and
#    ``-1`` configurations of the same case; producing both would need a
#    subprocess per phase.  ``kupl_qcu.py`` has no subprocess-based environment
#    injection (its only ``subprocess`` use is ``nm`` for the ABI symbol set), and
#    adding one would make a tier-0 case depend on being able to ``exec`` a fresh
#    interpreter that resolves the same KUPL library - exactly the kind of
#    environment coupling ``policy.SKIP_TOKENS`` has no token for.
# 2. **Needs a rebuild.**  In this checkout KUPL reports
#    ``SKIP(kupl_library)`` (``libqcu.so`` fails to load: missing
#    ``GLIBCXX_3.4.20``), so no ``kupl/*`` case can run at all; and the phase
#    support only exists in a library built from the current ``cpp/kupl``
#    sources.  Asserting the semantics against a pre-existing ``.so`` would
#    silently prove nothing about the C++ changes.  A temporary
#    ``os.environ`` mutation from a runner is also not an option: the phase
#    affects the *cache* inside the loaded library, so a "restore afterwards"
#    probe would still leave the process in whichever geometry was built first.
# 3. **The positive signal already exists elsewhere.**  The reference-side
#    semantics (a ``-1`` component flips the hop that crosses that boundary, a
#    ``+1`` component leaves it periodic) *are* covered by
#    ``torch/tools/laplacian-matvec`` through
#    ``pyqcu.torch.tools._laplacian.laplacian_reference_matvec``, which
#    implements the same four-component convention in Python.  That case runs
#    everywhere and pins the convention; only the native C++ path stays
#    manual.
#
# Automating it needs a dedicated native integration test in the informal tree
# (``pyqcu/testing/kupl/``), which may spawn subprocesses with different
# environments - not this shipped port.

#: Tag -> case, for lookups from the CLI and the self-check.
BY_TAG: Mapping[str, Case] = MappingProxyType(
    {case.tag: case for case in CASES})

#: Declared tags in order.
TAGS: tuple[str, ...] = tuple(case.tag for case in CASES)



def cases() -> tuple[Case, ...]:
    """Return the full tier-0 case tuple (fresh tuple, same ``Case`` objects)."""
    return CASES


def tags() -> tuple[str, ...]:
    """Return every declared tag in declaration order."""
    return TAGS


def get(tag: str) -> Case:
    """Return the case registered under ``tag`` (``KeyError`` when unknown)."""
    return BY_TAG[tag]
