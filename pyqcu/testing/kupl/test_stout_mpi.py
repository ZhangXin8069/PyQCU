#!/usr/bin/env python3
"""KUPL (pure CPU) stout smearing: MPI rank-decomposition equivalence gate.

``stout`` is a purely *local* operation: the staple of a site only touches that
site's nearest neighbours in the 4 directions, so a rank decomposition may only
change *which process* evaluates a given site, never the value.  This test
therefore asserts the strongest possible statement for every configuration:

* the assembled multi-rank result equals the single-rank result **bit for bit**
  (``max|diff| == 0.0``), and
* it also agrees with the MPI-free Torch reference (``1e-5`` c64 / ``1e-12``
  c128), which is the numerically independent gate, and
* the output stays unitary.

The script is launched *under* ``mpirun``; every rank re-generates the identical
global gauge field from a fixed seed (cheap for the lattice sizes used here),
keeps its own slab, calls :func:`pyqcu.kupl.qcu.stout_smear`, and the slabs are
gathered back into a global field on rank 0 for the comparison.

Usage (from the repository root)::

    PYQCU_PROCESS_GRID=2,2,1,1 mpirun -np 4 python -B \
        pyqcu/testing/kupl/test_stout_mpi.py \
        --lattice 4 4 4 8 --grid 2 2 1 1 --dtype c64 --dir-ignore 4 \
        --reference data/tmp/kupl_stout_mpi/ref_np1_c64_l4448_di4.npz

Rank 0 prints one JSON document; the process exit code is non-zero if any rank
reported a FAIL.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def random_su3(rng: np.random.Generator, shape) -> np.ndarray:
    """Haar-ish random SU(3) field of shape ``(..., 3, 3)`` (QR projection)."""
    raw = (rng.normal(size=(*shape, 3, 3)) +
           1j * rng.normal(size=(*shape, 3, 3)))
    q, r = np.linalg.qr(raw)
    diagonal = np.diagonal(r, axis1=-2, axis2=-1)
    return q * (diagonal / np.abs(diagonal))[..., None, :]


def to_pyqcu(raw: np.ndarray) -> np.ndarray:
    """``[dir,x,y,z,t,3,3]`` -> PyQCU ``[3,3,4,x,y,z,t]``."""
    return np.ascontiguousarray(np.moveaxis(raw, (5, 6), (0, 1)))


def global_gauge(lattice, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return to_pyqcu(random_su3(rng, (4, *lattice)))


def unitarity_error(field: np.ndarray) -> float:
    """``max|U^dagger U - I|`` over ``[3,3,4,x,y,z,t]``."""
    matrix = np.moveaxis(field, (0, 1), (-2, -1))
    product = np.einsum("...ij,...jk->...ik",
                        np.conj(np.swapaxes(matrix, -1, -2)), matrix)
    return float(np.abs(product - np.eye(3)).max())


def plaquette(field: np.ndarray) -> float:
    """Lattice-average plaquette, independent of any backend."""
    matrix = np.moveaxis(field, (0, 1), (-2, -1))
    total, count = 0.0, 0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            term = np.einsum("...ij,...jk->...ik", matrix[mu],
                             np.roll(matrix[nu], -1, mu))
            term = np.einsum("...ij,...jk->...ik", term,
                             np.roll(np.conj(np.swapaxes(matrix[mu], -1, -2)),
                                     -1, nu))
            term = np.einsum("...ij,...jk->...ik", term,
                             np.conj(np.swapaxes(matrix[nu], -1, -2)))
            total += np.trace(term, axis1=-2, axis2=-1).real.mean()
            count += 1
    return float(total / count / 3.0)


def relative_error(left: np.ndarray, right: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(right)), np.finfo(float).tiny)
    return float(np.linalg.norm(left - right) / denominator)


def site_field(lattice, seed: int) -> np.ndarray:
    """Random SU(3) per site, ``[3,3,x,y,z,t]`` (no direction axis)."""
    rng = np.random.default_rng(seed)
    return to_pyqcu(random_su3(rng, (1, *lattice)))[:, :, 0]


def gauge_transform(field: np.ndarray, g: np.ndarray) -> np.ndarray:
    """``U_mu(x) -> g(x) U_mu(x) g(x+mu)^dagger`` on ``[3,3,4,x,y,z,t]``."""
    matrix = np.moveaxis(field, (0, 1), (-2, -1))
    g_matrix = np.moveaxis(g, (0, 1), (-2, -1))
    out = np.empty_like(matrix)
    for mu in range(4):
        g_shift = np.roll(g_matrix, -1, mu)
        # out[i,l] = g[i,j] U[j,k] conj(g_shift[l,k])
        out[mu] = np.einsum("...ij,...jk,...lk->...il",
                            g_matrix, matrix[mu], g_shift.conj())
    return np.ascontiguousarray(np.moveaxis(out, (-2, -1), (0, 1)))


def local_slices(coord, local):
    return tuple(slice(coord[index] * local[index],
                       (coord[index] + 1) * local[index])
                 for index in range(4))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lattice", nargs=4, type=int, required=True,
                        help="global lattice extent Lx Ly Lz Lt")
    parser.add_argument("--grid", nargs=4, type=int, required=True,
                        help="process grid px py pz pt (product == MPI size)")
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    parser.add_argument("--dir-ignore", type=int, default=4)
    parser.add_argument("--nstep", type=int, default=1)
    parser.add_argument("--rho", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--reference", type=Path, default=None,
                        help="npz holding the single-rank global result; "
                             "written when missing (np=1) and compared otherwise")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-torch", action="store_true",
                        help="skip the MPI-free Torch reference (np>1 runs of "
                             "a matrix where it was already checked by np=1)")
    parser.add_argument("--staple-convention", choices=("quda", "legacy"),
                        default="quda")
    parser.add_argument("--covariance-probe", action="store_true",
                        help="extra gauge-covariance proof under MPI: smear a "
                             "gauge-transformed field and require "
                             "S(GU) == G S(U) (relative error ~1e-15 for the "
                             "'quda' convention, O(1) for 'legacy')")
    parser.add_argument("--independence-probe", action="store_true",
                        help="extra dir_ignore proof: replace the ignored "
                             "direction of the global gauge with a different "
                             "random SU(3) field and require every other "
                             "direction's output to stay bit-identical")
    args = parser.parse_args(argv)

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    lattice = tuple(args.lattice)
    grid = tuple(args.grid)
    if int(np.prod(grid)) != size:
        raise SystemExit(f"grid product {int(np.prod(grid))} != MPI size {size}")
    local = tuple(lattice[index] // grid[index] for index in range(4))
    if any(lattice[index] % grid[index] for index in range(4)):
        raise SystemExit("global extent must be divisible by the process grid")
    if any(value % 2 for value in local):
        raise SystemExit(f"KUPL requires even local extents, got {local}")

    # The library reads the process grid from PYQCU_PROCESS_GRID (falling back to
    # pyqcu.tools.give_grid_size, whose factorisation sorts the axes ascending).
    # Make sure the harness and the library cannot disagree about the
    # decomposition: silently testing a different grid than the one requested
    # would make "bit-identical to np=1" meaningless.
    from pyqcu.tools import give_grid_size

    override = os.environ.get("PYQCU_PROCESS_GRID", "").strip()
    if override:
        library_grid = [int(value) for value in override.split(",")]
    else:
        library_grid = [int(value) for value in give_grid_size()]
    if library_grid != list(grid):
        expected = ",".join(str(value) for value in grid)
        raise SystemExit(
            f"library process grid {library_grid} does not match --grid "
            f"{list(grid)} (set PYQCU_PROCESS_GRID={expected!r})")

    dtype = np.dtype(np.complex64 if args.dtype == "c64" else np.complex128)
    tolerance_rel = 1e-5 if args.dtype == "c64" else 1e-12
    tolerance_unit = 1e-5 if args.dtype == "c64" else 1e-12

    started = time.perf_counter()
    gauge_global = global_gauge(lattice, args.seed).astype(dtype, copy=False)
    coordinate = tuple(int(value) for value in
                       np.unravel_index(rank, grid, order="C"))
    slab = local_slices(coordinate, local)
    gauge_local = np.ascontiguousarray(gauge_global[(slice(None), slice(None),
                                                     slice(None), *slab)])

    import torch
    from pyqcu.kupl import qcu as kupl_qcu

    gauge_t = torch.from_numpy(gauge_local.copy())
    call_started = time.perf_counter()
    local_out = kupl_qcu.stout_smear(gauge_t, nstep=args.nstep, rho=args.rho,
                                     dir_ignore=args.dir_ignore,
                                     staple_convention=args.staple_convention
                                     ).numpy()
    call_seconds = time.perf_counter() - call_started
    gather_started = time.perf_counter()
    gathered = comm.gather(local_out, root=0)
    gather_seconds = time.perf_counter() - gather_started

    # --- gauge-covariance probe under MPI ---------------------------------
    # S(g U) must equal g S(U) for every site, *including* the ones whose
    # staple reaches across a rank face: those links come from the halo, so a
    # halo packing/indexing error that is invisible on an interior site shows
    # up here as an O(1) violation once the transformation is non-trivial at
    # the boundary.  `g` is a random SU(3) per site, so it is O(1) at every
    # face by construction.
    covariance_out = None
    covariance_seconds = None
    if args.covariance_probe:
        transform_global = site_field(lattice, args.seed + 11)
        transformed_global = gauge_transform(
            gauge_global.astype(np.complex128),
            transform_global.astype(np.complex128)).astype(dtype, copy=False)
        transformed_local = np.ascontiguousarray(
            transformed_global[(slice(None), slice(None), slice(None), *slab)])
        covariance_started = time.perf_counter()
        covariance_local = kupl_qcu.stout_smear(
            torch.from_numpy(transformed_local.copy()), nstep=args.nstep,
            rho=args.rho, dir_ignore=args.dir_ignore,
            staple_convention=args.staple_convention).numpy()
        covariance_seconds = time.perf_counter() - covariance_started
        covariance_out = comm.gather(covariance_local, root=0)

    # --- convention-independent dir_ignore probe -------------------------
    # Re-run with a *different* random SU(3) field in the ignored direction.
    # If `dir_ignore` is honoured, every other direction's output must be
    # bit-identical, because the ignored direction appears in no staple of any
    # smoothed direction.  This is the MPI analogue of V5 in the single-rank
    # gate and needs no knowledge of the staple/transpose convention.
    probe_out = None
    probe_seconds = None
    if args.independence_probe:
        if not (0 <= args.dir_ignore <= 3):
            raise SystemExit("--independence-probe needs dir_ignore in 0..3")
        rng = np.random.default_rng(args.seed + 7)
        perturbed_global = np.array(gauge_global, copy=True)
        perturbed_global[:, :, args.dir_ignore] = to_pyqcu(
            random_su3(rng, (1, *lattice)))[:, :, 0]
        perturbed_local = np.ascontiguousarray(
            perturbed_global[(slice(None), slice(None), slice(None), *slab)])
        probe_started = time.perf_counter()
        probe_local = kupl_qcu.stout_smear(
            torch.from_numpy(perturbed_local.copy()), nstep=args.nstep,
            rho=args.rho, dir_ignore=args.dir_ignore).numpy()
        probe_seconds = time.perf_counter() - probe_started
        probe_out = comm.gather(probe_local, root=0)

    status = "PASS"
    failures: list[str] = []
    # Collective reductions must be entered by every rank, so they stay outside
    # the `rank == 0` block.
    probe_seconds_max = (comm.allreduce(probe_seconds, op=MPI.MAX)
                         if probe_seconds is not None else None)
    # Same rule as above: the reduction must be entered by every rank, so it
    # cannot live inside the `rank == 0` diagnostic block (a rank-0-only
    # Allreduce is a deadlock, not a slow path).
    covariance_seconds_max = (comm.allreduce(covariance_seconds, op=MPI.MAX)
                              if covariance_seconds is not None else None)
    payload: dict = {
        "lattice": list(lattice),
        "grid": list(grid),
        "local": list(local),
        "ranks": size,
        "dtype": args.dtype,
        "dir_ignore": args.dir_ignore,
        "nstep": args.nstep,
        "rho": args.rho,
        "seed": args.seed,
        "staple_convention": args.staple_convention,
        "library": str(kupl_qcu.library_path()),
        "call_seconds_max_rank": comm.allreduce(call_seconds, op=MPI.MAX),
        "gather_seconds": gather_seconds,
        "elapsed_seconds": time.perf_counter() - started,
    }

    if rank == 0:
        assembled = np.empty((3, 3, 4, *lattice), dtype=dtype)
        for other_rank, block in enumerate(gathered):
            other_coordinate = tuple(int(value) for value in
                                     np.unravel_index(other_rank, grid,
                                                      order="C"))
            assembled[(slice(None), slice(None), slice(None),
                       *local_slices(other_coordinate, local))] = block

        payload["unitarity"] = unitarity_error(assembled)
        payload["plaquette"] = plaquette(assembled)
        if not payload["unitarity"] < tolerance_unit:
            failures.append(
                f"unitarity {payload['unitarity']:.6e} >= {tolerance_unit:.1e}")

        # --- dir_ignore semantics, checked on the assembled MPI result ----
        if 0 <= args.dir_ignore <= 3:
            payload["ignored_direction_max_abs_vs_input"] = float(
                np.abs(assembled[:, :, args.dir_ignore] -
                       gauge_global[:, :, args.dir_ignore]).max())
            if payload["ignored_direction_max_abs_vs_input"] != 0.0:
                failures.append(
                    "ignored direction was modified: max|out-in|="
                    f"{payload['ignored_direction_max_abs_vs_input']:.6e}")
            payload["smoothed_directions_min_change"] = min(
                float(np.abs(assembled[:, :, mu] -
                             gauge_global[:, :, mu]).max())
                for mu in range(4) if mu != args.dir_ignore)

        if covariance_out is not None:
            covariance_assembled = np.empty_like(assembled)
            for other_rank, block in enumerate(covariance_out):
                other_coordinate = tuple(int(value) for value in
                                         np.unravel_index(other_rank, grid,
                                                          order="C"))
                covariance_assembled[
                    (slice(None), slice(None), slice(None),
                     *local_slices(other_coordinate, local))] = block
            # Reference: g S(U), i.e. transform the *already assembled* output.
            expected = gauge_transform(
                assembled.astype(np.complex128),
                transform_global.astype(np.complex128)).astype(dtype,
                                                              copy=False)
            payload["covariance_seconds_max_rank"] = covariance_seconds_max
            payload["covariance_rel_err"] = relative_error(
                covariance_assembled.astype(np.complex128),
                expected.astype(np.complex128))
            payload["covariance_max_abs"] = float(
                np.abs(covariance_assembled - expected).max())
            # 'quda' must be covariant at machine precision; 'legacy' must NOT
            # be, so a broken `staple_convention` plumbing (Python passing the
            # wrong selector, or the C++ side ignoring it) is caught in both
            # directions instead of only one.
            want = 1e-12 if args.dtype == "c128" else 1e-5
            if args.staple_convention == "quda":
                if not payload["covariance_rel_err"] < want:
                    failures.append(
                        f"gauge covariance broken under MPI: rel="
                        f"{payload['covariance_rel_err']:.6e} >= {want:.1e}")
            else:
                if not payload["covariance_rel_err"] > 1e-2:
                    failures.append(
                        "'legacy' staple convention unexpectedly covariant "
                        f"(rel={payload['covariance_rel_err']:.6e}); the "
                        "staple_convention selector did not reach the kernel")

        if probe_out is not None:
            probe_assembled = np.empty_like(assembled)
            for other_rank, block in enumerate(probe_out):
                other_coordinate = tuple(int(value) for value in
                                         np.unravel_index(other_rank, grid,
                                                          order="C"))
                probe_assembled[(slice(None), slice(None), slice(None),
                                 *local_slices(other_coordinate, local))] = \
                    block
            payload["probe_seconds_max_rank"] = probe_seconds_max
            payload["probe_max_abs_ignored_direction"] = float(
                np.abs(probe_assembled[:, :, args.dir_ignore]).max())
            kept = [mu for mu in range(4) if mu != args.dir_ignore]
            payload["probe_max_abs_smoothed_directions"] = float(
                np.abs(probe_assembled - assembled)[:, :, kept].max())
            if payload["probe_max_abs_smoothed_directions"] != 0.0:
                failures.append(
                    "dir_ignore leaked the ignored direction into the other "
                    "staples: max|diff|="
                    f"{payload['probe_max_abs_smoothed_directions']:.6e}")

        # --- independent MPI-free reference (Torch backend) ---------------
        if not args.no_torch:
            from pyqcu.torch.smear import stout_smear as torch_stout
            reference = torch_stout(
                torch.from_numpy(gauge_global.copy()), nstep=args.nstep,
                rho=args.rho, dir_ignore=args.dir_ignore,
                staple_convention=args.staple_convention).numpy()
            payload["max_abs_vs_torch"] = float(
                np.abs(assembled - reference).max())
            payload["rel_vs_torch"] = relative_error(assembled, reference)
            if not payload["rel_vs_torch"] < tolerance_rel:
                failures.append(
                    f"rel_vs_torch {payload['rel_vs_torch']:.6e} >= "
                    f"{tolerance_rel:.1e}")

        # --- single-rank KUPL result, bit-exact requirement ---------------
        if args.reference is not None:
            if size == 1:
                args.reference.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(args.reference, field=assembled,
                                    lattice=np.asarray(lattice),
                                    dtype=np.asarray(args.dtype),
                                    dir_ignore=np.asarray(args.dir_ignore),
                                    nstep=np.asarray(args.nstep),
                                    rho=np.asarray(args.rho),
                                    seed=np.asarray(args.seed),
                                    staple_convention=np.asarray(
                                        args.staple_convention))
                payload["reference_written"] = str(args.reference)
            else:
                if not args.reference.is_file():
                    failures.append(
                        f"missing single-rank reference {args.reference}")
                else:
                    stored = np.load(args.reference)["field"]
                    difference = assembled - stored
                    payload["max_abs_vs_np1"] = float(np.abs(difference).max())
                    payload["rel_vs_np1"] = relative_error(assembled, stored)
                    payload["bitwise_identical_to_np1"] = bool(
                        np.array_equal(assembled, stored))
                    payload["nonzero_sites_vs_np1"] = int(
                        np.count_nonzero(np.abs(difference).max(
                            axis=(0, 1, 2))))
                    if not payload["bitwise_identical_to_np1"]:
                        failures.append(
                            "not bitwise identical to the single-rank result: "
                            f"max|diff|={payload['max_abs_vs_np1']:.6e} at "
                            f"{payload['nonzero_sites_vs_np1']} site(s)")
                    # per-direction breakdown: an exponential/staple error at a
                    # domain face would concentrate in one direction, a halo
                    # packing error generally shows up in the direction that was
                    # decomposed.
                    payload["max_abs_by_direction"] = [
                        float(np.abs(difference[:, :, mu]).max())
                        for mu in range(4)]
                    if payload["nonzero_sites_vs_np1"]:
                        worst = np.unravel_index(
                            int(np.argmax(np.abs(difference))), difference.shape)
                        payload["worst_index"] = [int(value) for value in worst]

        payload["failures"] = failures
        payload["status"] = "PASS" if not failures else "FAIL"

    payload = comm.bcast(payload if rank == 0 else None, root=0)
    failed = 0 if payload["status"] == "PASS" else 1
    failed = comm.allreduce(failed, op=MPI.SUM)

    if rank == 0:
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2) + "\n",
                                  encoding="utf-8")
        print(json.dumps(payload, indent=2))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
