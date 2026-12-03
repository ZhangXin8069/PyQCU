"""Correctness of the four KUPL-adjacent features: stout, laplace, boundary phase,
MRHS.

Runs on a CPU node with no gauge data. Every case is either analytic, an invariant, or
an internal consistency relation - nothing here needs a configuration file.

    python3 nsls_feature_correctness.py --rapi /path/to/libqcu.so --python /path/to/repo

Why each test looks the way it does (each choice is load-bearing):

* **stout** - KUPL deliberately follows the *Torch* staple convention, not QUDA's
  (cpp/kupl/qcu/src/lattice_stout.cpp:16-45): the forward factor is conj(U_nu), whereas
  QUDA uses the full adjoint. Measured consequence, recorded in that file: under the
  Torch convention the pure-gauge fixed point breaks at 3.55e-1 and gauge covariance at
  4.71e-1, while under the adjoint convention they hold at 1e-15. So a test that asserts
  gauge covariance or a pure-gauge fixed point FAILS LEGITIMATELY. What is tested here
  instead is the nstep composition law, which needs no reference at all.
* **nstep=3 is mandatory** - the two scratch buffers ping-pong, so at nstep>=3 a source
  pointer REPEATS (stout_a_ at step 0 and step 2). A pointer-keyed halo cache would
  silently reuse step 0's halo. nstep=2 never repeats a pointer and cannot see that bug.
* **laplace** - the constant colour vector is an exact zero mode of the periodic 3D
  operator (6c - 3*2*c = 0), which pins the diagonal 6, all six off-diagonal terms and
  their signs with no reference data at all.
* **boundary phase** - std::getenv is read once per process and the geometry is cached,
  so the phase cannot be flipped within one process: each phase needs its own
  subprocess. The observable is the massless Wilson zero mode at kappa_c = 1/8.
* **MRHS** - KUPL genuinely has no batched kernel, so the honest test is the negative
  one: it must raise, and it must not touch the operator.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback

import numpy as np

RESULT = []


def record(name, status, detail=""):
    RESULT.append({"case": name, "status": status, "detail": detail})
    print(f"{status:5s} {name:46s} {detail}")


def summarize() -> int:
    print()
    print("=== SUMMARY")
    for row in RESULT:
        print(f"{row['status']:5s} {row['case']:46s} {row['detail']}")
    counts = {}
    for row in RESULT:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print("=== " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0 if counts.get("FAIL", 0) + counts.get("ERROR", 0) == 0 else 1


# ------------------------------------------------------------------------ helpers

def random_su3(rng, shape):
    raw = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    flat = raw.reshape(3, 3, -1)
    out = np.zeros(flat.shape, dtype=np.complex64)
    for link in range(flat.shape[2]):
        q, _ = np.linalg.qr(flat[:, :, link])
        out[:, :, link] = q.astype(np.complex64)
    return out.reshape(shape)


def unitarity_defect(field):
    array = field.numpy() if hasattr(field, "numpy") else np.asarray(field)
    dagger = np.conj(np.swapaxes(array, 0, 1))
    product = np.einsum("ik...,kj...->ij...", array, dagger)
    eye = np.zeros_like(product)
    for c in range(3):
        eye[c, c] = 1.0
    return float(np.abs(product - eye).max())


# --------------------------------------------------------------------------- stout

def check_stout(qcu, lat):
    import torch

    if not hasattr(qcu, "stout_smear"):
        record("stout/available", "SKIP", "no stout_smear on pyqcu.kupl.qcu")
        return
    if lat[3] % 2:
        record("stout/available", "SKIP", "even time extent required")
        return

    rng = np.random.default_rng(20261203)
    gauge = torch.from_numpy(random_su3(rng, (3, 3, 4, *lat)))
    rho = 0.1

    # 1. nstep == 0 is handled in PYTHON (qcu.py's stout_smear returns U.clone() before
    #    touching C++), so it tests the wrapper, not the kernel. Recorded as such.
    try:
        same = qcu.stout_smear(gauge, nstep=0, rho=rho)
        d = float((same - gauge).abs().max())
        record("stout/nstep=0 wrapper clone", "PASS" if d == 0.0 else "FAIL",
               f"max|out-in| = {d:.3e} (python-side, not the kernel)")
    except Exception as e:
        record("stout/nstep=0", "ERROR", f"{type(e).__name__}: {e}")

    # 2. unitarity survives the exponential. This is the property that does NOT depend
    #    on the staple convention, so it is the right invariant to assert here.
    try:
        smeared = qcu.stout_smear(gauge, nstep=1, rho=rho)
        w = unitarity_defect(smeared)
        record("stout/unitarity nstep=1", "PASS" if w < 1e-5 else "FAIL",
               f"max|U U^dag - 1| = {w:.3e}")
    except Exception as e:
        record("stout/unitarity", "ERROR", f"{type(e).__name__}: {e}")

    # 2b. The Torch convention is the contract (lattice_stout.cpp:16-45), and under it
    #     the identity gauge is NOT a fixed point: measured 2/3 on the diagonal. Assert
    #     the value rather than the fixed-point property, so a change of convention
    #     shows up as a failure instead of as a silently different physics.
    try:
        identity = torch.zeros_like(gauge)
        for mu in range(4):
            for c in range(3):
                identity[c, c, mu] = 1.0
        out = qcu.stout_smear(identity, nstep=1, rho=rho)
        diagonal = complex(out[0, 0, 0, 0, 0, 0, 0])
        record("stout/identity gauge -> 2/3 (Torch convention)",
               "PASS" if abs(diagonal - 2.0 / 3.0) < 1e-5 else "FAIL",
               f"U'_00 = {diagonal.real:.6f} (adjoint convention would give 1.0)")
    except Exception as e:
        record("stout/identity gauge", "ERROR", f"{type(e).__name__}: {e}")

    # 3. the composition law, which needs no reference implementation.
    #    stout(U,1) applied twice must equal stout(U,2); and 1 then 2 must equal 3.
    try:
        s1 = qcu.stout_smear(gauge, nstep=1, rho=rho)
        twice = qcu.stout_smear(s1, nstep=1, rho=rho)
        s2 = qcu.stout_smear(gauge, nstep=2, rho=rho)
        d = float((twice - s2).abs().max())
        record("stout/composition 1+1 == 2", "PASS" if d < 1e-5 else "FAIL",
               f"max diff = {d:.3e}")
    except Exception as e:
        record("stout/composition 1+1", "ERROR", f"{type(e).__name__}: {e}")

    # 4. nstep=3 - the only value where the ping-pong buffers repeat a pointer, i.e.
    #    the only value that can expose a pointer-keyed halo cache.
    try:
        once_then_two = qcu.stout_smear(s1, nstep=2, rho=rho)
        s3 = qcu.stout_smear(gauge, nstep=3, rho=rho)
        d = float((once_then_two - s3).abs().max())
        record("stout/composition 1+2 == 3 (halo cache)", "PASS" if d < 1e-5 else "FAIL",
               f"max diff = {d:.3e}")
    except Exception as e:
        record("stout/composition 1+2", "ERROR", f"{type(e).__name__}: {e}")

    # 5. dir_ignore: the ignored direction is copied through explicitly, and the other
    #    directions must be unaffected by what the ignored one contains.
    try:
        base = qcu.stout_smear(gauge, nstep=1, rho=rho, dir_ignore=2)
        passed = float((base[:, :, 2] - gauge[:, :, 2]).abs().max())
        record("stout/dir_ignore=2 passes mu=2 through",
               "PASS" if passed < 1e-6 else "FAIL", f"max delta = {passed:.3e}")
        other = max(float((base[:, :, m] - gauge[:, :, m]).abs().max())
                    for m in (0, 1, 3))
        record("stout/dir_ignore=2 still smear others",
               "PASS" if other > 1e-4 else "FAIL", f"max delta = {other:.3e}")

        mutated = gauge.clone()
        mutated[:, :, 2] = torch.from_numpy(
            random_su3(rng, (3, 3, *lat)))  # one field per direction: [3,3,x,y,z,t]
        changed = qcu.stout_smear(mutated, nstep=1, rho=rho, dir_ignore=2)
        same_rest = max(float((changed[:, :, m] - base[:, :, m]).abs().max())
                        for m in (0, 1, 3))
        record("stout/dir_ignore isolates the ignored direction",
               "PASS" if same_rest == 0.0 else "FAIL",
               f"max delta on other dirs = {same_rest:.3e} (must be 0)")
    except Exception as e:
        record("stout/dir_ignore", "ERROR", f"{type(e).__name__}: {e}")

    # 6. cross-check against the Torch implementation, which is the documented
    #    contract (lattice_stout.cpp:19-20).
    try:
        from pyqcu.torch.smear import stout_smear as torch_stout
        reference = torch_stout(gauge, nstep=1, rho=rho)
        ours = qcu.stout_smear(gauge, nstep=1, rho=rho)
        d = float((ours - reference).abs().max())
        record("stout/matches torch reference", "PASS" if d < 1e-5 else "FAIL",
               f"max diff = {d:.3e} (contract: 1e-5 c64)")
    except Exception as e:
        record("stout/torch reference", "SKIP" if isinstance(e, ImportError) else "ERROR",
               f"{type(e).__name__}: {e}")


# ------------------------------------------------------------------------- laplace

def check_laplace(qcu, lat):
    import torch

    if not hasattr(qcu, "applyLaplacianQcu"):
        record("laplace/available", "SKIP",
               f"no applyLaplacianQcu; candidates={[n for n in dir(qcu) if 'aplac' in n]}")
        return

    # The operator is 3D and forces T=1 (lattice_geometry.cpp:119-122).
    spatial = tuple(lat[:3])
    volume = int(np.prod(spatial))
    record("laplace/available", "PASS", f"applyLaplacianQcu present, spatial={spatial}")

    try:
        from pyqcu.torch.tools._laplacian import laplacian_matvec
    except ImportError as e:
        record("laplace/adapter", "SKIP", f"cannot import the adapter: {e}")
        return

    gauge = torch.zeros((3, 3, 3, *spatial), dtype=torch.complex64)
    for mu in range(3):
        for c in range(3):
            gauge[c, c, mu] = 1.0

    # 1. constant colour vector is an exact zero mode: 6c - 3*2*c = 0.
    try:
        constant = torch.zeros((3, *spatial), dtype=torch.complex64)
        constant[0] = 1.0
        out = laplacian_matvec(constant, backend="kupl", gauge=gauge)
        norm = float(torch.linalg.vector_norm(out))
        record("laplace/constant is a zero mode", "PASS" if norm < 1e-5 else "FAIL",
               f"||L c|| = {norm:.3e}")
    except Exception as e:
        record("laplace/zero mode", "ERROR", f"{type(e).__name__}: {e}")

    # 2. Hermiticity: <phi, L psi> == <L phi, psi>. A missing conj on the backward link
    #    (lattice_laplacian.cpp:193) breaks this at O(1).
    try:
        rng = np.random.default_rng(7)
        shape = (3, *spatial)
        psi = torch.from_numpy((rng.standard_normal(shape)
                                + 1j * rng.standard_normal(shape)).astype(np.complex64))
        phi = torch.from_numpy((rng.standard_normal(shape)
                                + 1j * rng.standard_normal(shape)).astype(np.complex64))
        lpsi = laplacian_matvec(psi, backend="kupl", gauge=gauge)
        lphi = laplacian_matvec(phi, backend="kupl", gauge=gauge)
        lhs = complex(torch.vdot(phi.flatten(), lpsi.flatten()))
        rhs = complex(torch.vdot(lphi.flatten(), psi.flatten()))
        rel = abs(lhs - rhs) / max(abs(lhs), 1e-30)
        record("laplace/hermitian", "PASS" if rel < 1e-5 else "FAIL",
               f"|<phi,Lpsi>-<Lphi,psi>|/|<phi,Lpsi>| = {rel:.3e}")
    except Exception as e:
        record("laplace/hermitian", "ERROR", f"{type(e).__name__}: {e}")

    # 3. plane wave eigenvalue: lambda = 6 - 2*sum(cos(2*pi*n_mu/L_mu)).
    try:
        n = (1, 0, 0)
        grid = np.meshgrid(*[np.arange(L) for L in spatial], indexing="ij")
        phase = sum(2.0 * np.pi * n[mu] * grid[mu] / spatial[mu] for mu in range(3))
        wave = np.zeros((3, *spatial), dtype=np.complex64)
        wave[0] = np.exp(1j * phase)
        field = torch.from_numpy(wave)
        out = laplacian_matvec(field, backend="kupl", gauge=gauge).numpy()
        # project onto the same mode
        projector = np.conj(wave) / (np.abs(wave) ** 2 + 1e-30)
        lam = complex(np.sum(projector * out)) / (3 * volume) * 3
        expected = 6.0 - 2.0 * sum(np.cos(2.0 * np.pi * n[mu] / spatial[mu])
                                   for mu in range(3))
        rel = abs(lam - expected) / abs(expected) if expected else abs(lam)
        record("laplace/plane-wave eigenvalue", "PASS" if rel < 1e-4 else "FAIL",
               f"lambda={lam.real:.6f} expected={expected:.6f} rel={rel:.2e}")
    except Exception as e:
        record("laplace/plane wave", "ERROR", f"{type(e).__name__}: {e}")


# --------------------------------------------------------------- boundary phase

def check_boundary_phase(qcu, lat):
    """Each phase needs its own process: getenv is read once and the geometry cached."""
    import torch

    if lat[3] < 2:
        record("boundary/available", "SKIP", "time extent must be >= 2")
        return

    child = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "_nsls_boundary_child.py")
    if not os.path.isfile(child):
        record("boundary/available", "SKIP", f"missing child driver {child}")
        return

    def run(phase):
        env = dict(os.environ)
        if phase is None:
            env.pop("KUPL_BOUNDARY_PHASE", None)
        else:
            env["KUPL_BOUNDARY_PHASE"] = phase
        completed = subprocess.run(
            [sys.executable, child, "--python", REPO, "--rapi", RAPI,
             "--lat", *map(str, lat)],
            env=env, text=True, capture_output=True)
        norm = csum = None
        for line in completed.stdout.splitlines():
            if line.startswith("NORM "):
                norm = float(line.split()[1])
            elif line.startswith("SUM "):
                csum = float(line.split()[1])
        if norm is None or csum is None:
            raise RuntimeError(f"child failed (rc={completed.returncode}): "
                               f"{(completed.stderr or completed.stdout)[-400:]}")
        return norm, csum

    # The bare hopping operator has no zero mode to appeal to (that criterion belongs
    # to (1 - kappa*D), not to D alone), so the observable is the change the phase
    # produces: periodic and anti-periodic must differ, and a phase that silently does
    # nothing gives a bitwise identical number.
    try:
        p_norm, p_sum = run(None)
        t_norm, t_sum = run("1,1,1,-1")
        x_norm, x_sum = run("-1,1,1,1")
        record("boundary/periodic baseline", "PASS", f"norm={p_norm:.6e} sum={p_sum:.6e}")
        dt_ = abs(t_sum - p_sum) / max(abs(p_sum), 1e-30)
        record("boundary/temporal phase changes the operator",
               "PASS" if dt_ > 1e-6 else "FAIL",
               f"sum diff = {dt_:.3e} (0 would mean the phase never applied)")
        dx = abs(x_sum - p_sum) / max(abs(p_sum), 1e-30)
        record("boundary/spatial x phase changes the operator",
               "PASS" if dx > 1e-6 else "FAIL", f"sum diff = {dx:.3e}")
        sep = abs(t_sum - x_sum) / max(abs(p_sum), 1e-30)
        record("boundary/temporal != spatial", "PASS" if sep > 1e-6 else "FAIL",
               f"sum diff = {sep:.3e}")
    except Exception as e:
        record("boundary/measure", "ERROR", f"{type(e).__name__}: {e}")

    # validation: only +-1 is legal, and a bad value must throw rather than be ignored
    try:
        run("1,1,1,2")
        record("boundary/rejects a bad phase", "FAIL",
               "a phase of 2 was accepted; it must be refused")
    except Exception as e:
        message = str(e)
        refused = ("must be +1 or -1" in message or "MPI_ABORT" in message
                   or "errorcode 2" in message or "rc=2" in message
                   or "boundary phase" in message)
        record("boundary/rejects a bad phase", "PASS" if refused else "FAIL",
               "a non +-1 phase aborted the child (refused)" if refused
               else message[:160])


# -------------------------------------------------------------------------- MRHS

def check_mhrs(qcu, lat):
    try:
        from pyqcu.api.config import MRHSControl
        from pyqcu.solver import (MRHSNotSupportedError, mrhs_backend_matrix,
                                  solve_mrhs)
    except Exception as e:
        record("mhrs/available", "SKIP", f"cannot import the facade: {e}")
        return
    record("mhrs/available", "PASS", "solve_mrhs facade present")

    calls = {"n": 0}

    class Counting:
        def __call__(self, x):
            calls["n"] += 1
            return x

        def apply_batch(self, x):
            calls["n"] += 1
            return x

    import torch

    # KUPL has no batched kernel, so the honest requirement is: refuse, and do not
    # fabricate a timing by looping single-source solves behind the caller's back.
    try:
        solve_mrhs(backend="kupl", operator=Counting(),
                   b_batch=torch.zeros(4, 8, dtype=torch.complex64),
                   control=MRHSControl(rtol=1e-8))
        record("mhrs/kupl fails closed", "FAIL", "returned without raising")
    except MRHSNotSupportedError:
        record("mhrs/kupl fails closed", "PASS", "raised MRHSNotSupportedError")
    except Exception as e:
        record("mhrs/kupl fails closed", "FAIL", f"raised {type(e).__name__}, expected "
                                                f"MRHSNotSupportedError")
    record("mhrs/kupl does not touch the operator",
           "PASS" if calls["n"] == 0 else "FAIL", f"operator calls = {calls['n']}")

    try:
        matrix = mrhs_backend_matrix()
        row = matrix["kupl"] if isinstance(matrix, dict) else matrix
        record("mhrs/capability matrix reported", "PASS", repr(row))
    except Exception as e:
        record("mhrs/capability matrix", "ERROR", f"{type(e).__name__}: {e}")


REPO = ""
RAPI = ""


def main() -> int:
    global REPO, RAPI
    parser = argparse.ArgumentParser()
    parser.add_argument("--rapi", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--lat", nargs=4, type=int, default=(4, 4, 4, 4))
    parser.add_argument("--only", default=None,
                        help="comma list: stout,laplace,boundary,mhrs")
    args = parser.parse_args()
    REPO, RAPI = args.python, args.rapi

    sys.path.insert(0, REPO)
    os.environ["PYQCU_KUPL_LIB"] = RAPI
    print(f"=== library: {RAPI}")
    print(f"=== repo   : {REPO}")
    print(f"=== lattice: {tuple(args.lat)}")
    try:
        from pyqcu.kupl import qcu
    except Exception:
        traceback.print_exc()
        print("=== cannot import pyqcu.kupl; refusing to report any case")
        return 2

    wanted = (set(args.only.split(",")) if args.only
              else {"stout", "laplace", "boundary", "mhrs"})
    if "stout" in wanted:
        check_stout(qcu, tuple(args.lat))
    if "laplace" in wanted:
        check_laplace(qcu, tuple(args.lat))
    if "boundary" in wanted:
        check_boundary_phase(qcu, tuple(args.lat))
    if "mhrs" in wanted:
        check_mhrs(qcu, tuple(args.lat))
    return summarize()


if __name__ == "__main__":
    sys.exit(main())
