"""quda_comparison quda/PyQUDA-side comparison runner (target b auxiliary target a).

Prerequisite: quda built and installed to $QUDA_INSTALL, PyQUDA reinstalled successfully with QUDA_PATH pointing to that install.
Usage:
  python pyqcu/testing/qcu/strict/quda_comparison/run_quda_py.py --case solve|mg|all [--nvec 24]
Comparison input: out/gauge_qdp_c64.npy and out/qcu_clover_solve.npz (produced by run_qcu_ops.py).
"""
import argparse
import os
import sys
import json
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent / "out"


def save_result(name, payload):
    path = OUT / f"{name}.json"
    payload = dict(payload)
    payload["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float))
    print(f"[result] {path}")
    return path


def build_core(lat_xyzt):
    # PyQUDA's QUDA library expects QMP to be initialized before its first
    # communicator query.  Reuse the benchmark's audited FUNNELED bootstrap;
    # importing PyQUDA first makes the QMP error irreversible.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pyqcu.testing.qcu.strict.quda_comparison import bench_strict_vs_quda as bench
    runtime = bench._prepare_quda_reduction_runtime()
    bench._initialize_quda_qmp_runtime(runtime)

    import pyquda
    import pyquda_utils.core as core
    pyquda.init(grid_size=[1, 1, 1, 1], latt_size=list(lat_xyzt), backend="torch",
                backend_target="cuda", enable_nvshmem=False)
    return core


def make_info(core, lat_xyzt):
    # t_boundary=+1 (periodic) consistent with PyQCU; isotropic
    return core.LatticeInfo(list(lat_xyzt), 1, 1.0)


def to_gauge_field(core, info, qdp_npy):
    """qdp (mu,t,z,y,row,col) -> LatticeGauge (internal eo compression)."""
    import torch
    from pyquda.field import LatticeGauge
    eo = info.evenodd(np.ascontiguousarray(qdp_npy), True)
    return LatticeGauge(info, 4, torch.from_numpy(eo.astype(np.complex128)).to("cuda"))


def to_fermion_field(core, info, scxyzt):
    """PyQCU full lattice (s,c,x,y,z,t) -> LatticeFermion."""
    import torch
    from pyquda.field import LatticeFermion
    tzyxsc = np.ascontiguousarray(np.transpose(scxyzt.astype(np.complex128),
                                              (5, 4, 3, 2, 0, 1)))
    eo = info.evenodd(tzyxsc, False)
    return LatticeFermion(info, torch.from_numpy(eo.astype(np.complex128)).to("cuda"))


def field_to_scxyzt(info, f):
    """LatticeFermion -> (s,c,x,y,z,t) numpy."""
    data = f.data.cpu().numpy() if hasattr(f.data, "cpu") else np.asarray(f.data)
    arr = np.asarray(info.lexico(data, False))  # (t,z,y,x,s,c)
    return np.ascontiguousarray(np.transpose(arr, (4, 5, 3, 2, 1, 0)))


def reconstruct_full_b(b_eo):
    """PyQCU [2,s,c,X,Y,Z,T/2] -> [s*c,X,Y,Z,T].

    ``oooxyzt2poooxyzt`` flattens by the 4D checkerboard
    ``(X+Y+Z+T) % 2`` and writes into two parity planes; it is not merely interleaved along one
    coordinate axis. Here the inverse transform uses the same mask, avoiding cross-library b/x comparison being polluted by layout
    permutation.
    """
    p_, s_, c_, X_, Y_, Z_, T_half = b_eo.shape
    if p_ != 2:
        raise ValueError(f"expected two parity planes, got shape={b_eo.shape}")
    if T_half <= 0:
        raise ValueError(f"invalid compressed extent T/2={T_half}")
    T_ = 2 * T_half
    coords = np.indices((X_, Y_, Z_, T_), sparse=False)
    even = (coords.sum(axis=0).reshape(-1) % 2) == 0
    odd = ~even
    out = np.empty((s_, c_, X_, Y_, Z_, T_), dtype=b_eo.dtype)
    out_flat = out.reshape(s_ * c_, -1)
    out_flat[:, even] = np.ascontiguousarray(b_eo[0]).reshape(s_ * c_, -1)
    out_flat[:, odd] = np.ascontiguousarray(b_eo[1]).reshape(s_ * c_, -1)
    return np.ascontiguousarray(out.reshape(s_ * c_, X_, Y_, Z_, T_))




def rel_diff(a, b):
    na = np.linalg.norm(a.ravel())
    nb = np.linalg.norm(b.ravel())
    return float(np.linalg.norm((a - b).ravel()) / (nb if nb > 0 else 1.0)), float(na), float(nb)


def _force_double(dirac):
    """WSL2 mapped atomics limited: full chain double, avoiding the clover reduced-precision max_element path."""
    from pyquda.enum_quda import QudaPrecision as P
    dirac.setPrecision(cuda=P.QUDA_DOUBLE_PRECISION, sloppy=P.QUDA_DOUBLE_PRECISION,
                       precondition=P.QUDA_DOUBLE_PRECISION,
                       refinement_sloppy=P.QUDA_DOUBLE_PRECISION,
                       eigensolver=P.QUDA_DOUBLE_PRECISION)


def _force_single(dirac):
    """Match the c64 PyQCU reference in the combined precision-12 build."""
    from pyquda.enum_quda import QudaPrecision as P
    dirac.setPrecision(cuda=P.QUDA_SINGLE_PRECISION, sloppy=P.QUDA_SINGLE_PRECISION,
                       precondition=P.QUDA_SINGLE_PRECISION,
                       refinement_sloppy=P.QUDA_SINGLE_PRECISION,
                       eigensolver=P.QUDA_SINGLE_PRECISION)


def case_solve(core, lat, mass, tol, maxiter):
    qdp = np.load(OUT / "gauge_qdp_c64.npy")
    npz = np.load(OUT / "qcu_clover_solve.npz")
    b_full = reconstruct_full_b(npz["b_eo"])
    x_qcu = reconstruct_full_b(npz["x_eo"])  # Same layout restoration pipeline

    info = make_info(core, lat)
    # b_full: (s,c,X,y,z,T) → tzyxsc for quda evenodd
    b_12 = np.ascontiguousarray(b_full.reshape(12, *lat))  # [12,X,Y,Z,T]
    tzyxsc = np.ascontiguousarray(np.transpose(b_12.astype(np.complex128), (4,3,2,1,0)))
    x_np = info.evenodd(tzyxsc, False)
    from pyquda.field import LatticeFermion as _LF
    b_lf = _LF(info, torch.from_numpy(np.ascontiguousarray(x_np)).to("cuda"))
    dirac = core.getClover(info, mass, tol, maxiter, clover_csw_t=1.0)
    _force_single(dirac)
    try:
        from pyquda.enum_quda import QudaInverterType
        dirac.invert_param.inv_type = QudaInverterType.QUDA_BICGSTAB_INVERTER
    except Exception as e:
        print("[solve] keep default inv_type:", e)
    if os.environ.get("DEV87_NO_CLOVER"):
        # Wilson pure dslash comparison: bypasses the loadClover hang point (pyquda 0.10.54's
        # CloverWilsonDirac.loadClover hangs immediately on construction on this machine; upstream root cause pending)
        from pyquda.dirac.wilson import WilsonDirac
        wd = WilsonDirac(info, mass, tol, maxiter)
        # gdb diagnosis: invertQuda tail checkClover still sees inv_param as clover type and
        # dereferences an unloaded clover pointer → SIGSEGV. Explicitly downgrade to WILSON type to skip.
        from pyquda.enum_quda import QudaDiracType as _QDT
        wd.invert_param.dslash_type = _QDT.QUDA_WILSON_DIRAC
        wd.loadGauge(to_gauge_field(core, info, qdp))
        t0 = time.perf_counter()
        x = wd.invert(b_lf)
    else:
        dirac.loadGauge(to_gauge_field(core, info, qdp))
        t0 = time.perf_counter()
        x = dirac.invert(b_lf)
    torch.cuda.synchronize() if hasattr(torch, "cuda") else None
    solve_s = time.perf_counter() - t0
    x_q = field_to_scxyzt(info, x)
    x_qcu_reshaped = x_qcu.reshape(4, 3, *x_q.shape[2:])
    rd, na, nb = rel_diff(x_q, x_qcu_reshaped)
    scale = mass + 4.0
    rd_scaled = rel_diff(x_q * scale, x_qcu_reshaped)[0]
    ip = dirac.invert_param
    res = save_result("quda_clover_solve", {
        "lat": lat, "mass": mass, "tol": tol,
        "iters": int(ip.iter), "secs": float(ip.secs), "wall_s": solve_s,
        "gflops": float(ip.gflops),
        "rel_diff_vs_qcu_raw": rd,
        "rel_diff_vs_qcu": rd_scaled, "norm_scale": scale,
        "norm_quda": na, "norm_qcu": nb,
    })
    np.savez_compressed(OUT / "quda_clover_solve.npz", x_scxyzt=x_q)
    try:
        dirac.freeGauge()
    except Exception:
        pass
    return res


def case_mg(core, lat, mass, tol, maxiter, nvec=24, block=(2, 2, 2, 2)):
    qdp_path = OUT / "gauge_qdp_c64.npy"
    npz_path = OUT / "qcu_clover_solve.npz"
    meta = json.loads((OUT / "qdp_gauge_meta.json").read_text()) \
        if (OUT / "qdp_gauge_meta.json").exists() else {"lat_xyzt": [16, 32, 32, 48]}
    if list(lat) == list(meta.get("lat_xyzt", [])) and qdp_path.exists() and npz_path.exists():
        qdp = np.load(qdp_path)
        b_full = reconstruct_full_b(np.load(npz_path)["b_eo"])
    else:
        # Lattice mismatch (e.g. smoke): internally generate random gauge+source, keeping workflow self-consistent
        rng = np.random.default_rng(42)
        X, Y, Z, T = lat
        e3 = np.zeros((3, 3), dtype=np.complex128); e3[:] = np.eye(3)
        u = np.tile(e3.reshape(1, 1, 1, 1, 3, 3), (4, T, Z, Y, X, 1, 1)) * 0.0
        u += rng.normal(size=(4, T, Z, Y, X, 3, 3)) + 1j * rng.normal(size=(4, T, Z, Y, X, 3, 3))
        u /= np.linalg.norm(u, axis=(-2, -1), keepdims=True)
        qdp = np.ascontiguousarray(u)
        b_full = None

    info = make_info(core, lat)
    from pyquda.field import LatticeFermion
    if b_full is not None:
        # The QCU source was generated in [s,c,X,Y,Z,T] after the exact
        # four-dimensional checkerboard merge above.  Convert it to the
        # [t,z,y,x,s,c] lexicographic order expected by PyQUDA before its
        # x-checkerboard packing.
        b_12 = np.ascontiguousarray(b_full.reshape(12, *lat))
        tzyxsc = np.ascontiguousarray(np.transpose(
            b_12.astype(np.complex128), (4, 3, 2, 1, 0)))
        b = LatticeFermion(
            info,
            torch.from_numpy(np.ascontiguousarray(
                info.evenodd(tzyxsc, False))).to("cuda"))
    else:
        X, Y, Z, T = lat
        rng = np.random.default_rng(7)
        tzyxsc = rng.normal(size=(T, Z, Y, X, 4, 3)) + 1j * rng.normal(size=(T, Z, Y, X, 4, 3))
        b = LatticeFermion(info, torch.from_numpy(
            info.evenodd(np.ascontiguousarray(tzyxsc.astype(np.complex128)), False)).to("cuda"))
    # PyQUDA's ``newQudaMultigridParam`` appends the terminal
    # ``[4,4,4,4]`` level itself.  Therefore one user block describes one
    # fine->coarse transition; appending it here accidentally created a
    # third level for the default ``block=[2,2,2,2]`` and made this run
    # incomparable with PyQCU's ``--levels 2`` case.
    geo_levels = [list(block)]
    dirac = core.getClover(info, mass, tol, maxiter, clover_csw_t=1.0,
                           multigrid=geo_levels)
    try:
        # nvec overridden by Multigrid.setParam to the specified value (default factory is 24)
        mg_obj = dirac.multigrid
        if mg_obj is not None and mg_obj.param is not None:
            # PyQUDA's setParam only accepts solver tolerance/smoothing parameters,
            # n_vec is an independent attribute of QudaMultigridParam.
            mg_obj.param.n_vec = [nvec] * len(mg_obj.param.n_vec)
            # MMA Y-hat kernels in this QUDA build only instantiate N=12/48/64/128/192;
            # with Clover spin block=2, nvec=12 yields N=24, which must use the SIMT
            # coarse-operator path, otherwise setup directly MPI_ABORTs.
            mg_obj.param.setup_use_mma = [0] * len(mg_obj.param.setup_use_mma)
            mg_obj.param.dslash_use_mma = [0] * len(mg_obj.param.dslash_use_mma)
            mg_obj.param.transfer_use_mma = [0] * len(mg_obj.param.transfer_use_mma)
    except Exception as e:
        print("[mg] setParam(nvec) fallback to default:", e)
    _force_single(dirac)
    t_setup0 = time.perf_counter()
    dirac.loadGauge(to_gauge_field(core, info, qdp))
    setup_s = time.perf_counter() - t_setup0
    t0 = time.perf_counter()
    x = dirac.invert(b)
    solve_s = time.perf_counter() - t0
    ip = dirac.invert_param
    # Solution-consistency export: MG solution compared on same b as PyQCU (m+4 normalization)
    try:
        yd = x.data.cpu().numpy() if hasattr(x.data, "cpu") else np.asarray(x.data)
        y_lex = np.asarray(info.lexico(np.ascontiguousarray(yd), False))
        x_q_mg = np.ascontiguousarray(np.transpose(y_lex, (4, 5, 3, 2, 1, 0)))
        np.savez_compressed(OUT / "quda_clover_mg.npz", x_scxyzt=x_q_mg)
    except Exception as e:
        print("[mg] export x failed:", e)
    res = save_result("quda_clover_mg", {
        "lat": lat, "mass": mass, "tol": tol, "nvec": nvec, "block": list(block),
        "setup_s": setup_s, "iters": int(ip.iter), "secs": float(ip.secs),
        "wall_s": solve_s, "gflops": float(ip.gflops),
    })
    try:
        dirac.multigrid.destroy()
    except Exception as e:
        print("[mg] destroy:", e)
    try:
        dirac.freeGauge()
    except Exception:
        pass
    return res


def case_opcmp(core, lat, mass, random_gauge=False):
    """Operator-level comparison of M under unit/random gauge (G2/G3 anchors): quda MatQuda vs PyQCU give_wilson(+clover)."""
    import torch
    from pyqcu import tools
    from pyqcu.torch import dslash
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pyqcu.testing.qcu.strict.quda_comparison.common import load_gauge_h5
    kappa = 1.0 / (2 * mass + 8)
    X, Y, Z, T = lat
    if random_gauge:
        U = tools.poooxyzt2oooxyzt(load_gauge_h5(lat, mass, device="cuda")).contiguous()
        tag = "random"
    else:
        e = torch.eye(3, dtype=torch.complex64)
        U = e.view(3, 3, 1, 1, 1, 1, 1).expand(3, 3, 4, X, Y, Z, T).contiguous().cuda()
        tag = "unit"
    gen = torch.Generator(device="cpu").manual_seed(7)
    src = torch.randn([4, 3] + list(lat), generator=gen, dtype=torch.float32,
                      device="cpu").to(torch.complex64).cuda()
    cl = dslash.make_clover(U, kappa=kappa)
    part_src = src.clone()
    part_hop = dslash.give_wilson(src, U, torch.Tensor([kappa]), torch.Tensor([1.0]),
                                  with_I=False)
    part_clov = dslash.give_clover(src, cl)
    y_pyqcu = part_src + part_hop + part_clov

    info = make_info(core, lat)
    x = to_fermion_field(core, info, src.cpu().numpy())
    u_np = np.ascontiguousarray(np.transpose(U.double().cpu().numpy(), (2, 6, 5, 4, 3, 0, 1)))
    from pyquda.field import LatticeGauge
    g = LatticeGauge(info, 4, torch.from_numpy(info.evenodd(u_np, True).astype(np.complex128)).to("cuda"))
    dw = core.getClover(info, mass, 1e-12, 100, clover_csw_t=1.0)
    _force_double(dw)
    dw.loadGauge(g)
    y = dw.mat(x)
    yd = y.data.cpu().numpy() if hasattr(y.data, "cpu") else np.asarray(y.data)
    y_lex = np.asarray(info.lexico(np.ascontiguousarray(yd), False))  # (t,z,y,x,s,c)
    y_np = np.transpose(y_lex, (4, 5, 3, 2, 1, 0))
    y_quda = torch.from_numpy(np.ascontiguousarray(y_np)).to("cuda").to(torch.complex64)
    nb = float(tools.norm(y_quda))
    rd = float(tools.norm((y_pyqcu - y_quda).ravel()) / nb)
    # Linear regression y_q ?= c1*y_p + c2*src (determine convention differences: diagonal/hopping coefficients)
    Ap = np.stack([part_src.ravel().cpu().numpy(),
                   part_hop.ravel().cpu().numpy(),
                   part_clov.ravel().cpu().numpy()], axis=1)
    bv = y_quda.ravel().cpu().numpy()
    solv, *_ = np.linalg.lstsq(Ap, bv, rcond=None)
    fit_rel = float(np.linalg.norm(Ap @ solv - bv) / np.linalg.norm(bv))
    sol = solv
    print(f"[opcmp] coeffs src={complex(sol[0]):.6f} hop={complex(sol[1]):.6f} "
          f"clover={complex(sol[2]):.6f} fit_rel={fit_rel:.3e}")
    res = save_result(f"opcmp_{tag}_gauge", {
        "lat": list(lat), "mass": mass, "norm_quda_y": nb, "rel_diff": rd,
        "coeff_src_re": float(np.real(sol[0])), "coeff_src_im": float(np.imag(sol[0])),
        "coeff_hop_re": float(np.real(sol[1])), "coeff_hop_im": float(np.imag(sol[1])),
        "coeff_clover_re": float(np.real(sol[2])), "coeff_clover_im": float(np.imag(sol[2])),
        "expect_hop_coeff": float(mass + 4), "lstsq_fit_rel": fit_rel})
    try:
        dw.freeGauge()
    except Exception:
        pass
    return res


def main():
    import torch  # noqa: F401  (used internally by pyquda when backend=torch)
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all", choices=["solve", "mg", "opcmp", "all"])
    ap.add_argument("--lat", type=int, nargs=4, default=[16, 32, 32, 48])
    ap.add_argument("--mass", type=float, default=0.05)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--maxiter", type=int, default=2000)
    ap.add_argument("--nvec", type=int, default=24)
    ap.add_argument("--block", type=int, nargs=4, default=[2,2,2,2])
    ap.add_argument("--random-gauge", action="store_true")
    args = ap.parse_args()
    core = build_core(args.lat)
    print("[run_quda_py] init ok", flush=True)
    if args.case == "opcmp":
        print(case_opcmp(core, args.lat, args.mass, random_gauge=args.random_gauge))
        return
    if args.case in ("solve", "all"):
        print(case_solve(core, args.lat, args.mass, args.tol, args.maxiter))
    if args.case in ("mg", "all"):
        print(case_mg(core, args.lat, args.mass, args.tol, args.maxiter, args.nvec, tuple(args.block)))


if __name__ == "__main__":
    main()
