#!/usr/bin/env python3
"""Generate reproducible inputs for the final "PyQCU vs QUDA" comparison measurement (random gauge field + point source + random source).

Design goals
------------
One invocation produces **all** inputs required for the comparison and writes seed / sha256 / layout / shape into a sidecar
JSON. Anyone can use the same command to regenerate byte-identical fields (CPU single process, no GPU required).

Three outputs (automatically degrade based on availability; unavailable ones only record status, never fabricate APIs)
--------------------------------------------------------------
1. **PyQCU HDF5** (always produced): `pyqcu.tools.save_tensor_h5`, dataset ``data``,
   layout follows AGENTS.md: gauge ``[3,3,4,Lx,Ly,Lz,Lt]``, fermion ``[4,3,Lx,Ly,Lz,Lt]``.
2. **PyQUDA native HDF5** (produced by default): `pyquda.field.LatticeGauge.saveH5` /
   `LatticeFermion.saveH5`, i.e. the even-odd compressed format that the QUDA side's `LatticeGauge.loadH5`
   can read back directly. This path only needs ``pyquda_comm.initGrid``, **no GPU or libquda**,
   and does not depend on `pyquda_utils` (not installed on this machine; see the ``quda_lime`` section of the manifest).
3. **QDP-order raw array .npy** (produced by default): ``(mu,t,z,y,x,row,col)`` / ``(t,z,y,x,s,c)``,
   consistent with the existing convention for ``out/gauge_qdp_c64.npy`` in
   `pyqcu/testing/qcu/strict/quda_comparison/run_quda_py.py`.
4. **LIME/QIO files** (cannot be produced on this machine; reason recorded only): see ``LIME_REQUIREMENTS``.

Run (login-node safe, single process, `OMP_NUM_THREADS=1`, 16^3x32 about 1 minute / <1 GB RSS):

    source ./env.sh
    OMP_NUM_THREADS=1 python pyqcu/testing/quda/generate_comparison_input.py \
        --lattice 16 16 16 32 --dtype c64 --seed 20261202

Note: this script only generates inputs and performs no QUDA computation. Produced fields are **not verified by QUDA-side reads**.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

# ``pyqcu.lattice`` imports mpi4py at top level; without source ./env.sh it fails due to Open MPI
# symbol mismatch (undefined symbol: ompi_mpi_short_float), so give a readable hint first.
try:
    from pyqcu import lattice, tools

    _lattice_mod = lattice  # Each function names the lattice parameter lattice; the module alias avoids shadowing
except ImportError as exc:  # pragma: no cover - environment issue, not a logic branch
    raise SystemExit(
        "无法导入 pyqcu（多为未 source ./env.sh 导致 mpi4py 加载失败）："
        f"{exc}\n请先执行  source ./env.sh 后重试。"
    ) from exc

REPO = Path(__file__).resolve().parents[3]
DEFAULT_OUT = REPO / "data" / "quda-comparison"
SCHEMA = "pyqcu.quda-comparison.input.v1"

# **Verified** reasons why LIME/QIO writing is unavailable on this machine (see module measurement record; do not rewrite as guesses):
#   * QUDA C API ``writeGaugeQuda(const char *file, QudaGaugeParam *param)``
#     (quda/include/quda.h:1199) requires a live QUDA runtime (GPU + libquda.so).
#   * QIO record writer ``write_gauge_field(...)`` (quda/include/qio_field.h:6)
#     is only available when QUDA is built with HAVE_QIO; otherwise that header directly calls ``exit(-1)``.
#   * PyQUDA 0.10.54 only wraps ``saveGaugeQuda``/``loadGaugeQuda``;
#     ``dir(pyquda.quda)`` has **no** ``writeGaugeQuda``; the pyquda extension also exports
#     no LIME/QIO write symbols.
#   * Upstream PyQUDA puts QIO read/write in the separate ``pyquda_utils.io``, but this machine's
#     site-packages does not have ``pyquda_utils`` (ModuleNotFoundError),
#     so its concrete function names **cannot be verified**; this script neither assumes nor calls them.
LIME_REQUIREMENTS = [
    "GPU + 与 PyQUDA 成对编译的 libquda.so（QUDA_PRECISION 必须含目标精度）",
    "QUDA 以 HAVE_QIO 构建（否则 qio_field.h 的写入器直接 exit(-1)）",
    "QUDA C API writeGaugeQuda(file, QudaGaugeParam*) 可调用（quda.h:1199）",
    "或安装 pyquda-utils（0.10.54 配套版本）并使用其 io 模块的 QIO 写入器"
    "（本机未安装，函数名未核实，禁止硬编码猜测名）",
]

DTYPES = {"c64": torch.complex64, "c128": torch.complex128}


# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------
def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def tag_of(lattice, dtype_name: str, seed: int, sigma: float) -> str:
    lat = "x".join(str(int(v)) for v in lattice)
    return f"L{lat}_seed{seed}_s{sigma:g}_{dtype_name}"


def _log(msg: str) -> None:
    print(f"[input] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Gauge field
# ----------------------------------------------------------------------------
def generate_gauge(lattice, dtype, sigma: float, seed: int):
    """Random SU(3) gauge field, PyQCU layout ``[3,3,4,Lx,Ly,Lz,Lt]``.

    Directly calls ``pyqcu.lattice.generate_gauge_field(U, sigma=..., seed=...)``:
    it uses ``torch.manual_seed(seed)`` then draws 4*V*8 Gaussian coefficients, mapping them via the Gell-Mann basis
    exponential to generate SU(3) (``pyqcu/lattice/__init__.py:170-207``), writing U in place.
    Bitwise reproducible on CPU for the same seed (same torch version + same dtype).
    """
    n = [int(v) for v in lattice]
    U = torch.zeros([3, 3, 4, *n], dtype=dtype, device=torch.device("cpu"))
    t0 = time.perf_counter()
    _lattice_mod.generate_gauge_field(U, sigma=float(sigma), seed=int(seed))
    dt = time.perf_counter() - t0
    _log(f"gauge 生成 {tuple(U.shape)} {str(dtype)} σ={sigma} seed={seed} 用时 {dt:.1f}s")
    return U


def su3_sample_check(U: torch.Tensor, n_sample: int = 4096, tol: float = 1e-4):
    """Sampled check of U†U=I and det U=1 (SVD over all 4.7M matrices is too heavy; sampling suffices to detect generation defects)."""
    flat = U.permute(3, 4, 5, 6, 2, 0, 1).reshape(-1, 3, 3)  # [V*4, 3, 3]
    total = flat.shape[0]
    idx = torch.randperm(total)[: min(n_sample, total)]
    sample = flat[idx].to(torch.complex128)
    eye = torch.eye(3, dtype=torch.complex128).expand(sample.shape[0], 3, 3)
    unit_err = float((sample.conj().transpose(-1, -2) @ sample - eye).abs().max())
    det = torch.linalg.det(sample)
    det_err = float((det - torch.ones_like(det)).abs().max())
    return {
        "sampled_matrices": int(idx.numel()),
        "total_matrices": int(total),
        "max_unitarity_error": unit_err,
        "max_determinant_error": det_err,
        "unitarity_ok": bool(unit_err < tol),
        "determinant_ok": bool(det_err < tol),
        "tolerance": tol,
    }


# ----------------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------------
def generate_point_source(lattice, dtype, coord):
    """Point source: single spacetime point, all spin/color components filled (None semantics of ``pyqcu.lattice.point_source``)."""
    return _lattice_mod.point_source([int(v) for v in lattice],
                                     [int(c) for c in coord], dtype=dtype)


def generate_random_source(lattice, dtype, kind: str, seed: int):
    """Random source: ``z2`` (±1 real-valued) or ``gauss`` (complex Gaussian, componentwise N(0,1)/√2 normalized).

    Both follow this library's "correctness tests use point source + random source dual sources" convention (AGENTS.md test-source convention).
    Random numbers use an independent ``torch.Generator`` and do not perturb global random state.
    """
    n = [int(v) for v in lattice]
    if kind == "z2":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        sign = torch.randint(0, 2, [4, 3, *n], generator=gen) * 2 - 1
        return sign.to(dtype)
    if kind == "gauss":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        re = torch.randn([4, 3, *n], generator=gen, dtype=torch.float32)
        im = torch.randn([4, 3, *n], generator=gen, dtype=torch.float32)
        # /√2 makes each complex component satisfy E|z|²=1, matching the common normalization of PyQUDA-side randn sources.
        return ((re + 1j * im) / (2 ** 0.5)).to(dtype)
    raise ValueError(f"未知随机源 kind={kind!r}（只支持 z2 / gauss）")


# ----------------------------------------------------------------------------
# QUDA-side exchange formats: PyQUDA native HDF5 + QDP-order npy
# ----------------------------------------------------------------------------
def _pyqcu_gauge_to_qdp(U: torch.Tensor) -> np.ndarray:
    """[3,3,4,x,y,z,t] -> QDP (mu,t,z,y,x,row,col), same transpose as run_quda_py.py."""
    return np.ascontiguousarray(np.transpose(U.numpy(), (2, 6, 5, 4, 3, 0, 1)))


def _pyqcu_fermion_to_tzyxsc(x: torch.Tensor) -> np.ndarray:
    """[4,3,x,y,z,t] -> (t,z,y,x,spin,color)."""
    return np.ascontiguousarray(np.transpose(x.numpy(), (5, 4, 3, 2, 0, 1)))


def write_pyquda_h5(lat, U: torch.Tensor, fermions: dict, out_dir: Path, tag: str,
                    use_fp32: bool = False):
    """Write HDF5 that the QUDA side can read directly with ``loadH5``, using PyQUDA's own ``saveH5``.

    Only calls ``pyquda_comm.initGrid`` (pure CPU path); does **not** call ``pyquda.init``,
    because the latter calls initDevice → requires CUDA. The return value is a status dict recordable in the manifest.
    """
    status = {"available": False, "files": {}, "reason": None}
    try:
        import pyquda_comm
        from pyquda_comm.field import LatticeInfo
        from pyquda.field import LatticeFermion, LatticeGauge
    except Exception as exc:  # noqa: BLE001 - record real failure reasons; do not swallow them as PASS
        status["reason"] = f"{type(exc).__name__}: {exc}"
        return status
    try:
        pyquda_comm.initGrid(grid_size=[1, 1, 1, 1], latt_size=list(lat))
    except Exception as exc:  # noqa: BLE001
        status["reason"] = f"initGrid 失败: {type(exc).__name__}: {exc}"
        return status

    info = LatticeInfo(list(lat), 1, 1.0)
    host_dtype = np.complex64 if use_fp32 else np.complex128

    # gauge: QDP-order full lattice -> evenodd compression (PyQUDA internal layout)
    qdp = _pyqcu_gauge_to_qdp(U).astype(host_dtype, copy=False)
    gauge_eo = info.evenodd(qdp, True)
    del qdp
    # The array layer of pyquda_comm defaults to backend="numpy" (initDevice not called),
    # so an ndarray must be passed here; passing a torch.Tensor in arrayIsContiguous
    # triggers ``'Tensor' object has no attribute 'flags'``.
    gauge = LatticeGauge(info, 4, np.ascontiguousarray(gauge_eo))
    del gauge_eo
    gpath = out_dir / f"quda_gauge_{tag}.h5"
    gauge.saveH5(str(gpath), annotation=f"pyqcu random SU(3) seed-tagged {tag}",
                 check=True, use_fp32=use_fp32)
    status["files"]["gauge"] = {
        "path": gpath.name,
        "size": gpath.stat().st_size,
        "sha256": sha256_of(gpath),
        "pyquda_layout": "[mu, 2, Lt, Lz, Ly, Lx/2, row, col] (evenodd-compressed)",
        "loader": "pyquda.field.LatticeGauge.loadH5",
    }
    _log(f"PyQUDA gauge HDF5 -> {gpath.name} ({gpath.stat().st_size/1e6:.1f} MB)")

    for name, field in fermions.items():
        tzyxsc = _pyqcu_fermion_to_tzyxsc(field).astype(host_dtype, copy=False)
        eo = info.evenodd(tzyxsc, False)
        del tzyxsc
        fobj = LatticeFermion(info, np.ascontiguousarray(eo))
        del eo
        fpath = out_dir / f"quda_{name}_{tag}.h5"
        # LatticeFermion is a single field (L5=0); saveH5 needs a str label (gauge uses
        # fixed four labels ["X","Y","Z","T"], see pyquda/field.py:141-145).
        fobj.saveH5(str(fpath), name, annotation=f"pyqcu {name} {tag}",
                    check=True, use_fp32=use_fp32)
        status["files"][name] = {
            "path": fpath.name,
            "size": fpath.stat().st_size,
            "sha256": sha256_of(fpath),
            "pyquda_layout": "[2, Lt, Lz, Ly, Lx/2, spin, color] (evenodd-compressed)",
            "loader": f"pyquda.field.LatticeFermion.loadH5(path, {name!r})",
        }
        _log(f"PyQUDA {name} HDF5 -> {fpath.name} ({fpath.stat().st_size/1e6:.1f} MB)")

    status["available"] = True
    return status


def write_qdp_npy(lat, U: torch.Tensor, fermions: dict, out_dir: Path, tag: str):
    """QDP-order raw arrays (existing run_quda_py.py convention), for comparison runners that only read npy."""
    files = {}
    gpath = out_dir / f"quda_gauge_{tag}_qdp.npy"
    np.save(gpath, _pyqcu_gauge_to_qdp(U))
    files["gauge"] = {"path": gpath.name, "size": gpath.stat().st_size,
                      "sha256": sha256_of(gpath), "order": "(mu,t,z,y,x,row,col)"}
    for name, field in fermions.items():
        fpath = out_dir / f"quda_{name}_{tag}_tzyxsc.npy"
        np.save(fpath, _pyqcu_fermion_to_tzyxsc(field))
        files[name] = {"path": fpath.name, "size": fpath.stat().st_size,
                       "sha256": sha256_of(fpath), "order": "(t,z,y,x,spin,color)"}
    _log(f"QDP 序 npy -> {len(files)} 个文件")
    return files


def probe_lime_writer():
    """Probe LIME/QIO write capability. Report only **verified** facts; do not guess function names."""
    status = {"available": False, "probed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import pyquda_utils  # noqa: F401
        status["pyquda_utils"] = {"installed": True,
                                 "path": getattr(pyquda_utils, "__file__", None)}
        io_mod = None
        try:
            from pyquda_utils import io as io_mod  # noqa: F811
            status["pyquda_utils"]["io_module"] = True
            status["pyquda_utils"]["io_symbols"] = sorted(
                n for n in dir(io_mod) if "rite" in n or "save" in n.lower())
        except Exception as exc:  # noqa: BLE001
            status["pyquda_utils"]["io_module"] = False
            status["pyquda_utils"]["io_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001
        status["pyquda_utils"] = {"installed": False,
                                 "error": f"{type(exc).__name__}: {exc}"}

    try:
        import pyquda.quda as q
        names = dir(q)
        status["pyquda_quda"] = {
            "has_writeGaugeQuda": "writeGaugeQuda" in names,
            "has_saveGaugeQuda": "saveGaugeQuda" in names,
            "has_loadGaugeQuda": "loadGaugeQuda" in names,
        }
    except Exception as exc:  # noqa: BLE001
        status["pyquda_quda"] = {"error": f"{type(exc).__name__}: {exc}"}

    status["required_for_lime"] = list(LIME_REQUIREMENTS)
    status["available"] = bool(
        status.get("pyquda_utils", {}).get("io_module")
        or status.get("pyquda_quda", {}).get("has_writeGaugeQuda"))
    return status


# ----------------------------------------------------------------------------
# Main flow
# ----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="生成 PyQCU vs QUDA 对照实测的可复现输入（随机 SU(3) + 点源 + 随机源）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--lattice", type=int, nargs=4, default=[16, 16, 16, 32],
                   metavar=("LX", "LY", "LZ", "LT"), help="全局格点")
    p.add_argument("--dtype", default="c64", choices=sorted(DTYPES),
                   help="场精度：c64=complex64 / c128=complex128")
    p.add_argument("--seed", type=int, default=20261202, help="规范场随机种子")
    p.add_argument("--source-seed", type=int, default=None,
                   help="随机源种子（默认 = --seed + 1）")
    p.add_argument("--sigma", type=float, default=0.1, help="规范场生成 σ")
    p.add_argument("--source-coord", type=int, nargs=4, default=[0, 0, 0, 0],
                   metavar=("X", "Y", "Z", "T"), help="点源坐标")
    p.add_argument("--random-kind", default="z2", choices=["z2", "gauss"],
                   help="随机源类型")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT), help="输出目录")
    p.add_argument("--quda-h5", default="auto", choices=["auto", "off"],
                   help="是否写 PyQUDA 原生 HDF5（auto=可写就写）")
    p.add_argument("--quda-h5-fp32", action="store_true",
                   help="PyQUDA HDF5 用 complex64 host 存储（默认 complex128）")
    p.add_argument("--no-npy", action="store_true", help="不写 QDP 序裸 npy")
    p.add_argument("--check-sample", type=int, default=4096,
                   help="SU(3) 抽样检查的矩阵数（0=跳过）")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    lat = [int(v) for v in args.lattice]
    dtype = DTYPES[args.dtype]
    seed = int(args.seed)
    source_seed = seed + 1 if args.source_seed is None else int(args.source_seed)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = tag_of(lat, args.dtype, seed, args.sigma)

    started = time.perf_counter()
    print("=== generate_comparison_input ===", flush=True)
    print(json.dumps({"lattice": lat, "dtype": args.dtype, "seed": seed,
                      "source_seed": source_seed, "sigma": args.sigma,
                      "source_coord": args.source_coord,
                      "random_kind": args.random_kind,
                      "out_dir": str(out_dir)}, ensure_ascii=False), flush=True)

    # 1) Gauge field
    U = generate_gauge(lat, dtype, args.sigma, seed)
    su3 = su3_sample_check(U, args.check_sample) if args.check_sample > 0 else None
    if su3 is not None:
        _log(f"SU(3) 抽样: 幺正误差 {su3['max_unitarity_error']:.2e} / "
             f"det 误差 {su3['max_determinant_error']:.2e} → "
             f"{'OK' if su3['unitarity_ok'] and su3['determinant_ok'] else '异常'}")

    # 2) Dual sources
    point = generate_point_source(lat, dtype, args.source_coord)
    rand = generate_random_source(lat, dtype, args.random_kind, source_seed)
    _log(f"点源 {tuple(point.shape)} 非零 {int((point.abs() > 0).sum())} 个分量；"
         f"随机源({args.random_kind}) {tuple(rand.shape)} ‖b‖²={float(rand.abs().pow(2).sum()):.1f}")

    fields = {"gauge": U, "source_point": point, f"source_random_{args.random_kind}": rand}
    manifest = {
        "schema": SCHEMA,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "generator": "pyqcu/testing/quda/generate_comparison_input.py",
        "argv": sys.argv[1:],
        "env": {
            "host": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pyqcu": getattr(__import__("pyqcu"), "__version__", None),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "command": "OMP_NUM_THREADS=1 python pyqcu/testing/quda/"
                       "generate_comparison_input.py " + " ".join(sys.argv[1:]),
        },
        "lattice": lat,
        "lattice_order": "xyzt",
        "dtype": args.dtype,
        "seeds": {"gauge": seed, "source_random": source_seed,
                  "source_point": None,
                  "note": "点源无随机性；gauge/source 用独立种子，改一个不影响另一个"},
        "sigma": args.sigma,
        "source": {"point_coord": args.source_coord,
                   "point_fills": "spin+color 全填",
                   "random_kind": args.random_kind,
                   "random_note": "z2=±1 实值；gauss=复高斯 N(0,1)/√2"},
        "pyqcu_hdf5": {"convention": "pyqcu.tools.save_tensor_h5, dataset='data'",
                       "gauge_layout": "[3,3,4,Lx,Ly,Lz,Lt]",
                       "fermion_layout": "[4,3,Lx,Ly,Lz,Lt]",
                       "files": {}},
        "quda_lime": probe_lime_writer(),
        "unverified": [
            "生成的输入未经 QUDA 读取；QUDA 侧 loadGaugeQuda 的色指标行/列次序"
            "仍需首次实测裁决（见 skills/pyqcu-testing-pyquda 的往返约定）",
            "本脚本不运行任何 QUDA 算子",
        ],
        "su3_sample_check": su3,
    }

    # 3) PyQCU HDF5 (always)
    for name, field in fields.items():
        path = out_dir / (f"pyqcu_{name}_{tag}.h5" if name != "gauge"
                          else f"pyqcu_gauge_{tag}.h5")
        tools.save_tensor_h5(field, str(path), dataset="data")
        digest = sha256_of(path)
        manifest["pyqcu_hdf5"]["files"][name] = {
            "path": path.name, "size": path.stat().st_size, "sha256": digest,
            "shape": list(field.shape), "dtype": str(field.dtype).replace("torch.", ""),
        }
        print(f"[input] PyQCU HDF5 {name}: {path}  {path.stat().st_size/1e6:.2f} MB  "
              f"sha256={digest[:16]}…", flush=True)

    # 4) QUDA-side exchange formats
    if args.quda_h5 == "auto":
        manifest["pyquda_hdf5"] = write_pyquda_h5(
            lat, U, {"source_point": point,
                     f"source_random_{args.random_kind}": rand},
            out_dir, tag, use_fp32=args.quda_h5_fp32)
    else:
        manifest["pyquda_hdf5"] = {"available": False,
                                   "reason": "--quda-h5 off（调用方显式关闭）"}
    manifest["qdp_npy"] = ({"skipped": "--no-npy"}
                          if args.no_npy else
                          write_qdp_npy(lat, U, {"source_point": point,
                                                 f"source_random_{args.random_kind}": rand},
                                        out_dir, tag))

    manifest["elapsed_s"] = round(time.perf_counter() - started, 2)
    mpath = out_dir / f"manifest_{tag}.json"
    with open(mpath, "w") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f"[input] sidecar manifest -> {mpath}", flush=True)

    lime = manifest["quda_lime"]
    if not lime["available"]:
        print("[input] LIME/QIO 未产出（已核实原因）:", flush=True)
        for reason in LIME_REQUIREMENTS:
            print(f"  - {reason}", flush=True)
        print(f"  pyquda_utils: {lime.get('pyquda_utils')}", flush=True)
        print(f"  pyquda.quda: {lime.get('pyquda_quda')}", flush=True)

    print(f"[input] 完成，用时 {manifest['elapsed_s']} s；"
          f"manifest={mpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
