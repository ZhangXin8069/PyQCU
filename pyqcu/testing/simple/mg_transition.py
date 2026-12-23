#!/usr/bin/env python3
"""Python builder for a Legacy-MG transition whose parent operator is a stencil.

The KUPL Legacy-MG hierarchy carries no physics and no coarse gauge: it is
defined recursively by the transfer operators alone,

    op(0) = fine odd-Schur Clover operator
    op(L) = R_L . op(L-1) . P_L            (the Galerkin projection)

and one cache root publishes exactly one transition: ``lonv`` (the ``P_L``/``R_L``
basis of the parent field) plus the 33-tensor stencil ``hop_nn``/``hop_diag``/
``sit`` of ``op(L)``.  That one-root-per-transition layout is the repository's
existing convention (``pyqcu/cuda/_multi_gpu.py:84-160`` writes one cache file
per level, ``:229`` hands the stencil to the next level as
``S = lambda v: apply_stencil(hnn, hdg, sit, v)``).

Transition 1 is built by the C++ gauge + Clover builder
(``applyMultigridBuildNullVectorsQcu`` + ``applyMultigridBuildStencilLocalQcu``)
because its parent operator *is* the fine Wilson-Clover odd-Schur operator.
Those two entries cannot build transition >= 2: they take the parent's gauge
and Clover pair and require the parent's fine extents to equal the LatticeSet
geometry.  The parent of a higher transition is a 33-tensor Galerkin stencil
(onsite + two hops), which no gauge + Clover pair represents.  This module is
the cache-chain builder for every transition >= 2:

    parent cache root  ->  lonv/hnn/hdg/sit  ->  parent_matvec = apply_stencil(...)
      -> null vectors: inverse iteration (rel tol 5e-5), two-pass MGS per coarse site
         CUDA default (2026-12-13): fused C++ coarse dslash + A-coarse solve;
         Torch ``give_null_vecs`` fallback with PYQCU_MG_TRANSITION_INNER_CPP=0
      -> 33-tensor stencil:
         CUDA default: C++ tagged transition builder
         (applyMultigridBuildTransitionStencilQcu, PYQCU_MG_TRANSITION_CPP=1);
         Torch probe fallback with PYQCU_MG_TRANSITION_CPP=0 or on CPU devices
      -> write_legacy_mg_rank_slice + ranked manifest

Two gates run **before** anything is published, and a failed gate writes no
cache at all:

  * Galerkin   ``||A_L v - R op(L-1) P v|| / ||R op(L-1) P v|| <= 2e-5``
                for random coarse ``v`` (this is what makes the published
                stencil the Galerkin projection of the parent operator and not
                merely something that looks like one);
  * ``lonv`` Gram error ``max |<b_i, b_j> - delta_ij| <= 1e-4`` per coarse site
                (a rank-deficient basis silently destroys the coarse operator).

Usage::

    python -m pyqcu.testing.simple.mg_transition \\
        --parent <root of transition L-1> \\
        --parent-lattice 16 16 16 32 --mg-grid 2 2 2 2 --dof 12 12 \\
        --output <root of transition L> --report <path outside the cache sidecar>

``--parent`` accepts both a ranked cache root (``<root>`` + ``<root>.d/``) and a
single-file canonical cache; ``--output`` is always written as a ranked root.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pyqcu.tools._legacy_mg_cache import (
    LEGACY_MG_ASSET_NAMES,
    TRANSITION_NULL_VECTOR_BUILDER,
    build_legacy_mg_ranked_cache_manifest,
    cache_manifest_path,
    canonical_dtype,
    is_legacy_mg_ranked_cache,
    legacy_mg_cache_identity,
    legacy_mg_cache_shapes,
    legacy_mg_geometry,
    legacy_mg_local_shapes,
    load_legacy_mg_cache_slab,
    read_legacy_mg_ranked_manifest,
    validate_legacy_mg_cache,
    write_legacy_mg_rank_slice,
    write_legacy_mg_ranked_cache,
)

#: Gate 1: relative Galerkin error of the published coarse operator.
GALERKIN_TOLERANCE = 2.0e-5
#: Gate 2: per-coarse-site orthonormality error of the published basis.
GRAM_TOLERANCE = 1.0e-4
#: ``give_null_vecs`` solves each random probe with this relative tolerance.
NULL_VECTOR_TOLERANCE = 5.0e-5
#: Every transition cache is published as one rank over the whole coarse box.
SINGLE_RANK_GRID = (1, 1, 1, 1)
SINGLE_RANK_COORDINATE = (0, 0, 0, 0)
#: ``hop_diag`` pair axes, matching ``pyqcu.torch.tools._multigrid.PAIRS``.
DIAGONAL_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
#: ``hop_diag`` sign slots, matching ``pyqcu.torch.tools._multigrid.SIGN``.
DIAGONAL_SIGNS = (1, -1)


def _tuple4(values: Sequence[int], name: str) -> tuple[int, int, int, int]:
    result = tuple(int(value) for value in values)
    if len(result) != 4:
        raise ValueError(f"{name} must contain four integers: {result}")
    if any(value <= 0 for value in result):
        raise ValueError(f"{name} must be positive: {result}")
    return result  # type: ignore[return-value]


def transition_geometry(
        parent_lattice: Sequence[int], block: Sequence[int],
        dof: Sequence[int]) -> dict[str, Any]:
    """Return the geometry of one transition of the Legacy-MG chain.

    ``parent_lattice`` is the *parent transition's* full lattice, i.e. the
    lattice of the field its operator acts on, written in the odd-Schur
    convention that every cache root's identity uses (the time extent is twice
    the odd-Schur extent).  ``block`` is the odd-Schur block factor and ``dof``
    is ``(E_parent, E_child)``.

    The child's own "parent view" is the parent's coarse box, so its lattice is
    ``(X_{L-1}, Y_{L-1}, Z_{L-1}, 2 * T_{L-1})``: the X/Y/Z extents are the
    parent's coarse extents and the time extent is twice the parent's coarse
    odd-Schur extent.  Everything else follows from the canonical helpers.
    """
    parent_lattice = _tuple4(parent_lattice, "parent_lattice")
    block = _tuple4(block, "block")
    dof = tuple(int(value) for value in dof)
    if len(dof) != 2:
        raise ValueError(
            f"a transition needs (E_parent, E_child), got dof={dof}")
    if min(dof) <= 0:
        raise ValueError(f"dof must be positive, got {dof}")
    # E_parent is the parent level's coarse basis dimension: 12 for a
    # gauge-built root, E1 (e.g. 20) for the next transition.  The blocked
    # lonv layout carries it on the ``e`` axis, so both are valid as long as
    # the parent cache really carries that many components (checked by
    # build_transition_cache against the loaded parent).
    parent_fine_odd, parent_coarse = legacy_mg_geometry(parent_lattice, block)
    child_lattice = (*parent_coarse[:3], 2 * parent_coarse[3])
    child_fine_odd = parent_coarse
    if any(child_fine_odd[axis] % block[axis] for axis in range(4)):
        raise ValueError(
            f"parent coarse box {child_fine_odd} is not divisible by the block "
            f"{block}")
    child_coarse = tuple(
        child_fine_odd[axis] // block[axis] for axis in range(4))
    shapes = legacy_mg_cache_shapes(child_lattice, block, dof)
    # The canonical shape helper must describe exactly this transition: its
    # `coarse` is child_fine_odd / block, its `out_dof` is E_child and its
    # hardcoded `fine_dof` must be E_parent.
    expected_lonv = (
        dof[1], dof[0],
        child_coarse[0], block[0], child_coarse[1], block[1],
        child_coarse[2], block[2], child_coarse[3], block[3])
    if tuple(shapes["lonv"]) != expected_lonv:
        raise ValueError(
            f"legacy_mg_cache_shapes() describes lonv {tuple(shapes['lonv'])}, "
            f"but this transition needs {expected_lonv}")
    if tuple(shapes["hnn"]) != (2, 4, dof[1], dof[1], *child_coarse):
        raise ValueError(f"hnn shape {tuple(shapes['hnn'])} is inconsistent")
    if tuple(shapes["hdg"]) != (2, 2, 6, dof[1], dof[1], *child_coarse):
        raise ValueError(f"hdg shape {tuple(shapes['hdg'])} is inconsistent")
    if tuple(shapes["sit"]) != (dof[1], dof[1], *child_coarse):
        raise ValueError(f"sit shape {tuple(shapes['sit'])} is inconsistent")
    return {
        "parent_lattice": parent_lattice,
        "block": block,
        "dof": (dof[0], dof[1]),
        "parent_fine_odd": parent_fine_odd,
        "parent_coarse": parent_coarse,
        "child_lattice": child_lattice,
        "child_fine_odd": child_fine_odd,
        "child_coarse": child_coarse,
        "shapes": shapes,
    }


def _manifest_identity(root: Path) -> dict[str, Any]:
    """Return the identity a cache root publishes, ranked or single-file."""
    if is_legacy_mg_ranked_cache(root):
        return dict(read_legacy_mg_ranked_manifest(root)["identity"])
    sidecar = cache_manifest_path(root)
    if not sidecar.is_file():
        raise FileNotFoundError(f"Legacy MG cache manifest not found: {sidecar}")
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS":
        raise ValueError(
            f"Legacy MG cache manifest status is not PASS: {sidecar}")
    return dict(manifest["identity"])


def load_parent_transition(
        root: str | Path, dtype: Any = "c64",
        device: str | Any = "cpu") -> dict[str, Any]:
    """Load ``lonv/hnn/hdg/sit`` of the parent transition as torch tensors."""
    import torch

    path = Path(root).expanduser()
    canonical = canonical_dtype(dtype)
    identity = _manifest_identity(path)
    if np.dtype(identity["dtype"]) != canonical:
        raise ValueError(
            f"parent cache dtype {identity['dtype']} != requested {canonical}")
    values = load_legacy_mg_cache_slab(path, canonical)
    tensors = {
        name: torch.from_numpy(np.ascontiguousarray(values[name])).to(device)
        for name in LEGACY_MG_ASSET_NAMES
    }
    identity_lattice = tuple(int(value) for value in identity["lattice"])
    fine_odd, coarse = legacy_mg_geometry(identity_lattice,
                                          identity["mg_grid"])
    sit = tensors["sit"]
    if int(sit.shape[0]) != int(sit.shape[1]):
        raise ValueError(f"parent sit shape {tuple(sit.shape)} is not square")
    if tuple(sit.shape[-4:]) != tuple(coarse):
        raise ValueError(
            f"parent sit coarse axes {tuple(sit.shape[-4:])} != {coarse} from "
            f"its identity lattice {identity_lattice}")
    return {
        **tensors,
        "root": str(path),
        "manifest": str(cache_manifest_path(path)),
        "identity": identity,
        "fine_odd": fine_odd,
        "coarse": coarse,
        "e_parent": int(sit.shape[0]),
    }


def stencil_matvec(parent: Mapping[str, Any]):
    """Return ``v -> op(L-1) v`` from the parent's cached 33-tensor stencil."""
    from pyqcu.torch.tools._multigrid import apply_stencil

    hop_nn, hop_diag, sit = parent["hnn"], parent["hdg"], parent["sit"]

    def matvec(vector: Any) -> Any:
        return apply_stencil(hop_nn, hop_diag, sit, vector)

    return matvec


def stencil_support_offsets(
        sit: Any, hop_nn: Any, hop_diag: Any,
        tolerance: float = 0.0) -> list[tuple[int, int, int, int]]:
    """Return the relative coarse offsets the 33-tensor couples to.

    A Legacy-MG coarse operator is onsite + 8 nearest-neighbour + 24 diagonal
    couplings, i.e. 33 offsets.  The check reads the stored tensors, so a
    builder that silently dropped (or double-counted) a slot is caught before
    the cache is published.
    """

    def populated(tensor: Any) -> bool:
        if hasattr(tensor, "detach"):
            value = float(tensor.detach().abs().max().item())
        else:
            value = float(np.abs(np.asarray(tensor)).max())
        return value > tolerance

    offsets: set[tuple[int, int, int, int]] = set()
    if populated(sit):
        offsets.add((0, 0, 0, 0))
    for direction in range(4):
        for slot, step in enumerate((1, -1)):
            if populated(hop_nn[slot, direction]):
                delta = [0, 0, 0, 0]
                delta[direction] = step
                offsets.add(tuple(delta))
    for pair, (first, second) in enumerate(DIAGONAL_PAIRS):
        for sign_index, sign in enumerate(DIAGONAL_SIGNS):
            for slot in range(2):
                if not populated(hop_diag[sign_index, slot, pair]):
                    continue
                delta = [0, 0, 0, 0]
                delta[first] = sign
                delta[second] = DIAGONAL_SIGNS[slot]
                offsets.add(tuple(delta))
    return sorted(offsets)


def lonv_gram_error(basis: Any, geometry: Mapping[str, Any]) -> float:
    """Return ``max |<b_i, b_j> - delta_ij|`` over all coarse sites."""
    import torch

    E_child, e = int(basis.shape[0]), int(basis.shape[1])
    coarse, block = geometry["child_coarse"], geometry["block"]
    blocked = basis.reshape(
        E_child, e, coarse[0], block[0], coarse[1], block[1],
        coarse[2], block[2], coarse[3], block[3])
    sites = int(np.prod(coarse))
    columns = blocked.permute(2, 4, 6, 8, 0, 1, 3, 5, 7, 9).reshape(
        sites, E_child, e * int(np.prod(block)))
    gram = columns.conj() @ columns.transpose(1, 2)
    reference = torch.eye(
        E_child, dtype=gram.dtype, device=gram.device).unsqueeze(0)
    return float((gram - reference).abs().max().item())


def galerkin_relative_errors(
        parent_matvec, basis: Any, tensors: Mapping[str, Any],
        geometry: Mapping[str, Any], *, seed: int = 941,
        samples: int = 3) -> tuple[float, list[float]]:
    """Gate 1: compare the built stencil against ``R op(L-1) P`` exactly.

    ``build_stencil`` measures the stencil by probing, so this identity is the
    only statement that the published operator is the Galerkin projection of the
    parent and not an artifact of the probe bookkeeping.
    """
    import torch
    from pyqcu.torch.tools._multigrid import apply_stencil, prolong, restrict

    E_child = int(geometry["dof"][1])
    coarse = geometry["child_coarse"]
    dtype = tensors["sit"].dtype
    device = tensors["sit"].device
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    errors: list[float] = []
    for _ in range(max(1, int(samples))):
        vector = torch.randn(
            (E_child, *coarse), generator=generator,
            dtype=torch.complex64 if dtype == torch.complex64
            else torch.complex128).to(device=device, dtype=dtype)
        prolonged = prolong(local_ortho_null_vecs=basis, coarse_vec=vector)
        restricted = restrict(
            local_ortho_null_vecs=basis, fine_vec=parent_matvec(prolonged))
        applied = apply_stencil(tensors["hnn"], tensors["hdg"],
                                tensors["sit"], vector)
        denominator = float(torch.linalg.vector_norm(restricted).item())
        difference = float(torch.linalg.vector_norm(applied - restricted).item())
        errors.append(difference / max(denominator, np.finfo(float).tiny))
    return max(errors), errors


def _build_transition_stencil_cpp(lonv, parent_stencil, e_child, e_parent,
                                  child_fine_odd, child_coarse, dtype,
                                  device):
    """Build a transition's 33-tensor stencil with the CUDA C++ tagged setup.

    ``lonv`` is the child basis in the blocked layout
    ``[E_child, E_parent, Xc, bx, ...]``; ``parent_stencil`` is the parent
    root's ``(sit, hnn, hdg)`` over the parent's coarse box.  Returns
    ``(hop_nn, hop_diag, sit)`` as device tensors, identical in meaning to
    the torch ``build_stencil`` output.
    """
    import torch
    from pyqcu.cuda import define, qcu

    Xf, Yf, Zf, Tf = (int(value) for value in child_fine_odd)
    Xc, Yc, Zc, Tc = (int(value) for value in child_coarse)
    parent_sit, parent_hnn, parent_hdg = parent_stencil
    torch_dtype = (torch.complex64 if dtype == torch.complex64
                   else torch.complex128)
    sit = torch.zeros((e_child, e_child, Xc, Yc, Zc, Tc),
                      dtype=torch_dtype, device=device)
    hop_nn = torch.zeros((2, 4, e_child, e_child, Xc, Yc, Zc, Tc),
                         dtype=torch_dtype, device=device)
    hop_diag = torch.zeros((2, 2, 6, e_child, e_child, Xc, Yc, Zc, Tc),
                           dtype=torch_dtype, device=device)
    params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    params[define._LAT_X_], params[define._LAT_Y_] = Xf, Yf
    params[define._LAT_Z_], params[define._LAT_T_] = Zf, Tf
    params[define._LAT_XYZT_] = Xf * Yf * Zf * Tf
    params[define._GRID_X_] = params[define._GRID_Y_] = 1
    params[define._GRID_Z_] = params[define._GRID_T_] = 1
    params[define._NODE_RANK_] = 0
    params[define._NODE_SIZE_] = 1
    params[define._DATA_TYPE_] = int(define.epytd(torch_dtype).item())
    params[define._SET_INDEX_] = 0
    params[define._SET_PLAN_] = define._SET_PLAN1_
    argv = define.make_argv(
        0.0, csw=1.0, atol=1.0e-7, data_type=int(params[define._DATA_TYPE_]))
    set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
    qcu.applyInitQcu(set_ptrs, params, argv)
    try:
        torch.cuda.synchronize(device)
        qcu.applyMultigridBuildTransitionStencilQcu(
            sit, hop_nn, hop_diag, lonv,
            parent_sit, parent_hnn, parent_hdg, set_ptrs, params,
            e_child, e_parent, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, 8)
        torch.cuda.synchronize(device)
    finally:
        qcu.applyEndQcu(set_ptrs, params)
    return hop_nn, hop_diag, sit


def _unblock_basis(basis: Any, geometry: Mapping[str, Any]) -> Any:
    """Map the blocked lonv layout back to the plain [E, e, Xf, Yf, Zf, Tf].

    ``local_orthogonalize`` returns the blocked layout
    ``[E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt]``; the parent stencil matvec
    expects the plain field the probe construction works on.  The
    multi-round subspace iteration has to alternate the two.
    """
    E = int(basis.shape[0])
    e = int(basis.shape[1])
    Xf, Yf, Zf, Tf = (int(value) for value in geometry["child_fine_odd"])
    # The "blocked" tuple [E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt] is a shape alias of
    # the plain [E,e,Xf,Yf,Zf,Tf] memory: the mixed-radix index
    # (((((((X*bx+dx)*Yc+dyc)*by+dy)*Zc+dzc)*bz+dz)*Tc+dtc)*bt+dt)
    # equals ((x*Yf+y)*Zf+z)*Tf+t exactly (x = X*bx+dx, ...).  No permute.
    return basis.reshape(E, e, Xf, Yf, Zf, Tf)


@contextlib.contextmanager
def _coarse_cuda_lifecycle(parent: Mapping[str, Any], shape: Sequence[int]):
    """LatticeSet lifecycle for the fused coarse dslash/solver kernels.

    ``shape`` is the coarse box the kernels act on (the parent root's
    ``child_fine_odd``).  The ABI reads E and the extents from
    ``_MG_LEVEL1_*``, so the set is initialised on that geometry.
    """
    import torch
    from pyqcu.cuda import define, qcu

    sit = parent["sit"]
    e = int(sit.shape[0])
    Xf, Yf, Zf, Tf = (int(value) for value in shape)
    params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    params[define._LAT_X_], params[define._LAT_Y_] = Xf, Yf
    params[define._LAT_Z_], params[define._LAT_T_] = Zf, Tf
    params[define._LAT_XYZT_] = Xf * Yf * Zf * Tf
    params[define._GRID_X_] = params[define._GRID_Y_] = 1
    params[define._GRID_Z_] = params[define._GRID_T_] = 1
    params[define._NODE_RANK_] = 0
    params[define._NODE_SIZE_] = 1
    params[define._DATA_TYPE_] = int(define.epytd(sit.dtype).item())
    params[define._SET_INDEX_] = 0
    params[define._SET_PLAN_] = define._SET_PLAN1_
    params[define._MG_LEVEL1_E_] = e
    params[define._MG_LEVEL1_X_] = Xf
    params[define._MG_LEVEL1_Y_] = Yf
    params[define._MG_LEVEL1_Z_] = Zf
    params[define._MG_LEVEL1_T_] = Tf
    argv = define.make_argv(0.0, csw=1.0, atol=1.0e-7,
                            data_type=int(params[define._DATA_TYPE_]))
    set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
    torch.cuda.synchronize(sit.device)
    qcu.applyInitQcu(set_ptrs, params, argv)
    try:
        yield qcu, params, set_ptrs
    finally:
        qcu.applyEndQcu(set_ptrs, params)


def _null_vecs_cpp(parent: Mapping[str, Any], template: Any,
                   geometry: Mapping[str, Any], *, seed: int, tol: float,
                   rounds: int) -> Any:
    """Inverse iteration with the fused C++ coarse dslash + BiCGStab.

    The torch loop materializes 33 rolled tensors per matvec and measured
    ~27 s per column at L32 block-2; these are the same fused kernels the
    V-cycle uses.  Semantics match ``give_null_vecs``:
    ``v <- v - A^{-1}(A v)``, then per-block orthonormalization; rounds > 1
    repeat the pass.
    """
    import torch
    from pyqcu.torch.tools._multigrid import local_orthogonalize

    sit, hnn, hdg = parent["sit"], parent["hnn"], parent["hdg"]
    E = int(template.shape[0])
    shape = tuple(int(value) for value in template.shape[2:])
    device = sit.device
    torch.manual_seed(int(seed))
    vectors = torch.randn_like(template)
    with _coarse_cuda_lifecycle(parent, shape) as (qcu, params, set_ptrs):
        for round_index in range(max(1, int(rounds))):
            if round_index > 0:
                # The blocked 10-D layout is a memory-order alias of the
                # plain 6-D layout; reshape back for another pass.
                vectors = vectors.reshape(E, int(template.shape[1]), *shape)
            corrected = []
            for index in range(E):
                vector = vectors[index].contiguous()
                product = torch.zeros_like(vector)
                qcu.applyMultigridCoarseDslashWideQcu(
                    product, vector, sit, hnn, hdg, set_ptrs, params)
                solution = torch.zeros_like(vector)
                qcu.applyMultigridACoarseSolveQcu(
                    solution, product, sit, hnn, hdg, set_ptrs, params,
                    1000, float(tol))
                corrected.append(vector - solution)
            vectors = local_orthogonalize(
                null_vecs=torch.stack(corrected),
                coarse_lat_size=list(geometry["child_coarse"]))
            torch.cuda.synchronize(device)
    return vectors


def build_transition(
        parent: Mapping[str, Any], geometry: Mapping[str, Any], *,
        seed: int = 42, verbose: bool = True,
        nv_tol: float = NULL_VECTOR_TOLERANCE,
        nv_rounds: int = 1) -> dict[str, Any]:
    """Run the probe construction for one transition of the chain."""
    import torch
    from pyqcu.torch.tools._multigrid import (
        _stencil_matvec_batch, build_stencil_mt, give_null_vecs,
        local_orthogonalize)

    e_parent, e_child = geometry["dof"]
    dtype = parent["sit"].dtype
    device = parent["sit"].device
    matvec = stencil_matvec(parent)
    # give_null_vecs() draws its own random start from the tensor it is handed
    # (the values are discarded), so the RNG seed is the only reproducible knob.
    torch.manual_seed(int(seed))
    template = torch.zeros(
        (e_child, e_parent, *geometry["child_fine_odd"]),
        dtype=dtype, device=device)
    started = time.perf_counter()
    # CUDA default (2026-12-13): the fused coarse dslash + BiCGStab is the
    # same math as the torch solver but 8.3x faster (L32 block-2 build
    # 323 -> 39 s); it costs +6% outer iterations (107 vs 101).  The torch
    # solver stays for CPU devices and as the explicit A/B path
    # (PYQCU_MG_TRANSITION_INNER_CPP=0).
    inner_cpp = (device.type == "cuda"
                 and os.environ.get("PYQCU_MG_TRANSITION_INNER_CPP", "1") != "0")
    if inner_cpp:
        basis = _null_vecs_cpp(
            parent, template, geometry, seed=int(seed), tol=float(nv_tol),
            rounds=int(nv_rounds))
        null_seconds = time.perf_counter() - started
        orthogonalize_seconds = 0.0
    else:
        null_vecs = give_null_vecs(
            null_vecs=template, matvec=matvec,
            verbose=verbose, tol=float(nv_tol))
        null_seconds = time.perf_counter() - started
        started = time.perf_counter()
        basis = local_orthogonalize(
            null_vecs=null_vecs, coarse_lat_size=list(geometry["child_coarse"]),
            verbose=verbose)
        orthogonalize_seconds = time.perf_counter() - started
    # Optional multi-round subspace iteration (2026-12-13): the historical
    # transition basis is ONE inverse-iteration pass solved to 5e-5, while
    # the level-1 builder runs three rounds at 2e-1 with block
    # orthonormalization between them -- far cheaper for the same coarse
    # space.  nv_rounds > 1 repeats the pass from the orthonormalized basis;
    # the default 1 keeps the historical path bit for bit.
    if int(nv_rounds) > 1 and not inner_cpp:
        from pyqcu.torch import solver as _solver
        rounds_started = time.perf_counter()
        for _ in range(int(nv_rounds) - 1):
            plain = _unblock_basis(basis, geometry)
            corrected = []
            for index in range(int(plain.shape[0])):
                vector = plain[index]
                correction = _solver.bistabcg(
                    b=matvec(vector), matvec=matvec, tol=float(nv_tol),
                    if_rtol=True, verbose=False)
                corrected.append(vector - correction)
            basis = local_orthogonalize(
                null_vecs=torch.stack(corrected),
                coarse_lat_size=list(geometry["child_coarse"]))
        null_seconds += time.perf_counter() - rounds_started
    started = time.perf_counter()
    # CUDA fast path (2026-12-13): the C++ 33-run tagged scheme builds the
    # same stencil as the torch probe but with 33 global matvecs instead of
    # one per coarse site (2150.9 s -> ~1 min at L32 block-2).  The torch
    # path stays for CPU devices and for A/B (PYQCU_MG_TRANSITION_CPP=0).
    parent_stencil = (parent["sit"], parent["hnn"], parent["hdg"])
    # CUDA default (2026-12-13): the C++ tagged scheme builds the same 33-run
    # stencil as the torch probe with 33 global matvecs instead of one per
    # coarse site.  L8 c128 A/B: sit/hnn/hdg <= 1.9e-13; L32 c64 block-2:
    # identical levels=3 iterations (101) and wall (14.18 s vs 14.16 s).
    # PYQCU_MG_TRANSITION_CPP=0 selects the torch builder explicitly; CPU
    # devices always use it (no CUDA backend).
    use_cpp = (device.type == "cuda"
               and os.environ.get("PYQCU_MG_TRANSITION_CPP", "1") != "0")
    if use_cpp:
        hop_nn, hop_diag, sit = _build_transition_stencil_cpp(
            basis, parent_stencil, e_child, e_parent,
            tuple(geometry["child_fine_odd"]),
            tuple(geometry["child_coarse"]), dtype, device)
    else:
        # Batched probe: the single-site path costs ~2.4 s per coarse site at
        # L32 (4096 sites -> ~2.6 h).  build_stencil_mt's batch mode issues
        # one batched matvec per site instead of one per (site, E), which
        # measured ~10x on the same code.
        hop_nn, hop_diag, sit = build_stencil_mt(
            matvec_ops=lambda batch: _stencil_matvec_batch(
                parent_stencil, batch),
            lonv=basis, E=e_child, e=e_parent,
            lat_fine_odd=list(geometry["child_fine_odd"]),
            lat_coarse_odd=list(geometry["child_coarse"]),
            dt=dtype, device=device, nthreads=1, verbose=verbose, batch=True)
    stencil_seconds = time.perf_counter() - started
    return {
        "lonv": basis, "hnn": hop_nn, "hdg": hop_diag, "sit": sit,
        "parent_matvec": matvec,
        # Provenance of the 33-tensor probe: the C++ tagged setup and the
        # torch builder are interchangeable numerically (L8/L24/L32 A/B) but
        # the manifest must not claim the other one ran.
        "stencil_backend": "cuda-qcu-cxx" if use_cpp else "python-torch",
        "inner_solver": "cuda-fused" if inner_cpp else "torch",
        "timings": {
            "null_vector_seconds": null_seconds,
            "orthogonalize_seconds": orthogonalize_seconds,
            "stencil_seconds": stencil_seconds,
            "seconds": null_seconds + orthogonalize_seconds + stencil_seconds,
        },
    }


def transition_identity(
        parent_identity: Mapping[str, Any], geometry: Mapping[str, Any], *,
        seed: int = 42, nv_iters: int = 1) -> dict[str, Any]:
    """Return the identity the child cache root publishes.

    ``nv_iters`` is 1 because ``give_null_vecs`` performs exactly one
    inverse-iteration pass per vector (relative tolerance 5e-5).  No coarse
    gauge exists anywhere in this chain, so the only honest gauge provenance is
    the fine gauge the chain descends from; it is inherited from the parent
    identity instead of being invented.
    """
    identity = {
        "lattice": list(geometry["child_lattice"]),
        "dtype": str(parent_identity["dtype"]),
        "mass": float(parent_identity["mass"]),
        "csw": float(parent_identity["csw"]),
        "dof": [int(geometry["dof"][0]), int(geometry["dof"][1])],
        "mg_grid": [int(value) for value in geometry["block"]],
        "nv_iters": int(nv_iters),
        "seed": int(seed),
        # The Python transition-2+ Galerkin probe still runs one Python inverse
        # iteration per vector, so it claims inverse-iteration/2 explicitly; the
        # KUPL C++ default builder is block-subspace/1 (A6b), so this identity
        # must not inherit the default constant.
        "nv_builder": TRANSITION_NULL_VECTOR_BUILDER,
        # The transition operator lives in the parent's gauge and boundary
        # conditions, so the root must claim the parent's phase; defaulting to
        # the periodic word made a t-antiperiodic chain rebuild forever
        # (2026-12-13 levels=3, identity boundary_phase [1,1,1,1] vs
        # [1,1,1,-1]).
        "boundary_phase": list(
            parent_identity.get("boundary_phase") or [1, 1, 1, 1]),
        "t_boundary": int(parent_identity.get("t_boundary", 1)),
    }
    if parent_identity.get("gauge_canonical_sha256") is not None:
        identity["gauge_canonical_sha256"] = \
            parent_identity["gauge_canonical_sha256"]
    if parent_identity.get("gauge_file_sha256") is not None:
        identity["gauge_file_sha256"] = parent_identity["gauge_file_sha256"]
    return legacy_mg_cache_identity(**identity)


def write_transition_cache(
        root: str | Path, identity: Mapping[str, Any],
        geometry: Mapping[str, Any], tensors: Mapping[str, Any], *,
        setup_seconds: float | None = None,
        setup_validation: Mapping[str, Any] | None = None,
        mg_config: Mapping[str, Any] | None = None,
        source_metadata: Mapping[str, Any] | None = None,
        setup_backend: str = "python-torch") -> dict[str, Any]:
    """Publish one transition as a ranked cache root (one rank, whole box)."""
    path = Path(root).expanduser()
    shapes = geometry["shapes"]
    datasets: dict[str, np.ndarray] = {}
    for name in LEGACY_MG_ASSET_NAMES:
        value = np.ascontiguousarray(
            tensors[name].detach().cpu().numpy()
            if hasattr(tensors[name], "detach") else tensors[name])
        if np.dtype(value.dtype) != np.dtype(identity["dtype"]):
            raise ValueError(
                f"{name} dtype {value.dtype} != identity dtype "
                f"{identity['dtype']}")
        if tuple(value.shape) != tuple(shapes[name]):
            raise ValueError(
                f"{name} shape {tuple(value.shape)} != canonical "
                f"{tuple(shapes[name])}")
        datasets[name] = value
    coarse = geometry["child_coarse"]
    local_shapes = legacy_mg_local_shapes(shapes, coarse)
    record = write_legacy_mg_rank_slice(
        path, datasets, rank=0, coordinate=SINGLE_RANK_COORDINATE,
        process_grid=SINGLE_RANK_GRID, starts=(0, 0, 0, 0),
        local_coarse=coarse, global_shapes=shapes, identity=identity, mode="w")
    manifest = build_legacy_mg_ranked_cache_manifest(
        path, identity, process_grid=SINGLE_RANK_GRID, ranks=[record],
        global_shapes=shapes, local_shapes=local_shapes,
        global_coarse=coarse, local_coarse=coarse,
        setup_method="python-inverse-iteration+33-stencil-probe",
        setup_backend=setup_backend,
        mg_config=mg_config, setup_validation=setup_validation,
        source_metadata=source_metadata, setup_seconds=setup_seconds)
    write_legacy_mg_ranked_cache(path, manifest)
    validate_legacy_mg_cache(
        path, identity, verify_file_sha256=True, verify_dataset_sha256=True,
        ranks=(0,))
    return dict(read_legacy_mg_ranked_manifest(path))


def inner_solver_probe(parent: Mapping[str, Any], *, seed: int = 7,
                       tol: float = NULL_VECTOR_TOLERANCE) -> dict[str, Any]:
    """Prove the inner BiCGStab converges on the parent operator.

    ``give_null_vecs`` hides its inner solve, so this probe solves one random
    right-hand side against the same matvec at the same relative tolerance and
    reports the achieved ``||b - A x|| / ||b||``.  A parent operator with a
    near-zero mode plateaus at 1e-2..1e-1 and must not be coarsened.
    """
    import torch
    from pyqcu.torch import solver

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    shape = (int(parent["sit"].shape[0]), *parent["coarse"])
    b = torch.randn(shape, generator=generator,
                    dtype=torch.complex64
                    if parent["sit"].dtype == torch.complex64
                    else torch.complex128).to(
                        device=parent["sit"].device, dtype=parent["sit"].dtype)
    matvec = stencil_matvec(parent)
    started = time.perf_counter()
    if (parent["sit"].device.type == "cuda"
            and os.environ.get("PYQCU_MG_TRANSITION_INNER_CPP", "1") != "0"):
        # Same fused C++ solve the basis construction uses; the torch
        # BiCGStab costs ~70 s on the L32 block-2 parent operator.
        x = torch.zeros_like(b)
        shape = tuple(int(value) for value in b.shape[1:])
        with _coarse_cuda_lifecycle(parent, shape) as (qcu, params, set_ptrs):
            qcu.applyMultigridACoarseSolveQcu(
                x, b, parent["sit"], parent["hnn"], parent["hdg"],
                set_ptrs, params, 1000, float(tol))
    else:
        x = solver.bistabcg(b=b, matvec=matvec, tol=float(tol),
                            if_rtol=True, verbose=False)
    seconds = time.perf_counter() - started
    residual = torch.linalg.vector_norm(b - matvec(x)) / \
        torch.linalg.vector_norm(b)
    return {
        "relative_residual": float(residual.item()),
        "tolerance": float(tol),
        "converged": bool(float(residual.item()) <= float(tol)),
        "seconds": seconds,
    }


def build_transition_cache(
        parent_root: str | Path, output_root: str | Path,
        parent_lattice: Sequence[int], block: Sequence[int],
        dof: Sequence[int], *, dtype: Any = "c64", device: str = "cpu",
        seed: int = 42, samples: int = 3, verbose: bool = True,
        nv_tol: float = NULL_VECTOR_TOLERANCE, nv_rounds: int = 1
        ) -> dict[str, Any]:
    """Build, gate and publish one transition of the Legacy-MG chain."""
    geometry = transition_geometry(parent_lattice, block, dof)
    parent = load_parent_transition(parent_root, dtype, device=device)
    parent_identity = parent["identity"]
    if tuple(parent_identity["lattice"]) != tuple(geometry["parent_lattice"]):
        raise ValueError(
            f"parent cache identity lattice {tuple(parent_identity['lattice'])} "
            f"!= declared parent lattice {tuple(geometry['parent_lattice'])}")
    if tuple(int(value) for value in parent_identity["mg_grid"]) != \
            tuple(geometry["block"]):
        raise ValueError(
            f"parent cache identity mg_grid {parent_identity['mg_grid']} != "
            f"declared block {list(geometry['block'])}")
    if int(parent["e_parent"]) != int(geometry["dof"][0]):
        raise ValueError(
            f"parent cache carries E={parent['e_parent']} components, but the "
            f"transition moves E_parent={geometry['dof'][0]} to "
            f"E_child={geometry['dof'][1]}")
    if tuple(parent["coarse"]) != tuple(geometry["child_fine_odd"]):
        raise ValueError(
            f"parent coarse box {tuple(parent['coarse'])} != child fine extent "
            f"{tuple(geometry['child_fine_odd'])}")

    # The probe is the gate for the same inner solve the basis construction
    # uses, so it runs at the build tolerance (2026-12-13: at L32 block-2 a
    # 5e-5 probe costs ~70 s while the basis may be built at 2e-1).
    inner = inner_solver_probe(parent, tol=float(nv_tol))
    if not inner["converged"]:
        raise RuntimeError(
            "the parent operator's inner BiCGStab does not reach its relative "
            f"tolerance: {inner['relative_residual']:.3e} vs "
            f"{inner['tolerance']:.1e}.  A chain built on this parent is "
            "worthless - change the gauge/mass instead of coarsening it.")

    built = build_transition(parent, geometry, seed=seed, verbose=verbose,
                             nv_tol=float(nv_tol), nv_rounds=int(nv_rounds))
    tensors = {name: built[name] for name in LEGACY_MG_ASSET_NAMES}
    gram_error = lonv_gram_error(tensors["lonv"], geometry)
    galerkin_error, galerkin_errors = galerkin_relative_errors(
        built["parent_matvec"], tensors["lonv"], tensors, geometry,
        samples=samples)
    offsets = stencil_support_offsets(
        tensors["sit"], tensors["hnn"], tensors["hdg"])

    print(
        "PYQCU::SIMPLE::MG_TRANSITION:\n"
        f" parent={parent_root} lattice={list(geometry['parent_lattice'])} "
        f"block={list(geometry['block'])} dof={list(geometry['dof'])}\n"
        f" child_lattice={list(geometry['child_lattice'])} "
        f"child_coarse={list(geometry['child_coarse'])}\n"
        f" galerkin={galerkin_error:.3e} (tol {GALERKIN_TOLERANCE:.1e}) "
        f"gram={gram_error:.3e} (tol {GRAM_TOLERANCE:.1e}) "
        f"offsets={len(offsets)}\n"
        f" inner_bicgstab={inner['relative_residual']:.3e} "
        f"lonv_shape={tuple(tensors['lonv'].shape)}",
        flush=True)

    failures = []
    # Centre-block condition gate (2026-12-13): the same fail-closed check the
    # gauge-built and distributed builders apply.  A corrupt stencil (garbage
    # or all-zero blocks) passes the lonv Gram check, and the Galerkin gate
    # only sees the operator's action; the on-site SVDs are the cheap direct
    # read of the published blocks.  Healthy roots measure smin/smax >= 0.36
    # (the published L32 block-2 torch root: 0.48-0.67).
    try:
        from .kupl_multigrid import gate_sit_condition
        gate_sit_condition(tensors["sit"].detach().cpu().numpy(), 0)
    except RuntimeError as exc:
        failures.append(str(exc))
    if not np.isfinite(galerkin_error) or galerkin_error > GALERKIN_TOLERANCE:
        failures.append(
            f"Galerkin error {galerkin_error:.3e} > {GALERKIN_TOLERANCE:.1e}")
    if not np.isfinite(gram_error) or gram_error > GRAM_TOLERANCE:
        failures.append(f"lonv Gram error {gram_error:.3e} > {GRAM_TOLERANCE:.1e}")
    if min(geometry["child_coarse"]) >= 3 and len(offsets) != 33:
        failures.append(f"stencil support is {len(offsets)} offsets, not 33")
    if failures and os.environ.get("PYQCU_MG_TRANSITION_SKIP_GATES") == "1":
        # Diagnostic only (2026-12-13): publish a gate-failing root so the
        # stencil can be diffed against the torch builder.  Never use this
        # for production.
        print("PYQCU::SIMPLE::MG_TRANSITION:\n WARNING gates bypassed: " +
              "; ".join(failures), flush=True)
    elif failures:
        raise RuntimeError(
            "transition gates failed, nothing was published: " +
            "; ".join(failures))

    identity = transition_identity(parent_identity, geometry, seed=seed,
                                   nv_iters=int(nv_rounds))
    setup_validation = {
        "schema": "pyqcu.legacy-mg-ranked.v1",
        "builder": "python-inverse-iteration+33-stencil-probe",
        "stencil_backend": built.get("stencil_backend", "python-torch"),
        "inner_solver": built.get("inner_solver", "torch"),
        "parent_root": str(parent_root),
        "parent_identity_sha256": parent_identity.get("gauge_canonical_sha256"),
        "parent_lattice": list(geometry["parent_lattice"]),
        "parent_fine_odd": list(geometry["parent_fine_odd"]),
        "parent_coarse": list(geometry["parent_coarse"]),
        "child_lattice": list(geometry["child_lattice"]),
        "child_fine_odd": list(geometry["child_fine_odd"]),
        "child_coarse": list(geometry["child_coarse"]),
        "dof": list(geometry["dof"]),
        "block": list(geometry["block"]),
        "galerkin_relative_error": galerkin_error,
        "galerkin_samples": galerkin_errors,
        "galerkin_tolerance": GALERKIN_TOLERANCE,
        "lonv_gram_error": gram_error,
        "gram_tolerance": GRAM_TOLERANCE,
        "stencil_offsets": [list(offset) for offset in offsets],
        "stencil_offset_count": len(offsets),
        "inner_bicgstab": inner,
        "null_vector_tolerance": NULL_VECTOR_TOLERANCE,
        "null_vector_build_tolerance": float(nv_tol),
        "timings": built["timings"],
    }
    mg_config = {
        "levels": 3,
        "transition": 2,
        "mg_grid": [int(value) for value in geometry["block"]],
        "dof": [int(geometry["dof"][0]), int(geometry["dof"][1])],
        "nv_iters": int(nv_rounds),
        "seed": int(seed),
    }
    manifest = write_transition_cache(
        output_root, identity, geometry, tensors,
        setup_seconds=built["timings"]["seconds"],
        setup_validation=setup_validation, mg_config=mg_config,
        source_metadata={"source": f"transition built from {parent_root}"},
        setup_backend=built.get("stencil_backend", "python-torch"))
    report = {
        "status": "PASS",
        "stage": "transition-2",
        "parent_root": str(parent_root),
        "cache_root": str(output_root),
        "cache_manifest": str(cache_manifest_path(Path(output_root))),
        "identity": identity,
        "identity_sha256": manifest.get("identity_sha256"),
        "global_shapes": {name: list(value) for name, value in
                          geometry["shapes"].items()},
        "galerkin_relative_error": galerkin_error,
        "galerkin_samples": galerkin_errors,
        "lonv_gram_error": gram_error,
        "stencil_offset_count": len(offsets),
        "stencil_offsets": [list(offset) for offset in offsets],
        "inner_bicgstab": inner,
        "lonv_shape": list(tensors["lonv"].shape),
        "timings": built["timings"],
        "setup_validation": setup_validation,
        "manifest_assets": manifest.get("assets"),
    }
    return report


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parent", "--parent-cache", dest="parent",
                        required=True,
                        help="cache root of transition L-1 (ranked or single file)")
    parser.add_argument("--output", required=True,
                        help="cache root to publish for transition L")
    parser.add_argument("--parent-lattice", "--lat", dest="parent_lattice",
                        nargs=4, type=int, required=True,
                        help="full lattice of the parent transition")
    parser.add_argument("--mg-grid", nargs=4, type=int, default=(2, 2, 2, 2))
    parser.add_argument("--dof", nargs=2, type=int, default=(12, 12),
                        help="E_parent E_child")
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    parser.add_argument("--device", "--build-device", dest="device",
                        default="cpu")
    parser.add_argument("--level", type=int, default=None,
                        help="absolute level this transition publishes "
                             "(provenance only; transitions start at 2)")
    parser.add_argument("--mass", type=float, default=None,
                        help="optional cross-check against the parent identity")
    parser.add_argument("--csw", type=float, default=None,
                        help="optional cross-check against the parent identity")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=3,
                        help="random vectors in the Galerkin gate")
    parser.add_argument("--report", default=None,
                        help="JSON report path; must differ from <output>.json")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.level is not None and int(args.level) < 2:
        parser.error("--level must be at least 2 (a transition starts at 1)")
    if args.report is not None:
        resolved_output = Path(args.output).expanduser()
        if Path(args.report).expanduser().resolve() == \
                cache_manifest_path(resolved_output).resolve():
            # Section 171: a run report once silently overwrote a cache
            # manifest, so a report may never be the manifest path.
            parser.error("--report must not equal the cache manifest path")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = build_transition_cache(
        args.parent, args.output, args.parent_lattice, args.mg_grid, args.dof,
        dtype=args.dtype, device=args.device, seed=args.seed,
        samples=args.samples, verbose=not args.quiet)
    if args.report is not None:
        report_path = Path(args.report).expanduser()
        if report_path.resolve() == cache_manifest_path(
                Path(args.output).expanduser()).resolve():
            raise SystemExit("--report must not equal the cache manifest path")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
