# [PASS-v20261220]
"""Torch multigrid building blocks.

Block aggregation/prolongation, coarse stencil assembly, and the batched
BiCGStab used by the legacy hierarchy.  The functions assume the parity or
full-field layouts documented in :mod:`pyqcu.torch.dslash`; they do not own a
hierarchy lifecycle (that is :class:`pyqcu.torch.solver.LegacyMultigrid`).
"""
# BACKEND-DIVERGENCE (CUDA-qcu / KUPL-qcu):
# These tools share the mathematical objects (33-tensor Galerkin coarse
# operator, block-local orthonormal null basis, adjoint restrict/prolong
# R = P^H) with the native backends, but the builders differ:
#   * null-vector builder: ``give_null_vecs`` uses per-column random inverse
#     iteration via Torch ``bistabcg``, while native CUDA/KUPL defaults use
#     ``block-subspace/1`` (per-column S x = v followed by per-block two-pass
#     MGS CGS2 over ``nv_iters`` rounds).  Bases differ; never compare lonv
#     arrays bitwise or mix cache providers/solvers across backends.
#   * shared 33-tensor layout: ``load_legacy_mg_assets`` reads
#     ``lonv=[E,e,X,x,Y,y,Z,z,T/2,t]``,
#     ``hnn=[2,4,E,E,X,Y,Z,T/2]``,
#     ``hdg=[2,2,6,E,E,X,Y,Z,T/2]`` and ``sit=[E,E,X,Y,Z,T/2]``.
#     Both full-field and parity ``LegacyMultigrid`` paths consume this cache;
#     a native solve must still use assets built by the same backend.
#   * stencil construction: Torch probes via Python einsum/window operations;
#     CUDA uses the batched window kernel in ``multigrid.cu`` and KUPL uses
#     the overlap patch builder in ``lattice_multigrid.cpp``.  The math is
#     P^H D P with the same storage convention, but floating-point summation
#     order differs (typical c64 difference 1e-7..1e-6).  The Legacy 33-tensor
#     half-split convention requires every coarse extent >= 2.
#   * local orthogonalization: CUDA dispatches native CGS2, CPU Torch uses
#     batched two-pass MGS, and NPU has a separate path; definitions match but
#     rounding/order differs at the ~1e-7 level.
# See skills/pyqcu-multigrid/SKILL.md (same-end setup rule) and
# docs/kupl_vs_cuda_algorithms_20261114.md section 6.
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from pyqcu import tools
import pyqcu.cann as _torch
from pyqcu.tools._legacy_mg_cache import (
    LEGACY_MG_ASSET_NAMES,
    file_sha256,
    load_legacy_mg_cache_slab,
    logical_dataset_sha256,
)
from . import _mpi_roll
force_use_npu = False


LEGACY_MG_ASSET_DATASETS = LEGACY_MG_ASSET_NAMES


def load_legacy_mg_assets(
        source: Union[str, Path, Mapping[str, Any]],
        dtype: Any = None, device: Any = None) -> Dict[str, Any]:
    """Load and validate the backend-neutral Legacy MG 33-tensor assets.

    The CUDA Legacy cache and the Torch Legacy hierarchy use the same blocked
    layouts ``lonv=[E,e,X,x,Y,y,Z,z,T/2,t]``,
    ``hnn=[2,4,E,E,X,Y,Z,T/2]``,
    ``hdg=[2,2,6,E,E,X,Y,Z,T/2]`` and
    ``sit=[E,E,X,Y,Z,T/2]``.  ``source`` may be an HDF5 path or an already
    loaded mapping with these four tensors.
    """
    # BACKEND-DIVERGENCE (cache consumption): this validates layout/shapes and
    # moves tensors only.  Assets must be built by the matching backend
    # builder (native CUDA/KUPL C++ builders or Torch build_stencil*).  Both
    # the full-field and compact-parity Torch LegacyMultigrid paths can
    # consume this cache, but mixing a cache built by one backend with another
    # backend's solve silently changes iteration counts/residuals; the
    # same-backend setup rule remains mandatory.
    if isinstance(source, Mapping):
        missing = sorted(set(LEGACY_MG_ASSET_DATASETS) - set(source))
        if missing:
            raise ValueError(f"Legacy MG asset mapping is missing {missing}")
        values = {name: source[name] for name in LEGACY_MG_ASSET_DATASETS}
        identities = dict(source.get("identities", {}))
        path = source.get("path")
        file_sha = source.get("file_sha256")
    else:
        import h5py

        path_value = Path(source).expanduser().resolve()
        if not path_value.is_file():
            raise FileNotFoundError(f"Legacy MG asset cache not found: {path_value}")
        values: Dict[str, Any] = {}
        identities: Dict[str, str] = {}
        with h5py.File(path_value, "r") as handle:
            missing = sorted(set(LEGACY_MG_ASSET_DATASETS) - set(handle))
            if missing:
                raise ValueError(
                    f"Legacy MG cache {path_value} is missing datasets {missing}")
            for name in LEGACY_MG_ASSET_DATASETS:
                dataset = handle[name]
                identities[name] = logical_dataset_sha256(dataset)
            source_dtype = np.dtype(handle[LEGACY_MG_ASSET_NAMES[0]].dtype)
        loaded = load_legacy_mg_cache_slab(path_value, source_dtype)
        values = {name: torch.from_numpy(loaded[name]) for name in LEGACY_MG_ASSET_NAMES}
        file_sha = file_sha256(path_value)
        path = str(path_value)

    converted: Dict[str, Any] = {}
    for name, value in values.items():
        tensor = value if hasattr(value, "to") else torch.as_tensor(value)
        kwargs: Dict[str, Any] = {}
        if device is not None:
            kwargs["device"] = device
        if dtype is not None:
            kwargs["dtype"] = dtype
        converted[name] = tensor.to(**kwargs).contiguous()

    lonv = converted["lonv"]
    hnn = converted["hnn"]
    hdg = converted["hdg"]
    sit = converted["sit"]
    if lonv.ndim != 10:
        raise ValueError(
            f"Legacy MG lonv must be 10-D blocked layout, got {tuple(lonv.shape)}")
    dof, local_dof = int(lonv.shape[0]), int(lonv.shape[1])
    coarse_shape = tuple(int(lonv.shape[index]) for index in (2, 4, 6, 8))
    if hnn.shape != (2, 4, dof, dof, *coarse_shape):
        raise ValueError(
            f"Legacy MG hnn shape {tuple(hnn.shape)} is inconsistent with "
            f"lonv {tuple(lonv.shape)}")
    if hdg.shape != (2, 2, 6, dof, dof, *coarse_shape):
        raise ValueError(
            f"Legacy MG hdg shape {tuple(hdg.shape)} is inconsistent with "
            f"lonv {tuple(lonv.shape)}")
    if sit.shape != (dof, dof, *coarse_shape):
        raise ValueError(
            f"Legacy MG sit shape {tuple(sit.shape)} is inconsistent with "
            f"lonv {tuple(lonv.shape)}")

    return {
        **converted,
        "path": path,
        "file_sha256": file_sha,
        "dataset_sha256": identities,
        "coarse_shape": coarse_shape,
    }


def give_null_vecs(
    null_vecs: torch.Tensor,
    matvec: Callable[[torch.Tensor], torch.Tensor],
    bistabcg: Optional[Callable] = None,
    normalize: bool = True, ortho_r: bool = False, ortho_null_vecs: bool = False, verbose: bool = True,
    tol: float = 5e-5,
) -> torch.Tensor:
    from pyqcu.torch import solver

    # BACKEND-DIVERGENCE (null-vector algorithm, 2026-12-18):
    # Torch builds null vectors column by column:
    #     v <- v - S^{-1}(S v)     (S^{-1} solved with Torch bistabcg at relative tolerance tol)
    # Each column is normalized independently; optional ortho_r/ortho_null_vecs
    # perform per-column Gram-Schmidt.
    # Native CUDA/KUPL defaults differ: they use block-subspace/1 iterations -- all E
    # columns together for nv_iters rounds, solving S x = v per column each round
    # (nv_tol) followed by two-pass MGS CGS2 orthogonalization over all E columns
    # per coarse block, and the wrapper finally converts to blocked layout
    # (lattice_solver.cpp / multigrid.cu; alignment record
    # logs/v202612160245.txt).  The KUPL legacy path with
    # KUPL_NV_BUILDER=inverse is the one that performs per-column inverse
    # iteration (inverse-iteration/2).
    # Consequence: on the same operator the Torch lonv differs from the native
    # cache lonv in values and spanned basis (block coherence and rank spectrum
    # also differ); they cannot be interchanged or compared elementwise, and
    # Torch iteration counts or convergence traces cannot be used to infer
    # CUDA/KUPL MG behavior.  For cross-backend comparison use setup→solve on
    # the same backend and judge by independent true residuals and
    # solution-vector differences.
    dof = null_vecs.shape[0]
    # NOTE: null_vecs parameter is used as a template for shape/dtype/device only.
    # The input tensor's values are discarded; a fresh random initialization
    # is used to seed the inverse iteration procedure.
    null_vecs = _torch.randn_like(null_vecs)  # [Eexyzt]
    for i in range(dof):
        if ortho_r:
            # Gram-Schmidt orthogonalization of r against previous vectors.
            # After normalize below, vdot(v_j, v_j) = 1, so the denominator
            # is already 1 and can be omitted. We keep it for robustness if
            # normalize=False.
            for j in range(0, i):
                proj = tools.vdot(null_vecs[j], null_vecs[i])
                norm_sq = 1.0 if normalize else tools.vdot(null_vecs[j], null_vecs[j])
                null_vecs[i] -= (proj / norm_sq) * null_vecs[j]
        # v=r-A^{-1}Ar
        # tol needs to be bigger...
        if bistabcg is not None:
            print("using custom bistabcg to give null vec......")
            null_vecs[i] -= bistabcg(b=matvec(null_vecs[i]),
                                     tol=tol, verbose=verbose)
        else:
            # dev84 fix: nv_tol/tol previously had absolute-tolerance semantics --
            # on large lattices with ‖Av‖~O(10²-10³), an absolute 5e-5 is nearly
            # an exact solve, v-A⁻¹(Av)≈ roundoff noise, and after normalization
            # one gets a random vector rather than a near-null mode (measured
            # ‖Sv‖/‖v‖≈0.4≈spectral RMS, ρ_V≈0.976, see
            # pyqcu/testing/qcu/multigrid/benchmarks/large_volume/report.md §3.2).
            # Switch to a relative tolerance.
            null_vecs[i] -= solver.bistabcg(b=matvec(null_vecs[i]),
                                            matvec=matvec, tol=tol,
                                            if_rtol=True, verbose=verbose)
        if ortho_null_vecs:
            # Gram-Schmidt orthogonalization of null_vecs (same optimization).
            for j in range(0, i):
                proj = tools.vdot(null_vecs[j], null_vecs[i])
                norm_sq = 1.0 if normalize else tools.vdot(null_vecs[j], null_vecs[j])
                null_vecs[i] -= (proj / norm_sq) * null_vecs[j]
        if normalize:
            null_vecs[i] /= tools.norm(null_vecs[i])
    if verbose and null_vecs.device.type != 'npu':
        print(f"PYQCU::TOOLS::MATRIX:\n Near-null space check:")
        flat = null_vecs.reshape(dof, -1)
        gram = (flat @ flat.conj().T).abs()
        off = gram.clone()
        off.fill_diagonal_(0)
        off_diag = off.max().item()
        for i in range(dof):
            Av = matvec(null_vecs[i])
            print(
                f"PYQCU::TOOLS::MATRIX:\n Vector {i}: ||A*v/v|| = {tools.norm(Av/null_vecs[i]):.6e}")
            print(
                f"PYQCU::TOOLS::MATRIX:\n tools.norm(null_vecs[{i}]):.6e:{tools.norm(null_vecs[i]):.6e}")
        print(
            f"PYQCU::TOOLS::MATRIX:\n Orthogonality: max|<v_i,v_j>| (i!=j) = {off_diag:.3e}")
    return null_vecs


def local_orthogonalize(null_vecs: torch.Tensor,
                        coarse_lat_size: List[int] = [2, 2, 2, 2],
                        normalize: bool = True,
                        verbose: bool = False) -> torch.Tensor:
    # BACKEND-DIVERGENCE (local ortho): on CUDA device this calls the native
    # applyMultigridLocalOrthogonalizeQcu directly (the same CGS2 as the CUDA
    # solver); the pure Torch path uses a batched matmul implementation of
    # two-pass MGS (CGS2), aligned semantically with native CGS2 (two-pass MGS,
    # same dependence threshold) but with a different floating-point summation
    # order; NPU uses local_orthogonalize_npu (a restricted einsum
    # implementation).  Cross-checking against the native cache lonv allows
    # ~1e-7 level differences, but rank deficiency or order-of-magnitude
    # deviations must not appear -- if they do, first check E > local_dim,
    # parity misalignment for odd local extents, or an incorrect
    # coarse_lat_size, rather than floating-point summation order.
    if null_vecs.device.type == 'npu' or force_use_npu:
        return local_orthogonalize_npu(null_vecs=null_vecs, coarse_lat_size=coarse_lat_size, normalize=normalize, verbose=verbose)
    assert null_vecs.ndim == 6, "PYQCU::TOOLS::MATRIX:\n Expected shape [E,e,X*x,Y*y,Z*z,T*t]"
    E, e, Xx, Yy, Zz, Tt = null_vecs.shape
    X, Y, Z, T = coarse_lat_size  # [xyzt]
    # sanity checks
    assert Xx % X == 0 and Yy % Y == 0 and Zz % Z == 0 and Tt % T == 0, \
        "PYQCU::TOOLS::MATRIX:\n Each lattice extent must be divisible by its coarse_lat_size factor."
    x, y, z, t = Xx // X, Yy // Y, Zz // Z, Tt // T
    local_dim = e * x * y * z * t
    if E > local_dim:
        raise ValueError(f"PYQCU::TOOLS::MATRIX:\n E={E} exceeds local_dim={local_dim}. "
                         f"PYQCU::TOOLS::MATRIX:\n Cannot produce {E} orthonormal columns in a {local_dim}-dim space.")
    if null_vecs.device.type == 'cuda':
        from pyqcu.cuda import define, qcu
        blocked = torch.empty_like(null_vecs)
        data_type = int(define.epytd(null_vecs.dtype).item())
        qcu.applyMultigridLocalOrthogonalizeQcu(
            null_vecs, blocked, E, e, Xx, Yy, Zz, Tt,
            X, Y, Z, T, data_type)
        x, y, z, t = Xx // X, Yy // Y, Zz // Z, Tt // T
        if verbose:
            print(
                "PYQCU::TOOLS::MATRIX:\n [local_orthogonalize] "
                f"in={tuple(null_vecs.shape)},"
                f"coarse_lat_size(X,Y,Z,T)={coarse_lat_size},"
                f"(x,y,z,t)=({x},{y},{z},{t}),local_dim={local_dim},"
                f"n_blocks={X * Y * Z * T},method=CUDA_CGS2")
        return blocked.reshape(E, e, X, x, Y, y, Z, z, T, t)
    # Reshape to expose coarse/fine structure: [E,e,X,x,Y,y,Z,z,T,t]
    v = null_vecs.reshape(E, e, X, x, Y, y, Z, z, T, t).clone()
    # Move coarse coords to the front (as batch): [X,Y,Z,T,E,e,x,y,z,t]
    v = v.permute(2, 4, 6, 8, 0, 1, 3, 5, 7, 9).contiguous()
    # Collapse to blocks: [n_blocks,E,local_dim]
    n_blocks = X*Y*Z*T
    v = v.view(n_blocks, E, local_dim)
    # Build A = [n_blocks,local_dim,E] (columns = E vectors at a coarse site)
    A = v.transpose(-2, -1)  # [n_blocks,local_dim,E]
    # A generic batched complex QR is extremely slow for thousands of tall,
    # skinny blocks on gfx906.  E is small (typically 6--24), so two-pass MGS
    # gives the same orthonormal column space with vectorized block matmuls.
    Q = torch.zeros_like(A)
    for column in range(E):
        vector = A[..., column]
        if column:
            previous = Q[..., :column]
            for _ in range(2):
                coefficients = torch.matmul(
                    previous.conj().transpose(-2, -1),
                    vector.unsqueeze(-1)).squeeze(-1)
                vector = vector - torch.matmul(
                    previous, coefficients.unsqueeze(-1)).squeeze(-1)
        column_norm = torch.linalg.vector_norm(
            vector, dim=-1, keepdim=True)
        real_dtype = vector.real.dtype
        threshold = torch.finfo(real_dtype).eps * max(1, local_dim)
        if bool((column_norm <= threshold).any()) or not bool(
                torch.isfinite(column_norm).all()):
            raise ValueError(
                "PYQCU::TOOLS::MATRIX:\n local orthogonalization encountered "
                "a linearly dependent or non-finite null-vector block")
        Q[..., column] = vector / column_norm
    # Restore lattice structure: [X,Y,Z,T,e,x,y,z,t,E]
    Q = Q.view(X, Y, Z, T, e, x, y, z, t, E)
    # Permute back to [E,e,X,x,Y,y,Z,z,T,t]
    Q = Q.permute(9, 4, 0, 5, 1, 6, 2, 7, 3, 8).contiguous()
    if verbose:
        print(f"PYQCU::TOOLS::MATRIX:\n [local_orthogonalize] in={tuple(null_vecs.shape)},coarse_lat_size(X,Y,Z,T)={coarse_lat_size},"
              f"PYQCU::TOOLS::MATRIX:\n (x,y,z,t)=({x},{y},{z},{t}),local_dim={local_dim},n_blocks={n_blocks},method=CGS2")
    return Q


def restrict(local_ortho_null_vecs: torch.Tensor, fine_vec: torch.Tensor) -> torch.Tensor:
    # BACKEND-DIVERGENCE (transfer): mathematically R = P^H (the same Galerkin
    # transfer definition as native restrict/prolong; lonv layout is blocked
    # [E,e,X,x,Y,y,Z,z,T,t]); Torch contracts in one einsum, while CUDA/KUPL use
    # wide-stencil/predecoded patch kernels, so summation order differs →
    # equivalence holds only to roundoff; if lonv itself was generated by Torch
    # give_null_vecs, its basis differs from the native block-subspace basis
    # (see the file header).
    dtype = fine_vec.dtype
    device = fine_vec.device
    if device.type == 'npu' or force_use_npu:
        return restrict_npu(local_ortho_null_vecs=local_ortho_null_vecs, fine_vec=fine_vec)
    _dtype = local_ortho_null_vecs.dtype
    _device = local_ortho_null_vecs.device
    if dtype != _dtype or device != _device:
        fine_vec = fine_vec.to(dtype=_dtype, device=_device)
    shape = local_ortho_null_vecs.shape
    _fine_vec = fine_vec.reshape(shape=shape[1:])
    return _torch.einsum(
        "EeXxYyZzTt,eXxYyZzTt->EXYZT", local_ortho_null_vecs.conj(), _fine_vec).to(dtype=dtype, device=device)


def prolong(local_ortho_null_vecs: torch.Tensor, coarse_vec: torch.Tensor) -> torch.Tensor:
    dtype = coarse_vec.dtype
    device = coarse_vec.device
    if device.type == 'npu' or force_use_npu:
        return prolong_npu(local_ortho_null_vecs=local_ortho_null_vecs, coarse_vec=coarse_vec)
    _dtype = local_ortho_null_vecs.dtype
    _device = local_ortho_null_vecs.device
    if dtype != _dtype or device != _device:
        coarse_vec = coarse_vec.to(dtype=_dtype, device=_device)
    shape = local_ortho_null_vecs.shape
    _coarse_vec = coarse_vec.reshape(shape=shape[0:1]+shape[-8:][::2])
    return _torch.einsum(
        "EeXxYyZzTt,EXYZT->eXxYyZzTt", local_ortho_null_vecs, _coarse_vec).reshape([shape[1], shape[-8]*shape[-7], shape[-6]*shape[-5], shape[-4]*shape[-3], shape[-2]*shape[-1]]).to(dtype=dtype, device=device)
def restrict_batch(local_ortho_null_vecs: torch.Tensor,
                   fine_vec: torch.Tensor) -> torch.Tensor:
    """Batched Galerkin restriction ``R = P^H`` on ``[B, e, ...]`` fields.

    One einsum contracts all right-hand sides; the NPU compatibility path
    loops the batch because the CANN complex layer limits tensor rank.
    """
    shape = local_ortho_null_vecs.shape
    expected_fine = (
        int(shape[1]),
        int(shape[2]) * int(shape[3]),
        int(shape[4]) * int(shape[5]),
        int(shape[6]) * int(shape[7]),
        int(shape[8]) * int(shape[9]),
    )
    if (fine_vec.ndim != 6 or
            tuple(int(v) for v in fine_vec.shape[1:]) != expected_fine):
        raise ValueError(
            "restrict_batch expects fine_vec shaped [B, e, Xf, Yf, Zf, Tf]="
            f"{expected_fine}, got {tuple(fine_vec.shape)}")
    dtype = fine_vec.dtype
    device = fine_vec.device
    _dtype = local_ortho_null_vecs.dtype
    _device = local_ortho_null_vecs.device
    work = fine_vec
    if dtype != _dtype or device != _device:
        work = work.to(dtype=_dtype, device=_device)
    if device.type == "npu" or force_use_npu:
        return torch.stack(
            [restrict_npu(local_ortho_null_vecs, item)
             for item in work], dim=0).to(dtype=dtype, device=device)
    batch = int(work.shape[0])
    flat = work.reshape(batch, *shape[1:])
    out = _torch.einsum(
        "EeXxYyZzTt,beXxYyZzTt->bEXYZT",
        local_ortho_null_vecs.conj(), flat)
    return out.to(dtype=dtype, device=device)


def prolong_batch(local_ortho_null_vecs: torch.Tensor,
                  coarse_vec: torch.Tensor) -> torch.Tensor:
    """Batched Galerkin prolongation ``P`` on ``[B, E, Xc, Yc, Zc, Tc]``."""
    shape = local_ortho_null_vecs.shape
    batch = int(coarse_vec.shape[0])
    E = int(shape[0])
    expected = (batch, E, int(shape[2]), int(shape[4]),
                int(shape[6]), int(shape[8]))
    if tuple(int(v) for v in coarse_vec.shape) != expected:
        raise ValueError(
            f"prolong_batch coarse shape {tuple(coarse_vec.shape)} != "
            f"{expected}")
    dtype = coarse_vec.dtype
    device = coarse_vec.device
    _dtype = local_ortho_null_vecs.dtype
    _device = local_ortho_null_vecs.device
    work = coarse_vec
    if dtype != _dtype or device != _device:
        work = work.to(dtype=_dtype, device=_device)
    if device.type == "npu" or force_use_npu:
        return torch.stack(
            [prolong_npu(local_ortho_null_vecs, item)
             for item in work], dim=0).to(dtype=dtype, device=device)
    out = _torch.einsum(
        "EeXxYyZzTt,bEXYZT->beXxYyZzTt", local_ortho_null_vecs, work)
    return out.reshape(
        batch, int(shape[1]), int(shape[2] * shape[3]),
        int(shape[4] * shape[5]), int(shape[6] * shape[7]),
        int(shape[8] * shape[9])).to(dtype=dtype, device=device)


# NPU:The self tensor cannot be larger than 8 dimensions.


def local_orthogonalize_npu(null_vecs: torch.Tensor,
                            coarse_lat_size: List[int] = [2, 2, 2, 2],
                            normalize: bool = True,
                            verbose: bool = False) -> torch.Tensor:
    assert null_vecs.ndim == 6, "Expected shape [E,e,X*x,Y*y,Z*z,T*t]"
    E, e, Xx, Yy, Zz, Tt = null_vecs.shape
    X, Y, Z, T = coarse_lat_size  # [xyzt]
    # sanity checks
    assert Xx % X == 0 and Yy % Y == 0 and Zz % Z == 0 and Tt % T == 0, \
        "Each lattice extent must be divisible by its coarse_lat_size factor."
    x, y, z, t = Xx // X, Yy // Y, Zz // Z, Tt // T
    local_dim = e * x * y * z * t
    if E > local_dim:
        raise ValueError(f"E={E} exceeds local_dim={local_dim}. "
                         f"Cannot produce {E} orthonormal columns in a {local_dim}-dim space.")
    """
    # Reshape to expose coarse/fine structure: [E,e,X,x,Y,y,Z,z,T,t]
    v = null_vecs.reshape(E,e,X,x,Y,y,Z,z,T,t).clone()
    # Move coarse coords to the front (as batch): [X,Y,Z,T,E,e,x,y,z,t]
    v = v.permute(2,4,6,8,0,1,3,5,7,9).contiguous()
    # Collapse to blocks: [n_blocks,E,local_dim]
    """
    v = null_vecs.reshape(-1, Y, y, Z, z, T, t).clone()
    v = v.permute(0, 1, 3, 5, 2, 4, 6).contiguous()  # [Ee,Xx,Y,Z,T,y,z,t]
    v = v.reshape(E, e, X, x, Y*Z*T, y*z*t).clone()
    v = v.permute(2, 4, 0, 1, 3, 5).contiguous()  # [T,YZT,E,e,x,yzt]
    n_blocks = X*Y*Z*T
    v = v.view(n_blocks, E, local_dim)
    # Build A = [n_blocks,local_dim,E] (columns = E vectors at a coarse site)
    A = v.transpose(-2, -1)  # [n_blocks,local_dim,E]
    # Batched QR on each block; Q has orthonormal columns in R^{local_dim}.
    # QR already produces orthonormal Q; the extra normalization is a safety
    # guard against QR precision loss for near-degenerate null vectors.
    Q, _ = _torch.linalg_qr(A, mode='reduced')
    if normalize:
        # For well-conditioned blocks this is effectively a no-op (||col|| ≈ 1).
        Q = Q / _torch.norm(Q, dim=-2, keepdim=True)
    """
    # Restore lattice structure: [X,Y,Z,T,e,x,y,z,t,E]
    Q = Q.view(X,Y,Z,T,e,x,y,z,t,E)
    # Permute back to [E,e,X,x,Y,y,Z,z,T,t]
    Q = Q.permute(9,4,0,5,1,6,2,7,3,8).contiguous()
    """
    Q = Q.reshape(X, Y*Z*T, e, x, y*z*t, E)
    # [E,e,X,Y*Z*T,x,y*z*t]
    Q = Q.permute(5, 2, 0, 1, 3, 4).contiguous()
    Q = Q.reshape(-1, Y, Z, T, x, y, z, t)
    # [EeX,x,Y,y,Z,z,T,t]
    Q = Q.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    Q = Q.reshape(E, e, X, x, Y, y, Z, z, T, t)
    if verbose:
        print(f"[local_orthogonalize] in={tuple(null_vecs.shape)},coarse_lat_size(X,Y,Z,T)={coarse_lat_size},"
              f"(x,y,z,t)=({x},{y},{z},{t}),local_dim={local_dim},n_blocks={n_blocks}")
    return Q


def restrict_npu(local_ortho_null_vecs: torch.Tensor, fine_vec: torch.Tensor) -> torch.Tensor:
    """NPU-compatible restriction (P^T * v_fine → v_coarse).

    The standard path uses a 10-dim einsum; NPU limits tensors to ≤8 dims.
    This implementation achieves the same result through a series of
    reshape/permute operations that stay within 8 dimensions.

    Cross-validated 2026-07-28: verified against restrict() on CPU,
    max difference = 1.4e-07 (float32 roundoff)."""
    dtype = fine_vec.dtype
    device = fine_vec.device
    _dtype = local_ortho_null_vecs.dtype
    _device = local_ortho_null_vecs.device
    if dtype != _dtype or device != _device:
        fine_vec = fine_vec.to(dtype=_dtype, device=_device)
    shape = local_ortho_null_vecs.shape
    _fine_vec = fine_vec.reshape(shape=shape[1:])
    """
    return _torch.einsum(
        "EeXxYyZzTt,eXxYyZzTt->EXYZT",local_ortho_null_vecs.conj(),_fine_vec).to(dtype=dtype,device=device)
    """
    E, e, X, x, Y, y, Z, z, T, t = local_ortho_null_vecs.shape
    # [eXx,Y,y,Z,z,T,t]
    _fine_vec = _fine_vec.reshape(-1, Y, y, Z, z, T, t)
    _fine_vec = _fine_vec.permute(
        0, 1, 3, 5, 2, 4, 6)  # [eXx,Y,Z,T,y,z,t]
    _fine_vec = _fine_vec.reshape(e, X, x, Y*Z*T, y*z*t)
    _fine_vec = _fine_vec.permute(0, 1, 3, 2, 4)  # [e,X,Y*Z*T,x,y*z*t]
    _fine_vec = _fine_vec.reshape(e, -1, x, y, z, t)
    _local_ortho_null_vecs = local_ortho_null_vecs.reshape(
        E, -1, Y, y, Z, z, T, t)  # [E,eXx,Y,y,Z,z,T,t]
    _local_ortho_null_vecs = _local_ortho_null_vecs.permute(
        0, 1, 2, 4, 6, 3, 5, 7)  # [E,eXx,Y,Z,T,y,z,t]
    _local_ortho_null_vecs = _local_ortho_null_vecs.reshape(
        E, e, X, x, Y*Z*T, y*z*t)  # [E,e,X,x,Y*Z*T,y*z*t]
    _local_ortho_null_vecs = _local_ortho_null_vecs.permute(
        0, 1, 2, 4, 3, 5)  # [E,e,X,Y*Z*T,x,y*z*t]
    _local_ortho_null_vecs = _local_ortho_null_vecs.reshape(
        E, e, -1, x, y, z, t)
    return _torch.einsum(
        "EeOxyzt,eOxyzt->EO", _local_ortho_null_vecs.conj(), _fine_vec).reshape(E, X, Y, Z, T).to(dtype=dtype, device=device)


def prolong_npu(local_ortho_null_vecs: torch.Tensor, coarse_vec: torch.Tensor) -> torch.Tensor:
    dtype = coarse_vec.dtype
    device = coarse_vec.device
    _dtype = local_ortho_null_vecs.dtype
    _device = local_ortho_null_vecs.device
    if dtype != _dtype or device != _device:
        coarse_vec = coarse_vec.to(dtype=_dtype, device=_device)
    shape = local_ortho_null_vecs.shape
    _coarse_vec = coarse_vec.reshape(shape=shape[0:1]+shape[-8:][::2])
    """
    return _torch.einsum(
        "EeXxYyZzTt,EXYZT->eXxYyZzTt",local_ortho_null_vecs,_coarse_vec).reshape([shape[1],shape[-8]*shape[-7],shape[-6]*shape[-5],shape[-4]*shape[-3],shape[-2]*shape[-1]]).to(dtype=dtype,device=device)
    """
    E, e, X, x, Y, y, Z, z, T, t = local_ortho_null_vecs.shape
    # [eXx,Y,y,Z,z,T,t]
    _coarse_vec = _coarse_vec.reshape(E, -1)  # [E,XYZT]
    _local_ortho_null_vecs = local_ortho_null_vecs.reshape(
        E, -1, Y, y, Z, z, T, t)  # [E,eXx,Y,y,Z,z,T,t]
    _local_ortho_null_vecs = _local_ortho_null_vecs.permute(
        0, 1, 2, 4, 6, 3, 5, 7)  # [E,eXx,Y,Z,T,y,z,t]
    _local_ortho_null_vecs = _local_ortho_null_vecs.reshape(
        E, e, X, x, Y*Z*T, y*z*t)  # [E,e,X,x,Y*Z*T,y*z*t]
    _local_ortho_null_vecs = _local_ortho_null_vecs.permute(
        0, 1, 2, 4, 3, 5)  # [E,e,X,Y*Z*T,x,y*z*t]
    _local_ortho_null_vecs = _local_ortho_null_vecs.reshape(
        E, e, -1, x, y, z, t)
    dest = _torch.einsum(
        "EeOxyzt,EO->eOxyzt", _local_ortho_null_vecs, _coarse_vec).to(dtype=dtype, device=device)
    dest = dest.reshape(e, X, Y*Z*T, t, y*z*t)
    dest = dest.permute(0, 1, 3, 2, 4)  # [e,X,x,Y*Z*T,y*z*t]
    dest = dest.reshape(-1, Y, Z, T, y, z, t)
    dest = dest.permute(0, 1, 4, 2, 5, 3, 6)  # [eXx,Y,y,Z,z,T,t]
    return dest.reshape(e, X*x, Y * y, Z * z, T * t)


# ===================== Schur 33-tensor stencil build (Galerkin coarse operator) =====================
# Merged and migrated from pyqcu/testing/qcu/multigrid/legacy/mg_stencil_build.py and test12/main.py::build_stencil_mt
# (the legacy suite was removed on 2026-10-15; the code can be recovered from git history).

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]  # (d1,d2) with d1<d2
SIGN = [1, -1]


def _bistabcg_batch(b_batch, matvec_batch, tol=1e-2, max_iter=2000,
                    if_rtol=False):
    """Batched BiCGStab: solve all right-hand sides in the batch dimension (B) simultaneously.

    b_batch: [B, e, X, Y, Z, T/2]; matvec_batch: batched matvec (same shape → same shape).
    Scalars (rho/alpha/omega/beta) are per-batch ([B] vectors); iterate until all
    batches converge or max_iter is reached.  Batches that break down
    (rho/rtv/tts≈0) are protected with eps against division by zero; batches
    that remain unconverged are handled by the caller falling back to random
    vectors (same semantics as give_null_vecs_mt).
    With if_rtol=True, tol is a relative tolerance (based on each batch's
    initial ‖b‖).
    2026-08-15: batched null-vector generation -- 16x16x16x32 lv2, all 48
    right-hand sides (196608 unknowns) iterate together (C++ field-by-field
    40min+ → Torch batched minutes).
    """
    B = b_batch.shape[0]
    x = torch.zeros_like(b_batch)
    r = b_batch.clone()
    r_norm = torch.linalg.norm(r.reshape(B, -1), dim=1)
    b_norm = r_norm.clone()
    if if_rtol:
        conv_tol = tol * torch.clamp(b_norm, min=1e-30)
        conv_tol = torch.where(b_norm < 1e-30, torch.zeros_like(conv_tol),
                               conv_tol)
    else:
        conv_tol = torch.full_like(r_norm, tol)
    if bool((r_norm < conv_tol).all()):
        return x
    r_tilde = r.clone()
    p = torch.zeros_like(b_batch)
    v = torch.zeros_like(b_batch)
    s = torch.zeros_like(b_batch)
    t = torch.zeros_like(b_batch)
    rho_prev = torch.ones([B], dtype=b_batch.dtype, device=b_batch.device)
    alpha = torch.ones([B], dtype=b_batch.dtype, device=b_batch.device)
    omega = torch.ones([B], dtype=b_batch.dtype, device=b_batch.device)
    eps = 1e-30

    def _safe_div(a, b):
        """Complex-safe division: replace |b|<eps with 1 (that batch may not converge; the caller falls back to random)."""
        b_abs = torch.abs(b)
        b_safe = torch.where(b_abs < eps, torch.ones_like(b), b)
        return a / b_safe

    # Scalar [B] broadcast shape: all trailing dimensions are 1 (same rank as b_batch)
    bc = [B] + [1] * (b_batch.ndim - 1)
    for i in range(max_iter):
        rho = _vdot_batch(r_tilde, r)
        beta = _safe_div(rho, rho_prev) * _safe_div(alpha, omega)
        rho_prev = rho
        p = r + beta.view(bc) * (p - omega.view(bc) * v)
        v = matvec_batch(p)
        rtv = _vdot_batch(r_tilde, v)
        alpha = _safe_div(rho, rtv)
        s = r - alpha.view(bc) * v
        t = matvec_batch(s)
        tts = _vdot_batch(t, t)
        omega = _safe_div(_vdot_batch(t, s), tts)
        x = x + alpha.view(bc) * p + omega.view(bc) * s
        r = s - omega.view(bc) * t
        r_norm = torch.linalg.norm(r.reshape(B, -1), dim=1)
        if bool((r_norm < conv_tol).all()):
            break
    return x


def _vdot_batch(a, b):
    """Batched inner product: a/b [B, ...] (arbitrary trailing dims) → [B] (per-batch independent, contracting trailing dims)."""
    B = a.shape[0]
    a_flat = a.reshape(B, -1)
    b_flat = b.reshape(B, -1)
    return torch.einsum("Bk,Bk->B", a_flat.conj(), b_flat)


def _normalise_nullvec_device(device):
    """Resolve an index-free CUDA device before PyTorch memory/runtime APIs."""
    value = torch.device(device) if not isinstance(device, torch.device) else device
    if value.type == "cuda" and value.index is None:
        value = torch.device("cuda", torch.cuda.current_device())
    return value


def _nullvec_batch_chunk_from_free(dof, field_numel, itemsize, free_bytes,
                                   requested=6):
    """Choose a batch size without turning a performance win into an OOM.

    The production 24^3x64 c64 calibration used about 0.69 GiB of transient
    device memory per batch item (14 complex field copies); batch=12 exhausted
    the 32 GiB V100 and ran 4--5x slower than batch=6.  Keep 1 GiB available
    after the estimated transient work and never exceed the caller's request.
    """
    requested = min(max(1, int(dof)), max(1, int(requested)))
    if free_bytes is None:
        return requested
    bytes_per_vector = max(1, int(field_numel) * int(itemsize) * 14)
    reserve = max(1 << 30, int(free_bytes) // 10)
    available = max(0, int(free_bytes) - reserve)
    return min(requested, max(1, available // bytes_per_vector))


def give_null_vecs_mt(matvec_ops, dof, e, lat_fine_odd, dtype, device,
                      nv_iters=1, nthreads=None, seed=42, verbose=True,
                      nv_tol=1e-2, batch_matvec=None, batch_chunk=6):
    """Multithreaded null-vector generation (inverse iteration; vectors are mutually independent with disjoint write sets).

    matvec_ops: one matvec operator per thread (e.g. a list of CudaSchurOp
                instances; each instance owns an independent
                LatticeSet/cublas handle, so concurrent calls are safe).
    Semantics match give_null_vecs: v = randn; v -= A^{-1} A v (solved with
    bistabcg); normalize.  Returns a [dof, e]+lat_fine_odd tensor (on device).
    Thread safety: each thread has an independent CUDA RNG generator (avoids
    global RNG races producing correlated random sequences that make BiCGStab
    ill-conditioned); on breakdown/nan it resamples and retries, with a final
    fallback to a random vector.
    nv_tol: null-vector BiCGStab solve tolerance (since dev84 a **relative**
    tolerance, if_rtol=True).
    Null vectors only need an approximate near-null space (the inverse-iteration
    convergence requirement is far below the final solve atol); measured
    2026-08-15, 5e-5 on large coarse-level systems (16x16x16x32 lv2, 196608
    unknowns) caused iteration blow-up (>34min without finishing), while
    relaxing to 1e-2 speeds up significantly and the coarse operator quality is
    sufficient (MG convergence is guaranteed by fine-level smoothing).
    dev84 lesson: nv_tol was previously an absolute tolerance -- on large
    lattices with ‖Av‖~O(10²-10³) it approximates an exact inverse,
    v-A⁻¹(Av)≈ roundoff noise, and after normalization one gets a random vector
    (‖Sv‖/‖v‖≈spectral RMS, ρ_V≈0.976, an invalid coarse space); with a
    relative tolerance, inverse iteration genuinely enriches low modes by λ⁻¹.
    batch_matvec: optional batched matvec ([B,e,...] → same shape).  When
    given, all dof right-hand sides run in one batched BiCGStab
    (_bistabcg_batch) -- on large lattices such as 16x16x16x32 this speeds up
    null-vector generation from field-by-field C++ (40min+) to minutes.
    """
    from pyqcu.torch import solver

    from concurrent.futures import ThreadPoolExecutor
    device = _normalise_nullvec_device(device)
    effective_batch_chunk = None
    if batch_matvec is not None:
        nthreads = nthreads or 1
    else:
        nthreads = nthreads or len(matvec_ops)
    null = torch.zeros([dof, e] + list(lat_fine_odd), dtype=dtype, device=device)
    chunk = (dof + nthreads - 1) // nthreads

    def _gen(op, i, tid):
        # Per-vector independent CUDA generator (used sequentially within a thread, race-free)
        gen = torch.Generator(device=device).manual_seed(
            (seed + tid * 104729 + i * 10007) % (2**31 - 1))
        mv = op.matvec if hasattr(op, 'matvec') else op
        v = None
        for _try in range(5):
            v = torch.randn([e] + list(lat_fine_odd), dtype=dtype,
                            device=device, generator=gen)
            try:
                for _ in range(nv_iters):
                    # Same semantics as single-threaded give_null_vecs; see the
                    # nv_tol description for the tolerance.
                    # dev84: if_rtol=True -- nv_tol is a relative tolerance (fixes
                    # absolute tolerance degenerating to an exact inverse → noise
                    # vector on large lattices, see report §3.2).
                    v = v - solver.bistabcg(b=mv(v), matvec=mv, tol=nv_tol,
                                            if_rtol=True, verbose=False)
                nrm = torch.linalg.norm(v)
                if not torch.isfinite(v).all() or float(nrm) == 0.0:
                    continue
                v = v / nrm
                if torch.isfinite(v).all():
                    return v
            except RuntimeError:
                # BiCGStab breakdown on random rhs: resample and retry
                continue
        # Final fallback: normalized random vector (avoids zeros causing division by zero in norm)
        if v is None or not torch.isfinite(v).all() or float(torch.linalg.norm(v)) == 0.0:
            v = torch.randn([e] + list(lat_fine_odd), dtype=dtype,
                            device=device, generator=gen)
            v = v / torch.linalg.norm(v)
        return v

    if batch_matvec is not None:
        # Batched mode: all dof right-hand sides in one batched BiCGStab (nv_iters inverse-iteration steps).
        # Target six fields per batch for 24^3x64 c64 on V100, then shrink
        # against live free memory.  Full dof=12 exhausted 32 GiB and was
        # 4--5x slower; chunk=4 left measurable launch/tensor-core headroom.
        requested_chunk = max(1, int(batch_chunk or 6))
        free_bytes = None
        if device.type == 'cuda':
            try:
                free_bytes = int(torch.cuda.mem_get_info(device)[0])
            except (RuntimeError, TypeError):
                # Without a memory query, retain the historical conservative
                # four-field batch rather than risking an avoidable OOM.
                requested_chunk = min(requested_chunk, 4)
        field_numel = int(e) * int(math.prod(lat_fine_odd))
        chunk = _nullvec_batch_chunk_from_free(
            dof, field_numel, torch.empty([], dtype=dtype).element_size(),
            free_bytes, requested=requested_chunk)
        effective_batch_chunk = chunk
        v_all = torch.zeros([dof, e] + list(lat_fine_odd), dtype=dtype, device=device)
        for c0 in range(0, dof, chunk):
            c1 = min(dof, c0 + chunk)
            if verbose:
                print(
                    f"PYQCU::TOOLS::MULTIGRID:\n null_vecs batch {c0}:{c1} start",
                    flush=True)
            vb = torch.randn([c1 - c0, e] + list(lat_fine_odd), dtype=dtype,
                             device=device)
            for _ in range(nv_iters):
                # dev84: relative tolerance -- based on each batch's initial ‖r‖
                xb = _bistabcg_batch(batch_matvec(vb), batch_matvec,
                                     tol=nv_tol, if_rtol=True)
                vb = vb - xb
            nrm = torch.linalg.norm(vb.reshape(c1 - c0, -1), dim=1)
            nrm = torch.clamp(nrm, min=1e-30)
            bc = [c1 - c0] + [1] * (vb.ndim - 1)
            vb = vb / nrm.view(bc)
            v_all[c0:c1] = vb
            if verbose:
                print(
                    f"PYQCU::TOOLS::MULTIGRID:\n null_vecs batch {c0}:{c1} done",
                    flush=True)
        null = v_all
    else:
        def worker(tid):
            # Explicitly bind the device context (consistent with the
            # MultiGpuMultigrid convention): a worker thread's first CUDA
            # operation must set_device, otherwise torch's per-thread default
            # stream/CUDA state is inconsistent with the C++ backend call
            # environment, causing anomalous matvec results under multithreading.
            torch.cuda.set_device(device.index if (device.type == 'cuda' and device.index is not None) else 0)
            op = matvec_ops[tid % len(matvec_ops)]
            c0 = tid * chunk
            c1 = min(dof, c0 + chunk)
            for i in range(c0, c1):
                null[i] = _gen(op, i, tid)

        if nthreads <= 1:
            # Execute directly on a single thread (avoids nested thread pools triggering torch lazy-wrapper conflicts)
            worker(0)
        else:
            with ThreadPoolExecutor(max_workers=nthreads) as ex:
                list(ex.map(worker, range(nthreads)))
    if verbose:
        import time
        print(f"PYQCU::TOOLS::MULTIGRID:\n null_vecs build ({nthreads} threads"
              f"{' batch' if batch_matvec is not None else ''}): "
              f"{dof} vectors, nv_iters={nv_iters}"
              f"{'' if effective_batch_chunk is None else f', batch_chunk={effective_batch_chunk}'}")
    return null


def _probe_point_fast(matvec, lonv, E, ee, c_idx, sit, hop_nn, hop_diag, dims, Nc):
    """Fast single-point probe (mathematically equivalent to _probe_point, avoids 10-D full-lattice einsum).

    Unit-vector probe with src_c[ee, c]=1:
      * prolong: f is a zero fine field + a local fill of lonv[ee] in the c block (slice copy, zero einsum)
      * restrict: dc[p] depends only on local (S f)[p-block] values, so only c's ±1 neighborhood (≤33 points) is batch-contracted
    """
    mv = matvec.matvec if hasattr(matvec, 'matvec') else matvec
    Xc, Yc, Zc, Tc = dims
    str_Y, str_Z = Yc * Zc * Tc, Zc * Tc
    cx = c_idx // str_Y; rem = c_idx % str_Y
    cy = rem // str_Z; rem %= str_Z
    cz = rem // Tc; ct = rem % Tc
    ccoords = [cx, cy, cz, ct]
    E_l, e, X, x, Y, y, Z, z, T, t = lonv.shape
    # 1) Slice-based prolong: zero field + local block fill (prolong result of the unit vector)
    f = torch.zeros([e, X * x, Y * y, Z * z, T * t], dtype=lonv.dtype, device=lonv.device)
    f[:, cx*x:(cx+1)*x, cy*y:(cy+1)*y, cz*z:(cz+1)*z, ct*t:(ct+1)*t] = \
        lonv[ee, :, cx, :, cy, :, cz, :, ct, :].reshape(e, x, y, z, t)
    dc_full = mv(f)
    # 2) Collect relevant coarse points: c itself + 4 directions ±1 + 6 diagonals ±1 (deduplicated, order-preserving)
    pts = [(cx, cy, cz, ct)]
    for d in range(4):
        b = ccoords[:]; b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]; fwd[d] = (fwd[d] + 1) % dims[d]
        pts.append(tuple(b)); pts.append(tuple(fwd))
    for (d1, d2) in PAIRS:
        for s1 in SIGN:
            for s2 in SIGN:
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                pts.append(tuple(n))
    seen, uniq = set(), []
    for p in pts:
        if p not in seen:
            seen.add(p); uniq.append(p)
    # 3) Batched local restrict: dc[p] = Σ lonv[:,:,p-block]† · dc_full[p-block]
    lonv_p = torch.stack([lonv[:, :, p[0], :, p[1], :, p[2], :, p[3], :]
                          for p in uniq])  # [P,E,e,x,y,z,t]
    dc_p = torch.stack([
        dc_full[:, p[0]*x:(p[0]+1)*x, p[1]*y:(p[1]+1)*y,
                p[2]*z:(p[2]+1)*z, p[3]*t:(p[3]+1)*t]
        for p in uniq])  # [P,e,x,y,z,t]
    dc_vals = _torch.einsum("PEexyzt,Pexyzt->PE", lonv_p.conj(), dc_p)  # [P,E]
    dc_by_pt = {p: dc_vals[i] for i, p in enumerate(uniq)}
    # 4) Write back (coefficient convention matches the original version)
    sit[:, ee, cx, cy, cz, ct] = dc_by_pt[(cx, cy, cz, ct)]
    for d in range(4):
        b = ccoords[:]; b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]; fwd[d] = (fwd[d] + 1) % dims[d]
        if dims[d] == 1:
            # 1-site periodic dim: both ± hops return to c itself and
            # their full self-coupling is already in sit (dc[c] is the
            # full-operator probe).  Writing the half-split doubled it.
            continue
        if b[d] == fwd[d]:
            # 2-site periodic dim: ±1 neighbours coincide; kernel sums both
            # hops, each must carry HALF the coupling.
            hop_nn[0, d, :, ee, b[0], b[1], b[2], b[3]] = 0.5 * dc_by_pt[tuple(b)]
            hop_nn[1, d, :, ee, fwd[0], fwd[1], fwd[2], fwd[3]] = 0.5 * dc_by_pt[tuple(fwd)]
        else:
            hop_nn[0, d, :, ee, b[0], b[1], b[2], b[3]] = dc_by_pt[tuple(b)]
            hop_nn[1, d, :, ee, fwd[0], fwd[1], fwd[2], fwd[3]] = dc_by_pt[tuple(fwd)]
    for pi, (d1, d2) in enumerate(PAIRS):
        targets = {}
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                key = (n[0], n[1], n[2], n[3])
                targets.setdefault(key, []).append((s1i, s2i))
        for key, combos in targets.items():
            w = 1.0 / len(combos)
            for (s1i, s2i) in combos:
                hop_diag[s1i, s2i, pi, :, ee, key[0], key[1], key[2], key[3]] = \
                    w * dc_by_pt[key]


def _schur_matvec_batch(op, x_b):
    """Batched Schur odd-even operator: S = A_oo - k² D_oe A_ee⁻¹ D_eo (Torch einsum version).

    x_b: [B, e, X, Y, Z, T/2] (B = batch dim, e = spin×color 12) → same-shape output.
    Equivalent to C++ CudaSchurOp.matvec (measured relative error ~1e-7 on 8x8x8x16).
    2026-08-15: batched stencil probing -- the E probes at a fixed coarse site c_idx
    are merged into one batched Schur application; 48 fields take ~11ms per call
    vs field-by-field C++ 1.64ms×48 ≈ 79ms (7x).
    Single-rank (grid=1) path: no MPI halo; masks are handled by give_wilson_plus/minus.
    """
    # BACKEND-DIVERGENCE: "equivalent" holds only to roundoff (~1e-7): Torch uses
    # batched torch.roll + einsum to reproduce native CudaSchurOp's three-stage
    # hopping + M_e_inv order; native CUDA/KUPL use their own fused/compact Schur
    # kernels (different summation order and halo transfer paths), so bitwise
    # equality is definitely not guaranteed.  This function is only for Torch
    # batched stencil probing and must not be used as input to a native solve.
    B = x_b.shape[0]
    from pyqcu import lattice as _lattice
    dest_e = torch.zeros_like(x_b)
    for ward in range(4):
        # give_wilson_plus: shifts=-1 pairs with M_plus; give_wilson_minus: shifts=+1 pairs with M_minus
        wd = _lattice.wards[_lattice.ward_keys[ward]]
        for pm, M in ((-1, op.hopping.M_e_plus_list[ward]),
                      (1, op.hopping.M_e_minus_list[ward])):
            src = _mpi_roll.roll(x_b, shifts=pm, dims=wd)
            if ward == 3:
                # give_wilson_plus(parity=1)→even_mask; give_wilson_minus(parity=1)→odd_mask
                mask = (tools.give_eo_mask(oootzy_t_p=x_b[0], eo=0) if pm == -1
                        else tools.give_eo_mask(oootzy_t_p=x_b[0], eo=1))
                src[..., mask] = x_b[..., mask]
            dest_e += _torch.einsum("Eexyzt,Bexyzt->BExyzt", M, src)
    xe = dest_e
    xe_inv = _torch.einsum("EeXYZT,BeXYZT->BEXYZT", op.sitting.M_e_inv, xe)
    dest_o = torch.zeros_like(x_b)
    for ward in range(4):
        wd = _lattice.wards[_lattice.ward_keys[ward]]
        for pm, M in ((-1, op.hopping.M_o_plus_list[ward]),
                      (1, op.hopping.M_o_minus_list[ward])):
            src = _mpi_roll.roll(xe_inv, shifts=pm, dims=wd)
            if ward == 3:
                # give_wilson_plus(parity=0)→odd_mask; give_wilson_minus(parity=0)→even_mask
                mask = (tools.give_eo_mask(oootzy_t_p=x_b[0], eo=1) if pm == -1
                        else tools.give_eo_mask(oootzy_t_p=x_b[0], eo=0))
                src[..., mask] = xe_inv[..., mask]
            dest_o += _torch.einsum("Eexyzt,Bexyzt->BExyzt", M, src)
    out = _torch.einsum("EeXYZT,BeXYZT->BEXYZT", op.sitting.M_o, x_b)
    return out - dest_o


def _stencil_matvec_batch(stencil, x_b):
    """Batched 33-tensor coarse-level Schur matvec (batched version of apply_stencil).

    stencil: (sit, hop_nn, hop_diag); x_b: [B, E, Xc, Yc, Zc, Tc] → same shape.
    Torch equivalent of CudaCoarseSchurOp.matvec (the C++ wide version),
    used for batched coarse-level probing at lvl>=2.
    """
    sit, hop_nn, hop_diag = stencil
    B = x_b.shape[0]
    out = _torch.einsum("EeXYZT,BeXYZT->BEXYZT", sit, x_b)
    for d in range(4):
        fwd = _mpi_roll.roll(x_b, shifts=-1, dims=d + 2)
        bwd = _mpi_roll.roll(x_b, shifts=1, dims=d + 2)
        out += _torch.einsum("EeXYZT,BeXYZT->BEXYZT", hop_nn[0, d], fwd)
        out += _torch.einsum("EeXYZT,BeXYZT->BEXYZT", hop_nn[1, d], bwd)
    for pi, (d1, d2) in enumerate(PAIRS):
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                shift = [0, 0, 0, 0]; shift[d1] = -s1; shift[d2] = -s2
                v_shift = _mpi_roll.roll(
                    x_b, shifts=tuple(shift), dims=(2, 3, 4, 5))
                out += _torch.einsum("EeXYZT,BeXYZT->BEXYZT",
                                     hop_diag[s1i, s2i, pi], v_shift)
    return out


def _probe_point_batch(matvec_batch, lonv, E, c_idx, sit, hop_nn, hop_diag, dims, Nc):
    """Batched single-point probe: compute all E 33-tensor couplings for every ee at fixed c_idx at once.

    matvec_batch: batched matvec function (x_b [B, e, Xf, Yf, Zf, Tf] → same shape),
        using _schur_matvec_batch(op) on fine levels and
        _stencil_matvec_batch(stencil) on coarse levels.
    Mathematically equivalent to calling _probe_point for all ee (prolong linear +
    restrict block-local):
      * prolong: slice-fill all E unit vectors e_ee at once (f_b[ee] = c block of lonv[ee])
      * restrict: dc[p, ee] = Σ_{fine∈p-block} lonv[:, :, p-block]† · dc_full[ee, :, p-block],
        one batched einsum yields the couplings of all E probes at p (p only needs
        c's ±1 neighborhood, ≤33 points)
    Write set matches _probe_point (disjoint coordinate slices of sit/hop_nn/hop_diag),
    so it is parallelizable.
    """
    Xc, Yc, Zc, Tc = dims
    str_Y, str_Z = Yc * Zc * Tc, Zc * Tc
    cx = c_idx // str_Y; rem = c_idx % str_Y
    cy = rem // str_Z; rem %= str_Z
    cz = rem // Tc; ct = rem % Tc
    ccoords = [cx, cy, cz, ct]
    E_l, e, X, x, Y, y, Z, z, T, t = lonv.shape
    # 1) Batched prolong: f_b[ee] = zero-padded slice of lonv[ee] in the c block
    f_b = torch.zeros([E, e, X * x, Y * y, Z * z, T * t], dtype=lonv.dtype,
                      device=lonv.device)
    f_b[:, :, cx*x:(cx+1)*x, cy*y:(cy+1)*y, cz*z:(cz+1)*z, ct*t:(ct+1)*t] = \
        lonv[:, :, cx, :, cy, :, cz, :, ct, :].reshape(E, e, x, y, z, t)
    dc_full = matvec_batch(f_b)  # [E, e, Xf, Yf, Zf, Tf]
    # 2) Relevant coarse-point set (c itself + 4 directions ±1 + 6 diagonals ±1, deduplicated, order-preserving)
    pts = [(cx, cy, cz, ct)]
    for d in range(4):
        b = ccoords[:]; b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]; fwd[d] = (fwd[d] + 1) % dims[d]
        pts.append(tuple(b)); pts.append(tuple(fwd))
    for (d1, d2) in PAIRS:
        for s1 in SIGN:
            for s2 in SIGN:
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                pts.append(tuple(n))
    seen, uniq = set(), []
    for p in pts:
        if p not in seen:
            seen.add(p); uniq.append(p)
    # 3) Batched local restrict: dc[p, ee] ([E, E]: p-block output dof × E probes)
    lonv_p = torch.stack([lonv[:, :, p[0], :, p[1], :, p[2], :, p[3], :]
                          for p in uniq])  # [P,E,e,x,y,z,t]
    dc_p = torch.stack([
        dc_full[:, :, p[0]*x:(p[0]+1)*x, p[1]*y:(p[1]+1)*y,
                p[2]*z:(p[2]+1)*z, p[3]*t:(p[3]+1)*t]
        for p in uniq])  # [P,E,e,x,y,z,t]
    # dc[p] = [E (coarse dof), E (probes)]: lonv_p [P,a,e,x,y,z,t] conj · dc_p [P,b,e,x,y,z,t]
    dc_vals = _torch.einsum("Paexyzt,Pbexyzt->Pab",
                            lonv_p.conj(), dc_p)  # [P, E_dof, E_probe]
    dc_by_pt = {p: dc_vals[i] for i, p in enumerate(uniq)}
    # 4) Write back (same coefficient convention as _probe_point; the ee dim uses a colon for batching)
    sit[:, :, cx, cy, cz, ct] = dc_by_pt[(cx, cy, cz, ct)]
    for d in range(4):
        b = ccoords[:]; b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]; fwd[d] = (fwd[d] + 1) % dims[d]
        if dims[d] == 1:
            # 1-site periodic dim: both ± hops return to c itself and
            # their full self-coupling is already in sit (dc[c] is the
            # full-operator probe).  Writing the half-split doubled it.
            continue
        if b[d] == fwd[d]:
            hop_nn[0, d, :, :, b[0], b[1], b[2], b[3]] = 0.5 * dc_by_pt[tuple(b)]
            hop_nn[1, d, :, :, fwd[0], fwd[1], fwd[2], fwd[3]] = 0.5 * dc_by_pt[tuple(fwd)]
        else:
            hop_nn[0, d, :, :, b[0], b[1], b[2], b[3]] = dc_by_pt[tuple(b)]
            hop_nn[1, d, :, :, fwd[0], fwd[1], fwd[2], fwd[3]] = dc_by_pt[tuple(fwd)]
    for pi, (d1, d2) in enumerate(PAIRS):
        targets = {}
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                key = (n[0], n[1], n[2], n[3])
                targets.setdefault(key, []).append((s1i, s2i))
        for key, combos in targets.items():
            w = 1.0 / len(combos)
            for (s1i, s2i) in combos:
                hop_diag[s1i, s2i, pi, :, :, key[0], key[1], key[2], key[3]] = \
                    w * dc_by_pt[key]


def _probe_point(matvec, lonv, E, ee, c_idx, sit, hop_nn, hop_diag, dims, Nc,
                  src_c=None):
    """Single-point probe: the 33-tensor couplings at (c_idx, ee).  Write sets are disjoint, so it is parallelizable.

    src_c: optional preallocated probe tensor [E, Xc, Yc, Zc, Tc] (reused per probe to avoid allocation overhead).
    """
    mv = matvec.matvec if hasattr(matvec, 'matvec') else matvec
    Xc, Yc, Zc, Tc = dims
    str_Y, str_Z = Yc * Zc * Tc, Zc * Tc
    cx = c_idx // str_Y; rem = c_idx % str_Y
    cy = rem // str_Z; rem %= str_Z
    cz = rem // Tc; ct = rem % Tc
    ccoords = [cx, cy, cz, ct]
    if src_c is None:
        src_c = torch.zeros([E, Xc, Yc, Zc, Tc], dtype=sit.dtype, device=sit.device)
    else:
        src_c.zero_()
    src_c[ee, cx, cy, cz, ct] = 1.0
    f = prolong(local_ortho_null_vecs=lonv, coarse_vec=src_c)
    dc = restrict(local_ortho_null_vecs=lonv, fine_vec=mv(f))
    sit[:, ee, cx, cy, cz, ct] = dc[:, cx, cy, cz, ct]
    for d in range(4):
        b = ccoords[:]; b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]; fwd[d] = (fwd[d] + 1) % dims[d]
        if dims[d] == 1:
            # 1-site periodic dim: both ± hops return to c itself and
            # their full self-coupling is already in sit (dc[c] is the
            # full-operator probe).  Writing the half-split doubled it.
            continue
        if b[d] == fwd[d]:
            # 2-site periodic dim: ±1 neighbours coincide; kernel sums both
            # hops, each must carry HALF the coupling.
            hop_nn[0, d, :, ee, b[0], b[1], b[2], b[3]] = 0.5 * dc[:, b[0], b[1], b[2], b[3]]
            hop_nn[1, d, :, ee, fwd[0], fwd[1], fwd[2], fwd[3]] = 0.5 * dc[:, fwd[0], fwd[1], fwd[2], fwd[3]]
        else:
            hop_nn[0, d, :, ee, b[0], b[1], b[2], b[3]] = dc[:, b[0], b[1], b[2], b[3]]
            hop_nn[1, d, :, ee, fwd[0], fwd[1], fwd[2], fwd[3]] = dc[:, fwd[0], fwd[1], fwd[2], fwd[3]]
    for pi, (d1, d2) in enumerate(PAIRS):
        targets = {}
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                key = (n[0], n[1], n[2], n[3])
                targets.setdefault(key, []).append((s1i, s2i))
        for key, combos in targets.items():
            w = 1.0 / len(combos)
            for (s1i, s2i) in combos:
                hop_diag[s1i, s2i, pi, :, ee, key[0], key[1], key[2], key[3]] = w * dc[:, key[0], key[1], key[2], key[3]]


def _require_coarse_extents(lat_coarse_odd) -> None:
    """Reject a coarse geometry the 33-tensor half-split convention cannot hold.

    The Legacy probes write the two ± directions as separate slots whenever
    the coarse extent is 2; an extent-1 axis needs a different (fully on-site)
    treatment that the Strict builder implements.  Silently probing it
    produced an operator that disagreed with ``P^H D P``.
    """
    extents = [int(value) for value in lat_coarse_odd]
    if any(value < 2 for value in extents):
        raise ValueError(
            "Legacy 33-tensor stencil requires every coarse extent >= 2; "
            f"got {extents}. An extent-1 axis is handled by the Strict builder.")


def build_stencil(matvec, lonv, E, e, lat_fine_odd, lat_coarse_odd, dt, device, verbose=True):
    """Single-threaded 33-tensor coarse-grid Schur operator builder.

    Stencil:
      sit      [E,E,Xc,Yc,Zc,Tc]                       on-site
      hop_nn   [2,4,E,E,Xc,Yc,Zc,Tc]                   nearest (pm × dir)
      hop_diag [2,2,6,E,E,Xc,Yc,Zc,Tc]                 diagonal (s1 × s2 × pair)
          pair: 0=(x,y) 1=(x,z) 2=(x,t) 3=(y,z) 4=(y,t) 5=(z,t); sign 0=+1 1=-1

    Kernel convention (multigrid_coarse_dslash_wide):
      out[j,c] += sit[j,e,c]·in[e,c]
               + hop_nn[pm,d,j,e,c]·in[e, c + pm?(+1):(-1) e_d]
               + hop_diag[s1,s2,pair,j,e,c]·in[e, c + s1 e_d1 + s2 e_d2]
    """
    # BACKEND-DIVERGENCE (stencil builder): the sit/hop_nn/hop_diag blocked
    # layout and +/- direction slot convention here exactly match the
    # 33-tensor of CUDA `multigrid.cu` / KUPL `lattice_multigrid.cpp` (Torch
    # `apply_stencil` and the C++ wide kernel cross-check against the same
    # arrays).  However, Torch probes point by point and E-column by E-column in
    # Python (or via batched local-window probes); CUDA uses a batched window
    # kernel + 66-int local/parity params, and KUPL uses overlap patches + host
    # OpenMP.  The math is the same P^H D P, but floating-point summation/probe
    # order differs; moreover `_require_coarse_extents` requires every coarse
    # extent >=2 (on an extent=1 axis the +/- hops degenerate to self-coupling,
    # where the Legacy half-split convention does not hold; only Strict handles
    # it).  Do not treat this builder's speed or intermediate differences as
    # native builder behavior.
    _require_coarse_extents(lat_coarse_odd)
    import time
    Xc, Yc, Zc, Tc = lat_coarse_odd
    Nc = Xc * Yc * Zc * Tc
    dims = [Xc, Yc, Zc, Tc]
    sit = torch.zeros([E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    hop_nn = torch.zeros([2, 4, E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    hop_diag = torch.zeros([2, 2, 6, E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    t0 = time.perf_counter()
    src_c = torch.zeros([E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    for c_idx in range(Nc):
        for ee in range(E):
            _probe_point(matvec, lonv, E, ee, c_idx, sit, hop_nn, hop_diag, dims, Nc,
                         src_c=src_c)
        if verbose and (c_idx + 1) % 64 == 0:
            print(f"    probing {c_idx+1}/{Nc} ({time.perf_counter()-t0:.1f}s)")
    if verbose:
        print(f"PYQCU::TOOLS::MULTIGRID:\n stencil build (1 thread): "
              f"{time.perf_counter()-t0:.1f}s for {E*Nc} probes")
    return hop_nn, hop_diag, sit


def build_stencil_mt(matvec_ops, lonv, E, e, lat_fine_odd, lat_coarse_odd,
                     dt, device, nthreads=4, verbose=True, fast=True,
                     batch=False):
    """Multithreaded 33-tensor stencil build.  matvec_ops: one matvec operator per thread (e.g. a list of CudaSchurOp).

    Threads probe points with disjoint write sets (probe_point writes different
    coordinate slices of sit/hop_nn/hop_diag), so this is thread-safe and fits
    multi-GPU scenarios (one thread per GPU) with per-thread independent GPU
    operators building in parallel.

    fast=True (default): _probe_point_fast (slice-based unit-vector probing,
    zero-einsum prolong and neighborhood-block-localized restrict).

    batch=True: _probe_point_batch (all E probes at fixed c_idx in one batched
    torch matvec) -- measured 2026-08-15, 8x8x8x16 lv1 went from 135s → ~15s (10x).
    In batch mode pass a batched matvec function as matvec_ops (e.g.
    _schur_matvec_batch(op) or _stencil_matvec_batch(stencil)); nthreads only
    shards probe points (on a single GPU nthreads=1 is optimal: multithreaded
    global device synchronization contention is actually slower).
    """
    _require_coarse_extents(lat_coarse_odd)
    from concurrent.futures import ThreadPoolExecutor
    import time
    Xc, Yc, Zc, Tc = lat_coarse_odd
    Nc = Xc * Yc * Zc * Tc
    dims = [Xc, Yc, Zc, Tc]
    sit = torch.zeros([E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    hop_nn = torch.zeros([2, 4, E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    hop_diag = torch.zeros([2, 2, 6, E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    t0 = time.perf_counter()
    chunk = (Nc + nthreads - 1) // nthreads

    def worker(tid):
        c0 = tid * chunk
        c1 = min(Nc, c0 + chunk)
        if batch:
            mv = matvec_ops[0] if isinstance(matvec_ops, (list, tuple)) else matvec_ops
            for c_idx in range(c0, c1):
                _probe_point_batch(mv, lonv, E, c_idx, sit, hop_nn,
                                   hop_diag, dims, Nc)
            return
        op = matvec_ops[tid % len(matvec_ops)]
        src_c = torch.zeros([E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
        if fast:
            for c_idx in range(c0, c1):
                for ee in range(E):
                    _probe_point_fast(op, lonv, E, ee, c_idx, sit, hop_nn,
                                      hop_diag, dims, Nc)
        else:
            for c_idx in range(c0, c1):
                for ee in range(E):
                    _probe_point(op, lonv, E, ee, c_idx, sit, hop_nn,
                                 hop_diag, dims, Nc, src_c=src_c)

    if nthreads <= 1:
        worker(0)
    else:
        with ThreadPoolExecutor(max_workers=nthreads) as ex:
            list(ex.map(worker, range(nthreads)))
    dt_build = time.perf_counter() - t0
    if verbose:
        print(f"PYQCU::TOOLS::MULTIGRID:\n stencil build ({nthreads} threads"
              f"{' batch' if batch else ''}): "
              f"{dt_build:.1f}s for {E*Nc} probes ({E*Nc/max(dt_build,1e-9):.0f} probes/s)")
    return hop_nn, hop_diag, sit


def apply_stencil(hop_nn, hop_diag, sit, v_c):
    """Apply the 33-tensor coarse-grid operator A_c = P^T S P.

    Accepts either an unbatched ``[e, X, Y, Z, T]`` field or a batched
    ``[B, e, X, Y, Z, T]`` block; the batched form performs one contraction
    per stencil term and one distributed face exchange over the whole block.
    """
    batched = v_c.ndim == 6
    space_offset = 2 if batched else 1
    batch_dims = v_c.shape[:1] if batched else ()
    if batched:
        out = _torch.einsum("EeXYZT,beXYZT->bEXYZT", sit, v_c).clone()
    else:
        out = _torch.einsum("EeXYZT,eXYZT->EXYZT", sit, v_c).clone()
    dims = tuple(space_offset + axis for axis in range(4))
    for d in range(4):
        fwd = _mpi_roll.roll(v_c, shifts=-1, dims=space_offset + d)
        bwd = _mpi_roll.roll(v_c, shifts=1, dims=space_offset + d)
        if batched:
            out += _torch.einsum("EeXYZT,beXYZT->bEXYZT", hop_nn[0, d], fwd)
            out += _torch.einsum("EeXYZT,beXYZT->bEXYZT", hop_nn[1, d], bwd)
        else:
            out += _torch.einsum("EeXYZT,eXYZT->EXYZT", hop_nn[0, d], fwd)
            out += _torch.einsum("EeXYZT,eXYZT->EXYZT", hop_nn[1, d], bwd)
    for pi, (d1, d2) in enumerate(PAIRS):
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                shift = [0, 0, 0, 0]; shift[d1] = -s1; shift[d2] = -s2
                v_shift = _mpi_roll.roll(
                    v_c, shifts=tuple(shift), dims=dims)
                if batched:
                    out += _torch.einsum(
                        "EeXYZT,beXYZT->bEXYZT", hop_diag[s1i, s2i, pi],
                        v_shift)
                else:
                    out += _torch.einsum(
                        "EeXYZT,eXYZT->EXYZT", hop_diag[s1i, s2i, pi],
                        v_shift)
    return out


# ======================================================================
# Localized batched Schur and stencil construction (2026-08-18, test15 24x24x24x72 large lattice)
# ----------------------------------------------------------------------
# Background: for 24x24x24x72 lv1 (31104 coarse sites) stencil probing, full-lattice
# Torch batching (_schur_matvec_batch, 2.58s/site) would take ~22 hours and
# field-by-field C++ (CudaSchurOp 14.33ms × 746496) ~178 minutes, both infeasible.
# This file implements localization: each coarse site c only needs the action of
# Schur within the c window (W=10, covering the c±1 blocks + radius-2 padding),
# cross-checked pointwise against full-lattice Schur in the central c±1 blocks
# with diff=0 (local_test4/local_probe2).
# Measured for 24x24x24x72 lv1: ~54ms per site → 31104 sites in ~28 min (setup is
# one-time and cached for reuse).
# ======================================================================


class BatchedLocalSchur:
    """Localized batched Schur odd-even operator S = A_oo - k² D_oe A_ee⁻¹ D_eo.

    op: dslash.operator (parity-aware; keeps hopping.M_e/o_plus/minus_list and
        sitting.M_e_inv/M_o components; everything else can be slimmed/released).
    idx: [K,4,W] window global coordinates for each coarse site c (x0..x0+W mod lattice).
    x_local: [K, B, e, W,W,W,W] (K=window batch, B=number of probes=24, e=12 dof).
    Output [K, B, e, W,W,W,W], consistent with full-lattice Schur in the central c±1 blocks.

    2026-08-18: window start x0 = 2c - (W//2 - 1), centering the c block [2c,2c+2);
    output needs only the central [W//2-3, W//2+3) (c±1 blocks).  einsum dof-label
    convention: M ([E,e,..]) has output dof (E) as its first dimension and input
    dof (e) as its second; the dof dimension of x is an input and must be labeled
    e (not E), otherwise einsum semantics are wrong (wrong numerics).
    """

    def __init__(self, op, Xf, Yf, Zf, Tf, W=10):
        self.op = op
        self.W = W
        self.dims = (Xf, Yf, Zf, Tf)
        self.Mep = [op.hopping.M_e_plus_list[d] for d in range(4)]
        self.Mem = [op.hopping.M_e_minus_list[d] for d in range(4)]
        self.Mop = [op.hopping.M_o_plus_list[d] for d in range(4)]
        self.Mom = [op.hopping.M_o_minus_list[d] for d in range(4)]
        self.Me_inv = op.sitting.M_e_inv
        self.Mo = op.sitting.M_o
        self.ar = torch.arange(W, device=op.hopping.M_e_plus_list[0].device)
        self.sp = (self.ar + 1) % W
        self.sm = (self.ar - 1) % W

    def _flat_window_index(self, idx):
        """Flatten periodic ``[K,4,W]`` window coordinates to linear indices."""
        K = idx.shape[0]
        W = self.W
        _, Yf, Zf, Tf = self.dims
        return (
            ((idx[:, 0].view(K, W, 1, 1, 1) * Yf
              + idx[:, 1].view(K, 1, W, 1, 1)) * Zf
             + idx[:, 2].view(K, 1, 1, W, 1)) * Tf
            + idx[:, 3].view(K, 1, 1, 1, W)
        ).reshape(K, -1)

    def _slicem(self, M, idx, starts=None, flat_idx=None):
        """Slice M[:, :, window] for K windows → [K,E,e,W,W,W,W].

        ``flat_idx`` may be built once by the caller before an operator
        application, avoiding recomputation of window indices for every matrix.
        Uses expanded base + gather to process all K windows at once, also
        eliminating per-window CPU assignment and synchronization.  ``starts``
        is kept for compatibility with existing probe calls; the actual window
        positions are always determined by the periodic coordinates ``idx``.
        """
        K = idx.shape[0]
        W = self.W
        if flat_idx is None:
            flat_idx = self._flat_window_index(idx)
        source = M.reshape(M.shape[0], M.shape[1], -1).unsqueeze(0)
        gather_index = flat_idx[:, None, None, :].expand(
            K, M.shape[0], M.shape[1], flat_idx.shape[1])
        values = torch.gather(source.expand(K, -1, -1, -1), 3, gather_index)
        return values.reshape(K, M.shape[0], M.shape[1], W, W, W, W)

    def _masks(self, idx, K, E):
        """t-direction (wd=3) masks: even sites (x+y+z)%2==0, odd sites otherwise (global coordinates)."""
        W = self.W
        xgk = idx[:, 0].view(K, W, 1, 1, 1)
        ygk = idx[:, 1].view(K, 1, W, 1, 1)
        zgk = idx[:, 2].view(K, 1, 1, W, 1)
        me = ((xgk + ygk + zgk) % 2 == 0).expand(K, W, W, W, W)
        mo = ~me
        mek = me.view(K, 1, 1, W, W, W, W).expand(K, E, 12, W, W, W, W)
        mok = mo.view(K, 1, 1, W, W, W, W).expand(K, E, 12, W, W, W, W)
        return mek, mok

    def __call__(self, x_local, idx, starts=None):
        K = x_local.shape[0]
        W = self.W
        E = x_local.shape[1]
        flat_idx = self._flat_window_index(idx)
        mek, mok = self._masks(idx, K, E)

        # Keep only one direction's matrix/source/contract temporary alive at
        # a time.  The previous implementation materialized 18 window
        # matrices before applying the operator.  For W=10, K=4 this costs
        # 18*K*12*12*W**4 complex elements (about 0.83 GB at c64 and twice
        # that at c128 for W=10, K=4), in addition to the Schur work buffers.
        # Streaming preserves the contraction order while substantially
        # lowering the peak memory needed by setup.
        def accumulate_hopping(source, plus_list, minus_list, dest,
                               plus_mask, minus_mask):
            for d in range(4):
                src = _mpi_roll.roll(source, shifts=-1, dims=d + 3)
                if d == 3:
                    src = torch.where(plus_mask, source, src)
                mat = self._slicem(plus_list[d], idx, starts, flat_idx)
                dest.add_(torch.einsum(
                    "kEexyzt,kBexyzt->kBExyzt", mat, src
                ))
                del mat, src

                src = _mpi_roll.roll(source, shifts=1, dims=d + 3)
                if d == 3:
                    src = torch.where(minus_mask, source, src)
                mat = self._slicem(minus_list[d], idx, starts, flat_idx)
                dest.add_(torch.einsum(
                    "kEexyzt,kBexyzt->kBExyzt", mat, src
                ))
                del mat, src

        # even: D_oe (even output), paired with M_e_plus/minus, t-direction mask
        dest_e = torch.zeros([K, E, 12, W, W, W, W], dtype=x_local.dtype, device=x_local.device)
        accumulate_hopping(x_local, self.Mep, self.Mem, dest_e, mek, mok)
        # xe_inv = A_ee⁻¹ · dest_e: dest_e's dof is an even input → label e
        Me_inv = self._slicem(self.Me_inv, idx, starts, flat_idx)
        xe_inv = torch.einsum("kEeXYZT,kBeXYZT->kBEXYZT", Me_inv, dest_e)
        del Me_inv, dest_e

        # odd: D_eo (odd output), paired with M_o_plus/minus, t-direction mask (odd/eo swapped)
        dest_o = torch.zeros([K, E, 12, W, W, W, W], dtype=x_local.dtype, device=x_local.device)
        accumulate_hopping(xe_inv, self.Mop, self.Mom, dest_o, mok, mek)
        # out = A_oo · x: x's dof is an odd input → label e
        Mo = self._slicem(self.Mo, idx, starts, flat_idx)
        out = torch.einsum("kEeXYZT,kBeXYZT->kBEXYZT", Mo, x_local)
        out.sub_(dest_o)
        return out


class BatchedLocalWilsonClover(BatchedLocalSchur):
    """Window-local full Wilson--Clover operator for Galerkin probes.

    This is the one-hop counterpart of ``BatchedLocalSchur``.  It is used by
    legacy MG builders whose level-0 operator is the full Dirac matrix rather
    than the odd-parity Schur complement.
    """

    def __init__(self, op, Xf, Yf, Zf, Tf, W=6):
        self.op = op
        self.W = int(W)
        self.dims = (int(Xf), int(Yf), int(Zf), int(Tf))
        self.Mep = [op.hopping.M_plus_list[d] for d in range(4)]
        self.Mem = [op.hopping.M_minus_list[d] for d in range(4)]
        self.Mo = op.sitting.M
        self.ar = torch.arange(self.W, device=self.Mep[0].device)
        self.sp = (self.ar + 1) % self.W
        self.sm = (self.ar - 1) % self.W

    def __call__(self, x_local, idx, starts=None):
        flat_idx = self._flat_window_index(idx)
        onsite = self._slicem(self.Mo, idx, starts, flat_idx)
        out = torch.einsum(
            "kEexyzt,kBexyzt->kBExyzt", onsite, x_local)
        del onsite
        for dimension in range(4):
            shifted = _mpi_roll.roll(
                x_local, shifts=-1, dims=dimension + 3)
            matrix = self._slicem(
                self.Mep[dimension], idx, starts, flat_idx)
            out.add_(torch.einsum(
                "kEexyzt,kBexyzt->kBExyzt", matrix, shifted))
            del matrix, shifted
            shifted = _mpi_roll.roll(
                x_local, shifts=1, dims=dimension + 3)
            matrix = self._slicem(
                self.Mem[dimension], idx, starts, flat_idx)
            out.add_(torch.einsum(
                "kEexyzt,kBexyzt->kBExyzt", matrix, shifted))
            del matrix, shifted
        return out


def _probe_point_batch_local(lsch, lonv, E, c_idx, sit, hop_nn, hop_diag, dims, Nc, W):
    """Localized batched single-point probe: use BatchedLocalSchur instead of full-lattice _schur_matvec_batch.

    Mathematically equivalent to _probe_point_batch (verified diff=0 in the
    central c±1 blocks): prolong fills the c block of lonv inside the window,
    apply the local Schur operator, and restrict to the 33 coarse sites in the
    c±1 neighborhood.
    """
    Xc, Yc, Zc, Tc = dims
    str_Y, str_Z = Yc * Zc * Tc, Zc * Tc
    cx = c_idx // str_Y
    rem = c_idx % str_Y
    cy = rem // str_Z
    rem %= str_Z
    cz = rem // Tc
    ct = rem % Tc
    ccoords = [cx, cy, cz, ct]
    E_l, e, X, x, Y, y, Z, z, T, t = lonv.shape
    off = W // 2 - 1
    Xf, Yf, Zf, Tf = lsch.dims
    x0 = 2 * cx - off
    y0 = 2 * cy - off
    z0 = 2 * cz - off
    t0 = 2 * ct - off
    _opdev = lsch.Mep[0].device
    # dev84: lonv may reside on CPU -- all probe working tensors are pinned to the operator device
    ix = (torch.arange(x0, x0 + W, device=_opdev)) % Xf
    iy = (torch.arange(y0, y0 + W, device=_opdev)) % Yf
    iz = (torch.arange(z0, z0 + W, device=_opdev)) % Zf
    it = (torch.arange(t0, t0 + W, device=_opdev)) % Tf
    idx = torch.stack([ix, iy, iz, it]).unsqueeze(0)  # [1,4,W]
    f_local = torch.zeros([1, E, e, W, W, W, W], dtype=lonv.dtype, device=_opdev)
    # bug35: the e46a4cf refactor once dropped this assignment (probe input always zero -> stencil silently all zero); restored.
    _blk = lonv[:, :, cx, :, cy, :, cz, :, ct, :].reshape(E, e, x, y, z, t)
    if _blk.device != _opdev:
        _blk = _blk.to(_opdev, non_blocking=True)
    f_local[0, :, :, off:off + 2, off:off + 2, off:off + 2, off:off + 2] = _blk
    starts = [(x0 % Xf, y0 % Yf, z0 % Zf, t0 % Tf)]
    dc_local = lsch(f_local, idx, starts)[0]  # [E, e, W,W,W,W]
    del f_local, idx, _blk
    # 33 relevant coarse sites (c itself + 4 directions ±1 + 6 diagonals ±1, deduplicated, order-preserving)
    pts = [(cx, cy, cz, ct)]
    for d in range(4):
        b = ccoords[:]
        b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]
        fwd[d] = (fwd[d] + 1) % dims[d]
        pts.append(tuple(b))
        pts.append(tuple(fwd))
    for (d1, d2) in PAIRS:
        for s1 in SIGN:
            for s2 in SIGN:
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                pts.append(tuple(n))
    seen, uniq = set(), []
    for p in pts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    # p-block offsets within the window (global 2p minus window start, mod lattice)
    x0m = x0 % Xf
    y0m = y0 % Yf
    z0m = z0 % Zf
    t0m = t0 % Tf
    dc_p = torch.stack([
        dc_local[:, :, (2 * p[0] - x0m) % Xf:(2 * p[0] - x0m) % Xf + 2,
                (2 * p[1] - y0m) % Yf:(2 * p[1] - y0m) % Yf + 2,
                (2 * p[2] - z0m) % Zf:(2 * p[2] - z0m) % Zf + 2,
                (2 * p[3] - t0m) % Tf:(2 * p[3] - t0m) % Tf + 2]
        for p in uniq])
    del dc_local
    # dev84: lonv may reside on CPU -- bring neighborhood slices to device before contraction
    _lp = [lonv[:, :, pp[0], :, pp[1], :, pp[2], :, pp[3], :] for pp in uniq]
    _dev = dc_p.device
    _lp = [t.to(_dev) if t.device != _dev else t for t in _lp]
    lonv_p = torch.stack(_lp)
    dc_vals = torch.einsum("Paexyzt,Pbexyzt->Pab", lonv_p.conj(), dc_p)  # [P,E,E]
    del lonv_p, dc_p, _lp
    dc_by_pt = {p: dc_vals[i] for i, p in enumerate(uniq)}
    # Write back (coefficient convention matches _probe_point_batch)
    sit[:, :, cx, cy, cz, ct] = dc_by_pt[(cx, cy, cz, ct)]
    for d in range(4):
        b = ccoords[:]
        b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]
        fwd[d] = (fwd[d] + 1) % dims[d]
        if dims[d] == 1:
            # 1-site periodic dim: both ± hops return to c itself and
            # their full self-coupling is already in sit (dc[c] is the
            # full-operator probe).  Writing the half-split doubled it.
            continue
        if b[d] == fwd[d]:
            hop_nn[0, d, :, :, b[0], b[1], b[2], b[3]] = 0.5 * dc_by_pt[tuple(b)]
            hop_nn[1, d, :, :, fwd[0], fwd[1], fwd[2], fwd[3]] = 0.5 * dc_by_pt[tuple(fwd)]
        else:
            hop_nn[0, d, :, :, b[0], b[1], b[2], b[3]] = dc_by_pt[tuple(b)]
            hop_nn[1, d, :, :, fwd[0], fwd[1], fwd[2], fwd[3]] = dc_by_pt[tuple(fwd)]
    for pi, (d1, d2) in enumerate(PAIRS):
        targets = {}
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                key = (n[0], n[1], n[2], n[3])
                targets.setdefault(key, []).append((s1i, s2i))
        for key, combos in targets.items():
            w = 1.0 / len(combos)
            for (s1i, s2i) in combos:
                hop_diag[s1i, s2i, pi, :, :, key[0], key[1], key[2], key[3]] = \
                    w * dc_by_pt[key]
    return dc_by_pt


def _probe_points_batch_local(lsch, lonv, E, c_indices, sit, hop_nn,
                              hop_diag, dims, Nc, W):
    """Combine localized Galerkin probes for multiple coarse sites.

    ``_probe_point_batch_local`` already merges the E unit probes of one coarse
    site into a batch; this function adds a K dimension along coarse sites and
    hands K mutually disjoint windows to ``BatchedLocalSchur`` in one call.
    Windows have no data dependencies and are ultimately written to the stencil
    under their respective coarse sites, so no write races are introduced.

    The K dimension mainly reduces local slicing, masks, einsum, and Python/CUDA
    scheduling overhead.  Window-boundary coordinates are still computed per
    coarse site; for very small lattices where periodic degeneracy makes the
    number of unique neighbors inconsistent, it falls back to the validated
    point-by-point implementation, preserving the original boundary semantics.
    """
    if not c_indices:
        return
    if len(c_indices) == 1:
        _probe_point_batch_local(lsch, lonv, E, int(c_indices[0]), sit,
                                 hop_nn, hop_diag, dims, Nc, W)
        return

    Xc, Yc, Zc, Tc = dims
    str_Y, str_Z = Yc * Zc * Tc, Zc * Tc
    E_l, e, X, x, Y, y, Z, z, T, t = lonv.shape
    Xf, Yf, Zf, Tf = lsch.dims
    off = W // 2 - 1
    opdev = lsch.Mep[0].device
    K = len(c_indices)

    centers = []
    starts = []
    windows = []
    for raw_idx in c_indices:
        c_idx = int(raw_idx)
        cx = c_idx // str_Y
        rem = c_idx % str_Y
        cy = rem // str_Z
        rem %= str_Z
        cz = rem // Tc
        ct = rem % Tc
        centers.append((cx, cy, cz, ct))
        x0, y0, z0, t0 = (2 * cx - off, 2 * cy - off,
                          2 * cz - off, 2 * ct - off)
        starts.append((x0 % Xf, y0 % Yf, z0 % Zf, t0 % Tf))
        windows.append(tuple(
            torch.arange(q, q + W, device=opdev)
            for q in (x0, y0, z0, t0)
        ))

    # The local operator accepts [K, B, e, W, W, W, W], where B=E is the
    # number of coarse probes at each center.
    extents = (Xf, Yf, Zf, Tf)
    idx = torch.stack([
        torch.stack([windows[k][d] % extents[d] for d in range(4)])
        for k in range(K)
    ])
    f_local = torch.zeros(
        [K, E, e, W, W, W, W], dtype=lonv.dtype, device=opdev
    )
    for k, (cx, cy, cz, ct) in enumerate(centers):
        block = lonv[:, :, cx, :, cy, :, cz, :, ct, :].reshape(
            E, e, x, y, z, t
        )
        if block.device != opdev:
            block = block.to(opdev, non_blocking=True)
        f_local[k, :, :, off:off + x, off:off + y,
                off:off + z, off:off + t] = block

    dc_local = lsch(f_local, idx, starts)
    del f_local, idx

    def neighbor_points(center):
        ccoords = list(center)
        pts = [tuple(ccoords)]
        for d in range(4):
            backward = ccoords[:]
            backward[d] = (backward[d] - 1 + dims[d]) % dims[d]
            forward = ccoords[:]
            forward[d] = (forward[d] + 1) % dims[d]
            pts.extend((tuple(backward), tuple(forward)))
        for d1, d2 in PAIRS:
            for s1 in SIGN:
                for s2 in SIGN:
                    point = ccoords[:]
                    point[d1] = (point[d1] - s1 + dims[d1]) % dims[d1]
                    point[d2] = (point[d2] - s2 + dims[d2]) % dims[d2]
                    pts.append(tuple(point))
        seen, unique = set(), []
        for point in pts:
            if point not in seen:
                seen.add(point)
                unique.append(point)
        return unique

    points = [neighbor_points(center) for center in centers]
    n_points = len(points[0])
    if any(len(point_list) != n_points for point_list in points[1:]):
        # Very small periodic dimensions can collapse entries in different
        # orders.  The existing K=1 routine is the reference path.
        del dc_local
        for c_idx in c_indices:
            _probe_point_batch_local(lsch, lonv, E, int(c_idx), sit, hop_nn,
                                     hop_diag, dims, Nc, W)
        return

    # Gather the same relative neighborhood slot for every center.  For the
    # supported W=10/radius-1 geometry each target block lies wholly inside
    # its center window; retain an explicit check so a future W change cannot
    # silently produce a truncated slice.
    lonv_rows = []
    dc_rows = []
    block_extents = (x, y, z, t)
    for k, point_list in enumerate(points):
        x0m, y0m, z0m, t0m = starts[k]
        lp_row, dc_row = [], []
        for px, py, pz, pt in point_list:
            q = ((2 * px - x0m) % Xf, (2 * py - y0m) % Yf,
                 (2 * pz - z0m) % Zf, (2 * pt - t0m) % Tf)
            if any(q[d] < 0 or q[d] + block_extents[d] > W
                   for d in range(4)):
                del dc_local
                for c_idx in c_indices:
                    _probe_point_batch_local(lsch, lonv, E, int(c_idx), sit,
                                             hop_nn, hop_diag, dims, Nc, W)
                return
            lp = lonv[:, :, px, :, py, :, pz, :, pt, :].reshape(
                E_l, e, x, y, z, t
            )
            if lp.device != opdev:
                lp = lp.to(opdev, non_blocking=True)
            lp_row.append(lp)
            dc_row.append(dc_local[k, :, :, q[0]:q[0] + x,
                                    q[1]:q[1] + y, q[2]:q[2] + z,
                                    q[3]:q[3] + t])
        lonv_rows.append(torch.stack(lp_row))
        dc_rows.append(torch.stack(dc_row))
    lonv_p = torch.stack(lonv_rows)
    dc_p = torch.stack(dc_rows)
    del lonv_rows, dc_rows, dc_local
    dc_vals = torch.einsum(
        "KPaexyzt,KPbexyzt->KPab", lonv_p.conj(), dc_p
    )
    del lonv_p, dc_p

    for k, (cx, cy, cz, ct) in enumerate(centers):
        point_list = points[k]
        dc_by_pt = {point: dc_vals[k, i] for i, point in enumerate(point_list)}
        sit[:, :, cx, cy, cz, ct] = dc_by_pt[(cx, cy, cz, ct)]
        ccoords = [cx, cy, cz, ct]
        for d in range(4):
            backward = ccoords[:]
            backward[d] = (backward[d] - 1 + dims[d]) % dims[d]
            forward = ccoords[:]
            forward[d] = (forward[d] + 1) % dims[d]
            backward, forward = tuple(backward), tuple(forward)
            if backward == forward:
                hop_nn[0, d, :, :, backward[0], backward[1],
                       backward[2], backward[3]] = 0.5 * dc_by_pt[backward]
                hop_nn[1, d, :, :, forward[0], forward[1],
                       forward[2], forward[3]] = 0.5 * dc_by_pt[forward]
            else:
                hop_nn[0, d, :, :, backward[0], backward[1],
                       backward[2], backward[3]] = dc_by_pt[backward]
                hop_nn[1, d, :, :, forward[0], forward[1],
                       forward[2], forward[3]] = dc_by_pt[forward]
        for pi, (d1, d2) in enumerate(PAIRS):
            targets = {}
            for s1i, s1 in enumerate(SIGN):
                for s2i, s2 in enumerate(SIGN):
                    point = ccoords[:]
                    point[d1] = (point[d1] - s1 + dims[d1]) % dims[d1]
                    point[d2] = (point[d2] - s2 + dims[d2]) % dims[d2]
                    point = tuple(point)
                    targets.setdefault(point, []).append((s1i, s2i))
            for point, combos in targets.items():
                weight = 1.0 / len(combos)
                for s1i, s2i in combos:
                    hop_diag[s1i, s2i, pi, :, :, point[0], point[1],
                              point[2], point[3]] = weight * dc_by_pt[point]


def build_stencil_local(lsch, lonv, E, lat_fine_odd, lat_coarse_odd,
                        dt, device, verbose=True, batch_size=4):
    """Localized 33-tensor stencil build (24x24x24x72 large lattice).

    Uses BatchedLocalSchur to compute Schur within the c window (instead of a
    full-lattice matvec), probing all coarse sites from a single thread.  By
    default 4 coarse sites are merged per batch; ``batch_size=1`` keeps the
    original point-by-point path; if workspace is insufficient the current
    batch is automatically halved and retried.  Returns (hop_nn, hop_diag, sit).
    Batch workspace grows approximately linearly with K; when VRAM is tight,
    pass a smaller ``batch_size`` explicitly.
    """
    # BACKEND-DIVERGENCE (local stencil): this is Torch's own local-window
    # probing and does not necessarily share the boundary halo or phase-window
    # handling of the CUDA/KUPL local/overlap builders; it is for the Torch
    # hierarchy only.  If comparing this stencil against a native cache shows
    # non-roundoff differences, first check whether the window along a phased
    # direction is expanded to the full local span (the native CUDA builder
    # expands the window to the full local extent along phased directions and
    # anchors the origin at 0; see docs/kupl_vs_cuda_algorithms_20261114.md /
    # skills/pyqcu-multigrid).
    _require_coarse_extents(lat_coarse_odd)
    import time
    Xc, Yc, Zc, Tc = lat_coarse_odd
    Nc = Xc * Yc * Zc * Tc
    dims = [Xc, Yc, Zc, Tc]
    W = lsch.W
    sit = torch.zeros([E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    hop_nn = torch.zeros([2, 4, E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    hop_diag = torch.zeros([2, 2, 6, E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    t0 = time.perf_counter()
    batch_size = max(1, int(batch_size))
    c0 = 0
    while c0 < Nc:
        current = min(batch_size, Nc - c0)
        while True:
            c_indices = list(range(c0, c0 + current))
            try:
                if current == 1:
                    _probe_point_batch_local(lsch, lonv, E, c0, sit, hop_nn,
                                             hop_diag, dims, Nc, W)
                else:
                    _probe_points_batch_local(
                        lsch, lonv, E, c_indices, sit, hop_nn, hop_diag,
                        dims, Nc, W
                    )
                break
            except RuntimeError as exc:
                # Large setup assets may leave little contiguous device
                # memory.  Retry the same, not-yet-written coarse points with
                # a smaller K; unrelated RuntimeError instances must remain
                # visible to the caller.
                if ("out of memory" not in str(exc).lower() or current == 1):
                    raise
                current = max(1, current // 2)
                batch_size = min(batch_size, current)
                if lsch.Mep[0].device.type == "cuda":
                    torch.cuda.empty_cache()
                if verbose:
                    print(f"PYQCU::TOOLS::MULTIGRID:\n stencil batch OOM; "
                          f"retry K={current}", flush=True)
        c0 += current
    dt_build = time.perf_counter() - t0
    if verbose:
        print(f"PYQCU::TOOLS::MULTIGRID:\n stencil build (local): "
              f"{dt_build:.1f}s for {E * Nc} probes "
              f"({E * Nc / max(dt_build, 1e-9):.0f} probes/s)")
    return hop_nn, hop_diag, sit
