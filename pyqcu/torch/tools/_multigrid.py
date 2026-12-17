"""Torch multigrid building blocks.

Block aggregation/prolongation, coarse stencil assembly, and the batched
BiCGStab used by the legacy hierarchy.  The functions assume the parity or
full-field layouts documented in :mod:`pyqcu.torch.dslash`; they do not own a
hierarchy lifecycle (that is :class:`pyqcu.torch.solver.LegacyMultigrid`).
"""
# BACKEND-DIVERGENCE (CUDA-qcu / KUPL-qcu, 2026-12-18):
# 这些工具与原生 CUDA/KUPL 共享物理概念（33-tensor Galerkin 粗算子、块局部
# 正交 null 基、restrict/prolong 的伴随关系 R = P^H），但算法实现不同——数值
# 对不上时先核对下面的差异点，不要把 Torch 的中间数组与原生 cache 逐元素比较：
#   * null-vector builder：`give_null_vecs` 采用"新随机列 + 逐列逆迭代"
#     v <- v - S^{-1}(S v)（用 Torch `bistabcg`，默认相对容差 5e-5），按列顺序
#     处理；CUDA/KUPL 原生默认 `block-subspace/1`：E 列一起、每轮每列解一次
#     S x = v（nv_tol）后对全部 E 列按 coarse block 做两遍 MGS CGS2，共 nv_iters
#     轮，最后一轮转 blocked（见 docs/kupl_vs_cuda_algorithms_20261114.md §6、
#     logs/v202612160245.txt）。因此 Torch 生成的 lonv 与原生 cache 中的 lonv
#     不是同一组向量；只允许同端 setup->同端 solve，禁止混用或要求逐元素相等。
#     原生 legacy 还保留 `KUPL_NV_BUILDER=inverse` 的旧逐列逆迭代，与 Torch 结构
#     更接近，但仍无 block CGS2 轮次语义。
#   * 33-tensor 布局共享：`load_legacy_mg_assets` 能直接读 CUDA/KUPL 缓存的
#     lonv=[E,e,X,x,Y,y,Z,z,T/2,t]、hnn=[2,4,E,E,X,Y,Z,T/2]、
#     hdg=[2,2,6,E,E,...]、sit=[E,E,...]；但 Torch parity 层级（LegacyMultigrid
#     support_parity=True）明确拒绝 cached 资产（用 lazy Galerkin R S P），
#     只有 full-field 层级能消费原生 cache；反向禁止原生 solve 消费 Torch 资产。
#   * 粗 stencil 构造：Torch `build_stencil*` 在 Python 里逐 coarse 点/批量 probe
#     完整（或局部窗口）Schur matvec；CUDA 是 multigrid.cu 的 batched window
#     kernel（66-int local params，可处理相位方向全窗口），KUPL 是
#     lattice_multigrid.cpp 的 overlap patch builder。同一数学 P^H D P、同一
#     存储约定，但舍入与探针顺序不同（典型相对差 c64 ~1e-7–1e-6）；
#     且 Legacy 33-tensor 的 half-split 约定要求 coarse extent >= 2（见
#     _require_coarse_extents），extent=1 只有 Strict builder 处理。
#   * 局部正交化：CUDA 设备上的 `local_orthogonalize` 直接调原生 C++ CGS2
#     (`applyMultigridLocalOrthogonalizeQcu`)；CPU 上的纯 Torch 路径用两遍 MGS
#     (CGS2) 的批量 matmul 实现；NPU 走 `_npu` 变体。三者的正交化定义/阈值
#     一致，但浮点求和顺序与 npu 路径不同；与原生 cache 的 lonv 对拍时差异可能
#     出现在最后一轮归一化/正交化的 ~1e-7 量级。
# 详见 skills/pyqcu-multigrid/SKILL.md「硬性要求 1：同端 solve 必须用同端 cache
# 生成器」、docs/kupl_vs_cuda_algorithms_20261114.md §6。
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
    # BACKEND-DIVERGENCE (cache consumption): 这里只校验布局/形状并搬运；资产本身
    # 必须由对应端 builder 生成（CUDA/KUPL 的 C++ builder 或 Torch 自己的
    # build_stencil*）。Torch LegacyMultigrid 的 full-field 路径
    # (support_parity=False) 可直接消费此缓存；parity 路径在调用方显式拒绝
    # cached coarse assets（_legacy_multigrid.py:init 的 NotImplementedError），
    # 因为 Torch 尚未实现 Schur 33-stencil 的存储格式。跨端混用资产会造成
    # "能跑但迭代数/残差偏差"的隐性不一致：同端 setup 规则是硬性的。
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
    # Torch 的 null 向量建法 = 逐个向量独立做
    #     v <- v - S^{-1}(S v)     （S^{-1} 用 Torch bistabcg 相对容差 tol 解）
    # 每列独立归一化，可选用 ortho_r/ortho_null_vecs 做逐列 Gram-Schmidt。
    # 原生 CUDA/KUPL 默认不是这样：它们用 block-subspace/1 迭代——E 列一起做
    # nv_iters 轮，每轮逐列解 S x = v（nv_tol）后对全部 E 列按 coarse block 做
    # 两遍 MGS CGS2 正交化，最后 wrapper 转 blocked（lattice_solver.cpp /
    # multigrid.cu；对齐记录 logs/v202612160245.txt）。KUPL 旧路径
    # KUPL_NV_BUILDER=inverse 才是逐列逆迭代（inverse-iteration/2）。
    # 后果：同一算符上 Torch lonv 与原生 cache 的 lonv 数值/张成基不同（块相干度
    # 和 rank 谱也不同），不能互换、不能逐元素比较，也不能用 Torch 的
    # 迭代数/收敛轨迹推断 CUDA/KUPL 的 MG 行为。做跨端对比请使用同一端的
    # setup→solve，且以独立真残差与解向量差为判据。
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
            # dev84 修复: nv_tol/tol 此前为绝对容差语义 —— 大格子上 ‖Av‖~O(10²-10³)
            # 时 5e-5 绝对值近似精确解, v-A⁻¹(Av)≈舍入噪声, 归一化后得到的是
            # 随机向量而非近零模 (实测 ‖Sv‖/‖v‖≈0.4≈谱 RMS, ρ_V≈0.976,
            # 见 pyqcu/testing/qcu/multigrid/benchmarks/large_volume/report.md §3.2)。改相对容差。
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
    # BACKEND-DIVERGENCE (local ortho): CUDA device 上直接调用原生
    # applyMultigridLocalOrthogonalizeQcu（与 CUDA 求解器同一份 CGS2）；纯 Torch
    # 路径用两遍 MGS (CGS2) 的批量 matmul 实现，语义与原生 CGS2（两遍 MGS、同一
    # 依赖阈值）对齐，但浮点求和顺序不同；NPU 走 local_orthogonalize_npu
    # （einsum 受限实现）。与原生 cache 的 lonv 对拍时允许 ~1e-7 级差异，但
    # 不应出现秩亏/数量级偏差——若出现先查 E > local_dim、奇数 local extent
    # 的奇偶错位或 coarse_lat_size 传错，而不是浮点顺序。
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
    # BACKEND-DIVERGENCE (transfer): 数学上 R = P^H（与 native restrict/
    # prolong 的 Galerkin 转移定义相同，lonv 布局为 blocked [E,e,X,x,Y,y,Z,z,T,t]）；
    # Torch 用 einsum 一次收缩，CUDA/KUPL 用宽 stencil/预解码 patch 核，
    # 求和顺序不同 → 仅舍入级等价；lonv 本身若由 Torch give_null_vecs 生成，
    # 与原生 block-subspace 基不同（见文件头）。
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


# ===================== Schur 33-tensor stencil build（Galerkin 粗网格算子） =====================
# 由 pyqcu/testing/qcu/multigrid/legacy/mg_stencil_build.py 与 test12/main.py::build_stencil_mt 合并迁移
# （legacy 套件已于 2026-10-15 删除，代码可由 git 历史恢复）。

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]  # (d1,d2) with d1<d2
SIGN = [1, -1]


def _bistabcg_batch(b_batch, matvec_batch, tol=1e-2, max_iter=2000,
                    if_rtol=False):
    """批量 BiCGStab：同时对 batch 维（B）内的全部右端求解。

    b_batch: [B, e, X, Y, Z, T/2]；matvec_batch: 批量 matvec（同形 → 同形）。
    标量（rho/alpha/omega/beta）按批独立（[B] 向量），迭代直到全部批次收敛
    或 max_iter。breakdown（rho/rtv/tts≈0）批次用 eps 保护避免除零，
    最终未收敛批次由调用方回退随机（与 give_null_vecs_mt 语义一致）。
    if_rtol=True 时 tol 为相对容差（以各批初始 ‖b‖ 为基准）。
    2026-08-15：null 向量生成批量化 —— 16x16x16x32 lv2 的 48 个右端
    （196608 未知数）一次迭代（C++ 逐场 40min+ → torch 批量分钟级）。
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
        """复数安全除法：|b|<eps 时置 1（该批次可能不收敛，调用方回退随机）。"""
        b_abs = torch.abs(b)
        b_safe = torch.where(b_abs < eps, torch.ones_like(b), b)
        return a / b_safe

    # 标量 [B] 广播形状：尾维全 1（与 b_batch 尾维数一致）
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
    """批量内积：a/b [B, ...]（任意尾维）→ [B]（每批独立，收缩尾维）。"""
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
    """多线程 null 向量生成（逆迭代，向量相互独立，写集不相交）。

    matvec_ops: 每线程一个 matvec 算子（如 CudaSchurOp 实例列表；各实例持独立
                LatticeSet/cublas handle，多线程调用安全）。
    语义与 give_null_vecs 等价：v = randn；v -= A^{-1} A v（bistabcg 解）；
    归一化。返回 [dof, e]+lat_fine_odd 张量（device 上）。
    多线程安全性：每线程独立 CUDA RNG generator（避免全局 RNG 竞争产生相关
    随机序列导致 BiCGStab 病态）；breakdown/nan 时重采样重试，最终回退随机向量。
    nv_tol: null 向量 BiCGStab 解容差（dev84 起为**相对**容差，if_rtol=True）。
    null 向量只需近似近零空间（逆迭代的收敛要求远低于最终求解 atol），
    2026-08-15 实测 5e-5 在粗层大系统（16x16x16x32 lv2，196608 未知数）上
    迭代爆炸（>34min 未完成）；放宽至 1e-2 显著加速，粗算子质量足够
    （MG 收敛由细层平滑保证）。
    dev84 教训：此前 nv_tol 为绝对容差 —— 大格子上 ‖Av‖~O(10²-10³) 时它近似
    精确逆，v-A⁻¹(Av)≈舍入噪声，归一化后得到随机向量（‖Sv‖/‖v‖≈谱 RMS，
    ρ_V≈0.976，粗空间无效）；改相对容差后逆迭代真正按 λ⁻¹ 富集低模。
    batch_matvec: 可选批量 matvec（[B,e,...] → 同形）。给定时全部 dof 个
    右端一次批量 BiCGStab（_bistabcg_batch）——16x16x16x32 等大格子
    null 向量从逐场 C++（40min+）提速至分钟级。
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
        # 每向量独立 CUDA generator（线程内顺序使用，无竞争）
        gen = torch.Generator(device=device).manual_seed(
            (seed + tid * 104729 + i * 10007) % (2**31 - 1))
        mv = op.matvec if hasattr(op, 'matvec') else op
        v = None
        for _try in range(5):
            v = torch.randn([e] + list(lat_fine_odd), dtype=dtype,
                            device=device, generator=gen)
            try:
                for _ in range(nv_iters):
                    # 与单线程 give_null_vecs 一致的语义；容差见 nv_tol 说明。
                    # dev84: if_rtol=True — nv_tol 为相对容差 (修复绝对容差
                    # 在大格子上退化为精确逆→噪声向量的问题, 见报告 §3.2)。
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
        # 最终回退：归一化随机向量（避免 zeros 导致 norm 除零）
        if v is None or not torch.isfinite(v).all() or float(torch.linalg.norm(v)) == 0.0:
            v = torch.randn([e] + list(lat_fine_odd), dtype=dtype,
                            device=device, generator=gen)
            v = v / torch.linalg.norm(v)
        return v

    if batch_matvec is not None:
        # 批量模式：dof 个右端一次批量 BiCGStab（逆迭代 nv_iters 次）。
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
                # dev84: 相对容差 — 以各批次初始 ‖r‖ 为基准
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
            # 显式绑定设备上下文（与 MultiGpuMultigrid 约定一致）：worker 线程
            # 首次 CUDA 操作须 set_device，否则 torch per-thread 默认流/CUDA 状态
            # 与 C++ 后端调用环境不一致，导致多线程下 matvec 结果异常。
            torch.cuda.set_device(device.index if (device.type == 'cuda' and device.index is not None) else 0)
            op = matvec_ops[tid % len(matvec_ops)]
            c0 = tid * chunk
            c1 = min(dof, c0 + chunk)
            for i in range(c0, c1):
                null[i] = _gen(op, i, tid)

        if nthreads <= 1:
            # 单线程直接执行（避免嵌套线程池触发 torch lazy-wrapper 冲突）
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
    """快速单点探测（与 _probe_point 数学等价，避免 10 维全格 einsum）。

    src_c[ee, c]=1 的单位向量探测：
      * prolong：f 为全细格零场 + lonv[ee] 在 c 块的局部填充（切片拷贝，零 einsum）
      * restrict：dc[p] 只依赖 (S f)[p块] 局部值，只需 c 的 ±1 邻域（≤33 点）批量收缩
    """
    mv = matvec.matvec if hasattr(matvec, 'matvec') else matvec
    Xc, Yc, Zc, Tc = dims
    str_Y, str_Z = Yc * Zc * Tc, Zc * Tc
    cx = c_idx // str_Y; rem = c_idx % str_Y
    cy = rem // str_Z; rem %= str_Z
    cz = rem // Tc; ct = rem % Tc
    ccoords = [cx, cy, cz, ct]
    E_l, e, X, x, Y, y, Z, z, T, t = lonv.shape
    # 1) prolong 切片化：零场 + 局部块填充（单位向量的 prolong 结果）
    f = torch.zeros([e, X * x, Y * y, Z * z, T * t], dtype=lonv.dtype, device=lonv.device)
    f[:, cx*x:(cx+1)*x, cy*y:(cy+1)*y, cz*z:(cz+1)*z, ct*t:(ct+1)*t] = \
        lonv[ee, :, cx, :, cy, :, cz, :, ct, :].reshape(e, x, y, z, t)
    dc_full = mv(f)
    # 2) 收集相关粗格点：c 本身 + 4 方向 ±1 + 6 对角 ±1（去重，保序）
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
    # 3) 批量局部 restrict：dc[p] = Σ lonv[:,:,p块]† · dc_full[p块]
    lonv_p = torch.stack([lonv[:, :, p[0], :, p[1], :, p[2], :, p[3], :]
                          for p in uniq])  # [P,E,e,x,y,z,t]
    dc_p = torch.stack([
        dc_full[:, p[0]*x:(p[0]+1)*x, p[1]*y:(p[1]+1)*y,
                p[2]*z:(p[2]+1)*z, p[3]*t:(p[3]+1)*t]
        for p in uniq])  # [P,e,x,y,z,t]
    dc_vals = _torch.einsum("PEexyzt,Pexyzt->PE", lonv_p.conj(), dc_p)  # [P,E]
    dc_by_pt = {p: dc_vals[i] for i, p in enumerate(uniq)}
    # 4) 写回（系数约定与原版一致）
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
    """批量 Schur 奇偶算子：S = A_oo - k² D_oe A_ee⁻¹ D_eo（torch einsum 版）。

    x_b: [B, e, X, Y, Z, T/2]（B = 批维，e = spin×color 12）→ 同形输出。
    与 C++ CudaSchurOp.matvec 等价（实测 8x8x8x16 相对误差 ~1e-7）。
    2026-08-15：stencil 探测批量化 —— 固定粗格点 c_idx 的 E 个探针合并为
    一次批量 Schur，48 场单次 ~11ms vs 逐场 C++ 1.64ms×48 ≈ 79ms（7 倍）。
    单 rank（grid=1）路径：无 MPI halo，mask 由 give_wilson_plus/minus 处理。
    """
    # BACKEND-DIVERGENCE: "等价" 只到舍入级（~1e-7）：Torch 用 torch.roll +
    # einsum 的批量复现原生 CudaSchurOp 的三段 hopping + M_e_inv 顺序；原生
    # CUDA/KUPL 走各自融合/紧凑 Schur 核（求和顺序、halo 传输路径不同），
    # 绝对不保证逐位相等。此函数只用于 Torch stencil 批量探测，不得作为
    # 原生 solve 的输入。
    B = x_b.shape[0]
    from pyqcu import lattice as _lattice
    dest_e = torch.zeros_like(x_b)
    for ward in range(4):
        # give_wilson_plus: shifts=-1 配 M_plus；give_wilson_minus: shifts=+1 配 M_minus
        wd = _lattice.wards[_lattice.ward_keys[ward]]
        for pm, M in ((-1, op.hopping.M_e_plus_list[ward]),
                      (1, op.hopping.M_e_minus_list[ward])):
            src = _mpi_roll.roll(x_b, shifts=pm, dims=wd)
            if ward == 3:
                # give_wilson_plus(parity=1)→even_mask；give_wilson_minus(parity=1)→odd_mask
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
                # give_wilson_plus(parity=0)→odd_mask；give_wilson_minus(parity=0)→even_mask
                mask = (tools.give_eo_mask(oootzy_t_p=x_b[0], eo=1) if pm == -1
                        else tools.give_eo_mask(oootzy_t_p=x_b[0], eo=0))
                src[..., mask] = xe_inv[..., mask]
            dest_o += _torch.einsum("Eexyzt,Bexyzt->BExyzt", M, src)
    out = _torch.einsum("EeXYZT,BeXYZT->BEXYZT", op.sitting.M_o, x_b)
    return out - dest_o


def _stencil_matvec_batch(stencil, x_b):
    """批量 33-tensor 粗层 Schur matvec（apply_stencil 的批量版）。

    stencil: (sit, hop_nn, hop_diag)；x_b: [B, E, Xc, Yc, Zc, Tc] → 同形。
    对应 CudaCoarseSchurOp.matvec（C++ 宽版）的 torch 等价物，
    用于 lvl>=2 的粗层探测批量化。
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
    """批量单点探测：固定 c_idx 一次计算全部 E 个 ee 的 33-tensor 耦合。

    matvec_batch: 批量 matvec 函数（x_b [B, e, Xf, Yf, Zf, Tf] → 同形），
        细层用 _schur_matvec_batch(op)，粗层用 _stencil_matvec_batch(stencil)。
    数学等价于对全部 ee 调 _probe_point（prolong 线性 + restrict 块局部）：
      * prolong：全部 E 个单位向量 e_ee 一次切片填充（f_b[ee] = lonv[ee] 的 c 块）
      * restrict：dc[p, ee] = Σ_{fine∈p块} lonv[:, :, p块]† · dc_full[ee, :, p块]，
        批量 einsum 一次得到全部 E 探针在 p 的耦合（p 仅需 c 的 ±1 邻域，≤33 点）
    写集与 _probe_point 一致（sit/hop_nn/hop_diag 不同坐标片），可并行。
    """
    Xc, Yc, Zc, Tc = dims
    str_Y, str_Z = Yc * Zc * Tc, Zc * Tc
    cx = c_idx // str_Y; rem = c_idx % str_Y
    cy = rem // str_Z; rem %= str_Z
    cz = rem // Tc; ct = rem % Tc
    ccoords = [cx, cy, cz, ct]
    E_l, e, X, x, Y, y, Z, z, T, t = lonv.shape
    # 1) 批量 prolong：f_b[ee] = lonv[ee] 在 c 块的零填充切片
    f_b = torch.zeros([E, e, X * x, Y * y, Z * z, T * t], dtype=lonv.dtype,
                      device=lonv.device)
    f_b[:, :, cx*x:(cx+1)*x, cy*y:(cy+1)*y, cz*z:(cz+1)*z, ct*t:(ct+1)*t] = \
        lonv[:, :, cx, :, cy, :, cz, :, ct, :].reshape(E, e, x, y, z, t)
    dc_full = matvec_batch(f_b)  # [E, e, Xf, Yf, Zf, Tf]
    # 2) 相关粗格点集合（c 本身 + 4 方向 ±1 + 6 对角 ±1，去重保序）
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
    # 3) 批量局部 restrict：dc[p, ee]（[E, E]：p 块输出 dof × E 探针）
    lonv_p = torch.stack([lonv[:, :, p[0], :, p[1], :, p[2], :, p[3], :]
                          for p in uniq])  # [P,E,e,x,y,z,t]
    dc_p = torch.stack([
        dc_full[:, :, p[0]*x:(p[0]+1)*x, p[1]*y:(p[1]+1)*y,
                p[2]*z:(p[2]+1)*z, p[3]*t:(p[3]+1)*t]
        for p in uniq])  # [P,E,e,x,y,z,t]
    # dc[p] = [E(粗 dof), E(探针)]：lonv_p [P,a,e,x,y,z,t] conj · dc_p [P,b,e,x,y,z,t]
    dc_vals = _torch.einsum("Paexyzt,Pbexyzt->Pab",
                            lonv_p.conj(), dc_p)  # [P, E_dof, E_probe]
    dc_by_pt = {p: dc_vals[i] for i, p in enumerate(uniq)}
    # 4) 写回（与 _probe_point 相同的系数约定；ee 维用冒号批量）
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
    """单点探测：(c_idx, ee) 处的 33-tensor 耦合。写集互不相交，可并行。

    src_c: 可选预分配探针张量 [E, Xc, Yc, Zc, Tc]（每 probe 复用，省分配开销）。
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
    """单线程 33-tensor 粗网格 Schur 算子构建。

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
    # BACKEND-DIVERGENCE (stencil builder): 这里的 sit/hop_nn/hop_diag 阻塞布局
    # 和 +/- 方向槽位约定与 CUDA `multigrid.cu` / KUPL `lattice_multigrid.cpp`
    # 的 33-tensor 完全一致（Torch `apply_stencil` 与 C++ wide kernel 对拍用
    # 同一份数组）。但 Torch 是 Python 逐 coarse 点逐 E 列的探针（或局部窗口
    # 批量 probe）；CUDA 用 batched window kernel + 66-int local/parity params，
    # KUPL 用 overlap patch + host OpenMP。同数学 P^H D P，浮点求和/探针顺序
    # 不同；且 `_require_coarse_extents` 要求每个 coarse 维 >=2（extent=1 的
    # 轴上 +/- hop 会退化成自耦合，Legacy 约定用 half-split 不成立，Strict 才
    # 处理）。不要把这里的构建速度或中间差分当成原生 builder 的行为。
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
    """多线程 33-tensor stencil build。matvec_ops: 每线程一个 matvec 算子（如 CudaSchurOp 列表）。

    各线程探测点写集不相交（probe_point 写 sit/hop_nn/hop_diag 的不同坐标片），
    线程安全；适合多卡（一线程一卡）场景用每线程独立 GPU 算子并行构建。

    fast=True（默认）：_probe_point_fast（单位向量探测切片化，prolong 零 einsum、
    restrict 邻域块局部化）。

    batch=True：_probe_point_batch（固定 c_idx 一次批量全部 E 探针，torch
    批量 matvec）——2026-08-15 实测 8x8x8x16 lv1 从 135s → ~15s（10 倍）。
    batch 模式 matvec_ops 传批量 matvec 函数（如 _schur_matvec_batch(op) 或
    _stencil_matvec_batch(stencil)），nthreads 仅用于分片探测点（单卡时
    nthreads=1 最优：多线程全设备同步竞争反而更慢）。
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
    """应用 33-tensor 粗网格算子 A_c = P^T S P（Python 参考实现）。"""
    out = _torch.einsum("EeXYZT,eXYZT->EXYZT", sit, v_c).clone()
    for d in range(4):
        fwd = _mpi_roll.roll(v_c, shifts=-1, dims=d+1)
        bwd = _mpi_roll.roll(v_c, shifts=1, dims=d+1)
        out += _torch.einsum("EeXYZT,eXYZT->EXYZT", hop_nn[0, d], fwd)
        out += _torch.einsum("EeXYZT,eXYZT->EXYZT", hop_nn[1, d], bwd)
    for pi, (d1, d2) in enumerate(PAIRS):
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                shift = [0, 0, 0, 0]; shift[d1] = -s1; shift[d2] = -s2
                v_shift = _mpi_roll.roll(
                    v_c, shifts=tuple(shift), dims=(1, 2, 3, 4))
                out += _torch.einsum("EeXYZT,eXYZT->EXYZT", hop_diag[s1i, s2i, pi], v_shift)
    return out


# ======================================================================
# 局部化批量 Schur 与 stencil 构建（2026-08-18，test15 24x24x24x72 大格子）
# ----------------------------------------------------------------------
# 背景：24x24x24x72 lv1（31104 粗格点）stencil 探测，全格 torch 批量
# (_schur_matvec_batch, 2.58s/点) 约 22 小时、C++ 逐场 (CudaSchurOp 14.33ms
# × 746496) 约 178 分钟均不可行。本文件实现局部化：每个粗格点 c 只需
# Schur 在 c 窗口（W=10，覆盖 c±1 块 + 半径 2 padding）内的作用，
# 与全格 Schur 在中心 c±1 块逐点验证 diff=0（local_test4/local_probe2）。
# 实测 24x24x24x72 lv1 单点 ~54ms → 31104 点 ~28 min（setup 一次性，缓存复用）。
# ======================================================================


class BatchedLocalSchur:
    """局部化批量 Schur 奇偶算子 S = A_oo - k² D_oe A_ee⁻¹ D_eo。

    op: dslash.operator（支持奇偶，保留 hopping.M_e/o_plus/minus_list、
        sitting.M_e_inv/M_o 组件；其余可 slim 释放）。
    idx: [K,4,W] 每个粗格点 c 的窗口全局坐标（x0..x0+W 模格点）。
    x_local: [K, B, e, W,W,W,W]（K=窗口批量、B=探针数=24、e=12 dof）。
    输出 [K, B, e, W,W,W,W]，在中心 c±1 块与全格 Schur 一致。

    2026-08-18：窗口起点 x0 = 2c - (W//2 - 1)，c 块 [2c,2c+2) 居中；
    输出只需中心 [W//2-3, W//2+3)（c±1 块）。einsum 的 dof 标签约定：
    M（[E,e,..]）的第一维是输出 dof（E），第二维是输入 dof（e）；
    x 的 dof 维是输入，须标 e（不能用 E），否则 einsum 语义错（数值错）。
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
        """对 K 个窗口做 M[:, :, 窗口] 切片 → [K,E,e,W,W,W,W]。

        ``flat_idx`` 可由调用方在一次算子应用前统一构造，避免每个矩阵重复
        计算窗口索引。使用 expanded base + gather，一次完成全部 K 个窗口，
        同时消除逐窗口 CPU assignment 和同步。``starts`` 保留以兼容既有
        probe 调用，实际窗口位置始终由周期坐标 ``idx`` 决定。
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
        """t 方向 (wd=3) 掩码：even 格点 (x+y+z)%2==0，odd 反之（全局坐标）。"""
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

        # even: D_oe（even 输出），配 M_e_plus/minus，t 向 mask
        dest_e = torch.zeros([K, E, 12, W, W, W, W], dtype=x_local.dtype, device=x_local.device)
        accumulate_hopping(x_local, self.Mep, self.Mem, dest_e, mek, mok)
        # xe_inv = A_ee⁻¹ · dest_e：dest_e 的 dof 是 even 输入 → 标 e
        Me_inv = self._slicem(self.Me_inv, idx, starts, flat_idx)
        xe_inv = torch.einsum("kEeXYZT,kBeXYZT->kBEXYZT", Me_inv, dest_e)
        del Me_inv, dest_e

        # odd: D_eo（odd 输出），配 M_o_plus/minus，t 向 mask（odd/eo 对调）
        dest_o = torch.zeros([K, E, 12, W, W, W, W], dtype=x_local.dtype, device=x_local.device)
        accumulate_hopping(xe_inv, self.Mop, self.Mom, dest_o, mok, mek)
        # out = A_oo · x：x 的 dof 是 odd 输入 → 标 e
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
    """局部化批量单点探测：用 BatchedLocalSchur 替代全格 _schur_matvec_batch。

    与 _probe_point_batch 数学等价（中心 c±1 块验证 diff=0）：prolong 在
    窗口内 c 块填充 lonv，局部 Schur，restrict 到 c±1 邻域 33 个粗格点。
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
    # dev84: lonv 可驻留 CPU —— 探测工作张量全部锚定算子设备
    ix = (torch.arange(x0, x0 + W, device=_opdev)) % Xf
    iy = (torch.arange(y0, y0 + W, device=_opdev)) % Yf
    iz = (torch.arange(z0, z0 + W, device=_opdev)) % Zf
    it = (torch.arange(t0, t0 + W, device=_opdev)) % Tf
    idx = torch.stack([ix, iy, iz, it]).unsqueeze(0)  # [1,4,W]
    f_local = torch.zeros([1, E, e, W, W, W, W], dtype=lonv.dtype, device=_opdev)
    # bug35: e46a4cf 重构曾遗失本赋值语句(探测输入恒零→stencil 静默全零),恢复之。
    _blk = lonv[:, :, cx, :, cy, :, cz, :, ct, :].reshape(E, e, x, y, z, t)
    if _blk.device != _opdev:
        _blk = _blk.to(_opdev, non_blocking=True)
    f_local[0, :, :, off:off + 2, off:off + 2, off:off + 2, off:off + 2] = _blk
    starts = [(x0 % Xf, y0 % Yf, z0 % Zf, t0 % Tf)]
    dc_local = lsch(f_local, idx, starts)[0]  # [E, e, W,W,W,W]
    del f_local, idx, _blk
    # 33 个相关粗格点（c 本身 + 4 方向 ±1 + 6 对角 ±1，去重保序）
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
    # 窗口内 p 块偏移（全局 2p 减去窗口起点，模格点）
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
    # dev84: lonv 可驻留 CPU —— 邻域切片统一上卡后再收缩
    _lp = [lonv[:, :, pp[0], :, pp[1], :, pp[2], :, pp[3], :] for pp in uniq]
    _dev = dc_p.device
    _lp = [t.to(_dev) if t.device != _dev else t for t in _lp]
    lonv_p = torch.stack(_lp)
    dc_vals = torch.einsum("Paexyzt,Pbexyzt->Pab", lonv_p.conj(), dc_p)  # [P,E,E]
    del lonv_p, dc_p, _lp
    dc_by_pt = {p: dc_vals[i] for i, p in enumerate(uniq)}
    # 写回（系数约定与 _probe_point_batch 一致）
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
    """合并多个粗格点的局部 Galerkin 探测。

    ``_probe_point_batch_local`` 已经把一个粗点的 E 个单位探针合并为
    batch；本函数再沿粗点方向增加一个 K 维，把 K 个互不相交的窗口交给
    ``BatchedLocalSchur`` 一次处理。窗口之间没有数据依赖，最终仍按各自
    粗点写入 stencil，因此不会引入写竞争。

    K 维主要减少局部切片、mask、einsum 和 Python/CUDA 调度开销。窗口边界
    的坐标仍按每个粗点单独计算；对于周期退化导致 unique 邻域数量不一致
    的极小格子，回退到已验证的逐点实现，保持原有边界语义。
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
    """局部化 33-tensor stencil 构建（24x24x24x72 大格子）。

    用 BatchedLocalSchur 在 c 窗口内计算 Schur（替代全格 matvec），
    单线程探测全部粗格点。默认每批合并 4 个粗格点；``batch_size=1``
    保留原逐点路径；工作区不足时自动将当前批次减半重试。返回
    (hop_nn, hop_diag, sit)。批量工作区随 K 近似线性增长，显存紧张时可
    显式传入更小的 ``batch_size``。
    """
    # BACKEND-DIVERGENCE (local stencil): 这是 Torch 自己的局部窗口探测，不见得
    # 与 CUDA/KUPL 的 local/overlap builder 有相同边界 halo 或相位窗口处理；只
    # 用于 Torch 层级。若把此 stencil 与原生缓存逐个元素比较出现非舍入差异，
    # 先查相位方向窗口是否扩到全本地跨度（原生 CUDA builder 在带相位方向把
    # 窗口扩到 full local extent 并且原点锚定 0，见
    # docs/kupl_vs_cuda_algorithms_20261114.md / skills/pyqcu-multigrid）。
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
