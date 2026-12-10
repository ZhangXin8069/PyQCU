"""Laplacian 本征对端到端求解 —— 把 ``laplacian_matvec`` 接到 ``tr_lanczos``。

本模块补齐此前缺失的一环：``pyqcu/torch/tools/_laplacian.py`` 已给出
``matvec`` 级适配器，``tr_lanczos`` 已给出 Krylov 底座，但**没有任何 API**
把两者接成"给我 n_conv 个最低本征对"的可用入口（QUDA 侧的对应物是
``eigensolveQuda``）。这里就提供那个入口。

## 与 QUDA ``eigensolveQuda`` / ``QudaEigParam`` 的字段对应

``QudaEigParam``（``include/quda.h:474-644``）里与本函数相关的字段：

===============  ==========================  =================================
QUDA 字段        本函数参数                  说明
===============  ==========================  =================================
``n_conv``       ``n_conv``                  要几个**已收敛**的本征对
``n_kr``         ``ncv``                     Krylov 空间大小（单向量轨迹）
``tol``          ``tol``                    相对残差容差
``spectrum``     ``spectrum``               ``QUDA_SPECTRUM_SR_EIG``/``LR_EIG``
``invert_param`` ``backend``/``gauge``/``boundary_phase``
                                             决定算符；这里是 Laplacian 专用
===============  ==========================  =================================

``eig_type``（TRLM/BLKTRLM/TRLM3D/IRAM）在本函数里固定为 **单向量
thick-restart Lanczos**（等价于 QUDA 的 ``QUDA_EIG_TR_LANCZOS``，非 block）；
退化簇的重数由显式 deflation 逐个解锁（见下）。``use_poly_acc``/``a_min``/
``a_max``（Chebyshev 多项式加速）、``max_restarts``、``qr_tol``、
``require_convergence``、``preserve_deflation``、``use_dagger``/``use_norm_op``/
``use_pc`` 均**未实现**，且这里的“未实现”是有意边界：

- ``max_restarts`` 由 ``max_iter``（每次 Lanczos 的 matvec 上限）承担；
  thick-restart 由 ``tr_lanczos`` 自己的 ``ncv``/deflation 完成。
- ``qr_tol`` 不适用：本实现不做 QR 迭代（单向量 Lanczos + 显式 deflation）。
- ``use_pc``/``use_poly_acc``/``a_min``/``a_max``：Chebyshev 加速需要一个
  **谱切割点**（把不需要的谱段映射到 [-1,1]、目标段放到区间外）；公开 API
  只有谱上下界，没有切割点语义，强行实现会变成“参数看起来生效、实际
  只缩放起点”的假加速，因此不提供。
- ``spectrum`` 的 QUDA 别名：``SR/LR/SM/LM`` 已支持（SM/LM 按 PSD 规范
  Laplacian 映射到 lowest/highest）；``LI/SI`` 在实谱上退化，显式拒绝。

## 为什么默认 ``atol`` 非 None —— 零模算符

周期边界 3D Laplacian 的最低本征值**精确为 0**（本征向量是常数色向量）。
``tr_lanczos`` 的纯相对判据是 ``tol·max(|θ|, 1e-30)``，在 λ=0 处退化到
``tol·1e-30 ≈ 1e-38``：要么跑满 ``max_iter``（θ 其实已精确），要么"收敛"
但 λ 带 O(eps) 符号噪声（物理上应 ≥ 0）——**调用方无法预知落在哪一侧**
（两次独立实测见 ``skills/pyqcu-solver/SKILL.md`` 的"tr_lanczos 的零模判据"节）。

Laplacian 里零模是常态而非例外（周期边界），所以本函数**默认
``atol=1e-8``**，把判据变成 ``max(tol·|λ|, atol)``，直接消除这个不确定性。
传 ``atol=None`` 会退回纯相对判据并发出 ``RuntimeWarning``——只有在你明确
知道谱里没有 0 本征值时才该这么做。

## 退化：单向量 Lanczos 只解析"不同"的本征值

单向量 Lanczos 在精确算术下每个不同本征值只给一个向量。周期 4³ Laplacian 的
前三个本征值按重数是 ``0, 2, 2``（第二个值 6 重简并），裸 ``tr_lanczos(k=3)``
给出的却是 ``0, 2, 4``——第三个槽被下一个**不同的**值填掉，重数信息丢了。
QUDA 用 block Lanczos（BLKTRLM/TRLM3D）解决；这里用**显式 deflation**：

    A_j = A + σ·Σ_{i<j} u_i u_i†

把已找到的方向整体抬高 σ（σ 由一次次幂迭代估的 ``|λ|_max`` 自动取定，
``σ = 4·|λ|_max + 1`` 对谱宽恒有 σ > λ_max − λ_min），于是 A_j 的最低本征值
就是下一个待求值（含重数）。每次都是新的随机起点跑一个新 Lanczos，互不干扰。

## MPI

**归约口径不一致，这是本模块必须显式处理的地方。** ``tr_lanczos`` 里：

- ``beta = tools.norm(w)``（``_lanczos.py:110``）与 ``v0`` 的归一化
  （``:53``）、真残差核验（``:129``）走 ``pyqcu.tools.norm``，那是**全局**
  MPI Allreduce（``pyqcu/torch/tools/_linalg.py:102-110``）；
- 但 H 矩阵的列 ``col_all = _torch.matmul(Vm, Av...)``（``:101``、``:177``）
  与重正交化系数 ``_torch.vdot(u, w)``（``:108``）、
  ``H[0][0] = _torch.vdot(...)``（``:56``）走的是 **本地** torch 内积。

也就是说 ``_lanczos.py`` 把"本地投影矩阵 + 全局 beta"混在一起。这个组合在
**真正做域分解**（每 rank 只持有一部分格点）时是错的：H 会被算成全局内积的
一个 rank 的部分和（≈ 真值的 1/N），而 beta 仍是全局量，两者不成比例。
r>1 的 rank 上 ``_torch.randn_like`` 的 breakdown 注入还会让各 rank 的基
分叉。**这不是本模块能修的**（``_lanczos.py`` 属禁改文件）。

因此本模块用 ``mpi_mode`` 显式限定多 rank 语义：

``mpi_mode="auto"``（默认）
    单 rank：什么都不做。多 rank：走 **replicated 模式**——在读法上把
    ``pyqcu.tools.norm``/``vdot`` 的归约临时降为本地（方法见下），于是每个
    rank 独立地在自己持有**整格副本**上跑完同一套计算，结果与单 rank 逐位
    相同、并且各 rank 一致。前提：**每个 rank 都持有完整格点**（这是
    ``reference`` 后端唯一正确的用法，见上）。

``mpi_mode="replicated"``
    显式要求 replicated 模式（即使 size==1 也无害）。

``mpi_mode="strict"``
    不动归约。只有在你确信自己在单 rank 上跑时才该用它；``size > 1`` 时
    发出 ``RuntimeWarning``——按上面的分析，域分解下结果是**不可信**的。

replicated 模式的实现：往 ``pyqcu.torch.tools._mpi_roll`` 的上下文栈压一个
``process_grid=(1,1,1,1)``、communicator 大小 1 的局部上下文。
``_linalg._communicator()`` 优先取该上下文的 comm（``_linalg.py:15-26``），
于是 ``tools.norm``/``tools.vdot`` 的 Allreduce 退化成恒等拷贝，全部归约都
变成 rank 本地——与 ``_lanczos.py`` 里本来就本地的 ``torch.matmul`` 口径一致。

**域分解（每 rank 只持一部分格点）当前不支持**：``lat_size`` 由
``x.shape`` 决定，``laplacian_matvec`` 的 ``cuda``/``kupl`` 后端虽然
``LatticeLaplacian::run_mpi``（``cpp/cuda/qcu/include/lattice_laplacian.h:11``）
自带 ``MPI_Sendrecv`` halo，但 ``_lanczos.py`` 的局部投影会让 H 错。
多 rank 的实测数字见 ``skills/pyqcu-solver/SKILL.md``。

**replicated 模式下调用方的内积口径也要跟着变。** 归约被降为本地之后，
"物理内积"就是 rank 本地的 ``torch.vdot``；调用方若再拿 ``pyqcu.tools.vdot``
（全局 Allreduce）去算 ``⟨v_i, v_j⟩``，会把 size 份整格副本重复累加，对角元
直接变成 ``size`` 而不是 1。``info["mpi_local_reductions"]`` 就是给调用方用的
开关：``True`` 时请用本地内积，``False`` 时用 ``pyqcu.tools.vdot``。

replicated 模式还要求各 rank 的起点逐位相同，所以 ``seed=None`` 会被钉到
``_DEFAULT_MPI_SEED``；显式传 ``v0`` 时请自行保证各 rank 的 ``v0`` 一致。
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 裸 torch 的刻意例外（本库一般要求用 `import pyqcu.cann as _torch` 以兼容 NPU 复数）：
#   - `torch.Generator` / `randn(..., generator=...)` 用于**可复现的固定起点**，
#     而 `pyqcu.cann.randn` 的签名（pyqcu/cann/__init__.py:254）不接受 generator。
#   - 生成一律在 CPU 上完成再 `.to(device)`，所以不触碰 NPU 的复数分解路径，
#     也不违反"复数张量不得直接建在 NPU 上"的约束。
import torch

import pyqcu.cann as _torch
from pyqcu import tools

from ._lanczos import tr_lanczos
from ..tools._laplacian import laplacian_matvec

__all__ = ["laplacian_eigenpairs"]


_LOWEST_ALIASES = ("lowest", "smallest", "sr", "smallest_real",
                   "quda_spectrum_sr_eig", "sm", "smallest_magnitude",
                   "quda_spectrum_sm_eig")
_HIGHEST_ALIASES = ("highest", "largest", "lr", "largest_real",
                    "quda_spectrum_lr_eig", "lm", "largest_magnitude",
                    "quda_spectrum_lm_eig")
_IMAGINARY_ALIASES = ("li", "si", "largest_imaginary", "smallest_imaginary",
                      "quda_spectrum_li_eig", "quda_spectrum_si_eig")
_MPI_MODES = ("auto", "replicated", "strict")
# 多 rank 下必须让所有 rank 用同一条起点，否则各 rank 的 Ritz 轨迹分叉。
_DEFAULT_MPI_SEED = 20261202


class _LocalReductionComm:
    """大小 1 的 communicator：Allreduce 退化为恒等拷贝。

    只用来把 ``pyqcu.tools.norm``/``vdot`` 的归约临时降为 rank 本地，
    让 ``tr_lanczos`` 的"本地 H + 全局 beta"口径在 replicated 模式下自洽。
    """

    @staticmethod
    def Get_size() -> int:
        return 1

    @staticmethod
    def Get_rank() -> int:
        return 0

    @staticmethod
    def Allreduce(sendbuf=None, recvbuf=None, op=None) -> None:
        if recvbuf is not None and sendbuf is not None:
            recvbuf[...] = sendbuf


def _mpi_size() -> int:
    try:
        from mpi4py import MPI
    except Exception:                     # pragma: no cover - 无 mpi4py 的单机
        return 1
    try:
        return int(MPI.COMM_WORLD.Get_size())
    except Exception:                     # pragma: no cover
        return 1


@contextmanager
def _reduction_scope(mpi_mode: str, verbose: bool):
    """把 ``tools.norm``/``tools.vdot`` 的归约口径按 ``mpi_mode`` 设定好。"""
    from pyqcu.torch.tools import _mpi_roll

    size = _mpi_size()
    if mpi_mode == "strict":
        if size > 1:
            warnings.warn(
                "PYQCU::SOLVER::LAPLACIENEIGEN: mpi_mode='strict' 且 size>1。"
                "tr_lanczos 的 H 矩阵列走本地 torch 内积、beta 走全局 tools.norm，"
                "域分解下这对组合不成比例；除非每个 rank 都持整格副本否则结果不可信。",
                RuntimeWarning, stacklevel=3)
        yield {"mpi_mode": "strict", "mpi_size": size, "local_reductions": False}
        return

    if size <= 1:
        yield {"mpi_mode": "single", "mpi_size": size, "local_reductions": False}
        return

    # size > 1 且要求 replicated：真正做域分解的上下文下拒绝静默出错。
    active = _mpi_roll.current_context()
    if active is not None and getattr(active, "distributed", False):
        raise NotImplementedError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
            "检测到活动的分布式（域分解）roll 上下文。tr_lanczos 的投影矩阵列用本地 "
            "torch 内积、beta 用全局 MPI 范数，域分解下不成立，本模块无法在不改 "
            "_lanczos.py 的前提下修好。请用 mpi_mode='strict' 自行承担，"
            "或每个 rank 持整格副本并去掉该上下文。")

    if verbose:
        print("PYQCU::SOLVER::LAPLACIENEIGEN:\n "
              f"replicated 模式：size={size}，归约降为 rank 本地，"
              "要求每个 rank 持完整格点。")
    with _mpi_roll.distributed_roll(comm=_LocalReductionComm(),
                                   process_grid=(1, 1, 1, 1)):
        yield {"mpi_mode": "replicated", "mpi_size": size, "local_reductions": True}



def _normalize_spectrum(spectrum: str) -> str:
    token = str(spectrum).strip().lower().replace("-", "_").replace(" ", "_")
    if token in _LOWEST_ALIASES:
        return "lowest"
    if token in _HIGHEST_ALIASES:
        return "highest"
    if token in _IMAGINARY_ALIASES:
        # QUDA's LI/SI select by the imaginary part.  The gauge Laplacian is
        # Hermitian with a real spectrum, so every eigenvector has imaginary
        # part exactly zero and the two selectors are degenerate; returning a
        # real extremum under an imaginary-part name would silently redefine
        # the request.
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
            f"spectrum={spectrum!r}（QUDA LI/SI）不适用于实谱："
            "gauge Laplacian 是 Hermitian 且本征值全为实数，所有本征向量的"
            "虚部恒为 0，LI/SI 选择器退化。请用 'lowest'/'highest'。"
            "（SM/LM 已按 PSD 规范 Laplacian 映射到 lowest/highest。）")
    raise ValueError(
        "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
        f"spectrum={spectrum!r} 不支持；支持 'lowest'/'highest' 及其别名 "
        "SR/LR/SM/LM；QUDA 的 LI/SI 在实谱上退化，显式拒绝")


def _resolve_field(lattice: Any, dtype: Any, device: Any, seed: Optional[int]):
    """把 ``lattice`` 规范成 ``[3, Lx, Ly, Lz]`` 形状的随机起点。"""
    if lattice is None:
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n lattice 或 v0 必须给一个（定义算符作用域）")
    if isinstance(lattice, (int,)):
        extents = (3, int(lattice), int(lattice), int(lattice))
    else:
        extents = tuple(int(item) for item in lattice)
        if len(extents) == 3:
            extents = (3,) + extents
        elif len(extents) != 4:
            raise ValueError(
                "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
                f"lattice 必须是 int / [Lx,Ly,Lz] / [3,Lx,Ly,Lz]，收到 {tuple(lattice)}")
    if extents[0] != 3:
        raise ValueError(
            f"PYQCU::SOLVER::LAPLACIENEIGEN:\n 色维必须是 3，收到 {extents[0]}")
    out_dtype = _torch.complex128 if dtype is None else dtype
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
    # 在 CPU 上生成（只在 seed 明确时用显式 generator，cann.randn 不支持该参数），
    # 再搬到目标设备，保证 cuda/npu 后端也能拿到同一条起点。
    field = torch.randn(tuple(extents), dtype=out_dtype, generator=generator)
    if device is not None:
        field = field.to(device)
    return field


def _spectral_norm_estimate(matvec, v0, n_iter: int = 24) -> float:
    """幂迭代估 ``|λ|_max``（只需量级，给 deflation 的 σ 定上界）。"""
    v = v0 / tools.norm(v0)
    estimate = 0.0
    for _ in range(max(1, n_iter)):
        w = matvec(v)
        norm_w = tools.norm(w)
        if norm_w == 0.0:
            return estimate
        v = w / norm_w
        estimate = norm_w
    return float(estimate)


def _plain_lanczos_lowest(matvec, v0, *, max_iter: int, tol: float,
                          atol: Optional[float], verbose: bool = False):
    """单向量三项递推 Lanczos，只求最低本征对（无全重正交、无重启）。

    为 CPU 大格点本征生成而加。``tr_lanczos`` 每步做 O(ncv) 次全重正交，
    c128 复数 matmul 在 Kunpeng/torch 1.12.1 上实测 6-8 s/步（L64、j≈50），
    300 步不可接受。三项递推每步只有一次 matvec 和常数次向量运算
    （~0.5 s/步），代价是基向量逐渐失去正交性（出现 ghost Ritz 值）——
    对**最低**本征对的影响由末尾的直接真残差核验兜底：候选 Ritz 向量必须
    通过 ``matvec(vec) - lam*vec`` 的独立核验才会被接受。

    仅用于 ``n_conv == 1``；多本征对/重数仍走 ``tr_lanczos``。
    """
    if v0 is None:
        raise ValueError("PYQCU::SOLVER::PLAINLANCZOS:\n v0 is required")
    norm = tools.norm
    v = v0 / norm(v0)
    basis: List[Any] = [v]
    alphas: List[float] = []
    betas: List[float] = []
    n_mv = 1

    def _ritz():
        # torch.linalg.eigh on the tridiagonal Hessenberg: the same LAPACK
        # path `tr_lanczos._ritz` already uses, so no new dependency.  (Do not
        # use numpy.linalg.eigh here: it measured unusably slow in this
        # Kunpeng venv — a 400x400 real symmetric matrix did not return within
        # two minutes, which was the growing per-step cost of the eigensolve.)
        m = len(alphas)
        matrix = torch.zeros((m, m), dtype=torch.float64)
        for i in range(m):
            matrix[i, i] = float(alphas[i])
            if i + 1 < m:
                matrix[i, i + 1] = float(betas[i])
                matrix[i + 1, i] = float(betas[i])
        theta, vectors = torch.linalg.eigh(matrix)
        return float(theta[0]), vectors[:, :1].cpu().numpy()

    def _combine(vectors) -> Any:
        coeff = vectors[:, 0]
        out = basis[0] * float(coeff[0])
        for i in range(1, len(alphas)):
            out = out + float(coeff[i]) * basis[i]
        return out

    def _threshold(lam: float, factor: float) -> float:
        rel = factor * tol * max(abs(lam), 1e-30)
        return rel if atol is None else max(rel, float(atol))

    for j in range(int(max_iter)):
        w = matvec(basis[-1])
        n_mv += 1
        alpha = float(_torch.vdot(basis[-1], w).real)
        alphas.append(alpha)
        w = w - alpha * basis[-1]
        if j > 0:
            w = w - betas[-1] * basis[-2]
        beta = float(norm(w))
        betas.append(beta)
        if beta < 1e-14:
            break
        basis.append(w / beta)
        if (j + 1) % 10 == 0 and len(alphas) >= 5:
            lam, vectors = _ritz()
            estimate = abs(beta * float(vectors[-1, 0]))
            if verbose and ((j + 1) % 50 == 0 or estimate <= _threshold(lam, 1.0)):
                print(f"PYQCU::SOLVER::PLAINLANCZOS:\n mv={n_mv} "
                      f"lambda={lam:.12e} est_res={estimate:.3e}", flush=True)
            if estimate <= _threshold(lam, 1.0):
                vec = _combine(vectors)
                true_res = float(norm(matvec(vec) - lam * vec))
                n_mv += 1
                if true_res <= _threshold(lam, 100.0):
                    return ([lam], [vec],
                            {"matvecs": n_mv, "iterations": j + 2})
    if not alphas:
        raise RuntimeError("PYQCU::SOLVER::PLAINLANCZOS:\n no Lanczos steps ran")
    lam, vectors = _ritz()
    vec = _combine(vectors)
    return ([lam], [vec], {"matvecs": n_mv + 1, "iterations": len(alphas)})


def laplacian_eigenpairs(
    *,
    n_conv: int = 1,
    ncv: int = 32,
    tol: float = 1e-8,
    atol: Optional[float] = 1e-8,
    spectrum: str = "lowest",
    boundary_phase: Optional[Sequence[float]] = None,
    backend: str = "reference",
    gauge=None,
    device=None,
    dtype=None,
    lattice=None,
    v0=None,
    seed: Optional[int] = None,
    max_iter: int = 400,
    deflation_shift: Optional[float] = None,
    mpi_mode: str = "auto",
    verbose: bool = True,
    method: str = "tr_lanczos",
) -> Tuple[List[float], List[Any], Dict[str, Any]]:
    """求 3D Laplacian 的 ``n_conv`` 个最低（或最高）本征对。

    这是 ``eigensolveQuda`` 在 PyQCU 侧的对应入口：算符固定是 3D
    色空间 Laplacian（``6x − Σ_μ(正向+反向 hop)``），其余参数对齐
    ``QudaEigParam`` 的 ``n_conv``/``n_kr``/``tol``/``spectrum``。

    Args:
        n_conv: 要几个已收敛的本征对（QUDA ``QudaEigParam.n_conv``）。
        ncv: Krylov 空间大小（QUDA ``n_kr``）。每次单向量 Lanczos 用它；
            需 ``>= 4``（``tr_lanczos`` 要求 ``ncv >= 2k+2``，这里 ``k=1``）。
            退化簇较重时建议 ``ncv >= 2*n_conv + 2``。
        tol: 相对残差容差，判据 ``max(tol·|λ|, atol)``。
        atol: 绝对残差容差。**默认 1e-8，不是 None。** 理由见模块 docstring：
            Laplacian 在周期边界下 λ_min 精确为 0，纯相对判据
            ``tol·max(|λ|,1e-30)`` 在 λ=0 处退化到 ~1e-38，会让求解器要么
            跑满 ``max_iter``、要么返回带 O(eps) 符号噪声的 λ。传 ``None``
            会恢复旧行为并发出 ``RuntimeWarning``（只有谱里确实没有 0 本征值
            时才安全）。
        spectrum: ``"lowest"``（默认；别名 ``"smallest"``/``"sr"``）或
            ``"highest"``（别名 ``"largest"``/``"lr"``）。``"highest"`` 通过
            求解 ``-A`` 的最低谱再取负实现，不额外引入近似。
        boundary_phase: 4 方向边界相位 ``[px,py,pz,pt]``，``+1`` 周期 /
            ``-1`` 反周期。**仅 ``backend="reference"`` 支持**（原生 kernel
            是纯周期的，见 ``_laplacian.py``）；时间分量不参与 3D 算符。
        backend: ``"reference"``（默认）/ ``"cuda"`` / ``"kupl"``。
        gauge: 原生后端需要的规范场 ``[3,3,3,Lx,Ly,Lz]``。
        device: 输出设备，默认跟随起点。
        dtype: 场 dtype；``lattice`` 给定时默认 ``complex128``。
        lattice: 用来构造随机起点：``int``、``[Lx,Ly,Lz]`` 或 ``[3,Lx,Ly,Lz]``。
            与 ``v0`` 二选一。
        v0: 显式起点（形状即算符作用域）。给了就忽略 ``lattice``。
        seed: 构造随机起点用的种子（可复现）。
        max_iter: 每次 Lanczos 的 matvec 上限（QUDA ``max_restarts`` 的粗对应）。
        deflation_shift: deflation 的抬高量 σ；默认 ``4·|λ|_max + 1``
            （``|λ|_max`` 由 24 次幂迭代估）。显式给值时不再估谱范数。
        mpi_mode: ``"auto"``（默认）/ ``"replicated"`` / ``"strict"``，见模块
            docstring 的 MPI 一节。多 rank + replicated 模式下所有 rank 必须
            看到同一条起点，因此 ``seed=None`` 会被钉到
            ``_DEFAULT_MPI_SEED``。
        verbose: 透传给 ``tr_lanczos``（并额外打印每对本征对的进度）。

    Returns:
        ``(evals, evecs, info)``：

        - ``evals``: ``list[float]``，按 ``spectrum`` 排序（``lowest`` 升序、
          ``highest`` 降序）。
        - ``evecs``: ``list[Tensor]``，与算符作用域同形状，全局范数为 1，
          且满足 ``<v_i, v_j> = δ_ij``（对已有向量做 Gram–Schmidt +
          重归一化）。
        - ``info``: dict。主键沿用本库 ``SolveResult``（``pyqcu/api/models.py:134``）
          的 snake_case 风格：

          - ``converged`` (bool)：所有本征对真残差都过闸门。
          - ``iterations`` (int)：累计 matvec 次数（含 deflation 的幂迭代）。
          - ``true_residuals`` (list[float])：每对的 ``‖Av − λv‖``。
          - ``status`` (str)：``"converged"`` / ``"not_converged"``。
          - ``orthonormality_error`` (float)：``max|⟨v_i,v_j⟩ − δ_ij|``。
          - 以及 ``spectrum``/``backend``/``n_conv``/``ncv``/``tol``/``atol``/
            ``deflation_shift``/``matvecs_lanczos``/``max_iter``。

          **兼容别名**：任务口径要求的 ``Converged``/``Iterations``/
          ``TrueResiduals`` 三个驼峰键同时存在，值与 snake_case 主键逐位相同。

    Raises:
        ValueError: 参数非法（``n_conv < 1``、``ncv`` 太小、未知 ``spectrum``、
            既无 ``v0`` 也无 ``lattice`` 等）。

    Notes:
        单向量 Lanczos 在精确算术下每个**不同**本征值只给一个向量；本函数靠
        ``A + σ·Σ u_i u_i†`` 的显式 deflation 逐个解锁重数。见模块 docstring。
    """
    if int(n_conv) < 1:
        raise ValueError("PYQCU::SOLVER::LAPLACIENEIGEN:\n n_conv 必须 >= 1")
    n_conv = int(n_conv)
    if int(ncv) < 4:
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n ncv 必须 >= 4（tr_lanczos: ncv >= 2k+2, k=1）")
    if v0 is None and lattice is None:
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n lattice 或 v0 必须给一个")
    if atol is None:
        warnings.warn(
            "PYQCU::SOLVER::LAPLACIENEIGEN: atol=None 恢复纯相对判据；"
            "Laplacian 的零模（周期边界 λ_min = 0）在该判据下可能跑满 max_iter "
            "或返回带 O(eps) 符号噪声的本征值。除明确知道谱里没有 0 本征值外请传 atol。",
            RuntimeWarning,
            stacklevel=2,
        )

    method_token = str(method).strip().lower()
    if method_token not in ("tr_lanczos", "plain"):
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
            f"method={method!r} 不支持；只支持 'tr_lanczos' / 'plain'")
    if method_token == "plain" and int(n_conv) != 1:
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
            "method='plain' 只实现 n_conv == 1（三项递推不带 deflation 基）")
    mpi_mode_token = str(mpi_mode).strip().lower()
    if mpi_mode_token not in _MPI_MODES:
        raise ValueError(
            "PYQCU::SOLVER::LAPLACIENEIGEN:\n "
            f"mpi_mode={mpi_mode!r} 不支持；只支持 {list(_MPI_MODES)}")
    if mpi_mode_token == "auto":
        mpi_mode_token = "replicated" if _mpi_size() > 1 else "strict"
    if seed is None and _mpi_size() > 1:
        seed = _DEFAULT_MPI_SEED      # 各 rank 必须共用同一条起点

    spectrum_token = _normalize_spectrum(spectrum)
    sign = 1.0 if spectrum_token == "lowest" else -1.0

    # ---- 起点 ----
    start = v0 if v0 is not None else _resolve_field(lattice, dtype, device, seed)
    if dtype is not None and start.dtype != dtype:
        start = start.to(dtype)
    if device is not None and getattr(start, "device", None) != device:
        start = start.to(device)

    counters = {"matvecs": 0, "lanczos": 0}

    session = None
    if str(backend) != "reference":
        from pyqcu.torch.tools._laplacian import laplacian_matvec_session
        session = laplacian_matvec_session(
            start, backend=backend, gauge=gauge, device=device, dtype=None)

    def base_matvec(x):
        counters["matvecs"] += 1
        out = (session.matvec(x) if session is not None else
               laplacian_matvec(
                   x,
                   backend=backend,
                   gauge=gauge,
                   boundary_phase=boundary_phase,
                   device=device,
                   dtype=None,
               ))
        return out if sign > 0.0 else -out

    with _reduction_scope(mpi_mode_token, verbose) as reduction:
        # ---- deflation 的 σ ----
        if n_conv > 1:
            if deflation_shift is not None:
                sigma = float(deflation_shift)
            else:
                estimate = _spectral_norm_estimate(base_matvec, start)
                sigma = 4.0 * abs(estimate) + 1.0
        else:
            sigma = 0.0

        kept: List[Any] = []
        evals: List[float] = []

        def deflated_matvec(x):
            out = base_matvec(x)
            if kept:
                # A + σ·Σ|u><u|：厄米，已找到的方向整体抬高 σ。
                for u in kept:
                    out = out + sigma * tools.vdot(u, x) * u
            return out

        def orthonormalize(x):
            y = x
            for _ in range(2):
                for u in kept:
                    y = y - tools.vdot(u, y) * u
            return y / tools.norm(y)

        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(int(seed) + 977)

        for index in range(n_conv):
            if index == 0:
                start_i = start
            else:
                start_i = torch.randn(tuple(start.shape), dtype=start.dtype,
                                      generator=generator)
                if start.device.type != "cpu":
                    start_i = start_i.to(start.device)
                start_i = orthonormalize(start_i)
            counters["lanczos"] += 1
            if method_token == "plain":
                theta, ritz, _plain_info = _plain_lanczos_lowest(
                    deflated_matvec, start_i, max_iter=int(max_iter),
                    tol=float(tol), atol=atol, verbose=verbose)
            else:
                theta, ritz = tr_lanczos(
                    matvec=deflated_matvec,
                    v0=start_i,
                    ncv=int(ncv),
                    k=1,
                    tol=float(tol),
                    max_iter=int(max_iter),
                    verbose=verbose,
                    atol=atol,
                )
            lam = float(theta[0])
            vec = orthonormalize(ritz[0])
            kept.append(vec)
            evals.append(-lam if sign < 0.0 else lam)
            if verbose:
                print(f"PYQCU::SOLVER::LAPLACIENEIGEN:\n pair {index + 1}/{n_conv} "
                      f"lambda={evals[-1]:.12e} matvecs={counters['matvecs']}")

        # 最终口径：按请求的谱顺序排序（同时把 evec 一起排）
        order = sorted(range(len(evals)), key=lambda i: evals[i],
                       reverse=(spectrum_token == "highest"))
        evals = [evals[i] for i in order]
        evecs = [kept[i] for i in order]

        # ---- 真残差 / 正交归一 ----
        true_residuals: List[float] = []
        for lam, vec in zip(evals, evecs):
            residual = (session.matvec(vec) if session is not None else
                        laplacian_matvec(
                            vec, backend=backend, gauge=gauge,
                            boundary_phase=boundary_phase,
                            device=device, dtype=None)) - lam * vec
            counters["matvecs"] += 1
            true_residuals.append(float(tools.norm(residual)))

        ortho_error = 0.0
        for i in range(len(evecs)):
            for j in range(len(evecs)):
                overlap = abs(complex(tools.vdot(evecs[i], evecs[j])))
                target = 1.0 if i == j else 0.0
                ortho_error = max(ortho_error, abs(overlap - target))

    if session is not None:
        session.close()

    def gate(lam: float) -> float:
        relative = float(tol) * max(abs(lam), 1e-30)
        return relative if atol is None else max(relative, float(atol))

    converged = all(res <= gate(lam) for res, lam in zip(true_residuals, evals))

    info: Dict[str, Any] = {
        "converged": bool(converged),
        "iterations": int(counters["matvecs"]),
        "true_residuals": true_residuals,
        "status": "converged" if converged else "not_converged",
        "orthonormality_error": float(ortho_error),
        "spectrum": spectrum_token,
        "backend": str(backend),
        "n_conv": n_conv,
        "ncv": int(ncv),
        "tol": float(tol),
        "atol": None if atol is None else float(atol),
        "deflation_shift": float(sigma),
        "matvecs_lanczos": int(counters["matvecs"]),
        "max_iter": int(max_iter),
        "mpi_mode": reduction["mpi_mode"],
        "mpi_size": int(reduction["mpi_size"]),
        "mpi_local_reductions": bool(reduction["local_reductions"]),
    }
    # 任务口径要求的驼峰别名：与 snake_case 主键逐位相同
    info["Converged"] = info["converged"]
    info["Iterations"] = info["iterations"]
    info["TrueResiduals"] = list(info["true_residuals"])
    return evals, evecs, info
