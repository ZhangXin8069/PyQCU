"""块 Krylov 求解器：``block_bicgstab``（真块 BiCGStab + 保守的块内积锁定路径）。

本模块是 ``pyqcu/torch/tools/_multigrid.py:417`` ``_bistabcg_batch``（批内独立：
``_vdot_batch`` 对角内积 ``einsum("Bk,Bk->B")``、逐 RHS 系数 ``ones([B])``、
联合停机 ``.all()``）的**块 Krylov 升级版**，只新增不替换：旧实现保留作对照，
本轮**没有任何调用点被切换**（唯一真实调用点仍是 ``_multigrid.py:611`` 的
``give_null_vecs_mt`` 逆迭代分支，唯一生产入口 ``pyqcu/cuda/_multi_gpu.py:173-179``）。

与 QUDA 的对应关系
------------------
QUDA 的真块 BiCGStab 在 ``lib/inv_bicgstab_quda.cpp:80``
（``BiCGstab::operator()(cvector_ref<ColorSpinorField>&, ...)``），内部走块 BLAS
``blas::norm2(b)``（``:85``）与 ``blas::xmyNorm(b, r)``（``:122``），一次 kernel
处理 N 个场。``block_vdot``（``pyqcu/torch/tools/_linalg.py:158``）是同一语义的
torch 侧底座：一次集合通信给出完整 ``[B, B]`` Gram。

两种路径（``variant``）
-----------------------
``variant="block"``（默认，**真块 Krylov**）
    块 BiCGStab 的矩阵系数形式。所有标量系数升级为 ``[a, a]`` 矩阵（``a`` = 当前
    活跃右端项数），标量除法升级为 ``[a, a]`` 小系统求解；搜索方向块
    ``P = [p_1, ..., p_a]``、校正方向块 ``S``、``V = A P``、``T = A S`` 都是**向量块**::

        R_0 = B - A X_0,   R~ = R_0                     # 影子块固定
        rho_k   = R~^H R_k                              # [a,a] Gram（block_vdot）
        beta_k  = rho_{k-1}^{-1} rho_k alpha_{k-1} omega_{k-1}^{-1}
        P_k     = R_k + (P_{k-1} - V_{k-1} omega_{k-1}) beta_k
        V_k     = A P_k                                 # 单次批量 matvec
        alpha_k = (R~^H V_k)^{-1} rho_k                 # [a,a] 小系统
        S_k     = R_k - V_k alpha_k
        T_k     = A S_k                                 # 单次批量 matvec
        omega_k = (T_k^H T_k)^{-1} (T_k^H S_k)          # [a,a] 块最小二乘
        X_{k+1} = X_k + P_k alpha_k + S_k omega_k
        R_{k+1} = S_k - T_k omega_k

    ``a = 1`` 时逐项还原为点 BiCGStab（``rho/rho_prev``、``alpha/omega``、
    ``<t,s>/<t,t>``），所以 B=1 与 ``_bistabcg_batch`` 走同一条数值轨迹（V1）。

``variant="diagonal"``（**不是**真块 Krylov，保守路径）
    保留逐 RHS 系数，只把内积从 ``einsum("Bk,Bk->B")`` 换成 ``block_vdot`` 的 Gram
    对角 + 收敛锁定。迭代轨迹与"B 次独立单源 BiCGStab"**逐位相同**（V2 用来验证
    这一点），收益只有集合通信次数（B 次内积 → 1 次）和锁定省下的空转。这是
    任务书 A.2 的"保守路径"，明确标注**不是块 Krylov**。

块的耦合从哪里来
----------------
不是"一次批量 matvec 处理 B 个向量"（那只是发射摊销），而是 ``rho``、``R~^H V``、
``T^H T``、``T^H S`` 这四个 **``[a, a]`` Gram** 进入递推：``beta/alpha/omega`` 是
矩阵，``x_i`` 的更新含有其它右端项的方向。这是块 Krylov 与批内独立的分界线。

块正交化的落点（必要步骤，不是装饰）
------------------------------------
1. ``omega`` 一步用 **Hermitian Gram 的 Cholesky** 求解：``T^H T = R^H R`` 的 ``R``
   就是 ``T`` 块 QR 的上三角因子，``omega = R^{-1}(R^{-H} T^H S)``。这等价于把
   ``S`` 对 ``T`` 张成的块空间做正交投影（``T^H R_{k+1} = 0``），是块最小二乘。
2. 秩亏（两右端项线性相关、或某列已收敛到机器精度）时 Cholesky/LU 失败，降级到
   **截断 SVD 伪逆**（相对阈值 ``rcond``）——等价于对块方向做 deflation，而不是
   让 ``1/0`` 把整块污染成 NaN。
3. **不做**显式块 MGS 正交化整个活跃块：那会把 ``a`` 个右端项混合成新的正交基，
   "逐 RHS 收敛锁定"（冻结某个 ``b_i`` 的 ``x_i``）就失去定义了。块间条件数由
   ``rho`` 的 off-diagonal 反映，秩亏由第 2 条兜住。

收敛锁定（convergence locking）
-------------------------------
每轮开头用同一个打包 Gram 同时拿到 ``rho`` 与各 RHS 残差范数（1 次 Allreduce）；
已满足判据的右端项立刻从**活跃集**摘除，其 ``x_i`` 从此不再更新，后续
``[a, a]`` 小系统只在剩余活跃列上求解、批量 matvec 也只跑活跃块。这是标准的
active-set 块 Krylov。``lock=False`` 退化为联合停机（与 ``_bistabcg_batch``
语义一致），用于对照实验（V3）。

集合通信
--------
每轮 3 次 ``block_vdot`` → **3 次 Allreduce，与 B 无关**（O(1) in B）：
``(R~^H R, R^H R)`` 打包一次、``R~^H V`` 一次、``(T^H S, T^H T)`` 打包一次。
朴素逐对标量实现要 ``3*B^2`` 次（B=4 时 48 次），旧单源路径要 ``5*B`` 次
（B=4 时 20 次）。末轮真残差复核再加 1 次。

约定
----
* 库内不 ``import torch``，统一 ``import pyqcu.cann as _torch``（NPU 复数兼容层）；
  ``pyqcu.cann`` 尚未包装的算子（``cat``/``where``/SVD/三角回代等）走
  ``_torch.torch``，与 ``pyqcu/torch/tools/_linalg.py`` 的既有写法一致。
* **已导出**（2026-12-02）：``pyqcu.torch.solver.__all__`` 与 ``pyqcu.solver.__all__``
  都按字典序导出 ``block_bicgstab``。后端无关的门面是
  ``pyqcu/solver/_mrhs.py`` 的 ``solve_mrhs``（backend 能力门禁 + 独立真残差）。
* **MPI**：所有标量都走 ``block_vdot``（单次 Allreduce 的全局 Gram），本模块
  **没有任何** rank 局部内积，所以多 rank 下各 rank 的系数、活跃集与判停逐位一致。
  与 ``_bistabcg_batch``（rank 局部标量）的根本区别就在这里。2 rank 实测
  ALL PASS：``OMP_NUM_THREADS=1 prterun -n 2 python3
  data/tmp/quda-pyqcu/test_block_krylov.py``。
* **已知算法限制**：``variant="block"`` 在宽谱（cond=1e4）上不收敛（800 轮后
  真残差 0.43）。块 BiCGStab 无残差极小化性质，块 ``omega`` 步失效是**算法
  性质**，不是 bug。生产默认仍是 ``variant="diagonal"``。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pyqcu.cann as _torch
from pyqcu.torch.tools._linalg import block_vdot

__all__ = ["block_bicgstab"]

_TAG = "PYQCU::SOLVER::BLOCK_BICGSTAB"


# ---------------------------------------------------------------------------
# 形状 / 小工具
# ---------------------------------------------------------------------------
def _inner_size(shape: Sequence[int]) -> int:
    size = 1
    for extent in shape:
        size *= int(extent)
    return size


def _apply(coeff: Any, flat: Any) -> Any:
    """行形式块向量右乘列约定系数：``y_i = sum_j coeff[j, i] * x_j``。

    生产块张量是 ``[a, ...]``（前导轴为批维，即"行"）。列约定下 ``X @ coeff``
    对应逐 RHS 标量乘 ``x_i * c_i`` 的推广；行形式实现为 ``coeff^T @ X``。
    ``a = 1`` 时退化为标量乘。
    """
    return _torch.matmul(coeff.transpose(0, 1), flat)


def _sqrt_diag(gram: Any) -> Any:
    """``[B, B]`` Gram → 各分量 2-范数 ``[B]``（取对角实部，clamp 非负）。"""
    diagonal = _torch.torch.diagonal(gram).real.contiguous()
    return _torch.sqrt(diagonal.clamp(min=0.0))


def _finite(value: Any) -> bool:
    return bool(_torch.isfinite(value).all().item())


def _eye_like(matrix: Any) -> Any:
    return _torch.eye(int(matrix.shape[0]), dtype=matrix.dtype,
                      device=matrix.device)


def _cat(blocks: Sequence[Any], dim: int = 0) -> Any:
    """``cat``（``pyqcu.cann`` 目前没有包装，走 ``_torch.torch``）。"""
    fn = getattr(_torch, "cat", None)
    if fn is not None:
        return fn(list(blocks), dim=dim)
    return _torch.torch.cat(list(blocks), dim=dim)


def _diag_matrix(values: Any) -> Any:
    """``[a]`` 对角量 → ``[a, a]`` 对角矩阵（保守路径用）。"""
    fn = getattr(_torch, "diag", None)
    if fn is not None:
        return fn(values)
    return _torch.torch.diag(values)


def _diagonal_of(matrix: Any) -> Any:
    return _torch.torch.diagonal(matrix).contiguous()


def _on_npu_complex(matrix: Any) -> bool:
    return (matrix.device.type == "npu"
            or bool(getattr(_torch, "force_use_npu", False))) \
        and bool(_torch.torch.is_complex(matrix))


def _svd(matrix: Any) -> Tuple[Any, Any, Any]:
    """``[a, a]`` 薄 SVD；NPU 复数走 CPU 兼容路径（与 ``pyqcu.cann`` 同风格）。"""
    if _on_npu_complex(matrix):
        u, s, vh = _torch.torch.linalg.svd(matrix.cpu(), full_matrices=False)
        return u.to(matrix.device), s.to(matrix.device), vh.to(matrix.device)
    return _torch.torch.linalg.svd(matrix, full_matrices=False)


def _triangular_solve(matrix: Any, rhs: Any, *, upper: bool) -> Any:
    if _on_npu_complex(matrix):
        return _torch.torch.linalg.solve_triangular(
            matrix.cpu(), rhs.cpu(), upper=upper).to(matrix.device)
    return _torch.torch.linalg.solve_triangular(matrix, rhs, upper=upper)


def _rank_cut(matrix: Any, rcond: float) -> Tuple[int, Any, Any, Any]:
    """数值秩判定：返回 ``(rank, u, s, vh)``；SVD 失败时返回 ``(-1, None, None, None)``。

    块系数矩阵只有 ``[a, a]``（a ≤ ~16）这么大，SVD 的成本可以忽略，但它给出的
    **相对奇异值截断** 是把"块内两个方向线性相关/某列已收敛到机器精度"识别成
    deflation 的唯一可靠手段：直接 LU 求解时，秩亏矩阵会返回"有限但巨大"的
    垃圾解，把整块拖成 NaN（实测：条件数 2e18 的 ``omega_prev`` 求逆后第 5 轮
    残差从 1e-3 跳到 1e0，第 6 轮崩成 1e10）。
    """
    try:
        u, s, vh = _svd(matrix)
    except RuntimeError:
        return -1, None, None, None
    if s.numel() == 0:
        return 0, u, s, vh
    cutoff = max(float(rcond) * float(s.reshape(-1)[0].real), 0.0)
    rank = int((s.real > cutoff).sum().item())
    return rank, u, s, vh


def _pinv_apply(u: Any, s: Any, vh: Any, rhs: Any, rcond: float) -> Any:
    """截断 SVD 伪逆（最小范数解）：秩亏时等价于块方向 deflation。"""
    if s is None or s.numel() == 0:
        return _torch.zeros_like(rhs)
    cutoff = max(float(rcond) * float(s.reshape(-1)[0].real), 0.0)
    keep = s.real > cutoff
    if not bool(keep.any().item()):
        return _torch.zeros_like(rhs)
    inv_s = _torch.torch.where(
        keep, _torch.torch.reciprocal(s), _torch.zeros_like(s.real))
    pinv = _torch.matmul(vh.transpose(0, 1).conj() * inv_s.reshape(1, -1),
                         u.transpose(0, 1).conj())
    return _torch.matmul(pinv, rhs)


def _solve_small(matrix: Any, rhs: Any, *, rcond: float = 1e-12,
                 hermitian: bool = False) -> Any:
    """解 ``[a, a]`` 小系统 ``matrix @ Y = rhs``（``rhs`` 可以是 ``[a, m]``）。

    路径优先级：

    1. **秩亏（相对奇异值 < rcond）→ 截断伪逆**：这是块 Krylov 的必要一环，
       等价于把线性相关/已收敛的块方向 deflate 掉。不做这一步，秩亏的
       ``rho``/``omega`` 求逆会产生"有限但巨大"的垃圾解并摧毁整块。
    2. 满秩 + ``hermitian=True``：**Gram 的 Cholesky 回代**——``T^H T = R^H R``
       的 ``R`` 正是 ``T`` 块 QR 的上三角因子，``Y = R^{-1}(R^{-H} rhs)`` 就是块
       正交投影的数值形式。这是本实现"块内正交化"的实质落点。
    3. 满秩：LU 直接解（``pyqcu.cann.linalg_solve``，NPU 复数走 CPU 兼容路径）。
       满秩时它比伪逆更精确——B=1 与 ``_bistabcg_batch`` 逐位同轨迹依赖这一点
       （``alpha = rho / <r~,v>`` 必须是真的除，而不是 SVD 重构的量）。
    4. 兜底：非有限输入返回 0（该 RHS 随后被冻结/标记未收敛）。

    ``a`` 只有活跃右端项个数那么大（生产上限 ~6-16），稠密直接法没有性能顾虑；
    真正的开销是每轮两次批量 matvec 和三次 Allreduce。
    """
    size = int(matrix.shape[0])
    if size == 0:
        return _torch.zeros_like(rhs)
    if not (_finite(matrix) and _finite(rhs)):
        return _torch.zeros_like(rhs)
    rank, u, s, vh = _rank_cut(matrix, rcond)
    if rank == 0:
        return _torch.zeros_like(rhs)
    if rank < size:
        return _pinv_apply(u, s, vh, rhs, rcond)
    if hermitian:
        try:
            if _on_npu_complex(matrix):
                chol = _torch.torch.linalg.cholesky(matrix.cpu()).to(matrix.device)
            else:
                chol = _torch.torch.linalg.cholesky(matrix)
            # matrix = L L^H（chol 是下三角 L）：先解 L y = rhs，再解 L^H x = y。
            forward = _triangular_solve(chol, rhs, upper=False)
            solved = _triangular_solve(chol.transpose(0, 1).conj(), forward,
                                       upper=True)
            if _finite(solved):
                return solved
        except RuntimeError:
            pass
    try:
        solved = _torch.linalg_solve(matrix, rhs)
        if _finite(solved):
            return solved
    except RuntimeError:
        pass
    if u is not None:
        return _pinv_apply(u, s, vh, rhs, rcond)
    try:
        return _torch.linalg_solve(matrix + _eye_like(matrix) * float(rcond), rhs)
    except RuntimeError:
        return _torch.zeros_like(rhs)


# ---------------------------------------------------------------------------
# 系数构造：块路径（真块 Krylov）
# ---------------------------------------------------------------------------
def _block_beta(rho: Any, rho_prev: Any, alpha_prev: Any, omega_prev: Any,
                first: bool, rcond: float) -> Any:
    """``beta_k = rho_{k-1}^{-1} rho_k alpha_{k-1} omega_{k-1}^{-1}``（[a,a]）。

    第 0 轮 ``rho_prev = alpha_prev = omega_prev = I``（与旧实现
    ``rho_prev/alpha/omega = ones([B])`` 对齐），于是 ``beta_0 = rho_0``。
    """
    if first:
        return rho
    return _torch.matmul(
        _torch.matmul(
            _torch.matmul(_solve_small(rho_prev, _eye_like(rho_prev),
                                       rcond=rcond), rho),
            alpha_prev),
        _solve_small(omega_prev, _eye_like(omega_prev), rcond=rcond))


def _block_alpha(gram_rv: Any, rho: Any, rcond: float) -> Any:
    """``alpha = (R~^H V)^{-1} rho``：块双正交条件 ``R~^H S = 0``。"""
    return _solve_small(gram_rv, rho, rcond=rcond)


def _block_omega(gram_tt: Any, gram_ts: Any, rcond: float) -> Any:
    """``omega = (T^H T)^{-1} (T^H S)``：块最小二乘 / 正交投影。"""
    return _solve_small(gram_tt, gram_ts, rcond=rcond, hermitian=True)


# ---------------------------------------------------------------------------
# 系数构造：保守路径（逐 RHS 系数 + 块内积 + 锁定）——不是块 Krylov
# ---------------------------------------------------------------------------
def _safe_div(numerator: Any, denominator: Any, eps: float = 1e-30) -> Any:
    """复数安全除法：``|denominator| < eps`` 处返回 0（该 RHS 交给锁定/回退）。"""
    magnitude = _torch.abs(denominator)
    safe = _torch.torch.where(magnitude < eps, _torch.torch.ones_like(denominator),
                              denominator)
    return _torch.torch.where(magnitude < eps,
                              _torch.torch.zeros_like(numerator),
                              numerator / safe)


def _diagonal_beta(rho: Any, rho_prev: Any, alpha_prev: Any, omega_prev: Any,
                   first: bool, _rcond: float = 1e-12) -> Any:
    """逐 RHS 标量 ``beta = (rho/rho_prev)(alpha/omega)``，装成对角矩阵。

    与 ``_bistabcg_batch:462`` 逐项同式：第 0 轮 ``rho_prev=alpha=omega=1`` 时
    ``beta_0 = rho_0``，所以 ``first`` 直接返回 ``diag(rho_diag)``。
    """
    rho_d = _diagonal_of(rho)
    if first:
        return _diag_matrix(rho_d)
    beta = (_safe_div(rho_d, _diagonal_of(rho_prev))
            * _safe_div(_diagonal_of(alpha_prev), _diagonal_of(omega_prev)))
    return _diag_matrix(beta)


def _diagonal_alpha(gram_rv: Any, rho: Any, _rcond: float = 1e-12) -> Any:
    return _diag_matrix(_safe_div(_diagonal_of(rho), _diagonal_of(gram_rv)))


def _diagonal_omega(gram_tt: Any, gram_ts: Any, _rcond: float = 1e-12) -> Any:
    return _diag_matrix(_safe_div(_diagonal_of(gram_ts), _diagonal_of(gram_tt)))


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def block_bicgstab(b: Any,
                   matvec_batch: Callable[[Any], Any],
                   tol: float = 1e-6,
                   max_iter: int = 1000,
                   atol: float = 0.0,
                   *,
                   if_rtol: bool = True,
                   lock: bool = True,
                   variant: str = "block",
                   rcond: float = 1e-12,
                   reliable_update: Optional[int] = None,
                   comm: Any = None,
                   verbose: bool = False,
                   trace: Optional[List[Dict[str, Any]]] = None,
                   ) -> Tuple[Any, List[int], List[bool]]:
    """块 BiCGStab：一次求解 ``matvec_batch`` 描述的同一算子的 ``B`` 个右端项。

    Parameters
    ----------
    b
        ``[B, ...]`` 块右端项（前导轴是批维，尾维任意，例如 PyQCU 生产布局
        ``[B, e, X, Y, Z, T/2]``）。初始猜测恒为 ``x_0 = 0``（与
        ``_bistabcg_batch:430`` 一致；逆迭代建 null 向量依赖这一语义）。
    matvec_batch
        批量 matvec ``[a, ...] -> [a, ...]``。**必须支持任意前导批大小 a**——
        收敛锁定之后活跃块会变小，传进来的是原块的一个子集。
    tol, max_iter, atol
        逐 RHS 判据 ``||r_i|| <= max(tol*||b_i||, atol)``（``if_rtol=True``，默认；
        生产路径 ``_multigrid.py:612`` 也是相对容差 ``nv_tol``）。``if_rtol=False``
        时判据为 ``max(tol, atol)``。``atol`` 是绝对下限，默认 0。
    if_rtol
        相对/绝对容差语义开关，命名与 ``_bistabcg_batch(if_rtol=...)`` 一致。
    lock
        ``True``（默认）→ 收敛锁定（已收敛 RHS 冻结并从活跃块摘除）；
        ``False`` → 联合停机（全部 RHS 一起跑到最后一个收敛），对照用。
    variant
        ``"block"``（默认）→ 真块 Krylov（``[a,a]`` 矩阵系数）；
        ``"diagonal"`` → 保守路径：逐 RHS 系数 + 块 Gram 对角 + 锁定，
        **不是**块 Krylov（迭代轨迹与 B 次独立单源 BiCGStab 逐位相同）。
    rcond
        小系统秩亏判定阈值（相对最大奇异值）。相对奇异值小于它的块方向被
        deflate（截断伪逆），而不是用 ``1/eps`` 放大成 NaN。
    reliable_update
        每 N 轮用真残差 ``b - A x`` 替换递归残差并重置块系数状态
        （Sleijpen–van der Vorst residual replacement）。**块 BiCGStab 必需**：
        块递归残差在 1e-7 附近停滞而真残差停在 1e-6（实测），会造成假收敛。
        **默认 ``None`` → 块路径取 20、保守路径取 0（关闭）**：保守路径的逐 RHS
        系数与单源 BiCGStab 逐位同轨迹（V1/V2），加上替换反而破坏这个等价性；
        块路径默认开，因为不开会停在假收敛（V2c 实测）。
        ``0`` 明确关闭，用于对照实验。每次替换多 1 次批量 matvec。
    comm
        覆盖集合通信用 communicator（默认按 ``_linalg._communicator`` 规则回落）。
    verbose
        打印逐轮信息（仓库风格 ``PYQCU::SOLVER::BLOCK_BICGSTAB:``）。
    trace
        传入 list 时逐轮追加诊断字典（``iteration``/``active``/``rho``/
        ``res_norm``/``alpha``/``omega``/``r``/``r_tilde``/``s``/``t``），
        末尾追加 ``{"final": True, "true_residual": [...], "true_converged": [...]}``。

    Returns
    -------
    (x, iterations_per_rhs, converged_mask)
        ``x``: ``[B, ...]`` 解块；``iterations_per_rhs[i]``: 第 ``i`` 个右端项
        **实际参与**的迭代轮数（锁定后不再增长，``sum`` 即总向量 matvec 工作量；
        联合停机时它等于块迭代数乘以 B）；``converged_mask[i]``: 以**真残差**
        ``b - A x``（末轮补算）为准的收敛标志——BiCGStab 的递归残差会漂移，
        所以不用它下结论。
    """
    if b.ndim < 1:
        raise ValueError("block_bicgstab 的 b 必须有批维，形如 [B, ...]")
    if variant not in ("block", "diagonal"):
        raise ValueError(f"未知 variant={variant!r}，只支持 'block' / 'diagonal'")
    batch = int(b.shape[0])
    shape = tuple(int(extent) for extent in b.shape)
    inner = _inner_size(shape[1:])
    dtype = b.dtype
    device = b.device
    iterations: List[int] = [0] * batch
    if batch == 0:
        return (_torch.zeros(shape, dtype=dtype, device=device), iterations, [])

    block = variant == "block"
    # 默认值依赖路径：块路径的递归残差会漂移到假收敛，必须开残差替换；
    # 保守路径的逐 RHS 系数与单源 BiCGStab 同轨迹，替换会破坏这个等价性。
    replace_every = (20 if block else 0) if reliable_update is None \
        else max(0, int(reliable_update))

    x = _torch.zeros([batch, inner], dtype=dtype, device=device)
    r = _flat_copy(b, batch, inner)
    r_tilde = _flat_copy(b, batch, inner)
    p = _torch.zeros([batch, inner], dtype=dtype, device=device)
    v = _torch.zeros([batch, inner], dtype=dtype, device=device)
    s = _torch.zeros([batch, inner], dtype=dtype, device=device)
    t = _torch.zeros([batch, inner], dtype=dtype, device=device)

    # 折叠状态：与 _bistabcg_batch 的 rho_prev/alpha/omega = ones([B]) 对齐，
    # 矩阵版用单位矩阵，保证第 0 轮 beta = rho_0（→ B=1 与旧实现逐步同轨迹）。
    rho_prev = _torch.eye(batch, dtype=dtype, device=device)
    alpha_prev = _torch.eye(batch, dtype=dtype, device=device)
    omega_prev = _torch.eye(batch, dtype=dtype, device=device)

    # 初始残差范数 ||r_0|| = ||b||：一次 block_vdot（全局范数，MPI 正确）。
    gram_rr = block_vdot(r, r, comm=comm)
    b_norm = [float(value) for value in _sqrt_diag(gram_rr).reshape(-1)]
    if trace is not None:
        trace.append({"iteration": -1, "initial_gram": gram_rr.detach().clone(),
                      "res_norm": list(b_norm)})
    if if_rtol:
        thresholds = [max(float(tol) * value, float(atol)) for value in b_norm]
    else:
        thresholds = [max(float(tol), float(atol)) for _ in range(batch)]
    # 零右端项（||b||=0 → 阈值 0）直接算已收敛：x = 0 就是解。
    converged_flags = [b_norm[i] <= thresholds[i] for i in range(batch)]
    active: List[int] = [i for i in range(batch) if not converged_flags[i]]

    if verbose:
        print(f"{_TAG}:\n batch={batch} n={inner} dtype={dtype} "
              f"variant={variant} lock={lock} tol={tol} atol={atol} "
              f"if_rtol={if_rtol} max_iter={max_iter}", flush=True)

    if block:
        make_beta, make_alpha, make_omega = _block_beta, _block_alpha, _block_omega
    else:
        make_beta, make_alpha, make_omega = (
            _diagonal_beta, _diagonal_alpha, _diagonal_omega)

    first = True
    performed = 0
    for it in range(int(max_iter)):
        if not active:
            break
        a = len(active)
        active_index = _torch.as_tensor(active, dtype=_torch.long, device=device)
        r_tilde_act = r_tilde.index_select(0, active_index)
        r_act = r.index_select(0, active_index)

        # ---- 1. 打包块内积（1 次 Allreduce）：rho = R~^H R 与 R^H R（范数）
        packed = block_vdot(_cat([r_tilde_act, r_act], 0),
                           _cat([r_act, r_act], 0), comm=comm)
        rho = packed[:a, :a]
        norm_active = _sqrt_diag(packed[a:, a:])

        # ---- 2. 收敛锁定：本轮开头已满足判据的 RHS 立即冻结
        keep: List[int] = []
        dropped: List[int] = []
        norm_list = [float(value) for value in norm_active.reshape(-1)]
        # lock=False 是**联合停机**：全部 RHS 一起迭代，直到最后一个也满足判据。
        # 早期版本只写了 `lock and ...` 分支，lock=False 时 keep 恒为全体、
        # dropped 恒为空，于是 `if a == 0: break` 永不触发，恒定跑满 max_iter
        # （实测同一良条件数系统：lock=True 7/6 轮，lock=False 200 轮）。
        # 注意这里同样**必须用真残差确认**：递归残差会漂移（见下方 suspect 段）。
        if not lock and a and all(
                norm_list[position] <= thresholds[active[position]]
                for position in range(a)):
            x_all = x.reshape(shape)
            true_block = _flat_copy(b, batch, inner) - _flat_result(
                matvec_batch(x_all), batch, inner)
            true_norm_all = [float(value) for value in
                             _sqrt_diag(block_vdot(true_block, true_block,
                                                   comm=comm)).reshape(-1)]
            if all(true_norm_all[rhs] <= thresholds[rhs] for rhs in active):
                for rhs in active:
                    converged_flags[rhs] = True
                active = []
                break
        # 递归残差会漂移（见 9b 节说明），所以**锁定判据必须用真残差**：
        # 只在递归残差已过闸时才付出一次 ``b - A x`` 的代价去确认。
        # 早期版本直接信递归残差，结果在 7 轮就"收敛"，真残差却停在 6e-02
        # （比门槛大 8 个量级）——而 reliable_update 默认 20 轮，第一次替换都没发生。
        suspect = [position for position in range(a)
                   if norm_list[position] <= thresholds[active[position]]]
        if suspect:
            x_all = x.reshape(shape)
            true_block = _flat_copy(b, batch, inner) - _flat_result(
                matvec_batch(x_all), batch, inner)
            true_norm_all = [float(value) for value in
                             _sqrt_diag(block_vdot(true_block, true_block,
                                                   comm=comm)).reshape(-1)]
            confirmed = {active[position] for position in suspect
                         if true_norm_all[active[position]] <= thresholds[active[position]]}
        else:
            confirmed = set()
        for position in range(a):
            rhs = active[position]
            if lock and rhs in confirmed:
                converged_flags[rhs] = True
                dropped.append(rhs)
            else:
                keep.append(position)
        if dropped:
            if verbose:
                print(f"{_TAG}:\n iter {it}: lock {dropped} "
                      f"(residual within tolerance)", flush=True)
            keep_index = _torch.as_tensor(keep, dtype=_torch.long, device=device)
            rho = rho.index_select(0, keep_index).index_select(1, keep_index)
            rho_prev = rho_prev.index_select(0, keep_index).index_select(1, keep_index)
            alpha_prev = alpha_prev.index_select(0, keep_index).index_select(1, keep_index)
            omega_prev = omega_prev.index_select(0, keep_index).index_select(1, keep_index)
            active = [active[position] for position in keep]
            a = len(active)
            if a == 0:
                break
            active_index = _torch.as_tensor(active, dtype=_torch.long, device=device)
            r_tilde_act = r_tilde.index_select(0, active_index)
            r_act = r.index_select(0, active_index)

        # ---- 3. 块系数 beta（[a,a]；a=1 即 (rho/rho_prev)(alpha/omega)）
        beta = make_beta(rho, rho_prev, alpha_prev, omega_prev, first, rcond)

        # ---- 4. 搜索方向块 P = R + (P - omega V) beta
        p_act = p.index_select(0, active_index)
        v_act = v.index_select(0, active_index)
        p_new = r_act + _apply(beta, p_act - _apply(omega_prev, v_act))
        p[active_index] = p_new

        # ---- 5. V = A P（单次批量 matvec）
        v_new = _flat_result(matvec_batch(p_new.reshape([a] + list(shape[1:]))),
                             a, inner)
        v[active_index] = v_new

        # ---- 6. alpha（1 次 Allreduce + [a,a] 小系统）
        gram_rv = block_vdot(r_tilde_act, v_new, comm=comm)
        alpha = make_alpha(gram_rv, rho, rcond)

        # ---- 7. S = R - V alpha；T = A S（单次批量 matvec）
        s_new = r_act - _apply(alpha, v_new)
        s[active_index] = s_new
        t_new = _flat_result(matvec_batch(s_new.reshape([a] + list(shape[1:]))),
                             a, inner)
        t[active_index] = t_new

        # ---- 8. omega = (T^H T)^{-1}(T^H S)：块正交投影（1 次 Allreduce）
        packed_ts = block_vdot(_cat([t_new, t_new], 0),
                              _cat([s_new, t_new], 0), comm=comm)
        gram_ts = packed_ts[:a, :a]
        gram_tt = packed_ts[:a, a:]
        omega = make_omega(gram_tt, gram_ts, rcond)

        # ---- 9. X += P alpha + S omega；R = S - T omega
        x[active_index] = x[active_index] + _apply(alpha, p_new) \
            + _apply(omega, s_new)
        r_new = s_new - _apply(omega, t_new)
        r[active_index] = r_new

        # ---- 9b. 残差替换（reliable update）：每 reliable_update 轮用真残差
        # ``b - A x`` 覆盖递归残差，并重置影子向量与块系数状态。这是 Sleijpen &
        # van der Vorst 的 standard residual replacement——**没有它，块递归残差会
        # 漂移到假收敛**（实测 B=4 SPD 系统：递归残差 5e-9 时真残差仍 2e-6，
        # 递归残差在 1e-7 附近停滞而真残差停在 1e-6；替换后 36 轮达到真残差
        # 7.4e-9）。`reliable_update=0` 关闭，用于对照实验。
        if replace_every and (it + 1) % replace_every == 0:
            r_true_block = _flat_copy(b, batch, inner) - _flat_result(
                matvec_batch(x.reshape(shape)), batch, inner)
            r[active_index] = r_true_block[active_index]
            r_tilde[active_index] = r_true_block[active_index]
            p[active_index] = 0
            v[active_index] = 0
            s[active_index] = 0
            t[active_index] = 0
            size = len(active)
            rho_prev = _torch.eye(size, dtype=dtype, device=device)
            alpha_prev = _torch.eye(size, dtype=dtype, device=device)
            omega_prev = _torch.eye(size, dtype=dtype, device=device)
            first = True

        # ---- 10. 状态推进、计数、诊断
        if not (replace_every and (it + 1) % replace_every == 0):
            rho_prev = rho
            alpha_prev = alpha
            omega_prev = omega
            first = False
        performed = it + 1
        for rhs in active:
            iterations[rhs] += 1
        if not (_finite(x.index_select(0, active_index)) and _finite(r_new)):
            # 数值崩坏（极端非正规算子）：冻结这些右端项，交由调用方回退随机。
            if verbose:
                print(f"{_TAG}:\n iter {it}: non-finite block update, "
                      f"freeze {active}", flush=True)
            for rhs in active:
                converged_flags[rhs] = False
            break
        if trace is not None:
            trace.append({
                "iteration": it,
                "active": list(active),
                "rho": rho.detach().clone(),
                "alpha": alpha.detach().clone(),
                "omega": omega.detach().clone(),
                "res_norm": norm_list,
                "r": r_act.detach().clone(),
                "r_tilde": r_tilde_act.detach().clone(),
                "s": s_new.detach().clone(),
                "t": t_new.detach().clone(),
            })
        if verbose:
            print(f"{_TAG}:\n iter {it}: active={active} "
                  f"res={['%.3e' % value for value in norm_list]}", flush=True)

    # ---- 末轮真残差复核：递归残差会漂移，converged_mask 以真残差为准。
    r_true = _flat_copy(b, batch, inner) - _flat_result(
        matvec_batch(x.reshape(shape)), batch, inner)
    true_gram = block_vdot(r_true, r_true, comm=comm)
    true_norm = [float(value) for value in _sqrt_diag(true_gram).reshape(-1)]
    converged_mask = [bool(true_norm[i] <= thresholds[i]) for i in range(batch)]
    if trace is not None:
        trace.append({"final": True, "true_residual": true_norm,
                      "true_converged": list(converged_mask),
                      "block_iterations": performed})
    if verbose:
        print(f"{_TAG}:\n done: block_iterations={performed} "
              f"iterations_per_rhs={iterations} true_residual={true_norm}",
              flush=True)
    return (x.reshape(shape), iterations, converged_mask)


# ---------------------------------------------------------------------------
# 视图辅助（放在末尾避免打断阅读顺序）
# ---------------------------------------------------------------------------
def _flat_copy(block: Any, batch: int, inner: int) -> Any:
    """``[B, ...]`` → 新的 ``[B, n]`` 缓冲（后续就地写入）。"""
    return block.reshape(batch, inner).clone()


def _flat_result(block: Any, batch: int, inner: int) -> Any:
    """matvec 结果 ``[a, ...]`` → ``[a, n]``（reshape 视图，调用方按需复制）。"""
    return block.reshape(batch, inner)
