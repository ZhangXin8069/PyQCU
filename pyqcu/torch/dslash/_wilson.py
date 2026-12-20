"""Wilson hopping and dslash kernels for the Torch backend.

The hopping factor is ``-kappa/u_0``; both scalars are read with ``float``, so
a device-independent Python float is the safest input.  Full-field kernels use
``[4, 3, X, Y, Z, T]``; the parity helpers ``give_wilson_eo``/``give_wilson_oe``
return the hopping contribution only, and the caller adds the on-site term
back.  The four-direction boundary phase is applied through the same
``boundary_phase`` argument as the native backends.
"""
# BACKEND-DIVERGENCE (CUDA-qcu / KUPL-qcu, 2026-12-18):
# The discrete operator itself matches the native backends term by term:
#   M_hoppu = -kappa/u_0 * [(1 - gamma_mu) U_mu(x) delta_{x+mu}
#                          + (1 + gamma_mu) U_mu^dag(x-mu) delta_{x-mu}]
# The gamma basis comes from shared pyqcu.lattice (CUDA expands in-thread; KUPL
# pre-projects gamma to 2x3 complex vectors for 18 MAC/direction; both are
# derived from this same algebra). boundary_phase also matches QUDA/CUDA/KUPL:
# links at the global boundary are negated (multiplied by -1 on the wrap slice),
# not given an extra phase factor.
# Torch differs at the implementation level:
#   * Torch builds dense [12,12,x,y,z,t] hopping tensors during hopping
#     initialization, then contracts per direction with
#     torch.einsum("Ss,sCxyzt->SCxyzt", ...); native CUDA/KUPL multiply by the
#     gauge field per site inside the dslash call (CUDA metadata stores only 6
#     complex gauges, KUPL stores 9 complex values + site-lane SIMD).
#   * Thus for the same field/gauge, Torch hopping output is only guaranteed to
#     agree with native at the rounding level (though more sensitive to
#     summation order than the full Clover dslash); if matvec cross-checks
#     against native disagree, first check kappa/u_0 scalar precision (next
#     comment), boundary_phase consistency, and the U [3,3,4,x,y,z,t] axis
#     convention before suspecting gamma algebra.
# See docs/kupl_vs_cuda_algorithms_20261114.md §3.
from __future__ import annotations

import torch
from pyqcu import lattice, tools
import pyqcu.cann as _torch
from typing import Optional

#: Device/dtype-resident gamma tensors reused across matvecs.  Every
#: ``give_wilson*`` call previously rebuilt ``lattice.I`` and the four gamma
#: matrices with ``.to(device).type(dtype)`` -- on GPU that is a handful of
#: host->device copies *per matvec*, pure overhead inside solver loops.  The
#: tensors are immutable; the dict is only appended to, so concurrent callers
#: race at worst into a duplicate construction.
_GAMMA_TENSORS: dict[tuple[str, str], tuple] = {}


def _gamma_tensors(device, dtype):
    key = (str(device), str(dtype))
    cached = _GAMMA_TENSORS.get(key)
    if cached is not None:
        return cached
    identity = lattice.I.to(device).type(dtype)
    # ``give_wilson`` indexes ward_keys while the eo/oe variants index
    # ward_p_keys (which adds ``t_p``); build the union once so both find
    # their entries in the shared cache.
    keys = sorted(set(lattice.ward_keys) | set(lattice.ward_p_keys))
    gamma_dev = {wk: lattice.gamma[lattice.wards[wk]].to(device).type(dtype)
                 for wk in keys}
    value = (identity, gamma_dev)
    _GAMMA_TENSORS[key] = value
    return value
force_use_npu = False
# tools_Eexyzt_exyzt2Exyzt = True
tools_Eexyzt_exyzt2Exyzt = False


def normalize_boundary_phase(boundary_phase,
                             t_boundary=None) -> tuple:
    """Resolve a per-direction boundary phase to a 4-tuple of ``+1.0``/``-1.0``.

    ``boundary_phase`` follows the QUDA/MILC ``boundary_phase[4]`` convention:
    one entry per direction ``(x, y, z, t)``; ``-1`` means the fermion field is
    antiperiodic across the **global** boundary in that direction.  ``None``
    means fully periodic, which is the historical (and still default) operator.

    ``t_boundary`` is the QUDA ``QudaTboundary`` convenience parameter: it sets
    only the time component.  Supplying both is allowed as long as they agree;
    a contradiction raises instead of silently preferring one.
    """
    if boundary_phase is None:
        phase = [1.0, 1.0, 1.0, 1.0]
    else:
        phase = [float(value) for value in boundary_phase]
        if len(phase) != 4:
            raise ValueError(
                "boundary_phase 必须是 4 个方向的分量 (x, y, z, t)，"
                f"收到 {len(phase)} 个")
        for value in phase:
            if value not in (-1.0, 1.0):
                raise ValueError(
                    f"boundary_phase 的分量只能是 +1 或 -1，收到 {value}")
    if t_boundary is not None:
        value = float(t_boundary)
        if value not in (-1.0, 1.0):
            raise ValueError(
                f"t_boundary 只能是 +1 或 -1，收到 {t_boundary}")
        if boundary_phase is not None and phase[3] != value:
            raise ValueError(
                f"t_boundary={t_boundary} 与 boundary_phase[3]={phase[3]} 矛盾")
        phase[3] = value
    return tuple(phase)


def apply_wrap_sign(field: torch.Tensor, axis: int, *, at_start: bool):
    """Multiply the global-boundary slice of ``axis`` by ``-1``.

    ``_torch.roll(field, -1, axis)`` places ``x[0]`` at the **last** index, so
    the forward hop wraps there; ``roll(field, +1, axis)`` places ``x[-1]`` at
    the **first** index, so the backward hop wraps there.  This mirrors
    ``pyqcu/torch/tools/_laplacian.py:_apply_boundary_sign``.
    """
    index = 0 if at_start else -1
    selector = [slice(None)] * field.ndim
    selector[axis] = index
    result = field.clone()
    result[tuple(selector)] = -result[tuple(selector)]
    return result


def wrap_slice_is_global(ward: int, *, at_start: bool) -> bool:
    """Whether this rank's local boundary slice is the *global* boundary.

    With an MPI process grid, only the rank at the top of ``ward`` owns the
    global last slice and only the rank at the bottom owns the global first
    slice; on interior ranks those local slices are ordinary interior links and
    must not be negated.  A single-rank run satisfies both conditions, so this
    is a no-op there.
    """
    grid_size = tools.give_grid_size()
    if int(grid_size[ward]) == 1:
        return True
    grid_index = tools.give_grid_index()
    if at_start:
        return int(grid_index[ward]) == 0
    return int(grid_index[ward]) == int(grid_size[ward]) - 1


def _kappa_over_u0(kappa: Optional[torch.Tensor],
                   u_0: Optional[torch.Tensor]) -> float:
    """Return ``kappa/u_0`` as a Python float.

    Dividing the two tensors directly ties the result to one device: callers
    routinely pass ``kappa`` on the field device while leaving ``u_0`` at its
    CPU default, which raised "Expected all tensors to be on the same device".
    Both values are scalars, so convert each one before dividing.

    Precision contract: the scalar is read with :func:`float`, so a Python
    float or a ``float64`` tensor keeps full double precision.  A default
    ``torch.Tensor([kappa])`` is **float32** and rounds kappa to ~2^-27
    relative, which is the exact source of the reported c128 Clover-term
    disagreement between the torch reference and the native backends (G23);
    pass a Python float (or a float64 tensor) when the field is complex128.
    """
    if kappa is None or u_0 is None:
        return 1.0
    return float(kappa) / float(u_0)


def give_wilson(src: torch.Tensor,
                U: torch.Tensor, kappa: Optional[torch.Tensor] = torch.Tensor([0.1]),
                u_0: Optional[torch.Tensor] = torch.Tensor([1.0]), with_I: bool = True, verbose: bool = False,
                boundary_phase=None, t_boundary=None) -> torch.Tensor:
    r"""
    Apply Wilson-Dirac operator to source field:
    $$
    2*\kappa*a*M_{x,y}=1-\kappa/u_0*\sum_{\mu}[(1-\gamma_{\mu})U_{x,\mu}\delta_{x,y-\mu}+(1+\gamma_{\mu})U_{x-\mu,\mu}^{\dag}\delta_{x,y+\mu}]
                      =1-\kappa/u_0*\sum_{\mu}[(1-\gamma_{\mu})U_{x,\mu}\delta_{x+\mu,y}+(1+\gamma_{\mu})U_{x-\mu,\mu}^{\dag}\delta_{x-\mu,y}]
    $$
    """
    if verbose:
        print("PYQCU::DSLASH::WILSON:\n Applying Dirac operator...")
        print(f"PYQCU::DSLASH::WILSON:\n Source shape: {src.shape}")
        print(f"PYQCU::DSLASH::WILSON:\n Gauge field shape: {U.shape}")
        print(
            f"PYQCU::DSLASH::WILSON:\n Source norm: {_torch.norm(src).item()}")
    # Compute adjoint gauge field (dagger conjugate)
    U_dag = U.permute(1, 0, 2, 3, 4, 5, 6).conj()
    # Initialize dest tensor
    dest = src.clone() if with_I else torch.zeros_like(src)
    # Precompute kappa/u_0 factor once
    _factor = _kappa_over_u0(kappa, u_0)
    # Precompute I, gamma, I±gamma on target device/dtype once
    _device = src.device
    _dtype = src.dtype
    I, gamma_dev = _gamma_tensors(_device, _dtype)
    I_minus_gamma = {wk: I - gamma_dev[wk] for wk in lattice.ward_keys}
    I_plus_gamma = {wk: I + gamma_dev[wk] for wk in lattice.ward_keys}
    # Apply Wilson-Dirac operator for each direction
    phase = normalize_boundary_phase(boundary_phase, t_boundary)
    for ward_key in lattice.ward_keys:
        ward = lattice.wards[ward_key]
        if verbose:
            print(
                f"PYQCU::DSLASH::WILSON:\n Processing {ward_key} (ward={ward})...")
        # Extract gauge field for current direction
        U_mu = U[..., ward, :, :, :, :]  # [c1, c2, x, y, z, t]
        U_dag_mu = U_dag[..., ward, :, :, :, :]  # [c1, c2, x, y, z, t]
        # Antiperiodic boundary: the phase multiplies the single hop that wraps
        # the global boundary in this direction, i.e. the link at the last
        # slice (QUDA's `negate U[..., L-1, mu]` construction).
        if phase[ward] < 0 and wrap_slice_is_global(ward, at_start=False):
            U_mu = apply_wrap_sign(U_mu, ward, at_start=False)
            U_dag_mu = apply_wrap_sign(
                U_dag_mu, ward, at_start=False)
        # Term 1: (1 - γ_μ) U_{x,μ} src_{x+μ}
        src_plus = _torch.roll(src, shifts=-1, dims=ward)
        U_src_plus = _torch.einsum('Ccxyzt,scxyzt->sCxyzt', U_mu, src_plus)
        term1 = _torch.einsum(
            'Ss,sCxyzt->SCxyzt', I_minus_gamma[ward_key], U_src_plus)
        # Term 2: (1 + γ_μ) U_{x-μ,μ}^† src_{x-μ}
        src_minus = _torch.roll(src, shifts=1, dims=ward)
        U_dag_minus = _torch.roll(U_dag_mu, shifts=1, dims=ward)
        U_dag_src_minus = _torch.einsum(
            'Ccxyzt,scxyzt->sCxyzt', U_dag_minus, src_minus)
        term2 = _torch.einsum(
            'Ss,sCxyzt->SCxyzt', I_plus_gamma[ward_key], U_dag_src_minus)
        # Combine terms and subtract from dest
        hopping = term1 + term2
        dest -= _factor * hopping
        if verbose:
            print(
                f"PYQCU::DSLASH::WILSON:\n Hopping term norm: {_torch.norm(hopping).item()}")
    if verbose:
        print("PYQCU::DSLASH::WILSON:\n Dirac operator application complete")
        print(
            f"PYQCU::DSLASH::WILSON:\n Dest norm: {_torch.norm(dest).item()}")
    return dest


def _compact_parity_wilson(src: torch.Tensor, U_eo: torch.Tensor,
                           kappa, u_0, target: int, phase) -> torch.Tensor:
    """Full-lattice fallback for eo/oe with a non-trivial boundary phase.

    The compact eo/oe kernels assume periodic links; a global boundary sign is
    not a uniform slice in the compact t axis (the t/2 compression interleaves
    both checkerboard parities).  Expand the compact gauge and the single
    parity source, apply the phase-aware full Wilson hopping, and return the
    requested parity block.  The result is the same operator as the compact
    fast path when the phase is trivial, and the exact one otherwise.
    """
    compact_src = _torch.zeros(
        (2, *src.shape), dtype=src.dtype, device=src.device)
    compact_src[1 - target] = src
    full_src = tools.poooxyzt2oooxyzt(compact_src)
    full_gauge = tools.poooxyzt2oooxyzt(U_eo)
    full_out = give_wilson(
        full_src, full_gauge, kappa, u_0=u_0, with_I=False,
        boundary_phase=phase)
    compact_out = tools.oooxyzt2poooxyzt(full_out)
    return compact_out[target].contiguous()


def give_wilson_eo(
        src_o: torch.Tensor,
        U_eo: torch.Tensor, kappa: Optional[torch.Tensor] = torch.Tensor([0.1]),
        u_0: Optional[torch.Tensor] = torch.Tensor([1.0]), verbose: bool = False,
        boundary_phase=None, t_boundary=None) -> torch.Tensor:
    """Apply the Wilson hopping from the odd to the even parity.

    **Local operator, single rank only**: the compact eo/oe paths use
    ``torch.roll`` and exchange no MPI halos.  A domain-decomposed parity
    dslash must go through ``dslash.operator``/``hopping``, which owns the
    halo exchange.
    """
    phase = normalize_boundary_phase(boundary_phase, t_boundary)
    if any(value < 0 for value in phase):
        return _compact_parity_wilson(
            src_o, U_eo, kappa, u_0, 0, phase)
    if verbose:
        print("PYQCU::DSLASH::WILSON:\n Applying Dirac operator in eo...")
        print(f"PYQCU::DSLASH::WILSON:\n Source shape: {src_o.shape}")
        print(f"PYQCU::DSLASH::WILSON:\n Gauge field shape: {U_eo.shape}")
        print(
            f"PYQCU::DSLASH::WILSON:\n Source norm: {_torch.norm(src_o).item()}")
    # Compute adjoint gauge field (dagger conjugate)
    U_e = U_eo[0].clone()
    U_o = U_eo[1].clone()
    U_o_dag = U_o.permute(1, 0, 2, 3, 4, 5, 6).conj()
    # Initialize dest_e tensor
    dest_e = torch.zeros_like(src_o)
    # Precompute kappa/u_0 factor once
    _factor = _kappa_over_u0(kappa, u_0)
    # Precompute I, gamma, I±gamma on target device/dtype once
    _device = src_o.device
    _dtype = src_o.dtype
    I, gamma_dev = _gamma_tensors(_device, _dtype)
    I_minus_gamma = {wk: I - gamma_dev[wk] for wk in lattice.ward_p_keys}
    I_plus_gamma = {wk: I + gamma_dev[wk] for wk in lattice.ward_p_keys}
    # Precompute eo masks for t_p direction
    t_p_masks = None
    # Apply Wilson-Dirac operator for each direction
    for ward_key in lattice.ward_p_keys:
        ward = lattice.wards[ward_key]
        if verbose:
            print(
                f"PYQCU::DSLASH::WILSON:\n Processing {ward_key} (ward={ward})...")
        # Give eo mask for parity decomposition (computed once and cached)
        if ward_key == 't_p' and t_p_masks is None:
            t_p_masks = (
                tools.give_eo_mask(oootzy_t_p=src_o, eo=0),
                tools.give_eo_mask(oootzy_t_p=src_o, eo=1),
            )
        # Extract gauge field for current direction
        U_e_mu = U_e[..., ward, :, :, :, :]  # [c1, c2, x, y, z, t_p]
        U_o_dag_mu = U_o_dag[..., ward, :, :, :, :]  # [c1, c2, x, y, z, t_p]
        # Term 1: (1 - γ_μ) U_{x,μ} src_{x+μ}
        src_o_plus = _torch.roll(
            src_o, shifts=-1, dims=ward)
        if ward_key == 't_p':
            src_o_plus[..., t_p_masks[0]] = src_o[..., t_p_masks[0]]
        U_e_src_o_plus = _torch.einsum(
            'Ccxyzt,scxyzt->sCxyzt', U_e_mu, src_o_plus)
        term1 = _torch.einsum(
            'Ss,sCxyzt->SCxyzt', I_minus_gamma[ward_key], U_e_src_o_plus)
        # Term 2: (1 + γ_μ) U_{x-μ,μ}^† src_{x-μ}
        src_o_minus = _torch.roll(
            src_o, shifts=1, dims=ward)
        if ward_key == 't_p':
            src_o_minus[..., t_p_masks[1]] = src_o[..., t_p_masks[1]]
        U_o_dag_minus = _torch.roll(
            U_o_dag_mu, shifts=1, dims=ward)
        if ward_key == 't_p':
            U_o_dag_minus[..., t_p_masks[1]] = U_o_dag_mu[..., t_p_masks[1]]
        U_o_dag_src_o_minus = _torch.einsum(
            'Ccxyzt,scxyzt->sCxyzt', U_o_dag_minus, src_o_minus)
        term2 = _torch.einsum(
            'Ss,sCxyzt->SCxyzt', I_plus_gamma[ward_key], U_o_dag_src_o_minus)
        # Combine terms and subtract from dest_e
        hopping = term1 + term2
        dest_e -= _factor * hopping
        if verbose:
            print(
                f"PYQCU::DSLASH::WILSON:\n Hopping term norm: {_torch.norm(hopping).item()}")
    if verbose:
        print("PYQCU::DSLASH::WILSON:\n Dirac operator application complete in eo")
        print(
            f"PYQCU::DSLASH::WILSON:\n Dest_e norm: {_torch.norm(dest_e).item()}")
    return dest_e


def give_wilson_oe(
    src_e: torch.Tensor,
    U_eo: torch.Tensor, kappa: Optional[torch.Tensor] = torch.Tensor([0.1]),
        u_0: Optional[torch.Tensor] = torch.Tensor([1.0]), verbose: bool = False,
        boundary_phase=None, t_boundary=None) -> torch.Tensor:
    """Apply the Wilson hopping from the even to the odd parity.

    **Local operator, single rank only** (no MPI halo exchange); see
    :func:`give_wilson_eo`.
    """
    phase = normalize_boundary_phase(boundary_phase, t_boundary)
    if any(value < 0 for value in phase):
        return _compact_parity_wilson(
            src_e, U_eo, kappa, u_0, 1, phase)
    if verbose:
        print("Applying Dirac operator in oe...")
        print(f"PYQCU::DSLASH::WILSON:\n Source shape: {src_e.shape}")
        print(f"PYQCU::DSLASH::WILSON:\n Gauge field shape: {U_eo.shape}")
        print(
            f"PYQCU::DSLASH::WILSON:\n Source norm: {_torch.norm(src_e).item()}")
    # Compute adjoint gauge field (dagger conjugate)
    U_e = U_eo[0].clone()
    U_o = U_eo[1].clone()
    U_e_dag = U_e.permute(1, 0, 2, 3, 4, 5, 6).conj()
    # Initialize dest_o tensor
    dest_o = torch.zeros_like(src_e)
    # Precompute kappa/u_0 factor once
    _factor = _kappa_over_u0(kappa, u_0)
    # Precompute I, gamma, I±gamma on target device/dtype once
    _device = src_e.device
    _dtype = src_e.dtype
    I, gamma_dev = _gamma_tensors(_device, _dtype)
    I_minus_gamma = {wk: I - gamma_dev[wk] for wk in lattice.ward_p_keys}
    I_plus_gamma = {wk: I + gamma_dev[wk] for wk in lattice.ward_p_keys}
    # Precompute eo masks for t_p direction
    t_p_masks = None
    # Apply Wilson-Dirac operator for each direction
    for ward_key in lattice.ward_p_keys:
        ward = lattice.wards[ward_key]
        if verbose:
            print(
                f"PYQCU::DSLASH::WILSON:\n Processing {ward_key} (ward={ward})...")
        # Give eo mask for parity decomposition (computed once and cached)
        if ward_key == 't_p' and t_p_masks is None:
            t_p_masks = (
                tools.give_eo_mask(oootzy_t_p=src_e, eo=0),
                tools.give_eo_mask(oootzy_t_p=src_e, eo=1),
            )
        # Extract gauge field for current direction
        U_e_dag_mu = U_e_dag[..., ward, :, :, :, :]  # [c1, c2, x, y, z, t_p]
        U_o_mu = U_o[..., ward, :, :, :, :]  # [c1, c2, x, y, z, t_p]
        # Term 1: (1 - γ_μ) U_{x,μ} src_{x+μ}
        src_e_plus = _torch.roll(
            src_e, shifts=-1, dims=ward)
        if ward_key == 't_p':
            src_e_plus[..., t_p_masks[1]] = src_e[..., t_p_masks[1]]
        U_o_src_e_plus = _torch.einsum(
            'Ccxyzt,scxyzt->sCxyzt', U_o_mu, src_e_plus)
        term1 = _torch.einsum(
            'Ss,sCxyzt->SCxyzt', I_minus_gamma[ward_key], U_o_src_e_plus)
        # Term 2: (1 + γ_μ) U_{x-μ,μ}^† src_{x-μ}
        src_e_minus = _torch.roll(
            src_e, shifts=1, dims=ward)
        if ward_key == 't_p':
            src_e_minus[..., t_p_masks[0]] = src_e[..., t_p_masks[0]]
        U_e_dag_minus = _torch.roll(
            U_e_dag_mu, shifts=1, dims=ward)
        if ward_key == 't_p':
            U_e_dag_minus[..., t_p_masks[0]] = U_e_dag_mu[..., t_p_masks[0]]
        U_e_dag_src_e_minus = _torch.einsum(
            'Ccxyzt,scxyzt->sCxyzt', U_e_dag_minus, src_e_minus)
        term2 = _torch.einsum(
            'Ss,sCxyzt->SCxyzt', I_plus_gamma[ward_key], U_e_dag_src_e_minus)
        # Combine terms and subtract from dest_o
        hopping = term1 + term2
        dest_o -= _factor * hopping
        if verbose:
            print(
                f"PYQCU::DSLASH::WILSON:\n Hopping term norm: {_torch.norm(hopping).item()}")
    if verbose:
        print("PYQCU::DSLASH::WILSON:\n Dirac operator application complete in oe")
        print(
            f"PYQCU::DSLASH::WILSON:\n Dest_o norm: {_torch.norm(dest_o).item()}")
    return dest_o


def give_hopping_plus(ward: int, U: torch.Tensor, kappa: Optional[torch.Tensor] = torch.Tensor([0.1]),
                      u_0: Optional[torch.Tensor] = torch.Tensor([1.0]), verbose: bool = False,
                      boundary_phase=None, t_boundary=None) -> torch.Tensor:
    ward_key = lattice.ward_keys[ward]
    ward = lattice.wards[ward_key]
    I = lattice.I.to(U.device).type(U.dtype)
    gamma_mu = lattice.gamma[ward].to(U.device).type(U.dtype)
    I_minus_gamma = I - gamma_mu
    if verbose:
        print(f"PYQCU::DSLASH::WILSON:\n give_hopping_{ward_key}_plus......")
    U_mu = U[..., ward, :, :, :, :]
    phase = normalize_boundary_phase(boundary_phase, t_boundary)
    if phase[ward] < 0 and wrap_slice_is_global(ward, at_start=False):
        # The forward hop out of the last slice crosses the global boundary;
        # carry the phase on that link (identical to QUDA negating
        # U[..., L-1, mu] for the temporal direction, generalised per axis).
        U_mu = apply_wrap_sign(U_mu, ward, at_start=False)
    _factor = _kappa_over_u0(kappa, u_0)
    # BACKEND-DIVERGENCE: M_mu^+ = -kappa/u_0 (1 - gamma_mu) ⊗ U_mu, identical to
    # the CUDA/KUPL hopping convention (CUDA expands (1-gamma) inside the dslash
    # kernel; KUPL pre-projects the spinor).  `ward_key`/`ward` mapping and the
    # [3,3,...] U layout must match native (lattice.wards); boundary_phase is
    # folded into the global wrap link above, exactly like QUDA/CUDA/KUPL.
    return - _factor * _torch.einsum(
        'Ss,Ccxyzt->SCscxyzt', I_minus_gamma, U_mu).reshape([12, 12]+list(U.shape[-4:]))  # sc->e


def give_hopping_minus(ward: int, U: torch.Tensor, U_head: Optional[torch.Tensor] = None, kappa: Optional[torch.Tensor] = torch.Tensor([0.1]),
                       u_0: Optional[torch.Tensor] = torch.Tensor([1.0]), verbose: bool = False,
                       boundary_phase=None, t_boundary=None) -> torch.Tensor:
    ward_key = lattice.ward_keys[ward]
    ward = lattice.wards[ward_key]
    I = lattice.I.to(U.device).type(U.dtype)
    gamma_mu = lattice.gamma[ward].to(U.device).type(U.dtype)
    I_plus_gamma = I + gamma_mu
    if verbose:
        print(f"PYQCU::DSLASH::WILSON:\n give_hopping_{ward_key}_minus......")
    U_dag = U.permute(1, 0, 2, 3, 4, 5, 6).conj()
    U_dag_mu = U_dag[..., ward, :, :, :, :]
    U_dag_minus = _torch.roll(U_dag_mu, shifts=1, dims=ward)
    if U_head is not None:
        U_head_dag = U_head.permute(1, 0, 2, 3, 4, 5).conj()
        U_head_dag_mu = U_head_dag[..., ward, :, :, :]
        U_dag_minus[tools.slice_dim(dims_num=6, ward=ward, point=0)
                    ] = U_head_dag_mu.clone()
    phase = normalize_boundary_phase(boundary_phase, t_boundary)
    if phase[ward] < 0 and wrap_slice_is_global(ward, at_start=True):
        # The backward hop out of the first slice reads U_dag at the previous
        # (global last) slice.  The phase is real and squares to 1, so negating
        # the link is the same operation as for the forward case.
        U_dag_minus = apply_wrap_sign(
            U_dag_minus, ward, at_start=True)
    _factor = _kappa_over_u0(kappa, u_0)
    # BACKEND-DIVERGENCE: M_mu^- = -kappa/u_0 (1 + gamma_mu) ⊗ U_mu^dag(x-mu);
    # U_dag_minus needs the preceding rank's tail link (U_head) when the axis is
    # MPI-partitioned — Torch exchanges it in hopping.__init__ via blocking
    # Sendrecv/NumPy.  Same operator as native; only summation order/halo path
    # differ (see module header and _operator.py halo comment).
    return - _factor * _torch.einsum(
        'Ss,Ccxyzt->SCscxyzt', I_plus_gamma, U_dag_minus).reshape([12, 12]+list(U.shape[-4:]))  # sc->e


def give_wilson_plus(ward: int, src: torch.Tensor, hopping: torch.Tensor, src_tail: Optional[torch.Tensor] = None, parity: Optional[int] = None, verbose: bool = False) -> torch.Tensor:
    ward_key = lattice.ward_keys[ward]
    ward = lattice.wards[ward_key]
    if verbose:
        print(f"PYQCU::DSLASH::WILSON:\n give_wilson_{ward_key}_plus......")
    src_plus = _torch.roll(src, shifts=-1, dims=ward)
    if src_tail is not None:
        src_plus[tools.slice_dim(dims_num=5, ward=ward, point=-1)
                 ] = src_tail.clone()
    if parity == 0:
        odd_mask = tools.give_eo_mask(oootzy_t_p=src, eo=1)
        if (src.device.type == 'npu' or force_use_npu) and torch.is_complex(src):
            src_plus.real[..., odd_mask] = src.real[..., odd_mask]
            src_plus.imag[..., odd_mask] = src.imag[..., odd_mask]
        else:
            src_plus[..., odd_mask] = src[..., odd_mask]
    if parity == 1:
        even_mask = tools.give_eo_mask(oootzy_t_p=src, eo=0)
        if (src.device.type == 'npu' or force_use_npu) and torch.is_complex(src):
            src_plus.real[..., even_mask] = src.real[..., even_mask]
            src_plus.imag[..., even_mask] = src.imag[..., even_mask]
        else:
            src_plus[..., even_mask] = src[..., even_mask]
    if tools_Eexyzt_exyzt2Exyzt:
        return tools.Eexyzt_exyzt2Exyzt(Eexyzt=hopping, exyzt=src_plus)
    else:
        return _torch.einsum(
            'Eexyzt,exyzt->Exyzt', hopping, src_plus)


def give_wilson_minus(ward: int, src: torch.Tensor, hopping: torch.Tensor, src_head: Optional[torch.Tensor] = None, parity: Optional[int] = None, verbose: bool = False) -> torch.Tensor:
    ward_key = lattice.ward_keys[ward]
    ward = lattice.wards[ward_key]
    if verbose:
        print(f"PYQCU::DSLASH::WILSON:\n give_wilson_{ward_key}_minus......")
    src_minus = _torch.roll(src, shifts=1, dims=ward)
    if src_head is not None:
        src_minus[tools.slice_dim(dims_num=5, ward=ward, point=0)
                  ] = src_head.clone()
    if parity == 0:
        even_mask = tools.give_eo_mask(oootzy_t_p=src, eo=0)
        if (src.device.type == 'npu' or force_use_npu) and torch.is_complex(src):
            src_minus.real[..., even_mask] = src.real[..., even_mask]
            src_minus.imag[..., even_mask] = src.imag[..., even_mask]
        else:
            src_minus[..., even_mask] = src[..., even_mask]
    if parity == 1:
        odd_mask = tools.give_eo_mask(oootzy_t_p=src, eo=1)
        if (src.device.type == 'npu' or force_use_npu) and torch.is_complex(src):
            src_minus.real[..., odd_mask] = src.real[..., odd_mask]
            src_minus.imag[..., odd_mask] = src.imag[..., odd_mask]
        else:
            src_minus[..., odd_mask] = src[..., odd_mask]
    if tools_Eexyzt_exyzt2Exyzt:
        return tools.Eexyzt_exyzt2Exyzt(Eexyzt=hopping, exyzt=src_minus)
    else:
        return _torch.einsum(
            'Eexyzt,exyzt->Exyzt', hopping, src_minus)
