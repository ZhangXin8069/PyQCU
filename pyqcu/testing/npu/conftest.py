import torch


def _enable_cpu_emulation() -> None:
    import pyqcu.cann as _cann
    from pyqcu.dslash import _wilson as _wilson
    from pyqcu.smear import _stout as _stout
    from pyqcu.tools import _define as _tools_define
    from pyqcu.tools import _multigrid as _tools_multigrid

    _cann.force_use_npu = True
    _wilson.force_use_npu = True
    _stout.force_use_npu = True
    _tools_define.force_use_npu = True
    _tools_multigrid.force_use_npu = True


def _select_device() -> torch.device:
    try:
        import torch_npu  # noqa: F401
        return torch.device("npu")
    except Exception as exc:
        _enable_cpu_emulation()
        print(
            "PYQCU::NPU::CONFTEST:\n"
            f" torch_npu unavailable or npu device unsupported: {exc}\n"
            "PYQCU::NPU::CONFTEST:\n"
            " using CPU emulation via force_use_npu=True"
        )
        return torch.device("cpu")


def _check_stout_npu_parity() -> None:
    """stout's NPU parity branch must be bitwise identical to the standard branch.

    Regression guard: before the 2026-12-02 fix, f2 was handled as f1 (real part negated),
    producing an incorrect exp(iQ) at field points with c0<0; under a real staple, c0<0 affects about half the field points.
    Authoritative formula: QUDA include/quda_matrix.h:955-959.
    """
    from pyqcu.smear import stout_smear
    from pyqcu.torch.smear import _stout

    torch.manual_seed(0)
    lat = (2, 2, 2, 2)
    shape = (4,) + lat + (3, 3)
    herm = torch.randn(*shape, dtype=torch.complex128)
    herm = (herm + herm.conj().transpose(-1, -2)) / 2
    eye = torch.eye(3, dtype=torch.complex128)
    traceless = herm - eye * torch.diagonal(herm, dim1=-2, dim2=-1).sum(-1)[..., None, None] / 3
    values, vectors = torch.linalg.eig(1j * traceless)
    gauge = ((vectors * torch.exp(values)[..., None, :]) @ torch.linalg.inv(vectors)).to(torch.complex64)
    gauge = gauge.permute(5, 6, 0, 1, 2, 3, 4).contiguous()

    saved = _stout.force_use_npu
    try:
        _stout.force_use_npu = False
        reference = stout_smear(gauge.clone(), nstep=2, rho=0.125)
        _stout.force_use_npu = True
        emulated = stout_smear(gauge.clone(), nstep=2, rho=0.125)
    finally:
        _stout.force_use_npu = saved

    deviation = (emulated - reference).abs().max().item()
    if deviation > 1e-6:
        raise AssertionError(f"stout NPU parity mismatch: max|diff|={deviation:.3e}")


def main() -> int:
    from pyqcu.testing import test_solver

    device = _select_device()
    test_solver(
        kind="wilson",
        method="multigrid",
        dtype=torch.complex64,
        lat_size=[8, 8, 8, 16],
        device=device,
        support_parity=True,
    )
    _check_stout_npu_parity()
    return 0


if __name__ == "__main__":
    main()
