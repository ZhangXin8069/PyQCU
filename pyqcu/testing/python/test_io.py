"""HDF5 persistence regression: round-trip and optional chunk/compression for
``save_tensor_h5``.

Covers two things:

1. Default arguments remain bit-identical to historical behavior (contiguous
   dataset, no compression), so no caller needs to change;
2. Explicit ``chunks``/``compression`` take effect and round-trip bit-exactly —
   all-zero/low-entropy tensors use markedly less disk space (LU/source-field
   caches often have this shape).
"""
import h5py
import numpy as np
import torch

from pyqcu.tools._io import load_tensor_h5, save_tensor_h5


def test_save_tensor_h5_default_is_contiguous_roundtrip(tmp_path):
    """Default save introduces neither chunks nor compression; reading back matches the original tensor bit-for-bit."""
    tensor = (torch.randn(2, 3, 4, 4, 4, 8, dtype=torch.float64)
              + 1j * torch.randn(2, 3, 4, 4, 4, 8, dtype=torch.float64))
    path = tmp_path / "default.h5"
    save_tensor_h5(tensor, str(path))

    with h5py.File(path, "r") as handle:
        dataset = handle["data"]
        assert dataset.chunks is None
        assert dataset.compression is None

    loaded = load_tensor_h5(str(path))
    assert torch.equal(loaded, tensor)


def test_save_tensor_h5_chunks_and_compression_roundtrip(tmp_path):
    """Explicit chunks + gzip take effect: the sparse tensor file shrinks substantially and data is preserved bit-for-bit."""
    tensor = torch.zeros(4, 3, 8, 8, 8, 16, dtype=torch.complex128)
    tensor[1, 2, 0, 0, 0, 0] = 3.0 - 4.0j
    plain_path = tmp_path / "plain.h5"
    packed_path = tmp_path / "packed.h5"
    save_tensor_h5(tensor, str(plain_path))
    save_tensor_h5(tensor, str(packed_path), chunks=(4, 3, 8, 8, 8, 4),
                   compression="gzip", compression_opts=1)

    with h5py.File(packed_path, "r") as handle:
        dataset = handle["data"]
        assert dataset.chunks == (4, 3, 8, 8, 8, 4)
        assert dataset.compression == "gzip"
        assert dataset.compression_opts == 1
    assert packed_path.stat().st_size < plain_path.stat().st_size

    loaded = load_tensor_h5(str(packed_path))
    assert torch.equal(loaded, tensor)


def test_save_tensor_h5_dataset_name_and_dtype(tmp_path):
    """Dataset name and complex dtype round-trip unchanged (cache files are slotted by dataset)."""
    tensor = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2, 1, 1, 1)
    path = tmp_path / "named.h5"
    save_tensor_h5(tensor, str(path), dataset="coarse_op")
    with h5py.File(path, "r") as handle:
        assert list(handle.keys()) == ["coarse_op"]
        assert handle["coarse_op"].dtype == np.dtype(np.float32)
    loaded = load_tensor_h5(str(path), dataset="coarse_op")
    assert loaded.dtype == torch.float32
    assert torch.equal(loaded, tensor)
