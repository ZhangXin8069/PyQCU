"""HDF5 持久化回归：``save_tensor_h5`` 的往返与可选 chunk/压缩。

覆盖两件事：

1. 默认参数与历史行为逐位一致（连续数据集、无压缩），任何调用方都不用改；
2. 显式 ``chunks``/``compression`` 生效且往返逐位相等——全零/低熵张量的
   磁盘占用显著下降（LU/源场缓存常是这种形状）。
"""
import h5py
import numpy as np
import torch

from pyqcu.tools._io import load_tensor_h5, save_tensor_h5


def test_save_tensor_h5_default_is_contiguous_roundtrip(tmp_path):
    """默认保存不引入 chunk/压缩，读回与原张量逐位相同。"""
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
    """显式 chunk + gzip 生效，稀疏张量文件显著变小且数据逐位保留。"""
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
    """dataset 名与复数 dtype 原样往返（缓存文件按 dataset 分槽）。"""
    tensor = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2, 1, 1, 1)
    path = tmp_path / "named.h5"
    save_tensor_h5(tensor, str(path), dataset="coarse_op")
    with h5py.File(path, "r") as handle:
        assert list(handle.keys()) == ["coarse_op"]
        assert handle["coarse_op"].dtype == np.dtype(np.float32)
    loaded = load_tensor_h5(str(path), dataset="coarse_op")
    assert loaded.dtype == torch.float32
    assert torch.equal(loaded, tensor)
