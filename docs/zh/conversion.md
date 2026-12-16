# 格式转换

PyQCU 与 PyQUDA 用不同轴序存储相同物理量。转换函数位于 `pyqcu.tools`，
**不**导入后端也不初始化 MPI，因此可在登录节点或预处理步骤中使用。下面每个
Python 代码块都上下文完整、可独立运行。

## 维度顺序

| 对象 | PyQCU 规范 / HDF5 `data` | PyQUDA / QDP | LIME |
|---|---|---|---|
| 规范场 | `[color,color,dir,X,Y,Z,T]` | `[dir,T,Z,Y,X,color,color]` | QDP 规范场数据 |
| 费米子（完整） | `[spin,color,X,Y,Z,T]` | `[T,Z,Y,X,spin,color]` | — |
| 费米子（奇偶压缩） | — | `[2,T,Z,Y,X/2,spin,color]` | — |
| Laplace 本征矢 | `[color,X,Y,Z]` | `[Z,Y,X,color]` | — |
| 批量费米子 | `[B,spin,color,X,Y,Z,T]` | — | — |

HDF5 始终在数据集 `data` 中保存 **PyQCU 规范**布局；`layout` 参数控制
NPY/NPZ 与 LIME 数据。`.lime` 是仅用于规范场的 SciDAC/LIME 容器；源与
本征矢使用 HDF5/NPY/NPZ。

## 完整 Python 转换示例

示例写入规范 HDF5、LIME、QDP NPY、完整与奇偶压缩 QDP 费米子以及 QDP
本征矢，然后逐个读回并断言往返数值一致：

```python
import tempfile
from pathlib import Path

import numpy as np
from pyqcu import tools

lat = (4, 4, 4, 8)
rng = np.random.default_rng(17)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
eigen = (rng.normal(size=(3, 4, 4, 4))
         + 1j * rng.normal(size=(3, 4, 4, 4))).astype(np.complex128)

with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)

    # LIME/QDP gauge -> canonical HDF5 -> QDP NPY/NPZ
    tools.write_gauge(directory / "conf.lime", gauge,
                      csw=1.160920226, reference_mass=-0.277)
    gauge_canon, lime_meta = tools.read_gauge(directory / "conf.lime")
    assert tuple(lime_meta["lattice_xyzt"]) == lat
    assert abs(float(lime_meta["csw"]) - 1.160920226) < 1e-12
    assert np.allclose(gauge_canon, gauge)
    tools.write_gauge(directory / "conf.h5", gauge_canon,
                      metadata={"csw": 1.160920226,
                                "reference_mass": -0.277})
    tools.write_gauge(directory / "conf_qdp.npy", gauge_canon, layout="qdp")
    tools.write_gauge(directory / "conf_qdp.npz", gauge_canon, layout="qdp")
    gauge_h5, h5_meta = tools.read_gauge(directory / "conf.h5")
    gauge_npy, _ = tools.read_gauge(directory / "conf_qdp.npy", layout="qdp")
    gauge_npz, _ = tools.read_gauge(directory / "conf_qdp.npz", layout="qdp")
    assert np.array_equal(gauge_h5, gauge)
    assert np.array_equal(gauge_npy, gauge)
    assert np.array_equal(gauge_npz, gauge)
    assert abs(float(h5_meta["csw"]) - 1.160920226) < 1e-12

    # Source/dest: full and parity-compressed QDP
    tools.write_fermion(directory / "src_qdp.npy", source, layout="qdp")
    source_full, _ = tools.read_fermion(
        directory / "src_qdp.npy", layout="qdp")
    assert np.array_equal(source_full, source)
    tools.write_fermion(directory / "src_parity.npz", source,
                        layout="qdp_compressed")
    source_parity, _ = tools.read_fermion(
        directory / "src_parity.npz", layout="qdp_compressed")
    assert np.array_equal(source_parity, source)

    # Laplace eigenvector: canonical [3,X,Y,Z] <-> QDP [Z,Y,X,3]
    tools.write_laplace_eigen(directory / "eig_qdp.npz", eigen, layout="qdp")
    eigen_out, _ = tools.read_laplace_eigen(
        directory / "eig_qdp.npz", layout="qdp")
    assert np.array_equal(eigen_out, eigen)
    tools.write_laplace_eigen(directory / "eig.h5", eigen, layout="qcu")
    eigen_h5, _ = tools.read_laplace_eigen(directory / "eig.h5")
    assert np.array_equal(eigen_h5, eigen)
```

`read_*` 返回 `(array, metadata)`；`write_*` 接受任一种公共布局并写出请求的
布局。`canonical_gauge`、`canonical_fermion`、`qcu_gauge_to_qdp`、
`qdp_gauge_to_qcu` 以及费米子/本征矢转换对都直接导出，便于只做数组变换。

## 原生奇偶布局

原生 KUPL/CUDA ABI 使用奇偶拆分、时间压缩布局
`[2, ..., X, Y, Z, T/2]`：规范场 `[2,3,3,4,X,Y,Z,T/2]`，费米子
`[2,4,3,X,Y,Z,T/2]`。请使用辅助函数而不是手工 reshape：

```python
import pyqcu.cann as torch
from pyqcu import tools

device = torch.device("cpu")
field = torch.randn((4, 3, 4, 4, 4, 8), dtype=torch.complex64,
                    device=device)
gauge = torch.randn((3, 3, 4, 4, 4, 4, 8), dtype=torch.complex64,
                    device=device)
field_parity = tools.oooxyzt2poooxyzt(field)
gauge_parity = tools.oooxyzt2poooxyzt(gauge)
assert tuple(field_parity.shape) == (2, 4, 3, 4, 4, 4, 4)
assert tuple(gauge_parity.shape) == (2, 3, 3, 4, 4, 4, 4, 4)
assert tools.norm(tools.poooxyzt2oooxyzt(field_parity) - field) == 0.0
assert tools.norm(tools.poooxyzt2oooxyzt(gauge_parity) - gauge) == 0.0
```

**不要**把 QUDA/QDP 费米子直接 reshape 成 PyQCU 奇偶布局：棋盘奇偶约定与
压缩时间轴必须一致。边界相位独立于规范场数组，通过
`tools.encode_boundary_phase(phase)` 写入 `set_ptrs[100]`。

## 命令行

```bash
python -m pyqcu.tools.convert --kind gauge \
  --input conf.lime --output conf.h5
python -m pyqcu.tools.convert --kind source \
  --input src_qdp.npy --input-layout qdp --output src.h5
python -m pyqcu.tools.convert --kind source \
  --input src.h5 --output src_qdp_parity.npz --output-layout qdp_compressed
python -m pyqcu.tools.convert --kind laplace-eigen \
  --input eig_qdp.npz --input-layout qdp --output eig.h5
```

后缀不是 `.h5`、`.hdf5`、`.npy`、`.npz`、`.lime` 之一时使用
`--input-format`/`--output-format`；非默认 NPZ/HDF5 数据集名用
`--key`/`--output-key`。`--kind dest` 是 `source` 的别名。

## 多 rank 与张量辅助函数

* `tools.gridoooxyzt2hdf5oooxyzt(tensor, path, lat_size)` 通过 MPI-IO 把各
  rank 局部块写入全局 HDF5 数据集 `data`（MPI-IO 不可用时退化为 gather）；
  `tools.hdf5oooxyzt2gridoooxyzt(path, lat_size, device)` 只读取本 rank 局部块。
* `tools.save_tensor_h5(tensor, path)` / `tools.load_tensor_h5(path)` 每次调用
  打开独立文件句柄（线程安全），在 HDF5 `data` 中保留张量形状（包括批量前缀
  轴）。
* `tools.whole_xyzt2local_xyzt` 与 `tools.local_xyzt2whole_xyzt` 对任意带
  四维 `xyzt` 后缀的全局张量分发/收集 rank 局部块；完整可运行示例见
  {doc}`usage`。

## 往返检查

除 LIME 的磁盘复数端序/类型转换（LIME 以双精度存储 link）外，所有转换都是
精确轴置换；写/读往返返回相同数值（精度以内）。最小数组检查：

```python
import numpy as np
from pyqcu import tools

gauge = np.zeros((3, 3, 4, 4, 4, 4, 8), dtype=np.complex128)
qdp = tools.qcu_gauge_to_qdp(gauge)
assert np.array_equal(tools.qdp_gauge_to_qcu(qdp), gauge)
```
