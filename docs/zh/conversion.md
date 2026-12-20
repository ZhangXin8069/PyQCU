# 格式转换

PyQCU 与 PyQUDA 用不同轴序存储相同物理量。根生产辅助函数（`pyqcu.get_*`、
`pyqcu.save_*`）封装 `pyqcu.tools` 转换内核，**不导入**原生后端，可在登录节点
运行。下面每个 Python 代码块都上下文完整、可独立运行。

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

示例写出规范 HDF5/LIME/NPY 文件，用根辅助函数转换 QDP/PyQUDA 布局与奇偶拆分，
并检查往返值：

```python
import tempfile
from pathlib import Path

import numpy as np
import pyqcu

lat = (4, 4, 4, 8)
rng = np.random.default_rng(17)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    pyqcu.save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC(
        gauge, directory / "conf.lime", csw=1.160920226,
        reference_mass=-0.277)
    gauge_from_lime = pyqcu.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
        directory / "conf.lime")
    pyqcu.save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT(
        gauge_from_lime, directory / "conf.h5",
        dataset="data")
    pyqcu.save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT(
        source, directory / "src.npy")
    gauge_h5 = pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
        directory / "conf.h5")
    source_read = pyqcu.get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT(
        directory / "src.npy")
    qdp_gauge = pyqcu.get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT(
        gauge)
    gauge_back = pyqcu.get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DPTZYXCC(
        qdp_gauge)
    tz_gauge = pyqcu.get_whole_gauge_in_DTZYXCC_from_whole_gauge_in_CCDXYZT(
        gauge)
    tz_back = pyqcu.get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DTZYXCC(
        tz_gauge)
    lime_layout = pyqcu.get_whole_gauge_in_TZYXSCC_from_whole_gauge_in_CCDXYZT(
        gauge)
    lime_back = pyqcu.get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_TZYXSCC(
        lime_layout)
    qdp_fermion = pyqcu.get_whole_fermion_in_TZYXSC_from_whole_fermion_in_SCXYZT(
        source)
    fermion_back = pyqcu.get_whole_fermion_in_SCXYZT_from_whole_fermion_in_TZYXSC(
        qdp_fermion)
    parity_fermion = pyqcu.get_whole_fermion_in_PTZYXSC_from_whole_fermion_in_SCXYZT(
        source)
    parity_back = pyqcu.get_whole_fermion_in_SCXYZT_from_whole_fermion_in_PTZYXSC(
        parity_fermion)
    assert np.allclose(gauge_from_lime, gauge)
    assert np.array_equal(gauge_h5, gauge)
    assert np.array_equal(source_read, source)
    assert np.array_equal(gauge_back, gauge)
    assert np.array_equal(tz_back, gauge)
    assert np.array_equal(lime_back, gauge)
    assert np.array_equal(fermion_back, source)
    assert np.array_equal(parity_back, source)
```

`read_*` 返回 `(array, metadata)`；`write_*` 接受任一种公共布局并写出请求的
布局。`canonical_gauge`、`canonical_fermion`、`qcu_gauge_to_qdp`、
`qdp_gauge_to_qcu` 以及费米子/本征矢转换对都直接导出，便于只做数组变换。

## 原生奇偶布局

原生 KUPL/CUDA ABI 使用奇偶拆分、时间压缩布局
`[2, ..., X, Y, Z, T/2]`：规范场 `[2,3,3,4,X,Y,Z,T/2]`，费米子
`[2,4,3,X,Y,Z,T/2]`。请使用辅助函数而不是手工 reshape：

```python
import pyqcu
import pyqcu.cann as torch

device = torch.device("cpu")
field = torch.randn((4, 3, 4, 4, 4, 8), dtype=torch.complex64,
                    device=device)
parity = pyqcu.get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt(
    field)
assert tuple(parity.shape) == (2, 4, 3, 4, 4, 4, 4)
restored = pyqcu.get_fermion_in_SCxyzt_from_parity_split_fermion_in_PSCxyzt(
    parity)
assert pyqcu.get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT(
    restored, field) == 0.0
gauge = torch.randn((3, 3, 4, 4, 4, 4, 8), dtype=torch.complex64,
                    device=device)
gauge_parity = pyqcu.get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt(
    gauge)
assert tuple(gauge_parity.shape) == (2, 3, 3, 4, 4, 4, 4, 4)
gauge_restored = pyqcu.get_gauge_in_CCDxyzt_from_parity_split_gauge_in_PCCDxyzt(
    gauge_parity)
assert float((gauge_restored - gauge).abs().max()) == 0.0
```

**不要**把 QUDA/QDP 费米子直接 reshape 成 PyQCU 奇偶布局：棋盘奇偶约定和
压缩轴约定必须一致。边界相位独立于规范场数组。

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

所有根转换都是精确轴置换；LIME 存储双精度 link，因此 write/read 往返在双精度
内一致。最小数组检查：

```python
import numpy as np
import pyqcu

gauge = np.zeros((3, 3, 4, 4, 4, 4, 8), dtype=np.complex128)
qdp = pyqcu.get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT(gauge)
gauge_back = pyqcu.get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DPTZYXCC(qdp)
assert np.array_equal(gauge_back, gauge)
```
