# 格式转换

PyQCU 与 PyQUDA 用不同的轴顺序保存同一套物理量。转换函数位于
`pyqcu.tools`，**不导入任何后端、不初始化 MPI**，因此可以在登录节点或预处理
步骤中独立运行。

## 维度顺序

| 对象 | PyQCU HDF5 | PyQUDA/QDP | LIME |
|---|---|---|---|
| 规范场 | `[color,color,dir,X,Y,Z,T]` | `[dir,T,Z,Y,X,color,color]` | QDP gauge |
| 源 / 解（full） | `[spin,color,X,Y,Z,T]` | `[T,Z,Y,X,spin,color]` | — |
| 源 / 解（parity） | — | `[parity,T,Z,Y,X/2,spin,color]` | — |
| Laplace 本征矢 | `[color,X,Y,Z]` | `[Z,Y,X,color]` | — |

HDF5 始终在数据集 `data` 中保存 **PyQCU canonical** 布局；`layout` 参数只
控制 NPY/NPZ 和 LIME 载荷。`.lime` 只存规范场；源和本征矢用 HDF5/NPY/NPZ。

## Python API

```python
# docs-skip: reads external gauge/source files supplied by the user
from pyqcu import tools

# LIME/QDP gauge -> canonical [3,3,4,X,Y,Z,T]
gauge, meta = tools.read_gauge("conf.lime")
tools.write_gauge("conf.h5", gauge)                 # PyQCU HDF5
tools.write_gauge("conf_qdp.npy", gauge, layout="qdp")
tools.write_gauge("conf_qdp.npz", gauge, layout="qdp")

# source/dest: canonical [4,3,X,Y,Z,T] <-> full or parity QDP
source, _ = tools.read_fermion("src.npy", layout="qdp")
tools.write_fermion("src.h5", source)
tools.write_fermion("src_parity.npz", source, layout="qdp_compressed")

# Laplace eigenvector: canonical [3,X,Y,Z] <-> QDP [Z,Y,X,3]
eigen, _ = tools.read_laplace_eigen("eig.npz", layout="qdp")
tools.write_laplace_eigen("eig.h5", eigen)
```

`read_*` 返回 `(array, metadata)`；`write_*` 接受任一公开布局并输出指定
布局。`canonical_gauge`、`canonical_fermion`、`qcu_gauge_to_qdp`、
`qdp_gauge_to_qcu` 以及 fermion/eigenvector 的成对函数也已导出，供只需要
数组变换的调用方使用。

## 命令行

```bash
python -m pyqcu.tools.convert --kind gauge \
  --input conf.lime --output conf.h5
python -m pyqcu.tools.convert --kind source \
  --input src.npy --input-layout qdp --output src.h5
python -m pyqcu.tools.convert --kind laplace-eigen \
  --input eig.npz --output eig.h5
```

后缀不是 `.h5`、`.hdf5`、`.npy`、`.npz`、`.lime` 时用
`--input-format`/`--output-format`；NPZ/HDF5 非默认数据集名用
`--key`/`--output-key`。`--kind dest` 是 `source` 的别名。

## 往返检查

```python
import numpy as np
from pyqcu import tools

gauge = np.zeros((3, 3, 4, 4, 4, 4, 8), dtype=np.complex128)
qdp = tools.qcu_gauge_to_qdp(gauge)
assert np.array_equal(tools.qdp_gauge_to_qcu(qdp), gauge)
```

除 LIME 写入时的复数端序/类型转换外，所有转换都是精确的轴置换；写回再读出
得到相同数值。
