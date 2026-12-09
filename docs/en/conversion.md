# Format conversion

PyQCU and PyQUDA store the same physics with different axis orders. The
conversion helpers live in `pyqcu.tools` and do **not** import a backend or
initialize MPI, so they work on a login node and in a preprocessing step.

## Dimension orders

| Object | PyQCU HDF5 | PyQUDA/QDP | LIME |
|---|---|---|---|
| Gauge | `[color,color,dir,X,Y,Z,T]` | `[dir,T,Z,Y,X,color,color]` | QDP gauge |
| Source / dest (full) | `[spin,color,X,Y,Z,T]` | `[T,Z,Y,X,spin,color]` | — |
| Source / dest (parity) | — | `[parity,T,Z,Y,X/2,spin,color]` | — |
| Laplace eigenvector | `[color,X,Y,Z]` | `[Z,Y,X,color]` | — |

HDF5 always stores the **PyQCU canonical** layout in dataset `data`; the
`layout` argument controls NPY/NPZ and LIME payloads. `.lime` is a gauge-only
container; sources and eigenvectors use HDF5/NPY/NPZ.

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

`read_*` returns `(array, metadata)`; `write_*` accepts either public layout
and emits the requested one. `canonical_gauge`, `canonical_fermion`,
`qcu_gauge_to_qdp`, `qdp_gauge_to_qcu`, and the fermion/eigenvector pairs are
exported for callers that want only the array transformation.

## Command line

```bash
python -m pyqcu.tools.convert --kind gauge \
  --input conf.lime --output conf.h5
python -m pyqcu.tools.convert --kind source \
  --input src.npy --input-layout qdp --output src.h5
python -m pyqcu.tools.convert --kind laplace-eigen \
  --input eig.npz --output eig.h5
```

Use `--input-format`/`--output-format` when the suffix is not one of
`.h5`, `.hdf5`, `.npy`, `.npz`, `.lime`, and `--key`/`--output-key` for a
non-default NPZ/HDF5 dataset name. `--kind dest` is an alias of `source`.

## Round-trip checks

```python
import numpy as np
from pyqcu import tools

gauge = np.zeros((3, 3, 4, 4, 4, 4, 8), dtype=np.complex128)
qdp = tools.qcu_gauge_to_qdp(gauge)
assert np.array_equal(tools.qdp_gauge_to_qcu(qdp), gauge)
```

All conversions are exact (axis permutations), except LIME's on-disk complex
endianness/type conversion; a write/read round trip returns the same values.
