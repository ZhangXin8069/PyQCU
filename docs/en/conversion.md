# Format conversion

PyQCU and PyQUDA store the same physics with different axis orders.  The
conversion helpers live in `pyqcu.tools` and do **not** import a backend or
initialize MPI, so they work on a login node and in a preprocessing step.
Every Python block below is self-contained and runnable.

## Dimension orders

| Object | PyQCU canonical / HDF5 `data` | PyQUDA / QDP | LIME |
|---|---|---|---|
| Gauge | `[color,color,dir,X,Y,Z,T]` | `[dir,T,Z,Y,X,color,color]` | QDP gauge payload |
| Fermion (full) | `[spin,color,X,Y,Z,T]` | `[T,Z,Y,X,spin,color]` | — |
| Fermion (parity-compressed) | — | `[2,T,Z,Y,X/2,spin,color]` | — |
| Laplace eigenvector | `[color,X,Y,Z]` | `[Z,Y,X,color]` | — |
| Batch fermion | `[B,spin,color,X,Y,Z,T]` | — | — |

HDF5 always stores the **PyQCU canonical** layout in dataset `data`; the
`layout` argument controls NPY/NPZ and LIME payloads.  `.lime` is a gauge-only
container (SciDAC/LIME); sources and eigenvectors use HDF5/NPY/NPZ.

## Complete Python conversion example

The example writes canonical HDF5, LIME, QDP NPY, full and parity-compressed
QDP fermions, and QDP eigenvectors, then reads each file back and checks
round-trip values:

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

`read_*` returns `(array, metadata)`; `write_*` accepts either public layout
and emits the requested one.  `canonical_gauge`, `canonical_fermion`,
`qcu_gauge_to_qdp`, `qdp_gauge_to_qcu`, and the fermion/eigenvector pairs are
exported for callers that want only the array transformation.

## Native parity layout

The native KUPL/CUDA ABI uses the parity-split time-compressed layout
`[2, ..., X, Y, Z, T/2]`: gauge `[2,3,3,4,X,Y,Z,T/2]`, fermion
`[2,4,3,X,Y,Z,T/2]`.  Use the helpers instead of reshaping arrays manually:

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

Do **not** reshape a QUDA/QDP fermion directly into PyQCU parity layout: the
checkerboard parity convention and the compressed time axis must match.  The
boundary phase is separate from the gauge array and is encoded with
`tools.encode_boundary_phase(phase)` into `set_ptrs[100]`.

## Command line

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

Use `--input-format`/`--output-format` when the suffix is not one of
`.h5`, `.hdf5`, `.npy`, `.npz`, `.lime`, and `--key`/`--output-key` for a
non-default NPZ/HDF5 dataset name.  `--kind dest` is an alias of `source`.

## Multi-rank and tensor helpers

* `tools.gridoooxyzt2hdf5oooxyzt(tensor, path, lat_size)` writes rank-local
  blocks into a global HDF5 dataset `data` with MPI-IO (fallback gather when
  MPI-IO is unavailable); `tools.hdf5oooxyzt2gridoooxyzt(path, lat_size,
  device)` reads only this rank's local slab.
* `tools.save_tensor_h5(tensor, path)` / `tools.load_tensor_h5(path)` open a
  fresh file handle per call (thread-safe) and preserve the tensor shape
  (including a leading batch axis) under HDF5 `data`.
* `tools.whole_xyzt2local_xyzt` and `tools.local_xyzt2whole_xyzt` scatter and
  gather rank slabs of any global tensor with a four-dimensional `xyzt`
  suffix; see {doc}`usage` for a complete runnable example.

## Round-trip checks

All conversions are exact axis permutations, except LIME's on-disk
complex endianness/type conversion (LIME stores double-precision links); a
write/read round trip returns the same values up to that precision.  A
minimal array-only check:

```python
import numpy as np
from pyqcu import tools

gauge = np.zeros((3, 3, 4, 4, 4, 4, 8), dtype=np.complex128)
qdp = tools.qcu_gauge_to_qdp(gauge)
assert np.array_equal(tools.qdp_gauge_to_qcu(qdp), gauge)
```
