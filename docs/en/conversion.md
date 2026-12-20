# Format conversion

PyQCU and PyQUDA store the same physics with different axis orders.  The
root production helpers (`pyqcu.get_*`, `pyqcu.save_*`) wrap the `pyqcu.tools`
conversion kernels, do **not** import a native backend and work on a login
node.  Every Python block below is self-contained and runnable.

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

The example writes canonical HDF5/LIME/NPY files, converts root layouts for
QDP/PyQUDA and parity splits, then checks round-trip values:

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

Each root `get_*_from_*` helper is a pure array transformation preserving
NumPy/Torch container and device; each `save_*` helper writes atomically and
never mutates the caller's array.

## Native parity layout

The native KUPL/CUDA ABI uses the parity-split layout
`[2, ..., X, Y, Z, T/2]`: gauge `[2,3,3,4,X,Y,Z,T/2]`, fermion
`[2,4,3,X,Y,Z,T/2]`.  Use the root parity helpers instead of reshaping arrays
manually:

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

Do **not** reshape a QUDA/QDP fermion directly into PyQCU parity layout: the
checkerboard parity convention and the compressed axis convention must match.
The boundary phase is separate from the gauge array.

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

All root conversions are exact axis permutations; LIME stores
double-precision links so its write/read round trip matches to double
precision.  A minimal array-only root check:

```python
import numpy as np
import pyqcu

gauge = np.zeros((3, 3, 4, 4, 4, 4, 8), dtype=np.complex128)
qdp = pyqcu.get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT(gauge)
gauge_back = pyqcu.get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DPTZYXCC(qdp)
assert np.array_equal(gauge_back, gauge)
```
