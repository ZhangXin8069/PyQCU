# Acknowledgements

PyQCU re-implements algorithms and workflows that were first published by
others, and it runs on open-source numerical, compiler and documentation
software. We are grateful to all authors and maintainers listed below.

This page is intentionally the first page of the site: the reference code and
the reference Git repositories that informed PyQCU are acknowledged here, up
front, rather than being scattered through the documentation.

## Reference code

The `refer/` tree of the source repository archives reference codes and
workflows from the lattice-QCD community:

### `refer/huzc/`

PyQUDA reference scripts (`main_pion_C2.py`, `quda_mg.py`) and the
PyQCU-versus-PyQUDA production comparison harness: unified LIME/array inputs,
QUDA/PyQCU layout conversion, independent residual gates and the annotated
measurement workbook.

### `refer/sush/`

The distillation and perambulator workflow and the `lqcddb` conventions, from
the lattice-QCD group at the Institute of Modern Physics, Chinese Academy of
Sciences.

### `refer/kunpeng/`

Kunpeng/HPCKit installation, development and migration guides and the LX2
stream-source reference used for the KUPL CPU backend.

### `refer/git-rep/`

Fixed-commit Git submodules used as software references and comparison
targets:

- `DDalphaAMG` — Wilson–Clover algebraic multigrid.
- `DDalphaAMG-SM` — two-dimensional Schwinger-model algebraic multigrid.
- `PyQUDA` — Python/Cython wrapper around QUDA.
- `quda` — NVIDIA GPU lattice-QCD library.
- `kuqcd` — Kunpeng CPU lattice-QCD reference implementation.

The upstream URLs, pinned commits and purpose of each repository are recorded
in `refer/git-rep/README.md`.

## Open-source software

PyQCU builds on the following open-source projects:

- **QUDA** and **PyQUDA** — GPU multigrid and Dirac-operator reference and
  performance comparison target.
- **DDalphaAMG** and **DDalphaAMG-SM** — algebraic multigrid references.
- **DTK / ROCm HIP** and **CUDA** — Hygon DCU and NVIDIA GPU toolchains.
- **Open MPI / HPC-X** and **MPI** implementations — distributed-memory
  execution and halo exchange.
- **PyTorch** and **CANN** — Torch/CANN backend kernels and tensor runtime.
- **NumPy**, **h5py**, **Cython**, **SciPy** and **OpenBLAS** — numerical and
  I/O foundations.
- **Sphinx**, **MyST-Parser** and **Read the Docs** — this documentation.

## With our thanks

Our thanks go to the lattice-QCD groups and authors who published the
reference codes, workflows and notes archived under `refer/`, and to every
author and maintainer of the open-source projects listed above. Making
software and documentation openly available is what let PyQCU be re-derived,
checked and corrected against independent implementations; any remaining
error is ours alone.
