"""PyQCU: CUDA/DCU/KUPL-accelerated lattice-QCD operators and solvers.

Public subpackages
------------------

* :mod:`pyqcu.api` — backend-neutral configuration, results, and Protocols.
* :mod:`pyqcu.lattice` — gamma/Gell-Mann matrices, SU(3) checks, gauge and
  source generation.
* :mod:`pyqcu.torch` — Torch/CANN dslash, smearing, solvers, and tools.
* :mod:`pyqcu.kupl` — ctypes binding and multigrid wrappers for the KUPL CPU
  library.
* :mod:`pyqcu.cuda` — Cython bridge, runtime, and multigrid wrappers for
  CUDA/DCU.
* :mod:`pyqcu.solver` — unified Krylov and Multigrid selectors across
  backends.
* :mod:`pyqcu.tools` — MPI/layout, HDF5, environment, budget, and plotting
  helpers.
* :mod:`pyqcu.test` — shipped tier-0 correctness gates
  (``python -m pyqcu.test --quick``).

The Torch path is always available; KUPL and CUDA/DCU are optional native
libraries reported by ``python -m pyqcu --json``.  See ``docs/en/quickstart.md``
for a runnable first solve.
"""

__version__ = "0.1.27"

__all__ = ["__version__"]
