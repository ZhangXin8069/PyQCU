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

__version__ = "0.2.0"

# Lazy top-level production facade: importing ``pyqcu`` alone stays light
# (``python -m pyqcu --json`` and ``pyqcu.test --list`` do not pull Torch or
# NumPy).  Attributes resolve on first access.
_LAZY_EXPORTS = {
    "mrhs": (".mrhs", "mrhs"),
    "MRHS": (".mrhs", "MRHS"),
    "get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC":
        (".production", "get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC"),
    "get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT":
        (".production", "get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT"),
    "get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt":
        (".production", "get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt"),
    "get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt":
        (".production",
         "get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt"),
    "get_whole_fermion_in_SCXYZT_from_local_fermion_in_SCxyzt":
        (".production", "get_whole_fermion_in_SCXYZT_from_local_fermion_in_SCxyzt"),
    "get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT":
        (".production", "get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT"),
    "get_local_fermion_out_list_in_SCxyzt_from_whole_fermion_out_in_SCXYZT":
        (".production",
         "get_local_fermion_out_list_in_SCxyzt_from_whole_fermion_out_in_SCXYZT"),
    "get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX":
        (".production",
         "get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX"),
    "get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt":
        (".production",
         "get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt"),
    "get_whole_perambulator_in_SSEN_from_local_perambulator":
        (".production",
         "get_whole_perambulator_in_SSEN_from_local_perambulator"),
    "write_whole_perambulator_npy_from_local_perambulator":
        (".production", "write_whole_perambulator_npy_from_local_perambulator"),
    "write_whole_perambulator_hdf5_from_local_perambulator":
        (".production", "write_whole_perambulator_hdf5_from_local_perambulator"),
    "local_fermion_out_list_to_local_perambulator":
        (".production", "local_fermion_out_list_to_local_perambulator"),
    "local_perambulator_to_whole_perambulator_npy":
        (".production", "local_perambulator_to_whole_perambulator_npy"),
    "local_perambulator_to_whole_perambulator_hdf5":
        (".production", "local_perambulator_to_whole_perambulator_hdf5"),
}

__all__ = ["__version__", *_LAZY_EXPORTS]


def __getattr__(name):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'pyqcu' has no attribute {name!r}")
    import importlib
    module = importlib.import_module(target[0], __name__)
    value = getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
