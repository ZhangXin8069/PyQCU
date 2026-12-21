# [PASS-v20261220]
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

__version__ = "0.5.0"

# Lazy top-level production facade: importing ``pyqcu`` alone stays light
# (``python -m pyqcu --json`` and ``pyqcu.test --list`` do not pull Torch or
# NumPy).  Attributes resolve on first access.
_LAZY_EXPORTS = {
    "MRHS": ("._mrhs", "MRHS"),
    "mrhs": ("._mrhs", "mrhs"),
    "dirac_mrhs": ("._mrhs", "dirac_mrhs"),
    "matvec": ("._matvec", "matvec"),
    "dirac_matvec": ("._matvec", "dirac_matvec"),
    "Matvec": ("._matvec", "Matvec"),
    "DiracMatvec": ("._matvec", "DiracMatvec"),
    "laplace_matvec": ("._laplace_matvec", "laplace_matvec"),
    "LaplaceMatvec": ("._laplace_matvec", "LaplaceMatvec"),
    "laplace_eigen": ("._laplace_eigen", "laplace_eigen"),
    "LaplaceEigen": ("._laplace_eigen", "LaplaceEigen"),
    "stout_smear": ("._stout_smear", "stout_smear"),
    "StoutSmear": ("._stout_smear", "StoutSmear"),
    "gauss_gauge": ("._gauss_gauge", "gauss_gauge"),
    "GaussGauge": ("._gauss_gauge", "GaussGauge"),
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
    "get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN":
        (".production",
         "get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN"),
    "save_local_perambulator_in_SSEN_to_npy_whole_perambulator_in_SSEN":
        (".production",
         "save_local_perambulator_in_SSEN_to_npy_whole_perambulator_in_SSEN"),
    "save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN":
        (".production",
         "save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN"),
    "get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt":
        (".production",
         "get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt"),
    "get_whole_perambulator_in_TSSEE_from_local_perambulator_in_tSSEE":
        (".production",
         "get_whole_perambulator_in_TSSEE_from_local_perambulator_in_tSSEE"),
    "save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE":
        (".production",
         "save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE"),
    "save_local_perambulator_in_tSSEE_to_hdf5_whole_perambulator_in_TSSEE":
        (".production",
         "save_local_perambulator_in_tSSEE_to_hdf5_whole_perambulator_in_TSSEE"),
    "get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt":
        (".production",
         "get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt"),
    "get_whole_propagator_in_12SCXYZT_from_local_propagator_in_12SCxyzt":
        (".production",
         "get_whole_propagator_in_12SCXYZT_from_local_propagator_in_12SCxyzt"),
    "save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT":
        (".production",
         "save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT"),
    "save_local_propagator_in_12SCxyzt_to_hdf5_whole_propagator_in_12SCXYZT":
        (".production",
         "save_local_propagator_in_12SCxyzt_to_hdf5_whole_propagator_in_12SCXYZT"),
    "get_rank_coord_in_xyzt_from_rank":
        (".production", "get_rank_coord_in_xyzt_from_rank"),
    "get_rank_from_grid_coord_in_xyzt":
        (".production", "get_rank_from_grid_coord_in_xyzt"),
    "get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size":
        (".production", "get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size"),
    "get_local_starts_in_xyzt_from_whole_lat_size_and_grid_size":
        (".production", "get_local_starts_in_xyzt_from_whole_lat_size_and_grid_size"),
    "get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_TZYXSCC":
        (".production", "get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_TZYXSCC"),
    "get_whole_gauge_in_TZYXSCC_from_whole_gauge_in_CCDXYZT":
        (".production", "get_whole_gauge_in_TZYXSCC_from_whole_gauge_in_CCDXYZT"),
    "get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DTZYXCC":
        (".production", "get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DTZYXCC"),
    "get_whole_gauge_in_DTZYXCC_from_whole_gauge_in_CCDXYZT":
        (".production", "get_whole_gauge_in_DTZYXCC_from_whole_gauge_in_CCDXYZT"),
    "get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT":
        (".production", "get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT"),
    "get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DPTZYXCC":
        (".production", "get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DPTZYXCC"),
    "get_whole_fermion_in_SCXYZT_from_whole_fermion_in_TZYXSC":
        (".production", "get_whole_fermion_in_SCXYZT_from_whole_fermion_in_TZYXSC"),
    "get_whole_fermion_in_TZYXSC_from_whole_fermion_in_SCXYZT":
        (".production", "get_whole_fermion_in_TZYXSC_from_whole_fermion_in_SCXYZT"),
    "get_whole_fermion_in_PTZYXSC_from_whole_fermion_in_SCXYZT":
        (".production", "get_whole_fermion_in_PTZYXSC_from_whole_fermion_in_SCXYZT"),
    "get_whole_fermion_in_SCXYZT_from_whole_fermion_in_PTZYXSC":
        (".production", "get_whole_fermion_in_SCXYZT_from_whole_fermion_in_PTZYXSC"),
    "get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt":
        (".production", "get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt"),
    "get_gauge_in_CCDxyzt_from_parity_split_gauge_in_PCCDxyzt":
        (".production", "get_gauge_in_CCDxyzt_from_parity_split_gauge_in_PCCDxyzt"),
    "get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt":
        (".production", "get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt"),
    "get_fermion_in_SCxyzt_from_parity_split_fermion_in_PSCxyzt":
        (".production", "get_fermion_in_SCxyzt_from_parity_split_fermion_in_PSCxyzt"),
    "get_lime_metadata_in_xyzt_from_lime_file":
        (".production", "get_lime_metadata_in_xyzt_from_lime_file"),
    "get_lime_checksum_from_lime_file":
        (".production", "get_lime_checksum_from_lime_file"),
    "get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC":
        (".production", "get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC"),
    "save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC":
        (".production", "save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC"),
    "get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT":
        (".production", "get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT"),
    "get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT":
        (".production", "get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT"),
    "save_whole_gauge_in_CCDXYZT_to_npy_gauge_in_CCDXYZT":
        (".production", "save_whole_gauge_in_CCDXYZT_to_npy_gauge_in_CCDXYZT"),
    "save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT":
        (".production", "save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT"),
    "get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT":
        (".production", "get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT"),
    "get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT":
        (".production", "get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT"),
    "save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT":
        (".production", "save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT"),
    "save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT":
        (".production", "save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT"),
    "get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT":
        (".production", "get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT"),
    "save_local_gauge_in_CCDxyzt_to_npy_whole_gauge_in_CCDXYZT":
        (".production", "save_local_gauge_in_CCDxyzt_to_npy_whole_gauge_in_CCDXYZT"),
    "save_local_gauge_in_CCDxyzt_to_hdf5_whole_gauge_in_CCDXYZT":
        (".production", "save_local_gauge_in_CCDxyzt_to_hdf5_whole_gauge_in_CCDXYZT"),
    "save_local_fermion_in_SCxyzt_to_npy_whole_fermion_in_SCXYZT":
        (".production", "save_local_fermion_in_SCxyzt_to_npy_whole_fermion_in_SCXYZT"),
    "save_local_fermion_in_SCxyzt_to_hdf5_whole_fermion_in_SCXYZT":
        (".production", "save_local_fermion_in_SCxyzt_to_hdf5_whole_fermion_in_SCXYZT"),
    "get_local_eigen_list_in_Cxyz_from_whole_eigen_list_in_CXYZ":
        (".production", "get_local_eigen_list_in_Cxyz_from_whole_eigen_list_in_CXYZ"),
    "get_whole_eigen_list_in_CXYZ_from_local_eigen_list_in_Cxyz":
        (".production", "get_whole_eigen_list_in_CXYZ_from_local_eigen_list_in_Cxyz"),
    "save_local_eigen_list_in_Cxyz_to_npy_whole_eigen_list_in_CXYZ":
        (".production", "save_local_eigen_list_in_Cxyz_to_npy_whole_eigen_list_in_CXYZ"),
    "save_local_eigen_list_in_Cxyz_to_hdf5_whole_eigen_list_in_CXYZ":
        (".production", "save_local_eigen_list_in_Cxyz_to_hdf5_whole_eigen_list_in_CXYZ"),
    "get_whole_eigen_list_in_CXYZ_from_npy_eigen_list_in_CXYZ":
        (".production", "get_whole_eigen_list_in_CXYZ_from_npy_eigen_list_in_CXYZ"),
    "get_whole_eigen_list_in_CXYZ_from_hdf5_eigen_list_in_CXYZ":
        (".production", "get_whole_eigen_list_in_CXYZ_from_hdf5_eigen_list_in_CXYZ"),
    "save_whole_eigen_list_in_CXYZ_to_npy_eigen_list_in_CXYZ":
        (".production", "save_whole_eigen_list_in_CXYZ_to_npy_eigen_list_in_CXYZ"),
    "save_whole_eigen_list_in_CXYZ_to_hdf5_eigen_list_in_CXYZ":
        (".production", "save_whole_eigen_list_in_CXYZ_to_hdf5_eigen_list_in_CXYZ"),
    "get_local_laplace_eigen_list_in_Cxyz_from_local_laplace_eigen_in_ECxyz":
        (".production", "get_local_laplace_eigen_list_in_Cxyz_from_local_laplace_eigen_in_ECxyz"),
    "get_local_laplace_eigen_in_ECxyz_from_local_laplace_eigen_list_in_Cxyz":
        (".production", "get_local_laplace_eigen_in_ECxyz_from_local_laplace_eigen_list_in_Cxyz"),
    "get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t":
        (".production", "get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t"),
    "get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t":
        (".production", "get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t"),
    "get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color":
        (".production", "get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color"),
    "get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color":
        (".production", "get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color"),
    "get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype":
        (".production", "get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype"),
    "get_whole_laplace_eigen_source_in_SCXYZT_from_whole_laplace_eigen_in_CXYZ_and_spin_time":
        (".production", "get_whole_laplace_eigen_source_in_SCXYZT_from_whole_laplace_eigen_in_CXYZ_and_spin_time"),
    "get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V":
        (".production", "get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V"),
    "get_fermion_in_SCXYZT_from_spin_basis_transformed_fermion_in_SCXYZT_and_V":
        (".production", "get_fermion_in_SCXYZT_from_spin_basis_transformed_fermion_in_SCXYZT_and_V"),
    "get_momentum_modes_in_pxyz_from_Q2":
        (".production", "get_momentum_modes_in_pxyz_from_Q2"),
    "get_momentum_phase_in_zyx_from_pxyz_and_lat_size":
        (".production", "get_momentum_phase_in_zyx_from_pxyz_and_lat_size"),
    "get_gamma_matrix_in_SS_from_gamma_index":
        (".production", "get_gamma_matrix_in_SS_from_gamma_index"),
    "get_boundary_phase_in_xyzt_from_t_boundary":
        (".production", "get_boundary_phase_in_xyzt_from_t_boundary"),
    "get_boundary_phase_word_from_boundary_phase":
        (".production", "get_boundary_phase_word_from_boundary_phase"),
    "get_sha256_from_file":
        (".production", "get_sha256_from_file"),
    "get_norm2_in_SCXYZT_from_fermion_in_SCXYZT":
        (".production", "get_norm2_in_SCXYZT_from_fermion_in_SCXYZT"),
    "get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT":
        (".production", "get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT"),
    "get_whole_perambulator_in_SSEN_from_npy_whole_perambulator_in_SSEN":
        (".production", "get_whole_perambulator_in_SSEN_from_npy_whole_perambulator_in_SSEN"),
    "get_whole_perambulator_in_SSEN_from_hdf5_whole_perambulator_in_SSEN":
        (".production", "get_whole_perambulator_in_SSEN_from_hdf5_whole_perambulator_in_SSEN"),
    "get_whole_perambulator_in_TSSEE_from_npy_whole_perambulator_in_TSSEE":
        (".production", "get_whole_perambulator_in_TSSEE_from_npy_whole_perambulator_in_TSSEE"),
    "get_whole_perambulator_in_TSSEE_from_hdf5_whole_perambulator_in_TSSEE":
        (".production", "get_whole_perambulator_in_TSSEE_from_hdf5_whole_perambulator_in_TSSEE"),
    "get_whole_propagator_in_12SCXYZT_from_npy_whole_propagator_in_12SCXYZT":
        (".production", "get_whole_propagator_in_12SCXYZT_from_npy_whole_propagator_in_12SCXYZT"),
    "get_whole_propagator_in_12SCXYZT_from_hdf5_whole_propagator_in_12SCXYZT":
        (".production", "get_whole_propagator_in_12SCXYZT_from_hdf5_whole_propagator_in_12SCXYZT"),
}

__all__ = ["__version__", *_LAZY_EXPORTS]


def __getattr__(name):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'pyqcu' has no attribute {name!r}")
    import importlib
    module = importlib.import_module(target[0], __name__)
    # Importing a submodule attaches it to this package under its module
    # basename (e.g. ``pyqcu.mrhs`` -> module).  Root shortcut names are the
    # public classes/functions, so restore every lazy export backed by this
    # module after the import side effect.
    for export, (module_name, attribute) in _LAZY_EXPORTS.items():
        if module_name == target[0]:
            globals()[export] = getattr(module, attribute)
    return globals()[name]


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
