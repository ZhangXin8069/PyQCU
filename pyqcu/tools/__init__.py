"""Backend-neutral PyQCU utilities and Torch compatibility exports.

MPI/layout, HDF5, environment, resource-budget and plotting helpers are common
and implemented in this directory.  Torch-only numerical helpers live in
``pyqcu.torch.tools`` and are loaded lazily here for old public imports.

HDF5 round-trip
---------------

>>> import os, tempfile, torch
>>> from pyqcu.tools import load_tensor_h5, save_tensor_h5
>>> field = torch.zeros((4, 3, 4, 4, 4, 4), dtype=torch.complex64)
>>> with tempfile.TemporaryDirectory() as directory:
...     path = os.path.join(directory, "field.h5")
...     save_tensor_h5(field, path)
...     bool(torch.equal(load_tensor_h5(path), field))
True

``save_tensor_h5`` opens a fresh file handle per call, so independent threads
can write different files safely.  The tensor layout is preserved as-is.

Layout conversions
------------------

``oooxyzt2poooxyzt`` splits a full field into the two checkerboard parities
with the **time** axis compressed to ``T/2``; ``poooxyzt2oooxyzt`` restores the
full field.  The ABI parity layouts are:

* fermion ``[2, 4, 3, X, Y, Z, T/2]``,
* gauge ``[2, 3, 3, 4, X, Y, Z, T/2]``,
* Clover ``[4, 3, 4, 3, X, Y, Z, T/2]``.

Do not reshape a QUDA/QDP fermion directly into PyQCU parity layout: the
parity convention and the compressed axis must match.

Boundary phase
--------------

``normalize_boundary_phase`` turns a legacy ``t_boundary`` sign into the
four-direction tuple ``(px, py, pz, pt)``; ``encode_boundary_phase`` packs it
into the shared ``set_ptrs`` word, and ``decode_boundary_phase`` reads it back.
The native backends consume the same word, so a solve and its residual must be
built with the same phase.

Other helpers
-------------

* ``norm`` returns a Python ``float`` (it already calls ``.item()``); do not
  call ``.item()`` again.
* ``budget_table``/``vram_model`` estimate memory from a measured benchmark.
* ``plot_*`` functions require the optional ``matplotlib`` extra.
"""

from __future__ import annotations

from importlib import import_module

from ._bench_plots import BENCH_GRID as BENCH_GRID
from ._bench_plots import BENCH_INK as BENCH_INK
from ._bench_plots import BENCH_INK2 as BENCH_INK2
from ._bench_plots import BENCH_MUTED as BENCH_MUTED
from ._bench_plots import BENCH_PALETTE as BENCH_PALETTE
from ._bench_plots import BENCH_SEQ_BLUE as BENCH_SEQ_BLUE
from ._bench_plots import BENCH_SURF as BENCH_SURF
from ._bench_plots import label_of as label_of
from ._bench_plots import load_json as load_json
from ._bench_plots import mpl_cjk_setup as mpl_cjk_setup
from ._bench_plots import plot_bench_report as plot_bench_report
from ._bench_plots import plot_convergence as plot_convergence
from ._bench_plots import plot_hotspot as plot_hotspot
from ._bench_plots import plot_rank_metric as plot_rank_metric
from ._boundary import PHASE_DIRECTIONS as PHASE_DIRECTIONS
from ._boundary import SET_PTRS_BOUNDARY_PHASE_ as SET_PTRS_BOUNDARY_PHASE_
from ._boundary import SET_PTRS_SIZE as SET_PTRS_SIZE
from ._boundary import decode_boundary_phase as decode_boundary_phase
from ._boundary import encode_boundary_phase as encode_boundary_phase
from ._boundary import normalize_boundary_phase as normalize_boundary_phase
from ._boundary import write_boundary_phase as write_boundary_phase
from ._bench_plots import plot_speedup as plot_speedup
from ._bench_plots import plot_sweep_curves as plot_sweep_curves
from ._bench_plots import plot_time as plot_time
from ._bench_plots import save_figure as save_figure
from ._bench_plots import save_figure_variants as save_figure_variants
from ._bench_plots import short_label as short_label
from ._bench_plots import style_axes as style_axes
from ._budget import CONST_PER_V as CONST_PER_V
from ._budget import budget_table as budget_table
from ._budget import disk_cache_bytes as disk_cache_bytes
from ._budget import fit_from_bench as fit_from_bench
from ._budget import rss_model as rss_model
from ._budget import vram_model as vram_model
from ._budget import vram_model_warm as vram_model_warm
from ._define import HAS_MPI_SUPPORT as HAS_MPI_SUPPORT
from ._define import ccdptzyx2ccdxyzt as ccdptzyx2ccdxyzt
from ._define import ccdxyzt2ccdptzyx as ccdxyzt2ccdptzyx
from ._define import check_mpi_support as check_mpi_support
from ._define import give_eo_mask as give_eo_mask
from ._define import give_grid_index as give_grid_index
from ._define import give_grid_size as give_grid_size
from ._define import give_rank_minus as give_rank_minus
from ._define import give_rank_minus_minus as give_rank_minus_minus
from ._define import give_rank_minus_plus as give_rank_minus_plus
from ._define import give_rank_plus as give_rank_plus
from ._define import give_rank_plus_minus as give_rank_plus_minus
from ._define import give_rank_plus_plus as give_rank_plus_plus
from ._define import local_xyzt2whole_xyzt as local_xyzt2whole_xyzt
from ._define import np2torch_dtype as np2torch_dtype
from ._define import oooxyzt2poooxyzt as oooxyzt2poooxyzt
from ._define import poooxyzt2oooxyzt as poooxyzt2oooxyzt
from ._define import prime_factorization as prime_factorization
from ._define import psctzyx2scxyzt as psctzyx2scxyzt
from ._define import scxyzt2psctzyx as scxyzt2psctzyx
from ._define import set_device as set_device
from ._define import slice_dim as slice_dim
from ._define import slice_dim_dim as slice_dim_dim
from ._define import slice_dim_none_dim as slice_dim_none_dim
from ._define import to_contiguous_real as to_contiguous_real
from ._define import torch2np_dtype as torch2np_dtype
from ._define import torch2tl_dtype as torch2tl_dtype
from ._define import warp_size as warp_size
from ._define import whole_xyzt2local_xyzt as whole_xyzt2local_xyzt
from ._env import cache_disk_mb as cache_disk_mb
from ._env import dump_env_h5 as dump_env_h5
from ._env import git_snapshot as git_snapshot
from ._env import gpu_snapshot as gpu_snapshot
from ._env import gpu_used_mb as gpu_used_mb
from ._env import nullvec_cache_dir as nullvec_cache_dir
from ._env import rss_kb as rss_kb
from ._convert import canonical_fermion as canonical_fermion
from ._convert import canonical_gauge as canonical_gauge
from ._convert import qcu_eigenvector_to_qdp as qcu_eigenvector_to_qdp
from ._convert import qcu_fermion_to_qdp as qcu_fermion_to_qdp
from ._convert import qcu_fermion_to_qdp_compressed as qcu_fermion_to_qdp_compressed
from ._convert import qcu_gauge_to_qdp as qcu_gauge_to_qdp
from ._convert import qdp_compressed_fermion_to_qcu as qdp_compressed_fermion_to_qcu
from ._convert import qdp_eigenvector_to_qcu as qdp_eigenvector_to_qcu
from ._convert import qdp_fermion_to_qcu as qdp_fermion_to_qcu
from ._convert import qdp_gauge_to_qcu as qdp_gauge_to_qcu
from ._convert import read_fermion as read_fermion
from ._convert import read_gauge as read_gauge
from ._convert import read_laplace_eigen as read_laplace_eigen
from ._convert import write_fermion as write_fermion
from ._convert import write_gauge as write_gauge
from ._convert import write_laplace_eigen as write_laplace_eigen
from ._io import gridoooxyzt2hdf5oooxyzt as gridoooxyzt2hdf5oooxyzt
from ._io import hdf5oooxyzt2gridoooxyzt as hdf5oooxyzt2gridoooxyzt
from ._io import load_dict_h5 as load_dict_h5
from ._io import load_tensor_h5 as load_tensor_h5
from ._io import save_dict_h5 as save_dict_h5
from ._io import save_tensor_h5 as save_tensor_h5

_TORCH_MODULES = {
    "_distributed_setup",
    "_einsum",
    "_hierarchical",
    "_linalg",
    "_matul",
    "_mpi_roll",
    "_multigrid",
    "_roll",
    "_strict_galerkin",
}

_TORCH_EXPORTS = {
    "Eexyzt_exyzt2Exyzt": "_einsum",
    "HierarchicalCache": "_hierarchical",
    "HierarchicalTensor": "_hierarchical",
    "PAIRS": "_multigrid",
    "SIGN": "_multigrid",
    "apply_stencil": "_multigrid",
    "block_norm_many": "_linalg",
    "block_vdot": "_linalg",
    "build_stencil": "_multigrid",
    "build_stencil_mt": "_multigrid",
    "give_null_vecs": "_multigrid",
    "give_null_vecs_mt": "_multigrid",
    "local_orthogonalize": "_multigrid",
    "matmul_cpu": "_matul",
    "matmul_gpu": "_matul",
    "norm": "_linalg",
    "offload_to_disk": "_hierarchical",
    "offload_to_ram": "_hierarchical",
    "prolong": "_multigrid",
    "reload_to_vram": "_hierarchical",
    "restrict": "_multigrid",
    "vdot": "_linalg",
}


_TUNE_EXPORTS = frozenset({
    "TuneKey", "TuneCache", "TuneResult", "budget_seconds",
    "default_cache_path", "search", "tuning_enabled",
})


def __getattr__(name):
    if name in _TUNE_EXPORTS:
        # Lazy so ``python -m pyqcu.tools.tune`` does not execute the module
        # twice (the package would otherwise import it before runpy does,
        # which emits a RuntimeWarning and is not supported).
        return getattr(import_module(".tune", __name__), name)
    module_name = name if name in _TORCH_MODULES else _TORCH_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'pyqcu.tools' has no attribute {name!r}")
    module = import_module(f"pyqcu.torch.tools.{module_name}")
    value = module if name in _TORCH_MODULES else getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    "BENCH_GRID",
    "BENCH_INK",
    "BENCH_INK2",
    "BENCH_MUTED",
    "BENCH_PALETTE",
    "BENCH_SEQ_BLUE",
    "BENCH_SURF",
    "CONST_PER_V",
    "Eexyzt_exyzt2Exyzt",
    "HAS_MPI_SUPPORT",
    "HierarchicalCache",
    "HierarchicalTensor",
    "PAIRS",
    "PHASE_DIRECTIONS",
    "SET_PTRS_BOUNDARY_PHASE_",
    "SET_PTRS_SIZE",
    "SIGN",
    "apply_stencil",
    "block_norm_many",
    "block_vdot",
    "budget_table",
    "build_stencil",
    "build_stencil_mt",
    "cache_disk_mb",
    "canonical_fermion",
    "canonical_gauge",
    "ccdptzyx2ccdxyzt",
    "ccdxyzt2ccdptzyx",
    "decode_boundary_phase",
    "encode_boundary_phase",
    "check_mpi_support",
    "disk_cache_bytes",
    "dump_env_h5",
    "fit_from_bench",
    "git_snapshot",
    "give_eo_mask",
    "give_grid_index",
    "give_grid_size",
    "give_null_vecs",
    "give_null_vecs_mt",
    "give_rank_minus",
    "give_rank_minus_minus",
    "give_rank_minus_plus",
    "give_rank_plus",
    "give_rank_plus_minus",
    "give_rank_plus_plus",
    "gpu_snapshot",
    "normalize_boundary_phase",
    "write_boundary_phase",
    "gpu_used_mb",
    "gridoooxyzt2hdf5oooxyzt",
    "hdf5oooxyzt2gridoooxyzt",
    "label_of",
    "load_dict_h5",
    "load_json",
    "load_tensor_h5",
    "local_orthogonalize",
    "local_xyzt2whole_xyzt",
    "matmul_cpu",
    "matmul_gpu",
    "mpl_cjk_setup",
    "norm",
    "np2torch_dtype",
    "nullvec_cache_dir",
    "offload_to_disk",
    "offload_to_ram",
    "oooxyzt2poooxyzt",
    "plot_bench_report",
    "plot_convergence",
    "plot_hotspot",
    "plot_rank_metric",
    "plot_speedup",
    "plot_sweep_curves",
    "plot_time",
    "poooxyzt2oooxyzt",
    "prime_factorization",
    "prolong",
    "psctzyx2scxyzt",
    "qcu_eigenvector_to_qdp",
    "qcu_fermion_to_qdp",
    "qcu_fermion_to_qdp_compressed",
    "qcu_gauge_to_qdp",
    "qdp_compressed_fermion_to_qcu",
    "qdp_eigenvector_to_qcu",
    "qdp_fermion_to_qcu",
    "qdp_gauge_to_qcu",
    "read_fermion",
    "read_gauge",
    "read_laplace_eigen",
    "reload_to_vram",
    "restrict",
    "rss_kb",
    "rss_model",
    "save_dict_h5",
    "save_figure",
    "save_figure_variants",
    "save_tensor_h5",
    "scxyzt2psctzyx",
    "set_device",
    "short_label",
    "slice_dim",
    "slice_dim_dim",
    "slice_dim_none_dim",
    "style_axes",
    "to_contiguous_real",
    "torch2np_dtype",
    "torch2tl_dtype",
    "write_fermion",
    "write_gauge",
    "write_laplace_eigen",
    "vdot",
    "vram_model",
    "vram_model_warm",
    "warp_size",
    "whole_xyzt2local_xyzt",
    "TuneCache",
    "TuneKey",
    "TuneResult",
    "budget_seconds",
    "default_cache_path",
    "search",
    "tuning_enabled",
]
