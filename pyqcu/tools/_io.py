"""HDF5 persistence and layout conversion.

PyQCU stores tensors internally as ``...xyzt`` but writes HDF5 with ``zyxt``
inside each dataset; ``gridoooxyzt2hdf5oooxyzt`` and
``hdf5oooxyzt2gridoooxyzt`` convert between the two conventions (including the
MPI rank-grid axis).  ``save_tensor_h5``/``load_tensor_h5`` open one file
handle per call, so independent threads can write different files safely.
``save_dict_h5``/``load_dict_h5`` handle nested metadata dictionaries.
"""
from pyqcu.tools import HAS_MPI_SUPPORT, give_grid_index, give_grid_size
import h5py
import os
import numpy as np
import torch
from mpi4py import MPI
from typing import List, Union


def gridoooxyzt2hdf5oooxyzt(
    input_tensor: torch.Tensor,
    file_name: str,
    lat_size: List[int],
    verbose: bool = False
):
    """
    Write local PyTorch tensor blocks to a global HDF5 file using MPI parallel I/O.
    input_tensor: [..., local_x, local_y, local_z, local_t]
    (the last four axes are sliced as (x, y, z, t) into the dataset of
    shape (lat_x, lat_y, lat_z, lat_t); no transpose is performed)
    comm: MPI communicator from mpi4py.MPI
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    if verbose:
        print(
            f"PYQCU::TOOLS::IO:\n rank {rank}: Input Tensor Shape: {input_tensor.shape}")
    lat_x, lat_y, lat_z, lat_t = lat_size
    grid_x, grid_y, grid_z, grid_t = give_grid_size()
    dtype = input_tensor.cpu().numpy().dtype
    prefix_shape = input_tensor.shape[:-4]
    # Compute rank indices in the 4D process grid
    grid_index_x, grid_index_y, grid_index_z, grid_index_t = give_grid_index()
    # Compute local lattice size per block
    grid_lat_x = lat_x // grid_x
    grid_lat_y = lat_y // grid_y
    grid_lat_z = lat_z // grid_z
    grid_lat_t = lat_t // grid_t
    if verbose:
        print(
            f"PYQCU::TOOLS::IO:\n rank {rank}: Grid Lat X: {grid_lat_x}, Y: {grid_lat_y}, Z: {grid_lat_z}, T: {grid_lat_t}")
        print(
            f"PYQCU::TOOLS::IO:\n rank {rank}: Grid Index X: {grid_index_x}, Y: {grid_index_y}, Z: {grid_index_z}, T: {grid_index_t}")
    if HAS_MPI_SUPPORT:
        # Use MPI parallel I/O
        with h5py.File(file_name, 'w', driver='mpio', comm=comm) as f:
            dest = f.create_dataset('data', shape=(
                *prefix_shape, lat_x, lat_y, lat_z, lat_t), dtype=dtype)
            dest[...,
                 grid_index_x*grid_lat_x:grid_index_x*grid_lat_x+grid_lat_x,
                 grid_index_y*grid_lat_y:grid_index_y*grid_lat_y+grid_lat_y,
                 grid_index_z*grid_lat_z:grid_index_z*grid_lat_z+grid_lat_z,
                 grid_index_t*grid_lat_t:grid_index_t*grid_lat_t+grid_lat_t] = input_tensor.cpu().contiguous().numpy()
            if verbose:
                print(
                    f"PYQCU::TOOLS::IO:\n rank {rank}: Dest Shape: {dest.shape}")
            print(
                f"PYQCU::TOOLS::IO:\n rank {rank}: Data is saved to {file_name} (MPI mode)")
    else:
        comm.Barrier()
        # Use serial I/O - gather all data to rank 0
        local_data = input_tensor.cpu().contiguous().numpy()
        # Gather all local data to rank 0
        all_data = comm.gather(local_data, root=0)
        # BUGFIX 2026-07-28: unify shape with MPI path (x, y, z, t order).
        # Gather order is (t, z, y, x); unpack must match, then reorder for HDF5 slicing.
        all_indices = comm.gather(
            (grid_index_t, grid_index_z, grid_index_y, grid_index_x), root=0)
        if rank == 0:
            with h5py.File(file_name, 'w') as f:
                # Shape matches MPI path for cross-compatibility
                dest = f.create_dataset('data', shape=(
                    *prefix_shape, lat_x, lat_y, lat_z, lat_t), dtype=dtype)
                # Write each rank's data to the correct position
                for data, indices in zip(all_data, all_indices):
                    idx_t, idx_z, idx_y, idx_x = indices
                    dest[...,
                         idx_x*grid_lat_x:idx_x*grid_lat_x+grid_lat_x,
                         idx_y*grid_lat_y:idx_y*grid_lat_y+grid_lat_y,
                         idx_z*grid_lat_z:idx_z*grid_lat_z+grid_lat_z,
                         idx_t*grid_lat_t:idx_t*grid_lat_t+grid_lat_t] = data
                if verbose:
                    print(f"PYQCU::TOOLS::IO:\n Dest Shape: {dest.shape}")
                print(
                    f"PYQCU::TOOLS::IO:\n Data is saved to {file_name} (Serial mode)")
        comm.Barrier()


def hdf5oooxyzt2gridoooxyzt(
    file_name: str,
    lat_size: List[int],
    device: torch.device,
    verbose: bool = False
) -> torch.Tensor:
    """
    Read the local block from a global HDF5 file using MPI parallel I/O.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    lat_x, lat_y, lat_z, lat_t = lat_size
    grid_x, grid_y, grid_z, grid_t = give_grid_size()
    # Compute rank indices in the 4D process grid
    grid_index_x, grid_index_y, grid_index_z, grid_index_t = give_grid_index()
    # Compute local lattice size per block
    grid_lat_x = lat_x // grid_x
    grid_lat_y = lat_y // grid_y
    grid_lat_z = lat_z // grid_z
    grid_lat_t = lat_t // grid_t
    if verbose:
        print(
            f"PYQCU::TOOLS::IO:\n rank {rank}: Grid Lat X: {grid_lat_x}, Y: {grid_lat_y}, Z: {grid_lat_z}, T: {grid_lat_t}")
        print(
            f"PYQCU::TOOLS::IO:\n rank {rank}: Grid Index X: {grid_index_x}, Y: {grid_index_y}, Z: {grid_index_z}, T: {grid_index_t}")
    # This branch is the reason the module exists in this form: the shipped
    # pyqcu.test reader did a whole-file read on every rank for a long time
    # (L64x128 c64: 9.66 GB x 128 ranks = 1.24 TB, ~9.5 GB RSS per rank).  The
    # artifacts are contiguous (chunks=None), so one 4-D block is ~1.18e6 short
    # runs along t; only MPI-IO coalesces those, which is why the serial
    # fallback below is correct but not the fast path.
    if HAS_MPI_SUPPORT:
        # Use MPI parallel I/O
        with h5py.File(file_name, 'r', driver='mpio', comm=comm) as f:
            all_data = f['data']
            dest = all_data[...,
                            grid_index_x*grid_lat_x:grid_index_x*grid_lat_x+grid_lat_x,
                            grid_index_y*grid_lat_y:grid_index_y*grid_lat_y+grid_lat_y,
                            grid_index_z*grid_lat_z:grid_index_z*grid_lat_z+grid_lat_z,
                            grid_index_t*grid_lat_t:grid_index_t*grid_lat_t+grid_lat_t]
            if verbose:
                print(
                    f"PYQCU::TOOLS::IO:\n rank {rank}: Dest Shape: {dest.shape}")
                print(
                    f"PYQCU::TOOLS::IO:\n rank {rank}: All Dest Shape: {all_data.shape}")
            print(
                f"PYQCU::TOOLS::IO:\n rank {rank}: Data is loaded from {file_name} (MPI mode)")
            return torch.from_numpy(dest).to(device=device)
    else:
        # Use serial I/O - rank 0 reads, then scatter to all ranks
        if rank == 0:
            with h5py.File(file_name, 'r') as f:
                all_data = f['data']
                # Read and scatter data to all ranks
                local_blocks = []
                for r in range(comm.Get_size()):
                    # BUGFIX 2026-07-28: use C-order (last-dim-fastest) decomposition
                    # matching give_grid_index() which uses arange.reshape(give_grid_size()).
                    r_idx_t = r % grid_t                         # last dim, fastest varying
                    r_idx_z = (r // grid_t) % grid_z
                    r_idx_y = (r // (grid_t * grid_z)) % grid_y
                    r_idx_x = r // (grid_t * grid_z * grid_y)    # first dim, slowest varying
                    block = all_data[...,
                                     r_idx_x*grid_lat_x:r_idx_x*grid_lat_x+grid_lat_x,
                                     r_idx_y*grid_lat_y:r_idx_y*grid_lat_y+grid_lat_y,
                                     r_idx_z*grid_lat_z:r_idx_z*grid_lat_z+grid_lat_z,
                                     r_idx_t*grid_lat_t:r_idx_t*grid_lat_t+grid_lat_t]
                    local_blocks.append(block)
                if verbose:
                    print(
                        f"PYQCU::TOOLS::IO:\n All Dest Shape: {all_data.shape}")
                print(
                    f"PYQCU::TOOLS::IO:\n Data is loaded from {file_name} (Serial mode)")
        else:
            local_blocks = None
        # NOTE: comm.scatter uses pickle serialization internally.
        # For very large lattices (> 64^4 with float32: > 4 GB per block),
        # this may hit pickle's 2GB size limit. In such cases, the MPI I/O
        # path (HAS_MPI_SUPPORT=True) should be preferred as it avoids
        # serialization entirely.
        dest = comm.scatter(local_blocks, root=0)
        if verbose:
            print(f"PYQCU::TOOLS::IO:\n rank {rank}: Dest Shape: {dest.shape}")
        return torch.from_numpy(dest).to(device=device)


def save_tensor_h5(tensor: torch.Tensor, file_name: str, dataset: str = 'data',
                   verbose: bool = False, *, chunks=None,
                   compression: Union[str, None] = None,
                   compression_opts=None):
    """Save a single tensor to HDF5 (h5py, thread-safe).

    Each call creates an independent File handle (with statement) and holds no
    global handle; independent calls from multiple threads are safe concurrently
    (HDF5 thread-safe mode), suitable for local persistence such as null-vector /
    coarse-operator caches.  The tensor's internal xyzt layout is stored verbatim;
    the caller must ensure it matches the layout convention of the loading side.

    ``chunks``/``compression``/``compression_opts`` all default to ``None``,
    in which case behavior is bit-for-bit identical to the historical behavior
    (contiguous dataset, no compression).  When compression is needed:

    * For low-entropy/sparse content (all-zero sources, caches with only a few
      populated points), use
      ``chunks=True, compression="gzip", compression_opts=1``; measured: a
      4 GB all-zero source shrinks to a few MB; ``compression_opts`` is the
      gzip level 1-9.
    * For dense random content (null vectors, random gauge fields), compression
      gives almost no benefit and adds CPU cost during initial construction;
      enable it only after measurement shows a high I/O share.
    * The reader does not need to know these parameters: ``load_tensor_h5``
      reads directly by dataset.
    """
    import numpy as np
    arr = tensor.detach().cpu().contiguous().numpy()
    with h5py.File(file_name, 'w') as f:
        options = {}
        if chunks is not None:
            options["chunks"] = chunks
        if compression is not None:
            options["compression"] = compression
            if compression_opts is not None:
                options["compression_opts"] = compression_opts
        f.create_dataset(dataset, data=arr, **options)
    if verbose:
        print(f"PYQCU::TOOLS::IO:\n Tensor {tuple(tensor.shape)} saved to "
              f"{file_name} (dataset='{dataset}')")


def load_tensor_h5(file_name: str, dataset: str = 'data', device: torch.device = torch.device('cpu'),
                   verbose: bool = False) -> torch.Tensor:
    """Load a single tensor from HDF5 (h5py, thread-safe).

    Each call creates an independent File handle (with statement); concurrent
    reads from multiple threads are safe.
    """
    with h5py.File(file_name, 'r') as f:
        arr = f[dataset][...]
    if verbose:
        print(f"PYQCU::TOOLS::IO:\n Tensor {arr.shape} loaded from "
              f"{file_name} (dataset='{dataset}')")
    return torch.from_numpy(arr).to(device=device)


# ----------------------------------------------------------------------
# dict <-> HDF5 (nested result-dictionary persistence)
# Consolidated from logs/dev78_2/main.py::save_dict_h5/load_dict_h5
# (the converged implementation of 9 copies such as
# pyqcu/testing/qcu/multigrid/volume24/final/main.py::_save_dict_h5).
# One handle writes all contents at once (tmp + os.replace atomic replacement), thread-safe.
# ----------------------------------------------------------------------

def _dict_h5_write(g, k: str, v):
    """Write one key-value pair: scalar/string -> attrs; array/list -> dataset 'd_<key>'; dict -> subgroup."""
    if isinstance(v, dict):
        sub = g.create_group(k)
        for kk, vv in v.items():
            _dict_h5_write(sub, kk, vv)
    elif isinstance(v, torch.Tensor):
        g.create_dataset("d_" + k, data=v.detach().cpu().contiguous().numpy())
    elif isinstance(v, np.ndarray):
        g.create_dataset("d_" + k, data=v)
    elif isinstance(v, np.generic):
        g.attrs[k] = v.item()
    elif isinstance(v, (bool, int, float, complex)):
        g.attrs[k] = v
    elif isinstance(v, (str, np.str_)):
        # h5py has no conversion path for numpy.str_ (fixed-length unicode); convert to Python str uniformly
        g.attrs[k] = str(v)
    elif isinstance(v, (list, tuple)):
        if v and all(isinstance(x, dict) for x in v):
            # list of dicts -> subgroups '0','1',... (h5py has no Object dtype equivalent)
            sub = g.create_group(k)
            for i, x in enumerate(v):
                _dict_h5_write(sub, str(i), x)
        elif v and all(isinstance(x, (list, tuple)) for x in v):
            # variable-length numeric list (e.g. one MG residual history per thread) -> h5py vlen dataset
            dt = h5py.vlen_dtype(np.dtype('f8'))
            dset = g.create_dataset("d_" + k, (len(v),), dtype=dt)
            for i, x in enumerate(v):
                dset[i] = np.asarray(x, dtype='f8')
        elif v and all(isinstance(x, str) for x in v):
            # list of strings -> vlen utf-8 (h5py has no fixed-length unicode conversion path)
            g.create_dataset("d_" + k,
                             data=np.array(v, dtype=h5py.string_dtype('utf-8')))
        else:
            g.create_dataset("d_" + k, data=np.asarray(v))
    elif v is None:
        g.attrs[k] = "None"
    else:
        g.attrs[k] = str(v)


def save_dict_h5(path: str, d: dict, verbose: bool = False):
    """dict (scalars/strings/lists/ndarrays/torch.Tensor/nested dicts) -> .h5.

    One handle writes all contents at once (h5py multithread-safety convention:
    an independent File handle per call, tmp + os.replace atomic replacement).
    Scalars/strings -> attrs; list/tuple/ndarray/Tensor -> dataset 'd_<key>';
    nested dict -> subgroup; list of dicts -> numeric-key subgroups.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with h5py.File(tmp, 'w') as f:
        for k, v in d.items():
            _dict_h5_write(f, k, v)
    os.replace(tmp, path)
    if verbose:
        print(f"PYQCU::TOOLS::IO:\n dict ({len(d)} keys) saved to {path}")


def _dict_h5_attr_val(v):
    """Restore an h5py attr value to a Python scalar (unpacking bytes/ndarray/generic)."""
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray) and v.dtype.kind in "US":
        return v.item().decode() if v.size == 1 else [x.decode() for x in v.tolist()]
    if isinstance(v, np.generic):
        return v.item()
    return v


def _dict_h5_load_group(g) -> Union[dict, list]:
    """h5 Group -> dict (attrs scalars + datasets arrays + recursive subgroups)."""
    d = {}
    for k, v in g.attrs.items():
        d[k] = _dict_h5_attr_val(v)
    for k in g.keys():
        item = g[k]
        if isinstance(item, h5py.Dataset):
            arr = item[...]
            if getattr(arr.dtype, "kind", None) == "O" and arr.size \
                    and isinstance(arr.ravel()[0], bytes):
                # string-list dataset (vlen utf-8) -> decode to a str array
                arr = np.array([x.decode("utf-8") for x in arr.ravel()],
                               dtype=object).reshape(arr.shape)
            # strip the 'd_' prefix added by the writer (symmetric round trip with save_dict_h5)
            d[k[2:] if k.startswith("d_") else k] = arr
        else:
            d[k] = _dict_h5_load_group(item)
    if d and all(k.isdigit() for k in d):
        # numeric-key group -> restore dict list (symmetric operation of _dict_h5_write)
        return [d[str(i)] for i in range(len(d))]
    return d


def load_dict_h5(path: str, verbose: bool = False) -> Union[dict, list]:
    """Inverse of save_dict_h5: .h5 -> dict (attrs scalars + datasets arrays + subgroups).

    Returns a list when all top-level keys are digit strings (symmetric with the
    list-of-dicts encoding in _dict_h5_write).
    """
    with h5py.File(path, 'r') as f:
        d = _dict_h5_load_group(f)
    if verbose:
        print(f"PYQCU::TOOLS::IO:\n dict ({len(d)} keys) loaded from {path}")
    return d
