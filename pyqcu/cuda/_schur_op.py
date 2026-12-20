# [PASS-v20261220]
"""C++ CUDA Schur parity-operator wrapper.

The production CUDA topology fixes one Python process per MPI rank, hence per
GPU/DCU/GPGPU.  This class keeps per-instance thread safety for reuse by the
test-only single-process multithreaded multi-GPU driver, but does not imply that
production programs should manage multiple devices in one process.

applyCloverBistabCgDslashQcu (cpp/cuda/qcu/python/pyqcu.h) implements the
Schur parity operator S = A_oo - k^2 * D_oe * A_ee^-1 * D_eo,
equivalent to Python-side dslash.operator.matvec_parity
(measured on 8x8x8x16 c64: relative error ~1e-7, ~10x faster per call).

Interface contract (established by measurement in pyqcu/testing/qcu/multigrid/scaling/layout_test.py;
that scaling suite was removed on 2026-10-15 and this module is its canonical location):
  * Input/output are contiguous tensors of shape [12, X, Y, Z, T/2]
    (flattened spin x color, odd sublattice)
  * Requires a LatticeSet initialized by applyInitQcu(plan=1)
    (scratch: device_vec0/1/2 etc.)

Multithreaded concurrency convention for the test driver (one thread per GPU):
  * Each CudaSchurOp instance holds an independent params copy (int32[58]) and an
    independent set_ptrs copy, with _SET_INDEX_ occupying a dedicated slot --
    thread calls do not interfere and have no shared-write races.
  * Construct instances single-threaded; per-instance device-memory cost is
    approximately one LatticeSet scratch.
  * Device binding: a device may be specified at construction; call
    torch.cuda.set_device before the first call within a thread.
"""

import threading
import torch
from pyqcu.cuda import qcu
import pyqcu.cuda.define as define
from pyqcu.cuda.define import params as _module_params
from pyqcu.cuda.define import set_ptrs as _module_set_ptrs


class _SetIndexAllocator:
    """Global set_index slot allocator (thread-safe, with slot reuse).

    Each CudaSchurOp/CudaCoarseSchurOp instance exclusively owns one slot in its
    own set_ptrs copy (_SET_INDEX_ corresponds to set_ptrs[_SET_INDEX_] = LatticeSet*).
    set_ptrs is int64[101]: slots must stay clear of the coarse-operator region
    (starting at _SET_PTRS_COARSE_BASE_=30); the cap is MAX_SLOTS=24.
    A slot is returned on instance release() for reuse -- in long loops that create/
    release instances per configuration (bench/sweep), the slot count equals the
    number of simultaneously live instances and does not grow out of bounds
    (historical bug: monotonically increasing without reuse; after 20+ configurations
    set_index>100 -> C++ writes set_ptrs[set_index] out of bounds -> applyEndQcu free crash).
    """

    MAX_SLOTS = 24

    def __init__(self):
        self._counter = 0
        self._free = []
        self._lock = threading.Lock()

    def next(self) -> int:
        with self._lock:
            if self._free:
                return self._free.pop()
            if self._counter >= self.MAX_SLOTS:
                raise RuntimeError(
                    "PYQCU::CUDA::SCHUR_OP:\n set_index 槽位耗尽（MAX_SLOTS=%d），"
                    "存在未 release 的算子实例（泄漏）" % self.MAX_SLOTS)
            self._counter += 1
            return self._counter

    def free(self, idx):
        """Return a slot (called after an instance calls release())."""
        with self._lock:
            if idx not in self._free and idx <= self._counter:
                self._free.append(idx)


_GLOBAL_SET_ALLOC = _SetIndexAllocator()


class CudaSchurOp(object):
    """Schur parity operator implemented in C++ CUDA (equivalent of matvec_parity).

    matvec(x_o) -> y_o: x_o/y_o are [12,X,Y,Z,T/2] odd-sublattice fields.
    Construction allocates an independent LatticeSet (scratch buffers); release() frees it.

    Parameters:
        av: argv tensor (float, real dtype, length 8; slot 7 is csw)
        g:  gauge field [2,3,3,4,X,Y,Z,T/2] (parity split)
        ce/coo: Clover even-even/odd-odd terms
        cei/coi: inverses of the Clover even-even/odd-odd terms
        device: bound torch device (one device per thread in multithreaded multi-GPU mode)
    """

    def __init__(self, av, g, ce, coo, cei, coi, device=None, params=None):
        self.device = device if device is not None else torch.device('cuda')
        if params is not None:
            self.params = params.clone()
        else:
            self.params = _module_params.clone()
        self.params[define._SET_INDEX_] = _GLOBAL_SET_ALLOC.next()
        self.set_index = int(self.params[define._SET_INDEX_])
        self.params[define._SET_PLAN_] = 1
        self.params[define._VERBOSE_] = 0
        # independent set_ptrs copy: one per thread, no interference
        self.set_ptrs = _module_set_ptrs.clone()
        self._g, self._ce, self._coo, self._cei, self._coi = g, ce, coo, cei, coi
        self._y_buf = None
        self._y_buf_shape = None
        qcu.applyInitQcu(self.set_ptrs, self.params, av)

    def matvec(self, x_o):
        # Input/output must be contiguous: the bridge's .contiguous() may copy;
        # if the output is non-contiguous, C++ writes to the copy, leaving the
        # original tensor unchanged (garbage), which corrupts the solve.
        x_c = x_o.contiguous()
        # C++ writes its output into a preallocated fixed buffer (bypassing the
        # torch allocator to avoid deep races between pool reuse and C++ private
        # streams -- pool reuse occasionally produced wrong results in measurements);
        # device-level synchronization ensures the C++ private stream has completed
        # before cloning to a new tensor (default-stream semantics).
        if self._y_buf is None or self._y_buf_shape != tuple(x_c.shape):
            self._y_buf = torch.empty_like(x_c)
            self._y_buf_shape = tuple(x_c.shape)
        torch.cuda.current_stream().synchronize()
        qcu.applyCloverBistabCgDslashQcu(
            self._y_buf, x_c, self._g, self._ce, self._coo, self._cei, self._coi,
            self.set_ptrs, self.params)
        torch.cuda.synchronize()
        return self._y_buf.clone()

    def matvec_into(self, out, x_o):
        """Write the Schur action into a caller-provided buffer, avoiding clones in the Krylov loop.

        ``out`` and ``x_o`` must be same-shape, same-device contiguous tensors;
        returns ``out`` so it can be used as a plain callable, but allocates no
        new tensor.
        """
        if tuple(out.shape) != tuple(x_o.shape):
            raise ValueError("CudaSchurOp.matvec_into 输入输出形状必须一致")
        if not out.is_contiguous() or not x_o.is_contiguous():
            raise ValueError("CudaSchurOp.matvec_into 要求连续张量")
        torch.cuda.current_stream().synchronize()
        qcu.applyCloverBistabCgDslashQcu(
            out, x_o, self._g, self._ce, self._coo, self._cei, self._coi,
            self.set_ptrs, self.params)
        torch.cuda.synchronize()
        return out

    def release(self):
        """Release this instance's scratch: call applyEndQcu with this instance's params/set_ptrs.

        Note applyEndQcu releases the LatticeSet corresponding to that slot in set_ptrs.
        """
        if self.set_index is None:
            return
        set_index = self.set_index
        with torch.cuda.device(self.device):
            qcu.applyEndQcu(self.set_ptrs, self.params)
        self.set_ptrs[set_index] = 0
        _GLOBAL_SET_ALLOC.free(set_index)
        self.set_index = None
        self._y_buf = None
        self._y_buf_shape = None

    def __del__(self):
        try:
            if self.set_index is not None:
                self.release()
        except Exception:
            pass


def make_cuda_schur_ops(av, g, ce, coo, cei, coi, n=1, device=None, params=None,
                        verbose=False):
    """Create n mutually non-conflicting CudaSchurOp instances (one per thread in multithreaded use). Call single-threaded.

    params: optional params template matching gauge/clover lattice dimensions
            (cloned before allocating an independent _SET_INDEX_ slot); defaults
            to the module-level params (default 32^3 lattice, which mismatches
            gauge/clover dimensions and causes kernel out-of-bounds accesses,
            so pass params explicitly).
    """
    ops = [CudaSchurOp(av, g, ce, coo, cei, coi, device=device, params=params)
           for _ in range(n)]
    if verbose:
        print(f"PYQCU::CUDA::SCHUR_OP:\n created {n} CudaSchurOp set_index="
              f"{[o.set_index for o in ops]}")
    return ops


class CudaCoarseSchurOp(object):
    """C++ CUDA wide 33-tensor coarse-level Schur operator (arbitrary DOF E).

    matvec(x_c) -> y_c: x_c/y_c are [E, Xc, Yc, Zc, Tc] coarse odd-sublattice fields,
    where E is the coarse-level DOF count (e.g. 48).  The kernel multigrid_coarse_dslash_wide
    (33-tensor: sit + hop_nn(+-ward) + hop_diag(diagonal)) is equivalent to Python apply_stencil
    (Schur-consistent coarse operator A_c = P^T S P).

    Use: coarse-operator construction for lvl>=2 in build_schur_levels (null-vector generation
    and stencil probe matvec) -- replaces single-threaded Python matvec with multithreaded C++,
    10-30x faster.

    Construction convention (same as CudaSchurOp):
      * Each instance has an independent params copy (int32[58]) and independent set_ptrs copy;
        _SET_INDEX_ exclusively owns one slot from the global allocator.
      * Construction must be single-threaded; call torch.cuda.set_device(bound device) before calls.
      * Geometry is passed through the params _MG_LEVEL1_* slots (C++ reads
        E/X/Y/Z/T from there); stencil tensors must already be on the bound device (.to(dev)).
      * Construction allocates an independent LatticeSet; release() frees it.

    Parameters:
        av: argv tensor (float, real dtype, length 8; slot 7 is csw)
        E: coarse-level degrees of freedom
        geo: [Xc, Yc, Zc, Tc] coarse odd-sublattice geometry
        stencil: (sit, hop_nn, hop_diag) 33-tensor triple (on the bound device)
        params: optional params template (cloned, then geometry and _SET_INDEX_ written)
    """

    def __init__(self, av, E, geo, stencil, device=None, params=None):
        self.device = device if device is not None else torch.device('cuda')
        if params is not None:
            self.params = params.clone()
        else:
            self.params = _module_params.clone()
        self.params[define._SET_INDEX_] = _GLOBAL_SET_ALLOC.next()
        self.set_index = int(self.params[define._SET_INDEX_])
        self.params[define._SET_PLAN_] = 1
        self.params[define._VERBOSE_] = 0
        # geometry (C++ reads it from _MG_LEVEL1_*)
        self.params[define._MG_LEVEL1_E_] = int(E)
        self.params[define._MG_LEVEL1_X_] = int(geo[0])
        self.params[define._MG_LEVEL1_Y_] = int(geo[1])
        self.params[define._MG_LEVEL1_Z_] = int(geo[2])
        self.params[define._MG_LEVEL1_T_] = int(geo[3])
        # independent set_ptrs copy: one per thread, no interference
        self.set_ptrs = _module_set_ptrs.clone()
        self._sit, self._hop_nn, self._hop_diag = stencil
        self._y_buf = None
        self._y_buf_shape = None
        qcu.applyInitQcu(self.set_ptrs, self.params, av)

    def matvec(self, x_c):
        x_c = x_c.contiguous()
        if self._y_buf is None or self._y_buf_shape != tuple(x_c.shape):
            self._y_buf = torch.empty_like(x_c)
            self._y_buf_shape = tuple(x_c.shape)
        torch.cuda.current_stream().synchronize()
        qcu.applyMultigridCoarseDslashWideQcu(
            self._y_buf, x_c, self._sit, self._hop_nn, self._hop_diag,
            self.set_ptrs, self.params)
        torch.cuda.synchronize()
        return self._y_buf.clone()

    def release(self):
        if self.set_index is None:
            return
        set_index = self.set_index
        with torch.cuda.device(self.device):
            qcu.applyEndQcu(self.set_ptrs, self.params)
        self.set_ptrs[set_index] = 0
        _GLOBAL_SET_ALLOC.free(set_index)
        self.set_index = None
        self._y_buf = None
        self._y_buf_shape = None

    def __del__(self):
        try:
            if self.set_index is not None:
                self.release()
        except Exception:
            pass
