"""Memory-bounded, complex128 baryon elemental (VVV) contraction.

Input order: (eigenvector, z, y, x, color). No complex conjugation.
The CUDA path requires CuPy, but uses fused CUDA kernels and cuBLAS directly.
"""
from functools import lru_cache
import math
import operator

import numpy as np


_CUDA = r'''
// CUDA/HIP portable complex arithmetic (double precision throughout).
__device__ double2 zadd(double2 a, double2 b) { return make_double2(a.x+b.x,a.y+b.y); }
__device__ double2 zsub(double2 a, double2 b) { return make_double2(a.x-b.x,a.y-b.y); }
__device__ double2 zmul(double2 a, double2 b) {
    return make_double2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);
}
__device__ double2 read_value(const double2* p, long long i) { return p[i]; }
__device__ double2 read_value(const float2* p, long long i) {
    float2 v = p[i]; return make_double2(v.x, v.y);
}
template<class T> __device__ void pack_impl(
    const T* src, double2* dst, const double2* phase, int n, int k, int pitch, long long offset,
    int nx, int ny, long long sn, long long sz, long long sy,
    long long sx, long long sc) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)n*k) return;
    int a = i/k, j = i%k;
    long long s = offset+j;
    int x = s%nx, y = (s/nx)%ny, z = s/((long long)nx*ny);
    long long addr = a*sn+z*sz+y*sy+x*sx;
    long long q = (long long)a*pitch+j, plane = (long long)n*pitch;
    dst[q] = read_value(src, addr);
    dst[plane+q] = read_value(src, addr+sc);
    dst[2*plane+q] = zmul(read_value(src, addr+2*sc), phase[j]);
}
extern "C" __global__ void pack128(
    const double2* src, double2* dst, const double2* phase, int n, int k, int pitch, long long offset,
    int nx, int ny, long long sn, long long sz, long long sy,
    long long sx, long long sc) {
    pack_impl(src,dst,phase,n,k,pitch,offset,nx,ny,sn,sz,sy,sx,sc);
}
extern "C" __global__ void pack64(
    const float2* src, double2* dst, const double2* phase, int n, int k, int pitch, long long offset,
    int nx, int ny, long long sn, long long sz, long long sy,
    long long sx, long long sc) {
    pack_impl(src,dst,phase,n,k,pitch,offset,nx,ny,sn,sz,sy,sx,sc);
}
extern "C" __global__ void make_phase(double2* phase, int k, long long offset,
    int nx, int ny, double px, double py, double pz) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=k) return;
    long long s = offset+j;
    int x = s%nx, y = (s/nx)%ny, z = s/((long long)nx*ny);
    double si, co;
    sincos(-6.283185307179586476925286766559*(px*x+py*y+pz*z), &si, &co);
    phase[j] = make_double2(co,si);
}
extern "C" __global__ void pairs(
    const double2* e, double2* out, const int* aa, const int* bb,
    int n, int m, int k, int pitch) {
    long long i = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= (long long)m*k) return;
    int p = i/k, j = i%k;
    long long a = (long long)aa[p]*pitch+j, b = (long long)bb[p]*pitch+j;
    long long plane = (long long)n*pitch;
    out[(long long)p*pitch+j] = zsub(zmul(e[a],e[plane+b]),
                                                  zmul(e[plane+a],e[b]));
}
__device__ long long pair_index(int a, int b, int n) {
    return (long long)a*(2*n-a-1)/2+b-a-1;
}
extern "C" __global__ void expand(const double2* u, double2* out, int n) {
    long long i = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= (long long)n*n*n) return;
    int a = i/((long long)n*n), b = (i/n)%n, c = i%n;
    if (a==b || b==c || a==c) { out[i]=make_double2(0.,0.); return; }
    if (!(a<b && b<c)) return;
    double2 v = zsub(zadd(u[pair_index(a,b,n)*n+c],
                             u[pair_index(b,c,n)*n+a]),
                             u[pair_index(a,c,n)*n+b]);
    double2 w = make_double2(-v.x,-v.y);
    out[((long long)a*n+b)*n+c]=v;
    out[((long long)b*n+c)*n+a]=v;
    out[((long long)c*n+a)*n+b]=v;
    out[((long long)a*n+c)*n+b]=w;
    out[((long long)c*n+b)*n+a]=w;
    out[((long long)b*n+a)*n+c]=w;
}
'''


@lru_cache(maxsize=16)
def _kernels(device):
    import cupy as cp
    module = cp.RawModule(code=_CUDA, options=("--std=c++11",))
    return tuple(module.get_function(n) for n in ("pack128", "pack64", "pairs", "expand", "make_phase"))


def _positive_int(value, name):
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(name + " must be a positive integer") from exc
    if value <= 0:
        raise ValueError(name + " must be positive")
    return value


class VVVPlan:
    """Reusable workspace; use one plan per concurrent CUDA stream/thread.

    ``memory_limit_gb`` is a decimal GB device-wide admission limit. Existing
    allocations are included and 512 MiB is reserved for CUDA/library overhead.
    Host input is streamed; the entire field is never copied onto the GPU.
    Other processes can still allocate memory after admission; CUDA cannot impose
    an exclusive device-wide quota. A plan does not cache eigenfields or results.

    ``phase_convention='legacy'`` uses exp[-2πi(Px*x+Py*y+Pz*z)/Nx], matching
    the old method. ``'physical'`` divides each component by its own extent.
    Both conventions coincide on cubic lattices.
    """

    def __init__(self, ne, spatial_shape, backend="cupy", memory_limit_gb=15.0,
                 site_chunk=None, phase_convention="legacy"):
        self.ne = _positive_int(ne, "ne")
        self.spatial_shape = tuple(_positive_int(v, "spatial extent") for v in spatial_shape)
        if len(self.spatial_shape) != 3:
            raise ValueError("spatial_shape must be (Nz, Ny, Nx)")
        if phase_convention not in ("legacy", "physical"):
            raise ValueError("phase_convention must be 'legacy' or 'physical'")
        self.phase_convention = phase_convention
        self.volume = math.prod(self.spatial_shape)
        self.backend = getattr(backend, "__name__", backend)
        if self.backend not in ("numpy", "cupy"):
            raise ValueError("backend must be 'numpy' or 'cupy'")
        if not np.isfinite(memory_limit_gb) or memory_limit_gb <= 0:
            raise ValueError("memory_limit_gb must be finite and positive")
        self.memory_limit_bytes = int(memory_limit_gb*1e9)
        self.safety_reserve_bytes = 512*1024**2 if self.backend == "cupy" else 0
        self.device_used_bytes_at_creation = 0
        self._closed = False
        self._peak = 0
        self._pool = None
        self._xp = np
        self._device = None
        n = self.ne
        self.npairs = n*(n-1)//2
        # raw AoS staging + packed color arrays + packed pairs, all complex128.
        self._bytes_per_site = 16*(6*n+self.npairs+1)
        self._fixed_bytes = 16*(self.npairs*n+n**3)+8*self.npairs
        available = self.memory_limit_bytes
        if self.backend == "cupy":
            import cupy as cp
            self._xp = cp
            self._device = cp.cuda.runtime.getDevice()
            self._stream = cp.cuda.get_current_stream()
            # Initialize libraries before measuring other device usage.
            self._handle = cp.cuda.device.get_cublas_handle()
            self._cuda = _kernels(self._device)
            free, total = cp.cuda.runtime.memGetInfo()
            self.device_used_bytes_at_creation = total-free
            available = min(free, self.memory_limit_bytes-(total-free))
            self._pool = cp.cuda.MemoryPool()
        # CuPy rounds individual allocations to 512 bytes.
        available -= self.safety_reserve_bytes+4096
        maximum = (available-self._fixed_bytes)//self._bytes_per_site
        if maximum < 1:
            raise MemoryError("Not enough GPU/budget space for VVV workspace and safety reserve")
        if site_chunk is None:
            # Measured on target gfx906: 1024 matches 2048 speed at half the
            # pair-buffer memory, and beats 4096/8192. CUDA default uses 4096.
            desired = (1024 if self._xp.cuda.runtime.is_hip else 4096) if self.backend == "cupy" else 512
            self.site_chunk = min(self.volume, desired, maximum)
            if self.site_chunk >= 256:
                self.site_chunk = self.site_chunk//256*256
        else:
            self.site_chunk = min(self.volume, _positive_int(site_chunk, "site_chunk"))
            if self.site_chunk > maximum:
                raise MemoryError("Requested site_chunk exceeds the memory budget; reduce it")
        self.workspace_bytes = self._fixed_bytes+self._bytes_per_site*self.site_chunk
        self._pa, self._pb = (v.astype(np.int32) for v in np.triu_indices(n, 1))
        self._alpha = np.array(1+0j, np.complex128)
        self._zero = np.array(0+0j, np.complex128)
        self._one = np.array(1+0j, np.complex128)
        if self.backend == "cupy":
            # Private pool: no modification or flushing of the caller's CuPy pool.
            self._pool.set_limit(size=available)
            with cp.cuda.using_allocator(self._pool.malloc):
                self._allocate()
            self._track()
        else:
            self._allocate()

    def _allocate(self):
        xp, n, k = self._xp, self.ne, self.site_chunk
        self._raw = xp.empty((n,k,3), dtype=np.complex128)
        self._colors = xp.empty((3,n,k), dtype=np.complex128)
        self._phase = xp.empty(k, dtype=np.complex128)
        self._pairs = xp.empty((self.npairs,k), dtype=np.complex128)
        self._u = xp.empty((self.npairs,n), dtype=np.complex128)
        self._a = xp.asarray(self._pa)
        self._b = xp.asarray(self._pb)

    def _track(self):
        if self._pool is not None:
            with self._xp.cuda.Device(self._device):
                self._peak = max(self._peak, self._pool.total_bytes())

    def memory_report(self):
        """Allocation accounting; pool figures exclude CUDA context/library memory."""
        self._track()
        reserved = 0
        if self._pool is not None:
            with self._xp.cuda.Device(self._device):
                reserved = self._pool.total_bytes()
        return dict(site_chunk=self.site_chunk, workspace_bytes=self.workspace_bytes,
                    pool_reserved_bytes=reserved,
                    peak_pool_reserved_bytes=self._peak,
                    memory_limit_bytes=self.memory_limit_bytes,
                    safety_reserve_bytes=self.safety_reserve_bytes,
                    device_used_bytes_at_creation=self.device_used_bytes_at_creation)

    def contract(self, eigenvectors, momentum=(0,0,0), return_numpy=True):
        """Return an independent (Ne,Ne,Ne) complex128 tensor, on host by default."""
        if self._closed:
            raise RuntimeError("VVVPlan is closed")
        expected = (self.ne,)+self.spatial_shape+(3,)
        if getattr(eigenvectors, "shape", None) != expected:
            raise ValueError("eigenvectors.shape must be " + str(expected))
        if np.dtype(eigenvectors.dtype) not in (np.dtype("complex64"), np.dtype("complex128")):
            raise TypeError("eigenvectors must have complex64 or complex128 dtype")
        momentum = np.asarray(momentum, dtype=np.float64)
        if momentum.shape != (3,) or not np.isfinite(momentum).all():
            raise ValueError("momentum must contain three finite values (Px,Py,Pz)")
        nz,ny,nx = self.spatial_shape
        scaled = momentum/(nx if self.phase_convention == "legacy" else np.array([nx,ny,nz]))
        if self.backend == "numpy":
            if not isinstance(eigenvectors, np.ndarray):
                raise TypeError("numpy backend requires a numpy array")
            return self._contract_numpy(eigenvectors, scaled)
        cp = self._xp
        if cp.cuda.runtime.getDevice() != self._device:
            raise RuntimeError("Use VVVPlan on the CUDA device where it was created")
        if cp.cuda.get_current_stream().ptr != self._stream.ptr:
            raise RuntimeError("Use VVVPlan on the CUDA stream where it was created")
        if isinstance(eigenvectors, cp.ndarray) and eigenvectors.device.id != self._device:
            raise ValueError("eigenvectors must be on the plan's CUDA device")
        # Recheck admission when the caller has allocated other arrays since init.
        free,total = cp.cuda.runtime.memGetInfo()
        # Returned device outputs may still be owned by the caller. In that
        # case reserve another output rather than assuming the old one is free.
        needed = max(0, ((16*self.ne**3+511)//512)*512-self._pool.free_bytes())
        if total-free+needed+self.safety_reserve_bytes > min(total,self.memory_limit_bytes):
            raise MemoryError("Current device usage plus VVV workspace exceeds memory budget")
        with cp.cuda.using_allocator(self._pool.malloc):
            from cupy.cuda import cublas
            pointer_mode = cublas.getPointerMode(self._handle)
            stream = cublas.getStream(self._handle)
            try:
                cublas.setPointerMode(self._handle,cublas.CUBLAS_POINTER_MODE_HOST)
                cublas.setStream(self._handle,self._stream.ptr)
                out = self._contract_cuda(eigenvectors, scaled)
            finally:
                cublas.setPointerMode(self._handle,pointer_mode)
                cublas.setStream(self._handle,stream)
            self._track()
            return out.get() if return_numpy else out

    def _host_chunk(self, e, start, stop):
        # Normal pickle-loaded C arrays: view then copy only one spatial chunk.
        if e.flags.c_contiguous:
            return np.ascontiguousarray(e.reshape(self.ne,self.volume,3)[:,start:stop,:], dtype=np.complex128)
        # Also support arbitrary/negative strides without copying the full field.
        s = np.arange(start, stop)
        nz,ny,nx = self.spatial_shape
        return np.ascontiguousarray(e[:,s//(nx*ny),(s//nx)%ny,s%nx,:], dtype=np.complex128)

    def _contract_cuda(self, e, scaled):
        from cupy.cuda import cublas
        cp,n,kmax,m = self._xp,self.ne,self.site_chunk,self.npairs
        out = cp.empty((n,n,n), dtype=np.complex128)
        if n < 3:
            out.fill(0)
            return out
        nz,ny,nx = self.spatial_shape
        for start in range(0,self.volume,kmax):
            k = min(kmax,self.volume-start)
            self._cuda[4](((k+255)//256,), (256,),
                          (self._phase,np.int32(k),np.int64(start),np.int32(nx),np.int32(ny),
                           *(np.float64(v) for v in scaled)))
            if isinstance(e, np.ndarray):
                host = self._host_chunk(e,start,start+k)
                # Copy compact host data to the beginning of the reusable staging buffer.
                # Keep host alive until transfer completes, including non-default
                # streams. Only the plan's stream is synchronized.
                raw = self._raw.reshape(-1)[:n*k*3].reshape(n,k,3)
                raw.set(host, stream=self._stream)
                self._stream.synchronize()
                strides = (k*3,0,0,3,1)
                # Compact staging is treated as one x-axis; phase already uses
                # the global lattice coordinates of this spatial chunk.
                args = (raw,self._colors,self._phase,np.int32(n),np.int32(k),np.int32(kmax),np.int64(0),
                        np.int32(k),np.int32(1),*(np.int64(v) for v in strides))
                self._cuda[0](((n*k+255)//256,), (256,), args)
            else:
                strides = tuple(v//e.itemsize for v in e.strides)
                args = (e,self._colors,self._phase,np.int32(n),np.int32(k),np.int32(kmax),np.int64(start),
                        np.int32(nx),np.int32(ny),*(np.int64(v) for v in strides))
                self._cuda[0 if e.dtype == np.complex128 else 1](((n*k+255)//256,), (256,), args)
            self._cuda[2](((m*k+255)//256,), (256,),
                          (self._colors,self._pairs,self._a,self._b,np.int32(n),np.int32(m),np.int32(k),np.int32(kmax)))
            # Row-major U = pairs @ colors[2].T. cuBLAS sees U.T, no conjugation.
            cublas.setStream(self._handle,self._stream.ptr)
            cublas.zgemm(self._handle,cublas.CUBLAS_OP_T,cublas.CUBLAS_OP_N,
                        n,m,k,self._alpha.ctypes.data,self._colors[2].data.ptr,kmax,
                        self._pairs.data.ptr,kmax,
                        (self._zero if start==0 else self._one).ctypes.data,self._u.data.ptr,n)
        self._cuda[3](((n**3+255)//256,), (256,), (self._u,out,np.int32(n)))
        return out

    def _contract_numpy(self, e, scaled):
        n,kmax = self.ne,self.site_chunk
        out = np.zeros((n,n,n), dtype=np.complex128)
        if n < 3:
            return out
        nz,ny,nx = self.spatial_shape
        self._u.fill(0)
        for start in range(0,self.volume,kmax):
            k = min(kmax,self.volume-start)
            raw = self._host_chunk(e,start,start+k)
            colors = raw.transpose(2,0,1)
            s = np.arange(start,start+k)
            phase = np.exp(-2j*np.pi*(scaled[0]*(s%nx)+scaled[1]*((s//nx)%ny)+scaled[2]*(s//(nx*ny))))
            # Loop over rows to avoid NumPy fancy-index temporaries of size M*K.
            for p,(a,b) in enumerate(zip(self._pa,self._pb)):
                self._pairs[p,:k] = colors[0,a]*colors[1,b]-colors[1,a]*colors[0,b]
            self._u += self._pairs[:,:k] @ (colors[2]*phase).T
        for a in range(n-2):
            for b in range(a+1,n-1):
                c = np.arange(b+1,n)
                ab = a*(2*n-a-1)//2+b-a-1
                bc = b*(2*n-b-1)//2+c-b-1
                ac = a*(2*n-a-1)//2+c-a-1
                v = self._u[ab,c]+self._u[bc,a]-self._u[ac,b]
                out[a,b,c]=out[b,c,a]=out[c,a,b]=v
                out[a,c,b]=out[c,b,a]=out[b,a,c]=-v
        return out

    def close(self):
        """Release workspace; already returned tensors remain valid."""
        if self._closed:
            return
        if self._pool is not None:
            with self._xp.cuda.Device(self._device):
                self._stream.synchronize()
                self._release()
                self._pool.free_all_blocks()
        else:
            self._release()
        self._closed = True

    def _release(self):
        for name in ("_raw","_colors","_phase","_pairs","_u","_a","_b"):
            if hasattr(self,name):
                delattr(self,name)

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()


def vvv(eigenvectors, momentum=(0,0,0), backend=None, memory_limit_gb=15.0,
        site_chunk=None, return_numpy=True, phase_convention="legacy"):
    """One-shot interface. Reuse VVVPlan to amortize allocation across calls."""
    if backend is None:
        backend = "numpy" if isinstance(eigenvectors,np.ndarray) else "cupy"
    with VVVPlan(eigenvectors.shape[0],eigenvectors.shape[1:4],backend=backend,
                 memory_limit_gb=memory_limit_gb,site_chunk=site_chunk,
                 phase_convention=phase_convention) as plan:
        return plan.contract(eigenvectors,momentum,return_numpy=return_numpy)
