"""
Hierarchical memory management: VRAM -> RAM -> disk (data/) automatic spill.

When device memory runs low, move non-essential tensors to host memory; when
host memory runs low, spill to disk (h5py), and restore on demand. The default
disk path is ${HOME}/PyQCU/data (consistent with task 22).

Design:
- HierarchicalTensor: three-tier storage abstraction for one tensor
  (VRAM/RAM/DISK), LRU-friendly
- HierarchicalCache: multi-tensor LRU cache with on-demand offload/reload,
  thread-safe
- Utility functions: offload_to_ram / offload_to_disk / reload_to_vram

Reuses save_tensor_h5 / load_tensor_h5 from existing pyqcu/tools/_io.py (h5py
is multithread-safe, independent File handle per call).

sm compatibility note: this module involves no kernel compilation, only data
movement; sm compatibility is handled uniformly for sm60 by
cpp/cuda/qcu/CMakeLists-nv.txt.
"""
import os
import time
import threading
from pathlib import Path
from typing import Dict, Optional

import torch

try:
    import psutil
except ImportError:  # Keep the solver importable in minimal runtime environments.
    psutil = None

try:
    from pyqcu.tools._io import save_tensor_h5, load_tensor_h5
except ImportError:
    from _io import save_tensor_h5, load_tensor_h5  # fallback

DEFAULT_CACHE_DIR = Path.home() / "PyQCU" / "data"
DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _norm_device(device) -> torch.device:
    """Canonicalize a device object: indexless 'cuda' expands to the current
    device 'cuda:N'.

    torch.device('cuda') != torch.device('cuda:0') (equality includes the
    index); otherwise to_device would misjudge an indexless input as "not on
    the target device" and fall into the reload branch.
    """
    d = torch.device(device)
    if d.type == 'cuda' and d.index is None:
        d = torch.device('cuda', torch.cuda.current_device())
    return d


def _ram_available_bytes() -> int:
    if psutil is not None:
        try:
            return int(psutil.virtual_memory().available)
        except Exception:
            pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    # Conservative fallback on systems without psutil or /proc/meminfo.
    return 4 * 1024**3

def _vram_available_bytes(device: torch.device) -> int:
    try:
        if not torch.cuda.is_available():
            return 0
        # torch.cuda.mem_get_info is available in 2.0+
        free, total = torch.cuda.mem_get_info(device)
        return free
    except Exception:
        try:
            # Fallback: total - allocated
            props = torch.cuda.get_device_properties(device)
            total = props.total_memory
            allocated = torch.cuda.memory_allocated(device)
            return max(0, total - allocated)
        except Exception:
            return 0

class HierarchicalTensor:
    """
    Three-tier storage for one tensor.

    - vram: torch.Tensor on GPU (None once offloaded)
    - ram: torch.Tensor on CPU (pin_memory optional)
    - disk_path: Path on disk (h5py)

    Migration policy:
    - offload_to_ram(): vram -> ram (cpu), release vram
    - offload_to_disk(): ram/vram -> disk (h5), release ram/vram
    - to_device(device): ensure VRAM on the specified device (reload from
      ram/disk on demand)
    """
    def __init__(self, tensor: torch.Tensor, name: str, cache_dir: Path = DEFAULT_CACHE_DIR, keep_ram: bool = True):
        self.name = name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.disk_path = self.cache_dir / f"hier_{name}.h5"
        self.shape = tuple(tensor.shape)
        self.dtype = tensor.dtype
        self.keep_ram = keep_ram
        # Initially in VRAM
        self.vram: Optional[torch.Tensor] = tensor
        self.ram: Optional[torch.Tensor] = None
        self.on_disk = False
        # Reentrant: offload_to_ram holds the lock and falls back to
        # offload_to_disk, which acquires it again.  A plain Lock deadlocks the
        # RAM-overflow path (and the exception fallback) forever.
        self.lock = threading.RLock()
        self.last_access = time.time()

    def offload_to_ram(self) -> bool:
        with self.lock:
            if self.vram is None:
                return False
            try:
                # Try spilling to RAM; if RAM is insufficient, go directly to disk
                needed = self.vram.numel() * self.vram.element_size()
                if _ram_available_bytes() < needed * 1.2:
                    return self.offload_to_disk()
                self.ram = self.vram.detach().cpu()
                # Keep shape/dtype from vram for later reload, but release device memory
                del self.vram
                self.vram = None
                torch.cuda.empty_cache()
                self.last_access = time.time()
                return True
            except Exception as e:
                print(f"[Hierarchical] offload_to_ram {self.name} failed {e}, try disk")
                return self.offload_to_disk()

    def offload_to_disk(self) -> bool:
        with self.lock:
            # Prefer vram, then ram
            src = self.vram if self.vram is not None else self.ram
            if src is None and not self.on_disk:
                return False
            try:
                if src is not None:
                    # Save to disk
                    save_tensor_h5(src, str(self.disk_path), dataset="data", verbose=False)
                    self.on_disk = True
                    # Release
                    if self.vram is not None:
                        del self.vram
                        self.vram = None
                    if self.ram is not None:
                        del self.ram
                        self.ram = None
                    torch.cuda.empty_cache()
                self.last_access = time.time()
                return True
            except Exception as e:
                print(f"[Hierarchical] offload_to_disk {self.name} failed {e}")
                return False

    def to_device(self, device: torch.device) -> torch.Tensor:
        """Ensure the tensor is in VRAM on the specified device, reloading from
    RAM/DISK if necessary (with VRAM space check)."""
        with self.lock:
            device = _norm_device(device)
            if self.vram is not None and self.vram.device == device:
                self.last_access = time.time()
                return self.vram
            # Reload needed: check VRAM space; if insufficient, let the caller
            # offload other tensors first (coordinated by HierarchicalCache)
            # Here try allocation directly; on OOM raise for the caller to
            # catch and trigger LRU offload
            if self.on_disk:
                # Load from disk
                t = load_tensor_h5(str(self.disk_path), dataset="data", device=device, verbose=False)
                self.vram = t
                self.last_access = time.time()
                return self.vram
            if self.ram is not None:
                # Move from RAM
                # Check VRAM space
                needed = self.ram.numel() * self.ram.element_size()
                if _vram_available_bytes(device) < needed * 1.2:
                    raise torch.cuda.OutOfMemoryError(f"VRAM insufficient for {self.name} {needed/1e9:.2f}GB")
                self.vram = self.ram.to(device, non_blocking=True)
                if not self.keep_ram:
                    del self.ram
                    self.ram = None
                self.last_access = time.time()
                return self.vram
            raise RuntimeError(f"[Hierarchical] {self.name} has no data in any tier")

    def is_on_vram(self) -> bool:
        return self.vram is not None

    def memory_tier(self) -> str:
        if self.vram is not None:
            return "VRAM"
        if self.ram is not None:
            return "RAM"
        if self.on_disk:
            return "DISK"
        return "NONE"

class HierarchicalCache:
    """
    Multi-tensor LRU hierarchical cache.

    - register(name, tensor): register a tensor (initially in VRAM)
    - ensure_fit(device, needed_bytes): ensure enough VRAM on device; if not,
      offload non-essential tensors to RAM/DISK in LRU order
    - get(name, device): get the tensor in VRAM on the specified device
      (automatic reload)
    - offload_lru(device, needed_bytes): offload in LRU order until
      needed_bytes is satisfied
    """
    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tensors: Dict[str, HierarchicalTensor] = {}
        self.lock = threading.Lock()

    def register(self, name: str, tensor: torch.Tensor, keep_ram: bool = True) -> HierarchicalTensor:
        with self.lock:
            ht = HierarchicalTensor(tensor, name, cache_dir=self.cache_dir, keep_ram=keep_ram)
            self.tensors[name] = ht
            return ht

    def get(self, name: str, device: torch.device) -> torch.Tensor:
        ht = self.tensors.get(name)
        if ht is None:
            raise KeyError(f"[HierarchicalCache] {name} not found")
        # Try fetching directly; on OOM trigger LRU offload and retry
        try:
            return ht.to_device(device)
        except torch.cuda.OutOfMemoryError:
            # Need to offload other tensors
            needed = ht.ram.numel()*ht.ram.element_size() if ht.ram is not None else 1024**3
            self.offload_lru(device, needed)
            return ht.to_device(device)

    def offload_lru(self, device: torch.device, needed_bytes: int):
        """Offload inactive tensors in LRU order until VRAM satisfies needed_bytes or nothing more can be offloaded."""
        with self.lock:
            device = _norm_device(device)
            # Sort by last_access; offload least recently accessed first
            candidates = sorted(self.tensors.values(), key=lambda x: x.last_access)
            for ht in candidates:
                if _vram_available_bytes(device) >= needed_bytes * 1.2:
                    break
                if ht.is_on_vram() and ht.vram.device == device:
                    # Avoid offloading the tensor currently being requested (caller guarantees this)
                    # LRU order here, skipping recently accessed entries (possibly the current request)
                    if ht.name == getattr(ht, '_exclude', None):
                        continue
                    # Prefer RAM; if RAM is insufficient, use DISK
                    if _ram_available_bytes() > ht.vram.numel()*ht.vram.element_size()*1.2:
                        ht.offload_to_ram()
                    else:
                        ht.offload_to_disk()

    def status(self) -> Dict[str, str]:
        return {k: v.memory_tier() for k, v in self.tensors.items()}

# Convenience functions (stateless)
def offload_to_ram(tensor: torch.Tensor) -> torch.Tensor:
    """Move a tensor from VRAM to RAM, releasing device memory and returning a CPU tensor."""
    cpu = tensor.detach().cpu()
    del tensor
    torch.cuda.empty_cache()
    return cpu

def offload_to_disk(tensor: torch.Tensor, path: str, dataset: str = "data") -> None:
    """Spill a tensor to disk h5, releasing device and host memory."""
    save_tensor_h5(tensor, path, dataset=dataset, verbose=False)
    del tensor
    torch.cuda.empty_cache()

def reload_to_vram(path: str, dataset: str, device: torch.device) -> torch.Tensor:
    """Reload from disk or RAM back into VRAM."""
    return load_tensor_h5(path, dataset=dataset, device=device, verbose=False)
