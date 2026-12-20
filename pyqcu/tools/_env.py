"""Environment and resource snapshot utilities.

Consolidated from logs/dev78_2/main.py::_git_snapshot/_gpu_snapshot/_gpu_used_mb/
rss_kb/cache_disk_mb/dump_env_h5 and pyqcu/testing/qcu/multigrid/scaling/benchmark.py
(the scaling suite was removed on 2026-10-15).
Purpose: benchmark environment snapshots (env.h5, cross-environment comparison)
and runtime resource statistics.
"""
import os
import resource
import socket
import subprocess
import sys
from typing import Dict, Optional

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def git_snapshot() -> Dict[str, str]:
    """git branch and latest commit (returns '?' placeholders if the subprocess fails)."""
    try:
        br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                            cwd=_REPO, capture_output=True, text=True, timeout=10)
        hd = subprocess.run(["git", "log", "-1", "--oneline"],
                            cwd=_REPO, capture_output=True, text=True, timeout=10)
        return {"branch": br.stdout.strip() or "?", "head": hd.stdout.strip() or "?"}
    except Exception:
        return {"branch": "?", "head": "?"}


def gpu_snapshot() -> str:
    """nvidia-smi static GPU information (index,name,memory.total,driver_version; returns '?' if unavailable)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "?"
    except Exception:
        return "?"


def gpu_used_mb() -> str:
    """Sample current memory usage of each GPU (nvidia-smi, MB; returns '?' if unavailable)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip().replace("\n", "; ") or "?"
    except Exception:
        return "?"


def rss_kb() -> int:
    """Peak RSS of this process (KB, getrusage ru_maxrss)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def nullvec_cache_dir() -> str:
    """Shared cache directory for null vectors/coarse operators (overridable via PYQCU_NULLVEC_CACHE)."""
    return os.environ.get("PYQCU_NULLVEC_CACHE",
                          os.path.join(_REPO, "data", "logs", "nullvec_cache"))


def cache_disk_mb(directory: Optional[str] = None) -> float:
    """Directory disk usage (du -s, MB; returns 0.0 if the directory is missing or du fails)."""
    target = directory or nullvec_cache_dir()
    try:
        out = subprocess.run(["du", "-s", target], capture_output=True,
                             text=True, timeout=10)
        if out.returncode != 0 or not out.stdout.strip():
            return 0.0
        return int(out.stdout.split()[0]) / 1024.0
    except Exception:
        return 0.0


def dump_env_h5(path: Optional[str] = None,
                cmdline: Optional[str] = None) -> Dict:
    """Write an environment snapshot to .h5 (via tools.save_dict_h5) and return the snapshot dict.

    Snapshot contents: git branch/head, static GPU information, torch version/CUDA device count,
    hostname, command line.  By default writes to ./env.h5 (current working directory).
    """
    import torch
    from pyqcu.tools._io import save_dict_h5
    g = git_snapshot()
    env = {"branch": g["branch"], "head": g["head"],
           "gpu": gpu_snapshot(),
           # Always the torch version: "cpu" here made a CPU/NPU snapshot
           # unable to establish the software identity it exists to record.
           "torch": torch.__version__,
           "cuda_devices": torch.cuda.device_count(),
           "host": socket.gethostname(),
           "cmdline": " ".join(sys.argv) if cmdline is None else cmdline}
    save_dict_h5(path or os.path.join(os.getcwd(), "env.h5"), {"env": env})
    return env
