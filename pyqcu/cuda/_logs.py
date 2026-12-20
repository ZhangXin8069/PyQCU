"""C++ CUDA backend convergence log parser (clover_multigrid.log).

Consolidated from logs/dev78_2/main.py::parse_mg_log/_parse_conv_histories and
pyqcu/testing/qcu/multigrid/legacy/reference_benchmark.py::parse_mg_log (four
inlined duplicates of library-level convergence parsing; the legacy suite was
removed on 2026-10-15 and this module is its canonical location).

The C++ side (lattice_clover_multigrid.h) unconditionally writes:
  - CONVERGENCE_HISTORY: [r0,r1,...]   per-iteration residuals (one line per solve)
  - Residual(norm2):(v,...)            per-V-cycle residual points
  - PROF_SECTIONS: k=v(ms) ...         per-section timing profile
  - Total iterations: N                total iteration count
"""
import os
import re
from typing import Dict, List, Optional, Tuple

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_LOG_PATH = os.path.join(_REPO, 'logs', 'clover_multigrid.log')


def parse_mg_log(path: Optional[str] = None) -> Tuple[List[float], Dict[str, float], Optional[int]]:
    """Parse the whole log -> (residual list, PROF_SECTIONS dictionary (ms), total iterations).

    The residual list merges two sources: each CONVERGENCE_HISTORY line takes the
    whole segment (the last one wins), and Residual(norm2) lines are appended one
    by one; when the file does not exist, returns ([], {}, None).
    """
    path = DEFAULT_LOG_PATH if path is None else path
    conv: List[float] = []
    prof: Dict[str, float] = {}
    n_iter: Optional[int] = None
    if not os.path.exists(path):
        return conv, prof, n_iter
    with open(path) as f:
        for line in f:
            m = re.search(r'CONVERGENCE_HISTORY:\s*\[([^\]]*)\]', line)
            if m:
                conv = [float(x) for x in m.group(1).split(',') if x.strip()]
                continue
            if "Residual(norm2)" in line:
                mm = re.search(r"Residual\(norm2\):\(([^,]+),", line)
                if mm:
                    conv.append(float(mm.group(1)))
                continue
            if "PROF_SECTIONS" in line:
                for tok in line.split("PROF_SECTIONS:")[1].split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        prof[k] = float(v.rstrip("ms"))
                continue
            m = re.search(r'Total iterations:\s*(\d+)', line)
            if m:
                n_iter = int(m.group(1))
    return conv, prof, n_iter


def parse_convergence_histories(path: Optional[str] = None, offset: int = 0) -> Tuple[List[List[float]], int]:
    """All CONVERGENCE_HISTORY entries after offset -> (histories, new offset).

    Incremental parsing: each call continues from the new offset returned last
    time, collecting the residual history of each successive solve in one-to-one
    correspondence (in multithreaded runs each solve emits one entry).  When
    offset exceeds the current file size (log truncated/rotated), it automatically
    re-reads from 0.
    """
    path = DEFAULT_LOG_PATH if path is None else path
    histories: List[List[float]] = []
    if not os.path.exists(path):
        return histories, offset
    size = os.path.getsize(path)
    start = offset if 0 <= offset <= size else 0
    with open(path) as f:
        f.seek(start)
        data = f.read()
    for line in data.splitlines():
        m = re.search(r'CONVERGENCE_HISTORY:\s*\[([^\]]*)\]', line)
        if m:
            histories.append([float(x) for x in m.group(1).split(',') if x.strip()])
    return histories, size
