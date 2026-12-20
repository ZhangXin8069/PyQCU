"""Point and random fermion sources in the canonical layout.

Sources are ``[4, 3, X, Y, Z, T]``.  ``point_source`` places a unit charge at
one spacetime site and optionally restricts spin/color; ``None`` fills every
component.  The performance convention uses a single-site point source with
all spin/color components, because it excites every eigenmode and gives a
fixed, reproducible iteration count.
"""
import math
from typing import Optional, List, Union
import torch
import pyqcu.cann as _torch

"""Source construction -- reference implementation PyQUDA pyquda_utils/source.py (point/wall/volume/momentum).

Layout convention: fermion field [4, 3, Lx, Ly, Lz, Lt] = [spin, color, x, y, z, t], with the four spacetime axes last.
When spin/color is None, that degree of freedom is filled entirely (no delta selection on spin/color).
"""


def _give_latt(latt_size: List[int], dtype: torch.dtype, device) -> torch.Tensor:
    return _torch.zeros([4, 3, *latt_size], dtype=dtype, device=device)


def point_source(latt_size: List[int], t_srce: List[int], spin: Optional[int] = None,
                 color: Optional[int] = None, dtype: torch.dtype = torch.complex128,
                 device=torch.device('cpu')) -> torch.Tensor:
    """Point source: spacetime delta(x - x_src), spin/color optional (None -> fill all).

    Args:
        latt_size: [Lx, Ly, Lz, Lt]
        t_srce: source coordinate [x, y, z, t]
    Returns:
        [4, 3, Lx, Ly, Lz, Lt] source field
    """
    b = _give_latt(latt_size, dtype, device)
    if spin is None:
        b[:, :, t_srce[0], t_srce[1], t_srce[2], t_srce[3]] = 1.0
    elif color is None:
        b[spin, :, t_srce[0], t_srce[1], t_srce[2], t_srce[3]] = 1.0
    else:
        b[spin, color, t_srce[0], t_srce[1], t_srce[2], t_srce[3]] = 1.0
    return b


def wall_source(latt_size: List[int], t_srce: int, spin: Optional[int] = None,
                color: Optional[int] = None, dtype: torch.dtype = torch.complex128,
                device=torch.device('cpu')) -> torch.Tensor:
    """Wall source: fill the full spatial volume at a fixed time slice, spin/color optional (None -> fill all)."""
    b = _give_latt(latt_size, dtype, device)
    if spin is None:
        b[:, :, :, :, :, t_srce] = 1.0
    elif color is None:
        b[spin, :, :, :, :, t_srce] = 1.0
    else:
        b[spin, color, :, :, :, t_srce] = 1.0
    return b


def volume_source(latt_size: List[int], spin: Optional[int] = None,
                  color: Optional[int] = None, dtype: torch.dtype = torch.complex128,
                  device=torch.device('cpu')) -> torch.Tensor:
    """Volume source: fill all spacetime, spin/color optional (None -> fill all)."""
    b = _give_latt(latt_size, dtype, device)
    if spin is None:
        b[:, :] = 1.0
    elif color is None:
        b[spin, :] = 1.0
    else:
        b[spin, color] = 1.0
    return b


def z2_source(latt_size: List[int], seed: Optional[int] = None,
              dtype: torch.dtype = torch.complex128, device=torch.device('cpu'),
              verbose: bool = False) -> torch.Tensor:
    """Z2 random-noise source: each degree of freedom independently takes +/-1 (real-valued), used for random-source averaging.

    Args:
        seed: random seed (None -> do not reset the global seed)
    """
    if seed is not None:
        torch.manual_seed(seed)
        if isinstance(device, torch.device) and device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
    sign = torch.randint(0, 2, [4, 3, *latt_size], device=device) * 2.0 - 1.0
    b = sign.to(dtype)
    if verbose:
        print(f"PYQCU::LATTICE::SOURCE:\n Z2 source generated with seed={seed}, norm={_torch.norm(b)}")
    return b


def momentum_source(latt_size: List[int], mode: List[int], t_srce: Optional[int] = None,
                    spin: Optional[int] = None, color: Optional[int] = None,
                    dtype: torch.dtype = torch.complex128,
                    device=torch.device('cpu')) -> torch.Tensor:
    """Plane-wave momentum source: exp(i*2*pi*(n.x)/L), mode=[nx, ny, nz, nt] integer mode numbers.

    t_srce=None -> all spacetime (volume-type momentum source); int -> fixed time slice (wall-type momentum source).
    """
    Lx, Ly, Lz, Lt = latt_size
    nx, ny, nz, nt = mode
    x = torch.arange(Lx, device=device).view(-1, 1, 1, 1).to(torch.float64)
    y = torch.arange(Ly, device=device).view(1, -1, 1, 1).to(torch.float64)
    z = torch.arange(Lz, device=device).view(1, 1, -1, 1).to(torch.float64)
    t = torch.arange(Lt, device=device).view(1, 1, 1, -1).to(torch.float64)
    two_pi_over_l = [2.0 * math.pi / float(L) for L in latt_size]
    phase = torch.exp(1j * (nx * x * two_pi_over_l[0] + ny * y * two_pi_over_l[1]
                            + nz * z * two_pi_over_l[2] + nt * t * two_pi_over_l[3])).to(dtype)
    if t_srce is not None:
        b = wall_source(latt_size, t_srce, spin, color, dtype, device)
    else:
        b = volume_source(latt_size, spin, color, dtype, device)
    if spin is None:
        b[:, :] *= phase.unsqueeze(0).unsqueeze(0)
    elif color is None:
        b[spin, :] *= phase.unsqueeze(0)
    else:
        b[spin, color] *= phase
    return b


def fermion_source(latt_size: List[int], kind: str, t_srce: Union[List[int], int, None] = None,
                   spin: Optional[int] = None, color: Optional[int] = None,
                   mode: Optional[List[int]] = None, seed: Optional[int] = None,
                   dtype: torch.dtype = torch.complex128,
                   device=torch.device('cpu')) -> torch.Tensor:
    """Unified dispatch entry point (PyQUDA source() semantics): kind in {point, wall, volume, momentum, z2}.

    point -> t_srce=[x,y,z,t]; wall -> t_srce=int; momentum -> mode required;
    z2 -> seed optional; volume -> other arguments ignored.
    """
    kind = kind.lower()
    if kind == 'point':
        assert isinstance(t_srce, list), "point source requires t_srce=[x,y,z,t]"
        return point_source(latt_size, t_srce, spin, color, dtype, device)
    elif kind == 'wall':
        assert isinstance(t_srce, int), "wall source requires t_srce=int"
        return wall_source(latt_size, t_srce, spin, color, dtype, device)
    elif kind == 'volume':
        return volume_source(latt_size, spin, color, dtype, device)
    elif kind == 'momentum':
        assert mode is not None, "momentum source requires mode=[nx,ny,nz,nt]"
        assert t_srce is None or isinstance(t_srce, int), \
            "momentum source requires t_srce=None or int"
        return momentum_source(latt_size, mode, t_srce, spin, color, dtype, device)
    elif kind == 'z2':
        return z2_source(latt_size, seed, dtype, device)
    raise ValueError(f"PYQCU::LATTICE::SOURCE:\n unknown source kind '{kind}'")
