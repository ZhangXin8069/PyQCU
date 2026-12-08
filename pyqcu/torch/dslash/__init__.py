"""Torch/CANN Wilson and Clover Dirac operators.

All tensors follow the PyQCU layout: gauge ``[3,3,4,X,Y,Z,T]``, fermion
``[4,3,X,Y,Z,T]``, Clover ``[4,3,4,3,X,Y,Z,T]``.  The four spacetime axes are
always last, so the operators also accept prefix axes (for example a batch).

A complete operator application
-------------------------------

>>> import torch
>>> from pyqcu import lattice
>>> from pyqcu.torch import dslash
>>> lat = (4, 4, 4, 4)
>>> U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
>>> _ = lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
>>> kappa = torch.tensor([0.125])
>>> clover = dslash.make_clover(U=U, kappa=kappa)
>>> op = dslash.operator(U=U, clover_term=clover, kappa=kappa, verbose=False)
>>> src = torch.randn((4, 3, *lat), dtype=torch.complex64)
>>> out = op.matvec(src)
>>> tuple(out.shape) == tuple(src.shape)
True

``operator.matvec(x)`` applies ``I + T_clover - (kappa/u_0) * hopping``.  The
bare hopping sum is available as ``give_wilson(..., with_I=False)``; the
parity helpers ``give_wilson_eo``/``give_wilson_oe`` return the hopping
contribution only, so the caller adds the on-site term back.

Clover construction
-------------------

``make_clover`` returns ``T`` without the identity; ``add_I``/``cut_I`` add or
remove it and ``inverse`` inverts the 12x12 on-site matrices in a batched
call.  For a complex128 field pass ``kappa`` as a Python float or a float64
tensor: the legacy ``torch.Tensor([kappa])`` is float32 and rounds the Clover
coefficient by about ``2**-27``.

Hopping factors
---------------

``give_hopping_plus``/``give_hopping_minus`` build the stencil matrices used
by ``operator``; most callers should use ``operator`` instead of assembling
them by hand.  The ``u_0`` and ``kappa`` scalars are read with ``float`` and
must be device-independent (a Python float is the safest choice).
"""

from ._wilson import give_wilson as give_wilson
from ._wilson import give_wilson_eo as give_wilson_eo
from ._wilson import give_wilson_oe as give_wilson_oe
from ._wilson import give_hopping_plus as give_hopping_plus
from ._wilson import give_wilson_plus as give_wilson_plus
from ._wilson import give_hopping_minus as give_hopping_minus
from ._wilson import give_wilson_minus as give_wilson_minus
from ._clover import make_clover as make_clover
from ._clover import add_I as add_I
from ._clover import cut_I as cut_I
from ._clover import inverse as inverse
from ._clover import give_clover as give_clover
from ._clover import give_clover_ee as give_clover_ee
from ._clover import give_clover_oo as give_clover_oo
from ._operator import hopping as hopping
from ._operator import sitting as sitting
from ._operator import operator as operator
from ._adapter import TorchLinearOperator as TorchLinearOperator
