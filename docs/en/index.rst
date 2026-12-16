PyQCU
=====

Lattice-QCD Dirac operators and multigrid solvers for CPU, CUDA/DCU, and
Ascend NPU.

.. code-block:: bash

   pip install pyqcu

Direct Torch Clover BiCGStab call (see :doc:`quickstart` and :doc:`usage` for
the native KUPL/CUDA, mixed-precision and multigrid calls):

.. code-block:: python

   import pyqcu.cann as torch
   from pyqcu import lattice, tools
   from pyqcu.torch import dslash, solver

   lat = (8, 8, 8, 16)
   device = torch.device("cpu")
   U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64, device=device)
   lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
   kappa = 1.0 / (2.0 * 0.05 + 8.0)
   clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
   op = dslash.operator(
       U=U, clover_term=clover, kappa=float(kappa),
       boundary_phase=(1, 1, 1, -1), verbose=False)
   b = torch.randn((4, 3, *lat), dtype=torch.complex64, device=device)
   x = solver.bistabcg(
       b=b, matvec=op.matvec, tol=1e-5, max_iter=2000,
       x0=torch.zeros_like(b), if_rtol=True, verbose=False)
   residual = float(tools.norm(op.matvec(x) - b) / tools.norm(b))
   assert residual < 1e-4, residual

.. toctree::
   :maxdepth: 2
   :caption: User guide

   acknowledgements
   overview
   quickstart
   production
   usage
   conversion
   true_mg
   solvers
   mixed_precision
   install
   troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: Developer guide

   dev/index
   dev/backends
   dev/performance
   dev/testing

.. Hidden compatibility page: the old /performance URL now redirects to the
   developer guide.
.. toctree::
   :hidden:

   performance
