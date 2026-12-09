PyQCU
=====

Lattice-QCD Dirac operators and multigrid solvers for CPU, CUDA/DCU, and
Ascend NPU.

.. code-block:: bash

   pip install pyqcu
   pyqcu --selftest

A first Clover solve (see :doc:`quickstart` for the full program):

.. code-block:: python

   import torch
   from pyqcu import lattice
   from pyqcu.torch import dslash, solver

   lat = (8, 8, 8, 16)
   U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
   lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
   kappa = torch.tensor([0.125])
   clover = dslash.make_clover(U=U, kappa=kappa)
   op = dslash.operator(U=U, clover_term=clover, kappa=kappa, verbose=False)
   b = torch.randn((4, 3, *lat), dtype=torch.complex64)
   x = solver.bistabcg(b=b, matvec=op.matvec, tol=1e-5, max_iter=500,
                       x0=torch.zeros_like(b), if_rtol=True, verbose=False)

.. toctree::
   :maxdepth: 2
   :caption: User guide

   overview
   quickstart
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
