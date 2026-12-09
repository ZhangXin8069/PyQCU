PyQCU
=====

面向 CPU、CUDA/DCU 与昇腾 NPU 的格点 QCD Dirac 算子与多重网格求解器。

.. code-block:: bash

   pip install pyqcu
   pyqcu --selftest

一个最小的 Clover 求解（完整程序见 :doc:`quickstart`）：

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
   :caption: 用户指南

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
   :caption: 开发者指南

   dev/index
   dev/backends
   dev/performance
   dev/testing

.. Hidden compatibility page: the old /performance URL now redirects to the
   developer guide.
.. toctree::
   :hidden:

   performance
