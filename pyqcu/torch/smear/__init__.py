"""Gauge-link smearing (stout and Wuppertal) for the Torch backend.

Links are ``[3, 3, 4, X, Y, Z, T]``.  ``stout_smear`` follows the QUDA stout
convention: ``rho`` is the staple weight, ``nstep`` the number of
exponentiated updates, and ``dir_ignore`` the number of directions left
unsmeared (4 means none).  ``support_parallel=True`` performs the MPI halo
exchange; without it the smearing assumes a periodic single rank.
"""
from ._stout import stout_smear as stout_smear
from ._wuppertal import wuppertal_smear as wuppertal_smear
