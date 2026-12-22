# Overview

This documentation describes PyQCU 0.5.2. PyQCU provides lattice-QCD Dirac operators and solvers for four-dimensional
gauge fields. The public Python port is the set of **root shortcuts** exported
directly on `pyqcu`:

- six four-stage production facades: `pyqcu.mrhs` (`dirac_mrhs`),
  `pyqcu.matvec` (`dirac_matvec`), `pyqcu.laplace_matvec`,
  `pyqcu.laplace_eigen`, `pyqcu.stout_smear`, `pyqcu.gauss_gauge`
  (`GaussGauge`);
- root production helpers: `pyqcu.get_*` and `pyqcu.save_*` for layouts,
  LIME/HDF5/NPY I/O, sources, boundary phases, spin bases, eigen lists,
  perambulators and propagators.

Internal modules and native bindings are implementation details and are not
part of the user port.

## Production backends

| Backend | Target | Implementation | Role |
|---|---|---|---|
| `cuda-qcu` | NVIDIA GPU / Hygon DCU | C++ CUDA/DCU kernels + Cython bridge | **production** |
| `kupl-qcu` | x86_64 / aarch64 CPU | independent C++17 MPI + OpenMP library | **production** |
| `torch-qcu` | CPU / NVIDIA GPU / Ascend NPU | PyTorch/CANN | reference, CPU/portable checks and compatibility fallback |

`cuda-qcu` and `kupl-qcu` implement the same 52-entry native C ABI surface
(52/0 parity, including the tagged transition-stencil builder), and both
support multi-rank fused multi-RHS kernels with c128/c64 mixed coarse
hierarchies and the fine64 mirror. One Python process is one MPI rank and one
device for native production runs; distributed work is expressed with
`grid_size` and MPI across processes.

## Root API contract

All six facades share one lifecycle:

1. `give(...)` stores caller-owned inputs/outputs and parameters by reference
   (no tensor copies);
2. `init()` opens the native hierarchy/session;
3. `run()` executes over the current input/output lists and writes the output
   tensors in place;
4. `end()` releases intermediate/native resources without freeing the caller's
   tensors.

Input and output tensors are **rank-local**: gauge `[3,3,4,x,y,z,t]`,
fermion `[4,3,x,y,z,t]`; `whole_lat_size` is the global `[X,Y,Z,T]` and
`grid_size` the process grid `[Gx,Gy,Gz,Gt]`, whose product must equal the
MPI communicator size. Batch options (`mrhs_batch`, `matvec_batch`,
`stout_smear_batch`, ...) must divide the list length; lists may be replaced
between `init()` and `end()`.

## Production scope

- `pyqcu.mrhs`: real Legacy multigrid (`solver="multigrid"`, `levels=2`,
  FGMRES + MR smoothing, in-run setup without MG cache) and standalone
  Clover BiCGStab (`solver="bicgstab"`, `levels=1`), including shared-setup
  multi-RHS and mixed precision, on `cuda-qcu` and `kupl-qcu`.
- `pyqcu.matvec`: full Wilson-Clover dslash;
  `pyqcu.laplace_matvec`: 3D gauge-covariant Laplacian;
  `pyqcu.laplace_eigen`: multi-batch Laplacian eigenpairs;
  `pyqcu.stout_smear`: multi-gauge stout smearing;
  `pyqcu.gauss_gauge`: deterministic multi-field Gaussian SU(3) gauge
  generation on all three backends (parity-compressed internally on native
  backends, canonical `[3,3,4,x,y,z,t]` outputs).
- Root production helpers for rank decomposition, format conversion, source
  construction, contractions and HDF5/LIME/NPY output.

## Measured production baseline (L32, 4 DCU)

Input: LIME cfg11000, lattice `32x32x32x64`, grid `1 1 1 4` (local
`32x32x32x16`), one node with 4 ranks / 4 DCU, mass `-0.277`, csw
`1.160920226`, `t_boundary=-1`, c128 with `PYQCU_MG_COARSE_C64=1` and
`PYQCU_MG_FINE64=1`, 48 sources, solver target `5e-9`, acceptance gate `1e-8`,
no MG cache. Each arm passed its independent residual gate and CPU solution
comparison (`rel_l2` 5.0e-8–5.5e-8 vs QUDA).

| Arm | Solve time (s) | Iterations | Independent true residual | vs tuned QUDA |
|---|---:|---:|---|---:|
| Default MG (`fgmres`+`mr`, `mu_post=20`) | 187.456 | 35–39 | 1.745e-9–2.719e-9 | 3.72x |
| Best MG (`fgmres-mu10`) | 166.915 | 43–56 | 1.751e-9–2.823e-9 | 4.18x |
| Mixed-precision BiCGStab | 475.194 | 856–1156 | 2.962e-9–4.841e-9 | 1.47x |
| Tuned QUDA MG (`--mrhs 1`) | 697.550 (invert) | 253–297 | 4.791e-9–4.996e-9 | 1x |

Wall-clock numbers are conditional on the hardware, input and environment
recorded in the Supplement; always verify the configuration and input identity
before comparing runs.

## Documentation map

- Quick Start — install and one complete production `pyqcu.mrhs` solve
  (preset parameters at the top, gauge from `pyqcu.gauss_gauge` and always
  smeared by `pyqcu.stout_smear`).
- Core Features — `cuda-qcu` / `kupl-qcu` production facades and recipes.
- Auxiliary Features — root production helpers, portable validation and
  diagnostic commands.
- Installation & Troubleshooting — native build selection, environment
  variables and common failure modes.
- Supplement — layouts, ABI/parity notes, verification gates and production
  evidence details.
