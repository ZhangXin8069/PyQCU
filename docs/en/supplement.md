# Supplement

## Canonical layouts and conventions

- Gauge: `[3, 3, 4, x, y, z, t]` (canonical `CCDxyzt`); fermion:
  `[4, 3, x, y, z, t]` (`SCxyzt`); spacetime axes are always the last four.
- Root helpers encode the layout in every name (`CCDXYZT`, `SCXYZT`,
  `CCDxyzt`, `SCxyzt`, `Cxyz`, `ECxyz`, ...). Whole-lattice arrays are
  `XYZT`; rank-local arrays are `xyzt`; upper/lower letters distinguish the
  global and local extents and must not be mixed.
- HDF5/LIME datasets store `t` fastest (`z,y,x` in LIME payload order); use
  the root `get_*` / `save_*` helpers to convert between LIME/QDP, HDF5,
  NPY and canonical layouts instead of reshaping by hand.
- Boundary phases are four ±1 signs (`boundary_phase`) or the temporal sign
  (`t_boundary`); the root helper `get_boundary_phase_word_from_boundary_phase`
  produces the 4-bit ABI word for diagnostics. Parity-split fields compress the
  time axis to `T/2`; do not reshape a full field into parity layout manually.
- One Python process is one MPI rank and one device. `grid_size` defines the
  4D process grid; each rank owns a local block of size `whole_lat_size /
  grid_size` and loads or generates only its own rank-local fields.

## Native backends and ABI parity

| Property | `cuda-qcu` | `kupl-qcu` |
|---|---|---|
| Target | NVIDIA GPU / Hygon DCU | x86_64 / aarch64 CPU |
| Implementation | C++ CUDA/DCU kernels + Cython bridge | independent C++17 MPI + OpenMP library |
| C ABI symbols | 52 | 52 (full parity; CUDA-only 0) |
| Legacy MG | levels 2–4, in-run setup, tagged transition builder | levels 2 (in-run and distributed setup) |
| Fused multi-RHS | Legacy-MG and standalone Clover BiCGStab | Legacy-MG and standalone Clover BiCGStab |
| Multi-rank fused MG | supported | supported (L8/L16 probes and CUDA cross-check PASS) |
| Mixed coarse / fine64 | supported | supported (same fused path, CUDA cross-check 4.2e-7 on L8) |

Internal C ABI entry points (`apply*Qcu`, `get*Qcu`, `verify*Qcu`) are
implementation details; user programs use the root facades and root helpers
documented on the previous pages.

## Production verification gates

- **Independent residual:** always recompute `||A x - b|| / ||b||` with a
  different operator path (for example root `pyqcu.matvec` or the CPU
  comparison used in production scripts); never use only a solver recurrence
  residual.
- **MG gate:** a valid MG run has `preconditioner_gate_events == 0` and
  `preconditioner_gate_disabled == False` in the per-source report.
- **Configuration identity:** before comparing performance, record the
  lattice, local shape, MPI grid, dtype, mass/kappa, csw, boundary phase,
  solver/levels, `dof`, `mg_grid`, `mu_pre`/`mu_post`, tolerances, source type
  and coordinates, gauge identity/SHA-256, hardware (GPU/DCU/CPU, memory,
  NUMA), compiler/toolkit versions and library SHA-256. Wall-clock numbers
  without this identity are not comparable.
- **Quick gate:** `python -m pyqcu.test --quick` runs 30 tier-0 cases on
  `8x8x8x16` c64 single rank (no data files) as a fast correctness port; it is
  not a performance benchmark.
- **Multi-rank gate:** run `python -m pyqcu.test --quick` with MPI or the
  shipped test drivers for multi-rank checks; `SKIP` never counts as `PASS`.

## Release and development notes

- Version 0.5.3 completes the T1-T8 production measurement phase: adds MRHS
  batch/tail handling and deeper Legacy-MG (`levels=2..4`) support and setup
  optimizations across CUDA/KUPL/Torch, adds `--skip-postprocess` and
  `--source-count` temporary-compromise paths for the L48 matrix, and ships
  the 54-cell final measurements workbook
  (`docs/PyQCU_final_measurements_20261223.xlsx`) with L48 rows marked
  temporary compromise; T6 levels-trend remains an open item.
- Version 0.5.2 fixes installed-package native library resolution: bundled
  KUPL/CUDA libraries take precedence over ambient `libqcu.so` libraries and
  environment overrides, the CUDA bridge links its companion with
  `DT_RPATH`, and `pyqcu --selftest` fails closed if a foreign `libqcu.so` is
  mapped. It also updates the `refer/runs/` examples to refer/huzc 12SC and
  refer/sush tSSEE (E=2, 128 sources) conventions with archived run logs.
- Version 0.5.1 adds the root `pyqcu.gauss_gauge` facade on all three
  backends, rewrites the documentation examples as complete runnable scripts
  with top-level presets and mandatory `pyqcu.stout_smear`, and archives the
  12 multi-rank L8/L24 `refer/runs/` reference scripts.
- Version 0.4.0 introduced fused multi-RHS kernels and the C++ levels=3
  tagged Galerkin transition builder; 0.4.1 fixed the NVIDIA CUDA build by
  restricting the DTK/AMDGPU float-rounding inline asm to AMDGPU targets and
  using `__fmul_rn`/`__fadd_rn`/`__fsub_rn`/`__fmaf_rn` elsewhere. The DTK
  binary and asset hashes are unchanged.
- Version 0.5.0 closes the KUPL/CUDA ABI surface to 52/0 (including the
  transition builder), completes KUPL fused multi-RHS multi-rank,
  mixed-precision coarse and fine64 parity with CUDA, and reorders this site
  around the root API with `cuda-qcu`/`kupl-qcu` as the production focus.
- The shipped tier-0 quick gate and documentation examples are the release
  correctness gates; historical measurement logs and hardware workbooks are
  archived in the source repository under `logs/` and `data/`, not in this
  documentation site.
- For the complete root helper index, see the `pyqcu` namespace table on the
  Auxiliary Features page; new production code should import only root
  shortcuts and keep algorithm/configuration state in explicit facade
  arguments rather than reaching into internal backend modules.
