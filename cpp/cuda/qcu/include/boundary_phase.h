#ifndef _BOUNDARY_PHASE_H
#define _BOUNDARY_PHASE_H
#pragma once
// Four-direction global boundary phase for the CUDA/DCU backend.
//
// Semantics mirror cpp/kupl/qcu (kupl/lattice_geometry.h `boundary_phase`,
// `phase_sign`; lattice_wilson_dslash.cpp `boundary_hop_sign` and
// `source_at_delta`): a hop that *leaves the global extent* along a direction
// with p = -1 reads the negated neighbour spinor.  That is exactly the
// neighbour link having been multiplied by p, so the operator produced here
// equals the operator built from `p * U` links on the wrapping faces.
//
// A hop only wraps the *global* boundary when this rank already sits on the
// global edge in that direction; with grid[dim] == 1 every local wrap is a
// global wrap.  This is the CUDA counterpart of
//
//   last = grid[dim] - 1;
//   at_global_edge = grid[dim] == 1 ||
//                    (sign > 0 ? coord[dim] == last : coord[dim] == 0);
//
// The edge test depends only on (phase, grid, rank) and never on the site, so
// it is evaluated once on the host and shipped to the device as eight
// per-direction hop signs.  Device code then only needs the *per-site* "does
// this hop wrap the local extent" test, which the existing `move` value already
// answers: a backwards wrap is `move == lat - 1`, a forwards wrap is
// `move == 1 - lat`.  A hop that stays inside the local extent is therefore
// untouched even on an edge rank, which is what keeps rank-internal halo hops
// phase-free.
//
// Channel: the public `params` tensor stays int32[58].  The eight hop signs sit
// immediately after it (slots 58..65) in the *internal* device params buffers,
// which are `_HOP_PARAMS_SIZE_` ints.  This deliberately does NOT use
// set_ptrs[81..84]: that region is the legacy MG coarse base (30..98) here, and
// the public params block has no free slot.  A zero or missing slot decodes as
// "periodic", so any private params buffer that is zero-initialised keeps the
// pre-phase operator.
#include "./define.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace qcu {

// Normalise one raw phase value: 0 means "unset" (periodic), +1 periodic,
// -1 antiperiodic.  Anything else is a caller bug and is rejected loudly
// rather than silently coerced, because a wrong sign is invisible in a
// residual.
inline int normalise_boundary_phase(long long raw, const char *source) {
  if (raw == 0) {
    return 1;
  }
  if (raw == 1 || raw == -1) {
    return static_cast<int>(raw);
  }
  throw std::runtime_error(std::string("boundary phase from ") + source +
                           " must be +1 or -1");
}

// Per-direction global boundary phase {p_x, p_y, p_z, p_t}.
//
// The activation path is the environment variable
// QCU_BOUNDARY_PHASE="p_x,p_y,p_z,p_t", mirroring KUPL_BOUNDARY_PHASE on the
// KUPL side.  Unset or empty leaves every direction periodic, so the default
// operator is bit-identical to the pre-boundary-phase build.
inline void read_boundary_phase_env(int phase[_DIM_]) {
  phase[_X_] = 1;
  phase[_Y_] = 1;
  phase[_Z_] = 1;
  phase[_T_] = 1;
  const char *text = std::getenv("QCU_BOUNDARY_PHASE");
  if (text == nullptr || *text == '\0') {
    return;
  }
  const char *cursor = text;
  for (int dim = 0; dim < _DIM_; ++dim) {
    char *end = nullptr;
    const long long value = std::strtoll(cursor, &end, 10);
    if (end == cursor) {
      throw std::runtime_error("QCU_BOUNDARY_PHASE must be p_x,p_y,p_z,p_t");
    }
    phase[dim] = normalise_boundary_phase(value, "QCU_BOUNDARY_PHASE");
    cursor = end;
    if (dim + 1 < _DIM_) {
      if (*cursor != ',') {
        throw std::runtime_error("QCU_BOUNDARY_PHASE must be p_x,p_y,p_z,p_t");
      }
      ++cursor;
    }
  }
  if (*cursor != '\0') {
    throw std::runtime_error("QCU_BOUNDARY_PHASE must be p_x,p_y,p_z,p_t");
  }
}

// Decode the cartesian coordinate of `rank` on a row-major (x,y,z,t) process
// grid, exactly as LatticeSet::init() fills grid_index_1dim.
inline void decode_grid_coordinate(int rank, const int grid[_DIM_],
                                   int coord[_DIM_]) {
  int remainder = rank;
  const int yzt = grid[_Y_] * grid[_Z_] * grid[_T_];
  coord[_X_] = remainder / yzt;
  remainder -= coord[_X_] * yzt;
  const int zt = grid[_Z_] * grid[_T_];
  coord[_Y_] = remainder / zt;
  remainder -= coord[_Y_] * zt;
  coord[_Z_] = remainder / grid[_T_];
  coord[_T_] = remainder - coord[_Z_] * grid[_T_];
}

// Decode the shared four-bit phase word (bit d set <=> p_d = -1).  The word
// lives in `set_ptrs[_SET_PTRS_BOUNDARY_PHASE_]`, the same slot KUPL reads, so
// one table drives every native backend.  Rejecting unknown bits keeps a stray
// pointer value from being silently read as a phase.
inline void decode_boundary_phase_word(long long word, int phase[_DIM_]) {
  if (word < 0 || (word & ~0xFLL) != 0) {
    throw std::runtime_error(
        "boundary phase word in set_ptrs has bits outside the four directions");
  }
  for (int dim = 0; dim < _DIM_; ++dim) {
    phase[dim] = ((word >> dim) & 1) != 0 ? -1 : 1;
  }
}

// Write the eight hop signs (indexed `2*dim + {_HOP_BACK_, _HOP_FORWARD_}`)
// into params[_HOP_SIGN_BASE_ ..].  `params` must already carry the grid
// (_GRID_X_.._GRID_T_) and rank (_NODE_RANK_) of the launch being described.
//
// Precedence: a non-zero table word wins, then QCU_BOUNDARY_PHASE, then
// periodic.  The environment path stays as a compatibility fallback for
// scripts that only set the variable.
inline void fill_params_hop_signs(int params[_HOP_PARAMS_SIZE_],
                                  const long long *set_ptrs = nullptr) {
  int phase[_DIM_];
  int grid[_DIM_];
  int coord[_DIM_];
  const long long word =
      set_ptrs == nullptr ? 0LL : set_ptrs[_SET_PTRS_BOUNDARY_PHASE_];
  if (word != 0) {
    decode_boundary_phase_word(word, phase);
  } else {
    read_boundary_phase_env(phase);
  }
  for (int dim = 0; dim < _DIM_; ++dim) {
    grid[dim] = params[_GRID_X_ + dim];
    if (grid[dim] <= 0) {
      grid[dim] = 1;
    }
  }
  decode_grid_coordinate(params[_NODE_RANK_], grid, coord);
  for (int dim = 0; dim < _DIM_; ++dim) {
    const int last = grid[dim] - 1;
    const bool back_at_edge = grid[dim] == 1 || coord[dim] == 0;
    const bool forward_at_edge = grid[dim] == 1 || coord[dim] == last;
    const int value = phase[dim] < 0 ? -1 : 1;
    params[_HOP_SIGN_BASE_ + 2 * dim + _HOP_BACK_] =
        back_at_edge ? value : 1;
    params[_HOP_SIGN_BASE_ + 2 * dim + _HOP_FORWARD_] =
        forward_at_edge ? value : 1;
    // Default sign positions: the patch edges (the historical behaviour).
    // The time axis is stored folded (T/2), so its physical extent doubles.
    const int extent = dim == 3 ? 2 * params[_LAT_T_] : params[_LAT_X_ + dim];
    params[_HOP_POS_BASE_ + 2 * dim + _HOP_BACK_] = 0;
    params[_HOP_POS_BASE_ + 2 * dim + _HOP_FORWARD_] = extent - 1;
  }
}

// True when all eight hop signs are +1, i.e. this params block describes the
// fully periodic operator.  The kernels do not need it because a +1 sign
// already reduces a hop to the pre-phase expression.  It remains the
// fail-closed gate for paths that hard-code HopPhase=false (the strict MG
// entry points); the legacy local-window builder instead dispatches to the
// HopPhase=true kernel and only checks this to keep the cheap periodic path.
inline bool hop_signs_trivial(const int params[_HOP_PARAMS_SIZE_]) {
  for (int i = 0; i < _HOP_SIGN_COUNT_; ++i) {
    if (params[_HOP_SIGN_BASE_ + i] < 0) {
      return false;
    }
  }
  return true;
}

} // namespace qcu

#endif
