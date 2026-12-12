#ifndef KUPL_QCU_LATTICE_GEOMETRY_H
#define KUPL_QCU_LATTICE_GEOMETRY_H

#include "kupl/define.h"
#include "kupl/lattice_complex.h"

#include <array>
#include <cstdint>
#include <vector>

#include <mpi.h>

namespace kupl::qcu {

template <typename Real> struct RuntimeParameters {
  std::array<int32_t, kParamsSize> ints{};
  std::array<Real, kArgvSize> reals{};

  int get(int index) const { return static_cast<int>(ints[index]); }
};

struct LatticeGeometry {
  std::array<int, kDim> local{};
  std::array<int, kDim> grid{};
  std::array<int, kDim> coord{};
  // Global boundary phase per direction: +1 periodic (default), -1
  // antiperiodic.  Entries 0..2 are the spatial directions, entry 3 the time
  // direction.  QUDA exposes only the temporal entry as QudaTboundary; the
  // spatial entries are a PyQCU extension and have no QUDA counterpart.
  std::array<int, kDim> boundary_phase{{1, 1, 1, 1}};
  // Patch-local hop-sign positions (PYQCU_MG_BOUNDARY_POS): [back, forward]
  // per direction, -1 disables.  A cyclic overlap patch can hold the twisted
  // global boundary in its interior, where its own wrap is untwisted, so the
  // phase must follow these positions instead of the geometry edge.  Empty
  // for every ordinary lattice (the edge rule applies).
  std::array<std::array<int, kDim>, 2> hop_position{{{-1, -1, -1, -1},
                                                     {-1, -1, -1, -1}}};
  bool hop_position_active = false;
  bool laplacian = false;
  int rank = 0;
  int size = 1;
  int64_t half_sites = 0;
  int64_t parity_vectors = 0;
  std::array<int64_t, kDim> face_sites{};
  std::array<std::array<int64_t, kDim>, kDim> corner_sites{};
  std::array<int, kDim> neighbor_plus{};
  std::array<int, kDim> neighbor_minus{};
  MPI_Comm comm = MPI_COMM_NULL;

  LatticeGeometry() = default;
  LatticeGeometry(const LatticeGeometry &) = delete;
  LatticeGeometry &operator=(const LatticeGeometry &) = delete;

  LatticeGeometry(LatticeGeometry &&other) noexcept { move_from(other); }
  LatticeGeometry &operator=(LatticeGeometry &&other) noexcept {
    if (this != &other) {
      release();
      move_from(other);
    }
    return *this;
  }

  ~LatticeGeometry() { release(); }

  void move_from(LatticeGeometry &other) {
    local = other.local;
    grid = other.grid;
    coord = other.coord;
    boundary_phase = other.boundary_phase;
    hop_position = other.hop_position;
    hop_position_active = other.hop_position_active;
    laplacian = other.laplacian;
    rank = other.rank;
    size = other.size;
    half_sites = other.half_sites;
    parity_vectors = other.parity_vectors;
    face_sites = other.face_sites;
    corner_sites = other.corner_sites;
    neighbor_plus = other.neighbor_plus;
    neighbor_minus = other.neighbor_minus;
    comm = other.comm;
    other.comm = MPI_COMM_NULL;
  }

  void release() {
    if (comm != MPI_COMM_NULL) {
      MPI_Comm_free(&comm);
      comm = MPI_COMM_NULL;
    }
  }

  int64_t site_linear(int x, int y, int z, int t2) const {
    if (laplacian) {
      return (static_cast<int64_t>(x) * local[1] + y) * local[2] + z;
    }
    return ((static_cast<int64_t>(x) * local[1] + y) * local[2] + z) *
               (local[3] / 2) +
           t2;
  }

  int64_t face_index(int dim, int x, int y, int z, int t2) const {
    const int coordinate[kDim] = {x, y, z, t2};
    const int extent[kDim] = {
        local[0], local[1], local[2],
        laplacian ? local[3] : local[3] / 2};
    int64_t value = 0;
    int64_t stride = 1;
    for (int axis = kDim - 1; axis >= 0; --axis) {
      if (axis == dim) {
        continue;
      }
      value += coordinate[axis] * stride;
      stride *= extent[axis];
    }
    return value;
  }

  int64_t corner_index(int dim0, int dim1, int x, int y, int z,
                       int t2) const {
    const int coordinate[kDim] = {x, y, z, t2};
    const int extent[kDim] = {
        local[0], local[1], local[2],
        laplacian ? local[3] : local[3] / 2};
    int64_t value = 0;
    int64_t stride = 1;
    for (int axis = kDim - 1; axis >= 0; --axis) {
      if (axis == dim0 || axis == dim1) {
        continue;
      }
      value += coordinate[axis] * stride;
      stride *= extent[axis];
    }
    return value;
  }

  void decode_half(int64_t index, int &x, int &y, int &z, int &t2) const {
    if (laplacian) {
      t2 = 0;
      z = static_cast<int>(index % local[2]);
      index /= local[2];
      y = static_cast<int>(index % local[1]);
      index /= local[1];
      x = static_cast<int>(index);
      return;
    }
    const int ht = local[3] / 2;
    t2 = static_cast<int>(index % ht);
    index /= ht;
    z = static_cast<int>(index % local[2]);
    index /= local[2];
    y = static_cast<int>(index % local[1]);
    index /= local[1];
    x = static_cast<int>(index);
  }

  int parity_at(int x, int y, int z, int t) const {
    return (x + y + z + t) & 1;
  }

  int time_for_parity(int x, int y, int z, int t2, int parity) const {
    return 2 * t2 + (((x + y + z) & 1) ^ parity);
  }

  int global_coordinate(int dim, int local_coordinate) const {
    return coord[dim] * local[dim] + local_coordinate;
  }

  int last_half_coordinate(int dim) const {
    if (dim == 3) {
      return (laplacian ? local[3] : local[3] / 2) - 1;
    }
    return local[dim] - 1;
  }

  int cartesian_rank(const std::array<int, kDim> &coordinate) const {
    int value = 0;
    for (int dim = 0; dim < kDim; ++dim) {
      value = value * grid[dim] + coordinate[dim];
    }
    return value;
  }

  // True when every direction is periodic, i.e. the dslash reduces exactly to
  // the pre-boundary-phase operator.  make_geometry() normalises every entry to
  // +1/-1 (normalise_phase rejects anything else), so this `!= 1` test is
  // exactly the CUDA `hop_signs_trivial` (`< 0`) test; both see only the two
  // legal values.  Keep the value-domain check at the write path, not here.
  bool boundary_phase_trivial() const {
    for (int dim = 0; dim < kDim; ++dim) {
      if (boundary_phase[dim] != 1) {
        return false;
      }
    }
    return true;
  }

  // True when every spatial direction is periodic.  The block dslash kernels
  // (interior blocks + periodic face blocks) only ever traverse spatial wrap
  // boundaries, so they stay valid as long as this holds.
  bool spatial_phase_trivial() const {
    for (int dim = 0; dim < 3; ++dim) {
      if (boundary_phase[dim] != 1) {
        return false;
      }
    }
    return true;
  }

  // +1 periodic, -1 antiperiodic.  The stored value is already normalised by
  // make_geometry(), so callers may treat a negative entry as exactly -1.
  int phase_sign(int dim) const { return boundary_phase[dim] < 0 ? -1 : 1; }
};

template <typename Real> struct GaugeHaloBuffer {
  const Complex<Real> *source = nullptr;
  std::array<std::vector<Complex<Real>>, 8> faces;
  std::array<std::array<std::vector<Complex<Real>>, 4>, 6> corners;
  std::array<std::vector<Complex<Real>>, 8> recv_faces;
  std::array<std::array<std::vector<Complex<Real>>, 4>, 6> recv_corners;
  bool ready = false;
};

template <typename Real> struct GaugeView {
  const Complex<Real> *data = nullptr;
  int64_t matrix_stride = 1;
};

template <typename Real> struct VectorView {
  const Complex<Real> *base = nullptr;
  int64_t stride = 1;
  // Global-boundary phase carried by this hop: +1 periodic, -1 antiperiodic.
  // A hop that crosses a global boundary in a direction with p = -1 reads the
  // negated neighbour spinor, which is exactly the neighbour link having been
  // multiplied by p (see lattice_wilson_dslash.cpp:source_at_delta).  sign >= 0
  // returns the stored value untouched, so the periodic operator stays
  // bit-identical to the pre-boundary-phase implementation.
  int sign = 1;

  Complex<Real> operator[](int component) const {
    const Complex<Real> value =
        base[static_cast<int64_t>(component) * stride];
    return sign < 0 ? -value : value;
  }
};

// Build the per-rank geometry from the flat int32 params block.
//
// `set_ptrs` is the int64 pointer table (`set_ptrs[100]`); slots
// [81..84] carry the per-direction global boundary phases
// {p_x, p_y, p_z, p_t}, each +1 (periodic) or -1 (antiperiodic).  A null table
// or a zero slot leaves that direction periodic, so the default is the fully
// periodic operator.  The parameter is defaulted so existing call sites keep
// compiling unchanged: `applyInitQcu` does not thread the table into
// `LatticeSet` yet, so today the environment variable
// KUPL_BOUNDARY_PHASE=p_x,p_y,p_z,p_t is the activation path used by tests.
// See docs for the one-line plumbing needed to make set_ptrs authoritative.
LatticeGeometry make_geometry(const int32_t *params,
                              const long long *set_ptrs = nullptr);

// Slot of the first per-direction boundary phase inside set_ptrs.
inline constexpr int kSetPtrsBoundaryPhaseBase = 81;

} // namespace kupl::qcu

#endif
