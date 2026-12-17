#include "kupl/lattice_geometry.h"
#include "kupl/lattice_cpu.h"
#include "kupl/lattice_set.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace kupl::qcu {
// ALGORITHM-NOTE (KUPL layout / geometry, 2026-12-18):
// Canonical C-order layouts with parity-compressed time:
//   gauge    [2,3,3,4,X,Y,Z,T/2]
//   fermion  [2,4,3,X,Y,Z,T/2]  (external flat index = (parity*12+component)*half_sites+site)
//   onsite   [4,3,4,3,X,Y,Z,T/2] (Clover index = (row*12+column)*half_sites+site)
// Parity is the full 4D checkerboard folded onto t2:
//   t_global = 2*t2 + (((x+y+z) & 1) ^ parity)
// i.e. t2 is the innermost contiguous axis and `half_sites = X*Y*Z*(T/2)`.
// The 3D Laplacian plan uses separate geometry `gauge[3,3,3,X,Y,Z]`,
// `field[3,X,Y,Z]` and ignores T/grid_t (never route it through parity code).
// All internal views/indices are built here; changing the parity mapping or
// component-major order requires updating lattice_halo canonical conversions,
// Clover/stencil builders and both CUDA-conversion helpers.

namespace {

// Normalise one raw phase value: 0 means "unset" (periodic), +1 periodic,
// -1 antiperiodic.  Anything else is a caller bug and is rejected loudly rather
// than silently coerced, because a wrong sign is invisible in a residual.
int normalise_phase(long long raw, const char *source) {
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
// Precedence: the shared table word ``set_ptrs[kSetPtrsBoundaryPhase]`` wins,
// then the KUPL_BOUNDARY_PHASE="p_x,p_y,p_z,p_t" environment override, then
// periodic.  The word is a four-bit sign mask (bit d set <=> p_d = -1), which
// is the table channel every native backend now shares; the environment path
// stays as a fallback so existing scripts and the tier-0 runners that only set
// the variable keep working unchanged.
std::array<int, kDim> decode_phase_word(long long word, const char *source) {
  constexpr long long kKnownMask = 0xF;
  if ((word & ~kKnownMask) != 0 || word < 0) {
    throw std::runtime_error(std::string("boundary phase word from ") +
                             source + " has bits outside the four directions");
  }
  std::array<int, kDim> phase{1, 1, 1, 1};
  for (int dim = 0; dim < kDim; ++dim) {
    phase[dim] = ((word >> dim) & 1) != 0 ? -1 : 1;
  }
  return phase;
}

std::array<int, kDim> read_boundary_phase(const long long *set_ptrs) {
  if (set_ptrs != nullptr) {
    const long long word = set_ptrs[kSetPtrsBoundaryPhase];
    if (word != 0) {
      return decode_phase_word(word, "set_ptrs[kSetPtrsBoundaryPhase]");
    }
  }
  const char *text = std::getenv("KUPL_BOUNDARY_PHASE");
  if (text == nullptr || *text == '\0') {
    return std::array<int, kDim>{1, 1, 1, 1};
  }
  std::array<int, kDim> phase{1, 1, 1, 1};
  const char *cursor = text;
  for (int dim = 0; dim < kDim; ++dim) {
    char *end = nullptr;
    const long long value = std::strtoll(cursor, &end, 10);
    if (end == cursor) {
      throw std::runtime_error(
          "KUPL_BOUNDARY_PHASE must be p_x,p_y,p_z,p_t");
    }
    phase[dim] = normalise_phase(value, "KUPL_BOUNDARY_PHASE");
    cursor = end;
    if (dim + 1 < kDim) {
      if (*cursor != ',') {
        throw std::runtime_error(
            "KUPL_BOUNDARY_PHASE must be p_x,p_y,p_z,p_t");
      }
      ++cursor;
    }
  }
  if (*cursor != '\0') {
    throw std::runtime_error("KUPL_BOUNDARY_PHASE must be p_x,p_y,p_z,p_t");
  }
  return phase;
}

} // namespace

LatticeGeometry make_geometry(const int32_t *params,
                              const long long *set_ptrs) {
  const bool profile = init_profile_enabled();
  const auto started = std::chrono::steady_clock::now();
  const auto mark = [&](const char *stage) {
    if (!profile) {
      return;
    }
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr,
                 "PYQCU::KUPL::GEOMETRY_PROFILE: stage=%s elapsed=%.6f\n",
                 stage, elapsed);
  };
  LatticeGeometry geometry;
  geometry.boundary_phase = read_boundary_phase(set_ptrs);
  // Patch-local hop-sign positions for a cyclic overlap patch.  The values are
  // `back, forward` per direction (the CUDA _HOP_POS_BASE_ layout); -1
  // disables a direction.  Ordinary lattices leave the variable unset and keep
  // the geometry-edge rule.
  if (const char *text = std::getenv("PYQCU_MG_BOUNDARY_POS");
      text != nullptr && *text != '\0') {
    int values[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (std::sscanf(text, "%d,%d,%d,%d,%d,%d,%d,%d", &values[0], &values[1],
                    &values[2], &values[3], &values[4], &values[5],
                    &values[6], &values[7]) == 8) {
      for (int dim = 0; dim < kDim; ++dim) {
        geometry.hop_position[0][dim] = values[2 * dim];
        geometry.hop_position[1][dim] = values[2 * dim + 1];
      }
      geometry.hop_position_active = true;
    }
  }

  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized) {
    throw std::runtime_error("MPI must be initialized before applyInitQcu");
  }
  MPI_Comm_size(MPI_COMM_WORLD, &geometry.size);
  MPI_Comm_rank(MPI_COMM_WORLD, &geometry.rank);
  const int world_size = geometry.size;
  const int world_rank = geometry.rank;
  geometry.laplacian = params[kSetPlan] == kSetPlanLaplacian;

  for (int dim = 0; dim < kDim; ++dim) {
    geometry.local[dim] = params[kLatX + dim];
    geometry.grid[dim] = params[kGridX + dim];
    if (geometry.local[dim] <= 0) {
      throw std::runtime_error("lattice dimensions must be positive");
    }
    if (!geometry.laplacian && (geometry.local[dim] & 1) != 0) {
      throw std::runtime_error("all local lattice dimensions must be even");
    }
  }
  if (geometry.laplacian) {
    geometry.local[3] = 1;
    geometry.grid[3] = 1;
  }
  int64_t grid_product = 1;
  const int grid_dims = geometry.laplacian ? 3 : kDim;
  for (int dim = 0; dim < grid_dims; ++dim) {
    const int value = geometry.grid[dim];
    if (value <= 0) {
      grid_product = -1;
      break;
    }
    grid_product *= value;
  }
  const bool serial_local_context =
      grid_product == 1 && params[kNodeSize] == 1 && world_size > 1;
  if (grid_product != world_size && !serial_local_context) {
    throw std::runtime_error(
        "process-grid product does not equal MPI_COMM_WORLD size");
  }
  mark("validated");

  MPI_Comm base_comm = MPI_COMM_WORLD;
  bool free_base_comm = false;
  if (serial_local_context) {
    // A distributed builder may own one global MPI rank while constructing a
    // periodic overlap patch as an independent serial LatticeSet.  Give that
    // local context a private one-rank communicator instead of silently
    // interpreting its 1x1x1x1 process grid as the world communicator.
    if (MPI_Comm_split(MPI_COMM_WORLD, world_rank, 0, &base_comm) !=
        MPI_SUCCESS) {
      throw std::runtime_error("MPI_Comm_split failed for local context");
    }
    free_base_comm = true;
  }
  mark("base-comm");
  const int duplicate_status = MPI_Comm_dup(base_comm, &geometry.comm);
  if (free_base_comm) {
    MPI_Comm_free(&base_comm);
  }
  if (duplicate_status != MPI_SUCCESS) {
    throw std::runtime_error("MPI_Comm_dup failed for lattice geometry");
  }
  MPI_Comm_size(geometry.comm, &geometry.size);
  MPI_Comm_rank(geometry.comm, &geometry.rank);
  if (std::getenv("KUPL_DEBUG_SOLVE") != nullptr) {
    // First collective on the duplicated communicator: a mismatched MPI
    // runtime (e.g. an HPC-X 4.1 prefix feeding conda Open MPI 5.x) fails
    // here with MPI_ERR_OTHER before any solver runs.  Print the probe
    // result and the loaded library version so a cross-node failure is
    // distinguishable from a solver defect.
    char version[MPI_MAX_LIBRARY_VERSION_STRING] = {0};
    int version_length = 0;
    MPI_Get_library_version(version, &version_length);
    int value = geometry.rank + 1;
    int total = -1;
    const int probe_rc =
        MPI_Allreduce(&value, &total, 1, MPI_INT, MPI_SUM, geometry.comm);
    std::fprintf(stderr,
                 "PYQCU::KUPL::COMM_DEBUG:\n rank=%d size=%d probe_rc=%d "
                 "probe_total=%d version=%.*s\n",
                 geometry.rank, geometry.size, probe_rc, total, version_length,
                 version);
    std::fflush(stderr);
  }
  mark("comm-duplicate");

  int64_t stride = 1;
  for (int dim = kDim - 1; dim >= 0; --dim) {
    geometry.coord[dim] = static_cast<int>(
        (geometry.rank / stride) % geometry.grid[dim]);
    geometry.neighbor_minus[dim] =
        geometry.rank +
        (((geometry.coord[dim] + geometry.grid[dim] - 1) %
          geometry.grid[dim]) -
         geometry.coord[dim]) *
            static_cast<int>(stride);
    geometry.neighbor_plus[dim] =
        geometry.rank +
        (((geometry.coord[dim] + 1) % geometry.grid[dim]) -
         geometry.coord[dim]) *
            static_cast<int>(stride);
    stride *= geometry.grid[dim];
  }
  mark("coordinates");

  const int64_t time_extent =
      geometry.laplacian ? 1 : geometry.local[3] / 2;
  geometry.half_sites = static_cast<int64_t>(geometry.local[0]) *
                        geometry.local[1] * geometry.local[2] * time_extent;
  geometry.parity_vectors = geometry.half_sites * kVector;

  for (int dim = 0; dim < kDim; ++dim) {
    const int64_t extent =
        dim == 3 ? (geometry.laplacian ? 1 : geometry.local[3] / 2)
                 : geometry.local[dim];
    geometry.face_sites[dim] = geometry.half_sites / extent;
  }
  for (int dim0 = 0; dim0 < kDim; ++dim0) {
    for (int dim1 = dim0 + 1; dim1 < kDim; ++dim1) {
      const int64_t extent0 =
          dim0 == 3 ? (geometry.laplacian ? 1 : geometry.local[3] / 2)
                    : geometry.local[dim0];
      const int64_t extent1 =
          dim1 == 3 ? (geometry.laplacian ? 1 : geometry.local[3] / 2)
                    : geometry.local[dim1];
      geometry.corner_sites[dim0][dim1] =
          geometry.half_sites / (extent0 * extent1);
    }
  }
  mark("metadata");
  return geometry;
}

template <typename Real>
int64_t LatticeSet<Real>::site_linear(int x, int y, int z, int t2) const {
  return geometry_.site_linear(x, y, z, t2);
}

template <typename Real> int LatticeSet<Real>::surface_extent(int dim) const {
  if (dim != 3) {
    return geometry_.local[dim];
  }
  return geometry_.laplacian ? 1 : geometry_.local[3] / 2;
}

template <typename Real>
void LatticeSet<Real>::decode_face(int64_t face, int fixed_dim,
                                   int fixed_value, int &x, int &y, int &z,
                                   int &t2) const {
  std::array<int, kDim> coordinate{};
  for (int dim = kDim - 1; dim >= 0; --dim) {
    if (dim == fixed_dim) {
      coordinate[dim] = fixed_value;
    } else {
      coordinate[dim] = static_cast<int>(face % surface_extent(dim));
      face /= surface_extent(dim);
    }
  }
  x = coordinate[0];
  y = coordinate[1];
  z = coordinate[2];
  t2 = coordinate[3];
}

template <typename Real>
void LatticeSet<Real>::decode_corner(int64_t corner, int fixed_dim0,
                                     int fixed_value0, int fixed_dim1,
                                     int fixed_value1, int &x, int &y, int &z,
                                     int &t2) const {
  std::array<int, kDim> coordinate{};
  for (int dim = kDim - 1; dim >= 0; --dim) {
    if (dim == fixed_dim0) {
      coordinate[dim] = fixed_value0;
    } else if (dim == fixed_dim1) {
      coordinate[dim] = fixed_value1;
    } else {
      coordinate[dim] = static_cast<int>(corner % surface_extent(dim));
      corner /= surface_extent(dim);
    }
  }
  x = coordinate[0];
  y = coordinate[1];
  z = coordinate[2];
  t2 = coordinate[3];
}

template <typename Real>
VectorView<Real>
LatticeSet<Real>::compact_view(const Complex<Real> *field,
                               int64_t site) const {
  return {field + site, geometry_.half_sites};
}

template <typename Real>
VectorView<Real>
LatticeSet<Real>::halo_view(const std::vector<Complex<Real>> &halo,
                            int64_t face_site) const {
  return {halo.data() + face_site * kVector, 1};
}

template <typename Real>
void LatticeSet<Real>::gather_vector(const VectorView<Real> &view,
                                     Complex<Real> local[kVector]) const {
  for (int component = 0; component < kVector; ++component) {
    local[component] = view[component];
  }
}

template <typename Real>
void LatticeSet<Real>::scatter_vector(const Complex<Real> local[kVector],
                                      Complex<Real> *field,
                                      int64_t site) const {
  for (int component = 0; component < kVector; ++component) {
    field[static_cast<int64_t>(component) * geometry_.half_sites + site] =
        local[component];
  }
}

template <typename Real>
std::size_t LatticeSet<Real>::gauge_index(
    int parity, int row, int column, int direction, int x, int y, int z,
    int t2) const {
  int64_t index = parity;
  index = index * kColor + row;
  index = index * kColor + column;
  index = index * kDim + direction;
  index = index * geometry_.local[0] + x;
  index = index * geometry_.local[1] + y;
  index = index * geometry_.local[2] + z;
  index = index * (geometry_.local[3] / 2) + t2;
  return static_cast<std::size_t>(index);
}

template <typename Real>
GaugeView<Real> LatticeSet<Real>::local_gauge(int parity, int direction,
                                              int x, int y, int z,
                                              int t2) const {
  return {gauge_halo_.source +
              gauge_index(parity, 0, 0, direction, x, y, z, t2),
          static_cast<int64_t>(kDim) * geometry_.half_sites};
}

template class LatticeSet<float>;
template class LatticeSet<double>;

} // namespace kupl::qcu
