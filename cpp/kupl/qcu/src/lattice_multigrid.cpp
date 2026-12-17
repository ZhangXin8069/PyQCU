#include "kupl/lattice_multigrid.h"
#include "kupl/lattice_linalg.h"
#include "kupl/lattice_set.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <omp.h>

namespace kupl::qcu {
// ALGORITHM-NOTE (KUPL coarse-grid / stencil builders, 2026-12-18):
// * Coarse operator layout matches CUDA's wide 33-tensor stencil:
//     sitting [E,E,X,Y,Z,T/2]; hop_nn [2,4,E,E,X,Y,Z,T/2];
//     hop_diag [2,2,6,E,E,X,Y,Z,T/2] (the 24 two-axis shifts).
// * `multigrid_build_stencil_local` and the distributed builders implement
//   P^H S P by probing the fine Schur operator on overlap patches (one coarse
//   block of halo per axis; fewer patches/1-coarse-block halo measured 2.70x
//   faster L24 / 2.06x L32 than the old 2-block halo, bitwise-identical
//   cached assets).  Serial builder skips zero-probe center/neighbour blocks
//   and window-clips the read/write shell; these optimizations assume the
//   phase-aware window/edge convention — see skills/pyqcu-multigrid.
// * Distributed stencil uses the extended gauge frame and applies the global
//   boundary phase sign on the last rank's wrapping link (rebuild g_ext, then
//   `source_at_delta`/`boundary_hop_sign` sees the same phase as the solver).
// * `apply_multigrid_coarse_dslash_wide` processes 33 coefficients per output
//   over 512-site tiles: it resolves the 32 neighbour views once per tile then
//   streams coefficient-by-coefficient (site-major stencil pages stay hot);
//   interior/boundary split and MPI halo are described in lattice_multigrid.h.
// * coarse correction is accepted only if the new true residual decreases /
//   stays finite (else revert and disable later corrections); after an
//   accepted correction all BiCGStab state is reset (R3 invariant).
// * cross-backend: same math and layout as CUDA, different summation order and
//   halo transport; compare with true residuals, not raw iteration counts.

extern bool kupl_stencil_build_active;
extern thread_local int kupl_stencil_debug_center;

int coarse_shift_component(int direction, int dim) {
  static constexpr int shifts[kCoarseDirections][kDim] = {
      {1, 0, 0, 0},   {-1, 0, 0, 0},  {0, 1, 0, 0},   {0, -1, 0, 0},
      {0, 0, 1, 0},   {0, 0, -1, 0},  {0, 0, 0, 1},   {0, 0, 0, -1},
      {1, 1, 0, 0},   {-1, -1, 0, 0}, {1, -1, 0, 0},  {-1, 1, 0, 0},
      {1, 0, 1, 0},   {-1, 0, -1, 0}, {1, 0, -1, 0},  {-1, 0, 1, 0},
      {1, 0, 0, 1},   {-1, 0, 0, -1}, {1, 0, 0, -1},  {-1, 0, 0, 1},
      {0, 1, 1, 0},   {0, -1, -1, 0}, {0, 1, -1, 0},  {0, -1, 1, 0},
      {0, 1, 0, 1},   {0, -1, 0, -1}, {0, 1, 0, -1},  {0, -1, 0, 1},
      {0, 0, 1, 1},   {0, 0, -1, -1}, {0, 0, 1, -1},  {0, 0, -1, 1}};
  return shifts[direction][dim];
}

int coarse_direction_for_shift(const int shift[kDim]) {
  for (int direction = 0; direction < kCoarseDirections; ++direction) {
    bool matches = true;
    for (int dim = 0; dim < kDim; ++dim) {
      if (coarse_shift_component(direction, dim) != shift[dim]) {
        matches = false;
        break;
      }
    }
    if (matches) {
      return direction;
    }
  }
  return -1;
}

template <typename Real>
int64_t LatticeSet<Real>::coarse_volume(
    const std::array<int, kDim> &dims) const {
  int64_t volume = 1;
  for (int dim = 0; dim < kDim; ++dim) {
    volume *= dims[dim];
  }
  return volume;
}

template <typename Real>
int64_t LatticeSet<Real>::coarse_site_index(
    const std::array<int, kDim> &dims, int x, int y, int z, int t) const {
  return ((static_cast<int64_t>(x) * dims[1] + y) * dims[2] + z) *
             dims[3] +
         t;
}

template <typename Real>
void LatticeSet<Real>::decode_coarse_site(
    int64_t site, const std::array<int, kDim> &dims, int &x, int &y, int &z,
    int &t) const {
  t = static_cast<int>(site % dims[3]);
  site /= dims[3];
  z = static_cast<int>(site % dims[2]);
  site /= dims[2];
  y = static_cast<int>(site % dims[1]);
  site /= dims[1];
  x = static_cast<int>(site);
}

template <typename Real>
int64_t LatticeSet<Real>::coarse_face_sites(
    int direction, const std::array<int, kDim> &dims) const {
  int64_t count = 1;
  for (int dim = 0; dim < kDim; ++dim) {
    if (coarse_shift_component(direction, dim) == 0) {
      count *= dims[dim];
    }
  }
  return count;
}

template <typename Real>
bool LatticeSet<Real>::coarse_direction_distributed(int direction) const {
  for (int dim = 0; dim < kDim; ++dim) {
    if (coarse_shift_component(direction, dim) != 0 &&
        geometry_.grid[dim] > 1) {
      return true;
    }
  }
  return false;
}

template <typename Real>
void LatticeSet<Real>::decode_coarse_face(
    int direction, int64_t face, const std::array<int, kDim> &dims,
    std::array<int, kDim> &coordinate) const {
  for (int dim = kDim - 1; dim >= 0; --dim) {
    const int shift = coarse_shift_component(direction, dim);
    if (shift == 0) {
      coordinate[dim] = static_cast<int>(face % dims[dim]);
      face /= dims[dim];
    } else {
      coordinate[dim] = shift > 0 ? dims[dim] - 1 : 0;
    }
  }
}

template <typename Real>
int64_t LatticeSet<Real>::coarse_face_index(
    int direction, const std::array<int, kDim> &coordinate,
    const std::array<int, kDim> &dims) const {
  int64_t index = 0;
  int64_t stride = 1;
  for (int dim = kDim - 1; dim >= 0; --dim) {
    if (coarse_shift_component(direction, dim) == 0) {
      index += static_cast<int64_t>(coordinate[dim]) * stride;
      stride *= dims[dim];
    }
  }
  return index;
}

template <typename Real>
void LatticeSet<Real>::ensure_coarse_halo(
    int E, const std::array<int, kDim> &dims) {
  if (E <= 0) {
    throw std::runtime_error("coarse halo E must be positive");
  }
  for (int dim = 0; dim < kDim; ++dim) {
    if (dims[dim] <= 0) {
      throw std::runtime_error("coarse halo dimensions must be positive");
    }
  }
  if (coarse_halo_E_ == E && coarse_halo_dims_ == dims) {
    return;
  }
  int64_t max_face = 0;
  for (int direction = 0; direction < kCoarseDirections; ++direction) {
    max_face = std::max(max_face, coarse_face_sites(direction, dims));
  }
  const int64_t elements = static_cast<int64_t>(E) * max_face;
  if (elements <= 0 ||
      elements > std::numeric_limits<int>::max() /
                     static_cast<int64_t>(sizeof(Complex<Real>))) {
    throw std::runtime_error("coarse halo message is too large");
  }
  coarse_halo_E_ = E;
  coarse_halo_dims_ = dims;
  for (int direction = 0; direction < kCoarseDirections; ++direction) {
    coarse_halo_offsets_[direction] = 0;
    coarse_halo_send_[direction].resize(static_cast<std::size_t>(elements));
    coarse_halo_recv_[direction].resize(static_cast<std::size_t>(elements));
  }
}

template <typename Real>
void LatticeSet<Real>::pack_coarse_direction(
    const Complex<Real> *input, int E, const std::array<int, kDim> &dims,
    int direction) {
  const int64_t face_sites = coarse_face_sites(direction, dims);
  const int64_t volume = coarse_volume(dims);
  auto &buffer = coarse_halo_send_[direction];
  const int offset = coarse_halo_offsets_[direction];
  auto pack_face = [&](int64_t face) {
    std::array<int, kDim> coordinate{};
    decode_coarse_face(direction, face, dims, coordinate);
    const int64_t site = coarse_site_index(
        dims, coordinate[0], coordinate[1], coordinate[2], coordinate[3]);
    for (int e = 0; e < E; ++e) {
      buffer[static_cast<std::size_t>(offset + face * E + e)] =
          input[static_cast<int64_t>(e) * volume + site];
    }
    // Sender-side probe of the same face dump (2026-12-14): the pack
    // value of a face must equal what the peer's neighbor_view reads from
    // its recv face.  Same env gate as KUPL_COARSE_HALO_DUMP.
    // The dump switch is constant for the process; resolve it once instead
    // of scanning the environment per packed face.
    static const bool halo_dump =
        std::getenv("KUPL_COARSE_HALO_DUMP") != nullptr;
    if (halo_dump && face < 2 &&
        (direction == 6 || direction == 7 || direction == 16)) {
      std::fprintf(stderr,
                   "HALO_PACK rank=%d dir=%d face=%lld site=(%d,%d,%d,%d) "
                   "v0=(%.9g,%.9g)\n",
                   geometry_.rank, direction,
                   static_cast<long long>(face), coordinate[0],
                   coordinate[1], coordinate[2], coordinate[3],
                   static_cast<double>(buffer[static_cast<std::size_t>(
                                           offset + face * E)].real()),
                   static_cast<double>(buffer[static_cast<std::size_t>(
                                           offset + face * E)].imag()));
    }
  };
  // The coarse faces of production two-level hierarchies are tiny (L24
  // local coarse 3x3x3x8: 24-72 sites per face).  Forking an OpenMP team
  // for each of the ~30 face directions dominated the BiCGStab coarse
  // matvec; keep the parallel path only for genuinely large faces.
  if (face_sites >= 4096) {
    const int64_t chunk = omp_chunk<Real>(face_sites);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t face = 0; face < face_sites; ++face) {
      pack_face(face);
    }
  } else {
    for (int64_t face = 0; face < face_sites; ++face) {
      pack_face(face);
    }
  }
}

template <typename Real>
int LatticeSet<Real>::coarse_peer(int direction) const {
  std::array<int, kDim> coordinate = geometry_.coord;
  for (int dim = 0; dim < kDim; ++dim) {
    const int shift = coarse_shift_component(direction, dim);
    if (shift != 0 && geometry_.grid[dim] > 1) {
      coordinate[dim] =
          (coordinate[dim] + shift + geometry_.grid[dim]) %
          geometry_.grid[dim];
    }
  }
  return geometry_.cartesian_rank(coordinate);
}

template <typename Real>
void LatticeSet<Real>::exchange_coarse_halo(
    const Complex<Real> *input, int E, const std::array<int, kDim> &dims) {
  ensure_coarse_halo(E, dims);
  std::array<MPI_Request, 2 * kCoarseDirections> requests{};
  int request_count = 0;
  for (int direction = 0; direction < kCoarseDirections; ++direction) {
    if (!coarse_direction_distributed(direction)) {
      continue;
    }
    pack_coarse_direction(input, E, dims, direction);
    const int peer = coarse_peer(direction);
    auto &receive = coarse_halo_recv_[direction];
    if (peer == geometry_.rank) {
      continue;
    }
    MPI_Request request = MPI_REQUEST_NULL;
    MPI_Irecv(receive.data(),
              static_cast<int>(receive.size() * sizeof(Complex<Real>)),
              MPI_BYTE, peer, 7100 + (direction ^ 1), geometry_.comm,
              &request);
    requests[static_cast<std::size_t>(request_count++)] = request;
  }
  for (int direction = 0; direction < kCoarseDirections; ++direction) {
    if (!coarse_direction_distributed(direction)) {
      continue;
    }
    const int peer = coarse_peer(direction);
    auto &send = coarse_halo_send_[direction];
    if (peer == geometry_.rank) {
      coarse_halo_recv_[direction] = send;
      continue;
    }
    MPI_Request request = MPI_REQUEST_NULL;
    MPI_Isend(send.data(),
              static_cast<int>(send.size() * sizeof(Complex<Real>)),
              MPI_BYTE, peer, 7100 + direction, geometry_.comm, &request);
    requests[static_cast<std::size_t>(request_count++)] = request;
  }
  if (request_count > 0) {
    MPI_Waitall(request_count, requests.data(), MPI_STATUSES_IGNORE);
  }
  // Coarse-halo face dump (2026-12-14): the 4-rank mg2 Galerkin residual
  // survives every window fix and is independent of the rank split, so the
  // remaining suspect is the face data itself.  KUPL_COARSE_HALO_DUMP=<path>
  // writes, once per process, every distributed direction's packed send
  // face and received face (E x face_sites complexes each).  Comparing
  // rank A's send[direction] with rank B's recv[direction ^ 1] shows
  // whether the exchange is correct or face-ordered differently.
  if (const char *dump_path = std::getenv("KUPL_COARSE_HALO_DUMP")) {
    static bool dumped = false;
    if (!dumped) {
      dumped = true;
      char file[1024];
      std::snprintf(file, sizeof(file), "%s.rank%d", dump_path,
                    geometry_.rank);
      std::ofstream out(file);
      if (out) {
        out.precision(17);
        for (int direction = 0; direction < kCoarseDirections; ++direction) {
          if (!coarse_direction_distributed(direction)) {
            continue;
          }
          const int64_t face_sites = coarse_face_sites(direction, dims);
          const std::size_t count =
              static_cast<std::size_t>(E) * face_sites;
          out << "dir " << direction << " sites " << face_sites << " E " << E
              << "\n";
          const auto &send = coarse_halo_send_[direction];
          for (std::size_t i = 0; i < count; ++i) {
            out << "s " << i << " " << send[i].real() << " "
                << send[i].imag() << "\n";
          }
          const auto &receive = coarse_halo_recv_[direction];
          for (std::size_t i = 0; i < count; ++i) {
            out << "r " << i << " " << receive[i].real() << " "
                << receive[i].imag() << "\n";
          }
        }
      }
    }
  }
}

template <typename Real>
Complex<Real> LatticeSet<Real>::coarse_neighbor(
    const Complex<Real> *input, int E, const std::array<int, kDim> &dims,
    const std::array<int, kDim> &coordinate, const int shift[kDim],
    int e) const {
  std::array<int, kDim> target = coordinate;
  int crossing[kDim] = {0, 0, 0, 0};
  for (int dim = 0; dim < kDim; ++dim) {
    target[dim] += shift[dim];
    if (target[dim] < 0) {
      if (geometry_.grid[dim] > 1) {
        crossing[dim] = shift[dim];
      }
      target[dim] = dims[dim] - 1;
    } else if (target[dim] >= dims[dim]) {
      if (geometry_.grid[dim] > 1) {
        crossing[dim] = shift[dim];
      }
      target[dim] = 0;
    }
  }
  const int direction = coarse_direction_for_shift(crossing);
  if (direction >= 0) {
    const int64_t face = coarse_face_index(direction, target, dims);
    return coarse_halo_recv_[direction][static_cast<std::size_t>(
        coarse_halo_offsets_[direction] + face * E + e)];
  }
  const int64_t volume = coarse_volume(dims);
  const int64_t site = coarse_site_index(
      dims, target[0], target[1], target[2], target[3]);
  return input[static_cast<int64_t>(e) * volume + site];
}

template <typename Real>
std::size_t LatticeSet<Real>::multigrid_null_index(
    int E_idx, int e_idx, int x, int y, int z, int t, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc) const {
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  const int xc = x / bx;
  const int yc = y / by;
  const int zc = z / bz;
  const int tc = t / bt;
  const int dx = x - xc * bx;
  const int dy = y - yc * by;
  const int dz = z - zc * bz;
  const int dt = t - tc * bt;
  std::size_t index = static_cast<std::size_t>(E_idx);
  index = index * static_cast<std::size_t>(e) +
          static_cast<std::size_t>(e_idx);
  index = index * static_cast<std::size_t>(Xc) +
          static_cast<std::size_t>(xc);
  index = index * static_cast<std::size_t>(bx) +
          static_cast<std::size_t>(dx);
  index = index * static_cast<std::size_t>(Yc) +
          static_cast<std::size_t>(yc);
  index = index * static_cast<std::size_t>(by) +
          static_cast<std::size_t>(dy);
  index = index * static_cast<std::size_t>(Zc) +
          static_cast<std::size_t>(zc);
  index = index * static_cast<std::size_t>(bz) +
          static_cast<std::size_t>(dz);
  index = index * static_cast<std::size_t>(Tc) +
          static_cast<std::size_t>(tc);
  index = index * static_cast<std::size_t>(bt) +
          static_cast<std::size_t>(dt);
  return index;
}

template <typename Real>
void LatticeSet<Real>::validate_multigrid_transfer(
    int E, int e, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc,
    int Tc) const {
  if (E <= 0 || e <= 0 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
      Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0) {
    throw std::runtime_error(
        "multigrid transfer dimensions must be positive");
  }
  if (Xf % Xc != 0 || Yf % Yc != 0 || Zf % Zc != 0 || Tf % Tc != 0) {
    throw std::runtime_error(
        "fine multigrid dimensions must be divisible by coarse dimensions");
  }
}

template <typename Real>
void LatticeSet<Real>::apply_multigrid_restrict(
    Complex<Real> *coarse_out, const Complex<Real> *fine_in,
    const Complex<Real> *null_vectors, int E, int e, int Xf, int Yf, int Zf,
    int Tf, int Xc, int Yc, int Zc, int Tc) {
  if (coarse_out == nullptr || fine_in == nullptr ||
      null_vectors == nullptr) {
    throw std::runtime_error("multigrid restrict received a null pointer");
  }
  validate_multigrid_transfer(E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  const int64_t fine_volume =
      static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t coarse_volume =
      static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  // Parallelise over the E coarse outputs and walk each (E, e) null slice in
  // its native blocked layout (see prolong): sequential null reads, while the
  // per-e fine slice is small enough to stay in the shared cache while all
  // threads stream it.  Previously the inner e loop jumped fine_volume apart
  // in the null array per fine site and was latency bound (~1.3 s at L24).
#pragma omp parallel for schedule(static)
  for (int E_idx = 0; E_idx < E; ++E_idx) {
    Complex<Real> *out_E =
        coarse_out + static_cast<int64_t>(E_idx) * coarse_volume;
    std::fill(out_E, out_E + coarse_volume, Complex<Real>(0));
    for (int e_idx = 0; e_idx < e; ++e_idx) {
      const Complex<Real> *null_slice =
          null_vectors + static_cast<int64_t>(E_idx) * e * fine_volume +
          static_cast<int64_t>(e_idx) * fine_volume;
      const Complex<Real> *fine_slice =
          fine_in + static_cast<int64_t>(e_idx) * fine_volume;
      int64_t cursor = 0;
      for (int xc = 0; xc < Xc; ++xc) {
        for (int dx = 0; dx < bx; ++dx) {
          const int x = xc * bx + dx;
          for (int yc = 0; yc < Yc; ++yc) {
            for (int dy = 0; dy < by; ++dy) {
              const int y = yc * by + dy;
              for (int zc = 0; zc < Zc; ++zc) {
                for (int dz = 0; dz < bz; ++dz) {
                  const int z = zc * bz + dz;
                  for (int tc = 0; tc < Tc; ++tc) {
                    for (int dt = 0; dt < bt; ++dt) {
                      const int t = tc * bt + dt;
                      const int64_t fine_site =
                          ((static_cast<int64_t>(x) * Yf + y) * Zf + z) * Tf +
                          t;
                      const int64_t coarse_site =
                          ((static_cast<int64_t>(xc) * Yc + yc) * Zc + zc) *
                              Tc +
                          tc;
                      const Complex<Real> &projector = null_slice[cursor++];
                      const Complex<Real> &vector = fine_slice[fine_site];
                      out_E[coarse_site] += Complex<Real>(
                          projector.real() * vector.real() +
                              projector.imag() * vector.imag(),
                          projector.real() * vector.imag() -
                              projector.imag() * vector.real());
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

template <typename Real>
void LatticeSet<Real>::apply_multigrid_prolong(
    Complex<Real> *fine_out, const Complex<Real> *coarse_in,
    const Complex<Real> *null_vectors, int E, int e, int Xf, int Yf, int Zf,
    int Tf, int Xc, int Yc, int Zc, int Tc) {
  if (fine_out == nullptr || coarse_in == nullptr ||
      null_vectors == nullptr) {
    throw std::runtime_error("multigrid prolong received a null pointer");
  }
  validate_multigrid_transfer(E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  const int64_t fine_volume =
      static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t coarse_volume =
      static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t output_count = static_cast<int64_t>(e) * fine_volume;
  // Null vectors are laid out (E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt), while
  // the fine field is (e, Xf, Yf, Zf, Tf).  The naive per-fine-site E loop
  // strided across the full E*e*fine_volume array once per E (10+ MB jumps)
  // and was memory-latency bound (~4.5 s at L24).  Walk each (E, e) null
  // slice in its native blocked order instead: the slice is read sequentially
  // while the per-e output slab (fine_volume complexes) stays cache-hot.
  // The E accumulation order is still ascending, so the arithmetic is
  // bit-identical to the previous implementation.
  std::fill(fine_out, fine_out + output_count, Complex<Real>(0));
#pragma omp parallel for schedule(static)
  for (int e_idx = 0; e_idx < e; ++e_idx) {
    Complex<Real> *out_col =
        fine_out + static_cast<int64_t>(e_idx) * fine_volume;
    for (int E_idx = 0; E_idx < E; ++E_idx) {
      const Complex<Real> *null_slice =
          null_vectors + static_cast<int64_t>(E_idx) * e * fine_volume +
          static_cast<int64_t>(e_idx) * fine_volume;
      const Complex<Real> *coarse_slice =
          coarse_in + static_cast<int64_t>(E_idx) * coarse_volume;
      int64_t cursor = 0;
      for (int xc = 0; xc < Xc; ++xc) {
        for (int dx = 0; dx < bx; ++dx) {
          const int x = xc * bx + dx;
          for (int yc = 0; yc < Yc; ++yc) {
            for (int dy = 0; dy < by; ++dy) {
              const int y = yc * by + dy;
              for (int zc = 0; zc < Zc; ++zc) {
                for (int dz = 0; dz < bz; ++dz) {
                  const int z = zc * bz + dz;
                  for (int tc = 0; tc < Tc; ++tc) {
                    for (int dt = 0; dt < bt; ++dt) {
                      const int t = tc * bt + dt;
                      const int64_t fine_site =
                          ((static_cast<int64_t>(x) * Yf + y) * Zf + z) * Tf +
                          t;
                      const int64_t coarse_site =
                          ((static_cast<int64_t>(xc) * Yc + yc) * Zc + zc) *
                              Tc +
                          tc;
                      out_col[fine_site] += multiply_complex(
                          null_slice[cursor++], coarse_slice[coarse_site]);
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

template <typename Real>
void LatticeSet<Real>::validate_coarse_operator(
    const void *out, const void *in, int E, int X, int Y, int Z, int T) const {
  if (out == nullptr || in == nullptr) {
    throw std::runtime_error("coarse dslash received a null pointer");
  }
  if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || T <= 0) {
    throw std::runtime_error(
        "coarse dslash dimensions must be positive");
  }
}

template <typename Real>
void LatticeSet<Real>::apply_multigrid_coarse_dslash(
    Complex<Real> *out, const Complex<Real> *in,
    const Complex<Real> *hopping, const Complex<Real> *sitting, int E, int X,
    int Y, int Z, int T) {
  validate_coarse_operator(out, in, E, X, Y, Z, T);
  if (hopping == nullptr || sitting == nullptr) {
    throw std::runtime_error("coarse dslash received a null stencil");
  }
  const std::array<int, kDim> dims = {X, Y, Z, T};
  exchange_coarse_halo(in, E, dims);
  const int64_t volume = coarse_volume(dims);
  const int64_t output_count = static_cast<int64_t>(E) * volume;
  const int64_t chunk = omp_chunk<Real>(output_count);
#pragma omp parallel for schedule(static, chunk)
  for (int64_t output = 0; output < output_count; ++output) {
    const int E_out = static_cast<int>(output / volume);
    const int64_t site = output % volume;
    std::array<int, kDim> coordinate{};
    decode_coarse_site(site, dims, coordinate[0], coordinate[1],
                       coordinate[2], coordinate[3]);
    Complex<Real> sum(0);
    for (int e = 0; e < E; ++e) {
      const int64_t on_site =
          (static_cast<int64_t>(E_out) * E + e) * volume + site;
      sum += multiply_complex(
          sitting[on_site], in[static_cast<int64_t>(e) * volume + site]);
    }
    for (int dim = 0; dim < kDim; ++dim) {
      for (int sign_index = 0; sign_index < 2; ++sign_index) {
        const int sign = sign_index == 0 ? 1 : -1;
        int shift[kDim] = {0, 0, 0, 0};
        shift[dim] = sign;
        for (int e = 0; e < E; ++e) {
          const int64_t hop =
              (static_cast<int64_t>(sign_index * kDim + dim) * E * E +
               E_out * E + e) *
                  volume +
              site;
          sum += multiply_complex(
              hopping[hop],
              coarse_neighbor(in, E, dims, coordinate, shift, e));
        }
      }
    }
    out[output] = sum;
  }
}

template <typename Real>
void LatticeSet<Real>::apply_multigrid_coarse_dslash_wide(
    Complex<Real> *out, const Complex<Real> *in,
    const Complex<Real> *sitting, const Complex<Real> *hop_nn,
    const Complex<Real> *hop_diag, int E, int X, int Y, int Z, int T) {
  validate_coarse_operator(out, in, E, X, Y, Z, T);
  if (sitting == nullptr || hop_nn == nullptr || hop_diag == nullptr) {
    throw std::runtime_error("wide coarse dslash received a null stencil");
  }
  const std::array<int, kDim> dims = {X, Y, Z, T};
  exchange_coarse_halo(in, E, dims);
  const int64_t volume = coarse_volume(dims);
  struct NeighborView {
    const Complex<Real> *data = nullptr;
    int64_t base = 0;
    int64_t stride = 0;
  };
  const auto halo_direction = [](const int crossing[kDim]) {
    int dimensions[2] = {-1, -1};
    int signs[2] = {0, 0};
    int count = 0;
    for (int dim = 0; dim < kDim; ++dim) {
      if (crossing[dim] != 0) {
        if (count == 2) {
          return -1;
        }
        dimensions[count] = dim;
        signs[count] = crossing[dim];
        ++count;
      }
    }
    if (count == 0) {
      return -1;
    }
    if (count == 1) {
      return 2 * dimensions[0] + (signs[0] < 0 ? 1 : 0);
    }
    static constexpr int pair_index[kDim][kDim] = {
        {-1, 0, 1, 2}, {-1, -1, 3, 4},
        {-1, -1, -1, 5}, {-1, -1, -1, -1}};
    const int pair = pair_index[dimensions[0]][dimensions[1]];
    int combination = 0;
    if (signs[0] < 0 && signs[1] < 0) {
      combination = 1;
    } else if (signs[0] > 0 && signs[1] < 0) {
      combination = 2;
    } else if (signs[0] < 0 && signs[1] > 0) {
      combination = 3;
    }
    return 8 + pair * 4 + combination;
  };
  const auto neighbor_view = [&](const std::array<int, kDim> &coordinate,
                                 const int shift[kDim]) {
    std::array<int, kDim> target = coordinate;
    int crossing[kDim] = {0, 0, 0, 0};
    for (int dim = 0; dim < kDim; ++dim) {
      target[dim] += shift[dim];
      if (target[dim] < 0) {
        if (geometry_.grid[dim] > 1) {
          crossing[dim] = shift[dim];
        }
        target[dim] = dims[dim] - 1;
      } else if (target[dim] >= dims[dim]) {
        if (geometry_.grid[dim] > 1) {
          crossing[dim] = shift[dim];
        }
        target[dim] = 0;
      }
    }
    const int direction = halo_direction(crossing);
    if (direction >= 0) {
      const int64_t face = coarse_face_index(direction, target, dims);
      // Per-site neighbour resolution: cache the dump switch.
      static const bool halo_dump =
          std::getenv("KUPL_COARSE_HALO_DUMP") != nullptr;
      if (halo_dump && face < 2 &&
          (direction == 6 || direction == 7 || direction == 16)) {
        const auto &halo = coarse_halo_recv_[direction];
        const std::size_t index =
            static_cast<std::size_t>(coarse_halo_offsets_[direction] +
                                     face * E);
        std::fprintf(stderr,
                     "HALO_READ rank=%d dir=%d face=%lld target=(%d,%d,%d,%d) "
                     "v0=(%.9g,%.9g)\n",
                     geometry_.rank, direction,
                     static_cast<long long>(face), target[0], target[1],
                     target[2], target[3],
                     static_cast<double>(halo[index].real()),
                     static_cast<double>(halo[index].imag()));
      }
      return NeighborView{
          coarse_halo_recv_[direction].data(),
          coarse_halo_offsets_[direction] + face * E, 1};
    }
    return NeighborView{
        in,
        coarse_site_index(dims, target[0], target[1], target[2], target[3]),
        volume};
  };

  std::array<std::array<int, kDim>, 8> nearest_shift{};
  for (int dim = 0; dim < kDim; ++dim) {
    for (int sign_index = 0; sign_index < 2; ++sign_index) {
      nearest_shift[sign_index * kDim + dim][dim] =
          sign_index == 0 ? 1 : -1;
    }
  }
  std::array<std::array<int, kDim>, 24> diagonal_shift{};
  static constexpr int pair_first[6] = {0, 0, 0, 1, 1, 2};
  static constexpr int pair_second[6] = {1, 2, 3, 2, 3, 3};
  for (int pair = 0; pair < 6; ++pair) {
    for (int first_sign_index = 0; first_sign_index < 2;
         ++first_sign_index) {
      for (int second_sign_index = 0; second_sign_index < 2;
           ++second_sign_index) {
        std::array<int, kDim> shift{};
        shift[pair_first[pair]] =
            first_sign_index == 0 ? 1 : -1;
        shift[pair_second[pair]] =
            second_sign_index == 0 ? 1 : -1;
        const int combination = first_sign_index * 2 + second_sign_index;
        diagonal_shift[combination * 6 + pair] = shift;
      }
    }
  }

  // Resolve every (site, direction) neighbour once into a compact table, then
  // parallelise over E_out so each thread streams whole aligned coefficient
  // slices (volume complexes) instead of 432-byte misaligned tile segments.
  // Per-site accumulation order is unchanged (sitting e, nearest dir/e,
  // diagonal dir/e all ascending), so the result is bit-identical.
  const int64_t table_size = volume * 32;
  std::vector<const Complex<Real> *> neighbor_table(
      static_cast<std::size_t>(table_size), nullptr);
  std::vector<int64_t> neighbor_steps(static_cast<std::size_t>(table_size), 1);
#pragma omp parallel for schedule(static)
  for (int64_t site = 0; site < volume; ++site) {
    std::array<int, kDim> coordinate{};
    decode_coarse_site(site, dims, coordinate[0], coordinate[1],
                       coordinate[2], coordinate[3]);
    const int64_t base = site * 32;
    for (int direction = 0; direction < 8; ++direction) {
      const NeighborView view =
          neighbor_view(coordinate, nearest_shift[direction].data());
      neighbor_table[static_cast<std::size_t>(base + direction)] =
          view.data + view.base;
      neighbor_steps[static_cast<std::size_t>(base + direction)] = view.stride;
    }
    for (int direction = 0; direction < 24; ++direction) {
      const NeighborView view =
          neighbor_view(coordinate, diagonal_shift[direction].data());
      neighbor_table[static_cast<std::size_t>(base + 8 + direction)] =
          view.data + view.base;
      neighbor_steps[static_cast<std::size_t>(base + 8 + direction)] =
          view.stride;
    }
  }
#pragma omp parallel for schedule(static)
  for (int E_out = 0; E_out < E; ++E_out) {
    std::vector<Complex<Real>> sum(static_cast<std::size_t>(volume),
                                   Complex<Real>(0));
    for (int e = 0; e < E; ++e) {
      const Complex<Real> *coeff =
          sitting + (static_cast<int64_t>(E_out) * E + e) * volume;
      const Complex<Real> *value = in + static_cast<int64_t>(e) * volume;
      for (int64_t site = 0; site < volume; ++site) {
        sum[static_cast<std::size_t>(site)] +=
            multiply_complex(coeff[site], value[site]);
      }
    }
    for (int direction = 0; direction < 8; ++direction) {
      for (int e = 0; e < E; ++e) {
        const Complex<Real> *coeff =
            hop_nn + (static_cast<int64_t>(direction) * E * E +
                      static_cast<int64_t>(E_out) * E + e) *
                         volume;
        for (int64_t site = 0; site < volume; ++site) {
          const std::size_t table =
              static_cast<std::size_t>(site * 32 + direction);
          sum[static_cast<std::size_t>(site)] += multiply_complex(
              coeff[site],
              neighbor_table[table][e * neighbor_steps[table]]);
        }
      }
    }
    for (int direction = 0; direction < 24; ++direction) {
      for (int e = 0; e < E; ++e) {
        const Complex<Real> *coeff =
            hop_diag + (static_cast<int64_t>(direction) * E * E +
                        static_cast<int64_t>(E_out) * E + e) *
                           volume;
        for (int64_t site = 0; site < volume; ++site) {
          const std::size_t table =
              static_cast<std::size_t>(site * 32 + 8 + direction);
          sum[static_cast<std::size_t>(site)] += multiply_complex(
              coeff[site],
              neighbor_table[table][e * neighbor_steps[table]]);
        }
      }
    }
    Complex<Real> *destination =
        out + static_cast<int64_t>(E_out) * volume;
    for (int64_t site = 0; site < volume; ++site) {
      destination[site] = sum[static_cast<std::size_t>(site)];
    }
  }
}

namespace {

// ---------------------------------------------------------------------------
// Distributed Legacy-MG local-stencil support.
//
// The single-rank builder probes every local coarse block m with the block's
// own null-vector columns and stores the resulting coefficients in the rows it
// owns.  A rank of a 4D process grid owns only a sub-box of coarse blocks, so
// the same probe also produces coefficients for rows that belong to a
// neighbour (`n = m + s` with `s` a unit coarse step).  Those rows are pushed
// to their owners once per build, and the probe needs fine-level data beyond
// the local sub-domain only where the probe fields can be non-zero:
//
//   source (the neighbour's blocked null vectors)  block m              -> 1 hop
//   even = clover_inv * D(source)                  block m +- 1 hop     -> 2 hops
//   schur = clover_odd * source - kappa^2 D(even)  block m +- 2 hops    -> 2 hops
//
// so a two-site ghost layer is enough for the null vectors and the gauge links
// (the backward link of a depth-2 ghost site is at depth 3) and a one-site
// layer for the Clover inverse.  That is a superset of every site a dot product
// with a neighbouring block can touch, so a distributed build reproduces the
// single-rank stencil value for value (the only differences are the ones the
// ghost copy itself cannot avoid, i.e. none).  Face, edge and corner ghost
// regions are all exchanged, and the MPI tags are a pure function of the rank
// offset, hence identical on every rank.
// ---------------------------------------------------------------------------
constexpr int kStencilNullGhost = 2;
constexpr int kStencilGaugeGhost = 3;
constexpr int kStencilCloverGhost = 2;
constexpr int kStencilPushGhost = 1;

int stencil_mod(int value, int extent) {
  const int wrapped = value % extent;
  return wrapped < 0 ? wrapped + extent : wrapped;
}

int stencil_floor_half(int value) {
  return value >= 0 ? value / 2 : -((1 - value) / 2);
}

// Extended fine frame: `ghost[dim] == 0` keeps the periodic wrap of the
// single-rank path (that dimension is not distributed), otherwise the
// coordinate is a ghost slot offset by `ghost[dim]`.
struct StencilFrame {
  std::array<int, kDim> local{};
  std::array<int, kDim> ghost{};
  std::array<int, kDim> extent{};
  std::array<int64_t, kDim> stride{};
  int64_t sites = 0;

  void reset(const std::array<int, kDim> &local_dims,
             const std::array<int, kDim> &ghost_depth) {
    local = local_dims;
    ghost = ghost_depth;
    sites = 1;
    for (int dim = 0; dim < kDim; ++dim) {
      extent[dim] = local[dim] + 2 * ghost[dim];
      if (local[dim] <= 0 || ghost[dim] < 0 || ghost[dim] > local[dim]) {
        throw std::runtime_error(
            "invalid distributed stencil ghost geometry");
      }
      sites *= extent[dim];
    }
    stride[kDim - 1] = 1;
    for (int dim = kDim - 2; dim >= 0; --dim) {
      stride[dim] = stride[dim + 1] * extent[dim + 1];
    }
  }

  int64_t index(int x, int y, int z, int t2) const {
    const int coordinate[kDim] = {x, y, z, t2};
    int64_t value = 0;
    for (int dim = 0; dim < kDim; ++dim) {
      int slot = coordinate[dim];
      if (ghost[dim] > 0) {
        slot += ghost[dim];
      } else {
        slot = stencil_mod(slot, local[dim]);
      }
      value += static_cast<int64_t>(slot) * stride[dim];
    }
    return value;
  }
};

// Mirrors lattice_wilson_dslash.cpp's transform_gamma operation for operation.
template <typename Real, int Direction, int GammaSign>
inline void stencil_transform_gamma(const Complex<Real> &v0,
                                    const Complex<Real> &v1,
                                    const Complex<Real> &v2,
                                    const Complex<Real> &v3,
                                    Complex<Real> &h0, Complex<Real> &h1,
                                    Complex<Real> &h2, Complex<Real> &h3) {
  using C = Complex<Real>;
  if constexpr (Direction == 0) {
    h0 = C(v0.real() + GammaSign * v3.imag(), v0.imag() - GammaSign * v3.real());
    h1 = C(v1.real() + GammaSign * v2.imag(), v1.imag() - GammaSign * v2.real());
    h2 = C(v2.real() - GammaSign * v1.imag(), v2.imag() + GammaSign * v1.real());
    h3 = C(v3.real() - GammaSign * v0.imag(), v3.imag() + GammaSign * v0.real());
  } else if constexpr (Direction == 1) {
    h0 = C(v0.real() + GammaSign * v3.real(), v0.imag() + GammaSign * v3.imag());
    h1 = C(v1.real() - GammaSign * v2.real(), v1.imag() - GammaSign * v2.imag());
    h2 = C(v2.real() - GammaSign * v1.real(), v2.imag() - GammaSign * v1.imag());
    h3 = C(v3.real() + GammaSign * v0.real(), v3.imag() + GammaSign * v0.imag());
  } else if constexpr (Direction == 2) {
    h0 = C(v0.real() + GammaSign * v2.imag(), v0.imag() - GammaSign * v2.real());
    h1 = C(v1.real() - GammaSign * v3.imag(), v1.imag() + GammaSign * v3.real());
    h2 = C(v2.real() - GammaSign * v0.imag(), v2.imag() + GammaSign * v0.real());
    h3 = C(v3.real() + GammaSign * v1.imag(), v3.imag() - GammaSign * v1.real());
  } else {
    h0 = C(v0.real() - GammaSign * v2.real(), v0.imag() - GammaSign * v2.imag());
    h1 = C(v1.real() - GammaSign * v3.real(), v1.imag() - GammaSign * v3.imag());
    h2 = C(v2.real() - GammaSign * v0.real(), v2.imag() - GammaSign * v0.imag());
    h3 = C(v3.real() - GammaSign * v1.real(), v3.imag() - GammaSign * v1.imag());
  }
}

// Mirrors lattice_wilson_dslash.cpp's accumulate_hopping: the accumulation
// order (spin, row, colour) and the real/imaginary splitting are identical, so
// a distributed build reproduces the single-rank arithmetic bit for bit.
template <typename Real, int Direction, bool Dagger, int GammaSign>
void stencil_accumulate_hop(const VectorView<Real> &source,
                            const GaugeView<Real> &gauge,
                            Complex<Real> result[kVector]) {
  using C = Complex<Real>;
  C transported[kVector];
#define KUPL_STENCIL_ACC(S, R, CO)                                          \
  {                                                                         \
    const C &e = gauge.data[static_cast<int64_t>(                           \
        Dagger ? (CO) * kColor + (R) : (R) * kColor + (CO)) *               \
        gauge.matrix_stride];                                               \
    const C &v = source[(S) * kColor + (CO)];                               \
    const Real ei = Dagger ? -e.imag() : e.imag();                          \
    r##S##R += e.real() * v.real() - ei * v.imag();                         \
    i##S##R += e.real() * v.imag() + ei * v.real();                         \
  }
  Real r00 = 0, r01 = 0, r02 = 0, r10 = 0, r11 = 0, r12 = 0;
  Real r20 = 0, r21 = 0, r22 = 0, r30 = 0, r31 = 0, r32 = 0;
  Real i00 = 0, i01 = 0, i02 = 0, i10 = 0, i11 = 0, i12 = 0;
  Real i20 = 0, i21 = 0, i22 = 0, i30 = 0, i31 = 0, i32 = 0;
  KUPL_STENCIL_ACC(0, 0, 0) KUPL_STENCIL_ACC(0, 0, 1) KUPL_STENCIL_ACC(0, 0, 2)
  KUPL_STENCIL_ACC(0, 1, 0) KUPL_STENCIL_ACC(0, 1, 1) KUPL_STENCIL_ACC(0, 1, 2)
  KUPL_STENCIL_ACC(0, 2, 0) KUPL_STENCIL_ACC(0, 2, 1) KUPL_STENCIL_ACC(0, 2, 2)
  KUPL_STENCIL_ACC(1, 0, 0) KUPL_STENCIL_ACC(1, 0, 1) KUPL_STENCIL_ACC(1, 0, 2)
  KUPL_STENCIL_ACC(1, 1, 0) KUPL_STENCIL_ACC(1, 1, 1) KUPL_STENCIL_ACC(1, 1, 2)
  KUPL_STENCIL_ACC(1, 2, 0) KUPL_STENCIL_ACC(1, 2, 1) KUPL_STENCIL_ACC(1, 2, 2)
  KUPL_STENCIL_ACC(2, 0, 0) KUPL_STENCIL_ACC(2, 0, 1) KUPL_STENCIL_ACC(2, 0, 2)
  KUPL_STENCIL_ACC(2, 1, 0) KUPL_STENCIL_ACC(2, 1, 1) KUPL_STENCIL_ACC(2, 1, 2)
  KUPL_STENCIL_ACC(2, 2, 0) KUPL_STENCIL_ACC(2, 2, 1) KUPL_STENCIL_ACC(2, 2, 2)
  KUPL_STENCIL_ACC(3, 0, 0) KUPL_STENCIL_ACC(3, 0, 1) KUPL_STENCIL_ACC(3, 0, 2)
  KUPL_STENCIL_ACC(3, 1, 0) KUPL_STENCIL_ACC(3, 1, 1) KUPL_STENCIL_ACC(3, 1, 2)
  KUPL_STENCIL_ACC(3, 2, 0) KUPL_STENCIL_ACC(3, 2, 1) KUPL_STENCIL_ACC(3, 2, 2)
#undef KUPL_STENCIL_ACC
  transported[0] = C(r00, i00);
  transported[1] = C(r01, i01);
  transported[2] = C(r02, i02);
  transported[3] = C(r10, i10);
  transported[4] = C(r11, i11);
  transported[5] = C(r12, i12);
  transported[6] = C(r20, i20);
  transported[7] = C(r21, i21);
  transported[8] = C(r22, i22);
  transported[9] = C(r30, i30);
  transported[10] = C(r31, i31);
  transported[11] = C(r32, i32);
  for (int color = 0; color < kColor; ++color) {
    const C v0 = transported[color];
    const C v1 = transported[kColor + color];
    const C v2 = transported[2 * kColor + color];
    const C v3 = transported[3 * kColor + color];
    C h0;
    C h1;
    C h2;
    C h3;
    stencil_transform_gamma<Real, Direction, GammaSign>(v0, v1, v2, v3, h0,
                                                        h1, h2, h3);
    result[color] += h0;
    result[kColor + color] += h1;
    result[2 * kColor + color] += h2;
    result[3 * kColor + color] += h3;
  }
}

template <typename Real, int Direction>
void stencil_accumulate_direction(const VectorView<Real> &forward_source,
                                  const GaugeView<Real> &forward_gauge,
                                  const VectorView<Real> &backward_source,
                                  const GaugeView<Real> &backward_gauge,
                                  Complex<Real> result[kVector]) {
  stencil_accumulate_hop<Real, Direction, false, 1>(forward_source,
                                                    forward_gauge, result);
  stencil_accumulate_hop<Real, Direction, true, -1>(backward_source,
                                                    backward_gauge, result);
}

// Rank offset enumerated by the base-3 code of the ghost direction.  The code
// is a pure function of the offset, so both sides of a message agree on the
// tag without any extra negotiation.
inline void stencil_decode_offset(int code, std::array<int, kDim> &offset) {
  int digits = code;
  for (int dim = 0; dim < kDim; ++dim) {
    offset[dim] = digits % 3 - 1;
    digits /= 3;
  }
}

// Face/edge/corner halo exchange.  `ghost_to_ghost == false` ships the local
// boundary slabs into the neighbours' ghost layers (fine fields);
// `ghost_to_ghost == true` ships ghost slots into the neighbours' opposite
// ghost slots (the coarse coefficient push).  Every rank walks the same
// base-3 offset enumeration, posts all receives before any send and waits once
// at the end, so the exchange is deadlock free for every process-grid shape,
// including grids where the +dim and the -dim neighbour are the same rank.  The
// tag of a message is a pure function of the rank offset and its mirror, hence
// identical on every rank.
template <typename Real>
void stencil_exchange_halo(const StencilFrame &frame,
                           const LatticeGeometry &geometry, int tag_base,
                           int payload, Complex<Real> *data,
                           bool ghost_to_ghost) {
  using C = Complex<Real>;
  struct Task {
    std::vector<C> send;
    std::vector<C> receive;
    std::array<int, kDim> extent{};
    std::array<int, kDim> send_lower{};
    std::array<int, kDim> receive_lower{};
  };
  std::vector<Task> tasks;
  std::vector<MPI_Request> requests;
  tasks.reserve(81);
  for (int code = 1; code < 81; ++code) {
    std::array<int, kDim> offset{};
    stencil_decode_offset(code, offset);
    bool usable = true;
    for (int dim = 0; dim < kDim; ++dim) {
      if (offset[dim] != 0 && frame.ghost[dim] == 0) {
        usable = false;
      }
    }
    if (!usable) {
      continue;
    }
    Task task;
    std::array<int, kDim> peer_coordinate{};
    int64_t count = 1;
    for (int dim = 0; dim < kDim; ++dim) {
      peer_coordinate[dim] =
          stencil_mod(geometry.coord[dim] + offset[dim] + geometry.grid[dim],
                      geometry.grid[dim]);
      task.extent[dim] =
          offset[dim] == 0 ? frame.local[dim] : frame.ghost[dim];
      count *= task.extent[dim];
      if (offset[dim] == 0) {
        task.send_lower[dim] = 0;
        task.receive_lower[dim] = 0;
      } else if (ghost_to_ghost) {
        // Ghost-to-ghost (coarse coefficient push): a peer at +offset sends
        // its low ghost into our high ghost; a peer at -offset sends its high
        // ghost into our low ghost.  Evaluated in each task's own frame, the
        // send and receive windows are both [local, local+ghost) for +offset
        // and [-ghost, 0) for -offset.
        task.send_lower[dim] =
            offset[dim] > 0 ? frame.local[dim] : -frame.ghost[dim];
        task.receive_lower[dim] =
            offset[dim] > 0 ? frame.local[dim] : -frame.ghost[dim];
      } else if (offset[dim] < 0) {
        // Fine-field halo: a peer at -offset sends its high boundary into our
        // low ghost; we send our low boundary into its high ghost.
        task.send_lower[dim] = 0;
        task.receive_lower[dim] = -frame.ghost[dim];
      } else {
        task.send_lower[dim] = frame.local[dim] - frame.ghost[dim];
        task.receive_lower[dim] = frame.local[dim];
      }
    }
    if (count <= 0) {
      continue;
    }
    const int peer = geometry.cartesian_rank(peer_coordinate);
    const std::size_t elements =
        static_cast<std::size_t>(count) * static_cast<std::size_t>(payload);
    task.send.resize(elements);
    task.receive.resize(elements);
    int64_t flat = 0;
    for (int a = 0; a < task.extent[0]; ++a) {
      for (int b = 0; b < task.extent[1]; ++b) {
        for (int c = 0; c < task.extent[2]; ++c) {
          for (int d = 0; d < task.extent[3]; ++d) {
            const int x = task.send_lower[0] + a;
            const int y = task.send_lower[1] + b;
            const int z = task.send_lower[2] + c;
            const int t = task.send_lower[3] + d;
            const int64_t site = frame.index(x, y, z, t);
            std::copy_n(data + site * payload, payload,
                        task.send.data() + flat * payload);
            ++flat;
          }
        }
      }
    }
    const int bytes = static_cast<int>(elements * sizeof(C));
    MPI_Request receive_request = MPI_REQUEST_NULL;
    MPI_Irecv(task.receive.data(), bytes, MPI_BYTE, peer,
              tag_base + (80 - code), geometry.comm, &receive_request);
    requests.push_back(receive_request);
    MPI_Request send_request = MPI_REQUEST_NULL;
    MPI_Isend(task.send.data(), bytes, MPI_BYTE, peer, tag_base + code,
              geometry.comm, &send_request);
    requests.push_back(send_request);
    tasks.push_back(std::move(task));
  }
  if (!requests.empty()) {
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                MPI_STATUSES_IGNORE);
  }
  for (Task &task : tasks) {
    int64_t flat = 0;
    for (int a = 0; a < task.extent[0]; ++a) {
      for (int b = 0; b < task.extent[1]; ++b) {
        for (int c = 0; c < task.extent[2]; ++c) {
          for (int d = 0; d < task.extent[3]; ++d) {
            const int x = task.receive_lower[0] + a;
            const int y = task.receive_lower[1] + b;
            const int z = task.receive_lower[2] + c;
            const int t = task.receive_lower[3] + d;
            const int64_t site = frame.index(x, y, z, t);
            std::copy_n(task.receive.data() + flat * payload, payload,
                        data + site * payload);
            ++flat;
          }
        }
      }
    }
  }
}

} // namespace

template <typename Real>
void LatticeSet<Real>::build_local_stencil_serial(
    void *sitting, void *hop_nn, void *hop_diag, const void *null_vectors,
    const void *gauge, const void *clover_even, const void *clover_odd,
    const void *clover_even_inv, const void *clover_odd_inv, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int window) {
  using C = Complex<Real>;
  if (sitting == nullptr || hop_nn == nullptr || hop_diag == nullptr ||
      null_vectors == nullptr || gauge == nullptr || clover_even == nullptr ||
      clover_odd == nullptr || clover_even_inv == nullptr ||
      clover_odd_inv == nullptr) {
    throw std::runtime_error("local stencil build received a null pointer");
  }
  if (E <= 0 || e != kVectorSize || Xf <= 0 || Yf <= 0 || Zf <= 0 ||
      Tf <= 0 || Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
      Xf != geometry_.local[0] || Yf != geometry_.local[1] ||
      Zf != geometry_.local[2] || Tf != geometry_.local[3] / 2 ||
      Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc) {
    throw std::invalid_argument("invalid local stencil setup geometry");
  }
  const std::array<int, kDim> fine = {Xf, Yf, Zf, Tf};
  const std::array<int, kDim> coarse = {Xc, Yc, Zc, Tc};
  const std::array<int, kDim> block = {
      Xf / Xc, Yf / Yc, Zf / Zc, Tf / Tc};
  int required_window = 0;
  for (int dim = 0; dim < kDim; ++dim) {
    // Parity-compressed time normally leaves block[3] == 1.  The local
    // window construction remains valid for any positive block extent.
    if (block[dim] < 1) {
      throw std::invalid_argument(
          "local stencil setup requires positive block extents");
    }
    // The expanded window is periodic and is clamped to the local extent
    // below.  This keeps overlap patches with a short compressed time axis
    // valid while retaining the full-window requirement for larger axes.
    required_window = std::max(
        required_window, std::min(fine[dim], 3 * block[dim] + 2));
  }
  if (window < required_window) {
    throw std::invalid_argument(
        "local stencil window is too small: need at least " +
        std::to_string(required_window));
  }

  require_wilson_mode();
  ensure_gauge_halo(static_cast<const C *>(gauge));
  struct StencilBuildFlag {
    StencilBuildFlag() { kupl_stencil_build_active = true; }
    ~StencilBuildFlag() { kupl_stencil_build_active = false; }
  } stencil_build_flag;
  const int parity = target_parity();
  const int other = 1 - parity;
  const int64_t half_sites = geometry_.half_sites;
  const int64_t coarse_count = coarse_volume(coarse);
  const int64_t fine_vectors = geometry_.parity_vectors;
  const auto *lonv = static_cast<const C *>(null_vectors);
  const auto *odd_term = static_cast<const C *>(clover_odd);
  const std::array<const C *, 2> inverse = {
      static_cast<const C *>(clover_even_inv),
      static_cast<const C *>(clover_odd_inv)};
  auto *sit = static_cast<C *>(sitting);
  auto *hnn = static_cast<C *>(hop_nn);
  auto *hdg = static_cast<C *>(hop_diag);
  const char *stencil_dump_path = std::getenv("KUPL_MG_STENCIL_DUMP");
  int stencil_dump_center = 0;
  int hop_dump_dim = -1;
  int hop_dump_sign = 0;
  if (const char *hop_text = std::getenv("KUPL_MG_STENCIL_DUMP_HOP")) {
    int hop_dim = 0;
    int hop_sign = 0;
    if (std::sscanf(hop_text, "%d,%d", &hop_dim, &hop_sign) == 2) {
      hop_dump_dim = hop_dim;
      hop_dump_sign = hop_sign;
    }
  }
  if (const char *center_text = std::getenv("KUPL_MG_STENCIL_DUMP_CENTER")) {
    stencil_dump_center = std::atoi(center_text);
  }
  const auto env_enabled = [](const char *name) {
    const char *value = std::getenv(name);
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "no") != 0 &&
           std::strcmp(value, "off") != 0;
  };
  // Parallel stencil construction is the default; set
  // KUPL_ENABLE_MG_STENCIL_PARALLEL=0/false/no/off to force the serial path.
  // Each coarse center writes a disjoint output slice, so the parallel result
  // is bitwise identical to the serial one.
  const char *parallel_text =
      std::getenv("KUPL_ENABLE_MG_STENCIL_PARALLEL");
  const bool parallel_stencil =
      parallel_text == nullptr ||
      env_enabled("KUPL_ENABLE_MG_STENCIL_PARALLEL");
  int stencil_threads = parallel_stencil ? omp_get_max_threads() : 1;
  if (const char *text = std::getenv("KUPL_MG_STENCIL_THREADS");
      parallel_stencil && text != nullptr && *text != '\0') {
    char *end = nullptr;
    const long requested = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || requested < 1) {
      throw std::invalid_argument(
          "KUPL_MG_STENCIL_THREADS must be a positive integer");
    }
    stencil_threads = std::min<int>(omp_get_max_threads(), requested);
  }
  std::vector<std::vector<C>> source_buffers(
      static_cast<std::size_t>(stencil_threads));
  std::vector<std::vector<C>> even_buffers(
      static_cast<std::size_t>(stencil_threads));
  std::vector<std::vector<C>> schur_buffers(
      static_cast<std::size_t>(stencil_threads));
  for (int thread = 0; thread < stencil_threads; ++thread) {
    source_buffers[static_cast<std::size_t>(thread)].resize(
        static_cast<std::size_t>(fine_vectors));
    even_buffers[static_cast<std::size_t>(thread)].resize(
        static_cast<std::size_t>(fine_vectors));
    schur_buffers[static_cast<std::size_t>(thread)].resize(
        static_cast<std::size_t>(fine_vectors));
    // The probe loop only writes the current coarse block and clears it again
    // at the end of each probe, so the buffers must start zeroed exactly once.
    std::fill(source_buffers[static_cast<std::size_t>(thread)].begin(),
              source_buffers[static_cast<std::size_t>(thread)].end(), C(0));
  }

  const auto multiply_onsite_site = [](const C *input, const C *matrix,
                                       int64_t site, int64_t half_sites,
                                       C result[kVector]) {
    for (int row = 0; row < kVector; ++row) {
      C sum(0);
      for (int column = 0; column < kVector; ++column) {
        sum += matrix[(static_cast<int64_t>(row) * kVector + column) *
                          half_sites +
                      site] *
               input[static_cast<int64_t>(column) * half_sites + site];
      }
      result[row] = sum;
    }
  };
  const auto apply_onsite_field_site = [&](const C *input, const C *matrix,
                                           C *output, int64_t site) {
    C result[kVector];
    multiply_onsite_site(input, matrix, site, half_sites, result);
    for (int component = 0; component < kVector; ++component) {
      output[static_cast<int64_t>(component) * half_sites + site] =
          result[component];
    }
  };
  const auto apply_onsite_vector_site = [&](const C *input, const C *matrix,
                                            int64_t site, C output[kVector]) {
    multiply_onsite_site(input, matrix, site, half_sites, output);
  };
  const auto coarse_site = [](const std::array<int, kDim> &coord,
                              const std::array<int, kDim> &dims) {
    return ((static_cast<int64_t>(coord[0]) * dims[1] + coord[1]) * dims[2] +
            coord[2]) *
               dims[3] +
           coord[3];
  };
  const auto unique_points =
      [](std::vector<std::array<int, kDim>> points) {
        std::vector<std::array<int, kDim>> unique;
        for (const auto &point : points) {
          if (std::find(unique.begin(), unique.end(), point) == unique.end()) {
            unique.push_back(point);
          }
        }
        return unique;
      };
  static constexpr int pair_first[6] = {0, 0, 0, 1, 1, 2};
  static constexpr int pair_second[6] = {1, 2, 3, 2, 3, 3};
  const auto progress_start = std::chrono::steady_clock::now();
  const int64_t progress_step = std::max<int64_t>(1, coarse_count / 20);
  std::atomic<int64_t> next_progress{0};
  std::atomic<int64_t> completed_sites{0};
  const bool progress =
      std::getenv("PYQCU_MG_BUILD_PROGRESS") != nullptr;
  // Temporary section profiler (off by default).
  const bool section_profile = env_enabled("KUPL_MG_STENCIL_PROFILE");
  int64_t stencil_limit = coarse_count;
  if (const char *text = std::getenv("KUPL_MG_STENCIL_LIMIT");
      text != nullptr && *text != '\0') {
    stencil_limit = std::min<int64_t>(coarse_count, std::atoll(text));
  }
  std::vector<std::array<double, 13>> section_seconds(
      static_cast<std::size_t>(stencil_threads));

  #pragma omp parallel for schedule(dynamic, 1) num_threads(stencil_threads)
  for (int64_t c_linear = 0; c_linear < stencil_limit; ++c_linear) {
    const int thread = omp_get_thread_num();
    std::vector<C> &source =
        source_buffers[static_cast<std::size_t>(thread)];
    std::vector<C> &even =
        even_buffers[static_cast<std::size_t>(thread)];
    std::vector<C> &schur =
        schur_buffers[static_cast<std::size_t>(thread)];
    double *section =
        section_profile
            ? section_seconds[static_cast<std::size_t>(thread)].data()
            : nullptr;
    auto section_last = std::chrono::steady_clock::now();
    const auto tick = [&](int slot) {
      if (section == nullptr) {
        return;
      }
      const auto now = std::chrono::steady_clock::now();
      section[slot] += std::chrono::duration<double>(now - section_last).count();
      section_last = now;
    };
    std::array<int, kDim> center{};
    decode_coarse_site(c_linear, coarse, center[0], center[1], center[2],
                       center[3]);
    kupl_stencil_debug_center = static_cast<int>(c_linear);
    std::vector<std::array<int, kDim>> points;
    points.push_back(center);
    for (int dim = 0; dim < kDim; ++dim) {
      for (int sign : {1, -1}) {
        auto point = center;
        point[dim] = (point[dim] + sign + coarse[dim]) % coarse[dim];
        points.push_back(point);
      }
    }
    for (int pair = 0; pair < 6; ++pair) {
      for (int sign0 : {1, -1}) {
        for (int sign1 : {1, -1}) {
          auto point = center;
          point[pair_first[pair]] =
              (point[pair_first[pair]] + sign0 + coarse[pair_first[pair]]) %
              coarse[pair_first[pair]];
          point[pair_second[pair]] =
              (point[pair_second[pair]] + sign1 + coarse[pair_second[pair]]) %
              coarse[pair_second[pair]];
          points.push_back(point);
        }
      }
    }
    points = unique_points(std::move(points));
    std::vector<std::vector<C>> coefficient(
        points.size(), std::vector<C>(static_cast<std::size_t>(E) * E));
    tick(0);

    std::array<int, kDim> expanded_start{};
    std::array<int, kDim> expanded_extent{};
    for (int dim = 0; dim < kDim; ++dim) {
      // Match the CUDA local-stencil window: spatial dimensions are padded
      // by two sites on the low side, while parity-compressed time is padded
      // by one.  The extra high-side site matters once the fine dimension is
      // larger than the minimum 3*block+2 window.
      const int low_padding = dim == 3 ? 1 : 2;
      expanded_start[dim] =
          (center[dim] * block[dim] - block[dim] - low_padding + fine[dim]) %
          fine[dim];
      // The second dslash only reads the 3*block+3 neighbourhood of the
      // center block, including the parity-compressed time axis.  Using the
      // full fine time extent here made every probe scan the whole time layer
      // (L24 1-rank: 9*9*9*32 instead of 9*9*9*6, ~5.3x redundant work).
      expanded_extent[dim] = std::min(fine[dim], 3 * block[dim] + 3);
    }

    // D(source) is non-zero only on the coarse block and its one-hop
    // neighbours, because the probe source is a delta on that block.  Build
    // that small target set once per center instead of dslash-ing the whole
    // expanded window per probe.
    std::vector<std::array<int, 4>> dslash_targets;
    dslash_targets.reserve(64);
    const auto add_target = [&](int x, int y, int z, int t) {
      for (const auto &entry : dslash_targets) {
        if (entry[0] == x && entry[1] == y && entry[2] == z && entry[3] == t) {
          return;
        }
      }
      dslash_targets.push_back({x, y, z, t});
    };
    for (int dx = 0; dx < block[0]; ++dx) {
      for (int dy = 0; dy < block[1]; ++dy) {
        for (int dz = 0; dz < block[2]; ++dz) {
          for (int dt = 0; dt < block[3]; ++dt) {
            add_target(center[0] * block[0] + dx,
                       center[1] * block[1] + dy,
                       center[2] * block[2] + dz,
                       center[3] * block[3] + dt);
          }
        }
      }
    }
    for (int dx = 0; dx < block[0]; ++dx) {
      for (int dy = 0; dy < block[1]; ++dy) {
        for (int dz = 0; dz < block[2]; ++dz) {
          for (int dt = 0; dt < block[3]; ++dt) {
            const int bx = center[0] * block[0] + dx;
            const int by = center[1] * block[1] + dy;
            const int bz = center[2] * block[2] + dz;
            const int bt = center[3] * block[3] + dt;
            add_target((bx + 1) % Xf, by, bz, bt);
            add_target((bx - 1 + Xf) % Xf, by, bz, bt);
            add_target(bx, (by + 1) % Yf, bz, bt);
            add_target(bx, (by - 1 + Yf) % Yf, bz, bt);
            add_target(bx, by, (bz + 1) % Zf, bt);
            add_target(bx, by, (bz - 1 + Zf) % Zf, bt);
            add_target(bx, by, bz, (bt + 1) % Tf);
            add_target(bx, by, bz, (bt - 1 + Tf) % Tf);
          }
        }
      }
    }
    tick(1);

    // The second dslash only needs sites within two fine sites of the center
    // block; every other site of a neighbor block has an exact zero schur
    // value because the probe source (and hence even) is supported on the
    // center block and its one-hop shell.  Clipping the point windows avoids
    // evaluating and projecting those zero sites (about 4.7x fewer sites for
    // a 4^4 block).  Require coarse >= 3 and even fine extents so the
    // unwrapped clipped window wraps bijectively onto the periodic fine axis
    // and keeps the parity-compressed coordinate parity intact.
    bool support_clip = true;
    for (int dim = 0; dim < kDim; ++dim) {
      if (coarse[dim] < 3 || (fine[dim] & 1) != 0) {
        support_clip = false;
      }
    }
    const auto clipped_bounds =
        [&](const std::array<int, kDim> &point,
            std::array<int, kDim> &low,
            std::array<int, kDim> &high) {
          for (int dim = 0; dim < kDim; ++dim) {
            if (!support_clip) {
              low[dim] = point[dim] * block[dim];
              high[dim] = low[dim] + block[dim];
              continue;
            }
            int delta = point[dim] - center[dim];
            if (delta > coarse[dim] / 2) {
              delta -= coarse[dim];
            }
            if (delta < -coarse[dim] / 2) {
              delta += coarse[dim];
            }
            const int center_base = center[dim] * block[dim];
            const int point_base = (center[dim] + delta) * block[dim];
            low[dim] = std::max(point_base, center_base - 2);
            high[dim] = std::min(point_base + block[dim],
                                 center_base + block[dim] + 2);
            if (low[dim] >= high[dim]) {
              low[dim] = point[dim] * block[dim];
              high[dim] = low[dim] + block[dim];
            }
          }
        };
    // Clearing only the read/written shell of `even` is enough once the
    // second dslash is clipped: its sites lie in [base-2, base+block+2), so
    // their dslash neighbors (and the dslash_targets writes) lie in
    // [base-3, base+block+3).  Clamp to one full periodic period when the
    // box is larger than the fine axis (small block extents).
    std::array<int, kDim> clear_start{};
    std::array<int, kDim> clear_extent{};
    for (int dim = 0; dim < kDim; ++dim) {
      if (support_clip) {
        clear_start[dim] =
            stencil_mod(center[dim] * block[dim] - 3, fine[dim]);
        clear_extent[dim] = std::min(fine[dim], block[dim] + 6);
      } else {
        clear_start[dim] = expanded_start[dim];
        clear_extent[dim] = expanded_extent[dim];
      }
    }

    for (int probe = 0; probe < E; ++probe) {
      // The previous probe (or the previous center) already cleared its block
      // at the end of its own iteration, so the buffer is zero outside the
      // current block.  Do not clear the full fine field here: that is
      // O(fine_vectors) per probe and dominated the entire build time.
      for (int dx = 0; dx < block[0]; ++dx) {
        for (int dy = 0; dy < block[1]; ++dy) {
          for (int dz = 0; dz < block[2]; ++dz) {
            for (int dt = 0; dt < block[3]; ++dt) {
              const int x = center[0] * block[0] + dx;
              const int y = center[1] * block[1] + dy;
              const int z = center[2] * block[2] + dz;
              const int t = center[3] * block[3] + dt;
              const int64_t site = site_linear(x, y, z, t);
              for (int component = 0; component < e; ++component) {
                source[static_cast<int64_t>(component) * half_sites + site] =
                    lonv[multigrid_null_index(
                        probe, component, x, y, z, t, e, Xf, Yf, Zf, Tf, Xc,
                        Yc, Zc, Tc)];
              }
            }
          }
        }
      }

      // Clear the `even` shell so stale values from the previous probe/center
      // are not read by the second dslash; only the delta-block neighbourhood
      // is written below.
      tick(2);
      for (int ox = 0; ox < clear_extent[0]; ++ox) {
        for (int oy = 0; oy < clear_extent[1]; ++oy) {
          for (int oz = 0; oz < clear_extent[2]; ++oz) {
            for (int ot = 0; ot < clear_extent[3]; ++ot) {
              const int x = (clear_start[0] + ox) % Xf;
              const int y = (clear_start[1] + oy) % Yf;
              const int z = (clear_start[2] + oz) % Zf;
              const int t = (clear_start[3] + ot) % Tf;
              const int64_t site = site_linear(x, y, z, t);
              for (int component = 0; component < kVector; ++component) {
                even[static_cast<int64_t>(component) * half_sites + site] =
                    C(0);
              }
            }
          }
        }
      }
      for (const auto &target : dslash_targets) {
        const auto call_start = section != nullptr
                                    ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
        compute_dslash_site(source.data(), even.data(), target[0], target[1],
                            target[2], target[3], other);
        const auto call_mid = section != nullptr
                                  ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
        const int64_t site =
            site_linear(target[0], target[1], target[2], target[3]);
        apply_onsite_field_site(
            even.data(), inverse[static_cast<std::size_t>(other)], even.data(),
            site);
        if (section != nullptr) {
          const auto call_end = std::chrono::steady_clock::now();
          section[9] += std::chrono::duration<double>(call_mid - call_start)
                            .count();
          section[10] += std::chrono::duration<double>(call_end - call_mid)
                             .count();
        }
      }
      tick(3);
      // kappa is mass-derived and constant for the whole build; hoist the
      // square out of the per-site loop (it used to be recomputed billions
      // of times because the member read could alias the schur writes).
      const Real kappa2 = kappa() * kappa();
      // The probe source is supported on the centre block only (points[0]);
      // the remaining neighbour blocks have source == 0, so their on-site
      // Clover term is exactly zero.  Skip the 12x12 multiply there (keep the
      // same dslash result and accumulation order).
      for (std::size_t pi = 0; pi < points.size(); ++pi) {
        const auto &point = points[pi];
        const bool has_source = (pi == 0);
        std::array<int, kDim> low{};
        std::array<int, kDim> high{};
        clipped_bounds(point, low, high);
        for (int x = low[0]; x < high[0]; ++x) {
          const int wx = stencil_mod(x, Xf);
          for (int y = low[1]; y < high[1]; ++y) {
            const int wy = stencil_mod(y, Yf);
            for (int z = low[2]; z < high[2]; ++z) {
              const int wz = stencil_mod(z, Zf);
              for (int t = low[3]; t < high[3]; ++t) {
                const int wt = stencil_mod(t, Tf);
                const int64_t site = site_linear(wx, wy, wz, wt);
                const auto ds_start = section != nullptr
                                          ? std::chrono::steady_clock::now()
                                          : std::chrono::steady_clock::time_point{};
                compute_dslash_site(even.data(), schur.data(), wx, wy, wz, wt,
                                    parity);
                const auto ds_mid = section != nullptr
                                        ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
                if (has_source) {
                  C onsite[kVector];
                  apply_onsite_vector_site(source.data(), odd_term, site,
                                           onsite);
#pragma omp simd
                  for (int component = 0; component < kVector; ++component) {
                    schur[static_cast<int64_t>(component) * half_sites + site] =
                        onsite[component] -
                        kappa2 *
                            schur[static_cast<int64_t>(component) * half_sites +
                                  site];
                  }
                } else {
#pragma omp simd
                  for (int component = 0; component < kVector; ++component) {
                    schur[static_cast<int64_t>(component) * half_sites + site] =
                        -kappa2 *
                        schur[static_cast<int64_t>(component) * half_sites +
                              site];
                  }
                }
                if (section != nullptr) {
                  const auto ds_end = std::chrono::steady_clock::now();
                  section[11] +=
                      std::chrono::duration<double>(ds_mid - ds_start).count();
                  section[12] +=
                      std::chrono::duration<double>(ds_end - ds_mid).count();
                }
              }
            }
          }
        }
      }
      tick(4);

      // multigrid_null_index(out, component, x, y, z, t, ...) is a mixed-radix
      // index of the form out * (e * S) + component * S + site_part(x, y, z,
      // t), S = Xc*bx*Yc*by*Zc*bz*Tc*bt.  Compute S and each block site's
      // site_part once instead of eight divisions and ten multiplies per
      // (out, component, site) triple.  The summation order is unchanged.
      const int null_bx = Xf / Xc;
      const int null_by = Yf / Yc;
      const int null_bz = Zf / Zc;
      const int null_bt = Tf / Tc;
      const std::size_t null_component_stride =
          static_cast<std::size_t>(Xc) * null_bx * Yc * null_by * Zc *
          null_bz * Tc * null_bt;
      const std::size_t null_out_stride = null_component_stride * e;
      const int64_t projection_block_volume = static_cast<int64_t>(block[0]) *
                                              block[1] * block[2] * block[3];
      std::vector<std::size_t> projection_site_base(
          static_cast<std::size_t>(projection_block_volume));
      std::vector<int64_t> projection_site_index(
          static_cast<std::size_t>(projection_block_volume));
      for (std::size_t pi = 0; pi < points.size(); ++pi) {
        const auto &point = points[pi];
        std::array<int, kDim> low{};
        std::array<int, kDim> high{};
        clipped_bounds(point, low, high);
        int64_t cursor = 0;
        for (int x = low[0]; x < high[0]; ++x) {
          const int wx = stencil_mod(x, Xf);
          const int px = wx / block[0];
          const int lx = wx % block[0];
          for (int y = low[1]; y < high[1]; ++y) {
            const int wy = stencil_mod(y, Yf);
            const int py = wy / block[1];
            const int ly = wy % block[1];
            for (int z = low[2]; z < high[2]; ++z) {
              const int wz = stencil_mod(z, Zf);
              const int pz = wz / block[2];
              const int lz = wz % block[2];
              for (int t = low[3]; t < high[3]; ++t) {
                const int wt = stencil_mod(t, Tf);
                const int pt = wt / block[3];
                const int lt = wt % block[3];
                std::size_t base = static_cast<std::size_t>(px);
                base = base * null_bx + lx;
                base = base * Yc + py;
                base = base * null_by + ly;
                base = base * Zc + pz;
                base = base * null_bz + lz;
                base = base * Tc + pt;
                base = base * null_bt + lt;
                projection_site_base[static_cast<std::size_t>(cursor)] = base;
                projection_site_index[static_cast<std::size_t>(cursor)] =
                    site_linear(wx, wy, wz, wt);
                ++cursor;
              }
            }
          }
        }
        const int64_t projection_sites = cursor;
        for (int out = 0; out < E; ++out) {
          C sum(0);
          const C *null_out = lonv + static_cast<std::size_t>(out) *
                                         null_out_stride;
          for (int64_t slot = 0; slot < projection_sites; ++slot) {
            const int64_t site =
                projection_site_index[static_cast<std::size_t>(slot)];
            const std::size_t base =
                projection_site_base[static_cast<std::size_t>(slot)];
            for (int component = 0; component < e; ++component) {
              const C projector =
                  null_out[base + static_cast<std::size_t>(component) *
                                      null_component_stride];
              const C value =
                  schur[static_cast<int64_t>(component) * half_sites + site];
              sum += C(projector.real() * value.real() +
                           projector.imag() * value.imag(),
                       projector.real() * value.imag() -
                           projector.imag() * value.real());
            }
          }
          coefficient[pi][static_cast<std::size_t>(out) * E + probe] = sum;
        }
        if (stencil_dump_path != nullptr && *stencil_dump_path != '\0' &&
            c_linear == stencil_dump_center && probe == 0 &&
            hop_dump_dim >= 0 && pi == 1 + 2 * hop_dump_dim +
                                        (hop_dump_sign > 0 ? 0 : 1)) {
          char dump_name[512];
          std::snprintf(dump_name, sizeof(dump_name), "%s.serial",
                        stencil_dump_path);
          FILE *handle = std::fopen(dump_name, "a");
          if (handle != nullptr) {
            int64_t dump_slot = 0;
            for (int dx = 0; dx < block[0]; ++dx) {
              for (int dy = 0; dy < block[1]; ++dy) {
                for (int dz = 0; dz < block[2]; ++dz) {
                  for (int dt = 0; dt < block[3]; ++dt) {
                    const int x = points[pi][0] * block[0] + dx;
                    const int y = points[pi][1] * block[1] + dy;
                    const int z = points[pi][2] * block[2] + dz;
                    const int t = points[pi][3] * block[3] + dt;
                    const int64_t site = site_linear(x, y, z, t);
                    for (int component = 0; component < e; ++component) {
                      const C &value =
                          schur[static_cast<int64_t>(component) * half_sites +
                                site];
                      std::fprintf(handle, "S %lld %d %.17g %.17g\n",
                                   static_cast<long long>(dump_slot),
                                   component,
                                   static_cast<double>(value.real()),
                                   static_cast<double>(value.imag()));
                    }
                    for (int component = 0; component < e; ++component) {
                      const C &value =
                          even[static_cast<int64_t>(component) * half_sites +
                               site];
                      std::fprintf(handle, "E %lld %d %.17g %.17g\n",
                                   static_cast<long long>(dump_slot),
                                   component,
                                   static_cast<double>(value.real()),
                                   static_cast<double>(value.imag()));
                    }
                    ++dump_slot;
                  }
                }
              }
            }
            std::fclose(handle);
          }
        }
        // Diagnostic (KUPL_MG_STENCIL_DUMP=<path>): dump the centre point's
        // coefficient and the centre block's schur for centre 0 / probe 0,
        // so the serial and distributed builds can be compared stage by
        // stage.  The distributed path writes the same format with the
        // ".dist" suffix.
        if (stencil_dump_path != nullptr && *stencil_dump_path != '\0' &&
            c_linear == stencil_dump_center && probe == 0 && pi == 0) {
          char dump_name[512];
          std::snprintf(dump_name, sizeof(dump_name), "%s.serial",
                        stencil_dump_path);
          FILE *handle = std::fopen(dump_name, "w");
          if (handle != nullptr) {
            for (int out = 0; out < E; ++out) {
              const C &value = coefficient[pi][static_cast<std::size_t>(out) * E + probe];
              std::fprintf(handle, "c %d %.17g %.17g\n", out,
                           static_cast<double>(value.real()),
                           static_cast<double>(value.imag()));
            }
            int64_t dump_slot = 0;
            for (int dx = 0; dx < block[0]; ++dx) {
              for (int dy = 0; dy < block[1]; ++dy) {
                for (int dz = 0; dz < block[2]; ++dz) {
                  for (int dt = 0; dt < block[3]; ++dt) {
                    const int x = center[0] * block[0] + dx;
                    const int y = center[1] * block[1] + dy;
                    const int z = center[2] * block[2] + dz;
                    const int t = center[3] * block[3] + dt;
                    const int64_t site = site_linear(x, y, z, t);
                    for (int component = 0; component < e; ++component) {
                      const C &value =
                          schur[static_cast<int64_t>(component) * half_sites + site];
                      std::fprintf(handle, "s %lld %d %.17g %.17g\n",
                                   static_cast<long long>(dump_slot),
                                   component,
                                   static_cast<double>(value.real()),
                                   static_cast<double>(value.imag()));
                    }
                    ++dump_slot;
                  }
                }
              }
            }
            dump_slot = 0;
            for (int dx = 0; dx < block[0]; ++dx) {
              for (int dy = 0; dy < block[1]; ++dy) {
                for (int dz = 0; dz < block[2]; ++dz) {
                  for (int dt = 0; dt < block[3]; ++dt) {
                    const int x = center[0] * block[0] + dx;
                    const int y = center[1] * block[1] + dy;
                    const int z = center[2] * block[2] + dz;
                    const int t = center[3] * block[3] + dt;
                    const int64_t site = site_linear(x, y, z, t);
                    for (int component = 0; component < e; ++component) {
                      const C &value =
                          source[static_cast<int64_t>(component) * half_sites +
                                 site];
                      std::fprintf(handle, "p %lld %d %.17g %.17g\n",
                                   static_cast<long long>(dump_slot),
                                   component,
                                   static_cast<double>(value.real()),
                                   static_cast<double>(value.imag()));
                    }
                    for (int component = 0; component < e; ++component) {
                      const C &value =
                          even[static_cast<int64_t>(component) * half_sites +
                               site];
                      std::fprintf(handle, "e %lld %d %.17g %.17g\n",
                                   static_cast<long long>(dump_slot),
                                   component,
                                   static_cast<double>(value.real()),
                                   static_cast<double>(value.imag()));
                    }
                    ++dump_slot;
                  }
                }
              }
            }
            if (c_linear == stencil_dump_center && probe == 0) {
              const GaugeView<Real> gview =
                  local_gauge(other, 0, center[0] * block[0],
                              center[1] * block[1], center[2] * block[2],
                              center[3] * block[3]);
              for (int row = 0; row < kColor; ++row) {
                for (int column = 0; column < kColor; ++column) {
                  const C &value =
                      gview.data[(static_cast<int64_t>(row) * kColor +
                                  column) * gview.matrix_stride];
                  std::fprintf(handle, "g %d %d %.17g %.17g\n", row, column,
                               static_cast<double>(value.real()),
                               static_cast<double>(value.imag()));
                }
              }
              const int qx = center[0] * block[0] + 1;
              const int qy = center[1] * block[1] + 1;
              const int qz = center[2] * block[2];
              const int qt = center[3] * block[3];
              for (int dim = 0; dim < kDim; ++dim) {
                for (int sign_index = 0; sign_index < 2; ++sign_index) {
                  const int sign = sign_index == 0 ? 1 : -1;
                  const VectorView<Real> view = source_at_delta(
                      source.data(), qx, qy, qz, qt, dim, sign, other);
                  for (int component = 0; component < e; ++component) {
                    const C value = view[component];
                    std::fprintf(handle, "q %d %d %d %.17g %.17g\n", dim,
                                 sign, component,
                                 static_cast<double>(value.real()),
                                 static_cast<double>(value.imag()));
                  }
                }
              }
            }
            std::fclose(handle);
          }
        }
      }
      tick(5);
      if (stencil_dump_path != nullptr && *stencil_dump_path != '\0' &&
          c_linear == stencil_dump_center && probe == 0) {
        char dump_name[512];
        int world_rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
        std::snprintf(dump_name, sizeof(dump_name), "%s.w%d.serial",
                      stencil_dump_path, world_rank);
        FILE *handle = std::fopen(dump_name, "a");
        if (handle != nullptr) {
          for (std::size_t hop = 1; hop <= 8 && hop < points.size(); ++hop) {
            const int hop_dim = static_cast<int>((hop - 1) / 2);
            const int hop_sign = ((hop - 1) % 2) == 0 ? 1 : -1;
            for (int out = 0; out < E; ++out) {
              const C &value =
                  coefficient[hop][static_cast<std::size_t>(out) * E + probe];
              std::fprintf(handle, "h %d %d %d %.17g %.17g\n", hop_dim,
                           hop_sign, out,
                           static_cast<double>(value.real()),
                           static_cast<double>(value.imag()));
            }
          }
          std::fclose(handle);
        }
      }

      const auto coefficient_for = [&](const std::array<int, kDim> &point) {
        const auto iterator =
            std::find(points.begin(), points.end(), point);
        if (iterator == points.end()) {
          throw std::runtime_error("local stencil lost a neighbor point");
        }
        return static_cast<std::size_t>(iterator - points.begin());
      };
      for (int out = 0; out < E; ++out) {
        for (int in = 0; in < E; ++in) {
          sit[(static_cast<int64_t>(out) * E + in) * coarse_count +
              c_linear] =
              coefficient[coefficient_for(center)]
                         [static_cast<std::size_t>(out) * E + in];
        }
      }
      for (int dim = 0; dim < kDim; ++dim) {
        auto backward = center;
        auto forward = center;
        backward[dim] =
            (backward[dim] - 1 + coarse[dim]) % coarse[dim];
        forward[dim] = (forward[dim] + 1) % coarse[dim];
        const bool degenerate = backward == forward;
        for (int out = 0; out < E; ++out) {
          for (int in = 0; in < E; ++in) {
            const auto write = [&](int sign_index,
                                   const std::array<int, kDim> &point,
                                   Real scale) {
              const int64_t site = coarse_site(point, coarse);
              const int64_t index =
                  (((static_cast<int64_t>(sign_index) * kDim + dim) * E + out) *
                       E +
                   in) *
                      coarse_count +
                  site;
              hnn[index] =
                  scale * coefficient[coefficient_for(point)]
                                     [static_cast<std::size_t>(out) * E + in];
            };
            // Store at target=n and encode the opposite displacement, since
            // the coarse kernel reads input[n + encoded_shift].
            write(0, backward, 1);
            write(1, forward, 1);
            if (degenerate) {
              const int64_t site = coarse_site(forward, coarse);
              for (int sign_index = 0; sign_index < 2; ++sign_index) {
                const int64_t index =
                    (((static_cast<int64_t>(sign_index) * kDim + dim) * E +
                      out) *
                         E +
                     in) *
                        coarse_count +
                    site;
                hnn[index] =
                    Real(0.5) *
                    coefficient[coefficient_for(forward)]
                               [static_cast<std::size_t>(out) * E + in];
              }
            }
          }
        }
      }
      for (int pair = 0; pair < 6; ++pair) {
        for (int sign0_index = 0; sign0_index < 2; ++sign0_index) {
          const int sign0 = sign0_index == 0 ? 1 : -1;
          for (int sign1_index = 0; sign1_index < 2; ++sign1_index) {
            const int sign1 = sign1_index == 0 ? 1 : -1;
            auto point = center;
            point[pair_first[pair]] =
                (point[pair_first[pair]] - sign0 +
                 coarse[pair_first[pair]]) %
                coarse[pair_first[pair]];
            point[pair_second[pair]] =
                (point[pair_second[pair]] - sign1 +
                 coarse[pair_second[pair]]) %
                coarse[pair_second[pair]];
            int combinations = 0;
            for (int other0_index = 0; other0_index < 2; ++other0_index) {
              const int other0 = other0_index == 0 ? 1 : -1;
              for (int other1_index = 0; other1_index < 2; ++other1_index) {
                const int other1 = other1_index == 0 ? 1 : -1;
                auto other_point = center;
                other_point[pair_first[pair]] =
                    (other_point[pair_first[pair]] - other0 +
                     coarse[pair_first[pair]]) %
                    coarse[pair_first[pair]];
                other_point[pair_second[pair]] =
                    (other_point[pair_second[pair]] - other1 +
                     coarse[pair_second[pair]]) %
                    coarse[pair_second[pair]];
                combinations += other_point == point ? 1 : 0;
              }
            }
            const int64_t site = coarse_site(point, coarse);
            for (int out = 0; out < E; ++out) {
              for (int in = 0; in < E; ++in) {
                const int64_t index =
                    ((((static_cast<int64_t>(sign0_index) * 2 +
                        sign1_index) *
                           6 +
                       pair) *
                          E +
                      out) *
                         E +
                     in) *
                        coarse_count +
                    site;
                hdg[index] =
                    coefficient[coefficient_for(point)]
                               [static_cast<std::size_t>(out) * E + in] /
                    static_cast<Real>(combinations);
              }
            }
          }
        }
      }
      tick(6);

      for (int dx = 0; dx < block[0]; ++dx) {
        for (int dy = 0; dy < block[1]; ++dy) {
          for (int dz = 0; dz < block[2]; ++dz) {
            for (int dt = 0; dt < block[3]; ++dt) {
              const int x = center[0] * block[0] + dx;
              const int y = center[1] * block[1] + dy;
              const int z = center[2] * block[2] + dz;
              const int t = center[3] * block[3] + dt;
              const int64_t site = site_linear(x, y, z, t);
              for (int component = 0; component < e; ++component) {
                source[static_cast<int64_t>(component) * half_sites + site] =
                    C(0);
              }
            }
          }
        }
      }
      tick(7);
    }

    if (progress) {
      const int64_t completed =
          completed_sites.fetch_add(1, std::memory_order_relaxed) + 1;
      int64_t observed = next_progress.load(std::memory_order_relaxed);
      while (completed >= observed) {
        const int64_t next =
            std::min(coarse_count, completed + progress_step);
        if (next_progress.compare_exchange_weak(
                observed, next, std::memory_order_relaxed)) {
          const double elapsed = std::chrono::duration<double>(
              std::chrono::steady_clock::now() - progress_start).count();
          #pragma omp critical(kupl_mg_build_progress)
          {
            std::fprintf(
                stderr,
                "PYQCU::KUPL::MG_BUILD:\n "
                "stencil coarse=%lld/%lld elapsed=%.3fs window=%d\n",
                static_cast<long long>(completed),
                static_cast<long long>(coarse_count), elapsed, window);
            std::fflush(stderr);
          }
          break;
        }
      }
    }
  }

  if (section_profile) {
    // Labels follow the tick() regions, not the historical names: tick(2)
    // closes the per-probe source write, tick(3) the clear + one-hop probe
    // loop, tick(4) the block-site step2 dslash, tick(5) the coefficient
    // projection, tick(6) the hnn/hdg assembly and tick(7) the source clear.
    static const char *labels[13] = {
        "0 points+coefficient", "1 dslash_targets", "2 source_write",
        "3 clear+step1_probe", "4 step2_dslash", "5 coefficient_projection",
        "6 hnn_hdg_assembly", "7 source_clear", "8 unused",
        "9 step1_dslash_call", "10 step1_onsite_call",
        "11 step2_dslash_call", "12 step2_onsite_write"};
    std::array<double, 13> total{};
    for (const auto &entry : section_seconds) {
      for (int slot = 0; slot < 13; ++slot) {
        total[static_cast<std::size_t>(slot)] +=
            entry[static_cast<std::size_t>(slot)];
      }
    }
    std::fprintf(stderr, "PYQCU::KUPL::MG_STENCIL_PROFILE limit=%lld\n",
                 static_cast<long long>(stencil_limit));
    for (int slot = 0; slot < 13; ++slot) {
      std::fprintf(stderr, "PYQCU::KUPL::MG_STENCIL_PROFILE %s = %.3f s\n",
                   labels[slot], total[static_cast<std::size_t>(slot)]);
    }
    std::fflush(stderr);
  }
}

template <typename Real>
void LatticeSet<Real>::multigrid_build_stencil_local(
    void *sitting, void *hop_nn, void *hop_diag, const void *null_vectors,
    const void *gauge, const void *clover_even, const void *clover_odd,
    const void *clover_even_inv, const void *clover_odd_inv, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int window) {
  if (sitting == nullptr || hop_nn == nullptr || hop_diag == nullptr ||
      null_vectors == nullptr || gauge == nullptr || clover_even == nullptr ||
      clover_odd == nullptr || clover_even_inv == nullptr ||
      clover_odd_inv == nullptr) {
    throw std::runtime_error("local stencil build received a null pointer");
  }
  if (E <= 0 || E > 64 || e != kVectorSize || Xf <= 0 || Yf <= 0 || Zf <= 0 ||
      Tf <= 0 || Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
      Xf != geometry_.local[0] || Yf != geometry_.local[1] ||
      Zf != geometry_.local[2] || Tf != geometry_.local[3] / 2 ||
      Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc) {
    throw std::invalid_argument("invalid local stencil setup geometry");
  }
  // A general 4D process grid is supported: every rank owns one block-aligned
  // sub-domain, the local extents must stay even (parity-compressed layout) and
  // grid_t must divide T/2 so the compressed time axis stays integral.
  int64_t grid_product = 1;
  for (int dim = 0; dim < kDim; ++dim) {
    if ((geometry_.local[dim] & 1) != 0) {
      throw std::invalid_argument(
          "local stencil setup requires even local lattice extents");
    }
    if (geometry_.grid[dim] <= 0) {
      throw std::invalid_argument(
          "local stencil setup requires a positive 4D process grid");
    }
    grid_product *= geometry_.grid[dim];
  }
  if (grid_product != geometry_.size) {
    throw std::invalid_argument(
        "local stencil setup requires a 4D process grid whose product equals "
        "the MPI size");
  }
  const int64_t global_time =
      static_cast<int64_t>(geometry_.local[3]) * geometry_.grid[3];
  if (global_time % 2 != 0 || (global_time / 2) % geometry_.grid[3] != 0) {
    throw std::invalid_argument(
        "local stencil setup requires grid_t to divide T/2");
  }
  const std::array<int, kDim> fine = {Xf, Yf, Zf, Tf};
  const std::array<int, kDim> coarse = {Xc, Yc, Zc, Tc};
  int required_window = 0;
  for (int dim = 0; dim < kDim; ++dim) {
    const int extent = fine[dim] / coarse[dim];
    if (extent < 1) {
      throw std::invalid_argument(
          "local stencil setup requires positive block extents");
    }
    required_window = std::max(
        required_window, std::min(fine[dim], 3 * extent + 2));
  }
  if (window < required_window) {
    throw std::invalid_argument(
        "local stencil window is too small: need at least " +
        std::to_string(required_window));
  }
  // KUPL_MG_STENCIL_FORCE_DISTRIBUTED=1 routes a single-rank build through the
  // distributed implementation (no ghost layers exist then), which is the
  // reference check for the shared arithmetic and index translation.
  const char *force_text = std::getenv("KUPL_MG_STENCIL_FORCE_DISTRIBUTED");
  const bool force_distributed =
      force_text != nullptr && *force_text != '\0' &&
      std::strcmp(force_text, "0") != 0;
  if (geometry_.size == 1 && !force_distributed) {
    build_local_stencil_serial(
        sitting, hop_nn, hop_diag, null_vectors, gauge, clover_even,
        clover_odd, clover_even_inv, clover_odd_inv, E, e, Xf, Yf, Zf, Tf, Xc,
        Yc, Zc, Tc, window);
    return;
  }
  build_local_stencil_distributed(
      sitting, hop_nn, hop_diag, null_vectors, gauge, clover_even, clover_odd,
      clover_even_inv, clover_odd_inv, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
      window);
}

template <typename Real>
void LatticeSet<Real>::build_local_stencil_distributed(
    void *sitting, void *hop_nn, void *hop_diag, const void *null_vectors,
    const void *gauge, const void *clover_even, const void *clover_odd,
    const void *clover_even_inv, const void *clover_odd_inv, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int window) {
  using C = Complex<Real>;
  (void)clover_even;
  (void)window;
  const std::array<int, kDim> fine = {Xf, Yf, Zf, Tf};
  const std::array<int, kDim> coarse = {Xc, Yc, Zc, Tc};
  std::array<int, kDim> block{};
  std::array<int, kDim> global_coarse{};
  std::array<int, kDim> null_ghost{};
  std::array<int, kDim> gauge_ghost{};
  std::array<int, kDim> clover_ghost{};
  std::array<int, kDim> push_ghost{};
  int64_t block_volume = 1;
  int64_t coarse_count = 1;
  for (int dim = 0; dim < kDim; ++dim) {
    block[dim] = fine[dim] / coarse[dim];
    global_coarse[dim] = coarse[dim] * geometry_.grid[dim];
    const bool distributed = geometry_.grid[dim] > 1;
    if (distributed && fine[dim] < 2) {
      throw std::runtime_error(
          "distributed local stencil needs at least two fine sites along "
          "every distributed dimension");
    }
    null_ghost[dim] =
        distributed ? std::min(kStencilNullGhost, fine[dim]) : 0;
    gauge_ghost[dim] =
        distributed ? std::min(kStencilGaugeGhost, fine[dim]) : 0;
    clover_ghost[dim] =
        distributed ? std::min(kStencilCloverGhost, fine[dim]) : 0;
    push_ghost[dim] = distributed ? kStencilPushGhost : 0;
    block_volume *= block[dim];
    coarse_count *= coarse[dim];
  }
  StencilFrame null_frame;
  null_frame.reset(fine, null_ghost);
  StencilFrame gauge_frame;
  gauge_frame.reset(fine, gauge_ghost);
  StencilFrame clover_frame;
  clover_frame.reset(fine, clover_ghost);
  StencilFrame push_frame;
  push_frame.reset(coarse, push_ghost);

  require_wilson_mode();
  ensure_gauge_halo(static_cast<const C *>(gauge));
  struct StencilBuildFlag {
    StencilBuildFlag() { kupl_stencil_build_active = true; }
    ~StencilBuildFlag() { kupl_stencil_build_active = false; }
  } stencil_build_flag;
  const int parity = target_parity();
  const int other = 1 - parity;
  const int64_t half_sites = geometry_.half_sites;
  const auto *lonv = static_cast<const C *>(null_vectors);
  const auto *odd_term = static_cast<const C *>(clover_odd);
  const std::array<const C *, 2> inverse = {
      static_cast<const C *>(clover_even_inv),
      static_cast<const C *>(clover_odd_inv)};
  auto *sit = static_cast<C *>(sitting);
  auto *hnn = static_cast<C *>(hop_nn);
  auto *hdg = static_cast<C *>(hop_diag);
  const char *stencil_dump_path = std::getenv("KUPL_MG_STENCIL_DUMP");
  int stencil_dump_center = 0;
  int hop_dump_dim = -1;
  int hop_dump_sign = 0;
  if (const char *hop_text = std::getenv("KUPL_MG_STENCIL_DUMP_HOP")) {
    int hop_dim = 0;
    int hop_sign = 0;
    if (std::sscanf(hop_text, "%d,%d", &hop_dim, &hop_sign) == 2) {
      hop_dump_dim = hop_dim;
      hop_dump_sign = hop_sign;
    }
  }
  if (const char *center_text = std::getenv("KUPL_MG_STENCIL_DUMP_CENTER")) {
    stencil_dump_center = std::atoi(center_text);
  }

  const bool stencil_trace = std::getenv("KUPL_MG_STENCIL_TRACE") != nullptr;
  auto trace_clock = std::chrono::steady_clock::now();
  const auto trace_stage = [&](const char *stage) {
    const auto now = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double>(now - trace_clock).count();
    trace_clock = now;
    if (!stencil_trace) {
      return;
    }
    std::fprintf(stderr,
                 "PYQCU::KUPL::MG_TRACE:\n rank=%d/%d stage=%s "
                 "elapsed=%.3f grid=%d,%d,%d,%d ghost=%d,%d,%d,%d\n",
                 geometry_.rank, geometry_.size, stage, elapsed,
                 geometry_.grid[0], geometry_.grid[1], geometry_.grid[2],
                 geometry_.grid[3], null_ghost[0], null_ghost[1],
                 null_ghost[2], null_ghost[3]);
    std::fflush(stderr);
  };
  trace_stage("frames");
  constexpr int gauge_payload = 2 * kGauge * kDim;
  constexpr int clover_payload = kVector * kVector;
  const int null_payload = E * e;
  const int64_t push_slot = static_cast<int64_t>(E) * E;
  const int64_t push_payload = 33 * push_slot;

  // ---- extended gauge links (both parities) ----
  std::vector<C> gauge_ext(
      static_cast<std::size_t>(gauge_frame.sites) * gauge_payload);
  {
    // Four-direction boundary phase: the manual stencil dslash below reads
    // gauge_ext directly instead of going through source_at_delta(), so the
    // sign has to live in the gathered links.  Negative the link U_mu at the
    // global last slice of a phased direction, on the rank that owns that
    // slice.  The halo exchange that follows copies the negated links to the
    // neighbouring ghost cells, so the backward hop from the first slice also
    // sees the sign (it uses U_mu(last)^dagger).
    bool forward_edge[kDim] = {false, false, false, false};
    for (int dim = 0; dim < kDim; ++dim) {
      forward_edge[dim] =
          geometry_.phase_sign(dim) < 0 &&
          geometry_.grid[dim] > 0 &&
          geometry_.coord[dim] == geometry_.grid[dim] - 1;
    }
    const int64_t chunk = omp_chunk<Real>(half_sites);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t site = 0; site < half_sites; ++site) {
      int x = 0;
      int y = 0;
      int z = 0;
      int t2 = 0;
      geometry_.decode_half(site, x, y, z, t2);
      C *destination =
          gauge_ext.data() + gauge_frame.index(x, y, z, t2) * gauge_payload;
      for (int field = 0; field < 2; ++field) {
        // Full time of this (site, field) entry.  The parity-compressed time
        // axis interleaves the two full-time parities, so the global last
        // slice T-1 is exactly one field value at t2 = T/2 - 1.
        const int parity_offset = ((x + y + z) & 1) ^ field;
        const bool t_boundary = t2 == geometry_.local[3] / 2 - 1 &&
                                parity_offset == 1;
        const int coordinate[kDim] = {x, y, z, t2};
        bool link_at_boundary[kDim] = {false, false, false, false};
        for (int direction = 0; direction < kDim; ++direction) {
          link_at_boundary[direction] =
              forward_edge[direction] &&
              (direction == 3
                   ? t_boundary
                   : coordinate[direction] == geometry_.local[direction] - 1);
        }
        for (int row = 0; row < kColor; ++row) {
          for (int column = 0; column < kColor; ++column) {
            for (int direction = 0; direction < kDim; ++direction) {
              const C value =
                  gauge_halo_.source[gauge_index(field, row, column,
                                                 direction, x, y, z, t2)];
              destination[(((field * kColor) + row) * kColor + column) * kDim +
                          direction] =
                  link_at_boundary[direction] ? -value : value;
            }
          }
        }
      }
    }
  }
  trace_stage("gauge-filled");
  stencil_exchange_halo(gauge_frame, geometry_, 8000, gauge_payload,
                        gauge_ext.data(), false);
  trace_stage("gauge-exchanged");

  // ---- extended Clover inverse of the probe (`other`) parity ----
  std::vector<C> clover_ext(
      static_cast<std::size_t>(clover_frame.sites) * clover_payload);
  {
    const C *source = inverse[static_cast<std::size_t>(other)];
    const int64_t chunk = omp_chunk<Real>(half_sites);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t site = 0; site < half_sites; ++site) {
      int x = 0;
      int y = 0;
      int z = 0;
      int t2 = 0;
      geometry_.decode_half(site, x, y, z, t2);
      C *destination =
          clover_ext.data() + clover_frame.index(x, y, z, t2) * clover_payload;
      for (int row = 0; row < kVector; ++row) {
        for (int column = 0; column < kVector; ++column) {
          destination[row * kVector + column] =
              source[(static_cast<int64_t>(row) * kVector + column) *
                         half_sites +
                     site];
        }
      }
    }
  }
  trace_stage("clover-filled");
  stencil_exchange_halo(clover_frame, geometry_, 8100, clover_payload,
                        clover_ext.data(), false);
  trace_stage("clover-exchanged");

  // ---- extended blocked null vectors ----
  std::vector<C> null_ext(
      static_cast<std::size_t>(null_frame.sites) * null_payload);
  {
    int64_t blocked = 0;
    for (int xc = 0; xc < coarse[0]; ++xc) {
      for (int dx = 0; dx < block[0]; ++dx) {
        for (int yc = 0; yc < coarse[1]; ++yc) {
          for (int dy = 0; dy < block[1]; ++dy) {
            for (int zc = 0; zc < coarse[2]; ++zc) {
              for (int dz = 0; dz < block[2]; ++dz) {
                for (int tc = 0; tc < coarse[3]; ++tc) {
                  for (int dt = 0; dt < block[3]; ++dt) {
                    const int x = xc * block[0] + dx;
                    const int y = yc * block[1] + dy;
                    const int z = zc * block[2] + dz;
                    const int t2 = tc * block[3] + dt;
                    C *destination = null_ext.data() +
                                     null_frame.index(x, y, z, t2) *
                                         null_payload;
                    for (int component = 0; component < null_payload;
                         ++component) {
                      destination[component] =
                          lonv[static_cast<int64_t>(component) * half_sites +
                               blocked];
                    }
                    ++blocked;
                  }
                }
              }
            }
          }
        }
      }
    }
    if (blocked != half_sites) {
      throw std::runtime_error("distributed stencil null-vector layout mismatch");
    }
  }
  trace_stage("null-filled");
  stencil_exchange_halo(null_frame, geometry_, 8200, null_payload,
                        null_ext.data(), false);
  trace_stage("null-exchanged");

  // ---- coarse coefficient push buffer (ghost block layer only) ----
  std::vector<C> push(
      static_cast<std::size_t>(push_frame.sites) * push_payload, C(0));

  // ---- stencil column table ----
  struct ColumnSpec {
    int kind = 0; // 0 = sitting, 1 = nearest, 2 = diagonal
    int dim0 = 0;
    int dim1 = 0;
    int sign0 = 0;
    int sign1 = 0;
    int64_t slot = -1;
    int64_t reverse_slot = -1;
    Real scale = Real(1);
  };
  static constexpr int pair_first[6] = {0, 0, 0, 1, 1, 2};
  static constexpr int pair_second[6] = {1, 2, 3, 2, 3, 3};
  std::vector<ColumnSpec> columns;
  columns.reserve(33);
  {
    ColumnSpec sitting_spec;
    sitting_spec.kind = 0;
    columns.push_back(sitting_spec);
  }
  for (int dim = 0; dim < kDim; ++dim) {
    const Real scale = global_coarse[dim] <= 2 ? Real(0.5) : Real(1);
    for (int sign_index = 0; sign_index < 2; ++sign_index) {
      ColumnSpec spec;
      spec.kind = 1;
      spec.dim0 = dim;
      spec.sign0 = sign_index == 0 ? 1 : -1;
      spec.slot = sign_index * kDim + dim;
      spec.reverse_slot = (1 - sign_index) * kDim + dim;
      spec.scale = scale;
      columns.push_back(spec);
    }
  }
  for (int pair = 0; pair < 6; ++pair) {
    const int factors[2] = {global_coarse[pair_first[pair]] <= 2 ? 2 : 1,
                            global_coarse[pair_second[pair]] <= 2 ? 2 : 1};
    const Real scale = Real(1) /
                       static_cast<Real>(factors[0] * factors[1]);
    for (int sign0_index = 0; sign0_index < 2; ++sign0_index) {
      for (int sign1_index = 0; sign1_index < 2; ++sign1_index) {
        ColumnSpec spec;
        spec.kind = 2;
        spec.dim0 = pair_first[pair];
        spec.dim1 = pair_second[pair];
        spec.sign0 = sign0_index == 0 ? 1 : -1;
        spec.sign1 = sign1_index == 0 ? 1 : -1;
        spec.slot = (sign0_index * 2 + sign1_index) * 6 + pair;
        spec.reverse_slot = ((1 - sign0_index) * 2 + (1 - sign1_index)) * 6 +
                            pair;
        spec.scale = scale;
        columns.push_back(spec);
      }
    }
  }

  // ---- per-thread probe work space ----
  const auto env_enabled = [](const char *name) {
    const char *value = std::getenv(name);
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "no") != 0 &&
           std::strcmp(value, "off") != 0;
  };
  const char *parallel_text = std::getenv("KUPL_ENABLE_MG_STENCIL_PARALLEL");
  const bool parallel_stencil =
      parallel_text == nullptr ||
      env_enabled("KUPL_ENABLE_MG_STENCIL_PARALLEL");
  int stencil_threads = parallel_stencil ? omp_get_max_threads() : 1;
  if (const char *text = std::getenv("KUPL_MG_STENCIL_THREADS");
      parallel_stencil && text != nullptr && *text != '\0') {
    char *end = nullptr;
    const long requested = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || requested < 1) {
      throw std::invalid_argument(
          "KUPL_MG_STENCIL_THREADS must be a positive integer");
    }
    stencil_threads = std::min<int>(omp_get_max_threads(), requested);
  }
  std::array<int, kDim> expanded{};
  int64_t expanded_volume = 1;
  for (int dim = 0; dim < kDim; ++dim) {
    // Match the serial window: 3*block+3 fine sites, clamped to the axis.
    // The old block+2 window only covered the centre block's immediate
    // neighbourhood, so every +/-1 coarse point block -- in particular the
    // periodically wrapped one (e.g. centre x=0's -x point block at x=last)
    // -- fell outside it and its second dslash and projection were exactly
    // zero.  That left a whole zero plane in hnn/hdg at block=2.
    expanded[dim] = std::min(fine[dim], 3 * block[dim] + 3);
    expanded_volume *= expanded[dim];
  }
  // Maximum per-centre window volume: a distributed axis uses
  // block + 2*null_ghost, which can exceed the periodic expanded extent when
  // the local fine axis is short (e.g. fine 4, mg 2 -> window 6 vs expanded
  // 4).  Buffers shared across centres must be sized by this maximum.
  std::array<int, kDim> window_max{};
  int64_t window_max_volume = 1;
  for (int dim = 0; dim < kDim; ++dim) {
    window_max[dim] = null_ghost[dim] > 0
                          ? block[dim] + 2 * null_ghost[dim]
                          : expanded[dim];
    window_max_volume *= window_max[dim];
  }
  std::vector<std::vector<C>> even_buffers(
      static_cast<std::size_t>(stencil_threads));
  std::vector<std::vector<C>> schur_buffers(
      static_cast<std::size_t>(stencil_threads));
  std::vector<std::vector<C>> coefficient_buffers(
      static_cast<std::size_t>(stencil_threads));
  // Section 20.4 (logs/v20261210.txt): gauge views of a window site depend
  // only on the site and the `other` parity, never on the probe column.  Cache
  // them once per coarse site instead of rebuilding them for every probe.
  using GaugeViews = std::array<GaugeView<Real>, kDim>;
  std::vector<std::vector<GaugeViews>> probe_forward_gauge_buffers(
      static_cast<std::size_t>(stencil_threads));
  std::vector<std::vector<GaugeViews>> probe_backward_gauge_buffers(
      static_cast<std::size_t>(stencil_threads));
  // The second dslash runs with the target parity at the same sites for every
  // probe column, so its eight gauge views per site are also probe-independent.
  // The visited sites span [base-block, base+2*block) on periodically wrapped
  // axes and [base-2, base+block+2) on distributed axes (see the spec windows
  // below); cache that box once per coarse site.
  // Stage timers (KUPL_MG_PROBE_TIMERS=1): setup / window dslash / second
  // dslash / projection / output writes, accumulated per thread.
  std::vector<double> stage_seconds(
      static_cast<std::size_t>(5 * stencil_threads), 0.0);
  const bool probe_timers = std::getenv("KUPL_MG_PROBE_TIMERS") != nullptr;
  std::vector<std::vector<GaugeViews>> parity_forward_gauge_buffers(
      static_cast<std::size_t>(stencil_threads));
  std::vector<std::vector<GaugeViews>> parity_backward_gauge_buffers(
      static_cast<std::size_t>(stencil_threads));
  // Offsets are relative to the probe block base.  A periodically wrapped axis
  // reaches the blocks at ±1 coarse step, i.e. [base-block, base+2*block); the
  // cache index wraps those deltas modulo the fine extent so a raw coordinate
  // and its wrapped twin share one slot.  A distributed axis stays inside
  // [base-2, base+block+2).
  std::array<int, kDim> parity_box_lower{};
  std::array<int64_t, kDim> parity_box_extent{};
  int64_t parity_box_volume = 1;
  for (int dim = 0; dim < kDim; ++dim) {
    if (null_ghost[dim] == 0) {
      // The tagged window reaches one fine site beyond the +/-1 coarse
      // neighbourhood on both sides (the required window is 3*block + 2),
      // and parity_box_slot wraps out-of-box offsets modulo the fine
      // extent.  A 3*block box is only safe when that wrapped offset
      // happens to land back inside the box (block=4/fine=8 does); at
      // block=2 it spills past the slot range and the boundary coarse
      // sites get wrong gauge views (Galerkin 4.9e-2 at 8x8x8x16/mg2).
      parity_box_lower[dim] = -(block[dim] + 1);
      parity_box_extent[dim] = 3 * block[dim] + 2;
    } else {
      parity_box_lower[dim] = -2;
      parity_box_extent[dim] = block[dim] + 4;
    }
    parity_box_volume *= parity_box_extent[dim];
  }
  for (int thread = 0; thread < stencil_threads; ++thread) {
    even_buffers[static_cast<std::size_t>(thread)].resize(
        static_cast<std::size_t>(window_max_volume) * e);
    schur_buffers[static_cast<std::size_t>(thread)].resize(
        static_cast<std::size_t>(block_volume) * e);
    coefficient_buffers[static_cast<std::size_t>(thread)].resize(
        static_cast<std::size_t>(E));
    probe_forward_gauge_buffers[static_cast<std::size_t>(thread)].resize(
        static_cast<std::size_t>(window_max_volume));
    probe_backward_gauge_buffers[static_cast<std::size_t>(thread)].resize(
        static_cast<std::size_t>(window_max_volume));
    parity_forward_gauge_buffers[static_cast<std::size_t>(thread)].resize(
        static_cast<std::size_t>(parity_box_volume));
    parity_backward_gauge_buffers[static_cast<std::size_t>(thread)].resize(
        static_cast<std::size_t>(parity_box_volume));
  }
  const Real kappa2 = kappa() * kappa();

  const auto progress = std::getenv("PYQCU_MG_BUILD_PROGRESS") != nullptr;
  // Section 20.4 A/B switch: unset/0 keeps the cached gauge views (default),
  // 1 restores the historical per-probe gauge_view rebuild inside dslash_at
  // so both paths can be timed on the same node in one allocation.
  const bool gauge_cache_off = []() {
    const char *value = std::getenv("PYQCU_MG_GAUGE_CACHE_OFF");
    return value != nullptr && std::atoi(value) != 0;
  }();
  // The second dslash's parity-box gauge cache is opt-in: the 2026-12-10 A/B
  // (job 2487533) measured it 5.6% SLOWER than rebuilding the views per site
  // (stencil 114.4 s vs 108.3 s on the same node) because the box covers
  // (block+4)^4 sites per coarse site while the spec windows visit far fewer.
  const bool parity_cache_on = []() {
    const char *value = std::getenv("PYQCU_MG_PARITY_CACHE");
    return value != nullptr && std::atoi(value) != 0;
  }();
  const auto progress_start = std::chrono::steady_clock::now();
  const int64_t progress_step = std::max<int64_t>(1, coarse_count / 20);
  std::atomic<int64_t> next_progress{0};
  std::atomic<int64_t> completed{0};

  trace_stage("probe-start");
  #pragma omp parallel for schedule(dynamic, 1) num_threads(stencil_threads)
  for (int64_t center = 0; center < coarse_count; ++center) {
    const int thread = omp_get_thread_num();
    double *stage = &stage_seconds[static_cast<std::size_t>(5 * thread)];
    C *even = even_buffers[static_cast<std::size_t>(thread)].data();
    C *schur = schur_buffers[static_cast<std::size_t>(thread)].data();
    C zero_vector[kVector];
    for (int component = 0; component < kVector; ++component) {
      zero_vector[component] = C(0);
    }
    std::array<int, kDim> mc{};
    decode_coarse_site(center, coarse, mc[0], mc[1], mc[2], mc[3]);
    std::array<int, kDim> base{};
    for (int dim = 0; dim < kDim; ++dim) {
      base[dim] = mc[dim] * block[dim];
    }
    // Raw (possibly negative) start of the even window: the centre block
    // plus the +/-1 coarse neighbourhood and the dslash padding, mirroring
    // the serial builder's low_padding (2 spatial, 1 parity-compressed
    // time).  The frames wrap raw coordinates, so the window is periodic.
    std::array<int, kDim> window_start{};
    std::array<int, kDim> window_extent{};
    for (int dim = 0; dim < kDim; ++dim) {
      const int low_padding = dim == 3 ? 1 : 2;
      int start = base[dim] - block[dim] - low_padding;
      int extent = expanded[dim];
      if (null_ghost[dim] > 0) {
        // Distributed axis: the probe block plus its one-hop support needs
        // the null ghost layers on both sides.  The periodic formula shifts
        // the window by block+low_padding and caps its length at fine[dim],
        // which misses the probe block or collapses to zero when fine[dim]
        // is small.  [base - ghost, base + block + ghost) always lies inside
        // the frame's raw range [-ghost, fine + ghost) and covers the probe
        // block plus the ghost depth on both sides.
        start = base[dim] - null_ghost[dim];
        extent = block[dim] + 2 * null_ghost[dim];
      }
      window_start[dim] = start;
      window_extent[dim] = extent;
    }
    const auto inside_probe_block = [&](int x, int y, int z, int t2) {
      const int coordinate[kDim] = {x, y, z, t2};
      for (int dim = 0; dim < kDim; ++dim) {
        int value = coordinate[dim];
        if (null_ghost[dim] == 0) {
          value = stencil_mod(value, fine[dim]);
        }
        if (value < base[dim] || value >= base[dim] + block[dim]) {
          return false;
        }
      }
      return true;
    };
    const auto gauge_view = [&](const std::array<int, kDim> &point, int field,
                                int direction,
                                const std::array<int, kDim> &delta) {
      const int full_t = 2 * point[3] +
                         (((point[0] + point[1] + point[2]) & 1) ^ field);
      const int fx = point[0] + delta[0];
      const int fy = point[1] + delta[1];
      const int fz = point[2] + delta[2];
      const int ft = full_t + delta[3];
      const int moved_field = (fx + fy + fz + ft) & 1;
      const int moved_t2 = stencil_floor_half(ft);
      const int64_t site = gauge_frame.index(fx, fy, fz, moved_t2);
      return GaugeView<Real>{
          gauge_ext.data() + site * gauge_payload +
              moved_field * (kGauge * kDim) + direction,
          kDim};
    };
    std::array<int, kDim> unit{};
    const auto dslash_at =
        [&](const std::array<int, kDim> &point, int field,
            const auto &forward_source, const auto &backward_source,
            C result[kVector]) {
          VectorView<Real> forward[kDim];
          VectorView<Real> backward[kDim];
          GaugeView<Real> forward_gauge[kDim];
          GaugeView<Real> backward_gauge[kDim];
          for (int dim = 0; dim < kDim; ++dim) {
            std::array<int, kDim> plus = point;
            std::array<int, kDim> minus = point;
            std::array<int, kDim> delta{};
            if (dim == 3) {
              // Parity-compressed time: a dslash hop is one step in FULL
              // time, so the neighbour's compressed coordinate depends on
              // this site's full-time parity.  A naive +-1 on t2 is a
              // two-step hop for half of the sites (measured: the 62%
              // even-field difference against the serial builder).
              // Keep the raw compressed coordinate: on a time-distributed
              // grid full_t +- 1 outside [0, 2*Tf) lands on -1 or Tf, which
              // the frame maps to the time ghost layer (exchanged from the
              // neighbouring rank).  Wrapping locally here silently read the
              // wrong time slice on grid_t > 1 (D2: hnn/hdg 0.73-0.91 off).
              // On grid_t == 1 StencilFrame::index wraps -1/Tf modulo Tf, so
              // the non-distributed result is unchanged.
              const int full_t =
                  2 * point[3] +
                  (((point[0] + point[1] + point[2]) & 1) ^ field);
              plus[3] = stencil_floor_half(full_t + 1);
              minus[3] = stencil_floor_half(full_t - 1);
            } else {
              plus[dim] += 1;
              minus[dim] -= 1;
            }
            delta[dim] = -1;
            forward[dim] = forward_source(plus);
            backward[dim] = backward_source(minus);
            forward_gauge[dim] = gauge_view(point, field, dim, unit);
            backward_gauge[dim] = gauge_view(point, field, dim, delta);
          }
          for (int component = 0; component < kVector; ++component) {
            result[component] = C(0);
          }
          stencil_accumulate_direction<Real, 0>(forward[0], forward_gauge[0],
                                               backward[0], backward_gauge[0],
                                               result);
          stencil_accumulate_direction<Real, 1>(forward[1], forward_gauge[1],
                                               backward[1], backward_gauge[1],
                                               result);
          stencil_accumulate_direction<Real, 2>(forward[2], forward_gauge[2],
                                               backward[2], backward_gauge[2],
                                               result);
          stencil_accumulate_direction<Real, 3>(forward[3], forward_gauge[3],
                                               backward[3], backward_gauge[3],
                                               result);
        };
    const auto apply_matrix = [&](const C *matrix, const C input[kVector],
                                  C output[kVector]) {
      for (int row = 0; row < kVector; ++row) {
        C sum(0);
        for (int column = 0; column < kVector; ++column) {
          sum += matrix[row * kVector + column] * input[column];
        }
        output[row] = sum;
      }
    };

    const auto stage_begin = std::chrono::steady_clock::now();
    GaugeViews *probe_forward_gauge =
        probe_forward_gauge_buffers[static_cast<std::size_t>(thread)].data();
    GaugeViews *probe_backward_gauge =
        probe_backward_gauge_buffers[static_cast<std::size_t>(thread)].data();
    for (int a = 0; a < window_extent[0] && !gauge_cache_off; ++a) {
      for (int b = 0; b < window_extent[1]; ++b) {
        for (int c = 0; c < window_extent[2]; ++c) {
          for (int d = 0; d < window_extent[3]; ++d) {
            std::array<int, kDim> point = {
                window_start[0] + a, window_start[1] + b,
                window_start[2] + c, window_start[3] + d};
            const int64_t box =
                ((static_cast<int64_t>(a) * window_extent[1] + b) *
                     window_extent[2] +
                 c) *
                    window_extent[3] +
                d;
            GaugeViews &forward = probe_forward_gauge[box];
            GaugeViews &backward = probe_backward_gauge[box];
            for (int dim = 0; dim < kDim; ++dim) {
              std::array<int, kDim> delta{};
              delta[dim] = -1;
              forward[dim] = gauge_view(point, other, dim, unit);
              backward[dim] = gauge_view(point, other, dim, delta);
            }
          }
        }
      }
    }
    const auto dslash_core =
        [&](const std::array<int, kDim> &point,
            const GaugeViews &forward_gauge,
            const GaugeViews &backward_gauge, int field,
            const auto &forward_source, const auto &backward_source,
            C result[kVector]) {
          VectorView<Real> forward[kDim];
          VectorView<Real> backward[kDim];
          for (int dim = 0; dim < kDim; ++dim) {
            std::array<int, kDim> plus = point;
            std::array<int, kDim> minus = point;
            if (dim == 3) {
              // Same full-time hop as dslash_at (parity-compressed time):
              // raw compressed coordinate, -1/Tf address the time ghost
              // layer on a time-distributed grid, modulo wrap on grid_t==1.
              const int full_t =
                  2 * point[3] +
                  (((point[0] + point[1] + point[2]) & 1) ^ field);
              plus[3] = stencil_floor_half(full_t + 1);
              minus[3] = stencil_floor_half(full_t - 1);
            } else {
              plus[dim] += 1;
              minus[dim] -= 1;
            }
            forward[dim] = forward_source(plus);
            backward[dim] = backward_source(minus);
          }
          for (int component = 0; component < kVector; ++component) {
            result[component] = C(0);
          }
          stencil_accumulate_direction<Real, 0>(
              forward[0], forward_gauge[0], backward[0], backward_gauge[0],
              result);
          stencil_accumulate_direction<Real, 1>(
              forward[1], forward_gauge[1], backward[1], backward_gauge[1],
              result);
          stencil_accumulate_direction<Real, 2>(
              forward[2], forward_gauge[2], backward[2], backward_gauge[2],
              result);
          stencil_accumulate_direction<Real, 3>(
              forward[3], forward_gauge[3], backward[3], backward_gauge[3],
              result);
        };
    const auto dslash_with_gauges =
        [&](const std::array<int, kDim> &point, int64_t box,
            const auto &forward_source, const auto &backward_source,
            C result[kVector]) {
          dslash_core(point, probe_forward_gauge[box],
                      probe_backward_gauge[box], other, forward_source,
                      backward_source, result);
        };
    GaugeViews *parity_forward_gauge =
        parity_forward_gauge_buffers[static_cast<std::size_t>(thread)].data();
    GaugeViews *parity_backward_gauge =
        parity_backward_gauge_buffers[static_cast<std::size_t>(thread)].data();
    if (parity_cache_on) {
      for (int64_t slot = 0; slot < parity_box_volume; ++slot) {
        int64_t rest = slot;
        std::array<int, kDim> deltas{};
        for (int dim = kDim - 1; dim >= 0; --dim) {
          deltas[dim] = static_cast<int>(rest % parity_box_extent[dim]);
          rest /= parity_box_extent[dim];
        }
        std::array<int, kDim> point{};
        for (int dim = 0; dim < kDim; ++dim) {
          point[dim] = base[dim] + parity_box_lower[dim] + deltas[dim];
        }
        GaugeViews &forward = parity_forward_gauge[slot];
        GaugeViews &backward = parity_backward_gauge[slot];
        for (int dim = 0; dim < kDim; ++dim) {
          std::array<int, kDim> delta{};
          delta[dim] = -1;
          forward[dim] = gauge_view(point, parity, dim, unit);
          backward[dim] = gauge_view(point, parity, dim, delta);
        }
      }
    }
    const auto parity_box_slot = [&](const std::array<int, kDim> &site) {
      int64_t slot = 0;
      for (int dim = 0; dim < kDim; ++dim) {
        int64_t offset = static_cast<int64_t>(site[dim]) - base[dim] -
                         parity_box_lower[dim];
        if (null_ghost[dim] == 0) {
          offset = stencil_mod(static_cast<int>(offset), fine[dim]);
        }
        slot = slot * parity_box_extent[dim] + offset;
      }
      return slot;
    };
    stage[0] += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - stage_begin).count();
    for (int probe = 0; probe < E; ++probe) {
      const auto probe_source = [&](const std::array<int, kDim> &point) {
        if (!inside_probe_block(point[0], point[1], point[2], point[3])) {
          return VectorView<Real>{zero_vector, 1};
        }
        const int64_t site =
            null_frame.index(point[0], point[1], point[2], point[3]);
        return VectorView<Real>{
            null_ext.data() + site * null_payload + probe * e, 1};
      };
      const auto window_begin = std::chrono::steady_clock::now();
      // even = clover_inv[other] * D(probe) on the compact support of the
      // probe, i.e. the probe block plus one hop (the single-rank builder
      // computes exactly these sites through its sparse target list).
      for (int a = 0; a < window_extent[0]; ++a) {
        for (int b = 0; b < window_extent[1]; ++b) {
          for (int c = 0; c < window_extent[2]; ++c) {
            for (int d = 0; d < window_extent[3]; ++d) {
              std::array<int, kDim> point = {
                  window_start[0] + a, window_start[1] + b,
                  window_start[2] + c, window_start[3] + d};
              // The dslash's parity/time arithmetic needs in-range
              // coordinates: a raw negative compressed t2 (e.g. -3) would
              // compute 2*t2 + parity and hop to nonsense sites.  Wrap the
              // periodic axes before the dslash; the frames wrap as well.
              for (int dim = 0; dim < kDim; ++dim) {
                if (null_ghost[dim] == 0) {
                  point[dim] = stencil_mod(point[dim], fine[dim]);
                }
              }
              const int64_t box =
                  ((static_cast<int64_t>(a) * window_extent[1] + b) *
                       window_extent[2] +
                   c) *
                      window_extent[3] +
                  d;
              C result[kVector];
              if (gauge_cache_off) {
                dslash_at(point, other, probe_source, probe_source, result);
              } else {
                dslash_with_gauges(point, box, probe_source, probe_source,
                                   result);
              }
              const C *matrix =
                  clover_ext.data() +
                  clover_frame.index(point[0], point[1], point[2], point[3]) *
                      clover_payload;
              apply_matrix(matrix, result, even + box * e);
            }
          }
        }
      }
      stage[1] += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - window_begin).count();
      const auto second_begin = std::chrono::steady_clock::now();
      const auto even_source = [&](const std::array<int, kDim> &point) {
        std::array<int, kDim> offset{};
        for (int dim = 0; dim < kDim; ++dim) {
          int raw = point[dim];
          if (null_ghost[dim] == 0) {
            // Periodic axis: move the raw coordinate into the window's raw
            // range, so a wrapped point block (e.g. x = -1) maps onto the
            // same slot as its in-range twin.
            while (raw < window_start[dim]) raw += fine[dim];
            while (raw >= window_start[dim] + expanded[dim]) raw -= fine[dim];
          }
          offset[dim] = raw - window_start[dim];
          if (offset[dim] < 0 || offset[dim] >= window_extent[dim]) {
            return VectorView<Real>{zero_vector, 1};
          }
        }
        const int64_t box =
            ((static_cast<int64_t>(offset[0]) * window_extent[1] + offset[1]) *
                 window_extent[2] +
             offset[2]) *
                window_extent[3] +
            offset[3];
        return VectorView<Real>{even + box * e, 1};
      };
      for (const ColumnSpec &spec : columns) {
        std::array<int, kDim> point = mc;
        if (spec.kind == 1) {
          point[spec.dim0] += spec.sign0;
        } else if (spec.kind == 2) {
          point[spec.dim0] += spec.sign0;
          point[spec.dim1] += spec.sign1;
        }
        std::array<int, kDim> point_coarse{};
        std::array<int, kDim> point_base{};
        bool point_local = true;
        for (int dim = 0; dim < kDim; ++dim) {
          int value = point[dim];
          if (null_ghost[dim] == 0) {
            value = stencil_mod(value, coarse[dim]);
          } else if (value < 0 || value >= coarse[dim]) {
            point_local = false;
          }
          point_coarse[dim] = value;
          point_base[dim] = value * block[dim];
        }
        std::array<int, kDim> low{};
        std::array<int, kDim> high{};
        for (int dim = 0; dim < kDim; ++dim) {
          if (null_ghost[dim] == 0) {
            // Periodically wrapped axis: the point block can be adjacent to
            // the probe block through the wrap, so keep the full block.
            low[dim] = point_base[dim];
            high[dim] = point_base[dim] + block[dim];
          } else {
            // The second dslash only reaches two sites beyond the probe block,
            // so every other site of the point block contributes an exact zero
            // to the projection and is skipped.
            low[dim] = std::max(point_base[dim], base[dim] - 2);
            high[dim] = std::min(point_base[dim] + block[dim],
                                 base[dim] + block[dim] + 2);
          }
        }
        int64_t cursor = 0;
        for (int x = low[0]; x < high[0]; ++x) {
          for (int y = low[1]; y < high[1]; ++y) {
            for (int z = low[2]; z < high[2]; ++z) {
              for (int t = low[3]; t < high[3]; ++t) {
                std::array<int, kDim> site = {x, y, z, t};
                C result[kVector];
                if (parity_cache_on) {
                  const int64_t slot = parity_box_slot(site);
                  dslash_core(site, parity_forward_gauge[slot],
                              parity_backward_gauge[slot], parity,
                              even_source, even_source, result);
                } else {
                  dslash_at(site, parity, even_source, even_source, result);
                }
                C onsite[kVector];
                if (inside_probe_block(x, y, z, t)) {
                  int sx = x;
                  int sy = y;
                  int sz = z;
                  int st = t;
                  for (int dim = 0; dim < kDim; ++dim) {
                    if (null_ghost[dim] != 0) {
                      continue;
                    }
                    int &slot = dim == 0 ? sx : (dim == 1 ? sy
                                             : dim == 2   ? sz
                                                          : st);
                    slot = stencil_mod(slot, fine[dim]);
                  }
                  const int64_t local_site = site_linear(sx, sy, sz, st);
                  const C *matrix = odd_term + local_site;
                  C source_vector[kVector];
                  const int64_t probe_site =
                      null_frame.index(x, y, z, t) * null_payload + probe * e;
                  for (int component = 0; component < kVector; ++component) {
                    source_vector[component] =
                        null_ext[probe_site + component];
                  }
                  for (int row = 0; row < kVector; ++row) {
                    C sum(0);
                    for (int column = 0; column < kVector; ++column) {
                      sum += matrix[(static_cast<int64_t>(row) * kVector +
                                     column) *
                                        half_sites] *
                             source_vector[column];
                    }
                    onsite[row] = sum;
                  }
                } else {
                  for (int component = 0; component < kVector; ++component) {
                    onsite[component] = C(0);
                  }
                }
                for (int component = 0; component < kVector; ++component) {
                  schur[cursor * e + component] =
                      onsite[component] - kappa2 * result[component];
                }
                ++cursor;
              }
            }
          }
        }
        stage[2] += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - second_begin).count();
        const auto projection_begin = std::chrono::steady_clock::now();
        // Projection onto the point block's null-vector columns.
        C *coefficient = coefficient_buffers[static_cast<std::size_t>(thread)].data();
        for (int out = 0; out < E; ++out) {
          C sum(0);
          int64_t slot_index = 0;
          for (int x = low[0]; x < high[0]; ++x) {
            for (int y = low[1]; y < high[1]; ++y) {
              for (int z = low[2]; z < high[2]; ++z) {
                for (int t = low[3]; t < high[3]; ++t) {
                  const C *projector =
                      null_ext.data() +
                      null_frame.index(x, y, z, t) * null_payload + out * e;
                  for (int component = 0; component < e; ++component) {
                    const C &value = schur[slot_index * e + component];
                    const C &project = projector[component];
                    sum += C(project.real() * value.real() +
                                 project.imag() * value.imag(),
                             project.real() * value.imag() -
                                 project.imag() * value.real());
                  }
                  ++slot_index;
                }
              }
            }
          }
          coefficient[out] = sum;
        }
        stage[3] += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - projection_begin).count();
        const auto write_begin = std::chrono::steady_clock::now();
        if (spec.kind == 0) {
          for (int out = 0; out < E; ++out) {
            sit[(static_cast<int64_t>(out) * E + probe) * coarse_count +
                center] = coefficient[out];
          }
          if (stencil_dump_path != nullptr && *stencil_dump_path != '\0' &&
              center == stencil_dump_center && probe == 0) {
            char dump_name[512];
            std::snprintf(dump_name, sizeof(dump_name), "%s.dist",
                          stencil_dump_path);
            FILE *handle = std::fopen(dump_name, "w");
            if (handle != nullptr) {
              for (int out = 0; out < E; ++out) {
                std::fprintf(handle, "c %d %.17g %.17g\n", out,
                             static_cast<double>(coefficient[out].real()),
                             static_cast<double>(coefficient[out].imag()));
              }
              int64_t dump_slot = 0;
              for (int x = low[0]; x < high[0]; ++x) {
                for (int y = low[1]; y < high[1]; ++y) {
                  for (int z = low[2]; z < high[2]; ++z) {
                    for (int t = low[3]; t < high[3]; ++t) {
                      for (int component = 0; component < e; ++component) {
                        const C &value = schur[dump_slot * e + component];
                        std::fprintf(handle, "s %lld %d %.17g %.17g\n",
                                     static_cast<long long>(dump_slot),
                                     component,
                                     static_cast<double>(value.real()),
                                     static_cast<double>(value.imag()));
                      }
                      ++dump_slot;
                    }
                  }
                }
              }
              dump_slot = 0;
              for (int x = 0; x < block[0]; ++x) {
                for (int y = 0; y < block[1]; ++y) {
                  for (int z = 0; z < block[2]; ++z) {
                    for (int t = 0; t < block[3]; ++t) {
                      const std::array<int, kDim> point = {
                          base[0] + x, base[1] + y, base[2] + z, base[3] + t};
                      const auto source_view = probe_source(point);
                      for (int component = 0; component < e; ++component) {
                        const C value = source_view[component];
                        std::fprintf(handle, "p %lld %d %.17g %.17g\n",
                                     static_cast<long long>(dump_slot),
                                     component,
                                     static_cast<double>(value.real()),
                                     static_cast<double>(value.imag()));
                      }
                      const auto view = even_source(point);
                      for (int component = 0; component < e; ++component) {
                        const C value = view[component];
                        std::fprintf(handle, "e %lld %d %.17g %.17g\n",
                                     static_cast<long long>(dump_slot),
                                     component,
                                     static_cast<double>(value.real()),
                                     static_cast<double>(value.imag()));
                      }
                      ++dump_slot;
                    }
                  }
                }
              }
              if (center == stencil_dump_center && probe == 0) {
                const std::array<int, kDim> gpoint = {
                    base[0], base[1], base[2], base[3]};
                const GaugeView<Real> gview =
                    gauge_view(gpoint, other, 0, unit);
                for (int row = 0; row < kColor; ++row) {
                  for (int column = 0; column < kColor; ++column) {
                    const C &value =
                        gview.data[(static_cast<int64_t>(row) * kColor +
                                    column) * gview.matrix_stride];
                    std::fprintf(handle, "g %d %d %.17g %.17g\n", row,
                                 column, static_cast<double>(value.real()),
                                 static_cast<double>(value.imag()));
                  }
                }
                const std::array<int, kDim> qpoint = {
                    base[0] + 1, base[1] + 1, base[2], base[3]};
                for (int dim = 0; dim < kDim; ++dim) {
                  for (int sign_index = 0; sign_index < 2; ++sign_index) {
                    const int sign = sign_index == 0 ? 1 : -1;
                    std::array<int, kDim> qn = qpoint;
                    if (dim == 3) {
                      // Same full-time hop as dslash_at.
                      const int full_t =
                          2 * qpoint[3] +
                          (((qpoint[0] + qpoint[1] + qpoint[2]) & 1) ^ other);
                      const int local_t = 2 * Tf;
                      int moved = full_t + sign;
                      if (moved >= local_t) moved -= local_t;
                      if (moved < 0) moved += local_t;
                      qn[3] = moved / 2;
                    } else {
                      qn[dim] += sign;
                    }
                    const VectorView<Real> view = probe_source(qn);
                    for (int component = 0; component < e; ++component) {
                      const C value = view[component];
                      std::fprintf(handle, "q %d %d %d %.17g %.17g\n", dim,
                                   sign, component,
                                   static_cast<double>(value.real()),
                                   static_cast<double>(value.imag()));
                    }
                  }
                }
              }
              std::fclose(handle);
            }
          }
        } else if (point_local) {
          const int64_t row =
              ((static_cast<int64_t>(point_coarse[0]) * coarse[1] +
                point_coarse[1]) *
                   coarse[2] +
               point_coarse[2]) *
                  coarse[3] +
              point_coarse[3];
          C *destination = spec.kind == 1 ? hnn : hdg;
          for (int out = 0; out < E; ++out) {
            // The coefficient belongs to M[point, center]; the coarse kernel
            // reads in[row + shift(slot)], so row=point needs the reverse
            // displacement (center - point = -sign0).  The remote push path
            // already stores/reads with reverse_slot for the same reason.
            destination[((spec.reverse_slot * E + out) * E + probe) *
                            coarse_count +
                        row] = spec.scale * coefficient[out];
          }
        } else {
          // Mailbox coordinate: the consumer looks up the remote entry at its
          // column coordinate rc + spec.  On an axis where the row point is
          // local to this producer rank (including every periodic axis), the
          // push frame index is copied unchanged on that axis, and the column
          // coordinate the consumer wants is this rank's centre mc (modulo the
          // coarse extent on periodic axes).  On a crossing distributed axis,
          // keep the producer's row point ghost: the ghost-to-ghost exchange
          // maps it to the consumer's opposite (column) ghost slot.
          std::array<int, kDim> push_point = point;
          for (int dim = 0; dim < kDim; ++dim) {
            if (null_ghost[dim] == 0 ||
                (point[dim] >= 0 && point[dim] < coarse[dim])) {
              push_point[dim] = mc[dim];
            }
          }
          const int64_t block_index =
              push_frame.index(push_point[0], push_point[1], push_point[2],
                               push_point[3]);
          // Push slots are a combined namespace: nearest (0..7) then diagonal
          // (8..31), matching the 33-slot push_payload.  reverse_slot alone
          // overlaps for diagonal pairs because both use 0-based pair slots.
          const int64_t push_index =
              (spec.kind == 2 ? 8 : 0) + spec.reverse_slot;
          C *destination = push.data() + block_index * push_payload +
                           push_index * push_slot;
          for (int out = 0; out < E; ++out) {
            destination[out * E + probe] = spec.scale * coefficient[out];
          }

        }
        if (spec.kind == 1 && stencil_dump_path != nullptr &&
            *stencil_dump_path != '\0' &&
            center == stencil_dump_center && probe == 0) {
          char dump_name[512];
          std::snprintf(dump_name, sizeof(dump_name), "%s.dist",
                        stencil_dump_path);
          FILE *handle = std::fopen(dump_name, "a");
          if (handle != nullptr) {
            for (int out = 0; out < E; ++out) {
              std::fprintf(handle, "h %d %d %d %.17g %.17g\n", spec.dim0,
                           spec.sign0, out,
                           static_cast<double>(coefficient[out].real()),
                           static_cast<double>(coefficient[out].imag()));
            }
            if (spec.dim0 == hop_dump_dim && spec.sign0 == hop_dump_sign) {
              int64_t dump_slot = 0;
              for (int x = low[0]; x < high[0]; ++x) {
                for (int y = low[1]; y < high[1]; ++y) {
                  for (int z = low[2]; z < high[2]; ++z) {
                    for (int t = low[3]; t < high[3]; ++t) {
                      for (int component = 0; component < e; ++component) {
                        const C &value = schur[dump_slot * e + component];
                        std::fprintf(handle, "S %lld %d %.17g %.17g\n",
                                     static_cast<long long>(dump_slot),
                                     component,
                                     static_cast<double>(value.real()),
                                     static_cast<double>(value.imag()));
                      }
                      const auto even_view = even_source(
                          std::array<int, kDim>{x, y, z, t});
                      for (int component = 0; component < e; ++component) {
                        const C value = even_view[component];
                        std::fprintf(handle, "E %lld %d %.17g %.17g\n",
                                     static_cast<long long>(dump_slot),
                                     component,
                                     static_cast<double>(value.real()),
                                     static_cast<double>(value.imag()));
                      }
                      ++dump_slot;
                    }
                  }
                }
              }
            }
            std::fclose(handle);
          }
        }
        stage[4] += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - write_begin).count();
      }
    }
    if (progress) {
      const int64_t done =
          completed.fetch_add(1, std::memory_order_relaxed) + 1;
      int64_t observed = next_progress.load(std::memory_order_relaxed);
      while (done >= observed) {
        const int64_t next = std::min(coarse_count, done + progress_step);
        if (next_progress.compare_exchange_weak(observed, next,
                                                std::memory_order_relaxed)) {
          const double elapsed = std::chrono::duration<double>(
              std::chrono::steady_clock::now() - progress_start).count();
          #pragma omp critical(kupl_mg_build_progress)
          {
            std::fprintf(
                stderr,
                "PYQCU::KUPL::MG_BUILD:\n "
                "stencil coarse=%lld/%lld elapsed=%.3fs ghost=%d/%d/%d "
                "grid=%d,%d,%d,%d\n",
                static_cast<long long>(done),
                static_cast<long long>(coarse_count), elapsed,
                kStencilNullGhost, kStencilGaugeGhost, kStencilCloverGhost,
                geometry_.grid[0], geometry_.grid[1], geometry_.grid[2],
                geometry_.grid[3]);
            std::fflush(stderr);
          }
          break;
        }
      }
    }
  }

  if (probe_timers && geometry_.rank == 0) {
    std::array<double, 5> totals{};
    for (int th = 0; th < stencil_threads; ++th) {
      for (int st = 0; st < 5; ++st) {
        totals[static_cast<std::size_t>(st)] +=
            stage_seconds[static_cast<std::size_t>(5 * th + st)];
      }
    }
    std::fprintf(
        stderr,
        "PYQCU::KUPL::MG_PROBE_TIMERS:\n setup=%.2f window=%.2f "
        "second=%.2f projection=%.2f write=%.2f thread_seconds\n",
        totals[0], totals[1], totals[2], totals[3], totals[4]);
    std::fflush(stderr);
  }

  // ---- deliver the coefficients of neighbour rows ----
  trace_stage("probe-done");
  stencil_exchange_halo(push_frame, geometry_, 8300,
                        static_cast<int>(push_payload), push.data(), true);
  trace_stage("push-exchanged");
  {
    const int64_t chunk = omp_chunk<Real>(coarse_count);
#pragma omp parallel for schedule(static, chunk) num_threads(stencil_threads)
    for (int64_t row = 0; row < coarse_count; ++row) {
      std::array<int, kDim> rc{};
      decode_coarse_site(row, coarse, rc[0], rc[1], rc[2], rc[3]);
      for (const ColumnSpec &spec : columns) {
        if (spec.kind == 0) {
          continue;
        }
        std::array<int, kDim> point = rc;
        if (spec.kind == 1) {
          point[spec.dim0] += spec.sign0;
        } else {
          point[spec.dim0] += spec.sign0;
          point[spec.dim1] += spec.sign1;
        }
        bool local = true;
        for (int dim = 0; dim < kDim; ++dim) {
          if (null_ghost[dim] != 0 &&
              (point[dim] < 0 || point[dim] >= coarse[dim])) {
            local = false;
          }
        }
        if (local) {
          continue;
        }
        const int64_t block_index =
            push_frame.index(point[0], point[1], point[2], point[3]);
        // The producing centre stored the coefficient under its own
        // reverse_slot (the displacement from the point back to the row).
        // This consumer row's column points in the opposite direction, and
        // slot(-s) is exactly the producer's reverse_slot(s), so the consumer
        // reads spec.slot here (diagonal slots offset past nearest).
        const int64_t push_index = (spec.kind == 2 ? 8 : 0) + spec.slot;
        const C *source = push.data() + block_index * push_payload +
                          push_index * push_slot;
        C *destination = spec.kind == 1 ? hnn : hdg;
        for (int out = 0; out < E; ++out) {
          for (int in = 0; in < E; ++in) {
            destination[((spec.slot * E + out) * E + in) * coarse_count +
                        row] = source[out * E + in];
          }
        }

      }
    }
  }
  trace_stage("placed");
}

template class LatticeSet<float>;
template class LatticeSet<double>;

} // namespace kupl::qcu
