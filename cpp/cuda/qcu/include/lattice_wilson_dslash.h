#ifndef _LATTICE_WILSON_DSLASH_H
#define _LATTICE_WILSON_DSLASH_H
#include <cstdlib>
#include <stdexcept>
#include "./lattice_mpi.h"
#include "./lattice_set.h"
#include "./wilson_dslash.h"
namespace qcu {
namespace dslash_detail {
// Per-thread cached timing-free events used to overlap the multi-rank halo
// staging copies with the interior dslash kernel (2026-12-16).  Events are
// created lazily on the current device and reused across calls.
inline cudaEvent_t dslash_event(int slot) {
  struct Cache {
    cudaEvent_t ev[3] = {nullptr, nullptr, nullptr};
    int device = -1;
  };
  static thread_local Cache cache;
  int dev = 0;
  cudaGetDevice(&dev);
  if (cache.device != dev) {
    for (int i = 0; i < 3; ++i) {
      if (cache.ev[i] != nullptr) cudaEventDestroy(cache.ev[i]);
      cache.ev[i] = nullptr;
    }
    for (int i = 0; i < 3; ++i)
      cudaEventCreateWithFlags(&cache.ev[i], cudaEventDisableTiming);
    cache.device = dev;
  }
  return cache.ev[slot];
}
} // namespace dslash_detail
// ALGORITHM-NOTE (2026-12-18): LatticeWilsonDslash is the Wilson dslash dispatch
// wrapper (with optional Clover/A_ee^{-1} fusion and four-direction boundary
// phase):
//   * `run/run_eo/run_oe/run_eo_dag/run_oe_dag` select hop direction and dagger
//     through 5 device_params sets (even/odd x dag/no_dag); `run_eo(oe)` computes
//     D_eo/D_oe, including the κ factor and phase signs (`dagger_val = ±1`).
//   * `run_mpi` has two paths:
//       - single rank (or `_WILSON_AND_LAPLACIAN_TEST_SINGLE_IN_MULTI_`):
//         all-site fused kernel `wilson_dslash<T, ApplyClover, HopPhase>`, one
//         launch performs all 8 hops; no MPI is triggered; with
//         `skip_final_sync_`, main-stream ordering guarantees visibility
//         (measured MG fast path saving ~170 µs per call).
//       - multi-rank: per-direction send/recv kernels (old path used separate
//         stream_dims per x/y/z/t; since 2026-12-16 the single-stream fast path
//         returns to the main stream and overlaps using events/a dedicated copy
//         stream) + inside kernel; inside already includes local x/y/z wraps, and
//         the t direction keeps the split recv path even when grid_t=1;
//         `PYQCU_MPI_DEVICE_AWARE` selects direct device-buffer MPI
//         (device-aware) or staging through pinned host; when not device-aware, a
//         copy stream (stream_dims[0]) overlaps D2H/H2D with the inside kernel
//         and MPI exchange (arithmetic and kernel order unchanged, bit-identical).
//   * Phase: `HopPhase=false` template instances do not read hop signs and are
//     bit-identical to no-phase builds; nontrivial phases use `<T, ..., true>`,
//     negating at the correct hop according to `_HOP_SIGN_BASE_` and
//     `_HOP_POS_BASE_` (including boundary positions inside tagged windows).
//   * `run_eo_clover/run_oe_clover/..._dag_clover` are single-rank fused
//     specializations: the Wilson kernel reads Clover blocks directly (the
//     `block_diagonal` parameter selects 6x6 or 12x12 multiply) and fuses
//     A_ee^{-1}/A_oo^{-1} into the eo/oe step; multi-rank must fall back to
//     `run_eo` + separate clover.give() (`require_single_rank_clover()` enforces
//     this). Nontrivial phase must use `<T,true,true>` instances (historically,
//     unconditional HopPhase=false turned the antiperiodic-t-boundary eo/eo path
//     into a periodic operator; see the 2026-12-06 comment below).
//   * Laplacian/Gauss/stout only borrow this class's `run_mpi` dispatch and phase
//     hop signs; 3D Laplacian's lat_t=1 geometry is special-cased in
//     LatticeSet::give().
template <typename T> struct LatticeWilsonDslash {
  LatticeSet<T> *set_ptr;
  cudaError_t err;
  // When true, the single-rank run_mpi path skips its final
  // cudaStreamSynchronize.  ONLY safe when every consumer of the dslash
  // output runs on the same main stream (in-stream ordering then guarantees
  // visibility).  Used by the MG fast fine iteration (2026-08-02) to save
  // ~170 us per run_mpi.
  bool skip_final_sync_ = false;
  void give(LatticeSet<T> *_set_ptr) { set_ptr = _set_ptr; }
  void run_mpi(void *fermion_out, void *fermion_in, void *gauge,
               void *_device_params) {
    // ALGORITHM-NOTE: see the struct-level block above for the single-rank
    // fused vs multi-rank send/recv split and the device-aware/pinned staging
    // policy.  Keep both branches' arithmetic and kernel ordering identical
    // when touching halo overlap: the acceptance test is bit-identical
    // iterations/true residual.
    const bool force_mpi = _WILSON_AND_LAPLACIAN_TEST_SINGLE_IN_MULTI_ != 0;
    const bool device_mpi = qcu_mpi_can_use_buffer<T>(
        set_ptr->device_send_vec[_B_X_]);
    // ====================================================================
    // SINGLE-RANK FAST PATH (2026-08-02)
    // --------------------------------------------------------------------
    // On a 1x1x1x1 process grid there is NO inter-rank halo exchange: the
    // periodic boundary wraps within the rank.  The legacy path below still
    // launches the full send/inside/recv kernel decomposition across 5
    // streams and inserts ~9 cudaStreamSynchronize calls.  Each sync costs
    // ~170 us on this WSL2/V100 setup, so a single dslash was ~4.5 ms.
    //
    // For grid == [1,1,1,1] we launch every kernel (send x/y/z/t, inside,
    // recv x/y/z/t) on the MAIN stream in dependency order with NO
    // intermediate syncs and one sync at the end.  Same-stream launches
    // serialize by construction, so correctness is identical to the
    // multi-stream path (recv reads device_send_vec written by send; recv
    // adds into fermion_out written by inside).  This turns ~1.6 ms of
    // syncs into ~10 us of launches.
    // ====================================================================
    const bool single_rank =
        !force_mpi &&
        set_ptr->host_params[_GRID_X_] == 1 &&
        set_ptr->host_params[_GRID_Y_] == 1 &&
        set_ptr->host_params[_GRID_Z_] == 1 &&
        set_ptr->host_params[_GRID_T_] == 1;

    // The complete Wilson kernel already implements the periodic compact
    // parity layout used by this class (LatticeSet stores T/2 and the kernel
    // maps the t-neighbour with the spatial checkerboard parity).  On a
    // single rank there is no halo to overlap, so the send/inside/recv split
    // only adds launch and stream bookkeeping overhead.  Keep the split path
    // below for multi-rank and forced-MPI tests, where its halo buffers are
    // required.  In the normal fast path all consumers are on the main
    // stream; skip_final_sync_ therefore has the same meaning as below.
    if (single_rank) {
      // Four-direction boundary phase: signs are written by fill_params_hop_signs()
      // (lattice_set.h:125) into params[_HOP_SIGN_BASE_ .. +7] (appended after
      // the public 58 slots, ABI unchanged).
      // When all are +1, use HopPhase=false, bit-identical to pre-phase code;
      // only when any is -1 instantiate HopPhase=true kernels to read these signs.
      // The predicate uses hop_signs_trivial() (boundary_phase.h:151), reading
      // only 8 ints.
      if (qcu::hop_signs_trivial(set_ptr->host_params)) {
        wilson_dslash<T, false, false><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                                  set_ptr->stream>>>(
            gauge, fermion_in, fermion_out, _device_params, nullptr, false);
      } else {
        wilson_dslash<T, false, true><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                                 set_ptr->stream>>>(
            gauge, fermion_in, fermion_out, _device_params, nullptr, false);
      }
      if (!skip_final_sync_)
        checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      return;
    }

    // Multi-rank four-direction boundary phase: signs are written by
    // fill_hop_signs() in lattice_set.h into host_params[_HOP_SIGN_BASE_ .. +7]
    // (appended after the public 58 slots, ABI unchanged).
    // All +1 (the single-rank fast path already decides itself; this is for the
    // split path) -> launch_wilson_recv uses HopPhase=false, bit-identical to
    // pre-phase code; any -1 (this rank actually lies on that direction's global
    // boundary) -> HopPhase=true.
    // The link multiplication of a boundary hop happens only in _recv: _send only
    // copies spinors with the gamma structure already applied into the halo
    // buffer, and _inside skips cross-boundary hops entirely, so neither needs
    // the phase; see the `hop_b_x < 0 && move == lat_x - 1` gate in
    // wilson_dslash.cu.
    const bool phase = !qcu::hop_signs_trivial(set_ptr->host_params);

    // ====================================================================
    // NOTE (2026-12-16): fusing the Clover epilogue into the inside/recv
    // kernels was measured and rejected: on gfx906 the 12-component local
    // spinor arrays spill to a 208 B private stack and L24 r4 full/mixed/c64
    // regress 45-94%.  Keep the split Clover kernels (logs/v202612162330.txt).
    // Multi-rank single-stream fast path (2026-12-16).
    // --------------------------------------------------------------------
    // The legacy multi-rank path spreads the four halo send kernels over
    // stream_dims[X/Y/Z/T], adds ~15 host stream synchronizations per dslash
    // and (with Clover give()) several more.  Every BiCGStab/MG consumer
    // already orders its kernels on the main stream, so launching the send
    // kernels, optional D2H staging, the interior kernel, optional H2D
    // staging and all receive kernels on set_ptr->stream with exactly one
    // host sync before the collective MPI exchange and (unless
    // skip_final_sync_) one after it preserves kernel order and arithmetic
    // while removing the cross-stream drains.  Set
    // QCU_DSLASH_LEGACY_STREAMS=1 to fall back to the old path for A/B.
    if (true) { // local-wrap fused single-stream path (legacy split path below is dead)
      cudaStream_t s = set_ptr->stream;
      const int dim_index[_DIM_] = {_X_, _Y_, _Z_, _T_};
      const int b_idx[_DIM_] = {_B_X_, _B_Y_, _B_Z_, _B_T_};
      const int f_idx[_DIM_] = {_F_X_, _F_Y_, _F_Z_, _F_T_};
      const int grid_index[_DIM_] = {_GRID_X_, _GRID_Y_, _GRID_Z_, _GRID_T_};
      const int counts[_DIM_] = {
          set_ptr->lat_3dim_SC[_X_], set_ptr->lat_3dim_SC[_Y_],
          set_ptr->lat_3dim_SC[_Z_], set_ptr->lat_3dim_SC[_T_] / _EVEN_ODD_};
      // Send kernels + host staging copies (if host MPI) on the main stream.
      // Spatial directions with grid==1 are wrapped locally inside
      // wilson_dslash_inside; only communicated directions need send/recv.
      const bool comm_x = (set_ptr->host_params[_GRID_X_] != 1 || force_mpi);
      const bool comm_y = (set_ptr->host_params[_GRID_Y_] != 1 || force_mpi);
      const bool comm_z = (set_ptr->host_params[_GRID_Z_] != 1 || force_mpi);
      const bool comm_t = (set_ptr->host_params[_GRID_T_] != 1 || force_mpi);
      if (comm_x)
        wilson_dslash_x_send<T><<<set_ptr->gridDim_3dim[_X_], set_ptr->blockDim,
                                  0, s>>>(
            gauge, fermion_in, _device_params, set_ptr->device_send_vec[_B_X_],
            set_ptr->device_send_vec[_F_X_]);
      if (comm_y)
        wilson_dslash_y_send<T><<<set_ptr->gridDim_3dim[_Y_], set_ptr->blockDim,
                                  0, s>>>(
            gauge, fermion_in, _device_params, set_ptr->device_send_vec[_B_Y_],
            set_ptr->device_send_vec[_F_Y_]);
      if (comm_z)
        wilson_dslash_z_send<T><<<set_ptr->gridDim_3dim[_Z_], set_ptr->blockDim,
                                  0, s>>>(
            gauge, fermion_in, _device_params, set_ptr->device_send_vec[_B_Z_],
            set_ptr->device_send_vec[_F_Z_]);
      // t always keeps the split path (inside handles only x/y/z local wraps).
      wilson_dslash_t_send<T><<<set_ptr->gridDim_3dim[_T_], set_ptr->blockDim,
                                0, s>>>(
          gauge, fermion_in, _device_params, set_ptr->device_send_vec[_B_T_],
          set_ptr->device_send_vec[_F_T_]);
      // 2026-12-16 halo overlap: the host<->device staging copies run on a
      // dedicated copy stream (stream_dims[0], otherwise unused by the fast
      // path) so the D2H copies overlap the interior kernel and the H2D
      // copies overlap the tail of the interior kernel / the MPI exchange.
      // The main stream only synchronizes on the copy events; arithmetic and
      // kernel order on the main stream are unchanged (bit-identical).
      cudaStream_t copy_stream = set_ptr->stream_dims[0];
      cudaEvent_t ev_send = nullptr, ev_d2h = nullptr, ev_h2d = nullptr;
      if (!device_mpi) {
        ev_send = dslash_detail::dslash_event(0);
        ev_d2h = dslash_detail::dslash_event(1);
        ev_h2d = dslash_detail::dslash_event(2);
        checkCudaErrors(cudaEventRecord(ev_send, s));
        checkCudaErrors(cudaStreamWaitEvent(copy_stream, ev_send, 0));
        for (int d = 0; d < _DIM_; ++d) {
          if (set_ptr->host_params[grid_index[d]] == 1 && !force_mpi) continue;
          checkCudaErrors(cudaMemcpyAsync(
              set_ptr->host_send_vec[b_idx[d]],
              set_ptr->device_send_vec[b_idx[d]],
              sizeof(T) * counts[d], cudaMemcpyDeviceToHost, copy_stream));
          checkCudaErrors(cudaMemcpyAsync(
              set_ptr->host_send_vec[f_idx[d]],
              set_ptr->device_send_vec[f_idx[d]],
              sizeof(T) * counts[d], cudaMemcpyDeviceToHost, copy_stream));
        }
        checkCudaErrors(cudaEventRecord(ev_d2h, copy_stream));
      } else {
        // Device-aware MPI reads the device send buffers directly; one sync
        // is needed before posting the sends (legacy behaviour).
        checkCudaErrors(cudaStreamSynchronize(s));
      }
      // Interior term on the main stream overlaps the D2H copies and the
      // blocking MPI exchange.
      wilson_dslash_inside<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, s>>>(
              gauge, fermion_in, fermion_out, _device_params);
      if (!device_mpi) {
        // Only the D2H copies must complete before host MPI reads them.
        checkCudaErrors(cudaEventSynchronize(ev_d2h));
      }

      MPI_Request reqs[_DIM_ * 4];
      int nreq = 0;
      for (int d = 0; d < _DIM_; ++d) {
        if (set_ptr->host_params[grid_index[d]] == 1 && !force_mpi) continue;
        const void *send_b = device_mpi ? set_ptr->device_send_vec[b_idx[d]]
                                        : set_ptr->host_send_vec[b_idx[d]];
        const void *send_f = device_mpi ? set_ptr->device_send_vec[f_idx[d]]
                                        : set_ptr->host_send_vec[f_idx[d]];
        void *recv_f = device_mpi ? set_ptr->device_recv_vec[f_idx[d]]
                                  : set_ptr->host_recv_vec[f_idx[d]];
        void *recv_b = device_mpi ? set_ptr->device_recv_vec[b_idx[d]]
                                  : set_ptr->host_recv_vec[b_idx[d]];
        checkMpiErrors(_MPI_Irecv<T>(recv_f, counts[d],
                                    set_ptr->move_wards[f_idx[d]], b_idx[d],
                                    MPI_COMM_WORLD, &reqs[nreq++]));
        checkMpiErrors(_MPI_Irecv<T>(recv_b, counts[d],
                                    set_ptr->move_wards[b_idx[d]], f_idx[d],
                                    MPI_COMM_WORLD, &reqs[nreq++]));
        checkMpiErrors(_MPI_Isend<T>(send_b, counts[d],
                                    set_ptr->move_wards[b_idx[d]], b_idx[d],
                                    MPI_COMM_WORLD, &reqs[nreq++]));
        checkMpiErrors(_MPI_Isend<T>(send_f, counts[d],
                                    set_ptr->move_wards[f_idx[d]], f_idx[d],
                                    MPI_COMM_WORLD, &reqs[nreq++]));
      }
      if (nreq > 0)
        checkMpiErrors(MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE));

      if (!device_mpi) {
        for (int d = 0; d < _DIM_; ++d) {
          if (set_ptr->host_params[grid_index[d]] == 1 && !force_mpi) continue;
          checkCudaErrors(cudaMemcpyAsync(
              set_ptr->device_recv_vec[f_idx[d]],
              set_ptr->host_recv_vec[f_idx[d]],
              sizeof(T) * counts[d], cudaMemcpyHostToDevice, copy_stream));
          checkCudaErrors(cudaMemcpyAsync(
              set_ptr->device_recv_vec[b_idx[d]],
              set_ptr->host_recv_vec[b_idx[d]],
              sizeof(T) * counts[d], cudaMemcpyHostToDevice, copy_stream));
        }
        checkCudaErrors(cudaEventRecord(ev_h2d, copy_stream));
        // Receive kernels on the main stream wait for the H2D copies (and,
        // by main-stream order, for the inside kernel).
        checkCudaErrors(cudaStreamWaitEvent(s, ev_h2d, 0));
      }
      // Receive kernels on the main stream (ordered after H2D and inside).
      // x/y/z local wraps are already in the inside kernel; only t keeps the
      // split receive path (including the no-comm local t wrap when grid_t=1).
      for (int d = 0; d < _DIM_; ++d) {
        if (d != _T_ && set_ptr->host_params[grid_index[d]] == 1 && !force_mpi)
          continue;
        const bool no_comm =
            (set_ptr->host_params[grid_index[d]] == 1 && !force_mpi);
        if (no_comm) {
          qcu::launch_wilson_recv<T>(
              phase, d, set_ptr->gridDim_3dim[dim_index[d]],
              set_ptr->blockDim, s, gauge, fermion_out, _device_params,
              set_ptr->device_send_vec[f_idx[d]],
              set_ptr->device_send_vec[b_idx[d]]);
        } else {
          qcu::launch_wilson_recv<T>(
              phase, d, set_ptr->gridDim_3dim[dim_index[d]],
              set_ptr->blockDim, s, gauge, fermion_out, _device_params,
              set_ptr->device_recv_vec[b_idx[d]],
              set_ptr->device_recv_vec[f_idx[d]]);
        }
      }
      if (!skip_final_sync_) checkCudaErrors(cudaStreamSynchronize(s));
      return;
    }

    // Lambda: sync a stream, but ONLY in the multi-rank path (the
    // single-rank path serializes everything on the main stream).
    auto sync_if_multi = [&](cudaStream_t s) {
      if (!single_rank) checkCudaErrors(cudaStreamSynchronize(s));
    };
    // Resolve per-dimension stream (single_rank -> main stream).
    auto dim_stream = [&](int d) {
      return single_rank ? set_ptr->stream : set_ptr->stream_dims[d];
    };
    sync_if_multi(set_ptr->stream);
    sync_if_multi(set_ptr->stream_dims[_X_]);
    sync_if_multi(set_ptr->stream_dims[_Y_]);
    sync_if_multi(set_ptr->stream_dims[_Z_]);
    sync_if_multi(set_ptr->stream_dims[_T_]);
    { // edge send part
      wilson_dslash_x_send<T><<<set_ptr->gridDim_3dim[_X_], set_ptr->blockDim,
                                0, dim_stream(_X_)>>>(
          gauge, fermion_in, _device_params, set_ptr->device_send_vec[_B_X_],
          set_ptr->device_send_vec[_F_X_]);
      // NOTE: for single_rank, dim_stream() returns the main stream, so all
      // send kernels serialize with the inside/recv kernels (no halo syncs).
      // (y/z/t sends follow the same pattern: stream = dim_stream(_Y_/Z_/T_).)
      if (!device_mpi && (set_ptr->host_params[_GRID_X_] != 1 ||
                          force_mpi)) { // x part d2h
        checkCudaErrors(cudaMemcpyAsync(
            set_ptr->host_send_vec[_B_X_], set_ptr->device_send_vec[_B_X_],
            sizeof(T) * set_ptr->lat_3dim_SC[_X_], cudaMemcpyDeviceToHost,
            set_ptr->stream_dims[_X_]));
        checkCudaErrors(cudaMemcpyAsync(
            set_ptr->host_send_vec[_F_X_], set_ptr->device_send_vec[_F_X_],
            sizeof(T) * set_ptr->lat_3dim_SC[_X_], cudaMemcpyDeviceToHost,
            set_ptr->stream_dims[_X_]));
      }
      wilson_dslash_y_send<T><<<set_ptr->gridDim_3dim[_Y_], set_ptr->blockDim,
                                0, dim_stream(_Y_)>>>(
          gauge, fermion_in, _device_params, set_ptr->device_send_vec[_B_Y_],
          set_ptr->device_send_vec[_F_Y_]);
      if (!device_mpi && (set_ptr->host_params[_GRID_Y_] != 1 ||
                          force_mpi)) { // y part d2h
        checkCudaErrors(cudaMemcpyAsync(
            set_ptr->host_send_vec[_B_Y_], set_ptr->device_send_vec[_B_Y_],
            sizeof(T) * set_ptr->lat_3dim_SC[_Y_], cudaMemcpyDeviceToHost,
            set_ptr->stream_dims[_Y_]));
        checkCudaErrors(cudaMemcpyAsync(
            set_ptr->host_send_vec[_F_Y_], set_ptr->device_send_vec[_F_Y_],
            sizeof(T) * set_ptr->lat_3dim_SC[_Y_], cudaMemcpyDeviceToHost,
            set_ptr->stream_dims[_Y_]));
      }
      wilson_dslash_z_send<T><<<set_ptr->gridDim_3dim[_Z_], set_ptr->blockDim,
                                0, dim_stream(_Z_)>>>(
          gauge, fermion_in, _device_params, set_ptr->device_send_vec[_B_Z_],
          set_ptr->device_send_vec[_F_Z_]);
      if (!device_mpi && (set_ptr->host_params[_GRID_Z_] != 1 ||
                          force_mpi)) { // z part d2h
        checkCudaErrors(cudaMemcpyAsync(
            set_ptr->host_send_vec[_B_Z_], set_ptr->device_send_vec[_B_Z_],
            sizeof(T) * set_ptr->lat_3dim_SC[_Z_], cudaMemcpyDeviceToHost,
            set_ptr->stream_dims[_Z_]));
        checkCudaErrors(cudaMemcpyAsync(
            set_ptr->host_send_vec[_F_Z_], set_ptr->device_send_vec[_F_Z_],
            sizeof(T) * set_ptr->lat_3dim_SC[_Z_], cudaMemcpyDeviceToHost,
            set_ptr->stream_dims[_Z_]));
      }
      wilson_dslash_t_send<T><<<set_ptr->gridDim_3dim[_T_], set_ptr->blockDim,
                                0, dim_stream(_T_)>>>(
          gauge, fermion_in, _device_params, set_ptr->device_send_vec[_B_T_],
          set_ptr->device_send_vec[_F_T_]);
      if (!device_mpi && (set_ptr->host_params[_GRID_T_] != 1 ||
                          force_mpi)) { // t part d2h
        checkCudaErrors(cudaMemcpyAsync(
            set_ptr->host_send_vec[_B_T_], set_ptr->device_send_vec[_B_T_],
            sizeof(T) * set_ptr->lat_3dim_SC[_T_] / _EVEN_ODD_,
            cudaMemcpyDeviceToHost, set_ptr->stream_dims[_T_]));
        checkCudaErrors(cudaMemcpyAsync(
            set_ptr->host_send_vec[_F_T_], set_ptr->device_send_vec[_F_T_],
            sizeof(T) * set_ptr->lat_3dim_SC[_T_] / _EVEN_ODD_,
            cudaMemcpyDeviceToHost, set_ptr->stream_dims[_T_]));
      }
    }
    { // inside compute part ans wait
      sync_if_multi(set_ptr->stream); // needed
      wilson_dslash_inside<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(
              gauge, fermion_in, fermion_out, _device_params);
    }
    // ====================================================================
    // STAGE 1 (halo-perf, 2026-12-03): aggregate the four halo directions.
    // --------------------------------------------------------------------
    // The legacy body below posted ONE *blocking* MPI_Sendrecv pair per
    // direction and only advanced to the next direction once that pair had
    // completed, i.e. four sequential round trips per dslash.  The four
    // directions are independent -- disjoint buffers, distinct neighbours,
    // distinct tags -- so post all eight Isend/Irecv first and reap them with
    // a single MPI_Waitall below: one round trip instead of four.
    //
    // Only the MPI wait structure changes.  The per-direction stream syncs stay
    // where they were (each guards that direction's own send staging), the H2D
    // copies and every `launch_wilson_recv` block are untouched, so receive-side
    // stream ordering and the boundary-phase dispatch are exactly as before.
    // The arithmetic does not change, so iteration count and true residual must
    // stay bit-identical -- that is the acceptance gate for this stage.
    // ====================================================================
    MPI_Request s1_reqs[_DIM_ * 4];
    int s1_nreq = 0;
    {
      // x edge part
      sync_if_multi(set_ptr->stream_dims[_X_]);
      if (set_ptr->host_params[_GRID_X_] == 1 && !force_mpi) {
        // no comm
        // edge recv part
        qcu::launch_wilson_recv<T>(
            phase, 0, set_ptr->gridDim_3dim[_X_], set_ptr->blockDim,
            set_ptr->stream, gauge, fermion_out, _device_params,
            set_ptr->device_send_vec[_F_X_], set_ptr->device_send_vec[_B_X_]);
      } else {
        // comm
        const void *send_b = device_mpi ? set_ptr->device_send_vec[_B_X_]
                                        : set_ptr->host_send_vec[_B_X_];
        const void *send_f = device_mpi ? set_ptr->device_send_vec[_F_X_]
                                        : set_ptr->host_send_vec[_F_X_];
        void *recv_f = device_mpi ? set_ptr->device_recv_vec[_F_X_]
                                  : set_ptr->host_recv_vec[_F_X_];
        void *recv_b = device_mpi ? set_ptr->device_recv_vec[_B_X_]
                                  : set_ptr->host_recv_vec[_B_X_];
        checkMpiErrors(_MPI_Irecv<T>(recv_f, set_ptr->lat_3dim_SC[_X_],
                                    set_ptr->move_wards[_F_X_], _B_X_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Irecv<T>(recv_b, set_ptr->lat_3dim_SC[_X_],
                                    set_ptr->move_wards[_B_X_], _F_X_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Isend<T>(send_b, set_ptr->lat_3dim_SC[_X_],
                                    set_ptr->move_wards[_B_X_], _B_X_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Isend<T>(send_f, set_ptr->lat_3dim_SC[_X_],
                                    set_ptr->move_wards[_F_X_], _F_X_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
      }
    }
    {
      // y edge part
      sync_if_multi(set_ptr->stream_dims[_Y_]);
      if (set_ptr->host_params[_GRID_Y_] == 1 && !force_mpi) {
        // no comm
        // edge recv part
        qcu::launch_wilson_recv<T>(
            phase, 1, set_ptr->gridDim_3dim[_Y_], set_ptr->blockDim,
            set_ptr->stream, gauge, fermion_out, _device_params,
            set_ptr->device_send_vec[_F_Y_], set_ptr->device_send_vec[_B_Y_]);
      } else {
        // comm
        const void *send_b = device_mpi ? set_ptr->device_send_vec[_B_Y_]
                                        : set_ptr->host_send_vec[_B_Y_];
        const void *send_f = device_mpi ? set_ptr->device_send_vec[_F_Y_]
                                        : set_ptr->host_send_vec[_F_Y_];
        void *recv_f = device_mpi ? set_ptr->device_recv_vec[_F_Y_]
                                  : set_ptr->host_recv_vec[_F_Y_];
        void *recv_b = device_mpi ? set_ptr->device_recv_vec[_B_Y_]
                                  : set_ptr->host_recv_vec[_B_Y_];
        checkMpiErrors(_MPI_Irecv<T>(recv_f, set_ptr->lat_3dim_SC[_Y_],
                                    set_ptr->move_wards[_F_Y_], _B_Y_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Irecv<T>(recv_b, set_ptr->lat_3dim_SC[_Y_],
                                    set_ptr->move_wards[_B_Y_], _F_Y_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Isend<T>(send_b, set_ptr->lat_3dim_SC[_Y_],
                                    set_ptr->move_wards[_B_Y_], _B_Y_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Isend<T>(send_f, set_ptr->lat_3dim_SC[_Y_],
                                    set_ptr->move_wards[_F_Y_], _F_Y_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
      }
    }
    {
      // z edge part
      sync_if_multi(set_ptr->stream_dims[_Z_]);
      if (set_ptr->host_params[_GRID_Z_] == 1 && !force_mpi) {
        // no comm
        // edge recv part
        qcu::launch_wilson_recv<T>(
            phase, 2, set_ptr->gridDim_3dim[_Z_], set_ptr->blockDim,
            set_ptr->stream, gauge, fermion_out, _device_params,
            set_ptr->device_send_vec[_F_Z_], set_ptr->device_send_vec[_B_Z_]);
      } else {
        // comm
        const void *send_b = device_mpi ? set_ptr->device_send_vec[_B_Z_]
                                        : set_ptr->host_send_vec[_B_Z_];
        const void *send_f = device_mpi ? set_ptr->device_send_vec[_F_Z_]
                                        : set_ptr->host_send_vec[_F_Z_];
        void *recv_f = device_mpi ? set_ptr->device_recv_vec[_F_Z_]
                                  : set_ptr->host_recv_vec[_F_Z_];
        void *recv_b = device_mpi ? set_ptr->device_recv_vec[_B_Z_]
                                  : set_ptr->host_recv_vec[_B_Z_];
        checkMpiErrors(_MPI_Irecv<T>(recv_f, set_ptr->lat_3dim_SC[_Z_],
                                    set_ptr->move_wards[_F_Z_], _B_Z_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Irecv<T>(recv_b, set_ptr->lat_3dim_SC[_Z_],
                                    set_ptr->move_wards[_B_Z_], _F_Z_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Isend<T>(send_b, set_ptr->lat_3dim_SC[_Z_],
                                    set_ptr->move_wards[_B_Z_], _B_Z_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Isend<T>(send_f, set_ptr->lat_3dim_SC[_Z_],
                                    set_ptr->move_wards[_F_Z_], _F_Z_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
      }
    }
    {
      // t edge part
      sync_if_multi(set_ptr->stream_dims[_T_]);
      if (set_ptr->host_params[_GRID_T_] == 1 && !force_mpi) {
        // no comm
        // edge recv part
        qcu::launch_wilson_recv<T>(
            phase, 3, set_ptr->gridDim_3dim[_T_], set_ptr->blockDim,
            set_ptr->stream, gauge, fermion_out, _device_params,
            set_ptr->device_send_vec[_F_T_], set_ptr->device_send_vec[_B_T_]);
      } else {
        // comm
        const void *send_b = device_mpi ? set_ptr->device_send_vec[_B_T_]
                                        : set_ptr->host_send_vec[_B_T_];
        const void *send_f = device_mpi ? set_ptr->device_send_vec[_F_T_]
                                        : set_ptr->host_send_vec[_F_T_];
        void *recv_f = device_mpi ? set_ptr->device_recv_vec[_F_T_]
                                  : set_ptr->host_recv_vec[_F_T_];
        void *recv_b = device_mpi ? set_ptr->device_recv_vec[_B_T_]
                                  : set_ptr->host_recv_vec[_B_T_];
        checkMpiErrors(_MPI_Irecv<T>(recv_f, set_ptr->lat_3dim_SC[_T_] / _EVEN_ODD_,
                                    set_ptr->move_wards[_F_T_], _B_T_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Irecv<T>(recv_b, set_ptr->lat_3dim_SC[_T_] / _EVEN_ODD_,
                                    set_ptr->move_wards[_B_T_], _F_T_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Isend<T>(send_b, set_ptr->lat_3dim_SC[_T_] / _EVEN_ODD_,
                                    set_ptr->move_wards[_B_T_], _B_T_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
        checkMpiErrors(_MPI_Isend<T>(send_f, set_ptr->lat_3dim_SC[_T_] / _EVEN_ODD_,
                                    set_ptr->move_wards[_F_T_], _F_T_,
                                    MPI_COMM_WORLD, &s1_reqs[s1_nreq++]));
      }
    }
    // STAGE 1: the single aggregate wait -- completes every Isend/Irecv posted
    // above.  Skipped when no direction communicates (all grid sizes 1 and
    // !force_mpi), where MPI_Waitall(0, ...) would be a pointless call.
    if (s1_nreq > 0)
      checkMpiErrors(MPI_Waitall(s1_nreq, s1_reqs, MPI_STATUSES_IGNORE));
    if (!device_mpi && (set_ptr->host_params[_GRID_X_] != 1 ||
                        force_mpi)) { // x part h2d
      checkCudaErrors(cudaMemcpyAsync(
          set_ptr->device_recv_vec[_F_X_], set_ptr->host_recv_vec[_F_X_],
          sizeof(T) * set_ptr->lat_3dim_SC[_X_], cudaMemcpyHostToDevice,
          set_ptr->stream_dims[_X_]));
      checkCudaErrors(cudaMemcpyAsync(
          set_ptr->device_recv_vec[_B_X_], set_ptr->host_recv_vec[_B_X_],
          sizeof(T) * set_ptr->lat_3dim_SC[_X_], cudaMemcpyHostToDevice,
          set_ptr->stream_dims[_X_]));
    }
    if (!device_mpi && (set_ptr->host_params[_GRID_Y_] != 1 ||
                        force_mpi)) { // y part h2d
      checkCudaErrors(cudaMemcpyAsync(
          set_ptr->device_recv_vec[_F_Y_], set_ptr->host_recv_vec[_F_Y_],
          sizeof(T) * set_ptr->lat_3dim_SC[_Y_], cudaMemcpyHostToDevice,
          set_ptr->stream_dims[_Y_]));
      checkCudaErrors(cudaMemcpyAsync(
          set_ptr->device_recv_vec[_B_Y_], set_ptr->host_recv_vec[_B_Y_],
          sizeof(T) * set_ptr->lat_3dim_SC[_Y_], cudaMemcpyHostToDevice,
          set_ptr->stream_dims[_Y_]));
    }
    if (!device_mpi && (set_ptr->host_params[_GRID_Z_] != 1 ||
                        force_mpi)) { // z part h2d
      checkCudaErrors(cudaMemcpyAsync(
          set_ptr->device_recv_vec[_F_Z_], set_ptr->host_recv_vec[_F_Z_],
          sizeof(T) * set_ptr->lat_3dim_SC[_Z_], cudaMemcpyHostToDevice,
          set_ptr->stream_dims[_Z_]));
      checkCudaErrors(cudaMemcpyAsync(
          set_ptr->device_recv_vec[_B_Z_], set_ptr->host_recv_vec[_B_Z_],
          sizeof(T) * set_ptr->lat_3dim_SC[_Z_], cudaMemcpyHostToDevice,
          set_ptr->stream_dims[_Z_]));
    }
    if (!device_mpi && (set_ptr->host_params[_GRID_T_] != 1 ||
                        force_mpi)) { // t part h2d
      checkCudaErrors(cudaMemcpyAsync(
          set_ptr->device_recv_vec[_F_T_], set_ptr->host_recv_vec[_F_T_],
          sizeof(T) * set_ptr->lat_3dim_SC[_T_] / _EVEN_ODD_,
          cudaMemcpyHostToDevice, set_ptr->stream_dims[_T_]));
      checkCudaErrors(cudaMemcpyAsync(
          set_ptr->device_recv_vec[_B_T_], set_ptr->host_recv_vec[_B_T_],
          sizeof(T) * set_ptr->lat_3dim_SC[_T_] / _EVEN_ODD_,
          cudaMemcpyHostToDevice, set_ptr->stream_dims[_T_]));
    }
    {
      // edge recv part
      if (set_ptr->host_params[_GRID_X_] != 1 || force_mpi) { // x part recv
        sync_if_multi(set_ptr->stream_dims[_X_]);
        qcu::launch_wilson_recv<T>(
            phase, 0, set_ptr->gridDim_3dim[_X_], set_ptr->blockDim,
            set_ptr->stream, gauge, fermion_out, _device_params,
            set_ptr->device_recv_vec[_B_X_], set_ptr->device_recv_vec[_F_X_]);
      }
      if (set_ptr->host_params[_GRID_Y_] != 1 || force_mpi) { // y part recv
        sync_if_multi(set_ptr->stream_dims[_Y_]);
        qcu::launch_wilson_recv<T>(
            phase, 1, set_ptr->gridDim_3dim[_Y_], set_ptr->blockDim,
            set_ptr->stream, gauge, fermion_out, _device_params,
            set_ptr->device_recv_vec[_B_Y_], set_ptr->device_recv_vec[_F_Y_]);
      }
      if (set_ptr->host_params[_GRID_Z_] != 1 || force_mpi) { // z part recv
        sync_if_multi(set_ptr->stream_dims[_Z_]);
        qcu::launch_wilson_recv<T>(
            phase, 2, set_ptr->gridDim_3dim[_Z_], set_ptr->blockDim,
            set_ptr->stream, gauge, fermion_out, _device_params,
            set_ptr->device_recv_vec[_B_Z_], set_ptr->device_recv_vec[_F_Z_]);
      }
      if (set_ptr->host_params[_GRID_T_] != 1 || force_mpi) { // t part recv
        sync_if_multi(set_ptr->stream_dims[_T_]);
        qcu::launch_wilson_recv<T>(
            phase, 3, set_ptr->gridDim_3dim[_T_], set_ptr->blockDim,
            set_ptr->stream, gauge, fermion_out, _device_params,
            set_ptr->device_recv_vec[_B_T_], set_ptr->device_recv_vec[_F_T_]);
      }
    }
    sync_if_multi(set_ptr->stream); // needed
    sync_if_multi(set_ptr->stream_dims[_X_]);
    sync_if_multi(set_ptr->stream_dims[_Y_]);
    sync_if_multi(set_ptr->stream_dims[_Z_]);
    sync_if_multi(set_ptr->stream_dims[_T_]);
    // NOTE: run_mpi uses blocking MPI_Sendrecv, no MPI_Wait needed here.
    // Single-rank path: all send/inside/recv kernels were launched on the
    // main stream with no intermediate syncs; one sync here guarantees the
    // dslash output is complete before the caller reuses any buffer.
    // The MG fast iteration sets skip_final_sync_ to rely on main-stream
    // ordering instead (saves ~170 us per run_mpi).
    if (single_rank && !skip_final_sync_)
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  }
  void _run(void *fermion_out, void *fermion_in, void *gauge,
            void *_device_params) {
    run_mpi(fermion_out, fermion_in, gauge, _device_params);
    err = cudaGetLastError();
    checkCudaErrors(err);
  }
  void run(void *fermion_out, void *fermion_in, void *gauge) {
    _run(fermion_out, fermion_in, gauge, set_ptr->device_params);
  }
  void run_eo(void *fermion_out, void *fermion_in, void *gauge) {
    _run(fermion_out, fermion_in, gauge, set_ptr->device_params_even_no_dag);
  }
  void run_oe(void *fermion_out, void *fermion_in, void *gauge) {
    _run(fermion_out, fermion_in, gauge, set_ptr->device_params_odd_no_dag);
  }
  void run_eo_dag(void *fermion_out, void *fermion_in, void *gauge) {
    _run(fermion_out, fermion_in, gauge, set_ptr->device_params_even_dag);
  }
  void run_oe_dag(void *fermion_out, void *fermion_in, void *gauge) {
    _run(fermion_out, fermion_in, gauge, set_ptr->device_params_odd_dag);
  }
  bool single_rank() const {
    return set_ptr->host_params[_GRID_X_] == 1 &&
           set_ptr->host_params[_GRID_Y_] == 1 &&
           set_ptr->host_params[_GRID_Z_] == 1 &&
           set_ptr->host_params[_GRID_T_] == 1;
  }
  void require_single_rank_clover() const {
    if (!single_rank()) {
      throw std::runtime_error(
          "fused Wilson-Clover path requires a single MPI rank");
    }
  }
  // The fused Wilson-Clover kernels used to be instantiated with
  // HopPhase=false unconditionally.  That silently dropped a non-trivial
  // four-direction boundary phase on the hopping term while the Clover term
  // and every other consumer kept it: single-rank c64 solves with
  // t_boundary=-1 then solved a periodic operator (measured 2026-12-06:
  // 16^3x32 c64 antiperiodic fine-only stalled at a 5.16e-2 independent
  // residual while the same input with t=+1 passed at 7.5e-7).  Dispatch on
  // the signs exactly like run()/run_eo() do; <T,true,true> is already
  // instantiated in wilson_dslash.cu and the device params blocks are
  // _HOP_PARAMS_SIZE_.
  void run_eo_clover(void *fermion_out, void *fermion_in, void *gauge,
                     void *clover, bool block_diagonal = false) {
    // SPECIALIZATION-NOTE: single-rank fused Wilson-Clover eo/oe kernels.
    // `block_diagonal` tells the kernel to multiply two 6×6 Clover blocks
    // instead of the dense 12×12 matrix; the caller must have verified the
    // matrix is actually block diagonal (clover_schur_matrices_block_diagonal).
    // The HopPhase template dispatch below is mandatory: the fused kernel
    // used to be HopPhase=false unconditionally, which silently dropped the
    // four-direction boundary phase on single-rank c64 antiperiodic solves
    // (2026-12-06: 16^3x32 c64 stalled at 5.16e-2 true residual vs 7.5e-7 for
    // t=+1).  Always keep <T,true,true> instantiated in wilson_dslash.cu.
    require_single_rank_clover();
    if (!qcu::hop_signs_trivial(set_ptr->host_params)) {
      wilson_dslash<T, true, true><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                               set_ptr->stream>>>(
          gauge, fermion_in, fermion_out, set_ptr->device_params_even_no_dag,
          clover, block_diagonal);
    } else {
      wilson_dslash<T, true, false><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                               set_ptr->stream>>>(
          gauge, fermion_in, fermion_out, set_ptr->device_params_even_no_dag,
          clover, block_diagonal);
    }
    if (!skip_final_sync_)
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  }
  void run_oe_clover(void *fermion_out, void *fermion_in, void *gauge,
                     void *clover, bool block_diagonal = false) {
    require_single_rank_clover();
    if (!qcu::hop_signs_trivial(set_ptr->host_params)) {
      wilson_dslash<T, true, true><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                               set_ptr->stream>>>(
          gauge, fermion_in, fermion_out, set_ptr->device_params_odd_no_dag,
          clover, block_diagonal);
    } else {
      wilson_dslash<T, true, false><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                               set_ptr->stream>>>(
          gauge, fermion_in, fermion_out, set_ptr->device_params_odd_no_dag,
          clover, block_diagonal);
    }
    if (!skip_final_sync_)
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  }
  void run_eo_dag_clover(void *fermion_out, void *fermion_in, void *gauge,
                         void *clover, bool block_diagonal = false) {
    require_single_rank_clover();
    if (!qcu::hop_signs_trivial(set_ptr->host_params)) {
      wilson_dslash<T, true, true><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                               set_ptr->stream>>>(
          gauge, fermion_in, fermion_out, set_ptr->device_params_even_dag,
          clover, block_diagonal);
    } else {
      wilson_dslash<T, true, false><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                               set_ptr->stream>>>(
          gauge, fermion_in, fermion_out, set_ptr->device_params_even_dag,
          clover, block_diagonal);
    }
    if (!skip_final_sync_)
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  }
  void run_oe_dag_clover(void *fermion_out, void *fermion_in, void *gauge,
                         void *clover, bool block_diagonal = false) {
    require_single_rank_clover();
    if (!qcu::hop_signs_trivial(set_ptr->host_params)) {
      wilson_dslash<T, true, true><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                               set_ptr->stream>>>(
          gauge, fermion_in, fermion_out, set_ptr->device_params_odd_dag,
          clover, block_diagonal);
    } else {
      wilson_dslash<T, true, false><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                               set_ptr->stream>>>(
          gauge, fermion_in, fermion_out, set_ptr->device_params_odd_dag,
          clover, block_diagonal);
    }
    if (!skip_final_sync_)
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  }
  void run_test(void *fermion_out, void *fermion_in, void *gauge) {
    auto start = std::chrono::high_resolution_clock::now();
    run(fermion_out, fermion_in, gauge);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    printf("multi-gpu wilson dslash total time: (without malloc free memcpy) "
           ":%.9lf "
           "sec\n",
           double(duration) / 1e9);
  }
};
} // namespace qcu
#endif
