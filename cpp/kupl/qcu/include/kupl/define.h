#ifndef KUPL_QCU_DEFINE_H
#define KUPL_QCU_DEFINE_H

#include <cstdint>

namespace kupl::qcu {
// ALGORITHM-NOTE (KUPL ABI/protocol, 2026-12-18):
// Same flat ABI as CUDA QCU: params int32[58], argv float[8] (argv[7]=csw),
// set_ptrs int64[101] (slot 100 = shared four-bit boundary-phase word,
// bit d set <=> p_d=-1; slots 30..79 legacy/strict coarse asset pointers).
// `kSetPlan` dispatch: -2 3D Laplacian, -1 Gauss gauge/stout, 0 Wilson dslash,
// 1 BiStabCG/CG whole solve, 2 Clover dslash/MG.  Planes/mode bits:
// `kMgUseOuterMode` (slot 54) mirrors CUDA's mode mask; KUPL implements and
// accepts FGMRES(10), CA-GCR, BiCGStabL(2), MR/Chebyshev smoothers, W/F/K cycle
// and mu_post bits, while CG and unknown or mutually-exclusive combinations
// are rejected fail-closed via `mg_kupl_rejected_mode_bits()` / the solver
// constructor (never silently downgraded).  Zero word -> FGMRES(10)|MR|post20
// and `kMgMuPre=-1` like CUDA. `kMgMuPre`(56) <0 = zero steps, 0 = unset default
// 4, >0 = steps; `kMgUseDeflate`(55) is ignored by FGMRES/CA-GCR/BiCGStabL
// (A6a parity), `kMgUseInitGuess`(57) warm start.
// `kSetPtrsSize=101`; do not reuse slots 81..84 (reserved in CUDA strict).
// Keep all constants in sync with pyqcu/cuda/define.py and CUDA define.h.
inline constexpr int kParamsSize = 58;
inline constexpr int kArgvSize = 8;
// The table is 101 entries: the historical 100 plus the shared boundary-phase
// word.  Keeping the phase in a new slot rather than reusing [81..84] keeps it
// out of the strict-multigrid reserved window (slot 80 is kSetPtrsStrictHierarchy
// and strict owns its stride blocks), so no existing consumer can collide.
inline constexpr int kSetPtrsSize = 101;

// Flat ABI indices shared with PyQCU/QCU.
inline constexpr int kLatX = 0;
inline constexpr int kLatY = 1;
inline constexpr int kLatZ = 2;
inline constexpr int kLatT = 3;
inline constexpr int kLatXyzt = 4;
inline constexpr int kGridX = 5;
inline constexpr int kGridY = 6;
inline constexpr int kGridZ = 7;
inline constexpr int kGridT = 8;
inline constexpr int kParity = 9;
inline constexpr int kNodeRank = 10;
inline constexpr int kNodeSize = 11;
inline constexpr int kDagger = 12;
inline constexpr int kMaxIter = 13;
inline constexpr int kDataType = 14;
inline constexpr int kLatC64 = 2;
inline constexpr int kLatC128 = 3;
inline constexpr int kSetIndex = 15;
inline constexpr int kSetPlan = 16;
inline constexpr int kSetPlanLaplacian = -2;
inline constexpr int kSetPlanGauge = -1;
inline constexpr int kSetPlanWilson = 0;
inline constexpr int kSetPlanSolver = 1;
inline constexpr int kSetPlanClover = 2;
inline constexpr int kVerbose = 51;
inline constexpr int kSeed = 52;
inline constexpr int kUseInitialGuess = 57;
inline constexpr int kMgNumLevel = 17;
inline constexpr int kMgLevel1E = 19;
inline constexpr int kMgLevel1X = 20;
inline constexpr int kMgLevel1Y = 21;
inline constexpr int kMgLevel1Z = 22;
inline constexpr int kMgLevel1T = 23;
inline constexpr int kMgLevel1MaxIter = 24;
inline constexpr int kMgLevel1DataType = 25;
inline constexpr int kMgLevel1NumRestart = 26;
inline constexpr int kMgParamsSize = 8;
inline constexpr int kMgUseOuterMode = 54;
inline constexpr int kMgUseDeflate = 55;
inline constexpr int kMgMuPre = 56;
inline constexpr int kMgModeFgmres = 1;
inline constexpr int kMgModeMrSmoother = 2;
inline constexpr int kMgModeChebyshev = 4;
inline constexpr int kMgModeCaGcr = 8;
inline constexpr int kMgModeWCycle = 16;
inline constexpr int kMgModeFCycle = 32;
inline constexpr int kMgModeKCycle = 64;
inline constexpr int kMgModeBicgstabL = 128;
// CUDA packs the post-smoothing count into bits 16..23 of the outer-mode word
// as value+1 (0 = unset), so the params[58] ABI stays unchanged.  KUPL mirrors
// that encoding for G15; the count drives the MR post-smoothing in
// apply_mg_preconditioner().
inline constexpr int kMgModeMuPostShift = 16;
inline constexpr int kMgModeMuPostMask = 0xFF;
inline constexpr int kSetPtrsCoarseBase = 30;
inline constexpr int kSetPtrsStrictCoarseBase = 60;
inline constexpr int kSetPtrsStrictStride = 4;
inline constexpr int kSetPtrsStrictNull = 0;
inline constexpr int kSetPtrsStrictRawLinks = 1;
inline constexpr int kSetPtrsStrictPreconditionedLinks = 2;
inline constexpr int kSetPtrsStrictOnsitePair = 3;
inline constexpr int kSetPtrsStrictHierarchy = 80;
inline constexpr int kSetPtrsLegacyLayout = 99;
// Four-direction global boundary phase, packed as a four-bit sign word:
// bit d set  <=>  p_d = -1 (antiperiodic), clear <=> +1 (periodic).
// Shared by every native backend; 0 is the fully periodic default, so an
// un-touched table reproduces the pre-phase operator bit for bit.
// Mixed-precision coarse level (G10): slots 48..52 carry the c64 coarse
// stencils and the caller-created c64 LatticeSet.  They are free for the
// two-level hierarchy (coarse slots 30..37) and the strict slots (60..84).
inline constexpr int kSetPtrsCoarse64SetPtrs = 48;
inline constexpr int kSetPtrsCoarse64Params = 49;
inline constexpr int kSetPtrsCoarse64Hnn = 50;
inline constexpr int kSetPtrsCoarse64Hdg = 51;
inline constexpr int kSetPtrsCoarse64Sit = 52;
inline constexpr int kSetPtrsBoundaryPhase = 100;
inline constexpr long long kLegacyLayoutFullSite = 0;
inline constexpr long long kLegacyLayoutOddSchur = 1;

inline constexpr int kMass = 0;
inline constexpr int kAtol = 1;
inline constexpr int kSigma = 2;
inline constexpr int kMgLevel1Atol = 3;
inline constexpr int kMgLevel2Atol = 4;
inline constexpr int kMgLevel3Atol = 5;
inline constexpr int kMgLevel4Atol = 6;
inline constexpr int kCsw = 7;
inline constexpr int kVectorSize = 12;

static_assert(sizeof(int32_t) == 4, "QCU params require 32-bit integers");
static_assert(kParamsSize == 58, "QCU params ABI must remain 58 entries");
static_assert(kArgvSize == 8, "QCU argv ABI must remain 8 entries");
static_assert(kSetPtrsSize == 101, "QCU set_ptrs ABI is 100 entries plus the boundary-phase word");
static_assert(kVectorSize == 12, "Wilson spin-color vectors have 12 entries");

} // namespace kupl::qcu

#endif
