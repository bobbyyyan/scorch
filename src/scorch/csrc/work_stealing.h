#pragma once

// Work stealing for the parallel loops over rows of a sparse matrix: how many rows a worker
// claims at a time (scorch_spmm_chunk), and the per-worker cursors for home ranges with
// back-stealing, in which each worker owns a contiguous range of rows and claims from its
// front, and a worker whose range is finished claims from the back of another's
// (scorch_ht_claim, scorch_spmm_gen_cursor). spmm_csr_v2_core (spmm.h) uses them for the CSR
// SpMM and scorch_blocked (bsr.h, over_segments) for the block-sparse kernels.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>

#include "scorch_policy.h"  // scorch_chunk, SCORCH_GRAIN_SPMM

// Rows per work-stealing chunk for SpMM.
//
// The generic scorch_chunk aims for a fixed number of dynamic chunks per worker
// and clamps the width at SCORCH_CHUNK_MAX rows. It has no term for what the
// stealing itself costs, and that is the dominant cost on a large short-row
// matrix: every chunk is one atomic fetch_add on a line every worker is fighting
// over, and those do not overlap. scircuit (171k rows, 5.6 nonzeros a row) hit the
// 64-row clamp and so took 2672 steals of ~360 nonzeros each -- the atomics cost
// more than the arithmetic, and the kernel ran at 0.68x of Intel MKL at k=8.
//
// A chunk trades two costs against each other:
//   steal stream   (rows / chunk) * c        c = a contended atomic, wall clock
//   tail           chunk * deg * k * w       w = one nonzero of work on one core
// Minimising the sum gives
//   chunk* = rows * sqrt(K * KREF / (nnz * k)),   K = c/w
// K is a property of the machine -- the ratio of a contended atomic to a nonzero
// of work -- not of the matrix; everything matrix-specific is already in rows,
// nnz and k. KREF anchors it to the k at which K was measured.
//
// Two guards, both load-balance:
//   * never below what scorch_chunk already picks. Where a 64-row chunk already
//     carries plenty of work (reddit: 64 rows are 31k nonzeros) the generic value
//     is right and this returns it unchanged.
//   * never so wide that a worker would get fewer than SCORCH_SPMM_CHUNKS_MIN
//     chunks, because past that the tail of one chunk costs more than the steals
//     it saved. On a matrix small enough that 64 rows already breaks that bound,
//     64 stands: there the whole product is a few microseconds and the steal
//     stream is the only cost that matters.
//
// Measured on an Intel Core i9-14900K over 25 SuiteSparse/GCN matrices x k in
// 8..512, kernel-only against MKL in the same process: 90 of 90 cells at or above
// MKL (worst 1.007, geometric mean 1.333) where the generic chunk lost on 7 of 90
// (worst 0.680, geometric mean 1.240). The residual against a per-cell oracle
// chunk is a median 1.6% and at most 12%, and it tracks the SHAPE of the degree
// distribution, which this formula cannot see -- see the note in tiling.py.
#ifndef SCORCH_SPMM_CHUNK_K            // c/w on this host; see the calibration note
#define SCORCH_SPMM_CHUNK_K 16
#endif
#ifndef SCORCH_SPMM_CHUNK_KREF         // the k at which SCORCH_SPMM_CHUNK_K was read
#define SCORCH_SPMM_CHUNK_KREF 8
#endif
#ifndef SCORCH_SPMM_CHUNKS_MIN         // chunks per worker the tail term tolerates
#define SCORCH_SPMM_CHUNKS_MIN 16
#endif
// Depart from the generic width only when the model asks for a width at least this
// many times wider. Below that the model is not saying anything its own error bars
// support: chunk* moves as sqrt(K), and K measured across cells on two hosts spans
// roughly 11 to 3300 against the 16 written down here, so the recommended width
// carries a factor-of-several uncertainty. A recommendation 6% wider than generic
// (pubmed at k=32 asks for 68 against 64) is inside that, and acting on it is acting
// on noise -- measured as the only cell on the M5 grid to fall below the null band
// that no-op cells establish, at 0.916. Above the threshold the rule is a large win
// on both hosts; below it, this makes the rule a provable no-op rather than a coin
// flip, which is what the performance convention asks for when a lever only helps a
// sub-regime.
//
// The grid rules out 1 (one cell below the null) and cannot separate 1.5 from 3: the
// whole-grid geomean over that range is 1.138 to 1.114, inside the +-3.6% null band.
// 2 is chosen as the middle of the range the data admits rather than the value that
// maximizes this grid.
#ifndef SCORCH_SPMM_CHUNK_MINRATIO
#define SCORCH_SPMM_CHUNK_MINRATIO 2
#endif
// Where the MINRATIO guard reads its width. The guard asks a question about the
// MODEL -- "is this recommendation far enough from generic to be outside the
// model's own error bars?" -- so it has to read the width the model asked for,
// before the two load-balance ceilings below trim it. Reading it afterwards
// conflates two different things: a ceiling saying "you may not have that much"
// gets scored as the model saying "I am not sure enough to ask", and the
// recommendation is thrown away entirely rather than granted up to the ceiling.
// That is not a rare corner. The ceiling binds on exactly the large matrices where
// the model is most confident, because it falls as 1/nthreads: at 32 threads and
// CHUNKS_MIN 16 a 50000-row matrix may have 97 rows a chunk, so a model asking 316
// (a 4.9x departure, far outside its error bars) lands at 97, which is below
// 2*generic, and reverts to 64. Measured over the corpus this fires on 96 of 320
// narrow-k band cells, where forcing 64 is a no-op (0.96) and forcing 256 is 1.49x
// -- the width was being discarded, not chosen.
#ifndef SCORCH_SPMM_CHUNK_GUARD_PRECAP
#define SCORCH_SPMM_CHUNK_GUARD_PRECAP 1

// Whether the chunk width is allowed to fall below the GENERIC width in order to give every worker
// in the team something to claim.
//
// scorch_chunk derives its OWN worker count from the work and cuts SCORCH_CHUNKS_PER_THREAD (7)
// chunks for that many workers, clamped to SCORCH_CHUNK_MAX (64). When the team that actually runs
// is wider than the count it derived, the claims run out before the workers do. A 512-row matrix
// with 52428 nonzeros at k=1 is under one grain, so it derives ONE worker and returns
// min(512/7, 64) = 64 -- eight claims for a team of 32, with 24 workers finding nothing. The width
// is then independent of nthreads at every value from 1 to 32, which is how this was found.
//
// There are TWO paths to that, and they contradict each other:
//
//   * the confidence guard returns `generic` early, before the clamps below are reached; and
//   * when the guard does not fire, `per_worker` trims the width to rows/nthreads and is then
//     UNDONE two lines later by "a ceiling never pushes it below the width we would have used
//     anyway" -- so the clamp written to give every worker a chunk cannot bind in precisely the
//     case it was written for.
//
// This constant makes the floor `min(generic, rows/nthreads)` on both paths. It can only LOWER a
// width, and only when the width exceeds a worker's share, so it cannot fire on a cell that already
// has at least one chunk per worker: 0 of 34 GCN, autoencoder and attention cells change at teams
// of 24 or 32. It ships off until measured on both hosts.
#ifndef SCORCH_SPMM_CHUNK_GUARD_FEED
#  define SCORCH_SPMM_CHUNK_GUARD_FEED 0
#endif
#endif
inline int scorch_spmm_chunk(long rows, long nnz, long k, int nthreads) {
  const long generic = (long)scorch_chunk(rows, nnz * k, SCORCH_GRAIN_SPMM);
  if (rows <= 0 || nnz <= 0 || k <= 0 || nthreads <= 0) return (int)generic;
  long chunks_min = SCORCH_SPMM_CHUNKS_MIN;
  long minratio = SCORCH_SPMM_CHUNK_MINRATIO;
  int guard_precap = SCORCH_SPMM_CHUNK_GUARD_PRECAP;
  int guard_feed = SCORCH_SPMM_CHUNK_GUARD_FEED;
#ifdef SCORCH_TUNE_HOOKS
  { const char* e = std::getenv("SCORCH_SPMM_CHUNK");
    if (e && *e) { long f = std::atol(e); if (f > 0) return (int)f; } }
  { const char* e = std::getenv("SCORCH_SPMM_CHUNKS_MIN");
    if (e && *e) { long v = std::atol(e); if (v > 0) chunks_min = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_CHUNK_MINRATIO");
    if (e && *e) { long v = std::atol(e); if (v > 0) minratio = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_CHUNK_GUARD_PRECAP");
    if (e && *e) guard_precap = (int)std::atol(e); }
  { const char* e = std::getenv("SCORCH_SPMM_CHUNK_GUARD_FEED");
    if (e && *e) guard_feed = (int)std::atol(e); }
#endif
  const double ratio = (double)SCORCH_SPMM_CHUNK_K * (double)SCORCH_SPMM_CHUNK_KREF
                       / ((double)nnz * (double)k);
  const long model = (long)((double)rows * std::sqrt(ratio));
  // The width the generic answer is allowed to fall back to. Normally that is `generic` itself;
  // with SCORCH_SPMM_CHUNK_GUARD_FEED it is capped at a worker's share, because a fallback wider
  // than rows/nthreads hands part of the team nothing to claim. See the constant's comment.
  long floor_w = generic;
  if (guard_feed) {
    const long share = rows / (long)nthreads;
    if (share >= 1 && floor_w > share) floor_w = share;
    if (floor_w < 1) floor_w = 1;
  }
  // The confidence guard, on the model's own width. Below the threshold the model
  // is not saying anything it can support, so the generic width stands.
  if (guard_precap && model < minratio * generic) return (int)floor_w;
  long c = model;
  if (c < floor_w) c = floor_w;
  long cap = rows / ((long)nthreads * chunks_min);
  if (cap < generic) cap = generic;
  if (c > cap) c = cap;
  const long per_worker = rows / (long)nthreads;      // every worker gets one
  if (per_worker >= 1 && c > per_worker) c = per_worker;
  if (c < 1) c = 1;
  if (guard_precap) {
    // A ceiling trims the recommendation; it never pushes it below the width we
    // would have used anyway -- where "anyway" is floor_w, which equals `generic` unless
    // SCORCH_SPMM_CHUNK_GUARD_FEED is on. With `generic` here, this line undid the per_worker
    // clamp above whenever generic exceeded a worker's share, which is the only case that clamp
    // was written for.
    if (c < floor_w) c = floor_w;
  } else {
    // The pre-fix order, kept as the control arm: the guard reads the trimmed width.
    if (c < minratio * generic) c = generic;
  }
  return (int)c;
}

// One row cursor per worker, each on its own cache line so the owner's fetch_add
// does not invalidate a neighbour's. Used by the home-range row partition in
// spmm_csr_v2_core.
//
// 128, not 64, because at 64 the sentence above is false on one of the two hosts:
// Apple silicon's cache line is 128 bytes, so two neighbouring workers would share
// a line and each fetch_add would invalidate the neighbour's. 128 is also the right
// number on x86, where the L2 spatial prefetcher works on 128-byte sector pairs and
// would pull the neighbour's line in regardless. This is not offered as the
// explanation for anything measured -- the M5's narrow-k behaviour under this
// partition is under investigation and the thread count there argues the other way
// (narrow k resolves to FEWER workers, hence fewer shared lines, and narrow k is
// where the harm is). It is here because the struct should mean what it says.
struct alignas(128) scorch_spmm_cursor {
  // Deliberately NOT brace-initialised: an array of these is declared on the
  // stack for every call that uses the partition, and a default member
  // initialiser would make merely declaring it write every line. The setup
  // stores into exactly the entries it will use.
  //
  // v is the owner's cursor for modes 1 and 2, where a thief also takes from the
  // front and one fetch_add serves both ends. Mode 3 needs the two ends
  // independent, so it uses ht instead: head in the low 32 bits, exclusive tail in
  // the high 32, moved by compare-exchange. Packing them in one word is what makes
  // a claim atomic -- with two separate counters an owner and a thief can each read
  // a stale view of the other and claim the same rows. (spmm_csr_v2_core's mode 3
  // now keeps the same packed word in scorch_spmm_gen_cursor below; ht here serves
  // the tile-ijk kernel.)
  std::atomic<int> v;
  std::atomic<uint64_t> ht;
};

static inline uint64_t scorch_ht_pack(int head, int tail) {
  return (uint64_t)(uint32_t)head | ((uint64_t)(uint32_t)tail << 32);
}
static inline int scorch_ht_head(uint64_t x) {
  return (int)(uint32_t)(x & 0xffffffffu);
}
static inline int scorch_ht_tail(uint64_t x) { return (int)(uint32_t)(x >> 32); }

// Claim up to `chunk` rows from one range. FRONT is the owner's end, BACK is a
// thief's. False means the range is empty, and empty for good: head only rises and
// tail only falls, so no caller has to ask a second time.
static inline bool scorch_ht_claim(std::atomic<uint64_t>& ht, int chunk, bool front,
                                   int* out_begin, int* out_end) {
  uint64_t cur = ht.load(std::memory_order_relaxed);
  for (;;) {
    const int h = scorch_ht_head(cur), t = scorch_ht_tail(cur);
    if (h >= t) return false;
    int b, e;
    uint64_t nxt;
    if (front) {
      b = h; e = (h + chunk < t) ? h + chunk : t;
      nxt = scorch_ht_pack(e, t);
    } else {
      e = t; b = (t - chunk > h) ? t - chunk : h;
      nxt = scorch_ht_pack(h, b);
    }
    if (ht.compare_exchange_weak(cur, nxt, std::memory_order_relaxed,
                                 std::memory_order_relaxed)) {
      *out_begin = b; *out_end = e;
      return true;
    }
    // A failed exchange refreshed cur; retry against the view it handed back.
  }
}

// Mode 3's cursors live in memory owned by the CALLING thread across calls, and each
// worker writes its own -- not on the caller's stack, written by the caller.
//
// The steal search reads every other worker's cursor line, so at the end of a call each
// of those lines is cached by up to the whole team. On the stack, the caller then reuses
// that memory as soon as it returns -- pybind11, the interpreter -- and each first write
// to such a line waits for every other copy to be invalidated, one line after another.
// Measured on MKT (Zen4, 32-thread team; probe build with the placement switchable at
// run time, same binary, arms interleaved): 3.3-3.7 us per call spent OUTSIDE the
// kernel on every small matrix traced, against 0.3-1.7 us of difference inside the
// parallel region. Turning stealing off removed it, which made "no stealing" read
// 7-16% faster in back-to-back calls -- and 0.97-1.02 with up to 25 SuiteSparse cells
// per width more than 5% slower once A is evicted before each call, because eviction
// also removes the stale copies. Moving the cursors into persistent storage but still
// writing them from the caller moved most of the cost back into the setup (+0.45 us);
// letting each owner initialise its own line spreads the invalidations over the team
// and takes the setup to 0.02 us. Over the 200-matrix screening sample, on the 921
// cells where it applies: 1.140 gmean back to back (99% of cells faster, none slower
// by more than 5%) and 1.015 cold (none slower by more than 5%), outputs bit-identical.
//
// gen says which call a cursor's range belongs to: 2g while someone is writing the
// range for call g, 2g+1 once it is there. g is a per-calling-thread counter that only
// rises, so a cursor last touched by any earlier call -- including one made with more
// workers, which used entries this call does not -- can never read as current. ht is
// the same packed head|tail as scorch_spmm_cursor's and is claimed with the same
// scorch_ht_claim.
struct alignas(128) scorch_spmm_gen_cursor {
  std::atomic<uint64_t> ht{0};
  std::atomic<uint64_t> gen{0};
};
struct scorch_spmm_cursor_pool {
  uint64_t call = 0;
  int cap = 0;
  std::unique_ptr<scorch_spmm_gen_cursor[]> c;
};
// One pool per thread that LAUNCHES a SpMM; the workers only ever see the launcher's.
// Grown, never shrunk: a fresh array starts at gen 0, which is older than any call.
inline scorch_spmm_gen_cursor* scorch_spmm_cursors_for_call(int nsplit, uint64_t* call) {
  thread_local scorch_spmm_cursor_pool pool;
  if (nsplit > pool.cap) {
    const int cap = nsplit > 2 * pool.cap ? nsplit : 2 * pool.cap;
    pool.c.reset(new scorch_spmm_gen_cursor[cap]);
    pool.cap = cap;
  }
  *call = ++pool.call;
  return pool.c.get();
}
// Make cursor w hold this call's range, writing it if no one has. An owner (wait=true)
// always succeeds, waiting out a thief that is mid-write. A thief (wait=false) writes an
// untouched cursor itself -- so a worker the OS has not scheduled yet still has its rows
// taken -- but passes over one another thread is writing. The range written is the
// caller-supplied split, the same function every writer evaluates, so who writes it does
// not change it.
template <typename SplitAt>
static inline bool scorch_spmm_gen_ready(scorch_spmm_gen_cursor& c, uint64_t call,
                                         int w, const SplitAt& split_at, bool wait) {
  const uint64_t busy = 2 * call, ready = 2 * call + 1;
  uint64_t cur = c.gen.load(std::memory_order_acquire);
  if (cur == ready) return true;
  if (cur < busy && c.gen.compare_exchange_strong(cur, busy, std::memory_order_acq_rel,
                                                  std::memory_order_acquire)) {
    c.ht.store(scorch_ht_pack(split_at(w), split_at(w + 1)), std::memory_order_relaxed);
    c.gen.store(ready, std::memory_order_release);
    return true;
  }
  if (!wait) return c.gen.load(std::memory_order_acquire) == ready;
  while (c.gen.load(std::memory_order_acquire) != ready) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
  }
  return true;
}
