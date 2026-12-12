// Products of a block-sparse matrix with a dense one, read block by block.
//
// The sparse operand A (rows x cols) is stored as PyTorch's BSR stores it: its block rows
// dense (crow, block_rows + 1 entries), the blocks of each block row compressed (col, the
// block-column index of each block), and each block a dense br x bc array of values, in
// row-major order (inner = row) or column-major order (inner = column). A BSC operand is
// read through a permutation of its blocks into block-row order (bsc_block_rows); its
// values are not moved. No value is copied and no index array is converted: the kernels
// read the arrays where the caller's tensor holds them.
//
// bsr_matmul computes C = A @ B for a dense B (cols x k, row-major, leading dimension
// ldb) into a dense C (rows x k, row-major, leading dimension ldc), overwriting C. For
// each block row, each group of MR of its rows and each strip of NW columns of B, an
// MR x NW tile of C is accumulated over every block of the block row and stored once.
// MR, NW and, for the common block widths, bc are compile-time constants, so the compiler
// unrolls a block's columns and keeps the tile in vector registers. bsr_matvec computes
// y = A @ x the same way with one column; for the common block shapes the whole block is
// a compile-time loop nest, which the compiler vectorizes.
//
// Threads own contiguous ranges of block rows that hold about the same work (each stored
// block counts bc units and each block row one more for its stores) and take block rows from
// the back of another's range once theirs is done (over_segments).
//
// Callers pass raw pointers, extents and the number of threads (blocked_ops.cpp computes it:
// for the products with scorch_nthreads, as the CSR kernels do, and for the elementwise
// kernels with scorch_blocked_team's per-host tables); nothing here takes a tensor.
#ifndef SCORCH_BSR_H
#define SCORCH_BSR_H

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "work_stealing.h"  // scorch_spmm_chunk, scorch_ht_claim, scorch_spmm_gen_cursor

#define SCORCH_BSR_RESTRICT __restrict__

namespace scorch_blocked {

// Vector register width in bytes for the target the module is compiled for (-march=native).
#if defined(__AVX512F__)
constexpr int kVectorBytes = 64;
#elif defined(__AVX__)
constexpr int kVectorBytes = 32;
#else
constexpr int kVectorBytes = 16;  // NEON, SSE
#endif

// Vectors per strip of a tile row: AArch64 has 32 vector registers and x86 (AVX2) 16, so
// a 4-row tile keeps 16 or 8 accumulators.
#if defined(__aarch64__) || defined(__AVX512F__)
constexpr int kStripVectors = 4;
#else
constexpr int kStripVectors = 2;
#endif

template <typename T>
constexpr int strip_width() {
  return kStripVectors * (kVectorBytes / (int)sizeof(T));
}

// Block-row bounds of `parts` ranges of about equal work: range t is
// [bounds[t], bounds[t + 1]). Work before block row i is (crow[i] - crow[0]) * bc + i.
template <typename I>
inline void block_row_bounds(const I* crow, long block_rows, long bc, int parts,
                             std::vector<long>& bounds) {
  bounds.assign((size_t)parts + 1, 0);
  bounds[parts] = block_rows;
  const long base = (long)crow[0];
  const long total = ((long)crow[block_rows] - base) * bc + block_rows;
  for (int t = 1; t < parts; ++t) {
    const long target = total / parts * t + (total % parts) * t / parts;
    long lo = bounds[t - 1], hi = block_rows;  // first i with work(i) >= target
    while (lo < hi) {
      const long mid = lo + (hi - lo) / 2;
      if (((long)crow[mid] - base) * bc + mid < target)
        lo = mid + 1;
      else
        hi = mid;
    }
    bounds[t] = lo;
  }
}

// Runs a loop over the segments [0, nseg) of a block matrix (its block rows, or a BSC matrix's
// block columns) on nthreads workers.
//
// Each worker owns a contiguous range of segments of about equal weight, as block_row_bounds
// weighs them (`unit` per block and one per segment), and claims segments from its front; a
// worker whose range is finished claims from the back of another's (scorch_ht_claim,
// work_stealing.h). A claim is scorch_spmm_chunk's width for the loop's work, work_per_block
// per block. This is the CSR SpMM's row partition (spmm_csr_v2_core's default, partition mode
// 3), with the same per-worker cursors: an owner keeps its segments from call to call, so its
// part of the operands stays in its caches, and a core that finishes early takes over the
// last segments of a slower one, where a fixed split waits for them. On a host whose cores run
// at two speeds (an Intel Core i9-14900K's 8 performance and 16 efficiency cores) the fixed
// split made the products at 16 threads slower than at 8 on most cells.
//
// Every segment is computed whole by one claim, so a result does not depend on which worker
// computed what. per_worker(claim) runs once on each worker; claim(s0, s1) sets the next range
// and returns false when none is left. A matrix with more segments than the cursors' 32-bit
// positions hold takes block_row_bounds' fixed split.
//
// SegmentSplit and SegmentClaimer are its two parts, for a parallel region that does other
// work before its loop (pair_in_one_region): the per-call cursors come from the thread that
// launches the region, before it, and each worker makes its claimer once comp is final.

// The boundaries of `parts` ranges of segments of about equal weight, as block_row_bounds
// weighs them: range w is [(*this)(w), (*this)(w + 1)).
template <typename I>
struct SegmentSplit {
  const I* comp;
  long nseg, unit, base, total;
  int parts;
  SegmentSplit(const I* comp_, long nseg_, long unit_, int parts_)
      : comp(comp_),
        nseg(nseg_),
        unit(unit_),
        base((long)comp_[0]),
        total(((long)comp_[nseg_] - (long)comp_[0]) * unit_ + nseg_),
        parts(parts_) {}
  int operator()(int w) const {
    if (w <= 0) return 0;
    if (w >= parts) return (int)nseg;
    const long target = total / parts * w + (total % parts) * w / parts;
    long lo = 0, hi = nseg;  // the first segment whose weight before it reaches target
    while (lo < hi) {
      const long mid = lo + (hi - lo) / 2;
      if (((long)comp[mid] - base) * unit + mid < target)
        lo = mid + 1;
      else
        hi = mid;
    }
    return (int)lo;
  }
};

// Worker `me` of `team`'s claims over a split's ranges with one call's cursors: its own
// ranges me, me + team, ... from the front, then the others' from the back.
template <typename Split>
class SegmentClaimer {
 public:
  SegmentClaimer(const Split& split, scorch_spmm_gen_cursor* cursors, uint64_t call, int chunk,
                 int me, int team)
      : split_(split), cursors_(cursors), call_(call), chunk_(chunk), me_(me), team_(team),
        own_(me) {}
  bool operator()(long& s0, long& s1) {
    const int nsplit = split_.parts;
    int b = 0, e = 0;
    for (; own_ < nsplit; own_ += team_) {
      if (scorch_spmm_gen_ready(cursors_[own_], call_, own_, split_, true) &&
          scorch_ht_claim(cursors_[own_].ht, chunk_, true, &b, &e)) {
        s0 = b;
        s1 = e;
        return true;
      }
    }
    for (; victim_ < nsplit; ++victim_) {
      const int w = (me_ + victim_) % nsplit;
      if (scorch_spmm_gen_ready(cursors_[w], call_, w, split_, false) &&
          scorch_ht_claim(cursors_[w].ht, chunk_, false, &b, &e)) {
        s0 = b;
        s1 = e;
        return true;
      }
    }
    return false;
  }

 private:
  const Split& split_;
  scorch_spmm_gen_cursor* cursors_;
  uint64_t call_;
  int chunk_, me_, team_;
  int own_;         // the next of this worker's ranges
  int victim_ = 1;  // the next range to steal from, at offset victim_ from me_
};

template <typename I, typename PerWorker>
static void over_segments(const I* comp, long nseg, long unit, long work_per_block, int nthreads,
                          PerWorker per_worker) {
  if (nthreads <= 1 || nseg <= 1) {
    bool left = true;
    per_worker([&](long& s0, long& s1) {
      if (!left) return false;
      left = false;
      s0 = 0;
      s1 = nseg;
      return true;
    });
    return;
  }
  const int nsplit = nthreads;
  if (nseg > (long)std::numeric_limits<int>::max()) {
    std::vector<long> bounds;
    block_row_bounds(comp, nseg, unit, nsplit, bounds);
#pragma omp parallel num_threads(nsplit)
    {
      const int team = omp_get_num_threads();
      int own = omp_get_thread_num();  // the next of this worker's ranges: me, me + team, ...
      per_worker([&](long& s0, long& s1) {
        for (; own < nsplit; own += team) {
          if (bounds[own] < bounds[own + 1]) {
            s0 = bounds[own];
            s1 = bounds[own + 1];
            own += team;
            return true;
          }
        }
        return false;
      });
    }
    return;
  }
  const long blocks = (long)comp[nseg] - (long)comp[0];
  uint64_t call = 0;
  scorch_spmm_gen_cursor* cursors = scorch_spmm_cursors_for_call(nsplit, &call);
  const int chunk = scorch_spmm_chunk(nseg, blocks > 0 ? blocks : 1, work_per_block, nsplit);
  const SegmentSplit<I> split(comp, nseg, unit, nsplit);
#pragma omp parallel num_threads(nsplit)
  {
    SegmentClaimer<SegmentSplit<I>> claim(split, cursors, call, chunk, omp_get_thread_num(),
                                          omp_get_num_threads());
    per_worker([&](long& s0, long& s1) { return claim(s0, s1); });
  }
}

// over_segments with body(s0, s1) for each claim.
template <typename I, typename Body>
static void over_claims(const I* comp, long nseg, long unit, long work_per_block, int nthreads,
                        Body body) {
  over_segments(comp, nseg, unit, work_per_block, nthreads, [&](auto claim) {
    long s0 = 0, s1 = 0;
    while (claim(s0, s1)) body(s0, s1);
  });
}

// The block at stored position p: its own position, or its position in storage when the
// blocks are read through a permutation (a BSC operand).
template <bool Permuted, typename I>
static inline long stored_block(const I* perm, long p) {
  if constexpr (Permuted)
    return (long)perm[p];
  else
    return p;
}

// One MR x width tile of C (rows r0 .. r0 + MR of block row i, columns n0 .. n0 + width),
// accumulated over the blocks p0 .. p1 of the block row. Width is NW, or less in the last
// strip (Tail). C_block is where block row i's results start: entry (r, n) of the block row
// is C_block[r * ldc + n], or C_block[n * ldc + r] when C is stored transposed
// (TransposedC: the caller wants C's transpose, row-major).
template <typename T, typename I, int MR, int BC, bool ColumnInner, bool Permuted, bool Tail,
          bool TransposedC>
static inline void tile(const I* SCORCH_BSR_RESTRICT col, const I* perm, long p0, long p1,
                        const T* SCORCH_BSR_RESTRICT values, int br, int bc_runtime, int r0,
                        const T* SCORCH_BSR_RESTRICT B, long ldb, long n0, int width,
                        T* SCORCH_BSR_RESTRICT C_block, long ldc) {
  constexpr int NW = strip_width<T>();
  const int bc = BC ? BC : bc_runtime;
  const long block_values = (long)br * bc;
  const int w = Tail ? width : NW;
  T acc[MR][NW];
  for (int r = 0; r < MR; ++r)
    for (int n = 0; n < NW; ++n) acc[r][n] = T(0);
  for (long p = p0; p < p1; ++p) {
    const T* block = values + stored_block<Permuted>(perm, p) * block_values;
    const T* b = B + (long)col[p] * bc * ldb + n0;
    for (int c = 0; c < bc; ++c) {
      const T* brow = b + (long)c * ldb;
      for (int r = 0; r < MR; ++r) {
        const T a = ColumnInner ? block[(long)c * br + r0 + r] : block[(long)(r0 + r) * bc + c];
        if constexpr (Tail) {
          for (int n = 0; n < w; ++n) acc[r][n] += a * brow[n];
        } else {
#pragma omp simd
          for (int n = 0; n < NW; ++n) acc[r][n] += a * brow[n];
        }
      }
    }
  }
  if constexpr (TransposedC) {
    for (int n = 0; n < w; ++n) {
      T* out = C_block + (long)(n0 + n) * ldc + r0;
      for (int r = 0; r < MR; ++r) out[r] = acc[r][n];
    }
  } else {
    for (int r = 0; r < MR; ++r) {
      T* out = C_block + (long)(r0 + r) * ldc + n0;
      for (int n = 0; n < w; ++n) out[n] = acc[r][n];
    }
  }
}

// Block rows [i0, i1) of C = A @ B (of C's transpose when TransposedC).
template <typename T, typename I, int MR, int BC, bool ColumnInner, bool Permuted,
          bool TransposedC>
static void matmul_rows(const I* crow, const I* col, const I* perm, const T* values, int br,
                        int bc, const T* B, long ldb, long k, T* C, long ldc, long i0, long i1) {
  constexpr int NW = strip_width<T>();
  const long full = k / NW * NW;
  for (long i = i0; i < i1; ++i) {
    const long p0 = (long)crow[i], p1 = (long)crow[i + 1];
    T* C_block = TransposedC ? C + i * br : C + i * br * ldc;
    if (p0 == p1) {
      if constexpr (TransposedC) {
        for (long n = 0; n < k; ++n) std::memset(C_block + n * ldc, 0, sizeof(T) * br);
      } else {
        for (int r = 0; r < br; ++r) std::memset(C_block + (long)r * ldc, 0, sizeof(T) * k);
      }
      continue;
    }
    for (int r0 = 0; r0 < br; r0 += MR) {
      long n0 = 0;
      for (; n0 < full; n0 += NW)
        tile<T, I, MR, BC, ColumnInner, Permuted, false, TransposedC>(
            col, perm, p0, p1, values, br, bc, r0, B, ldb, n0, NW, C_block, ldc);
      if (n0 < k)
        tile<T, I, MR, BC, ColumnInner, Permuted, true, TransposedC>(
            col, perm, p0, p1, values, br, bc, r0, B, ldb, n0, (int)(k - n0), C_block, ldc);
    }
  }
}

// Block rows [i0, i1) of y = A @ x, for a block shape known at compile time (BR, BC > 0)
// or given at run time (BR = BC = 0; then rows are taken MR_RUNTIME at a time).
template <typename T, typename I, int BR, int BC, bool ColumnInner, bool Permuted>
static void matvec_rows(const I* crow, const I* col, const I* perm, const T* values,
                        int br_runtime, int bc_runtime, const T* x, T* y, long i0, long i1) {
  constexpr int MR_RUNTIME = 8;
  const int br = BR ? BR : br_runtime;
  const int bc = BC ? BC : bc_runtime;
  const long block_values = (long)br * bc;
  constexpr int ROWS = BR ? BR : MR_RUNTIME;
  for (long i = i0; i < i1; ++i) {
    const long p0 = (long)crow[i], p1 = (long)crow[i + 1];
    for (int r0 = 0; r0 < br; r0 += ROWS) {
      const int rows = (br - r0 < ROWS) ? br - r0 : ROWS;
      T acc[ROWS];
      for (int r = 0; r < ROWS; ++r) acc[r] = T(0);
      for (long p = p0; p < p1; ++p) {
        const T* block = values + stored_block<Permuted>(perm, p) * block_values;
        const T* xs = x + (long)col[p] * bc;
        if constexpr (ColumnInner) {
          for (int c = 0; c < bc; ++c) {
            const T xc = xs[c];
            const T* column = block + (long)c * br + r0;
            for (int r = 0; r < (BR ? ROWS : rows); ++r) acc[r] += column[r] * xc;
          }
        } else {
          for (int r = 0; r < (BR ? ROWS : rows); ++r) {
            const T* row = block + (long)(r0 + r) * bc;
            T sum = T(0);
            for (int c = 0; c < bc; ++c) sum += row[c] * xs[c];
            acc[r] += sum;
          }
        }
      }
      T* out = y + i * br + r0;
      for (int r = 0; r < rows; ++r) out[r] = acc[r];
    }
  }
}

// y = A @ x for row-major blocks of a shape known at compile time, in vector registers.
//
// matvec_rows computes each row of a block as a dot product with x's slice, and so reduces
// across a vector's lanes once per row of every block. Here a block row's partial sums stay
// in vectors across all of its blocks and are reduced once, at its end. A block's values are
// contiguous, so its vectors are read in storage order:
// - when a vector holds whole rows (bc divides its lanes, G = lanes / bc rows each), vector a
//   of every block adds into accumulator a, multiplied by x's slice repeated G times;
// - when a row holds whole vectors (lanes divide bc), each row keeps one accumulator, which
//   takes the products of the row's vectors with the matching vectors of x's slice.
// A block row with few accumulators and at least 2U blocks keeps U sets of them, used by
// successive blocks in turn, so that the multiply-adds of several blocks are in flight at once.
// The vectors are as wide as the target's registers, or narrower for a block smaller than one.
// matvec_rows takes the other shapes: one that no width divides evenly (3 x 3 blocks), blocks
// smaller than 16 bytes, rows of more than four vectors, whose dot products spread the
// reduction across enough multiply-adds (on an Apple M5, 32 x 32 float32 and 16 x 16 float64
// blocks ran 6 to 34% slower here), and blocks needing more than two passes over a block row
// (32 x 32 float32 blocks on AVX2: up to 21% slower at one block a row, where the per-row
// reductions save nothing and each pass costs its setup).

// Accumulators a pass over a block row keeps: half the vector registers.
#if defined(__aarch64__) || defined(__AVX512F__)
constexpr int kMatvecAccumulators = 16;
#else
constexpr int kMatvecAccumulators = 8;
#endif

// The vector width in bytes matvec_rows_vector uses for br x bc blocks of T: the widest of the
// target's width, half of it and a quarter of it, down to 16 bytes, that a block holds a whole
// number of and that either divides a row or is divided by it, a row holding at most four
// vectors and a block row taking at most two passes; 0 for none.
template <typename T, int BR, int BC>
constexpr int matvec_vector_bytes() {
  if (BR <= 0 || BC <= 0) return 0;
  const int block = BR * BC * (int)sizeof(T);
  for (int bytes = kVectorBytes; bytes >= 16; bytes /= 2) {
    const int count = bytes / (int)sizeof(T);
    if (block % bytes != 0) continue;
    const int accumulators = count % BC == 0 ? BR * BC / count : BR;
    if ((count % BC == 0 || (BC % count == 0 && BC / count <= 4)) &&
        accumulators <= 2 * kMatvecAccumulators)
      return bytes;
  }
  return 0;
}

// x's slice of bc values repeated across a vector of VB bytes (bc dividing its lanes). A slice
// of 4 or 8 bytes is read as one integer and broadcast, which GCC compiles to one load and one
// broadcast; set lane by lane it inserted each value in turn.
template <typename T, int BC, int VB>
static inline auto repeated_slice(const T* xs) {
  typedef T vec __attribute__((vector_size(VB)));
  constexpr int L = VB / (int)sizeof(T);
  constexpr int W = BC * (int)sizeof(T);
  vec out;
  if constexpr (W == L * (int)sizeof(T)) {
    std::memcpy(&out, xs, VB);
  } else if constexpr (W == 8 || W == 4) {
    typedef std::conditional_t<W == 8, std::uint64_t, std::uint32_t> word;
    typedef word words __attribute__((vector_size(VB)));
    word bits;
    std::memcpy(&bits, xs, W);
    const words spread = words{} + bits;
    std::memcpy(&out, &spread, VB);
  } else {
    for (int j = 0; j < L; ++j) out[j] = xs[j % BC];
  }
  return out;
}

template <typename T, typename I, int BR, int BC, bool Permuted>
static void matvec_rows_vector(const I* crow, const I* col, const I* perm, const T* values,
                               const T* SCORCH_BSR_RESTRICT x, T* SCORCH_BSR_RESTRICT y, long i0,
                               long i1) {
  constexpr int VB = matvec_vector_bytes<T, BR, BC>();
  static_assert(VB > 0, "matvec_rows_vector: no vector width divides this block shape");
  typedef T vec __attribute__((vector_size(VB)));
  constexpr int L = VB / (int)sizeof(T);
  constexpr bool kWholeRows = L % BC == 0;
  constexpr int G = kWholeRows ? L / BC : 1;      // rows a vector holds
  constexpr int S = kWholeRows ? 1 : BC / L;      // vectors a row holds
  constexpr int NA = kWholeRows ? BR / G : BR;    // accumulators: vectors a block holds, or rows
  constexpr int PASS = NA < kMatvecAccumulators ? NA : kMatvecAccumulators;
  static_assert(NA % PASS == 0, "matvec_rows_vector: passes must cover the block");
  constexpr int U = PASS >= kMatvecAccumulators / 2 ? 1 : kMatvecAccumulators / 2 / PASS;
  constexpr long BV = (long)BR * BC;
  auto load = [](const T* at) {
    vec v;
    std::memcpy(&v, at, VB);
    return v;
  };
  for (long i = i0; i < i1; ++i) {
    const long p0 = (long)crow[i], p1 = (long)crow[i + 1];
    T* out = y + i * BR;
    if (p0 == p1) {  // no blocks: nothing to reduce
      for (int r = 0; r < BR; ++r) out[r] = T(0);
      continue;
    }
    for (int a0 = 0; a0 < NA; a0 += PASS) {
      vec acc[PASS];
      for (int a = 0; a < PASS; ++a) acc[a] = vec{};
      auto add_block = [&](vec* sums, long p) {
        const T* block = values + stored_block<Permuted>(perm, p) * BV;
        const T* xs = x + (long)col[p] * BC;
        if constexpr (kWholeRows) {
          const vec xp = repeated_slice<T, BC, VB>(xs);
          for (int a = 0; a < PASS; ++a) sums[a] += load(block + (long)(a0 + a) * L) * xp;
        } else {
          vec xv[S];
          for (int t = 0; t < S; ++t) xv[t] = load(xs + t * L);
          for (int a = 0; a < PASS; ++a) {
            const T* row = block + (long)(a0 + a) * BC;
            for (int t = 0; t < S; ++t) sums[a] += load(row + t * L) * xv[t];
          }
        }
      };
      long p = p0;
      if constexpr (U > 1) {
        if (p1 - p0 >= 2 * U) {
          vec more[U - 1][PASS];
          for (int u = 0; u < U - 1; ++u)
            for (int a = 0; a < PASS; ++a) more[u][a] = vec{};
          for (; p + U <= p1; p += U) {
            add_block(acc, p);
            for (int u = 1; u < U; ++u) add_block(more[u - 1], p + u);
          }
          for (int u = 0; u < U - 1; ++u)
            for (int a = 0; a < PASS; ++a) acc[a] += more[u][a];
        }
      }
      for (; p < p1; ++p) add_block(acc, p);
      for (int a = 0; a < PASS; ++a) {
        for (int q = 0; q < G; ++q) {
          T sum = T(0);
          for (int c = 0; c < L / G; ++c) sum += acc[a][q * (L / G) + c];
          out[(a0 + a) * G + q] = sum;
        }
      }
    }
  }
}

// Runs body(i0, i1) over ranges of block rows on nthreads workers (over_segments), for a
// product doing work_per_block multiply-adds per block.
template <typename I, typename Body>
static void over_block_rows(const I* crow, long block_rows, long bc, long work_per_block,
                            int nthreads, Body body) {
  over_claims(crow, block_rows, bc, work_per_block, nthreads, body);
}

// Picks the compile-time block width (0: run time) and row group for matmul_rows.
template <typename T, typename I, bool ColumnInner, bool Permuted, bool TransposedC>
static void matmul_dispatch(const I* crow, const I* col, const I* perm, const T* values,
                            long block_rows, int br, int bc, const T* B, long ldb, long k, T* C,
                            long ldc, int nthreads) {
  auto run = [&](auto mr, auto bcc) {
    constexpr int MR = decltype(mr)::value;
    constexpr int BCC = decltype(bcc)::value;
    over_block_rows(crow, block_rows, bc, (long)br * bc * (k < 16 ? 16 : k), nthreads,
                    [&](long i0, long i1) {
      matmul_rows<T, I, MR, BCC, ColumnInner, Permuted, TransposedC>(
          crow, col, perm, values, br, bc, B, ldb, k, C, ldc, i0, i1);
    });
  };
  auto with_mr = [&](auto bcc) {
    if (br % 4 == 0)
      run(std::integral_constant<int, 4>{}, bcc);
    else if (br % 3 == 0)
      run(std::integral_constant<int, 3>{}, bcc);
    else if (br % 2 == 0)
      run(std::integral_constant<int, 2>{}, bcc);
    else
      run(std::integral_constant<int, 1>{}, bcc);
  };
  switch (bc) {
    case 1: with_mr(std::integral_constant<int, 1>{}); break;
    case 2: with_mr(std::integral_constant<int, 2>{}); break;
    case 3: with_mr(std::integral_constant<int, 3>{}); break;
    case 4: with_mr(std::integral_constant<int, 4>{}); break;
    case 8: with_mr(std::integral_constant<int, 8>{}); break;
    case 16: with_mr(std::integral_constant<int, 16>{}); break;
    default: with_mr(std::integral_constant<int, 0>{}); break;
  }
}

template <typename T, typename I, bool ColumnInner, bool Permuted>
static void matvec_dispatch(const I* crow, const I* col, const I* perm, const T* values,
                            long block_rows, int br, int bc, const T* x, T* y, int nthreads) {
  auto run = [&](auto brc, auto bcc) {
    constexpr int BRC = decltype(brc)::value;
    constexpr int BCC = decltype(bcc)::value;
    over_block_rows(crow, block_rows, bc, (long)br * bc, nthreads, [&](long i0, long i1) {
      if constexpr (!ColumnInner && matvec_vector_bytes<T, BRC, BCC>() > 0)
        matvec_rows_vector<T, I, BRC, BCC, Permuted>(crow, col, perm, values, x, y, i0, i1);
      else
        matvec_rows<T, I, BRC, BCC, ColumnInner, Permuted>(crow, col, perm, values, br, bc, x,
                                                           y, i0, i1);
    });
  };
  if (br == bc) {
    switch (br) {
      case 1: run(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}); return;
      case 2: run(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); return;
      case 3: run(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{}); return;
      case 4: run(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}); return;
      case 8: run(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}); return;
      case 16: run(std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{}); return;
      case 32: run(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{}); return;
      default: break;
    }
  }
  run(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
}

// The block-row order of a BSC operand's blocks: for block columns ccol (block_cols + 1
// entries) and block-row indices row, the block-row pointers crow (block_rows + 1), each
// block's block-column index col and its stored position perm, in block-row order and,
// within a block row, ascending block column. A stable counting sort, O(blocks + block
// rows): with nthreads > 1 each thread counts the block rows of a contiguous range of the
// stored blocks, the per-thread offsets come from one prefix pass over block rows, and each
// thread then places its own range, so the order within a block row is the stored order.
template <typename I>
inline void bsc_block_rows(const I* ccol, const I* row, long block_cols, long block_rows,
                           std::vector<I>& crow, std::vector<I>& col, std::vector<I>& perm,
                           int nthreads = 1) {
  const long base = (long)ccol[0];
  const long blocks = (long)ccol[block_cols] - base;
  crow.assign((size_t)block_rows + 1, 0);
  col.resize((size_t)blocks);
  perm.resize((size_t)blocks);
  // One count array per thread; the threads stop at what one cache can hold well.
  const long per_thread = block_rows + 1;
  int parts = nthreads;
  if (parts > 1 && blocks / parts < 4096) parts = (int)(blocks / 4096);
  if (parts > 1 && (long)parts * per_thread > (1L << 24)) parts = (int)((1L << 24) / per_thread);
  if (parts < 1) parts = 1;
  // The block column of stored position p: the j with ccol[j] - base <= p < ccol[j + 1] - base.
  auto column_of = [&](long p) {
    long lo = 0, hi = block_cols - 1;
    while (lo < hi) {
      const long mid = lo + (hi - lo + 1) / 2;
      if ((long)ccol[mid] - base <= p)
        lo = mid;
      else
        hi = mid - 1;
    }
    return lo;
  };
  auto place = [&](long p0, long p1, I* next) {
    if (p0 >= p1) return;
    long j = column_of(p0);
    for (long p = p0; p < p1; ++p) {
      while ((long)ccol[j + 1] - base <= p) ++j;
      const I at = next[(size_t)row[p]]++;
      col[(size_t)at] = (I)j;
      perm[(size_t)at] = (I)p;
    }
  };
  if (parts == 1) {
    for (long p = 0; p < blocks; ++p) ++crow[(size_t)row[p] + 1];
    for (long i = 0; i < block_rows; ++i) crow[i + 1] += crow[i];
    std::vector<I> next(crow.begin(), crow.end() - 1);
    place(0, blocks, next.data());
    return;
  }
  std::vector<I> counts((size_t)parts * per_thread, 0);
  auto range = [&](int t, long& p0, long& p1) {
    p0 = blocks / parts * t + std::min<long>(t, blocks % parts);
    p1 = p0 + blocks / parts + (t < blocks % parts ? 1 : 0);
  };
#pragma omp parallel num_threads(parts)
  {
    const int t = omp_get_thread_num();
    long p0, p1;
    range(t, p0, p1);
    I* count = counts.data() + (size_t)t * per_thread;
    for (long p = p0; p < p1; ++p) ++count[(size_t)row[p]];
#pragma omp barrier
#pragma omp single
    {
      // Block row i's start, then each thread's first slot in it, in thread order.
      long start = 0;
      for (long i = 0; i < block_rows; ++i) {
        crow[(size_t)i] = (I)start;
        for (int u = 0; u < parts; ++u) {
          I& c = counts[(size_t)u * per_thread + (size_t)i];
          const I n = c;
          c = (I)start;
          start += (long)n;
        }
      }
      crow[(size_t)block_rows] = (I)start;
    }
    place(p0, p1, count);
  }
}

// C = A @ B for A in BSR (Permuted = false) or read through bsc_block_rows (Permuted =
// true). B: cols x k row-major (ldb). C: rows x k row-major (ldc), or, with transposed_c,
// C's transpose, k x rows row-major (ldc). Overwritten.
template <typename T, typename I>
void bsr_matmul(const I* crow, const I* col, const I* perm, const T* values, long block_rows,
                int br, int bc, bool column_inner, const T* B, long ldb, long k, T* C, long ldc,
                bool transposed_c, int nthreads) {
  auto run = [&](auto column, auto permuted, auto transposed) {
    matmul_dispatch<T, I, decltype(column)::value, decltype(permuted)::value,
                    decltype(transposed)::value>(crow, col, perm, values, block_rows, br, bc, B,
                                                 ldb, k, C, ldc, nthreads);
  };
  auto with_transposed = [&](auto column, auto permuted) {
    if (transposed_c)
      run(column, permuted, std::true_type{});
    else
      run(column, permuted, std::false_type{});
  };
  auto with_permuted = [&](auto column) {
    if (perm != nullptr)
      with_transposed(column, std::true_type{});
    else
      with_transposed(column, std::false_type{});
  };
  if (column_inner)
    with_permuted(std::true_type{});
  else
    with_permuted(std::false_type{});
}

// y = A @ x, as bsr_matmul with one column.
template <typename T, typename I>
void bsr_matvec(const I* crow, const I* col, const I* perm, const T* values, long block_rows,
                int br, int bc, bool column_inner, const T* x, T* y, int nthreads) {
  if (perm == nullptr) {
    if (column_inner)
      matvec_dispatch<T, I, true, false>(crow, col, perm, values, block_rows, br, bc, x, y,
                                         nthreads);
    else
      matvec_dispatch<T, I, false, false>(crow, col, perm, values, block_rows, br, bc, x, y,
                                          nthreads);
  } else {
    if (column_inner)
      matvec_dispatch<T, I, true, true>(crow, col, perm, values, block_rows, br, bc, x, y,
                                        nthreads);
    else
      matvec_dispatch<T, I, false, true>(crow, col, perm, values, block_rows, br, bc, x, y,
                                         nthreads);
  }
}

// ---------------------------------------------------------------------------------------
// The transposed product read in storage order (scatter).
//
// C = A^T @ B for an A stored as segments (comp, nseg + 1 entries) of blocks whose other
// index is idx: segment s holds the blocks of A's block row s (BSR) and block p sits in
// block column idx[p]. So C's rows are A's columns: block p adds its transpose times B's
// rows s * in_size .. into C's rows idx[p] * out_size ... Element (a, b) of a block, a
// along C's rows (out_size) and b along B's rows (in_size), is v[a * in_size + b]
// (OutMajor) or v[b * out_size + a]. A is read once, in the order it is stored: no sort and
// no permutation, at the cost of a read and a write of C's rows for every block, where the
// gather (bsr_matmul through bsc_block_rows) writes each row of C once.
//
// Matrices: each thread owns a range of C's columns (whole strips of NW) and walks every
// block, so no two threads write one entry. Vectors: each thread takes a range of segments
// into a private copy of C, and the copies are summed.

template <typename T, int OUT, int IN, bool OutMajor>
static inline T scatter_element(const T* v, int out_size, int in_size, int a, int b) {
  const int o = OUT ? OUT : out_size;
  const int i = IN ? IN : in_size;
  return OutMajor ? v[(long)a * i + b] : v[(long)b * o + a];
}

// Columns n0 .. n0 + width of C's rows out .. out + out_size, plus block v's transpose
// times B's rows in .. in + in_size.
template <typename T, int MR, int OUT, int IN, bool OutMajor, bool Tail>
static inline void scatter_strip(const T* SCORCH_BSR_RESTRICT v, int out_size, int in_size,
                                 const T* SCORCH_BSR_RESTRICT B_rows, long ldb,
                                 T* SCORCH_BSR_RESTRICT C_rows, long ldc, long n0, int width) {
  constexpr int NW = strip_width<T>();
  const int o = OUT ? OUT : out_size;
  const int in = IN ? IN : in_size;
  const int w = Tail ? width : NW;
  for (int a0 = 0; a0 < o; a0 += MR) {
    T acc[MR][NW];
    for (int a = 0; a < MR; ++a) {
      const T* c = C_rows + (long)(a0 + a) * ldc + n0;
      for (int n = 0; n < w; ++n) acc[a][n] = c[n];
    }
    for (int b = 0; b < in; ++b) {
      const T* brow = B_rows + (long)b * ldb + n0;
      for (int a = 0; a < MR; ++a) {
        const T x = scatter_element<T, OUT, IN, OutMajor>(v, o, in, a0 + a, b);
        if constexpr (Tail) {
          for (int n = 0; n < w; ++n) acc[a][n] += x * brow[n];
        } else {
#pragma omp simd
          for (int n = 0; n < NW; ++n) acc[a][n] += x * brow[n];
        }
      }
    }
    for (int a = 0; a < MR; ++a) {
      T* c = C_rows + (long)(a0 + a) * ldc + n0;
      for (int n = 0; n < w; ++n) c[n] = acc[a][n];
    }
  }
}

// C (zeroed) += A^T @ B over columns [c0, c1) of every row.
template <typename T, typename I, int MR, int OUT, int IN, bool OutMajor>
static void scatter_columns(const I* comp, const I* idx, const T* values, long nseg,
                            int out_size, int in_size, const T* B, long ldb, T* C, long ldc,
                            long c0, long c1) {
  constexpr int NW = strip_width<T>();
  const int o = OUT ? OUT : out_size;
  const int in = IN ? IN : in_size;
  const long block_values = (long)o * in;
  const long base = (long)comp[0];
  for (long s = 0; s < nseg; ++s) {
    const T* B_rows = B + s * in * ldb;
    for (long p = (long)comp[s]; p < (long)comp[s + 1]; ++p) {
      const T* v = values + (p - base) * block_values;
      T* C_rows = C + (long)idx[p] * o * ldc;
      long n0 = c0;
      for (; n0 + NW <= c1; n0 += NW)
        scatter_strip<T, MR, OUT, IN, OutMajor, false>(v, o, in, B_rows, ldb, C_rows, ldc, n0,
                                                       NW);
      if (n0 < c1)
        scatter_strip<T, MR, OUT, IN, OutMajor, true>(v, o, in, B_rows, ldb, C_rows, ldc, n0,
                                                      (int)(c1 - n0));
    }
  }
}

// The block loops of the vector scatter, over pointers that do not overlap (the output
// vector, or a thread's copy of it, and the operand's values and the input vector): the
// restrict parameters let the compiler combine a loop it unrolls fully into vector
// instructions, as for the sum's block loops below.
template <typename T, int N>
static inline T dot_block(const T* SCORCH_BSR_RESTRICT a, const T* SCORCH_BSR_RESTRICT b,
                          int n) {
  const int count = N ? N : n;
  T sum = T(0);
  for (int e = 0; e < count; ++e) sum += a[e] * b[e];
  return sum;
}

template <typename T, int N>
static inline void axpy_block(T* SCORCH_BSR_RESTRICT y, const T* SCORCH_BSR_RESTRICT v, T x,
                              int n) {
  const int count = N ? N : n;
  for (int e = 0; e < count; ++e) y[e] += v[e] * x;
}

// y (zeroed) += A^T @ x over segments [s0, s1).
template <typename T, typename I, int OUT, int IN, bool OutMajor>
static void scatter_vector(const I* comp, const I* idx, const T* values, int out_size,
                           int in_size, const T* x, T* y, long s0, long s1) {
  const int o = OUT ? OUT : out_size;
  const int in = IN ? IN : in_size;
  const long block_values = (long)o * in;
  const long base = (long)comp[0];
  for (long s = s0; s < s1; ++s) {
    const T* xs = x + s * in;
    for (long p = (long)comp[s]; p < (long)comp[s + 1]; ++p) {
      const T* v = values + (p - base) * block_values;
      T* ys = y + (long)idx[p] * o;
      if constexpr (OutMajor) {
        // v[a * in + b]: each output entry is a dot product with a contiguous row.
        for (int a = 0; a < o; ++a) ys[a] += dot_block<T, IN>(v + (long)a * in, xs, in);
      } else {
        // v[b * o + a]: each input entry scales a contiguous column into the outputs.
        for (int b = 0; b < in; ++b) axpy_block<T, OUT>(ys, v + (long)b * o, xs[b], o);
      }
    }
  }
}

template <typename T, typename I, int OUT, int IN, bool OutMajor>
static void scatter_run(const I* comp, const I* idx, const T* values, long nseg, long out_rows,
                        int out_size, int in_size, const T* B, long ldb, long k, T* C, long ldc,
                        int nthreads) {
  constexpr int NW = strip_width<T>();
  const int o = OUT ? OUT : out_size;
  if (k == 0 || out_rows == 0) return;
  if (ldb >= 0) {
    // Matrices: one zeroed range of whole strips of columns per thread.
    const long strips = (k + NW - 1) / NW;
    int parts = nthreads < strips ? nthreads : (int)strips;
    if (parts < 1) parts = 1;
    auto body = [&](long c0, long c1) {
      for (long r = 0; r < out_rows; ++r)
        std::memset(C + r * ldc + c0, 0, sizeof(T) * (size_t)(c1 - c0));
      auto run = [&](auto mr) {
        scatter_columns<T, I, decltype(mr)::value, OUT, IN, OutMajor>(
            comp, idx, values, nseg, out_size, in_size, B, ldb, C, ldc, c0, c1);
      };
      if (o % 4 == 0)
        run(std::integral_constant<int, 4>{});
      else if (o % 2 == 0)
        run(std::integral_constant<int, 2>{});
      else
        run(std::integral_constant<int, 1>{});
    };
    if (parts == 1) {
      body(0, k);
      return;
    }
#pragma omp parallel num_threads(parts)
    {
      const int t = omp_get_thread_num();
      const long s0 = strips / parts * t + std::min<long>(t, strips % parts);
      const long s1 = s0 + strips / parts + (t < strips % parts ? 1 : 0);
      const long c0 = s0 * NW, c1 = std::min<long>(s1 * NW, k);
      if (c0 < c1) body(c0, c1);
    }
    return;
  }
  // A vector: private copies of y over ranges of segments, then their sum.
  int parts = nthreads;
  if ((long)parts * out_rows > (1L << 24)) parts = (int)std::max<long>(1, (1L << 24) / out_rows);
  if (parts <= 1 || nseg <= 1) {
    std::memset(C, 0, sizeof(T) * (size_t)out_rows);
    scatter_vector<T, I, OUT, IN, OutMajor>(comp, idx, values, out_size, in_size, B, C, 0, nseg);
    return;
  }
  std::vector<long> bounds;
  block_row_bounds(comp, nseg, (long)in_size, parts, bounds);
  std::vector<T> copies((size_t)(parts - 1) * (size_t)out_rows);
#pragma omp parallel num_threads(parts)
  {
    const int t = omp_get_thread_num();
    T* y = t == 0 ? C : copies.data() + (size_t)(t - 1) * (size_t)out_rows;
    std::memset(y, 0, sizeof(T) * (size_t)out_rows);
    if (bounds[t] < bounds[t + 1])
      scatter_vector<T, I, OUT, IN, OutMajor>(comp, idx, values, out_size, in_size, B, y,
                                              bounds[t], bounds[t + 1]);
#pragma omp barrier
#pragma omp for schedule(static)
    for (long r = 0; r < out_rows; ++r) {
      T sum = C[r];
      for (int u = 1; u < parts; ++u) sum += copies[(size_t)(u - 1) * (size_t)out_rows + r];
      C[r] = sum;
    }
  }
}

// C = A^T @ B (the scatter above). For a vector B (k = 1) pass ldb = -1: then B and C are
// vectors. nseg segments of in_size rows of B each; C has out_rows rows (a multiple of
// out_size).
template <typename T, typename I>
void scatter_matmul(const I* comp, const I* idx, const T* values, long nseg, long out_rows,
                    int out_size, int in_size, bool out_major, const T* B, long ldb, long k,
                    T* C, long ldc, int nthreads) {
  auto run = [&](auto out, auto in, auto major) {
    scatter_run<T, I, decltype(out)::value, decltype(in)::value, decltype(major)::value>(
        comp, idx, values, nseg, out_rows, out_size, in_size, B, ldb, k, C, ldc, nthreads);
  };
  auto sized = [&](auto major) {
    if (out_size == in_size) {
      switch (out_size) {
        case 2: run(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, major); return;
        case 4: run(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, major); return;
        case 8: run(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, major); return;
        case 16: run(std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{}, major); return;
        case 32: run(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{}, major); return;
        default: break;
      }
    }
    run(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, major);
  };
  if (out_major)
    sized(std::true_type{});
  else
    sized(std::false_type{});
}

// ---------------------------------------------------------------------------------------
// The sum of two block matrices of one block size: C = alpha * A + beta * B.
//
// A and B are given as segments (BSR: block rows; BSC: block columns): comp has nseg + 1
// entries, idx the other block index of each stored block, ascending and distinct within a
// segment, and each block's bv values are contiguous in one order shared by A and B. C's
// blocks are the union of A's and B's: a block both store is alpha * a + beta * b, a block
// one stores is that one's scaled values.
//
// segment_count gives the number of C's blocks in a segment and finds an index array that
// is not ascending and distinct in it, which the merge needs; block_sum_fill_range then
// writes C's index and values arrays at the offsets cc (the prefix sums of the counts,
// nseg + 1 entries). pair_in_one_region runs both, and the elementwise product's.

// Per-thread scratch for one segment at a time: bitmaps of A's and B's block indices over
// the segment's span of 64-index words. The fills walk their set bits in index order, so
// a segment's result blocks are written in order with no merge's unpredictable branch.
struct SegmentBits {
  std::vector<std::uint64_t> a, b;
  explicit SegmentBits(long words) : a((size_t)words, 0), b((size_t)words, 0) {}
};

// The most words a segment's bitmaps may span: 2^16 words (4,194,304 indices) per thread.
constexpr long kSumBitWords = 1L << 16;

// Bitmaps, rather than a merge, for a segment whose span is at most four words per stored
// block (plus eight): scanning the span then costs no more than the blocks do.
inline bool bits_chosen(long span_words, long entries, long words_cap) {
  return span_words <= words_cap && span_words <= 4 * entries + 8;
}

template <typename I>
static inline bool ascending(const I* idx, long p, long pe) {
  bool ok = true;
  for (long u = p + 1; u < pe; ++u) ok &= idx[u - 1] < idx[u];
  return ok;
}

// Sets the bits of idx[p .. pe) over words from lo, for indices ascending within the
// segment (segment_count checks they are): each word is built in a register and stored
// whole, so consecutive indices in one word do not wait on each other's store and reload,
// as `W[w] |= bit` made them.
template <typename I>
static inline void sorted_bits(const I* idx, long p, long pe, long lo, std::uint64_t* W) {
  long previous = -1;
  std::uint64_t word_bits = 0;
  for (long u = p; u < pe; ++u) {
    const long index = (long)idx[u];
    const long word = (index >> 6) - lo;
    word_bits = (word == previous ? word_bits : 0) | (std::uint64_t(1) << (index & 63));
    W[word] = word_bits;
    previous = word;
  }
}

// Sets A's and B's bits for one segment over words lo .. lo + span; returns the number of
// indices both store.
template <typename I>
static long segment_bits(const I* ia, long p, long pe, const I* ib, long q, long qe, long lo,
                         long span, SegmentBits& bits) {
  std::uint64_t* A = bits.a.data();
  std::uint64_t* B = bits.b.data();
  std::memset(A, 0, sizeof(std::uint64_t) * (size_t)span);
  std::memset(B, 0, sizeof(std::uint64_t) * (size_t)span);
  sorted_bits(ia, p, pe, lo, A);
  sorted_bits(ib, q, qe, lo, B);
  long both = 0;
  for (long w = 0; w < span; ++w) both += __builtin_popcountll(A[w] & B[w]);
  return both;
}

// The number of C's blocks in one segment, A's blocks [p, pe) and B's [q, qe): the blocks
// either stores (the sum's) or, with Intersection, the blocks both store (the elementwise
// product's). Clears `ordered` and returns 0 when an index array is not ascending and
// distinct in the segment, which the merge and the bitmaps need.
template <typename I, bool Intersection>
static inline long segment_count(const I* ia, long p, long pe, const I* ib, long q, long qe,
                                 long words_cap, SegmentBits& bits, bool& ordered) {
  if (!ascending(ia, p, pe) || !ascending(ib, q, qe)) {
    ordered = false;
    return 0;
  }
  if (p == pe || q == qe) return Intersection ? 0 : (pe - p) + (qe - q);
  const long lo = std::min<long>((long)ia[p], (long)ib[q]) >> 6;
  const long hi = std::max<long>((long)ia[pe - 1], (long)ib[qe - 1]) >> 6;
  if (bits_chosen(hi - lo + 1, (pe - p) + (qe - q), words_cap)) {
    const long both = segment_bits(ia, p, pe, ib, q, qe, lo, hi - lo + 1, bits);
    return Intersection ? both : (pe - p) + (qe - q) - both;
  }
  long n = 0, both = 0;
  while (p < pe && q < qe) {
    const I x = ia[p], y = ib[q];
    both += x == y;
    p += x <= y;
    q += y <= x;
    ++n;
  }
  return Intersection ? both : n + (pe - p) + (qe - q);
}

// Block-sized loops over pointers that do not overlap: a fresh output and an operand's
// values or the zero block. N is the length when it is fixed at compile time (0: n). The
// restrict parameters let the compiler combine a loop it unrolls fully into vector
// instructions; written as OpenMP simd loops inside the fills, the loops over 4-, 9- and
// 16-value blocks came out as scalar arithmetic only.
template <typename T, int N>
static inline void scaled_block(T* SCORCH_BSR_RESTRICT out, const T* SCORCH_BSR_RESTRICT x,
                                T alpha, long n) {
  const long count = N ? N : n;
  for (long e = 0; e < count; ++e) out[e] = alpha * x[e];
}

template <typename T, int N>
static inline void combined_block(T* SCORCH_BSR_RESTRICT out, const T* SCORCH_BSR_RESTRICT x,
                                  const T* SCORCH_BSR_RESTRICT y, T alpha, T beta, long n) {
  const long count = N ? N : n;
  for (long e = 0; e < count; ++e) out[e] = alpha * x[e] + beta * y[e];
}

template <typename T, int N>
static inline void product_block(T* SCORCH_BSR_RESTRICT out, const T* SCORCH_BSR_RESTRICT x,
                                 const T* SCORCH_BSR_RESTRICT y, long n) {
  const long count = N ? N : n;
  for (long e = 0; e < count; ++e) out[e] = x[e] * y[e];
}

// The fill for segments [s0, s1). BV is bv when it is fixed at compile time (0: run time).
// Branch-free: each step takes A's block, B's block or both, by the order of their
// indices, and reads a missing one as the zero block `zero` (bv zeros), so a random
// pattern costs no mispredicted branch per block.
template <typename T, typename I, int BV>
static void block_sum_fill_range(const I* ca, const I* ia, const T* va, const I* cb,
                                 const I* ib, const T* vb, long bv_runtime, T alpha, T beta,
                                 const I* cc, I* ic, T* vc, const T* zero, long s0, long s1,
                                 SegmentBits& bits, long words_cap) {
  const long bv = BV ? BV : bv_runtime;
  const long base_a = (long)ca[0], base_b = (long)cb[0];
  for (long s = s0; s < s1; ++s) {
    long p = (long)ca[s] - base_a;
    const long pe = (long)ca[s + 1] - base_a;
    long q = (long)cb[s] - base_b;
    const long qe = (long)cb[s + 1] - base_b;
    long r = (long)cc[s];
    if (p < pe && q < qe) {
      const long lo = std::min<long>((long)ia[p], (long)ib[q]) >> 6;
      const long hi = std::max<long>((long)ia[pe - 1], (long)ib[qe - 1]) >> 6;
      const long span = hi - lo + 1;
      if (bits_chosen(span, (pe - p) + (qe - q), words_cap)) {
        // The union in index order: each set bit of A | B is C's next block. u and v
        // count the blocks of A and B passed; a block one of them lacks is read as the
        // zero block, as in the merge below.
        segment_bits(ia, p, pe, ib, q, qe, lo, span, bits);
        const std::uint64_t* A = bits.a.data();
        const std::uint64_t* B = bits.b.data();
        long u = p, v = q;
        for (long w = 0; w < span; ++w) {
          const std::uint64_t a_bits = A[w], b_bits = B[w];
          std::uint64_t left = a_bits | b_bits;
          while (left) {
            const int bit = __builtin_ctzll(left);
            left &= left - 1;
            const long in_a = (long)((a_bits >> bit) & 1), in_b = (long)((b_bits >> bit) & 1);
            combined_block<T, BV>(vc + r * bv, in_a ? va + u * bv : zero,
                                  in_b ? vb + v * bv : zero, alpha, beta, bv);
            ic[r] = (I)(((lo + w) << 6) + bit);
            u += in_a;
            v += in_b;
            ++r;
          }
        }
        continue;
      }
    }
    // Both segments have blocks left.
    while (p < pe && q < qe) {
      const I x = ia[p], y = ib[q];
      const bool take_a = x <= y, take_b = y <= x;
      const T* a = take_a ? va + p * bv : zero;
      const T* b = take_b ? vb + q * bv : zero;
      combined_block<T, BV>(vc + r * bv, a, b, alpha, beta, bv);
      ic[r] = take_a ? x : y;
      p += take_a;
      q += take_b;
      ++r;
    }
    for (; p < pe; ++p, ++r) {
      scaled_block<T, BV>(vc + r * bv, va + p * bv, alpha, bv);
      ic[r] = ia[p];
    }
    for (; q < qe; ++q, ++r) {
      scaled_block<T, BV>(vc + r * bv, vb + q * bv, beta, bv);
      ic[r] = ib[q];
    }
  }
}

// Whether A and B store the same blocks: equal compressed arrays (relative to their first
// entry) and equal index arrays.
template <typename I>
bool same_blocks(const I* ca, const I* ia, const I* cb, const I* ib, long nseg) {
  const long base_a = (long)ca[0], base_b = (long)cb[0];
  const long blocks = (long)ca[nseg] - base_a;
  if ((long)cb[nseg] - base_b != blocks) return false;
  if (ca == cb) {
    // One compressed array (an operand made from the other by a value map shares it).
  } else if (base_a == base_b) {
    if (std::memcmp(ca, cb, sizeof(I) * (size_t)(nseg + 1)) != 0) return false;
  } else {
    for (long s = 0; s <= nseg; ++s)
      if ((long)ca[s] - base_a != (long)cb[s] - base_b) return false;
  }
  return ia == ib || std::memcmp(ia, ib, sizeof(I) * (size_t)blocks) == 0;
}

// Values per segment when over_ranges claims parts of a flat range: whole segments are
// claimed, so a claim's bounds fall on 256- or 512-byte boundaries of float32 or float64
// values, and the count of segments stays within the cursors' 32-bit positions up to
// 2^37 values.
constexpr long kRangeSegment = 64;

// The boundaries of `parts` ranges of nseg segments of equal length: range w is
// [(*this)(w), (*this)(w + 1)).
struct EqualSplit {
  long nseg;
  int parts;
  int operator()(int w) const {
    if (w <= 0) return 0;
    if (w >= parts) return (int)nseg;
    return (int)(nseg / parts * w + std::min<long>(w, nseg % parts));
  }
};

// body(begin, end) over [0, n): on the calling thread when nthreads <= 1, else in claims
// of whole kRangeSegment-value segments, each worker first taking its own contiguous range
// and then the back of a slower worker's (SegmentClaimer). With a fixed range per thread,
// a value map of 0.2 to 3.4 million values on an Intel Core i9-14900K took 1.6 to 2.5 times
// longer on 12 threads than on 8: the threads past the 8 performance cores run on slower
// ones (efficiency cores, or a performance core's second hardware thread), and each had as
// many values as the others. Each value is computed by one claim, so the result does not
// depend on the split. The streaming loops below pass a lambda that holds its pointers by
// value: written as an OpenMP loop over the caller's variables, each iteration reads them
// through references the stores could alias, which kept clang from vectorizing (about 3
// values per ns on one M5 core, against torch's 17).
template <typename Body>
void over_ranges(long n, int nthreads, Body body) {
  const long nseg = (n + kRangeSegment - 1) / kRangeSegment;
  if (nthreads <= 1 || nseg <= 1) {
    body(0L, n);
    return;
  }
  if (nseg > (long)std::numeric_limits<int>::max()) {
#pragma omp parallel num_threads(nthreads)
    {
      const long t = (long)omp_get_thread_num(), parts = (long)omp_get_num_threads();
      body(n / parts * t + std::min(t, n % parts),
           n / parts * (t + 1) + std::min(t + 1, n % parts));
    }
    return;
  }
  uint64_t call = 0;
  scorch_spmm_gen_cursor* cursors = scorch_spmm_cursors_for_call(nthreads, &call);
  const int chunk = scorch_spmm_chunk(nseg, n, 1, nthreads);
  const EqualSplit split{nseg, nthreads};
#pragma omp parallel num_threads(nthreads)
  {
    SegmentClaimer<EqualSplit> claim(split, cursors, call, chunk, omp_get_thread_num(),
                                     omp_get_num_threads());
    long s0 = 0, s1 = 0;
    while (claim(s0, s1)) body(s0 * kRangeSegment, std::min(s1 * kRangeSegment, n));
  }
}

// out = x * y over n values: the elementwise product of two block matrices that store the
// same blocks.
template <typename T>
void scaled_product(const T* x, const T* y, long n, T* out, int nthreads) {
  over_ranges(n, nthreads, [=](long begin, long end) {
#pragma omp simd
    for (long e = begin; e < end; ++e) out[e] = x[e] * y[e];
  });
}

// out = alpha * x + beta * y over n values: the sum of two block matrices that store the
// same blocks, whose index arrays C shares.
template <typename T>
void scaled_sum(const T* x, const T* y, T alpha, T beta, long n, T* out, int nthreads) {
  over_ranges(n, nthreads, [=](long begin, long end) {
#pragma omp simd
    for (long e = begin; e < end; ++e) out[e] = alpha * x[e] + beta * y[e];
  });
}

// ---------------------------------------------------------------------------------------
// The products sampled at the stored blocks: for each stored block p, in block row I and
// block column J, out_p[r][c] = X[I * br + r, :] . Y[J * bc + c, :] over k columns (X:
// rows x k and Y: cols x k, row-major). This is the gradient of a block matrix's values in
// A @ B (X = the output's gradient, Y = B) and in x @ A (X = x^T, Y = the gradient^T), and
// SDDMM at the blocks. out holds the blocks in storage order, each row-major or, with
// ColumnInner, column-major, as the operand stores its values.

// Dot products of a tile of R rows of X with C rows of Y (rows k apart), sharing their loads:
// each step of V values loads R + C vectors for R * C multiply-adds, into V-wide partial sums
// reduced once at the end, where one dot product at a time loads two vectors per
// multiply-add vector and reduces every sum across its lanes. Out[r][c] goes to
// o[r * ldr + c * ldc].
#if defined(__aarch64__) || defined(__AVX512F__)
constexpr int kDotRows = 4, kDotCols = 4;  // 16 of 32 vector registers hold partial sums
#else
constexpr int kDotRows = 4, kDotCols = 2;  // 8 of AVX2's 16
#endif

// A vector of T as wide as the target's vector registers (GCC and clang vector extensions):
// partial sums declared as such stay in registers, where an array of scalars indexed by lane
// was kept in memory by clang (a 4 x 4 tile of float32 dot products ran 3x slower than one
// dot product at a time).
template <typename T>
struct lanes {
  typedef T type __attribute__((vector_size(kVectorBytes)));
  static constexpr int count = kVectorBytes / (int)sizeof(T);
};

// Independent partial sums a tile keeps in flight: enough to cover the multiply-add latency on
// every pipe (AArch64 and AVX-512: 32 vector registers; AVX2: 16). A tile of fewer dot products
// than this keeps several partial sums per dot product (U below): a 2 x 2 tile with one each
// waited on its four chains, slower than one dot product at a time.
#if defined(__aarch64__) || defined(__AVX512F__)
constexpr int kDotChains = 16;
#else
constexpr int kDotChains = 8;
#endif

// R x C dot products of rows of X (xrow(r)) with rows of Y (ycol(c)), k values each, sharing
// their loads: each step of V values loads R + C vectors for R * C multiply-adds, into V-wide
// partial sums reduced once at the end; entry (r, c) is stored by store(r, c, value). The
// accessors are called where a row is read, and inlined: rows at fixed strides cost address
// arithmetic, rows gathered across blocks a pointer each.
template <typename T, int R, int C, typename XRow, typename YCol, typename Store>
static inline void dot_tile_with(XRow xrow, YCol ycol, long k, Store store) {
  using Vec = typename lanes<T>::type;
  constexpr int V = lanes<T>::count;
  constexpr int U = R * C >= kDotChains ? 1 : kDotChains / (R * C) >= 4 ? 4
                                            : kDotChains / (R * C) >= 2 ? 2 : 1;
  Vec acc[U][R][C];
  for (int u = 0; u < U; ++u)
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) acc[u][r][c] = Vec{};
  long n = 0;
  // Whenever k fills them once.
  const int used = U > 1 && k >= (long)U * V ? U : 1;
  if (used > 1) {
    for (; n + U * V <= k; n += U * V) {
      for (int u = 0; u < U; ++u) {
        Vec xv[R], yv[C];
        for (int r = 0; r < R; ++r) std::memcpy(&xv[r], xrow(r) + n + u * V, sizeof(Vec));
        for (int c = 0; c < C; ++c) std::memcpy(&yv[c], ycol(c) + n + u * V, sizeof(Vec));
        for (int r = 0; r < R; ++r)
          for (int c = 0; c < C; ++c) acc[u][r][c] += xv[r] * yv[c];
      }
    }
  }
  for (; n + V <= k; n += V) {
    Vec xv[R], yv[C];
    for (int r = 0; r < R; ++r) std::memcpy(&xv[r], xrow(r) + n, sizeof(Vec));
    for (int c = 0; c < C; ++c) std::memcpy(&yv[c], ycol(c) + n, sizeof(Vec));
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) acc[0][r][c] += xv[r] * yv[c];
  }
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      Vec total = acc[0][r][c];
      for (int u = 1; u < used; ++u) total += acc[u][r][c];
      T sum = T(0);
      for (int v = 0; v < V; ++v) sum += total[v];
      for (long m = n; m < k; ++m) sum += xrow(r)[m] * ycol(c)[m];
      store(r, c, sum);
    }
}

// The same tile over rows given by pointer arrays (xr, yc), as rows gathered across a segment's
// blocks are: entry (r, c) goes to out[ro[r] + co[c]]. A loop of its own rather than
// dot_tile_with over accessors that read the arrays, which compiled slower (2 x 2 blocks,
// n = 512, k = 16: 58.8 us against 49.8, both builds with -falign-functions=64
// -falign-loops=64).
template <typename T, int R, int C>
static inline void dot_tile(const T* const* xr, const T* const* yc, long k, T* out,
                            const long* ro, const long* co) {
  using Vec = typename lanes<T>::type;
  constexpr int V = lanes<T>::count;
  constexpr int U = R * C >= kDotChains ? 1 : kDotChains / (R * C) >= 4 ? 4
                                            : kDotChains / (R * C) >= 2 ? 2 : 1;
  Vec acc[U][R][C];
  for (int u = 0; u < U; ++u)
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) acc[u][r][c] = Vec{};
  long n = 0;
  // Whenever k fills them once.
  const int used = U > 1 && k >= (long)U * V ? U : 1;
  if (used > 1) {
    for (; n + U * V <= k; n += U * V) {
      for (int u = 0; u < U; ++u) {
        Vec xv[R], yv[C];
        for (int r = 0; r < R; ++r) std::memcpy(&xv[r], xr[r] + n + u * V, sizeof(Vec));
        for (int c = 0; c < C; ++c) std::memcpy(&yv[c], yc[c] + n + u * V, sizeof(Vec));
        for (int r = 0; r < R; ++r)
          for (int c = 0; c < C; ++c) acc[u][r][c] += xv[r] * yv[c];
      }
    }
  }
  for (; n + V <= k; n += V) {
    Vec xv[R], yv[C];
    for (int r = 0; r < R; ++r) std::memcpy(&xv[r], xr[r] + n, sizeof(Vec));
    for (int c = 0; c < C; ++c) std::memcpy(&yv[c], yc[c] + n, sizeof(Vec));
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) acc[0][r][c] += xv[r] * yv[c];
  }
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      Vec total = acc[0][r][c];
      for (int u = 1; u < used; ++u) total += acc[u][r][c];
      T sum = T(0);
      for (int v = 0; v < V; ++v) sum += total[v];
      for (long m = n; m < k; ++m) sum += xr[r][m] * yc[c][m];
      out[ro[r] + co[c]] = sum;
    }
}

// dot_tile with R and C given at run time (1 .. kDotRows, 1 .. kDotCols).
template <typename T>
static inline void dot_tile_any(int rows, int cols, const T* const* xr, const T* const* yc, long k,
                                T* out, const long* ro, const long* co) {
  auto tile = [&](auto rr, auto cc) {
    dot_tile<T, decltype(rr)::value, decltype(cc)::value>(xr, yc, k, out, ro, co);
  };
  auto with_rows = [&](auto cc) {
    switch (rows) {
      case 4: tile(std::integral_constant<int, 4>{}, cc); break;
      case 3: tile(std::integral_constant<int, 3>{}, cc); break;
      case 2: tile(std::integral_constant<int, 2>{}, cc); break;
      default: tile(std::integral_constant<int, 1>{}, cc); break;
    }
  };
  switch (cols) {
#if defined(__aarch64__) || defined(__AVX512F__)
    case 4: with_rows(std::integral_constant<int, 4>{}); break;
    case 3: with_rows(std::integral_constant<int, 3>{}); break;
#endif
    case 2: with_rows(std::integral_constant<int, 2>{}); break;
    default: with_rows(std::integral_constant<int, 1>{}); break;
  }
}

// The sampled products of segments [s0, s1). A BSR segment is a block row: its blocks share the
// block row's rows of X, and a tile takes R of those rows and C columns from the segment's blocks
// read one after another -- C rows of Y, which may come from several blocks -- so a block of one
// column, or of fewer columns than C, still shares its loads with its neighbours. A BSC segment
// is a block column, the same with the roles of X and Y exchanged. FIXED is the edge of the
// segment's own dimension (the block's rows for BSR, its columns for BSC) when it divides that
// dimension, so every tile has it, or 0 to take it per tile.
template <typename T, typename I, bool ByColumns, int FIXED>
static void sddmm_segments(const I* comp, const I* idx, long s0, long s1, int br, int bc,
                           bool column_inner, const T* SCORCH_BSR_RESTRICT X,
                           const T* SCORCH_BSR_RESTRICT Y, long k, T* SCORCH_BSR_RESTRICT out) {
  const long base = (long)comp[0];
  const long bv = (long)br * bc;
  // Entry (r, c) of a block is o[r * bc + c], or o[c * br + r] for column-major blocks.
  const long ldr = column_inner ? 1 : bc, ldc = column_inner ? br : 1;
  // Along the segment (own) and across its blocks (run): BSR rows / columns, BSC the reverse.
  const int own = ByColumns ? bc : br, run = ByColumns ? br : bc;
  const long ld_own = ByColumns ? ldc : ldr, ld_run = ByColumns ? ldr : ldc;
  constexpr int kOwnMost = ByColumns ? kDotCols : kDotRows;
  constexpr int kRunMost = ByColumns ? kDotRows : kDotCols;
  const T* own_base = ByColumns ? Y : X;  // the segment's rows of this matrix
  const T* run_base = ByColumns ? X : Y;  // each block's rows of the other
  const T* own_rows[kOwnMost];
  const T* run_rows[kRunMost];
  long own_off[kOwnMost], run_off[kRunMost];
  for (long s = s0; s < s1; ++s) {
    const long p0 = (long)comp[s] - base, p1 = (long)comp[s + 1] - base;
    if (p0 == p1) continue;
    if (k == 1) {
      for (long p = p0; p < p1; ++p) {
        const long I_ = ByColumns ? (long)idx[p] : s, J_ = ByColumns ? s : (long)idx[p];
        T* o = out + p * bv;
        for (int r = 0; r < br; ++r)
          for (int c = 0; c < bc; ++c) o[(long)r * ldr + (long)c * ldc] = X[I_ * br + r] * Y[J_ * bc + c];
      }
      continue;
    }
    if constexpr (FIXED > 0) {
      if (run % kRunMost == 0) {
        // Every tile lies inside one block, so its rows are the block's own at fixed strides,
        // with none gathered across blocks (4 x 4 blocks, n = 2048: 80 us, against 100
        // gathered).
        for (long p = p0; p < p1; ++p) {
          const T* own0 = own_base + s * own * k;
          const T* run0 = run_base + (long)idx[p] * run * k;
          T* o = out + p * bv;
          for (int a0 = 0; a0 < own; a0 += FIXED)
            for (int b0 = 0; b0 < run; b0 += kRunMost) {
              const T* oa = own0 + (long)a0 * k;
              const T* rb = run0 + (long)b0 * k;
              T* ob = o + (long)a0 * ld_own + (long)b0 * ld_run;
              if constexpr (ByColumns)
                dot_tile_with<T, kRunMost, FIXED>(
                    [rb, k](int r) { return rb + (long)r * k; },
                    [oa, k](int c) { return oa + (long)c * k; }, k,
                    [ob, ld_run, ld_own](int r, int c, T v) {
                      ob[(long)r * ld_run + (long)c * ld_own] = v;
                    });
              else
                dot_tile_with<T, FIXED, kRunMost>(
                    [oa, k](int r) { return oa + (long)r * k; },
                    [rb, k](int c) { return rb + (long)c * k; }, k,
                    [ob, ld_own, ld_run](int r, int c, T v) {
                      ob[(long)r * ld_own + (long)c * ld_run] = v;
                    });
            }
        }
        continue;
      }
    }
    const long total = (p1 - p0) * run;  // the segment's run entries, block after block
    for (int a0 = 0; a0 < own; a0 += (FIXED > 0 ? FIXED : kOwnMost)) {
      const int na = FIXED > 0 ? FIXED : (own - a0 < kOwnMost ? own - a0 : kOwnMost);
      for (int a = 0; a < na; ++a) {
        own_rows[a] = own_base + (s * own + a0 + a) * k;
        own_off[a] = (long)(a0 + a) * ld_own;
      }
      long p = p0;
      int e = 0;  // the next run entry: entry e of block p
      for (long j0 = 0; j0 < total; j0 += kRunMost) {
        const int nb = total - j0 < kRunMost ? (int)(total - j0) : kRunMost;
        for (int b = 0; b < nb; ++b) {
          run_rows[b] = run_base + ((long)idx[p] * run + e) * k;
          run_off[b] = p * bv + (long)e * ld_run;
          if (++e == run) {
            e = 0;
            ++p;
          }
        }
        // X's rows first, then Y's.
        const T* const* xr = ByColumns ? run_rows : own_rows;
        const T* const* yc = ByColumns ? own_rows : run_rows;
        const long* ro = ByColumns ? run_off : own_off;
        const long* co = ByColumns ? own_off : run_off;
        const int rows = ByColumns ? nb : na, cols = ByColumns ? na : nb;
        if constexpr (FIXED > 0) {
          if (nb == kRunMost) {
            if constexpr (ByColumns)
              dot_tile<T, kRunMost, FIXED>(xr, yc, k, out, ro, co);
            else
              dot_tile<T, FIXED, kRunMost>(xr, yc, k, out, ro, co);
            continue;
          }
        }
        dot_tile_any<T>(rows, cols, xr, yc, k, out, ro, co);
      }
    }
  }
}

// The sampled products of segments [s0, s1), one dot product at a time (each vectorized and
// reduced on its own). For blocks one row deep along the segment and at least a tile wide across
// it (1 x 4 and 1 x 8 BSR blocks, 4 x 1 and 8 x 1 BSC ones): a tile then shares only that one
// row, which this loop reloads from L1 at no cost, and costs the tile's bookkeeping (Apple M5,
// float32: 1 x 4 blocks, k = 32, 21.9 us here against 24.1 tiled; 1 x 8, k = 16, 14.0 against
// 19.8).
template <typename T, typename I, bool ColumnInner>
static void sddmm_dots(const I* comp, const I* idx, long s0, long s1, bool by_columns, int br,
                       int bc, const T* SCORCH_BSR_RESTRICT X, const T* SCORCH_BSR_RESTRICT Y,
                       long k, T* SCORCH_BSR_RESTRICT out) {
  const long base = (long)comp[0];
  const long bv = (long)br * bc;
  for (long s = s0; s < s1; ++s) {
    for (long p = (long)comp[s] - base; p < (long)comp[s + 1] - base; ++p) {
      const long I_ = by_columns ? (long)idx[p] : s;
      const long J_ = by_columns ? s : (long)idx[p];
      T* o = out + p * bv;
      const T* x0 = X + I_ * br * k;
      const T* y0 = Y + J_ * bc * k;
      for (int r = 0; r < br; ++r) {
        const T* x = x0 + (long)r * k;
        for (int c = 0; c < bc; ++c) {
          const T* y = y0 + (long)c * k;
          T sum = T(0);
#pragma omp simd reduction(+ : sum)
          for (long n = 0; n < k; ++n) sum += x[n] * y[n];
          o[ColumnInner ? (long)c * br + r : (long)r * bc + c] = sum;
        }
      }
    }
  }
}

// The tile edge, at most `most`, that divides `extent`: the largest of most .. 2 that does, the
// extent itself when it is smaller than `most`, else 0 (no edge fits every tile).
inline int dividing_edge(int extent, int most) {
  for (int e = most; e >= 2; --e)
    if (extent % e == 0) return e;
  return extent < most ? extent : 0;
}

// out (count * br * bc values) = the sampled products above, over nseg segments (block
// rows for BSR, block columns for BSC: by_columns).
template <typename T, typename I>
void block_sddmm(const I* comp, const I* idx, long nseg, bool by_columns, int br, int bc,
                 bool column_inner, const T* X, const T* Y, long k, T* out, int nthreads) {
  const int fixed = by_columns ? dividing_edge(bc, kDotCols) : dividing_edge(br, kDotRows);
  const int across = by_columns ? br : bc, across_most = by_columns ? kDotRows : kDotCols;
  const bool dots = fixed == 1 && across >= across_most && k > 1;
  auto segments = [&](auto by_cols, auto edge, long s0, long s1) {
    sddmm_segments<T, I, decltype(by_cols)::value, decltype(edge)::value>(
        comp, idx, s0, s1, br, bc, column_inner, X, Y, k, out);
  };
  auto with_edge = [&](auto by_cols, long s0, long s1) {
    switch (fixed) {
      case 4: segments(by_cols, std::integral_constant<int, 4>{}, s0, s1); break;
      case 3: segments(by_cols, std::integral_constant<int, 3>{}, s0, s1); break;
      case 2: segments(by_cols, std::integral_constant<int, 2>{}, s0, s1); break;
      case 1: segments(by_cols, std::integral_constant<int, 1>{}, s0, s1); break;
      default: segments(by_cols, std::integral_constant<int, 0>{}, s0, s1); break;
    }
  };
  auto run = [&](long s0, long s1) {
    if (dots && column_inner)
      sddmm_dots<T, I, true>(comp, idx, s0, s1, by_columns, br, bc, X, Y, k, out);
    else if (dots)
      sddmm_dots<T, I, false>(comp, idx, s0, s1, by_columns, br, bc, X, Y, k, out);
    else if (by_columns)
      with_edge(std::true_type{}, s0, s1);
    else
      with_edge(std::false_type{}, s0, s1);
  };
  over_claims(comp, nseg, (long)br * bc * k, (long)br * bc * k, nthreads, run);
}

// ---------------------------------------------------------------------------------------
// A block matrix as a dense row-major matrix (rows x cols). Each output row is written once:
// the gaps between a block row's blocks are zeroed and the blocks copied, when the block
// columns ascend within the block row; a block row whose block columns do not ascend has its
// rows zeroed first and its blocks copied after. Parallel over block rows, whose output rows
// are disjoint. A BSC operand is read through bsc_block_rows (Permuted).

template <typename T, typename I, bool ColumnInner, bool Permuted>
static void dense_block_rows(const I* crow, const I* col, const I* perm, const T* values, int br,
                             int bc, long cols, T* SCORCH_BSR_RESTRICT D, long i0, long i1) {
  const long bv = (long)br * bc;
  for (long i = i0; i < i1; ++i) {
    const long p0 = (long)crow[i], p1 = (long)crow[i + 1];
    bool ascending = true;
    for (long p = p0 + 1; p < p1; ++p) ascending &= col[p - 1] < col[p];
    for (int r = 0; r < br; ++r) {
      T* out = D + (i * br + r) * cols;
      if (!ascending) std::memset(out, 0, sizeof(T) * (size_t)cols);
      long done = 0;  // columns of this row written so far (ascending case)
      for (long p = p0; p < p1; ++p) {
        const T* block = values + stored_block<Permuted>(perm, p) * bv;
        const long c0 = (long)col[p] * bc;
        if (ascending) {
          if (c0 > done) std::memset(out + done, 0, sizeof(T) * (size_t)(c0 - done));
          done = c0 + bc;
        }
        if constexpr (ColumnInner) {
          for (int c = 0; c < bc; ++c) out[c0 + c] = block[(long)c * br + r];
        } else {
          std::memcpy(out + c0, block + (long)r * bc, sizeof(T) * (size_t)bc);
        }
      }
      if (ascending && done < cols) std::memset(out + done, 0, sizeof(T) * (size_t)(cols - done));
    }
  }
}

// D (block_rows * br x cols, row-major) = the block matrix given as bsr_matmul takes it.
template <typename T, typename I>
void block_to_dense(const I* crow, const I* col, const I* perm, const T* values, long block_rows,
                    int br, int bc, bool column_inner, long cols, T* D, int nthreads) {
  auto run = [&](long i0, long i1) {
    if (column_inner) {
      if (perm != nullptr)
        dense_block_rows<T, I, true, true>(crow, col, perm, values, br, bc, cols, D, i0, i1);
      else
        dense_block_rows<T, I, true, false>(crow, col, perm, values, br, bc, cols, D, i0, i1);
    } else {
      if (perm != nullptr)
        dense_block_rows<T, I, false, true>(crow, col, perm, values, br, bc, cols, D, i0, i1);
      else
        dense_block_rows<T, I, false, false>(crow, col, perm, values, br, bc, cols, D, i0, i1);
    }
  };
  if (nthreads <= 1 || block_rows <= 1) {
    run(0, block_rows);
    return;
  }
#pragma omp parallel num_threads(nthreads)
  {
    const int t = omp_get_thread_num();
    const long i0 = block_rows / nthreads * t + std::min<long>(t, block_rows % nthreads);
    const long i1 = i0 + block_rows / nthreads + (t < block_rows % nthreads ? 1 : 0);
    if (i0 < i1) run(i0, i1);
  }
}

// ---------------------------------------------------------------------------------------
// The elementwise product of two block matrices of one block size and storage: the blocks
// both store, each the product of the two blocks (the counts from segment_count with
// Intersection). As the sum's fill: bitmaps and ranks where a segment's span is narrow,
// else a merge.

template <typename T, typename I, int BV>
static void block_product_fill_range(const I* ca, const I* ia, const T* va, const I* cb,
                                     const I* ib, const T* vb, long bv_runtime, const I* cc,
                                     I* ic, T* vc, long s0, long s1, SegmentBits& bits,
                                     long words_cap) {
  const long bv = BV ? BV : bv_runtime;
  const long base_a = (long)ca[0], base_b = (long)cb[0];
  for (long s = s0; s < s1; ++s) {
    long p = (long)ca[s] - base_a;
    const long pe = (long)ca[s + 1] - base_a;
    long q = (long)cb[s] - base_b;
    const long qe = (long)cb[s + 1] - base_b;
    const long r = (long)cc[s];
    if (p == pe || q == qe || cc[s] == cc[s + 1]) continue;
    const long lo = std::min<long>((long)ia[p], (long)ib[q]) >> 6;
    const long hi = std::max<long>((long)ia[pe - 1], (long)ib[qe - 1]) >> 6;
    const long span = hi - lo + 1;
    if (bits_chosen(span, (pe - p) + (qe - q), words_cap)) {
      // The intersection in index order: each set bit of A & B is C's next block. A's
      // and B's positions are their blocks before the word plus the rank in it.
      segment_bits(ia, p, pe, ib, q, qe, lo, span, bits);
      const std::uint64_t* A = bits.a.data();
      const std::uint64_t* B = bits.b.data();
      long at = r, a_before = p, b_before = q;
      for (long w = 0; w < span; ++w) {
        const std::uint64_t a_bits = A[w], b_bits = B[w];
        std::uint64_t left = a_bits & b_bits;
        while (left) {
          const int bit = __builtin_ctzll(left);
          left &= left - 1;
          const std::uint64_t below = (std::uint64_t(1) << bit) - 1;
          const long u = a_before + __builtin_popcountll(a_bits & below);
          const long v = b_before + __builtin_popcountll(b_bits & below);
          product_block<T, BV>(vc + at * bv, va + u * bv, vb + v * bv, bv);
          ic[at] = (I)(((lo + w) << 6) + bit);
          ++at;
        }
        a_before += __builtin_popcountll(a_bits);
        b_before += __builtin_popcountll(b_bits);
      }
      continue;
    }
    long at = r;
    while (p < pe && q < qe) {
      const I x = ia[p], y = ib[q];
      if (x == y) {
        product_block<T, BV>(vc + at * bv, va + p * bv, vb + q * bv, bv);
        ic[at] = x;
        ++at;
      }
      p += x <= y;
      q += y <= x;
    }
  }
}

// ---------------------------------------------------------------------------------------
// The sum or the elementwise product of two block matrices in one parallel region.
//
// The result's blocks per segment are not known until they are counted, so a sum or product
// counts them, takes the prefix sums, allocates the result and fills it. With a parallel
// region for the count and another for the fill, a call started the team twice. The OpenMP
// runtime of PyTorch's macOS builds (LLVM libomp, block time 0) puts its idle workers to
// sleep at the end of each region, and waking them costs as much as a small call's work: on
// an Apple M5, 7 us for 2 threads and 60 us for 18. Here one region does all of it, with
// SpinBarrier between the steps.
//
// The count and the fill each claim segments as over_segments does, from the worker's own
// range and then from the back of the others' (the count's ranges weighed by A's blocks, the
// fill's by the sum's own blocks or, for the product, by A's); between them the calling
// thread (worker 0) takes the prefix sums of the counts and allocates the result at its
// exact size. With fixed ranges instead, a worker that libomp wakes last (tens of
// microseconds after the first, at block time 0) would hold up the first barrier by its whole
// share; with claims, the workers already running count it. Every segment is counted and
// filled whole by one worker, so the result does not depend on the team.

static inline void spin_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}

// How long a worker spins at SpinBarrier before it yields its core between checks.
constexpr long kSpinBarrierNs = 50000;

// A barrier for the workers of one parallel region that waits by spinning, then by yielding
// the core. libomp's own barrier puts a waiting worker to sleep at block time 0, and its wake
// costs what a new region's does. After kSpinBarrierNs a waiter yields between checks, so a
// worker that the operating system has descheduled on a loaded machine does not keep the
// others' cores busy. wait(team) takes the region's team size, which every worker reads from
// omp_get_num_threads(); the team may be smaller than the num_threads asked for.
class SpinBarrier {
 public:
  void wait(int team) {
    const unsigned phase = phase_.load(std::memory_order_acquire);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == team) {
      arrived_.store(0, std::memory_order_relaxed);
      phase_.store(phase + 1, std::memory_order_release);
      return;
    }
    const auto start = std::chrono::steady_clock::now();
    bool yielding = false;
    for (unsigned spins = 1; phase_.load(std::memory_order_acquire) == phase; ++spins) {
      if (yielding) {
        std::this_thread::yield();
        continue;
      }
      spin_pause();
      if ((spins & 255) == 0 &&
          std::chrono::steady_clock::now() - start > std::chrono::nanoseconds(kSpinBarrierNs))
        yielding = true;
    }
  }

 private:
  alignas(64) std::atomic<int> arrived_{0};
  alignas(64) std::atomic<unsigned> phase_{0};
};

// C = alpha * A + beta * B (Intersection = false) or C = A * B elementwise (true; alpha and
// beta unused) for A and B as block_sum_fill_range takes them; BV as there. cc receives C's
// compressed array (nseg + 1 entries). allocate(blocks) runs once, on the calling thread,
// and returns the pointers to C's index and values arrays of `blocks` blocks; an exception
// it throws is rethrown here after the region. Returns false, with cc unspecified and
// allocate not called, when an index array is not ascending and distinct in a segment.
template <typename T, typename I, bool Intersection, int BV, typename Allocate>
static bool pair_in_one_region_sized(const I* ca, const I* ia, const T* va, const I* cb,
                                     const I* ib, const T* vb, long nseg, long words_cap,
                                     long bv, T alpha, T beta, I* cc, Allocate& allocate,
                                     int nthreads) {
  const long base_a = (long)ca[0], base_b = (long)cb[0];
  // Claims need the cursors' 32-bit positions; a matrix with more segments splits them into
  // fixed ranges (block_row_bounds) and steals nothing.
  const bool claims = nthreads > 1 && nseg <= (long)std::numeric_limits<int>::max();
  uint64_t count_call = 0, fill_call = 0;
  scorch_spmm_gen_cursor* cursors = nullptr;
  std::vector<long> bounds;
  if (claims) {
    // One cursor array, a call number for each loop: the fill's cursors are taken anew.
    scorch_spmm_cursors_for_call(nthreads, &count_call);
    cursors = scorch_spmm_cursors_for_call(nthreads, &fill_call);
  } else if (nthreads > 1) {
    block_row_bounds(ca, nseg, 1L, nthreads, bounds);
  }
  const std::vector<T> zero(Intersection ? 0 : (size_t)bv, T(0));
  std::atomic<bool> ordered{true}, failed{false};
  std::exception_ptr error;
  I* ic = nullptr;
  T* vc = nullptr;
  long blocks_c = 0;
  SpinBarrier barrier;
  auto count = [&](long s0, long s1, SegmentBits& bits, bool& mine_ordered) {
    for (long s = s0; s < s1; ++s)
      cc[s + 1] = (I)segment_count<I, Intersection>(
          ia, (long)ca[s] - base_a, (long)ca[s + 1] - base_a, ib, (long)cb[s] - base_b,
          (long)cb[s + 1] - base_b, words_cap, bits, mine_ordered);
  };
  auto fill = [&](long s0, long s1, SegmentBits& bits) {
    if constexpr (Intersection)
      block_product_fill_range<T, I, BV>(ca, ia, va, cb, ib, vb, bv, cc, ic, vc, s0, s1, bits,
                                         words_cap);
    else
      block_sum_fill_range<T, I, BV>(ca, ia, va, cb, ib, vb, bv, alpha, beta, cc, ic, vc,
                                     zero.data(), s0, s1, bits, words_cap);
  };
  // Runs body over this worker's share of the segments: all of them on a team of one, its
  // claims over split with the call's cursors, or its fixed ranges.
  auto share = [&](int me, int team, const I* weights, long work_per_block, uint64_t call,
                   auto body) {
    if (team == 1) {
      body(0L, nseg);
    } else if (claims) {
      const long blocks = (long)weights[nseg] - (long)weights[0];
      const int chunk = scorch_spmm_chunk(nseg, blocks > 0 ? blocks : 1, work_per_block, nthreads);
      const SegmentSplit<I> split(weights, nseg, 1L, nthreads);
      SegmentClaimer<SegmentSplit<I>> claim(split, cursors, call, chunk, me, team);
      long s0 = 0, s1 = 0;
      while (claim(s0, s1)) body(s0, s1);
    } else {
      for (int w = me; w < nthreads; w += team) body(bounds[(size_t)w], bounds[(size_t)w + 1]);
    }
  };
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
  {
    const int me = omp_get_thread_num(), team = omp_get_num_threads();
    SegmentBits bits(words_cap);
    bool mine_ordered = true;
    // The count reads both operands' indices: 16 per block, as the team rule counts it.
    share(me, team, ca, 16, count_call,
          [&](long s0, long s1) { count(s0, s1, bits, mine_ordered); });
    if (!mine_ordered) ordered.store(false, std::memory_order_relaxed);
    barrier.wait(team);
    if (me == 0 && ordered.load(std::memory_order_relaxed)) {
      cc[0] = 0;
      for (long s = 0; s < nseg; ++s) cc[s + 1] += cc[s];
      blocks_c = (long)cc[nseg];
      try {
        std::tie(ic, vc) = allocate(blocks_c);
      } catch (...) {
        error = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
      }
    }
    barrier.wait(team);
    if (ordered.load(std::memory_order_relaxed) && !failed.load(std::memory_order_relaxed) &&
        blocks_c > 0)
      share(me, team, Intersection ? ca : cc, bv + 16, fill_call,
            [&](long s0, long s1) { fill(s0, s1, bits); });
  }
  if (error) std::rethrow_exception(error);
  return ordered.load(std::memory_order_relaxed);
}

template <typename T, typename I, bool Intersection, typename Allocate>
bool pair_in_one_region(const I* ca, const I* ia, const T* va, const I* cb, const I* ib,
                        const T* vb, long nseg, long block_cols, long bv, T alpha, T beta, I* cc,
                        Allocate allocate, int nthreads) {
  const long words_cap = std::min<long>(kSumBitWords, block_cols / 64 + 1);
  auto run = [&](auto size) {
    return pair_in_one_region_sized<T, I, Intersection, decltype(size)::value>(
        ca, ia, va, cb, ib, vb, nseg, words_cap, bv, alpha, beta, cc, allocate, nthreads);
  };
  // The block sizes the fills are unrolled for: the sum's as before, the product's fewer.
  switch (bv) {
    case 1: return run(std::integral_constant<int, 1>{});
    case 4: return run(std::integral_constant<int, 4>{});
    case 16: return run(std::integral_constant<int, 16>{});
    case 64: return run(std::integral_constant<int, 64>{});
    default: break;
  }
  if constexpr (!Intersection) {
    switch (bv) {
      case 9: return run(std::integral_constant<int, 9>{});
      case 256: return run(std::integral_constant<int, 256>{});
      case 1024: return run(std::integral_constant<int, 1024>{});
      default: break;
    }
  }
  return run(std::integral_constant<int, 0>{});
}

// ---------------------------------------------------------------------------------------
// A block matrix times a dense matrix D elementwise, on the block matrix's blocks: out_p =
// v_p * D at the block's entries, D read at D[i * sr + j * sc] (a broadcast dimension has
// stride 0). out holds the blocks in storage order, in the values' order inside a block.

template <typename T, typename I, bool ColumnInner>
static void sample_segments(const I* comp, const I* idx, long s0, long s1, bool by_columns,
                            int br, int bc, const T* SCORCH_BSR_RESTRICT values,
                            const T* SCORCH_BSR_RESTRICT D, long sr, long sc,
                            T* SCORCH_BSR_RESTRICT out) {
  const long base = (long)comp[0];
  const long bv = (long)br * bc;
  for (long s = s0; s < s1; ++s) {
    for (long p = (long)comp[s] - base; p < (long)comp[s + 1] - base; ++p) {
      const long I_ = by_columns ? (long)idx[p] : s;
      const long J_ = by_columns ? s : (long)idx[p];
      const T* v = values + p * bv;
      T* o = out + p * bv;
      const T* d0 = D + I_ * br * sr + J_ * bc * sc;
      if constexpr (ColumnInner) {
        for (int c = 0; c < bc; ++c) {
          const T* dc = d0 + (long)c * sc;
          for (int r = 0; r < br; ++r)
            o[(long)c * br + r] = v[(long)c * br + r] * dc[(long)r * sr];
        }
      } else {
        for (int r = 0; r < br; ++r) {
          const T* dr = d0 + (long)r * sr;
          const T* vr = v + (long)r * bc;
          T* orow = o + (long)r * bc;
          if (sc == 1) {
#pragma omp simd
            for (int c = 0; c < bc; ++c) orow[c] = vr[c] * dr[c];
          } else {
            for (int c = 0; c < bc; ++c) orow[c] = vr[c] * dr[(long)c * sc];
          }
        }
      }
    }
  }
}

template <typename T, typename I>
void block_sample_product(const I* comp, const I* idx, long nseg, bool by_columns, int br,
                          int bc, bool column_inner, const T* values, const T* D, long sr,
                          long sc, T* out, int nthreads) {
  auto run = [&](long s0, long s1) {
    if (column_inner)
      sample_segments<T, I, true>(comp, idx, s0, s1, by_columns, br, bc, values, D, sr, sc,
                                  out);
    else
      sample_segments<T, I, false>(comp, idx, s0, s1, by_columns, br, bc, values, D, sr, sc,
                                   out);
  };
  over_claims(comp, nseg, (long)br * bc, (long)br * bc, nthreads, run);
}

// ---------------------------------------------------------------------------------------
// A block matrix's values times a number, divided by one, or negated: out[e] = x[e] * c,
// x[e] / c or -x[e] over n values. The result keeps the operand's pattern.

template <typename T>
void scaled_values(const T* x, T c, long n, T* out, int nthreads) {
  over_ranges(n, nthreads, [=](long begin, long end) {
#pragma omp simd
    for (long e = begin; e < end; ++e) out[e] = x[e] * c;
  });
}

template <typename T>
void negated_values(const T* x, long n, T* out, int nthreads) {
  over_ranges(n, nthreads, [=](long begin, long end) {
#pragma omp simd
    for (long e = begin; e < end; ++e) out[e] = -x[e];
  });
}

// The quotient loop is compiled without the module's -ffast-math, which lets a compiler
// multiply by 1 / c in place of dividing by c: that product can differ from the quotient
// in the last bit, and torch divides.
#if defined(__clang__)
#pragma float_control(precise, on, push)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-fast-math")
#endif
inline void divided_values(const float* x, float c, long n, float* out, int nthreads) {
  over_ranges(n, nthreads, [=](long begin, long end) {
#pragma omp simd
    for (long e = begin; e < end; ++e) out[e] = x[e] / c;
  });
}

inline void divided_values(const double* x, double c, long n, double* out, int nthreads) {
  over_ranges(n, nthreads, [=](long begin, long end) {
#pragma omp simd
    for (long e = begin; e < end; ++e) out[e] = x[e] / c;
  });
}
#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

}  // namespace scorch_blocked

#endif  // SCORCH_BSR_H
