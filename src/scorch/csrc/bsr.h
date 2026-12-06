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
// Threads take contiguous ranges of block rows that hold about the same work: each stored
// block counts bc units and each block row one more for its stores (block_row_bounds).
//
// This file includes no torch header: callers pass raw pointers, extents and the number of
// threads (blocked_ops.cpp computes it with scorch_nthreads, as the CSR kernels do).
#ifndef SCORCH_BSR_H
#define SCORCH_BSR_H

#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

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

// Runs body(i0, i1) over the block-row ranges of `parts` threads.
template <typename I, typename Body>
static void over_block_rows(const I* crow, long block_rows, long bc, int nthreads, Body body) {
  if (nthreads <= 1 || block_rows <= 1) {
    body(0L, block_rows);
    return;
  }
  std::vector<long> bounds;
  block_row_bounds(crow, block_rows, bc, nthreads, bounds);
#pragma omp parallel num_threads(nthreads)
  {
    const int t = omp_get_thread_num();
    if (t < nthreads && bounds[t] < bounds[t + 1]) body(bounds[t], bounds[t + 1]);
  }
}

// Picks the compile-time block width (0: run time) and row group for matmul_rows.
template <typename T, typename I, bool ColumnInner, bool Permuted, bool TransposedC>
static void matmul_dispatch(const I* crow, const I* col, const I* perm, const T* values,
                            long block_rows, int br, int bc, const T* B, long ldb, long k, T* C,
                            long ldc, int nthreads) {
  auto run = [&](auto mr, auto bcc) {
    constexpr int MR = decltype(mr)::value;
    constexpr int BCC = decltype(bcc)::value;
    over_block_rows(crow, block_rows, bc, nthreads, [&](long i0, long i1) {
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
    over_block_rows(crow, block_rows, bc, nthreads, [&](long i0, long i1) {
      matvec_rows<T, I, BRC, BCC, ColumnInner, Permuted>(crow, col, perm, values, br, bc, x, y,
                                                         i0, i1);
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

}  // namespace scorch_blocked

#endif  // SCORCH_BSR_H
