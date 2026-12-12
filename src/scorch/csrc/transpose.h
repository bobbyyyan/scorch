// Transposes of dense row-major matrices, dst = src^T: cache-blocked, with an in-register
// transpose per micro-tile (AVX2: 8 x 8 float32, 4 x 4 float64; NEON: 4 x 4 float32, 2 x 2
// float64; scalar at the edges). A transpose is exact, so the result is bit-identical to torch's
// `src.t().contiguous()`; only the order of the reads and writes differs.
//
// Header-only, and it includes no torch header. scorch_kernels (spmm.h,
// scorch_transpose_2d_float_core: the drop-in Linear path and the C entry point's x @ A) and
// scorch_blocked (blocked_ops.cpp: the blocked products that read a dense operand by columns)
// compile the same code, each with its own thread pool: the Pool argument of
// scorch_transpose_into supplies get_num_threads() and parallel_for(begin, end, grain, f), which
// are scorch_kernels' (scorch_ops' services) in the one and ATen's in the other.
#ifndef SCORCH_TRANSPOSE_H
#define SCORCH_TRANSPOSE_H

#include <algorithm>
#include <cstdint>
#include <type_traits>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "scorch_policy.h"  // SCORCH_POOL_SPLIT_MIN_ELEMS


#if defined(__AVX2__) && defined(__FMA__)
// Transpose one 8x8 float tile: reads 8 rows of src (stride `ss` floats apart),
// writes 8 rows of dst (stride `ds` floats apart). Standard AVX2 unpack/shuffle/
// permute transpose (loadu/storeu -- tiles need not be 32B-aligned).
static inline void scorch_transpose_8x8_avx2(const float* __restrict__ src,
                                             int64_t ss,
                                             float* __restrict__ dst,
                                             int64_t ds) {
  __m256 r0 = _mm256_loadu_ps(src + 0 * ss);
  __m256 r1 = _mm256_loadu_ps(src + 1 * ss);
  __m256 r2 = _mm256_loadu_ps(src + 2 * ss);
  __m256 r3 = _mm256_loadu_ps(src + 3 * ss);
  __m256 r4 = _mm256_loadu_ps(src + 4 * ss);
  __m256 r5 = _mm256_loadu_ps(src + 5 * ss);
  __m256 r6 = _mm256_loadu_ps(src + 6 * ss);
  __m256 r7 = _mm256_loadu_ps(src + 7 * ss);
  __m256 t0 = _mm256_unpacklo_ps(r0, r1);
  __m256 t1 = _mm256_unpackhi_ps(r0, r1);
  __m256 t2 = _mm256_unpacklo_ps(r2, r3);
  __m256 t3 = _mm256_unpackhi_ps(r2, r3);
  __m256 t4 = _mm256_unpacklo_ps(r4, r5);
  __m256 t5 = _mm256_unpackhi_ps(r4, r5);
  __m256 t6 = _mm256_unpacklo_ps(r6, r7);
  __m256 t7 = _mm256_unpackhi_ps(r6, r7);
  __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
  __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
  __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
  __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
  __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
  __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
  __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
  __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
  _mm256_storeu_ps(dst + 0 * ds, _mm256_permute2f128_ps(s0, s4, 0x20));
  _mm256_storeu_ps(dst + 1 * ds, _mm256_permute2f128_ps(s1, s5, 0x20));
  _mm256_storeu_ps(dst + 2 * ds, _mm256_permute2f128_ps(s2, s6, 0x20));
  _mm256_storeu_ps(dst + 3 * ds, _mm256_permute2f128_ps(s3, s7, 0x20));
  _mm256_storeu_ps(dst + 4 * ds, _mm256_permute2f128_ps(s0, s4, 0x31));
  _mm256_storeu_ps(dst + 5 * ds, _mm256_permute2f128_ps(s1, s5, 0x31));
  _mm256_storeu_ps(dst + 6 * ds, _mm256_permute2f128_ps(s2, s6, 0x31));
  _mm256_storeu_ps(dst + 7 * ds, _mm256_permute2f128_ps(s3, s7, 0x31));
}
#elif defined(__ARM_NEON)
// Transpose one 4x4 float tile (NEON vtrnq + vcombine). src rows stride `ss`
// floats apart, dst rows stride `ds` floats apart.
static inline void scorch_transpose_4x4_neon(const float* __restrict__ src,
                                             int64_t ss,
                                             float* __restrict__ dst,
                                             int64_t ds) {
  float32x4_t r0 = vld1q_f32(src + 0 * ss);
  float32x4_t r1 = vld1q_f32(src + 1 * ss);
  float32x4_t r2 = vld1q_f32(src + 2 * ss);
  float32x4_t r3 = vld1q_f32(src + 3 * ss);
  float32x4x2_t a = vtrnq_f32(r0, r1);
  float32x4x2_t b = vtrnq_f32(r2, r3);
  vst1q_f32(dst + 0 * ds,
            vcombine_f32(vget_low_f32(a.val[0]), vget_low_f32(b.val[0])));
  vst1q_f32(dst + 1 * ds,
            vcombine_f32(vget_low_f32(a.val[1]), vget_low_f32(b.val[1])));
  vst1q_f32(dst + 2 * ds,
            vcombine_f32(vget_high_f32(a.val[0]), vget_high_f32(b.val[0])));
  vst1q_f32(dst + 3 * ds,
            vcombine_f32(vget_high_f32(a.val[1]), vget_high_f32(b.val[1])));
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
// Transpose one 4x4 double tile: unpack pairs within each 128-bit lane, then swap lanes.
static inline void scorch_transpose_4x4_avx2_f64(const double* __restrict__ src,
                                                 int64_t ss,
                                                 double* __restrict__ dst,
                                                 int64_t ds) {
  __m256d r0 = _mm256_loadu_pd(src + 0 * ss);
  __m256d r1 = _mm256_loadu_pd(src + 1 * ss);
  __m256d r2 = _mm256_loadu_pd(src + 2 * ss);
  __m256d r3 = _mm256_loadu_pd(src + 3 * ss);
  __m256d t0 = _mm256_unpacklo_pd(r0, r1);  // r0[0] r1[0] r0[2] r1[2]
  __m256d t1 = _mm256_unpackhi_pd(r0, r1);  // r0[1] r1[1] r0[3] r1[3]
  __m256d t2 = _mm256_unpacklo_pd(r2, r3);
  __m256d t3 = _mm256_unpackhi_pd(r2, r3);
  _mm256_storeu_pd(dst + 0 * ds, _mm256_permute2f128_pd(t0, t2, 0x20));
  _mm256_storeu_pd(dst + 1 * ds, _mm256_permute2f128_pd(t1, t3, 0x20));
  _mm256_storeu_pd(dst + 2 * ds, _mm256_permute2f128_pd(t0, t2, 0x31));
  _mm256_storeu_pd(dst + 3 * ds, _mm256_permute2f128_pd(t1, t3, 0x31));
}
#elif defined(__ARM_NEON)
// Transpose one 2x2 double tile (NEON trn1/trn2).
static inline void scorch_transpose_2x2_neon_f64(const double* __restrict__ src,
                                                 int64_t ss,
                                                 double* __restrict__ dst,
                                                 int64_t ds) {
  float64x2_t r0 = vld1q_f64(src);
  float64x2_t r1 = vld1q_f64(src + ss);
  vst1q_f64(dst, vtrn1q_f64(r0, r1));
  vst1q_f64(dst + ds, vtrn2q_f64(r0, r1));
}
#endif

// The in-register micro-tile for T: its edge (kEdge; 0 when there is none) and its transpose.
template <typename T>
struct scorch_transpose_tile {
  static constexpr int64_t kEdge = 0;
  static inline void run(const T*, int64_t, T*, int64_t) {}
};

template <>
struct scorch_transpose_tile<float> {
#if defined(__AVX2__) && defined(__FMA__)
  static constexpr int64_t kEdge = 8;
  static inline void run(const float* s, int64_t ss, float* d, int64_t ds) {
    scorch_transpose_8x8_avx2(s, ss, d, ds);
  }
#elif defined(__ARM_NEON)
  static constexpr int64_t kEdge = 4;
  static inline void run(const float* s, int64_t ss, float* d, int64_t ds) {
    scorch_transpose_4x4_neon(s, ss, d, ds);
  }
#else
  static constexpr int64_t kEdge = 0;
  static inline void run(const float*, int64_t, float*, int64_t) {}
#endif
};

template <>
struct scorch_transpose_tile<double> {
#if defined(__AVX2__) && defined(__FMA__)
  static constexpr int64_t kEdge = 4;
  static inline void run(const double* s, int64_t ss, double* d, int64_t ds) {
    scorch_transpose_4x4_avx2_f64(s, ss, d, ds);
  }
#elif defined(__ARM_NEON)
  static constexpr int64_t kEdge = 2;
  static inline void run(const double* s, int64_t ss, double* d, int64_t ds) {
    scorch_transpose_2x2_neon_f64(s, ss, d, ds);
  }
#else
  static constexpr int64_t kEdge = 0;
  static inline void run(const double*, int64_t, double*, int64_t) {}
#endif
};

// Transpose the tile rows [rB0,rB1) x cols [cB0,cB1) of the source S (rows `ls` elements
// apart) into the destination D (rows `ld` elements apart). Uses the SIMD micro-tile where
// both extents allow, scalar for the edges.
template <typename T>
static inline void scorch_transpose_block_body(const T* __restrict__ S, int64_t ls,
                                               T* __restrict__ D, int64_t ld, int64_t rB0,
                                               int64_t rB1, int64_t cB0, int64_t cB1) {
  constexpr int64_t W = scorch_transpose_tile<T>::kEdge;
  int64_t c = cB0;
  if constexpr (W > 0) {
    for (; c + W <= cB1; c += W) {
      int64_t r = rB0;
      for (; r + W <= rB1; r += W)
        scorch_transpose_tile<T>::run(S + r * ls + c, ls, D + c * ld + r, ld);
      for (; r < rB1; ++r)  // row tail for this W-wide column strip
        for (int64_t cc = c; cc < c + W; ++cc) D[cc * ld + r] = S[r * ls + cc];
    }
  }
  for (; c < cB1; ++c)  // column tail (scalar)
    for (int64_t r = rB0; r < rB1; ++r) D[c * ld + r] = S[r * ls + c];
}

#if defined(__AVX2__) && defined(__FMA__)
// The float32 block routine is a function of its own on x86-64. An 8x8 AVX2 tile reads 8 source
// rows and writes 8 destination rows, 16 addresses, and x86-64 has 16 general-purpose registers.
// Inlined into the transpose, where the caller's own values stay live across the loop, GCC 11's
// tile loop is 68-70 instructions: per tile it stores 7 vector registers to the stack, reads them
// back 11 times and reloads 13 integers, on the serial path and the threaded ones alike. Compiled
// on its own, the tile loop is 48 instructions and keeps every vector in a register, on every
// path; on an i9-14900K a 64x64 transpose ran 7.4% slower with the spills. The float64 4x4 tiles
// address 8 rows, as AArch64's float32 4x4 tiles do with 31 registers, so those stay inline.
__attribute__((noinline)) static void scorch_transpose_block_f32(
    const float* __restrict__ S, int64_t ls, float* __restrict__ D, int64_t ld, int64_t rB0,
    int64_t rB1, int64_t cB0, int64_t cB1) {
  scorch_transpose_block_body<float>(S, ls, D, ld, rB0, rB1, cB0, cB1);
}
#endif

template <typename T>
static inline void scorch_transpose_block(const T* __restrict__ S, int64_t ls,
                                          T* __restrict__ D, int64_t ld, int64_t rB0,
                                          int64_t rB1, int64_t cB0, int64_t cB1) {
#if defined(__AVX2__) && defined(__FMA__)
  if constexpr (std::is_same_v<T, float>) {
    scorch_transpose_block_f32(S, ls, D, ld, rB0, rB1, cB0, cB1);
    return;
  }
#endif
  scorch_transpose_block_body<T>(S, ls, D, ld, rB0, rB1, cB0, cB1);
}

// D (C x R, rows `ld` elements apart) = S^T, for S of R x C (rows `ls` elements apart, unit
// column stride). nthreads_override > 0 lets the transpose split over Pool's threads (torch's
// intra-op pool, through scorch_ops' services or ATen) when it is large enough to repay the
// pool's wake (below); otherwise it runs on the calling thread. The thresholds were measured for float32 and are counted in elements; a float64
// element moves twice the bytes, so float64 stays serial up to sizes a split would already
// repay, never the other way round.
template <typename T, typename Pool>
inline void scorch_transpose_into(const T* __restrict__ S, int64_t R, int64_t C,
                                  int64_t ls, T* __restrict__ D, int64_t ld,
                                  int nthreads_override) {
  if (R == 0 || C == 0) return;

  // Cache-block edge: a BSxBS float tile (64x64 = 16KB; 32KB of float64) plus its transpose
  // stays resident in L1/L2 so the scattered writes to D hit warm lines.
  constexpr int64_t BS = 64;
  const int64_t ncblk = (C + BS - 1) / BS;

  // Process a range of column blocks -> writes a contiguous band of dst rows.
  auto do_cblks = [&](int64_t b0, int64_t b1) {
    for (int64_t cb = b0; cb < b1; ++cb) {
      const int64_t cB0 = cb * BS;
      const int64_t cB1 = std::min(cB0 + BS, C);
      for (int64_t rB0 = 0; rB0 < R; rB0 += BS) {
        const int64_t rB1 = std::min(rB0 + BS, R);
        scorch_transpose_block<T>(S, ls, D, ld, rB0, rB1, cB0, cB1);
      }
    }
  };

  // Access-pattern-bound, so threading mainly helps the wide (stl10) cases;
  // share torch's warm intra-op pool (the SAME pool the fused kernel consuming
  // this output runs on) when the caller passes the host thread count.
  //
  // The grain decides everything below full-size inputs. This used to pass 1, which is
  // ATen for "split whenever there is more than one iteration", so an 8 KiB transpose
  // opened a thread team. Opening one costs ~10 us at four torch threads and ~22 us at
  // eight on an Apple M5, and ~2-3 us at four and ~18-20 us at thirty-two on a 32-core
  // x86 -- against a serial transpose of that same data in 0.3-1.3 us. Nothing was bought
  // with it: below the threshold the serial kernel is not merely adequate, it is 2.0-7.8x
  // faster than the `.contiguous()` scatter it exists to replace, so staying serial gives
  // up nothing at all.
  //
  // SCORCH_TRANSPOSE_PARALLEL_ELEMS is that threshold in elements, converted to blocks
  // because ATen's grain is expressed in units of the iteration space: one column block is
  // R*BS elements, so `parallel_for` splits exactly when the whole transpose exceeds the
  // threshold, and each worker then gets at least that much work.
  //
  // The threshold has to clear one bar in particular. This kernel is already shipped and
  // `fast_transpose` / `sparse_linear` call it with the host thread count, so every shape
  // with more than one column block ran threaded before. Raising the grain can only move a
  // shape from threaded to serial, so any shape it moves the wrong way is a regression in a
  // path that has been measured. Candidate rules were therefore replayed against both
  // modes' measured times over a 40-shape grid (R in {8,32,64,256,784}, C in {64..20000})
  // on two hosts at two thread counts each -- 160 cells -- and scored on how many shapes
  // they made slower than always-threaded.
  //
  // `max(32768, 4096 * threads)` is the rule that regresses nothing on any of the 160
  // cells while improving 15-21 shapes per grid, geomean 1.37-3.13x and up to 80x on the
  // small ones. The floor is the work below which no pool size is worth a launch; above it
  // the threshold grows with the pool because the launch cost does. Fixed thresholds tuned
  // for the best average instead (65536, 131072) do buy a little more -- three or four extra
  // shapes per grid -- and pay for it by making two to five shapes up to 1.8x slower than
  // what already ships, which is not a trade this gets to make.
  //
  // What this does not do is pick the better mode everywhere. On the M5 the worst shape
  // lands within a few percent of `.contiguous()` at four threads and about 1.6x below it at
  // eight, where a higher threshold would have fixed both. Element count alone cannot
  // separate these cases -- 784x256 and 256x784 are the same 200704 elements and want
  // opposite modes, because the block geometry differs -- and the two hosts want different
  // constants anyway: per thread, opening the team costs ~2.7 us on the M5 against ~0.6 us
  // on the x86. Suiting both would mean calibrating that cost once per process. Until then
  // the rest is left on the table rather than bought with a regression.
  const int64_t SCORCH_TRANSPOSE_PARALLEL_ELEMS =
      std::max<int64_t>(32768, 4096 * (int64_t)Pool::get_num_threads());
  const int64_t grain_blocks = std::max<int64_t>(
      1, SCORCH_TRANSPOSE_PARALLEL_ELEMS / std::max<int64_t>(1, R * BS));
  // Column blocks are the only unit of work above, so a matrix with fewer of them than the pool
  // has threads -- every n x k operand with k <= 64, which is what x @ A transposes on its way in
  // and out -- ran on ceil(C / 64) workers: an 82670 x 32 transpose ran serially, 402 us on an M5
  // against 100 us for its 32 x 82670 transpose, the same data. Such a matrix is cut into row
  // bands of whole 64-row tiles instead, one or more per worker of the pool.
  //
  // All or nothing, and only above a size. torch's parallel_for wakes its whole team whatever the
  // number of tasks, so a split pays that wake in full and fewer workers only waste woken threads
  // -- on MKT under close pinning consecutive threads are SMT siblings, and two workers ran a
  // 33 us transpose in 65 us. The wake costs ~4 us there and ~19 us on an M5 (six threads), and a
  // split cannot repay it until the serial transpose takes longer than that. That size,
  // SCORCH_POOL_SPLIT_MIN_ELEMS (393216 elements), is the M5's wake at the fastest serial rate
  // either host measured (0.048 ns per element, a one-column copy). Tall shapes 784..262144 x 1..64 swept at every worker count on both hosts:
  // from there up a full-width split beat serial on all of them (geomean 0.72 M5, 0.54 MKT), and
  // below it some shape lost on the M5 at every lower threshold tried (32768 x 4, 1.83x at
  // 131072). The general threshold still applies where it is larger (pools above 96 threads).
  const int64_t pool = Pool::get_num_threads();
  const int64_t elems = R * C;
  const int64_t nrblk = (R + BS - 1) / BS;
  const bool banded = nthreads_override > 0 && pool > 1 && ncblk < pool && nrblk > 1 &&
                      elems >= std::max<int64_t>(SCORCH_POOL_SPLIT_MIN_ELEMS,
                                                SCORCH_TRANSPOSE_PARALLEL_ELEMS);
  if (banded) {
    const int64_t bands = std::min(nrblk, (pool + ncblk - 1) / ncblk);
    const int64_t band_rows = (nrblk + bands - 1) / bands * BS;
    const int64_t nbands = (R + band_rows - 1) / band_rows;
    Pool::parallel_for(0, ncblk * nbands, 1, [&](int64_t t0, int64_t t1) {
      for (int64_t t = t0; t < t1; ++t) {
        const int64_t cB0 = t / nbands * BS, cB1 = std::min(cB0 + BS, C);
        const int64_t r0 = t % nbands * band_rows, r1 = std::min(r0 + band_rows, R);
        for (int64_t rB0 = r0; rB0 < r1; rB0 += BS)
          scorch_transpose_block<T>(S, ls, D, ld, rB0, std::min(rB0 + BS, r1), cB0, cB1);
      }
    });
  } else if (nthreads_override > 0) {
    Pool::parallel_for(0, ncblk, grain_blocks,
                       [&](int64_t b0, int64_t b1) { do_cblks(b0, b1); });
  } else {
    do_cblks(0, ncblk);
  }
}

#endif  // SCORCH_TRANSPOSE_H
