#pragma once

// Kernels for the gradients of a sparse x dense product, used by scorch/_core/autograd.py.
//
// For out = A @ B with A sparse (m x n, CSR) and B dense (n x k):
//   dL/dB          = A^T @ G           an SpMM against A's transpose
//   dL/dA[i, j]    = G[i, :] . B[j, :] at the stored (i, j) only: a sampled dense-dense
//                                      product (SDDMM), one dot product per nonzero
// with G = dL/d(out). The SpMM runs on the ordinary drop-in path (a CSR operand for A^T,
// planned like any other); these are the two pieces that path does not have.
//
// Neither kernel validates index arrays. The caller (autograd.py) screens them through the
// call boundary's verdict memo before the first use and re-checks their identity and version
// counter before every later one, the same contract the plans in plan.h keep.
//
// Compiled into scorch_kernels only (kernel_library_abi.h), without torch headers, by
// scorch_kernels_grad.cpp, the one translation unit that includes this file; scorch_ops calls
// these kernels through sparse_grad_ops.h, which checks the operands, allocates the results
// and times each call.

#include "kernel_library_support.h"

#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "scorch_policy.h"

// The restrict qualifier, spelled as the kernel headers spell it (an identical definition);
// after the includes, since kernel_support.h undefines it at its end.
#define SCORCH_RESTRICT __restrict__

namespace scorch_native {

// ---------------------------------------------------------------------------------------------
// CSR transpose
//
// (positions, coordinates) of an m x n CSR matrix -> (positions, coordinates, perm) of its
// n x m transpose, where nonzero q of the transpose is nonzero perm[q] of the original, so the
// transpose's values are values[perm]. A counting sort on the column index, filled in row
// order, so it is stable: each row of the transpose lists its column indices (the original's
// rows) in increasing order, which is the sorted CSR the kernels expect, and the result does
// not depend on how the work is split.
//
// Sequential. It runs once per sparsity structure -- autograd.py caches the result against the
// arrays' identity and version -- so its cost is paid on the first backward pass through a
// structure, not on every one.
//
// The caller gives the transpose's arrays: positions of cols + 1 entries, zeroed, and
// coordinates and perm of positions[rows] entries each.
//
// The scatter uses the transpose's own positions as its cursor and shifts them back one place
// afterwards, as SciPy's csr_tocsc does, so it needs no scratch array. The pointers are not
// restrict-qualified, on purpose: a store through tpos may then alias one through tcrd, and the
// compiler keeps the scatter's stores in program order, the cursor's increment first. With a
// cursor array the compiler knew to be fresh memory, GCC 11 on x86-64 stored tcrd ahead of the
// increment, and the 4096- and 131072-row transposes ran 2.4% slower on an i9-14900K than with
// the increment first.
template <typename I, typename O>
void csr_transpose_typed(const I* pos, const I* crd, int64_t rows, int64_t cols, O* tpos, O* tcrd,
                         int64_t* tperm) {
  const int64_t nnz = static_cast<int64_t>(pos[rows]);
  for (int64_t q = 0; q < nnz; ++q) ++tpos[static_cast<int64_t>(crd[q]) + 1];
  for (int64_t j = 0; j < cols; ++j) tpos[j + 1] += tpos[j];
  // tpos[c] is now where column c starts; each placement moves it one on, so after the scatter
  // it holds where column c + 1 starts.
  for (int64_t i = 0; i < rows; ++i) {
    const int64_t end = static_cast<int64_t>(pos[i + 1]);
    for (int64_t q = static_cast<int64_t>(pos[i]); q < end; ++q) {
      const O dst = tpos[static_cast<int64_t>(crd[q])]++;
      tcrd[dst] = static_cast<O>(i);
      tperm[dst] = q;
    }
  }
  for (int64_t j = cols; j > 0; --j) tpos[j] = tpos[j - 1];
  tpos[0] = 0;
}

// ---------------------------------------------------------------------------------------------
// The values of a transposed structure
//
// out[q] = values[perm[q]], with perm from csr_transpose: the values its nonzeros hold.
// autograd.py runs x @ A as (A^T @ x^T)^T and refills these on every call (a write to A's values
// through .data moves no version counter, so a refill only when a stamp moved can serve stale
// values). torch's index_select took 0.26-0.63 ns per element for it on an M5 at any thread
// count, 0.33 ns even for the identity permutation; this loop is a copy with one indirect read.
// It splits across torch's pool, all of it, from SCORCH_POOL_SPLIT_MIN_ELEMS elements up, where
// waking the team is sure to pay for work at least as costly per element as a copy.
//
// perm is trusted, as csr_transpose produced it: a permutation of [0, values.numel()).
template <typename T>
static void gather_values_range(const T* SCORCH_RESTRICT values,
                                const int64_t* SCORCH_RESTRICT perm, T* SCORCH_RESTRICT out,
                                int64_t begin, int64_t end) {
  for (int64_t q = begin; q < end; ++q) out[q] = values[perm[q]];
}

// T is float or double, or, for the values whose gather computes nothing (float16, bfloat16,
// complex64, complex128), an integer or ScorchBits128 of their width (sparse_grad_ops.h).
template <typename T>
void gather_values_core(const T* values, const int64_t* perm, T* out, int64_t n,
                        int64_t nthreads_override) {
  const int64_t pool = scorch_kernels::get_num_threads();
  if (nthreads_override > 0 && pool > 1 && n >= SCORCH_POOL_SPLIT_MIN_ELEMS) {
    scorch_kernels::parallel_for(0, n, (n + pool - 1) / pool, [&](int64_t b, int64_t e) {
      gather_values_range(values, perm, out, b, e);
    });
  } else {
    gather_values_range(values, perm, out, 0, n);
  }
}

// ---------------------------------------------------------------------------------------------
// SDDMM on a CSR structure: out[q] = x[i, :] . y[crd[q], :] for every stored q of row i.
//
// Its memory traffic is an SpMM's with the direction of the dense rows reversed: each nonzero
// gathers one row of y (an SpMM gathers one row of B) and the row of x is reused across the
// nonzeros of row i (an SpMM's output row is). So it takes the SpMM's thread rule and work
// measure, and launches exactly as the drop-in SpMM does (scorch_spmm_full_team and
// scorch_spmm_on_torch_pool in scorch_policy.h, the launch in spmm_csr_v2_core): on torch's own
// pool when the caller runs a pipeline of torch ops, inline when one worker is enough, a private
// team otherwise. A training step alternates this kernel with torch's ops, and a private team of
// another width there costs a libgomp pool resize per call -- the first version of this kernel,
// an `omp parallel for` of its own width, lost to MKL on MKT for exactly that.
//
// Each worker takes a contiguous range of rows holding an equal share of the nonzeros: a row's
// cost is its nonzero count, the output is written per nonzero, so no worker shares a write and
// the result does not depend on how many workers there were.
template <typename I, typename T>
void sddmm_csr_rows(const I* SCORCH_RESTRICT pos, const I* SCORCH_RESTRICT crd,
                    const T* SCORCH_RESTRICT x, const T* SCORCH_RESTRICT y, T* SCORCH_RESTRICT out,
                    int64_t rows, int64_t k, int nthreads, bool on_torch_pool) {
  const int64_t nnz = static_cast<int64_t>(pos[rows]);
  // The first row of worker w's share: the first row whose nonzeros start at or after w/team of
  // them. The last worker also takes any empty rows at the end.
  auto first_row = [&](int64_t w, int64_t team) -> int64_t {
    if (w >= team) return rows;
    const int64_t target = nnz / team * w + nnz % team * w / team;
    return std::lower_bound(pos, pos + rows + 1, target,
                            [](I p, int64_t t) { return static_cast<int64_t>(p) < t; }) -
           pos;
  };
  auto worker = [&](int w, int team) {
    const int64_t lo = first_row(w, team), hi = first_row(w + 1, team);
    for (int64_t i = lo; i < hi; ++i) {
      const T* SCORCH_RESTRICT xi = x + i * k;
      const int64_t end = static_cast<int64_t>(pos[i + 1]);
      for (int64_t q = static_cast<int64_t>(pos[i]); q < end; ++q) {
        const T* SCORCH_RESTRICT yj = y + static_cast<int64_t>(crd[q]) * k;
        T acc = 0;
#pragma omp simd reduction(+ : acc)
        for (int64_t t = 0; t < k; ++t) acc += xi[t] * yj[t];
        out[q] = acc;
      }
    }
  };
  // The launch of spmm_csr_v2_core, step for step (see the measurements there).
  if (on_torch_pool) {
    if (nthreads >= 2 * scorch_kernels::get_num_threads()) {
#pragma omp parallel num_threads(nthreads)
      worker(omp_get_thread_num(), omp_get_num_threads());
    } else {
      scorch_kernels::parallel_for(0, (int64_t)nthreads, 1, [&](int64_t wbeg, int64_t wend) {
        for (int64_t w = wbeg; w < wend; ++w) worker(static_cast<int>(w), nthreads);
      });
    }
  } else if (nthreads <= 1) {
    worker(0, 1);
  } else {
#pragma omp parallel num_threads(nthreads)
    worker(omp_get_thread_num(), omp_get_num_threads());
  }
}

// The thread count and launch of sddmm_csr_rows, chosen from nnz, the structure's coordinate
// count, as the SpMM chooses them. The caller has dealt with an empty structure or k == 0.
template <typename I, typename T>
void sddmm_csr_core(const I* positions, const I* coordinates, const T* x, const T* y, T* out,
                    int64_t rows, int64_t k, int64_t nnz, int64_t nthreads_override,
                    bool atparallel) {
  const long work = scorch_spmm_work((long)nnz, 0, (long)k, (long)k);
  const int nthreads =
      scorch_spmm_nthreads(work, (long)rows, (int)nthreads_override, (long)nnz * (long)k,
                           (long)nnz, scorch_spmm_full_team(atparallel));
  const bool on_pool =
      scorch_spmm_on_torch_pool(atparallel, (int)nthreads_override, nthreads, work, (long)rows);
  sddmm_csr_rows<I, T>(positions, coordinates, x, y, out, rows, k, nthreads, on_pool);
}

}  // namespace scorch_native
