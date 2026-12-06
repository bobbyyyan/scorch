// The sparse products of scorch_kernels (kernel_library_abi.h): CSR SpMV, CSR x CSR SpGEMM (in
// one pass, or as a symbolic and a numeric phase), COO x COO SpGEMM and COO SDDMM. Compiled into
// scorch_kernels only, without torch headers, by scorch_kernels_sparse.cpp, the one translation
// unit that includes this file (it defines functions that are not inline); scorch_ops calls them
// through kernels_ops.h, which unpacks the operands and makes the results tensors.

#include "kernel_library_support.h"

#include <vector>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>

#include "scorch_policy.h"  // shared scorch_nthreads / scorch_chunk (see header.h)

// After the includes: kernel_support.h undefines SCORCH_RESTRICT at its end.
#define SCORCH_PRAGMA_UNROLL _Pragma("unroll")
#define SCORCH_LIKELY(x) __builtin_expect(!!(x), 1)
#define SCORCH_UNLIKELY(x) (x)
#define SCORCH_RESTRICT __restrict__

// A row's dot product with the dense vector, held in ACC independent accumulator chains.
//
// The shipped loop is ONE chain, and the compiler does not fix that. Built with
// -O3 -march=native -ffast-math -funroll-loops, GCC unrolls it eight to sixteen deep but does
// not reassociate: on this host every FMA in the disassembled float and double bodies targets
// the same register (%xmm0), so a row costs one FMA LATENCY -- four cycles -- per nonzero
// regardless of what the memory system is doing. It also never vectorises, because the B load
// is indirect and GCC declines to form a gather inside a reduction. ACC chains issue the same
// instructions and divide that latency by ACC, until the loads bind instead.
//
// ACC == 1 reproduces the shipped loop: nb == n, so the remainder loop cannot execute and the
// cross-chain sum is a single copy. That is what keeps the default attributable.
template <typename scalar_t, int ACC>
static inline scalar_t scorch_spmv_row(
    const int* SCORCH_RESTRICT A1_crd, const scalar_t* SCORCH_RESTRICT A_val,
    const scalar_t* SCORCH_RESTRICT B_val, int pA_begin, int pA_end) {
  // ACC == 1 is the shipped loop reproduced character for character, and it is a separate
  // branch rather than a special case of the general one on purpose: written as
  // `nb = n - n % ACC` with a remainder loop, ACC == 1 makes both provably dead and the
  // compiler STILL emitted them -- a full normalised disassembly of the object moved by 3040
  // lines, including a vector zero and a block-count guard this function never had. So the
  // default path is spelled out instead, and the object is byte-identical to before the change.
  if constexpr (ACC == 1) {
    scalar_t accum = static_cast<scalar_t>(0);
    for (int pA1 = pA_begin; pA1 < pA_end; pA1++) {
      int j = A1_crd[pA1];
      accum += A_val[pA1] * B_val[j];
    }
    return accum;
  } else {
    scalar_t acc[ACC];
    for (int s = 0; s < ACC; s++) acc[s] = static_cast<scalar_t>(0);
    const int n = pA_end - pA_begin;
    const int nb = n - n % ACC;
    for (int t = 0; t < nb; t += ACC) {
      for (int s = 0; s < ACC; s++)
        acc[s] += A_val[pA_begin + t + s] * B_val[A1_crd[pA_begin + t + s]];
    }
    scalar_t r = acc[0];
    for (int s = 1; s < ACC; s++) r += acc[s];
    for (int q = pA_begin + nb; q < pA_end; q++) r += A_val[q] * B_val[A1_crd[q]];
    return r;
  }
}

// C = A x B for CSR A (C0_size rows) and a dense vector B, into the caller's C_values.
template <typename scalar_t>
void spmv_csr_core(int C0_size, const int* A1_pos, const int* A1_crd, const scalar_t* A_val,
                   const scalar_t* B_val, scalar_t* C_values) {

  // How many independent accumulator chains a row runs. 1 is the shipped path and stays the
  // default until a grid says otherwise; the hook is how the ladder gets measured. Only powers
  // of two up to 8 are instantiated, and anything else falls back to 1 rather than silently
  // picking a neighbour.
#ifdef SCORCH_TUNE_HOOKS
  int spmv_accum = SCORCH_SPMV_ACCUM;
  { const char* e = std::getenv("SCORCH_SPMV_ACCUM");
    if (e && *e) { long v = std::atol(e);
      if (v == 1 || v == 2 || v == 4 || v == 8) spmv_accum = (int)v; } }
#else
  // constexpr, not const: it is what lets the switch below fold away entirely in the shipped
  // build, so the other three instantiations are never emitted.
  constexpr int spmv_accum = SCORCH_SPMV_ACCUM;
#endif
  // The schedule is deliberately left as it ships. Row length varies by orders of magnitude on
  // a power-law matrix and a static split is the wrong decomposition for that, but changing it
  // in the same step as the accumulator count would make neither attributable.
  #define SCORCH_SPMV_LOOP(AC) \
    _Pragma("omp parallel for schedule(static)") \
    for (int i = 0; i < C0_size; i++) \
      C_values[i] = scorch_spmv_row<scalar_t, AC>( \
          A1_crd, A_val, B_val, A1_pos[i], A1_pos[i + 1]);
  // The one-chain case is written out here rather than routed through the helper, and this
  // duplication is exactly what byte-identity costs. Reaching the same loop through a call
  // changes WHEN A1_pos[i + 1] is loaded -- the bound becomes an argument evaluated before the
  // call instead of a condition inside it -- and the object moved by 55 lines of addressing and
  // scheduling at an identical instruction count. Written at its original call site the object
  // is unchanged, which is what lets this land without a waiver. In the shipped build
  // spmv_accum is constexpr 1, so everything below folds away and the other three
  // instantiations are never emitted.
  if (spmv_accum == 1) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < C0_size; i++) {
      scalar_t accum = static_cast<scalar_t>(0);
      for (int pA1 = A1_pos[i]; pA1 < A1_pos[i + 1]; pA1++) {
        int j = A1_crd[pA1];
        accum += A_val[pA1] * B_val[j];
      }
      C_values[i] = accum;
    }
  } else {
    switch (spmv_accum) {
      case 2: SCORCH_SPMV_LOOP(2); break;
      case 4: SCORCH_SPMV_LOOP(4); break;
      default: SCORCH_SPMV_LOOP(8); break;
    }
  }
  #undef SCORCH_SPMV_LOOP
}

// The three arrays of a CSR x CSR product, each a buffer the kernel allocated and hands to
// scorch_ops whole (scorch_kernels::array::adopt): what spmspm_csr_core returns, for the legacy
// binding to pack into a Tensor and for the C entry to hand to csr_result_as_torch
// (result_builders.h).
template <typename scalar_t, typename index_t>
struct SpgemmCsrArrays {
  scorch_kernels::array<index_t> positions;
  scorch_kernels::array<index_t> coordinates;
  scorch_kernels::array<scalar_t> values;
};

// C = A x B for CSR A (A0_size rows) and CSR B (B0_size rows, C1_size columns), over raw int32
// index arrays. `index_t` is the result's index type, int32_t or int64_t: the kernel writes it
// directly, so a result of either type costs no widening copy (which one a caller asks for is
// decided by measurement, not here).
//
// The rows of A and B need not have their column coordinates in order, and a row may repeat a
// coordinate: each row of C is accumulated through a dense workspace and a linked list of the
// columns it touched, so the sum does not depend on the order the entries are visited in, and a
// repeated coordinate contributes its value again, as torch's to_dense counts it. The result's
// rows are always sorted and distinct (the per-row sort below) -- torch's own CSR invariant,
// which torch's mul and sparse_mask rely on.
template <typename scalar_t, typename index_t>
SpgemmCsrArrays<scalar_t, index_t> spmspm_csr_core(const int A0_size, const int* SCORCH_RESTRICT A1_pos,
                                const int* SCORCH_RESTRICT A1_crd,
                                const scalar_t* SCORCH_RESTRICT A_val, const int B0_size,
                                const int* SCORCH_RESTRICT B1_pos,
                                const int* SCORCH_RESTRICT B1_crd,
                                const scalar_t* SCORCH_RESTRICT B_val, const int C1_size) {
  static_assert(std::is_same<index_t, int32_t>::value || std::is_same<index_t, int64_t>::value,
                "a CSR result's index type is int32 or int64");
  // Estimate the multiply's work (A nonzeros x average B row length) to drive the
  // adaptive threading below.
  const long A_nnz = A1_pos[A0_size];
  const long B_nnz = B1_pos[B0_size];
  const long avg_B_row = B0_size > 0 ? (B_nnz / B0_size) + 1 : 1;
  const long flop_est = A_nnz * avg_B_row;
  // Work-aware thread cap + adaptive schedule chunk from the shared policy
  // (scorch/csrc/scorch_policy.h): work = flop_est (A_nnz*avg_B_row), grain = SCORCH_GRAIN_SPMSPM.
  // scorch_nthreads reproduces this kernel's former inline decision exactly —
  // clamp(min(flop_est/3000, A0_size/16), 1, omp_get_num_procs()) — and scorch_chunk the
  // matching clamp(A0_size/(nthreads*7), 4, 64). The dynamic-schedule chunk is the dominant
  // lever: a coarse fixed chunk starves load-balancing so the join barrier stalls on the
  // slowest cores (e.g. a hybrid Intel P+E CPU's E-cores, a 4-7x cliff).
  const int nthreads = scorch_nthreads(flop_est, A0_size, SCORCH_GRAIN_SPMSPM);
  const int chunk = scorch_chunk(A0_size, flop_est, SCORCH_GRAIN_SPMSPM);
  const size_t column_count = static_cast<size_t>(C1_size);
  const auto cache_line_stride = [nthreads](size_t count, size_t element_size) {
    if (count == 0) return size_t{0};
    if (nthreads == 1) return count;
    const size_t elements_per_line = std::max<size_t>(1, 64 / element_size);
    const size_t padded =
        ((count + elements_per_line - 1) / elements_per_line) *
        elements_per_line;
    // Keep an unused cache line between unaligned new[]-backed worker slices.
    return padded + elements_per_line;
  };
  const size_t next_stride = cache_line_stride(column_count, sizeof(int));
  auto next_by_worker = scorch_make_unique_array_pool<int>(
      static_cast<size_t>(nthreads), next_stride);
  std::fill_n(next_by_worker.get(),
              scorch_checked_size_product(static_cast<size_t>(nthreads),
                                          next_stride),
              -1);

  // Phase 1: Count nnz directly into the eventual position owner. Keeping the
  // counts in slots [1, rows] lets Phase 2 prefix them in place, avoiding a
  // second temporary allocation and copy while ownership remains move-only.
  auto C1_pos_owner = scorch_make_unique_array_pool<index_t>(
      1, static_cast<size_t>(A0_size) + 1);
  index_t* C1_pos_data = C1_pos_owner.get();
  C1_pos_data[0] = 0;

  #pragma omp parallel num_threads(nthreads)
  {
    // Thread-local linked-list slice from the serially allocated workspace pool.
    int* SCORCH_RESTRICT next =
        next_by_worker.get() +
        static_cast<size_t>(omp_get_thread_num()) * next_stride;

    #pragma omp for schedule(dynamic, chunk)
    for (int i = 0; i < A0_size; i++) {
      int head = -2;
      int length = 0;

      for (int pA1 = A1_pos[i]; pA1 < A1_pos[i + 1]; pA1++) {
        int j = A1_crd[pA1];
        for (int pB1 = B1_pos[j]; pB1 < B1_pos[j + 1]; pB1++) {
          int k = B1_crd[pB1];
          if (next[k] == -1) {
            next[k] = head;
            head = k;
            length++;
          }
        }
      }

      C1_pos_data[i + 1] = length;

      // Reset linked list
      while (head >= 0) {
        int temp = head;
        head = next[head];
        next[temp] = -1;
      }
    }
  }

  // Phase 2: Prefix sum to compute row pointers. A row's count is at most C1_size, an int.
  int max_row_nnz = 0;
  for (int i = 0; i < A0_size; i++) {
    const int count = static_cast<int>(C1_pos_data[i + 1]);
    max_row_nnz = std::max(max_row_nnz, count);
    // Only a 32-bit result can overflow: an int64 one holds at most A0_size * C1_size
    // entries, below 2^62.
    if constexpr (sizeof(index_t) == sizeof(int32_t)) {
      if (count > std::numeric_limits<int>::max() - C1_pos_data[i]) {
        // Coded, and a c10::Error like the boundary's own refusals: a std::length_error
        // reached Python as a ValueError that no caller could tell from a bad argument.
        scorch_native::refuse_index_capacity(
            "spmspm_csr: the result's column coordinates",
            static_cast<int64_t>(C1_pos_data[i]) + count);
      }
    }
    C1_pos_data[i + 1] = C1_pos_data[i] + count;
  }
  const index_t total_nnz = C1_pos_data[A0_size];

  // Phase 3: Numeric multiply in parallel - each row writes to its own slice
  auto C1_crd_owner = scorch_make_unique_array_pool<index_t>(
      1, static_cast<size_t>(total_nnz));
  auto C_values_owner = scorch_make_unique_array_pool<scalar_t>(
      1, static_cast<size_t>(total_nnz));
  index_t* C1_crd_data = C1_crd_owner.get();
  scalar_t* C_values_data = C_values_owner.get();

  struct SortEntry {
    int coordinate;
    scalar_t value;
  };
  const size_t sums_stride = cache_line_stride(column_count, sizeof(scalar_t));
  const size_t entries_stride = max_row_nnz > 32
      ? cache_line_stride(static_cast<size_t>(max_row_nnz), sizeof(SortEntry))
      : 0;
  auto sums_by_worker = scorch_make_unique_array_pool<scalar_t>(
      static_cast<size_t>(nthreads), sums_stride);
  std::unique_ptr<SortEntry[]> entries_by_worker;
  if (entries_stride != 0) {
    entries_by_worker = scorch_make_unique_array_pool<SortEntry>(
        static_cast<size_t>(nthreads), entries_stride);
  }
  std::fill_n(sums_by_worker.get(),
              scorch_checked_size_product(static_cast<size_t>(nthreads),
                                          sums_stride),
              static_cast<scalar_t>(0));

  #pragma omp parallel num_threads(nthreads)
  {
    const size_t worker = static_cast<size_t>(omp_get_thread_num());
    int* SCORCH_RESTRICT next =
        next_by_worker.get() + worker * next_stride;
    scalar_t* SCORCH_RESTRICT sums =
        sums_by_worker.get() + worker * sums_stride;
    SortEntry* SCORCH_RESTRICT entries = entries_stride != 0
        ? entries_by_worker.get() + worker * entries_stride
        : nullptr;

    #pragma omp for schedule(dynamic, chunk)
    for (int i = 0; i < A0_size; i++) {
      int head = -2;
      int length = 0;

      for (int pA1 = A1_pos[i]; pA1 < A1_pos[i + 1]; pA1++) {
        int j = A1_crd[pA1];
        scalar_t v = A_val[pA1];
        for (int pB1 = B1_pos[j]; pB1 < B1_pos[j + 1]; pB1++) {
          int k = B1_crd[pB1];
          sums[k] += v * B_val[pB1];
          if (next[k] == -1) {
            next[k] = head;
            head = k;
            length++;
          }
        }
      }

      // Collect and sort the row's entries directly into output
      const index_t base = C1_pos_data[i];
      int pos = 0;
      while (head >= 0) {
        C1_crd_data[base + pos] = head;
        C_values_data[base + pos] = sums[head];
        sums[head] = 0;
        int temp = head;
        head = next[head];
        next[temp] = -1;
        pos++;
      }

      // Sort columns within this row
      // Use simple insertion sort for short rows, std::sort for longer ones
      if (length <= 32) {
        for (int a = 1; a < length; a++) {
          const index_t key_c = C1_crd_data[base + a];
          scalar_t key_v = C_values_data[base + a];
          int b = a - 1;
          while (b >= 0 && C1_crd_data[base + b] > key_c) {
            C1_crd_data[base + b + 1] = C1_crd_data[base + b];
            C_values_data[base + b + 1] = C_values_data[base + b];
            b--;
          }
          C1_crd_data[base + b + 1] = key_c;
          C_values_data[base + b + 1] = key_v;
        }
      } else {
        // Sort a worker-local coordinate/value copy so the parallel region never
        // allocates, then copy the ordered row back to its output slice.
        for (int jj = 0; jj < length; jj++) {
          entries[jj] = SortEntry{static_cast<int>(C1_crd_data[base + jj]),
                                  C_values_data[base + jj]};
        }
        std::sort(entries, entries + length, [](const SortEntry& left,
                                                const SortEntry& right) {
          return left.coordinate < right.coordinate;
        });
        for (int jj = 0; jj < length; jj++) {
          C1_crd_data[base + jj] = entries[jj].coordinate;
          C_values_data[base + jj] = entries[jj].value;
        }
      }
    }
  }

  // Assemble final result
  SpgemmCsrArrays<scalar_t, index_t> result;
  result.positions = scorch_kernels::array<index_t>::adopt(
      std::move(C1_pos_owner), static_cast<int64_t>(A0_size) + 1);
  result.coordinates = scorch_kernels::array<index_t>::adopt(
      std::move(C1_crd_owner), static_cast<int64_t>(total_nnz));
  result.values = scorch_kernels::array<scalar_t>::adopt(
      std::move(C_values_owner), static_cast<int64_t>(total_nnz));
  return result;
}

// C = A x B split into its two phases, for a caller that computes the same pair of structures
// more than once with changing values -- the split MKL's mkl_sparse_sp2m stages and cuSPARSE's
// SpGEMMreuse make. spmspm_csr_symbolic computes C's structure once (row pointers and each row's
// sorted, distinct column coordinates); spmspm_csr_numeric then computes C's values for that
// structure on every call, with no count, no linked list and no sort. Both read A and B as
// spmspm_csr_core does, in any order within a row and with repeated coordinates, and thread as it
// does (scorch_nthreads over the same work estimate), so the numeric phase is measured against
// the two-phase kernel on equal terms (design note, section 2 item 4: the two-phase kernel stays
// a candidate, and this pair is added beside it).
template <typename index_t>
struct SpgemmCsrStructure {
  scorch_kernels::array<index_t> positions;
  scorch_kernels::array<index_t> coordinates;
};

// The work estimate and thread decision spmspm_csr_core makes, shared by the two phases.
struct SpgemmThreads {
  int nthreads;
  int chunk;
};

inline SpgemmThreads spgemm_threads(const int A0_size, const int* A1_pos, const int B0_size,
                                    const int* B1_pos) {
  const long A_nnz = A1_pos[A0_size];
  const long B_nnz = B1_pos[B0_size];
  const long avg_B_row = B0_size > 0 ? (B_nnz / B0_size) + 1 : 1;
  const long flop_est = A_nnz * avg_B_row;
  return {scorch_nthreads(flop_est, A0_size, SCORCH_GRAIN_SPMSPM),
          scorch_chunk(A0_size, flop_est, SCORCH_GRAIN_SPMSPM)};
}

// A worker slice's length in elements: `count`, padded to whole cache lines plus one line of
// separation between workers when there is more than one (as spmspm_csr_core pads its slices).
inline size_t spgemm_worker_stride(int nthreads, size_t count, size_t element_size) {
  if (count == 0) return 0;
  if (nthreads == 1) return count;
  const size_t per_line = std::max<size_t>(1, 64 / element_size);
  return ((count + per_line - 1) / per_line) * per_line + per_line;
}

template <typename index_t>
SpgemmCsrStructure<index_t> spmspm_csr_symbolic(const int A0_size, const int* SCORCH_RESTRICT A1_pos,
                                       const int* SCORCH_RESTRICT A1_crd, const int B0_size,
                                       const int* SCORCH_RESTRICT B1_pos,
                                       const int* SCORCH_RESTRICT B1_crd, const int C1_size) {
  static_assert(std::is_same<index_t, int32_t>::value || std::is_same<index_t, int64_t>::value,
                "a CSR result's index type is int32 or int64");
  const SpgemmThreads threads = spgemm_threads(A0_size, A1_pos, B0_size, B1_pos);
  const int nthreads = threads.nthreads;
  const size_t next_stride =
      spgemm_worker_stride(nthreads, static_cast<size_t>(C1_size), sizeof(int));
  auto next_by_worker =
      scorch_make_unique_array_pool<int>(static_cast<size_t>(nthreads), next_stride);
  std::fill_n(next_by_worker.get(),
              scorch_checked_size_product(static_cast<size_t>(nthreads), next_stride), -1);
  auto C1_pos_owner =
      scorch_make_unique_array_pool<index_t>(1, static_cast<size_t>(A0_size) + 1);
  index_t* C1_pos_data = C1_pos_owner.get();
  C1_pos_data[0] = 0;

  // Count each row's distinct columns, as spmspm_csr_core's first phase does.
  #pragma omp parallel num_threads(nthreads)
  {
    int* SCORCH_RESTRICT next =
        next_by_worker.get() + static_cast<size_t>(omp_get_thread_num()) * next_stride;
    #pragma omp for schedule(dynamic, threads.chunk)
    for (int i = 0; i < A0_size; i++) {
      int head = -2;
      int length = 0;
      for (int pA1 = A1_pos[i]; pA1 < A1_pos[i + 1]; pA1++) {
        const int j = A1_crd[pA1];
        for (int pB1 = B1_pos[j]; pB1 < B1_pos[j + 1]; pB1++) {
          const int k = B1_crd[pB1];
          if (next[k] == -1) {
            next[k] = head;
            head = k;
            length++;
          }
        }
      }
      C1_pos_data[i + 1] = length;
      while (head >= 0) {
        const int temp = head;
        head = next[head];
        next[temp] = -1;
      }
    }
  }
  for (int i = 0; i < A0_size; i++) {
    const int count = static_cast<int>(C1_pos_data[i + 1]);
    if constexpr (sizeof(index_t) == sizeof(int32_t)) {
      if (count > std::numeric_limits<int>::max() - C1_pos_data[i]) {
        scorch_native::refuse_index_capacity("spmspm_csr: the result's column coordinates",
                                             static_cast<int64_t>(C1_pos_data[i]) + count);
      }
    }
    C1_pos_data[i + 1] = C1_pos_data[i] + count;
  }
  const index_t total_nnz = C1_pos_data[A0_size];
  auto C1_crd_owner = scorch_make_unique_array_pool<index_t>(1, static_cast<size_t>(total_nnz));
  index_t* C1_crd_data = C1_crd_owner.get();

  // Each row's columns again, written in place and sorted.
  #pragma omp parallel num_threads(nthreads)
  {
    int* SCORCH_RESTRICT next =
        next_by_worker.get() + static_cast<size_t>(omp_get_thread_num()) * next_stride;
    #pragma omp for schedule(dynamic, threads.chunk)
    for (int i = 0; i < A0_size; i++) {
      int head = -2;
      for (int pA1 = A1_pos[i]; pA1 < A1_pos[i + 1]; pA1++) {
        const int j = A1_crd[pA1];
        for (int pB1 = B1_pos[j]; pB1 < B1_pos[j + 1]; pB1++) {
          const int k = B1_crd[pB1];
          if (next[k] == -1) {
            next[k] = head;
            head = k;
          }
        }
      }
      index_t* row = C1_crd_data + C1_pos_data[i];
      int length = 0;
      while (head >= 0) {
        row[length++] = head;
        const int temp = head;
        head = next[head];
        next[temp] = -1;
      }
      std::sort(row, row + length);
    }
  }
  SpgemmCsrStructure<index_t> result;
  result.positions = scorch_kernels::array<index_t>::adopt(
      std::move(C1_pos_owner), static_cast<int64_t>(A0_size) + 1);
  result.coordinates = scorch_kernels::array<index_t>::adopt(
      std::move(C1_crd_owner), static_cast<int64_t>(total_nnz));
  return result;
}

// C's values for a structure spmspm_csr_symbolic computed from these same A and B index arrays,
// written to C_val: each row of A x B scattered into a dense accumulator in exactly the order
// spmspm_csr_core visits it -- so every value is bit-identical to that kernel's -- then gathered
// in C's sorted order, which also clears the accumulator for the row after. Correct only for that
// structure: the caller checks that A's and B's index arrays are the ones it was computed from
// (a plan's write witnesses). Every coordinate the row touches is then one of C's, so gathering
// through C's coordinates clears every entry the row set.
template <typename scalar_t, typename index_t>
void spmspm_csr_numeric(const int A0_size, const int* SCORCH_RESTRICT A1_pos,
                        const int* SCORCH_RESTRICT A1_crd, const scalar_t* SCORCH_RESTRICT A_val,
                        const int B0_size, const int* SCORCH_RESTRICT B1_pos,
                        const int* SCORCH_RESTRICT B1_crd, const scalar_t* SCORCH_RESTRICT B_val,
                        const int C1_size, const index_t* SCORCH_RESTRICT C1_pos,
                        const index_t* SCORCH_RESTRICT C1_crd, scalar_t* SCORCH_RESTRICT C_val) {
  const SpgemmThreads threads = spgemm_threads(A0_size, A1_pos, B0_size, B1_pos);
  const int nthreads = threads.nthreads;
  const size_t sums_stride =
      spgemm_worker_stride(nthreads, static_cast<size_t>(C1_size), sizeof(scalar_t));
  auto sums_by_worker =
      scorch_make_unique_array_pool<scalar_t>(static_cast<size_t>(nthreads), sums_stride);
  std::fill_n(sums_by_worker.get(),
              scorch_checked_size_product(static_cast<size_t>(nthreads), sums_stride),
              static_cast<scalar_t>(0));

  #pragma omp parallel num_threads(nthreads)
  {
    scalar_t* SCORCH_RESTRICT sums =
        sums_by_worker.get() + static_cast<size_t>(omp_get_thread_num()) * sums_stride;
    #pragma omp for schedule(dynamic, threads.chunk)
    for (int i = 0; i < A0_size; i++) {
      for (int pA1 = A1_pos[i]; pA1 < A1_pos[i + 1]; pA1++) {
        const int j = A1_crd[pA1];
        const scalar_t v = A_val[pA1];
        for (int pB1 = B1_pos[j]; pB1 < B1_pos[j + 1]; pB1++) {
          sums[B1_crd[pB1]] += v * B_val[pB1];
        }
      }
      for (index_t p = C1_pos[i]; p < C1_pos[i + 1]; p++) {
        const index_t k = C1_crd[p];
        C_val[p] = sums[k];
        sums[k] = 0;
      }
    }
  }
}

// The three arrays of a COO x COO product: its row and column coordinates and its values.
struct SpgemmCooArrays {
  scorch_kernels::array<int> rows;
  scorch_kernels::array<int> columns;
  scorch_kernels::array<float> values;
};

// C = A x B for COO A (A_nnz entries, rows in order) and COO B (B_nnz entries, B1_size
// columns), float32.
SpgemmCooArrays spmspm_coo_float_opt_core(int64_t A_nnz, const int* A0_crd, const int* A1_crd,
                                          const float* A_val, int64_t B_nnz, const int* B0_crd,
                                          const int* B1_crd, const float* B_val, int B1_size) {

  // Init result level indices
  std::vector<int> C0_crd;
  std::vector<int> C1_crd;
  std::vector<float> C_values;

  // Initialize iterators
  int pA0_end = A_nnz;
  int pA1_end = 0;

  std::vector<int> next(B1_size, -1);
  std::vector<float> sums(B1_size, 0);

  for (int pA0 = 0; pA0 < pA0_end; pA0 = pA1_end) {
    // Resolve coordinates
    int i = A0_crd[pA0];

    // Find iterator end for coordinate level
    pA1_end = pA0 + 1;
    while (pA1_end < pA0_end && A0_crd[pA1_end] == i) {
      pA1_end++;
    }

    int head = -2;
    int length = 0;

    for (int pA1 = pA0; pA1 < pA1_end; pA1++) {
      int j = A1_crd[pA1];
      float v = A_val[pA1];

      for (int pB1 = 0; pB1 < B_nnz; pB1++) {
        if (B0_crd[pB1] == j) {
          int k = B1_crd[pB1];

          sums[k] += v * B_val[pB1];

          if (next[k] == -1) {
            next[k] = head;
            head = k;
            length++;
          }
        }
      }
    }

    for (int jj = 0; jj < length; jj++) {
      C0_crd.push_back(i);
      C1_crd.push_back(head);
      C_values.push_back(sums[head]);

      int temp = head;
      head = next[head];

      next[temp] = -1;
      sums[temp] = 0;
    }

    std::vector<std::pair<int, float>> col_val_pairs;
    col_val_pairs.reserve(length);
    for (int jj = 0; jj < length; jj++) {
      const size_t idx = C_values.size() - length + jj;
      col_val_pairs.emplace_back(C1_crd.at(idx), C_values.at(idx));
    }
    std::sort(col_val_pairs.begin(), col_val_pairs.end(), [](const auto& a, const auto& b) {
      return a.first < b.first;
    });
    for (int jj = 0; jj < length; jj++) {
      const size_t idx = C_values.size() - length + jj;
      C1_crd.at(idx) = col_val_pairs[jj].first;
      C_values.at(idx) = col_val_pairs[jj].second;
    }
  }

  // Assemble final result
  SpgemmCooArrays C;
  C.rows = scorch_kernels::array<int>::adopt(std::move(C0_crd));
  C.columns = scorch_kernels::array<int>::adopt(std::move(C1_crd));
  C.values = scorch_kernels::array<float>::adopt(std::move(C_values));
  return C;
}

// ---------------------------------------------------------------------------
// SDDMM: D[i,j] = S[i,j] * dot(A[i,:], B[j,:])
// S is COO (o,o), A and B are dense (d,d) row-major.
// ---------------------------------------------------------------------------

// D's nnz values, into the caller's D_val; A is [*, K] and B is [*, K], row-major.
void sddmm_coo_float_core(const int nnz, const int K, const int* SCORCH_RESTRICT S_row,
                          const int* SCORCH_RESTRICT S_col, const float* SCORCH_RESTRICT S_val,
                          const float* SCORCH_RESTRICT A_val, const float* SCORCH_RESTRICT B_val,
                          float* SCORCH_RESTRICT D_val) {

  const int nthreads = omp_get_max_threads();
  const int chunk = std::max(16, std::min(256, nnz / (nthreads * 128)));
  // 64-bit: every worker adds `chunk` once more after the last entry is taken, so the
  // cursor ends past nnz by up to nthreads * chunk. With nnz within that distance of
  // INT32_MAX an int cursor wraps, and the next worker starts at a negative position.
  std::atomic<int64_t> next_p{0};

  #pragma omp parallel
  {
    while (true) {
      const int64_t claimed = next_p.fetch_add(chunk, std::memory_order_relaxed);
      if (claimed >= nnz) break;
      const int start = static_cast<int>(claimed);
      const int end = static_cast<int>(std::min<int64_t>(claimed + chunk, nnz));

      for (int p = start; p < end; p++) {
        const int i = S_row[p];
        const int j = S_col[p];
        const float s = S_val[p];
        const float* SCORCH_RESTRICT A_row = A_val + (size_t)i * K;
        const float* SCORCH_RESTRICT B_row = B_val + (size_t)j * K;

        if (p + 1 < end) {
          __builtin_prefetch(A_val + (size_t)S_row[p + 1] * K, 0, 1);
          __builtin_prefetch(B_val + (size_t)S_col[p + 1] * K, 0, 1);
        }

        float dot = 0;
        for (int k = 0; k < K; k++) {
          dot += A_row[k] * B_row[k];
        }
        D_val[p] = s * dot;
      }
    }
  }
}
