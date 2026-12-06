// scorch_kernels' entry points for the gradient kernels of sparse_grad.h (kernel_library_abi.h).
//
// A translation unit of its own, so it compiles in parallel with the library's others;
// scorch_kernels.cpp's make_table() calls scorch_kernels_grad_entries below to fill these
// entries in. Each entry point runs one kernel under scorch_kernels::run, as scorch_kernels.cpp's
// do.
#include "sparse_grad.h"

#ifndef SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST
#error "scorch_kernels is compiled with SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST (scorch/_core/_native.py)"
#endif

namespace {

using scorch_kernels::run;

template <typename I, typename O>
int32_t csr_transpose(const I* positions, const I* coordinates, int64_t rows, int64_t cols,
                      O* t_positions, O* t_coordinates, int64_t* perm) {
  return run([&] {
    scorch_native::csr_transpose_typed<I, O>(positions, coordinates, rows, cols, t_positions,
                                             t_coordinates, perm);
  });
}

template <typename T>
int32_t gather_values(const T* values, const int64_t* perm, T* out, int64_t n,
                      int64_t nthreads_override) {
  return run([&] { scorch_native::gather_values_core<T>(values, perm, out, n, nthreads_override); });
}

template <typename I, typename T>
int32_t sddmm_csr(const I* positions, const I* coordinates, const T* x, const T* y, T* out,
                  int64_t rows, int64_t k, int64_t nnz, int64_t nthreads_override,
                  bool atparallel) {
  return run([&] {
    scorch_native::sddmm_csr_core<I, T>(positions, coordinates, x, y, out, rows, k, nnz,
                                        nthreads_override, atparallel);
  });
}

}  // namespace

// Declared in scorch_kernels.cpp; hidden, as every symbol of the library but its entry symbol.
void scorch_kernels_grad_entries(ScorchKernelLibrary& t) {
  t.csr_transpose_i32_i32 = csr_transpose<int32_t, int32_t>;
  t.csr_transpose_i32_i64 = csr_transpose<int32_t, int64_t>;
  t.csr_transpose_i64_i32 = csr_transpose<int64_t, int32_t>;
  t.csr_transpose_i64_i64 = csr_transpose<int64_t, int64_t>;
  t.gather_values_float = gather_values<float>;
  t.gather_values_double = gather_values<double>;
  t.gather_values_bits16 = gather_values<uint16_t>;
  t.gather_values_bits64 = gather_values<uint64_t>;
  t.gather_values_bits128 = gather_values<ScorchBits128>;
  t.sddmm_csr_float_i32 = sddmm_csr<int32_t, float>;
  t.sddmm_csr_float_i64 = sddmm_csr<int64_t, float>;
  t.sddmm_csr_double_i32 = sddmm_csr<int32_t, double>;
  t.sddmm_csr_double_i64 = sddmm_csr<int64_t, double>;
}
