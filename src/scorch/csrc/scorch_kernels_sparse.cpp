// scorch_kernels' entry points for the sparse products of kernels.h (kernel_library_abi.h).
//
// A translation unit of its own, so it compiles in parallel with scorch_kernels.cpp; that file's
// make_table() calls scorch_kernels_sparse_entries below to fill these entries in. Each entry
// point runs one kernel under scorch_kernels::run, as scorch_kernels.cpp's do.
#include "kernels.h"

#include <type_traits>

#ifndef SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST
#error "scorch_kernels is compiled with SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST (scorch/_core/_native.py)"
#endif

namespace {

using scorch_kernels::run;

template <typename T>
int32_t spmv_csr(int C0_size, const int* A1_pos, const int* A1_crd, const T* A_val,
                 const T* B_val, T* C_values) {
  return run([&] { spmv_csr_core<T>(C0_size, A1_pos, A1_crd, A_val, B_val, C_values); });
}

template <typename T, typename I>
int32_t spmspm_csr(int A0_size, const int* A1_pos, const int* A1_crd, const T* A_val,
                   int B0_size, const int* B1_pos, const int* B1_crd, const T* B_val,
                   int C1_size, ScorchKernelLibraryArray* positions,
                   ScorchKernelLibraryArray* coordinates, ScorchKernelLibraryArray* values) {
  return run([&] {
    SpgemmCsrArrays<T, I> product = spmspm_csr_core<T, I>(
        A0_size, A1_pos, A1_crd, A_val, B0_size, B1_pos, B1_crd, B_val, C1_size);
    *positions = product.positions.release();
    *coordinates = product.coordinates.release();
    *values = product.values.release();
  });
}

template <typename I>
int32_t spmspm_csr_symbolic_entry(int A0_size, const int* A1_pos, const int* A1_crd,
                                  int B0_size, const int* B1_pos, const int* B1_crd,
                                  int C1_size, ScorchKernelLibraryArray* positions,
                                  ScorchKernelLibraryArray* coordinates) {
  return run([&] {
    SpgemmCsrStructure<I> structure =
        spmspm_csr_symbolic<I>(A0_size, A1_pos, A1_crd, B0_size, B1_pos, B1_crd, C1_size);
    *positions = structure.positions.release();
    *coordinates = structure.coordinates.release();
  });
}

template <typename T, typename I>
int32_t spmspm_csr_numeric_entry(int A0_size, const int* A1_pos, const int* A1_crd,
                                 const T* A_val, int B0_size, const int* B1_pos,
                                 const int* B1_crd, const T* B_val, int C1_size,
                                 const I* C1_pos, const I* C1_crd, T* C_val) {
  return run([&] {
    spmspm_csr_numeric<T, I>(A0_size, A1_pos, A1_crd, A_val, B0_size, B1_pos, B1_crd, B_val,
                             C1_size, C1_pos, C1_crd, C_val);
  });
}

int32_t spmspm_coo_float(int64_t A_nnz, const int* A0_crd, const int* A1_crd,
                         const float* A_val, int64_t B_nnz, const int* B0_crd,
                         const int* B1_crd, const float* B_val, int B1_size,
                         ScorchKernelLibraryArray* rows, ScorchKernelLibraryArray* columns,
                         ScorchKernelLibraryArray* values) {
  return run([&] {
    SpgemmCooArrays product = spmspm_coo_float_opt_core(A_nnz, A0_crd, A1_crd, A_val, B_nnz,
                                                        B0_crd, B1_crd, B_val, B1_size);
    *rows = product.rows.release();
    *columns = product.columns.release();
    *values = product.values.release();
  });
}

int32_t sddmm_coo_float(int nnz, int K, const int* S_row, const int* S_col, const float* S_val,
                        const float* A_val, const float* B_val, float* D_val) {
  return run([&] { sddmm_coo_float_core(nnz, K, S_row, S_col, S_val, A_val, B_val, D_val); });
}

}  // namespace

// Declared in scorch_kernels.cpp; hidden, as every symbol of the library but its entry symbol.
void scorch_kernels_sparse_entries(ScorchKernelLibrary& t) {
  t.spmv_csr_float = spmv_csr<float>;
  t.spmv_csr_double = spmv_csr<double>;
  t.spmv_csr_int32 = spmv_csr<int32_t>;
  t.spmv_csr_int64 = spmv_csr<int64_t>;
  t.spmspm_csr_float_i32 = spmspm_csr<float, int32_t>;
  t.spmspm_csr_float_i64 = spmspm_csr<float, int64_t>;
  t.spmspm_csr_double_i32 = spmspm_csr<double, int32_t>;
  t.spmspm_csr_double_i64 = spmspm_csr<double, int64_t>;
  t.spmspm_csr_int32_i32 = spmspm_csr<int32_t, int32_t>;
  t.spmspm_csr_int32_i64 = spmspm_csr<int32_t, int64_t>;
  t.spmspm_csr_int64_i32 = spmspm_csr<int64_t, int32_t>;
  t.spmspm_csr_int64_i64 = spmspm_csr<int64_t, int64_t>;
  t.spmspm_csr_symbolic_i32 = spmspm_csr_symbolic_entry<int32_t>;
  t.spmspm_csr_symbolic_i64 = spmspm_csr_symbolic_entry<int64_t>;
  t.spmspm_csr_numeric_float_i32 = spmspm_csr_numeric_entry<float, int32_t>;
  t.spmspm_csr_numeric_float_i64 = spmspm_csr_numeric_entry<float, int64_t>;
  t.spmspm_csr_numeric_double_i32 = spmspm_csr_numeric_entry<double, int32_t>;
  t.spmspm_csr_numeric_double_i64 = spmspm_csr_numeric_entry<double, int64_t>;
  t.spmspm_csr_numeric_int32_i32 = spmspm_csr_numeric_entry<int32_t, int32_t>;
  t.spmspm_csr_numeric_int32_i64 = spmspm_csr_numeric_entry<int32_t, int64_t>;
  t.spmspm_csr_numeric_int64_i32 = spmspm_csr_numeric_entry<int64_t, int32_t>;
  t.spmspm_csr_numeric_int64_i64 = spmspm_csr_numeric_entry<int64_t, int64_t>;
  t.spmspm_coo_float = spmspm_coo_float;
  t.sddmm_coo_float = sddmm_coo_float;
}
