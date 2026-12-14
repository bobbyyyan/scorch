// The sparse products scorch_ops binds, whose kernels are kernels.h's, compiled into
// scorch_kernels (kernel_library_abi.h).
//
// The functions below have the names and signatures they had when kernels.h was compiled into
// scorch_ops, so ops.cpp calls them as it called the kernels. Each unpacks its operands as the
// kernel did, passes pointers and extents to the entry point of the matching kernel and element
// type in the library's table, and turns the arrays the kernel returns into tensors.
#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>

#include "header.h"
#include "kernel_library.h"
#include "prebuilt_types.h"

namespace scorch_kernel_library {

// The table's entry of each typed family of kernels.h, for element type T and index type I.
template <typename T>
inline ScorchSpmvCsrEntry<T> spmv_csr_entry(const ScorchKernelLibrary& t) {
  if constexpr (std::is_same_v<T, float>) {
    return t.spmv_csr_float;
  } else if constexpr (std::is_same_v<T, double>) {
    return t.spmv_csr_double;
  } else if constexpr (std::is_same_v<T, int32_t>) {
    return t.spmv_csr_int32;
  } else {
    static_assert(std::is_same_v<T, int64_t>, "spmv_csr is built for float, double, int32, int64");
    return t.spmv_csr_int64;
  }
}

template <typename T, typename I>
inline ScorchSpgemmCsrEntry<T, I> spgemm_csr_entry(const ScorchKernelLibrary& t) {
  constexpr bool wide = std::is_same_v<I, int64_t>;
  static_assert(wide || std::is_same_v<I, int32_t>, "a CSR result's index type is int32 or int64");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (wide) return t.spmspm_csr_float_i64; else return t.spmspm_csr_float_i32;
  } else if constexpr (std::is_same_v<T, double>) {
    if constexpr (wide) return t.spmspm_csr_double_i64; else return t.spmspm_csr_double_i32;
  } else if constexpr (std::is_same_v<T, int32_t>) {
    if constexpr (wide) return t.spmspm_csr_int32_i64; else return t.spmspm_csr_int32_i32;
  } else {
    static_assert(std::is_same_v<T, int64_t>,
                  "spmspm_csr_core is built for float, double, int32, int64");
    if constexpr (wide) return t.spmspm_csr_int64_i64; else return t.spmspm_csr_int64_i32;
  }
}

template <typename I>
inline ScorchSpgemmCsrSymbolicEntry<I> spgemm_csr_symbolic_entry(const ScorchKernelLibrary& t) {
  if constexpr (std::is_same_v<I, int64_t>) {
    return t.spmspm_csr_symbolic_i64;
  } else {
    static_assert(std::is_same_v<I, int32_t>, "a CSR result's index type is int32 or int64");
    return t.spmspm_csr_symbolic_i32;
  }
}

template <typename T, typename I>
inline ScorchSpgemmCsrNumericEntry<T, I> spgemm_csr_numeric_entry(const ScorchKernelLibrary& t) {
  constexpr bool wide = std::is_same_v<I, int64_t>;
  static_assert(wide || std::is_same_v<I, int32_t>, "a CSR structure's index type is int32 or int64");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (wide) return t.spmspm_csr_numeric_float_i64;
    else return t.spmspm_csr_numeric_float_i32;
  } else if constexpr (std::is_same_v<T, double>) {
    if constexpr (wide) return t.spmspm_csr_numeric_double_i64;
    else return t.spmspm_csr_numeric_double_i32;
  } else if constexpr (std::is_same_v<T, int32_t>) {
    if constexpr (wide) return t.spmspm_csr_numeric_int32_i64;
    else return t.spmspm_csr_numeric_int32_i32;
  } else {
    static_assert(std::is_same_v<T, int64_t>,
                  "spmspm_csr_numeric is built for float, double, int32, int64");
    if constexpr (wide) return t.spmspm_csr_numeric_int64_i64;
    else return t.spmspm_csr_numeric_int64_i32;
  }
}

// An entry point's arrays, unset until it succeeds.
inline ScorchKernelLibraryArray unset_array() { return ScorchKernelLibraryArray{nullptr, -1}; }

}  // namespace scorch_kernel_library

// --- CSR SpMV ---------------------------------------------------------------------------------

// The binding and a resolved plan both return the kernel's own dense vector.
template <typename T>
torch::Tensor spmv_csr_values(int rows, const int* pos, const int* crd,
                              const T* values, const T* x) {
  torch::Tensor y = torch::empty({rows}, scorch_torch_dtype<T>());
  scorch_kernel_library::call(
      scorch_kernel_library::spmv_csr_entry<T>(scorch_kernel_library::table()),
      rows, pos, crd, values, x, y.data_ptr<T>());
  return y;
}

template <typename scalar_t>
Tensor spmv_csr(
  std::vector<int> result_shape,
  std::vector<int> A_shape,
  std::vector<std::vector<torch::Tensor>> A_mode_indices,
  torch::Tensor A_values,
  std::vector<int> B_shape,
  std::vector<std::vector<torch::Tensor>> B_mode_indices,
  torch::Tensor B_values) {
  (void)A_shape;
  (void)B_shape;
  (void)B_mode_indices;

  const int* A1_pos = A_mode_indices[1][0].data_ptr<int>();
  const int* A1_crd = A_mode_indices[1][1].data_ptr<int>();
  const scalar_t* A_val = A_values.data_ptr<scalar_t>();
  const scalar_t* B_val = B_values.data_ptr<scalar_t>();

  Tensor C;
  C.storage.index.mode_indices = {{}};
  C.storage.value = spmv_csr_values(result_shape[0], A1_pos, A1_crd, A_val, B_val);
  return C;
}

// --- CSR x CSR SpGEMM -------------------------------------------------------------------------

// The three arrays of a CSR x CSR product (spmspm_csr_core, kernels.h): what the legacy binding
// packs into a Tensor and the C entry hands to csr_result_as_torch (result_builders.h).
struct SpgemmCsrArrays {
  torch::Tensor positions;
  torch::Tensor coordinates;
  torch::Tensor values;
};

template <typename scalar_t, typename index_t>
SpgemmCsrArrays spmspm_csr_core(const int A0_size, const int* A1_pos, const int* A1_crd,
                                const scalar_t* A_val, const int B0_size, const int* B1_pos,
                                const int* B1_crd, const scalar_t* B_val, const int C1_size) {
  using scorch_kernel_library::take;
  ScorchKernelLibraryArray positions = scorch_kernel_library::unset_array();
  ScorchKernelLibraryArray coordinates = scorch_kernel_library::unset_array();
  ScorchKernelLibraryArray values = scorch_kernel_library::unset_array();
  if (scorch_kernel_library::spgemm_csr_entry<scalar_t, index_t>(scorch_kernel_library::table())(
          A0_size, A1_pos, A1_crd, A_val, B0_size, B1_pos, B1_crd, B_val, C1_size, &positions,
          &coordinates, &values) != 0)
    scorch_kernel_library::raise_failure();
  SpgemmCsrArrays result;
  result.positions = take(positions);
  result.coordinates = take(coordinates);
  result.values = take(values);
  return result;
}

// The structure of a CSR x CSR product (spmspm_csr_symbolic, kernels.h).
struct SpgemmCsrStructure {
  torch::Tensor positions;
  torch::Tensor coordinates;
};

template <typename index_t>
SpgemmCsrStructure spmspm_csr_symbolic(const int A0_size, const int* A1_pos, const int* A1_crd,
                                       const int B0_size, const int* B1_pos, const int* B1_crd,
                                       const int C1_size) {
  using scorch_kernel_library::take;
  ScorchKernelLibraryArray positions = scorch_kernel_library::unset_array();
  ScorchKernelLibraryArray coordinates = scorch_kernel_library::unset_array();
  if (scorch_kernel_library::spgemm_csr_symbolic_entry<index_t>(scorch_kernel_library::table())(
          A0_size, A1_pos, A1_crd, B0_size, B1_pos, B1_crd, C1_size, &positions,
          &coordinates) != 0)
    scorch_kernel_library::raise_failure();
  SpgemmCsrStructure result;
  result.positions = take(positions);
  result.coordinates = take(coordinates);
  return result;
}

// C's values for the structure C1_pos, C1_crd (spmspm_csr_numeric, kernels.h), into C_val.
template <typename scalar_t, typename index_t>
void spmspm_csr_numeric(const int A0_size, const int* A1_pos, const int* A1_crd,
                        const scalar_t* A_val, const int B0_size, const int* B1_pos,
                        const int* B1_crd, const scalar_t* B_val, const int C1_size,
                        const index_t* C1_pos, const index_t* C1_crd, scalar_t* C_val) {
  scorch_kernel_library::call(
      scorch_kernel_library::spgemm_csr_numeric_entry<scalar_t, index_t>(
          scorch_kernel_library::table()),
      A0_size, A1_pos, A1_crd, A_val, B0_size, B1_pos, B1_crd, B_val, C1_size, C1_pos, C1_crd,
      C_val);
}

// The legacy binding's form: the product over a Tensor's level vectors, with an int32 result.
template <typename scalar_t>
Tensor spmspm_csr(
  std::vector<int> result_shape, std::vector<int> A_shape, std::vector<std::vector<torch::Tensor>> A_mode_indices, torch::Tensor A_values, std::vector<int> B_shape, std::vector<std::vector<torch::Tensor>> B_mode_indices, torch::Tensor B_values) {
  const int B0_size = B_shape[0];
  SpgemmCsrArrays product = spmspm_csr_core<scalar_t, int32_t>(
      A_shape[0], A_mode_indices[1][0].data_ptr<int>(), A_mode_indices[1][1].data_ptr<int>(),
      A_values.data_ptr<scalar_t>(), B0_size, B_mode_indices[1][0].data_ptr<int>(),
      B_mode_indices[1][1].data_ptr<int>(), B_values.data_ptr<scalar_t>(),
      result_shape.size() > 1 ? result_shape[1] : B0_size);
  Tensor C;
  C.storage.index.mode_indices = {{}, {product.positions, product.coordinates}};
  C.storage.value = product.values;
  return C;
}

// --- COO x COO SpGEMM -------------------------------------------------------------------------

inline Tensor spmspm_coo_float_opt(
  std::vector<int> result_shape,
  std::vector<int> A_shape,
  std::vector<std::vector<torch::Tensor>> A_mode_indices,
  torch::Tensor A_values,
  std::vector<int> B_shape,
  std::vector<std::vector<torch::Tensor>> B_mode_indices,
  torch::Tensor B_values) {
  (void)result_shape;
  (void)A_shape;
  using scorch_kernel_library::take;

  // A's and B's entries: their coordinate arrays' lengths, as the kernel read them.
  const int64_t A_nnz = A_mode_indices[0][0].size(0);
  const int* A0_crd = A_mode_indices[0][0].data_ptr<int>();
  const int* A1_crd = A_mode_indices[1][0].data_ptr<int>();
  const float* A_val = A_values.data_ptr<float>();
  const int64_t B_nnz = B_mode_indices[1][0].size(0);
  const int* B0_crd = B_mode_indices[0][0].data_ptr<int>();
  const int* B1_crd = B_mode_indices[1][0].data_ptr<int>();
  const float* B_val = B_values.data_ptr<float>();

  ScorchKernelLibraryArray rows = scorch_kernel_library::unset_array();
  ScorchKernelLibraryArray columns = scorch_kernel_library::unset_array();
  ScorchKernelLibraryArray values = scorch_kernel_library::unset_array();
  if (scorch_kernel_library::table().spmspm_coo_float(A_nnz, A0_crd, A1_crd, A_val, B_nnz,
                                                      B0_crd, B1_crd, B_val, B_shape[1], &rows,
                                                      &columns, &values) != 0)
    scorch_kernel_library::raise_failure();
  torch::Tensor C0_crd_torch = take(rows);
  torch::Tensor C1_crd_torch = take(columns);
  torch::Tensor C_values_torch = take(values);

  Tensor C;
  C.storage.index.mode_indices = {{C0_crd_torch}, {C1_crd_torch}};
  C.storage.value = C_values_torch;
  return C;
}

// --- COO SDDMM --------------------------------------------------------------------------------
// D[i,j] = S[i,j] * dot(A[i,:], B[j,:]); S is COO (o,o), A and B are dense (d,d) row-major.

inline Tensor sddmm_coo_float_prebuilt(
    std::vector<int> result_shape,
    std::vector<int> S_shape,
    std::vector<std::vector<torch::Tensor>> S_mode_indices,
    torch::Tensor S_values,
    std::vector<int> A_shape,
    std::vector<std::vector<torch::Tensor>> A_mode_indices,
    torch::Tensor A_values,
    std::vector<int> B_shape,
    std::vector<std::vector<torch::Tensor>> B_mode_indices,
    torch::Tensor B_values) {
  (void)result_shape;
  (void)S_shape;
  (void)A_mode_indices;
  (void)B_shape;
  (void)B_mode_indices;

  const int nnz = S_values.numel();
  const int K = A_shape[1];

  const int* S_row = S_mode_indices[0][0].data_ptr<int>();
  const int* S_col = S_mode_indices[1][0].data_ptr<int>();
  const float* S_val = S_values.data_ptr<float>();
  const float* A_val = A_values.data_ptr<float>();
  const float* B_val = B_values.data_ptr<float>();

  torch::Tensor D_values_torch =
      torch::empty({static_cast<long long>(nnz)}, torch::kFloat32);
  scorch_kernel_library::call(scorch_kernel_library::table().sddmm_coo_float, nnz, K, S_row,
                              S_col, S_val, A_val, B_val, D_values_torch.data_ptr<float>());

  Tensor D;
  D.storage.index.mode_indices = S_mode_indices;
  D.storage.value = D_values_torch;
  return D;
}
