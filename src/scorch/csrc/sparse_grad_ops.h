// The gradient kernels scorch_ops binds, whose kernels are sparse_grad.h's, compiled into
// scorch_kernels (kernel_library_abi.h).
//
// The functions below have the names and signatures they had when sparse_grad.h was compiled
// into scorch_ops, so ops.cpp and plan.h call them as they called the kernels. Each checks its
// operands and allocates its result as the kernel did, times the call (kernel_profiling.h), and
// passes pointers and extents to the entry point of the matching index and element type.
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>

#include "kernel_library.h"
#include "kernel_profiling.h"

namespace scorch_native {

// ---------------------------------------------------------------------------------------------
// CSR transpose (sparse_grad.h's csr_transpose_typed)

template <typename I, typename O>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> csr_transpose_typed(
    ScorchCsrTransposeEntry<I, O> entry, const torch::Tensor& positions,
    const torch::Tensor& coordinates, int64_t rows, int64_t cols, torch::ScalarType out_index) {
  const I* pos = positions.data_ptr<I>();
  const int64_t nnz = static_cast<int64_t>(pos[rows]);
  auto index_options = torch::TensorOptions().dtype(out_index);
  torch::Tensor t_positions = torch::zeros({cols + 1}, index_options);
  torch::Tensor t_coordinates = torch::empty({nnz}, index_options);
  torch::Tensor perm = torch::empty({nnz}, torch::TensorOptions().dtype(torch::kInt64));
  scorch_kernel_library::call(entry, pos, coordinates.data_ptr<I>(), rows, cols,
                              t_positions.data_ptr<O>(), t_coordinates.data_ptr<O>(),
                              perm.data_ptr<int64_t>());
  return {t_positions, t_coordinates, perm};
}

// The transpose's index arrays are int32 whenever its extents and nonzero count fit, which is
// the width every native kernel reads; int64 otherwise.
inline std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> csr_transpose(
    const torch::Tensor& positions, const torch::Tensor& coordinates, int64_t cols) {
  TORCH_CHECK(positions.dim() == 1 && coordinates.dim() == 1 && positions.numel() >= 1,
              "csr_transpose: positions and coordinates must be 1-D");
  TORCH_CHECK(positions.scalar_type() == coordinates.scalar_type() &&
                  (positions.scalar_type() == torch::kInt32 ||
                   positions.scalar_type() == torch::kInt64),
              "csr_transpose: index arrays must both be int32 or both int64");
  TORCH_CHECK(positions.is_contiguous() && coordinates.is_contiguous() &&
                  positions.device().is_cpu() && coordinates.device().is_cpu(),
              "csr_transpose: index arrays must be contiguous CPU tensors");
  TORCH_CHECK(cols >= 0, "csr_transpose: cols must be non-negative");
  const int64_t rows = positions.numel() - 1;
  const int64_t nnz = coordinates.numel();
  const bool narrow = nnz <= std::numeric_limits<int32_t>::max() &&
                      rows <= std::numeric_limits<int32_t>::max() &&
                      cols < std::numeric_limits<int32_t>::max();
  const torch::ScalarType out = narrow ? torch::kInt32 : torch::kInt64;
  scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, "csr_transpose");
  const ScorchKernelLibrary& t = scorch_kernel_library::table();
  if (positions.scalar_type() == torch::kInt32)
    return narrow ? csr_transpose_typed(t.csr_transpose_i32_i32, positions, coordinates, rows,
                                        cols, out)
                  : csr_transpose_typed(t.csr_transpose_i32_i64, positions, coordinates, rows,
                                        cols, out);
  return narrow ? csr_transpose_typed(t.csr_transpose_i64_i32, positions, coordinates, rows, cols,
                                      out)
                : csr_transpose_typed(t.csr_transpose_i64_i64, positions, coordinates, rows, cols,
                                      out);
}

// ---------------------------------------------------------------------------------------------
// The values of a transposed structure (sparse_grad.h's gather_values_core)

template <typename T>
inline void gather_values_as(ScorchGatherValuesEntry<T> entry, const torch::Tensor& values,
                             const int64_t* perm, torch::Tensor& out, int64_t n,
                             int64_t nthreads_override) {
  scorch_kernel_library::call(entry, static_cast<const T*>(values.data_ptr()), perm,
                              static_cast<T*>(out.data_ptr()), n, nthreads_override);
}

inline void gather_values(const torch::Tensor& values, const torch::Tensor& perm,
                          torch::Tensor& out, int64_t nthreads_override = -1) {
  TORCH_CHECK(values.dim() == 1 && perm.dim() == 1 && out.dim() == 1,
              "gather_values: values, perm and out must be 1-D");
  TORCH_CHECK(values.numel() == perm.numel() && out.numel() == perm.numel(),
              "gather_values: values, perm and out must have one length");
  TORCH_CHECK(perm.scalar_type() == torch::kInt64, "gather_values: perm must be int64");
  const auto dtype = values.scalar_type();
  TORCH_CHECK(dtype == out.scalar_type() &&
                  (dtype == torch::kFloat32 || dtype == torch::kFloat64 ||
                   dtype == torch::kFloat16 || dtype == torch::kBFloat16 ||
                   dtype == torch::kComplexFloat || dtype == torch::kComplexDouble),
              "gather_values: values and out must have one floating or complex dtype");
  TORCH_CHECK(values.is_contiguous() && perm.is_contiguous() && out.is_contiguous() &&
                  values.device().is_cpu() && perm.device().is_cpu() && out.device().is_cpu(),
              "gather_values: values, perm and out must be contiguous CPU tensors");
  scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, "gather_values");
  const int64_t n = perm.numel();
  const int64_t* p = perm.data_ptr<int64_t>();
  const ScorchKernelLibrary& t = scorch_kernel_library::table();
  if (dtype == torch::kFloat32) {
    gather_values_as(t.gather_values_float, values, p, out, n, nthreads_override);
  } else if (dtype == torch::kFloat64) {
    gather_values_as(t.gather_values_double, values, p, out, n, nthreads_override);
  } else {
    // float16, bfloat16, complex64 and complex128: a gather computes nothing, so each value
    // moves as an integer (or two) of its width, exactly, NaN payloads included.
    switch (values.element_size()) {
      case 2:  // float16, bfloat16
        gather_values_as(t.gather_values_bits16, values, p, out, n, nthreads_override);
        break;
      case 8:  // complex64
        gather_values_as(t.gather_values_bits64, values, p, out, n, nthreads_override);
        break;
      default:  // 16: complex128
        gather_values_as(t.gather_values_bits128, values, p, out, n, nthreads_override);
        break;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// SDDMM on a CSR structure (sparse_grad.h's sddmm_csr_core)

template <typename I, typename T>
inline ScorchSddmmCsrEntry<I, T> sddmm_csr_entry(const ScorchKernelLibrary& t) {
  constexpr bool wide = std::is_same_v<I, int64_t>;
  static_assert(wide || std::is_same_v<I, int32_t>, "a CSR structure's index type is int32 or int64");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (wide) return t.sddmm_csr_float_i64; else return t.sddmm_csr_float_i32;
  } else {
    static_assert(std::is_same_v<T, double>, "sddmm_csr is built for float and double");
    if constexpr (wide) return t.sddmm_csr_double_i64; else return t.sddmm_csr_double_i32;
  }
}

inline torch::Tensor sddmm_csr(const torch::Tensor& positions, const torch::Tensor& coordinates,
                               const torch::Tensor& x, const torch::Tensor& y,
                               int64_t nthreads_override, bool atparallel) {
  TORCH_CHECK(positions.dim() == 1 && coordinates.dim() == 1 && positions.numel() >= 1,
              "sddmm_csr: positions and coordinates must be 1-D");
  TORCH_CHECK(positions.scalar_type() == coordinates.scalar_type() &&
                  (positions.scalar_type() == torch::kInt32 ||
                   positions.scalar_type() == torch::kInt64),
              "sddmm_csr: index arrays must both be int32 or both int64");
  TORCH_CHECK(x.dim() == 2 && y.dim() == 2 && x.size(1) == y.size(1),
              "sddmm_csr: x and y must be 2-D with the same number of columns");
  TORCH_CHECK(x.scalar_type() == y.scalar_type() &&
                  (x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kFloat64),
              "sddmm_csr: x and y must both be float32 or both float64");
  TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && positions.is_contiguous() &&
                  coordinates.is_contiguous(),
              "sddmm_csr: every operand must be contiguous");
  TORCH_CHECK(x.device().is_cpu() && y.device().is_cpu() && positions.device().is_cpu() &&
                  coordinates.device().is_cpu(),
              "sddmm_csr: every operand must be on the CPU");
  TORCH_CHECK(!x.is_conj() && !x.is_neg() && !y.is_conj() && !y.is_neg(),
              "sddmm_csr: lazy conjugate or negative views must be materialized first");
  const int64_t rows = positions.numel() - 1;
  TORCH_CHECK(x.size(0) == rows, "sddmm_csr: x must have one row per row of the structure");
  TORCH_CHECK(nthreads_override >= -1 && nthreads_override <= std::numeric_limits<int>::max(),
              "sddmm_csr: nthreads must be -1 or a thread count");
  const int64_t nnz = coordinates.numel();
  const int64_t k = x.size(1);
  scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, "sddmm_csr");
  torch::Tensor out = torch::empty({nnz}, x.options());
  if (nnz == 0 || rows == 0) return out;
  if (k == 0) return out.zero_();

  const ScorchKernelLibrary& t = scorch_kernel_library::table();
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "sddmm_csr", [&] {
    if (positions.scalar_type() == torch::kInt32)
      scorch_kernel_library::call(sddmm_csr_entry<int32_t, scalar_t>(t),
                                  positions.data_ptr<int32_t>(), coordinates.data_ptr<int32_t>(),
                                  x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(),
                                  out.data_ptr<scalar_t>(), rows, k, nnz, nthreads_override,
                                  atparallel);
    else
      scorch_kernel_library::call(sddmm_csr_entry<int64_t, scalar_t>(t),
                                  positions.data_ptr<int64_t>(), coordinates.data_ptr<int64_t>(),
                                  x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(),
                                  out.data_ptr<scalar_t>(), rows, k, nnz, nthreads_override,
                                  atparallel);
  });
  return out;
}

}  // namespace scorch_native
