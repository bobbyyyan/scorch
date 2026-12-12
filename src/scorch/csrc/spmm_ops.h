// The SpMM operations scorch_ops binds, whose kernels are spmm.h's, compiled into scorch_kernels
// (kernel_library_abi.h).
//
// The functions named *_core below have the signatures their kernels have in spmm.h and return
// the tensor the kernel's array is, so plan.h and ops.cpp call them as they called the kernels
// when those were compiled into scorch_ops. Each passes its arguments to the entry point of the
// same name in the library's table. The tensor entry points after them unpack the operands, as
// they did before the kernels moved, and call those.
#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>

#include "header.h"
#include "kernel_library.h"
#include "scorch_policy.h"

// --- The kernels, through scorch_kernels' table ---------------------------------------------

template <typename scalar_t>
torch::Tensor spmm_csr_typed_core(int C0_size, int C1_size, int A0_size,
                                  const int* A1_pos,
                                  const int* A1_crd,
                                  const scalar_t* A_val, int B1_size,
                                  const scalar_t* B_val, int tile_size) {
  const ScorchKernelLibrary& t = scorch_kernel_library::table();
  using scorch_kernel_library::call_returning;
  if constexpr (std::is_same_v<scalar_t, float>) {
    return call_returning(t.spmm_csr_typed_float, C0_size, C1_size, A0_size, A1_pos, A1_crd,
                          A_val, B1_size, B_val, tile_size);
  } else if constexpr (std::is_same_v<scalar_t, double>) {
    return call_returning(t.spmm_csr_typed_double, C0_size, C1_size, A0_size, A1_pos, A1_crd,
                          A_val, B1_size, B_val, tile_size);
  } else if constexpr (std::is_integral_v<scalar_t> && sizeof(scalar_t) == 4) {
    return call_returning(t.spmm_csr_typed_int32, C0_size, C1_size, A0_size, A1_pos, A1_crd,
                          reinterpret_cast<const int32_t*>(A_val), B1_size,
                          reinterpret_cast<const int32_t*>(B_val), tile_size);
  } else {
    static_assert(std::is_integral_v<scalar_t> && sizeof(scalar_t) == 8,
                  "spmm_csr_typed_core is built for float, double, int32 and int64");
    return call_returning(t.spmm_csr_typed_int64, C0_size, C1_size, A0_size, A1_pos, A1_crd,
                          reinterpret_cast<const int64_t*>(A_val), B1_size,
                          reinterpret_cast<const int64_t*>(B_val), tile_size);
  }
}

inline torch::Tensor spmm_csr_float_v2_core(int C0_size, int C1_size, int A0_size,
                                            const int* A1_pos,
                                            const int* A1_crd,
                                            const float* A_val, int B1_size,
                                            const float* B_val, int tile_size,
                                            int nthreads_override, bool atparallel,
                                            const ScorchWideRows* wide_rows) {
  return scorch_kernel_library::call_returning(
      scorch_kernel_library::table().spmm_csr_float_v2, C0_size, C1_size, A0_size, A1_pos,
      A1_crd, A_val, B1_size, B_val, tile_size, nthreads_override, atparallel, wide_rows);
}

inline torch::Tensor spmm_csr_double_v2_core(int C0_size, int C1_size, int A0_size,
                                             const int* A1_pos,
                                             const int* A1_crd,
                                             const double* A_val, int B1_size,
                                             const double* B_val, int tile_size,
                                             int nthreads_override, bool atparallel,
                                             const ScorchWideRows* wide_rows) {
  return scorch_kernel_library::call_returning(
      scorch_kernel_library::table().spmm_csr_double_v2, C0_size, C1_size, A0_size, A1_pos,
      A1_crd, A_val, B1_size, B_val, tile_size, nthreads_override, atparallel, wide_rows);
}

inline torch::Tensor spmm_csr_float_v2_gathered_core(
    int C0_size, int C1_size, int A0_size, const int* A1_pos,
    const int* A1_crd, float* A_val, int B1_size,
    const float* B_val, int tile_size, int nthreads_override, bool atparallel,
    const ScorchGatherCall<float>* g) {
  return scorch_kernel_library::call_returning(
      scorch_kernel_library::table().spmm_csr_float_v2_gathered, C0_size, C1_size, A0_size,
      A1_pos, A1_crd, A_val, B1_size, B_val, tile_size, nthreads_override, atparallel, g);
}

inline torch::Tensor spmm_csr_double_v2_gathered_core(
    int C0_size, int C1_size, int A0_size, const int* A1_pos,
    const int* A1_crd, double* A_val, int B1_size,
    const double* B_val, int tile_size, int nthreads_override, bool atparallel,
    const ScorchGatherCall<double>* g) {
  return scorch_kernel_library::call_returning(
      scorch_kernel_library::table().spmm_csr_double_v2_gathered, C0_size, C1_size, A0_size,
      A1_pos, A1_crd, A_val, B1_size, B_val, tile_size, nthreads_override, atparallel, g);
}

inline void spmm_csr_float_v2_panel_core(int C0_size, int C1_size, int A0_size,
                                         const int* A1_pos,
                                         const int* A1_crd,
                                         const float* A_val, int B1_size,
                                         const float* B_val, int tile_size,
                                         int nthreads_override, bool atparallel, float* out) {
  scorch_kernel_library::call(scorch_kernel_library::table().spmm_csr_float_v2_panel, C0_size,
                              C1_size, A0_size, A1_pos, A1_crd, A_val, B1_size, B_val,
                              tile_size, nthreads_override, atparallel, out);
}

inline void spmm_csr_double_v2_panel_core(int C0_size, int C1_size, int A0_size,
                                          const int* A1_pos,
                                          const int* A1_crd,
                                          const double* A_val, int B1_size,
                                          const double* B_val, int tile_size,
                                          int nthreads_override, bool atparallel,
                                          double* out) {
  scorch_kernel_library::call(scorch_kernel_library::table().spmm_csr_double_v2_panel, C0_size,
                              C1_size, A0_size, A1_pos, A1_crd, A_val, B1_size, B_val,
                              tile_size, nthreads_override, atparallel, out);
}

inline torch::Tensor spmm_csr_float_v2_core_int64(int C0_size, int C1_size, int A0_size,
                                                  const int64_t* A1_pos,
                                                  const int64_t* A1_crd,
                                                  const float* A_val, int B1_size,
                                                  const float* B_val, int tile_size,
                                                  int nthreads_override, bool atparallel) {
  return scorch_kernel_library::call_returning(
      scorch_kernel_library::table().spmm_csr_float_v2_int64, C0_size, C1_size, A0_size, A1_pos,
      A1_crd, A_val, B1_size, B_val, tile_size, nthreads_override, atparallel);
}

inline torch::Tensor spmm_csr_double_v2_core_int64(int C0_size, int C1_size, int A0_size,
                                                   const int64_t* A1_pos,
                                                   const int64_t* A1_crd,
                                                   const double* A_val, int B1_size,
                                                   const double* B_val, int tile_size,
                                                   int nthreads_override, bool atparallel) {
  return scorch_kernel_library::call_returning(
      scorch_kernel_library::table().spmm_csr_double_v2_int64, C0_size, C1_size, A0_size, A1_pos,
      A1_crd, A_val, B1_size, B_val, tile_size, nthreads_override, atparallel);
}

inline torch::Tensor spmm_csr_float_tilej_core(int C0_size, int C1_size, int A0_size,
                                               const int* A1_pos,
                                               const int* A1_crd,
                                               const float* A_val, int J, int N,
                                               const float* B_val, int Jc,
                                               int nthreads_override) {
  return scorch_kernel_library::call_returning(
      scorch_kernel_library::table().spmm_csr_float_tilej, C0_size, C1_size, A0_size, A1_pos,
      A1_crd, A_val, J, N, B_val, Jc, nthreads_override);
}

inline torch::Tensor spmm_csr_float_tileijk_core(int C0_size, int N, int A0_size,
                                                 const int* A1_pos,
                                                 const int* A1_crd,
                                                 const float* A_val, int J,
                                                 const float* B_val, int Nc,
                                                 int Jc, int nthreads_override) {
  return scorch_kernel_library::call_returning(
      scorch_kernel_library::table().spmm_csr_float_tileijk, C0_size, N, A0_size, A1_pos,
      A1_crd, A_val, J, B_val, Nc, Jc, nthreads_override);
}

// The rows per work-stealing chunk the SpMM uses for (rows, nnz, k, nthreads).
inline int scorch_spmm_chunk(long rows, long nnz, long k, int nthreads) {
  return scorch_kernel_library::table().spmm_chunk(rows, nnz, k, nthreads);
}

// --- The tensor entry points -----------------------------------------------------------------

// Fused SpMM + bias + ReLU:  C[i,k] = max(0, sum_j A[i,j]*B[j,k] + bias[k]), or without the max.
// float32 only: the kernels are spmm_csr_bias_act_core<float, apply_relu> (spmm.h).
template <typename scalar_t, bool apply_relu>
Tensor spmm_csr_bias_act(std::vector<int> result_shape, std::vector<int> A_shape,
                std::vector<std::vector<torch::Tensor>> A_mode_indices,
                torch::Tensor A_values, std::vector<int> B_shape,
                std::vector<std::vector<torch::Tensor>> B_mode_indices,
                torch::Tensor B_values, torch::Tensor bias_values) {
  static_assert(std::is_same_v<scalar_t, float>, "spmm_csr_bias_act is built for float32");
  const ScorchKernelLibrary& t = scorch_kernel_library::table();
  Tensor C;
  C.storage.index.mode_indices = {{}, {}};
  C.storage.value = scorch_kernel_library::call_returning(
      apply_relu ? t.spmm_csr_bias_relu_float : t.spmm_csr_bias_float, result_shape[0],
      result_shape[1], A_shape[0], A_mode_indices[1][0].data_ptr<int>(),
      A_mode_indices[1][1].data_ptr<int>(), A_values.data_ptr<float>(), B_shape[1],
      B_values.data_ptr<float>(), bias_values.data_ptr<float>());
  return C;
}

template <typename scalar_t>
Tensor spmm_csr_typed(std::vector<int> result_shape, std::vector<int> A_shape,
                std::vector<std::vector<torch::Tensor>> A_mode_indices,
                torch::Tensor A_values, std::vector<int> B_shape,
                std::vector<std::vector<torch::Tensor>> B_mode_indices,
                torch::Tensor B_values, int tile_size = 0) {
  // Assemble final result
  Tensor C;
  C.storage.index.mode_indices = {{}, {}};
  C.storage.value = spmm_csr_typed_core<scalar_t>(
      result_shape[0], result_shape[1], A_shape[0],
      A_mode_indices[1][0].data_ptr<int>(),
      A_mode_indices[1][1].data_ptr<int>(),
      A_values.data_ptr<scalar_t>(),
      B_shape[1], B_values.data_ptr<scalar_t>(),
      tile_size);
  return C;
}

inline Tensor spmm_csr_float(std::vector<int> result_shape, std::vector<int> A_shape,
                std::vector<std::vector<torch::Tensor>> A_mode_indices,
                torch::Tensor A_values, std::vector<int> B_shape,
                std::vector<std::vector<torch::Tensor>> B_mode_indices,
                torch::Tensor B_values, int tile_size = 32) {
  return spmm_csr_typed<float>(
      result_shape,
      A_shape,
      A_mode_indices,
      A_values,
      B_shape,
      B_mode_indices,
      B_values,
      tile_size);
}

inline Tensor spmm_csr_double(std::vector<int> result_shape, std::vector<int> A_shape,
                std::vector<std::vector<torch::Tensor>> A_mode_indices,
                torch::Tensor A_values, std::vector<int> B_shape,
                std::vector<std::vector<torch::Tensor>> B_mode_indices,
                torch::Tensor B_values, int tile_size = 32) {
  return spmm_csr_typed<double>(
      result_shape,
      A_shape,
      A_mode_indices,
      A_values,
      B_shape,
      B_mode_indices,
      B_values,
      tile_size);
}

inline Tensor spmm_coo_float(std::vector<int> result_shape,
                      std::vector<int> A_shape,
                      std::vector<std::vector<torch::Tensor>> A_mode_indices,
                      torch::Tensor A_values,
                      std::vector<int> B_shape,
                      std::vector<std::vector<torch::Tensor>> B_mode_indices,
                      torch::Tensor B_values) {
  (void)A_shape;
  Tensor C;
  C.storage.index.mode_indices = {{}, {}};
  C.storage.value = scorch_kernel_library::call_returning(
      scorch_kernel_library::table().spmm_coo_float, result_shape[0], result_shape[1],
      A_mode_indices[0][0].data_ptr<int>(), A_mode_indices[1][0].data_ptr<int>(),
      static_cast<int64_t>(A_mode_indices[0][0].size(0)), A_values.data_ptr<float>(),
      B_shape[1], B_values.data_ptr<float>());
  return C;
}

inline Tensor spmm_csr_float_v2(std::vector<int> result_shape, std::vector<int> A_shape,
                std::vector<std::vector<torch::Tensor>> A_mode_indices,
                torch::Tensor A_values, std::vector<int> B_shape,
                std::vector<std::vector<torch::Tensor>> B_mode_indices,
                torch::Tensor B_values, int tile_size = 256,
                int nthreads_override = -1, bool atparallel = false) {
  Tensor C;
  C.storage.index.mode_indices = {{}, {}};
  C.storage.value = spmm_csr_float_v2_core(
      result_shape[0], result_shape[1], A_shape[0],
      A_mode_indices[1][0].data_ptr<int>(),
      A_mode_indices[1][1].data_ptr<int>(),
      A_values.data_ptr<float>(),
      B_shape[1], B_values.data_ptr<float>(),
      tile_size, nthreads_override, atparallel, nullptr);
  return C;
}

inline Tensor spmm_csr_double_v2(std::vector<int> result_shape, std::vector<int> A_shape,
                std::vector<std::vector<torch::Tensor>> A_mode_indices,
                torch::Tensor A_values, std::vector<int> B_shape,
                std::vector<std::vector<torch::Tensor>> B_mode_indices,
                torch::Tensor B_values, int tile_size = 256,
                int nthreads_override = -1, bool atparallel = false) {
  Tensor C;
  C.storage.index.mode_indices = {{}, {}};
  C.storage.value = spmm_csr_double_v2_core(
      result_shape[0], result_shape[1], A_shape[0],
      A_mode_indices[1][0].data_ptr<int>(),
      A_mode_indices[1][1].data_ptr<int>(),
      A_values.data_ptr<double>(),
      B_shape[1], B_values.data_ptr<double>(),
      tile_size, nthreads_override, atparallel, nullptr);
  return C;
}

inline Tensor spmm_csr_float_tilej(std::vector<int> result_shape, std::vector<int> A_shape,
                std::vector<std::vector<torch::Tensor>> A_mode_indices,
                torch::Tensor A_values, std::vector<int> B_shape,
                std::vector<std::vector<torch::Tensor>> B_mode_indices,
                torch::Tensor B_values, int Jc = 0, int nthreads_override = -1) {
  Tensor C;
  C.storage.index.mode_indices = {{}, {}};
  C.storage.value = spmm_csr_float_tilej_core(
      result_shape[0], result_shape[1], A_shape[0],
      A_mode_indices[1][0].data_ptr<int>(),
      A_mode_indices[1][1].data_ptr<int>(),
      A_values.data_ptr<float>(),
      B_shape[0], B_shape[1], B_values.data_ptr<float>(),
      Jc, nthreads_override);
  return C;
}

inline Tensor spmm_csr_float_tileijk(std::vector<int> result_shape, std::vector<int> A_shape,
                std::vector<std::vector<torch::Tensor>> A_mode_indices,
                torch::Tensor A_values, std::vector<int> B_shape,
                std::vector<std::vector<torch::Tensor>> B_mode_indices,
                torch::Tensor B_values, int Nc = 0, int Jc = 0,
                int nthreads_override = -1) {
  Tensor C;
  C.storage.index.mode_indices = {{}, {}};
  C.storage.value = spmm_csr_float_tileijk_core(
      result_shape[0], result_shape[1], A_shape[0],
      A_mode_indices[1][0].data_ptr<int>(),
      A_mode_indices[1][1].data_ptr<int>(),
      A_values.data_ptr<float>(),
      B_shape[0], B_values.data_ptr<float>(),
      Nc, Jc, nthreads_override);
  return C;
}

// The feature-major fused Linear layer (spmm_csr_linear_fused_float_core, spmm.h).
inline Tensor spmm_csr_linear_fused_float(std::vector<int> result_shape,
                std::vector<int> A_shape,
                std::vector<std::vector<torch::Tensor>> A_mode_indices,
                torch::Tensor A_values, std::vector<int> B_shape,
                std::vector<std::vector<torch::Tensor>> B_mode_indices,
                torch::Tensor B_values, torch::Tensor bias_values, int act,
                int tile_size = 256,
                int nthreads_override = -1, bool atparallel = false) {
  (void)B_mode_indices;
  Tensor C;
  C.storage.index.mode_indices = {{}, {}};
  C.storage.value = scorch_kernel_library::call_returning(
      scorch_kernel_library::table().spmm_csr_linear_fused_float, result_shape[0],
      result_shape[1], A_shape[0], A_mode_indices[1][0].data_ptr<int>(),
      A_mode_indices[1][1].data_ptr<int>(), A_values.data_ptr<float>(), B_shape[1],
      B_values.data_ptr<float>(), bias_values.data_ptr<float>(), act, tile_size,
      nthreads_override, atparallel);
  return C;
}

// A 2-D float32 tensor's transpose, contiguous (scorch_transpose_2d_float_core, spmm.h).
inline torch::Tensor scorch_transpose_2d_float(torch::Tensor src,
                                               int nthreads_override = -1) {
  TORCH_CHECK(src.dim() == 2, "scorch_transpose_2d_float expects a 2D tensor");
  src = src.contiguous();
  const int64_t R = src.size(0);
  const int64_t C = src.size(1);
  torch::Tensor dst_t = torch::empty({C, R}, src.options());
  const float* S = src.data_ptr<float>();
  float* D = dst_t.data_ptr<float>();
  if (R == 0 || C == 0) return dst_t;
  scorch_kernel_library::call(scorch_kernel_library::table().transpose_2d_float, S, D, R, C,
                              nthreads_override);
  return dst_t;
}

// Row-wise softmax over the nonzeros of a CSR value array, with `scale` folded in
// (scorch_sparse_softmax_csr_float_core, spmm.h).
inline torch::Tensor scorch_sparse_softmax_csr_float(torch::Tensor crow_indices,
                                                     torch::Tensor values,
                                                     double scale = 1.0,
                                                     int nthreads_override = -1) {
  TORCH_CHECK(crow_indices.dim() == 1, "crow_indices must be 1-D");
  TORCH_CHECK(values.dim() == 1, "values must be 1-D");
  auto crow = crow_indices.to(torch::kInt64).contiguous();
  values = values.contiguous();
  const int64_t nrows = crow.size(0) - 1;
  torch::Tensor out = torch::empty_like(values);
  if (nrows <= 0) return out;

  const int64_t* rp = crow.data_ptr<int64_t>();
  const float* v = values.data_ptr<float>();
  float* o = out.data_ptr<float>();
  scorch_kernel_library::call(scorch_kernel_library::table().sparse_softmax_csr_float, rp, v, o,
                              nrows, scale, nthreads_override);
  return out;
}

// Fused sparse (masked) multi-head attention over a shared CSR mask
// (scorch_sparse_attention_csr_float_core, spmm.h).
inline torch::Tensor scorch_sparse_attention_csr_float(torch::Tensor crow_indices,
                                                       torch::Tensor col_indices,
                                                       torch::Tensor Q, torch::Tensor K,
                                                       torch::Tensor V,
                                                       double scale = 1.0,
                                                       int nthreads_override = -1) {
  TORCH_CHECK(crow_indices.dim() == 1, "crow_indices must be 1-D");
  TORCH_CHECK(col_indices.dim() == 1, "col_indices must be 1-D");
  TORCH_CHECK(Q.dim() == 3 && K.dim() == 3 && V.dim() == 3,
              "Q/K/V must be [S, H, D]");

  auto crow = crow_indices.to(torch::kInt64).contiguous();
  auto col = col_indices.to(torch::kInt64).contiguous();
  Q = Q.contiguous();
  K = K.contiguous();
  V = V.contiguous();

  const int64_t S = Q.size(0);
  const int64_t H = Q.size(1);
  const int64_t D = Q.size(2);
  TORCH_CHECK(crow.size(0) == S + 1, "crow length must be S+1");
  TORCH_CHECK(K.size(0) == S && V.size(0) == S, "K/V must have S rows");
  TORCH_CHECK(K.size(1) == H && K.size(2) == D && V.size(1) == H &&
                  V.size(2) == D,
              "K/V head/dim must match Q");

  torch::Tensor out = torch::empty({S, H, D}, Q.options());
  if (S == 0) return out;

  const int64_t* rp = crow.data_ptr<int64_t>();
  const int64_t* cp = col.data_ptr<int64_t>();
  const float* Qp = Q.data_ptr<float>();
  const float* Kp = K.data_ptr<float>();
  const float* Vp = V.data_ptr<float>();
  float* Op = out.data_ptr<float>();
  scorch_kernel_library::call(scorch_kernel_library::table().sparse_attention_csr_float, rp, cp,
                              Qp, Kp, Vp, Op, S, H, D, scale, nthreads_override);
  return out;
}

// The gradient of the row softmax above (scorch_sparse_softmax_csr_float_backward_core, spmm.h).
// The binding has checked the operands: positions holds int32 spans that cover out's entries,
// and grad_out has as many entries as out.
inline torch::Tensor scorch_sparse_softmax_csr_float_backward(const torch::Tensor& positions,
                                                              const torch::Tensor& out,
                                                              const torch::Tensor& grad_out,
                                                              double scale,
                                                              int nthreads_override) {
  torch::Tensor grad = torch::empty_like(out);
  const int64_t nrows = positions.numel() - 1;
  if (nrows <= 0 || out.numel() == 0) return grad;
  scorch_kernel_library::call(
      scorch_kernel_library::table().sparse_softmax_csr_float_backward,
      positions.data_ptr<int32_t>(), out.data_ptr<float>(), grad_out.data_ptr<float>(),
      grad.data_ptr<float>(), nrows, scale, nthreads_override);
  return grad;
}

// Sparse attention for float or double, with each row's log-sum-exp when Lp is not null
// (scorch_sparse_attention_forward_impl, spmm.h). The binding has checked the operands and
// allocated Op and Lp.
template <typename T>
void scorch_sparse_attention_forward_impl(const int32_t* rp, const int32_t* cp, int64_t S,
                                          int64_t H, int64_t D, const T* Qp, const T* Kp,
                                          const T* Vp, T scale, T* Op, T* Lp,
                                          int nthreads_override) {
  const ScorchKernelLibrary& t = scorch_kernel_library::table();
  if constexpr (std::is_same_v<T, float>) {
    scorch_kernel_library::call(t.sparse_attention_forward_float, rp, cp, S, H, D, Qp, Kp, Vp,
                                scale, Op, Lp, nthreads_override);
  } else {
    static_assert(std::is_same_v<T, double>,
                  "scorch_sparse_attention_forward_impl is built for float and double");
    scorch_kernel_library::call(t.sparse_attention_forward_double, rp, cp, S, H, D, Qp, Kp, Vp,
                                scale, Op, Lp, nthreads_override);
  }
}

// The gradients of sparse attention for Q, K and V (scorch_sparse_attention_backward_impl,
// spmm.h). The binding has checked the operands and allocated dQp, dKp and dVp, each null when
// that gradient is not wanted.
template <typename T>
void scorch_sparse_attention_backward_impl(const int32_t* rp, const int32_t* cp, int64_t S,
                                           int64_t H, int64_t D, const T* Qp, const T* Kp,
                                           const T* Vp, const T* Op, const T* dOp, const T* Lp,
                                           T scale, T* dQp, T* dKp, T* dVp,
                                           int nthreads_override) {
  const ScorchKernelLibrary& t = scorch_kernel_library::table();
  if constexpr (std::is_same_v<T, float>) {
    scorch_kernel_library::call(t.sparse_attention_backward_float, rp, cp, S, H, D, Qp, Kp, Vp,
                                Op, dOp, Lp, scale, dQp, dKp, dVp, nthreads_override);
  } else {
    static_assert(std::is_same_v<T, double>,
                  "scorch_sparse_attention_backward_impl is built for float and double");
    scorch_kernel_library::call(t.sparse_attention_backward_double, rp, cp, S, H, D, Qp, Kp, Vp,
                                Op, dOp, Lp, scale, dQp, dKp, dVp, nthreads_override);
  }
}
