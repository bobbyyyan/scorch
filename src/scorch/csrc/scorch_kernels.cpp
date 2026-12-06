// scorch_kernels' entry points and the table that exports them (kernel_library_abi.h).
//
// Each entry point runs one kernel of spmm.h under scorch_kernels::run, which turns whatever the
// kernel throws into a report to scorch_ops, so no exception leaves the library. The kernels
// themselves are spmm.h's, compiled here and in spmm_gathered.cpp, spmm_panelled.cpp and
// spmm_int64.cpp; the entry points of kernels.h's sparse products are in
// scorch_kernels_sparse.cpp, and those of sparse_grad.h's gradient kernels in
// scorch_kernels_grad.cpp.
#include "spmm.h"

#include <omp.h>

#ifndef SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST
#error "scorch_kernels is compiled with SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST (scorch/_core/_native.py)"
#endif

// Fills in the entry points of kernels.h's sparse products (scorch_kernels_sparse.cpp).
void scorch_kernels_sparse_entries(ScorchKernelLibrary& t);
// Fills in the entry points of sparse_grad.h's gradient kernels (scorch_kernels_grad.cpp).
void scorch_kernels_grad_entries(ScorchKernelLibrary& t);

namespace {

using scorch_kernels::run;
using scorch_kernels::run_returning;

void install_services(const ScorchKernelServices* services) {
  scorch_kernels::installed_services = services;
}

void* openmp_symbol() { return reinterpret_cast<void*>(&omp_get_thread_num); }

int32_t flag_atparallel() { return scorch_flags::atparallel(); }
int32_t flag_neon_regtile() { return scorch_flags::neon_regtile(); }
void set_flag_atparallel(int32_t value) { scorch_flags::atparallel_slot() = value; }
void set_flag_neon_regtile(int32_t value) { scorch_flags::neon_regtile_slot() = value; }

#ifdef SCORCH_TUNE_HOOKS
const ScorchSpmmWStat* spmm_wstat() { return scorch_spmm_wstat(); }
const double* spmm_wstat_wall() { return scorch_spmm_wstat_wall(); }
void spmm_wstat_reset() { scorch_spmm_wstat_reset(); }
#endif

int32_t spmm_chunk(long rows, long nnz, long k, int nthreads) {
  return scorch_spmm_chunk(rows, nnz, k, nthreads);
}

int32_t spmm_csr_float_v2(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                          const int* A1_crd, const float* A_val, int B1_size, const float* B_val,
                          int tile_size, int nthreads_override, bool atparallel,
                          const ScorchWideRows* wide_rows, ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_float_v2_core(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val, B1_size,
                                  B_val, tile_size, nthreads_override, atparallel, wide_rows);
  });
}

int32_t spmm_csr_double_v2(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                           const int* A1_crd, const double* A_val, int B1_size,
                           const double* B_val, int tile_size, int nthreads_override,
                           bool atparallel, const ScorchWideRows* wide_rows,
                           ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_double_v2_core(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val, B1_size,
                                   B_val, tile_size, nthreads_override, atparallel, wide_rows);
  });
}

int32_t spmm_csr_float_v2_gathered(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                   const int* A1_crd, float* A_val, int B1_size,
                                   const float* B_val, int tile_size, int nthreads_override,
                                   bool atparallel, const ScorchGatherCall<float>* g,
                                   ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_float_v2_gathered_core(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val,
                                           B1_size, B_val, tile_size, nthreads_override,
                                           atparallel, g);
  });
}

int32_t spmm_csr_double_v2_gathered(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                    const int* A1_crd, double* A_val, int B1_size,
                                    const double* B_val, int tile_size, int nthreads_override,
                                    bool atparallel, const ScorchGatherCall<double>* g,
                                    ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_double_v2_gathered_core(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val,
                                            B1_size, B_val, tile_size, nthreads_override,
                                            atparallel, g);
  });
}

int32_t spmm_csr_float_v2_panel(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                const int* A1_crd, const float* A_val, int B1_size,
                                const float* B_val, int tile_size, int nthreads_override,
                                bool atparallel, float* out) {
  return run([&] {
    spmm_csr_float_v2_panel_core(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val, B1_size,
                                 B_val, tile_size, nthreads_override, atparallel, out);
  });
}

int32_t spmm_csr_double_v2_panel(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                 const int* A1_crd, const double* A_val, int B1_size,
                                 const double* B_val, int tile_size, int nthreads_override,
                                 bool atparallel, double* out) {
  return run([&] {
    spmm_csr_double_v2_panel_core(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val, B1_size,
                                  B_val, tile_size, nthreads_override, atparallel, out);
  });
}

int32_t spmm_csr_float_v2_int64(int C0_size, int C1_size, int A0_size, const int64_t* A1_pos,
                                const int64_t* A1_crd, const float* A_val, int B1_size,
                                const float* B_val, int tile_size, int nthreads_override,
                                bool atparallel, ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_float_v2_core_int64(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val,
                                        B1_size, B_val, tile_size, nthreads_override,
                                        atparallel);
  });
}

int32_t spmm_csr_double_v2_int64(int C0_size, int C1_size, int A0_size, const int64_t* A1_pos,
                                 const int64_t* A1_crd, const double* A_val, int B1_size,
                                 const double* B_val, int tile_size, int nthreads_override,
                                 bool atparallel, ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_double_v2_core_int64(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val,
                                         B1_size, B_val, tile_size, nthreads_override,
                                         atparallel);
  });
}

template <typename T>
int32_t spmm_csr_typed(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                       const int* A1_crd, const T* A_val, int B1_size, const T* B_val,
                       int tile_size, ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_typed_core<T>(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val, B1_size,
                                  B_val, tile_size);
  });
}

template <bool apply_relu>
int32_t spmm_csr_bias_float(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                            const int* A1_crd, const float* A_val, int B1_size,
                            const float* B_val, const float* bias_val,
                            ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_bias_act_core<float, apply_relu>(C0_size, C1_size, A0_size, A1_pos, A1_crd,
                                                     A_val, B1_size, B_val, bias_val);
  });
}

int32_t spmm_coo_float(int C0_size, int C1_size, const int* A0_crd, const int* A1_crd,
                       int64_t A0_nnz, const float* A_val, int B1_size, const float* B_val,
                       ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_coo_float_core(C0_size, C1_size, A0_crd, A1_crd, A0_nnz, A_val, B1_size,
                               B_val);
  });
}

int32_t spmm_csr_float_tilej(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                             const int* A1_crd, const float* A_val, int J, int N,
                             const float* B_val, int Jc, int nthreads_override,
                             ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_float_tilej_core(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val, J, N,
                                     B_val, Jc, nthreads_override);
  });
}

int32_t spmm_csr_float_tileijk(int C0_size, int N, int A0_size, const int* A1_pos,
                               const int* A1_crd, const float* A_val, int J,
                               const float* B_val, int Nc, int Jc, int nthreads_override,
                               ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_float_tileijk_core(C0_size, N, A0_size, A1_pos, A1_crd, A_val, J, B_val,
                                       Nc, Jc, nthreads_override);
  });
}

int32_t spmm_csr_linear_fused_float(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                    const int* A1_crd, const float* A_val, int B1_size,
                                    const float* B_val, const float* bias_val, int act,
                                    int tile_size, int nthreads_override, bool atparallel,
                                    ScorchKernelLibraryArray* out) {
  return run_returning(out, [&] {
    return spmm_csr_linear_fused_float_core(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val,
                                            B1_size, B_val, bias_val, act, tile_size,
                                            nthreads_override, atparallel);
  });
}

int32_t transpose_2d_float(const float* S, float* D, int64_t R, int64_t C,
                           int nthreads_override) {
  return run([&] { scorch_transpose_2d_float_core(S, D, R, C, nthreads_override); });
}

int32_t sparse_softmax_csr_float(const int64_t* rp, const float* v, float* o, int64_t nrows,
                                 double scale, int nthreads_override) {
  return run([&] {
    scorch_sparse_softmax_csr_float_core(rp, v, o, nrows, scale, nthreads_override);
  });
}

int32_t sparse_attention_csr_float(const int64_t* rp, const int64_t* cp, const float* Qp,
                                   const float* Kp, const float* Vp, float* Op, int64_t S,
                                   int64_t H, int64_t D, double scale, int nthreads_override) {
  return run([&] {
    scorch_sparse_attention_csr_float_core(rp, cp, Qp, Kp, Vp, Op, S, H, D, scale,
                                           nthreads_override);
  });
}

int32_t sparse_softmax_csr_float_backward(const int32_t* rp, const float* y, const float* g,
                                          float* dv, int64_t nrows, double scale,
                                          int nthreads_override) {
  return run([&] {
    scorch_sparse_softmax_csr_float_backward_core(rp, y, g, dv, nrows, scale, nthreads_override);
  });
}

template <typename T>
int32_t sparse_attention_forward(const int32_t* rp, const int32_t* cp, int64_t S, int64_t H,
                                 int64_t D, const T* Qp, const T* Kp, const T* Vp, T scale,
                                 T* Op, T* Lp, int nthreads_override) {
  return run([&] {
    scorch_sparse_attention_forward_impl<T>(rp, cp, S, H, D, Qp, Kp, Vp, scale, Op, Lp,
                                            nthreads_override);
  });
}

template <typename T>
int32_t sparse_attention_backward(const int32_t* rp, const int32_t* cp, int64_t S, int64_t H,
                                  int64_t D, const T* Qp, const T* Kp, const T* Vp,
                                  const T* Op, const T* dOp, const T* Lp, T scale, T* dQp,
                                  T* dKp, T* dVp, int nthreads_override) {
  return run([&] {
    scorch_sparse_attention_backward_impl<T>(rp, cp, S, H, D, Qp, Kp, Vp, Op, dOp, Lp, scale,
                                             dQp, dKp, dVp, nthreads_override);
  });
}

ScorchKernelLibrary make_table() {
  ScorchKernelLibrary t{};
  t.abi_version = SCORCH_KERNEL_LIBRARY_ABI_VERSION;
  t.source_digest = SCORCH_KERNEL_LIBRARY_DIGEST_STRING;
#ifdef SCORCH_TUNE_HOOKS
  t.tune_hooks = 1;
  t.spmm_wstat = spmm_wstat;
  t.spmm_wstat_wall = spmm_wstat_wall;
  t.spmm_wstat_reset = spmm_wstat_reset;
#else
  t.tune_hooks = 0;
#endif
  t.install_services = install_services;
  t.openmp_symbol = openmp_symbol;
  t.flag_atparallel = flag_atparallel;
  t.flag_neon_regtile = flag_neon_regtile;
  t.set_flag_atparallel = set_flag_atparallel;
  t.set_flag_neon_regtile = set_flag_neon_regtile;
  t.spmm_chunk = spmm_chunk;
  t.spmm_csr_float_v2 = spmm_csr_float_v2;
  t.spmm_csr_double_v2 = spmm_csr_double_v2;
  t.spmm_csr_float_v2_gathered = spmm_csr_float_v2_gathered;
  t.spmm_csr_double_v2_gathered = spmm_csr_double_v2_gathered;
  t.spmm_csr_float_v2_panel = spmm_csr_float_v2_panel;
  t.spmm_csr_double_v2_panel = spmm_csr_double_v2_panel;
  t.spmm_csr_float_v2_int64 = spmm_csr_float_v2_int64;
  t.spmm_csr_double_v2_int64 = spmm_csr_double_v2_int64;
  t.spmm_csr_typed_float = spmm_csr_typed<float>;
  t.spmm_csr_typed_double = spmm_csr_typed<double>;
  t.spmm_csr_typed_int32 = spmm_csr_typed<int32_t>;
  t.spmm_csr_typed_int64 = spmm_csr_typed<int64_t>;
  t.spmm_csr_bias_float = spmm_csr_bias_float<false>;
  t.spmm_csr_bias_relu_float = spmm_csr_bias_float<true>;
  t.spmm_coo_float = spmm_coo_float;
  t.spmm_csr_float_tilej = spmm_csr_float_tilej;
  t.spmm_csr_float_tileijk = spmm_csr_float_tileijk;
  t.spmm_csr_linear_fused_float = spmm_csr_linear_fused_float;
  t.transpose_2d_float = transpose_2d_float;
  t.sparse_softmax_csr_float = sparse_softmax_csr_float;
  t.sparse_attention_csr_float = sparse_attention_csr_float;
  t.sparse_softmax_csr_float_backward = sparse_softmax_csr_float_backward;
  t.sparse_attention_forward_float = sparse_attention_forward<float>;
  t.sparse_attention_forward_double = sparse_attention_forward<double>;
  t.sparse_attention_backward_float = sparse_attention_backward<float>;
  t.sparse_attention_backward_double = sparse_attention_backward<double>;
  scorch_kernels_sparse_entries(t);
  scorch_kernels_grad_entries(t);
  return t;
}

const ScorchKernelLibrary table = make_table();

}  // namespace

SCORCH_KERNEL_LIBRARY_EXPORT const ScorchKernelLibrary* scorch_kernel_library() { return &table; }
