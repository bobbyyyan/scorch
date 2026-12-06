// The interface between scorch_ops and scorch_kernels, the shared library that holds Scorch's
// hand-written kernels.
//
// scorch_kernels is compiled without torch, pybind11 or Python headers, with -march=native, and
// is not tied to a PyTorch or Python version: scorch/_core/_native.py keys its build on its
// sources, its flags, the compiler, the CPU and the OpenMP runtime it links. scorch_ops, which
// is built against torch, checks the operands, passes pointers and extents to a kernel through
// the table below, and turns the arrays the kernel returns into torch tensors.
//
// The kernels reach torch through services scorch_ops installs once, when it loads the library:
// torch's CPU allocator for result arrays, at::parallel_for for loops that run on torch's
// intra-op pool, and torch's thread count. Each service calls the torch function the kernel
// called when it was compiled into scorch_ops, on the same thread, so a kernel sees the same
// values, the same chunks and the same worker ids.
//
// Both libraries are compiled from the same sources, which scorch_ops checks when it loads the
// library (source_digest), so the table's functions take Scorch's own structs (ScorchWideRows,
// ScorchGatherCall, ScorchPanelCall) by pointer. Only the entry symbol has C linkage, and no C++
// exception crosses the interface: an entry point catches what its kernel throws and reports it
// through the `fail` service, and scorch_ops raises the matching exception, so Python sees the
// type and message the kernel's throw gave before.
//
// Change SCORCH_KERNEL_LIBRARY_ABI_VERSION whenever a declaration below changes.
#ifndef SCORCH_KERNEL_LIBRARY_ABI_H
#define SCORCH_KERNEL_LIBRARY_ABI_H

#include <stdint.h>

#define SCORCH_KERNEL_LIBRARY_ABI_VERSION 1

// The symbol scorch_kernels exports: a function returning its table.
#define SCORCH_KERNEL_LIBRARY_SYMBOL "scorch_kernel_library"

// SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST, with which scorch/_core/_native.py compiles both
// libraries, is an identifier (so no build tool's quoting can change it); this is it as a string.
#define SCORCH_KERNEL_LIBRARY_STRINGIFY_(x) #x
#define SCORCH_KERNEL_LIBRARY_STRINGIFY(x) SCORCH_KERNEL_LIBRARY_STRINGIFY_(x)
#define SCORCH_KERNEL_LIBRARY_DIGEST_STRING \
  SCORCH_KERNEL_LIBRARY_STRINGIFY(SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST)

template <typename T>
struct ScorchGatherCall;
template <typename T>
struct ScorchPanelCall;
struct ScorchWideRows;

// Element types of the arrays a kernel allocates: kernel_abi.h's ScorchKernelDtype codes, so
// scorch_ops maps both with one table.
enum ScorchKernelLibraryDtype : int32_t {
  SCORCH_KERNEL_LIBRARY_FLOAT32 = 1,
  SCORCH_KERNEL_LIBRARY_FLOAT64 = 2,
  SCORCH_KERNEL_LIBRARY_INT32 = 3,
  SCORCH_KERNEL_LIBRARY_INT64 = 4,
};

// How an entry point failed: kernel_abi.h's ScorchKernelFailure codes, for the same reason.
enum ScorchKernelLibraryFailure : int32_t {
  SCORCH_KERNEL_LIBRARY_FAILED_CHECK = 1,             // a refusal, as TORCH_CHECK(false, message)
  SCORCH_KERNEL_LIBRARY_FAILED_OUT_OF_RANGE = 2,      // std::out_of_range
  SCORCH_KERNEL_LIBRARY_FAILED_INVALID_ARGUMENT = 3,  // std::invalid_argument
  SCORCH_KERNEL_LIBRARY_FAILED_LENGTH_ERROR = 4,      // std::length_error
  SCORCH_KERNEL_LIBRARY_FAILED_BAD_ALLOC = 5,         // std::bad_alloc
  SCORCH_KERNEL_LIBRARY_FAILED_EXCEPTION = 6,         // another std::exception
  SCORCH_KERNEL_LIBRARY_FAILED_UNKNOWN = 7,           // a throw of a non-std::exception type
  SCORCH_KERNEL_LIBRARY_FAILED_SERVICE = 8,           // a service failed; scorch_ops kept its error
};

// One chunk of a parallel loop: [begin, end), run by the worker whose id at::get_thread_num()
// reports (0 for a chunk run serially, nested calls included). It must not throw.
typedef void (*ScorchParallelBody)(void* closure, int64_t begin, int64_t end, int32_t worker);

// What scorch_ops provides. Every service but parallel_for's body runs on the thread that
// called the entry point.
struct ScorchKernelServices {
  int32_t abi_version;  // SCORCH_KERNEL_LIBRARY_ABI_VERSION
  // torch::empty(sizes, dtype), or torch::zeros when `zeroed`: stores the first element's address
  // (null for a tensor of no elements) in *data and the handle that keeps the tensor alive in
  // *owner, and returns 0. On failure returns -1 and records the error for the `SERVICE` failure
  // the entry point then reports.
  int32_t (*allocate)(int32_t dtype, int32_t ndim, const int64_t* sizes, int32_t zeroed,
                      void** data, void** owner);
  // Drops a tensor `allocate` or `adopt` made that the kernel does not return.
  void (*release)(void* owner);
  // A 1-D tensor of `count` (at least 1) elements of `dtype` over `data`, a buffer the library
  // allocated itself: its storage calls release_buffer(context) when torch frees it
  // (at::for_blob with a context deleter), so the library that allocated the buffer frees it.
  // Stores the tensor's handle in *owner and returns 0. On failure returns -1 and records the
  // error; release_buffer(context) has then been called, so the buffer is freed either way.
  int32_t (*adopt)(int32_t dtype, int64_t count, void* data, void* context,
                   void (*release_buffer)(void* context), void** owner);
  // at::parallel_for(begin, end, grain, ...), calling body(closure, ...) for each chunk. Returns
  // 0, or -1 after recording an error torch raised.
  int32_t (*parallel_for)(int64_t begin, int64_t end, int64_t grain, ScorchParallelBody body,
                          void* closure);
  int32_t (*get_num_threads)(void);  // at::get_num_threads()
  // scorch_ops' scorch_thread_ceiling() (scorch_policy.h): the most workers a team Scorch
  // launches may have.
  int32_t (*thread_ceiling)(void);
  // Records how the entry point running on this thread failed; it then returns nonzero.
  void (*fail)(int32_t kind, const char* message);
};

// An array a kernel returns: the tensor `owner` holds, as `allocate` made it, or when `count` is
// not negative, tensor.narrow(0, 0, count).
struct ScorchKernelLibraryArray {
  void* owner;
  int64_t count;
};

// The per-worker accounting of the SpMM's parallel region in SCORCH_TUNE_HOOKS builds (spmm.h),
// which scorch_ops reads for Python.
struct ScorchSpmmWStat {
  double ns_busy;
  double ns_entry;  // nanoseconds between the region opening and this worker reaching the loop
  long nnz;
  long rows;
  long claims;
  long calls;
};

// The signatures of kernels.h's typed families, one per element type T (float, double, int32,
// int64) and result index type I (int32, int64).
// spmv_csr_core<T>, into the caller's C_values.
template <typename T>
using ScorchSpmvCsrEntry = int32_t (*)(int C0_size, const int* A1_pos, const int* A1_crd,
                                       const T* A_val, const T* B_val, T* C_values);
// spmspm_csr_core<T, I>: the product's row positions, column coordinates and values.
template <typename T, typename I>
using ScorchSpgemmCsrEntry = int32_t (*)(int A0_size, const int* A1_pos, const int* A1_crd,
                                         const T* A_val, int B0_size, const int* B1_pos,
                                         const int* B1_crd, const T* B_val, int C1_size,
                                         ScorchKernelLibraryArray* positions,
                                         ScorchKernelLibraryArray* coordinates,
                                         ScorchKernelLibraryArray* values);
// spmspm_csr_symbolic<I>: the product's row positions and column coordinates.
template <typename I>
using ScorchSpgemmCsrSymbolicEntry = int32_t (*)(int A0_size, const int* A1_pos,
                                                 const int* A1_crd, int B0_size,
                                                 const int* B1_pos, const int* B1_crd,
                                                 int C1_size,
                                                 ScorchKernelLibraryArray* positions,
                                                 ScorchKernelLibraryArray* coordinates);
// spmspm_csr_numeric<T, I>: the values of the product whose structure is C1_pos and C1_crd,
// into the caller's C_val.
template <typename T, typename I>
using ScorchSpgemmCsrNumericEntry = int32_t (*)(int A0_size, const int* A1_pos,
                                                const int* A1_crd, const T* A_val, int B0_size,
                                                const int* B1_pos, const int* B1_crd,
                                                const T* B_val, int C1_size, const I* C1_pos,
                                                const I* C1_crd, T* C_val);

// The signatures of sparse_grad.h's typed families.
// csr_transpose_typed<I, O>: the CSR transpose of a rows x cols structure, into the caller's
// arrays of cols + 1 (zeroed), positions[rows] and positions[rows] entries.
template <typename I, typename O>
using ScorchCsrTransposeEntry = int32_t (*)(const I* positions, const I* coordinates,
                                            int64_t rows, int64_t cols, O* t_positions,
                                            O* t_coordinates, int64_t* perm);
// A value gather_values moves without reading it: a complex128, as two 64-bit words, aligned as
// the value is.
struct alignas(16) ScorchBits128 {
  uint64_t low;
  uint64_t high;
};
// gather_values_core<T>: out[q] = values[perm[q]] for q < n, into the caller's out.
template <typename T>
using ScorchGatherValuesEntry = int32_t (*)(const T* values, const int64_t* perm, T* out,
                                            int64_t n, int64_t nthreads_override);
// sddmm_csr_core<I, T>: out[q] = x[i, :] . y[coordinates[q], :] for every stored q of row i,
// into the caller's out; nnz is the coordinates' length, which the thread count is chosen from.
template <typename I, typename T>
using ScorchSddmmCsrEntry = int32_t (*)(const I* positions, const I* coordinates, const T* x,
                                        const T* y, T* out, int64_t rows, int64_t k, int64_t nnz,
                                        int64_t nthreads_override, bool atparallel);

// The entry points: each is the kernel of the same name in spmm.h, kernels.h or sparse_grad.h,
// and returns 0,
// or nonzero after reporting its failure through `fail`. One whose kernel returned a tensor
// stores the array in *out.
struct ScorchKernelLibrary {
  int32_t abi_version;  // SCORCH_KERNEL_LIBRARY_ABI_VERSION
  // The digest of the sources this library was compiled from (scorch/_core/_native.py), which
  // must equal the one scorch_ops was compiled with.
  const char* source_digest;
  // Whether the library was compiled with SCORCH_TUNE_HOOKS.
  int32_t tune_hooks;
  // Installs scorch_ops' services; called once, before any entry point.
  void (*install_services)(const ScorchKernelServices* services);
  // The address omp_get_thread_num resolves to in this library, for scorch_ops to check that
  // both use one OpenMP runtime.
  void* (*openmp_symbol)(void);

  // scorch_flags (scorch_policy.h): the process-wide overrides, held here.
  int32_t (*flag_atparallel)(void);
  int32_t (*flag_neon_regtile)(void);
  void (*set_flag_atparallel)(int32_t value);
  void (*set_flag_neon_regtile)(int32_t value);

  // The per-worker accounting of SCORCH_TUNE_HOOKS builds (spmm.h), or null without them.
  const ScorchSpmmWStat* (*spmm_wstat)(void);
  const double* (*spmm_wstat_wall)(void);
  void (*spmm_wstat_reset)(void);

  // scorch_spmm_chunk: the rows per work-stealing chunk the SpMM uses.
  int32_t (*spmm_chunk)(long rows, long nnz, long k, int nthreads);

  // spmm_csr_float_v2_core and spmm_csr_double_v2_core.
  int32_t (*spmm_csr_float_v2)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                               const int* A1_crd, const float* A_val, int B1_size,
                               const float* B_val, int tile_size, int nthreads_override,
                               bool atparallel, const ScorchWideRows* wide_rows,
                               ScorchKernelLibraryArray* out);
  int32_t (*spmm_csr_double_v2)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                const int* A1_crd, const double* A_val, int B1_size,
                                const double* B_val, int tile_size, int nthreads_override,
                                bool atparallel, const ScorchWideRows* wide_rows,
                                ScorchKernelLibraryArray* out);
  // spmm_csr_float_v2_gathered_core and spmm_csr_double_v2_gathered_core.
  int32_t (*spmm_csr_float_v2_gathered)(int C0_size, int C1_size, int A0_size,
                                        const int* A1_pos, const int* A1_crd, float* A_val,
                                        int B1_size, const float* B_val, int tile_size,
                                        int nthreads_override, bool atparallel,
                                        const ScorchGatherCall<float>* g,
                                        ScorchKernelLibraryArray* out);
  int32_t (*spmm_csr_double_v2_gathered)(int C0_size, int C1_size, int A0_size,
                                         const int* A1_pos, const int* A1_crd, double* A_val,
                                         int B1_size, const double* B_val, int tile_size,
                                         int nthreads_override, bool atparallel,
                                         const ScorchGatherCall<double>* g,
                                         ScorchKernelLibraryArray* out);
  // spmm_csr_float_v2_panel_core and spmm_csr_double_v2_panel_core: rows [0, C0_size) of the
  // product written to `out`.
  int32_t (*spmm_csr_float_v2_panel)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                     const int* A1_crd, const float* A_val, int B1_size,
                                     const float* B_val, int tile_size, int nthreads_override,
                                     bool atparallel, float* out);
  int32_t (*spmm_csr_double_v2_panel)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                      const int* A1_crd, const double* A_val, int B1_size,
                                      const double* B_val, int tile_size, int nthreads_override,
                                      bool atparallel, double* out);
  // spmm_csr_float_v2_core_int64 and spmm_csr_double_v2_core_int64: the v2 SpMM over int64
  // index arrays, read as they are.
  int32_t (*spmm_csr_float_v2_int64)(int C0_size, int C1_size, int A0_size,
                                     const int64_t* A1_pos, const int64_t* A1_crd,
                                     const float* A_val, int B1_size, const float* B_val,
                                     int tile_size, int nthreads_override, bool atparallel,
                                     ScorchKernelLibraryArray* out);
  int32_t (*spmm_csr_double_v2_int64)(int C0_size, int C1_size, int A0_size,
                                      const int64_t* A1_pos, const int64_t* A1_crd,
                                      const double* A_val, int B1_size, const double* B_val,
                                      int tile_size, int nthreads_override, bool atparallel,
                                      ScorchKernelLibraryArray* out);
  // spmm_csr_typed_core<T>, the reference kernel, for float, double, int32 and int64.
  int32_t (*spmm_csr_typed_float)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                  const int* A1_crd, const float* A_val, int B1_size,
                                  const float* B_val, int tile_size,
                                  ScorchKernelLibraryArray* out);
  int32_t (*spmm_csr_typed_double)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                   const int* A1_crd, const double* A_val, int B1_size,
                                   const double* B_val, int tile_size,
                                   ScorchKernelLibraryArray* out);
  int32_t (*spmm_csr_typed_int32)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                  const int* A1_crd, const int32_t* A_val, int B1_size,
                                  const int32_t* B_val, int tile_size,
                                  ScorchKernelLibraryArray* out);
  int32_t (*spmm_csr_typed_int64)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                  const int* A1_crd, const int64_t* A_val, int B1_size,
                                  const int64_t* B_val, int tile_size,
                                  ScorchKernelLibraryArray* out);
  // spmm_csr_bias_act_core<float, false> and <float, true>.
  int32_t (*spmm_csr_bias_float)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                 const int* A1_crd, const float* A_val, int B1_size,
                                 const float* B_val, const float* bias_val,
                                 ScorchKernelLibraryArray* out);
  int32_t (*spmm_csr_bias_relu_float)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                      const int* A1_crd, const float* A_val, int B1_size,
                                      const float* B_val, const float* bias_val,
                                      ScorchKernelLibraryArray* out);
  // spmm_coo_float_core.
  int32_t (*spmm_coo_float)(int C0_size, int C1_size, const int* A0_crd, const int* A1_crd,
                            int64_t A0_nnz, const float* A_val, int B1_size, const float* B_val,
                            ScorchKernelLibraryArray* out);
  // spmm_csr_float_tilej_core and spmm_csr_float_tileijk_core.
  int32_t (*spmm_csr_float_tilej)(int C0_size, int C1_size, int A0_size, const int* A1_pos,
                                  const int* A1_crd, const float* A_val, int J, int N,
                                  const float* B_val, int Jc, int nthreads_override,
                                  ScorchKernelLibraryArray* out);
  int32_t (*spmm_csr_float_tileijk)(int C0_size, int N, int A0_size, const int* A1_pos,
                                    const int* A1_crd, const float* A_val, int J,
                                    const float* B_val, int Nc, int Jc, int nthreads_override,
                                    ScorchKernelLibraryArray* out);
  // spmm_csr_linear_fused_float_core.
  int32_t (*spmm_csr_linear_fused_float)(int C0_size, int C1_size, int A0_size,
                                         const int* A1_pos, const int* A1_crd,
                                         const float* A_val, int B1_size, const float* B_val,
                                         const float* bias_val, int act, int tile_size,
                                         int nthreads_override, bool atparallel,
                                         ScorchKernelLibraryArray* out);
  // scorch_transpose_2d_float_core, scorch_sparse_softmax_csr_float_core and
  // scorch_sparse_attention_csr_float_core, into the caller's output.
  int32_t (*transpose_2d_float)(const float* S, float* D, int64_t R, int64_t C,
                                int nthreads_override);
  int32_t (*sparse_softmax_csr_float)(const int64_t* rp, const float* v, float* o,
                                      int64_t nrows, double scale, int nthreads_override);
  int32_t (*sparse_attention_csr_float)(const int64_t* rp, const int64_t* cp, const float* Qp,
                                        const float* Kp, const float* Vp, float* Op, int64_t S,
                                        int64_t H, int64_t D, double scale,
                                        int nthreads_override);
  // scorch_sparse_softmax_csr_float_backward_core, into the caller's dv.
  int32_t (*sparse_softmax_csr_float_backward)(const int32_t* rp, const float* y, const float* g,
                                               float* dv, int64_t nrows, double scale,
                                               int nthreads_override);
  // scorch_sparse_attention_forward_impl<float> and <double>: the output into Op and, when Lp
  // is not null, each row's log-sum-exp into Lp.
  int32_t (*sparse_attention_forward_float)(const int32_t* rp, const int32_t* cp, int64_t S,
                                            int64_t H, int64_t D, const float* Qp,
                                            const float* Kp, const float* Vp, float scale,
                                            float* Op, float* Lp, int nthreads_override);
  int32_t (*sparse_attention_forward_double)(const int32_t* rp, const int32_t* cp, int64_t S,
                                             int64_t H, int64_t D, const double* Qp,
                                             const double* Kp, const double* Vp, double scale,
                                             double* Op, double* Lp, int nthreads_override);
  // scorch_sparse_attention_backward_impl<float> and <double>: dQ, dK and dV into the caller's
  // dQp, dKp and dVp, each null when that gradient is not wanted.
  int32_t (*sparse_attention_backward_float)(const int32_t* rp, const int32_t* cp, int64_t S,
                                             int64_t H, int64_t D, const float* Qp,
                                             const float* Kp, const float* Vp, const float* Op,
                                             const float* dOp, const float* Lp, float scale,
                                             float* dQp, float* dKp, float* dVp,
                                             int nthreads_override);
  int32_t (*sparse_attention_backward_double)(const int32_t* rp, const int32_t* cp, int64_t S,
                                              int64_t H, int64_t D, const double* Qp,
                                              const double* Kp, const double* Vp,
                                              const double* Op, const double* dOp,
                                              const double* Lp, double scale, double* dQp,
                                              double* dKp, double* dVp, int nthreads_override);
  // kernels.h's typed families (see the aliases above).
  ScorchSpmvCsrEntry<float> spmv_csr_float;
  ScorchSpmvCsrEntry<double> spmv_csr_double;
  ScorchSpmvCsrEntry<int32_t> spmv_csr_int32;
  ScorchSpmvCsrEntry<int64_t> spmv_csr_int64;
  ScorchSpgemmCsrEntry<float, int32_t> spmspm_csr_float_i32;
  ScorchSpgemmCsrEntry<float, int64_t> spmspm_csr_float_i64;
  ScorchSpgemmCsrEntry<double, int32_t> spmspm_csr_double_i32;
  ScorchSpgemmCsrEntry<double, int64_t> spmspm_csr_double_i64;
  ScorchSpgemmCsrEntry<int32_t, int32_t> spmspm_csr_int32_i32;
  ScorchSpgemmCsrEntry<int32_t, int64_t> spmspm_csr_int32_i64;
  ScorchSpgemmCsrEntry<int64_t, int32_t> spmspm_csr_int64_i32;
  ScorchSpgemmCsrEntry<int64_t, int64_t> spmspm_csr_int64_i64;
  ScorchSpgemmCsrSymbolicEntry<int32_t> spmspm_csr_symbolic_i32;
  ScorchSpgemmCsrSymbolicEntry<int64_t> spmspm_csr_symbolic_i64;
  ScorchSpgemmCsrNumericEntry<float, int32_t> spmspm_csr_numeric_float_i32;
  ScorchSpgemmCsrNumericEntry<float, int64_t> spmspm_csr_numeric_float_i64;
  ScorchSpgemmCsrNumericEntry<double, int32_t> spmspm_csr_numeric_double_i32;
  ScorchSpgemmCsrNumericEntry<double, int64_t> spmspm_csr_numeric_double_i64;
  ScorchSpgemmCsrNumericEntry<int32_t, int32_t> spmspm_csr_numeric_int32_i32;
  ScorchSpgemmCsrNumericEntry<int32_t, int64_t> spmspm_csr_numeric_int32_i64;
  ScorchSpgemmCsrNumericEntry<int64_t, int32_t> spmspm_csr_numeric_int64_i32;
  ScorchSpgemmCsrNumericEntry<int64_t, int64_t> spmspm_csr_numeric_int64_i64;
  // spmspm_coo_float_opt_core: the product's row and column coordinates and values.
  int32_t (*spmspm_coo_float)(int64_t A_nnz, const int* A0_crd, const int* A1_crd,
                              const float* A_val, int64_t B_nnz, const int* B0_crd,
                              const int* B1_crd, const float* B_val, int B1_size,
                              ScorchKernelLibraryArray* rows, ScorchKernelLibraryArray* columns,
                              ScorchKernelLibraryArray* values);
  // sddmm_coo_float_core, into the caller's D_val.
  int32_t (*sddmm_coo_float)(int nnz, int K, const int* S_row, const int* S_col,
                             const float* S_val, const float* A_val, const float* B_val,
                             float* D_val);
  // sparse_grad.h's typed families (see the aliases above).
  ScorchCsrTransposeEntry<int32_t, int32_t> csr_transpose_i32_i32;
  ScorchCsrTransposeEntry<int32_t, int64_t> csr_transpose_i32_i64;
  ScorchCsrTransposeEntry<int64_t, int32_t> csr_transpose_i64_i32;
  ScorchCsrTransposeEntry<int64_t, int64_t> csr_transpose_i64_i64;
  ScorchGatherValuesEntry<float> gather_values_float;
  ScorchGatherValuesEntry<double> gather_values_double;
  ScorchGatherValuesEntry<uint16_t> gather_values_bits16;
  ScorchGatherValuesEntry<uint64_t> gather_values_bits64;
  ScorchGatherValuesEntry<ScorchBits128> gather_values_bits128;
  ScorchSddmmCsrEntry<int32_t, float> sddmm_csr_float_i32;
  ScorchSddmmCsrEntry<int64_t, float> sddmm_csr_float_i64;
  ScorchSddmmCsrEntry<int32_t, double> sddmm_csr_double_i32;
  ScorchSddmmCsrEntry<int64_t, double> sddmm_csr_double_i64;
};

// The entry points above that run a kernel, in the order they are declared. scorch_ops counts
// calls to each in its recording mode (kernel_library.cpp); add an entry here when adding one.
#define SCORCH_KERNEL_LIBRARY_KERNELS(X) \
  X(spmm_csr_float_v2)                   \
  X(spmm_csr_double_v2)                  \
  X(spmm_csr_float_v2_gathered)          \
  X(spmm_csr_double_v2_gathered)         \
  X(spmm_csr_float_v2_panel)             \
  X(spmm_csr_double_v2_panel)            \
  X(spmm_csr_float_v2_int64)             \
  X(spmm_csr_double_v2_int64)            \
  X(spmm_csr_typed_float)                \
  X(spmm_csr_typed_double)               \
  X(spmm_csr_typed_int32)                \
  X(spmm_csr_typed_int64)                \
  X(spmm_csr_bias_float)                 \
  X(spmm_csr_bias_relu_float)            \
  X(spmm_coo_float)                      \
  X(spmm_csr_float_tilej)                \
  X(spmm_csr_float_tileijk)              \
  X(spmm_csr_linear_fused_float)         \
  X(transpose_2d_float)                  \
  X(sparse_softmax_csr_float)            \
  X(sparse_attention_csr_float)          \
  X(sparse_softmax_csr_float_backward)   \
  X(sparse_attention_forward_float)      \
  X(sparse_attention_forward_double)     \
  X(sparse_attention_backward_float)     \
  X(sparse_attention_backward_double)    \
  X(spmv_csr_float)                      \
  X(spmv_csr_double)                     \
  X(spmv_csr_int32)                      \
  X(spmv_csr_int64)                      \
  X(spmspm_csr_float_i32)                \
  X(spmspm_csr_float_i64)                \
  X(spmspm_csr_double_i32)               \
  X(spmspm_csr_double_i64)               \
  X(spmspm_csr_int32_i32)                \
  X(spmspm_csr_int32_i64)                \
  X(spmspm_csr_int64_i32)                \
  X(spmspm_csr_int64_i64)                \
  X(spmspm_csr_symbolic_i32)             \
  X(spmspm_csr_symbolic_i64)             \
  X(spmspm_csr_numeric_float_i32)        \
  X(spmspm_csr_numeric_float_i64)        \
  X(spmspm_csr_numeric_double_i32)       \
  X(spmspm_csr_numeric_double_i64)       \
  X(spmspm_csr_numeric_int32_i32)        \
  X(spmspm_csr_numeric_int32_i64)        \
  X(spmspm_csr_numeric_int64_i32)        \
  X(spmspm_csr_numeric_int64_i64)        \
  X(spmspm_coo_float)                    \
  X(sddmm_coo_float)                     \
  X(csr_transpose_i32_i32)               \
  X(csr_transpose_i32_i64)               \
  X(csr_transpose_i64_i32)               \
  X(csr_transpose_i64_i64)               \
  X(gather_values_float)                 \
  X(gather_values_double)                \
  X(gather_values_bits16)                \
  X(gather_values_bits64)                \
  X(gather_values_bits128)               \
  X(sddmm_csr_float_i32)                 \
  X(sddmm_csr_float_i64)                 \
  X(sddmm_csr_double_i32)                \
  X(sddmm_csr_double_i64)

extern "C" {
typedef const ScorchKernelLibrary* (*ScorchKernelLibraryEntry)(void);
}

#endif  // SCORCH_KERNEL_LIBRARY_ABI_H
