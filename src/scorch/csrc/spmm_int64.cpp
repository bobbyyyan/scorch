// The v2 SpMM over int64 index arrays (declared in spmm.h), in a translation unit of its own: the
// kernels instantiated at an int64 index type are new functions, and here they do not add to the
// unit ops.cpp compiles, so its int32 instances are compiled exactly as before.

#define SCORCH_SPMM_KERNELS_ONLY
#include "spmm.h"

#include <vector>

torch::Tensor spmm_csr_float_v2_core_int64(int C0_size, int C1_size, int A0_size,
                                           const int64_t* SCORCH_RESTRICT A1_pos,
                                           const int64_t* SCORCH_RESTRICT A1_crd,
                                           const float* SCORCH_RESTRICT A_val, int B1_size,
                                           const float* SCORCH_RESTRICT B_val, int tile_size,
                                           int nthreads_override, bool atparallel) {
  return spmm_csr_v2_rowsplit<float>(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val, B1_size,
                                     B_val, tile_size, nthreads_override, atparallel,
                                     static_cast<const ScorchWideRows*>(nullptr));
}

// The same choice of kernel per host as spmm_csr_double_v2_core. Where that is the reference
// kernel, which reads int32 only, the arrays are narrowed for it here.
torch::Tensor spmm_csr_double_v2_core_int64(int C0_size, int C1_size, int A0_size,
                                            const int64_t* SCORCH_RESTRICT A1_pos,
                                            const int64_t* SCORCH_RESTRICT A1_crd,
                                            const double* SCORCH_RESTRICT A_val, int B1_size,
                                            const double* SCORCH_RESTRICT B_val, int tile_size,
                                            int nthreads_override, bool atparallel) {
#if (defined(__AVX2__) && defined(__FMA__)) || defined(__ARM_NEON)
  return spmm_csr_v2_rowsplit<double>(C0_size, C1_size, A0_size, A1_pos, A1_crd, A_val, B1_size,
                                      B_val, tile_size, nthreads_override, atparallel,
                                      static_cast<const ScorchWideRows*>(nullptr));
#else
  const int64_t nnz = A0_size > 0 ? A1_pos[A0_size] : 0;
  const std::vector<int> pos(A1_pos, A1_pos + (size_t)A0_size + 1);
  const std::vector<int> crd(A1_crd, A1_crd + (size_t)nnz);
  return spmm_csr_double_v2_core(C0_size, C1_size, A0_size, pos.data(), crd.data(), A_val,
                                 B1_size, B_val, tile_size, nthreads_override, atparallel,
                                 nullptr);
#endif
}
