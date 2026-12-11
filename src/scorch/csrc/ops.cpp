#include "kernel_profiling.h"
#include "header.h"

#include <limits>
#include <string>

#include "native_abi.h"
#include "spmm.h"
#include "kernels.h"
#include "plan.h"
#include "planned_matmul.h"
#include "result_builders.h"
#include "sparse_grad.h"

namespace scorch {
namespace py = pybind11;

namespace {

// A CSR x dense product with more nonzeros than an int32 offset holds, run as row panels that each
// fit (native_abi.h, abi_csr_row_panels). Each panel is validated as an ordinary call is, and its
// kernel writes its rows straight into the product's one output (ScorchPanelCall). Out of line,
// so the ordinary binding it is called from is unchanged.
template <typename scalar_t>
__attribute__((noinline)) Tensor spmm_csr_v2_panelled(
    const char* op, const std::vector<int64_t>& result_shape, const std::vector<int64_t>& A_shape,
    const std::vector<std::vector<torch::Tensor>>& A_mode_indices, const torch::Tensor& A_values,
    const std::vector<int64_t>& B_shape, std::vector<std::vector<torch::Tensor>> B_mode_indices,
    const torch::Tensor& B_values, int tile_size, int nthreads_override, bool atparallel) {
  constexpr bool single = std::is_same<scalar_t, float>::value;
  auto run = [&](const std::vector<int64_t>& panel_shape, const std::vector<int64_t>& panel_a_shape,
                 std::vector<std::vector<torch::Tensor>> panel_levels,
                 const torch::Tensor& panel_values, torch::Tensor& into) {
    scorch_native::validate_binary_inputs(
        op, scorch_native::BinaryContract::CsrDenseMatmulInt64ElementsAnyOrder,
        single ? torch::kFloat32 : torch::kFloat64, panel_shape, panel_a_shape, panel_levels,
        panel_values, B_shape, B_mode_indices, B_values);
    const int tile = scorch_native::validate_tile_size(tile_size, op, "tile_size", B_shape[1]);
    scorch_native::validate_thread_override(nthreads_override, op);
    const std::vector<int> c = scorch_native::narrow_legacy_shape(panel_shape, op, "result_shape");
    const std::vector<int> a = scorch_native::narrow_legacy_shape(panel_a_shape, op, "A_shape");
    const std::vector<int> b = scorch_native::narrow_legacy_shape(B_shape, op, "B_shape");
    const int* pos = panel_levels[1][0].data_ptr<int>();
    const int* crd = panel_levels[1][1].data_ptr<int>();
    if constexpr (single)
      spmm_csr_float_v2_panel_core(c[0], c[1], a[0], pos, crd, panel_values.data_ptr<float>(),
                                   b[1], B_values.data_ptr<float>(), tile, nthreads_override,
                                   atparallel, into.data_ptr<float>());
    else
      spmm_csr_double_v2_panel_core(c[0], c[1], a[0], pos, crd, panel_values.data_ptr<double>(),
                                    b[1], B_values.data_ptr<double>(), tile, nthreads_override,
                                    atparallel, into.data_ptr<double>());
  };
  Tensor C;
  C.storage.index.mode_indices = {{}, {}};
  C.storage.value = scorch_native::abi_csr_row_panels(op, result_shape, A_shape, A_mode_indices,
                                                      A_values, run);
  return C;
}

using BinaryKernelFn = Tensor (*)(std::vector<int>, std::vector<int>,
                                  std::vector<std::vector<torch::Tensor>>,
                                  torch::Tensor, std::vector<int>,
                                  std::vector<std::vector<torch::Tensor>>,
                                  torch::Tensor);

using BinaryKernelWithTileFn = Tensor (*)(std::vector<int>, std::vector<int>,
                                          std::vector<std::vector<torch::Tensor>>,
                                          torch::Tensor, std::vector<int>,
                                          std::vector<std::vector<torch::Tensor>>,
                                          torch::Tensor, int);

using BinaryKernelWithTwoTilesFn = Tensor (*)(
    std::vector<int>, std::vector<int>, std::vector<std::vector<torch::Tensor>>,
    torch::Tensor, std::vector<int>, std::vector<std::vector<torch::Tensor>>,
    torch::Tensor, int, int);

template <typename scalar_t>
Tensor prebuilt_spmm_csr(
    std::vector<int> result_shape, std::vector<int> A_shape,
    std::vector<std::vector<torch::Tensor>> A_mode_indices, torch::Tensor A_values,
    std::vector<int> B_shape,
    std::vector<std::vector<torch::Tensor>> B_mode_indices, torch::Tensor B_values,
    int tile_size = 32) {
  return spmm_csr_typed<scalar_t>(result_shape, A_shape, A_mode_indices, A_values,
                                  B_shape, B_mode_indices, B_values, tile_size);
}

template <typename scalar_t>
Tensor prebuilt_spmspm_csr(
    std::vector<int> result_shape, std::vector<int> A_shape,
    std::vector<std::vector<torch::Tensor>> A_mode_indices, torch::Tensor A_values,
    std::vector<int> B_shape,
    std::vector<std::vector<torch::Tensor>> B_mode_indices,
    torch::Tensor B_values) {
  return spmspm_csr<scalar_t>(result_shape, A_shape, A_mode_indices, A_values,
                              B_shape, B_mode_indices, B_values);
}

template <typename scalar_t>
Tensor prebuilt_spmv_csr(
    std::vector<int> result_shape, std::vector<int> A_shape,
    std::vector<std::vector<torch::Tensor>> A_mode_indices, torch::Tensor A_values,
    std::vector<int> B_shape,
    std::vector<std::vector<torch::Tensor>> B_mode_indices,
    torch::Tensor B_values) {
  return spmv_csr<scalar_t>(result_shape, A_shape, A_mode_indices, A_values,
                            B_shape, B_mode_indices, B_values);
}

// The drop-in SpMM's binding, spmm_csr_float_v2 and spmm_csr_double_v2: what Python calls for a CSR
// x dense product, and what the C entry point calls for a torch CSR operand's product it makes
// without a plan (spmm_csr_v2_ordinary). One template so the two paths cannot drift apart.
constexpr int kSpmmV2DefaultTile = 256;

//
// `reads_int64` (AbiReadsInt64) is how the check takes an int64 operand: Python's call is the
// first check of it (AbiInt64FirstCheck); the C entry point's has already screened it
// (abi_csr_screen_class) and passes AbiInt64AsChosen, so that both read it at the same width.
template <typename scalar_t>
Tensor spmm_csr_v2_checked(std::vector<int64_t> result_shape, std::vector<int64_t> A_shape,
                           std::vector<std::vector<torch::Tensor>> A_mode_indices,
                           torch::Tensor A_values, std::vector<int64_t> B_shape,
                           std::vector<std::vector<torch::Tensor>> B_mode_indices,
                           torch::Tensor B_values, int tile_size, int nthreads_override,
                           bool atparallel, int reads_int64) {
  constexpr bool kFloat = std::is_same<scalar_t, float>::value;
  constexpr const char* op = kFloat ? "spmm_csr_float_v2" : "spmm_csr_double_v2";
  // More nonzeros than an int32 offset holds: run as row panels that each fit
  // (native_abi.h, abi_csr_row_panels).
  if (scorch_native::abi_csr_needs_row_panels(A_mode_indices)) {
    // Each panel is validated inside, between panel kernels: the record includes that.
    scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
    return spmm_csr_v2_panelled<scalar_t>(op, result_shape, A_shape, A_mode_indices, A_values,
                                          B_shape, B_mode_indices, B_values, tile_size,
                                          nthreads_override, atparallel);
  }
  // The kernel reads int64 index arrays as they are: an int64 operand the check reads in place
  // (checked_csr_view, abi_csr_reads_wide) stays int64 in A_mode_indices and is read so below.
  scorch_native::validate_binary_inputs(
      op, scorch_native::BinaryContract::CsrDenseMatmulInt64ElementsAnyOrder,
      kFloat ? torch::kFloat32 : torch::kFloat64, result_shape, A_shape, A_mode_indices,
      A_values, B_shape, B_mode_indices, B_values, reads_int64);
  tile_size = scorch_native::validate_tile_size(tile_size, op, "tile_size", B_shape[1]);
  scorch_native::validate_thread_override(nthreads_override, op);
  const auto c_shape = scorch_native::narrow_legacy_shape(result_shape, op, "result_shape");
  const auto a_shape = scorch_native::narrow_legacy_shape(A_shape, op, "A_shape");
  const auto b_shape = scorch_native::narrow_legacy_shape(B_shape, op, "B_shape");
  scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
  if (A_mode_indices[1][0].scalar_type() == torch::kInt64) {
    const int64_t* pos = A_mode_indices[1][0].data_ptr<int64_t>();
    const int64_t* crd = A_mode_indices[1][1].data_ptr<int64_t>();
    Tensor C;
    C.storage.index.mode_indices = {{}, {}};
    if constexpr (kFloat)
      C.storage.value = spmm_csr_float_v2_core_int64(
          c_shape[0], c_shape[1], a_shape[0], pos, crd, A_values.data_ptr<float>(), b_shape[1],
          B_values.data_ptr<float>(), tile_size, nthreads_override, atparallel);
    else
      C.storage.value = spmm_csr_double_v2_core_int64(
          c_shape[0], c_shape[1], a_shape[0], pos, crd, A_values.data_ptr<double>(), b_shape[1],
          B_values.data_ptr<double>(), tile_size, nthreads_override, atparallel);
    return C;
  }
  if constexpr (kFloat)
    return spmm_csr_float_v2(c_shape, a_shape, A_mode_indices, A_values, b_shape,
                             B_mode_indices, B_values, tile_size, nthreads_override, atparallel);
  else
    return spmm_csr_double_v2(c_shape, a_shape, A_mode_indices, A_values, b_shape,
                              B_mode_indices, B_values, tile_size, nthreads_override,
                              atparallel);
}

template <typename scalar_t>
Tensor spmm_csr_v2_binding(std::vector<int64_t> result_shape, std::vector<int64_t> A_shape,
                           std::vector<std::vector<torch::Tensor>> A_mode_indices,
                           torch::Tensor A_values, std::vector<int64_t> B_shape,
                           std::vector<std::vector<torch::Tensor>> B_mode_indices,
                           torch::Tensor B_values, int tile_size, int nthreads_override,
                           bool atparallel) {
  return spmm_csr_v2_checked<scalar_t>(
      std::move(result_shape), std::move(A_shape), std::move(A_mode_indices),
      std::move(A_values), std::move(B_shape), std::move(B_mode_indices), std::move(B_values),
      tile_size, nthreads_override, atparallel, scorch_native::AbiInt64FirstCheck);
}

// A torch CSR operand's product as the C entry point makes it without a plan
// (planned_matmul_torch_ordinary): the call execute_prebuilt_binary_kernel makes for it -- the
// operand's member arrays, B flattened, the default tile, the composition hints -- and the result
// as ops.matmul returns it: the kernel's own [rows, k] product (spmm.h allocates it in that
// shape), not a view, as a plan's product is.
template <typename scalar_t>
torch::Tensor spmm_csr_v2_ordinary(const torch::Tensor& positions,
                                   const torch::Tensor& coordinates,
                                   const torch::Tensor& values, const torch::Tensor& b,
                                   int64_t rows, int64_t cols, int64_t nthreads,
                                   bool atparallel) {
  const int64_t k = b.size(1);
  Tensor c = spmm_csr_v2_checked<scalar_t>(
      {rows, k}, {rows, cols}, {{}, {positions, coordinates}}, values, {cols, k}, {{}, {}},
      b.reshape(-1), kSpmmV2DefaultTile, static_cast<int>(nthreads), atparallel,
      scorch_native::AbiInt64AsChosen);
  return std::move(c.storage.value);
}

// A CSR x CSR product of two torch operands' arrays, as the torch sparse CSR tensor the drop-in
// returns for a product whose inputs were all torch tensors (result_builders.h): what ops.matmul
// calls for it, and what the C entry point calls for the same product without a plan
// (planned_matmul_torch_spgemm) -- one function, so the two cannot drift apart.
//
// Validated under the legacy prebuilt_spmspm_csr_<dtype> binding's name, so a refusal reads the
// same from every route, and narrowed as it narrows (int64 index arrays to the memoized int32
// copies the kernel reads). Unlike that binding it checks spans and bounds only, not the order of
// a row's coordinates (checked_csr_view with require_sorted false): spmspm_csr_core sums a row's
// entries wherever they sit and however often a coordinate repeats, and writes its result sorted
// and distinct, so an operand torch itself produced unsorted -- torch.sparse.mm's own CSR x CSR
// result -- is read as it is, with no sorted copy (section 8 of the SpGEMM design note). The
// legacy binding keeps its strict check: STensor operands reach it, and nothing here changes it.
// `int64_indices` picks the result's index type, which the kernel writes directly.
template <typename scalar_t>
torch::Tensor spgemm_csr_torch_result_typed(
    const torch::Tensor& a_positions, const torch::Tensor& a_coordinates,
    const torch::Tensor& a_values, const torch::Tensor& b_positions,
    const torch::Tensor& b_coordinates, const torch::Tensor& b_values, int64_t rows,
    int64_t inner, int64_t cols, bool int64_indices) {
  static const std::string op =
      std::string("prebuilt_spmspm_csr_") + scorch_dtype_suffix<scalar_t>();
  std::vector<std::vector<torch::Tensor>> a_levels = {{}, {a_positions, a_coordinates}};
  std::vector<std::vector<torch::Tensor>> b_levels = {{}, {b_positions, b_coordinates}};
  const std::vector<int64_t> a_shape = {rows, inner};
  const std::vector<int64_t> b_shape = {inner, cols};
  const auto a = scorch_native::checked_csr_view(a_shape, a_levels, a_values,
                                                 scorch_torch_dtype<scalar_t>(), op.c_str(), "A",
                                                 /*require_sorted=*/false);
  const auto b = scorch_native::checked_csr_view(b_shape, b_levels, b_values,
                                                 scorch_torch_dtype<scalar_t>(), op.c_str(), "B",
                                                 /*require_sorted=*/false);
  // Both extents are `inner`, so this cannot fail today. It refuses by code, as every
  // prebuilt entry's contraction check does, so no exit of this function is uncoded.
  if (C10_UNLIKELY_OR_CONST(!(a.shape[1] == b.shape[0]))) {
    scorch_native::refuse_contraction_mismatch(op.c_str(), a.shape[1], b.shape[0]);
  }
  // The kernel indexes rows, the inner extent and columns with int, as every prebuilt kernel does.
  const auto e = scorch_native::narrow_legacy_shape(std::vector<int64_t>{rows, inner, cols},
                                                    op.c_str(), "extents");
  scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op.c_str());
  const SpgemmCsrArrays product =
      int64_indices
          ? spmspm_csr_core<scalar_t, int64_t>(e[0], a.pos, a.crd, a_values.data_ptr<scalar_t>(),
                                               e[1], b.pos, b.crd, b_values.data_ptr<scalar_t>(),
                                               e[2])
          : spmspm_csr_core<scalar_t, int32_t>(e[0], a.pos, a.crd, a_values.data_ptr<scalar_t>(),
                                               e[1], b.pos, b.crd, b_values.data_ptr<scalar_t>(),
                                               e[2]);
  return scorch_native::csr_result_as_torch(product.positions, product.coordinates,
                                            product.values, rows, cols);
}

// The same at whichever of the prebuilt kernel's dtypes the values have. Anything else is refused
// as the legacy bindings refuse a dtype they do not take (check_tensor_common); no scorch route
// reaches that, since ops.py and the C entry call this only at a dtype the registry resolves to
// prebuilt_spmspm_csr_<dtype>.
torch::Tensor spgemm_csr_torch_result(const torch::Tensor& a_positions,
                                      const torch::Tensor& a_coordinates,
                                      const torch::Tensor& a_values,
                                      const torch::Tensor& b_positions,
                                      const torch::Tensor& b_coordinates,
                                      const torch::Tensor& b_values, int64_t rows, int64_t inner,
                                      int64_t cols, bool int64_indices) {
  switch (a_values.scalar_type()) {
    case torch::kFloat32:
      return spgemm_csr_torch_result_typed<float>(a_positions, a_coordinates, a_values,
                                                  b_positions, b_coordinates, b_values, rows,
                                                  inner, cols, int64_indices);
    case torch::kFloat64:
      return spgemm_csr_torch_result_typed<double>(a_positions, a_coordinates, a_values,
                                                   b_positions, b_coordinates, b_values, rows,
                                                   inner, cols, int64_indices);
    case torch::kInt32:
      return spgemm_csr_torch_result_typed<int32_t>(a_positions, a_coordinates, a_values,
                                                    b_positions, b_coordinates, b_values, rows,
                                                    inner, cols, int64_indices);
    case torch::kInt64:
      return spgemm_csr_torch_result_typed<int64_t>(a_positions, a_coordinates, a_values,
                                                    b_positions, b_coordinates, b_values, rows,
                                                    inner, cols, int64_indices);
    default:
      TORCH_CHECK(false, "spgemm_csr_torch_result: no prebuilt CSR x CSR kernel takes values of "
                  "dtype ", a_values.scalar_type());
  }
}

// The two phases of the same product (kernels.h, spmspm_csr_symbolic and spmspm_csr_numeric),
// bound for the numeric-only kernel's tests and grid; a plan that keeps the structure calls the
// kernels from C. A and B are checked as spgemm_csr_torch_result checks them (order-free); C's
// structure, given to the numeric phase, is checked for spans, bounds and strictly increasing
// rows (memoized, so a repeated structure is not scanned again), which keeps every access in
// bounds -- whether it is the structure of this A and B is the caller's to know.
struct SpgemmOperands {
  scorch_native::CsrInputView a, b;
  std::vector<int> extents;  // rows, inner, cols, narrowed to int as the kernels take them
};

inline SpgemmOperands spgemm_checked_operands(
    const char* op, torch::ScalarType dtype, const torch::Tensor& a_positions,
    const torch::Tensor& a_coordinates, const torch::Tensor& a_values,
    const torch::Tensor& b_positions, const torch::Tensor& b_coordinates,
    const torch::Tensor& b_values, int64_t rows, int64_t inner, int64_t cols) {
  std::vector<std::vector<torch::Tensor>> a_levels = {{}, {a_positions, a_coordinates}};
  std::vector<std::vector<torch::Tensor>> b_levels = {{}, {b_positions, b_coordinates}};
  const std::vector<int64_t> a_shape = {rows, inner};
  const std::vector<int64_t> b_shape = {inner, cols};
  auto a = scorch_native::checked_csr_view(a_shape, a_levels, a_values, dtype, op, "A",
                                           /*require_sorted=*/false);
  auto b = scorch_native::checked_csr_view(b_shape, b_levels, b_values, dtype, op, "B",
                                           /*require_sorted=*/false);
  auto extents = scorch_native::narrow_legacy_shape(std::vector<int64_t>{rows, inner, cols}, op,
                                                    "extents");
  return {std::move(a), std::move(b), std::move(extents)};
}

std::tuple<torch::Tensor, torch::Tensor> spgemm_csr_symbolic(
    const torch::Tensor& a_positions, const torch::Tensor& a_coordinates,
    const torch::Tensor& a_values, const torch::Tensor& b_positions,
    const torch::Tensor& b_coordinates, const torch::Tensor& b_values, int64_t rows,
    int64_t inner, int64_t cols, bool int64_indices) {
  const auto o = spgemm_checked_operands("spgemm_csr_symbolic", a_values.scalar_type(),
                                         a_positions, a_coordinates, a_values, b_positions,
                                         b_coordinates, b_values, rows, inner, cols);
  TORCH_CHECK(b_values.scalar_type() == a_values.scalar_type(),
              "spgemm_csr_symbolic: A and B values differ in dtype");
  const auto& e = o.extents;
  scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, "spgemm_csr_symbolic");
  const SpgemmCsrStructure c =
      int64_indices
          ? spmspm_csr_symbolic<int64_t>(e[0], o.a.pos, o.a.crd, e[1], o.b.pos, o.b.crd, e[2])
          : spmspm_csr_symbolic<int32_t>(e[0], o.a.pos, o.a.crd, e[1], o.b.pos, o.b.crd, e[2]);
  return {c.positions, c.coordinates};
}

template <typename scalar_t, typename index_t>
torch::Tensor spgemm_csr_numeric_typed(const SpgemmOperands& o, const torch::Tensor& c_positions,
                                       const torch::Tensor& c_coordinates) {
  scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, "spgemm_csr_numeric");
  torch::Tensor values = torch::empty({c_coordinates.numel()},
                                      c_coordinates.options().dtype(scorch_torch_dtype<scalar_t>()));
  const auto& e = o.extents;
  spmspm_csr_numeric<scalar_t, index_t>(
      e[0], o.a.pos, o.a.crd, o.a.values.data_ptr<scalar_t>(), e[1], o.b.pos, o.b.crd,
      o.b.values.data_ptr<scalar_t>(), e[2], c_positions.data_ptr<index_t>(),
      c_coordinates.data_ptr<index_t>(), values.data_ptr<scalar_t>());
  return values;
}

torch::Tensor spgemm_csr_numeric(const torch::Tensor& a_positions,
                                 const torch::Tensor& a_coordinates,
                                 const torch::Tensor& a_values,
                                 const torch::Tensor& b_positions,
                                 const torch::Tensor& b_coordinates,
                                 const torch::Tensor& b_values,
                                 const torch::Tensor& c_positions,
                                 const torch::Tensor& c_coordinates, int64_t rows, int64_t inner,
                                 int64_t cols) {
  constexpr const char* op = "spgemm_csr_numeric";
  const torch::ScalarType dtype = a_values.scalar_type();
  TORCH_CHECK(b_values.scalar_type() == dtype, op, ": A and B values differ in dtype");
  const auto o = spgemm_checked_operands(op, dtype, a_positions, a_coordinates, a_values,
                                         b_positions, b_coordinates, b_values, rows, inner, cols);
  // C's structure: one index dtype, contiguous, rows + 1 positions, sorted distinct rows within
  // [0, cols). Checked through a copy of the level vector, so the kernel reads C's own arrays at
  // their own index type.
  const torch::ScalarType index = c_positions.scalar_type();
  TORCH_CHECK((index == torch::kInt32 || index == torch::kInt64) &&
                  c_coordinates.scalar_type() == index && c_positions.is_contiguous() &&
                  c_coordinates.is_contiguous() && c_positions.dim() == 1 &&
                  c_coordinates.dim() == 1 && c_positions.device().is_cpu() &&
                  c_coordinates.device().is_cpu(),
              op, ": C's positions and coordinates must be contiguous 1-D CPU int32 or int64 "
              "arrays of one dtype");
  {
    std::vector<std::vector<torch::Tensor>> c_levels = {{}, {c_positions, c_coordinates}};
    const torch::Tensor shape_only =
        torch::empty({c_coordinates.numel()}, c_coordinates.options().dtype(dtype));
    scorch_native::checked_csr_view(std::vector<int64_t>{rows, cols}, c_levels, shape_only, dtype,
                                    op, "C", /*require_sorted=*/true);
  }
  switch (dtype) {
#define SCORCH_SPGEMM_NUMERIC_CASE(kind, scalar)                                          \
  case torch::kind:                                                                       \
    return index == torch::kInt64                                                         \
               ? spgemm_csr_numeric_typed<scalar, int64_t>(o, c_positions, c_coordinates) \
               : spgemm_csr_numeric_typed<scalar, int32_t>(o, c_positions, c_coordinates);
    SCORCH_SPGEMM_NUMERIC_CASE(kFloat32, float)
    SCORCH_SPGEMM_NUMERIC_CASE(kFloat64, double)
    SCORCH_SPGEMM_NUMERIC_CASE(kInt32, int32_t)
    SCORCH_SPGEMM_NUMERIC_CASE(kInt64, int64_t)
#undef SCORCH_SPGEMM_NUMERIC_CASE
    default:
      TORCH_CHECK(false, op, ": no CSR x CSR kernel takes values of dtype ", dtype);
  }
}

// The numeric phase's product as the torch sparse CSR tensor spgemm_csr_torch_result returns for
// the same pair: what a plan holding C's structure returns on each call, built in C as the plan
// will build it, so the grid times it against the two-phase function on equal terms. Each result
// gets its own copy of C's row pointers and column indices unless `copy_indices` is false; sharing
// them makes every result alias the others and the plan (a write to one result's col_indices()
// changes them all), so the shared form is measured and reported, never returned by scorch.
torch::Tensor spgemm_csr_numeric_result(
    const torch::Tensor& a_positions, const torch::Tensor& a_coordinates,
    const torch::Tensor& a_values, const torch::Tensor& b_positions,
    const torch::Tensor& b_coordinates, const torch::Tensor& b_values,
    const torch::Tensor& c_positions, const torch::Tensor& c_coordinates, int64_t rows,
    int64_t inner, int64_t cols, bool copy_indices) {
  torch::Tensor values = spgemm_csr_numeric(a_positions, a_coordinates, a_values, b_positions,
                                            b_coordinates, b_values, c_positions, c_coordinates,
                                            rows, inner, cols);
  return scorch_native::csr_result_as_torch(
      copy_indices ? c_positions.clone() : c_positions,
      copy_indices ? c_coordinates.clone() : c_coordinates, values, rows, cols);
}

void bind_binary_kernel(py::module_& m, const char* name, BinaryKernelFn fn,
                        const char* doc,
                        scorch_native::BinaryContract contract,
                        torch::ScalarType dtype) {
  m.def(name,
        [fn, label = std::string(name), contract, dtype](
            std::vector<int64_t> result_shape, std::vector<int64_t> A_shape,
            std::vector<std::vector<torch::Tensor>> A_mode_indices,
            torch::Tensor A_values, std::vector<int64_t> B_shape,
            std::vector<std::vector<torch::Tensor>> B_mode_indices,
            torch::Tensor B_values) {
          // The kernel's name, owned by this function object: `name` may point into a
          // temporary of the caller's (bind_typed_prebuilt_kernels builds its names).
          const char* const op = label.c_str();
          scorch_native::validate_binary_inputs(
              op, contract, dtype, result_shape, A_shape, A_mode_indices,
              A_values, B_shape, B_mode_indices, B_values);
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return fn(
              scorch_native::narrow_legacy_shape(result_shape, op,
                                                  "result_shape"),
              scorch_native::narrow_legacy_shape(A_shape, op, "A_shape"),
              A_mode_indices, A_values,
              scorch_native::narrow_legacy_shape(B_shape, op, "B_shape"),
              B_mode_indices, B_values);
        },
        doc, py::arg("result_shape"), py::arg("A_shape"),
        py::arg("A_mode_indices"), py::arg("A_values"), py::arg("B_shape"),
        py::arg("B_mode_indices"), py::arg("B_values"));
}

void bind_binary_kernel_with_tile(py::module_& m, const char* name,
                                  BinaryKernelWithTileFn fn, const char* doc,
                                  int default_tile,
                                  scorch_native::BinaryContract contract,
                                  torch::ScalarType dtype) {
  m.def(name,
        [fn, label = std::string(name), contract, dtype](
            std::vector<int64_t> result_shape, std::vector<int64_t> A_shape,
            std::vector<std::vector<torch::Tensor>> A_mode_indices,
            torch::Tensor A_values, std::vector<int64_t> B_shape,
            std::vector<std::vector<torch::Tensor>> B_mode_indices,
            torch::Tensor B_values, int tile_size) {
          // The kernel's name, owned by this function object: `name` may point into a
          // temporary of the caller's (bind_typed_prebuilt_kernels builds its names).
          const char* const op = label.c_str();
          scorch_native::validate_binary_inputs(
              op, contract, dtype, result_shape, A_shape, A_mode_indices,
              A_values, B_shape, B_mode_indices, B_values);
          tile_size = scorch_native::validate_tile_size(
              tile_size, op, "tile_size", B_shape[1]);
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return fn(
              scorch_native::narrow_legacy_shape(result_shape, op,
                                                  "result_shape"),
              scorch_native::narrow_legacy_shape(A_shape, op, "A_shape"),
              A_mode_indices, A_values,
              scorch_native::narrow_legacy_shape(B_shape, op, "B_shape"),
              B_mode_indices, B_values, tile_size);
        },
        doc, py::arg("result_shape"), py::arg("A_shape"),
        py::arg("A_mode_indices"), py::arg("A_values"), py::arg("B_shape"),
        py::arg("B_mode_indices"), py::arg("B_values"),
        py::arg("tile_size") = default_tile);
}

void bind_binary_kernel_with_two_tiles(py::module_& m, const char* name,
                                       BinaryKernelWithTwoTilesFn fn,
                                       const char* doc, int default_i_tile,
                                       int default_k_tile,
                                       scorch_native::BinaryContract contract,
                                       torch::ScalarType dtype) {
  m.def(name,
        [fn, label = std::string(name), contract, dtype](
            std::vector<int64_t> result_shape, std::vector<int64_t> A_shape,
            std::vector<std::vector<torch::Tensor>> A_mode_indices,
            torch::Tensor A_values, std::vector<int64_t> B_shape,
            std::vector<std::vector<torch::Tensor>> B_mode_indices,
            torch::Tensor B_values, int i_tile_size, int k_tile_size) {
          // The kernel's name, owned by this function object: `name` may point into a
          // temporary of the caller's (bind_typed_prebuilt_kernels builds its names).
          const char* const op = label.c_str();
          scorch_native::validate_binary_inputs(
              op, contract, dtype, result_shape, A_shape, A_mode_indices,
              A_values, B_shape, B_mode_indices, B_values);
          i_tile_size = scorch_native::validate_tile_size(
              i_tile_size, op, "i_tile_size", A_shape[0]);
          k_tile_size = scorch_native::validate_tile_size(
              k_tile_size, op, "k_tile_size", B_shape[1]);
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return fn(
              scorch_native::narrow_legacy_shape(result_shape, op,
                                                  "result_shape"),
              scorch_native::narrow_legacy_shape(A_shape, op, "A_shape"),
              A_mode_indices, A_values,
              scorch_native::narrow_legacy_shape(B_shape, op, "B_shape"),
              B_mode_indices, B_values, i_tile_size, k_tile_size);
        },
        doc, py::arg("result_shape"), py::arg("A_shape"),
        py::arg("A_mode_indices"), py::arg("A_values"), py::arg("B_shape"),
        py::arg("B_mode_indices"), py::arg("B_values"),
        py::arg("i_tile_size") = default_i_tile,
        py::arg("k_tile_size") = default_k_tile);
}

template <typename scalar_t>
void bind_typed_prebuilt_kernels(py::module_& m) {
  const std::string suffix = scorch_dtype_suffix<scalar_t>();
  const std::string spmm_name = "prebuilt_spmm_csr_" + suffix;
  const std::string spmspm_name = "prebuilt_spmspm_csr_" + suffix;
  const std::string spmv_name = "prebuilt_spmv_csr_" + suffix;

  // The typed SpMM and SpMV sum each row's entries wherever they sit (spmm_csr_typed_core,
  // scorch_spmv_row), so they take a row in any order that holds each column once.
  bind_binary_kernel_with_tile(m, spmm_name.c_str(), &prebuilt_spmm_csr<scalar_t>,
                               "Typed prebuilt SpMM kernel (CSR x dense)", 32,
                               scorch_native::BinaryContract::CsrDenseMatmulAnyOrder,
                               scorch_torch_dtype<scalar_t>());
  bind_binary_kernel(m, spmspm_name.c_str(), &prebuilt_spmspm_csr<scalar_t>,
                     "Typed prebuilt SpGEMM kernel (CSR x CSR)",
                     scorch_native::BinaryContract::CsrCsrMatmul,
                     scorch_torch_dtype<scalar_t>());
  bind_binary_kernel(m, spmv_name.c_str(), &prebuilt_spmv_csr<scalar_t>,
                     "Typed prebuilt SpMV kernel (CSR x dense vector)",
                     scorch_native::BinaryContract::CsrDenseMatvecAnyOrder,
                     scorch_torch_dtype<scalar_t>());
}

void bind_prebuilt_kernel_family(py::module_& m) {
  bind_typed_prebuilt_kernels<float>(m);
  bind_typed_prebuilt_kernels<double>(m);
  bind_typed_prebuilt_kernels<int32_t>(m);
  bind_typed_prebuilt_kernels<int64_t>(m);

  // Legacy aliases retained for compatibility.
  bind_binary_kernel_with_tile(m, "spmm_csr_float", &spmm_csr_float,
                               "Sparse matrix multiplication (CSR)", 32,
                               scorch_native::BinaryContract::CsrDenseMatmul,
                               torch::kFloat32);
  bind_binary_kernel_with_tile(m, "spmm_csr_double", &spmm_csr_double,
                               "Sparse matrix multiplication (CSR, float64)",
                               32,
                               scorch_native::BinaryContract::CsrDenseMatmul,
                               torch::kFloat64);
  bind_binary_kernel(m, "spmspm_csr_float", &spmspm_csr<float>,
                     "Sparse matrix-sparse matrix multiplication (CSR)",
                     scorch_native::BinaryContract::CsrCsrMatmul,
                     torch::kFloat32);
}

void bind_experimental_spmm_variants(py::module_& m) {
  bind_binary_kernel_with_two_tiles(
      m, "spmm_csr_float_tiled_i_k", &spmm_csr_float_tiled_i_k,
      "Sparse matrix multiplication with i and k tiling (CSR)", 16, 32,
      scorch_native::BinaryContract::CsrDenseMatmul, torch::kFloat32);
  bind_binary_kernel_with_tile(
      m, "spmm_csr_float_optimized", &spmm_csr_float_optimized,
      "Optimized sparse matrix multiplication (CSR)", 128,
      scorch_native::BinaryContract::CsrDenseMatmul, torch::kFloat32);
  bind_binary_kernel_with_tile(
      m, "spmm_csr_float_turbo", &spmm_csr_float_turbo,
      "Turbo-optimized sparse matrix multiplication (CSR)", 128,
      scorch_native::BinaryContract::CsrDenseMatmul, torch::kFloat32);
  bind_binary_kernel_with_tile(
      m, "spmm_csr_float_ultra", &spmm_csr_float_ultra,
      "Ultra-optimized sparse matrix multiplication (CSR)", 256,
      scorch_native::BinaryContract::CsrDenseMatmul, torch::kFloat32);
  bind_binary_kernel_with_tile(
      m, "spmm_csr_float_apex", &spmm_csr_float_apex,
      "Apex-optimized sparse matrix multiplication (CSR)", 256,
      scorch_native::BinaryContract::CsrDenseMatmul, torch::kFloat32);

  bind_binary_kernel(m, "spmm_csr_float_untiled", &spmm_csr_float_untiled,
                     "Sparse matrix multiplication (CSR) (untiled)",
                     scorch_native::BinaryContract::CsrDenseMatmul,
                     torch::kFloat32);
  bind_binary_kernel(m, "spmm_coo_float", &spmm_coo_float,
                     "Sparse matrix multiplication (COO)",
                     scorch_native::BinaryContract::CooDenseMatmul,
                     torch::kFloat32);
  bind_binary_kernel(m, "spmspm_coo_float", &spmspm_coo_float_opt,
                     "Sparse matrix-sparse matrix multiplication (COO)",
                     scorch_native::BinaryContract::CooCooMatmul,
                     torch::kFloat32);

  // Novel SpMM variants
  bind_binary_kernel(m, "spmm_csr_float_direct", &spmm_csr_float_direct,
                     "Direct-to-C accumulation SpMM (no workspace)",
                     scorch_native::BinaryContract::CsrDenseMatmul,
                     torch::kFloat32);
  bind_binary_kernel(m, "spmm_csr_float_neon", &spmm_csr_float_neon,
                     "Explicit ARM NEON vectorized SpMM",
                     scorch_native::BinaryContract::CsrDenseMatmul,
                     torch::kFloat32);
  bind_binary_kernel(m, "spmm_csr_float_row_panel", &spmm_csr_float_row_panel,
                     "Multi-row panel SpMM with B-row reuse",
                     scorch_native::BinaryContract::CsrDenseMatmul,
                     torch::kFloat32);
  bind_binary_kernel(m, "spmm_csr_float_k_parallel", &spmm_csr_float_k_parallel,
                     "K-parallel SpMM with direct output",
                     scorch_native::BinaryContract::CsrDenseMatmul,
                     torch::kFloat32);
  bind_binary_kernel(m, "spmm_csr_float_sorted_rows", &spmm_csr_float_sorted_rows,
                     "Row-sorted SpMM with density-specific code paths",
                     scorch_native::BinaryContract::CsrDenseMatmul,
                     torch::kFloat32);
  bind_binary_kernel(m, "spmm_csr_float_neon2", &spmm_csr_float_neon2,
                     "NEON 2-NNZ unroll with deep prefetch",
                     scorch_native::BinaryContract::CsrDenseMatmul,
                     torch::kFloat32);
  bind_binary_kernel(m, "spmm_csr_float_neon4", &spmm_csr_float_neon4,
                     "NEON 4-NNZ unroll with deep prefetch",
                     scorch_native::BinaryContract::CsrDenseMatmul,
                     torch::kFloat32);
  bind_binary_kernel(m, "spmm_csr_float_tiled_neon", &spmm_csr_float_tiled_neon,
                     "Large-tile NEON (128) with direct accumulation",
                     scorch_native::BinaryContract::CsrDenseMatmul,
                     torch::kFloat32);
  // Bound explicitly (not via bind_binary_kernel_with_tile) because v2 carries two
  // extra optional composition hints the drop-in matmul dispatch passes: the host
  // thread count (nthreads_override, avoids host<->kernel team reshape) and
  // atparallel (launch the workers on torch's intra-op pool so the SpMM shares one
  // warm team with the torch epilogue in a pipeline).
  m.def("spmm_csr_float_v2", &spmm_csr_v2_binding<float>, "Workspace + 2-nnz ILP + k-tiling SpMM",
        py::arg("result_shape"), py::arg("A_shape"), py::arg("A_mode_indices"),
        py::arg("A_values"), py::arg("B_shape"), py::arg("B_mode_indices"),
        py::arg("B_values"), py::arg("tile_size") = kSpmmV2DefaultTile,
        py::arg("nthreads_override") = -1, py::arg("atparallel") = false);
  // float64 CSR x dense through spmm_csr_double_v2_core, which is the float32 v2
  // kernel at double where AVX2 makes that worth doing and the reference kernel
  // where it does not -- see the long note at that function. Bound explicitly for
  // the same reason v2 is: it takes the composition hints. The float64 route
  // resolves this instead of spmm_csr_double, which stays as the reference kernel
  // the tests compare against.
  m.def("spmm_csr_double_v2", &spmm_csr_v2_binding<double>,
        "float64 CSR x dense: the float32 v2 kernel at double on AVX2, the "
        "reference kernel elsewhere",
        py::arg("result_shape"), py::arg("A_shape"), py::arg("A_mode_indices"),
        py::arg("A_values"), py::arg("B_shape"), py::arg("B_mode_indices"),
        py::arg("B_values"), py::arg("tile_size") = kSpmmV2DefaultTile,
        py::arg("nthreads_override") = -1, py::arg("atparallel") = false);
  // Column-panel ("tile-j") SpMM for the high-degree operand-over-LLC thrash
  // regime (reddit/products-class). Reached only when the adaptive tiling selector
  // (scorch._core.tiling / ops.matmul) fires; v2 serves every other shape. Jc = panel
  // width in contraction columns (~C/(4N)); Jc<=0 degenerates to full-width.
  m.def("spmm_csr_float_tilej",
        [](std::vector<int64_t> result_shape, std::vector<int64_t> A_shape,
           std::vector<std::vector<torch::Tensor>> A_mode_indices,
           torch::Tensor A_values, std::vector<int64_t> B_shape,
           std::vector<std::vector<torch::Tensor>> B_mode_indices,
           torch::Tensor B_values, int Jc, int nthreads_override) {
          constexpr const char* op = "spmm_csr_float_tilej";
          scorch_native::validate_binary_inputs(
              op, scorch_native::BinaryContract::CsrDenseMatmulInt64Elements,
              torch::kFloat32, result_shape, A_shape, A_mode_indices, A_values,
              B_shape, B_mode_indices, B_values);
          TORCH_CHECK(Jc >= 0, op, ": Jc must be nonnegative, got ", Jc);
          TORCH_CHECK(B_shape[0] > 0, op,
                      ": zero contraction extent is not supported");
          scorch_native::validate_thread_override(nthreads_override, op);
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return spmm_csr_float_tilej(
              scorch_native::narrow_legacy_shape(result_shape, op,
                                                  "result_shape"),
              scorch_native::narrow_legacy_shape(A_shape, op, "A_shape"),
              A_mode_indices, A_values,
              scorch_native::narrow_legacy_shape(B_shape, op, "B_shape"),
              B_mode_indices, B_values, Jc, nthreads_override);
        },
        "Column-panel (tile-j) SpMM for high-degree operand-over-LLC graphs",
        py::arg("result_shape"), py::arg("A_shape"), py::arg("A_mode_indices"),
        py::arg("A_values"), py::arg("B_shape"), py::arg("B_mode_indices"),
        py::arg("B_values"), py::arg("Jc") = 0,
        py::arg("nthreads_override") = -1);
  // 3D-blocked (tile-ijk) SpMM with a B width-panel relayout, for the scattered +
  // very-wide-B regime where even tile-j erodes (its C re-traffic grows ~N^2).
  // Blocks the free dim N into Nc-wide strips, relays each strip of B contiguous,
  // accumulates into a cache-resident Cp, writes C once (C-traffic ~N). Reached
  // only when the selector's wide-N branch probes it; v2/tile-j serve everything
  // else. Nc=free-dim strip width, Jc=contraction-panel width (both <=0 degenerate).
  m.def("spmm_csr_float_tileijk",
        [](std::vector<int64_t> result_shape, std::vector<int64_t> A_shape,
           std::vector<std::vector<torch::Tensor>> A_mode_indices,
           torch::Tensor A_values, std::vector<int64_t> B_shape,
           std::vector<std::vector<torch::Tensor>> B_mode_indices,
           torch::Tensor B_values, int Nc, int Jc, int nthreads_override) {
          constexpr const char* op = "spmm_csr_float_tileijk";
          scorch_native::validate_binary_inputs(
              op, scorch_native::BinaryContract::CsrDenseMatmulInt64Elements,
              torch::kFloat32, result_shape, A_shape, A_mode_indices, A_values,
              B_shape, B_mode_indices, B_values);
          TORCH_CHECK(Nc >= 0, op, ": Nc must be nonnegative, got ", Nc);
          TORCH_CHECK(Jc >= 0, op, ": Jc must be nonnegative, got ", Jc);
          TORCH_CHECK(B_shape[0] > 0 && result_shape[1] > 0, op,
                      ": zero contraction/free extents are not supported");
          scorch_native::validate_thread_override(nthreads_override, op);
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return spmm_csr_float_tileijk(
              scorch_native::narrow_legacy_shape(result_shape, op,
                                                  "result_shape"),
              scorch_native::narrow_legacy_shape(A_shape, op, "A_shape"),
              A_mode_indices, A_values,
              scorch_native::narrow_legacy_shape(B_shape, op, "B_shape"),
              B_mode_indices, B_values, Nc, Jc, nthreads_override);
        },
        "Tile-ijk SpMM (B width-panel relayout) for scattered very-wide-B graphs",
        py::arg("result_shape"), py::arg("A_shape"), py::arg("A_mode_indices"),
        py::arg("A_values"), py::arg("B_shape"), py::arg("B_mode_indices"),
        py::arg("B_values"), py::arg("Nc") = 0, py::arg("Jc") = 0,
        py::arg("nthreads_override") = -1);
  // Fused feature-major Linear: Y[out,batch] = act(W @ X[in,batch] + bias[:,None])
  // with per-OUTPUT-CHANNEL (per-row) bias + activation folded into v2's parallel
  // region (see spmm.h). act: 0=identity, 1=relu, 2=sigmoid. Same composition hints
  // as v2. Reached only via scorch.sparse_linear_fm (never FEM/GCN's scorch.matmul).
  m.def("spmm_csr_linear_fused_float",
        [](std::vector<int64_t> result_shape, std::vector<int64_t> A_shape,
           std::vector<std::vector<torch::Tensor>> A_mode_indices,
           torch::Tensor A_values, std::vector<int64_t> B_shape,
           std::vector<std::vector<torch::Tensor>> B_mode_indices,
           torch::Tensor B_values, torch::Tensor bias_values, int act,
           int tile_size, int nthreads_override, bool atparallel) {
          constexpr const char* op = "spmm_csr_linear_fused_float";
          // The kernel reads each row's entries in any order (v2's row routines).
          scorch_native::validate_binary_inputs(
              op, scorch_native::BinaryContract::CsrDenseMatmulAnyOrder,
              torch::kFloat32, result_shape, A_shape, A_mode_indices, A_values,
              B_shape, B_mode_indices, B_values);
          scorch_native::check_flat_values(bias_values, torch::kFloat32,
                                           A_shape[0], op, "bias_values");
          TORCH_CHECK(act >= 0 && act <= 2, op,
                      ": act must be 0 (identity), 1 (relu), or 2 (sigmoid), got ",
                      act);
          tile_size = scorch_native::validate_tile_size(
              tile_size, op, "tile_size", B_shape[1]);
          scorch_native::validate_thread_override(nthreads_override, op);
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return spmm_csr_linear_fused_float(
              scorch_native::narrow_legacy_shape(result_shape, op,
                                                  "result_shape"),
              scorch_native::narrow_legacy_shape(A_shape, op, "A_shape"),
              A_mode_indices, A_values,
              scorch_native::narrow_legacy_shape(B_shape, op, "B_shape"),
              B_mode_indices, B_values, bias_values, act, tile_size,
              nthreads_override, atparallel);
        },
        "Fused feature-major SpMM + per-output-channel bias + activation",
        py::arg("result_shape"), py::arg("A_shape"), py::arg("A_mode_indices"),
        py::arg("A_values"), py::arg("B_shape"), py::arg("B_mode_indices"),
        py::arg("B_values"), py::arg("bias_values"), py::arg("act"),
        py::arg("tile_size") = 256,
        py::arg("nthreads_override") = -1, py::arg("atparallel") = false);
  // Fast cache-blocked [R,C]->[C,R] float32 transpose (AVX2 8x8 / NEON 4x4 /
  // scalar micro-tiles). Materializes the feature-major input for the drop-in
  // sparse_linear path ~2-3x faster than torch's cache-hostile x.T.contiguous().
  // Pass the host thread count to launch on torch's warm intra-op pool.
  m.def("scorch_transpose_2d_float",
        [](torch::Tensor src, int nthreads_override) {
          constexpr const char* op = "scorch_transpose_2d_float";
          scorch_native::check_tensor_common(src, torch::kFloat32, op, "src", 2);
          scorch_native::checked_product({src.size(0), src.size(1)}, op,
                                         "src shape");
          scorch_native::validate_thread_override(nthreads_override, op);
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return scorch_transpose_2d_float(src, nthreads_override);
        },
        "Fast cache-blocked 2D float32 transpose ([R,C]->[C,R])",
        py::arg("src"), py::arg("nthreads_override") = -1);
  // Row-wise CSR softmax (scale folded in): the scatter-free replacement for the
  // torch scatter softmax in the sparse-attention chain. Parallel over rows on
  // torch's warm intra-op pool when the host thread count is passed.
  m.def("scorch_sparse_softmax_csr_float",
        [](torch::Tensor crow_indices, torch::Tensor values, double scale,
           int nthreads_override) {
          constexpr const char* op = "scorch_sparse_softmax_csr_float";
          scorch_native::validate_csr_segments(op, crow_indices, values);
          scorch_native::validate_finite_scale(scale, op);
          scorch_native::validate_thread_override(nthreads_override, op);
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return scorch_sparse_softmax_csr_float(crow_indices, values, scale,
                                                 nthreads_override);
        },
        "Row-wise softmax over CSR value spans (softmax of scale*values)",
        py::arg("crow_indices"), py::arg("values"), py::arg("scale") = 1.0,
        py::arg("nthreads_override") = -1);
  // The gradient of the row softmax above: scale * y * (g - sum(g y)) over each
  // row span, with y the forward kernel's output and g = dL/dy. The Jacobian is
  // symmetric, so the same call on a tangent gives the forward-mode derivative.
  m.def("scorch_sparse_softmax_csr_float_backward",
        [](torch::Tensor crow_indices, torch::Tensor out, torch::Tensor grad_out,
           double scale, int nthreads_override) {
          constexpr const char* op = "scorch_sparse_softmax_csr_float_backward";
          scorch_native::validate_csr_segments(op, crow_indices, out);
          scorch_native::check_tensor_common(grad_out, torch::kFloat32, op,
                                             "grad_out", 1);
          TORCH_CHECK(grad_out.numel() == out.numel(), op,
                      ": grad_out must hold as many entries as out (",
                      out.numel(), "), got ", grad_out.numel());
          scorch_native::validate_finite_scale(scale, op);
          scorch_native::validate_thread_override(nthreads_override, op);
          py::gil_scoped_release release;
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return scorch_sparse_softmax_csr_float_backward(
              crow_indices, out, grad_out, scale, nthreads_override);
        },
        "Gradient of the row-wise CSR softmax: scale * y * (g - sum(g * y)) per "
        "row span",
        py::arg("crow_indices"), py::arg("out"), py::arg("grad_out"),
        py::arg("scale") = 1.0, py::arg("nthreads_override") = -1);
  // Sparse (masked) multi-head attention over a shared CSR mask, float32
  // inference: one pass computes softmax(scale * Q.K) . V over each row's stored
  // columns for every head, taking Q/K/V as [S,H,D] and the CSR mask once. Pass
  // the host thread count to run on torch's intra-op pool.
  m.def("scorch_sparse_attention_csr_float",
        [](torch::Tensor crow_indices, torch::Tensor col_indices,
           torch::Tensor Q, torch::Tensor K, torch::Tensor V, double scale,
           int nthreads_override) {
          constexpr const char* op = "scorch_sparse_attention_csr_float";
          scorch_native::validate_attention_inputs(op, crow_indices, col_indices,
                                                   Q, K, V);
          scorch_native::validate_finite_scale(scale, op);
          scorch_native::validate_thread_override(nthreads_override, op);
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return scorch_sparse_attention_csr_float(
              crow_indices, col_indices, Q, K, V, scale, nthreads_override);
        },
        "Fused sparse multi-head attention (SDDMM + row-softmax + weighted-V)",
        py::arg("crow_indices"), py::arg("col_indices"), py::arg("Q"),
        py::arg("K"), py::arg("V"), py::arg("scale") = 1.0,
        py::arg("nthreads_override") = -1);
  // Sparse attention for float32 or float64 that can also return the per-row
  // log-sum-exp [S, H] the backward pass needs (an undefined tensor when
  // with_lse is false).
  m.def("scorch_sparse_attention_csr_forward",
        [](torch::Tensor crow_indices, torch::Tensor col_indices,
           torch::Tensor Q, torch::Tensor K, torch::Tensor V, double scale,
           bool with_lse, int nthreads_override) {
          constexpr const char* op = "scorch_sparse_attention_csr_forward";
          TORCH_CHECK(Q.defined() && (Q.scalar_type() == torch::kFloat32 ||
                                      Q.scalar_type() == torch::kFloat64),
                      op, ": Q, K and V must be float32 or float64");
          const auto dtype = Q.scalar_type();
          scorch_native::validate_attention_inputs(op, crow_indices, col_indices,
                                                   Q, K, V, dtype);
          scorch_native::validate_finite_scale(scale, op);
          scorch_native::validate_thread_override(nthreads_override, op);
          py::gil_scoped_release release;
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          const int64_t S = Q.size(0), H = Q.size(1), D = Q.size(2);
          torch::Tensor out = torch::empty({S, H, D}, Q.options());
          torch::Tensor lse;
          if (with_lse) lse = torch::empty({S, H}, Q.options());
          const int32_t* rp = crow_indices.data_ptr<int32_t>();
          const int32_t* cp = col_indices.data_ptr<int32_t>();
          if (dtype == torch::kFloat64) {
            scorch_sparse_attention_forward_impl<double>(
                rp, cp, S, H, D, Q.data_ptr<double>(), K.data_ptr<double>(),
                V.data_ptr<double>(), scale, out.data_ptr<double>(),
                with_lse ? lse.data_ptr<double>() : nullptr, nthreads_override);
          } else {
            scorch_sparse_attention_forward_impl<float>(
                rp, cp, S, H, D, Q.data_ptr<float>(), K.data_ptr<float>(),
                V.data_ptr<float>(), static_cast<float>(scale),
                out.data_ptr<float>(),
                with_lse ? lse.data_ptr<float>() : nullptr, nthreads_override);
          }
          return std::make_tuple(out, lse);
        },
        "Sparse multi-head attention for float32/float64, optionally with the "
        "per-row log-sum-exp",
        py::arg("crow_indices"), py::arg("col_indices"), py::arg("Q"),
        py::arg("K"), py::arg("V"), py::arg("scale") = 1.0,
        py::arg("with_lse") = false, py::arg("nthreads_override") = -1);
  // Gradients of sparse attention with respect to Q, K and V, from the forward
  // output O, its gradient dO and the log-sum-exp the forward returned. A gradient
  // that is not requested is returned undefined (None) and not computed.
  m.def("scorch_sparse_attention_csr_backward",
        [](torch::Tensor crow_indices, torch::Tensor col_indices,
           torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor O,
           torch::Tensor dO, torch::Tensor lse, double scale, bool need_dq,
           bool need_dk, bool need_dv, int nthreads_override) {
          constexpr const char* op = "scorch_sparse_attention_csr_backward";
          TORCH_CHECK(Q.defined() && (Q.scalar_type() == torch::kFloat32 ||
                                      Q.scalar_type() == torch::kFloat64),
                      op, ": Q, K and V must be float32 or float64");
          const auto dtype = Q.scalar_type();
          scorch_native::validate_attention_inputs(op, crow_indices, col_indices,
                                                   Q, K, V, dtype);
          scorch_native::check_tensor_common(O, dtype, op, "O", 3);
          scorch_native::check_tensor_common(dO, dtype, op, "dO", 3);
          scorch_native::check_tensor_common(lse, dtype, op, "lse", 2);
          TORCH_CHECK(O.sizes() == Q.sizes() && dO.sizes() == Q.sizes(), op,
                      ": O and dO must have the [S, H, D] shape of Q");
          TORCH_CHECK(lse.size(0) == Q.size(0) && lse.size(1) == Q.size(1), op,
                      ": lse must have shape [S, H]");
          scorch_native::validate_finite_scale(scale, op);
          scorch_native::validate_thread_override(nthreads_override, op);
          py::gil_scoped_release release;
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          const int64_t S = Q.size(0), H = Q.size(1), D = Q.size(2);
          torch::Tensor dQ, dK, dV;
          if (need_dq) dQ = torch::empty({S, H, D}, Q.options());
          if (need_dk) dK = torch::empty({S, H, D}, Q.options());
          if (need_dv) dV = torch::empty({S, H, D}, Q.options());
          const int32_t* rp = crow_indices.data_ptr<int32_t>();
          const int32_t* cp = col_indices.data_ptr<int32_t>();
          if (dtype == torch::kFloat64) {
            scorch_sparse_attention_backward_impl<double>(
                rp, cp, S, H, D, Q.data_ptr<double>(), K.data_ptr<double>(),
                V.data_ptr<double>(), O.data_ptr<double>(), dO.data_ptr<double>(),
                lse.data_ptr<double>(), scale,
                need_dq ? dQ.data_ptr<double>() : nullptr,
                need_dk ? dK.data_ptr<double>() : nullptr,
                need_dv ? dV.data_ptr<double>() : nullptr, nthreads_override);
          } else {
            scorch_sparse_attention_backward_impl<float>(
                rp, cp, S, H, D, Q.data_ptr<float>(), K.data_ptr<float>(),
                V.data_ptr<float>(), O.data_ptr<float>(), dO.data_ptr<float>(),
                lse.data_ptr<float>(), static_cast<float>(scale),
                need_dq ? dQ.data_ptr<float>() : nullptr,
                need_dk ? dK.data_ptr<float>() : nullptr,
                need_dv ? dV.data_ptr<float>() : nullptr, nthreads_override);
          }
          return std::make_tuple(dQ, dK, dV);
        },
        "Gradients of sparse multi-head attention with respect to Q, K and V",
        py::arg("crow_indices"), py::arg("col_indices"), py::arg("Q"),
        py::arg("K"), py::arg("V"), py::arg("O"), py::arg("dO"), py::arg("lse"),
        py::arg("scale") = 1.0, py::arg("need_dq") = true,
        py::arg("need_dk") = true, py::arg("need_dv") = true,
        py::arg("nthreads_override") = -1);
}

// Fused SpMM + bias + ReLU wrappers
Tensor spmm_csr_bias_relu_float(
    std::vector<int> result_shape, std::vector<int> A_shape,
    std::vector<std::vector<torch::Tensor>> A_mode_indices,
    torch::Tensor A_values, std::vector<int> B_shape,
    std::vector<std::vector<torch::Tensor>> B_mode_indices,
    torch::Tensor B_values, torch::Tensor bias) {
  return spmm_csr_bias_act<float, true>(
      result_shape, A_shape, A_mode_indices, A_values,
      B_shape, B_mode_indices, B_values, bias);
}

Tensor spmm_csr_bias_float(
    std::vector<int> result_shape, std::vector<int> A_shape,
    std::vector<std::vector<torch::Tensor>> A_mode_indices,
    torch::Tensor A_values, std::vector<int> B_shape,
    std::vector<std::vector<torch::Tensor>> B_mode_indices,
    torch::Tensor B_values, torch::Tensor bias) {
  return spmm_csr_bias_act<float, false>(
      result_shape, A_shape, A_mode_indices, A_values,
      B_shape, B_mode_indices, B_values, bias);
}

using FusedKernelFn = Tensor (*)(std::vector<int>, std::vector<int>,
                                  std::vector<std::vector<torch::Tensor>>,
                                  torch::Tensor, std::vector<int>,
                                  std::vector<std::vector<torch::Tensor>>,
                                  torch::Tensor, torch::Tensor);

void bind_fused_kernel(py::module_& m, const char* name, FusedKernelFn fn,
                       const char* doc) {
  m.def(name,
        [fn, label = std::string(name)](std::vector<int64_t> result_shape,
                   std::vector<int64_t> A_shape,
                   std::vector<std::vector<torch::Tensor>> A_mode_indices,
                   torch::Tensor A_values, std::vector<int64_t> B_shape,
                   std::vector<std::vector<torch::Tensor>> B_mode_indices,
                   torch::Tensor B_values, torch::Tensor bias) {
          // The kernel's name, owned by this function object: `name` may point into a
          // temporary of the caller's (bind_typed_prebuilt_kernels builds its names).
          const char* const op = label.c_str();
          // spmm_csr_bias_act sums each row's entries wherever they sit.
          scorch_native::validate_binary_inputs(
              op, scorch_native::BinaryContract::CsrDenseMatmulAnyOrder,
              torch::kFloat32, result_shape, A_shape, A_mode_indices, A_values,
              B_shape, B_mode_indices, B_values);
          scorch_native::check_flat_values(bias, torch::kFloat32, B_shape[1],
                                           op, "bias");
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return fn(
              scorch_native::narrow_legacy_shape(result_shape, op,
                                                  "result_shape"),
              scorch_native::narrow_legacy_shape(A_shape, op, "A_shape"),
              A_mode_indices, A_values,
              scorch_native::narrow_legacy_shape(B_shape, op, "B_shape"),
              B_mode_indices, B_values, bias);
        },
        doc, py::arg("result_shape"), py::arg("A_shape"),
        py::arg("A_mode_indices"), py::arg("A_values"), py::arg("B_shape"),
        py::arg("B_mode_indices"), py::arg("B_values"), py::arg("bias"));
}

void bind_fused_spmm_variants(py::module_& m) {
  bind_fused_kernel(m, "spmm_csr_bias_relu_float", &spmm_csr_bias_relu_float,
                    "Fused SpMM + bias + ReLU (CSR x dense)");
  bind_fused_kernel(m, "spmm_csr_bias_float", &spmm_csr_bias_float,
                    "Fused SpMM + bias (CSR x dense, no activation)");
}

void bind_sddmm_variants(py::module_& m) {
  m.def("sddmm_coo_float_prebuilt",
        [](std::vector<int64_t> result_shape, std::vector<int64_t> S_shape,
           std::vector<std::vector<torch::Tensor>> S_mode_indices,
           torch::Tensor S_values, std::vector<int64_t> A_shape,
           std::vector<std::vector<torch::Tensor>> A_mode_indices,
           torch::Tensor A_values, std::vector<int64_t> B_shape,
           std::vector<std::vector<torch::Tensor>> B_mode_indices,
           torch::Tensor B_values) {
          constexpr const char* op = "sddmm_coo_float_prebuilt";
          scorch_native::validate_sddmm_inputs(
              op, result_shape, S_shape, S_mode_indices, S_values, A_shape,
              A_mode_indices, A_values, B_shape, B_mode_indices, B_values);
          scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, op);
          return sddmm_coo_float_prebuilt(
              scorch_native::narrow_legacy_shape(result_shape, op,
                                                  "result_shape"),
              scorch_native::narrow_legacy_shape(S_shape, op, "S_shape"),
              S_mode_indices, S_values,
              scorch_native::narrow_legacy_shape(A_shape, op, "A_shape"),
              A_mode_indices, A_values,
              scorch_native::narrow_legacy_shape(B_shape, op, "B_shape"),
              B_mode_indices, B_values);
        },
        "Prebuilt SDDMM kernel (COO x dense x dense)",
        py::arg("result_shape"),
        py::arg("S_shape"), py::arg("S_mode_indices"), py::arg("S_values"),
        py::arg("A_shape"), py::arg("A_mode_indices"), py::arg("A_values"),
        py::arg("B_shape"), py::arg("B_mode_indices"), py::arg("B_values"));
}

}  // namespace

// sealed_values.cpp: the stored state of scorch._core.format's and scorch._core.layout's value types.
int register_sealed_values(PyObject* module);
// schedule_key.cpp: the memo key of a schedule's stored state (scorch._core.compiler.scheduler).
int register_schedule_key(PyObject* module);
// generated_kernel.cpp: loading and calling generated kernel libraries (kernel_abi.h).
void bind_generated_kernels(py::module_& m);
// kernel_timing.cpp: opening and closing scorch.timing()'s contexts (kernel_timing.h).
void bind_kernel_timing(py::module_& m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    if (register_sealed_values(m.ptr()) < 0) throw py::error_already_set();
    if (register_schedule_key(m.ptr()) < 0) throw py::error_already_set();

    // The caller's thread setting (scorch_policy.h, "The caller's thread setting"): read here,
    // once, before any kernel can run. A generated kernel gets the ceiling it gives from the
    // call (generated_kernel.cpp); the functions are scorch.set_num_threads's and the tests'.
    scorch_thread_policy_record_load();
    m.def("thread_policy_record_setting", &scorch_thread_policy_record_setting,
          "Record that the caller set a thread count (scorch.set_num_threads): from now on every "
          "team stays within torch's count");
    m.def("thread_ceiling", [] { return scorch_thread_ceiling(); },
          "The most workers a team scorch launches may have now: omp_get_num_procs() unless the "
          "caller set a thread count, then the smaller of that and torch.get_num_threads()");
    m.def("thread_policy_uncapped_at",
          [] { return scorch_thread_policy_owner_state().load(std::memory_order_relaxed); },
          "torch's count at which no setting is in force: torch's default, or -1 once a setting "
          "was recorded (scorch.set_num_threads, or OMP/MKL_NUM_THREADS when this module loaded)");

    // Whether the SpMM A/B tune hooks (SCORCH_SPMM_WORKSPACE and friends) are
    // compiled in. A harness that selects between two kernel paths by environment
    // variable has no way to tell a build without them from a build where the change
    // it is measuring does nothing: both arms take the same path and every ratio
    // reads 1.000 with tight controls. Publishing the flag lets such a harness fail
    // closed instead of reporting the null it manufactured.
#ifdef SCORCH_TUNE_HOOKS
    m.attr("spmm_tune_hooks") = true;
#else
    m.attr("spmm_tune_hooks") = false;
#endif

    bind_prebuilt_kernel_family(m);
    bind_generated_kernels(m);
    bind_kernel_timing(m);
    bind_experimental_spmm_variants(m);
    bind_fused_spmm_variants(m);
    bind_sddmm_variants(m);

    // The ABI validation memo, reachable from Python so tests can force the cold
    // path and so a caller under memory pressure can drop the narrowed int32 copies.
    // The one memo of the process: generated kernels are validated here too
    // (generated_kernel.cpp).
    m.def("abi_memo_clear", &scorch_native::abi_memo_clear,
          "Drop every cached index-validation verdict and narrowed index copy");
    m.def("abi_memo_size", &scorch_native::abi_memo_size,
          "Entries across both ABI validation memos (dead ones until they are released)");
    m.def("abi_watch_size", &scorch_native::abi_watch_size,
          "(storages watched, counters witnessed) by the write-witness tables, dead ones until "
          "they are released. For tests");
    m.def("record_memory_in_use", &scorch_native::record_memory_in_use,
          "Bytes the tables' records occupy in their own memory (record_memory.h). For tests");
    m.def("abi_narrow_held", &scorch_native::abi_narrow_held,
          "(entries, bytes) the narrowing memo holds, its arrays live or not. For tests");
    // CSR operands past the int32 offset bound run as row panels (native_abi.h). The bound is
    // INT32_MAX; tests lower it so the panelled path runs on matrices they can build.
    m.def("abi_csr_panel_limit",
          [](int64_t limit) {
            const int64_t old = scorch_native::abi_csr_panel_limit();
            if (limit > 0)
              scorch_native::abi_csr_panel_limit() =
                  std::min<int64_t>(limit, std::numeric_limits<int32_t>::max());
            return old;
          },
          py::arg("limit") = -1,
          "The largest nonzero count a CSR operand may pass to an int32 kernel whole; with "
          "limit > 0 (at most INT32_MAX), sets it and returns the previous one. For tests");
    m.def("abi_csr_panelled_calls",
          [] { return scorch_native::abi_csr_panelled_calls().load(); },
          "Calls run as row panels since the module loaded. For tests");

    // Write witnesses (native_abi.h): what Python's caches over a torch sparse operand's index
    // arrays use.
    m.def("torch_sparse_index_members", &scorch_native::torch_sparse_index_members,
          "A torch sparse CSR or COO operand's index arrays as caches must key them: the "
          "caller's own arrays (detached), with the operand recorded as a witness of their "
          "storages",
          py::arg("a"));
    m.def("abi_epoch", &scorch_native::abi_epoch_of,
          "The write-witness epoch of a tensor's storage, after observing its witnesses",
          py::arg("t"));
    m.def("abi_witness_count", [](const torch::Tensor& t) -> int64_t {
            std::lock_guard<std::mutex> guard(scorch_native::abi_watch_mutex());
            auto watch = scorch_native::abi_watch_locked(t.storage().unsafeGetStorageImpl(), false);
            return watch != nullptr ? (int64_t)watch->witnesses.size() : 0;
          },
          "Witnesses recorded on a tensor's storage. For tests", py::arg("t"));
    // The plan state of a torch sparse CSR operand's structure (torch_structures.h): the dict
    // plan.py keeps its plans, sightings and declines in, shared by every tensor over the same
    // index arrays and dropped when they die. Asking records the operand as a write witness.
    m.def("torch_structure_state",
          [](py::object a, bool create) -> py::object {
            if (!THPVariable_Check(a.ptr()))
              throw py::type_error("torch_structure_state expects a torch.Tensor");
            const at::Tensor& t = THPVariable_Unpack(a.ptr());
            // Only a 2-D CSR tensor is planned; anything else has no state.
            if (t.layout() != c10::kSparseCsr || t.dim() != 2) return py::none();
            PyObject* state = create ? scorch_native::torch_structure_create(t)
                                     : scorch_native::torch_structure_python_state(t);
            if (state == nullptr) return py::none();
            return py::reinterpret_borrow<py::object>(state);
          },
          "The plan state of a 2-D torch sparse CSR tensor's index arrays; None if it has "
          "none or is not one",
          py::arg("a"), py::arg("create") = false);
    m.def("torch_structure_count", &scorch_native::torch_structure_count,
          "Structures with plan state. For tests");
    m.def("torch_structure_sweep", &scorch_native::torch_structure_sweep,
          "Drops the structures whose arrays are gone and returns how many remain. For tests");

    // The cache size the KERNEL gates on, so a test can check it against the one
    // tiling.query_llc gates on. Two gates that disagree about the machine would
    // route a product to a tiled kernel the kernel then declines to stream for, and
    // nothing in either layer would report the disagreement.
    m.def("scorch_llc_bytes", &scorch_llc_bytes,
          "Effective last-level cache in bytes, as the kernels compute it");

    // The performance-core count, as the policy layer derives it. Exported for the same reason as
    // the chunk width and the thread count: chain46 made the resolved thread count the largest
    // single error on the scoreboard, its optimum on that host is exactly the P-core count, and any
    // harness exploring a rule written in those terms has to be able to ask for the number rather
    // than re-derive it from lscpu or sysctl and drift.
    m.def("scorch_pcore_count", &scorch_pcore_count,
          "Performance cores this host has, as the policy layer derives them: on Linux the "
          "physical cores carrying SMT where only some do, otherwise all physical cores; on macOS "
          "hw.perflevel0.physicalcpu. Cached, and overridable with SCORCH_PCORES.");

    // Whether this build carries the A/B tuning hooks. Without them the SCORCH_*
    // environment switches are inert, so a harness that flips one and compares two
    // arms is timing the same code twice and will report a difference of zero as
    // "the change did nothing" -- a vacuous measurement that looks like a result.
    m.def("scorch_tune_hooks", []() {
#ifdef SCORCH_TUNE_HOOKS
      return true;
#else
      return false;
#endif
    }, "True if this build honours the SCORCH_* kernel A/B hooks");

    // The chunk width the SpMM would pick for a given shape. Exposed so a
    // calibration harness reports the formula's own choice rather than a Python
    // restatement of it -- a second implementation of a rule is a second thing that
    // can be wrong, and it would be wrong silently, in the direction that flatters
    // whichever one the harness used.
#ifdef SCORCH_TUNE_HOOKS
    // Per-worker accounting for the SpMM's parallel region, hooks builds only, and only for calls
    // made while SCORCH_SPMM_WSTAT is set. Returns one row per worker id that ran --
    // (calls, nonzeros, rows, claims, busy nanoseconds) -- plus a final row holding the region's own
    // summed wall nanoseconds, the number of regions, and the last team size. A wall-clock time
    // measured from Python says the team was slow; this says which worker was slow, and whether the
    // per-worker times even add up to the wall. See the struct's comment in spmm.h.
    m.def("scorch_spmm_wstat", []() {
      std::vector<std::vector<double>> out;
      const ScorchSpmmWStat* st = scorch_spmm_wstat();
      for (int i = 0; i < 256; ++i) {
        if (st[i].calls == 0) continue;
        out.push_back({(double)i, (double)st[i].calls, (double)st[i].nnz, (double)st[i].rows,
                       (double)st[i].claims, st[i].ns_busy, st[i].ns_entry});
      }
      const double* w = scorch_spmm_wstat_wall();
      out.push_back({-1.0, w[1], 0.0, 0.0, 0.0, w[0], 0.0});
      out.push_back({-2.0, w[2], 0.0, 0.0, 0.0, 0.0, 0.0});
      return out;
    }, "Per-worker (id, calls, nnz, rows, claims, busy_ns, entry_ns) for the SpMM parallel "
       "region; entry_ns is how long after the region opened the worker started; row "
       "id=-1 carries (regions, ..., wall_ns) and id=-2 carries the last team size. Empty "
       "without SCORCH_TUNE_HOOKS.");

    m.def("scorch_spmm_wstat_reset", []() {
      scorch_spmm_wstat_reset();
    }, "Zero the per-worker accounting above.");

#endif  // SCORCH_TUNE_HOOKS

    m.def("scorch_spmm_chunk", &scorch_spmm_chunk,
          "Rows per work-stealing chunk the SpMM would use for (rows, nnz, k, nthreads)",
          py::arg("rows"), py::arg("nnz"), py::arg("k"), py::arg("nthreads"));

    // The GENERIC chunk -- what the SpMM used before the SpMM-specific rule existed.
    // A calibration harness needs it to answer the decision-relevant question, which
    // is not "how far is the rule from a per-cell oracle" but "is the rule better
    // than what it replaces".
    m.def("scorch_chunk_generic", &scorch_chunk,
          "Rows per chunk from the generic policy, for (rows, work, grain)",
          py::arg("rows"), py::arg("work"), py::arg("grain"));

    // The thread count the drop-in SpMM will actually run on. A harness that wants
    // to know which width the chunk rule picks has to ask for this rather than use
    // torch.get_num_threads(): omp_get_num_procs() reports 32 on a 24-physical-core
    // part, so the two differ, and the difference silently reclassified cells.
    m.def("scorch_spmm_nthreads", &scorch_spmm_nthreads,
          "Threads the drop-in SpMM resolves to, for (work, rows, "
          "nthreads_override, work_true, nnz). work is nnz*max(k,16); work_true "
          "is nnz*k and defaults to work, which reproduces the caller that has "
          "only the one number; nnz defaults to -1, which leaves the row-axis "
          "ceiling stated in rows.",
          py::arg("work"), py::arg("rows"), py::arg("nthreads_override"),
          py::arg("work_true") = -1, py::arg("nnz") = -1, py::arg("full_team") = false);
    // ... and the work it is asked about, which the kernel computes from the operands, its
    // non-empty rows and the empty rows it zeroes. A harness that needs the count for a product
    // asks for both.
    m.def("scorch_spmm_work", &scorch_spmm_work,
        "The work the drop-in SpMM states to scorch_spmm_nthreads for (nnz, empty rows it "
        "zeroes, width, output width)",
        py::arg("nnz"), py::arg("empty_rows"), py::arg("width"), py::arg("out_width"));
    // ... and the two composed as the kernel composes them, which is what a plan asks before a
    // gathered call (SpmmCsrPlan::run_gathered).
    m.def("scorch_spmm_v2_workers", &scorch_spmm_v2_workers,
        "The workers the drop-in SpMM runs a call on: scorch_spmm_nthreads over scorch_spmm_work "
        "for (nnz, empty rows it zeroes, width, output width, rows, nthreads_override, "
        "full_team)",
        py::arg("nnz"), py::arg("empty_rows"), py::arg("width"), py::arg("out_width"),
        py::arg("rows"), py::arg("nthreads_override"), py::arg("full_team") = false);

    // Exported so a harness asks for this count instead of recomputing it, for the same reason
    // as the chunk width and the thread count above. It is deliberately NOT a second spelling of
    // scorch_pcore_count (exported further up): that one counts the MACHINE's performance cores
    // and then clamps to omp_get_num_procs(), while this counts distinct physical cores inside
    // the process's affinity mask. Inside a 32-CPU cgroup over 16 cores the first answers 32 and
    // the second 16, and conflating them is what made a cap look inert on a host where it binds.
    // Re-exporting pcore_count here as a "matching pair" was written first and was wrong: two
    // m.def calls with the same name and signature register a second overload the first always
    // shadows, so it was dead registration code that nothing could ever reach.
    // The row-split partition's two decisions, exported for the same reason as the chunk width and
    // the thread count: a harness that restates a production policy is wrong silently and
    // flatteringly. The imbalance probe in particular is easy to get almost right -- it is the
    // longest run of equal-nonzero cuts landing in ONE row, not the max degree over the mean, and
    // the two differ on exactly the matrices this mechanism is for.
    m.def("scorch_spmm_row_imbalance",
          [](torch::Tensor A1_pos, long rows, long refn) {
            TORCH_CHECK(A1_pos.dtype() == torch::kInt32, "A1_pos must be int32");
            TORCH_CHECK(A1_pos.is_contiguous(), "A1_pos must be contiguous");
            TORCH_CHECK(rows >= 0 && rows < A1_pos.numel(),
                        "rows must be less than indptr's length");
            return scorch_spmm_row_imbalance(A1_pos.data_ptr<int>(), rows, refn);
          },
          "How far past its fair share of the nonzeros the widest row is, measured against a "
          "reference width: the longest run of equal-nonzero cuts that land in one row.",
          py::arg("A1_pos"), py::arg("rows"), py::arg("refn"));
    m.def("scorch_spmm_seg_width", &scorch_spmm_seg_width,
          "Nonzero width of one row-split segment for (nnz, k, elem_size). A function of the call "
          "only, never of the worker count, so a split result does not depend on OMP_NUM_THREADS.",
          py::arg("nnz"), py::arg("k"), py::arg("elem_size"));
    m.def("scorch_spmm_split_seg",
          [](torch::Tensor A1_pos, long rows, long k, long elem_size) {
            TORCH_CHECK(A1_pos.dtype() == torch::kInt32, "A1_pos must be int32");
            TORCH_CHECK(A1_pos.is_contiguous(), "A1_pos must be contiguous");
            TORCH_CHECK(rows >= 0 && rows < A1_pos.numel(),
                        "rows must be less than indptr's length");
            return scorch_spmm_split_seg(A1_pos.data_ptr<int>(), rows, k, elem_size);
          },
          "The row-split gate itself: the segment width the SpMM would use for this call, or 0 for "
          "leave the rows whole. Exported so a harness or a test asks the shipped rule instead of "
          "keeping a second copy of it that can drift.",
          py::arg("A1_pos"), py::arg("rows"), py::arg("k"), py::arg("elem_size"));

    m.def("scorch_phys_cores_avail", &scorch_phys_cores_avail,
          "Distinct physical cores in this process's CPU affinity mask. Falls back to "
          "omp_get_num_procs() where the topology cannot be read.");

    m.def("scorch_omp_runtime_path",
          []() -> py::object {
            const char* p = scorch_omp_runtime_path();
            return p ? py::object(py::str(p)) : py::object(py::none());
          },
          "The file of the OpenMP runtime this module's parallel regions run on, as the "
          "loaded process resolved it (None if it cannot be named).");
    m.def("scorch_omp_is_libgomp", &scorch_omp_is_libgomp,
          "Whether that runtime is GNU libgomp: the answer the drop-in SpMM's launch "
          "decisions use.");

    // The two escape-hatch flags that survive into a release object, as explicit process-level
    // policy rather than as an environment read on every call. See the comment above
    // scorch_flags in scorch_policy.h for why the read was moved: std::getenv is a linear scan
    // of environ, so it cost 50-480 nanoseconds per call depending on how many variables the
    // caller's shell happened to export, and an A/B arm that set more variables slowed every
    // arm in the process.
    //
    // A release-build harness that needs to flip one of these between interleaved arms must call
    // the setter; writing to os.environ after the first call no longer has any effect. That is
    // deliberate and it is the safer failure: a missing setter is an AttributeError, while an
    // environment write that is no longer read is silent, and a silently-ignored A/B flag turns
    // two arms into the same configuration -- a comparison that cannot fail. A HOOKS build still
    // reads per call, so hooks harnesses are unaffected.
    //
    // -1 restores "take it from the environment", which is what an unset flag means.
    m.def("scorch_set_spmm_atparallel",
          [](int v) { scorch_flags::atparallel_slot() = (v < 0 ? -1 : (v != 0 ? 1 : 0)); },
          "Force the drop-in SpMM's at::parallel_for launch on (1) or off (0) for this process; "
          "-1 returns to SCORCH_SPMM_ATPARALLEL. Release-build A/B only -- a hooks build reads "
          "the environment per call and ignores this.",
          py::arg("v"));
    m.def("scorch_set_neon_regtile",
          [](int v) { scorch_flags::neon_regtile_slot() = (v < 0 ? -1 : (v != 0 ? 1 : 0)); },
          "Force the NEON register-tiled row kernel on (1) or off (0) for this process; -1 "
          "returns to SCORCH_NEON_REGTILE. ARM only; inert on x86.",
          py::arg("v"));
    m.def("scorch_get_spmm_atparallel", []() { return scorch_flags::atparallel(); },
          "The resolved at::parallel_for flag: 1, 0, or -1 for 'not asked'. A harness that sets "
          "the policy should read it back rather than assume the set took.");
    m.def("scorch_get_neon_regtile", []() { return scorch_flags::neon_regtile(); },
          "The resolved NEON register-tile flag: 1, 0, or -1 for 'not asked'.");

    // The row-handout mode the drop-in SpMM will actually run in. Exported for the same
    // reason as the chunk width: an offline sweep that restated this rule scored the work
    // gate at 3.7% on the ARM tail against the 1.35% the machine measured, because it
    // credited cells the single-worker gate had already forced to mode 0. A harness that
    // asks cannot make that mistake.
    m.def("scorch_spmm_partition_mode", &scorch_spmm_partition_mode,
          "Row-handout mode (0 shared counter, 1 home ranges, 2 front-stealing, "
          "3 back-stealing) the drop-in SpMM resolves to, for (rows, nnz, k, out_cols, "
          "elem_size, nthreads, nthreads_override). nthreads is the resolved worker "
          "count from scorch_spmm_nthreads; nthreads_override is what the caller "
          "passed, which is what the pool ceiling reads.",
          py::arg("rows"), py::arg("nnz"), py::arg("k"), py::arg("out_cols"),
          py::arg("elem_size"), py::arg("nthreads"), py::arg("nthreads_override"));

    // The same fused structural pass, offered to Scorch's own Python-side validator.
    //
    // `_validate_index_storage` in storage.py runs on every STensor built over a
    // compressed level -- from_torch, to_sparse, a relayout, and every generated
    // kernel's result -- and its bounds and sortedness checks are separate whole-array
    // torch operations: about five passes over the index arrays plus a bool temporary,
    // which measured 304 us of the 385 us it took to wrap a 640k-nonzero result. This
    // screen does the same work in ONE pass with no allocation. A clean verdict also
    // covers the two endpoint checks (positions[0] == 0, positions[last] == nnz), and is
    // kept per array identity and version in the call boundary's verdict memo, so a
    // level built again around arrays that already passed is not scanned again.
    //
    // Same contract as every screen here: `true` means "this may be malformed, go and
    // find out", `false` means "no violation exists". Conservative in that exact
    // direction, so the Python caller can trust `false` and must re-run its own checks
    // on `true` -- which is also what keeps every diagnostic message and its precedence
    // byte-identical, since the Python path remains the only thing that reports.
    //
    // Anything unsupported -- a non-CPU or non-contiguous array, an index width that
    // is not int32/int64, mismatched widths, a position array shorter than one entry --
    // returns `true` so the caller simply does the work itself.
    m.def("abi_screen_compressed_level",
          [](const torch::Tensor& positions, const torch::Tensor& coordinates,
             int64_t extent, bool require_sorted, int64_t grain) -> bool {
            try {
              if (!positions.defined() || !coordinates.defined()) return true;
              if (positions.device().type() != torch::kCPU ||
                  coordinates.device().type() != torch::kCPU) return true;
              if (!positions.is_contiguous() || !coordinates.is_contiguous()) return true;
              if (positions.dtype() != coordinates.dtype()) return true;
              const int64_t count = positions.numel();
              if (count < 1) return true;
              const int64_t parents = count - 1;
              const int64_t nnz = coordinates.numel();
              if (positions.dtype() == torch::kInt32 &&
                  nnz > (int64_t)std::numeric_limits<int32_t>::max())
                return true;
              if (positions.dtype() != torch::kInt32 && positions.dtype() != torch::kInt64)
                return true;
              // The two endpoint checks storage.py would otherwise make with an
              // indexing op and a sync each: a clean verdict now covers them too.
              const bool ends_ok = positions.dtype() == torch::kInt32
                  ? positions.data_ptr<int32_t>()[0] == 0 &&
                        positions.data_ptr<int32_t>()[parents] == nnz
                  : positions.data_ptr<int64_t>()[0] == 0 &&
                        positions.data_ptr<int64_t>()[parents] == nnz;
              if (!ends_ok) return true;
              // The parameter layout of the call boundary's CSR check (checked_csr_view).
              scorch_native::AbiStructEntry want;
              want.add(coordinates);
              want.add(positions);
              want.params = {scorch_native::AbiCheckCompressed, parents, extent, nnz,
                             require_sorted ? 1 : 0};
              return scorch_native::abi_screen_through_memo(std::move(want), [&] {
                if (positions.dtype() == torch::kInt32)
                  return scorch_native::abi_screen_compressed_typed<int32_t>(
                      positions.data_ptr<int32_t>(), coordinates.data_ptr<int32_t>(),
                      parents, nnz, extent, require_sorted, grain);
                return scorch_native::abi_screen_compressed_typed<int64_t>(
                    positions.data_ptr<int64_t>(), coordinates.data_ptr<int64_t>(),
                    parents, nnz, extent, require_sorted, grain);
              });
            } catch (...) {
              return true;  // never turn a validation into a crash
            }
          },
          "Screen one compressed level: false = no violation, true = check it yourself",
          // The scan is O(nnz) and thread-split, and touches only tensor metadata and
          // raw data, so holding the interpreter lock across it would stall every other
          // Python thread for no reason.
          py::call_guard<py::gil_scoped_release>(),
          py::arg("positions"), py::arg("coordinates"), py::arg("extent"),
          py::arg("require_sorted") = true,
          py::arg("grain") = SCORCH_ABI_VALIDATE_GRAIN);

    // The class of one compressed level's spans (native_abi.h, AbiSpanClass): 0 strictly
    // increasing, 1 each coordinate once in some other order, 2 some coordinate twice in a span,
    // 3 spans or bounds malformed, or anything this function does not take (the caller then
    // checks the level itself). Kept per array identity and version, as the screen's verdicts are,
    // under the parameter layout of the call boundary's CSR check, so a class found here serves
    // the C entry point's question about the same arrays and the reverse.
    m.def("abi_classify_compressed_level",
          [](const torch::Tensor& positions, const torch::Tensor& coordinates,
             int64_t extent, int64_t grain) -> int {
            constexpr int kMalformed = (int)scorch_native::AbiSpanClass::kMalformed;
            try {
              if (!positions.defined() || !coordinates.defined()) return kMalformed;
              if (positions.device().type() != torch::kCPU ||
                  coordinates.device().type() != torch::kCPU) return kMalformed;
              if (!positions.is_contiguous() || !coordinates.is_contiguous()) return kMalformed;
              if (positions.dtype() != coordinates.dtype()) return kMalformed;
              if (positions.dtype() != torch::kInt32 && positions.dtype() != torch::kInt64)
                return kMalformed;
              const int64_t count = positions.numel();
              if (count < 1) return kMalformed;
              const int64_t parents = count - 1;
              const int64_t nnz = coordinates.numel();
              if (positions.dtype() == torch::kInt32 &&
                  nnz > (int64_t)std::numeric_limits<int32_t>::max())
                return kMalformed;
              const bool ends_ok = positions.dtype() == torch::kInt32
                  ? positions.data_ptr<int32_t>()[0] == 0 &&
                        positions.data_ptr<int32_t>()[parents] == nnz
                  : positions.data_ptr<int64_t>()[0] == 0 &&
                        positions.data_ptr<int64_t>()[parents] == nnz;
              if (!ends_ok) return kMalformed;
              scorch_native::AbiStructEntry entry;
              entry.add(coordinates);
              entry.add(positions);
              entry.params = {scorch_native::AbiCheckCompressed, parents, extent, nnz,
                              scorch_native::AbiSpanStrict};
              for (auto c : {scorch_native::AbiSpanClass::kStrict,
                             scorch_native::AbiSpanClass::kUnique,
                             scorch_native::AbiSpanClass::kRepeats}) {
                entry.params.back() = scorch_native::abi_span_order_of(c);
                if (scorch_native::abi_struct_hit(entry)) return (int)c;
              }
              const scorch_native::AbiSpanClass found =
                  positions.dtype() == torch::kInt32
                      ? scorch_native::abi_classify_compressed_typed<int32_t>(
                            positions.data_ptr<int32_t>(), coordinates.data_ptr<int32_t>(),
                            parents, nnz, extent, grain)
                      : scorch_native::abi_classify_compressed_typed<int64_t>(
                            positions.data_ptr<int64_t>(), coordinates.data_ptr<int64_t>(),
                            parents, nnz, extent, grain);
              if (found != scorch_native::AbiSpanClass::kMalformed) {
                entry.params.back() = scorch_native::abi_span_order_of(found);
                scorch_native::abi_struct_store(std::move(entry));
              }
              return (int)found;
            } catch (...) {
              return kMalformed;
            }
          },
          "Class of one compressed level's spans: 0 strictly increasing, 1 unique in another "
          "order, 2 a coordinate repeated, 3 malformed or not taken",
          py::call_guard<py::gil_scoped_release>(), py::arg("positions"),
          py::arg("coordinates"), py::arg("extent"),
          py::arg("grain") = SCORCH_ABI_VALIDATE_GRAIN);

    // Each span of a compressed level sorted by coordinate (native_abi.h, abi_sort_spans_typed):
    // (coordinates in ascending order within each span, perm, status), perm[q] being the position
    // in `coordinates` of the entry that lands at q, so values gathered with it are in the same
    // order. status 0: done, and no span repeats a coordinate, so this is the level's canonical
    // form; 1: some span repeats one (the canonical form sums them; use the general path); 2: the
    // spans or a coordinate are out of bounds. None for arrays this does not take.
    m.def("abi_sort_compressed_level",
          [](const torch::Tensor& positions, const torch::Tensor& coordinates, int64_t extent,
             int64_t grain) -> py::object {
            if (!positions.defined() || !coordinates.defined()) return py::none();
            if (positions.device().type() != torch::kCPU ||
                coordinates.device().type() != torch::kCPU) return py::none();
            if (!positions.is_contiguous() || !coordinates.is_contiguous()) return py::none();
            if (positions.dtype() != coordinates.dtype()) return py::none();
            if (positions.dtype() != torch::kInt32 && positions.dtype() != torch::kInt64)
              return py::none();
            if (positions.dim() != 1 || coordinates.dim() != 1 || positions.numel() < 1)
              return py::none();
            const int64_t parents = positions.numel() - 1;
            const int64_t nnz = coordinates.numel();
            torch::Tensor sorted = torch::empty_like(coordinates);
            torch::Tensor perm = torch::empty({nnz}, torch::dtype(torch::kInt64));
            int status;
            {
              py::gil_scoped_release release;
              if (positions.dtype() == torch::kInt32) {
                status = scorch_native::abi_sort_spans_typed<int32_t>(
                    positions.data_ptr<int32_t>(), coordinates.data_ptr<int32_t>(), parents,
                    nnz, extent, sorted.data_ptr<int32_t>(), perm.data_ptr<int64_t>(), grain);
              } else {
                status = scorch_native::abi_sort_spans_typed<int64_t>(
                    positions.data_ptr<int64_t>(), coordinates.data_ptr<int64_t>(), parents,
                    nnz, extent, sorted.data_ptr<int64_t>(), perm.data_ptr<int64_t>(), grain);
              }
            }
            return py::make_tuple(sorted, perm, status);
          },
          py::arg("positions"), py::arg("coordinates"), py::arg("extent"),
          py::arg("grain") = SCORCH_ABI_VALIDATE_GRAIN);

    // "every coordinate of this level lies in [0, extent)". Same contract. Stands in
    // for a min() and a max() reduction plus two device syncs in storage.py.
    m.def("abi_screen_bounds_level",
          [](const torch::Tensor& coordinates, int64_t extent,
             int64_t grain) -> bool {
            try {
              if (!coordinates.defined()) return true;
              if (coordinates.device().type() != torch::kCPU) return true;
              if (!coordinates.is_contiguous()) return true;
              const int64_t n = coordinates.numel();
              if (n == 0) return false;  // nothing to violate; matches storage.py
              if (coordinates.dtype() != torch::kInt32 &&
                  coordinates.dtype() != torch::kInt64)
                return true;
              // The parameter layout of the call boundary's per-level COO check.
              scorch_native::AbiStructEntry want;
              want.add(coordinates);
              want.params = {scorch_native::AbiCheckBounds, extent, n};
              return scorch_native::abi_screen_through_memo(std::move(want), [&] {
                if (coordinates.dtype() == torch::kInt32)
                  return scorch_native::abi_screen_bounds_typed<int32_t>(
                      coordinates.data_ptr<int32_t>(), n, extent, grain);
                return scorch_native::abi_screen_bounds_typed<int64_t>(
                    coordinates.data_ptr<int64_t>(), n, extent, grain);
              });
            } catch (...) {
              return true;
            }
          },
          "Screen one level's coordinate bounds: false = every coordinate is in range",
          py::call_guard<py::gil_scoped_release>(),
          py::arg("coordinates"), py::arg("extent"),
          py::arg("grain") = SCORCH_ABI_VALIDATE_GRAIN);

    // "COO coordinates ascend strictly lexicographically across the levels, in level
    // order": no tuple is smaller than, or equal to, the one before it.
    //
    // This one replaces the worst loop in the validator: the COO branch of
    // `_validate_index_storage` called .tolist() on every mode's index array and then
    // iterated over every NONZERO in Python, building two tuples per iteration. That
    // measured 0.40 us per nonzero -- 159 ms to wrap a 400,000-nonzero COO tensor --
    // and it is per nonzero, where the compressed loop it sat beside was per row.
    //
    // The comparison is the same one the Python loop performs: the first level that
    // differs decides, so this is a lexicographic test over the levels in order, not a
    // per-level ordering test. An equal tuple (one coordinate stored twice) is flagged.
    m.def("abi_screen_lex_levels",
          [](const std::vector<torch::Tensor>& levels, int64_t n,
             int64_t grain) -> bool {
            try {
              if (levels.empty()) return false;
              if (n <= 1) return false;
              const auto width = levels.front().dtype();
              for (const auto& level : levels) {
                if (!level.defined()) return true;
                if (level.device().type() != torch::kCPU) return true;
                if (!level.is_contiguous()) return true;
                if (level.dtype() != width) return true;
                if (level.numel() < n) return true;  // never read past an array
              }
              if (width != torch::kInt32 && width != torch::kInt64) return true;
              // The parameter layout of the call boundary's COO order check.
              scorch_native::AbiStructEntry want;
              for (const auto& level : levels) want.add(level);
              want.params = {scorch_native::AbiCheckLexStrict, n};
              return scorch_native::abi_screen_through_memo(std::move(want), [&] {
                if (width == torch::kInt32) {
                  std::vector<const int32_t*> data;
                  data.reserve(levels.size());
                  for (const auto& level : levels)
                    data.push_back(level.data_ptr<int32_t>());
                  return scorch_native::abi_screen_lex_typed<int32_t>(data, n, grain);
                }
                std::vector<const int64_t*> data;
                data.reserve(levels.size());
                for (const auto& level : levels)
                  data.push_back(level.data_ptr<int64_t>());
                return scorch_native::abi_screen_lex_typed<int64_t>(data, n, grain);
              });
            } catch (...) {
              return true;
            }
          },
          "Screen COO lexicographic order: false = the coordinates strictly ascend",
          py::call_guard<py::gil_scoped_release>(),
          py::arg("levels"), py::arg("n"),
          py::arg("grain") = SCORCH_ABI_VALIDATE_GRAIN);

    // A resolved CSR x dense product (see plan.h). Built once per (operand,
    // free dimension) by scorch._core.plan and then invoked directly, so a repeated
    // matmul is one Python->C++ hop instead of a full re-resolution. `run`
    // returns None rather than raising when the call is outside what the plan
    // was built for; the caller falls back to the ordinary dispatch.
    py::class_<scorch_native::SpmmCsrPlan>(m, "SpmmCsrPlan")
      .def("run", &scorch_native::SpmmCsrPlan::run,
           "Serve this product, or return None to defer to the ordinary path",
           py::arg("a_values"), py::arg("b"), py::arg("nthreads") = -1,
           py::arg("atparallel") = false)
      .def("run_csr", &scorch_native::SpmmCsrPlan::run_csr,
           "run, for a torch sparse CSR operand: its current index arrays must be the "
           "ones the plan was built from, or the plan declines",
           py::arg("positions"), py::arg("coordinates"), py::arg("a_values"),
           py::arg("b"), py::arg("nthreads") = -1, py::arg("atparallel") = false)
      .def("run_gathered", &scorch_native::SpmmCsrPlan::run_gathered,
           "run, with a_values first set to src[perm[q]] for every nonzero q (by the "
           "product's team, where a v2 product has one); None where `run` would decline",
           py::arg("a_values"), py::arg("src"), py::arg("perm"), py::arg("b"),
           py::arg("nthreads") = -1, py::arg("atparallel") = false)
      .def_property_readonly("kind", &scorch_native::SpmmCsrPlan::kind)
      .def_property_readonly("rows", &scorch_native::SpmmCsrPlan::rows)
      .def_property_readonly("cols", &scorch_native::SpmmCsrPlan::cols)
      .def_property_readonly("nnz", &scorch_native::SpmmCsrPlan::nnz)
      .def_property_readonly("free_dim", &scorch_native::SpmmCsrPlan::free_dim)
      .def_property_readonly("served", &scorch_native::SpmmCsrPlan::served)
      .def_property_readonly("empty_rows", &scorch_native::SpmmCsrPlan::empty_rows)
      .def_property_readonly("borrows", &scorch_native::SpmmCsrPlan::borrows)
      .def_property_readonly("team_fills", &scorch_native::SpmmCsrPlan::team_fills)
      .def_property_readonly("wide_rows", &scorch_native::SpmmCsrPlan::wide_rows)
      .def_property_readonly("wide_segments", &scorch_native::SpmmCsrPlan::wide_segments);
    // A torch CSR operand's record that its transposed product A^T @ M is served by a carrier's
    // plan (planned_matmul.h): what the C entry serves x @ A from. Made by planned_matmul_gathered.
    py::class_<scorch_native::TransposedProductPlan>(m, "TransposedProductPlan")
      .def_property_readonly("served", &scorch_native::TransposedProductPlan::served)
      .def_property_readonly("free_dim", &scorch_native::TransposedProductPlan::free_dim)
      .def_property_readonly("buffer", &scorch_native::TransposedProductPlan::buffer);
    // The kernels the gradient of a sparse x dense product needs beyond the SpMM itself
    // (sparse_grad.h, used by scorch/_core/autograd.py). They trust index arrays the caller has
    // screened, and gather_values a permutation csr_transpose produced.
    m.def("csr_transpose", &scorch_native::csr_transpose,
          "The CSR transpose of an m x n CSR structure: (positions, coordinates, perm), where "
          "nonzero q of the transpose is nonzero perm[q] of the original",
          py::call_guard<py::gil_scoped_release>(), py::arg("positions"),
          py::arg("coordinates"), py::arg("cols"));
    m.def("sddmm_csr", &scorch_native::sddmm_csr,
          "out[q] = x[i, :] . y[coordinates[q], :] for every stored q of row i (SDDMM)",
          py::call_guard<py::gil_scoped_release>(), py::arg("positions"),
          py::arg("coordinates"), py::arg("x"), py::arg("y"), py::arg("nthreads") = -1,
          py::arg("atparallel") = false);
    m.def("planned_matmul_gathered", &scorch_native::planned_matmul_gathered,
          "a @ b by a's plan, a's values first set to src[perm[q]] (SpmmCsrPlan::run_gathered); "
          "None when no plan serves it. A torch CSR `owner` whose transpose `a` carries is given "
          "a TransposedProductPlan for a served product",
          py::arg("a"), py::arg("b"), py::arg("src"), py::arg("perm"),
          py::arg("owner") = py::none());
    m.def("gather_values", &scorch_native::gather_values,
          "out[q] = values[perm[q]]: the values of a CSR transpose, with csr_transpose's perm",
          py::call_guard<py::gil_scoped_release>(), py::arg("values"), py::arg("perm"),
          py::arg("out"), py::arg("nthreads") = -1);
    m.def("make_spmm_csr_plan", &scorch_native::make_spmm_csr_plan,
          "Build a CSR x dense plan, or None when one cannot serve this shape",
          py::arg("kind"), py::arg("A_shape"), py::arg("A_mode_indices"),
          py::arg("A_values"), py::arg("free_dim"), py::arg("panel_free") = 0,
          py::arg("panel_contraction") = 0, py::arg("borrow") = false,
          py::arg("pin_values") = false);
    // scorch.matmul's planned fast path in C (planned_matmul.h). ops.py binds what this
    // returns as `matmul`; every call it does not serve goes to `ordinary` unchanged.
    scorch_native::planned_matmul_state().ordinary_spmm[0] = &spmm_csr_v2_ordinary<float>;
    scorch_native::planned_matmul_state().ordinary_spmm[1] = &spmm_csr_v2_ordinary<double>;
    // Which of those the C entry point may call itself, and the gate float32 must clear.
    m.def("set_planned_matmul_ordinary", &scorch_native::set_planned_matmul_ordinary,
          "Let the C entry point make a torch CSR operand's unplanned product",
          py::arg("tiling_candidate"), py::arg("float32"), py::arg("float64"),
          py::arg("screen_grain"));
    // For tests: how many products planned_matmul_torch_ordinary has made.
    m.def("planned_matmul_ordinary_served",
          [] { return scorch_native::planned_matmul_state().ordinary_served; });
    // Two torch CSR operands' product as a torch sparse CSR tensor: what ops.matmul returns for
    // it, and what the C entry point makes itself (planned_matmul_torch_spgemm) at the dtypes
    // set_planned_matmul_spgemm names.
    m.def("spgemm_csr_torch_result", &spgemm_csr_torch_result,
          "C = A @ B for two CSR operands' arrays, as a torch sparse CSR tensor; a row's "
          "coordinates need not be in order",
          py::call_guard<py::gil_scoped_release>(), py::arg("a_positions"),
          py::arg("a_coordinates"), py::arg("a_values"), py::arg("b_positions"),
          py::arg("b_coordinates"), py::arg("b_values"), py::arg("rows"), py::arg("inner"),
          py::arg("cols"), py::arg("int64_indices"));
    scorch_native::planned_matmul_state().ordinary_spgemm = &spgemm_csr_torch_result;
    // The same product's two phases, for the numeric-only kernel's tests and grid.
    m.def("spgemm_csr_symbolic", &spgemm_csr_symbolic,
          "(positions, coordinates) of C = A @ B's structure, rows sorted and distinct",
          py::call_guard<py::gil_scoped_release>(), py::arg("a_positions"),
          py::arg("a_coordinates"), py::arg("a_values"), py::arg("b_positions"),
          py::arg("b_coordinates"), py::arg("b_values"), py::arg("rows"), py::arg("inner"),
          py::arg("cols"), py::arg("int64_indices"));
    m.def("spgemm_csr_numeric", &spgemm_csr_numeric,
          "C = A @ B's values for C's structure from spgemm_csr_symbolic over the same A and B",
          py::call_guard<py::gil_scoped_release>(), py::arg("a_positions"),
          py::arg("a_coordinates"), py::arg("a_values"), py::arg("b_positions"),
          py::arg("b_coordinates"), py::arg("b_values"), py::arg("c_positions"),
          py::arg("c_coordinates"), py::arg("rows"), py::arg("inner"), py::arg("cols"));
    m.def("spgemm_csr_numeric_result", &spgemm_csr_numeric_result,
          "The numeric phase's C = A @ B as a torch sparse CSR tensor, for the grid",
          py::call_guard<py::gil_scoped_release>(), py::arg("a_positions"),
          py::arg("a_coordinates"), py::arg("a_values"), py::arg("b_positions"),
          py::arg("b_coordinates"), py::arg("b_values"), py::arg("c_positions"),
          py::arg("c_coordinates"), py::arg("rows"), py::arg("inner"), py::arg("cols"),
          py::arg("copy_indices"));
    m.def("set_planned_matmul_spgemm",
          [](bool float32, bool float64, bool int32, bool int64, bool int64_indices) {
            scorch_native::PlannedMatmul& s = scorch_native::planned_matmul_state();
            s.serve_spgemm[0] = float32;
            s.serve_spgemm[1] = float64;
            s.serve_spgemm[2] = int32;
            s.serve_spgemm[3] = int64;
            s.spgemm_int64_indices = int64_indices;
          },
          "Let the C entry point make two torch CSR operands' product at these value dtypes",
          py::arg("float32"), py::arg("float64"), py::arg("int32"), py::arg("int64"),
          py::arg("int64_indices"));
    // For tests: how many products planned_matmul_torch_spgemm has made.
    m.def("planned_matmul_spgemm_served",
          [] { return scorch_native::planned_matmul_state().spgemm_served; });
    // The context variable schedule_force sets (scheduler._SCHEDULE_FORCE): while it holds a
    // schedule the C entry point serves no call (planned_matmul.h,
    // planned_matmul_schedule_forced). None unsets it.
    m.def("set_planned_matmul_schedule_force",
          [](py::object var) {
            if (!var.is_none() && !PyContextVar_CheckExact(var.ptr()))
              throw py::type_error("var must be a contextvars.ContextVar or None");
            scorch_native::planned_matmul_set(
                scorch_native::planned_matmul_state().schedule_force,
                var.is_none() ? nullptr : var.ptr());
          },
          "Make the C entry point hand every call to the Python function while a schedule is "
          "forced",
          py::arg("var"));
    // Called once, by the first schedule_force in the process, before the variable is set
    // (scheduler._ON_FIRST_SCHEDULE_FORCE): until then the C entry point reads no context
    // variable (planned_matmul.h, planned_matmul_schedule_forced).
    m.def("note_planned_matmul_schedule_force",
          [] {
            scorch_native::planned_matmul_state().schedule_force_seen.store(
                true, std::memory_order_relaxed);
          },
          "Make the C entry point read the forced schedule from now on");
    // For tests: whether note_planned_matmul_schedule_force has been called.
    m.def("planned_matmul_schedule_force_seen", [] {
      return scorch_native::planned_matmul_state().schedule_force_seen.load(
          std::memory_order_relaxed);
    });
    m.def("install_planned_matmul", &scorch_native::install_planned_matmul,
          "Build the C callable ops.py binds as matmul",
          py::arg("ordinary"), py::arg("stensor_type"), py::arg("tensor_type"),
          py::arg("generation"), py::arg("enabled"), py::arg("plans_attr"),
          py::arg("seen_attr"), py::arg("max_plans"), py::arg("probed_kw"),
          py::arg("match_host_threads"), py::arg("atparallel"), py::arg("module"),
          py::arg("doc"));
    // The backward of a planned product the C entry records for autograd (planned_matmul.h,
    // PlannedMatmulGrad); None withdraws it, and such products go to the Python function.
    m.def("set_planned_matmul_backward",
          [](py::object fn) {
            if (!fn.is_none() && !PyCallable_Check(fn.ptr()))
              throw py::type_error("fn must be callable or None");
            scorch_native::planned_matmul_set(scorch_native::planned_matmul_state().mm_backward,
                                              fn.is_none() ? nullptr : fn.ptr());
          },
          "Install autograd.planned_mm_backward for the C entry's recorded products",
          py::arg("fn"));
    // x @ A for a torch CSR A (planned_matmul.h, planned_matmul_torch_right): the backward of the
    // product PlannedMatmulGradT records, and the state key an operand's TransposedProductPlans
    // live under. None withdraws both, and every x @ A goes to the Python function.
    m.def("set_planned_matmul_right",
          [](py::object fn, py::object tplans_attr) {
            scorch_native::PlannedMatmul& s = scorch_native::planned_matmul_state();
            if (fn.is_none()) {
              scorch_native::planned_matmul_set(s.mm_t_backward, nullptr);
              Py_CLEAR(s.tplans_attr);
              return;
            }
            if (!PyCallable_Check(fn.ptr())) throw py::type_error("fn must be callable or None");
            if (!PyUnicode_Check(tplans_attr.ptr())) throw py::type_error("tplans_attr must be a str");
            PyObject* name = tplans_attr.ptr();
            Py_INCREF(name);
            PyUnicode_InternInPlace(&name);
            Py_XSETREF(s.tplans_attr, name);
            scorch_native::planned_matmul_set(s.mm_t_backward, fn.ptr());
          },
          "Install autograd.planned_mm_t_backward and plan.TRANSPOSED_PLANS_ATTR, so the C entry "
          "serves x @ A for a torch CSR A whose transposed product has a plan",
          py::arg("fn"), py::arg("tplans_attr") = py::none());

    py::class_<Tensor>(m, "Tensor")
      .def_readonly("storage", &Tensor::storage);
    py::class_<TensorStorage>(m, "TensorStorage")
      .def_readonly("value", &TensorStorage::value)
      .def_readonly("index", &TensorStorage::index);
    py::class_<TensorIndex>(m, "TensorIndex")
      .def_readonly("mode_indices", &TensorIndex::mode_indices);
  }
}
