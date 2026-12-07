#pragma once

// The kernels of scorch_blocked that scorch_ops calls: for scorch.matmul's C entry point
// (planned_matmul.h), the product of a blocked matrix with a dense one, for a product's forward
// and its dense operand's gradient, and the products sampled at the blocks, for its values'
// gradient; for a blocked STensor's arithmetic operators in C (blocked_operators.h), the maps
// of its values by a number, the sum and the elementwise product of two blocked matrices, and
// the elementwise product of one with a dense matrix.
//
// scorch_blocked is a module of its own, compiled the first time a blocked operand needs it, so
// scorch_ops cannot link against it. When it loads, Python hands scorch_ops a capsule holding a
// BlockedProducts (blocked._kernels): the address of the function below and the version of this
// layout, which scorch_ops refuses unless it is the one it was compiled with. Both modules are
// built against the same PyTorch in one process, so at::Tensor passes between them as it passes
// between any two extensions.

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace scorch_blocked_abi {

// The layout's version: raise it with any change to BlockedProducts or to Product's arguments.
constexpr int64_t kVersion = 3;

// The capsule's name.
constexpr const char* kCapsuleName = "scorch_blocked.products";

// A @ dense (dense_left false) or dense @ A (dense_left true) for a BSR (by_columns false) or BSC
// (by_columns true) matrix A of rows x cols, as scorch_blocked's block_matmul and
// dense_block_matmul compute them, with the same checks.
//
// A's values are either a (blocks, br, bc) tensor, whose block size and order inside a block are
// read from its strides as the bindings read them (pass br = 0), or a flat contiguous tensor of
// blocks * br * bc values whose blocks are row-major, or column-major when column_inner (pass
// br, bc > 0). compressed and indices are contiguous arrays of one index dtype. order is null,
// or the three arrays (crow, col, perm) of block_order for this pattern, which a by-columns read
// of a matrix uses in place of a sort. thread_ceiling is scorch_ops's thread ceiling. Returns a
// new dense tensor.
using Product = at::Tensor (*)(bool dense_left, const at::Tensor& dense,
                               const at::Tensor& compressed, const at::Tensor& indices,
                               const at::Tensor& values, int64_t br, int64_t bc,
                               bool column_inner, int64_t rows, int64_t cols, bool by_columns,
                               int64_t thread_ceiling, const at::Tensor* order);

// x[i, :] . y[j, :] at each stored entry (i, j) of a BSR (by_columns false) or BSC (by_columns
// true) matrix of count blocks of br x bc, as scorch_blocked's block_sddmm computes it, with the
// same checks: count * br * bc values in storage order, each block row-major or, when
// column_inner, column-major. x has the matrix's rows and y its columns; both vectors, or both
// matrices of one width. Returns a new tensor.
using Sddmm = at::Tensor (*)(const at::Tensor& compressed, const at::Tensor& indices,
                             int64_t count, int64_t br, int64_t bc, bool column_inner,
                             bool by_columns, const at::Tensor& x, const at::Tensor& y,
                             int64_t thread_ceiling);

// A BSR or BSC matrix's arrays as blocked.kernel_arrays reads a storage: its compressed and index
// arrays as the storage holds them, and its flat contiguous values, one block of br x bc per
// entry of the index array, each block row-major or, when column_inner, column-major.
struct BlockArrays {
  const at::Tensor* compressed;
  const at::Tensor* indices;
  const at::Tensor* values;
  int64_t br;
  int64_t bc;
  bool column_inner;
};

// A matrix's values times c (op 0), divided by c (op 1) or negated (op 2), as scorch_blocked's
// scaled_values computes them, with the same checks: new values of the same length.
using ValueMap = at::Tensor (*)(const at::Tensor& values, double c, int64_t op,
                                int64_t thread_ceiling);

// alpha * A + beta * B (product false) or A * B (product true) for two BSR (or two BSC) matrices
// of one shape and block size, as scorch_blocked's block_sum and block_elementwise_product compute
// them from kernel_arrays' (count, br, bc) views of the values, with the same checks. extent is
// the number of distinct indices: block columns for BSR, block rows for BSC. Returns false when
// an index array is not ascending and distinct in a segment; otherwise sets out[0], out[1] and
// out[2] to what those bindings return: the result's compressed array, its index array and its
// (blocks, br, bc) values in A's order inside the blocks.
using Combine = bool (*)(bool product, const BlockArrays& a, const BlockArrays& b, double alpha,
                         double beta, int64_t extent, int64_t thread_ceiling, at::Tensor* out);

// A * D elementwise on A's blocks for a BSR (by_columns false) or BSC (by_columns true) matrix A of
// rows x cols and a dense D of rows x cols with any strides, as blocked.block_sample makes it
// (index arrays of two dtypes are read as int64): the (blocks, br, bc) values of the product in
// A's order inside the blocks.
using Sample = at::Tensor (*)(const BlockArrays& a, int64_t rows, int64_t cols, bool by_columns,
                              const at::Tensor& D, int64_t thread_ceiling);

struct BlockedProducts {
  int64_t version;
  Product product;
  Sddmm sddmm;
  ValueMap value_map;
  Combine combine;
  Sample sample;
};

}  // namespace scorch_blocked_abi
