#pragma once

// The products of scorch_blocked as scorch_ops's C entry point (planned_matmul.h) calls them:
// the product of a blocked matrix with a dense one, for a product's forward and its dense
// operand's gradient, and the products sampled at the blocks, for its values' gradient.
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
constexpr int64_t kVersion = 2;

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

struct BlockedProducts {
  int64_t version;
  Product product;
  Sddmm sddmm;
};

}  // namespace scorch_blocked_abi
