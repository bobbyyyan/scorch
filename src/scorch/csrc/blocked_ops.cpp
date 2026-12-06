// scorch_blocked: Scorch's kernels for block-sparse operands (bsr.h).
//
// A module of its own, compiled the first time a blocked operand needs it
// (scorch._core._native.load_blocked), so scorch_ops's code, and where its kernels sit in
// memory, is unchanged, and a program with no blocked tensor compiles nothing more.
//
// The bindings take the arrays of a BSR or BSC matrix as torch tensors and pass pointers
// to bsr.h: the compressed array (crow for BSR, ccol for BSC), the other index array (col
// or row), and the values as a (blocks, br, bc) tensor whose blocks are row-major (strides
// (br * bc, bc, 1)) or column-major (strides (br * bc, 1, br)); values with other strides
// are made contiguous first. The dense operand is used where it is when its rows are
// contiguous (unit stride along its last dimension), and copied otherwise.
#include <torch/extension.h>

#include <vector>

// The thread policy (scorch_policy.h) as a generated kernel builds it: its state lives in
// scorch_ops, and the caller passes scorch_ops.thread_ceiling() for each call, which holds for
// the call's length (ceiling_scope).
#define SCORCH_KERNEL_RUNTIME 1
#include "scorch_policy.h"
#include "bsr.h"

namespace {

struct ceiling_scope {
  int previous;
  explicit ceiling_scope(int ceiling)
      : previous(scorch_call_thread_ceiling.load(std::memory_order_relaxed)) {
    scorch_call_thread_ceiling.store(ceiling, std::memory_order_relaxed);
  }
  ~ceiling_scope() { scorch_call_thread_ceiling.store(previous, std::memory_order_relaxed); }
};

// How the blocks of a (blocks, br, bc) values tensor are laid out: 0 row-major, 1
// column-major, -1 neither (then the caller makes it contiguous).
int block_inner(const torch::Tensor& values) {
  const int64_t br = values.size(1), bc = values.size(2);
  const int64_t block = br * bc;
  const bool step_ok = values.size(0) <= 1 || values.stride(0) == block;
  if (!step_ok) return -1;
  if ((br <= 1 || values.stride(1) == bc) && (bc <= 1 || values.stride(2) == 1)) return 0;
  if ((br <= 1 || values.stride(1) == 1) && (bc <= 1 || values.stride(2) == br)) return 1;
  return -1;
}

// A @ B into C, or (transposed_c) C^T, for A of block_rows x block_cols blocks of br x bc
// given by its compressed array, its other index array and its values (BSR, or BSC when
// by_columns), with blocks row-major or column-major (column_inner).
template <typename T, typename I>
void run(const torch::Tensor& compressed, const torch::Tensor& indices,
         const torch::Tensor& values, bool by_columns, bool column_inner, int64_t block_rows,
         int64_t block_cols, int64_t br, int64_t bc, const torch::Tensor& B, torch::Tensor& C,
         bool transposed_c) {
  const I* comp = compressed.data_ptr<I>();
  const I* idx = indices.data_ptr<I>();
  const T* vals = values.data_ptr<T>();
  const long blocks = (long)values.size(0);
  const bool vector = B.dim() == 1;
  const long k = vector ? 1 : (long)B.size(1);
  const long work = blocks * (long)br * (long)bc * k;
  const int nthreads = scorch_nthreads(work, block_rows);
  std::vector<I> crow, col, perm;
  const I* row_ptr = comp;
  const I* col_ptr = idx;
  const I* perm_ptr = nullptr;
  if (by_columns) {
    scorch_blocked::bsc_block_rows<I>(comp, idx, block_cols, block_rows, crow, col, perm,
                                      scorch_nthreads(blocks, block_cols));
    row_ptr = crow.data();
    col_ptr = col.data();
    perm_ptr = perm.data();
  }
  if (vector)
    scorch_blocked::bsr_matvec<T, I>(row_ptr, col_ptr, perm_ptr, vals, block_rows, (int)br,
                                     (int)bc, column_inner, B.data_ptr<T>(), C.data_ptr<T>(),
                                     nthreads);
  else
    scorch_blocked::bsr_matmul<T, I>(row_ptr, col_ptr, perm_ptr, vals, block_rows, (int)br,
                                     (int)bc, column_inner, B.data_ptr<T>(), (long)B.stride(0),
                                     k, C.data_ptr<T>(), (long)C.stride(0), transposed_c,
                                     nthreads);
}

// The checks both entries make, and the values as the kernels read them: inner is set to
// 0 (row-major blocks) or 1 (column-major); values with other strides are made contiguous.
torch::Tensor checked_values(const torch::Tensor& compressed, const torch::Tensor& indices,
                             torch::Tensor values, int64_t rows, int64_t cols,
                             const torch::Tensor& dense, int64_t thread_ceiling, int& inner) {
  TORCH_CHECK(thread_ceiling > 0, "block_matmul: thread_ceiling must be positive");
  TORCH_CHECK(values.dim() == 3, "block_matmul: values must be (blocks, br, bc)");
  const int64_t br = values.size(1), bc = values.size(2);
  TORCH_CHECK(br > 0 && bc > 0 && rows % br == 0 && cols % bc == 0,
              "block_matmul: the shape must be a multiple of the block size");
  TORCH_CHECK(dense.dim() == 1 || dense.dim() == 2,
              "block_matmul: the dense operand must be a vector or a matrix");
  TORCH_CHECK(dense.scalar_type() == values.scalar_type(),
              "block_matmul: the dense operand and the values must have one dtype");
  TORCH_CHECK(compressed.scalar_type() == indices.scalar_type(),
              "block_matmul: the index arrays must have one dtype");
  TORCH_CHECK(compressed.is_contiguous() && indices.is_contiguous(),
              "block_matmul: the index arrays must be contiguous");
  inner = block_inner(values);
  if (inner < 0) {
    values = values.contiguous();
    inner = 0;
  }
  return values;
}

template <typename F>
void dispatch(const torch::Tensor& values, const torch::Tensor& compressed, F body) {
  AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "block_matmul", [&] {
    if (compressed.scalar_type() == torch::kInt32)
      body(scalar_t(0), int32_t(0));
    else
      body(scalar_t(0), int64_t(0));
  });
}

}  // namespace

// A @ B for a BSR (by_columns = false) or BSC (by_columns = true) matrix A of rows x cols
// with blocks of br x bc, and a dense B of cols rows (a vector, or a matrix of k columns).
// rows and cols are multiples of br and bc. thread_ceiling is scorch_ops.thread_ceiling(), the
// most workers a team may have. Returns a new dense tensor of rows (x k).
torch::Tensor block_matmul(torch::Tensor compressed, torch::Tensor indices, torch::Tensor values,
                           int64_t rows, int64_t cols, bool by_columns, torch::Tensor B,
                           int64_t thread_ceiling) {
  int inner = 0;
  values = checked_values(compressed, indices, values, rows, cols, B, thread_ceiling, inner);
  TORCH_CHECK(B.size(0) == cols, "block_matmul: B has ", B.size(0), " rows, A has ", cols,
              " columns");
  const ceiling_scope scope((int)thread_ceiling);
  if (B.stride(-1) != 1 || (B.dim() == 2 && B.stride(0) < B.size(1))) B = B.contiguous();
  const int64_t br = values.size(1), bc = values.size(2);
  torch::Tensor C = B.dim() == 1 ? torch::empty({rows}, B.options())
                                 : torch::empty({rows, B.size(1)}, B.options());
  if (rows == 0 || (B.dim() == 2 && B.size(1) == 0)) return C;
  dispatch(values, compressed, [&](auto t, auto i) {
    run<decltype(t), decltype(i)>(compressed, indices, values, by_columns, inner == 1, rows / br,
                                  cols / bc, br, bc, B, C, false);
  });
  return C;
}

// X @ A for a dense X (a vector of rows entries, or a matrix of m x rows) and A as for
// block_matmul. Computed as (A^T @ X^T)^T: A^T is read from A's own arrays (a BSR matrix's
// transpose is a BSC one with each block transposed, and the other way round), X^T is
// packed once, row-major, and the kernel stores the result transposed, so it comes out
// row-major. Returns a new dense tensor of (m x) cols.
torch::Tensor dense_block_matmul(torch::Tensor X, torch::Tensor compressed, torch::Tensor indices,
                                 torch::Tensor values, int64_t rows, int64_t cols,
                                 bool by_columns, int64_t thread_ceiling) {
  int inner = 0;
  values = checked_values(compressed, indices, values, rows, cols, X, thread_ceiling, inner);
  TORCH_CHECK(X.size(-1) == rows, "dense_block_matmul: X has ", X.size(-1), " columns, A has ",
              rows, " rows");
  const ceiling_scope scope((int)thread_ceiling);
  const int64_t br = values.size(1), bc = values.size(2);
  // A^T: blocks of bc x br; its block rows are A's block columns.
  const bool transposed_by_columns = !by_columns;
  const bool transposed_inner = inner == 0;  // a row-major block read as its transpose
  if (X.dim() == 1) {
    torch::Tensor x = X.stride(0) == 1 ? X : X.contiguous();
    torch::Tensor y = torch::empty({cols}, X.options());
    if (cols == 0) return y;
    dispatch(values, compressed, [&](auto t, auto i) {
      run<decltype(t), decltype(i)>(compressed, indices, values, transposed_by_columns,
                                    transposed_inner, cols / bc, rows / br, bc, br, x, y, false);
    });
    return y;
  }
  const int64_t m = X.size(0);
  torch::Tensor Y = torch::empty({m, cols}, X.options());
  if (m == 0 || cols == 0) return Y;
  torch::Tensor Xt = X.t().contiguous();  // rows x m, row-major
  dispatch(values, compressed, [&](auto t, auto i) {
    run<decltype(t), decltype(i)>(compressed, indices, values, transposed_by_columns,
                                  transposed_inner, cols / bc, rows / br, bc, br, Xt, Y, true);
  });
  return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("block_matmul", &block_matmul, py::arg("compressed"), py::arg("indices"),
        py::arg("values"), py::arg("rows"), py::arg("cols"), py::arg("by_columns"),
        py::arg("B"), py::arg("thread_ceiling"),
        "A @ B for a BSR or BSC matrix A, read block by block (bsr.h)");
  m.def("dense_block_matmul", &dense_block_matmul, py::arg("X"), py::arg("compressed"),
        py::arg("indices"), py::arg("values"), py::arg("rows"), py::arg("cols"),
        py::arg("by_columns"), py::arg("thread_ceiling"),
        "X @ A for a dense X and a BSR or BSC matrix A, as (A^T @ X^T)^T (bsr.h)");
}
