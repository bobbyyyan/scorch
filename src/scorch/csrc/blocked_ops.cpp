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

#include "blocked_abi.h"

// The thread policy (scorch_policy.h) as a generated kernel builds it: its state lives in
// scorch_ops, and the caller passes scorch_ops.thread_ceiling() for each call, which holds for
// the call's length (ceiling_scope).
#define SCORCH_KERNEL_RUNTIME 1
#include "scorch_policy.h"
#include "bsr.h"
#include "kept_buffer.h"
#include "transpose.h"

namespace {

// This thread's buffers for X @ A's temporaries (kept_buffer.h): X^T, and the product
// before its transpose when A is read in its stored order.
scorch_native::KeptBuffer& kept_operand() {
  thread_local scorch_native::KeptBuffer buffer;
  return buffer;
}

scorch_native::KeptBuffer& kept_product() {
  thread_local scorch_native::KeptBuffer buffer;
  return buffer;
}

// A rows x cols row-major tensor of options' dtype over `buffer`'s memory, valid until the
// buffer's next use, or a new tensor when the buffer cannot hold it.
torch::Tensor kept_or_new(scorch_native::KeptBuffer& buffer, int64_t rows, int64_t cols,
                          const torch::TensorOptions& options) {
  void* memory = buffer.get((size_t)rows * (size_t)cols * options.dtype().itemsize());
  if (memory == nullptr) return torch::empty({rows, cols}, options);
  return torch::from_blob(memory, {rows, cols}, options);
}

// dst = src^T for a matrix src with unit column stride, into dst with unit column stride, by
// transpose.h's blocked transpose (torch's strided copy of a transpose moves one element at a
// time: 2.1 us of a 3.8 us X @ A with a 16 x 256 float32 X on an Apple M5). It may split over
// torch's pool when the call may use more than one thread (scorch_thread_ceiling, under the
// ceiling the call set) and the transpose is large enough to repay the pool's wake.
// scorch_transpose_into's pool here: torch's intra-op pool, through ATen.
struct aten_pool {
  static int get_num_threads() { return at::get_num_threads(); }
  template <typename F>
  static void parallel_for(int64_t begin, int64_t end, int64_t grain, const F& f) {
    at::parallel_for(begin, end, grain, f);
  }
};

template <typename T>
void transpose_into(const torch::Tensor& src, torch::Tensor& dst) {
  scorch_transpose_into<T, aten_pool>(src.data_ptr<T>(), src.size(0), src.size(1),
                                      src.stride(0), dst.data_ptr<T>(), dst.stride(0),
                                      scorch_thread_ceiling() > 1 ? scorch_thread_ceiling() : -1);
}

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

// Whether a by-columns operand (BSC, or BSR read as its transpose) is read in its stored
// order (scatter) rather than sorted into block-row order (gather): method 1 gathers, 2
// scatters, 0 chooses: a vector product scatters, where each block adds to br entries of
// the result and the sort would cost more than the product; a matrix gathers, where the
// scatter reads and writes br x k entries of the result per block.
bool scatter_chosen(int method, bool vector) {
  if (method == 1) return false;
  if (method == 2) return true;
  return vector;
}

// A @ B into C, or (transposed_c) C^T, for A of block_rows x block_cols blocks of br x bc
// given by its compressed array, its other index array and its `blocks` blocks of values
// (BSR, or BSC when by_columns), with blocks row-major or column-major (column_inner): the
// values tensor's data, whatever its shape. order is null, or the three arrays of
// block_order for this pattern.
template <typename T, typename I>
void run(const torch::Tensor& compressed, const torch::Tensor& indices,
         const torch::Tensor& values, int64_t value_blocks, bool by_columns, bool column_inner,
         int64_t block_rows, int64_t block_cols, int64_t br, int64_t bc, const torch::Tensor& B,
         torch::Tensor& C, bool transposed_c, int method, const torch::Tensor* order) {
  const I* comp = compressed.data_ptr<I>();
  const I* idx = indices.data_ptr<I>();
  const T* vals = values.data_ptr<T>();
  const long blocks = (long)value_blocks;
  const bool vector = B.dim() == 1;
  const long k = vector ? 1 : (long)B.size(1);
  // The SpMM's team rule (spmm.h): work counts multiply-adds, at least SCORCH_GRAIN_SPMM
  // of it per worker, and at most one worker per block row. A matrix's k is floored at
  // one cache line of float32 (16), as the SpMM floors it; a vector's work is its stored
  // values, since a vector product reads one value per multiply-add (measured on an
  // Apple M5: a 16-column count gave a 4 x 4-block product of 52,736 values five workers,
  // 3.3x slower than one).
  const long k_eff = vector ? 1L : (k < 16 ? 16L : k);
  const long work = blocks * (long)br * (long)bc * k_eff;
  const int nthreads =
      scorch_nthreads(work, block_rows, SCORCH_GRAIN_SPMM, 1, SCORCH_SPMM_ROWS_PER_THREAD);
  if (by_columns && scatter_chosen(method, vector)) {
    // A read in its stored order (bsr.h, scatter): its segments are its block columns,
    // the rows of C each block adds to are its block rows. An element of a block, along
    // C's rows (r) and B's rows (c), is v[r * bc + c] for row-major blocks.
    if (transposed_c) {
      torch::Tensor Ct = kept_or_new(kept_product(), block_rows * br, k, B.options());
      scorch_blocked::scatter_matmul<T, I>(comp, idx, vals, block_cols, block_rows * br,
                                           (int)br, (int)bc, !column_inner, B.data_ptr<T>(),
                                           (long)B.stride(0), k, Ct.data_ptr<T>(),
                                           (long)Ct.stride(0), nthreads);
      transpose_into<T>(Ct, C);
    } else {
      scorch_blocked::scatter_matmul<T, I>(
          comp, idx, vals, block_cols, block_rows * br, (int)br, (int)bc, !column_inner,
          B.data_ptr<T>(), vector ? -1L : (long)B.stride(0), k, C.data_ptr<T>(),
          vector ? 1L : (long)C.stride(0), nthreads);
    }
    return;
  }
  std::vector<I> crow, col, perm;
  const I* row_ptr = comp;
  const I* col_ptr = idx;
  const I* perm_ptr = nullptr;
  if (by_columns && order != nullptr) {
    // The block-row order block_order made for this pattern, kept by the caller.
    TORCH_CHECK(order[0].scalar_type() == compressed.scalar_type() &&
                    order[1].scalar_type() == compressed.scalar_type() &&
                    order[2].scalar_type() == compressed.scalar_type() &&
                    order[0].is_contiguous() && order[1].is_contiguous() &&
                    order[2].is_contiguous() && order[0].numel() == block_rows + 1 &&
                    order[1].numel() == blocks && order[2].numel() == blocks,
                "block_matmul: order must be block_order's (crow, col, perm) for this pattern");
    row_ptr = order[0].data_ptr<I>();
    col_ptr = order[1].data_ptr<I>();
    perm_ptr = order[2].data_ptr<I>();
  } else if (by_columns) {
    scorch_blocked::bsc_block_rows<I>(comp, idx, block_cols, block_rows, crow, col, perm,
                                      nthreads);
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

// A tensor as the kernels read it, through its data pointer: one whose memory holds the values
// it has. A tensor with PyTorch's negative or conjugate bit set holds them unnegated
// (unconjugated) and applies the bit when read through PyTorch (the real part of a conjugated
// complex tensor's imaginary part has the negative bit, for one); such a tensor is resolved
// into a new one, as torch's own kernels resolve it.
torch::Tensor as_stored(const torch::Tensor& t) {
  return t.is_neg() || t.is_conj() ? t.resolve_conj().resolve_neg() : t;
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
  values = as_stored(values);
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

// The block-row order of a block matrix read by columns: (crow, col, perm) over the
// other_blocks blocks along the dimension its indices name, perm[p] being the stored
// position of the p-th block in that order (bsr.h, bsc_block_rows). It depends on the
// pattern alone, so a caller that keeps it passes it to block_matmul or dense_block_matmul
// as `order` in place of the sort a gathered by-columns read makes on every call: a BSC
// matrix times a dense one, a dense one times a BSR matrix, and a BSR matrix's transpose
// in a gradient.
py::tuple block_order(torch::Tensor compressed, torch::Tensor indices, int64_t other_blocks,
                      int64_t thread_ceiling) {
  TORCH_CHECK(thread_ceiling > 0, "block_order: thread_ceiling must be positive");
  TORCH_CHECK(compressed.scalar_type() == indices.scalar_type() &&
                  (compressed.scalar_type() == torch::kInt32 ||
                   compressed.scalar_type() == torch::kInt64),
              "block_order: the index arrays must be int32 or int64, of one dtype");
  TORCH_CHECK(compressed.dim() == 1 && compressed.numel() > 0 && indices.dim() == 1 &&
                  other_blocks >= 0,
              "block_order: compressed and indices must be one-dimensional");
  compressed = compressed.contiguous();
  indices = indices.contiguous();
  const ceiling_scope scope((int)thread_ceiling);
  const long nseg = (long)compressed.numel() - 1;
  const long blocks = (long)indices.numel();
  // A count and a placement per block: the SpMM's rule with one unit of work per block.
  const int nthreads =
      scorch_nthreads(blocks, nseg, SCORCH_GRAIN_SPMM, 1, SCORCH_SPMM_ROWS_PER_THREAD);
  py::tuple result;
  auto body = [&](auto index_zero) {
    using I = decltype(index_zero);
    std::vector<I> crow, col, perm;
    scorch_blocked::bsc_block_rows<I>(compressed.data_ptr<I>(), indices.data_ptr<I>(), nseg,
                                      (long)other_blocks, crow, col, perm, nthreads);
    auto tensor_of = [&](const std::vector<I>& v) {
      torch::Tensor out = torch::empty({(int64_t)v.size()}, compressed.options());
      if (!v.empty()) std::memcpy(out.data_ptr<I>(), v.data(), sizeof(I) * v.size());
      return out;
    };
    result = py::make_tuple(tensor_of(crow), tensor_of(col), tensor_of(perm));
  };
  if (compressed.scalar_type() == torch::kInt32)
    body(int32_t(0));
  else
    body(int64_t(0));
  return result;
}

// Defined with the bindings below; the capsule's sddmm calls it.
torch::Tensor block_sddmm(torch::Tensor compressed, torch::Tensor indices, int64_t count,
                          int64_t br, int64_t bc, bool column_inner, bool by_columns,
                          torch::Tensor X, torch::Tensor Y, int64_t thread_ceiling);

namespace {

// The order a binding was given: null for none, else its three arrays.
const torch::Tensor* order_of(const std::vector<torch::Tensor>& order, const char* name) {
  if (order.empty()) return nullptr;
  TORCH_CHECK(order.size() == 3, name,
              ": order must be block_order's (crow, col, perm) for this pattern");
  return order.data();
}

// A @ B, after the checks, for A's arrays, its `blocks` blocks of br x bc values (any shape;
// row-major blocks, or column-major when column_inner) and B a vector or a matrix of cols rows.
torch::Tensor product(const torch::Tensor& compressed, const torch::Tensor& indices,
                      const torch::Tensor& values, int64_t blocks, int64_t br, int64_t bc,
                      bool column_inner, int64_t rows, int64_t cols, bool by_columns,
                      torch::Tensor B, int64_t thread_ceiling, int method,
                      const torch::Tensor* order) {
  TORCH_CHECK(B.size(0) == cols, "block_matmul: B has ", B.size(0), " rows, A has ", cols,
              " columns");
  const ceiling_scope scope((int)thread_ceiling);
  B = as_stored(B);
  if (B.stride(-1) != 1 || (B.dim() == 2 && B.stride(0) < B.size(1))) B = B.contiguous();
  torch::Tensor C = B.dim() == 1 ? torch::empty({rows}, B.options())
                                 : torch::empty({rows, B.size(1)}, B.options());
  if (rows == 0 || (B.dim() == 2 && B.size(1) == 0)) return C;
  dispatch(values, compressed, [&](auto t, auto i) {
    run<decltype(t), decltype(i)>(compressed, indices, values, blocks, by_columns, column_inner,
                                  rows / br, cols / bc, br, bc, B, C, false, method, order);
  });
  return C;
}

// X @ A, after the checks, for A as product takes it and X a vector of rows entries or a
// matrix of m x rows. Computed as (A^T @ X^T)^T: A^T is read from A's own arrays (a BSR
// matrix's transpose is a BSC one with each block transposed, and the other way round), X^T is
// packed once, row-major, and the kernel stores the result transposed, so it comes out
// row-major.
torch::Tensor dense_product(const torch::Tensor& X_given, const torch::Tensor& compressed,
                            const torch::Tensor& indices, const torch::Tensor& values,
                            int64_t blocks, int64_t br, int64_t bc, bool column_inner,
                            int64_t rows, int64_t cols, bool by_columns, int64_t thread_ceiling,
                            int method, const torch::Tensor* order) {
  const torch::Tensor X = as_stored(X_given);
  TORCH_CHECK(X.size(-1) == rows, "dense_block_matmul: X has ", X.size(-1), " columns, A has ",
              rows, " rows");
  const ceiling_scope scope((int)thread_ceiling);
  // A^T: blocks of bc x br; its block rows are A's block columns.
  const bool transposed_by_columns = !by_columns;
  // A row-major block read as its transpose. A block of one row or one column is row-major
  // either way, and is read as one, as a product given A^T's blocks reads it (block_inner):
  // v @ A then sums each block's row before adding it, as A^T @ v does, so the two give the
  // same bits.
  const bool transposed_inner = !column_inner && br > 1 && bc > 1;
  if (X.dim() == 1) {
    torch::Tensor x = X.stride(0) == 1 ? X : X.contiguous();
    torch::Tensor y = torch::empty({cols}, X.options());
    if (cols == 0) return y;
    dispatch(values, compressed, [&](auto t, auto i) {
      run<decltype(t), decltype(i)>(compressed, indices, values, blocks, transposed_by_columns,
                                    transposed_inner, cols / bc, rows / br, bc, br, x, y, false,
                                    method, order);
    });
    return y;
  }
  const int64_t m = X.size(0);
  torch::Tensor Y = torch::empty({m, cols}, X.options());
  if (m == 0 || cols == 0) return Y;
  // X^T, rows x m, row-major: X's own memory when X is the transpose of a row-major matrix,
  // else a copy (transpose_into when X's columns are unit-strided, torch's copy otherwise)
  // into the buffer this thread keeps for it.
  torch::Tensor Xt = X.t();
  const bool packed = !Xt.is_contiguous() && X.stride(1) == 1;
  if (!Xt.is_contiguous()) {
    torch::Tensor copy = kept_or_new(kept_operand(), rows, m, X.options());
    if (!packed) copy.copy_(Xt);
    Xt = copy;
  }
  dispatch(values, compressed, [&](auto t, auto i) {
    if (packed) transpose_into<decltype(t)>(X, Xt);
    run<decltype(t), decltype(i)>(compressed, indices, values, blocks, transposed_by_columns,
                                  transposed_inner, cols / bc, rows / br, bc, br, Xt, Y, true,
                                  method, order);
  });
  return Y;
}

// The products for scorch_ops's C entry point (blocked_abi.h, Product): the checks the
// bindings make, then the same cores.
at::Tensor products_entry(bool dense_left, const at::Tensor& dense, const at::Tensor& compressed,
                          const at::Tensor& indices, const at::Tensor& values, int64_t br,
                          int64_t bc, bool column_inner, int64_t rows, int64_t cols,
                          bool by_columns, int64_t thread_ceiling, const at::Tensor* order) {
  torch::Tensor vals = as_stored(values);
  int64_t blocks = 0;
  if (br <= 0) {
    int inner = 0;
    vals = checked_values(compressed, indices, values, rows, cols, dense, thread_ceiling, inner);
    br = vals.size(1);
    bc = vals.size(2);
    column_inner = inner == 1;
    blocks = vals.size(0);
  } else {
    TORCH_CHECK(thread_ceiling > 0, "block_matmul: thread_ceiling must be positive");
    TORCH_CHECK(bc > 0 && rows % br == 0 && cols % bc == 0,
                "block_matmul: the shape must be a multiple of the block size");
    TORCH_CHECK(values.dim() == 1 && values.is_contiguous() && values.numel() % (br * bc) == 0,
                "block_matmul: flat values must be contiguous whole blocks");
    TORCH_CHECK(dense.dim() == 1 || dense.dim() == 2,
                "block_matmul: the dense operand must be a vector or a matrix");
    TORCH_CHECK(dense.scalar_type() == values.scalar_type(),
                "block_matmul: the dense operand and the values must have one dtype");
    TORCH_CHECK(compressed.scalar_type() == indices.scalar_type(),
                "block_matmul: the index arrays must have one dtype");
    TORCH_CHECK(compressed.is_contiguous() && indices.is_contiguous(),
                "block_matmul: the index arrays must be contiguous");
    blocks = values.numel() / (br * bc);
    // A block of one row or one column is row-major too, as block_inner reads the bindings'
    // (blocks, br, bc) view of such values: the same code runs as from the bindings.
    column_inner = column_inner && br > 1 && bc > 1;
  }
  if (dense_left)
    return dense_product(dense, compressed, indices, vals, blocks, br, bc, column_inner, rows,
                         cols, by_columns, thread_ceiling, 0, order);
  return product(compressed, indices, vals, blocks, br, bc, column_inner, rows, cols, by_columns,
                 dense, thread_ceiling, 0, order);
}

at::Tensor sddmm_entry(const at::Tensor& compressed, const at::Tensor& indices, int64_t count,
                       int64_t br, int64_t bc, bool column_inner, bool by_columns,
                       const at::Tensor& x, const at::Tensor& y, int64_t thread_ceiling) {
  return block_sddmm(compressed, indices, count, br, bc, column_inner, by_columns, x, y,
                     thread_ceiling);
}

}  // namespace

// A @ B for a BSR (by_columns = false) or BSC (by_columns = true) matrix A of rows x cols
// with blocks of br x bc, and a dense B of cols rows (a vector, or a matrix of k columns).
// rows and cols are multiples of br and bc. thread_ceiling is scorch_ops.thread_ceiling(), the
// most workers a team may have. Returns a new dense tensor of rows (x k).
torch::Tensor block_matmul(torch::Tensor compressed, torch::Tensor indices, torch::Tensor values,
                           int64_t rows, int64_t cols, bool by_columns, torch::Tensor B,
                           int64_t thread_ceiling, int64_t method,
                           const std::vector<torch::Tensor>& order) {
  int inner = 0;
  values = checked_values(compressed, indices, values, rows, cols, B, thread_ceiling, inner);
  return product(compressed, indices, values, values.size(0), values.size(1), values.size(2),
                 inner == 1, rows, cols, by_columns, B, thread_ceiling, (int)method,
                 order_of(order, "block_matmul"));
}

// X @ A for a dense X (a vector of rows entries, or a matrix of m x rows) and A as for
// block_matmul (dense_product). Returns a new dense tensor of (m x) cols.
torch::Tensor dense_block_matmul(torch::Tensor X, torch::Tensor compressed, torch::Tensor indices,
                                 torch::Tensor values, int64_t rows, int64_t cols,
                                 bool by_columns, int64_t thread_ceiling, int64_t method,
                                 const std::vector<torch::Tensor>& order) {
  int inner = 0;
  values = checked_values(compressed, indices, values, rows, cols, X, thread_ceiling, inner);
  return dense_product(X, compressed, indices, values, values.size(0), values.size(1),
                       values.size(2), inner == 1, rows, cols, by_columns, thread_ceiling,
                       (int)method, order_of(order, "dense_block_matmul"));
}

// The checks block_sum and block_elementwise_product make of two block matrices' arrays
// and values, and the arrays made ready: index arrays of one dtype (int64 when they
// differ) and contiguous, A's values in row- or column-major blocks (returned: 0 or 1),
// B's values in A's order.
int paired(const char* name, torch::Tensor& compressed_a, torch::Tensor& indices_a,
           torch::Tensor& values_a, torch::Tensor& compressed_b, torch::Tensor& indices_b,
           torch::Tensor& values_b, int64_t thread_ceiling) {
  TORCH_CHECK(thread_ceiling > 0, name, ": thread_ceiling must be positive");
  TORCH_CHECK(values_a.dim() == 3 && values_b.dim() == 3 &&
                  values_a.size(1) == values_b.size(1) && values_a.size(2) == values_b.size(2),
              name, ": values must be (blocks, br, bc) of one block size");
  TORCH_CHECK(values_a.scalar_type() == values_b.scalar_type(), name,
              ": the values must have one dtype");
  TORCH_CHECK(compressed_a.numel() == compressed_b.numel() && compressed_a.numel() > 0, name,
              ": the compressed arrays must have one length");
  const bool same_index_type = compressed_a.scalar_type() == indices_a.scalar_type() &&
                               compressed_a.scalar_type() == compressed_b.scalar_type() &&
                               compressed_a.scalar_type() == indices_b.scalar_type();
  if (!same_index_type) {
    compressed_a = compressed_a.to(torch::kLong);
    indices_a = indices_a.to(torch::kLong);
    compressed_b = compressed_b.to(torch::kLong);
    indices_b = indices_b.to(torch::kLong);
  }
  compressed_a = compressed_a.contiguous();
  indices_a = indices_a.contiguous();
  compressed_b = compressed_b.contiguous();
  indices_b = indices_b.contiguous();
  values_a = as_stored(values_a);
  values_b = as_stored(values_b);
  int inner = block_inner(values_a);
  if (inner < 0) {
    values_a = values_a.contiguous();
    inner = 0;
  }
  if (inner == 0)
    values_b = values_b.contiguous();
  else
    values_b = values_b.transpose(1, 2).contiguous().transpose(1, 2);
  return inner;
}

// The team of a sum or elementwise product of two block matrices (scorch_blocked_team, with the
// work counted as scorch_policy.h describes; scale is 2 for float64 values, else 1). One
// pattern: one flat loop over both operands' values. Two patterns: one parallel region counts
// and fills (scorch_blocked::pair_in_one_region), so one team does both, visiting each block of
// either operand. A product's blocks are not known until counted; its values are sized for the
// number two independent patterns share, blocks_a * blocks_b / (segments * extent). The thread
// rule (rule_work) counts 16 values per block of either operand.
struct PairTeams {
  long nseg, bv, blocks_a, blocks_b, extent, scale;
  long rule_index_work() const { return (blocks_a + blocks_b) * 16; }
  int one_pattern() const {
    const long values = blocks_a * bv;
    return scorch_blocked_team(SCORCH_BLOCKED_SAME, values * scale, 0,
                               (values + scorch_blocked::kRangeSegment - 1) /
                                   scorch_blocked::kRangeSegment,
                               2 * values, nseg);
  }
  int sum() const {
    return scorch_blocked_team(SCORCH_BLOCKED_SUM, (blocks_a + blocks_b) * bv * scale,
                               blocks_a + blocks_b, nseg,
                               (blocks_a + blocks_b) * bv + rule_index_work(), nseg);
  }
  int product() const {
    const double positions = (double)nseg * (double)std::max<long>(extent, 1);
    const long shared = (long)std::min<double>((double)std::min(blocks_a, blocks_b),
                                               (double)blocks_a * (double)blocks_b / positions);
    return scorch_blocked_team(SCORCH_BLOCKED_PRODUCT, 2 * shared * bv * scale,
                               blocks_a + blocks_b, nseg, 2 * shared * bv + rule_index_work(),
                               nseg);
  }
};

// 2 for float64 values, 1 for float32: the work of one value in float32 values.
static long value_scale(const torch::Tensor& values) {
  return values.element_size() >= 8 ? 2 : 1;
}

// New values for `blocks` blocks in the order of `values` inside a block (inner 0:
// (blocks, br, bc) row-major; 1: the transpose of (blocks, bc, br) row-major).
torch::Tensor blocks_like(const torch::Tensor& values, int inner, long blocks) {
  if (inner == 0) return torch::empty({blocks, values.size(1), values.size(2)}, values.options());
  return torch::empty({blocks, values.size(2), values.size(1)}, values.options()).transpose(1, 2);
}

// A * B elementwise for two block matrices of one shape, block size and storage (as
// block_sum takes them): the blocks both store, each the product of the two. Sets out[0],
// out[1] and out[2] to the compressed array, the index array and the values of the
// product, its values in A's order inside the blocks and, when A and B store the same
// blocks, A's own index arrays; returns false, setting nothing, when an index array is not
// ascending and distinct in a segment.
bool block_elementwise_product_into(torch::Tensor compressed_a, torch::Tensor indices_a,
                                    torch::Tensor values_a, torch::Tensor compressed_b,
                                    torch::Tensor indices_b, torch::Tensor values_b,
                                    int64_t extent, int64_t thread_ceiling, torch::Tensor* out) {
  const int inner = paired("block_elementwise_product", compressed_a, indices_a, values_a, compressed_b,
                           indices_b, values_b, thread_ceiling);
  TORCH_CHECK(extent >= 0, "block_elementwise_product: extent must not be negative");
  const ceiling_scope scope((int)thread_ceiling);
  const long nseg = (long)compressed_a.numel() - 1;
  const long bv = (long)(values_a.size(1) * values_a.size(2));
  const long blocks_a = (long)values_a.size(0), blocks_b = (long)values_b.size(0);
  const PairTeams teams{nseg, bv, blocks_a, blocks_b, (long)extent, value_scale(values_a)};
  bool made = false;
  AT_DISPATCH_FLOATING_TYPES(values_a.scalar_type(), "block_elementwise_product", [&] {
    auto body = [&](auto index_zero) {
      using I = decltype(index_zero);
      const I* ca = compressed_a.data_ptr<I>();
      const I* ia = indices_a.data_ptr<I>();
      const I* cb = compressed_b.data_ptr<I>();
      const I* ib = indices_b.data_ptr<I>();
      const scalar_t* va = values_a.data_ptr<scalar_t>();
      const scalar_t* vb = values_b.data_ptr<scalar_t>();
      if (blocks_a == blocks_b && scorch_blocked::same_blocks<I>(ca, ia, cb, ib, nseg)) {
        torch::Tensor vc = blocks_like(values_a, inner, blocks_a);
        scorch_blocked::scaled_product<scalar_t>(va, vb, blocks_a * bv, vc.data_ptr<scalar_t>(),
                                                 teams.one_pattern());
        out[0] = compressed_a;
        out[1] = indices_a;
        out[2] = vc;
        made = true;
        return;
      }
      torch::Tensor cc = torch::empty({nseg + 1}, compressed_a.options());
      torch::Tensor ic, vc;
      auto allocate = [&](long blocks_c) {
        ic = torch::empty({blocks_c}, indices_a.options());
        vc = blocks_like(values_a, inner, blocks_c);
        return std::make_pair(ic.data_ptr<I>(), vc.data_ptr<scalar_t>());
      };
      if (!scorch_blocked::pair_in_one_region<scalar_t, I, true>(
              ca, ia, va, cb, ib, vb, nseg, (long)extent, bv, scalar_t(1), scalar_t(1),
              cc.data_ptr<I>(), allocate, teams.product()))
        return;
      out[0] = cc;
      out[1] = ic;
      out[2] = vc;
      made = true;
    };
    if (compressed_a.scalar_type() == torch::kInt32)
      body(int32_t(0));
    else
      body(int64_t(0));
  });
  return made;
}

// block_elementwise_product_into's product as (compressed, indices, values), or an empty
// tuple where it returns false.
py::tuple block_elementwise_product(torch::Tensor compressed_a, torch::Tensor indices_a,
                                    torch::Tensor values_a, torch::Tensor compressed_b,
                                    torch::Tensor indices_b, torch::Tensor values_b,
                                    int64_t extent, int64_t thread_ceiling) {
  torch::Tensor out[3];
  if (!block_elementwise_product_into(compressed_a, indices_a, values_a, compressed_b, indices_b,
                                      values_b, extent, thread_ceiling, out))
    return py::tuple();
  return py::make_tuple(out[0], out[1], out[2]);
}

// A * D elementwise for a BSR (by_columns = false) or BSC (by_columns = true) matrix A of
// rows x cols (compressed, indices, values as block_matmul takes them) and a dense D of
// rows x cols with any strides (a broadcast dimension has stride 0): A's blocks, each
// times D at its entries. Returns the values, in A's order inside the blocks.
torch::Tensor block_sample(torch::Tensor compressed, torch::Tensor indices, torch::Tensor values,
                           int64_t rows, int64_t cols, bool by_columns, torch::Tensor D,
                           int64_t thread_ceiling) {
  TORCH_CHECK(thread_ceiling > 0, "block_sample: thread_ceiling must be positive");
  TORCH_CHECK(values.dim() == 3, "block_sample: values must be (blocks, br, bc)");
  TORCH_CHECK(D.dim() == 2 && D.size(0) == rows && D.size(1) == cols,
              "block_sample: D must be rows x cols");
  TORCH_CHECK(D.scalar_type() == values.scalar_type(),
              "block_sample: D and the values must have one dtype");
  TORCH_CHECK(compressed.scalar_type() == indices.scalar_type(),
              "block_sample: the index arrays must have one dtype");
  const int64_t br = values.size(1), bc = values.size(2);
  TORCH_CHECK(br > 0 && bc > 0 && rows % br == 0 && cols % bc == 0,
              "block_sample: the shape must be a multiple of the block size");
  compressed = compressed.contiguous();
  indices = indices.contiguous();
  values = as_stored(values);
  D = as_stored(D);
  int inner = block_inner(values);
  if (inner < 0) {
    values = values.contiguous();
    inner = 0;
  }
  const long count = (long)values.size(0);
  torch::Tensor out = blocks_like(values, inner, count);
  if (count == 0) return out;
  const ceiling_scope scope((int)thread_ceiling);
  const long nseg = (long)compressed.numel() - 1;
  const int nthreads =
      scorch_blocked_team(SCORCH_BLOCKED_SAMPLE, count * br * bc * value_scale(values), count,
                          nseg, count * br * bc, nseg);
  dispatch(values, compressed, [&](auto t, auto i) {
    using T = decltype(t);
    using I = decltype(i);
    scorch_blocked::block_sample_product<T, I>(
        compressed.data_ptr<I>(), indices.data_ptr<I>(), nseg, by_columns, (int)br, (int)bc,
        inner == 1, values.data_ptr<T>(), D.data_ptr<T>(), (long)D.stride(0), (long)D.stride(1),
        out.data_ptr<T>(), nthreads);
  });
  return out;
}

// A block matrix's values times a number (op 0), divided by one (op 1) or negated (op 2):
// new values for the operand's pattern. values: one-dimensional and contiguous, float32 or
// float64; c is cast to their dtype, as torch casts a Python number.
torch::Tensor scaled_values(torch::Tensor values, double c, int64_t op, int64_t thread_ceiling) {
  TORCH_CHECK(thread_ceiling > 0, "scaled_values: thread_ceiling must be positive");
  TORCH_CHECK(values.dim() == 1 && values.is_contiguous(),
              "scaled_values: values must be one-dimensional and contiguous");
  TORCH_CHECK(op >= 0 && op <= 2, "scaled_values: op must be 0, 1 or 2");
  values = as_stored(values);
  torch::Tensor out = torch::empty_like(values);
  const long n = (long)values.numel();
  if (n == 0) return out;
  const ceiling_scope scope((int)thread_ceiling);
  const int nthreads = scorch_blocked_team(
      SCORCH_BLOCKED_MAP, n * value_scale(values), 0,
      (n + scorch_blocked::kRangeSegment - 1) / scorch_blocked::kRangeSegment, n, n);
  AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "scaled_values", [&] {
    const scalar_t* x = values.data_ptr<scalar_t>();
    scalar_t* o = out.data_ptr<scalar_t>();
    if (op == 0)
      scorch_blocked::scaled_values<scalar_t>(x, (scalar_t)c, n, o, nthreads);
    else if (op == 1)
      scorch_blocked::divided_values(x, (scalar_t)c, n, o, nthreads);
    else
      scorch_blocked::negated_values<scalar_t>(x, n, o, nthreads);
  });
  return out;
}

// alpha * A + beta * B for two block matrices of one shape, block size and storage (both
// BSR or both BSC; compressed_*, indices_*, values_* as block_matmul takes them), whose
// index arrays are ascending and distinct in each segment. extent is the number of
// distinct indices: block columns for BSR, block rows for BSC. Sets out[0], out[1] and
// out[2] to the compressed array, the index array and the values of the sum, its values in
// A's order inside the blocks; when A and B store the same blocks, the index arrays are
// A's own. Returns false, setting nothing, when an index array is not ascending and
// distinct in a segment.
bool block_sum_into(torch::Tensor compressed_a, torch::Tensor indices_a, torch::Tensor values_a,
                    torch::Tensor compressed_b, torch::Tensor indices_b, torch::Tensor values_b,
                    double alpha, double beta, int64_t extent, int64_t thread_ceiling,
                    torch::Tensor* out) {
  const int inner = paired("block_sum", compressed_a, indices_a, values_a, compressed_b,
                           indices_b, values_b, thread_ceiling);
  const ceiling_scope scope((int)thread_ceiling);
  const long nseg = (long)compressed_a.numel() - 1;
  const long bv = (long)(values_a.size(1) * values_a.size(2));
  const long blocks_a = (long)values_a.size(0), blocks_b = (long)values_b.size(0);
  TORCH_CHECK(extent >= 0, "block_sum: extent must not be negative");
  const PairTeams teams{nseg, bv, blocks_a, blocks_b, (long)extent, value_scale(values_a)};
  bool made = false;
  auto set = [&](const torch::Tensor& c, const torch::Tensor& i, const torch::Tensor& v) {
    out[0] = c;
    out[1] = i;
    out[2] = v;
    made = true;
  };
  AT_DISPATCH_FLOATING_TYPES(values_a.scalar_type(), "block_sum", [&] {
    auto body = [&](auto index_zero) {
      using I = decltype(index_zero);
      const I* ca = compressed_a.data_ptr<I>();
      const I* ia = indices_a.data_ptr<I>();
      const I* cb = compressed_b.data_ptr<I>();
      const I* ib = indices_b.data_ptr<I>();
      const scalar_t* va = values_a.data_ptr<scalar_t>();
      const scalar_t* vb = values_b.data_ptr<scalar_t>();
      auto values_of = [&](long blocks) { return blocks_like(values_a, inner, blocks); };
      if (blocks_a == blocks_b && scorch_blocked::same_blocks<I>(ca, ia, cb, ib, nseg)) {
        // One pattern (index order within a segment is not checked here: the sum of two
        // entries at one position is the same however the merge would order them).
        torch::Tensor vc = values_of(blocks_a);
        scorch_blocked::scaled_sum<scalar_t>(va, vb, (scalar_t)alpha, (scalar_t)beta,
                                             blocks_a * bv, vc.data_ptr<scalar_t>(),
                                             teams.one_pattern());
        set(compressed_a, indices_a, vc);
        return;
      }
      // Two patterns. (Two index arrays that each hold every block of the union are equal,
      // which same_blocks has ruled out.)
      torch::Tensor cc = torch::empty({nseg + 1}, compressed_a.options());
      torch::Tensor ic, vc;
      auto allocate = [&](long blocks_c) {
        ic = torch::empty({blocks_c}, indices_a.options());
        vc = values_of(blocks_c);
        return std::make_pair(ic.data_ptr<I>(), vc.data_ptr<scalar_t>());
      };
      if (!scorch_blocked::pair_in_one_region<scalar_t, I, false>(
              ca, ia, va, cb, ib, vb, nseg, (long)extent, bv, (scalar_t)alpha, (scalar_t)beta,
              cc.data_ptr<I>(), allocate, teams.sum()))
        return;
      set(cc, ic, vc);
    };
    if (compressed_a.scalar_type() == torch::kInt32)
      body(int32_t(0));
    else
      body(int64_t(0));
  });
  return made;
}

// block_sum_into's sum as (compressed, indices, values), or an empty tuple where it returns
// false.
py::tuple block_sum(torch::Tensor compressed_a, torch::Tensor indices_a, torch::Tensor values_a,
                    torch::Tensor compressed_b, torch::Tensor indices_b, torch::Tensor values_b,
                    double alpha, double beta, int64_t extent, int64_t thread_ceiling) {
  torch::Tensor out[3];
  if (!block_sum_into(compressed_a, indices_a, values_a, compressed_b, indices_b, values_b, alpha,
                      beta, extent, thread_ceiling, out))
    return py::tuple();
  return py::make_tuple(out[0], out[1], out[2]);
}

// For each stored block of a BSR (by_columns = false) or BSC (by_columns = true) matrix A
// of rows x cols with count blocks of br x bc, given by its compressed and index arrays,
// the products X[i, :] . Y[j, :] at the block's entries (i, j): X is rows x k (or a vector
// of rows), Y cols x k (or a vector of cols). Returns count * br * bc values in storage
// order, each block row-major or (column_inner) column-major.
torch::Tensor block_sddmm(torch::Tensor compressed, torch::Tensor indices, int64_t count,
                          int64_t br, int64_t bc, bool column_inner, bool by_columns,
                          torch::Tensor X, torch::Tensor Y, int64_t thread_ceiling) {
  TORCH_CHECK(thread_ceiling > 0, "block_sddmm: thread_ceiling must be positive");
  TORCH_CHECK(br > 0 && bc > 0 && count >= 0, "block_sddmm: invalid block size or count");
  TORCH_CHECK(X.dim() == Y.dim() && (X.dim() == 1 || X.dim() == 2),
              "block_sddmm: X and Y must both be vectors or both matrices");
  TORCH_CHECK(X.scalar_type() == Y.scalar_type(), "block_sddmm: X and Y must have one dtype");
  TORCH_CHECK(X.dim() == 1 || X.size(1) == Y.size(1), "block_sddmm: X and Y have ",
              X.dim() == 2 ? X.size(1) : 1, " and ", Y.dim() == 2 ? Y.size(1) : 1, " columns");
  TORCH_CHECK(X.size(0) % br == 0 && Y.size(0) % bc == 0,
              "block_sddmm: the rows of X and Y must be multiples of the block size");
  TORCH_CHECK(compressed.scalar_type() == indices.scalar_type(),
              "block_sddmm: the index arrays must have one dtype");
  TORCH_CHECK(indices.numel() == count, "block_sddmm: ", indices.numel(),
              " indices for ", count, " blocks");
  compressed = compressed.contiguous();
  indices = indices.contiguous();
  X = as_stored(X).contiguous();
  Y = as_stored(Y).contiguous();
  const long k = X.dim() == 1 ? 1 : (long)X.size(1);
  const long nseg = (long)compressed.numel() - 1;
  torch::Tensor out = torch::empty({count * br * bc}, X.options());
  if (count == 0) return out;
  const ceiling_scope scope((int)thread_ceiling);
  const int nthreads = scorch_nthreads(count * br * bc * k, nseg, SCORCH_GRAIN_SPMM, 1,
                                       SCORCH_SPMM_ROWS_PER_THREAD);
  dispatch(X, compressed, [&](auto t, auto i) {
    using T = decltype(t);
    using I = decltype(i);
    scorch_blocked::block_sddmm<T, I>(compressed.data_ptr<I>(), indices.data_ptr<I>(), nseg,
                                      by_columns, (int)br, (int)bc, column_inner,
                                      X.data_ptr<T>(), Y.data_ptr<T>(), k, out.data_ptr<T>(),
                                      nthreads);
  });
  return out;
}

// The dense matrix (rows x cols, a new row-major tensor) of a BSR (by_columns = false) or
// BSC (by_columns = true) matrix given as block_matmul takes it.
torch::Tensor block_to_dense(torch::Tensor compressed, torch::Tensor indices,
                             torch::Tensor values, int64_t rows, int64_t cols, bool by_columns,
                             int64_t thread_ceiling) {
  TORCH_CHECK(thread_ceiling > 0, "block_to_dense: thread_ceiling must be positive");
  TORCH_CHECK(values.dim() == 3, "block_to_dense: values must be (blocks, br, bc)");
  const int64_t br = values.size(1), bc = values.size(2);
  TORCH_CHECK(br > 0 && bc > 0 && rows % br == 0 && cols % bc == 0,
              "block_to_dense: the shape must be a multiple of the block size");
  TORCH_CHECK(compressed.scalar_type() == indices.scalar_type(),
              "block_to_dense: the index arrays must have one dtype");
  compressed = compressed.contiguous();
  indices = indices.contiguous();
  values = as_stored(values);
  int inner = block_inner(values);
  if (inner < 0) {
    values = values.contiguous();
    inner = 0;
  }
  torch::Tensor D = torch::empty({rows, cols}, values.options());
  if (rows == 0 || cols == 0) return D;
  const ceiling_scope scope((int)thread_ceiling);
  const long block_rows = (long)(rows / br), block_cols = (long)(cols / bc);
  // Entries written, at least SCORCH_GRAIN_SPMM of them per worker.
  const int nthreads = scorch_nthreads((long)rows * cols, block_rows, SCORCH_GRAIN_SPMM, 1,
                                       SCORCH_SPMM_ROWS_PER_THREAD);
  dispatch(values, compressed, [&](auto t, auto i) {
    using T = decltype(t);
    using I = decltype(i);
    const I* row_ptr = compressed.data_ptr<I>();
    const I* col_ptr = indices.data_ptr<I>();
    const I* perm_ptr = nullptr;
    std::vector<I> crow, col, perm;
    if (by_columns) {
      scorch_blocked::bsc_block_rows<I>(row_ptr, col_ptr, block_cols, block_rows, crow, col,
                                        perm, nthreads);
      row_ptr = crow.data();
      col_ptr = col.data();
      perm_ptr = perm.data();
    }
    scorch_blocked::block_to_dense<T, I>(row_ptr, col_ptr, perm_ptr, values.data_ptr<T>(),
                                         block_rows, (int)br, (int)bc, inner == 1, (long)cols,
                                         D.data_ptr<T>(), nthreads);
  });
  return D;
}

namespace {

// The (count, br, bc) view blocked.kernel_arrays makes of a matrix's flat values: count is
// the number of entries in its index array.
torch::Tensor blocks_view(const scorch_blocked_abi::BlockArrays& a) {
  const int64_t count = a.indices->numel();
  if (a.column_inner) return a.values->view({count, a.bc, a.br}).transpose(1, 2);
  return a.values->view({count, a.br, a.bc});
}

// The elementwise kernels for scorch_ops's operators on blocked STensors (blocked_abi.h):
// the bindings' own functions, given what the Python functions that call the bindings pass.
at::Tensor value_map_entry(const at::Tensor& values, double c, int64_t op,
                           int64_t thread_ceiling) {
  return scaled_values(values, c, op, thread_ceiling);
}

bool combine_entry(bool product, const scorch_blocked_abi::BlockArrays& a,
                   const scorch_blocked_abi::BlockArrays& b, double alpha, double beta,
                   int64_t extent, int64_t thread_ceiling, at::Tensor* out) {
  if (product)
    return block_elementwise_product_into(*a.compressed, *a.indices, blocks_view(a),
                                          *b.compressed, *b.indices, blocks_view(b), extent,
                                          thread_ceiling, out);
  return block_sum_into(*a.compressed, *a.indices, blocks_view(a), *b.compressed, *b.indices,
                        blocks_view(b), alpha, beta, extent, thread_ceiling, out);
}

at::Tensor sample_entry(const scorch_blocked_abi::BlockArrays& a, int64_t rows, int64_t cols,
                        bool by_columns, const at::Tensor& D, int64_t thread_ceiling) {
  torch::Tensor compressed = *a.compressed, indices = *a.indices;
  if (compressed.scalar_type() != indices.scalar_type()) {
    compressed = compressed.to(torch::kLong);
    indices = indices.to(torch::kLong);
  }
  return block_sample(compressed, indices, blocks_view(a), rows, cols, by_columns, D,
                      thread_ceiling);
}

const scorch_blocked_abi::BlockedProducts kProducts{
    scorch_blocked_abi::kVersion, &products_entry, &sddmm_entry, &value_map_entry,
    &combine_entry,               &sample_entry};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("block_matmul", &block_matmul, py::arg("compressed"), py::arg("indices"),
        py::arg("values"), py::arg("rows"), py::arg("cols"), py::arg("by_columns"),
        py::arg("B"), py::arg("thread_ceiling"), py::arg("method") = 0,
        py::arg("order") = std::vector<torch::Tensor>{},
        "A @ B for a BSR or BSC matrix A, read block by block (bsr.h)");
  m.def("dense_block_matmul", &dense_block_matmul, py::arg("X"), py::arg("compressed"),
        py::arg("indices"), py::arg("values"), py::arg("rows"), py::arg("cols"),
        py::arg("by_columns"), py::arg("thread_ceiling"), py::arg("method") = 0,
        py::arg("order") = std::vector<torch::Tensor>{},
        "X @ A for a dense X and a BSR or BSC matrix A, as (A^T @ X^T)^T (bsr.h)");
  m.def("block_order", &block_order, py::arg("compressed"), py::arg("indices"),
        py::arg("other_blocks"), py::arg("thread_ceiling"),
        "The block-row order of a block matrix read by columns: (crow, col, perm) (bsr.h)");
  m.def("block_sum", &block_sum, py::arg("compressed_a"), py::arg("indices_a"),
        py::arg("values_a"), py::arg("compressed_b"), py::arg("indices_b"), py::arg("values_b"),
        py::arg("alpha"), py::arg("beta"), py::arg("extent"), py::arg("thread_ceiling"),
        "alpha * A + beta * B for two BSR (or two BSC) matrices of one block size (bsr.h)");
  m.def("scaled_values", &scaled_values, py::arg("values"), py::arg("c"), py::arg("op"),
        py::arg("thread_ceiling"),
        "A block matrix's values times c (op 0), divided by c (op 1) or negated (op 2)");
  m.def("block_elementwise_product", &block_elementwise_product, py::arg("compressed_a"), py::arg("indices_a"),
        py::arg("values_a"), py::arg("compressed_b"), py::arg("indices_b"), py::arg("values_b"),
        py::arg("extent"), py::arg("thread_ceiling"),
        "A * B elementwise for two BSR (or two BSC) matrices of one block size (bsr.h)");
  m.def("block_sample", &block_sample, py::arg("compressed"), py::arg("indices"),
        py::arg("values"), py::arg("rows"), py::arg("cols"), py::arg("by_columns"), py::arg("D"),
        py::arg("thread_ceiling"),
        "A * D elementwise on A's blocks, for a BSR or BSC A and a dense D (bsr.h)");
  m.def("block_sddmm", &block_sddmm, py::arg("compressed"), py::arg("indices"),
        py::arg("count"), py::arg("br"), py::arg("bc"), py::arg("column_inner"),
        py::arg("by_columns"), py::arg("X"), py::arg("Y"), py::arg("thread_ceiling"),
        "X[i, :] . Y[j, :] at each stored entry of a BSR or BSC matrix (bsr.h)");
  m.def("block_to_dense", &block_to_dense, py::arg("compressed"), py::arg("indices"),
        py::arg("values"), py::arg("rows"), py::arg("cols"), py::arg("by_columns"),
        py::arg("thread_ceiling"), "The dense matrix of a BSR or BSC matrix (bsr.h)");
  m.def(
      "team",
      [](int64_t op, int64_t work, int64_t units, int64_t thread_ceiling, int64_t rule_work,
         int64_t rule_rows, int64_t blocks) {
        TORCH_CHECK(thread_ceiling > 0, "team: thread_ceiling must be positive");
        TORCH_CHECK(op >= SCORCH_BLOCKED_MAP && op <= SCORCH_BLOCKED_SAMPLE,
                    "team: op must be 0 (map), 1 (same), 2 (sum), 3 (product) or 4 (sample)");
        TORCH_CHECK(blocks >= 0, "team: blocks must not be negative");
        const ceiling_scope scope((int)thread_ceiling);
        return scorch_blocked_team((int)op, (long)work, (long)blocks, (long)units,
                                   (long)(rule_work < 0 ? work : rule_work),
                                   (long)(rule_rows < 0 ? units : rule_rows));
      },
      py::arg("op"), py::arg("work"), py::arg("units"), py::arg("thread_ceiling"),
      py::arg("rule_work") = -1, py::arg("rule_rows") = -1, py::arg("blocks") = 0,
      "The team an elementwise kernel takes for op's work in values and blocks on at most units "
      "threads, or, on a host that keeps the thread rule, for rule_work on rule_rows (default: "
      "work and units) (scorch_blocked_team, scorch_policy.h)");
  m.def(
      "kept_bytes",
      []() { return (int64_t)(kept_operand().capacity() + kept_product().capacity()); },
      "The bytes this thread keeps across calls for X @ A's temporaries (kept_buffer.h)");
  m.attr("block_work") = py::make_tuple(
      scorch_blocked_block_work(SCORCH_BLOCKED_MAP), scorch_blocked_block_work(SCORCH_BLOCKED_SAME),
      scorch_blocked_block_work(SCORCH_BLOCKED_SUM),
      scorch_blocked_block_work(SCORCH_BLOCKED_PRODUCT),
      scorch_blocked_block_work(SCORCH_BLOCKED_SAMPLE));
  m.attr("teams_by_rule") =
#ifdef SCORCH_BLOCKED_TEAMS_BY_RULE
      true;
#else
      false;
#endif
#ifdef SCORCH_TUNE_HOOKS
  m.def(
      "last_team",
      []() {
        const ScorchBlockedTeamRecord& r = scorch_blocked_team_record();
        return py::make_tuple(r.op, r.work, r.blocks, r.team);
      },
      "This thread's last team decision: (op, work, blocks, team) (instrumented builds only)");
#endif
  // The products for scorch_ops's C entry point (blocked_abi.h), which blocked._kernels
  // hands to scorch_ops.
  m.attr("products") = py::capsule(const_cast<scorch_blocked_abi::BlockedProducts*>(&kProducts),
                                   scorch_blocked_abi::kCapsuleName);
}
