// torch's sum and difference of sparse tensors, computed by Scorch inside torch's dispatcher.
//
// scorch/_core/torch_operators.py installs the kernels below for aten::add.Tensor, aten::sub.Tensor,
// aten::add_.Tensor and aten::sub_.Tensor under torch's SparseCPU dispatch key (COO operands) and
// its SparseCsrCPU key (CSR and CSC operands; an operand of each kind also dispatches here, the
// higher key). So `a + b`, `a - b`, `a += b`, `a -= b`, torch.add, torch.sub and Tensor.add/sub of
// torch sparse tensors run here. It also installs aten::_to_dense under SparseCPU, because
// torch's own COO to_dense is zeros followed by this file's add_ (coo_to_dense). The kernels sit
// below torch's autograd key: torch records the call and computes its derivative exactly as it
// does for its own kernel.
//
// A call takes one of three paths:
//
//  1. Scorch's native kernels (this file), for operands of one shape. Two COO tensors, or two
//     CSR (two CSC) matrices: merged. For two COO tensors the result is torch's: the union of
//     the operands' coordinates in torch's order, each value t, alpha * s or t + alpha * s
//     computed as torch computes it, torch's result dtype, coalesced flag and nnz. torch 2.13
//     refuses float16 and bool values ("cadd_sparse" is not built for them); the merge
//     computes those with the same arithmetic. torch's kernel calls a BLAS axpy once per
//     stored value and compares coordinates through
//     tensor accessors; the merge compares coordinates in registers (specialized for one and
//     two sparse modes) and merges coalesced operands in parallel (parallel_loop). For
//     two CSR (CSC) matrices the result is MKL's sparse add as torch calls it where torch has
//     MKL (elsewhere torch refuses the sum). A strided tensor and a sparse one, in either
//     order, and in place into a strided tensor: the sparse operand's values added into a copy
//     of the strided one (accumulate), the copy and the additions fused block by block when
//     the entries are ordered by their first coordinate (fill_and_accumulate). Each value is
//     rounded where torch's kernel rounds it on this architecture ("Values" below).
//  2. torch's own kernel (at::native::add_sparse and the rest, called directly, not through
//     the dispatcher), for every other call: its result and its errors are torch's. That
//     includes the calls whose result in torch depends on a path or a rounding Scorch does not
//     reproduce: COO values that are not contiguous, a complex alpha handed to a BLAS, a CSR
//     matrix added to itself (coo_merge_left_to_torch and the two functions after it).
//  3. Scorch's element-wise sum (scorch._core.elementwise, through the Python route), for a call
//     torch's kernel refuses and Scorch computes: operands that broadcast, a sparse operand
//     plus a number, operands of two sparse layouts. When Scorch does not compute it either,
//     torch's error stands.
//
// This is its own extension module, not part of scorch_ops: adding code to scorch_ops would
// move its kernels in memory, and code placement alone has changed kernel times on one of
// the timing hosts.
//
// scorch.timing() records each kernel this file runs (kind "prebuilt") and each call it hands
// to torch's own kernel (kind "torch"), and torch's profiler gets a "scorch::<kernel>" event
// for each of the kernels: through scorch_ops's timing state, which install receives as the
// capsule scorch_ops.timing_api (kernel_timing_api.h), since this module's own copy of that
// state is never opened.

#include <torch/extension.h>

#include <ATen/Config.h>
#include <ATen/Context.h>
#include <ATen/Dispatch.h>
#include <ATen/OpMathType.h>
#include <ATen/Parallel.h>
#include <ATen/SparseCsrTensorImpl.h>
#include <ATen/SparseCsrTensorUtils.h>
#include <ATen/native/BinaryOps.h>
#include <ATen/native/SparseTensorUtils.h>
#include <ATen/ops/_sparse_compressed_tensor_unsafe.h>
#include <ATen/ops/_sparse_coo_tensor_with_dims_and_tensors.h>
#include <ATen/ops/_to_dense_native.h>
#include <ATen/ops/add_native.h>
#include <ATen/ops/sub_native.h>
#include <ATen/ops/sub_compositeexplicitautogradnonfunctional_dispatch.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "kernel_timing_api.h"

#if defined(__GNUC__) || defined(__clang__)
#define SCORCH_TS_INLINE inline __attribute__((always_inline))
#else
#define SCORCH_TS_INLINE inline
#endif


namespace {

namespace py = pybind11;

// --------------------------------------------------------------------------------------------
// State
// --------------------------------------------------------------------------------------------

// Which path served each call (torch_sparse_operators.counts()), for tests.
struct Counts {
  std::atomic<int64_t> native{0};
  std::atomic<int64_t> routed{0};
  std::atomic<int64_t> torch_kernel{0};
};
Counts counts;

// The registrations, alive while installed; deleting one gives torch its kernels back. Never
// deleted at exit: the dispatcher may be gone by then.
torch::Library* sparse_library = nullptr;
torch::Library* compressed_library = nullptr;
// scorch._core.torch_operators._route (a strong reference), read and changed only under the GIL.
PyObject* route_function = nullptr;
// Set while the route runs on this thread: a call it makes that torch refuses is not routed
// again, so the route cannot recurse.
thread_local bool in_route = false;

// scorch_ops's timing state (kernel_timing_api.h), set by install before any kernel here is
// registered and never cleared: scorch.timing() records each kernel this file runs, and each
// call it hands to torch's own kernel, and torch's profiler gets an event for each of the
// kernels. A call the route serves is recorded by the Scorch functions the route calls.
std::atomic<const scorch_timing::TimingApi*> timing_api{nullptr};

const scorch_timing::TimingApi& timing() { return *timing_api.load(std::memory_order_relaxed); }

// The scope around one of this file's kernels, and around a call to one of torch's.
struct Timed : scorch_timing::SharedKernelScope {
  explicit Timed(const char* kernel)
      : SharedKernelScope(timing(), scorch_timing::Kind::Prebuilt, kernel) {}
};
struct TimedTorch : scorch_timing::SharedScope {
  explicit TimedTorch(const char* kernel)
      : SharedScope(timing(), scorch_timing::Kind::Torch, kernel) {}
};

// --------------------------------------------------------------------------------------------
// Parallel loops
// --------------------------------------------------------------------------------------------
//
// Every parallel loop here runs in torch's intra-op pool (at::parallel_for: the caller's
// thread count, as torch's own kernels use it) through parallel_loop. The loop's range is cut
// into equal contiguous parts, one per thread, as at::parallel_for cuts a range, so on
// repeated calls each thread runs the same part and finds that part's data still in its own
// core's cache. A part runs in pieces, front to back; a thread that has finished its part runs
// the pieces the other parts have not started (work stealing), so a slower core (an
// efficiency core of a hybrid processor, or a busy one) gives up pieces instead of holding up
// the call.
//
// A loop runs in parallel only when every part gets at least a minimum of work, so that
// starting the parallel region costs little beside it: kMergeMinPart stored entries of the two
// operands of a merge (COO + COO, CSR + CSR), kScatterMinPart values added into a strided
// result, kFillMinPart elements of a strided result filled (copied or zeroed) and added into.
// kFillPiece: the most elements of a piece of a filled result, so that the piece is still in
// the core's cache when its entries are added into it.
// The values were chosen by measurement on an x86-64 processor with 8 performance and 16
// efficiency cores, for results of 10^4 to 10^7 elements and 500 to 10^6 stored entries.
// The work is split among the whole team torch's at::parallel_for starts (the caller's thread
// count): a smaller team (an OpenMP num_threads clause) is faster alone, but GNU OpenMP then
// starts threads anew each time a program alternates it with torch's own full-team loops,
// about 0.3 ms each time on the x86-64 host.
constexpr int64_t kPiecesPerPart = 2;
constexpr int64_t kMergeMinPart = 1024;
constexpr int64_t kScatterMinPart = 1024;
constexpr int64_t kFillMinPart = int64_t{1} << 14;
constexpr int64_t kFillPiece = int64_t{1} << 15;

// The number of parts of a loop with `work` units of work, each part at least min_part units:
// 1 runs it serially (as does a call inside another parallel region).
int64_t loop_parts(int64_t work, int64_t min_part) {
  if (work < 2 * min_part || at::in_parallel_region()) return 1;
  return std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), work / min_part));
}

struct alignas(64) LoopPart {
  std::atomic<int64_t> next{0};  // the next piece to run
  int64_t begin = 0;
  int64_t end = 0;
  int64_t piece = 1;
  int64_t pieces = 0;
};

// Runs body(begin, end) once on each piece of [0, n): `parts` equal contiguous parts, each cut
// into pieces of at most max_piece and about a kPiecesPerPart-th of the part; serially, piece
// by piece, when parts is 1. For bodies whose pieces write disjoint elements, so the order the
// pieces run in cannot change a value.
template <typename F>
void parallel_loop(int64_t n, int64_t parts, int64_t max_piece, const F& body) {
  max_piece = std::max<int64_t>(1, max_piece);
  parts = std::min(parts, n);
  if (parts <= 1) {
    for (int64_t b = 0; b < n; b += max_piece) body(b, std::min(n, b + max_piece));
    return;
  }
  std::vector<LoopPart> part(static_cast<size_t>(parts));
  for (int64_t t = 0; t < parts; ++t) {
    LoopPart& p = part[t];
    p.begin = n * t / parts;
    p.end = n * (t + 1) / parts;
    const int64_t size = p.end - p.begin;
    p.piece = std::min(max_piece,
                       std::max<int64_t>(1, (size + kPiecesPerPart - 1) / kPiecesPerPart));
    p.pieces = (size + p.piece - 1) / p.piece;
  }
  auto run = [&](int64_t t) {
    for (int64_t v = 0; v < parts; ++v) {
      LoopPart& p = part[(t + v) % parts];
      // A plain read first: a part with no piece left is passed over without writing to its
      // counter, so the threads that finish together do not pass its cache line around.
      while (p.next.load(std::memory_order_relaxed) < p.pieces) {
        const int64_t i = p.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= p.pieces) break;
        body(p.begin + i * p.piece, std::min(p.end, p.begin + (i + 1) * p.piece));
      }
    }
  };
  // Grain 1 over `parts` ranges, at most the thread count: thread t runs range t.
  at::parallel_for(0, parts, 1, [&](int64_t t0, int64_t t1) {
    for (int64_t t = t0; t < t1; ++t) run(t);
  });
}

// --------------------------------------------------------------------------------------------
// Values: torch's arithmetic
// --------------------------------------------------------------------------------------------
//
// torch computes y + a * x in three kinds of places, and rounds float and double values
// differently in each (torch 2.13; test_torch_sparse_rounding.py compares every place with
// torch's own kernel on each host the tests run on):
//  - cpublas::axpy, which hands float, double and complex values to a BLAS axpy: the COO + COO
//    merge, and a strided sum with a COO operand that has dense modes or is not coalesced.
//    a * x + y is rounded once (MKL on x86-64; arm64).
//  - torch's own loop `r[index] += cast_value * value`: a strided sum with a coalesced COO
//    operand without dense modes, or with a CSR or CSC operand. It is compiled for torch's
//    baseline instruction set, so it is rounded once on arm64, whose baseline has a fused
//    multiply-add that compilers contract the loop into, and twice (a * x, then the sum) on
//    x86-64, whose baseline has none.
//  - MKL's sparse add (two CSR matrices, where torch has MKL): a * x + y rounded once; an entry
//    only x stores is a * x, and one only y stores is y itself.
// The file is compiled with -ffp-contract=off, so the compiler fuses nothing: each fused
// multiply-add below is a std::fma. c10::Half and c10::BFloat16 need none of this: every torch
// place rounds a * x to the value type before adding (an implicit conversion of the float
// product), as the same expressions below do.
//
// A complex product a * x is c10::complex's, (ar*xr - ai*xi, ar*xi + ai*xr), with the first
// product of each part fused into the subtraction or addition where torch's loop is contracted
// (arm64). Where torch passes complex values to a BLAS (axpy, MKL's sparse add), how the
// library rounds a product with a complex alpha depends on the library, the vector length and
// the processor, so those calls go to torch's kernel (blas_rounds_alpha). With a real alpha
// (no imaginary part, or a zero one) every one of these roundings gives the same bits.

#if defined(__aarch64__) || defined(_M_ARM64)
constexpr bool kTorchLoopFuses = true;
#else
constexpr bool kTorchLoopFuses = false;
#endif

template <typename T>
constexpr bool kRealFloating = std::is_same_v<T, float> || std::is_same_v<T, double>;

// a * x for complex values, as c10::complex computes it, its first products fused when Fused.
template <bool Fused, typename R>
SCORCH_TS_INLINE c10::complex<R> complex_product(c10::complex<R> a, c10::complex<R> x) {
  if constexpr (Fused) {
    return {std::fma(a.real(), x.real(), -(a.imag() * x.imag())),
            std::fma(a.real(), x.imag(), a.imag() * x.real())};
  } else {
    return {a.real() * x.real() - a.imag() * x.imag(),
            a.real() * x.imag() + a.imag() * x.real()};
  }
}

// y + c * x as torch's own loop computes it, c being alpha converted to scalar_t.
template <typename scalar_t>
SCORCH_TS_INLINE void loop_add(scalar_t& y, scalar_t c, scalar_t x) {
  if constexpr (kRealFloating<scalar_t>) {
    if constexpr (kTorchLoopFuses)
      y = std::fma(c, x, y);
    else
      y += c * x;
  } else if constexpr (c10::is_complex<scalar_t>::value) {
    y += complex_product<kTorchLoopFuses>(c, x);
  } else {
    y += c * x;
  }
}

// y + a * x as torch's cpublas::axpy computes it, a being alpha converted to scalar_t and then
// to at::opmath_type<scalar_t>; for bool, y | (a & x). A complex alpha here has no imaginary
// part (blas_rounds_alpha).
template <typename scalar_t>
SCORCH_TS_INLINE void axpy_add(scalar_t& y, at::opmath_type<scalar_t> a, scalar_t x) {
  if constexpr (kRealFloating<scalar_t>) {
    y = std::fma(a, x, y);
  } else if constexpr (c10::is_complex<scalar_t>::value) {
    y += complex_product<kTorchLoopFuses>(a, x);
  } else if constexpr (std::is_same_v<scalar_t, bool>) {
    y |= a & x;
  } else {
    y += a * x;
  }
}

// Whether torch hands the values to a BLAS whose rounding of y + alpha * x Scorch does not
// reproduce: complex values with an alpha that has a nonzero imaginary part.
bool blas_rounds_alpha(at::ScalarType dtype, const c10::Scalar& alpha) {
  return at::isComplexType(dtype) && alpha.isComplex() && alpha.toComplexDouble().imag() != 0;
}

// The value of a COO merge's result entry as torch's kernel computes it. torch zero-fills the
// result's values, then adds each operand's into them with cpublas::axpy, t with a = 1 and s
// with a = alpha. So an entry only t has is 0 + 1 * t, one only s has is 0 + alpha * s, and
// one both have is (0 + 1 * t) + alpha * s. The zero matters for a stored -0, which becomes +0
// in torch's result and so in this one (the file is compiled without -ffast-math, which would
// drop it). Unit (alpha is 1): a real value times one is the value itself, so the multiply is
// skipped; a complex value is still multiplied, as torch does, since 1 * x is not x when a part
// of x is infinite.
template <typename scalar_t, bool Unit>
struct Arithmetic {
  using opmath_t = at::opmath_type<scalar_t>;
  static constexpr bool kSkipMultiply = Unit && !c10::is_complex<scalar_t>::value;
  opmath_t alpha;

  // y += 1 * x
  static SCORCH_TS_INLINE scalar_t add_once(scalar_t y, scalar_t x) {
    if constexpr (std::is_same_v<scalar_t, bool>) {
      y |= x;
    } else if constexpr (c10::is_complex<scalar_t>::value) {
      axpy_add(y, opmath_t(1), x);
    } else {
      y += x;
    }
    return y;
  }
  // y += alpha * x
  SCORCH_TS_INLINE scalar_t add_scaled(scalar_t y, scalar_t x) const {
    if constexpr (kSkipMultiply) {
      return add_once(y, x);
    } else {
      axpy_add(y, alpha, x);
      return y;
    }
  }
  SCORCH_TS_INLINE scalar_t only_t(scalar_t t) const { return add_once(scalar_t(0), t); }
  SCORCH_TS_INLINE scalar_t only_s(scalar_t s) const { return add_scaled(scalar_t(0), s); }
  SCORCH_TS_INLINE scalar_t both(scalar_t t, scalar_t s) const {
    return add_scaled(add_once(scalar_t(0), t), s);
  }
};

// The value of a CSR (CSC) merge's result entry: MKL's sparse add as torch calls it, so the
// result is torch's where torch has MKL (elsewhere torch refuses the sum): an entry only t has
// is t, one only s has is alpha * s, one both have is alpha * s + t rounded once (float,
// double). For a complex value with alpha other than one torch's kernel computes the sum where
// it has MKL (compressed_add); elsewhere, and for the value dtypes MKL's add is not built for,
// the same expressions on the value type.
template <typename scalar_t, bool Unit>
struct MklArithmetic {
  using opmath_t = at::opmath_type<scalar_t>;
  static constexpr bool kSkipMultiply = Unit && !c10::is_complex<scalar_t>::value;
  opmath_t alpha;

  SCORCH_TS_INLINE scalar_t scaled(scalar_t s) const {
    if constexpr (kSkipMultiply) {
      return s;
    } else if constexpr (kRealFloating<scalar_t>) {
      return alpha * s;
    } else if constexpr (c10::is_complex<scalar_t>::value) {
      return complex_product<kTorchLoopFuses>(alpha, s);
    } else if constexpr (std::is_same_v<scalar_t, bool>) {
      return alpha && s;
    } else {
      return static_cast<scalar_t>(alpha * s);
    }
  }
  SCORCH_TS_INLINE scalar_t only_t(scalar_t t) const { return t; }
  SCORCH_TS_INLINE scalar_t only_s(scalar_t s) const { return scaled(s); }
  SCORCH_TS_INLINE scalar_t both(scalar_t t, scalar_t s) const {
    if constexpr (kSkipMultiply) {
      if constexpr (std::is_same_v<scalar_t, bool>)
        return t || s;
      else
        return t + s;
    } else if constexpr (kRealFloating<scalar_t>) {
      return std::fma(alpha, s, t);
    } else if constexpr (std::is_same_v<scalar_t, bool>) {
      return t || (alpha && s);
    } else {
      scalar_t y = t;
      y += scaled(s);
      return y;
    }
  }
};

// alpha as torch's kernel applies it: converted to scalar_t (cast_value), then widened to
// at::opmath_type<scalar_t> inside its axpy, so a c10::Half or c10::BFloat16 alpha is rounded
// to that type first (0.1 is applied as 0.10009765625 in bfloat16).
template <typename scalar_t>
at::opmath_type<scalar_t> torch_alpha(const c10::Scalar& alpha) {
  return static_cast<at::opmath_type<scalar_t>>(alpha.to<scalar_t>());
}

// alpha == 1, of whatever kind of number it is.
bool is_one(const c10::Scalar& alpha) {
  if (alpha.isBoolean()) return alpha.toBool();
  if (alpha.isIntegral(false)) return alpha.toLong() == 1;
  if (alpha.isComplex()) return alpha.toComplexDouble() == c10::complex<double>(1.0, 0.0);
  return alpha.toDouble() == 1.0;
}

// --------------------------------------------------------------------------------------------
// COO: the merge
// --------------------------------------------------------------------------------------------

// A COO operand's index array, (sparse_dim, nnz) with adjacent entries: mode d of entry i is
// at d * row + i.
struct CooIndex {
  const int64_t* data;
  int64_t nnz;
  int64_t row;
};

// A COO tensor's indices read where they are, the stride between its modes kept: torch narrows
// a coalesced tensor's indices (and a sum's) from a larger array, so they are seldom
// contiguous, and copying them costs as much as the sum. Copied only when an entry's modes are
// not adjacent.
struct CooIndices {
  at::Tensor tensor;  // keeps the array alive
  CooIndex index;
};

CooIndices coo_indices(const at::Tensor& sparse) {
  at::Tensor indices = sparse._indices();
  const int64_t nnz = indices.size(1);
  if (nnz > 1 && indices.stride(1) != 1) indices = indices.contiguous();
  const int64_t row = indices.size(0) > 1 ? indices.stride(0) : nnz;
  return {indices, CooIndex{indices.data_ptr<int64_t>(), nnz, row}};
}

// Entry i of a against entry j of b in torch's order (lexicographic over the sparse modes, the
// coalesced order): negative when a's comes first, zero when they are one coordinate.
template <int D>
SCORCH_TS_INLINE int coo_compare(const CooIndex& a, int64_t i, const CooIndex& b, int64_t j,
                                 int64_t sparse_dim) {
  if constexpr (D == 1) {
    const int64_t x = a.data[i], y = b.data[j];
    return (x > y) - (x < y);
  } else if constexpr (D == 2) {
    const int64_t x = a.data[i], y = b.data[j];
    if (x != y) return x < y ? -1 : 1;
    const int64_t u = a.data[a.row + i], v = b.data[b.row + j];
    return (u > v) - (u < v);
  } else {
    for (int64_t d = 0; d < sparse_dim; ++d) {
      const int64_t x = a.data[d * a.row + i], y = b.data[d * b.row + j];
      if (x != y) return x < y ? -1 : 1;
    }
    return 0;
  }
}

template <int D>
SCORCH_TS_INLINE void coo_copy_index(int64_t* out, int64_t out_stride, int64_t r,
                                     const CooIndex& a, int64_t i, int64_t sparse_dim) {
  if constexpr (D == 1) {
    out[r] = a.data[i];
  } else if constexpr (D == 2) {
    out[r] = a.data[i];
    out[out_stride + r] = a.data[a.row + i];
  } else {
    for (int64_t d = 0; d < sparse_dim; ++d) out[d * out_stride + r] = a.data[d * a.row + i];
  }
}

// The number of result entries the merge of t[i, i_end) and s[j, j_end) writes.
template <int D>
int64_t coo_merge_count(const CooIndex& t, int64_t i, int64_t i_end, const CooIndex& s,
                        int64_t j, int64_t j_end, int64_t sparse_dim) {
  int64_t r = 0;
  while (i < i_end && j < j_end) {
    const int c = coo_compare<D>(t, i, s, j, sparse_dim);
    i += (c <= 0);
    j += (c >= 0);
    ++r;
  }
  return r + (i_end - i) + (j_end - j);
}

// Merges t[i, i_end) and s[j, j_end) into the result from entry r; returns the entry after the
// last one written. torch's merge exactly: the smaller coordinate is taken first, and equal
// coordinates make one entry, so operands that are not coalesced give torch's entries in
// torch's order. block: the values of one entry (1 unless the tensors have dense modes).
template <typename scalar_t, int D, bool Unit, bool Hybrid>
int64_t coo_merge(const CooIndex& t, const scalar_t* tv, int64_t i, int64_t i_end,
                  const CooIndex& s, const scalar_t* sv, int64_t j, int64_t j_end,
                  int64_t sparse_dim, int64_t block, const Arithmetic<scalar_t, Unit>& op,
                  int64_t* ri, int64_t r_stride, scalar_t* rv, int64_t r) {
  if constexpr (!Hybrid) block = 1;
  while (i < i_end && j < j_end) {
    const int c = coo_compare<D>(t, i, s, j, sparse_dim);
    if (c < 0) {
      coo_copy_index<D>(ri, r_stride, r, t, i, sparse_dim);
      for (int64_t k = 0; k < block; ++k) rv[r * block + k] = op.only_t(tv[i * block + k]);
      ++i;
    } else if (c > 0) {
      coo_copy_index<D>(ri, r_stride, r, s, j, sparse_dim);
      for (int64_t k = 0; k < block; ++k) rv[r * block + k] = op.only_s(sv[j * block + k]);
      ++j;
    } else {
      coo_copy_index<D>(ri, r_stride, r, s, j, sparse_dim);
      for (int64_t k = 0; k < block; ++k)
        rv[r * block + k] = op.both(tv[i * block + k], sv[j * block + k]);
      ++i;
      ++j;
    }
    ++r;
  }
  for (; i < i_end; ++i, ++r) {
    coo_copy_index<D>(ri, r_stride, r, t, i, sparse_dim);
    for (int64_t k = 0; k < block; ++k) rv[r * block + k] = op.only_t(tv[i * block + k]);
  }
  for (; j < j_end; ++j, ++r) {
    coo_copy_index<D>(ri, r_stride, r, s, j, sparse_dim);
    for (int64_t k = 0; k < block; ++k) rv[r * block + k] = op.only_s(sv[j * block + k]);
  }
  return r;
}

// The first entry of a in [lo, hi) not before entry k of `key` (a coalesced, so sorted).
template <int D>
int64_t coo_lower_bound(const CooIndex& a, int64_t lo, int64_t hi, const CooIndex& key,
                        int64_t k, int64_t sparse_dim) {
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (coo_compare<D>(a, mid, key, k, sparse_dim) < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

// Where the parallel merge of coalesced t and s splits near merge position d (d entries of the
// two operands before it): (i, j) such that t[0, i) and s[0, j) hold exactly the coordinates
// before some coordinate K. Found as the merge path's split at d, then moved to K, the next
// coordinate in merge order there, so equal coordinates of t and s never fall in two chunks.
template <int D>
std::pair<int64_t, int64_t> coo_split(const CooIndex& t, const CooIndex& s, int64_t d,
                                      int64_t sparse_dim) {
  int64_t lo = std::max<int64_t>(0, d - s.nnz);
  int64_t hi = std::min<int64_t>(d, t.nnz);
  while (lo < hi) {
    const int64_t i = lo + (hi - lo) / 2;
    // i < hi <= d and i >= d - s.nnz, so d - i - 1 is an entry of s.
    if (coo_compare<D>(t, i, s, d - i - 1, sparse_dim) <= 0)
      lo = i + 1;
    else
      hi = i;
  }
  int64_t i = lo, j = d - lo;
  if (i < t.nnz && (j >= s.nnz || coo_compare<D>(t, i, s, j, sparse_dim) <= 0)) {
    j = coo_lower_bound<D>(s, 0, s.nnz, t, i, sparse_dim);
  } else if (j < s.nnz) {
    i = coo_lower_bound<D>(t, 0, t.nnz, s, j, sparse_dim);
  }
  return {i, j};
}

// A tensor's values with any conjugate or negative view bit applied, as dtype.
at::Tensor plain_values(const at::Tensor& values, at::ScalarType dtype) {
  return values.resolve_conj().resolve_neg().to(dtype).contiguous();
}

at::Tensor coo_tensor(const at::Tensor& like, const at::Tensor& indices, const at::Tensor& values,
                      bool coalesced) {
  return at::_sparse_coo_tensor_with_dims_and_tensors(
      like.sparse_dim(), like.dense_dim(), like.sizes(), indices, values,
      values.options().layout(c10::kSparse), coalesced);
}

// t + alpha * s when an operand stores nothing, as torch's kernel answers it: with s empty, a
// copy of t (copy_sparse_to_sparse_); with t empty, s times alpha (mul_out_sparse_scalar),
// computed in s's dtype and then converted, with s's coalesced flag either way.
at::Tensor coo_sum_with_empty(const at::Tensor& self, const at::Tensor& other,
                              const c10::Scalar& alpha, at::ScalarType dtype) {
  if (other._nnz() == 0) {
    return coo_tensor(self, self._indices().clone(),
                      self._values().resolve_conj().resolve_neg().to(dtype, false, true),
                      self.is_coalesced());
  }
  at::Tensor values = other._values().resolve_conj().resolve_neg().mul(alpha).to(dtype);
  return coo_tensor(other, other._indices().clone(), values.contiguous(), other.is_coalesced());
}

// t + alpha * s for two COO tensors of one shape (coo_merge_applies): torch's dtype and alpha
// checks, then an empty operand as torch answers it, else the merge.
at::Tensor coo_sum(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  const at::ScalarType dtype = at::promoteTypes(self.scalar_type(), other.scalar_type());
  at::native::alpha_check(dtype, alpha);
  if (self._nnz() == 0 || other._nnz() == 0) return coo_sum_with_empty(self, other, alpha, dtype);
  const int64_t sparse_dim = self.sparse_dim();
  const int64_t dense_dim = self.dense_dim();
  const CooIndices t_indices = coo_indices(self);
  const CooIndices s_indices = coo_indices(other);
  const at::Tensor t_values = plain_values(self._values(), dtype);
  const at::Tensor s_values = plain_values(other._values(), dtype);
  const CooIndex& t = t_indices.index;
  const CooIndex& s = s_indices.index;
  const int64_t block = t.nnz == 0 ? 1 : t_values.numel() / t.nnz;
  const bool coalesced = self.is_coalesced() && other.is_coalesced();
  const int64_t total = t.nnz + s.nnz;
  const bool unit = is_one(alpha);

  std::vector<int64_t> value_sizes = t_values.sizes().vec();
  at::Tensor r_indices;
  at::Tensor r_values;

  // A parallel merge (parallel_loop): `parts` parts of kPiecesPerPart chunks each, chunk k
  // from split point (i_k, j_k) to (i_k+1, j_k+1); its entries counted, then merged.
  const int64_t parts = coalesced ? loop_parts(total * block, kMergeMinPart) : 1;
  const bool parallel = parts > 1;
  const int64_t chunks = parts * kPiecesPerPart;
  std::vector<std::pair<int64_t, int64_t>> splits;
  std::vector<int64_t> offsets;
  auto plan = [&](auto d_tag) {
    constexpr int D = decltype(d_tag)::value;
    splits.assign(chunks + 1, {0, 0});
    splits[chunks] = {t.nnz, s.nnz};
    offsets.assign(chunks + 1, 0);
    // Chunk k finds its own first split point and the next chunk's (one function of the merge
    // position, so the next chunk finds the same point) and counts its entries.
    parallel_loop(chunks, parts, 1, [&](int64_t begin, int64_t end) {
      for (int64_t k = begin; k < end; ++k) {
        const std::pair<int64_t, int64_t> first =
            k == 0 ? std::pair<int64_t, int64_t>{0, 0}
                   : coo_split<D>(t, s, total * k / chunks, sparse_dim);
        const std::pair<int64_t, int64_t> next =
            k + 1 == chunks ? std::pair<int64_t, int64_t>{t.nnz, s.nnz}
                            : coo_split<D>(t, s, total * (k + 1) / chunks, sparse_dim);
        splits[k] = first;
        offsets[k + 1] =
            coo_merge_count<D>(t, first.first, next.first, s, first.second, next.second, sparse_dim);
      }
    });
    for (int64_t k = 0; k < chunks; ++k) offsets[k + 1] += offsets[k];
  };

  auto run = [&](auto d_tag, auto unit_tag, auto hybrid_tag) {
    constexpr int D = decltype(d_tag)::value;
    constexpr bool Unit = decltype(unit_tag)::value;
    constexpr bool Hybrid = decltype(hybrid_tag)::value;
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
        at::kHalf, at::kBFloat16, at::kBool, dtype, "scorch_coo_sum", [&] {
          const Arithmetic<scalar_t, Unit> op{torch_alpha<scalar_t>(alpha)};
          const scalar_t* tv = t_values.data_ptr<scalar_t>();
          const scalar_t* sv = s_values.data_ptr<scalar_t>();
          if (!parallel) {
            r_indices = at::empty({sparse_dim, total}, t_indices.tensor.options());
            value_sizes[0] = total;
            r_values = at::empty(value_sizes, t_values.options());
            const int64_t written = coo_merge<scalar_t, D, Unit, Hybrid>(
                t, tv, 0, t.nnz, s, sv, 0, s.nnz, sparse_dim, block, op,
                r_indices.data_ptr<int64_t>(), total, r_values.data_ptr<scalar_t>(), 0);
            // As torch's result: the arrays sized for every entry of both operands, narrowed
            // to the entries written.
            r_indices = r_indices.narrow(1, 0, written);
            r_values = r_values.narrow(0, 0, written);
            return;
          }
          const int64_t written = offsets[chunks];
          r_indices = at::empty({sparse_dim, written}, t_indices.tensor.options());
          value_sizes[0] = written;
          r_values = at::empty(value_sizes, t_values.options());
          int64_t* ri = r_indices.data_ptr<int64_t>();
          scalar_t* rv = r_values.data_ptr<scalar_t>();
          parallel_loop(chunks, parts, 1, [&](int64_t begin, int64_t end) {
            for (int64_t k = begin; k < end; ++k)
              coo_merge<scalar_t, D, Unit, Hybrid>(
                  t, tv, splits[k].first, splits[k + 1].first, s, sv, splits[k].second,
                  splits[k + 1].second, sparse_dim, block, op, ri, written, rv, offsets[k]);
          });
        });
  };

  using One = std::integral_constant<int, 1>;
  using Two = std::integral_constant<int, 2>;
  using Any = std::integral_constant<int, 0>;
  using True = std::true_type;
  using False = std::false_type;
  if (dense_dim > 0) {
    if (parallel) plan(Any{});
    unit ? run(Any{}, True{}, True{}) : run(Any{}, False{}, True{});
  } else if (sparse_dim == 1) {
    if (parallel) plan(One{});
    unit ? run(One{}, True{}, False{}) : run(One{}, False{}, False{});
  } else if (sparse_dim == 2) {
    if (parallel) plan(Two{});
    unit ? run(Two{}, True{}, False{}) : run(Two{}, False{}, False{});
  } else {
    if (parallel) plan(Any{});
    unit ? run(Any{}, True{}, False{}) : run(Any{}, False{}, False{});
  }

  // Not coalesced again, however many entries repeat a coordinate: torch's kernel (2.13)
  // leaves its result as merged.
  return coo_tensor(self, r_indices, r_values, coalesced);
}

// The merges and the strided sums take every dtype torch's kernels add except complex32,
// whose arithmetic torch's axpy loop does not dispatch; torch's kernel answers that one.
bool native_dtype(at::ScalarType dtype) { return dtype != at::kComplexHalf; }

// Whether Scorch serves self + alpha * other natively: two COO tensors on the CPU, of one shape,
// split alike into sparse and dense dims unless one of them stores nothing (torch's kernel
// copies the other then, before it compares the splits). torch's kernel raises for the rest.
bool coo_merge_applies(const at::Tensor& self, const at::Tensor& other) {
  if (self.layout() != c10::kSparse || other.layout() != c10::kSparse) return false;
  if (!self.device().is_cpu() || !other.device().is_cpu()) return false;
  if (!self.sizes().equals(other.sizes())) return false;
  if (!native_dtype(at::promoteTypes(self.scalar_type(), other.scalar_type()))) return false;
  if (self._nnz() == 0 || other._nnz() == 0) return true;
  return self.sparse_dim() == other.sparse_dim() && self.dense_dim() == other.dense_dim();
}

// --------------------------------------------------------------------------------------------
// CSR and CSC: the merge
// --------------------------------------------------------------------------------------------

std::pair<at::Tensor, at::Tensor> compressed_arrays(const at::Tensor& x) {
  if (x.layout() == c10::kSparseCsr) return {x.crow_indices(), x.col_indices()};
  return {x.ccol_indices(), x.row_indices()};
}

// Whether the merge serves self + alpha * other: two CSR (or two CSC) matrices on the CPU, of
// one shape, without batch or dense dims. Index dtypes that differ are both read as int64.
bool compressed_merge_applies(const at::Tensor& self, const at::Tensor& other) {
  const c10::Layout layout = self.layout();
  if (!(layout == c10::kSparseCsr || layout == c10::kSparseCsc) || other.layout() != layout)
    return false;
  if (!self.device().is_cpu() || !other.device().is_cpu()) return false;
  if (self.dim() != 2 || other.dim() != 2 || !self.sizes().equals(other.sizes())) return false;
  return self.dense_dim() == 0 && other.dense_dim() == 0 &&
         native_dtype(at::promoteTypes(self.scalar_type(), other.scalar_type()));
}

// Row (or column) r of the merge: the union of t's and s's sorted plain indices in it.
template <typename index_t>
SCORCH_TS_INLINE int64_t row_count(const index_t* tc, int64_t i, int64_t i_end, const index_t* sc,
                                   int64_t j, int64_t j_end) {
  int64_t n = 0;
  while (i < i_end && j < j_end) {
    const index_t x = tc[i], y = sc[j];
    i += (x <= y);
    j += (y <= x);
    ++n;
  }
  return n + (i_end - i) + (j_end - j);
}

template <typename index_t, typename scalar_t, typename Op>
SCORCH_TS_INLINE void row_merge(const index_t* tc, const scalar_t* tv, int64_t i, int64_t i_end,
                                const index_t* sc, const scalar_t* sv, int64_t j, int64_t j_end,
                                const Op& op, index_t* rc, scalar_t* rv, int64_t r) {
  while (i < i_end && j < j_end) {
    const index_t x = tc[i], y = sc[j];
    if (x < y) {
      rc[r] = x;
      rv[r] = op.only_t(tv[i++]);
    } else if (y < x) {
      rc[r] = y;
      rv[r] = op.only_s(sv[j++]);
    } else {
      rc[r] = x;
      rv[r] = op.both(tv[i++], sv[j++]);
    }
    ++r;
  }
  for (; i < i_end; ++i, ++r) {
    rc[r] = tc[i];
    rv[r] = op.only_t(tv[i]);
  }
  for (; j < j_end; ++j, ++r) {
    rc[r] = sc[j];
    rv[r] = op.only_s(sv[j]);
  }
}

// An operand of compressed_sum with each row's (column's) plain indices in ascending order: the
// operand's own arrays when they already are, else copies in which each row is sorted on its
// own (by index, then by position, so repeats keep their order), the values gathered to match.
// torch accepts a CSR tensor whose columns are out of order within a row (its invariant checks
// are off by default), and the merge reads two rows in step, which unites them only when both
// ascend: on rows [4, 0, 2] and [2, 4, 1] it stored column 2 twice. One pass finds whether any
// row descends; only then is each row sorted, O(nnz log k) for rows of k entries.
template <typename index_t>
std::pair<at::Tensor, at::Tensor> rows_in_order(const at::Tensor& p, const at::Tensor& c,
                                                const at::Tensor& values) {
  const index_t* pp = p.data_ptr<index_t>();
  const index_t* cp = c.data_ptr<index_t>();
  const int64_t outer = p.numel() - 1;
  const int64_t parts = loop_parts(c.numel(), kMergeMinPart);
  std::atomic<bool> descends{false};
  parallel_loop(outer, parts, outer, [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1 && !descends.load(std::memory_order_relaxed); ++r)
      for (int64_t k = int64_t{pp[r]} + 1; k < int64_t{pp[r + 1]}; ++k)
        if (cp[k - 1] > cp[k]) {
          descends.store(true, std::memory_order_relaxed);
          return;
        }
  });
  if (!descends.load()) return {c, values};
  at::Tensor sorted = at::empty_like(c);
  at::Tensor perm = at::empty({c.numel()}, c.options().dtype(at::kLong));
  index_t* sp = sorted.data_ptr<index_t>();
  int64_t* pm = perm.data_ptr<int64_t>();
  parallel_loop(outer, parts, outer, [&](int64_t r0, int64_t r1) {
    std::vector<std::pair<index_t, int64_t>> row;
    for (int64_t r = r0; r < r1; ++r) {
      const int64_t b = pp[r], e = pp[r + 1];
      row.clear();
      for (int64_t k = b; k < e; ++k) row.emplace_back(cp[k], k);
      std::sort(row.begin(), row.end());
      for (int64_t k = b; k < e; ++k) {
        sp[k] = row[k - b].first;
        pm[k] = row[k - b].second;
      }
    }
  });
  return {sorted, values.index_select(0, perm)};
}

// t + alpha * s for two CSR (two CSC) matrices of one shape (compressed_merge_applies): a
// count of each compressed row's union, its prefix sum, then the rows merged, in parallel
// over rows. The result has the operands' layout, torch's result dtype and self's index dtype
// (torch's MKL kernel writes its result into a tensor shaped like self). The values are MKL's
// (MklArithmetic).
at::Tensor compressed_sum(const at::Tensor& self, const at::Tensor& other,
                          const c10::Scalar& alpha) {
  const at::ScalarType dtype = at::promoteTypes(self.scalar_type(), other.scalar_type());
  at::native::alpha_check(dtype, alpha);
  const auto [tp_, tc_] = compressed_arrays(self);
  const auto [sp_, sc_] = compressed_arrays(other);
  // The merge reads both operands in one index dtype: theirs, or int64 when they differ, the
  // result then converted to self's.
  const at::ScalarType self_index_dtype = tp_.scalar_type();
  const at::ScalarType index_dtype =
      tp_.scalar_type() == sp_.scalar_type() ? tp_.scalar_type() : at::kLong;
  const at::Tensor tp = tp_.to(index_dtype).contiguous();
  const at::Tensor sp = sp_.to(index_dtype).contiguous();
  at::Tensor tc = tc_.to(index_dtype).contiguous(), sc = sc_.to(index_dtype).contiguous();
  at::Tensor t_values = plain_values(self.values(), dtype);
  at::Tensor s_values = plain_values(other.values(), dtype);
  AT_DISPATCH_INDEX_TYPES(index_dtype, "scorch_compressed_sum_order", [&] {
    std::tie(tc, t_values) = rows_in_order<index_t>(tp, tc, t_values);
    std::tie(sc, s_values) = rows_in_order<index_t>(sp, sc, s_values);
  });
  const int64_t outer = tp.numel() - 1;
  const int64_t total = t_values.numel() + s_values.numel();
  const int64_t parts = loop_parts(total, kMergeMinPart);
  const bool unit = is_one(alpha);
  at::Tensor rp = at::empty({outer + 1}, tp.options());
  at::Tensor rc;
  at::Tensor rv;
  AT_DISPATCH_INDEX_TYPES(tp.scalar_type(), "scorch_compressed_sum", [&] {
    const index_t* tpp = tp.data_ptr<index_t>();
    const index_t* tcp = tc.data_ptr<index_t>();
    const index_t* spp = sp.data_ptr<index_t>();
    const index_t* scp = sc.data_ptr<index_t>();
    index_t* rpp = rp.data_ptr<index_t>();
    rpp[0] = 0;
    // body(r0, r1) over every row, in parallel pieces of about equal numbers of stored entries
    // of the two operands, each piece the rows that start in its range of entries.
    auto over_rows = [&](auto&& body) {
      if (parts <= 1) return body(int64_t{0}, outer);
      auto first_row = [&](int64_t e) {  // the first row with at least e entries before it
        int64_t lo = 0, hi = outer;
        while (lo < hi) {
          const int64_t mid = lo + (hi - lo) / 2;
          if (int64_t{tpp[mid]} + int64_t{spp[mid]} < e)
            lo = mid + 1;
          else
            hi = mid;
        }
        return lo;
      };
      parallel_loop(total, parts, total, [&](int64_t e0, int64_t e1) {
        body(first_row(e0), e1 == total ? outer : first_row(e1));
      });
    };
    auto count_rows = [&](int64_t begin, int64_t end) {
      for (int64_t r = begin; r < end; ++r)
        rpp[r + 1] = static_cast<index_t>(row_count(tcp, tpp[r], tpp[r + 1], scp, spp[r], spp[r + 1]));
    };
    over_rows(count_rows);
    // The prefix sum in int64, so a result past the range of its index dtype (self's) is
    // refused, not wrapped.
    const int64_t index_max = self_index_dtype == at::kInt
                                  ? int64_t{std::numeric_limits<int32_t>::max()}
                                  : std::numeric_limits<int64_t>::max();
    int64_t running = 0;
    for (int64_t r = 0; r < outer; ++r) {
      running += static_cast<int64_t>(rpp[r + 1]);
      TORCH_CHECK(running <= index_max, "add: the sum has more entries than its index dtype ",
                  self_index_dtype, " holds");
      rpp[r + 1] = static_cast<index_t>(running);
    }
    rc = at::empty({running}, tc.options());
    rv = at::empty({running}, t_values.options());
    index_t* rcp = rc.data_ptr<index_t>();
    auto merge = [&](auto unit_tag) {
      constexpr bool Unit = decltype(unit_tag)::value;
      AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
          at::kHalf, at::kBFloat16, at::kBool, dtype, "scorch_compressed_sum", [&] {
            const MklArithmetic<scalar_t, Unit> op{torch_alpha<scalar_t>(alpha)};
            const scalar_t* tv = t_values.data_ptr<scalar_t>();
            const scalar_t* sv = s_values.data_ptr<scalar_t>();
            scalar_t* rvp = rv.data_ptr<scalar_t>();
            auto merge_rows = [&](int64_t begin, int64_t end) {
              for (int64_t r = begin; r < end; ++r)
                row_merge(tcp, tv, tpp[r], tpp[r + 1], scp, sv, spp[r], spp[r + 1], op, rcp, rvp,
                          rpp[r]);
            };
            over_rows(merge_rows);
          });
    };
    unit ? merge(std::true_type{}) : merge(std::false_type{});
  });
  if (index_dtype != self_index_dtype) {
    rp = rp.to(self_index_dtype);
    rc = rc.to(self_index_dtype);
  }
  return at::_sparse_compressed_tensor_unsafe(rp, rc, rv, self.sizes(),
                                              rv.options().layout(self.layout()));
}

// --------------------------------------------------------------------------------------------
// A strided tensor and a sparse one of the same shape: a strided result
// --------------------------------------------------------------------------------------------

// Whether Scorch serves the sum of a strided tensor and a sparse one natively: one shape, on
// the CPU. torch's kernels take a strided first operand with COO, CSR or CSC, and a CSR or
// CSC first operand with a strided one; COO first with strided they refuse.
bool dense_sparse_applies(const at::Tensor& dense, const at::Tensor& sparse) {
  if (dense.layout() != c10::kStrided || !dense.device().is_cpu() || !sparse.device().is_cpu())
    return false;
  if (!dense.sizes().equals(sparse.sizes())) return false;
  if (!native_dtype(at::result_type(dense, sparse))) return false;
  const c10::Layout layout = sparse.layout();
  if (layout == c10::kSparse) return true;
  return (layout == c10::kSparseCsr || layout == c10::kSparseCsc) && sparse.dim() == 2 &&
         sparse.dense_dim() == 0;
}

// Adds cast_value * the values of COO entries [begin, end) into rp, a contiguous result of the
// operand's shape, as torch's strided-sparse kernel adds them (cast_value: alpha converted to
// scalar_t): with its own loop (loop_add) for a coalesced operand without dense modes, with
// cpublas::axpy (axpy_add) when the operand has dense modes or is not coalesced (Axpy; see
// scatters_by_axpy). D: the number of sparse modes when 1 or 2 (0: any). Hybrid: each entry
// holds a block of values (dense modes), contiguous in the result.
template <typename scalar_t, int D, bool Hybrid, bool Axpy>
void coo_scatter(scalar_t* rp, const CooIndex& coords, const int64_t* strides,
                 int64_t sparse_dim, int64_t block, const scalar_t* vp, scalar_t cast_value,
                 int64_t begin, int64_t end) {
  const int64_t* ip = coords.data;
  const int64_t row = coords.row;
  const int64_t s0 = sparse_dim > 0 ? strides[0] : 0;
  const int64_t s1 = sparse_dim > 1 ? strides[1] : 0;
  const at::opmath_type<scalar_t> a = static_cast<at::opmath_type<scalar_t>>(cast_value);
  auto add = [&](scalar_t& y, scalar_t x) {
    if constexpr (Axpy)
      axpy_add(y, a, x);
    else
      loop_add(y, cast_value, x);
  };
  for (int64_t k = begin; k < end; ++k) {
    int64_t index;
    if constexpr (D == 1) {
      index = ip[k] * s0;
    } else if constexpr (D == 2) {
      index = ip[k] * s0 + ip[row + k] * s1;
    } else {
      index = 0;
      for (int64_t d = 0; d < sparse_dim; ++d) index += strides[d] * ip[d * row + k];
    }
    if constexpr (Hybrid) {
      for (int64_t e = 0; e < block; ++e) add(rp[index + e], vp[k * block + e]);
    } else {
      add(rp[index], vp[k]);
    }
  }
}

// Whether torch's strided-sparse kernel adds a COO operand's values with cpublas::axpy rather
// than its own loop: when the operand has dense modes, or is not coalesced and stores more than
// one entry (add_out_dense_sparse_cpu, torch 2.13).
bool scatters_by_axpy(const at::Tensor& sparse) {
  return sparse.dense_dim() > 0 || (!sparse.is_coalesced() && sparse._nnz() > 1);
}

// Calls f(D, Hybrid) as integral constants for a COO operand's sparse modes and dense modes.
template <typename F>
void with_coo_kind(int64_t sparse_dim, int64_t dense_dim, F&& f) {
  using One = std::integral_constant<int, 1>;
  using Two = std::integral_constant<int, 2>;
  using Any = std::integral_constant<int, 0>;
  if (dense_dim > 0) return f(Any{}, std::true_type{});
  if (sparse_dim == 1) return f(One{}, std::false_type{});
  if (sparse_dim == 2) return f(Two{}, std::false_type{});
  f(Any{}, std::false_type{});
}

// Adds cast_value * the values of compressed rows (CSR) or columns (CSC) [begin, end) into rp,
// a contiguous matrix with `columns` columns.
template <typename scalar_t, typename index_t, bool ByRow>
void compressed_scatter(scalar_t* rp, const index_t* pp, const index_t* cp, int64_t columns,
                        const scalar_t* vp, scalar_t cast_value, int64_t begin, int64_t end) {
  for (int64_t r = begin; r < end; ++r) {
    scalar_t* row = ByRow ? rp + r * columns : rp + r;
    for (int64_t k = pp[r]; k < pp[r + 1]; ++k) {
      if constexpr (ByRow)
        loop_add(row[cp[k]], cast_value, vp[k]);
      else
        loop_add(row[int64_t{cp[k]} * columns], cast_value, vp[k]);
    }
  }
}

// The rows (or columns) of a compressed matrix that a piece [e0, e1) of a loop over its nnz
// stored entries runs: those whose first entry is in the piece (pp: its compressed indices,
// `outer` rows), and the piece that ends the loop also every row after its last entry. So each
// row is run by one piece, and a piece takes only whole rows.
template <typename index_t>
std::pair<int64_t, int64_t> rows_of_entries(const index_t* pp, int64_t outer, int64_t nnz,
                                            int64_t e0, int64_t e1) {
  auto first_row = [&](int64_t e) {
    return std::lower_bound(pp, pp + outer, e,
                            [](index_t a, int64_t b) { return int64_t{a} < b; }) -
           pp;
  };
  return {first_row(e0), e1 == nnz ? outer : first_row(e1)};
}

// result += scale * sparse, result contiguous, of sparse's shape and of the dtype the values are
// added in. Entries are added in stored order when a COO operand is not coalesced, so repeated
// coordinates accumulate in that order; otherwise in parallel (parallel_loop), each coordinate
// then written by one thread (a CSR matrix's rows are disjoint rows of the result, a CSC
// matrix's columns disjoint columns, and a piece takes whole rows or columns).
void accumulate(at::Tensor& result, const at::Tensor& sparse, const c10::Scalar& scale) {
  const at::ScalarType dtype = result.scalar_type();
  if (sparse.layout() == c10::kSparse) {
    const int64_t nnz = sparse._nnz();
    if (nnz == 0) return;
    const int64_t sparse_dim = sparse.sparse_dim();
    const CooIndices indices = coo_indices(sparse);
    const at::Tensor values = plain_values(sparse._values(), dtype);
    const int64_t block = values.numel() / nnz;
    std::vector<int64_t> strides(sparse_dim);
    for (int64_t d = 0; d < sparse_dim; ++d) strides[d] = result.stride(d);
    const int64_t parts = sparse.is_coalesced() ? loop_parts(nnz * block, kScatterMinPart) : 1;
    const bool by_axpy = scatters_by_axpy(sparse);
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
        at::kHalf, at::kBFloat16, at::kBool, dtype, "scorch_dense_coo_sum", [&] {
          const scalar_t cast_value = scale.to<scalar_t>();
          const scalar_t* vp = values.data_ptr<scalar_t>();
          scalar_t* rp = result.data_ptr<scalar_t>();
          with_coo_kind(sparse_dim, sparse.dense_dim(), [&](auto d_tag, auto hybrid_tag) {
            constexpr int D = decltype(d_tag)::value;
            constexpr bool Hybrid = decltype(hybrid_tag)::value;
            auto scatter = [&](auto axpy_tag) {
              constexpr bool Axpy = decltype(axpy_tag)::value;
              parallel_loop(nnz, parts, nnz, [&](int64_t begin, int64_t end) {
                coo_scatter<scalar_t, D, Hybrid, Axpy>(rp, indices.index, strides.data(),
                                                       sparse_dim, block, vp, cast_value, begin,
                                                       end);
              });
            };
            if (by_axpy)
              scatter(std::true_type{});
            else
              scatter(std::false_type{});
          });
        });
    return;
  }
  const auto [p_, c_] = compressed_arrays(sparse);
  const at::Tensor p = p_.contiguous(), c = c_.contiguous();
  const at::Tensor values = plain_values(sparse.values(), dtype);
  const bool by_row = sparse.layout() == c10::kSparseCsr;
  const int64_t outer = p.numel() - 1;
  const int64_t nnz = c.numel();
  const int64_t columns = result.size(1);
  const int64_t parts = loop_parts(nnz, kScatterMinPart);
  AT_DISPATCH_INDEX_TYPES(p.scalar_type(), "scorch_dense_compressed_sum", [&] {
    const index_t* pp = p.data_ptr<index_t>();
    const index_t* cp = c.data_ptr<index_t>();
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
        at::kHalf, at::kBFloat16, at::kBool, dtype, "scorch_dense_compressed_sum", [&] {
          const scalar_t cast_value = scale.to<scalar_t>();
          const scalar_t* vp = values.data_ptr<scalar_t>();
          scalar_t* rp = result.data_ptr<scalar_t>();
          parallel_loop(nnz, parts, nnz, [&](int64_t e0, int64_t e1) {
            const auto [begin, end] = rows_of_entries(pp, outer, nnz, e0, e1);
            if (by_row)
              compressed_scatter<scalar_t, index_t, true>(rp, pp, cp, columns, vp, cast_value,
                                                          begin, end);
            else
              compressed_scatter<scalar_t, index_t, false>(rp, pp, cp, columns, vp, cast_value,
                                                           begin, end);
          });
        });
  });
}

// The out-of-place sum in one pass over the result, for a sparse operand whose entries are in
// the result's element order: a coalesced COO tensor with a sparse mode, or a CSR matrix. The
// result is cut into the parts and pieces of parallel_loop, a piece at most kFillPiece
// elements. Each piece is filled from the strided operand (copied, converted, and scaled when
// dense_scale is set), or with zeros when there is none (dense null), and then the piece's
// sparse entries are added into it while it is still in cache. A piece is a range of elements
// when the fill is a plain copy or a zero fill (of whole value blocks for a COO operand with
// dense modes), else a range of first-mode indices (the fill then copies through torch). The
// same additions in the same order as filling the whole result first and then calling
// accumulate, so the same values. A CSR piece that starts or ends inside a row finds its first
// or last entry there by binary search on the row's column indices, which torch requires to be
// sorted (and distinct) within each row.
bool fills_by_blocks(const at::Tensor& sparse, const at::Tensor& result) {
  if (result.dim() == 0 || result.size(0) == 0) return false;
  if (sparse.layout() == c10::kSparseCsr) return true;
  return sparse.layout() == c10::kSparse && sparse.is_coalesced() && sparse.sparse_dim() >= 1;
}

void fill_and_accumulate(at::Tensor& result, const at::Tensor* dense, const at::Tensor& sparse,
                         const std::optional<c10::Scalar>& dense_scale,
                         const c10::Scalar& sparse_scale) {
  const at::ScalarType dtype = result.scalar_type();
  const int64_t numel = result.numel();
  if (numel == 0) return;
  // A plain copy when nothing converts: the same dtype, contiguous, no conjugate or negative bit.
  const bool raw_copy = dense != nullptr && dense->is_contiguous() &&
                        dense->scalar_type() == dtype && !dense->is_conj() && !dense->is_neg();
  const bool coo = sparse.layout() == c10::kSparse;
  // The loop's unit: `unit` elements, a row of the result, or one element (a COO operand's
  // value block when it has dense modes) when pieces are ranges of elements.
  const bool by_elements = dense == nullptr || raw_copy;
  int64_t unit = numel / result.size(0);
  if (by_elements) {
    unit = 1;
    if (coo)
      for (int64_t d = sparse.sparse_dim(); d < result.dim(); ++d) unit *= result.size(d);
  }
  const int64_t units = numel / unit;
  const int64_t parts = loop_parts(numel, kFillMinPart);
  const int64_t max_piece = std::max<int64_t>(1, kFillPiece / unit);
  const int64_t element_bytes = static_cast<int64_t>(result.element_size());
  char* const result_bytes = static_cast<char*>(result.data_ptr());
  const char* const dense_bytes = raw_copy ? static_cast<const char*>(dense->data_ptr()) : nullptr;
  const at::Tensor flat = by_elements ? result.view({-1}) : at::Tensor();
  auto fill = [&](int64_t u0, int64_t u1) {
    const int64_t e0 = u0 * unit, e1 = u1 * unit;
    // All bits zero is the value 0 of every dtype served here (+0.0, false, 0 + 0i).
    if (dense == nullptr) {
      std::memset(result_bytes + e0 * element_bytes, 0,
                  static_cast<size_t>((e1 - e0) * element_bytes));
    } else if (raw_copy) {
      std::memcpy(result_bytes + e0 * element_bytes, dense_bytes + e0 * element_bytes,
                  static_cast<size_t>((e1 - e0) * element_bytes));
    } else {
      result.narrow(0, u0, u1 - u0).copy_(dense->narrow(0, u0, u1 - u0));
    }
    if (dense_scale.has_value()) {
      if (by_elements)
        flat.narrow(0, e0, e1 - e0).mul_(*dense_scale);
      else
        result.narrow(0, u0, u1 - u0).mul_(*dense_scale);
    }
  };
  if (coo) {
    const int64_t nnz = sparse._nnz();
    const int64_t sparse_dim = sparse.sparse_dim();
    const CooIndices indices = coo_indices(sparse);
    const at::Tensor values = plain_values(sparse._values(), dtype);
    const int64_t block = nnz == 0 ? 1 : values.numel() / nnz;
    std::vector<int64_t> strides(sparse_dim);
    for (int64_t d = 0; d < sparse_dim; ++d) strides[d] = result.stride(d);
    const int64_t* ip = indices.index.data;
    const int64_t row = indices.index.row;
    // An entry's place in the loop's units: its offset in the result over `unit`, or its first
    // coordinate when the units are rows. Increasing from entry to entry: a coalesced tensor's
    // entries are sorted by their coordinates, which is the result's element order.
    std::vector<int64_t> unit_strides(sparse_dim, 0);
    for (int64_t d = 0; d < sparse_dim; ++d)
      unit_strides[d] = by_elements ? strides[d] / unit : (d == 0 ? 1 : 0);
    auto first_entry = [&](int64_t lo, int64_t u) {  // the first entry at or after unit u
      int64_t hi = nnz;
      while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        int64_t place = 0;
        for (int64_t d = 0; d < sparse_dim; ++d) place += ip[d * row + mid] * unit_strides[d];
        if (place < u)
          lo = mid + 1;
        else
          hi = mid;
      }
      return lo;
    };
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
        at::kHalf, at::kBFloat16, at::kBool, dtype, "scorch_dense_coo_fill", [&] {
          const scalar_t cast_value = sparse_scale.to<scalar_t>();
          const scalar_t* vp = nnz == 0 ? nullptr : values.data_ptr<scalar_t>();
          scalar_t* rp = result.data_ptr<scalar_t>();
          with_coo_kind(sparse_dim, sparse.dense_dim(), [&](auto d_tag, auto hybrid_tag) {
            constexpr int D = decltype(d_tag)::value;
            constexpr bool Hybrid = decltype(hybrid_tag)::value;
            parallel_loop(units, parts, max_piece, [&](int64_t u0, int64_t u1) {
              fill(u0, u1);
              const int64_t k0 = first_entry(0, u0);
              const int64_t k1 = first_entry(k0, u1);
              // Coalesced: torch's loop, or axpy for an operand with dense modes.
              coo_scatter<scalar_t, D, Hybrid, Hybrid>(rp, indices.index, strides.data(),
                                                       sparse_dim, block, vp, cast_value, k0, k1);
            });
          });
        });
    return;
  }
  const auto [p_, c_] = compressed_arrays(sparse);
  const at::Tensor p = p_.contiguous(), c = c_.contiguous();
  const at::Tensor values = plain_values(sparse.values(), dtype);
  const int64_t columns = result.size(1);
  AT_DISPATCH_INDEX_TYPES(p.scalar_type(), "scorch_dense_csr_fill", [&] {
    const index_t* pp = p.data_ptr<index_t>();
    const index_t* cp = c.data_ptr<index_t>();
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
        at::kHalf, at::kBFloat16, at::kBool, dtype, "scorch_dense_csr_fill", [&] {
          const scalar_t cast_value = sparse_scale.to<scalar_t>();
          const scalar_t* vp = values.data_ptr<scalar_t>();
          scalar_t* rp = result.data_ptr<scalar_t>();
          auto column_at_least = [](const index_t* first, const index_t* last, int64_t column) {
            return std::lower_bound(first, last, column,
                                    [](index_t a, int64_t b) { return int64_t{a} < b; });
          };
          // Whether each row a piece cuts is ordered, found the first time a piece cuts it:
          // 0 not yet known, 1 ordered, 2 not. torch accepts a CSR tensor whose columns are out
          // of order within a row (its invariant checks are off by default), and torch's own
          // CSR x CSR product returns one; the binary search below is right only on an ordered
          // row, so a row out of order is read whole and only its entries inside the piece are
          // added. Rows no piece cuts need no order and are never checked. Two pieces that
          // check one row at once find the same answer, so the race on a flag is benign (atomic
          // and relaxed). The flags come zeroed from calloc, which for a large block maps zero
          // pages and so writes only the pages of rows that are cut.
          std::unique_ptr<uint8_t, decltype(&std::free)> cut_row_order(nullptr, &std::free);
          if (by_elements && columns > 1) {
            cut_row_order.reset(static_cast<uint8_t*>(
                std::calloc(static_cast<size_t>(result.size(0)), 1)));
            TORCH_CHECK(cut_row_order != nullptr, "scorch: out of memory");
          }
          // The compiler's atomic builtins (GCC and Clang) rather than std::atomic_ref, which
          // is C++20: torch builds extensions as C++17 up to 2.11.
          auto row_ordered = [&](int64_t r) {
            uint8_t* flag = cut_row_order.get() + r;
            uint8_t known = __atomic_load_n(flag, __ATOMIC_RELAXED);
            if (known == 0) {
              bool ordered = true;
              for (index_t k = pp[r] + 1; k < pp[r + 1]; ++k) ordered &= cp[k - 1] < cp[k];
              known = ordered ? 1 : 2;
              __atomic_store_n(flag, known, __ATOMIC_RELAXED);
            }
            return known == 1;
          };
          parallel_loop(units, parts, max_piece, [&](int64_t u0, int64_t u1) {
            fill(u0, u1);
            if (!by_elements) {
              compressed_scatter<scalar_t, index_t, true>(rp, pp, cp, columns, vp, cast_value,
                                                          u0, u1);
              return;
            }
            // Elements [u0, u1): rows u0 / columns to (u1 - 1) / columns, the first and the
            // last perhaps in part.
            const int64_t first = u0 / columns, last = (u1 - 1) / columns;
            for (int64_t r = first; r <= last; ++r) {
              const index_t* begin = cp + pp[r];
              const index_t* end = cp + pp[r + 1];
              scalar_t* row = rp + r * columns;
              const int64_t lo = r == first ? u0 - r * columns : 0;
              const int64_t hi = r == last ? u1 - r * columns : columns;
              if ((lo > 0 || hi < columns) && !row_ordered(r)) {
                for (int64_t k = begin - cp; k < end - cp; ++k)
                  if (int64_t{cp[k]} >= lo && int64_t{cp[k]} < hi)
                    loop_add(row[cp[k]], cast_value, vp[k]);
                continue;
              }
              if (r == first) begin = column_at_least(begin, end, u0 - r * columns);
              if (r == last) end = column_at_least(begin, end, u1 - r * columns);
              for (int64_t k = begin - cp; k < end - cp; ++k) loop_add(row[cp[k]], cast_value, vp[k]);
            }
          });
        });
  });
}

// first + alpha * second, one of them strided and the other sparse (dense_sparse_applies): a
// strided, contiguous result of torch's result dtype. With the strided operand first, as
// torch's kernels compute it: that operand converted, then alpha times each stored value
// added. With the sparse operand first: alpha times the strided one, then each stored value
// added as it is.
at::Tensor dense_sparse_sum(const at::Tensor& first, const at::Tensor& second,
                            const c10::Scalar& alpha) {
  const at::ScalarType dtype = at::result_type(first, second);
  at::native::alpha_check(dtype, alpha);
  const bool sparse_first = first.layout() != c10::kStrided;
  const at::Tensor& dense = sparse_first ? second : first;
  const at::Tensor& sparse = sparse_first ? first : second;
  at::Tensor result = at::empty(dense.sizes(), dense.options().dtype(dtype));
  std::optional<c10::Scalar> dense_scale;
  if (sparse_first && !is_one(alpha)) dense_scale = alpha;
  const c10::Scalar sparse_scale = sparse_first ? c10::Scalar(1) : alpha;
  if (fills_by_blocks(sparse, result)) {
    fill_and_accumulate(result, &dense, sparse, dense_scale, sparse_scale);
  } else {
    result.copy_(dense);
    if (dense_scale.has_value()) result.mul_(*dense_scale);
    accumulate(result, sparse, sparse_scale);
  }
  return result;
}

// Whether `self += alpha * other` (or -=) is served natively for a strided self: self
// contiguous and of the result dtype, so the sum is accumulated into it directly.
bool dense_accumulate_applies(const at::Tensor& self, const at::Tensor& other) {
  return dense_sparse_applies(self, other) && self.is_contiguous() &&
         at::result_type(self, other) == self.scalar_type();
}

// --------------------------------------------------------------------------------------------
// The route to Scorch's element-wise sum
// --------------------------------------------------------------------------------------------

py::object scalar_object(const c10::Scalar& alpha) {
  if (alpha.isBoolean()) return py::bool_(alpha.toBool());
  if (alpha.isIntegral(false)) return py::int_(alpha.toLong());
  if (alpha.isComplex()) {
    const c10::complex<double> z = alpha.toComplexDouble();
    return py::reinterpret_steal<py::object>(PyComplex_FromDoubles(z.real(), z.imag()));
  }
  return py::float_(alpha.toDouble());
}

struct InRoute {
  InRoute() { in_route = true; }
  ~InRoute() { in_route = false; }
};

// Scorch's result for a call torch's kernel refused, or an undefined tensor when there is no
// route or Scorch does not compute the call either (the route returns None). An exception
// Scorch raises while computing it reaches the caller.
at::Tensor routed(const char* name, const at::Tensor& self, const at::Tensor& other,
                  const c10::Scalar& alpha) {
  if (in_route) return at::Tensor();
  py::gil_scoped_acquire gil;
  if (route_function == nullptr) return at::Tensor();
  const InRoute guard;
  py::object result = py::reinterpret_borrow<py::object>(route_function)(
      name, self, other, scalar_object(alpha));
  if (result.is_none()) return at::Tensor();
  return result.cast<at::Tensor>();
}

// torch's kernel, then the route when torch refuses the call: rethrows torch's error when
// Scorch does not compute the call either.
template <typename Torch>
at::Tensor torch_or_routed(const char* name, const at::Tensor& self, const at::Tensor& other,
                           const c10::Scalar& alpha, const char* torch_name,
                           Torch&& torch_kernel) {
  try {
    at::Tensor result;
    {
      const TimedTorch timed(torch_name);
      result = torch_kernel();
    }
    counts.torch_kernel.fetch_add(1, std::memory_order_relaxed);
    return result;
  } catch (const c10::Error&) {
    at::Tensor result = routed(name, self, other, alpha);
    if (!result.defined()) throw;
    counts.routed.fetch_add(1, std::memory_order_relaxed);
    return result;
  }
}

// --------------------------------------------------------------------------------------------
// The kernels
// --------------------------------------------------------------------------------------------


// Calls Scorch's kernels could compute but leave to torch's, because torch computes them in a
// way the result's structure or rounding depends on and Scorch does not reproduce (see "Values").

// COO + COO with both operands storing values: torch's kernel concatenates operands whose values
// are not contiguous instead of merging them, and adds complex values with a BLAS axpy.
bool coo_merge_left_to_torch(const at::Tensor& self, const at::Tensor& other,
                             const c10::Scalar& alpha) {
  if (self._nnz() == 0 || other._nnz() == 0) return false;
  return !self._values().is_contiguous() || !other._values().is_contiguous() ||
         blas_rounds_alpha(at::promoteTypes(self.scalar_type(), other.scalar_type()), alpha);
}

// A strided tensor plus a COO one (or += it): torch's kernel coalesces an operand whose values
// are not contiguous and adds each entry with a strided add_, and adds complex values with a
// BLAS axpy when scatters_by_axpy.
bool strided_sum_left_to_torch(const at::Tensor& sparse, at::ScalarType dtype,
                               const c10::Scalar& alpha) {
  if (sparse.layout() != c10::kSparse || sparse._nnz() == 0) return false;
  return !sparse._values().is_contiguous() ||
         (blas_rounds_alpha(dtype, alpha) && scatters_by_axpy(sparse));
}

// CSR + CSR (CSC + CSC) added, in the calls torch's kernel computes (it refuses subtraction):
// a matrix added to itself, which it computes as a strided sum of the values on every host;
// and, where torch is built with MKL (AT_MKL_ENABLED, torch's condition for its MKL sparse
// add), complex values with alpha other than one when an operand stores nothing (a copy, or
// the values times alpha) or both operands are CSR matrices of one dtype (MKL's sparse add).
// Other complex sums torch's kernel refuses (CSC matrices that both store values, or two
// dtypes), and Scorch's merge computes them.
bool compressed_add_left_to_torch(const at::Tensor& self, const at::Tensor& other,
                                  const c10::Scalar& alpha) {
  if (self.is_same(other)) return true;
#if AT_MKL_ENABLED()
  if (!at::isComplexType(at::promoteTypes(self.scalar_type(), other.scalar_type())) ||
      is_one(alpha))
    return false;
  if (self._nnz() == 0 || other._nnz() == 0) return true;
  return self.layout() == c10::kSparseCsr && self.scalar_type() == other.scalar_type();
#else
  return false;
#endif
}

// Scorch's native result for self + alpha * other when there is one (an undefined tensor
// otherwise): a merge of two sparse operands of one layout, or a strided operand and a sparse
// one. compressed_add: the call is an addition of compressed operands (whose merge
// compressed_add_left_to_torch may leave to torch).
at::Tensor native_sum(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha,
                      bool compressed_add = false) {
  at::Tensor result;
  if (coo_merge_applies(self, other)) {
    if (coo_merge_left_to_torch(self, other, alpha)) return result;
    const Timed timed("coo_sum");
    result = coo_sum(self, other, alpha);
  } else if (compressed_merge_applies(self, other)) {
    if (compressed_add && compressed_add_left_to_torch(self, other, alpha)) return result;
    const Timed timed("compressed_sum");
    result = compressed_sum(self, other, alpha);
  } else if (dense_sparse_applies(self, other)) {
    if (strided_sum_left_to_torch(other, at::result_type(self, other), alpha)) return result;
    const Timed timed("dense_sparse_sum");
    result = dense_sparse_sum(self, other, alpha);
  } else if (dense_sparse_applies(other, self)) {
    // torch's kernel refuses a COO operand first, and multiplies the wrong operand by alpha
    // when a CSR or CSC one is first: Scorch's result, whatever torch's rounding.
    const Timed timed("dense_sparse_sum");
    result = dense_sparse_sum(self, other, alpha);
  } else {
    return result;
  }
  counts.native.fetch_add(1, std::memory_order_relaxed);
  return result;
}

at::Tensor coo_add(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  at::Tensor result = native_sum(self, other, alpha);
  if (result.defined()) return result;
  return torch_or_routed("add", self, other, alpha, "at::native::add_sparse",
                         [&] { return at::native::add_sparse(self, other, alpha); });
}

at::Tensor coo_sub(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  at::native::sub_check(self, other);
  at::Tensor result = native_sum(self, other, -alpha);
  if (result.defined()) return result;
  return torch_or_routed("sub", self, other, alpha, "at::native::sub_sparse",
                         [&] { return at::native::sub_sparse(self, other, alpha); });
}

at::Tensor compressed_add(const at::Tensor& self, const at::Tensor& other,
                          const c10::Scalar& alpha) {
  at::Tensor result = native_sum(self, other, alpha, /*compressed_add=*/true);
  if (result.defined()) return result;
  return torch_or_routed("add", self, other, alpha, "at::native::add_sparse_csr",
                         [&] { return at::native::add_sparse_csr(self, other, alpha); });
}

at::Tensor compressed_sub(const at::Tensor& self, const at::Tensor& other,
                          const c10::Scalar& alpha) {
  at::native::sub_check(self, other);
  at::Tensor result = native_sum(self, other, -alpha);
  if (result.defined()) return result;
  // torch's kernel for this key is its composite one (a strided TensorIterator, which refuses
  // a compressed operand).
  return torch_or_routed("sub", self, other, alpha,
                         "at::compositeexplicitautogradnonfunctional::sub", [&] {
                           return at::compositeexplicitautogradnonfunctional::sub(self, other,
                                                                                  alpha);
                         });
}

// A COO tensor as a strided one. torch's kernel (sparse_to_dense, TensorConversions.cpp, 2.13)
// is at::zeros(...).add_(self), whose add_ is coo_add_ above: zeros, then each stored value
// added in stored order. The same additions here, with the zero fill done block by block just
// before the block's entries are added (fill_and_accumulate) when the entries are ordered by
// their first coordinate, so the result is written once instead of twice. A stored -0.0 gives
// +0.0, as 0 + -0.0 does in torch's kernel. A dtype argument, which torch's kernel refuses,
// and a value dtype not served here go to torch's kernel.
at::Tensor coo_to_dense(const at::Tensor& self, std::optional<at::ScalarType> dtype,
                        std::optional<bool> masked_grad) {
  if (dtype.has_value() || !self.device().is_cpu() || !native_dtype(self.scalar_type())) {
    counts.torch_kernel.fetch_add(1, std::memory_order_relaxed);
    const TimedTorch timed("at::native::sparse_to_dense");
    return at::native::sparse_to_dense(self, dtype, masked_grad);
  }
  at::Tensor result;
  {
    const Timed timed("coo_to_dense");
    result = at::empty(self.sizes(), self.options().layout(c10::kStrided));
    if (fills_by_blocks(self, result)) {
      fill_and_accumulate(result, nullptr, self, std::nullopt, c10::Scalar(1));
    } else {
      result.zero_();
      accumulate(result, self, c10::Scalar(1));
    }
  }
  counts.native.fetch_add(1, std::memory_order_relaxed);
  return result;
}

// In place: a result becomes self's contents. A sparse self takes the result's arrays (and,
// when self stored nothing, its split into sparse and dense dims); a strided self is
// overwritten with it.
at::Tensor& adopt(at::Tensor& self, const at::Tensor& result) {
  // A copy: the resize functions below rewrite the sizes self.sizes() would point into.
  const std::vector<int64_t> size = self.sizes().vec();
  if (self.layout() == c10::kStrided) {
    self.copy_(result);
  } else if (self.layout() == c10::kSparse) {
    if (self.sparse_dim() != result.sparse_dim() || self.dense_dim() != result.dense_dim())
      self.sparse_resize_(size, result.sparse_dim(), result.dense_dim());
    at::sparse::alias_into_sparse(self, result._indices(), result._values());
    self._coalesced_(result.is_coalesced());
  } else {
    const auto [p, c] = compressed_arrays(result);
    at::sparse_csr::get_sparse_csr_impl(self)->set_member_tensors(p, c, result.values(), size);
  }
  return self;
}

bool adoptable(const at::Tensor& self, const at::Tensor& result) {
  return result.defined() && result.layout() == self.layout() &&
         result.scalar_type() == self.scalar_type() && result.sizes().equals(self.sizes());
}

// self += alpha * other (negate: -=). Served natively: two sparse operands of one layout whose
// sum has self's dtype (torch's kernel handles a promotion, and refuses one self cannot
// hold), the result's arrays becoming self's, or a COO other that stores nothing, which leaves
// self as it is (as torch's kernel does); a contiguous strided self of the result dtype, the sparse
// operand accumulated into it. Otherwise torch's kernel, and for a call it refuses, Scorch's
// result when that has self's shape, layout and dtype.
template <typename Torch>
at::Tensor& inplace(at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha,
                    bool negate, const char* torch_name, Torch&& torch_kernel) {
  const c10::Scalar scale = negate ? -alpha : alpha;
  const bool merge =
      (coo_merge_applies(self, other) && !coo_merge_left_to_torch(self, other, scale)) ||
      (compressed_merge_applies(self, other) &&
       (negate || !compressed_add_left_to_torch(self, other, alpha)));
  if (merge && at::promoteTypes(self.scalar_type(), other.scalar_type()) == self.scalar_type()) {
    counts.native.fetch_add(1, std::memory_order_relaxed);
    if (self.layout() == c10::kSparse && other._nnz() == 0) {
      at::native::alpha_check(self.scalar_type(), alpha);
      return self;
    }
    const bool coo = self.layout() == c10::kSparse;
    const Timed timed(coo ? "coo_sum" : "compressed_sum");
    return adopt(self, coo ? coo_sum(self, other, scale) : compressed_sum(self, other, scale));
  }
  if (dense_accumulate_applies(self, other) &&
      !strided_sum_left_to_torch(other, self.scalar_type(), scale)) {
    at::native::alpha_check(self.scalar_type(), alpha);
    counts.native.fetch_add(1, std::memory_order_relaxed);
    const Timed timed("accumulate");
    accumulate(self, other, scale);
    return self;
  }
  try {
    at::Tensor* result;
    {
      const TimedTorch timed(torch_name);
      result = &torch_kernel();
    }
    counts.torch_kernel.fetch_add(1, std::memory_order_relaxed);
    return *result;
  } catch (const c10::Error&) {
    const at::Tensor result = routed(negate ? "sub" : "add", self, other, alpha);
    if (!adoptable(self, result)) throw;
    counts.routed.fetch_add(1, std::memory_order_relaxed);
    return adopt(self, result);
  }
}

at::Tensor& coo_add_(at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  return inplace(self, other, alpha, false, "at::native::add_sparse_",
                 [&]() -> at::Tensor& { return at::native::add_sparse_(self, other, alpha); });
}

at::Tensor& coo_sub_(at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  at::native::sub_check(self, other);
  return inplace(self, other, alpha, true, "at::native::sub_sparse_",
                 [&]() -> at::Tensor& { return at::native::sub_sparse_(self, other, alpha); });
}

at::Tensor& compressed_add_(at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  return inplace(self, other, alpha, false, "at::native::add_sparse_csr_",
                 [&]() -> at::Tensor& { return at::native::add_sparse_csr_(self, other, alpha); });
}

at::Tensor& compressed_sub_(at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  at::native::sub_check(self, other);
  return inplace(self, other, alpha, true, "at::compositeexplicitautogradnonfunctional::sub_",
                 [&]() -> at::Tensor& {
                   return at::compositeexplicitautogradnonfunctional::sub_(self, other, alpha);
                 });
}

// --------------------------------------------------------------------------------------------
// Installation
// --------------------------------------------------------------------------------------------

// torch warns once when a kernel replaces one it registered; the replacement is the point.
struct Silent : c10::WarningHandler {
  void process(const c10::Warning&) override {}
};

void install(py::object route, py::object timing_capsule) {
  if (!PyCallable_Check(route.ptr())) throw py::type_error("route must be callable");
  const scorch_timing::TimingApi* api = nullptr;
  if (PyCapsule_IsValid(timing_capsule.ptr(), scorch_timing::kTimingApiCapsule)) {
    api = static_cast<const scorch_timing::TimingApi*>(
        PyCapsule_GetPointer(timing_capsule.ptr(), scorch_timing::kTimingApiCapsule));
  }
  if (!scorch_timing::timing_api_matches(api)) {
    throw py::value_error(
        "timing_api must be the scorch_ops.timing_api capsule of a scorch_ops compiled from "
        "the sources this module was compiled from");
  }
  timing_api.store(api, std::memory_order_relaxed);
  Py_XSETREF(route_function, route.inc_ref().ptr());
  if (sparse_library != nullptr) return;
  Silent silent;
  c10::WarningUtils::WarningHandlerGuard guard(&silent);
  auto* sparse = new torch::Library(torch::Library::IMPL, "aten", c10::DispatchKey::SparseCPU,
                                    __FILE__, __LINE__);
  sparse->impl("add.Tensor", TORCH_FN(coo_add));
  sparse->impl("sub.Tensor", TORCH_FN(coo_sub));
  sparse->impl("add_.Tensor", TORCH_FN(coo_add_));
  sparse->impl("sub_.Tensor", TORCH_FN(coo_sub_));
  sparse->impl("_to_dense", TORCH_FN(coo_to_dense));
  auto* compressed = new torch::Library(torch::Library::IMPL, "aten",
                                        c10::DispatchKey::SparseCsrCPU, __FILE__, __LINE__);
  compressed->impl("add.Tensor", TORCH_FN(compressed_add));
  compressed->impl("sub.Tensor", TORCH_FN(compressed_sub));
  compressed->impl("add_.Tensor", TORCH_FN(compressed_add_));
  compressed->impl("sub_.Tensor", TORCH_FN(compressed_sub_));
  sparse_library = sparse;
  compressed_library = compressed;
}

void uninstall() {
  delete sparse_library;
  delete compressed_library;
  sparse_library = nullptr;
  compressed_library = nullptr;
  Py_CLEAR(route_function);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Scorch's kernels for torch's + and - of sparse tensors (scorch._core.torch_operators)";
  m.def("install", &install, py::arg("route"), py::arg("timing_api"),
        "Serve aten::add/sub(_).Tensor for torch's SparseCPU and SparseCsrCPU keys, and "
        "aten::_to_dense for SparseCPU; route is "
        "called as route(name, self, other, alpha) for a call torch's kernel refuses, and "
        "timing_api is scorch_ops.timing_api, through which scorch.timing() records the kernels");
  m.def("uninstall", &uninstall, "Give torch its own kernels back");
  m.def("installed", [] { return sparse_library != nullptr; });
  m.def("counts", [] {
    py::dict d;
    d["native"] = counts.native.load();
    d["routed"] = counts.routed.load();
    d["torch"] = counts.torch_kernel.load();
    return d;
  });
  m.def("reset_counts", [] {
    counts.native.store(0);
    counts.routed.store(0);
    counts.torch_kernel.store(0);
  });
  m.attr("MERGE_MIN_PART") = kMergeMinPart;
  m.attr("SCATTER_MIN_PART") = kScatterMinPart;
  m.attr("FILL_MIN_PART") = kFillMinPart;
  m.attr("FILL_PIECE") = kFillPiece;
}
