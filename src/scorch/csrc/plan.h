#pragma once

// ---------------------------------------------------------------------------
// SpmmCsrPlan — one CSR x dense product, already resolved, validated and
// unpacked, so that repeating it costs a single Python->C++ hop.
//
// The ordinary dispatch re-derives the same facts on every call: which kernel
// symbol serves this format/dtype pair, whether the tiling selector wants a
// tiled kernel and with which panel widths, that the index arrays are
// structurally sound, and the nested `vector<vector<Tensor>>` the legacy kernel
// ABI expects. For an operand reused across calls -- a graph adjacency in a
// training loop, the archetypal case -- every one of those is a constant, and
// re-deriving them was the whole per-call cost once the redundant Python work
// was removed: a 64x64 SpMM whose kernel runs in 2.4 us was spending ~9.6 us
// getting there.
//
// A plan holds those constants. For versioned indices, `run` does O(1) checks
// and calls the kernel core directly. Inference tensors have no version counter,
// so their indices are compared against the checked arrays before reuse.
//
// Two properties matter for correctness:
//
//   * `run` never raises a user-facing error. When anything about the call is
//     outside what this plan was built for -- a different free dimension, a
//     non-contiguous operand, a dtype change, an index array that has been
//     written since -- it returns nullopt and the caller takes the ordinary
//     path, which produces the canonical result or the canonical error message.
//     A plan is an optimization that can always decline, never a second
//     implementation of the contract.
//   * The structure is pinned by the same evidence the ABI memo uses: the
//     source index arrays' data pointers and version counters, and their
//     storages' write-witness epochs (native_abi.h), recorded at construction
//     and rechecked per call. A plan is therefore no weaker than the memoized
//     validation it replaces, and carries the same documented trade: a write
//     straight through a raw buffer that a tensor aliases does not bump torch's
//     version counter.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <limits>
#include <map>
#include <string>

#include "kernel_profiling.h"
#include "sparse_grad_ops.h"
#include <utility>
#include <vector>

#include <torch/extension.h>

#include "header.h"
#include "kernels_ops.h"
#include "native_abi.h"
#include "spmm_ops.h"

namespace scorch_native {

// The write-witness watch on the storage of one array a plan reads, and the epoch the plan was
// built at (native_abi.h, Write witnesses). A write through a torch sparse tensor's index accessor
// moves no counter the array shares; it moves the epoch, once some call observes it.
//
// `copy` lets current() answer from atomic loads while the witness list stands still, and take
// the lock only when it changed or a witness moved. It is written from current(), which every
// caller reaches holding the GIL (plan runs never release it; see `served`), so no two threads
// write it at once.
struct PlanSourceWatch {
  std::shared_ptr<AbiStorageWatch> watch;
  mutable AbiWatchCopy copy;
  uint64_t epoch;

  explicit PlanSourceWatch(const torch::Tensor& t)
      : watch(abi_watch_of(t)), epoch(abi_watch_refresh(*watch, copy)) {}

  bool current() const {
    if (abi_watch_unchanged(*watch, copy)) return copy.epoch == epoch;
    return abi_watch_refresh(*watch, copy) == epoch;
  }
};

// What recognises an index array that a plan borrows rather than holds (a torch sparse CSR
// operand's, whose plans live as long as the arrays and no longer: torch_structures.h).
//
// The storage, by address and by a weak reference: the weak reference keeps the StorageImpl's
// memory, and so its address, from being reused while this lives, so an array in the recorded
// storage IS in the storage that was recorded. Then the buffer, length and dtype within it. And
// the array's own version counter, by a copy that keeps the counter (a few bytes), not the array,
// alive: `is` requires the presented array to share it and it to be unmoved. Without the copy,
// only the version NUMBER could be compared, and an array presented through a second tensor over
// the same storage with a counter of its own (set_ makes one) would pass with a stale number while
// the first one's writes went unseen. Holding the source, as an STensor's plan does, rules that
// out the same way, by comparing the held tensor's counter.
struct BorrowedArray {
  const void* storage = nullptr;
  c10::weak_intrusive_ptr<c10::StorageImpl> alive{c10::intrusive_ptr<c10::StorageImpl>()};
  const void* data = nullptr;
  int64_t numel = 0;
  at::ScalarType dtype = at::kInt;
  c10::optional<c10::VariableVersion> counter;  // none for an inference tensor
  uint32_t version = 0;

  BorrowedArray() = default;
  explicit BorrowedArray(const torch::Tensor& t)
      : storage(t.storage().unsafeGetStorageImpl()),
        alive(c10::intrusive_ptr<c10::StorageImpl>::reclaim_copy(
            t.storage().unsafeGetStorageImpl())),
        data(t.data_ptr()),
        numel(t.numel()),
        dtype(t.scalar_type()) {
    const c10::VariableVersion& v = t.unsafeGetTensorImpl()->version_counter();
    if (v.enabled()) {
      counter = v;
      version = v.current_version();
    }
  }

  // Whether `t` is the recorded array, unwritten through its counter since. Only the counter: a
  // write through a sparse tensor's accessor moves none the array shares, which the plan's
  // PlanSourceWatch covers.
  bool is(const torch::Tensor& t) const {
    if (!t.defined() || !t.has_storage() || t.storage().unsafeGetStorageImpl() != storage ||
        t.data_ptr() != data || t.numel() != numel || t.scalar_type() != dtype) {
      return false;
    }
    const c10::VariableVersion& v = t.unsafeGetTensorImpl()->version_counter();
    if (!counter.has_value()) return !v.enabled();
    return v.enabled() && abi_counter_id(v) == abi_counter_id(*counter) &&
           counter->current_version() == version;
  }
};

// Registered alongside the typed prebuilt bindings. The resolver selects the
// symbol once. Its descriptor fixes the input contract and the function that
// consumes checked CSR arrays. Rank is significant even when the width is one.
struct CsrDenseKernel {
  using Run = torch::Tensor (*)(int, int, const int*, const int*, const torch::Tensor&,
                               const torch::Tensor&, int);
  std::string symbol;
  torch::ScalarType dtype;
  int rank;
  Run run;
};

// Only module initialization inserts entries. Plans keep their stable addresses.
inline std::map<std::string, CsrDenseKernel>& csr_dense_kernels() {
  static std::map<std::string, CsrDenseKernel> kernels;
  return kernels;
}

template <typename T, int Rank>
inline void register_csr_dense_kernel(const std::string& symbol) {
  static_assert(Rank == 1 || Rank == 2);
  auto run = [](int rows, int width, const int* pos, const int* crd,
                const torch::Tensor& values, const torch::Tensor& rhs, int tile) {
    const T* a = values.data_ptr<T>();
    const T* b = rhs.data_ptr<T>();
    if constexpr (Rank == 1)
      return spmv_csr_values(rows, pos, crd, a, b);
    else
      return spmm_csr_typed_core(rows, width, rows, pos, crd, a, width, b, tile);
  };
  csr_dense_kernels().emplace(symbol, CsrDenseKernel{symbol, scorch_torch_dtype<T>(), Rank, run});
}

// The first three mirror the tiling selector. Typed products use the binding's
// descriptor directly, including the name recorded by kernel timing.
enum class SpmmPlanKind : int {
  V2 = 0,         // spmm_csr_float_v2, the drop-in kernel at float32
  TileJ = 1,      // spmm_csr_float_tilej, column panels
  TileIJK = 2,    // spmm_csr_float_tileijk, free-dim strips + B relayout
  Reference = 3,  // spmm_csr_typed<double>, the kernel float64 used to resolve
  V2Double = 4,   // spmm_csr_double_v2, the drop-in kernel at float64
  Typed
};

inline bool spmm_plan_kind_from_name(const std::string& name,
                                     SpmmPlanKind& out) {
  if (name == "v2") { out = SpmmPlanKind::V2; return true; }
  if (name == "tilej") { out = SpmmPlanKind::TileJ; return true; }
  if (name == "tileijk") { out = SpmmPlanKind::TileIJK; return true; }
  if (name == "reference") { out = SpmmPlanKind::Reference; return true; }
  if (name == "v2_double") { out = SpmmPlanKind::V2Double; return true; }
  return false;
}

// True when `value` is representable in the legacy int32 kernel ABI. A plan is
// refused rather than truncated when it is not, so the ordinary path raises the
// canonical "cannot be represented" error.
inline bool spmm_plan_fits_int32(int64_t value) {
  return value >= 0 && value <= std::numeric_limits<int>::max();
}

class SpmmCsrPlan {
 public:
  SpmmCsrPlan(SpmmPlanKind kind, torch::ScalarType dtype, int64_t rows,
              int64_t cols, int64_t nnz, int64_t free_dim,
              torch::Tensor source_positions, torch::Tensor source_coordinates,
              torch::Tensor positions, torch::Tensor coordinates,
              int64_t tile_size, int64_t panel_free, int64_t panel_contraction,
              bool borrow, torch::Tensor pinned_values, const CsrDenseKernel* kernel)
      : kind_(kind),
        kernel_(kernel),
        dtype_(dtype),
        rows_(rows),
        cols_(cols),
        nnz_(nnz),
        free_dim_(free_dim),
        source_positions_(std::move(source_positions)),
        source_coordinates_(std::move(source_coordinates)),
        positions_(checked_copy(source_positions_, std::move(positions))),
        coordinates_(checked_copy(source_coordinates_, std::move(coordinates))),
        tile_size_(tile_size),
        panel_free_(panel_free),
        panel_contraction_(panel_contraction),
        pos_(positions_.data_ptr<int32_t>()),
        crd_(nnz_ > 0 ? coordinates_.data_ptr<int32_t>() : nullptr),
        source_positions_data_(source_positions_.data_ptr()),
        source_coordinates_data_(source_coordinates_.data_ptr()),
        source_positions_version_(abi_version_of(source_positions_)),
        source_coordinates_version_(abi_version_of(source_coordinates_)),
        source_positions_watch_(source_positions_),
        source_coordinates_watch_(source_coordinates_),
        served_(0),
        team_fills_(0),
        empty_rows_(0) {
    // A's wide rows and their segments, built once here rather than on every call: the search is
    // a few dozen binary searches over the row bounds, which measured as the whole per-call cost
    // of an earlier split on the matrices it declined, and building the segments per call was the
    // cost of this one's first version on small matrices. Only the v2 kernels segment them.
    if (kind_ == SpmmPlanKind::V2 || kind_ == SpmmPlanKind::V2Double) {
      wide_.build(pos_, (long)rows_, (long)free_dim_, kind_ == SpmmPlanKind::V2 ? 4L : 8L);
      for (int64_t i = 0; i < rows_; ++i) empty_rows_ += pos_[i] == pos_[i + 1] ? 1 : 0;
    }
    if (borrow) release_sources();
    if (pinned_values.defined() && nnz_ > 0) {
      pinned_values_ = std::move(pinned_values);
      pinned_values_data_ = pinned_values_.data_ptr();
    }
  }

  int64_t rows() const { return rows_; }
  int64_t cols() const { return cols_; }
  int64_t nnz() const { return nnz_; }
  int64_t free_dim() const { return free_dim_; }
  int64_t empty_rows() const { return empty_rows_; }
  // Whether this plan borrows its index arrays (see release_sources): it is then served only
  // through run_csr, given the arrays.
  bool borrows() const { return borrow_; }
  // How many run_gathered calls the product's team filled the values of. Diagnostic, like
  // `served`: the two fills compute the same bits, so this is what shows which one ran.
  int64_t team_fills() const { return team_fills_; }
  // How many calls this plan has served. Diagnostic, and what the tests assert on
  // to prove the fast path actually fired. A plain counter rather than an atomic
  // because `run` is invoked from Python holding the GIL and does not release it --
  // exactly as the legacy kernel entries do not -- so two threads cannot be inside
  // it at once.
  int64_t served() const { return served_; }
  // The rows the v2 kernels compute in segments, ascending (see ScorchWideRows). What a test
  // asserts on to show the segmented path is the one that ran.
  std::vector<int> wide_rows() const { return wide_.rows; }
  int64_t wide_segments() const { return (int64_t)wide_.seg_row.size(); }
  // The prebuilt kernel this plan's kind runs, by the name it is bound under in scorch_ops:
  // what a timing record (kernel_timing.h) names a planned call's kernel.
  const char* kernel_symbol() const {
    switch (kind_) {
      case SpmmPlanKind::V2: return "spmm_csr_float_v2";
      case SpmmPlanKind::TileJ: return "spmm_csr_float_tilej";
      case SpmmPlanKind::TileIJK: return "spmm_csr_float_tileijk";
      case SpmmPlanKind::Reference: return "spmm_csr_double";
      case SpmmPlanKind::V2Double: return "spmm_csr_double_v2";
      case SpmmPlanKind::Typed: return kernel_->symbol.c_str();
    }
    return "unknown";
  }
  std::string kind() const {
    switch (kind_) {
      case SpmmPlanKind::V2: return "v2";
      case SpmmPlanKind::TileJ: return "tilej";
      case SpmmPlanKind::TileIJK: return "tileijk";
      case SpmmPlanKind::Reference: return "reference";
      case SpmmPlanKind::V2Double: return "v2_double";
      case SpmmPlanKind::Typed: return kernel_->symbol;
    }
    return "unknown";
  }

  // Serves the product, or declines with nullopt. See the header comment: a
  // decline is never an error, it is a handoff to the ordinary path.
  c10::optional<torch::Tensor> run(const torch::Tensor& a_values,
                                   const torch::Tensor& b, int64_t nthreads,
                                   bool atparallel) {
    if (borrow_) return c10::nullopt;  // it holds no arrays to recheck: run_csr serves it
    // -- the operands must be exactly the shape of call this plan was built for
    if (!a_values.defined() || !b.defined()) return c10::nullopt;
    if (a_values.scalar_type() != dtype_ || b.scalar_type() != dtype_) {
      return c10::nullopt;
    }
    if (!a_values.device().is_cpu() || !b.device().is_cpu()) return c10::nullopt;
    if (a_values.layout() != torch::kStrided || b.layout() != torch::kStrided) {
      return c10::nullopt;
    }
    if (a_values.dim() != 1 || a_values.numel() != nnz_) return c10::nullopt;
    if (pinned_values_data_ != nullptr && a_values.data_ptr() != pinned_values_data_) {
      return c10::nullopt;
    }
    if (!matches_rhs(b)) return c10::nullopt;
    if (!a_values.is_contiguous() || !b.is_contiguous()) return c10::nullopt;
    // Lazy views the legacy boundary materializes before reading raw memory.
    if (a_values.is_conj() || a_values.is_neg() || b.is_conj() || b.is_neg()) {
      return c10::nullopt;
    }
    if (nthreads < -1 || nthreads > std::numeric_limits<int>::max()) {
      return c10::nullopt;
    }

    // -- the structure must still be the structure that was validated
    if (source_positions_.data_ptr() != source_positions_data_ ||
        source_coordinates_.data_ptr() != source_coordinates_data_) {
      return c10::nullopt;
    }
    if (abi_version_of(source_positions_) != source_positions_version_ ||
        abi_version_of(source_coordinates_) != source_coordinates_version_) {
      return c10::nullopt;
    }
    if (!indices_current(source_positions_, source_coordinates_)) return c10::nullopt;

    return compute(pos_, crd_, a_values, b, nthreads, atparallel);
  }

  // `run` for an operand that is a torch sparse CSR tensor rather than an STensor, given
  // the operand's index arrays as they are NOW. An STensor's index arrays never change
  // under its plans -- a structural change goes through _set_state, which drops them -- so
  // `run` rechecks only the arrays the plan holds. A torch CSR tensor can have its member
  // arrays replaced in place (copy_ from a matrix with a different number of nonzeros
  // swaps them), and then the held arrays are untouched while describing a structure the
  // operand no longer has. So the current arrays must be the held ones: the same buffer
  // and the same length. The plan's strong reference to its sources keeps their storage
  // alive, so no other buffer can occupy the recorded address (a borrowing plan's weak
  // references keep the address from being reused, and it rechecks the storages, in
  // borrowed_structure_current). The sources are the
  // operand's members (plan.py builds from torch_sparse_index_members), which are the
  // caller's own arrays: `run` rechecks their counters, which writes through the caller's
  // arrays and their views move, and their storages' epochs, which writes through the
  // operand's accessors move (they share only the operand's counter, a witness there).
  bool built_from(const torch::Tensor& positions, const torch::Tensor& coordinates) const {
    return positions.defined() && coordinates.defined() &&
           positions.data_ptr() == source_positions_data_ &&
           coordinates.data_ptr() == source_coordinates_data_ &&
           positions.numel() == rows_ + 1 && coordinates.numel() == nnz_;
  }

  c10::optional<torch::Tensor> run_csr(const torch::Tensor& positions,
                                       const torch::Tensor& coordinates,
                                       const torch::Tensor& a_values,
                                       const torch::Tensor& b, int64_t nthreads,
                                       bool atparallel) {
    if (!built_from(positions, coordinates)) return c10::nullopt;
    if (!borrow_) return run(a_values, b, nthreads, atparallel);
    if (!call_accepted(a_values, b, nthreads)) return c10::nullopt;
    if (!borrowed_structure_current(positions, coordinates)) return c10::nullopt;
    return compute(presented_positions_ ? positions.data_ptr<int32_t>() : pos_,
                   presented_coordinates_ && nnz_ > 0 ? coordinates.data_ptr<int32_t>() : crd_,
                   a_values, b, nthreads, atparallel);
  }

  // `run` for values that are another array's, permuted: the product with A's values set to
  // src[perm[q]] for every nonzero q, which `values`, the caller's buffer, is left holding. That is
  // a CSR transpose's values (perm from csr_transpose), which autograd.py reads afresh on every
  // call, since a write through .data or a numpy view moves no version counter. nullopt for a call
  // `run` would decline.
  //
  // Where a v2 product runs on a team, the workers fill the buffer, each with the values of the
  // nonzeros it is about to compute, inside the product's own region (ScorchGatherCall): the fill
  // is shared, and each value is written on the core that reads it. Filled beforehand, the buffer
  // is written on the caller's thread alone and then read on the team's cores; in a training step
  // that cost 11 us at 10k nonzeros and 40 us at 30k on an AMD EPYC 9334, 1 and 6-7 us on the M5.
  //
  // Where it runs on one worker, that worker is the caller's thread, and filling first is the same
  // work, so the buffer is filled first and `run` computes the product on the kernel instance the
  // operand's other products run. In a training step the gathered instance cost 0.5-1.3 us more
  // there on the EPYC 9334, at 30 to 3000 nonzeros, and 0.4-0.7 us at 3000 on the M5. On the EPYC
  // that cost is the step's: in a loop of the products alone the gathered instance was 0.1 us
  // cheaper. Whether the product has a team is the core's own decision, asked before the call
  // (scorch_spmm_v2_workers). The tiled and reference kinds always fill first.
  c10::optional<torch::Tensor> run_gathered(const torch::Tensor& values, const torch::Tensor& src,
                                            const torch::Tensor& perm, const torch::Tensor& b,
                                            int64_t nthreads, bool atparallel) {
    // The transpose carrier gathers floating-point values for a matrix product.
    if (kind_ == SpmmPlanKind::Typed) return c10::nullopt;
    if (!accepts(values, b, nthreads)) return c10::nullopt;
    if (!src.defined() || !perm.defined()) return c10::nullopt;
    if (src.scalar_type() != dtype_ || perm.scalar_type() != torch::kInt64) return c10::nullopt;
    if (!src.device().is_cpu() || !perm.device().is_cpu()) return c10::nullopt;
    if (src.layout() != torch::kStrided || perm.layout() != torch::kStrided) {
      return c10::nullopt;
    }
    if (src.dim() != 1 || src.numel() != nnz_ || perm.dim() != 1 || perm.numel() != nnz_) {
      return c10::nullopt;
    }
    if (!src.is_contiguous() || !perm.is_contiguous()) return c10::nullopt;
    if (src.is_conj() || src.is_neg()) return c10::nullopt;
    // The buffer is written while src is read.
    if (at::get_overlap_status(values, src) != at::MemOverlapStatus::No) return c10::nullopt;

    const int rows = static_cast<int>(rows_);
    const int free_dim = static_cast<int>(free_dim_);
    const int nt = static_cast<int>(nthreads);
    // The tiled kernels re-read A once per panel, and the reference kernel has no workers of its
    // own; a v2 product on one worker runs on the caller's thread.
    const bool v2 = kind_ == SpmmPlanKind::V2 || kind_ == SpmmPlanKind::V2Double;
    // The values' fill and the product are one record, under the product's kernel.
    scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, kernel_symbol());
    if (!v2 || scorch_spmm_v2_workers(nnz_, empty_rows_, free_dim_, free_dim_, rows_, nt,
                                      scorch_spmm_full_team(atparallel)) <= 1) {
      torch::Tensor filled = values;
      gather_values(src, perm, filled, nthreads);
      c10::optional<torch::Tensor> served = run(values, b, nthreads, atparallel);
      if (!served) timed.discard();
      return served;
    }
    torch::Tensor out;
    if (kind_ == SpmmPlanKind::V2) {
      ScorchGatherCall<float> g;
      wide_.view(&g);
      g.src = src.data_ptr<float>();
      g.perm = perm.data_ptr<int64_t>();
      out = spmm_csr_float_v2_gathered_core(rows, free_dim, rows, pos_, crd_,
                                            values.data_ptr<float>(), free_dim,
                                            b.data_ptr<float>(), static_cast<int>(tile_size_), nt,
                                            atparallel, &g);
    } else {
      ScorchGatherCall<double> g;
      wide_.view(&g);
      g.src = src.data_ptr<double>();
      g.perm = perm.data_ptr<int64_t>();
      out = spmm_csr_double_v2_gathered_core(rows, free_dim, rows, pos_, crd_,
                                             values.data_ptr<double>(), free_dim,
                                             b.data_ptr<double>(), static_cast<int>(tile_size_),
                                             nt, atparallel, &g);
    }
    ++served_;
    ++team_fills_;
    return out;
  }

 private:
  // An int64 source already has a private int32 copy. Only an unversioned
  // int32 source needs a separate snapshot to detect writes through aliases.
  static torch::Tensor checked_copy(const torch::Tensor& source, torch::Tensor checked) {
    if (source.is_inference() && source.scalar_type() == torch::kInt32)
      return checked.clone();
    return checked;
  }

  static bool matches_indices(const torch::Tensor& source, const int32_t* checked,
                              int64_t size) {
    if (!source.is_inference()) return true;
    if (source.numel() != size || !source.is_contiguous()) return false;
    if (size == 0) return true;
    if (source.scalar_type() == torch::kInt64)
      return std::equal(checked, checked + size, source.data_ptr<int64_t>());
    return std::equal(checked, checked + size, source.data_ptr<int32_t>());
  }

  bool indices_current(const torch::Tensor& positions, const torch::Tensor& coordinates) const {
    return source_positions_watch_.current() && source_coordinates_watch_.current() &&
           matches_indices(positions, pos_, rows_ + 1) &&
           matches_indices(coordinates, crd_, nnz_);
  }

  bool matches_rhs(const torch::Tensor& b) const {
    if (kernel_ && kernel_->rank == 1) return b.dim() == 1 && b.size(0) == cols_;
    return b.dim() == 2 && b.size(0) == cols_ && b.size(1) == free_dim_;
  }

  // The kernel call `run` and run_csr make once every check has passed, over index arrays `pos`
  // and `crd`: the plan's own, or a borrowing plan's presented ones.
  //
  // Forced inline: it is the body `run` had before run_csr shared it, and as a call of its own it
  // cost every served call 36 more instructions than that body did (gdb, one served call, on an AMD
  // EPYC 9334: run 279 before; run 199 plus this 116 after), on the STensor path too, which shares
  // nothing else with run_csr. Two callers, so the switch is emitted twice.
  __attribute__((always_inline)) c10::optional<torch::Tensor> compute(
      const int32_t* pos, const int32_t* crd, const torch::Tensor& a_values,
      const torch::Tensor& b, int64_t nthreads, bool atparallel) {
    const int rows = static_cast<int>(rows_);
    const int free_dim = static_cast<int>(free_dim_);
    const int contraction = static_cast<int>(cols_);
    const int nt = static_cast<int>(nthreads);
    // Taken afresh on every call from the layout this plan owns, so it never outlives it.
    ScorchWideRows wide;
    const ScorchWideRows* wide_arg = wide_.view(&wide) ? &wide : nullptr;
    scorch_timing::KernelScope timed(scorch_timing::Kind::Prebuilt, kernel_symbol());
    torch::Tensor values;
    switch (kind_) {
      case SpmmPlanKind::Typed:
        values = kernel_->run(rows, free_dim, pos, crd, a_values, b, static_cast<int>(tile_size_));
        break;
      case SpmmPlanKind::V2:
        values = spmm_csr_float_v2_core(
            rows, free_dim, rows, pos, crd, a_values.data_ptr<float>(),
            free_dim, b.data_ptr<float>(), static_cast<int>(tile_size_), nt,
            atparallel, wide_arg);
        break;
      case SpmmPlanKind::TileJ:
        values = spmm_csr_float_tilej_core(
            rows, free_dim, rows, pos, crd, a_values.data_ptr<float>(),
            contraction, free_dim, b.data_ptr<float>(),
            static_cast<int>(panel_contraction_), nt);
        break;
      case SpmmPlanKind::TileIJK:
        values = spmm_csr_float_tileijk_core(
            rows, free_dim, rows, pos, crd, a_values.data_ptr<float>(),
            contraction, b.data_ptr<float>(), static_cast<int>(panel_free_),
            static_cast<int>(panel_contraction_), nt);
        break;
      case SpmmPlanKind::Reference:
        values = spmm_csr_typed_core<double>(
            rows, free_dim, rows, pos, crd, a_values.data_ptr<double>(),
            free_dim, b.data_ptr<double>(), static_cast<int>(tile_size_));
        break;
      case SpmmPlanKind::V2Double:
        // Not spmm_csr_v2_core<double> directly: the forwarder owns the choice of
        // which row kernel a host gets -- AVX2's regblock/regtile, NEON's strip
        // kernel, or the reference loop where there is no SIMD arm at all -- and
        // calling past it would hard-code one of the three here.
        values = spmm_csr_double_v2_core(
            rows, free_dim, rows, pos, crd, a_values.data_ptr<double>(),
            free_dim, b.data_ptr<double>(), static_cast<int>(tile_size_), nt,
            atparallel, wide_arg);
        break;
      default:
        timed.discard();
        return c10::nullopt;
    }
    ++served_;
    // Each kernel allocates the result in its final shape, including a rank-one vector.
    return values;
  }

  // Whether `run` would serve this call: `run`'s own checks, for run_gathered. `run` keeps them
  // written out in its body, which is the code it was compiled to before run_gathered existed;
  // test_gathered_run_declines_what_run_declines holds the two to the same calls.
  bool accepts(const torch::Tensor& a_values, const torch::Tensor& b, int64_t nthreads) const {
    if (borrow_) return false;  // run_gathered serves an STensor's plans, which own their arrays
    if (!call_accepted(a_values, b, nthreads)) return false;

    // -- the structure must still be the structure that was validated
    if (source_positions_.data_ptr() != source_positions_data_ ||
        source_coordinates_.data_ptr() != source_coordinates_data_) {
      return false;
    }
    if (abi_version_of(source_positions_) != source_positions_version_ ||
        abi_version_of(source_coordinates_) != source_coordinates_version_) {
      return false;
    }
    return indices_current(source_positions_, source_coordinates_);
  }

  // `run`'s checks on the operands of one call: the values, the dense operand and the thread
  // count must be exactly the shape of call this plan was built for.
  bool call_accepted(const torch::Tensor& a_values, const torch::Tensor& b,
                     int64_t nthreads) const {
    if (!a_values.defined() || !b.defined()) return false;
    if (a_values.scalar_type() != dtype_ || b.scalar_type() != dtype_) {
      return false;
    }
    if (!a_values.device().is_cpu() || !b.device().is_cpu()) return false;
    if (a_values.layout() != torch::kStrided || b.layout() != torch::kStrided) {
      return false;
    }
    if (a_values.dim() != 1 || a_values.numel() != nnz_) return false;
    if (pinned_values_data_ != nullptr && a_values.data_ptr() != pinned_values_data_) {
      return false;
    }
    if (!matches_rhs(b)) return false;
    if (!a_values.is_contiguous() || !b.is_contiguous()) return false;
    // Lazy views the legacy boundary materializes before reading raw memory.
    if (a_values.is_conj() || a_values.is_neg() || b.is_conj() || b.is_neg()) {
      return false;
    }
    if (nthreads < -1 || nthreads > std::numeric_limits<int>::max()) {
      return false;
    }
    return true;
  }

  // A borrowing plan's recheck of the arrays presented to run_csr, which built_from has found at
  // the recorded addresses and lengths: they must be the recorded arrays (BorrowedArray::is),
  // unwritten since through their own counters and, by their storages' write-witness epochs,
  // through any torch sparse tensor's accessors. Where the kernel reads them directly they must
  // also be contiguous, as the recorded ones were.
  bool borrowed_structure_current(const torch::Tensor& positions,
                                  const torch::Tensor& coordinates) const {
    if (!borrowed_positions_.is(positions) || !borrowed_coordinates_.is(coordinates)) {
      return false;
    }
    if ((presented_positions_ && !positions.is_contiguous()) ||
        (presented_coordinates_ && !coordinates.is_contiguous())) {
      return false;
    }
    return indices_current(positions, coordinates);
  }

  // Makes this plan borrow its index arrays instead of holding them: for a torch sparse CSR
  // operand's plan, which lives in its STRUCTURE's entry (torch_structures.h), dropped when the
  // arrays die. A plan holding them would keep them alive, and its entry with them, so every
  // structure ever planned would stay in memory.
  //
  // What it keeps instead is what recognises them (BorrowedArray). The int32 arrays the kernel
  // reads are the plan's own where they were made here (narrowed from int64, or made
  // contiguous); where they were the caller's own int32 arrays, the kernel reads the arrays
  // presented to run_csr, once borrowed_structure_current has found them to be these, and the
  // operand presenting them keeps them alive for the call.
  void release_sources() {
    borrow_ = true;
    borrowed_positions_ = BorrowedArray(source_positions_);
    borrowed_coordinates_ = BorrowedArray(source_coordinates_);
    presented_positions_ = positions_.storage().unsafeGetStorageImpl() ==
                           source_positions_.storage().unsafeGetStorageImpl();
    presented_coordinates_ = coordinates_.storage().unsafeGetStorageImpl() ==
                             source_coordinates_.storage().unsafeGetStorageImpl();
    if (presented_positions_) {
      positions_.reset();
      pos_ = nullptr;
    }
    if (presented_coordinates_) {
      coordinates_.reset();
      crd_ = nullptr;
    }
    source_positions_.reset();
    source_coordinates_.reset();
  }

  SpmmPlanKind kind_;
  const CsrDenseKernel* kernel_;
  torch::ScalarType dtype_;
  int64_t rows_;
  int64_t cols_;
  int64_t nnz_;
  int64_t free_dim_;
  // The caller's arrays, held so their identity and version can be rechecked.
  // When they were already int32 these are the same tensors as positions_ /
  // coordinates_; when they were int64 they are the originals and the narrowed
  // copies are separate. A borrowing plan releases them (release_sources).
  torch::Tensor source_positions_;
  torch::Tensor source_coordinates_;
  torch::Tensor positions_;
  torch::Tensor coordinates_;
  int64_t tile_size_;
  int64_t panel_free_;
  int64_t panel_contraction_;
  const int32_t* pos_;
  const int32_t* crd_;
  const void* source_positions_data_;
  const void* source_coordinates_data_;
  uint32_t source_positions_version_;
  uint32_t source_coordinates_version_;
  PlanSourceWatch source_positions_watch_;
  PlanSourceWatch source_coordinates_watch_;
  int64_t served_;
  int64_t team_fills_;
  // A's empty rows, for the v2 kinds: the output rows the core's workers zero, which the shipped
  // zeroing (in the row loop) credits to the work its worker count reads (scorch_spmm_v2_workers).
  int64_t empty_rows_;
  // A's wide rows and their segments for this plan's free dimension and dtype, and the scratch the
  // kernel sums them in (see ScorchWideLayout). Empty when A has no row the v2 kernels split.
  ScorchWideLayout wide_;
  // A borrowing plan's record of its index arrays (release_sources). The source tensors above
  // are then released, and so are positions_/coordinates_ where the kernel reads the presented
  // arrays (presented_positions_/presented_coordinates_).
  bool borrow_ = false;
  bool presented_positions_ = false;
  bool presented_coordinates_ = false;
  BorrowedArray borrowed_positions_;
  BorrowedArray borrowed_coordinates_;
  // The values a plan over an STensor's rows held as the caller gave them was built with
  // (storage.py, SparseStorage._given), which it serves alone. Such a storage gets its rows in
  // canonical form (sorted) the first time a reader needs it, and then hands over the
  // canonical values, ordered as the sorted copy is and not as this plan's arrays are: a call
  // with any other values buffer is declined. Held, so that no other buffer can take the
  // address. Unset (nullptr) for every other plan.
  torch::Tensor pinned_values_;
  const void* pinned_values_data_ = nullptr;
};

// Builds a plan, or returns nullopt when the configuration is outside what a
// plan can serve (unsupported kernel/dtype pair, extents the legacy int32 ABI
// cannot express, a tiled kind whose kernel requires a positive extent). The
// caller keeps using the ordinary path in that case; nothing here decides
// whether a plan is *wanted*, only whether one is *possible*.
//
// Structural validation runs exactly once, here, through the same
// `checked_csr_view` every kernel entry uses -- so a plan cannot be built over
// an index structure that would have been rejected, and the narrowing memo is
// consulted rather than duplicated.
inline c10::optional<SpmmCsrPlan> make_spmm_csr_plan(
    const std::string& kind_name, std::vector<int64_t> a_shape,
    std::vector<std::vector<torch::Tensor>> a_mode_indices,
    const torch::Tensor& a_values, int64_t free_dim, int64_t panel_free,
    int64_t panel_contraction, bool borrow = false, bool pin_values = false) {
  SpmmPlanKind kind;
  if (!a_values.defined()) return c10::nullopt;

  const torch::ScalarType dtype = a_values.scalar_type();
  const CsrDenseKernel* kernel = nullptr;
  if (!spmm_plan_kind_from_name(kind_name, kind)) {
    const auto& kernels = csr_dense_kernels();
    const auto it = kernels.find(kind_name);
    if (it == kernels.end() || it->second.dtype != dtype) return c10::nullopt;
    kernel = &it->second;
    kind = SpmmPlanKind::Typed;
    if (kernel->rank == 1 && free_dim != 1) return c10::nullopt;
  } else if (kind == SpmmPlanKind::Reference || kind == SpmmPlanKind::V2Double) {
    if (dtype != torch::kFloat64) return c10::nullopt;
  } else if (dtype != torch::kFloat32) {
    return c10::nullopt;
  }
  if (a_shape.size() != 2) return c10::nullopt;
  if (!spmm_plan_fits_int32(a_shape[0]) || !spmm_plan_fits_int32(a_shape[1]) ||
      !spmm_plan_fits_int32(free_dim)) {
    return c10::nullopt;
  }
  // The typed bindings require both dense buffers to fit int32 element offsets.
  if (kernel && (!spmm_plan_fits_int32(a_shape[0] * free_dim) ||
                 !spmm_plan_fits_int32(a_shape[1] * free_dim))) return c10::nullopt;
  if (a_mode_indices.size() != 2 || a_mode_indices[1].size() != 2) {
    return c10::nullopt;
  }
  // An operand past the int32 offset bound runs as row panels at the kernel boundary
  // (native_abi.h, abi_csr_row_panels); a plan runs the kernel on the whole operand, so it has
  // none. Declined before validation, which would scan the positions only to refuse them.
  if (abi_csr_needs_row_panels(a_mode_indices)) return c10::nullopt;
  if (panel_free < 0 || panel_contraction < 0) return c10::nullopt;
  if (!spmm_plan_fits_int32(panel_free) ||
      !spmm_plan_fits_int32(panel_contraction)) {
    return c10::nullopt;
  }
  // The tiled kernels reject a zero contraction or free extent at their
  // boundary; a plan for such a shape would have to reproduce that error, so
  // decline instead and let the boundary raise it.
  if (kind == SpmmPlanKind::TileJ && a_shape[1] <= 0) return c10::nullopt;
  if (kind == SpmmPlanKind::TileIJK && (a_shape[1] <= 0 || free_dim <= 0)) {
    return c10::nullopt;
  }

  const torch::Tensor source_positions = a_mode_indices[1][0];
  const torch::Tensor source_coordinates = a_mode_indices[1][1];
  // The v2 and typed kernels take unique entries in any order. The tiled kernels
  // find a panel's part of a row by binary search. The legacy reference kernel
  // follows the strict order its boundary checks.
  const bool any_order = kernel || kind == SpmmPlanKind::V2 || kind == SpmmPlanKind::V2Double;
  const CsrInputView view =
      checked_csr_view(a_shape, a_mode_indices, a_values, dtype, "matmul", "A",
                       any_order ? AbiSpanUnique : AbiSpanStrict);
  if (!spmm_plan_fits_int32(view.nnz)) return c10::nullopt;

  // Tile parameters, clamped exactly as the kernel boundaries clamp them, so a
  // planned call and an ordinary call reach the kernel with identical numbers.
  // Each boundary applies validate_tile_size(default, extent=N), and the defaults
  // differ by symbol: 256 for v2, 32 for the typed reference kernel (which ignores
  // the value, but matching it costs nothing and removes a trap). The tiled kernels
  // clamp their panel widths internally and take them as given here.
  const int64_t tile_default = kernel || kind == SpmmPlanKind::Reference ? 32 : 256;
  const int64_t tile_size =
      std::min<int64_t>(tile_default, std::max<int64_t>(free_dim, 1));
  return SpmmCsrPlan(kind, dtype, a_shape[0], a_shape[1], view.nnz, free_dim,
                     source_positions, source_coordinates, view.positions,
                     view.coordinates, tile_size, panel_free,
                     panel_contraction, borrow,
                     pin_values ? a_values : torch::Tensor(), kernel);
}

}  // namespace scorch_native
