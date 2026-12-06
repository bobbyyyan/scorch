// kernel_timing.h: the kernel times scorch.timing() records (src/scorch/_core/kernel_timing.py).
//
// A Scorch call that runs a kernel reaches it through a native entry: a prebuilt kernel's
// binding (ops.cpp), a plan (plan.h, from the C entry point or from Python), or a generated
// kernel's loader (generated_kernel.cpp). Each entry puts a `Scope` around the kernel function
// it calls, after its arguments are converted and validated; there it is held by a
// `KernelScope` (kernel_profiling.h), which also gives PyTorch's profiler an event. While a
// timing context is open on the calling thread, the scope reads std::chrono::steady_clock
// before and after the kernel and appends a record to that thread's buffer; the context takes
// its records when it closes.
//
// Timing is an observer, not a route: a timed call takes the same path, runs the same kernel
// and returns the same result as the call without a context, because nothing on the path reads
// the context but these scopes.
//
// With no context open anywhere in the process, a scope loads one integer (open_contexts) and
// does nothing else: it never touches thread-local storage or the clock.
//
// Only the outermost scope on a thread records, so an entry that reaches another instrumented
// entry (a binding that runs a plan's kernel) is one record under the outer name. A kernel that
// throws records nothing. No PyTorch header is included: the scopes can sit in code that is
// compiled without PyTorch.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace scorch_timing {

// What ran. The values are the indices of scorch.timing's KIND_NAMES.
enum class Kind : int8_t {
  Prebuilt = 0,   // a kernel compiled into scorch_ops, through its binding or a plan
  Generated = 1,  // a kernel the compiler generated, through generated_kernel.cpp
  Torch = 2,      // a product Scorch hands to PyTorch, timed in Python (scorch.timing)
};

struct Record {
  Kind kind;
  // Run by the tiling selector while it compares candidate kernels, not for the call's result.
  bool candidate;
  std::string name;  // the kernel's symbol, or the generated function's name
  std::string path;  // the generated kernel's library; empty for every other kind
  int64_t nanoseconds;
};

struct ThreadState {
  int open = 0;            // timing contexts open on this thread
  int scopes = 0;          // scopes alive on this thread while timing: only the outermost records
  bool candidate = false;  // set by the tiling selector around its candidate runs
  std::vector<Record> records;
};

// Timing contexts open in the process, on any thread. Every scope reads it first.
inline std::atomic<int> open_contexts{0};

inline ThreadState& thread_state() {
  thread_local ThreadState state;
  return state;
}

inline void append(ThreadState& state, Kind kind, std::string name, std::string path,
                   int64_t nanoseconds) {
  state.records.push_back(
      Record{kind, state.candidate, std::move(name), std::move(path), nanoseconds});
}

class Scope {
 public:
  // `name` and `path` must outlive the scope; they are copied into the record when it closes.
  Scope(Kind kind, const char* name, const char* path = nullptr) noexcept {
    if (open_contexts.load(std::memory_order_relaxed) != 0) begin(kind, name, path);
  }
  ~Scope() {
    if (state_ != nullptr) end();
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

  // For a kernel that reports failure by its return value rather than by throwing: the scope
  // closes without a record, as it does when the kernel throws.
  void discard() noexcept { outermost_ = false; }

 private:
  __attribute__((noinline)) void begin(Kind kind, const char* name, const char* path) noexcept {
    ThreadState& state = thread_state();
    if (state.open == 0) return;  // a context is open on another thread, not on this one
    state_ = &state;
    if (state.scopes++ > 0) return;  // nested: the outer scope records
    outermost_ = true;
    kind_ = kind;
    name_ = name;
    path_ = path;
    exceptions_ = std::uncaught_exceptions();
    start_ = std::chrono::steady_clock::now();
  }

  __attribute__((noinline)) void end() noexcept {
    const auto stop = std::chrono::steady_clock::now();
    --state_->scopes;
    if (!outermost_ || std::uncaught_exceptions() > exceptions_) return;
    try {
      append(*state_, kind_, name_ != nullptr ? name_ : "", path_ != nullptr ? path_ : "",
             std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start_).count());
    } catch (...) {
      // Out of memory for the record: the kernel's result stands, its time is not recorded.
    }
  }

  ThreadState* state_ = nullptr;
  bool outermost_ = false;
  Kind kind_ = Kind::Prebuilt;
  const char* name_ = nullptr;
  const char* path_ = nullptr;
  int exceptions_ = 0;
  std::chrono::steady_clock::time_point start_{};
};

}  // namespace scorch_timing
