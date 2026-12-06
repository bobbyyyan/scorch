// kernel_timing_api.h: the timing state of scorch_ops (kernel_timing.h, kernel_profiling.h)
// for Scorch's other extension modules.
//
// Each extension module is a shared library of its own, loaded without exporting its symbols
// to the others, so every module that includes kernel_timing.h has its own copy of
// `open_contexts`, of each thread's records and of `profiler_running`, and a scope in another
// module would read state that scorch.timing() never opens. scorch_ops therefore gives the
// other modules a C API to its own state, as CPython's documentation describes for extension
// modules ("Providing a C API for an Extension Module"): a capsule, scorch_ops.timing_api,
// holding a pointer to a TimingApi that lives as long as the process. A module receives the
// capsule (scorch_torch_sparse: in its install function), checks it with `timing_api_matches`,
// and puts a `SharedKernelScope` around each kernel it runs (a `SharedScope` around a call it
// hands to PyTorch's own kernel, which gives no Scorch event).
//
// A SharedKernelScope behaves as a KernelScope in scorch_ops: with no timing context open in
// the process and no profiler running, it loads the two flags and does nothing else; the
// records go to the calling thread's buffer in scorch_ops, so a context sees them, nests with
// the scopes of scorch_ops (only the outermost scope on a thread records), and a kernel that
// throws records nothing.
#pragma once

#include <atomic>
#include <cstdint>
#include <new>

#include "kernel_profiling.h"
#include "kernel_timing.h"

namespace scorch_timing {

// Raised when a field below changes meaning, is removed or is reordered.
constexpr uint32_t kTimingApiVersion = 1;

// The capsule's name, which PyCapsule_GetPointer checks.
constexpr const char* kTimingApiCapsule = "scorch_ops.timing_api";

struct TimingApi {
  uint32_t version;      // kTimingApiVersion where scorch_ops was compiled
  uint32_t scope_size;   // sizeof(Scope) there: a caller provides the storage of each Scope
  uint32_t scope_align;  // alignof(Scope) there
  const std::atomic<int>* open_contexts;
  const std::atomic<bool>* profiler_running;
  // Constructs a Scope(kind, name, path) in `storage`, over scorch_ops's thread state.
  void (*scope_open)(void* storage, int kind, const char* name, const char* path) noexcept;
  // Destroys the Scope scope_open constructed in `storage`, appending its record.
  void (*scope_close)(void* storage) noexcept;
};

// Whether `api` was made by a scorch_ops compiled from this file's version and from the same
// Scope, so that the storage a SharedKernelScope reserves holds the Scope scorch_ops makes.
inline bool timing_api_matches(const TimingApi* api) noexcept {
  return api != nullptr && api->version == kTimingApiVersion &&
         api->scope_size == sizeof(Scope) && api->scope_align == alignof(Scope) &&
         api->open_contexts != nullptr && api->profiler_running != nullptr &&
         api->scope_open != nullptr && api->scope_close != nullptr;
}

// The timing scope of scorch_ops, held in the caller's storage.
class SharedScope {
 public:
  // `name` and `path` must outlive the scope, as for Scope.
  SharedScope(const TimingApi& api, Kind kind, const char* name,
              const char* path = nullptr) noexcept {
    if (api.open_contexts->load(std::memory_order_relaxed) != 0) {
      api.scope_open(storage_, static_cast<int>(kind), name, path);
      close_ = api.scope_close;
    }
  }
  ~SharedScope() {
    if (close_ != nullptr) close_(storage_);
  }
  SharedScope(const SharedScope&) = delete;
  SharedScope& operator=(const SharedScope&) = delete;

 private:
  void (*close_)(void*) noexcept = nullptr;  // set while a Scope lives in storage_
  alignas(Scope) unsigned char storage_[sizeof(Scope)];
};

// KernelScope (kernel_profiling.h) over the state of scorch_ops.
class SharedKernelScope {
 public:
  SharedKernelScope(const TimingApi& api, Kind kind, const char* name,
                    const char* path = nullptr)
      : event_(*api.profiler_running, name, path), timing_(api, kind, name, path) {}
  SharedKernelScope(const SharedKernelScope&) = delete;
  SharedKernelScope& operator=(const SharedKernelScope&) = delete;

 private:
  ProfilerEvent event_;  // constructed first and destroyed last: it encloses the timed interval
  SharedScope timing_;
};

}  // namespace scorch_timing
