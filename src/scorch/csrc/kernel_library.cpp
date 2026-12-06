// scorch_ops' side of scorch_kernels: loading the library, the services it calls, and turning
// what its entry points return or report back into tensors and exceptions (kernel_library.h).
#include "kernel_library.h"

#include <ATen/Parallel.h>
#include <dlfcn.h>
#include <omp.h>
#include <pybind11/pybind11.h>

#include <array>
#include <atomic>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "scorch_policy.h"

#ifndef SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST
#error "scorch_ops is compiled with SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST (scorch/_core/_native.py)"
#endif

namespace py = pybind11;

namespace scorch_kernel_library {

const ScorchKernelLibrary* attached = nullptr;

// The file `attached` was loaded from.
std::string attached_path;

namespace {

// The library's own table. `attached` points at it, or, in recording mode, at `recording`.
const ScorchKernelLibrary* loaded = nullptr;

// Recording mode, for checking which kernel an operation ran: `recording` is a copy of the
// library's table whose kernel entries count each call and then call the library's. Switching
// it on or off swaps `attached`, so with it off a call costs what it cost without it.
enum KernelIndex : int {
#define SCORCH_KERNEL_INDEX(name) kernel_index_##name,
  SCORCH_KERNEL_LIBRARY_KERNELS(SCORCH_KERNEL_INDEX)
#undef SCORCH_KERNEL_INDEX
      kernel_count
};

const char* const kernel_names[kernel_count] = {
#define SCORCH_KERNEL_NAME(name) #name,
    SCORCH_KERNEL_LIBRARY_KERNELS(SCORCH_KERNEL_NAME)
#undef SCORCH_KERNEL_NAME
};

std::atomic<int64_t> kernel_calls[kernel_count];

ScorchKernelLibrary recording{};

template <typename Field>
struct Recorded;

template <typename R, typename... Args>
struct Recorded<R (*ScorchKernelLibrary::*)(Args...)> {
  template <R (*ScorchKernelLibrary::*field)(Args...), int index>
  static R call(Args... args) {
    kernel_calls[index].fetch_add(1, std::memory_order_relaxed);
    return (loaded->*field)(args...);
  }
};

void make_recording_table() {
  recording = *loaded;
#define SCORCH_KERNEL_RECORD(name)                                                     \
  recording.name = &Recorded<decltype(&ScorchKernelLibrary::name)>::template call<     \
      &ScorchKernelLibrary::name, kernel_index_##name>;
  SCORCH_KERNEL_LIBRARY_KERNELS(SCORCH_KERNEL_RECORD)
#undef SCORCH_KERNEL_RECORD
}

// How the entry point running on this thread failed. Every service but parallel_for's chunk
// body runs on the thread that called the entry point (kernel_library_abi.h), so the report of a
// call and the error of a service it called are both found here when the call returns.
struct FailureState {
  int32_t kind = 0;
  std::string message;
  std::exception_ptr pending;  // what a service caught
};

thread_local FailureState failure_state;

using TensorImplPtr = c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>;

std::optional<torch::ScalarType> scalar_type_of(int32_t dtype) {
  switch (dtype) {
    case SCORCH_KERNEL_LIBRARY_FLOAT32:
      return torch::kFloat32;
    case SCORCH_KERNEL_LIBRARY_FLOAT64:
      return torch::kFloat64;
    case SCORCH_KERNEL_LIBRARY_INT32:
      return torch::kInt32;
    case SCORCH_KERNEL_LIBRARY_INT64:
      return torch::kInt64;
    default:
      return std::nullopt;
  }
}

int32_t allocate(int32_t dtype, int32_t ndim, const int64_t* sizes, int32_t zeroed, void** data,
                 void** owner) noexcept {
  *data = nullptr;
  *owner = nullptr;
  try {
    const std::optional<torch::ScalarType> type = scalar_type_of(dtype);
    if (!type) throw std::logic_error("scorch_kernels asked for an array of an unknown dtype");
    const c10::IntArrayRef shape(sizes, static_cast<size_t>(ndim));
    torch::Tensor made = zeroed ? torch::zeros(shape, *type) : torch::empty(shape, *type);
    *data = made.data_ptr();
    *owner = made.unsafeReleaseTensorImpl();
    return 0;
  } catch (...) {
    failure_state.pending = std::current_exception();
    return -1;
  }
}

void release(void* owner) noexcept {
  TensorImplPtr::reclaim(static_cast<c10::TensorImpl*>(owner));  // dropped here
}

// scorch_tensor_from_vector and scorch_tensor_from_unique_array (header.h), for a buffer the
// library allocated: the TensorMaker owns `context` from the moment it is given it, and frees it
// if make_tensor throws.
int32_t adopt(int32_t dtype, int64_t count, void* data, void* context,
              void (*release_buffer)(void*), void** owner) noexcept {
  *owner = nullptr;
  bool given = false;
  try {
    const std::optional<torch::ScalarType> type = scalar_type_of(dtype);
    if (!type) throw std::logic_error("scorch_kernels adopted an array of an unknown dtype");
    const std::array<int64_t, 1> sizes{{count}};
    auto maker = at::for_blob(data, sizes);
    maker.context(context, release_buffer);
    given = true;
    torch::Tensor made =
        maker.options(torch::TensorOptions().dtype(*type).device(torch::kCPU)).make_tensor();
    *owner = made.unsafeReleaseTensorImpl();
    return 0;
  } catch (...) {
    if (!given) release_buffer(context);
    failure_state.pending = std::current_exception();
    return -1;
  }
}

int32_t parallel_for(int64_t begin, int64_t end, int64_t grain, ScorchParallelBody body,
                     void* closure) noexcept {
  try {
    at::parallel_for(begin, end, grain, [&](int64_t chunk_begin, int64_t chunk_end) {
      body(closure, chunk_begin, chunk_end, static_cast<int32_t>(at::get_thread_num()));
    });
    return 0;
  } catch (...) {
    failure_state.pending = std::current_exception();
    return -1;
  }
}

int32_t get_num_threads() noexcept { return static_cast<int32_t>(at::get_num_threads()); }

int32_t thread_ceiling() noexcept { return static_cast<int32_t>(scorch_thread_ceiling()); }

void fail(int32_t kind, const char* message) noexcept {
  failure_state.kind = kind;
  try {
    failure_state.message = message != nullptr ? message : "";
  } catch (...) {
    failure_state.message.clear();  // the kind still decides what is raised
  }
}

const ScorchKernelServices services = {
    SCORCH_KERNEL_LIBRARY_ABI_VERSION, allocate, release, adopt, parallel_for, get_num_threads,
    thread_ceiling, fail,
};

// Closes a library handle on every way out of attach() but success. A refusal's message is built
// before it runs, since the message may quote strings that live in the library.
class HandleGuard {
 public:
  explicit HandleGuard(void* handle) : handle_(handle) {}
  HandleGuard(const HandleGuard&) = delete;
  HandleGuard& operator=(const HandleGuard&) = delete;
  ~HandleGuard() {
    if (handle_ != nullptr) dlclose(handle_);
  }
  void keep() { handle_ = nullptr; }  // the library stays loaded for the life of the process

 private:
  void* handle_;
};

// Why the library at `path` cannot be attached, as (code, message); nullopt once it is.
std::optional<std::pair<std::string, std::string>> attach(const std::string& path) {
  auto refuse = [&](const char* code, const std::string& what) {
    return std::make_optional(std::make_pair(std::string(code), path + ": " + what));
  };
  if (attached != nullptr) return std::nullopt;  // one library per process; see _native.py
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* error = dlerror();
    return refuse("native_kernel_library_load_failed", error != nullptr ? error : "dlopen failed");
  }
  HandleGuard guard(handle);
  auto entry =
      reinterpret_cast<ScorchKernelLibraryEntry>(dlsym(handle, SCORCH_KERNEL_LIBRARY_SYMBOL));
  if (entry == nullptr) {
    return refuse("native_kernel_library_mismatch",
                  "the library does not export " SCORCH_KERNEL_LIBRARY_SYMBOL);
  }
  const ScorchKernelLibrary* library = entry();
  if (library == nullptr || library->abi_version != SCORCH_KERNEL_LIBRARY_ABI_VERSION) {
    return refuse("native_kernel_library_mismatch",
                  "the library was built for another version of its interface");
  }
  if (library->source_digest == nullptr ||
      std::strcmp(library->source_digest, SCORCH_KERNEL_LIBRARY_DIGEST_STRING) != 0) {
    return refuse("native_kernel_library_mismatch",
                  std::string("the library was compiled from other sources (digest ") +
                      (library->source_digest != nullptr ? library->source_digest : "none") +
                      ", scorch_ops expects " SCORCH_KERNEL_LIBRARY_DIGEST_STRING ")");
  }
#ifdef SCORCH_TUNE_HOOKS
  constexpr int32_t tune_hooks = 1;
#else
  constexpr int32_t tune_hooks = 0;
#endif
  if (library->tune_hooks != tune_hooks) {
    return refuse("native_kernel_library_mismatch",
                  tune_hooks ? "scorch_ops has SCORCH_TUNE_HOOKS and the library does not"
                             : "the library has SCORCH_TUNE_HOOKS and scorch_ops does not");
  }
  // Both libraries must reach one OpenMP runtime: the kernels' teams and torch's pool share its
  // threads, and the thread policy reads which runtime it is (scorch_policy.h).
  void* theirs = library->openmp_symbol();
  void* ours = reinterpret_cast<void*>(&omp_get_thread_num);
  if (theirs != ours) {
    Dl_info their_info{}, our_info{};
    const bool named = dladdr(theirs, &their_info) != 0 && dladdr(ours, &our_info) != 0;
    return refuse("native_kernel_library_openmp",
                  std::string("the library's OpenMP runtime is ") +
                      (named && their_info.dli_fname ? their_info.dli_fname : "another one") +
                      ", and scorch_ops and torch use " +
                      (named && our_info.dli_fname ? our_info.dli_fname : "a different one"));
  }
  library->install_services(&services);
  attached_path = path;
  loaded = library;
  make_recording_table();
  attached = library;
  guard.keep();
  return std::nullopt;
}

}  // namespace

void raise_unattached() {
  throw std::runtime_error(
      "scorch_ops has no kernel library attached: import scorch, which builds and attaches "
      "scorch_kernels, before calling a kernel");
}

void raise_failure() {
  FailureState& state = failure_state;
  const int32_t kind = std::exchange(state.kind, 0);
  std::exception_ptr pending = std::exchange(state.pending, nullptr);
  std::string message = std::move(state.message);
  state.message.clear();
  switch (kind) {
    case SCORCH_KERNEL_LIBRARY_FAILED_SERVICE:
      if (pending) std::rethrow_exception(pending);
      throw std::runtime_error(
          "a scorch_kernels entry point reported a failed service that recorded no error");
    case SCORCH_KERNEL_LIBRARY_FAILED_CHECK:
      TORCH_CHECK(false, message);
      break;
    case SCORCH_KERNEL_LIBRARY_FAILED_OUT_OF_RANGE:
      throw std::out_of_range(message);
    case SCORCH_KERNEL_LIBRARY_FAILED_INVALID_ARGUMENT:
      throw std::invalid_argument(message);
    case SCORCH_KERNEL_LIBRARY_FAILED_LENGTH_ERROR:
      throw std::length_error(message);
    case SCORCH_KERNEL_LIBRARY_FAILED_BAD_ALLOC:
      throw std::bad_alloc();
    case SCORCH_KERNEL_LIBRARY_FAILED_EXCEPTION:
      throw std::runtime_error(message);
    default:
      break;
  }
  throw std::runtime_error(
      "a scorch_kernels entry point threw an exception that is not a std::exception");
}

torch::Tensor take(const ScorchKernelLibraryArray& out) {
  torch::Tensor made(TensorImplPtr::reclaim(static_cast<c10::TensorImpl*>(out.owner)));
  if (out.count >= 0) return made.narrow(0, 0, out.count);
  return made;
}

}  // namespace scorch_kernel_library

// The flags scorch_kernels holds (scorch_policy.h).
namespace scorch_flags {
int atparallel() { return scorch_kernel_library::table().flag_atparallel(); }
int neon_regtile() { return scorch_kernel_library::table().flag_neon_regtile(); }
void set_atparallel(int value) { scorch_kernel_library::table().set_flag_atparallel(value); }
void set_neon_regtile(int value) { scorch_kernel_library::table().set_flag_neon_regtile(value); }
}  // namespace scorch_flags

namespace scorch {

void bind_kernel_library(py::module_& m) {
  m.def(
      "_attach_kernel_library",
      [](const std::string& path) -> py::object {
        const auto refusal = scorch_kernel_library::attach(path);
        if (!refusal) return py::none();
        return py::make_tuple(refusal->first, refusal->second);
      },
      "Load scorch_kernels from `path` and install scorch_ops' services in it. Returns None, "
      "or (code, message) saying why the library cannot be used. scorch/_core/_native.py "
      "calls this once, right after importing scorch_ops.",
      py::arg("path"));
  m.def(
      "kernel_library_path",
      []() -> py::object {
        if (scorch_kernel_library::attached == nullptr) return py::none();
        return py::str(scorch_kernel_library::attached_path);
      },
      "The file scorch_kernels was loaded from, or None before it is attached.");
  m.attr("kernel_library_source_digest") = SCORCH_KERNEL_LIBRARY_DIGEST_STRING;
  m.def(
      "_record_kernel_library_calls",
      [](bool on) {
        scorch_kernel_library::table();  // raises before the library is attached
        if (on) {
          for (auto& count : scorch_kernel_library::kernel_calls) count.store(0);
          scorch_kernel_library::attached = &scorch_kernel_library::recording;
        } else {
          scorch_kernel_library::attached = scorch_kernel_library::loaded;
        }
      },
      "Start (zeroing the counts) or stop counting the calls to each kernel of scorch_kernels. "
      "For tests and benchmarks: switch it only while no kernel runs.",
      py::arg("on"));
  m.def(
      "_kernel_library_calls",
      []() {
        py::dict counts;
        for (int index = 0; index < scorch_kernel_library::kernel_count; ++index) {
          counts[scorch_kernel_library::kernel_names[index]] =
              scorch_kernel_library::kernel_calls[index].load();
        }
        return counts;
      },
      "The calls to each kernel of scorch_kernels counted since recording started.");
}

}  // namespace scorch
