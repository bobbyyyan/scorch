// What a kernel in scorch_kernels uses in place of torch (kernel_library_abi.h).
//
// Every translation unit of scorch_kernels includes this file first. It selects the
// scorch_kernels build of scorch_policy.h (SCORCH_KERNEL_LIBRARY), in which the thread counts
// torch reported come from scorch_ops' services, and it provides:
//
//   scorch_kernels::array<T>              torch::empty / torch::zeros, through `allocate`, or a
//                                         buffer the kernel allocated, through `adopt`
//   scorch_kernels::parallel_for(...)     at::parallel_for, through `parallel_for`
//   scorch_kernels::get_num_threads()     at::get_num_threads()
//   scorch_kernels::refuse(text)          TORCH_CHECK(false, text)
//   scorch_kernels::run(body)             the body of every entry point
#ifndef SCORCH_KERNEL_LIBRARY_SUPPORT_H
#define SCORCH_KERNEL_LIBRARY_SUPPORT_H

#define SCORCH_KERNEL_LIBRARY 1

#include <atomic>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "kernel_library_abi.h"

namespace scorch_kernels {

// scorch_ops' services, installed once when scorch_ops loads this library and never changed
// after: a plain pointer read, as the direct call into torch it replaces was.
inline const ScorchKernelServices* installed_services = nullptr;

inline const ScorchKernelServices& services() { return *installed_services; }

// A refusal: Python sees a RuntimeError with `text`, as from TORCH_CHECK.
struct failure {
  std::string text;
};

// A service failed; scorch_ops kept the error and raises it.
struct service_failed {};

[[noreturn]] inline void refuse(const std::string& text) { throw failure{text}; }

inline int get_num_threads() { return services().get_num_threads(); }

template <typename T>
inline constexpr int32_t dtype_code() {
  if constexpr (std::is_same_v<T, float>) {
    return SCORCH_KERNEL_LIBRARY_FLOAT32;
  } else if constexpr (std::is_same_v<T, double>) {
    return SCORCH_KERNEL_LIBRARY_FLOAT64;
  } else if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool> &&
                       std::is_signed_v<T> && sizeof(T) == 4) {
    return SCORCH_KERNEL_LIBRARY_INT32;
  } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T> && sizeof(T) == 8) {
    return SCORCH_KERNEL_LIBRARY_INT64;
  } else {
    static_assert(!std::is_same_v<T, T>, "no kernel-library dtype for this type");
    return 0;
  }
}

// A tensor from torch's CPU allocator, made by scorch_ops as torch::empty(sizes) made it (or
// torch::zeros, for array<T>::zeros): the same tensor, which scorch_ops takes back when the
// array is returned. Dropped when it goes out of scope unreturned, a throw included.
template <typename T>
class array {
 public:
  array() = default;
  array(std::initializer_list<int64_t> sizes) { allocate(sizes, 0); }
  static array zeros(std::initializer_list<int64_t> sizes) {
    array made;
    made.allocate(sizes, 1);
    return made;
  }
  array(const array&) = delete;
  array& operator=(const array&) = delete;
  array(array&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        owner_(std::exchange(other.owner_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}
  array& operator=(array&& other) noexcept {
    if (this != &other) {
      reset();
      data_ = std::exchange(other.data_, nullptr);
      owner_ = std::exchange(other.owner_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }
  ~array() { reset(); }

  T* data() const { return data_; }
  bool defined() const { return owner_ != nullptr; }

  // A result the kernel allocated itself and hands over whole, with no copy: the tensor
  // scorch_tensor_from_vector and scorch_tensor_from_unique_array (header.h) made of it when the
  // kernels were compiled into scorch_ops. An empty buffer gives an empty tensor from torch's
  // allocator, as they gave, and is dropped here.
  static array adopt(std::vector<T>&& values) {
    if (values.empty()) return array({0});
    auto owner = std::unique_ptr<std::vector<T>>(new std::vector<T>(std::move(values)));
    array made;
    T* data = owner->data();
    const int64_t count = static_cast<int64_t>(owner->size());
    made.take_buffer(data, count, owner.release(), [](void* context) noexcept {
      delete static_cast<std::vector<T>*>(context);
    });
    return made;
  }
  static array adopt(std::unique_ptr<T[]>&& values, int64_t count) {
    if (count < 0) throw std::invalid_argument("negative native array size");
    if (count == 0) return array({0});
    if (!values) throw std::invalid_argument("null native array with nonzero size");
    array made;
    T* data = values.get();
    made.take_buffer(data, count, values.release(),
                     [](void* context) noexcept { delete[] static_cast<T*>(context); });
    return made;
  }

  // The result is tensor.narrow(0, 0, count) of the tensor this array is.
  array&& leading(int64_t count) && {
    count_ = count;
    return std::move(*this);
  }

  // Hands the tensor to scorch_ops, which owns it from here on.
  ScorchKernelLibraryArray release() {
    ScorchKernelLibraryArray out;
    out.owner = std::exchange(owner_, nullptr);
    out.count = std::exchange(count_, -1);
    data_ = nullptr;
    return out;
  }

 private:
  void allocate(std::initializer_list<int64_t> sizes, int32_t zeroed) {
    void* data = nullptr;
    void* owner = nullptr;
    if (services().allocate(dtype_code<T>(), static_cast<int32_t>(sizes.size()), sizes.begin(),
                            zeroed, &data, &owner) != 0)
      throw service_failed{};
    data_ = static_cast<T*>(data);
    owner_ = owner;
  }
  // `context` is the buffer's owner, which `adopt` frees whether or not it succeeds.
  void take_buffer(T* data, int64_t count, void* context, void (*release_buffer)(void*)) {
    void* owner = nullptr;
    if (services().adopt(dtype_code<T>(), count, data, context, release_buffer, &owner) != 0)
      throw service_failed{};
    data_ = data;
    owner_ = owner;
  }
  void reset() {
    if (owner_ != nullptr) services().release(owner_);
    owner_ = nullptr;
    data_ = nullptr;
  }

  T* data_ = nullptr;
  void* owner_ = nullptr;
  int64_t count_ = -1;  // -1: the whole tensor
};

// at::parallel_for(begin, end, grain, f), run by scorch_ops on torch's intra-op pool: the same
// chunks, on the same workers, as when the kernel called it directly. `f` takes (begin, end), or
// (begin, end, worker) for the worker id at::get_thread_num() reported to the chunk. The first
// exception a chunk throws is rethrown here once every chunk has run, as at::parallel_for does.
template <typename F>
inline void parallel_for(int64_t begin, int64_t end, int64_t grain, const F& f) {
  struct closure_t {
    const F* f;
    std::atomic_flag failed = ATOMIC_FLAG_INIT;
    std::exception_ptr error;
  } closure;
  closure.f = &f;
  const ScorchParallelBody body = [](void* opaque, int64_t chunk_begin, int64_t chunk_end,
                                     int32_t worker) {
    auto* c = static_cast<closure_t*>(opaque);
    try {
      if constexpr (std::is_invocable_v<const F&, int64_t, int64_t, int32_t>) {
        (*c->f)(chunk_begin, chunk_end, worker);
      } else {
        (void)worker;
        (*c->f)(chunk_begin, chunk_end);
      }
    } catch (...) {
      if (!c->failed.test_and_set()) c->error = std::current_exception();
    }
  };
  if (services().parallel_for(begin, end, grain, body, &closure) != 0) throw service_failed{};
  if (closure.error) std::rethrow_exception(closure.error);
}

inline int32_t report(int32_t failure_kind, const char* text) {
  services().fail(failure_kind, text);
  return 1;
}

// An entry point's body: runs `body` and turns whatever it throws into a report, so that no
// exception leaves the library.
template <typename Body>
inline int32_t run(Body&& body) noexcept {
  try {
    body();
    return 0;
  } catch (const failure& refusal) {
    return report(SCORCH_KERNEL_LIBRARY_FAILED_CHECK, refusal.text.c_str());
  } catch (const service_failed&) {
    return report(SCORCH_KERNEL_LIBRARY_FAILED_SERVICE, "");
  } catch (const std::out_of_range& error) {
    return report(SCORCH_KERNEL_LIBRARY_FAILED_OUT_OF_RANGE, error.what());
  } catch (const std::invalid_argument& error) {
    return report(SCORCH_KERNEL_LIBRARY_FAILED_INVALID_ARGUMENT, error.what());
  } catch (const std::length_error& error) {
    return report(SCORCH_KERNEL_LIBRARY_FAILED_LENGTH_ERROR, error.what());
  } catch (const std::bad_alloc& error) {
    return report(SCORCH_KERNEL_LIBRARY_FAILED_BAD_ALLOC, error.what());
  } catch (const std::exception& error) {
    return report(SCORCH_KERNEL_LIBRARY_FAILED_EXCEPTION, error.what());
  } catch (...) {
    return report(SCORCH_KERNEL_LIBRARY_FAILED_UNKNOWN, "");
  }
}

// An entry point that returns an array: runs `body`, which returns it, and stores it in *out.
template <typename Body>
inline int32_t run_returning(ScorchKernelLibraryArray* out, Body&& body) noexcept {
  return run([&] { *out = body().release(); });
}

}  // namespace scorch_kernels

// The helpers generated kernels share (kernel_support.h), with this file's refusal.
#include "kernel_support.h"

namespace scorch_native {

[[noreturn]] inline void refuse(const std::string& text) { scorch_kernels::refuse(text); }

}  // namespace scorch_native

// The one symbol scorch_kernels exports; everything else in it is hidden
// (-fvisibility=hidden).
#define SCORCH_KERNEL_LIBRARY_EXPORT extern "C" __attribute__((visibility("default")))

#endif  // SCORCH_KERNEL_LIBRARY_SUPPORT_H
