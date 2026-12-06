// Include guard, not #pragma once: the preamble expands this file into each kernel's
// main.cpp, where #pragma once draws a warning.
#ifndef SCORCH_KERNEL_RUNTIME_H
#define SCORCH_KERNEL_RUNTIME_H

// What a generated kernel's translation unit includes: the C interface to scorch_ops
// (kernel_abi.h), the torch-free helpers it shares with scorch_ops (kernel_support.h,
// which holds scorch_policy.h), and the pieces below that replace what the kernel did with
// torch. No torch, pybind11 or Python header: a kernel compiles in about half a second
// instead of about 30 (kernel_abi.h).
//
// utils.jit_preamble_text() expands the quoted includes into one text, which precedes each
// kernel's own code; the build directory needs no header of its own.

#define SCORCH_KERNEL_RUNTIME 1

#include "kernel_abi.h"

#include <type_traits>

#include "kernel_support.h"

// kernel_support.h holds scorch_policy.h, after a tuning header the build may include,
// which may define a macro of any name. The names below are kernel_abi.h's and this
// file's that generated code spells (codegen.KERNEL_INTERFACE_NAMES, the element type
// tags) and that this file spells: each is undefined as a macro from here to the end of
// this file and restored after it, so that this file's declarations and uses mean what
// kernel_abi.h declared, as generated code's uses of them do.
#pragma push_macro("ScorchKernelArray")
#undef ScorchKernelArray
#pragma push_macro("ScorchKernelCall")
#undef ScorchKernelCall
#pragma push_macro("ScorchKernelDtype")
#undef ScorchKernelDtype
#pragma push_macro("ScorchKernelFailure")
#undef ScorchKernelFailure
#pragma push_macro("ScorchKernelInterface")
#undef ScorchKernelInterface
#pragma push_macro("ScorchKernelLevelType")
#undef ScorchKernelLevelType
#pragma push_macro("ScorchKernelOperand")
#undef ScorchKernelOperand
#pragma push_macro("ScorchKernelRuntime")
#undef ScorchKernelRuntime
#pragma push_macro("ScorchKernelTensorInterface")
#undef ScorchKernelTensorInterface
#pragma push_macro("SCORCH_KERNEL_FLOAT32")
#undef SCORCH_KERNEL_FLOAT32
#pragma push_macro("SCORCH_KERNEL_FLOAT64")
#undef SCORCH_KERNEL_FLOAT64
#pragma push_macro("SCORCH_KERNEL_INT32")
#undef SCORCH_KERNEL_INT32
#pragma push_macro("SCORCH_KERNEL_INT64")
#undef SCORCH_KERNEL_INT64
#pragma push_macro("SCORCH_KERNEL_INT8")
#undef SCORCH_KERNEL_INT8
#pragma push_macro("SCORCH_KERNEL_UINT8")
#undef SCORCH_KERNEL_UINT8
#pragma push_macro("SCORCH_KERNEL_FLOAT16")
#undef SCORCH_KERNEL_FLOAT16
#pragma push_macro("SCORCH_KERNEL_BFLOAT16")
#undef SCORCH_KERNEL_BFLOAT16
#pragma push_macro("SCORCH_KERNEL_COMPLEX64")
#undef SCORCH_KERNEL_COMPLEX64
#pragma push_macro("SCORCH_KERNEL_COMPLEX128")
#undef SCORCH_KERNEL_COMPLEX128
#pragma push_macro("SCORCH_KERNEL_DENSE")
#undef SCORCH_KERNEL_DENSE
#pragma push_macro("SCORCH_KERNEL_COMPRESSED")
#undef SCORCH_KERNEL_COMPRESSED
#pragma push_macro("SCORCH_KERNEL_COORDINATE")
#undef SCORCH_KERNEL_COORDINATE
#pragma push_macro("SCORCH_KERNEL_FAILED_CHECK")
#undef SCORCH_KERNEL_FAILED_CHECK
#pragma push_macro("SCORCH_KERNEL_FAILED_OUT_OF_RANGE")
#undef SCORCH_KERNEL_FAILED_OUT_OF_RANGE
#pragma push_macro("SCORCH_KERNEL_FAILED_INVALID_ARGUMENT")
#undef SCORCH_KERNEL_FAILED_INVALID_ARGUMENT
#pragma push_macro("SCORCH_KERNEL_FAILED_LENGTH_ERROR")
#undef SCORCH_KERNEL_FAILED_LENGTH_ERROR
#pragma push_macro("SCORCH_KERNEL_FAILED_BAD_ALLOC")
#undef SCORCH_KERNEL_FAILED_BAD_ALLOC
#pragma push_macro("SCORCH_KERNEL_FAILED_EXCEPTION")
#undef SCORCH_KERNEL_FAILED_EXCEPTION
#pragma push_macro("SCORCH_KERNEL_FAILED_UNKNOWN")
#undef SCORCH_KERNEL_FAILED_UNKNOWN
#pragma push_macro("SCORCH_KERNEL_FAILED_CALLBACK")
#undef SCORCH_KERNEL_FAILED_CALLBACK
#pragma push_macro("run")
#undef run
#pragma push_macro("scorch_kernel")
#undef scorch_kernel
#pragma push_macro("scorch_kernel_interface")
#undef scorch_kernel_interface
#pragma push_macro("scorch_kernel_run")
#undef scorch_kernel_run

namespace scorch_kernel {

// A refusal: Python sees a RuntimeError with `text`, as from TORCH_CHECK.
struct failure {
  std::string text;
};

// A callback into scorch_ops failed; scorch_ops kept the exception and raises it.
struct callback_failed {};

}  // namespace scorch_kernel

namespace scorch_native {

[[noreturn]] inline void refuse(const std::string& text) {
  throw scorch_kernel::failure{text};
}

// result_shape and <tensor>_shape are spans in a kernel (the call passes pointers).
inline int64_t checked_product(span<const int64_t> shape, const char* op,
                               const char* argument,
                               bool require_legacy_int_capacity = false) {
  return checked_product(shape.data(), shape.size(), op, argument,
                         require_legacy_int_capacity);
}

}  // namespace scorch_native

// The element type of a result array, as kernel_abi.h numbers it: by kind and width, so
// that every spelling of a type (int and int32_t, long and long long) has its number. A type
// with none does not compile.
template <typename T>
inline constexpr int32_t scorch_dtype_code() {
  if constexpr (std::is_same_v<T, float>) {
    return SCORCH_KERNEL_FLOAT32;
  } else if constexpr (std::is_same_v<T, double>) {
    return SCORCH_KERNEL_FLOAT64;
  } else if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool> &&
                       std::is_signed_v<T> && sizeof(T) == 4) {
    return SCORCH_KERNEL_INT32;
  } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T> && sizeof(T) == 8) {
    return SCORCH_KERNEL_INT64;
  } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, signed char>) {
    return SCORCH_KERNEL_INT8;
  } else if constexpr (std::is_same_v<T, uint8_t>) {
    return SCORCH_KERNEL_UINT8;
  } else if constexpr (std::is_same_v<T, scorch_float16>) {
    return SCORCH_KERNEL_FLOAT16;
  } else if constexpr (std::is_same_v<T, scorch_bfloat16>) {
    return SCORCH_KERNEL_BFLOAT16;
  } else if constexpr (std::is_same_v<T, scorch_complex64>) {
    return SCORCH_KERNEL_COMPLEX64;
  } else if constexpr (std::is_same_v<T, scorch_complex128>) {
    return SCORCH_KERNEL_COMPLEX128;
  } else {
    static_assert(sizeof(T) == 0, "no result array holds this element type");
    return 0;
  }
}

template <typename T>
struct scorch_dtype_of {
  static constexpr int32_t value = scorch_dtype_code<T>();
};

// The call's arguments, as the kernel's function binds them at its start. scorch_ops has
// validated each one against the kernel's interface before the call (generated_kernel.cpp):
// the ranks, the index arrays' int32 type and lengths, and the value types.
inline scorch_native::span<const int64_t> scorch_result_shape(const ScorchKernelCall* call,
                                                              size_t rank) {
  return {call->result_shape, rank};
}

inline scorch_native::span<const int64_t> scorch_input_shape(const ScorchKernelCall* call,
                                                             size_t input, size_t rank) {
  return {call->inputs[input].shape, rank};
}

// Slot `slot` of input `input`'s level arrays: level l's slots are 2l and 2l + 1.
template <typename T>
inline T* scorch_input_level(const ScorchKernelCall* call, size_t input, size_t slot) {
  return static_cast<T*>(call->inputs[input].levels[slot].data);
}

inline int64_t scorch_input_level_length(const ScorchKernelCall* call, size_t input,
                                         size_t slot) {
  return call->inputs[input].levels[slot].length;
}

template <typename T>
inline T* scorch_input_values(const ScorchKernelCall* call, size_t input) {
  return static_cast<T*>(call->inputs[input].values.data);
}

inline int64_t scorch_input_values_length(const ScorchKernelCall* call, size_t input) {
  return call->inputs[input].values.length;
}

// Post-op tensor `extra`'s values.
template <typename T>
inline T* scorch_extra_values(const ScorchKernelCall* call, size_t extra) {
  return static_cast<T*>(call->extras[extra].data);
}

// One result array, owned by scorch_ops from the moment it exists (a torch tensor there): the
// id the call's runtime gave it, its first element, and its element count.
struct scorch_array {
  int64_t id = -1;
  void* pointer = nullptr;
  int64_t length = 0;

  template <typename T>
  T* data() const {
    return static_cast<T*>(pointer);
  }

  // The element count, as torch::Tensor::numel() gave it when result arrays were tensors.
  int64_t numel() const { return length; }
};

// `count` uninitialized elements from torch's CPU allocator, as torch::empty({count}).
template <typename T>
inline scorch_array scorch_array_empty(const ScorchKernelCall* call, int64_t count) {
  const ScorchKernelRuntime* runtime = call->runtime;
  void* data = nullptr;
  const int64_t id =
      runtime->allocate(runtime->context, scorch_dtype_of<T>::value, count, &data);
  if (id < 0) {
    throw scorch_kernel::callback_failed{};
  }
  return scorch_array{id, data, count};
}

template <typename T>
inline void scorch_release_vector(void* owner) {
  delete static_cast<std::vector<T>*>(owner);
}

// Move a dynamic sparse buffer into a result array without copying. The heap vector is
// handed over before anything else can fail; `adopt` owns it from then on, failure
// included, and frees it through scorch_release_vector<T>, which lives in this library:
// scorch_ops never closes a kernel library, so the function outlives every array.
template <typename T>
inline scorch_array scorch_array_from_vector(const ScorchKernelCall* call,
                                             std::vector<T>&& values) {
  if (values.empty()) {
    return scorch_array_empty<T>(call, 0);
  }
  auto owner = std::unique_ptr<std::vector<T>>(new std::vector<T>(std::move(values)));
  void* data = owner->data();
  const int64_t count = static_cast<int64_t>(owner->size());
  const ScorchKernelRuntime* runtime = call->runtime;
  const int64_t id = runtime->adopt(runtime->context, scorch_dtype_of<T>::value, data, count,
                                    owner.release(), &scorch_release_vector<T>);
  if (id < 0) {
    throw scorch_kernel::callback_failed{};
  }
  return scorch_array{id, data, count};
}

template <typename T>
scorch_array scorch_array_from_vector(const ScorchKernelCall*, const std::vector<T>&) = delete;

template <typename T>
inline void scorch_release_unique_array(void* owner) {
  delete[] static_cast<T*>(owner);
}

// Transfer an exact-size move-only native array into a result array, as above.
template <typename T>
inline scorch_array scorch_array_from_unique_array(const ScorchKernelCall* call,
                                                   std::unique_ptr<T[]>&& values,
                                                   int64_t size) {
  if (size < 0) {
    throw std::invalid_argument("negative native array size");
  }
  if (size == 0) {
    return scorch_array_empty<T>(call, 0);
  }
  if (!values) {
    throw std::invalid_argument("null native array with nonzero size");
  }
  T* data = values.get();
  const ScorchKernelRuntime* runtime = call->runtime;
  const int64_t id = runtime->adopt(runtime->context, scorch_dtype_of<T>::value, data, size,
                                    values.release(), &scorch_release_unique_array<T>);
  if (id < 0) {
    throw scorch_kernel::callback_failed{};
  }
  return scorch_array{id, data, size};
}

// The result: each level's arrays ({} for a dense level, {positions, coordinates} for a
// compressed one, {coordinates} for a coordinate one), and its values.
inline void scorch_result_assign(const ScorchKernelCall* call,
                                 std::initializer_list<std::initializer_list<scorch_array>> levels,
                                 scorch_array values) {
  std::vector<int64_t> ids(2 * levels.size(), -1);
  size_t level = 0;
  for (const auto& arrays : levels) {
    if (arrays.size() > 2) {
      throw std::invalid_argument("a result level holds at most two arrays");
    }
    size_t slot = 0;
    for (const scorch_array& array : arrays) {
      ids[2 * level + slot] = array.id;
      ++slot;
    }
    ++level;
  }
  const ScorchKernelRuntime* runtime = call->runtime;
  if (runtime->assign(runtime->context, ids.data(), values.id) != 0) {
    throw scorch_kernel::callback_failed{};
  }
}

namespace scorch_kernel {

inline int32_t report(const ScorchKernelCall* call, int32_t kind, const char* text) {
  const ScorchKernelRuntime* runtime = call->runtime;
  runtime->fail(runtime->context, kind, text);
  return 1;
}

// The entry point's body: runs the kernel on the calling thread with the call's thread
// ceiling in force for every thread of its teams (scorch_policy.h), and turns whatever it
// throws into a report, so that no exception leaves the library.
template <void (*Body)(const ScorchKernelCall*)>
inline int32_t run(const ScorchKernelCall* call) noexcept {
  struct ceiling_scope {
    int previous;
    explicit ceiling_scope(int ceiling)
        : previous(scorch_call_thread_ceiling.load(std::memory_order_relaxed)) {
      scorch_call_thread_ceiling.store(ceiling, std::memory_order_relaxed);
    }
    ~ceiling_scope() { scorch_call_thread_ceiling.store(previous, std::memory_order_relaxed); }
  } scope(call->runtime->thread_ceiling);
  try {
    Body(call);
    return 0;
  } catch (const failure& refusal) {
    return report(call, SCORCH_KERNEL_FAILED_CHECK, refusal.text.c_str());
  } catch (const callback_failed&) {
    return report(call, SCORCH_KERNEL_FAILED_CALLBACK, "");
  } catch (const std::out_of_range& error) {
    return report(call, SCORCH_KERNEL_FAILED_OUT_OF_RANGE, error.what());
  } catch (const std::invalid_argument& error) {
    return report(call, SCORCH_KERNEL_FAILED_INVALID_ARGUMENT, error.what());
  } catch (const std::length_error& error) {
    return report(call, SCORCH_KERNEL_FAILED_LENGTH_ERROR, error.what());
  } catch (const std::bad_alloc& error) {
    return report(call, SCORCH_KERNEL_FAILED_BAD_ALLOC, error.what());
  } catch (const std::exception& error) {
    return report(call, SCORCH_KERNEL_FAILED_EXCEPTION, error.what());
  } catch (...) {
    return report(call, SCORCH_KERNEL_FAILED_UNKNOWN, "");
  }
}

}  // namespace scorch_kernel

// The two symbols a kernel library exports; everything else in it is hidden
// (-fvisibility=hidden).
#define SCORCH_KERNEL_EXPORT extern "C" __attribute__((visibility("default")))

// The kernel's own function: called only through scorch_kernel::run, and kept out of line,
// as it was when it was the function pybind11 called, so that the code around the call
// cannot change how its loops are compiled.
#define SCORCH_KERNEL_BODY static __attribute__((noinline))

#pragma pop_macro("scorch_kernel_run")
#pragma pop_macro("scorch_kernel_interface")
#pragma pop_macro("scorch_kernel")
#pragma pop_macro("run")
#pragma pop_macro("SCORCH_KERNEL_FAILED_CALLBACK")
#pragma pop_macro("SCORCH_KERNEL_FAILED_UNKNOWN")
#pragma pop_macro("SCORCH_KERNEL_FAILED_EXCEPTION")
#pragma pop_macro("SCORCH_KERNEL_FAILED_BAD_ALLOC")
#pragma pop_macro("SCORCH_KERNEL_FAILED_LENGTH_ERROR")
#pragma pop_macro("SCORCH_KERNEL_FAILED_INVALID_ARGUMENT")
#pragma pop_macro("SCORCH_KERNEL_FAILED_OUT_OF_RANGE")
#pragma pop_macro("SCORCH_KERNEL_FAILED_CHECK")
#pragma pop_macro("SCORCH_KERNEL_COORDINATE")
#pragma pop_macro("SCORCH_KERNEL_COMPRESSED")
#pragma pop_macro("SCORCH_KERNEL_DENSE")
#pragma pop_macro("SCORCH_KERNEL_COMPLEX128")
#pragma pop_macro("SCORCH_KERNEL_COMPLEX64")
#pragma pop_macro("SCORCH_KERNEL_BFLOAT16")
#pragma pop_macro("SCORCH_KERNEL_FLOAT16")
#pragma pop_macro("SCORCH_KERNEL_UINT8")
#pragma pop_macro("SCORCH_KERNEL_INT8")
#pragma pop_macro("SCORCH_KERNEL_INT64")
#pragma pop_macro("SCORCH_KERNEL_INT32")
#pragma pop_macro("SCORCH_KERNEL_FLOAT64")
#pragma pop_macro("SCORCH_KERNEL_FLOAT32")
#pragma pop_macro("ScorchKernelTensorInterface")
#pragma pop_macro("ScorchKernelRuntime")
#pragma pop_macro("ScorchKernelOperand")
#pragma pop_macro("ScorchKernelLevelType")
#pragma pop_macro("ScorchKernelInterface")
#pragma pop_macro("ScorchKernelFailure")
#pragma pop_macro("ScorchKernelDtype")
#pragma pop_macro("ScorchKernelCall")
#pragma pop_macro("ScorchKernelArray")

#endif  // SCORCH_KERNEL_RUNTIME_H
