// scorch_ops' side of scorch_kernels (kernel_library_abi.h): the table of the library it loaded,
// and the calls through it.
//
// scorch/_core/_native.py builds scorch_kernels and attaches it right after it imports scorch_ops
// (scorch_ops._attach_kernel_library), before any kernel can run. Until then every call through
// the table raises.
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <exception>
#include <string>

#include "kernel_library_abi.h"

namespace scorch_kernel_library {

// The attached library's table. Null until _attach_kernel_library succeeds.
extern const ScorchKernelLibrary* attached;

[[noreturn]] void raise_unattached();

inline const ScorchKernelLibrary& table() {
  if (__builtin_expect(attached == nullptr, 0)) raise_unattached();
  return *attached;
}

// Raises what the entry point that just failed on this thread reported: its exception, as its
// kernel threw it, or the error a service recorded.
[[noreturn]] void raise_failure();

// The tensor an entry point returned.
torch::Tensor take(const ScorchKernelLibraryArray& out);

// Calls an entry point that returns an array, and returns the tensor.
template <typename Entry, typename... Args>
inline torch::Tensor call_returning(Entry entry, Args... args) {
  ScorchKernelLibraryArray out{nullptr, -1};
  if (entry(args..., &out) != 0) raise_failure();
  return take(out);
}

// Calls an entry point that writes into the caller's memory.
template <typename Entry, typename... Args>
inline void call(Entry entry, Args... args) {
  if (entry(args...) != 0) raise_failure();
}

}  // namespace scorch_kernel_library

namespace pybind11 {
class module_;
}

namespace scorch {
// Binds _attach_kernel_library and the library's introspection for Python.
void bind_kernel_library(pybind11::module_& m);
}  // namespace scorch
