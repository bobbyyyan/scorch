#pragma once

// scorch_ops' C++ prelude: torch, the entry validation (native_abi.h), and the helpers it
// shares with generated kernels (kernel_support.h, which native_abi.h includes). What is
// here needs torch: the result struct Python receives, and moving a kernel's buffers into
// torch storage.

#include <ATen/ops/from_blob.h>
#include <torch/extension.h>

#include <array>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "native_abi.h"

typedef struct {
  std::vector<std::vector<torch::Tensor>> mode_indices;
} TensorIndex;

typedef struct {
  TensorIndex index;
  torch::Tensor value;
} TensorStorage;

typedef struct {
  TensorStorage storage;
  std::vector<int> shape;
} Tensor;

template <typename T>
inline void scorch_delete_vector_context(void* context) {
  delete static_cast<std::vector<T>*>(context);
}

// Move a dynamic sparse buffer into a Torch storage context without copying.
// TensorMaker takes ownership of the heap vector before make_tensor() can throw;
// the local unique_ptr covers every earlier failure point.
template <typename T>
inline torch::Tensor scorch_tensor_from_vector(
    std::vector<T>&& values, torch::ScalarType dtype) {
  constexpr torch::ScalarType expected_dtype =
      c10::CppTypeToScalarType<typename std::remove_cv<T>::type>::value;
  if (dtype != expected_dtype) {
    throw std::invalid_argument(
        "vector element type does not match requested Torch dtype");
  }
  if (values.empty()) {
    return torch::empty(
        {0}, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
  }

  auto owner = std::unique_ptr<std::vector<T>>(
      new std::vector<T>(std::move(values)));
  const int64_t size = static_cast<int64_t>(owner->size());
  const std::array<int64_t, 1> sizes{{size}};
  auto maker = at::for_blob(owner->data(), sizes);
  maker.context(owner.get(), &scorch_delete_vector_context<T>);
  owner.release();
  return maker.options(
                  torch::TensorOptions().dtype(dtype).device(torch::kCPU))
      .make_tensor();
}

template <typename T>
torch::Tensor scorch_tensor_from_vector(
    const std::vector<T>&, torch::ScalarType) = delete;

template <typename T>
inline void scorch_delete_array_context(void* context) {
  delete[] static_cast<T*>(context);
}

// Transfer an exact-size move-only native array into a Torch storage context.
// This is useful for two-pass kernels that know their output size before the
// fill: unique_ptr covers allocation/fill failures, then TensorMaker assumes
// sole ownership before make_tensor() can throw.
template <typename T>
inline torch::Tensor scorch_tensor_from_unique_array(
    std::unique_ptr<T[]>&& values,
    int64_t size,
    torch::ScalarType dtype) {
  constexpr torch::ScalarType expected_dtype =
      c10::CppTypeToScalarType<typename std::remove_cv<T>::type>::value;
  if (dtype != expected_dtype) {
    throw std::invalid_argument(
        "array element type does not match requested Torch dtype");
  }
  if (size < 0) {
    throw std::invalid_argument("negative native array size");
  }
  if (size == 0) {
    return torch::empty(
        {0}, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
  }
  if (!values) {
    throw std::invalid_argument("null native array with nonzero size");
  }

  const std::array<int64_t, 1> sizes{{size}};
  auto maker = at::for_blob(values.get(), sizes);
  maker.context(values.get(), &scorch_delete_array_context<T>);
  values.release();
  return maker.options(
                  torch::TensorOptions().dtype(dtype).device(torch::kCPU))
      .make_tensor();
}
