// Loading and calling generated kernels (kernel_abi.h).
//
// A generated kernel is a shared library built without torch. This file does for it what
// the kernel's own torch code did when it was a torch extension module: it converts the
// Python arguments, runs the entry validation with the constants the kernel exports, in the
// same order and with the same messages, passes pointers and lengths, makes every result
// array a torch tensor (allocated by torch's CPU allocator, or adopted from the kernel's
// buffer without a copy), and returns the result struct Python reads. Failures keep the C++
// type the kernel threw, and torch::wrap_pybind_function turns them into the Python
// exceptions the extension module raised.

#include "header.h"
#include "kernel_abi.h"
#include "kernel_profiling.h"

#include <dlfcn.h>

#include <algorithm>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

constexpr int32_t kMaxKernelRank = 64;
constexpr int32_t kMaxKernelArguments = 1024;

// A malformed library or interface: never a kernel's own failure, so it carries a code, which
// utils._load_kernel_library reads off the message's end.
[[noreturn]] void refuse_library(const std::string& path, const std::string& what,
                                 const char* code) {
  throw std::runtime_error("generated kernel " + path + ": " + what + " [" + code + "]");
}

bool known_dtype(int32_t dtype) {
  return dtype >= SCORCH_KERNEL_FLOAT32 && dtype <= SCORCH_KERNEL_COMPLEX128;
}

torch::ScalarType scalar_type_of(int32_t dtype) {
  switch (dtype) {
    case SCORCH_KERNEL_FLOAT32:
      return torch::kFloat32;
    case SCORCH_KERNEL_FLOAT64:
      return torch::kFloat64;
    case SCORCH_KERNEL_INT32:
      return torch::kInt32;
    case SCORCH_KERNEL_INT64:
      return torch::kInt64;
    case SCORCH_KERNEL_INT8:
      return torch::kInt8;
    case SCORCH_KERNEL_UINT8:
      return torch::kUInt8;
    case SCORCH_KERNEL_FLOAT16:
      return torch::kFloat16;
    case SCORCH_KERNEL_BFLOAT16:
      return torch::kBFloat16;
    case SCORCH_KERNEL_COMPLEX64:
      return torch::kComplexFloat;
    case SCORCH_KERNEL_COMPLEX128:
      return torch::kComplexDouble;
    default:
      throw std::invalid_argument("unknown generated-kernel dtype code " +
                                  std::to_string(dtype));
  }
}

// One input as the kernel was compiled for it, in the types the validators take.
struct InputContract {
  std::string name;
  torch::ScalarType dtype;
  std::vector<int> level_kinds;
  std::vector<int> mode_order;
  std::vector<int64_t> shape;
};

// The state of one call, which the callbacks below reach through the runtime's context.
struct CallState {
  std::vector<at::Tensor> arrays;
  std::exception_ptr pending;  // a callback's own failure, raised as it was thrown
  int32_t failure = 0;
  std::string message;
  bool assigned = false;
  std::vector<int64_t> level_arrays;
  int64_t values = -1;
};

int64_t allocate_array(void* context, int32_t dtype, int64_t count, void** data) noexcept {
  auto* state = static_cast<CallState*>(context);
  try {
    at::Tensor array = torch::empty({count}, scalar_type_of(dtype));
    *data = array.data_ptr();
    state->arrays.push_back(std::move(array));
    return static_cast<int64_t>(state->arrays.size()) - 1;
  } catch (...) {
    state->pending = std::current_exception();
    return -1;
  }
}

int64_t adopt_array(void* context, int32_t dtype, void* data, int64_t count, void* owner,
                    void (*release)(void*)) noexcept {
  auto* state = static_cast<CallState*>(context);
  bool handed = false;
  try {
    const std::array<int64_t, 1> sizes{{count}};
    auto maker = at::for_blob(data, sizes);
    // From here the maker owns `owner`: if make_tensor throws, its destructor releases it.
    maker.context(owner, release);
    handed = true;
    at::Tensor array =
        maker.options(torch::TensorOptions().dtype(scalar_type_of(dtype)).device(torch::kCPU))
            .make_tensor();
    state->arrays.push_back(std::move(array));
    return static_cast<int64_t>(state->arrays.size()) - 1;
  } catch (...) {
    if (!handed) release(owner);
    state->pending = std::current_exception();
    return -1;
  }
}

int32_t assign_result(void* context, const int64_t* level_arrays, int64_t values) noexcept;
void report_failure(void* context, int32_t kind, const char* message) noexcept;

// Closes a library that failed its checks. A library that passed them is never closed.
struct LibraryCloser {
  void operator()(void* handle) const noexcept { dlclose(handle); }
};

// `names` as Python prints a list of str: ['evaluate', 'other'].
std::string python_list(const std::vector<std::string>& names) {
  std::string text = "[";
  for (size_t i = 0; i < names.size(); ++i) {
    text += (i == 0 ? "'" : ", '") + names[i] + "'";
  }
  return text + "]";
}

using Shape = std::vector<int64_t>;
using ModeIndices = std::vector<std::vector<at::Tensor>>;

class GeneratedKernel {
 public:
  // `functions`, when given, are the function names the caller accepts; a library whose
  // interface names another is refused, and closed, like any other.
  GeneratedKernel(std::string path, const std::optional<std::vector<std::string>>& functions)
      : path_(std::move(path)) {
    // RTLD_LOCAL: no kernel's symbols are seen by another library.
    std::unique_ptr<void, LibraryCloser> library(dlopen(path_.c_str(), RTLD_NOW | RTLD_LOCAL));
    if (library == nullptr) {
      const char* error = dlerror();
      refuse_library(path_, error != nullptr ? error : "dlopen failed",
                     "jit_extension_load_failed");
    }
    // Until the checks below pass, `library` owns the handle, so a refused library is
    // closed as the refusal leaves the constructor: nothing of it can be in use yet, as no
    // call has run and no result array has adopted a buffer of it.
    interface_ = static_cast<const ScorchKernelInterface*>(
        dlsym(library.get(), SCORCH_KERNEL_INTERFACE_SYMBOL));
    entry_ = reinterpret_cast<ScorchKernelEntry>(
        dlsym(library.get(), SCORCH_KERNEL_ENTRY_SYMBOL));
    if (interface_ == nullptr || entry_ == nullptr) {
      refuse_library(path_, "does not export " SCORCH_KERNEL_INTERFACE_SYMBOL " and "
                     SCORCH_KERNEL_ENTRY_SYMBOL, "jit_kernel_interface_invalid");
    }
    if (interface_->abi_version != SCORCH_KERNEL_ABI_VERSION) {
      refuse_library(path_,
                     "was built for kernel interface version " +
                         std::to_string(interface_->abi_version) + "; scorch_ops calls version " +
                         std::to_string(SCORCH_KERNEL_ABI_VERSION),
                     "jit_kernel_abi_mismatch");
    }
    read_interface();
    if (functions.has_value() &&
        std::find(functions->begin(), functions->end(), op_) == functions->end()) {
      refuse_library(path_, "exports '" + op_ + "', not one of " + python_list(*functions),
                     "jit_kernel_interface_invalid");
    }
    // Accepted: the handle is never closed, as Python never unloads an extension module.
    // A result array adopted from a kernel's buffer is freed by a function in the kernel's
    // library, and may outlive this object.
    handle_ = library.release();
  }

  py::object evaluate(const py::args& args) const;

  py::object evaluate_parts(const Shape& result_shape, const std::vector<Shape>& shapes,
                            std::vector<ModeIndices>& mode_indices,
                            std::vector<at::Tensor>& values,
                            const std::vector<at::Tensor>& extras) const;

  const std::string& path() const { return path_; }
  const std::string& function_name() const { return op_; }

 private:
  void invalid(const std::string& what) const {
    refuse_library(path_, "exports a malformed interface: " + what,
                   "jit_kernel_interface_invalid");
  }

  template <typename T>
  std::vector<T> read_ints(const int32_t* values, int32_t count, const char* what) const {
    if (count > 0 && values == nullptr) invalid(std::string(what) + " is missing");
    return std::vector<T>(values, values + (count > 0 ? count : 0));
  }

  // Everything the interface says is checked once, here, so a call reads it without checks.
  void read_interface() {
    const ScorchKernelInterface& in = *interface_;
    if (in.function_name == nullptr) invalid("no function name");
    op_ = in.function_name;
    if (!known_dtype(in.result_dtype)) invalid("result dtype");
    result_dtype_ = scalar_type_of(in.result_dtype);
    if (in.result_rank < 0 || in.result_rank > kMaxKernelRank) invalid("result rank");
    result_level_types_ = read_ints<int>(in.result_level_types, in.result_rank,
                                         "result level types");
    for (int type : result_level_types_) {
      if (type < SCORCH_KERNEL_DENSE || type > SCORCH_KERNEL_COORDINATE)
        invalid("result level type " + std::to_string(type));
    }
    result_level_kinds_ = read_ints<int>(in.result_level_kinds, in.result_rank,
                                         "result level kinds");
    if (in.result_shape_count != 0 && in.result_shape_count != in.result_rank)
      invalid("result shape count");
    if (in.result_shape_count > 0 && in.result_shape == nullptr) invalid("result shape");
    result_shape_.assign(in.result_shape, in.result_shape + in.result_shape_count);

    if (in.input_count < 0 || in.input_count > kMaxKernelArguments) invalid("input count");
    if (in.input_count > 0 && in.inputs == nullptr) invalid("inputs");
    for (int32_t i = 0; i < in.input_count; ++i) {
      const ScorchKernelTensorInterface& tensor = in.inputs[i];
      if (tensor.name == nullptr) invalid("input " + std::to_string(i) + " name");
      if (tensor.rank < 0 || tensor.rank > kMaxKernelRank)
        invalid("input " + std::to_string(i) + " rank");
      if (!known_dtype(tensor.dtype)) invalid("input " + std::to_string(i) + " dtype");
      if (tensor.shape_count != 0 && tensor.shape_count != tensor.rank)
        invalid("input " + std::to_string(i) + " shape count");
      if (tensor.shape_count > 0 && tensor.shape == nullptr)
        invalid("input " + std::to_string(i) + " shape");
      InputContract contract{tensor.name, scalar_type_of(tensor.dtype),
                             read_ints<int>(tensor.level_kinds, tensor.rank, "level kinds"),
                             read_ints<int>(tensor.mode_order, tensor.rank, "mode order"),
                             std::vector<int64_t>(tensor.shape,
                                                  tensor.shape + tensor.shape_count)};
      for (int kind : contract.level_kinds) {
        if (kind < static_cast<int>(scorch_native::LevelKind::Dense) ||
            kind > static_cast<int>(scorch_native::LevelKind::Coordinate))
          invalid("input " + contract.name + " level kind " + std::to_string(kind));
      }
      inputs_.push_back(std::move(contract));
    }

    if (in.extra_count < 0 || in.extra_count > kMaxKernelArguments) invalid("extra count");
    if (in.extra_count > 0) {
      if (in.extra_names == nullptr) invalid("extra names");
      if (!known_dtype(in.extra_dtype)) invalid("extra dtype");
      extra_dtype_ = scalar_type_of(in.extra_dtype);
      for (int32_t e = 0; e < in.extra_count; ++e) {
        if (in.extra_names[e] == nullptr) invalid("extra name " + std::to_string(e));
        extra_names_.emplace_back(in.extra_names[e]);
      }
    }

    if (in.extent_binding_count < 0 || in.extent_binding_count % 3 != 0)
      invalid("index-extent binding count");
    if (in.extent_binding_count > 0) {
      if (in.extent_argument_count != in.input_count + 1)
        invalid("index-extent argument count");
      if (in.extent_argument_names == nullptr || in.extent_index_names == nullptr ||
          in.extent_bindings == nullptr || in.extent_index_count <= 0)
        invalid("index-extent tables");
      for (int32_t a = 0; a < in.extent_argument_count; ++a) {
        if (in.extent_argument_names[a] == nullptr) invalid("index-extent argument name");
      }
      for (int32_t x = 0; x < in.extent_index_count; ++x) {
        if (in.extent_index_names[x] == nullptr) invalid("index-extent index name");
      }
    }
  }

  std::string path_;
  void* handle_ = nullptr;
  const ScorchKernelInterface* interface_ = nullptr;
  ScorchKernelEntry entry_ = nullptr;
  std::string op_;
  std::vector<int> result_level_types_;
  std::vector<int> result_level_kinds_;
  std::vector<int64_t> result_shape_;
  std::vector<InputContract> inputs_;
  std::vector<std::string> extra_names_;
  torch::ScalarType extra_dtype_ = torch::kFloat32;
  torch::ScalarType result_dtype_ = torch::kFloat32;

 public:
  // The result's values as the caller receives them: the kernel's array, or, for a float16 or
  // bfloat16 result the kernel computed in float, that array rounded once to the nearest
  // float16 or bfloat16 value (torch's conversion: ties to even).
  at::Tensor result_values(const at::Tensor& values) const {
    if (values.scalar_type() == result_dtype_) return values;
    const bool computed_in_float =
        (result_dtype_ == torch::kFloat16 || result_dtype_ == torch::kBFloat16) &&
        values.scalar_type() == torch::kFloat32;
    if (!computed_in_float) {
      throw std::logic_error(op_ + ": a generated kernel returned values of dtype " +
                             std::string(c10::toString(values.scalar_type())) +
                             " for a result of dtype " +
                             std::string(c10::toString(result_dtype_)));
    }
    return values.to(result_dtype_);
  }
};

int32_t assign_result(void* context, const int64_t* level_arrays, int64_t values) noexcept {
  auto* state = static_cast<CallState*>(context);
  try {
    if (state->assigned) throw std::logic_error("a generated kernel assigned its result twice");
    state->level_arrays.assign(level_arrays, level_arrays + state->level_arrays.size());
    state->values = values;
    state->assigned = true;
    return 0;
  } catch (...) {
    state->pending = std::current_exception();
    return -1;
  }
}

void report_failure(void* context, int32_t kind, const char* message) noexcept {
  auto* state = static_cast<CallState*>(context);
  try {
    state->failure = kind;
    state->message = message != nullptr ? message : "";
  } catch (...) {
    state->failure = kind;  // the message could not be copied; the kind still decides
  }
}

template <typename T>
T argument(const py::args& args, size_t position, const char* op, const std::string& name) {
  try {
    return args[position].cast<T>();
  } catch (const py::cast_error&) {
    throw py::type_error(std::string(op) + "(): argument " + std::to_string(position) + " (" +
                         name + ") has an incompatible type " +
                         std::string(py::str(py::type::of(args[position]))));
  }
}

// Raise what the kernel threw, as the kernel threw it.
[[noreturn]] void raise_failure(const CallState& state, const std::string& op) {
  switch (state.failure) {
    case SCORCH_KERNEL_FAILED_CALLBACK:
      if (state.pending) std::rethrow_exception(state.pending);
      throw std::runtime_error(op + ": a generated kernel reported a failed callback that "
                               "recorded no error");
    case SCORCH_KERNEL_FAILED_CHECK:
      TORCH_CHECK(false, state.message);
      break;
    case SCORCH_KERNEL_FAILED_OUT_OF_RANGE:
      throw std::out_of_range(state.message);
    case SCORCH_KERNEL_FAILED_INVALID_ARGUMENT:
      throw std::invalid_argument(state.message);
    case SCORCH_KERNEL_FAILED_LENGTH_ERROR:
      throw std::length_error(state.message);
    case SCORCH_KERNEL_FAILED_BAD_ALLOC:
      throw std::bad_alloc();
    case SCORCH_KERNEL_FAILED_EXCEPTION:
      throw std::runtime_error(state.message);
    default:
      break;
  }
  throw std::runtime_error(op + ": a generated kernel threw an exception that is not a "
                           "std::exception");
}

py::object GeneratedKernel::evaluate(const py::args& args) const {
  const char* op = op_.c_str();
  const size_t expected = 1 + 3 * inputs_.size() + extra_names_.size();
  if (args.size() != expected) {
    throw py::type_error(op_ + "() takes " + std::to_string(expected) + " arguments (" +
                         std::to_string(args.size()) + " given)");
  }

  // The arguments, converted as the extension module's signature converted them.
  size_t position = 0;
  const auto result_shape =
      argument<std::vector<int64_t>>(args, position++, op, "result_shape");
  std::vector<std::vector<int64_t>> shapes(inputs_.size());
  std::vector<std::vector<std::vector<at::Tensor>>> mode_indices(inputs_.size());
  std::vector<at::Tensor> values(inputs_.size());
  for (size_t i = 0; i < inputs_.size(); ++i) {
    const std::string& name = inputs_[i].name;
    shapes[i] = argument<std::vector<int64_t>>(args, position++, op, name + "_shape");
    mode_indices[i] = argument<std::vector<std::vector<at::Tensor>>>(args, position++, op,
                                                                     name + "_mode_indices");
    values[i] = argument<at::Tensor>(args, position++, op, name + "_values");
  }
  std::vector<at::Tensor> extras(extra_names_.size());
  for (size_t e = 0; e < extra_names_.size(); ++e) {
    extras[e] = argument<at::Tensor>(args, position++, op, extra_names_[e]);
  }
  return evaluate_parts(result_shape, shapes, mode_indices, values, extras);
}

py::object GeneratedKernel::evaluate_parts(const Shape& result_shape,
                                           const std::vector<Shape>& shapes,
                                           std::vector<ModeIndices>& mode_indices,
                                           std::vector<at::Tensor>& values,
                                           const std::vector<at::Tensor>& extras) const {
  const char* op = op_.c_str();
  if (shapes.size() != inputs_.size() || extras.size() != extra_names_.size())
    throw py::type_error(op_ + "(): wrong number of kernel inputs");

  // The entry validation, in the order the kernel ran it. A validator may replace an index
  // array with its narrowed int32 copy (mode_indices is passed by reference), and the
  // pointers below are read after it, from what it left.
  scorch_native::validate_jit_result_shape(result_shape, result_shape_, result_level_kinds_,
                                           op);
  for (size_t i = 0; i < inputs_.size(); ++i) {
    const InputContract& input = inputs_[i];
    scorch_native::validate_jit_tensor(op, input.name.c_str(), shapes[i], mode_indices[i],
                                       values[i], input.dtype, input.level_kinds,
                                       input.mode_order, input.shape);
  }
  for (size_t e = 0; e < extras.size(); ++e) {
    scorch_native::validate_jit_extra_tensor(extras[e], extra_dtype_, op,
                                             extra_names_[e].c_str(), result_shape);
  }
  if (interface_->extent_binding_count > 0) {
    std::vector<const std::vector<int64_t>*> table;
    table.reserve(inputs_.size() + 1);
    table.push_back(&result_shape);
    for (const auto& shape : shapes) table.push_back(&shape);
    scorch_native::validate_jit_index_extent_table(
        op, table.data(), table.size(), interface_->extent_argument_names,
        static_cast<size_t>(interface_->extent_argument_count),
        interface_->extent_index_names, static_cast<size_t>(interface_->extent_index_count),
        interface_->extent_bindings, static_cast<size_t>(interface_->extent_binding_count));
  }

  // Pointers and lengths. Index arrays are int32 after validation; data_ptr<int32_t>() checks
  // that once more, as the kernel's own data_ptr<int>() did.
  size_t level_count = 0;
  for (const InputContract& input : inputs_) level_count += 2 * input.level_kinds.size();
  std::vector<ScorchKernelArray> level_arrays(level_count, ScorchKernelArray{nullptr, 0});
  std::vector<ScorchKernelOperand> operands(inputs_.size());
  size_t next = 0;
  for (size_t i = 0; i < inputs_.size(); ++i) {
    const InputContract& input = inputs_[i];
    ScorchKernelArray* levels = level_arrays.data() + next;
    for (size_t level = 0; level < input.level_kinds.size(); ++level) {
      const int kind = input.level_kinds[level];
      const size_t slots =
          kind == static_cast<int>(scorch_native::LevelKind::Compressed)  ? 2
          : kind == static_cast<int>(scorch_native::LevelKind::Coordinate) ? 1
                                                                            : 0;
      for (size_t slot = 0; slot < slots; ++slot) {
        at::Tensor& array = mode_indices[i][level][slot];
        levels[2 * level + slot] = ScorchKernelArray{array.data_ptr<int32_t>(), array.numel()};
      }
    }
    operands[i] = ScorchKernelOperand{shapes[i].data(), levels,
                                      ScorchKernelArray{values[i].data_ptr(), values[i].numel()}};
    next += 2 * input.level_kinds.size();
  }
  std::vector<ScorchKernelArray> extra_arrays(extras.size());
  for (size_t e = 0; e < extras.size(); ++e) {
    extra_arrays[e] = ScorchKernelArray{extras[e].data_ptr(), extras[e].numel()};
  }

  CallState state;
  state.level_arrays.assign(2 * result_level_types_.size(), -1);
  const ScorchKernelRuntime runtime{&state, scorch_thread_ceiling(), &allocate_array,
                                    &adopt_array, &assign_result, &report_failure};
  const ScorchKernelCall call{result_shape.data(), operands.data(), extra_arrays.data(),
                              &runtime};
  // With the GIL held, as the extension module's evaluate() ran. Timed, when a timing context
  // is open on this thread, from here: after the arguments are converted and validated.
  int32_t status;
  {
    scorch_timing::KernelScope timed(scorch_timing::Kind::Generated, op_.c_str(), path_.c_str());
    status = entry_(&call);
    if (status != 0 || state.failure != 0) timed.discard();
  }
  if (status != 0 || state.failure != 0) raise_failure(state, op_);
  if (state.pending) std::rethrow_exception(state.pending);
  if (!state.assigned) {
    throw std::logic_error(op_ + ": a generated kernel returned without its result");
  }

  // The result struct, laid out as the kernel's interface says.
  const int64_t array_count = static_cast<int64_t>(state.arrays.size());
  auto array_at = [&](int64_t id) -> const at::Tensor& {
    if (id < 0 || id >= array_count) {
      throw std::logic_error(op_ + ": a generated kernel assigned an array it does not have");
    }
    return state.arrays[static_cast<size_t>(id)];
  };
  Tensor result;
  result.storage.index.mode_indices.resize(result_level_types_.size());
  for (size_t level = 0; level < result_level_types_.size(); ++level) {
    const int type = result_level_types_[level];
    const size_t slots = type == SCORCH_KERNEL_COMPRESSED ? 2 : type == SCORCH_KERNEL_COORDINATE ? 1 : 0;
    for (size_t slot = 0; slot < 2; ++slot) {
      const int64_t id = state.level_arrays[2 * level + slot];
      if (slot < slots) {
        result.storage.index.mode_indices[level].push_back(array_at(id));
      } else if (id != -1) {
        throw std::logic_error(op_ + ": a generated kernel assigned an array to a slot its "
                               "result level does not have");
      }
    }
  }
  result.storage.value = result_values(array_at(state.values));
  return py::cast(std::move(result));
}

// An einsum dispatch key fixes all physical shapes when no operand or result
// moves. A different set of entries, even with the same layout, needs the same
// validation as evaluate(). Keep only the shapes and the kernel across calls.
struct GeneratedCallPlan {
  std::shared_ptr<GeneratedKernel> kernel;
  Shape result_shape;
  std::vector<Shape> shapes;
  py::type tensor_type;
  int64_t served = 0;

  py::object run(const py::tuple& tensors) {
    if (!kernel || tensors.size() != shapes.size()) return py::none();
    std::vector<ModeIndices> indices(tensors.size());
    std::vector<at::Tensor> values(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
      py::handle tensor = tensors[i];
      if (!py::type::of(tensor).is(tensor_type)) return py::none();
      // Also guard direct calls to run(). A reshaped dense operand may have
      // the same number of values, so buffer validation alone cannot tell.
      py::tuple shape = tensor.attr("shape");
      if (shape.size() != shapes[i].size()) return py::none();
      for (size_t j = 0; j < shape.size(); ++j) {
        if (shape[j].cast<int64_t>() != shapes[i][j]) return py::none();
      }
      // Equivalent to STensor._native_mode_indices() and _raw_values on the
      // exact class. Reading the indices first canonicalizes unordered rows.
      py::object storage = tensor.attr("_storage");
      try {
        indices[i] = storage.attr("_mode_indices").cast<ModeIndices>();
        values[i] = storage.attr("_value").cast<at::Tensor>();
      } catch (const py::cast_error&) {
        // Let evaluate() identify the offending argument on malformed storage.
        return py::none();
      }
    }
    auto result = kernel->evaluate_parts(result_shape, shapes, indices, values, {});
    ++served;
    return result;
  }
};

}  // namespace

namespace scorch {

void bind_generated_kernels(py::module_& m) {
  m.attr("generated_kernel_abi_version") = SCORCH_KERNEL_ABI_VERSION;
  py::class_<GeneratedKernel, std::shared_ptr<GeneratedKernel>>(m, "GeneratedKernel")
      .def("evaluate",
           torch::wrap_pybind_function([](const GeneratedKernel& kernel, const py::args& args) {
             return kernel.evaluate(args);
           }),
           "Call the kernel: result_shape, then each input's shape, mode_indices and values, "
           "then each post-op tensor's values")
      .def_property_readonly("path", &GeneratedKernel::path)
      .def_property_readonly("function_name", &GeneratedKernel::function_name);
  py::class_<GeneratedCallPlan>(m, "_GeneratedCallPlan")
      .def(py::init<std::shared_ptr<GeneratedKernel>, Shape, std::vector<Shape>, py::type>())
      .def("run", torch::wrap_pybind_function(
                      [](GeneratedCallPlan& plan, const py::tuple& tensors) {
                        return plan.run(tensors);
                      }))
      .def_readonly("served", &GeneratedCallPlan::served);
  m.def("load_generated_kernel",
        [](const std::string& path,
           const std::optional<std::vector<std::string>>& functions) {
          return std::make_shared<GeneratedKernel>(path, functions);
        },
        "Load a generated kernel library (kernel_abi.h) and check its interface, and that "
        "it names one of `functions` when they are given; a refused library is closed",
        py::arg("path"), py::arg("functions") = py::none());
}

}  // namespace scorch
