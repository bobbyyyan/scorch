// The C interface between scorch_ops and a generated kernel library.
//
// A generated kernel is compiled into a shared library of its own, without torch, pybind11
// or Python: including torch/extension.h costs a kernel about 26 s of its 32 s compile on
// x86 with gcc 13 at -O3, and a kernel over raw pointers compiles in about half a second.
// scorch_ops, which is built once with torch, does everything a kernel did with torch: it
// converts the Python arguments, runs the entry validation (native_abi.h) with the constants
// the kernel exports here, passes pointers and lengths, allocates or adopts the result arrays
// as torch tensors, and returns the result to Python.
//
// Only C types cross this interface, and no C++ exception does: the entry point is noexcept
// and reports a failure through ScorchKernelRuntime::fail.
//
// Change SCORCH_KERNEL_ABI_VERSION whenever a struct below changes. scorch_ops refuses a
// kernel library built for another version; the version is part of every kernel's source,
// so a changed version also gives every kernel a new build directory.
#ifndef SCORCH_KERNEL_ABI_H
#define SCORCH_KERNEL_ABI_H

#include <stdint.h>

// A macro of any of these names, from the compiler's command line or code before this
// header, would replace it in the declarations below and not in the uses that undefine
// it (kernel_runtime.h, generated code): each is undefined as a macro for this file's
// length and restored after it, so the declarations have the names their uses spell.
#pragma push_macro("ScorchKernelArray")
#undef ScorchKernelArray
#pragma push_macro("ScorchKernelCall")
#undef ScorchKernelCall
#pragma push_macro("ScorchKernelDtype")
#undef ScorchKernelDtype
#pragma push_macro("ScorchKernelEntry")
#undef ScorchKernelEntry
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

#ifdef __cplusplus
extern "C" {
#endif

#define SCORCH_KERNEL_ABI_VERSION 2

// Element types of input values, post-op values and result arrays.
enum ScorchKernelDtype {
  SCORCH_KERNEL_FLOAT32 = 1,
  SCORCH_KERNEL_FLOAT64 = 2,
  SCORCH_KERNEL_INT32 = 3,
  SCORCH_KERNEL_INT64 = 4,
  SCORCH_KERNEL_INT8 = 5,
  SCORCH_KERNEL_UINT8 = 6,
  // A kernel reads float16 and bfloat16 values through scorch_float16 and scorch_bfloat16
  // (kernel_support.h) and computes with them in float.
  SCORCH_KERNEL_FLOAT16 = 7,
  SCORCH_KERNEL_BFLOAT16 = 8,
  // scorch_complex64 and scorch_complex128 (kernel_support.h), laid out as torch's complex values.
  SCORCH_KERNEL_COMPLEX64 = 9,
  SCORCH_KERNEL_COMPLEX128 = 10,
};

// Storage level types, for the slots of a level's arrays.
enum ScorchKernelLevelType {
  SCORCH_KERNEL_DENSE = 0,       // no arrays
  SCORCH_KERNEL_COMPRESSED = 1,  // slot 0 positions, slot 1 coordinates
  SCORCH_KERNEL_COORDINATE = 2,  // slot 0 coordinates
};

// The kinds of failure a kernel reports; scorch_ops raises the matching C++ exception, so
// Python sees the type and message an in-kernel throw gave before.
enum ScorchKernelFailure {
  SCORCH_KERNEL_FAILED_CHECK = 1,          // a refusal: TORCH_CHECK(false, message)
  SCORCH_KERNEL_FAILED_OUT_OF_RANGE = 2,   // std::out_of_range
  SCORCH_KERNEL_FAILED_INVALID_ARGUMENT = 3,  // std::invalid_argument
  SCORCH_KERNEL_FAILED_LENGTH_ERROR = 4,   // std::length_error
  SCORCH_KERNEL_FAILED_BAD_ALLOC = 5,      // std::bad_alloc
  SCORCH_KERNEL_FAILED_EXCEPTION = 6,      // any other std::exception: std::runtime_error
  SCORCH_KERNEL_FAILED_UNKNOWN = 7,        // a throw of a non-std::exception type
  SCORCH_KERNEL_FAILED_CALLBACK = 8,       // a callback failed; scorch_ops kept its exception
};

// One input tensor as the kernel was compiled for it: the constants the entry validation
// (scorch_native::validate_jit_tensor) is called with.
typedef struct ScorchKernelTensorInterface {
  const char* name;            // the argument's name in messages ("A")
  int32_t dtype;               // ScorchKernelDtype of its values
  int32_t rank;                // storage levels
  const int32_t* level_kinds;  // rank entries: scorch_native::LevelKind codes
  const int32_t* mode_order;   // rank entries
  int32_t shape_count;         // rank when the extents are compiled in, else 0
  const int64_t* shape;        // shape_count entries
} ScorchKernelTensorInterface;

// Everything scorch_ops needs to call one kernel: what it validates, and the layout of the
// call and of the result.
typedef struct ScorchKernelInterface {
  int32_t abi_version;          // SCORCH_KERNEL_ABI_VERSION
  const char* function_name;    // the operation's name in messages ("evaluate")

  // The dtype of the result's values (ScorchKernelDtype). A kernel whose result is float16
  // or bfloat16 computes and returns its values in float; scorch_ops rounds them to
  // result_dtype once, after the call. Every other kernel returns values of result_dtype.
  int32_t result_dtype;

  int32_t result_rank;
  const int32_t* result_level_types;     // result_rank entries: ScorchKernelLevelType
  const int32_t* result_level_kinds;     // result_rank entries: validator codes
  int32_t result_shape_count;            // result_rank when compiled in, else 0
  const int64_t* result_shape;

  int32_t input_count;
  const ScorchKernelTensorInterface* inputs;

  // Post-op tensors: flat values read at the result's cells.
  int32_t extra_count;
  const char* const* extra_names;  // as messages name them ("bias_values")
  int32_t extra_dtype;             // ScorchKernelDtype, when extra_count > 0

  // The index-extent check (scorch_native::validate_jit_index_extents), when
  // extent_binding_count > 0: argument 0 is the result, argument k the k-th input.
  int32_t extent_argument_count;
  const char* const* extent_argument_names;
  int32_t extent_index_count;
  const char* const* extent_index_names;
  int32_t extent_binding_count;     // entries of extent_bindings: (index, argument, level)
  const int32_t* extent_bindings;   // triples
} ScorchKernelInterface;

// One array: a pointer and its element count.
typedef struct ScorchKernelArray {
  void* data;
  int64_t length;
} ScorchKernelArray;

// One validated input.
typedef struct ScorchKernelOperand {
  const int64_t* shape;            // rank entries, in storage-level order
  const ScorchKernelArray* levels;  // 2 * rank entries: level l's slots at 2l and 2l + 1
  ScorchKernelArray values;
} ScorchKernelOperand;

typedef struct ScorchKernelRuntime {
  void* context;
  // The most workers a team the kernel launches may have (scorch_policy.h).
  int32_t thread_ceiling;
  // A new result array of `count` elements, uninitialized, from torch's CPU allocator. Returns
  // its id (>= 0) and stores its first element's address in *data; -1 on failure.
  int64_t (*allocate)(void* context, int32_t dtype, int64_t count, void** data);
  // A result array made of a buffer the kernel allocated. The array owns `owner` from this
  // call on, failure included: `release(owner)` runs when the array is freed, or before a
  // failed call returns. Returns its id (>= 0), or -1 on failure.
  int64_t (*adopt)(void* context, int32_t dtype, void* data, int64_t count, void* owner,
                   void (*release)(void* owner));
  // The result: per level, the ids of its arrays (2 * rank entries, -1 for an unused slot),
  // and the id of its values. Returns 0, or -1 on failure.
  int32_t (*assign)(void* context, const int64_t* level_arrays, int64_t values);
  // Report the failure that ends the call. Called at most once per call.
  void (*fail)(void* context, int32_t kind, const char* message);
} ScorchKernelRuntime;

typedef struct ScorchKernelCall {
  const int64_t* result_shape;  // result_rank entries
  const ScorchKernelOperand* inputs;
  const ScorchKernelArray* extras;
  const ScorchKernelRuntime* runtime;
} ScorchKernelCall;

// The two symbols a kernel library exports.
#define SCORCH_KERNEL_INTERFACE_SYMBOL "scorch_kernel_interface"
#define SCORCH_KERNEL_ENTRY_SYMBOL "scorch_kernel_run"
// Returns 0, or 1 after reporting through runtime->fail.
typedef int32_t (*ScorchKernelEntry)(const ScorchKernelCall* call);

#ifdef __cplusplus
}  // extern "C"
#endif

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
#pragma pop_macro("ScorchKernelEntry")
#pragma pop_macro("ScorchKernelDtype")
#pragma pop_macro("ScorchKernelCall")
#pragma pop_macro("ScorchKernelArray")

#endif  // SCORCH_KERNEL_ABI_H
