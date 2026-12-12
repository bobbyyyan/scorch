#pragma once

// A blocked STensor's arithmetic operators in C: S + T, S - T, S * T, S * D, D * S, S * c,
// c * S, S / c and -S, for STensors S and T stored in one of PyTorch's block layouts, a strided
// torch tensor D and a Python float or int c.
//
// Through the Python methods, these calls spent their time around the kernel, not in it. On an
// Apple M5, S + T for two 512 x 512 BSR STensors with 4 x 4 blocks, 1% of them stored, took
// 13 us, of which the kernel call, binding included, was under 3; S * D took 10 us. torch adds
// the two dense matrices in 5.3 us on an Intel i9-14900K. So STensor's methods for these
// operators are the method descriptors made here (ops.py installs them), each of which makes
// the call the Python method it replaces makes -- the same scorch_blocked kernel given the same
// arrays, and a result object of the same contents -- when the call is one of those below, and
// hands every other call, arguments untouched, to that Python method.
//
// A call is served when the STensors are exactly STensor and carry a current kernel reading
// (blocked.kernel_arrays' tuple on the storage, which scorch.matmul's C entry reads too);
// scorch_blocked is loaded; nothing asks for a gradient; and the result may keep the first
// STensor's metadata as STensor._kernel_result keeps it (requires_grad False, the dtype its
// values'). Then:
//   S + T, S - T, S * T  two STensors of one shape, block size, storage (BSR or BSC), value
//                        dtype and compressed-array dtype: elementwise.add, sub and mul's
//                        blocked_kernel route (block_sum, block_elementwise_product);
//   S * D, D * S         D exactly torch.Tensor, strided, on the CPU, of S's value dtype, of
//                        rank 1 or 2, broadcasting to S's shape: the route's block_sample, outside
//                        any functorch transform;
//   S * c, c * S, S / c, -S  c a float, or an int a double holds exactly: the value maps
//                        (elementwise._blocked_value_map). A tensor with a kernel reading has no
//                        padding (its shape is whole blocks), so the map needs no mask.
// A sum or product whose index arrays are out of order in a segment, for which the kernel
// returns nothing, goes to the Python method, which computes it by the unblocked route. While
// kernel results are validated (storage._VALIDATE_KERNEL_RESULTS, on in the test suite), a
// result's arrays get the same Python check here as there.
//
// The Python methods stay the reference: tests compare each result with theirs, field by field.

#include "planned_matmul.h"

#include <atomic>
#include <string>
#include <vector>

namespace scorch_native {

enum BlockedOperatorKind : int {
  kBlockedAdd = 0,
  kBlockedSub,
  kBlockedMul,
  kBlockedRmul,
  kBlockedTruediv,
  kBlockedNeg,
  kBlockedOperatorCount
};

inline constexpr const char* kBlockedOperatorNames[kBlockedOperatorCount] = {
    "__add__", "__sub__", "__mul__", "__rmul__", "__truediv__", "__neg__"};

struct BlockedOperators {
  PyObject* python[kBlockedOperatorCount] = {};  // the Python method each one replaces
  PyObject* stensor_type = nullptr;              // scorch.STensor, compared by identity
  PyTypeObject* storage_type = nullptr;          // storage.SparseStorage
  PyObject* enabled = nullptr;     // ops._BLOCKED_OPERATORS_ENABLED: served only while [True]
  // storage._VALIDATE_KERNEL_RESULTS, and the function SparseStorage._kernel_result calls on
  // a result's arrays while it holds a true value (storage._validate_index_storage).
  PyObject* validating = nullptr;
  PyObject* validate = nullptr;
  PyObject* checked_attr = nullptr;  // interned "_checked", the storage's validation stamp
  PyObject* dtype_attr = nullptr;    // interned "dtype"
  PyObject* empty_tuple = nullptr;
  // Calls served, for tests.
  std::atomic<int64_t> served{0};
};

// Never destroyed: the method descriptors that point here can outlive any static destructor.
inline BlockedOperators& blocked_operators_state() {
  static BlockedOperators* state = new BlockedOperators();
  return *state;
}

// Whether the operators may serve a call at all.
inline bool blocked_operators_ready(const PlannedMatmul& s, const BlockedOperators& o) {
  return s.blocked_combine != nullptr && o.enabled != nullptr &&
         PyList_GET_SIZE(o.enabled) >= 1 && PyList_GET_ITEM(o.enabled, 0) == Py_True &&
         PyList_GET_SIZE(o.validating) >= 1;
}

// A Python float, or an int that a double holds exactly, as the value maps take a number
// (elementwise._blocked_value_map); false for anything else, bool included.
inline bool blocked_operator_number(PyObject* x, double& c) {
  if (PyFloat_CheckExact(x)) {
    c = PyFloat_AS_DOUBLE(x);
    return true;
  }
  if (!PyLong_CheckExact(x)) return false;
  int overflow = 0;
  const long long v = PyLong_AsLongLongAndOverflow(x, &overflow);
  if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
    PyErr_Clear();
    return false;
  }
  constexpr long long kExact = 1LL << 53;
  if (v > kExact || v < -kExact) return false;
  c = static_cast<double>(v);
  return true;
}

// The metadata fields an operand is served by: whether requires_grad is exactly False, and
// whether dtype is that of `values`. False, no error set, when either cannot be read.
inline bool blocked_operator_flags(const PlannedMatmul& s, const BlockedOperators& o,
                                   PyObject* metadata, const at::Tensor& values,
                                   bool& no_grad, bool& same_dtype) {
  PyObject* flag = PyObject_GetAttr(metadata, s.requires_grad_attr);
  if (flag == nullptr) {
    PyErr_Clear();
    return false;
  }
  no_grad = flag == Py_False;
  Py_DECREF(flag);
  PyObject* dtype = PyObject_GetAttr(metadata, o.dtype_attr);
  if (dtype == nullptr) {
    PyErr_Clear();
    return false;
  }
  same_dtype = dtype == reinterpret_cast<PyObject*>(torch::getTHPDtype(values.scalar_type()));
  Py_DECREF(dtype);
  return true;
}

// An STensor's metadata (a new reference), from its instance dict as _kernel_result reads it;
// a null object, no error set, when there is none.
inline py::object blocked_operator_metadata(const PlannedMatmul& s, PyObject* x) {
  PyObject* dict = PyObject_GenericGetDict(x, nullptr);
  if (dict == nullptr) {
    PyErr_Clear();
    return py::object();
  }
  PyObject* metadata = PyDict_GetItemWithError(dict, s.metadata_attr);  // borrowed
  py::object held = py::reinterpret_borrow<py::object>(metadata);
  Py_DECREF(dict);
  if (!held) PyErr_Clear();
  return held;
}

// The operand a result is built on: its reading, and what the result keeps of it. The
// references are held, not borrowed: building the result allocates Python objects, and a
// collection that runs then can run any finalizer.
struct BlockedOperatorSource {
  BlockedOperand op;
  py::object reading;   // the storage's kernel reading
  py::object storage;   // the storage
  py::object metadata;  // the STensor's metadata, which the result shares
  py::object checked;   // the storage's validation stamp: None, or (arrays, values)
};

// Reads the STensor `x` as the operand a result is built on; false, no error set, when an
// operator does not serve it.
inline bool blocked_operator_source(const PlannedMatmul& s, const BlockedOperators& o,
                                    PyObject* x, BlockedOperatorSource& src) {
  if (reinterpret_cast<PyObject*>(Py_TYPE(x)) != o.stensor_type) return false;
  if (!planned_matmul_blocked_stensor(s, x, src.op)) return false;
  src.reading = py::reinterpret_borrow<py::object>(src.op.reading);
  src.storage = py::reinterpret_borrow<py::object>(src.op.storage);
  src.metadata = blocked_operator_metadata(s, x);
  if (!src.metadata) return false;
  bool no_grad = false, same_dtype = false;
  if (!blocked_operator_flags(s, o, src.metadata.ptr(), src.op.values, no_grad, same_dtype) ||
      !no_grad || !same_dtype)
    return false;
  // mode_indices: a tuple of levels whose level 1 holds the compressed level's two arrays
  // (_blocked_result reads them there).
  PyObject* modes = PyTuple_GET_ITEM(src.reading.ptr(), 1);
  if (!PyTuple_CheckExact(modes) || PyTuple_GET_SIZE(modes) < 2) return false;
  PyObject* level = PyTuple_GET_ITEM(modes, 1);
  if (!PyTuple_CheckExact(level) || PyTuple_GET_SIZE(level) != 2 ||
      !THPVariable_Check(PyTuple_GET_ITEM(level, 0)) ||
      !THPVariable_Check(PyTuple_GET_ITEM(level, 1)))
    return false;
  // getattr(storage, "_checked", None), the slot SparseStorage._kernel_result reads: a stamp
  // the result's is built from must be (arrays, values) with a tuple of arrays, and then every
  // level a tuple, which the stamp's entries are zipped over. Anything else is the Python
  // method's to meet.
  PyObject* checked = PyObject_GetAttr(src.op.storage, o.checked_attr);
  if (checked == nullptr) {
    const bool unset = PyErr_ExceptionMatches(PyExc_AttributeError);
    PyErr_Clear();
    if (!unset) return false;
    checked = Py_NewRef(Py_None);
  }
  src.checked = py::reinterpret_steal<py::object>(checked);
  if (checked == Py_None) return true;
  if (!PyTuple_CheckExact(checked) || PyTuple_GET_SIZE(checked) != 2 ||
      !PyTuple_CheckExact(PyTuple_GET_ITEM(checked, 0)))
    return false;
  for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(modes); ++k)
    if (!PyTuple_CheckExact(PyTuple_GET_ITEM(modes, k))) return false;
  return true;
}

// The second STensor of a sum or product: its reading, when an operator serves it with `a`
// (_blocked_kernel_sum and _blocked_kernel_mul's conditions: one shape, storage, block size,
// value dtype and compressed-array dtype; its dtype its values'; no gradient asked of it).
inline bool blocked_operator_second(const PlannedMatmul& s, const BlockedOperators& o,
                                    PyObject* x, const BlockedOperand& a, BlockedOperand& b) {
  if (reinterpret_cast<PyObject*>(Py_TYPE(x)) != o.stensor_type) return false;
  if (!planned_matmul_blocked_stensor(s, x, b)) return false;
  if (a.rows != b.rows || a.cols != b.cols || a.by_columns != b.by_columns || a.br != b.br ||
      a.bc != b.bc || a.values.scalar_type() != b.values.scalar_type() ||
      a.compressed.scalar_type() != b.compressed.scalar_type())
    return false;
  py::object metadata = blocked_operator_metadata(s, x);
  if (!metadata) return false;
  bool no_grad = false, same_dtype = false;
  if (!blocked_operator_flags(s, o, metadata.ptr(), b.values, no_grad, same_dtype) ||
      !same_dtype)
    return false;
  return no_grad || !at::GradMode::is_enabled();
}

inline scorch_blocked_abi::BlockArrays blocked_operator_arrays(const BlockedOperand& op) {
  return {&op.compressed, &op.indices, &op.values, op.br, op.bc, op.column_inner};
}

// (data_ptr, version, numel) of one tensor, as storage._validation_stamp records it
// (storage.tensor_version: 0 for an inference tensor).
inline PyObject* blocked_operator_tensor_stamp(const at::Tensor& t) {
  PyObject* pointer = PyLong_FromVoidPtr(t.data_ptr());
  if (pointer == nullptr) return nullptr;
  const long long version = t.is_inference() ? 0 : static_cast<long long>(t._version());
  return Py_BuildValue("(NLL)", pointer, version, static_cast<long long>(t.numel()));
}

// The arrays' part of the stamp of a result whose mode_indices `modes` are not the source's,
// as SparseStorage._kernel_result zips them: for each array, in level order, the source's
// entry when the array is the source's, else the array's own (data_ptr, version, numel).
inline PyObject* blocked_operator_arrays_stamp(PyObject* entries, PyObject* modes,
                                               PyObject* source_modes) {
  std::vector<PyObject*> fresh, kept;
  for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(modes); ++k) {
    PyObject* level = PyTuple_GET_ITEM(modes, k);
    for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(level); ++j)
      fresh.push_back(PyTuple_GET_ITEM(level, j));
  }
  for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(source_modes); ++k) {
    PyObject* level = PyTuple_GET_ITEM(source_modes, k);
    for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(level); ++j)
      kept.push_back(PyTuple_GET_ITEM(level, j));
  }
  const Py_ssize_t n =
      std::min<Py_ssize_t>(PyTuple_GET_SIZE(entries),
                           static_cast<Py_ssize_t>(std::min(fresh.size(), kept.size())));
  py::object stamp = py::reinterpret_steal<py::object>(PyTuple_New(n));
  if (!stamp) return nullptr;
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* entry;
    if (fresh[i] == kept[i]) {
      entry = Py_NewRef(PyTuple_GET_ITEM(entries, i));
    } else {
      if (!THPVariable_Check(fresh[i])) {
        PyErr_SetString(PyExc_TypeError, "a level array of the result is not a tensor");
        return nullptr;
      }
      entry = blocked_operator_tensor_stamp(THPVariable_Unpack(fresh[i]));
      if (entry == nullptr) return nullptr;
    }
    PyTuple_SET_ITEM(stamp.ptr(), i, entry);
  }
  return stamp.release().ptr();
}

// mode_indices for a result over the arrays `compressed` and `indices`: the source's own tuple
// when its level 1 holds those two arrays, else a copy with level 1 replaced by them, as
// _blocked_result makes it (it compares the objects; one tensor has one object). A new
// reference, or nullptr with an error set.
inline PyObject* blocked_operator_modes(PyObject* source_modes, const at::Tensor& compressed,
                                        const at::Tensor& indices) {
  PyObject* level = PyTuple_GET_ITEM(source_modes, 1);
  if (THPVariable_Unpack(PyTuple_GET_ITEM(level, 0)).unsafeGetTensorImpl() ==
          compressed.unsafeGetTensorImpl() &&
      THPVariable_Unpack(PyTuple_GET_ITEM(level, 1)).unsafeGetTensorImpl() ==
          indices.unsafeGetTensorImpl())
    return Py_NewRef(source_modes);
  py::object pair = py::reinterpret_steal<py::object>(PyTuple_New(2));
  if (!pair) return nullptr;
  PyObject* c = THPVariable_Wrap(compressed);
  if (c == nullptr) return nullptr;
  PyTuple_SET_ITEM(pair.ptr(), 0, c);
  PyObject* i = THPVariable_Wrap(indices);
  if (i == nullptr) return nullptr;
  PyTuple_SET_ITEM(pair.ptr(), 1, i);
  const Py_ssize_t n = PyTuple_GET_SIZE(source_modes);
  PyObject* modes = PyTuple_New(n);
  if (modes == nullptr) return nullptr;
  for (Py_ssize_t k = 0; k < n; ++k)
    PyTuple_SET_ITEM(modes, k,
                     k == 1 ? pair.release().ptr() : Py_NewRef(PyTuple_GET_ITEM(source_modes, k)));
  return modes;
}

// The STensor STensor._kernel_result builds on the source over `modes` (a new reference: the
// source's own mode_indices, or a new tuple whose level 1 the kernel made) and `values`, its
// storage carrying the reading blocked.carry_kernel_arrays gives it. A new reference, or
// nullptr with an error set.
inline PyObject* blocked_operator_result(const PlannedMatmul& s, const BlockedOperators& o,
                                         const BlockedOperatorSource& src, PyObject* modes_ref,
                                         at::Tensor values) {
  py::object modes = py::reinterpret_steal<py::object>(modes_ref);
  PyObject* reading = src.reading.ptr();
  PyObject* layout = PyTuple_GET_ITEM(reading, 0);
  PyObject* source_modes = PyTuple_GET_ITEM(reading, 1);
  py::object value = py::reinterpret_steal<py::object>(THPVariable_Wrap(std::move(values)));
  if (!value) return nullptr;
  // SparseStorage._kernel_result's check, made while the suite (or SCORCH_VALIDATE_KERNEL_RESULTS)
  // asks for it: a walk of the result's arrays that raises on a malformed one.
  const int validating = PyObject_IsTrue(PyList_GET_ITEM(o.validating, 0));
  if (validating < 0) return nullptr;
  if (validating) {
    PyObject* argv[3] = {layout, modes.ptr(), value.ptr()};
    PyObject* checked = PyObject_Vectorcall(o.validate, argv, 3, nullptr);
    if (checked == nullptr) return nullptr;
    Py_DECREF(checked);
  }
  py::object storage = py::reinterpret_steal<py::object>(
      PyBaseObject_Type.tp_new(o.storage_type, o.empty_tuple, nullptr));
  if (!storage) return nullptr;
  if (PyObject_GenericSetAttr(storage.ptr(), s.layout_attr, layout) < 0 ||
      PyObject_GenericSetAttr(storage.ptr(), s.mode_indices_attr, modes.ptr()) < 0 ||
      PyObject_GenericSetAttr(storage.ptr(), s.value_attr, value.ptr()) < 0)
    return nullptr;
  if (src.checked.ptr() != Py_None) {
    PyObject* entries = PyTuple_GET_ITEM(src.checked.ptr(), 0);
    py::object arrays = py::reinterpret_steal<py::object>(
        modes.ptr() == source_modes ? Py_NewRef(entries)
                                    : blocked_operator_arrays_stamp(entries, modes.ptr(),
                                                                    source_modes));
    if (!arrays) return nullptr;
    py::object own = py::reinterpret_steal<py::object>(
        blocked_operator_tensor_stamp(THPVariable_Unpack(value.ptr())));
    if (!own) return nullptr;
    py::object stamp =
        py::reinterpret_steal<py::object>(PyTuple_Pack(2, arrays.ptr(), own.ptr()));
    if (!stamp || PyObject_GenericSetAttr(storage.ptr(), o.checked_attr, stamp.ptr()) < 0)
      return nullptr;
  }
  py::object result = py::reinterpret_steal<py::object>(PyBaseObject_Type.tp_new(
      reinterpret_cast<PyTypeObject*>(o.stensor_type), o.empty_tuple, nullptr));
  if (!result) return nullptr;
  PyObject* dict = PyObject_GenericGetDict(result.ptr(), nullptr);
  if (dict == nullptr) return nullptr;
  const bool set = PyDict_SetItem(dict, s.metadata_attr, src.metadata.ptr()) == 0 &&
                   PyDict_SetItem(dict, s.storage_attr, storage.ptr()) == 0;
  Py_DECREF(dict);
  if (!set) return nullptr;
  // blocked.carry_kernel_arrays: the source's reading with the new values, and for arrays of
  // the result's own, those arrays, their count of blocks and a new empty order slot.
  py::object carried;
  if (modes.ptr() == source_modes) {
    carried = py::reinterpret_steal<py::object>(
        PyTuple_Pack(5, layout, source_modes, value.ptr(), PyTuple_GET_ITEM(reading, 3),
                     PyTuple_GET_ITEM(reading, 4)));
  } else {
    PyObject* level = PyTuple_GET_ITEM(modes.ptr(), 1);
    PyObject* source_form = PyTuple_GET_ITEM(reading, 3);
    py::object form = py::reinterpret_steal<py::object>(PyTuple_New(8));
    if (!form) return nullptr;
    PyObject* count = PyLong_FromLongLong(
        static_cast<long long>(THPVariable_Unpack(PyTuple_GET_ITEM(level, 1)).numel()));
    if (count == nullptr) return nullptr;
    PyTuple_SET_ITEM(form.ptr(), 0, Py_NewRef(PyTuple_GET_ITEM(level, 0)));
    PyTuple_SET_ITEM(form.ptr(), 1, Py_NewRef(PyTuple_GET_ITEM(level, 1)));
    PyTuple_SET_ITEM(form.ptr(), 2, count);
    for (Py_ssize_t k = 3; k < 8; ++k)
      PyTuple_SET_ITEM(form.ptr(), k, Py_NewRef(PyTuple_GET_ITEM(source_form, k)));
    py::object order = py::reinterpret_steal<py::object>(PyList_New(1));
    if (!order) return nullptr;
    PyList_SET_ITEM(order.ptr(), 0, Py_NewRef(Py_None));
    carried = py::reinterpret_steal<py::object>(
        PyTuple_Pack(5, layout, modes.ptr(), value.ptr(), form.ptr(), order.ptr()));
  }
  if (!carried ||
      PyObject_GenericSetAttr(storage.ptr(), s.blocked_kept_attr, carried.ptr()) < 0)
    return nullptr;
  return result.release().ptr();
}

// _blocked_result's values for (blocks, br, bc) values a kernel returned: storage order.
inline at::Tensor blocked_operator_flat(const at::Tensor& blocks) {
  if (blocks.is_contiguous()) return blocks.reshape(-1);
  return blocks.transpose(1, 2).reshape(-1);
}

// For tests (the kernel_calls fixture): the name of the Python function that would have made a
// kernel call, appended to scorch.matmul's record (planned_matmul.h, blocked_record) when one
// is set.
inline void blocked_operator_record(const PlannedMatmul& s, const char* name) {
  if (s.blocked_record == nullptr) return;
  PyObject* entry = PyUnicode_FromString(name);
  if (entry == nullptr || PyList_Append(s.blocked_record, entry) < 0) PyErr_Clear();
  Py_XDECREF(entry);
}

// The operators below return the result as a new reference, or nullptr with no error set for
// a call they do not serve, or nullptr with an error set when the kernel raised (as it would
// have under the Python method).

// x * c (op 0), x / c (op 1) or -x (op 2).
inline PyObject* blocked_operator_map(const PlannedMatmul& s, const BlockedOperators& o,
                                      PyObject* x, double c, int64_t op) {
  BlockedOperatorSource src;
  if (!blocked_operator_source(s, o, x, src)) return nullptr;
  at::Tensor values = s.blocked_value_map(src.op.values, c, op, (int64_t)scorch_thread_ceiling());
  blocked_operator_record(s, "scaled_values");
  PyObject* modes = Py_NewRef(PyTuple_GET_ITEM(src.reading.ptr(), 1));
  return blocked_operator_result(s, o, src, modes, std::move(values));
}

// a + beta * b (product false) or a * b (product true), for two STensors.
inline PyObject* blocked_operator_combine(const PlannedMatmul& s, const BlockedOperators& o,
                                          PyObject* a, PyObject* b, bool product, double beta) {
  if (reinterpret_cast<PyObject*>(Py_TYPE(b)) != o.stensor_type) return nullptr;
  BlockedOperatorSource src;
  if (!blocked_operator_source(s, o, a, src)) return nullptr;
  BlockedOperand second;
  if (!blocked_operator_second(s, o, b, src.op, second)) return nullptr;
  const BlockedOperand& first = src.op;
  const int64_t extent = first.by_columns ? first.rows / first.br : first.cols / first.bc;
  at::Tensor out[3];
  if (!s.blocked_combine(product, blocked_operator_arrays(first), blocked_operator_arrays(second),
                         1.0, beta, extent, (int64_t)scorch_thread_ceiling(), out))
    return nullptr;  // an index array out of order: the Python method's unblocked route
  blocked_operator_record(s, product ? "block_elementwise_product" : "block_sum");
  PyObject* modes = blocked_operator_modes(PyTuple_GET_ITEM(src.reading.ptr(), 1), out[0], out[1]);
  if (modes == nullptr) return nullptr;
  return blocked_operator_result(s, o, src, modes, blocked_operator_flat(out[2]));
}

// x * d (or d * x) for an STensor x and a strided torch tensor d.
inline PyObject* blocked_operator_sample(const PlannedMatmul& s, const BlockedOperators& o,
                                         PyObject* x, PyObject* d) {
  if (reinterpret_cast<PyObject*>(Py_TYPE(d)) != s.tensor_type || s.blocked_sample == nullptr)
    return nullptr;
  BlockedOperatorSource src;
  if (!blocked_operator_source(s, o, x, src)) return nullptr;
  const BlockedOperand& a = src.op;
  const at::Tensor& D = THPVariable_Unpack(d);
  if (D.layout() != c10::kStrided || !D.device().is_cpu() ||
      D.scalar_type() != a.values.scalar_type())
    return nullptr;
  // D must broadcast to a's shape and leave it as it is (elementwise._broadcast_shape).
  if (D.dim() == 2) {
    if ((D.size(0) != a.rows && D.size(0) != 1) || (D.size(1) != a.cols && D.size(1) != 1))
      return nullptr;
  } else if (D.dim() == 1) {
    if (D.size(0) != a.cols && D.size(0) != 1) return nullptr;
  } else {
    return nullptr;
  }
  if (planned_matmul_wants_grad(D) || at::functorch::functorchTLSAccessor()) return nullptr;
  at::Tensor blocks = s.blocked_sample(blocked_operator_arrays(a), a.rows, a.cols, a.by_columns,
                                       D.broadcast_to({a.rows, a.cols}),
                                       (int64_t)scorch_thread_ceiling());
  blocked_operator_record(s, "block_sample");
  PyObject* modes = blocked_operator_modes(PyTuple_GET_ITEM(src.reading.ptr(), 1), a.compressed,
                                           a.indices);
  if (modes == nullptr) return nullptr;
  return blocked_operator_result(s, o, src, modes, blocked_operator_flat(blocks));
}

inline PyObject* blocked_operator_serve(const PlannedMatmul& s, const BlockedOperators& o,
                                        int kind, PyObject* self, PyObject* other) {
  double c = 0.0;
  switch (kind) {
    case kBlockedNeg:
      return blocked_operator_map(s, o, self, 0.0, 2);
    case kBlockedTruediv:
      return blocked_operator_number(other, c) ? blocked_operator_map(s, o, self, c, 1) : nullptr;
    case kBlockedAdd:
      return blocked_operator_combine(s, o, self, other, false, 1.0);
    case kBlockedSub:
      return blocked_operator_combine(s, o, self, other, false, -1.0);
    case kBlockedMul:
    case kBlockedRmul:
      if (blocked_operator_number(other, c)) return blocked_operator_map(s, o, self, c, 0);
      // other * self with an STensor other is other's product: the Python method's to make.
      if (reinterpret_cast<PyObject*>(Py_TYPE(other)) == o.stensor_type)
        return kind == kBlockedMul ? blocked_operator_combine(s, o, self, other, true, 0.0)
                                   : nullptr;
      return blocked_operator_sample(s, o, self, other);
    default:
      return nullptr;
  }
}

// The Python method `kind` replaces, called with the call's own arguments.
inline PyObject* blocked_operator_python(const BlockedOperators& o, int kind, PyObject* self,
                                         PyObject* const* args, Py_ssize_t nargs,
                                         PyObject* kwnames) {
  const Py_ssize_t total = nargs + (kwnames != nullptr ? PyTuple_GET_SIZE(kwnames) : 0);
  std::vector<PyObject*> stack(static_cast<size_t>(total) + 1);
  stack[0] = self;
  for (Py_ssize_t i = 0; i < total; ++i) stack[static_cast<size_t>(i) + 1] = args[i];
  return PyObject_Vectorcall(o.python[kind], stack.data(), nargs + 1, kwnames);
}

template <int Kind>
PyObject* blocked_operator_call(PyObject* self, PyObject* const* args, Py_ssize_t nargsf,
                                PyObject* kwnames) {
  HANDLE_TH_ERRORS
  BlockedOperators& o = blocked_operators_state();
  const PlannedMatmul& s = planned_matmul_state();
  const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  if (kwnames == nullptr && nargs == (Kind == kBlockedNeg ? 0 : 1) &&
      blocked_operators_ready(s, o)) {
    PyObject* served = blocked_operator_serve(s, o, Kind, self, nargs == 1 ? args[0] : nullptr);
    if (served != nullptr) {
      o.served.fetch_add(1, std::memory_order_relaxed);
      return served;
    }
    if (PyErr_Occurred()) return nullptr;
  }
  return blocked_operator_python(o, Kind, self, args, nargs, kwnames);
  END_HANDLE_TH_ERRORS
}

// Makes the operators: {name: method descriptor of `stensor_type`} for the names in
// kBlockedOperatorNames, each serving what it can (above) and handing every other call to
// python[name], the Python method it replaces. `storage_type` is the class of the results'
// storages; `enabled` and `validating` are one-element lists read on every call, and
// `validate` the check a result's arrays get while validating holds a true value.
inline py::dict install_blocked_operators(py::object stensor_type, py::object storage_type,
                                          py::dict python, py::object enabled,
                                          py::object validating, py::object validate) {
  if (!PyType_Check(stensor_type.ptr()) || !PyType_Check(storage_type.ptr()))
    throw py::type_error("stensor_type and storage_type must be types");
  if (!PyCallable_Check(validate.ptr())) throw py::type_error("validate must be callable");
  if (!PyList_CheckExact(enabled.ptr()) || PyList_GET_SIZE(enabled.ptr()) < 1 ||
      !PyList_CheckExact(validating.ptr()) || PyList_GET_SIZE(validating.ptr()) < 1)
    throw py::type_error("enabled and validating must be one-element lists");
  PyObject* methods[kBlockedOperatorCount];
  for (int k = 0; k < kBlockedOperatorCount; ++k) {
    PyObject* method = PyDict_GetItemString(python.ptr(), kBlockedOperatorNames[k]);
    // A Python function: a second install, handed these descriptors, would call itself.
    if (method == nullptr || !PyFunction_Check(method))
      throw py::type_error(std::string("python[") + kBlockedOperatorNames[k] +
                           "] must be the Python method");
    methods[k] = method;
  }
  BlockedOperators& o = blocked_operators_state();
  for (int k = 0; k < kBlockedOperatorCount; ++k) planned_matmul_set(o.python[k], methods[k]);
  planned_matmul_set(o.stensor_type, stensor_type.ptr());
  PyObject* storage = reinterpret_cast<PyObject*>(o.storage_type);
  planned_matmul_set(storage, storage_type.ptr());
  o.storage_type = reinterpret_cast<PyTypeObject*>(storage);
  planned_matmul_set(o.enabled, enabled.ptr());
  planned_matmul_set(o.validating, validating.ptr());
  planned_matmul_set(o.validate, validate.ptr());
  if (o.checked_attr == nullptr) o.checked_attr = PyUnicode_InternFromString("_checked");
  if (o.dtype_attr == nullptr) o.dtype_attr = PyUnicode_InternFromString("dtype");
  if (o.empty_tuple == nullptr) o.empty_tuple = PyTuple_New(0);
  if (o.checked_attr == nullptr || o.dtype_attr == nullptr || o.empty_tuple == nullptr)
    throw py::error_already_set();

  // The method table outlives every descriptor made from it; each docstring is kept from the
  // first install, since a descriptor holds a pointer into it.
  using Call = PyObject* (*)(PyObject*, PyObject* const*, Py_ssize_t, PyObject*);
  static const Call calls[kBlockedOperatorCount] = {
      &blocked_operator_call<kBlockedAdd>,  &blocked_operator_call<kBlockedSub>,
      &blocked_operator_call<kBlockedMul>,  &blocked_operator_call<kBlockedRmul>,
      &blocked_operator_call<kBlockedTruediv>, &blocked_operator_call<kBlockedNeg>};
  static std::string docs[kBlockedOperatorCount];
  static PyMethodDef defs[kBlockedOperatorCount];
  static bool made = false;
  if (!made) {
    for (int k = 0; k < kBlockedOperatorCount; ++k) {
      py::object doc = py::reinterpret_borrow<py::object>(methods[k]).attr("__doc__");
      docs[k] = doc.is_none() ? std::string() : doc.cast<std::string>();
      defs[k] = {kBlockedOperatorNames[k],
                 reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(calls[k])),
                 METH_FASTCALL | METH_KEYWORDS, docs[k].c_str()};
    }
    made = true;
  }
  py::dict descriptors;
  for (int k = 0; k < kBlockedOperatorCount; ++k) {
    PyObject* descriptor =
        PyDescr_NewMethod(reinterpret_cast<PyTypeObject*>(stensor_type.ptr()), &defs[k]);
    if (descriptor == nullptr) throw py::error_already_set();
    descriptors[kBlockedOperatorNames[k]] = py::reinterpret_steal<py::object>(descriptor);
  }
  return descriptors;
}

}  // namespace scorch_native
