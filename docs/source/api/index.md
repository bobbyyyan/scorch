# API reference

This reference is generated from the docstrings in `src/scorch/`. Every name on
these pages can be imported from the top-level package, for example
`scorch.matmul` and `scorch.STensor`. `scorch` reads any other attribute from
`torch`, so `scorch.relu`, `scorch.nn` and `scorch.tensor` are PyTorch's own
objects.

## Pages

| Page | Names |
| --- | --- |
| {doc}`Operations <operations>` | `matmul`, `einsum`, `sparse_linear`, `sparse_linear_fm`, `sparse_attention`, `sparse_softmax_csr`, `fast_transpose`, `precompile_kernels`, `set_num_threads`, `timing`, `KernelTiming`, `KernelTime` |
| {doc}`Tensors <tensors>` | `STensor`, `from_torch`, `from_coo`, `from_csr`, `from_components` |
| {doc}`Formats <formats>` | `TensorFormat`, `LevelType`, `LevelFormat` |
| {doc}`Autotuning <autotune>` | `autotune`, `set_autotune`, `get_autotune`, `clear_autotune_cache`, `compiler_schedule_search_space`, `schedule_from_tuner_choice` |
| {doc}`Fuse <fuse>` | `fuse` |

## Other public names

The rest of `scorch.__all__` has no page of its own:

- `parse_format(fmt)` parses a format string, list or `TensorFormat` into a
  `TensorFormat`. Every function that takes a format calls it.
- `TensorSpec` describes a tensor by format and shape, without values. It stands
  in for an operand in `einsum(..., compile_only=True)`.
- `TensorLayout`, `TensorMetadata`, `SparseStorage` and `TensorIndex` are the
  objects an `STensor` is made of: its layout (shapes, format, mode order, index
  dtype), its metadata (name, dtype, device, layout, `requires_grad`), its
  storage, and its index.
- `Schedule`, `TileSpec` and `RelayoutSpec` describe a loop order, tiling and
  operand packing for a generated kernel; pass a `Schedule` as `schedule=` to
  `matmul` or `einsum`. `schedule_force(schedule)` is a context manager that
  applies a schedule to every `matmul` and `einsum` call inside it.
- `ScorchError` is the base class of Scorch's errors. Each error has a `code`
  attribute that names the cause. `TensorValidationError` (a `ValueError`) and
  its subclasses `TensorFormatError`, `TensorLayoutError`, `TensorIndexError`,
  `TensorStorageError`, `TensorDeviceError` and `CompileSpecError` report
  invalid tensors and requests; `TensorTypeError` (a `TypeError`) reports an
  argument of the wrong type.
- `__version__` is the package version, `"0.1.0"`.

```{toctree}
:hidden:

operations
tensors
formats
autotune
fuse
```
