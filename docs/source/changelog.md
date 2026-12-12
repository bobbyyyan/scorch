# Changelog

Scorch is research software. Versions follow `__version__` in
`src/scorch/__init__.py`.

```{admonition} Research software
:class: warning
Scorch is at version **0.1.0**. The API can change between releases.
```

## Unreleased

- **The default autotune level is `off`.** No kernel is timed at run time unless a
  level is set: every float32 CSR × dense product runs `spmm_csr_float_v2`, and the
  first call on a shape costs the same as the later ones. Under the previous default,
  `analytic`, the first call on a product that could be tiled ran
  `spmm_csr_float_v2` six times and the tiled kernel four times (1.8 s for a
  65536 × 65536 matrix with 128 nonzeros per row times a 1024-column operand, on an
  Apple M5). To keep choosing tiled kernels, call `scorch.set_autotune("analytic")`
  or set `SCORCH_AUTOTUNE=analytic`.
- **float16, bfloat16, complex64 and complex128 values.** Every operation takes them:
  products, sums, reductions, element-wise arithmetic, conversions and gradients.
  float16 and bfloat16 are computed and accumulated in float32 and each result value
  is rounded once; complex values are computed in their own precision, with PyTorch's
  gradients (conjugated). `STensor.to(dtype)` converts the stored values, with the
  shorthands `half()`, `bfloat16()`, `float()`, `double()`, `cfloat()` and
  `cdouble()`; `conj()`, `conj_physical()`, `abs()`, `.real` and `.imag` map them.
- **The product of two PyTorch CSR or CSC matrices is a PyTorch CSR tensor at every
  value dtype.** The result's type followed the dtypes of the hand-written CSR × CSR
  kernel (float32, float64, int32, int64), so an int8 or uint8 product was an `STensor`;
  the dtype now chooses only the kernel. A complex product records its gradient,
  although PyTorch's CSR and CSC constructors refuse to record one for complex values.
- **A `scale` that is not finite is refused.** `scorch.sparse_softmax_csr` and
  `scorch.sparse_attention` raise `ScorchValueError` (code `scale_invalid`) for a NaN
  or infinite `scale`, or one outside float32's range. The native check was compiled
  away by `-ffast-math`, so a NaN `scale` returned NaN everywhere.
- **A `torch.Tensor` weight of `scorch.sparse_linear` and `scorch.sparse_linear_fm`
  gets `F.linear`'s gradient.** The weight is converted to CSR on every call, and the
  conversion's derivative reached only the entries it stores: every zero of a dense
  weight got a zero gradient, and a CSR weight got a CSR gradient. The layer is linear
  in every entry, so its gradient is now the dense `[out, in]` one `F.linear` gives
  (PyTorch's semantics, as for a PyTorch sparse operand of `scorch.matmul`). An
  `STensor` weight keeps its gradient over its stored entries.
- **Element-wise arithmetic on `STensor`s with PyTorch's broadcasting.** `+`, `-`, `*`,
  `/`, `//`, unary `-`, and the methods `add`, `sub`, `mul`, `div` and their in-place
  forms take an `STensor`, a dense or sparse `torch.Tensor` or a number, with PyTorch's
  broadcasting and type promotion. A sum stores the union of the structures and a
  product their intersection. `squeeze`, `unsqueeze`, `broadcast_to`, `expand` and
  `expand_as` work on `STensor`s.
- **`einsum` takes every form `torch.einsum` takes**: an implicit output (no `->`),
  ellipses, the sublist form, whitespace, and operands that broadcast.
- **PyTorch's own `+` and `-` of sparse CPU tensors run Scorch's kernels.** Importing
  Scorch replaces PyTorch's kernels for `a + b`, `a - b`, `a += b`, `a -= b`,
  `torch.add` and `torch.sub` with a COO, CSR or CSC operand, and for `to_dense()` of a
  COO tensor. Where PyTorch computes a call, the result is PyTorch's bit for bit; calls
  PyTorch refuses (operands that broadcast, CSR minus CSR, a sparse tensor plus a
  number) are computed. `SCORCH_TORCH_OPERATORS=0` keeps PyTorch's kernels. The first
  `import scorch` compiles this second native module too.
- **`scorch.timing()`** replaces the `time_dict=` keyword of `matmul`, `einsum`,
  `spmv` and `lower_and_exec_cin`, which is removed: a call that passes it is
  refused with `unknown_keyword_argument`. `time_dict=` changed the call it timed: it
  skipped call plans and autograd's route, and could change the result's type. A
  `with scorch.timing() as t:` block changes nothing about the calls inside it, and
  records every kernel they run, prebuilt, generated or PyTorch's, with its time;
  `t.seconds` replaces `time_dict["eval_time"]`, and a generated kernel's
  `record.path` replaces `time_dict["kernel_path"]`.
- **Scorch kernels in `torch.profiler`** — each kernel Scorch runs is an event named
  `scorch::<kernel>` in the profiler's trace; before, only the PyTorch operations
  around it appeared. With no profiler running, they cost a kernel call one flag
  read.
- **`scorch.timing()` and `torch.profiler` see PyTorch's sparse `+`, `-` and
  `to_dense()`.** The kernels Scorch serves them with live in a second native module,
  which recorded nothing: they are now recorded by name (`coo_sum`, `compressed_sum`,
  `dense_sparse_sum`, `accumulate`, `coo_to_dense`) and are `scorch::<kernel>` profiler
  events, and a call Scorch hands to PyTorch's own kernel is recorded with kind
  `"torch"`.
- **`scorch.sparse_attention` and `scorch.sparse_softmax_csr` are differentiable.**
  Their float32 kernels used to return a tensor with no gradient function, so a model
  trained through them got no gradient for any layer below them, and no error.
  Gradients with respect to `Q`, `K` and `V`, and to the softmax's values, are now
  computed by native kernels. A call that needs no gradient runs the same inference
  kernel as before. A derivative the kernels do not give (forward mode through the
  attention, a second derivative through either) raises
  `SparseAttentionDerivativeError` or `SparseSoftmaxDerivativeError` with a code.
- **float64 `scorch.sparse_attention` gradients are right for every mask.** They
  were computed by PyTorch's CSR product, which takes each mask row's columns as
  sorted and distinct: on an unsorted row the gradients of `Q` and `K` were wrong,
  with no error, and a repeated column raised a shape error.
- **`scorch.sparse_attention` has no PyTorch fallback.** float64 runs on a native
  kernel; float16 and bfloat16 are computed natively in float32. A build without the
  kernels raises `ScorchRuntimeError` with code `attention_kernel_missing`, and
  invalid arguments raise `ScorchTypeError` or `ScorchValueError` with a code.

## 0.1.0

- **Install from PyPI with `pip install scorchpy`** (in a uv project, `uv add scorchpy`).
  The package is still imported as `scorch`. The install compiles nothing; the first
  `import scorch` compiles Scorch's prebuilt kernels for the machine and caches them.
- **Generated kernels compile faster.** Each is now a plain shared library built
  without PyTorch's or Python's headers, which took about 26 s of a 32 s kernel compile
  with GCC 13 on x86.
- **Calls that differ only in shape reuse one compiled kernel.** Generated kernels no
  longer contain the operands' extents; they read them from the call.

Changes that can break code written for 0.0.1:

- **`@scorch.compile` is now `@scorch.fuse`.** `scorch.compile` is PyTorch's
  `torch.compile`, so under `import scorch as torch` the name means what it means in
  PyTorch.
- **Under `import scorch as torch`, every PyTorch module is PyTorch's.** Scorch's
  implementation moved into the private package `scorch._core`, so `torch.utils`,
  `torch.autograd`, `torch.ops`, `torch.trace`, `torch.compiler`, `torch.layout` and
  `torch.storage` no longer resolve to Scorch modules of the same name. The error
  classes stay public in `scorch.exceptions`.

Fixes:

- `x @ A` (dense `x`, sparse `A`) with a keyword such as `time_dict=` or
  `use_cache=False` returns a dense tensor and keeps its gradient, as it does without
  the keyword. It returned a CSR tensor.
- {func}`~scorch.sparse_softmax_csr` and {func}`~scorch.sparse_attention` accept
  float64, float16 and bfloat16 inputs. They raised a dtype error.
- The `learned` autotune level reads its model only from `$SCORCH_AUTOTUNE_MODEL` or
  the user's cache directory, not from a directory beside a source checkout.

## 0.0.1

First research release, accompanying the
[CGO 2026 paper](https://doi.org/10.1109/CGO68049.2026.11394842). Git tag
`v0.0.1`.

- **Sparse tensor compiler**: operations are written in concrete index notation,
  lowered to Scorch's low-level IR (LLIR) and then to C++, which is compiled at
  run time and cached as a shared library.
- **Format notation**: a format is a list of level types, one per mode (`d`, `s`
  or `c`, `o`); CSR is `"ds"`, COO is `"oo"`, DCSR is `"ss"`.
- **PyTorch interface**: under `import scorch as torch`, `torch.matmul` and
  `torch.einsum` run on Scorch, and names Scorch does not define come from PyTorch.
- **Core operations**: {func}`~scorch.matmul` and {func}`~scorch.einsum`, with
  SpMV, SpMM, SDDMM and SpGEMM computed by generated kernels and by hand-written
  kernels in the `scorch_ops` extension.
- **Fused neural-network kernels**: {func}`~scorch.sparse_linear`,
  {func}`~scorch.sparse_linear_fm`, {func}`~scorch.sparse_attention` and
  {func}`~scorch.sparse_softmax_csr`, and the cache-blocked dense transpose
  {func}`~scorch.fast_transpose`.
- **Autotuning**: the levels `off`, `analytic`, `balanced`, `max` and `learned`
  select a tiling for CSR × dense SpMM.
- **`@scorch.compile`**: a decorator that traces a function with `torch.fx` and
  fuses a contraction with the elementwise operations after it.
