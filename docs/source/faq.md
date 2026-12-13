# FAQ

Short answers to common questions about using Scorch, each with a link to the page
that covers the topic in full.

## What does `import scorch as torch` change?

`torch.matmul` and `torch.einsum` run on Scorch. A name Scorch does not define is
read from PyTorch by the module's `__getattr__`:

```python
def __getattr__(name):
    return getattr(torch, name)
```

Scorch also defines two more names that PyTorch has, and under the alias these are
Scorch's:

- `torch.set_num_threads` sets the thread count for PyTorch and for Scorch's
  kernels.
- `torch.sparse` is `scorch.sparse`: PyTorch's `torch.sparse` functions, with
  `spsolve` replaced by one that calls PyTorch's where PyTorch has a kernel for the
  operands and raises `SparseSolveUnsupportedError` otherwise.

Every other name is PyTorch's, including `torch.compile`, `torch.utils` and
`torch.autograd`. Scorch's `torch.fx`-based fusion decorator is
{func}`~scorch.fuse`, a name PyTorch does not have.

`torch.mm`, `torch.sparse.mm` and the `@` operator run PyTorch's kernels. See
{doc}`Key concepts </getting_started/key_concepts>` and the
{doc}`operations guide </user_guide/operations>`.

## Why is the first call to an operation slow?

The first call for a new combination of operation, formats and dtype generates
C++ and compiles it with OpenMP and
`-O3 -march=native -ffast-math -funroll-loops`. The kernel is cached as a shared
library in memory and on disk under `TORCH_EXTENSIONS_DIR`, so a later call with
the same combination, including one at another shape or in a new process, loads
it without compiling. The hand-written kernels (CSR × dense, CSR × vector,
CSR × CSR, COO × dense and COO × COO products) are compiled once, by the first
`import scorch`. See the
{doc}`tuning guide </performance/tuning_guide>` and
{doc}`building </development/building>`.

## Does Scorch use the GPU?

No. Scorch's kernels run on the CPU. An `STensor` must be on the CPU: building one
from a tensor on another device raises an error with code
`device_not_cpu_unsupported`. See the
{doc}`architecture overview </development/architecture>`.

## Which sparse formats are supported?

A format gives one level type per mode: `d` (dense), `s` or `c` (compressed; the
two letters are synonyms) and `o` (coordinate).

| String | Level types | Common name |
|---|---|---|
| `"dd"` | dense, dense | dense matrix |
| `"ds"` | dense, compressed | CSR |
| `"ss"` | compressed, compressed | DCSR |
| `"oo"` | coordinate, coordinate | COO |

A CSR matrix stored by columns (`A.change_mode_order([1, 0])`) is CSC. The
`singleton` level type is parsed but reserved: generated kernels support dense,
compressed and coordinate levels, and `einsum` refuses a singleton output level
with code `singleton_level_unsupported`. Block formats such as BSR and BSC are
written with `scorch.bsr`, `scorch.bsc` or `TensorFormat.blocked`, and `from_torch`
adopts PyTorch's BSR and BSC tensors. See the
{doc}`format system </user_guide/format_system>`.

## Why does `scorch.spmv` raise `AttributeError`?

`spmv` is defined in `scorch._core.ops` but not exported, so `scorch.spmv` is read from
PyTorch, which has no `spmv`. Call {func}`~scorch.matmul` with a 1-D right
operand; for a CSR matrix it runs the hand-written CSR × vector kernel.

```python
import torch
import scorch

A = scorch.from_torch((torch.rand(128, 128) < 0.1).float(), "A").to_sparse("ds")
x = torch.rand(128)
y = scorch.matmul(A, x)          # SpMV, a dense vector
assert torch.allclose(y, A.to_torch(layout=torch.strided) @ x, atol=1e-3, rtol=1e-3)
```

See the {doc}`SpMV tutorial </tutorials/spmv>`.

## Does `einsum` accept an implicit output (no `->`)?

Yes. {func}`~scorch.einsum` accepts every form `torch.einsum` accepts: without `->`,
the result has the indices that appear exactly once, in alphabetical order, so
`"ik,kj"` is `"ik,kj->ij"`. Ellipses, the sublist form and broadcasting work too:

```python
A = scorch.from_torch((torch.rand(64, 32) < 0.2).float(), "A").to_sparse("ds")
B = torch.rand(32, 48)
C = scorch.einsum("ik,kj", A, B, format="dd")
assert torch.allclose(C.to_torch(), A.to_torch(layout=torch.strided) @ B, atol=1e-3, rtol=1e-3)
```

Without `format=`, Scorch chooses the output format. See the
{doc}`operations guide </user_guide/operations>`.

## How do I make Scorch faster?

1. **Reuse `STensor`s.** Converting a tensor to a sparse format runs a conversion
   kernel. Convert a sparse operand, such as a pruned weight matrix, once and pass
   the same {class}`~scorch.STensor` to every call. {func}`~scorch.sparse_linear`
   converts a dense weight to CSR on every call.
2. **Use the fused neural-network kernels.** {func}`~scorch.sparse_linear` and
   {func}`~scorch.sparse_linear_fm` compute SpMM, bias and activation in one
   parallel region. {func}`~scorch.sparse_attention` computes multi-head attention
   masked by a CSR pattern in one pass, and {func}`~scorch.sparse_softmax_csr`
   computes a row-wise softmax over the nonzeros of a CSR matrix. See the
   {doc}`neural-network ops guide </user_guide/neural_network_ops>`.
3. **Choose an autotune level** with {func}`~scorch.set_autotune` or the
   {class}`~scorch.autotune` context manager: `off` (the default), `analytic`,
   `balanced`, `max` or `learned`. It sets how CSR × dense SpMM selects a tiling.
   See the {doc}`autotuning guide </user_guide/autotuning>`.
4. **Set the thread count** with {func}`~scorch.set_num_threads`, which applies to
   PyTorch and to every Scorch kernel. See the
   {doc}`tuning guide </performance/tuning_guide>`.

## How do I clear the compiled-kernel cache?

Generated kernels are stored under `TORCH_EXTENSIONS_DIR`, or under PyTorch's
extension build root when it is unset (for example
`~/.cache/torch_extensions/py311_cpu` on Linux). Delete that directory, or point
`TORCH_EXTENSIONS_DIR` at a new one, to compile every kernel again.

The `max` autotune level keeps its measurements in a separate file,
`$XDG_CACHE_HOME/scorch/autotune.json` (`~/.cache/scorch/autotune.json` when
`XDG_CACHE_HOME` is unset), or the file named by `SCORCH_AUTOTUNE_CACHE`.
{func}`~scorch.clear_autotune_cache` deletes it; it does not delete compiled
kernels. See {ref}`where compiled kernels are stored <jit-kernel-cache-and-rebuilds>`.

## Can I train models with Scorch?

Yes. Gradients flow through {func}`~scorch.matmul` for sparse × dense products,
through {func}`~scorch.einsum`, and through the neural-network functions
{func}`~scorch.sparse_linear`, {func}`~scorch.sparse_linear_fm`,
{func}`~scorch.sparse_softmax_csr` and {func}`~scorch.sparse_attention`. A
derivative a function does not give, such as a second derivative through
`sparse_attention`, raises an error with a `code`; it is never returned missing or
wrong. The dense operand gets its gradient as under PyTorch. A PyTorch sparse operand that requires grad gets a dense gradient, as
`torch.matmul` gives it. An `STensor` whose `requires_grad` is set gets an
`STensor` gradient over its stored entries.

```python
A = scorch.from_torch(torch.where(torch.rand(64, 64) < 0.1, torch.rand(64, 64), 0.0), "A")
A = A.to_sparse("ds").requires_grad_()
X = torch.rand(64, 8, requires_grad=True)

scorch.matmul(A, X).sum().backward()
print(A.grad.format, X.grad.shape)   # d,s torch.Size([64, 8])
```

See the {doc}`quickstart </getting_started/quickstart>` and the
{doc}`GCN </tutorials/gcn>`, {doc}`sparse attention </tutorials/sparse_attention>`,
{doc}`sparse autoencoder </tutorials/sparse_autoencoder>` and
{doc}`pruned autoencoder </tutorials/pruned_autoencoder>` tutorials.

## See also

- {doc}`Quickstart </getting_started/quickstart>`: sparse products on PyTorch
  tensors and on Scorch tensors.
- {doc}`The format system </user_guide/format_system>`: level types and formats in
  full.
- {doc}`Tuning guide </performance/tuning_guide>`: caching, autotuning and fused
  kernels.
