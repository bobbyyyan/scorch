# Operations

Two functions compute products: {func}`~scorch.matmul` and
{func}`~scorch.einsum`. Under `import scorch as torch` they are `torch.matmul` and
`torch.einsum`. This page gives, for each, the operand formats and dtypes it
accepts, what it returns, and which calls run a hand-written kernel and which run a
generated one.

```python
import torch
import scorch

A_dense = (torch.rand(256, 256) * (torch.rand(256, 256) < 0.1)).float()
x       = torch.rand(256, 128)

A = scorch.from_torch(A_dense, "A").to_sparse("ds")    # CSR STensor
Y = scorch.matmul(A, x)                                # dense torch.Tensor

assert torch.allclose(Y, A_dense @ x, atol=1e-3, rtol=1e-3)
```

:::{note}
The examples write `import torch` and `import scorch` so that the library of each
name is clear. `matmul` and `einsum` also accept PyTorch's sparse tensors directly,
which is how the model tutorials ({doc}`GCN </tutorials/gcn>`,
{doc}`sparse attention </tutorials/sparse_attention>`,
{doc}`sparse autoencoder </tutorials/sparse_autoencoder>`) call them. Under
`import scorch as torch`, `torch.matmul` and `torch.einsum` are the same calls.
:::

## How a call is dispatched

```{mermaid}
flowchart TD
    call["matmul(a, b) / einsum(expr, ...)"] --> t1{all operands dense?}
    t1 -- yes --> dense["torch.matmul / torch.einsum"]
    t1 -- no --> t2{hand-written kernel<br/>for these formats and dtype?}
    t2 -- yes --> pre["scorch_ops kernel"]
    t2 -- no --> t3["compiler: concrete index notation → C++ → shared library"]
```

1. **All operands dense.** `matmul` hands the product to `torch.matmul`. `einsum`
   hands it to `torch.einsum` unless the call asks for a sparse `format` or a
   `schedule`.
2. **Hand-written kernel.** A call whose formats and dtype match a kernel in the
   native `scorch_ops` extension runs that kernel and compiles nothing (see the
   table below).
3. **Generated kernel.** Every other call is lowered from concrete index notation to
   C++, compiled and loaded as a shared library ({doc}`/compiler/pipeline`).

Generated kernels are cached in memory and on disk under `TORCH_EXTENSIONS_DIR`.
The first call for each combination of expression, formats and dtype compiles,
which takes several seconds. A repeated call, including one in a new process, loads
the cached kernel. A generated kernel holds no operand extents, so a call at a new
shape loads it too, after scheduling and code generation run again. A shape that
changes one of the compiler's choices, such as how a conversion sizes its position
arrays, gives a different kernel.

:::{note}
`scorch.precompile_kernels()` compiles five `einsum` kernels (CSR × dense, COO ×
dense, COO × CSR and CSR × CSR with a dense result, and CSR × CSR with a CSR result)
for float32 values and int32 indices, and prints `Precompiled kernels.` Later
products of those formats and dtypes load these kernels at any shape that does not
change one of those choices. It is not run
at import. To build another `einsum` kernel before its first call, call `einsum`
with `compile_only=True` and `scorch.TensorSpec` operands, such as
`scorch.TensorSpec("ds", (61, 43), name="A")`.
:::

### Hand-written kernels

| Left operand | Right operand | Result | dtypes |
|---|---|---|---|
| CSR `"ds"` | dense matrix | dense matrix | float32, float64, int32, int64 |
| CSR `"ds"` | dense vector | dense vector | float32, float64, int32, int64 |
| CSR `"ds"` | CSR `"ds"` | CSR `"ds"` | float32, float64, int32, int64 |
| COO `"oo"` | dense matrix | dense matrix | float32 |
| COO `"oo"` | COO `"oo"` | COO `"oo"` | float32 |

`matmul` uses these kernels when both operands have the same dtype, `use_cache` is
`True`, and the call passes no `schedule`, no `output_mode_order` other than the
identity, and no `format` other than the kernel's result format. A 2-D sparse operand
stored in mode order `[1, 0]` is first converted to `[0, 1]`. A PyTorch CSR tensor
counts as `"ds"` and a PyTorch COO tensor as `"oo"`, except that two 2-D PyTorch COO
operands are both converted to CSR first.

`einsum` has one hand-written kernel, for SDDMM: the expression `"ij,ik,jk->ij"` with
a float32 COO first operand and dense second and third operands, all in their
natural mode order (see
[SDDMM](#sddmm-sampled-dense-dense-product)).

Two more cases run without the compiler. A dense matrix or vector times a sparse
matrix (`x @ A`), at float32 or float64 with no keyword arguments, is computed with
`A`'s transpose, which Scorch builds once per sparsity structure and keeps with the
operand. Two PyTorch CSR matrices of float32, float64, int32 or int64 values are
multiplied by a native SpGEMM function that returns a PyTorch CSR tensor; at the other
value dtypes a generated kernel computes the product, returned as a PyTorch CSR tensor
as well.

### What `matmul` returns

Without `format=`:

| Operands | Result |
|---|---|
| two dense tensors, or two PyTorch tensors neither of which is COO or CSR | `torch.matmul`'s result |
| a sparse matrix times a dense matrix or vector | a dense `torch.Tensor` |
| a dense matrix or vector times a sparse matrix, float32 or float64, no keywords | a dense `torch.Tensor` |
| two PyTorch CSR matrices, or a CSR and a CSC matrix, of any value dtype | a PyTorch sparse CSR tensor (an `STensor` with `schedule=`) |
| any other product | a dense `torch.Tensor` if the result format is dense, else an `STensor` |

With `format=`, the result is a dense `torch.Tensor` for a dense format and an
`STensor` in that format otherwise. Without it, a sparse result has the format
inferred as described on {doc}`the format system </user_guide/format_system>` page:
CSR × CSR gives `"ds"` and COO × COO gives `"oo"`.

## `matmul`

```python
scorch.matmul(a, b, **kwargs) -> torch.Tensor | STensor
```

`a` and `b` are `torch.Tensor`s (dense, COO, CSR or CSC) or `STensor`s, with the same
dtype; operands of different dtypes raise `OperandDtypeMismatchError`. A 2-D matrix
times a 1-D vector is an SpMV. Operands of rank three or more follow `torch.matmul`'s
batching and broadcasting rules.

**Keyword arguments.** Any other name raises `KeywordArgumentError` (code
`unknown_keyword_argument`).

`format`, `output_format` (str, list or {class}`~scorch.TensorFormat`)
: The result format, such as `"dd"`, `"ds"` or `"oo"`. The two names are the same
  keyword. Without one, the format is inferred.

`output_mode_order` (list of int)
: The mode order the result is stored in.

`out` (torch.Tensor)
: Filled with a dense result, following `torch.matmul`'s rules for `out=`.

`use_cache` (bool, default `True`)
: `False` skips the hand-written kernels, the tiling selector and the cached call
  plans, so the call runs the generated kernel. A generated kernel already compiled
  for the same call is reused.

`schedule` ({class}`~scorch.Schedule`)
: Loop order and tiling for the generated kernel. A call with a schedule always runs
  the generated kernel.

To time the kernels a call runs, open {func}`~scorch.timing` around it (see
[Timing kernels](#timing-kernels)); no keyword argument does this.

```python
A_dense = (torch.rand(256, 256) * (torch.rand(256, 256) < 0.1)).float()
x       = torch.rand(256, 128)

A = scorch.from_torch(A_dense, "A").to_sparse("ds")    # CSR STensor
Y = scorch.matmul(A, x)                                # dense torch.Tensor [256, 128]
assert torch.allclose(Y, A_dense @ x, atol=1e-3, rtol=1e-3)

B = scorch.from_torch(A_dense, "B").to_sparse("ds")
C = scorch.matmul(A, B)                                # STensor, format d,s
assert torch.allclose(C.to_torch().to_dense(), A_dense @ A_dense, atol=1e-3, rtol=1e-3)
```

:::{note}
Two environment variables, read when `scorch` is imported, set the thread policy of
the float32 and float64 CSR × dense kernel. Both default to `1`.
`SCORCH_MATCH_HOST_THREADS=0` stops passing `torch.get_num_threads()` to the
kernel, and `SCORCH_ATPARALLEL_PIPELINE=0` runs the kernel on its own OpenMP threads
instead of PyTorch's intra-op thread pool.
:::

## `einsum`

```python
scorch.einsum(expression, *tensors, compile_only=False, **kwargs) -> STensor
```

When an operand is sparse, `einsum` compiles a kernel for the expression and the
operands' formats and returns an {class}`~scorch.STensor`; `.to_torch()` returns it as
a `torch.Tensor` in the format's layout, dense for a dense result format. When every operand is dense and the call names no sparse
`format` and no `schedule`, `einsum` calls `torch.einsum`; without keyword
arguments this route accepts every argument form `torch.einsum` accepts. It returns a
`torch.Tensor` when every operand is a `torch.Tensor` and the call names no `format`
or `output_mode_order`, and a dense `STensor` otherwise.

`expression` (str, or the sublist form)
: Every form `torch.einsum` accepts. Comma-separated index terms, one letter per index,
  then `->` and the result's indices: `"ij,jk->ik"`. Without `->`, the result has the
  indices that appear exactly once, in alphabetical order with upper case first, as in
  PyTorch: `"ik,kj"` is `"ik,kj->ij"`. An ellipsis `...` stands for the modes a term
  does not name; whitespace is ignored; and the sublist form
  `scorch.einsum(A, [0, 1], B, [1, 2], [0, 2])` names indices by integers. Operands
  broadcast as in PyTorch: an index of extent 1 in one operand and `n` in another has
  extent `n`. An index may not repeat within one term (`"ii->i"` raises
  `EinsumRepeatedIndexError`). An empty result term sums over every index (`"ij->"`)
  and gives an `STensor` of shape `()`.

`*tensors`
: One operand per term: `torch.Tensor`s or `STensor`s. With a sparse operand, pass
  them as separate arguments after the expression.

`compile_only` (bool, default `False`)
: Compile and cache the kernel without running it, and return a `TensorSpec`
  describing the result. Operands can then be `TensorSpec`s.

Keyword arguments
: `format` (or `output_format`), `output_mode_order`, `use_cache` and `schedule`,
  as for `matmul`. `einsum` takes no `out`. With `use_cache=False`,
  `einsum` skips its hand-written SDDMM kernel.

```python
A = scorch.from_torch((torch.rand(64, 32) < .2).float(), "A").to_sparse("ds")
B = torch.rand(32, 48)
C = scorch.einsum("ik,kj->ij", A, B)                  # STensor, format d,d
ref = A.to_torch(layout=torch.strided) @ B
assert torch.allclose(C.to_torch(), ref, atol=1e-3, rtol=1e-3)
```

These expressions were run with a CSR first operand:

| Expression | Operation | Inferred result format |
|---|---|---|
| `"ij,jk->ik"` | SpMM with a dense second operand, SpGEMM with a CSR one | `"dd"`, `"ds"` |
| `"ij,j->i"` | SpMV | `"d"` |
| `"ij,ij->ij"` | elementwise product | `"ds"` |
| `"ij,j->ij"` | scale each column | `"ds"` |
| `"ij->i"` | row sums | `"d"` |
| `"ij->"` | sum of all entries | `""` (rank 0) |
| `"ij->ji"` | transpose | `"dd"` |
| `"ij,ik,jk->ij"` | SDDMM | `"oo"` |

An expression the compiler cannot lower raises a subclass of `scorch.ScorchError`
whose `code` attribute names the reason. `tests/test_scorch/test_known_compiler_gaps*.py`
holds regression tests for combinations of formats, mode orders and loop orders that
once failed, and marks the known gaps `xfail`.

## SpMV: sparse matrix × dense vector

A 2-D sparse left operand and a 1-D right operand give $y_i = \sum_j A_{ij}\,x_j$ as
a dense `torch.Tensor`. A CSR matrix runs the hand-written kernel (float32, float64,
int32 or int64); other formats and dtypes run a generated kernel.

```python
A = scorch.from_torch((torch.rand(128, 128) < .1).float(), "A").to_sparse("ds")
x = torch.rand(128)

y = scorch.matmul(A, x)                                # dense vector [128]
assert torch.allclose(y, A.to_torch(layout=torch.strided) @ x, atol=1e-3, rtol=1e-3)
```

:::{note}
There is no `scorch.spmv`: the name falls through to `torch`, which has no `spmv`,
and raises `AttributeError`. The generated SpMV is `scorch._core.ops.spmv(a, b)`, which
takes two `STensor`s and returns an `STensor`.
:::

## SpMM: sparse matrix × dense matrix

SpMM computes $C_{ik} = \sum_j A_{ij}\,B_{jk}$ with a sparse `A` and a dense `B`, and
returns a dense `torch.Tensor`.

```python
A_dense = torch.tensor([
    [0., 2., 0., 0., 1.],
    [0., 0., 0., 3., 0.],
    [4., 0., 0., 0., 0.],
    [0., 0., 5., 0., 6.],
])
A = scorch.from_torch(A_dense, "A").to_sparse("ds")    # CSR [4 x 5]
B = torch.rand(5, 8)                                   # dense [5 x 8]

C = scorch.matmul(A, B)                                # dense torch.Tensor [4 x 8]
assert torch.allclose(C, A_dense @ B, atol=1e-3, rtol=1e-3)
```

`scorch.sparse_linear` computes a linear layer with a sparse weight, with the bias
and activation applied in the same kernel
({doc}`neural network operations </user_guide/neural_network_ops>`). The tiling of
the CSR × dense kernel is chosen as described in
{doc}`autotuning </user_guide/autotuning>`.

(sddmm-sampled-dense-dense-product)=
## SDDMM: sampled dense-dense product

SDDMM computes a dense-dense product only where a sparse matrix `S` stores an entry,
and multiplies it by `S`'s value there. The result has `S`'s sparsity structure.
With `einsum`, the index order of the dense operands chooses the product:

- `"ij,ik,kj->ij"` with `A` of shape `[M, r]` and `B` of shape `[r, N]` computes
  $\text{Out}_{ij} = S_{ij} \sum_k A_{ik} B_{kj}$. It runs a generated kernel.
- `"ij,ik,jk->ij"` with `A` of shape `[M, r]` and `B` of shape `[N, r]` computes
  $\text{Out}_{ij} = S_{ij} \sum_k A_{ik} B_{jk}$. With a float32 COO `S` (an
  `STensor` in format `"oo"` or a PyTorch COO tensor) it runs the hand-written
  kernel; otherwise a generated one.

```python
idx = torch.tensor([[0, 1, 2, 2],
                    [1, 3, 0, 3]])
val = torch.tensor([1.0, 1.0, 1.0, 1.0])
S = torch.sparse_coo_tensor(idx, val, (3, 4)).coalesce()   # a mask of ones

A = torch.rand(3, 2)                                   # [M, r]
B = torch.rand(2, 4)                                   # [r, N]

out = scorch.einsum("ij,ik,kj->ij", S, A, B)           # STensor, format o,o
ref = torch.mul(S, torch.matmul(A, B)).to_dense()
assert torch.allclose(out.to_torch().to_dense(), ref, atol=1e-3, rtol=1e-3)
```

`S`'s values multiply in, so a mask of ones samples the product and other values
scale each sampled entry:

```python
S = scorch.from_coo(torch.rand(50, 50).to_sparse_coo(), name="S")   # COO, values in [0, 1)
A = torch.rand(50, 16)
B = torch.rand(50, 16)

Sd  = scorch.einsum("ij,ik,jk->ij", S, A, B)           # hand-written SDDMM kernel
ref = S.to_torch(layout=torch.strided) * (A @ B.T)
assert torch.allclose(Sd.to_torch(layout=torch.strided), ref, atol=1e-3, rtol=1e-3)
```

## SpGEMM: sparse matrix × sparse matrix

When both operands are sparse, `matmul` returns a sparse result. Two CSR
`STensor`s, or two PyTorch COO matrices, give a CSR `STensor` from the hand-written
CSR × CSR kernel. Two COO `STensor`s give a COO `STensor` (hand-written at float32).
Two PyTorch CSR matrices give a PyTorch CSR tensor at every value dtype; a complex one
records its gradient, which PyTorch's own CSR constructor refuses to do for complex
values. Other pairs of formats run a generated kernel.

```python
idx = torch.tensor([[0, 0, 1, 2, 2],
                    [0, 2, 1, 0, 2]])
val = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
A   = torch.sparse_coo_tensor(idx, val, (3, 3)).coalesce()
A_T = A.transpose(0, 1)

C = scorch.matmul(A, A_T)                              # STensor, format d,s
ref = A.to_dense() @ A_T.to_dense()
assert torch.allclose(C.to_torch().to_dense(), ref, atol=1e-3, rtol=1e-3)

C_t = scorch.matmul(A.to_sparse_csr(), A_T.to_sparse_csr())   # torch sparse CSR tensor
assert torch.allclose(C_t.to_dense(), ref, atol=1e-3, rtol=1e-3)
```

(torch-sparse-addition)=
## PyTorch's sparse addition and subtraction

Importing Scorch replaces PyTorch's CPU kernels for `+` and `-` of its sparse tensors,
so a program that keeps PyTorch's tensors and operators runs Scorch's kernels without a
change. This covers `a + b`, `a - b`, `a += b`, `a -= b`, `torch.add`, `torch.sub` and
the `Tensor` methods of those names with a COO, CSR or CSC operand, and `to_dense()` of
a COO tensor.

- **Scorch's kernels** compute two COO tensors, or two CSR (or CSC) matrices, of one
  shape, and a dense tensor with a sparse one in either order or in place into the
  dense tensor. Where PyTorch's kernel computes the call, the result is PyTorch's bit for
  bit: the same coordinates in the same order, values, dtype, coalesced flag and number
  of stored entries.
- **PyTorch's own kernel** computes every other call, with its result and its errors:
  operands off the CPU, BSR and BSC tensors, and the few calls whose result in PyTorch
  depends on how a BLAS library rounds.
- **Scorch's element-wise sum** computes a call PyTorch's kernel refuses: operands that
  broadcast, a sparse tensor plus a number, operands of two sparse layouts, CSR minus
  CSR.

The kernels sit below PyTorch's autograd, so PyTorch records each call and computes its
gradient as it does for its own kernel. To keep PyTorch's kernels, set
`SCORCH_TORCH_OPERATORS=0` in the environment before importing Scorch.

## Timing kernels

{func}`scorch.timing` records each kernel that the Scorch calls inside a `with`
block run, with the time each took:

```python
with scorch.timing() as t:
    y = scorch.matmul(A, X)
print(t.seconds)   # the kernels' time, in seconds
for record in t.records:
    print(record.kind, record.name, record.path, record.seconds, record.candidate)
```

A timed call takes the same route and returns the same result as the same call
outside the block, so the time is that of the call you make. Each
{class}`~scorch.KernelTime` names what ran:

| `kind` | What ran | `name` | `path` |
|---|---|---|---|
| `"prebuilt"` | a kernel compiled into one of Scorch's native extensions | its name, e.g. `spmm_csr_float_v2` | `None` |
| `"generated"` | a kernel Scorch's compiler generated | the kernel function's name | the library it was loaded from |
| `"torch"` | a call Scorch handed to PyTorch (two dense operands, for one) | `torch.matmul`, `torch.einsum`, or a PyTorch kernel such as `at::native::add_sparse` | `None` |

The time is read inside the native entry, before and after the kernel function and
after the call's arguments are checked, so it leaves out Python dispatch and result
wrapping; compare it with a wall-clock time of the whole call to see how much of the
call is the kernel. The first call of a new shape may run the tiling selector, whose
trial runs are recorded with `candidate=True` and left out of `t.seconds`.

Records are per thread, and blocks nest. A kernel that raises is not recorded.

PyTorch's own `+`, `-` and COO `to_dense()` of sparse tensors, which Scorch serves
(see [the section above](#pytorchs-sparse-addition-and-subtraction)), are recorded too: Scorch's
kernel by its name (`coo_sum`, `compressed_sum`, `dense_sparse_sum`, `accumulate`,
`coo_to_dense`), or, for a call Scorch leaves to PyTorch's kernel, that kernel, with kind
`"torch"` (`at::native::add_sparse`, for one). A call PyTorch's kernel refuses and Scorch
computes is recorded by the kernels Scorch runs for it.

The same kernels appear in `torch.profiler`'s trace, with or without a
`scorch.timing()` block: each is an event named `scorch::<kernel>`, for example
`scorch::spmm_csr_float_v2`, and a generated kernel is named by its library, as in
`scorch::kernel_f200ba1b767c::evaluate`. A product Scorch hands to PyTorch is
PyTorch's own event (`aten::matmul`).

Scorch asks PyTorch for these events only while `torch.profiler` or
`torch.autograd.profiler` is recording, which both mark by setting
`torch.autograd.profiler._is_profiler_enabled`. With no profiler running, a kernel
call reads one more flag for this and does nothing else. A profiler started some
other way, from C++ for instance, sees no Scorch events.

```python
from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU]) as prof:
    y = scorch.matmul(A, X)
print(prof.key_averages().table(sort_by="cpu_time_total"))
```

## Reference table

| Operation | Scorch call | PyTorch reference |
|---|---|---|
| SpMV | `scorch.matmul(A, x)` | `torch.matmul(A, x)` |
| SpMM | `scorch.matmul(A, B)` | `torch.sparse.mm(A, B)` |
| SpGEMM | `scorch.matmul(A, B)` with both sparse | `torch.sparse.mm(A, B)` |
| SDDMM | `scorch.einsum("ij,ik,kj->ij", S, A, B)` | `torch.mul(S, A @ B)` |
| SDDMM, transposed `B` | `scorch.einsum("ij,ik,jk->ij", S, A, B)` | `S * (A @ B.T)` |
| Elementwise product | `A * B`, or `scorch.einsum("ij,ij->ij", A, B)` | `torch.mul(A, B)` |
| Elementwise sum | `A + B`, `A.add(B, alpha=a)` | `torch.add(A, B, alpha=a)` |

To check your own code, compare with a PyTorch reference using
`torch.allclose(..., atol=1e-3, rtol=1e-3)`, as Scorch's tests do.

## Next steps

- {doc}`Neural network operations </user_guide/neural_network_ops>`: `sparse_linear`,
  `sparse_attention` and `sparse_softmax_csr`.
- {doc}`Autotuning </user_guide/autotuning>`: tiling selection for the CSR × dense
  kernel.
- {doc}`Tutorials </tutorials/index>`: SpMV, SpMM, SDDMM and SpGEMM examples and the
  GCN, autoencoder and transformer models.
- {doc}`API reference: operations </api/operations>`: the full signatures.
