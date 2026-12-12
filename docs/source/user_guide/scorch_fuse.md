# Tracing with `@scorch.fuse`

`scorch.fuse` is a decorator that traces a Python function with `torch.fx`,
finds a `scorch.matmul` call followed by elementwise operations (bias add,
scaling, activation), and replaces that part of the graph. When the operands
qualify, the product, the bias add and the ReLU run in one hand-written C++
kernel that adds the bias and applies the ReLU row by row, with no separate pass
over the result. The rest of the function runs as written.

`scorch.fuse` is not `torch.compile`, and `scorch.compile` is PyTorch's
`torch.compile`. TorchDynamo cannot trace into Scorch's operations, so in a function
passed to `torch.compile` each Scorch call ends a compiled graph and runs eagerly.

## Example

A graph convolution layer is a sparse product, a bias add and a ReLU:

```python
import torch
import scorch
from scorch import STensor

torch.manual_seed(42)

mask = torch.rand(64, 64) < 0.1
vals = torch.rand(64, 64) * mask.float()
adj = STensor.from_csr(vals.to_sparse_csr(), "A")   # CSR, format d,s
x = torch.rand(64, 16)                              # dense torch.Tensor
bias = torch.rand(16)


@scorch.fuse
def gcn_layer(adj, x, bias):
    h = scorch.matmul(adj, x, format="dd")   # the product
    h = h + bias                             # operator.add
    return torch.relu(h)                     # torch.relu


out = gcn_layer(adj, x, bias)   # torch.Tensor of shape [64, 16]

expected = torch.relu(adj.to_torch(layout=torch.strided) @ x + bias)
assert torch.allclose(out, expected, atol=1e-4)
```

The decorated function is called like the original. The first call traces it.
The first call with a new input signature (below) analyzes the graph and builds
the replacement; later calls with that signature reuse it. Here the operands
are a float32 CSR `STensor`, a dense matrix and a bias vector, so the call runs
the fused kernel `spmm_csr_bias_relu_float`. The result is a dense
`torch.Tensor`.

## Relation to `matmul` and `einsum`

`scorch.matmul` and `scorch.einsum` compile one operation per call, through
concrete index notation, lowering and C++ code generation (see
{doc}`the compiler pipeline </compiler/pipeline>`). `scorch.fuse` works on a
whole function: it traces the `scorch.matmul` call as a single graph node and
decides how to run it together with the elementwise operations that follow.
When no fused kernel applies, the `scorch.matmul` node runs through
`scorch.matmul` as usual.

## Usage

Without arguments:

```python
@scorch.fuse
def layer(adj, x, bias):
    return torch.relu(scorch.matmul(adj, x, format="dd") + bias)
```

With an autotune level, which runs every call inside
`with scorch.autotune(level):`

```python
@scorch.fuse(autotune="max")
def layer(adj, x, bias):
    return torch.relu(scorch.matmul(adj, x, format="dd") + bias)
```

The level controls how Scorch chooses the kernel for a float32 CSR × dense
product (see {func}`~scorch.set_autotune` and
{doc}`autotuning </user_guide/autotuning>`; the levels are `"off"`,
`"analytic"`, `"balanced"`, `"max"` and `"learned"`). It changes which kernel
computes the product. The values agree up to floating-point rounding.

Call the decorated function with positional arguments. A call with keyword
arguments runs the original function unchanged.

### Caching

The `torch.fx` graph is traced once. The rewritten graph is cached per input
signature: `(format, dtype)` for each {class}`~scorch.STensor` argument,
`(rank, dtype)` for each dense tensor, and the type of any other argument.
Shapes are not part of the key, so calls that differ only in sizes share one
entry. Whether the fused kernel applies is checked again on every call.

## What it fuses

The graph must contain one `scorch.matmul` call and no other. Both of its operands
must be arguments of the decorated function, and its only keyword arguments may
be `format` or `output_format` given as strings. After the product, the analysis
follows a chain of elementwise operations in which each node is the next node in
the graph and the only user of the previous one:

| In your code                       | Operation  |
|------------------------------------|------------|
| `h + bias`  (`operator.add`)       | `add`      |
| `h * scale` (`operator.mul`)       | `mul`      |
| `torch.relu(h)` / `F.relu(h)`      | `relu`     |
| `torch.sigmoid(h)`                 | `sigmoid`  |
| `torch.tanh(h)`                    | `tanh`     |

The other operand of `+` or `*` must also be an argument of the function.

:::{warning}
The recognized spellings are exact:

- Bias and scale must use the `+` and `*` operators. `torch.add` and
  `torch.mul` end the chain.
- The product must be `scorch.matmul` (or `scorch.ops.matmul`, or a name bound
  to it). A function whose product is written with `scorch.einsum` is not
  rewritten and runs as written.
- Any other operation, such as `gelu`, a reshape or indexing, ends the chain.
:::

The chain also ends at a value used more than once, at an operand computed
inside the function (for example `bias * 2`), and at an operation that is not
the next node in the graph. Operations after the end of the chain are kept and
run normally. If the chain is empty, the function runs as written.

## Fused kernel or separate operations

The rewritten graph runs the chain in one of two ways.

**One fused kernel.** Two chains run as a single hand-written C++ kernel from
`scorch_ops`: `scorch.matmul(a, b) + bias` (`spmm_csr_bias_float`) and
`torch.relu(scorch.matmul(a, b) + bias)` (`spmm_csr_bias_relu_float`). Every
call must also meet these conditions:

| Operand | Condition |
|---------|-----------|
| `a` | {class}`~scorch.STensor` in CSR format (`d,s`) stored by rows, float32 |
| `b` | dense 2-D contiguous `torch.Tensor` (or dense `STensor`), float32 |
| `bias` | 1-D contiguous float32 tensor with one entry per column of `b` |
| product | `format` omitted or `"dd"`; the product is on the left of `+` |
| autograd | no operand requires grad, or grad mode is off |

`F.relu(h)` is recognized, but `torch.fx` records it with an `inplace=False`
keyword, and a chain with a keyword argument does not use the fused kernel.
Write `torch.relu` to use it.

When the dense operand does not fit in the last-level cache, the autotune level
can replace the fused kernel with a tiled SpMM kernel followed by the bias add
and ReLU as a separate pass. This happens only when that combination was
measured faster than the fused kernel on the same shape (see
{doc}`autotuning </user_guide/autotuning>`).

**Separate operations.** In every other case, such as a COO or PyTorch CSR left
operand, float64 values, a `sigmoid`, `tanh` or `*` in the chain, or a call
through which a gradient is wanted, the rewritten graph calls `scorch.matmul`
and then applies the elementwise operations as PyTorch operations, in order. The
result equals that of the function as written, and autograd records it as
usual. No fused kernel is generated for these cases.

```python
# A COO left operand: scorch.matmul, then the bias add and ReLU in PyTorch.
adj_coo = STensor.from_torch(vals, "A").to_sparse("oo")


@scorch.fuse
def fused(adj, x, bias):
    h = scorch.matmul(adj, x, format="dd")
    h = h + bias
    return torch.relu(h)


out = fused(adj_coo, x, bias)
expected = torch.relu(adj_coo.to_torch(layout=torch.strided) @ x + bias)
assert torch.allclose(out, expected, atol=1e-4)
```

## Limitations

- **One `scorch.matmul`.** A function with none, or with more than one, runs as
  written.
- **A linear chain.** The chain ends at the first value used more than once.
- **Operands passed in.** A bias or scale computed inside the function ends the
  chain at that operation.
- **Five operations** in the spellings above.
- **Positional arguments.** A call with keyword arguments runs the original
  function.
- **Traceable code.** Control flow that depends on tensor values cannot be
  traced by `torch.fx`; when tracing fails, the function runs as written on
  every call. Python side effects in the function run while it is traced and are
  not part of the graph, so a rewritten call does not repeat them.

## See also

- {doc}`The compiler pipeline </compiler/pipeline>`: how `scorch.matmul` lowers a
  product that no hand-written kernel serves.
- {doc}`Autotuning </user_guide/autotuning>`: the levels accepted by `autotune=`.
- {doc}`fuse API reference </api/fuse>`: the `scorch.fuse` class and its
  signature.
