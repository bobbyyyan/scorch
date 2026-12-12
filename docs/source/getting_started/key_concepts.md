# Key concepts

Scorch generates a C++ kernel for each sparse tensor operation and each
combination of operand storage formats. Three ideas cover most of its use:

1. An {class}`~scorch.STensor` is a tensor stored in a format.
2. A format gives one level type per mode, written as one letter per mode
   (`d`, `s`, `o`), so CSR is `"ds"` and COO is `"oo"`.
3. The first call for a new operation, format combination and dtype compiles a
   kernel, which is cached in memory and on disk.

---

## STensor

A sparse tensor stores only some of its entries, and the format says which arrays
hold their coordinates. An {class}`~scorch.STensor` holds the stored values, the
coordinate arrays and a {class}`~scorch.TensorFormat`. Build one from a PyTorch
tensor with {func}`~scorch.from_torch`, which keeps the input's layout: a dense
tensor becomes `"dd"`, a CSR tensor `"ds"`, a COO tensor `"oo"`.
`scorch.from_csr` wraps a PyTorch CSR tensor, and {func}`~scorch.from_coo` takes a
PyTorch COO tensor or index and value arrays.

```python
import torch
import scorch

dense = torch.tensor([[0., 2., 0.],
                      [1., 0., 3.]])

A = scorch.from_torch(dense.to_sparse_csr(), "A")   # a CSR STensor

print(A.format)    # d,s
print(A.shape)     # (2, 3)
print(A.dim())     # 2
print(A.values)    # tensor([2., 1., 3.])

assert torch.equal(A.to_torch().to_dense(), dense)
```

`to_torch()` returns the `torch.Tensor` in the format's own layout, here
`torch.sparse_csr` over `A`'s arrays; `to_torch(layout=torch.strided)` returns a
dense copy. Neither changes `A`.

:::{note}
`STensor` defines no `@` operator; call {func}`~scorch.matmul`. It has no `.ndim`
or `.nnz`: use `.dim()`, and `.values.numel()` for the number of stored values.
`.shape` is the shape in storage order, which differs from the logical shape
(`.logical_shape`) when the mode order is not the identity.
:::

See {doc}`/user_guide/sparse_tensors` for constructors, conversions and the
storage arrays.

---

## Formats

A format gives one level type per tensor mode, outermost first. A dense level
stores nothing but its size. A compressed level stores, for each position of the
level above it, the range of its children (`pos`) and their coordinates (`crd`). A
coordinate level stores one coordinate per stored entry.

| Letter | Level type | Stores |
|:------:|:-----------|:-------|
| `d` | dense | only the size of the mode |
| `s` or `c` | compressed | `pos` and `crd` arrays |
| `o` | coordinate | one coordinate per stored entry |

A fourth level type, `singleton`, is parsed but reserved: generated kernels support
dense, compressed and coordinate levels. It has no one-letter name.

| String | Level types | Common name |
|:------:|:------------|:------------|
| `"dd"` | dense, dense | dense matrix |
| `"ds"` | dense, compressed | CSR |
| `"ss"` | compressed, compressed | DCSR (doubly compressed) |
| `"oo"` | coordinate, coordinate | COO |

Pass a format to `to_sparse`, or to `einsum` and `matmul` as `format=`. A format
can be a string with one letter per mode, a comma-separated string, a list of level
names or a `TensorFormat`. Printing a format gives the comma-separated form:

```python
from scorch import TensorFormat

print(TensorFormat("ds"), TensorFormat("d,s"), TensorFormat(["dense", "compressed"]))
# d,s d,s d,s

B = scorch.from_torch(torch.eye(4), "B").to_sparse("ss")    # DCSR
print(B.format)                                             # s,s
```

`A.change_mode_order([1, 0])` stores a CSR matrix by columns instead, which is CSC;
it changes `A` in place. The format decides the loops of the generated kernel: a
dense level is a counted loop over the mode's size, and a compressed or coordinate
level is a loop over the stored coordinates. See {doc}`/user_guide/format_system`
for every level type and constructor.

---

## Compilation and caching

The first call for a new combination of operation, formats and dtype compiles a
kernel: the operation is written in concrete index notation, scheduled,
lowered with iteration lattices to C++ with OpenMP, and compiled with
`-O3 -march=native -ffast-math -funroll-loops`. The shared library is cached in
memory and on disk under `TORCH_EXTENSIONS_DIR`, so a later call with the same
combination, including one in a new process, loads it without compiling. The
kernel holds no operand extents, so a call at another shape loads it as well,
after scheduling and code generation run again (a few tens of milliseconds on an
Apple M5 Max). Shapes still steer some of the compiler's choices, such as the
scheduler's cost estimates and how a conversion sizes its position arrays, and a
shape that changes one of them gives a different kernel.

```python
M = torch.where(torch.rand(1024, 1024) < 0.01, torch.rand(1024, 1024), 0.0)
X = torch.rand(1024, 64)

S = scorch.from_torch(M, "S").to_sparse("ss")        # compiles a conversion kernel
Y = scorch.einsum("ij,jk->ik", S, X, format="dd")    # compiles the product kernel
Y = scorch.einsum("ij,jk->ik", S, X, format="dd")    # runs the cached kernel

assert torch.allclose(Y.to_torch(), M @ X, atol=1e-3, rtol=1e-3)
```

Tests and examples compare each result with a PyTorch reference using
`torch.allclose(..., atol=1e-3, rtol=1e-3)`.

See {doc}`/compiler/pipeline` for each stage of the compiler.

---

## How a call is dispatched

{func}`~scorch.matmul` tries three paths in order and takes the first that applies:

```{mermaid}
flowchart TD
    call["matmul(a, b)"] --> dense{both operands<br/>dense?}
    dense -- yes --> torch["torch.matmul"]
    dense -- no --> prebuilt{hand-written kernel<br/>for these formats and dtype?}
    prebuilt -- yes --> hand["scorch_ops kernel<br/>(e.g. CSR × dense SpMM)"]
    prebuilt -- no --> jit["compiler<br/>(generated, compiled and cached C++)"]
```

1. **Both operands dense.** The product goes to `torch.matmul`.
2. **Hand-written kernel.** CSR × dense, CSR × vector, CSR × CSR, COO × dense and
   COO × COO products, at the dtypes the `scorch_ops` extension has kernels for,
   run that kernel.
3. **Compiler.** Every other product goes to the compiler.

{func}`~scorch.einsum` sends a call whose operands and result are all dense to
`torch.einsum`. It runs a hand-written kernel for one SDDMM case
(`"ij,ik,jk->ij"` with a float32 COO mask and dense factors) and compiles
everything else.

:::{admonition} Autotuning
:class: tip
For CSR × dense SpMM, the autotune level sets how a tiling is selected: `off`
(the default), `analytic`, `balanced`, `max` or `learned`. A tiled kernel is
considered only when the dense operand is larger than the last-level cache and the
sparse operand has enough nonzeros per column on average. See
{doc}`/user_guide/autotuning`.
:::

---

## Next steps

- {doc}`/getting_started/quickstart`: sparse products on PyTorch tensors and on
  Scorch tensors.
- {doc}`/user_guide/sparse_tensors`: the `STensor` type in detail.
- {doc}`/user_guide/format_system`: every level type and format string.
- {doc}`/compiler/pipeline`: how a call becomes a compiled kernel.
