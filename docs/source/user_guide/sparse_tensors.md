# Sparse tensors

{class}`~scorch.STensor` is Scorch's tensor type. It holds a format, a flat array
of stored values, and the index arrays of each level. Code written with
`import scorch as torch` does not need it: `matmul` and `einsum` accept PyTorch's
own sparse tensors. Build an `STensor` to store a tensor in a format other than CSR
or COO, to read its arrays, or to work with the result of `einsum`.

This page covers building an `STensor`, converting it between formats, reading its
contents, gradients, and returning to PyTorch. {doc}`The format system
</user_guide/format_system>` explains the format strings (`"ds"` is CSR, `"oo"` is
COO), and {doc}`operations </user_guide/operations>` covers `matmul` and `einsum`.

:::{note}
`STensor` is CPU only: `to(device)` for another device raises
`NotImplementedError`. Values can be float32, float64, float16, bfloat16, complex64,
complex128, int32, int64, int8 or uint8 ([Value dtypes](#value-dtypes)); any other
dtype raises `TensorValidationError` (code `dtype_unsupported`). Index arrays are
int32 or int64.
:::

## A quick tour

```python
import torch
import scorch

dense = torch.tensor([[0., 2., 0.],
                      [1., 0., 3.]])

A = scorch.from_csr(dense.to_sparse_csr(), name="A")   # CSR

print(A.shape)                      # (2, 3)
print(A.format)                     # d,s
print(A.values.tolist())            # [2.0, 1.0, 3.0]

back = A.to_torch()                 # a torch.sparse_csr tensor
assert torch.equal(back.to_dense(), dense)
```

The examples on this page write `import torch` and `import scorch` so that the
library of each name is clear, as the tutorials do. Code written for PyTorch can
instead use `import scorch as torch`, described in
[PyTorch interop](#pytorch-interop-and-the-shim) below.

## Construction

Build an `STensor` with one of four functions. Each validates its input and raises a
subclass of `scorch.ScorchError` on a malformed one.

| Function | Accepts | Format of the result |
|---|---|---|
| {func}`~scorch.from_torch` | a dense, COO, CSR, CSC, BSR or BSC `torch.Tensor` | follows the input's layout |
| {func}`~scorch.from_coo` | a COO `torch.Tensor`, or `indices`, `values` and `shape` | all coordinate (`"oo"` for a matrix) |
| `scorch.from_csr` | a 2-D CSR `torch.Tensor` | `"ds"` |
| `scorch.from_components` | a shape, a format, the index arrays of each level, and the values | the format given |

### `from_torch`

`from_torch(tensor, name=None, mode_order=None)` reads the format from the
tensor's layout: every mode dense for a dense tensor, every mode coordinate for a
COO tensor, `"ds"` for a CSR tensor, and `"ds"` in mode order `[1, 0]` for a CSC
tensor. A COO tensor is coalesced first. A BSR or BSC tensor gives
`scorch.bsr(blocksize)` or `scorch.bsc(blocksize)`, with its batch and dense dimensions,
and `to_torch()` returns it in the same layout. `to_sparse_bsr(blocksize)` and
`to_sparse_bsc(blocksize)` convert an `STensor` to those formats
({doc}`/user_guide/format_system` describes block formats).

```python
import torch, scorch

d = scorch.from_torch(torch.arange(12, dtype=torch.float32).reshape(3, 4), "D")
assert str(d.format) == "d,d"

csr = torch.tensor([[0., 2., 0.], [1., 0., 3.]]).to_sparse_csr()
c = scorch.from_torch(csr, "C")
assert str(c.format) == "d,s"

i = torch.tensor([[0, 1, 1], [2, 0, 2]])
v = torch.tensor([3., 4., 5.])
o = scorch.from_torch(torch.sparse_coo_tensor(i, v, (2, 3)), "O")
assert str(o.format) == "o,o"
```

`name` is a label stored with the tensor; it defaults to `"tensor"`.

`mode_order` is a permutation of the modes. The input is stored as
`tensor.permute(*mode_order)`, and the permutation is recorded so that `to_torch`
returns the tensor in its original order. This stores a matrix by columns:

```python
t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
m = scorch.from_torch(t, "M", mode_order=[1, 0])
assert m.shape == (3, 2)                # shape in storage order
assert m.logical_shape == (2, 3)        # shape in the original order
assert torch.equal(m.to_torch(), t)
```

A CSR input accepts only the identity mode order (`TensorLayoutError`, code
`csr_mode_order_unsupported`). To store a CSR matrix by columns, call
`change_mode_order([1, 0])` on the `STensor` (see [Conversion](#conversion)).

### `from_coo`

`from_coo` builds an all-coordinate tensor of any order, from a PyTorch COO tensor or
from raw arrays. Pass `name` as a keyword: the second positional parameter is
`indices`.

```python
i = torch.tensor([[0, 1, 1], [2, 0, 2]])   # shape [ndim, nnz]
v = torch.tensor([3., 4., 5.])             # shape [nnz]

a = scorch.from_coo(torch.sparse_coo_tensor(i, v, (2, 3)), name="S")
b = scorch.from_coo(indices=i, values=v, shape=(2, 3), name="S")

assert str(a.format) == "o,o"
assert torch.equal(a.to_torch().to_dense(), b.to_torch().to_dense())
```

A PyTorch COO tensor's repeated coordinates are summed, as PyTorch defines them. Raw
arrays that repeat a coordinate raise `RepeatedCoordinateError` (code
`coo_repeated_coordinate`). Raw arrays are sorted into int64 arrays of Scorch's own.

### `from_csr`

`from_csr(csr_matrix, name=None)` takes a 2-D CPU CSR tensor and gives the same
result as `from_torch` on it:

```python
dense = torch.tensor([[0., 2., 0.], [1., 0., 3.]])
W = scorch.from_csr(dense.to_sparse_csr(), "W")
assert str(W.format) == "d,s"
assert torch.equal(W.to_torch().to_dense(), dense)
```

### `from_components`

`from_components(shape, format, mode_indices, values, *, name=None,
mode_order=None, index_dtype=None, requires_grad=False)` builds a tensor from its
arrays, given per level as on {doc}`the format system </user_guide/format_system>`
page: `[]` for a dense level, `[pos, crd]` for a compressed level, `[crd]` for a
coordinate level. It copies the arrays and checks every invariant of the format.

```python
D = scorch.from_components(
    (2, 3), "ss",
    [[torch.tensor([0, 2]), torch.tensor([0, 1])],          # rows: pos, crd
     [torch.tensor([0, 1, 3]), torch.tensor([1, 0, 2])]],   # columns: pos, crd
    torch.tensor([2., 1., 3.]), name="D")
assert torch.equal(D.to_torch().to_dense(), dense)   # DCSR: torch.sparse_coo
```

:::{note}
Index arrays keep their int32 or int64 dtype, which `A.index_dtype` reports. Native
kernels read int32 arrays in place and int64 arrays through an int32 copy that
Scorch range-checks and owns. `A.index.mode_indices` returns copies of the arrays,
and Scorch never writes into an index array it was given. The arrays themselves can
be the caller's: see
[Index arrays must not change after construction](#index-arrays-must-not-change).
:::

(index-arrays-must-not-change)=
### Index arrays must not change after construction

`from_torch`, `from_csr`, and `from_coo` given a PyTorch sparse tensor keep that
tensor's index arrays instead of copying them, as PyTorch does:
`torch.sparse_csr_tensor(crow, col, values)` keeps `crow` and `col`, and so does an
`STensor` built from it. `from_components`, and `from_coo` given raw arrays, copy
them. A PyTorch COO tensor flagged coalesced whose coordinates are out of order, as
`permute` can leave one, is sorted into arrays of Scorch's own.

The index arrays must therefore not change after construction, except through writes
Scorch can see. It sees every write that moves PyTorch's version counter
(`tensor._version`): an in-place torch operation on the array, on a view of it, or
through the accessors (`crow_indices()`, `col_indices()`, `indices()`) of the PyTorch
sparse tensor you built the `STensor` from or passed to `scorch.matmul`. After such a
write the next call checks the indices again (an invalid index raises an error), and
a call plan cached before the write is not used.

Scorch cannot see a write that moves no counter it holds:

| Write | Why it is not seen |
|---|---|
| inside `torch.inference_mode()` | inference tensors have no version counter; checking again there would add an O(nnz) scan to every inference call |
| through `.data`, or a tensor made with `set_()` | the alias has a version counter of its own |
| through a NumPy array (`.numpy()`, `torch.from_numpy`) or a raw pointer | NumPy and raw writes move no counter |
| through the accessors of a different PyTorch sparse tensor built on the same arrays | its counter is shared with no tensor Scorch holds |

After such a write a result can be wrong. Kernels read int32 index arrays in place,
so an invalid int32 index written this way can make a kernel read memory out of
bounds. Int64 index arrays are read through Scorch's
checked copy, so the result is computed from the old indices instead. To change a
sparse structure, build a new tensor.

## Conversion

`to_dense` and `to_sparse` return `STensor`s. `to_torch` returns a dense
`torch.Tensor`.

### `to_torch`

```python
A = scorch.from_csr(torch.tensor([[0., 2.], [1., 0.]]).to_sparse_csr(), "A")
back = A.to_torch()                         # torch.sparse_csr, over A's arrays
assert back.layout == torch.sparse_csr
dense = A.to_torch(layout=torch.strided)    # a dense copy
assert str(A.format) == "d,s"               # A is unchanged
```

`to_torch` returns the PyTorch tensor that stores what the format stores: a strided
tensor for a dense format, `torch.sparse_csr` for CSR, `torch.sparse_csc` for CSC, and
`torch.sparse_coo` for every other sparse format (COO, DCSR, CSF, or any format in a
permuted mode order), with every stored entry, explicitly stored zeros included. The
result is in the original mode order. A dense, CSR or CSC result, and the values of a
COO result, share memory with the `STensor`, as `from_torch` shares a PyTorch
tensor's arrays.

`layout=` asks for another layout: `torch.strided` for a dense copy, or
`torch.sparse_coo`, `torch.sparse_csr` or `torch.sparse_csc`. `to_torch` leaves the
`STensor` as it is; `to_dense()` and `to_sparse()` convert it.

### `to_dense` and `to_sparse`

```python
s = scorch.from_csr(torch.tensor([[0., 5.], [0., 0.]]).to_sparse_csr(), "S")

d = s.to_dense()                    # a new all-dense STensor
assert isinstance(d, scorch.STensor) and d.format.is_dense()
assert str(s.format) == "d,s"       # s is unchanged

r = s.to_sparse("ss")               # converts s itself to DCSR and returns it
assert r is s
assert str(s.format) == "s,s"
```

`to_dense(fmt=None, in_place=False)` returns a new tensor unless `in_place=True`.
`to_sparse(fmt=None)` has no `in_place` flag: it always converts the tensor itself
and returns it. Without `fmt`, `to_sparse` makes every level compressed.

Converting a matrix or higher-order tensor runs a generated C++ kernel. The first
conversion of each combination of formats and dtype compiles one, which takes
several seconds. The kernel holds no extents, so a later conversion between the
same formats and dtype loads it from the in-memory or on-disk cache, at other
shapes too, unless the shape changes how the conversion sizes its position arrays.

### `change_mode_order`

`change_mode_order(mode_order)` stores the tensor in a new mode order, converting
the tensor itself and returning it. It keeps the format string, so a CSR tensor
given `[1, 0]` becomes CSC:

```python
t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
a = scorch.from_torch(t, "A")
a.change_mode_order([1, 0])
assert a.shape == (3, 2)
assert torch.equal(a.to_torch(), t) # to_torch returns the original order
```

## Value dtypes

Every operation takes values of float32, float64, float16, bfloat16, complex64,
complex128, int32, int64, int8 and uint8.

- **float16 and bfloat16** are computed and accumulated in float32, and each value of
  the result is rounded once to the nearest float16 or bfloat16 value (ties to even),
  as PyTorch computes its dense CPU kernels. A sum of 4096 float16 ones is 4096, where
  a float16 accumulator would stop at 2048.
- **complex64 and complex128** are computed in their own precision. Gradients follow
  PyTorch's convention for complex values: for `C = A @ B`, `B` receives
  $A^{\mathsf H} G$, the conjugate transpose of `A` times the gradient of `C`.

`to(dtype)` converts the stored values as `torch.Tensor.to` does and keeps the
structure; `half()`, `bfloat16()`, `float()`, `double()`, `cfloat()` and `cdouble()`
are its shorthands. `conj()`, `conj_physical()`, `abs()`, `.real` and `.imag` map the
stored values as PyTorch's methods of the same names do (`abs()`, `.real` and `.imag`
of complex values are real). Operations with no definition for complex values (a
softmax, `relu`) raise `ComplexValuesUnsupportedError`.

```python
A = scorch.from_torch(torch.rand(64, 64) * (torch.rand(64, 64) < 0.1), "A").to_sparse("ds")
H = A.half()                              # float16 values, same structure
x = torch.rand(64, dtype=torch.float16)
y = scorch.matmul(H, x)                   # float16 result

Z = A.cfloat() * (1 + 2j)                 # complex64 values
assert torch.equal(Z.conj().imag.to_torch(layout=torch.strided),
                   -Z.imag.to_torch(layout=torch.strided))
```

## Inspection

`repr` and `str` of an `STensor` are the word `Tensor`. Read its contents through
these members:

| Member | Returns |
|---|---|
| `.shape`, `.physical_shape` | the extents in storage order |
| `.logical_shape` | the extents in the original mode order |
| `.dim()` | the number of modes |
| `.dtype`, `.device` | the value dtype and the device (always CPU) |
| `.format` | the {class}`~scorch.TensorFormat` |
| `.mode_order` | the original mode stored at each storage position |
| `.index_dtype` | int32 or int64 |
| `.values` | the 1-D tensor of stored values, in storage order |
| `.index` | a `TensorIndex`: the format, `mode_indices` and mode order |
| `.has_index` | whether the storage carries an index |
| `.layout`, `.metadata` | immutable records of the above |
| `.name` | the tensor's name |
| `.requires_grad`, `.grad` | see [Gradients](#gradients) |

```python
from scorch import LevelType

A = scorch.from_csr(torch.tensor([[0., 2., 0.],
                                  [1., 0., 3.]]).to_sparse_csr(), "A")

print(A.shape)                       # (2, 3)
print(A.dim())                       # 2
print(A.dtype)                       # torch.float32
print(A.index_dtype)                 # torch.int64
print(A.name)                        # A
print(A.format)                      # d,s
assert A.format.get_level_types() == [LevelType.DENSE, LevelType.COMPRESSED]

print(A.values.tolist())             # [2.0, 1.0, 3.0]
print([[t.tolist() for t in level] for level in A.index.mode_indices])
# [[], [[0, 1, 3], [1, 0, 2]]]
```

For CSR, `mode_indices` is `[[], [pos, crd]]`: the dense row level stores no arrays,
and the compressed column level stores the row pointers (`pos`) and the column
indices (`crd`). A COO tensor stores one `[crd]` per level. `A.index_dtype` is int64
here because the arrays are PyTorch's.

`STensor` has no `nnz`, `ndim`, `T`, `size()`, `numel()` or indexing (`A[0]`).
`A._nnz()` returns the number of stored values, and `copy()` and `clone()` return an
independent copy.

## Gradients

An `STensor` takes part in autograd when its values require grad. `matmul` and
`einsum` record their products, and `A.grad` is an `STensor` over `A`'s index arrays
that holds the gradient of each stored value. A call whose derivative Scorch does not
compute still runs, and raises a `NotImplementedError` subclass if `backward` asks
for a gradient through it.

```python
A = scorch.from_csr(torch.tensor([[0., 2., 0.],
                                  [1., 0., 3.]]).to_sparse_csr(), "A")
A.requires_grad_()
X = torch.rand(3, 4, requires_grad=True)

scorch.matmul(A, X).sum().backward()
print(A.grad.format)                 # d,s
print(X.grad.shape)                  # torch.Size([3, 4])
```

`detach()`, `is_leaf` and `grad_fn` behave as they do on a `torch.Tensor`.

## Elementwise arithmetic

`+`, `-`, `*`, `/`, `//` and unary `-` work on `STensor`s with PyTorch's broadcasting
and type promotion, as do the methods `add`, `sub`, `mul`, `div` and their in-place
forms `add_`, `sub_`, `mul_`, `div_`. The other operand can be an `STensor`, a
`torch.Tensor` (dense, COO, CSR or CSC) or a Python number.

```python
A = scorch.from_torch(torch.rand(4, 4), "A").to_sparse("ds")
b = torch.rand(4)                    # broadcast along A's rows

C = A + b
assert torch.allclose(C.to_torch(layout=torch.strided),
                      A.to_torch(layout=torch.strided) + b,
                      atol=1e-3, rtol=1e-3)
D = A.add(A, alpha=2.0)              # A + 2 A
E = A * 3.0                          # scales the stored values
```

- **Sums** (`+`, `-`, `add`, `sub`) run one generated kernel that stores the union of
  the operands' structures, each broadcast to the result's shape. An operand of extent 1
  along a mode is read without that mode's index, so no value is copied to broadcast it.
- **Products** (`*`, `mul`) store the intersection of the structures. A number or a
  0-d tensor scales the stored values and keeps the structure.
- **Division** (`/`, `//`, `div`) takes a number or a 0-d tensor as the divisor. A
  divisor of rank one or more, and a sparse divisor, raise an error: the quotient would
  not be zero at the dividend's implicit zeros.
- **The result** is an `STensor` with the format and mode order of the first operand of
  the result's shape, unless `format=` (`output_format=`) or `output_mode_order=` names
  them: `A.add(B, format="dd")`. Its dtype is `torch.result_type` of the operands.
- **In place**, an operand that would broadcast the tensor to a larger shape raises an
  error, as in PyTorch.
- **Gradients** flow to every operand, summed over the modes it was broadcast along.

The shape methods broadcasting is made of move no value: `squeeze` and `unsqueeze`
remove and insert modes of extent 1, and the values keep their history.
`broadcast_to`, `expand` and `expand_as` compute a new tensor, because a sparse format
stores an entry once per coordinate:

```python
v = scorch.from_torch(torch.rand(1, 4), "v").to_sparse("ds")
assert v.squeeze(0).shape == (4,)
assert v.expand(3, 4).shape == (3, 4)
```

Under `import scorch as torch`, `torch.add` and the other functions of these names are
PyTorch's; call the operators or methods on an `STensor`. PyTorch's own `+` and `-` of
its sparse tensors run Scorch's kernels too ({ref}`torch-sparse-addition`).

## Products are functions

`STensor` defines no `@` operator. Call {func}`~scorch.matmul` or
{func}`~scorch.einsum`:

```python
A = scorch.from_torch(torch.rand(64, 128).to_sparse_csr(), "A")
B = scorch.from_torch(torch.rand(128, 32), "B")

C = scorch.matmul(A, B)              # a dense torch.Tensor
# A @ B raises TypeError
```

`matmul` returns a dense result as a `torch.Tensor` and a sparse result as an
`STensor`; `einsum` with a sparse operand returns an `STensor`. {doc}`Operations
</user_guide/operations>` lists the return type of each call and checks each product
against a PyTorch reference.

(pytorch-interop-and-the-shim)=
## PyTorch interop

The `scorch` module defines a module-level `__getattr__` that returns `torch`'s
attribute for any name Scorch does not define:

```python
def __getattr__(name):
    return getattr(torch, name)
```

So `scorch.relu`, `scorch.nn` and `scorch.zeros` are PyTorch's own objects:

```python
assert scorch.relu is torch.relu
assert scorch.nn is torch.nn
```

A name Scorch does define is Scorch's. Under `import scorch as torch` that makes
`torch.matmul` and `torch.einsum` Scorch's, along with these names:

- `torch.set_num_threads` is `scorch.set_num_threads`, which sets the thread count
  of PyTorch and of Scorch's kernels.
- `torch.sparse` is `scorch.sparse`. It defines `spsolve` and returns `torch.sparse`'s
  object for every other name, so `torch.sparse.mm` is PyTorch's.

Every other name is PyTorch's, including `torch.compile`, `torch.utils` and
`torch.autograd`. Scorch's `torch.fx`-based fusion decorator is `scorch.fuse`
({doc}`/user_guide/scorch_fuse`), a name PyTorch does not have.

Scorch's own constructors are available under the alias too:

```python
import scorch as torch

x = torch.relu(torch.randn(8, 8))                   # PyTorch's relu and randn
A = torch.from_torch(torch.eye(8).to_sparse_csr())  # Scorch's from_torch: a CSR STensor
y = torch.matmul(A, x)                              # Scorch's matmul: a dense torch.Tensor
```

To return a result to PyTorch, call `.to_torch()` on an `STensor`:

```python
import torch, scorch

A = scorch.from_torch(torch.rand(4, 4), "A")
B = scorch.from_torch(torch.rand(4, 4), "B")

dense_C = (A + B).to_torch()        # a dense torch.Tensor
loss = dense_C.sum()
```

:::{tip}
Scorch's tests compare each result with a dense PyTorch reference using
`torch.allclose(result, reference, atol=1e-3, rtol=1e-3)`. Do the same to check a
sparse computation: convert with `.to_torch(layout=torch.strided)` and compare.
:::

## See also

- {doc}`The format system </user_guide/format_system>`: level types, format
  strings, and the arrays of CSR, DCSR and COO.
- {doc}`Operations </user_guide/operations>`: `matmul`, `einsum`, output formats
  and return types.
- {doc}`API · Tensors </api/tensors>`: the {class}`~scorch.STensor` and
  {class}`~scorch.TensorFormat` reference.
