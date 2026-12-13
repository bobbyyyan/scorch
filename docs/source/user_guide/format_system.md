# The format system

A format gives one level type per tensor mode, outermost first. The level type says
which arrays the mode stores, and the compiler reads it to decide which loop to emit
for that mode. Scorch uses the level-format model of the TACO compiler
([Chou, Kjolstad and Amarasinghe, OOPSLA 2018](https://doi.org/10.1145/3276493)):
CSR, DCSR, COO and dense storage are all sequences of level types.

This page lists the level types and the strings that name them, shows the arrays
Scorch stores for one matrix in four formats, and covers how formats are declared,
assigned by the constructors, inferred for results, and turned into loops.

## Level types

`scorch.LevelType` has four members.

| Level type | Letter | What the level stores | How a kernel iterates it |
|---|---|---|---|
| `DENSE` | `d` | Nothing but its size. | Every coordinate from `0` to `size - 1`. The position is `p = p_parent * size + i`. |
| `COMPRESSED` | `s` or `c` | A `pos` array with one entry per position of the level above, plus one, and a `crd` array with one coordinate per stored child. | Positions `pos[p_parent]` to `pos[p_parent + 1] - 1`, reading the coordinate `crd[p]`. |
| `COORDINATE` | `o` | A `crd` array with one coordinate per stored entry, and no `pos` array. | Positions in order. Consecutive equal coordinates of an outer coordinate level form one iteration, and the next level visits the entries of that run. |
| `SINGLETON` | none | Parsed only. | Storage, `to_sparse` and `einsum` refuse it; see [Limitations](#limitations). |

A dense level visits every coordinate. Compressed and coordinate levels visit only
the coordinates that are stored.

## Format strings

Every function that takes a format (`TensorFormat`, `to_sparse`, `to_dense`, and the
`format=` keyword of `matmul` and `einsum`) reads it with the same parser,
`scorch.parse_format`. It accepts these names for each level type:

| Level type | Accepted names |
|---|---|
| `DENSE` | `"d"`, `"dense"` |
| `COMPRESSED` | `"s"`, `"c"`, `"compressed"`, `"sparse"` |
| `COORDINATE` | `"o"`, `"coordinate"`, `"coord"` |
| `SINGLETON` | `"singleton"`, `"single"` |

A format can be written in any of these forms:

- A compact string with one letter per mode: `"ds"`. `s` and `c` are the same level
  type, so `"dc"` is also CSR. `SINGLETON` has no letter.
- A string that is one whole name is one mode: `"dense"`, `"sparse"`, `"singleton"`.
- A comma-separated string: `"d,s"` or `"dense,compressed"`.
- A list or tuple whose items are names, `LevelType` members or `LevelFormat`
  objects: `["dense", "compressed"]`.
- A `TensorFormat`, a single `LevelFormat` or a single `LevelType`.

Case and surrounding spaces are ignored. An unknown name raises
`TensorFormatError` with code `level_format_unknown`. `str()` of a format joins its
letters with commas (`str(TensorFormat("ds"))` is `"d,s"`), and that string parses
back to the same format.

## One matrix in four formats

The 4 × 6 matrix below has 7 nonzeros and an empty row (row 1). The script stores it
in each of the four common formats and prints the arrays Scorch keeps.
`A.index.mode_indices` lists the arrays of each level: `[]` for a dense level,
`[pos, crd]` for a compressed level and `[crd]` for a coordinate level.

```python
import torch
import scorch

dense = torch.tensor([[1., 0., 0., 2., 0., 0.],
                      [0., 0., 0., 0., 0., 0.],
                      [0., 3., 4., 0., 0., 5.],
                      [6., 0., 0., 0., 7., 0.]])

def arrays(A):
    return [[a.tolist() for a in level] for level in A.index.mode_indices]

for fmt in ["dd", "ds", "ss", "oo"]:
    A = scorch.from_torch(dense, "A").to_sparse(fmt)
    print(A.format, arrays(A), A.values.tolist())
```

The output, one format per line:

```text
d,d [[], []] [1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 5.0, 6.0, 0.0, 0.0, 0.0, 7.0, 0.0]
d,s [[], [[0, 2, 2, 5, 7], [0, 3, 1, 2, 5, 0, 4]]] [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
s,s [[[0, 3], [0, 2, 3]], [[0, 2, 5, 7], [0, 3, 1, 2, 5, 0, 4]]] [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
o,o [[[0, 0, 2, 2, 2, 3, 3]], [[0, 3, 1, 2, 5, 0, 4]]] [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
```

| String | Name | Rows (level 1) | Columns (level 2) | Values |
|---|---|---|---|---|
| `"dd"` | dense | size 4 | size 6 | all 24 entries, row-major |
| `"ds"` | CSR | size 4 | `pos = [0, 2, 2, 5, 7]`, `crd = [0, 3, 1, 2, 5, 0, 4]` | the 7 nonzeros |
| `"ss"` | DCSR | `pos = [0, 3]`, `crd = [0, 2, 3]` | `pos = [0, 2, 5, 7]`, `crd = [0, 3, 1, 2, 5, 0, 4]` | the 7 nonzeros |
| `"oo"` | COO | `crd = [0, 0, 2, 2, 2, 3, 3]` | `crd = [0, 3, 1, 2, 5, 0, 4]` | the 7 nonzeros |

- **CSR.** The entries of row `i` are at positions `pos[i]` to `pos[i + 1] - 1` of the
  column level. Row 1 is empty, so `pos[1]` and `pos[2]` are both 2.
- **DCSR.** The row level stores only the three nonempty rows (0, 2 and 3), so the
  column level's `pos` has one entry per stored row, plus one. An empty row costs
  nothing, which matters for matrices with many empty rows.
- **COO.** Each level stores one coordinate per entry. Entries are sorted by row,
  then column; Scorch refuses COO arrays out of that order
  (`coo_coordinates_unordered`).

The values array is in storage order in every format. Index arrays built by
`to_sparse` are int32; a tensor built from a PyTorch sparse tensor keeps that tensor's
int64 arrays (see {doc}`/user_guide/sparse_tensors`).

## Other formats

**A dense level below a compressed one.** `"sd"` stores the nonempty rows of the
matrix above in full: the row level is `pos = [0, 3]`, `crd = [0, 2, 3]`, and the
values array holds 3 × 6 = 18 values, zeros included.

**Higher-order tensors** take one letter per mode. A 3-D COO tensor from PyTorch is
`"ooo"`, and `"dss"` stores a dense first mode over two compressed modes:

```python
T = torch.zeros(2, 3, 4)
T[0, 1, 2], T[1, 0, 3], T[1, 2, 0] = 1., 2., 3.

T3 = scorch.from_torch(T, "T").to_sparse("dss")
print(T3.format, arrays(T3))
# d,s,s [[], [[0, 1, 3], [1, 0, 2]], [[0, 1, 2, 3], [2, 3, 0]]]
```

**Vectors.** A 1-D tensor is `"d"`, `"s"` or `"o"`. `to_sparse` on a dense vector
builds its sparse level directly, without compiling a kernel.

**CSC** is CSR stored in mode order `[1, 0]`: the format is `"ds"` and the first
stored mode is the column mode. `scorch.from_torch` gives a PyTorch CSC tensor this
form, sharing its arrays, and `change_mode_order([1, 0])` converts a CSR tensor to
it:

```python
B = scorch.from_torch(dense, "B").to_sparse("ds")
B.change_mode_order([1, 0])
print(B.format, B.mode_order, B.shape, B.logical_shape)
# d,s (1, 0) (6, 4) (4, 6)
print(arrays(B), B.values.tolist())
# [[], [[0, 2, 3, 4, 5, 6, 7], [0, 3, 2, 2, 0, 3, 2]]] [1.0, 6.0, 3.0, 4.0, 2.0, 7.0, 5.0]
```

`shape` is the shape in storage order and `logical_shape` the shape in the original
mode order. `to_torch()` returns the tensor in its logical order.

**Block formats** split each dimension into blocks, store the coordinates of the blocks
with the level types above, and store each block in full. A block format prints as a
map from the tensor's dimensions to its levels: each level after the arrow is an
expression of the dimensions and a level type, so `d0 // 2 : d` is a dense level of
block rows and `d0 % 2 : d` a dense level of the rows inside a block. `TensorFormat`
parses that text back. Two calls write one:

- `TensorFormat.blocked(level_types, block_shape)` takes one level type per dimension
  for the coordinates of the blocks: `"ds"` gives BSR, `"ss"` doubly compressed blocks
  and `"oo"` a COO list of blocks. `inner="column"` stores each block column-major.
- `scorch.bsr(blocksize)` and `scorch.bsc(blocksize)` are PyTorch's BSR and BSC
  layouts, with `batch_dim` leading dense dimensions, `dense_dim` trailing ones and
  `inner="column"` for column-major blocks.

```python
from scorch import TensorFormat

A = torch.tensor([[1., 2., 0., 0., 0., 0.],
                  [3., 4., 0., 0., 0., 0.],
                  [0., 0., 0., 0., 5., 6.],
                  [0., 0., 0., 0., 7., 8.]])
S = scorch.from_torch(A.to_sparse_bsr((2, 2)))
print(S.format)
# (d0, d1) -> (d0 // 2 : d, d1 // 2 : s, d0 % 2 : d, d1 % 2 : d)
assert S.format == scorch.bsr((2, 2)) == TensorFormat.blocked("ds", (2, 2))
assert S.to_torch().layout == torch.sparse_bsr
```

A dimension need not be a multiple of its block size. Matrices in PyTorch's block
layouts (BSR or BSC, row- or column-major blocks, float32 or float64 values, a shape
that is a multiple of the block size) run Scorch's block kernels for `A @ X`, `X @ A`
and their gradients, `A + B`, `A - B` and `A * B` of two such matrices, `A * D` for a
dense `D`, `to_dense()` and `to_torch()`; `A * c`, `A / c` and `-A` run on the stored
values in every block format. Any other block operand is converted to the format
without blocks, its stored zeros kept, and computed there.

## Declaring formats

```python
from scorch import TensorFormat, LevelFormat, LevelType

csr = TensorFormat("ds")
assert csr == TensorFormat(["dense", "compressed"])
assert csr == TensorFormat("d,s")
assert csr == TensorFormat([LevelFormat(LevelType.DENSE), LevelFormat("c")])

print(repr(csr))                      # TensorFormat('d,s')
print(csr.get_level_types())          # [<LevelType.DENSE: 'd'>, <LevelType.COMPRESSED: 's'>]
print(csr.get_order())                # 2
print(csr.is_dense())                 # False
print(TensorFormat("dd").is_dense())  # True
```

`TensorFormat` and `LevelFormat` are immutable. Equal formats compare equal and
hash equally, so they can be used as dictionary keys. `get_level_formats()` returns a
tuple of `LevelFormat`, `get_level_types()` a list of `LevelType`, `get_order()` the
number of modes, and `is_dense()` is `True` when every level is dense.
`serialize()` gives a JSON string of the format.

## Formats assigned by the constructors

| Call | Format of the result |
|---|---|
| `scorch.from_torch` on a dense tensor | all dense: `"dd"` for a matrix |
| `scorch.from_torch` on a COO tensor, `scorch.from_coo` | all coordinate: `"oo"` for a matrix |
| `scorch.from_torch` on a CSR tensor, `scorch.from_csr` | `"ds"` |
| `scorch.from_torch` on a 2-D CSC tensor | `"ds"` in mode order `[1, 0]` |
| `scorch.from_torch` on a BSR or BSC tensor | `scorch.bsr(blocksize)` or `scorch.bsc(blocksize)`, with its batch and dense dimensions |
| `scorch.from_components` | the format passed in |
| `A.to_sparse(fmt)` | `fmt`; all compressed when `fmt` is omitted |
| `A.to_sparse_bsr(blocksize)`, `A.to_sparse_bsc(blocksize)` | `scorch.bsr(blocksize)`, `scorch.bsc(blocksize)` |
| `A.to_dense()` | all dense |

{doc}`/user_guide/sparse_tensors` covers each constructor and conversion.

## Output formats

`einsum` and `matmul` take the result's format as `format=` (`output_format=` is
the same keyword). Without one, `einsum` infers it one output mode at a time:

1. A mode is compressed if any operand stores its index in a compressed level, else
   coordinate if any operand stores it in a coordinate level, else dense.
2. A sparse level above a dense level is made dense.
3. If the result has a sparse level, the expression sums over an index, and an
   operand has the same indices as the result and a sparse level (the SDDMM pattern),
   every level becomes coordinate.
4. Coordinate levels left mixed with other level types become compressed.

```python
X = torch.rand(6, 3)
A = scorch.from_torch(dense, "A").to_sparse("ds")
C = scorch.from_torch(dense.T.contiguous(), "C").to_sparse("ds")

print(scorch.einsum("ij,jk->ik", A, X).format)                # d,d
print(scorch.einsum("ij,jk->ik", A, C).format)                # d,s
print(scorch.einsum("ij,jk->ik", A, X, format="ds").format)   # d,s
```

`matmul` returns a dense result as a `torch.Tensor`, so its format is visible only
for a sparse result. {doc}`/user_guide/operations` lists what each call returns.

## How level types drive iteration

The compiler emits a loop for each index variable. The level type of each operand
decides the loop's bounds, as in the first table on this page. When several operands
share an index, the iteration lattice
([Kjolstad et al., OOPSLA 2017](https://doi.org/10.1145/3133901)) combines their
levels:

- Dense operands only: one loop over the whole extent.
- One sparse operand: the loop visits its stored coordinates, and each dense operand
  is read at a computed position.
- Two sparse operands: the loop merges their coordinates. A product visits the
  coordinates stored in both (intersection); a sum visits those stored in either
  (union).

The output's level types decide how results are written. A dense output level is
written at a computed position. A compressed or coordinate output level has its `pos`
and `crd` arrays built by the kernel, so the requested output format changes the code
that writes the result as well as the loops. {doc}`/compiler/lowering` describes the
lowering in full.

## Limitations

- **Singleton.** `SINGLETON` parses, but tensor storage refuses it
  (`TensorLayoutError`, code `singleton_level_unsupported`), `to_sparse` refuses it,
  and `einsum` refuses a singleton output level (`CompileSpecError`).
- **Coordinate levels are not mixed with other level types.** `to_sparse` refuses a
  format such as `"so"` (code `unsupported_mixed_coordinate_hierarchy`).
- **A coordinate level leads a block format.** Storage refuses a block format with
  a coordinate level after another level (`TensorLayoutError`, code
  `blocked_coordinate_level_not_leading`).
- **The fill value is 0.** Unstored entries are zero; `TensorFormat` has no other
  fill value.

## See also

- {doc}`/user_guide/sparse_tensors`: building, inspecting and converting `STensor`s.
- {doc}`/api/formats`: the `TensorFormat`, `LevelFormat` and `LevelType` reference.
- {doc}`/compiler/lowering`: how level types become the loops of a generated kernel.
