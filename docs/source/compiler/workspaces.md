# Workspaces

A workspace is a temporary tensor that holds partial results of a computation
([Kjolstad et al., CGO 2019](https://doi.org/10.1109/CGO.2019.8661185)). In concrete
index notation it is a `Workspace` node: the `producer` of a `Where` writes it and
the `consumer` reads it (see {doc}`/compiler/index_notation`). Scorch's generated
kernels use three kinds: dense workspaces, scalar workspaces, and coordinate
workspaces for sparse results whose nonzero pattern is not known before the
computation.

## When the scheduler inserts a workspace

After choosing the loop order, `Scheduler.auto_schedule` calls
`should_insert_workspace`, and `insert_workspace` makes the change:

1. Find the reduction loop to replace: the last reduction loop in the order. For a
   sparse result, if the first loop after the outer loops that visit the result's
   levels in storage order is a reduction, that loop is replaced instead, so that
   each result coordinate is written once, after all its terms are summed.
2. The free variables after that loop are the workspace's dimensions. With none,
   the scheduler inserts no workspace. SpMV, $y_i = \sum_j A_{ij} x_j$, has no free
   variable after `j`; the generated SpMV writes a scalar workspace into its
   statement itself (below).
3. Replace the reduction loop with a `Where`. The producer is a copy of the loop with
   the assignment writing the workspace; the consumer is a copy with the assignment
   reading it.

The workspace is dense (format `"d"`) when it has one dimension and that dimension
indexes a dense level of the result. Otherwise it is a coordinate workspace (format
`"o…o"`). For a dense result the scheduler inserts a workspace only for one free
variable on a dense result level, and only when a loop will be strip-mined; without
strip-mining the kernel adds each product into the zero-filled result.

## Dense workspace

`einsum`'s kernel for a sparse matrix times a dense matrix with a dense result holds
two loop nests (see {doc}`/compiler/pipeline`). The one for 8 or fewer columns
strip-mines the column loop `j` by 8 and accumulates each strip in an 8-element array
before adding it to the result. This is that loop nest for one row `i`, from the
kernel the pipeline page builds, with the generated comments removed:

```cpp
for (int64_t j_out = 0; j_out < B1_size; j_out += kTile_j) {
  float wksp[kTile_j] = {};
  int pA1_end = A1_pos[pA0 + 1];
  for (int pA1 = A1_pos[pA0]; pA1 < pA1_end; pA1++) {
    if (pA1 + 1 < pA1_end) __builtin_prefetch(&B_val[A1_crd[pA1 + 1] * B1_size], 0, 1);
    int k = A1_crd[pA1];
    int pB0 = k;
    #pragma unroll
    for (int64_t j_in = 0; j_in < kTile_j; j_in++) {
      int64_t j = j_out + j_in;
      if (j >= B1_size) {
        break;
      }
      int pB1 = pB0 * B1_size + j;
      wksp[j_in] += A_val[pA1] * B_val[pB1];
    }
  }
  #pragma unroll
  for (int64_t j_in = 0; j_in < kTile_j; j_in++) {
    int64_t j = j_out + j_in;
    if (j >= C1_size) {
      break;
    }
    int64_t pC1 = pC0 * C1_size + j;
    C_values[pC1] += wksp[j_in];
  }
}
```

`kTile_j` is the constant 8. The array is declared inside the strip loop, so the
C++ compiler can keep it in registers. An explicit `scorch.TileSpec` with
`accum="stack"` gives the same structure at another width (see
{doc}`/compiler/lowering`).

## Scalar workspace

A workspace with no dimensions is a scalar. The generated SpMV (`scorch._core.ops.spmv`,
which `matmul` uses for a sparse matrix times a vector when no hand-written kernel
matches) builds its statement with one. Its loop over a row is:

```cpp
float wksp = 0;
int pA1_end = A1_pos[pA0 + 1];
for (int pA1 = A1_pos[pA0]; pA1 < pA1_end; pA1++) {
  int j = A1_crd[pA1];
  int px0 = j;
  wksp += A_val[pA1] * x_val[j];
}
if (wksp != 0) {
  y_values[py0] = wksp;
}
```

{doc}`/compiler/index_notation` writes the same statement by hand.

## Sparse workspace

When the result is sparse and a reduction sums into it, the coordinates of a result
row are known only after the row's terms are computed. A product of two CSR matrices
into a CSR result is the common case:

```python
import torch
import scorch

torch.manual_seed(0)
A_dense = (torch.rand(64, 48) < 0.15).float() * torch.rand(64, 48)
B_dense = (torch.rand(48, 32) < 0.15).float() * torch.rand(48, 32)
A = scorch.from_torch(A_dense, "A").to_sparse("ds")    # CSR
B = scorch.from_torch(B_dense, "B").to_sparse("ds")    # CSR

C = scorch.matmul(A, B, format="ds", use_cache=False)   # generated kernel
print(C.format)                                         # d,s
assert torch.allclose(C.to_torch().to_dense(), A_dense @ B_dense, atol=1e-3, rtol=1e-3)
```

`use_cache=False` skips the hand-written CSR × CSR kernel. The scheduler gives this
statement a one-dimensional coordinate workspace over the result's columns. These
classes in `csrc/kernel_support.h` implement coordinate workspaces:

`coo_workspace_1d<T, 1>` and `coo_workspace<T, K>`
: The structure a statement declares. For one coordinate it is a sparse accumulator
  (Gilbert, Moler and Schreiber, 1992): a value array and a flag per coordinate, and
  a list of the coordinates inserted. The arrays start with room for 1024
  coordinates and grow when a larger coordinate arrives. For `K` coordinates it is a
  hash map and a list of entries. The consumer reads the entries in coordinate
  order.

`linked_list_workspace_1d<T>`
: A value array and a linked list of the coordinates inserted, both sized to the
  result's column extent. The kernel keeps one per thread. The consumer sorts the
  coordinates and reads the entries in order.

For a result with a dense first level and compressed levels below it (CSR, for
example), the LLIR pass `transform_compressed_where_for_openmp` makes the row loop
parallel with two passes and switches to `linked_list_workspace_1d` when the
workspace is declared directly in the row loop, as it is here. The first
parallel pass fills each row's workspace and counts its entries. A prefix sum of the
counts gives each row's start in the result's `crd` and value arrays, which are then
allocated. The second parallel pass fills each workspace again and writes the row at
its start. This is the second pass for one row of the kernel above, with the
generated comments removed:

```cpp
for (int pA1 = A1_pos[pA0]; pA1 < pA1_end; pA1++) {
  int j = A1_crd[pA1];
  int pB0 = j;
  int pB1_end = B1_pos[pB0 + 1];
  for (int pB1 = B1_pos[pB0]; pB1 < pB1_end; pB1++) {
    int k = B1_crd[pB1];
    wksp.insert_unchecked({k}, A_val[pA1] * B_val[pB1]);
  }
}
wksp.sort();
for (const auto& it : wksp) {
  int64_t k = it.first;
  float wksp_value = it.second;
  C_values_data[_base1 + _pos1] = wksp_value;
  C1_crd_data[_base1 + _pos1] = k;
  _pos1++;
}
wksp.clear();
```

`Schedule(accumulator="coordinate_list")` or `"linked_list"` requests one of the two
structures explicitly.

## Summary

The generated kernels on this page use these workspaces:

| Computation | Workspace | C++ |
|---|---|---|
| Sparse × dense matrix, dense result, ≤ 8 columns | dense, one 8-column strip | `float wksp[kTile_j]` |
| Sparse × dense matrix, dense result, > 8 columns | none | sums go into the result |
| Generated SpMV | scalar | `float wksp` |
| CSR × CSR, CSR result | coordinate, over the result's columns | `linked_list_workspace_1d<float>`, one per thread |

## See also

- {doc}`/compiler/index_notation`: the `Where` and `Workspace` nodes.
- {doc}`/compiler/lowering`: scheduling, explicit schedules and `accum` choices.
- {doc}`/compiler/codegen`: the LLIR passes, including the two-pass transform.
- {doc}`/user_guide/operations`: `matmul` and `einsum` from the user's side.
