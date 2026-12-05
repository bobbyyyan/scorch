# SpGEMM: sparse × sparse

SpGEMM (sparse general matrix-matrix multiplication, also written SpMSpM)
multiplies two sparse matrices. The result is sparse, and its sparsity pattern
depends on the patterns of both operands. Graph algorithms such as triangle
counting are built on it. This page computes $C = AA^{\top}$ with
{func}`~scorch.matmul`, checks it against a dense reference, and shows how the
operand types and the `format=` keyword decide the result's type and format.

## Definition

For sparse matrices $A \in \mathbb{R}^{M \times K}$ and $B \in \mathbb{R}^{K \times N}$,

$$ C = AB, \qquad C_{ij} = \sum_{k} A_{ik}\, B_{kj}. $$

$C_{ij}$ can be nonzero only if some $k$ has both $A_{ik} \neq 0$ and
$B_{kj} \neq 0$. For $C = AA^{\top}$, $C_{ij} = \sum_k A_{ik} A_{jk}$ is nonzero
only when rows $i$ and $j$ of $A$ share a nonzero column.

## Example

The example follows `examples/kernels/spmspm.py`: a PyTorch COO matrix times its
transpose, checked against a dense `torch.matmul`.

```python
import torch
import scorch

idx = torch.tensor([[0, 0, 1, 2, 2],
                    [0, 2, 1, 0, 2]])
val = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
A = torch.sparse_coo_tensor(idx, val, (3, 3)).coalesce()   # PyTorch COO tensor
A_T = A.transpose(0, 1)

C = scorch.matmul(A, A_T)                     # SpGEMM
print(type(C).__name__, C.format)             # STensor d,s

C_ref = torch.matmul(A.to_dense(), A_T.to_dense())
assert torch.allclose(C.to_dense().to_torch(), C_ref, atol=1e-3, rtol=1e-3)
```

When both operands are 2-D PyTorch COO tensors, `matmul` converts them to CSR and
runs the hand-written CSR × CSR kernel in the `scorch_ops` extension. The result
is an {class}`~scorch.STensor` in CSR format (`d,s`).

`C.to_dense()` returns a dense `STensor`, and `to_torch()` turns that into a
`torch.Tensor`. Calling `C.to_torch()` directly also works, but by default
(`in_place=True`) it replaces `C`'s own storage with the dense one; pass
`in_place=False` to keep `C` sparse.

## Result type and format

The operand types decide what comes back:

| Operands | Result |
|---|---|
| Two PyTorch CSR tensors | A PyTorch sparse CSR tensor |
| Two PyTorch COO tensors | An `STensor` in CSR format (`d,s`) |
| Two CSR `STensor`s | An `STensor` in CSR format (`d,s`) |
| Two COO `STensor`s | An `STensor` in COO format (`o,o`) |

All four cases run a hand-written kernel. The CSR × CSR kernel takes `float32`,
`float64`, `int32` and `int64` values, and the COO × COO kernel takes `float32`.

```python
C_torch = scorch.matmul(A.to_sparse_csr(), A_T.to_sparse_csr())
print(C_torch.layout)                         # torch.sparse_csr
assert torch.allclose(C_torch.to_dense(), C_ref, atol=1e-3, rtol=1e-3)
```

`format=` with a sparse format names the result's format, and the result is an
`STensor`. CSR (`"ds"`) is the format of the hand-written kernel's result. DCSR
(`"ss"`) has no hand-written kernel, so the first call compiles one.

```python
C_csr = scorch.matmul(A, A_T, format="ds")    # CSR
print(C_csr.format)                           # d,s

C_dcsr = scorch.matmul(A, A_T, format="ss")   # DCSR
print(C_dcsr.format)                          # s,s

for R in (C_csr, C_dcsr):
    assert torch.allclose(R.to_dense().to_torch(), C_ref, atol=1e-3, rtol=1e-3)
```

A dense format such as `"dd"` returns a dense `torch.Tensor` that holds all
$M \times N$ entries of the result. See
{doc}`the format system </user_guide/format_system>` for the format strings.

## The SuiteSparse benchmark

`examples/kernels/spmspm.py` keeps the SuiteSparse matrices with
`max(rows, cols) < 100000` and fewer than 10,000,000 nonzeros, truncates each to
its leading square block of size `min(rows, cols)`, and converts it to a PyTorch
COO tensor. It times `torch.matmul(A, A_T)` and `scorch.matmul(A, A_T)`, 10 calls
each, writes `spmspm_benchmark_results.csv`, and shows a plot of runtime against
the number of nonzeros (it does not save the plot). The matrices and the extra
packages are the same as for the {doc}`SpMV benchmark </tutorials/spmv>`.

## See also

- {doc}`SpMM </tutorials/spmm>`: a dense right operand and a dense result.
- {doc}`SDDMM </tutorials/sddmm>`: a dense product computed at the nonzeros of
  a sparse matrix, with {func}`~scorch.einsum`.
- {doc}`Benchmarks </performance/benchmarks>`: the benchmark scripts in
  `bench/`, including `bench/bench_spmspm.py`.
- {doc}`The format system </user_guide/format_system>`: `"ds"`, `"ss"`, `"oo"`
  and `"dd"`.
