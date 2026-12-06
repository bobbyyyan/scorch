# SDDMM: sampled dense-dense product

SDDMM (sampled dense-dense matrix multiplication) computes a product of two dense
matrices only at the nonzero positions of a sparse matrix, and scales each
computed entry by the sparse matrix's value there. Dot-product attention
restricted to a sparse mask computes its scores this way. Scorch expresses SDDMM
as one {func}`~scorch.einsum` call.

## Definition

Given a sparse matrix $S \in \mathbb{R}^{M \times N}$ and dense matrices
$A \in \mathbb{R}^{M \times K}$ and $B \in \mathbb{R}^{K \times N}$,

$$ C_{ij} = S_{ij} \sum_{k} A_{ik}\, B_{kj}. $$

$C$ has the sparsity pattern of $S$, and only the entries at nonzeros of $S$ are
computed, so the work is $\mathrm{nnz}(S) \cdot K$ multiply-adds where the full
product $AB$ takes $MNK$. When $S$ holds only ones, $C$ is $AB$ restricted to the
pattern of $S$.

In einsum notation this is `"ij,ik,kj->ij"`: `S` is indexed by `ij`, `A` by
`ik` and `B` by `kj`. The index `k` does not appear in the output, so it is
summed over.

## Example

`examples/kernels/sddmm.py` samples a rank-1 product ($K = 1$) at the nonzeros
of a COO matrix. The same computation on a `[3, 4]` matrix with four nonzeros,
checked against a PyTorch reference that computes the full product and masks it:

```python
import torch
import scorch

torch.manual_seed(0)

idx = torch.tensor([[0, 1, 2, 2],
                    [1, 3, 0, 3]])
S = torch.sparse_coo_tensor(idx, torch.ones(4), (3, 4)).coalesce()   # PyTorch COO

A = torch.rand(3, 1)                         # M x K
B = torch.rand(1, 4)                         # K x N

C = scorch.einsum("ij,ik,kj->ij", S, A, B)
print(type(C).__name__, C.format)            # STensor o,o

ref = torch.mul(S, torch.matmul(A, B)).to_dense()
assert torch.allclose(C.to_dense().to_torch(), ref, atol=1e-3, rtol=1e-3)
```

`einsum` returns an {class}`~scorch.STensor`; for this pattern its format is COO
(`o,o`). `.to_dense().to_torch()` converts it to a dense `torch.Tensor`.
Without `->`, `einsum` takes PyTorch's implicit output, the indices that appear
once in alphabetical order; this pattern needs the explicit `->ij`.

## The hand-written kernel

`einsum` has one hand-written SDDMM kernel. It runs when the expression string
equals `"ij,ik,jk->ij"` (other index letters do not match), `S` is a `float32`
COO matrix, and the other two operands are dense, all three in their default mode
order. In that form the second factor is
stored as $N \times K$, the transpose of $B$ above, and the kernel reads row $i$
of `A` and row $j$ of the second factor as contiguous arrays. Every other SDDMM,
including the `"ij,ik,kj->ij"` form above, is compiled on its first call.

With $F$ for the second dense factor:

| Expression | `A` shape | $F$ shape | Value at a nonzero $(i, j)$ of `S` |
|---|---|---|---|
| `"ij,ik,kj->ij"` | `[M, K]` | `[K, N]` | $S_{ij} \sum_k A_{ik} F_{kj}$ |
| `"ij,ik,jk->ij"` | `[M, K]` | `[N, K]` | $S_{ij} \sum_k A_{ik} F_{jk}$ |

```python
torch.manual_seed(1)

A = torch.rand(3, 3)                          # M x K
Bt = torch.rand(4, 3)                         # N x K

C = scorch.einsum("ij,ik,jk->ij", S, A, Bt)   # hand-written kernel
ref = torch.mul(S, torch.matmul(A, Bt.t())).to_dense()
assert torch.allclose(C.to_dense().to_torch(), ref, atol=1e-3, rtol=1e-3)
```

:::{warning}
The index letters decide which mode of the second factor is summed over. With
`"ij,ik,kj->ij"` it must be `[K, N]`, and with `"ij,ik,jk->ij"` it must be
`[N, K]`. A factor whose extents do not match is refused with
`IndexExtentMismatchError`. When $K = N$ both shapes are accepted, and unless the
factor is symmetric the two expressions give different values, so check against
`torch.mul(S, A @ B)` or
`torch.mul(S, A @ B.T)` after switching forms.
:::

`einsum(..., use_cache=False)` skips the hand-written kernel and runs the
compiled one.

## The SuiteSparse benchmark

`examples/kernels/sddmm.py` loads the SuiteSparse matrices with
`max(rows, cols) < 800000` as PyTorch COO tensors and samples a rank-1 product
(`A` is `[M, 1]`, `B` is `[1, N]`). It times
`scorch.einsum("ij,ik,kj->ij", S, A, B)` against
`torch.mul(S, torch.matmul(A, B))`, 10 calls each, writes
`sddmm_benchmark_results.csv`, and saves a plot of runtime against the number of
nonzeros to `sddmm_benchmark_plot.pdf`. It uses the `"ij,ik,kj->ij"` form, so
Scorch runs a compiled kernel. The matrices and the extra packages are the same as
for the {doc}`SpMV benchmark </tutorials/spmv>`.

## See also

- {doc}`Operations </user_guide/operations>`: {func}`~scorch.matmul` and
  {func}`~scorch.einsum`, including output formats.
- {doc}`SpMM </tutorials/spmm>`: sparse × dense.
- {doc}`SpGEMM </tutorials/spgemm>`: sparse × sparse.
- {doc}`Sparse transformer </tutorials/sparse_transformer>`: attention scores
  computed at the positions of a sparse mask.
