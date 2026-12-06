# SpMV: sparse matrix × dense vector

SpMV multiplies a sparse matrix by a dense vector. Iterative solvers such as
conjugate gradient, and PageRank's power iteration, compute one SpMV per
iteration. This page computes SpMV with Scorch, checks it against PyTorch and
shows how to time it on SuiteSparse matrices.

## Definition

Given a sparse matrix $A \in \mathbb{R}^{M \times N}$ and a dense vector
$x \in \mathbb{R}^{N}$, SpMV computes the dense vector $y \in \mathbb{R}^{M}$:

$$ y_i = \sum_{j} A_{ij}\, x_j $$

Only the stored entries of $A$ contribute to the sum. A CSR SpMV does
$\mathrm{nnz}(A)$ multiply-adds and visits each of the $M$ rows once, where a dense
matrix-vector product does $MN$ multiply-adds.

## Call `matmul` with a vector

{func}`~scorch.matmul` computes SpMV when its first operand is a 2-D sparse matrix
and its second is a 1-D dense tensor, the same rank rule `torch.matmul` follows.
The result is a dense `torch.Tensor`.

```python
import torch
import scorch

torch.manual_seed(0)

dense_A = torch.tensor([
    [0., 2., 0., 0., 1.],
    [0., 0., 0., 3., 0.],
    [4., 0., 0., 0., 0.],
    [0., 0., 5., 0., 6.],
])
A = dense_A.to_sparse_csr()            # PyTorch CSR tensor, 4 x 5, 6 nonzeros
x = torch.rand(5)

y = scorch.matmul(A, x)                # SpMV
print(type(y).__name__, y.shape)       # Tensor torch.Size([4])

assert torch.allclose(y, dense_A @ x, atol=1e-3, rtol=1e-3)
```

For a CSR matrix with `float32`, `float64`, `int32` or `int64` values, this call
runs the hand-written CSR × vector kernel in the `scorch_ops` extension and
compiles nothing. The check uses `atol = rtol = 1e-3`, the tolerance Scorch's own
tests use against their PyTorch references.

`scorch._core.ops.spmv` exists but is not exported from the `scorch` namespace. Call
`matmul`.

## Input formats

An {class}`~scorch.STensor` works the same way. {func}`~scorch.from_torch` wraps a
tensor, and `to_sparse` converts it to a format: `"ds"` is CSR (dense rows,
compressed columns) and `"oo"` is COO.

```python
A_csr = scorch.from_torch(dense_A, "A").to_sparse("ds")
print(A_csr.format)                    # d,s
assert torch.allclose(scorch.matmul(A_csr, x), y, atol=1e-3, rtol=1e-3)

A_coo = scorch.from_torch(dense_A, "A").to_sparse("oo")
print(A_coo.format)                    # o,o
assert torch.allclose(scorch.matmul(A_coo, x), y, atol=1e-3, rtol=1e-3)
```

There is no hand-written SpMV kernel for COO, so the first COO call compiles one;
later calls in this process, and in new processes, load it from the cache. See
{doc}`/user_guide/format_system` for format strings and
{doc}`/user_guide/sparse_tensors` for the other `STensor` constructors.

## Matrices from SciPy

A SciPy CSR matrix's three arrays make a PyTorch CSR tensor. `torch.from_numpy`
shares their memory, and `.float()` converts the values to `float32`, the type of the
single-precision kernels:

```python
import scipy.sparse

M = scipy.sparse.random(1000, 800, density=0.01, format="csr", random_state=0)
A_ss = torch.sparse_csr_tensor(torch.from_numpy(M.indptr),
                               torch.from_numpy(M.indices),
                               torch.from_numpy(M.data).float(),
                               M.shape)
x_ss = torch.rand(800)
assert torch.allclose(scorch.matmul(A_ss, x_ss), A_ss.to_dense() @ x_ss,
                      atol=1e-3, rtol=1e-3)
```

## Benchmark on SuiteSparse

`bench/kernels/kernels.py` times `torch.matmul(A, x)` against `scorch.matmul(A, x)` on 94 matrices of the
[SuiteSparse Matrix Collection](https://sparse.tamu.edu/) with 10⁴ to 2.9 × 10⁷ stored
entries, drawn with a fixed seed from 16 strata of size and mean entries per row. It
checks every result against
a float64 product with a rounding-error bound, and records each matrix's time for
PyTorch, for Scorch and for a second, independent run of Scorch that measures the
noise.

```bash
python bench/kernels/kernels.py download  # the 94 matrices, into ~/suitesparse
python bench/kernels/kernels.py run --ops spmv
python bench/report.py bench/results/kernels/<run>
```

{doc}`Benchmarks </performance/benchmarks>` describes the method and the other
operations.

## Next steps

- {doc}`/tutorials/spmm`: the same product with a dense matrix on the right.
- {doc}`/user_guide/operations`: `matmul`, `einsum` and the `format=` keyword.
- {doc}`/tutorials/sddmm` and {doc}`/tutorials/spgemm`: sampled dense-dense
  products and sparse × sparse products.
