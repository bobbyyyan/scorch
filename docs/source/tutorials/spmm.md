# SpMM: sparse matrix × dense matrix

SpMM multiplies a sparse matrix by a dense matrix. A graph convolution multiplies
a sparse adjacency matrix by dense node features, and a linear layer with a sparse
input or a sparse weight computes an SpMM. Scorch's autotuning and its fused
linear-layer kernels both work on CSR × dense SpMM.

This page runs SpMM with {func}`~scorch.matmul`, checks it against PyTorch, and
lists the options for making it faster.

## Definition

Given a sparse matrix $A \in \mathbb{R}^{M \times N}$ and a dense matrix
$B \in \mathbb{R}^{N \times K}$, SpMM computes the dense product

$$C = A B, \qquad C_{ik} = \sum_{j} A_{ij}\, B_{jk}.$$

Only the stored entries of $A$ contribute, so a CSR SpMM does
$\mathrm{nnz}(A) \cdot K$ multiply-adds, where a dense product does $MNK$.

## Example

Build a small CSR matrix `A` and a dense `B`, call `scorch.matmul`, and check
the result against `torch.sparse.mm`:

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
A = dense_A.to_sparse_csr()                # PyTorch CSR tensor, 4 x 5
B = torch.rand(5, 8)                       # dense, 5 x 8

C = scorch.matmul(A, B)                    # SpMM
print(type(C).__name__, C.shape)           # Tensor torch.Size([4, 8])

assert torch.allclose(C, torch.sparse.mm(A, B), atol=1e-3, rtol=1e-3)
```

The product of a sparse matrix and a dense matrix comes back as a dense
`torch.Tensor`. For a CSR matrix with `float32`, `float64`, `int32` or `int64`
values, the call runs the hand-written CSR × dense kernel in the `scorch_ops`
extension and compiles nothing. The tolerance `atol = rtol = 1e-3` is the one
Scorch's tests use against their PyTorch references.

`scorch.matmul` takes PyTorch sparse tensors as they are. An
{class}`~scorch.STensor` built with {func}`~scorch.from_csr`,
{func}`~scorch.from_coo` or `scorch.from_torch(dense).to_sparse("ds")` works the
same way (`"ds"` is the format string for CSR).

## The `format=` keyword

`matmul` takes a `format=` keyword (alias `output_format=`) that names the
result's format. For a sparse × dense product the result is a dense tensor with
or without it: `format="dd"` names that same result, and `matmul` removes the
keyword and computes the call as if it were not given. The GCN example passes
`format="dd"` on every layer; the call is the same as without it.

```python
C_dd = scorch.matmul(A, B, format="dd")
assert torch.equal(C_dd, C)
```

`format=` changes the result when the product can be sparse, as in
{doc}`SpGEMM </tutorials/spgemm>`.

## Benchmark on SuiteSparse

`bench/kernels/kernels.py` times `torch.matmul(A, X)` against `scorch.matmul(A, X)` for `X` with 16, 64 and 256
columns on 94 matrices of the
[SuiteSparse Matrix Collection](https://sparse.tamu.edu/) with 10⁴ to 2.9 × 10⁷ stored
entries, drawn with a fixed seed from 16 strata of size and mean entries per row. It
checks every result against
a float64 product with a rounding-error bound, and records each matrix's time for
PyTorch, for Scorch and for a second, independent run of Scorch that measures the
noise.

```bash
python bench/kernels/kernels.py download  # the 94 matrices, into ~/suitesparse
python bench/kernels/kernels.py run --ops spmm16 spmm64 spmm256
python bench/report.py bench/results/kernels/<run>
```

{doc}`Benchmarks </performance/benchmarks>` describes the method and the other
operations.

## Making it faster

- **Autotuning.** {func}`~scorch.set_autotune` sets how `matmul`'s CSR × dense
  path chooses a tiling: `off` (the default), `analytic`, `balanced`, `max` or
  `learned`. It changes no other operation. On shapes that autotuning does not
  target, such as those whose dense operand fits in the last-level cache,
  every level runs the default kernel. See {doc}`/user_guide/autotuning`.
- **Fused linear layers.** {func}`~scorch.sparse_linear` computes
  `act(x @ weight.T + bias)` for a CSR weight in one kernel, so the bias add and
  the activation are not separate passes over the output.
  {func}`~scorch.sparse_linear_fm` does the same on transposed activations
  (`[in, batch]`), and {func}`~scorch.fast_transpose` transposes a `float32`
  matrix for it.
  See {doc}`/user_guide/neural_network_ops` and the
  {doc}`sparse autoencoder tutorial </tutorials/sparse_autoencoder>`.

## See also

- {doc}`/tutorials/spmv`: the vector case, through the same `matmul` call.
- {doc}`/tutorials/spgemm`: both operands sparse.
- {doc}`/tutorials/gcn`: SpMM in a graph convolutional network.
