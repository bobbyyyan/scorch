# Quickstart

This page runs sparse products on Scorch, first on PyTorch tensors through
`import scorch as torch` and then on Scorch tensors with a chosen storage format.
Each snippet checks its result against PyTorch. Run the snippets in order in one
Python session with the `scorch` environment active; later snippets use names
defined by earlier ones.

## Run PyTorch code on Scorch

`import scorch as torch` replaces `torch.matmul` and `torch.einsum` with Scorch's.
Names Scorch does not define are read from PyTorch. Operands stay `torch.Tensor`s,
sparse or dense, and a dense result is a `torch.Tensor`.

```python
import scorch as torch

torch.manual_seed(0)
dense = torch.where(torch.rand(2048, 2048) < 0.01, torch.rand(2048, 2048), 0.0)
A = dense.to_sparse_csr()                 # a PyTorch CSR tensor, 1% nonzero
X = torch.rand(2048, 128)

Y = torch.matmul(A, X)                      # SpMM
y = torch.matmul(A, X[:, 0])                # SpMV
C = torch.matmul(A, A)                      # SpGEMM
print(type(Y).__name__, y.shape, C.layout)  # Tensor torch.Size([2048]) torch.sparse_csr

assert torch.allclose(Y, dense @ X, atol=1e-3, rtol=1e-3)
assert torch.allclose(y, dense @ X[:, 0], atol=1e-3, rtol=1e-3)
assert torch.allclose(C.to_dense(), dense @ dense, atol=1e-3, rtol=1e-3)
```

These three products run Scorch's hand-written CSR kernels, so nothing is
compiled. `torch.mm`, `torch.sparse.mm` and the `@` operator are not replaced:
`dense @ X` above is PyTorch's product.

## Choose a storage format

{func}`~scorch.from_torch` wraps a tensor as an {class}`~scorch.STensor`, Scorch's
tensor type; the second argument names the tensor. `to_sparse` converts it to a
format given as one letter per mode: `"ds"` is CSR (dense rows, compressed
columns), `"ss"` is DCSR, `"oo"` is COO.

```python
import torch
import scorch

S = scorch.from_torch(dense, "S").to_sparse("ds")    # CSR
print(S.format)                                      # d,s

Y = scorch.matmul(S, X)                              # SpMM, a dense torch.Tensor
assert torch.allclose(Y, dense @ X, atol=1e-3, rtol=1e-3)
```

{func}`~scorch.einsum` takes any supported combination of operand formats and an
output format. The product above is $Y_{ik} = \sum_j A_{ij} X_{jk}$, which is
`"ij,jk->ik"` in einsum notation. Here the sparse operand is DCSR, which stores
only the nonempty rows:

```python
D = scorch.from_torch(dense, "D").to_sparse("ss")    # DCSR
Y2 = scorch.einsum("ij,jk->ik", D, X, format="dd")   # an STensor with format d,d
print(type(Y2).__name__, Y2.format)                  # STensor d,d

assert torch.allclose(Y2.to_torch(), dense @ X, atol=1e-3, rtol=1e-3)
```

- `einsum` returns an `STensor`, also for a dense output format. `to_torch()`
  returns it as a `torch.Tensor` in the format's layout, here dense.
- The expression takes every form `torch.einsum` takes: without `->`, `"ij,jk"`
  is `"ij,jk->ik"`.
- A format string has one letter per mode, so a dense matrix is `"dd"`. Without
  `format=`, Scorch chooses the output format.

:::{note}
The `to_sparse` and `einsum` calls above compile three C++ kernels: the
conversions to CSR and to DCSR, and the DCSR × dense product. Each kernel is cached
in memory and on disk under `TORCH_EXTENSIONS_DIR`, so a later call with the same
operation, formats and dtype, including one at another shape or in a new process,
does not compile again. When you time a kernel, time a call after the first.
:::

## Train through a sparse product

Gradients flow through `matmul` to the dense operand and to a sparse operand that
requires grad.

```python
import scorch as torch

A = torch.where(torch.rand(2048, 2048) < 0.01, torch.rand(2048, 2048), 0.0).to_sparse_csr()
X = torch.rand(2048, 128, requires_grad=True)

loss = torch.matmul(A, X).square().sum()
loss.backward()                           # X.grad = 2 Aᵀ(A X), computed with Scorch's kernels

Ad = A.to_dense()
assert torch.allclose(X.grad, 2 * Ad.T @ (Ad @ X.detach()), atol=1e-3, rtol=1e-3)
```

## Return to PyTorch

`to_torch()` returns the `torch.Tensor` in the layout of the `STensor`'s format:
strided for a dense format, CSR or CSC for those formats, and COO for the other sparse
formats. It never changes the `STensor`; `layout=torch.strided` returns a dense copy.

```python
import torch

out = Y2.to_torch()                          # a dense torch.Tensor
S_csr = S.to_torch()                         # a torch.sparse_csr tensor
S_dense = S.to_torch(layout=torch.strided)   # a dense copy
print(S.format)                              # d,s
```

## Next steps

- {doc}`Key concepts </getting_started/key_concepts>`: `STensor`, the format
  notation, compilation and caching, and how a call is dispatched.
- {doc}`Tutorials </tutorials/index>`: SpMV, SpMM, SDDMM and SpGEMM, and GCN,
  sparse autoencoder and sparse transformer models.
- {doc}`User guide </user_guide/index>`: formats, operations, neural-network
  kernels, `scorch.fuse` and autotuning.
