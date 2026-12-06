# Operations

`matmul` and `einsum` take operands in any supported combination of formats.
They run a hand-written kernel when one matches the operands and a generated
kernel otherwise. Under `import scorch as torch`, `torch.matmul` and
`torch.einsum` are these two functions. The `sparse_*` functions are fused
kernels for neural-network layers.

The {doc}`operations guide </user_guide/operations>` and the
{doc}`neural-network operations guide </user_guide/neural_network_ops>` have
worked examples.

## Matrix multiplication

```{eval-rst}
.. autofunction:: scorch.matmul
```

## Einstein summation

```{eval-rst}
.. autofunction:: scorch.einsum
```

## Sparse matrix-vector product

```{eval-rst}
.. autofunction:: scorch._core.ops.spmv
```

```{note}
`spmv` is not exported at the top level. `scorch.matmul(A, x)`, with a 2-D sparse
`A` and a 1-D `x`, runs the hand-written CSR SpMV kernel when `A` is a CSR matrix
of dtype float32, float64, int32 or int64, and calls `spmv` otherwise.
```

## Fused neural-network kernels

```{eval-rst}
.. autofunction:: scorch.sparse_linear

.. autofunction:: scorch.sparse_linear_fm

.. autofunction:: scorch.sparse_attention

.. autofunction:: scorch.sparse_softmax_csr

.. autofunction:: scorch.fast_transpose
```

## Kernel timing

```{eval-rst}
.. autofunction:: scorch.timing

.. autoclass:: scorch.KernelTiming
   :members: records, kernels, seconds

.. autoclass:: scorch.KernelTime
   :members: kind, name, path, seconds, candidate
```

## Ahead-of-time compilation

```{eval-rst}
.. autofunction:: scorch.precompile_kernels
```

## Thread count

```{eval-rst}
.. autofunction:: scorch.set_num_threads
```
