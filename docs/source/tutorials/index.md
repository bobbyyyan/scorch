# Tutorials

Each tutorial is a sequence of code blocks that run in order as one script, and the
test suite runs every page. The first four cover one sparse kernel each. The other
four follow the models in `examples/`: a graph convolutional network, sparse
attention, a TopK sparse autoencoder and a pruned autoencoder. Every tutorial checks
its results against PyTorch with `atol = rtol = 1e-3`, the tolerance Scorch's tests
use, and ends with the command that times it in `bench/`.

## Core kernels

::::{grid} 1 2 4 4
:gutter: 2

:::{grid-item-card} SpMV
:link: spmv
:link-type: doc
Sparse matrix × dense vector.
:::

:::{grid-item-card} SpMM
:link: spmm
:link-type: doc
Sparse matrix × dense matrix.
:::

:::{grid-item-card} SDDMM
:link: sddmm
:link-type: doc
Sampled dense-dense matrix multiplication.
:::

:::{grid-item-card} SpGEMM
:link: spgemm
:link-type: doc
Sparse matrix × sparse matrix.
:::

::::

## End-to-end models

::::{grid} 1 2 2 4
:gutter: 2

:::{grid-item-card} GCN
:link: gcn
:link-type: doc
A graph convolutional network for node classification, trained on Scorch.
:::

:::{grid-item-card} Sparse attention
:link: sparse_attention
:link-type: doc
Longformer and BigBird attention, forward and backward, over a CSR pattern.
:::

:::{grid-item-card} Sparse autoencoder
:link: sparse_autoencoder
:link-type: doc
A TopK sparse autoencoder for GPT-2, whose decoder multiplies sparse latents.
:::

:::{grid-item-card} Pruned autoencoder
:link: pruned_autoencoder
:link-type: doc
An image autoencoder pruned to 50–99% zeros, its layers fused with `sparse_linear`.
:::

::::

```{toctree}
:hidden:
:caption: Core kernels

spmv
spmm
sddmm
spgemm
```

```{toctree}
:hidden:
:caption: End-to-end models

gcn
sparse_attention
sparse_autoencoder
pruned_autoencoder
```
