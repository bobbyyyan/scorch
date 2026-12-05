# Tutorials

Each tutorial is a sequence of code blocks that run in order as one script. The
first four cover one sparse kernel each. The last three follow the
examples in `examples/`: a graph convolutional network, a sparse autoencoder and a
sparse-attention transformer. Every tutorial checks its results against PyTorch
with `atol = rtol = 1e-3`, the tolerance Scorch's tests use.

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

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} {octicon}`share-android;1.5em;sd-text-primary` GCN
:link: gcn
:link-type: doc
A graph convolutional network for node classification.
:::

:::{grid-item-card} {octicon}`package;1.5em;sd-text-primary` Sparse autoencoder
:link: sparse_autoencoder
:link-type: doc
An autoencoder with sparse input batches, and linear layers with sparse weights.
:::

:::{grid-item-card} {octicon}`comment-discussion;1.5em;sd-text-primary` Sparse transformer
:link: sparse_transformer
:link-type: doc
Attention computed over the positions of a sparse mask.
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
sparse_autoencoder
sparse_transformer
```
