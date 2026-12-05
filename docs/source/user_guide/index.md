# User guide

The user guide covers Scorch's tensor type, its storage formats, the `matmul` and
`einsum` operations, the fused neural-network kernels, tracing with
`@scorch.fuse`, and autotuning.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} {octicon}`package;1.5em;sd-text-primary` Sparse tensors
:link: sparse_tensors
:link-type: doc
Build an `STensor` from a PyTorch tensor, convert it between formats, read its arrays
and return to PyTorch.
:::

:::{grid-item-card} {octicon}`typography;1.5em;sd-text-primary` The format system
:link: format_system
:link-type: doc
Level types, format strings, and the arrays Scorch stores for CSR, DCSR, COO and
dense tensors.
:::

:::{grid-item-card} {octicon}`x;1.5em;sd-text-primary` Operations
:link: operations
:link-type: doc
`matmul` and `einsum` for SpMV, SpMM, SpGEMM and SDDMM, and which calls run a
hand-written kernel or a generated one.
:::

:::{grid-item-card} {octicon}`hubot;1.5em;sd-text-primary` Neural-network ops
:link: neural_network_ops
:link-type: doc
`sparse_linear`, `sparse_attention`, `sparse_softmax_csr` and `fast_transpose`.
:::

:::{grid-item-card} {octicon}`workflow;1.5em;sd-text-primary` `@scorch.fuse`
:link: scorch_fuse
:link-type: doc
Trace a function with `torch.fx` and fuse a contraction with the elementwise
operations after it.
:::

:::{grid-item-card} {octicon}`rocket;1.5em;sd-text-primary` Autotuning
:link: autotuning
:link-type: doc
Tiling selection for CSR × dense SpMM, with the levels `off`, `analytic`,
`balanced`, `max` and `learned`.
:::

::::

```{toctree}
:hidden:

sparse_tensors
format_system
operations
neural_network_ops
scorch_fuse
autotuning
```
