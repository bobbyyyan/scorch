# Get started

These pages install Scorch, run sparse products on PyTorch tensors and on Scorch
tensors, and describe Scorch's tensor type, its format notation and how it compiles
and caches kernels.

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} {octicon}`download;1.5em;sd-text-primary` Installation
:link: installation
:link-type: doc
Install Scorch from PyPI with `pip install scorchpy` on Linux or macOS, or from a
clone for development.
:::

:::{grid-item-card} {octicon}`zap;1.5em;sd-text-primary` Quickstart
:link: quickstart
:link-type: doc
SpMM, SpMV and SpGEMM through `import scorch as torch`, a chosen storage format,
and a gradient through a sparse product.
:::

:::{grid-item-card} {octicon}`light-bulb;1.5em;sd-text-primary` Key concepts
:link: key_concepts
:link-type: doc
`STensor`, the format notation, kernel compilation and caching, and how a call is
dispatched.
:::

::::

```{toctree}
:hidden:

installation
quickstart
key_concepts
```
