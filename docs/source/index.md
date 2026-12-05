---
sd_hide_title: true
---

# Scorch

<div class="scorch-hero">
  <img class="scorch-hero-mark only-light" src="_static/img/scorch-mark.svg" alt="">
  <img class="scorch-hero-mark only-dark" src="_static/img/scorch-mark-dark.svg" alt="">
  <h1><span class="scorch-gradient-text">Scorch</span></h1>
  <p class="scorch-tagline">A sparse tensor compiler for PyTorch</p>
  <div class="scorch-cta">
    <a class="scorch-btn scorch-btn-primary" href="getting_started/index.html">Get started</a>
    <a class="scorch-btn scorch-btn-secondary" href="https://github.com/bobbyyyan/scorch">GitHub</a>
    <a class="scorch-btn scorch-btn-secondary" href="https://doi.org/10.1109/CGO68049.2026.11394842">Read the paper</a>
  </div>
</div>

```{code-block} bash
git clone https://github.com/bobbyyyan/scorch.git
cd scorch
./setup.sh                    # macOS: run `brew install libomp` first
```

Scorch generates, compiles and caches a C++ kernel for each sparse tensor
operation and each combination of operand storage formats. It works on ordinary
PyTorch tensors: under `import scorch as torch`, {func}`~scorch.matmul` and
{func}`~scorch.einsum` run on Scorch, and names Scorch does not define come from
PyTorch.

The [CGO 2026 paper](https://doi.org/10.1109/CGO68049.2026.11394842) reports 1.05–5.80× speedups over PyTorch Sparse
on end-to-end graph neural network, sparse autoencoder and sparse transformer
workloads, measured on an Intel Core i9-14900K and an Apple M1 Ultra with the
paper's version of Scorch.

---

## Features

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {octicon}`cpu;1.5em;sd-text-primary` Generated kernels
Generic operations are lowered from concrete index notation through iteration
lattices to C++ with OpenMP. Loop order, tiling and parallelization are chosen
automatically, as described in the CGO 2026 paper.
:::

:::{grid-item-card} {octicon}`typography;1.5em;sd-text-primary` Storage formats
One letter per mode: `d` is dense, `s` or `c` is compressed and `o` is coordinate.
`"ds"` is CSR, `"ss"` is DCSR and `"oo"` is COO. Operands of one call can have
different formats.
:::

:::{grid-item-card} {octicon}`plug;1.5em;sd-text-primary` PyTorch tensors and autograd
`torch.matmul` takes PyTorch dense, CSR and COO tensors and returns a dense result
as a `torch.Tensor`. Gradients flow through `matmul` to the dense operand and to a
sparse operand that requires grad.
:::

:::{grid-item-card} {octicon}`rocket;1.5em;sd-text-primary` Hand-written kernels
CSR × dense, CSR × vector, CSR × CSR, COO × dense and COO × COO products run
hand-written kernels without compiling. {func}`~scorch.set_autotune` sets how
CSR × dense SpMM selects a tiling.
:::

::::

---

## Example

```python
import torch
import scorch

A = scorch.from_torch(
    torch.tensor([[1., 0., 2.], [0., 3., 0.], [4., 0., 5.]]), "A"
).to_sparse("ds")                    # CSR
B = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])

C = scorch.matmul(A, B)              # a dense torch.Tensor
print(C)
# tensor([[11., 14.],
#         [ 9., 12.],
#         [29., 38.]])

D = scorch.einsum("ij,jk->ik", A, B, format="dd")   # an STensor with format d,d
assert torch.allclose(C, D.to_torch(), atol=1e-3, rtol=1e-3)
```

```{note}
`matmul` runs the hand-written CSR × dense kernel. `to_sparse` and `einsum`
compile a C++ kernel on their first call. A compiled kernel is cached in memory
and on disk, so a later call with the same operation, formats and dtype,
including one at another shape or in a new process, does not compile again.
```

---

## Where to go next

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} {octicon}`play;1.5em;sd-text-primary` Get started
:link: getting_started/index
:link-type: doc
:class-card: scorch-nav-card
Install Scorch, run sparse products on PyTorch tensors, and learn the tensor type
and format notation.
:::

:::{grid-item-card} {octicon}`book;1.5em;sd-text-primary` User guide
:link: user_guide/index
:link-type: doc
:class-card: scorch-nav-card
Formats, tensors, operations, neural-network kernels, `scorch.fuse` and
autotuning.
:::

:::{grid-item-card} {octicon}`mortar-board;1.5em;sd-text-primary` Tutorials
:link: tutorials/index
:link-type: doc
:class-card: scorch-nav-card
SpMV, SpMM, SDDMM and SpGEMM, and GCN, sparse autoencoder and sparse transformer
models.
:::

:::{grid-item-card} {octicon}`gear;1.5em;sd-text-primary` Compiler internals
:link: compiler/index
:link-type: doc
:class-card: scorch-nav-card
Concrete index notation, scheduling, lowering with iteration lattices, and C++
code generation.
:::

:::{grid-item-card} {octicon}`graph;1.5em;sd-text-primary` Performance
:link: performance/index
:link-type: doc
:class-card: scorch-nav-card
Benchmarks and tuning.
:::

:::{grid-item-card} {octicon}`code;1.5em;sd-text-primary` API reference
:link: api/index
:link-type: doc
:class-card: scorch-nav-card
Every public function and class, generated from the source.
:::

::::

```{toctree}
:hidden:
:caption: Get started

getting_started/index
```

```{toctree}
:hidden:
:caption: User guide

user_guide/index
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials/index
```

```{toctree}
:hidden:
:caption: Compiler

compiler/index
```

```{toctree}
:hidden:
:caption: Performance

performance/index
```

```{toctree}
:hidden:
:caption: Reference

api/index
```

```{toctree}
:hidden:
:caption: Develop

development/index
```

```{toctree}
:hidden:
:caption: About

faq
glossary
citation
changelog
```
