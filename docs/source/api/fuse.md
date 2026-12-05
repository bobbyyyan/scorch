# Fuse

`@scorch.fuse` traces a function with `torch.fx`, finds a `scorch.matmul`
call followed by elementwise operations on its result, and runs that chain as
one fused kernel when a hand-written kernel matches it. The {doc}`scorch.fuse
guide </user_guide/scorch_fuse>` has examples.

```{eval-rst}
.. autofunction:: scorch.fuse
```
