# Fuse

`@scorch.fuse` traces a function with `torch.fx`, finds fusible contraction +
elementwise chains, and dispatches them to prebuilt or JIT-fused kernels. See the
{doc}`user guide </user_guide/scorch_fuse>` for details.

```{eval-rst}
.. autofunction:: scorch.fuse
```
