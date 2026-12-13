# Tensors

`STensor` is Scorch's sparse tensor type. It holds a {doc}`format
</user_guide/format_system>` with one level type per mode, the index arrays of
each level, and the stored values. The {doc}`sparse tensors guide
</user_guide/sparse_tensors>` introduces it with examples.

## STensor

```{eval-rst}
.. autoclass:: scorch.STensor
   :members: to_torch, to_dense, to_sparse, to_sparse_bsr, to_sparse_bsc,
             change_mode_order, copy, insert,
             validate, dim, shape, dtype, format, values, index, storage, name,
             has_index
   :show-inheritance:
```

## Constructors

The constructors are methods of the `STensor` class and are also bound at the top
level: `scorch.from_torch` is `STensor.from_torch`, and likewise for `from_coo`,
`from_csr` and `from_components`.

```{eval-rst}
.. autofunction:: scorch.from_torch

.. autofunction:: scorch.from_coo

.. autofunction:: scorch.from_csr

.. autofunction:: scorch.from_components
```
