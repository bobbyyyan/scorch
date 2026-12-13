# Formats

A format gives one level type per tensor mode, outermost first: `"ds"` is CSR,
`"ss"` is DCSR, `"oo"` is COO and `"dd"` is dense. The {doc}`format guide
</user_guide/format_system>` explains the level types and lists the common
formats.

## TensorFormat

```{eval-rst}
.. autoclass:: scorch.TensorFormat
   :members: blocked, get_level_formats, get_level_types, get_order, is_dense
```

## Block formats

```{eval-rst}
.. autofunction:: scorch.bsr

.. autofunction:: scorch.bsc
```

## Level types

```{eval-rst}
.. autoclass:: scorch.LevelType
   :members:
   :undoc-members:

.. autoclass:: scorch.LevelFormat
   :members: get_level_type
```

```{note}
`TensorFormat`, `LevelType` and `LevelFormat` are exported from `scorch`.
```
