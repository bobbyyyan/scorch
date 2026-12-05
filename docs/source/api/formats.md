# Formats

The format notation names a tensor's physical layout as a per-mode sequence of
level types. See the {doc}`Format system user guide </user_guide/format_system>`
for the full explanation and the familiar-format reference table.

## TensorFormat

```{eval-rst}
.. autoclass:: scorch.TensorFormat
   :members: get_level_formats, get_level_types, get_order, is_dense
   :show-inheritance:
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
`TensorFormat`, `LevelType` and `LevelFormat` are all exported from `scorch`.
```
