# Autotuning

The autotune level controls how `scorch.matmul` runs a float32 CSR × dense
product: with the untiled kernel or with a tiled variant. The {doc}`autotuning
guide </user_guide/autotuning>` describes the levels and when tiling applies.

```{eval-rst}
.. autoclass:: scorch.autotune
   :members:
   :special-members: __enter__, __exit__, __call__

.. autofunction:: scorch.set_autotune

.. autofunction:: scorch.get_autotune

.. autofunction:: scorch.clear_autotune_cache

.. autofunction:: scorch.compiler_schedule_search_space

.. autofunction:: scorch.schedule_from_tuner_choice
```

`compiler_schedule_search_space` and `schedule_from_tuner_choice` build schedules
for generated kernels. The tiling selector that the autotune level controls does
not use them, and they neither read nor change its in-memory choices, its
`"max"` cache file or its learned model.
