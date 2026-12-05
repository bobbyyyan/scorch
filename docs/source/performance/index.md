# Performance

This section gives the published performance result, lists the benchmark
harnesses in `bench/` and how to run them, and describes the settings that
affect run time: the kernel cache, the thread count and the autotune level.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} {octicon}`graph;1.5em;sd-text-primary` Benchmarks
:link: benchmarks
:link-type: doc
The CGO 2026 result, and the harnesses in `bench/` for kernels and application
workloads.
:::

:::{grid-item-card} {octicon}`tools;1.5em;sd-text-primary` Tuning guide
:link: tuning_guide
:link-type: doc
Warm the kernel cache, set the thread count, and choose an autotune level.
:::

::::

```{toctree}
:hidden:

benchmarks
tuning_guide
```
