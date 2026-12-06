# Benchmarks

| Path | Contents |
|---|---|
| [`workloads/`](workloads) | The four models of [`examples/`](../examples), timed against PyTorch and PyG ([README](workloads/README.md)). |
| [`kernels/`](kernels) | SpMV, SpMM, SDDMM and SpGEMM on 94 SuiteSparse matrices, each written once with PyTorch and once with Scorch. |
| [`autotune/`](autotune) | Collects timings, trains and checks the model of the `learned` autotune level for this machine. |
| `harness.py` | The timing harness all of them use: correctness check first, shuffled rounds, an A/A test, two passes. |
| `report.py` | Tables and figures from one or more result directories. |
| `suitesparse.py` | Finds, reads and downloads SuiteSparse matrices. |

Each script's module docstring describes what it measures and its commands; `--help`
lists its options. Results go to `bench/results/`, which git ignores.

```shell
python bench/workloads/gcn.py --smoke        # a quick check that the setup works
python bench/kernels/kernels.py download
python bench/kernels/kernels.py run
python bench/report.py bench/results/kernels/<run>
```

The [benchmarks page](../docs/source/performance/benchmarks.md) of the documentation
describes the method and the grids.
