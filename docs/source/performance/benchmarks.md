# Benchmarks

The scripts in `bench/` time Scorch's kernels (SpMV, SpMM, SpGEMM, SDDMM) and
three application workloads (graph convolutional networks, sparse autoencoders
and sparse attention) against PyTorch and, for some workloads, PyG and DGL. This
page gives the published result and lists the scripts and how to run them.

## Published result

The [CGO 2026 paper](https://doi.org/10.1109/CGO68049.2026.11394842) reports
1.05–5.80× speedups over PyTorch Sparse on end-to-end graph neural network,
sparse autoencoder and sparse transformer workloads, measured on an Intel Core
i9-14900K and an Apple M1 Ultra with the paper's version of Scorch.

Run times depend on the CPU, its cache sizes, the thread count and the matrix.
To get numbers for your machine, run the harnesses below on it.

:::{note}
Scorch's kernels run on the CPU. A call that goes to the compiler compiles a
kernel the first time it meets a new combination of operation, formats and
dtype, and later calls load it from the cache (see the {doc}`tuning guide </performance/tuning_guide>`). The harnesses
run warm-up iterations before they time, so compilation is not part of the
measured times.
:::

## Running the harnesses

Run the scripts from the repository root with the `scorch` environment active:

```bash
conda activate scorch
```

The scripts import a shared module, `bench/_utils.py`, which needs pandas,
seaborn and matplotlib in addition to `requirements.txt`. Results are printed;
most scripts also write CSV files and plots to `bench_results/` in the current
directory (`--output-dir` changes it). Git ignores `*.csv` files.

### Application workloads

Each script has a `train` step, which trains a model and saves its weights to
`weights/`, and a `bench` step, which times inference. Datasets are downloaded to
`data/` on first use.

| Script | What it measures |
|--------|------------------|
| `bench_gcn.py` | Inference of a two-layer GCN (Kipf and Welling, symmetric normalization) with PyTorch, Scorch, Scorch with `@scorch.fuse`, PyG and DGL, on Cora, Citeseer, PubMed, Reddit, ogbn-arxiv and ogbn-products. |
| `bench_sparse_autoencoder.py` | Inference of autoencoders whose weights are magnitude-pruned to sparsities from 0.5 to 0.99, with dense PyTorch, sparse PyTorch, Scorch and PyG (add `--frameworks ... scorch-fused` for `sparse_linear`), on MNIST, Fashion-MNIST, KMNIST, SVHN and STL-10. |
| `bench_sparse_transformer.py` | Inference of a transformer with Longformer-style attention (a sliding window and global tokens) on IMDB at increasing sequence lengths, with dense PyTorch, sparse PyTorch, Scorch with separate SDDMM, softmax and SpMM calls, and Scorch with `sparse_attention`. |

```bash
python bench/bench_gcn.py train --dataset cora
python bench/bench_gcn.py bench --dataset cora

python bench/bench_sparse_autoencoder.py train --model mnist
python bench/bench_sparse_autoencoder.py bench --model mnist

python bench/bench_sparse_transformer.py train
python bench/bench_sparse_transformer.py bench
```

`--dataset all` and `--model all` run every dataset or model; `bench --help`
lists the other options of each script.

`bench_gcn.py` loads Cora, Citeseer, PubMed and Reddit with PyG and the OGB
datasets with `ogb`; `pip install -r bench/requirements-gcn.txt` installs PyG,
DGL and `ogb`, and frameworks that are not installed are skipped. The
autoencoder datasets come from `torchvision`. Each script has a README in
`bench/` (`README_GCN.md`, `README_sparse_autoencoder.md`,
`README_sparse_transformer.md`) with its options and setup.

### Kernels

These scripts time Scorch and PyTorch on matrices from the SuiteSparse Matrix
Collection. `bench_spmv.py`, `bench_spmm.py`, `bench_spmspm.py` and
`bench_sddmm.py` download the matrices they need with `curl` into
`~/.cache/scorch_suitesparse` on first use; the others read matrices already on
disk.

| Script | What it measures | Command |
|--------|------------------|---------|
| `bench_spmv.py` | SpMV, `A @ v`, on 21 matrices. | `python bench/bench_spmv.py` |
| `bench_spmm.py` | SpMM, `A @ B` with `B` of `--k` columns (default 128), on the same 21 matrices, or with `--matrix-set full` on every matrix in the cache. Each matrix runs in a subprocess. | `python bench/bench_spmm.py --k 128` |
| `bench_spmspm.py` | SpGEMM, `A @ Aᵀ` in CSR, on 15 matrices. | `python bench/bench_spmspm.py` |
| `bench_sddmm.py` | SDDMM, `S ⊙ (A B)` with inner dimension `--k` (default 128), on the 21 matrices. | `python bench/bench_sddmm.py` |
| `bench_spmm_variants.py` | The SpMM kernels in `scorch_ops` and PyTorch's SpMM on a fixed sample of matrices found in the cache. | `python bench/bench_spmm_variants.py` |
| `readme_benchmarks.py` | SpMV, SpMM (`k` = 16, 64, 256), SDDMM (`k` = 64) and SpGEMM (`A @ A`), each written once with `import torch` and once with `import scorch as torch`, on 94 matrices read from `--matrix-dir`. `report` summarizes one or more result directories. | See below |

`readme_benchmarks.py` reads matrices in Matrix Market or `.npz` form (its module
docstring lists the file layouts) and skips matrices it does not find:

```bash
python bench/readme_benchmarks.py kernels --matrix-dir ~/suitesparse --out results/local
python bench/readme_benchmarks.py report results/local --out results/summary
```

The first four scripts accept `--warmup`, `--repeats`, `--output-dir` and
`--plot-only` (redraw the plot from an existing CSV); `bench_spmm.py --help`
lists the rest.

### Autotuning

These scripts concern the autotune levels described in
{doc}`/user_guide/autotuning`. They are configured with environment variables,
listed in each script's module docstring.

| Script | What it does | Command |
|--------|--------------|---------|
| `bench_tiling_noregress.py` | Times `scorch.matmul` at level `off` and at level `balanced` (`NR_LEVEL` changes it) in alternation, on SuiteSparse matrices from the cache, Reddit from `data/`, autoencoder weights from `weights/` and generated matrices, and prints the ratio and the kernel chosen. | `python bench/bench_tiling_noregress.py` |
| `collect_autotune_data.py` | Times every kernel the autotune levels choose among, on a set of matrices and widths, and writes training data to `bench/bench_results/autotune_train_<os>.csv`. `ATD_QUICK=1` runs a small generated set. | `python bench/collect_autotune_data.py` |
| `train_autotune_model.py` | Trains the `learned` level's model (a scikit-learn gradient-boosted regressor) on that file and writes it where the `learned` level looks for it. | `python bench/train_autotune_model.py` |
| `verify_learned.py` | Times `scorch.matmul` at levels `off`, `analytic`, `balanced` and `learned`, and checks the results. | `python bench/verify_learned.py` |

The other scripts in `bench/` are studies of individual kernels and scheduling
choices; each describes itself in its module docstring.

:::{warning}
A time measured on one CPU does not carry over to another: the cache sizes, the
mix of performance and efficiency cores, and the thread count all change it.
Measure on the target machine, over a range of shapes, formats and densities.
:::

## See also

- {doc}`/user_guide/autotuning`: the autotune levels and the conditions under
  which a tiled kernel is chosen.
- {doc}`/performance/tuning_guide`: compile caching, threads and the
  neural-network kernels.
- {doc}`/development/building`: building the native extension.
