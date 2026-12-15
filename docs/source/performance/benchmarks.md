# Benchmarks

The benchmarks in `bench/` time Scorch against PyTorch on four models and on the four
sparse kernels, and train the model of the `learned` autotune level. Every
benchmark checks each implementation's result before timing it, and records a second,
independent run of one Scorch implementation to measure the noise of the machine.

Run times depend on the CPU, its cache sizes, the thread count and the input. To get
numbers for your machine, run the benchmarks below on it.

## Results with the current version

The figures show runs of the model and kernel benchmarks described below, with Scorch
used as a drop-in replacement (`import scorch as torch`), on two machines: an Intel
Core i9-14900K with 24 threads and an Apple M5 Max with 6 threads, PyTorch's default
thread count on each. A tab above the figures selects the machine. The note under each
figure names the commit, and the table under it lists every time. Hover over a row or
a dot, or move to it with the keyboard, for every implementation's time in that cell.

Scorch is the fastest implementation on every graph on both machines, in inference and
in a training step: on the Intel machine by 1.1× to 2.7× in inference and 1.4× to
10.5× in training, and on the M5 by 1.05× to 4.1× and 1.2× to 22×.

In the sparse autoencoder's decode on the Intel machine, PyTorch's `F.embedding_bag` is
faster than Scorch: 2.3× to 2.9× at 64 and 1,024 tokens, 1.15× at 8,192, and within
the noise at 32,768. Against the dense decode, Scorch is 24× to 150× faster and
`F.embedding_bag` 41× to 358×. On the M5, Scorch is faster than `F.embedding_bag` in 7
of the 8 decode cases, by 1.08× to 1.9×, and slower in 1, by 1.08×, at 64 tokens with
32,768 latents; against the dense decode, Scorch is 38× to 259× faster and
`F.embedding_bag` 34× to 141×. In the whole autoencoder the decode is at most 3.3% of
the time on the Intel machine, and on both machines every sparse implementation takes
the same time within the noise.

In the pruned autoencoder on the Intel machine, Scorch is faster than every other
implementation in 46 of the 54 cases, by up to 3.2×, and within the noise in 4, all at
50% zeros. It is slower than the dense `F.linear` in 4: at 50% zeros with batches of
1,024 on SVHN and STL-10 (1.8× and 2.1×), at 70% zeros with batches of 1,024 on
STL-10 (1.35×), and at 99% zeros on MNIST one image at a time (1.07×). The fused
`sparse_linear_fm` is as fast as the drop-in or faster with batches of 64 and 1,024 on
MNIST and SVHN, but takes about twice as long on MNIST one image at a time from 70%
zeros, and two to three times as long with batches of 1,024 on STL-10 below 99% zeros.
On the M5, Scorch is faster in 36 of the 54 cases, by up to 10×, and within the noise
in 1. It is slower in 17, by up to 4.0×: with batches of 1,024 at 50% and 70% zeros,
and at 80% on SVHN and STL-10; with batches of 64 at 50% zeros; on MNIST one image at
a time below 99% zeros; and on SVHN one image at a time at 99% zeros. The fastest other
implementation is the dense `F.linear` in all of these but the last, where it is PyG's
`SparseTensor`.

In sparse attention on the Intel machine, the drop-in arm, attention written with
Scorch's `einsum`, `sparse_softmax_csr` and `matmul` one head at a time, is slower than
the fastest other implementation in all 40 cases, by 1.75× to 4.1×. The fastest other
is SDPA with a boolean mask at 1,024 tokens, FlexAttention at 8,192 and 16,384, and
either one at 2,048 and 4,096. `scorch.sparse_attention`, with the sequences packed
into one block-diagonal pattern, is faster than the fastest other in 12 cases, 9 of
them with the Longformer pattern at width 256, by up to 1.44×; within the noise in 3;
and slower in 25, by up to 1.72×, including every case of BigBird at width 768.

FlexAttention does not run on the M5: `torch.compile`, which it needs, stops with
"torch.compile on current platform is not supported for CPU". The fastest other
implementation there is SDPA with a boolean mask in every case. The drop-in arm is
slower in every case up to 4,096 tokens, by 1.33× to 4.1×, and faster in 14 of the 16
cases at 8,192 and 16,384 tokens, by up to 2.3×; of the other 2, both BigBird in
batches of 8 at 8,192 tokens, one is within the noise and one 1.14× slower.
`scorch.sparse_attention` is faster than SDPA in 17 cases, all from 4,096 tokens, by
up to 4.3×; within the noise in 2; and slower in 21, by up to 2.6×, including every
case at 1,024 and 2,048 tokens.

The Intel kernel results use Scorch
[commit `8121e10d`](https://github.com/bobbyyyan/scorch/commit/8121e10d28e9ea19356016a7c173f9d954935ecc).
Across the 94 SuiteSparse matrices, Scorch's SpMV is faster than PyTorch's on 85,
slower on 7 and within the 6.8% noise band on 2. The median speedup is
2.78× across all 94 matrices. Scorch is faster on 43 of the 48 matrices with fewer
than a million nonzeros and on 42 of the 46 with at least a million.

Scorch's SpMM is faster on every timed matrix with k = 16 and 64. With k = 256,
it is faster on 85 of 86 matrices and within the noise on one. The median speedups
at these three widths are 3.32×, 2.73× and 2.60×, respectively.

For SDDMM, Scorch is faster on 6 matrices, slower on 80 and within the noise on 6.
The median speedup is 0.38×. For SpGEMM, Scorch is faster on 51 matrices, slower
on 4 and within the noise on 2. The median speedup is 2.68×. The kernel charts
cover Intel only.

```{bench-results}
:design: A
```

## Setup

Run the benchmarks from the repository root, with Scorch installed:

```bash
pip install -r bench/workloads/requirements.txt
pip install --no-build-isolation torch-scatter torch-sparse
```

The first line installs the datasets' packages, PyG, and matplotlib for `report.py`'s
figures. `torch-sparse`, PyG's `SparseTensor`, and `torch-scatter`, which it imports,
build against the installed PyTorch; without them the PyG arms are recorded as
unsupported and the other arms run. Datasets download on first use into
`$SCORCH_DATA_DIR` (by default `~/.cache/scorch/data`); `--data-dir` overrides it.

## How a benchmark measures

The benchmarks share one harness, `bench/harness.py`. A benchmark is a list of
*cells*, one input in one phase, and each cell has *arms*, the implementations it
compares. PyTorch is the baseline arm of every cell.

1. **Correctness first.** Each arm is prepared and called once; the time of that
   first call, which includes any kernel compilation, is recorded on its own. Its
   result is compared with a float64 reference, and an arm with a wrong result is
   not timed: the run records it and exits with status 1.
2. **Shuffled rounds.** Every arm then runs once per round, in an order shuffled for
   each round with a seeded generator, until each arm has run `--min-rounds` times
   and for `--budget` seconds.
3. **A/A test.** One Scorch arm is timed twice, as two independent arms. The ratio of
   their medians measures the noise; a speedup inside that band is not distinguishable
   from 1.
4. **Two passes.** All cells are measured twice, the second pass in reverse order,
   and the speedup is the geometric mean of the two passes' median ratios.
5. **One process per cell.** Each cell runs in a new Python process, so nothing one
   cell leaves behind (compiled-code caches, memory the allocator keeps) affects the
   next. If the operating system ends that process, for example for lack of memory,
   the arm it was running is recorded and the cell's other arms run in a new
   process. `--in-process` runs every cell in one process, for a debugger or
   profiler.

Each run writes `results.csv` (one row per cell, arm and pass) and `environment.json`
(CPU, threads, library versions, git commit) to `bench/results/<benchmark>/<UTC
time>/`. `--resume` continues an interrupted run, `--threads` sets the thread count,
and `--smoke` runs a small version that needs no downloads. `bench/report.py` turns
one or more runs, from one or several machines, into tables and figures:

```bash
python bench/report.py bench/results/gcn/<run> [<run on another machine> ...]
```

## Models

The scripts in `bench/workloads/` each time a model of `examples/`, with the settings
its example trains with. The {doc}`tutorials </tutorials/index>` walk through the
models.

| Benchmark | Model and inputs | Arms |
|---|---|---|
| `gcn.py` | GCN inference and one training step on Cora, CiteSeer, PubMed, ogbn-arxiv, Reddit and ogbn-products | `torch.sparse.mm`; PyG's `GCNConv` on a `SparseTensor`; `scorch.matmul`; `scorch.fuse` (inference) |
| `sparse_attention.py` | One encoder layer with Longformer or BigBird attention, Long Range Arena and base sizes, 1,024 to 16,384 tokens, batches of 1 and 8 | `scaled_dot_product_attention` with a boolean mask; FlexAttention; Scorch's `einsum`, `sparse_softmax_csr` and `matmul`; `scorch.sparse_attention` |
| `sparse_autoencoder.py` | OpenAI's TopK autoencoders for GPT-2 small (32,768 and 131,072 latents): the decode and the whole autoencoder, 64 to 32,768 tokens | the dense decode; `F.embedding_bag`; `torch.sparse.mm`; `scorch.matmul` |
| `pruned_autoencoder.py` | Image autoencoders pruned to 50–99% zeros, on MNIST, SVHN and STL-10, batches of 1, 64 and 1,024 | `F.linear` with dense weights; `torch.sparse.mm`; PyG's `SparseTensor`; `scorch.matmul`; `scorch.sparse_linear_fm` |

```bash
python bench/workloads/gcn.py --datasets cora pubmed ogbn-arxiv
python bench/workloads/sparse_attention.py --patterns longformer --sizes base
python bench/workloads/sparse_autoencoder.py --families v5_32k
# The pruned-autoencoder benchmark reads the models train.py saves:
python examples/pruned_autoencoder/train.py --dataset mnist
python bench/workloads/pruned_autoencoder.py --datasets mnist
```

`--help` lists each benchmark's options; `bench/workloads/README.md` describes the
arms and the data in more detail.

## Kernels

`bench/kernels/kernels.py` times SpMV, SpMM (with 16, 64 and 256 columns), SDDMM and
SpGEMM on 94 matrices of the [SuiteSparse Matrix Collection](https://sparse.tamu.edu/)
with 10⁴ to 2.9 × 10⁷ stored entries, drawn with a fixed seed from 16 strata of size
and mean entries per row. Each operation is written once with PyTorch and once with
Scorch, on the same PyTorch CSR tensor. A result passes when every entry is within the
rounding-error bound of a float32 sum of its products, with gradual underflow (Higham,
*Accuracy and Stability of Numerical Algorithms*, chapters 2 and 3), of a float64
reference.

```bash
python bench/kernels/kernels.py download  # the 94 matrices, into ~/suitesparse
python bench/kernels/kernels.py run
python bench/kernels/kernels.py run --ops spmv spmm64 --only filter2D bcsstk12
python bench/report.py bench/results/kernels/<run>
```

For more than 24 matrices, `report.py` gives the distribution of the speedups: the
geometric mean, median, quartiles and range, and the number of matrices on which
Scorch is slower.

## Autotuning

`bench/autotune/autotune.py` trains and checks the model of the `learned` autotune
level ({doc}`/user_guide/autotuning`) for the machine it runs on:

```bash
pip install -r bench/autotune/requirements.txt   # scikit-learn
python bench/autotune/autotune.py download       # nine SuiteSparse matrices
python bench/autotune/autotune.py collect        # time the candidate kernels
python bench/autotune/autotune.py train          # fit the model
python bench/autotune/autotune.py verify         # time every level
```

`collect` times every kernel the level chooses among on synthetic matrices, three
graphs of the GCN example and nine SuiteSparse matrices, at widths from 64 to 8,192.
`train` fits the model, reports how close each level's choice comes to the fastest
kernel on matrices held out of training, and writes the model where the `learned`
level loads it. `verify` times `scorch.matmul` at levels `off`, `analytic`,
`balanced` and `learned` with the harness above.

:::{note}
The scripts these sections replace (`bench_gcn.py`, `bench_sparse_autoencoder.py`,
`bench_sparse_transformer.py`, `readme_benchmarks.py`, the `bench_sp*.py` kernel
scripts, `examples/kernels/` and the autotune scripts) are in release
[0.1.0](https://github.com/bobbyyyan/scorch/tree/v0.1.0/bench).
:::

## See also

- {doc}`/user_guide/autotuning`: the autotune levels and when a tiled kernel is
  chosen.
- {doc}`/performance/tuning_guide`: compile caching, threads and the
  neural-network kernels.
- {doc}`/tutorials/index`: the models and kernels, step by step.
