# Workload benchmarks

Each script times one model of [`examples/`](../../examples) with Scorch against
PyTorch and, where it has one, the strongest other sparse implementation in common
use. Every arm of a cell starts from the same weights and the same input; the arms
differ only in how the sparse operations are computed. PyTorch is the baseline of
every speedup.

| Script | Model | Phases | Grid |
|---|---|---|---|
| `gcn.py` | GCN of [`examples/gcn`](../../examples/gcn), each dataset's published settings | inference; one training step | Cora, CiteSeer, PubMed, ogbn-arxiv, Reddit, ogbn-products |
| `sparse_attention.py` | one encoder layer of [`examples/sparse_attention`](../../examples/sparse_attention) | inference | Longformer and BigBird; width 256 with 4 heads (Long Range Arena) and 768 with 12 heads (base); 1,024 to 16,384 tokens; batches of 1 and 8 |
| `sparse_autoencoder.py` | OpenAI's TopK autoencoders for GPT-2 small, [`examples/sparse_autoencoder`](../../examples/sparse_autoencoder) | the decode; the whole autoencoder | 32,768 and 131,072 latents; 64 to 32,768 tokens |
| `pruned_autoencoder.py` | the pruned autoencoders of [`examples/pruned_autoencoder`](../../examples/pruned_autoencoder) | inference | MNIST, SVHN, STL-10; 50% to 99% zeros; batches of 1, 64 and 1,024 |

## Arms

| Script | Baseline | Other arms | Scorch, drop-in | Scorch, fused |
|---|---|---|---|---|
| `gcn.py` | `torch.sparse.mm` on a CSR adjacency | PyG's `GCNConv` on a `SparseTensor` | `scorch.matmul` | `scorch.fuse` on each product, bias and ReLU (inference) |
| `sparse_attention.py` | `F.scaled_dot_product_attention` with a boolean mask | FlexAttention through `torch.compile`, recorded as unsupported where Inductor cannot compile it for the CPU | `scorch.einsum` for the scores, `scorch.sparse_softmax_csr`, `scorch.matmul`, per head | `scorch.sparse_attention` |
| `sparse_autoencoder.py` | the latents scattered into a dense matrix and `F.linear`, as OpenAI's code decodes | `F.embedding_bag` with per-sample weights; `torch.sparse.mm` | `scorch.matmul` | — |
| `pruned_autoencoder.py` | `F.linear` with the pruned weights stored dense | `torch.sparse.mm`; PyG's `torch_sparse.matmul` | `scorch.matmul` | `scorch.sparse_linear_fm` per layer |

The drop-in arm is what `torch.matmul` and `torch.einsum` run under
`import scorch as torch`. The fused arm uses Scorch's fused functions directly.

## Setup

From the repository root:

```shell
pip install -r bench/workloads/requirements.txt
pip install --no-build-isolation torch-scatter torch-sparse
```

`torch-sparse`, which the PyG arms use, and `torch-scatter`, which it imports, build
against the installed PyTorch;
[PyG's installation page](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
lists prebuilt wheels. Without it the PyG arms are recorded as unsupported.

Datasets, autoencoder files and checkpoints are read from `--data-dir`, by default
`$SCORCH_DATA_DIR` or else `~/.cache/scorch/data`, and download there on first use.
`pruned_autoencoder.py` needs the pruned models, which
`python examples/pruned_autoencoder/train.py --dataset <name>` trains and saves.

## Run

```shell
python bench/workloads/gcn.py --datasets cora pubmed ogbn-arxiv
python bench/workloads/sparse_attention.py --patterns longformer --sizes base --batches 1
python bench/workloads/sparse_autoencoder.py --families v5_32k --phases decode
python bench/workloads/pruned_autoencoder.py --datasets mnist --batches 64
python bench/report.py bench/results/gcn/<run>
```

With no options a script runs its whole grid. `--smoke` runs a small version on
synthetic inputs that needs no downloads; `--threads` sets the thread count;
`--resume --out <run>` continues an interrupted run; `--arms` runs a subset of the
arms.

## Method

[`bench/harness.py`](../harness.py) runs every cell the same way:

1. Each arm is called once and its result compared with a float64 reference
   (`|y - y_ref| <= 1e-3 + 1e-3 |y_ref|`); an arm with a wrong result is not timed,
   and the run exits with status 1. The first call's time, which includes any kernel
   compilation, is recorded on its own.
2. The arms then run in rounds, in an order shuffled for each round, until each has
   run `--min-rounds` times and for `--budget` seconds.
3. One Scorch arm is timed a second time as an independent arm, an A/A test that
   measures the noise of the machine.
4. All cells are measured in two passes, the second in reverse order.
5. Each cell runs in a new process, so no state carries from one cell to the next,
   and a cell the operating system ends (for example for lack of memory) costs only
   the arm it was running (`--in-process` turns this off).

An arm whose estimated memory exceeds what the machine has is recorded as
`skipped_memory` instead of being run. Each run writes `results.csv` and
`environment.json` (CPU, threads, library versions, git commit) to
`bench/results/<workload>/<UTC time>/`. [`bench/report.py`](../report.py) prints
each speedup with the A/A spread of its run, from one or several machines.
