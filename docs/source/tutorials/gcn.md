# Graph convolutional network (GCN)

A graph convolutional network (Kipf and Welling, ICLR 2017) classifies the nodes of a
graph. Each layer computes

$$H' = \hat{A} \, (H W) + b, \qquad \hat{A} = D^{-1/2} (A + I) \, D^{-1/2},$$

where $A$ is the graph's adjacency matrix, $I$ adds a self-loop at every node, $D$ is
the diagonal matrix of the degrees of $A + I$, $H$ holds one row of features per node,
and $W$, $b$ are the layer's weight and bias. $\hat{A}$ is sparse, with one stored
entry per edge and per node, so $\hat{A}\,(HW)$ is a sparse-dense matrix product
(SpMM). {func}`scorch.matmul` computes it and its gradient with Scorch's kernels; the
rest of the model is ordinary PyTorch.

This page builds $\hat{A}$ for a small graph, runs one layer forward and backward
against PyTorch, and then walks through the model of `examples/gcn/`, which trains on
Cora, CiteSeer, PubMed, ogbn-arxiv, Reddit and ogbn-products.

## The normalized adjacency matrix

A graph usually arrives as an edge list: a `[2, E]` tensor of (source, target) pairs.
For an undirected graph it holds both directions of every edge. $\hat{A}$ adds a
self-loop per node and scales the entry for edge $(i, j)$ by $1/\sqrt{d_i d_j}$:

```python
import torch
import scorch

n = 5
edge_index = torch.tensor([[0, 1, 1, 2, 3, 4],
                           [1, 0, 2, 1, 4, 3]])     # both directions of 3 edges

loops = torch.arange(n)
row = torch.cat([edge_index[0], loops])             # A + I
col = torch.cat([edge_index[1], loops])
order = torch.argsort(row * n + col)                # CSR order: by row, then column
row, col = row[order], col[order]
deg = torch.bincount(row, minlength=n).float()      # degrees of A + I
values = deg[row].rsqrt() * deg[col].rsqrt()        # 1 / sqrt(d_i d_j)
crow = torch.zeros(n + 1, dtype=torch.long)
crow[1:] = torch.cumsum(torch.bincount(row, minlength=n), 0)
adj = torch.sparse_csr_tensor(crow, col, values, (n, n), check_invariants=True)
```

`adj` is an ordinary PyTorch CSR tensor; Scorch takes it as it is.
`check_invariants=True` makes PyTorch check that the arrays form a valid CSR matrix.
`examples/gcn/data.py` builds $\hat{A}$ the same way for the datasets:

```{literalinclude} ../../../examples/gcn/data.py
:start-at: def normalized_adjacency
:end-before: def _masks
```

## One layer, forward and backward

The weight is applied first, so the sparse product works on the layer's output
width rather than its input width:

```python
torch.manual_seed(0)
x = torch.rand(n, 8)
lin = torch.nn.Linear(8, 4, bias=False)
bias = torch.zeros(4, requires_grad=True)

h = scorch.matmul(adj, lin(x)) + bias               # SpMM: sparse adj times dense x W^T
ref = adj.to_dense() @ lin(x) + bias                # the same layer, dense, in PyTorch
assert torch.allclose(h, ref, atol=1e-3, rtol=1e-3)

grad_scorch = torch.autograd.grad(h.square().sum(), lin.weight)[0]
grad_torch = torch.autograd.grad(ref.square().sum(), lin.weight)[0]
assert torch.allclose(grad_scorch, grad_torch, atol=1e-3, rtol=1e-3)
```

The tolerance `atol = rtol = 1e-3` is the one Scorch's tests use. Under
`import scorch as torch`, `torch.matmul(adj, lin(x))` is the same call: Scorch's
`matmul` takes PyTorch tensors and returns a PyTorch tensor, and every name Scorch
does not define is PyTorch's.

## The model

`examples/gcn/model.py` stacks these layers. Hidden layers apply batch normalization
(for ogbn-arxiv), ReLU and dropout; the output is the log-probability of each class:

```{literalinclude} ../../../examples/gcn/model.py
:start-at: class GCNConv
:end-before: @scorch.fuse
```

`PRESETS` in the same file holds each dataset's settings, from the paper that set
them: Kipf and Welling's for the three citation graphs (two layers, 16 hidden units,
weight decay on the first layer only), the OGB reference GCN for ogbn-arxiv and
ogbn-products (three layers, 256 hidden units), and FastGCN's hidden width for
Reddit.

For inference, `fused_inference` runs the same model with each sparse product, its
bias add and its ReLU fused into one kernel by {func}`scorch.fuse`. Under autograd
`scorch.fuse` runs the operations one by one, so training uses the model above:

```{literalinclude} ../../../examples/gcn/model.py
:start-at: @scorch.fuse
:end-at: return torch.relu
```

## Run the example

```bash
pip install -r examples/requirements.txt          # the dataset packages
python examples/gcn/train.py --dataset cora
python examples/gcn/train.py --dataset ogbn-arxiv --threads 8
```

The datasets download on first use into `$SCORCH_DATA_DIR` (by default
`~/.cache/scorch/data`). Training is full-graph. The script prints the test accuracy
at the epoch with the best validation accuracy, next to the accuracy the settings'
source reports, and the time per epoch; `examples/gcn/README.md` lists the datasets
and the reported accuracies.

## Measure it

`bench/workloads/gcn.py` times this model's inference and one training step against
PyTorch's `torch.sparse.mm` and PyTorch Geometric's `SparseTensor`, with Scorch used
both ways: the drop-in `scorch.matmul` and, for inference, `fused_inference`.

```bash
pip install -r bench/workloads/requirements.txt
python bench/workloads/gcn.py --datasets cora pubmed ogbn-arxiv
python bench/report.py bench/results/gcn/<run>
```

{doc}`Benchmarks </performance/benchmarks>` describes the measurement method and the
other workloads.

## See also

- {doc}`SpMM </tutorials/spmm>`: the product `scorch.matmul(adj, x)` on its own.
- {doc}`Neural-network operations </user_guide/neural_network_ops>`:
  {func}`~scorch.fuse` and the other fused functions.
- {doc}`Sparse tensors </user_guide/sparse_tensors>`: gradients through `matmul` and
  `einsum`.
