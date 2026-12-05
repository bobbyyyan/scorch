# Graph convolutional network (GCN)

A graph convolutional network classifies the nodes of a graph. Each layer combines
every node's features with those of its neighbors, which is a product of the
sparse adjacency matrix $A$ and the dense node-feature matrix $H$: an SpMM. This
tutorial builds the two-layer GCN of `examples/gcn/scorch_gcn.py` with Scorch and
runs it on a five-node graph, without PyTorch Geometric or a dataset.

Each layer computes

$$H' = A \, H \, W + b,$$

where $A$ is the `[N, N]` sparse adjacency matrix, $H$ the `[N, F]` node features,
and $W$, $b$ the weight and bias of a linear layer. The example uses $A$ as
stored: the PyTorch Geometric reference model in `pyg_gcn.py` sets
`normalize=False` and `add_self_loops=False`, so there is no self-loop or degree
normalization as in Kipf and Welling's GCN. The model stacks two layers:
`conv1 → relu → dropout → conv2 → log_softmax`.

## Imports

The example imports Scorch under the name `torch`:

```python
import scorch as torch
import torch.nn as nn
import torch.nn.functional as F
```

`import scorch as torch` makes `torch.matmul` and `torch.einsum` Scorch's
functions and adds Scorch's own names, such as `torch.from_coo`. The other
PyTorch names on this page (`torch.rand`, `torch.zeros`, `nn.Linear`, `F.relu`)
are PyTorch's own, and `import torch.nn` imports PyTorch's `nn` package. The
kernel tutorials use `import torch` and `import scorch` as separate names; both
styles call the same functions.

## The graph-convolution layer

```python
class GraphConvolution(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x, adjacency):
        out = torch.matmul(adjacency, x, format="dd")  # SpMM: sparse A times dense X
        out = self.lin(out)
        out += self.bias
        return out
```

`torch.matmul(adjacency, x, format="dd")` multiplies the sparse adjacency matrix
by the dense features and returns a dense `torch.Tensor`. `format="dd"` names a
dense result, which is what a sparse × dense product returns without the keyword,
so `matmul` removes the keyword and computes the call as if it were not given.
`self.lin` applies $W$ and `self.bias` adds $b$. The example creates the bias with
`torch.empty` and loads trained weights over it; this page uses `torch.zeros` so
the layer can run untrained.

## Building the adjacency matrix

`adjacency` is an {class}`~scorch.STensor`. The toy graph below has five nodes, a
self-loop at each, and one edge in each direction between nodes 0 and 1. Three
constructors build it from the data you have:

```python
torch.manual_seed(0)

N, F_in, H, C = 5, 8, 4, 3          # nodes, input features, hidden units, classes

# Edges as (source, target) pairs.
edge_index = torch.tensor([[0, 1, 2, 3, 4, 0, 1],
                           [0, 1, 2, 3, 4, 1, 0]])
x = torch.rand(N, F_in)

# 1. From an edge list: COO
adj_coo = torch.from_coo(
    indices=edge_index,                         # [2, E] integer tensor
    values=torch.ones(edge_index.shape[1]),     # edge weights
    shape=(N, N),
)
print(adj_coo.format)                           # o,o

# 2. From a PyTorch CSR tensor
A_dense = torch.zeros(N, N)
A_dense[edge_index[0], edge_index[1]] = 1.0
adj_csr = torch.from_csr(A_dense.to_sparse_csr())
print(adj_csr.format)                           # d,s

# 3. From a dense tensor, converted to CSR
adj_ds = torch.from_torch(A_dense).to_sparse("ds")
print(adj_ds.format)                            # d,s
```

All three hold the same matrix. The COO tensor's product with dense features runs
Scorch's hand-written COO × dense kernel (`float32` only), and the CSR tensors'
runs the hand-written CSR × dense kernel. `scorch_gcn.py` uses the second
constructor on `data.adj_t`, the PyTorch CSR tensor that PyTorch Geometric's
`ToSparseTensor(layout=torch.sparse_csr)` transform produces (see
`examples/gcn/utils.py`), and the first on the edge list of each Reddit
mini-batch. {doc}`The format system </user_guide/format_system>` describes
`"ds"`, `"oo"` and the other format strings.

## One layer, checked against PyTorch

```python
conv = GraphConvolution(F_in, H)
ref = F.relu(conv.lin(A_dense @ x) + conv.bias)

for adjacency in (adj_coo, adj_csr, adj_ds):
    h = F.relu(conv(x, adjacency))
    assert torch.allclose(h, ref, atol=1e-3, rtol=1e-3)

print(h.shape)                                  # torch.Size([5, 4])
```

The reference uses the `@` operator, which runs PyTorch's own kernel under
`import scorch as torch`, so the check compares Scorch's product with PyTorch's.
The tolerance `atol = rtol = 1e-3` is the one Scorch's tests use.

## Two layers

This is the model of `scorch_gcn.py` (`CustomGCN` there):

```python
class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GraphConvolution(in_channels, hidden_channels)
        self.conv2 = GraphConvolution(hidden_channels, out_channels)

    def forward(self, x, adjacency):
        x = F.relu(self.conv1(x, adjacency))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, adjacency)
        return F.log_softmax(x, dim=1)


model = GCN(F_in, H, C).eval()
with torch.no_grad():
    pred = model(x, adj_csr).argmax(dim=1)      # one predicted class per node
print(pred.shape)                               # torch.Size([5])
```

## Running the full example

The scripts in `examples/gcn/` train the model with PyTorch Geometric and run
inference with Scorch, PyTorch, PyTorch Geometric or DGL. Run them from
`examples/gcn/`:

```bash
python pyg_gcn.py --mode train --dataset cora   # writes weights/gcn_cora_weights.pth
python scorch_gcn.py --dataset cora             # Scorch inference with those weights
python pyg_gcn.py --dataset cora                # PyTorch Geometric inference
```

| Script | What it does | Flags (defaults) |
|---|---|---|
| `pyg_gcn.py` | Trains the model (`--mode train`) and saves `weights/gcn_<dataset>_weights.pth`, or runs inference (`--mode test`) | `--mode` (`test`), `--dataset` (`cora`), `--batch-size` (2), `--epochs` (200) |
| `scorch_gcn.py` | Loads the weights, runs inference with Scorch, and prints the inference time and the test accuracy | `--dataset` (`cora`), `--batch-size` (2) |
| `torch_gcn.py` | Inference with PyTorch | `--dataset`, `--batch-size`, `--sparse`, `--gather`, `--gpu` |
| `dgl_gcn.py` | Inference with DGL on `cora`, `citeseer` or `pubmed` | `--dataset` |

`scorch_gcn.py` and `torch_gcn.py` have no `--mode` flag. The hidden layer has
128 units in every script, so the weights from `pyg_gcn.py` load into the others.
All the scripts run on the CPU, except `torch_gcn.py --gpu`.

**Datasets.** `--dataset` takes `cora`, `citeseer` and `pubmed` (PyTorch
Geometric's `Planetoid`), `ogbn-arxiv` (OGB) and `reddit` (PyTorch Geometric's
`Reddit`). They are downloaded into `./data/<dataset>` on first use. On `reddit`,
`pyg_gcn.py` trains and `scorch_gcn.py` infers in mini-batches of `--batch-size`
nodes; the other graphs run full-batch.

**Dependencies.** `utils.py` imports `torch_geometric` and `ogb` for every
dataset, and the scripts use `tqdm`; `setup.sh` installs none of them. In
`examples/gcn/`, `pip install -r requirements.txt` installs them. `torch_gcn.py`
also needs `torch_scatter`, which PyPI has only as source code that compiles
against the installed PyTorch: install it with
`pip install --no-build-isolation torch-scatter`. `dgl_gcn.py` needs DGL in an
environment of its own, because DGL's latest release (2.4.0) supports PyTorch up
to 2.4 and Scorch needs 2.6 or later; the DGL scripts do not import Scorch.

The CGO 2026 paper reports 1.05–5.80× speedups over PyTorch Sparse on end-to-end
graph neural network, sparse autoencoder and sparse transformer workloads,
measured on an Intel Core i9-14900K and an Apple M1 Ultra with the paper's version
of Scorch.

## See also

- {doc}`SpMM </tutorials/spmm>`: the product `torch.matmul(adjacency, x)`.
- {doc}`Neural-network operations </user_guide/neural_network_ops>`:
  {func}`~scorch.sparse_linear`, {func}`~scorch.sparse_attention` and the other
  fused functions.
- {doc}`The format system </user_guide/format_system>`: what `"dd"`, `"ds"` and
  the other format strings mean.
