# Graph convolutional network

Node classification with the graph convolutional network of Kipf and Welling
(ICLR 2017), trained and evaluated on Scorch. Each layer multiplies the normalized
adjacency matrix of the graph, a sparse matrix, with dense node features;
`scorch.matmul` computes that product and its gradient.

| File | Contents |
|---|---|
| `model.py` | The model (`GCN`, `GCNConv`), each dataset's settings (`PRESETS`), and `fused_inference`, which fuses each sparse product with its bias add and ReLU. Imports only PyTorch and Scorch. |
| `data.py` | Dataset loading, the normalized adjacency `D^-1/2 (A + I) D^-1/2` as a PyTorch CSR tensor, and a synthetic graph for tests. |
| `train.py` | Full-graph training and evaluation. |

## Run

```shell
pip install -r ../requirements.txt
python train.py --dataset cora
python train.py --dataset ogbn-arxiv
```

Datasets download on first use into `$SCORCH_DATA_DIR`, or `~/.cache/scorch/data`
when it is not set; `--data-dir` overrides both. The script prints the test accuracy
at the epoch with the best validation accuracy, the accuracy the source reports, and
the training time per epoch.

| Dataset | Nodes | Stored entries of the adjacency | Model | Source of the settings | Reported test accuracy |
|---|---:|---:|---|---|---:|
| `cora` | 2,708 | 13,264 | 2 layers, 16 hidden | Kipf and Welling 2017 | 81.5% |
| `citeseer` | 3,327 | 12,431 | 2 layers, 16 hidden | Kipf and Welling 2017 | 70.3% |
| `pubmed` | 19,717 | 108,365 | 2 layers, 16 hidden | Kipf and Welling 2017 | 79.0% |
| `ogbn-arxiv` | 169,343 | 2,484,941 | 3 layers, 256 hidden, batch norm | OGB reference GCN | 71.7% |
| `reddit` | 232,965 | 114,848,857 | 2 layers, 128 hidden | FastGCN (Chen et al. 2018) | — |
| `ogbn-products` | 2,449,029 | 126,167,053 | 3 layers, 256 hidden | OGB reference full-batch GCN | 75.6% |

`reddit` and `ogbn-products` need tens of gigabytes of memory to train on the full
graph.

## Using the model in your own code

```python
import torch
import scorch
from data import load_graph, normalized_adjacency
from model import GCN, PRESETS, fused_inference

graph = load_graph("cora")
adj = normalized_adjacency(graph.edge_index, graph.num_nodes)    # torch sparse CSR
model = GCN.from_preset(PRESETS["cora"], graph.num_features, graph.num_classes)
log_probs = model(graph.x, adj)                                  # scorch.matmul inside
```

`GCNConv.forward` is `scorch.matmul(adj, self.lin(x)) + self.bias`. Written with
`torch.matmul`, the same model runs on Scorch after `import scorch as torch`.

## Timing

`bench/workloads/gcn.py` times this model against PyTorch and PyTorch Geometric,
for inference and for one training step; see `bench/workloads/README.md`.
