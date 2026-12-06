"""Graphs for the GCN example: loading, normalization, and a synthetic graph.

Datasets, downloaded on first use into ``root`` (default ``$SCORCH_DATA_DIR``, else
``~/.cache/scorch/data``):

=================  ==========================  ==========  =================
name               source                      nodes       stored in A_hat
=================  ==========================  ==========  =================
``cora``           PyG ``Planetoid``           2,708       13,264
``citeseer``       PyG ``Planetoid``           3,327       12,431
``pubmed``         PyG ``Planetoid``           19,717      108,365
``ogbn-arxiv``     OGB ``PygNodePropPred...``  169,343     2,484,941
``reddit``         PyG ``Reddit``              232,965     114,848,857
``ogbn-products``  OGB ``PygNodePropPred...``  2,449,029   126,167,053
=================  ==========================  ==========  =================

The Planetoid graphs use their public split, with each node's features divided by
their sum as Kipf and Welling do; ogbn-* use the official OGB split and Reddit the
split PyG ships. Directed graphs (ogbn-arxiv) are made symmetric, as the OGB
reference GCN does.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

DATASETS = ("cora", "citeseer", "pubmed", "ogbn-arxiv", "reddit", "ogbn-products")


def default_root() -> Path:
    env = os.environ.get("SCORCH_DATA_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "scorch" / "data"


@dataclass
class Graph:
    """A node-classification graph. ``edge_index`` is symmetric, without self-loops
    and without repeated edges."""

    name: str
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    num_classes: int

    @property
    def num_nodes(self) -> int:
        return int(self.x.size(0))

    @property
    def num_features(self) -> int:
        return int(self.x.size(1))


def symmetrize(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Both directions of every edge, without self-loops or repeats, sorted by row."""
    row = torch.cat([edge_index[0], edge_index[1]]).long()
    col = torch.cat([edge_index[1], edge_index[0]]).long()
    keep = row != col
    key = torch.unique(row[keep] * num_nodes + col[keep])
    return torch.stack([key // num_nodes, key % num_nodes])


def normalized_adjacency(
    edge_index: torch.Tensor, num_nodes: int, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """``A_hat = D^-1/2 (A + I) D^-1/2`` as a sparse CSR tensor with int64 indices.

    ``edge_index`` must be symmetric without self-loops (``symmetrize`` returns it
    so); ``D`` is the degree of ``A + I``, so every degree is at least 1.
    """
    loops = torch.arange(num_nodes, dtype=torch.long)
    row = torch.cat([edge_index[0].long(), loops])
    col = torch.cat([edge_index[1].long(), loops])
    order = torch.argsort(row * num_nodes + col)
    row, col = row[order], col[order]
    deg = torch.bincount(row, minlength=num_nodes).to(dtype)
    d_inv_sqrt = deg.pow(-0.5)
    values = d_inv_sqrt[row] * d_inv_sqrt[col]
    crow = torch.zeros(num_nodes + 1, dtype=torch.long)
    crow[1:] = torch.cumsum(torch.bincount(row, minlength=num_nodes), 0)
    # The rows and columns are sorted above, so the invariant check is not needed.
    return torch.sparse_csr_tensor(
        crow, col, values, (num_nodes, num_nodes), check_invariants=False
    )


def _masks(num_nodes: int, split: dict) -> tuple:
    out = []
    for key in ("train", "valid", "test"):
        m = torch.zeros(num_nodes, dtype=torch.bool)
        m[split[key]] = True
        out.append(m)
    return tuple(out)


def _allow_pyg_pickles() -> None:
    # OGB stores processed datasets with torch.save; PyTorch 2.6 and later load only
    # allow-listed classes by default.
    try:
        from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
        from torch_geometric.data.storage import GlobalStorage

        torch.serialization.add_safe_globals(
            [DataEdgeAttr, DataTensorAttr, GlobalStorage]
        )
    except (ImportError, AttributeError):
        pass


@contextlib.contextmanager
def _no_ogb_download_question():
    # OGB asks on stdin before a download larger than 1 GB (ogbn-products is 1.38 GB).
    # The caller already chose the dataset by name, and without a terminal (nohup,
    # Slurm, CI) the question ends the run with EOFError, so answer yes for it.
    import ogb.nodeproppred.dataset_pyg as dataset_pyg

    ask = getattr(dataset_pyg, "decide_download", None)
    if ask is None:
        yield
        return
    dataset_pyg.decide_download = lambda url: True
    try:
        yield
    finally:
        dataset_pyg.decide_download = ask


def load_graph(name: str, root: Optional[Path] = None) -> Graph:
    """Load one of ``DATASETS``, downloading it into ``root`` the first time."""
    root = Path(root) if root is not None else default_root()
    name = name.lower()
    if name in ("cora", "citeseer", "pubmed"):
        from torch_geometric.datasets import Planetoid

        ds = Planetoid(str(root / name), name=name)
        d = ds[0]
        # Kipf and Welling divide each node's bag-of-words features by their sum.
        d.x = d.x / d.x.sum(dim=1, keepdim=True).clamp(min=1)
        masks = (d.train_mask, d.val_mask, d.test_mask)
        y, num_classes = d.y, ds.num_classes
    elif name == "reddit":
        from torch_geometric.datasets import Reddit

        ds = Reddit(str(root / "reddit"))
        d = ds[0]
        masks = (d.train_mask, d.val_mask, d.test_mask)
        y, num_classes = d.y, ds.num_classes
    elif name in ("ogbn-arxiv", "ogbn-products"):
        _allow_pyg_pickles()
        from ogb.nodeproppred import PygNodePropPredDataset

        with _no_ogb_download_question():
            ds = PygNodePropPredDataset(name=name, root=str(root / name))
        d = ds[0]
        masks = _masks(d.num_nodes, ds.get_idx_split())
        y, num_classes = d.y.view(-1), ds.num_classes
    else:
        raise ValueError(f"unknown dataset {name!r}; choose from {', '.join(DATASETS)}")
    n = int(d.num_nodes)
    return Graph(
        name=name,
        x=d.x.float(),
        y=y.long(),
        edge_index=symmetrize(d.edge_index, n),
        train_mask=masks[0],
        val_mask=masks[1],
        test_mask=masks[2],
        num_classes=int(num_classes),
    )


def synthetic_graph(
    num_nodes: int = 2000,
    avg_degree: int = 8,
    num_features: int = 64,
    num_classes: int = 5,
    seed: int = 0,
) -> Graph:
    """A random graph with random features and labels, for tests and smoke runs.
    Degrees follow a power law, so a few rows are much longer than the rest, as in
    the real graphs."""
    g = torch.Generator().manual_seed(seed)
    m = num_nodes * avg_degree // 2
    weights = (torch.arange(1, num_nodes + 1, dtype=torch.float64)) ** -0.8
    src = torch.multinomial(weights, m, replacement=True, generator=g)
    dst = torch.randint(0, num_nodes, (m,), generator=g)
    split = torch.rand(num_nodes, generator=g)
    return Graph(
        name="synthetic",
        x=torch.rand(num_nodes, num_features, generator=g),
        y=torch.randint(0, num_classes, (num_nodes,), generator=g),
        edge_index=symmetrize(torch.stack([src, dst]), num_nodes),
        train_mask=split < 0.6,
        val_mask=(split >= 0.6) & (split < 0.8),
        test_mask=split >= 0.8,
        num_classes=num_classes,
    )
