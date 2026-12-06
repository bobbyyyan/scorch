"""A graph convolutional network (Kipf and Welling, ICLR 2017) on Scorch.

Each layer computes

    H' = A_hat (H W) + b,    A_hat = D^-1/2 (A + I) D^-1/2

where ``A_hat`` is the normalized adjacency matrix of the graph, a sparse matrix with
one row per node, and ``H`` holds the node features. The product of ``A_hat`` with
the dense matrix ``H W`` is a sparse-dense matrix product (SpMM). ``scorch.matmul``
computes it and its gradient with Scorch's kernels; the rest is ordinary PyTorch.

``A_hat`` is a PyTorch sparse CSR tensor (``data.normalized_adjacency`` builds it).
Under ``import scorch as torch``, ``torch.matmul`` is ``scorch.matmul``, so the same
model written with ``torch.matmul`` runs on Scorch unchanged.

This module imports only PyTorch and Scorch, so ``bench/workloads/gcn.py`` and the
tests can load it without the dataset packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn

import scorch


@dataclass(frozen=True)
class Preset:
    """Model and training settings for one dataset, from the paper that set them."""

    hidden: int
    num_layers: int
    dropout: float
    input_dropout: bool
    batch_norm: bool
    lr: float
    weight_decay: float
    epochs: int
    source: str
    weight_decay_first_layer_only: bool = False


_KIPF = "Kipf and Welling, ICLR 2017"
PRESETS: Dict[str, Preset] = {
    "cora": Preset(16, 2, 0.5, True, False, 0.01, 5e-4, 200, _KIPF, True),
    "citeseer": Preset(16, 2, 0.5, True, False, 0.01, 5e-4, 200, _KIPF, True),
    "pubmed": Preset(16, 2, 0.5, True, False, 0.01, 5e-4, 200, _KIPF, True),
    "ogbn-arxiv": Preset(
        256,
        3,
        0.5,
        False,
        True,
        0.01,
        0.0,
        500,
        "OGB reference GCN (Hu et al., NeurIPS 2020)",
    ),
    "ogbn-products": Preset(
        256,
        3,
        0.5,
        False,
        False,
        0.01,
        0.0,
        300,
        "OGB reference full-batch GCN (Hu et al., NeurIPS 2020)",
    ),
    "reddit": Preset(
        128,
        2,
        0.5,
        False,
        False,
        0.01,
        0.0,
        200,
        "hidden width of FastGCN (Chen et al., ICLR 2018)",
    ),
}


class GCNConv(nn.Module):
    """One graph convolution, ``adj @ (x @ W.T) + b``.

    The weight is applied before the sparse product, so the product works on
    ``out_features`` columns. PyTorch Geometric's ``GCNConv`` uses the same order.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return scorch.matmul(adj, self.lin(x)) + self.bias


class GCN(nn.Module):
    """A stack of ``num_layers`` graph convolutions for node classification.

    Hidden layers apply batch normalization (optional), ReLU and dropout. The output
    is the log-probability of each class for every node.
    """

    def __init__(
        self,
        in_features: int,
        hidden: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        input_dropout: bool = False,
        batch_norm: bool = False,
    ) -> None:
        super().__init__()
        dims = [in_features] + [hidden] * (num_layers - 1) + [num_classes]
        self.convs = nn.ModuleList(
            GCNConv(d_in, d_out) for d_in, d_out in zip(dims[:-1], dims[1:])
        )
        self.norms = nn.ModuleList(
            nn.BatchNorm1d(hidden) for _ in range(num_layers - 1) if batch_norm
        )
        self.dropout = dropout
        self.input_dropout = input_dropout

    @classmethod
    def from_preset(cls, preset: Preset, in_features: int, num_classes: int) -> "GCN":
        return cls(
            in_features,
            preset.hidden,
            num_classes,
            num_layers=preset.num_layers,
            dropout=preset.dropout,
            input_dropout=preset.input_dropout,
            batch_norm=preset.batch_norm,
        )

    def parameter_groups(self, weight_decay: float, first_layer_only: bool) -> list:
        """Optimizer parameter groups: weight decay on every parameter, or (as Kipf
        and Welling train it) on the first layer only."""
        if not first_layer_only:
            return [{"params": list(self.parameters()), "weight_decay": weight_decay}]
        first = list(self.convs[0].parameters())
        rest = [p for p in self.parameters() if all(p is not q for q in first)]
        return [
            {"params": first, "weight_decay": weight_decay},
            {"params": rest, "weight_decay": 0.0},
        ]

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        if self.input_dropout:
            x = F.dropout(x, p=self.dropout, training=self.training)
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, adj)
            if len(self.norms):
                x = self.norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return F.log_softmax(self.convs[-1](x, adj), dim=-1)


@scorch.fuse
def _conv_bias_relu(adj: torch.Tensor, h: torch.Tensor, bias: torch.Tensor):
    return torch.relu(scorch.matmul(adj, h) + bias)


@scorch.fuse
def _conv_bias(adj: torch.Tensor, h: torch.Tensor, bias: torch.Tensor):
    return scorch.matmul(adj, h) + bias


@torch.no_grad()
def fused_inference(model: GCN, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
    """``model.eval()(x, adj)`` with each sparse product, its bias add and (when no
    batch normalization sits between them) its ReLU fused into one kernel by
    ``scorch.fuse``. Inference only: under autograd ``scorch.fuse`` runs the
    operations one by one."""
    if model.training:
        raise ValueError(
            "fused_inference needs the model in eval mode: call model.eval()"
        )
    for i, conv in enumerate(model.convs[:-1]):
        h = conv.lin(x)
        if len(model.norms):
            x = F.relu(model.norms[i](_conv_bias(adj, h, conv.bias)))
        else:
            x = _conv_bias_relu(adj, h, conv.bias)
    last = model.convs[-1]
    return F.log_softmax(_conv_bias(adj, last.lin(x), last.bias), dim=-1)
