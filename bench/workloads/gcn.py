#!/usr/bin/env python3
"""GCN inference and training-step time: Scorch against PyTorch and PyG.

The model is the one in ``examples/gcn/model.py`` (Kipf and Welling's GCN with each
dataset's published settings), on the graphs ``examples/gcn/data.py`` loads: Cora,
CiteSeer, PubMed, ogbn-arxiv, Reddit and ogbn-products.

Arms (each starts from the same weights):

``pytorch``        the model with ``torch.sparse.mm(adj, h)`` on a CSR adjacency
                   (the baseline every speedup is computed against)
``pyg``            the model with PyTorch Geometric's ``GCNConv`` on a
                   ``SparseTensor`` adjacency, PyG's sparse-matrix path
``scorch_dropin``  the example model: ``scorch.matmul(adj, h)`` on the same CSR
                   adjacency, which is what ``torch.matmul`` runs under
                   ``import scorch as torch``
``scorch_fused``   ``model.fused_inference``: each product fused with its bias add and
                   ReLU by ``scorch.fuse`` (inference only)

Phases: ``inference`` is one forward pass over the whole graph in eval mode.
``training`` is one optimizer step: forward in training mode, loss on the training
nodes, backward, Adam step; its result is the gradients. Training cells set dropout to
0 so that every arm computes the same gradients and they can be checked; dropout is
the same PyTorch operation in every arm.

    python bench/workloads/gcn.py                       # every dataset, both phases
    python bench/workloads/gcn.py --datasets cora ogbn-arxiv --phases inference
    python bench/workloads/gcn.py --smoke               # synthetic graphs, one round

See ``bench/harness.py`` for the measurement method and the output files.
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterator, List

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/
import harness  # noqa: E402
from harness import Arm, Cell, Unsupported  # noqa: E402

model_mod = harness.load_example("gcn", "model")
data_mod = harness.load_example("gcn", "data")
GCN, PRESETS, Preset = model_mod.GCN, model_mod.PRESETS, model_mod.Preset

SMOKE_PRESETS = {
    "synthetic-2layer": Preset(16, 2, 0.5, True, False, 0.01, 5e-4, 1, "smoke test"),
    "synthetic-3layer-bn": Preset(32, 3, 0.5, False, True, 0.01, 0.0, 1, "smoke test"),
}


# ---------------------------------------------------------------------------
# Baseline layers (same parameter names as the example's GCNConv)
# ---------------------------------------------------------------------------


class TorchGCNConv(nn.Module):
    """The layer a PyTorch user writes: ``torch.sparse.mm(adj, x @ W.T) + b``."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return torch.sparse.mm(adj, self.lin(x)) + self.bias


def _pyg_conv(in_features: int, out_features: int) -> nn.Module:
    try:
        from torch_geometric.nn import GCNConv as PyGConv
    except ImportError as exc:
        raise Unsupported("torch_geometric is not installed") from exc

    # A_hat is already normalized and has its self-loops.
    return PyGConv(in_features, out_features, normalize=False, add_self_loops=False)


def build_model(kind: str, inputs: Dict[str, Any], dropout: float) -> nn.Module:
    p: Preset = inputs["preset"]
    model = GCN(
        inputs["num_features"],
        p.hidden,
        inputs["num_classes"],
        num_layers=p.num_layers,
        dropout=dropout,
        input_dropout=p.input_dropout,
        batch_norm=p.batch_norm,
    )
    if kind in ("pytorch", "pyg"):
        make = TorchGCNConv if kind == "pytorch" else _pyg_conv
        model.convs = nn.ModuleList(
            make(c.lin.in_features, c.lin.out_features) for c in model.convs
        )
    model.load_state_dict(inputs["state"])
    return model


def pyg_adjacency(adj: torch.Tensor):
    try:
        from torch_sparse import SparseTensor
    except ImportError as exc:
        raise Unsupported("torch_sparse is not installed") from exc
    # PyG's convention is the transposed adjacency; A_hat is symmetric.
    return SparseTensor(
        rowptr=adj.crow_indices(),
        col=adj.col_indices(),
        value=adj.values(),
        sparse_sizes=tuple(adj.shape),
    )


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------


def load_inputs(
    dataset: str, preset: Preset, data_dir: str, seed: int
) -> Dict[str, Any]:
    if dataset.startswith("synthetic"):
        graph = data_mod.synthetic_graph(num_nodes=3000, num_features=96, seed=seed)
    else:
        graph = data_mod.load_graph(dataset, harness.data_dir(data_dir))
    adj = data_mod.normalized_adjacency(graph.edge_index, graph.num_nodes)
    torch.manual_seed(seed)
    model = GCN.from_preset(preset, graph.num_features, graph.num_classes)
    return {
        "x": graph.x,
        "y": graph.y,
        "train_mask": graph.train_mask,
        "adj": adj,
        "num_features": graph.num_features,
        "num_classes": graph.num_classes,
        "num_nodes": graph.num_nodes,
        "preset": preset,
        "state": {k: v.clone() for k, v in model.state_dict().items()},
    }


def _inference_arm(kind: str, inputs: Dict[str, Any]):
    model = build_model(
        "scorch" if kind.startswith("scorch") else kind, inputs, dropout=0.0
    ).eval()
    x = inputs["x"]
    adj = pyg_adjacency(inputs["adj"]) if kind == "pyg" else inputs["adj"]
    if kind == "scorch_fused":
        return partial(model_mod.fused_inference, model, x, adj)

    def forward() -> torch.Tensor:
        with torch.no_grad():
            return model(x, adj)

    return forward


def _training_arm(kind: str, inputs: Dict[str, Any]):
    model = build_model(
        "scorch" if kind.startswith("scorch") else kind, inputs, dropout=0.0
    ).train()
    p: Preset = inputs["preset"]
    opt = torch.optim.Adam(
        model.parameter_groups(p.weight_decay, p.weight_decay_first_layer_only), lr=p.lr
    )
    x, y, mask = inputs["x"], inputs["y"], inputs["train_mask"]
    adj = pyg_adjacency(inputs["adj"]) if kind == "pyg" else inputs["adj"]

    def step() -> Dict[str, torch.Tensor]:
        opt.zero_grad()
        loss = F.nll_loss(model(x, adj)[mask], y[mask])
        loss.backward()
        opt.step()
        return {n: q.grad for n, q in model.named_parameters()}

    return step


def _reference(phase: str, inputs: Dict[str, Any]) -> Any:
    model = build_model("pytorch", inputs, dropout=0.0).double()
    x, adj = inputs["x"].double(), inputs["adj"].to(torch.float64)
    if phase == "inference":
        with torch.no_grad():
            return model.eval()(x, adj)
    model.train()
    mask, y = inputs["train_mask"], inputs["y"]
    F.nll_loss(model(x, adj)[mask], y[mask]).backward()
    return {n: q.grad for n, q in model.named_parameters()}


def _memory(phase: str, n: int, width: int, layers: int) -> int:
    act = 4 * n * width
    return act * (4 if phase == "inference" else 3 * layers + 6)


def cells(
    datasets: List[str],
    phases: List[str],
    data_dir: str,
    seed: int,
    sizes: Dict[str, int],
) -> Iterator[Cell]:
    for dataset in datasets:
        preset = SMOKE_PRESETS.get(dataset) or PRESETS[dataset]
        n = sizes.get(dataset, 0)
        load = partial(load_inputs, dataset, preset, data_dir, seed)
        for phase in phases:
            make = _inference_arm if phase == "inference" else _training_arm
            mem = (
                _memory(phase, n, max(preset.hidden, 128), preset.num_layers)
                if n
                else None
            )
            arms = [
                Arm(
                    "pytorch",
                    "PyTorch",
                    partial(make, "pytorch"),
                    baseline=True,
                    memory_bytes=mem,
                ),
                Arm("pyg", "PyG", partial(make, "pyg"), memory_bytes=mem),
                Arm(
                    "scorch_dropin",
                    "Scorch (drop-in)",
                    partial(make, "scorch_dropin"),
                    memory_bytes=mem,
                ),
            ]
            if phase == "inference":
                arms.append(
                    Arm(
                        "scorch_fused",
                        "Scorch (fused)",
                        partial(make, "scorch_fused"),
                        memory_bytes=mem,
                    )
                )
            yield Cell(
                workload="gcn",
                params={
                    "phase": phase,
                    "dataset": dataset,
                    "config": f"{preset.num_layers}x{preset.hidden}"
                    + ("+bn" if preset.batch_norm else ""),
                },
                arms=arms,
                load=load,
                reference=partial(_reference, phase),
                aa_of="scorch_dropin",
            )


# Node counts, for the memory estimate that skips an arm instead of exhausting memory.
NODES = {
    "cora": 2708,
    "citeseer": 3327,
    "pubmed": 19717,
    "ogbn-arxiv": 169343,
    "reddit": 232965,
    "ogbn-products": 2449029,
}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(data_mod.DATASETS),
        choices=list(data_mod.DATASETS),
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        default=["inference", "training"],
        choices=["inference", "training"],
    )
    harness.add_arguments(parser)
    args = parser.parse_args(argv)
    opts = harness.options(args, "gcn", __file__, argv)
    datasets = list(SMOKE_PRESETS) if args.smoke else args.datasets
    return harness.run(
        lambda: cells(datasets, args.phases, args.data_dir, args.seed, NODES), opts
    )


if __name__ == "__main__":
    sys.exit(main())
