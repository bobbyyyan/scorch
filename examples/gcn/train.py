"""Train and evaluate a GCN for node classification with Scorch.

    python train.py --dataset cora
    python train.py --dataset ogbn-arxiv --threads 8

Training is full-graph: every epoch multiplies the whole normalized adjacency with the
node features, forward and backward, through ``scorch.matmul``. The model settings
for each dataset come from the paper that set them (``model.PRESETS``). The script
reports the test accuracy at the epoch with the best validation accuracy, next to the
accuracy the source reports, and the time per epoch.
"""

from __future__ import annotations

import argparse
import copy
import statistics
import time

import torch
import torch.nn.functional as F

import scorch
from data import DATASETS, load_graph, normalized_adjacency
from model import GCN, PRESETS, fused_inference

# Test accuracy each source reports for this model (mean over runs).
PUBLISHED = {
    "cora": 0.815,
    "citeseer": 0.703,
    "pubmed": 0.790,
    "ogbn-arxiv": 0.7174,
    "ogbn-products": 0.7564,
}


def accuracy(log_probs: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    return float((log_probs[mask].argmax(-1) == y[mask]).float().mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="cora", choices=DATASETS)
    parser.add_argument(
        "--data-dir",
        help="dataset directory (default: " "$SCORCH_DATA_DIR or ~/.cache/scorch/data)",
    )
    parser.add_argument("--epochs", type=int, help="default: the dataset's preset")
    parser.add_argument("--threads", type=int, help="CPU threads (default: PyTorch's)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.threads:
        scorch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    graph = load_graph(args.dataset, args.data_dir)
    adj = normalized_adjacency(graph.edge_index, graph.num_nodes)
    preset = PRESETS[args.dataset]
    epochs = args.epochs or preset.epochs
    print(
        f"{graph.name}: {graph.num_nodes:,} nodes, {adj._nnz():,} stored entries "
        f"in A_hat, {graph.num_features} features, {graph.num_classes} classes"
    )
    print(
        f"model: {preset.num_layers} layers, hidden {preset.hidden} ({preset.source})"
    )

    model = GCN.from_preset(preset, graph.num_features, graph.num_classes)
    optimizer = torch.optim.Adam(
        model.parameter_groups(
            preset.weight_decay, preset.weight_decay_first_layer_only
        ),
        lr=preset.lr,
    )

    best_val, best_state, epoch_times = -1.0, None, []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        out = model(graph.x, adj)
        loss = F.nll_loss(out[graph.train_mask], graph.y[graph.train_mask])
        loss.backward()
        optimizer.step()
        epoch_times.append(time.perf_counter() - t0)

        model.eval()
        with torch.no_grad():
            out = model(graph.x, adj)
        val = accuracy(out, graph.y, graph.val_mask)
        if val > best_val:
            best_val, best_state = val, copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            print(
                f"epoch {epoch:4d}  loss {loss.item():.4f}  val {val:.4f}  "
                f"{epoch_times[-1] * 1e3:.1f} ms/epoch"
            )

    model.load_state_dict(best_state)
    model.eval()
    fused_inference(model, graph.x, adj)  # the first call compiles the kernels
    t0 = time.perf_counter()
    out = fused_inference(model, graph.x, adj)
    infer = time.perf_counter() - t0
    test = accuracy(out, graph.y, graph.test_mask)
    steady = statistics.median(epoch_times[1:] or epoch_times)
    print(f"test accuracy {test:.4f} at best validation accuracy {best_val:.4f}")
    if args.dataset in PUBLISHED:
        print(f"published: {PUBLISHED[args.dataset]:.4f} ({preset.source})")
    print(
        f"training: {steady * 1e3:.1f} ms per epoch (median); "
        f"inference: {infer * 1e3:.1f} ms"
    )


if __name__ == "__main__":
    main()
