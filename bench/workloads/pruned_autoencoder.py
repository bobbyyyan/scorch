#!/usr/bin/env python3
"""Pruned-autoencoder inference time: Scorch against PyTorch and PyG.

The models are the image autoencoders of ``examples/pruned_autoencoder``, pruned by
gradual magnitude pruning with fine-tuning to each sparsity from 50% to 99% (every
layer at that sparsity), on MNIST (784 inputs), SVHN (3,072) and STL-10 (27,648).
The checkpoints come from ``examples/pruned_autoencoder/train.py``; run it once per
dataset first. Each cell times the forward pass of the four layers on a batch of test
images, and reports the model's test reconstruction error with it.

Arms (same pruned weights; they differ only in how a layer is computed):

``pytorch``         ``F.linear`` with the pruned weights stored dense, zeros included
                    (the baseline every speedup is computed against)
``torch_sparse``    ``torch.sparse.mm(W, h.T).T`` with ``W`` a CSR tensor, then the
                    bias and the activation
``pyg``             ``torch_sparse.matmul`` with ``W`` a ``SparseTensor`` (PyG)
``scorch_dropin``   ``scorch.matmul(W, h.T).T``, what ``torch.matmul`` runs under
                    ``import scorch as torch``, then the bias and the activation
``scorch_fused``    ``scorch.sparse_linear_fm`` per layer: product, bias and activation
                    in one kernel, activations kept feature by feature
                    (``SparseAutoencoder`` in the example)

Every arm's output is checked against a float64 forward pass before it is timed.

    python bench/workloads/pruned_autoencoder.py
    python bench/workloads/pruned_autoencoder.py --datasets mnist --batches 256
    python bench/workloads/pruned_autoencoder.py --smoke   # tiny model, no download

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/
import harness  # noqa: E402
from harness import Arm, Cell, Unsupported  # noqa: E402

model_mod = harness.load_example("pruned_autoencoder", "model")
data_mod = harness.load_example("pruned_autoencoder", "data")
Autoencoder, CONFIGS, SPARSITIES = (
    model_mod.Autoencoder,
    model_mod.CONFIGS,
    model_mod.SPARSITIES,
)
ACT = {"relu": torch.relu, "sigmoid": torch.sigmoid}
BATCHES = [1, 64, 1024]


def checkpoint(root: Path, dataset: str, sparsity: float) -> Path:
    return root / "pruned_autoencoder" / dataset / f"sparsity_{sparsity:.2f}.pt"


_SMOKE: Dict[float, Dict[str, Any]] = {}


def _smoke_models() -> Dict[float, Dict[str, Any]]:
    """A tiny autoencoder on random data, pruned to 50% and 90%."""
    if not _SMOKE:
        torch.manual_seed(0)
        data = torch.rand(512, 96)
        model = Autoencoder(96, (64, 32))
        batches = data_mod.batches(data, 64, 0)
        model_mod.train_dense(model, batches, 1, 1e-3)
        previous = 0.0
        for s in (0.5, 0.9):
            model_mod.prune_gradually(
                model, batches, 8, previous, s, 1, 0, 1e-3, prune_every=2
            )
            _SMOKE[s] = {
                "state_dict": {k: v.clone() for k, v in model.state_dict().items()},
                "test_mse": model_mod.reconstruction_mse(model, data),
                "data": data,
                "hidden": (64, 32),
            }
            previous = s
    return _SMOKE


def load_inputs(
    dataset: str, sparsity: float, batch: int, root: Path
) -> Dict[str, Any]:
    if dataset == "smoke":
        ck = _smoke_models()[sparsity]
        model = Autoencoder(96, ck["hidden"])
        x = ck["data"][:batch]
    else:
        ck = torch.load(checkpoint(root, dataset, sparsity))
        cfg = CONFIGS[dataset]
        model = Autoencoder(cfg.input_dim, cfg.hidden)
        _, test = data_mod.load_images(dataset, root)
        x = test[:batch].contiguous()
    model.load_state_dict(ck["state_dict"])
    model.eval().requires_grad_(False)
    return {"model": model, "x": x}


def prepare(kind: str, inputs: Dict[str, Any]):
    model, x = inputs["model"], inputs["x"]
    layers = list(model.layers())
    acts = [ACT[a] for a in model_mod.ACTIVATIONS]
    if kind == "pytorch":
        return lambda: model(x)
    if kind == "scorch_fused":
        return partial(model_mod.SparseAutoencoder(model), x)
    weights = [layer.weight.to_sparse_csr() for layer in layers]
    biases = [layer.bias for layer in layers]
    if kind == "torch_sparse":
        product = torch.sparse.mm
    elif kind == "pyg":
        try:
            from torch_sparse import SparseTensor
            from torch_sparse import matmul as ts_matmul
        except ImportError as exc:
            raise Unsupported("torch_sparse is not installed") from exc
        weights = [
            SparseTensor(
                rowptr=w.crow_indices(),
                col=w.col_indices(),
                value=w.values(),
                sparse_sizes=tuple(w.shape),
            )
            for w in weights
        ]
        product = ts_matmul
    else:
        import scorch

        product = scorch.matmul

    def forward() -> torch.Tensor:
        h = x
        for w, b, act in zip(weights, biases, acts):
            h = act(product(w, h.T).T + b)
        return h

    return forward


def reference(inputs: Dict[str, Any]) -> torch.Tensor:
    model, h = inputs["model"], inputs["x"].double()
    for layer, act in zip(model.layers(), model_mod.ACTIVATIONS):
        h = ACT[act](F.linear(h, layer.weight.double(), layer.bias.double()))
    return h


def cells(
    datasets: List[str],
    sparsities: List[float],
    batches: List[int],
    root: Path,
    mse: Dict[Any, float],
) -> Iterator[Cell]:
    for dataset in datasets:
        hidden = (64, 32) if dataset == "smoke" else CONFIGS[dataset].hidden
        for s in sparsities:
            for batch in batches:
                arms = [
                    Arm(
                        "pytorch",
                        "PyTorch (dense)",
                        partial(prepare, "pytorch"),
                        baseline=True,
                    ),
                    Arm(
                        "torch_sparse",
                        "PyTorch sparse.mm",
                        partial(prepare, "torch_sparse"),
                    ),
                    Arm("pyg", "PyG", partial(prepare, "pyg")),
                    Arm(
                        "scorch_dropin",
                        "Scorch (drop-in)",
                        partial(prepare, "scorch_dropin"),
                    ),
                    Arm(
                        "scorch_fused",
                        "Scorch (fused)",
                        partial(prepare, "scorch_fused"),
                    ),
                ]
                yield Cell(
                    workload="pruned_autoencoder",
                    params={
                        "phase": "inference",
                        "dataset": dataset,
                        "config": f"{hidden[0]}x{hidden[1]}",
                        "batch": batch,
                        "sparsity": s,
                        "test_mse": f"{mse[(dataset, s)]:.5f}",
                    },
                    arms=arms,
                    load=partial(load_inputs, dataset, s, batch, root),
                    reference=reference,
                    aa_of="scorch_fused",
                )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(data_mod.DATASETS),
        choices=list(data_mod.DATASETS),
    )
    parser.add_argument("--sparsities", nargs="+", type=float, default=list(SPARSITIES))
    parser.add_argument("--batches", nargs="+", type=int, default=BATCHES)
    harness.add_arguments(parser)
    args = parser.parse_args(argv)
    opts = harness.options(args, "pruned_autoencoder", __file__, argv)
    root = harness.data_dir(args.data_dir)
    if args.smoke:
        datasets, sparsities, batches = ["smoke"], [0.5, 0.9], [1, 16]
        mse = {("smoke", s): m["test_mse"] for s, m in _smoke_models().items()}
    else:
        datasets, sparsities, batches = args.datasets, args.sparsities, args.batches
        missing = [
            str(checkpoint(root, d, s))
            for d in datasets
            for s in sparsities
            if not checkpoint(root, d, s).exists()
        ]
        if missing:
            print(
                "missing checkpoints; run examples/pruned_autoencoder/train.py "
                "--dataset <name> first:\n  " + "\n  ".join(missing),
                file=sys.stderr,
            )
            return 2
        mse = {
            (d, s): float(torch.load(checkpoint(root, d, s))["test_mse"])
            for d in datasets
            for s in sparsities
        }
    return harness.run(lambda: cells(datasets, sparsities, batches, root, mse), opts)


if __name__ == "__main__":
    sys.exit(main())
