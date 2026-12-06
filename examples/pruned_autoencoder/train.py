"""Train an image autoencoder, prune it gradually, and run the pruned model on Scorch.

    python train.py --dataset mnist
    python train.py --dataset stl10 --threads 8

Trains the dense model, then prunes it to each sparsity of ``model.SPARSITIES`` in
turn, each starting from the previous one: the sparsity rises along Zhu and Gupta's
cubic schedule over two epochs, then the model is fine-tuned for two epochs with the
mask fixed. Every model is saved to ``<data dir>/pruned_autoencoder/<dataset>/``, the
dense one as ``dense.pt`` and the others as ``sparsity_<s>.pt``, with its test
reconstruction error, and ``bench/workloads/pruned_autoencoder.py`` times them. At the
end the script runs every pruned model with Scorch, checks its output against PyTorch
and prints a table of test error and time per batch.
"""

from __future__ import annotations

import argparse
import statistics
import time
import warnings
from pathlib import Path

import torch

import scorch
from data import DATASETS, batches, default_root, load_images
from model import (
    CONFIGS,
    SPARSITIES,
    Autoencoder,
    SparseAutoencoder,
    prune_gradually,
    reconstruction_mse,
    sparsity_of,
    train_dense,
)

# Every product here uses CSR tensors; PyTorch warns once that they are in beta.
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")


def median_time(fn, repeats: int = 20) -> float:
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=DATASETS, default="mnist")
    parser.add_argument(
        "--data-dir", help="default: $SCORCH_DATA_DIR or ~/.cache/scorch/data"
    )
    parser.add_argument("--threads", type=int, help="CPU threads (default: PyTorch's)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        scorch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    root = Path(args.data_dir) if args.data_dir else default_root()
    out = root / "pruned_autoencoder" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    cfg = CONFIGS[args.dataset]
    train, test = load_images(args.dataset, root)
    print(
        f"{args.dataset}: {train.shape[0]:,} training and {test.shape[0]:,} test "
        f"images of {train.shape[1]:,} values; layers {cfg.input_dim} -> "
        f"{cfg.hidden[0]} -> {cfg.hidden[1]} -> {cfg.hidden[0]} -> {cfg.input_dim}"
    )

    model = Autoencoder(cfg.input_dim, cfg.hidden)
    data = batches(train, cfg.batch_size, args.seed)
    steps = -(-train.shape[0] // cfg.batch_size)
    t0 = time.perf_counter()
    loss = train_dense(model, data, cfg.dense_epochs, cfg.lr)
    mse = reconstruction_mse(model, test)
    print(
        f"dense: {cfg.dense_epochs} epochs in {time.perf_counter() - t0:.0f} s, "
        f"training loss {loss:.5f}, test MSE {mse:.5f}"
    )
    torch.save(
        {"state_dict": model.state_dict(), "sparsity": 0.0, "test_mse": mse},
        out / "dense.pt",
    )

    rows = [(0.0, mse)]
    previous = 0.0
    for target in SPARSITIES:
        t0 = time.perf_counter()
        prune_gradually(
            model,
            data,
            steps,
            previous,
            target,
            cfg.ramp_epochs,
            cfg.finetune_epochs,
            cfg.lr,
        )
        mse = reconstruction_mse(model, test)
        layer_sparsity = sparsity_of(model)
        print(
            f"sparsity {target:.2f}: test MSE {mse:.5f} "
            f"({time.perf_counter() - t0:.0f} s; per layer "
            + ", ".join(f"{k} {v:.3f}" for k, v in layer_sparsity.items())
            + ")"
        )
        torch.save(
            {"state_dict": model.state_dict(), "sparsity": target, "test_mse": mse},
            out / f"sparsity_{target:.2f}.pt",
        )
        rows.append((target, mse))
        previous = target

    print("\nsparsity  test MSE  PyTorch dense  Scorch sparse  (ms per batch of 256)")
    x = test[:256]
    for target, mse in rows[1:]:
        state = torch.load(out / f"sparsity_{target:.2f}.pt")["state_dict"]
        dense = Autoencoder(cfg.input_dim, cfg.hidden)
        dense.load_state_dict(state)
        dense.eval()
        sparse = SparseAutoencoder(dense)
        with torch.no_grad():
            torch.testing.assert_close(sparse(x), dense(x), atol=1e-4, rtol=1e-4)
            t_dense = median_time(lambda: dense(x))
        t_sparse = median_time(lambda: sparse(x))
        print(
            f"{target:8.2f}  {mse:8.5f}  {t_dense * 1e3:13.2f}  {t_sparse * 1e3:13.2f}"
        )


if __name__ == "__main__":
    main()
