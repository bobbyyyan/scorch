"""Train a sparse-attention classifier on the Long Range Arena text task with Scorch.

    python train.py --pattern longformer
    python train.py --pattern bigbird --steps 2000 --eval-every 500

Every attention layer runs ``scorch.sparse_attention`` forward and backward. The
settings are those of the Long Range Arena text task (``base_tc_config.py``): the
encoder of ``model.CONFIGS["lra-text"]``, batches of 32 reviews of up to 4,096 bytes,
20,000 steps of Adam (betas 0.9 and 0.98, epsilon 1e-9, decoupled weight decay 0.1)
with the rate ``0.05 * min(1, step / 8000) / sqrt(max(step, 8000))``. The script
reports the accuracy on the whole test split at the end, next to the one the Long
Range Arena paper reports for the pattern.
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Optional

import torch
import torch.nn.functional as F

import scorch
from data import Split, batch_from, batches, load_imdb
from model import CONFIGS, SparseAttentionClassifier, lra_learning_rate

# Test accuracy on the text task, Table 1 of Tay et al. (2021).
PUBLISHED = {"longformer": 0.6285, "bigbird": 0.6402}


@torch.no_grad()
def evaluate(
    model: SparseAttentionClassifier,
    split: Split,
    max_len: int,
    batch_size: int,
    limit: Optional[int] = None,
) -> float:
    model.eval()
    # The split is sorted by label; a subset is a fixed random sample of it.
    order = torch.randperm(len(split), generator=torch.Generator().manual_seed(0))
    n = len(split) if limit is None else min(limit, len(split))
    correct = 0
    for start in range(0, n, batch_size):
        b = batch_from(split, order[start : start + batch_size].tolist(), max_len)
        correct += int((model(b.tokens, b.lengths).argmax(-1) == b.labels).sum())
    model.train()
    return correct / n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pattern", choices=["longformer", "bigbird"], default="longformer"
    )
    parser.add_argument("--config", choices=list(CONFIGS), default="lra-text")
    parser.add_argument("--max-len", type=int, help="bytes per review (default: 4096)")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=1000,
        help="steps between evaluations on 2,000 test reviews",
    )
    parser.add_argument(
        "--data-dir", help="default: $SCORCH_DATA_DIR or ~/.cache/scorch/data"
    )
    parser.add_argument("--threads", type=int, help="CPU threads (default: PyTorch's)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--test-limit",
        type=int,
        help="evaluate on this many test reviews (default: all 25,000)",
    )
    parser.add_argument("--save", help="write the trained weights to this file")
    args = parser.parse_args()

    if args.threads:
        scorch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cfg = CONFIGS[args.config]
    max_len = args.max_len or cfg.max_len
    if max_len > cfg.max_len:
        parser.error(f"--max-len is at most {cfg.max_len} for --config {args.config}")

    data = load_imdb(args.data_dir)
    model = SparseAttentionClassifier(cfg, args.pattern)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.1
    )
    print(
        f"{args.pattern}, {cfg.num_layers} layers, width {cfg.width}, "
        f"{cfg.num_heads} heads, reviews of up to {max_len} bytes, "
        f"{sum(p.numel() for p in model.parameters()):,} parameters"
    )

    gen = torch.Generator().manual_seed(args.seed)
    stream = batches(data["train"], args.batch_size, max_len, True, gen)
    step_times, losses = [], []
    for step in range(1, args.steps + 1):
        try:
            b = next(stream)
        except StopIteration:
            stream = batches(data["train"], args.batch_size, max_len, True, gen)
            b = next(stream)
        t0 = time.perf_counter()
        for group in opt.param_groups:
            group["lr"] = lra_learning_rate(step)
        loss = F.cross_entropy(model(b.tokens, b.lengths), b.labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step_times.append(time.perf_counter() - t0)
        losses.append(loss.item())
        if step % 50 == 0 or step == 1:
            print(
                f"step {step:6d}  loss {statistics.fmean(losses[-50:]):.4f}  "
                f"{step_times[-1]:.2f} s/step  ({sum(b.lengths):,} tokens)",
                flush=True,
            )
        if args.eval_every and step % args.eval_every == 0 and step < args.steps:
            acc = evaluate(model, data["test"], max_len, 64, limit=2000)
            print(
                f"step {step:6d}  accuracy on 2,000 test reviews {acc:.4f}", flush=True
            )

    acc = evaluate(model, data["test"], max_len, 64, limit=args.test_limit)
    where = f"{args.test_limit:,} test reviews" if args.test_limit else "the test split"
    print(
        f"accuracy on {where} {acc:.4f} after {args.steps} steps "
        f"(published for {args.pattern}: {PUBLISHED[args.pattern]:.4f})"
    )
    print(f"median {statistics.median(step_times):.2f} s per training step")
    if args.save:
        torch.save(model.state_dict(), args.save)


if __name__ == "__main__":
    main()
