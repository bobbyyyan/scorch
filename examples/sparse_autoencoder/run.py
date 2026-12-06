"""Encode and decode GPT-2 small activations with a TopK sparse autoencoder on Scorch.

    python run.py
    python run.py --family v5_128k --tokens 8192

Loads one of OpenAI's TopK autoencoders for GPT-2 small (layer 8, k = 32), computes
GPT-2's activations on IMDB reviews, encodes them, decodes the latents with
``scorch.matmul`` and reports the reconstruction error and the decode time, next to
the dense decode most sparse-autoencoder code uses.
"""

from __future__ import annotations

import argparse
import statistics
import time
import warnings

import torch
import torch.nn.functional as F

import scorch
from data import FAMILIES, gpt2_activations, load_sae_state
from model import TopKSAE, normalized_mse

# Every product here uses CSR tensors; PyTorch warns once that they are in beta.
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")


def median_time(fn, repeats: int = 20) -> float:
    fn()  # the first call compiles or warms up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=list(FAMILIES), default="v5_32k")
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument(
        "--data-dir", help="default: $SCORCH_DATA_DIR or ~/.cache/scorch/data"
    )
    parser.add_argument("--threads", type=int, help="CPU threads (default: PyTorch's)")
    args = parser.parse_args()
    if args.threads:
        scorch.set_num_threads(args.threads)

    sae = TopKSAE.from_openai_state_dict(load_sae_state(args.family, 8, args.data_dir))
    x = gpt2_activations(args.tokens, 8, args.data_dir)
    z, norm = sae.encode(x)
    x_hat = sae.decode(z, norm)
    nmse = normalized_mse(x_hat, x)
    print(
        f"{args.family}: {sae.n_latents:,} latents, k = {sae.k}, "
        f"{x.shape[0]:,} tokens of GPT-2 small layer 8"
    )
    print(
        f"normalized MSE |x_hat - x|^2 / |x|^2: mean {nmse.mean():.4f}, "
        f"median {nmse.median():.4f}"
    )

    w_dense = sae.w_dec.T.contiguous()
    dense = median_time(lambda: F.linear(z.to_dense(), w_dense))
    sparse = median_time(lambda: scorch.matmul(z.to_csr(), sae.w_dec))
    print(
        f"decoder product: dense {dense * 1e3:.2f} ms, Scorch {sparse * 1e3:.2f} ms "
        f"({dense / sparse:.1f}x)"
    )


if __name__ == "__main__":
    main()
