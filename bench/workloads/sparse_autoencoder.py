#!/usr/bin/env python3
"""TopK sparse-autoencoder inference time: Scorch against PyTorch.

The autoencoders are OpenAI's released TopK autoencoders for GPT-2 small (layer 8,
``k = 32``, 32,768 and 131,072 latents), on GPT-2 small activations, as in
``examples/sparse_autoencoder``. Phases:

``decode``    from the TopK result (values and latent indices of each token) to the
              reconstruction: the sparse latents times the decoder matrix, the bias,
              and undoing the per-token normalization
``forward``   the whole autoencoder: normalization, encoder (a dense product), TopK,
              then the decode above

Arms (same weights; they differ only in how the decoder product is computed):

``pytorch``          the latents scattered into a dense ``(tokens, latents)`` matrix
                     and ``F.linear`` with the decoder, as OpenAI's code does (the
                     baseline every speedup is computed against)
``embedding_bag``    ``F.embedding_bag(indices, W_dec, per_sample_weights=values)``,
                     PyTorch's operation for weighted sums of a few rows of a table
``torch_sparse``     ``torch.sparse.mm`` of the latents as a CSR tensor with ``W_dec``
``scorch_dropin``    ``scorch.matmul`` of the same CSR tensor with ``W_dec``, what
                     ``torch.matmul`` runs under ``import scorch as torch``

Before an arm is timed its reconstruction is checked against a float64 decode of the
same latents (the encoder and TopK run in float32 in every arm, so that all arms and
the reference decode the same latents). An arm is skipped, and recorded as such,
when its estimated memory does not fit.

    python bench/workloads/sparse_autoencoder.py
    python bench/workloads/sparse_autoencoder.py --families v5_32k --tokens 1024
    python bench/workloads/sparse_autoencoder.py --smoke   # random weights, no download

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
from harness import Arm, Cell  # noqa: E402

model_mod = harness.load_example("sparse_autoencoder", "model")
data_mod = harness.load_example("sparse_autoencoder", "data")
TopKSAE = model_mod.TopKSAE

DECODE_TOKENS = [64, 1024, 8192, 32768]
FORWARD_TOKENS = [64, 1024, 8192]


def _random_sae(n_latents: int, seed: int) -> Any:
    g = torch.Generator().manual_seed(seed)
    sae = TopKSAE(768, n_latents, 32)
    with torch.no_grad():
        for p in sae.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    return sae


def load_inputs(family: str, tokens: int, data_dir: str, seed: int, smoke: bool):
    if smoke:
        sae = _random_sae(2048, seed)
        x = torch.randn(tokens, 768, generator=torch.Generator().manual_seed(seed)) * 3
    else:
        root = harness.data_dir(data_dir)
        sae = TopKSAE.from_openai_state_dict(data_mod.load_sae_state(family, 8, root))
        x = data_mod.gpt2_activations(tokens, 8, root)
    sae.eval().requires_grad_(False)
    with torch.no_grad():
        latents, norm = sae.encode(x)
    return {
        "sae": sae,
        "x": x,
        "latents": latents,
        "norm": norm,
        "w_dense": sae.w_dec.T.contiguous(),
    }


def _decoder(kind: str, inputs: Dict[str, Any]):
    sae = inputs["sae"]
    w = sae.w_dec  # (latents, d_model)
    if kind == "pytorch":
        w_dense = inputs["w_dense"]  # (d_model, latents), nn.Linear's layout
        return lambda z: F.linear(z.to_dense(), w_dense)
    if kind == "embedding_bag":
        return lambda z: F.embedding_bag(
            z.indices, w, per_sample_weights=z.values, mode="sum"
        )
    if kind == "torch_sparse":
        # torch's sparse kernels require each row's columns sorted.
        return lambda z: torch.sparse.mm(z.to_csr(sorted_columns=True), w)
    import scorch

    return lambda z: scorch.matmul(z.to_csr(), w)


def prepare(phase: str, kind: str, inputs: Dict[str, Any]):
    sae, decode = inputs["sae"], _decoder(kind, inputs)

    def finish(z, norm):
        return (decode(z) + sae.pre_bias) * norm.std + norm.mu

    if phase == "decode":
        z, norm = inputs["latents"], inputs["norm"]
        return lambda: finish(z, norm)
    x = inputs["x"]

    def forward():
        z, norm = sae.encode(x)
        return finish(z, norm)

    return forward


def reference(inputs: Dict[str, Any], chunk: int = 4096) -> torch.Tensor:
    sae, z, norm = inputs["sae"], inputs["latents"], inputs["norm"]
    w = sae.w_dec.double()
    out = []
    for a in range(0, z.values.shape[0], chunk):
        vals = z.values[a : a + chunk].double()
        out.append((w[z.indices[a : a + chunk]] * vals[..., None]).sum(1))
    dec = torch.cat(out) + sae.pre_bias.double()
    return dec * norm.std.double() + norm.mu.double()


def _memory(kind: str, phase: str, tokens: int, n_latents: int) -> int:
    pre = 4 * tokens * n_latents if phase == "forward" else 0  # encoder output
    dense = 4 * tokens * n_latents if kind == "pytorch" else 0  # scattered latents
    return pre + dense + 16 * tokens * 768


def cells(
    families: List[str],
    phases: List[str],
    decode_tokens: List[int],
    forward_tokens: List[int],
    data_dir: str,
    seed: int,
    smoke: bool,
) -> Iterator[Cell]:
    for family in families:
        n_latents = 2048 if smoke else data_mod.FAMILIES[family]
        for phase in phases:
            for tokens in decode_tokens if phase == "decode" else forward_tokens:
                arms = [
                    Arm(
                        kind,
                        label,
                        partial(prepare, phase, kind),
                        baseline=kind == "pytorch",
                        memory_bytes=_memory(kind, phase, tokens, n_latents),
                    )
                    for kind, label in (
                        ("pytorch", "PyTorch (dense)"),
                        ("embedding_bag", "PyTorch embedding_bag"),
                        ("torch_sparse", "PyTorch sparse.mm"),
                        ("scorch_dropin", "Scorch (drop-in)"),
                    )
                ]
                yield Cell(
                    workload="sparse_autoencoder",
                    params={
                        "phase": phase,
                        "batch": tokens,
                        "config": "random, 2048 latents" if smoke else f"{family} k=32",
                    },
                    arms=arms,
                    load=partial(load_inputs, family, tokens, data_dir, seed, smoke),
                    reference=reference,
                    aa_of="scorch_dropin",
                )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--families",
        nargs="+",
        default=list(data_mod.FAMILIES),
        choices=list(data_mod.FAMILIES),
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        default=["decode", "forward"],
        choices=["decode", "forward"],
    )
    parser.add_argument(
        "--tokens",
        nargs="+",
        type=int,
        help="token counts for both phases (default: decode "
        f"{DECODE_TOKENS}, forward {FORWARD_TOKENS})",
    )
    harness.add_arguments(parser)
    args = parser.parse_args(argv)
    opts = harness.options(args, "sparse_autoencoder", __file__, argv)
    decode_tokens = args.tokens or DECODE_TOKENS
    forward_tokens = args.tokens or FORWARD_TOKENS
    families = args.families
    if args.smoke:
        decode_tokens, forward_tokens, families = [16, 200], [16, 200], ["v5_32k"]
    return harness.run(
        lambda: cells(
            families,
            args.phases,
            decode_tokens,
            forward_tokens,
            args.data_dir,
            args.seed,
            args.smoke,
        ),
        opts,
    )


if __name__ == "__main__":
    sys.exit(main())
