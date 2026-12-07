#!/usr/bin/env python3
"""Sparse-attention inference time: Scorch against PyTorch.

Times the forward pass of one encoder layer of ``examples/sparse_attention/model.py``
(pre-LayerNorm self-attention block and feed-forward block) on ``batch`` sequences of
``seq_len`` tokens, with the Longformer or BigBird pattern of that example, at two
model sizes: ``lra-text`` (width 256, 4 heads of 64) and ``base`` (width 768, 12 heads
of 64). A model runs this layer once per layer, so the time of the whole encoder is
the number of layers times this.

Arms (same weights; they differ only in how the attention is computed):

``pytorch``        ``F.scaled_dot_product_attention`` with the pattern as a boolean
                   ``(seq_len, seq_len)`` mask, all heads and sequences in one call
                   (the baseline every speedup is computed against)
``flex``           ``torch.compile(flex_attention)`` with a ``BlockMask`` built from
                   the pattern, PyTorch's API for sparse attention patterns; it
                   records ``unsupported`` where Inductor cannot compile it for the CPU
``scorch_fused``   ``scorch.sparse_attention`` over the CSR pattern, the sequences
                   packed into one block-diagonal mask
``scorch_dropin``  the same attention from Scorch's general operations, one head at a
                   time: ``scorch.einsum("ij,ik,jk->ij", ...)`` for the scores at the
                   pattern's positions, ``scorch.sparse_softmax_csr``, and
                   ``scorch.matmul`` with the values

The masks are built when an arm is prepared, not timed: in inference the pattern of a
sequence length is fixed. Before an arm is timed, the layer output is checked against
a float64 layer whose attention is computed from the pattern with PyTorch indexing
operations. The SDPA and FlexAttention arms are skipped, and recorded as such, when
their dense ``(seq_len, seq_len)`` boolean mask does not fit; on the CPU both compute
the attention with fused kernels that do not store the score matrix, so the mask is
their only allocation that grows with the square of the sequence length.

    python bench/workloads/sparse_attention.py
    python bench/workloads/sparse_attention.py --patterns longformer --sizes base \\
        --seq-lens 4096 16384 --batches 1
    python bench/workloads/sparse_attention.py --smoke

See ``bench/harness.py`` for the measurement method and the output files.
"""

from __future__ import annotations

import argparse
import math
import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterator, List

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/
import harness  # noqa: E402
from harness import Arm, Cell, Unsupported  # noqa: E402

model_mod = harness.load_example("sparse_attention", "model")
Config, CONFIGS = model_mod.Config, model_mod.CONFIGS

SEQ_LENS = [1024, 2048, 4096, 8192, 16384]
SMOKE = {"seq_lens": [200, 333], "batches": [1, 2], "sizes": ["tiny"]}
SIZES: Dict[str, Config] = {
    **CONFIGS,
    "tiny": Config(64, 1, 4, 128, 512, window=32, block=16, source="smoke test"),
}


def load_inputs(kind: str, size: str, n: int, batch: int, seed: int) -> Dict[str, Any]:
    cfg = SIZES[size]
    torch.manual_seed(seed)
    layer = model_mod.EncoderBlock(cfg).eval()
    single = model_mod.pattern(
        kind,
        n,
        seed=0,
        **({"window": cfg.window} if kind == "longformer" else {"block": cfg.block}),
    )
    return {
        "cfg": cfg,
        "n": n,
        "batch": batch,
        "x": torch.randn(batch * n, cfg.width),
        "pattern": single,
        "packed": model_mod.pack_patterns([single] * batch),
        "state": {k: v.clone() for k, v in layer.state_dict().items()},
    }


def dense_mask(pattern) -> torch.Tensor:
    crow, col = pattern[0].long(), pattern[1].long()
    n = crow.numel() - 1
    mask = torch.zeros(n, n, dtype=torch.bool)
    mask[torch.repeat_interleave(torch.arange(n), crow.diff()), col] = True
    return mask


# ---------------------------------------------------------------------------
# Attention arms: attend(crow, col, q, k, v, scale) on packed (B*n, H, D) tensors
# ---------------------------------------------------------------------------


def _sdpa_attend(mask: torch.Tensor, batch: int):
    def attend(crow, col, q, k, v, scale):
        n_all, h, d = q.shape
        shape = (batch, n_all // batch, h, d)
        q, k, v = (t.reshape(shape).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        return out.transpose(1, 2).reshape(n_all, h, d)

    return attend


def _flex_attend(mask: torch.Tensor, batch: int):
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except ImportError as exc:
        raise Unsupported(f"FlexAttention is not available: {exc}") from exc
    n = mask.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return mask[q_idx, kv_idx]

    block_mask = create_block_mask(
        mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n, device="cpu"
    )
    # TorchDynamo keeps one compiled entry per input shape, so the cells before this
    # one fill flex_attention's cache, and past torch._dynamo.config.recompile_limit
    # entries (8) it runs flex_attention uncompiled, which stores every head's whole
    # (seq_len, seq_len) score matrix. Each cell compiles from an empty cache, and
    # fullgraph=True raises instead of running uncompiled.
    torch._dynamo.reset()
    compiled = torch.compile(flex_attention, dynamic=False, fullgraph=True)

    def attend(crow, col, q, k, v, scale):
        n_all, h, d = q.shape
        shape = (batch, n_all // batch, h, d)
        q, k, v = (t.reshape(shape).transpose(1, 2) for t in (q, k, v))
        out = compiled(q, k, v, block_mask=block_mask, scale=scale)
        return out.transpose(1, 2).reshape(n_all, h, d)

    return attend


def _dropin_attend(packed):
    import scorch
    from scorch import STensor

    crow, col = packed
    n_all = crow.numel() - 1
    ones = torch.ones(col.numel())
    # The patterns are sorted CSR structures by construction.
    mask = STensor.from_csr(
        torch.sparse_csr_tensor(
            crow.long(), col.long(), ones, (n_all, n_all), check_invariants=False
        ),
        "mask",
    )

    def attend(crow_, col_, q, k, v, scale):
        out = torch.empty_like(q)
        for h in range(q.shape[1]):
            scores = scorch.einsum(
                "ij,ik,jk->ij", mask, q[:, h].contiguous(), k[:, h].contiguous()
            )
            weights = scorch.sparse_softmax_csr(crow, scores.values, scale)
            probs = STensor.from_csr(
                torch.sparse_csr_tensor(
                    crow.long(),
                    col.long(),
                    weights,
                    (n_all, n_all),
                    check_invariants=False,
                ),
                "P",
            )
            out[:, h] = scorch.matmul(probs, v[:, h].contiguous(), format="dd")
        return out

    return attend


def reference_attend(crow, col, q, k, v, scale, max_elements: int = 1 << 24):
    """float64 attention over the pattern with PyTorch indexing operations, in
    chunks of whole rows. A chunk gathers a (heads, head_dim) slice of the keys and
    values for each of its pattern entries, so a chunk takes as many entries as keep
    those buffers within ``max_elements`` elements (128 MiB by default); a row with
    more entries than that is a chunk of its own."""
    crow, col = crow.long(), col.long()
    q, k, v = q.double(), k.double(), v.double()
    n, h, d = q.shape
    chunk = max(1, max_elements // (h * d))
    out = torch.zeros(n, h, d, dtype=torch.float64)
    row = 0
    while row < n:
        end = int(torch.searchsorted(crow, crow[row] + chunk, right=True)) - 1
        end = min(max(end, row + 1), n)
        a, b = int(crow[row]), int(crow[end])
        rows = torch.repeat_interleave(
            torch.arange(row, end), crow[row : end + 1].diff()
        )
        c = col[a:b]
        s = (q[rows] * k[c]).sum(-1) * scale  # (entries, h)
        m = torch.full((end - row, h), -math.inf, dtype=torch.float64)
        m = m.scatter_reduce(0, (rows - row)[:, None].expand(-1, h), s, "amax")
        p = torch.exp(s - m[rows - row])
        denom = torch.zeros(end - row, h, dtype=torch.float64).index_add_(
            0, rows - row, p
        )
        acc = torch.zeros(end - row, h, d, dtype=torch.float64)
        acc.index_add_(0, rows - row, p[..., None] * v[c])
        out[row:end] = acc / denom[..., None].clamp(min=1e-300)
        row = end
    return out


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------


def _layer(inputs: Dict[str, Any], attend, dtype=torch.float32):
    layer = model_mod.EncoderBlock(inputs["cfg"], attend).eval()
    layer.load_state_dict(inputs["state"])
    return layer.to(dtype)


def prepare(kind: str, inputs: Dict[str, Any]):
    batch, x, packed = inputs["batch"], inputs["x"], inputs["packed"]
    if kind == "pytorch":
        attend = _sdpa_attend(dense_mask(inputs["pattern"]), batch)
    elif kind == "flex":
        attend = _flex_attend(dense_mask(inputs["pattern"]), batch)
    elif kind == "scorch_fused":
        import scorch

        attend = scorch.sparse_attention
    else:
        attend = _dropin_attend(packed)
    layer = _layer(inputs, attend)

    def forward() -> torch.Tensor:
        with torch.no_grad():
            return layer(x, packed)

    if kind == "flex":
        try:
            forward()
        except torch._dynamo.exc.FailOnRecompileLimitHit:
            raise  # a defect of this benchmark, not a platform limit
        except Exception as exc:  # Inductor's CPU support varies by platform
            raise Unsupported(
                f"compiled flex_attention: {type(exc).__name__}: "
                f"{str(exc).splitlines()[0][:200]}"
            ) from exc
    return forward


def reference(inputs: Dict[str, Any]) -> torch.Tensor:
    layer = _layer(inputs, reference_attend, torch.float64)
    with torch.no_grad():
        return layer(inputs["x"].double(), inputs["packed"])


def cells(
    patterns: List[str],
    sizes: List[str],
    seq_lens: List[int],
    batches: List[int],
    seed: int,
) -> Iterator[Cell]:
    for kind in patterns:
        for size in sizes:
            for n in seq_lens:
                for batch in batches:
                    mask_bytes = n * n  # the dense boolean mask
                    arms = [
                        Arm(
                            "pytorch",
                            "PyTorch SDPA",
                            partial(prepare, "pytorch"),
                            baseline=True,
                            memory_bytes=mask_bytes,
                        ),
                        Arm(
                            "flex",
                            "PyTorch FlexAttention",
                            partial(prepare, "flex"),
                            memory_bytes=mask_bytes,
                        ),
                        Arm(
                            "scorch_fused",
                            "Scorch (fused)",
                            partial(prepare, "scorch_fused"),
                        ),
                        Arm(
                            "scorch_dropin",
                            "Scorch (drop-in)",
                            partial(prepare, "scorch_dropin"),
                        ),
                    ]
                    yield Cell(
                        workload="sparse_attention",
                        params={
                            "phase": "inference",
                            "config": f"{kind} {size}",
                            "batch": batch,
                            "seq_len": n,
                        },
                        arms=arms,
                        load=partial(load_inputs, kind, size, n, batch, seed),
                        reference=reference,
                        aa_of="scorch_fused",
                    )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=["longformer", "bigbird"],
        choices=["longformer", "bigbird"],
    )
    parser.add_argument(
        "--sizes", nargs="+", default=["lra-text", "base"], choices=list(CONFIGS)
    )
    parser.add_argument("--seq-lens", nargs="+", type=int, default=SEQ_LENS)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    harness.add_arguments(parser)
    args = parser.parse_args(argv)
    opts = harness.options(args, "sparse_attention", __file__, argv)
    if args.smoke:
        args.seq_lens, args.batches, args.sizes = (
            SMOKE["seq_lens"],
            SMOKE["batches"],
            SMOKE["sizes"],
        )
    return harness.run(
        lambda: cells(
            args.patterns, args.sizes, args.seq_lens, args.batches, args.seed
        ),
        opts,
    )


if __name__ == "__main__":
    sys.exit(main())
