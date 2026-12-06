"""A transformer encoder whose self-attention follows a sparse pattern, on Scorch.

Two published patterns decide which keys each query attends to:

* Longformer (Beltagy et al., 2020): a sliding window of ``window`` keys centered on
  the query (``window // 2`` on each side), plus global tokens that attend to every
  position and that every position attends to. For classification the global token
  is the CLS token at position 0.
* BigBird (Zaheer et al., 2020), the variant with global tokens taken from the
  sequence: positions are grouped into blocks of ``block`` tokens; each query block
  attends to its neighbouring blocks (3 blocks wide), to the first and the last block
  (global blocks, whose queries also attend to everything) and to 3 blocks chosen at
  random.

The pattern of a sequence is the CSR structure of an ``(n, n)`` boolean matrix: row
``i`` lists the keys query ``i`` attends to. ``scorch.sparse_attention`` computes the
attention of every head over that structure in one native kernel, forward and
backward; nothing of size ``n * n`` is ever stored.

A batch is packed rather than padded: the sequences are concatenated into one of
``sum(lengths)`` tokens, and the mask is block diagonal, so no query attends across
sequences and no work is spent on padding (``pack_patterns``).

The encoder is the one of the Long Range Arena benchmark (Tay et al., 2021): token
embedding, a learned CLS vector, fixed sinusoidal positions, pre-LayerNorm blocks with
GELU feed-forward layers, a final LayerNorm, and a classifier on the CLS position.
This module imports only PyTorch, NumPy and Scorch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

import scorch

Pattern = Tuple[torch.Tensor, torch.Tensor]  # (crow_indices, col_indices), int32


# ---------------------------------------------------------------------------
# Attention patterns
# ---------------------------------------------------------------------------


def _from_segments(
    n: int, seg_start: torch.Tensor, seg_len: torch.Tensor, segs_per_row: torch.Tensor
) -> Pattern:
    """CSR structure whose row ``i`` is the concatenation of its segments, each the
    columns ``start, start + 1, ..., start + len - 1``. Segments are listed row by row
    and, within a row, in increasing column order without overlap, so the columns of
    every row come out sorted."""
    row_nnz = torch.zeros(n, dtype=torch.long)
    row_of_seg = torch.repeat_interleave(torch.arange(n), segs_per_row)
    row_nnz.index_add_(0, row_of_seg, seg_len)
    crow = torch.zeros(n + 1, dtype=torch.long)
    crow[1:] = torch.cumsum(row_nnz, 0)
    total = int(crow[-1])
    # Column of entry e of segment s: start_s + (e - first entry of s).
    seg_first = torch.cumsum(seg_len, 0) - seg_len
    col = torch.arange(total, dtype=torch.long) + torch.repeat_interleave(
        seg_start - seg_first, seg_len
    )
    return crow.to(torch.int32), col.to(torch.int32)


def longformer_pattern(n: int, window: int = 512, num_global: int = 1) -> Pattern:
    """Longformer's pattern for a sequence of ``n`` tokens: query ``i`` attends to
    keys ``i - window // 2`` to ``i + window // 2`` and to the first ``num_global``
    tokens, which attend to every key."""
    half = window // 2
    i = torch.arange(n)
    lo = (i - half).clamp(min=0)
    hi = (i + half).clamp(max=n - 1)
    # Segment A: the global columns left of the window; segment B: the window.
    a_len = torch.minimum(torch.full_like(lo, num_global), lo)
    b_start, b_len = lo, hi - lo + 1
    is_global = i < num_global
    a_len = torch.where(is_global, torch.full_like(lo, n), a_len)
    b_len = torch.where(is_global, torch.zeros_like(b_len), b_len)
    # A row i >= num_global has i + half >= num_global, so segment A and the window
    # together hold every global column.
    start = torch.stack([torch.zeros_like(lo), b_start], 1).reshape(-1)
    length = torch.stack([a_len, b_len], 1).reshape(-1)
    return _from_segments(n, start, length, torch.full((n,), 2, dtype=torch.long))


def bigbird_pattern(
    n: int,
    block: int = 64,
    num_random: int = 3,
    seed: int = 0,
) -> Pattern:
    """BigBird's pattern for ``n`` tokens with blocks of ``block`` tokens: each query
    block attends to the blocks ``b - 1``, ``b``, ``b + 1``, to the first and last
    blocks, and to ``num_random`` other blocks drawn with ``seed``; the first and last
    blocks attend to every block."""
    nb = max(1, math.ceil(n / block))
    rng = np.random.default_rng(seed)
    key_blocks: List[np.ndarray] = []
    for b in range(nb):
        if b == 0 or b == nb - 1:
            key_blocks.append(np.arange(nb))
            continue
        fixed = {b - 1, b, b + 1, 0, nb - 1}
        others = np.array([c for c in range(nb) if c not in fixed], dtype=np.int64)
        pick = rng.choice(others, size=min(num_random, len(others)), replace=False)
        key_blocks.append(np.array(sorted(fixed | set(pick.tolist())), dtype=np.int64))
    starts, lens, counts = [], [], []
    for b, keys in enumerate(key_blocks):
        rows = min(block, n - b * block)
        seg_start = keys * block
        seg_len = np.minimum(block, n - seg_start)
        starts.append(np.tile(seg_start, rows))
        lens.append(np.tile(seg_len, rows))
        counts.append(np.full(rows, len(keys)))
    return _from_segments(
        n,
        torch.from_numpy(np.concatenate(starts)),
        torch.from_numpy(np.concatenate(lens)),
        torch.from_numpy(np.concatenate(counts)),
    )


def pattern(kind: str, n: int, seed: int = 0, **kw) -> Pattern:
    if kind == "longformer":
        return longformer_pattern(n, **kw)
    if kind == "bigbird":
        return bigbird_pattern(n, seed=seed, **kw)
    raise ValueError(f"unknown attention pattern {kind!r}")


def pack_patterns(patterns: Sequence[Pattern]) -> Pattern:
    """The block-diagonal pattern of sequences packed one after another."""
    crows, cols, row_off, nnz_off = [], [], 0, 0
    for i, (crow, col) in enumerate(patterns):
        crows.append(crow[(1 if i else 0) :].long() + nnz_off)
        cols.append(col.long() + row_off)
        row_off += crow.numel() - 1
        nnz_off += int(crow[-1])
    return torch.cat(crows).to(torch.int32), torch.cat(cols).to(torch.int32)


def density(p: Pattern) -> float:
    """Fraction of the ``n * n`` score matrix the pattern keeps."""
    n = p[0].numel() - 1
    return p[1].numel() / float(n * n)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """Encoder sizes and attention pattern."""

    width: int
    num_layers: int
    num_heads: int
    mlp_dim: int
    max_len: int
    dropout: float = 0.1
    # Longformer's window width, and BigBird's block size and random blocks per row.
    window: int = 512
    block: int = 64
    num_random: int = 3
    source: str = ""

    @property
    def head_dim(self) -> int:
        return self.width // self.num_heads


CONFIGS: Dict[str, Config] = {
    # Long Range Arena, text task (base_tc_config.py), at the 4K length of the paper.
    "lra-text": Config(256, 4, 4, 1024, 4096, source="Long Range Arena, text task"),
    # Longformer-base and BigBird-base share RoBERTa-base's sizes.
    "base": Config(768, 12, 12, 3072, 4096, source="Longformer-base / BigBird-base"),
}


def sinusoidal_positions(n: int, width: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    div = torch.exp(
        torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(1e4) / width)
    )
    pe = torch.zeros(n, width)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class SparseSelfAttention(nn.Module):
    """Multi-head self-attention over a sparse pattern, on packed tokens ``(N, width)``.

    ``attend`` maps ``(crow, col, q, k, v, scale)``, with ``q``, ``k``, ``v`` of shape
    ``(N, heads, head_dim)``, to the attention output; ``scorch.sparse_attention`` by
    default."""

    def __init__(self, width: int, num_heads: int, attend=None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.attend = attend or scorch.sparse_attention
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.xavier_uniform_(self.out.weight)

    def forward(self, x: torch.Tensor, mask: Pattern) -> torch.Tensor:
        n, width = x.shape
        q, k, v = self.qkv(x).view(n, 3, self.num_heads, -1).unbind(1)
        scale = 1.0 / math.sqrt(q.shape[-1])
        out = self.attend(mask[0], mask[1], q, k, v, scale)
        return self.out(out.reshape(n, width))


class EncoderBlock(nn.Module):
    def __init__(self, cfg: Config, attend=None) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = SparseSelfAttention(cfg.width, cfg.num_heads, attend)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.width, cfg.mlp_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mlp_dim, cfg.width),
            nn.Dropout(cfg.dropout),
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, mask: Pattern) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), mask))
        return x + self.mlp(self.norm2(x))


class SparseAttentionClassifier(nn.Module):
    """The Long Range Arena encoder with sparse attention, for sequence
    classification.

    ``forward(tokens, lengths)`` takes the packed token ids of a batch (``tokens``,
    shape ``(sum(lengths),)``) and the length of each sequence, prepends the CLS
    vector to each, and returns the class logits ``(batch, num_classes)``.
    Longformer uses one pattern for every layer; BigBird draws its random blocks
    with the layer index as seed, as the Long Range Arena code does."""

    def __init__(
        self,
        cfg: Config,
        kind: str,
        vocab_size: int = 257,
        num_classes: int = 2,
        attend=None,
    ) -> None:
        super().__init__()
        self.cfg, self.kind = cfg, kind
        self.embed = nn.Embedding(vocab_size, cfg.width)
        nn.init.normal_(self.embed.weight, std=1.0)
        self.cls = nn.Parameter(torch.zeros(cfg.width))
        self.register_buffer(
            "positions",
            sinusoidal_positions(cfg.max_len + 1, cfg.width),
            persistent=False,
        )
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            EncoderBlock(cfg, attend) for _ in range(cfg.num_layers)
        )
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Sequential(
            nn.Linear(cfg.width, cfg.mlp_dim),
            nn.ReLU(),
            nn.Linear(cfg.mlp_dim, num_classes),
        )

    def masks(self, lengths: Sequence[int]) -> List[Pattern]:
        """One packed pattern per layer (Longformer: the same one for all)."""
        cfg = self.cfg
        if self.kind == "longformer":
            p = pack_patterns([longformer_pattern(n, cfg.window) for n in lengths])
            return [p] * cfg.num_layers
        return [
            pack_patterns(
                [
                    bigbird_pattern(n, cfg.block, cfg.num_random, seed=layer)
                    for n in lengths
                ]
            )
            for layer in range(cfg.num_layers)
        ]

    def forward(self, tokens: torch.Tensor, lengths: Sequence[int]) -> torch.Tensor:
        seq = [n + 1 for n in lengths]  # each sequence gains its CLS position
        total = sum(seq)
        starts = torch.tensor([0] + seq[:-1]).cumsum(0)
        is_cls = torch.zeros(total, dtype=torch.bool)
        is_cls[starts] = True
        emb = self.embed(tokens)
        x = (
            emb.new_zeros(total, self.cfg.width)
            .index_copy(0, torch.nonzero(~is_cls).squeeze(1), emb)
            .index_copy(0, starts, self.cls.expand(len(seq), -1).to(emb.dtype))
        )
        pos = torch.cat([torch.arange(n) for n in seq])
        x = self.dropout(x + self.positions[pos])
        for block, mask in zip(self.blocks, self.masks(seq)):
            x = block(x, mask)
        return self.head(self.norm(x)[starts])


def lra_learning_rate(step: int, base: float = 0.05, warmup: int = 8000) -> float:
    """Long Range Arena's schedule ``constant * linear_warmup * rsqrt_decay``."""
    return base * min(1.0, step / warmup) / math.sqrt(max(step, warmup))
