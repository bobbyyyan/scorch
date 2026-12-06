"""examples/sparse_attention: patterns, packing, and training through Scorch."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from workload_support import load_example

model_mod = load_example("sparse_attention", "model")
data_mod = load_example("sparse_attention", "data")


def _dense(p, n):
    crow, col = p[0].long(), p[1].long()
    assert crow.numel() == n + 1 and int(crow[-1]) == col.numel()
    for i in range(n):
        c = col[crow[i] : crow[i + 1]]
        assert bool((c.diff() > 0).all()), f"row {i}: columns not sorted and unique"
    m = torch.zeros(n, n, dtype=torch.bool)
    m[torch.repeat_interleave(torch.arange(n), crow.diff()), col] = True
    return m


@pytest.mark.parametrize("n", [1, 5, 63, 64, 65, 300])
@pytest.mark.parametrize("window", [4, 64])
def test_longformer_pattern_is_window_plus_global_token(n, window):
    m = _dense(model_mod.longformer_pattern(n, window), n)
    i, j = torch.arange(n)[:, None], torch.arange(n)[None, :]
    assert torch.equal(m, ((i - j).abs() <= window // 2) | (i == 0) | (j == 0))


@pytest.mark.parametrize("n", [1, 16, 63, 64, 65, 300])
def test_bigbird_pattern_blocks(n):
    block = 8
    m = _dense(model_mod.bigbird_pattern(n, block, 3, seed=1), n)
    nb = math.ceil(n / block)
    bi, bj = torch.arange(n)[:, None] // block, torch.arange(n)[None, :] // block
    fixed = (
        ((bi - bj).abs() <= 1) | (bi == 0) | (bi == nb - 1) | (bj == 0) | (bj == nb - 1)
    )
    assert bool((m | ~fixed).all())
    for b in range(1, nb - 1):
        rows = m[b * block : min(n, (b + 1) * block)]
        assert bool((rows == rows[0]).all())
        blocks = set((torch.nonzero(rows[0]).squeeze(1) // block).tolist())
        extra = blocks - {b - 1, b, b + 1, 0, nb - 1}
        assert len(extra) == min(3, nb - len({b - 1, b, b + 1, 0, nb - 1}))


def test_pack_patterns_is_block_diagonal():
    a, b = model_mod.longformer_pattern(5, 2), model_mod.bigbird_pattern(9, 4, seed=2)
    m = _dense(model_mod.pack_patterns([a, b]), 14)
    assert not m[:5, 5:].any() and not m[5:, :5].any()
    assert torch.equal(m[:5, :5], _dense(a, 5)) and torch.equal(m[5:, 5:], _dense(b, 9))


def _dense_attend(crow, col, q, k, v, scale):
    n = q.shape[0]
    mask = _dense((crow, col), n)
    s = torch.einsum("ihd,jhd->hij", q, k) * scale
    p = torch.softmax(s.masked_fill(~mask, -math.inf), -1).nan_to_num(0.0)
    return torch.einsum("hij,jhd->ihd", p, v)


TINY = model_mod.Config(32, 2, 4, 64, 128, dropout=0.0, window=8, block=8)


@pytest.mark.parametrize("kind", ["longformer", "bigbird"])
def test_logits_and_gradients_match_dense_attention(kind):
    torch.manual_seed(0)
    model = model_mod.SparseAttentionClassifier(TINY, kind, vocab_size=8)
    ref = model_mod.SparseAttentionClassifier(
        TINY, kind, vocab_size=8, attend=_dense_attend
    ).double()
    ref.load_state_dict(model.state_dict())
    lengths = [37, 5, 64]
    tokens = torch.randint(1, 8, (sum(lengths),))
    labels = torch.tensor([0, 1, 1])
    F.cross_entropy(model(tokens, lengths), labels).backward()
    out = ref(tokens, lengths)
    F.cross_entropy(out, labels).backward()
    torch.testing.assert_close(
        model(tokens, lengths).double(), out, atol=1e-4, rtol=1e-4
    )
    for (name, p), q in zip(model.named_parameters(), ref.parameters()):
        assert p.grad is not None and q.grad is not None, name
        torch.testing.assert_close(
            p.grad.double(), q.grad, atol=1e-4, rtol=1e-3, msg=lambda m: f"{name}: {m}"
        )


def test_learns_a_synthetic_task():
    torch.manual_seed(0)
    split = data_mod.synthetic_split(num=256, min_len=20, max_len=120, seed=0)
    model = model_mod.SparseAttentionClassifier(TINY, "longformer", vocab_size=5)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(0)
    for _ in range(15):
        for b in data_mod.batches(split, 32, 128, True, gen):
            loss = F.cross_entropy(model(b.tokens, b.lengths), b.labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        b = data_mod.batch_from(split, range(len(split)), 128)
        acc = float((model(b.tokens, b.lengths).argmax(-1) == b.labels).float().mean())
    assert acc > 0.85, acc


def test_bytes_are_ids_one_to_256_and_truncated():
    split = data_mod.Split(
        data=torch.tensor([0, 255, 7, 9], dtype=torch.uint8),
        offsets=torch.tensor([0, 3, 4]),
        labels=torch.tensor([1, 0]),
    )
    assert split.tokens(0, 10).tolist() == [1, 256, 8]
    assert split.tokens(0, 2).tolist() == [1, 256]
    b = data_mod.batch_from(split, [1, 0], 2)
    assert b.tokens.tolist() == [10, 1, 256] and b.lengths == [1, 2]
    assert b.labels.tolist() == [0, 1]
