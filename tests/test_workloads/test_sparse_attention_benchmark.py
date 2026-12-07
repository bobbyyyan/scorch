"""bench/workloads/sparse_attention.py --smoke: every arm agrees with the reference."""

from __future__ import annotations

import csv

import pytest
import torch

from workload_support import bench_module


@pytest.mark.parametrize(
    "max_elements",
    [1, 100 * 3 * 8, 1 << 24],
    ids=["a row per chunk", "several rows per chunk", "one chunk"],
)
def test_reference_attention_matches_dense_softmax(max_elements):
    attn = bench_module("sparse_attention")
    model = attn.model_mod
    p = model.pack_patterns(
        [model.longformer_pattern(40, 6), model.bigbird_pattern(33, 8)]
    )
    n = 73
    q, k, v = (torch.randn(n, 3, 8, dtype=torch.float64) for _ in range(3))
    out = attn.reference_attend(p[0], p[1], q, k, v, 0.3, max_elements=max_elements)
    mask = attn.dense_mask(p)
    s = torch.einsum("ihd,jhd->hij", q, k) * 0.3
    ref = torch.einsum(
        "hij,jhd->ihd", torch.softmax(s.masked_fill(~mask, -1e300), -1), v
    )
    torch.testing.assert_close(out, ref)


def test_smoke_run(tmp_path):
    attn = bench_module("sparse_attention")
    status = attn.main(["--smoke", "--out", str(tmp_path)])
    with open(tmp_path / "results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [
        (r["config"], r["arm"], r["status"], r["detail"])
        for r in rows
        if r["status"] not in ("ok", "unsupported")
    ]
    assert status == 0, bad
    ok = {r["arm"] for r in rows if r["status"] == "ok"}
    assert {"pytorch", "scorch_fused", "scorch_dropin"} <= ok
    assert all(r["status"] in ("ok", "unsupported") for r in rows if r["arm"] == "flex")


def _prepare_flex_or_skip(attn, inputs):
    try:
        return attn.prepare("flex", inputs)
    except attn.Unsupported as exc:
        pytest.skip(f"FlexAttention does not compile on this platform: {exc}")


def test_flex_compiles_every_cell_past_the_recompile_limit(monkeypatch):
    # With a limit of one compiled entry, the second sequence length reaches the limit
    # unless each cell starts from an empty cache.
    attn = bench_module("sparse_attention")
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 1)
    for n in (200, 333):
        inputs = attn.load_inputs("longformer", "tiny", n, 1, 2026)
        out = _prepare_flex_or_skip(attn, inputs)()
        assert out.shape == inputs["x"].shape and torch.isfinite(out).all()


def test_flex_raises_instead_of_running_uncompiled(monkeypatch):
    attn = bench_module("sparse_attention")
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 1)
    first, second = (
        attn.load_inputs("longformer", "tiny", n, 1, 2026) for n in (200, 333)
    )
    _prepare_flex_or_skip(attn, first)
    monkeypatch.setattr(torch._dynamo, "reset", lambda: None)  # keep the first entry
    with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
        attn.prepare("flex", second)
