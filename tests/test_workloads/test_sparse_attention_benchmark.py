"""bench/workloads/sparse_attention.py --smoke: every arm agrees with the reference."""

from __future__ import annotations

import csv

import torch

from workload_support import bench_module


def test_reference_attention_matches_dense_softmax():
    attn = bench_module("sparse_attention")
    model = attn.model_mod
    p = model.pack_patterns(
        [model.longformer_pattern(40, 6), model.bigbird_pattern(33, 8)]
    )
    n = 73
    q, k, v = (torch.randn(n, 3, 8, dtype=torch.float64) for _ in range(3))
    out = attn.reference_attend(p[0], p[1], q, k, v, 0.3, chunk=100)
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
