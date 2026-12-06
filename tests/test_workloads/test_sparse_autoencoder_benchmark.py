"""bench/workloads/sparse_autoencoder.py --smoke: every arm agrees with the reference."""

from __future__ import annotations

import csv

from workload_support import bench_module


def test_smoke_run(tmp_path):
    sae = bench_module("sparse_autoencoder")
    status = sae.main(["--smoke", "--out", str(tmp_path)])
    with open(tmp_path / "results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [
        (r["phase"], r["arm"], r["status"], r["detail"])
        for r in rows
        if r["status"] != "ok"
    ]
    assert status == 0 and not bad, bad
    arms = {(r["phase"], r["arm"]) for r in rows}
    for phase in ("decode", "forward"):
        for arm in ("pytorch", "embedding_bag", "torch_sparse", "scorch_dropin"):
            assert (phase, arm) in arms
