"""bench/workloads/gcn.py --smoke: every arm runs and agrees with the reference."""

from __future__ import annotations

import csv
import json

from workload_support import bench_module


def test_smoke_run(tmp_path):
    gcn = bench_module("gcn")
    status = gcn.main(["--smoke", "--out", str(tmp_path)])
    with open(tmp_path / "results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [
        (r["arm"], r["status"], r["detail"])
        for r in rows
        if r["status"] not in ("ok", "unsupported")
    ]
    assert status == 0, bad
    arms = {(r["phase"], r["arm"]) for r in rows if r["status"] == "ok"}
    for phase in ("inference", "training"):
        assert (phase, "pytorch") in arms and (phase, "scorch_dropin") in arms
    assert ("inference", "scorch_fused") in arms
    assert json.loads((tmp_path / "environment.json").read_text())["torch_threads"] > 0
