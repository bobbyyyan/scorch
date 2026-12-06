"""bench/workloads/pruned_autoencoder.py --smoke: every arm agrees with the reference."""

from __future__ import annotations

import csv

from workload_support import bench_module


def test_smoke_run(tmp_path):
    pae = bench_module("pruned_autoencoder")
    status = pae.main(["--smoke", "--out", str(tmp_path)])
    with open(tmp_path / "results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [
        (r["arm"], r["status"], r["detail"])
        for r in rows
        if r["status"] not in ("ok", "unsupported")
    ]
    assert status == 0, bad
    ok = {r["arm"] for r in rows if r["status"] == "ok"}
    assert {"pytorch", "torch_sparse", "scorch_dropin", "scorch_fused"} <= ok
    assert all("test_mse" in r["extra"] for r in rows)


def test_missing_checkpoints_stop_the_run(tmp_path, capsys):
    pae = bench_module("pruned_autoencoder")
    status = pae.main(
        [
            "--datasets",
            "mnist",
            "--data-dir",
            str(tmp_path / "empty"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert status == 2
    assert "train.py" in capsys.readouterr().err
