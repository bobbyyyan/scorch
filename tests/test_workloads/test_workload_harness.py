"""bench/workloads/harness.py: correctness comes first, and failures fail the run."""

from __future__ import annotations

import csv
import json
import math

import pytest
import torch

from workload_support import bench_module

harness = bench_module("harness")


def _rows(out):
    with open(out / "results.csv", newline="") as f:
        return list(csv.DictReader(f))


def _cell(arms, reference=lambda inputs: torch.ones(3)):
    return harness.Cell(
        workload="unit",
        params={"phase": "inference", "dataset": "toy"},
        arms=arms,
        reference=reference,
    )


def _opts(tmp_path, **kw):
    return harness.Options(
        out=tmp_path,
        passes=kw.pop("passes", 2),
        min_rounds=2,
        max_rounds=3,
        budget=0.0,
        **kw,
    )


def test_compare_accepts_within_tolerance_and_rejects_outside():
    ref = torch.tensor([1.0, -2.0, 0.0], dtype=torch.float64)
    ok, aerr, rerr, _ = harness.compare(ref.float() + 5e-4, ref)
    assert ok and aerr == pytest.approx(5e-4, rel=1e-3) and rerr <= 1.0
    ok, _, rerr, detail = harness.compare(ref.float() + 1e-2, ref)
    assert not ok and rerr > 1.0 and "max" in detail


def test_compare_checks_every_tensor_shape_and_finiteness():
    ref = {"a": torch.zeros(2), "b": torch.zeros(3)}
    assert harness.compare({"a": torch.zeros(2), "b": torch.zeros(3)}, ref)[0]
    assert not harness.compare({"a": torch.zeros(2), "b": torch.zeros(4)}, ref)[0]
    assert not harness.compare(
        {"a": torch.zeros(2), "b": torch.tensor([0.0, math.nan, 0.0])}, ref
    )[0]


def test_wrong_arm_is_not_timed_and_fails_the_run(tmp_path):
    """Negative control: an arm whose result differs from the reference."""
    arms = [
        harness.Arm("base", "Base", lambda i: (lambda: torch.ones(3)), baseline=True),
        harness.Arm("wrong", "Wrong", lambda i: (lambda: torch.ones(3) * 1.1)),
    ]
    assert harness.run([_cell(arms)], _opts(tmp_path)) == 1
    rows = {(r["arm"], r["pass"]): r for r in _rows(tmp_path)}
    assert rows[("wrong", "1")]["status"] == "wrong_result"
    assert rows[("wrong", "1")]["median_s"] == ""
    assert rows[("base", "1")]["status"] == "ok"
    assert float(rows[("base", "1")]["median_s"]) > 0


def test_errors_unsupported_and_memory_are_rows(tmp_path):
    def boom(inputs):
        raise RuntimeError("kernel missing")

    def unsupported(inputs):
        raise harness.Unsupported("needs x86")

    arms = [
        harness.Arm("base", "Base", lambda i: (lambda: torch.ones(3)), baseline=True),
        harness.Arm("boom", "Boom", boom),
        harness.Arm("nope", "Nope", unsupported),
        harness.Arm(
            "huge", "Huge", lambda i: (lambda: torch.ones(3)), memory_bytes=1 << 62
        ),
    ]
    status = harness.run([_cell(arms)], _opts(tmp_path, passes=1))
    rows = {r["arm"]: r for r in _rows(tmp_path)}
    assert status == 1
    assert (
        rows["boom"]["status"] == "error" and "kernel missing" in rows["boom"]["detail"]
    )
    assert rows["nope"]["status"] == "unsupported"
    if harness.available_memory() is not None:
        assert rows["huge"]["status"] == "skipped_memory"


def test_clean_run_exits_zero_with_aa_arm_and_environment(tmp_path):
    arms = [
        harness.Arm("base", "Base", lambda i: (lambda: torch.ones(3)), baseline=True),
        harness.Arm("fast", "Fast", lambda i: (lambda: torch.ones(3))),
    ]
    cell = harness.Cell(
        workload="unit",
        params={"phase": "inference"},
        arms=arms,
        reference=lambda i: torch.ones(3, dtype=torch.float64),
        aa_of="fast",
    )
    assert harness.run([cell], _opts(tmp_path)) == 0
    rows = _rows(tmp_path)
    assert {r["arm"] for r in rows} == {"base", "fast", "fast_aa"}
    assert {r["pass"] for r in rows} == {"1", "2"}
    assert all(int(r["rounds"]) >= 2 for r in rows)
    env = json.loads((tmp_path / "environment.json").read_text())
    for key in ("cpu", "torch_threads", "torch", "scorch", "git_commit", "end_utc"):
        assert key in env


def test_report_computes_speedups_and_noise(tmp_path):
    arms = [
        harness.Arm("base", "Base", lambda i: (lambda: torch.ones(3)), baseline=True),
        harness.Arm("fast", "Fast", lambda i: (lambda: torch.ones(3))),
    ]
    cell = harness.Cell(
        workload="unit",
        params={"phase": "inference"},
        arms=arms,
        reference=lambda i: torch.ones(3),
        aa_of="fast",
    )
    harness.run([cell], _opts(tmp_path))
    report = bench_module("report")
    assert report.main([str(tmp_path), "--no-figures"]) == 0
    text = (tmp_path / "summary.md").read_text()
    assert "### unit, inference" in text and "×" in text and "A/A" in text


def test_environment_outside_a_git_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "REPO", tmp_path)
    env = harness.environment(["x"])
    assert env["git_commit"] is None and env["git_tree_modified"] is None
    report = bench_module("report")
    assert "unknown commit" in report._commit(env)
