"""bench/workloads/harness.py: correctness comes first, and failures fail the run."""

from __future__ import annotations

import csv
import importlib.util
import itertools
import json
import math
import os
import sys

import pytest
import torch

from workload_support import REPO, bench_module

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


def test_cell_check_replaces_the_tolerance(tmp_path):
    seen = []

    def check(result, reference):
        seen.append(float(result.sum()))
        return False, 0.0, 0.0, "checked by the cell"

    arms = [
        harness.Arm("base", "Base", lambda i: (lambda: torch.ones(3)), baseline=True)
    ]
    cell = harness.Cell(
        workload="unit",
        params={"phase": "inference"},
        arms=arms,
        reference=lambda i: torch.ones(3),
        check=check,
    )
    assert harness.run([cell], _opts(tmp_path, passes=1)) == 1
    assert seen == [3.0]
    assert _rows(tmp_path)[0]["detail"] == "checked by the cell"


def test_resume_runs_only_what_is_missing(tmp_path):
    calls = []

    def make(name):
        def prepare(inputs):
            calls.append(name)
            return lambda: torch.ones(3)

        return prepare

    def cells():
        return [
            harness.Cell(
                workload="unit",
                params={"phase": "inference", "batch": b},
                arms=[harness.Arm("base", "Base", make(f"b{b}"), baseline=True)],
                reference=lambda i: torch.ones(3),
            )
            for b in (1, 2)
        ]

    opts = _opts(tmp_path, passes=1)
    assert harness.run(cells()[:1], opts) == 0  # an interrupted run: batch 1 only
    calls.clear()
    opts = _opts(tmp_path, passes=2, resume=True)
    assert harness.run(cells, opts) == 0
    assert sorted(calls) == ["b1", "b2", "b2"]  # batch 1 pass 2, batch 2 both passes
    rows = _rows(tmp_path)
    assert sorted((r["batch"], r["pass"]) for r in rows) == [
        ("1", "1"),
        ("1", "2"),
        ("2", "1"),
        ("2", "2"),
    ]
    env = json.loads((tmp_path / "environment.json").read_text())
    assert len(env["resumed_utc"]) == 1


def test_report_summarizes_large_groups_by_distribution(tmp_path):
    cells = [
        harness.Cell(
            workload="unit",
            params={"phase": "op", "config": "k=1", "dataset": f"m{i}"},
            arms=[
                harness.Arm(
                    "base", "Base", lambda i: (lambda: torch.ones(3)), baseline=True
                ),
                harness.Arm("fast", "Fast", lambda i: (lambda: torch.ones(3))),
            ],
            reference=lambda i: torch.ones(3),
        )
        for i in range(30)
    ]
    harness.run(cells, _opts(tmp_path, passes=1))
    report = bench_module("report")
    assert report.main([str(tmp_path), "--no-figures"]) == 0
    text = (tmp_path / "summary.md").read_text()
    assert "| k=1 | Fast | 30 |" in text and "geometric mean" in text
    pytest.importorskip("matplotlib")
    assert report.main([str(tmp_path)]) == 0
    assert (tmp_path / "unit-op.png").exists() and (
        tmp_path / "unit-op-dark.png"
    ).exists()


def test_report_without_matplotlib_names_the_requirement(tmp_path, monkeypatch):
    cells = [
        harness.Cell(
            workload="unit",
            params={"phase": "op", "config": "k=1", "dataset": "m0"},
            arms=[
                harness.Arm(
                    "base", "Base", lambda i: (lambda: torch.ones(3)), baseline=True
                ),
            ],
            reference=lambda i: torch.ones(3),
        )
    ]
    harness.run(cells, _opts(tmp_path, passes=1))
    report = bench_module("report")
    monkeypatch.setitem(sys.modules, "matplotlib", None)  # import raises ImportError
    with pytest.raises(SystemExit, match="requirements.txt"):
        report.main([str(tmp_path)])
    assert (tmp_path / "summary.md").exists()


def test_report_writes_times_without_exponents():
    report = bench_module("report")
    cases = {
        31.84: "31.8 s",
        7.14: "7.14 s",
        0.235: "235 ms",
        0.0012: "1.20 ms",
        7.79e-5: "77.9 µs",
        1.2e-7: "0.120 µs",
        0.0: "0 µs",
    }
    assert {s: report._duration(s) for s in cases} == cases


# A benchmark of two cells, n=1 and n=2, each with arms "a" and "b" and an A/A arm
# of "b". Every call of prepare and reference appends "<pid> <n> <arm>" to a log;
# --kill <arm> makes that arm's prepare end its own process with SIGKILL in cell n=1.
TOY = """
import argparse
import os
import signal
import sys
from functools import partial

sys.path.insert(0, {bench!r})
import harness  # noqa: E402
import torch  # noqa: E402

LOG = {log!r}


def note(n, what):
    with open(LOG, "a") as f:
        f.write(f"{{os.getpid()}} {{n}} {{what}}\\n")


def prepare(name, kill, n, inputs):
    note(n, name)
    if name == kill and n == 1:
        os.kill(os.getpid(), signal.SIGKILL)
    return lambda: torch.ones(n)


def reference(n, inputs):
    note(n, "reference")
    return torch.ones(n, dtype=torch.float64)


def cells(kill):
    for n in (1, 2):
        arms = [
            harness.Arm("a", "A", partial(prepare, "a", kill, n), baseline=True),
            harness.Arm("b", "B", partial(prepare, "b", kill, n)),
        ]
        params = {{"phase": "inference", "config": f"n={{n}}"}}
        yield harness.Cell("toy", params, arms, partial(reference, n), aa_of="b")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--kill", default="")
    harness.add_arguments(parser)
    args = parser.parse_args(argv)
    opts = harness.options(args, "toy", __file__, argv)
    return harness.run(lambda: cells(args.kill), opts)


if __name__ == "__main__":
    sys.exit(main())
"""


def _toy(tmp_path):
    log = tmp_path / "calls.log"
    script = tmp_path / "toy.py"
    script.write_text(TOY.format(bench=str(REPO / "bench"), log=str(log)))
    spec = importlib.util.spec_from_file_location(f"toy_{tmp_path.name}", script)
    toy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(toy)

    def run(*args):
        quick = ["--min-rounds", "1", "--max-rounds", "1", "--budget", "0"]
        return toy.main(["--out", str(tmp_path / "run"), *quick, *args])

    def calls():
        return [line.split() for line in log.read_text().splitlines()]

    return run, calls


def _by_cell_and_arm(tmp_path):
    return {(r["config"], r["arm"], r["pass"]): r for r in _rows(tmp_path / "run")}


def test_each_cell_runs_in_a_process_of_its_own(tmp_path):
    run, calls = _toy(tmp_path)
    assert run("--passes", "2") == 0
    pids = {pid for pid, _, _ in calls()}
    assert len(pids) == 4 and str(os.getpid()) not in pids  # 2 cells, 2 passes
    for pid in pids:  # one cell per process
        assert len({n for p, n, _ in calls() if p == pid}) == 1
    # Each cell is checked once: its second pass reuses the first pass's checks.
    assert sorted(n for _, n, what in calls() if what == "reference") == ["1", "2"]
    rows = _by_cell_and_arm(tmp_path)
    assert {k for k, r in rows.items() if r["status"] == "ok"} == {
        (f"n={n}", arm, p) for n in (1, 2) for arm in ("a", "b", "b_aa") for p in "12"
    }


def test_a_process_ended_by_a_signal_ends_only_its_arm(tmp_path):
    run, calls = _toy(tmp_path)
    assert run("--passes", "1", "--kill", "b") == 1
    rows = _by_cell_and_arm(tmp_path)
    for arm in ("b", "b_aa"):
        r = rows[("n=1", arm, "1")]
        assert r["status"] == "error"
        assert "ended by SIGKILL while preparing the arm" in r["detail"]
    # The cell ran again in a new process for arm "a"; cell n=2 ran as usual.
    assert rows[("n=1", "a", "1")]["status"] == "ok"
    assert all(rows[("n=2", arm, "1")]["status"] == "ok" for arm in ("a", "b", "b_aa"))
    assert len({pid for pid, n, _ in calls() if n == "1"}) == 2


def test_an_out_of_memory_kill_is_recorded_as_memory(tmp_path, monkeypatch):
    run, _ = _toy(tmp_path)
    kills = itertools.count()  # every reading is higher than the one before
    monkeypatch.setattr(harness, "_oom_kills", lambda: next(kills))
    assert run("--passes", "1", "--kill", "b") == 0  # not a failure of the run
    r = _by_cell_and_arm(tmp_path)[("n=1", "b", "1")]
    assert r["status"] == "skipped_memory"
    assert "out-of-memory killer ended the cell's process" in r["detail"]


def test_in_process_runs_every_cell_in_the_harness_process(tmp_path):
    run, calls = _toy(tmp_path)
    assert run("--passes", "1", "--in-process") == 0
    assert {pid for pid, _, _ in calls()} == {str(os.getpid())}
