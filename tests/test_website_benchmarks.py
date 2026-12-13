"""The site's benchmark figures: website/figures/benchmarks.py and their HTML in
website/build.py.

The extraction must report the speedups ``bench/report.py`` computes, compare Scorch
with the fastest other implementation of each cell, call a difference inside the A/A
band a tie, and keep host names and paths out of the file the repository holds.
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bench():
    return _load("scorch_site_benchmarks", REPO / "website" / "figures" / "benchmarks.py")


@pytest.fixture(scope="module")
def report(bench):
    return bench._report()


def _fields():
    for node in ast.parse((REPO / "bench" / "harness.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "FIELDS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("bench/harness.py has no FIELDS")


# median seconds per arm and pass, for one autoencoder decode cell
TIMES = {
    "pytorch": (1.0, 1.1),
    "embedding_bag": (0.010, 0.011),
    "torch_sparse": (0.030, 0.030),
    "scorch_dropin": (0.020, 0.022),
    "scorch_dropin_aa": (0.0201, 0.0219),
}


def _run(tmp_path: Path, times=TIMES, workload="sparse_autoencoder") -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "environment.json").write_text(json.dumps({
        "cpu": "Example CPU", "torch_threads": 8, "torch": "2.13.0+cpu", "scorch": "0.1.0",
        "git_commit": "0123456789abcdef", "git_tree_modified": False, "start_utc": "2026-12-06T00:00:00Z",
        "machine": "host-name-that-must-not-appear", "scorch_file": "/home/someone/scorch/__init__.py",
    }))
    with open(run / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_fields())
        w.writeheader()
        for arm, passes in times.items():
            for p, t in enumerate(passes):
                w.writerow({k: "" for k in _fields()} | {
                    "workload": workload, "phase": "decode", "config": "v5_32k k=32", "batch": "64",
                    "arm": arm, "label": arm, "baseline": "1" if arm == "pytorch" else "0",
                    "pass": str(p), "median_s": repr(t), "status": "ok",
                })
    return run


def test_speedups_and_comparison_match_report(bench, report, tmp_path):
    run = _run(tmp_path)
    out = bench.run_summary(run, report)
    res = report.analyze(report.read_run(run)[1])
    (key, cell), = res["cells"].items()
    c, = out["groups"][0]["cells"]
    # the output keeps 4 significant digits
    for arm in ("embedding_bag", "torch_sparse", "scorch_dropin"):
        assert c["arms"][arm]["speedup"] == pytest.approx(cell["arms"][arm]["speedup"], rel=1e-3)
    # the fastest other implementation is embedding_bag; Scorch is about 2x slower
    assert c["best"] == "embedding_bag"
    expect = math.exp((math.log(0.010) + math.log(0.011)) / 2) / math.exp((math.log(0.020) + math.log(0.022)) / 2)
    assert c["ratio"] == pytest.approx(expect, rel=1e-3)
    assert c["verdict"] == "loss"
    assert out["tallies"][0]["loss"] == 1 and out["tallies"][0]["win"] == 0
    assert out["noise"] == pytest.approx(res["noise"])
    assert [a["id"] for a in out["arms"]] == ["pytorch", "embedding_bag", "torch_sparse", "scorch_dropin"]


def test_a_difference_inside_the_aa_band_is_a_tie(bench, report, tmp_path):
    # the A/A copy differs by 5%, so a 3% difference from the fastest other is a tie
    times = dict(TIMES, embedding_bag=(0.0206, 0.0206), scorch_dropin=(0.020, 0.020), scorch_dropin_aa=(0.021, 0.021))
    c, = bench.run_summary(_run(tmp_path, times), report)["groups"][0]["cells"]
    assert c["verdict"] == "tie" and c["ratio"] == pytest.approx(1.03)


def test_no_host_name_or_path_reaches_the_output(bench, tmp_path):
    out = tmp_path / "bench-data.js"
    bench.main([str(_run(tmp_path)), "--out", str(out)])
    text = out.read_text()
    assert "host-name-that-must-not-appear" not in text
    assert "/home/" not in text and str(tmp_path) not in text
    assert "0123456789abcdef" not in text and '"commit":"01234567"' in text


def test_an_arm_without_a_display_name_stops_the_script(bench, report, tmp_path):
    with pytest.raises(SystemExit, match="no display name for arm 'new_arm'"):
        bench.run_summary(_run(tmp_path, dict(TIMES, new_arm=(0.5, 0.5))), report)


def _kernel_run(tmp_path: Path, scorch_detail: str) -> Path:
    """One SpMV cell timed, and one SpGEMM cell neither arm could run."""
    run = tmp_path / "kernels"
    run.mkdir()
    (run / "environment.json").write_text(json.dumps({"cpu": "Example CPU", "torch_threads": 8, "torch": "2.13.0"}))
    with open(run / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_fields())
        w.writeheader()
        for arm, t in (("pytorch", 1e-5), ("scorch_dropin", 2e-5), ("scorch_dropin_aa", 2e-5)):
            for p in range(2):
                base = {k: "" for k in _fields()} | {
                    "workload": "kernels", "dataset": "Group/matrix", "extra": '{"nnz": 12345}', "arm": arm,
                    "label": arm, "baseline": "1" if arm == "pytorch" else "0", "pass": str(p)}
                w.writerow(base | {"phase": "spmv", "median_s": repr(t), "status": "ok"})
                if not arm.endswith("_aa"):
                    w.writerow(base | {"phase": "spgemm", "status": "unsupported", "detail": scorch_detail})
    return run


def test_a_cell_not_timed_is_counted_by_its_reason_and_not_in_the_tallies(bench, report, tmp_path):
    out = bench.run_summary(_kernel_run(tmp_path, "SpGEMM A @ A needs a square matrix"), report)
    assert out["form"] == "scatter"
    assert out["skipped"] == [{"group": "SpGEMM, A @ A", "reason": "the matrix is not square", "n": 1}]
    spmv = next(t for t in out["tallies"] if t["title"] == "SpMV")
    assert spmv["n"] == 1 and spmv["loss"] == 1
    assert next(t for t in out["tallies"] if t["title"] == "SpGEMM, A @ A")["n"] == 0
    c = out["groups"][0]["cells"][0]
    assert (c["name"], c["detail"], c["x"]) == ("Group/matrix", "12,345 nonzeros", 12345)


def test_a_reason_without_wording_stops_the_script(bench, report, tmp_path):
    with pytest.raises(SystemExit, match="no wording for the skipped cells' reason 'out of disk'"):
        bench.run_summary(_kernel_run(tmp_path, "out of disk"), report)


FLEX_ERROR = ("compiled flex_attention: InductorError: LoweringException: NotImplementedError: "
              "torch.compile on current platform is not supported for CPU.")


def _attention_run(tmp_path: Path, flex_detail: str) -> Path:
    """Two attention cells in which FlexAttention could not run and every other arm could."""
    run = tmp_path / "attention"
    run.mkdir()
    (run / "environment.json").write_text(json.dumps({"cpu": "Example CPU", "torch_threads": 8, "torch": "2.13.0"}))
    times = {"pytorch": 1e-2, "scorch_dropin": 2e-2, "scorch_dropin_aa": 2e-2, "scorch_fused": 5e-3}
    with open(run / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_fields())
        w.writeheader()
        for seq in (1024, 4096):
            for arm in list(times) + ["flex"]:
                for p in range(2):
                    row = {k: "" for k in _fields()} | {
                        "workload": "sparse_attention", "phase": "inference", "config": "longformer lra-text",
                        "batch": "1", "seq_len": str(seq), "arm": arm, "label": arm,
                        "baseline": "1" if arm == "pytorch" else "0", "pass": str(p)}
                    if arm == "flex":
                        w.writerow(row | {"status": "unsupported", "detail": flex_detail})
                    else:
                        w.writerow(row | {"median_s": repr(times[arm]), "status": "ok"})
    return run


def test_an_implementation_that_ran_nowhere_leaves_the_figure_with_its_reason(bench, report, tmp_path):
    out = bench.run_summary(_attention_run(tmp_path, FLEX_ERROR), report)
    assert [a["id"] for a in out["arms"]] == ["pytorch", "scorch_dropin", "scorch_fused"]
    assert out["not_run"] == [{"arm": "PyTorch, FlexAttention (compiled)",
                               "reason": bench.DISPLAY["sparse_attention"]["not_run"][0][1]}]
    cells = [c for g in out["groups"] for c in g["cells"]]
    assert len(cells) == 2 and all("flex" not in c["arms"] for c in cells)
    # the comparison is with the fastest arm that ran: SDPA, which Scorch's drop-in trails 2x
    assert all(c["best"] == "pytorch" and c["verdict"] == "loss" for c in cells)
    assert out["skipped"] == []


def test_an_implementation_that_ran_nowhere_for_an_unworded_reason_stops_the_script(bench, report, tmp_path):
    with pytest.raises(SystemExit, match="no wording for flex not running reason 'segfault'"):
        bench.run_summary(_attention_run(tmp_path, "segfault"), report)


# ---- the committed data and its HTML ----

@pytest.fixture(scope="module")
def build():
    pytest.importorskip("markdown_it")
    pytest.importorskip("mdit_py_plugins")
    pytest.importorskip("pygments")
    return _load("scorch_website_build_bench", REPO / "website" / "build.py")


def test_committed_data_has_every_cell_and_no_path(build):
    runs = build.bench_runs()
    assert runs, "website/src/js/bench-data.js has no runs"
    text = (REPO / "website" / "src" / "js" / "bench-data.js").read_text()
    assert not re.search(r"/(Users|home|scratch|scr|tmp|matx)/", text)
    for r in runs:
        cells = [c for g in r["groups"] for c in g["cells"]]
        # every cell is counted once: compared with the fastest other, or not timed
        assert sum(t["n"] for t in r["tallies"]) == sum("verdict" in c for c in cells)
        assert sum(k["n"] for k in r.get("skipped", [])) == sum("verdict" not in c for c in cells)
        assert all(t["win"] + t["loss"] + t["tie"] == t["n"] for t in r["tallies"])


@pytest.mark.parametrize("design", ["A", "B"])
def test_figure_lists_every_cell_and_time(build, design):
    for r in build.bench_runs():
        html = build.bench_figure(r["workload"], design, "performance/benchmarks", machine=build.bench_machine(r))
        cells = sum(len(g["cells"]) for g in r["groups"])
        assert html.count('<th scope="row">') == cells
        assert html.count("<td data-label=") == cells * len(r["arms"])
        scatter = r.get("form") == "scatter"
        assert f'data-bench-design="{"S" if scatter else design}"' in html
        assert ('<ul class="bx-tally">' in html) == (design == "B" or scatter)
        for k in r.get("not_run", []):
            assert f'{k["arm"]} did not run on this machine: ' in html


def test_the_landing_page_keeps_long_tables_on_the_docs_page(build):
    for r in build.bench_runs():
        many = build.bench_cells(r) > build.BENCH_MANY
        scatter = r.get("form") == "scatter"
        html = build.bench_figure(r["workload"], "B", None, compact=many and not scatter, table=not many,
                                  machine=build.bench_machine(r))
        assert ("<table>" in html) == (not many)
        assert ('class="bx-chart"' in html) == (not many or scatter)
        assert ('class="bx-more"' in html) == many
        if many:
            # the landing page is at the site root: the link goes into docs/
            assert '<a href="docs/performance/benchmarks#results-with-the-current-version">' in html


def test_a_tab_per_machine_and_a_panel_with_its_runs(build, monkeypatch):
    runs = build.bench_runs()
    x86 = dict(runs[0], env=dict(runs[0]["env"], cpu="Intel(R) Core(TM) i9-14900K", threads=24))
    m5 = dict(runs[0], env=dict(runs[0]["env"], cpu="Apple M5 Max", threads=6))
    monkeypatch.setattr(build, "_BENCH", [x86, m5])
    html = build.bench_set("t", lambda m: "".join(
        build.bench_figure(r["workload"], "B", "page", machine=m) for r in build.bench_runs()
        if build.bench_machine(r) == m))
    assert html.count('role="tab"') == 2 and html.count('role="tabpanel"') == 2
    # the first machine is shown, the second hidden until its tab is chosen
    assert 'id="bxt-t-0" aria-controls="bxp-t-0" aria-selected="true"' in html
    assert 'id="bxt-t-1" aria-controls="bxp-t-1" aria-selected="false" tabindex="-1"' in html
    assert 'id="bxp-t-1" aria-labelledby="bxt-t-1" hidden>' in html
    assert "Apple M5 Max<small>6 threads</small>" in html
    second = html[html.index('id="bxp-t-1"'):]
    assert second.count('data-bench-machine="Apple M5 Max"') == 1 and "data-bench-machine=\"Intel" not in second
    # one machine: no tabs
    monkeypatch.setattr(build, "_BENCH", [x86])
    assert 'role="tab"' not in build.bench_set("t", lambda m: "x")


def test_unknown_workload_or_design_stops_the_build(build):
    with pytest.raises(SystemExit, match="no benchmark results"):
        build.bench_figure("no_such_workload", "A", "page")
    with pytest.raises(SystemExit, match="is not A or B"):
        build.bench_figure(build.bench_runs()[0]["workload"], "C", "page")
    with pytest.raises(SystemExit, match="unsupported option"):
        build.Renderer("performance/benchmarks", {}).directive("bench-results", "", "", {"colour": "red"})
