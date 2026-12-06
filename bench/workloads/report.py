#!/usr/bin/env python3
"""Summarize workload benchmark results: tables and speedup figures.

    python bench/workloads/report.py bench/results/gcn/20261206T010203Z [more dirs] \\
        --out bench/results/report

For every result directory (one run on one host) and every cell, the speedup of an
arm is the baseline arm's median time divided by the arm's, computed per pass; the
reported speedup is the geometric mean over passes. The A/A ratio of a cell is the
same quotient for the duplicated Scorch arm and its copy; the noise of a run is the
95th percentile of ``|log r|`` over its cells, printed as a percentage. A speedup
inside that band is not distinguishable from 1.

Writes ``summary.md`` and, per workload and phase, ``<workload>-<phase>.png`` and
``<workload>-<phase>-dark.png``: one row per cell, one marker per arm, log scale.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CELL = (
    "workload",
    "phase",
    "config",
    "dataset",
    "batch",
    "seq_len",
    "sparsity",
    "extra",
)

# Colors follow the arm, in a fixed order, checked for color-vision deficiency.
ARM_STYLE = {
    "light": ["#2a78d6", "#eb6834", "#1baf7a", "#6a4ce2"],
    "dark": ["#4d94ea", "#e76624", "#1aa577", "#9887ef"],
}
MARKERS = ["o", "s", "D", "^"]
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#1d1d1f", "ink2": "#5b606a", "grid": "#e4e6ea"},
    "dark": {"bg": "#1b1c1f", "ink": "#ececef", "ink2": "#a3a7b0", "grid": "#33363c"},
}


def geomean(xs: Sequence[float]) -> float:
    return math.exp(statistics.fmean(math.log(x) for x in xs))


def read_run(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    env = json.loads((path / "environment.json").read_text())
    with open(path / "results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return env, rows


def _commit(env: Dict[str, Any]) -> str:
    commit = env.get("git_commit")
    if not commit:
        return "an unknown commit (not a git checkout)"
    return commit[:10] + (" (modified)" if env.get("git_tree_modified") else "")


def cell_label(key: Tuple[str, ...]) -> str:
    d = dict(zip(CELL, key))
    parts = [d["dataset"] or d["config"]]
    if d["dataset"] and d["config"]:
        parts.append(d["config"])
    for k in ("seq_len", "batch", "sparsity"):
        if d[k]:
            parts.append(f"{k.replace('_len', '')} {d[k]}")
    if d["extra"]:
        parts.extend(f"{k} {v}" for k, v in json.loads(d["extra"]).items())
    return ", ".join(parts)


def analyze(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    cells: Dict[Tuple[str, ...], Dict[str, Dict[int, Dict[str, str]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for r in rows:
        cells[tuple(r[k] for k in CELL)][r["arm"]][int(r["pass"])] = r
    out: Dict[str, Any] = {"cells": {}, "aa": []}
    for key, arms in cells.items():
        base = next(
            (
                a
                for a, ps in arms.items()
                if any(p["baseline"] == "1" for p in ps.values())
            ),
            None,
        )
        entry: Dict[str, Any] = {"arms": {}, "baseline": base, "problems": []}
        for arm, passes in arms.items():
            ok = {p: r for p, r in passes.items() if r["status"] == "ok"}
            bad = [r for r in passes.values() if r["status"] != "ok"]
            for r in bad:
                entry["problems"].append((arm, r["label"], r["status"], r["detail"]))
            info: Dict[str, Any] = {"label": next(iter(passes.values()))["label"]}
            if ok:
                info["median_s"] = geomean([float(r["median_s"]) for r in ok.values()])
                if base and base in arms:
                    ratios = [
                        float(arms[base][p]["median_s"]) / float(r["median_s"])
                        for p, r in ok.items()
                        if p in arms[base] and arms[base][p]["status"] == "ok"
                    ]
                    if ratios:
                        info["speedup"] = geomean(ratios)
            entry["arms"][arm] = info
        for arm in arms:
            if arm.endswith("_aa") and arm[:-3] in arms:
                pairs = [
                    float(arms[arm[:-3]][p]["median_s"]) / float(r["median_s"])
                    for p, r in arms[arm].items()
                    if r["status"] == "ok"
                    and p in arms[arm[:-3]]
                    and arms[arm[:-3]][p]["status"] == "ok"
                ]
                if pairs:
                    out["aa"].append(geomean(pairs))
        out["cells"][key] = entry
    logs = sorted(abs(math.log(a)) for a in out["aa"])
    out["noise"] = (
        math.exp(logs[max(0, math.ceil(0.95 * len(logs)) - 1)]) - 1 if logs else None
    )
    return out


def markdown(runs: List[Tuple[Path, Dict[str, Any], Dict[str, Any]]]) -> str:
    lines = ["# Workload benchmark results", ""]
    for path, env, res in runs:
        lines += [
            f"## {env['cpu']}",
            "",
            f"{env['torch_threads']} threads, PyTorch {env['torch']}, Scorch "
            f"{env['scorch']} at {_commit(env)}, "
            f"{env['start_utc']}. Results: `{path}`.",
            "",
        ]
        if res["noise"] is not None:
            lines += [
                f"A/A: 95% of cells within ±{100 * res['noise']:.1f}% "
                f"({len(res['aa'])} cells).",
                "",
            ]
        groups: Dict[Tuple[str, str], List[Tuple[str, ...]]] = defaultdict(list)
        for key in res["cells"]:
            groups[(key[0], key[1])].append(key)
        for (workload, phase), keys in groups.items():
            arm_order: List[str] = []
            for k in keys:
                for a in res["cells"][k]["arms"]:
                    if a not in arm_order and not a.endswith("_aa"):
                        arm_order.append(a)
            labels = {
                a: res["cells"][k]["arms"][a]["label"]
                for k in keys
                for a in res["cells"][k]["arms"]
                if a in arm_order
            }
            lines += [
                f"### {workload}, {phase}",
                "",
                "| cell | " + " | ".join(labels[a] for a in arm_order) + " |",
                "|---|" + "---:|" * len(arm_order),
            ]
            problems = []
            for k in keys:
                cells = []
                for a in arm_order:
                    info = res["cells"][k]["arms"].get(a, {})
                    if "median_s" not in info:
                        cells.append("—")
                        continue
                    t = f"{info['median_s'] * 1e3:.3g} ms"
                    if a != res["cells"][k]["baseline"] and "speedup" in info:
                        t += f" ({info['speedup']:.2f}×)"
                    cells.append(t)
                lines.append(f"| {cell_label(k)} | " + " | ".join(cells) + " |")
                problems += [(cell_label(k),) + p for p in res["cells"][k]["problems"]]
            lines.append("")
            if problems:
                lines += ["Not timed:", ""]
                lines += [
                    f"- {c}: {lab}: {st}" + (f" ({det})" if det else "")
                    for c, _, lab, st, det in problems
                ]
                lines.append("")
    return "\n".join(lines) + "\n"


def plot(runs, out: Path) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    for path, env, res in runs:
        groups: Dict[Tuple[str, str], List[Tuple[str, ...]]] = defaultdict(list)
        for key in res["cells"]:
            groups[(key[0], key[1])].append(key)
        for (workload, phase), keys in groups.items():
            arms: List[str] = []
            for k in keys:
                base = res["cells"][k]["baseline"]
                for a, info in res["cells"][k]["arms"].items():
                    if a != base and not a.endswith("_aa") and a not in arms:
                        arms.append(a)
            base_label = next(
                (
                    res["cells"][k]["arms"][res["cells"][k]["baseline"]]["label"]
                    for k in keys
                    if res["cells"][k]["baseline"]
                ),
                "baseline",
            )
            for theme, t in THEMES.items():
                fig, ax = plt.subplots(figsize=(8, 0.42 * len(keys) + 1.6))
                fig.patch.set_facecolor(t["bg"])
                ax.set_facecolor(t["bg"])
                ys = list(range(len(keys)))[::-1]
                if res["noise"]:
                    ax.axvspan(
                        1 / (1 + res["noise"]),
                        1 + res["noise"],
                        color=t["grid"],
                        zorder=0,
                    )
                ax.axvline(1.0, color=t["ink2"], linewidth=1, zorder=1)
                for i, a in enumerate(arms):
                    xs, yy = [], []
                    label = a
                    for y, k in zip(ys, keys):
                        info = res["cells"][k]["arms"].get(a, {})
                        label = info.get("label", label)
                        if "speedup" in info:
                            xs.append(info["speedup"])
                            yy.append(y)
                    ax.scatter(
                        xs,
                        yy,
                        s=46,
                        marker=MARKERS[i % 4],
                        color=ARM_STYLE[theme][i % 4],
                        edgecolors=t["bg"],
                        linewidths=1.5,
                        label=label,
                        zorder=3,
                    )
                ax.set_xscale("log")
                xs_all = [
                    res["cells"][k]["arms"][a]["speedup"]
                    for k in keys
                    for a in arms
                    if "speedup" in res["cells"][k]["arms"].get(a, {})
                ]
                lo = min(xs_all + [1 / (1 + (res["noise"] or 0))]) / 1.15
                hi = max(xs_all + [1 + (res["noise"] or 0)]) * 1.15
                ax.set_xlim(lo, hi)
                ticks = [
                    2.0**e
                    for e in range(
                        math.floor(math.log2(lo)), math.ceil(math.log2(hi)) + 1
                    )
                ]
                ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.set_yticks(ys)
                ax.set_yticklabels([cell_label(k) for k in keys], color=t["ink"])
                ax.tick_params(colors=t["ink2"])
                ax.xaxis.set_major_formatter(
                    matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×")
                )
                ax.grid(axis="x", color=t["grid"], linewidth=0.8, which="both")
                for s in ax.spines.values():
                    s.set_visible(False)
                ax.set_xlabel(
                    f"Speedup over {base_label} (log scale; shaded: A/A noise)",
                    color=t["ink2"],
                )
                ax.set_title(
                    f"{workload}, {phase} — {env['cpu']}, "
                    f"{env['torch_threads']} threads",
                    color=t["ink"],
                    loc="left",
                    fontsize=11,
                )
                leg = ax.legend(
                    loc="upper left",
                    bbox_to_anchor=(1.01, 1.0),
                    frameon=False,
                    fontsize=9,
                )
                for txt in leg.get_texts():
                    txt.set_color(t["ink"])
                fig.tight_layout()
                name = f"{workload}-{phase}" + ("" if theme == "light" else "-dark")
                if len(runs) > 1:
                    name = f"{path.name}-{name}"
                target = out / f"{name}.png"
                fig.savefig(target, dpi=160, facecolor=t["bg"])
                plt.close(fig)
                written.append(target)
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="result directories")
    parser.add_argument(
        "--out",
        type=Path,
        help="output directory (default: the " "first result directory)",
    )
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    out = args.out or args.runs[0]
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for path in args.runs:
        env, rows = read_run(path)
        runs.append((path, env, analyze(rows)))
    (out / "summary.md").write_text(markdown(runs))
    print(f"wrote {out / 'summary.md'}")
    if not args.no_figures:
        for p in plot(runs, out):
            print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
