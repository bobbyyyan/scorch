#!/usr/bin/env python3
"""Summarize workload benchmark results: tables and speedup figures.

    python bench/report.py bench/results/gcn/20261206T010203Z [more dirs] \\
        --out bench/results/report

For every result directory (one run on one host) and every cell, the speedup of an
arm is the baseline arm's median time divided by the arm's, computed per pass; the
reported speedup is the geometric mean over passes. The A/A ratio of a cell is the
same quotient for the duplicated Scorch arm and its copy; the noise of a run is the
95th percentile of ``|log r|`` over its cells, printed as a percentage. A speedup
inside that band is not distinguishable from 1.

Writes ``summary.md`` and, per workload and phase, ``<workload>-<phase>.png`` and
``<workload>-<phase>-dark.png``. A group of at most 24 cells gets a table with one row
per cell and a figure with one row per cell and one marker per arm, per run. A larger
group (the kernel benchmarks: one cell per matrix) gets, per configuration and arm,
the number of cells, the geometric mean, median, quartiles and range of the speedups
and the number of cells slower than the baseline, and one figure for all runs with a
point per cell and a bar at the geometric mean.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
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
MANY = 24  # groups with more cells are summarized by their distribution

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
            for r in bad:  # listed once when every pass failed the same way
                problem = (arm, r["label"], r["status"], r["detail"])
                if problem not in entry["problems"]:
                    entry["problems"].append(problem)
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


def speedups_by_config(
    res: Dict[str, Any], keys: List[Tuple[str, ...]]
) -> Dict[str, Dict[str, Tuple[str, List[float]]]]:
    """``{config: {arm: (label, [speedup of each cell])}}`` for the arms that are
    neither the baseline nor an A/A copy."""
    out: Dict[str, Dict[str, Tuple[str, List[float]]]] = {}
    for k in keys:
        config = dict(zip(CELL, k))["config"]
        cell = res["cells"][k]
        for arm, info in cell["arms"].items():
            if arm == cell["baseline"] or arm.endswith("_aa") or "speedup" not in info:
                continue
            out.setdefault(config, {}).setdefault(arm, (info["label"], []))[1].append(
                info["speedup"]
            )
    return out


def distribution(values: List[float]) -> Dict[str, float]:
    v = sorted(values)
    q = statistics.quantiles(v, n=4, method="inclusive") if len(v) > 1 else [v[0]] * 3
    return {
        "n": len(v),
        "geomean": geomean(v),
        "q1": q[0],
        "median": q[1],
        "q3": q[2],
        "lo": v[0],
        "hi": v[-1],
        "slower": sum(x < 1.0 for x in v),
    }


def _duration(seconds: float) -> str:
    """A time in s, ms or µs with three significant digits and no exponent:
    7.14 s rather than 7.14e+03 ms."""
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6)):
        if seconds >= scale or unit == "µs":
            value = seconds / scale
            break
    digits = max(0, 2 - math.floor(math.log10(value))) if value > 0 else 0
    return f"{value:.{digits}f} {unit}"


def _problem_lines(problems: List[Tuple[str, ...]]) -> List[str]:
    if not problems:
        return []
    return (
        ["Not timed:", ""]
        + [
            f"- {c}: {lab}: {st}" + (f" ({det})" if det else "")
            for c, _, lab, st, det in problems
        ]
        + [""]
    )


def _distribution_table(
    workload: str, phase: str, res: Dict[str, Any], keys: List[Tuple[str, ...]]
) -> List[str]:
    base = next(
        (
            res["cells"][k]["arms"][res["cells"][k]["baseline"]]["label"]
            for k in keys
            if res["cells"][k]["baseline"]
        ),
        "the baseline",
    )
    lines = [
        f"### {workload}, {phase}",
        "",
        f"Speedup over {base} per cell, {len(keys)} cells.",
        "",
        "| configuration | arm | cells | geometric mean | median | quartiles "
        "| range | slower |",
        "|---|---|--:|--:|--:|--:|--:|--:|",
    ]
    for config, arms in speedups_by_config(res, keys).items():
        for _, (label, values) in arms.items():
            st = distribution(values)
            lines.append(
                f"| {config or '—'} | {label} | {st['n']} | {st['geomean']:.2f}× "
                f"| {st['median']:.2f}× | {st['q1']:.2f}–{st['q3']:.2f}× "
                f"| {st['lo']:.2f}–{st['hi']:.2f}× | {st['slower']} |"
            )
    lines.append("")
    problems = [(cell_label(k),) + p for k in keys for p in res["cells"][k]["problems"]]
    return lines + _problem_lines(problems)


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
            if len(keys) > MANY:
                lines += _distribution_table(workload, phase, res, keys)
                continue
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
                    t = _duration(info["median_s"])
                    if a != res["cells"][k]["baseline"] and "speedup" in info:
                        t += f" ({info['speedup']:.2f}×)"
                    cells.append(t)
                lines.append(f"| {cell_label(k)} | " + " | ".join(cells) + " |")
                problems += [(cell_label(k),) + p for p in res["cells"][k]["problems"]]
            lines.append("")
            lines += _problem_lines(problems)
    return "\n".join(lines) + "\n"


def plot(runs, out: Path) -> List[Path]:
    try:
        import matplotlib
    except ImportError:
        raise SystemExit(
            "report.py: the figures need matplotlib "
            "(pip install -r bench/workloads/requirements.txt); "
            "--no-figures writes the tables only"
        ) from None

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    for path, env, res in runs:
        groups: Dict[Tuple[str, str], List[Tuple[str, ...]]] = defaultdict(list)
        for key in res["cells"]:
            groups[(key[0], key[1])].append(key)
        for (workload, phase), keys in groups.items():
            if len(keys) > MANY:
                continue  # drawn for all runs together by _plot_distributions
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
    return written + _plot_distributions(runs, out, plt, matplotlib)


def _plot_distributions(runs, out: Path, plt, matplotlib) -> List[Path]:
    """One figure per large group, all runs together: per configuration, a strip of
    points (one per cell) for each run and arm, and a bar at their geometric mean."""
    groups: Dict[Tuple[str, str], List[Tuple[Dict[str, Any], Dict]]] = {}
    for _, env, res in runs:
        keys_by_group: Dict[Tuple[str, str], List[Tuple[str, ...]]] = defaultdict(list)
        for key in res["cells"]:
            keys_by_group[(key[0], key[1])].append(key)
        for group, keys in keys_by_group.items():
            if len(keys) > MANY:
                groups.setdefault(group, []).append(
                    (env, speedups_by_config(res, keys))
                )
    written = []
    for (workload, phase), entries in groups.items():
        configs = sorted(
            {c for _, by in entries for c in by}, key=lambda c: (len(c), c)
        )
        series = []  # (entry, arm, legend label)
        for i, (env, by) in enumerate(entries):
            seen: List[str] = []
            for c in configs:
                for arm, (label, _) in by.get(c, {}).items():
                    if arm not in seen:
                        seen.append(arm)
                        name = label if len(entries) == 1 else f"{label}, {env['cpu']}"
                        series.append((i, arm, name))
        for theme, t in THEMES.items():
            fig, ax = plt.subplots(figsize=(max(5.5, 1.6 * len(configs) + 3), 4))
            fig.patch.set_facecolor(t["bg"])
            ax.set_facecolor(t["bg"])
            width = 0.8 / max(1, len(series))
            jitter = random.Random(0)
            for si, (i, arm, name) in enumerate(series):
                color = ARM_STYLE[theme][si % len(ARM_STYLE[theme])]
                by = entries[i][1]
                for ci, c in enumerate(configs):
                    if arm not in by.get(c, {}):
                        continue
                    values = by[c][arm][1]
                    x0 = ci - 0.4 + width * (si + 0.5)
                    xs = [x0 + (jitter.random() - 0.5) * width * 0.7 for _ in values]
                    ax.scatter(
                        xs,
                        values,
                        s=10,
                        color=color,
                        alpha=0.6,
                        linewidths=0,
                        zorder=3,
                    )
                    ax.plot(
                        [x0 - width * 0.42, x0 + width * 0.42],
                        [geomean(values)] * 2,
                        color=t["ink"],
                        lw=1.6,
                        zorder=4,
                        solid_capstyle="butt",
                    )
                ax.scatter([], [], s=24, color=color, label=name)
            ax.axhline(1.0, color=t["ink2"], lw=1.0, ls=(0, (4, 3)), zorder=2)
            ax.set_yscale("log")
            every = [
                v
                for _, by in entries
                for c in by
                for _, vs in by[c].values()
                for v in vs
            ]
            lo, hi = min(every + [1.0]) / 1.15, max(every + [1.0]) * 1.15
            ax.set_ylim(lo, hi)
            ax.yaxis.set_major_locator(
                matplotlib.ticker.FixedLocator(
                    [
                        2.0**e
                        for e in range(
                            math.floor(math.log2(lo)), math.ceil(math.log2(hi)) + 1
                        )
                    ]
                )
            )
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks(range(len(configs)))
            ax.set_xticklabels([c or phase for c in configs], color=t["ink"])
            ax.set_xlim(-0.6, len(configs) - 0.4)
            ax.yaxis.set_major_formatter(
                matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×")
            )
            ax.tick_params(which="both", colors=t["ink2"], length=0)
            ax.grid(axis="y", color=t["grid"], lw=0.6, zorder=0)
            for side in ax.spines.values():
                side.set_visible(False)
            ax.set_ylabel("Speedup over the baseline (log scale)", color=t["ink2"])
            ax.set_title(
                f"{workload}, {phase}: a point per cell, a bar at the geometric mean",
                color=t["ink"],
                loc="left",
                fontsize=11,
            )
            leg = ax.legend(
                loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9
            )
            for txt in leg.get_texts():
                txt.set_color(t["ink"])
            fig.tight_layout()
            suffix = "" if theme == "light" else "-dark"
            target = out / f"{workload}-{phase}{suffix}.png"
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
