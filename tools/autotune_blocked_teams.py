#!/usr/bin/env python
"""Per-host team tables for Scorch's block-sparse elementwise kernels.

Each of these kernels estimates its work and reads its team (the number of OpenMP threads it
starts) from a table for its operation, indexed by the power of two of that work
(``scorch_blocked_team`` in ``src/scorch/csrc/scorch_policy.h``). The work is the values the
kernel reads, plus, for the kernels that visit blocks one at a time (sum, product, sample), a
weight per block: at one value count, many small blocks take longer than a few large ones. Where the best team lies
depends on the host: on what starting a thread costs (about 0.1 us under libgomp, whose idle
workers spin; 3 to 4 us under libomp with a block time of 0, whose idle workers sleep), on
cores of two speeds, and on memory bandwidth. This tool measures it.

It times every team size, on this host, for the five operations the tables cover:

    map      S * c, S / c and -S (one table; timed as S * c)
    same     S + T and S * T of two block matrices that store the same blocks (timed as S + T)
    sum      S + T of two different patterns
    product  S * T of two different patterns
    sample   S * D for a dense D

on a grid of block matrices (sizes, block sizes, fractions of blocks stored, float32 and
float64), and fits for each operation the non-decreasing table that minimizes the summed log
ratio of the chosen team's time to the best team's time over the grid. For sum, product and
sample the table is fitted on the work that the operation's block weight counts, and the weight
is what a block costs in values on one thread: the ratio of the block and value coefficients of
a least-squares fit, by relative error, of the one-thread times to a constant plus values plus
blocks. A cell's time at a team
is the median, over passes in random order, of the mean time of its calls in a pass: a mean, not
a median, so a team that sometimes waits on a preempted thread pays for it. Teams go up to
Scorch's thread ceiling (``--max-team`` to stop lower).

Apple arm64 hosts ship no table and keep the thread rule: on an Apple M5, tables this tool fitted
lost to the rule in the operators' A/B, because a team of 4 to 6 threads ran far faster in its
long-running measuring process than in a process that had just started (scorch_policy.h).

Advisory by default: it prints the fitted tables and weights and how the shipped ones compare.
With ``--adopt`` it writes them to ``src/scorch/csrc/scorch_policy_tuned.h`` (gitignored),
keeping any other definitions there; the next ``import scorch`` compiles them in. Delete those
lines (or the file) to go back to the shipped tables; a header with only some of them does not
compile.

The measurement runs in a child process that loads the instrumented build
(``SCORCH_BUILD_TUNE_HOOKS=1``), in which ``SCORCH_TUNE_THREADS`` forces the team and each call
records the values and blocks it counted (``last_team``), so the tables are fitted on the
kernels' own work estimates.

Usage:
    python tools/autotune_blocked_teams.py [--adopt] [--quick] [--keep-json PATH]
"""

import argparse
import json
import math
import os
import pathlib
import platform
import random
import re
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
NATIVE_DIR = REPO / "src" / "scorch" / "csrc"
TUNED_H = NATIVE_DIR / "scorch_policy_tuned.h"
POLICY_H = NATIVE_DIR / "scorch_policy.h"

OPS = ("map", "same", "sum", "product", "sample")
MACRO = {op: f"SCORCH_BLOCKED_TEAMS_{op.upper()}" for op in OPS}
WEIGHT_MACRO = "SCORCH_BLOCKED_BLOCK_WORK"
# The operations whose kernels visit blocks one at a time.
BLOCK_OPS = ("sum", "product", "sample")
LOG2_MIN = 10
ENTRIES = 22


# ------------------------------------------------------------------------- fitting
def fit_table(cells, teams):
    """The non-decreasing team per power of two of work that minimizes the summed
    log(time at the chosen team / best time) over ``cells``.

    cells: [(work, {team: seconds})]; teams: the sizes every cell was timed at. Returns
    ENTRIES teams, entry e for work in [2^(LOG2_MIN + e), 2^(LOG2_MIN + e + 1)); entries
    below the first power of two with a cell take that power's team, above the last the
    last power's team."""
    teams = sorted(teams)
    by_bucket = {}
    for work, times in cells:
        e = min(max(int(math.log2(max(work, 1))) - LOG2_MIN, 0), ENTRIES - 1)
        best = min(times[k] for k in teams)
        cost = by_bucket.setdefault(e, [0.0] * len(teams))
        for i, k in enumerate(teams):
            cost[i] += math.log(times[k] / best)
    if not by_bucket:
        return [1] * ENTRIES
    buckets = sorted(by_bucket)
    # total[i]: least summed cost of the buckets so far with the last bucket's team teams[i]
    total = list(by_bucket[buckets[0]])
    choice = [[i] for i in range(len(teams))]
    for e in buckets[1:]:
        best_below, best_path = math.inf, None
        new_total, new_choice = [], []
        for i in range(len(teams)):
            if total[i] < best_below:
                best_below, best_path = total[i], choice[i]
            new_total.append(best_below + by_bucket[e][i])
            new_choice.append(best_path + [i])
        total, choice = new_total, new_choice
    path = choice[min(range(len(teams)), key=lambda i: total[i])]
    fitted = dict(zip(buckets, (teams[i] for i in path)))
    table, current = [], fitted[buckets[0]]
    for e in range(ENTRIES):
        current = fitted.get(e, current)
        table.append(current)
    return table


def weighted_cells(rows, weight):
    """[(work + weight * blocks, {team: seconds})] of measured rows of one operation."""
    return [
        (r["work"] + weight * r["blocks"], {int(k): v for k, v in r["times"].items()})
        for r in rows
    ]


def block_weight(rows):
    """What a block costs in values on one thread: c / a of the least-squares fit, by relative
    error, of the one-thread times to t0 + a * work + c * blocks; 0 when the rows cannot
    determine it (fewer than three, a singular fit, or a cost per value that is not positive).
    """
    data = [
        (float(r["work"]), float(r["blocks"]), float(r["times"]["1"]))
        for r in rows
        if "1" in r["times"] and r["times"]["1"] > 0
    ]
    if len(data) < 3:
        return 0
    # normal equations of sum(((t0 + a w + c b) - y) / y)^2: rows (1, w, b) / y against 1
    m = [[0.0] * 4 for _ in range(3)]
    for w, b, y in data:
        x = (1.0 / y, w / y, b / y)
        for i in range(3):
            for j in range(3):
                m[i][j] += x[i] * x[j]
            m[i][3] += x[i]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda i: abs(m[i][col]))
        if abs(m[pivot][col]) < 1e-300:
            return 0
        m[col], m[pivot] = m[pivot], m[col]
        for i in range(3):
            if i != col:
                f = m[i][col] / m[col][col]
                m[i] = [a - f * b for a, b in zip(m[i], m[col])]
    per_value = m[1][3] / m[1][1]
    per_block = m[2][3] / m[2][2]
    if per_value <= 0:
        return 0
    return max(0, round(per_block / per_value))


def fit_operation(op, rows, teams):
    """(weight, table) for one operation's measured rows: the block weight (block_weight for
    sum, product and sample; 0 for map and same) and the table fitted on the work it counts.
    """
    weight = block_weight(rows) if op in BLOCK_OPS else 0
    return weight, fit_table(weighted_cells(rows, weight), teams)


def team_of(table, work):
    e = min(max(int(math.log2(max(work, 1))) - LOG2_MIN, 0), ENTRIES - 1)
    return table[e]


def chosen_time(times, team):
    """The time at the largest timed team not above ``team``."""
    return times[max(k for k in times if k <= team)]


def regret(cells, table):
    """Geometric mean, cells above 1.10 and worst of time(table's team) / best time."""
    ratios = [chosen_time(t, team_of(table, w)) / min(t.values()) for w, t in cells]
    if not ratios:
        return 1.0, 0, 1.0
    gm = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    return gm, sum(r > 1.10 for r in ratios), max(ratios)


def shipped(text=None, apple_arm64=None):
    """The default tables and block weights written in scorch_policy.h for this host's branch
    (Apple arm64 or the other), as ({op: [teams]}, {op: weight}); None where the branch ships
    no table and the kernels keep the thread rule (SCORCH_BLOCKED_TEAMS_BY_RULE)."""
    text = POLICY_H.read_text() if text is None else text
    if apple_arm64 is None:
        apple_arm64 = sys.platform == "darwin" and platform.machine() == "arm64"
    start = text.index("// shipped blocked team tables")
    end = text.index("// end of shipped blocked team tables")
    block = text[start:end]
    apple, other = block.split("#else", 1)
    branch = apple if apple_arm64 else other
    if "SCORCH_BLOCKED_TEAMS_BY_RULE" in branch:
        return None
    tables = {}
    for op in OPS:
        m = re.search(r"#\s*define " + MACRO[op] + r" ([0-9, ]+)", branch)
        tables[op] = [int(x) for x in m.group(1).split(",")]
    m = re.search(r"#\s*define " + WEIGHT_MACRO + r" ([0-9, ]+)", branch)
    weights = dict(zip(OPS, (int(x) for x in m.group(1).split(","))))
    return tables, weights


def header_lines(tables, weights):
    return [f"#define {WEIGHT_MACRO} " + ", ".join(str(weights[op]) for op in OPS)] + [
        f"#define {MACRO[op]} " + ", ".join(str(k) for k in tables[op]) for op in OPS
    ]


def merge_tuned_header(existing, tables, weights, note):
    """The tuned header's text with the blocked team tables and block weights replaced: every
    other line kept."""
    keep = [
        line
        for line in (existing.splitlines() if existing else [])
        if not line.startswith("#define SCORCH_BLOCKED_TEAMS_")
        and not line.startswith(f"#define {WEIGHT_MACRO} ")
        and not line.startswith("// blocked teams:")
    ]
    if not keep:
        keep = [
            "// GENERATED by Scorch's autotune tools -- DO NOT EDIT, DO NOT COMMIT.",
            "// Delete this file to go back to the defaults in scorch_policy.h.",
            "#pragma once",
        ]
    lines = keep + [f"// blocked teams: {note}"] + header_lines(tables, weights)
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- measurement
def grid(quick):
    sizes = (512, 2048) if quick else (256, 512, 1024, 2048, 4096)
    blocks = (2, 16) if quick else (2, 4, 16)
    fills = (0.01, 0.2) if quick else (0.01, 0.05, 0.2)
    dtypes = ("float32",) if quick else ("float32", "float64")
    return [(n, b, d, t) for n in sizes for b in blocks for d in fills for t in dtypes]


def grid_matrices(n, b, density, dtype):
    """A grid cell's operands: A, a matrix with A's stored blocks (for "same"), a matrix with
    its own stored blocks (for "sum" and "product"), all BSR with b x b blocks, each block
    stored with probability ``density``; and a dense n x n matrix (for "sample"). None when A
    or the other pattern stores no block: the kernels return before they size a team for an
    operand without a stored block, so such a cell has nothing to calibrate (with seed 7,
    n = 256, b = 16 at 1% stores none of its 256 blocks)."""
    import torch

    def block_matrix(seed, keep=None):
        g = torch.Generator().manual_seed(seed)
        if keep is None:
            keep = torch.rand(n // b, n // b, generator=g) < density
        mask = keep.repeat_interleave(b, 0).repeat_interleave(b, 1)
        dense = (torch.randn(n, n, generator=g, dtype=torch.float64) + 3.0) * mask
        return dense.to(getattr(torch, dtype)).to_sparse_bsr((b, b)), keep

    a, keep = block_matrix(7)
    other, other_keep = block_matrix(9)
    if not bool(keep.any()) or not bool(other_keep.any()):
        return None
    same, _ = block_matrix(8, keep)
    return a, same, other, torch.randn(n, n, dtype=getattr(torch, dtype))


def team_sizes(largest):
    """The team sizes timed: a geometric ladder up to ``largest``, and ``largest``."""
    ladder = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
    return sorted({k for k in ladder if k <= largest} | {largest})


def sweep_worker(out_path, quick, seconds_per_cell, rounds, max_team):
    import torch  # noqa: F401  (imported here: the parent never loads torch)
    import scorch  # noqa: F401
    from scorch._core import blocked

    module, ceiling_of = blocked._kernels()
    if not hasattr(module, "last_team"):
        raise SystemExit(
            "the instrumented build did not load (no last_team): "
            "SCORCH_BUILD_TUNE_HOOKS must be set in the worker's environment"
        )
    ceiling = ceiling_of()
    largest = min(ceiling, max_team) if max_team > 0 else ceiling
    sizes = team_sizes(largest)
    rng = random.Random(0)
    rows, skipped = [], []

    def timed(fn, team):
        os.environ["SCORCH_TUNE_THREADS"] = str(team)
        for _ in range(3):
            fn()
        calls, start = 0, time.perf_counter()
        while True:
            fn()
            calls += 1
            elapsed = time.perf_counter() - start
            if (elapsed >= seconds_per_cell and calls >= 5) or calls >= 2000:
                return elapsed / calls

    for n, b, d, dtype in grid(quick):
        operands = grid_matrices(n, b, d, dtype)
        if operands is None:
            skipped.append([n, b, d, dtype])
            print(
                f"  skipped  n={n:5d} b={b:2d} d={d:4.2f} {dtype}: an operand stores no block"
            )
            continue
        a, same, other, dense = operands
        arrays = lambda m: (m.crow_indices(), m.col_indices(), m.values())  # noqa: E731
        A, S, T = arrays(a), arrays(same), arrays(other)
        extent = n // b
        calls = {
            "map": lambda: module.scaled_values(A[2].reshape(-1), 2.5, 0, ceiling),
            "same": lambda: module.block_sum(*A, *S, 1.0, 1.0, extent, ceiling),
            "sum": lambda: module.block_sum(*A, *T, 1.0, 1.0, extent, ceiling),
            "product": lambda: module.block_elementwise_product(
                *A, *T, extent, ceiling
            ),
            "sample": lambda: module.block_sample(*A, n, n, False, dense, ceiling),
        }
        for op, fn in calls.items():
            os.environ.pop("SCORCH_TUNE_THREADS", None)
            fn()
            recorded_op, work, blocks, _ = module.last_team()
            if recorded_op != OPS.index(op):
                raise SystemExit(f"{op}: the kernel recorded operation {recorded_op}")
            times = {}
            for _round in range(rounds):
                order = list(sizes)
                rng.shuffle(order)
                for k in order:
                    t = timed(fn, k)
                    times.setdefault(k, []).append(t)
            os.environ.pop("SCORCH_TUNE_THREADS", None)
            rows.append(
                {
                    "op": op,
                    "n": n,
                    "block": b,
                    "density": d,
                    "dtype": dtype,
                    "work": int(work),
                    "blocks": int(blocks),
                    "times": {str(k): sorted(v)[len(v) // 2] for k, v in times.items()},
                }
            )
            print(
                f"  {op:8s} n={n:5d} b={b:2d} d={d:4.2f} {dtype}: work {work}, "
                f"blocks {blocks}",
                flush=True,
            )
    meta = {
        "host": platform.node(),
        "machine": platform.machine(),
        "ceiling": ceiling,
        "sizes": sizes,
        "rounds": rounds,
        "seconds_per_cell": seconds_per_cell,
        "torch": torch.__version__,
        "skipped": skipped,
    }
    pathlib.Path(out_path).write_text(json.dumps({"meta": meta, "cells": rows}))


def worker_environment():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p]
    )
    env["SCORCH_BUILD_TUNE_HOOKS"] = "1"
    env.pop("SCORCH_TUNE_THREADS", None)
    return env


# ---------------------------------------------------------------------------- main
def report(measured, shipped_now):
    """Prints the fitted tables and weights beside the shipped ones (``shipped_now``, as
    ``shipped`` returns them) and returns (tables, weights)."""
    meta, rows = measured["meta"], measured["cells"]
    if any("blocks" not in r for r in rows):
        raise SystemExit(
            "these measurements have no block counts (an earlier version of this tool): "
            "measure again"
        )
    sizes = meta["sizes"]
    tables, weights = {}, {}
    print(
        f"host {meta['host']} ({meta['machine']}), thread ceiling {meta['ceiling']}, "
        f"team sizes {sizes}"
    )
    for n, b, d, dtype in meta.get("skipped", []):
        print(f"  skipped n={n} b={b} d={d} {dtype}: an operand stores no block")
    for op in OPS:
        op_rows = [r for r in rows if r["op"] == op]
        weights[op], tables[op] = fit_operation(op, op_rows, sizes)
        cells = weighted_cells(op_rows, weights[op])
        f_gm, f_bad, f_worst = regret(cells, tables[op])
        line = (
            f"  {op:8s} fitted (block weight {weights[op]}): {f_gm:.3f} of the best team's "
            f"time (geometric mean), {f_bad} of {len(cells)} cells above 1.10, worst "
            f"{f_worst:.2f}; shipped: "
        )
        if shipped_now is None:
            print(line + "the thread rule (no table)")
            continue
        s_tables, s_weights = shipped_now
        s_gm, s_bad, s_worst = regret(
            weighted_cells(op_rows, s_weights[op]), s_tables[op]
        )
        print(
            line + f"{s_gm:.3f} (block weight {s_weights[op]}), {s_bad} above 1.10, "
            f"worst {s_worst:.2f}"
        )
    print(
        "fitted weights (map, same, sum, product, sample) and tables (entry e: work in "
        "[2^(10 + e), 2^(11 + e)) float32 values):"
    )
    for line in header_lines(tables, weights):
        print("  " + line)
    return tables, weights


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--adopt",
        action="store_true",
        help=f"write the fitted tables and weights to {TUNED_H.relative_to(REPO)}",
    )
    ap.add_argument("--quick", action="store_true", help="a small grid (float32 only)")
    ap.add_argument(
        "--seconds-per-cell",
        type=float,
        default=0.02,
        help="time spent calling each operation at each team size, per round",
    )
    ap.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="passes over the team sizes, in a new random order each; a cell's time at a "
        "team is the median of the passes' mean times",
    )
    ap.add_argument(
        "--max-team",
        type=int,
        default=0,
        help="the largest team to time (default: the thread ceiling)",
    )
    ap.add_argument("--keep-json", metavar="PATH", help="keep the measurements here")
    ap.add_argument(
        "--from-json",
        metavar="PATH",
        help="fit measurements kept by an earlier run instead of measuring",
    )
    ap.add_argument("--sweep-worker", metavar="OUT.json", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.sweep_worker:
        sweep_worker(
            args.sweep_worker,
            args.quick,
            args.seconds_per_cell,
            args.rounds,
            args.max_team,
        )
        return
    if args.from_json:
        measured = json.loads(pathlib.Path(args.from_json).read_text())
    else:
        scratch = None
        if args.keep_json:
            out = pathlib.Path(args.keep_json)
        else:
            scratch = tempfile.TemporaryDirectory()
            out = pathlib.Path(scratch.name) / "measurements.json"
        cmd = [
            sys.executable,
            str(pathlib.Path(__file__).resolve()),
            "--sweep-worker",
            str(out),
            "--seconds-per-cell",
            str(args.seconds_per_cell),
            "--rounds",
            str(args.rounds),
            "--max-team",
            str(args.max_team),
        ] + (["--quick"] if args.quick else [])
        print("[measure] timing every team size (instrumented build) ...", flush=True)
        r = subprocess.run(cmd, cwd=REPO, env=worker_environment())
        if r.returncode != 0:
            raise SystemExit(f"measurement failed (rc={r.returncode})")
        measured = json.loads(out.read_text())
        if scratch is not None:
            scratch.cleanup()
    tables, weights = report(measured, shipped())
    if not args.adopt:
        print(
            f"Advisory only: nothing written. Re-run with --adopt to write "
            f"{TUNED_H.relative_to(REPO)}."
        )
        return
    note = (
        f"{measured['meta']['host']}, {time.strftime('%Y-%m-%d %H:%M')}, "
        f"tools/autotune_blocked_teams.py"
    )
    existing = TUNED_H.read_text() if TUNED_H.exists() else ""
    TUNED_H.write_text(merge_tuned_header(existing, tables, weights, note))
    print(
        f"wrote {TUNED_H.relative_to(REPO)}; the next import of scorch compiles it in."
    )


if __name__ == "__main__":
    main()
