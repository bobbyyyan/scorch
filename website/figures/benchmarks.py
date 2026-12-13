"""Write the benchmark results the site plots, from the workload benchmarks' runs.

    python website/figures/benchmarks.py <run dir> [<run dir> ...] [--out FILE]

Each run directory is one ``bench/workloads/*.py`` run on one machine (its
``results.csv`` and ``environment.json``). The speedups are computed by
``bench/report.py``'s ``analyze``, so the site shows the numbers the report prints:
per cell and arm, the baseline's median time over the arm's, per pass, and the
geometric mean over the passes.

The site compares Scorch's drop-in arm with the fastest other arm of each cell, the
baseline included: the ratio is that arm's median time over Scorch's. A ratio
outside the run's A/A band (95% of the A/A ratios lie within it, as ``report.py``
computes it) is a win or a loss; inside it, the two are not distinguishable.

The output holds those derived numbers, the median times, the names the site shows
and the machine's CPU, thread count and library versions. It holds no timings of
single rounds, no host name and no path. The build reads it for the tables and the
page script for the figures, so the two always agree.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "website" / "src" / "js" / "bench-data.js"
SCORCH_ARM = "scorch_dropin"   # what ``import scorch as torch`` runs

# What the site calls each workload, phase, arm and dataset. A run with a name not
# listed here stops the script, so a new benchmark gets its names on purpose.
DISPLAY = {
    "gcn": {
        "title": "GCN",
        "sub": "Two- and three-layer GCNs with each dataset's published settings.",
        "baseline": "PyTorch's torch.sparse.mm on a CSR adjacency",
        "phases": {"inference": "Inference", "training": "One training step"},
        "arms": {
            "pytorch": ("PyTorch, torch.sparse.mm", "torch.sparse.mm"),
            "pyg": ("PyG, GCNConv", "PyG"),
            "scorch_dropin": ("Scorch, drop-in", "Scorch"),
            "scorch_fused": ("Scorch, fused", "Scorch fused"),
        },
        "datasets": {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed",
                     "ogbn-arxiv": "ogbn-arxiv", "reddit": "Reddit", "ogbn-products": "ogbn-products"},
    },
    "sparse_autoencoder": {
        "title": "Sparse autoencoder",
        "sub": "OpenAI's TopK autoencoders for GPT-2 small, k = 32.",
        "baseline": "the dense decode in OpenAI's code",
        "phases": {"decode": "Decode", "forward": "Whole autoencoder (encode, TopK, decode)"},
        "arms": {
            "pytorch": ("PyTorch, dense decode", "dense decode"),
            "embedding_bag": ("PyTorch, F.embedding_bag", "F.embedding_bag"),
            "torch_sparse": ("PyTorch, torch.sparse.mm", "torch.sparse.mm"),
            "scorch_dropin": ("Scorch, drop-in", "Scorch"),
        },
        "latents": {"v5_32k": 32768, "v5_128k": 131072},
    },
    "pruned_autoencoder": {
        "title": "Pruned autoencoder",
        "sub": "Image autoencoders whose weights are pruned to 50% to 99% zeros, on MNIST, SVHN and STL-10.",
        "baseline": "F.linear with the pruned weights stored dense",
        "phases": {"inference": "Inference"},
        "arms": {
            "pytorch": ("PyTorch, dense F.linear", "dense F.linear"),
            "torch_sparse": ("PyTorch, torch.sparse.mm", "torch.sparse.mm"),
            "pyg": ("PyG, torch_sparse.matmul", "PyG"),
            "scorch_dropin": ("Scorch, drop-in", "Scorch"),
            "scorch_fused": ("Scorch, fused", "Scorch fused"),
        },
        "datasets": {"mnist": "MNIST", "svhn": "SVHN", "stl10": "STL-10"},
    },
    "sparse_attention": {
        "title": "Sparse attention",
        "sub": "One encoder layer with the Longformer or BigBird attention pattern, at width 256 "
               "(4 heads, as in Long Range Arena's text task) and 768 (12 heads, as in Longformer-base "
               "and BigBird-base).",
        "baseline": "F.scaled_dot_product_attention with the pattern as a boolean mask",
        "phases": {"inference": "Inference"},
        "arms": {
            "pytorch": ("PyTorch, SDPA with a boolean mask", "SDPA"),
            "flex": ("PyTorch, FlexAttention (compiled)", "FlexAttention"),
            "scorch_dropin": ("Scorch, drop-in", "Scorch"),
            "scorch_fused": ("Scorch, sparse_attention", "scorch.sparse_attention"),
        },
        "configs": {"longformer lra-text": "Longformer, width 256", "longformer base": "Longformer, width 768",
                    "bigbird lra-text": "BigBird, width 256", "bigbird base": "BigBird, width 768"},
        # why an implementation ran in no case on a machine, as the benchmark records it,
        # and as the site says it
        "not_run": [
            (r"compiled flex_attention: .*torch\.compile on current platform is not supported for CPU\.",
             "torch.compile, which it needs, stops with “torch.compile on current platform is not "
             "supported for CPU”"),
        ],
    },
    "kernels": {
        "title": "Sparse kernels",
        "sub": "SpMV, SpMM, SDDMM and SpGEMM on float32 CSR matrices from the SuiteSparse Matrix "
               "Collection, each called the way a PyTorch user calls it; k is the number of columns "
               "of the dense operands.",
        "baseline": "the same call in PyTorch",
        "form": "scatter",
        "phases": {"spmv": "SpMV", "spmm": "SpMM", "sddmm": "SDDMM", "spgemm": "SpGEMM"},
        "ops": {"spmv": "SpMV", "spmm k=16": "SpMM, k = 16", "spmm k=64": "SpMM, k = 64",
                "spmm k=256": "SpMM, k = 256", "sddmm k=64": "SDDMM, k = 64", "spgemm": "SpGEMM, A @ A"},
        "arms": {
            "pytorch": ("PyTorch", "PyTorch"),
            "scorch_dropin": ("Scorch, drop-in", "Scorch"),
        },
        # why a cell was not timed, as the benchmark records it, and as the site says it
        "skips": [
            (r"dense operands over 4 GiB", "the dense operands would take more than 4 GiB"),
            (r"SpGEMM A @ A needs a square matrix", "the matrix is not square"),
            (r"[0-9.e+]+ multiply-adds, over 1e\+09", "A @ A would take more than 10⁹ multiply-adds"),
        ],
    },
}
SHAPES_SCORCH = {"scorch_dropin": "circle", "scorch_fused": "diamond"}
SHAPES_OTHER = ["square", "triangle", "plus"]


def _report():
    spec = importlib.util.spec_from_file_location("bench_report", REPO / "bench" / "report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _literal(path: Path, name: str):
    """The value of the module-level literal ``name`` in ``path``, read without
    importing the module (the benchmark scripts import torch and the datasets)."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"{path}: no literal {name}")


def _need(table: dict, key: str, what: str):
    if key not in table:
        raise SystemExit(f"benchmarks.py: no display name for {what} {key!r}; add it to DISPLAY")
    return table[key]


def _sig(v: float) -> float:
    """``v`` to 4 significant digits: finer than any difference the A/A test resolves."""
    return float(f"{v:.4g}")


def _skip_reason(disp: dict, detail: str, key: str = "skips", what: str = "the skipped cells'") -> str:
    """The site's words for why a cell was not timed (``disp[key]``); a reason not
    listed stops the script."""
    for pattern, text in disp.get(key, []):
        if re.fullmatch(pattern, detail):
            return text
    raise SystemExit(f"benchmarks.py: no wording for {what} reason {detail!r}; add it to DISPLAY")


def run_summary(path: Path, report) -> dict:
    env, rows = report.read_run(path)
    res = report.analyze(rows)
    workloads = {k[0] for k in res["cells"]}
    if len(workloads) != 1:
        raise SystemExit(f"{path}: expected one workload, found {sorted(workloads)}")
    workload = workloads.pop()
    disp = _need(DISPLAY, workload, "workload")
    noise = res["noise"] or 0.0

    # arms in a fixed order: baseline, the others, then Scorch's
    seen = []
    for cell in res["cells"].values():
        for arm in cell["arms"]:
            if not arm.endswith("_aa") and arm not in seen:
                seen.append(arm)
    baseline = next(c["baseline"] for c in res["cells"].values() if c["baseline"])
    order = [baseline] + [a for a in seen if a != baseline and not a.startswith("scorch")] + \
            [a for a in seen if a.startswith("scorch")]
    arms, k_other = [], 0
    for a in order:
        name, short = _need(disp["arms"], a, "arm")
        kind = "base" if a == baseline else "scorch" if a.startswith("scorch") else "other"
        shape = "bar" if kind == "base" else SHAPES_SCORCH.get(a) if kind == "scorch" else SHAPES_OTHER[k_other]
        k_other += kind == "other"
        arms.append({"id": a, "name": name, "short": short, "kind": kind, "shape": shape})
    kinds = {a["id"]: a["kind"] for a in arms}

    nodes = _literal(REPO / "bench" / "workloads" / "gcn.py", "NODES") if workload == "gcn" else {}
    cells = []
    for key, cell in res["cells"].items():
        d = dict(zip(report.CELL, key))
        phase_title = _need(disp["phases"], d["phase"], "phase")
        out_arms = {}
        for arm, info in cell["arms"].items():
            if arm.endswith("_aa"):
                continue
            e = {k: _sig(info[k]) for k in ("median_s", "speedup") if k in info}
            problem = next((p for p in cell["problems"] if p[0] == arm), None)
            if problem and "median_s" not in info:
                e["status"], e["detail"] = problem[2], problem[3]
            out_arms[arm] = e
        # each cell's row name, what it is plotted against (x), its group, and the counts it
        # goes into (form B): per phase unless a workload has one phase
        tally = phase_title
        if workload == "gcn":
            name = _need(disp["datasets"], d["dataset"], "dataset")
            x = nodes[d["dataset"]]
            detail, group, sort = f"{x:,} nodes", phase_title, (0, x)
        elif workload == "pruned_autoencoder":
            ds = _need(disp["datasets"], d["dataset"], "dataset")
            x, batch = float(d["sparsity"]), int(d["batch"])
            name, detail = f"{round(100 * x)}% zeros", ""
            group, tally = f"{ds}, batch of {batch:,}", ds
            sort = (list(disp["datasets"]).index(d["dataset"]), batch, x)
        elif workload == "sparse_attention":
            cfg = _need(disp["configs"], d["config"], "configuration")
            x, batch = int(d["seq_len"]), int(d["batch"])
            name, detail = f"{x:,} tokens", ""
            group, tally = f"{cfg}, batch of {batch:,}", cfg
            sort = (list(disp["configs"]).index(d["config"]), batch, x)
        elif workload == "kernels":
            op_key = f"{d['phase']} {d['config']}".strip()
            op = _need(disp["ops"], op_key, "operation")
            x = json.loads(d["extra"])["nnz"]
            name, detail = d["dataset"], f"{x:,} nonzeros"
            group, tally = op, op
            sort = (list(disp["ops"]).index(op_key), x, name)
        else:
            family = d["config"].split()[0]
            latents = _need(disp["latents"], family, "autoencoder family")
            x = int(d["batch"])
            name, detail = f"{x:,} tokens", ""
            group, sort = f"{phase_title}, {latents:,} latents", (latents, x)
        sc = out_arms.get(SCORCH_ARM, {})
        # the comparison uses the unrounded times
        raw = {a: cell["arms"][a]["median_s"] for a in out_arms if "median_s" in cell["arms"][a]}
        others = [(a, raw[a]) for a in raw if kinds[a] != "scorch"]
        best = min(others, key=lambda t: t[1], default=None)
        c = {"phase": d["phase"], "tally": tally, "group": group, "name": name, "detail": detail, "x": x,
             "arms": out_arms, "_sort": (list(disp["phases"]).index(d["phase"]),) + sort}
        if "median_s" not in sc:
            c["skip"] = _skip_reason(disp, sc.get("detail") or sc.get("status") or "not run")
        if best and SCORCH_ARM in raw:
            r = best[1] / raw[SCORCH_ARM]
            c.update(best=best[0], ratio=_sig(r),
                     verdict="win" if r > 1 + noise else "loss" if r < 1 / (1 + noise) else "tie")
        cells.append(c)
    cells.sort(key=lambda c: c.pop("_sort"))

    # an implementation other than the baseline and Scorch's that ran in no cell on this
    # machine leaves the legend and the table, and the figure says why; its marker
    # shape was assigned above, so the others keep the shapes they have on every machine
    timed = {a for c in cells for a, v in c["arms"].items() if "median_s" in v}
    not_run = []
    for a in [a for a in arms if a["kind"] == "other" and a["id"] not in timed]:
        details = dict.fromkeys(c["arms"][a["id"]].get("detail") or c["arms"][a["id"]].get("status") or "not run"
                                for c in cells if a["id"] in c["arms"])
        reasons = dict.fromkeys(_skip_reason(disp, d, "not_run", f"{a['id']} not running") for d in details)
        not_run.append({"arm": a["name"], "reason": "; ".join(reasons)})
        for c in cells:
            c["arms"].pop(a["id"], None)
    arms = [a for a in arms if a["kind"] != "other" or a["id"] in timed]

    groups = []
    for c in cells:
        if not groups or groups[-1]["title"] != c["group"]:
            groups.append({"title": c["group"], "phase": c["phase"], "cells": []})
        groups[-1]["cells"].append({k: v for k, v in c.items() if k not in ("group", "phase", "tally", "skip")})
    # the counts above form B
    tallies = []
    for title in dict.fromkeys(c["tally"] for c in cells):
        # cells without a time for Scorch or any other implementation are not counted
        pc = [c for c in cells if c["tally"] == title and "verdict" in c]
        t = {"title": title, "n": len(pc)}
        for v in ("win", "loss", "tie"):
            rs = [c["ratio"] if v != "loss" else 1 / c["ratio"] for c in pc if c.get("verdict") == v]
            t[v] = len(rs)
            if rs:
                t[v + "_range"] = [min(rs), max(rs)]
        tallies.append(t)

    # cells Scorch has no time for, counted by group and reason, in the cells' order
    skipped: dict = {}
    for c in cells:
        if "skip" in c:
            skipped[(c["group"], c["skip"])] = skipped.get((c["group"], c["skip"]), 0) + 1
    commit = env.get("git_commit") or ""
    return {
        "workload": workload, "title": disp["title"], "sub": disp["sub"], "baseline": disp["baseline"],
        "env": {"cpu": env.get("cpu", ""), "threads": env.get("torch_threads"), "torch": env.get("torch", ""),
                "commit": commit[:8] + (" (modified)" if env.get("git_tree_modified") else ""),
                "date": (env.get("start_utc") or "")[:10]},
        "noise": noise, "aa_cells": len(res["aa"]), "arms": arms, "tallies": tallies, "groups": groups,
        "form": disp.get("form", "rows"),
        "skipped": [{"group": g, "reason": r, "n": n} for (g, r), n in skipped.items()],
        "not_run": not_run,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path, help="result directories")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    report = _report()
    runs = [run_summary(p, report) for p in args.runs]
    text = "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in runs) + "\n]"
    for word in ("/Users/", "/home/", "/scratch", "/scr/", "/tmp/", "/matx"):
        if word in text:
            raise SystemExit(f"refusing to write {args.out}: the summary contains a path ({word})")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("// Written by website/figures/benchmarks.py from the workload benchmarks' runs.\n"
                        f"window.SCORCH_BENCH = {text};\n")
    print(f"{len(runs)} runs, {sum(len(g['cells']) for r in runs for g in r['groups'])} cells -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
