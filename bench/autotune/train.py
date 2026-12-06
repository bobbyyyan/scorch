"""``autotune.py train``: fit the learned level's model to the collected timings.

The model predicts the logarithm of a candidate kernel's time from the features of
``tiling._featurize`` (the runtime's own function): matrix size, degree, locality,
degree skew, the width ``N``, the cache size, the candidate's kind and widths, and the
bytes the analytic cost model predicts for it. It is scikit-learn's
``GradientBoostingRegressor`` (400 trees of depth 4, learning rate 0.05, subsample
0.8, at least 8 rows per leaf), exported to JSON; at run time Scorch evaluates the
trees with NumPy (``tiling._walker_predict``), and this command checks that the
export predicts what scikit-learn does.

Evaluation. The matrices are split four times into a training 75% and a held-out 25%
(a matrix is never on both sides). For every held-out cell (matrix and width), the
decision of each level is computed by the runtime's functions: its gate
(``_eligible``, ``_eligible_learned``, the locality threshold), its pick
(``_analytic_choice``, ``_learned_choice`` with the model trained on the other
matrices), and its confirm against v2. The result reports, per level, the geometric
mean over cells of the fastest candidate's time divided by the chosen kernel's time
(1 is the best possible) and the number of cells where the level is slower than v2.
The confirm is evaluated as "keep the faster of the pick and v2 as measured"; the
runtime keeps the pick only when it wins by more than its own A/A spread, so the
evaluation is slightly favourable to both levels alike.

The model written is fitted on all cells, to the file the learned level loads for
the machine that collected the data (``tiling._learned_model_file``), or ``--out``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/
import harness  # noqa: E402

GBR = dict(
    n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, min_samples_leaf=8
)
SPLITS = 4
HELD_OUT = 0.25

Cell = List[Dict[str, Any]]


def load(path: Path) -> Dict[Tuple[str, int], Cell]:
    if path.is_dir():
        path = path / "training.csv"
    cells: Dict[Tuple[str, int], Cell] = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in ("M", "J", "nnz", "N", "C_llc", "cand_Jc", "cand_Nc"):
                r[k] = int(r[k])
            for k in ("locality", "degree_cv", "time_s"):
                r[k] = float(r[k])
            cells[(r["matrix"], r["N"])].append(r)
    if not cells:
        raise SystemExit(f"{path} holds no rows")
    return dict(cells)


def features(rows: Cell) -> np.ndarray:
    from scorch._core import tiling as T

    return np.array(
        [
            T._featurize(
                r["M"],
                r["J"],
                r["nnz"],
                r["N"],
                r["C_llc"],
                r["locality"],
                r["degree_cv"],
                r["kind"],
                r["cand_Jc"],
                r["cand_Nc"],
            )
            for r in rows
        ],
        dtype=np.float64,
    )


def fit(cells: List[Cell], seed: int):
    from sklearn.ensemble import GradientBoostingRegressor

    rows = [r for c in cells for r in c]
    model = GradientBoostingRegressor(random_state=seed, **GBR)
    model.fit(features(rows), np.log([r["time_s"] for r in rows]))
    return model


def export(model) -> Dict[str, Any]:
    """scikit-learn's trees as the JSON the runtime reads: the prediction is
    ``init + learning_rate * sum(tree(x))``."""
    from scorch._core import tiling as T

    trees = []
    for est in model.estimators_[:, 0]:
        t = est.tree_
        trees.append(
            {
                "feature": t.feature.astype(int).tolist(),
                "threshold": t.threshold.astype(float).tolist(),
                "left": t.children_left.astype(int).tolist(),
                "right": t.children_right.astype(int).tolist(),
                "value": t.value[:, 0, 0].astype(float).tolist(),
            }
        )
    return {
        "kind": "sklearn_gbr",
        "feature_names": list(T._FEATURES),
        "init": float(np.ravel(model.init_.constant_)[0]),
        "learning_rate": float(model.learning_rate),
        "trees": trees,
    }


def _time_of(cell: Cell, kind: str, param: Any) -> float:
    for r in cell:
        if r["kind"] != kind:
            continue
        if (
            kind == "v2"
            or (kind == "tilej" and r["cand_Jc"] == param)
            or (kind == "tileijk" and (r["cand_Nc"], r["cand_Jc"]) == tuple(param))
        ):
            return r["time_s"]
    raise SystemExit(
        f"{cell[0]['matrix']} N={cell[0]['N']}: no timing for {kind} {param}; the "
        "data was collected with other selector settings, so collect it again"
    )


def shipped_time(cell: Cell, level: str, model: Any) -> float:
    """The time of the kernel ``level`` runs on this cell, by the runtime's own
    gate, pick and confirm."""
    from scorch._core import tiling as T

    r = cell[0]
    M, J, N, nnz, C = r["M"], r["J"], r["N"], r["nnz"], r["C_llc"]
    v2 = _time_of(cell, "v2", None)
    if level == "off":
        return v2
    scattered = r["locality"] > T._LOC_MIN
    if level == "learned" and T._LEARNED_WIDEN:
        if not T._eligible_learned(J, N, C):
            return v2
    elif not (T._eligible(J, nnz, N, C) and scattered):
        return v2
    if level == "learned":
        kind, param = T._learned_choice(
            M, J, N, nnz, C, r["locality"], r["degree_cv"], model
        )
    else:
        kind, param = T._analytic_choice(M, J, N, nnz, C)
    if kind == "v2":
        return v2
    t = _time_of(cell, kind, param)
    return min(t, v2) if T._CONFIRM_TILED else t


def evaluate(cells: Dict[Tuple[str, int], Cell], log: Callable[[str], None]) -> float:
    """Held-out evaluation; returns the learned level's geometric mean."""
    from scorch._core import tiling as T

    matrices = sorted({m for m, _ in cells})
    rng = np.random.default_rng(0)
    scores: Dict[str, List[float]] = defaultdict(list)
    slower: Dict[str, int] = defaultdict(int)
    by_family: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for split in range(SPLITS):
        order = list(rng.permutation(matrices))
        held = set(order[: max(1, int(len(order) * HELD_OUT))])
        train = [c for (m, _), c in cells.items() if m not in held]
        if not train:
            raise SystemExit("too few matrices to hold any out")
        model = T._build_stacked(export(fit(train, seed=split)))
        for (m, _), cell in cells.items():
            if m not in held:
                continue
            best = min(r["time_s"] for r in cell)
            v2 = _time_of(cell, "v2", None)
            for level in ("off", "analytic", "learned"):
                t = shipped_time(cell, level, model)
                scores[level].append(best / t)
                slower[level] += t > v2
                by_family[(cell[0]["family"], level)].append(best / t)
    log(
        f"Held-out cells: {len(scores['off'])} over {SPLITS} splits "
        f"({int(HELD_OUT * 100)}% of the matrices held out each time)"
    )
    log("level      fastest / chosen (geometric mean)   cells slower than v2")
    for level in ("off", "analytic", "learned"):
        log(
            f"{level:<10} {harness_geomean(scores[level]):>10.3f}"
            f"{slower[level]:>36}"
        )
    log("by family  analytic  learned")
    for family in sorted({f for f, _ in by_family}):
        log(
            f"{family:<10} {harness_geomean(by_family[(family, 'analytic')]):8.3f}"
            f"  {harness_geomean(by_family[(family, 'learned')]):7.3f}"
            f"  ({len(by_family[(family, 'learned')])} cells)"
        )
    return harness_geomean(scores["learned"])


def harness_geomean(xs: List[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def run(args) -> int:
    from scorch._core import tiling as T

    data = (
        Path(args.data)
        if args.data
        else (harness.RESULTS_ROOT / "autotune" / T._machine_id())
    )
    cells = load(data)
    machine = next(iter(cells.values()))[0]["machine_id"]
    if machine != T._machine_id():
        print(
            f"note: the data was collected on machine {machine}, not this one "
            f"({T._machine_id()}); the model is for the machine that collected it"
        )
    print(
        f"{data}: {sum(map(len, cells.values()))} rows, {len(cells)} cells, "
        f"{len({m for m, _ in cells})} matrices"
    )
    heldout = evaluate(cells, print)
    final = fit(list(cells.values()), seed=0)
    spec = export(final)
    stacked = T._build_stacked(spec)
    X = features([r for c in cells.values() for r in c])
    diff = float(np.abs(T._walker_predict(stacked, X) - final.predict(X)).max())
    if diff > 1e-9:
        print(
            f"the exported model differs from scikit-learn's by {diff:.2e}",
            file=sys.stderr,
        )
        return 1
    spec.update(
        version=T._LEARNED_VERSION,
        machine_id=machine,
        n_train_rows=int(X.shape[0]),
        heldout_geomean=round(heldout, 4),
    )
    out = Path(args.out) if args.out else Path(T._learned_model_file(machine))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    tmp.write_text(json.dumps(spec))
    os.replace(tmp, out)
    print(
        f"Wrote {out} ({len(spec['trees'])} trees; exported trees match "
        f"scikit-learn to {diff:.1e})"
    )
    return 0


def add_arguments(p) -> None:
    p.add_argument(
        "--data",
        help="training.csv or its directory (default: "
        "bench/results/autotune/<this machine's id>)",
    )
    p.add_argument(
        "--out",
        help="model file (default: the file the learned level "
        "loads for the machine that collected the data)",
    )
