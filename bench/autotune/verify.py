"""``autotune.py verify``: time ``scorch.matmul`` at each autotune level.

Each cell is one matrix and width ``N``: ``scorch.matmul(A, B)`` with ``A`` a torch
CSR tensor and ``B`` dense, as a user writes it, run under ``scorch.autotune(level)``
for the levels ``off`` (v2, the baseline), ``analytic``, ``balanced`` and
``learned``. The first call of a level includes its decision (the probe or the
confirm), and the harness records it separately as ``first_call_s``; the timed calls
run the kernel the level chose. Results are checked against a float64 product with
Higham's rounding-error bound. ``picks.csv`` records the kernel each level chose.

The learned level needs this machine's model (``autotune.py train`` writes it);
without one it would run the analytic decision, so the command refuses to start.
Timing method, passes and output are those of ``bench/harness.py``;
``python bench/report.py <out>`` summarizes them.
"""

from __future__ import annotations

import csv
import functools
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/
import harness  # noqa: E402
from harness import Arm, Cell  # noqa: E402

LEVELS = ("off", "analytic", "balanced", "learned")
MATRICES = (
    "scatter_deg50",
    "scatter_deg200",
    "powerlaw_avg200",
    "reddit",
    "ogbn-arxiv",
    "cant",
)
WIDTHS = (64, 256, 1024)

PICKS: Dict[Tuple[str, int, int, str], str] = {}


def load(csr, name: str, N: int, passes: Dict[Tuple[str, int], int]) -> Dict[str, Any]:
    import scorch
    from scorch._core import tiling as T

    T._decision.clear()  # every pass makes its decisions again
    passes[(name, N)] = passes.get((name, N), 0) + 1
    M, J = csr.shape
    A = torch.sparse_csr_tensor(
        torch.from_numpy(csr.indptr.astype(np.int64)),
        torch.from_numpy(csr.indices.astype(np.int64)),
        torch.from_numpy(csr.data.astype(np.float32)),
        size=(M, J),
        check_invariants=False,  # built from a sorted SciPy CSR matrix
    )
    gen = torch.Generator().manual_seed(zlib.crc32(f"{name}:{N}".encode()))
    B = torch.rand(J, N, generator=gen)
    sig = T._signature(scorch.STensor.from_torch(A), N)
    return {
        "A": A,
        "B": B,
        "csr": csr,
        "sig": sig,
        "name": name,
        "N": N,
        "pass": passes[(name, N)],
    }


def reference(inputs: Dict[str, Any]):
    a64 = inputs["csr"].astype(np.float64)
    b64 = inputs["B"].double().numpy()  # nonnegative, so |B| = B
    return a64 @ b64, abs(a64) @ b64, np.diff(inputs["csr"].indptr)[:, None]


def check(out, ref) -> Tuple[bool, float, float, str]:
    if not isinstance(out, torch.Tensor):
        out = out.to_torch(layout=torch.strided)
    ok, err, ratio = harness.within_rounding_bound(out, *ref)
    return ok, err, float("nan"), f"largest error / bound {ratio:.3g}"


def prepare(level: str, inputs: Dict[str, Any]):
    import scorch
    from scorch._core import tiling as T

    A, B, sig = inputs["A"], inputs["B"], inputs["sig"]
    key = (inputs["name"], inputs["N"])
    p = inputs["pass"]

    def run():
        with scorch.autotune(level):
            out = scorch.matmul(A, B)
        if (key + (p, level)) not in PICKS:
            d = T._decision.get((sig, level, "v2"))
            kind, param = d if d is not None else ("v2", None)
            PICKS[key + (p, level)] = kind if param is None else f"{kind} {param}"
        return out

    return run


def cells(entries, widths, counter) -> Iterator[Cell]:
    for entry in entries:
        csr = entry.build()
        if csr is None:
            print(f"[skip] {entry.name}: not found under the matrix directories")
            continue
        for N in widths:
            yield Cell(
                workload="autotune",
                params={"phase": "spmm", "config": f"N={N}", "dataset": entry.name},
                arms=[
                    Arm(
                        level,
                        level,
                        functools.partial(prepare, level),
                        baseline=level == "off",
                    )
                    for level in LEVELS
                ],
                load=functools.partial(load, csr, entry.name, N, counter),
                reference=reference,
                check=check,
                aa_of="learned",
            )


def run(args) -> int:
    from scorch._core import tiling as T

    import training_set

    if T._load_learned_model() is None:
        print(
            f"no learned model for this machine ({T._machine_id()}); run "
            f"`autotune.py collect` and `autotune.py train` first, or point "
            "SCORCH_AUTOTUNE_MODEL at a model file",
            file=sys.stderr,
        )
        return 2
    roots = [Path(d).expanduser() for d in args.matrix_dir]
    names = args.only or MATRICES
    available = {
        e.name: e for e in training_set.entries(roots, args.data_dir, smoke=args.smoke)
    }
    if args.smoke:
        names = list(available)
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"not in the training set: {', '.join(unknown)}")
    entries = [available[n] for n in names]
    widths = args.widths or (available[names[0]].widths if args.smoke else WIDTHS)
    opts = harness.options(args, "autotune")
    opts.extra_env["machine_id"] = T._machine_id()
    counter: Dict[Tuple[str, int], int] = {}
    status = harness.run(lambda: cells(entries, widths, counter), opts)
    with open(opts.out / "picks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "N", "pass", "level", "kernel"])
        for (name, N, p, level), kernel in sorted(PICKS.items()):
            w.writerow([name, N, p, level, kernel])
    by_cell: Dict[Tuple[str, int], List[str]] = {}
    for (name, N, p, level), kernel in sorted(PICKS.items()):
        if p == 1:
            by_cell.setdefault((name, N), []).append(f"{level}: {kernel}")
    for (name, N), picks in by_cell.items():
        print(f"{name} N={N}: " + ", ".join(picks))
    return status


def add_arguments(p) -> None:
    p.add_argument("--matrix-dir", nargs="+", default=["~/suitesparse"])
    p.add_argument(
        "--only",
        nargs="+",
        help=f"matrices of the training set (default: {' '.join(MATRICES)})",
    )
    p.add_argument(
        "--widths",
        nargs="+",
        type=int,
        help=f"widths N (default: {' '.join(map(str, WIDTHS))})",
    )
    harness.add_arguments(p)
