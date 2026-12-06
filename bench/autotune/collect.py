"""``autotune.py collect``: time every kernel the learned level chooses among.

For each matrix and width ``N`` of the training set (``training_set.py``) where the
learned level consults its model (the dense operand ``B``, ``J x N`` float32, is
larger than the last-level cache), every candidate is run the way Scorch runs it in
``scorch.matmul``: v2 through ``execute_prebuilt_binary_kernel`` with the thread
count and ``atparallel`` flag ``_composition_hints`` gives, and tile-j and tile-ijk
through ``tiling._dispatch_decision``. The candidates are those of
``tiling._learned_candidates`` plus tile-j at twice and at a sixteenth of the panel
width, which tell the model how time changes with width beyond the four widths the
level tries.

Every candidate's result is checked against a float64 product with Higham's
rounding-error bound (``harness.within_rounding_bound``); a cell with a wrong result
is not written, is reported, and makes the command exit with status 1. Candidates are
timed in rounds, each in a new seeded random order, after one untimed call each,
until every candidate has run ``--min-rounds`` times and for ``--budget`` seconds in
total, or ``--max-rounds`` times; the label is the median.

The locality and degree-skew features are computed by the functions the runtime
uses (``tiling._locality_ratio`` and ``tiling._degree_cv``), so the model is trained
on the values it will be given.

Output, in ``--out`` (default ``bench/results/autotune/<machine id>/``):
``training.csv``, one row per cell and candidate, and ``environment.json``.
``--resume`` skips the cells already in ``training.csv``.
"""

from __future__ import annotations

import csv
import json
import random
import statistics
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Callable, List, Set, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # bench/
import harness  # noqa: E402

FIELDS = [
    "machine_id",
    "matrix",
    "family",
    "M",
    "J",
    "nnz",
    "N",
    "C_llc",
    "locality",
    "degree_cv",
    "nthreads",
    "kind",
    "cand_Jc",
    "cand_Nc",
    "time_s",
    "gflops",
]


def candidates(M: int, J: int, N: int, C: int) -> List[Tuple[str, int, int]]:
    """``(kind, Jc, Nc)``: the learned level's candidates, then two more tile-j
    widths."""
    from scorch._core import tiling as T

    cands = T._learned_candidates(M, J, N, C)
    base = T._panel_width(N, C)
    widths = {jc for kind, jc, _ in cands if kind == "tilej"}
    for jc in (2 * base, max(16, base // 16)):
        if jc not in widths:
            cands.append(("tilej", jc, 0))
            widths.add(jc)
    return cands


def timed(
    fns: List[Callable[[], Any]],
    min_rounds: int,
    max_rounds: int,
    budget: float,
    seed: int,
) -> List[float]:
    for fn in fns:
        fn()
    times: List[List[float]] = [[] for _ in fns]
    order = list(range(len(fns)))
    rng = random.Random(seed)
    for r in range(max_rounds):
        if r >= min_rounds and sum(map(sum, times)) >= budget:
            break
        rng.shuffle(order)
        for i in order:
            t0 = time.perf_counter()
            fns[i]()
            times[i].append(time.perf_counter() - t0)
    return [statistics.median(t) for t in times]


def _stensor(csr) -> Any:
    import scorch

    return scorch.STensor.from_torch(
        torch.sparse_csr_tensor(
            torch.from_numpy(csr.indptr.astype(np.int64)),
            torch.from_numpy(csr.indices.astype(np.int64)),
            torch.from_numpy(csr.data.astype(np.float32)),
            size=csr.shape,
            check_invariants=False,  # built from a sorted SciPy CSR matrix
        )
    )


def measure_cell(csr, N: int, seed: int, rounds: Tuple[int, int, float]):
    """Time every candidate on ``csr @ B`` with ``B`` of width ``N``. Returns
    ``(features, [(kind, Jc, Nc, seconds)], failures)``."""
    import scorch
    from scorch._core import ops
    from scorch._core import tiling as T

    M, J = csr.shape
    C = T.query_llc()
    gen = torch.Generator().manual_seed(seed)
    B = torch.rand(J, N, generator=gen)
    A_st, B_st = _stensor(csr), scorch.STensor.from_torch(B)
    resolved = ops.resolve_prebuilt_matmul(A_st, B_st, output_format=None)
    if resolved is None or resolved.symbol_name != "spmm_csr_float_v2":
        raise RuntimeError(f"matmul resolved to {resolved and resolved.symbol_name}")
    nthreads, atparallel = ops._composition_hints(resolved)
    nt = nthreads if nthreads is not None else -1
    shape = [M, N]

    def v2():
        return ops.execute_prebuilt_binary_kernel(
            resolved.fn, A_st, B_st, nthreads=nthreads, atparallel=atparallel
        )[0]

    def tiled(kind, jc, nc):
        param = jc if kind == "tilej" else (nc, jc)
        return lambda: T._dispatch_decision(A_st, B_st, shape, kind, param, nt)[0]

    cands = candidates(M, J, N, C)
    fns = [v2 if k == "v2" else tiled(k, jc, nc) for k, jc, nc in cands]

    a64 = csr.astype(np.float64)
    b64 = B.double().numpy()  # nonnegative, so |B| = B
    ref, absref = a64 @ b64, abs(a64) @ b64
    terms = np.diff(csr.indptr)[:, None]
    failures = []
    for (kind, jc, nc), fn in zip(cands, fns):
        out = fn().storage.value.reshape(M, N)
        ok, _, ratio = harness.within_rounding_bound(out, ref, absref, terms)
        if not ok:
            failures.append(f"{kind} Jc={jc} Nc={nc}: error / bound {ratio:.3g}")
        del out
    del ref, absref, b64
    if failures:
        return None, [], failures
    features = {
        "M": M,
        "J": J,
        "nnz": int(csr.nnz),
        "N": N,
        "C_llc": C,
        "locality": T._locality_ratio(A_st, J),
        "degree_cv": T._degree_cv(A_st),
        "nthreads": nthreads if nthreads is not None else torch.get_num_threads(),
    }
    seconds = timed(fns, *rounds, seed=seed)
    return features, [c + (t,) for c, t in zip(cands, seconds)], []


def run(args) -> int:
    from scorch._core import tiling as T

    import training_set

    machine = T._machine_id()
    out = Path(args.out) if args.out else harness.RESULTS_ROOT / "autotune" / machine
    out.mkdir(parents=True, exist_ok=True)
    path = out / "training.csv"
    done: Set[Tuple[str, int]] = set()
    if args.resume and path.exists():
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if rows and rows[0]["machine_id"] != machine:
            raise SystemExit(f"{path} was collected on machine {rows[0]['machine_id']}")
        done = {(r["matrix"], int(r["N"])) for r in rows}
    env = harness.environment(sys.argv)
    env.update(machine_id=machine, llc_bytes=T.query_llc())
    (out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    roots = [Path(d).expanduser() for d in args.matrix_dir]
    rounds = (args.min_rounds, args.max_rounds, args.budget)
    if args.smoke:
        rounds = (1, 1, 0.0)
    C = T.query_llc()
    budget = args.memory_gb * 2**30
    print(
        f"machine {machine}, last-level cache {C // 1024} KiB, "
        f"{torch.get_num_threads()} threads; writing {path}",
        flush=True,
    )
    failed: List[str] = []
    skipped: List[str] = []
    new_file = not (args.resume and path.exists())
    with open(path, "w" if new_file else "a", newline="", buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for entry in training_set.entries(roots, args.data_dir, smoke=args.smoke):
            if args.only and entry.name not in args.only:
                continue
            try:
                csr = entry.build()
            except Exception as exc:  # noqa: BLE001 - reported, the rest continue
                skipped.append(f"{entry.name}: {type(exc).__name__}: {exc}")
                print(f"[skip] {skipped[-1]}", flush=True)
                continue
            if csr is None:
                skipped.append(f"{entry.name}: not found under the matrix directories")
                print(f"[skip] {skipped[-1]}", flush=True)
                continue
            M, J = csr.shape
            print(
                f"{entry.family} {entry.name}: {M} x {J}, {csr.nnz} entries", flush=True
            )
            for N in entry.widths:
                if (entry.name, N) in done:
                    continue
                if not T._operand_over_cache(J, N, C):
                    print(
                        f"  N={N}: B fits in the cache; the selector is not consulted",
                        flush=True,
                    )
                    continue
                if 4.0 * N * (J + 2 * M) > budget:
                    skipped.append(f"{entry.name} N={N}: over --memory-gb")
                    print(f"  N={N}: over --memory-gb, skipped", flush=True)
                    continue
                seed = zlib.crc32(f"{entry.name}:{N}".encode())
                features, timings, failures = measure_cell(csr, N, seed, rounds)
                if failures:
                    failed += [f"{entry.name} N={N} {f}" for f in failures]
                    print(f"  N={N}: WRONG RESULT, not written: {failures}", flush=True)
                    continue
                best = min(t for *_, t in timings)
                for kind, jc, nc, t in timings:
                    writer.writerow(
                        dict(
                            features,
                            machine_id=machine,
                            matrix=entry.name,
                            family=entry.family,
                            kind=kind,
                            cand_Jc=jc,
                            cand_Nc=nc,
                            time_s=t,
                            gflops=2.0 * csr.nnz * N / t / 1e9,
                        )
                    )
                fastest = next(c for c in timings if c[3] == best)
                print(
                    f"  N={N}: fastest {fastest[0]} Jc={fastest[1]} Nc={fastest[2]} "
                    f"{best * 1e3:.3f} ms; v2 {timings[0][3] * 1e3:.3f} ms",
                    flush=True,
                )
    for s in skipped:
        print(f"skipped: {s}")
    for s in failed:
        print(f"WRONG RESULT: {s}", file=sys.stderr)
    print(f"Done: {path}")
    return 1 if failed else 0


def add_arguments(p) -> None:
    p.add_argument(
        "--out",
        help="output directory (default: " "bench/results/autotune/<machine id>)",
    )
    p.add_argument("--matrix-dir", nargs="+", default=["~/suitesparse"])
    p.add_argument(
        "--data-dir",
        help="graph datasets (default: $SCORCH_DATA_DIR " "or ~/.cache/scorch/data)",
    )
    p.add_argument("--only", nargs="+", help="only these matrices")
    p.add_argument("--min-rounds", type=int, default=3)
    p.add_argument("--max-rounds", type=int, default=7)
    p.add_argument(
        "--budget",
        type=float,
        default=2.5,
        help="seconds of timed calls per cell (default 2.5)",
    )
    p.add_argument(
        "--memory-gb",
        type=float,
        default=10.0,
        help="skip widths whose dense operands need more (default 10)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="keep training.csv and skip the cells it holds",
    )
