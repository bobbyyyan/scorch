"""Timing harness shared by the benchmarks in ``bench/workloads/`` and ``bench/kernels/``.

A benchmark describes its measurements as *cells*. A cell is one input to one model
in one phase (inference or a training step); its *arms* are the implementations
being compared (PyTorch, PyG, Scorch, ...). The harness runs every cell the same way:

1. **Correctness first.** Each arm is prepared (format conversions, building the
   model; the time is recorded as ``setup_s``) and called once (``first_call_s``,
   which includes any kernel compilation). Its result is compared elementwise with a
   float64 reference: ``|y - y_ref| <= atol + rtol * |y_ref|``, by default with
   ``atol = rtol = 1e-3``, the tolerance Scorch's tests use, or with a check of the
   cell's own (``Cell.check``; the kernel benchmarks use a rounding-error bound). An
   arm that fails gets ``status=wrong_result`` and is not timed, and the run exits
   with status 1.
2. **Rounds.** After one more untimed call per arm, every arm runs once per round,
   in an order shuffled for each round with a seeded random generator, so drift,
   frequency changes and warm caches fall on all arms alike. Rounds continue until
   each arm has run ``--min-rounds`` times and for ``--budget`` seconds, or until
   ``--max-rounds``.
3. **A/A control.** One arm (normally a Scorch arm) is timed a second time as an
   independent arm, ``<name>_aa``. The ratio of the two medians measures the noise
   of the setup; ``report.py`` prints its spread next to every speedup.
4. **Two passes.** All cells are measured twice, the second time in reverse order.
   Each pass prepares its arms again. Speedups are computed per pass;
   ``report.py`` takes their geometric mean.
5. **Failures are rows.** An exception becomes a row with ``status=error`` and its
   message, and the run continues with the next arm and cell. An arm the platform
   cannot run is recorded as ``unsupported``; an arm whose estimated memory exceeds
   what is available is recorded as ``skipped_memory`` without being run. The run
   exits with status 1 if any row is ``error`` or ``wrong_result``.
6. **One process per cell.** Each cell runs in a new Python process, started with
   the benchmark's own command line, so nothing one cell leaves in its process
   (compiled-code caches, memory the allocator keeps) reaches the next. A process
   the operating system ends, for example for lack of memory, ends only its cell:
   the arm it was preparing gets ``skipped_memory`` if the kernel's out-of-memory
   killer ended it (counted in the cgroup's ``memory.events`` on Linux) and
   ``error`` otherwise, and the cell runs again in a new process for its other arms.
   ``--in-process`` runs every cell in the harness's own process instead.

Every run writes ``results.csv`` (one row per cell, arm and pass, flushed as it is
written) and ``environment.json`` (CPU, cores, threads, library versions, git commit)
to ``--out``, by default ``bench/results/<workload>/<UTC time>/``. Threads are left at
PyTorch's default unless ``--threads`` is given; the count used is recorded.
``--resume`` continues an interrupted run in ``--out``: a cell whose rows for a pass
are all written is not run again in that pass.

Datasets are read from ``--data-dir``, by default ``$SCORCH_DATA_DIR`` or else
``~/.cache/scorch/data``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import math
import os
import platform
import random
import select
import signal
import statistics
import subprocess
import sys
import time
import traceback
import warnings
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

# PyTorch warns once per process that its sparse CSR support is in beta; every arm
# uses CSR tensors, so the warning would only interleave with the results.
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")

REPO = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO / "bench" / "results"

FIELDS = [
    "workload",
    "phase",
    "config",
    "dataset",
    "batch",
    "seq_len",
    "sparsity",
    "extra",
    "arm",
    "label",
    "baseline",
    "pass",
    "rounds",
    "median_s",
    "p25_s",
    "p75_s",
    "min_s",
    "first_call_s",
    "setup_s",
    "max_abs_err",
    "max_rel_err",
    "status",
    "detail",
]
CELL_KEYS = ("phase", "config", "dataset", "batch", "seq_len", "sparsity")

ATOL = 1e-3
RTOL = 1e-3


# ---------------------------------------------------------------------------
# Paths and examples
# ---------------------------------------------------------------------------


def data_dir(arg: Optional[str] = None) -> Path:
    """The dataset directory: ``arg``, else ``$SCORCH_DATA_DIR``, else
    ``~/.cache/scorch/data``."""
    if arg:
        return Path(arg).expanduser()
    env = os.environ.get("SCORCH_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "scorch" / "data"


def load_example(workload: str, module: str) -> ModuleType:
    """Import ``examples/<workload>/<module>.py`` by path.

    The benchmarks time the model code the examples ship, so the two cannot differ.
    Modules are cached in ``sys.modules`` under ``scorch_examples.<workload>.<module>``.
    """
    name = f"scorch_examples.{workload}.{module}"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO / "examples" / workload / f"{module}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Cells and arms
# ---------------------------------------------------------------------------


class Unsupported(Exception):
    """Raised by an arm's ``prepare`` when the platform cannot run the arm."""


@dataclass
class Arm:
    """One implementation in a cell.

    ``prepare(inputs)`` receives the cell's loaded inputs, builds whatever the arm
    needs (models, format conversions) and returns the function that is timed. The
    first call's return value is compared with the cell's reference; for a training
    step that is the gradients of the step.
    """

    name: str
    label: str
    prepare: Callable[[Any], Callable[[], Any]]
    baseline: bool = False
    memory_bytes: Optional[int] = None


@dataclass
class Cell:
    """One input to one model in one phase.

    ``load()`` returns the inputs every arm shares (a graph, a batch, weights); it is
    called once per pass and released after the cell. ``reference(inputs)`` returns
    the float64 result the arms are compared with.
    """

    workload: str
    params: Dict[str, Any]
    arms: List[Arm]
    reference: Callable[[Any], Any]
    load: Callable[[], Any] = lambda: None
    aa_of: Optional[str] = None
    atol: float = ATOL
    rtol: float = RTOL
    # check(result, reference) -> (ok, max_abs_err, max_rel_err, detail); when None,
    # compare() with atol and rtol.
    check: Optional[Callable[[Any, Any], Tuple[bool, float, float, str]]] = None

    def key(self) -> Dict[str, Any]:
        row = {k: self.params.get(k, "") for k in CELL_KEYS}
        extra = {k: v for k, v in self.params.items() if k not in CELL_KEYS}
        row["extra"] = json.dumps(extra, sort_keys=True) if extra else ""
        row["workload"] = self.workload
        return row

    def describe(self) -> str:
        parts = [f"{k}={v}" for k, v in self.params.items() if v not in ("", None)]
        return f"{self.workload} " + " ".join(parts)


@dataclass
class Options:
    out: Path
    passes: int = 2
    min_rounds: int = 5
    max_rounds: int = 200
    budget: float = 2.0
    seed: int = 2026
    arms: Optional[List[str]] = None
    memory_fraction: float = 0.8
    extra_env: Dict[str, Any] = field(default_factory=dict)
    resume: bool = False
    # The benchmark's script and arguments: with them, each cell runs in a new
    # process that lists the cells again from them; without, in this process.
    command: Optional[List[str]] = None


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


def _flatten(x: Any) -> List[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        out: List[torch.Tensor] = []
        for v in x:
            out.extend(_flatten(v))
        return out
    if isinstance(x, dict):
        out = []
        for k in sorted(x):
            out.extend(_flatten(x[k]))
        return out
    raise TypeError(f"cannot compare a result of type {type(x).__name__}")


def compare(
    result: Any, reference: Any, atol: float = ATOL, rtol: float = RTOL
) -> Tuple[bool, float, float, str]:
    """Elementwise ``|y - y_ref| <= atol + rtol * |y_ref|`` over every tensor.

    Returns ``(ok, max_abs_err, max_rel_err, detail)``. ``max_rel_err`` is the
    largest ``|y - y_ref| / (atol + rtol * |y_ref|)``: at most 1 when ``ok``.
    """
    ys, refs = _flatten(result), _flatten(reference)
    if len(ys) != len(refs):
        return (
            False,
            math.inf,
            math.inf,
            f"{len(ys)} tensors, reference has {len(refs)}",
        )
    worst_abs, worst_rel = 0.0, 0.0
    for i, (y, r) in enumerate(zip(ys, refs)):
        if y.layout != torch.strided:
            y = y.to_dense()
        if tuple(y.shape) != tuple(r.shape):
            return (
                False,
                math.inf,
                math.inf,
                f"tensor {i}: shape {tuple(y.shape)}, reference {tuple(r.shape)}",
            )
        y64 = y.detach().to(torch.float64)
        r64 = r.detach().to(torch.float64)
        if not torch.isfinite(y64).all():
            return False, math.inf, math.inf, f"tensor {i}: non-finite values"
        err = (y64 - r64).abs()
        bound = atol + rtol * r64.abs()
        if err.numel():
            worst_abs = max(worst_abs, float(err.max()))
            worst_rel = max(worst_rel, float((err / bound).max()))
    ok = worst_rel <= 1.0
    return ok, worst_abs, worst_rel, "" if ok else f"max |y - y_ref| = {worst_abs:.3g}"


U32 = 2.0**-24  # unit roundoff of float32
ETA32 = 2.0**-150  # half the smallest float32 subnormal: a product's underflow error


def gamma(n: Any) -> Any:
    """Higham's ``gamma_n = n u / (1 - n u)`` for float32: a sum of ``n`` products,
    each rounded, in any order, differs from the exact sum by at most
    ``gamma_n * sum |a_k b_k|`` (*Accuracy and Stability of Numerical Algorithms*,
    2nd ed., section 3.1). ``n`` may be an array."""
    import numpy as np

    nu = np.asarray(n, dtype=np.float64) * U32
    return nu / (1.0 - nu)


def rounding_bound(absref: Any, n_terms: Any) -> Any:
    """The largest error of a float32 sum of ``n_terms`` products whose absolute
    values sum to ``absref``: ``gamma_n * absref + 2 n eta``. With gradual underflow a
    product is ``(a b)(1 + delta) + eta`` with ``|eta| <= 2**-150`` (half the smallest
    subnormal) and an addition that underflows is exact (Higham, chapter 2, the model
    of arithmetic with underflow), so each of the ``n`` products adds at most
    ``(1 + gamma_n) eta <= 2 eta`` to the rounding bound. Without that term a correct
    entry below the smallest normal float32 (about 1.2e-38), which the hardware
    stores as a subnormal or as 0, fails the check."""
    import numpy as np

    n = np.asarray(n_terms, dtype=np.float64)
    return gamma(n) * absref + n * (2.0 * ETA32)


def within_rounding_bound(
    y: Any, ref: Any, absref: Any, n_terms: Any
) -> Tuple[bool, float, float]:
    """Check a float32 result entry by entry against ``|y - ref| <=
    rounding_bound(absref, n_terms)``, where ``ref`` is the product in float64,
    ``absref`` the same product of the operands' absolute values, and ``n_terms`` the
    number of products summed into each entry (broadcast against ``ref``). The bound
    holds for every order of summation, so it accepts every correct float32 kernel.
    Returns ``(ok, largest error, largest error / bound)``."""
    import numpy as np

    if isinstance(y, torch.Tensor):
        y = y.detach().to_dense().double().numpy()
    y64 = np.asarray(y, dtype=np.float64)
    bound = rounding_bound(absref, n_terms)
    err = np.abs(y64 - ref)
    tiny = np.finfo(np.float64).tiny
    ratio = float(np.max(err / np.maximum(bound, tiny))) if err.size else 0.0
    ok = bool(np.all(err <= bound + tiny)) and bool(np.all(np.isfinite(y64)))
    return ok, float(err.max(initial=0.0)), ratio


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def _cpu_model() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _physical_cores() -> Optional[int]:
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True
            ).stdout.strip()
            return int(out)
        cores = set()
        phys = core = None
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("physical id"):
                    phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":", 1)[1].strip()
                    cores.add((phys, core))
        return len(cores) or None
    except (OSError, ValueError):
        return None


def available_memory() -> Optional[int]:
    """Bytes of memory available to a new allocation, or None if unknown."""
    try:
        import psutil  # type: ignore[import-untyped]

        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for mod in (
        "numpy",
        "scipy",
        "torch_geometric",
        "torch_sparse",
        "ogb",
        "torchvision",
        "transformers",
    ):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            out[mod] = None
    return out


def environment(argv: Sequence[str]) -> Dict[str, Any]:
    import scorch

    def git(*args: str) -> Optional[str]:
        """The output of a git command in the repository, or None when the tree is
        not a git checkout (an exported copy) or git is not installed."""
        try:
            done = subprocess.run(
                ["git", "-C", str(REPO), *args], capture_output=True, text=True
            )
        except OSError:
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no") if commit else None

    return {
        "cpu": _cpu_model(),
        "machine": platform.machine(),
        "os": platform.platform(),
        "physical_cores": _physical_cores(),
        "logical_cores": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_mkl": bool(torch.backends.mkl.is_available()),
        "scorch": getattr(scorch, "__version__", "unknown"),
        "scorch_file": scorch.__file__,
        "git_commit": commit,
        "git_tree_modified": None if status is None else bool(status),
        "libraries": _versions(),
        "argv": list(argv),
        "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def _summary(times: List[float]) -> Dict[str, float]:
    if len(times) > 1:
        q = statistics.quantiles(times, n=4, method="inclusive")
    else:
        q = [times[0]] * 3
    return {
        "rounds": len(times),
        "median_s": statistics.median(times),
        "p25_s": q[0],
        "p75_s": q[2],
        "min_s": min(times),
    }


class Writer:
    """Appends rows to ``results.csv`` and flushes each one, so an interrupted run
    keeps every finished row."""

    def __init__(self, path: Path, append: bool = False) -> None:
        self.path = path
        self.statuses: List[str] = []
        if append and path.exists():
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != FIELDS:
                    raise ValueError(f"{path}: columns differ from this harness's")
                self.existing = list(reader)
            self.statuses = [r["status"] for r in self.existing]
            self._f = open(path, "a", newline="", buffering=1)
            self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        else:
            self.existing = []
            self._f = open(path, "w", newline="", buffering=1)
            self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
            self._w.writeheader()

    def row(
        self,
        cell: Cell,
        arm_name: str,
        label: str,
        baseline: bool,
        pass_no: int,
        **values: Any,
    ) -> None:
        r: Dict[str, Any] = {k: "" for k in FIELDS}
        r.update(cell.key())
        r.update(arm=arm_name, label=label, baseline=int(baseline), **{"pass": pass_no})
        r.update(values)
        self._w.writerow(r)
        self._f.flush()
        self.statuses.append(str(r["status"]))

    def close(self) -> None:
        self._f.close()


def _message(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".replace("\n", " ")
    return text[:500]


def _run_cell(
    cell: Cell,
    pass_no: int,
    opts: Options,
    writer: Writer,
    checked: Dict[Tuple[str, str], Tuple[str, float, float, str]],
    stage: Callable[..., None] = lambda what, arm=None: None,
) -> None:
    # stage(what, arm) announces each step, so that the harness's process can tell
    # which step a cell's process was in if the operating system ends it.
    arms = [a for a in cell.arms if opts.arms is None or a.name in opts.arms]
    if not arms:
        return
    print(f"[pass {pass_no}] {cell.describe()}", flush=True)
    try:
        stage("load")
        t0 = time.perf_counter()
        inputs = cell.load()
        print(f"  inputs loaded in {time.perf_counter() - t0:.2f} s", flush=True)
    except Unsupported as exc:  # the cell does not apply to these inputs
        for arm in arms:
            writer.row(
                cell,
                arm.name,
                arm.label,
                arm.baseline,
                pass_no,
                status="unsupported",
                detail=str(exc)[:500],
            )
        print(f"  unsupported: {exc}", flush=True)
        return
    except Exception as exc:  # noqa: BLE001 - recorded as rows
        for arm in arms:
            writer.row(
                cell,
                arm.name,
                arm.label,
                arm.baseline,
                pass_no,
                status="error",
                detail="loading inputs: " + _message(exc),
            )
        print(f"  ERROR loading inputs: {_message(exc)}", flush=True)
        traceback.print_exc()
        return
    avail = available_memory()
    ready: Dict[str, Callable[[], Any]] = {}
    info: Dict[str, Dict[str, Any]] = {}
    labels = {a.name: (a.label, a.baseline) for a in arms}
    reference: Any = None
    ref_error: Optional[str] = None
    cell_id = json.dumps(cell.key(), sort_keys=True)

    for arm in arms:
        if (
            arm.memory_bytes is not None
            and avail is not None
            and arm.memory_bytes > opts.memory_fraction * avail
        ):
            writer.row(
                cell,
                arm.name,
                arm.label,
                arm.baseline,
                pass_no,
                status="skipped_memory",
                detail=f"needs about {arm.memory_bytes / 2**30:.1f} GiB, "
                f"{avail / 2**30:.1f} GiB available",
            )
            print(f"  {arm.label}: skipped (memory)", flush=True)
            continue
        try:
            stage("arm", arm.name)
            t0 = time.perf_counter()
            fn = arm.prepare(inputs)
            setup = time.perf_counter() - t0
            t0 = time.perf_counter()
            out = fn()
            first = time.perf_counter() - t0
        except Unsupported as exc:
            writer.row(
                cell,
                arm.name,
                arm.label,
                arm.baseline,
                pass_no,
                status="unsupported",
                detail=str(exc)[:500],
            )
            print(f"  {arm.label}: unsupported ({exc})", flush=True)
            continue
        except Exception as exc:  # noqa: BLE001 - recorded as a row
            writer.row(
                cell,
                arm.name,
                arm.label,
                arm.baseline,
                pass_no,
                status="error",
                detail=_message(exc),
            )
            print(f"  {arm.label}: ERROR {_message(exc)}", flush=True)
            traceback.print_exc()
            continue

        key = (cell_id, arm.name)
        if key not in checked:
            if reference is None and ref_error is None:
                try:
                    stage("reference")
                    reference = cell.reference(inputs)
                except Exception as exc:  # noqa: BLE001
                    ref_error = _message(exc)
                    traceback.print_exc()
            if ref_error is not None:
                checked[key] = ("error", math.nan, math.nan, "reference: " + ref_error)
            else:
                stage("check", arm.name)
                if cell.check is not None:
                    ok, aerr, rerr, detail = cell.check(out, reference)
                else:
                    ok, aerr, rerr, detail = compare(
                        out, reference, cell.atol, cell.rtol
                    )
                checked[key] = ("ok" if ok else "wrong_result", aerr, rerr, detail)
        status, aerr, rerr, detail = checked[key]
        del out
        if status != "ok":
            writer.row(
                cell,
                arm.name,
                arm.label,
                arm.baseline,
                pass_no,
                status=status,
                detail=detail,
                first_call_s=first,
                setup_s=setup,
                max_abs_err=aerr,
                max_rel_err=rerr,
            )
            print(f"  {arm.label}: {status.upper()} {detail}", flush=True)
            continue
        ready[arm.name] = fn
        info[arm.name] = {
            "first_call_s": first,
            "setup_s": setup,
            "max_abs_err": aerr,
            "max_rel_err": rerr,
        }
    reference = None

    if cell.aa_of is not None and cell.aa_of in ready:
        aa = f"{cell.aa_of}_aa"
        ready[aa] = ready[cell.aa_of]
        info[aa] = dict(info[cell.aa_of])
        label, _ = labels[cell.aa_of]
        labels[aa] = (f"{label} (A/A)", False)

    stage("timing")
    times = {name: [] for name in ready}
    failed: Dict[str, str] = {}
    try:
        for name, fn in list(ready.items()):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                failed[name] = _message(exc)
                del ready[name]
        seed = zlib.crc32(f"{opts.seed}|{pass_no}|{cell_id}".encode())
        rng = random.Random(seed)
        order = list(ready)
        rounds = 0
        while ready and rounds < opts.max_rounds:
            if rounds >= opts.min_rounds and all(
                sum(times[n]) >= opts.budget for n in ready
            ):
                break
            rng.shuffle(order)
            for name in list(order):
                if name not in ready:
                    continue
                t0 = time.perf_counter()
                try:
                    ready[name]()
                except Exception as exc:  # noqa: BLE001
                    failed[name] = _message(exc)
                    del ready[name]
                    order.remove(name)
                    continue
                times[name].append(time.perf_counter() - t0)
            rounds += 1
    finally:
        for name in times:
            label, baseline = labels[name]
            if name in failed:
                writer.row(
                    cell,
                    name,
                    label,
                    baseline,
                    pass_no,
                    status="error",
                    detail=failed[name],
                    **info[name],
                )
                print(f"  {label}: ERROR {failed[name]}", flush=True)
            elif times[name]:
                s = _summary(times[name])
                writer.row(
                    cell, name, label, baseline, pass_no, status="ok", **info[name], **s
                )
                print(
                    f"  {label:<28} median {s['median_s'] * 1e3:10.3f} ms  "
                    f"({s['rounds']} rounds)",
                    flush=True,
                )
        ready.clear()
        del inputs
        gc.collect()


# ---------------------------------------------------------------------------
# One process per cell
# ---------------------------------------------------------------------------

# Set in a cell's process: the cell, pass and arms to run, the checks already made
# in earlier passes, and the pipe that takes its rows to the harness's process.
CELL_REQUEST = "SCORCH_BENCH_CELL"

_STAGES = {
    "start": "starting",
    "load": "loading the inputs",
    "arm": "preparing the arm and calling it once",
    "check": "checking the arm's result",
    "reference": "computing the float64 reference",
    "timing": "timing the arms",
}


def _oom_kills() -> Optional[int]:
    """The processes of this process's cgroup that an out-of-memory killer has
    ended so far (Linux, cgroup v2), or None where the count cannot be read."""
    try:
        with open("/proc/self/cgroup") as f:
            group = next(line[3:].strip() for line in f if line.startswith("0::"))
        events = Path("/sys/fs/cgroup", group.lstrip("/"), "memory.events")
        lines = events.read_text().splitlines()
    except (OSError, StopIteration):
        return None
    for line in lines:
        name, _, value = line.partition(" ")
        if name == "oom_kill":
            return int(value)
    return None


def _cell_process(
    cell: Cell,
    pass_no: int,
    opts: Options,
    writer: Writer,
    checked: Dict[Tuple[str, str], Tuple[str, float, float, str]],
) -> None:
    """Run one cell in a new process started with ``opts.command``.

    The process sends its rows, the checks it makes and the step it is in over a
    pipe, and this process writes the rows. If the process ends before the cell is
    done, the arm it was preparing gets a row that says so and the cell runs again
    in a new process for the arms without rows; if it ended in any other step,
    every arm without a row gets that row.
    """
    assert opts.command is not None
    cell_id = json.dumps(cell.key(), sort_keys=True)
    labels = {a.name: (a.label, a.baseline) for a in cell.arms}
    wanted = [a.name for a in cell.arms if opts.arms is None or a.name in opts.arms]
    if cell.aa_of in wanted:
        label, _ = labels[cell.aa_of]
        labels[f"{cell.aa_of}_aa"] = (f"{label} (A/A)", False)
    written: set = set()
    # The process imports what this one would: the same scorch, examples and bench.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    while True:
        remaining = [a for a in wanted if a not in written]
        if not remaining:
            return
        request = {
            "key": _row_key(cell.key()),
            "pass": pass_no,
            "arms": remaining,
            "checked": {a: list(v) for (c, a), v in checked.items() if c == cell_id},
        }
        stage: Tuple[str, Optional[str]] = ("start", None)
        refusal = ""
        kills = _oom_kills()
        read_fd, write_fd = os.pipe()
        request["fd"] = write_fd
        env[CELL_REQUEST] = json.dumps(request)
        try:
            proc = subprocess.Popen(
                [sys.executable, *opts.command], env=env, pass_fds=(write_fd,)
            )
        except BaseException:
            os.close(read_fd)
            raise
        finally:
            os.close(write_fd)
        for message in _messages(read_fd, proc):
            if "row" in message:
                arm, label, baseline, values = message["row"]
                writer.row(cell, arm, label, baseline, pass_no, **values)
                written.add(arm)
            elif "checked" in message:
                arm, value = message["checked"]
                checked[(cell_id, arm)] = tuple(value)
            elif "stage" in message:
                stage = tuple(message["stage"])
            elif "refusal" in message:
                refusal = message["refusal"]
        code = proc.wait()
        if code == 0 and not refusal:
            status = "error"
            why = "the cell's process wrote no row for this arm"
        elif refusal:
            status, why = "error", refusal
        else:
            ended = _oom_kills()
            if kills is not None and ended is not None and ended > kills:
                status = "skipped_memory"
                why = "the out-of-memory killer ended the cell's process"
            elif code < 0:
                status = "error"
                why = f"the cell's process was ended by {_signal_name(-code)}"
            else:
                status = "error"
                why = f"the cell's process exited with status {code}"
            why += f" while {_STAGES[stage[0]]}"
        what, arm = stage
        names = [a for a in remaining if a not in written]
        if code != 0 and not refusal and what in ("arm", "check") and arm in names:
            names = [arm]  # then the cell runs again for its other arms
        if code != 0 and what in ("arm", "check", "timing") and cell.aa_of in names:
            names.append(f"{cell.aa_of}_aa")  # the A/A arm runs with its arm
        for name in names:
            label, baseline = labels[name]
            writer.row(cell, name, label, baseline, pass_no, status=status, detail=why)
            written.add(name)
            print(f"  {label}: {status.upper()} ({why})", flush=True)


def _messages(fd: int, proc: subprocess.Popen) -> Iterator[Dict[str, Any]]:
    """The JSON lines a cell's process sends on ``fd``, until it exits. (A process it
    started may still hold the pipe open, so its end is not awaited.)"""
    buffer = b""
    try:
        while True:
            if select.select([fd], [], [], 1.0)[0]:
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    return
                *lines, buffer = (buffer + chunk).split(b"\n")
                for line in lines:
                    yield json.loads(line)
            elif proc.poll() is not None:
                return
    finally:
        os.close(fd)


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


class _PipeWriter:
    """``Writer.row`` in a cell's process: sends the row to the harness's process."""

    def __init__(self, send: Callable[..., None]) -> None:
        self.send = send

    def row(
        self,
        cell: Cell,
        arm_name: str,
        label: str,
        baseline: bool,
        pass_no: int,
        **values: Any,
    ) -> None:
        self.send(row=[arm_name, label, bool(baseline), values])


class _SentChecks(dict):
    """The checks of a cell's arms in a cell's process. Each new one is also sent to
    the harness's process, so that the cell's next pass does not check it again."""

    def __init__(self, send: Callable[..., None], cell_id: str, known: Dict) -> None:
        super().__init__({(cell_id, a): tuple(v) for a, v in known.items()})
        self.send = send

    def __setitem__(self, key: Tuple[str, str], value: Tuple) -> None:
        super().__setitem__(key, value)
        self.send(checked=[key[1], list(value)])


def _serve_cell(
    cells: Sequence[Cell] | Callable[[], Iterator[Cell]],
    opts: Options,
    request: Dict[str, Any],
) -> int:
    """In a cell's process: run the cell that ``_cell_process`` asked for."""
    if sys.platform.startswith("linux"):
        try:  # if memory runs out, the kernel then ends this process first
            with open("/proc/self/oom_score_adj", "w") as f:
                f.write("1000")
        except OSError:
            pass
    os.set_inheritable(request["fd"], False)  # processes this one starts lack it
    pipe = os.fdopen(request["fd"], "w")

    def send(**message: Any) -> None:
        pipe.write(json.dumps(message) + "\n")
        pipe.flush()

    listed = cells() if callable(cells) else cells
    found = [c for c in listed if _row_key(c.key()) == request["key"]]
    if len(found) != 1:
        send(refusal=f"{len(found)} cells of the listed cells have this cell's key")
        pipe.close()
        return 2
    cell = found[0]
    opts.arms = request["arms"]
    cell_id = json.dumps(cell.key(), sort_keys=True)
    _run_cell(
        cell,
        request["pass"],
        opts,
        _PipeWriter(send),  # type: ignore[arg-type]
        _SentChecks(send, cell_id, request["checked"]),
        stage=lambda what, arm=None: send(stage=[what, arm]),
    )
    pipe.close()
    return 0


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def add_arguments(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("measurement")
    g.add_argument(
        "--out",
        help="result directory (default: bench/results/" "<workload>/<UTC time>)",
    )
    g.add_argument(
        "--data-dir",
        help="dataset directory (default: $SCORCH_DATA_DIR " "or ~/.cache/scorch/data)",
    )
    g.add_argument("--passes", type=int, default=2)
    g.add_argument("--min-rounds", type=int, default=5)
    g.add_argument("--max-rounds", type=int, default=200)
    g.add_argument(
        "--budget",
        type=float,
        default=2.0,
        help="seconds of timed calls per arm and cell (default 2)",
    )
    g.add_argument("--seed", type=int, default=2026)
    g.add_argument(
        "--threads",
        type=int,
        help="threads for PyTorch and Scorch (default: PyTorch's default)",
    )
    g.add_argument("--arms", nargs="+", help="run only these arms")
    g.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run in --out: skip every cell whose rows for "
        "a pass are already written",
    )
    g.add_argument(
        "--smoke",
        action="store_true",
        help="small synthetic inputs, one pass of one round: checks that "
        "every arm runs and agrees with the reference",
    )
    g.add_argument(
        "--in-process",
        action="store_true",
        help="run every cell in this process, not each in a new one (for a "
        "debugger or profiler)",
    )


def options(
    args: argparse.Namespace,
    workload: str,
    script: Optional[str] = None,
    argv: Optional[Sequence[str]] = None,
) -> Options:
    """The run's options from the parsed arguments. With ``script`` (the benchmark's
    file) and ``argv`` (its arguments, by default ``sys.argv[1:]``), each cell runs
    in a new process started with them, unless ``--in-process`` is given."""
    if args.threads:
        import scorch

        scorch.set_num_threads(args.threads)
    if args.out:
        out = Path(args.out)
    else:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        out = RESULTS_ROOT / workload / stamp
    command = None
    if script is not None and not args.in_process:
        command = [str(Path(script).resolve())]
        command += sys.argv[1:] if argv is None else list(argv)
        if not args.out:  # the cells' processes use this run's directory
            command += ["--out", str(out)]
    if args.smoke:
        return Options(
            out=out,
            passes=1,
            min_rounds=1,
            max_rounds=1,
            budget=0.0,
            seed=args.seed,
            arms=args.arms,
            command=command,
        )
    if args.resume and not args.out:
        raise SystemExit("--resume needs --out, the directory of the run to continue")
    return Options(
        out=out,
        passes=args.passes,
        min_rounds=args.min_rounds,
        max_rounds=args.max_rounds,
        budget=args.budget,
        seed=args.seed,
        arms=args.arms,
        resume=args.resume,
        command=command,
    )


def _row_key(values: Dict[str, Any]) -> str:
    return json.dumps(
        {k: str(values[k]) for k in ("workload",) + CELL_KEYS + ("extra",)}
    )


def _done(existing: List[Dict[str, str]]) -> Dict[Tuple[str, str], set]:
    """The arms with a row, per (cell, pass), in an earlier run's rows."""
    done: Dict[Tuple[str, str], set] = {}
    for r in existing:
        done.setdefault((_row_key(r), r["pass"]), set()).add(r["arm"])
    return done


def run(
    cells: Sequence[Cell] | Callable[[], Iterator[Cell]],
    opts: Options,
    argv: Optional[Sequence[str]] = None,
) -> int:
    """Measure ``cells`` and return the process exit status (0, or 1 if any row
    is ``error`` or ``wrong_result``).

    ``cells`` may be a function returning a fresh iterator of cells, so that each
    pass builds its inputs again and a cell's data is released before the next.
    In a cell's process (see ``Options.command``), runs only the cell it was
    started for and returns 0.
    """
    request = os.environ.pop(CELL_REQUEST, None)
    if request is not None:
        return _serve_cell(cells, opts, json.loads(request))
    opts.out.mkdir(parents=True, exist_ok=True)
    env_path = opts.out / "environment.json"
    now = environment(sys.argv if argv is None else argv)
    if opts.resume and env_path.exists():
        env = json.loads(env_path.read_text())
        if env.get("git_commit") != now.get("git_commit"):
            raise SystemExit(
                f"--resume: {opts.out} was measured at commit {env.get('git_commit')}, "
                f"this tree is at {now.get('git_commit')}"
            )
        env.setdefault("resumed_utc", []).append(now["start_utc"])
    else:
        env = now
        env.update(opts.extra_env)
    env_path.write_text(json.dumps(env, indent=2) + "\n")
    writer = Writer(opts.out / "results.csv", append=opts.resume)
    done = _done(writer.existing)
    print(
        f"Writing {opts.out}  ({env['cpu']}, {env['torch_threads']} threads)",
        flush=True,
    )
    checked: Dict[Tuple[str, str], Tuple[str, float, float, str]] = {}

    def cell_list() -> List[Cell]:
        return list(cells() if callable(cells) else cells)

    try:
        for pass_no in range(1, opts.passes + 1):
            listed = cell_list()
            if pass_no % 2 == 0:
                listed.reverse()
            for cell in listed:
                wanted = {
                    a.name
                    for a in cell.arms
                    if opts.arms is None or a.name in opts.arms
                }
                if wanted <= done.get((_row_key(cell.key()), str(pass_no)), set()):
                    continue
                if opts.command is None:
                    _run_cell(cell, pass_no, opts, writer, checked)
                else:
                    _cell_process(cell, pass_no, opts, writer, checked)
    finally:
        writer.close()
        env["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        env_path.write_text(json.dumps(env, indent=2) + "\n")
    bad = [s for s in writer.statuses if s in ("error", "wrong_result")]
    print(
        f"Done: {len(writer.statuses)} rows, {len(bad)} error or wrong_result. "
        f"Results in {opts.out}",
        flush=True,
    )
    return 1 if bad else 0
