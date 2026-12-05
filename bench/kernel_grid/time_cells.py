"""Time the captured kernels of each grid cell side by side, in one process.

usage: python time_cells.py <out_dir> <process index> <types tree> [<part> <parts>]

Reads every capture.*.jsonl in <out_dir>.  For each cell (pair, size, fill) whose captures are
correct it loads every kernel ``.so`` a variant's route called twice, from two copies of the
captured file: ``<out_dir>/primary/<process>/<its SHA-256>/<its file name>`` and
``<out_dir>/aa/<process>/<its SHA-256>/<its file name>``, which the loader maps as separate
images (the second is the A/A control); and calls each module's ``evaluate`` with the
arguments production passed it (``capture.py``).  Each copy must have the SHA-256 the capture
recorded before it is loaded, and a copy is made only from a captured file that still has it.
One directory per digest gives two libraries with one file name (built from one source with
other flags, or by another compiler, or written to one path one after the other) a copy
each, and a copy left by an earlier run is checked like a new one.  A loaded copy is kept
for the process under its path, which names its digest, together with the kind and function
it was loaded as; a capture that asks for that copy as another kind or function is refused.
A route that ran several kernels for the operation (a conversion of an operand or of the
result beside the program's own kernel) is timed as all of them, called in order.  No Scorch tree is imported, so kernels built by different trees run in one process on
the same machine state.  The one exception is the ``scorch_ops`` extension of
<types tree>, loaded by path before any kernel: a generated kernel returns the C++ ``Tensor``
struct of ``csrc/header.h``, and ``scorch_ops`` registers its Python type, as it does in
production.  ``run_host.sh`` requires the two trees to define those structs identically.

Each kernel is loaded the way its tree loads it (``kind`` in the capture): a library with
the C interface of ``csrc/kernel_abi.h`` through that same ``scorch_ops``'s
``load_generated_kernel``, which converts and validates the arguments and builds the result
as production does; a Torch extension module an older tree built through Python's extension
import.  A capture without ``kind`` predates C-interface kernels and is an extension module.
``load_generated_kernel`` takes the function names it accepts from the second version of its
binding on; the first takes the path alone, and the function name the library
exports is then checked here.
``run_host.sh`` requires every tree that builds C-interface kernels to share <types tree>'s
interface version, which ``load_generated_kernel`` also checks per library.

Each round visits every arm once, in an order drawn afresh from a seeded generator, and times a
batch of ``calls`` back-to-back calls with ``time.perf_counter_ns``.  ``calls`` is set once per
cell from the slowest arm's warm call so that a batch lasts at least ``BATCH_NS`` and is the same
for every arm; an arm slower than ``BATCH_NS`` is called once per round (a route that converts
a 2000 x 2000 operand takes about half a second, and three calls of it per round would triple
the run for no narrower an interval).  Before timing, each copy's result must equal its
primary's exactly, so a module that loaded another kernel, or a kernel that carries state
between calls, is caught and its cell skipped.

Arms: each captured variant and its copy, and one positive control: the first variant called
twice per counted call, which the analysis must report as a regression (``analyze.py``).

One JSON line per (cell, arm, round): <out_dir>/times.<process>.<part>.jsonl.
"""

from __future__ import annotations

import gc
import glob
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict

import torch

ROUNDS = int(os.environ.get("GRID_ROUNDS", "21"))
BATCH_NS = int(os.environ.get("GRID_BATCH_NS", "2000000"))
MAX_CALLS = 2000

LOADED: dict = {}
SCORCH_OPS: dict = {"module": None}
KINDS = ("scorch_kernel_abi", "python_extension")


def sha256(path: str) -> str:
    with open(path, "rb") as library:
        return hashlib.sha256(library.read()).hexdigest()


def copy_of(kernel: dict, copy_dir: str) -> str:
    """A copy of the captured library: ``<copy_dir>/<its SHA-256>/<its file name>``, made
    from the captured file if absent or not the captured library, and checked against the
    capture's digest. The file name stays the library's (a Python extension's module name
    is its stem); the directory keeps libraries that share it apart."""

    path, digest = kernel["kernel"], kernel["sha256"]
    directory = os.path.join(copy_dir, digest)
    os.makedirs(directory, exist_ok=True)
    target = os.path.join(directory, os.path.basename(path))
    if not os.path.isfile(target) or sha256(target) != digest:
        if sha256(path) != digest:
            raise RuntimeError(f"{path} is no longer the captured library {digest}")
        # Written beside the target and renamed over it, so no reader sees part of it.
        partial = f"{target}.{os.getpid()}.partial"
        shutil.copyfile(path, partial)
        os.replace(partial, target)
    if sha256(target) != digest:
        raise RuntimeError(f"the copy {target} is not the captured library {digest}")
    return target


def load_c_interface(target: str, function: str):
    """``target`` through <types tree>'s ``load_generated_kernel``, accepting only
    ``function``: the binding refuses another name itself from its second version on; the
    first one takes the path alone, so the name is checked here."""

    loader = SCORCH_OPS["module"].load_generated_kernel
    try:
        takes_functions = "functions" in inspect.signature(loader).parameters
    except (TypeError, ValueError):  # a pybind11 function: its doc's first line
        takes_functions = "functions" in (loader.__doc__ or "").split("\n", 1)[0]
    if takes_functions:
        module = loader(target, [function])
    else:
        module = loader(target)
        if module.function_name != function:
            raise RuntimeError(
                f"{target} exports {module.function_name!r}, not the captured {function!r}"
            )
    assert module.path == target, (module.path, target)
    return module


def load(kernel: dict, copy_dir: str):
    """The captured ``kernel`` loaded as its tree loads it, from its copy under
    ``copy_dir`` (``copy_of``): ``main`` loads one copy per arm, each a separate image.

    A copy is loaded once per process and kept under its path, which names its digest. A
    later capture that asks for it again gets the same module only as the same kind and
    function; another is refused, since the loaded image cannot be either."""

    kind = kernel.get("kind", "python_extension")
    assert kind in KINDS, kernel
    identity = (kind, kernel.get("function"))
    target = copy_of(kernel, copy_dir)
    if target in LOADED:
        module, loaded_as = LOADED[target]
        if loaded_as != identity:
            raise RuntimeError(
                f"{target} is loaded as {loaded_as}, not as the captured {identity}"
            )
        return module
    if kind == "scorch_kernel_abi":
        module = load_c_interface(target, kernel["function"])
    else:
        name = os.path.basename(target).split(".")[0]
        spec = importlib.util.spec_from_file_location(name, target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    LOADED[target] = (module, identity)
    return module


def scorch_ops_path(tree: str) -> str:
    """The compiled ``scorch_ops`` of ``tree``.

    A tree that compiles it on first import (``src/scorch/_core/_native.py``, or
    ``src/scorch/_native.py`` in trees from before the implementation moved to
    ``scorch._core``) keeps it in Scorch's cache, under a name only its loader computes,
    so a child process with the tree on its path imports it (compiling it if the capture
    step did not) and prints where it is; this process stays without ``scorch``. An
    older tree has it built in place, in ``src``."""

    package = os.path.join(tree, "src", "scorch")
    if any(
        os.path.isfile(os.path.join(package, *parts))
        for parts in (("_core", "_native.py"), ("_native.py",))
    ):
        environment = dict(os.environ, PYTHONPATH=os.path.join(tree, "src"))
        completed = subprocess.run(
            [sys.executable, "-c", "import scorch_ops; print(scorch_ops.__file__)"],
            env=environment, cwd=tree, capture_output=True, text=True, check=True)
        return completed.stdout.strip().splitlines()[-1]
    paths = glob.glob(os.path.join(tree, "src", "scorch_ops*.so"))
    assert len(paths) == 1, paths
    return paths[0]


def register_result_types(types_tree: str):
    """Load <types tree>'s ``scorch_ops`` by path: it registers the kernels' ``Tensor`` type
    and loads the C-interface kernels."""

    paths = [scorch_ops_path(types_tree)]
    spec = importlib.util.spec_from_file_location("scorch_ops", paths[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "Tensor") and "scorch" not in sys.modules
    SCORCH_OPS["module"] = module
    return paths[0]


def as_dense(value):
    """A kernel's raw result as one float64 tensor, for the cross-arm check."""

    # torch.Tensor first: it has a ``storage`` method of its own.
    if isinstance(value, torch.Tensor):
        return value.to(torch.float64).reshape(-1)
    if hasattr(value, "storage"):  # the C++ Tensor struct: index arrays, then values
        storage = value.storage
        return as_dense([*storage.index.mode_indices, storage.value])
    if isinstance(value, (list, tuple)):
        parts = [as_dense(v) for v in value]
        return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float64)
    return torch.tensor([float(value)], dtype=torch.float64)


def route(steps):
    """One counted call of an arm: every kernel call of the route, in order."""

    def run():
        result = None
        for call, args in steps:
            result = call(*args)
        return result

    return run


def main():
    out_dir, process, types_tree = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    part, parts = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
    types_from = register_result_types(types_tree)
    captures = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(out_dir, "capture.*.jsonl"))):
        for line in open(path):
            record = json.loads(line)
            if "key" not in record or record.get("outcome") != "correct":
                continue
            if not record.get("kernel"):
                continue
            arm = f"{record['variant']}@{record['label']}"
            captures[record["key"]][arm] = record
    keys = sorted(k for k, arms in captures.items() if len(arms) >= 2)
    out = open(os.path.join(out_dir, f"times.{process}.{part}.jsonl"), "a")
    out.write(json.dumps(dict(result_types_from=types_from, process=process)) + "\n")
    generator = torch.Generator().manual_seed(1000 * process + part)
    primary_dir = os.path.join(out_dir, "primary", str(process))
    copy_dir = os.path.join(out_dir, "aa", str(process))
    gc.disable()
    for index, key in enumerate(keys):
        if index % parts != part:
            continue
        arms_records = captures[key]
        names = sorted(arms_records)
        arms = []
        for name in names:
            record = arms_records[name]
            loaded = [
                (kernel, torch.load(kernel["args"], weights_only=False))
                for kernel in record["kernels"]
            ]
            primary = route(
                [(load(kernel, primary_dir).evaluate, args) for kernel, args in loaded]
            )
            twin = route(
                [(load(kernel, copy_dir).evaluate, args) for kernel, args in loaded]
            )
            arms.append((name, primary, record))
            arms.append((name + "#aa", twin, record))
        first_name, first_call, first_record = arms[0]

        def doubled(_call=first_call):
            _call()
            return _call()

        arms.append((first_name + "#x2", doubled, first_record))
        # Each copy must return exactly what its primary returns: a module that loaded
        # another kernel, or state carried between calls, fails here and the cell is
        # skipped.  Different variants may store different arrays for one result (a
        # sparse result may keep the exact zeros its loops visit), so across variants
        # only the stored-array lengths are recorded, not compared.
        outputs = {name: as_dense(call()) for name, call, _ in arms}
        broken = [
            name
            for name in outputs
            if name.endswith("#aa")
            and not torch.equal(outputs[name], outputs[name[: -len("#aa")]])
        ]
        if broken:
            out.write(
                json.dumps(dict(key=key, skipped="copy differs", arms=broken)) + "\n"
            )
            continue
        mismatched = sorted(
            name for name in outputs if outputs[name].shape != outputs[first_name].shape
        )
        # Calibrate one batch length for every arm from the slowest warm call.
        slowest = 0
        for name, call, _ in arms:
            for _ in range(2):
                call()
            started = time.perf_counter_ns()
            call()
            slowest = max(slowest, time.perf_counter_ns() - started)
        calls = max(1, min(MAX_CALLS, -(-BATCH_NS // max(slowest, 1))))
        for round_index in range(ROUNDS):
            order = torch.randperm(len(arms), generator=generator).tolist()
            for position, arm_index in enumerate(order):
                name, call, record = arms[arm_index]
                started = time.perf_counter_ns()
                for _ in range(calls):
                    call()
                elapsed = time.perf_counter_ns() - started
                out.write(
                    json.dumps(
                        dict(
                            key=key,
                            name=record["name"],
                            dtype=record["dtype"],
                            why=record["why"],
                            size=record["size"],
                            fill=record["fill"],
                            arm=name,
                            process=process,
                            round=round_index,
                            position=position,
                            calls=calls,
                            kernel_calls=len(record["kernels"]),
                            ns_per_call=elapsed / calls,
                            mismatched=mismatched,
                        )
                    )
                    + "\n"
                )
        out.flush()
        gc.collect()
    out.write(
        json.dumps({"part_done": part, "parts": parts, "process": process}) + "\n"
    )


if __name__ == "__main__":
    main()
