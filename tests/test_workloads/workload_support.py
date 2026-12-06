"""Helpers for the tests of examples/ and bench/workloads/."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[2]


def load_example(workload: str, module: str) -> ModuleType:
    """Import ``examples/<workload>/<module>.py`` under the name the benchmarks use."""
    name = f"scorch_examples.{workload}.{module}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, REPO / "examples" / workload / f"{module}.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def bench_module(name: str, directory: str = "workloads") -> ModuleType:
    """Import ``bench/<name>.py`` (``harness``, ``report``) or
    ``bench/<directory>/<name>.py``."""
    for path in (str(REPO / "bench"), str(REPO / "bench" / directory)):
        if path not in sys.path:
            sys.path.insert(0, path)
    return importlib.import_module(name)
