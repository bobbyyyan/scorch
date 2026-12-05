"""The kernel grid's replay loads the libraries its capture recorded, and their copies.

``bench/kernel_grid/time_cells.py`` times each captured kernel from two copies of it, the
second being the A/A control. A copy is ``<directory>/<SHA-256>/<file name>`` and must have
the digest the capture recorded before it is loaded: two libraries with one file name (one
source built with other flags, by another compiler, or written to one path one after the
other) then get a copy each, and a copy an earlier run left is checked like a new one. A
loaded copy is kept under its path with the kind and function it was loaded as, and a
capture asking for it as another is refused. Each library is loaded as its tree
loads it: a C-interface library through ``scorch_ops.load_generated_kernel``, whose first
version takes the path alone, and a Torch extension module an older tree built
through Python's import machinery (here a Python module stands in for one: the replay
loads both the same way).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import types
from pathlib import Path

import pytest
import torch

import scorch_ops
from scorch import STensor
from scorch._core.compiler.cin import ForAll, IndexVar, TensorAssign, TensorVar
from scorch._core.compiler.cin_lowerer import CINLowerer
from scorch._core.compiler.codegen import LLIRLowerer
from tests.test_scorch.generated_kernel_support import build_generated_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench" / "kernel_grid"))
import time_cells  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_kernel_text(source_name: str) -> str:
    """A dense vector copy whose input is named ``source_name``: the name is in the
    library's interface table, so two names give two libraries with equal results."""

    i = IndexVar("i")
    source = TensorVar(source_name, fmt="d", dtype=torch.float32)
    out = TensorVar("out", fmt="d", dtype=torch.float32)
    statement = ForAll(i, TensorAssign(out[i], source[i]))
    return LLIRLowerer().lower_llir(CINLowerer().lower_IndexStmt(statement))


@pytest.fixture
def replay(monkeypatch: pytest.MonkeyPatch):
    """time_cells with this tree's scorch_ops and nothing loaded yet."""

    monkeypatch.setattr(time_cells, "LOADED", {})
    monkeypatch.setitem(time_cells.SCORCH_OPS, "module", scorch_ops)
    return time_cells


@pytest.fixture
def two_libraries_one_name(tmp_path: Path):
    """Two different libraries with equal results, each captured as ``kernel_same.so``
    in a directory of its own, as two builds of one kernel name are."""

    captured = []
    for directory, source_name in (("one", "x"), ("two", "y")):
        built = Path(
            build_generated_kernel(
                _copy_kernel_text(source_name), name=f"replay_{source_name}"
            ).path
        )
        path = tmp_path / directory / "kernel_same.so"
        path.parent.mkdir()
        shutil.copyfile(built, path)
        captured.append(
            dict(
                kernel=str(path),
                kind="scorch_kernel_abi",
                function="evaluate",
                sha256=_sha256(path),
            )
        )
    assert captured[0]["sha256"] != captured[1]["sha256"]
    return captured


def _run(module) -> torch.Tensor:
    values = STensor.from_torch(torch.tensor([1.0, -2.0, 3.5]))
    result = module.evaluate([3], [3], values.index.mode_indices, values.values)
    return result.storage.value


def test_two_libraries_with_one_name_each_get_their_own_copy(
    replay, two_libraries_one_name, tmp_path: Path
) -> None:
    primary_dir, copy_dir = str(tmp_path / "primary" / "0"), str(tmp_path / "aa" / "0")
    copies = []
    for kernel in two_libraries_one_name:
        primary = replay.load(kernel, primary_dir)
        copy = replay.load(kernel, copy_dir)
        assert Path(copy.path).name == "kernel_same.so"
        assert _sha256(Path(copy.path)) == kernel["sha256"]
        assert torch.equal(_run(primary), _run(copy))
        copies.append(copy.path)
    # One copy per library, though both have one file name and equal results.
    assert copies[0] != copies[1]
    assert _sha256(Path(copies[0])) != _sha256(Path(copies[1]))


def test_a_stale_copy_is_replaced_and_a_changed_library_is_refused(
    replay, two_libraries_one_name, tmp_path: Path
) -> None:
    first, second = two_libraries_one_name
    copy_dir = tmp_path / "aa" / "0"
    # An earlier run left the other library where the first one's copy goes.
    stale = copy_dir / first["sha256"] / "kernel_same.so"
    stale.parent.mkdir(parents=True)
    shutil.copyfile(second["kernel"], stale)
    copy = replay.load(first, str(copy_dir))
    assert copy.path == str(stale)
    assert _sha256(stale) == first["sha256"]

    # The library itself changed after the capture: no new copy of it is made.
    shutil.copyfile(second["kernel"], first["kernel"])
    replay.LOADED.clear()
    with pytest.raises(RuntimeError, match="no longer the captured library"):
        replay.load(first, str(tmp_path / "primary" / "0"))
    with pytest.raises(RuntimeError, match="no longer the captured library"):
        replay.load(first, str(tmp_path / "aa" / "1"))


def test_the_first_loader_binding_takes_the_path_alone(
    replay, two_libraries_one_name, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The first version of the binding, ``load_generated_kernel(path)``: replay loads
    with it and checks the function name the library exports itself."""

    calls = []

    def first_binding(path):
        calls.append(path)
        return scorch_ops.load_generated_kernel(path)

    monkeypatch.setitem(
        replay.SCORCH_OPS,
        "module",
        types.SimpleNamespace(load_generated_kernel=first_binding),
    )
    kernel = two_libraries_one_name[0]
    module = replay.load(kernel, str(tmp_path / "aa" / "0"))
    assert calls == [module.path] and module.function_name == "evaluate"
    assert torch.equal(_run(module), torch.tensor([1.0, -2.0, 3.5]))

    replay.LOADED.clear()
    with pytest.raises(RuntimeError, match="not the captured 'other'"):
        replay.load(dict(kernel, function="other"), str(tmp_path / "primary" / "0"))


def test_the_current_binding_refuses_another_function_name(
    replay, two_libraries_one_name, tmp_path: Path
) -> None:
    with pytest.raises(RuntimeError, match="not one of"):
        replay.load(
            dict(two_libraries_one_name[0], function="other"),
            str(tmp_path / "primary" / "0"),
        )


def test_an_extension_module_is_copied_under_its_digest_with_its_name(
    replay, tmp_path: Path
) -> None:
    """A capture without ``kind`` (before C-interface kernels) is a module Python
    imports from its file; its copy keeps the file name, which is the module's name."""

    module_file = tmp_path / "old_tree" / "kernel_legacy.py"
    module_file.parent.mkdir()
    module_file.write_text("def evaluate(*args):\n    return list(args)\n")
    kernel = dict(kernel=str(module_file), sha256=_sha256(module_file))
    primary = replay.load(kernel, str(tmp_path / "primary" / "0"))
    copy = replay.load(kernel, str(tmp_path / "aa" / "0"))
    assert copy is not primary and copy.__name__ == primary.__name__ == "kernel_legacy"
    assert Path(copy.__file__) == (
        tmp_path / "aa" / "0" / kernel["sha256"] / "kernel_legacy.py"
    )
    assert copy.evaluate(1, 2) == primary.evaluate(1, 2) == [1, 2]


def test_two_captures_of_one_path_each_time_their_own_library(
    replay, two_libraries_one_name, tmp_path: Path
) -> None:
    """A library is captured, loaded, and then replaced at its path by another library
    that a second capture recorded. With the first one's modules still loaded, the second
    capture gets its own two copies and modules; the first keeps its own."""

    first, second = two_libraries_one_name
    shared = tmp_path / "shared" / "kernel_same.so"
    shared.parent.mkdir()
    shutil.copyfile(first["kernel"], shared)
    one = dict(first, kernel=str(shared))
    two = dict(second, kernel=str(shared))
    primary_dir, copy_dir = str(tmp_path / "primary" / "0"), str(tmp_path / "aa" / "0")
    loaded_one = (replay.load(one, primary_dir), replay.load(one, copy_dir))

    partial = shared.with_name("kernel_same.so.partial")
    shutil.copyfile(second["kernel"], partial)
    os.replace(partial, shared)  # an atomic replacement at the captured path
    loaded_two = (replay.load(two, primary_dir), replay.load(two, copy_dir))

    for modules, kernel in ((loaded_one, one), (loaded_two, two)):
        assert modules[0] is not modules[1]
        assert [_sha256(Path(m.path)) for m in modules] == [kernel["sha256"]] * 2
    assert {id(m) for m in loaded_one}.isdisjoint(id(m) for m in loaded_two)
    # The first capture's modules are still its own, from the cache.
    assert replay.load(one, primary_dir) is loaded_one[0]
    assert replay.load(one, copy_dir) is loaded_one[1]
    for module in (*loaded_one, *loaded_two):
        assert torch.equal(_run(module), torch.tensor([1.0, -2.0, 3.5]))


def test_a_loaded_library_is_refused_under_another_function_name(
    replay, two_libraries_one_name, tmp_path: Path
) -> None:
    """A warm cache hit checks the function and kind the capture asks for."""

    kernel = two_libraries_one_name[0]
    for directory in (tmp_path / "primary" / "0", tmp_path / "aa" / "0"):
        module = replay.load(kernel, str(directory))
        with pytest.raises(RuntimeError, match="is loaded as"):
            replay.load(dict(kernel, function="other"), str(directory))
        with pytest.raises(RuntimeError, match="is loaded as"):
            replay.load(dict(kernel, kind="python_extension"), str(directory))
        assert replay.load(kernel, str(directory)) is module
