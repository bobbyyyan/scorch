"""scorch_ops is compiled on the machine that imports Scorch (``scorch/_core/_native.py``).

The first ``import scorch`` compiles the extension from the package's C++ sources into a
cache directory named after everything that changes what the compiler produces, and
later imports load it from there. These tests hold the running module to the build its
identity names, the identity to each of its inputs, and the build itself (publishing,
failure, locking) to a small probe extension that compiles in seconds, through the same
``compile_extension`` that compiles scorch_ops.
"""

from __future__ import annotations

import errno
import importlib.machinery
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
import types
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch

import scorch
import scorch_ops
from scorch._core import _native
from scorch.exceptions import ScorchImportError, defect_code

CSRC = Path(_native.native_source_directory())
# The variable that names a compiled scorch_ops to load instead of compiling one (the
# documented name, spelled out so a rename breaks these tests).
LIBRARY_VARIABLE = "SCORCH_OPS_LIBRARY"
TORCH_SPARSE_LIBRARY_VARIABLE = "SCORCH_TORCH_SPARSE_LIBRARY"
KERNEL_LIBRARY_VARIABLE = "SCORCH_KERNEL_LIBRARY"
# The directory holding both the scorch package and scorch_ops.py.
PACKAGE_ROOT = Path(scorch.__file__).resolve().parents[1]

PROBE_SOURCE = """\
#include <Python.h>
#include "probe.h"

static PyObject* answer(PyObject*, PyObject*) { return PyLong_FromLong(PROBE_ANSWER); }

static PyMethodDef methods[] = {
    {"answer", answer, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, PROBE_NAME, nullptr, -1, methods,
};

#define PROBE_INIT2(name) PyInit_##name
#define PROBE_INIT(name) PROBE_INIT2(name)
PyMODINIT_FUNC PROBE_INIT(PROBE_SYMBOL)(void) { return PyModule_Create(&definition); }
"""


def _probe(
    directory: Path, name: str, answer: int = 42, broken: bool = False
) -> Tuple[_native.NativeExtension, List[Tuple[str, bytes]]]:
    """A probe extension ``name`` whose ``answer()`` returns ``answer``, its sources in
    ``directory``: one translation unit and one header, as scorch/csrc holds."""

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "probe.cpp").write_text(
        PROBE_SOURCE + ("this is not C++;\n" if broken else "")
    )
    (directory / "probe.h").write_text(
        f'#define PROBE_NAME "{name}"\n#define PROBE_SYMBOL {name}\n'
    )
    extension = _native.NativeExtension(
        name, ("probe.cpp",), (f"-DPROBE_ANSWER={answer}",)
    )
    return extension, _native.native_files(extension, str(directory))


def _build_directory(
    root: Path, extension: _native.NativeExtension, files: List[Tuple[str, bytes]]
) -> Tuple[Path, Dict[str, object]]:
    identity = _native.build_identity(files, extension)
    return root / _native.build_directory_name(identity), identity


def _name() -> str:
    return "scorch_probe_" + uuid.uuid4().hex[:10]


def _python_environment() -> Dict[str, str]:
    """This process's environment, with this scorch first on the import path, and
    without the test suite's ``SCORCH_OPS_LIBRARY`` and ``SCORCH_KERNEL_LIBRARY``
    (``tests/conftest.py``): the processes these tests start compile or find scorch_ops
    and scorch_kernels themselves."""

    environment = dict(os.environ)
    environment.pop(LIBRARY_VARIABLE, None)
    environment.pop(KERNEL_LIBRARY_VARIABLE, None)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(PACKAGE_ROOT)] + [p for p in [environment.get("PYTHONPATH")] if p]
    )
    return environment


# --------------------------------------------------------------------------------------
# The running module


def test_scorch_ops_is_the_build_its_identity_names() -> None:
    override = os.environ.get(LIBRARY_VARIABLE)
    if override and override != scorch_ops.__file__:
        pytest.skip(f"{LIBRARY_VARIABLE} names another build")
    assert sys.modules["scorch_ops"] is scorch_ops
    assert scorch_ops is _native.load()
    files = _native.native_files()
    _, identity, built = _native.scorch_ops_build(
        files, _native.kernel_library_digest(files)
    )
    directory = Path(built)
    assert directory.parent == Path(_native.cache_directory()) / "native"
    assert directory.name == _native.build_directory_name(identity)
    assert Path(scorch_ops.__file__) == directory / _native.SCORCH_OPS.library_name()
    recorded = json.loads((directory / "build.json").read_text(encoding="utf-8"))
    assert recorded == json.loads(json.dumps(identity))
    # The copy the build compiled is the package's csrc, byte for byte.
    for name, contents in files:
        assert (directory / "src" / name).read_bytes() == contents


def test_scorch_torch_sparse_is_the_build_its_identity_names() -> None:
    module = _native.load_torch_sparse()
    override = os.environ.get(TORCH_SPARSE_LIBRARY_VARIABLE)
    if override and not os.path.samefile(override, module.__file__):
        pytest.skip(f"{TORCH_SPARSE_LIBRARY_VARIABLE} names another build")
    assert module is _native.load_torch_sparse() is _native.loaded_torch_sparse()
    files = _native.native_files(_native.TORCH_SPARSE)
    identity = _native.build_identity(files, _native.TORCH_SPARSE)
    directory = (
        Path(_native.cache_directory())
        / "native"
        / _native.build_directory_name(identity)
    )
    if override and Path(override) != directory / _native.TORCH_SPARSE.library_name():
        pytest.skip(f"{TORCH_SPARSE_LIBRARY_VARIABLE} names a build outside the cache")
    recorded = json.loads((directory / "build.json").read_text(encoding="utf-8"))
    assert recorded == json.loads(json.dumps(identity))
    assert recorded["extension"] == "scorch_torch_sparse"
    assert "-ffast-math" not in recorded["extra_compile_args"]


def test_scorch_blocked_is_the_build_its_identity_names() -> None:
    module = _native.load_blocked()
    override = os.environ.get(_native.BLOCKED_LIBRARY_VARIABLE)
    if override and not os.path.samefile(override, module.__file__):
        pytest.skip(f"{_native.BLOCKED_LIBRARY_VARIABLE} names another build")
    assert module is _native.load_blocked()
    files = _native.native_files(_native.BLOCKED)
    identity = _native.build_identity(files, _native.BLOCKED)
    directory = (
        Path(_native.cache_directory())
        / "native"
        / _native.build_directory_name(identity)
    )
    if override and Path(override) != directory / _native.BLOCKED.library_name():
        pytest.skip(
            f"{_native.BLOCKED_LIBRARY_VARIABLE} names a build outside the cache"
        )
    recorded = json.loads((directory / "build.json").read_text(encoding="utf-8"))
    assert recorded == json.loads(json.dumps(identity))
    assert recorded["extension"] == "scorch_blocked"


def test_scorch_blocked_is_compiled_only_for_a_blocked_operand(tmp_path: Path) -> None:
    """Importing Scorch and computing with unblocked tensors leaves scorch_blocked
    uncompiled and unloaded; the first product of a torch BSR matrix compiles it."""

    environment = _python_environment()
    environment[LIBRARY_VARIABLE] = scorch_ops.__file__
    environment.pop(_native.BLOCKED_LIBRARY_VARIABLE, None)
    environment["SCORCH_CACHE_DIR"] = str(tmp_path / "cache")
    program = (
        "import glob, os, torch, scorch\n"
        "from scorch._core import _native\n"
        "a = torch.eye(4).to_sparse_csr()\n"
        "scorch.matmul(a, torch.ones(4, 2))\n"
        "native = os.path.join(os.environ['SCORCH_CACHE_DIR'], 'native')\n"
        "assert _native._blocked is None\n"
        "assert not glob.glob(os.path.join(native, 'scorch_blocked-*'))\n"
        "b = torch.eye(4).to_sparse_bsr((2, 2))\n"
        "assert torch.equal(scorch.matmul(b, torch.ones(4, 2)), torch.ones(4, 2))\n"
        "assert _native._blocked is not None\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.stdout.strip() == "ok", completed.stderr


def test_scorch_torch_sparse_is_not_compiled_when_torch_keeps_its_kernels(
    tmp_path: Path,
) -> None:
    """With ``SCORCH_TORCH_OPERATORS=0`` at import nothing needs the module, so a cache
    without it stays without it."""

    kernels = _native.kernel_library_file()
    assert kernels is not None
    environment = _python_environment()
    environment[LIBRARY_VARIABLE] = scorch_ops.__file__
    environment[KERNEL_LIBRARY_VARIABLE] = kernels
    environment.pop(TORCH_SPARSE_LIBRARY_VARIABLE, None)
    environment["SCORCH_CACHE_DIR"] = str(tmp_path / "cache")
    environment["SCORCH_TORCH_OPERATORS"] = "0"
    program = (
        "import scorch\n"
        "from scorch._core import _native, torch_operators\n"
        "assert _native.loaded_torch_sparse() is None\n"
        "assert not torch_operators.installed()\n"
        "torch_operators.uninstall()\n"
        "assert _native.loaded_torch_sparse() is None\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.stdout.strip() == "ok", completed.stderr
    assert "compiling" not in completed.stderr
    assert not (tmp_path / "cache").exists()


def test_a_scorch_torch_sparse_library_that_is_not_a_file_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(_native, "_torch_sparse", None)
    monkeypatch.setenv(TORCH_SPARSE_LIBRARY_VARIABLE, str(tmp_path / "missing.so"))
    with pytest.raises(ScorchImportError) as raised:
        _native.load_torch_sparse()
    assert defect_code(raised.value) == "native_extension_load_failed"
    assert TORCH_SPARSE_LIBRARY_VARIABLE in str(raised.value)


def test_every_source_and_header_is_part_of_the_identity() -> None:
    on_disk = {
        path.name
        for path in CSRC.iterdir()
        if path.is_file() and path.suffix in {".h", ".hpp", ".cpp", ".cc", ".inc"}
    }
    assert {name for name, _ in _native.native_files()} == on_disk
    # Each translation unit in csrc is one of scorch_ops', scorch_torch_sparse's,
    # scorch_kernels' or scorch_blocked's, but the legacy pybind.cpp, so a new one cannot be
    # left out of a library, and none is in two.
    units = {name for name in on_disk if name.endswith((".cpp", ".cc"))}
    groups = [
        set(_native.SOURCES),
        set(_native.TORCH_SPARSE.sources),
        set(_native.KERNEL_LIBRARY_SOURCES),
        set(_native.BLOCKED.sources),
    ]
    assert units - {"pybind.cpp"} == set().union(*groups)
    assert sum(len(group) for group in groups) == len(set().union(*groups))


@pytest.mark.parametrize("first", ["scorch", "scorch_ops"])
def test_either_import_order_binds_the_same_module(first: str, tmp_path: Path) -> None:
    program = textwrap.dedent(f"""
        import sys
        import {first}
        import scorch, scorch_ops
        assert sys.modules["scorch_ops"] is scorch_ops is scorch._core._native.load()
        print(scorch_ops.__file__)
        """)
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        env=_python_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == scorch_ops.__file__
    assert "compiling" not in completed.stderr  # the cached build was loaded


# --------------------------------------------------------------------------------------
# What ensure_loaded accepts


def test_a_compiled_scorch_ops_from_elsewhere_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale = types.ModuleType("scorch_ops")
    stale.__file__ = "/old/tree/src/scorch_ops" + (
        importlib.machinery.EXTENSION_SUFFIXES[0]
    )
    monkeypatch.setitem(sys.modules, "scorch_ops", stale)
    with pytest.raises(ScorchImportError) as raised:
        _native.ensure_loaded()
    assert defect_code(raised.value) == "native_extension_shadowed"
    assert stale.__file__ in str(raised.value)


def test_a_stand_in_without_a_file_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A module with no file is not the build either, Sphinx's stand-in for a module it
    was told not to import included: the documentation build compiles scorch_ops."""

    stand_in = types.ModuleType("scorch_ops")
    stand_in.__sphinx_mock__ = True  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scorch_ops", stand_in)
    with pytest.raises(ScorchImportError) as raised:
        _native.ensure_loaded()
    assert defect_code(raised.value) == "native_extension_shadowed"
    assert sys.modules["scorch_ops"] is stand_in


def test_a_half_run_shim_is_replaced_by_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shim = types.ModuleType("scorch_ops")
    shim._SCORCH_OPS_SHIM = True  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scorch_ops", shim)
    _native.ensure_loaded()
    assert sys.modules["scorch_ops"] is scorch_ops


def test_a_reloaded_loader_takes_over_its_own_build(tmp_path: Path) -> None:
    program = textwrap.dedent("""
        import importlib, sys
        import scorch, scorch_ops
        from scorch._core import _native
        importlib.reload(_native)
        assert _native._module is sys.modules["scorch_ops"] is scorch_ops
        for name in [n for n in sys.modules if n == "scorch" or n.startswith("scorch.")]:
            del sys.modules[name]
        import scorch
        assert scorch._core._native._module is sys.modules["scorch_ops"] is scorch_ops
        print("taken over")
        """)
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        env=_python_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.stdout.strip() == "taken over", completed.stderr
    assert "compiling" not in completed.stderr


def test_libraries_named_by_their_variables_are_loaded_without_compiling(
    tmp_path: Path,
) -> None:
    kernels = _native.kernel_library_file()
    assert kernels is not None
    environment = _python_environment()
    environment[LIBRARY_VARIABLE] = scorch_ops.__file__
    environment[KERNEL_LIBRARY_VARIABLE] = kernels
    environment["SCORCH_CACHE_DIR"] = str(tmp_path / "cache")
    # Compiler settings both builds are keyed on, which would compile them anew.
    environment["CXXFLAGS"] = "-DSCORCH_A_SETTING_NO_BUILD_HAS=1"
    environment["SCORCH_BUILD_DEFINES"] = "-DSCORCH_A_SETTING_NO_BUILD_HAS=1"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import scorch, scorch_ops\n"
            "print(scorch_ops.__file__)\n"
            "print(scorch_ops.kernel_library_path())",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.stdout.split() == [scorch_ops.__file__, kernels], completed.stderr
    assert "compiling" not in completed.stderr
    assert not (tmp_path / "cache").exists()


def test_a_scorch_ops_library_that_is_not_a_file_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(_native, "_module", None)
    monkeypatch.setenv(LIBRARY_VARIABLE, str(tmp_path / "missing.so"))
    with pytest.raises(ScorchImportError) as raised:
        _native.load()
    assert defect_code(raised.value) == "native_extension_load_failed"
    assert sys.modules["scorch_ops"] is scorch_ops


def test_a_stale_compiled_scorch_ops_on_the_path_stops_the_import(
    tmp_path: Path,
) -> None:
    """End to end: a real extension named scorch_ops, ahead of the package on the
    import path, as an install that compiled it ahead of time leaves one."""

    extension, files = _probe(tmp_path / "sources", "scorch_ops")
    directory, identity = _build_directory(tmp_path / "cache", extension, files)
    _native.compile_extension(extension, str(directory), files, identity)
    stale_root = tmp_path / "stale"
    stale_root.mkdir()
    shutil.copy(directory / extension.library_name(), stale_root)
    environment = _python_environment()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(stale_root), environment["PYTHONPATH"]]
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "try:\n"
            "    import scorch\n"
            "except ImportError as error:\n"
            "    print(getattr(error, 'code', None))\n",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.stdout.strip() == "native_extension_shadowed", completed.stderr


# --------------------------------------------------------------------------------------
# The identity


def _digest(files: List[Tuple[str, bytes]], **kwargs: object) -> str:
    return _native.build_directory_name(_native.build_identity(files, **kwargs))


def test_the_identity_is_stable_and_ignores_unrelated_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = _native.native_files()
    before = _digest(files)
    monkeypatch.setenv("SCORCH_SOME_UNRELATED_VARIABLE", "1")
    assert _digest(files) == before


def test_the_identity_covers_the_sources() -> None:
    files = _native.native_files()
    edited = [
        (name, contents + b"\n" if name == "spmm.h" else contents)
        for name, contents in files
    ]
    assert _digest(edited) != _digest(files)


def test_the_identity_covers_the_flags() -> None:
    files = _native.native_files()
    other = _native.NativeExtension(
        _native.EXTENSION_NAME,
        _native.SOURCES,
        _native.EXTRA_COMPILE_ARGS + ("-DSCORCH_SOMETHING=1",),
    )
    assert _digest(files, extension=other) != _digest(files)


@pytest.mark.parametrize("variable", _native.BUILD_ENVIRONMENT)
def test_the_identity_covers_the_build_environment(
    variable: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _native.native_files()
    monkeypatch.delenv(variable, raising=False)
    before = _digest(files)
    monkeypatch.setenv(variable, "/a/value/no/build/uses")
    assert _digest(files) != before


def test_the_identity_covers_a_replaced_compiler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    files = _native.native_files()
    driver = tmp_path / "c++"
    driver.write_text("#!/bin/sh\n")
    driver.chmod(0o755)
    monkeypatch.setenv("CXX", str(driver))
    before = _digest(files)
    driver.write_text("#!/bin/sh\n# upgraded\n")
    assert _digest(files) != before


def test_the_identity_covers_the_compiler_a_launcher_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # CXX="ccache g++": an upgraded g++ gets a build of its own.
    files = _native.native_files()
    programs = tmp_path / "bin"
    programs.mkdir()
    for name in ("launcher", "real-c++"):
        (programs / name).write_text("#!/bin/sh\n")
        (programs / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{programs}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CXX", "launcher real-c++")
    before = _digest(files)
    (programs / "real-c++").write_text("#!/bin/sh\n# upgraded\n")
    assert _digest(files) != before


@pytest.mark.skipif(sys.platform != "darwin", reason="xcrun's launchers are macOS's")
def test_the_identity_covers_the_xcode_compiler_behind_usr_bin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    files = _native.native_files()
    clang = tmp_path / "Developer" / "usr" / "bin" / "clang"
    clang.parent.mkdir(parents=True)
    clang.write_text("clang 1\n")
    monkeypatch.setenv("DEVELOPER_DIR", str(tmp_path / "Developer"))
    before = _digest(files)
    clang.write_text("clang 2, installed by an upgrade\n")
    assert _digest(files) != before


def test_the_identity_covers_the_cpu_and_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = _native.native_files()
    before = _digest(files)
    monkeypatch.setattr(_native, "cpu_identity", lambda: ["some", "other", "cpu"])
    assert _digest(files) != before
    monkeypatch.undo()
    monkeypatch.setattr(torch, "__version__", "0.0.0+other")
    assert _digest(files) != before


def test_the_cpu_identity_names_the_cpu() -> None:
    identity = _native.cpu_identity()
    assert len(identity) > 1 and all(part is not None for part in identity)


def test_the_cache_directory_follows_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SCORCH_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert _native.cache_directory() == os.path.join(
        os.path.expanduser("~"), ".cache", "scorch"
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert _native.cache_directory() == str(tmp_path / "xdg" / "scorch")
    monkeypatch.setenv("SCORCH_CACHE_DIR", str(tmp_path / "mine"))
    assert _native.cache_directory() == str(tmp_path / "mine")


def test_without_a_home_directory_the_cache_directory_must_be_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SCORCH_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(os.path, "expanduser", lambda path: path)
    with pytest.raises(ScorchImportError) as raised:
        _native.cache_directory()
    assert defect_code(raised.value) == "native_cache_unwritable"
    assert "SCORCH_CACHE_DIR" in str(raised.value)


def test_the_build_environment_drops_sanitizer_runtimes_and_finds_ninja(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in _native.SANITIZER_RUNTIME_VARIABLES:
        monkeypatch.setenv(name, "set")
    monkeypatch.setenv("PATH", "/a/directory/that/does/not/exist")
    environment = _native.build_environment()
    assert not set(_native.SANITIZER_RUNTIME_VARIABLES) & set(environment)
    assert environment["PATH"].startswith("/a/directory/that/does/not/exist")
    try:
        import ninja  # type: ignore[import-not-found,import-untyped,unused-ignore]
    except ImportError:
        pytest.skip("the ninja package is not installed")
    assert getattr(ninja, "BIN_DIR", None)
    assert shutil.which("ninja", path=environment["PATH"])


# --------------------------------------------------------------------------------------
# Compiling, through the probe


def test_a_build_is_published_whole(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    name = _name()
    extension, files = _probe(tmp_path / "sources", name, answer=17)
    directory, identity = _build_directory(tmp_path / "cache", extension, files)
    _native.compile_extension(extension, str(directory), files, identity)
    assert sorted(os.listdir(directory)) == sorted(
        ["build.json", "build.log", "src", extension.library_name()]
    )
    assert sorted(os.listdir(tmp_path / "cache")) == sorted(
        [directory.name, directory.name + ".lock"]
    )
    module = _native.load_extension_file(
        name, str(directory / extension.library_name())
    )
    assert module.answer() == 17  # the flag reached the compiler
    err = capfd.readouterr().err
    assert f"compiling {name}" in err and f"compiled {name} in" in err
    # Asked again, it finds the build and compiles nothing.
    _native.compile_extension(extension, str(directory), files, identity)
    assert "compiling" not in capfd.readouterr().err


def test_a_failed_build_publishes_nothing_and_keeps_its_log(tmp_path: Path) -> None:
    name = _name()
    extension, files = _probe(tmp_path / "sources", name, broken=True)
    directory, identity = _build_directory(tmp_path / "cache", extension, files)
    with pytest.raises(ScorchImportError) as raised:
        _native.compile_extension(extension, str(directory), files, identity)
    assert defect_code(raised.value) == "native_build_failed"
    assert not directory.exists()
    log = Path(str(directory) + ".staging") / "build.log"
    assert log.is_file()
    message = str(raised.value)
    assert str(log) in message
    assert "this is not C++" in message  # the compiler's complaint is quoted
    assert "C++17 compiler" in message


# A failed build's log as the build script writes it: the compile command, the
# compiler's messages, then the traceback of the exception PyTorch raises for the
# failure, here over 100 lines long, as a traceback can be from Python 3.13 on.
_COMPILER_LINES = [
    "building 'probe' extension",
    "[1/1] c++ -c probe.cpp -o probe.o -std=c++17",
    "FAILED: probe.o",
    "probe.cpp:18:1: error: unknown type name 'this'",
    "   18 | this is not C++;",
    "ninja: build stopped: subcommand failed.",
]
_FRAME_LINES = [f'  File "cpp_extension.py", line {n}, in _run' for n in range(100)]
_TRACEBACK_LINES = [
    "Traceback (most recent call last):",
    *_FRAME_LINES[:50],
    "subprocess.CalledProcessError: Command '['ninja', '-v']' returned 1.",
    "",
    "The above exception was the direct cause of the following exception:",
    "",
    "Traceback (most recent call last):",
    *_FRAME_LINES[50:],
    "RuntimeError: Error compiling objects for extension",
]


def test_a_failed_build_quotes_the_compilers_messages_and_not_the_traceback() -> None:
    quoted = _native._quoted_log("\n".join(_COMPILER_LINES + _TRACEBACK_LINES) + "\n")
    lines = quoted.splitlines()
    assert lines[: len(_COMPILER_LINES)] == _COMPILER_LINES
    assert lines[-1] == "RuntimeError: Error compiling objects for extension"
    assert not set(lines) & set(_FRAME_LINES)


def test_a_log_that_ends_without_a_traceback_is_quoted_from_its_end() -> None:
    log = [f"line {n}" for n in range(100)]
    quoted = _native._quoted_log("\n".join(log))
    assert quoted.splitlines() == log[-_native._LOG_TAIL_LINES :]


def test_a_log_that_is_only_a_traceback_is_quoted_from_its_end() -> None:
    """With nothing before it, the traceback is what there is to read."""
    quoted = _native._quoted_log("\n".join(_TRACEBACK_LINES))
    assert quoted.splitlines() == _TRACEBACK_LINES[-_native._LOG_TAIL_LINES :]


def test_a_build_directory_without_its_module_is_compiled_again(
    tmp_path: Path,
) -> None:
    name = _name()
    extension, files = _probe(tmp_path / "sources", name)
    directory, identity = _build_directory(tmp_path / "cache", extension, files)
    directory.mkdir(parents=True)
    (directory / "build.log").write_text("left by a damaged build\n")
    _native.compile_extension(extension, str(directory), files, identity)
    assert (directory / extension.library_name()).is_file()
    assert "damaged" not in (directory / "build.log").read_text()


def test_without_file_locks_a_damaged_build_directory_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Another process may be publishing a good build there at the same moment.
    extension, files = _probe(tmp_path / "sources", _name())
    directory, identity = _build_directory(tmp_path / "cache", extension, files)
    directory.mkdir(parents=True)
    (directory / "build.log").write_text("left by a damaged build\n")
    monkeypatch.setattr(_native, "_lock", lambda path: (None, False))
    with pytest.raises(ScorchImportError) as raised:
        _native.compile_extension(extension, str(directory), files, identity)
    assert defect_code(raised.value) == "native_cache_damaged"
    assert (directory / "build.log").read_text() == "left by a damaged build\n"


def test_a_filesystem_error_during_the_build_is_a_structured_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    extension, files = _probe(tmp_path / "sources", _name())
    directory, identity = _build_directory(tmp_path / "cache", extension, files)

    def full(directory: str, held: bool) -> str:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(_native, "_staging_directory", full)
    with pytest.raises(ScorchImportError) as raised:
        _native.compile_extension(extension, str(directory), files, identity)
    assert defect_code(raised.value) == "native_cache_unwritable"
    assert "No space left on device" in str(raised.value)


def test_the_build_imports_the_pytorch_scorch_was_imported_with(
    tmp_path: Path,
) -> None:
    # A process started with -I ignores PYTHONPATH; the build must too, or it compiles
    # against whatever PyTorch PYTHONPATH names.
    other = tmp_path / "other" / "torch"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("raise SystemExit('another PyTorch')\n")
    name = _name()
    _probe(tmp_path / "sources", name)
    program = textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {str(PACKAGE_ROOT)!r})
        from scorch._core import _native
        extension = _native.NativeExtension({name!r}, ("probe.cpp",), ("-DPROBE_ANSWER=5",))
        files = _native.native_files(extension, {str(tmp_path / "sources")!r})
        identity = _native.build_identity(files, extension)
        directory = os.path.join({str(tmp_path / "cache")!r}, _native.build_directory_name(identity))
        _native.compile_extension(extension, directory, files, identity)
        print(_native.load_extension_file({name!r}, os.path.join(directory, extension.library_name())).answer())
        """)
    environment = dict(os.environ)  # keeps the suite's SCORCH_OPS_LIBRARY: no rebuild
    environment["PYTHONPATH"] = str(tmp_path / "other")
    completed = subprocess.run(
        [sys.executable, "-I", "-c", program],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.stdout.strip() == "5", completed.stderr


def test_the_build_refuses_a_pytorch_other_than_the_importer_s(
    tmp_path: Path,
) -> None:
    specification = {
        "name": "scorch_probe_unbuilt",
        "sources": [],
        "extra_compile_args": [],
        "build_temp": str(tmp_path / "build"),
        "build_lib": str(tmp_path),
        "torch": ["0.0.0", "/no/such/torch"],
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _native._CHILD_PROGRAM,
            _native._build_script_path(),
            json.dumps(sys.path),
        ],
        input=json.dumps(specification),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "PyTorch 0.0.0 from /no/such/torch" in completed.stderr, completed.stderr


def test_processes_that_wait_for_the_lock_compile_once(tmp_path: Path) -> None:
    name = _name()
    extension, files = _probe(tmp_path / "sources", name)
    directory, identity = _build_directory(tmp_path / "cache", extension, files)
    directory.parent.mkdir(parents=True)
    program = textwrap.dedent(f"""
        import json, sys
        from scorch._core import _native
        extension = _native.NativeExtension({name!r}, ("probe.cpp",),
                                            ("-DPROBE_ANSWER=42",))
        files = _native.native_files(extension, {str(tmp_path / "sources")!r})
        identity = _native.build_identity(files, extension)
        assert _native.build_directory_name(identity) == {directory.name!r}
        _native.compile_extension(extension, {str(directory)!r}, files, identity)
        """)
    descriptor, held = _native._lock(str(directory) + ".lock")
    if not held:
        pytest.skip("this filesystem has no flock")
    logs = [tmp_path / f"child{index}.err" for index in range(2)]
    children = []
    try:
        for log in logs:
            with open(log, "w") as stream:
                children.append(
                    subprocess.Popen(
                        [sys.executable, "-c", program],
                        cwd=tmp_path,
                        env=_python_environment(),
                        stderr=stream,
                    )
                )
        deadline = time.monotonic() + 120
        while not all("waiting" in log.read_text() for log in logs):
            assert time.monotonic() < deadline, [log.read_text() for log in logs]
            assert all(child.poll() is None for child in children)
            time.sleep(0.1)
    finally:
        assert descriptor is not None
        os.close(descriptor)  # releases the lock
    for child in children:
        assert child.wait(timeout=300) == 0
    texts = [log.read_text() for log in logs]
    assert sum(text.count(f"compiled {name} in") for text in texts) == 1, texts
    assert (directory / extension.library_name()).is_file()


def test_a_known_cause_of_failure_gets_its_advice() -> None:
    """PyTorch 2.6 and 2.7 do not compile under Xcode 26's C++ library; the error says
    so, and which PyTorch does, ahead of the general advice."""

    log = (
        ".../torch/include/c10/util/strong_type.h:1608:8: error: 'is_arithmetic' "
        "cannot be specialized: Users are not allowed to specialize this standard "
        "library entity [-Winvalid-specialization]\n"
    )
    advice = _native._failure_advice(log)
    assert advice.index("PyTorch 2.8") < advice.index("C++17 compiler")
    assert "PyTorch 2.8" not in _native._failure_advice("error: something else\n")


X86_CPUINFO = """\
processor\t: 0
vendor_id\t: GenuineIntel
cpu family\t: 6
model\t\t: 143
model name\t: Intel(R) Xeon(R) Platinum 8480+
stepping\t: 8
microcode\t: 0x2b000571
cpu MHz\t\t: 2000.000
cache size\t: 107520 KB
flags\t\t: fpu vme de pse avx2 avx512f amx_tile

processor\t: 1
vendor_id\t: GenuineIntel
cpu MHz\t\t: 3800.000
"""

ARM_CPUINFO = """\
processor\t: 0
BogoMIPS\t: 50.00
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics sve
CPU implementer\t: 0x41
CPU architecture: 8
CPU variant\t: 0x1
CPU part\t: 0xd40
CPU revision\t: 1

processor\t: 1
BogoMIPS\t: 50.00
"""


def test_the_cpuinfo_identity_is_the_first_processor_s_isa_fields() -> None:
    assert _native.cpuinfo_identity(X86_CPUINFO.splitlines(True)) == [
        ["vendor_id", "GenuineIntel"],
        ["cpu family", "6"],
        ["model", "143"],
        ["model name", "Intel(R) Xeon(R) Platinum 8480+"],
        ["cache size", "107520 KB"],
        ["flags", "fpu vme de pse avx2 avx512f amx_tile"],
    ]
    assert _native.cpuinfo_identity(ARM_CPUINFO.splitlines(True)) == [
        ["Features", "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics sve"],
        ["CPU implementer", "0x41"],
        ["CPU architecture", "8"],
        ["CPU variant", "0x1"],
        ["CPU part", "0xd40"],
    ]
    # A clock speed, which changes from read to read, is no part of it; a feature is.
    slower = X86_CPUINFO.replace("2000.000", "800.000")
    assert _native.cpuinfo_identity(slower.splitlines(True)) == (
        _native.cpuinfo_identity(X86_CPUINFO.splitlines(True))
    )
    fewer = X86_CPUINFO.replace(" amx_tile", "")
    assert _native.cpuinfo_identity(fewer.splitlines(True)) != (
        _native.cpuinfo_identity(X86_CPUINFO.splitlines(True))
    )


def test_missing_python_headers_get_their_advice() -> None:
    log = (
        "/venv/lib/python3.11/site-packages/torch/include/torch/csrc/python_headers.h"
        ":13:10: fatal error: Python.h: No such file or directory\n"
    )
    assert "python3-dev" in _native._failure_advice(log)
