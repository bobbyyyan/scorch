"""Scorch's errors survive pickle, ``copy`` and ``deepcopy``, in this process and in
another one.

A process pool or a test runner's worker sends an exception back to its parent pickled,
and Python pickles an exception as its class called with its ``args``. Several Scorch
errors take other values than the message they pass on: ``KernelBuildError``'s fields are
keyword-only, ``MatmulOperandRankError`` takes the operands' ranks, and the compiler's
errors take diagnostic objects. Rebuilt by that call, the first raised ``TypeError`` and the
second formatted a new message from the old one's characters. ``ScorchError`` and
``CompilerError`` are now rebuilt from their ``args`` and attributes without a constructor.
No subclass replaces that reduction: ``RepeatedCoordinateError`` and
``ScheduleNotThreadedThroughSpMVError`` once called their constructors again, which kept
their fields but dropped the notes added with ``add_note``. The new compiler's errors
(``LoopIRVerificationError`` and the others that take a defect record) are rebuilt the
same way; Python's call of the class with the formatted message raised on each. Every
error class Scorch's modules define is checked, made without its constructor.
"""

from __future__ import annotations

import copy
import importlib
import json
import os
import pickle
import pkgutil
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List

import pytest

import scorch
from scorch._core.compiler.loopir.verifier import LoopIRDefect, LoopIRVerificationError
from scorch._core.compiler.diagnostics import (
    CodegenError,
    CompileOptionsDiagnostic,
    CompileOptionsError,
    CompilerError,
    ScheduleNotThreadedThroughSpMVError,
)
from scorch.exceptions import (
    EinsumRepeatedIndexError,
    KernelBuildError,
    MatmulOperandRankError,
    RepeatedCoordinateError,
    ScorchError,
    ScorchFrozenInstanceError,
    ScorchImportError,
    ScorchKeyError,
    ScorchOSError,
    ScorchValueError,
    ShapeCapacityKernelError,
    defect_code,
)
from scorch._core.format import TensorFormat

# The directory the scorch under test was imported from, for the other process.
_SOURCE_ROOT = str(Path(scorch.__file__).resolve().parents[1])


def _kernel_build_error() -> KernelBuildError:
    return KernelBuildError(
        "Error building kernel 'kernel_x':\nmain.cpp:4990:2: error: no",
        step="compile",
        exit_status=1,
        output="main.cpp:4990:2: error: no\n1 error generated.\n",
        source_lines=((1, 4980), (4981, 5100)),
        source_parts=(
            ("preamble", 1, 4980),
            ("packaged header workspace_pool.h", 4981, 5000),
            ("generated code", 5001, 5100),
        ),
    )


def _import_error() -> ScorchImportError:
    error = ScorchImportError("no module named 'scorch_ops'", code="native_missing")
    error.name = "scorch_ops"
    error.path = "/site-packages/scorch_ops.so"
    return error


def _frozen_error() -> ScorchFrozenInstanceError:
    error = ScorchFrozenInstanceError("cannot assign to field 'shape'", code="sealed")
    error.name = "shape"
    return error


def _sealed_format_error() -> ScorchFrozenInstanceError:
    """The error a sealed value object raises, as Scorch raises it: no ``name`` is
    assigned (before Python 3.10 an ``AttributeError`` then has none)."""

    tensor_format = TensorFormat("ds")
    with pytest.raises(ScorchFrozenInstanceError) as raised:
        tensor_format.__init__("ds")  # type: ignore[misc]
    return raised.value


def _repeated_index_error() -> EinsumRepeatedIndexError:
    error = EinsumRepeatedIndexError("index i twice", 0, "i")
    error.code = "einsum_repeated_index_operand"
    return error


def _noted_error() -> EinsumRepeatedIndexError:
    error = _repeated_index_error()
    error.add_note("in operand 0")
    return error


def _repeated_coordinate_error() -> RepeatedCoordinateError:
    return RepeatedCoordinateError(
        "COO coordinate (1, 2) is stored at positions 0 and 3", 3, (1, 2)
    )


def _noted(make: Callable[[], BaseException]) -> Callable[[], BaseException]:
    def noted() -> BaseException:
        error = make()
        error.add_note("operand A")
        error.add_note("in einsum 'ij,jk->ik'")
        return error

    return noted


def _verification_error() -> LoopIRVerificationError:
    return LoopIRVerificationError(
        LoopIRDefect("loop_extent_invalid", "body.loops[0]", "the extent is negative")
    )


def _shape_error() -> ShapeCapacityKernelError:
    error = ShapeCapacityKernelError("extent 1 is 2**63")
    error.owner, error.mode, error.value = "result", 1, 1 << 63
    return error


ERRORS: Dict[str, Callable[[], BaseException]] = {
    "KernelBuildError": _kernel_build_error,
    "MatmulOperandRankError": lambda: MatmulOperandRankError((3, 0)),
    "CompileOptionsError": lambda: CompileOptionsError(
        (CompileOptionsDiagnostic("compile_option_invalid", "field", "message"),)
    ),
    "CodegenError": lambda: CodegenError("two names", code="generated_name_collision"),
    "ScorchValueError": lambda: ScorchValueError("bad", code="some_code"),
    "ScorchKeyError": lambda: ScorchKeyError("missing", code="missing_key"),
    "ScorchOSError": lambda: ScorchOSError(2, "No such file", code="no_file"),
    "ScorchOSError with two file names": lambda: ScorchOSError(
        2, "No such file", "matrix.mtx", None, "graph.mtx", code="test"
    ),
    "ScorchOSError with one file name": lambda: ScorchOSError(
        13, "Permission denied", "matrix.mtx", code="test"
    ),
    "ScorchOSError with a message alone": lambda: ScorchOSError("cannot", code="test"),
    "ScorchImportError with a module": _import_error,
    "ScorchFrozenInstanceError with a field": _frozen_error,
    "ScorchFrozenInstanceError without a field": lambda: ScorchFrozenInstanceError(
        "sealed", code="sealed"
    ),
    "ScorchFrozenInstanceError from a sealed format": _sealed_format_error,
    "EinsumRepeatedIndexError": _repeated_index_error,
    "ShapeCapacityKernelError": _shape_error,
    "RepeatedCoordinateError": _repeated_coordinate_error,
    "ScheduleNotThreadedThroughSpMVError": ScheduleNotThreadedThroughSpMVError,
    "LoopIRVerificationError": _verification_error,
}

# ``BaseException.add_note`` is new in Python 3.11.
if hasattr(BaseException, "add_note"):
    ERRORS["EinsumRepeatedIndexError with a note"] = _noted_error
    ERRORS["RepeatedCoordinateError with notes"] = _noted(_repeated_coordinate_error)
    ERRORS["ScheduleNotThreadedThroughSpMVError with notes"] = _noted(
        ScheduleNotThreadedThroughSpMVError
    )
    ERRORS["LoopIRVerificationError with notes"] = _noted(_verification_error)

# The state a built-in base keeps outside ``args`` and ``__dict__``: an OSError's file
# names, an ImportError's module, an AttributeError's attribute name.
BUILTIN_STATE = ("errno", "strerror", "filename", "filename2", "name", "path")


def _same(error: BaseException, other: BaseException) -> None:
    assert type(other) is type(error)
    assert other.args == error.args
    assert str(other) == str(error)
    assert vars(other) == vars(error)
    assert defect_code(other) == defect_code(error)
    for name in BUILTIN_STATE:
        assert getattr(other, name, None) == getattr(error, name, None), name


ROUND_TRIPS = pytest.mark.parametrize(
    "how",
    (
        lambda e: pickle.loads(pickle.dumps(e)),
        copy.copy,
        copy.deepcopy,
    ),
    ids=("pickle", "copy", "deepcopy"),
)


@pytest.mark.parametrize("name", sorted(ERRORS))
@ROUND_TRIPS
def test_an_error_round_trips_with_its_fields(name: str, how) -> None:
    error = ERRORS[name]()
    _same(error, how(error))


def _subclasses(roots: List[type]) -> List[type]:
    """``roots`` and every subclass of them defined so far."""

    found: Dict[type, None] = {}
    pending = list(roots)
    while pending:
        error_type = pending.pop()
        if error_type not in found:
            found[error_type] = None
            pending.extend(error_type.__subclasses__())
    return sorted(found, key=_class_name)


def _class_name(error_type: type) -> str:
    return f"{error_type.__module__}.{error_type.__qualname__}".replace("scorch.", "")


def _error_classes() -> List[type]:
    """Every exception class Scorch's modules define, each module imported first (the
    new compiler's are not imported by ``import scorch``)."""

    for module in pkgutil.walk_packages(scorch.__path__, "scorch."):
        importlib.import_module(module.name)
    return [
        error_type
        for error_type in _subclasses([BaseException])
        if error_type.__module__.split(".")[0] == "scorch"
    ]


def _common_reduction_classes() -> List[type]:
    """Every class that inherits the common reduction: the subclasses of the class
    that gives ``ScorchError`` its ``__reduce__``, and of ``CompilerError``."""

    _error_classes()
    owner = next(c for c in ScorchError.__mro__ if "__reduce__" in vars(c))
    return _subclasses([owner, CompilerError])


@pytest.mark.parametrize("error_type", _common_reduction_classes(), ids=_class_name)
def test_no_error_class_replaces_the_common_reduction(error_type: type) -> None:
    """A reduction of a class's own that calls its constructor again restores only what
    the constructor sets: notes added with ``add_note`` are lost."""

    assert error_type.__reduce__ in (ScorchError.__reduce__, CompilerError.__reduce__)


# Stands for an attribute a rebuilt error does not have.
_MISSING = object()


def _made_without_constructor(error_type: type) -> BaseException:
    """An error of ``error_type`` with a message, a field and, where ``add_note``
    exists, a note: made as pickle rebuilds one, so any class can be made whatever its
    constructor takes."""

    builtin = next(c for c in error_type.__mro__ if c.__module__ == "builtins")
    error = error_type.__new__(error_type, "a message")
    builtin.__init__(error, "a message")
    error.field = ("a value", 1)
    if hasattr(error, "add_note"):
        error.add_note("a note")
    return error


@pytest.mark.parametrize("error_type", _error_classes(), ids=_class_name)
@ROUND_TRIPS
def test_every_error_class_round_trips_with_its_fields_and_notes(
    error_type: type, how
) -> None:
    """Python rebuilds an exception by calling its class with its ``args``: a class
    whose constructor takes other values than its message must not be rebuilt so. A
    rebuilt error keeps every attribute and note of the error; one rebuilt by calling a
    constructor that takes the message may have the attributes it sets as well."""

    error = _made_without_constructor(error_type)
    other = how(error)
    assert type(other) is error_type
    assert other.args == error.args
    for name, value in vars(error).items():
        assert vars(other).get(name, _MISSING) == value, name
    for name in BUILTIN_STATE:
        assert getattr(other, name, None) == getattr(error, name, None), name


@pytest.mark.skipif(
    not hasattr(BaseException, "add_note"), reason="add_note is new in Python 3.11"
)
@pytest.mark.parametrize(
    "make",
    (
        _repeated_coordinate_error,
        ScheduleNotThreadedThroughSpMVError,
        _verification_error,
    ),
    ids=(
        "RepeatedCoordinateError",
        "ScheduleNotThreadedThroughSpMVError",
        "LoopIRVerificationError",
    ),
)
def test_notes_and_fields_survive_together_in_another_process(
    make: Callable[[], BaseException],
) -> None:
    error = _noted(make)()
    probe = (
        "import pickle, sys\n"
        "e = pickle.loads(sys.stdin.buffer.read())\n"
        "print(type(e).__name__, getattr(e, 'code', None), e.__notes__)\n"
        "print(getattr(e, 'position', None), getattr(e, 'coordinate', None))\n"
        "print(getattr(e, 'defect', None))\n"
        "print(repr(str(e)))\n"
    )
    environment = dict(os.environ, PYTHONPATH=_SOURCE_ROOT)
    shown = subprocess.run(
        [sys.executable, "-c", probe],
        input=pickle.dumps(error),
        capture_output=True,
        env=environment,
        check=True,
    ).stdout.decode()
    assert shown.splitlines() == [
        f"{type(error).__name__} {getattr(error, 'code', None)} {error.__notes__}",
        f"{getattr(error, 'position', None)} {getattr(error, 'coordinate', None)}",
        f"{getattr(error, 'defect', None)}",
        repr(str(error)),
    ]


def test_a_kernel_build_error_keeps_its_diagnostic_in_another_process() -> None:
    error = _kernel_build_error()
    probe = (
        "import pickle, sys\n"
        "e = pickle.loads(sys.stdin.buffer.read())\n"
        "print(type(e).__name__, e.code, e.step, e.exit_status, e.source_lines)\n"
        "print(e.source_parts)\n"
        "print(repr(e.output))\n"
        "print(repr(str(e)))\n"
    )
    environment = dict(os.environ, PYTHONPATH=_SOURCE_ROOT)
    shown = subprocess.run(
        [sys.executable, "-c", probe],
        input=pickle.dumps(error),
        capture_output=True,
        env=environment,
        check=True,
    ).stdout.decode()
    assert shown.splitlines() == [
        "KernelBuildError jit_build_failed compile 1 ((1, 4980), (4981, 5100))",
        str(error.source_parts),
        repr(error.output),
        repr(str(error)),
    ]


def test_an_os_error_keeps_its_file_names_in_another_process() -> None:
    error = ERRORS["ScorchOSError with two file names"]()
    probe = (
        "import pickle, sys\n"
        "e = pickle.loads(sys.stdin.buffer.read())\n"
        "print(type(e).__name__, e.code, e.errno, e.filename, e.filename2)\n"
        "print(str(e))\n"
    )
    environment = dict(os.environ, PYTHONPATH=_SOURCE_ROOT)
    shown = subprocess.run(
        [sys.executable, "-c", probe],
        input=pickle.dumps(error),
        capture_output=True,
        env=environment,
        check=True,
    ).stdout.decode()
    assert shown.splitlines() == [
        "ScorchOSError test 2 matrix.mtx graph.mtx",
        "[Errno 2] No such file: 'matrix.mtx' -> 'graph.mtx'",
    ]


# The interpreters older than this one that ``requires-python`` admits and this machine
# has, by the names they are usually installed under.
_OLDER_INTERPRETER_NAMES = ("python3.9", "python3.10", "/usr/bin/python3")


def _older_interpreters() -> List[object]:
    found: Dict[str, str] = {}
    for name in _OLDER_INTERPRETER_NAMES:
        path = shutil.which(name)
        if path is None:
            continue
        try:
            shown = subprocess.run(
                [path, "-I", "-c", "import sys; print(*sys.version_info[:2])"],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            ).stdout.split()
        except (OSError, subprocess.SubprocessError):
            continue
        version = (int(shown[0]), int(shown[1]))
        if (3, 9) <= version < sys.version_info[:2]:
            found.setdefault(f"{version[0]}.{version[1]}", path)
    if not found:
        return [pytest.param(None, marks=pytest.mark.skip(reason="no older Python"))]
    return [pytest.param(path, id=version) for version, path in sorted(found.items())]


# Run by an older interpreter with the path of scorch/exceptions.py, which imports only
# the standard library, so it is loaded alone, without torch. Prints, for each error and
# each way of copying it, "same" or what went wrong.
_OLDER_INTERPRETER_PROBE = r"""
import copy, importlib.util, json, pickle, sys

spec = importlib.util.spec_from_file_location("scorch_exceptions", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def frozen_with_a_field():
    error = module.ScorchFrozenInstanceError("cannot assign to field 'x'", code="sealed")
    error.name = "x"
    return error


def import_error():
    error = module.ScorchImportError("no module named 'm'", code="native_missing")
    error.name, error.path = "m", "/site-packages/m.so"
    return error


errors = {
    "frozen error without a field": lambda: module.ScorchFrozenInstanceError(
        "sealed", code="sealed"
    ),
    "frozen error with a field": frozen_with_a_field,
    "OS error with two file names": lambda: module.ScorchOSError(
        2, "No such file", "matrix.mtx", None, "graph.mtx", code="test"
    ),
    "import error with a module": import_error,
    "repeated coordinate error": lambda: module.RepeatedCoordinateError(
        "COO coordinate (1, 2) is stored at positions 0 and 3", 3, (1, 2)
    ),
    "kernel build error": lambda: module.KernelBuildError(
        "failed",
        step="compile",
        exit_status=1,
        output="main.cpp:3:1: error",
        source_lines=((1, 2), (3, 4)),
        source_parts=(("preamble", 1, 2), ("generated code", 3, 4)),
    ),
}
if hasattr(BaseException, "add_note"):

    def noted():
        error = module.ScorchValueError("bad", code="some_code")
        error.add_note("a note")
        return error

    errors["value error with a note"] = noted

    def noted_coordinate():
        error = errors["repeated coordinate error"]()
        error.add_note("operand A")
        return error

    errors["repeated coordinate error with a note"] = noted_coordinate

fields = (
    "errno",
    "strerror",
    "filename",
    "filename2",
    "name",
    "path",
    "code",
    "position",
    "coordinate",
)
ways = {
    "pickle": lambda error: pickle.loads(pickle.dumps(error)),
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
}
report = {}
for label, make in errors.items():
    for way, round_trip in ways.items():
        error = make()
        try:
            other = round_trip(error)
        except Exception as failure:
            report[label + " by " + way] = type(failure).__name__ + ": " + str(failure)
            continue
        same = (
            type(other) is type(error)
            and other.args == error.args
            and str(other) == str(error)
            and vars(other) == vars(error)
            and all(getattr(other, f, None) == getattr(error, f, None) for f in fields)
        )
        report[label + " by " + way] = "same" if same else repr(vars(other))
print(json.dumps(report))
"""


@pytest.mark.parametrize("interpreter", _older_interpreters())
def test_errors_round_trip_under_an_older_python(interpreter: str) -> None:
    """``requires-python`` admits 3.9: an ``AttributeError`` there has no ``name`` field
    unless one is assigned, and no exception has ``add_note`` before 3.11."""

    exceptions_path = str(Path(scorch.__file__).resolve().parent / "exceptions.py")
    shown = subprocess.run(
        [interpreter, "-I", "-c", _OLDER_INTERPRETER_PROBE, exceptions_path],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    report = json.loads(shown)
    assert len(report) >= 18
    assert {label: "same" for label in report} == report
