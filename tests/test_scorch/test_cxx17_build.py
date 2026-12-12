"""Scorch's C++ compiles as C++17, the standard the README documents as its minimum.

Two kinds of translation unit are checked. A generated kernel includes no torch header,
and the build compiles it as C++17 (``utils._KERNEL_COMPILE_FLAGS``). scorch_ops includes
torch, and torch's extension builder chooses its standard: C++17 through torch 2.11
(``torch.utils.cpp_extension``), C++20 from a later release on. Both include
``csrc/kernel_support.h``, so a C++20-only construct there breaks the install under the
torch releases that choose C++17, while it builds where torch chooses C++20.

Each check has a positive control: the same command refuses a planted ``std::span``, so a
compiler that took C++20 in C++17 mode would fail the control rather than pass the check.
"""

from __future__ import annotations

import subprocess
import sysconfig
from pathlib import Path
from typing import List

import pytest
import torch
from torch.utils.cpp_extension import include_paths

from scorch._core import _native, utils
from scorch._core.compiler import llir
from scorch._core.compiler.cin import ForAll, IndexVar, Operation, TensorAssign, TensorVar
from scorch._core.compiler.cin_lowerer import CINLowerer
from scorch._core.compiler.codegen import LLIRLowerer
from scorch._core.compiler.compile_options import CompileOptions, TargetOS

REPO = Path(__file__).resolve().parents[2]

# A C++20 library type, which a C++17 compilation must refuse.
_PLANTED_CXX20 = "#include <span>\nstatic std::span<const int> planted_span;\n"


def _options() -> CompileOptions:
    return CompileOptions.from_environment(
        forced_schedule=None, regblock_override=None, verify_cin_override=False
    )


def _request(tmp_path: Path, options: CompileOptions) -> utils._JITBuildRequest:
    return utils._JITBuildRequest(
        name="cxx17_check",
        cpp_sources=("source",),
        functions=("evaluate",),
        extra_cflags=options.build.extra_cflags,
        extra_ldflags=options.build.extra_ldflags,
        build_directory=str(tmp_path / "build"),
        build_options=options.build,
    )


def _run(
    command: List[str], tmp_path: Path, options: CompileOptions
) -> subprocess.CompletedProcess:
    """``command`` under the environment the kernel build runs its compiler in."""

    request = _request(tmp_path, options)
    toolchain_directory = utils._prepare_compiler_toolchain(request)
    environment = options.build.build_child_environment(toolchain_directory)
    return subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def _kernel_syntax_command(
    tmp_path: Path, options: CompileOptions, source: str
) -> List[str]:
    """The build's compile command for a kernel's ``main.cpp`` holding ``source``
    (``utils._kernel_compile_command``), checking syntax only, with every use of a
    later standard an error (``-pedantic-errors``)."""

    (tmp_path / "main.cpp").write_text(source, encoding="utf-8")
    command = utils._kernel_compile_command(_request(tmp_path, options))
    assert command[-4:] == ["-c", "main.cpp", "-o", "main.o"], command
    assert "-std=c++17" in command, command
    return command[:-4] + ["-pedantic-errors", "-fsyntax-only", "main.cpp"]


def _generated_kernel() -> str:
    """A generated kernel library's text: a CSR matrix times a dense vector, which binds
    a compressed level's arrays, the shapes and a dense result."""

    i, j = IndexVar("i"), IndexVar("j")
    a = TensorVar("A", fmt="ds", dtype=torch.float32)
    x = TensorVar("x", fmt="d", dtype=torch.float32)
    y = TensorVar("y", fmt="d", dtype=torch.float32)
    statement = ForAll(
        i, ForAll(j, TensorAssign(y[i], a[i, j] * x[j], op=Operation.ADD))
    )
    function = CINLowerer().lower_IndexStmt(statement)
    assert type(function) is llir.Function and function.interface is not None
    return LLIRLowerer().lower_llir(function)


def test_a_generated_kernel_is_standard_cxx17(tmp_path: Path) -> None:
    options = _options()
    preamble = utils.jit_preamble_text()
    kernel = _generated_kernel()
    completed = _run(
        _kernel_syntax_command(tmp_path, options, preamble + "\n" + kernel),
        tmp_path,
        options,
    )
    assert completed.returncode == 0, completed.stderr

    # The control: the same command refuses a C++20 library type.
    control = _run(
        _kernel_syntax_command(
            tmp_path, options, preamble + "\n" + _PLANTED_CXX20 + kernel
        ),
        tmp_path,
        options,
    )
    assert control.returncode != 0
    assert "span" in control.stderr


def _scorch_ops_sources() -> List[str]:
    """The sources scorch_ops is compiled from (``scorch._core._native.SOURCES``), as test
    parameters: paths relative to the repository."""

    return [f"src/scorch/csrc/{name}" for name in _native.SOURCES]


def _scorch_ops_syntax_command(options: CompileOptions, source: Path) -> List[str]:
    """scorch_ops' compile of ``source`` as torch 2.6 to 2.11 run it (``-std=c++17``),
    checking syntax only: the torch and Python include paths, the defines torch's builder
    adds, the defines of scorch_ops' own build (``scorch._core._native.scorch_ops_build``:
    ``EXTRA_COMPILE_ARGS`` and the digest of the kernel library it loads), and the
    OpenMP flag ``ScorchBuildExtension`` (``scorch/_core/_native_build.py``) adds."""

    command = [options.build.cxx_compiler, "-std=c++17"]
    command += list(options.build.direct_extension_cflags)
    for path in [*include_paths(), sysconfig.get_paths()["include"]]:
        command += ["-isystem", path]
    command += [
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        "-DTORCH_EXTENSION_NAME=scorch_ops",
    ]
    files = _native.native_files()
    extension, _, _ = _native.scorch_ops_build(
        files, _native.kernel_library_digest(files)
    )
    command += [arg for arg in extension.extra_compile_args if arg.startswith("-D")]
    if options.build.target_os is not TargetOS.DARWIN:
        command.append("-fopenmp")
    elif "-fopenmp" not in command:
        command += ["-Xpreprocessor", "-fopenmp"]
    return command + ["-fsyntax-only", str(source)]


@pytest.mark.parametrize("source", _scorch_ops_sources())
def test_scorch_ops_compiles_as_cxx17(source: str, tmp_path: Path) -> None:
    options = _options()
    completed = _run(
        _scorch_ops_syntax_command(options, REPO / source), tmp_path, options
    )
    assert completed.returncode == 0, completed.stderr


def test_the_scorch_ops_check_refuses_a_cxx20_source(tmp_path: Path) -> None:
    """The control for the check above: a source of scorch_ops' that used a C++20
    library type would fail it."""

    options = _options()
    planted = tmp_path / "planted.cpp"
    planted.write_text(
        '#include "kernel_support.h"\n' + _PLANTED_CXX20, encoding="utf-8"
    )
    command = _scorch_ops_syntax_command(options, planted)
    command.insert(-2, f"-I{REPO / 'src' / 'scorch' / 'csrc'}")
    completed = _run(command, tmp_path, options)
    assert completed.returncode != 0
    assert "span" in completed.stderr
