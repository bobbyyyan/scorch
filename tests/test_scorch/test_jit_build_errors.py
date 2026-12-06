"""A failed kernel build, and a kernel library scorch_ops refuses, raise a coded
``ScorchRuntimeError``.

A kernel builds in two steps, the compiler and then the linker driver, each run
directly (``scorch._core.utils._compile_generated_kernel``); no torch header is compiled, so a
build takes about a second and these tests run real ones. A step that fails, a compiler
that cannot be started, and a source that cannot be written each raise
``jit_build_failed`` with the failed command and its output, and the build's files are
kept. A built library is loaded by scorch_ops (``csrc/generated_kernel.cpp``), which
refuses one it cannot open, one without the two exports, one built for another interface
version, one whose interface is malformed and one for another function, each with its own
code; a library it opened and refused is closed again.
"""

from __future__ import annotations

import _ctypes
import contextlib
import ctypes
import dataclasses
import os
import re
import shutil
import signal
from pathlib import Path
from typing import Iterator, Union

import pytest
import torch

import scorch
import scorch._core.utils as utils  # type: ignore[import-untyped]
from scorch._core import ops
from scorch._core.compiler import llir
from scorch._core.compiler.codegen import GeneratedSource, LLIRLowerer
from scorch._core.compiler.compilation_context import CompilationContext
from scorch._core.compiler.compile_options import (  # type: ignore[import-untyped]
    CompileOptions,
)
from scorch.exceptions import (
    KernelBuildError,
    ScorchOSError,
    ScorchRuntimeError,
    ScorchTypeError,
    ScorchValueError,
)
from tests.test_scorch.generated_kernel_support import interface_initializer

NAME = "jit_build_error_test"
_ABI_VERSION = "SCORCH_KERNEL_ABI_VERSION"
_POOL = llir.DataType.STD_VECTOR_COO_WORKSPACE_OWNER_1D_FLOAT64


def _options() -> CompileOptions:
    return CompileOptions.from_environment(
        forced_schedule=None, regblock_override=None, verify_cin_override=False
    )


def _request(
    tmp_path: Path, source: Union[str, GeneratedSource]
) -> utils._JITBuildRequest:
    """A build request for the preamble and ``source``: a text, or a source code
    generation gave with the lines of the packaged headers it placed."""

    generated = (
        source if isinstance(source, GeneratedSource) else GeneratedSource(source)
    )
    options = _options()
    return utils._JITBuildRequest(
        name=NAME,
        cpp_sources=(utils.jit_preamble_text(), generated.text),
        functions=("evaluate",),
        extra_cflags=options.build.extra_cflags,
        extra_ldflags=options.build.extra_ldflags,
        build_directory=str(tmp_path / "build"),
        build_options=options.build,
        packaged_header_lines=((), generated.packaged_header_lines),
    )


def _pool_function() -> llir.Function:
    """A function whose code names a workspace pool type, which code generation gives
    the packaged header ``workspace_pool.h``."""

    declaration = llir.VarDecl(var=llir.Var(name="w_pool_owner", type=_POOL))
    return llir.Function(llir.DataType.VOID, "evaluate", [], [declaration])


def _package_copy(tmp_path: Path, monkeypatch) -> Path:
    """A copy of the package's native sources that this process reads in place of the
    package's own (``utils._NATIVE_RESOURCES``), with no header text read before kept,
    so a test can change, empty or remove a file of it."""

    copy = tmp_path / "csrc"
    shutil.copytree(os.fspath(utils._NATIVE_RESOURCES), copy)
    monkeypatch.setattr(utils, "_NATIVE_RESOURCES", copy)
    monkeypatch.setattr(utils, "_packaged_header_memo", {})
    return copy


@contextlib.contextmanager
def _fails_after(seconds: int) -> Iterator[None]:
    """Raise in the test, instead of waiting for ever, when the block runs longer than
    ``seconds`` (a loop that cannot end)."""

    def expire(signum, frame):
        raise AssertionError(f"still running after {seconds} s")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _library(**interface: str) -> str:
    """A kernel library's text with an interface table whose named members hold these
    C++ expressions (``result_dtype`` float32 unless named, the other members not named
    zero) and an entry point that does nothing."""

    interface = {"result_dtype": "SCORCH_KERNEL_FLOAT32", **interface}
    return (
        "SCORCH_KERNEL_EXPORT const ScorchKernelInterface scorch_kernel_interface = "
        f"{interface_initializer(**interface)};\n"
        "SCORCH_KERNEL_EXPORT int32_t scorch_kernel_run(const ScorchKernelCall*) "
        "noexcept { return 0; }\n"
    )


def _so_path(request: utils._JITBuildRequest) -> Path:
    return Path(request.build_directory) / f"{NAME}.so"


def _is_loaded(path: Path) -> bool:
    """Whether this process has the library at ``path`` loaded: dlopen with RTLD_NOLOAD
    opens a library only when it already is, and the reference that adds is dropped."""

    try:
        library = ctypes.CDLL(str(path), mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    except OSError:
        return False
    _ctypes.dlclose(library._handle)
    return True


def test_a_source_that_does_not_compile_raises_the_compilers_message(tmp_path):
    request = _request(tmp_path, "int broken() { return undeclared_name; }\n")
    with pytest.raises(ScorchRuntimeError) as raised:
        utils._build_and_load_kernel(request)
    message = str(raised.value)
    assert raised.value.code == "jit_build_failed"
    assert message.startswith(f"Error building kernel {NAME!r}:\n")
    assert "-c main.cpp -o main.o\nexited with status 1:\n" in message
    assert "undeclared_name" in message
    # The compiler names main.cpp in the directory the step ran in, which the message
    # names and the failed build keeps.
    staging = Path(request.build_directory) / utils._JIT_STAGING_NAME
    assert f"\ncd {staging} && " in message
    assert re.search(r"^main\.cpp:\d+:", message, re.M), message
    assert (staging / "main.cpp").is_file()
    assert "The failed build's files are kept in" in message
    # The source is kept beside the build directory's other files; no library is.
    assert (Path(request.build_directory) / "main.cpp").is_file()
    assert not _so_path(request).exists()


def _remove_packaged_header(monkeypatch, name: str = "workspace_pool.h") -> None:
    """Make the package lack the header ``name``, as an installation without it does,
    and forget the text this process read of it."""

    read = utils.native_resource_text

    def text(filename: str) -> str:
        if filename == name:
            raise ScorchOSError(
                f"scorch/csrc/{filename} is not in the installed package",
                code="native_resource_missing",
            )
        return read(filename)

    monkeypatch.setattr(utils, "native_resource_text", text)
    monkeypatch.setattr(utils, "_packaged_header_memo", {})


def test_a_missing_header_the_kernel_does_not_use_keeps_the_compilers_message(
    tmp_path, monkeypatch
):
    """A kernel that does not compile, in a package without a header the kernel does
    not use: the error is the compiler's, with the lines of each origin."""

    _remove_packaged_header(monkeypatch)
    request = _request(tmp_path, "double evaluate() { return undeclared_value; }\n")
    with pytest.raises(KernelBuildError) as raised:
        utils._build_and_load_kernel(request)
    error = raised.value
    assert error.code == "jit_build_failed" and error.step == "compile"
    assert "undeclared_value" in error.output
    preamble, generated = error.source_lines
    assert error.source_parts == (
        ("preamble", *preamble),
        ("generated code", *generated),
    )


def test_a_header_gone_after_the_request_keeps_its_lines(tmp_path, monkeypatch):
    """A kernel whose source holds a packaged header and does not compile, when the
    header leaves the package after the source is rendered: the error names the
    header's lines as code generation recorded them, and reads no file."""

    rendered = LLIRLowerer().lower_generated_source(_pool_function())
    ((name, header_first, header_last),) = rendered.packaged_header_lines
    source = GeneratedSource(
        rendered.text + "\ndouble broken() { return undeclared_value; }\n",
        rendered.packaged_header_lines,
    )
    _remove_packaged_header(monkeypatch)
    request = _request(tmp_path, source)
    with pytest.raises(KernelBuildError) as raised:
        utils._build_and_load_kernel(request)
    error = raised.value
    assert "undeclared_value" in error.output
    preamble, (first, last) = error.source_lines
    assert error.source_parts == (
        ("preamble", *preamble),
        (f"packaged header {name}", first + header_first - 1, first + header_last - 1),
        ("generated code", first + header_last, last),
    )


def _first_error_line(output: str, marker: str) -> int:
    match = re.search(rf"^main\.cpp:(\d+):\d+: error: .*{marker}", output, re.M)
    assert match is not None, output
    return int(match.group(1))


def _origin(parts, line: int) -> str:
    (origin,) = [origin for origin, first, last in parts if first <= line <= last]
    return origin


def test_an_error_in_a_placed_header_keeps_its_lines_after_the_file_changes(
    tmp_path, monkeypatch
):
    """A header that does not compile, placed in a kernel's source, then changed on
    disk before the build request is made: the compiler's error is in the header's
    lines as they were placed, which the request names as the header's, whatever the
    file holds now."""

    header = _package_copy(tmp_path, monkeypatch) / "workspace_pool.h"
    original = header.read_text()
    guard_end = original.rindex("#endif")
    header.write_text(
        original[:guard_end]
        + 'static_assert(sizeof(char) == 2, "scorch_test_header_line");\n'
        + original[guard_end:]
    )
    rendered = LLIRLowerer().lower_generated_source(_pool_function())
    header.write_text(original + "// changed after the source was rendered\n")
    request = _request(tmp_path, rendered)
    with pytest.raises(KernelBuildError) as raised:
        utils._build_and_load_kernel(request)
    error = raised.value
    line = _first_error_line(error.output, "scorch_test_header_line")
    assert _origin(error.source_parts, line) == "packaged header workspace_pool.h"
    kept = Path(request.build_directory) / "main.cpp"
    assert "scorch_test_header_line" in kept.read_text().splitlines()[line - 1]


@pytest.mark.parametrize("state", ("absent", "newlines only", "not UTF-8"))
def test_a_kernel_that_uses_no_packaged_header_builds_whatever_one_holds(
    tmp_path, monkeypatch, fresh_kernel_caches, state
):
    """A scalar einsum, whose kernel names no type a packaged header defines, builds
    and runs when ``workspace_pool.h`` is absent, holds only newlines, or is not UTF-8:
    making its build request reads no packaged header."""

    header = _package_copy(tmp_path, monkeypatch) / "workspace_pool.h"
    if state == "absent":
        header.unlink()
    elif state == "newlines only":
        header.write_text("\n\n")
    else:
        header.write_bytes(b"#define SCORCH_TEST 1\n\xff\xfe\n")
    a = torch.tensor([0.0, 1.5, 0.0, 2.0, 0.5], dtype=torch.float64)
    b = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
    built = []
    prepare = ops._prepare_generated_kernel_build

    def counted(*args, **kwargs):
        built.append(args[1])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(ops, "_prepare_generated_kernel_build", counted)
    with _fails_after(120):
        result = scorch.einsum(
            "i,i->",
            scorch.from_torch(a, "A").to_sparse("s"),
            scorch.from_torch(b, "B").to_sparse("s"),
        )
    assert len(built) == 1 and built[0].packaged_header_lines == ()
    assert float(result.to_torch(layout=torch.strided)) == pytest.approx(float(a @ b))


@pytest.mark.parametrize(
    "lines",
    (
        ((("workspace_pool.h", 1, 1),), ()),  # in the preamble
        ((), (("workspace_pool.h", 0, 1),)),  # before the first line
        ((), (("workspace_pool.h", 2, 1),)),  # last before first
        ((), (("workspace_pool.h", 1, 3), ("workspace_pool.h", 3, 4))),  # overlap
        ((), (("workspace_pool.h", 1, 10**6),)),  # past the source
        ((), (("", 1, 1),)),  # no file name
        ((),),  # not one per source
    ),
)
def test_malformed_packaged_header_lines_are_refused(tmp_path, lines):
    request = dataclasses.replace(
        _request(tmp_path, "int a;\nint b;\nint c;\nint d;\n"),
        packaged_header_lines=lines,
    )
    with pytest.raises(ScorchValueError) as raised:
        utils._validate_jit_build_request(request)
    assert raised.value.code == "jit_build_request_invalid"


def test_a_generated_kernel_build_takes_what_code_generation_gave(tmp_path):
    """A text alone does not say where code generation placed a header: the generated
    kernel's build takes the ``GeneratedSource``."""

    options = _options()
    with pytest.raises(ScorchTypeError) as raised:
        ops._prepare_generated_kernel_build(
            options.build.preamble_source,
            "double evaluate() { return 1.0; }\n",
            options,
            CompilationContext(options),
        )
    assert raised.value.code == "jit_build_request_invalid"


def test_a_compiler_that_cannot_start_raises_a_build_failure(tmp_path, monkeypatch):
    def cannot_start(command, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", command[0])

    monkeypatch.setattr(utils.subprocess, "run", cannot_start)
    request = _request(tmp_path, _library(abi_version=_ABI_VERSION))
    with pytest.raises(ScorchRuntimeError) as raised:
        utils._build_and_load_kernel(request)
    assert raised.value.code == "jit_build_failed"
    assert "No such file or directory" in str(raised.value)
    assert not _so_path(request).exists()


def test_a_source_that_cannot_be_written_raises_a_build_failure(tmp_path, monkeypatch):
    def refused(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(utils, "open", refused, raising=False)
    request = _request(tmp_path, _library(abi_version=_ABI_VERSION))
    with pytest.raises(ScorchRuntimeError) as raised:
        utils._build_and_load_kernel(request)
    assert raised.value.code == "jit_build_failed"
    assert "writing " in str(raised.value) and "main.cpp" in str(raised.value)
    assert "Permission denied" in str(raised.value)


def test_a_library_scorch_ops_cannot_open_is_refused(tmp_path):
    request = _request(tmp_path, "")
    path = tmp_path / f"{NAME}.so"
    path.write_bytes(b"not a shared library")
    with pytest.raises(ScorchRuntimeError) as raised:
        utils._load_kernel_library(request, str(path))
    assert raised.value.code == "jit_extension_load_failed"
    assert str(raised.value).startswith(f"generated kernel {path}: ")


def test_a_loader_error_outside_the_refusal_format_fails_closed(tmp_path, monkeypatch):
    """A RuntimeError from scorch_ops' loader in no refusal's format is still a library
    that did not load: it is raised with the load failure's code, not re-raised
    uncoded."""

    import scorch_ops  # type: ignore[import-not-found]

    def failed(path, functions=None):
        raise RuntimeError("an error in no refusal's format")

    monkeypatch.setattr(scorch_ops, "load_generated_kernel", failed)
    request = _request(tmp_path, "")
    with pytest.raises(ScorchRuntimeError) as raised:
        utils._load_kernel_library(request, str(tmp_path / f"{NAME}.so"))
    assert raised.value.code == "jit_extension_load_failed"
    assert "an error in no refusal's format" in str(raised.value)


def test_a_library_without_the_two_exports_is_refused(tmp_path):
    request = _request(tmp_path, "int unrelated() { return 1; }\n")
    with pytest.raises(ScorchRuntimeError) as raised:
        utils._build_and_load_kernel(request)
    assert raised.value.code == "jit_kernel_interface_invalid"
    assert str(raised.value).endswith(
        "does not export scorch_kernel_interface and scorch_kernel_run"
    )
    # Built and published: the library is refused when it is loaded, and closed.
    assert _so_path(request).is_file()
    assert not _is_loaded(_so_path(request))


def test_a_library_for_another_interface_version_is_refused(tmp_path):
    request = _request(tmp_path, _library(abi_version=f"{_ABI_VERSION} + 1"))
    with pytest.raises(ScorchRuntimeError) as raised:
        utils._build_and_load_kernel(request)
    assert raised.value.code == "jit_kernel_abi_mismatch"
    assert "was built for kernel interface version" in str(raised.value)
    assert not _is_loaded(_so_path(request))


@pytest.mark.parametrize(
    "fields, what",
    [
        ({"function_name": '"evaluate"', "result_rank": "-1"}, "result rank"),
        (
            {"function_name": '"evaluate"', "result_rank": "1"},
            "result level types is missing",
        ),
        ({"function_name": "nullptr"}, "no function name"),
        ({"function_name": '"evaluate"', "result_dtype": "0"}, "result dtype"),
        ({"function_name": '"evaluate"', "result_dtype": "11"}, "result dtype"),
        ({"function_name": '"evaluate"', "input_count": "1"}, "inputs"),
    ],
)
def test_a_malformed_interface_is_refused(tmp_path, fields, what):
    request = _request(tmp_path, _library(abi_version=_ABI_VERSION, **fields))
    with pytest.raises(ScorchRuntimeError) as raised:
        utils._build_and_load_kernel(request)
    assert raised.value.code == "jit_kernel_interface_invalid"
    assert str(raised.value).endswith(f"exports a malformed interface: {what}")
    assert not _is_loaded(_so_path(request))


def test_a_library_for_another_function_is_refused(tmp_path):
    # A well-formed table (rank 0, no inputs) whose function is not the one asked for.
    request = _request(
        tmp_path,
        _library(abi_version=_ABI_VERSION, function_name='"other"'),
    )
    with pytest.raises(ScorchRuntimeError) as raised:
        utils._build_and_load_kernel(request)
    assert raised.value.code == "jit_kernel_interface_invalid"
    assert "exports 'other', not one of ['evaluate']" in str(raised.value)
    assert not _is_loaded(_so_path(request))
    # The control: the same library loads when its function is the one asked for, and
    # stays loaded, which the check above sees.
    other = dataclasses.replace(request, functions=("other",))
    kernel = utils._load_kernel_library(other, str(_so_path(request)))
    assert (kernel.function_name, kernel.path) == ("other", str(_so_path(request)))
    assert _is_loaded(_so_path(request))
