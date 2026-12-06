import bisect
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import stat
import struct
import subprocess
import tempfile
import threading
import time
import unicodedata
from collections import defaultdict, deque
from dataclasses import dataclass, field
from importlib import resources
from itertools import chain
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

import torch
from .compiler.llir import DataType
from ..exceptions import (
    EinsumLoopOrderError,
    KernelBuildError,
    ScorchOSError,
    ScorchRuntimeError,
    ScorchTypeError,
    ScorchValueError,
)
from .format import parse_format  # noqa: F401 - compatibility re-export

if TYPE_CHECKING:
    from .compiler.compile_options import CompileOptions, KernelBuildOptions

_NATIVE_RESOURCES = resources.files("scorch").joinpath("csrc")


def native_resource_text(filename: str) -> str:
    """Read a packaged native source or header as UTF-8 text.

    A name the package does not ship raises ``ScorchOSError`` with code
    ``native_resource_missing``: still an ``OSError``, and a refusal with a code
    rather than the bare ``FileNotFoundError`` of the resource reader.
    """
    if filename in {"", ".", ".."} or "/" in filename or "\\" in filename:
        raise ScorchValueError(
            "filename must name a file directly under scorch/csrc",
            code="internal_argument_type_invalid",
        )
    try:
        return _NATIVE_RESOURCES.joinpath(filename).read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ScorchOSError(
            f"scorch/csrc/{filename} is not in the installed package",
            code="native_resource_missing",
        ) from error


def _policy_header_text() -> str:
    """Return packaged policy text, with optional local tuning overrides first."""
    base = native_resource_text("scorch_policy.h")
    tuned = _NATIVE_RESOURCES.joinpath("scorch_policy_tuned.h")
    tuned_text = tuned.read_text(encoding="utf-8") if tuned.is_file() else ""
    return tuned_text + base


# The files ``jit_preamble_text`` joins: kernel_runtime.h and the headers it includes, in
# the order they are expanded.  The last one is the optional local tuning header, which
# usually does not exist.
_PREAMBLE_RESOURCE_NAMES = (
    "kernel_runtime.h",
    "kernel_abi.h",
    "kernel_support.h",
    "scorch_policy.h",
    "scorch_policy_tuned.h",
)
# (resource root, paths of the files above under it), so the paths are built once.
_preamble_paths_memo: Optional[Tuple[Any, Optional[Tuple[str, ...]]]] = None
# (file identity, preamble text): the text last joined and the files it was joined from.
_preamble_text_memo: Optional[Tuple[Tuple[object, ...], str]] = None
# How many explicit refreshes of the texts above and of the packaged headers'
# (clear_packaged_text_memo) this process has made. A text read while one was made is
# not kept: it may have been read before the change the refresh was made for. The lock
# makes the check and the keeping one step against a refresh in another thread.
_packaged_text_refreshes = 0
_packaged_text_lock = threading.Lock()


def _preamble_resource_paths() -> Optional[Tuple[str, ...]]:
    """Paths of the preamble's files, or None when the package is not plain files."""
    global _preamble_paths_memo
    root = _NATIVE_RESOURCES
    memo = _preamble_paths_memo
    if memo is not None and memo[0] is root:
        return memo[1]
    paths: Optional[Tuple[str, ...]] = None
    if isinstance(root, os.PathLike):
        directory = os.fspath(root)
        paths = tuple(
            os.path.join(directory, name) for name in _PREAMBLE_RESOURCE_NAMES
        )
    _preamble_paths_memo = (root, paths)
    return paths


def jit_preamble_file_identity() -> Optional[Tuple[object, ...]]:
    """Identify the files behind ``jit_preamble_text`` without reading them.

    Each file contributes its path, size, modification time in nanoseconds, inode
    number and status change time in nanoseconds, or its path alone when it does not
    exist.  The preamble text is a function of these files, so a caller may reuse
    anything it derived from the text for as long as this value compares equal.  A file
    written in place keeps its inode, and may keep its size and (restored) modification
    time; its status change time still moves.  The cost is one ``stat`` per file.

    Returns None when the package is not stored as plain files (a zip archive, for
    example): nothing short of reading the text identifies it then.
    """
    paths = _preamble_resource_paths()
    if paths is None:
        return None
    identity: List[Tuple[object, ...]] = []
    optional = len(paths) - 1
    for position, path in enumerate(paths):
        # The tuning header is usually absent.  Asking first keeps every public call
        # from raising and catching an exception for it.
        if position == optional and not os.access(path, os.F_OK):
            identity.append((path,))
            continue
        try:
            status = os.stat(path)
        except OSError:
            identity.append((path,))
        else:
            identity.append(
                (
                    path,
                    status.st_size,
                    status.st_mtime_ns,
                    status.st_ino,
                    status.st_ctime_ns,
                )
            )
    return tuple(identity)


def jit_preamble_text() -> str:
    """Return the complete packaged C++ preamble used by generated kernels.

    It is csrc/kernel_runtime.h with its quoted includes expanded in place
    (kernel_abi.h, kernel_support.h, and scorch_policy.h inside kernel_support.h), so
    each kernel's translation unit is self-contained: its build directory holds no
    packaged header, and the package may be read through a non-filesystem resource
    loader.  The preamble includes no torch, pybind11 or Python header.

    The files are read and joined again only when ``jit_preamble_file_identity``
    changes, or after an explicit refresh (``clear_packaged_text_memo``); otherwise the
    same ``str`` object is returned.  Without a file identity the text is read on every
    call, as it was before the text was kept.
    """
    global _preamble_text_memo
    refreshes = _packaged_text_refreshes
    identity = jit_preamble_file_identity()
    memo = _preamble_text_memo
    if identity is not None and memo is not None and memo[0] == identity:
        return memo[1]
    text = _read_jit_preamble_text()
    # Keep the text only if no file changed while it was being read (otherwise the
    # text could be newer than the identity it would be stored under) and no refresh
    # was made meanwhile.
    if identity is not None and identity == jit_preamble_file_identity():
        with _packaged_text_lock:
            if refreshes == _packaged_text_refreshes:
                _preamble_text_memo = (identity, text)
    return text


def _expand_include(text: str, owner: str, included: str, replacement: str) -> str:
    """``text`` with its one ``#include "<included>"`` line replaced by ``replacement``."""
    include = f'#include "{included}"'
    if text.count(include) != 1:
        raise ScorchRuntimeError(
            f"packaged {owner} must include {included} once",
            code="packaged_header_invalid",
        )
    return text.replace(include, replacement, 1)


def _read_jit_preamble_text() -> str:
    """Read and join the packaged preamble files."""
    support = _expand_include(
        native_resource_text("kernel_support.h"),
        "kernel_support.h",
        "scorch_policy.h",
        _policy_header_text(),
    )
    template = native_resource_text("kernel_runtime.h")
    template = _expand_include(
        template,
        "kernel_runtime.h",
        "kernel_abi.h",
        native_resource_text("kernel_abi.h"),
    )
    template = _expand_include(
        template, "kernel_runtime.h", "kernel_support.h", support
    )
    # The build directory has none of these to find.  (scorch_policy.h's guarded
    # ``__has_include("scorch_policy_tuned.h")`` finds nothing there either; the tuned
    # text is already in front of it, from _policy_header_text.)
    for header in ("kernel_abi.h", "kernel_support.h", "scorch_policy.h", "header.h"):
        if re.search(
            rf'^\s*#\s*include\s*"{re.escape(header)}"', template, re.MULTILINE
        ):
            raise ScorchRuntimeError(
                f"the kernel preamble includes {header} without expanding it",
                code="packaged_header_invalid",
            )
    return template


# (file identity, text) of each packaged header ``packaged_header_text`` has read, by
# file name.
_packaged_header_memo: Dict[str, Tuple[Tuple[object, ...], str]] = {}


def _packaged_header_identity(filename: str) -> Optional[Tuple[object, ...]]:
    """Path, size, modification time in nanoseconds, inode number and status change
    time in nanoseconds of one packaged header, as ``jit_preamble_file_identity``
    identifies the preamble's files; None when the package is not plain files or the
    file cannot be read by ``stat``."""
    root = _NATIVE_RESOURCES
    if not isinstance(root, os.PathLike):
        return None
    path = os.path.join(os.fspath(root), filename)
    try:
        status = os.stat(path)
    except OSError:
        return None
    return (
        path,
        status.st_size,
        status.st_mtime_ns,
        status.st_ino,
        status.st_ctime_ns,
    )


def clear_packaged_text_memo() -> None:
    """Forget the texts of the preamble and of the packaged headers kept in the process
    (``jit_preamble_text``, ``packaged_header_text``): the next use of each reads its
    files again. An explicit refresh (``compile_options.clear_build_snapshot_cache``)
    calls it, so a file changed in place where its identity cannot show it (a file
    system that kept its times, rewritten within one tick of its clock) is read
    again."""

    global _preamble_text_memo, _packaged_text_refreshes
    with _packaged_text_lock:
        _preamble_text_memo = None
        _packaged_header_memo.clear()
        _packaged_text_refreshes += 1


def packaged_header_text(filename: str) -> str:
    """Return a packaged header that code generation places in a kernel's own source.

    Such a header defines types the JIT preamble does not (``DataType.packaged_header``).
    Its text follows the preamble in the source of each kernel that names one of them,
    so it is part of that kernel's name (``_kernel_name``) and of no other kernel's.
    A kernel's build directory holds no packaged header, so a header with an
    ``#include`` line is refused.

    The file is read again only when its identity changes, as ``jit_preamble_text``
    reads the preamble, or after an explicit refresh (``clear_packaged_text_memo``);
    without an identity it is read on every call.
    """
    refreshes = _packaged_text_refreshes
    identity = _packaged_header_identity(filename)
    memo = _packaged_header_memo.get(filename)
    if identity is not None and memo is not None and memo[0] == identity:
        return memo[1]
    text = native_resource_text(filename)
    if any(_INCLUDE_LINE.match(line) for line in text.splitlines()):
        raise ScorchRuntimeError(
            f"packaged {filename} must not include another file: its text is placed "
            "in a kernel's source, where no packaged header can be found",
            code="packaged_header_invalid",
        )
    # Kept only if the file did not change while it was read, and no refresh was made
    # meanwhile, as the preamble is.
    if identity is not None and identity == _packaged_header_identity(filename):
        with _packaged_text_lock:
            if refreshes == _packaged_text_refreshes:
                _packaged_header_memo[filename] = (identity, text)
    return text


_INCLUDE_LINE = re.compile(r"\s*#\s*include\b")


def _resolve_compile_options(
    compile_options: Optional["CompileOptions"] = None,
) -> "CompileOptions":
    """Resolve one typed snapshot at a direct utility compilation boundary."""

    from .compiler.compile_options import CompileOptions

    if compile_options is None:
        return CompileOptions.from_environment()
    if type(compile_options) is not CompileOptions:
        raise ScorchTypeError(
            "compile_options must be a CompileOptions instance",
            code="internal_argument_type_invalid",
        )
    return compile_options


def _kernel_name(
    *sources: str, compile_options: Optional["CompileOptions"] = None
) -> str:
    """Deterministic name from kernel source so the disk cache persists.

    Includes the torch version in the hash so a PyTorch upgrade, which can bring a
    different OpenMP runtime (kernels link the one torch ships), gives every kernel a
    new name. ``jit_preamble_text`` expands the policy header into the source, so a
    local policy retune is covered too.
    """
    options = _resolve_compile_options(compile_options)
    keyed = "".join(sources) + options.build.torch_version
    if options.build.jit_tune_hooks:
        # Instrumented sweep kernels carry extra getenv branches (same text, -D flag),
        # so key them apart from clean kernels to avoid serving one for the other.
        keyed += "|scorch_tune_hooks"
    h = hashlib.md5(keyed.encode()).hexdigest()[:12]
    return f"kernel_{h}"


_so_cache: Dict[tuple[str, tuple[object, ...]], Any] = {}


@dataclass(frozen=True)
class _JITBuildRequest:
    """Detached, typed payload for one kernel library build.

    ``packaged_header_lines`` gives, for each source, the lines of each packaged header
    code generation placed in it, as it recorded them while it put the source together
    (``codegen.GeneratedSource``); empty when no source holds one. ``source_parts`` is
    not passed: it is made from those lines and the sources' line counts
    (``_source_parts``), and is what a failed build's error reports
    (``KernelBuildError.source_parts``). Neither making the request nor reporting a
    failure reads a header file or searches a source for a header's text.
    """

    name: str
    cpp_sources: Tuple[str, ...]
    functions: Tuple[str, ...]
    extra_cflags: Tuple[str, ...]
    extra_ldflags: Tuple[str, ...]
    build_directory: str
    build_options: "KernelBuildOptions"
    packaged_header_lines: Tuple[Tuple[Tuple[str, int, int], ...], ...] = field(
        default=(), compare=False, repr=False
    )
    source_parts: Tuple[Tuple[str, int, int], ...] = field(
        init=False, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        # Malformed sources or header lines are refused by _validate_jit_build_request,
        # with a code.
        parts = (
            _source_parts(self.cpp_sources, self.packaged_header_lines)
            if _valid_packaged_header_lines(
                self.cpp_sources, self.packaged_header_lines
            )
            else ()
        )
        object.__setattr__(self, "source_parts", parts)


@dataclass(frozen=True)
class _PreparedJITBuild:
    """Validated build request and identities at the pre-native boundary."""

    request: _JITBuildRequest
    cache_key: tuple[str, tuple[object, ...]]
    so_path: str


def _validate_prepared_jit_build(prepared: object) -> _PreparedJITBuild:
    """Validate that one pre-native carrier has a coherent frozen identity."""

    if type(prepared) is not _PreparedJITBuild:
        raise ScorchTypeError(
            "prepared JIT build must be an exact _PreparedJITBuild",
            code="jit_build_request_invalid",
        )
    typed_prepared = prepared
    request = _validate_jit_build_request(typed_prepared.request)
    expected_cache_key = (request.name, _request_cache_key(request))
    if typed_prepared.cache_key != expected_cache_key:
        raise ScorchValueError(
            "prepared JIT cache key disagrees with its build request",
            code="jit_build_request_invalid",
        )
    expected_so_path = os.path.join(
        request.build_directory,
        f"{request.name}.so",
    )
    if typed_prepared.so_path != expected_so_path:
        raise ScorchValueError(
            "prepared JIT path disagrees with its build request",
            code="jit_build_request_invalid",
        )
    return typed_prepared


def _validate_jit_build_request(request: object) -> _JITBuildRequest:
    from .compiler.compile_options import KernelBuildOptions

    if type(request) is not _JITBuildRequest:
        raise ScorchTypeError(
            "JIT build payload must be an exact _JITBuildRequest",
            code="jit_build_request_invalid",
        )
    typed_request = request
    if type(typed_request.build_options) is not KernelBuildOptions:
        raise ScorchTypeError(
            "JIT build payload must own exact KernelBuildOptions",
            code="jit_build_request_invalid",
        )
    string_fields = (
        ("name", typed_request.name),
        ("build_directory", typed_request.build_directory),
    )
    for field_name, string_value in string_fields:
        if type(string_value) is not str or not string_value:
            raise ScorchTypeError(
                f"JIT build {field_name} must be a non-empty string",
                code="jit_build_request_invalid",
            )
    sequence_fields = (
        ("cpp_sources", typed_request.cpp_sources),
        ("functions", typed_request.functions),
        ("extra_cflags", typed_request.extra_cflags),
        ("extra_ldflags", typed_request.extra_ldflags),
    )
    for field_name, sequence_value in sequence_fields:
        if type(sequence_value) is not tuple or any(
            type(item) is not str or not item for item in sequence_value
        ):
            raise ScorchTypeError(
                f"JIT build {field_name} must be an exact tuple of strings",
                code="jit_build_request_invalid",
            )
    if not typed_request.cpp_sources or not typed_request.functions:
        raise ScorchValueError(
            "JIT build sources and functions must be non-empty",
            code="jit_build_request_invalid",
        )
    if not _valid_packaged_header_lines(
        typed_request.cpp_sources, typed_request.packaged_header_lines
    ):
        raise ScorchValueError(
            "JIT build packaged header lines must give, for each source after the "
            "preamble, ordered spans of its lines",
            code="jit_build_request_invalid",
        )
    if typed_request.extra_cflags not in (
        typed_request.build_options.extra_cflags,
        typed_request.build_options.special_kernel_cflags,
    ):
        raise ScorchValueError(
            "JIT build compiler flags disagree with KernelBuildOptions",
            code="jit_build_request_invalid",
        )
    if typed_request.extra_ldflags != typed_request.build_options.extra_ldflags:
        raise ScorchValueError(
            "JIT build linker flags disagree with KernelBuildOptions",
            code="jit_build_request_invalid",
        )
    if not os.path.isabs(typed_request.build_directory):
        raise ScorchValueError(
            "JIT build directory must be absolute", code="jit_build_request_invalid"
        )
    return typed_request


# What the build adds to the snapshot's flags (csrc/kernel_abi.h): C++17, the standard the
# README documents as Scorch's minimum (a kernel includes no torch header, so torch's own
# choice does not bind it, and the headers it includes are C++17: kernel_support.h);
# position-independent code for a shared library; and hidden symbols, so the library exports
# only the kernel's interface table and entry point.
_KERNEL_COMPILE_FLAGS = ("-std=c++17", "-fPIC", "-fvisibility=hidden")
_KERNEL_LINK_FLAGS = ("-shared",)

# On Linux the link also names the library's exports, in a version script written beside
# main.cpp: -fvisibility=hidden does not hide everything, because libstdc++ declares
# namespace std with default visibility, so the std::string members a translation unit
# instantiates itself would be exported beside the interface table and the entry point
# (gcc 13 in C++20 mode: _M_dispose, to_string). Darwin's linker keeps them hidden.
_KERNEL_EXPORTS_FILE = "exports.map"
_KERNEL_EXPORTS_SCRIPT = (
    "{\n  global:\n    scorch_kernel_interface;\n    scorch_kernel_run;\n"
    "  local:\n    *;\n};\n"
)

# KernelCxxRuntime.STATIC (compile_options.py says why): libstdc++ and libgcc linked into
# the library, their symbols kept local (--exclude-libs), and the sections nothing reaches
# dropped (--gc-sections).
_KERNEL_STATIC_CXX_RUNTIME_LINK_FLAGS = (
    "-static-libstdc++",
    "-static-libgcc",
    "-Wl,--exclude-libs,ALL",
    "-Wl,--gc-sections",
)
# The archives carry their own debug information, which would make every library about
# 8.9 MB instead of 0.75 MB (gcc 13 on x86-64 Linux, 2026-12-02). The link leaves debug
# information out (-S) when the kernel's object has none, so then it drops only the
# archives'. A kernel compiled with -g (by a compiler wrapper such as
# tests/sanitizers/sanitizer_cxx.sh) keeps all of it, its own lines in main.cpp included,
# which the build directory keeps.
_KERNEL_STRIP_DEBUG_FLAG = "-Wl,-S"


def _kernel_link_flags(
    build_options: "KernelBuildOptions", *, object_has_debug_info: bool
) -> Tuple[str, ...]:
    """What the build adds to the snapshot's link flags for a kernel library whose
    object, main.o, does or does not hold debug information."""

    from .compiler.compile_options import KernelCxxRuntime, TargetOS

    if build_options.target_os is TargetOS.DARWIN:
        return _KERNEL_LINK_FLAGS
    flags: Tuple[str, ...] = _KERNEL_LINK_FLAGS + (
        f"-Wl,--version-script={_KERNEL_EXPORTS_FILE}",
    )
    if build_options.kernel_cxx_runtime is KernelCxxRuntime.STATIC:
        flags += _KERNEL_STATIC_CXX_RUNTIME_LINK_FLAGS
        if not object_has_debug_info:
            flags += (_KERNEL_STRIP_DEBUG_FLAG,)
    return flags


def _kernel_build_recipe(build_options: "KernelBuildOptions") -> Tuple[object, ...]:
    """Everything the build adds to a request's sources and flags, for the cache keys: a
    change to any of it builds every kernel again instead of loading one built before.
    """

    return (
        _KERNEL_COMPILE_FLAGS,
        _kernel_link_flags(build_options, object_has_debug_info=False),
        _kernel_link_flags(build_options, object_has_debug_info=True),
        _KERNEL_EXPORTS_SCRIPT,
    )


def _elf_object_has_debug_info(path: str) -> bool:
    """Whether the ELF file at ``path`` has a DWARF ``.debug_info`` section (or
    ``.zdebug_info``, the old name of a compressed one), read from its section headers.
    A file that cannot be read, or is not ELF, has none."""

    try:
        with open(path, "rb") as file:
            data = file.read()
    except OSError:
        return False
    if len(data) < 6 or data[:4] != b"\x7fELF" or data[4] not in (1, 2):
        return False
    if data[5] not in (1, 2):
        return False
    order = "<" if data[5] == 1 else ">"
    try:
        if data[4] == 2:  # ELFCLASS64
            (table,) = struct.unpack_from(order + "Q", data, 0x28)
            entry_size, count, names_index = struct.unpack_from(
                order + "HHH", data, 0x3A
            )
            header = order + "IIQQQQIIQQ"
        else:  # ELFCLASS32
            (table,) = struct.unpack_from(order + "I", data, 0x20)
            entry_size, count, names_index = struct.unpack_from(
                order + "HHH", data, 0x2E
            )
            header = order + "IIIIIIIIII"
        if table == 0 or entry_size < struct.calcsize(header):
            return False

        def section(index: int) -> Tuple[int, ...]:
            return struct.unpack_from(header, data, table + index * entry_size)

        first = section(0)
        if count == 0:  # more sections than e_shnum holds: section 0's sh_size
            count = first[5]
        if names_index == 0xFFFF:  # SHN_XINDEX: section 0's sh_link
            names_index = first[6]
        names_offset, names_size = section(names_index)[4:6]
        names = data[names_offset : names_offset + names_size]
        for index in range(count):
            start = section(index)[0]
            name = names[start : names.find(b"\0", start)]
            if name in (b".debug_info", b".zdebug_info"):
                return True
    except (struct.error, IndexError):
        return False
    return False


def _toolchain_command(build_options: "KernelBuildOptions") -> List[str]:
    """The compiler driver, after the compiler wrapper the snapshot found (ccache or
    sccache), as torch's extension builder runs it."""

    from .compiler.compile_options import CompilerWrapperPolicy

    command = [build_options.cxx_compiler]
    if (
        build_options.compiler_wrapper_policy is not CompilerWrapperPolicy.DISABLED
        and build_options.compiler_wrapper_path is not None
    ):
        command.insert(0, build_options.compiler_wrapper_path)
    return command


# The name of a kernel's translation unit in the directory it is compiled in.
_KERNEL_SOURCE = "main.cpp"


def _kernel_compiler(
    build_options: "KernelBuildOptions", extra_cflags: Sequence[str]
) -> List[str]:
    """The compiler, as the build runs it, with every flag the build passes it but
    those that name its input and output: the kernel's compile and the probe of its
    macros (``kernel_macro_names``) both start with this."""

    return (
        _toolchain_command(build_options)
        + list(_KERNEL_COMPILE_FLAGS)
        + list(extra_cflags)
    )


def _kernel_compile_command(request: _JITBuildRequest) -> List[str]:
    """The command that compiles a kernel's ``main.cpp`` into ``main.o``, run in its
    build directory.  ``_compile_generated_kernel`` runs exactly this."""

    return _kernel_compiler(request.build_options, request.extra_cflags) + [
        "-c",
        _KERNEL_SOURCE,
        "-o",
        "main.o",
    ]


def _kernel_build_files(
    build_options: "KernelBuildOptions", source: str
) -> List[Tuple[str, str]]:
    """The files a kernel's build writes in the directory it compiles in, before the
    compiler runs, as ``(name, text)``: the translation unit ``source``, and on Linux
    the version script the link names. The probe of the kernel's macros writes the
    same, so a lookup of one of them finds what it finds in the build."""

    files = [(_KERNEL_SOURCE, source)]
    if _kernel_link_flags(build_options, object_has_debug_info=True) != (
        _KERNEL_LINK_FLAGS
    ):
        files.append((_KERNEL_EXPORTS_FILE, _KERNEL_EXPORTS_SCRIPT))
    return files


@dataclass(frozen=True)
class _KernelBuildFailure:
    """How a kernel build failed: ``text`` is what its error reports (the failed step's
    command, as ``cd <staging> && <command>``, and its output); the other fields are
    ``KernelBuildError``'s."""

    text: str
    step: str
    exit_status: Optional[int]
    output: str


def _source_lines(cpp_sources: Sequence[str]) -> Tuple[Tuple[int, int], ...]:
    """The first and last line of each source in ``main.cpp``, which joins them with one
    newline (``_compile_generated_kernel``)."""

    spans = []
    first = 1
    for source in cpp_sources:
        last = first + source.count("\n")
        spans.append((first, last))
        first = last + 1
    return tuple(spans)


def _valid_packaged_header_lines(
    cpp_sources: object, packaged_header_lines: object
) -> bool:
    """Whether ``packaged_header_lines`` gives no header, or one tuple of header spans
    per source in ``cpp_sources`` (a tuple of strings), none in the first (the
    preamble), each ``(file name, first line, last line)`` inside its source, in order
    and apart."""

    if type(cpp_sources) is not tuple or any(type(s) is not str for s in cpp_sources):
        return False
    if packaged_header_lines == ():
        return True
    if (
        type(packaged_header_lines) is not tuple
        or len(packaged_header_lines) != len(cpp_sources)
        or packaged_header_lines[0] != ()
    ):
        return False
    for source, spans in zip(cpp_sources, packaged_header_lines):
        if type(spans) is not tuple:
            return False
        lines = source.count("\n") + 1
        after = 0
        for span in spans:
            if (
                type(span) is not tuple
                or len(span) != 3
                or type(span[0]) is not str
                or not span[0]
                or type(span[1]) is not int
                or type(span[2]) is not int
                or not after < span[1] <= span[2] <= lines
            ):
                return False
            after = span[2]
    return True


def _source_parts(
    cpp_sources: Sequence[str],
    packaged_header_lines: Sequence[Sequence[Tuple[str, int, int]]] = (),
) -> Tuple[Tuple[str, int, int], ...]:
    """Each run of lines of ``main.cpp`` with one origin, in order, as ``(origin, first
    line, last line)`` (``KernelBuildError.source_parts``): ``"preamble"`` for the first
    source; in each source after it, ``"packaged header <file>"`` for the lines code
    generation recorded for a header it placed there (``packaged_header_lines``, counted
    from 1 in that source; ``_JITBuildRequest``), and ``"generated code"`` for the
    rest."""

    parts: List[Tuple[str, int, int]] = []
    for index, (first, last) in enumerate(_source_lines(cpp_sources)):
        if index == 0:
            parts.append(("preamble", first, last))
            continue
        line = first
        spans = packaged_header_lines[index] if packaged_header_lines else ()
        for name, header_first, header_last in spans:
            start, end = first + header_first - 1, first + header_last - 1
            if start > line:
                parts.append(("generated code", line, start - 1))
            parts.append((f"packaged header {name}", start, end))
            line = end + 1
        if line <= last:
            parts.append(("generated code", line, last))
    return tuple(parts)


def _compile_generated_kernel(
    request: _JITBuildRequest, staging: str, *, toolchain_directory: Optional[str]
) -> Optional[_KernelBuildFailure]:
    """Build the kernel library in ``staging``: ``main.cpp``, then ``main.o``, then
    ``<name>.so``.

    Two programs, the compiler and then the linker driver, each under
    ``build_child_environment`` and nothing else.  The kernel's translation unit is its
    sources (the preamble and the generated code) and includes no torch, pybind11 or
    Python header, so no torch or Python path is passed; the snapshot's link flags name
    the OpenMP runtime torch loads (libgomp on Linux, libomp on macOS), so the kernel
    and torch share one.  Returns None on success, or how the build failed: the step
    (writing the files, compiling, linking), the failed command, as
    ``cd <staging> && <command>`` (the compiler's messages name ``main.cpp`` relative to
    ``staging``, which a failed build keeps), and its output or exit.
    """

    build_options = request.build_options
    files = _kernel_build_files(build_options, "\n".join(request.cpp_sources))
    for name, text in files:
        path = os.path.join(staging, name)
        try:
            with open(path, "w", encoding="utf-8") as written:
                written.write(text)
        except OSError as error:
            return _KernelBuildFailure(
                text=f"writing {path}\n{error}",
                step="write",
                exit_status=None,
                output=str(error),
            )
    compiler = _toolchain_command(build_options)
    environment = build_options.build_child_environment(toolchain_directory)
    for step in ("compile", "link"):
        if step == "compile":
            command = _kernel_compile_command(request)
        else:
            object_has_debug_info = _elf_object_has_debug_info(
                os.path.join(staging, "main.o")
            )
            command = (
                compiler
                + list(
                    _kernel_link_flags(
                        build_options, object_has_debug_info=object_has_debug_info
                    )
                )
                + ["main.o", "-o", f"{request.name}.so"]
                + list(request.extra_ldflags)
            )
        shown = f"cd {shlex.quote(staging)} && {shlex.join(command)}"
        try:
            completed = subprocess.run(
                command,
                cwd=staging,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
        except OSError as error:
            return _KernelBuildFailure(
                text=f"{shown}\n{error}", step=step, exit_status=None, output=str(error)
            )
        if completed.returncode != 0:
            output = (completed.stdout or b"").decode("utf-8", errors="replace")
            return _KernelBuildFailure(
                text=f"{shown}\nexited with status "
                f"{completed.returncode}:\n{output}",
                step=step,
                exit_status=completed.returncode,
                output=output,
            )
    return None


# The macros of a kernel's translation unit (kernel_macro_names), per build and packaged
# headers: (the build snapshot's cache key, headers) -> the names. Kept until
# compile_options.clear_build_snapshot_cache() (clear_kernel_macro_memo).
_kernel_macro_names_memo: Dict[Tuple[object, ...], FrozenSet[str]] = {}
_KERNEL_MACRO_MEMO_LIMIT = 64
# A macro in the compiler's ``-dM`` listing: ``#define``, the macro's name, then ``(``
# for a function-like macro, or a space before its replacement list, or the end of the
# line. The name is read whole, up to that ``(`` or space, as the compiler accepts it:
# GCC and Clang accept ``$`` and Unicode letters and digits in an identifier, and Clang
# prints such a name in UTF-8. A universal character name (``\u03C0``, ``\U000003C0``,
# C++23's ``\u{3C0}`` and ``\N{GREEK SMALL LETTER PI}``) names the same identifier as
# the character it stands for, so a name printed with one is read as that identifier
# (``_identifier``). A name read only as far as its ASCII letters would leave ``π`` out
# and list ``x`` for ``xπ``.
_UNIVERSAL_CHARACTER_NAME_SPELLING = (
    r"\\u\{[0-9A-Fa-f]+\}|\\u[0-9A-Fa-f]{4}|\\U[0-9A-Fa-f]{8}|\\N\{[^}\n]*\}"
)
_MACRO_DEFINITION = re.compile(
    rf"^#define[ \t]+((?:{_UNIVERSAL_CHARACTER_NAME_SPELLING}|[^\s(\\])+)",
    re.MULTILINE,
)
_UNIVERSAL_CHARACTER_NAME = re.compile(
    r"\\u\{([0-9A-Fa-f]+)\}|\\u([0-9A-Fa-f]{4})|\\U([0-9A-Fa-f]{8})|\\N\{([^}\n]*)\}"
)


def _identifier(spelling: str) -> str:
    """The identifier ``spelling`` names: each universal character name in it replaced
    by the character it stands for, as the compiler reads it (one it would refuse is
    kept as written)."""

    if "\\" not in spelling:
        return spelling

    def character(match: "re.Match[str]") -> str:
        delimited, short, long, name = match.groups()
        try:
            if name is not None:
                return unicodedata.lookup(name)
            return chr(int(delimited or short or long, 16))
        except (KeyError, ValueError, OverflowError):
            return match.group()

    return _UNIVERSAL_CHARACTER_NAME.sub(character, spelling)


def _listed_macro_names(listing: str) -> FrozenSet[str]:
    """The names of the macros a ``-dM`` listing defines (``_MACRO_DEFINITION``)."""

    return frozenset(_identifier(name) for name in _MACRO_DEFINITION.findall(listing))


# How many explicit refreshes this process has made (clear_kernel_macro_memo), and for
# each disk entry this process wrote, how many there had been when the lookup that wrote
# it began: after a refresh a disk entry is used only if a lookup this process began
# since wrote it.
_kernel_macro_refreshes = 0
_kernel_macro_written: Dict[str, int] = {}
# The version of the probe and of its disk entry's layout, and of how the listing is read:
# an entry written by an earlier reading is not used.
_KERNEL_MACRO_PROBE_VERSION = 14
# Threads that compile kernels at once share the inventory's state. _kernel_macro_lock
# guards the answers kept (_kernel_macro_names_memo), the count of refreshes, the
# lookups under way (_kernel_macro_lookups) and the paths watched
# (_kernel_macro_watched); it is never held while a file is read or the compiler runs.
# _kernel_macro_entry_lock makes this process's reading of a disk entry together with
# _kernel_macro_written one step, and its writing of both another, so an entry is
# never trusted on the record of another lookup's write.
_kernel_macro_lock = threading.Lock()
_kernel_macro_entry_lock = threading.Lock()


class _MacroLookup:
    """The lookups of one inventory under way in the process: they take ``lock`` in
    turn, so the compiler is asked once and the others find its answer kept;
    ``callers`` counts those that hold or wait for it."""

    __slots__ = ("lock", "callers")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.callers = 0


_kernel_macro_lookups: Dict[Tuple[object, ...], _MacroLookup] = {}


def _forget_other_threads_after_fork() -> None:
    """In a child that ``os.fork`` made, start the inventory's locks and its lookups
    under way afresh. The child has only the thread that forked: a lock another thread
    of the parent held when it forked stays held in the child, and a lookup it had
    under way never ends there, so a lookup in the child would wait for it for ever.
    The answers and texts kept stay: each is one a lookup or a read finished."""

    global _kernel_macro_lock, _kernel_macro_entry_lock, _packaged_text_lock
    global _kernel_macro_lookups
    _kernel_macro_lock = threading.Lock()
    _kernel_macro_entry_lock = threading.Lock()
    _packaged_text_lock = threading.Lock()
    _kernel_macro_lookups = {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_other_threads_after_fork)


def clear_kernel_macro_memo() -> None:
    """Forget the macro inventories kept in the process (``kernel_macro_names``) and
    stop trusting the disk entries written before: the next lookup of each asks the
    compiler again and writes its disk entry again. An explicit refresh so gives what a
    probe with no disk entry gives, whatever changed. A lookup under way when the
    refresh is made keeps its answer neither in the process nor, for later lookups,
    on disk."""

    global _kernel_macro_refreshes
    with _kernel_macro_lock:
        _kernel_macro_names_memo.clear()
        _kernel_macro_refreshes += 1


def kernel_macro_names(
    build_options: "KernelBuildOptions", packaged_headers: Tuple[str, ...] = ()
) -> FrozenSet[str]:
    """The names of the macros defined where a generated kernel's own code begins: those
    of the build's preamble (``build_options.preamble_source``), of the packaged headers
    ``packaged_headers`` that codegen places ahead of the kernel's function
    (``codegen.LLIRLowerer._packaged_header_parts``), of every header they include and of
    the compiler, under the kernel's own compiler and flags (``-dM -E``, which prints
    every macro defined at the end of the text it preprocesses), run as the kernel's
    build runs it, on a translation unit of the same name in a directory laid out as
    the build's (``_probe_kernel_macros``).

    A variable the generated code declares with one of these names would be replaced by
    the macro's text; codegen gives such a variable another name
    (``codegen.LLIRLowerer._with_unambiguous_names``). The names are asked of the
    compiler and kept on disk beside the toolchain probes (``toolchain_memo_directory``),
    keyed by the compiler, its flags, its environment and the text. The disk entry
    records what the preprocessor's answer depends on in the file system
    (``_preprocessor_file_states``): each file it read, and whether a header is at each
    path where it may have looked for one (an ``#include`` up to the header it found,
    every path ``__has_include`` tries). It is used only while every file read is the
    same file in the same state and a header is at exactly the same paths
    (``_recorded_state_holds``); when what is looked for is known only by
    preprocessing, no disk entry is written. An entry is written only when the state
    it records is the one the compiler read: each path it watches, and each directory
    those paths are in, was in the same state before the probe ran, and was observed
    late enough for a change to show (``_snapshot_holds``). In the process the names are
    kept by the build snapshot's cache key until
    ``compile_options.clear_build_snapshot_cache``, after which each is asked of the
    compiler again.

    Threads may ask at once. Those that ask for the same inventory wait for the first
    and take its answer; those that ask for different ones run their probes side by
    side.
    """

    memo_key = (build_options.cache_key, packaged_headers)
    with _kernel_macro_lock:
        names = _kernel_macro_names_memo.get(memo_key)
        if names is not None:
            return names
        lookup = _kernel_macro_lookups.get(memo_key)
        if lookup is None:
            lookup = _kernel_macro_lookups[memo_key] = _MacroLookup()
        lookup.callers += 1
    try:
        with lookup.lock:
            with _kernel_macro_lock:
                names = _kernel_macro_names_memo.get(memo_key)
                refreshes = _kernel_macro_refreshes
            if names is not None:
                return names
            names = _kernel_macro_names_of(build_options, packaged_headers, refreshes)
            with _kernel_macro_lock:
                # Kept only if no refresh was made while it was asked: it may have
                # been asked before the change the refresh was made for.
                if refreshes == _kernel_macro_refreshes:
                    if len(_kernel_macro_names_memo) >= _KERNEL_MACRO_MEMO_LIMIT:
                        _kernel_macro_names_memo.clear()
                    _kernel_macro_names_memo[memo_key] = names
            return names
    finally:
        with _kernel_macro_lock:
            lookup.callers -= 1
            if lookup.callers == 0:
                del _kernel_macro_lookups[memo_key]


def _file_states(paths: Sequence[str]) -> List[List[object]]:
    """Each path with the identity of the file there, ``[device, inode, size,
    modification time, status change time]`` (nanoseconds), or None when there is none.
    A file replaced by another (a rename over it) has another inode, and one written in
    place another status change time, even when its size and modification time were
    kept."""

    states: List[List[object]] = []
    for path in paths:
        try:
            status = os.stat(path)
        except OSError:
            states.append([path, None])
        else:
            states.append(
                [
                    path,
                    [
                        status.st_dev,
                        status.st_ino,
                        status.st_size,
                        status.st_mtime_ns,
                        status.st_ctime_ns,
                    ],
                ]
            )
    return states


def _dependency_paths(text: str, source: str) -> List[str]:
    r"""The files a make-style dependency list (``-MD -MF``) names, ``source`` excluded.

    The list is one rule, ``target: dependency ...``, whose lines a backslash before
    the newline continues. The compilers escape a file name for ``make``: ``$`` as
    ``$$``, ``#`` as ``\#``, and a space as ``\ `` after doubling the backslashes that
    precede it; any other backslash stands for itself.
    """

    text = text.replace("\\\r\n", " ").replace("\\\n", " ")
    words: List[str] = []
    word: List[str] = []
    index = 0
    while index < len(text):
        character = text[index]
        if character == "\\":
            run = index
            while run < len(text) and text[run] == "\\":
                run += 1
            following = text[run] if run < len(text) else ""
            count = run - index
            if following in (" ", "\t", "#"):
                word.append("\\" * (count // 2))
                if count % 2:
                    word.append(following)
                    index = run + 1
                else:
                    index = run
                continue
            word.append("\\" * count)
            index = run
            continue
        if character == "$" and text.startswith("$$", index):
            word.append("$")
            index += 2
            continue
        if character in " \t\r\n":
            if word:
                words.append("".join(word))
                word = []
            index += 1
            continue
        word.append(character)
        index += 1
    if word:
        words.append("".join(word))
    # The rule's target ends at the first word that ends with an unescaped colon.
    for position, item in enumerate(words):
        if item.endswith(":"):
            listed = words[position + 1 :]
            break
    else:
        listed = []
    return [path for path in listed if path != source]


# How the texts are read: as the preprocessor reads them. Translation phase 1 maps each
# line ending (CR LF, or CR alone) to a new-line, and GCC and Clang skip a UTF-8 byte
# order mark that begins a file (C++17, the kernel's language, has no trigraphs); phase 2
# deletes each backslash that ends a line with its new-line, so a logical line is one
# line (``_spliced``); phase 3 splits a logical line into preprocessing tokens and white
# space, each comment becoming white space: a block comment may span lines, and the
# logical line goes on after it. A preprocessing directive is a logical line whose first
# preprocessing token is ``#``, which the digraph ``%:`` also spells, with white space or
# comments before it and between it and the directive's name.
#
# Which lines are directives is found without following comments and literals through
# a whole text (``_TextScan``): a ``#`` counts when nothing but white space and comments
# can stand before it on its logical line, and the directive is then read from its ``#``
# as the preprocessor reads it (``_directive_rest``). Every directive is found so; a line
# that only looks like one, inside a block comment or a raw string literal, counts too,
# which can only add a path to watch or make the analysis refuse more.

# A backslash that ends a physical line, which translation phase 2 deletes with the
# newline. GCC and Clang also accept spaces between the backslash and the newline.
_LINE_SPLICE = re.compile(r"\\[ \t\f\v]*\n")
# White space within a line besides space and tab: form feed and vertical tab, and what
# Clang also takes for white space (with a warning), NUL and the Unicode space
# characters. A directive may hold any of them.
_OTHER_SPACE_CHARACTERS = "\f\v\0\x85\xa0 ᠎ -     　"
_SPACE_CHARACTERS = (
    " \t\f\v\0\x85\xa0 ᠎"
    + "".join(chr(code) for code in range(0x2000, 0x200B))
    + "    　"
)
_SPACE = f"[ \t{_OTHER_SPACE_CHARACTERS}]"
_OTHER_SPACE = f"[{_OTHER_SPACE_CHARACTERS}]"
_ONE_LINE_COMMENT = r"/\*[^\n]*?\*/"
# A character outside ASCII that may stand in an identifier: any but the white-space
# characters (``_SPACE_CHARACTERS``). The compilers accept fewer (Clang the characters
# Unicode's XID_Start and XID_Continue properties name, and more in its mathematical
# profile; GCC, before C++23, the ranges of C++11's Annex E), but a character in code
# outside a literal or a comment is in an identifier or is an error, so reading every
# one as an identifier character reads every identifier the compiler accepts whole.
_NON_ASCII_IDENTIFIER_CHARACTER = (
    r"[^\x00-\x7f\x85\xa0\u1680\u180e\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]"
)
# An identifier as GCC and Clang read one: ASCII letters and digits, ``_``, ``$``,
# those characters outside ASCII, and universal character names, which
# ``_identifier`` replaces by the characters they stand for.
_IDENTIFIER_CONTINUE = (
    rf"[0-9A-Za-z_$]|{_NON_ASCII_IDENTIFIER_CHARACTER}"
    rf"|{_UNIVERSAL_CHARACTER_NAME_SPELLING}"
)
_IDENTIFIER_TOKEN = (
    rf"(?:[A-Za-z_$]|{_NON_ASCII_IDENTIFIER_CHARACTER}"
    rf"|{_UNIVERSAL_CHARACTER_NAME_SPELLING})(?:{_IDENTIFIER_CONTINUE})*"
)
_IDENTIFIER = re.compile(_IDENTIFIER_TOKEN)
# What may not follow a directive's name for it to be that name: a character that
# continues an identifier, or a backslash that may begin a universal character name.
_NAME_ENDS = rf"(?![0-9A-Za-z_$\\]|{_NON_ASCII_IDENTIFIER_CHARACTER})"
# A number as the preprocessor reads one (a pp-number): an ASCII digit, or a period
# and one, then identifier characters, periods, exponent signs and digit separators
# (``'`` before an identifier character), so ``1'000`` holds no character literal.
_NUMBER_TOKEN = (
    rf"\.?[0-9](?:[eEpP][+-]|'(?:{_IDENTIFIER_CONTINUE})|\.|{_IDENTIFIER_CONTINUE})*"
)
# A string or character literal; one a line ends before its closing quote runs to the
# end of the line, as GCC and Clang read it (an apostrophe in an ``#error`` line).
_LITERAL_TOKEN = (
    r'(?:u8|[uUL])?"(?:\\.|[^"\\\n])*"?' r"|(?:u8|[uUL])?'(?:\\.|[^'\\\n])*'?"
)
# The preprocessing tokens of a logical line without comments: literals, numbers,
# identifiers, the punctuators of more than one character (the digraphs among them; a
# ``<`` before ``::`` and a character other than ``:`` or ``>`` is one by itself), and
# any other character but white space.
_TOKEN = re.compile(
    rf"{_LITERAL_TOKEN}|{_NUMBER_TOKEN}|{_IDENTIFIER_TOKEN}"
    r"|<(?=::(?![:>]))|%:%:|%:|<:|:>|<%|%>|##|->\*?|\.\.\.|\.\*|::|<=>|<<=?|>>=?"
    r"|[-+*/%&|^=!<>]=|&&|\|\||\+\+|--"
    r"|[^\s\0᠎]"
)
# The digraphs, as the punctuators they spell.
_DIGRAPHS = {"%:%:": "##", "%:": "#", "<:": "[", ":>": "]", "<%": "{", "%>": "}"}
# What ends a directive or changes how the rest of its line is read: a new-line, a
# comment (``/*`` alone when it is never closed), a literal, and the numbers and
# identifiers a literal could otherwise be taken to begin inside.
_DIRECTIVE_PIECE = re.compile(
    rf"\n|//[^\n]*|/\*.*?\*/|/\*|{_LITERAL_TOKEN}|{_NUMBER_TOKEN}|{_IDENTIFIER_TOKEN}",
    re.DOTALL,
)
# The encoding prefixes of a raw string literal, before its ``"``.
_RAW_STRING_PREFIXES = frozenset(("R", "u8R", "uR", "UR", "LR"))
# The directives that look for a file or may lead to a lookup.
_DIRECTIVE_NAMES = r"define|elif|if|include_next|include|import|embed"
# A ``#`` (or ``%:``) that may begin a directive, at the start of a line. Nearly every
# directive has only spaces and tabs before it (group 2) and between it and its name:
# the match then ends after the name (group 4), read whole (``#ifdef`` is not ``#if``),
# or after a definition's macro name (group 3) when spaces and tabs come before it.
# Otherwise it ends after the ``#``: one with a comment or another white-space
# character before it on its line (group 1), or after it.
_LINE_DIRECTIVE = re.compile(
    r"\n[ \t]*(?:"
    rf"((?:{_OTHER_SPACE}|{_ONE_LINE_COMMENT})(?:{_SPACE}|{_ONE_LINE_COMMENT})*)(?:#|%:)"
    r"|(#|%:)(?:"
    rf"[ \t]*(?:define[ \t]+({_IDENTIFIER_TOKEN})|({_DIRECTIVE_NAMES}){_NAME_ENDS})"
    rf"|(?=[ \t]*(?:{_OTHER_SPACE}|/\*))"
    r"))"
)
# A ``#`` (or ``%:``) that may begin a directive after the end of a block comment that
# began on an earlier line, up to its end.
_COMMENT_END_DIRECTIVE = re.compile(rf"\*/(?:{_SPACE}|{_ONE_LINE_COMMENT})*(?:#|%:)")
_SPACE_OR_COMMENTS = re.compile(rf"(?:{_SPACE}|/\*.*?\*/)+", re.DOTALL)
_DIRECTIVE_NAME = re.compile(rf"({_DIRECTIVE_NAMES}){_NAME_ENDS}")
_DEFINED_NAME = re.compile(rf"[ \t]+({_IDENTIFIER_TOKEN})")
# The preprocessing tokens of a whole text after translation phase 2, with its
# new-lines and comments, for reading it as phase 3 does (``_TextScan.read_exactly``).
_TEXT_TOKEN = re.compile(
    r"\n|//[^\n]*|/\*.*?(?:\*/|\Z)"
    rf"|{_LITERAL_TOKEN}|{_NUMBER_TOKEN}|{_IDENTIFIER_TOKEN}"
    r"|%:%:|##|%:|#|[^\s\0\u180e]",
    re.DOTALL,
)
# A parameter list that holds no comment and ends on its line.
_PLAIN_PARAMETER_LIST = re.compile(r"\([^()\n/]*\)")
_PARAMETER_LIST = re.compile(r"\([^()]*\)")
# The header name an ``#include`` names, when nothing but spaces and tabs comes before
# it.
_PLAIN_INCLUDED_HEADER = re.compile(r'[ \t]*(?:<([^>\n]*)>|"([^"\n]*)")')
_INCLUDE_DIRECTIVES = frozenset(("include", "include_next", "import", "embed"))


class _Operator(NamedTuple):
    """How an operator that looks for a file, or a macro that reaches one, does: the
    positions of a use's arguments that name the file; whether such an argument is read
    as written (an operator's own operand, which the lexer reads as one header name) or
    after macro replacement (a macro's argument); whether the search starts after the
    directory of the file it is in, as ``#include_next``'s does; and whether a disk
    entry can follow it."""

    slots: Tuple[int, ...]
    as_written: bool
    following: bool
    followed: bool


# The operators that look for a file without including it. ``__has_embed`` searches the
# directories ``#embed`` searches, which the compiler's ``-v`` report does not list, so a
# disk entry cannot follow its lookups.
_HEADER_OPERATORS: Dict[str, _Operator] = {
    "__has_include": _Operator((0,), True, False, True),
    "__has_include_next": _Operator((0,), True, True, True),
    "__has_embed": _Operator((0,), True, False, False),
}


def _spliced(text: str) -> str:
    """``text`` after translation phases 1 and 2: without a byte order mark before it,
    each line ending a new-line, and each backslash that ends a line deleted with the
    new-line, so a logical line is one line."""

    if text.startswith("﻿"):
        text = text[1:]
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _LINE_SPLICE.sub("", text) if "\\" in text else text


def _spelling(token: str) -> str:
    """The punctuator a digraph spells, or the identifier a spelling with universal
    character names names; any other token as written."""

    token = _DIGRAPHS.get(token, token)
    if "\\" in token and token[-1] not in "\"'":
        return _identifier(token)
    return token


def _directive_rest(text: str, start: int) -> Optional[str]:
    """The rest of the directive whose text goes on at ``text[start]`` (after
    translation phase 2), to the end of its logical line, as the preprocessor reads it:
    each comment replaced by as many spaces (a block comment may span lines, and the
    directive goes on after it), so a position in it is one in ``text`` after
    ``start``. None when it holds what is not read here: a raw string literal (whose
    line splices phase 2 must not delete), or a block comment never closed."""

    end = text.find("\n", start)
    if end < 0:
        end = len(text)
    if "/" not in text[start:end] and 'R"' not in text[start:end]:
        return text[start:end]
    pieces: List[str] = []
    copied = start
    for match in _DIRECTIVE_PIECE.finditer(text, start):
        piece = match.group()
        if piece == "\n":
            end = match.start()
            break
        if piece[0] == "/":
            if piece == "/*":
                return None
            pieces.append(text[copied : match.start()])
            pieces.append(" " * len(piece))
            copied = match.end()
            if piece[1] == "/":
                end = copied
                break
        elif piece in _RAW_STRING_PREFIXES and text.startswith('"', match.end()):
            return None
    else:
        end = len(text)
    pieces.append(text[copied:end])
    return "".join(pieces)


def _after_space(text: str, position: int) -> int:
    """Where the white space and comments (block comments may span lines) that begin
    at ``text[position]`` end."""

    match = _SPACE_OR_COMMENTS.match(text, position)
    return position if match is None else match.end()


def _defined_name(text: str, position: int) -> Optional[Tuple[str, int]]:
    """The macro a ``#define`` whose name ends at ``text[position]`` defines, and where
    its name ends; None when no identifier follows."""

    match = _DEFINED_NAME.match(text, position)
    if match is not None:
        return _identifier(match.group(1)), match.end()
    start = _after_space(text, position)
    match = _IDENTIFIER.match(text, start) if start > position else None
    if match is None:
        return None
    return _identifier(match.group()), match.end()


def _definition(text: str, position: int) -> Optional[Tuple[Optional[str], str]]:
    """The parameter list (with its parentheses; None for an object-like macro) and the
    replacement list (``_directive_rest``) of the definition whose macro name ends at
    ``text[position]``. A macro is function-like when ``(`` follows its name directly:
    a comment between them is white space. None when the directive is not read here."""

    if text.startswith("(", position):
        match = _PLAIN_PARAMETER_LIST.match(text, position)
        if match is not None:
            replacement = _directive_rest(text, match.end())
            return None if replacement is None else (match.group(), replacement)
        rest = _directive_rest(text, position)
        match = None if rest is None else _PARAMETER_LIST.match(rest)
        if rest is None or match is None:
            return None
        return match.group(), rest[match.end() :]
    replacement = _directive_rest(text, position)
    return None if replacement is None else (None, replacement)


def _included_header(text: str, position: int) -> Optional[Tuple[Optional[str], bool]]:
    """What the ``#include`` (or ``#include_next``, ``#import``) whose name ends at
    ``text[position]`` names: ``(name, quoted)`` for a header name, read from the
    characters as written up to its closing ``>`` or ``"``, as the compiler reads it;
    ``(None, False)`` for a header a macro names; None when the directive is not read
    here, or when GCC and Clang would read the name differently (a backslash before
    the closing quote, which Clang takes for an escape)."""

    match = _PLAIN_INCLUDED_HEADER.match(text, position)
    if match is not None:
        angled, quoted_name = match.groups()
        name, quoted = (angled, False) if angled is not None else (quoted_name, True)
    else:
        rest = _directive_rest(text, position)
        if rest is None:
            return None
        start = position + len(rest) - len(rest.lstrip(_SPACE_CHARACTERS))
        opening = text[start : start + 1]
        if opening not in ("<", '"'):
            return None, False
        closing = text.find(">" if opening == "<" else '"', start + 1)
        line_end = text.find("\n", start)
        if closing < 0 or 0 <= line_end < closing:
            return None, False
        name, quoted = text[start + 1 : closing], opening == '"'
    if quoted and name.endswith("\\"):
        return None
    return name, quoted


class _TextScan:
    """The directives of one text that look for a file or may lead to a lookup.

    ``text`` is the text after translation phase 2 with a new-line before its first
    line; ``path`` the file it is, or None. ``directives`` holds each such directive,
    in order, as ``(position, name, macro, introducer)``: where its name ends, or for a
    definition, where its macro's name ends, the macro it defines (None for the
    others), and where its ``#`` ends. A line that only looks like a directive, in a
    block comment or a raw string literal, is among them (``read_exactly`` tells).
    ``unread`` holds where the ``#`` of each ``#define`` ends whose macro's name is
    not read here."""

    __slots__ = (
        "path",
        "text",
        "directives",
        "unread",
        "_definitions",
        "_rests",
        "_exact",
    )

    def __init__(self, path: Optional[str], text: str) -> None:
        self.path = path
        self.text = text = text if text.startswith("\n") else "\n" + text
        found: Dict[int, Tuple[str, Optional[str], int]] = {}
        self.unread: List[int] = []
        introducers: List[int] = []
        for match in _LINE_DIRECTIVE.finditer(text):
            before, _, macro, name = match.groups()
            if before is not None or (macro is None and name is None):
                introducers.append(match.end() if before is not None else match.end(2))
            elif macro is not None:
                found[match.end()] = ("define", _identifier(macro), match.end(2))
            elif name != "define":
                found[match.end()] = (name, None, match.end(2))
            else:  # a comment, or another white-space character, before the macro
                self._add_definition(found, match.end(), match.end(2))
        if "*/" in text:
            introducers.extend(
                match.end() for match in _COMMENT_END_DIRECTIVE.finditer(text)
            )
        for introducer in introducers:
            named = _DIRECTIVE_NAME.match(text, _after_space(text, introducer))
            if named is None:
                continue
            if named.group(1) == "define":
                self._add_definition(found, named.end(), introducer)
            else:
                found[named.end()] = (named.group(1), None, introducer)
        self.directives: List[Tuple[int, str, Optional[str], int]] = [
            (position, name, macro, introducer)
            for position, (name, macro, introducer) in sorted(found.items())
        ]
        self._definitions: Dict[int, Optional[Tuple[Optional[str], str]]] = {}
        self._rests: Dict[int, Optional[str]] = {}
        self._exact: List[Optional[FrozenSet[int]]] = []

    def _add_definition(
        self,
        found: Dict[int, Tuple[str, Optional[str], int]],
        position: int,
        introducer: int,
    ) -> None:
        defined = _defined_name(self.text, position)
        if defined is not None:
            found[defined[1]] = ("define", defined[0], introducer)
        else:
            self.unread.append(introducer)

    def defines(self) -> Iterable[Tuple[str, int]]:
        """Each macro the text defines, with where its name ends."""

        return (
            (cast(str, macro), position)
            for position, name, macro, _ in self.directives
            if name == "define"
        )

    def read_exactly(self) -> Optional[FrozenSet[int]]:
        """Where the ``#`` of each directive the preprocessor sees in the text ends,
        from the whole text read as phase 3 reads it: a ``#`` or ``%:`` that is the
        first preprocessing token of its logical line, a comment counting as white
        space (a block comment spanning lines leaves the line it began on going).
        None when the text holds a raw string literal, whose line splices phase 2
        must not have deleted."""

        if not self._exact:
            text = self.text
            found: Optional[Set[int]] = set()
            first = True
            for match in _TEXT_TOKEN.finditer(text):
                token = match.group()
                if token == "\n":
                    first = True
                    continue
                if token[0] == "/" and token[1:2] in ("/", "*"):
                    continue
                if token in _RAW_STRING_PREFIXES and text.startswith('"', match.end()):
                    found = None
                    break
                if first and (token == "#" or token == "%:"):
                    cast(Set[int], found).add(match.end())
                first = False
            self._exact.append(None if found is None else frozenset(found))
        return self._exact[0]

    def definition(self, position: int) -> Optional[Tuple[Optional[str], str]]:
        """``_definition`` of the macro whose name ends at ``position``, read once."""

        if position not in self._definitions:
            self._definitions[position] = _definition(self.text, position)
        return self._definitions[position]

    def rest(self, position: int) -> Optional[str]:
        """``_directive_rest`` from ``position``, read once."""

        if position not in self._rests:
            self._rests[position] = _directive_rest(self.text, position)
        return self._rests[position]


def _include_search_directories(
    verbose_output: str,
) -> Tuple[List[str], List[str], List[str]]:
    """The directories the compiler searches for a header, from its ``-v`` output, in
    order: those for a quoted name only, those for any name, and the framework
    directories among the latter."""

    quoted: List[str] = []
    every: List[str] = []
    frameworks: List[str] = []
    section: Optional[List[str]] = None
    for line in verbose_output.splitlines():
        if line.startswith('#include "..." search starts here'):
            section = quoted
        elif line.startswith("#include <...> search starts here"):
            section = every
        elif line.startswith("End of search list"):
            section = None
        elif section is not None and line.startswith(" "):
            directory = line.strip()
            if directory.endswith(" (framework directory)"):
                directory = directory[: -len(" (framework directory)")]
                frameworks.append(directory)
            section.append(directory)
    return quoted, every, frameworks


_ABSENT_SEARCH_DIRECTORY = re.compile(
    r'^ignoring nonexistent directory "(.*)"[ \t\r]*$', re.MULTILINE
)


def _absent_search_directories(verbose_output: str) -> List[str]:
    """The header search directories the compiler was given and left out of its search
    list, from its ``-v`` output (GCC and Clang print ``ignoring nonexistent directory
    "..."``), as it names them. Once one of them is a directory the compiler searches
    it, in its place in the order."""

    return _ABSENT_SEARCH_DIRECTORY.findall(verbose_output)


def _is_directory(path: str) -> bool:
    """Whether ``path`` is a directory, symbolic links followed, as the compiler checks
    a search directory."""

    try:
        return stat.S_ISDIR(os.stat(path).st_mode)
    except (OSError, ValueError):
        return False


def _under(path: str, directory: str) -> bool:
    return path.startswith(directory.rstrip("/") + "/")


def _header_candidates(
    name: str,
    quoted: bool,
    including_file: Optional[str],
    search: Tuple[List[str], List[str], List[str]],
    following: bool = False,
) -> Tuple[List[str], int]:
    """The paths the compiler may try for the header ``name`` (quoted or in angle
    brackets), named in the file ``including_file`` (None: a text in no directory a
    header could be in), in order, and how many of them it may try even when one of
    them holds a header.

    ``#include`` tries the including file's directory (for a quoted name), then the
    search directories, and stops at the first path that holds a header.
    ``#include_next`` and ``__has_include_next`` start after the search directory the
    including file was found in, or from the start when it was found in none: which one
    it was is not known here, so every path up to the latest possible start is tried,
    and only a header after it ends the search."""

    if os.path.isabs(name):
        return [name], 0
    quoted_directories, directories, frameworks = search
    whole = quoted_directories + directories
    order: List[str] = []
    if quoted and including_file is not None:
        order.append(os.path.dirname(including_file))
    order.extend(whole if quoted or following else directories)
    settled = 0
    if following and including_file is not None:
        found_in = [
            position
            for position, directory in enumerate(whole)
            if _under(including_file, directory)
        ]
        if found_in:
            # Paths before the first that may follow the including file's directory.
            settled = len(order) - len(whole) + max(found_in) + 1
    paths: List[str] = []
    passed = 0
    for position, directory in enumerate(order):
        if directory in frameworks:
            framework, _, rest = name.partition("/")
            if rest:
                for kind in ("Headers", "PrivateHeaders"):
                    paths.append(
                        os.path.join(directory, f"{framework}.framework", kind, rest)
                    )
        else:
            paths.append(os.path.join(directory, name))
        if position < settled:
            passed = len(paths)
    return paths, passed


# A header of a framework nested in another (``<outer>.framework/Frameworks/<name>
# .framework/Headers/<file>``, or ``PrivateHeaders``), which Clang finds as
# ``<name>/<file>`` (``_subframework_candidates``).
_SUBFRAMEWORK_HEADER = re.compile(
    r"\.framework/Frameworks/([^/]+)\.framework/(?:Headers|PrivateHeaders)/(.+)$"
)


def _subframework_candidates(name: str, contexts: Iterable[Optional[str]]) -> List[str]:
    """The paths Clang tries for the header ``name`` in the frameworks nested in the
    framework of each file of ``contexts``, after the search directories hold none:
    for ``<sub>/<file>`` from a file whose path holds ``.framework/`` (the first
    ``.framework``, as Clang reads it), ``<that framework>/Frameworks/<sub>.framework/
    Headers/<file>``, then ``PrivateHeaders``. Clang tries the framework of the file
    that looks, then of each file that includes it, in turn."""

    framework, slash, rest = name.partition("/")
    if not slash:
        return []
    paths: List[str] = []
    for context in contexts:
        if context is None:
            continue
        position = context.find(".framework")
        if position < 0 or context[position + 10 : position + 11] not in ("/", "\\"):
            continue
        nested = f"{context[: position + 11]}Frameworks/{framework}.framework/"
        paths.extend(
            nested + kind + "/" + rest for kind in ("Headers", "PrivateHeaders")
        )
    return list(dict.fromkeys(paths))


def _names_in_search_directories(
    path: str, search: Tuple[List[str], List[str], List[str]]
) -> List[str]:
    """Each name under which a search directory holds ``path``: its path relative to
    each search directory above it, and ``<framework>/<file>`` for a framework's
    header, and for a header of a framework nested in another, the name Clang finds
    it by (``_subframework_candidates``)."""

    quoted_directories, directories, frameworks = search
    names: List[str] = []
    nested = _SUBFRAMEWORK_HEADER.search(path)
    if nested is not None:
        names.append(f"{nested.group(1)}/{nested.group(2)}")
    for directory in quoted_directories + directories:
        if not _under(path, directory):
            continue
        relative = path[len(directory.rstrip("/")) + 1 :]
        if directory in frameworks:
            framework, _, rest = relative.partition("/")
            kind, _, header = rest.partition("/")
            if framework.endswith(".framework") and kind in (
                "Headers",
                "PrivateHeaders",
            ):
                names.append(f"{framework[: -len('.framework')]}/{header}")
        else:
            names.append(relative)
    return names


def _resolves_to_header(path: str) -> bool:
    """Whether a lookup of ``path`` finds a header: something other than a directory
    is there, symbolic links followed, as GCC and Clang look (a directory is passed
    over; a dangling link is nothing)."""

    try:
        return not stat.S_ISDIR(os.stat(path).st_mode)
    except (OSError, ValueError):
        return False


def _arguments(
    tokens: Sequence["re.Match[str]"], opening: int
) -> Optional[List[List["re.Match[str]"]]]:
    """The arguments of the call whose ``(`` is ``tokens[opening]``, split at the commas
    outside nested parentheses; None when the call does not close on the line."""

    depth = 0
    arguments: List[List["re.Match[str]"]] = [[]]
    for token in tokens[opening + 1 :]:
        spelling = token.group()
        if spelling == "(":
            depth += 1
        elif spelling == ")":
            if depth == 0:
                return arguments
            depth -= 1
        elif spelling == "," and depth == 0:
            arguments.append([])
            continue
        arguments[-1].append(token)
    return None


def _header_argument(
    argument: Sequence["re.Match[str]"],
    line: str,
    as_written: Optional[str],
    parameters: Sequence[str],
    macro_names: Callable[[], FrozenSet[str]],
) -> Union[Tuple[str, bool], int, None]:
    """What one argument that names a header names: ``(name, quoted)`` for a header
    name, the position of the enclosing macro's parameter it is, or None when only
    preprocessing can tell (another macro, text that is no header name, or an angle-
    bracket name with a macro in it that replacement would change).

    ``line`` is the text the argument's tokens are in (``_directive_rest``). An
    operator's own operand is read as written (``as_written`` is then ``line`` before
    its comments were replaced): the lexer reads ``<`` up to the first ``>`` as one
    header name, comments and all, so a comment inside one leaves it to preprocessing.
    A macro's argument is a sequence of tokens, joined as GCC and Clang join them: a
    space where white space came before a token, none at the end."""

    if not argument:
        return None
    first = argument[0].group()
    if len(argument) == 1 and first.startswith('"'):
        if len(first) < 2 or not first.endswith('"'):
            return None
        return first[1:-1], True
    if first == "<" and len(argument) > 1 and argument[-1].group() == ">":
        start, end = argument[0].end(), argument[-1].start()
        if as_written is not None:
            name = as_written[start:end]
            return (
                (name, False) if ">" not in name and name == line[start:end] else None
            )
        inner = argument[1:-1]
        words = {
            _spelling(token.group())
            for token in inner
            if _IDENTIFIER.fullmatch(token.group())
        }
        if words & set(parameters) or words & macro_names():
            return None
        pieces: List[str] = []
        previous = start
        for token in inner:
            pieces.append(" " * (token.start() > previous) + token.group())
            previous = token.end()
        return "".join(pieces), False
    if len(argument) == 1 and _spelling(first) in parameters:
        return list(parameters).index(_spelling(first))
    return None


def _parameters(parameter_list: Optional[str]) -> List[str]:
    """The parameter names of a function-like macro's ``(...)``; none for an
    object-like macro."""

    if parameter_list is None:
        return []
    return [
        _identifier(name.strip(_SPACE_CHARACTERS))
        for name in parameter_list[1:-1].split(",")
    ]


# Token pasting (``##``) and lookups. A paste builds one identifier from the spellings
# of its operands while a macro is replaced, so an operator that looks for a file
# (``#define FEATURE(x) __has_ ## x`` and ``#if FEATURE(include)("f.h")``) can be used
# where no text spells its name. Such an operator is evaluated only in the condition of
# a ``#if`` or ``#elif`` (GCC and Clang refuse one anywhere else), so a paste matters only
# in a macro a condition may replace. ``_paste_may_form_lookup`` follows the macros
# every condition may replace, as the preprocessor would, and computes what each paste
# can form from the arguments it is given where they are known: ``__GLIBC_USE_ ## F``
# forms only names that begin ``__GLIBC_USE_``, and ``__stdint_join3(INT, n, _MAX)``
# only names that begin ``INT`` and end ``_MAX``, whatever ``n`` is.


class _PasteDefinition(NamedTuple):
    """One definition of a macro, for following pastes: its parameters (``...`` as
    ``__VA_ARGS__``), whether it is function-like, whether its last parameter is
    variadic, the tokens of its replacement list (identifiers as ``_identifier`` gives
    them), and the positions of the operands of each chain of pastes in it
    (``a ## b ## c``)."""

    parameters: Tuple[str, ...]
    function_like: bool
    variadic: bool
    tokens: Tuple[str, ...]
    chains: Tuple[Tuple[int, ...], ...]


def _paste_tokens(text: str) -> Tuple[str, ...]:
    """The preprocessing tokens of ``text``, a logical line without comments
    (``_directive_rest``), as the punctuators and identifiers they spell
    (``_spelling``)."""

    found = _TOKEN.findall(text)
    if "\\" in text or "%" in text or "<" in text or ":" in text:
        return tuple(_spelling(token) for token in found)
    return tuple(found)


def _paste_chains(tokens: Sequence[str]) -> Tuple[Tuple[int, ...], ...]:
    """The positions of the operands of each chain of ``##`` in ``tokens``. An
    operand is one token, or ``__VA_OPT__`` with its parenthesized group."""

    count = len(tokens)

    def after(position: int) -> int:
        if (
            tokens[position] == "__VA_OPT__"
            and position + 1 < count
            and tokens[position + 1] == "("
        ):
            depth = 0
            for index in range(position + 1, count):
                if tokens[index] == "(":
                    depth += 1
                elif tokens[index] == ")":
                    depth -= 1
                    if depth == 0:
                        return index + 1
            return count
        return position + 1

    chains: List[Tuple[int, ...]] = []
    position = 0
    while position < count:
        end = after(position)
        if end + 1 < count and tokens[end] == "##":
            operands = [position]
            while end + 1 < count and tokens[end] == "##":
                operands.append(end + 1)
                end = after(end + 1)
            chains.append(tuple(operands))
        position = end
    return tuple(chains)


def _paste_parameters(parameter_list: Optional[str]) -> Tuple[Tuple[str, ...], bool]:
    """The parameters of a macro's ``(...)`` (``...`` as ``__VA_ARGS__``, GCC's
    ``name...`` as ``name``), and whether the last is variadic."""

    if parameter_list is None:
        return (), False
    names: List[str] = []
    variadic = False
    for name in parameter_list[1:-1].split(","):
        name = name.strip()
        variadic = name.endswith("...")
        if variadic:
            name = name[:-3].strip() or "__VA_ARGS__"
        names.append(_identifier(name))
    return tuple(names), variadic


def _call_arguments(tokens: Sequence[str], opening: int) -> Optional[List[List[str]]]:
    """The arguments of the call whose ``(`` is ``tokens[opening]``; None when it does
    not close in ``tokens``."""

    depth = 0
    arguments: List[List[str]] = [[]]
    for token in tokens[opening + 1 :]:
        if token == "(":
            depth += 1
        elif token == ")":
            if depth == 0:
                return arguments
            depth -= 1
        elif token == "," and depth == 0:
            arguments.append([])
            continue
        arguments[-1].append(token)
    return None


# A part of what a paste can form that is not known: any spelling, the empty one
# included.
_ANY_SPELLING = None
# What a call gives the parameters of the macro it calls, in order: each argument's
# tokens, or None when they are not known; None for a macro named without a call.
_CallValues = Optional[Tuple[Optional[Tuple[str, ...]], ...]]
# The same, by parameter, for one definition.
_Arguments = Optional[Dict[str, Optional[Tuple[str, ...]]]]


class _PasteFollower:
    """Whether a paste in a macro that a ``#if`` or ``#elif`` of ``scans`` may replace
    can form one of ``operators``: an operator that looks for a file, or a macro that
    reaches one (``_looked_up_headers``); ``forms_lookup`` answers.

    Every condition's macros are followed, and the macros in their replacement lists,
    however deep, each definition of a name (any of them may be the one in effect),
    with the arguments of each call. A paste of a parameter takes the argument as
    written (its last token on the left of a chain, its first on the right); another
    use of a parameter takes the argument after replacement, known when it names no
    macro. A part of a paste is any spelling when it is not known: a parameter of a
    macro named without a call or called with arguments not known, ``__VA_ARGS__``,
    ``__VA_OPT__``, an argument that pastes itself. A paste that can form the name of
    a macro follows that macro, with arguments not known. The analysis counts more than
    the preprocessor would: a definition or condition in a comment, a stringized
    parameter pasted, a macro whatever is defined where it is used. A condition or a
    definition it follows whose text is not read here (``_directive_rest``) may form
    one."""

    def __init__(self, scans: Sequence[_TextScan], operators: FrozenSet[str]) -> None:
        self.scans = scans
        self.operators = operators
        # Each macro's definitions, as where they are (the scan, where the macro's
        # name ends), and each condition's place (the scan, where ``if`` ends).
        self.index: Dict[str, List[Tuple[int, int]]] = {}
        self.conditions: List[Tuple[int, int]] = []
        for place, scan in enumerate(scans):
            for position, name, macro, _ in scan.directives:
                if name == "if" or name == "elif":
                    self.conditions.append((place, position))
                elif macro is not None:
                    known = self.index.get(macro)
                    if known is None:
                        self.index[macro] = [(place, position)]
                    else:
                        known.append((place, position))
        self.parsed: Dict[str, Optional[List[_PasteDefinition]]] = {}
        self.names: List[str] = []
        self.formed_by: Dict[Tuple[Optional[str], ...], Tuple[bool, List[str]]] = {}
        # The macros to follow: (True, name, call) to follow the macros its
        # replacement list names, (False, name, None) to compute its pastes with
        # arguments not known.
        self.pending: List[Tuple[bool, str, _CallValues]] = []
        self.scheduled: Set[Tuple[bool, str, _CallValues]] = set()

    def forms_lookup(self) -> bool:
        if not self.index:
            return False
        # Most conditions are written many times (``#if defined(__cplusplus)``); one
        # replaces the same way wherever it is.
        seen: Set[str] = set()
        for place, position in self.conditions:
            condition = self.scans[place].rest(position)
            if condition is None:
                return True
            if condition in seen:
                continue
            seen.add(condition)
            tokens = _paste_tokens(condition)
            if self._replaces_to_lookup(tokens, {}, frozenset()):
                return True
            while self.pending:
                if self._follow(*self.pending.pop()):
                    return True
        return False

    def _follow(self, replaced: bool, name: str, call: _CallValues) -> bool:
        definitions = self._definitions(name)
        if definitions is None:
            return True
        for definition in definitions:
            arguments = _bound_arguments(definition, call)
            if not replaced:
                if self._pastes_form_lookup(definition, None):
                    return True
                continue
            # Another use of a parameter takes the argument after replacement.
            uses = {
                parameter: (
                    None
                    if arguments is None
                    or arguments[parameter] is None
                    or any(token in self.index for token in arguments[parameter] or ())
                    else arguments[parameter]
                )
                for parameter in definition.parameters
            }
            pasted = frozenset(
                operand for operands in definition.chains for operand in operands
            )
            if self._replaces_to_lookup(definition.tokens, uses, pasted):
                return True
        if not replaced:
            self._schedule((True, name, None))
        return False

    def _schedule(self, item: Tuple[bool, str, _CallValues]) -> None:
        if item not in self.scheduled:
            self.scheduled.add(item)
            self.pending.append(item)

    def _definitions(self, name: str) -> Optional[List[_PasteDefinition]]:
        """Each definition of ``name``; None when one is not read here."""

        if name in self.parsed:
            return self.parsed[name]
        found: Optional[List[_PasteDefinition]] = []
        for place, position in self.index.get(name, ()):
            parts = self.scans[place].definition(position)
            if parts is None:
                found = None
                break
            parameter_list, replacement = parts
            tokens = _paste_tokens(replacement)
            parameters, variadic = _paste_parameters(parameter_list)
            cast(List[_PasteDefinition], found).append(
                _PasteDefinition(
                    parameters,
                    parameter_list is not None,
                    variadic,
                    tokens,
                    _paste_chains(tokens) if "##" in tokens else (),
                )
            )
        self.parsed[name] = found
        return found

    def _formed(self, pattern: Tuple[Optional[str], ...]) -> Tuple[bool, List[str]]:
        """Whether ``pattern`` (spellings and ``_ANY_SPELLING``) can spell one of the
        operators, and the names of the macros it can spell."""

        known = self.formed_by.get(pattern)
        if known is not None:
            return known
        expression = re.compile(
            "".join(
                ".*" if part is _ANY_SPELLING else re.escape(part) for part in pattern
            ),
            re.DOTALL,
        )
        if not self.names:
            self.names.extend(sorted(self.index))
        candidates: Sequence[str] = self.names
        if pattern and pattern[0] is not _ANY_SPELLING:
            first = bisect.bisect_left(self.names, pattern[0])
            last = bisect.bisect_left(self.names, pattern[0] + "\U0010ffff")
            candidates = self.names[first:last]
        known = self.formed_by[pattern] = (
            any(expression.fullmatch(name) for name in self.operators),
            [name for name in candidates if expression.fullmatch(name)],
        )
        return known

    def _pastes_form_lookup(
        self, definition: _PasteDefinition, arguments: _Arguments
    ) -> bool:
        for operands in definition.chains:
            looks, macros = self._formed(
                _paste_pattern(definition, operands, arguments)
            )
            if looks:
                return True
            for macro in macros:
                self._schedule((False, macro, None))
        return False

    def _replaces_to_lookup(
        self,
        tokens: Sequence[str],
        parameters: Dict[str, Optional[Tuple[str, ...]]],
        pasted: FrozenSet[int],
    ) -> bool:
        """Follow the macros ``tokens`` names, but the operands of its own pastes
        (``pasted``). ``parameters`` are those of the macro whose replacement list
        ``tokens`` is, each with the tokens it is replaced by, or None when they are
        not known."""

        for position, token in enumerate(tokens):
            if position in pasted or token not in self.index:
                continue
            call: _CallValues = None
            if position + 1 < len(tokens) and tokens[position + 1] == "(":
                given = _call_arguments(tokens, position + 1)
                if given is not None:
                    call = tuple(_argument_value(words, parameters) for words in given)
            definitions = self._definitions(token)
            if definitions is None:
                return True
            for definition in definitions:
                if self._pastes_form_lookup(
                    definition, _bound_arguments(definition, call)
                ):
                    return True
            self._schedule((True, token, call))
        return False


def _argument_value(
    words: Sequence[str], parameters: Dict[str, Optional[Tuple[str, ...]]]
) -> Optional[Tuple[str, ...]]:
    """The tokens of one argument of a call in a replacement list, with the parameters
    of the macro it belongs to replaced (``parameters``); None when they are not
    known."""

    if "##" in words or "__VA_OPT__" in words:
        return None
    value: List[str] = []
    for word in words:
        if word in parameters:
            replacement = parameters[word]
            if replacement is None:
                return None
            value.extend(replacement)
        else:
            value.append(word)
    return tuple(value)


def _bound_arguments(definition: _PasteDefinition, call: _CallValues) -> _Arguments:
    """What ``call`` gives each parameter of ``definition``: a variadic one is not
    known."""

    if call is None or not definition.function_like:
        return None
    arguments: Dict[str, Optional[Tuple[str, ...]]] = {}
    last = len(definition.parameters) - 1
    for place, parameter in enumerate(definition.parameters):
        if definition.variadic and place == last:
            arguments[parameter] = None
        else:
            arguments[parameter] = call[place] if place < len(call) else ()
    return arguments


def _paste_pattern(
    definition: _PasteDefinition, operands: Tuple[int, ...], arguments: _Arguments
) -> Tuple[Optional[str], ...]:
    """What the paste of ``operands`` in ``definition`` can form, called with
    ``arguments`` (None: not known): its known spellings and ``_ANY_SPELLING``, in
    order, adjacent spellings joined."""

    parts: List[Optional[str]] = []
    for place, position in enumerate(operands):
        token = definition.tokens[position]
        part: Optional[str] = token
        if definition.function_like and token in definition.parameters:
            argument = None if arguments is None else arguments.get(token)
            if argument is None:
                part = _ANY_SPELLING
            elif not argument:
                part = ""
            elif len(argument) == 1:
                part = argument[0]
            elif place == 0:
                part = argument[-1]
            elif place == len(operands) - 1:
                part = argument[0]
            else:
                part = _ANY_SPELLING
        elif token in ("__VA_ARGS__", "__VA_OPT__", ")"):
            part = _ANY_SPELLING
        if part == "":
            continue
        if parts and part is _ANY_SPELLING and parts[-1] is _ANY_SPELLING:
            continue
        if parts and part is not _ANY_SPELLING and parts[-1] is not _ANY_SPELLING:
            parts[-1] = cast(str, parts[-1]) + cast(str, part)
            continue
        parts.append(part)
    return tuple(parts)


def _paste_may_form_lookup(
    scans: Sequence[_TextScan], operators: FrozenSet[str]
) -> bool:
    """Whether a token paste a ``#if`` or ``#elif`` of ``scans`` may replace can form
    one of ``operators`` (``_PasteFollower``)."""

    return _PasteFollower(scans, operators).forms_lookup()


def _looked_up_headers(
    texts: Sequence[Tuple[Optional[str], str]],
    macro_names: Callable[[], FrozenSet[str]] = frozenset,
) -> Optional[List[Tuple[str, bool, Optional[str], bool]]]:
    """``_lookups_in`` the texts ``texts``: pairs of the file a text is, or None, and
    the text after translation phase 2 (``_spliced``)."""

    return _lookups_in([_TextScan(path, text) for path, text in texts], macro_names)


def _lookups_in(
    scans: Sequence[_TextScan],
    macro_names: Callable[[], FrozenSet[str]] = frozenset,
) -> Optional[List[Tuple[str, bool, Optional[str], bool]]]:
    """Each header ``__has_include`` or ``__has_include_next`` looks for in the
    directives of ``scans``, as ``(name, quoted, including file, following)``: those
    named by a header name, given to the operator directly or through macros that reach
    it, however many deep. A macro reaches an operator when its replacement list is one
    (an alias, as ``#define HAS __has_include``) or passes one of its parameters to one
    (glibc's ``__glibc_has_include(header)``). A header name written inside a macro's
    definition is looked for from the file the macro is used in, which is not known
    here: a quoted or ``_next`` one is given once for each file of ``scans``. The
    preprocessor evaluates an operator only in the condition of a ``#if`` or ``#elif``
    (GCC and Clang refuse one anywhere else), so the conditions and the definitions are
    read, and no other line.

    None when only preprocessing can tell what is looked for: a header named by a
    macro, an operator or such a macro used any other way than called or tested with
    ``defined``, ``__has_embed`` called, a macro that reaches an operator named with a
    character outside ASCII (a use may spell it with universal character names, which
    are not followed here), a token paste that a condition may replace and that can
    form an operator or such a macro (``_paste_may_form_lookup``), whose name no text
    spells, or a directive that holds an operator's name and whose text is not read
    here (``_directive_rest``). ``macro_names`` gives the names that are macros
    somewhere, for a header name in angle brackets inside a macro's definition or
    argument, which macro replacement reads token by token.

    The directives are those ``_TextScan`` finds, which may include a line that only
    looks like one, inside a block comment. When one of them would make the answer
    None, the texts that hold an operator's name are read again whole
    (``_TextScan.read_exactly``), and only their directives the preprocessor sees are
    used.
    """

    found, refused = _lookups_read(scans, macro_names, False)
    if refused:
        found, refused = _lookups_read(scans, macro_names, True)
    return found


def _lookups_read(
    scans: Sequence[_TextScan],
    macro_names: Callable[[], FrozenSet[str]],
    exactly: bool,
) -> Tuple[Optional[List[Tuple[str, bool, Optional[str], bool]]], bool]:
    """``_lookups_in``, with the directives of the texts that hold an operator's name
    read exactly or not, and whether a directive of those texts made the answer
    None."""

    reader = _LookupReader(scans, macro_names, exactly)
    if not reader.find_operators():
        return None, True
    if not all(name.isascii() for name in reader.operators):
        return None, True
    if _paste_may_form_lookup(scans, frozenset(reader.operators)):
        return None, False
    if not reader.record_lookups():
        return None, True
    return reader.headers, False


class _LookupReader:
    """The lookups of the uses of the header operators, and of the macros that reach
    them, in ``scans`` (``_lookups_in``), with the directives of the texts that hold
    an operator's name read exactly (``_TextScan.read_exactly``) or not.
    ``operators`` maps each operator and each macro that reaches one to how it looks;
    ``headers`` holds the lookups found."""

    def __init__(
        self,
        scans: Sequence[_TextScan],
        macro_names: Callable[[], FrozenSet[str]],
        exactly: bool,
    ) -> None:
        self.scans = scans
        self.macro_names = macro_names
        self.exactly = exactly
        self.operators: Dict[str, _Operator] = dict(_HEADER_OPERATORS)
        self.headers: List[Tuple[str, bool, Optional[str], bool]] = []
        self.every_file: List[Optional[str]] = [scan.path for scan in scans] or [None]
        # The scans each operator's name is written in, each name looked for once.
        self.written_in: Dict[str, List[int]] = {}

    def holding(self) -> List[int]:
        """The places in ``scans`` of the texts that hold an operator's name."""

        for name in self.operators:
            if name not in self.written_in:
                self.written_in[name] = [
                    place for place, scan in enumerate(self.scans) if name in scan.text
                ]
        return sorted(set(chain.from_iterable(self.written_in.values())))

    def directives(self, place: int) -> Iterable[Tuple[int, str, Optional[str], int]]:
        """The directives of the text at ``place`` that are read."""

        scan = self.scans[place]
        seen = scan.read_exactly() if self.exactly else None
        if seen is None:
            return scan.directives
        return (directive for directive in scan.directives if directive[3] in seen)

    def all_definitions_read(self, place: int) -> bool:
        """Whether the macro of each ``#define`` of the text at ``place`` is read:
        one that is not may name an operator, or a macro that reaches one."""

        scan = self.scans[place]
        seen = scan.read_exactly() if self.exactly else None
        return not any(seen is None or unread in seen for unread in scan.unread)

    def uses(
        self,
        tokens: Sequence["re.Match[str]"],
        line: str,
        original: Optional[str],
        parameters: Sequence[str],
        including: Optional[str],
    ) -> Optional[Tuple[Dict[int, Tuple[bool, bool]], Optional[_Operator]]]:
        """Record the lookups of the uses of operators in ``tokens``, those of ``line``:
        the replacement list of a definition with ``parameters`` (``original`` None),
        or the condition of a directive of the file ``including``, whose text as
        written is ``original``. Returns the parameters passed to an operator, each
        with the operator's ``following`` and ``followed``, and the operator
        ``tokens`` is exactly the name of (an alias); None for a use that is not
        understood."""

        in_definition = original is None
        passed: Dict[int, Tuple[bool, bool]] = {}
        names = [_spelling(token.group()) for token in tokens]
        for index, name in enumerate(names):
            operator = self.operators.get(name)
            if operator is None:
                continue
            before = names[max(0, index - 2) : index]
            if before[-1:] == ["defined"] or before == ["defined", "("]:
                continue
            if names[index + 1 : index + 2] != ["("]:
                if in_definition and len(names) == 1:
                    return passed, operator
                return None
            arguments = _arguments(tokens, index + 1)
            if arguments is None:
                return None
            for slot in operator.slots:
                if slot >= len(arguments):
                    return None
                found = _header_argument(
                    arguments[slot],
                    line,
                    original if operator.as_written else None,
                    parameters,
                    self.macro_names,
                )
                if found is None:
                    return None
                if isinstance(found, int):
                    following, followed = passed.get(found, (False, True))
                    passed[found] = (
                        following or operator.following,
                        followed and operator.followed,
                    )
                    continue
                if not operator.followed:
                    return None
                header, quoted = found
                files = (
                    self.every_file
                    if in_definition and (quoted or operator.following)
                    else [including]
                )
                self.headers.extend(
                    (header, quoted, path, operator.following) for path in files
                )
        return passed, None

    def find_operators(self) -> bool:
        """Add to ``operators`` the macros that reach an operator, until no definition
        adds or widens one. False for a definition that is not understood."""

        while True:
            changed = False
            for place in self.holding():
                scan = self.scans[place]
                if not self.all_definitions_read(place):
                    return False
                for position, directive, macro, _ in self.directives(place):
                    if directive != "define" or macro in _HEADER_OPERATORS:
                        # A definition of an operator itself (``#define
                        # __has_include(x) 0`` where a compiler lacks it) looks for
                        # nothing.
                        continue
                    understood, kind = self._reached(scan, position)
                    if not understood:
                        return False
                    if kind is None:
                        continue
                    widened = self._widen(cast(str, macro), kind)
                    if widened is None:
                        return False
                    changed = changed or widened
            if not changed:
                return True

    def _reached(
        self, scan: _TextScan, position: int
    ) -> Tuple[bool, Optional[_Operator]]:
        """Whether the definition whose macro's name ends at ``position`` is
        understood, and how its macro looks if it reaches an operator."""

        parts = scan.definition(position)
        if parts is None:
            return False, None
        parameter_list, replacement = parts
        # Only a definition whose text holds an operator's name can name one (a text
        # holding one, such as the compiler's listing, holds thousands of definitions
        # that do not).
        if not any(name in replacement for name in self.operators):
            return True, None
        tokens = list(_TOKEN.finditer(replacement))
        if not any(_spelling(token.group()) in self.operators for token in tokens):
            return True, None
        found = self.uses(tokens, replacement, None, _parameters(parameter_list), None)
        if found is None:
            return False, None
        passed, alias = found
        if alias is not None:
            return parameter_list is None, alias
        if not passed:
            return True, None  # its lookups are recorded where it is written
        return True, _Operator(
            tuple(sorted(passed)),
            False,
            any(following for following, _ in passed.values()),
            all(followed for _, followed in passed.values()),
        )

    def _widen(self, macro: str, kind: _Operator) -> Optional[bool]:
        """Record that ``macro`` looks as ``kind``, joined with what is known of it.
        Whether that changed ``operators``; None when the two do not join."""

        known = self.operators.get(macro)
        if known is not None and known != kind:
            if known.as_written != kind.as_written:
                return None
            kind = _Operator(
                tuple(sorted(set(known.slots) | set(kind.slots))),
                kind.as_written,
                known.following or kind.following,
                known.followed and kind.followed,
            )
        if known == kind:
            return False
        self.operators[macro] = kind
        return True

    def record_lookups(self) -> bool:
        """Record in ``headers`` the lookups, with every macro that reaches an
        operator known: in definitions, where they are written, and in the
        conditions. False for a directive that is not understood."""

        self.headers.clear()
        parameters: Sequence[str]
        for place in self.holding():
            scan = self.scans[place]
            for position, name, macro, _ in self.directives(place):
                if name == "define" and macro not in _HEADER_OPERATORS:
                    parts = scan.definition(position)
                    if parts is None:
                        return False
                    parameter_list, line = parts
                    original, parameters = None, _parameters(parameter_list)
                    including = None
                elif name == "if" or name == "elif":
                    rest = scan.rest(position)
                    if rest is None:
                        return False
                    line, parameters, including = rest, (), scan.path
                    original = scan.text[position : position + len(rest)]
                else:
                    continue
                if not any(operator in line for operator in self.operators):
                    continue
                tokens = list(_TOKEN.finditer(line))
                if self.uses(tokens, line, original, parameters, including) is None:
                    return False
        return True


class _ProbeLayout(NamedTuple):
    """Where a probe of a kernel's macros ran (``_probe_kernel_macros``): the path of
    the translation unit it wrote, in the directory that stands for the build's
    staging directory; the temporary directory everything it made is in; and the
    paths of the files it wrote beside the translation unit, which the build writes
    there too (``_kernel_build_files``)."""

    source: str
    root: str
    written: FrozenSet[str]

    def holds(self, path: str) -> Optional[bool]:
        """Whether a header is at ``path`` in the build as in the probe, when the
        build's files fix it: for a path that starts in the staging directory, which
        holds only the files the build writes there and no directory. The path is
        followed one component at a time, as the system resolves it: a component
        that names nothing there, or that follows a file, ends the lookup with no
        header, whatever comes after it (``missing/../main.cpp`` finds nothing), and
        the staging directory itself is a directory, which holds no header. None for
        a path that leaves the staging directory through ``..`` before that, or
        starts elsewhere in the probe's directory (above the staging directory, which
        in the build holds what earlier builds left), or outside it."""

        staging = os.path.dirname(self.source)
        if not _under(path, staging):
            return None
        at_file = False
        for component in path[len(staging) + 1 :].split("/"):
            if at_file:
                return False  # a file is not a directory
            if component in ("", "."):
                continue
            if component == "..":
                return None
            if os.path.join(staging, component) not in self.written:
                return False
            at_file = True
        return at_file

    def contains(self, path: str) -> bool:
        """Whether ``path`` starts in the probe's directory."""

        return _under(path, self.root)


def _preprocessor_file_states(
    dependencies: Sequence[str],
    probe_text: str,
    search: Tuple[List[str], List[str], List[str]],
    macro_names: FrozenSet[str] = frozenset(),
    absent_directories: Sequence[str] = (),
    listing: str = "",
    layout: Optional[_ProbeLayout] = None,
) -> Optional[Dict[str, Any]]:
    """What a preprocessor's answer depends on in the file system, for a disk entry:
    the state (``_file_states``) of each file it read (``dependencies``), for each
    path it may have tried for a header and not read, whether a header is there
    (``_resolves_to_header``, through symbolic links), and the search directories it
    left out because they did not exist (``absent_directories``,
    ``_absent_search_directories``): one created later joins the search, ahead of
    the directory a header was found in or not. A header that appears at such a
    path (``__has_include`` turns true, or a header earlier in the search order hides
    the one found before) changes the answer without changing a file read; a path is
    checked itself, so the answer does not rest on a directory's size or times, which
    a file system may leave unchanged when a file is created in it.

    The paths tried: for each ``#include``, ``#include_next`` or ``#import`` of a
    header name, in the files read or ``probe_text``, those up to the first that holds
    a header (``_header_candidates``); for one whose header a macro names, the earlier
    paths of every name under which a search directory holds a file read
    (``_names_in_search_directories``), since one of those files is the one it
    included; for each header ``__has_include`` looks for (``_lookups_in``), every
    path. The texts are read as the preprocessor reads them (``_TextScan``). None when
    what is looked for is known only by preprocessing (a macro naming a header for
    ``__has_include``, a token paste that may form an operator, ``#embed``), when a
    directive that may look for a file is not read here (``_directive_rest``,
    ``_included_header``), or when a search directory left out is a relative path (it
    names a directory of the process that runs the compiler, not one the entry could
    check): no disk entry is then written. ``macro_names`` are the macros the compiler
    listed, and ``listing`` its ``-dM`` listing, whose definitions are read with the
    files': it holds the macros the command line and the compiler's own configuration
    define, which no file read does.

    ``layout`` is where the probe ran (``_ProbeLayout``), ``probe_text`` being its
    translation unit; without it, ``probe_text`` is in no directory a header could be
    in. A path in the directory the probe compiled in holds a header in the build
    exactly when it does in the probe, since both write the same files there: it is
    not watched. A file read or a path tried elsewhere in the probe's directory gives
    None, since in the build that place holds what earlier builds left.
    """

    if not all(os.path.isabs(directory) for directory in absent_directories):
        return None
    if layout is not None:
        # The compiler found each file it read: one in the staging directory is a file
        # the build writes there too.
        if any(
            layout.contains(path) and not layout.holds(path) for path in dependencies
        ):
            return None
        dependencies = [path for path in dependencies if not layout.contains(path)]
    read = set(dependencies)
    scans = [_TextScan(None if layout is None else layout.source, _spliced(probe_text))]
    for dependency in dependencies:
        try:
            with open(dependency, encoding="utf-8", errors="replace") as handle:
                scans.append(_TextScan(dependency, _spliced(handle.read())))
        except OSError:
            continue  # its state (absent, unreadable) is recorded all the same
    if listing:
        scans.append(_TextScan(None, _spliced(listing)))

    defined: List[FrozenSet[str]] = []

    def every_macro_name() -> FrozenSet[str]:
        if not defined:
            names = set(macro_names)
            for scan in scans:
                names.update(macro for macro, _ in scan.defines())
            defined.append(frozenset(names))
        return defined[0]

    looked_up = _lookups_in(scans, every_macro_name)
    if looked_up is None:
        return None

    # Many files name the same headers: each search's paths, and whether a header is
    # at a path, are found once. The paths depend on the including file only through
    # its directory for a quoted name, and through the search directories it is under
    # for #include_next.
    searches: Dict[Tuple[str, bool, Optional[str], bool], Tuple[List[str], int]] = {}
    holds_header: Dict[str, bool] = {}

    def paths_for(
        name: str, quoted: bool, including_file: Optional[str], following: bool
    ) -> Tuple[List[str], int]:
        place = including_file
        if not following:
            place = (
                os.path.dirname(including_file)
                if quoted and including_file is not None
                else None
            )
        key = (name, quoted, place, following)
        if key not in searches:
            searches[key] = _header_candidates(
                name, quoted, including_file, search, following
            )
        return searches[key]

    def resolves(path: str) -> bool:
        if path not in holds_header:
            fixed = None if layout is None else layout.holds(path)
            holds_header[path] = _resolves_to_header(path) if fixed is None else fixed
        return holds_header[path]

    # Clang looks in the frameworks nested in the framework of the file that looks,
    # and of each file that includes it, after the search finds nothing. Which files
    # include which is not known here: every file read from a framework, and the one
    # that looks, count.
    in_frameworks = [path for path in dependencies if ".framework" in path]

    def nested(name: str, including_file: Optional[str]) -> List[str]:
        return _subframework_candidates(name, chain([including_file], in_frameworks))

    candidates: Dict[str, None] = {}
    for name, quoted, including_file, following in looked_up:
        paths, _ = paths_for(name, quoted, including_file, following)
        candidates.update(dict.fromkeys(paths))
        candidates.update(dict.fromkeys(nested(name, including_file)))

    def tried(paths: List[str], passed: int, after: Sequence[str] = ()) -> None:
        """Record the paths a search tries; when none holds a header, every path of
        ``after`` too, in whatever order the compiler tries them."""

        for position, candidate in enumerate(paths):
            candidates[candidate] = None
            if position >= passed and (candidate in read or resolves(candidate)):
                return
        candidates.update(dict.fromkeys(after))

    computed_in: Dict[Optional[str], None] = {}
    for scan in scans:
        for position, directive, _, _ in scan.directives:
            if directive not in _INCLUDE_DIRECTIVES:
                continue
            if directive == "embed":
                return None
            included = _included_header(scan.text, position)
            if included is None:
                return None
            header, quoted = included
            if header is None:
                computed_in[scan.path] = None
                continue
            tried(
                *paths_for(header, quoted, scan.path, directive == "include_next"),
                nested(header, scan.path),
            )
    # A header a macro names (``#include NAME``): the files read include the one found,
    # under one of the names a search directory holds it by; the paths before it for
    # that name are watched, from each file such an include is in.
    for dependency in dependencies if computed_in else ():
        for name in _names_in_search_directories(dependency, search):
            for including_file in computed_in:
                tried(
                    *paths_for(name, True, including_file, True),
                    nested(name, including_file),
                )
    if layout is not None:
        if any(
            layout.contains(candidate) and layout.holds(candidate) is None
            for candidate in candidates
        ):
            return None
        for candidate in list(candidates):
            if layout.holds(candidate) is not None:
                del candidates[candidate]
    looked: List[List[object]] = [
        [candidate, resolves(candidate)]
        for candidate in candidates
        if candidate not in read
    ]
    return {
        "read": _file_states(list(dependencies)),
        "looked_up": looked,
        # As the compiler saw them: absent, whatever is there by now.
        "absent_directories": list(dict.fromkeys(absent_directories)),
    }


def _recorded_state_holds(recorded: Dict[str, Any]) -> bool:
    """Whether the file system is as a disk entry recorded it
    (``_preprocessor_file_states``): each file read in the same state, a header at
    each path looked at exactly where there was one, and no search directory left out
    created since."""

    read = recorded["read"]
    if _file_states([path for path, _ in read]) != [list(state) for state in read]:
        return False
    if any(_is_directory(path) for path in recorded["absent_directories"]):
        return False
    return all(
        _resolves_to_header(path) == present for path, present in recorded["looked_up"]
    )


def _watched_paths(files: Any) -> List[str]:
    """The paths a disk entry's state (``_preprocessor_file_states``) watches: the files
    read, the paths looked at and the search directories left out; none for an entry
    that is not one."""

    try:
        return (
            [path for path, _ in files["read"]]
            + [path for path, _ in files["looked_up"]]
            + list(files["absent_directories"])
        )
    except (KeyError, TypeError, ValueError):
        return []


def _paths_of_the_newest_entry(directory: str, besides: str) -> List[str]:
    """The paths the newest disk entry of a macro inventory in ``directory`` watches
    (``_watched_paths``), ``besides`` excepted: most of the files any kernel's
    translation unit reads are the same headers."""

    newest: Tuple[int, str] = (-1, "")
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if (
                    entry.name.startswith("kernel-macros-")
                    and entry.name.endswith(".json")
                    and entry.path != besides
                ):
                    modified = entry.stat().st_mtime_ns
                    if modified > newest[0]:
                        newest = (modified, entry.path)
        if not newest[1]:
            return []
        with open(newest[1]) as handle:
            return _watched_paths(json.load(handle).get("files"))
    except (OSError, ValueError, AttributeError):
        return []


# A path's state, observed (``_observe``): its file's identity, as ``_file_states``
# gives it, and whether it is a directory; None when nothing is there.
_PathObservation = Optional[Tuple[List[object], bool]]
# A directory's state, observed (``_directory_observation``): the nearest directory at
# or above it that exists, with its ``[device, inode, modification time, status change
# time]`` (nanoseconds); None when there is none.
_DirectoryObservation = Optional[Tuple[str, List[int]]]


class _Observation(NamedTuple):
    """The state of some paths, observed once (``_observe``): ``taken``, the time
    (``time.time_ns``) just before the first was observed; each path's state; the
    directories each path's state depends on (``_lookup_directories``), and the state
    of each of those."""

    taken: int
    paths: Dict[str, _PathObservation]
    places: Dict[str, Tuple[str, ...]]
    directories: Dict[str, _DirectoryObservation]


def _directory_observation(directory: str) -> _DirectoryObservation:
    """The state of ``directory``, or of the nearest directory above it that exists:
    creating or removing a file in it, or creating ``directory`` itself, changes that
    directory's modification and status change times."""

    while True:
        try:
            status = os.stat(directory)
        except (OSError, ValueError):
            status = None
        if status is not None and stat.S_ISDIR(status.st_mode):
            return directory, [
                status.st_dev,
                status.st_ino,
                status.st_mtime_ns,
                status.st_ctime_ns,
            ]
        parent = os.path.dirname(directory)
        if parent == directory:
            return None
        directory = parent


# How many symbolic links a lookup follows at most (Linux's limit; macOS's is 32).
_SYMBOLIC_LINK_LIMIT = 40


class _Resolution(NamedTuple):
    """A path resolved (``_resolved``): what it resolves to, or None, and the
    directories the lookup read an entry of, but the last."""

    found: Optional[str]
    places: Tuple[str, ...]


def _resolved(named: str, memo: Dict[str, _Resolution], links: int = 0) -> _Resolution:
    """The path ``named`` resolves to, one component at a time and symbolic links
    followed as the system follows them (``..`` after a link goes up from its
    target), or None when a component names nothing or follows a file; and the
    directory that holds each symbolic link followed, and when a component names
    nothing, the directory it was looked for in. ``memo`` keeps the paths resolved,
    and each path's leading components. The components are followed in a loop, so a
    path of any length resolves; a symbolic link's target is resolved by a call of
    its own, at most ``_SYMBOLIC_LINK_LIMIT`` deep."""

    known = memo.get(named)
    if known is not None:
        return known
    absolute = named.startswith("/")
    state = _Resolution("/" if absolute else ".", ())
    # The leading components read so far, as named: a key of ``memo``. A relative
    # path's start with ".", so it is never taken for an absolute one.
    prefix = "" if absolute else "."
    for component in named.split("/"):
        if not component:
            continue
        prefix = f"{prefix}/{component}"
        reached = memo.get(prefix)
        if reached is None:
            reached = memo[prefix] = _resolved_step(state, component, memo, links)
        state = reached
    memo[named] = state
    return state


def _resolved_step(
    state: _Resolution, component: str, memo: Dict[str, _Resolution], links: int
) -> _Resolution:
    """``_resolved`` of a path whose leading components resolved to ``state``, then
    ``component``."""

    directory, places = state
    if directory is None or component == ".":
        return state
    if component == "..":
        return _Resolution(os.path.dirname(directory), places)
    entry = os.path.join(directory, component)
    try:
        status = os.lstat(entry)
        target = (
            os.readlink(entry)
            if stat.S_ISLNK(status.st_mode) and links < _SYMBOLIC_LINK_LIMIT
            else None
        )
    except (OSError, ValueError):
        return _Resolution(None, places + (directory,))
    if not stat.S_ISLNK(status.st_mode):
        return _Resolution(entry, places)
    if target is None:  # too many links: the lookup fails
        return _Resolution(None, places + (directory,))
    followed = _resolved(os.path.join(directory, target), memo, links + 1)
    return _Resolution(followed.found, places + (directory,) + followed.places)


def _lookup_directories(path: str, memo: Dict[str, _Resolution]) -> Tuple[str, ...]:
    """The directories a lookup of ``path`` reads an entry of (``_resolved``): the one
    that holds each symbolic link it follows, on the way to a directory or to the
    file, and the one that holds what it finds, or in which a component names
    nothing. A link replaced there, or a file created or removed, changes that
    directory's times, even when it is put back as it was."""

    real, directories = _resolved(path, memo)
    if real is not None:
        directories += (os.path.dirname(real),)
    return tuple(dict.fromkeys(directories))


def _observe(paths: Iterable[str]) -> _Observation:
    """The state of each of ``paths`` now, symbolic links followed, and of the
    directories each one's state depends on (``_lookup_directories``)."""

    taken = time.time_ns()
    observed: Dict[str, _PathObservation] = {}
    places: Dict[str, Tuple[str, ...]] = {}
    directories: Dict[str, _DirectoryObservation] = {}
    resolutions: Dict[str, _Resolution] = {}
    for path in paths:
        if path in observed:
            continue
        place = _lookup_directories(path, resolutions)
        try:
            status = os.stat(path)
        except (OSError, ValueError):
            observed[path] = None
        else:
            observed[path] = (
                [
                    status.st_dev,
                    status.st_ino,
                    status.st_size,
                    status.st_mtime_ns,
                    status.st_ctime_ns,
                ],
                stat.S_ISDIR(status.st_mode),
            )
        places[path] = place
        for directory in place:
            if directory not in directories:
                directories[directory] = _directory_observation(directory)
    return _Observation(taken, observed, places, directories)


# How much older than an observation a status change time must be for any change made
# after the observation to give another time: more than the file system's resolution
# of times, and than how far behind the process's clock the clock it stamps files with
# may be (Linux stamps files from a clock updated once per scheduler tick). Some file
# systems keep times in whole seconds (FAT in steps of two): a time with no fraction
# of a second is taken to be one of those.
_FINE_TIME_MARGIN_NS = 50_000_000
_WHOLE_SECOND_TIME_MARGIN_NS = 2_100_000_000
# How long, at most, a lookup waits for the times it observed to be old enough, each
# time it observes them, and how many times it observes them.
_TIME_WAIT_LIMIT_NS = 2_500_000_000
_TIME_WAIT_ROUNDS = 3


def _old_enough_at(observation: _Observation, paths: Iterable[str]) -> int:
    """The time (``time.time_ns``) after which an observation of ``paths``, in the
    state ``observation`` found, is taken late enough that a change to any of them, or
    to the directories they depend on, made after it gives another status change time
    than the one observed (``_FINE_TIME_MARGIN_NS``)."""

    newest = 0
    times: List[int] = []
    for path in paths:
        seen = observation.paths.get(path)
        if seen is not None:
            times.append(cast(int, seen[0][4]))
        for directory in observation.places.get(path, ()):
            state = observation.directories.get(directory)
            if state is not None:
                times.append(state[1][3])
    for changed in times:
        margin = (
            _WHOLE_SECOND_TIME_MARGIN_NS
            if changed % 1_000_000_000 == 0
            else _FINE_TIME_MARGIN_NS
        )
        newest = max(newest, changed + margin)
    return newest


def _observe_when_old_enough(
    paths: Sequence[str], checked: Sequence[str]
) -> _Observation:
    """``_observe(paths)``, taken once the times of ``checked`` are old enough
    (``_old_enough_at``): when one is not, wait until it would be and observe again,
    within ``_TIME_WAIT_LIMIT_NS`` and ``_TIME_WAIT_ROUNDS``. The last observation is
    returned all the same; a disk entry is written only after one whose times were
    old enough (``_snapshot_holds``)."""

    observation = _observe(paths)
    for _ in range(_TIME_WAIT_ROUNDS):
        ready = _old_enough_at(observation, checked)
        if ready <= observation.taken:
            break
        wait = ready - time.time_ns()
        if wait > _TIME_WAIT_LIMIT_NS:
            break
        if wait > 0:
            time.sleep(wait / 1e9)
        observation = _observe(paths)
    return observation


def _unchanged_during_probe(
    files: Dict[str, Any], before: Dict[str, _PathObservation]
) -> bool:
    """Whether the state ``files`` records after a probe (``_preprocessor_file_states``)
    is the state ``before`` observed before it, for every path it watches: each file
    read the same file in the same state, a header at each path looked at exactly where
    there was one, each search directory left out still not a directory; and whether
    each file read is still there, since the compiler found it. Then no path the probe
    depends on is in another state after it than before it. False when a path was not
    observed before."""

    for path, identity in files["read"]:
        if path not in before or identity is None:
            return False
        seen = before[path]
        if (None if seen is None else seen[0]) != identity:
            return False
    for path, present in files["looked_up"]:
        if path not in before:
            return False
        seen = before[path]
        if (seen is not None and not seen[1]) != present:
            return False
    for directory in files["absent_directories"]:
        if directory not in before:
            return False
        seen = before[directory]
        if seen is not None and seen[1]:
            return False
    return True


def _snapshot_holds(files: Dict[str, Any], before: _Observation) -> bool:
    """Whether the state ``files`` records after a probe is the state the compiler
    read, ``before`` having been observed before it ran. Each path is in the state it
    was in before (``_unchanged_during_probe``), which misses a header that appeared
    and went again, or went and came back, while the compiler ran; so each directory
    the paths depend on must also be in the state it was in before, nothing having
    been created in it or removed from it since; and the times observed before must
    be old enough (``_old_enough_at``) for such a change to have changed them. The
    directories are those the lookup of each path reads an entry of
    (``_lookup_directories``), the ones that hold the symbolic links it follows among
    them, so a link switched to another target and back shows too. POSIX requires
    creating or removing a file to update its directory's times; on a file system
    that does not, or whose clock is far from this process's, such a change may not
    show. A directory renamed away and another renamed into its place and back,
    with no link, changes only the times of the directory above it, which is not
    observed."""

    if not _unchanged_during_probe(files, before.paths):
        return False
    watched = _watched_paths(files)
    if _old_enough_at(before, watched) > before.taken:
        return False
    directories = {
        directory for path in watched for directory in before.places.get(path, ("",))
    }
    return all(
        directory in before.directories
        and _directory_observation(directory) == before.directories[directory]
        for directory in directories
    )


class _MacroProbe(NamedTuple):
    """What one probe of the kernel's macros found: the macros' names, what the
    answer depends on in the file system (``_preprocessor_file_states``), observed after
    the probe ran, or None when that cannot be told; and what the compiler printed that
    this was found from (its dependency list, its listing, and the search directories
    its report names and leaves out)."""

    names: FrozenSet[str]
    files: Optional[Dict[str, Any]]
    printed: Tuple[object, ...]


def _observed_again(files: Dict[str, Any]) -> Dict[str, Any]:
    """The state ``files`` records (``_preprocessor_file_states``), of the same paths,
    as they are now."""

    return {
        "read": _file_states([path for path, _ in files["read"]]),
        "looked_up": [
            [path, _resolves_to_header(path)] for path, _ in files["looked_up"]
        ],
        "absent_directories": list(files["absent_directories"]),
    }


# The directory that stands for a kernel's build directory in the temporary directory
# the probe of its macros runs in.
_PROBE_BUILD_DIRECTORY = "build"


def _probe_kernel_macros(
    command: List[str],
    build_options: "KernelBuildOptions",
    text: str,
    earlier: Optional[_MacroProbe] = None,
    before: Optional[Dict[str, _PathObservation]] = None,
) -> _MacroProbe:
    """Ask the compiler (``command``) for the macros defined at the end of ``text``,
    compiled as the kernel's build compiles its translation unit
    (``_build_kernel_privately``): in a temporary directory laid out as a build
    directory, with a build lock file and, for a bare compiler spelling, the launcher
    directory (``_compiler_launcher_directory``), ``text`` is written under the
    translation unit's name in a directory named as the staging directory, beside the
    other files the build writes there (``_kernel_build_files``), and the compiler
    runs in that directory, under the build's environment with that launcher
    directory first on ``PATH``. A lookup of a file beside the translation unit, or of
    the translation unit itself, so finds what it finds in the build. The dependency
    list is written outside that directory. When the compiler prints what it printed
    for an ``earlier`` probe whose state ``before`` observed unchanged since, it read
    the same files, and the earlier probe's analysis of them holds: only the state of
    its paths is observed again."""

    with tempfile.TemporaryDirectory(prefix="scorch-kernel-macros-") as directory:
        root = os.path.realpath(directory)
        build_directory = os.path.join(root, _PROBE_BUILD_DIRECTORY)
        staging = os.path.join(build_directory, _JIT_STAGING_NAME)
        written: List[str] = []
        try:
            os.makedirs(staging)
            with open(os.path.join(build_directory, _JIT_BUILD_LOCK_NAME), "w"):
                pass
            toolchain_directory = _compiler_launcher_directory(
                build_directory, build_options
            )
            for name, content in _kernel_build_files(build_options, text):
                path = os.path.join(staging, name)
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(content)
                written.append(path)
        except OSError as error:
            raise ScorchRuntimeError(
                f"listing the kernel's macros failed: writing its files in {root}: "
                f"{error}",
                code="kernel_macro_probe_failed",
            ) from error
        dependency_list = os.path.join(root, "main.d")
        # -v prints the header search directories (to the error stream).
        probe = command + ["-MD", "-MF", dependency_list, "-v"]
        try:
            completed = subprocess.run(
                probe,
                cwd=staging,
                env=build_options.build_child_environment(toolchain_directory),
                capture_output=True,
                timeout=120,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise ScorchRuntimeError(
                f"listing the kernel's macros failed: {shlex.join(probe)}: {error}",
                code="kernel_macro_probe_failed",
            ) from error
        # The listing is UTF-8, in which GCC and Clang print the names of macros; the
        # report on the error stream names directories, as the file system spells them.
        listing = completed.stdout.decode("utf-8", errors="surrogateescape")
        report = os.fsdecode(completed.stderr)
        if completed.returncode != 0:
            raise ScorchRuntimeError(
                "listing the kernel's macros failed: "
                f"{shlex.join(probe)} exited with status {completed.returncode}:\n"
                f"{report}",
                code="kernel_macro_probe_failed",
            )
        try:
            with open(dependency_list, encoding="utf-8") as handle:
                dependencies = _dependency_paths(handle.read(), _KERNEL_SOURCE)
        except OSError as error:
            raise ScorchRuntimeError(
                f"listing the kernel's macros failed: {shlex.join(probe)} wrote no "
                f"dependency list: {error}",
                code="kernel_macro_probe_failed",
            ) from error
        dependencies = [
            os.path.join(staging, path) if not os.path.isabs(path) else path
            for path in dependencies
        ]
    layout = _ProbeLayout(
        os.path.join(staging, _KERNEL_SOURCE), root, frozenset(written)
    )
    search = _include_search_directories(report)
    absent = _absent_search_directories(report)
    # The probe's directory is new each time: a path in it is compared as named from
    # it.
    printed = (
        tuple(
            os.path.relpath(path, root) if layout.contains(path) else path
            for path in dependencies
        ),
        listing,
        search,
        absent,
    )
    if (
        earlier is not None
        and earlier.files is not None
        and before is not None
        and earlier.printed == printed
        and _unchanged_during_probe(earlier.files, before)
    ):
        return _MacroProbe(earlier.names, _observed_again(earlier.files), printed)
    names = _listed_macro_names(listing)
    files = _preprocessor_file_states(
        dependencies, text, search, names, absent, listing, layout
    )
    return _MacroProbe(names, files, printed)


# The paths the probes of this process watched (``_watched_paths``): the files another
# probe will read are mostly among them, so they are observed before it runs. A probe
# observes a copy taken under _kernel_macro_lock, since other threads add to it.
_kernel_macro_watched: Dict[str, None] = {}
_KERNEL_MACRO_WATCHED_LIMIT = 200_000


def _kernel_macro_names_of(
    build_options: "KernelBuildOptions",
    packaged_headers: Tuple[str, ...],
    refreshes: int,
) -> FrozenSet[str]:
    """``kernel_macro_names`` for a lookup that began when this process had made
    ``refreshes`` refreshes."""

    from .compiler.compile_options import toolchain_memo_directory
    from .compiler.toolchain_identity import _write_atomically

    text = build_options.preamble_source + "\n"
    text += "".join(
        packaged_header_text(name).rstrip("\n") + "\n\n" for name in packaged_headers
    )
    # The compiler as the build runs it (a compiler wrapper first, a bare spelling
    # found through the launcher directory), with the build's flags, on the build's
    # translation unit (``_probe_kernel_macros``).
    command = _kernel_compiler(build_options, build_options.extra_cflags) + [
        "-dM",
        "-E",
        _KERNEL_SOURCE,
    ]
    # The key holds the build's environment without the launcher directory, whose
    # place is new for each probe, and the executable the launcher names.
    environment = build_options.build_child_environment()
    inputs = json.dumps(
        [
            _KERNEL_MACRO_PROBE_VERSION,
            build_options.toolchain_identity,
            build_options.cxx_compiler_path,
            sorted(environment.items()),
            command,
            [name for name, _ in _kernel_build_files(build_options, "")],
            hashlib.sha256(text.encode()).hexdigest(),
        ],
        default=repr,
    )
    key = hashlib.sha256(inputs.encode()).hexdigest()
    memo_path = os.path.join(toolchain_memo_directory(), f"kernel-macros-{key}.json")
    recorded: Any = None
    try:
        with _kernel_macro_entry_lock:
            with open(memo_path) as handle:
                recorded = json.load(handle)
            trusted = refreshes == 0 or _kernel_macro_written.get(key) == refreshes
        if recorded["inputs"] != inputs:
            recorded = None
        elif trusted and _recorded_state_holds(recorded["files"]):
            return frozenset(recorded["names"])
    except (OSError, ValueError, KeyError, TypeError):
        recorded = None
    # A disk entry is written only when what the probe read is what it records: every
    # path the probe watches, and every directory those paths are in, is observed
    # before it runs and found in the same state after it ran, so no file was replaced,
    # and no header appeared or went, between the compiler reading it and the state
    # being recorded (``_snapshot_holds``). The paths a probe will watch are known only
    # after it ran: those of the stale entry (else of the newest other entry) and of
    # this process's entries are observed before it, and when it watched another, it
    # runs again with the paths of the first observed before it; when that one also
    # saw a change, no disk entry is written, and the process keeps the answer. A path
    # changed just before it is observed is observed again once its times are old
    # enough for a later change to show (``_observe_when_old_enough``).
    watched = (
        _paths_of_the_newest_entry(os.path.dirname(memo_path), memo_path)
        if recorded is None
        else _watched_paths(recorded.get("files"))
    )
    with _kernel_macro_lock:
        watched_here = list(_kernel_macro_watched)
    before = _observe_when_old_enough(list(chain(watched, watched_here)), watched)
    probed = _probe_kernel_macros(command, build_options, text, None, before.paths)
    for attempt in range(2):
        if attempt:
            probed = _probe_kernel_macros(
                command, build_options, text, probed, before.paths
            )
        files = probed.files
        if files is None:
            return probed.names
        watched = _watched_paths(files)
        with _kernel_macro_lock:
            if len(_kernel_macro_watched) > _KERNEL_MACRO_WATCHED_LIMIT:
                _kernel_macro_watched.clear()
            _kernel_macro_watched.update(dict.fromkeys(watched))
        if _snapshot_holds(files, before):
            entry = json.dumps(
                {"inputs": inputs, "names": sorted(probed.names), "files": files}
            )
            with _kernel_macro_entry_lock:
                _write_atomically(memo_path, entry)
                # The count when this lookup began: after a refresh made since, the
                # entry is not trusted, since the probe may have run before it.
                _kernel_macro_written[key] = refreshes
            return probed.names
        before = _observe_when_old_enough(watched, watched)
    return probed.names


def _request_cache_key(request: _JITBuildRequest) -> tuple[object, ...]:
    from .compiler.compile_options import canonical_cache_digest

    content_digest = canonical_cache_digest(
        (
            request.cpp_sources,
            request.functions,
            request.extra_cflags,
            request.extra_ldflags,
            _kernel_build_recipe(request.build_options),
        )
    )
    return request.build_options.cache_key + (content_digest,)


def _build_identity_digest(
    cpp_sources: Sequence[str],
    functions: Sequence[str],
    extra_cflags: Sequence[str],
    extra_ldflags: Sequence[str],
    build_options: "KernelBuildOptions",
) -> str:
    from .compiler.compile_options import canonical_cache_digest

    return canonical_cache_digest(
        (
            tuple(cpp_sources),
            tuple(functions),
            tuple(extra_cflags),
            tuple(extra_ldflags),
            build_options.cache_key,
            _kernel_build_recipe(build_options),
        )
    )


# The refusals of csrc/generated_kernel.cpp's loader: "generated kernel <path>: <what>
# [<code>]", raised as a RuntimeError, which _load_kernel_library raises again as a
# ScorchRuntimeError with that code.
_KERNEL_LOAD_REFUSAL = re.compile(
    r"generated kernel .*: .* \[(jit_extension_load_failed|jit_kernel_interface_invalid"
    r"|jit_kernel_abi_mismatch)\]",
    re.DOTALL,
)


def _load_kernel_library(request: _JITBuildRequest, so_path: str) -> Any:
    """Load one built kernel library through scorch_ops (csrc/generated_kernel.cpp).

    The result's ``evaluate(*args)`` takes the arguments the kernel's function was
    generated for and returns the result struct.  A library the loader refuses (it
    cannot be opened, lacks an export, was built for another ABI version, exports a
    malformed interface, or names a function the request did not ask for) raises a
    ``ScorchRuntimeError`` with the refusal's code, and the loader has closed it.
    """

    import scorch_ops  # type: ignore[import-not-found]

    try:
        # The loader checks the function name too, so that it closes a library it refuses
        # for that reason as for any other.
        kernel = scorch_ops.load_generated_kernel(so_path, list(request.functions))
    except RuntimeError as error:
        refusal = _KERNEL_LOAD_REFUSAL.fullmatch(str(error))
        if refusal is None:
            # Not in the loader's refusal format, but still a library that did not load:
            # it fails closed with the load failure's code.
            raise ScorchRuntimeError(
                f"kernel library {so_path} did not load: {error}",
                code="jit_extension_load_failed",
            ) from error
        message = str(error)[: refusal.start(1) - 2]
        # The refusal's own code; the pattern matches only a non-empty one, so the
        # fallback is the convention's literal for a code read from data.
        raise ScorchRuntimeError(
            message, code=refusal.group(1) or "jit_extension_load_failed"
        ) from error
    return kernel


# A build's private directory is made inside the build directory, so that it is on the
# same filesystem as the final path; the lock file lets one process at a time build there.
# A builder that holds the lock builds in _JIT_STAGING_NAME, so every build of a kernel
# writes the same paths (into the compiler's messages and the object file); without the lock
# each builder makes a directory of its own, whose 8-character random suffix is never
# "build".  Both names start with _JIT_STAGING_PREFIX.
_JIT_STAGING_PREFIX = ".scorch-staging-"
_JIT_STAGING_NAME = _JIT_STAGING_PREFIX + "build"
_JIT_BUILD_LOCK_NAME = ".scorch-build.lock"


def _lock_jit_build_directory(build_directory: str) -> Tuple[Optional[int], bool]:
    """Wait for the build directory's lock; return its descriptor and whether it is held.

    ``flock`` is advisory and belongs to the open file, so the kernel releases it when
    the process holding it dies: a killed builder never leaves a lock behind, as torch's
    build lock (a file created with ``O_EXCL``) does. Where there is no ``flock`` the
    lock is not held and builds may overlap; publishing stays atomic either way.
    """

    try:
        import fcntl
    except ImportError:  # no fcntl on this platform
        return None, False
    descriptor = os.open(
        os.path.join(build_directory, _JIT_BUILD_LOCK_NAME),
        os.O_RDWR | os.O_CREAT,
        0o644,
    )
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
    except OSError:  # the filesystem has no flock
        return descriptor, False
    return descriptor, True


def _publish_staged_build(staging: str, build_directory: str, name: str) -> None:
    """Move a finished build's files into the build directory, the ``.so`` last.

    ``os.replace`` is atomic on one filesystem, so ``<name>.so`` appears on its final
    path whole or not at all. The source and the object file come first, so the build
    directory holds what an in-place build would leave there (``main.cpp``, ``main.o``).
    """

    library = f"{name}.so"
    for entry in os.scandir(staging):
        if entry.name not in (library, "lock") and entry.is_file(follow_symlinks=False):
            os.replace(entry.path, os.path.join(build_directory, entry.name))
    staged_library = os.path.join(staging, library)
    if os.path.isfile(staged_library):
        os.replace(staged_library, os.path.join(build_directory, library))


def _keep_failed_build(staging: str, build_directory: str, name: str) -> str:
    """Leave a failed build's files where they can be read; say where they are.

    The staging directory stays, so the paths in the compiler's messages name files
    that exist, and its files are also copied into the build directory, where an
    in-place build left them before 0064 (``main.cpp`` above all). The ``.so`` is
    never copied: a failed link can leave part of one. The next build of the kernel
    removes the staging directory and replaces the copies.

    Returns the sentence the build's error adds, or ``""`` when the build left no
    file (``main.cpp`` could not be written); the caller then removes the empty
    directory and the error is unchanged.
    """

    library = f"{name}.so"
    left = [
        entry
        for entry in os.scandir(staging)
        if entry.name != "lock" and entry.is_file(follow_symlinks=False)
    ]
    if not left:
        return ""
    copied = []
    for entry in left:
        if entry.name == library:
            continue
        try:
            shutil.copy2(entry.path, os.path.join(build_directory, entry.name))
            copied.append(entry.name)
        except OSError:  # the build's own error, raised next, matters more
            pass
    also = f" (main.cpp also in {build_directory})" if "main.cpp" in copied else ""
    return (
        f"\nThe failed build's files are kept in {staging}{also}; the next build of "
        "this kernel replaces them."
    )


def _new_staging_directory(build_directory: str, held: bool) -> str:
    """Make the empty directory a build runs in.

    With the lock held, the earlier builds' directories were just removed, and
    ``_JIT_STAGING_NAME`` is made afresh. When one of them could not be removed (so
    ``os.mkdir`` finds it), or the lock is not held, a new directory with a random name
    is made instead. No directory is ever built in twice, so nothing an earlier build
    left there can be published.
    """

    if held:
        staging = os.path.join(build_directory, _JIT_STAGING_NAME)
        try:
            os.mkdir(staging)
            return staging
        except FileExistsError:
            pass
    return tempfile.mkdtemp(prefix=_JIT_STAGING_PREFIX, dir=build_directory)


def _build_kernel_privately(
    request: _JITBuildRequest, *, toolchain_directory: Optional[str]
) -> None:
    """Build in a private directory and publish what the build leaves.

    ``_load_validated_prepared_kernel`` loads any ``<name>.so`` it finds without a lock,
    so a build that linked the ``.so`` in place would let other processes load a file
    still being written ("file too short").  The build runs in a directory of its own
    inside the build directory (``_new_staging_directory``) and the finished files are
    published with ``_publish_staged_build``; a builder killed before that leaves
    nothing on the final path.  One process at a time builds in a build directory: one
    that waited for the lock finds the published ``.so`` and builds nothing, and with
    the lock held, the directories that killed or failed builds left behind are removed
    first.  A failed build keeps its files (``_keep_failed_build``), and the error it
    raises names them.
    """

    build_directory = request.build_directory
    so_path = os.path.join(build_directory, f"{request.name}.so")
    descriptor, held = _lock_jit_build_directory(build_directory)
    try:
        if os.path.isfile(so_path):  # published while this process waited
            return
        _refuse_changed_toolchain(request)
        if held:
            for entry in os.scandir(build_directory):
                if entry.name.startswith(_JIT_STAGING_PREFIX) and entry.is_dir(
                    follow_symlinks=False
                ):
                    shutil.rmtree(entry.path, ignore_errors=True)
        staging = _new_staging_directory(build_directory, held)
        failure: Optional[_KernelBuildFailure] = None
        where = ""
        try:
            failure = _compile_generated_kernel(
                request, staging, toolchain_directory=toolchain_directory
            )
            if failure is None:
                _publish_staged_build(staging, build_directory, request.name)
            else:
                where = _keep_failed_build(staging, build_directory, request.name)
        finally:
            if not where:  # published, empty, or abandoned before the build finished
                shutil.rmtree(staging, ignore_errors=True)
        if failure is not None:
            raise KernelBuildError(
                f"Error building kernel {request.name!r}:\n{failure.text}{where}",
                step=failure.step,
                exit_status=failure.exit_status,
                output=failure.output,
                source_lines=_source_lines(request.cpp_sources),
                source_parts=request.source_parts,
            )
    finally:
        if descriptor is not None:
            os.close(descriptor)  # releases the lock


def _refuse_changed_toolchain(request: _JITBuildRequest) -> None:
    """Refuse to build when the programs the build would run are not the snapshot's.

    The build directory is keyed on the snapshot's toolchain identity, and a process
    keeps its snapshot, so a compiler, assembler or linker replaced since then would
    otherwise put a kernel it built under the old programs' key.  Asking again reads
    the kept probe, so this costs a few ``stat`` calls before a build.
    """

    from .compiler.compile_options import _probe_toolchain
    from .compiler.toolchain_identity import PROBED

    build_options = request.build_options
    if build_options.toolchain_probe != PROBED:
        return  # keyed on the PATH string and the resolved paths, as before
    if _probe_toolchain(build_options)[0] != build_options.toolchain_identity:
        raise ScorchRuntimeError(
            "JIT build runtime differs from CompileOptions snapshot: "
            "toolchain_identity",
            code="jit_build_runtime_mismatch",
        )


def _build_and_load_kernel(request: _JITBuildRequest) -> Any:
    """Build the kernel library, then load it.

    The build is private and its ``.so`` is published atomically
    (``_build_kernel_privately``), so the ``.so`` is never seen half written.
    """

    request = _validate_jit_build_request(request)
    os.makedirs(request.build_directory, exist_ok=True)
    toolchain_directory = _prepare_compiler_toolchain(request)
    so_path = os.path.join(request.build_directory, f"{request.name}.so")
    if not os.path.isfile(so_path):
        _build_kernel_privately(request, toolchain_directory=toolchain_directory)
    if not os.path.isfile(so_path):
        raise ScorchRuntimeError(
            f"JIT build did not produce expected kernel library {so_path}",
            code="jit_build_output_missing",
        )
    return _load_kernel_library(request, so_path)


def _prepare_compiler_toolchain(request: _JITBuildRequest) -> Optional[str]:
    """Pin a bare compiler spelling to the snapshotted absolute executable."""

    return _compiler_launcher_directory(request.build_directory, request.build_options)


def _compiler_launcher_directory(
    build_directory: str, build_options: "KernelBuildOptions"
) -> Optional[str]:
    """For a bare compiler spelling, the directory in ``build_directory`` that holds a
    symbolic link of that name to the snapshotted absolute executable, made if it is
    not there, which the build puts first on ``PATH``; None for an absolute one."""

    if os.path.isabs(build_options.cxx_compiler):
        return None
    # The build directory is keyed on the programs the build runs, not on the path
    # that found the driver, so two snapshots that reach the same driver through
    # different paths share it.  Each such path gets a launcher directory of its own.
    toolchain_directory = os.path.join(
        build_directory,
        ".scorch-toolchain",
        hashlib.sha256(build_options.cxx_compiler_path.encode()).hexdigest()[:16],
    )
    os.makedirs(toolchain_directory, exist_ok=True)
    launcher = os.path.join(toolchain_directory, build_options.cxx_compiler)
    if not os.path.lexists(launcher):
        try:
            os.symlink(build_options.cxx_compiler_path, launcher)
        except FileExistsError:
            # A concurrent identical build may have installed the same launcher.
            pass
    if not os.path.islink(launcher) or os.readlink(launcher) != (
        build_options.cxx_compiler_path
    ):
        raise ScorchRuntimeError(
            "JIT compiler launcher conflicts with the CompileOptions snapshot",
            code="jit_build_request_invalid",
        )
    return toolchain_directory


def _prepare_jit_build(
    name: str,
    cpp_sources: Sequence[str],
    functions: Sequence[str],
    extra_cflags: Sequence[str],
    extra_ldflags: Sequence[str],
    *,
    compile_options: Optional["CompileOptions"] = None,
    packaged_header_lines: Sequence[Sequence[Tuple[str, int, int]]] = (),
) -> _PreparedJITBuild:
    """Assemble one frozen request and cache identity before native work.

    ``packaged_header_lines`` gives, for each of ``cpp_sources``, the lines of the
    packaged headers code generation placed in it (``codegen.GeneratedSource``), or
    nothing when none holds one.
    """

    options = _resolve_compile_options(compile_options)
    cpp_sources_snapshot = tuple(cpp_sources)
    functions_snapshot = tuple(functions)
    cflags_snapshot = tuple(extra_cflags)
    ldflags_snapshot = tuple(extra_ldflags)
    if cflags_snapshot != options.build.extra_cflags:
        raise ScorchValueError(
            "extra_cflags must match the CompileOptions snapshot",
            code="jit_build_request_invalid",
        )
    if ldflags_snapshot != options.build.extra_ldflags:
        raise ScorchValueError(
            "extra_ldflags must match the CompileOptions snapshot",
            code="jit_build_request_invalid",
        )

    from torch.utils.cpp_extension import _get_build_directory

    build_root = _get_build_directory(name, verbose=False)
    build_digest = _build_identity_digest(
        cpp_sources_snapshot,
        functions_snapshot,
        cflags_snapshot,
        ldflags_snapshot,
        options.build,
    )
    build_dir = os.path.join(build_root, f"scorch_{build_digest}")
    so_path = os.path.join(build_dir, f"{name}.so")
    request = _validate_jit_build_request(
        _JITBuildRequest(
            name=name,
            cpp_sources=cpp_sources_snapshot,
            functions=functions_snapshot,
            extra_cflags=cflags_snapshot,
            extra_ldflags=ldflags_snapshot,
            build_directory=build_dir,
            build_options=options.build,
            packaged_header_lines=tuple(
                tuple(spans) for spans in packaged_header_lines
            ),
        )
    )
    cache_key = (name, _request_cache_key(request))
    return _validate_prepared_jit_build(
        _PreparedJITBuild(
            request=request,
            cache_key=cache_key,
            so_path=so_path,
        )
    )


def _load_validated_prepared_kernel(prepared: _PreparedJITBuild) -> Any:
    """Begin cache/native work from a production-validated frozen request."""

    request = prepared.request
    cache_key = prepared.cache_key
    if cache_key in _so_cache:
        return _so_cache[cache_key]

    if os.path.isfile(prepared.so_path):
        module = _load_kernel_library(request, prepared.so_path)
    else:
        module = _build_and_load_kernel(request)

    _so_cache[cache_key] = module
    return module


def _load_prepared_kernel(prepared: _PreparedJITBuild) -> Any:
    """Compatibility boundary validating a detached pre-native carrier."""

    return _load_validated_prepared_kernel(_validate_prepared_jit_build(prepared))


def _load_kernel(
    name: str,
    cpp_sources: Sequence[str],
    functions: Sequence[str],
    extra_cflags: Sequence[str],
    extra_ldflags: Sequence[str],
    *,
    compile_options: Optional["CompileOptions"] = None,
    packaged_header_lines: Sequence[Sequence[Tuple[str, int, int]]] = (),
) -> Any:
    """Compatibility boundary that prepares, caches, and loads one kernel.

    A library already built on disk is loaded directly; one that is not is built
    first (``_build_and_load_kernel``). ``packaged_header_lines`` is as for
    ``_prepare_jit_build``.
    """

    return _load_validated_prepared_kernel(
        _prepare_jit_build(
            name,
            cpp_sources,
            functions,
            extra_cflags,
            extra_ldflags,
            compile_options=compile_options,
            packaged_header_lines=packaged_header_lines,
        )
    )


def get_extra_cflags(
    base_flags: Optional[List[str]] = None,
    *,
    compile_options: Optional["CompileOptions"] = None,
) -> List[str]:
    """Get platform-specific extra compiler flags for torch cpp_extension.

    On macOS, adds the active SDK's C++ standard library include path needed
    for compilation, plus the OpenMP flags.

    Args:
        base_flags: Base compiler flags to include. Defaults to ["-O3"].

    Returns:
        List of compiler flags including platform-specific additions.
    """
    options = _resolve_compile_options(compile_options)
    default_base = ("-O3", "-march=native", "-ffast-math", "-funroll-loops")
    if base_flags is None:
        return list(options.build.direct_extension_cflags)

    # Compatibility callers may replace only the optimization prefix. Target,
    # OpenMP, and instrumentation flags still come from the same snapshot.
    return list(base_flags) + list(
        options.build.direct_extension_cflags[len(default_base) :]
    )


def get_extra_ldflags(
    *, compile_options: Optional["CompileOptions"] = None
) -> List[str]:
    """Get platform-specific extra linker flags for torch cpp_extension.

    On macOS, links against PyTorch's bundled libomp to avoid runtime conflicts
    with Homebrew's libomp.

    Returns:
        List of linker flags.
    """
    options = _resolve_compile_options(compile_options)
    return list(options.build.extra_ldflags)


def _letters_in_order_of_first_appearance(substrings):
    return list(dict.fromkeys("".join(substrings)))


def topo_sort_characters(substrings, tensors):
    # Create a directed graph
    graph = defaultdict(list)
    in_degree = defaultdict(int)
    nodes = set()

    # Initialize in_degree for all characters
    for substring in substrings:
        for char in substring:
            nodes.add(char)
            if char not in in_degree:
                in_degree[char] = 0

    # Add edges to the graph.  A letter beside itself ("ii") orders nothing, and an edge
    # from a letter to itself would be a cycle that no inversion can remove.
    for substring in substrings:
        for i in range(len(substring) - 1):
            if substring[i] == substring[i + 1]:
                continue
            if substring[i + 1] not in graph[substring[i]]:
                graph[substring[i]].append(substring[i + 1])
                in_degree[substring[i + 1]] += 1

    def topo_sort(letters):
        zero_in_degree_nodes = [node for node in letters if in_degree[node] == 0]
        zero_in_degree_nodes = deque(zero_in_degree_nodes)

        result_ = []
        while zero_in_degree_nodes:
            node = zero_in_degree_nodes.popleft()
            result_.append(node)
            for neighbor in graph[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    zero_in_degree_nodes.append(neighbor)

            # Sort newly zero in-degree nodes according to priority
            zero_in_degree_nodes = list(zero_in_degree_nodes)
            zero_in_degree_nodes = deque(zero_in_degree_nodes)
        return result_

    # Run topological sort
    result = topo_sort(nodes)

    if len(result) < len(nodes):
        if resolve_cycles(nodes, graph, in_degree, substrings, tensors):
            # Re-run topo_sort with new graph, in_degree
            result = topo_sort(nodes)
        else:
            # The second rule resolved the graph (see resolve_cycles).  Like that rule,
            # this sort takes the letters in order of first appearance, not in the order
            # of the set, so the loop order does not follow the hash seed.
            result = topo_sort(_letters_in_order_of_first_appearance(substrings))

        if len(result) < len(nodes):
            raise EinsumLoopOrderError(
                "einsum loop order: indices "
                + ", ".join(sorted(nodes - set(result)))
                + " are still on a cycle after cycle resolution"
            )

    return result


def resolve_cycles(nodes, graph, in_degree, substrings, tensors):
    """Remove or invert edges of ``graph``, in place, until it has no cycle.

    Each pass takes one cycle and gives up its cheapest edge: the edge is removed, and
    its reverse is put in unless the graph already has it.  That rule does not finish on
    every graph.  An edge it put in belongs to no operand, so a later cycle through one
    has an edge with no cost to compare (``max()`` of an empty list).  And nothing
    bounds its passes: an edge it removed can come back as the reverse of another, so
    the graphs it visits need not all differ, and on a graph with an edge from a letter
    to itself they do not.

    So the rule runs first exactly as it always has, which keeps every loop order it has
    ever selected, and ``True`` is returned.  Only if it meets a cycle through an edge
    of no operand, or arrives at a state it has already had (its passes would then
    repeat for ever), is the graph restored and resolved again by a second rule, and
    ``False`` returned.  The second rule differs in two ways.  An edge the loop put in,
    or one no operand has, is an order no operand asked for, so one found on a cycle is
    dropped, and is never inverted: each pass then either takes an operand edge out for
    good or drops an edge of that kind, so the rule ends within twice as many passes as
    there are operand edges (plus the edges of no operand it was given), with no cycle
    left.  And it looks for cycles from the letters in order of first appearance, not in
    the order of the set, so what it leaves does not follow the hash seed.
    """

    # Finds a cycle in the graph (if any) and then returns cycle's edges
    def find_cycle(letters):
        visited = set()
        stack = []
        in_stack = set()

        def dfs(curr_node):
            visited.add(curr_node)
            stack.append(curr_node)
            in_stack.add(curr_node)

            for neighbor in graph[curr_node]:
                if neighbor not in visited:
                    result = dfs(neighbor)
                    if result:  # If cycle edges were found, propagate them up
                        return result
                elif neighbor in in_stack:
                    # Cycle found, collect the cycle edges
                    cycle_start = stack.index(neighbor)
                    edges = [
                        (stack[i], stack[i + 1])
                        for i in range(cycle_start, len(stack) - 1)
                    ]
                    edges.append((stack[-1], neighbor))
                    return edges

            stack.pop()
            in_stack.remove(curr_node)
            return []

        for node in letters:
            if node not in visited:
                cycle_edges_ = dfs(node)
                if cycle_edges_:
                    return cycle_edges_

        return []

    # Finds the cheapest edge to invert based on tensor shape and already inverted edges
    def invert_cheapest_edge(edges):
        inverted_tensor_indices = list(inverted_edges.keys())

        # Find edge associated with the smallest tensor, tiebreaker goes to result tensor. Represents cost as a tuple.
        def edge_cost(edge):
            edge_tensor_indices = edges_to_tensor_indices[edge]
            return (
                (0, -(max(edge_tensor_indices)))
                if set(edge_tensor_indices).issubset(set(inverted_tensor_indices))
                else (
                    sum(tensor_index_to_size[index] for index in edge_tensor_indices),
                    -max(edge_tensor_indices),
                )
            )

        min_cost_edge = min(edges, key=edge_cost)
        min_cost_tensor_indices = edges_to_tensor_indices[min_cost_edge]
        return min_cost_edge, min_cost_tensor_indices

    inverted_edges: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    edges_to_tensor_indices = defaultdict(list)

    # Build dictionary from edges (tuples) in graph to indices of tensors they appear in
    for tensor_index, substring in enumerate(substrings):
        for i in range(len(substring) - 1):
            edges_to_tensor_indices[(substring[i], substring[i + 1])].append(
                tensor_index
            )

    # Build dictionary from tensor index to size using tensor shapes for operands and result
    tensor_index_to_size = {}
    for i in range(len(tensors)):
        tensor_index_to_size[i] = math.prod(tensors[i].shape)

    result_size = 1
    for char in substrings[-1]:
        shape_index = substrings[0].find(char)
        if shape_index == -1:
            shape_index = substrings[1].find(char)
            result_size *= tensors[1].shape[shape_index]
        else:
            result_size *= tensors[0].shape[shape_index]

    tensor_index_to_size[len(tensors)] = result_size

    node_order = sorted(nodes)

    # Loop while there are cycles, resolving them by inverting edges and storing them in
    # inverted_edges.  Returns False, under the shipped rule only, when that rule cannot
    # finish on this graph.
    def break_cycles(shipped_rule, letters):
        inverted_edges.clear()
        added_edges: Set[Tuple[str, str]] = set()
        seen_states: Set[Tuple[Any, ...]] = set()
        while True:
            cycle_edges = find_cycle(letters)
            if not cycle_edges:
                return True
            if shipped_rule:
                # The next pass is a function of the adjacency lists and of which
                # operands already have an inverted edge, so a state seen before means
                # the passes repeat for ever.
                state = (
                    tuple(tuple(graph[node]) for node in node_order),
                    frozenset(inverted_edges),
                )
                if state in seen_states or not all(
                    edge in edges_to_tensor_indices for edge in cycle_edges
                ):
                    return False
                seen_states.add(state)
            else:
                unasked = next(
                    (
                        edge
                        for edge in cycle_edges
                        if edge in added_edges or edge not in edges_to_tensor_indices
                    ),
                    None,
                )
                if unasked is not None:
                    graph[unasked[0]].remove(unasked[1])
                    in_degree[unasked[1]] -= 1
                    continue
            edge_to_invert, tensor_indices = invert_cheapest_edge(cycle_edges)
            graph[edge_to_invert[0]].remove(edge_to_invert[1])
            in_degree[edge_to_invert[1]] -= 1

            # If the cycle is just two edges, we will remove one edge, not invert it
            if edge_to_invert[0] not in graph[edge_to_invert[1]]:
                graph[edge_to_invert[1]].append(edge_to_invert[0])
                in_degree[edge_to_invert[0]] += 1
                added_edges.add((edge_to_invert[1], edge_to_invert[0]))

            for tensor_index in tensor_indices:
                inverted_edges[tensor_index].append(edge_to_invert)

    graph_at_entry = {node: list(successors) for node, successors in graph.items()}
    if break_cycles(True, nodes):
        return True
    graph.clear()
    graph.update(graph_at_entry)
    break_cycles(False, _letters_in_order_of_first_appearance(substrings))
    # The counts the caller passed in no longer include the edges out of the letters its
    # first sort placed, and the sort after the shipped rule takes those edges out a
    # second time.  The sort after this rule is to be exact, so every edge of the
    # resolved graph is counted afresh.
    in_degree.clear()
    in_degree.update({node: 0 for node in nodes})
    for successors in graph.values():
        for successor in successors:
            in_degree[successor] += 1
    return False


#: The C++ type a kernel computes values of each dtype in: its scalars, workspaces,
#: accumulators and result arrays. float16 and bfloat16 values are computed in float, as
#: torch computes them (``at::opmath_type``), and the result is rounded once, after the
#: kernel (csrc/generated_kernel.cpp, ``result_values``).
PYTORCH_DTYPE_TO_C_DATATYPE: Dict[torch.dtype, DataType] = {
    torch.float32: DataType.FLOAT32,
    torch.float64: DataType.FLOAT64,
    torch.int32: DataType.INT32,
    torch.int64: DataType.INT64,
    torch.int8: DataType.INT8,
    torch.uint8: DataType.UINT8,
    torch.float16: DataType.FLOAT32,
    torch.bfloat16: DataType.FLOAT32,
    torch.complex64: DataType.COMPLEX64,
    torch.complex128: DataType.COMPLEX128,
}

#: The C++ type a kernel reads stored values of each dtype through, where it differs from
#: the type it computes in: 16 bits that convert exactly to float (csrc/kernel_support.h).
_STORAGE_C_DATATYPE: Dict[torch.dtype, DataType] = {
    torch.float16: DataType.FLOAT16_STORAGE,
    torch.bfloat16: DataType.BFLOAT16_STORAGE,
}


def dtype_to_c_datatype(dtype: torch.dtype) -> DataType:
    """The C++ type a kernel computes values of ``dtype`` in
    (``PYTORCH_DTYPE_TO_C_DATATYPE``)."""

    return PYTORCH_DTYPE_TO_C_DATATYPE[dtype]


def dtype_to_storage_c_datatype(dtype: torch.dtype) -> DataType:
    """The C++ type a kernel reads an input's stored values of ``dtype`` through: the type
    it computes in, except for float16 and bfloat16, whose 16-bit types convert to float
    where an expression reads them."""

    storage = _STORAGE_C_DATATYPE.get(dtype)
    return storage if storage is not None else PYTORCH_DTYPE_TO_C_DATATYPE[dtype]


def flatten_2d_list(lst: Iterable[List[Any]]) -> List[Any]:
    return list(chain(*lst))
