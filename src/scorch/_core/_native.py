"""Compile or load scorch_ops, Scorch's native extension, on the machine that imports it.

scorch_ops is compiled against the installed PyTorch's C++ API, parts of which
(``torch/csrc/autograd``, ``DynamicTypes``, ``SparseTensorImpl``) change between PyTorch
releases, and with ``-march=native``. A compiled copy is therefore valid for one PyTorch
installation and one kind of CPU, so Scorch's distribution carries the C++ sources
instead of a compiled module. The first ``import scorch`` compiles them, in a child
process running ``_native_build.py``, and keeps the result in a cache directory; every
later import loads the cached module directly.

Cache layout: ``<cache>/native/<name>-torch<version>-<python tag>-<digest>/`` holds the
compiled module, ``build.log``, ``build.json`` (the build's identity, below) and a copy of
the sources it was compiled from. ``<cache>`` is ``$SCORCH_CACHE_DIR``, else
``$XDG_CACHE_HOME/scorch``, else ``~/.cache/scorch``.

The digest covers everything that changes what the compiler produces
(``build_identity``): the native sources, the compile flags, the PyTorch installation,
the Python build, the compiler, the environment variables setuptools and the compiler
read, and the CPU. An edited source, another PyTorch or another CPU therefore gets a
directory of its own, and no directory is ever compiled into twice.

A build runs in a staging directory beside its final one and is renamed into place only
when it succeeded, so a final directory that exists holds a complete build. A lock file
lets one process build at a time; a process that waited for it loads what the other
built.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import threading
from dataclasses import dataclass, replace
from types import ModuleType
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from . import PACKAGE_DIR, cxx_runtime
from ..exceptions import ScorchImportError

EXTENSION_NAME = "scorch_ops"

# The translation units of scorch_ops, in scorch/csrc.
SOURCES: Tuple[str, ...] = (
    "ops.cpp",
    "kernel_library.cpp",
    "sealed_values.cpp",
    "schedule_key.cpp",
    "generated_kernel.cpp",
    "kernel_timing.cpp",
)

# scorch_kernels, the shared library of Scorch's hand-written kernels (csrc/
# kernel_library_abi.h): its translation units, and every file of scorch/csrc they
# include. It is compiled without PyTorch, pybind11 or Python headers, so a build serves
# every PyTorch and Python whose OpenMP runtime it links; scorch_ops loads it
# (``_attach_kernel_library``) and calls its kernels through a table of functions.
# tests/test_scorch/test_kernel_library.py checks the header list against what the
# compiler reads.
KERNEL_LIBRARY_NAME = "scorch_kernels"
KERNEL_LIBRARY_SOURCES: Tuple[str, ...] = (
    "scorch_kernels.cpp",
    "scorch_kernels_grad.cpp",
    "scorch_kernels_sparse.cpp",
    "spmm_gathered.cpp",
    "spmm_panelled.cpp",
    "spmm_int64.cpp",
)
KERNEL_LIBRARY_HEADERS: Tuple[str, ...] = (
    "kernel_library_abi.h",
    "kernel_library_support.h",
    "kernel_support.h",
    "kernels.h",
    "scorch_policy.h",
    "sparse_grad.h",
    "spmm.h",
    "transpose.h",
    "work_stealing.h",
)
KERNEL_LIBRARY_FILE = "scorch_kernels.so"

# The library's compile flags. The optimization flags are the ones its kernels had when
# they were compiled into scorch_ops: EXTRA_COMPILE_ARGS, after Python's -DNDEBUG and
# -fwrapv. -fvisibility=hidden keeps every symbol but the table's entry point inside it.
KERNEL_LIBRARY_COMPILE_ARGS: Tuple[str, ...] = (
    "-std=c++17",
    "-fPIC",
    "-fvisibility=hidden",
    "-DNDEBUG",
    "-fwrapv",
    "-O3",
    "-march=native",
    "-ffast-math",
    "-funroll-loops",
)

# The symbol the library exports, for the Linux link's version script.
_KERNEL_LIBRARY_SYMBOL = "scorch_kernel_library"

# A compiled scorch_kernels to load in place of the cache's; see ``load``.
KERNEL_LIBRARY_VARIABLE = "SCORCH_KERNEL_LIBRARY"

# Flags for every translation unit, after the ones setuptools and PyTorch add.
EXTRA_COMPILE_ARGS: Tuple[str, ...] = (
    # scorch_ops owns the write-witness table every module's validation memo reads
    # (native_abi.h, "Write witnesses"). Defined for every source of this module, so no
    # two of its translation units see different definitions; a JIT-compiled kernel
    # module never defines it.
    "-DSCORCH_ABI_WATCH_OWNER=1",
    "-O3",
    "-march=native",
    "-ffast-math",
    "-funroll-loops",
)


@dataclass(frozen=True)
class NativeExtension:
    """One extension module compiled from files in a directory of native sources."""

    name: str
    # Its translation units, by file name.
    sources: Tuple[str, ...]
    # Flags for every translation unit, after the ones setuptools and PyTorch add.
    extra_compile_args: Tuple[str, ...]

    def library_name(self) -> str:
        """The compiled module's file name: ``<name><EXT_SUFFIX>``."""

        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        return self.name + (suffix if isinstance(suffix, str) and suffix else ".so")


SCORCH_OPS = NativeExtension(EXTENSION_NAME, SOURCES, EXTRA_COMPILE_ARGS)

# Scorch's kernels for torch's own + and - of sparse tensors and its COO to_dense
# (torch_operators.py), which replace torch's for its sparse CPU dispatch keys. A module
# of its own, so scorch_ops's code, and where its kernels sit in memory, is unchanged.
TORCH_SPARSE = NativeExtension(
    "scorch_torch_sparse",
    ("torch_sparse_operators.cpp",),
    (
        # No -ffast-math: the kernels return torch's values bit for bit, signed zeros
        # included. -ffp-contract=off: the compiler fuses no multiply and add, so each
        # value is rounded where torch rounds it on this architecture
        # (torch_sparse_operators.cpp, "Values").
        "-O3",
        "-march=native",
        "-funroll-loops",
        "-ffp-contract=off",
    ),
)

# Scorch's kernels for block-sparse operands (blocked_ops.cpp, bsr.h). A module of its
# own, compiled the first time a blocked operand needs it (``load_blocked``), so
# scorch_ops's code, and where its kernels sit in memory, is unchanged. The flags are
# scorch_ops's, without its ABI-watch definition.
BLOCKED = NativeExtension(
    "scorch_blocked",
    ("blocked_ops.cpp",),
    ("-O3", "-march=native", "-ffast-math", "-funroll-loops"),
)

# Files under scorch/csrc that a build copies and its identity covers: every source and
# header, not only the ones a translation unit names today, so a header added later
# can never be left out of the identity.
_NATIVE_FILE_SUFFIXES = (".h", ".hpp", ".cpp", ".cc", ".inc")

# Environment variables that change what a build produces. setuptools reads the first
# group for its compile and link commands, macOS's toolchain the second, the compiler
# driver the third, and ScorchBuildExtension (_native_build.py) the last.
BUILD_ENVIRONMENT: Tuple[str, ...] = (
    "CC",
    "CXX",
    "CPP",
    "CFLAGS",
    "CXXFLAGS",
    "CPPFLAGS",
    "LDFLAGS",
    "LDSHARED",
    "LDCXXSHARED",
    "AR",
    "ARFLAGS",
    "ARCHFLAGS",
    "MACOSX_DEPLOYMENT_TARGET",
    "SDKROOT",
    "DEVELOPER_DIR",
    "CPATH",
    "CPLUS_INCLUDE_PATH",
    "C_INCLUDE_PATH",
    "LIBRARY_PATH",
    "COMPILER_PATH",
    "GCC_EXEC_PREFIX",
    "SCORCH_BUILD_DEFINES",
    "SCORCH_BUILD_TUNE_HOOKS",
)

# Python's build settings that setuptools turns into compile and link commands.
_PYTHON_BUILD_VARIABLES = (
    "CC",
    "CXX",
    "CFLAGS",
    "CCSHARED",
    "LDSHARED",
    "LDCXXSHARED",
    "OPT",
    "EXT_SUFFIX",
)

# Variables that load a sanitizer runtime into a process and configure it. The build
# child never gets them: it loads no instrumented code, and LeakSanitizer would report
# what CPython keeps at exit and fail the build.
SANITIZER_RUNTIME_VARIABLES: Tuple[str, ...] = (
    "LD_PRELOAD",
    "DYLD_INSERT_LIBRARIES",
    "ASAN_OPTIONS",
    "LSAN_OPTIONS",
    "UBSAN_OPTIONS",
)

# Changed whenever build_identity changes meaning, so that older cache entries are
# never mistaken for newer ones.
_IDENTITY_VERSION = 1

# Lines of the log a failed build's error quotes.
_LOG_TAIL_LINES = 60

# The child's ``-c`` program: give it this process's ``sys.path`` (``sys.argv[2]``), so
# it imports the PyTorch and setuptools this process imports, then run the build script
# by path, without importing the ``scorch`` package.
_CHILD_PROGRAM = (
    "import json, runpy, sys\n"
    "sys.path[:] = json.loads(sys.argv[2])\n"
    "runpy.run_path(sys.argv[1], run_name='__main__')\n"
)

# A compiled scorch_ops to load in place of the cache's; see ``load``.
LIBRARY_VARIABLE = "SCORCH_OPS_LIBRARY"

# A compiled scorch_torch_sparse to load in place of the cache's; see
# ``load_torch_sparse``.
TORCH_SPARSE_LIBRARY_VARIABLE = "SCORCH_TORCH_SPARSE_LIBRARY"

# A compiled scorch_blocked to load in place of the cache's; see ``load_blocked``.
BLOCKED_LIBRARY_VARIABLE = "SCORCH_BLOCKED_LIBRARY"

# Where the build looks for Homebrew's OpenMP header on macOS (``_native_build.py``).
_HOMEBREW_OPENMP = ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp")

_COMPILER_ADVICE = (
    "Scorch compiles C++ the first time it is imported and whenever it generates a "
    "kernel, so it needs a C++17 compiler with OpenMP: on Linux, GCC or Clang (for "
    "example `apt install g++`); on macOS, the Xcode Command Line Tools "
    "(`xcode-select --install`)."
)

# Advice for build failures whose cause is known, by a pattern of the build log.
_KNOWN_FAILURES: Tuple[Tuple[str, str], ...] = (
    (
        r"Python\.h: No such file or directory|'Python\.h' file not found",
        "Python's development headers are not installed. With the Python a Linux "
        "distribution packages, install them: `sudo apt install python3-dev` on "
        "Debian and Ubuntu, `sudo dnf install python3-devel` on Fedora.",
    ),
    (
        r"strong_type\.h.*'is_arithmetic' cannot be specialized",
        "This PyTorch's c10/util/strong_type.h specializes std::is_arithmetic, which "
        "the C++ library of Xcode 26 (Apple clang 21) and newer forbids, so no C++ "
        "extension compiles against it there. PyTorch 2.8 and newer do not; upgrade "
        "PyTorch (`pip install --upgrade torch`) and import Scorch again.",
    ),
)

# The module ``load`` returned, once it has.
_module: Optional[ModuleType] = None

# The module ``load_torch_sparse`` returned, once it has.
_torch_sparse: Optional[ModuleType] = None

# The module ``load_blocked`` returned, once it has.
_blocked: Optional[ModuleType] = None


def _say(text: str) -> None:
    """One line to standard error, where there is one (not under pythonw)."""

    stream = sys.stderr
    if stream is not None:
        stream.write(f"scorch: {text}\n")
        stream.flush()


def cache_directory() -> str:
    """The directory Scorch keeps compiled code in.

    ``$SCORCH_CACHE_DIR`` if it is set, else ``$XDG_CACHE_HOME/scorch``, else
    ``~/.cache/scorch``.
    """

    configured = os.environ.get("SCORCH_CACHE_DIR")
    if configured:
        return os.path.abspath(os.path.expanduser(configured))
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg and os.path.isabs(xdg):
        return os.path.join(xdg, "scorch")
    home = os.path.expanduser("~")
    if not os.path.isabs(home):  # no HOME and no password entry
        raise ScorchImportError(
            "Scorch cannot find a home directory to keep compiled code in. Set "
            "SCORCH_CACHE_DIR to a directory it can write.",
            code="native_cache_unwritable",
        )
    return os.path.join(home, ".cache", "scorch")


def native_source_directory() -> str:
    """The installed package's ``csrc`` directory."""

    return os.path.join(PACKAGE_DIR, "csrc")


def native_files(
    extension: NativeExtension = SCORCH_OPS, directory: Optional[str] = None
) -> List[Tuple[str, bytes]]:
    """``(name, contents)`` of each source and header in ``directory`` (the package's
    ``csrc``), sorted by name; ``extension``'s translation units must be among them."""

    if directory is None:
        directory = native_source_directory()
    try:
        names = sorted(
            entry.name
            for entry in os.scandir(directory)
            if entry.is_file() and entry.name.endswith(_NATIVE_FILE_SUFFIXES)
        )
    except OSError as error:
        raise ScorchImportError(
            f"Scorch's native sources are missing: cannot read {directory} ({error})",
            code="native_sources_missing",
        ) from error
    files = []
    for name in names:
        try:
            with open(os.path.join(directory, name), "rb") as handle:
                files.append((name, handle.read()))
        except OSError as error:
            raise ScorchImportError(
                f"Scorch cannot read its native source {name} in {directory} ({error})",
                code="native_sources_missing",
            ) from error
    missing = sorted(set(extension.sources) - set(names))
    if missing:
        raise ScorchImportError(
            f"Scorch's native sources are incomplete: {', '.join(missing)} not in "
            f"{directory}",
            code="native_sources_missing",
        )
    return files


def _file_identity(path: Optional[str]) -> Optional[List[object]]:
    """Real path, size and modification time of ``path``; None if it is not a file."""

    if not path:
        return None
    real = os.path.realpath(path)
    try:
        status = os.stat(real)
    except OSError:
        return None
    return [real, status.st_size, status.st_mtime_ns]


def _compiler_identity(environment: Dict[str, str]) -> List[object]:
    """The compiler drivers a build can run, as files.

    PyTorch's builder compiles with ``$CXX``, else ``c++``, when it uses ninja;
    setuptools compiles with ``$CC`` and links with ``$CXX``, each else taken from
    Python's build settings. A driver replaced by an upgrade, or found elsewhere on
    ``PATH``, then gets a build of its own.
    """

    search_path = environment.get("PATH", os.defpath)
    commands = (
        ("ninja", environment.get("CXX") or "c++"),
        ("CC", environment.get("CC") or sysconfig.get_config_var("CC") or ""),
        ("CXX", environment.get("CXX") or sysconfig.get_config_var("CXX") or ""),
    )
    identity: List[object] = []
    for role, command in commands:
        # Every program the command names, so a launcher such as ``ccache g++`` is
        # keyed on the compiler it runs as well as on itself.
        programs = [
            _file_identity(shutil.which(word, path=search_path))
            for word in command.split()
            if not word.startswith("-") and "=" not in word
        ]
        identity.append([role, command, programs])
    if sys.platform == "darwin":
        identity.append(["xcode", _xcode_identity(environment)])
    return identity


def _xcode_identity(environment: Dict[str, str]) -> List[object]:
    """The compiler and SDK behind macOS's ``/usr/bin/cc`` and ``c++``.

    Those are ``xcrun`` launchers, which never change; they run the clang of the
    developer directory ``xcode-select`` chose (or ``$DEVELOPER_DIR``), with its default
    SDK. Installing a new Xcode or Command Line Tools replaces those files.
    """

    developer = environment.get("DEVELOPER_DIR")
    if not developer:
        try:
            developer = os.readlink("/var/db/xcode_select_link")
        except OSError:
            developer = "/Library/Developer/CommandLineTools"
    candidates = (
        "usr/bin/clang",
        "Toolchains/XcodeDefault.xctoolchain/usr/bin/clang",
        "SDKs/MacOSX.sdk/SDKSettings.json",
        "Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/SDKSettings.json",
    )
    return [developer] + [
        _file_identity(os.path.join(developer, candidate)) for candidate in candidates
    ]


def _sysctl(name: str) -> Optional[bytes]:
    """The raw value of one ``sysctl`` (macOS), read without starting a program."""

    import ctypes

    try:
        libc = ctypes.CDLL(None)
        size = ctypes.c_size_t(0)
        if libc.sysctlbyname(name.encode(), None, ctypes.byref(size), None, 0) != 0:
            return None
        buffer = ctypes.create_string_buffer(size.value)
        if libc.sysctlbyname(name.encode(), buffer, ctypes.byref(size), None, 0) != 0:
            return None
    except (AttributeError, OSError):
        return None
    return buffer.raw[: size.value]


# The fields of /proc/cpuinfo that decide what ``-march=native`` selects: the vendor,
# model and feature flags (x86), the implementer, part and features (Arm), and the cache
# size GCC passes on as a tuning parameter. Clock speeds and core numbers are left out.
_CPUINFO_FIELDS = frozenset(
    {
        "vendor_id",
        "cpu family",
        "model",
        "model name",
        "flags",
        "cache size",
        "CPU implementer",
        "CPU architecture",
        "CPU variant",
        "CPU part",
        "Features",
        "isa",
        "uarch",
    }
)


def cpu_identity() -> List[object]:
    """What identifies this CPU to ``-march=native``.

    A home directory shared by machines with different CPUs (a cluster's login and
    compute nodes, for one) shares the cache, and a module compiled for one CPU can stop
    with an illegal instruction on another.
    """

    identity: List[object] = [platform.machine()]
    if sys.platform == "darwin":
        brand = _sysctl("machdep.cpu.brand_string")
        family = _sysctl("hw.cpufamily")  # an integer naming the core design
        identity.append(None if brand is None else brand.rstrip(b"\0").decode())
        identity.append(None if family is None else family.hex())
        return identity
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
            identity.extend(cpuinfo_identity(handle))
    except OSError:
        identity.append(platform.processor())
    return identity


def cpuinfo_identity(lines: Iterable[str]) -> List[List[str]]:
    """The ``_CPUINFO_FIELDS`` of the first processor in ``/proc/cpuinfo``'s text.

    Every processor has a block of ``key : value`` lines, and blocks are separated by
    a blank line; on Arm a block common to all processors may follow them instead.
    """

    fields: List[List[str]] = []
    for line in lines:
        if not line.strip():
            if fields:
                break  # the first processor's block is enough
            continue
        key, _, value = line.partition(":")
        if key.strip() in _CPUINFO_FIELDS:
            fields.append([key.strip(), " ".join(value.split())])
    return fields


def build_identity(
    files: List[Tuple[str, bytes]], extension: NativeExtension = SCORCH_OPS
) -> Dict[str, Any]:
    """Everything that changes what compiling ``extension`` from ``files`` produces,
    as JSON values."""

    torch_root = os.path.dirname(os.path.abspath(torch.__file__))
    environment = dict(os.environ)
    return {
        "identity_version": _IDENTITY_VERSION,
        "extension": extension.name,
        "sources": list(extension.sources),
        "extra_compile_args": list(extension.extra_compile_args),
        "native_files": [
            [name, hashlib.sha256(contents).hexdigest()] for name, contents in files
        ],
        "build_script": hashlib.sha256(_build_script_bytes()).hexdigest(),
        "torch": [
            str(torch.__version__),
            getattr(torch.version, "git_version", None),
            torch_root,
            bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", False)),
        ],
        "python": [
            sys.version,
            sys.implementation.cache_tag,
            [sysconfig.get_config_var(name) for name in _PYTHON_BUILD_VARIABLES],
        ],
        "environment": [[name, environment.get(name)] for name in BUILD_ENVIRONMENT],
        "compilers": _compiler_identity(environment),
        "openmp_headers": (
            [
                _file_identity(os.path.join(prefix, "include", "omp.h"))
                for prefix in _HOMEBREW_OPENMP
            ]
            if sys.platform == "darwin"
            else []
        ),
        "cpu": cpu_identity(),
        "platform": sys.platform,
    }


def _build_script_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "_native_build.py")


def _build_script_bytes() -> bytes:
    with open(_build_script_path(), "rb") as handle:
        return handle.read()


def build_directory_name(identity: Dict[str, Any]) -> str:
    """``<name>-torch<version>-<python tag>-<digest>``: readable, and unique per
    identity."""

    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:20]
    readable = (
        f"{identity['extension']}-torch{torch.__version__}-"
        f"{sys.implementation.cache_tag}"
    )
    return re.sub(r"[^A-Za-z0-9._+-]", "_", readable) + "-" + digest


def _lock(path: str) -> Tuple[Optional[int], bool]:
    """Wait for the lock file at ``path``; return its descriptor and whether it is held.

    ``flock`` belongs to the open file, so the kernel releases it when the process
    holding it dies, and a killed build never leaves a lock behind. Where there is no
    ``flock`` the lock is not held and builds may overlap; publishing stays atomic.
    """

    try:
        import fcntl
    except ImportError:  # no fcntl on this platform
        return None, False
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _say(f"waiting for another process to finish compiling scorch_ops ({path})")
            fcntl.flock(descriptor, fcntl.LOCK_EX)
    except OSError:  # the filesystem has no flock
        return descriptor, False
    return descriptor, True


def _staging_directory(directory: str, held: bool) -> str:
    """Make the empty directory a build runs in, beside ``directory``.

    With the lock held it is always ``<directory>.staging``, made afresh, so the paths
    a build writes (into its ninja file and the compiler's messages) are the same every
    time. Without the lock, each builder makes one with a random name.
    """

    if held:
        staging = directory + ".staging"
        shutil.rmtree(staging, ignore_errors=True)
        try:
            os.mkdir(staging)
            return staging
        except FileExistsError:  # could not be removed: fall through to a fresh name
            pass
    return tempfile.mkdtemp(
        prefix=os.path.basename(directory) + ".staging-",
        dir=os.path.dirname(directory),
    )


def build_environment() -> Dict[str, str]:
    """The environment the build child runs in.

    This process's environment, without the sanitizer runtime's variables, with
    ``ARCHFLAGS`` naming this machine's architecture when Python is a universal build
    for several, and with the ``ninja`` the ``ninja`` package installed on ``PATH``
    when no other is:
    PyTorch's builder runs ``ninja`` by name, and a virtual environment that was not
    activated has its scripts directory off ``PATH``. ``ninja`` makes the build
    compile the translation units in parallel; without one it compiles them in turn.
    """

    environment = dict(os.environ)
    for name in SANITIZER_RUNTIME_VARIABLES:
        environment.pop(name, None)
    if sys.platform == "darwin" and "ARCHFLAGS" not in environment:
        # A universal Python (python.org's, Apple's) compiles extensions for every
        # architecture it was built for, and ``-march=native`` names a CPU that only
        # this machine's architecture has. setuptools reads ARCHFLAGS on macOS in
        # place of every ``-arch`` in Python's build settings.
        flags = " ".join(
            str(sysconfig.get_config_var(name) or "") for name in ("CFLAGS", "LDFLAGS")
        )
        if len(set(re.findall(r"-arch\s+(\S+)", flags))) > 1:
            environment["ARCHFLAGS"] = f"-arch {platform.machine()}"
    search_path = environment.get("PATH", os.defpath)
    if shutil.which("ninja", path=search_path) is None:
        candidates: List[Optional[str]] = [sysconfig.get_path("scripts")]
        try:
            import ninja  # type: ignore[import-not-found,import-untyped,unused-ignore]

            candidates.append(getattr(ninja, "BIN_DIR", None))
        except ImportError:
            pass
        for candidate in candidates:
            if candidate and shutil.which("ninja", path=candidate):
                environment["PATH"] = search_path + os.pathsep + candidate
                break
    return environment


def _read_log(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


# The line with which Python starts the traceback of an uncaught exception.
_TRACEBACK_START = "Traceback (most recent call last):"


def _quoted_log(log: str) -> str:
    """The part of a failed build's log its error quotes: the last ``_LOG_TAIL_LINES``
    lines. When the compiler fails, the build script ends in an uncaught exception, so
    the log ends in a Python traceback, and from Python 3.13 a traceback shows every
    line of a call that spans several, which can fill the quote. The lines before the
    traceback hold the compiler's messages: those are quoted then, and of the traceback
    only its last line, the exception."""

    lines = log.splitlines()
    if _TRACEBACK_START in lines:
        start = lines.index(_TRACEBACK_START)
        if any(line.strip() for line in lines[:start]):
            exception = next(line for line in reversed(lines) if line.strip())
            before = lines[:start][-(_LOG_TAIL_LINES - 2) :]
            return "\n".join(
                before + ["(Python's traceback, left out here)", exception]
            )
    return "\n".join(lines[-_LOG_TAIL_LINES:])


def _failure_advice(log: str) -> str:
    """What to do about a failed build: the advice for a known cause, if the log
    shows one, then what Scorch needs to compile at all."""

    known = [advice for pattern, advice in _KNOWN_FAILURES if re.search(pattern, log)]
    return " ".join(known + [_COMPILER_ADVICE])


def _interpreter_flags() -> List[str]:
    """The options of this interpreter that change what a child imports."""

    if sys.flags.isolated:
        return ["-I"]
    flags = []
    if sys.flags.ignore_environment:
        flags.append("-E")
    if sys.flags.no_user_site:
        flags.append("-s")
    return flags


def _child_path() -> List[str]:
    """This process's ``sys.path``, with relative entries made absolute: the child
    runs in another directory."""

    return [os.path.abspath(entry) if entry else os.getcwd() for entry in sys.path]


def compile_extension(
    extension: NativeExtension,
    directory: str,
    files: List[Tuple[str, bytes]],
    identity: Dict[str, Any],
) -> None:
    """Compile ``extension`` from ``files`` into ``directory``, unless another process
    does it first or did it already."""

    parent = os.path.dirname(directory)
    try:
        os.makedirs(parent, exist_ok=True)
        descriptor, held = _lock(directory + ".lock")
    except OSError as error:
        raise ScorchImportError(
            f"Scorch cannot write its cache directory {parent} ({error}). Set "
            "SCORCH_CACHE_DIR to a directory it can write.",
            code="native_cache_unwritable",
        ) from error
    try:
        _compile_holding(extension, directory, files, identity, held)
    except OSError as error:
        raise ScorchImportError(
            f"Scorch could not write its build of {extension.name} in {parent} "
            f"({error}). Make room there, or set SCORCH_CACHE_DIR to another "
            "directory, and import Scorch again.",
            code="native_cache_unwritable",
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)  # releases the lock


def _compile_holding(
    extension: NativeExtension,
    directory: str,
    files: List[Tuple[str, bytes]],
    identity: Dict[str, Any],
    held: bool,
) -> None:
    """``compile_extension``'s work, once it has the lock (``held``) or found that the
    filesystem has none."""

    library_name = extension.library_name()
    if os.path.isfile(os.path.join(directory, library_name)):
        return  # compiled while this process waited for the lock
    if os.path.lexists(directory):
        # A final directory without its module was damaged after it was published.
        # Only the lock's holder may remove it: without the lock, another process may
        # be publishing a good build there.
        if not held:
            raise ScorchImportError(
                f"Scorch's build directory {directory} has no {library_name}, and "
                "this filesystem has no file locks, so Scorch cannot replace it "
                "safely. Delete the directory and import Scorch again.",
                code="native_cache_damaged",
            )
        shutil.rmtree(directory)
    if not sys.executable:
        raise ScorchImportError(
            "Scorch cannot compile its native extension: this Python does not know "
            "its own interpreter (sys.executable is empty), so it cannot start the "
            f"build. Set {LIBRARY_VARIABLE} to a compiled {extension.name}.",
            code="native_build_failed",
        )
    staging = _staging_directory(directory, held)
    source_directory = os.path.join(staging, "src")
    os.mkdir(source_directory)
    for name, contents in files:
        with open(os.path.join(source_directory, name), "wb") as handle:
            handle.write(contents)
    build_temp = os.path.join(staging, "build")
    log_path = os.path.join(staging, "build.log")
    specification = {
        "name": extension.name,
        "sources": [os.path.join(source_directory, name) for name in extension.sources],
        "extra_compile_args": list(extension.extra_compile_args),
        "build_temp": build_temp,
        "build_lib": staging,
        # The PyTorch the build must compile against: the one this process imported.
        "torch": [
            str(torch.__version__),
            os.path.dirname(os.path.abspath(torch.__file__)),
        ],
    }
    _say(
        f"compiling {extension.name}, Scorch's native extension, for this machine. "
        "This happens once per PyTorch installation and can take a few minutes "
        f"(log: {log_path})."
    )
    started = time.monotonic()
    command = [sys.executable, *_interpreter_flags(), "-c", _CHILD_PROGRAM]
    command += [_build_script_path(), json.dumps(_child_path())]
    with open(log_path, "wb") as log:
        completed = subprocess.run(
            command,
            input=json.dumps(specification).encode(),
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=staging,
            env=build_environment(),
            check=False,
        )
    if completed.returncode != 0 or not os.path.isfile(
        os.path.join(staging, library_name)
    ):
        log_text = _read_log(log_path)
        quoted = _quoted_log(log_text)
        raise ScorchImportError(
            f"Scorch could not compile its native extension {extension.name} (the "
            f"build exited with status {completed.returncode}). The end of its "
            f"log:\n\n{quoted or '(the build wrote no log)'}\n\nThe whole log is "
            f"{log_path}. " + _failure_advice(log_text),
            code="native_build_failed",
        )
    with open(os.path.join(staging, "build.json"), "w", encoding="utf-8") as handle:
        json.dump(identity, handle, indent=1, sort_keys=True)
    shutil.rmtree(build_temp, ignore_errors=True)  # the object files
    try:
        os.rename(staging, directory)
    except OSError:
        # Only without the lock: another builder published the same build first.
        if not os.path.isfile(os.path.join(directory, library_name)):
            raise
        shutil.rmtree(staging, ignore_errors=True)
    _say(
        f"compiled {extension.name} in {time.monotonic() - started:.0f} s; it is "
        f"kept in {directory}"
    )


def kernel_library_digest(files: List[Tuple[str, bytes]]) -> str:
    """The digest of scorch_kernels' sources among ``files``: what both libraries are
    compiled with, as ``SCORCH_KERNEL_LIBRARY_SOURCE_DIGEST``, and what scorch_ops checks
    when it loads the library. A C++ identifier, so it is passed without quotes."""

    by_name = dict(files)
    hasher = hashlib.sha256()
    for name in sorted(KERNEL_LIBRARY_SOURCES + KERNEL_LIBRARY_HEADERS):
        contents = by_name.get(name)
        if contents is None:
            raise ScorchImportError(
                f"Scorch's native sources are incomplete: {name} not in "
                f"{native_source_directory()}",
                code="native_sources_missing",
            )
        hasher.update(name.encode() + b"\0" + hashlib.sha256(contents).digest())
    return "scorch_" + hasher.hexdigest()[:32]


def _digest_define(digest: str) -> str:
    return f"-DSCORCH_KERNEL_LIBRARY_SOURCE_DIGEST={digest}"


def _content_identity(path: Optional[str]) -> Optional[List[object]]:
    """Real path and SHA-256 of ``path``'s contents; None if it is not a file. Unlike
    ``_file_identity``, the same bytes reinstalled (a PyTorch upgrade that ships the same
    OpenMP runtime) keep the same identity."""

    if not path:
        return None
    real = os.path.realpath(path)
    try:
        with open(real, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None
    return [real, digest]


@dataclass(frozen=True)
class KernelLibraryPlan:
    """How scorch_kernels is built here: the commands' parts, run in the build's
    directory."""

    # The compiler driver, as words (``$CXX``, else ``c++``: the driver that compiled the
    # kernels when they were part of scorch_ops).
    compiler: Tuple[str, ...]
    # Flags for each translation unit, before ``-c <source> -o <object>``.
    compile_args: Tuple[str, ...]
    # Flags for the link, after the objects.
    link_args: Tuple[str, ...]
    # The OpenMP header the build copies to ``include/omp.h`` (macOS), so the compile
    # names a directory that holds nothing else.
    openmp_header: Optional[str]
    # The OpenMP runtime the library links by path: PyTorch's.
    openmp_runtime: Optional[str]
    # Linux: the flags that link the C++ runtime into the library, its symbols kept local
    # (cxx_runtime.py says why it can and should be), which the build adds when the
    # compiler driver finds the runtime's static archives. Empty on macOS, where libc++
    # is part of the system.
    static_runtime_link_args: Tuple[str, ...]


def _dylib_install_name(path: str) -> Optional[str]:
    """The install name a Mach-O dylib records (``otool -D``)."""

    try:
        completed = subprocess.run(
            ["otool", "-D", path],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return lines[1] if completed.returncode == 0 and len(lines) >= 2 else None


def kernel_library_plan(environment: Dict[str, str], digest: str) -> KernelLibraryPlan:
    """The build of scorch_kernels for this machine and this PyTorch's OpenMP runtime."""

    compiler = tuple((environment.get("CXX") or "c++").split())
    compile_args = list(KERNEL_LIBRARY_COMPILE_ARGS) + [_digest_define(digest)]
    # The optimization level on the link line too: given one, Apple's clang has the linker
    # fold identical functions, which the kernels' translation units each instantiate (the
    # NEON row strips of spmm.h); scorch_ops' link, which carries Python's -O flag, does.
    link_args = ["-shared", "-O3"]
    if environment.get("SCORCH_BUILD_TUNE_HOOKS"):
        compile_args.append("-DSCORCH_TUNE_HOOKS")
    for token in environment.get("SCORCH_BUILD_DEFINES", "").split():
        if not token.startswith("-D"):
            raise ScorchImportError(
                f"SCORCH_BUILD_DEFINES takes -DNAME=VALUE tokens, got {token!r}",
                code="native_build_failed",
            )
        compile_args.append(token)
    torch_lib = os.path.join(os.path.dirname(os.path.abspath(torch.__file__)), "lib")
    torch_include = os.path.join(os.path.dirname(torch_lib), "include")
    header: Optional[str] = None
    runtime: Optional[str] = None
    static_runtime: Tuple[str, ...] = ()
    if sys.platform == "darwin":
        # Python may run under Rosetta: the library must be built for its architecture,
        # which is not always the machine's.
        arch = ["-arch", platform.machine()]
        compile_args += arch + ["-Xpreprocessor", "-fopenmp", "-isystem", "include"]
        # Room in the header for the OpenMP runtime's path, which the build writes in
        # place of the install name the runtime records (see the build).
        link_args += arch + ["-Wl,-headerpad_max_install_names"]
        for prefix in _HOMEBREW_OPENMP:
            if os.path.isfile(os.path.join(prefix, "include", "omp.h")):
                header = os.path.join(prefix, "include", "omp.h")
                break
        else:
            if os.path.isfile(os.path.join(torch_include, "omp.h")):
                header = os.path.join(torch_include, "omp.h")
        torch_omp = os.path.join(torch_lib, "libomp.dylib")
        if os.path.isfile(torch_omp):
            runtime = torch_omp
            link_args += [torch_omp, f"-Wl,-rpath,{torch_lib}"]
        else:
            for prefix in _HOMEBREW_OPENMP:
                if os.path.isdir(os.path.join(prefix, "lib")):
                    link_args += [f"-L{prefix}/lib", "-lomp"]
                    break
            else:
                link_args.append("-lomp")
    else:
        compile_args.append("-fopenmp")
        gomp = (
            sorted(
                entry.path
                for entry in os.scandir(torch_lib)
                if entry.name.startswith("libgomp") and ".so" in entry.name
            )
            if os.path.isdir(torch_lib)
            else []
        )
        if gomp:
            runtime = gomp[0]
            link_args += [runtime, f"-Wl,-rpath,{torch_lib}"]
        else:
            link_args.append("-fopenmp")
        link_args.append("-Wl,--version-script=exports.map")
        static_runtime = cxx_runtime.STATIC_RUNTIME_LINK_FLAGS
    return KernelLibraryPlan(
        compiler=compiler,
        compile_args=tuple(compile_args),
        link_args=tuple(link_args),
        openmp_header=header,
        openmp_runtime=runtime,
        static_runtime_link_args=static_runtime,
    )


def kernel_library_identity(
    files: List[Tuple[str, bytes]], digest: str, plan: KernelLibraryPlan
) -> Dict[str, Any]:
    """Everything that changes what building scorch_kernels from ``files`` with ``plan``
    produces, as JSON values. Not PyTorch's or Python's version: the library includes
    neither's headers, and links only PyTorch's OpenMP runtime, by its contents."""

    environment = dict(os.environ)
    names = set(KERNEL_LIBRARY_SOURCES + KERNEL_LIBRARY_HEADERS)
    search_path = environment.get("PATH", os.defpath)
    return {
        "identity_version": _IDENTITY_VERSION,
        "library": KERNEL_LIBRARY_NAME,
        "sources": list(KERNEL_LIBRARY_SOURCES),
        "native_files": [
            [name, hashlib.sha256(contents).hexdigest()]
            for name, contents in files
            if name in names
        ],
        "digest": digest,
        "compiler": [
            list(plan.compiler),
            [
                _file_identity(shutil.which(word, path=search_path))
                for word in plan.compiler
                if not word.startswith("-") and "=" not in word
            ],
            _xcode_identity(environment) if sys.platform == "darwin" else None,
        ],
        "compile_args": list(plan.compile_args),
        "link_args": list(plan.link_args),
        # Everything the link with a static C++ runtime adds (see the build).
        "static_runtime": (
            [
                list(plan.static_runtime_link_args),
                cxx_runtime.STRIP_DEBUG_FLAG,
                list(cxx_runtime.STATIC_RUNTIME_ARCHIVES),
            ]
            if plan.static_runtime_link_args
            else None
        ),
        "openmp": [
            _content_identity(plan.openmp_header),
            _content_identity(plan.openmp_runtime),
        ],
        "environment": [[name, environment.get(name)] for name in BUILD_ENVIRONMENT],
        "cpu": cpu_identity(),
        "platform": [sys.platform, platform.machine()],
    }


def kernel_library_directory_name(identity: Dict[str, Any]) -> str:
    """``scorch_kernels-<machine>-<digest>``."""

    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:20]
    readable = f"{KERNEL_LIBRARY_NAME}-{platform.machine()}"
    return re.sub(r"[^A-Za-z0-9._+-]", "_", readable) + "-" + digest


def compile_kernel_library(
    directory: str,
    files: List[Tuple[str, bytes]],
    identity: Dict[str, Any],
    plan: KernelLibraryPlan,
) -> None:
    """Build scorch_kernels into ``directory``, unless another process does it first or
    did it already: the lock, staging directory and publishing of ``compile_extension``.
    The directory's ``build.json`` holds ``identity`` and ``cxx_runtime_linked``, how the
    link held the C++ runtime ("static" or "shared", ``_link_static_runtime``).
    """

    parent = os.path.dirname(directory)
    try:
        os.makedirs(parent, exist_ok=True)
        descriptor, held = _lock(directory + ".lock")
    except OSError as error:
        raise ScorchImportError(
            f"Scorch cannot write its cache directory {parent} ({error}). Set "
            "SCORCH_CACHE_DIR to a directory it can write.",
            code="native_cache_unwritable",
        ) from error
    try:
        _compile_kernel_library_holding(directory, files, identity, plan, held)
    except OSError as error:
        raise ScorchImportError(
            f"Scorch could not write its build of {KERNEL_LIBRARY_NAME} in {parent} "
            f"({error}). Make room there, or set SCORCH_CACHE_DIR to another "
            "directory, and import Scorch again.",
            code="native_cache_unwritable",
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)  # releases the lock


def _run_logged(
    command: List[str], cwd: str, environment: Dict[str, str], log: Any
) -> "subprocess.Popen[bytes]":
    log.write(("$ " + " ".join(command) + "\n").encode())
    log.flush()
    return subprocess.Popen(
        command,
        cwd=cwd,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def _static_runtime_archives(
    compiler: Tuple[str, ...], directory: str, environment: Dict[str, str], log: Any
) -> Optional[List[str]]:
    """The C++ runtime's static archives (``cxx_runtime.STATIC_RUNTIME_ARCHIVES``) the
    compiler driver would link, or None if it finds one of them nowhere:
    ``-print-file-name`` prints the path it would link, or the bare name when it finds
    none (a toolchain that packages them apart, such as Fedora's libstdc++-static)."""

    found = []
    for archive in cxx_runtime.STATIC_RUNTIME_ARCHIVES:
        process = _run_logged(
            list(compiler) + [f"-print-file-name={archive}"],
            directory,
            environment,
            log,
        )
        output, _ = process.communicate()
        log.write(output)
        path = output.decode(errors="replace").strip()
        if process.returncode != 0 or not os.path.isabs(path):
            return None
        if not os.path.isfile(path):
            return None
        found.append(path)
    return found


def _link_static_runtime(
    link: List[str],
    objects: List[str],
    plan: KernelLibraryPlan,
    directory: str,
    environment: Dict[str, str],
    log: Any,
) -> str:
    """Link scorch_kernels in ``directory`` with the C++ runtime inside it: "static" if
    the driver finds the runtime's archives and the link succeeds, else "shared", and
    then the caller links the shared runtime, as the library was linked before. The
    archives can be present and still not link into a shared library (built without
    -fPIC, or a linker without --exclude-libs); the log keeps the failed link."""

    if _static_runtime_archives(plan.compiler, directory, environment, log) is None:
        log.write(b"--- no static C++ runtime: linking the shared one\n")
        return "shared"
    command = link + list(plan.static_runtime_link_args)
    if not any(
        cxx_runtime.elf_object_has_debug_info(os.path.join(directory, obj))
        for obj in objects
    ):
        command.append(cxx_runtime.STRIP_DEBUG_FLAG)
    process = _run_logged(command, directory, environment, log)
    output, _ = process.communicate()
    log.write(
        f"--- link with the static C++ runtime (exit {process.returncode})\n".encode()
        + output
    )
    built = os.path.join(directory, KERNEL_LIBRARY_FILE)
    if process.returncode == 0 and os.path.isfile(built):
        return "static"
    try:
        os.remove(built)
    except OSError:
        pass
    log.write(b"--- the static C++ runtime did not link: linking the shared one\n")
    return "shared"


def _compile_kernel_library_holding(
    directory: str,
    files: List[Tuple[str, bytes]],
    identity: Dict[str, Any],
    plan: KernelLibraryPlan,
    held: bool,
) -> None:
    library = os.path.join(directory, KERNEL_LIBRARY_FILE)
    if os.path.isfile(library):
        return  # built while this process waited for the lock
    if os.path.lexists(directory):
        if not held:  # see _compile_holding
            raise ScorchImportError(
                f"Scorch's build directory {directory} has no {KERNEL_LIBRARY_FILE}, "
                "and this filesystem has no file locks, so Scorch cannot replace it "
                "safely. Delete the directory and import Scorch again.",
                code="native_cache_damaged",
            )
        shutil.rmtree(directory)
    staging = _staging_directory(directory, held)
    names = set(KERNEL_LIBRARY_SOURCES + KERNEL_LIBRARY_HEADERS)
    os.mkdir(os.path.join(staging, "src"))
    for name, contents in files:
        if name in names:
            with open(os.path.join(staging, "src", name), "wb") as handle:
                handle.write(contents)
    if sys.platform == "darwin":
        os.mkdir(os.path.join(staging, "include"))
        if plan.openmp_header is not None:
            shutil.copyfile(
                plan.openmp_header, os.path.join(staging, "include", "omp.h")
            )
    else:
        with open(
            os.path.join(staging, "exports.map"), "w", encoding="utf-8"
        ) as handle:
            handle.write(
                "{\n  global:\n    "
                + _KERNEL_LIBRARY_SYMBOL
                + ";\n  local:\n    *;\n};\n"
            )
    log_path = os.path.join(staging, "build.log")
    environment = build_environment()
    _say(
        f"compiling {KERNEL_LIBRARY_NAME}, Scorch's kernels, for this machine (log: "
        f"{log_path})."
    )
    started = time.monotonic()
    objects = [os.path.splitext(name)[0] + ".o" for name in KERNEL_LIBRARY_SOURCES]
    failed = None
    # How the library holds the C++ runtime: "static" or "shared" (see the link).
    cxx_runtime_linked = "shared"
    with open(log_path, "wb") as log:
        # The translation units compile in parallel; their output is logged in turn.
        running = [
            (
                _run_logged(
                    list(plan.compiler)
                    + list(plan.compile_args)
                    + ["-c", os.path.join("src", source), "-o", obj],
                    staging,
                    environment,
                    log,
                ),
                source,
            )
            for source, obj in zip(KERNEL_LIBRARY_SOURCES, objects)
        ]
        for process, source in running:
            output, _ = process.communicate()
            log.write(f"--- {source} (exit {process.returncode})\n".encode() + output)
            if process.returncode != 0 and failed is None:
                failed = process.returncode
        if failed is None:
            link = list(plan.compiler) + objects + ["-o", KERNEL_LIBRARY_FILE]
            link += list(plan.link_args)
            if plan.static_runtime_link_args:
                cxx_runtime_linked = _link_static_runtime(
                    link, objects, plan, staging, environment, log
                )
            if cxx_runtime_linked != "static":
                process = _run_logged(link, staging, environment, log)
                output, _ = process.communicate()
                log.write(f"--- link (exit {process.returncode})\n".encode() + output)
                failed = process.returncode or None
        install_name = None
        if failed is None and sys.platform == "darwin" and plan.openmp_runtime:
            install_name = _dylib_install_name(plan.openmp_runtime)
        if install_name is not None and plan.openmp_runtime is not None:
            # PyTorch's libomp records an install name from the machine it was built on
            # (/opt/llvm-openmp/lib/libomp.dylib), which a Mach-O link copies into the
            # library; the loader would look for it there. It is replaced with the file
            # the library linked, as scorch_ops' build does. The runtime's contents are
            # in the library's identity, and with them this name.
            if install_name != plan.openmp_runtime:
                change = [
                    "install_name_tool",
                    "-change",
                    install_name,
                    plan.openmp_runtime,
                    KERNEL_LIBRARY_FILE,
                ]
                process = _run_logged(change, staging, environment, log)
                output, _ = process.communicate()
                log.write(output)
                failed = process.returncode or None
    if failed is not None or not os.path.isfile(
        os.path.join(staging, KERNEL_LIBRARY_FILE)
    ):
        log_text = _read_log(log_path)
        tail = "\n".join(log_text.splitlines()[-_LOG_TAIL_LINES:])
        raise ScorchImportError(
            f"Scorch could not compile {KERNEL_LIBRARY_NAME}, its kernel library (the "
            f"build exited with status {failed}). The end of its log:\n\n"
            f"{tail or '(the build wrote no log)'}\n\nThe whole log is {log_path}. "
            + _failure_advice(log_text),
            code="native_build_failed",
        )
    for obj in objects:
        try:
            os.remove(os.path.join(staging, obj))
        except OSError:
            pass
    with open(os.path.join(staging, "build.json"), "w", encoding="utf-8") as handle:
        json.dump(
            dict(identity, cxx_runtime_linked=cxx_runtime_linked),
            handle,
            indent=1,
            sort_keys=True,
        )
    try:
        os.rename(staging, directory)
    except OSError:
        if not os.path.isfile(library):  # see _compile_holding
            raise
        shutil.rmtree(staging, ignore_errors=True)
    _say(
        f"compiled {KERNEL_LIBRARY_NAME} in {time.monotonic() - started:.0f} s; it is "
        f"kept in {directory}"
    )


def kernel_library_override() -> Optional[str]:
    """``$SCORCH_KERNEL_LIBRARY``: a compiled scorch_kernels to load in place of the
    cache's."""

    value = os.environ.get(KERNEL_LIBRARY_VARIABLE)
    return os.path.abspath(value) if value else None


def kernel_library_file() -> Optional[str]:
    """The scorch_kernels file scorch_ops loaded; None before ``load``."""

    if _module is None:
        return None
    path = _module.kernel_library_path()
    return None if path is None else str(path)


def _kernel_library(files: List[Tuple[str, bytes]], digest: str) -> str:
    """The path of the scorch_kernels compiled from ``files``, building it if needed."""

    override = kernel_library_override()
    if override is not None:
        if not os.path.isfile(override):
            raise ScorchImportError(
                f"{KERNEL_LIBRARY_VARIABLE} names {override}, which is not a file",
                code="native_kernel_library_load_failed",
            )
        return override
    plan = kernel_library_plan(build_environment(), digest)
    identity = kernel_library_identity(files, digest, plan)
    directory = os.path.join(
        cache_directory(), "native", kernel_library_directory_name(identity)
    )
    library = os.path.join(directory, KERNEL_LIBRARY_FILE)
    if not os.path.isfile(library):
        compile_kernel_library(directory, files, identity, plan)
    return library


# What glibc's dynamic loader says when a library needs a symbol version the process's
# libstdc++ lacks, as in "version `CXXABI_1.3.13' not found".
_MISSING_CXX_RUNTIME_VERSION = re.compile(
    r"version `(?:GLIBCXX|CXXABI)_[0-9.]+' not found"
)


def _cxx_runtime_advice(library: str, message: str) -> str:
    """What to do when ``library`` cannot load because it needs a newer C++ runtime than
    the process holds (cxx_runtime.py)."""

    if not _MISSING_CXX_RUNTIME_VERSION.search(message):
        return ""
    advice = (
        " The library needs a newer C++ runtime than the libstdc++ this process loaded "
        "(PyTorch loads the system's)."
    )
    try:
        with open(
            os.path.join(os.path.dirname(library), "build.json"), encoding="utf-8"
        ) as handle:
            linked = json.load(handle).get("cxx_runtime_linked")
    except (OSError, ValueError, AttributeError):
        linked = None
    if linked == "shared":
        advice += (
            " Its build linked the shared runtime because the compiler had no static "
            "one it could link into the library (libstdc++.a and libgcc_eh.a; its "
            "build.log says which): install the compiler's static C++ runtime, or set "
            "CXX to a compiler whose runtime this process's libstdc++ covers."
        )
    return advice


def _attach(module: ModuleType, library: str) -> None:
    """Load scorch_kernels from ``library`` into ``module``, or raise why it cannot be."""

    refusal = module._attach_kernel_library(library)
    if refusal is not None:
        code, message = refusal
        advice = (
            f" Unset {KERNEL_LIBRARY_VARIABLE}, or point it at the library built with "
            "this scorch_ops."
            if kernel_library_override() is not None
            else " Delete it and import Scorch again."
        )
        raise ScorchImportError(
            f"scorch_ops cannot use the kernel library {message}."
            f"{_cxx_runtime_advice(library, message)}{advice}",
            code=code,
        )


def load_extension_file(name: str, path: str) -> ModuleType:
    """Import the compiled module ``name`` from ``path`` (not through ``sys.path``)."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ScorchImportError(
            f"cannot load the compiled {name} at {path}",
            code="native_extension_load_failed",
        )
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except ImportError as error:
        raise ScorchImportError(
            f"cannot load the compiled {name} at {path} ({error}). Delete "
            f"{os.path.dirname(path)} and import Scorch again to compile it anew.",
            code="native_extension_load_failed",
        ) from error
    return module


def library_override() -> Optional[str]:
    """``$SCORCH_OPS_LIBRARY`` as an absolute path, if it is set."""

    override = os.environ.get(LIBRARY_VARIABLE)
    return os.path.abspath(override) if override else None


def library_path() -> str:
    """The compiled scorch_ops this installation loads, whether it exists yet or not:
    ``$SCORCH_OPS_LIBRARY`` if it is set, else the cache's build for this identity."""

    override = library_override()
    if override is not None:
        return override
    files = native_files()
    _, _, directory = scorch_ops_build(files, kernel_library_digest(files))
    return os.path.join(directory, SCORCH_OPS.library_name())


def scorch_ops_build(
    files: List[Tuple[str, bytes]], digest: str
) -> Tuple[NativeExtension, Dict[str, Any], str]:
    """scorch_ops as it is built from ``files``: compiled with the digest of the kernel
    library it loads; its identity; its directory in the cache."""

    extension = replace(
        SCORCH_OPS,
        extra_compile_args=SCORCH_OPS.extra_compile_args + (_digest_define(digest),),
    )
    identity = build_identity(files, extension)
    directory = os.path.join(
        cache_directory(), "native", build_directory_name(identity)
    )
    return extension, identity, directory


def load() -> ModuleType:
    """The scorch_ops module for this installation, compiled first if it has to be,
    with scorch_kernels, the library of its kernels, attached.

    It is also put in ``sys.modules``, so that ``import scorch_ops`` binds it.

    With ``$SCORCH_OPS_LIBRARY`` set, the module is loaded from that file instead of the
    cache's build, and with ``$SCORCH_KERNEL_LIBRARY`` set, the kernel library is; with
    both, nothing is compiled. Scorch cannot check that a scorch_ops file was compiled
    for this PyTorch and this CPU (scorch_ops checks that a kernel library was compiled
    from its sources when it attaches it); the test suite sets both so that the
    processes a test starts load the builds the test session loaded, whatever compiler
    settings the test gives them.
    """

    global _module
    if _module is not None:
        # A shim run again (``scorch_ops`` dropped from ``sys.modules`` and imported
        # anew) puts the same module back.
        sys.modules[EXTENSION_NAME] = _module
        return _module
    files = native_files()
    digest = kernel_library_digest(files)
    # scorch_kernels and scorch_ops are separate builds; when both have to be compiled,
    # the kernel library compiles on another thread while scorch_ops compiles here.
    kernels: Dict[str, Any] = {}

    def find_kernel_library() -> None:
        try:
            kernels["path"] = _kernel_library(files, digest)
        except BaseException as error:  # raised on the importing thread, below
            kernels["error"] = error

    worker: Optional[threading.Thread] = None
    library = library_override()
    if library is not None:
        if not os.path.isfile(library):
            raise ScorchImportError(
                f"{LIBRARY_VARIABLE} names {library}, which is not a file",
                code="native_extension_load_failed",
            )
        find_kernel_library()
    else:
        extension, identity, directory = scorch_ops_build(files, digest)
        library = os.path.join(directory, SCORCH_OPS.library_name())
        if os.path.isfile(library):
            find_kernel_library()
        else:
            worker = threading.Thread(
                target=find_kernel_library, name="scorch-kernels-build", daemon=True
            )
            worker.start()
            try:
                compile_extension(extension, directory, files, identity)
            finally:
                worker.join()  # no compiler is left running whatever happened here
    if "error" in kernels:
        raise kernels["error"]
    module = load_extension_file(EXTENSION_NAME, library)
    _attach(module, kernels["path"])
    sys.modules[EXTENSION_NAME] = module
    _module = module
    return module


def _compiled_library(extension: NativeExtension, variable: str) -> str:
    """The file to load ``extension`` from: ``$<variable>`` if it is set, else the
    cache's build for this identity, compiled first if it is not there yet."""

    override = os.environ.get(variable)
    if override:
        library = os.path.abspath(override)
        if not os.path.isfile(library):
            raise ScorchImportError(
                f"{variable} names {library}, which is not a file",
                code="native_extension_load_failed",
            )
        return library
    files = native_files(extension)
    identity = build_identity(files, extension)
    directory = os.path.join(
        cache_directory(), "native", build_directory_name(identity)
    )
    library = os.path.join(directory, extension.library_name())
    if not os.path.isfile(library):
        compile_extension(extension, directory, files, identity)
    return library


def load_torch_sparse() -> ModuleType:
    """The scorch_torch_sparse module for this installation, compiled first if it has
    to be.

    It is loaded the first time ``torch_operators`` needs it, so with
    ``SCORCH_TORCH_OPERATORS=0`` at import nothing compiles it, and it is not put in
    ``sys.modules``: nothing imports it by name. With ``$SCORCH_TORCH_SPARSE_LIBRARY``
    set, it is loaded from that file and nothing is compiled, as ``load`` does with
    ``$SCORCH_OPS_LIBRARY``.
    """

    global _torch_sparse
    if _torch_sparse is None:
        library = _compiled_library(TORCH_SPARSE, TORCH_SPARSE_LIBRARY_VARIABLE)
        _torch_sparse = load_extension_file(TORCH_SPARSE.name, library)
    return _torch_sparse


def loaded_torch_sparse() -> Optional[ModuleType]:
    """The module ``load_torch_sparse`` returned, or None before it has been called."""

    return _torch_sparse


def load_blocked() -> ModuleType:
    """The scorch_blocked module for this installation, compiled first if it has to be.

    It is loaded the first time a blocked operand needs one of its kernels, and it is
    not put in ``sys.modules``: nothing imports it by name. With
    ``$SCORCH_BLOCKED_LIBRARY`` set, it is loaded from that file and nothing is
    compiled, as ``load`` does with ``$SCORCH_OPS_LIBRARY``.
    """

    global _blocked
    if _blocked is None:
        library = _compiled_library(BLOCKED, BLOCKED_LIBRARY_VARIABLE)
        _blocked = load_extension_file(BLOCKED.name, library)
    return _blocked


def ensure_loaded() -> None:
    """Make ``import scorch_ops`` bind the module ``load`` returns.

    Called once, when ``scorch`` is imported, before any of its modules imports
    scorch_ops. The import goes through Python's import system, so it finds what an
    ``import scorch_ops`` elsewhere would find:

    * ``scorch_ops.py``, which Scorch installs beside the ``scorch`` package: it calls
      ``load`` and puts the compiled module in its own place;
    * the same file still running, when ``import scorch_ops`` came before
      ``import scorch``: ``load`` is called here;
    * the module ``load`` returns, loaded by an earlier run of this module (after
      ``importlib.reload`` or a fresh ``import scorch``), which is taken over;
    * anything else, a compiled scorch_ops left over from an install that compiled it
      ahead of time above all, which is refused: two copies of scorch_ops in one process
      would each keep their own write-witness table.
    """

    try:
        module = importlib.import_module(EXTENSION_NAME)
    except ModuleNotFoundError as error:
        if error.name != EXTENSION_NAME:
            raise
        load()  # the scorch package was copied without scorch_ops.py
        return
    if module is _module:
        return
    if getattr(module, "_SCORCH_OPS_SHIM", False):
        load()
        return
    origin = getattr(module, "__file__", None) or repr(module)
    if _same_file(getattr(module, "__file__", None), library_path()):
        # This module ran before (``importlib.reload``, or ``scorch`` dropped from
        # ``sys.modules`` and imported again) and loaded it: take it over.
        _adopt(module)
        return
    raise ScorchImportError(
        f"Python found scorch_ops at {origin}, which is not the build Scorch compiled "
        "for this installation. It is most likely left over from an install that "
        "compiled scorch_ops ahead of time; delete it and import Scorch again.",
        code="native_extension_shadowed",
    )


def _same_file(first: Optional[str], second: str) -> bool:
    if not first:
        return False
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def _adopt(module: ModuleType) -> None:
    global _module
    _module = module
    sys.modules[EXTENSION_NAME] = module


# Importing this module is what compiles or loads scorch_ops: ``scorch/__init__.py``
# imports it before any module that imports scorch_ops.
ensure_loaded()
