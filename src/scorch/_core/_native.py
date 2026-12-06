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
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from . import PACKAGE_DIR
from ..exceptions import ScorchImportError

EXTENSION_NAME = "scorch_ops"

# The translation units of scorch_ops, in scorch/csrc.
SOURCES: Tuple[str, ...] = (
    "ops.cpp",
    "spmm_gathered.cpp",
    "spmm_panelled.cpp",
    "sealed_values.cpp",
    "schedule_key.cpp",
    "generated_kernel.cpp",
    "kernel_timing.cpp",
)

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
        tail = "\n".join(log_text.splitlines()[-_LOG_TAIL_LINES:])
        raise ScorchImportError(
            f"Scorch could not compile its native extension {extension.name} (the "
            f"build exited with status {completed.returncode}). The end of its "
            f"log:\n\n{tail or '(the build wrote no log)'}\n\nThe whole log is "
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
    identity = build_identity(native_files())
    directory = os.path.join(
        cache_directory(), "native", build_directory_name(identity)
    )
    return os.path.join(directory, SCORCH_OPS.library_name())


def load() -> ModuleType:
    """The scorch_ops module for this installation, compiled first if it has to be.

    It is also put in ``sys.modules``, so that ``import scorch_ops`` binds it.

    With ``$SCORCH_OPS_LIBRARY`` set, the module is loaded from that file instead and
    nothing is compiled. Scorch cannot check that the file was compiled from these
    sources for this PyTorch and this CPU; the test suite sets it so that the processes
    a test starts load the build the test session loaded, whatever compiler settings
    the test gives them.
    """

    global _module
    if _module is not None:
        # A shim run again (``scorch_ops`` dropped from ``sys.modules`` and imported
        # anew) puts the same module back.
        sys.modules[EXTENSION_NAME] = _module
        return _module
    library = _compiled_library(SCORCH_OPS, LIBRARY_VARIABLE)
    module = load_extension_file(EXTENSION_NAME, library)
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
