"""The environment a kernel build's compiler and linker run in.

A kernel is built by two programs, the compiler and then the linker driver
(``scorch._core.utils._compile_generated_kernel``), each started with exactly
``KernelBuildOptions.build_child_environment``, the closed environment the toolchain
identity keys on. Nothing of this process's environment reaches them: not a variable the
snapshot did not take, and not a sanitizer runtime's (``LD_PRELOAD``,
``DYLD_INSERT_LIBRARIES``, ``*SAN_OPTIONS``) in a sanitizer run, where the kernel is loaded
into this process, which has the runtime. The compiler here is a wrapper that records its
arguments and its whole environment on every invocation, then runs the real compiler.
"""

from __future__ import annotations

import os
import re
import shlex
import sys
from pathlib import Path

import scorch._core.utils as utils  # type: ignore[import-untyped]
from scorch._core.compiler.compile_options import (  # type: ignore[import-untyped]
    CompileOptions,
)

# Variables a shell sets for itself, which the wrapper's env reports beside its own.
_SHELL_VARIABLES = {"PWD", "OLDPWD", "SHLVL", "_"}

_LIBRARY = (
    "SCORCH_KERNEL_EXPORT const ScorchKernelInterface scorch_kernel_interface = "
    '{SCORCH_KERNEL_ABI_VERSION, "evaluate", SCORCH_KERNEL_FLOAT32};\n'
    "SCORCH_KERNEL_EXPORT int32_t scorch_kernel_run(const ScorchKernelCall*) "
    "noexcept { return 0; }\n"
)


def _recording_compiler(tmp_path: Path, monkeypatch) -> tuple[Path, object]:
    """CXX is a wrapper that appends ``== <arguments>`` and its environment to a record
    on every invocation; the build options are snapshotted with it."""

    record = tmp_path / "compiler_environment.txt"
    wrapper = tmp_path / "cxx"
    real = CompileOptions.from_environment().build.cxx_compiler_path
    wrapper.write_text(
        "#!/bin/sh\n"
        f"{{ printf '== %s\\n' \"$*\"; /usr/bin/env; }} >> {shlex.quote(str(record))}\n"
        f'exec {shlex.quote(real)} "$@"\n'
    )
    wrapper.chmod(0o755)
    monkeypatch.setenv("CXX", str(wrapper))
    build = CompileOptions.from_environment(
        forced_schedule=None, regblock_override=None, verify_cin_override=False
    ).build
    assert os.path.samefile(build.cxx_compiler_path, wrapper)
    record.write_text("")  # the toolchain probe ran the wrapper; only the build counts
    return record, build


def _build(tmp_path: Path, build, name: str) -> utils._JITBuildRequest:
    request = utils._JITBuildRequest(
        name=name,
        cpp_sources=(utils.jit_preamble_text(), _LIBRARY),
        functions=("evaluate",),
        extra_cflags=build.extra_cflags,
        extra_ldflags=build.extra_ldflags,
        build_directory=str(tmp_path / "build"),
        build_options=build,
    )
    utils._build_and_load_kernel(request)
    return request


def _invocations(record: Path) -> list[tuple[str, dict[str, str]]]:
    """Each recorded invocation's arguments and environment."""

    invocations = []
    for block in record.read_text().split("== ")[1:]:
        arguments, _, environment = block.partition("\n")
        variables = dict(
            re.findall(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", environment, re.M)
        )
        invocations.append((arguments, variables))
    return invocations


def _from_the_probe(environment: dict[str, str]) -> bool:
    """Whether an invocation is the toolchain probe's: the probe runs the driver with
    ``TMPDIR`` set to a directory of its own (toolchain_identity._probe)."""

    return os.path.basename(environment.get("TMPDIR", "")).startswith(
        "scorch-toolchain-probe-"
    )


def _probe_queries_are_dry_runs_or_driver_queries(invocations) -> bool:
    """Every probe invocation is a dry run (-###) or, where the driver hands linking to
    collect2 (gcc), one of the two queries that find the linker it runs, each asked
    once."""

    queries = sorted(
        arguments
        for arguments, environment in invocations
        if _from_the_probe(environment) and not arguments.endswith(" -###")
    )
    return queries in ([], ["-print-prog-name=ld", "-print-search-dirs"])


def test_the_compiler_and_the_linker_run_in_the_closed_environment(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SCORCH_TEST_NOT_IN_THE_SNAPSHOT", "1")
    record, build = _recording_compiler(tmp_path, monkeypatch)
    request = _build(tmp_path, build, "jit_closed_environment")

    closed = build.build_child_environment(utils._prepare_compiler_toolchain(request))
    # The build's two; the toolchain probe's invocations (its dry runs, -###, and with
    # gcc its two linker queries) come first.
    recorded = _invocations(record)
    assert _probe_queries_are_dry_runs_or_driver_queries(recorded)
    invocations = [
        (arguments, environment)
        for arguments, environment in recorded
        if not _from_the_probe(environment)
    ]
    assert len(invocations) == 2
    assert invocations[0][0].endswith(" -c main.cpp -o main.o")
    # The link: -shared, then (on Linux, with the static C++ runtime) the runtime's link
    # options, then the object and the library it writes.
    link = shlex.split(invocations[1][0])
    assert link[0] == "-shared"
    after_object = link[link.index("main.o") + 1 :]
    assert after_object[:2] == ["-o", "jit_closed_environment.so"]
    for arguments, environment in invocations:
        assert {name: environment.get(name) for name in closed} == closed, arguments
        assert set(environment) - set(closed) <= _SHELL_VARIABLES, arguments


def test_a_sanitizer_runtimes_variables_do_not_reach_the_toolchain(
    tmp_path, monkeypatch
):
    record, build = _recording_compiler(tmp_path, monkeypatch)
    # LD_PRELOAD of a library every process already has; on macOS no library is
    # inserted, and the options alone are planted.
    planted = {
        "ASAN_OPTIONS": "verbosity=0",
        "LSAN_OPTIONS": "verbosity=0",
        "UBSAN_OPTIONS": "verbosity=0",
    }
    if sys.platform.startswith("linux"):
        planted["LD_PRELOAD"] = "libc.so.6"
    for name, value in planted.items():
        monkeypatch.setenv(name, value)
    _build(tmp_path, build, "jit_no_sanitizer_variables")

    # The toolchain probe's two dry runs (with gcc, also its two linker queries) and the
    # build's compiler and linker.
    invocations = _invocations(record)
    assert sum(arguments.endswith(" -###") for arguments, _ in invocations) == 2
    assert _probe_queries_are_dry_runs_or_driver_queries(invocations)
    assert sum(not _from_the_probe(environment) for _, environment in invocations) == 2
    for arguments, environment in invocations:
        assert not set(planted) & set(environment), arguments
