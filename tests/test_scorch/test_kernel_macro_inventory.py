"""The macro inventory's disk entry (``utils.kernel_macro_names``) gives what a probe
with no disk entry gives.

The inventory is the set of macros defined where a kernel's code begins, asked of the
kernel's compiler with ``-dM -E``. Its disk entry is used again only while what the
preprocessor's answer depends on in the file system is unchanged: each file it read,
named in its make-style dependency list, in the same state, and a header at exactly
the paths where there was one among those it may have looked at (an ``#include`` up to
the header it found, every path ``__has_include`` tries), symbolic links followed.
When what is looked for is known only by preprocessing, no disk entry is written. An
explicit refresh (``compile_options.clear_build_snapshot_cache``) asks the compiler
again and reads the package's header files again.

Changes the entry once missed: a header created where ``__has_include`` looks for it,
a change to a file whose name holds ``$`` (which the dependency list writes ``$$``), a
file replaced by another of the same size and modification time; a header created
where the search looks before the one it found, or where a macro wrapping
``__has_include`` looks, on a file system whose directories kept their size and times;
a header looked for through an object-like alias of ``__has_include``, or with a
backslash-newline before the operator's parenthesis; a dangling symbolic link that
gained a target in another directory; a header found by ``#include`` of a macro when
one is installed earlier in the search order; and a header looked for by an operator
that a token paste forms (``#define FEATURE(x) __has_ ## x``), whose name no text
spells, which now writes no disk entry. The pastes system headers write in conditions
(Clang's ``stdint.h``, glibc's ``features.h``) cannot form one, and keep the entry.
Directives and pastes spelled in ways the preprocessor reads and the inventory did not:
the digraphs ``%:`` and ``%:%:``, a comment or another white-space character around a
directive's name, and a comment opener inside a literal the inventory misread (a raw
string literal, a character literal after an identifier, an apostrophe its line ends).

Threads that compile kernels at once share the inventory's state in the process; two
first lookups at once once failed while one observed the paths the other was adding.

A header that appeared and went again while the compiler ran (or went and came back)
left every path in the state it was in before the probe, and the entry kept what the
compiler saw then. The directories the paths are in are now observed too, and the times
observed must be old enough for such a change to show in them.

The probe once compiled ``kernel.cpp`` in a directory of its own, with the compiler's
absolute path and no launcher directory on ``PATH``, while the build compiles
``main.cpp`` in its staging directory: a preamble that defined a macro when
``__has_include("main.cpp")`` found the translation unit defined it in the build only.
The probe now compiles as the build does.
"""

from __future__ import annotations

import dataclasses
import glob
import json
import os
import pathlib
import shutil
import signal
import stat
import subprocess
import sys
import threading
from typing import Callable, Dict, List, Sequence, Tuple

import pytest
import torch

import scorch
from scorch import STensor
from scorch._core import utils
from scorch._core.compiler import compile_options
from scorch._core.compiler.compile_options import CompileOptions
from scorch._core.ops import lower_and_exec_cin

# The directory the scorch under test was imported from, for the other process.
_SOURCE_ROOT = str(pathlib.Path(scorch.__file__).resolve().parents[1])


def _build(preamble: str) -> object:
    return dataclasses.replace(
        utils._resolve_compile_options(None).build, preamble_source=preamble
    )


def _test_macros(names: frozenset) -> List[str]:
    return sorted(name for name in names if name.startswith("SCORCH_TEST_"))


def _new_process_macros(
    preamble: str,
    environment: Dict[str, str],
    include_directories: Sequence[str] = (),
    flags: Sequence[str] = (),
) -> List[str]:
    """The test macros another process finds for ``preamble``, using the disk entry,
    with ``include_directories`` searched first (``-I``, as ``_searching`` adds them
    in this process) and the compiler flags ``flags`` after them."""

    probe = (
        "import dataclasses, json, sys\n"
        "from scorch._core import utils\n"
        "utils._KERNEL_COMPILE_FLAGS += tuple("
        "'-I' + d for d in json.loads(sys.argv[2])) + tuple(json.loads(sys.argv[3]))\n"
        "build = dataclasses.replace(utils._resolve_compile_options(None).build, "
        "preamble_source=sys.argv[1])\n"
        "names = utils.kernel_macro_names(build)\n"
        "print(' '.join(sorted(n for n in names if n.startswith('SCORCH_TEST_'))))\n"
    )
    shown = subprocess.run(
        [
            sys.executable,
            "-c",
            probe,
            preamble,
            json.dumps(list(include_directories)),
            json.dumps(list(flags)),
        ],
        env=dict(environment, PYTHONPATH=_SOURCE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return shown.stdout.split()


def _searching(monkeypatch: pytest.MonkeyPatch, directories: Sequence[str]) -> None:
    """Make the kernel's compiler search ``directories`` first, in order (``-I``)."""

    monkeypatch.setattr(
        utils,
        "_KERNEL_COMPILE_FLAGS",
        utils._KERNEL_COMPILE_FLAGS + tuple(f"-I{d}" for d in directories),
    )


def _entries(extensions: pathlib.Path) -> List[str]:
    return glob.glob(str(extensions / "**" / "kernel-macros-*.json"), recursive=True)


def _created_keeping_directory_times(path: pathlib.Path, text: str) -> None:
    """Create ``path``, then give its directory back the access and modification times
    it had (a file system whose clock did not move between the two)."""

    before = os.stat(path.parent)
    path.write_text(text)
    os.utime(path.parent, ns=(before.st_atime_ns, before.st_mtime_ns))


def _skip_unless_no_break_space_is_white_space(build: object) -> None:
    """Skip a case that spells a directive with a no-break space (U+00A0) after ``#``
    unless the kernels' compiler reads that space as white space. Clang does; GCC
    rejects the line ("invalid preprocessing directive"), so there the text is no
    directive and a translation unit holding it does not compile."""

    shown = subprocess.run(
        [build.cxx_compiler_path, "-std=c++17", "-x", "c++", "-E", "-dM", "-"],
        input="# define SCORCH_TEST_SPACE 1\n",
        capture_output=True,
        text=True,
    )
    if shown.returncode != 0 or "SCORCH_TEST_SPACE" not in shown.stdout:
        pytest.skip(
            f"{build.cxx_compiler_path} does not read a no-break space after # as "
            "white space, so the text is not a directive"
        )


def _cold_macros(build: object, extensions: pathlib.Path) -> List[str]:
    for entry in _entries(extensions):
        os.remove(entry)
    compile_options.clear_build_snapshot_cache()
    return _test_macros(utils.kernel_macro_names(build))


# Each setup writes the headers the preamble includes and returns the preamble, the
# change to make after the first lookup, and the directories the compiler searches
# first.
Setup = Callable[[pathlib.Path], Tuple[str, Callable[[], None], Tuple[str, ...]]]


def _probe(directory: pathlib.Path, text: str) -> str:
    (directory / "probe.h").write_text(text)
    return f'#include "{directory / "probe.h"}"\n'


def _create_header_for_has_include(directory: pathlib.Path):
    preamble = _probe(
        directory,
        '#if __has_include("scorch_test_feature.h")\n'
        "#define SCORCH_TEST_FEATURE 1\n"
        "#endif\n"
        "#define SCORCH_TEST_PROBE 1\n",
    )

    def change() -> None:
        (directory / "scorch_test_feature.h").write_text("\n")

    return preamble, change, ()


def _dollar_in_name(directory: pathlib.Path):
    header = directory / "probe$file.h"
    header.write_text("#define SCORCH_TEST_DOLLAR_FIRST 1\n")

    def change() -> None:
        header.write_text("#define SCORCH_TEST_DOLLAR_SECOND 22\n")

    return f'#include "{header}"\n', change, ()


def _replaced_with_same_size_and_time(directory: pathlib.Path):
    header = directory / "probe.h"
    header.write_text("#define SCORCH_TEST_REPLACE_A 1\n")

    def change() -> None:
        before = os.stat(header)
        replacement = directory / "probe.h.new"
        replacement.write_text("#define SCORCH_TEST_REPLACE_B 1\n")
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(replacement, header)
        after = os.stat(header)
        assert (after.st_size, after.st_mtime_ns) == (
            before.st_size,
            before.st_mtime_ns,
        )

    return f'#include "{header}"\n', change, ()


def _two_search_directories(directory: pathlib.Path) -> Tuple[pathlib.Path, ...]:
    first, second = directory / "first", directory / "second"
    first.mkdir()
    second.mkdir()
    return first, second


def _header_earlier_in_the_search(directory: pathlib.Path):
    first, second = _two_search_directories(directory)
    (second / "z.h").write_text("#define SCORCH_TEST_SECOND 1\n")

    def change() -> None:
        _created_keeping_directory_times(first / "z.h", "#define SCORCH_TEST_FIRST 1\n")

    return "#include <z.h>\n", change, (str(first), str(second))


def _header_for_a_wrapping_macro(directory: pathlib.Path):
    first, second = _two_search_directories(directory)
    preamble = _probe(
        directory,
        "#define SCORCH_HAS(header) __has_include(header)\n"
        "#if SCORCH_HAS(<v.h>)\n"
        "#define SCORCH_TEST_V 1\n"
        "#endif\n",
    )

    def change() -> None:
        _created_keeping_directory_times(second / "v.h", "\n")

    return preamble, change, (str(first), str(second))


def _alias_of_has_include(directory: pathlib.Path):
    preamble = _probe(
        directory,
        "#define SCORCH_HAS __has_include\n"
        '#if SCORCH_HAS("scorch_test_feature.h")\n'
        "#define SCORCH_TEST_FEATURE 1\n"
        "#endif\n",
    )

    def change() -> None:
        (directory / "scorch_test_feature.h").write_text("\n")

    return preamble, change, ()


def _line_splice_before_the_parenthesis(directory: pathlib.Path):
    preamble = _probe(
        directory,
        "#if __has_include\\\n"
        '("scorch_test_feature.h")\n'
        "#define SCORCH_TEST_FEATURE 1\n"
        "#endif\n",
    )

    def change() -> None:
        (directory / "scorch_test_feature.h").write_text("\n")

    return preamble, change, ()


def _dangling_link_gains_a_target(directory: pathlib.Path):
    elsewhere = directory / "elsewhere"
    elsewhere.mkdir()
    os.symlink(elsewhere / "target.h", directory / "scorch_test_feature.h")
    preamble = _probe(
        directory,
        '#if __has_include("scorch_test_feature.h")\n'
        "#define SCORCH_TEST_FEATURE 1\n"
        "#endif\n",
    )

    def change() -> None:
        (elsewhere / "target.h").write_text("\n")

    return preamble, change, ()


def _header_a_macro_names_installed_earlier(directory: pathlib.Path):
    first, second = _two_search_directories(directory)
    (second / "which.h").write_text("#define SCORCH_TEST_LATER 1\n")
    preamble = _probe(
        directory, "#define WHICH_HEADER <which.h>\n#include WHICH_HEADER\n"
    )

    def change() -> None:
        (first / "which.h").write_text("#define SCORCH_TEST_EARLIER 1\n")

    return preamble, change, (str(first), str(second))


def _search_directory_created_later(directory: pathlib.Path):
    first, second = directory / "first", directory / "second"
    second.mkdir()
    (second / "z.h").write_text("#define SCORCH_TEST_SECOND 1\n")

    def change() -> None:
        first.mkdir()
        (first / "z.h").write_text("#define SCORCH_TEST_FIRST 1\n")

    return "#include <z.h>\n", change, (str(first), str(second))


def _search_directory_created_later_for_a_macro_name(directory: pathlib.Path):
    first, second = directory / "first", directory / "second"
    second.mkdir()
    (second / "which.h").write_text("#define SCORCH_TEST_LATER 1\n")
    preamble = _probe(
        directory, "#define WHICH_HEADER <which.h>\n#include WHICH_HEADER\n"
    )

    def change() -> None:
        first.mkdir()
        (first / "which.h").write_text("#define SCORCH_TEST_EARLIER 1\n")

    return preamble, change, (str(first), str(second))


def _header_past_a_missing_directory(directory: pathlib.Path):
    """``#include "missing/../main.cpp"`` from the translation unit, whose directory
    holds no ``missing``: the lookup there finds nothing, and the search goes on. The
    second search directory holds the header; the change creates one in the first."""

    first, second = _two_search_directories(directory)
    for searched in (first, second):
        (searched / "missing").mkdir()
    (second / "main.cpp").write_text("#define SCORCH_TEST_SECOND 1\n")

    def change() -> None:
        (first / "main.cpp").write_text("#define SCORCH_TEST_FIRST 1\n")

    return '#include "missing/../main.cpp"\n', change, (str(first), str(second))


def _searches_nested_frameworks() -> None:
    """Skip unless the kernel's compiler is Clang, which looks in the frameworks
    nested in the including file's framework."""

    compiler = utils._resolve_compile_options(None).build.cxx_compiler_path
    shown = subprocess.run([compiler, "--version"], capture_output=True, text=True)
    if "clang" not in shown.stdout.lower():
        pytest.skip("only Clang looks in nested frameworks")


def _header_installed_in_a_nested_framework(directory: pathlib.Path):
    """A framework's header asks ``__has_include(<Inner/option.h>)``; the change
    installs that header in the framework nested in it, where Clang looks after the
    search directories."""

    _searches_nested_frameworks()
    outer = directory / "Outer.framework"
    nested = outer / "Frameworks" / "Inner.framework" / "Headers"
    nested.mkdir(parents=True)
    (outer / "Headers").mkdir()
    top = outer / "Headers" / "top.h"
    top.write_text(
        "#if __has_include(<Inner/option.h>)\n#define SCORCH_TEST_FEATURE 1\n"
        "#endif\n#define SCORCH_TEST_PROBE 1\n"
    )

    def change() -> None:
        (nested / "option.h").write_text("\n")

    return f'#include "{top}"\n', change, ()


def _nested_framework_header_hides_a_private_one(directory: pathlib.Path):
    """A framework's header includes ``<Inner/option.h>``, found among the nested
    framework's private headers; the change installs one among its headers, which
    Clang tries first."""

    _searches_nested_frameworks()
    outer = directory / "Outer.framework"
    inner = outer / "Frameworks" / "Inner.framework"
    for kind in ("Headers", "PrivateHeaders"):
        (inner / kind).mkdir(parents=True)
    (inner / "PrivateHeaders" / "option.h").write_text(
        "#define SCORCH_TEST_PRIVATE 1\n"
    )
    (outer / "Headers").mkdir()
    top = outer / "Headers" / "top.h"
    top.write_text("#include <Inner/option.h>\n")

    def change() -> None:
        (inner / "Headers" / "option.h").write_text("#define SCORCH_TEST_PUBLIC 1\n")

    return f'#include "{top}"\n', change, ()


def _include_spelled(spelling: str) -> Setup:
    """``#include <z.h>`` spelled ``spelling``, found in the second search directory;
    the change creates one in the first."""

    def setup(directory: pathlib.Path):
        first, second = _two_search_directories(directory)
        (second / "z.h").write_text("#define SCORCH_TEST_SECOND 1\n")

        def change() -> None:
            (first / "z.h").write_text("#define SCORCH_TEST_FIRST 1\n")

        return spelling.replace("HEADER", "<z.h>"), change, (str(first), str(second))

    return setup


def _has_include_between(before: str, after: str) -> Setup:
    """``#if __has_include("scorch_test_feature.h")`` with ``before`` ahead of it and
    ``after`` behind it; the change creates the header."""

    def setup(directory: pathlib.Path):
        preamble = _probe(
            directory,
            before + '#if __has_include("scorch_test_feature.h")\n'
            "#define SCORCH_TEST_FEATURE 1\n"
            "#endif\n"
            "#define SCORCH_TEST_PROBE 1\n" + after,
        )

        def change() -> None:
            (directory / "scorch_test_feature.h").write_text("\n")

        return preamble, change, ()

    return setup


CHANGES: Dict[str, Setup] = {
    "a header created where __has_include looks": _create_header_for_has_include,
    "a file whose name holds a dollar sign": _dollar_in_name,
    "a file replaced keeping size and time": _replaced_with_same_size_and_time,
    "a header created earlier in the search": _header_earlier_in_the_search,
    "a header created where a wrapping macro looks": _header_for_a_wrapping_macro,
    "a header an alias of __has_include looks for": _alias_of_has_include,
    "a line splice before the operator's parenthesis": (
        _line_splice_before_the_parenthesis
    ),
    "a dangling link that gains a target": _dangling_link_gains_a_target,
    "a header a macro names installed earlier": _header_a_macro_names_installed_earlier,
    "a search directory created later": _search_directory_created_later,
    "a search directory created later for a macro's header": (
        _search_directory_created_later_for_a_macro_name
    ),
    "a header earlier in the search, past a directory the translation unit's lacks": (
        _header_past_a_missing_directory
    ),
    "a header installed in a framework nested in the including one": (
        _header_installed_in_a_nested_framework
    ),
    "a nested framework's header that hides its private one": (
        _nested_framework_header_hides_a_private_one
    ),
    # Directives as the preprocessor reads them: the digraph %: for #, a comment that
    # spans lines or a form feed, vertical tab or no-break space after the #.
    "an include the digraph introduces": _include_spelled("%:include HEADER\n"),
    "an include after a comment that spans lines": _include_spelled(
        "#/* a comment\n that spans lines */include HEADER\n"
    ),
    "an include after a form feed": _include_spelled("#\finclude HEADER\n"),
    "an include after a vertical tab": _include_spelled("#\vinclude HEADER\n"),
    "an include after a no-break space": _include_spelled("#\u00a0include HEADER\n"),
    # A comment opener the preprocessor reads inside a literal, ahead of the lookup:
    # in a raw string literal after a quote, in a character literal after an
    # identifier, in an apostrophe's literal that the line ends.
    "has_include after a raw string literal": _has_include_between(
        'static const char* scorch_test_raw = R"x(" /*)x";\n', "// */\n"
    ),
    "has_include after a character literal that follows an identifier": (
        _has_include_between("#define SCORCH_TEST_QUOTE(x) x'/*'\n", "/* */\n")
    ),
    "has_include after an apostrophe its line ends": _has_include_between(
        "#if 0\n#error the scan doesn't /* stop here\n#endif\n", "/* */\n"
    ),
}


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_the_inventory_after_a_change_is_what_a_cold_probe_gives(
    change: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    preamble, make_change, include_directories = CHANGES[change](tmp_path)
    _searching(monkeypatch, include_directories)
    build = _build(preamble)
    if "no-break space" in change:
        _skip_unless_no_break_space_is_white_space(build)
    compile_options.clear_build_snapshot_cache()
    before = _test_macros(utils.kernel_macro_names(build))
    assert _entries(extensions)  # the case is one a disk entry follows
    make_change()

    # Another process reads the disk entry this one wrote, with no refresh.
    in_new_process = _new_process_macros(
        preamble, dict(os.environ), include_directories
    )
    compile_options.clear_build_snapshot_cache()
    after_refresh = _test_macros(utils.kernel_macro_names(build))
    cold = _cold_macros(build, extensions)

    assert cold != before  # the change changes the macros
    assert in_new_process == cold
    assert after_refresh == cold
    compile_options.clear_build_snapshot_cache()


@pytest.mark.parametrize(
    "change",
    (
        "a header created earlier in the search",
        "a header created where a wrapping " "macro looks",
    ),
)
def test_a_file_system_that_keeps_directory_times_still_shows_a_new_header(
    change: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory whose size and times stay the same when a file is created in it (a
    file system that gives directories a fixed size and stamps times by a clock tick,
    when the creation falls in the tick of the first lookup): the disk entry still
    sees the new header, because it checks the paths themselves. Every ``os.stat`` of
    a directory here gives what the first one gave."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    preamble, make_change, include_directories = CHANGES[change](tmp_path)
    _searching(monkeypatch, include_directories)
    real_stat = os.stat
    first_seen: Dict[str, os.stat_result] = {}

    def fixed_directories(path, *args, **kwargs):
        status = real_stat(path, *args, **kwargs)
        if not stat.S_ISDIR(status.st_mode) or isinstance(path, int):
            return status
        return first_seen.setdefault(os.fsdecode(os.fspath(path)), status)

    monkeypatch.setattr(os, "stat", fixed_directories)
    build = _build(preamble)
    compile_options.clear_build_snapshot_cache()
    before = _test_macros(utils.kernel_macro_names(build))
    make_change()
    # As another process does: nothing kept in this one, no explicit refresh.
    utils._kernel_macro_names_memo.clear()
    after = _test_macros(utils.kernel_macro_names(build))
    monkeypatch.setattr(os, "stat", real_stat)

    assert after != before
    assert after == _cold_macros(build, extensions)
    compile_options.clear_build_snapshot_cache()


def test_a_header_a_macro_names_for_has_include_is_never_kept_on_disk(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``__has_include(NAME)``: which header it looks for is known only by
    preprocessing, so no disk entry is written. This process keeps its answer; another
    asks the compiler, and sees a header created since."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    preamble = _probe(
        tmp_path,
        '#define SCORCH_NAME "scorch_test_feature.h"\n'
        "#if __has_include(SCORCH_NAME)\n"
        "#define SCORCH_TEST_FEATURE 1\n"
        "#endif\n"
        "#define SCORCH_TEST_PROBE 1\n",
    )
    build = _build(preamble)
    compile_options.clear_build_snapshot_cache()
    assert _test_macros(utils.kernel_macro_names(build)) == ["SCORCH_TEST_PROBE"]
    assert _entries(extensions) == []

    runs: List[object] = []
    run = utils.subprocess.run

    def counted(*args: object, **kwargs: object) -> object:
        runs.append(args)
        return run(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(utils.subprocess, "run", counted)
    assert _test_macros(utils.kernel_macro_names(build)) == ["SCORCH_TEST_PROBE"]
    assert runs == []  # kept in the process
    monkeypatch.setattr(utils.subprocess, "run", run)

    (tmp_path / "scorch_test_feature.h").write_text("\n")
    assert _new_process_macros(preamble, dict(os.environ)) == [
        "SCORCH_TEST_FEATURE",
        "SCORCH_TEST_PROBE",
    ]
    assert _entries(extensions) == []
    compile_options.clear_build_snapshot_cache()


def _package_copy(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    copy = tmp_path / "csrc"
    shutil.copytree(os.fspath(utils._NATIVE_RESOURCES), copy)
    monkeypatch.setattr(utils, "_NATIVE_RESOURCES", copy)
    monkeypatch.setattr(utils, "_packaged_header_memo", {})
    monkeypatch.setattr(utils, "_preamble_text_memo", None)
    return copy


def _rewritten_in_place(path: pathlib.Path, old: str, new: str) -> None:
    """Replace ``old`` with ``new``, of the same length, in the file itself, and give it
    back its access and modification times."""

    assert len(old) == len(new)
    before = os.stat(path)
    text = path.read_text()
    with open(path, "r+") as handle:
        handle.write(text.replace(old, new))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.stat(path)
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )


@pytest.mark.parametrize("identity_kept", (False, True), ids=("as-is", "times-kept"))
def test_a_refresh_reads_a_packaged_header_rewritten_in_place(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, identity_kept: bool
) -> None:
    """A packaged header and a preamble file rewritten in place with a macro of the
    same length, their modification times given back: after an explicit refresh the
    inventory and the preamble have the new macro. With ``identity_kept`` the files'
    identities are the ones read first (a file system whose times did not move), so
    only the refresh can tell."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    package = _package_copy(tmp_path, monkeypatch)
    header, preamble_file = package / "workspace_pool.h", package / "kernel_abi.h"
    header.write_text(header.read_text() + "#define SCORCH_TEST_AAAA 1\n")
    preamble_file.write_text(
        preamble_file.read_text() + "#define SCORCH_TEST_PRE_AAAA 1\n"
    )
    compile_options.clear_build_snapshot_cache()
    build = utils._resolve_compile_options(None).build
    assert "SCORCH_TEST_AAAA" in utils.kernel_macro_names(build, ("workspace_pool.h",))
    assert "SCORCH_TEST_PRE_AAAA" in utils.jit_preamble_text()

    if identity_kept:
        header_identity = utils._packaged_header_identity
        kept_header = {name: header_identity(name) for name in ("workspace_pool.h",)}
        kept_preamble = utils.jit_preamble_file_identity()
        monkeypatch.setattr(
            utils, "_packaged_header_identity", lambda name: kept_header[name]
        )
        monkeypatch.setattr(utils, "jit_preamble_file_identity", lambda: kept_preamble)
    _rewritten_in_place(header, "SCORCH_TEST_AAAA", "SCORCH_TEST_BBBB")
    _rewritten_in_place(preamble_file, "SCORCH_TEST_PRE_AAAA", "SCORCH_TEST_PRE_BBBB")
    compile_options.clear_build_snapshot_cache()

    names = utils.kernel_macro_names(build, ("workspace_pool.h",))
    assert "SCORCH_TEST_BBBB" in names and "SCORCH_TEST_AAAA" not in names
    preamble = utils.jit_preamble_text()
    assert "SCORCH_TEST_PRE_BBBB" in preamble and "SCORCH_TEST_PRE_AAAA" not in preamble
    compile_options.clear_build_snapshot_cache()


def test_a_refresh_asks_the_compiler_again_and_another_process_does_not(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing changed, an explicit refresh asks the compiler again; another
    process uses the disk entry without asking it."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    (tmp_path / "probe.h").write_text("#define SCORCH_TEST_UNCHANGED 1\n")
    preamble = f'#include "{tmp_path / "probe.h"}"\n'
    build = _build(preamble)
    compile_options.clear_build_snapshot_cache()
    first = utils.kernel_macro_names(build)

    runs: List[object] = []
    run = utils.subprocess.run

    def counted(*args: object, **kwargs: object) -> object:
        runs.append(args)
        return run(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(utils.subprocess, "run", counted)
    compile_options.clear_build_snapshot_cache()
    assert utils.kernel_macro_names(build) == first
    assert len(runs) == 1
    assert utils.kernel_macro_names(build) == first  # kept in the process
    assert len(runs) == 1
    monkeypatch.setattr(utils.subprocess, "run", run)

    probe = (
        "import dataclasses, subprocess, sys\n"
        "from scorch._core import utils\n"
        "def no_compiler(*args, **kwargs):\n"
        "    raise AssertionError('the compiler was asked again')\n"
        "build = dataclasses.replace(utils._resolve_compile_options(None).build, "
        "preamble_source=sys.argv[1])\n"
        "utils.subprocess.run = no_compiler\n"
        "print(sorted(n for n in utils.kernel_macro_names(build) "
        "if n.startswith('SCORCH_TEST_')))\n"
    )
    shown = subprocess.run(
        [sys.executable, "-c", probe, preamble],
        env=dict(os.environ, PYTHONPATH=_SOURCE_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert shown.stdout.strip() == "['SCORCH_TEST_UNCHANGED']"
    compile_options.clear_build_snapshot_cache()


@pytest.mark.parametrize(
    "listing, paths",
    (
        ("kernel.o: kernel.cpp /a/b.h \\\n  /c/d.h\n", ["/a/b.h", "/c/d.h"]),
        ("kernel.o: kernel.cpp /a/probe$$file.h\n", ["/a/probe$file.h"]),
        ("kernel.o: kernel.cpp /a/with\\ space.h\n", ["/a/with space.h"]),
        ("kernel.o: kernel.cpp /a/hash\\#name.h\n", ["/a/hash#name.h"]),
        # A space after doubled backslashes ends the name; after an odd run it is part
        # of the name, after half the backslashes.
        ("kernel.o: kernel.cpp /a/x\\\\ /b.h\n", ["/a/x\\", "/b.h"]),
        ("kernel.o: kernel.cpp /a/x\\\\\\ y.h\n", ["/a/x\\ y.h"]),
        ("kernel.o: kernel.cpp /a/back\\slash.h\n", ["/a/back\\slash.h"]),
        ("kernel.o: \\\n kernel.cpp \\\n /a/b.h\n", ["/a/b.h"]),
    ),
)
def test_a_dependency_list_is_read_as_make_writes_it(
    listing: str, paths: List[str]
) -> None:
    assert utils._dependency_paths(listing, "kernel.cpp") == paths


def _search(tmp_path: pathlib.Path) -> tuple:
    first, second, frameworks = (tmp_path / name for name in ("first", "second", "fw"))
    for directory in (first, second, frameworks):
        directory.mkdir()
    return [], [str(first), str(second), str(frameworks)], [str(frameworks)]


def _states(dependencies: List[str], text: str, search: tuple) -> dict:
    states = utils._preprocessor_file_states(dependencies, text, search)
    assert states is not None
    assert utils._recorded_state_holds(states)
    return states


def _looked_at(states: dict) -> Dict[str, bool]:
    return {path: present for path, present in states["looked_up"]}


def test_the_search_directories_left_out_are_read_from_either_compiler() -> None:
    """GCC and Clang name each search directory they leave out because it does not
    exist, in the same words, among the other lines ``-v`` prints."""

    output = (
        'ignoring nonexistent directory "/opt/a b/include"\n'
        'ignoring nonexistent directory "/usr/local/include"\r\n'
        'ignoring duplicate directory "/usr/include"\n'
        "#include <...> search starts here:\n"
        " /usr/include\n"
        "End of search list.\n"
        'ignoring nonexistent directory "relative/include"\n'
    )
    assert utils._absent_search_directories(output) == [
        "/opt/a b/include",
        "/usr/local/include",
        "relative/include",
    ]


def test_a_search_directory_left_out_is_watched_until_it_exists(
    tmp_path: pathlib.Path,
) -> None:
    """A search directory the compiler left out joins the search once it exists, so
    the entry no longer holds then, whatever it holds; one named by a relative path
    cannot be checked, and no entry is written."""

    search = _search(tmp_path)
    absent = tmp_path / "later"
    text = "#include <z.h>\n"
    recorded = utils._preprocessor_file_states(
        [], text, search, frozenset(), [str(absent)]
    )
    assert recorded is not None
    assert recorded["absent_directories"] == [str(absent)]
    assert utils._recorded_state_holds(recorded)
    (tmp_path / "unrelated").mkdir()
    absent.write_text("")  # a file: the compiler still passes it over
    assert utils._recorded_state_holds(recorded)
    absent.unlink()
    absent.mkdir()
    assert not utils._recorded_state_holds(recorded)
    absent.rmdir()
    os.symlink(tmp_path / "first", absent)  # a link to a directory is one
    assert not utils._recorded_state_holds(recorded)
    assert (
        utils._preprocessor_file_states([], text, search, frozenset(), ["relative"])
        is None
    )


def test_a_header_created_in_any_search_directory_changes_the_recorded_state(
    tmp_path: pathlib.Path,
) -> None:
    """``__has_include(<x.h>)``, absent everywhere: a header created in the last search
    directory, or in a framework's headers, changes the state the entry records."""

    search = _search(tmp_path)
    text = "#if __has_include(<x.h>) || __has_include(<Kit/y.h>)\n#endif\n"
    recorded = _states([], text, search)
    assert str(tmp_path / "second" / "x.h") in _looked_at(recorded)
    (tmp_path / "second" / "x.h").write_text("\n")
    assert not utils._recorded_state_holds(recorded)

    recorded = _states([], text, search)
    headers = tmp_path / "fw" / "Kit.framework" / "Headers"
    headers.mkdir(parents=True)
    (headers / "y.h").write_text("\n")
    assert not utils._recorded_state_holds(recorded)


def test_a_header_that_would_hide_an_included_one_changes_the_recorded_state(
    tmp_path: pathlib.Path,
) -> None:
    """``#include <z.h>`` found in the second search directory: a ``z.h`` created in the
    first one would be read in its place. The path itself is recorded, not its
    directory."""

    search = _search(tmp_path)
    found = tmp_path / "second" / "z.h"
    found.write_text("\n")
    recorded = _states([str(found)], "#include <z.h>\n", search)
    assert _looked_at(recorded) == {str(tmp_path / "first" / "z.h"): False}
    (tmp_path / "first" / "z.h").write_text("\n")
    assert not utils._recorded_state_holds(recorded)


def test_a_directory_or_a_dangling_link_holds_no_header(tmp_path: pathlib.Path) -> None:
    """A lookup passes over a directory of the header's name and a symbolic link to
    nothing; a link to a file is a header there."""

    (tmp_path / "directory.h").mkdir()
    os.symlink(tmp_path / "nowhere.h", tmp_path / "dangling.h")
    (tmp_path / "file.h").write_text("\n")
    os.symlink(tmp_path / "file.h", tmp_path / "link.h")
    assert not utils._resolves_to_header(str(tmp_path / "directory.h"))
    assert not utils._resolves_to_header(str(tmp_path / "dangling.h"))
    assert not utils._resolves_to_header(str(tmp_path / "absent.h"))
    assert utils._resolves_to_header(str(tmp_path / "link.h"))


def test_include_next_looks_after_the_directory_of_the_including_file(
    tmp_path: pathlib.Path,
) -> None:
    """``#include_next <z.h>`` in ``first/z.h``, found in the third directory: the
    second directory's ``z.h`` would be found first if it appeared. Stopping at the
    including file, the first path that holds a header, missed it."""

    search = _search(tmp_path)
    third = tmp_path / "third"
    third.mkdir()
    search = ([], search[1][:2] + [str(third)], [])
    including = tmp_path / "first" / "z.h"
    including.write_text("#include_next <z.h>\n")
    (third / "z.h").write_text("\n")
    recorded = _states([str(including), str(third / "z.h")], "#include <z.h>\n", search)
    assert _looked_at(recorded) == {str(tmp_path / "second" / "z.h"): False}
    (tmp_path / "second" / "z.h").write_text("\n")
    assert not utils._recorded_state_holds(recorded)


def test_an_include_a_macro_names_watches_the_earlier_paths_of_each_file_read(
    tmp_path: pathlib.Path,
) -> None:
    """``#include WHICH``: the header found is one of the files read; for each, under
    the name a search directory holds it by, the paths before it are recorded."""

    search = _search(tmp_path)
    found = tmp_path / "second" / "sub" / "w.h"
    found.parent.mkdir()
    found.write_text("\n")
    including = tmp_path / "probe.h"
    including.write_text("#define WHICH <sub/w.h>\n#include WHICH\n")
    recorded = _states([str(including), str(found)], "", search)
    looked_at = _looked_at(recorded)
    assert looked_at[str(tmp_path / "first" / "sub" / "w.h")] is False
    assert looked_at[str(tmp_path / "sub" / "w.h")] is False  # beside probe.h


@pytest.mark.parametrize(
    "text",
    (
        "#if __has_include(NAME)\n#endif\n",
        "#define HAS(x) __has_include(x)\n#if HAS(NAME)\n#endif\n",
        "#define HAS __has_include\n#if HAS(NAME)\n#endif\n",
        "#define CALL(f, h) f(h)\n#if CALL(__has_include, <x.h>)\n#endif\n",
        "#define H(x) __has_include(<x.h>)\n#if H(w)\n#endif\n",
        "#define W <x.h>\n#define HAS(h) __has_include(h)\n#if HAS(<W>)\n#endif\n",
        '#if __has_embed("data.bin")\n#endif\n',
        '#embed "data.bin"\n',
    ),
    ids=(
        "a macro names it",
        "a macro names it through a wrapper",
        "a macro names it through an alias",
        "the operator passed as an argument",
        "a parameter inside an angle-bracket name",
        "a macro inside an angle-bracket name a wrapper reads",
        "__has_embed",
        "#embed",
    ),
)
def test_a_lookup_only_preprocessing_can_tell_writes_no_disk_entry(
    tmp_path: pathlib.Path, text: str
) -> None:
    assert utils._preprocessor_file_states([], text, _search(tmp_path)) is None


@pytest.mark.parametrize(
    "text",
    (
        "#ifndef __has_include\n#  define __has_include(x) 0\n#endif\n",
        "#if defined(__has_include) && defined __has_include_next\n#endif\n",
        "#ifdef __has_embed\n#endif\n#if defined(__has_embed)\n#endif\n",
        '#pragma push_macro("__has_include")\n',
        "// uses __has_include(SOME_MACRO) where it can\n/* __has_include(X) */\n",
        "/* an example in a comment:\n#if __has_include(SOME_MACRO)\n#endif\n */\n",
        "int not_a_directive; # if __has_include(SOME_MACRO)\n",
    ),
)
def test_uses_that_look_for_a_known_header_or_none_keep_a_disk_entry(
    tmp_path: pathlib.Path, text: str
) -> None:
    assert utils._preprocessor_file_states([], text, _search(tmp_path)) is not None


@pytest.mark.parametrize(
    "text",
    (
        'static const char* s = "/*";\n#if __has_include(<x.h>) // */\n#endif\n',
        "char c = '\"'; /* \" */ int n = 1'000;\n#if __has_include(<x.h>)\n#endif\n",
        "/* a comment */ # /* and another */ include <x.h>\n",
        "/* a comment\n   ends here */ #include <x.h>\n",
        "#inc\\\nlude <x.h>\n",
        "%:include <x.h>\n",
        "#/* a comment\n that spans lines */include <x.h>\n",
        "#include /* a comment\n that spans lines */ <x.h>\n",
        "#\vinclude <x.h>\n",
        "\ufeff#include <x.h>\n",
        "#if 1\r#include <x.h>\r#endif\r",
        'const char* s = R"x(" /*)x";\n#if __has_include(<x.h>)\n#endif\n// */\n',
        "#define Q(x) x'/*'\n#if __has_include(<x.h>)\n#endif\n/* */\n",
        "#error don't /*\n#if __has_include(<x.h>)\n#endif\n/* */\n",
        "#if 1'0 /*\n*/ && __has_include(<x.h>)\n#endif\n",
    ),
    ids=(
        "comment opener in a string",
        "quotes in literals and a digit separator",
        "comments around the directive",
        "a directive after a comment's last line",
        "a line splice in the directive's name",
        "the digraph %: introduces it",
        "a comment that spans lines after #",
        "a comment that spans lines before the header name",
        "a vertical tab after #",
        "a byte order mark before the first line",
        "carriage returns end the lines",
        "a raw string literal holding a quote and a comment opener",
        "a character literal after an identifier",
        "an apostrophe its line ends",
        "a condition that goes on after a comment that spans lines",
    ),
)
def test_a_lookup_is_seen_however_comments_literals_and_splices_surround_it(
    tmp_path: pathlib.Path, text: str
) -> None:
    search = _search(tmp_path)
    recorded = _states([], utils._spliced(text), search)
    assert str(tmp_path / "first" / "x.h") in _looked_at(recorded)


def test_the_search_directories_are_read_from_the_compilers_report() -> None:
    report = (
        "clang version 21\n"
        '#include "..." search starts here:\n'
        " /quoted\n"
        "#include <...> search starts here:\n"
        " /usr/include\n"
        " /Library/Frameworks (framework directory)\n"
        "End of search list.\n"
    )
    assert utils._include_search_directories(report) == (
        ["/quoted"],
        ["/usr/include", "/Library/Frameworks"],
        ["/Library/Frameworks"],
    )


def test_macros_that_reach_has_include_are_followed(tmp_path: pathlib.Path) -> None:
    """glibc's ``__glibc_has_include(header)`` is ``__has_include (header)``; a macro
    may pass its parameter to such a macro in turn, or be another name for the
    operator; a backslash-newline may stand anywhere. Each use with a header name looks
    for it, whatever file it is in."""

    search = _search(tmp_path)
    definitions = utils._spliced(
        "#if defined __has_include\n"
        "# define __glibc_has_include(header)\t__has_include (header)\n"
        "#else\n"
        "# define __glibc_has_include(header)\t0\n"
        "#endif\n"
        "#define SCORCH_HAS(name) __glibc_has_include (name)\n"
        "#define SCORCH_ALIAS __has_\\\ninclude\n"
        "#define SCORCH_SECOND(a, b) SCORCH_HAS(b)\n"
    )
    uses = utils._spliced(
        "#if __glibc_has_include (<w.h>) || SCORCH_HAS(<v.h>)\n"
        '#elif SCORCH_ALIAS\\\n("u.h") || SCORCH_SECOND(1, "t.h")\n'
        "#endif\n"
    )
    found = utils._looked_up_headers([("/d/defs.h", definitions), ("/u/uses.h", uses)])
    assert found == [
        ("w.h", False, "/u/uses.h", False),
        ("v.h", False, "/u/uses.h", False),
        ("u.h", True, "/u/uses.h", False),
        ("t.h", True, "/u/uses.h", False),
    ]

    recorded = _states([], definitions + uses, search)
    (tmp_path / "second" / "v.h").write_text("\n")
    assert not utils._recorded_state_holds(recorded)


def test_a_quoted_name_in_a_definition_is_looked_for_beside_every_file(
    tmp_path: pathlib.Path,
) -> None:
    """``#define HAS_X __has_include("x.h")`` looks beside the file ``HAS_X`` is used
    in, which is not known: every file's directory is watched."""

    texts = [
        ("/d/defs.h", '#define HAS_X __has_include("x.h")\n'),
        ("/u/uses.h", "#if HAS_X\n#endif\n"),
    ]
    found = utils._looked_up_headers(texts)
    assert found == [
        ("x.h", True, "/d/defs.h", False),
        ("x.h", True, "/u/uses.h", False),
    ]


# The names a listing below defines, whole: ``xπ`` is not ``x``, ``a$b`` is not ``a``,
# ``Fπ(q)`` is ``Fπ``, and a universal character name is the character it stands for.
_WHOLE_NAMES = {"π", "xπ", "πy", "Fπ", "a$b", "été"}


@pytest.mark.parametrize(
    "listing",
    (
        "#define \u03c0 1\n#define x\u03c0 2\n#define \u03c0y 3\n#define F\u03c0(q) q\n"
        "#define a$b 4\n#define \u00e9t\u00e9\n",
        "#define \\U000003C0 1\n#define x\\u03c0 2\n#define \\u03C0y 3\n"
        "#define F\\U000003c0(q) q\n#define a$b 4\n#define \\u00e9t\\u00E9\n",
        "#define \\u{3C0} 1\n#define x\\N{GREEK SMALL LETTER PI} 2\n#define \\u{3c0}y 3\n"
        "#define F\\u{3C0}(q) q\n#define a$b 4\n"
        "#define \\N{LATIN SMALL LETTER E WITH ACUTE}t\\u00e9\n",
    ),
    ids=("UTF-8", "universal character names", "C++23 escapes"),
)
def test_a_listing_s_macro_names_are_read_whole(listing: str) -> None:
    """Clang prints a macro's name in UTF-8; a name may also be printed with universal
    character names, which name the same identifier. Each is read whole, and no part
    of one is listed as a name of its own."""

    assert utils._listed_macro_names(listing) == _WHOLE_NAMES


def test_the_compiler_lists_unicode_and_dollar_names_whole(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernel's own compiler, given the names spelled in UTF-8 and as universal
    character names: the inventory gains each whole name and nothing else."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    plain = _build("#define SCORCH_TEST_PLAIN 1\n")
    named = _build(
        "#define SCORCH_TEST_PLAIN 1\n"
        "#define \u03c0 1\n#define x\\u03C0 2\n#define \\U000003C0y 3\n"
        "#define F\u03c0(q) q\n#define a$b 4\n#define \\u00e9t\u00e9\n"
    )
    compile_options.clear_build_snapshot_cache()
    assert utils.kernel_macro_names(named) - utils.kernel_macro_names(plain) == (
        _WHOLE_NAMES
    )
    compile_options.clear_build_snapshot_cache()


# A token paste forms ``__has_include`` (or a macro that reaches it) only while a macro
# is replaced, so no text spells the name the condition uses: (definitions, the
# condition, flags). Each looks for ``scorch_test_feature.h``.
_PASTED_LOOKUPS: Dict[str, Tuple[str, str, Tuple[str, ...]]] = {
    "a parameter completes the name": (
        "#define FEATURE(x) __has_ ## x\n",
        'FEATURE(include)("scorch_test_feature.h")',
        (),
    ),
    "an object-like macro pastes the name": (
        "#define HAS __has_ ## include\n",
        'HAS("scorch_test_feature.h")',
        (),
    ),
    "a paste forms an alias of the operator": (
        "#define SCORCH_HI __has_include\n#define CAT(a, b) a ## b\n",
        'CAT(SCORCH_, HI)("scorch_test_feature.h")',
        (),
    ),
    "a macro forwards its parameters to a paste": (
        "#define CAT(a, b) a ## b\n#define XCAT(a, b) CAT(a, b)\n",
        'XCAT(__has_, include)("scorch_test_feature.h")',
        (),
    ),
    "a macro names the pasting macro without arguments": (
        "#define FEATURE(x) __has_ ## x\n#define CHECK FEATURE\n",
        'CHECK(include)("scorch_test_feature.h")',
        (),
    ),
    "a paste forms a macro whose paste forms the name": (
        "#define FEATURE(x) __has_ ## x\n#define CAT(a, b) a ## b\n",
        'CAT(FEAT, URE)(include)("scorch_test_feature.h")',
        (),
    ),
    "a comment stands between the operands": (
        "#define FEATURE(x) __has_ /* the\n operator */ ## x\n",
        'FEATURE(include)("scorch_test_feature.h")',
        (),
    ),
    "the command line defines the pasting macro": (
        "",
        'FEATURE(include)("scorch_test_feature.h")',
        ("-DFEATURE(x)=__has_##x",),
    ),
    "the command line defines an alias of the operator": (
        "",
        'SCORCH_HAS("scorch_test_feature.h")',
        ("-DSCORCH_HAS=__has_include",),
    ),
}


@pytest.mark.parametrize("case", sorted(_PASTED_LOOKUPS))
def test_a_lookup_a_paste_forms_sees_a_header_installed_later(
    case: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The inventory is asked before the header is installed; after, another process
    finds what a probe with no disk entry finds."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    definitions, condition, flags = _PASTED_LOOKUPS[case]
    preamble = _probe(
        tmp_path,
        f"{definitions}#if {condition}\n#define SCORCH_TEST_FEATURE 1\n#endif\n"
        "#define SCORCH_TEST_PROBE 1\n",
    )
    monkeypatch.setattr(
        utils, "_KERNEL_COMPILE_FLAGS", utils._KERNEL_COMPILE_FLAGS + flags
    )
    build = _build(preamble)
    compile_options.clear_build_snapshot_cache()
    assert _test_macros(utils.kernel_macro_names(build)) == ["SCORCH_TEST_PROBE"]

    (tmp_path / "scorch_test_feature.h").write_text("\n")
    in_new_process = _new_process_macros(preamble, dict(os.environ), flags=flags)
    cold = _cold_macros(build, extensions)
    assert cold == ["SCORCH_TEST_FEATURE", "SCORCH_TEST_PROBE"]
    assert in_new_process == cold
    compile_options.clear_build_snapshot_cache()


# A paste that forms ``__has_include``, in directives spelled as the preprocessor reads
# them: the text of the header the preamble includes, which defines SCORCH_TEST_FEATURE
# when ``scorch_test_feature.h`` exists. The test undefines the pasting macro after its
# use, so the compiler's listing, which spells every definition plainly, does not hold
# it.
_FEATURE = '"scorch_test_feature.h"'
_SPELLED_PASTES: Dict[str, str] = {
    "the digraph %:%: pastes": (
        "#define FEATURE(x) __has_ %:%: x\n#if FEATURE(include)(F)\n"
        "#define SCORCH_TEST_FEATURE 1\n#endif\n"
    ),
    "the digraph %: introduces the directives": (
        "%:define FEATURE(x) __has_ ## x\n%:if FEATURE(include)(F)\n"
        "%:define SCORCH_TEST_FEATURE 1\n%:endif\n"
    ),
    "a comment between # and if": (
        "#define FEATURE(x) __has_ ## x\n#/**/if FEATURE(include)(F)\n"
        "#define SCORCH_TEST_FEATURE 1\n#endif\n"
    ),
    "a comment between define and the macro": (
        "#define/**/FEATURE(x) __has_ ## x\n#if FEATURE(include)(F)\n"
        "#define SCORCH_TEST_FEATURE 1\n#endif\n"
    ),
    "a comment that spans lines after #": (
        "#/*\n*/define FEATURE(x) __has_ ## x\n#/*\n*/if FEATURE(include)(F)\n"
        "#define SCORCH_TEST_FEATURE 1\n#endif\n"
    ),
    "a form feed after #": (
        "#\fdefine FEATURE(x) __has_ ## x\n#\fif FEATURE(include)(F)\n"
        "#define SCORCH_TEST_FEATURE 1\n#endif\n"
    ),
    "a no-break space after #": (
        "#\u00a0define FEATURE(x) __has_ ## x\n#\u00a0if FEATURE(include)(F)\n"
        "#define SCORCH_TEST_FEATURE 1\n#endif\n"
    ),
    "line splices in the directives' names": (
        "#def\\\nine FEATURE(x) __has_ ## x\n#i\\\nf FEATURE(include)(F)\n"
        "#define SCORCH_TEST_FEATURE 1\n#endif\n"
    ),
    "a condition after a comment's last line": (
        "#define FEATURE(x) __has_ ## x\n/* a comment\n ending here */ "
        "#if FEATURE(include)(F)\n#define SCORCH_TEST_FEATURE 1\n#endif\n"
    ),
    "a paste after a comment that spans lines": (
        "#define FEATURE(x) __has_ /* a comment\n that spans lines */ %:%: x\n"
        "#if FEATURE(include)(F)\n#define SCORCH_TEST_FEATURE 1\n#endif\n"
    ),
}


@pytest.mark.parametrize("case", sorted(_SPELLED_PASTES))
def test_a_lookup_a_paste_forms_in_any_spelling_sees_a_header_installed_later(
    case: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The inventory is asked before the header is installed; after, another process
    finds what a probe with no disk entry finds."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    text = _SPELLED_PASTES[case].replace("(F)", f"({_FEATURE})")
    preamble = _probe(tmp_path, text + "#undef FEATURE\n#define SCORCH_TEST_PROBE 1\n")
    build = _build(preamble)
    if "\u00a0" in text:
        _skip_unless_no_break_space_is_white_space(build)
    compile_options.clear_build_snapshot_cache()
    assert _test_macros(utils.kernel_macro_names(build)) == ["SCORCH_TEST_PROBE"]

    (tmp_path / "scorch_test_feature.h").write_text("\n")
    in_new_process = _new_process_macros(preamble, dict(os.environ))
    cold = _cold_macros(build, extensions)
    assert cold == ["SCORCH_TEST_FEATURE", "SCORCH_TEST_PROBE"]
    assert in_new_process == cold
    compile_options.clear_build_snapshot_cache()


@pytest.mark.parametrize(
    "text",
    (
        "#define FEATURE(x) __has_ ## x\n#if FEATURE(include)(<x.h>)\n#endif\n",
        "#define F(x) __has_ ## x\n#define G(x) F(x)\n#if G(include_next)(<x.h>)\n#endif\n",
        "#define E(x) __has_ ## x\n#if E(embed)(<x.bin>)\n#endif\n",
        "#define V(...) __VA_OPT__(__has_) ## include\n#if V(1)(<x.h>)\n#endif\n",
        "#define \\u03c0(x) __has_ ## x\n#if π(include)(<x.h>)\n#endif\n",
        "#define xπ __has_include\n#if x\\u03c0(<x.h>)\n#endif\n",
        "#define ℘x __has_include\n#if ℘x(<x.h>)\n#endif\n",
        "#define x℘ __has_include\n#if x\\u2118(<x.h>)\n#endif\n",
        "#if 0\n#define 1x __has_include\n#endif\n#if __has_include(<x.h>)\n#endif\n",
        "#define F(x) __has_ %:%: x\n#if F(include)(<x.h>)\n#endif\n",
        "%:define F(x) __has_ ## x\n%:if F(include)(<x.h>)\n%:endif\n",
        "#define F(x) __has_ ## x\n# /* c */ if F(include)(<x.h>)\n#endif\n",
        "#define F(x) __has_ ## x\n#/*\n*/elif F(include)(<x.h>)\n#endif\n",
        "#define/**/F(x) __has_ ## x\n#if F(include)(<x.h>)\n#endif\n",
        "#define F(x) __has_ ## x\n#\fif F(include)(<x.h>)\n#endif\n",
        "#define F(x) __has_ ## x\n#\u3000if F(include)(<x.h>)\n#endif\n",
        "#define F(x) __has_include(x)\n#if F(<x.h>) /* a comment\n that spans */"
        " || F(NAME)\n#endif\n",
    ),
    ids=(
        "a parameter completes the name",
        "through another macro",
        "__has_embed",
        "__VA_OPT__ as an operand",
        "a macro named with a universal character name",
        "an alias named with a character outside ASCII",
        "an alias that begins with a character that is not a letter",
        "an alias with such a character after its first",
        "a definition whose macro's name is not read",
        "the digraph %:%: pastes",
        "the digraph %: introduces",
        "comments around the directive's name",
        "a comment that spans lines after #",
        "a comment between define and the macro",
        "a form feed after #",
        "an ideographic space after #",
        "a condition goes on after a comment that spans lines",
    ),
)
def test_a_lookup_a_paste_may_form_writes_no_disk_entry(
    tmp_path: pathlib.Path, text: str
) -> None:
    assert utils._preprocessor_file_states([], text, _search(tmp_path)) is None


@pytest.mark.parametrize(
    "text",
    (
        # glibc's sys/cdefs.h and features.h.
        "#define __CONCAT(x,y)\tx ## y\n"
        "#define __GLIBC_USE(F)\t__GLIBC_USE_ ## F\n"
        "#if __GLIBC_USE (IEC_60559_BFP_EXT_C2X)\n#endif\n",
        # Clang's stdint.h.
        "#define __stdint_join3(a,b,c) a ## b ## c\n"
        "#define  __INTN_MAX(n)  __stdint_join3( INT, n, _MAX)\n"
        "#define INTPTR_MAX __INTN_MAX(__INTPTR_WIDTH__)\n"
        "#if INTPTR_MAX > 0 && INT64_C(1) > 0\n#endif\n"
        "#define INT64_C(v) (v ## LL)\n",
        # A paste no condition replaces.
        "#define CAT(a, b) a ## b\nint CAT(__has_, include);\n",
        # A paste with known arguments that form another name.
        "#define CAT(a, b) a ## b\n#if CAT(INT, 8_MAX) > 0\n#endif\n",
    ),
    ids=("glibc", "Clang's stdint.h", "outside any condition", "known arguments"),
)
def test_pastes_that_cannot_form_a_lookup_keep_a_disk_entry(
    tmp_path: pathlib.Path, text: str
) -> None:
    assert utils._preprocessor_file_states([], text, _search(tmp_path)) is not None


def test_the_listing_s_definitions_are_followed(tmp_path: pathlib.Path) -> None:
    """A macro the command line defines is in no file read; the compiler's listing
    has it."""

    search = _search(tmp_path)
    uses = '#if SCORCH_HAS("x.h")\n#endif\n'
    alias = "#define SCORCH_HAS __has_include\n"
    assert _looked_at(_states([], uses, search)) == {}
    recorded = utils._preprocessor_file_states([], uses, search, listing=alias)
    assert recorded is not None
    assert str(tmp_path / "first" / "x.h") in _looked_at(recorded)
    pasting = "#define SCORCH_FEATURE(x) __has_ ## x\n"
    pasted_use = '#if SCORCH_FEATURE(include)("x.h")\n#endif\n'
    assert _states([], pasted_use, search) is not None
    assert (
        utils._preprocessor_file_states([], pasted_use, search, listing=pasting) is None
    )


@pytest.mark.parametrize("headers", ((), ("workspace_pool.h",)))
def test_a_kernel_s_translation_unit_keeps_its_disk_entry(
    headers: Tuple[str, ...], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system headers a kernel includes paste in conditions (Clang's stdint.h,
    glibc's features.h) without forming a lookup: the inventory stays on disk."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    compile_options.clear_build_snapshot_cache()
    utils.kernel_macro_names(utils._resolve_compile_options(None).build, headers)
    assert len(_entries(extensions)) == 1
    compile_options.clear_build_snapshot_cache()


_RUN = subprocess.run


def _after_each_probe(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[int], None], times: int
) -> List[object]:
    """Run ``change`` with the probe's count right after each of the first ``times``
    macro probes returns, before the inventory records what the probe read, until
    ``subprocess.run`` is ``_RUN`` again. Returns the probes' commands as they run."""

    run = _RUN
    probes: List[object] = []

    def changing(command: List[str], *args: object, **kwargs: object) -> object:
        completed = run(command, *args, **kwargs)  # type: ignore[call-overload]
        if "-dM" in command:
            probes.append(command)
            if len(probes) <= times:
                change(len(probes))
        return completed

    monkeypatch.setattr(utils.subprocess, "run", changing)
    return probes


def _replaced(path: pathlib.Path, text: str) -> None:
    """Replace ``path`` with a new file holding ``text``, by a rename over it."""

    replacement = path.with_name(path.name + ".new")
    replacement.write_text(text)
    os.replace(replacement, path)


@pytest.mark.parametrize(
    "seeded, times",
    ((False, 1), (True, 1), (False, 99)),
    ids=("no disk entry before", "a stale disk entry before", "after every probe"),
)
def test_a_header_replaced_while_it_is_probed_is_never_kept_with_old_macros(
    seeded: bool,
    times: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A header the preamble includes by name is replaced right after the compiler
    read it (``times`` probes in a row). The macros kept on disk, if any, are those of
    the header that is there: another process finds what a probe finds."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    header = tmp_path / "probe.h"
    header.write_text("#define SCORCH_TEST_FIRST 1\n")
    preamble = f'#include "{header}"\n'
    build = _build(preamble)
    compile_options.clear_build_snapshot_cache()
    if seeded:
        assert _test_macros(utils.kernel_macro_names(build)) == ["SCORCH_TEST_FIRST"]
        _replaced(header, "#define SCORCH_TEST_SECOND 1\n")
        utils._kernel_macro_names_memo.clear()  # as another process
    contents = ["#define SCORCH_TEST_THIRD 1\n", "#define SCORCH_TEST_FOURTH 1\n"]
    probes = _after_each_probe(
        monkeypatch, lambda count: _replaced(header, contents[count % 2]), times
    )
    utils.kernel_macro_names(build)
    monkeypatch.setattr(utils.subprocess, "run", _RUN)
    assert probes
    if times > len(probes):  # every probe saw a change: nothing is kept on disk
        assert _entries(extensions) == []

    in_new_process = _new_process_macros(preamble, dict(os.environ))
    assert in_new_process == _cold_macros(build, extensions)
    compile_options.clear_build_snapshot_cache()


def test_a_header_created_while_has_include_is_probed_is_seen(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The header ``__has_include`` looks for is created right after the compiler
    looked: the disk entry, if any, holds the macros a probe finds with it."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    preamble = _probe(
        tmp_path,
        '#if __has_include("scorch_test_feature.h")\n'
        "#define SCORCH_TEST_FEATURE 1\n"
        "#endif\n"
        "#define SCORCH_TEST_PROBE 1\n",
    )
    build = _build(preamble)
    compile_options.clear_build_snapshot_cache()
    _after_each_probe(
        monkeypatch,
        lambda count: (tmp_path / "scorch_test_feature.h").write_text("\n"),
        1,
    )
    utils.kernel_macro_names(build)
    monkeypatch.setattr(utils.subprocess, "run", _RUN)

    in_new_process = _new_process_macros(preamble, dict(os.environ))
    cold = _cold_macros(build, extensions)
    assert cold == ["SCORCH_TEST_FEATURE", "SCORCH_TEST_PROBE"]
    assert in_new_process == cold
    compile_options.clear_build_snapshot_cache()


def test_the_compiler_is_asked_again_only_when_nothing_was_observed_before(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing changing: a first inventory asks the compiler twice (the files it
    reads are known only after it ran) and reads the files once, since the compiler
    printed the same, and keeps a disk entry; one asked again after a change, or for
    another text in the same process or in another, asks it once, since the files are
    those the stale entry, this process or the newest entry watched."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    header = tmp_path / "probe.h"
    header.write_text("#define SCORCH_TEST_FIRST 1\n")
    preamble = f'#include "{header}"\n'
    monkeypatch.setattr(utils, "_kernel_macro_watched", {})
    compile_options.clear_build_snapshot_cache()
    probes = _after_each_probe(monkeypatch, lambda count: None, 0)
    analyses: List[object] = []
    analyse = utils._preprocessor_file_states

    def counted(*args: object, **kwargs: object) -> object:
        analyses.append(args)
        return analyse(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(utils, "_preprocessor_file_states", counted)

    utils.kernel_macro_names(_build(preamble))
    assert len(probes) == 2 and len(analyses) == 1
    assert len(_entries(extensions)) == 1

    _replaced(header, "#define SCORCH_TEST_SECOND 1\n")
    utils._kernel_macro_names_memo.clear()  # as another process
    assert _test_macros(utils.kernel_macro_names(_build(preamble))) == [
        "SCORCH_TEST_SECOND"
    ]
    assert len(probes) == 3

    utils.kernel_macro_names(_build(preamble + "#define SCORCH_TEST_OTHER 1\n"))
    assert len(probes) == 4 and len(_entries(extensions)) == 2

    monkeypatch.setattr(utils, "_kernel_macro_watched", {})  # as another process
    utils._kernel_macro_names_memo.clear()
    utils.kernel_macro_names(_build(preamble + "#define SCORCH_TEST_THIRD 1\n"))
    assert len(probes) == 5 and len(_entries(extensions)) == 3
    compile_options.clear_build_snapshot_cache()


def _during_each_probe(
    monkeypatch: pytest.MonkeyPatch,
    start: Callable[[], None],
    end: Callable[[], None],
) -> List[object]:
    """Run ``start`` right before the compiler starts each macro probe and ``end``
    right after it exits, until ``subprocess.run`` is ``_RUN`` again. Returns the
    probes' commands as they run."""

    run = _RUN
    probes: List[object] = []

    def around(command: List[str], *args: object, **kwargs: object) -> object:
        if "-dM" not in command:
            return run(command, *args, **kwargs)  # type: ignore[call-overload]
        probes.append(command)
        start()
        try:
            return run(command, *args, **kwargs)  # type: ignore[call-overload]
        finally:
            end()

    monkeypatch.setattr(utils.subprocess, "run", around)
    return probes


def _feature_appears_and_goes(directory: pathlib.Path):
    """The header ``__has_include`` looks for is there only while the compiler runs."""

    preamble = _probe(
        directory,
        '#if __has_include("scorch_test_feature.h")\n'
        "#define SCORCH_TEST_FEATURE 1\n"
        "#endif\n"
        "#define SCORCH_TEST_PROBE 1\n",
    )
    header = directory / "scorch_test_feature.h"
    return preamble, (lambda: header.write_text("\n")), header.unlink, ()


def _feature_goes_and_comes_back(directory: pathlib.Path):
    """The header ``__has_include`` looks for is moved away while the compiler runs,
    and back after: the same file, at the same path, before and after."""

    preamble, _, _, _ = _feature_appears_and_goes(directory)
    header = directory / "scorch_test_feature.h"
    header.write_text("\n")
    aside = directory / "aside.h"
    return (
        preamble,
        lambda: os.rename(header, aside),
        lambda: os.rename(aside, header),
        (),
    )


def _earlier_header_appears_and_goes(directory: pathlib.Path):
    """A header the search finds before the one it found otherwise is there only while
    the compiler runs: the compiler reads it, and it is gone when the state is
    recorded."""

    first, second = _two_search_directories(directory)
    (second / "z.h").write_text("#define SCORCH_TEST_SECOND 1\n")
    header = first / "z.h"
    return (
        "#include <z.h>\n",
        lambda: header.write_text("#define SCORCH_TEST_FIRST 1\n"),
        header.unlink,
        (str(first), str(second)),
    )


def _pointed(link: pathlib.Path, target: pathlib.Path) -> None:
    """Point the symbolic link ``link`` at the directory ``target``, replacing it in
    one rename."""

    swap = link.with_name(link.name + ".new")
    swap.symlink_to(target, target_is_directory=True)
    os.replace(swap, link)


def _directory_link_switched_for_has_include(directory: pathlib.Path):
    """``__has_include`` looks for a header through a symbolic link to a directory
    that holds it; only while the compiler runs, the link points at a directory that
    does not."""

    for version in ("present", "absent"):
        (directory / version / "nested").mkdir(parents=True)
    (directory / "present" / "nested" / "optional.h").write_text("\n")
    (directory / "links").mkdir()
    link = directory / "links" / "active"
    _pointed(link, directory / "present")
    preamble = _probe(
        directory,
        f'#if __has_include("{link / "nested" / "optional.h"}")\n'
        "#define SCORCH_TEST_FEATURE 1\n"
        "#endif\n"
        "#define SCORCH_TEST_PROBE 1\n",
    )
    return (
        preamble,
        lambda: _pointed(link, directory / "absent"),
        lambda: _pointed(link, directory / "present"),
        (),
    )


def _directory_link_switched_for_include(directory: pathlib.Path):
    """A header is included through a symbolic link to a directory; only while the
    compiler runs, the link points at another directory, whose header of that name
    defines another macro."""

    for version, macro in (("stable", "STABLE"), ("other", "OTHER")):
        (directory / version).mkdir()
        (directory / version / "option.h").write_text(
            f"#define SCORCH_TEST_{macro} 1\n"
        )
    link = directory / "current"
    _pointed(link, directory / "stable")
    return (
        f'#include "{link / "option.h"}"\n',
        lambda: _pointed(link, directory / "other"),
        lambda: _pointed(link, directory / "stable"),
        (),
    )


def _header_link_switched_for_has_include(directory: pathlib.Path):
    """``__has_include`` looks for a symbolic link to a header; only while the
    compiler runs, the link names a file that does not exist."""

    (directory / "present.h").write_text("\n")
    link = directory / "optional.h"
    link.symlink_to(directory / "present.h")

    def pointed(target: str) -> None:
        swap = directory / "optional.h.new"
        swap.symlink_to(directory / target)
        os.replace(swap, link)

    preamble = _probe(
        directory,
        f'#if __has_include("{link}")\n'
        "#define SCORCH_TEST_FEATURE 1\n"
        "#endif\n"
        "#define SCORCH_TEST_PROBE 1\n",
    )
    return preamble, lambda: pointed("absent.h"), lambda: pointed("present.h"), ()


_CHANGES_WHILE_PROBED = {
    "a header __has_include finds appears and goes": _feature_appears_and_goes,
    "a header __has_include finds goes and comes back": _feature_goes_and_comes_back,
    "a header earlier in the search appears and goes": (
        _earlier_header_appears_and_goes
    ),
    "a directory link __has_include follows is switched and back": (
        _directory_link_switched_for_has_include
    ),
    "a directory link an include follows is switched and back": (
        _directory_link_switched_for_include
    ),
    "a header link __has_include follows is switched and back": (
        _header_link_switched_for_has_include
    ),
}


@pytest.mark.parametrize("change", sorted(_CHANGES_WHILE_PROBED))
@pytest.mark.parametrize(
    "seeded", (False, True), ids=("no disk entry before", "another entry before")
)
def test_a_header_that_changes_and_changes_back_while_probed_is_never_kept(
    change: str,
    seeded: bool,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A header is in one state before and after each probe and in the other while
    the compiler runs. Whatever the inventory keeps on disk, another process finds
    what a probe finds with the header as it is."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    monkeypatch.setattr(utils, "_kernel_macro_watched", {})
    preamble, start, end, directories = _CHANGES_WHILE_PROBED[change](tmp_path)
    _searching(monkeypatch, directories)
    build = _build(preamble)
    compile_options.clear_build_snapshot_cache()
    if seeded:
        # Another text's entry, whose paths are those this one watches: its lookup
        # observes them before the probe runs, and asks the compiler once.
        utils.kernel_macro_names(_build(preamble + "#define SCORCH_TEST_OTHER 1\n"))
        assert len(_entries(extensions)) == 1
        monkeypatch.setattr(utils, "_kernel_macro_watched", {})  # as another process
        utils._kernel_macro_names_memo.clear()
    probes = _during_each_probe(monkeypatch, start, end)
    utils.kernel_macro_names(build)
    monkeypatch.setattr(utils.subprocess, "run", _RUN)
    assert probes

    in_new_process = _new_process_macros(preamble, dict(os.environ), directories)
    assert in_new_process == _cold_macros(build, extensions)
    compile_options.clear_build_snapshot_cache()


def test_a_file_read_that_is_gone_after_the_probe_is_a_change() -> None:
    """The compiler found every file it read: one gone when the state is recorded
    went while it ran, whatever was observed before."""

    files = {
        "read": [["/nowhere/z.h", None]],
        "looked_up": [],
        "absent_directories": [],
    }
    assert not utils._unchanged_during_probe(files, {"/nowhere/z.h": None})


def test_times_too_recent_for_a_change_to_show_are_observed_again(
    tmp_path: pathlib.Path,
) -> None:
    """A change made in the same step of the file system's clock as the time observed
    leaves that time as it was: an observation counts only once the times it found
    are older than it by more than that step, after waiting when they are not."""

    second = 1_000_000_000
    taken = 1_700_000_000 * second
    observation = utils._Observation(
        taken,
        {"/d/f.h": ([1, 2, 3, taken - second, taken - second + 7], False)},
        {"/d/f.h": ("/d",), "/e/g.h": ("/e",)},
        {"/d": ("/d", [1, 1, taken - 10, taken - 10]), "/e": ("/", [1, 0, 0, 0])},
    )
    fine = utils._FINE_TIME_MARGIN_NS
    whole = utils._WHOLE_SECOND_TIME_MARGIN_NS
    assert utils._old_enough_at(observation, ["/d/f.h"]) == taken - 10 + fine
    assert utils._old_enough_at(observation, ["/e/g.h"]) == whole
    whole_seconds = observation._replace(
        directories={"/d": ("/d", [1, 1, taken - second, taken - second])}
    )
    assert utils._old_enough_at(whole_seconds, ["/d/f.h"]) == taken - second + whole
    assert utils._old_enough_at(whole_seconds, ["/d/f.h"]) > taken

    header = tmp_path / "just_written.h"
    header.write_text("\n")
    observed = utils._observe_when_old_enough([str(header)], [str(header)])
    assert observed.paths[str(header)] is not None
    assert utils._old_enough_at(observed, [str(header)]) <= observed.taken


# Threads that compile kernels at once share the inventory's state in the process: the
# answers kept, the count of refreshes, the record of the disk entries written and the
# paths the probes watched.


def _pausing_stat(
    monkeypatch: pytest.MonkeyPatch, thread: str, path: str, until: threading.Event
) -> threading.Event:
    """Make ``os.stat`` or ``os.lstat`` of ``path`` in the thread named ``thread``
    wait, the first time, until ``until`` is set. Returns the event set when it starts
    waiting."""

    paused = threading.Event()

    def pausing(real: Callable[..., os.stat_result]) -> Callable[..., os.stat_result]:
        def call(target, *args, **kwargs):  # type: ignore[no-untyped-def]
            if (
                threading.current_thread().name == thread
                and target == path
                and not paused.is_set()
            ):
                paused.set()
                assert until.wait(120)
            return real(target, *args, **kwargs)

        return call

    monkeypatch.setattr(os, "stat", pausing(os.stat))
    monkeypatch.setattr(os, "lstat", pausing(os.lstat))
    return paused


def _in_thread(
    name: str, work: Callable[[], object], results: dict
) -> threading.Thread:
    def run() -> None:
        try:
            results[name] = work()
        except BaseException as error:  # reported by the test, in the main thread
            results[name] = error

    thread = threading.Thread(target=run, name=name, daemon=True)
    thread.start()
    return thread


def test_two_threads_ask_for_inventories_at_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two first lookups of inventories that include different headers. The first
    pauses while it observes the paths the process's probes watched, until the second
    has finished, which watched new paths: the first went on through the set the
    second changed, and raised ``RuntimeError: dictionary changed size during
    iteration``. Each now gives its own macros."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    for name in ("first", "second"):
        (tmp_path / f"{name}.h").write_text(f"#define SCORCH_TEST_{name.upper()} 1\n")
    marker = str(tmp_path / "watched-before.h")
    monkeypatch.setattr(utils, "_kernel_macro_watched", {marker: None})
    compile_options.clear_build_snapshot_cache()
    second_done = threading.Event()
    paused = _pausing_stat(monkeypatch, "first", marker, second_done)
    results: dict = {}

    def lookup(name: str) -> List[str]:
        build = _build(f'#include "{tmp_path / name}.h"\n')
        return _test_macros(utils.kernel_macro_names(build))

    first = _in_thread("first", lambda: lookup("first"), results)
    assert paused.wait(120)
    second = _in_thread("second", lambda: lookup("second"), results)
    second.join(120)
    second_done.set()
    first.join(120)
    assert results == {"first": ["SCORCH_TEST_FIRST"], "second": ["SCORCH_TEST_SECOND"]}
    compile_options.clear_build_snapshot_cache()


def _vector_copy(index: str, tensor: str):
    from scorch._core.compiler.cin import ForAll, IndexVar, TensorAssign, TensorVar

    i = IndexVar(index)
    source = TensorVar(tensor, fmt="d", dtype=torch.float32)
    out = TensorVar("out", fmt="d", dtype=torch.float32)
    return ForAll(i, TensorAssign(out[i], source[i]))


def _options_with_preamble_after(text: str) -> CompileOptions:
    """The environment's options, with ``text`` after the build's preamble."""

    options = CompileOptions.from_environment()
    build = dataclasses.replace(
        options.build, preamble_source=options.build.preamble_source + text
    )
    return dataclasses.replace(options, build=build)


@pytest.mark.usefixtures("fresh_kernel_caches")
def test_two_overlapping_cold_compilations_return_their_results(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two vector copies compiled at once, through the public entry, with build options
    whose preambles include different headers: the first pauses while its inventory
    observes the paths the process's probes watched, until the second call has
    compiled and returned. Both return their operands."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    values = {
        "first": torch.tensor([1.0, -2.0, 3.5]),
        "second": torch.tensor([4.0, 0.25, -6.0, 8.0]),
    }
    options = {}
    for name in values:
        header = tmp_path / f"{name}.h"
        header.write_text(f"#define SCORCH_TEST_{name.upper()} 1\n")
        options[name] = _options_with_preamble_after(f'#include "{header}"\n')
    marker = str(tmp_path / "watched-before.h")
    monkeypatch.setattr(utils, "_kernel_macro_watched", {marker: None})
    second_done = threading.Event()
    paused = _pausing_stat(monkeypatch, "first", marker, second_done)
    results: dict = {}

    def copy(name: str) -> torch.Tensor:
        return lower_and_exec_cin(
            _vector_copy("i", f"x_{name}"),
            [len(values[name])],
            STensor.from_torch(values[name]),
            _compile_options=options[name],
        ).to_torch(layout=torch.strided)

    first = _in_thread("first", lambda: copy("first"), results)
    assert paused.wait(120)
    second = _in_thread("second", lambda: copy("second"), results)
    second.join(300)
    returned_while_the_first_waited = "second" in results and first.is_alive()
    second_done.set()
    first.join(300)
    assert returned_while_the_first_waited
    for name, expected in values.items():
        assert isinstance(results[name], torch.Tensor), results[name]
        assert torch.equal(results[name], expected)
    compile_options.clear_build_snapshot_cache()


def test_a_refresh_made_during_a_lookup_is_not_undone_by_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit refresh made while a probe runs (by another thread): the lookup
    gives what its probe found, but keeps it neither in the process nor, for a lookup
    begun after the refresh, on disk. The next lookup asks the compiler again."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    (tmp_path / "probe.h").write_text("#define SCORCH_TEST_REFRESHED 1\n")
    build = _build(f'#include "{tmp_path / "probe.h"}"\n')
    compile_options.clear_build_snapshot_cache()
    _after_each_probe(
        monkeypatch, lambda count: compile_options.clear_build_snapshot_cache(), 1
    )
    assert _test_macros(utils.kernel_macro_names(build)) == ["SCORCH_TEST_REFRESHED"]
    probes = _after_each_probe(monkeypatch, lambda count: None, 0)
    assert _test_macros(utils.kernel_macro_names(build)) == ["SCORCH_TEST_REFRESHED"]
    assert probes  # asked again: neither the process nor the disk entry served it
    compile_options.clear_build_snapshot_cache()


def test_a_refresh_made_while_a_packaged_header_is_read_is_not_undone_by_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit refresh made while a packaged header's text is read: the text read
    is not kept, so the next use reads the file again."""

    monkeypatch.setattr(utils, "_packaged_header_memo", {})
    read = utils.native_resource_text
    reads: List[str] = []

    def refreshing(filename: str) -> str:
        reads.append(filename)
        text = read(filename)
        if len(reads) == 1:
            utils.clear_packaged_text_memo()
        return text

    monkeypatch.setattr(utils, "native_resource_text", refreshing)
    first = utils.packaged_header_text("workspace_pool.h")
    assert utils.packaged_header_text("workspace_pool.h") == first
    assert reads == ["workspace_pool.h", "workspace_pool.h"]
    assert utils.packaged_header_text("workspace_pool.h") == first
    assert len(reads) == 2  # kept the second time


def test_threads_that_ask_for_one_inventory_ask_the_compiler_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second thread that asks for an inventory while the first asks the compiler
    for it waits, and takes the first's answer, instead of asking the compiler too."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    (tmp_path / "probe.h").write_text("#define SCORCH_TEST_ONCE 1\n")
    build = _build(f'#include "{tmp_path / "probe.h"}"\n')
    compile_options.clear_build_snapshot_cache()
    by_thread: Dict[str, int] = {}
    second_waits = threading.Event()

    def counting(command: List[str], *args: object, **kwargs: object) -> object:
        if "-dM" in command:
            name = threading.current_thread().name
            by_thread[name] = by_thread.get(name, 0) + 1
            if name == "first" and by_thread[name] == 1:
                assert second_waits.wait(120)
        return _RUN(command, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(utils.subprocess, "run", counting)
    results: dict = {}
    first = _in_thread(
        "first", lambda: _test_macros(utils.kernel_macro_names(build)), results
    )
    while "first" not in by_thread:
        assert first.is_alive()
        first.join(0.01)
    second = _in_thread(
        "second", lambda: _test_macros(utils.kernel_macro_names(build)), results
    )
    # The second waits for the first's lookup (its caller count is two), or, as the
    # inventory once did, asks the compiler itself.
    while not second_waits.is_set():
        lookups = list(getattr(utils, "_kernel_macro_lookups", {}).values())
        if "second" in by_thread or any(lookup.callers == 2 for lookup in lookups):
            second_waits.set()
        second.join(0.01)
    first.join(120)
    second.join(120)
    assert results == {"first": ["SCORCH_TEST_ONCE"], "second": ["SCORCH_TEST_ONCE"]}
    assert "second" not in by_thread
    compile_options.clear_build_snapshot_cache()


# The probe of a kernel's macros compiles as the kernel's build does: the same compiler
# spelling, environment, flags and translation unit's name, in a directory laid out as
# the build's.


@pytest.mark.usefixtures("fresh_kernel_caches")
@pytest.mark.parametrize("name", ("main.cpp", "exports.map"))
def test_a_preamble_that_looks_beside_the_translation_unit_sees_what_the_build_sees(
    name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preamble that defines the loop index's name when ``__has_include`` finds a
    file the build writes beside the translation unit (``exports.map`` only where the
    link names it): the inventory lists the macro exactly when the build defines it,
    so the vector copy's index is given another name, and the copy returns its
    operand."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    options = _options_with_preamble_after(
        f'#if __has_include("{name}")\n#define i 0\n#endif\n'
    )
    compile_options.clear_build_snapshot_cache()
    value = torch.tensor([1.0, -2.0, 3.5])
    result = lower_and_exec_cin(
        _vector_copy("i", "x"),
        [3],
        STensor.from_torch(value),
        _compile_options=options,
    ).to_torch(layout=torch.strided)
    assert torch.equal(result, value)
    # The build directory keeps the files the build wrote.
    written = any(extensions.rglob(name))
    assert ("i" in utils.kernel_macro_names(options.build)) == written
    compile_options.clear_build_snapshot_cache()


def _compiler_runs(monkeypatch: pytest.MonkeyPatch) -> List[Dict[str, object]]:
    """Record each run of the compiler on a kernel's translation unit (a macro probe
    or a kernel's compile) as it starts: its command, directory, environment and the
    files in its directory and the one above."""

    runs: List[Dict[str, object]] = []

    def recording(command: List[str], *args: object, **kwargs: object) -> object:
        if "main.cpp" in command or "kernel.cpp" in command:
            directory = str(kwargs["cwd"])
            runs.append(
                {
                    "command": list(command),
                    "directory": directory,
                    "environment": dict(kwargs["env"]),  # type: ignore[call-overload]
                    "files": sorted(os.listdir(directory)),
                    "above": sorted(os.listdir(os.path.dirname(directory))),
                }
            )
        return _RUN(command, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(utils.subprocess, "run", recording)
    return runs


@pytest.mark.usefixtures("fresh_kernel_caches")
@pytest.mark.parametrize("spelling", ("absolute", "bare"))
def test_the_probe_runs_the_compiler_as_the_build_does(
    spelling: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cold vector copy, with ``CXX`` naming the compiler the environment finds by
    its absolute path, or by a bare name found on ``PATH``: the macro probe and the
    kernel's compile run the same program, spelled the same way, with the same flags
    but those that pick the output, on the same translation unit's name, in a
    directory of the same name holding the same files, below a directory holding the
    same files, under the same environment and the same ``PATH``, whose first
    directory is a launcher directory in the same place exactly when the compiler is
    spelled bare. The probe's dependency list is written elsewhere."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    compiler = utils._resolve_compile_options(None).build.cxx_compiler_path
    if spelling == "absolute":
        monkeypatch.setenv("CXX", compiler)
    else:
        programs = tmp_path / "programs"
        programs.mkdir()
        os.symlink(compiler, programs / os.path.basename(compiler))
        monkeypatch.setenv("CXX", os.path.basename(compiler))
        monkeypatch.setenv(
            "PATH", str(programs) + os.pathsep + os.environ.get("PATH", os.defpath)
        )
    compile_options.clear_build_snapshot_cache()
    options = _options_with_preamble_after("#define SCORCH_TEST_LAYOUT 1\n")
    assert os.path.isabs(options.build.cxx_compiler) == (spelling == "absolute")
    runs = _compiler_runs(monkeypatch)
    value = torch.tensor([4.0, 0.5])
    result = lower_and_exec_cin(
        _vector_copy("i", "x"),
        [2],
        STensor.from_torch(value),
        _compile_options=options,
    ).to_torch(layout=torch.strided)
    monkeypatch.setattr(utils.subprocess, "run", _RUN)
    assert torch.equal(result, value)

    probe = next(run for run in runs if "-dM" in run["command"])  # type: ignore
    build = next(run for run in runs if "-c" in run["command"])  # type: ignore
    probe_command = probe["command"]
    build_command = build["command"]
    assert isinstance(probe_command, list) and isinstance(build_command, list)
    shared = len(build_command) - 4
    assert build_command[shared:] == ["-c", "main.cpp", "-o", "main.o"]
    assert probe_command[:shared] == build_command[:shared]
    assert probe_command[shared : shared + 3] == ["-dM", "-E", "main.cpp"]
    dependency_list = probe_command[probe_command.index("-MF") + 1]
    assert not str(dependency_list).startswith(str(probe["directory"]) + os.sep)

    for run in (probe, build):
        assert os.path.basename(str(run["directory"])) == ".scorch-staging-build"
    assert probe["files"] == build["files"]
    assert probe["above"] == build["above"]

    def search_path(run: Dict[str, object]) -> Tuple[List[str], Dict[str, str]]:
        """The run's ``PATH``, each directory in its build directory named from
        there, and the rest of its environment."""

        environment = dict(run["environment"])  # type: ignore[call-overload]
        build_directory = os.path.dirname(str(run["directory"]))
        directories = [
            (
                os.path.relpath(entry, build_directory)
                if entry.startswith(build_directory + os.sep)
                else entry
            )
            for entry in environment.pop("PATH").split(os.pathsep)
        ]
        return directories, environment

    probe_path, probe_environment = search_path(probe)
    build_path, build_environment = search_path(build)
    assert probe_path == build_path
    assert probe_environment == build_environment
    launchers = [path for path in build_path if path.startswith(".scorch-toolchain")]
    assert launchers == (build_path[:1] if spelling == "bare" else [])
    compile_options.clear_build_snapshot_cache()


def test_a_lookup_beside_the_translation_unit_keeps_the_disk_entry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The files beside the translation unit are those the build writes, in the probe
    as in the build: a lookup of one is answered as the build answers it and is not
    watched, and another process finds the same macros from the disk entry."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    preamble = (
        '#if __has_include("main.cpp")\n#define SCORCH_TEST_MAIN 1\n#endif\n'
        '#if __has_include("absent_beside.h")\n#define SCORCH_TEST_ABSENT 1\n#endif\n'
        "#define SCORCH_TEST_PROBE 1\n"
    )
    build = _build(preamble)
    compile_options.clear_build_snapshot_cache()
    names = _test_macros(utils.kernel_macro_names(build))
    assert names == ["SCORCH_TEST_MAIN", "SCORCH_TEST_PROBE"]
    entries = _entries(extensions)
    assert len(entries) == 1
    with open(entries[0]) as handle:
        recorded = json.load(handle)["files"]
    assert not any("scorch-kernel-macros" in path for path in _watched(recorded))
    assert _new_process_macros(preamble, dict(os.environ)) == names
    compile_options.clear_build_snapshot_cache()


def _watched(files: dict) -> List[str]:
    return utils._watched_paths(files)


def test_a_lookup_above_the_translation_unit_writes_no_disk_entry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Above the directory the translation unit is compiled in, the build directory
    holds what earlier builds of the kernel left, which the probe's does not: a lookup
    there gives the process its answer and writes no disk entry."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    build = _build(
        '#if __has_include("../.scorch-build.lock")\n#define SCORCH_TEST_LOCK 1\n'
        "#endif\n"
    )
    compile_options.clear_build_snapshot_cache()
    assert _test_macros(utils.kernel_macro_names(build)) == ["SCORCH_TEST_LOCK"]
    assert _entries(extensions) == []
    compile_options.clear_build_snapshot_cache()


@pytest.mark.parametrize(
    "name, holds",
    (
        ("main.cpp", True),
        ("./main.cpp", True),
        ("absent.h", False),
        ("missing/../main.cpp", False),
        ("main.cpp/../main.cpp", False),
        ("main.cpp/", False),
        (".", False),
        ("../main.cpp", None),
        ("./../.scorch-build.lock", None),
    ),
)
def test_a_path_beside_the_translation_unit_is_followed_as_the_system_does(
    name: str, holds: object
) -> None:
    """The directory the probe compiles in holds the files the build writes there and
    nothing else: a path that starts there is followed one component at a time, and a
    component that names nothing, or follows a file, ends the lookup, whatever
    follows it. One that leaves the directory is not answered."""

    staging = "/probe/build/.scorch-staging-build"
    layout = utils._ProbeLayout(
        f"{staging}/main.cpp",
        "/probe",
        frozenset((f"{staging}/main.cpp", f"{staging}/exports.map")),
    )
    assert layout.holds(f"{staging}/{name}") == holds
    assert layout.holds("/elsewhere/main.cpp") is None


# A scalar reduction, sum over i and j of A[i, j] * B[j, i], in a process of its own,
# with the build's preamble followed by ``sys.argv[1]`` and the directories
# ``sys.argv[2]`` searched first; with ``sys.argv[3] == "inventory"`` it only asks for
# the inventory.
_SUM_IN_A_NEW_PROCESS = """\
import dataclasses, json, sys
import torch
from scorch import STensor
from scorch._core import utils
from scorch._core.compiler.cin import ForAll, IndexVar, Operation, TensorAssign, TensorVar
from scorch._core.compiler.compile_options import CompileOptions
from scorch._core.ops import lower_and_exec_cin

utils._KERNEL_COMPILE_FLAGS += tuple("-I" + d for d in json.loads(sys.argv[2]))
options = CompileOptions.from_environment()
build = dataclasses.replace(
    options.build, preamble_source=options.build.preamble_source + sys.argv[1]
)
if sys.argv[3] == "inventory":
    print("i" in utils.kernel_macro_names(build))
    sys.exit(0)
i, j = IndexVar("i"), IndexVar("j")
a = TensorVar("A", fmt="dd", dtype=torch.float32)
b = TensorVar("B", fmt="dd", dtype=torch.float32)
out = TensorVar("out", fmt="", dtype=torch.float32)
program = ForAll(i, ForAll(j, TensorAssign(out[()], a[i, j] * b[j, i], op=Operation.ADD)))
values = torch.tensor([[1.0, 2.0], [4.0, 8.0]])
result = lower_and_exec_cin(
    program,
    [],
    STensor.from_torch(torch.ones_like(values)),
    STensor.from_torch(values),
    _compile_options=dataclasses.replace(options, build=build),
)
print(result.to_torch(layout=torch.strided).item())
"""


def test_a_reduction_after_an_earlier_header_is_installed_uses_its_macro(
    tmp_path: pathlib.Path,
) -> None:
    """The inventory is asked in one process; then a header the search finds first,
    past a directory the translation unit's directory lacks, is installed, and it
    defines the loop index's name. A reduction in another process gives the
    reference sum, 15, as it does with no disk entry."""

    first, second = _two_search_directories(tmp_path)
    for searched in (first, second):
        (searched / "missing").mkdir()
    (second / "main.cpp").write_text("#define SCORCH_TEST_SECOND 1\n")
    environment = dict(
        os.environ,
        PYTHONPATH=_SOURCE_ROOT,
        TORCH_EXTENSIONS_DIR=str(tmp_path / "extensions"),
    )

    def run(mode: str, extensions: str = "extensions") -> str:
        shown = subprocess.run(
            [
                sys.executable,
                "-c",
                _SUM_IN_A_NEW_PROCESS,
                '\n#include "missing/../main.cpp"\n',
                json.dumps([str(first), str(second)]),
                mode,
            ],
            env=dict(environment, TORCH_EXTENSIONS_DIR=str(tmp_path / extensions)),
            capture_output=True,
            text=True,
            check=True,
        )
        return shown.stdout.strip()

    assert run("inventory") == "False"
    (first / "main.cpp").write_text("#define i A0_size\n")
    assert run("sum") == "15.0"
    assert run("sum", "cold extensions") == "15.0"


# An alias of ``__has_include`` whose name begins with U+2118 SCRIPT CAPITAL P, which
# Clang accepts at the start of an identifier, and which is not a letter or a digit.
_SCRIPT_P_ALIAS = "\u2118x"


def test_a_lookup_through_an_alias_named_outside_ascii_sees_a_header_installed_later(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The inventory is asked before the header is installed; after, another process
    finds what a probe with no disk entry finds."""

    extensions = tmp_path / "extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    preamble = _probe(
        tmp_path,
        f"#define {_SCRIPT_P_ALIAS} __has_include\n"
        f"#if {_SCRIPT_P_ALIAS}({_FEATURE})\n"
        "#define SCORCH_TEST_FEATURE 1\n#endif\n"
        f"#undef {_SCRIPT_P_ALIAS}\n#define SCORCH_TEST_PROBE 1\n",
    )
    build = _build(preamble)
    compile_options.clear_build_snapshot_cache()
    assert _test_macros(utils.kernel_macro_names(build)) == ["SCORCH_TEST_PROBE"]

    (tmp_path / "scorch_test_feature.h").write_text("\n")
    in_new_process = _new_process_macros(preamble, dict(os.environ))
    cold = _cold_macros(build, extensions)
    assert cold == ["SCORCH_TEST_FEATURE", "SCORCH_TEST_PROBE"]
    assert in_new_process == cold
    compile_options.clear_build_snapshot_cache()


@pytest.mark.usefixtures("fresh_kernel_caches")
def test_a_vector_copy_after_a_header_an_alias_outside_ascii_finds_is_installed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preamble that defines the loop index's name, ``i``, when a header the alias
    looks for is there: the inventory is asked before it is installed, and a vector
    copy after, with the inventory read as another process reads it, returns its
    operand."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    option = tmp_path / "option.h"
    options = _options_with_preamble_after(
        f"#define {_SCRIPT_P_ALIAS} __has_include\n"
        f'#if {_SCRIPT_P_ALIAS}("{option}")\n#define i 0\n#endif\n'
        f"#undef {_SCRIPT_P_ALIAS}\n"
    )
    assert "i" not in utils.kernel_macro_names(options.build)
    option.write_text("\n")
    utils._kernel_macro_names_memo.clear()  # as another process
    monkeypatch.setattr(utils, "_kernel_macro_watched", {})
    value = torch.tensor([1.0, -2.0, 3.5])
    result = lower_and_exec_cin(
        _vector_copy("i", "x"),
        [3],
        STensor.from_torch(value),
        _compile_options=options,
    ).to_torch(layout=torch.strided)
    assert torch.equal(result, value)
    compile_options.clear_build_snapshot_cache()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the system has no fork")
def test_a_child_forked_during_a_lookup_asks_for_the_inventory_itself(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thread is in the middle of a lookup, holding the lock that lookups of the
    same inventory take in turn, when the process forks. The child, which has no such
    thread, asks for the same inventory and gets it instead of waiting for that
    lookup; the parent's thread gets it too."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    build = _build("#define SCORCH_TEST_FORK 1\n")
    compile_options.clear_build_snapshot_cache()
    parent = os.getpid()
    started, released = threading.Event(), threading.Event()
    lookup = utils._kernel_macro_names_of

    def pausing(*args: object, **kwargs: object) -> object:
        if os.getpid() == parent:
            started.set()
            assert released.wait(120)
        return lookup(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(utils, "_kernel_macro_names_of", pausing)
    results: dict = {}
    first = _in_thread(
        "first", lambda: _test_macros(utils.kernel_macro_names(build)), results
    )
    assert started.wait(120)
    reader, writer = os.pipe()
    child = os.fork()
    if child == 0:  # the child reports through the pipe and exits at once
        answer = "no answer"
        try:
            os.close(reader)

            def expired(signal_number: int, frame: object) -> None:
                raise TimeoutError("the lookup waited 20 s")

            signal.signal(signal.SIGALRM, expired)
            signal.alarm(20)
            answer = " ".join(_test_macros(utils.kernel_macro_names(build)))
        except BaseException as error:
            answer = repr(error)
        finally:
            os.write(writer, answer.encode())
            os._exit(0)
    os.close(writer)
    released.set()
    first.join(120)
    with os.fdopen(reader) as pipe:
        answer = pipe.read()
    os.waitpid(child, 0)
    assert results == {"first": ["SCORCH_TEST_FORK"]}
    assert answer == "SCORCH_TEST_FORK"
    compile_options.clear_build_snapshot_cache()


def test_clang_looks_in_the_frameworks_nested_in_each_including_framework() -> None:
    """``<Inner/option.h>`` from a framework's header, or from any file a framework's
    header includes, is looked for in the frameworks nested in that framework (the
    first ``.framework`` of the file's path): among their headers, then their private
    headers. A name with no ``/``, or a file in no framework, adds no path."""

    outer = "/sdk/Outer.framework"
    contexts = [f"{outer}/Headers/top.h", "/elsewhere/mid.h", None]
    assert utils._subframework_candidates("Inner/sub/option.h", contexts) == [
        f"{outer}/Frameworks/Inner.framework/Headers/sub/option.h",
        f"{outer}/Frameworks/Inner.framework/PrivateHeaders/sub/option.h",
    ]
    assert utils._subframework_candidates("option.h", contexts) == []
    assert (
        utils._subframework_candidates("Inner/option.h", ["/a/b.frameworks/x.h"]) == []
    )
    assert utils._names_in_search_directories(
        f"{outer}/Frameworks/Inner.framework/Headers/option.h", ([], [], [])
    ) == ["Inner/option.h"]


@pytest.mark.parametrize("components", (20, 1050))
def test_a_path_of_any_length_is_resolved_for_the_snapshot(
    components: int, tmp_path: pathlib.Path
) -> None:
    """A header path with many ``./`` components, which a system whose limit on a
    path's length is high enough lets a lookup use (Linux's is 4,096 bytes), through
    a symbolic link to a directory: the directories its lookup reads an entry of are
    those of the short path, the link's and the one it ends in, and the path's own
    state is the one the system gives it."""

    (tmp_path / "present" / "nested").mkdir(parents=True)
    (tmp_path / "present" / "nested" / "optional.h").write_text("\n")
    (tmp_path / "links").mkdir()
    (tmp_path / "links" / "active").symlink_to(
        tmp_path / "present", target_is_directory=True
    )
    middle = "./" * components
    for name, ends_in in (("optional.h", "nested"), ("absent.h", "nested")):
        path = f"{tmp_path}/links/active/{middle}nested/{middle}{name}"
        directories = utils._lookup_directories(path, {})
        assert directories == (
            str(tmp_path / "links"),
            str(tmp_path / "present" / ends_in),
        )
        observed = utils._observe([path])
        assert (observed.paths[path] is not None) == os.path.exists(path)
