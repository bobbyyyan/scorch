"""How a kernel library holds the C++ runtime (compile_options.KernelCxxRuntime).

On Linux the build snapshot links libstdc++ and libgcc statically into each kernel
library when the compiler driver finds both archives and a trial library links with the
kernel's recipe (``compile_options._static_cxx_runtime_links``); otherwise kernels link the
shared runtime. The verdict is kept in the process, and on disk when it was decided from
archives the driver found, with each archive's ``stat`` identity checked on every read.

The first tests drive the probe with a simulated compiler driver, so they run on every
host and decide each case exactly: an archive found or not, a trial link that succeeds or
fails, an archive removed after a verdict, an archive installed in a directory the driver
searches first. The last test runs on Linux with the real driver: it removes an archive
from what the probe looks for, refreshes the snapshot in the same process, and builds and
runs a generated kernel with the shared runtime.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, List, Optional

import pytest
import torch

from scorch import STensor

from scorch._core import utils
from scorch._core.compiler import compile_options
from scorch._core.compiler.cin import ForAll, IndexVar, Operation, TensorAssign, TensorVar
from scorch._core.compiler.cin_lowerer import CINLowerer
from scorch._core.compiler.codegen import LLIRLowerer
from scorch._core.compiler.compile_options import KernelCxxRuntime, TargetOS
from tests.test_scorch.generated_kernel_support import build_generated_kernel

# The probe's arguments; with a simulated driver they name no real program.
_ARGUMENTS = ("/simulated/c++", {"PATH": "/simulated"}, ("simulated toolchain",))


class _SimulatedDriver:
    """``subprocess.run`` as the probe calls the compiler driver.

    ``-print-file-name=<archive>`` prints the path of the archive in the first of
    ``archives`` (the directories the driver searches, in order) that has it, and
    otherwise the bare name, as a driver that finds no archive does. The trial's compile
    writes its object and succeeds; its link writes the library and succeeds, or fails
    when ``links`` is False. Every command is recorded.
    """

    def __init__(self, archives, links: bool = True) -> None:
        self.archives = [archives] if isinstance(archives, Path) else list(archives)
        self.links = links
        self.commands: List[List[str]] = []

    def __call__(
        self, command: List[str], cwd: Optional[str] = None, **kwargs: Any
    ) -> subprocess.CompletedProcess:
        self.commands.append(list(command))
        arguments = command[1:]
        if len(arguments) == 1 and arguments[0].startswith("-print-file-name="):
            name = arguments[0].split("=", 1)[1]
            found = [d / name for d in self.archives if (d / name).is_file()]
            printed = str(found[0]) if found else name
            return subprocess.CompletedProcess(command, 0, printed + "\n", "")
        output = arguments[arguments.index("-o") + 1]
        if output == "trial.so" and not self.links:
            return subprocess.CompletedProcess(command, 1, "", "the link failed")
        assert cwd is not None
        (Path(cwd) / output).write_bytes(b"")
        return subprocess.CompletedProcess(command, 0, "", "")

    def asked_for_archives(self) -> bool:
        return any(
            command[1].startswith("-print-file-name=") for command in self.commands
        )

    def tried_a_link(self) -> bool:
        return any("trial.so" in command for command in self.commands)


@pytest.fixture
def probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An empty process memo and disk memo, and a directory of archives the simulated
    driver finds (both, to start with)."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    monkeypatch.setattr(
        compile_options,
        "_static_cxx_runtime_state",
        compile_options._StaticCxxRuntimeState(),
    )
    archives = tmp_path / "archives"
    archives.mkdir()
    for name in compile_options._STATIC_CXX_RUNTIME_ARCHIVES:
        (archives / name).write_bytes(b"!<arch>\n")

    def simulate(links: bool = True, searched=None) -> _SimulatedDriver:
        driver = _SimulatedDriver(archives if searched is None else searched, links)
        monkeypatch.setattr(compile_options.subprocess, "run", driver)
        return driver

    def kept() -> List[Path]:
        directory = tmp_path / "extensions" / "scorch_toolchain"
        return sorted(directory.glob("static-cxx-runtime-*.json"))

    return archives, simulate, kept


@pytest.mark.parametrize("links", (True, False))
def test_a_verdict_from_found_archives_is_kept_and_read_back_without_a_program(
    probe, links: bool
) -> None:
    archives, simulate, kept = probe
    driver = simulate(links)
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is links
    assert driver.asked_for_archives()
    assert len(kept()) == 1

    # A later process: an empty process memo, no refresh, the same archives. It reads
    # the kept result and runs no program.
    _later_process()
    driver = simulate(not links)
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is links
    assert driver.commands == []

    # An explicit refresh asks the driver which archives it links, and they are the
    # files the result was decided from: no trial.
    compile_options.clear_build_snapshot_cache()
    driver = simulate(not links)
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is links
    assert driver.asked_for_archives() and not driver.tried_a_link()


def _later_process() -> None:
    """The probe's state in a new process: no result kept in memory, no refresh yet."""

    compile_options._static_cxx_runtime_state = compile_options._StaticCxxRuntimeState()


def test_an_archive_installed_where_the_driver_looks_first_is_seen_after_a_refresh(
    probe, tmp_path: Path
) -> None:
    """Both archives stay where the verdict found them, and a
    libstdc++.a that does not link is installed in a directory the driver searches
    first. An explicit refresh asks the driver, which now names the new archive, and
    the trial runs again: the shared runtime."""

    archives, simulate, kept = probe
    first = tmp_path / "searched_first"
    first.mkdir()
    simulate(searched=[first, archives])
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is True
    assert len(kept()) == 1

    (first / compile_options._STATIC_CXX_RUNTIME_ARCHIVES[0]).write_bytes(b"!<arch>\n")
    # Without a refresh, a new process checks the kept files by stat only: unchanged.
    _later_process()
    driver = simulate(links=False, searched=[first, archives])
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is True
    assert driver.commands == []

    compile_options.clear_build_snapshot_cache()
    driver = simulate(links=False, searched=[first, archives])
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is False
    assert driver.asked_for_archives() and driver.tried_a_link()
    # The new result is kept, and read back by a later process without a program.
    _later_process()
    driver = simulate(links=True, searched=[first, archives])
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is False
    assert driver.commands == []

    # The control: a probe with nothing kept decides the same.
    for path in kept():
        path.unlink()
    _later_process()
    driver = simulate(links=False, searched=[first, archives])
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is False
    assert driver.tried_a_link()


def test_an_absent_archive_gives_the_shared_runtime_and_keeps_nothing(probe) -> None:
    archives, simulate, kept = probe
    (archives / compile_options._STATIC_CXX_RUNTIME_ARCHIVES[-1]).unlink()
    driver = simulate()
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is False
    assert kept() == []
    # No link was tried: an archive is missing.
    assert all(
        command[1].startswith("-print-file-name=") for command in driver.commands
    )

    # Nothing kept on disk, so a later process asks the driver again, and finds the
    # archive once it is installed.
    compile_options.clear_build_snapshot_cache()
    (archives / compile_options._STATIC_CXX_RUNTIME_ARCHIVES[-1]).write_bytes(
        b"!<arch>\n"
    )
    driver = simulate()
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is True
    assert driver.asked_for_archives()


def test_an_archive_removed_in_the_process_is_seen_after_an_explicit_refresh(
    probe,
) -> None:
    archives, simulate, kept = probe
    simulate()
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is True
    (kept_verdict,) = kept()

    (archives / compile_options._STATIC_CXX_RUNTIME_ARCHIVES[0]).unlink()
    # Within the process the verdict is kept until the snapshot is refreshed, as the
    # build snapshot itself is (clear_build_snapshot_cache's contract).
    driver = simulate()
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is True
    assert driver.commands == []

    compile_options.clear_build_snapshot_cache()
    driver = simulate()
    assert compile_options._static_cxx_runtime_links(*_ARGUMENTS) is False
    # The kept verdict names an archive that is gone, so it was not reused.
    assert driver.asked_for_archives()
    assert kept() == [kept_verdict]


def _spmv_kernel_text() -> str:
    """A generated kernel's library text: a CSR matrix times a dense vector."""

    i, j = IndexVar("i"), IndexVar("j")
    a = TensorVar("A", fmt="ds", dtype=torch.float32)
    x = TensorVar("x", fmt="d", dtype=torch.float32)
    y = TensorVar("y", fmt="d", dtype=torch.float32)
    statement = ForAll(
        i, ForAll(j, TensorAssign(y[i], a[i, j] * x[j], op=Operation.ADD))
    )
    return LLIRLowerer().lower_llir(CINLowerer().lower_IndexStmt(statement))


def _needed(library: str) -> List[str]:
    """The shared libraries ``library`` names in its dynamic section (DT_NEEDED)."""

    shown = subprocess.run(
        ["readelf", "-d", library], capture_output=True, text=True, check=True
    ).stdout
    return [
        line.split("[", 1)[1].split("]", 1)[0]
        for line in shown.splitlines()
        if "(NEEDED)" in line
    ]


def test_linux_refresh_after_an_archive_is_gone_builds_and_runs_with_the_shared_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if utils._resolve_compile_options(None).build.target_os is not TargetOS.LINUX:
        pytest.skip("the static C++ runtime is chosen on Linux only")
    if shutil.which("readelf") is None:
        pytest.skip("readelf is needed to read a library's dynamic section")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    compile_options.clear_build_snapshot_cache()
    monkeypatch.setattr(
        compile_options,
        "_static_cxx_runtime_state",
        compile_options._StaticCxxRuntimeState(),
    )
    first = utils._resolve_compile_options(None).build
    if first.kernel_cxx_runtime is not KernelCxxRuntime.STATIC:
        pytest.skip("this host's driver finds no static C++ runtime to remove")

    # The driver now misses an archive: the probe asks for one no driver has, as it
    # would ask for libstdc++.a after it was uninstalled.
    monkeypatch.setattr(
        compile_options,
        "_STATIC_CXX_RUNTIME_ARCHIVES",
        compile_options._STATIC_CXX_RUNTIME_ARCHIVES + ("libscorch_test_absent.a",),
    )
    kept = utils._resolve_compile_options(None).build
    assert kept.kernel_cxx_runtime is KernelCxxRuntime.STATIC  # not refreshed yet
    compile_options.clear_build_snapshot_cache()
    refreshed = utils._resolve_compile_options(None).build
    assert refreshed.kernel_cxx_runtime is KernelCxxRuntime.SHARED

    kernel = build_generated_kernel(_spmv_kernel_text(), name="shared_runtime_spmv")
    needed = _needed(kernel.path)
    assert any(name.startswith("libstdc++.so") for name in needed), needed

    torch.manual_seed(0)
    dense = torch.rand(7, 5) * (torch.rand(7, 5) < 0.4)
    vector = torch.rand(5)
    a = STensor.from_torch(dense).to_sparse("ds")
    x = STensor.from_torch(vector)
    result = kernel.evaluate(
        [7],
        list(a.shape),
        a.index.mode_indices,
        a.values,
        list(x.shape),
        x.index.mode_indices,
        x.values,
    )
    reference = (dense.double() @ vector.double()).float()
    torch.testing.assert_close(result.storage.value, reference)

    # The control: with the archives back in what the probe asks for, a refresh links
    # the runtime statically again, and the kernel names no libstdc++.
    monkeypatch.undo()
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    compile_options.clear_build_snapshot_cache()
    assert (
        utils._resolve_compile_options(None).build.kernel_cxx_runtime
        is KernelCxxRuntime.STATIC
    )
    static = build_generated_kernel(_spmv_kernel_text(), name="static_runtime_spmv")
    assert not any(name.startswith("libstdc++.so") for name in _needed(static.path))
    compile_options.clear_build_snapshot_cache()
