"""The boundary between scorch_ops and a generated kernel library (csrc/kernel_abi.h).

A generated kernel is a shared library without torch, pybind11 or Python; scorch_ops
loads it (``csrc/generated_kernel.cpp``), validates each call, hands it pointers, makes
its result arrays and raises its failures. These tests check what crosses that boundary
against what the kernel did itself when it was a torch extension: the exception Python
sees for each kind of failure, the ownership of a buffer the kernel hands over, the
headers its translation unit includes, and the call's arguments.
"""

from __future__ import annotations

import _ctypes
import ctypes
import gc
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch.utils.cpp_extension import load_inline

import scorch
from scorch import STensor
from scorch._core import ops, utils
from tests.test_scorch.generated_kernel_support import (
    build_kernel_library,
    interface_initializer,
)

# A rank-1 dense result: result_shape[0] selects what the body does.
_RANK_ONE_INTERFACE = (
    "\nnamespace {\n"
    "const int32_t test_level_types[] = {SCORCH_KERNEL_DENSE};\n"
    "const int32_t test_level_kinds[] = {0};\n"
    "}  // namespace\n"
    "SCORCH_KERNEL_EXPORT const ScorchKernelInterface scorch_kernel_interface = "
    + interface_initializer(
        abi_version="SCORCH_KERNEL_ABI_VERSION",
        function_name='"evaluate"',
        result_dtype="SCORCH_KERNEL_FLOAT32",
        result_rank="1",
        result_level_types="test_level_types",
        result_level_kinds="test_level_kinds",
    )
    + ";\n"
    "SCORCH_KERNEL_EXPORT int32_t scorch_kernel_run(const ScorchKernelCall* call) "
    "noexcept {\n"
    "  return scorch_kernel::run<&evaluate>(call);\n"
    "}\n"
)

# Kind k throws what case k throws; 0 throws nothing.
_THROWS = {
    1: ("check", 'REFUSE("refused by the test");'),
    2: ("out_of_range", 'throw std::out_of_range("out of range by the test");'),
    3: ("invalid_argument", 'throw std::invalid_argument("invalid by the test");'),
    4: ("length_error", 'throw std::length_error("too long by the test");'),
    5: ("bad_alloc", "throw std::bad_alloc();"),
    6: ("logic_error", 'throw std::logic_error("another std::exception");'),
    7: ("not_std", "throw 7;"),
}


def _switch() -> str:
    cases = "\n".join(
        f"    case {kind}: {{ {statement} }}"
        for kind, (_, statement) in _THROWS.items()
    )
    return f"  switch (kind) {{\n{cases}\n    default: break;\n  }}\n"


_THROWING_KERNEL = (
    "#include <new>\n#include <stdexcept>\n"
    "#define REFUSE(text) scorch_native::refuse(text)\n"
    "SCORCH_KERNEL_BODY void evaluate(const ScorchKernelCall* scorch_call) {\n"
    "  const int64_t kind = scorch_result_shape(scorch_call, 1)[0];\n"
    + _switch()
    + "  scorch_array values = scorch_array_empty<float>(scorch_call, kind);\n"
    "  scorch_result_assign(scorch_call, {{}}, values);\n"
    "}\n" + _RANK_ONE_INTERFACE
)

# The same throws from a function torch's extension builder binds, as every generated
# kernel was bound before (load_inline wraps each function in torch::wrap_pybind_function).
_REFERENCE = (
    "#include <torch/extension.h>\n#include <new>\n#include <stdexcept>\n"
    "#define REFUSE(text) TORCH_CHECK(false, text)\n"
    "void raise_kind(int64_t kind) {\n" + _switch() + "}\n"
)


@pytest.fixture(scope="module")
def throwing_kernel(tmp_path_factory):
    directory = tmp_path_factory.mktemp("throwing_kernel")
    return build_kernel_library(str(directory), _THROWING_KERNEL, "throwing_kernel")


@pytest.fixture(scope="module")
def reference():
    digest = hashlib.sha256(_REFERENCE.encode()).hexdigest()[:12]
    return load_inline(
        name=f"scorch_kernel_failure_reference_{digest}",
        cpp_sources=_REFERENCE,
        functions=["raise_kind"],
        extra_cflags=["-O0"],
        verbose=False,
    )


def _first_line(error: BaseException) -> str:
    return str(error).splitlines()[0] if str(error) else ""


@pytest.mark.parametrize(
    "kind", list(_THROWS), ids=[name for name, _ in _THROWS.values()]
)
def test_a_kernel_failure_reaches_python_as_the_torch_binding_raised_it(
    throwing_kernel, reference, kind
):
    with pytest.raises(BaseException) as old:
        reference.raise_kind(kind)
    with pytest.raises(BaseException) as new:
        throwing_kernel.evaluate([kind])
    assert type(new.value) is type(old.value), (old.value, new.value)
    if _THROWS[kind][0] == "not_std":
        # pybind11 says "Caught an unknown exception!"; scorch_ops names the cause.
        assert "not a std::exception" in str(new.value)
    else:
        assert _first_line(new.value) == _first_line(old.value)


def test_a_kernel_that_fails_nothing_returns_its_result(throwing_kernel):
    result = throwing_kernel.evaluate([0])
    assert result.storage.value.numel() == 0
    assert result.storage.index.mode_indices == [[]]


def test_a_call_with_the_wrong_argument_count_is_a_type_error(throwing_kernel):
    with pytest.raises(
        TypeError, match=r"^evaluate\(\) takes 1 arguments \(2 given\)$"
    ):
        throwing_kernel.evaluate([1], [2])


_ADOPTING_KERNEL = r"""
#include <atomic>
#include <vector>
namespace {
std::atomic<int64_t> released{0};
void release_counted(void* owner) {
  delete static_cast<std::vector<float>*>(owner);
  released.fetch_add(1);
}
}  // namespace
SCORCH_KERNEL_EXPORT int64_t scorch_test_released() { return released.load(); }
// A buffer of result_shape[0] values, 1.5 each, handed over by adoption; a shape of 3
// fails after the hand-over.
SCORCH_KERNEL_BODY void evaluate(const ScorchKernelCall* scorch_call) {
  const int64_t count = scorch_result_shape(scorch_call, 1)[0];
  auto* owner = new std::vector<float>(static_cast<size_t>(count), 1.5f);
  const ScorchKernelRuntime* runtime = scorch_call->runtime;
  float* data = owner->data();
  const int64_t id = runtime->adopt(runtime->context, SCORCH_KERNEL_FLOAT32, data, count,
                                    owner, &release_counted);
  if (id < 0) throw scorch_kernel::callback_failed{};
  if (count == 3) throw std::runtime_error("failed after the hand-over");
  scorch_result_assign(scorch_call, {{}}, scorch_array{id, data, count});
}
""" + _RANK_ONE_INTERFACE


def test_an_adopted_buffer_is_released_once_when_its_result_is_freed_or_the_call_fails(
    tmp_path, monkeypatch
):
    # The library exports its release counter for this test to read, so on Linux its
    # version script names the counter beside the two symbols every kernel exports.
    script = utils._KERNEL_EXPORTS_SCRIPT
    assert script.count("scorch_kernel_run;") == 1
    monkeypatch.setattr(
        utils,
        "_KERNEL_EXPORTS_SCRIPT",
        script.replace(
            "scorch_kernel_run;", "scorch_kernel_run;\n    scorch_test_released;"
        ),
    )
    kernel = build_kernel_library(str(tmp_path), _ADOPTING_KERNEL, "adopting_kernel")
    # The same library: dlopen of one path returns the handle scorch_ops holds.
    library = ctypes.CDLL(kernel.path)
    library.scorch_test_released.restype = ctypes.c_int64
    released = library.scorch_test_released

    result = kernel.evaluate([4])
    assert torch.equal(result.storage.value, torch.full((4,), 1.5))
    assert released() == 0
    del result
    gc.collect()
    assert released() == 1

    with pytest.raises(RuntimeError, match="^failed after the hand-over$"):
        kernel.evaluate([3])
    assert released() == 2


_LOGGED_ADOPTING_KERNEL = r"""
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace {
// Each release appends one byte to the file SCORCH_TEST_RELEASE_LOG names, so the test
// counts releases without opening the library itself.
void release_logged(void* owner) {
  delete static_cast<std::vector<float>*>(owner);
  if (const char* log = std::getenv("SCORCH_TEST_RELEASE_LOG")) {
    if (std::FILE* file = std::fopen(log, "ab")) {
      std::fputc('r', file);
      std::fclose(file);
    }
  }
}
}  // namespace
SCORCH_KERNEL_BODY void evaluate(const ScorchKernelCall* scorch_call) {
  const int64_t count = scorch_result_shape(scorch_call, 1)[0];
  auto* owner = new std::vector<float>(static_cast<size_t>(count), 1.5f);
  const ScorchKernelRuntime* runtime = scorch_call->runtime;
  float* data = owner->data();
  const int64_t id = runtime->adopt(runtime->context, SCORCH_KERNEL_FLOAT32, data, count,
                                    owner, &release_logged);
  if (id < 0) throw scorch_kernel::callback_failed{};
  scorch_result_assign(scorch_call, {{}}, scorch_array{id, data, count});
}
""" + _RANK_ONE_INTERFACE


def test_an_adopted_buffer_outlives_its_kernel_object_and_is_released_once(
    tmp_path, monkeypatch
):
    """A result array adopted from a kernel's buffer is freed by a function in the
    kernel's library, so the library stays loaded after the kernel object is gone: the
    array is still readable then, and is released exactly once when it is freed."""

    log = tmp_path / "released.log"
    monkeypatch.setenv("SCORCH_TEST_RELEASE_LOG", str(log))
    kernel = build_kernel_library(
        str(tmp_path / "build"), _LOGGED_ADOPTING_KERNEL, "logged_adopting_kernel"
    )
    path = kernel.path
    result = kernel.evaluate([5])
    dropped = weakref.ref(kernel)
    del kernel
    gc.collect()
    assert dropped() is None

    assert torch.equal(result.storage.value, torch.full((5,), 1.5))
    assert not log.exists()
    del result
    gc.collect()
    assert log.read_bytes() == b"r"
    gc.collect()
    assert log.read_bytes() == b"r"
    # The library is still loaded: dlopen with RTLD_NOLOAD opens only a loaded library.
    library = ctypes.CDLL(path, mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    _ctypes.dlclose(library._handle)


def _kernel_request(monkeypatch):
    """The build request of a generated kernel (an SpGEMM with a CSR result, which no
    prebuilt kernel serves), captured before it is built."""

    captured = []

    class _Stop(Exception):
        pass

    def stop(prepared):
        captured.append(prepared.request)
        raise _Stop

    from tests.test_scorch.kernel_cache_support import empty_kernel_caches

    empty_kernel_caches(monkeypatch)
    monkeypatch.setattr(ops, "_load_validated_prepared_kernel", stop)
    a = STensor.from_torch(torch.rand(6, 5) * (torch.rand(6, 5) < 0.5), "ds")
    b = STensor.from_torch(torch.rand(5, 3) * (torch.rand(5, 3) < 0.5), "ds")
    with pytest.raises(_Stop):
        scorch.einsum("ij,jk->ik", a, b, format="ds")
    return captured[0]


def _foreign_headers(request, directory: Path, planted: str = "") -> list:
    """The headers from torch (but its <omp.h>), pybind11 or Python that the compiler
    reads for ``request``'s translation unit, with ``planted`` in front of it."""

    directory.mkdir()
    (directory / "main.cpp").write_text(planted + "\n".join(request.cpp_sources))
    torch_include = os.path.normpath(
        os.path.join(os.path.dirname(torch.__file__), "include")
    )
    # The control's planted header needs torch's include directory on the path.
    search = [f"-isystem{torch_include}"] if planted else []
    command = (
        utils._toolchain_command(request.build_options)
        + list(utils._KERNEL_COMPILE_FLAGS)
        + list(request.extra_cflags)
        + search
        + ["-M", "main.cpp"]
    )
    completed = subprocess.run(
        command,
        cwd=directory,
        env=request.build_options.build_child_environment(
            utils._prepare_compiler_toolchain(request)
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    headers = [
        os.path.normpath(path)
        for path in re.split(r"\s+", completed.stdout.replace("\\\n", " "))
        if path.endswith((".h", ".hpp")) or "/include/c++/" in path
    ]
    assert headers, completed.stdout
    # macOS: <omp.h> is the one torch ships beside its libomp, which the kernel links.
    return [
        path
        for path in headers
        if (
            path.startswith(torch_include + os.sep)
            and os.path.basename(path) != "omp.h"
        )
        or "pybind11" in path
        or os.path.basename(path) in ("Python.h", "pyconfig.h")
    ]


def test_a_kernels_translation_unit_includes_no_torch_pybind11_or_python_header(
    tmp_path, monkeypatch
):
    request = _kernel_request(monkeypatch)
    assert _foreign_headers(request, tmp_path / "kernel") == []
    # The control: one torch header in front of the same source is found.
    planted = _foreign_headers(
        request, tmp_path / "control", "#include <c10/macros/Macros.h>\n"
    )
    assert any(
        path.endswith(os.path.join("c10", "macros", "Macros.h")) for path in planted
    )


def test_two_threads_calling_kernels_get_their_own_results():
    torch.manual_seed(5)
    operands = [
        (torch.rand(40, 30) * (torch.rand(40, 30) < 0.3), torch.rand(30, 8))
        for _ in range(2)
    ]
    results: dict = {}

    def run(slot: int) -> None:
        dense, other = operands[slot]
        stored = STensor.from_torch(dense, "ds")
        products = [
            scorch.einsum("ij,jk->ik", stored, other, format="dd") for _ in range(20)
        ]
        assert all(isinstance(product, STensor) for product in products)
        results[slot] = [cast(STensor, product).to_torch(layout=torch.strided) for product in products]

    threads = [threading.Thread(target=run, args=(slot,)) for slot in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for slot, (dense, other) in enumerate(operands):
        assert len(results[slot]) == 20
        for got in results[slot]:
            torch.testing.assert_close(got, dense @ other, rtol=1e-5, atol=1e-5)


# A two-pass compressed result (an SpGEMM into CSR) counts each row in one parallel loop and fills
# it in a second, both scheduled `schedule(dynamic, scorch_chunk(...))`, which every thread of the
# team evaluates; threads that size their chunks differently take overlapping and missing rows from
# the shared counter, and the result holds repeated and garbage coordinates. The child makes the
# calling thread's ceiling differ from the one a worker would derive from its own pool:
# torch.set_num_threads(2) before `import scorch` reads as no setting in force (scorch_policy.h,
# "The caller's thread setting"), so scorch_ops passes the processor count while torch's pool, which
# a worker sees, is 2. Every thread must still use the call's ceiling.
_TEAM_CEILING_CHILD = r"""
import torch

torch.set_num_threads(2)
import scorch  # noqa: E402
import scorch_ops  # noqa: E402
from scorch import STensor  # noqa: E402

pool, ceiling = torch.get_num_threads(), scorch_ops.thread_ceiling()
if ceiling <= pool:
    print("precondition", pool, ceiling)
    raise SystemExit(0)
for n in (512, 1024):
    g = torch.Generator().manual_seed(n)
    a = torch.rand(n, n, generator=g) * (torch.rand(n, n, generator=g) < 8 / n)
    b = torch.rand(n, n, generator=g) * (torch.rand(n, n, generator=g) < 8 / n)
    want = (a.double() @ b.double()).to_sparse_csr()
    for _ in range(3):
        left = STensor.from_torch(a.to_sparse_csr())
        right = STensor.from_torch(b.to_sparse_csr())
        out = scorch.einsum("ij,jk->ik", left, right, format="ds")
        pos, crd = (x.long() for x in out.storage.index.mode_indices[1])
        assert torch.equal(pos, want.crow_indices()), f"n={n}: row positions"
        assert bool(((crd >= 0) & (crd < n)).all()), f"n={n}: a column out of range"
        rows = torch.repeat_interleave(torch.arange(n), pos[1:] - pos[:-1])
        key = rows * n + crd
        assert torch.unique(key).numel() == crd.numel(), f"n={n}: a repeated entry"
        values = out.storage.value.double()
        got = torch.sparse_csr_tensor(pos, crd, values, (n, n)).to_dense()
        torch.testing.assert_close(got, want.to_dense(), rtol=1e-5, atol=1e-6)
print("ok", pool, ceiling)
"""


def test_every_thread_of_a_kernel_team_sizes_its_chunks_alike():
    environment = dict(os.environ)
    # Either variable is a setting in force, under which every thread already agrees.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        environment.pop(name, None)
    completed = subprocess.run(
        [sys.executable, "-c", _TEAM_CEILING_CHILD],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    words = completed.stdout.split()
    if words[:1] == ["precondition"]:
        pytest.skip(f"the processors ({words[2]}) do not exceed a pool of {words[1]}")
    assert words[:2] == ["ok", "2"], completed.stdout


def test_a_kernel_library_exports_its_interface_and_entry_point_and_no_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kernel library's dynamic symbols are its interface table and its entry point.
    On Linux the build names them in a version script (utils._KERNEL_EXPORTS_SCRIPT),
    and with a static C++ runtime (KernelCxxRuntime.STATIC) the library needs neither
    libstdc++ nor libgcc_s, so it loads whichever libstdc++ the process holds."""
    from scorch._core.compiler.compile_options import KernelCxxRuntime, TargetOS

    from tests.test_scorch.kernel_cache_support import empty_kernel_caches

    if shutil.which("nm") is None:
        pytest.skip("no nm to read the library's symbols")
    empty_kernel_caches(monkeypatch)
    monkeypatch.setattr(utils, "_so_cache", {})
    loaded: list[str] = []
    load = utils._load_kernel_library

    def recording(request: Any, so_path: str) -> Any:
        loaded.append(so_path)
        return load(request, so_path)

    monkeypatch.setattr(utils, "_load_kernel_library", recording)
    a = torch.eye(8).to_sparse_csr()
    scorch.einsum(
        "ij,jk->ik", STensor.from_torch(a), STensor.from_torch(a), format="ds"
    )
    assert loaded, "the call loaded no kernel library"
    build = utils._resolve_compile_options(None).build
    for so_path in loaded:
        if build.target_os is TargetOS.DARWIN:
            listing = subprocess.run(
                ["nm", "-gU", so_path], capture_output=True, text=True, check=True
            ).stdout
            names = {
                line.split()[-1].removeprefix("_") for line in listing.splitlines()
            }
        else:
            listing = subprocess.run(
                ["nm", "-D", "--defined-only", so_path],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            names = {line.split()[-1] for line in listing.splitlines()}
            if build.kernel_cxx_runtime is KernelCxxRuntime.STATIC:
                if shutil.which("readelf") is None:
                    pytest.skip("no readelf to read the library's dependencies")
                dynamic = subprocess.run(
                    ["readelf", "-d", so_path],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
                needed = re.findall(r"\(NEEDED\).*\[(.+)\]", dynamic)
                assert not [n for n in needed if re.match(r"lib(stdc\+\+|gcc_s)", n)]
        assert names == {"scorch_kernel_interface", "scorch_kernel_run"}, names


def test_a_static_runtime_link_strips_debug_information_only_when_the_object_has_none(
    tmp_path: Path,
) -> None:
    """With a static C++ runtime the link leaves debug information out (-Wl,-S) only
    when the kernel's object holds none, so a kernel compiled with -g keeps its lines.
    A file that is not ELF, or that does not exist, holds none
    (test_debug_information_is_read_from_objects_the_compiler_builds reads real
    objects)."""
    from scorch._core.compiler.compile_options import KernelCxxRuntime

    build = utils._resolve_compile_options(None).build
    (tmp_path / "text.o").write_text("not an object\n")
    assert not utils._elf_object_has_debug_info(str(tmp_path / "text.o"))
    assert not utils._elf_object_has_debug_info(str(tmp_path / "absent.o"))

    for debug in (False, True):
        flags = utils._kernel_link_flags(build, object_has_debug_info=debug)
        strips = build.kernel_cxx_runtime is KernelCxxRuntime.STATIC and not debug
        assert (utils._KERNEL_STRIP_DEBUG_FLAG in flags) == strips, flags


def _objdump_lists_debug_info(path: Path) -> bool | None:
    """Whether ``objdump -h`` lists a ``.debug_info`` or ``.zdebug_info`` section in the
    object at ``path``, or None when no objdump is on PATH. GNU objdump and LLVM's
    (macOS's /usr/bin/objdump) both read ELF objects of any target."""

    objdump = shutil.which("objdump")
    if objdump is None:
        return None
    listing = subprocess.run(
        [objdump, "-h", str(path)], capture_output=True, text=True, check=True
    ).stdout
    return any(word in (".debug_info", ".zdebug_info") for word in listing.split())


def test_debug_information_is_read_from_objects_the_compiler_builds(
    tmp_path: Path,
) -> None:
    """The object's debug information is read from its ELF section headers: objects are
    built here with and without -g by the snapshot's compiler (for Linux, when it is
    clang on another host), and the reading agrees with objdump's section list.

    A compiler that adds debug information to every object, as
    tests/sanitizers/sanitizer_cxx.sh does by appending -g after the caller's
    arguments, cannot build the object without it: when objdump shows that, the test
    is skipped. Without objdump the object built without -g must hold none."""
    from scorch._core.compiler.compile_options import TargetOS

    build = utils._resolve_compile_options(None).build
    command = [build.cxx_compiler_path]
    if build.target_os is not TargetOS.LINUX:
        version = subprocess.run(
            command + ["--version"], capture_output=True, text=True, check=False
        ).stdout
        if "clang" not in version:
            pytest.skip("the compiler cannot build a Linux object on this host")
        command += ["-target", "x86_64-unknown-linux-gnu"]
    source = tmp_path / "unit.cpp"
    source.write_text("int scaled(int x) { return 3 * x; }\n")
    found, listed = {}, {}
    for debug in (False, True):
        target = tmp_path / f"unit_{int(debug)}.o"
        subprocess.run(
            command
            + (["-g"] if debug else [])
            + ["-c", str(source), "-o", str(target)],
            check=True,
        )
        found[debug] = utils._elf_object_has_debug_info(str(target))
        listed[debug] = _objdump_lists_debug_info(target)
    if None not in listed.values():
        assert found == listed, (found, listed)
        if listed[False]:
            pytest.skip(
                f"{build.cxx_compiler_path} adds debug information to an object "
                "compiled without -g, so the object without it cannot be built here"
            )
    assert found == {False: False, True: True}


def test_a_static_cxx_runtime_is_chosen_only_when_a_trial_library_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """compile_options._static_cxx_runtime_links: on Linux the snapshot's choice is the
    trial link's verdict; a verdict decided from archives the driver found is kept on
    disk, so a process with an empty memo reads it without running the compiler; and a
    recipe that cannot link gives the shared runtime instead of a build that fails for
    every kernel. Where the driver finds no archive, the verdict is the shared runtime and
    nothing is kept (test_static_cxx_runtime.py covers both with a simulated driver)."""
    from scorch._core.compiler import compile_options
    from scorch._core.compiler.compile_options import KernelCxxRuntime, TargetOS

    build = utils._resolve_compile_options(None).build
    if build.target_os is not TargetOS.LINUX:
        pytest.skip("the static C++ runtime is chosen on Linux only")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    # A new process's state: no verdict kept in memory, no refresh yet.
    monkeypatch.setattr(
        compile_options,
        "_static_cxx_runtime_state",
        compile_options._StaticCxxRuntimeState(),
    )
    arguments = (
        build.cxx_compiler_path,
        build.build_child_environment(),
        build.toolchain_identity,
    )
    links = compile_options._static_cxx_runtime_links(*arguments)
    assert links is (build.kernel_cxx_runtime is KernelCxxRuntime.STATIC)
    found = all(
        os.path.isabs(
            subprocess.run(
                [build.cxx_compiler_path, f"-print-file-name={archive}"],
                env=dict(arguments[1]),
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        for archive in compile_options._STATIC_CXX_RUNTIME_ARCHIVES
    )
    kept = list((tmp_path / "extensions" / "scorch_toolchain").glob("static-cxx-*"))
    if not found:
        # No archive to decide from: the shared runtime, and no verdict kept.
        assert links is False and kept == []
        return
    assert len(kept) == 1, kept

    real_run = subprocess.run
    commands: list[list[str]] = []

    def recording(command: Any, *args: Any, **kwargs: Any) -> Any:
        commands.append(list(command))
        return real_run(command, *args, **kwargs)

    # A new process's state: no verdict kept in memory, no refresh yet.
    monkeypatch.setattr(
        compile_options,
        "_static_cxx_runtime_state",
        compile_options._StaticCxxRuntimeState(),
    )
    monkeypatch.setattr(compile_options.subprocess, "run", recording)
    assert compile_options._static_cxx_runtime_links(*arguments) is links
    monkeypatch.setattr(compile_options.subprocess, "run", real_run)
    # The kept result and its archives' status: a later process runs no program.
    assert commands == [], commands

    if links:
        monkeypatch.setattr(
            utils,
            "_KERNEL_STATIC_CXX_RUNTIME_LINK_FLAGS",
            utils._KERNEL_STATIC_CXX_RUNTIME_LINK_FLAGS
            + ("-Wl,--scorch-no-such-option",),
        )
        monkeypatch.setattr(
            compile_options,
            "_static_cxx_runtime_state",
            compile_options._StaticCxxRuntimeState(),
        )
        assert compile_options._static_cxx_runtime_links(*arguments) is False
