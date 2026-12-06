"""scorch_kernels, the library that holds Scorch's hand-written kernels.

``scorch/_core/_native.py`` compiles it without PyTorch's, pybind11's or Python's
headers, keyed on its own sources, flags, compiler, CPU and OpenMP runtime, and
scorch_ops loads it right after it is imported (``csrc/kernel_library_abi.h``). These
tests hold the library to that: what it is compiled from, what its build is keyed on,
and what scorch_ops checks before it uses one. The protocol between the two (failures,
worker ids, flags) is tested against a small stand-in library built by the same
``compile_kernel_library``, whose entry point fails on request and reports what the
services gave it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import textwrap
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import pytest
import torch

import scorch
import scorch_ops
from scorch._core import _native, cxx_runtime

CSRC = Path(_native.native_source_directory())
PACKAGE_ROOT = Path(scorch.__file__).resolve().parents[1]
# The documented names, spelled out so a rename breaks these tests.
LIBRARY_VARIABLE = "SCORCH_OPS_LIBRARY"
KERNEL_LIBRARY_VARIABLE = "SCORCH_KERNEL_LIBRARY"


def _environment(**variables: Optional[str]) -> Dict[str, str]:
    """For a child process: this scorch first on the import path, the scorch_ops this
    process loaded, and ``variables`` (None removes one)."""

    environment = dict(os.environ)
    environment[LIBRARY_VARIABLE] = scorch_ops.__file__
    environment.pop(KERNEL_LIBRARY_VARIABLE, None)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(PACKAGE_ROOT)] + [p for p in [os.environ.get("PYTHONPATH")] if p]
    )
    for name, value in variables.items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = value
    return environment


def _run(
    program: str, environment: Dict[str, str], cwd: Path
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )


def _plan(**variables: str) -> _native.KernelLibraryPlan:
    environment = _native.build_environment()
    environment.update(variables)
    digest = _native.kernel_library_digest(_native.native_files())
    return _native.kernel_library_plan(environment, digest)


# --------------------------------------------------------------------------------------
# The library scorch_ops runs


def test_scorch_ops_runs_the_library_compiled_from_these_sources(
    tmp_path: Path,
) -> None:
    files = _native.native_files()
    digest = _native.kernel_library_digest(files)
    assert scorch_ops.kernel_library_source_digest == digest
    assert _native.kernel_library_file() == scorch_ops.kernel_library_path()
    assert os.path.isfile(str(_native.kernel_library_file()))
    plan = _native.kernel_library_plan(_native.build_environment(), digest)
    expected = os.path.join(
        _native.cache_directory(),
        "native",
        _native.kernel_library_directory_name(
            _native.kernel_library_identity(files, digest, plan)
        ),
        _native.KERNEL_LIBRARY_FILE,
    )
    # A process that names no library finds the cache's (this session built it, unless
    # it was started with SCORCH_KERNEL_LIBRARY, in which case the child compiles it).
    completed = _run(
        "import scorch_ops; print(scorch_ops.kernel_library_path())",
        _environment(),
        tmp_path,
    )
    assert completed.stdout.strip() == expected, completed.stderr


def _dependencies(
    plan: _native.KernelLibraryPlan, directory: Path
) -> Tuple[List[str], List[str]]:
    """Every file the compiler reads for each of the library's sources, as the build
    stages them in ``directory``: (files in the staged sources, all other files)."""

    source = directory / "src"
    source.mkdir(parents=True)
    names = _native.KERNEL_LIBRARY_SOURCES + _native.KERNEL_LIBRARY_HEADERS
    for name in names:
        shutil.copyfile(CSRC / name, source / name)
    if plan.openmp_header is not None:
        (directory / "include").mkdir()
        shutil.copyfile(plan.openmp_header, directory / "include" / "omp.h")
    staged: List[str] = []
    other: List[str] = []
    for name in _native.KERNEL_LIBRARY_SOURCES:
        completed = subprocess.run(
            list(plan.compiler) + list(plan.compile_args) + ["-M", f"src/{name}"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        words = completed.stdout.replace("\\\n", " ").split()
        for word in words[1:]:  # after the rule's target
            path = os.path.normpath(os.path.join(directory, word))
            if path.startswith(str(source) + os.sep):
                staged.append(os.path.basename(path))
            else:
                other.append(os.path.realpath(path))
    return sorted(set(staged)), sorted(set(other))


@pytest.mark.parametrize("tune_hooks", [False, True], ids=["release", "tune_hooks"])
def test_the_library_reads_exactly_its_sources_and_no_torch_or_python_header(
    tmp_path: Path, tune_hooks: bool
) -> None:
    plan = _plan(**({"SCORCH_BUILD_TUNE_HOOKS": "1"} if tune_hooks else {}))
    staged, other = _dependencies(plan, tmp_path)
    # Its key covers these files and no others (kernel_library_digest), so an edit
    # anywhere else in csrc/ leaves the library's build as it is.
    assert staged == sorted(
        _native.KERNEL_LIBRARY_SOURCES + _native.KERNEL_LIBRARY_HEADERS
    )
    torch_directory = os.path.realpath(os.path.dirname(torch.__file__))
    python_includes = {
        os.path.realpath(sysconfig.get_paths()[key])
        for key in ("include", "platinclude")
    }
    for path in other:
        assert not path.startswith(torch_directory + os.sep), path
        assert not any(path.startswith(include + os.sep) for include in python_includes)
        assert "pybind11" not in path
    for argument in plan.compile_args:
        assert torch_directory not in argument and "pybind11" not in argument


# --------------------------------------------------------------------------------------
# What the build is keyed on


def _directory_name(files: List[Tuple[str, bytes]]) -> str:
    digest = _native.kernel_library_digest(files)
    plan = _native.kernel_library_plan(_native.build_environment(), digest)
    return _native.kernel_library_directory_name(
        _native.kernel_library_identity(files, digest, plan)
    )


def _replaced(
    files: List[Tuple[str, bytes]], name: str, contents: bytes
) -> List[Tuple[str, bytes]]:
    assert name in dict(files)
    return [(n, contents if n == name else c) for n, c in files]


def test_the_library_build_is_keyed_on_its_own_sources_only() -> None:
    files = _native.native_files()
    name = _directory_name(files)
    assert name == _directory_name(list(files))
    for header in ("spmm.h", "kernel_library_abi.h"):
        changed = _replaced(files, header, dict(files)[header] + b"\n// edited\n")
        assert _directory_name(changed) != name, header
    # scorch_ops' own sources are not the library's.
    changed = _replaced(files, "ops.cpp", dict(files)["ops.cpp"] + b"\n// edited\n")
    assert _directory_name(changed) == name
    assert _native.kernel_library_digest(changed) == _native.kernel_library_digest(
        files
    )


def test_the_library_build_is_not_keyed_on_pytorch_or_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = _native.native_files()
    name = _directory_name(files)
    operations = _native.build_directory_name(_native.build_identity(files))
    monkeypatch.setattr(torch, "__version__", "0.0.0+another")
    monkeypatch.setattr(sys, "version", sys.version + " another")
    assert _directory_name(files) == name
    assert _native.build_directory_name(_native.build_identity(files)) != operations


def test_the_library_build_is_keyed_on_compiler_flags_and_openmp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = _native.native_files()
    name = _directory_name(files)
    monkeypatch.setenv("SCORCH_BUILD_DEFINES", "-DSCORCH_A_SETTING_NO_BUILD_HAS=1")
    assert _directory_name(files) != name
    monkeypatch.delenv("SCORCH_BUILD_DEFINES")
    monkeypatch.setenv("CXX", "c++ -DSCORCH_A_SETTING_NO_BUILD_HAS=1")
    assert _directory_name(files) != name
    monkeypatch.delenv("CXX")
    plan = _plan()
    identity = _native.kernel_library_identity(
        files, _native.kernel_library_digest(files), plan
    )
    runtime = identity["openmp"][1]
    if plan.openmp_runtime is None:
        assert runtime is None
    else:
        # The runtime by its contents: the same bytes reinstalled (a PyTorch upgrade that
        # ships the same libomp or libgomp) keep the build.
        with open(plan.openmp_runtime, "rb") as handle:
            assert runtime[1] == hashlib.sha256(handle.read()).hexdigest()


# --------------------------------------------------------------------------------------
# A stand-in library, for what scorch_ops checks and how the two talk

STAND_IN_SOURCE = r"""
#include <omp.h>

#include <cstdlib>

#include "kernel_library_abi.h"

#ifndef STAND_IN_ABI_VERSION
#define STAND_IN_ABI_VERSION SCORCH_KERNEL_LIBRARY_ABI_VERSION
#endif
#ifndef STAND_IN_TUNE_HOOKS
#define STAND_IN_TUNE_HOOKS 0
#endif

namespace {

const ScorchKernelServices* services = nullptr;

void install_services(const ScorchKernelServices* installed) { services = installed; }

void* openmp_symbol() {
#ifdef STAND_IN_OTHER_OPENMP
  return reinterpret_cast<void*>(&install_services);
#else
  return reinterpret_cast<void*>(&omp_get_thread_num);
#endif
}

int32_t flag_atparallel() { return 7; }
int32_t flag_neon_regtile() { return 5; }
void set_flag(int32_t) {}

struct Rows {
  float* values;
  int columns;
};

void write_worker(void* closure, int64_t begin, int64_t end, int32_t worker) {
  const Rows* rows = static_cast<const Rows*>(closure);
  for (int64_t row = begin; row < end; ++row) {
    rows->values[row * rows->columns] = static_cast<float>(worker);
    if (rows->columns > 1) rows->values[row * rows->columns + 1] = static_cast<float>(begin);
  }
}

// Fails as $STAND_IN_FAILURE says, or returns a C0 x C1 array whose row r holds the worker
// that ran it and where its chunk began.
int32_t spmm_csr_float_v2(int C0, int C1, int, const int*, const int*, const float*, int,
                          const float*, int, int, bool, const ScorchWideRows*,
                          ScorchKernelLibraryArray* out) {
  const int64_t sizes[2] = {C0, C1};
  void* data = nullptr;
  void* owner = nullptr;
  if (const char* failure = std::getenv("STAND_IN_FAILURE")) {
    const int kind = std::atoi(failure);
    if (kind == SCORCH_KERNEL_LIBRARY_FAILED_SERVICE &&
        services->allocate(99, 2, sizes, 0, &data, &owner) == 0) {
      return 0;  // the allocation was meant to fail; the test sees no error
    }
    services->fail(kind, "the stand-in failed on purpose");
    return 1;
  }
  if (services->allocate(SCORCH_KERNEL_LIBRARY_FLOAT32, 2, sizes, 1, &data, &owner) != 0) {
    services->fail(SCORCH_KERNEL_LIBRARY_FAILED_SERVICE, "");
    return 1;
  }
  Rows rows{static_cast<float*>(data), C1};
  if (services->parallel_for(0, C0, 1, write_worker, &rows) != 0) {
    services->release(owner);
    services->fail(SCORCH_KERNEL_LIBRARY_FAILED_SERVICE, "");
    return 1;
  }
  out->owner = owner;
  out->count = -1;
  return 0;
}

ScorchKernelLibrary make_table() {
  ScorchKernelLibrary t{};
  t.abi_version = STAND_IN_ABI_VERSION;
  t.source_digest = SCORCH_KERNEL_LIBRARY_DIGEST_STRING;
  t.tune_hooks = STAND_IN_TUNE_HOOKS;
  t.install_services = install_services;
  t.openmp_symbol = openmp_symbol;
  t.flag_atparallel = flag_atparallel;
  t.flag_neon_regtile = flag_neon_regtile;
  t.set_flag_atparallel = set_flag;
  t.set_flag_neon_regtile = set_flag;
  t.spmm_csr_float_v2 = spmm_csr_float_v2;
  return t;
}

const ScorchKernelLibrary table = make_table();

}  // namespace

#ifndef STAND_IN_NO_ENTRY
SCORCH_KERNEL_LIBRARY_EXPORT_STAND_IN const ScorchKernelLibrary* scorch_kernel_library() {
  return &table;
}
#endif
"""

# Each stand-in: SCORCH_BUILD_DEFINES for its build, and the digest it is compiled with
# (None: scorch_ops').
STAND_INS: Dict[str, Tuple[str, Optional[str]]] = {
    "faithful": ("", None),
    "other_sources": ("", "scorch_not_these_sources"),
    "other_interface": ("-DSTAND_IN_ABI_VERSION=999", None),
    "no_entry": ("-DSTAND_IN_NO_ENTRY", None),
    "other_openmp": ("-DSTAND_IN_OTHER_OPENMP", None),
    # The other SCORCH_TUNE_HOOKS setting than this scorch_ops'.
    "other_tune_hooks": (
        "-DSTAND_IN_TUNE_HOOKS=" + ("0" if scorch_ops.spmm_tune_hooks else "1"),
        None,
    ),
}


@pytest.fixture(scope="module")
def stand_ins(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Dict[str, str]]:
    """The stand-in libraries, built by compile_kernel_library as scorch_kernels is."""

    root = tmp_path_factory.mktemp("stand_ins")
    abi = (CSRC / "kernel_library_abi.h").read_bytes()
    source = STAND_IN_SOURCE.replace(
        "SCORCH_KERNEL_LIBRARY_EXPORT_STAND_IN",
        'extern "C" __attribute__((visibility("default")))',
    ).encode()
    files = [("stand_in.cpp", source), ("kernel_library_abi.h", abi)]
    built: Dict[str, str] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_native, "KERNEL_LIBRARY_SOURCES", ("stand_in.cpp",))
        patch.setattr(_native, "KERNEL_LIBRARY_HEADERS", ("kernel_library_abi.h",))
        for name, (defines, digest) in STAND_INS.items():
            environment = _native.build_environment()
            environment["SCORCH_BUILD_DEFINES"] = defines
            environment.pop("SCORCH_BUILD_TUNE_HOOKS", None)
            plan = _native.kernel_library_plan(
                environment, digest or scorch_ops.kernel_library_source_digest
            )
            directory = root / name
            _native.compile_kernel_library(
                str(directory), files, {"stand_in": name}, plan
            )
            built[name] = str(directory / _native.KERNEL_LIBRARY_FILE)
    yield built


def _refusal(library: str, cwd: Path) -> Tuple[str, str]:
    completed = _run(
        """
        try:
            import scorch_ops
        except ImportError as error:
            print(getattr(error, "code", None))
            print(str(error).replace("\\n", " "))
        else:
            print("attached")
        """,
        _environment(**{KERNEL_LIBRARY_VARIABLE: library}),
        cwd,
    )
    lines = completed.stdout.splitlines()
    assert len(lines) >= 1, completed.stderr
    return lines[0], " ".join(lines[1:])


@pytest.mark.parametrize(
    "stand_in, code",
    [
        ("other_sources", "native_kernel_library_mismatch"),
        ("other_interface", "native_kernel_library_mismatch"),
        ("no_entry", "native_kernel_library_mismatch"),
        ("other_tune_hooks", "native_kernel_library_mismatch"),
        ("other_openmp", "native_kernel_library_openmp"),
    ],
)
def test_scorch_ops_refuses_a_library_it_cannot_use(
    stand_ins: Dict[str, str], tmp_path: Path, stand_in: str, code: str
) -> None:
    found, message = _refusal(stand_ins[stand_in], tmp_path)
    assert found == code, message
    assert stand_ins[stand_in] in message


def test_scorch_ops_refuses_a_file_that_is_not_a_library(tmp_path: Path) -> None:
    missing = tmp_path / "missing.so"
    assert _refusal(str(missing), tmp_path)[0] == "native_kernel_library_load_failed"
    text = tmp_path / "text.so"
    text.write_text("not a shared library\n")
    found, message = _refusal(str(text), tmp_path)
    assert found == "native_kernel_library_load_failed", message
    assert str(text) in message


def test_scorch_ops_attaches_a_faithful_stand_in(
    stand_ins: Dict[str, str], tmp_path: Path
) -> None:
    assert _refusal(stand_ins["faithful"], tmp_path) == ("attached", "")


CALL = """
import os
import torch
import scorch_ops

def call(rows, columns=2):
    return scorch_ops.spmm_csr_float_v2(
        [rows, columns],
        [rows, 1],
        [[], [torch.arange(rows + 1, dtype=torch.int32), torch.zeros(rows, dtype=torch.int32)]],
        torch.ones(rows),
        [1, columns],
        [[], []],
        torch.ones(columns),
    ).storage.value
"""


def test_failures_in_the_library_raise_what_its_kernels_threw(
    stand_ins: Dict[str, str], tmp_path: Path
) -> None:
    completed = _run(
        CALL + """
for kind in range(1, 9):
    os.environ["STAND_IN_FAILURE"] = str(kind)
    try:
        call(4)
    except BaseException as error:
        print(kind, type(error).__name__, "on purpose" in str(error), "dtype" in str(error))
    else:
        print(kind, "none")
del os.environ["STAND_IN_FAILURE"]
print("after", call(4).shape)
""",
        _environment(**{KERNEL_LIBRARY_VARIABLE: stand_ins["faithful"]}),
        tmp_path,
    )
    rows = [line.split() for line in completed.stdout.splitlines()]
    assert rows == [
        # TORCH_CHECK's c10::Error, as before.
        ["1", "RuntimeError", "True", "False"],
        # pybind11's translations of the standard exceptions.
        ["2", "IndexError", "True", "False"],
        ["3", "ValueError", "True", "False"],
        ["4", "ValueError", "True", "False"],
        ["5", "MemoryError", "False", "False"],
        ["6", "RuntimeError", "True", "False"],
        ["7", "RuntimeError", "False", "False"],
        # The error the failed service recorded (an allocation of an unknown dtype).
        ["8", "RuntimeError", "False", "True"],
        # A failure leaves nothing behind for the next call.
        ["after", "torch.Size([4,", "2])"],
    ], completed.stderr


def test_chunks_run_on_torch_s_pool_with_its_worker_ids(
    stand_ins: Dict[str, str], tmp_path: Path
) -> None:
    threads = max(1, min(4, os.cpu_count() or 1))
    completed = _run(
        CALL + f"""
torch.set_num_threads({threads})
values = call(64)
print(sorted(set(values[:, 0].int().tolist())))
print(sorted(set(values[:, 1].int().tolist())))
torch.set_num_threads(1)
print(sorted(set(call(64)[:, 0].int().tolist())))
""",
        _environment(**{KERNEL_LIBRARY_VARIABLE: stand_ins["faithful"]}),
        tmp_path,
    )
    lines = completed.stdout.splitlines()
    assert len(lines) == 3, completed.stderr
    # at::parallel_for splits 64 rows of grain 1 into one chunk per thread, and names
    # each by at::get_thread_num(); serially, the one chunk is worker 0's.
    assert lines[0] == str(list(range(threads)))
    assert lines[1] == str([64 * worker // threads for worker in range(threads)])
    assert lines[2] == "[0]"


def test_scorch_ops_reads_the_flags_the_library_holds(
    stand_ins: Dict[str, str], tmp_path: Path
) -> None:
    completed = _run(
        """
        import scorch_ops
        print(scorch_ops.scorch_get_spmm_atparallel(), scorch_ops.scorch_get_neon_regtile())
        """,
        _environment(**{KERNEL_LIBRARY_VARIABLE: stand_ins["faithful"]}),
        tmp_path,
    )
    assert completed.stdout.split() == ["7", "5"], completed.stderr


def test_a_flag_set_through_scorch_ops_is_the_one_the_kernels_read() -> None:
    before = scorch_ops.scorch_get_spmm_atparallel()
    try:
        for value in (1, 0, -1):
            scorch_ops.scorch_set_spmm_atparallel(value)
            assert scorch_ops.scorch_get_spmm_atparallel() == value
    finally:
        scorch_ops.scorch_set_spmm_atparallel(before)


# --------------------------------------------------------------------------------------
# Arrays with no elements


@pytest.mark.parametrize("rows, columns", [(3, 0), (0, 3), (0, 0)])
def test_a_result_with_no_elements_has_its_shape(rows: int, columns: int) -> None:
    value = scorch_ops.spmm_csr_float_v2(
        [rows, columns],
        [rows, 1],
        [
            [],
            [
                torch.zeros(rows + 1, dtype=torch.int32),
                torch.zeros(0, dtype=torch.int32),
            ],
        ],
        torch.zeros(0),
        [1, columns],
        [[], []],
        torch.zeros(columns),
    ).storage.value
    assert value.dtype == torch.float32
    assert tuple(value.shape) == (rows, columns)


# --------------------------------------------------------------------------------------
# Recording which kernels ran

KERNELS = {
    "spmm_csr_float_v2",
    "spmm_csr_double_v2",
    "spmm_csr_float_v2_gathered",
    "spmm_csr_double_v2_gathered",
    "spmm_csr_float_v2_panel",
    "spmm_csr_double_v2_panel",
    "spmm_csr_float_v2_int64",
    "spmm_csr_double_v2_int64",
    "spmm_csr_typed_float",
    "spmm_csr_typed_double",
    "spmm_csr_typed_int32",
    "spmm_csr_typed_int64",
    "spmm_csr_bias_float",
    "spmm_csr_bias_relu_float",
    "spmm_coo_float",
    "spmm_csr_float_tilej",
    "spmm_csr_float_tileijk",
    "spmm_csr_linear_fused_float",
    "transpose_2d_float",
    "sparse_softmax_csr_float",
    "sparse_attention_csr_float",
    "sparse_softmax_csr_float_backward",
    "sparse_attention_forward_float",
    "sparse_attention_forward_double",
    "sparse_attention_backward_float",
    "sparse_attention_backward_double",
    "spmv_csr_float",
    "spmv_csr_double",
    "spmv_csr_int32",
    "spmv_csr_int64",
    "spmspm_csr_float_i32",
    "spmspm_csr_float_i64",
    "spmspm_csr_double_i32",
    "spmspm_csr_double_i64",
    "spmspm_csr_int32_i32",
    "spmspm_csr_int32_i64",
    "spmspm_csr_int64_i32",
    "spmspm_csr_int64_i64",
    "spmspm_csr_symbolic_i32",
    "spmspm_csr_symbolic_i64",
    "spmspm_csr_numeric_float_i32",
    "spmspm_csr_numeric_float_i64",
    "spmspm_csr_numeric_double_i32",
    "spmspm_csr_numeric_double_i64",
    "spmspm_csr_numeric_int32_i32",
    "spmspm_csr_numeric_int32_i64",
    "spmspm_csr_numeric_int64_i32",
    "spmspm_csr_numeric_int64_i64",
    "spmspm_coo_float",
    "sddmm_coo_float",
    "csr_transpose_i32_i32",
    "csr_transpose_i32_i64",
    "csr_transpose_i64_i32",
    "csr_transpose_i64_i64",
    "gather_values_float",
    "gather_values_double",
    "gather_values_bits16",
    "gather_values_bits64",
    "gather_values_bits128",
    "sddmm_csr_float_i32",
    "sddmm_csr_float_i64",
    "sddmm_csr_double_i32",
    "sddmm_csr_double_i64",
}


def test_recording_counts_each_kernel_an_operation_ran() -> None:
    rows = 16
    crow = torch.arange(rows + 1, dtype=torch.int64) * 2
    values = torch.rand(2 * rows)
    dense = torch.rand(40, 24)
    scorch_ops._record_kernel_library_calls(True)
    try:
        for _ in range(2):
            scorch_ops.spmm_csr_float_v2(
                [rows, 3],
                [rows, 1],
                [
                    [],
                    [
                        torch.arange(rows + 1, dtype=torch.int32),
                        torch.zeros(rows, dtype=torch.int32),
                    ],
                ],
                torch.ones(rows),
                [1, 3],
                [[], []],
                torch.ones(3),
            )
        scorch.sparse_softmax_csr(crow, values)
        scorch.fast_transpose(dense)
        counts = scorch_ops._kernel_library_calls()
    finally:
        scorch_ops._record_kernel_library_calls(False)
    assert set(counts) == KERNELS
    assert {name: count for name, count in counts.items() if count} == {
        "spmm_csr_float_v2": 2,
        "sparse_softmax_csr_float": 1,
        "transpose_2d_float": 1,
    }
    # Off, the library's own table is back, and nothing is counted.
    assert torch.equal(scorch.fast_transpose(dense), dense.T.contiguous())
    assert scorch_ops._kernel_library_calls() == counts


def test_recording_counts_the_attention_and_softmax_gradient_kernels() -> None:
    rows, heads, dim = 6, 2, 4
    crow = torch.arange(rows + 1, dtype=torch.int32) * 2
    col = torch.tensor(
        [j % rows for i in range(rows) for j in (i, i + 1)], dtype=torch.int32
    )
    scorch_ops._record_kernel_library_calls(True)
    try:
        for dtype in (torch.float32, torch.float64):
            Q, K, V = (torch.rand(rows, heads, dim, dtype=dtype) for _ in range(3))
            out, lse = scorch_ops.scorch_sparse_attention_csr_forward(
                crow, col, Q, K, V, 0.5, True, -1
            )
            grad_out = torch.rand_like(out)
            dQ, dK, dV = scorch_ops.scorch_sparse_attention_csr_backward(
                crow, col, Q, K, V, out, grad_out, lse, 0.5, True, True, True, -1
            )
            assert dQ.shape == dK.shape == dV.shape == Q.shape
        values = torch.rand(2 * rows)
        softmax = scorch.sparse_softmax_csr(crow.to(torch.int64), values)
        scorch_ops.scorch_sparse_softmax_csr_float_backward(
            crow, softmax, torch.rand_like(softmax), 1.0, -1
        )
        counts = scorch_ops._kernel_library_calls()
    finally:
        scorch_ops._record_kernel_library_calls(False)
    assert {name: count for name, count in counts.items() if count} == {
        "sparse_attention_forward_float": 1,
        "sparse_attention_forward_double": 1,
        "sparse_attention_backward_float": 1,
        "sparse_attention_backward_double": 1,
        "sparse_softmax_csr_float": 1,
        "sparse_softmax_csr_float_backward": 1,
    }


def test_recording_counts_the_sparse_product_kernels() -> None:
    rows = 5
    dense = torch.eye(rows) * 2 + torch.diag(torch.ones(rows - 1), 1)
    a = dense.to_sparse_csr()
    crow, col, values = a.crow_indices(), a.col_indices(), a.values()
    crow32, col32 = crow.to(torch.int32), col.to(torch.int32)
    coo = dense.to_sparse_coo().coalesce()
    coo_rows, coo_cols = (index.to(torch.int32) for index in coo.indices())
    factor = torch.rand(rows, 3)
    scorch_ops._record_kernel_library_calls(True)
    try:
        vector = scorch_ops.prebuilt_spmv_csr_f32(
            [rows],
            [rows, rows],
            [[], [crow32, col32]],
            values,
            [rows],
            [[]],
            torch.ones(rows),
        )
        product = scorch_ops.spgemm_csr_torch_result(
            crow, col, values, crow, col, values, rows, rows, rows, False
        )
        positions, coordinates = scorch_ops.spgemm_csr_symbolic(
            crow, col, values, crow, col, values, rows, rows, rows, True
        )
        numeric = scorch_ops.spgemm_csr_numeric(
            crow,
            col,
            values,
            crow,
            col,
            values,
            positions,
            coordinates,
            rows,
            rows,
            rows,
        )
        coo_product = scorch_ops.spmspm_coo_float(
            [rows, rows],
            [rows, rows],
            [[coo_rows], [coo_cols]],
            coo.values(),
            [rows, rows],
            [[coo_rows], [coo_cols]],
            coo.values(),
        )
        sampled = scorch_ops.sddmm_coo_float_prebuilt(
            [rows, rows],
            [rows, rows],
            [[coo_rows], [coo_cols]],
            coo.values(),
            [rows, 3],
            [[], []],
            factor.reshape(-1),
            [rows, 3],
            [[], []],
            factor.reshape(-1),
        )
        counts = scorch_ops._kernel_library_calls()
    finally:
        scorch_ops._record_kernel_library_calls(False)
    assert {name: count for name, count in counts.items() if count} == {
        "spmv_csr_float": 1,
        "spmspm_csr_float_i32": 1,
        "spmspm_csr_symbolic_i64": 1,
        "spmspm_csr_numeric_float_i64": 1,
        "spmspm_coo_float": 1,
        "sddmm_coo_float": 1,
    }
    square = dense @ dense
    torch.testing.assert_close(vector.storage.value, dense @ torch.ones(rows))
    torch.testing.assert_close(product.to_dense(), square)
    torch.testing.assert_close(numeric, product.values())
    assert positions.dtype == coordinates.dtype == torch.int64
    coo_rows_out, coo_cols_out = (
        level[0].long() for level in coo_product.storage.index.mode_indices
    )
    coo_dense = torch.zeros(rows, rows)
    coo_dense[coo_rows_out, coo_cols_out] = coo_product.storage.value
    torch.testing.assert_close(coo_dense, square)
    expected = (factor @ factor.T)[coo_rows.long(), coo_cols.long()] * coo.values()
    torch.testing.assert_close(sampled.storage.value, expected)


def test_recording_counts_the_gradient_kernels() -> None:
    dense = torch.tensor(
        [[2.0, 0.0, 1.0], [0.0, 0.0, 3.0], [4.0, 5.0, 0.0], [0.0, 6.0, 0.0]],
        dtype=torch.float64,
    )
    a = dense.to_sparse_csr()
    crow, col = a.crow_indices(), a.col_indices()
    x, y = torch.rand(4, 5, dtype=torch.float64), torch.rand(3, 5, dtype=torch.float64)
    gathers = {
        torch.float32: "gather_values_float",
        torch.float64: "gather_values_double",
        torch.float16: "gather_values_bits16",
        torch.bfloat16: "gather_values_bits16",
        torch.complex64: "gather_values_bits64",
        torch.complex128: "gather_values_bits128",
    }
    scorch_ops._record_kernel_library_calls(True)
    try:
        transposes = {
            width: scorch_ops.csr_transpose(crow.to(width), col.to(width), 3)
            for width in (torch.int32, torch.int64)
        }
        sampled = {
            (width, dtype): scorch_ops.sddmm_csr(
                crow.to(width), col.to(width), x.to(dtype), y.to(dtype)
            )
            for width in (torch.int32, torch.int64)
            for dtype in (torch.float32, torch.float64)
        }
        gathered = {}
        for dtype in gathers:
            values = (a.values() * (1 + 1j) if dtype.is_complex else a.values()).to(
                dtype
            )
            out = torch.empty_like(values)
            scorch_ops.gather_values(values, transposes[torch.int64][2], out)
            gathered[dtype] = (values, out)
        counts = scorch_ops._kernel_library_calls()
    finally:
        scorch_ops._record_kernel_library_calls(False)
    # A 4 x 3 structure with 6 nonzeros: the transpose's index arrays are int32 either way.
    expected = {
        "csr_transpose_i32_i32": 1,
        "csr_transpose_i64_i32": 1,
        "sddmm_csr_float_i32": 1,
        "sddmm_csr_float_i64": 1,
        "sddmm_csr_double_i32": 1,
        "sddmm_csr_double_i64": 1,
    }
    for name in gathers.values():
        expected[name] = expected.get(name, 0) + 1
    assert {name: count for name, count in counts.items() if count} == expected
    reference = dense.T.to_sparse_csr()
    for positions, coordinates, perm in transposes.values():
        assert positions.dtype == coordinates.dtype == torch.int32
        assert torch.equal(positions.long(), reference.crow_indices())
        assert torch.equal(coordinates.long(), reference.col_indices())
        assert torch.equal(a.values()[perm], reference.values())
    rows = torch.repeat_interleave(torch.arange(4), crow.diff())
    for (_, dtype), out in sampled.items():
        torch.testing.assert_close(out, (x.to(dtype)[rows] * y.to(dtype)[col]).sum(1))
    perm = transposes[torch.int64][2]
    for values, out in gathered.values():
        assert torch.equal(out.view(torch.uint8), values[perm].view(torch.uint8))


# --------------------------------------------------------------------------------------
# The C++ runtime the library holds (cxx_runtime.py)

# A compiler driver for the build to run: it finds the runtime's archives or not, writes
# what the build asks it to write, and fails the link with the static runtime when
# $STAND_IN_DRIVER says so. It logs every command it is given, one per line.
STAND_IN_DRIVER = r"""#!/bin/sh
printf '%s\n' "$*" >> "$STAND_IN_DRIVER_LOG"
case "$1" in
  -print-file-name=*)
    name="${1#-print-file-name=}"
    if [ "$STAND_IN_DRIVER" = no_archive ]; then echo "$name"; else
      : > "$STAND_IN_ARCHIVES/$name"; echo "$STAND_IN_ARCHIVES/$name"; fi
    exit 0 ;;
esac
output=""
static=0
while [ $# -gt 0 ]; do
  case "$1" in
    -o) output="$2"; shift ;;
    -static-libstdc++) static=1 ;;
  esac
  shift
done
if [ "$static" = 1 ] && [ "$STAND_IN_DRIVER" = static_fails ]; then
  echo "cannot link the static runtime"; : > "$output"; exit 1
fi
: > "$output"
"""


def _links(log: Path) -> List[List[str]]:
    return [
        line.split()
        for line in log.read_text().splitlines()
        if "-o " + _native.KERNEL_LIBRARY_FILE in line
    ]


@pytest.mark.parametrize(
    "driver, linked",
    [
        ("static", "static"),
        ("debug_objects", "static"),
        ("no_archive", "shared"),
        ("static_fails", "shared"),
    ],
)
def test_the_build_links_the_cxx_runtime_into_the_library_when_it_can(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, driver: str, linked: str
) -> None:
    program = tmp_path / "driver"
    program.write_text(STAND_IN_DRIVER)
    program.chmod(0o755)
    (tmp_path / "archives").mkdir()
    monkeypatch.setenv("STAND_IN_DRIVER", driver)
    monkeypatch.setenv("STAND_IN_DRIVER_LOG", str(tmp_path / "commands.txt"))
    monkeypatch.setenv("STAND_IN_ARCHIVES", str(tmp_path / "archives"))
    plan = dataclasses.replace(
        _plan(),
        compiler=(str(program),),
        openmp_runtime=None,
        static_runtime_link_args=cxx_runtime.STATIC_RUNTIME_LINK_FLAGS,
    )
    monkeypatch.setattr(_native, "KERNEL_LIBRARY_SOURCES", ("a.cpp", "b.cpp"))
    monkeypatch.setattr(_native, "KERNEL_LIBRARY_HEADERS", ())
    # The stand-in's objects are empty files, which hold no debug information.
    monkeypatch.setattr(
        cxx_runtime,
        "elf_object_has_debug_info",
        lambda path: driver == "debug_objects",
    )
    directory = tmp_path / "build"
    _native.compile_kernel_library(
        str(directory), [("a.cpp", b""), ("b.cpp", b"")], {"driver": driver}, plan
    )
    record = json.loads((directory / "build.json").read_text())
    assert record == {"driver": driver, "cxx_runtime_linked": linked}
    links = _links(tmp_path / "commands.txt")
    static = [link for link in links if "-static-libstdc++" in link]
    shared = [link for link in links if "-static-libstdc++" not in link]
    if driver == "no_archive":
        assert static == [] and len(shared) == 1
    else:
        assert len(static) == 1
        # Debug information is left out only when no object has any.
        tail = list(cxx_runtime.STATIC_RUNTIME_LINK_FLAGS) + (
            [] if driver == "debug_objects" else [cxx_runtime.STRIP_DEBUG_FLAG]
        )
        assert static[0][-len(tail) :] == tail
        assert static[0].count(cxx_runtime.STRIP_DEBUG_FLAG) == (
            0 if driver == "debug_objects" else 1
        )
        # After a failed static link, the shared one.
        assert len(shared) == (1 if driver == "static_fails" else 0)
    for link in links:  # the driver logs its arguments
        assert link[:4] == ["a.o", "b.o", "-o", _native.KERNEL_LIBRARY_FILE]
    log = (directory / "build.log").read_text()
    assert ("did not link" in log) == (driver == "static_fails")


def _dynamic_section(library: str) -> Optional[str]:
    for command in (["readelf", "-d", library], ["objdump", "-p", library]):
        if shutil.which(command[0]):
            completed = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            if completed.returncode == 0:
                return completed.stdout
    return None


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="only Linux links the C++ runtime into the library",
)
def test_the_library_holds_its_own_cxx_runtime_where_the_compiler_has_one(
    tmp_path: Path,
) -> None:
    library = _native.kernel_library_file()
    assert library is not None
    record = Path(library).parent / "build.json"
    if not record.is_file():
        pytest.skip(
            f"{library} was not built by this cache ({KERNEL_LIBRARY_VARIABLE})"
        )
    plan = _plan()
    with open(tmp_path / "query.log", "wb") as log:
        archives = _native._static_runtime_archives(
            plan.compiler, str(tmp_path), _native.build_environment(), log
        )
    linked = json.loads(record.read_text())["cxx_runtime_linked"]
    if archives is None:
        assert linked == "shared"
        pytest.skip(f"{plan.compiler} has no static C++ runtime to link")
    assert linked == "static"
    dynamic = _dynamic_section(library)
    if dynamic is None:
        pytest.skip("neither readelf nor objdump is installed")
    needed = [line for line in dynamic.splitlines() if "NEEDED" in line]
    assert needed, dynamic
    for line in needed:
        assert "libstdc++" not in line and "libgcc_s" not in line, needed
    exported = subprocess.run(
        ["nm", "-D", "--defined-only", library],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert "scorch_kernel_library" in exported
    assert not [name for name in exported if name.startswith(("_ZNS", "_ZSt", "__cxa"))]


def test_a_library_that_needs_a_newer_cxx_runtime_is_explained(tmp_path: Path) -> None:
    library = tmp_path / _native.KERNEL_LIBRARY_FILE
    message = (
        f"{library}: /lib/x86_64-linux-gnu/libstdc++.so.6: version `CXXABI_1.3.13' not "
        f"found (required by {library})"
    )
    assert _native._cxx_runtime_advice(str(library), "no such file") == ""
    plain = _native._cxx_runtime_advice(str(library), message)
    assert "newer C++ runtime" in plain and "static" not in plain
    for linked, explained in (("shared", True), ("static", False)):
        (tmp_path / "build.json").write_text(json.dumps({"cxx_runtime_linked": linked}))
        advice = _native._cxx_runtime_advice(str(library), message)
        assert advice.startswith(plain)
        assert ("install the compiler's static C++ runtime" in advice) == explained
