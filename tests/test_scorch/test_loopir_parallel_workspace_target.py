"""Phase-7 parallel sparse-workspace target: the ds@ds->ds SpGEMM family.

The completed LoopIR target for the automatic dense-row CSR reduction
family must generate byte-identical C++ to the legacy two-phase OpenMP
count/fill pipeline in both automatic policy arms — the per-thread
``linked_list_workspace_1d`` pool sized by the derived SpGEMM thread
policy, borrowed per-worker ``make_view()`` lifetimes, two parallel phase
loops around the exact serial prefix-sum/Torch-allocation interlude, and
honest final assembly — execute through the shared JIT build path, and
return an honest dense-row CSR ``STensor`` whose storage matches the
production LoopIR oracle exactly (including explicit zeros) and the
PyTorch dense reference within the repository tolerance.

``$SCORCH_LEGACY_CAPTURE_DIR``, when set, names a directory holding the C++
the legacy compiler emitted for this family's sized automatic request when the
family was first checked against it; the tests that read it verify its recorded
SHA-256 before use and skip without it (the in-repo legacy differential keeps
running everywhere).
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from scorch._core.compiler.cin import (
    BinaryOp as CINBinaryOp,
    ForAll,
    IndexVar,
    Operation,
    TensorAssign,
    TensorVar,
)
from scorch._core.compiler.compilation_context import (
    CompilationContext,
    CompilerStageId,
)
from scorch._core.compiler.codegen import KERNEL_INTERFACE_HEADING
from scorch._core.compiler.compile_options import CompileOptions
from scorch._core.compiler.loopir.build import LoopIRBuilder
from scorch._core.compiler.loopir.levels import LevelTensorStorage
from scorch._core.compiler.loopir.lower_cin import LoopIRLoweringError
from scorch._core.compiler.loopir.lower_llir import (
    LoopIRTargetError,
    lower_loopir_to_llir,
)
from scorch._core.compiler.loopir.nodes import (
    BinaryOp as LoopIRBinaryOp,
    LevelKind,
    ReduceOp,
    ScalarType,
)
from scorch._core.compiler.loopir.oracle import run_program
from scorch._core.compiler.loopir.pipeline import (
    compare_generated_sources,
    compile_cin_via_loopir,
    execute_cin_via_loopir,
    legacy_generated_cpp,
)
from scorch._core.compiler.loopir.printer import canonical_program_dump
from scorch._core.compiler.loopir.schedule_passes import (
    erase_schedule,
    verify_scheduled_loopir,
)
from scorch._core.stensor import STensor
from tests.test_scorch.generated_kernel_support import without_push_pop_macro
from tests.test_scorch.test_loopir_sparse_workspace_target import (
    _first_tensor_access_metadata,
    auto_options,
    execute_legacy_module,
)

_DS_KINDS = (LevelKind.DENSE, LevelKind.COMPRESSED)


def _legacy_capture(name: str):
    """The file ``name`` in ``$SCORCH_LEGACY_CAPTURE_DIR``, or None when the variable
    is unset or the file is absent."""

    directory = os.environ.get("SCORCH_LEGACY_CAPTURE_DIR")
    path = Path(directory) / name if directory else None
    return path if path is not None and path.is_file() else None


_SEALED_SPGEMM_SHA256 = (
    "fa1026bec895f9fcebf212babea4fa2fa02e610372e6ff8a494e80e303a4791c"
)
# The sealed capture with 0038's result check in place of the one it was sealed with.
_SEALED_RESULT_CHECK = (
    'scorch_native::validate_jit_result_shape(result_shape, {4, 5}, 2, "evaluate");'
)
_CURRENT_RESULT_CHECK = (
    "scorch_native::validate_jit_result_shape(result_shape, {4, 5}, {0, 1}, "
    '"evaluate");'
)
# And 0038c's check of the level's total, between the prefix sum and the allocations.
_TOTAL_LOAD = "  int64_t _total1 = _offset1[A0_size];\n"
_TOTAL_CHECK = "  scorch_check_level_total(_total1, false, 1);\n"
# And row 15b's team: both phase regions index the pool by omp_get_thread_num(), so
# each takes the pool's worker count rather than evaluating the policy again.
_SEALED_TEAM = (
    "num_threads(scorch_nthreads((long)A1_pos[A0_size] * (B0_size > 0 ? "
    "B1_pos[B0_size] / B0_size + 1 : 1), A0_size, SCORCH_GRAIN_CODEGEN_SPGEMM))"
)
_CURRENT_TEAM = "num_threads(wksp_thread_count)"
# And the torch-free kernel library's boundary (csrc/kernel_abi.h): the function takes
# the call, and scorch_ops checks the arguments against the table the library exports
# before it calls it; the inputs are read through the call; the result arrays come from
# scorch_ops and are assigned to the call's result; the table and the entry point follow
# the function. Each sealed run of lines occurs exactly once and becomes the one beside
# it; the run that ends the capture ends it.
_SEALED_ENTRY = (
    "Tensor evaluate(std::vector<int64_t> result_shape, std::vector<int64_t> A_shape, "
    "std::vector<std::vector<torch::Tensor>> A_mode_indices, torch::Tensor A_values, "
    "std::vector<int64_t> B_shape, std::vector<std::vector<torch::Tensor>> "
    "B_mode_indices, torch::Tensor B_values) {\n"
    f"  {_CURRENT_RESULT_CHECK}\n"
    '  scorch_native::validate_jit_tensor("evaluate", "A", A_shape, A_mode_indices, '
    "A_values, torch::kFloat32, {0, 1}, {0, 1}, {4, 6});\n"
    '  scorch_native::validate_jit_tensor("evaluate", "B", B_shape, B_mode_indices, '
    "B_values, torch::kFloat32, {0, 1}, {0, 1}, {6, 5});\n"
)
_CURRENT_ENTRY = (
    "SCORCH_KERNEL_BODY void evaluate(const ScorchKernelCall* scorch_call) {\n"
    "  scorch_native::span<const int64_t> result_shape = ::scorch_result_shape(scorch_call, 2);\n"
    "  scorch_native::span<const int64_t> A_shape = ::scorch_input_shape(scorch_call, 0, 2);\n"
    "  scorch_native::span<const int64_t> B_shape = ::scorch_input_shape(scorch_call, 1, 2);\n"
)


def _sealed_input(name: str) -> str:
    return (
        f"  int* __restrict__ {name}1_pos = {name}_mode_indices[1][0].data_ptr<int>();\n"
        f"  int* __restrict__ {name}1_crd = {name}_mode_indices[1][1].data_ptr<int>();\n"
        f"  float* __restrict__ {name}_val = {name}_values.data_ptr<float>();\n"
    )


def _current_input(name: str, position: int) -> str:
    return (
        f"  int* __restrict__ {name}1_pos = "
        f"::scorch_input_level<int>(scorch_call, {position}, 2);\n"
        f"  int64_t {name}1_pos_length = "
        f"::scorch_input_level_length(scorch_call, {position}, 2);\n"
        f"  int* __restrict__ {name}1_crd = "
        f"::scorch_input_level<int>(scorch_call, {position}, 3);\n"
        f"  int64_t {name}1_crd_length = "
        f"::scorch_input_level_length(scorch_call, {position}, 3);\n"
        f"  float* __restrict__ {name}_val = "
        f"::scorch_input_values<float>(scorch_call, {position});\n"
    )


_SEALED_POSITIONS = (
    "  torch::Tensor C1_pos_torch = torch::empty({(int64_t)(A0_size + 1)}, torch::kInt);\n"
    "  int* C1_pos_data = C1_pos_torch.data_ptr<int>();\n"
)
_CURRENT_POSITIONS = (
    "  ::scorch_array C1_pos_array = "
    "::scorch_array_empty<int>(scorch_call, (int64_t)(A0_size + 1));\n"
    "  int* C1_pos_data = C1_pos_array.data<int>();\n"
)
_SEALED_ENTRIES = (
    "  torch::Tensor C1_crd_torch = torch::empty({_total1}, torch::kInt);\n"
    "  int* C1_crd_data = C1_crd_torch.data_ptr<int>();\n"
    "  torch::Tensor C_values_torch = torch::empty({_total1}, torch::kFloat32);\n"
    "  float* C_values_data = C_values_torch.data_ptr<float>();\n"
)
_CURRENT_ENTRIES = (
    "  ::scorch_array C1_crd_array = ::scorch_array_empty<int>(scorch_call, _total1);\n"
    "  int* C1_crd_data = C1_crd_array.data<int>();\n"
    "  ::scorch_array C_values_array = ::scorch_array_empty<float>(scorch_call, _total1);\n"
    "  float* C_values_data = C_values_array.data<float>();\n"
)
_SEALED_RESULT = (
    "  Tensor C;\n"
    "  C.storage.index.mode_indices = {{}, {C1_pos_torch, C1_crd_torch}};\n"
    "  C.storage.value = C_values_torch;\n"
    "  return C;\n"
    "}"
)
_CURRENT_RESULT = (
    "  ::scorch_result_assign(scorch_call, {{}, {C1_pos_array, C1_crd_array}}, "
    "C_values_array);\n"
    "  return;\n"
    "}\n"
) + (
    f"{KERNEL_INTERFACE_HEADING}\n"
    "namespace {\n"
    "const int32_t scorch_interface_input0_level_kinds[] = {0, 1};\n"
    "const int32_t scorch_interface_input0_mode_order[] = {0, 1};\n"
    "const int32_t scorch_interface_input1_level_kinds[] = {0, 1};\n"
    "const int32_t scorch_interface_input1_mode_order[] = {0, 1};\n"
    "const int32_t scorch_interface_result_level_types[] = {0, 1};\n"
    "const int32_t scorch_interface_result_level_kinds[] = {0, 1};\n"
    'const ScorchKernelTensorInterface scorch_interface_inputs[] = {{"A", SCORCH_KERNEL_FLOAT32, 2, scorch_interface_input0_level_kinds, scorch_interface_input0_mode_order, 0, nullptr}, {"B", SCORCH_KERNEL_FLOAT32, 2, scorch_interface_input1_level_kinds, scorch_interface_input1_mode_order, 0, nullptr}};\n'
    'const char* const scorch_interface_extent_argument_names[] = {"result", "A", "B"};\n'
    'const char* const scorch_interface_extent_index_names[] = {"i", "k", "j"};\n'
    "const int32_t scorch_interface_extent_bindings[] = "
    "{0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 1, 2, 2, 0};\n"
    "}  // namespace\n"
    "SCORCH_KERNEL_EXPORT const ScorchKernelInterface scorch_kernel_interface = {\n"
    "    SCORCH_KERNEL_ABI_VERSION,\n"
    '    "evaluate",\n'
    "    SCORCH_KERNEL_FLOAT32,\n"
    "    2,\n"
    "    scorch_interface_result_level_types,\n"
    "    scorch_interface_result_level_kinds,\n"
    "    0,\n"
    "    nullptr,\n"
    "    2,\n"
    "    scorch_interface_inputs,\n"
    "    0,\n"
    "    nullptr,\n"
    "    0,\n"
    "    3,\n"
    "    scorch_interface_extent_argument_names,\n"
    "    3,\n"
    "    scorch_interface_extent_index_names,\n"
    "    18,\n"
    "    scorch_interface_extent_bindings,\n"
    "};\n"
    "SCORCH_KERNEL_EXPORT int32_t scorch_kernel_run(const ScorchKernelCall* call) noexcept {\n"
    "  return scorch_kernel::run<&evaluate>(call);\n"
    "}\n"
)
_ABI_REWRITES = (
    (_SEALED_ENTRY, _CURRENT_ENTRY),
    (_sealed_input("A"), _current_input("A", 0)),
    (_sealed_input("B"), _current_input("B", 1)),
    (_SEALED_POSITIONS, _CURRENT_POSITIONS),
    (_SEALED_ENTRIES, _CURRENT_ENTRIES),
    (_SEALED_RESULT, _CURRENT_RESULT),
)
# f718fa51... with 0038's result check alone; 5302541f... with 0038c's check as well;
# 1b6800d8... with row 15b's team too; 96ff9de2... with the kernel library's boundary;
# 7f7fd5cf... with the kernel-runtime helpers and result array type named from the global
# namespace and scorch_native::span for std::span (C++17); 6422b036... with no extents
# compiled into the interface table and every bound index's extents compared at the entry;
# this one with the result's dtype in the interface table, a line after the function name.
_CURRENT_SPGEMM_SHA256 = (
    "8f0b9cd7cd98ed4956d0ca3440adf1a6c2934c4fb49eb1cbee282adc5c1ad5c5"
)


def _with_current_result_check(sealed: str) -> str:
    """The sealed spgemm capture (sha256 ``_SEALED_SPGEMM_SHA256``, fa1026be...) with
    0038's entry-check form of its result check, 0038c's check of the level total, row
    15b's team and the kernel library's boundary (``_ABI_REWRITES``), and every other
    byte, the whole loop body, as sealed.

    The capture's first statement passes the result's rank (``2``) to
    ``validate_jit_result_shape``.  Since 0038 the check takes the result's level kinds,
    ``{0, 1}`` for a ``ds`` result (csrc/native_abi.h), and no overload takes a rank, so
    the sealed text no longer builds against the current preamble.  Since 0038c the
    two-pass assembly holds ``_total1`` to the 32-bit position bound right after reading
    it (``scorch_check_level_total``, csrc/header.h).  Since row 15b both phase regions
    take the pool's worker count as their team.  Since the kernel became a library
    without torch, its entry, input reads, result arrays and result are those of
    csrc/kernel_runtime.h, and the interface table follows it.  Those are the only
    permitted changes: the two statements occur exactly once, the team exactly twice,
    and each boundary run exactly once, the last at the capture's end.
    """

    assert sealed.count(_SEALED_RESULT_CHECK) == 1
    assert _CURRENT_RESULT_CHECK not in sealed
    assert sealed.count(_TOTAL_LOAD) == 1
    assert _TOTAL_CHECK not in sealed
    assert sealed.count(_SEALED_TEAM) == 2
    assert _CURRENT_TEAM not in sealed
    text = (
        sealed.replace(_SEALED_RESULT_CHECK, _CURRENT_RESULT_CHECK)
        .replace(_TOTAL_LOAD, _TOTAL_LOAD + _TOTAL_CHECK)
        .replace(_SEALED_TEAM, _CURRENT_TEAM)
    )
    assert text.endswith(_SEALED_RESULT)
    for old, new in _ABI_REWRITES:
        assert text.count(old) == 1, old
        assert new not in text, new
        text = text.replace(old, new)
    return text


def build_spgemm_cin(
    dtype=torch.float32,
    *,
    commuted=False,
    index_names=("i", "j", "k"),
):
    i, j, k = (IndexVar(name) for name in index_names)
    a = TensorVar("A", fmt="ds", dtype=dtype)
    b = TensorVar("B", fmt="ds", dtype=dtype)
    c = TensorVar("C", fmt="ds", dtype=dtype)
    value = (
        CINBinaryOp(Operation.MUL, b[j, k], a[i, j])
        if commuted
        else CINBinaryOp(Operation.MUL, a[i, j], b[j, k])
    )
    assign = TensorAssign(c[i, k], value, op=Operation.ADD)
    return ForAll(i, ForAll(j, ForAll(k, assign)))


def sparse_ds(dense, name):
    return STensor.from_torch(dense.clone(), name).to_sparse("ds")


def validated_ds_storage(result, shape):
    """Assert honest identity-ordered ``ds`` storage; return its pieces."""

    assert str(result.index.format) == "d,s"
    assert tuple(result.index.mode_order) == (0, 1)
    assert tuple(result.shape) == tuple(shape)
    mode_indices = result.index.mode_indices
    assert len(mode_indices) == 2
    assert list(mode_indices[0]) == []
    assert len(mode_indices[1]) == 2
    pos1 = mode_indices[1][0].tolist()
    crd1 = mode_indices[1][1].tolist()
    values = result.values.tolist()
    assert len(pos1) == shape[0] + 1
    assert pos1[0] == 0
    assert pos1 == sorted(pos1), "row positions must be nondecreasing"
    assert pos1[-1] == len(crd1) == len(values)
    for row in range(shape[0]):
        columns = crd1[pos1[row] : pos1[row + 1]]
        assert columns == sorted(
            set(columns)
        ), "column coordinates must strictly increase per row segment"
        assert all(0 <= column < shape[1] for column in columns)
    return pos1, crd1, values


def dense_from_ds_storage(storage, shape, dtype):
    pos1, crd1, values = storage
    dense = torch.zeros(shape, dtype=dtype)
    for row in range(shape[0]):
        for position in range(pos1[row], pos1[row + 1]):
            dense[row, crd1[position]] = values[position]
    return dense


def oracle_result(kernel, dense_a, dense_b, result_shape):
    """Run the scheduled program through the production LoopIR oracle."""

    lowering = kernel.lowering
    assert kernel.schedule is not None
    inputs = {}
    for symbol, dense in zip(lowering.rhs_access_symbols, (dense_a, dense_b)):
        inputs[symbol] = LevelTensorStorage.from_dense(
            dense.tolist(), tuple(dense.shape), (0, 1), _DS_KINDS
        )
    outputs = run_program(
        kernel.schedule.program,
        inputs,
        {lowering.result_symbol: tuple(result_shape)},
    )
    base_outputs = run_program(
        lowering.program,
        inputs,
        {lowering.result_symbol: tuple(result_shape)},
    )
    scheduled = outputs[lowering.result_symbol]
    assert scheduled == base_outputs[lowering.result_symbol]
    return scheduled


def assert_storage_matches_oracle(storage, oracle):
    pos1, crd1, values = storage
    assert tuple(pos1) == oracle.indptr
    assert tuple(crd1) == oracle.indices
    assert len(values) == len(oracle.values)
    for got, expected in zip(values, oracle.values):
        assert got == pytest.approx(expected, abs=1e-5, rel=1e-5)


def execute_spgemm(cin, result_shape, st_a, st_b, regblock_enabled):
    return execute_cin_via_loopir(
        cin,
        result_shape,
        st_a,
        st_b,
        compile_options=auto_options(regblock_enabled, jit=True),
    )


# -- source parity ------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_source_parity_matches_legacy_in_both_arms(dtype):
    sources = {}
    for regblock_enabled in (False, True):
        comparison = compare_generated_sources(
            build_spgemm_cin(dtype),
            (4, 5),
            (((4, 6), dtype), ((6, 5), dtype)),
            compile_options=auto_options(regblock_enabled),
        )
        assert (
            comparison.identical
        ), f"regblock={regblock_enabled} LoopIR C++ diverges from legacy"
        sources[regblock_enabled] = comparison.loopir_cpp
    assert sources[False] == sources[True], "the two policy arms must agree"
    element = "float" if dtype is torch.float32 else "double"
    cpp = sources[False]
    assert f"std::vector<linked_list_workspace_1d<{element}>> wksp_pool;" in cpp
    assert "wksp_pool[(size_t)omp_get_thread_num()].make_view()" in cpp
    assert "wksp.insert_unchecked({k}, A_val[pA1] * B_val[pB1]);" in cpp
    # Both phase regions take the pool's worker count as their team (row 15b).
    assert cpp.count("#pragma omp parallel num_threads(wksp_thread_count)") == 2
    assert "num_threads(scorch_nthreads(" not in cpp
    # One thread-count site (the pool's sizing) and two dynamic-chunk sites
    # carry the SpGEMM work grain.
    assert cpp.count("SCORCH_GRAIN_CODEGEN_SPGEMM") == 3
    assert "std::vector<int> _count1((size_t)A0_size, 0);" in cpp
    assert (
        "::scorch_array C1_pos_array = "
        "::scorch_array_empty<int>(scorch_call, (int64_t)(A0_size + 1));" in cpp
    )
    assert "wksp.sort();" in cpp
    assert "wksp.clear();" in cpp


def test_generated_source_matches_sealed_comparand_hash():
    """The exact sized request reproduces the sealed automatic capture, with 0038's
    result check (``_with_current_result_check``)."""

    comparand_path = _legacy_capture("spgemm_ds_ds_ds_armBASE.cpp")
    if comparand_path is not None:
        sealed = comparand_path.read_bytes()
        assert hashlib.sha256(sealed).hexdigest() == _SEALED_SPGEMM_SHA256
        current = _with_current_result_check(sealed.decode("utf-8"))
        assert (
            hashlib.sha256(current.encode("utf-8")).hexdigest()
            == _CURRENT_SPGEMM_SHA256
        )
    for regblock_enabled in (False, True):
        kernel = compile_cin_via_loopir(
            build_spgemm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(regblock_enabled),
        )
        # The capture has no lines that keep macros from the kernel's names.
        code = without_push_pop_macro(kernel.cpp_source)
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        assert digest == _CURRENT_SPGEMM_SHA256, (
            f"regblock={regblock_enabled} source digest {digest} diverges "
            "from the sealed comparand"
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("regblock_enabled", [False, True])
def test_commuted_rhs_source_parity(regblock_enabled, dtype):
    """The target classifies operands by cursor role, not tuple position."""

    comparison = compare_generated_sources(
        build_spgemm_cin(dtype, commuted=True),
        (4, 5),
        # RHS discovery follows the source expression: B, then A.
        (((6, 5), dtype), ((4, 6), dtype)),
        compile_options=auto_options(regblock_enabled),
    )
    assert comparison.identical


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_commuted_rhs_executes_against_oracle_and_pytorch(dtype):
    torch.manual_seed(20260802)
    dense_a = ((torch.rand(4, 6) < 0.5) * torch.randn(4, 6)).to(dtype)
    dense_b = ((torch.rand(6, 5) < 0.5) * torch.randn(6, 5)).to(dtype)
    result, kernel = execute_cin_via_loopir(
        build_spgemm_cin(dtype, commuted=True),
        (4, 5),
        # The module ABI follows the commuted RHS discovery order.
        sparse_ds(dense_b, "B"),
        sparse_ds(dense_a, "A"),
        compile_options=auto_options(False, jit=True),
    )
    storage = validated_ds_storage(result, (4, 5))
    dense_result = dense_from_ds_storage(storage, (4, 5), dtype)
    assert torch.allclose(dense_result, dense_a @ dense_b, atol=1e-3, rtol=1e-3)
    assert_storage_matches_oracle(
        storage,
        oracle_result(kernel, dense_b, dense_a, (4, 5)),
    )


# -- route ownership ----------------------------------------------------------


@pytest.mark.parametrize("regblock_enabled", [False, True])
def test_completed_target_owns_the_pipeline_route(regblock_enabled):
    """The family compiles end to end: schedule applied, emission recorded."""

    options = auto_options(regblock_enabled)
    context = CompilationContext(options)
    kernel = compile_cin_via_loopir(
        build_spgemm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=options,
        compilation_context=context,
    )
    stages = {record.stage_id for record in context.stage_run_records}
    assert CompilerStageId.CIN_TO_LOOPIR_LOWERING in stages
    assert CompilerStageId.LOOPIR_SCHEDULE_APPLICATION in stages
    assert CompilerStageId.LOOPIR_TO_LLIR_LOWERING in stages
    assert kernel.schedule is not None
    verify_scheduled_loopir(kernel.schedule)
    assert '"kind":"sparse_workspace_region"' in kernel.program_dump
    assert '"schema":"scorch.loopir.canonical.v13"' in kernel.program_dump
    assert kernel.cpp_source == legacy_generated_cpp(
        build_spgemm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(regblock_enabled),
    )

    replay = compile_cin_via_loopir(
        build_spgemm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(regblock_enabled),
    )
    assert replay.cpp_source == kernel.cpp_source
    assert replay.request_identity == kernel.request_identity
    assert replay.program_dump == kernel.program_dump


def test_unscheduled_route_keeps_its_boundary():
    """Without the automatic plan the semantic base program stays rejected."""

    options = CompileOptions.from_environment(environ={})
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spgemm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=options,
        )
    assert error.value.defect.code == "unsupported_program_shape"


def test_canonical_dump_stability_and_erasure():
    dumps = set()
    for regblock_enabled in (False, True):
        kernel = compile_cin_via_loopir(
            build_spgemm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(regblock_enabled),
        )
        assert kernel.schedule is not None
        dumps.add(canonical_program_dump(kernel.schedule.program))
        erased = erase_schedule(kernel.schedule.program)
        assert canonical_program_dump(erased) == canonical_program_dump(
            kernel.schedule.base_program
        )
    assert len(dumps) == 1


# -- compiled execution ---------------------------------------------------------


@torch.no_grad()
@pytest.mark.parametrize("regblock_enabled", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compiled_execution_matches_every_reference(regblock_enabled, dtype):
    torch.manual_seed(20260730)
    dense_a = torch.zeros((5, 6), dtype=dtype)
    dense_b = torch.zeros((6, 4), dtype=dtype)
    mask_a = torch.rand(5, 6) < 0.45
    mask_b = torch.rand(6, 4) < 0.55
    dense_a[mask_a] = torch.randn(int(mask_a.sum()), dtype=dtype)
    dense_b[mask_b] = torch.randn(int(mask_b.sum()), dtype=dtype)

    result, kernel = execute_spgemm(
        build_spgemm_cin(dtype),
        (5, 4),
        sparse_ds(dense_a, "A"),
        sparse_ds(dense_b, "B"),
        regblock_enabled,
    )
    storage = validated_ds_storage(result, (5, 4))
    dense_result = dense_from_ds_storage(storage, (5, 4), dtype)
    expected = dense_a @ dense_b
    tolerance = 1e-3
    assert torch.allclose(dense_result, expected, atol=tolerance, rtol=tolerance)
    assert_storage_matches_oracle(
        storage, oracle_result(kernel, dense_a, dense_b, (5, 4))
    )

    # Safe legacy execution: independently generate the exact request's
    # legacy source, prove parity, then compile that source rather than the
    # candidate a second time.
    legacy_cpp = legacy_generated_cpp(
        build_spgemm_cin(dtype),
        (5, 4),
        (((5, 6), dtype), ((6, 4), dtype)),
        compile_options=auto_options(regblock_enabled),
    )
    assert legacy_cpp == kernel.cpp_source
    legacy_raw = execute_legacy_module(
        legacy_cpp,
        (5, 4),
        sparse_ds(dense_a, "A"),
        sparse_ds(dense_b, "B"),
        auto_options(regblock_enabled, jit=True),
    )
    legacy_modes = legacy_raw.storage.index.mode_indices
    assert list(legacy_modes[0]) == []
    assert legacy_modes[1][0].tolist() == storage[0]
    assert legacy_modes[1][1].tolist() == storage[1]
    assert legacy_raw.storage.value.tolist() == pytest.approx(storage[2])

    # Independent production execution through the public dispatch.
    import scorch

    public = scorch.matmul(sparse_ds(dense_a, "A"), sparse_ds(dense_b, "B"))
    public_dense = public.to_torch(layout=torch.strided).to(dtype)
    assert torch.allclose(public_dense, expected, atol=tolerance, rtol=tolerance)


@torch.no_grad()
def test_sealed_comparand_executes_identically():
    """The sealed sized automatic comparand is a sound execution oracle."""

    comparand_path = _legacy_capture("spgemm_ds_ds_ds_armBASE.cpp")
    if comparand_path is None:
        pytest.skip("SCORCH_LEGACY_CAPTURE_DIR holds no legacy capture")
    sealed = comparand_path.read_bytes()
    digest = hashlib.sha256(sealed).hexdigest()
    assert digest == _SEALED_SPGEMM_SHA256, "sealed comparand digest changed"

    torch.manual_seed(20260731)
    dense_a = (torch.rand(4, 6) < 0.5) * torch.randn(4, 6)
    dense_b = (torch.rand(6, 5) < 0.6) * torch.randn(6, 5)
    result, _ = execute_spgemm(
        build_spgemm_cin(),
        (4, 5),
        sparse_ds(dense_a, "A"),
        sparse_ds(dense_b, "B"),
        False,
    )
    storage = validated_ds_storage(result, (4, 5))

    sealed_raw = execute_legacy_module(
        _with_current_result_check(sealed.decode("utf-8")),
        (4, 5),
        sparse_ds(dense_a, "A"),
        sparse_ds(dense_b, "B"),
        auto_options(False, jit=True),
    )
    sealed_modes = sealed_raw.storage.index.mode_indices
    assert list(sealed_modes[0]) == []
    assert sealed_modes[1][0].tolist() == storage[0]
    assert sealed_modes[1][1].tolist() == storage[1]
    assert sealed_raw.storage.value.tolist() == pytest.approx(storage[2])


@torch.no_grad()
@pytest.mark.parametrize("regblock_enabled", [False, True])
def test_empty_inputs_rows_and_disjoint_supports(regblock_enabled):
    zero_a = torch.zeros(4, 6)
    zero_b = torch.zeros(6, 5)
    dense_b = (torch.rand(6, 5) < 0.7) * torch.randn(6, 5)

    result, _ = execute_spgemm(
        build_spgemm_cin(),
        (4, 5),
        sparse_ds(zero_a, "A"),
        sparse_ds(dense_b, "B"),
        regblock_enabled,
    )
    pos1, crd1, values = validated_ds_storage(result, (4, 5))
    assert pos1 == [0] * 5 and crd1 == [] and values == []

    dense_a = (torch.rand(4, 6) < 0.7) * torch.randn(4, 6)
    result, _ = execute_spgemm(
        build_spgemm_cin(),
        (4, 5),
        sparse_ds(dense_a, "A"),
        sparse_ds(zero_b, "B"),
        regblock_enabled,
    )
    pos1, crd1, values = validated_ds_storage(result, (4, 5))
    assert pos1 == [0] * 5 and crd1 == [] and values == []

    # Disjoint supports: A only reads columns whose B rows are empty.
    disjoint_a = torch.zeros(4, 6)
    disjoint_a[:, :3] = torch.randn(4, 3)
    disjoint_b = torch.zeros(6, 5)
    disjoint_b[3:, :] = torch.randn(3, 5)
    result, kernel = execute_spgemm(
        build_spgemm_cin(),
        (4, 5),
        sparse_ds(disjoint_a, "A"),
        sparse_ds(disjoint_b, "B"),
        regblock_enabled,
    )
    pos1, crd1, values = validated_ds_storage(result, (4, 5))
    assert pos1 == [0] * 5 and crd1 == [] and values == []
    assert_storage_matches_oracle(
        (pos1, crd1, values),
        oracle_result(kernel, disjoint_a, disjoint_b, (4, 5)),
    )


@torch.no_grad()
@pytest.mark.parametrize(
    ("a_shape", "b_shape"),
    [((0, 6), (6, 5)), ((4, 0), (0, 5)), ((4, 6), (6, 0))],
)
def test_zero_extent_cells(a_shape, b_shape):
    dense_a = torch.zeros(a_shape)
    dense_b = torch.zeros(b_shape)
    result_shape = (a_shape[0], b_shape[1])
    result, kernel = execute_spgemm(
        build_spgemm_cin(),
        result_shape,
        sparse_ds(dense_a, "A"),
        sparse_ds(dense_b, "B"),
        False,
    )
    pos1, crd1, values = validated_ds_storage(result, result_shape)
    assert pos1 == [0] * (result_shape[0] + 1)
    assert crd1 == [] and values == []
    assert_storage_matches_oracle(
        (pos1, crd1, values),
        oracle_result(kernel, dense_a, dense_b, result_shape),
    )


@torch.no_grad()
@pytest.mark.parametrize("regblock_enabled", [False, True])
def test_cancellation_retains_explicit_zeros(regblock_enabled):
    """An exact additive cancellation stays a stored explicit zero."""

    dense_a = torch.zeros(2, 3)
    dense_a[0, 0] = 1.0
    dense_a[0, 1] = 1.0
    dense_b = torch.zeros(3, 2)
    dense_b[0, 0] = 2.0
    dense_b[1, 0] = -2.0
    dense_b[1, 1] = 3.0
    result, kernel = execute_spgemm(
        build_spgemm_cin(),
        (2, 2),
        sparse_ds(dense_a, "A"),
        sparse_ds(dense_b, "B"),
        regblock_enabled,
    )
    pos1, crd1, values = validated_ds_storage(result, (2, 2))
    assert pos1 == [0, 2, 2]
    assert crd1 == [0, 1]
    assert values[0] == pytest.approx(0.0)
    assert values[1] == pytest.approx(3.0)
    assert_storage_matches_oracle(
        (pos1, crd1, values),
        oracle_result(kernel, dense_a, dense_b, (2, 2)),
    )


@torch.no_grad()
def test_ragged_and_overlapping_supports():
    """Very ragged rows and heavily overlapping supports stay exact."""

    torch.manual_seed(20260801)
    dense_a = torch.zeros(6, 8)
    dense_a[0, :] = torch.randn(8)  # full row
    dense_a[2, 3] = torch.randn(1)  # singleton row
    dense_a[5, ::2] = torch.randn(4)  # strided row
    dense_b = (torch.rand(8, 7) < 0.8) * torch.randn(8, 7)
    result, kernel = execute_spgemm(
        build_spgemm_cin(),
        (6, 7),
        sparse_ds(dense_a, "A"),
        sparse_ds(dense_b, "B"),
        False,
    )
    storage = validated_ds_storage(result, (6, 7))
    dense_result = dense_from_ds_storage(storage, (6, 7), torch.float32)
    assert torch.allclose(dense_result, dense_a @ dense_b, atol=1e-3, rtol=1e-3)
    assert_storage_matches_oracle(
        storage, oracle_result(kernel, dense_a, dense_b, (6, 7))
    )


@torch.no_grad()
def test_deterministic_storage_and_repeated_execution():
    torch.manual_seed(20260803)
    dense_a = (torch.rand(5, 6) < 0.6) * torch.randn(5, 6)
    dense_b = (torch.rand(6, 4) < 0.6) * torch.randn(6, 4)
    first, _ = execute_spgemm(
        build_spgemm_cin(),
        (5, 4),
        sparse_ds(dense_a, "A"),
        sparse_ds(dense_b, "B"),
        False,
    )
    second, _ = execute_spgemm(
        build_spgemm_cin(),
        (5, 4),
        sparse_ds(dense_a, "A"),
        sparse_ds(dense_b, "B"),
        False,
    )
    assert validated_ds_storage(first, (5, 4)) == validated_ds_storage(second, (5, 4))


_THREAD_PROBE = """
import json
import torch
from dataclasses import replace
from scorch._core.compiler.cin import BinaryOp, ForAll, IndexVar, Operation, \
    TensorAssign, TensorVar
from scorch._core.compiler.codegen import KERNEL_INTERFACE_HEADING
from scorch._core.compiler.compile_options import CompileOptions
from scorch._core.compiler.scheduler import Schedule
from scorch._core.compiler.loopir.pipeline import execute_cin_via_loopir
from scorch._core.stensor import STensor

i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
a = TensorVar("A", fmt="ds")
b = TensorVar("B", fmt="ds")
c = TensorVar("C", fmt="ds")
cin = ForAll(i, ForAll(j, ForAll(k, TensorAssign(
    c[i, k], BinaryOp(Operation.MUL, a[i, j], b[j, k]), op=Operation.ADD))))
torch.manual_seed(20260804)
dense_a = (torch.rand(16, 12) < 0.5) * torch.randn(16, 12)
dense_b = (torch.rand(12, 9) < 0.5) * torch.randn(12, 9)
options = replace(
    CompileOptions.from_environment().with_regblock_enabled(False),
    requested_schedule=Schedule(),
)
result, _ = execute_cin_via_loopir(
    cin,
    (16, 9),
    STensor.from_torch(dense_a, "A").to_sparse("ds"),
    STensor.from_torch(dense_b, "B").to_sparse("ds"),
    compile_options=options,
)
mode_indices = result.index.mode_indices
print(json.dumps({
    "pos1": mode_indices[1][0].tolist(),
    "crd1": mode_indices[1][1].tolist(),
    "values": result.values.tolist(),
}))
"""


@torch.no_grad()
def test_thread_count_invariance_and_race_freedom():
    """Distinct OpenMP pools produce byte-identical deterministic storage.

    Two fresh processes run the same activating execution under different
    ``OMP_NUM_THREADS`` settings; the count/fill form must produce exactly
    the same positions, coordinates, and value bytes either way.  The
    parent process compiles the kernel first so both children share the
    session's isolated JIT cache.
    """

    torch.manual_seed(20260804)
    dense_a = (torch.rand(16, 12) < 0.5) * torch.randn(16, 12)
    dense_b = (torch.rand(12, 9) < 0.5) * torch.randn(12, 9)
    execute_spgemm(
        build_spgemm_cin(),
        (16, 9),
        sparse_ds(dense_a, "A"),
        sparse_ds(dense_b, "B"),
        False,
    )

    outputs = []
    for thread_count in ("1", "3"):
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = thread_count
        completed = subprocess.run(
            [sys.executable, "-c", _THREAD_PROBE],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr[-2000:]
        outputs.append(json.loads(completed.stdout.strip().splitlines()[-1]))
    assert outputs[0] == outputs[1]
    torch.manual_seed(20260804)
    reference_a = (torch.rand(16, 12) < 0.5) * torch.randn(16, 12)
    reference_b = (torch.rand(12, 9) < 0.5) * torch.randn(12, 9)
    dense_result = dense_from_ds_storage(
        (outputs[0]["pos1"], outputs[0]["crd1"], outputs[0]["values"]),
        (16, 9),
        torch.float32,
    )
    assert torch.allclose(dense_result, reference_a @ reference_b, atol=1e-3, rtol=1e-3)


# -- adversarial target boundaries ---------------------------------------------


def build_parallel_workspace_program(insert_value_builder=None):
    """Hand-build the exact scheduled chain; optionally forge the insert."""

    builder = LoopIRBuilder()
    dim_i = builder.dimension("i")
    dim_j = builder.dimension("j")
    dim_k = builder.dimension("k")
    symbol_a = builder.new_symbol_id()
    symbol_b = builder.new_symbol_id()
    symbol_c = builder.new_symbol_id()

    def ds_tensor(symbol, name, dims):
        return builder.tensor(
            symbol,
            name,
            ScalarType.FLOAT32,
            dims,
            (
                builder.level(LevelKind.DENSE, 0),
                builder.level(LevelKind.COMPRESSED, 1),
            ),
        )

    decl_a = ds_tensor(symbol_a, "A", (dim_i.dimension, dim_j.dimension))
    decl_b = ds_tensor(symbol_b, "B", (dim_j.dimension, dim_k.dimension))
    decl_c = ds_tensor(symbol_c, "C", (dim_i.dimension, dim_k.dimension))

    index_i = builder.new_index_id()
    index_j = builder.new_index_id()
    index_k = builder.new_index_id()
    position_a1 = builder.new_position_id()
    position_b1 = builder.new_position_id()
    cursor_a1 = builder.sparse_cursor(
        builder.new_cursor_id(),
        symbol_a,
        1,
        builder.dense_position(
            symbol_a, 0, builder.root_position(), builder.index_value(index_i)
        ),
    )
    cursor_b1 = builder.sparse_cursor(
        builder.new_cursor_id(),
        symbol_b,
        1,
        builder.dense_position(
            symbol_b, 0, builder.root_position(), builder.index_value(index_j)
        ),
    )
    workspace = builder.new_workspace_id()
    workspace_decl = builder.sparse_workspace_decl(
        workspace, "wksp", ScalarType.FLOAT32, (dim_k.dimension,)
    )
    if insert_value_builder is None:
        insert_value = builder.binary(
            LoopIRBinaryOp.MUL,
            builder.cursor_value(cursor_a1.cursor),
            builder.cursor_value(cursor_b1.cursor),
        )
    else:
        insert_value = insert_value_builder(builder, cursor_a1, cursor_b1)
    insert = builder.sparse_workspace_insert(
        workspace,
        (builder.index_value(index_k),),
        ReduceOp.ADD,
        insert_value,
    )
    child = builder.sparse_for(
        cursor_b1, position_b1, index_k, builder.block((insert,))
    )
    producer = builder.sparse_for(
        cursor_a1, position_a1, index_j, builder.block((child,))
    )
    drain_index = builder.new_index_id()
    append = builder.append_entry(
        symbol_c,
        (builder.index_value(index_i), builder.index_value(drain_index)),
        builder.sparse_workspace_value(workspace),
    )
    drain = builder.sparse_workspace_drain_for(
        workspace, (drain_index,), builder.block((append,))
    )
    region = builder.sparse_workspace_region(
        workspace_decl,
        builder.block((producer,)),
        builder.block((drain,)),
    )
    outer = builder.dense_for(index_i, dim_i.dimension, builder.block((region,)))
    return builder.program(
        (dim_i, dim_j, dim_k),
        (decl_a, decl_b, decl_c),
        (symbol_a, symbol_b),
        (symbol_c,),
        builder.block((outer,)),
    ), (symbol_a, symbol_b, symbol_c)


def parallel_workspace_shapes(symbols):
    symbol_a, symbol_b, _ = symbols
    return {symbol_a: (4, 6), symbol_b: (6, 5)}


def test_hand_built_program_lowers_and_matches_pipeline_source():
    program, symbols = build_parallel_workspace_program()
    options = CompileOptions.from_environment(environ={})
    function = lower_loopir_to_llir(
        program,
        input_shapes=parallel_workspace_shapes(symbols),
        result_shape=(4, 5),
        compile_options=options,
    )
    from scorch._core.ops import _lower_generated_llir

    cpp = _lower_generated_llir(function, options, CompilationContext(options))
    kernel = compile_cin_via_loopir(
        build_spgemm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )
    assert cpp == kernel.generated_source


def test_forged_insert_value_fails_closed():
    program, symbols = build_parallel_workspace_program(
        insert_value_builder=lambda builder, *_: builder.float_const(2.0)
    )
    with pytest.raises(LoopIRTargetError) as error:
        lower_loopir_to_llir(
            program,
            input_shapes=parallel_workspace_shapes(symbols),
            result_shape=(4, 5),
            compile_options=CompileOptions.from_environment(environ={}),
        )
    assert error.value.defect.code == "unsupported_program_shape"


@pytest.mark.parametrize(
    ("reserved_name", "defect_code"),
    [
        ("__asm", "invalid_display_name"),
        ("_Implementation", "invalid_display_name"),
        ("trailing_", "invalid_display_name"),
        ("linked_list_workspace_1d", "generated_name_collision"),
        ("omp_get_thread_num", "generated_name_collision"),
        ("SCORCH_GRAIN_CODEGEN_SPGEMM", "generated_name_collision"),
        ("coo_workspace_1d", "generated_name_collision"),
        ("int64_t", "generated_name_collision"),
    ],
)
def test_runtime_and_type_names_cannot_shadow_emission(
    reserved_name,
    defect_code,
):
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spgemm_cin(
                index_names=(reserved_name, "reduction", "column"),
            ),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert error.value.defect.code == defect_code


@pytest.mark.parametrize(
    "generated_name",
    ["_count1", "_offset1", "_total1", "_worker", "_cnt1", "_base1", "_pos1"],
)
def test_two_phase_helper_names_stay_reserved(generated_name):
    """Display names cannot shadow the two-phase assembly's own locals.

    The helper spellings begin with an underscore, so any user display
    name colliding with them is already outside the safe-identifier
    boundary; the reservation still exists for defense in depth.
    """

    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spgemm_cin(
                index_names=(generated_name, "reduction", "column"),
            ),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert error.value.defect.code == "invalid_display_name"


def test_pass_ownership_loss_fails_closed(monkeypatch):
    """A detached no-op of the shared two-phase pass cannot degrade the
    family to an unallocated serial assembly."""

    import scorch._core.compiler.compressed_where_openmp_pass as two_phase

    monkeypatch.setattr(
        two_phase,
        "_find_outer_loop",
        lambda statements: (None, None),
    )
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spgemm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def _is_phase_loop(statement):
    from scorch._core.compiler import llir

    return type(statement) is llir.ForLoop and statement.omp_parallel_for


@pytest.mark.parametrize(
    "tamper",
    [
        "drop_count_loop",
        "duplicate_fill_loop",
        "alias_fill_loop",
        "swap_fill_drain_writes",
        "drop_phase_clear",
        "wrap_pool_init",
        "drop_result_shape_binding",
        "forged_thread_policy",
        "hoisted_second_region",
    ],
)
def test_two_phase_completion_attacks_fail_closed(monkeypatch, tamper):
    """Every malformed post-pass state dies at the exact completion boundary.

    The tamper hook rides the final managed pass, so it observes the
    assembled two-phase function statements exactly as completion will.
    """

    from copy import deepcopy

    import scorch._core.compiler.llir_pass_manager as pass_manager
    from scorch._core.compiler import llir

    original = pass_manager.rewrite_dynamic_vector_accesses
    state = {"done": False}

    def tampering(value, context):
        rewritten = original(value, context)
        if state["done"] or type(rewritten) is not list:
            return rewritten
        phase_positions = [
            index
            for index, statement in enumerate(rewritten)
            if _is_phase_loop(statement)
        ]
        if len(phase_positions) != 2:
            return rewritten
        count_position, fill_position = phase_positions
        if tamper == "drop_count_loop":
            rewritten.pop(count_position)
        elif tamper == "duplicate_fill_loop":
            rewritten.insert(fill_position + 1, deepcopy(rewritten[fill_position]))
        elif tamper == "alias_fill_loop":
            rewritten.insert(fill_position + 1, rewritten[fill_position])
        elif tamper == "swap_fill_drain_writes":
            fill = rewritten[fill_position]
            drain = next(
                statement
                for statement in fill.body
                if type(statement) is llir.ForLoopAuto
            )
            writes = [
                index
                for index, statement in enumerate(drain.body)
                if type(statement) is llir.Assign
            ]
            assert len(writes) == 2
            first, second = writes
            drain.body[first], drain.body[second] = (
                drain.body[second],
                drain.body[first],
            )
        elif tamper == "drop_phase_clear":
            fill = rewritten[fill_position]
            clear_position = next(
                index
                for index, statement in enumerate(fill.body)
                if type(statement) is llir.MemberCallStmt
                and statement.member == "clear"
            )
            fill.body.pop(clear_position)
        elif tamper == "wrap_pool_init":
            pool_position = next(
                index
                for index, statement in enumerate(rewritten)
                if type(statement) is llir.VarDecl and statement.var.name == "wksp_pool"
            )
            rewritten[pool_position] = llir.IfThenElse(
                cond=llir.Literal(True),
                then_body=[rewritten[pool_position]],
            )
        elif tamper == "drop_result_shape_binding":
            removed = rewritten.pop(0)
            assert type(removed) is llir.VarInit
            assert removed.var.name == "result_shape"
        elif tamper == "forged_thread_policy":
            rewritten[count_position].omp_num_threads = "scorch_nthreads(-1, A0_size)"
        else:
            rewritten[fill_position].pre_parallel_body = None
        state["done"] = True
        return rewritten

    monkeypatch.setattr(
        pass_manager,
        "rewrite_dynamic_vector_accesses",
        tampering,
    )
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spgemm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert state["done"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


@pytest.mark.parametrize(
    "field, forged",
    [
        (None, None),  # the control: an equal table, a fresh object
        ("result_level_kinds", (0, 0)),
        ("result_shape", (4, 6)),
        ("function_name", "forged"),
        ("inputs", "reversed"),
    ],
    ids=["equal", "result_level_kinds", "result_shape", "function_name", "inputs"],
)
def test_a_forged_interface_table_fails_closed(monkeypatch, field, forged):
    """The assembled function's interface table, which scorch_ops checks every call
    against (csrc/generated_kernel.cpp), must be the one the completion reference
    captured: a table that differs in a field fails closed, and an equal one passes."""

    import dataclasses

    from scorch._core.compiler.torch_cpp_abi import TorchCppKernelABI

    original = TorchCppKernelABI.assemble_function
    state = {"done": False}

    # Only the first assembly, the kernel's own (lower_llir's last step); completion
    # then assembles the function it expects with the same method, which stays honest.
    def forging(self, body):
        function = original(self, body)
        if state["done"]:
            return function
        interface = function.interface
        if field is None:
            function.interface = dataclasses.replace(interface)
        elif forged == "reversed":
            function.interface = dataclasses.replace(
                interface, inputs=tuple(reversed(interface.inputs))
            )
        else:
            function.interface = dataclasses.replace(interface, **{field: forged})
        assert function.interface is not interface
        state["done"] = True
        return function

    monkeypatch.setattr(TorchCppKernelABI, "assemble_function", forging)
    compile_spgemm = lambda: compile_cin_via_loopir(  # noqa: E731
        build_spgemm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )
    if field is None:
        assert compile_spgemm().cpp_source
        assert state["done"]
        return
    with pytest.raises(LoopIRTargetError) as error:
        compile_spgemm()
    assert state["done"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_pipeline_entry_header_mutation_fails_closed(monkeypatch):
    """In-place edits to the emitted serial header cannot become expected.

    The first managed pass receives the emitted statement objects
    themselves; a hostile in-place widening of the serial row bound flows
    into both derived phase headers, and the freshly reconstructed
    completion reference rejects them.
    """

    import scorch._core.compiler.llir_pass_manager as pass_manager
    from scorch._core.compiler import llir

    original = pass_manager.LLIRPassManager.run_compressed_where_openmp
    state = {"mutated": False}

    def hostile_entry(self, artifact, pass_spec):
        for statement in artifact.statements:
            if (
                type(statement) is llir.ForLoop
                and getattr(statement, "scorch_index_var", None) == "i"
                and not state["mutated"]
            ):
                statement.cond = llir.BinOp(
                    op="<=",
                    left=statement.cond.left,
                    right=statement.cond.right,
                )
                state["mutated"] = True
        return original(self, artifact, pass_spec)

    monkeypatch.setattr(
        pass_manager.LLIRPassManager,
        "run_compressed_where_openmp",
        hostile_entry,
    )
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spgemm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert state["mutated"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_dynamic_vector_rewrite_is_idempotent_on_two_phase(monkeypatch):
    """A duplicated trailing managed pass leaves the completed form intact."""

    import scorch._core.compiler.llir_pass_manager as pass_manager

    original = pass_manager.rewrite_dynamic_vector_accesses

    def doubled(value, context):
        return original(original(value, context), context)

    monkeypatch.setattr(
        pass_manager,
        "rewrite_dynamic_vector_accesses",
        doubled,
    )
    kernel = compile_cin_via_loopir(
        build_spgemm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )
    monkeypatch.setattr(
        pass_manager,
        "rewrite_dynamic_vector_accesses",
        original,
    )
    assert kernel.cpp_source == legacy_generated_cpp(
        build_spgemm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )


def test_completion_matcher_compares_shared_metadata_by_value():
    """Frozen access provenance is value state, never censused ownership."""

    from scorch._core.compiler import llir
    from scorch._core.compiler.identity import AccessId, IndexId, SymbolId
    from scorch._core.compiler.loopir import lower_llir as target

    def metadata(access=7):
        return llir.TensorAccessMetadata(
            access_id=AccessId(access),
            tensor_id=SymbolId(1),
            index_ids=(IndexId(2), IndexId(3)),
            role=llir.TensorAccessRole.INPUT_READ,
        )

    def access(meta):
        return llir.ArrayAccess(
            array=llir.Var("A_val", llir.DataType.PTR_FLOAT32),
            index=llir.Var("pA1", llir.DataType.INT),
            tensor_access=meta,
        )

    shared = metadata()
    actual = [access(shared), access(shared)]
    expected = [access(metadata()), access(metadata())]
    assert target._exact_sparse_completion_matches(actual, expected)

    forged = [access(metadata()), access(metadata(access=8))]
    assert not target._exact_sparse_completion_matches(forged, expected)

    class StoredKey(str):
        pass

    malformed = metadata()
    malformed_state = vars(malformed)
    malformed_state[StoredKey("access_id")] = malformed_state.pop("access_id")
    assert not target._exact_sparse_completion_matches(
        [access(malformed)], [access(metadata())]
    )


@pytest.mark.parametrize("malformed_key", [0, "str_subclass"])
def test_malformed_metadata_keys_fail_at_completion(monkeypatch, malformed_key):
    """Untrusted metadata dictionaries cannot leak sorting/type exceptions."""

    import scorch._core.compiler.llir_pass_manager as pass_manager

    original = pass_manager.rewrite_dynamic_vector_accesses
    state = {"mutated": False}

    def hostile_final_pass(value, context):
        rewritten = original(value, context)
        if state["mutated"] or type(rewritten) is not list:
            return rewritten
        metadata = _first_tensor_access_metadata(rewritten)
        metadata_state = vars(metadata)
        if malformed_key == "str_subclass":

            class StoredKey(str):
                pass

            key = StoredKey("access_id")
            metadata_state[key] = metadata_state.pop("access_id")
        else:
            metadata_state[malformed_key] = "hostile"
        state["mutated"] = True
        return rewritten

    monkeypatch.setattr(
        pass_manager,
        "rewrite_dynamic_vector_accesses",
        hostile_final_pass,
    )
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spgemm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert state["mutated"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_two_phase_pass_context_cannot_mutate_program_result_identity(monkeypatch):
    """The pass receives a detached result SymbolId, never the program key.

    This tamper is now caught EARLIER than it used to be, and the moved code is
    the point of this docstring.  It corrupts the ``SymbolId``
    ``result_write_pass`` matches the workspace drain's value store by, so
    ``_is_result_value_target`` stops recognizing that store and ``C_values``
    survives the count rewrite unrewritten -- against a declaration the
    surrounding two-phase transform has already dropped.  The pass's own
    postcondition sees that residue in its output and refuses at
    ``residual_result_storage_reference``, before the sparse-workspace
    completion boundary further downstream gets to notice the same corruption
    as ``sparse_workspace_completion_lost``.

    Both are structured refusals, so the tamper still fails closed; the earlier
    one names the surviving reference and its path, which is the better
    diagnosis for a defect created two passes upstream of where it used to
    surface.

    The completion boundary is NOT left unlocked by this change.
    ``sparse_workspace_completion_lost`` is asserted 38 times across four test
    files, 37 of which are untouched -- including
    ``test_two_phase_final_pass_cannot_defeat_the_completion_boundary``
    directly above, whose tamper lands in ``rewrite_dynamic_vector_accesses``,
    five positions AFTER ``RESULT_WRITE`` in the frozen pass order, so the
    postcondition cannot preempt it.
    """

    from scorch._core.compiler.llir_traversal import LLIRTraversalError

    import scorch._core.compiler.llir_pass_manager as pass_manager

    original = pass_manager.LLIRPassManager.run_compressed_where_openmp
    state = {"mutated": False}

    def hostile_context(self, artifact, pass_spec):
        result_id = pass_spec.context.result_id
        object.__setattr__(result_id, "value", result_id.value + 4_000_000)
        state["mutated"] = True
        return original(self, artifact, pass_spec)

    monkeypatch.setattr(
        pass_manager.LLIRPassManager,
        "run_compressed_where_openmp",
        hostile_context,
    )
    with pytest.raises(LLIRTraversalError) as error:
        compile_cin_via_loopir(
            build_spgemm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert state["mutated"]
    assert error.value.diagnostic.code == "residual_result_storage_reference"
    # The refusal names what survived, which is the whole reason to prefer it.
    assert "C_values" in error.value.diagnostic.message


def test_completion_actual_shares_nothing_with_reference(monkeypatch):
    """The compared trees own disjoint aggregates, so the match is not vacuous.

    If the reconstructed reference ever shared a mutable node, list, tuple,
    identity, or metadata aggregate with the pass-returned function, a
    hostile in-place edit could change both sides together and the exact
    comparison would accept it.  Capture both sides at the real completion
    boundary of an activating compile and prove the owner sets are disjoint.
    """

    from scorch._core.compiler.loopir import lower_llir as target
    from tests.test_scorch.test_loopir_sparse_workspace_target import (
        _owner_ids,
        _reachable_completion_owners,
    )

    captured = []
    original_matches = target._exact_sparse_completion_matches

    def capture_both(actual, expected):
        # The owner LISTS are kept, not their id sets: an id set that outlives
        # its objects cannot tell aliasing from a reused address.
        captured.append(
            (
                _reachable_completion_owners(actual),
                _reachable_completion_owners(expected),
            )
        )
        return original_matches(actual, expected)

    monkeypatch.setattr(
        target,
        "_exact_sparse_completion_matches",
        capture_both,
    )
    compile_cin_via_loopir(
        build_spgemm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )
    assert captured
    for actual_owners, expected_owners in captured:
        actual_ids = _owner_ids(actual_owners)
        expected_ids = _owner_ids(expected_owners)
        assert actual_ids and expected_ids
        assert not (actual_ids & expected_ids)


def test_pass_cannot_swap_metadata_role_singleton(monkeypatch):
    """Swapping a metadata role to the other valid singleton fails closed.

    Both role singletons carry valid import-time state, so this attack is
    invisible to enum-state pinning; only the exact actual-versus-expected
    role comparison can reject it.
    """

    import scorch._core.compiler.llir_pass_manager as pass_manager
    from scorch._core.compiler import llir

    original = pass_manager.rewrite_dynamic_vector_accesses
    state = {"mutated": False}

    def hostile_final_pass(value, context):
        rewritten = original(value, context)
        if state["mutated"] or type(rewritten) is not list:
            return rewritten
        metadata = _first_tensor_access_metadata(rewritten)
        forged_role = (
            llir.TensorAccessRole.RESULT_WRITE
            if metadata.role is llir.TensorAccessRole.INPUT_READ
            else llir.TensorAccessRole.INPUT_READ
        )
        object.__setattr__(metadata, "role", forged_role)
        state["mutated"] = True
        return rewritten

    monkeypatch.setattr(
        pass_manager,
        "rewrite_dynamic_vector_accesses",
        hostile_final_pass,
    )
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spgemm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert state["mutated"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_frozen_pass_policy_mutation_fails_completion():
    """The completion reference owns its policy spellings, not the shared
    pass-module singleton, so a frozen-policy mutation cannot drift both
    sides of the exact comparison together."""

    from scorch._core.compiler.compressed_where_openmp_pass import (
        COMPRESSED_WHERE_OPENMP_POLICY,
    )

    original_schedule = COMPRESSED_WHERE_OPENMP_POLICY.omp_schedule
    assert original_schedule == "dynamic, 64"
    object.__setattr__(COMPRESSED_WHERE_OPENMP_POLICY, "omp_schedule", "static")
    try:
        with pytest.raises(LoopIRTargetError) as error:
            compile_cin_via_loopir(
                build_spgemm_cin(),
                (4, 5),
                (((4, 6), torch.float32), ((6, 5), torch.float32)),
                compile_options=auto_options(False),
            )
    finally:
        object.__setattr__(
            COMPRESSED_WHERE_OPENMP_POLICY, "omp_schedule", original_schedule
        )
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_target_failure_is_a_recorded_stage_loss():
    program, symbols = build_parallel_workspace_program(
        insert_value_builder=lambda builder, *_: builder.float_const(2.0)
    )
    options = CompileOptions.from_environment(environ={})
    context = CompilationContext(options)
    with pytest.raises(LoopIRTargetError):
        lower_loopir_to_llir(
            program,
            input_shapes=parallel_workspace_shapes(symbols),
            result_shape=(4, 5),
            compile_options=options,
            compilation_context=context,
        )
    assert context._failed_stage_id is CompilerStageId.LOOPIR_TO_LLIR_LOWERING
    assert CompilerStageId.LOOPIR_TO_LLIR_LOWERING not in {
        record.stage_id for record in context.stage_run_records
    }


_SEALED_ROWSCOPE_SHA256 = (
    "cf1114aafa8650bd230a4c156431b7019a550fd0c47c2fd6b754d929e97b4f51"
)


@torch.no_grad()
def test_rowscope_shipped_kernel_no_longer_matches_the_sealed_defect():
    """The sealed ss@ss->ds comparand was sound only on full row support.

    Its ``C1_pos`` was sized by the first operand's *stored* row count, not
    the result's dense row extent, so any input whose first operand has an
    empty row returned malformed storage that silently associated later
    rows' values with earlier rows.  The typed route was admitted under the
    no-parity discipline with ``C1_pos`` sized from the logical row extent.

    The shipped compiler has since been repaired the same way: its two-pass
    assembly numbers rows by the coordinate the stored outer loop resolves
    and sizes them by the result's extent
    (``test_dense_below_compressed_result.py`` executes it on operands with
    empty rows).  The sealed hash stays here as the record of the defective
    text, which neither compiler may emit again.
    """

    def rowscope_cin():
        i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
        a = TensorVar("A", fmt="ss")
        b = TensorVar("B", fmt="ss")
        c = TensorVar("C", fmt="ds")
        assign = TensorAssign(
            c[i, k],
            CINBinaryOp(Operation.MUL, a[i, j], b[j, k]),
            op=Operation.ADD,
        )
        return ForAll(i, ForAll(j, ForAll(k, assign)))

    options = auto_options(False)
    legacy_cpp = legacy_generated_cpp(
        rowscope_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=options,
    )
    assert hashlib.sha256(legacy_cpp.encode("utf-8")).hexdigest() != (
        _SEALED_ROWSCOPE_SHA256
    )
    comparand_path = _legacy_capture("rowscope_ss_ss_ds_armBASE.cpp")
    if comparand_path is not None:
        sealed = comparand_path.read_text()
        assert sealed != legacy_cpp
        # What the defect looked like, read off the sealed text itself.
        assert "_count1[pA0] = _cnt1;" in sealed
    assert "std::vector<int> _count1((size_t)C0_size, 0);" in legacy_cpp
    assert "_count1[A0_crd[pA0]] = _cnt1;" in legacy_cpp
    assert "int64_t _base1 = _offset1[A0_crd[pA0]];" in legacy_cpp
    assert "_count1[pA0]" not in legacy_cpp
    assert "_count1((size_t)pA0_end" not in legacy_cpp

    # The typed route (test_loopir_rowscope_workspace_target.py) assembles
    # this family in one serial pass, closing unvisited rows up to the
    # logical row extent.
    typed = compile_cin_via_loopir(
        rowscope_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )
    assert "for (; C1_pos_index < C0_size; C1_pos_index++)" in typed.cpp_source
    if comparand_path is not None:
        assert typed.cpp_source != comparand_path.read_text()

    torch.manual_seed(20260805)
    dense_a = torch.zeros(4, 6)
    dense_a[0, 1] = 1.0
    dense_a[1, 2] = 2.0
    dense_a[3, 4] = 3.0  # row 2 stays empty: only three stored rows
    dense_b = (torch.rand(6, 5) < 0.8) * torch.randn(6, 5)

    def sparse_ss(dense, name):
        return STensor.from_torch(dense.clone(), name).to_sparse("ss")

    def checked_ds_storage(result, dense_expected):
        modes = result.storage.index.mode_indices
        assert list(modes[0]) == []
        storage = (
            modes[1][0].tolist(),
            modes[1][1].tolist(),
            result.storage.value.tolist(),
        )
        assert len(storage[0]) == 5, "ds storage carries one position per row + 1"
        assert storage[0][0] == 0
        assert storage[0] == sorted(storage[0])
        assert storage[0][-1] == len(storage[1]) == len(storage[2])
        for row in range(4):
            columns = storage[1][storage[0][row] : storage[0][row + 1]]
            assert columns == sorted(set(columns))
            assert all(0 <= column < 5 for column in columns)
        dense = dense_from_ds_storage(storage, (4, 5), torch.float32)
        assert torch.allclose(dense, dense_expected, atol=1e-3, rtol=1e-3)
        return storage

    # The input that broke the sealed comparand: row 2 of A is empty, so the
    # stored outer loop visits three rows.  The repaired kernel numbers them
    # 0, 1 and 3 and leaves row 2's segment empty.
    repaired = execute_legacy_module(
        legacy_cpp,
        (4, 5),
        sparse_ss(dense_a, "A"),
        sparse_ss(dense_b, "B"),
        auto_options(False, jit=True),
    )
    repaired_storage = checked_ds_storage(repaired, dense_a @ dense_b)
    assert repaired_storage[0][2] == repaired_storage[0][3], "row 2 is empty"

    # Full row support, the only inputs the sealed comparand handled, still
    # produces the same honest storage.
    full_a = dense_a.clone()
    full_a[2, 0] = 4.0
    sound = execute_legacy_module(
        legacy_cpp,
        (4, 5),
        sparse_ss(full_a, "A"),
        sparse_ss(dense_b, "B"),
        auto_options(False, jit=True),
    )
    checked_ds_storage(sound, full_a @ dense_b)


# -- adjacent seams stay fail-closed --------------------------------------------


def _expect_lowering_code(code, cin, bindings, result_shape=(4, 5), *, auto=True):
    """One seam probe; ``auto=False`` checks the unscheduled boundary.

    Cells the automatic scheduler itself rejects (before CIN-to-LoopIR
    lowering can classify them) are probed on the unscheduled route, where
    the lowering boundary owns the stable code.
    """

    options = (
        auto_options(False) if auto else CompileOptions.from_environment(environ={})
    )
    with pytest.raises((LoopIRLoweringError, LoopIRTargetError)) as error:
        compile_cin_via_loopir(
            cin,
            result_shape,
            bindings,
            compile_options=options,
        )
    assert error.value.defect.code == code


def test_adjacent_seams_stay_fail_closed():
    i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")

    # The ss@ss->ds row-scope family left this fail-closed census when its
    # sound verified slice landed (test_loopir_rowscope_workspace_target.py):
    # the typed route sizes C1_pos from the logical row extent and never
    # byte-matches the defective legacy comparand retained above.
    a = TensorVar("A", fmt="ss")
    b = TensorVar("B", fmt="ss")
    c = TensorVar("C", fmt="ds")
    rowscope_admitted = compile_cin_via_loopir(
        ForAll(
            i,
            ForAll(
                j,
                ForAll(
                    k,
                    TensorAssign(
                        c[i, k],
                        CINBinaryOp(Operation.MUL, a[i, j], b[j, k]),
                        op=Operation.ADD,
                    ),
                ),
            ),
        ),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )
    assert (
        "for (; C1_pos_index < C0_size; C1_pos_index++)" in rowscope_admitted.cpp_source
    )

    # A dense reduction domain (``dd @ ds -> ds``).  It exited with
    # ``unsupported_sparse_output_reduction`` until 2026-10-12; the ordered
    # split now classifies it (the column is a key bound below the reduced
    # loop), so the automatic schedule emits it and the unscheduled route
    # stops at the target, which reduces into sparse storage only under the
    # verified workspace schedule.
    from tests.test_scorch.test_loopir_dense_below_compressed_target import (
        assert_statement_matches_pytorch,
    )

    i2, j2, k2 = IndexVar("i"), IndexVar("j"), IndexVar("k")
    a2 = TensorVar("A", fmt="dd", dtype=torch.float32)
    b2 = TensorVar("B", fmt="ds", dtype=torch.float32)
    c2 = TensorVar("C", fmt="ds", dtype=torch.float32)
    dense_reduction = ForAll(
        i2,
        ForAll(
            j2,
            ForAll(
                k2,
                TensorAssign(
                    c2[i2, k2],
                    CINBinaryOp(Operation.MUL, a2[i2, j2], b2[j2, k2]),
                    op=Operation.ADD,
                ),
            ),
        ),
    )
    _expect_lowering_code(
        "unsupported_program_shape",
        dense_reduction,
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        auto=False,
    )
    for arm in (False, True):
        assert_statement_matches_pytorch(dense_reduction, arm)

    # A trailing-level reduction below the column coordinate
    # (``C[i,j] = sum_k A[i,j,k]``, ``dss`` into CSR) exited with the same
    # code until 2026-10-12.  Both result coordinates are bound above the
    # reduced loop, so each stored ``(i, j)`` is one scalar accumulation, on
    # the unscheduled route as on the automatic one.
    i3, j3, k3 = IndexVar("i"), IndexVar("j"), IndexVar("k")
    a3 = TensorVar("A", fmt="dss", dtype=torch.float32)
    c3 = TensorVar("C", fmt="ds", dtype=torch.float32)
    for arm in (False, True):
        assert_statement_matches_pytorch(
            ForAll(
                i3,
                ForAll(
                    j3,
                    ForAll(
                        k3, TensorAssign(c3[i3, j3], a3[i3, j3, k3], op=Operation.ADD)
                    ),
                ),
            ),
            arm,
        )
