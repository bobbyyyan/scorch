"""B1 serial sparse-workspace target: byte parity and honest sparse output.

The completed LoopIR target for the automatic ``ss@ss->ss`` family must
generate byte-identical C++ to the retained serial ``coo_workspace_1d``
legacy pipeline in both automatic policy arms, execute through the shared
JIT build path, and return an honest doubly-compressed ``STensor`` whose
``pos``/``crd``/value storage matches the production LoopIR oracle exactly
(including explicit zeros) and the PyTorch dense reference within the
repository tolerance.  The dense-only shadow helper is deliberately not
used anywhere here: sparse results are validated at the storage level.
"""

import gc
import weakref
from dataclasses import replace

import pytest
import torch

from scorch._core.compiler.codegen import GeneratedSource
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
from scorch._core.compiler.compile_options import CompileOptions
from scorch._core.compiler.loopir.build import LoopIRBuilder
from scorch._core.compiler.loopir.levels import LevelTensorStorage
from scorch._core.compiler.loopir.lower_llir import (
    LoopIRTargetError,
    lower_loopir_to_llir,
)
from scorch._core.compiler.loopir.nodes import (
    BinaryOp as LoopIRBinaryOp,
    LevelKind,
    MergeMode,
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
from scorch._core.compiler.loopir.schedule_passes import verify_scheduled_loopir
from scorch._core.compiler.scheduler import Schedule
from scorch._core.stensor import STensor

_CC_KINDS = (LevelKind.COMPRESSED, LevelKind.COMPRESSED)
_INDEPENDENT_LEGACY_MARKER = "// scorch-test: independently keyed legacy execution"


def build_spmspm_cin(
    dtype=torch.float32,
    *,
    commuted=False,
    index_names=("i", "k", "j"),
):
    i, k, j = (IndexVar(name) for name in index_names)
    a = TensorVar("A", fmt="ss", dtype=dtype)
    b = TensorVar("B", fmt="ss", dtype=dtype)
    c = TensorVar("C", fmt="ss", dtype=dtype)
    value = (
        CINBinaryOp(Operation.MUL, b[k, j], a[i, k])
        if commuted
        else CINBinaryOp(Operation.MUL, a[i, k], b[k, j])
    )
    assign = TensorAssign(
        c[i, j],
        value,
        op=Operation.ADD,
    )
    return ForAll(i, ForAll(k, ForAll(j, assign)))


def auto_options(regblock_enabled, *, jit=False):
    """The automatic-policy compile options for one arm.

    Compile-only tests pin ``environ={}``; executing tests need the real
    environment because the JIT build snapshot owns the toolchain PATH.
    """

    base = (
        CompileOptions.from_environment()
        if jit
        else CompileOptions.from_environment(environ={})
    )
    return replace(
        base.with_regblock_enabled(regblock_enabled),
        requested_schedule=Schedule(),
    )


def sparse_ss(dense, name):
    return STensor.from_torch(dense.clone(), name).to_sparse("ss")


def validated_ss_storage(result, shape):
    """Assert honest identity-ordered ``ss`` storage; return its pieces."""

    assert str(result.index.format) == "s,s"
    assert tuple(result.index.mode_order) == (0, 1)
    assert tuple(result.shape) == tuple(shape)
    mode_indices = result.index.mode_indices
    assert len(mode_indices) == 2
    assert all(len(level_pair) == 2 for level_pair in mode_indices)
    pos0 = mode_indices[0][0].tolist()
    crd0 = mode_indices[0][1].tolist()
    pos1 = mode_indices[1][0].tolist()
    crd1 = mode_indices[1][1].tolist()
    values = result.values.tolist()
    assert pos0 == [0, len(crd0)]
    assert all(
        0 <= row < shape[0] for row in crd0
    ), f"row coordinate escapes extent {shape[0]}"
    assert crd0 == sorted(set(crd0)), "row coordinates must strictly increase"
    assert len(pos1) == len(crd0) + 1
    assert pos1[0] == 0
    assert pos1 == sorted(pos1), "column positions must be nondecreasing"
    assert pos1[-1] == len(crd1) == len(values)
    for segment in range(len(crd0)):
        columns = crd1[pos1[segment] : pos1[segment + 1]]
        assert columns == sorted(
            set(columns)
        ), "column coordinates must strictly increase per row segment"
        assert all(0 <= column < shape[1] for column in columns)
    return pos0, crd0, pos1, crd1, values


def dense_from_storage(storage, shape, dtype):
    _, crd0, pos1, crd1, values = storage
    dense = torch.zeros(shape, dtype=dtype)
    for segment, row in enumerate(crd0):
        for position in range(pos1[segment], pos1[segment + 1]):
            dense[row, crd1[position]] = values[position]
    return dense


def oracle_result(kernel, dense_a, dense_b, result_shape):
    """Run the scheduled program through the production LoopIR oracle."""

    lowering = kernel.lowering
    assert kernel.schedule is not None
    inputs = {}
    for symbol, dense in zip(lowering.rhs_access_symbols, (dense_a, dense_b)):
        inputs[symbol] = LevelTensorStorage.from_dense(
            dense.tolist(), tuple(dense.shape), (0, 1), _CC_KINDS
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
    pos0, crd0, pos1, crd1, values = storage
    assert tuple(pos0) == oracle.positions[0]
    assert tuple(crd0) == oracle.coordinates[0]
    assert tuple(pos1) == oracle.positions[1]
    assert tuple(crd1) == oracle.coordinates[1]
    assert len(values) == len(oracle.values)
    for got, expected in zip(values, oracle.values):
        assert got == pytest.approx(expected, abs=1e-5, rel=1e-5)


def execute_b1(cin, result_shape, st_a, st_b, regblock_enabled):
    return execute_cin_via_loopir(
        cin,
        result_shape,
        st_a,
        st_b,
        compile_options=auto_options(regblock_enabled, jit=True),
    )


def execute_legacy_module(cpp_source, result_shape, st_a, st_b, options):
    """Execute legacy semantics under a build identity distinct from candidate.

    Source-parity assertions compare the exact legacy bytes before this
    boundary.  A test-only comment then gives native loading a different
    kernel name, cache key, build directory, and shared object, so an earlier
    candidate execution cannot satisfy the purported legacy differential
    through the in-memory or persistent JIT cache.
    """

    from scorch._core.ops import (
        _load_validated_prepared_kernel,
        _prepare_generated_kernel_build,
        _snapshot_runtime_tensors,
    )

    assert _INDEPENDENT_LEGACY_MARKER not in cpp_source
    independently_keyed_source = f"{cpp_source}\n{_INDEPENDENT_LEGACY_MARKER}\n"
    context = CompilationContext(options)
    prepared = _prepare_generated_kernel_build(
        options.build.preamble_source,
        GeneratedSource(independently_keyed_source),
        options,
        context,
    )
    module = _load_validated_prepared_kernel(prepared)
    snapshots = _snapshot_runtime_tensors((st_a, st_b), expected_count=2)
    module_args = [tuple(result_shape)]
    for snapshot in snapshots:
        module_args.append(snapshot.shape)
        module_args.append(snapshot.native_mode_indices)
        module_args.append(snapshot.values)
    return module.evaluate(*module_args)


def test_legacy_execution_marker_changes_every_native_build_identity():
    """The legacy differential cannot resolve to the candidate JIT module."""

    from scorch._core.ops import _prepare_generated_kernel_build

    options = auto_options(False, jit=True)
    cpp_source = legacy_generated_cpp(
        build_spmspm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=options,
    )
    candidate = _prepare_generated_kernel_build(
        options.build.preamble_source,
        GeneratedSource(cpp_source),
        options,
        CompilationContext(options),
    )
    legacy = _prepare_generated_kernel_build(
        options.build.preamble_source,
        GeneratedSource(f"{cpp_source}\n{_INDEPENDENT_LEGACY_MARKER}\n"),
        options,
        CompilationContext(options),
    )
    assert candidate.request.name != legacy.request.name
    assert candidate.cache_key != legacy.cache_key
    assert candidate.request.build_directory != legacy.request.build_directory
    assert candidate.so_path != legacy.so_path


# -- source parity ----------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_source_parity_matches_legacy_in_both_arms(dtype):
    sources = {}
    for regblock_enabled in (False, True):
        comparison = compare_generated_sources(
            build_spmspm_cin(dtype),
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
    assert f"coo_workspace_1d<{element}, 1>(1024)" in sources[False]
    assert "wksp.sort();" in sources[False]
    assert "C1_crd.emplace_back(j);" in sources[False]
    assert "C0_crd.push_back(i);" in sources[False]
    assert "scorch_vector_set(C0_pos, C0_pos_index + 1, C0_crd.size());" in (
        sources[False]
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("regblock_enabled", [False, True])
def test_commuted_rhs_cursor_order_still_matches_legacy(regblock_enabled, dtype):
    """The workspace pass does not promise an operand-position ordering."""

    comparison = compare_generated_sources(
        build_spmspm_cin(dtype, commuted=True),
        (4, 5),
        # RHS discovery follows the source expression: B, then A.
        (((6, 5), dtype), ((4, 6), dtype)),
        compile_options=auto_options(regblock_enabled),
    )
    assert comparison.identical


@torch.no_grad()
@pytest.mark.parametrize("regblock_enabled", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_commuted_rhs_cursor_order_executes_against_oracle_and_pytorch(
    regblock_enabled,
    dtype,
):
    torch.manual_seed(20260801)
    dense_a = ((torch.rand(4, 6) < 0.5) * torch.randn(4, 6)).to(dtype)
    dense_b = ((torch.rand(6, 5) < 0.5) * torch.randn(6, 5)).to(dtype)
    result, kernel = execute_cin_via_loopir(
        build_spmspm_cin(dtype, commuted=True),
        (4, 5),
        # The module ABI follows the commuted RHS discovery order.
        sparse_ss(dense_b, "B"),
        sparse_ss(dense_a, "A"),
        compile_options=auto_options(regblock_enabled, jit=True),
    )
    storage = validated_ss_storage(result, (4, 5))
    dense_result = dense_from_storage(storage, (4, 5), dtype)
    assert torch.allclose(dense_result, dense_a @ dense_b, atol=1e-3, rtol=1e-3)
    assert_storage_matches_oracle(
        storage,
        oracle_result(kernel, dense_b, dense_a, (4, 5)),
    )


@pytest.mark.parametrize(
    ("reserved_name", "defect_code"),
    [
        ("__asm", "invalid_display_name"),
        ("__restrict", "invalid_display_name"),
        ("__restrict__", "invalid_display_name"),
        ("__typeof__", "invalid_display_name"),
        ("_Implementation", "invalid_display_name"),
        ("trailing_", "invalid_display_name"),
        ("coo_workspace_1d", "generated_name_collision"),
        ("int64_t", "generated_name_collision"),
        ("size_t", "generated_name_collision"),
    ],
)
def test_runtime_and_type_names_cannot_shadow_b1_emission(
    reserved_name,
    defect_code,
):
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spmspm_cin(
                index_names=(reserved_name, "reduction", "column"),
            ),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert error.value.defect.code == defect_code


@pytest.mark.parametrize("workspace_name", ["__asm", "_Workspace", "workspace_"])
def test_sparse_workspace_name_cannot_enter_cpp_reserved_namespace(
    workspace_name,
):
    program, symbols = build_b1_program()
    outer = program.body.statements[0]
    region = outer.body.statements[0]
    forged_region = replace(
        region,
        workspace=replace(region.workspace, name=workspace_name),
    )
    forged_outer = replace(
        outer,
        body=replace(outer.body, statements=(forged_region,)),
    )
    forged_program = replace(
        program,
        body=replace(program.body, statements=(forged_outer,)),
    )
    with pytest.raises(LoopIRTargetError) as error:
        lower_loopir_to_llir(
            forged_program,
            input_shapes=b1_shapes(symbols),
            result_shape=(4, 5),
            compile_options=CompileOptions.from_environment(environ={}),
        )
    assert error.value.defect.code == "invalid_display_name"


def test_sparse_workspace_capacity_is_an_exact_integral_literal(monkeypatch):
    """The typed INT literal must not hide a legacy string primitive."""

    from scorch._core.compiler.loopir import lower_llir as target

    original = target._SparseWorkspaceLowering._region_statements
    observed = []

    def inspect_region(lowering):
        statements = original(lowering)
        workspace_init = statements[1]
        assert type(workspace_init) is target.llir.VarInit
        workspace_call = workspace_init.value
        assert type(workspace_call) is target.llir.FunctionCall
        capacity = workspace_call.args[0]
        observed.append(
            (
                type(capacity),
                type(capacity.value),
                capacity.value,
                capacity.data_type,
            )
        )
        return statements

    monkeypatch.setattr(
        target._SparseWorkspaceLowering,
        "_region_statements",
        inspect_region,
    )
    compile_cin_via_loopir(
        build_spmspm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )
    assert observed == [(target.llir.Literal, int, 1024, target.llir.DataType.INT)]


def test_sparse_workspace_fails_closed_if_vector_rewrite_is_lost(monkeypatch):
    import scorch._core.compiler.llir_pass_manager as pass_manager

    monkeypatch.setattr(
        pass_manager,
        "rewrite_dynamic_vector_accesses",
        lambda value, _context: value,
    )
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spmspm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_sparse_completion_matcher_rejects_cycles_and_shared_ownership():
    from scorch._core.compiler.loopir import lower_llir as target

    actual_cycle = []
    expected_cycle = []
    actual_cycle.append(actual_cycle)
    expected_cycle.append(expected_cycle)
    assert not target._exact_sparse_completion_matches(
        actual_cycle,
        expected_cycle,
    )

    shared = target.llir.Comment("shared")
    assert not target._exact_sparse_completion_matches(
        [shared, shared],
        [target.llir.Comment("shared"), target.llir.Comment("shared")],
    )


@pytest.mark.parametrize(
    "tamper",
    [
        "address_alias",
        "argument_escape",
        "counter_alias",
        "early_continue",
        "expression_append",
        "extra_counter",
        "metadata_duplicate",
        "missing_validation",
        "partial_child_position",
        "partial_root_position",
        "receiver_alias",
        "relocated_drain",
        "relocated_insert",
        "stray_append",
        "wrapped_child_position",
        "wrapped_drain",
    ],
)
def test_sparse_workspace_census_rejects_hidden_duplicate_effects(
    monkeypatch,
    tamper,
):
    """Non-rendered metadata cannot hide an extra workspace drain or write."""

    from copy import deepcopy

    import scorch._core.compiler.llir_pass_manager as pass_manager
    from scorch._core.compiler import llir
    from scorch._core.compiler.llir_traversal import (
        LLIRRewriter,
        LLIRStatementSequence,
        LLIRTraversalContext,
    )

    original = pass_manager.rewrite_dynamic_vector_accesses

    class TamperDrain(LLIRRewriter):
        def __init__(self):
            super().__init__(
                LLIRTraversalContext(
                    stage="test",
                    pass_name="duplicate_sparse_workspace_drain",
                )
            )
            self.done = False

        def prepare_statement_sequence(
            self,
            statements: LLIRStatementSequence,
            path,
        ):
            prepared = list(statements)
            if self.done:
                return prepared
            for index, statement in enumerate(prepared):
                if (
                    type(statement) is llir.ForLoopAuto
                    and type(statement.array) is llir.Var
                    and statement.array.name == "wksp"
                ):
                    if tamper == "metadata_duplicate":
                        duplicate = deepcopy(statement)
                        duplicate.array.type = llir.DataType.NO_TYPE
                        prepared.insert(index + 1, duplicate)
                    elif tamper == "extra_counter":
                        prepared.insert(
                            index + 1,
                            llir.Increment(llir.Var("pC1", llir.DataType.INT64)),
                        )
                    elif tamper == "relocated_drain":
                        prepared.insert(0, prepared.pop(index))
                    elif tamper == "early_continue":
                        prepared.insert(0, llir.Continue())
                    else:
                        prepared[index] = llir.IfThenElse(
                            cond=llir.Literal(True),
                            then_body=[statement],
                        )
                    self.done = True
                    break
            return prepared

    class RemoveWorkspaceInsert(LLIRRewriter):
        def __init__(self):
            super().__init__(
                LLIRTraversalContext(
                    stage="test",
                    pass_name="remove_sparse_workspace_insert",
                )
            )
            self.removed = None

        def rewrite_statement_sequence_member(self, node, path):
            if (
                self.removed is None
                and type(node) is llir.FunctionCallStmt
                and node.name == "wksp.insert"
            ):
                self.removed = node
                return ()
            return (node,)

    class RelocateWorkspaceInsert(LLIRRewriter):
        def __init__(self, insertion):
            super().__init__(
                LLIRTraversalContext(
                    stage="test",
                    pass_name="relocate_sparse_workspace_insert",
                )
            )
            self.insertion = insertion
            self.done = False

        def prepare_statement_sequence(
            self,
            statements: LLIRStatementSequence,
            path,
        ):
            prepared = list(statements)
            if self.done:
                return prepared
            for index, statement in enumerate(prepared):
                if (
                    type(statement) is llir.FunctionCallStmt
                    and statement.name == "wksp.sort"
                ):
                    prepared.insert(index, self.insertion)
                    self.done = True
                    break
            return prepared

    def replace_position_write(statements, *, level, root_close):
        vector_name = f"C{level}_pos"
        for index, statement in enumerate(statements):
            if (
                type(statement) is llir.FunctionCallStmt
                and statement.name == "scorch_vector_set"
                and type(statement.args[0]) is llir.Var
                and statement.args[0].name == vector_name
                and (
                    (root_close and type(statement.args[1]) is llir.Add)
                    or (
                        not root_close
                        and type(statement.args[1]) is llir.Literal
                        and statement.args[1].value == 0
                    )
                )
            ):
                statements[index] = llir.Assign(
                    var=llir.ArrayAccess(
                        array=llir.Var(
                            vector_name,
                            llir.DataType.STD_VECTOR_C_INT,
                        ),
                        index=statement.args[1],
                    ),
                    value=statement.args[2],
                )
                return True
        return False

    def tamper_with_rewrite(value, context):
        rewritten = original(value, context)
        if tamper in (
            "extra_counter",
            "early_continue",
            "metadata_duplicate",
            "relocated_drain",
            "wrapped_drain",
        ):
            tamper_rewriter = TamperDrain()
            result = tamper_rewriter.rewrite(rewritten)
            assert tamper_rewriter.done
            return result
        assert type(rewritten) is list
        if tamper == "missing_validation":
            # The body's first statement: the binding of the call's result shape, in the
            # place of the entry validation scorch_ops now runs from the kernel's
            # interface before the call (torch_cpp_abi.emit_entry_bindings).
            removed = rewritten.pop(0)
            assert type(removed) is llir.VarInit
            assert removed.var.name == "result_shape"
            assert type(removed.value) is llir.FunctionCall
            assert removed.value.name == "::scorch_result_shape"
        elif tamper == "partial_child_position":
            assert replace_position_write(
                rewritten,
                level=1,
                root_close=False,
            )
        elif tamper == "partial_root_position":
            assert replace_position_write(
                rewritten,
                level=0,
                root_close=True,
            )
        elif tamper == "wrapped_child_position":
            for index, statement in enumerate(rewritten):
                if (
                    type(statement) is llir.FunctionCallStmt
                    and statement.name == "scorch_vector_set"
                    and type(statement.args[0]) is llir.Var
                    and statement.args[0].name == "C1_pos"
                    and type(statement.args[1]) is llir.Literal
                    and statement.args[1].value == 0
                ):
                    rewritten[index] = llir.IfThenElse(
                        cond=llir.Literal(False),
                        then_body=[statement],
                    )
                    break
            else:
                raise AssertionError("C1 position sentinel was not found")
        elif tamper == "relocated_insert":
            remover = RemoveWorkspaceInsert()
            without_insert = remover.rewrite(rewritten)
            assert remover.removed is not None
            relocator = RelocateWorkspaceInsert(remover.removed)
            relocated = relocator.rewrite(without_insert)
            assert relocator.done
            return relocated
        elif tamper == "argument_escape":
            rewritten.append(
                llir.FunctionCallStmt(
                    name="scorch_vector_set",
                    args=[
                        llir.Var("C_values", llir.DataType.NO_TYPE),
                        llir.Literal(0),
                        llir.Literal(0.0),
                    ],
                )
            )
        elif tamper == "address_alias":
            rewritten.append(
                llir.VarInit(
                    var=llir.Var(
                        "completion_pointer",
                        llir.DataType.PTR_FLOAT32,
                    ),
                    value=llir.AddressOf(
                        llir.ArrayAccess(
                            array=llir.Var(
                                "C_values",
                                llir.DataType.STD_VECTOR_FLOAT32,
                            ),
                            index=llir.Literal(0),
                        )
                    ),
                )
            )
        elif tamper == "counter_alias":
            rewritten.append(
                llir.VarInit(
                    var=llir.Var(
                        "completion_counter_pointer",
                        llir.DataType.PTR_INT_64,
                    ),
                    value=llir.AddressOf(llir.Var("pC1", llir.DataType.INT64)),
                )
            )
        elif tamper == "expression_append":
            rewritten.append(
                llir.VarInit(
                    var=llir.Var("completion_probe", llir.DataType.AUTO),
                    value=llir.FunctionCall(
                        name="C_values.emplace_back",
                        args=[llir.Literal(0.0)],
                    ),
                )
            )
        elif tamper == "receiver_alias":
            rewritten.append(
                llir.VarInit(
                    var=llir.Var("completion_alias", llir.DataType.AUTO),
                    value=llir.FunctionCall(
                        name="C_values.data",
                        args=[],
                    ),
                )
            )
        else:
            rewritten.append(
                llir.FunctionCallStmt(
                    name="C_values.emplace_back",
                    args=[llir.Literal(0.0)],
                )
            )
        return rewritten

    monkeypatch.setattr(
        pass_manager,
        "rewrite_dynamic_vector_accesses",
        tamper_with_rewrite,
    )
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spmspm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert error.value.defect.code == "sparse_workspace_completion_lost"


# -- completion reference ownership ------------------------------------------
#
# The pipeline-entry statements are the exact objects the target emitted.
# The completion boundary must therefore never derive its reference from
# state a pass could reach and mutate in place: a shared header snapshot
# would track hostile edits and re-admit them as "expected".


def _find_outer_row_loop(statements):
    from scorch._core.compiler import llir

    for statement in statements:
        if (
            type(statement) is llir.ForLoop
            and getattr(statement, "scorch_index_var", None) == "i"
        ):
            return statement
    return None


def _reachable_completion_owners(root):
    """Every completion-owned aggregate or provenance value, as live objects.

    Returns the objects, not their ``id()`` values, and the difference is the
    whole point.  ``id()`` is an address CPython reuses: once an object is
    freed, a later object can be handed the same address, so a set of ids that
    outlives its objects cannot tell aliasing from address reuse.  Holding a
    strong reference to every object returned here is what makes ``id()``
    unique again, because two SIMULTANEOUSLY LIVE objects never share one.  A
    caller comparing two graphs by identity must therefore keep both lists
    alive across the comparison.
    """

    from scorch._core.compiler import llir
    from scorch._core.compiler.identity import AccessId, IndexId, SymbolId
    from scorch._core.compiler.loopir.nodes import LoopIRNode

    owners = []
    seen = set()
    pending = [root]
    while pending:
        value = pending.pop()
        owned = (
            isinstance(value, (llir.Node, LoopIRNode))
            or type(value) is llir.TensorAccessMetadata
            or type(value) in (AccessId, SymbolId, IndexId, list)
            or (type(value) is tuple and bool(value))
        )
        if owned:
            if id(value) in seen:
                continue
            seen.add(id(value))
            owners.append(value)
        if (
            isinstance(value, (llir.Node, LoopIRNode))
            or type(value) is llir.TensorAccessMetadata
        ):
            pending.extend(vars(value).values())
        elif type(value) in (list, tuple):
            pending.extend(value)
    return owners


def _owner_ids(owners):
    """Identity set of a live owner list, sound only while it is held."""

    return {id(owner) for owner in owners}


@pytest.mark.parametrize(
    "mutation",
    ["widened_bound", "forged_update", "hoisted_parallel"],
)
def test_pipeline_entry_header_mutation_fails_closed(monkeypatch, mutation):
    """In-place edits to the emitted outer header cannot become 'expected'.

    The first managed pass receives the emitted statement objects
    themselves.  A hostile in-place rewrite of the outer row loop there
    must diverge from the freshly reconstructed completion reference and
    die at the completion boundary, not ride a shared snapshot through it.
    """

    import scorch._core.compiler.llir_pass_manager as pass_manager
    from scorch._core.compiler import llir

    original = pass_manager.insert_sparse_prefetch
    state = {"mutated": False}

    def hostile_prefetch(statements, context):
        outer = _find_outer_row_loop(statements)
        if outer is not None and not state["mutated"]:
            if mutation == "widened_bound":
                outer.cond = llir.BinOp(
                    op="<=",
                    left=outer.cond.left,
                    right=outer.cond.right,
                )
            elif mutation == "forged_update":
                outer.update = llir.Increment(var=llir.Var("pB0", llir.DataType.INT))
            else:
                outer.omp_parallel_for = True
            state["mutated"] = True
        return original(statements, context)

    monkeypatch.setattr(pass_manager, "insert_sparse_prefetch", hostile_prefetch)
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spmspm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert state["mutated"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_completion_reference_owns_no_pipeline_entry_state(monkeypatch):
    """The reconstructed reference shares nothing a pass could have touched.

    Captured as OBJECTS and kept alive to the end.  The earlier version of
    this test captured ``id()`` values and let the objects go, and the
    completion reference is a temporary that dies as soon as the comparison
    returns -- so its addresses were free for the final program's nodes to be
    allocated at, and an intersection meant either aliasing or reuse with no
    way to tell which.  It failed once that way in a full-partition run and
    passed in isolation.  Holding all three lists across the comparison is
    what makes an id intersection mean aliasing and nothing else.
    """

    import scorch._core.compiler.llir_pass_manager as pass_manager
    from scorch._core.compiler.loopir import lower_llir as target

    entry_owners = []
    original_prefetch = pass_manager.insert_sparse_prefetch

    def capture_entry(statements, context):
        entry_owners.extend(_reachable_completion_owners(list(statements)))
        return original_prefetch(statements, context)

    reference_owners = []
    original_matches = target._exact_sparse_completion_matches

    def capture_reference(actual, expected):
        reference_owners.extend(_reachable_completion_owners(expected))
        return original_matches(actual, expected)

    monkeypatch.setattr(pass_manager, "insert_sparse_prefetch", capture_entry)
    monkeypatch.setattr(
        target,
        "_exact_sparse_completion_matches",
        capture_reference,
    )
    kernel = compile_cin_via_loopir(
        build_spmspm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )
    program_owners = _reachable_completion_owners(kernel.lowering.program)
    entry_ids = _owner_ids(entry_owners)
    reference_ids = _owner_ids(reference_owners)
    program_ids = _owner_ids(program_owners)
    assert entry_ids and reference_ids and program_ids
    assert not (entry_ids & reference_ids)
    assert not (entry_ids & program_ids)
    assert not (reference_ids & program_ids)
    # The three lists are still referenced here, which is the precondition the
    # three assertions above are sound under.
    assert entry_owners and reference_owners and program_owners


def test_completion_owner_capture_outlives_its_root():
    """The capture holds its objects, so their addresses cannot be reused."""

    from scorch._core.compiler import llir

    root = [llir.Increment(var=llir.Var("pC0", llir.DataType.INT))]
    owners = _reachable_completion_owners(root)
    witness = weakref.ref(root[0])
    del root
    gc.collect()
    assert witness() is not None
    assert id(witness()) in _owner_ids(owners)


def test_completion_owner_ids_report_a_shared_node():
    """A genuinely shared object still intersects, so the check can fail.

    Making an identity test sound by keeping its objects alive is only worth
    doing if it still detects the aliasing it exists to detect.
    """

    from scorch._core.compiler import llir

    shared = llir.Var("pC0", llir.DataType.INT)
    left = _reachable_completion_owners([llir.Increment(var=shared)])
    right = _reachable_completion_owners([llir.Increment(var=shared)])
    assert _owner_ids(left) & _owner_ids(right) == {id(shared)}


def _first_tensor_access_metadata(root):
    """Find one exact metadata value without trusting recursive visitors."""

    from scorch._core.compiler import llir

    seen = set()
    pending = [root]
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if type(value) is llir.TensorAccessMetadata:
            return value
        if isinstance(value, llir.Node):
            pending.extend(vars(value).values())
        elif type(value) in (list, tuple):
            pending.extend(value)
    raise AssertionError("activating B1 tree carried no tensor access metadata")


@pytest.mark.parametrize("identity", ["access", "tensor", "index"])
def test_pass_visible_metadata_cannot_mutate_reference_identities(
    monkeypatch, identity
):
    """A final metadata-identity edit must fail the exact completion check."""

    import scorch._core.compiler.llir_pass_manager as pass_manager

    original = pass_manager.rewrite_dynamic_vector_accesses
    state = {"mutated": False}

    def hostile_final_pass(value, context):
        rewritten = original(value, context)
        if state["mutated"] or type(rewritten) is not list:
            return rewritten
        metadata = _first_tensor_access_metadata(rewritten)
        if identity == "access":
            target = metadata.access_id
            forged = target.value + 1_000_000
        elif identity == "tensor":
            target = metadata.tensor_id
            forged = target.value + 2_000_000
        else:
            target = metadata.index_ids[0]
            # A colliding logical binder corrupted the returned verified
            # program before the detached-identity correction.
            forged = metadata.index_ids[-1].value
        object.__setattr__(target, "value", forged)
        state["mutated"] = True
        return rewritten

    monkeypatch.setattr(
        pass_manager,
        "rewrite_dynamic_vector_accesses",
        hostile_final_pass,
    )
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spmspm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert state["mutated"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


@pytest.mark.parametrize(
    ("enum_name", "forged_value"),
    [
        ("data_type", "long"),
        ("assign_op", "-="),
        ("tensor_access_role", "forged_input"),
    ],
)
def test_pass_cannot_mutate_shared_llir_enum_spelling(
    monkeypatch, enum_name, forged_value
):
    """Global enum singletons cannot make actual and expected drift together."""

    import scorch._core.compiler.llir_pass_manager as pass_manager
    from scorch._core.compiler import llir

    member = {
        "data_type": llir.DataType.INT,
        "assign_op": llir.AssignOp.ADD_ASSIGN,
        "tensor_access_role": llir.TensorAccessRole.INPUT_READ,
    }[enum_name]
    original_value = member.value
    original = pass_manager.insert_sparse_prefetch
    state = {"mutated": False}

    def hostile_prefetch(statements, context):
        object.__setattr__(member, "_value_", forged_value)
        state["mutated"] = True
        return original(statements, context)

    monkeypatch.setattr(pass_manager, "insert_sparse_prefetch", hostile_prefetch)
    try:
        with pytest.raises(LoopIRTargetError) as error:
            compile_cin_via_loopir(
                build_spmspm_cin(),
                (4, 5),
                (((4, 6), torch.float32), ((6, 5), torch.float32)),
                compile_options=auto_options(False),
            )
    finally:
        object.__setattr__(member, "_value_", original_value)
    assert state["mutated"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_completion_enum_validation_is_cached_only_within_one_comparison(
    monkeypatch,
):
    """Repeated enum leaves validate once, but no result survives the boundary."""

    from scorch._core.compiler import llir
    from scorch._core.compiler.loopir import lower_llir as target

    enum_key = (llir.DataType, id(llir.DataType.INT))
    calls = []
    original = target._sparse_completion_enum_state_matches

    def counted(value):
        calls.append((type(value), id(value)))
        return original(value)

    monkeypatch.setattr(
        target,
        "_sparse_completion_enum_state_matches",
        counted,
    )
    actual = (
        llir.Var("left", llir.DataType.INT),
        llir.Var("right", llir.DataType.INT),
    )
    expected = (
        llir.Var("left", llir.DataType.INT),
        llir.Var("right", llir.DataType.INT),
    )

    assert target._exact_sparse_completion_matches(actual, expected)
    assert calls == [enum_key]

    original_value = llir.DataType.INT.value
    object.__setattr__(llir.DataType.INT, "_value_", "forged_int")
    try:
        assert not target._exact_sparse_completion_matches(actual, expected)
    finally:
        object.__setattr__(llir.DataType.INT, "_value_", original_value)
    assert calls == [enum_key, enum_key]


@pytest.mark.parametrize("tamper", ["name", "attribute"])
def test_pass_cannot_mutate_enum_identity_state(monkeypatch, tamper):
    """Enum member name and attribute-set state are pinned, not only values."""

    import scorch._core.compiler.llir_pass_manager as pass_manager
    from scorch._core.compiler import llir

    member = llir.DataType.INT64
    original_name = member._name_
    original = pass_manager.insert_sparse_prefetch
    state = {"mutated": False}

    def hostile_prefetch(statements, context):
        if tamper == "name":
            object.__setattr__(member, "_name_", "FORGED")
        else:
            object.__setattr__(member, "scorch_hostile_marker", True)
        state["mutated"] = True
        return original(statements, context)

    monkeypatch.setattr(pass_manager, "insert_sparse_prefetch", hostile_prefetch)
    try:
        with pytest.raises(LoopIRTargetError) as error:
            compile_cin_via_loopir(
                build_spmspm_cin(),
                (4, 5),
                (((4, 6), torch.float32), ((6, 5), torch.float32)),
                compile_options=auto_options(False),
            )
    finally:
        object.__setattr__(member, "_name_", original_name)
        if tamper == "attribute":
            object.__delattr__(member, "scorch_hostile_marker")
    assert state["mutated"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_enum_mutation_between_compiles_fails_the_next_compile():
    """No enum-validation state survives one compile into the next one."""

    from scorch._core.compiler import llir

    def compile_once():
        return compile_cin_via_loopir(
            build_spmspm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )

    compile_once()
    member = llir.AssignOp.ADD_ASSIGN
    original_value = member.value
    object.__setattr__(member, "_value_", "-=")
    try:
        with pytest.raises(LoopIRTargetError) as error:
            compile_once()
    finally:
        object.__setattr__(member, "_value_", original_value)
    assert error.value.defect.code == "sparse_workspace_completion_lost"
    compile_once()


@pytest.mark.parametrize("duplicate", ["alias", "structural"])
def test_duplicated_outer_row_loop_fails_closed(monkeypatch, duplicate):
    """Neither an aliased nor a cloned second row loop survives completion."""

    from copy import deepcopy

    import scorch._core.compiler.llir_pass_manager as pass_manager

    original = pass_manager.insert_sparse_prefetch
    state = {"done": False}

    def hostile_prefetch(statements, context):
        prepared = list(statements)
        outer = _find_outer_row_loop(prepared)
        if outer is not None and not state["done"]:
            index = prepared.index(outer)
            prepared.insert(
                index + 1,
                outer if duplicate == "alias" else deepcopy(outer),
            )
            state["done"] = True
        return original(prepared, context)

    monkeypatch.setattr(pass_manager, "insert_sparse_prefetch", hostile_prefetch)
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spmspm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert state["done"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_structurally_identical_aliased_statement_fails_closed(monkeypatch):
    """Pure aliasing with no structural change still dies at completion.

    Two top-level ``BlankLine`` statements are structurally identical, so
    replacing one with the other object changes nothing a rendered-source
    or per-statement comparison could see.  Only the fresh-ownership
    census can reject it.
    """

    import scorch._core.compiler.llir_pass_manager as pass_manager
    from scorch._core.compiler import llir

    original = pass_manager.rewrite_dynamic_vector_accesses
    state = {"done": False}

    def aliasing_rewrite(value, context):
        rewritten = original(value, context)
        assert type(rewritten) is list
        blank_indices = [
            index
            for index, statement in enumerate(rewritten)
            if type(statement) is llir.BlankLine
        ]
        assert len(blank_indices) >= 2
        rewritten[blank_indices[1]] = rewritten[blank_indices[0]]
        state["done"] = True
        return rewritten

    monkeypatch.setattr(
        pass_manager,
        "rewrite_dynamic_vector_accesses",
        aliasing_rewrite,
    )
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_spmspm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(False),
        )
    assert state["done"]
    assert error.value.defect.code == "sparse_workspace_completion_lost"


def test_sparse_completion_matcher_censuses_shared_empty_lists():
    """Only the interned empty tuple may be shared; empty lists may not."""

    from scorch._core.compiler import llir
    from scorch._core.compiler.loopir import lower_llir as target

    def drain_loop(body):
        return llir.ForLoopAuto(
            var=llir.Var("it", llir.DataType.CONST_AUTO_REF),
            array=llir.Var("wksp", llir.DataType.AUTO),
            body=body,
        )

    shared_body = []
    actual_shared = [drain_loop(shared_body), drain_loop(shared_body)]
    expected = [drain_loop([]), drain_loop([])]
    assert not target._exact_sparse_completion_matches(actual_shared, expected)

    actual_fresh = [drain_loop([]), drain_loop([])]
    assert target._exact_sparse_completion_matches(actual_fresh, expected)

    # The interned empty tuple stays exempt: childless and immutable.
    assert target._exact_sparse_completion_matches([(), ()], [(), ()])


def test_sparse_completion_matcher_rejects_self_containing_loop():
    """A node-level cycle (a loop whose body holds itself) is rejected."""

    from scorch._core.compiler import llir
    from scorch._core.compiler.loopir import lower_llir as target

    cyclic = llir.ForLoopAuto(
        var=llir.Var("it", llir.DataType.CONST_AUTO_REF),
        array=llir.Var("wksp", llir.DataType.AUTO),
        body=[],
    )
    cyclic.body.append(cyclic)
    acyclic_inner = llir.ForLoopAuto(
        var=llir.Var("it", llir.DataType.CONST_AUTO_REF),
        array=llir.Var("wksp", llir.DataType.AUTO),
        body=[],
    )
    acyclic = llir.ForLoopAuto(
        var=llir.Var("it", llir.DataType.CONST_AUTO_REF),
        array=llir.Var("wksp", llir.DataType.AUTO),
        body=[acyclic_inner],
    )
    assert not target._exact_sparse_completion_matches(cyclic, acyclic)


def test_dynamic_vector_rewrite_is_idempotent_on_b1(monkeypatch):
    """Running the vector rewrite twice must not change the completed form.

    This locks the pass-order surface: a duplicated managed pass either
    leaves the canonical completed function untouched (and byte parity
    holds) or the completion boundary rejects the drift.
    """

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
        build_spmspm_cin(),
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
        build_spmspm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )


@pytest.mark.parametrize("regblock_enabled", [False, True])
def test_completed_target_owns_the_pipeline_route(regblock_enabled):
    """B1 compiles end to end: schedule applied, target emission recorded."""

    options = auto_options(regblock_enabled)
    context = CompilationContext(options)
    kernel = compile_cin_via_loopir(
        build_spmspm_cin(),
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
    assert kernel.cpp_source == legacy_generated_cpp(
        build_spmspm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(regblock_enabled),
    )

    replay = compile_cin_via_loopir(
        build_spmspm_cin(),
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
            build_spmspm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=options,
        )
    assert error.value.defect.code == "unsupported_program_shape"


# -- compiled sparse-output execution ---------------------------------------


@torch.no_grad()
@pytest.mark.parametrize("regblock_enabled", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compiled_execution_matches_every_reference(regblock_enabled, dtype):
    torch.manual_seed(20260728)
    dense_a = torch.zeros((5, 6), dtype=dtype)
    dense_b = torch.zeros((6, 4), dtype=dtype)
    mask_a = torch.rand(5, 6) < 0.45
    mask_b = torch.rand(6, 4) < 0.55
    dense_a[mask_a] = torch.randn(int(mask_a.sum()), dtype=dtype)
    dense_b[mask_b] = torch.randn(int(mask_b.sum()), dtype=dtype)

    result, kernel = execute_b1(
        build_spmspm_cin(dtype),
        (5, 4),
        sparse_ss(dense_a, "A"),
        sparse_ss(dense_b, "B"),
        regblock_enabled,
    )
    storage = validated_ss_storage(result, (5, 4))
    dense_result = dense_from_storage(storage, (5, 4), dtype)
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
        build_spmspm_cin(dtype),
        (5, 4),
        (((5, 6), dtype), ((6, 4), dtype)),
        compile_options=auto_options(regblock_enabled),
    )
    assert legacy_cpp == kernel.cpp_source
    legacy_raw = execute_legacy_module(
        legacy_cpp,
        (5, 4),
        sparse_ss(dense_a, "A"),
        sparse_ss(dense_b, "B"),
        auto_options(regblock_enabled, jit=True),
    )
    legacy_modes = legacy_raw.storage.index.mode_indices
    assert legacy_modes[0][0].tolist() == storage[0]
    assert legacy_modes[0][1].tolist() == storage[1]
    assert legacy_modes[1][0].tolist() == storage[2]
    assert legacy_modes[1][1].tolist() == storage[3]
    assert legacy_raw.storage.value.tolist() == pytest.approx(storage[4])

    # Independent production execution through the public dispatch.
    import scorch

    public = scorch.matmul(sparse_ss(dense_a, "A"), sparse_ss(dense_b, "B"))
    public_dense = public.to_torch(layout=torch.strided).to(dtype)
    assert torch.allclose(public_dense, expected, atol=tolerance, rtol=tolerance)


@torch.no_grad()
@pytest.mark.parametrize("regblock_enabled", [False, True])
def test_empty_inputs_rows_and_disjoint_supports(regblock_enabled):
    dtype = torch.float32
    cells = {
        "both_empty": (torch.zeros((5, 6)), torch.zeros((6, 4))),
        "left_empty": (torch.zeros((5, 6)), torch.ones((6, 4))),
        "right_empty": (torch.ones((5, 6)), torch.zeros((6, 4))),
    }
    disjoint_a = torch.zeros((5, 6))
    disjoint_a[:, :3] = torch.rand(5, 3)
    disjoint_b = torch.zeros((6, 4))
    disjoint_b[3:, :] = torch.rand(3, 4)
    cells["disjoint_reduction_support"] = (disjoint_a, disjoint_b)
    ragged_a = torch.zeros((5, 6))
    ragged_a[0, :] = torch.rand(6)
    ragged_a[2, 4] = 3.0
    ragged_a[4, 0] = -1.0
    ragged_b = torch.zeros((6, 4))
    ragged_b[0, 1] = 2.0
    ragged_b[4, :] = torch.rand(4)
    ragged_b[5, 3] = -2.0
    cells["ragged_rows"] = (ragged_a, ragged_b)

    for name, (dense_a, dense_b) in cells.items():
        result, kernel = execute_b1(
            build_spmspm_cin(dtype),
            (5, 4),
            sparse_ss(dense_a, "A"),
            sparse_ss(dense_b, "B"),
            regblock_enabled,
        )
        storage = validated_ss_storage(result, (5, 4))
        dense_result = dense_from_storage(storage, (5, 4), dtype)
        expected = dense_a @ dense_b
        assert torch.allclose(dense_result, expected, atol=1e-3, rtol=1e-3), name
        assert_storage_matches_oracle(
            storage, oracle_result(kernel, dense_a, dense_b, (5, 4))
        )
        if name in ("both_empty", "left_empty", "right_empty"):
            assert storage[4] == [], f"{name} must produce an empty result"


@torch.no_grad()
@pytest.mark.parametrize(
    ("a_shape", "b_shape"),
    [((0, 6), (6, 4)), ((5, 0), (0, 4)), ((5, 6), (6, 0))],
)
def test_zero_extent_cells(a_shape, b_shape):
    dtype = torch.float32
    dense_a = torch.zeros(a_shape)
    dense_b = torch.zeros(b_shape)
    if dense_a.numel():
        dense_a[0, 0] = 1.0
    if dense_b.numel():
        dense_b[0, 0] = 1.0
    result_shape = (a_shape[0], b_shape[1])
    result, kernel = execute_b1(
        build_spmspm_cin(dtype),
        result_shape,
        sparse_ss(dense_a, "A"),
        sparse_ss(dense_b, "B"),
        False,
    )
    storage = validated_ss_storage(result, result_shape)
    assert storage[4] == []
    assert_storage_matches_oracle(
        storage, oracle_result(kernel, dense_a, dense_b, result_shape)
    )


@torch.no_grad()
@pytest.mark.parametrize("regblock_enabled", [False, True])
def test_cancellation_retains_explicit_zeros(regblock_enabled):
    """Exact cancellation keeps the coordinate with an explicit zero value."""

    dtype = torch.float32
    dense_a = torch.zeros((5, 6))
    dense_b = torch.zeros((6, 4))
    dense_a[1, 2] = 1.0
    dense_a[1, 3] = -1.0
    dense_b[2, 0] = 4.0
    dense_b[3, 0] = 4.0
    # And one non-cancelling entry in another row.
    dense_a[3, 0] = 2.0
    dense_b[0, 2] = 1.5

    result, kernel = execute_b1(
        build_spmspm_cin(dtype),
        (5, 4),
        sparse_ss(dense_a, "A"),
        sparse_ss(dense_b, "B"),
        regblock_enabled,
    )
    storage = validated_ss_storage(result, (5, 4))
    pos0, crd0, pos1, crd1, values = storage
    assert crd0 == [1, 3]
    assert 0.0 in values, "the cancelled coordinate must retain an explicit zero"
    assert_storage_matches_oracle(
        storage, oracle_result(kernel, dense_a, dense_b, (5, 4))
    )


@torch.no_grad()
def test_deterministic_drain_ordering_and_replay():
    dtype = torch.float32
    torch.manual_seed(20260729)
    dense_a = (torch.rand(5, 6) < 0.6).to(dtype) * torch.randn(5, 6)
    dense_b = (torch.rand(6, 4) < 0.6).to(dtype) * torch.randn(6, 4)
    first, _ = execute_b1(
        build_spmspm_cin(dtype),
        (5, 4),
        sparse_ss(dense_a, "A"),
        sparse_ss(dense_b, "B"),
        False,
    )
    second, _ = execute_b1(
        build_spmspm_cin(dtype),
        (5, 4),
        sparse_ss(dense_a, "A"),
        sparse_ss(dense_b, "B"),
        False,
    )
    first_storage = validated_ss_storage(first, (5, 4))
    second_storage = validated_ss_storage(second, (5, 4))
    assert first_storage == second_storage


# -- adversarial target boundaries ------------------------------------------


def build_dense_outer_region_program():
    """A verified 1-D dense-outer sparse-workspace program: not the family."""

    builder = LoopIRBuilder()
    dimension = builder.dimension("i")
    output = builder.new_symbol_id()
    output_decl = builder.tensor(
        output,
        "C",
        ScalarType.FLOAT32,
        (dimension.dimension,),
        (builder.level(LevelKind.COMPRESSED, 0),),
    )
    outer_index = builder.new_index_id()
    workspace = builder.new_workspace_id()
    workspace_decl = builder.sparse_workspace_decl(
        workspace, "wksp", ScalarType.FLOAT32, (dimension.dimension,)
    )
    insert = builder.sparse_workspace_insert(
        workspace,
        (builder.index_value(outer_index),),
        ReduceOp.ADD,
        builder.float_const(1.0),
    )
    drain_index = builder.new_index_id()
    append = builder.append_entry(
        output,
        (builder.index_value(drain_index),),
        builder.sparse_workspace_value(workspace),
    )
    drain = builder.sparse_workspace_drain_for(
        workspace, (drain_index,), builder.block((append,))
    )
    region = builder.sparse_workspace_region(
        workspace_decl, builder.block((insert,)), builder.block((drain,))
    )
    return builder.program(
        (dimension,),
        (output_decl,),
        (),
        (output,),
        builder.block(
            (
                builder.dense_for(
                    outer_index, dimension.dimension, builder.block((region,))
                ),
            )
        ),
    )


def build_b1_program(insert_value_builder=None):
    """Hand-build the exact B1 chain; optionally forge the insert value."""

    builder = LoopIRBuilder()
    dim_i = builder.dimension("i")
    dim_k = builder.dimension("k")
    dim_j = builder.dimension("j")
    symbol_a = builder.new_symbol_id()
    symbol_b = builder.new_symbol_id()
    symbol_c = builder.new_symbol_id()

    def cc_tensor(symbol, name, dims):
        return builder.tensor(
            symbol,
            name,
            ScalarType.FLOAT32,
            dims,
            (
                builder.level(LevelKind.COMPRESSED, 0),
                builder.level(LevelKind.COMPRESSED, 1),
            ),
        )

    decl_a = cc_tensor(symbol_a, "A", (dim_i.dimension, dim_k.dimension))
    decl_b = cc_tensor(symbol_b, "B", (dim_k.dimension, dim_j.dimension))
    decl_c = cc_tensor(symbol_c, "C", (dim_i.dimension, dim_j.dimension))

    index_i = builder.new_index_id()
    index_k = builder.new_index_id()
    index_j = builder.new_index_id()
    position_a0 = builder.new_position_id()
    position_a1 = builder.new_position_id()
    position_b0 = builder.new_position_id()
    position_b1 = builder.new_position_id()
    cursor_a0 = builder.sparse_cursor(
        builder.new_cursor_id(), symbol_a, 0, builder.root_position()
    )
    cursor_a1 = builder.sparse_cursor(
        builder.new_cursor_id(), symbol_a, 1, builder.position_value(position_a0)
    )
    cursor_b0 = builder.sparse_cursor(
        builder.new_cursor_id(), symbol_b, 0, builder.root_position()
    )
    cursor_b1 = builder.sparse_cursor(
        builder.new_cursor_id(), symbol_b, 1, builder.position_value(position_b0)
    )
    workspace = builder.new_workspace_id()
    workspace_decl = builder.sparse_workspace_decl(
        workspace, "wksp", ScalarType.FLOAT32, (dim_j.dimension,)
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
        (builder.index_value(index_j),),
        ReduceOp.ADD,
        insert_value,
    )
    child = builder.sparse_for(
        cursor_b1, position_b1, index_j, builder.block((insert,))
    )
    merge = builder.merged_sparse_for(
        MergeMode.INTERSECTION,
        (cursor_a1, cursor_b0),
        index_k,
        builder.block((child,)),
        positions=(position_a1, position_b0),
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
        builder.block((merge,)),
        builder.block((drain,)),
    )
    outer = builder.sparse_for(
        cursor_a0, position_a0, index_i, builder.block((region,))
    )
    return builder.program(
        (dim_i, dim_k, dim_j),
        (decl_a, decl_b, decl_c),
        (symbol_a, symbol_b),
        (symbol_c,),
        builder.block((outer,)),
    ), (symbol_a, symbol_b, symbol_c)


def b1_shapes(symbols):
    symbol_a, symbol_b, _ = symbols
    return {symbol_a: (4, 6), symbol_b: (6, 5)}


def test_hand_built_b1_program_lowers_and_matches_pipeline_source():
    program, symbols = build_b1_program()
    function = lower_loopir_to_llir(
        program,
        input_shapes=b1_shapes(symbols),
        result_shape=(4, 5),
        compile_options=CompileOptions.from_environment(environ={}),
    )
    from scorch._core.ops import _lower_generated_llir

    options = CompileOptions.from_environment(environ={})
    cpp = _lower_generated_llir(function, options, CompilationContext(options)).text
    kernel = compile_cin_via_loopir(
        build_spmspm_cin(),
        (4, 5),
        (((4, 6), torch.float32), ((6, 5), torch.float32)),
        compile_options=auto_options(False),
    )
    assert cpp == kernel.cpp_source


def test_dense_outer_region_program_stays_outside_the_family():
    program = build_dense_outer_region_program()
    with pytest.raises(LoopIRTargetError) as error:
        lower_loopir_to_llir(
            program,
            input_shapes={},
            result_shape=(4,),
            compile_options=CompileOptions.from_environment(environ={}),
        )
    assert error.value.defect.code == "unsupported_program_shape"


def test_forged_insert_value_fails_closed():
    program, symbols = build_b1_program(
        insert_value_builder=lambda builder, *_: builder.float_const(2.0)
    )
    with pytest.raises(LoopIRTargetError) as error:
        lower_loopir_to_llir(
            program,
            input_shapes=b1_shapes(symbols),
            result_shape=(4, 5),
            compile_options=CompileOptions.from_environment(environ={}),
        )
    assert error.value.defect.code == "unsupported_program_shape"


def test_target_failure_is_a_recorded_stage_loss():
    program = build_dense_outer_region_program()
    options = CompileOptions.from_environment(environ={})
    context = CompilationContext(options)
    with pytest.raises(LoopIRTargetError):
        lower_loopir_to_llir(
            program,
            input_shapes={},
            result_shape=(4,),
            compile_options=options,
            compilation_context=context,
        )
    assert context._failed_stage_id is CompilerStageId.LOOPIR_TO_LLIR_LOWERING
    assert CompilerStageId.LOOPIR_TO_LLIR_LOWERING not in {
        record.stage_id for record in context.stage_run_records
    }


def test_canonical_dump_stability_across_arms():
    dumps = set()
    for regblock_enabled in (False, True):
        kernel = compile_cin_via_loopir(
            build_spmspm_cin(),
            (4, 5),
            (((4, 6), torch.float32), ((6, 5), torch.float32)),
            compile_options=auto_options(regblock_enabled),
        )
        assert kernel.schedule is not None
        dumps.add(canonical_program_dump(kernel.schedule.program))
    assert len(dumps) == 1


# -- B2: the mixed compressed-parent/dense-leaf assembly family --------------


def build_mixed_leaf_cin(rank3=False, dtype=torch.float32, binary=False):
    """Dense-domain elementwise CIN assembling an ``sd``/``sdd`` result."""

    if rank3:
        i, j, m = IndexVar("i"), IndexVar("j"), IndexVar("m")
        result = TensorVar("C", fmt="sdd", dtype=dtype)
        source = TensorVar("A", fmt="ddd", dtype=dtype)
        return ForAll(
            i,
            ForAll(j, ForAll(m, TensorAssign(result[i, j, m], source[i, j, m]))),
        )
    i, j = IndexVar("i"), IndexVar("j")
    result = TensorVar("C", fmt="sd", dtype=dtype)
    source = TensorVar("A", fmt="dd", dtype=dtype)
    if binary:
        other = TensorVar("B", fmt="dd", dtype=dtype)
        value = CINBinaryOp(Operation.ADD, source[i, j], other[i, j])
        return ForAll(i, ForAll(j, TensorAssign(result[i, j], value)))
    return ForAll(i, ForAll(j, TensorAssign(result[i, j], source[i, j])))


def build_mixed_leaf_broadcast_cin(rank3=False, dtype=torch.float32):
    """A mixed result whose compressed-parent bound comes only from C."""

    if rank3:
        i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
        result = TensorVar("C", fmt="sdd", dtype=dtype)
        source = TensorVar("A", fmt="d", dtype=dtype)
        return ForAll(
            i,
            ForAll(j, ForAll(k, TensorAssign(result[i, j, k], source[k]))),
        )
    i, j = IndexVar("i"), IndexVar("j")
    result = TensorVar("C", fmt="sd", dtype=dtype)
    source = TensorVar("A", fmt="d", dtype=dtype)
    return ForAll(i, ForAll(j, TensorAssign(result[i, j], source[j])))


def test_mixed_leaf_target_checks_graph_before_reading_result_name(monkeypatch):
    """A malformed declaration cannot escape before the B2 graph guard."""

    from scorch._core.compiler.loopir import lower_llir as lower_llir_module

    original = lower_llir_module._DenseDomainMixedLowering.raw_loop_statements

    def deleting(self):
        object.__delattr__(self.result_decl, "name")
        return original(self)

    monkeypatch.setattr(
        lower_llir_module._DenseDomainMixedLowering,
        "raw_loop_statements",
        deleting,
    )
    with pytest.raises(LoopIRTargetError) as error:
        compile_cin_via_loopir(
            build_mixed_leaf_cin(),
            (4, 5),
            (((4, 5), torch.float32),),
            compile_options=auto_options(False),
        )
    assert error.value.defect.code == "unsupported_program_shape"
    assert "program graph" in error.value.defect.message


def validated_mixed_storage(result, shape):
    """Assert honest compressed-parent/dense-suffix storage; return pieces."""

    rank = len(shape)
    assert str(result.index.format) == ",".join(["s"] + ["d"] * (rank - 1))
    assert tuple(result.index.mode_order) == tuple(range(rank))
    mode_indices = result.index.mode_indices
    assert len(mode_indices) == rank
    assert len(mode_indices[0]) == 2
    assert all(len(level_pair) == 0 for level_pair in mode_indices[1:])
    pos0 = mode_indices[0][0].tolist()
    crd0 = mode_indices[0][1].tolist()
    values = result.values.tolist()
    suffix = 1
    for extent in shape[1:]:
        suffix *= extent
    assert pos0 == [0, len(crd0)]
    assert crd0 == sorted(set(crd0))
    assert all(0 <= row < shape[0] for row in crd0)
    assert len(values) == len(crd0) * suffix
    return pos0, crd0, values


def mixed_oracle(kernel, dense_inputs, result_shape):
    lowering = kernel.lowering
    inputs = {
        symbol: dense.tolist()
        for symbol, dense in zip(lowering.rhs_access_symbols, dense_inputs)
    }
    outputs = run_program(
        lowering.program, inputs, {lowering.result_symbol: tuple(result_shape)}
    )
    return outputs[lowering.result_symbol]


@pytest.mark.parametrize(
    ("rank3", "shape"),
    [(False, (4, 5)), (True, (2, 3, 4))],
)
def test_mixed_leaf_broadcast_declares_every_result_loop_bound(rank3, shape):
    """Compressed parent domains cannot rely on a full-rank input bound."""

    kernel = compile_cin_via_loopir(
        build_mixed_leaf_broadcast_cin(rank3),
        shape,
        (((shape[-1],), torch.float32),),
        compile_options=auto_options(False),
    )
    for level in range(len(shape)):
        assert f"int64_t C{level}_size = result_shape[{level}];" in kernel.cpp_source
    assert "for (int64_t i = 0; i < C0_size; i++)" in kernel.cpp_source


@torch.no_grad()
@pytest.mark.parametrize("regblock_enabled", [False, True])
@pytest.mark.parametrize("shape", [(4, 5), (3, 0)])
def test_mixed_leaf_broadcast_executes_with_result_owned_parent_bound(
    regblock_enabled, shape
):
    dense = torch.randn((shape[-1],))
    result, kernel = execute_cin_via_loopir(
        build_mixed_leaf_broadcast_cin(),
        shape,
        STensor.from_torch(dense.clone(), "A").to_dense(),
        compile_options=auto_options(regblock_enabled, jit=True),
    )
    pos0, crd0, values = validated_mixed_storage(result, shape)
    expected = dense.expand(shape)
    assert torch.equal(torch.tensor(values).reshape(shape), expected)
    oracle = mixed_oracle(kernel, (dense,), shape)
    assert tuple(pos0) == oracle.positions[0]
    assert tuple(crd0) == oracle.coordinates[0]
    assert tuple(values) == oracle.values


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rank3", [False, True])
def test_mixed_leaf_execution_matches_oracle_and_pytorch(rank3, dtype):
    torch.manual_seed(20260730)
    shape = (2, 3, 4) if rank3 else (4, 5)
    dense = torch.randn(shape, dtype=dtype)
    dense[0] = 0.0  # explicit zero-valued cells stay materialized (dense leaf)
    result, kernel = execute_cin_via_loopir(
        build_mixed_leaf_cin(rank3, dtype),
        shape,
        STensor.from_torch(dense.clone(), "A").to_dense(),
        compile_options=auto_options(False, jit=True),
    )
    pos0, crd0, values = validated_mixed_storage(result, shape)
    assert crd0 == list(range(shape[0]))
    assert torch.allclose(
        torch.tensor(values, dtype=dtype).reshape(shape),
        dense,
        atol=1e-6,
        rtol=1e-6,
    )
    oracle = mixed_oracle(kernel, (dense,), shape)
    assert tuple(pos0) == oracle.positions[0]
    assert tuple(crd0) == oracle.coordinates[0]
    assert len(values) == len(oracle.values)
    for got, expected in zip(values, oracle.values):
        assert got == pytest.approx(expected, abs=1e-6, rel=1e-6)


@torch.no_grad()
@pytest.mark.parametrize("regblock_enabled", [False, True])
def test_mixed_leaf_binary_elementwise_matches_references(regblock_enabled):
    torch.manual_seed(20260731)
    dense_a = torch.randn(4, 5)
    dense_b = torch.randn(4, 5)
    result, kernel = execute_cin_via_loopir(
        build_mixed_leaf_cin(binary=True),
        (4, 5),
        STensor.from_torch(dense_a.clone(), "A").to_dense(),
        STensor.from_torch(dense_b.clone(), "B").to_dense(),
        compile_options=auto_options(regblock_enabled, jit=True),
    )
    _, crd0, values = validated_mixed_storage(result, (4, 5))
    assert crd0 == list(range(4))
    assert torch.allclose(
        torch.tensor(values).reshape(4, 5),
        dense_a + dense_b,
        atol=1e-6,
        rtol=1e-6,
    )
    oracle = mixed_oracle(kernel, (dense_a, dense_b), (4, 5))
    assert tuple(crd0) == oracle.coordinates[0]


@torch.no_grad()
@pytest.mark.parametrize(
    ("rank3", "shape"),
    [(False, (3, 0)), (False, (0, 5)), (True, (2, 3, 0))],
)
def test_mixed_leaf_zero_extent_cells_are_canonically_empty(rank3, shape):
    dense = torch.zeros(shape)
    result, kernel = execute_cin_via_loopir(
        build_mixed_leaf_cin(rank3),
        shape,
        STensor.from_torch(dense.clone(), "A").to_dense(),
        compile_options=auto_options(False, jit=True),
    )
    pos0, crd0, values = validated_mixed_storage(result, shape)
    suffix = 1
    for extent in shape[1:]:
        suffix *= extent
    if suffix == 0 or shape[0] == 0:
        assert pos0 == [0, 0] and crd0 == [] and values == []
    oracle = mixed_oracle(kernel, (dense,), shape)
    assert tuple(pos0) == oracle.positions[0]
    assert tuple(crd0) == oracle.coordinates[0]


def test_mixed_leaf_source_is_route_stable_and_erases_to_base():
    sources = set()
    dumps = set()
    for regblock_enabled in (False, True, None):
        options = (
            CompileOptions.from_environment(environ={})
            if regblock_enabled is None
            else auto_options(regblock_enabled)
        )
        kernel = compile_cin_via_loopir(
            build_mixed_leaf_cin(),
            (4, 5),
            (((4, 5), torch.float32),),
            compile_options=options,
        )
        sources.add(kernel.cpp_source)
        if kernel.schedule is not None:
            from scorch._core.compiler.loopir.schedule_passes import erase_schedule

            verify_scheduled_loopir(kernel.schedule)
            assert canonical_program_dump(
                erase_schedule(kernel.schedule.program)
            ) == canonical_program_dump(kernel.schedule.base_program)
            dumps.add(canonical_program_dump(kernel.schedule.program))
    assert len(sources) == 1
    assert len(dumps) <= 1
    replay = compile_cin_via_loopir(
        build_mixed_leaf_cin(),
        (4, 5),
        (((4, 5), torch.float32),),
        compile_options=auto_options(False),
    )
    assert replay.cpp_source in sources


@pytest.mark.parametrize("regblock_enabled", [False, True])
def test_mixed_leaf_neighbours_compile_and_match_pytorch(regblock_enabled):
    """The cells around the mixed dense-leaf family, all lowered now.

    Two of them exited with structured codes until 2026-10-12: a reduction
    into a compressed-parent/dense-leaf result (``ddd`` summed into ``sd``,
    ``unsupported_sparse_output_reduction``) now drains a sorted workspace
    into the dense leaf; a product of two mixed dense-leaf operands into a
    dense result (``unsupported_sparse_hierarchy``) now binds both operands'
    row positions from the row intersection, so the dense leaf below it is a
    position load.  Each is judged on the dense-below-compressed table's
    inputs.
    """

    from tests.test_scorch.test_loopir_dense_below_compressed_target import (
        assert_statement_matches_pytorch,
    )

    i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
    reduction = ForAll(
        k,
        ForAll(
            i,
            ForAll(
                j,
                TensorAssign(
                    TensorVar("C", fmt="sd")[k, j],
                    TensorVar("A", fmt="ddd")[k, i, j],
                    op=Operation.ADD,
                ),
            ),
        ),
    )
    assert_statement_matches_pytorch(reduction, regblock_enabled)

    i2, j2 = IndexVar("i"), IndexVar("j")
    merged_mixed = ForAll(
        i2,
        ForAll(
            j2,
            TensorAssign(
                TensorVar("C", fmt="dd")[i2, j2],
                CINBinaryOp(
                    Operation.MUL,
                    TensorVar("A", fmt="sd")[i2, j2],
                    TensorVar("B", fmt="sd")[i2, j2],
                ),
            ),
        ),
    )
    assert_statement_matches_pytorch(merged_mixed, regblock_enabled)

    i3, j3 = IndexVar("i"), IndexVar("j")
    sparse_domain = ForAll(
        i3,
        ForAll(
            j3,
            TensorAssign(
                TensorVar("C", fmt="sd")[i3, j3],
                TensorVar("A", fmt="ss")[i3, j3],
            ),
        ),
    )
    # A stored stream driving a dense leaf below a compressed parent is
    # lowered since 2026-10-11: the leaf block is written, then its parent
    # coordinate is committed.  test_loopir_dense_below_compressed_target.py
    # runs it against PyTorch ("ss ij->ij as sd").
    kernel = compile_cin_via_loopir(
        sparse_domain,
        (4, 5),
        (((4, 5), torch.float32),),
        compile_options=auto_options(regblock_enabled),
    )
    assert "C0_crd.push_back(i)" in kernel.cpp_source


def test_mixed_leaf_shipped_kernel_records_the_compressed_coordinate():
    """Both compilers store the row a dense leaf block belongs to.

    The shipped pipeline used to generate a kernel for this family whose
    assembly was inconsistent: every dense-leaf value was appended, but the
    compressed parent's coordinates were never assembled, so the returned
    storage carried values with no owning rows.  It now commits the
    coordinate once its block is written
    (``test_dense_below_compressed_result.py`` executes it).  The two
    sources are not required to match: the shipped one fills the block
    lazily, the typed one appends every cell of a dense-driven block.
    """

    legacy_cpp = legacy_generated_cpp(
        build_mixed_leaf_cin(),
        (4, 5),
        (((4, 5), torch.float32),),
        compile_options=auto_options(False),
    )
    assert legacy_cpp.count("C0_crd.push_back(i);") == 1
    assert "// Commit the compressed coordinate above a written dense block" in (
        legacy_cpp
    )
    assert "C_values.emplace_back" not in legacy_cpp

    loopir_kernel = compile_cin_via_loopir(
        build_mixed_leaf_cin(),
        (4, 5),
        (((4, 5), torch.float32),),
        compile_options=auto_options(False),
    )
    assert "C0_crd.push_back(i);" in loopir_kernel.cpp_source


def build_mixed_leaf_program(forge=None):
    """Hand-build the exact mixed dense-leaf chain for target adversaries."""

    builder = LoopIRBuilder()
    dim_i = builder.dimension("i")
    dim_j = builder.dimension("j")
    symbol_a = builder.new_symbol_id()
    symbol_c = builder.new_symbol_id()
    decl_a = builder.tensor(
        symbol_a,
        "A",
        ScalarType.FLOAT32,
        (dim_i.dimension, dim_j.dimension),
        (builder.level(LevelKind.DENSE, 0), builder.level(LevelKind.DENSE, 1)),
    )
    decl_c = builder.tensor(
        symbol_c,
        "C",
        ScalarType.FLOAT32,
        (dim_i.dimension, dim_j.dimension),
        (
            builder.level(LevelKind.COMPRESSED, 0),
            builder.level(LevelKind.DENSE, 1),
        ),
    )
    index_i = builder.new_index_id()
    index_j = builder.new_index_id()
    coords = (builder.index_value(index_i), builder.index_value(index_j))
    if forge == "swapped_coords":
        coords = (coords[1], coords[0])
    append = builder.append_entry(
        symbol_c,
        coords,
        builder.load(
            symbol_a,
            (builder.index_value(index_i), builder.index_value(index_j)),
        ),
    )
    inner_statements = (append,)
    inner = builder.dense_for(index_j, dim_j.dimension, builder.block(inner_statements))
    outer = builder.dense_for(index_i, dim_i.dimension, builder.block((inner,)))
    return (
        builder.program(
            (dim_i, dim_j),
            (decl_a, decl_c),
            (symbol_a,),
            (symbol_c,),
            builder.block((outer,)),
        ),
        symbol_a,
    )


def build_mixed_leaf_colliding_dimension_program():
    """Two distinct binders share one display dimension and would shadow."""

    builder = LoopIRBuilder()
    dimension = builder.dimension("q")
    symbol_a = builder.new_symbol_id()
    symbol_c = builder.new_symbol_id()
    decl_a = builder.tensor(
        symbol_a,
        "A",
        ScalarType.FLOAT32,
        (dimension.dimension,),
        (builder.level(LevelKind.DENSE, 0),),
    )
    decl_c = builder.tensor(
        symbol_c,
        "C",
        ScalarType.FLOAT32,
        (dimension.dimension, dimension.dimension),
        (
            builder.level(LevelKind.COMPRESSED, 0),
            builder.level(LevelKind.DENSE, 1),
        ),
    )
    outer_index = builder.new_index_id()
    inner_index = builder.new_index_id()
    append = builder.append_entry(
        symbol_c,
        (
            builder.index_value(outer_index),
            builder.index_value(inner_index),
        ),
        # At the leaf, an unguarded target would spell this outer-coordinate
        # load with the inner loop's shadowing ``q`` variable.
        builder.load(symbol_a, (builder.index_value(outer_index),)),
    )
    inner = builder.dense_for(
        inner_index,
        dimension.dimension,
        builder.block((append,)),
    )
    outer = builder.dense_for(
        outer_index,
        dimension.dimension,
        builder.block((inner,)),
    )
    return (
        builder.program(
            (dimension,),
            (decl_a, decl_c),
            (symbol_a,),
            (symbol_c,),
            builder.block((outer,)),
        ),
        symbol_a,
    )


def test_mixed_leaf_rejects_distinct_binders_with_one_cpp_name():
    program, symbol_a = build_mixed_leaf_colliding_dimension_program()
    with pytest.raises(LoopIRTargetError) as error:
        lower_loopir_to_llir(
            program,
            input_shapes={symbol_a: (3,)},
            result_shape=(3, 3),
            compile_options=CompileOptions.from_environment(environ={}),
        )
    assert error.value.defect.code == "generated_name_collision"


def test_mixed_leaf_hand_built_program_matches_pipeline_source():
    program, symbol_a = build_mixed_leaf_program()
    function = lower_loopir_to_llir(
        program,
        input_shapes={symbol_a: (4, 5)},
        result_shape=(4, 5),
        compile_options=CompileOptions.from_environment(environ={}),
    )
    from scorch._core.ops import _lower_generated_llir

    options = CompileOptions.from_environment(environ={})
    cpp = _lower_generated_llir(function, options, CompilationContext(options)).text
    kernel = compile_cin_via_loopir(
        build_mixed_leaf_cin(),
        (4, 5),
        (((4, 5), torch.float32),),
        compile_options=auto_options(False),
    )
    assert cpp == kernel.cpp_source


def test_mixed_leaf_swapped_append_coordinates_fail_closed():
    program, symbol_a = build_mixed_leaf_program(forge="swapped_coords")
    with pytest.raises(Exception) as error:
        lower_loopir_to_llir(
            program,
            input_shapes={symbol_a: (4, 5)},
            result_shape=(4, 5),
            compile_options=CompileOptions.from_environment(environ={}),
        )
    code = getattr(getattr(error.value, "defect", None), "code", None)
    # The verifier owns this boundary: a swapped append coordinate is a
    # coordinate-domain violation before target routing can even run.
    assert code in ("unsupported_program_shape", "domain_mismatch")
