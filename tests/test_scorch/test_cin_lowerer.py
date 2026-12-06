from dataclasses import FrozenInstanceError
from typing import Iterable, cast

import pytest
import torch

from scorch._core.compiler import llir  # type: ignore[import-untyped]
from scorch._core.compiler.cin import (
    CIN,
    ForAll,
    IndexStmt,
    IndexVar,
    Operation,
    PostOp,
    PostOps,
    TensorAssign,
    TensorVar,
    Where,
    Workspace,
)
from scorch._core.compiler.cin_lowerer import CINLowerer, _torch_cpp_kernel_abi
from scorch._core.compiler.codegen import (  # type: ignore[import-untyped]
    KERNEL_INTERFACE_HEADING,
    LLIRLowerer,
)
from scorch._core.compiler.diagnostics import (
    CodegenError,
    CompilerInvariantError,
    UnsupportedFeature,
    VerificationError,
)
from scorch._core.compiler.iterator import (  # type: ignore[import-untyped]
    ModeIterator,
    collect_mode_position_arrays,
    match_mode_position_access,
    match_mode_position_begin,
    match_mode_position_bounds,
)
from scorch._core.compiler.llir_traversal import (
    LLIRRewriter,
    LLIRTraversalContext,
    LLIRTraversalError,
    LLIRWalker,
)
from scorch._core.compiler.parallel_marking_pass import (  # type: ignore[import-untyped]
    ParallelWorkspacePoolSpec,
    apply_parallel_policy,
    atomic_work_stealing_prelude,
    attach_serial_workspace_pools,
    find_sparse_pos_array,
    has_sparse_inner_loop,
    typed_thread_policy_factory,
)
from scorch._core.compiler.scheduler import (  # type: ignore[import-untyped]
    Scheduler,
    regblock_force,
)
from scorch._core.compiler.torch_cpp_abi import (  # type: ignore[import-untyped]
    KernelTensorABI,
    ResultTensorAssembler,
    TorchCppKernelABI,
    input_level_array,
    input_values,
    mode_position_length,
    result_array_data,
    result_array_empty,
    result_array_from_vector,
)
from scorch._core.format import LevelType  # type: ignore[import-untyped]
from tests.test_scorch.generated_kernel_support import without_push_pop_macro
from tests.test_scorch.result_array_support import (
    assert_helper_call,
    assert_kernel_call,
    assert_result_array_owner,
    assert_result_array_pointer,
)


class UnknownCIN(CIN):
    pass


class UnknownIndexStmt(IndexStmt):
    pass


def _result_tensor_assembler(
    tensor_var: TensorVar,
    *,
    known_nnz_var: str | None = None,
    exact_dense_parent_positions: bool = False,
    reserve_hint_var: str | None = None,
) -> ResultTensorAssembler:
    return ResultTensorAssembler(
        name=tensor_var.get_name(),
        level_types=tuple(tensor_var.get_level_types()),
        dtype=tensor_var.dtype,
        known_nnz_var=known_nnz_var,
        exact_dense_parent_positions=exact_dense_parent_positions,
        reserve_hint_var=reserve_hint_var,
    )


def _kernel_tensor_abi(tensor_var: TensorVar) -> KernelTensorABI:
    level_types = tuple(tensor_var.get_level_types())
    return KernelTensorABI(
        name=tensor_var.get_name(),
        level_types=level_types,
        mode_order=tuple(tensor_var.get_mode_order() or tuple(range(len(level_types)))),
        shape=tuple(tensor_var.shape or ()),
        dtype=tensor_var.dtype,
    )


def _build_all_coo_transform_loop() -> llir.ForLoop:
    return llir.ForLoop(
        init=llir.VarInit(
            llir.Var("pMask0", llir.DataType.INT),
            llir.Literal(0),
        ),
        cond=llir.BinOp(
            "<",
            llir.Var("pMask0", llir.DataType.INT),
            llir.Var("pMask0_end", llir.DataType.INT),
        ),
        update=llir.Assign(
            llir.Var("pMask0", llir.DataType.INT),
            llir.Var("pMask1_end", llir.DataType.INT),
        ),
        body=[
            llir.VarInit(
                llir.Var("r", llir.DataType.INT),
                llir.ArrayAccess(
                    array=llir.Var("Mask0_crd", llir.DataType.PTR_INT),
                    index=llir.Var("pMask0", llir.DataType.INT),
                ),
            )
        ],
    )


# The tensors the loops built here belong to: the transform is told the statement's
# tensor names and recognises a position variable (pMask0, pSampled1) by them.
_ALL_COO_TENSOR_NAMES = ("Sampled", "Mask")


def _all_coo_transform_coordinate_read(
    *, scalar_accumulator: bool, source: llir.ForLoop | None = None
) -> tuple[llir.ForLoop, llir.VarInit, llir.ArrayAccess]:
    lowerer = CINLowerer()
    lowerer._used_scalar_accum = scalar_accumulator
    transformed = lowerer._transform_coo_loop_for_openmp(
        [source if source is not None else _build_all_coo_transform_loop()],
        _ALL_COO_TENSOR_NAMES,
    )
    parallel_loop = next(
        cast(llir.ForLoop, statement)
        for statement in transformed
        if type(statement) is llir.ForLoop
        and cast(llir.ForLoop, statement).omp_parallel_for
    )
    initializer = next(
        cast(llir.VarInit, statement)
        for statement in parallel_loop.body
        if type(statement) is llir.VarInit
        and cast(llir.VarInit, statement).var.name == "r"
    )
    assert type(initializer.value) is llir.ArrayAccess
    return parallel_loop, initializer, cast(llir.ArrayAccess, initializer.value)


def _build_all_coo_transform_loop_with_output_write(
    *,
    output_type: llir.DataType = llir.DataType.STD_VECTOR_FLOAT32,
    is_ptr: bool = False,
    is_restrict: bool = False,
) -> llir.ForLoop:
    source = _build_all_coo_transform_loop()
    source.body.append(
        llir.Assign(
            var=llir.ArrayAccess(
                array=llir.Var(
                    "Sampled_values",
                    output_type,
                    is_ptr=is_ptr,
                    is_restrict=is_restrict,
                ),
                index=llir.Var("pSampled1", llir.DataType.INT),
            ),
            value=llir.Var("_accum", llir.DataType.FLOAT32),
        )
    )
    return source


def _all_coo_transform_end_bound(
    *, source: llir.ForLoop | None = None
) -> tuple[llir.ForLoop, llir.VarInit, llir.Add]:
    lowerer = CINLowerer()
    lowerer._used_scalar_accum = True
    transformed = lowerer._transform_coo_loop_for_openmp(
        [source if source is not None else _build_all_coo_transform_loop()],
        _ALL_COO_TENSOR_NAMES,
    )
    parallel_loop = next(
        cast(llir.ForLoop, statement)
        for statement in transformed
        if type(statement) is llir.ForLoop
        and cast(llir.ForLoop, statement).omp_parallel_for
    )
    initializer = next(
        cast(llir.VarInit, statement)
        for statement in parallel_loop.body
        if type(statement) is llir.VarInit
        and cast(llir.VarInit, statement).var.name == "pMask1_end"
    )
    assert type(initializer.value) is llir.Add
    return parallel_loop, initializer, cast(llir.Add, initializer.value)


def _build_activating_all_coo_sddmm() -> ForAll:
    row, column, reduction = IndexVar("r"), IndexVar("c"), IndexVar("q")
    result = TensorVar("Sampled", fmt="oo")
    mask = TensorVar("Mask", fmt="oo")
    query = TensorVar("Query", fmt="dd")
    key = TensorVar("Key", fmt="dd")
    assignment = TensorAssign(
        result[row, column],
        mask[row, column] * query[row, reduction] * key[column, reduction],
        op=Operation.ADD,
    )
    return cast(
        ForAll,
        Scheduler.auto_schedule(
            ForAll(row, ForAll(column, ForAll(reduction, assignment)))
        ),
    )


def _build_outer_workspace_statement(
    result_format: str,
    dtype: torch.dtype = torch.float32,
) -> tuple[Where, TensorVar]:
    row, reduction, column = IndexVar("r"), IndexVar("q"), IndexVar("c")
    result = TensorVar("Result", fmt=result_format, dtype=dtype)
    left = TensorVar("Left", fmt="ds", mode_order=[1, 0], dtype=dtype)
    right = TensorVar("Right", fmt="ds", dtype=dtype)
    workspace = Workspace("wksp", dim=2, dtype=dtype)
    return (
        Where(
            producer=ForAll(
                reduction,
                ForAll(
                    row,
                    ForAll(
                        column,
                        TensorAssign(
                            workspace[row, column],
                            left[row, reduction] * right[reduction, column],
                            op=Operation.ADD,
                        ),
                    ),
                ),
            ),
            consumer=ForAll(
                row,
                ForAll(
                    column,
                    TensorAssign(result[row, column], workspace[row, column]),
                ),
            ),
        ),
        result,
    )


def _assert_workspace_pair_read(
    value: llir.Expr,
    expected_member: str,
    expected_index: int | None,
) -> llir.Var:
    if expected_index is None:
        assert type(value) is llir.MemberAccess
        member_access = cast(llir.MemberAccess, value)
    else:
        assert type(value) is llir.ArrayAccess
        array_access = cast(llir.ArrayAccess, value)
        assert array_access.tensor_access is None
        assert type(array_access.index) is llir.Literal
        literal = cast(llir.Literal, array_access.index)
        assert literal.value == expected_index
        assert literal.data_type is llir.DataType.INT64
        assert type(array_access.array) is llir.MemberAccess
        member_access = cast(llir.MemberAccess, array_access.array)

    assert member_access.member == expected_member
    assert type(member_access.base) is llir.Var
    base = cast(llir.Var, member_access.base)
    assert base.name == "it"
    assert base.type is llir.DataType.CONST_AUTO_REF
    assert base.tensor_access is None
    return base


def _assert_vector_move_initialization(
    statement: llir.Stmt,
    *,
    target_name: str,
    vector_name: str,
    vector_type: llir.DataType,
) -> llir.FunctionCall:
    """``::scorch_array <target> = ::scorch_array_from_vector(scorch_call,
    std::move(<vector>));``; returns the ``std::move`` call."""

    assert type(statement) is llir.VarInit
    initializer = cast(llir.VarInit, statement)
    assert initializer.var.name == target_name
    assert initializer.var.type is llir.DataType.SCORCH_ARRAY
    _, (moved,) = assert_helper_call(
        initializer.value, "::scorch_array_from_vector", (), 1
    )
    assert type(moved) is llir.FunctionCall
    move = cast(llir.FunctionCall, moved)
    assert move.name == "std::move"
    assert move.template_args == ()
    assert type(move.args) is tuple
    assert len(move.args) == 1
    assert type(move.args[0]) is llir.Var
    vector = cast(llir.Var, move.args[0])
    assert vector.name == vector_name
    assert vector.type is vector_type
    assert vector.tensor_access is None
    return move


def _assert_array_data_call(
    expression: llir.Expr,
    data_type: llir.DataType,
) -> llir.MemberCall:
    """``<array>.data<T>()``: a result array's first element."""

    assert type(expression) is llir.MemberCall
    call = cast(llir.MemberCall, expression)
    assert call.member == "data"
    assert type(call.template_args) is tuple
    assert call.template_args == (data_type,)
    assert type(call.args) is tuple
    assert call.args == ()
    return call


def _assert_vector_member_call(
    expression: llir.Expr,
    member: str,
    vector_name: str,
    vector_type: llir.DataType,
) -> tuple[llir.MemberCall, llir.Var]:
    """``<vector>.<member>()`` on a ``std::vector`` the kernel owns."""

    assert type(expression) is llir.MemberCall
    call = cast(llir.MemberCall, expression)
    assert call.member == member
    assert call.template_args == ()
    assert call.args == ()
    assert type(call.base) is llir.Var
    vector = cast(llir.Var, call.base)
    assert vector.name == vector_name
    assert vector.type is vector_type
    assert vector.is_ptr is False
    assert vector.tensor_access is None
    return call, vector


def _assert_scorch_array_var(expression: llir.Expr, name: str) -> llir.Var:
    assert type(expression) is llir.Var
    variable = cast(llir.Var, expression)
    assert variable.name == name
    assert variable.type is llir.DataType.SCORCH_ARRAY
    assert variable.is_ptr is False
    assert variable.is_restrict is False
    assert variable.tensor_access is None
    return variable


def _assert_int_literal(expression: llir.Expr, value: int) -> llir.Literal:
    assert type(expression) is llir.Literal
    literal = cast(llir.Literal, expression)
    assert literal.value == value
    assert literal.data_type is llir.DataType.INT
    return literal


def _assert_input_level_call(
    expression: llir.Expr,
    *,
    input_index: int,
    slot: int,
) -> tuple[llir.FunctionCall, llir.Literal, llir.Literal]:
    """``::scorch_input_level<int>(scorch_call, input_index, slot)``: one of an input's
    index arrays, level ``l``'s at slots ``2l`` and ``2l + 1``."""

    call, (input_literal, slot_literal) = assert_helper_call(
        expression, "::scorch_input_level", (llir.DataType.INT,), 2
    )
    return (
        call,
        _assert_int_literal(input_literal, input_index),
        _assert_int_literal(slot_literal, slot),
    )


def _assert_result_levels_initializer(
    expression: llir.Expr,
    expected_names: tuple[tuple[str, ...], ...],
) -> tuple[llir.Array, tuple[llir.Array, ...], tuple[llir.Var, ...]]:
    """``{{...}, ...}``: each result level's arrays, as ``scorch_result_assign`` takes
    them."""

    assert type(expression) is llir.Array
    outer = cast(llir.Array, expression)
    assert outer.data_type is llir.DataType.SCORCH_RESULT_LEVEL
    assert type(outer.values) is tuple
    assert len(outer.values) == len(expected_names)

    inner_arrays: list[llir.Array] = []
    children: list[llir.Var] = []
    for expression_set, names in zip(outer.values, expected_names):
        assert type(expression_set) is llir.Array
        inner = cast(llir.Array, expression_set)
        inner_arrays.append(inner)
        assert inner.data_type is llir.DataType.SCORCH_ARRAY
        assert type(inner.values) is tuple
        assert len(inner.values) == len(names)
        for child, name in zip(inner.values, names):
            children.append(_assert_scorch_array_var(child, name))
    return outer, tuple(inner_arrays), tuple(children)


def test_torch_cpp_abi_helpers_reject_malformed_boundary_inputs() -> None:
    # Positive controls: each helper builds its csrc/kernel_runtime.h call.
    lowerer = LLIRLowerer()
    assert lowerer.lower_llir(input_level_array(0, 1, llir.DataType.INT)) == (
        "::scorch_input_level<int>(scorch_call, 0, 1)"
    )
    assert lowerer.lower_llir(input_values(1, llir.DataType.FLOAT32)) == (
        "::scorch_input_values<float>(scorch_call, 1)"
    )
    count = llir.Var("_total1", llir.DataType.INT64)
    assert lowerer.lower_llir(result_array_empty(count, llir.DataType.INT)) == (
        "::scorch_array_empty<int>(scorch_call, _total1)"
    )
    vector = llir.Var("Result1_crd", llir.DataType.STD_VECTOR_C_INT)
    assert lowerer.lower_llir(result_array_from_vector(vector)) == (
        "::scorch_array_from_vector(scorch_call, std::move(Result1_crd))"
    )
    array = llir.Var("Result1_crd_array", llir.DataType.SCORCH_ARRAY)
    assert lowerer.lower_llir(result_array_data(array, llir.DataType.INT)) == (
        "Result1_crd_array.data<int>()"
    )
    assert lowerer.lower_llir(mode_position_length("Input", 1)) == ("Input1_pos_length")

    for input_index in (-1, True, 1.0, None):
        with pytest.raises(TypeError, match="input index"):
            input_level_array(
                input_index, 0, llir.DataType.INT  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="input index"):
            input_values(input_index, llir.DataType.FLOAT32)  # type: ignore[arg-type]
    for slot in (-1, True, 1.0, None):
        with pytest.raises(TypeError, match="level slot"):
            input_level_array(0, slot, llir.DataType.INT)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="template argument"):
        input_level_array(0, 0, "int")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="template argument"):
        input_values(0, "float")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="count"):
        result_array_empty(4, llir.DataType.FLOAT32)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="template argument"):
        result_array_empty(count, "float")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="named vector"):
        result_array_from_vector(
            llir.Literal(0, llir.DataType.INT)  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="receiver"):
        result_array_data(object(), llir.DataType.FLOAT32)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="template argument"):
        result_array_data(array, "float")  # type: ignore[arg-type]

    for tensor_name in ("", "Input.value", 1, None):
        with pytest.raises(TypeError, match="owner"):
            mode_position_length(tensor_name, 0)  # type: ignore[arg-type]
    for level in (-1, True, 1.0):
        with pytest.raises(TypeError, match="level"):
            mode_position_length("Input", level)  # type: ignore[arg-type]

    valid_metadata = {
        "name": "Result",
        "level_types": (LevelType.DENSE, LevelType.COMPRESSED),
        "dtype": torch.float32,
    }
    for name in ("", "Result.value", 1):
        with pytest.raises(TypeError, match="result tensor name"):
            ResultTensorAssembler(  # type: ignore[arg-type]
                **{**valid_metadata, "name": name}
            )
    for level_types in (
        [LevelType.DENSE],
        (LevelType.DENSE, "compressed"),
        "ds",
    ):
        with pytest.raises(TypeError, match="immutable LevelType tuple"):
            ResultTensorAssembler(  # type: ignore[arg-type]
                **{**valid_metadata, "level_types": level_types}
            )
    for dtype in ("float32", None):
        with pytest.raises(TypeError, match="torch.dtype"):
            ResultTensorAssembler(  # type: ignore[arg-type]
                **{**valid_metadata, "dtype": dtype}
            )
    for known_nnz_var in ("", "known-nnz", 1):
        with pytest.raises(TypeError, match="known nnz"):
            ResultTensorAssembler(  # type: ignore[arg-type]
                **valid_metadata,
                known_nnz_var=known_nnz_var,
            )
    with pytest.raises(TypeError, match="exact dense parent"):
        ResultTensorAssembler(  # type: ignore[arg-type]
            **valid_metadata,
            exact_dense_parent_positions=1,
        )
    for reserve_hint_var in ("", "reserve.hint", 1):
        with pytest.raises(TypeError, match="reserve hint"):
            ResultTensorAssembler(  # type: ignore[arg-type]
                **valid_metadata,
                reserve_hint_var=reserve_hint_var,
            )


def test_result_tensor_assembler_owns_one_frozen_abi_snapshot() -> None:
    tensor = TensorVar("Result", fmt="ds", dtype=torch.float32)
    assembler = _result_tensor_assembler(
        tensor,
        known_nnz_var="_known_nnz",
        exact_dense_parent_positions=True,
        reserve_hint_var="_reserve_hint",
    )
    equal = _result_tensor_assembler(
        TensorVar("Result", fmt="ds", dtype=torch.float32),
        known_nnz_var="_known_nnz",
        exact_dense_parent_positions=True,
        reserve_hint_var="_reserve_hint",
    )

    assert ResultTensorAssembler.__module__ == "scorch._core.compiler.torch_cpp_abi"
    assert assembler == equal
    assert hash(assembler) == hash(equal)
    assert assembler is not equal
    assert assembler.name == "Result"
    assert assembler.level_types == (LevelType.DENSE, LevelType.COMPRESSED)
    assert assembler.levels == 2
    assert assembler.is_dense is False
    assert assembler.dtype is torch.float32
    assert assembler.known_nnz_var == "_known_nnz"
    assert assembler.exact_dense_parent_positions is True
    assert assembler.reserve_hint_var == "_reserve_hint"
    assert not hasattr(assembler, "tensor_var")

    tensor.name = "Mutated"
    tensor.format = TensorVar("Other", fmt="oo").format
    tensor.dtype = torch.float64
    assert assembler == equal
    lowerer = LLIRLowerer()
    assert lowerer.lower_llir(assembler.emit_value_array_init()) == lowerer.lower_llir(
        equal.emit_value_array_init()
    )
    assert lowerer.lower_llir(
        assembler.emit_level_indices_init()
    ) == lowerer.lower_llir(equal.emit_level_indices_init())
    assert lowerer.lower_llir(assembler.emit_final_assembly()) == lowerer.lower_llir(
        equal.emit_final_assembly()
    )

    with pytest.raises(FrozenInstanceError):
        assembler.name = "Other"
    with pytest.raises(FrozenInstanceError):
        assembler.level_types = ()
    with pytest.raises(FrozenInstanceError):
        assembler.known_nnz_var = None


def test_kernel_abi_contracts_reject_malformed_and_forged_fields() -> None:
    valid_tensor = {
        "name": "Input",
        "level_types": (LevelType.DENSE, LevelType.COMPRESSED),
        "mode_order": (1, 0),
        "shape": (3, 5),
        "dtype": torch.float32,
    }
    for name in ("", "Input.value", 1):
        with pytest.raises(TypeError, match="kernel tensor name"):
            KernelTensorABI(**{**valid_tensor, "name": name})  # type: ignore[arg-type]
    for levels in ([LevelType.DENSE], (LevelType.DENSE, "compressed"), "ds"):
        with pytest.raises(TypeError, match="immutable LevelType tuple"):
            KernelTensorABI(  # type: ignore[arg-type]
                **{**valid_tensor, "level_types": levels}
            )
    with pytest.raises(ValueError, match="kernel tensor rank must not exceed 64"):
        KernelTensorABI(
            **{
                **valid_tensor,
                "level_types": (LevelType.DENSE,) * 65,
                "mode_order": tuple(range(65)),
                "shape": (),
            }
        )
    for malformed_mode_order in ([1, 0], (True, 0), (1.0, 0)):
        with pytest.raises(TypeError, match="mode order"):
            KernelTensorABI(  # type: ignore[arg-type]
                **{**valid_tensor, "mode_order": malformed_mode_order}
            )
    for invalid_mode_order in ((0,), (0, 0), (0, 2)):
        with pytest.raises(ValueError, match="rank-sized permutation"):
            KernelTensorABI(**{**valid_tensor, "mode_order": invalid_mode_order})
    for shape in ([3, 5], (True, 5), (3.0, 5)):
        with pytest.raises(TypeError, match="kernel tensor shape"):
            KernelTensorABI(**{**valid_tensor, "shape": shape})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape must match the level rank"):
        KernelTensorABI(**{**valid_tensor, "shape": (3,)})
    with pytest.raises(ValueError, match="extents must be non-negative"):
        KernelTensorABI(**{**valid_tensor, "shape": (3, -1)})
    with pytest.raises(ValueError, match="extents must fit signed int64"):
        KernelTensorABI(**{**valid_tensor, "shape": (3, 1 << 63)})
    with pytest.raises(ValueError, match="element count must fit signed int64"):
        KernelTensorABI(**{**valid_tensor, "shape": (1 << 62, 4)})
    with pytest.raises(TypeError, match="kernel tensor dtype"):
        KernelTensorABI(**{**valid_tensor, "dtype": "float32"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported kernel tensor dtype"):
        KernelTensorABI(**{**valid_tensor, "dtype": torch.int16})

    tensor = KernelTensorABI(**valid_tensor)
    valid_kernel = {
        "result_shape": (3, 5),
        "result_level_types": (LevelType.DENSE, LevelType.DENSE),
        "input_tensors": (tensor,),
        "result_dtype": tensor.dtype,
    }
    for function_name in ("", "scorch.evaluate", 1):
        with pytest.raises(TypeError, match="function name"):
            TorchCppKernelABI(  # type: ignore[arg-type]
                **valid_kernel,
                function_name=function_name,
            )
    for result_shape in ([3, 5], (True, 5), (3.0, 5)):
        with pytest.raises(TypeError, match="kernel result shape"):
            TorchCppKernelABI(  # type: ignore[arg-type]
                **{**valid_kernel, "result_shape": result_shape}
            )
    for result_level_types in (
        [LevelType.DENSE, LevelType.DENSE],
        (LevelType.DENSE, "dense"),
        (0, 1),
        2,
    ):
        with pytest.raises(TypeError, match="kernel result levels"):
            TorchCppKernelABI(  # type: ignore[arg-type]
                **{**valid_kernel, "result_level_types": result_level_types}
            )
    with pytest.raises(ValueError, match="unsupported JIT level type"):
        TorchCppKernelABI(
            **{
                **valid_kernel,
                "result_level_types": (LevelType.DENSE, LevelType.SINGLETON),
            }
        )
    with pytest.raises(ValueError, match="kernel result rank must not exceed 64"):
        TorchCppKernelABI(
            **{
                **valid_kernel,
                "result_shape": (),
                "result_level_types": (LevelType.DENSE,) * 65,
            }
        )
    assert TorchCppKernelABI(**valid_kernel).result_rank == 2
    with pytest.raises(TypeError, match="kernel result dtype"):
        TorchCppKernelABI(  # type: ignore[arg-type]
            **{**valid_kernel, "result_dtype": "float32"}
        )
    with pytest.raises(ValueError, match="unsupported result dtype"):
        TorchCppKernelABI(**{**valid_kernel, "result_dtype": torch.int16})
    with pytest.raises(ValueError, match="shape must match the result rank"):
        TorchCppKernelABI(**{**valid_kernel, "result_shape": (3,)})
    with pytest.raises(ValueError, match="extents must be non-negative"):
        TorchCppKernelABI(**{**valid_kernel, "result_shape": (3, -1)})
    with pytest.raises(ValueError, match="extents must fit signed int64"):
        TorchCppKernelABI(**{**valid_kernel, "result_shape": (3, 1 << 63)})
    with pytest.raises(ValueError, match="element count must fit signed int64"):
        TorchCppKernelABI(**{**valid_kernel, "result_shape": (1 << 62, 4)})
    for input_tensors in ([tensor], (object(),)):
        with pytest.raises(TypeError, match="exact KernelTensorABI tuple"):
            TorchCppKernelABI(  # type: ignore[arg-type]
                **{**valid_kernel, "input_tensors": input_tensors}
            )

    class UnknownKernelTensorABI(KernelTensorABI):
        pass

    unknown_tensor = UnknownKernelTensorABI(**valid_tensor)
    with pytest.raises(TypeError, match="exact KernelTensorABI tuple"):
        TorchCppKernelABI(**{**valid_kernel, "input_tensors": (unknown_tensor,)})
    for extra_names in (["bias"], ("bias.value",), (1,)):
        with pytest.raises(TypeError, match="extra tensor names"):
            TorchCppKernelABI(  # type: ignore[arg-type]
                **valid_kernel,
                extra_tensor_names=extra_names,
                extra_tensor_dtype=torch.float32,
            )
    with pytest.raises(TypeError, match="when present"):
        TorchCppKernelABI(**valid_kernel, extra_tensor_names=("bias",))
    with pytest.raises(TypeError, match="without extra tensors"):
        TorchCppKernelABI(**valid_kernel, extra_tensor_dtype=torch.float32)
    with pytest.raises(ValueError, match="unsupported extra tensor dtype"):
        TorchCppKernelABI(
            **valid_kernel,
            extra_tensor_names=("bias",),
            extra_tensor_dtype=torch.int16,
        )
    with pytest.raises(ValueError, match="argument names must be unique"):
        TorchCppKernelABI(**{**valid_kernel, "input_tensors": (tensor, tensor)})
    with pytest.raises(ValueError, match="argument names must be unique"):
        TorchCppKernelABI(
            **valid_kernel,
            extra_tensor_names=("Input",),
            extra_tensor_dtype=torch.float32,
        )
    result_name_collision = KernelTensorABI(
        "result",
        (LevelType.DENSE,),
        (0,),
        (),
        torch.float32,
    )
    with pytest.raises(ValueError, match="argument names must be unique"):
        TorchCppKernelABI(
            result_shape=(),
            result_level_types=(LevelType.DENSE,),
            input_tensors=(result_name_collision,),
            result_dtype=torch.float32,
        )

    forged_tensor = KernelTensorABI(**valid_tensor)
    object.__setattr__(forged_tensor, "shape", [3, 5])
    with pytest.raises(TypeError, match="kernel tensor shape"):
        forged_tensor.emit_value_pointer(0)
    with pytest.raises(TypeError, match="kernel tensor shape"):
        forged_tensor.interface()

    forged_kernel = TorchCppKernelABI(**valid_kernel)
    object.__setattr__(forged_kernel, "input_tensors", (forged_tensor,))
    with pytest.raises(TypeError, match="kernel tensor shape"):
        forged_kernel.emit_arguments()
    with pytest.raises(TypeError, match="kernel tensor shape"):
        forged_kernel.interface()

    forged_order = KernelTensorABI(**valid_tensor)
    object.__setattr__(forged_order, "mode_order", (0, 0))
    with pytest.raises(ValueError, match="rank-sized permutation"):
        forged_order.emit_level_array_bindings(0)


def test_kernel_abi_owns_one_frozen_semantic_snapshot() -> None:
    result = TensorVar("Result", shape=(5, 3), fmt="dd", dtype=torch.float64)
    left = TensorVar(
        "Left",
        shape=(3, 5),
        fmt="ds",
        dtype=torch.float64,
        mode_order=[1, 0],
    )
    mask = TensorVar("Mask", shape=(5, 3), fmt="oo", dtype=torch.float32)
    post_ops = PostOps(
        ops=[PostOp(kind="add", tensor_name="bias")],
        extra_tensors=["bias"],
    )
    abi = _torch_cpp_kernel_abi(result, [left, mask], post_ops)
    equal = TorchCppKernelABI(
        result_shape=(5, 3),
        result_level_types=(LevelType.DENSE, LevelType.DENSE),
        input_tensors=(
            KernelTensorABI(
                "Left",
                (LevelType.DENSE, LevelType.COMPRESSED),
                (1, 0),
                (3, 5),
                torch.float64,
            ),
            KernelTensorABI(
                "Mask",
                (LevelType.COORDINATE, LevelType.COORDINATE),
                (0, 1),
                (5, 3),
                torch.float32,
            ),
        ),
        extra_tensor_names=("bias",),
        extra_tensor_dtype=torch.float64,
        result_dtype=torch.float64,
    )

    assert abi == equal
    assert hash(abi) == hash(equal)
    assert abi is not equal
    assert not hasattr(abi, "result_tensor_var")
    assert not hasattr(abi, "post_ops")
    assert all(not hasattr(tensor, "tensor_var") for tensor in abi.input_tensors)

    result.name = "ChangedResult"
    result.shape = (9, 9)
    result.format = TensorVar("OtherResult", fmt="s").format
    result.dtype = torch.float32
    left.name = "ChangedLeft"
    left.shape = (7, 11)
    left.mode_order.reverse()
    left.format = TensorVar("OtherLeft", fmt="oo").format
    left.dtype = torch.float32
    mask.name = "ChangedMask"
    post_ops.extra_tensors.append("scale")

    assert abi == equal
    assert abi.emit_arguments() == equal.emit_arguments()
    assert abi.interface() == equal.interface()
    assert abi.emit_entry_bindings() == equal.emit_entry_bindings()
    assert LLIRLowerer().lower_llir(
        abi.emit_input_prologue()
    ) == LLIRLowerer().lower_llir(equal.emit_input_prologue())
    assert LLIRLowerer().lower_llir(
        abi.emit_extra_tensor_prologue()
    ) == LLIRLowerer().lower_llir(equal.emit_extra_tensor_prologue())

    with pytest.raises(FrozenInstanceError):
        abi.result_level_types = ()
    with pytest.raises(FrozenInstanceError):
        abi.result_rank = 3
    with pytest.raises(FrozenInstanceError):
        abi.input_tensors = ()
    with pytest.raises(FrozenInstanceError):
        abi.input_tensors[0].shape = ()


def _two_input_kernel_abi(extra_tensor_names: tuple[str, ...]) -> TorchCppKernelABI:
    return TorchCppKernelABI(
        result_shape=(5, 3),
        result_level_types=(LevelType.DENSE, LevelType.DENSE),
        input_tensors=(
            KernelTensorABI(
                "Left",
                (LevelType.DENSE, LevelType.COMPRESSED),
                (1, 0),
                (3, 5),
                torch.float64,
            ),
            KernelTensorABI(
                "Mask",
                (LevelType.COORDINATE, LevelType.COORDINATE),
                (0, 1),
                (5, 3),
                torch.float32,
            ),
        ),
        extra_tensor_names=extra_tensor_names,
        extra_tensor_dtype=torch.float64,
        result_dtype=torch.float64,
    )


def test_kernel_abi_arguments_validation_and_function_are_fresh_and_byte_exact() -> (
    None
):
    abi = _two_input_kernel_abi(("bias",))
    first_args = abi.emit_arguments()
    second_args = abi.emit_arguments()
    # The call (csrc/kernel_abi.h) carries every tensor; the function takes it alone.
    expected_arguments = (
        (llir.KERNEL_CALL, llir.DataType.CONST_PTR_SCORCH_KERNEL_CALL),
    )
    assert tuple((argument.name, argument.type) for argument in first_args) == (
        expected_arguments
    )
    assert first_args == second_args
    assert first_args is not second_args
    assert all(first is not second for first, second in zip(first_args, second_args))
    assert all(
        not argument.is_ptr
        and not argument.is_restrict
        and argument.tensor_access is None
        for argument in first_args
    )

    # The constants each entry check took, now in the interface table scorch_ops
    # validates the call with: the result's level kinds; each input's value type, level
    # kinds and mode order; the post-op tensor's name and value type.  No extent: the
    # ABI knows them, and the kernel reads them from the call.
    first_interface = abi.interface()
    second_interface = abi.interface()
    assert first_interface == llir.KernelInterface(
        function_name="evaluate",
        result_dtype="SCORCH_KERNEL_FLOAT64",
        result_level_types=(0, 0),
        result_level_kinds=(0, 0),
        result_shape=(),
        inputs=(
            llir.KernelTensorInterface(
                name="Left",
                dtype="SCORCH_KERNEL_FLOAT64",
                level_kinds=(0, 1),
                mode_order=(1, 0),
                shape=(),
            ),
            llir.KernelTensorInterface(
                name="Mask",
                dtype="SCORCH_KERNEL_FLOAT32",
                level_kinds=(2, 2),
                mode_order=(0, 1),
                shape=(),
            ),
        ),
        extra_names=("bias_values",),
        extra_dtype="SCORCH_KERNEL_FLOAT64",
        extent_argument_names=(),
        extent_index_names=(),
        extent_bindings=(),
    )
    assert second_interface == first_interface
    assert second_interface is not first_interface

    first_bindings = abi.emit_entry_bindings()
    second_bindings = abi.emit_entry_bindings()
    assert all(type(statement) is llir.VarInit for statement in first_bindings)
    assert first_bindings == second_bindings
    assert all(
        first is not second for first, second in zip(first_bindings, second_bindings)
    )
    assert LLIRLowerer().lower_llir(first_bindings) == "\n".join(
        (
            "scorch_native::span<const int64_t> result_shape = ::scorch_result_shape(scorch_call, 2);",
            "scorch_native::span<const int64_t> Left_shape = ::scorch_input_shape(scorch_call, 0, 2);",
            "scorch_native::span<const int64_t> Mask_shape = ::scorch_input_shape(scorch_call, 1, 2);",
        )
    )

    artifact: list[llir.Stmt] = [
        *first_bindings,
        *abi.emit_input_prologue(),
        *abi.emit_extra_tensor_prologue(),
    ]

    def traversal_snapshot(value: list[llir.Stmt]) -> tuple[tuple[str, ...], ...]:
        paths: list[tuple[str, ...]] = []

        class OrderCollector(LLIRWalker):
            def enter_node(
                self,
                node: llir.Node,
                path: tuple[str, ...],
            ) -> None:
                paths.append((*path, type(node).__name__))

        OrderCollector(
            LLIRTraversalContext(stage="test", pass_name="kernel_abi_order")
        ).walk(value)
        return tuple(paths)

    first_snapshot = traversal_snapshot(artifact)
    assert traversal_snapshot(artifact) == first_snapshot
    rewritten = cast(
        list[llir.Stmt],
        LLIRRewriter(
            LLIRTraversalContext(stage="test", pass_name="rewrite_kernel_abi")
        ).rewrite(artifact),
    )
    assert rewritten is not artifact
    assert len(rewritten) == len(artifact)
    assert traversal_snapshot(rewritten) == first_snapshot
    assert LLIRLowerer().lower_llir(rewritten) == LLIRLowerer().lower_llir(artifact)

    def node_ids(value: list[llir.Stmt]) -> set[int]:
        identities: set[int] = set()

        class IdentityCollector(LLIRWalker):
            def enter_node(
                self,
                node: llir.Node,
                path: tuple[str, ...],
            ) -> None:
                del path
                identities.add(id(node))

        IdentityCollector(
            LLIRTraversalContext(stage="test", pass_name="kernel_abi_ownership")
        ).walk(value)
        return identities

    assert node_ids(artifact).isdisjoint(node_ids(rewritten))

    body = [llir.Comment("body"), llir.Return()]
    first_function = abi.assemble_function(body)
    second_function = abi.assemble_function(body)
    assert first_function.return_type is llir.DataType.VOID
    assert first_function.name == "evaluate"
    assert first_function.args == second_function.args == first_args
    assert first_function.args is not second_function.args
    assert first_function.body == second_function.body == body
    assert first_function.body is not second_function.body
    assert first_function.body is not body
    assert first_function.interface == second_function.interface == first_interface
    assert first_function.interface is not second_function.interface
    body.append(llir.BlankLine())
    assert len(first_function.body) == len(second_function.body) == 2
    emitted = without_push_pop_macro(LLIRLowerer().lower_llir(first_function))
    assert emitted.startswith(
        "SCORCH_KERNEL_BODY void evaluate(const ScorchKernelCall* scorch_call) {\n"
        "  // body\n"
        "  return;\n"
        "}\n"
        f"{KERNEL_INTERFACE_HEADING}\n"
    )
    assert emitted.endswith(
        "SCORCH_KERNEL_EXPORT int32_t scorch_kernel_run("
        "const ScorchKernelCall* call) noexcept {\n"
        "  return scorch_kernel::run<&evaluate>(call);\n"
        "}\n"
    )

    with pytest.raises(TypeError, match="exact LLIR list"):
        abi.assemble_function(tuple(body))  # type: ignore[arg-type]


def test_kernel_abi_interface_is_structured_frozen_and_byte_exact() -> None:
    abi = _two_input_kernel_abi(("bias", "scale"))

    first = abi.interface()
    second = abi.interface()
    # The constants the kernel's entry checks took, as exact ints, strings and tuples:
    # scorch_ops validates the call with them (csrc/generated_kernel.cpp).
    assert type(first) is llir.KernelInterface
    assert first.function_name == "evaluate"
    for field in (
        first.result_level_types,
        first.result_level_kinds,
        first.result_shape,
        first.extent_bindings,
    ):
        assert type(field) is tuple
        assert all(type(value) is int for value in field)
    assert (first.result_level_types, first.result_level_kinds) == ((0, 0), (0, 0))
    assert first.result_shape == ()
    assert type(first.inputs) is tuple
    left, mask = first.inputs
    assert type(left) is llir.KernelTensorInterface
    assert type(mask) is llir.KernelTensorInterface
    assert (left.name, left.dtype, left.level_kinds, left.mode_order, left.shape) == (
        "Left",
        "SCORCH_KERNEL_FLOAT64",
        (0, 1),
        (1, 0),
        (),
    )
    assert (mask.name, mask.dtype, mask.level_kinds, mask.mode_order, mask.shape) == (
        "Mask",
        "SCORCH_KERNEL_FLOAT32",
        (2, 2),
        (0, 1),
        (),
    )
    # Each post-op tensor must hold a value per result cell (result_shape's product).
    assert first.extra_names == ("bias_values", "scale_values")
    assert first.extra_dtype == "SCORCH_KERNEL_FLOAT64"
    # No extent is compiled in, and this ABI binds no index, so the call compares none.
    assert first.extent_argument_names == first.extent_index_names == ()
    assert first.extent_bindings == ()

    assert first == second
    assert hash(first) == hash(second)
    assert first is not second
    assert first.inputs is not second.inputs
    with pytest.raises(FrozenInstanceError):
        first.function_name = "forged"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        left.dtype = "SCORCH_KERNEL_FLOAT32"  # type: ignore[misc]

    expected_lines = [
        KERNEL_INTERFACE_HEADING,
        "namespace {",
        "const int32_t scorch_interface_input0_level_kinds[] = {0, 1};",
        "const int32_t scorch_interface_input0_mode_order[] = {1, 0};",
        "const int32_t scorch_interface_input1_level_kinds[] = {2, 2};",
        "const int32_t scorch_interface_input1_mode_order[] = {0, 1};",
        "const int32_t scorch_interface_result_level_types[] = {0, 0};",
        "const int32_t scorch_interface_result_level_kinds[] = {0, 0};",
        "const ScorchKernelTensorInterface scorch_interface_inputs[] = "
        '{{"Left", SCORCH_KERNEL_FLOAT64, 2, scorch_interface_input0_level_kinds, '
        "scorch_interface_input0_mode_order, 0, nullptr}, "
        '{"Mask", SCORCH_KERNEL_FLOAT32, 2, scorch_interface_input1_level_kinds, '
        "scorch_interface_input1_mode_order, 0, nullptr}};",
        "const char* const scorch_interface_extra_names[] = "
        '{"bias_values", "scale_values"};',
        "}  // namespace",
        "SCORCH_KERNEL_EXPORT const ScorchKernelInterface scorch_kernel_interface = {",
        "    SCORCH_KERNEL_ABI_VERSION,",
        '    "evaluate",',
        "    SCORCH_KERNEL_FLOAT64,",
        "    2,",
        "    scorch_interface_result_level_types,",
        "    scorch_interface_result_level_kinds,",
        "    0,",
        "    nullptr,",
        "    2,",
        "    scorch_interface_inputs,",
        "    2,",
        "    scorch_interface_extra_names,",
        "    SCORCH_KERNEL_FLOAT64,",
        "    0,",
        "    nullptr,",
        "    0,",
        "    nullptr,",
        "    0,",
        "    nullptr,",
        "};",
        "SCORCH_KERNEL_EXPORT int32_t scorch_kernel_run("
        "const ScorchKernelCall* call) noexcept {",
        "  return scorch_kernel::run<&evaluate>(call);",
        "}",
    ]
    function = abi.assemble_function([llir.Return()])
    emitted = LLIRLowerer().lower_llir(function)
    assert without_push_pop_macro(emitted).split("\n")[3:] == [*expected_lines, ""]

    # A rewrite keeps the table, which holds only immutable values.
    rewritten = LLIRRewriter(
        LLIRTraversalContext(stage="test", pass_name="rewrite_interface")
    ).rewrite(function)
    assert type(rewritten) is llir.Function
    assert rewritten is not function
    assert cast(llir.Function, rewritten).interface == first
    assert LLIRLowerer().lower_llir(rewritten) == emitted


def test_kernel_abi_interface_handles_empty_shapes_and_unknown_extents() -> None:
    abi = TorchCppKernelABI(
        result_shape=(),
        result_level_types=(LevelType.COMPRESSED,),
        input_tensors=(
            KernelTensorABI(
                "Input",
                (LevelType.COMPRESSED,),
                (0,),
                (),
                torch.float32,
            ),
        ),
        result_dtype=torch.float32,
    )
    interface = abi.interface()
    assert interface.result_shape == ()
    assert interface.inputs[0].shape == ()
    assert (interface.extra_names, interface.extra_dtype) == ((), None)
    emitted = LLIRLowerer().lower_llir(abi.assemble_function([llir.Return()]))
    # An unknown shape is a null array with a count of 0, which scorch_ops reads as
    # "any extents", as the entry check read {}.
    assert "scorch_interface_result_shape" not in emitted
    assert "scorch_interface_input0_shape" not in emitted
    assert (
        "const ScorchKernelTensorInterface scorch_interface_inputs[] = "
        '{{"Input", SCORCH_KERNEL_FLOAT32, 1, scorch_interface_input0_level_kinds, '
        "scorch_interface_input0_mode_order, 0, nullptr}};" in emitted
    )
    assert (
        "    scorch_interface_result_level_kinds,\n    0,\n    nullptr,\n    1,\n"
        "    scorch_interface_inputs,\n    0,\n    nullptr,\n    0,\n" in emitted
    )
    assert LLIRLowerer().lower_llir(abi.emit_entry_bindings()) == "\n".join(
        [
            "scorch_native::span<const int64_t> result_shape = ::scorch_result_shape(scorch_call, 1);",
            "scorch_native::span<const int64_t> Input_shape = ::scorch_input_shape(scorch_call, 0, 1);",
        ]
    )


def test_kernel_abi_interface_preserves_unicode_identifiers() -> None:
    abi = TorchCppKernelABI(
        result_shape=(2,),
        result_level_types=(LevelType.DENSE,),
        input_tensors=(
            KernelTensorABI(
                "Δ",
                (LevelType.DENSE,),
                (0,),
                (2,),
                torch.float32,
            ),
        ),
        extra_tensor_names=("β",),
        extra_tensor_dtype=torch.float32,
        function_name="évaluate",
        result_dtype=torch.float32,
    )
    function_cpp = without_push_pop_macro(
        LLIRLowerer().lower_llir(
            abi.assemble_function([*abi.emit_entry_bindings(), llir.Return()])
        )
    )
    # The C++ identifiers keep the names; the table's strings hold their UTF-8 bytes as
    # octal escapes, as the entry checks' string arguments did.
    assert function_cpp.startswith(
        "SCORCH_KERNEL_BODY void évaluate(const ScorchKernelCall* scorch_call) {\n"
        "  scorch_native::span<const int64_t> result_shape = ::scorch_result_shape(scorch_call, 1);\n"
        "  scorch_native::span<const int64_t> Δ_shape = ::scorch_input_shape(scorch_call, 0, 1);\n"
    )
    assert '    "\\303\\251valuate",\n' in function_cpp
    assert '{{"\\316\\224", SCORCH_KERNEL_FLOAT32, 1, ' in function_cpp
    assert (
        'const char* const scorch_interface_extra_names[] = {"\\316\\262_values"};'
        in function_cpp
    )
    assert function_cpp.endswith("  return scorch_kernel::run<&évaluate>(call);\n}\n")

    index = IndexVar("i")
    result = TensorVar("Result", fmt="d")
    source = TensorVar("π", fmt="d")
    statement = ForAll(index, TensorAssign(result[index], source[index]))
    post_ops = PostOps(
        ops=[PostOp(kind="add", tensor_name="β")],
        extra_tensors=["β"],
    )
    lowered = CINLowerer(post_ops=post_ops).lower_IndexStmt(statement)
    assert type(lowered) is llir.Function
    cpp = LLIRLowerer().lower_llir(lowered)
    assert (
        "scorch_native::span<const int64_t> π_shape = ::scorch_input_shape(scorch_call, 0, 1);"
        in cpp
    )
    assert '{{"\\317\\200", SCORCH_KERNEL_FLOAT32, 1, ' in cpp
    assert (
        'const char* const scorch_interface_extra_names[] = {"\\316\\262_values"};'
        in cpp
    )
    # Neither shape is compiled in, so scorch_ops compares the extents `i` is bound to.
    assert (
        "const char* const scorch_interface_extent_argument_names[] = "
        '{"result", "\\317\\200"};' in cpp
    )
    assert 'const char* const scorch_interface_extent_index_names[] = {"i"};' in cpp
    assert (
        "const int32_t scorch_interface_extent_bindings[] = {0, 0, 0, 0, 1, 0};" in cpp
    )


def test_kernel_abi_rejects_unsupported_singleton_validation() -> None:
    with pytest.raises(ValueError, match="unsupported JIT level type"):
        KernelTensorABI(
            "Input",
            (LevelType.SINGLETON,),
            (0,),
            (4,),
            torch.float32,
        )

    forged = KernelTensorABI(
        "Input",
        (LevelType.DENSE,),
        (0,),
        (4,),
        torch.float32,
    )
    object.__setattr__(forged, "level_types", (LevelType.SINGLETON,))
    with pytest.raises(ValueError, match="unsupported JIT level type"):
        forged.emit_level_array_bindings(0)
    with pytest.raises(ValueError, match="unsupported JIT level type"):
        forged.interface()


def _collect_move_calls(value: llir.Node) -> list[llir.FunctionCall]:
    calls: list[llir.FunctionCall] = []

    class MoveCollector(LLIRWalker):
        def visit_function_call(
            self,
            node: llir.FunctionCall,
            path: tuple[str, ...],
        ) -> None:
            if node.name == "std::move":
                calls.append(node)
            super().visit_function_call(node, path)

    MoveCollector(
        LLIRTraversalContext(stage="test", pass_name="collect_move_calls")
    ).walk(value)
    return calls


def _collect_qualified_names(value: llir.Node) -> list[llir.QualifiedName]:
    names: list[llir.QualifiedName] = []

    class QualifiedNameCollector(LLIRWalker):
        def visit_qualified_name(
            self,
            node: llir.QualifiedName,
            path: tuple[str, ...],
        ) -> None:
            names.append(node)
            super().visit_qualified_name(node, path)

    QualifiedNameCollector(
        LLIRTraversalContext(stage="test", pass_name="collect_qualified_names")
    ).walk(value)
    return names


def test_unknown_cin_node_fails_at_cin_lowering():
    with pytest.raises(
        CompilerInvariantError,
        match=r"stage=CIN lowering: unknown CIN node type 'UnknownCIN'",
    ):
        CINLowerer().lower_CIN(UnknownCIN())


def test_unknown_index_statement_fails_before_lowering_an_empty_kernel():
    with pytest.raises(VerificationError, match="invalid_cin_field"):
        CINLowerer().lower_IndexStmt(UnknownIndexStmt(lhs=None, rhs=None))


def test_unknown_post_op_fails_at_cin_lowering():
    post_ops = PostOps(ops=[PostOp(kind="clip")], extra_tensors=[])

    with pytest.raises(
        UnsupportedFeature,
        match=r"stage=CIN lowering: unsupported post-op kind 'clip'",
    ):
        CINLowerer(post_ops=post_ops)


@pytest.mark.parametrize(
    ("kind", "tensor_name"),
    [
        ("add", "bias"),
        ("mul", "scale"),
        ("relu", None),
        ("gelu", None),
        ("tanh", None),
        ("sigmoid", None),
    ],
)
def test_supported_post_ops_still_lower(kind, tensor_name):
    extra_tensors = [tensor_name] if tensor_name else []
    post_ops = PostOps(
        ops=[PostOp(kind=kind, tensor_name=tensor_name)],
        extra_tensors=extra_tensors,
    )

    statements = CINLowerer(post_ops=post_ops)._emit_post_ops("output", "i")

    assert len(statements) == 1
    assignment = cast(llir.Assign, statements[0])
    assert type(assignment.var) is llir.ArrayAccess
    target = cast(llir.ArrayAccess, assignment.var)
    assert cast(llir.Var, target.array).name == "output"
    assert cast(llir.Var, target.index).name == "i"
    assert LLIRLowerer().lower_llir(assignment).startswith("output[i] ")


def test_post_op_extra_tensor_data_ptr_is_live_typed_and_fresh() -> None:
    index = IndexVar("i")
    result = TensorVar("Result", fmt="d")
    source = TensorVar("Input", fmt="d")
    statement = ForAll(index, TensorAssign(result[index], source[index]))
    post_ops = PostOps(
        ops=[PostOp(kind="add", tensor_name="bias")],
        extra_tensors=["bias"],
    )
    original = str(statement)

    first_function = CINLowerer(post_ops=post_ops).lower_IndexStmt(statement)
    second_function = CINLowerer(post_ops=post_ops).lower_IndexStmt(statement)
    assert type(first_function) is llir.Function
    assert type(second_function) is llir.Function
    first_function = cast(llir.Function, first_function)
    second_function = cast(llir.Function, second_function)
    assert first_function.return_type is llir.DataType.VOID
    assert first_function.name == second_function.name == "evaluate"
    assert tuple(
        (argument.name, argument.type) for argument in first_function.args
    ) == ((llir.KERNEL_CALL, llir.DataType.CONST_PTR_SCORCH_KERNEL_CALL),)
    assert first_function.args == second_function.args
    assert first_function.args is not second_function.args
    assert all(
        first is not second
        for first, second in zip(first_function.args, second_function.args)
    )
    # The entry checks are scorch_ops', against the interface table: the post-op
    # tensor's name and value type, and (from result_shape) its value count.
    interface = first_function.interface
    assert type(interface) is llir.KernelInterface
    assert interface == second_function.interface
    assert interface is not second_function.interface
    assert (interface.result_level_kinds, interface.result_shape) == ((0,), ())
    assert [
        (tensor.name, tensor.dtype, tensor.level_kinds, tensor.mode_order)
        for tensor in interface.inputs
    ] == [("Input", "SCORCH_KERNEL_FLOAT32", (0,), (0,))]
    assert (interface.extra_names, interface.extra_dtype) == (
        ("bias_values",),
        "SCORCH_KERNEL_FLOAT32",
    )
    entry = first_function.body[:2]
    assert all(type(node) is llir.VarInit for node in entry)
    assert [LLIRLowerer().lower_llir(node) for node in entry] == [
        "scorch_native::span<const int64_t> result_shape = ::scorch_result_shape(scorch_call, 1);",
        "scorch_native::span<const int64_t> Input_shape = ::scorch_input_shape(scorch_call, 0, 1);",
    ]

    def pointer_initializer(function: llir.Function) -> llir.VarInit:
        return next(
            cast(llir.VarInit, node)
            for node in function.body
            if type(node) is llir.VarInit and node.var.name == "bias_val"
        )

    first = pointer_initializer(first_function)
    second = pointer_initializer(second_function)
    assert first.var.type is llir.DataType.PTR_FLOAT32
    assert first.var.is_restrict is True
    assert first.var.tensor_access is None
    first_call, (first_index,) = assert_helper_call(
        first.value, "::scorch_extra_values", (llir.DataType.FLOAT32,), 1
    )
    second_call, (second_index,) = assert_helper_call(
        second.value, "::scorch_extra_values", (llir.DataType.FLOAT32,), 1
    )
    _assert_int_literal(first_index, 0)
    assert first_call == second_call
    assert hash(first_call) == hash(second_call)
    assert first_call is not second_call
    assert first_call.args[0] is not second_call.args[0]
    assert first_index is not second_index
    assert LLIRLowerer().lower_llir(first) == (
        "float* __restrict__ bias_val = ::scorch_extra_values<float>(scorch_call, 0);"
    )
    assert LLIRLowerer().lower_llir(second) == LLIRLowerer().lower_llir(first)
    assert str(statement) == original
    assert post_ops.extra_tensors == ["bias"]


def test_result_position_initialization_uses_a_frozen_structured_target() -> None:
    result = TensorVar("Result", fmt="ds")

    statements = _result_tensor_assembler(result).emit_level_indices_init()
    assignment = next(
        cast(llir.Assign, statement)
        for statement in statements
        if type(statement) is llir.Assign
    )

    assert type(assignment.var) is llir.ArrayAccess
    target = cast(llir.ArrayAccess, assignment.var)
    assert cast(llir.Var, target.array).name == "Result1_pos"
    assert cast(llir.Literal, target.index).value == 0
    assert LLIRLowerer().lower_llir(assignment) == "Result1_pos[0] = 0;"


def test_fixed_result_position_owner_is_typed_fresh_direct_initialization() -> None:
    tensor = TensorVar("Result", fmt="ds")
    assembler = _result_tensor_assembler(
        tensor,
        exact_dense_parent_positions=True,
    )

    first = next(
        cast(llir.DirectInit, statement)
        for statement in assembler.emit_level_indices_init()
        if type(statement) is llir.DirectInit
    )
    second = next(
        cast(llir.DirectInit, statement)
        for statement in assembler.emit_level_indices_init()
        if type(statement) is llir.DirectInit
    )

    assert first == second
    assert hash(first) == hash(second)
    assert first is not second
    assert first.var is not second.var
    assert first.args is not second.args
    assert first.var.name == "Result1_pos"
    assert first.var.type is llir.DataType.STD_VECTOR_C_INT
    assert first.var.is_ptr is False
    assert first.var.is_restrict is False
    assert first.var.tensor_access is None
    assert type(first.args) is tuple
    assert len(first.args) == 2

    extent = cast(llir.Add, first.args[0])
    equal_extent = cast(llir.Add, second.args[0])
    assert type(extent) is llir.Add
    assert extent is not equal_extent
    assert type(extent.left) is llir.Cast
    parent_cast = cast(llir.Cast, extent.left)
    equal_parent_cast = cast(llir.Cast, equal_extent.left)
    assert parent_cast is not equal_parent_cast
    assert parent_cast.data_type is llir.DataType.SIZE_T
    assert type(parent_cast.expr) is llir.Var
    parent_size = cast(llir.Var, parent_cast.expr)
    equal_parent_size = cast(llir.Var, equal_parent_cast.expr)
    assert parent_size is not equal_parent_size
    assert parent_size.name == "Result0_size"
    assert parent_size.type is llir.DataType.INT64
    assert type(extent.right) is llir.Literal
    assert cast(llir.Literal, extent.right).value == 1
    assert cast(llir.Literal, extent.right).data_type is llir.DataType.INT
    assert extent.right is not equal_extent.right
    assert type(first.args[1]) is llir.Literal
    assert cast(llir.Literal, first.args[1]).value == 0
    assert cast(llir.Literal, first.args[1]).data_type is llir.DataType.INT
    assert first.args[1] is not second.args[1]

    assert LLIRLowerer().lower_llir(first) == (
        "std::vector<int> Result1_pos((size_t)Result0_size + 1, 0);"
    )
    assert "::scorch_array_from_vector(scorch_call, std::move(Result1_pos))" in (
        LLIRLowerer().lower_llir(assembler.emit_final_assembly())
    )


def _assert_values_array_empty(
    statements: list[llir.Stmt],
    *,
    count_name: str,
) -> tuple[llir.Var, llir.FunctionCall, llir.VarInit]:
    """``::scorch_array Result_values_array = ::scorch_array_empty<float>(scorch_call,
    <count_name>);``; returns the count, the call and the statement."""

    initializer = next(
        cast(llir.VarInit, statement)
        for statement in statements
        if type(statement) is llir.VarInit
        and cast(llir.VarInit, statement).var.name == "Result_values_array"
    )
    _, call, count = assert_result_array_owner(
        initializer, "Result_values_array", llir.DataType.FLOAT32
    )
    assert type(count) is llir.Var
    child = cast(llir.Var, count)
    assert child.name == count_name
    assert child.type is llir.DataType.INT64
    assert child.is_ptr is False
    assert child.is_restrict is False
    assert child.tensor_access is None
    return child, call, initializer


def test_dense_result_torch_empty_extent_is_structured_typed_and_fresh() -> None:
    tensor = TensorVar("Result", fmt="dd")

    first_statements = _result_tensor_assembler(tensor).emit_value_array_init()
    second_statements = _result_tensor_assembler(tensor).emit_value_array_init()
    first, first_call, first_initializer = _assert_values_array_empty(
        first_statements,
        count_name="Result_capacity",
    )
    second, second_call, second_initializer = _assert_values_array_empty(
        second_statements,
        count_name="Result_capacity",
    )
    capacity_initializer = cast(llir.VarInit, first_statements[0])

    assert first_call == second_call
    assert hash(first_call) == hash(second_call)
    assert first_call is not second_call
    assert first is not second
    assert first is not capacity_initializer.var
    assert first_call.args[0] is not second_call.args[0]
    assert LLIRLowerer().lower_llir(first_initializer) == (
        "::scorch_array Result_values_array = "
        "::scorch_array_empty<float>(scorch_call, Result_capacity);"
    )
    assert LLIRLowerer().lower_llir(second_initializer) == (
        LLIRLowerer().lower_llir(first_initializer)
    )


def test_known_nnz_result_torch_empty_extent_is_structured_typed_and_fresh() -> None:
    tensor = TensorVar("Result", fmt="ds")

    first_statements = _result_tensor_assembler(
        tensor,
        known_nnz_var="_known_nnz",
    ).emit_value_array_init()
    second_statements = _result_tensor_assembler(
        tensor,
        known_nnz_var="_known_nnz",
    ).emit_value_array_init()
    first, first_call, first_initializer = _assert_values_array_empty(
        first_statements,
        count_name="_known_nnz",
    )
    second, second_call, second_initializer = _assert_values_array_empty(
        second_statements,
        count_name="_known_nnz",
    )

    assert first_call == second_call
    assert hash(first_call) == hash(second_call)
    assert first_call is not second_call
    assert first is not second
    assert first_call.args[0] is not second_call.args[0]
    assert LLIRLowerer().lower_llir(first_initializer) == (
        "::scorch_array Result_values_array = "
        "::scorch_array_empty<float>(scorch_call, _known_nnz);"
    )
    assert LLIRLowerer().lower_llir(second_initializer) == (
        LLIRLowerer().lower_llir(first_initializer)
    )


def test_known_nnz_coordinate_torch_owners_and_pointers_are_structured_and_fresh() -> (
    None
):
    tensor = TensorVar("Result", fmt="oo")
    first_statements = _result_tensor_assembler(
        tensor,
        known_nnz_var="_known_nnz",
    ).emit_level_indices_init()
    second_statements = _result_tensor_assembler(
        tensor,
        known_nnz_var="_known_nnz",
    ).emit_level_indices_init()

    def initializers(statements: list[llir.Stmt]) -> dict[str, llir.VarInit]:
        return {
            statement.var.name: statement
            for statement in statements
            if type(statement) is llir.VarInit
        }

    first = initializers(first_statements)
    second = initializers(second_statements)
    assert set(first) == {
        "Result0_crd_array",
        "Result0_crd",
        "pResult0",
        "Result1_crd_array",
        "Result1_crd",
        "pResult1",
    }
    assert set(second) == set(first)

    owner_children: list[tuple[llir.Var, llir.Var]] = []
    pointer_receivers: list[llir.Var] = []
    for level in range(2):
        owner_name = f"Result{level}_crd_array"
        pointer_name = f"Result{level}_crd"
        first_owner = first[owner_name]
        second_owner = second[owner_name]
        first_pointer = first[pointer_name]
        second_pointer = second[pointer_name]

        assert first_owner == second_owner
        assert hash(first_owner) == hash(second_owner)
        assert first_owner is not second_owner
        assert first_owner.var is not second_owner.var
        assert first_owner.op == "="
        assert first_owner.cast is False
        _, first_empty, count = assert_result_array_owner(
            first_owner, owner_name, llir.DataType.INT
        )
        _, second_empty, second_count = assert_result_array_owner(
            second_owner, owner_name, llir.DataType.INT
        )
        assert first_empty == second_empty
        assert hash(first_empty) == hash(second_empty)
        assert first_empty is not second_empty
        assert count is not second_count
        assert type(count) is llir.Var
        extent = cast(llir.Var, count)
        assert extent.name == "_known_nnz"
        assert extent.type is llir.DataType.INT64
        assert extent.is_ptr is False
        assert extent.is_restrict is False
        assert extent.tensor_access is None
        call = cast(llir.Var, first_empty.args[0])
        assert call is not second_empty.args[0]
        owner_children.append((extent, call))

        assert first_pointer == second_pointer
        assert hash(first_pointer) == hash(second_pointer)
        assert first_pointer is not second_pointer
        assert first_pointer.var is not second_pointer.var
        assert first_pointer.var.is_ptr is False
        assert first_pointer.var.is_restrict is False
        assert first_pointer.var.tensor_access is None
        _, first_data = assert_result_array_pointer(
            first_pointer,
            pointer_name,
            llir.DataType.PTR_INT,
            owner_name,
            llir.DataType.INT,
        )
        _, second_data = assert_result_array_pointer(
            second_pointer,
            pointer_name,
            llir.DataType.PTR_INT,
            owner_name,
            llir.DataType.INT,
        )
        assert first_data == second_data
        assert hash(first_data) == hash(second_data)
        assert first_data is not second_data
        first_receiver = cast(llir.Var, first_data.base)
        assert first_receiver is not second_data.base
        assert first_receiver is not first_owner.var
        pointer_receivers.append(first_receiver)

        assert LLIRLowerer().lower_llir([first_owner, first_pointer]) == (
            f"::scorch_array {owner_name} = "
            "::scorch_array_empty<int>(scorch_call, _known_nnz);\n"
            f"int* {pointer_name} = {owner_name}.data<int>();"
        )

    assert len({id(child) for pair in owner_children for child in pair}) == 4
    assert len({id(receiver) for receiver in pointer_receivers}) == 2
    assert not any(
        type(statement) is llir.RawStmt and "_known_nnz" in statement.code
        for statement in first_statements
    )

    first["Result0_crd_array"].var.name = "owned_owner"
    owner_children[0][0].name = "owned_extent"
    owner_children[0][1].name = "owned_call"
    pointer_receivers[0].name = "owned_receiver"
    assert second["Result0_crd_array"].var.name == "Result0_crd_array"
    second_empty = cast(
        llir.FunctionCall,
        second["Result0_crd_array"].value,
    )
    assert cast(llir.Var, second_empty.args[0]).name == llir.KERNEL_CALL
    assert cast(llir.Var, second_empty.args[1]).name == "_known_nnz"
    second_pointer = cast(
        llir.MemberCall,
        second["Result0_crd"].value,
    )
    assert cast(llir.Var, second_pointer.base).name == "Result0_crd_array"
    assert first["Result1_crd_array"].var.name == "Result1_crd_array"
    assert owner_children[1][0].name == "_known_nnz"
    assert owner_children[1][1].name == llir.KERNEL_CALL
    assert pointer_receivers[1].name == "Result1_crd_array"


@pytest.mark.parametrize(
    "level_types",
    (
        pytest.param(
            (LevelType.DENSE, LevelType.COMPRESSED),
            id="ds",
        ),
        pytest.param(
            (
                LevelType.DENSE,
                LevelType.COMPRESSED,
                LevelType.COMPRESSED,
            ),
            id="dss",
        ),
    ),
)
@pytest.mark.parametrize(
    "bound_type",
    (llir.DataType.INT, llir.DataType.INT64),
    ids=("int-bound", "int64-bound"),
)
def test_first_compressed_position_allocation_is_typed_fresh_and_rewritable(
    level_types: tuple[LevelType, ...],
    bound_type: llir.DataType,
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=level_types,
        dtype=torch.float32,
    )
    caller_bound = llir.Var("extent", bound_type)
    caller_offsets = llir.Var("_offset1", llir.DataType.STD_VECTOR_INT)

    first = assembler.emit_first_compressed_position_allocation(
        caller_bound,
        caller_offsets,
    )
    second = assembler.emit_first_compressed_position_allocation(
        caller_bound,
        caller_offsets,
    )

    assert [type(statement) for statement in first] == [
        llir.VarInit,
        llir.VarInit,
        llir.ForLoop,
    ]
    assert [type(statement) for statement in second] == [
        llir.VarInit,
        llir.VarInit,
        llir.ForLoop,
    ]
    owner = cast(llir.VarInit, first[0])
    pointer = cast(llir.VarInit, first[1])
    copy_loop = cast(llir.ForLoop, first[2])
    equal_owner = cast(llir.VarInit, second[0])
    equal_pointer = cast(llir.VarInit, second[1])
    equal_loop = cast(llir.ForLoop, second[2])

    assert owner == equal_owner
    assert hash(owner) == hash(equal_owner)
    assert owner is not equal_owner
    assert owner.var is not equal_owner.var
    assert owner.op == "="
    assert owner.cast is False
    _, empty, count = assert_result_array_owner(
        owner, "Result1_pos_array", llir.DataType.INT
    )
    _, equal_empty, equal_count = assert_result_array_owner(
        equal_owner, "Result1_pos_array", llir.DataType.INT
    )
    assert empty == equal_empty
    assert hash(empty) == hash(equal_empty)
    assert empty is not equal_empty
    assert empty.args[0] is not equal_empty.args[0]

    assert type(count) is llir.Cast
    extent_cast = cast(llir.Cast, count)
    equal_extent_cast = cast(llir.Cast, equal_count)
    assert extent_cast == equal_extent_cast
    assert hash(extent_cast) == hash(equal_extent_cast)
    assert extent_cast is not equal_extent_cast
    assert extent_cast.data_type is llir.DataType.INT64
    assert type(extent_cast.expr) is llir.Add
    cardinality = cast(llir.Add, extent_cast.expr)
    equal_cardinality = cast(llir.Add, equal_extent_cast.expr)
    assert cardinality == equal_cardinality
    assert hash(cardinality) == hash(equal_cardinality)
    assert cardinality is not equal_cardinality
    assert cardinality.op == "+"
    assert type(cardinality.left) is llir.Var
    extent_bound = cast(llir.Var, cardinality.left)
    assert extent_bound.name == "extent"
    assert extent_bound.type is bound_type
    assert extent_bound.is_ptr is False
    assert extent_bound.is_restrict is False
    assert extent_bound.tensor_access is None
    assert extent_bound is not caller_bound
    assert type(cardinality.right) is llir.Literal
    extent_increment = cast(llir.Literal, cardinality.right)
    assert extent_increment.value == 1
    assert extent_increment.data_type is llir.DataType.INT
    assert pointer == equal_pointer
    assert hash(pointer) == hash(equal_pointer)
    assert pointer is not equal_pointer
    assert pointer.var is not equal_pointer.var
    assert pointer.var.is_ptr is False
    assert pointer.var.is_restrict is False
    assert pointer.var.tensor_access is None
    assert pointer.op == "="
    assert pointer.cast is False
    _, data_ptr = assert_result_array_pointer(
        pointer,
        "Result1_pos_data",
        llir.DataType.PTR_INT,
        "Result1_pos_array",
        llir.DataType.INT,
    )
    _, equal_data_ptr = assert_result_array_pointer(
        equal_pointer,
        "Result1_pos_data",
        llir.DataType.PTR_INT,
        "Result1_pos_array",
        llir.DataType.INT,
    )
    assert data_ptr == equal_data_ptr
    assert hash(data_ptr) == hash(equal_data_ptr)
    assert data_ptr is not equal_data_ptr
    receiver = data_ptr.base
    equal_receiver = equal_data_ptr.base
    assert receiver is not owner.var
    assert receiver is not equal_receiver

    assert copy_loop is not equal_loop
    assert copy_loop.omp_parallel_for is False
    assert copy_loop.omp_schedule is None
    assert copy_loop.omp_num_threads is None
    assert copy_loop.omp_chunk_expr is None
    assert copy_loop.unroll is False
    assert copy_loop.simd is False
    assert copy_loop.before_parallel_body is None
    assert copy_loop.pre_parallel_body is None
    assert copy_loop.post_parallel_body is None
    assert copy_loop.scorch_index_var is None
    assert type(copy_loop.init) is llir.VarInit
    initialization = cast(llir.VarInit, copy_loop.init)
    assert initialization.var.name == "_i"
    assert initialization.var.type is llir.DataType.INT
    assert initialization.var.is_ptr is False
    assert initialization.var.is_restrict is False
    assert initialization.var.tensor_access is None
    assert initialization.op == "="
    assert initialization.cast is False
    assert type(initialization.value) is llir.Literal
    initial_zero = cast(llir.Literal, initialization.value)
    assert initial_zero.value == 0
    assert initial_zero.data_type is llir.DataType.INT

    assert type(copy_loop.cond) is llir.BinOp
    condition = cast(llir.BinOp, copy_loop.cond)
    assert type(condition) is llir.BinOp
    assert condition.op == "<="
    assert type(condition.left) is llir.Var
    condition_index = cast(llir.Var, condition.left)
    assert condition_index.name == "_i"
    assert condition_index.type is llir.DataType.INT
    assert type(condition.right) is llir.Var
    condition_bound = cast(llir.Var, condition.right)
    assert condition_bound.name == "extent"
    assert condition_bound.type is bound_type
    assert condition_bound.is_ptr is False
    assert condition_bound.is_restrict is False
    assert condition_bound.tensor_access is None
    assert condition_bound is not caller_bound
    assert condition_bound is not extent_bound

    assert type(copy_loop.update) is llir.Increment
    update = cast(llir.Increment, copy_loop.update)
    assert update.var.name == "_i"
    assert update.var.type is llir.DataType.INT
    assert len(copy_loop.body) == 1
    assert type(copy_loop.body[0]) is llir.Assign
    assignment = cast(llir.Assign, copy_loop.body[0])
    assert assignment.op is llir.AssignOp.ASSIGN
    assert assignment.cast is False
    assert type(assignment.var) is llir.ArrayAccess
    target = cast(llir.ArrayAccess, assignment.var)
    assert target.tensor_access is None
    assert type(target.array) is llir.Var
    target_pointer = cast(llir.Var, target.array)
    assert target_pointer.name == "Result1_pos_data"
    assert target_pointer.type is llir.DataType.PTR_INT
    assert target_pointer.is_ptr is False
    assert target_pointer.is_restrict is False
    assert target_pointer.tensor_access is None
    assert target_pointer is not pointer.var
    assert type(target.index) is llir.Var
    target_index = cast(llir.Var, target.index)
    assert target_index.name == "_i"
    assert target_index.type is llir.DataType.INT

    assert type(assignment.value) is llir.Cast
    value_cast = cast(llir.Cast, assignment.value)
    assert value_cast.data_type is llir.DataType.INT
    assert type(value_cast.expr) is llir.ArrayAccess
    source_access = cast(llir.ArrayAccess, value_cast.expr)
    assert source_access.tensor_access is None
    assert type(source_access.array) is llir.Var
    source_offsets = cast(llir.Var, source_access.array)
    assert source_offsets.name == "_offset1"
    assert source_offsets.type is llir.DataType.STD_VECTOR_INT
    assert source_offsets.is_ptr is False
    assert source_offsets.is_restrict is False
    assert source_offsets.tensor_access is None
    assert source_offsets is not caller_offsets
    assert type(source_access.index) is llir.Var
    source_index = cast(llir.Var, source_access.index)
    assert source_index.name == "_i"
    assert source_index.type is llir.DataType.INT
    index_references = (
        initialization.var,
        condition_index,
        update.var,
        target_index,
        source_index,
    )
    assert len({id(index) for index in index_references}) == len(index_references)

    expected_cpp = (
        "::scorch_array Result1_pos_array = "
        "::scorch_array_empty<int>(scorch_call, (int64_t)(extent + 1));\n"
        "int* Result1_pos_data = Result1_pos_array.data<int>();\n"
        "for (int _i = 0; _i <= extent; _i++) {\n"
        "  Result1_pos_data[_i] = (int)_offset1[_i];\n"
        "}"
    )
    assert LLIRLowerer().lower_llir(first) == expected_cpp
    assert LLIRLowerer().lower_llir(second) == expected_cpp

    def traversal_snapshot_and_ids(
        value: list[llir.Stmt],
        pass_name: str,
    ) -> tuple[tuple[tuple[str, ...], ...], set[int]]:
        paths: list[tuple[str, ...]] = []
        identities: set[int] = set()

        class Collector(LLIRWalker):
            def enter_node(
                self,
                node: llir.Node,
                path: tuple[str, ...],
            ) -> None:
                paths.append((*path, type(node).__name__))
                identities.add(id(node))

        Collector(LLIRTraversalContext(stage="test", pass_name=pass_name)).walk(value)
        return tuple(paths), identities

    first_snapshot, first_ids = traversal_snapshot_and_ids(
        first,
        "first_position_first",
    )
    second_snapshot, second_ids = traversal_snapshot_and_ids(
        second,
        "first_position_second",
    )
    assert first_snapshot == second_snapshot
    assert len(first_ids) == len(first_snapshot)
    assert len(second_ids) == len(second_snapshot)
    assert first_ids.isdisjoint(second_ids)
    assert id(caller_bound) not in first_ids | second_ids
    assert id(caller_offsets) not in first_ids | second_ids

    rewritten = cast(
        list[llir.Stmt],
        LLIRRewriter(
            LLIRTraversalContext(
                stage="test",
                pass_name="rewrite_first_compressed_position",
            )
        ).rewrite(first),
    )
    rewritten_snapshot, rewritten_ids = traversal_snapshot_and_ids(
        rewritten,
        "first_position_rewritten",
    )
    assert rewritten_snapshot == first_snapshot
    assert rewritten_ids.isdisjoint(first_ids)
    assert LLIRLowerer().lower_llir(rewritten) == expected_cpp

    class RenameFirstPositionReferences(LLIRRewriter):
        def rewrite_var(
            self,
            node: llir.Var,
            path: tuple[str, ...],
        ) -> llir.Var:
            rewritten_var = super().rewrite_var(node, path)
            rewritten_var.name = {
                "Result1_pos_array": "Renamed1_pos_array",
                "Result1_pos_data": "Renamed1_pos_data",
                "extent": "renamed_extent",
                "_offset1": "renamed_offsets",
                "_i": "renamed_i",
            }.get(node.name, node.name)
            return rewritten_var

    renamed = cast(
        list[llir.Stmt],
        RenameFirstPositionReferences(
            LLIRTraversalContext(
                stage="test",
                pass_name="rename_first_compressed_position",
            )
        ).rewrite(first),
    )
    renamed_cpp = LLIRLowerer().lower_llir(renamed)
    assert "Renamed1_pos_array" in renamed_cpp
    assert "Renamed1_pos_data" in renamed_cpp
    assert "renamed_extent" in renamed_cpp
    assert "renamed_offsets" in renamed_cpp
    assert "renamed_i" in renamed_cpp
    assert LLIRLowerer().lower_llir(first) == expected_cpp

    caller_bound.name = "caller_owned_bound"
    caller_offsets.name = "caller_owned_offsets"
    extent_bound.name = "first_owned_bound"
    source_offsets.name = "first_owned_offsets"
    assert LLIRLowerer().lower_llir(second) == expected_cpp
    assert LLIRLowerer().lower_llir(rewritten) == expected_cpp


@pytest.mark.parametrize(
    "level_types",
    (
        (),
        (LevelType.DENSE,),
        (LevelType.COMPRESSED,),
        (LevelType.DENSE, LevelType.COORDINATE),
        (LevelType.DENSE, LevelType.COMPRESSED, LevelType.DENSE),
    ),
)
def test_first_compressed_position_allocation_rejects_other_layouts(
    level_types: tuple[LevelType, ...],
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=level_types,
        dtype=torch.float32,
    )

    with pytest.raises(ValueError, match="one dense level"):
        assembler.emit_first_compressed_position_allocation(
            llir.Var("extent", llir.DataType.INT64),
            llir.Var("_offset1", llir.DataType.STD_VECTOR_INT),
        )


@pytest.mark.parametrize(
    ("argument", "field", "forged_value", "expected_message"),
    (
        pytest.param(
            "bound",
            "name",
            "not.an.identifier",
            "bound must be an identifier",
            id="bound-name",
        ),
        pytest.param(
            "bound",
            "type",
            llir.DataType.FLOAT32,
            "bound must be INT or INT64",
            id="bound-type",
        ),
        pytest.param(
            "bound",
            "is_ptr",
            True,
            "bound cannot be a pointer",
            id="bound-pointer",
        ),
        pytest.param(
            "bound",
            "is_restrict",
            True,
            "bound cannot be restrict-qualified",
            id="bound-restrict",
        ),
        pytest.param(
            "bound",
            "tensor_access",
            object(),
            "bound cannot carry tensor provenance",
            id="bound-provenance",
        ),
        pytest.param(
            "offsets",
            "name",
            "other_offsets",
            "offsets must be named _offset1",
            id="offsets-name",
        ),
        pytest.param(
            "offsets",
            "type",
            llir.DataType.STD_VECTOR_C_INT,
            "offsets must have STD_VECTOR_INT type",
            id="offsets-type",
        ),
        pytest.param(
            "offsets",
            "is_ptr",
            True,
            "offsets cannot be a pointer",
            id="offsets-pointer",
        ),
        pytest.param(
            "offsets",
            "is_restrict",
            True,
            "offsets cannot be restrict-qualified",
            id="offsets-restrict",
        ),
        pytest.param(
            "offsets",
            "tensor_access",
            object(),
            "offsets cannot carry tensor provenance",
            id="offsets-provenance",
        ),
    ),
)
def test_first_compressed_position_allocation_validates_every_boundary_field(
    argument: str,
    field: str,
    forged_value: object,
    expected_message: str,
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    bound = llir.Var("extent", llir.DataType.INT64)
    offsets = llir.Var("_offset1", llir.DataType.STD_VECTOR_INT)
    object.__setattr__(bound if argument == "bound" else offsets, field, forged_value)

    with pytest.raises((TypeError, ValueError), match=expected_message):
        assembler.emit_first_compressed_position_allocation(bound, offsets)


@pytest.mark.parametrize("argument", ("bound", "offsets"))
@pytest.mark.parametrize(
    "missing_field",
    ("name", "type", "is_ptr", "is_restrict", "tensor_access"),
)
def test_first_compressed_position_allocation_rejects_missing_boundary_fields(
    argument: str,
    missing_field: str,
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    complete_fields = {
        "name": "extent" if argument == "bound" else "_offset1",
        "type": (
            llir.DataType.INT64 if argument == "bound" else llir.DataType.STD_VECTOR_INT
        ),
        "is_ptr": False,
        "is_restrict": False,
        "tensor_access": None,
    }
    incomplete = object.__new__(llir.Var)
    for field, value in complete_fields.items():
        if field != missing_field:
            object.__setattr__(incomplete, field, value)
    bound = (
        incomplete if argument == "bound" else llir.Var("extent", llir.DataType.INT64)
    )
    offsets = (
        incomplete
        if argument == "offsets"
        else llir.Var("_offset1", llir.DataType.STD_VECTOR_INT)
    )

    with pytest.raises(TypeError, match=f"{argument} must be a complete LLIR Var"):
        assembler.emit_first_compressed_position_allocation(bound, offsets)


@pytest.mark.parametrize("argument", ("bound", "offsets"))
def test_first_compressed_position_allocation_rejects_extra_boundary_fields(
    argument: str,
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    bound = llir.Var("extent", llir.DataType.INT64)
    offsets = llir.Var("_offset1", llir.DataType.STD_VECTOR_INT)
    object.__setattr__(bound if argument == "bound" else offsets, "extra", object())

    with pytest.raises(TypeError, match=f"{argument} must be a complete LLIR Var"):
        assembler.emit_first_compressed_position_allocation(bound, offsets)


@pytest.mark.parametrize("argument", ("bound", "offsets"))
def test_first_compressed_position_allocation_rejects_boundary_subclasses(
    argument: str,
) -> None:
    class UnknownVar(llir.Var):
        pass

    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    bound = (
        UnknownVar("extent", llir.DataType.INT64)
        if argument == "bound"
        else llir.Var("extent", llir.DataType.INT64)
    )
    offsets = (
        UnknownVar("_offset1", llir.DataType.STD_VECTOR_INT)
        if argument == "offsets"
        else llir.Var("_offset1", llir.DataType.STD_VECTOR_INT)
    )

    with pytest.raises(TypeError, match=f"{argument} must be an exact LLIR Var"):
        assembler.emit_first_compressed_position_allocation(bound, offsets)


@pytest.mark.parametrize("argument", ("bound", "offsets"))
def test_first_compressed_position_allocation_rejects_non_vars(argument: str) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    bound = (
        cast(llir.Var, object())
        if argument == "bound"
        else llir.Var(
            "extent",
            llir.DataType.INT64,
        )
    )
    offsets = (
        cast(llir.Var, object())
        if argument == "offsets"
        else llir.Var(
            "_offset1",
            llir.DataType.STD_VECTOR_INT,
        )
    )

    with pytest.raises(TypeError, match=f"{argument} must be an exact LLIR Var"):
        assembler.emit_first_compressed_position_allocation(bound, offsets)


def test_first_compressed_position_allocation_rejects_assembler_subclasses() -> None:
    class ResultAssemblerSubclass(ResultTensorAssembler):
        pass

    assembler = ResultAssemblerSubclass(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )

    with pytest.raises(TypeError, match="exact ResultTensorAssembler"):
        assembler.emit_first_compressed_position_allocation(
            llir.Var("extent", llir.DataType.INT64),
            llir.Var("_offset1", llir.DataType.STD_VECTOR_INT),
        )


@pytest.mark.parametrize(
    "level_types",
    (
        pytest.param(
            (LevelType.DENSE, LevelType.COMPRESSED),
            id="ds",
        ),
        pytest.param(
            (
                LevelType.DENSE,
                LevelType.COMPRESSED,
                LevelType.COMPRESSED,
            ),
            id="dss",
        ),
    ),
)
def test_compressed_coordinate_torch_owners_are_typed_fresh_and_ordered(
    level_types: tuple[LevelType, ...],
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=level_types,
        dtype=torch.float32,
    )
    compressed_levels = tuple(range(1, len(level_types)))
    totals = tuple(
        llir.Var(f"_total{level}", llir.DataType.INT64) for level in compressed_levels
    )

    first = assembler.emit_compressed_coordinate_allocations(totals)
    second = assembler.emit_compressed_coordinate_allocations(totals)

    expected_names = [
        name
        for level in compressed_levels
        for name in (f"Result{level}_crd_array", f"Result{level}_crd_data")
    ]
    assert [type(statement) for statement in first] == [llir.VarInit] * (
        2 * len(compressed_levels)
    )
    assert [cast(llir.VarInit, statement).var.name for statement in first] == (
        expected_names
    )
    assert first == second
    assert [hash(statement) for statement in first] == [
        hash(statement) for statement in second
    ]

    owned_children: list[llir.Node] = []
    expected_cpp: list[str] = []
    for index, level in enumerate(compressed_levels):
        owner = cast(llir.VarInit, first[2 * index])
        pointer = cast(llir.VarInit, first[2 * index + 1])
        equal_owner = cast(llir.VarInit, second[2 * index])
        equal_pointer = cast(llir.VarInit, second[2 * index + 1])
        owner_name = f"Result{level}_crd_array"
        pointer_name = f"Result{level}_crd_data"

        assert owner is not equal_owner
        assert owner.var is not equal_owner.var
        assert owner.op == "="
        assert owner.cast is False
        _, empty, count = assert_result_array_owner(
            owner, owner_name, llir.DataType.INT
        )
        _, equal_empty, equal_count = assert_result_array_owner(
            equal_owner, owner_name, llir.DataType.INT
        )
        assert type(count) is llir.Var
        total = cast(llir.Var, count)
        assert total.name == f"_total{level}"
        assert total.type is llir.DataType.INT64
        assert total.is_ptr is False
        assert total.is_restrict is False
        assert total.tensor_access is None
        assert total is not totals[index]
        assert empty == equal_empty
        assert hash(empty) == hash(equal_empty)
        assert empty is not equal_empty
        assert total is not equal_count
        call = cast(llir.Var, empty.args[0])
        assert call is not equal_empty.args[0]

        assert pointer is not equal_pointer
        assert pointer.var is not equal_pointer.var
        assert pointer.var.is_ptr is False
        assert pointer.var.is_restrict is False
        assert pointer.var.tensor_access is None
        assert pointer.op == "="
        assert pointer.cast is False
        _, data_ptr = assert_result_array_pointer(
            pointer, pointer_name, llir.DataType.PTR_INT, owner_name, llir.DataType.INT
        )
        _, equal_data_ptr = assert_result_array_pointer(
            equal_pointer,
            pointer_name,
            llir.DataType.PTR_INT,
            owner_name,
            llir.DataType.INT,
        )
        receiver = cast(llir.Var, data_ptr.base)
        assert data_ptr == equal_data_ptr
        assert hash(data_ptr) == hash(equal_data_ptr)
        assert data_ptr is not equal_data_ptr
        assert receiver is not equal_data_ptr.base
        assert receiver is not owner.var
        owned_children.extend((total, call, receiver))
        expected_cpp.extend(
            (
                f"::scorch_array {owner_name} = "
                f"::scorch_array_empty<int>(scorch_call, {total.name});",
                f"int* {pointer_name} = {owner_name}.data<int>();",
            )
        )

    assert len({id(child) for child in owned_children}) == len(owned_children)
    assert LLIRLowerer().lower_llir(first) == "\n".join(expected_cpp)
    totals[0].name = "caller_owned_total"
    first_owner = cast(llir.VarInit, first[0])
    first_empty = cast(llir.FunctionCall, first_owner.value)
    assert cast(llir.Var, first_empty.args[1]).name == "_total1"
    cast(llir.Var, first_empty.args[1]).name = "owned_total"
    first_pointer = cast(llir.VarInit, first[1])
    first_call = cast(llir.MemberCall, first_pointer.value)
    cast(llir.Var, first_call.base).name = "owned_receiver"
    second_owner = cast(llir.VarInit, second[0])
    second_empty = cast(llir.FunctionCall, second_owner.value)
    assert cast(llir.Var, second_empty.args[1]).name == "_total1"
    second_pointer = cast(llir.VarInit, second[1])
    second_call = cast(llir.MemberCall, second_pointer.value)
    assert cast(llir.Var, second_call.base).name == "Result1_crd_array"
    if len(compressed_levels) == 2:
        sibling_owner = cast(llir.VarInit, first[2])
        sibling_empty = cast(llir.FunctionCall, sibling_owner.value)
        assert cast(llir.Var, sibling_empty.args[1]).name == "_total2"


@pytest.mark.parametrize(
    "level_types",
    (
        (),
        (LevelType.DENSE,),
        (LevelType.COMPRESSED,),
        (LevelType.DENSE, LevelType.COORDINATE),
        (LevelType.DENSE, LevelType.COMPRESSED, LevelType.DENSE),
    ),
)
def test_compressed_coordinate_torch_owner_rejects_other_layouts(
    level_types: tuple[LevelType, ...],
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=level_types,
        dtype=torch.float32,
    )

    with pytest.raises(ValueError):
        assembler.emit_compressed_coordinate_allocations(())


def test_compressed_coordinate_torch_owner_rejects_invalid_total_references() -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    valid = llir.Var("_total1", llir.DataType.INT64)

    with pytest.raises(TypeError, match="immutable Var tuple"):
        assembler.emit_compressed_coordinate_allocations([valid])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="match the compressed levels"):
        assembler.emit_compressed_coordinate_allocations(())

    class UnknownTotal(llir.Var):
        pass

    invalid_totals = (
        UnknownTotal("_total1", llir.DataType.INT64),
        llir.Var("_total2", llir.DataType.INT64),
        llir.Var("_total1", llir.DataType.INT),
        llir.Var("_total1", llir.DataType.INT64, is_ptr=True),
        llir.Var("_total1", llir.DataType.INT64, is_restrict=True),
        llir.Var(
            "_total1",
            llir.DataType.INT64,
            tensor_access=cast(llir.TensorAccessMetadata, object()),
        ),
    )
    for total in invalid_totals:
        with pytest.raises((TypeError, ValueError)):
            assembler.emit_compressed_coordinate_allocations((total,))

    class ResultAssemblerSubclass(ResultTensorAssembler):
        pass

    subclass = ResultAssemblerSubclass(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    with pytest.raises(TypeError, match="exact ResultTensorAssembler"):
        subclass.emit_compressed_coordinate_allocations((valid,))


@pytest.mark.parametrize(
    "level_types",
    (
        pytest.param(
            (
                LevelType.DENSE,
                LevelType.COMPRESSED,
                LevelType.COMPRESSED,
            ),
            id="dss",
        ),
        pytest.param(
            (
                LevelType.DENSE,
                LevelType.COMPRESSED,
                LevelType.COMPRESSED,
                LevelType.COMPRESSED,
            ),
            id="dsss",
        ),
    ),
)
def test_deeper_compressed_position_allocations_are_typed_fresh_and_ordered(
    level_types: tuple[LevelType, ...],
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=level_types,
        dtype=torch.float32,
    )
    compressed_levels = tuple(range(1, len(level_types)))
    deeper_levels = compressed_levels[1:]
    totals = tuple(
        llir.Var(f"_total{level}", llir.DataType.INT64) for level in compressed_levels
    )

    first = assembler.emit_deeper_compressed_position_allocations(totals)
    second = assembler.emit_deeper_compressed_position_allocations(totals)
    coordinate_allocations = assembler.emit_compressed_coordinate_allocations(totals)

    expected_types = [
        statement_type
        for _ in deeper_levels
        for statement_type in (llir.VarInit, llir.VarInit, llir.Assign)
    ]
    expected_names = [
        name
        for level in deeper_levels
        for name in (
            f"Result{level}_pos_array",
            f"Result{level}_pos_data",
        )
    ]
    assert [type(statement) for statement in first] == expected_types
    assert [
        cast(llir.VarInit, statement).var.name
        for statement in first
        if type(statement) is llir.VarInit
    ] == expected_names
    assert first == second

    owned_children: list[llir.Node] = []
    equal_children: list[llir.Node] = []
    expected_cpp: list[str] = []
    parent_references: list[llir.Var] = []
    for index, level in enumerate(deeper_levels):
        offset = 3 * index
        owner = cast(llir.VarInit, first[offset])
        pointer = cast(llir.VarInit, first[offset + 1])
        sentinel = cast(llir.Assign, first[offset + 2])
        equal_owner = cast(llir.VarInit, second[offset])
        equal_pointer = cast(llir.VarInit, second[offset + 1])
        equal_sentinel = cast(llir.Assign, second[offset + 2])
        owner_name = f"Result{level}_pos_array"
        pointer_name = f"Result{level}_pos_data"
        parent_name = f"_total{level - 1}"

        assert owner == equal_owner
        assert hash(owner) == hash(equal_owner)
        assert owner is not equal_owner
        assert owner.var is not equal_owner.var
        assert owner.op == "="
        assert owner.cast is False
        _, empty, count = assert_result_array_owner(
            owner, owner_name, llir.DataType.INT
        )
        _, equal_empty, equal_count = assert_result_array_owner(
            equal_owner, owner_name, llir.DataType.INT
        )
        assert empty == equal_empty
        assert hash(empty) == hash(equal_empty)
        assert empty is not equal_empty
        call = cast(llir.Var, empty.args[0])
        equal_call = cast(llir.Var, equal_empty.args[0])
        assert call is not equal_call
        assert type(count) is llir.Add
        assert type(equal_count) is llir.Add
        parent_extent = cast(llir.Add, count)
        equal_parent_extent = cast(llir.Add, equal_count)
        assert parent_extent == equal_parent_extent
        assert hash(parent_extent) == hash(equal_parent_extent)
        assert parent_extent is not equal_parent_extent
        assert parent_extent.op == "+"
        assert type(parent_extent.left) is llir.Var
        assert type(equal_parent_extent.left) is llir.Var
        parent_total = cast(llir.Var, parent_extent.left)
        equal_parent_total = cast(llir.Var, equal_parent_extent.left)
        assert parent_total is not equal_parent_total
        assert parent_total is not totals[index]
        assert parent_total.name == parent_name
        assert parent_total.type is llir.DataType.INT64
        assert parent_total.is_ptr is False
        assert parent_total.is_restrict is False
        assert parent_total.tensor_access is None
        assert type(parent_extent.right) is llir.Literal
        assert type(equal_parent_extent.right) is llir.Literal
        extent_sentinel = cast(llir.Literal, parent_extent.right)
        equal_extent_sentinel = cast(llir.Literal, equal_parent_extent.right)
        assert extent_sentinel is not equal_extent_sentinel
        assert extent_sentinel.value == 1
        assert extent_sentinel.data_type is llir.DataType.INT

        assert pointer == equal_pointer
        assert hash(pointer) == hash(equal_pointer)
        assert pointer is not equal_pointer
        assert pointer.var is not equal_pointer.var
        assert pointer.var.is_ptr is False
        assert pointer.var.is_restrict is False
        assert pointer.var.tensor_access is None
        assert pointer.op == "="
        assert pointer.cast is False
        _, data_ptr = assert_result_array_pointer(
            pointer, pointer_name, llir.DataType.PTR_INT, owner_name, llir.DataType.INT
        )
        _, equal_data_ptr = assert_result_array_pointer(
            equal_pointer,
            pointer_name,
            llir.DataType.PTR_INT,
            owner_name,
            llir.DataType.INT,
        )
        assert data_ptr == equal_data_ptr
        assert hash(data_ptr) == hash(equal_data_ptr)
        assert data_ptr is not equal_data_ptr
        receiver = data_ptr.base
        equal_receiver = equal_data_ptr.base
        assert receiver is not equal_receiver
        assert receiver is not owner.var

        assert sentinel == equal_sentinel
        assert sentinel is not equal_sentinel
        assert sentinel.op is llir.AssignOp.ASSIGN
        assert sentinel.cast is False
        assert type(sentinel.var) is llir.ArrayAccess
        assert type(equal_sentinel.var) is llir.ArrayAccess
        target = cast(llir.ArrayAccess, sentinel.var)
        equal_target = cast(llir.ArrayAccess, equal_sentinel.var)
        assert target == equal_target
        assert hash(target) == hash(equal_target)
        assert target is not equal_target
        assert target.tensor_access is None
        assert type(target.array) is llir.Var
        assert type(equal_target.array) is llir.Var
        target_pointer = cast(llir.Var, target.array)
        equal_target_pointer = cast(llir.Var, equal_target.array)
        assert target_pointer is not equal_target_pointer
        assert target_pointer is not pointer.var
        assert target_pointer.name == pointer_name
        assert target_pointer.type is llir.DataType.PTR_INT
        assert target_pointer.is_ptr is False
        assert target_pointer.is_restrict is False
        assert target_pointer.tensor_access is None
        assert type(target.index) is llir.Literal
        assert type(equal_target.index) is llir.Literal
        target_index = cast(llir.Literal, target.index)
        equal_target_index = cast(llir.Literal, equal_target.index)
        assert target_index is not equal_target_index
        assert target_index.value == 0
        assert target_index.data_type is llir.DataType.INT
        assert type(sentinel.value) is llir.Literal
        assert type(equal_sentinel.value) is llir.Literal
        sentinel_value = cast(llir.Literal, sentinel.value)
        equal_sentinel_value = cast(llir.Literal, equal_sentinel.value)
        assert sentinel_value is not equal_sentinel_value
        assert sentinel_value.value == 0
        assert sentinel_value.data_type is llir.DataType.INT

        owned_children.extend(
            (
                owner.var,
                empty,
                call,
                parent_extent,
                parent_total,
                extent_sentinel,
                pointer.var,
                data_ptr,
                receiver,
                target,
                target_pointer,
                target_index,
                sentinel_value,
            )
        )
        equal_children.extend(
            (
                equal_owner.var,
                equal_empty,
                equal_call,
                equal_parent_extent,
                equal_parent_total,
                equal_extent_sentinel,
                equal_pointer.var,
                equal_data_ptr,
                equal_receiver,
                equal_target,
                equal_target_pointer,
                equal_target_index,
                equal_sentinel_value,
            )
        )
        parent_references.append(parent_total)
        expected_cpp.extend(
            (
                f"::scorch_array {owner_name} = "
                f"::scorch_array_empty<int>(scorch_call, {parent_name} + 1);",
                f"int* {pointer_name} = {owner_name}.data<int>();",
                f"{pointer_name}[0] = 0;",
            )
        )

    assert len({id(child) for child in owned_children}) == len(owned_children)
    assert len({id(child) for child in equal_children}) == len(equal_children)
    assert not {id(child) for child in owned_children} & {
        id(child) for child in equal_children
    }
    assert not any(type(statement) is llir.RawStmt for statement in first)
    assert LLIRLowerer().lower_llir(first) == "\n".join(expected_cpp)

    first_coordinate_owner = cast(llir.VarInit, coordinate_allocations[0])
    first_coordinate_empty = cast(llir.FunctionCall, first_coordinate_owner.value)
    coordinate_total = cast(llir.Var, first_coordinate_empty.args[1])
    assert coordinate_total is not parent_references[0]
    assert coordinate_total is not totals[0]
    totals[0].name = "caller_owned_total"
    assert coordinate_total.name == "_total1"
    assert parent_references[0].name == "_total1"
    coordinate_total.name = "coordinate_owned_total"
    assert parent_references[0].name == "_total1"
    parent_references[0].name = "position_owned_total"
    assert coordinate_total.name == "coordinate_owned_total"
    equal_first_owner = cast(llir.VarInit, second[0])
    equal_first_empty = cast(llir.FunctionCall, equal_first_owner.value)
    equal_first_add = cast(llir.Add, equal_first_empty.args[1])
    assert cast(llir.Var, equal_first_add.left).name == "_total1"
    if len(deeper_levels) == 2:
        sibling_owner = cast(llir.VarInit, first[3])
        sibling_empty = cast(llir.FunctionCall, sibling_owner.value)
        sibling_add = cast(llir.Add, sibling_empty.args[1])
        assert cast(llir.Var, sibling_add.left).name == "_total2"


@pytest.mark.parametrize(
    "level_types",
    (
        (),
        (LevelType.DENSE,),
        (LevelType.COMPRESSED,),
        (LevelType.DENSE, LevelType.COMPRESSED),
        (LevelType.COMPRESSED, LevelType.COMPRESSED, LevelType.COMPRESSED),
        (LevelType.DENSE, LevelType.COORDINATE, LevelType.COMPRESSED),
        (LevelType.DENSE, LevelType.COMPRESSED, LevelType.DENSE),
    ),
)
def test_deeper_compressed_position_allocations_reject_other_layouts(
    level_types: tuple[LevelType, ...],
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=level_types,
        dtype=torch.float32,
    )

    with pytest.raises(ValueError, match="one dense level"):
        assembler.emit_deeper_compressed_position_allocations(())


def test_deeper_compressed_position_allocations_reject_invalid_tuple_shape() -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(
            LevelType.DENSE,
            LevelType.COMPRESSED,
            LevelType.COMPRESSED,
        ),
        dtype=torch.float32,
    )
    totals = (
        llir.Var("_total1", llir.DataType.INT64),
        llir.Var("_total2", llir.DataType.INT64),
    )

    with pytest.raises(TypeError, match="immutable Var tuple"):
        assembler.emit_deeper_compressed_position_allocations(  # type: ignore[arg-type]
            list(totals)
        )
    with pytest.raises(ValueError, match="match the compressed levels"):
        assembler.emit_deeper_compressed_position_allocations(totals[:-1])
    with pytest.raises(ValueError, match="match the compressed levels"):
        assembler.emit_deeper_compressed_position_allocations(
            totals + (llir.Var("_total3", llir.DataType.INT64),)
        )


@pytest.mark.parametrize(
    "total_index",
    (0, 1, 2),
    ids=("used-total1", "used-total2", "unused-total3"),
)
@pytest.mark.parametrize(
    ("field", "forged_value"),
    (
        pytest.param("name", "forged_total", id="name"),
        pytest.param("type", llir.DataType.INT, id="type"),
        pytest.param("is_ptr", True, id="pointer"),
        pytest.param("is_restrict", True, id="restrict"),
        pytest.param("tensor_access", object(), id="provenance"),
    ),
)
def test_deeper_compressed_position_allocations_validate_every_total_field(
    total_index: int,
    field: str,
    forged_value: object,
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(
            LevelType.DENSE,
            LevelType.COMPRESSED,
            LevelType.COMPRESSED,
            LevelType.COMPRESSED,
        ),
        dtype=torch.float32,
    )
    totals = [llir.Var(f"_total{level}", llir.DataType.INT64) for level in range(1, 4)]
    object.__setattr__(totals[total_index], field, forged_value)

    with pytest.raises((TypeError, ValueError)):
        assembler.emit_deeper_compressed_position_allocations(tuple(totals))


@pytest.mark.parametrize(
    "total_index",
    (0, 1, 2),
    ids=("used-total1", "used-total2", "unused-total3"),
)
@pytest.mark.parametrize(
    "missing_field",
    ("name", "type", "is_ptr", "is_restrict", "tensor_access"),
)
def test_deeper_compressed_position_allocations_reject_missing_total_fields(
    total_index: int,
    missing_field: str,
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(
            LevelType.DENSE,
            LevelType.COMPRESSED,
            LevelType.COMPRESSED,
            LevelType.COMPRESSED,
        ),
        dtype=torch.float32,
    )
    totals = [llir.Var(f"_total{level}", llir.DataType.INT64) for level in range(1, 4)]
    missing = object.__new__(llir.Var)
    complete_fields = {
        "name": f"_total{total_index + 1}",
        "type": llir.DataType.INT64,
        "is_ptr": False,
        "is_restrict": False,
        "tensor_access": None,
    }
    for field, value in complete_fields.items():
        if field != missing_field:
            object.__setattr__(missing, field, value)
    totals[total_index] = missing

    with pytest.raises(TypeError, match="complete LLIR Vars"):
        assembler.emit_deeper_compressed_position_allocations(tuple(totals))


@pytest.mark.parametrize("total_index", (0, 1, 2))
def test_deeper_compressed_position_allocations_reject_total_subclasses(
    total_index: int,
) -> None:
    class UnknownTotal(llir.Var):
        pass

    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(
            LevelType.DENSE,
            LevelType.COMPRESSED,
            LevelType.COMPRESSED,
            LevelType.COMPRESSED,
        ),
        dtype=torch.float32,
    )
    totals = [llir.Var(f"_total{level}", llir.DataType.INT64) for level in range(1, 4)]
    totals[total_index] = UnknownTotal(
        f"_total{total_index + 1}",
        llir.DataType.INT64,
    )

    with pytest.raises(TypeError, match="exact LLIR Vars"):
        assembler.emit_deeper_compressed_position_allocations(tuple(totals))


def test_deeper_compressed_position_allocations_reject_assembler_subclasses() -> None:
    class ResultAssemblerSubclass(ResultTensorAssembler):
        pass

    assembler = ResultAssemblerSubclass(
        name="Result",
        level_types=(
            LevelType.DENSE,
            LevelType.COMPRESSED,
            LevelType.COMPRESSED,
        ),
        dtype=torch.float32,
    )
    totals = (
        llir.Var("_total1", llir.DataType.INT64),
        llir.Var("_total2", llir.DataType.INT64),
    )

    with pytest.raises(TypeError, match="exact ResultTensorAssembler"):
        assembler.emit_deeper_compressed_position_allocations(totals)


@pytest.mark.parametrize("dimension", range(1, 6), ids=lambda value: f"dim-{value}")
@pytest.mark.parametrize(
    ("scalar_type", "enum_prefix"),
    (
        pytest.param(llir.DataType.FLOAT32, "FLOAT32", id="float32"),
        pytest.param(llir.DataType.FLOAT64, "FLOAT64", id="float64"),
        pytest.param(llir.DataType.INT32, "INT32", id="int32"),
        pytest.param(llir.DataType.INT64, "INT64", id="int64"),
        pytest.param(llir.DataType.INT8, "INT8", id="int8"),
        pytest.param(llir.DataType.UINT8, "UINT8", id="uint8"),
    ),
)
def test_canonical_coo_workspace_types_cover_every_supported_dimension(
    scalar_type: llir.DataType,
    enum_prefix: str,
    dimension: int,
) -> None:
    expected = llir.DataType[f"COO_WORKSPACE_{enum_prefix}_{dimension}"]

    actual = llir.DataType.coo_workspace_type_with_dim(scalar_type, dimension)

    assert actual is expected
    assert actual.value == f"coo_workspace<{scalar_type.value}, {dimension}>"


@pytest.mark.parametrize(
    "scalar_type",
    (
        llir.DataType.FLOAT32,
        llir.DataType.FLOAT64,
        llir.DataType.INT32,
        llir.DataType.INT64,
        llir.DataType.INT8,
        llir.DataType.UINT8,
    ),
)
def test_canonical_coo_workspace_type_zero_dimension_is_the_scalar(
    scalar_type: llir.DataType,
) -> None:
    assert llir.DataType.coo_workspace_type_with_dim(scalar_type, 0) is scalar_type


@pytest.mark.parametrize("dimension", (-1,), ids=("negative",))
@pytest.mark.parametrize(
    "scalar_type",
    (
        llir.DataType.FLOAT32,
        llir.DataType.FLOAT64,
        llir.DataType.INT32,
        llir.DataType.INT64,
        llir.DataType.INT8,
        llir.DataType.UINT8,
    ),
)
def test_canonical_coo_workspace_types_fail_closed_outside_supported_dimensions(
    scalar_type: llir.DataType,
    dimension: int,
) -> None:
    # A rank above 5 is supported: test_coo_workspace_rank_general.py.
    with pytest.raises(ValueError, match="is not a valid DataType"):
        llir.DataType.coo_workspace_type_with_dim(scalar_type, dimension)


@pytest.mark.parametrize(
    ("element_spelling", "enum_suffix"),
    (
        pytest.param("float", "FLOAT32", id="float"),
        pytest.param("double", "FLOAT64", id="double"),
        pytest.param("int", "INT", id="int"),
        pytest.param("int32_t", "INT32", id="int32"),
        pytest.param("int64_t", "INT64", id="int64"),
        pytest.param("long long", "LONG_LONG", id="long-long"),
        pytest.param("int8_t", "INT8", id="int8"),
        pytest.param("uint8_t", "UINT8", id="uint8"),
    ),
)
def test_linked_list_workspace_pool_types_cover_every_recognized_spelling(
    element_spelling: str,
    enum_suffix: str,
) -> None:
    expected = llir.DataType[f"STD_VECTOR_LINKED_LIST_WORKSPACE_1D_{enum_suffix}"]

    actual = llir.DataType.linked_list_workspace_pool_type(element_spelling)

    assert actual is expected
    assert actual.value == (
        f"std::vector<linked_list_workspace_1d<{element_spelling}>>"
    )


@pytest.mark.parametrize(
    "element_spelling",
    ("half", "float; }", "unsigned", ""),
    ids=("unsupported", "free-form", "unmapped", "empty"),
)
def test_linked_list_workspace_pool_types_fail_closed_on_free_form_spellings(
    element_spelling: str,
) -> None:
    with pytest.raises(ValueError, match="is not a valid DataType"):
        llir.DataType.linked_list_workspace_pool_type(element_spelling)


def test_linked_list_workspace_pool_type_rejects_non_string_coercion() -> None:
    class FloatSpelling:
        def __str__(self) -> str:
            return "float"

    with pytest.raises(TypeError, match="must be a string"):
        llir.DataType.linked_list_workspace_pool_type(  # type: ignore[arg-type]
            FloatSpelling()
        )


@pytest.mark.parametrize(
    ("level_types", "leaf"),
    (
        pytest.param(
            (LevelType.DENSE, LevelType.COMPRESSED),
            1,
            id="ds",
        ),
        pytest.param(
            (
                LevelType.DENSE,
                LevelType.COMPRESSED,
                LevelType.COMPRESSED,
            ),
            2,
            id="dss",
        ),
    ),
)
@pytest.mark.parametrize(
    ("dtype", "c_type", "pointer_type"),
    (
        pytest.param(
            torch.float32,
            llir.DataType.FLOAT32,
            llir.DataType.PTR_FLOAT32,
            id="float32",
        ),
        pytest.param(
            torch.float64,
            llir.DataType.FLOAT64,
            llir.DataType.PTR_FLOAT64,
            id="float64",
        ),
        pytest.param(
            torch.int32,
            llir.DataType.INT32,
            llir.DataType.PTR_INT_32,
            id="int32",
        ),
        pytest.param(
            torch.int64,
            llir.DataType.INT64,
            llir.DataType.PTR_INT_64,
            id="int64",
        ),
        pytest.param(
            torch.int8,
            llir.DataType.INT8,
            llir.DataType.PTR_INT8,
            id="int8",
        ),
        pytest.param(
            torch.uint8,
            llir.DataType.UINT8,
            llir.DataType.PTR_UINT8,
            id="uint8",
        ),
    ),
)
def test_compressed_value_allocation_is_typed_fresh_and_rewritable(
    level_types: tuple[LevelType, ...],
    leaf: int,
    dtype: torch.dtype,
    c_type: llir.DataType,
    pointer_type: llir.DataType,
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=level_types,
        dtype=dtype,
    )
    caller_total = llir.Var(f"_total{leaf}", llir.DataType.INT64)

    first = assembler.emit_compressed_value_allocation(caller_total)
    second = assembler.emit_compressed_value_allocation(caller_total)

    assert [type(statement) for statement in first] == [llir.VarInit, llir.VarInit]
    assert not any(type(statement) is llir.RawStmt for statement in first)
    assert first == second
    assert [hash(statement) for statement in first] == [
        hash(statement) for statement in second
    ]

    owner = cast(llir.VarInit, first[0])
    pointer = cast(llir.VarInit, first[1])
    equal_owner = cast(llir.VarInit, second[0])
    equal_pointer = cast(llir.VarInit, second[1])
    assert owner is not equal_owner
    assert owner.var is not equal_owner.var
    assert owner.op == "="
    assert owner.cast is False
    _, empty, count = assert_result_array_owner(owner, "Result_values_array", c_type)
    _, equal_empty, equal_count = assert_result_array_owner(
        equal_owner, "Result_values_array", c_type
    )
    assert empty == equal_empty
    assert hash(empty) == hash(equal_empty)
    assert empty is not equal_empty
    assert empty.args[0] is not equal_empty.args[0]
    assert type(count) is llir.Var
    total = cast(llir.Var, count)
    equal_total = cast(llir.Var, equal_count)
    assert total == equal_total
    assert hash(total) == hash(equal_total)
    assert total is not equal_total
    assert total is not caller_total
    assert total.name == f"_total{leaf}"
    assert total.type is llir.DataType.INT64
    assert total.is_ptr is False
    assert total.is_restrict is False
    assert total.tensor_access is None

    assert pointer is not equal_pointer
    assert pointer.var is not equal_pointer.var
    assert pointer.var.is_ptr is False
    assert pointer.var.is_restrict is False
    assert pointer.var.tensor_access is None
    assert pointer.op == "="
    assert pointer.cast is False
    assert llir.DataType.ptr_type(c_type) is pointer_type
    _, data_ptr = assert_result_array_pointer(
        pointer, "Result_values_data", pointer_type, "Result_values_array", c_type
    )
    _, equal_data_ptr = assert_result_array_pointer(
        equal_pointer, "Result_values_data", pointer_type, "Result_values_array", c_type
    )
    assert data_ptr == equal_data_ptr
    assert hash(data_ptr) == hash(equal_data_ptr)
    assert data_ptr is not equal_data_ptr
    receiver = cast(llir.Var, data_ptr.base)
    equal_receiver = equal_data_ptr.base
    assert receiver is not owner.var
    assert receiver is not equal_receiver

    expected_cpp = (
        "::scorch_array Result_values_array = "
        f"::scorch_array_empty<{c_type.value}>(scorch_call, {total.name});\n"
        f"{c_type.value}* Result_values_data = "
        f"Result_values_array.data<{c_type.value}>();"
    )
    assert LLIRLowerer().lower_llir(first) == expected_cpp
    assert LLIRLowerer().lower_llir(second) == expected_cpp

    def traversal_snapshot_and_ids(
        value: list[llir.Stmt],
        pass_name: str,
    ) -> tuple[tuple[tuple[str, ...], ...], set[int]]:
        paths: list[tuple[str, ...]] = []
        identities: set[int] = set()

        class Collector(LLIRWalker):
            def enter_node(
                self,
                node: llir.Node,
                path: tuple[str, ...],
            ) -> None:
                paths.append((*path, type(node).__name__))
                identities.add(id(node))

        Collector(LLIRTraversalContext(stage="test", pass_name=pass_name)).walk(value)
        return tuple(paths), identities

    first_snapshot, first_ids = traversal_snapshot_and_ids(first, "value_first")
    second_snapshot, second_ids = traversal_snapshot_and_ids(second, "value_second")
    assert first_snapshot == second_snapshot
    assert len(first_ids) == len(first_snapshot)
    assert len(second_ids) == len(second_snapshot)
    assert first_ids.isdisjoint(second_ids)
    assert id(caller_total) not in first_ids | second_ids

    rewritten = cast(
        list[llir.Stmt],
        LLIRRewriter(
            LLIRTraversalContext(stage="test", pass_name="rewrite_value_allocation")
        ).rewrite(first),
    )
    rewritten_snapshot, rewritten_ids = traversal_snapshot_and_ids(
        rewritten,
        "value_rewritten",
    )
    assert rewritten_snapshot == first_snapshot
    assert rewritten_ids.isdisjoint(first_ids)
    assert LLIRLowerer().lower_llir(rewritten) == expected_cpp

    caller_total.name = "caller_owned_total"
    total.name = "first_owned_total"
    receiver.name = "first_owned_receiver"
    assert LLIRLowerer().lower_llir(second) == expected_cpp
    assert LLIRLowerer().lower_llir(rewritten) == expected_cpp


@pytest.mark.parametrize(
    "level_types",
    (
        (),
        (LevelType.DENSE,),
        (LevelType.COMPRESSED,),
        (LevelType.DENSE, LevelType.COORDINATE),
        (LevelType.DENSE, LevelType.COMPRESSED, LevelType.DENSE),
    ),
)
def test_compressed_value_allocation_rejects_other_layouts(
    level_types: tuple[LevelType, ...],
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=level_types,
        dtype=torch.float32,
    )

    with pytest.raises(ValueError, match="one dense level"):
        assembler.emit_compressed_value_allocation(
            llir.Var("_total1", llir.DataType.INT64)
        )


@pytest.mark.parametrize(
    ("field", "forged_value", "expected_message"),
    (
        pytest.param(
            "name",
            "_total2",
            "name must match the leaf",
            id="name",
        ),
        pytest.param(
            "type",
            llir.DataType.INT,
            "must have INT64 type",
            id="type",
        ),
        pytest.param(
            "is_ptr",
            True,
            "cannot be a pointer",
            id="pointer",
        ),
        pytest.param(
            "is_restrict",
            True,
            "cannot be restrict-qualified",
            id="restrict",
        ),
        pytest.param(
            "tensor_access",
            object(),
            "cannot carry tensor provenance",
            id="provenance",
        ),
    ),
)
def test_compressed_value_allocation_validates_every_total_field(
    field: str,
    forged_value: object,
    expected_message: str,
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    total = llir.Var("_total1", llir.DataType.INT64)
    object.__setattr__(total, field, forged_value)

    with pytest.raises((TypeError, ValueError), match=expected_message):
        assembler.emit_compressed_value_allocation(total)


@pytest.mark.parametrize(
    "missing_field",
    ("name", "type", "is_ptr", "is_restrict", "tensor_access"),
)
def test_compressed_value_allocation_rejects_missing_total_fields(
    missing_field: str,
) -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    total = object.__new__(llir.Var)
    complete_fields = {
        "name": "_total1",
        "type": llir.DataType.INT64,
        "is_ptr": False,
        "is_restrict": False,
        "tensor_access": None,
    }
    for field, value in complete_fields.items():
        if field != missing_field:
            object.__setattr__(total, field, value)

    with pytest.raises(TypeError, match="complete LLIR Var"):
        assembler.emit_compressed_value_allocation(total)


def test_compressed_value_allocation_rejects_extra_fields_and_subclasses() -> None:
    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    extra = llir.Var("_total1", llir.DataType.INT64)
    object.__setattr__(extra, "forged", True)
    with pytest.raises(TypeError, match="complete LLIR Var"):
        assembler.emit_compressed_value_allocation(extra)

    class TotalSubclass(llir.Var):
        pass

    with pytest.raises(TypeError, match="exact LLIR Var"):
        assembler.emit_compressed_value_allocation(
            TotalSubclass("_total1", llir.DataType.INT64)
        )
    with pytest.raises(TypeError, match="exact LLIR Var"):
        assembler.emit_compressed_value_allocation(object())  # type: ignore[arg-type]

    class ResultAssemblerSubclass(ResultTensorAssembler):
        pass

    subclass = ResultAssemblerSubclass(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.float32,
    )
    with pytest.raises(TypeError, match="exact ResultTensorAssembler"):
        subclass.emit_compressed_value_allocation(
            llir.Var("_total1", llir.DataType.INT64)
        )


def test_compressed_value_allocation_rejects_unsupported_result_dtype() -> None:
    with pytest.raises(ValueError, match="unsupported result dtype"):
        ResultTensorAssembler(
            name="Result",
            level_types=(LevelType.DENSE, LevelType.COMPRESSED),
            dtype=torch.bool,
        )


def test_result_assembler_rejects_unrepresentable_rank() -> None:
    with pytest.raises(ValueError, match="result rank must not exceed 64"):
        ResultTensorAssembler(
            name="Result",
            level_types=(LevelType.DENSE,) * 65,
            dtype=torch.float32,
        )


@pytest.mark.parametrize(
    "emitter_name",
    (
        "emit_value_array_init",
        "emit_level_indices_init",
        "emit_storage_epilogue",
        "emit_final_assembly",
    ),
)
@pytest.mark.parametrize("forged_field", ("level_types", "dtype"))
def test_result_assembler_general_emitters_revalidate_forged_state(
    emitter_name: str,
    forged_field: str,
) -> None:
    reads = 0

    class HostileValue:
        @property
        def __class__(self):  # type: ignore[override]
            nonlocal reads
            reads += 1
            raise RuntimeError("hostile assembler field")

        def __iter__(self):
            nonlocal reads
            reads += 1
            raise RuntimeError("hostile assembler iteration")

    assembler = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE,),
        dtype=torch.float32,
    )
    object.__setattr__(assembler, forged_field, HostileValue())

    with pytest.raises(TypeError):
        getattr(assembler, emitter_name)()
    assert reads == 0


@pytest.mark.parametrize(
    "emitter_name",
    (
        "emit_value_array_init",
        "emit_level_indices_init",
        "emit_storage_epilogue",
        "emit_final_assembly",
    ),
)
def test_result_assembler_general_emitters_reject_subclasses(
    emitter_name: str,
) -> None:
    class ResultAssemblerSubclass(ResultTensorAssembler):
        pass

    assembler = ResultAssemblerSubclass(
        name="Result",
        level_types=(LevelType.DENSE,),
        dtype=torch.float32,
    )
    with pytest.raises(TypeError, match="exact ResultTensorAssembler"):
        getattr(assembler, emitter_name)()


@pytest.mark.parametrize(
    ("child", "expected_code", "expected_path"),
    (
        pytest.param(
            "function_args",
            "invalid_function_call_args",
            ("root", "[0]", "value", "args"),
            id="function-args",
        ),
        pytest.param(
            "template_args",
            "invalid_member_call_template_args",
            ("root", "[1]", "value", "template_args"),
            id="template-args",
        ),
    ),
)
def test_compressed_value_allocation_malformed_children_fail_traversal(
    child: str,
    expected_code: str,
    expected_path: tuple[str, ...],
) -> None:
    statements = ResultTensorAssembler(
        name="Result",
        level_types=(LevelType.DENSE, LevelType.COMPRESSED),
        dtype=torch.int8,
    ).emit_compressed_value_allocation(llir.Var("_total1", llir.DataType.INT64))
    if child == "function_args":
        owner = cast(llir.VarInit, statements[0])
        empty = cast(llir.FunctionCall, owner.value)
        object.__setattr__(empty, "args", list(empty.args))
    else:
        pointer = cast(llir.VarInit, statements[1])
        data_ptr = cast(llir.MemberCall, pointer.value)
        object.__setattr__(data_ptr, "template_args", list(data_ptr.template_args))

    with pytest.raises(LLIRTraversalError) as raised:
        LLIRWalker(
            LLIRTraversalContext(stage="test", pass_name="value_allocation")
        ).walk(statements)

    diagnostic = raised.value.diagnostic
    assert diagnostic.code == expected_code
    assert diagnostic.path == expected_path
    assert diagnostic.stage == "test"
    assert diagnostic.pass_name == "value_allocation"


@pytest.mark.parametrize(
    ("fmt", "known_nnz_var", "is_restrict"),
    (
        pytest.param("dd", None, True, id="dense"),
        pytest.param("ds", "_known_nnz", False, id="known-nnz"),
    ),
)
def test_result_value_data_ptr_producers_are_structured_typed_and_fresh(
    fmt: str,
    known_nnz_var: str | None,
    is_restrict: bool,
) -> None:
    tensor = TensorVar("Result", fmt=fmt)

    first_statements = _result_tensor_assembler(
        tensor,
        known_nnz_var=known_nnz_var,
    ).emit_value_array_init()
    second_statements = _result_tensor_assembler(
        tensor,
        known_nnz_var=known_nnz_var,
    ).emit_value_array_init()

    def pointer_initializer(statements: list[llir.Stmt]) -> llir.VarInit:
        return next(
            cast(llir.VarInit, statement)
            for statement in statements
            if type(statement) is llir.VarInit
            and cast(llir.VarInit, statement).var.name == "Result_values"
        )

    first = pointer_initializer(first_statements)
    second = pointer_initializer(second_statements)
    assert first.var.name == "Result_values"
    assert first.var.type is llir.DataType.PTR_FLOAT32
    assert first.var.is_restrict is is_restrict
    assert first.var.tensor_access is None
    first_call = _assert_array_data_call(first.value, llir.DataType.FLOAT32)
    second_call = _assert_array_data_call(second.value, llir.DataType.FLOAT32)
    first_base = _assert_scorch_array_var(first_call.base, "Result_values_array")
    second_base = _assert_scorch_array_var(second_call.base, "Result_values_array")

    assert first_call == second_call
    assert hash(first_call) == hash(second_call)
    assert first_call is not second_call
    assert first_base is not second_base
    assert first_base is not first.var
    assert second_base is not second.var
    assert LLIRLowerer().lower_llir(first) == (
        "float* "
        + ("__restrict__ " if is_restrict else "")
        + "Result_values = Result_values_array.data<float>();"
    )
    assert LLIRLowerer().lower_llir(second) == LLIRLowerer().lower_llir(first)


def test_multi_compressed_mode_index_data_ptrs_are_nested_typed_and_fresh() -> None:
    tensor = TensorVar("Input", fmt="dss")
    tensor_abi = _kernel_tensor_abi(tensor)
    first_statements = tensor_abi.emit_level_array_bindings(1)
    second_statements = tensor_abi.emit_level_array_bindings(1)
    # Level l's arrays are the call's slots 2l and 2l + 1 of input 1.
    expected = (
        ("Input1_pos", 2),
        ("Input1_crd", 3),
        ("Input2_pos", 4),
        ("Input2_crd", 5),
    )

    def initializers(statements: list[llir.Stmt]) -> dict[str, llir.VarInit]:
        return {
            statement.var.name: statement
            for statement in statements
            if type(statement) is llir.VarInit
        }

    first = initializers(first_statements)
    second = initializers(second_statements)
    assert set(first) == {
        "Input0_size",
        *(name for name, _ in expected),
        *(f"{name}_length" for name, _ in expected),
    }
    first_nodes: list[llir.Expr] = []
    second_nodes: list[llir.Expr] = []
    for name, slot in expected:
        first_initializer = first[name]
        second_initializer = second[name]
        assert first_initializer.var.type is llir.DataType.PTR_INT
        assert first_initializer.var.is_restrict is True
        assert first_initializer.var.tensor_access is None
        first_call, first_input, first_slot = _assert_input_level_call(
            first_initializer.value, input_index=1, slot=slot
        )
        second_call, second_input, second_slot = _assert_input_level_call(
            second_initializer.value, input_index=1, slot=slot
        )
        assert first_call == second_call
        assert hash(first_call) == hash(second_call)
        assert first_call is not second_call
        assert first_input is not second_input
        assert first_slot is not second_slot
        assert first_call.args[0] is not second_call.args[0]

        first_length = first[f"{name}_length"]
        assert first_length.var.type is llir.DataType.INT64
        length_call, (length_input, length_slot) = assert_helper_call(
            first_length.value, "::scorch_input_level_length", (), 2
        )
        _assert_int_literal(length_input, 1)
        _assert_int_literal(length_slot, slot)
        first_nodes.extend(
            (
                first_call,
                first_call.args[0],
                first_input,
                first_slot,
                length_call,
                length_call.args[0],
                length_input,
                length_slot,
            )
        )
        second_nodes.extend(
            (second_call, second_call.args[0], second_input, second_slot)
        )
        assert LLIRLowerer().lower_llir([first_initializer, first_length]) == (
            f"int* __restrict__ {name} = "
            f"::scorch_input_level<int>(scorch_call, 1, {slot});\n"
            f"int64_t {name}_length = "
            f"::scorch_input_level_length(scorch_call, 1, {slot});"
        )

    assert len({id(node) for node in first_nodes}) == len(first_nodes)
    assert len({id(node) for node in second_nodes}) == len(second_nodes)
    assert {id(node) for node in first_nodes}.isdisjoint(
        {id(node) for node in second_nodes}
    )


def test_coordinate_mode_index_tensor_and_pointer_are_independently_owned() -> None:
    tensor = TensorVar("Mask", fmt="oo")
    tensor_abi = _kernel_tensor_abi(tensor)
    first_statements = tensor_abi.emit_level_array_bindings(0)
    second_statements = tensor_abi.emit_level_array_bindings(0)

    def initializers(statements: list[llir.Stmt]) -> dict[str, llir.VarInit]:
        return {
            statement.var.name: statement
            for statement in statements
            if type(statement) is llir.VarInit
        }

    first = initializers(first_statements)
    second = initializers(second_statements)
    assert set(first) == {
        "Mask0_crd",
        "Mask0_crd_length",
        "Mask1_crd",
        "Mask1_crd_length",
    }
    for level in range(2):
        # A coordinate level's one array is slot 2l; its length is read beside it.
        slot = 2 * level
        pointer_name = f"Mask{level}_crd"
        length_name = f"Mask{level}_crd_length"
        first_pointer = first[pointer_name]
        second_pointer = second[pointer_name]
        assert first_pointer.var.type is llir.DataType.PTR_INT
        assert first_pointer.var.is_restrict is True
        first_call, first_input, first_slot = _assert_input_level_call(
            first_pointer.value, input_index=0, slot=slot
        )
        second_call, _, _ = _assert_input_level_call(
            second_pointer.value, input_index=0, slot=slot
        )

        first_length = first[length_name]
        second_length = second[length_name]
        assert first_length.var.type is llir.DataType.INT64
        assert first_length.var.is_restrict is False
        first_length_call, (first_length_input, first_length_slot) = assert_helper_call(
            first_length.value, "::scorch_input_level_length", (), 2
        )
        second_length_call, _ = assert_helper_call(
            second_length.value, "::scorch_input_level_length", (), 2
        )
        _assert_int_literal(first_length_input, 0)
        _assert_int_literal(first_length_slot, slot)

        assert first_call == second_call
        assert first_length_call == second_length_call
        assert hash(first_call) == hash(second_call)
        assert first_call is not second_call
        assert first_length_call is not second_length_call
        assert first_input == first_length_input
        assert first_input is not first_length_input
        assert first_slot is not first_length_slot
        assert first_call.args[0] is not first_length_call.args[0]
        assert LLIRLowerer().lower_llir(first_pointer) == (
            f"int* __restrict__ {pointer_name} = "
            f"::scorch_input_level<int>(scorch_call, 0, {slot});"
        )
        assert LLIRLowerer().lower_llir(first_length) == (
            f"int64_t {length_name} = "
            f"::scorch_input_level_length(scorch_call, 0, {slot});"
        )


def test_input_value_data_ptr_is_structured_typed_and_fresh() -> None:
    tensor = TensorVar("Input", fmt="d", dtype=torch.float64)
    tensor_abi = _kernel_tensor_abi(tensor)
    first = tensor_abi.emit_value_pointer(2)
    second = tensor_abi.emit_value_pointer(2)

    assert first.var.name == "Input_val"
    assert first.var.type is llir.DataType.PTR_FLOAT64
    assert first.var.is_restrict is True
    assert first.var.tensor_access is None
    first_call, (first_index,) = assert_helper_call(
        first.value, "::scorch_input_values", (llir.DataType.FLOAT64,), 1
    )
    second_call, (second_index,) = assert_helper_call(
        second.value, "::scorch_input_values", (llir.DataType.FLOAT64,), 1
    )
    _assert_int_literal(first_index, 2)
    assert first_call == second_call
    assert hash(first_call) == hash(second_call)
    assert first_call is not second_call
    assert first_call.args[0] is not second_call.args[0]
    assert first_index is not second_index
    assert LLIRLowerer().lower_llir(first) == (
        "double* __restrict__ Input_val = ::scorch_input_values<double>(scorch_call, 2);"
    )
    assert LLIRLowerer().lower_llir(second) == LLIRLowerer().lower_llir(first)


@pytest.mark.parametrize(
    ("dtype", "vector_type"),
    [
        pytest.param(
            torch.float32,
            llir.DataType.STD_VECTOR_FLOAT32,
            id="float32",
        ),
        pytest.param(
            torch.float64,
            llir.DataType.STD_VECTOR_FLOAT64,
            id="float64",
        ),
        pytest.param(
            torch.int32,
            llir.DataType.STD_VECTOR_INT32,
            id="int32",
        ),
        pytest.param(
            torch.int64,
            llir.DataType.STD_VECTOR_INT,
            id="int64",
        ),
        pytest.param(
            torch.int8,
            llir.DataType.STD_VECTOR_INT8,
            id="int8",
        ),
        pytest.param(
            torch.uint8,
            llir.DataType.STD_VECTOR_UINT8,
            id="uint8",
        ),
    ],
)
def test_final_value_qualified_dtype_preserves_every_supported_mapping(
    dtype: torch.dtype,
    vector_type: llir.DataType,
) -> None:
    initializers = {
        statement.var.name: statement
        for statement in _result_tensor_assembler(
            TensorVar("Result", fmt="ds", dtype=dtype)
        ).emit_final_assembly()
        if type(statement) is llir.VarInit
    }
    # The result array's element type is the vector's (scorch_dtype_of<T>,
    # csrc/kernel_runtime.h), so the vector's type carries the mapping.
    _assert_vector_move_initialization(
        initializers["Result_values_array"],
        target_name="Result_values_array",
        vector_name="Result_values",
        vector_type=vector_type,
    )
    assert LLIRLowerer().lower_llir(initializers["Result_values_array"]) == (
        "::scorch_array Result_values_array = "
        "::scorch_array_from_vector(scorch_call, std::move(Result_values));"
    )


def test_final_result_assembly_uses_structured_typed_move_calls() -> None:
    statements = _result_tensor_assembler(
        TensorVar("Result", fmt="ds")
    ).emit_final_assembly()
    initializers = {
        statement.var.name: statement
        for statement in statements
        if type(statement) is llir.VarInit
    }

    expected = (
        ("Result1_pos_array", "Result1_pos", llir.DataType.STD_VECTOR_C_INT),
        ("Result1_crd_array", "Result1_crd", llir.DataType.STD_VECTOR_C_INT),
        ("Result_values_array", "Result_values", llir.DataType.STD_VECTOR_FLOAT32),
    )
    moves = [
        _assert_vector_move_initialization(
            initializers[target_name],
            target_name=target_name,
            vector_name=vector_name,
            vector_type=vector_type,
        )
        for target_name, vector_name, vector_type in expected
    ]
    calls = [
        cast(llir.FunctionCall, initializers[name].value).args[0]
        for name, *_ in expected
    ]

    assert [LLIRLowerer().lower_llir(initializers[name]) for name, *_ in expected] == [
        "::scorch_array Result1_pos_array = "
        "::scorch_array_from_vector(scorch_call, std::move(Result1_pos));",
        "::scorch_array Result1_crd_array = "
        "::scorch_array_from_vector(scorch_call, std::move(Result1_crd));",
        "::scorch_array Result_values_array = "
        "::scorch_array_from_vector(scorch_call, std::move(Result_values));",
    ]
    assert len({id(move) for move in moves}) == len(moves)
    assert len({id(cast(llir.Var, move.args[0])) for move in moves}) == len(moves)
    assert len({id(call) for call in calls}) == len(calls)
    assert calls[0] == calls[1]
    assert hash(calls[0]) == hash(calls[1])


@pytest.mark.parametrize(
    ("fmt", "known_nnz_var", "mode_index_names"),
    (
        pytest.param("dd", None, ((), ()), id="dense"),
        pytest.param(
            "oo",
            "_known_nnz",
            (("Result0_crd_array",), ("Result1_crd_array",)),
            id="known-nnz-coordinate",
        ),
        pytest.param(
            "ds",
            None,
            ((), ("Result1_pos_array", "Result1_crd_array")),
            id="dynamic-sparse",
        ),
        pytest.param(
            "oo",
            None,
            (("Result0_crd_array",), ("Result1_crd_array",)),
            id="dynamic-coordinate",
        ),
        pytest.param(
            "dss",
            None,
            (
                (),
                ("Result1_pos_array", "Result1_crd_array"),
                ("Result2_pos_array", "Result2_crd_array"),
            ),
            id="multi-compressed",
        ),
    ),
)
def test_final_result_storage_assembly_is_structured_typed_and_fresh(
    fmt: str,
    known_nnz_var: str | None,
    mode_index_names: tuple[tuple[str, ...], ...],
) -> None:
    tensor = TensorVar("Result", fmt=fmt)
    first_statements = _result_tensor_assembler(
        tensor,
        known_nnz_var=known_nnz_var,
    ).emit_final_assembly()
    second_statements = _result_tensor_assembler(
        tensor,
        known_nnz_var=known_nnz_var,
    ).emit_final_assembly()

    def hand_over(
        statements: list[llir.Stmt],
    ) -> tuple[llir.FunctionCallStmt, llir.Return]:
        calls = [
            cast(llir.FunctionCallStmt, statement)
            for statement in statements
            if type(statement) is llir.FunctionCallStmt
        ]
        returns = [
            cast(llir.Return, statement)
            for statement in statements
            if type(statement) is llir.Return
        ]
        assert len(calls) == 1
        assert len(returns) == 1
        assert statements[-2:] == [calls[0], returns[0]]
        return calls[0], returns[0]

    first_call, first_return = hand_over(first_statements)
    second_call, second_return = hand_over(second_statements)
    for call in (first_call, second_call):
        assert call.name == "::scorch_result_assign"
        assert type(call.args) is tuple
        assert len(call.args) == 3
        assert_kernel_call(call.args[0])
    first_outer, first_inner, first_children = _assert_result_levels_initializer(
        first_call.args[1],
        mode_index_names,
    )
    second_outer, second_inner, second_children = _assert_result_levels_initializer(
        second_call.args[1],
        mode_index_names,
    )
    first_value = _assert_scorch_array_var(first_call.args[2], "Result_values_array")
    second_value = _assert_scorch_array_var(second_call.args[2], "Result_values_array")

    assert first_call == second_call
    assert hash(first_call) == hash(second_call)
    assert first_call is not second_call
    assert first_call.args[0] is not second_call.args[0]
    assert first_outer == second_outer
    assert hash(first_outer) == hash(second_outer)
    assert first_outer is not second_outer
    assert all(first is not second for first, second in zip(first_inner, second_inner))
    assert all(
        first is not second for first, second in zip(first_children, second_children)
    )
    assert len({id(node) for node in first_inner}) == len(first_inner)
    assert len({id(node) for node in first_children}) == len(first_children)
    assert first_value is not second_value

    expected_initializer = (
        "{"
        + ", ".join("{" + ", ".join(names) + "}" for names in mode_index_names)
        + "}"
    )
    assert LLIRLowerer().lower_llir(first_call) == (
        f"::scorch_result_assign(scorch_call, {expected_initializer}, "
        "Result_values_array);"
    )
    assert first_return.value is None
    assert LLIRLowerer().lower_llir(first_return) == "return;"
    assert LLIRLowerer().lower_llir(second_call) == LLIRLowerer().lower_llir(first_call)
    assert LLIRLowerer().lower_llir(second_return) == "return;"


def test_result_storage_epilogue_is_the_shared_validated_abi_boundary() -> None:
    assembler = _result_tensor_assembler(TensorVar("Result", fmt="dss"))

    epilogue = assembler.emit_storage_epilogue()
    full_assembly = assembler.emit_final_assembly()

    assert [type(statement) for statement in epilogue] == [
        llir.FunctionCallStmt,
        llir.Return,
    ]
    assert LLIRLowerer().lower_llir(epilogue) == LLIRLowerer().lower_llir(
        full_assembly[-2:]
    )
    assert all(
        shared is not ordinary for shared, ordinary in zip(epilogue, full_assembly[-2:])
    )
    assert not any(type(statement) is llir.VarInit for statement in epilogue)

    object.__setattr__(assembler, "level_types", (LevelType.DENSE, "compressed"))
    with pytest.raises(TypeError, match="immutable LevelType tuple"):
        assembler.validate()
    with pytest.raises(TypeError, match="immutable LevelType tuple"):
        assembler.emit_storage_epilogue()
    with pytest.raises(TypeError, match="immutable LevelType tuple"):
        assembler.emit_final_assembly()


@pytest.mark.parametrize(
    ("dtype", "scalar_type", "pointer_type", "workspace_type", "vector_type"),
    (
        pytest.param(
            torch.int8,
            llir.DataType.INT8,
            llir.DataType.PTR_INT8,
            llir.DataType.COO_WORKSPACE_INT8_2,
            llir.DataType.STD_VECTOR_INT8,
            id="int8",
        ),
        pytest.param(
            torch.uint8,
            llir.DataType.UINT8,
            llir.DataType.PTR_UINT8,
            llir.DataType.COO_WORKSPACE_UINT8_2,
            llir.DataType.STD_VECTOR_UINT8,
            id="uint8",
        ),
    ),
)
def test_production_compressed_where_lowers_narrow_integer_workspace_types(
    dtype: torch.dtype,
    scalar_type: llir.DataType,
    pointer_type: llir.DataType,
    workspace_type: llir.DataType,
    vector_type: llir.DataType,
) -> None:
    statement, _ = _build_outer_workspace_statement("ds", dtype)
    original = str(statement)

    lowered = CINLowerer().lower_IndexStmt(statement)

    assert type(lowered) is llir.Function
    initializers: list[llir.VarInit] = []

    class InitializerCollector(LLIRWalker):
        def visit_var_init(
            self,
            node: llir.VarInit,
            path: tuple[str, ...],
        ) -> None:
            initializers.append(node)
            super().visit_var_init(node, path)

    InitializerCollector(
        LLIRTraversalContext(
            stage="test",
            pass_name="collect_narrow_integer_where_initializers",
        )
    ).walk(lowered)
    by_name = {initializer.var.name: initializer for initializer in initializers}

    workspace = by_name["wksp"]
    assert workspace.var.type is workspace_type
    assert type(workspace.value) is llir.FunctionCall
    workspace_call = cast(llir.FunctionCall, workspace.value)
    assert workspace_call.name == f"coo_workspace<{scalar_type.value}, 2>"
    assert type(workspace_call.args) is tuple
    assert len(workspace_call.args) == 2

    for input_index, pointer_name in enumerate(("Left_val", "Right_val")):
        pointer = by_name[pointer_name]
        assert pointer.var.type is pointer_type
        _, (index,) = assert_helper_call(
            pointer.value, "::scorch_input_values", (scalar_type,), 1
        )
        _assert_int_literal(index, input_index)
    temporary = by_name["T_val"]
    assert temporary.var.type is pointer_type
    _assert_vector_member_call(temporary.value, "data", "T_val_vec", vector_type)
    interface = cast(llir.Function, lowered).interface
    assert interface is not None
    assert [tensor.dtype for tensor in interface.inputs] == [
        f"SCORCH_KERNEL_{str(dtype).removeprefix('torch.').upper()}"
    ] * 2

    cpp = LLIRLowerer().lower_llir(lowered)
    assert (
        f"coo_workspace<{scalar_type.value}, 2> wksp = "
        f"coo_workspace<{scalar_type.value}, 2>(1024, result_shape);"
    ) in cpp
    assert (
        "::scorch_array Result_values_array = "
        "::scorch_array_from_vector(scorch_call, std::move(Result_values));"
    ) in cpp
    assert f"std::vector<{scalar_type.value}> Result_values;" in cpp
    assert str(statement) == original


def test_all_coo_workspace_assembly_targets_use_storage_types() -> None:
    statement, result = _build_outer_workspace_statement("oo")
    lowerer = CINLowerer()
    lowerer.outermost_stmt = statement
    lowerer.result_tensor_var = result
    lowerer.result_tensor_access = statement.consumer.get_result_tensor_accesses()[0]
    lowered = lowerer.lower_outer_ConsumerIndexStmt(statement.consumer)
    workspace_loop = next(
        cast(llir.ForLoopAuto, node)
        for node in lowered
        if type(node) is llir.ForLoopAuto
    )

    workspace_assignments = [
        cast(llir.Assign, node)
        for node in workspace_loop.body
        if type(node) is llir.Assign
    ]
    assert [LLIRLowerer().lower_llir(node) for node in workspace_assignments] == [
        "Result0_crd[pResult0] = it.first[0];",
        "Result1_crd[pResult1] = it.first[1];",
        "Result_values[pResult0] = it.second;",
    ]
    pair_bases = [
        _assert_workspace_pair_read(node.value, member, index)
        for node, member, index in zip(
            workspace_assignments,
            ("first", "first", "second"),
            (0, 1, None),
        )
    ]
    assert len({id(base) for base in pair_bases}) == len(pair_bases)
    assert all(base is not workspace_loop.var for base in pair_bases)

    storage_types = {
        cast(llir.Var, cast(llir.ArrayAccess, node.var).array)
        .name: cast(llir.Var, cast(llir.ArrayAccess, node.var).array)
        .type
        for node in workspace_assignments
    }
    assert storage_types == {
        "Result0_crd": llir.DataType.STD_VECTOR_C_INT,
        "Result1_crd": llir.DataType.STD_VECTOR_C_INT,
        "Result_values": llir.DataType.STD_VECTOR_FLOAT32,
    }

    lowered_function = CINLowerer().lower_IndexStmt(statement)
    dynamic_vector_assignments: list[llir.Assign] = []

    class DynamicVectorAssignmentCollector(LLIRWalker):
        def visit_assign(self, node: llir.Assign, path: tuple[str, ...]) -> None:
            dynamic_vector_assignments.append(node)
            super().visit_assign(node, path)

    DynamicVectorAssignmentCollector(
        LLIRTraversalContext(
            stage="test",
            pass_name="collect_dynamic_vector_assignments",
        )
    ).walk(lowered_function)
    assert not any(
        type(node.var) is llir.ArrayAccess
        and cast(llir.Var, cast(llir.ArrayAccess, node.var).array).name
        in {"Result0_crd", "Result1_crd", "Result_values"}
        for node in dynamic_vector_assignments
    )


def test_outer_workspace_intermediate_reads_use_structured_pair_members() -> None:
    statement, result = _build_outer_workspace_statement("ds")
    original = str(statement)
    lowerer = CINLowerer()
    lowerer.outermost_stmt = statement
    lowerer.result_tensor_var = result
    lowerer.result_tensor_access = statement.consumer.get_result_tensor_accesses()[0]

    lowered = lowerer.lower_outer_ConsumerIndexStmt(statement.consumer)
    workspace_loop = next(
        cast(llir.ForLoopAuto, node)
        for node in lowered
        if type(node) is llir.ForLoopAuto
    )
    workspace_assignments = [
        cast(llir.Assign, node)
        for node in workspace_loop.body
        if type(node) is llir.Assign
    ]

    assert [LLIRLowerer().lower_llir(node) for node in workspace_assignments] == [
        "T0_crd_vec[pT] = it.first[0];",
        "T1_crd_vec[pT] = it.first[1];",
        "T_val_vec[pT] = it.second;",
    ]
    pair_bases = [
        _assert_workspace_pair_read(node.value, member, index)
        for node, member, index in zip(
            workspace_assignments,
            ("first", "first", "second"),
            (0, 1, None),
        )
    ]
    assert len({id(base) for base in pair_bases}) == len(pair_bases)
    assert all(base is not workspace_loop.var for base in pair_bases)

    # The temporary is read where its vectors hold it: each array's length is the
    # vector's size, with no move into a result array.
    assert not [call for node in lowered for call in _collect_move_calls(node)]
    lengths = {
        node.var.name: node
        for node in lowered
        if type(node) is llir.VarInit and node.var.name.endswith("_length")
    }
    expected_lengths = (
        ("T0_crd_length", "T0_crd_vec"),
        ("T1_crd_length", "T1_crd_vec"),
    )
    assert set(lengths) == {name for name, _ in expected_lengths}
    vectors = []
    for name, vector_name in expected_lengths:
        assert lengths[name].var.type is llir.DataType.INT64
        _, vector = _assert_vector_member_call(
            lengths[name].value, "size", vector_name, llir.DataType.STD_VECTOR_C_INT
        )
        vectors.append(vector)
        assert LLIRLowerer().lower_llir(lengths[name]) == (
            f"int64_t {name} = {vector_name}.size();"
        )
    assert vectors[0] is not vectors[1]
    assert all(vector is not base for vector in vectors for base in pair_bases)
    assert str(statement) == original


def test_intermediate_tensor_data_ptr_producers_are_typed_and_fresh() -> None:
    statement, result = _build_outer_workspace_statement("ds")
    original = str(statement)

    def lower() -> list[llir.Stmt]:
        lowerer = CINLowerer()
        lowerer.outermost_stmt = statement
        lowerer.result_tensor_var = result
        lowerer.result_tensor_access = statement.consumer.get_result_tensor_accesses()[
            0
        ]
        return lowerer.lower_outer_ConsumerIndexStmt(statement.consumer)

    first_statements = lower()
    second_statements = lower()

    def initializers(statements: list[llir.Stmt]) -> dict[str, llir.VarInit]:
        return {
            statement.var.name: statement
            for statement in statements
            if type(statement) is llir.VarInit
        }

    first = initializers(first_statements)
    second = initializers(second_statements)
    expected = (
        (
            "T0_crd",
            "T0_crd_vec",
            llir.DataType.STD_VECTOR_C_INT,
            llir.DataType.PTR_INT,
        ),
        (
            "T1_crd",
            "T1_crd_vec",
            llir.DataType.STD_VECTOR_C_INT,
            llir.DataType.PTR_INT,
        ),
        (
            "T_val",
            "T_val_vec",
            llir.DataType.STD_VECTOR_FLOAT32,
            llir.DataType.PTR_FLOAT32,
        ),
    )
    for name, vector_name, vector_type, pointer_type in expected:
        first_initializer = first[name]
        second_initializer = second[name]
        assert first_initializer.var.type is pointer_type
        assert first_initializer.var.is_restrict is False
        assert first_initializer.var.tensor_access is None
        first_call, first_base = _assert_vector_member_call(
            first_initializer.value, "data", vector_name, vector_type
        )
        second_call, second_base = _assert_vector_member_call(
            second_initializer.value, "data", vector_name, vector_type
        )
        assert first_call == second_call
        assert hash(first_call) == hash(second_call)
        assert first_call is not second_call
        assert first_base is not second_base
        assert first_base is not first_initializer.var

    assert (
        LLIRLowerer().lower_llir(first["T0_crd"]) == "int* T0_crd = T0_crd_vec.data();"
    )
    assert (
        LLIRLowerer().lower_llir(first["T1_crd"]) == "int* T1_crd = T1_crd_vec.data();"
    )
    assert (
        LLIRLowerer().lower_llir(first["T_val"]) == "float* T_val = T_val_vec.data();"
    )
    assert str(statement) == original


def test_move_calls_and_qualified_names_survive_with_independent_ownership() -> None:
    statement, _ = _build_outer_workspace_statement("ds")
    original = str(statement)

    first = CINLowerer().lower_IndexStmt(statement)
    second = CINLowerer().lower_IndexStmt(statement)

    assert type(first) is llir.Function
    assert type(second) is llir.Function
    first_calls = _collect_move_calls(cast(llir.Function, first))
    second_calls = _collect_move_calls(cast(llir.Function, second))
    # Only the result's buffers move, into result arrays; the temporary T stays in its
    # vectors (test_intermediate_tensor_data_ptr_producers_are_typed_and_fresh).
    expected = [
        ("Result1_pos", llir.DataType.STD_VECTOR_C_INT),
        ("Result1_crd", llir.DataType.STD_VECTOR_C_INT),
        ("Result_values", llir.DataType.STD_VECTOR_FLOAT32),
    ]

    def call_values(
        calls: list[llir.FunctionCall],
    ) -> list[tuple[str, llir.DataType]]:
        return [
            (cast(llir.Var, call.args[0]).name, cast(llir.Var, call.args[0]).type)
            for call in calls
        ]

    assert call_values(first_calls) == call_values(second_calls) == expected
    # A kernel names no torch constant: element types are template arguments.
    assert _collect_qualified_names(cast(llir.Function, first)) == []
    assert _collect_qualified_names(cast(llir.Function, second)) == []
    assert LLIRLowerer().lower_llir(first) == LLIRLowerer().lower_llir(second)
    assert str(statement) == original
    assert {id(call) for call in first_calls}.isdisjoint(
        {id(call) for call in second_calls}
    )
    assert {id(cast(llir.Var, call.args[0])) for call in first_calls}.isdisjoint(
        {id(cast(llir.Var, call.args[0])) for call in second_calls}
    )

    cast(llir.Var, first_calls[0].args[0]).name = "owned_by_first"
    assert call_values(second_calls) == expected
    assert str(statement) == original


@pytest.mark.parametrize(
    ("result_format", "index_names", "expected_initializers"),
    [
        pytest.param(
            "s",
            ("i",),
            ("int64_t i = it.first;", "float wksp_value = it.second;"),
            id="rank-one",
        ),
        pytest.param(
            "oo",
            ("i", "j"),
            (
                "int64_t i = it.first[0];",
                "int64_t j = it.first[1];",
                "float wksp_value = it.second;",
            ),
            id="rank-two",
        ),
    ],
)
def test_nested_workspace_reads_use_structured_pair_members(
    result_format: str,
    index_names: tuple[str, ...],
    expected_initializers: tuple[str, ...],
) -> None:
    index_vars = tuple(IndexVar(name) for name in index_names)
    result = TensorVar("Result", fmt=result_format)
    workspace = Workspace("wksp", dim=len(index_vars), dtype=result.dtype)
    access_key = index_vars[0] if len(index_vars) == 1 else index_vars
    consumer = TensorAssign(result[access_key], workspace[access_key])
    original = str(consumer)
    lowerer = CINLowerer()
    lowerer.outermost_stmt = ForAll(IndexVar("outer"), consumer)

    lowered = lowerer.lower_ConsumerIndexStmt(consumer)
    workspace_loop = next(
        cast(llir.ForLoopAuto, node)
        for node in lowered
        if type(node) is llir.ForLoopAuto
    )
    initializers = [
        cast(llir.VarInit, node)
        for node in workspace_loop.body
        if type(node) is llir.VarInit
    ][: len(index_vars) + 1]

    assert [LLIRLowerer().lower_llir(node) for node in initializers] == list(
        expected_initializers
    )
    expected_reads: list[tuple[str, int | None]] = (
        [("first", None)]
        if len(index_vars) == 1
        else [("first", index) for index in range(len(index_vars))]
    )
    expected_reads.append(("second", None))
    pair_bases = [
        _assert_workspace_pair_read(node.value, member, index)
        for node, (member, index) in zip(initializers, expected_reads)
    ]
    assert len({id(base) for base in pair_bases}) == len(pair_bases)
    assert all(base is not workspace_loop.var for base in pair_bases)
    assert str(consumer) == original


@pytest.mark.parametrize(
    ("level_type", "fmt"),
    (
        pytest.param(LevelType.COORDINATE, "oo", id="coordinate"),
        pytest.param(LevelType.COMPRESSED, "ds", id="compressed"),
    ),
)
def test_sparse_mode_iterator_coordinate_reads_are_structured_typed_and_owned(
    level_type: LevelType,
    fmt: str,
) -> None:
    tensor = TensorVar("Input", fmt=fmt)
    index = IndexVar("column")
    parent = IndexVar("row")
    tensor_state = (
        tensor.name,
        tensor.symbol_id,
        tensor.format,
        tensor.shape,
        tensor.dtype,
        tuple(tensor.mode_order or ()),
        tensor._assignment,
    )

    def index_state(value: IndexVar) -> tuple[object, ...]:
        return (
            value.name,
            value.index_id,
            value._expr,
            value._parent,
            value.is_tiled,
            value.is_outer,
            value.is_inner,
            value.tile_size_var,
            tuple(value.tensor_accesses),
        )

    index_before = index_state(index)
    parent_before = index_state(parent)

    first_iterator = ModeIterator(
        _tensor_var=tensor,
        index_var=index,
        parent_index_var=parent,
        _level=1,
        level_type=level_type,
    )
    second_iterator = ModeIterator(
        _tensor_var=tensor,
        index_var=index,
        parent_index_var=parent,
        _level=1,
        level_type=level_type,
    )
    first = first_iterator.get_coord_var_value_llir()
    second = second_iterator.get_coord_var_value_llir()

    expected = llir.ArrayAccess(
        array=llir.Var("Input1_crd", llir.DataType.PTR_INT),
        index=llir.Var("pInput1", llir.DataType.INT),
    )
    assert type(first) is llir.ArrayAccess
    assert type(second) is llir.ArrayAccess
    first_access = cast(llir.ArrayAccess, first)
    second_access = cast(llir.ArrayAccess, second)
    assert first_access == expected == second_access
    assert hash(first_access) == hash(expected) == hash(second_access)
    assert first_access.tensor_access is None
    assert second_access.tensor_access is None
    assert type(first_access.array) is llir.Var
    assert type(first_access.index) is llir.Var
    first_array = cast(llir.Var, first_access.array)
    first_index = cast(llir.Var, first_access.index)
    assert first_array.name == "Input1_crd"
    assert first_array.type is llir.DataType.PTR_INT
    assert first_array.tensor_access is None
    assert first_index.name == "pInput1"
    assert first_index.type is llir.DataType.INT
    assert first_index.tensor_access is None

    assert first_access is not second_access
    assert first_access.array is not second_access.array
    assert first_access.index is not second_access.index
    assert first_iterator.iterator_var_llir is not second_iterator.iterator_var_llir
    assert first_access.index is not first_iterator.iterator_var_llir
    assert second_access.index is not second_iterator.iterator_var_llir
    assert LLIRLowerer().lower_llir(first_access) == "Input1_crd[pInput1]"
    with pytest.raises(FrozenInstanceError):
        first_access.index = llir.Var("other", llir.DataType.INT)

    assert first_iterator.tensor_var is tensor
    assert first_iterator.index_var is index
    assert first_iterator.parent_index_var is parent
    assert tensor_state == (
        tensor.name,
        tensor.symbol_id,
        tensor.format,
        tensor.shape,
        tensor.dtype,
        tuple(tensor.mode_order or ()),
        tensor._assignment,
    )
    assert index_state(index) == index_before
    assert index_state(parent) == parent_before


@pytest.mark.parametrize("with_parent", (False, True), ids=("root", "parent"))
def test_compressed_mode_iterator_position_bounds_are_structured_typed_and_owned(
    with_parent: bool,
) -> None:
    tensor = TensorVar("Input", fmt="ds" if with_parent else "s")
    index = IndexVar("column")
    parent = IndexVar("row") if with_parent else None
    tensor_access = tensor[parent, index] if parent is not None else tensor[index]
    tensor_state = (
        tensor.name,
        tensor.symbol_id,
        tensor.format,
        tensor.shape,
        tensor.dtype,
        tuple(tensor.mode_order or ()),
        tensor._assignment,
    )

    def index_state(value: IndexVar) -> tuple[object, ...]:
        return (
            value.name,
            value.index_id,
            value._expr,
            value._parent,
            value.is_tiled,
            value.is_outer,
            value.is_inner,
            value.tile_size_var,
            tuple(value.tensor_accesses),
        )

    index_before = index_state(index)
    parent_before = index_state(parent) if parent is not None else None
    access_state = (
        tensor_access.access_id,
        tensor_access.tensor,
        tensor_access.tensor_id,
        tuple(tensor_access.indices),
        tensor_access.index_ids,
    )

    def build() -> ModeIterator:
        return ModeIterator(
            tensor_access=tensor_access,
            index_var=index,
        )

    first_iterator = build()
    second_iterator = build()
    first_begin = first_iterator.get_iterator_var_begin_value_llir()
    first_end = first_iterator.get_iterator_var_end_value_llir()
    second_begin = second_iterator.get_iterator_var_begin_value_llir()
    second_end = second_iterator.get_iterator_var_end_value_llir()
    level = 1 if with_parent else 0
    array_name = f"Input{level}_pos"
    expected_match: tuple[str, str | None]
    if with_parent:
        expected_begin = llir.ArrayAccess(
            llir.Var(array_name, llir.DataType.PTR_INT),
            llir.Var("pInput0", llir.DataType.INT),
        )
        expected_end = llir.ArrayAccess(
            llir.Var(array_name, llir.DataType.PTR_INT),
            llir.Add(
                llir.Var("pInput0", llir.DataType.INT),
                llir.Literal(1, llir.DataType.INT),
            ),
        )
        expected_begin_cpp = "Input1_pos[pInput0]"
        expected_end_cpp = "Input1_pos[pInput0 + 1]"
        expected_match = ("Input1_pos", "pInput0")
    else:
        expected_begin = llir.ArrayAccess(
            llir.Var(array_name, llir.DataType.PTR_INT),
            llir.Literal(0, llir.DataType.INT),
        )
        expected_end = llir.ArrayAccess(
            llir.Var(array_name, llir.DataType.PTR_INT),
            llir.Literal(1, llir.DataType.INT),
        )
        expected_begin_cpp = "Input0_pos[0]"
        expected_end_cpp = "Input0_pos[1]"
        expected_match = ("Input0_pos", None)

    assert type(first_begin) is llir.ArrayAccess
    assert type(first_end) is llir.ArrayAccess
    assert first_begin == expected_begin == second_begin
    assert first_end == expected_end == second_end
    assert hash(first_begin) == hash(expected_begin) == hash(second_begin)
    assert hash(first_end) == hash(expected_end) == hash(second_end)
    assert match_mode_position_begin(first_begin) == expected_match
    assert match_mode_position_access(first_begin) == array_name
    assert match_mode_position_access(first_end) == array_name
    matched_begin = match_mode_position_bounds(first_begin, first_end)
    assert type(matched_begin) is llir.ArrayAccess
    assert matched_begin == expected_begin
    assert matched_begin is not first_begin
    assert matched_begin.array is not first_begin.array
    assert matched_begin.index is not first_begin.index
    assert LLIRLowerer().lower_llir(first_begin) == expected_begin_cpp
    assert LLIRLowerer().lower_llir(first_end) == expected_end_cpp
    assert LLIRLowerer().lower_llir(matched_begin) == expected_begin_cpp

    accesses = [
        cast(llir.ArrayAccess, value)
        for value in (first_begin, first_end, second_begin, second_end)
    ]
    assert all(access.tensor_access is None for access in accesses)
    assert all(type(access.array) is llir.Var for access in accesses)
    arrays = [cast(llir.Var, access.array) for access in accesses]
    assert all(array.name == array_name for array in arrays)
    assert all(array.type is llir.DataType.PTR_INT for array in arrays)
    assert all(array.is_ptr is False for array in arrays)
    assert all(array.is_restrict is False for array in arrays)
    assert all(array.tensor_access is None for array in arrays)
    assert len({id(access) for access in accesses}) == 4
    assert len({id(array) for array in arrays}) == 4
    assert first_begin is not first_end
    assert first_begin is not second_begin
    assert first_end is not second_end
    assert first_begin.array is not first_end.array
    assert first_begin.index is not first_end.index
    assert first_begin.index is not first_iterator.iterator_var_llir
    assert first_end.index is not first_iterator.iterator_var_llir
    assert second_begin.index is not second_iterator.iterator_var_llir
    assert second_end.index is not second_iterator.iterator_var_llir

    def owned_children(
        begin: llir.ArrayAccess,
        end: llir.ArrayAccess,
    ) -> list[llir.Expr]:
        children: list[llir.Expr] = [
            begin.array,
            begin.index,
            end.array,
            end.index,
        ]
        if type(end.index) is llir.Add:
            add = cast(llir.Add, end.index)
            children.extend((add.left, add.right))
        return children

    first_children = owned_children(
        cast(llir.ArrayAccess, first_begin),
        cast(llir.ArrayAccess, first_end),
    )
    second_children = owned_children(
        cast(llir.ArrayAccess, second_begin),
        cast(llir.ArrayAccess, second_end),
    )
    assert len({id(child) for child in first_children}) == len(first_children)
    assert len({id(child) for child in second_children}) == len(second_children)
    assert {id(child) for child in first_children}.isdisjoint(
        {id(child) for child in second_children}
    )

    for access in accesses:
        if type(access.index) is llir.Var:
            index_var = cast(llir.Var, access.index)
            assert index_var.type is llir.DataType.INT
            assert index_var.is_ptr is False
            assert index_var.is_restrict is False
            assert index_var.tensor_access is None
        elif type(access.index) is llir.Literal:
            literal = cast(llir.Literal, access.index)
            assert type(literal.value) is int
            assert literal.data_type is llir.DataType.INT
        else:
            add = cast(llir.Add, access.index)
            assert type(add.left) is llir.Var
            assert cast(llir.Var, add.left).type is llir.DataType.INT
            assert type(add.right) is llir.Literal
            assert cast(llir.Literal, add.right).value == 1
            assert cast(llir.Literal, add.right).data_type is llir.DataType.INT

    with pytest.raises(FrozenInstanceError):
        cast(llir.ArrayAccess, first_begin).index = llir.Literal(2)
    if with_parent:
        with pytest.raises(FrozenInstanceError):
            cast(llir.Add, cast(llir.ArrayAccess, first_end).index).left = llir.Var(
                "other", llir.DataType.INT
            )

    assert tensor_state == (
        tensor.name,
        tensor.symbol_id,
        tensor.format,
        tensor.shape,
        tensor.dtype,
        tuple(tensor.mode_order or ()),
        tensor._assignment,
    )
    assert index_state(index) == index_before
    if parent is not None:
        assert index_state(parent) == parent_before
    assert access_state == (
        tensor_access.access_id,
        tensor_access.tensor,
        tensor_access.tensor_id,
        tuple(tensor_access.indices),
        tensor_access.index_ids,
    )


def test_mode_position_matching_is_exact_and_collection_is_structural() -> None:
    parent_begin = llir.ArrayAccess(
        llir.Var("A1_pos", llir.DataType.PTR_INT),
        llir.Var("pA0", llir.DataType.INT),
    )
    parent_end = llir.ArrayAccess(
        llir.Var("A1_pos", llir.DataType.PTR_INT),
        llir.Add(
            llir.Var("pA0", llir.DataType.INT),
            llir.Literal(1, llir.DataType.INT),
        ),
    )
    root_begin = llir.ArrayAccess(
        llir.Var("B0_pos", llir.DataType.PTR_INT),
        llir.Literal(0, llir.DataType.INT),
    )
    raw = llir.RawStmt("use(C1_pos[pC0], A1_pos[pA0])")
    body: list[llir.Stmt] = [
        llir.VarInit(llir.Var("pA1_end", llir.DataType.INT), parent_end),
        llir.ForLoop(
            init=llir.VarInit(llir.Var("pA1", llir.DataType.INT), parent_begin),
            cond=llir.BinOp(
                "<",
                llir.Var("pA1", llir.DataType.INT),
                llir.Var("pA1_end", llir.DataType.INT),
            ),
            update=llir.Increment(llir.Var("pA1", llir.DataType.INT)),
            body=[llir.VarInit(llir.Var("pB0", llir.DataType.INT), root_begin), raw],
        ),
    ]
    context = LLIRTraversalContext("test", "collect_mode_position_arrays")

    assert collect_mode_position_arrays(body, context) == [
        "A1_pos",
        "B0_pos",
        "C1_pos",
    ]
    assert has_sparse_inner_loop(body) is True
    assert find_sparse_pos_array(body) == "A1_pos"
    assert (
        has_sparse_inner_loop(
            [
                llir.ForLoop(
                    init=llir.VarInit(
                        llir.Var("pA1", llir.DataType.INT),
                        llir.Var("A1_pos[pA0]", llir.DataType.INT),
                    ),
                    cond=llir.Literal(True),
                    update=llir.Increment(llir.Var("pA1", llir.DataType.INT)),
                    body=[],
                )
            ]
        )
        is False
    )
    assert (
        find_sparse_pos_array(
            [
                llir.VarInit(
                    llir.Var("pA1", llir.DataType.INT),
                    llir.Var("A1_pos[pA0]", llir.DataType.INT),
                )
            ]
        )
        is None
    )
    assert find_sparse_pos_array([llir.RawStmt("A1_pos[pA0]")]) == ("A1_pos")

    wrong_type = llir.ArrayAccess(
        llir.Var("A1_pos", llir.DataType.STD_VECTOR_C_INT),
        llir.Var("pA0", llir.DataType.INT),
    )
    wrong_index = llir.ArrayAccess(
        llir.Var("A1_pos", llir.DataType.PTR_INT),
        llir.Var("pA0", llir.DataType.INT64),
    )
    wrong_literal = llir.ArrayAccess(
        llir.Var("A0_pos", llir.DataType.PTR_INT),
        llir.Literal(0),
    )
    access_metadata = llir.ArrayAccess(
        llir.Var("A1_pos", llir.DataType.PTR_INT),
        llir.Var("pA0", llir.DataType.INT),
    )
    object.__setattr__(access_metadata, "tensor_access", object())
    base_metadata = llir.ArrayAccess(
        llir.Var(
            "A1_pos",
            llir.DataType.PTR_INT,
            tensor_access=cast(llir.TensorAccessMetadata, object()),
        ),
        llir.Var("pA0", llir.DataType.INT),
    )
    index_metadata = llir.ArrayAccess(
        llir.Var("A1_pos", llir.DataType.PTR_INT),
        llir.Var(
            "pA0",
            llir.DataType.INT,
            tensor_access=cast(llir.TensorAccessMetadata, object()),
        ),
    )
    semantic_misses = [
        wrong_type,
        wrong_index,
        wrong_literal,
        access_metadata,
        base_metadata,
        index_metadata,
        llir.ArrayAccess(
            llir.Var("A1_pos", llir.DataType.PTR_INT, is_ptr=True),
            llir.Var("pA0", llir.DataType.INT),
        ),
        llir.ArrayAccess(
            llir.Var("A1_pos", llir.DataType.PTR_INT, is_restrict=True),
            llir.Var("pA0", llir.DataType.INT),
        ),
        llir.ArrayAccess(
            llir.Var("A1_pos", llir.DataType.PTR_INT),
            llir.Var("not-an-identifier", llir.DataType.INT),
        ),
        llir.ArrayAccess(
            llir.Var("not-position", llir.DataType.PTR_INT),
            llir.Var("pA0", llir.DataType.INT),
        ),
    ]
    for value in semantic_misses:
        assert match_mode_position_begin(value) is None
        assert match_mode_position_access(value) is None

    forged_end = llir.ArrayAccess(
        llir.Var("A1_pos", llir.DataType.PTR_INT),
        llir.Add(
            llir.Var("pA0", llir.DataType.INT),
            llir.Literal(1, llir.DataType.INT),
        ),
    )
    object.__setattr__(cast(llir.Add, forged_end.index), "op", "-")
    invalid_ends = [
        root_begin,
        forged_end,
        llir.ArrayAccess(
            llir.Var("A1_pos", llir.DataType.PTR_INT),
            llir.Add(
                llir.Literal(1, llir.DataType.INT),
                llir.Var("pA0", llir.DataType.INT),
            ),
        ),
        llir.ArrayAccess(
            llir.Var("A1_pos", llir.DataType.PTR_INT),
            llir.Add(
                llir.Var("pA0", llir.DataType.INT),
                llir.Literal(1, llir.DataType.INT64),
            ),
        ),
    ]
    assert all(
        match_mode_position_bounds(parent_begin, end) is None for end in invalid_ends
    )

    class UnknownPositionAccess(llir.ArrayAccess):
        pass

    class UnknownPositionAdd(llir.Add):
        pass

    class UnknownPositionVar(llir.Var):
        pass

    unknown_access = UnknownPositionAccess(
        llir.Var("A1_pos", llir.DataType.PTR_INT),
        llir.Var("pA0", llir.DataType.INT),
    )
    unknown_base = llir.ArrayAccess(
        UnknownPositionVar("A1_pos", llir.DataType.PTR_INT),
        llir.Var("pA0", llir.DataType.INT),
    )
    unknown_index = llir.ArrayAccess(
        llir.Var("A1_pos", llir.DataType.PTR_INT),
        UnknownPositionVar("pA0", llir.DataType.INT),
    )
    unknown_end = llir.ArrayAccess(
        llir.Var("A1_pos", llir.DataType.PTR_INT),
        UnknownPositionAdd(
            llir.Var("pA0", llir.DataType.INT),
            llir.Literal(1, llir.DataType.INT),
        ),
    )
    for value in (unknown_access, unknown_base, unknown_index, unknown_end):
        assert match_mode_position_access(value) is None
    assert match_mode_position_bounds(parent_begin, unknown_end) is None
    with pytest.raises(LLIRTraversalError, match="unknown_llir_node"):
        collect_mode_position_arrays(
            [llir.VarInit(llir.Var("x", llir.DataType.INT), unknown_access)], context
        )


@pytest.mark.parametrize("scalar_accumulator", (False, True))
def test_all_coo_transform_coordinate_initializers_are_structured_typed_and_owned(
    scalar_accumulator: bool,
) -> None:
    source = _build_all_coo_transform_loop()
    source_initializer = cast(llir.VarInit, source.body[0])
    source_access = cast(llir.ArrayAccess, source_initializer.value)
    source_cpp = LLIRLowerer().lower_llir(source)
    assert source_cpp == (
        "for (int pMask0 = 0; pMask0 < pMask0_end; pMask0 = pMask1_end) {\n"
        "  int r = Mask0_crd[pMask0];\n"
        "}"
    )

    first_loop, first_initializer, first = _all_coo_transform_coordinate_read(
        scalar_accumulator=scalar_accumulator,
        source=source,
    )
    second_loop, _, second = _all_coo_transform_coordinate_read(
        scalar_accumulator=scalar_accumulator
    )

    expected = llir.ArrayAccess(
        array=llir.Var("Mask0_crd", llir.DataType.PTR_INT),
        index=llir.Var("pMask0", llir.DataType.INT64),
    )
    assert first == expected == second
    assert hash(first) == hash(expected) == hash(second)
    assert first.tensor_access is None
    assert type(first.array) is llir.Var
    assert cast(llir.Var, first.array).type is llir.DataType.PTR_INT
    assert type(first.index) is llir.Var
    assert cast(llir.Var, first.index).type is llir.DataType.INT64
    assert first is not second
    assert first.array is not second.array
    assert first.index is not second.index
    assert first is not source_access
    assert first != source_access
    assert not any(statement is source_initializer for statement in first_loop.body)
    assert not any(statement == source_initializer for statement in first_loop.body)

    first_candidates = [cast(llir.VarInit, first_loop.init)] + [
        cast(llir.VarInit, statement)
        for statement in first_loop.body
        if type(statement) is llir.VarInit
    ]
    second_candidates = [cast(llir.VarInit, second_loop.init)] + [
        cast(llir.VarInit, statement)
        for statement in second_loop.body
        if type(statement) is llir.VarInit
    ]
    first_iterator = next(
        initializer.var
        for initializer in first_candidates
        if initializer.var.name == "pMask0"
    )
    second_iterator = next(
        initializer.var
        for initializer in second_candidates
        if initializer.var.name == "pMask0"
    )
    assert first.index is not first_iterator
    assert second.index is not second_iterator
    assert LLIRLowerer().lower_llir(first_initializer) == (
        "int64_t r = Mask0_crd[pMask0];"
    )
    first_loop_cpp = LLIRLowerer().lower_llir(first_loop)
    assert first_loop_cpp.count("  int64_t r = Mask0_crd[pMask0];") == 1
    assert "  int r = Mask0_crd[pMask0];" not in first_loop_cpp
    assert LLIRLowerer().lower_llir(source) == source_cpp
    with pytest.raises(FrozenInstanceError):
        first.index = llir.Var("other", llir.DataType.INT64)


def test_all_coo_transform_end_bound_is_structured_typed_owned_and_byte_exact() -> None:
    source = _build_all_coo_transform_loop()
    source_cpp = LLIRLowerer().lower_llir(source)
    first_loop, first_initializer, first = _all_coo_transform_end_bound(source=source)
    second_loop, second_initializer, second = _all_coo_transform_end_bound()

    expected = llir.Add(
        llir.Var("pMask0", llir.DataType.INT64),
        llir.Literal(1, data_type=llir.DataType.INT64),
    )
    assert type(first) is llir.Add
    assert type(second) is llir.Add
    assert first == expected == second
    assert hash(first) == hash(expected) == hash(second)
    assert first != llir.BinOp(
        "+",
        llir.Var("pMask0", llir.DataType.INT64),
        llir.Literal(1, data_type=llir.DataType.INT64),
    )
    assert type(first.left) is llir.Var
    first_left = cast(llir.Var, first.left)
    assert first_left.name == "pMask0"
    assert first_left.type is llir.DataType.INT64
    assert first_left.tensor_access is None
    assert first_left.is_ptr is False
    assert first_left.is_restrict is False
    assert type(first.right) is llir.Literal
    first_right = cast(llir.Literal, first.right)
    assert first_right.value == 1
    assert type(first_right.value) is int
    assert first_right.data_type is llir.DataType.INT64

    assert first is not second
    assert first.left is not second.left
    assert first.right is not second.right
    assert first.left is not cast(llir.VarInit, first_loop.init).var
    assert second.left is not cast(llir.VarInit, second_loop.init).var
    assert first_initializer is not second_initializer
    assert first_initializer.var is not second_initializer.var
    assert first_initializer.value is first
    assert second_initializer.value is second
    assert first_initializer.var.type is llir.DataType.INT64
    assert LLIRLowerer().lower_llir(first_initializer) == (
        "int64_t pMask1_end = pMask0 + 1;"
    )
    assert "  int64_t pMask1_end = pMask0 + 1;" in LLIRLowerer().lower_llir(first_loop)
    assert LLIRLowerer().lower_llir(source) == source_cpp


def _grouped_route_resize_statements(
    statements: list[llir.Stmt],
) -> list[llir.MemberCallStmt]:
    return [
        cast(llir.MemberCallStmt, statement)
        for statement in statements
        if type(statement) is llir.MemberCallStmt
        and cast(llir.MemberCallStmt, statement).member == "resize"
    ]


def test_all_coo_grouped_preallocation_is_structured_typed_owned_and_byte_exact() -> (
    None
):
    first_source = _build_all_coo_transform_loop_with_output_write()
    first_source_bound = cast(llir.Var, first_source.cond.right)
    first_lowerer = CINLowerer()
    first_lowerer._used_scalar_accum = False
    first_stmts = first_lowerer._transform_coo_loop_for_openmp(
        [first_source], _ALL_COO_TENSOR_NAMES
    )
    second_lowerer = CINLowerer()
    second_lowerer._used_scalar_accum = False
    second_stmts = second_lowerer._transform_coo_loop_for_openmp(
        [_build_all_coo_transform_loop_with_output_write()], _ALL_COO_TENSOR_NAMES
    )

    first_resizes = _grouped_route_resize_statements(first_stmts)
    second_resizes = _grouped_route_resize_statements(second_stmts)
    assert len(first_resizes) == 1
    assert len(second_resizes) == 1
    first = first_resizes[0]
    second = second_resizes[0]

    assert type(first.base) is llir.Var
    base = cast(llir.Var, first.base)
    assert base.name == "Sampled_values"
    assert base.type is llir.DataType.STD_VECTOR_FLOAT32
    assert base.is_ptr is False
    assert base.is_restrict is False
    assert base.tensor_access is None
    assert first.member == "resize"
    assert first.template_args == ()
    assert first.args == (llir.Var("pMask0_end", llir.DataType.INT),)
    argument = cast(llir.Var, first.args[0])
    assert argument.type is llir.DataType.INT
    assert argument.is_ptr is False
    assert argument.is_restrict is False
    assert argument.tensor_access is None
    assert argument is not first_source_bound

    group_loop = next(
        cast(llir.ForLoop, statement)
        for statement in first_stmts
        if type(statement) is llir.ForLoop
        and cast(llir.ForLoop, statement).omp_parallel_for
    )
    body_assign = next(
        cast(llir.Assign, statement)
        for statement in group_loop.body
        if type(statement) is llir.Assign
        and type(cast(llir.Assign, statement).var) is llir.ArrayAccess
    )
    body_array = cast(llir.Var, cast(llir.ArrayAccess, body_assign.var).array)
    assert base is not body_array
    assert base == body_array
    assert first_stmts[first_stmts.index(group_loop) - 1] is first

    assert first is not second
    assert first.base is not second.base
    assert first.args[0] is not second.args[0]

    assert LLIRLowerer().lower_llir(first) == "Sampled_values.resize(pMask0_end);"
    combined = LLIRLowerer().lower_llir(list(first_stmts))
    assert combined.count("Sampled_values.resize(pMask0_end);") == 1
    assert not any(
        type(statement) is llir.RawStmt
        and ".resize" in cast(llir.RawStmt, statement).code
        for statement in first_stmts
    )


@pytest.mark.parametrize(
    ("output_type", "is_ptr", "is_restrict"),
    (
        (llir.DataType.PTR_FLOAT32, True, False),
        (llir.DataType.FLOAT32, False, False),
        (llir.DataType.NO_TYPE, False, False),
        (llir.DataType.STD_VECTOR_FLOAT32, True, False),
        (llir.DataType.STD_VECTOR_FLOAT32, False, True),
    ),
)
def test_all_coo_preallocation_rejects_known_non_vector_receivers(
    output_type: llir.DataType,
    is_ptr: bool,
    is_restrict: bool,
) -> None:
    lowerer = CINLowerer()
    lowerer._used_scalar_accum = False
    source = _build_all_coo_transform_loop_with_output_write(
        output_type=output_type,
        is_ptr=is_ptr,
        is_restrict=is_restrict,
    )

    with pytest.raises(
        TypeError,
        match="exact metadata-free std::vector Var",
    ):
        lowerer._transform_coo_loop_for_openmp([source], _ALL_COO_TENSOR_NAMES)


def test_all_coo_preallocation_rejects_provenance_bearing_receiver() -> None:
    source = _build_all_coo_transform_loop_with_output_write()
    assignment = cast(llir.Assign, source.body[-1])
    receiver = cast(llir.Var, cast(llir.ArrayAccess, assignment.var).array)
    index = IndexVar("i")
    access = TensorVar("Output", fmt="d")[index]
    receiver.tensor_access = llir.TensorAccessMetadata(
        access_id=access.access_id,
        tensor_id=access.tensor_id,
        index_ids=access.index_ids,
        role=llir.TensorAccessRole.RESULT_WRITE,
    )
    lowerer = CINLowerer()
    lowerer._used_scalar_accum = False

    with pytest.raises(
        TypeError,
        match="exact metadata-free std::vector Var",
    ):
        lowerer._transform_coo_loop_for_openmp([source], _ALL_COO_TENSOR_NAMES)


@pytest.mark.parametrize(
    ("bound_type", "is_ptr", "is_restrict"),
    (
        (llir.DataType.FLOAT32, False, False),
        (llir.DataType.INT, True, False),
        (llir.DataType.INT, False, True),
    ),
)
def test_all_coo_preallocation_rejects_invalid_extent_metadata(
    bound_type: llir.DataType,
    is_ptr: bool,
    is_restrict: bool,
) -> None:
    source = _build_all_coo_transform_loop_with_output_write()
    source.cond = llir.BinOp(
        "<",
        source.cond.left,
        llir.Var(
            "pMask0_end",
            bound_type,
            is_ptr=is_ptr,
            is_restrict=is_restrict,
        ),
    )
    lowerer = CINLowerer()
    lowerer._used_scalar_accum = False

    with pytest.raises(
        TypeError,
        match="exact metadata-free integral Var",
    ):
        lowerer._transform_coo_loop_for_openmp([source], _ALL_COO_TENSOR_NAMES)


def test_all_coo_preallocation_rejects_provenance_bearing_extent() -> None:
    source = _build_all_coo_transform_loop_with_output_write()
    bound = cast(llir.Var, source.cond.right)
    index = IndexVar("i")
    access = TensorVar("Bound", fmt="d")[index]
    bound.tensor_access = llir.TensorAccessMetadata(
        access_id=access.access_id,
        tensor_id=access.tensor_id,
        index_ids=access.index_ids,
        role=llir.TensorAccessRole.INPUT_READ,
    )
    lowerer = CINLowerer()
    lowerer._used_scalar_accum = False

    with pytest.raises(
        TypeError,
        match="exact metadata-free integral Var",
    ):
        lowerer._transform_coo_loop_for_openmp([source], _ALL_COO_TENSOR_NAMES)


def test_all_coo_flat_preallocation_is_discarded_on_the_known_nnz_route() -> None:
    lowerer = CINLowerer()
    lowerer._used_scalar_accum = True
    lowerer.final_result_tensor_var = TensorVar("Sampled", fmt="oo")
    transformed = lowerer._transform_coo_loop_for_openmp(
        [
            _build_all_coo_transform_loop_with_output_write(
                output_type=llir.DataType.PTR_FLOAT32,
                is_ptr=True,
            )
        ],
        _ALL_COO_TENSOR_NAMES,
    )

    assert lowerer._known_nnz_var == "_known_nnz"
    assert _grouped_route_resize_statements(transformed) == []
    assert not any(
        type(statement) is llir.RawStmt
        and ".resize" in cast(llir.RawStmt, statement).code
        for statement in transformed
    )
    assert ".resize(" not in LLIRLowerer().lower_llir(list(transformed))


def test_production_all_coo_preallocation_skips_dead_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement = _build_activating_all_coo_sddmm()
    statement_before = str(statement)
    captured: list[llir.MemberCallStmt] = []
    original_member_call_stmt = llir.MemberCallStmt

    class _RecordingMemberCallStmt(original_member_call_stmt):  # type: ignore[misc]
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            if self.member == "resize":
                captured.append(self)

    monkeypatch.setattr(llir, "MemberCallStmt", _RecordingMemberCallStmt)
    with regblock_force(False):
        lowerer = CINLowerer()
        lowered = lowerer.lower_IndexStmt(statement)
    cpp = LLIRLowerer().lower_llir(lowered)

    assert str(statement) == statement_before
    assert captured == []
    assert ".resize(" not in cpp


def test_production_all_coo_end_bound_activates_then_is_suppressed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement = _build_activating_all_coo_sddmm()
    statement_before = str(statement)
    original_transform = CINLowerer._transform_coo_loop_for_openmp
    captured: list[llir.Add] = []

    def record_end_bound(
        self: CINLowerer,
        statements: list[llir.Stmt],
        tensor_names: Iterable[str],
    ) -> list[llir.Stmt]:
        transformed = original_transform(self, statements, tensor_names)

        def collect(value: object) -> None:
            if type(value) is llir.VarInit:
                initializer = cast(llir.VarInit, value)
                if (
                    initializer.var.name == "pMask1_end"
                    and type(initializer.value) is llir.Add
                ):
                    captured.append(cast(llir.Add, initializer.value))
            if isinstance(value, llir.Node):
                for child in vars(value).values():
                    collect(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    collect(child)

        collect(transformed)
        return transformed

    monkeypatch.setattr(
        CINLowerer,
        "_transform_coo_loop_for_openmp",
        record_end_bound,
    )
    with regblock_force(False):
        lowerer = CINLowerer()
        lowered = lowerer.lower_IndexStmt(statement)
    cpp = LLIRLowerer().lower_llir(lowered)

    assert str(statement) == statement_before
    assert captured == [
        llir.Add(
            llir.Var("pMask0", llir.DataType.INT64),
            llir.Literal(1, data_type=llir.DataType.INT64),
        )
    ]
    assert "pMask1_end" not in cpp
    assert "pMask1 = pMask0" not in cpp
    assert "pMask1 <" not in cpp
    assert "pMask1++" not in cpp
    assert "pMask0 < pMask0_end; pMask0++" in cpp
    assert [record.pass_name for record in lowerer.llir_pass_run_records] == [
        "insert_sparse_prefetch",
        "hoist_dense_pointers",
        "eliminate_single_iteration_loops",
        "hoist_loop_invariant_factors",
        "rewrite_dynamic_vector_accesses",
    ]


def test_production_known_nnz_size_is_structured_typed_owned_and_byte_exact() -> None:
    with regblock_force(False):
        statement = _build_activating_all_coo_sddmm()
        statement_before = str(statement)
        first_lowerer = CINLowerer()
        first_function = cast(
            llir.Function,
            first_lowerer.lower_IndexStmt(statement),
        )
        second_lowerer = CINLowerer()
        second_function = cast(
            llir.Function,
            second_lowerer.lower_IndexStmt(statement),
        )

    def known_nnz_initializer(function: llir.Function) -> llir.VarInit:
        matches = [
            cast(llir.VarInit, candidate)
            for candidate in function.body
            if type(candidate) is llir.VarInit
            and cast(llir.VarInit, candidate).var.name == "_known_nnz"
        ]
        assert len(matches) == 1
        return matches[0]

    first = known_nnz_initializer(first_function)
    second = known_nnz_initializer(second_function)
    # The mask's stored-value count: input 0's values, read through the call.
    expected = llir.VarInit(
        var=llir.Var("_known_nnz", llir.DataType.INT64),
        value=llir.FunctionCall(
            name="::scorch_input_values_length",
            args=(
                llir.Var(llir.KERNEL_CALL, llir.DataType.CONST_PTR_SCORCH_KERNEL_CALL),
                llir.Literal(0, llir.DataType.INT),
            ),
        ),
    )
    first_interface = first_function.interface
    assert first_interface is not None
    assert [tensor.name for tensor in first_interface.inputs] == [
        "Mask",
        "Query",
        "Key",
    ]

    assert type(first) is llir.VarInit
    assert first == expected == second
    assert hash(first) == hash(expected) == hash(second)
    assert first is not second
    assert first.var is not second.var
    assert first.var.name == "_known_nnz"
    assert first.var.type is llir.DataType.INT64
    assert first.var.tensor_access is None
    assert first.var.is_ptr is False
    assert first.var.is_restrict is False
    assert first.op == "="
    assert first.cast is False

    first_call, (first_index,) = assert_helper_call(
        first.value, "::scorch_input_values_length", (), 1
    )
    second_call, (second_index,) = assert_helper_call(
        second.value, "::scorch_input_values_length", (), 1
    )
    assert first_call == second_call
    assert hash(first_call) == hash(second_call)
    assert first_call is not second_call
    _assert_int_literal(first_index, 0)
    assert first_index is not second_index
    assert first_call.args[0] is not second_call.args[0]
    assert first_call.args[0] is not first_function.args[0]

    first_cpp = LLIRLowerer().lower_llir(first_function)
    second_cpp = LLIRLowerer().lower_llir(second_function)
    assert first_cpp == second_cpp
    assert LLIRLowerer().lower_llir(first) == (
        "int64_t _known_nnz = ::scorch_input_values_length(scorch_call, 0);"
    )
    assert (
        first_cpp.count(
            "int64_t _known_nnz = ::scorch_input_values_length(scorch_call, 0);"
        )
        == 1
    )
    for level in range(2):
        owner_name = f"Sampled{level}_crd_array"
        pointer_name = f"Sampled{level}_crd"

        def initializer(function: llir.Function, name: str) -> llir.VarInit:
            return next(
                cast(llir.VarInit, candidate)
                for candidate in function.body
                if type(candidate) is llir.VarInit
                and cast(llir.VarInit, candidate).var.name == name
            )

        first_owner = initializer(first_function, owner_name)
        second_owner = initializer(second_function, owner_name)
        first_pointer = initializer(first_function, pointer_name)
        second_pointer = initializer(second_function, pointer_name)
        assert first_owner == second_owner
        assert first_owner is not second_owner
        assert first_owner.var is not second_owner.var
        _, _, count = assert_result_array_owner(
            first_owner, owner_name, llir.DataType.INT
        )
        assert type(count) is llir.Var
        assert cast(llir.Var, count).name == "_known_nnz"
        assert count is not first.var

        assert first_pointer == second_pointer
        assert first_pointer is not second_pointer
        assert first_pointer.var is not second_pointer.var
        _, pointer_call = assert_result_array_pointer(
            first_pointer,
            pointer_name,
            llir.DataType.PTR_INT,
            owner_name,
            llir.DataType.INT,
        )
        assert pointer_call.base is not first_owner.var
        assert (
            first_cpp.count(
                f"::scorch_array {owner_name} = "
                "::scorch_array_empty<int>(scorch_call, _known_nnz);"
            )
            == 1
        )
        assert first_cpp.count(f"int* {pointer_name} = {owner_name}.data<int>();") == 1
    assert not any(
        type(candidate) is llir.RawStmt
        and (
            candidate.code.startswith("int64_t _known_nnz =")
            or ("_known_nnz" in candidate.code and "_crd_array" in candidate.code)
        )
        for candidate in first_function.body
    )
    assert str(statement) == statement_before
    assert first_lowerer.llir_pass_run_records == second_lowerer.llir_pass_run_records
    assert [record.pass_name for record in first_lowerer.llir_pass_run_records] == [
        "insert_sparse_prefetch",
        "hoist_dense_pointers",
        "eliminate_single_iteration_loops",
        "hoist_loop_invariant_factors",
        "rewrite_dynamic_vector_accesses",
    ]

    first.var.name = "owned_target"
    first_call_var = cast(llir.Var, first_call.args[0])
    first_call_var.name = "owned_call"
    assert second.var.name == "_known_nnz"
    assert cast(llir.Var, second_call.args[0]).name == llir.KERNEL_CALL
    assert cast(llir.Var, first_function.args[0]).name == llir.KERNEL_CALL
    assert str(statement) == statement_before


def test_mutated_unknown_post_op_cannot_be_silently_skipped():
    post_ops = PostOps(ops=[], extra_tensors=[])
    lowerer = CINLowerer(post_ops=post_ops)
    post_ops.ops.append(PostOp(kind="clip"))

    with pytest.raises(
        UnsupportedFeature,
        match=r"stage=CIN lowering: unsupported post-op kind 'clip'",
    ):
        lowerer._emit_post_ops("output", "i")


@pytest.mark.parametrize(
    ("fmt", "indices", "expected_index"),
    (
        ("d", ("i",), "i"),
        ("ds", ("i", "j"), "pInput1"),
    ),
)
def test_nonworkspace_tensor_reads_lower_to_frozen_structured_accesses(
    fmt: str,
    indices: tuple[str, ...],
    expected_index: str,
) -> None:
    index_vars = tuple(IndexVar(name) for name in indices)
    tensor = TensorVar("Input", fmt=fmt)
    access = tensor[index_vars[0] if len(index_vars) == 1 else index_vars]
    original_indices = tuple(access.indices)

    lowered = CINLowerer().lower_TensorAccess(access)

    assert type(lowered) is llir.ArrayAccess
    structured = cast(llir.ArrayAccess, lowered)
    assert cast(llir.Var, structured.array).name == "Input_val"
    assert cast(llir.Var, structured.array).type is llir.DataType.PTR_FLOAT32
    assert cast(llir.Var, structured.index).name == expected_index
    assert cast(llir.Var, structured.index).type is llir.DataType.INT
    assert structured.tensor_access == llir.TensorAccessMetadata(
        access_id=access.access_id,
        tensor_id=access.tensor_id,
        index_ids=access.index_ids,
        role=llir.TensorAccessRole.INPUT_READ,
    )
    assert LLIRLowerer().lower_llir(structured) == f"Input_val[{expected_index}]"
    assert tuple(access.indices) == original_indices
    assert access.tensor is tensor


@pytest.mark.parametrize(
    ("dim", "dense", "index_names"),
    (
        pytest.param(0, False, (), id="scalar"),
        pytest.param(1, True, ("i",), id="dense"),
        pytest.param(2, False, ("i", "j"), id="coordinate"),
    ),
)
def test_generic_workspace_reads_fail_closed_before_llir_construction(
    dim: int,
    dense: bool,
    index_names: tuple[str, ...],
) -> None:
    workspace = Workspace("wksp", dim=dim, dtype=torch.float32, dense=dense)
    index_vars = tuple(IndexVar(name) for name in index_names)
    if not index_vars:
        access = workspace.get_default_access()
    else:
        key = index_vars[0] if len(index_vars) == 1 else index_vars
        access = workspace[key]
    original_indices = tuple(access.indices)

    with pytest.raises(
        CompilerInvariantError,
        match=(
            r"stage=CIN lowering pass=lower_TensorAccess: workspace tensor 'wksp' "
            r"reached generic value lowering; workspace reads require a "
            r"workspace-specific consumer"
        ),
    ):
        CINLowerer().lower_TensorAccess(access)

    assert tuple(access.indices) == original_indices
    assert access.tensor is workspace


def test_direct_workspace_rhs_fails_before_an_invalid_kernel_is_built() -> None:
    index = IndexVar("i")
    result = TensorVar("Result", fmt="d")
    workspace = Workspace("wksp", dim=1, dtype=result.dtype, dense=True)
    statement = ForAll(
        index,
        TensorAssign(result[index], workspace[index]),
    )
    original = str(statement)
    lowerer = CINLowerer()

    with pytest.raises(
        CompilerInvariantError,
        match=(
            r"stage=CIN lowering pass=lower_TensorAccess: workspace tensor 'wksp' "
            r"reached generic value lowering"
        ),
    ):
        lowerer.lower_IndexStmt(statement)

    assert lowerer.llir_pass_run_records == ()
    assert str(statement) == original


def test_dense_level_shape_reads_use_frozen_structured_array_accesses() -> None:
    row, column = IndexVar("row"), IndexVar("column")
    result = TensorVar("Result", shape=(3, 5), fmt="dd")
    operand = TensorVar("Input", shape=(3, 5), fmt="dd")
    statement = ForAll(
        row,
        ForAll(
            column,
            TensorAssign(result[row, column], operand[row, column]),
        ),
    )

    lowered = CINLowerer().lower_IndexStmt(statement)

    assert type(lowered) is llir.Function
    function = cast(llir.Function, lowered)
    initializers = {
        node.var.name: cast(llir.VarInit, node)
        for node in function.body
        if type(node) is llir.VarInit
    }
    expected = {
        "Result0_size": ("result_shape", 0),
        "Result1_size": ("result_shape", 1),
        "Input0_size": ("Input_shape", 0),
        "Input1_size": ("Input_shape", 1),
    }
    for initializer_name, (shape_name, level) in expected.items():
        initializer = initializers[initializer_name]
        assert type(initializer.value) is llir.ArrayAccess
        access = cast(llir.ArrayAccess, initializer.value)
        # The shapes are spans over the call's arrays (kernel_runtime.h).
        assert access == llir.ArrayAccess(
            array=llir.Var(shape_name, llir.DataType.INT64_SPAN),
            index=llir.Literal(level, data_type=llir.DataType.INT64),
        )
        assert type(access.array) is llir.Var
        assert cast(llir.Var, access.array).type is llir.DataType.INT64_SPAN
        assert type(access.index) is llir.Literal
        assert cast(llir.Literal, access.index).data_type is llir.DataType.INT64
        assert access.tensor_access is None
        assert LLIRLowerer().lower_llir(initializer) == (
            f"int64_t {initializer_name} = {shape_name}[{level}];"
        )

    result_access = cast(llir.ArrayAccess, initializers["Result0_size"].value)
    with pytest.raises(FrozenInstanceError):
        result_access.index = llir.Literal(1)


def test_cin_reference_rewrite_rebuilds_frozen_access_and_preserves_metadata() -> None:
    index = IndexVar("ix")
    tensor = TensorVar("Input", fmt="d")
    logical_access = tensor[index]
    metadata = llir.TensorAccessMetadata(
        access_id=logical_access.access_id,
        tensor_id=logical_access.tensor_id,
        index_ids=logical_access.index_ids,
        role=llir.TensorAccessRole.INPUT_READ,
    )
    source = llir.ArrayAccess(
        array=llir.Var("Array[ix]", llir.DataType.PTR_FLOAT32),
        index=llir.Var("ix offset", llir.DataType.INT),
        tensor_access=metadata,
    )

    rewritten = CINLowerer._rewrite_expr_refs(source, {"ix": "root"})
    repeated = CINLowerer._rewrite_expr_refs(rewritten, {"ix": "root"})

    assert type(rewritten) is llir.ArrayAccess
    assert cast(llir.Var, rewritten.array).name == "Array[root]"
    assert cast(llir.Var, rewritten.index).name == "root offset"
    assert rewritten.tensor_access is metadata
    assert repeated == rewritten
    assert repeated is not rewritten
    assert cast(llir.Var, source.array).name == "Array[ix]"
    assert cast(llir.Var, source.index).name == "ix offset"


def test_cin_value_reference_rewrite_rebuilds_member_call_stmt_children() -> None:
    source = llir.MemberCallStmt(
        base=llir.Var("workspace", llir.DataType.NO_TYPE),
        member="store",
        template_args=(llir.DataType.FLOAT32,),
        args=(
            llir.ArrayAccess(
                array=llir.Var("Output_val", llir.DataType.PTR_FLOAT32),
                index=llir.Var("position", llir.DataType.INT64),
            ),
            llir.Var("workspace_limit", llir.DataType.INT64),
        ),
    )
    statements: list[llir.Stmt] = [source]

    CINLowerer._rewrite_val_refs(
        statements,
        {
            "workspace": "thread_workspace",
            "Output_val[": "Output_val.data()[",
        },
    )

    rewritten = cast(llir.MemberCallStmt, statements[0])
    assert type(rewritten) is llir.MemberCallStmt
    assert rewritten is not source
    assert rewritten.base == llir.Var("thread_workspace", llir.DataType.NO_TYPE)
    assert rewritten.member == source.member == "store"
    assert rewritten.template_args == source.template_args == (llir.DataType.FLOAT32,)
    assert rewritten.args == (
        llir.ArrayAccess(
            array=llir.Var("Output_val.data()", llir.DataType.PTR_FLOAT32),
            index=llir.Var("position", llir.DataType.INT64),
        ),
        llir.Var("thread_workspace_limit", llir.DataType.INT64),
    )
    assert LLIRLowerer().lower_llir(rewritten) == (
        "thread_workspace.store<float>(Output_val.data()[position], "
        "thread_workspace_limit);"
    )
    assert LLIRLowerer().lower_llir(source) == (
        "workspace.store<float>(Output_val[position], workspace_limit);"
    )


def _dense_workspace_zero_fill_cin() -> ForAll:
    i = IndexVar("i")
    j = IndexVar("j")
    k = IndexVar("k")

    c = TensorVar("C", fmt="dd")
    a = TensorVar("A", fmt="dd")
    b = TensorVar("B", fmt="dd")
    wksp = Workspace("wksp", dim=1, dtype=c.dtype, dense=True)

    return ForAll(
        i,
        Where(
            producer=ForAll(
                k,
                ForAll(
                    j,
                    TensorAssign(
                        wksp[j],
                        a[i, k] * b[k, j],
                        op=Operation.ADD,
                    ),
                ),
            ),
            consumer=ForAll(
                j,
                TensorAssign(
                    c[i, j],
                    wksp[j],
                ),
            ),
        ),
    )


def _collect_matching_statements(value, predicate) -> list:
    found: list = []
    if isinstance(value, (list, tuple)):
        for child in value:
            found.extend(_collect_matching_statements(child, predicate))
        return found
    if not isinstance(value, llir.Stmt):
        return found
    if predicate(value):
        found.append(value)
    for attribute in (
        "body",
        "then_body",
        "else_body",
        "before_parallel_body",
        "pre_parallel_body",
        "post_parallel_body",
    ):
        child = getattr(value, attribute, None)
        if child:
            found.extend(_collect_matching_statements(child, predicate))
    branches = getattr(value, "then_body_list", None)
    if branches:
        for branch in branches:
            found.extend(_collect_matching_statements(branch, predicate))
    return found


def test_dense_workspace_zero_fill_statements_are_structured_and_byte_exact() -> None:
    first = CINLowerer().lower_IndexStmt(_dense_workspace_zero_fill_cin())
    second = CINLowerer().lower_IndexStmt(_dense_workspace_zero_fill_cin())

    def is_memset(stmt: llir.Stmt) -> bool:
        return type(stmt) is llir.FunctionCallStmt and stmt.name == "memset"

    def is_alias(stmt: llir.Stmt) -> bool:
        return (
            type(stmt) is llir.VarInit
            and type(stmt.var) is llir.Var
            and stmt.var.name == "wksp0_size"
        )

    memsets = _collect_matching_statements(first, is_memset)
    aliases = _collect_matching_statements(first, is_alias)
    assert len(memsets) == 1
    assert len(aliases) == 1

    memset = cast(llir.FunctionCallStmt, memsets[0])
    assert type(memset.args) is tuple
    assert len(memset.args) == 3
    receiver, zero, product = memset.args
    assert type(receiver) is llir.Var
    assert receiver.name == "wksp"
    assert receiver.type is llir.DataType.PTR_FLOAT32
    assert type(zero) is llir.Literal
    assert zero.value == 0
    assert zero.data_type is llir.DataType.INT
    assert type(product) is llir.Mul
    assert type(product.left) is llir.Var
    assert cast(llir.Var, product.left).name == "wksp0_size"
    assert cast(llir.Var, product.left).type is llir.DataType.INT64
    assert type(product.right) is llir.Sizeof
    assert cast(llir.Sizeof, product.right).data_type is llir.DataType.FLOAT32

    alias = cast(llir.VarInit, aliases[0])
    assert alias.var.type is llir.DataType.INT64
    assert type(alias.value) is llir.Var
    assert cast(llir.Var, alias.value).name == "B1_size"
    assert cast(llir.Var, alias.value).type is llir.DataType.INT64

    def is_raw(stmt: llir.Stmt) -> bool:
        return type(stmt) is llir.RawStmt

    for raw in _collect_matching_statements(first, is_raw):
        assert "memset" not in cast(llir.RawStmt, raw).code
        assert not cast(llir.RawStmt, raw).code.startswith("int64_t ")

    assert LLIRLowerer().lower_llir(memset) == (
        "memset(wksp, 0, wksp0_size * sizeof(float));"
    )
    assert LLIRLowerer().lower_llir(alias) == "int64_t wksp0_size = B1_size;"
    cpp = LLIRLowerer().lower_llir(first)
    assert cpp.count("memset(wksp, 0, wksp0_size * sizeof(float));") == 1
    assert cpp.count("int64_t wksp0_size = B1_size;") == 1
    assert cpp.index("int64_t wksp0_size") < cpp.index("wksp_pool_owner.get()")
    assert cpp.index("__restrict__ wksp") < cpp.index("memset(wksp, 0,")

    second_memset = cast(
        llir.FunctionCallStmt,
        _collect_matching_statements(second, is_memset)[0],
    )
    second_alias = cast(
        llir.VarInit,
        _collect_matching_statements(second, is_alias)[0],
    )
    assert second_memset == memset
    assert second_memset is not memset
    assert second_memset.args[0] is not memset.args[0]
    assert second_memset.args[2] is not memset.args[2]
    assert second_alias is not alias
    assert second_alias.var is not alias.var

    rewriter_context = LLIRTraversalContext(
        stage="zero-fill test",
        pass_name="detach",
    )
    detached = LLIRRewriter(rewriter_context).rewrite(memset)
    assert detached == memset
    assert detached is not memset
    assert detached.args[0] is not memset.args[0]
    assert detached.args[2] is not memset.args[2]


def test_cin_value_reference_rewrite_rebuilds_zero_fill_children() -> None:
    source = llir.FunctionCallStmt(
        name="memset",
        template_args=(llir.DataType.FLOAT32,),
        args=(
            llir.Var(name="wksp", type=llir.DataType.PTR_FLOAT32),
            llir.Literal(value=0, data_type=llir.DataType.INT),
            llir.Mul(
                llir.Var(name="wksp0_size", type=llir.DataType.INT64),
                llir.Sizeof(data_type=llir.DataType.FLOAT32),
            ),
        ),
    )
    statements: list[llir.Stmt] = [source]

    CINLowerer._rewrite_val_refs(statements, {"wksp": "thread_wksp"})

    rewritten = cast(llir.FunctionCallStmt, statements[0])
    assert type(rewritten) is llir.FunctionCallStmt
    assert rewritten is not source
    assert rewritten.name == "memset"
    assert rewritten.template_args == (llir.DataType.FLOAT32,)
    assert cast(llir.Var, rewritten.args[0]).name == "thread_wksp"
    assert rewritten.args[1] == llir.Literal(value=0, data_type=llir.DataType.INT)
    product = cast(llir.Mul, rewritten.args[2])
    assert cast(llir.Var, product.left).name == "thread_wksp0_size"
    assert type(product.right) is llir.Sizeof
    assert cast(llir.Sizeof, product.right).data_type is llir.DataType.FLOAT32
    assert LLIRLowerer().lower_llir(rewritten) == (
        "memset<float>(thread_wksp, 0, thread_wksp0_size * sizeof(float));"
    )
    assert LLIRLowerer().lower_llir(source) == (
        "memset<float>(wksp, 0, wksp0_size * sizeof(float));"
    )


def test_dense_workspace_write_back_copy_is_structured_and_byte_exact() -> None:
    first = CINLowerer().lower_IndexStmt(_dense_workspace_zero_fill_cin())
    second = CINLowerer().lower_IndexStmt(_dense_workspace_zero_fill_cin())

    def is_memcpy(stmt: llir.Stmt) -> bool:
        return type(stmt) is llir.FunctionCallStmt and stmt.name == "memcpy"

    copies = _collect_matching_statements(first, is_memcpy)
    assert len(copies) == 1

    copy = cast(llir.FunctionCallStmt, copies[0])
    assert type(copy.args) is tuple
    assert len(copy.args) == 3
    destination, source, byte_count = copy.args

    assert type(destination) is llir.AddressOf
    row_slot = cast(llir.ArrayAccess, destination.operand)
    assert type(row_slot) is llir.ArrayAccess
    # This is a physical block base for a whole memcpy span, not one logical
    # scalar result write.  Scalar tensor-access provenance would be misleading.
    assert row_slot.tensor_access is None
    values = cast(llir.Var, row_slot.array)
    assert type(values) is llir.Var
    assert values.name == "C_values"
    assert values.type is llir.DataType.PTR_FLOAT32
    row_start = cast(llir.Mul, row_slot.index)
    assert type(row_start) is llir.Mul
    assert type(row_start.left) is llir.Var
    assert cast(llir.Var, row_start.left).name == "pC0"
    assert cast(llir.Var, row_start.left).type is llir.DataType.INT64
    assert type(row_start.right) is llir.Var
    assert cast(llir.Var, row_start.right).name == "C1_size"
    assert cast(llir.Var, row_start.right).type is llir.DataType.INT64

    assert type(source) is llir.Var
    assert cast(llir.Var, source).name == "wksp"
    assert cast(llir.Var, source).type is llir.DataType.PTR_FLOAT32

    assert type(byte_count) is llir.Mul
    count = cast(llir.Mul, byte_count)
    assert type(count.left) is llir.Var
    assert cast(llir.Var, count.left).name == "wksp0_size"
    assert cast(llir.Var, count.left).type is llir.DataType.INT64
    assert type(count.right) is llir.Sizeof
    assert cast(llir.Sizeof, count.right).data_type is llir.DataType.FLOAT32

    def is_raw(stmt: llir.Stmt) -> bool:
        return type(stmt) is llir.RawStmt

    for raw in _collect_matching_statements(first, is_raw):
        assert "memcpy" not in cast(llir.RawStmt, raw).code

    assert LLIRLowerer().lower_llir(copy) == (
        "memcpy(&C_values[pC0 * C1_size], wksp, wksp0_size * sizeof(float));"
    )
    cpp = LLIRLowerer().lower_llir(first)
    assert (
        cpp.count("memcpy(&C_values[pC0 * C1_size], wksp, wksp0_size * sizeof(float));")
        == 1
    )
    # The write-back copy stays after the accumulation loop's memset.
    assert cpp.index("memset(wksp, 0,") < cpp.index("memcpy(&C_values[")

    second_copy = cast(
        llir.FunctionCallStmt,
        _collect_matching_statements(second, is_memcpy)[0],
    )
    assert second_copy == copy
    assert second_copy is not copy
    assert second_copy.args[0] is not copy.args[0]
    assert (
        cast(llir.AddressOf, second_copy.args[0]).operand
        is not cast(llir.AddressOf, copy.args[0]).operand
    )
    assert second_copy.args[1] is not copy.args[1]
    assert second_copy.args[2] is not copy.args[2]

    rewriter_context = LLIRTraversalContext(
        stage="write-back test",
        pass_name="detach",
    )
    detached = LLIRRewriter(rewriter_context).rewrite(copy)
    assert detached == copy
    assert detached is not copy
    assert detached.args[0] is not copy.args[0]
    assert (
        cast(llir.AddressOf, detached.args[0]).operand
        is not cast(llir.AddressOf, copy.args[0]).operand
    )
    assert detached.args[1] is not copy.args[1]
    assert detached.args[2] is not copy.args[2]


def test_cin_value_reference_rewrite_rebuilds_write_back_children() -> None:
    source = llir.FunctionCallStmt(
        name="memcpy",
        args=(
            llir.AddressOf(
                operand=llir.ArrayAccess(
                    array=llir.Var(name="C_values", type=llir.DataType.PTR_FLOAT32),
                    index=llir.Mul(
                        llir.Var(name="pC0", type=llir.DataType.INT64),
                        llir.Var(name="C1_size", type=llir.DataType.INT64),
                    ),
                ),
            ),
            llir.Var(name="wksp", type=llir.DataType.PTR_FLOAT32),
            llir.Mul(
                llir.Var(name="wksp0_size", type=llir.DataType.INT64),
                llir.Sizeof(data_type=llir.DataType.FLOAT32),
            ),
        ),
    )
    statements: list[llir.Stmt] = [source]

    CINLowerer._rewrite_val_refs(statements, {"wksp": "thread_wksp"})

    rewritten = cast(llir.FunctionCallStmt, statements[0])
    assert type(rewritten) is llir.FunctionCallStmt
    assert rewritten is not source
    assert rewritten.name == "memcpy"
    destination = cast(llir.AddressOf, rewritten.args[0])
    assert type(destination) is llir.AddressOf
    assert destination is not source.args[0]
    row_slot = cast(llir.ArrayAccess, destination.operand)
    assert cast(llir.Var, row_slot.array).name == "C_values"
    row_start = cast(llir.Mul, row_slot.index)
    assert cast(llir.Var, row_start.left).name == "pC0"
    assert cast(llir.Var, row_start.right).name == "C1_size"
    assert cast(llir.Var, rewritten.args[1]).name == "thread_wksp"
    byte_count = cast(llir.Mul, rewritten.args[2])
    assert cast(llir.Var, byte_count.left).name == "thread_wksp0_size"
    assert type(byte_count.right) is llir.Sizeof
    assert cast(llir.Sizeof, byte_count.right).data_type is llir.DataType.FLOAT32
    assert LLIRLowerer().lower_llir(rewritten) == (
        "memcpy(&C_values[pC0 * C1_size], thread_wksp, "
        "thread_wksp0_size * sizeof(float));"
    )
    assert LLIRLowerer().lower_llir(source) == (
        "memcpy(&C_values[pC0 * C1_size], wksp, wksp0_size * sizeof(float));"
    )


def test_nondefault_coo_intersection_keeps_live_coordinate_end_bounds():
    row, column = IndexVar("r"), IndexVar("c")
    result = TensorVar("Intersect", fmt="oo", mode_order=[1, 0])
    left = TensorVar("Left", fmt="oo", mode_order=[1, 0])
    right = TensorVar("Right", fmt="oo", mode_order=[1, 0])
    assignment = TensorAssign(
        result[row, column],
        left[row, column] * right[row, column],
    )
    scheduled = cast(
        ForAll,
        Scheduler.auto_schedule(ForAll(row, ForAll(column, assignment))),
    )

    cpp = LLIRLowerer().lower_llir(CINLowerer().lower_IndexStmt(scheduled))

    assert "int pLeft1_end = 0;" in cpp
    assert "pLeft1_end = pLeft0 + 1;" in cpp
    assert "pLeft1_end < pLeft0_end" in cpp
    assert "pLeft1 < pLeft1_end && pRight1 < pRight1_end" in cpp
    assert "pLeft0 = pLeft1_end;" in cpp
    assert "int pRight1_end = 0;" in cpp
    assert "pRight1_end = pRight0 + 1;" in cpp
    assert "pRight1_end < pRight0_end" in cpp
    assert "pRight0 = pRight1_end;" in cpp


def _dense_workspace_pool_cin(a_fmt: str = "dd") -> ForAll:
    i = IndexVar("i")
    j = IndexVar("j")
    k = IndexVar("k")

    c = TensorVar("C", fmt="dd")
    a = TensorVar("A", fmt=a_fmt)
    b = TensorVar("B", fmt="dd")
    wksp = Workspace("wksp", dim=1, dtype=c.dtype, dense=True)

    return ForAll(
        i,
        Where(
            producer=ForAll(
                k,
                ForAll(
                    j,
                    TensorAssign(
                        wksp[j],
                        a[i, k] * b[k, j],
                        op=Operation.ADD,
                    ),
                ),
            ),
            consumer=ForAll(
                j,
                TensorAssign(
                    c[i, j],
                    wksp[j],
                ),
            ),
        ),
    )


def _pool_owner_loop(lowered: llir.Node) -> llir.ForLoop:
    loops = _collect_matching_statements(
        lowered,
        lambda stmt: type(stmt) is llir.ForLoop and bool(stmt.before_parallel_body),
    )
    assert len(loops) == 1
    return cast(llir.ForLoop, loops[0])


def _expected_pool_owner_value() -> llir.FunctionCall:
    return llir.FunctionCall(
        "scorch_make_aligned_buffer",
        [
            llir.FunctionCall(
                "scorch_checked_size_product",
                [
                    llir.Cast(
                        expr=llir.Var(name="wksp_thread_count", type=llir.DataType.INT),
                        data_type=llir.DataType.SIZE_T,
                    ),
                    llir.Cast(
                        expr=llir.Var(name="B1_size", type=llir.DataType.INT64),
                        data_type=llir.DataType.SIZE_T,
                    ),
                ],
                local_callable=False,
            )
        ],
        template_args=(llir.DataType.FLOAT32,),
        local_callable=False,
    )


def _expected_pool_borrow_value() -> llir.Add:
    return llir.Add(
        llir.MemberCall(
            base=llir.Var(name="wksp_pool_owner", type=llir.DataType.NO_TYPE),
            member="get",
        ),
        llir.Mul(
            llir.Cast(
                expr=llir.FunctionCall("omp_get_thread_num", local_callable=False),
                data_type=llir.DataType.SIZE_T,
            ),
            llir.Cast(
                expr=llir.Var(name="B1_size", type=llir.DataType.INT64),
                data_type=llir.DataType.SIZE_T,
            ),
        ),
    )


def test_dense_workspace_pool_ownership_is_structured_and_byte_exact() -> None:
    first = CINLowerer().lower_IndexStmt(_dense_workspace_pool_cin())
    second = CINLowerer().lower_IndexStmt(_dense_workspace_pool_cin())

    loop = _pool_owner_loop(first)
    assert loop.before_parallel_body is not None
    thread_count, owner = loop.before_parallel_body

    assert type(thread_count) is llir.VarInit
    count_init = cast(llir.VarInit, thread_count)
    assert count_init.var == llir.Var(name="wksp_thread_count", type=llir.DataType.INT)
    assert count_init.op == "="
    assert count_init.cast is False
    assert type(count_init.value) is llir.FunctionCall
    assert count_init.value == llir.FunctionCall(
        "scorch_nthreads",
        [
            llir.Literal(-1, llir.DataType.INT),
            llir.Var(name="A0_size", type=llir.DataType.INT),
        ],
        local_callable=False,
    )
    # The policy, evaluated once for the pool; the region's team is the count.
    assert LLIRLowerer().lower_llir(cast(llir.Expr, count_init.value)) == (
        "scorch_nthreads(-1, A0_size)"
    )
    assert loop.omp_num_threads == "wksp_thread_count"

    assert type(owner) is llir.VarInit
    owner_init = cast(llir.VarInit, owner)
    assert owner_init.var == llir.Var(name="wksp_pool_owner", type=llir.DataType.AUTO)
    assert type(owner_init.value) is llir.FunctionCall
    owner_value = cast(llir.FunctionCall, owner_init.value)
    assert type(owner_value.template_args) is tuple
    assert type(owner_value.args) is tuple
    assert owner_value == _expected_pool_owner_value()

    borrows = _collect_matching_statements(
        first,
        lambda stmt: (
            type(stmt) is llir.VarInit
            and type(stmt.var) is llir.Var
            and stmt.var.name == "wksp"
            and stmt.var.is_restrict
        ),
    )
    assert len(borrows) == 1
    borrow = cast(llir.VarInit, borrows[0])
    assert borrow.var == llir.Var(
        name="wksp",
        type=llir.DataType.PTR_FLOAT32,
        is_restrict=True,
    )
    assert borrow.var.is_ptr is False
    assert borrow.var.tensor_access is None
    assert type(borrow.value) is llir.Add
    assert borrow.value == _expected_pool_borrow_value()
    assert loop.pre_parallel_body is not None
    assert borrow in loop.pre_parallel_body

    assert LLIRLowerer().lower_llir(thread_count) == (
        "int wksp_thread_count = scorch_nthreads(-1, A0_size);"
    )
    assert LLIRLowerer().lower_llir(owner) == (
        "auto wksp_pool_owner = scorch_make_aligned_buffer<float>("
        "scorch_checked_size_product((size_t)wksp_thread_count, "
        "(size_t)B1_size));"
    )
    assert LLIRLowerer().lower_llir(borrow) == (
        "float* __restrict__ wksp = wksp_pool_owner.get() + "
        "(size_t)omp_get_thread_num() * (size_t)B1_size;"
    )
    cpp = LLIRLowerer().lower_llir(first)
    assert cpp.index("int wksp_thread_count") < cpp.index("auto wksp_pool_owner")
    assert cpp.index("auto wksp_pool_owner") < cpp.index("#pragma omp parallel")
    assert cpp.index("int64_t wksp0_size") < cpp.index("__restrict__ wksp")
    assert cpp.index("__restrict__ wksp") < cpp.index("memset(wksp, 0,")

    def is_raw(stmt: llir.Stmt) -> bool:
        return type(stmt) is llir.RawStmt

    for raw in _collect_matching_statements(first, is_raw):
        code = cast(llir.RawStmt, raw).code
        assert "pool_owner" not in code
        assert "thread_count" not in code
        # The D1 const input-pointer declarations legitimately spell
        # __restrict__; only the workspace borrow must not reappear raw.
        assert "__restrict__ wksp" not in code

    second_loop = _pool_owner_loop(second)
    assert second_loop.before_parallel_body is not None
    second_count, second_owner = second_loop.before_parallel_body
    assert second_count == thread_count
    assert second_count is not thread_count
    assert cast(llir.VarInit, second_count).var is not count_init.var
    assert cast(llir.VarInit, second_count).value is not count_init.value
    assert second_owner == owner
    assert second_owner is not owner

    rewriter_context = LLIRTraversalContext(
        stage="pool test",
        pass_name="detach",
    )
    for statement in (thread_count, owner, borrow):
        detached = LLIRRewriter(rewriter_context).rewrite(statement)
        assert detached == statement
        assert detached is not statement
        assert cast(llir.VarInit, detached).var is not (
            cast(llir.VarInit, statement).var
        )


def test_sparse_workspace_pool_policy_is_typed_on_the_atomic_path() -> None:
    lowered = CINLowerer().lower_IndexStmt(_dense_workspace_pool_cin("ds"))

    loop = _pool_owner_loop(lowered)
    assert getattr(loop, "_use_atomic_scheduling", False) is True
    assert loop.before_parallel_body is not None
    thread_count, owner = loop.before_parallel_body

    count_init = cast(llir.VarInit, thread_count)
    assert type(count_init.value) is llir.FunctionCall
    assert count_init.value == llir.FunctionCall(
        "scorch_nthreads",
        [
            llir.ArrayAccess(
                array=llir.Var(name="A1_pos", type=llir.DataType.NO_TYPE),
                index=llir.Var(name="A0_size", type=llir.DataType.INT),
            ),
            llir.Var(name="A0_size", type=llir.DataType.INT),
        ],
        local_callable=False,
    )
    assert LLIRLowerer().lower_llir(cast(llir.Expr, count_init.value)) == (
        "scorch_nthreads(A1_pos[A0_size], A0_size)"
    )
    assert loop.omp_num_threads == "wksp_thread_count"
    assert cast(llir.VarInit, owner).value == _expected_pool_owner_value()

    cpp = LLIRLowerer().lower_llir(lowered)
    assert "int wksp_thread_count = scorch_nthreads(A1_pos[A0_size], A0_size);" in cpp
    assert "num_threads(wksp_thread_count)" in cpp
    assert (
        "float* __restrict__ wksp = wksp_pool_owner.get() + "
        "(size_t)omp_get_thread_num() * (size_t)B1_size;"
    ) in cpp


def _expected_atomic_nnz_init() -> llir.VarInit:
    return llir.VarInit(
        var=llir.Var(name="_nnz", type=llir.DataType.INT),
        value=llir.ArrayAccess(
            array=llir.Var(name="A1_pos", type=llir.DataType.NO_TYPE),
            index=llir.Var(name="A0_size", type=llir.DataType.INT),
        ),
    )


def _expected_atomic_chunk_init() -> llir.VarInit:
    return llir.VarInit(
        var=llir.Var(name="_chunk", type=llir.DataType.INT),
        value=llir.FunctionCall(
            "std::max",
            [
                llir.Literal(16, llir.DataType.INT),
                llir.FunctionCall(
                    "std::min",
                    [
                        llir.Literal(256, llir.DataType.INT),
                        llir.BinOp(
                            "/",
                            llir.Var(name="_nnz", type=llir.DataType.INT),
                            llir.Mul(
                                llir.FunctionCall(
                                    "omp_get_num_threads", local_callable=False
                                ),
                                llir.Literal(128, llir.DataType.INT),
                            ),
                        ),
                    ],
                ),
            ],
        ),
    )


def test_atomic_work_stealing_prelude_is_typed() -> None:
    """The C12/C13 prelude owns typed nnz/chunk initializations."""

    lowered = CINLowerer().lower_IndexStmt(_dense_workspace_pool_cin("ds"))
    loop = _pool_owner_loop(lowered)
    assert getattr(loop, "_use_atomic_scheduling", False) is True
    assert loop.pre_parallel_body is not None
    nnz_init, chunk_init = loop.pre_parallel_body[-2:]

    assert type(nnz_init) is llir.VarInit
    assert type(chunk_init) is llir.VarInit
    nnz_init = cast(llir.VarInit, nnz_init)
    chunk_init = cast(llir.VarInit, chunk_init)
    assert nnz_init == _expected_atomic_nnz_init()
    assert chunk_init == _expected_atomic_chunk_init()
    assert type(nnz_init.value) is llir.ArrayAccess
    assert type(chunk_init.value) is llir.FunctionCall
    assert cast(llir.FunctionCall, chunk_init.value).template_args == ()

    # The bound reference is a fresh typed copy of the loop-condition
    # variable, and the chunk's nnz read is a fresh reference rather than an
    # alias of the declaration target.
    access = cast(llir.ArrayAccess, nnz_init.value)
    loop_bound_reference = cast(llir.BinOp, loop.cond).right
    assert access.index == loop_bound_reference
    assert access.index is not loop_bound_reference
    clamp = cast(llir.FunctionCall, chunk_init.value)
    inner_clamp = cast(llir.FunctionCall, clamp.args[1])
    division = cast(llir.BinOp, inner_clamp.args[1])
    assert division.left == nnz_init.var
    assert division.left is not nnz_init.var

    assert LLIRLowerer().lower_llir(nnz_init) == "int _nnz = A1_pos[A0_size];"
    assert LLIRLowerer().lower_llir(chunk_init) == (
        "int _chunk = std::max(16, std::min(256, "
        "_nnz / (omp_get_num_threads() * 128)));"
    )

    cpp = LLIRLowerer().lower_llir(lowered)
    assert "int _nnz = A1_pos[A0_size];" in cpp
    assert (
        "int _chunk = std::max(16, std::min(256, "
        "_nnz / (omp_get_num_threads() * 128)));"
    ) in cpp
    assert cpp.index("#pragma omp parallel") < cpp.index("int _nnz")
    assert cpp.index("int _nnz") < cpp.index("int _chunk")
    assert cpp.index("int _chunk") < cpp.index("while (true) {")
    assert "_next_row.fetch_add(_chunk, std::memory_order_relaxed)" in cpp

    def is_raw(stmt: llir.Stmt) -> bool:
        return type(stmt) is llir.RawStmt

    for raw in _collect_matching_statements(lowered, is_raw):
        code = cast(llir.RawStmt, raw).code
        assert "int _nnz" not in code
        assert "_chunk" not in code

    rewriter_context = LLIRTraversalContext(
        stage="atomic prelude test",
        pass_name="detach",
    )
    for statement in (nnz_init, chunk_init):
        LLIRWalker(rewriter_context).walk(statement)
        detached = LLIRRewriter(rewriter_context).rewrite(statement)
        assert detached == statement
        assert detached is not statement
        assert cast(llir.VarInit, detached).var is not statement.var
        assert cast(llir.VarInit, detached).value is not statement.value


def test_atomic_prelude_rejects_forged_call_template_state() -> None:
    """A forged chunk clamp cannot escape codegen as an AttributeError."""

    statements = atomic_work_stealing_prelude(
        "A1_pos",
        llir.Var(name="A0_size", type=llir.DataType.INT),
    )
    chunk_init = cast(llir.VarInit, statements[1])
    clamp = cast(llir.FunctionCall, chunk_init.value)

    object.__setattr__(clamp, "template_args", ("float",))
    with pytest.raises(CodegenError, match="template_args"):
        LLIRLowerer().lower_llir(chunk_init)

    del clamp.__dict__["template_args"]
    with pytest.raises(CodegenError, match="template_args"):
        LLIRLowerer().lower_llir(chunk_init)


def _rank2_dense_conversion_cin() -> ForAll:
    row = IndexVar("row")
    column = IndexVar("column")
    result = TensorVar("Result", fmt="oo")
    source = TensorVar("Source", fmt="dd")
    result[row, column] = source[row, column]
    return ForAll(row, ForAll(column, result._assignment))


def _expected_reserve_hint_init() -> llir.VarInit:
    return llir.VarInit(
        var=llir.Var(name="_dynamic_reserve", type=llir.DataType.INT64),
        value=llir.FunctionCall(
            name="std::min",
            template_args=(llir.DataType.INT64,),
            args=[
                llir.FunctionCall(
                    name="scorch_native::checked_product",
                    args=[
                        llir.Var(
                            name="result_shape",
                            type=llir.DataType.INT64_SPAN,
                        ),
                        llir.Literal("evaluate", llir.DataType.STRING),
                        llir.Literal("result_shape", llir.DataType.STRING),
                        llir.Literal(True, llir.DataType.BOOL),
                    ],
                ),
                llir.Literal(2048, llir.DataType.INT64),
            ],
        ),
    )


def test_reserve_hint_declaration_is_typed() -> None:
    """The C7 dynamic reserve hint owns a typed capped checked-product call."""

    lowered = CINLowerer().lower_IndexStmt(_rank2_dense_conversion_cin())

    def is_reserve_init(stmt: llir.Stmt) -> bool:
        return (
            type(stmt) is llir.VarInit
            and type(cast(llir.VarInit, stmt).var) is llir.Var
            and cast(llir.VarInit, stmt).var.name == "_dynamic_reserve"
        )

    initializers = _collect_matching_statements(lowered, is_reserve_init)
    assert len(initializers) == 1
    reserve_init = cast(llir.VarInit, initializers[0])
    assert reserve_init == _expected_reserve_hint_init()

    value = cast(llir.FunctionCall, reserve_init.value)
    assert type(value) is llir.FunctionCall
    assert value.template_args == (llir.DataType.INT64,)
    product = cast(llir.FunctionCall, value.args[0])
    assert type(product) is llir.FunctionCall
    assert product.template_args == ()

    rendered = LLIRLowerer().lower_llir(reserve_init)
    assert rendered == (
        "int64_t _dynamic_reserve = std::min<int64_t>("
        "scorch_native::checked_product("
        'result_shape, "evaluate", "result_shape", true), 2048);'
    )

    cpp = LLIRLowerer().lower_llir(lowered)
    assert rendered in cpp
    assert "Result0_crd.reserve(_dynamic_reserve)" in cpp
    assert "Result1_crd.reserve(_dynamic_reserve)" in cpp
    assert "Result_values.reserve(_dynamic_reserve)" in cpp

    def is_raw(stmt: llir.Stmt) -> bool:
        return type(stmt) is llir.RawStmt

    for raw in _collect_matching_statements(lowered, is_raw):
        code = cast(llir.RawStmt, raw).code
        assert "checked_product" not in code
        assert "_dynamic_reserve" not in code

    rewriter_context = LLIRTraversalContext(
        stage="reserve hint test",
        pass_name="detach",
    )
    LLIRWalker(rewriter_context).walk(reserve_init)
    detached = LLIRRewriter(rewriter_context).rewrite(reserve_init)
    assert detached == reserve_init
    assert detached is not reserve_init
    assert cast(llir.VarInit, detached).var is not reserve_init.var
    assert cast(llir.VarInit, detached).value is not reserve_init.value
    assert cast(
        llir.FunctionCall, cast(llir.VarInit, detached).value
    ).template_args == (llir.DataType.INT64,)


def test_reserve_hint_rejects_forged_diagnostic_literal_state() -> None:
    """A forged diagnostic string literal fails closed at emission."""

    reserve_init = _expected_reserve_hint_init()
    product = cast(
        llir.FunctionCall, cast(llir.FunctionCall, reserve_init.value).args[0]
    )
    diagnostic = cast(llir.Literal, product.args[1])
    object.__setattr__(diagnostic, "value", "\x01evaluate")

    with pytest.raises(CodegenError, match="unsupported character"):
        LLIRLowerer().lower_llir(reserve_init)


def test_workspace_pool_specs_build_fresh_policy_values_per_spec() -> None:
    pool_specs = (
        ParallelWorkspacePoolSpec(
            name="wksp",
            scalar_type=llir.DataType.FLOAT32,
            extent="B1_size",
        ),
        ParallelWorkspacePoolSpec(
            name="other",
            scalar_type=llir.DataType.FLOAT64,
            extent="B2_size",
        ),
    )
    loop = llir.ForLoop(
        init=llir.VarInit(
            llir.Var(name="i", type=llir.DataType.INT64),
            llir.Literal(0, llir.DataType.INT),
        ),
        cond=llir.BinOp(
            "<",
            llir.Var(name="i", type=llir.DataType.INT64),
            llir.Var(name="A0_size", type=llir.DataType.INT64),
        ),
        update=llir.Increment(llir.Var(name="i", type=llir.DataType.INT64)),
        body=[],
    )
    factory = apply_parallel_policy(loop)
    assert factory is not None

    attach_serial_workspace_pools(loop, pool_specs, factory)

    assert loop.before_parallel_body is not None
    assert len(loop.before_parallel_body) == 4
    first_count, first_owner, second_count, second_owner = loop.before_parallel_body
    first_value = cast(llir.VarInit, first_count).value
    second_value = cast(llir.VarInit, second_count).value
    assert first_value == second_value
    assert first_value is not second_value
    assert cast(llir.FunctionCall, first_value).args[1] is not (
        cast(llir.FunctionCall, second_value).args[1]
    )
    assert cast(llir.VarInit, second_owner).value != (
        cast(llir.VarInit, first_owner).value
    )
    second_owner_value = cast(llir.FunctionCall, cast(llir.VarInit, second_owner).value)
    assert second_owner_value.template_args == (llir.DataType.FLOAT64,)


def test_workspace_pool_policy_without_typed_value_fails_closed() -> None:
    pool_specs = (
        ParallelWorkspacePoolSpec(
            name="wksp",
            scalar_type=llir.DataType.FLOAT32,
            extent="B1_size",
        ),
    )
    loop = llir.ForLoop(
        init=None,
        cond=llir.Var(name="never", type=llir.DataType.BOOL),
        update=llir.FunctionCall("advance"),
        body=[],
        omp_num_threads="scorch_nthreads(opaque, rows)",
    )

    with pytest.raises(CompilerInvariantError, match="no typed value"):
        attach_serial_workspace_pools(loop, pool_specs, None)


def test_typed_thread_policy_factory_mirrors_the_affine_trip_count() -> None:
    stride = llir.Literal(4, llir.DataType.INT)
    loop = llir.ForLoop(
        init=llir.VarInit(
            llir.Var(name="i", type=llir.DataType.INT64),
            llir.Literal(0, llir.DataType.INT),
        ),
        cond=llir.BinOp(
            "<",
            llir.Var(name="i", type=llir.DataType.INT64),
            llir.Var(name="A0_size", type=llir.DataType.INT64),
        ),
        update=llir.Assign(
            llir.Var(name="i", type=llir.DataType.INT64),
            stride,
            op=llir.AssignOp.ADD_ASSIGN,
        ),
        body=[],
    )

    factory = typed_thread_policy_factory(loop, None)
    assert factory is not None
    value = factory()

    assert LLIRLowerer().lower_llir(value) == (
        "scorch_nthreads(-1, (A0_size + 4 - 1) / 4)"
    )
    rows = cast(llir.BinOp, cast(llir.FunctionCall, value).args[1])
    numerator = cast(llir.BinOp, rows.left)
    assert cast(llir.Add, numerator.left).right is not stride
    assert rows.right is not stride
    assert factory() == value
    assert factory() is not value


def test_atomic_counter_is_emitted_once_by_codegen_without_a_dead_decl() -> None:
    lowerer = CINLowerer()
    lowered = lowerer.lower_IndexStmt(_dense_workspace_pool_cin("ds"))

    cpp = LLIRLowerer().lower_llir(lowered)
    # int64_t: the chunk bounds read from the counter are compared with the
    # int64_t extent (``std::min(_start + _chunk, A0_size)``), which did not
    # build against an ``int`` counter.
    assert cpp.count("std::atomic<int64_t> _next_row{0};") == 1
    # The lowerer no longer constructs a shadow counter declaration: codegen
    # owns the emission from the loop's _atomic_counter_var marker alone.
    assert not hasattr(lowerer, "_atomic_counter_decl")

    counter_raws = _collect_matching_statements(
        lowered,
        lambda stmt: (
            type(stmt) is llir.RawStmt and "_next_row" in cast(llir.RawStmt, stmt).code
        ),
    )
    assert counter_raws == []


def test_public_lowerer_rejects_outermost_recursive_entry() -> None:
    """Caller-supplied ``recurse=True`` previously skipped the raw-entry
    structural boundary entirely and leaked raw AttributeError."""

    from scorch._core.compiler.compile_options import CompileOptions

    options = CompileOptions.from_environment(
        environ={},
        regblock_override=False,
        verify_cin_override=False,
    )
    i = IndexVar("i")
    result = TensorVar("C", fmt="d", shape=(4,))
    source = TensorVar("A", fmt="d", shape=(4,))
    program = ForAll(i, TensorAssign(result[i], source[i], op=Operation.ADD))
    program.index_var = object()  # type: ignore[assignment]

    with pytest.raises(VerificationError) as error:
        CINLowerer(compile_options=options).lower_IndexStmt(program, recurse=True)

    codes = {diagnostic.code for diagnostic in error.value.diagnostics}
    assert codes == {"invalid_recursive_entry"}


def test_public_lowerer_rejects_outermost_expression_roots() -> None:
    """A raw expression root has no statement boundary; a cyclic graph
    previously recursed to RecursionError through lower_IndexExpr."""

    from scorch._core.compiler.cin import BinaryOp
    from scorch._core.compiler.compile_options import CompileOptions

    options = CompileOptions.from_environment(
        environ={},
        regblock_override=False,
        verify_cin_override=False,
    )
    i = IndexVar("i")
    access = TensorVar("A", fmt="d", shape=(4,))[i]
    cyclic = BinaryOp(Operation.ADD, access, access)
    object.__setattr__(cyclic, "left", cyclic)

    for entry in ("lower_IndexExpr", "lower_CIN"):
        with pytest.raises(VerificationError) as error:
            getattr(CINLowerer(compile_options=options), entry)(cyclic)
        codes = {diagnostic.code for diagnostic in error.value.diagnostics}
        assert codes == {"invalid_expression_entry"}


def test_stale_lowerer_reuse_takes_the_validated_boundary() -> None:
    """A second outermost call on a used lowerer must not ride the internal
    recursion bypass onto a malformed graph."""

    from scorch._core.compiler.compile_options import CompileOptions

    options = CompileOptions.from_environment(
        environ={},
        regblock_override=False,
        verify_cin_override=False,
    )
    i = IndexVar("i")
    result = TensorVar("C", fmt="d", shape=(4,))
    source = TensorVar("A", fmt="d", shape=(4,))
    valid = ForAll(i, TensorAssign(result[i], source[i], op=Operation.ADD))
    lowerer = CINLowerer(compile_options=options)
    assert lowerer.lower_IndexStmt(valid)

    j = IndexVar("j")
    hostile = ForAll(
        j,
        TensorAssign(
            TensorVar("D", fmt="d", shape=(4,))[j],
            TensorVar("E", fmt="d", shape=(4,))[j],
            op=Operation.ADD,
        ),
    )
    hostile.index_var = object()  # type: ignore[assignment]

    with pytest.raises(VerificationError) as error:
        lowerer.lower_IndexStmt(hostile)

    codes = {diagnostic.code for diagnostic in error.value.diagnostics}
    assert "invalid_cin_field" in codes


@pytest.mark.parametrize("timed", (False, True))
def test_valid_lowerer_reuse_fails_closed_instead_of_returning_a_subtree(timed):
    from scorch._core.compiler.compilation_context import CompilationContext
    from scorch._core.compiler.compile_options import CompileOptions

    options = CompileOptions.from_environment(
        environ={},
        regblock_override=False,
        verify_cin_override=False,
    )

    def program(result_name, source_name):
        index = IndexVar("i")
        result = TensorVar(result_name, fmt="d", shape=(4,))
        source = TensorVar(source_name, fmt="d", shape=(4,))
        return ForAll(
            index,
            TensorAssign(result[index], source[index], op=Operation.ADD),
        )

    context = CompilationContext(options) if timed else None
    lowerer = CINLowerer(
        compile_options=options,
        compilation_context=context,
    )
    assert type(lowerer.lower_IndexStmt(program("C", "A"))) is llir.Function

    with pytest.raises(VerificationError) as error:
        lowerer.lower_IndexStmt(program("D", "B"))

    assert {diagnostic.code for diagnostic in error.value.diagnostics} == {
        "reused_lowerer"
    }


def test_permuted_dense_level_types_map_through_storage_order() -> None:
    """index-var level metadata must use mode_order position lookup, not the
    stored order as a logical-to-physical map (they differ at rank three)."""

    from scorch._core.compiler.compile_options import CompileOptions

    options = CompileOptions.from_environment(
        environ={},
        regblock_override=False,
        verify_cin_override=False,
    )
    i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
    result = TensorVar("C", fmt="ddd", shape=(2, 3, 4))
    # A TensorVar's shape is in storage order, as einsum builds it: level p holds
    # logical axis mode_order[p], so A's levels hold j, k, i with extents 3, 4, 2.
    source = TensorVar("A", fmt="ddd", shape=(3, 4, 2))
    source.mode_order = [1, 2, 0]
    program = ForAll(
        i,
        ForAll(
            j,
            ForAll(
                k,
                TensorAssign(result[i, j, k], source[i, j, k], op=Operation.ADD),
            ),
        ),
    )
    lowerer = CINLowerer(compile_options=options)
    assert lowerer.lower_IndexStmt(program)

    rhs_levels = {
        index_var.name: entries[0][1]
        for index_var, entries in lowerer.index_var_to_rhs_tensor_level_type.items()
    }
    # mode_order[physical] = logical = [1, 2, 0]: logical i (mode 0) is stored
    # at physical level 2, j at 0, k at 1.
    assert rhs_levels == {"i": 2, "j": 0, "k": 1}
