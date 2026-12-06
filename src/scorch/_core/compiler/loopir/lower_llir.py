"""LoopIR-to-structured-LLIR lowering for the migrated families.

The existing structured LLIR remains the target-specific CxxIR boundary; no
new target IR is introduced.  This module lowers one verified LoopIR
program into a complete LLIR ``evaluate`` function by reusing the exact
production target components the legacy path uses:

- :class:`~scorch._core.compiler.torch_cpp_abi.TorchCppKernelABI` /
  :class:`~scorch._core.compiler.torch_cpp_abi.KernelTensorABI` own the public
  signature, validation, and input prologue (dense extents plus compressed
  ``pos``/``crd`` pointer bindings);
- :class:`~scorch._core.compiler.torch_cpp_abi.ResultTensorAssembler` owns result
  storage initialization and final assembly for dense and canonical-CSR
  outputs;
- the managed production LLIR pass pipeline
  (:class:`~scorch._core.compiler.llir_pass_manager.LLIRPassManager`) applies the
  same typed optimization passes (sparse prefetch, dense pointer hoisting,
  single-iteration elimination, invariant hoisting, dynamic-vector
  rewriting, ...);
- :func:`~scorch._core.compiler.parallel_marking_pass.mark_first_for_loop_parallel`
  applies the same outer-loop parallel policy, under the same gate the
  legacy lowering uses (dense result written by the outer loop variable).

Because the raw loop-nest emission mirrors the legacy lowering
statement-for-statement — dense position chains, sparse position loops,
two-cursor coordinate merges with UNION tail loops, ordered CSR assembly
counters, the affine-split origin/point loops (width constants, the
stepping origin loop, the reconstructed logical coordinate, and the
ragged-tail overshoot break), and the stack workspace region (the
``float wksp[kTile] = {};`` declaration-with-reset, the input-bounded
producer point loop reducing into the workspace, and the synthesized
result-bounded ``// Lower consumer CIN`` copy-out loop) — the generated
C++ for the migrated families is byte-identical to the legacy pipeline's
output; the differential suites lock that equality.  LoopIR itself
contains none of these target details — this module is where target
spelling begins.

Shapes are runtime bindings, not LoopIR content: callers pass concrete input
shapes and the result shape, and this boundary re-resolves every logical
dimension's extent across all of them, failing closed on any disagreement.

Fail-closed surface: this target lowering accepts the migrated program
shapes only.  Unsupported neighbors—permuted compressed structure, merges
of more than two cursors, unbound hierarchical descent, heterogeneous or
n-ary united assemblies, unmanaged sparse reductions, unsupported
schedule/assembly compositions, and arbitrary statement shapes—fail with
:class:`LoopIRTargetError` and a stable code rather than being
approximated.
"""

from __future__ import annotations

import copy

import itertools
import re
from dataclasses import dataclass, fields as dataclass_fields, replace
from enum import Enum
from types import FunctionType, MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    NamedTuple,
    NoReturn,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    TypeGuard,
    Union,
    cast,
)
from weakref import ReferenceType, ref as weakref_ref

import torch

from ....exceptions import _PicklableError
from ...format import LevelType
from ..identity import AccessId, IndexId, SymbolId, new_access_id
from .. import llir
from ..compile_options import CompileOptions
from ..compilation_context import CompilationContext, CompilerStageId
from ..dense_pointer_hoist_pass import DensePointerHoistContext
from ..dynamic_vector_access_pass import DYNAMIC_VECTOR_ACCESS_CONTEXT
from ..llir_pass_manager import (
    CompressedWhereOpenMPPassSpec,
    DensePointerHoistPassSpec,
    LLIRPassPartialFailure,
    LLIRPassManager,
    LLIRRewriteArtifact,
    LLIRStatementListArtifact,
)
from ..llir_traversal import (
    LLIRRewriter,
    LLIRTraversalError,
    LLIRTraversalContext,
    LLIRWalker,
    SUPPORTED_LLIR_NODE_TYPES,
    SUPPORTED_LLIR_STATEMENT_NODE_TYPES,
)
from ..iter_lattice import mark_simd_on_reduction_loops, select_vector_marks
from ..loop_plan import MAX_AFFINE_TILE_WIDTH
from ..merged_coordinate import merged_coordinate_name
from ..parallel_marking_pass import (
    _CPP_KEYWORDS,
    EMPTY_PARALLEL_WORKSPACE_CLUSTER,
    apply_parallel_policy,
    extract_loop_bound,
    find_sparse_pos_array,
    has_sparse_inner_loop,
    mark_first_for_loop_parallel,
)
from ..schedule_lowerer import (
    _contains_tensor_access,
    _declared_names,
    _heap_compact_access,
    _heap_result_copy_group,
    _heap_result_init_group,
    _heap_result_storage_statements,
    _heap_result_tile_names,
    _panel_bound_expression,
    _panel_range_guard,
    _redirect_sparse_prefetch,
    _relayout_pack_loop,
    _relayout_storage_statements,
    _remove_dense_result_zero,
    _rewrite_stmt_access_sequence,
    _unique_name,
)
from ..torch_cpp_abi import (
    ARRAY_EMPTY_HELPER,
    INPUT_SHAPE_HELPER,
    RESULT_ASSIGN_HELPER,
    RESULT_SHAPE_HELPER,
    KernelTensorABI,
    ResultTensorAssembler,
    TorchCppKernelABI,
    dense_block_check,
    dense_blocks,
    index_extent_bindings,
    level_total_check,
)
from ...utils import dtype_to_c_datatype
from ..sparse_accumulator import (
    CHAINED_ACCUMULATOR_STRUCTURE,
    DECLARED_ACCUMULATOR_STRUCTURE,
    SPARSE_ACCUMULATOR_STRUCTURES,
    UNSUPPORTED_ACCUMULATOR_HOST,
    UNSUPPORTED_ACCUMULATOR_STRUCTURE,
    single_coordinate_key,
)
from ..sparse_assembly import (
    DEFAULT_SERIAL_STRATEGY,
    INVALID_SCHEDULE_ASSEMBLY,
    SINGLE_PASS_STRATEGIES,
    SPARSE_ASSEMBLY_STRATEGIES,
    TWO_PASS_STRATEGIES,
    UNSUPPORTED_ASSEMBLY_HOST,
    UNSUPPORTED_ASSEMBLY_STRATEGY,
    compressed_levels_of,
    partitionable_receiver_levels,
)
from .assembly_rule import automatic_assembly
from .llir_scope import reads_out_of_scope
from .parallel_chunk_assembly import (
    PARALLEL_CHUNK_RUNTIME_SPELLINGS,
    ParallelChunkAssemblyContext,
    build_parallel_chunk_assembly,
    parallel_chunk_gate_derivable,
    parallel_chunk_generated_names,
)
from .nodes import (
    AccumulatorStructure,
    AppendEntry,
    AssemblyStrategy,
    BinaryExpr,
    BinaryOp,
    Block,
    CursorId,
    CursorValue,
    DenseFor,
    DensePosition,
    DimensionDecl,
    DimensionId,
    Expr,
    FloatConst,
    IntegerConst,
    IndexValue,
    LEVEL_KIND_TO_LEVEL_TYPE,
    LevelDecl,
    LevelKind,
    Load,
    LoopIRNodeId,
    LoopProgram,
    MergedSparseFor,
    MergeMode,
    PanelOuterFor,
    ParallelDiscipline,
    ParallelIntent,
    ParallelPart,
    ParallelSelection,
    ParallelWork,
    PositionId,
    PositionLoad,
    PositionValue,
    ReduceOp,
    RelayoutDecl,
    RelayoutId,
    RelayoutScope,
    RelayoutStage,
    ResultTileDecl,
    ResultTileId,
    ResultTileRegion,
    RootPosition,
    ScalarType,
    SparseCursorDecl,
    SparseFor,
    SparseWorkSource,
    SparseWindowFor,
    SparseWorkspaceDecl,
    SparseWorkspaceDrainFor,
    SparseWorkspaceInsert,
    SparseWorkspaceRegion,
    SparseWorkspaceValue,
    StagedRead,
    Stmt,
    Store,
    StoreReduce,
    TensorDecl,
    TiledReduce,
    TileId,
    TileInnerFor,
    TileOuterFor,
    VectorLoop,
    VectorLoopPart,
    WorkspaceId,
    WorkspaceDecl,
    WorkspaceRead,
    WorkspaceReduce,
    WorkspaceRegion,
)
from .verifier import (
    LoopIRVerificationError,
    _vector_target_matches,
    _walk_declared_schema,
    verify_program,
)

if TYPE_CHECKING:
    # Imported for annotations only, matching how the two-phase pass's context is
    # imported at its one use site rather than at module scope.
    from ..compressed_where_openmp_pass import OuterCellDomain

# Short names for the statement-level result-storage marker's vocabulary.  Every
# marking site in this file spells one or more ``(array, level, direction)``
# triples, and at that density the fully qualified enum members bury the fact
# each site is stating.
RESULT_VALUES = llir.ResultStorageArray.VALUES
RESULT_POS = llir.ResultStorageArray.POS
RESULT_CRD = llir.ResultStorageArray.CRD
STORAGE_READ = llir.ResultStorageDirection.READ
STORAGE_WRITE = llir.ResultStorageDirection.WRITE

#: One ``(array, level, direction)`` triple, the argument form the marking sites
#: in this file use.  ``level`` is ``None`` for the value vector.
ResultStorageTriple = Tuple[
    llir.ResultStorageArray, Optional[int], llir.ResultStorageDirection
]


def _result_storage_marker(
    result_symbol: SymbolId,
    *references: ResultStorageTriple,
) -> llir.ResultStorageMetadata:
    """One statement's result-storage marker, over the references given.

    The identity is REBUILT rather than shared, following the discipline
    ``_detach_tensor_access_metadata`` applies to access provenance and that
    ``result_id=SymbolId(self.result_symbol.value)`` follows elsewhere in this
    file: a managed pass must own no program state, so nothing reachable from an
    LLIR node aliases the plan's own identity object.
    """

    return llir.ResultStorageMetadata(
        tensor_id=SymbolId(result_symbol.value),
        references=tuple(
            llir.ResultStorageReference(array, level, direction)
            for array, level, direction in references
        ),
    )


_LOOPIR_GRAPH_NODE_TYPES = (
    AppendEntry,
    BinaryExpr,
    Block,
    CursorValue,
    DenseFor,
    DensePosition,
    DimensionDecl,
    FloatConst,
    IntegerConst,
    IndexValue,
    LevelDecl,
    Load,
    LoopProgram,
    MergedSparseFor,
    PanelOuterFor,
    ParallelSelection,
    ParallelWork,
    PositionLoad,
    PositionValue,
    RelayoutDecl,
    RelayoutStage,
    ResultTileDecl,
    ResultTileRegion,
    RootPosition,
    SparseCursorDecl,
    SparseFor,
    SparseWorkSource,
    SparseWindowFor,
    SparseWorkspaceDecl,
    SparseWorkspaceDrainFor,
    SparseWorkspaceInsert,
    SparseWorkspaceRegion,
    SparseWorkspaceValue,
    StagedRead,
    Store,
    StoreReduce,
    TensorDecl,
    TiledReduce,
    TileInnerFor,
    TileOuterFor,
    VectorLoop,
    WorkspaceDecl,
    WorkspaceRead,
    WorkspaceReduce,
    WorkspaceRegion,
)
_LOOPIR_GRAPH_ENUM_TYPES = (
    AccumulatorStructure,
    AssemblyStrategy,
    BinaryOp,
    LevelKind,
    MergeMode,
    ParallelDiscipline,
    ParallelIntent,
    ParallelPart,
    ReduceOp,
    RelayoutScope,
    ScalarType,
    VectorLoopPart,
)
_LOOPIR_IDENTITY_TYPES = (
    SymbolId,
    IndexId,
    LoopIRNodeId,
    DimensionId,
    CursorId,
    PositionId,
    TileId,
    WorkspaceId,
    RelayoutId,
    ResultTileId,
)
_LOOPIR_NODE_TYPE_BY_ID = MappingProxyType(
    {id(node_type): node_type for node_type in _LOOPIR_GRAPH_NODE_TYPES}
)
_LOOPIR_ENUM_TYPE_BY_ID = MappingProxyType(
    {id(enum_type): enum_type for enum_type in _LOOPIR_GRAPH_ENUM_TYPES}
)
_LOOPIR_IDENTITY_TYPE_BY_ID = MappingProxyType(
    {id(identity_type): identity_type for identity_type in _LOOPIR_IDENTITY_TYPES}
)
_LOOPIR_NODE_FIELDS_BY_ID = MappingProxyType(
    {
        id(node_type): tuple(field.name for field in dataclass_fields(node_type))
        for node_type in _LOOPIR_GRAPH_NODE_TYPES
    }
)


class _LoopIRSchemaAuthority(NamedTuple):
    """Tuple-immutable authority for the target's exact schema registries."""

    node_types: object
    enum_types: object
    identity_types: object
    node_fields: object


_LOOPIR_SCHEMA_AUTHORITY = _LoopIRSchemaAuthority(
    node_types=_LOOPIR_NODE_TYPE_BY_ID,
    enum_types=_LOOPIR_ENUM_TYPE_BY_ID,
    identity_types=_LOOPIR_IDENTITY_TYPE_BY_ID,
    node_fields=_LOOPIR_NODE_FIELDS_BY_ID,
)
_MAPPING_WITNESS_FIELDS = frozenset(
    {"_bound_position_snapshot", "_position_load_signatures"}
)
_TUPLE_WITNESS_FIELDS = frozenset(
    {"_target_owner_snapshot", "_value_expression_snapshot"}
)
_IMMUTABLE_WITNESS_FIELDS = _MAPPING_WITNESS_FIELDS | _TUPLE_WITNESS_FIELDS
_OPAQUE_MAPPING_CACHE_FIELDS = frozenset(
    {"cursor_loops", "decls", "dimension_names", "loop_positions", "shapes"}
)
_OPAQUE_TUPLE_CACHE_FIELDS = frozenset(
    {
        "_input_symbols",
        "_program_input_values",
        "_program_inputs_container",
        "cursor_values",
        "loads",
        "loops",
        "position_loads",
    }
)

_SCALAR_TO_TORCH: Dict[ScalarType, torch.dtype] = {
    ScalarType.FLOAT32: torch.float32,
    ScalarType.FLOAT64: torch.float64,
    ScalarType.INT64: torch.int64,
    ScalarType.INT32: torch.int32,
    ScalarType.INT8: torch.int8,
    ScalarType.UINT8: torch.uint8,
}

# How a zero of each floating-point element type is spelled in a scalar
# declaration; every integer element type spells it ``0`` (as B2 does for the
# shipped scalar accumulator).
_FLOATING_ZERO_SPELLINGS: Dict[ScalarType, str] = {
    ScalarType.FLOAT32: "0.0f",
    ScalarType.FLOAT64: "0.0",
}


def _scalar_llir_type(dtype: ScalarType) -> llir.DataType:
    """The LLIR scalar type a value of ``dtype`` is declared with."""
    return dtype_to_c_datatype(_SCALAR_TO_TORCH[dtype])


def _value_pointer_type(torch_dtype: torch.dtype) -> llir.DataType:
    """The pointer type of a value array of ``torch_dtype``.

    Spelled through ``dtype_to_c_datatype``, as the shared result ABI
    (``torch_cpp_abi``) and result-write pass spell it.  ``llir.DataType.
    ptr_type(torch_dtype)`` agrees for every element type but int32, which it
    spells ``int*`` where the shared code spells ``int32_t*``; a completion
    check that compares this target's statements with the shared pass's then
    sees two types for one array.
    """
    return llir.DataType.ptr_type(dtype_to_c_datatype(torch_dtype))


def _is_additive_identity(expr: Optional[Expr]) -> bool:
    """``0.0`` in a floating-point program, ``0`` in an integer one (the
    verifier holds each constant to its program's kind)."""
    if type(expr) is FloatConst:
        return cast(FloatConst, expr).value == 0.0
    if type(expr) is IntegerConst:
        return cast(IntegerConst, expr).value == 0
    return False


_BINARY_TO_CXX: Dict[BinaryOp, str] = {
    BinaryOp.ADD: "+",
    BinaryOp.SUB: "-",
    BinaryOp.MUL: "*",
}

#: One definition, in ``nodes.py`` beside the enum it translates.  This alias
#: keeps every existing use site unchanged while removing the second copy.
_LEVEL_KIND_TO_LEVEL_TYPE: Dict[LevelKind, LevelType] = LEVEL_KIND_TO_LEVEL_TYPE


def _partitionable_receiver(decl: TensorDecl) -> bool:
    """The shared assembly receiver contract, evaluated on a declared result.

    One translation from level kinds to the core level types the shared
    predicate is written over, and a level kind with no translation (COORDINATE,
    SINGLETON) answers False rather than defaulting -- those kinds are declared
    so their disposition is explicit, and silently treating one as dense or
    compressed is exactly the fail-open this codebase forbids.
    """

    kinds = tuple(level.kind for level in decl.levels)
    if any(kind not in LEVEL_KIND_TO_LEVEL_TYPE for kind in kinds):
        return False
    return partitionable_receiver_levels(
        tuple(LEVEL_KIND_TO_LEVEL_TYPE[kind] for kind in kinds)
    )


_CPP_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
# The identifiers a kernel's code names unqualified. The kernel interface's helpers and its
# result array type are named from the global namespace (torch_cpp_abi.RESULT_SHAPE_HELPER,
# llir.DataType.SCORCH_ARRAY), and codegen spells the kernel's parameter with an identifier
# nothing else in the function uses (llir.KERNEL_CALL), so no variable can hide them and
# none of them is here.
_TARGET_RESERVED_NAMES = frozenset(
    {
        "__restrict__",
        "evaluate",
        "int32_t",
        "int64_t",
        "result_shape",
        "scorch_chunk",
        "scorch_native",
        "scorch_nthreads",
        "scorch_vector_set",
        "scorch_zero_dense",
        "size_t",
        "std",
    }
)


def _is_kernel_call_var(var: object) -> bool:
    """Whether ``var`` is the kernel's parameter. Its LLIR name is no identifier, because
    codegen spells it with one nothing else in the function uses (llir.KERNEL_CALL), and
    only it has its type."""

    return (
        type(var) is llir.Var
        and getattr(var, "name", None) == llir.KERNEL_CALL
        and getattr(var, "type", None) is llir.DataType.CONST_PTR_SCORCH_KERNEL_CALL
    )


def _safe_cpp_display_identifier(name: object) -> bool:
    """Whether a user-owned name stays outside C++ reserved namespaces.

    Target lowering derives more identifiers by adding underscore-prefixed
    suffixes and, for pointer views, a leading underscore.  Rejecting an
    underscore at either edge, as well as any embedded double underscore,
    prevents an otherwise innocent display name from manufacturing an
    implementation-reserved identifier.
    """

    return (
        type(name) is str
        and _CPP_IDENTIFIER.fullmatch(name) is not None
        and name not in _CPP_KEYWORDS
        and "__" not in name
        and not name.startswith("_")
        and not name.endswith("_")
    )


_DENSE = "dense"
_SPARSE = "sparse"
_MERGED = "merged"
_TILE_OUTER = "tile_outer"
_TILE_INNER = "tile_inner"
_PANEL_OUTER = "panel_outer"
_SPARSE_WINDOW = "sparse_window"


@dataclass(frozen=True)
class LoopIRTargetDefect:
    """One immutable target-lowering failure: stable code and message."""

    code: str
    message: str


class LoopIRTargetError(_PicklableError):
    """A verified LoopIR program is outside this target lowering's surface."""

    def __init__(self, defect: LoopIRTargetDefect) -> None:
        super().__init__(f"{defect.code}: {defect.message}")
        self.defect = defect


def _fail(code: str, message: str) -> NoReturn:
    raise LoopIRTargetError(LoopIRTargetDefect(code, message))


def _guarded_load_cursors(expr: Expr) -> Set[CursorId]:
    """The guard cursors of every guarded :class:`PositionLoad` an expression reads."""

    if type(expr) is PositionLoad:
        return set() if expr.guard is None else {expr.guard}
    if type(expr) is BinaryExpr:
        return _guarded_load_cursors(expr.lhs) | _guarded_load_cursors(expr.rhs)
    return set()


def _reads_guarded_load(expr: Expr) -> bool:
    """Whether a value expression reads a guarded :class:`PositionLoad`."""

    if type(expr) is PositionLoad:
        return expr.guard is not None
    if type(expr) is BinaryExpr:
        return _reads_guarded_load(expr.lhs) or _reads_guarded_load(expr.rhs)
    return False


def _registered_loopir_node_fields(node_type: type) -> Tuple[str, ...]:
    """Return one exact read-only schema entry or fail closed."""

    registries = _exact_loopir_schema_registries()
    node_types = cast(Mapping[int, type], registries.node_types)
    node_fields = cast(Mapping[int, Tuple[str, ...]], registries.node_fields)
    if node_types.get(id(node_type)) is not node_type:
        _fail(
            "unsupported_program_shape",
            "the target's LoopIR schema registry changed during lowering",
        )
    fields = node_fields.get(id(node_type))
    if (
        type(fields) is not tuple
        or not fields
        or any(type(field) is not str for field in fields)
        or len(set(fields)) != len(fields)
    ):
        _fail(
            "unsupported_program_shape",
            "the target's LoopIR schema registry changed during lowering",
        )
    return cast(Tuple[str, ...], fields)


def _exact_loopir_schema_registries() -> _LoopIRSchemaAuthority:
    """Return the exact canonical registry bundle or fail before lookup."""

    authority = _LOOPIR_SCHEMA_AUTHORITY
    if (
        type(authority) is not _LoopIRSchemaAuthority
        or tuple.__len__(authority) != 4
        or authority.node_types is not _LOOPIR_NODE_TYPE_BY_ID
        or authority.enum_types is not _LOOPIR_ENUM_TYPE_BY_ID
        or authority.identity_types is not _LOOPIR_IDENTITY_TYPE_BY_ID
        or authority.node_fields is not _LOOPIR_NODE_FIELDS_BY_ID
        or type(authority.node_types) is not MappingProxyType
        or type(authority.enum_types) is not MappingProxyType
        or type(authority.identity_types) is not MappingProxyType
        or type(authority.node_fields) is not MappingProxyType
    ):
        _fail(
            "unsupported_program_shape",
            "the target's LoopIR schema registry changed during lowering",
        )
    return authority


class _TargetSealAuthority(NamedTuple):
    """Tuple-immutable construction authority for one live target."""

    target_ref: ReferenceType[Any]
    target_type: Optional[type] = None
    program: Optional[LoopProgram] = None
    input_container: Optional[Tuple[SymbolId, ...]] = None
    input_values: Optional[Tuple[int, ...]] = None
    seal_token: Optional[object] = None
    graph_snapshot: Optional[Tuple[object, ...]] = None
    graph_owners: Optional[Tuple[object, ...]] = None
    target_snapshot: Optional[Tuple[object, ...]] = None
    target_owners: Optional[Tuple[object, ...]] = None


_TARGET_SEAL_AUTHORITIES: Dict[int, _TargetSealAuthority] = {}


def _is_exact_target_seal_authority(
    value: object,
) -> TypeGuard[_TargetSealAuthority]:
    """Whether an authority has the exact tuple type and complete arity."""

    return type(value) is _TargetSealAuthority and tuple.__len__(value) == 10


def _begin_target_input_authority(
    target: object,
    program: LoopProgram,
    inputs: Tuple[SymbolId, ...],
    values: Tuple[int, ...],
) -> object:
    """Bind immutable input authority before construction reads the graph."""

    target_id = id(target)
    existing = _TARGET_SEAL_AUTHORITIES.get(target_id)
    if existing is not None:
        if (
            _is_exact_target_seal_authority(existing)
            and type(existing.target_ref) is ReferenceType
            and existing.target_ref() is target
        ):
            _fail(
                "unsupported_program_shape",
                "the target's retained input authority is already bound and "
                "cannot be rebound",
            )
        _fail(
            "unsupported_program_shape",
            "the target seal registry contains a conflicting live identity",
        )

    def release_target(reference: ReferenceType[Any]) -> None:
        current = _TARGET_SEAL_AUTHORITIES.get(target_id)
        if (
            _is_exact_target_seal_authority(current)
            and type(current.target_ref) is ReferenceType
            and current.target_ref is reference
        ):
            _TARGET_SEAL_AUTHORITIES.pop(target_id, None)

    try:
        target_ref = weakref_ref(target, release_target)
    except TypeError:
        _fail(
            "unsupported_program_shape",
            "the target's retained program caches cannot be weakly owned",
        )
    seal_token = object()
    _TARGET_SEAL_AUTHORITIES[target_id] = _TargetSealAuthority(
        target_ref=target_ref,
        target_type=type(target),
        program=program,
        input_container=inputs,
        input_values=values,
        seal_token=seal_token,
    )
    return seal_token


def _target_input_authority(target: object) -> _TargetSealAuthority:
    """Return the construction-time input authority for one live target."""

    authority = _TARGET_SEAL_AUTHORITIES.get(id(target))
    if (
        not _is_exact_target_seal_authority(authority)
        or type(authority.target_ref) is not ReferenceType
        or authority.target_ref() is not target
        or authority.target_type is None
        or type(authority.program) is not LoopProgram
        or authority.input_container is None
        or authority.input_values is None
        or authority.seal_token is None
        or type(authority.input_container) is not tuple
        or type(authority.input_values) is not tuple
        or any(type(value) is not int for value in authority.input_values)
    ):
        _fail(
            "unsupported_program_shape",
            "the target's retained input authority is missing or incomplete",
        )
    return authority


def _target_seal_authority(target: object) -> _TargetSealAuthority:
    """Return the complete external authority for one exact live target."""

    authority = _target_input_authority(target)
    if (
        type(authority.graph_snapshot) is not tuple
        or type(authority.graph_owners) is not tuple
        or type(authority.target_snapshot) is not tuple
        or type(authority.target_owners) is not tuple
    ):
        _fail(
            "unsupported_program_shape",
            "the target's retained program authority is missing or incomplete",
        )
    return authority


class _Loop(NamedTuple):
    """One tuple-immutable loop of the family nest, outermost first."""

    kind: str
    index: object  # type: ignore[assignment]  # tuple.index is intentionally data
    dimension: DimensionId
    node: Any
    cursors: Tuple[SparseCursorDecl, ...]


class _TargetLowering:
    def __init__(
        self,
        program: LoopProgram,
        input_shapes: Mapping[SymbolId, Tuple[int, ...]],
        result_shape: Tuple[int, ...],
    ) -> None:
        self.program = program
        self._input_symbols, seal_token = self._snapshot_program_inputs(program)
        self.decls: Dict[SymbolId, TensorDecl] = {
            decl.symbol: decl for decl in program.tensors
        }
        self.result_symbol = program.outputs[0]
        self.result_decl = self.decls[self.result_symbol]
        self.result_is_dense = all(
            level.kind is LevelKind.DENSE for level in self.result_decl.levels
        )
        self.sparse_program = any(
            level.kind is not LevelKind.DENSE
            for decl in program.tensors
            for level in decl.levels
        )
        self.dimension_names: Dict[DimensionId, str] = {}
        self._access_ids: Dict[SymbolId, AccessId] = {}
        # Workspace-region state; populated by _collect_loop_nest when the
        # chain terminates at a region instead of a store leaf.
        self.region: Optional[WorkspaceRegion] = None
        self.region_start = 0
        self.producer_leaf: Optional[WorkspaceReduce] = None
        self.consumer_point: Optional[TileInnerFor] = None
        self._region_leaf: Optional[StoreReduce] = None
        # Sparse-panel state; populated by _validate_panel_shape when the
        # chain carries a coordinate-window pair.  The panel is completed
        # on the assembled function (marking, windowing, wrap) at exactly
        # the pipeline position the legacy schedule lowering uses, driven
        # by the emitted-object records below instead of name discovery.
        self.panel: Optional[PanelOuterFor] = None
        self.panel_position = -1
        self.window_position = -1
        self.panel_row_position = -1
        self._emitted_loop_headers: Dict[int, llir.ForLoop] = {}
        self._window_end_snapshot: Optional[llir.VarInit] = None
        # Staged-relayout state; populated by _collect_loop_nest and
        # _validate_relayout_shape when the chain carries a staging region.
        # The relayout is completed on the assembled function immediately
        # after the panel completion — exactly the legacy pipeline order —
        # consuming the panel completion's retained objects.
        self.relayout: Optional[RelayoutDecl] = None
        self.relayout_depth = -1
        self._staged_views: Dict[int, Load] = {}
        self._staged_access_snapshot: Optional[llir.ArrayAccess] = None
        # Heap result-tile state; populated by _collect_loop_nest and
        # _validate_result_tile_shape when the chain carries an accumulation
        # region.  The compact redirection, init/copy groups, storage, and
        # zero-fill removal are completed on the assembled function between
        # the panel and relayout completions — exactly the legacy
        # apply_schedule_to_llir order (panel, heap, relayout).
        self.result_tile: Optional[ResultTileDecl] = None
        self.result_tile_depth = -1
        self.result_tile_row_position = -1
        self._tiled_leaf: Optional[TiledReduce] = None
        self._tiled_view: Optional[StoreReduce] = None
        self._tiled_write_snapshot: Optional[llir.ArrayAccess] = None
        self._window_coord_snapshot: Optional[
            Tuple[llir.Comment, llir.VarInit, llir.BlankLine]
        ] = None
        self._panel_completion: Optional[
            Tuple[llir.ForLoop, llir.ForLoop, llir.ForLoop, llir.ForLoop]
        ] = None
        self._panel_parallel_snapshot: Optional[llir.ForLoop] = None
        # Abstract parallel-selection state; populated by
        # _validate_parallel_selection when the program carries the fact.
        # Direct and stack routes suppress the emission-time auto gate and
        # mark the selected loop on the assembled function — exactly the
        # legacy explicit-parallel order.  Panel (including relayout) and heap
        # completions own the corresponding mark; every route independently
        # checks the legacy marker state and then realizes the selection's
        # revalidated work fact.
        self.parallel = program.parallel
        self.parallel_position = -1
        self._parallel_signature: Optional[Tuple[object, ...]] = None
        self._validate_display_names()
        self._validate_layouts()
        self.shapes = self._validate_shapes(input_shapes, result_shape)
        self.loops = self._collect_loop_nest()
        self._validate_loop_variable_names()
        self.loop_positions: Dict[object, int] = {
            loop.index: position for position, loop in enumerate(self.loops)
        }
        self.leaf = self._collect_leaf()
        self._validate_panel_shape()
        self._validate_relayout_shape()
        self._validate_result_tile_shape()
        self._validate_parallel_selection()
        self.cursor_loops: Dict[CursorId, int] = {}
        for position, loop in enumerate(self.loops):
            for cursor in loop.cursors:
                self.cursor_loops[cursor.cursor] = position
        self._bound_position_snapshot = MappingProxyType(
            self._validated_bound_position_bindings()
        )
        self._position_load_signatures: Dict[
            int, Tuple[int, Tuple[Tuple[int, int], ...], int]
        ] = {}
        self.loads, self.cursor_values = self._collect_accesses()
        self._value_expression_snapshot = self._validated_value_expression_signature(
            self._access_value_expression()
        )
        self._target_owner_snapshot = self._validated_target_owner_signature()
        self.level_drivers = self._compute_level_drivers()
        self._validate_access_orders()
        self._reserve_merge_names()
        self._reserve_tile_names()
        self._reserve_workspace_names()
        self._reserve_panel_names()
        self._seal_target_state(seal_token)

    # -- boundary validation -------------------------------------------------

    def _snapshot_program_inputs(
        self, program: LoopProgram
    ) -> Tuple[Tuple[SymbolId, ...], object]:
        """Own the exact declared-input sequence used throughout lowering.

        A verified ``LoopProgram`` is frozen only by convention: adversarial
        callers can still replace a field through ``object.__setattr__`` and
        a tuple subclass can execute arbitrary code from membership or
        iteration.  Snapshot exact identities once, then ensure the program
        still exposes that same tuple at every post-construction expression
        boundary.  Target code never consults a caller-controlled container.
        """

        self._target_type_snapshot = type(self)
        self._program_container = program
        if type(program) is not LoopProgram:
            _fail(
                "unsupported_program_shape",
                "the target must retain an exact LoopProgram",
            )
        state = object.__getattribute__(program, "__dict__")
        fields = _registered_loopir_node_fields(LoopProgram)
        state_keys = tuple(state) if type(state) is dict else ()
        if (
            type(state) is not dict
            or len(state_keys) != len(fields)
            or any(type(key) is not str for key in state_keys)
            or any(field not in state for field in fields)
        ):
            _fail(
                "unsupported_program_shape",
                "the program must retain exact stored input declarations",
            )
        inputs = state["inputs"]
        if type(inputs) is not tuple:
            _fail(
                "unsupported_program_shape",
                "the program input declarations must be an owned tuple",
            )
        values = tuple(_stored_identity_value(symbol, SymbolId) for symbol in inputs)
        if any(value is None for value in values) or len(set(values)) != len(values):
            _fail(
                "unsupported_program_shape",
                "the program inputs must be unique exact symbol identities",
            )
        self._program_inputs_container = inputs
        self._program_input_values = cast(Tuple[int, ...], values)
        seal_token = _begin_target_input_authority(
            self,
            program,
            inputs,
            self._program_input_values,
        )
        return inputs, seal_token

    def _validated_program_graph_signature(
        self,
        program: object,
        *,
        owners: Optional[List[object]] = None,
    ) -> Tuple[object, ...]:
        """Own the complete verified LoopIR artifact by identity and state.

        The target retains loop, region, declaration, and leaf objects while it
        builds legacy-shaped LLIR. Frozen dataclasses are only a conventional
        boundary in Python: ``object.__setattr__`` can replace an ancestor body
        with a fresh, verifier-valid subtree and leave every retained object
        unchanged. This stored-state walk starts at the current program root,
        validates every exact node/container edge, and records one shallow
        immutable authority record for every mutable node, identity, and enum.
        Exact tuples need no record of their own: their owning node record binds
        the tuple by identity, and their elements cannot subsequently change.
        The resulting authority supports a non-recursive pre-emission check
        while retaining the same cycle and foreign-value boundary.
        """

        active: Set[int] = set()
        seen: Set[int] = set()
        records: List[Tuple[object, ...]] = []

        registries = _exact_loopir_schema_registries()
        node_types = cast(Mapping[int, type], registries.node_types)
        enum_types = cast(Mapping[int, type], registries.enum_types)
        identity_types = cast(Mapping[int, type], registries.identity_types)

        def fail(message: str) -> NoReturn:
            _fail("unsupported_program_shape", message)

        def visit(value: object, depth: int) -> None:
            if depth > 256:
                fail("the target program graph exceeds the ownership depth bound")
            if value is None:
                return
            if type(value) is bool:
                return
            if type(value) is int:
                return
            if type(value) is float:
                return
            if type(value) is str:
                return
            value_type = type(value)
            object_id = id(value)
            if object_id in active:
                fail("the target program graph contains a cycle")
            if object_id in seen:
                return
            identity_type = identity_types.get(id(value_type))
            if identity_type is value_type:
                try:
                    state = object.__getattribute__(value, "__dict__")
                except Exception:
                    fail("the target program graph contains a malformed identity")
                keys = tuple(state) if type(state) is dict else ()
                if (
                    type(state) is not dict
                    or len(keys) != 1
                    or type(keys[0]) is not str
                    or keys[0] != "value"
                    or type(state["value"]) is not int
                ):
                    fail("the target program graph contains a malformed identity")
                if owners is not None:
                    owners.append(value)
                seen.add(object_id)
                records.append(
                    (
                        "identity",
                        value,
                        value_type,
                        state["value"],
                    )
                )
                return
            enum_type = enum_types.get(id(value_type))
            if enum_type is value_type:
                try:
                    name = object.__getattribute__(value, "_name_")
                except Exception:
                    fail("the target program graph contains a malformed enum value")
                if type(name) is not str:
                    fail("the target program graph contains a malformed enum value")
                if owners is not None:
                    owners.append(value)
                seen.add(object_id)
                records.append(("enum", value, enum_type, name))
                return

            if type(value) is tuple:
                if owners is not None:
                    owners.append(value)
                active.add(object_id)
                seen.add(object_id)
                try:
                    for item in value:
                        visit(item, depth + 1)
                    return
                finally:
                    active.discard(object_id)

            node_type = node_types.get(id(value_type))
            if node_type is not value_type:
                fail("the target program graph contains an unsupported stored value")
            try:
                state = object.__getattribute__(value, "__dict__")
            except Exception:
                fail("the target program graph contains malformed node state")
            fields = _registered_loopir_node_fields(value_type)
            state_keys = tuple(state) if type(state) is dict else ()
            if (
                type(state) is not dict
                or len(state_keys) != len(fields)
                or any(type(key) is not str for key in state_keys)
                or any(field not in state for field in fields)
            ):
                fail("the target program graph contains malformed node state")

            if owners is not None:
                owners.append(value)
            active.add(object_id)
            seen.add(object_id)
            try:
                records.append(
                    (
                        "state",
                        value,
                        node_type,
                        fields,
                        tuple(state[key] for key in fields),
                    )
                )
                for key in fields:
                    visit(state[key], depth + 1)
                return
            finally:
                active.discard(object_id)

        if type(program) is not LoopProgram:
            fail("the target program graph must remain an exact LoopProgram")
        visit(program, 0)
        if (
            not records
            or records[0][0] != "state"
            or records[0][1] is not program
            or records[0][2] is not LoopProgram
        ):
            fail("the target program graph must remain an exact LoopProgram")
        return tuple(records)

    def _require_program_graph_snapshot_unchanged(
        self,
        program: object,
        snapshot: object,
    ) -> None:
        """Check constructor-owned graph records without rebuilding the graph.

        ``snapshot`` comes only from the private frozen seal authority.  Its
        record shapes, types, and field schemas were validated while the
        snapshot was built; the hot path therefore validates live objects
        against those sealed facts instead of revalidating the authority.
        """

        def fail(message: str) -> NoReturn:
            _fail("unsupported_program_shape", message)

        def changed() -> NoReturn:
            # Preserve the recursive authority's specific cycle, depth,
            # foreign-value, and malformed-state diagnostics on the cold
            # path. A structurally valid but different graph receives the
            # established generic retained-graph diagnostic.
            _TargetLowering._validated_program_graph_signature(self, program)
            fail(
                "the program graph, including a target owning statement, "
                "changed after target construction"
            )

        if type(program) is not LoopProgram or type(snapshot) is not tuple:
            fail("the target program graph must remain an exact LoopProgram")
        _exact_loopir_schema_registries()
        if not snapshot:
            fail("the target program graph must remain an exact LoopProgram")
        first = snapshot[0]
        if (
            type(first) is not tuple
            or len(first) != 5
            or type(first[0]) is not str
            or first[0] != "state"
            or first[1] is not program
            or first[2] is not LoopProgram
        ):
            fail("the target program graph must remain an exact LoopProgram")

        for record in snapshot:
            kind = record[0]
            if kind == "identity":
                value, expected_type, expected_value = record[1:]
                if type(value) is not expected_type:
                    changed()
                try:
                    state = object.__getattribute__(value, "__dict__")
                except Exception:
                    changed()
                keys = tuple(state) if type(state) is dict else ()
                if (
                    type(state) is not dict
                    or any(type(key) is not str for key in keys)
                    or keys != ("value",)
                    or type(state["value"]) is not int
                    or state["value"] != expected_value
                ):
                    changed()
                continue
            if kind == "enum":
                value, expected_type, expected_name = record[1:]
                if type(value) is not expected_type:
                    changed()
                try:
                    current_name = object.__getattribute__(value, "_name_")
                except Exception:
                    changed()
                if type(current_name) is not str or current_name != expected_name:
                    changed()
                continue
            value, expected_type, fields, expected_values = record[1:]
            if type(value) is not expected_type:
                changed()
            try:
                state = object.__getattribute__(value, "__dict__")
            except Exception:
                changed()
            state_keys = tuple(state) if type(state) is dict else ()
            if (
                type(state) is not dict
                or len(state_keys) != len(fields)
                or any(type(key) is not str for key in state_keys)
                or any(field not in state for field in fields)
            ):
                changed()
            for field, expected in zip(fields, expected_values):
                current = state[field]
                expected_type_of_value = type(expected)
                if expected is None:
                    matches = current is None
                elif expected_type_of_value is bool:
                    matches = type(current) is bool and current == expected
                elif expected_type_of_value is int:
                    matches = type(current) is int and current == expected
                elif expected_type_of_value is float:
                    matches = (
                        type(current) is float
                        and cast(float, current).hex() == cast(float, expected).hex()
                    )
                elif expected_type_of_value is str:
                    matches = type(current) is str and current == expected
                else:
                    matches = current is expected
                if not matches:
                    changed()

    def _validated_target_state_signature(  # noqa: C901
        self,
        *,
        owners: Optional[List[object]] = None,
    ) -> Tuple[object, ...]:
        """Bind every pre-emission cache that interprets the program graph.

        The program graph can remain pristine while a caller rewrites a
        retained target cache such as ``loops`` or ``result_decl``. Because
        lowering consumes those caches, bind the complete constructor-final
        target state before emission. Program nodes are state-checked by the
        graph signature; this signature binds the target's exact references,
        containers, derived maps, and synthetic views.
        """

        def fail() -> NoReturn:
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches contain malformed state",
            )

        state = object.__getattribute__(self, "__dict__")
        if type(state) is not dict or any(type(key) is not str for key in state):
            fail()
        registries = _exact_loopir_schema_registries()
        node_types = cast(Mapping[int, type], registries.node_types)
        enum_types = cast(Mapping[int, type], registries.enum_types)
        identity_types = cast(Mapping[int, type], registries.identity_types)
        graph_owners = state.get("_program_graph_owners")
        graph_owned_ids = state.get("_program_graph_owner_ids")
        if type(graph_owners) is not tuple or type(graph_owned_ids) is not frozenset:
            fail()
        if any(type(value) is not int for value in graph_owned_ids):
            fail()
        active: Set[int] = set()
        seen: Set[int] = set()
        signature: List[object] = []

        def retain(value: object) -> None:
            if owners is not None:
                owners.append(value)

        def visit(value: object, depth: int) -> None:
            if depth > 512:
                fail()
            value_type = type(value)
            if value is None:
                signature.append("none")
                return
            if value_type is bool:
                signature.extend(("bool", value))
                return
            if value_type is int:
                signature.extend(("int", value))
                return
            if value_type is float:
                signature.extend(("float", cast(float, value).hex()))
                return
            if value_type is str:
                signature.extend(("str", value))
                return
            object_id = id(value)
            if object_id in active:
                fail()
            if object_id in seen:
                signature.extend(("reference", object_id))
                return
            if value_type is torch.dtype:
                retain(value)
                seen.add(object_id)
                signature.extend(("torch_dtype", id(value), str(value)))
                return
            identity_type = identity_types.get(id(value_type))
            if identity_type is value_type:
                primitive = _stored_identity_value(value, value_type)
                if primitive is None:
                    fail()
                retain(value)
                seen.add(object_id)
                signature.extend(("identity", id(value_type), id(value), primitive))
                return
            enum_type = enum_types.get(id(value_type))
            if enum_type is value_type:
                retain(value)
                name = object.__getattribute__(value, "_name_")
                if type(name) is not str:
                    fail()
                seen.add(object_id)
                signature.extend(("enum", id(value_type), id(value), name))
                return
            node_type = node_types.get(id(value_type))
            if node_type is value_type and id(value) in graph_owned_ids:
                retain(value)
                seen.add(object_id)
                signature.extend(("program_node", id(value_type), id(value)))
                return
            if node_type is value_type:
                node_state = object.__getattribute__(value, "__dict__")
                fields = _registered_loopir_node_fields(value_type)
                node_state_keys = tuple(node_state) if type(node_state) is dict else ()
                if (
                    type(node_state) is not dict
                    or len(node_state_keys) != len(fields)
                    or any(type(key) is not str for key in node_state_keys)
                    or any(field not in node_state for field in fields)
                ):
                    fail()
                retain(value)
                active.add(object_id)
                seen.add(object_id)
                try:
                    signature.extend(
                        (
                            "synthetic_node",
                            id(value_type),
                            object_id,
                            fields,
                        )
                    )
                    for key in fields:
                        visit(node_state[key], depth + 1)
                    return
                finally:
                    active.discard(object_id)
            if value_type is _Loop:
                retain(value)
                active.add(object_id)
                seen.add(object_id)
                try:
                    signature.extend(("loop_cache", object_id))
                    for item in cast(_Loop, value):
                        visit(item, depth + 1)
                    return
                finally:
                    active.discard(object_id)
            if value_type is tuple or value_type is list:
                sequence = cast(Any, value)
                retain(value)
                active.add(object_id)
                seen.add(object_id)
                try:
                    signature.extend(
                        (
                            "tuple" if value_type is tuple else "list",
                            object_id,
                            len(sequence),
                        )
                    )
                    for item in sequence:
                        visit(item, depth + 1)
                    return
                finally:
                    active.discard(object_id)
            if value_type is dict:
                mapping = cast(Dict[object, object], value)
                retain(value)
                active.add(object_id)
                seen.add(object_id)
                try:
                    signature.extend(("dict", object_id, len(mapping)))
                    for mapping_key, item in mapping.items():
                        visit(mapping_key, depth + 1)
                        visit(item, depth + 1)
                    return
                finally:
                    active.discard(object_id)
            fail()

        target_type = type(self)
        retain(target_type)
        signature.extend(("target_type", id(target_type)))
        excluded = {
            "_target_state_owners",
            "_target_state_snapshot",
            "_target_type_snapshot",
        }
        target_fields = tuple(key for key in sorted(state) if key not in excluded)
        signature.extend(("target_fields", target_fields))
        for key in target_fields:
            value = state[key]
            if key in _MAPPING_WITNESS_FIELDS:
                if type(value) is not MappingProxyType:
                    fail()
                retain(value)
                signature.extend(("opaque_mapping_witness", id(value)))
            elif key in _TUPLE_WITNESS_FIELDS:
                if type(value) is not tuple:
                    fail()
                retain(value)
                signature.extend(("opaque_tuple_witness", id(value)))
            elif key in _OPAQUE_MAPPING_CACHE_FIELDS:
                if type(value) is not MappingProxyType:
                    fail()
                retain(value)
                signature.extend(("opaque_mapping_cache", id(value)))
            elif key in _OPAQUE_TUPLE_CACHE_FIELDS:
                if type(value) is not tuple:
                    fail()
                retain(value)
                signature.extend(("opaque_tuple_cache", id(value)))
            elif key in {"_program_graph_owners", "_program_graph_snapshot"}:
                if type(value) is not tuple:
                    fail()
                retain(value)
                signature.extend(("opaque_tuple", id(value), len(value)))
            elif key == "_program_graph_owner_ids":
                if type(value) is not frozenset:
                    fail()
                retain(value)
                signature.extend(("opaque_frozenset", id(value), len(value)))
            else:
                visit(value, 0)
        return tuple(signature)

    def _seal_target_state(self, seal_token: object = None) -> None:
        """Own constructor-final target caches until raw emission begins."""

        target_id = id(self)
        existing = _target_input_authority(self)
        if (
            existing.graph_snapshot is not None
            or existing.graph_owners is not None
            or existing.target_snapshot is not None
            or existing.target_owners is not None
        ):
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches are already sealed and "
                "cannot be rebound",
            )
        if seal_token is not existing.seal_token:
            _fail(
                "unsupported_program_shape",
                "the target lacks its construction-time sealing authority",
            )
        if (
            existing.target_type is not type(self)
            or existing.program is not self._program_container
            or existing.input_container is not self._program_inputs_container
            or existing.input_values is not self._program_input_values
        ):
            _fail(
                "unsupported_program_shape",
                "the target's retained input authority changed during target "
                "construction",
            )
        _TargetLowering._require_program_inputs_unchanged(self, existing)
        target_ref = existing.target_ref

        state = object.__getattribute__(self, "__dict__")
        if type(state) is not dict or any(type(key) is not str for key in state):
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches contain malformed state",
            )
        authority_fields = {
            "_program_graph_snapshot",
            "_program_graph_owners",
            "_program_graph_owner_ids",
            "_target_state_snapshot",
            "_target_state_owners",
        }
        if any(field in state for field in authority_fields):
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches are already sealed and "
                "cannot be rebound",
            )
        if type(state.get("_reserve_generated_name")) is not FunctionType:
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches contain malformed state",
            )
        object.__delattr__(self, "_reserve_generated_name")
        self._target_type_snapshot = type(self)
        # The narrow integrity witnesses duplicate facts in the complete graph
        # signature.  Freeze their mutable mappings once, then bind every
        # witness opaquely by exact identity in the target-state signature.
        # Successful emission can therefore consult ``get`` / mapping equality
        # without exposing a caller-controlled object, while the target guard
        # avoids recursively walking the same value/position trees again.
        present_witness_fields = _IMMUTABLE_WITNESS_FIELDS.intersection(state)
        if (
            present_witness_fields
            and present_witness_fields != _IMMUTABLE_WITNESS_FIELDS
        ):
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches contain malformed state",
            )
        for field in _MAPPING_WITNESS_FIELDS:
            if field not in present_witness_fields:
                continue
            witness = state.get(field)
            if type(witness) is dict:
                object.__setattr__(self, field, MappingProxyType(dict(witness)))
            elif type(witness) is not MappingProxyType:
                _fail(
                    "unsupported_program_shape",
                    "the target's retained program caches contain malformed state",
                )
        if any(
            type(state.get(field)) is not tuple
            for field in _TUPLE_WITNESS_FIELDS
            if field in present_witness_fields
        ):
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches contain malformed state",
            )
        for field in _OPAQUE_MAPPING_CACHE_FIELDS:
            if field not in state:
                continue
            cache = state[field]
            if type(cache) is not dict:
                _fail(
                    "unsupported_program_shape",
                    "the target's retained program caches contain malformed state",
                )
            object.__setattr__(self, field, MappingProxyType(dict(cache)))
        for field in _OPAQUE_TUPLE_CACHE_FIELDS:
            if field not in state:
                continue
            cache = state[field]
            if type(cache) is list:
                object.__setattr__(self, field, tuple(cache))
            elif type(cache) is not tuple:
                _fail(
                    "unsupported_program_shape",
                    "the target's retained program caches contain malformed state",
                )
        graph_owners: List[object] = []
        self._program_graph_snapshot = self._validated_program_graph_signature(
            self._program_container,
            owners=graph_owners,
        )
        # ``id`` values are meaningful only while their objects remain alive.
        # Keep the full graph strongly owned so a replacement cannot recycle
        # an address into either the graph or target-cache signature.
        self._program_graph_owners = tuple(graph_owners)
        self._program_graph_owner_ids = frozenset(id(value) for value in graph_owners)
        owners: List[object] = []
        self._target_state_snapshot = self._validated_target_state_signature(
            owners=owners
        )
        self._target_state_owners = tuple(owners)
        current_authority = _TARGET_SEAL_AUTHORITIES.get(target_id)
        if current_authority is not existing:
            _fail(
                "unsupported_program_shape",
                "the target seal registry changed during target construction",
            )
        _TARGET_SEAL_AUTHORITIES[target_id] = _TargetSealAuthority(
            target_ref=target_ref,
            target_type=type(self),
            program=self._program_container,
            input_container=self._program_inputs_container,
            input_values=self._program_input_values,
            seal_token=existing.seal_token,
            graph_snapshot=self._program_graph_snapshot,
            graph_owners=self._program_graph_owners,
            target_snapshot=self._target_state_snapshot,
            target_owners=self._target_state_owners,
        )

    def _require_exact_target_type(
        self,
        authority: Optional[_TargetSealAuthority] = None,
    ) -> Dict[str, object]:
        """Return exact stored target state without invoking subclass hooks."""

        state = object.__getattribute__(self, "__dict__")
        if authority is None:
            authority = _target_seal_authority(self)
        if type(state) is not dict or any(type(key) is not str for key in state):
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches changed after target "
                "construction",
            )
        if (
            type(self) is not authority.target_type
            or state.get("_target_type_snapshot") is not authority.target_type
            or state.get("_program_graph_snapshot") is not authority.graph_snapshot
            or state.get("_program_graph_owners") is not authority.graph_owners
            or state.get("_target_state_snapshot") is not authority.target_snapshot
            or state.get("_target_state_owners") is not authority.target_owners
        ):
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches changed after target "
                "construction",
            )
        return cast(Dict[str, object], state)

    def _require_program_inputs_unchanged(
        self,
        authority: Optional[_TargetSealAuthority] = None,
    ) -> None:
        """Fail closed if the retained input sequence changed after binding."""

        target_state = object.__getattribute__(self, "__dict__")
        if authority is None:
            authority = _target_input_authority(self)
        if type(target_state) is not dict or any(
            type(key) is not str for key in target_state
        ):
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches changed after target "
                "construction",
            )
        if (
            type(self) is not authority.target_type
            or target_state.get("_target_type_snapshot") is not authority.target_type
        ):
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches changed after target "
                "construction",
            )
        bound_program = target_state.get("_program_container")
        if (
            type(target_state) is not dict
            or type(bound_program) is not LoopProgram
            or bound_program is not authority.program
            or target_state.get("program") is not authority.program
        ):
            _fail(
                "unsupported_program_shape",
                "the target program reference changed after target construction",
            )
        state = object.__getattribute__(bound_program, "__dict__")
        if type(state) is not dict or any(type(key) is not str for key in state):
            _fail(
                "unsupported_program_shape",
                "the program input declarations changed after target construction",
            )
        current = state.get("inputs")
        if (
            type(current) is not tuple
            or current is not authority.input_container
            or target_state.get("_program_inputs_container")
            is not authority.input_container
        ):
            _fail(
                "unsupported_program_shape",
                "the program input declarations changed after target construction",
            )
        values = tuple(_stored_identity_value(symbol, SymbolId) for symbol in current)
        if (
            values != authority.input_values
            or target_state.get("_program_input_values") is not authority.input_values
        ):
            _fail(
                "unsupported_program_shape",
                "a program input identity changed after target construction",
            )

    def _require_target_state_unchanged(
        self,
        authority: Optional[_TargetSealAuthority] = None,
        target_state: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """Return exact target state after validating every retained cache."""

        if authority is None:
            authority = _target_seal_authority(self)
        if target_state is None:
            target_state = _TargetLowering._require_exact_target_type(self, authority)
        try:
            current_target_state = _TargetLowering._validated_target_state_signature(
                self
            )
        except LoopIRTargetError:
            # A malformed cache must not hide a simultaneous input mutation's
            # established, narrower diagnostic.
            _TargetLowering._require_program_inputs_unchanged(self, authority)
            raise
        if current_target_state != authority.target_snapshot:
            # Input authority is subsumed by the complete graph/cache
            # snapshots on the unchanged path. Replay it only on a cache
            # mismatch so its narrower diagnostics retain precedence.
            _TargetLowering._require_program_inputs_unchanged(self, authority)
            _fail(
                "unsupported_program_shape",
                "the target's retained program caches changed after target "
                "construction",
            )
        return target_state

    def _require_program_graph_unchanged(
        self, *, target_state_checked: bool = False
    ) -> None:
        """Fail closed if any retained program state changed after binding."""

        authority = _target_seal_authority(self)
        target_state = _TargetLowering._require_exact_target_type(self, authority)
        if not target_state_checked:
            _TargetLowering._require_target_state_unchanged(
                self,
                authority,
                target_state,
            )
        bound_program = authority.program
        if (
            type(bound_program) is not LoopProgram
            or target_state.get("_program_container") is not bound_program
            or target_state.get("program") is not bound_program
        ):
            _fail(
                "unsupported_program_shape",
                "the target program reference changed after target construction",
            )
        try:
            _TargetLowering._require_program_graph_snapshot_unchanged(
                self,
                bound_program,
                authority.graph_snapshot,
            )
        except LoopIRTargetError:
            _TargetLowering._require_program_inputs_unchanged(self, authority)
            raise

    def _validate_display_names(self) -> None:
        display_names: Dict[str, str] = {}
        for dimension_decl in self.program.dimensions:
            if not _safe_cpp_display_identifier(dimension_decl.name):
                _fail(
                    "invalid_display_name",
                    f"dimension name {dimension_decl.name!r} is not a safe "
                    "ASCII C++ identifier",
                )
            if dimension_decl.name in display_names:
                _fail(
                    "duplicate_display_name",
                    f"display name {dimension_decl.name!r} is used more " "than once",
                )
            display_names[dimension_decl.name] = "dimension"
            self.dimension_names[dimension_decl.dimension] = dimension_decl.name
        for decl in self.program.tensors:
            if not _safe_cpp_display_identifier(decl.name):
                _fail(
                    "invalid_display_name",
                    f"tensor name {decl.name!r} is not a safe ASCII C++ identifier",
                )
            if decl.name in display_names:
                _fail(
                    "duplicate_display_name",
                    f"display name {decl.name!r} is used more " "than once",
                )
            display_names[decl.name] = "tensor"

        generated: Dict[str, str] = {
            name: "the target runtime" for name in _TARGET_RESERVED_NAMES
        }

        def reserve(name: str, owner: str) -> None:
            known = generated.get(name)
            if known is not None:
                _fail(
                    "generated_name_collision",
                    f"generated C++ identifier {name!r} for {owner} conflicts "
                    f"with {known}",
                )
            generated[name] = owner

        self._reserve_generated_name = reserve

        for dimension_decl in self.program.dimensions:
            reserve(
                dimension_decl.name,
                f"dimension {dimension_decl.name!r}",
            )
        for symbol in self._input_symbols:
            decl = self.decls[symbol]
            owner = f"input tensor {decl.name!r}"
            for name in (
                decl.name,
                f"{decl.name}_shape",
                f"{decl.name}_val",
                f"_{decl.name}_val_ptr",
            ):
                reserve(name, owner)
            for level, level_decl in enumerate(decl.levels):
                reserve(f"{decl.name}{level}_size", owner)
                reserve(f"p{decl.name}{level}", owner)
                if level_decl.kind is LevelKind.COMPRESSED:
                    reserve(f"{decl.name}{level}_pos", owner)
                    reserve(f"{decl.name}{level}_pos_length", owner)
                    reserve(f"{decl.name}{level}_crd", owner)
                    reserve(f"{decl.name}{level}_crd_length", owner)
                    reserve(f"p{decl.name}{level}_end", owner)
                if level_decl.kind is LevelKind.COORDINATE:
                    reserve(f"{decl.name}{level}_crd", owner)
                    reserve(f"{decl.name}{level}_crd_length", owner)
                    reserve(f"p{decl.name}{level}_end", owner)

        output = self.result_decl
        output_owner = f"output tensor {output.name!r}"
        for name in (
            output.name,
            f"{output.name}_capacity",
            f"{output.name}_values",
            f"{output.name}_values_array",
        ):
            reserve(name, output_owner)
        for level, level_decl in enumerate(output.levels):
            reserve(f"{output.name}{level}_size", output_owner)
            reserve(f"p{output.name}{level}", output_owner)
            if level_decl.kind is LevelKind.COMPRESSED:
                reserve(f"{output.name}{level}_pos", output_owner)
                reserve(f"{output.name}{level}_crd", output_owner)
                reserve(f"{output.name}{level}_pos_index", output_owner)
                reserve(f"{output.name}{level}_pos_array", output_owner)
                reserve(f"{output.name}{level}_crd_array", output_owner)

    def _reserve_merge_names(self) -> None:
        """Reserve the per-cursor coordinate temporaries merges generate."""

        for loop in self.loops:
            if loop.kind is not _MERGED:
                continue
            dimension_name = self.dimension_names[loop.dimension]
            for cursor in loop.cursors:
                tensor_name = self.decls[cursor.tensor].name
                self._reserve_generated_name(
                    merged_coordinate_name(dimension_name, tensor_name),
                    f"merged coordinate of input tensor {tensor_name!r}",
                )

    def _reserve_tile_names(self) -> None:
        """Reserve the derived loop and width names affine splits generate."""

        for loop in self.loops:
            if loop.kind is not _TILE_OUTER:
                continue
            name = self.dimension_names[loop.dimension]
            owner = f"affine split of dimension {name!r}"
            for generated in (f"{name}_out", f"{name}_in", f"kTile_{name}"):
                self._reserve_generated_name(generated, owner)

    def _reserve_workspace_names(self) -> None:
        """Reserve the workspace's emitted C++ identifier."""

        if self.region is None:
            return
        name = self.region.workspace.name
        if not _safe_cpp_display_identifier(name):
            _fail(
                "invalid_display_name",
                f"workspace name {name!r} is not a safe ASCII C++ identifier",
            )
        self._reserve_generated_name(name, f"workspace {name!r}")

    def _validate_layouts(self) -> None:
        if len(self.program.outputs) != 1:
            _fail(
                "unsupported_program_shape",
                "this target lowering supports exactly one output tensor",
            )
        for decl in self.program.tensors:
            # verify_program already rejected SINGLETON level kinds, a
            # coordinate level beside a level of another kind, non-CSR
            # sparse outputs, and non-permutation level modes, so only the
            # admitted storage-permutation scope needs a target-boundary
            # check: all-dense tensors may permute, while compressed or
            # coordinate structure may not.
            modes = tuple(level.mode for level in decl.levels)
            if modes == tuple(range(len(decl.levels))):
                continue
            if any(level.kind is not LevelKind.DENSE for level in decl.levels):
                _fail(
                    "unsupported_mode_order",
                    f"tensor {decl.name!r} permutes compressed structure, "
                    "which the migrated families do not cover",
                )
        # An input may carry any number of compressed levels.  Each one is
        # descended by its own single-cursor loop whose parent is the position
        # of the same tensor one level up -- the dominance rule
        # ``verify_program`` enforces -- so a compressed level under a
        # compressed level reads ``pos[parent]`` exactly as one under a dense
        # level does, and the leaf owns the value read.  A merged loop cannot
        # anchor such a descent here: ``_collect_loop_nest`` admits a merge
        # only as the innermost loop, so no compressed child sits below one.

    def _validate_shapes(
        self,
        input_shapes: Mapping[SymbolId, Tuple[int, ...]],
        result_shape: Tuple[int, ...],
    ) -> Dict[SymbolId, Tuple[int, ...]]:
        try:
            input_keys = set(input_shapes)
        except Exception as error:
            raise LoopIRTargetError(
                LoopIRTargetDefect(
                    "invalid_shape_binding",
                    "input shapes could not be snapshotted",
                )
            ) from error
        if input_keys != set(self._input_symbols):
            _fail(
                "invalid_shape_binding",
                "input shapes must cover exactly the declared inputs",
            )
        shapes: Dict[SymbolId, Tuple[int, ...]] = {}
        for symbol in self._input_symbols:
            decl = self.decls[symbol]
            try:
                shape = input_shapes[symbol]
            except Exception as error:
                raise LoopIRTargetError(
                    LoopIRTargetDefect(
                        "invalid_shape_binding",
                        "input shapes could not be snapshotted",
                    )
                ) from error
            if (
                type(shape) is not tuple
                or len(shape) != len(decl.levels)
                or any(type(extent) is not int or extent < 0 for extent in shape)
            ):
                _fail(
                    "invalid_shape_binding",
                    f"input {decl.name!r} needs a rank-{len(decl.levels)} "
                    "shape of nonnegative ints",
                )
            shapes[symbol] = shape
        if (
            type(result_shape) is not tuple
            or len(result_shape) != len(self.result_decl.levels)
            or any(type(extent) is not int or extent < 0 for extent in result_shape)
        ):
            _fail(
                "invalid_shape_binding",
                f"result {self.result_decl.name!r} needs a rank-"
                f"{len(self.result_decl.levels)} shape of nonnegative ints",
            )
        shapes[self.result_symbol] = result_shape

        extents: Dict[DimensionId, Tuple[int, str, int]] = {}
        for decl in self.program.tensors:
            shape = shapes[decl.symbol]
            # Runtime shapes are physical level extents, so each level binds
            # the dimension of the logical mode it stores.  Identity layouts
            # keep the exact historical binding and messages.
            for level, level_decl in enumerate(decl.levels):
                dimension = decl.dimensions[level_decl.mode]
                known = extents.get(dimension)
                if known is None:
                    extents[dimension] = (shape[level], decl.name, level)
                elif known[0] != shape[level]:
                    _fail(
                        "einsum_index_extent_mismatch",
                        f"dimension "
                        f"{self.dimension_names[dimension]!r}: "
                        f"{known[1]}[{known[2]}] is {known[0]} but "
                        f"{decl.name}[{level}] is {shape[level]}",
                    )
        return shapes

    def _level_dimension(self, symbol: SymbolId, level: int) -> DimensionId:
        decl = self.decls[symbol]
        return decl.dimensions[decl.levels[level].mode]

    def _collect_loop_nest(self) -> List[_Loop]:
        loops: List[_Loop] = []
        body: Stmt = self.program.body
        while True:
            if type(body) is not Block or len(body.statements) != 1:
                _fail(
                    "unsupported_program_shape",
                    "this target lowering expects a single-statement loop "
                    "nest over one store leaf",
                )
            only = body.statements[0]
            if type(only) is DenseFor:
                loops.append(_Loop(_DENSE, only.index, only.dimension, only, ()))
                body = only.body
                continue
            if type(only) is TileOuterFor:
                # The origin loop binds no readable coordinate, so its
                # position key is a sentinel that can never collide with a
                # logical IndexId; the logical index stays reachable through
                # the node for bound resolution and the parallel gate.
                loops.append(
                    _Loop(
                        _TILE_OUTER,
                        ("tile_outer", only.tile),
                        only.dimension,
                        only,
                        (),
                    )
                )
                body = only.body
                continue
            if type(only) is TileInnerFor:
                loops.append(_Loop(_TILE_INNER, only.index, only.dimension, only, ()))
                body = only.body
                continue
            if type(only) is PanelOuterFor:
                # Like the affine origin, the panel origin binds no readable
                # coordinate; its position key is a sentinel and the node
                # keeps the logical index and bound reachable.
                loops.append(
                    _Loop(
                        _PANEL_OUTER,
                        ("panel_outer", only.tile),
                        only.dimension,
                        only,
                        (),
                    )
                )
                body = only.body
                continue
            if type(only) is SparseWindowFor:
                cursor = only.cursor
                loops.append(
                    _Loop(
                        _SPARSE_WINDOW,
                        only.coord_index,
                        self._level_dimension(cursor.tensor, cursor.level),
                        only,
                        (cursor,),
                    )
                )
                body = only.body
                continue
            if type(only) is SparseFor:
                cursor = only.cursor
                loops.append(
                    _Loop(
                        _SPARSE,
                        only.coord_index,
                        self._level_dimension(cursor.tensor, cursor.level),
                        only,
                        (cursor,),
                    )
                )
                body = only.body
                continue
            if type(only) is MergedSparseFor:
                first = only.cursors[0]
                loops.append(
                    _Loop(
                        _MERGED,
                        only.coord_index,
                        self._level_dimension(first.tensor, first.level),
                        only,
                        tuple(only.cursors),
                    )
                )
                body = only.body
                continue
            if type(only) is RelayoutStage:
                if self.relayout is not None:
                    _fail(
                        "unsupported_program_shape",
                        "this target lowering supports exactly one staged "
                        "relayout region",
                    )
                self.relayout = only.decl
                self.relayout_depth = len(loops)
                body = only.body
                continue
            if type(only) is ResultTileRegion:
                if self.result_tile is not None:
                    _fail(
                        "unsupported_program_shape",
                        "this target lowering supports exactly one result-"
                        "tile region",
                    )
                self.result_tile = only.decl
                self.result_tile_depth = len(loops)
                body = only.body
                continue
            if type(only) is TiledReduce:
                if not loops:
                    _fail(
                        "unsupported_program_shape",
                        "this target lowering requires at least one loop",
                    )
                if self.result_tile is None or only.result_tile != (
                    self.result_tile.result_tile
                ):
                    _fail(
                        "unsupported_program_shape",
                        "a TiledReduce outside the validated result-tile "
                        "region is not lowerable",
                    )
                # The compute leaf is recorded as a synthetic direct
                # StoreReduce view so raw emission and every managed pass
                # see byte-for-byte the tree the legacy pipeline
                # transforms; the compact redirection happens in
                # complete_result_tile on the assembled function.
                self._tiled_leaf = only
                self._tiled_view = StoreReduce(
                    LoopIRNodeId(-1),
                    self.result_tile.result,
                    only.indices,
                    only.op,
                    only.value,
                )
                self._validate_loop_kinds(loops, self._tiled_view)
                return loops
            if type(only) is WorkspaceRegion:
                if not loops:
                    _fail(
                        "unsupported_program_shape",
                        "a workspace region requires at least one outer loop",
                    )
                self.region = only
                self.region_start = len(loops)
                loops.extend(self._collect_region_chains(only, loops))
                assert self._region_leaf is not None
                self._validate_loop_kinds(loops, self._region_leaf)
                return loops
            if type(only) in (Store, StoreReduce, AppendEntry):
                if not loops:
                    _fail(
                        "unsupported_program_shape",
                        "this target lowering requires at least one loop",
                    )
                self._validate_loop_kinds(loops, only)
                return loops
            _fail(
                "unsupported_program_shape",
                f"unsupported nest statement {type(only).__name__}",
            )

    def _validate_coordinate_nest(self, loops: List[_Loop]) -> None:
        """Keep a nest that walks a coordinate level inside what is emitted.

        A coordinate cursor is lowered by the single-cursor sparse loop and
        by an intersection merge.  An affine tile splits a dense loop, and a
        dense workspace region places the sparse loop it encloses inside its
        producer; both leave the sparse loop itself to that lowering, and
        those nests emit the legacy text.  Panels, windows, staged relayouts,
        result tiles and explicit parallel selections rewrite the sparse
        loop's own bounds from its position array, which a coordinate level
        does not have.  Each of them fails closed beside a coordinate cursor
        until it is lowered and tested for it.  A union merge walks a
        coordinate level run by run, as an intersection does: an aligned
        cursor steps over its run, an unaligned one's run is empty, and the
        one-cursor tails scan and step runs too.
        """

        if not any(
            self._cursor_is_coordinate(cursor)
            for loop in loops
            for cursor in loop.cursors
        ):
            return
        unsupported = [
            what
            for what, present in (
                ("a panel loop", any(loop.kind is _PANEL_OUTER for loop in loops)),
                (
                    "a windowed loop",
                    any(loop.kind is _SPARSE_WINDOW for loop in loops),
                ),
                ("a staged relayout", self.relayout is not None),
                ("a result tile", self.result_tile is not None),
                ("an explicit parallel selection", self.parallel is not None),
            )
            if present
        ]
        if unsupported:
            _fail(
                "unsupported_level_kind",
                "a nest that walks a coordinate level cannot yet carry "
                + unsupported[0],
            )

    def _validate_loop_kinds(self, loops: List[_Loop], leaf: Stmt) -> None:
        self._validate_coordinate_nest(loops)
        dense_merged_nest = self._dense_result_merged_nest(loops, leaf)
        if loops[0].kind not in (_DENSE, _TILE_OUTER, _PANEL_OUTER, _SPARSE) and not (
            dense_merged_nest and loops[0].kind is _MERGED
        ):
            # A single-cursor sparse outermost loop is the mixed dense-leaf
            # operand chain's root-parent row loop.  A merged outermost loop
            # is admitted for a dense result (``_dense_result_merged_nest``);
            # elsewhere it stays outside the migrated families.
            _fail(
                "unsupported_program_shape",
                "the migrated families require a dense, sparse, tile-origin, "
                "or panel-origin outermost loop",
            )
        if type(leaf) is StoreReduce and any(
            level.kind is not LevelKind.DENSE for level in self.result_decl.levels
        ):
            # The semantic coordinate-merged sparse reduction has no generic
            # serial twin: the legacy generic route writes an unsized result
            # vector, so only a verified sparse-workspace schedule may
            # rewrite this leaf into ordered assembly.  Anything reaching
            # the general lowering unscheduled fails closed.
            _fail(
                "unsupported_program_shape",
                "reducing into sparse result storage requires the verified "
                "sparse-workspace schedule; the generic route is not a "
                "migrated family",
            )
        if any(
            loop.kind in (_TILE_OUTER, _TILE_INNER, _PANEL_OUTER)
            and loop.node.width > MAX_AFFINE_TILE_WIDTH
            for loop in loops
        ):
            _fail(
                "unsupported_tile_width",
                "the C++ target emits affine tile widths as constexpr int "
                f"and therefore requires widths <= {MAX_AFFINE_TILE_WIDTH}",
            )
        tile_positions = [
            position
            for position, loop in enumerate(loops)
            if loop.kind in (_TILE_OUTER, _TILE_INNER)
        ]
        if tile_positions:
            if any(loop.kind is _MERGED for loop in loops) and not dense_merged_nest:
                _fail(
                    "unsupported_program_shape",
                    "affine splits over merged iteration are outside the "
                    "migrated schedule families",
                )
            if type(leaf) is AppendEntry:
                _fail(
                    "unsupported_program_shape",
                    "affine splits over ordered sparse assembly are outside "
                    "the migrated schedule families",
                )
        merged_positions = [
            position for position, loop in enumerate(loops) if loop.kind is _MERGED
        ]
        if merged_positions and dense_merged_nest:
            # Validated by ``_dense_result_merged_nest``; the merged case
            # machinery descends and accumulates (``_merged_case_stmts``).
            pass
        elif merged_positions:
            if merged_positions != [len(loops) - 1]:
                _fail(
                    "unsupported_program_shape",
                    "a merged loop is supported only as the innermost loop",
                )
            if not _supported_merge(loops[-1].node, binds_positions=False):
                _fail(
                    "unsupported_program_shape",
                    "this target lowering merges two or more sparse cursors",
                )
            if type(leaf) is StoreReduce:
                _fail(
                    "unsupported_program_shape",
                    "merged reductions are outside the migrated families",
                )
        elif type(leaf) is AppendEntry:
            _fail(
                "unsupported_program_shape",
                "ordered sparse assembly requires a merged innermost loop "
                "in the migrated families",
            )
        for loop in loops:
            for cursor in loop.cursors:
                if (
                    cursor.level < 1
                    and loop.kind is not _SPARSE
                    and not (dense_merged_nest and loop.kind is _MERGED)
                    and not (
                        loop.kind is _MERGED
                        and type(leaf) is AppendEntry
                        and cast(MergedSparseFor, loop.node).mode
                        is MergeMode.INTERSECTION
                    )
                ):
                    # A single-cursor loop descends a root-parent level-0
                    # segment exactly like a dense-parent one (the mixed
                    # dense-leaf operand chain's row loop), and so does a
                    # merge in a dense result's nest: its iterator inits read
                    # the root segment ``pos[0]..pos[1]``.  So does the
                    # innermost intersection of an ordered assembly (a CSR row
                    # with a vector that has no row index): the vector's
                    # cursor is initialized from its root segment each time
                    # the loop is entered.  A union there, and windowed
                    # level-0 iteration, stay fail-closed.
                    _fail(
                        "unsupported_program_shape",
                        "level-0 (root-parent) cursors are outside the "
                        "migrated merged and windowed families",
                    )

    def _dense_result_merged_nest(self, loops: List[_Loop], leaf: Stmt) -> bool:
        """Whether a dense result's nest carries merges the generic target emits.

        Only the generic target itself, an untiled nest, and a dense result
        written by ``Store`` or ``StoreReduce``: every cell is addressed by its
        coordinates, so a merge may bind a result coordinate or a summed one at
        any depth.  A merge above the innermost loop binds its cursors'
        positions: an intersection descends into its child only when every
        cursor stores the coordinate; a union (or a DENSE_UNION) descends at
        every candidate coordinate, and the child stream of a cursor that did
        not align is the empty segment (``_segment_bound``).  The innermost
        merge is any merge ``_supported_merge`` admits, its one-sided cases
        folding the absent operand's identity into the value.  The two-cursor innermost union over a dense result keeps
        the legacy route, which emits it byte for byte, so this returns False
        for that nest.
        """

        if type(self) is not _TargetLowering:
            return False
        if not self.result_is_dense or type(leaf) not in (Store, StoreReduce):
            return False
        if self.relayout is not None:
            return False
        if self.panel is not None or self.result_tile is not None:
            return False
        # Affine splits strip-mine dense loops only, and the stack workspace
        # region's producer is one more loop chain above its point loop, so a
        # merge may sit among them unchanged: it is never split and never
        # the innermost loop there.
        if any(
            loop.kind not in (_DENSE, _SPARSE, _MERGED, _TILE_OUTER, _TILE_INNER)
            for loop in loops
        ):
            return False
        merged = [
            position for position, loop in enumerate(loops) if loop.kind is _MERGED
        ]
        if not merged:
            return False
        if (
            merged == [len(loops) - 1]
            and len(loops[-1].cursors) == 2
            and type(leaf) is Store
            and loops[0].kind is not _MERGED
            and all(cursor.level >= 1 for cursor in loops[-1].cursors)
            and cast(MergedSparseFor, loops[-1].node).mode is not MergeMode.DENSE_UNION
        ):
            # The shape the legacy rules already admit, unchanged.
            return False
        for position in merged:
            node = cast(MergedSparseFor, loops[position].node)
            innermost = position == len(loops) - 1
            if not _supported_merge(node, binds_positions=not innermost):
                return False
        return True

    def _collect_region_chains(
        self, region: WorkspaceRegion, prefix: List[_Loop]
    ) -> List[_Loop]:
        """Validate the migrated workspace shape; return the producer loops.

        The supported region form is exactly the legacy ``wksp[kTile]``
        producer/consumer shape: the producer is a dense/single-cursor
        reduction chain whose innermost loop is the owning split's point
        loop over one ``WorkspaceReduce``, and the consumer is one point
        loop of the same split over one result ``StoreReduce`` whose value
        is the plain workspace read.  Anything else fails closed.
        """

        decl = region.workspace
        origin_positions = [
            position
            for position, loop in enumerate(prefix)
            if loop.kind is _TILE_OUTER and loop.node.tile == decl.tile
        ]
        if not origin_positions:
            _fail(
                "unsupported_program_shape",
                "a workspace region's origin loop must be part of the " "outer chain",
            )

        producer_loops: List[_Loop] = []
        body: Stmt = region.producer
        while True:
            if type(body) is not Block or len(body.statements) != 1:
                _fail(
                    "unsupported_program_shape",
                    "a workspace producer must be a single-statement loop "
                    "chain over one workspace reduction",
                )
            only = body.statements[0]
            if type(only) is DenseFor:
                producer_loops.append(
                    _Loop(_DENSE, only.index, only.dimension, only, ())
                )
                body = only.body
                continue
            if type(only) is SparseFor:
                cursor = only.cursor
                producer_loops.append(
                    _Loop(
                        _SPARSE,
                        only.coord_index,
                        self._level_dimension(cursor.tensor, cursor.level),
                        only,
                        (cursor,),
                    )
                )
                body = only.body
                continue
            if type(only) is MergedSparseFor and (
                cast(MergedSparseFor, only).mode is MergeMode.INTERSECTION
            ):
                # A summed coordinate several operands store: the merge
                # descends into the rest of the producer chain only where
                # every cursor aligned (``_merged_case_stmts``).
                first = only.cursors[0]
                producer_loops.append(
                    _Loop(
                        _MERGED,
                        only.coord_index,
                        self._level_dimension(first.tensor, first.level),
                        only,
                        tuple(only.cursors),
                    )
                )
                body = only.body
                continue
            if type(only) is TileInnerFor:
                if only.tile != decl.tile:
                    # The reduce-out family strip-mines reduction loops
                    # above the owning point loop; each such split's origin
                    # must already be part of the outer chain.
                    if not any(
                        loop.kind is _TILE_OUTER and loop.node.tile == only.tile
                        for loop in prefix
                    ):
                        _fail(
                            "unsupported_program_shape",
                            "a strip-mined workspace reduction loop needs "
                            "its origin loop on the outer chain",
                        )
                    producer_loops.append(
                        _Loop(_TILE_INNER, only.index, only.dimension, only, ())
                    )
                    body = only.body
                    continue
                producer_loops.append(
                    _Loop(_TILE_INNER, only.index, only.dimension, only, ())
                )
                point_body = only.body
                if (
                    type(point_body) is not Block
                    or len(point_body.statements) != 1
                    or type(point_body.statements[0]) is not WorkspaceReduce
                ):
                    _fail(
                        "unsupported_program_shape",
                        "the workspace producer's point loop must reduce "
                        "into the workspace and nothing else",
                    )
                reduce_leaf = point_body.statements[0]
                if reduce_leaf.workspace != decl.workspace:
                    _fail(
                        "unsupported_program_shape",
                        "the workspace producer must reduce into the "
                        "region's own workspace",
                    )
                self.producer_leaf = reduce_leaf
                break
            _fail(
                "unsupported_program_shape",
                "workspace producers support dense loops, single-cursor "
                "sparse loops, intersections, strip-mined reduction point "
                "loops, and the owning point loop only",
            )
        if len(producer_loops) < 2:
            _fail(
                "unsupported_program_shape",
                "a workspace producer needs at least one reduction loop "
                "above its point loop",
            )

        consumer = region.consumer
        if (
            type(consumer) is not Block
            or len(consumer.statements) != 1
            or type(consumer.statements[0]) is not TileInnerFor
        ):
            _fail(
                "unsupported_program_shape",
                "a workspace consumer must be exactly one point loop of the "
                "owning split",
            )
        consumer_point = consumer.statements[0]
        if consumer_point.tile != decl.tile:
            _fail(
                "unsupported_program_shape",
                "a workspace consumer must be exactly one point loop of the "
                "owning split",
            )
        consumer_body = consumer_point.body
        if (
            type(consumer_body) is not Block
            or len(consumer_body.statements) != 1
            or type(consumer_body.statements[0]) is not StoreReduce
        ):
            _fail(
                "unsupported_program_shape",
                "a workspace consumer must copy the tile out with one "
                "result reduction",
            )
        copy_out = consumer_body.statements[0]
        value = copy_out.value
        if (
            type(value) is not WorkspaceRead
            or value.workspace != decl.workspace
            or type(value.coord) is not IndexValue
            or value.coord.index != consumer_point.index
        ):
            _fail(
                "unsupported_program_shape",
                "a workspace copy-out value must be the plain workspace "
                "read at the point coordinate",
            )
        self.consumer_point = consumer_point
        self._region_leaf = copy_out
        return producer_loops

    def _collect_leaf(self) -> Stmt:
        if self.region is not None:
            assert self._region_leaf is not None
            return self._region_leaf
        if self._tiled_view is not None:
            return self._tiled_view
        innermost = self.loops[-1].node.body
        return innermost.statements[0]

    def _validate_panel_shape(self) -> None:
        """Establish the supported panel form and record its chain anatomy.

        The migrated shape is exactly the legacy tile-j family: one panel
        origin, one window over a dense-parented (CSR) cursor, the dense
        row loop strictly between them, a dense result store leaf, and no
        merged, append-assembly, or workspace-region coexistence.
        """

        panel_positions = [
            position
            for position, loop in enumerate(self.loops)
            if loop.kind is _PANEL_OUTER
        ]
        window_positions = [
            position
            for position, loop in enumerate(self.loops)
            if loop.kind is _SPARSE_WINDOW
        ]
        if not panel_positions and not window_positions:
            return
        if len(panel_positions) != 1 or len(window_positions) != 1:
            _fail(
                "unsupported_program_shape",
                "this target lowering supports exactly one sparse panel "
                "(one origin loop and one window)",
            )
        panel_node = self.loops[panel_positions[0]].node
        window_node = self.loops[window_positions[0]].node
        if window_node.tile != panel_node.tile:
            _fail(
                "unsupported_program_shape",
                "the panel origin and window must share one tile identity",
            )
        if self.region is not None:
            _fail(
                "unsupported_program_shape",
                "sparse panels do not compose with workspace regions in the "
                "migrated families",
            )
        if any(loop.kind is _MERGED for loop in self.loops):
            _fail(
                "unsupported_program_shape",
                "sparse panels over merged iteration are outside the "
                "migrated families",
            )
        if not self.result_is_dense or type(self.leaf) is AppendEntry:
            _fail(
                "unsupported_program_shape",
                "sparse panels require a dense result store leaf",
            )
        cursor = window_node.cursor
        parent = cursor.parent
        if type(parent) is not DensePosition or type(parent.coord) is not IndexValue:
            _fail(
                "unsupported_program_shape",
                "the panel window's cursor must be dominated by a dense "
                "position over a directly bound row coordinate (the CSR "
                "form)",
            )
        row_index = parent.coord.index
        row_positions = [
            position
            for position, loop in enumerate(self.loops)
            if loop.kind is _DENSE and loop.index == row_index
        ]
        if not row_positions:
            _fail(
                "unsupported_program_shape",
                "the panel window's row coordinate must be bound by a plain "
                "dense chain loop",
            )
        if not panel_positions[0] < row_positions[0] < window_positions[0]:
            _fail(
                "unsupported_program_shape",
                "the panel origin must sit strictly above the parallel row "
                "loop and the window strictly below it",
            )
        result_indices = {
            self._index_of(index, "the panel result access")
            for index in self._leaf_indices()
        }
        if row_index not in result_indices:
            _fail(
                "unsupported_program_shape",
                "the panel's selected parallel row loop must partition the "
                "dense result access",
            )
        self.panel = panel_node
        self.panel_position = panel_positions[0]
        self.window_position = window_positions[0]
        self.panel_row_position = row_positions[0]

    def _validate_relayout_shape(self) -> None:
        """Establish the supported relayout form and its staged read view.

        The migrated shape is exactly the audited legacy packed tile-ijk
        family: the outermost affine pack origin, the panel origin directly
        below it, the parallel dense row loop, the panel window, and the
        pack point loop, with the staging region opened at the plan scope
        and the leaf reading the operand through exactly one StagedRead.
        The staged read is recorded as a synthetic direct-Load view so raw
        emission and every managed pass see byte-for-byte the tree the
        legacy pipeline transforms; the redirection to packed storage
        happens in :meth:`complete_relayout` on the assembled function,
        exactly where the legacy schedule lowering performs it.
        """

        if self.relayout is None:
            return
        decl = self.relayout
        if self.panel is None:
            _fail(
                "unsupported_program_shape",
                "a staged relayout region requires the sparse panel family",
            )
        kinds = [loop.kind for loop in self.loops]
        if kinds != [_TILE_OUTER, _PANEL_OUTER, _DENSE, _SPARSE_WINDOW, _TILE_INNER]:
            _fail(
                "unsupported_program_shape",
                "staged relayout supports exactly the packed tile-ijk "
                "chain: pack origin, panel origin, parallel row, panel "
                "window, pack point",
            )
        pack_node = self.loops[0].node
        panel_node = self.loops[1].node
        point_node = self.loops[4].node
        if (
            pack_node.tile != point_node.tile
            or decl.pack != pack_node.tile
            or decl.panel != panel_node.tile
        ):
            _fail(
                "unsupported_program_shape",
                "the staging region must name the chain's pack split and " "panel pair",
            )
        expected_depth = 2 if decl.scope is RelayoutScope.PANEL else 1
        if self.relayout_depth != expected_depth:
            _fail(
                "unsupported_program_shape",
                "the staging region must open directly below its scope "
                "loop: the panel origin for PANEL scope, the pack origin "
                "for PACK_AXIS scope",
            )
        operand_decl = self.decls.get(decl.operand)
        if (
            operand_decl is None
            or decl.operand not in self._input_symbols
            or len(operand_decl.levels) != 2
            or any(level.kind is not LevelKind.DENSE for level in operand_decl.levels)
            or operand_decl.dimensions[operand_decl.levels[0].mode]
            != panel_node.dimension
            or operand_decl.dimensions[operand_decl.levels[1].mode]
            != pack_node.dimension
        ):
            _fail(
                "unsupported_program_shape",
                "the staged operand must be the declared rank-2 dense "
                "input storing the panel then pack dimensions",
            )

        staged_reads: List[StagedRead] = []

        def walk(expr: Expr) -> None:
            if type(expr) is StagedRead:
                staged_reads.append(expr)
                return
            if type(expr) is BinaryExpr:
                walk(expr.lhs)
                walk(expr.rhs)

        walk(self.leaf.value)  # type: ignore[attr-defined]
        if len(staged_reads) != 1 or staged_reads[0].relayout != decl.relayout:
            _fail(
                "unsupported_program_shape",
                "staged relayout requires exactly one StagedRead of its "
                "region in the compute leaf",
            )
        staged = staged_reads[0]
        panel_mode = operand_decl.levels[0].mode
        pack_mode = operand_decl.levels[1].mode
        if (
            len(staged.indices) != 2
            or self._index_of(
                staged.indices[panel_mode],
                "the staged panel index",
            )
            != panel_node.index
            or self._index_of(
                staged.indices[pack_mode],
                "the staged pack index",
            )
            != point_node.index
        ):
            _fail(
                "unsupported_program_shape",
                "the staged read's physical levels must be driven by the "
                "panel window coordinate and the pack point coordinate",
            )
        self._staged_views[id(staged)] = Load(
            LoopIRNodeId(-1), decl.operand, staged.indices
        )

    def _validate_result_tile_shape(self) -> None:
        """Establish the supported heap result-tile form and its anatomy.

        The migrated shape is exactly the audited legacy family on the
        rank>=2 trailing-axis result: the outermost pack origin whose whole
        body the region wraps, the result's dense prefix loops in physical
        storage order (the outermost of which carries the parallel policy),
        one reduction loop (or the panel window pair), and the pack point
        loop, with the compute leaf accumulating through exactly one
        TiledReduce of the region.  A multi-prefix result contributes one
        dense loop per prefix axis at a derived chain position; a sparse
        panel may window the reduction below that derived prefix.  The
        relayout composition remains its separately audited
        single-prefix/rank-2 operand-staging subfamily.  The leaf was
        recorded as a synthetic direct StoreReduce view by the
        nest walk; the compact redirection happens in
        :meth:`complete_result_tile` on the assembled function, exactly
        where the legacy schedule lowering performs it.
        """

        if self.result_tile is None:
            return
        decl = self.result_tile
        if self._tiled_leaf is None:
            _fail(
                "unsupported_program_shape",
                "a result-tile region requires the tiled-reduce compute "
                "leaf of its own region",
            )
        result_decl = self.result_decl
        rank = len(result_decl.levels)
        prefix_rank = rank - 1
        kinds = [loop.kind for loop in self.loops]
        heap_alone = (
            rank >= 2
            and len(kinds) == rank + 2
            and kinds[0] == _TILE_OUTER
            and all(kind == _DENSE for kind in kinds[1:rank])
            and kinds[rank] in (_DENSE, _SPARSE)
            and kinds[-1] == _TILE_INNER
        )
        heap_panel = (
            rank >= 2
            and len(kinds) == rank + 3
            and kinds[0] == _TILE_OUTER
            and kinds[1] == _PANEL_OUTER
            and all(kind == _DENSE for kind in kinds[2 : rank + 1])
            and kinds[rank + 1] == _SPARSE_WINDOW
            and kinds[-1] == _TILE_INNER
        )
        if not heap_alone and not heap_panel:
            _fail(
                "unsupported_program_shape",
                "heap accumulation supports exactly the audited chains: "
                "the pack origin over the result's dense prefix loops, one "
                "reduction loop or the panel window pair, and the pack "
                "point loop",
            )
        if self.result_tile_depth != 1:
            _fail(
                "unsupported_program_shape",
                "the result-tile region must wrap the pack origin's " "entire body",
            )
        pack_node = self.loops[0].node
        point_node = self.loops[-1].node
        if pack_node.tile != point_node.tile or decl.pack != pack_node.tile:
            _fail(
                "unsupported_program_shape",
                "the result-tile region must name the chain's pack split " "pair",
            )
        prefix_start = 2 if heap_panel else 1
        # The composed default anchor is the window's dense parent — the
        # innermost prefix loop and the only anchor legacy admits for the
        # composition; the bare chain defaults to the outermost prefix.
        # An abstract parallel selection may adopt any admissible prefix
        # anchor afterwards (_validate_parallel_selection).
        row_position = prefix_start + prefix_rank - 1 if heap_panel else 1
        prefix_nodes = [
            self.loops[prefix_start + offset].node for offset in range(prefix_rank)
        ]
        prefix_levels = result_decl.levels[:prefix_rank]
        pack_level = result_decl.levels[prefix_rank]
        if (
            decl.result != self.result_symbol
            or any(level.kind is not LevelKind.DENSE for level in result_decl.levels)
            or any(
                result_decl.dimensions[level.mode] != prefix_nodes[position].dimension
                for position, level in enumerate(prefix_levels)
            )
            or result_decl.dimensions[pack_level.mode] != pack_node.dimension
        ):
            _fail(
                "unsupported_program_shape",
                "the compacted result must be the declared all-dense output "
                "storing its prefix dimensions then the pack dimension",
            )
        tiled = self._tiled_leaf
        if (
            len(tiled.indices) != rank
            or any(
                self._index_of(
                    tiled.indices[level.mode],
                    "the compacted prefix index",
                )
                != prefix_nodes[position].index
                for position, level in enumerate(prefix_levels)
            )
            or self._index_of(
                tiled.indices[pack_level.mode],
                "the compacted column index",
            )
            != point_node.index
        ):
            _fail(
                "unsupported_program_shape",
                "the tiled reduce must be indexed by the prefix coordinates "
                "and the pack point coordinate",
            )
        self.result_tile_row_position = row_position

    def _validate_parallel_selection(self) -> None:
        """Resolve the program's abstract parallel selection on the chain.

        A missing selection preserves every existing derivation: the
        generic auto gate, the panel row, and the heap's outermost-prefix
        default all stay byte-identical — bare verified programs keep
        direct structural activation.  A present selection must resolve to
        exactly one chain loop, restate that loop's trip-count dimension,
        and agree with the route that owns the marking: the heap
        completion adopts the selected prefix loop as its parallel row,
        the panel (including relayout) and heap completions require the
        selection to name the row they mark, and the direct/stack routes
        mark the selected loop on the assembled function through
        :meth:`complete_parallel`.  Completion revalidates the immutable
        fact before realizing its exact work policy.
        """

        selection = self.parallel
        if selection is None:
            return
        position = -1
        for candidate, loop in enumerate(self.loops):
            node = loop.node
            if selection.part is ParallelPart.LOGICAL:
                matched = (
                    type(node) is DenseFor
                    and node.index == selection.index
                    or type(node) in (SparseFor, MergedSparseFor)
                    and node.coord_index == selection.index
                )
            else:
                matched = (
                    type(node) in (TileOuterFor, PanelOuterFor)
                    and node.index == selection.index
                )
            if matched:
                position = candidate
                break
        if position < 0:
            _fail(
                "unsupported_parallel_selection",
                "the program's parallel selection does not name a chain "
                "loop this target emits",
            )
        self.parallel_position = position
        selected = self.loops[position]
        if type(selected.node) not in (DenseFor, TileOuterFor):
            # The legacy explicit route marks tagged for-loops only;
            # compressed, merged, and panel-origin anchors have no measured
            # comparand, so this target refuses them rather than inventing
            # a policy.
            _fail(
                "unsupported_parallel_selection",
                "this target realizes parallel selections on dense logical "
                "loops and affine origin loops only",
            )
        loop_dimension = selected.node.dimension
        if selection.work.rows != loop_dimension:
            _fail(
                "unsupported_parallel_selection",
                "the parallel selection's work estimate does not restate "
                "the selected loop's dimension",
            )
        if self.result_tile is not None:
            prefix_rank = len(self.result_decl.levels) - 1
            prefix_start = 2 if self.panel is not None else 1
            if (
                selection.discipline is not ParallelDiscipline.COMPACT_PARTITION
                or not prefix_start <= position < prefix_start + prefix_rank
            ):
                _fail(
                    "unsupported_parallel_selection",
                    "a heap program's parallel selection must partition the "
                    "compact tile through one dense prefix loop",
                )
            if self.panel is not None and position != self.panel_row_position:
                _fail(
                    "unsupported_parallel_selection",
                    "a composed heap-panel selection must name the window's "
                    "dense-parent row loop the panel completion marks",
                )
            self.result_tile_row_position = position
        elif self.panel is not None:
            if (
                selection.discipline is not ParallelDiscipline.RESULT_PARTITION
                or position != self.panel_row_position
            ):
                _fail(
                    "unsupported_parallel_selection",
                    "a panel program's parallel selection must name the "
                    "window's dense-parent row loop the completion marks",
                )
        elif selection.discipline is not ParallelDiscipline.RESULT_PARTITION:
            _fail(
                "unsupported_parallel_selection",
                "a direct-accumulation program partitions its dense result; "
                "the compact discipline does not apply",
            )
        self._parallel_signature = self._parallel_selection_signature(selection)

    @staticmethod
    def _parallel_selection_signature(selection: object) -> Tuple[object, ...]:
        """Snapshot the exact primitive state target realization depends on."""

        if type(selection) is not ParallelSelection:
            raise TypeError("parallel selection must remain exact")
        work = selection.work
        if type(work) is not ParallelWork:
            raise TypeError("parallel work must remain exact")

        def identity_value(value: object, expected: type, owner: str) -> int:
            if type(value) is not expected:
                raise TypeError(f"{owner} must remain an exact {expected.__name__}")
            stored = object.__getattribute__(value, "__dict__")
            if (
                type(stored) is not dict
                or tuple(stored) != ("value",)
                or type(stored["value"]) is not int
            ):
                raise TypeError(f"{owner} must retain one exact integer value")
            return stored["value"]

        source = work.nnz
        source_signature: Optional[Tuple[int, int, int]]
        if source is None:
            source_signature = None
        else:
            if type(source) is not SparseWorkSource:
                raise TypeError("parallel sparse work source must remain exact")
            source_signature = (
                identity_value(
                    source.node_id,
                    LoopIRNodeId,
                    "SparseWorkSource.node_id",
                ),
                identity_value(source.tensor, SymbolId, "SparseWorkSource.tensor"),
                source.level,
            )
            if type(source.level) is not int:
                raise TypeError("SparseWorkSource.level must remain an exact int")
        return (
            identity_value(
                selection.node_id,
                LoopIRNodeId,
                "ParallelSelection.node_id",
            ),
            identity_value(selection.index, IndexId, "ParallelSelection.index"),
            selection.part,
            selection.discipline,
            identity_value(work.node_id, LoopIRNodeId, "ParallelWork.node_id"),
            identity_value(work.rows, DimensionId, "ParallelWork.rows"),
            source_signature,
            selection.intent,
        )

    def _parallel_work_policy_spec(
        self,
        error_code: str,
    ) -> Optional[str]:
        """Revalidate and resolve the selected work fact to owned C++ names."""

        try:
            verify_program(self.program)
            if self.program.parallel is not self.parallel:
                raise TypeError("the program's parallel selection was replaced")
            signature = self._parallel_selection_signature(self.parallel)
            if signature != self._parallel_signature:
                raise TypeError(
                    "the program's parallel selection changed after lowering"
                )
            assert self.parallel is not None
            source = self.parallel.work.nnz
            if source is None:
                return None
            decl = self.decls.get(source.tensor)
            if (
                decl is None
                or source.level < 1
                or source.level >= len(decl.levels)
                or decl.levels[source.level].kind is not LevelKind.COMPRESSED
                or decl.levels[source.level - 1].kind is not LevelKind.DENSE
            ):
                raise TypeError(
                    "the parallel sparse work source is not a dense-parented "
                    "compressed level"
                )
            return f"{decl.name}{source.level}_pos"
        except (
            AssertionError,
            AttributeError,
            KeyError,
            LoopIRVerificationError,
            RecursionError,
            TypeError,
            ValueError,
        ) as error:
            _fail(error_code, str(error))

    def _apply_selected_parallel_policy(
        self,
        loop: llir.ForLoop,
        policy_spec: Optional[str],
        error_code: str,
        *,
        invoke_marker: bool = True,
    ) -> None:
        """Apply one exact selected policy, honoring row-only work explicitly."""

        try:
            if policy_spec is not None:
                actual_position_array = find_sparse_pos_array(loop.body)
                if actual_position_array != policy_spec:
                    raise ValueError(
                        "the selected loop's structural work source disagrees "
                        "with the canonical parallel work fact"
                    )
                loop_bound = extract_loop_bound(loop)
                if loop_bound is None:
                    raise ValueError(
                        "the selected loop no longer has a canonical target bound"
                    )
            if invoke_marker:
                mark_first_for_loop_parallel(
                    [loop],
                    EMPTY_PARALLEL_WORKSPACE_CLUSTER,
                )
            else:
                # Construct the independent expected snapshot without
                # trusting the marker whose output it checks.
                loop.omp_parallel_for = True
                if has_sparse_inner_loop(loop.body):
                    loop.omp_schedule = "dynamic, 64"
            if policy_spec is None:
                # ``None`` is the canonical row-only estimate, including the
                # established merged-nest behavior.  Override any discovery
                # the target's more explicit LLIR happens to expose.
                apply_parallel_policy(loop, body=())
            else:
                apply_parallel_policy(
                    loop,
                    work_expr=f"{policy_spec}[{loop_bound}]",
                )
        except (
            AttributeError,
            LLIRTraversalError,
            RecursionError,
            TypeError,
            ValueError,
        ) as error:
            _fail(error_code, str(error))

    @staticmethod
    def _apply_expected_parallel_marker(loop: llir.ForLoop) -> None:
        """Construct the EMPTY-cluster marker's expected state independently."""

        loop.omp_parallel_for = True
        if has_sparse_inner_loop(loop.body):
            loop.omp_schedule = "dynamic, 64"
        apply_parallel_policy(loop)

    def _require_retained_panel_parallel_policy(self, error_code: str) -> None:
        """Revalidate the policy handed from panel to a later completion."""

        state = self._panel_completion
        expected = self._panel_parallel_snapshot
        if (
            state is None
            or expected is None
            or not self._panel_loop_header_matches(state[2], expected)
        ):
            _fail(
                error_code,
                "the panel-owned row policy changed before the next "
                "completion boundary",
            )
        if self.parallel is not None:
            self._parallel_work_policy_spec(error_code)

    def _reserve_panel_names(self) -> None:
        """Reserve the derived loop, bound, and search names panels generate."""

        if self.panel is None:
            return
        name = self.dimension_names[self.panel.dimension]
        owner = f"sparse panel of dimension {name!r}"
        for generated in (f"{name}_out", f"{name}_out_end", f"kTile_{name}"):
            self._reserve_generated_name(generated, owner)
        cursor = self.loops[self.window_position].cursors[0]
        position_name = self._cursor_position_name(cursor)
        for generated in (
            f"{position_name}_row_end",
            f"{position_name}_panel_begin",
        ):
            self._reserve_generated_name(generated, owner)

    def _index_of(self, expr: Expr, path: str) -> object:
        if type(expr) is not IndexValue:
            _fail(
                "unsupported_program_shape",
                f"{path} must be a directly bound loop coordinate",
            )
        return expr.index

    def _access_value_expression(self) -> Expr:
        """Return the one value-expression root this target accepted."""

        leaf: object
        if self.region is not None:
            leaf = self.producer_leaf
        else:
            leaf = self.leaf
        if type(leaf) not in (Store, StoreReduce, AppendEntry, WorkspaceReduce):
            _fail(
                "unsupported_program_shape",
                "the target leaf no longer owns one supported value expression",
            )
        state = object.__getattribute__(leaf, "__dict__")
        if type(state) is not dict or "value" not in state:
            _fail(
                "unsupported_program_shape",
                "the target leaf has malformed stored value state",
            )
        return cast(Expr, state["value"])

    def _validated_value_expression_signature(
        self, expression: Expr
    ) -> Tuple[object, ...]:
        """Build an ordered, occurrence-sensitive primitive value signature.

        The verifier establishes semantic validity before target construction,
        while this target additionally owns exactly one physical read per
        input.  Frozen nodes remain forgeable, however: replacing one read by
        another node kind, or reusing an already-admitted read object twice,
        used to bypass the per-kind access census.  Preserve the entire value
        tree -- node identity, operator, ordered children, and every access
        address -- so any post-construction rewrite fails before emission.

        Shared DAG children are legal when they were present in the verified
        tree; ``active`` detects only a back-edge, and the repeated occurrence
        is represented a second time in the returned signature.
        """

        active: Set[int] = set()

        def state_of(
            value: object, expected: type, fields: Set[str]
        ) -> Tuple[Dict[str, Any], int]:
            if type(value) is not expected:
                _fail(
                    "unsupported_program_shape",
                    "the target value expression contains a malformed node",
                )
            state = object.__getattribute__(value, "__dict__")
            if (
                type(state) is not dict
                or any(type(key) is not str for key in state)
                or set(state) != fields
            ):
                _fail(
                    "unsupported_program_shape",
                    "the target value expression contains malformed stored state",
                )
            node_value = _stored_identity_value(state["node_id"], LoopIRNodeId)
            if node_value is None:
                _fail(
                    "unsupported_program_shape",
                    "the target value expression contains a malformed node identity",
                )
            return state, node_value

        def identity(value: object, expected: type, label: str) -> int:
            primitive = _stored_identity_value(value, expected)
            if primitive is None:
                _fail(
                    "unsupported_program_shape",
                    f"the target value expression has a malformed {label}",
                )
            return primitive

        def visit(value: object, depth: int) -> Tuple[object, ...]:
            if depth > 256 or id(value) in active:
                _fail(
                    "unsupported_program_shape",
                    "the target value expression must be finite and acyclic",
                )
            active.add(id(value))
            try:
                if type(value) is BinaryExpr:
                    state, node = state_of(
                        value,
                        BinaryExpr,
                        {"node_id", "op", "lhs", "rhs"},
                    )
                    op = state["op"]
                    if (
                        op is not BinaryOp.ADD
                        and op is not BinaryOp.SUB
                        and op is not BinaryOp.MUL
                    ):
                        _fail(
                            "unsupported_program_shape",
                            "the target value expression has a malformed binary operator",
                        )
                    op_tag = (
                        "add"
                        if op is BinaryOp.ADD
                        else "sub" if op is BinaryOp.SUB else "mul"
                    )
                    return (
                        "binary",
                        id(value),
                        node,
                        op_tag,
                        visit(state["lhs"], depth + 1),
                        visit(state["rhs"], depth + 1),
                    )
                if type(value) is Load:
                    state, node = state_of(
                        value,
                        Load,
                        {"node_id", "tensor", "indices"},
                    )
                    indices = state["indices"]
                    if type(indices) is not tuple:
                        _fail(
                            "unsupported_program_shape",
                            "a coordinate load must retain its owned index tuple",
                        )
                    return (
                        "load",
                        id(value),
                        node,
                        identity(state["tensor"], SymbolId, "load tensor identity"),
                        tuple(visit(index, depth + 1) for index in indices),
                    )
                if type(value) is PositionLoad:
                    state, node = state_of(
                        value,
                        PositionLoad,
                        {"node_id", "tensor", "position", "guard", "default"},
                    )
                    guard, default = state["guard"], state["default"]
                    return (
                        "position_load",
                        id(value),
                        node,
                        identity(
                            state["tensor"],
                            SymbolId,
                            "position-load tensor identity",
                        ),
                        visit(state["position"], depth + 1),
                        (
                            None
                            if guard is None
                            else identity(guard, CursorId, "guard cursor identity")
                        ),
                        None if default is None else visit(default, depth + 1),
                    )
                if type(value) is StagedRead:
                    state, node = state_of(
                        value,
                        StagedRead,
                        {"node_id", "relayout", "indices"},
                    )
                    indices = state["indices"]
                    if type(indices) is not tuple:
                        _fail(
                            "unsupported_program_shape",
                            "a staged read must retain its owned index tuple",
                        )
                    return (
                        "staged_read",
                        id(value),
                        node,
                        identity(state["relayout"], RelayoutId, "relayout identity"),
                        tuple(visit(index, depth + 1) for index in indices),
                    )
                if type(value) is CursorValue:
                    state, node = state_of(
                        value,
                        CursorValue,
                        {"node_id", "cursor", "default"},
                    )
                    default = state["default"]
                    return (
                        "cursor_value",
                        id(value),
                        node,
                        identity(state["cursor"], CursorId, "cursor identity"),
                        None if default is None else visit(default, depth + 1),
                    )
                if type(value) is IndexValue:
                    state, node = state_of(value, IndexValue, {"node_id", "index"})
                    return (
                        "index",
                        id(value),
                        node,
                        identity(state["index"], IndexId, "index identity"),
                    )
                if type(value) is DensePosition:
                    state, node = state_of(
                        value,
                        DensePosition,
                        {"node_id", "tensor", "level", "parent", "coord"},
                    )
                    level = state["level"]
                    if type(level) is not int or level < 0:
                        _fail(
                            "unsupported_program_shape",
                            "a dense position has a malformed level",
                        )
                    return (
                        "dense_position",
                        id(value),
                        node,
                        identity(
                            state["tensor"], SymbolId, "dense-position tensor identity"
                        ),
                        level,
                        visit(state["parent"], depth + 1),
                        visit(state["coord"], depth + 1),
                    )
                if type(value) is PositionValue:
                    state, node = state_of(
                        value, PositionValue, {"node_id", "position"}
                    )
                    return (
                        "position",
                        id(value),
                        node,
                        identity(state["position"], PositionId, "position identity"),
                    )
                if type(value) is RootPosition:
                    _, node = state_of(value, RootPosition, {"node_id"})
                    return ("root_position", id(value), node)
                if type(value) is FloatConst:
                    state, node = state_of(value, FloatConst, {"node_id", "value"})
                    literal = state["value"]
                    if type(literal) is not float:
                        _fail(
                            "unsupported_program_shape",
                            "a cursor default must retain an exact float value",
                        )
                    return ("float", id(value), node, literal.hex())
                if type(value) is IntegerConst:
                    state, node = state_of(value, IntegerConst, {"node_id", "value"})
                    literal = state["value"]
                    if type(literal) is not int:
                        _fail(
                            "unsupported_program_shape",
                            "a cursor default must retain an exact int value",
                        )
                    return ("int", id(value), node, literal)
                if type(value) is WorkspaceRead:
                    state, node = state_of(
                        value,
                        WorkspaceRead,
                        {"node_id", "workspace", "coord"},
                    )
                    return (
                        "workspace_read",
                        id(value),
                        node,
                        identity(state["workspace"], WorkspaceId, "workspace identity"),
                        visit(state["coord"], depth + 1),
                    )
                if type(value) is SparseWorkspaceValue:
                    state, node = state_of(
                        value,
                        SparseWorkspaceValue,
                        {"node_id", "workspace"},
                    )
                    return (
                        "sparse_workspace_value",
                        id(value),
                        node,
                        identity(state["workspace"], WorkspaceId, "workspace identity"),
                    )
                _fail(
                    "unsupported_program_shape",
                    f"unsupported target value node {type(value).__name__}",
                )
            finally:
                active.discard(id(value))

        return visit(expression, 0)

    def _validated_target_owner_signature(self) -> Tuple[object, ...]:
        """Bind value trees and access coordinates to their actual owners.

        Heap and workspace lowering deliberately expose synthetic direct-write
        views to the legacy-shaped LLIR emitter.  The semantic LoopIR owners
        must nevertheless remain the exact statements from which those views
        were derived: otherwise replacing a ``TiledReduce`` field or the
        workspace consumer could be silently ignored, while mutating a shared
        index child could redirect compact writes.  Snapshot both the actual
        owner and any synthetic view, in order, with exact stored fields.
        """

        def state_of(
            statement: object, expected: type, fields: Set[str]
        ) -> Tuple[Dict[str, Any], int]:
            if type(statement) is not expected:
                _fail(
                    "unsupported_program_shape",
                    "the target value owner contains a malformed statement",
                )
            state = object.__getattribute__(statement, "__dict__")
            if (
                type(state) is not dict
                or any(type(key) is not str for key in state)
                or set(state) != fields
            ):
                _fail(
                    "unsupported_program_shape",
                    "the target value owner contains malformed stored state",
                )
            node = _stored_identity_value(state["node_id"], LoopIRNodeId)
            if node is None:
                _fail(
                    "unsupported_program_shape",
                    "the target value owner has a malformed node identity",
                )
            return state, node

        def identity(value: object, expected: type, label: str) -> int:
            primitive = _stored_identity_value(value, expected)
            if primitive is None:
                _fail(
                    "unsupported_program_shape",
                    f"the target value owner has a malformed {label}",
                )
            return primitive

        def indices(value: object, label: str) -> Tuple[Tuple[object, ...], ...]:
            if type(value) is not tuple:
                _fail(
                    "unsupported_program_shape",
                    f"the target {label} must remain an owned tuple",
                )
            return tuple(
                self._validated_value_expression_signature(index) for index in value
            )

        def reduction_op(value: object) -> str:
            if value is not ReduceOp.ADD:
                _fail(
                    "unsupported_program_shape",
                    "the target value owner has a malformed reduction operator",
                )
            return "add"

        def statement(statement: object) -> Tuple[object, ...]:
            if type(statement) is Store:
                state, node = state_of(
                    statement,
                    Store,
                    {"node_id", "tensor", "indices", "value"},
                )
                return (
                    "store",
                    id(statement),
                    node,
                    identity(state["tensor"], SymbolId, "store tensor identity"),
                    indices(state["indices"], "store indices"),
                    self._validated_value_expression_signature(state["value"]),
                )
            if type(statement) is StoreReduce:
                state, node = state_of(
                    statement,
                    StoreReduce,
                    {"node_id", "tensor", "indices", "op", "value"},
                )
                return (
                    "store_reduce",
                    id(statement),
                    node,
                    identity(state["tensor"], SymbolId, "store-reduce tensor identity"),
                    indices(state["indices"], "store-reduce indices"),
                    reduction_op(state["op"]),
                    self._validated_value_expression_signature(state["value"]),
                )
            if type(statement) is AppendEntry:
                state, node = state_of(
                    statement,
                    AppendEntry,
                    {"node_id", "tensor", "coords", "value"},
                )
                return (
                    "append_entry",
                    id(statement),
                    node,
                    identity(state["tensor"], SymbolId, "append tensor identity"),
                    indices(state["coords"], "append coordinates"),
                    self._validated_value_expression_signature(state["value"]),
                )
            if type(statement) is WorkspaceReduce:
                state, node = state_of(
                    statement,
                    WorkspaceReduce,
                    {"node_id", "workspace", "coord", "op", "value"},
                )
                return (
                    "workspace_reduce",
                    id(statement),
                    node,
                    identity(state["workspace"], WorkspaceId, "workspace identity"),
                    self._validated_value_expression_signature(state["coord"]),
                    reduction_op(state["op"]),
                    self._validated_value_expression_signature(state["value"]),
                )
            if type(statement) is TiledReduce:
                state, node = state_of(
                    statement,
                    TiledReduce,
                    {"node_id", "result_tile", "indices", "op", "value"},
                )
                return (
                    "tiled_reduce",
                    id(statement),
                    node,
                    identity(
                        state["result_tile"],
                        ResultTileId,
                        "result-tile identity",
                    ),
                    indices(state["indices"], "tiled-reduce indices"),
                    reduction_op(state["op"]),
                    self._validated_value_expression_signature(state["value"]),
                )
            _fail(
                "unsupported_program_shape",
                "the target leaf no longer has a supported value owner",
            )

        if self.region is not None:
            if self.producer_leaf is None or self._region_leaf is None:
                _fail(
                    "unsupported_program_shape",
                    "the workspace region lost a producer or consumer owner",
                )
            return (
                "workspace_region",
                statement(self.producer_leaf),
                statement(self._region_leaf),
            )
        if self._tiled_leaf is not None:
            if self._tiled_view is None:
                _fail(
                    "unsupported_program_shape",
                    "the result tile lost its synthetic direct-write view",
                )
            return (
                "result_tile",
                statement(self._tiled_leaf),
                statement(self._tiled_view),
            )
        return ("leaf", statement(self.leaf))

    def _require_value_expression_unchanged(self) -> None:
        """Revalidate the exact value tree immediately before target use."""

        # Preserve the narrowest diagnostic at this boundary: malformed
        # position spines and replaced access/owner nodes are characterized by
        # the value validators before the complete graph guard reports a more
        # general retained-graph change.  On the overwhelmingly common
        # unchanged path, the complete graph signature already subsumes those
        # narrower signatures, so return before rebuilding them.  If the graph
        # scan itself fails, defer that error until the narrow validators have
        # had the opportunity to retain their established diagnostics.
        authority = _target_seal_authority(self)
        target_state = _TargetLowering._require_exact_target_type(self, authority)
        bound_program = authority.program
        if (
            type(bound_program) is not LoopProgram
            or target_state.get("_program_container") is not bound_program
            or target_state.get("program") is not bound_program
        ):
            _fail(
                "unsupported_program_shape",
                "the target program reference changed after target construction",
            )
        _TargetLowering._require_target_state_unchanged(
            self,
            authority,
            target_state,
        )
        graph_error: Optional[LoopIRTargetError] = None
        try:
            _TargetLowering._require_program_graph_snapshot_unchanged(
                self,
                bound_program,
                authority.graph_snapshot,
            )
        except LoopIRTargetError as error:
            _TargetLowering._require_program_inputs_unchanged(self, authority)
            graph_error = error
        else:
            return

        current_bindings = self._validated_bound_position_bindings()
        if current_bindings != self._bound_position_snapshot:
            _fail(
                "unsupported_program_shape",
                "a position-binding loop changed after target construction",
            )
        current_value = self._validated_value_expression_signature(
            self._access_value_expression()
        )
        current_owner = self._validated_target_owner_signature()
        if (
            current_value != self._value_expression_snapshot
            or current_owner != self._target_owner_snapshot
        ):
            _fail(
                "unsupported_program_shape",
                "the target value expression changed after target construction, "
                "or its owning statement was replaced",
            )
        if graph_error is not None:
            raise graph_error
        _fail(
            "unsupported_program_shape",
            "the program graph, including a target owning statement, "
            "changed after target construction",
        )

    def _collect_accesses(self) -> Tuple[List[Load], List[CursorValue]]:
        loads: List[Load] = []
        cursor_values: List[CursorValue] = []
        position_loads: List[PositionLoad] = []
        self.position_loads = position_loads

        def walk(expr: Expr) -> None:
            if type(expr) is Load:
                loads.append(expr)
                return
            if type(expr) is PositionLoad:
                position_loads.append(expr)
                return
            if type(expr) is StagedRead:
                # The staged read's direct-Load view participates in the
                # access machinery exactly like the read it redirected, so
                # drivers, bounds, and raw emission match the unstaged
                # program byte-for-byte; complete_relayout redirects the
                # emitted value expression afterwards.
                view = self._staged_views.get(id(expr))
                if view is None:
                    _fail(
                        "unsupported_program_shape",
                        "a StagedRead outside the validated staging region "
                        "is not lowerable",
                    )
                loads.append(view)
                return
            if type(expr) is CursorValue:
                cursor_values.append(expr)
                return
            if type(expr) is BinaryExpr:
                walk(expr.lhs)
                walk(expr.rhs)
                return
            if type(expr) is IndexValue:
                _fail(
                    "unsupported_program_shape",
                    "coordinate values are not value expressions in the "
                    "migrated families",
                )
            _fail(
                "unsupported_program_shape",
                f"unsupported value expression {type(expr).__name__}",
            )

        if self.region is not None:
            # The producer's reduction value owns every input access; the
            # consumer's value is the workspace read, not a tensor access.
            assert self.producer_leaf is not None
            walk(self.producer_leaf.value)
        else:
            walk(self.leaf.value)  # type: ignore[attr-defined]
        seen: Set[SymbolId] = set()
        for load in loads:
            if load.tensor in seen:
                _fail(
                    "unsupported_repeated_operand",
                    f"input tensor {self.decls[load.tensor].name!r} is loaded "
                    "more than once; this target owns one physical "
                    "position chain per input",
                )
            seen.add(load.tensor)
        for position_load in position_loads:
            tensor, _, signature = self._validated_position_load_spine(
                position_load, require_unconditional=False
            )
            self._position_load_signatures[id(position_load)] = signature
            if tensor in seen:
                _fail(
                    "unsupported_repeated_operand",
                    f"input tensor "
                    f"{self.decls[tensor].name!r} is loaded "
                    "more than once; this target owns one physical "
                    "position chain per input",
                )
            seen.add(tensor)
        for cursor_value in cursor_values:
            loop_position = self.cursor_loops.get(cursor_value.cursor)
            if loop_position is None:
                _fail(
                    "unsupported_program_shape",
                    "a cursor value must read a nest loop cursor",
                )
            cursor = self._cursor_decl(cursor_value.cursor)
            if cursor.tensor in seen:
                _fail(
                    "unsupported_repeated_operand",
                    f"input tensor {self.decls[cursor.tensor].name!r} is read "
                    "more than once; this target owns one physical "
                    "position chain per input",
                )
            seen.add(cursor.tensor)
        return loads, cursor_values

    def _cursor_decl(self, cursor: CursorId) -> SparseCursorDecl:
        position = self.cursor_loops[cursor]
        for decl in self.loops[position].cursors:
            if decl.cursor == cursor:
                return decl
        raise AssertionError("unreachable")

    def _bound_position_owner(
        self, position: PositionId
    ) -> Optional[Tuple[SymbolId, int]]:
        """The (tensor, level) whose nest loop binds one position."""

        position_value = _stored_identity_value(position, PositionId)
        if position_value is None:
            return None
        # The snapshot is built by the complete binding walk before any
        # position-load consumer runs.  Construction is uninterrupted and
        # callback-free from that point; raw emission additionally proves the
        # graph and the frozen proxy unchanged before reaching this helper.
        bindings = self._bound_position_snapshot
        if type(bindings) is not MappingProxyType:
            _fail(
                "unsupported_program_shape",
                "the retained position-binding snapshot is malformed",
            )
        binding = bindings.get(position_value)
        if binding is None:
            return None
        tensor_value, level, _, _ = binding
        for symbol in self.decls:
            if _stored_identity_value(symbol, SymbolId) == tensor_value:
                return symbol, level
        return None

    def _validated_bound_position_bindings(
        self,
    ) -> Dict[int, Tuple[int, int, str, Optional[MergeMode]]]:
        """Read every position binding without invoking forged equality.

        Position loads depend on the tensor/level owner and, for merged loops,
        whether a binding can be absent.  Snapshot those primitive facts when
        the target is built.  Successful emission uses that exact read-only
        witness after the complete graph guard; a changed graph replays this
        stored-state walk to preserve its narrow diagnostic.  A forged
        position container or hostile ``__eq__`` therefore cannot escape the
        target boundary or silently retarget a load.
        """

        bindings: Dict[int, Tuple[int, int, str, Optional[MergeMode]]] = {}

        def state_of(value: object, expected: type, fields: Set[str]) -> Dict[str, Any]:
            if type(value) is not expected:
                _fail(
                    "unsupported_program_shape",
                    "a position-binding loop contains a malformed node",
                )
            state = object.__getattribute__(value, "__dict__")
            if (
                type(state) is not dict
                or any(type(key) is not str for key in state)
                or set(state) != fields
            ):
                _fail(
                    "unsupported_program_shape",
                    "a position-binding loop contains malformed stored state",
                )
            if _stored_identity_value(state["node_id"], LoopIRNodeId) is None:
                _fail(
                    "unsupported_program_shape",
                    "a position-binding loop contains a malformed node identity",
                )
            return state

        def cursor_owner(cursor: object) -> Tuple[int, int]:
            state = state_of(
                cursor,
                SparseCursorDecl,
                {"node_id", "cursor", "tensor", "level", "parent"},
            )
            if _stored_identity_value(state["cursor"], CursorId) is None:
                _fail(
                    "unsupported_program_shape",
                    "a position-binding loop has a malformed cursor identity",
                )
            tensor_value = _stored_identity_value(state["tensor"], SymbolId)
            level = state["level"]
            if tensor_value is None or type(level) is not int or level < 0:
                _fail(
                    "unsupported_program_shape",
                    "a position-binding loop has a malformed cursor owner",
                )
            return tensor_value, level

        def record(
            bound: object,
            cursor: object,
            kind: str,
            mode: Optional[MergeMode],
        ) -> None:
            position_value = _stored_identity_value(bound, PositionId)
            if position_value is None:
                _fail(
                    "unsupported_program_shape",
                    "a position-binding loop must bind exact position identities",
                )
            if position_value in bindings:
                _fail(
                    "unsupported_program_shape",
                    "a position identity may be bound by only one loop cursor",
                )
            tensor_value, level = cursor_owner(cursor)
            bindings[position_value] = (tensor_value, level, kind, mode)

        for loop in self.loops:
            if loop.kind is _SPARSE:
                state = state_of(
                    loop.node,
                    SparseFor,
                    {"node_id", "cursor", "position", "coord_index", "body"},
                )
                if len(loop.cursors) != 1 or state["cursor"] is not loop.cursors[0]:
                    _fail(
                        "unsupported_program_shape",
                        "a sparse loop's cursor changed after nest collection",
                    )
                record(state["position"], loop.cursors[0], _SPARSE, None)
                continue
            if loop.kind is _SPARSE_WINDOW:
                state = state_of(
                    loop.node,
                    SparseWindowFor,
                    {
                        "node_id",
                        "tile",
                        "cursor",
                        "position",
                        "coord_index",
                        "body",
                    },
                )
                if len(loop.cursors) != 1 or state["cursor"] is not loop.cursors[0]:
                    _fail(
                        "unsupported_program_shape",
                        "a sparse-window loop's cursor changed after nest collection",
                    )
                record(state["position"], loop.cursors[0], _SPARSE_WINDOW, None)
                continue
            if loop.kind is not _MERGED:
                continue
            state = state_of(
                loop.node,
                MergedSparseFor,
                {"node_id", "mode", "cursors", "coord_index", "body", "positions"},
            )
            mode = state["mode"]
            if mode not in (
                MergeMode.UNION,
                MergeMode.INTERSECTION,
                MergeMode.DENSE_UNION,
            ):
                _fail(
                    "unsupported_program_shape",
                    "a merged position-binding loop has a malformed merge mode",
                )
            cursors = state["cursors"]
            positions = state["positions"]
            if (
                type(cursors) is not tuple
                or len(cursors) != len(loop.cursors)
                or any(
                    actual is not retained
                    for actual, retained in zip(cursors, loop.cursors)
                )
                or type(positions) is not tuple
                or (positions and len(positions) != len(loop.cursors))
            ):
                _fail(
                    "unsupported_program_shape",
                    "a merged loop's position bindings changed after nest collection",
                )
            for cursor, bound in zip(loop.cursors, positions):
                if bound is not None:
                    record(bound, cursor, _MERGED, mode)
        return bindings

    def _validated_position_load_spine(
        self,
        load: PositionLoad,
        *,
        require_unconditional: bool,
    ) -> Tuple[
        SymbolId,
        Tuple[Tuple[int, IndexId], ...],
        Tuple[int, Tuple[Tuple[int, int], ...], int],
    ]:
        """Revalidate one physical load spine at the target boundary.

        Verification happens before target construction, but frozen LoopIR
        nodes remain forgeable through ``object.__setattr__``.  Read exact
        stored fields, bound the walk by the tensor rank, and re-check the
        tensor/level/coordinate linkage so a post-verification cycle or
        cross-owner substitution fails closed instead of hanging or emitting
        an access through another tensor's position.
        """

        def state_of(value: object, expected: type, fields: Set[str]) -> Dict[str, Any]:
            if type(value) is not expected:
                _fail(
                    "unsupported_program_shape",
                    "a position-load spine contains a malformed node",
                )
            stored = object.__getattribute__(value, "__dict__")
            if (
                type(stored) is not dict
                or any(type(key) is not str for key in stored)
                or set(stored) != fields
            ):
                _fail(
                    "unsupported_program_shape",
                    "a position-load spine contains malformed stored state",
                )
            if _stored_identity_value(stored["node_id"], LoopIRNodeId) is None:
                _fail(
                    "unsupported_program_shape",
                    "a position-load spine contains a malformed node identity",
                )
            return stored

        load_state = state_of(
            load, PositionLoad, {"node_id", "tensor", "position", "guard", "default"}
        )
        tensor = load_state["tensor"]
        tensor_value = _stored_identity_value(tensor, SymbolId)
        if (
            tensor_value is None
            or tensor not in self.decls
            or tensor_value not in self._program_input_values
        ):
            _fail(
                "unsupported_program_shape",
                "a position load must name one declared input tensor",
            )
        decl = self.decls[tensor]
        level = len(decl.levels) - 1
        expr = load_state["position"]
        seen: Set[int] = set()
        drivers: List[Tuple[int, IndexId]] = []
        driver_signature: List[Tuple[int, int]] = []

        while type(expr) is DensePosition:
            if id(expr) in seen or len(seen) >= len(decl.levels):
                _fail(
                    "unsupported_program_shape",
                    "a position-load spine must be finite and acyclic",
                )
            seen.add(id(expr))
            dense = state_of(
                expr,
                DensePosition,
                {"node_id", "tensor", "level", "parent", "coord"},
            )
            if (
                _stored_identity_value(dense["tensor"], SymbolId) != tensor_value
                or type(dense["level"]) is not int
                or dense["level"] != level
                or level < 0
                or decl.levels[level].kind is not LevelKind.DENSE
            ):
                _fail(
                    "unsupported_program_shape",
                    f"the position load of {decl.name!r} must descend its own "
                    "dense levels in storage order",
                )
            coordinate = state_of(dense["coord"], IndexValue, {"node_id", "index"})[
                "index"
            ]
            coordinate_value = _stored_identity_value(coordinate, IndexId)
            loop_dimensions = {
                dimension_value
                for loop in self.loops
                if _stored_identity_value(loop.index, IndexId) == coordinate_value
                for dimension_value in (
                    _stored_identity_value(loop.dimension, DimensionId),
                )
                if dimension_value is not None
            }
            if coordinate_value is None or len(loop_dimensions) != 1:
                _fail(
                    "unsupported_program_shape",
                    f"the level-{level} position coordinate of {decl.name!r} "
                    "must be a directly bound loop coordinate",
                )
            levels = decl.levels
            dimensions = decl.dimensions
            mode = levels[level].mode if 0 <= level < len(levels) else None
            expected_dimension = (
                _stored_identity_value(dimensions[mode], DimensionId)
                if type(levels) is tuple
                and type(dimensions) is tuple
                and type(mode) is int
                and 0 <= mode < len(dimensions)
                else None
            )
            if expected_dimension is None or loop_dimensions != {expected_dimension}:
                _fail(
                    "unsupported_program_shape",
                    f"the level-{level} position coordinate of {decl.name!r} "
                    "must belong to that level's logical dimension",
                )
            drivers.append((level, coordinate))
            driver_signature.append((level, coordinate_value))
            expr = dense["parent"]
            level -= 1

        position = state_of(expr, PositionValue, {"node_id", "position"})["position"]
        position_value = _stored_identity_value(position, PositionId)
        if position_value is None:
            _fail(
                "unsupported_program_shape",
                "a position load must ground at an exact bound position",
            )
        owner = self._bound_position_owner(position)
        if owner != (tensor, level):
            _fail(
                "unsupported_program_shape",
                f"the position load of {decl.name!r} must ground at the "
                f"bound position of its own level-{level} cursor",
            )
        guard = load_state["guard"]
        if guard is not None:
            # A guarded load grounds at the position its guard's merge binds:
            # the guard is the loaded tensor's cursor at the grounding level,
            # iterated by a UNION or DENSE_UNION merge.  The load runs only
            # where that cursor aligned, so the binding may be optional.
            guard_decl = self._cursor_decl(guard)
            binding = self._bound_position_snapshot.get(position_value)
            if (
                (guard_decl.tensor, guard_decl.level) != (tensor, level)
                or binding is None
                or binding[2] != _MERGED
                or binding[3] not in (MergeMode.UNION, MergeMode.DENSE_UNION)
            ):
                _fail(
                    "unsupported_program_shape",
                    f"the guarded position load of {decl.name!r} must ground "
                    "at the union-bound position of its guard cursor",
                )
        elif require_unconditional:
            # Raw emission has already proved both the complete program graph
            # and this exact read-only witness unchanged.  Rewalking every
            # loop binding for each merged alignment case would repeat the
            # same ownership proof several times in one uninterrupted call.
            bindings = self._bound_position_snapshot
            if type(bindings) is not MappingProxyType:
                _fail(
                    "unsupported_program_shape",
                    "the retained position-binding snapshot is malformed",
                )
            binding = bindings.get(position_value)
            if binding is None or (
                binding[2] == _MERGED
                and binding[3] in (MergeMode.UNION, MergeMode.DENSE_UNION)
            ):
                _fail(
                    "unsupported_program_shape",
                    "a merged-case position load must ground at an "
                    "unconditionally bound position; a UNION-bound position "
                    "carries no value at a one-sided coordinate",
                )
        return (
            tensor,
            tuple(drivers),
            (tensor_value, tuple(driver_signature), position_value),
        )

    def _compute_level_drivers(self) -> Dict[SymbolId, Dict[int, object]]:
        """Map every tensor's physical level to the loop index driving it."""

        drivers: Dict[SymbolId, Dict[int, object]] = {}

        def record(symbol: SymbolId, level: int, index: object, what: str) -> None:
            per_tensor = drivers.setdefault(symbol, {})
            known = per_tensor.get(level)
            if known is not None and known != index:
                _fail(
                    "unsupported_program_shape",
                    f"{what} drives level {level} of "
                    f"{self.decls[symbol].name!r} with conflicting loop "
                    "coordinates",
                )
            if index not in self.loop_positions:
                _fail(
                    "unsupported_program_shape",
                    "access coordinates must be nest loop variables",
                )
            per_tensor[level] = index

        def record_parent_chain(cursor: SparseCursorDecl) -> None:
            parent: Expr = cursor.parent
            level = cursor.level - 1
            while True:
                if type(parent) is RootPosition:
                    if level != -1:
                        _fail(
                            "unsupported_program_shape",
                            "a cursor parent chain must ground at the root "
                            "below level 0",
                        )
                    return
                if type(parent) is PositionValue:
                    # A compressed parent level: the chain grounds at the
                    # bound position of this tensor's own parent-level
                    # cursor (single or merged), whose loop already records
                    # that level's driver.
                    owner = self._bound_position_owner(
                        cast(PositionValue, parent).position
                    )
                    if owner != (cursor.tensor, level):
                        _fail(
                            "unsupported_program_shape",
                            "cursor parent chains must ground at the bound "
                            "position of the same tensor's parent level",
                        )
                    return
                if type(parent) is DensePosition:
                    if parent.tensor != cursor.tensor or parent.level != level:
                        _fail(
                            "unsupported_program_shape",
                            "cursor parent chains must walk this tensor's "
                            "levels in order",
                        )
                    coord = self._index_of(
                        parent.coord,
                        f"the level-{level} parent coordinate of "
                        f"{self.decls[cursor.tensor].name!r}",
                    )
                    record(
                        cursor.tensor,
                        level,
                        coord,
                        "a cursor parent chain",
                    )
                    parent = parent.parent
                    level -= 1
                    continue
                _fail(
                    "unsupported_program_shape",
                    "cursor parents must be dense-position chains over the "
                    "root in the migrated families",
                )

        def record_position_load(load: PositionLoad) -> None:
            """One dense spine descending the loaded tensor's own levels.

            The spine walks from the value-bearing leaf upward through
            contiguous DENSE levels and must ground at the bound position of
            this tensor's own single-cursor sparse loop; every spine level's
            coordinate drives that physical level exactly like a coordinate
            load's logical index does.
            """

            tensor, drivers, signature = self._validated_position_load_spine(
                load, require_unconditional=False
            )
            expected_signature = self._position_load_signatures.get(id(load))
            if expected_signature is None or signature != expected_signature:
                _fail(
                    "unsupported_program_shape",
                    "a position load changed after target construction",
                )
            for level, coord in drivers:
                record(tensor, level, coord, "a position-load spine")

        for load in self.loads:
            # Load indices are logical mode order by contract; level
            # ``level`` is driven by the logical coordinate it stores.
            decl = self.decls[load.tensor]
            for level, level_decl in enumerate(decl.levels):
                index = load.indices[level_decl.mode]
                bound = self._index_of(index, f"access of {decl.name!r}")
                record(load.tensor, level, bound, "a coordinate load")
        for position_load in self.position_loads:
            record_position_load(position_load)
        for position, loop in enumerate(self.loops):
            for cursor in loop.cursors:
                record(cursor.tensor, cursor.level, loop.index, "a sparse loop")
                record_parent_chain(cursor)
        for level, index in enumerate(self._result_storage_indices()):
            bound = self._index_of(index, f"access of {self.result_decl.name!r}")
            record(self.result_symbol, level, bound, "the result access")
        return drivers

    def _leaf_indices(self) -> Tuple[Expr, ...]:
        if type(self.leaf) is AppendEntry:
            return self.leaf.coords
        return self.leaf.indices  # type: ignore[attr-defined]

    def _result_storage_indices(self) -> Tuple[Expr, ...]:
        """Return the result access coordinates in physical level order."""

        logical = self._leaf_indices()
        return tuple(logical[level.mode] for level in self.result_decl.levels)

    def _validate_access_orders(self) -> None:
        for symbol, per_tensor in self.level_drivers.items():
            decl = self.decls[symbol]
            if sorted(per_tensor) != list(range(len(decl.levels))):
                _fail(
                    "unsupported_program_shape",
                    f"tensor {decl.name!r} has levels with no driving loop "
                    "coordinate",
                )
            positions = [
                self.loop_positions[per_tensor[level]]
                for level in range(len(decl.levels))
            ]
            if len(set(positions)) != len(positions):
                _fail(
                    "unsupported_loop_order",
                    f"tensor {decl.name!r} storage order "
                    "conflicts with the loop nest order",
                )
            if positions != sorted(positions) and not self._coordinate_addressed(
                symbol
            ):
                # Only an all-dense tensor is addressed by its coordinates
                # alone (see ``_dense_resolve_index``); a compressed level
                # needs its parent's position bound before its loop starts.
                _fail(
                    "unsupported_loop_order",
                    f"tensor {decl.name!r} storage order "
                    "conflicts with the loop nest order",
                )
        leaf_indices = self._leaf_indices()
        leaf_index_ids = [
            self._index_of(index, "the result access") for index in leaf_indices
        ]
        if type(self.leaf) is AppendEntry:
            nest_ids = [loop.index for loop in self.loops]
            if leaf_index_ids != nest_ids:
                _fail(
                    "unsupported_program_shape",
                    "ordered sparse assembly requires the nest loops to be "
                    "exactly the appended coordinates, in order",
                )
        elif type(self.leaf) is Store and any(
            loop.kind is _MERGED for loop in self.loops
        ):
            if set(leaf_index_ids) != {loop.index for loop in self.loops}:
                _fail(
                    "unsupported_program_shape",
                    "a merged store must write every nest coordinate",
                )
        # Inputs not read by the leaf value cannot anchor a position chain.
        read_symbols = {load.tensor for load in self.loads} | {
            self._cursor_decl(cursor_value.cursor).tensor
            for cursor_value in self.cursor_values
        }
        for symbol in self._input_symbols:
            if symbol not in read_symbols and self.decls[symbol].levels:
                if symbol not in self.level_drivers:
                    _fail(
                        "unsupported_program_shape",
                        f"input {self.decls[symbol].name!r} is never read",
                    )

    def _validate_loop_variable_names(self) -> None:
        """Reject distinct coordinates that the target would spell alike.

        LoopIR dimensions identify coordinate domains, not loop binders: two
        distinct logical indices may legally iterate the same dimension.
        This C++ target currently derives a loop variable's spelling from the
        dimension display name, however, so lowering both indices would
        silently shadow one coordinate with the other.  The outer/inner nodes
        of one affine split remain legal because they share the same logical
        ``IndexId`` after normalization through ``_loop_logical_index``.
        """

        index_by_dimension: Dict[DimensionId, object] = {}
        for loop in self.loops:
            logical_index = self._loop_logical_index(loop)
            known = index_by_dimension.get(loop.dimension)
            if known is None:
                index_by_dimension[loop.dimension] = logical_index
                continue
            if known != logical_index:
                name = self.dimension_names[loop.dimension]
                _fail(
                    "generated_name_collision",
                    f"distinct logical loop coordinates share dimension "
                    f"{name!r}; this target would spell both C++ variables "
                    f"as {name!r}",
                )

    # -- emission ------------------------------------------------------------

    def _loop_var_name(self, loop: _Loop) -> str:
        return self.dimension_names[loop.dimension]

    def _access_id(self, symbol: SymbolId) -> AccessId:
        known = self._access_ids.get(symbol)
        if known is None:
            known = new_access_id()
            self._access_ids[symbol] = known
        return known

    def _input_metadata(self, symbol: SymbolId) -> llir.TensorAccessMetadata:
        decl = self.decls[symbol]
        # A rank-0 tensor has no level for a loop to drive: its access names no index.
        per_tensor = self.level_drivers[symbol] if decl.levels else {}
        logical_indices: List[Optional[IndexId]] = [None] * len(decl.levels)
        for level, level_decl in enumerate(decl.levels):
            logical_indices[level_decl.mode] = cast(IndexId, per_tensor[level])
        if any(index_id is None for index_id in logical_indices):
            _fail(
                "unsupported_program_shape",
                f"tensor {decl.name!r} has incomplete logical access metadata",
            )
        return _detach_tensor_access_metadata(
            llir.TensorAccessMetadata(
                access_id=self._access_id(symbol),
                tensor_id=symbol,
                index_ids=cast(Tuple[IndexId, ...], tuple(logical_indices)),
                role=llir.TensorAccessRole.INPUT_READ,
            )
        )

    def _result_metadata(self) -> llir.TensorAccessMetadata:
        return _detach_tensor_access_metadata(
            llir.TensorAccessMetadata(
                access_id=self._access_id(self.result_symbol),
                tensor_id=self.result_symbol,
                index_ids=tuple(
                    self._index_of(index, "store index")  # type: ignore[misc]
                    for index in self._leaf_indices()
                ),
                role=llir.TensorAccessRole.RESULT_WRITE,
            ),
        )

    def _result_value_position(self, levels: int) -> llir.Expr:
        """Where the result value is written, below ``levels`` resolved levels.

        ``p{R}{levels - 1}``, the position the last resolved level computed.  A rank-0
        result has no level and holds one value, at position 0: the root of its
        (empty) level tree.
        """

        if not levels:
            return llir.Literal(value=0, data_type=llir.DataType.INT64)
        return llir.Var(
            name=f"p{self.result_decl.name}{levels - 1}",
            type=llir.DataType.INT64,
        )

    def _result_storage(
        self, *references: ResultStorageTriple
    ) -> llir.ResultStorageMetadata:
        """This result's statement marker, over the storage references given.

        A marker describes the references in the statement's OWN expression
        fields -- its target, its index, its value, its call arguments and its
        condition -- and not those in a nested statement body.  A nested
        statement carries its own marker, so the position-boundary conditional
        marks only the ``{R}{L}_pos`` read in its condition while the append in
        its ``then_body`` marks its own coordinate write.  Without that rule two
        markers would describe one reference and neither could be checked.
        """

        return _result_storage_marker(self.result_symbol, *references)

    def _loop_logical_index(self, loop: _Loop) -> object:
        if loop.kind in (_TILE_OUTER, _TILE_INNER, _PANEL_OUTER):
            return loop.node.index
        return loop.index

    def _operand_absent_here(self, symbol: SymbolId, level: int) -> bool:
        """Whether the entry a dense level hangs from is known to be absent.

        A dense level's position is arithmetic on the position of the nearest
        stored level above it.  Inside a union's alignment case, tail loop or
        one-operand drain the emission knows which of the union's cursors
        aligned; when the cursor of that stored level did not, the operand
        stores no entry there and the dense level has no position.  Every
        reader of the position consults the same cursor: a guarded load folds
        to its default (``_guard_alignment``) and a child stream becomes the
        empty segment (``_segment_bound``), so nothing in the case reads it,
        and a one-operand drain does not declare the position it would be
        computed from at all.  The legacy iteration lattice likewise resolves
        a dense level only for the operands of the lattice point it emits.

        Only the nearest stored level decides.  A cursor further up that did
        not align leaves the cursors below it iterating the empty segment,
        and the positions under those are still declared and read there.
        """

        decl = self.decls[symbol]
        stored = level - 1
        while stored >= 0 and decl.levels[stored].kind is LevelKind.DENSE:
            stored -= 1
        if stored < 0:
            return False
        for cursor, aligned in getattr(self, "_alignment_override", {}).items():
            if aligned:
                continue
            owner = self._cursor_decl(cursor)
            if owner.tensor == symbol and owner.level == stored:
                return True
        return False

    def _input_bound_var(self, loop: _Loop) -> Optional[llir.Var]:
        """The extent of the first input storing this loop's dimension densely.

        An operand absent in the current union case (``_operand_absent_here``)
        is passed over, so a loop that drains one operand is bounded by that
        operand's own extent, as the legacy lattice spells it.  When every
        such operand is absent the first one's extent is the bound: the
        extents of one dimension are equal, and the argument is always in
        scope.
        """

        lookup = self._loop_logical_index(loop)
        absent: Optional[llir.Var] = None
        for symbol in self._input_symbols:
            decl = self.decls[symbol]
            per_tensor = self.level_drivers.get(symbol, {})
            for level in range(len(decl.levels)):
                if (
                    per_tensor.get(level) == lookup
                    and decl.levels[level].kind is LevelKind.DENSE
                ):
                    bound = llir.Var(
                        name=f"{decl.name}{level}_size", type=llir.DataType.INT64
                    )
                    if not self._operand_absent_here(symbol, level):
                        return bound
                    if absent is None:
                        absent = bound
        return absent

    def _loop_bound_var(self, loop: _Loop) -> llir.Var:
        bound = self._input_bound_var(loop)
        if bound is not None:
            return bound
        lookup = self._loop_logical_index(loop)
        for level, index in enumerate(self._result_storage_indices()):
            if self._index_of(index, "store index") == lookup:
                return llir.Var(
                    name=f"{self.result_decl.name}{level}_size",
                    type=llir.DataType.INT64,
                )
        _fail("unsupported_program_shape", "a loop variable is never used")
        raise AssertionError("unreachable")

    def _tile_bound_var(self, loop: _Loop) -> llir.Var:
        """The dimension-size spelling that bounds one affine split.

        The legacy lattice resolves this bound from the first dense access
        containing the split variable — inputs first, and the result access
        for a broadcast coordinate the result alone drives.  That is exactly
        the shared loop-bound policy, so the origin loop's bound, the point
        loop's overshoot guard, and the derived parallel trip count all use
        one spelling.
        """

        return self._loop_bound_var(loop)

    def _position_init(
        self,
        tensor_name: str,
        level: int,
        loop: _Loop,
        result_chain: bool = False,
    ) -> llir.VarInit:
        loop_var = llir.Var(name=self._loop_var_name(loop), type=llir.DataType.INT64)
        if level == 0:
            value: llir.Expr = loop_var
        elif result_chain and self.sparse_program:
            # The legacy sparse lowering builds result position chains with
            # plain binary nodes; input chains keep the Add/Mul forms.  The
            # rendered C++ is identical either way — this mirrors the legacy
            # raw statements exactly so every managed pass sees the same
            # tree shapes it sees on the legacy path.
            value = llir.BinOp(
                op="+",
                left=llir.BinOp(
                    op="*",
                    left=llir.Var(
                        name=f"p{tensor_name}{level - 1}",
                        type=llir.DataType.INT,
                    ),
                    right=llir.Var(
                        name=f"{tensor_name}{level}_size",
                        type=llir.DataType.INT,
                    ),
                ),
                right=llir.Var(name=self._loop_var_name(loop), type=llir.DataType.INT),
            )
        else:
            value = llir.Add(
                left=llir.Mul(
                    left=llir.Var(
                        name=f"p{tensor_name}{level - 1}",
                        type=llir.DataType.INT64,
                    ),
                    right=llir.Var(
                        name=f"{tensor_name}{level}_size",
                        type=llir.DataType.INT64,
                    ),
                ),
                right=loop_var,
            )
        return llir.VarInit(
            var=llir.Var(name=f"p{tensor_name}{level}", type=llir.DataType.INT),
            value=value,
        )

    def _coordinate_addressed(self, symbol: SymbolId) -> bool:
        """Whether every level position of ``symbol`` is computed here.

        An all-dense tensor's positions are its coordinates folded through
        the level extents, so this target can place them wherever the loops
        bind those coordinates, and a workspace region's copy-out places the
        result's the same way (``_lower_workspace_consumer``).  A result
        written through a panel, a staged relayout or a heap tile has
        positions that completion places, in storage order.
        """

        if not all(
            level.kind is LevelKind.DENSE for level in self.decls[symbol].levels
        ):
            return False
        if symbol != self.result_symbol:
            return True
        return self.panel is None and self.relayout is None and self.result_tile is None

    def _dense_resolve_index(self, symbol: SymbolId, level: int) -> object:
        """The loop coordinate at which a dense level's position resolves.

        ``p{level} = p{level - 1} * size{level} + coordinate`` needs the
        level's own coordinate and its parent's position, so it resolves in
        the innermost of the loops driving levels ``0..level``.  When the
        loops visit the tensor in storage order that is the level's own
        driver, so every such program resolves where it always has; an
        all-dense tensor visited out of storage order resolves each level
        where the last coordinate it needs is bound.
        """

        per_tensor = self.level_drivers.get(symbol, {})
        own = per_tensor.get(level)
        if not self._coordinate_addressed(symbol):
            return own
        drivers = [per_tensor.get(parent) for parent in range(level + 1)]
        if any(driver not in self.loop_positions for driver in drivers):
            return own
        return max(drivers, key=lambda driver: self.loop_positions[driver])

    def _coordinate_loop(self, symbol: SymbolId, level: int, loop: _Loop) -> _Loop:
        """The loop binding ``level``'s coordinate, for a resolve at ``loop``.

        Resolved below its own loop (``_dense_resolve_index``), a level's
        coordinate is still its own driving loop's variable.
        """

        own = self.level_drivers[symbol][level]
        if own == loop.index:
            return loop
        return self.loops[self.loop_positions[own]]

    def _input_resolves_at(self, loop: _Loop) -> List[llir.Stmt]:
        """The dense input positions that resolve in ``loop``'s body.

        An operand absent in the current union case has no position to
        resolve (``_operand_absent_here``), and nothing in the case reads it.
        """

        stmts: List[llir.Stmt] = []
        for symbol in self._input_symbols:
            decl = self.decls[symbol]
            for level in range(len(decl.levels)):
                if self._dense_resolve_index(symbol, level) != loop.index:
                    continue
                if decl.levels[level].kind is not LevelKind.DENSE:
                    continue
                if self._operand_absent_here(symbol, level):
                    continue
                stmts.append(
                    self._position_init(
                        decl.name, level, self._coordinate_loop(symbol, level, loop)
                    )
                )
        return stmts

    def _result_resolves_at(self, loop: _Loop) -> List[llir.Stmt]:
        stmts: List[llir.Stmt] = []
        if (
            self.region is not None
            and self.loop_positions.get(loop.index, -1) >= self.region_start
        ):
            # Result positions driven by the split coordinate belong to the
            # synthesized consumer loop, never to the producer chain —
            # exactly where the legacy consumer lowering resolves them.
            return stmts
        symbol = self.result_symbol
        for level in range(len(self.result_decl.levels)):
            if self._dense_resolve_index(symbol, level) != loop.index:
                continue
            if self.result_decl.levels[level].kind is not LevelKind.DENSE:
                continue
            stmts.append(
                self._position_init(
                    self.result_decl.name,
                    level,
                    self._coordinate_loop(symbol, level, loop),
                    result_chain=True,
                )
            )
        return stmts

    def _lower_value(self, expr: Expr) -> llir.Expr:
        if type(expr) is StagedRead:
            view = self._staged_views.get(id(expr))
            if view is None:
                _fail(
                    "unsupported_program_shape",
                    "a StagedRead outside the validated staging region is "
                    "not lowerable",
                )
            lowered = self._lower_value(view)
            if type(lowered) is not llir.ArrayAccess:
                _fail(
                    "unsupported_program_shape",
                    "the staged operand must lower to one direct array access",
                )
            if self._staged_access_snapshot is not None:
                _fail(
                    "unsupported_program_shape",
                    "the staged operand was lowered more than once",
                )
            snapshot = LLIRRewriter(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="snapshot_relayout_operand_access",
                )
            ).rewrite(lowered)
            if type(snapshot) is not llir.ArrayAccess:
                _fail(
                    "unsupported_program_shape",
                    "the staged operand snapshot did not remain an array access",
                )
            metadata = snapshot.tensor_access
            if type(metadata) is not llir.TensorAccessMetadata:
                _fail(
                    "unsupported_program_shape",
                    "the staged operand snapshot did not retain typed access "
                    "metadata",
                )
            # LLIRRewriter detaches nodes, but intentionally preserves the
            # frozen provenance value object.  Rebuild every identity as a
            # separate value so an in-place forged metadata mutation after
            # the managed passes cannot also mutate this review boundary's
            # supposedly detached snapshot.
            detached_metadata = _detach_tensor_access_metadata(metadata)
            self._staged_access_snapshot = llir.ArrayAccess(
                array=snapshot.array,
                index=snapshot.index,
                tensor_access=detached_metadata,
            )
            return lowered
        if type(expr) is Load:
            decl = self.decls[expr.tensor]
            torch_dtype = _SCALAR_TO_TORCH[decl.dtype]
            if not expr.indices:
                # A rank-0 tensor holds one value, at position 0: the root of
                # its (empty) level tree.
                return llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{decl.name}_val",
                        type=_value_pointer_type(torch_dtype),
                    ),
                    index=llir.Literal(value=0, data_type=llir.DataType.INT64),
                    tensor_access=self._input_metadata(expr.tensor),
                )
            if len(expr.indices) == 1:
                bound = self._index_of(expr.indices[0], "load index")
                position = self.loops[self.loop_positions[bound]]
                physical_index = self._loop_var_name(position)
            else:
                physical_index = f"p{decl.name}{len(expr.indices) - 1}"
            return llir.ArrayAccess(
                array=llir.Var(
                    name=f"{decl.name}_val",
                    type=_value_pointer_type(torch_dtype),
                ),
                index=llir.Var(name=physical_index, type=llir.DataType.INT),
                tensor_access=self._input_metadata(expr.tensor),
            )
        if _reads_guarded_load(expr):
            # Outside a case that fixes a guard's alignment, a guarded read
            # is selected by its guard's runtime alignment test; where the
            # alignment is known false the read is the additive identity and
            # drops out of the sum.  A united cursor's own value has no
            # runtime-selected form here, so its alignment must be known.
            self._require_known_cursor_alignment(expr)
            folded = self._merged_case_value(expr, set())
            return llir.Literal(0, llir.DataType.INT) if folded is None else folded
        if type(expr) is PositionLoad:
            # The value-bearing leaf position variable is the resolved end
            # of the load's validated dense spine (``p{name}{leaf}``), or
            # the cursor position itself when the spine is empty.
            decl = self.decls[expr.tensor]
            torch_dtype = _SCALAR_TO_TORCH[decl.dtype]
            return llir.ArrayAccess(
                array=llir.Var(
                    name=f"{decl.name}_val",
                    type=_value_pointer_type(torch_dtype),
                ),
                index=llir.Var(
                    name=f"p{decl.name}{len(decl.levels) - 1}",
                    type=llir.DataType.INT,
                ),
                tensor_access=self._input_metadata(expr.tensor),
            )
        if type(expr) is CursorValue:
            cursor = self._cursor_decl(expr.cursor)
            loop = self.loops[self.cursor_loops[expr.cursor]]
            if loop.kind not in (_SPARSE, _SPARSE_WINDOW) and not (
                loop.kind is _MERGED
                and cast(MergedSparseFor, loop.node).mode is MergeMode.INTERSECTION
            ):
                # An intersection's body runs only in its one case, where
                # every cursor sits at the agreed coordinate, so a value read
                # below it is the plain read at the cursor's position.  A
                # union's cursor may be absent, and is lowered per case.
                _fail(
                    "unsupported_program_shape",
                    "merged cursor values are lowered per alignment case, "
                    "not as direct value expressions",
                )
            decl = self.decls[cursor.tensor]
            torch_dtype = _SCALAR_TO_TORCH[decl.dtype]
            return llir.ArrayAccess(
                array=llir.Var(
                    name=f"{decl.name}_val",
                    type=_value_pointer_type(torch_dtype),
                ),
                index=llir.Var(
                    name=f"p{decl.name}{cursor.level}", type=llir.DataType.INT
                ),
                tensor_access=self._input_metadata(cursor.tensor),
            )
        if type(expr) is BinaryExpr:
            return llir.BinOp(
                op=_BINARY_TO_CXX[expr.op],
                left=self._lower_value(expr.lhs),
                right=self._lower_value(expr.rhs),
            )
        _fail(
            "unsupported_program_shape",
            f"unsupported value expression {type(expr).__name__}",
        )
        raise AssertionError("unreachable")

    def _lower_leaf(self) -> List[llir.Stmt]:
        if self.region is not None:
            # The producer chain's leaf: ``wksp[k_in] += <value>;`` exactly
            # as the legacy dense-workspace TensorAssign lowering emits it
            # (untyped array symbol, no access metadata).
            assert self.producer_leaf is not None
            assert self.consumer_point is not None
            name = self.dimension_names[self.consumer_point.dimension]
            return [
                llir.Assign(
                    var=llir.ArrayAccess(
                        array=llir.Var(
                            name=self.region.workspace.name,
                            type=llir.DataType.NO_TYPE,
                        ),
                        index=llir.Var(
                            name=f"{name}_in",
                            type=llir.DataType.INT64,
                        ),
                    ),
                    value=self._lower_value(self.producer_leaf.value),
                    op=llir.AssignOp.ADD_ASSIGN,
                )
            ]
        leaf = self.leaf
        leaf_indices = leaf.indices  # type: ignore[attr-defined]
        rhs = self._lower_value(leaf.value)  # type: ignore[attr-defined]
        target = llir.ArrayAccess(
            array=llir.Var(
                name=f"{self.result_decl.name}_values",
                type=llir.DataType.NO_TYPE,
            ),
            index=self._result_value_position(len(leaf_indices)),
            tensor_access=self._result_metadata(),
        )
        if self._tiled_leaf is not None:
            if self._tiled_write_snapshot is not None:
                _fail(
                    "unsupported_program_shape",
                    "the compacted result write was lowered more than once",
                )
            snapshot = LLIRRewriter(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="snapshot_result_tile_write",
                )
            ).rewrite(target)
            if type(snapshot) is not llir.ArrayAccess:
                _fail(
                    "unsupported_program_shape",
                    "the compacted result snapshot did not remain an array " "access",
                )
            metadata = snapshot.tensor_access
            if type(metadata) is not llir.TensorAccessMetadata:
                _fail(
                    "unsupported_program_shape",
                    "the compacted result snapshot did not retain typed "
                    "access metadata",
                )
            # LLIRRewriter detaches nodes but intentionally preserves the
            # frozen provenance value object; rebuild every identity as a
            # separate value so an in-place forged metadata mutation after
            # the managed passes cannot also mutate this detached snapshot
            # (the reviewed relayout boundary's discipline).
            detached_metadata = _detach_tensor_access_metadata(metadata)
            self._tiled_write_snapshot = llir.ArrayAccess(
                array=snapshot.array,
                index=snapshot.index,
                tensor_access=detached_metadata,
            )
        # The one statement in the census that ALREADY carries a marker: its
        # ``ArrayAccess`` target holds ``RESULT_WRITE`` access provenance, above.
        # The statement marker is not a duplicate of that fact -- the access
        # marker says which ELEMENT is written and carries the index identities,
        # this says which storage VECTOR the statement names -- and neither is
        # derivable from the other.  ``result_write_pass`` refuses the two if
        # they name different tensors, which is what makes the pair a check
        # rather than two places to put one fact.
        value_write = self._result_storage((RESULT_VALUES, None, STORAGE_WRITE))
        if type(leaf) is StoreReduce:
            return [
                llir.Assign(
                    var=target,
                    value=rhs,
                    op=llir.AssignOp.ADD_ASSIGN,
                    result_storage=value_write,
                )
            ]
        return [llir.Assign(var=target, value=rhs, result_storage=value_write)]

    # -- merged-loop case machinery -------------------------------------------

    def _require_unconditional_position_load(self, load: PositionLoad) -> None:
        """Refuse a merged-case position load over an optional position.

        :class:`PositionLoad` deliberately carries no merge-alignment or
        default semantics -- the node contract reserves those for
        :class:`CursorValue` -- so partially evaluating one for a
        cursor-alignment case is sound only when the position it grounds at
        is bound unconditionally.  ``SparseFor``/``SparseWindowFor`` bindings
        and INTERSECTION merges always bind; a UNION merge's binding is
        optional at a one-sided coordinate, where the loaded tensor owns no
        value-bearing position at all.  The verifier's position typing
        already refuses to type a UNION-bound position for a position-load
        spine; this is the owning target's independent check.
        """

        tensor, drivers, signature = self._validated_position_load_spine(
            load, require_unconditional=True
        )
        if self._position_load_signatures.get(id(load)) != signature:
            _fail(
                "unsupported_program_shape",
                "a position load changed after target construction",
            )
        expected = self.level_drivers.get(tensor, {})
        if any(expected.get(level) != coordinate for level, coordinate in drivers):
            _fail(
                "unsupported_program_shape",
                "a position-load spine changed after target construction",
            )

    def _require_known_cursor_alignment(self, expr: Expr) -> None:
        """Fail closed on a united cursor read whose alignment is unknown."""

        if type(expr) is BinaryExpr:
            self._require_known_cursor_alignment(expr.lhs)
            self._require_known_cursor_alignment(expr.rhs)
            return
        if type(expr) is not CursorValue or self._always_aligned_here(expr.cursor):
            return
        if getattr(self, "_alignment_override", {}).get(expr.cursor) is None:
            _fail(
                "unsupported_union_dense_descent",
                "a united cursor's value beside a guarded dense read is "
                "lowered only inside an alignment case of its merge",
            )

    def _guard_alignment(
        self, guard: CursorId, aligned: Set[CursorId]
    ) -> "llir.Expr | bool":
        """Whether a united cursor is aligned where the leaf runs.

        A constant where the emission already knows it (the cursor is one of
        the current case's aligned cursors, or an enclosing case fixed its
        alignment); otherwise the emitted test ``x_T == x`` of the merge
        that iterates it.
        """

        if guard in aligned or self._always_aligned_here(guard):
            return True
        override = getattr(self, "_alignment_override", {}).get(guard)
        if override is not None:
            return bool(override)
        loop = self.loops[self.cursor_loops[guard]]
        owner = next(c for c in loop.cursors if c.cursor == guard)
        return llir.BinOp(
            op="==",
            left=llir.Var(
                name=self._merged_coordinate_name(loop, owner),
                type=llir.DataType.INT,
            ),
            right=llir.Var(name=self._loop_var_name(loop), type=llir.DataType.INT),
        )

    def _merged_case_value(
        self, expr: Expr, aligned: Set[CursorId]
    ) -> Optional[llir.Expr]:
        """Partially evaluate the leaf value for one cursor-alignment case.

        Returns ``None`` when the case value folds to the additive identity
        (nothing is emitted for that case, exactly as the legacy iteration
        lattice drops it).

        A :class:`PositionLoad` reads through the loaded tensor's own
        validated dense spine rather than through a merge cursor, so it is
        case-invariant -- but only when its grounding position is bound
        unconditionally, which
        :meth:`_require_unconditional_position_load` enforces.
        """

        if type(expr) is CursorValue:
            cursor = self._cursor_decl(expr.cursor)
            if expr.cursor in aligned or self._always_aligned_here(expr.cursor):
                decl = self.decls[cursor.tensor]
                torch_dtype = _SCALAR_TO_TORCH[decl.dtype]
                return llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{decl.name}_val",
                        type=_value_pointer_type(torch_dtype),
                    ),
                    index=llir.Var(
                        name=f"p{decl.name}{cursor.level}",
                        type=llir.DataType.INT,
                    ),
                    tensor_access=self._input_metadata(cursor.tensor),
                )
            default = expr.default
            if not _is_additive_identity(default):
                _fail(
                    "unsupported_union_default",
                    "the migrated UNION families require the additive "
                    "identity (0.0, or 0 in an integer program) as the "
                    "unaligned-cursor default",
                )
            return None
        if type(expr) is Load:
            return self._lower_value(expr)
        if type(expr) is PositionLoad and expr.guard is not None:
            load = cast(PositionLoad, expr)
            self._validated_position_load_spine(load, require_unconditional=False)
            default = load.default
            if not _is_additive_identity(default):
                _fail(
                    "unsupported_union_default",
                    "the migrated UNION families require the additive "
                    "identity (0.0, or 0 in an integer program) as the "
                    "unaligned-guard default",
                )
            alignment = self._guard_alignment(cast(CursorId, load.guard), aligned)
            if alignment is False:
                return None
            read = self._lower_value(replace(load, guard=None, default=None))
            if alignment is True:
                return read
            # The integer zero takes the read's floating type under C++'s
            # usual arithmetic conversions, so a float32 sum stays float32.
            return llir.Select(
                cond=cast(llir.Expr, alignment),
                when_true=read,
                when_false=llir.Literal(0, llir.DataType.INT),
            )
        if type(expr) is PositionLoad:
            self._require_unconditional_position_load(cast(PositionLoad, expr))
            return self._lower_value(expr)
        if type(expr) is BinaryExpr:
            left = self._merged_case_value(expr.lhs, aligned)
            right = self._merged_case_value(expr.rhs, aligned)
            if expr.op is BinaryOp.ADD:
                if left is None:
                    return right
                if right is None:
                    return left
                return llir.BinOp(op="+", left=left, right=right)
            if expr.op is BinaryOp.MUL:
                if left is None or right is None:
                    return None
                return llir.BinOp(op="*", left=left, right=right)
            _fail(
                "unsupported_program_shape",
                "subtraction over merged sparse operands is outside the "
                "migrated families",
            )
        _fail(
            "unsupported_program_shape",
            f"unsupported merged value expression {type(expr).__name__}",
        )
        raise AssertionError("unreachable")

    def _always_aligned_here(self, cursor_id: CursorId) -> bool:
        """Whether a cursor bound by an enclosing loop is aligned in its body.

        A merge's case names only that merge's own aligned cursors, but a
        leaf value may read a cursor an enclosing loop bound: MTTKRP's
        ``value(A)`` at A's last level, read inside the merge over ``r``.
        A single-cursor loop's cursor and an intersection's cursors sit on
        the loop's coordinate for the whole body, so the value is the one at
        their position.  A union's cursor is aligned only in some cases, so
        it is never answered here; the caller falls back to its default.
        """

        for loop in self.loops:
            if loop.kind is _SPARSE and any(
                cursor.cursor == cursor_id for cursor in loop.cursors
            ):
                return True
            if loop.kind is _MERGED:
                node = cast(MergedSparseFor, loop.node)
                if node.mode is MergeMode.INTERSECTION and any(
                    cursor.cursor == cursor_id for cursor in node.cursors
                ):
                    return True
        return False

    def _merged_case_stmts(
        self, loop: _Loop, aligned: Set[CursorId]
    ) -> Optional[List[llir.Stmt]]:
        if (
            type(self) is _TargetLowering
            and self.loop_positions.get(loop.index, len(self.loops) - 1)
            != len(self.loops) - 1
        ):
            # A merge above the innermost loop of a dense result's nest: an
            # intersection (``_dense_result_merged_nest``) whose one case
            # descends into the child loop with every cursor aligned, or a
            # dense union split for a guarded read, each of whose cases
            # descends with its cursors' alignment fixed by the caller.
            if cast(MergedSparseFor, loop.node).mode is MergeMode.DENSE_UNION:
                return self._loop_children(self.loop_positions[loop.index])
            if aligned != {cursor.cursor for cursor in loop.cursors}:
                return None
            return self._loop_children(self.loop_positions[loop.index])
        value = self._merged_case_value(
            self.leaf.value, aligned  # type: ignore[attr-defined]
        )
        if value is None:
            return None
        dimension_name = self._loop_var_name(loop)
        result_name = self.result_decl.name
        leaf_level = len(self.result_decl.levels) - 1
        target = llir.ArrayAccess(
            array=llir.Var(
                name=f"{result_name}_values",
                type=llir.DataType.NO_TYPE,
            ),
            index=self._result_value_position(leaf_level + 1),
            tensor_access=self._result_metadata(),
        )
        stmts: List[llir.Stmt] = [
            llir.Assign(
                var=target,
                value=value,
                # A summed merged loop, or a merge binding a result coordinate
                # under ADD, accumulates like the unmerged leaf does.
                op=(
                    llir.AssignOp.ADD_ASSIGN
                    if type(self.leaf) is StoreReduce
                    else llir.AssignOp.ASSIGN
                ),
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
            )
        ]
        if type(self.leaf) is AppendEntry:
            stmts.append(llir.Comment("Set coordinates"))
            stmts.append(
                llir.Assign(
                    var=llir.ArrayAccess(
                        array=llir.Var(
                            name=f"{result_name}{leaf_level}_crd",
                            type=llir.DataType.NO_TYPE,
                        ),
                        index=llir.Var(
                            name=f"p{result_name}{leaf_level}",
                            type=llir.DataType.INT64,
                        ),
                    ),
                    value=llir.Var(name=dimension_name, type=llir.DataType.NO_TYPE),
                    result_storage=self._result_storage(
                        (RESULT_CRD, leaf_level, STORAGE_WRITE)
                    ),
                )
            )
            stmts.append(
                llir.Increment(
                    var=llir.Var(
                        name=f"p{result_name}{leaf_level}",
                        type=llir.DataType.INT64,
                    )
                )
            )
        return stmts

    def _merged_coordinate_name(self, loop: _Loop, cursor: SparseCursorDecl) -> str:
        return merged_coordinate_name(
            self._loop_var_name(loop), self.decls[cursor.tensor].name
        )

    def _cursor_position_name(self, cursor: SparseCursorDecl) -> str:
        return f"p{self.decls[cursor.tensor].name}{cursor.level}"

    def _cursor_pos_array(self, cursor: SparseCursorDecl) -> llir.Var:
        name = self.decls[cursor.tensor].name
        return llir.Var(name=f"{name}{cursor.level}_pos", type=llir.DataType.PTR_INT)

    def _cursor_crd_array(self, cursor: SparseCursorDecl) -> llir.Var:
        name = self.decls[cursor.tensor].name
        return llir.Var(name=f"{name}{cursor.level}_crd", type=llir.DataType.PTR_INT)

    def _cursor_parent_var(self, cursor: SparseCursorDecl) -> llir.Var:
        name = self.decls[cursor.tensor].name
        return llir.Var(name=f"p{name}{cursor.level - 1}", type=llir.DataType.INT)

    def _cursor_is_coordinate(self, cursor: SparseCursorDecl) -> bool:
        """Whether a cursor walks a COORDINATE level (one of a COO tensor)."""

        return (
            self.decls[cursor.tensor].levels[cursor.level].kind is LevelKind.COORDINATE
        )

    def _coordinate_run_end(self, cursor: SparseCursorDecl) -> Optional[llir.Var]:
        """``p{T}{L+1}_end``: where the run at a coordinate cursor ends.

        A cursor over a coordinate level that has a level below it stops at
        the first entry of each run of equal coordinates.  The run is the
        segment of the level below, so its end is that level's iterator end,
        which the legacy lowering finds by scanning forward from the cursor.
        ``None`` on the last level, which is walked entry by entry.
        """

        decl = self.decls[cursor.tensor]
        if cursor.level + 1 >= len(decl.levels):
            return None
        return llir.Var(
            name=f"p{decl.name}{cursor.level + 1}_end", type=llir.DataType.INT
        )

    def _coordinate_run_scan(
        self,
        cursor: SparseCursorDecl,
        coordinate: llir.Expr,
        aligned: Optional[llir.Expr] = None,
    ) -> List[llir.Stmt]:
        """The legacy ``Find iterator end for coordinate level`` group.

        ``pA1_end = pA0 + 1; while (pA1_end < pA0_end && A0_crd[pA1_end] == i)
        pA1_end++;`` -- empty on the last level.  Under a union a cursor may
        stand past the merged coordinate; ``aligned`` is then its alignment
        test, and the run starts at ``pA0 + (int)(aligned)``, so the run of a
        cursor that did not align is empty (the entries are sorted, so the
        scan cannot extend it either).
        """

        run_end = self._coordinate_run_end(cursor)
        if run_end is None:
            return []
        position_name = self._cursor_position_name(cursor)
        name = self.decls[cursor.tensor].name
        step: llir.Expr = (
            llir.Literal(value=1)
            if aligned is None
            else llir.Cast(expr=aligned, data_type=llir.DataType.INT)
        )
        return [
            llir.Comment("Find iterator end for coordinate level"),
            llir.Assign(
                var=run_end,
                value=llir.BinOp(
                    op="+",
                    left=llir.Var(name=position_name, type=llir.DataType.INT),
                    right=step,
                ),
            ),
            llir.WhileLoop(
                cond=llir.BinOp(
                    op="&&",
                    left=llir.BinOp(
                        op="<",
                        left=run_end,
                        right=llir.Var(
                            name=f"{position_name}_end", type=llir.DataType.INT
                        ),
                    ),
                    right=llir.BinOp(
                        op="==",
                        left=llir.ArrayAccess(
                            array=llir.Var(
                                name=f"{name}{cursor.level}_crd",
                                type=llir.DataType.ARRAY_INT,
                            ),
                            index=run_end,
                        ),
                        right=coordinate,
                    ),
                ),
                body=[llir.Increment(var=run_end)],
            ),
            llir.BlankLine(),
        ]

    def _coordinate_run_scan_at(self, position: int) -> List[llir.Stmt]:
        """The run scan of the loop at ``position``; empty unless it walks a
        coordinate level that has a level below it."""

        loop = self.loops[position]
        if loop.kind is not _SPARSE or not self._cursor_is_coordinate(loop.cursors[0]):
            return []
        return self._coordinate_run_scan(
            loop.cursors[0],
            llir.Var(name=self._loop_var_name(loop), type=llir.DataType.INT),
        )

    def _run_scan_follows_catch_up(self, position: int) -> bool:
        """Whether the loop's children emit its run scan themselves.

        The legacy lowering finds the end of a coordinate run after it has
        caught the result's position array up to the loop's coordinate and
        before it resolves any dense position.  Only a family whose loops
        open with such a catch-up moves the scan; it then emits
        :meth:`_coordinate_run_scan_at` right after the catch-up.
        """

        return False

    def _coordinate_merge_inits(self, cursor: SparseCursorDecl) -> List[llir.Stmt]:
        """The iterator group of a coordinate cursor that a merge advances.

        A merge declares each cursor's position itself, where a single-cursor
        loop declares it in its header: level 0 starts at the first stored
        entry, and a later level where its parent stands, at the first entry
        of the parent's run.  The ends are those of the single-cursor loop.
        """

        position = llir.Var(
            name=self._cursor_position_name(cursor), type=llir.DataType.INT
        )
        start: llir.Expr = (
            llir.Literal(0) if cursor.level == 0 else self._cursor_parent_var(cursor)
        )
        return [
            llir.VarInit(var=position, value=start),
            *self._coordinate_iterator_inits(cursor),
        ]

    def _coordinate_iterator_inits(self, cursor: SparseCursorDecl) -> List[llir.Stmt]:
        """The legacy ``Initialize iterators`` group of a coordinate cursor.

        Level 0 declares its end as the stored entry count and the end of
        every level below it as zero; each of those is assigned by the run
        scan of the level above before its loop starts.  A later level
        declares nothing.
        """

        if cursor.level != 0:
            return []
        decl = self.decls[cursor.tensor]
        stmts: List[llir.Stmt] = [
            llir.VarInit(
                var=llir.Var(
                    name=f"{self._cursor_position_name(cursor)}_end",
                    type=llir.DataType.INT,
                ),
                value=llir.Var(
                    name=f"{decl.name}0_crd_length", type=llir.DataType.INT64
                ),
            )
        ]
        for level in range(1, len(decl.levels)):
            stmts.append(
                llir.VarInit(
                    var=llir.Var(
                        name=f"p{decl.name}{level}_end", type=llir.DataType.INT
                    ),
                    value=llir.Literal(0),
                )
            )
        return stmts

    def _cursor_parent_index(self, cursor: SparseCursorDecl, offset: int) -> llir.Expr:
        """The pos-array subscript at one cursor's parent position.

        A level-0 cursor is dominated by the physical root position, which
        the legacy lowering folds to the exact integer subscript (``pos[0]``
        and ``pos[1]``); deeper levels keep the parent position variable.
        """

        if cursor.level == 0:
            return llir.Literal(offset, llir.DataType.INT)
        parent = self._cursor_parent_var(cursor)
        if offset == 0:
            return parent
        return llir.Add(left=parent, right=llir.Literal(offset, llir.DataType.INT))

    def _union_parent_alignment(
        self, cursor: SparseCursorDecl
    ) -> "Optional[llir.Expr | bool]":
        """Whether the parent entry a cursor's stream hangs from is present.

        ``None`` when the cursor's parent does not hang from a position bound
        by a union (it is then present whenever the cursor's loop runs).
        Otherwise the parent is such a position, directly or through dense
        levels between the two, and the union's cursor may not have aligned
        at the merged coordinate: the result is that alignment, as the
        emitted test ``x_T == x`` inside the merge's body, or as a constant
        where the emission already knows it (a union's tail loops).
        """

        parent = cursor.parent
        while type(parent) is DensePosition:
            parent = parent.parent
        if type(parent) is not PositionValue:
            return None
        for loop in self.loops:
            if loop.kind is not _MERGED:
                continue
            node = cast(MergedSparseFor, loop.node)
            if node.mode not in (MergeMode.UNION, MergeMode.DENSE_UNION):
                continue
            for owner, bound in zip(node.cursors, node.positions):
                if bound != parent.position:
                    continue
                override = getattr(self, "_alignment_override", {}).get(owner.cursor)
                if override is not None:
                    return bool(override)
                return llir.BinOp(
                    op="==",
                    left=llir.Var(
                        name=self._merged_coordinate_name(loop, owner),
                        type=llir.DataType.INT,
                    ),
                    right=llir.Var(
                        name=self._loop_var_name(loop), type=llir.DataType.INT
                    ),
                )
        return None

    def _segment_bound(self, cursor: SparseCursorDecl, offset: int) -> llir.Expr:
        """``T{l}_pos[parent + offset]``: one end of a cursor's stored segment.

        Below a union cursor that did not align, the parent position names
        some other entry, so the segment is the empty one, ``[0, 0)``.
        """

        bound: llir.Expr = llir.ArrayAccess(
            array=self._cursor_pos_array(cursor),
            index=self._cursor_parent_index(cursor, offset),
        )
        aligned = self._union_parent_alignment(cursor)
        if aligned is None or aligned is True:
            return bound
        zero = llir.Literal(0, llir.DataType.INT)
        if aligned is False:
            return zero
        return llir.Select(
            cond=cast(llir.Expr, aligned), when_true=bound, when_false=zero
        )

    def _iterator_inits(self, loop: _Loop) -> List[llir.Stmt]:
        """The legacy ``Initialize iterators`` group for one sparse loop."""

        stmts: List[llir.Stmt] = []
        if loop.kind is _SPARSE and self._cursor_is_coordinate(loop.cursors[0]):
            return self._coordinate_iterator_inits(loop.cursors[0])
        if loop.kind in (_SPARSE, _SPARSE_WINDOW):
            cursor = loop.cursors[0]
            end_init = llir.VarInit(
                var=llir.Var(
                    name=f"{self._cursor_position_name(cursor)}_end",
                    type=llir.DataType.INT,
                ),
                value=self._segment_bound(cursor, 1),
            )
            if loop.kind is _SPARSE_WINDOW:
                # The panel completion rewires exactly this declaration on
                # the assembled function.  Keep a detached pre-pass snapshot
                # so an in-place or detaching pass cannot redefine the
                # iterator range before structural completion.
                self._window_end_snapshot = cast(
                    llir.VarInit,
                    LLIRRewriter(
                        LLIRTraversalContext(
                            stage="LoopIR target lowering",
                            pass_name="snapshot_panel_window_end",
                        )
                    ).rewrite(end_init),
                )
            stmts.append(end_init)
            return stmts
        for cursor in loop.cursors:
            if self._cursor_is_coordinate(cursor):
                stmts.extend(self._coordinate_merge_inits(cursor))
                continue
            stmts.append(
                llir.VarInit(
                    var=llir.Var(
                        name=self._cursor_position_name(cursor),
                        type=llir.DataType.INT,
                    ),
                    value=self._segment_bound(cursor, 0),
                )
            )
            stmts.append(
                llir.VarInit(
                    var=llir.Var(
                        name=f"{self._cursor_position_name(cursor)}_end",
                        type=llir.DataType.INT,
                    ),
                    value=self._segment_bound(cursor, 1),
                )
            )
        return stmts

    def _result_pos_set(self, level: Optional[int] = None) -> llir.Assign:
        """``C1_pos[C1_pos_index + 1] = C1_crd.size()`` (legacy spelling)."""

        result_name = self.result_decl.name
        if level is None:
            level = len(self.result_decl.levels) - 1
        return llir.Assign(
            var=llir.ArrayAccess(
                array=llir.Var(
                    name=f"{result_name}{level}_pos",
                    type=llir.DataType.STD_VECTOR_C_INT,
                ),
                index=llir.Add(
                    llir.Var(
                        name=f"{result_name}{level}_pos_index",
                        type=llir.DataType.INT,
                    ),
                    llir.Literal(1, llir.DataType.INT32),
                ),
            ),
            value=llir.FunctionCall(
                name=f"{result_name}{level}_crd.size",
                args=[],
            ),
            # One statement, two references with opposite directions: it writes
            # the position array and reads the coordinate array's size to do it.
            result_storage=self._result_storage(
                (RESULT_POS, level, STORAGE_WRITE),
                (RESULT_CRD, level, STORAGE_READ),
            ),
        )

    def _assembly_result_pos_set(self, level: Optional[int] = None) -> llir.Stmt:
        """One result-position close in the form this target owns.

        The generic target deliberately emits the indexed assignment the
        production dynamic-vector pass consumes.  Dedicated assembly targets
        may override this narrow builder when they own the exact checked form
        before that generic pass.
        """

        return self._result_pos_set(level)

    def _dense_assembly_close_level(self, position: int) -> int:
        """The result level a dense assembly loop's catch-up closes."""

        return len(self.result_decl.levels) - 1

    def _assembly_catch_up_bound(self, loop: _Loop) -> llir.Expr:
        """The segment index one dense assembly loop has reached.

        A single dense parent numbers its child segments by its own loop
        variable, which is the legacy spelling.  Targets whose result carries
        more than one dense parent above a compressed level override this to
        the flattened product of every enclosing dense coordinate, because
        that -- not any single loop variable -- is the child level's segment
        number.
        """

        return llir.Var(name=self._loop_var_name(loop), type=llir.DataType.INT)

    def _assembly_catch_up(
        self,
        loop: _Loop,
        level: Optional[int] = None,
        *,
        bound: Optional[llir.Expr] = None,
    ) -> llir.ForLoop:
        """The legacy per-row ``Assemble COMPRESSED level`` catch-up loop.

        ``bound`` overrides the segment index the catch-up closes through.  Every
        inherited caller omits it and receives exactly the loop-derived bound it
        received before; a stored prefix additionally needs one final catch-up
        whose bound is the prefix's total cell count rather than any loop's
        current coordinate, and that is the only caller that passes it.
        """

        result_name = self.result_decl.name
        if level is None:
            level = len(self.result_decl.levels) - 1
        pos_index = llir.Var(
            name=f"{result_name}{level}_pos_index",
            type=llir.DataType.INT,
        )
        return llir.ForLoop(
            init=None,
            cond=llir.BinOp(
                op="<",
                left=pos_index,
                right=(self._assembly_catch_up_bound(loop) if bound is None else bound),
            ),
            update=llir.Increment(
                var=llir.Var(
                    name=f"{result_name}{level}_pos_index",
                    type=llir.DataType.INT,
                )
            ),
            body=[self._assembly_result_pos_set(level)],
        )

    def _lower_merged(self, position: int) -> List[llir.Stmt]:
        loop = self.loops[position]
        node = loop.node
        if node.mode is MergeMode.DENSE_UNION:
            return self._lower_dense_union(position)
        dimension_name = self._loop_var_name(loop)
        cursors = loop.cursors
        result_resolves = self._result_resolves_at(loop)
        # A union above the innermost loop of the generic target's dense
        # result descends at every candidate coordinate; each child stream is
        # chained through ``_segment_bound``, which makes the stream of a
        # cursor that did not align the empty segment.
        descends = (
            type(self) is _TargetLowering
            and node.mode is MergeMode.UNION
            and position != len(self.loops) - 1
        )

        def coordinate_loads(point: Sequence[SparseCursorDecl]) -> List[llir.Stmt]:
            stmts: List[llir.Stmt] = [llir.Comment("Load coordinates")]
            for cursor in point:
                stmts.append(
                    llir.VarInit(
                        var=llir.Var(
                            name=self._merged_coordinate_name(loop, cursor),
                            type=llir.DataType.INT,
                        ),
                        value=llir.ArrayAccess(
                            array=self._cursor_crd_array(cursor),
                            index=llir.Var(
                                name=self._cursor_position_name(cursor),
                                type=llir.DataType.INT,
                            ),
                        ),
                    )
                )
            return stmts

        def coordinate_var(cursor: SparseCursorDecl) -> llir.Var:
            return llir.Var(
                name=self._merged_coordinate_name(loop, cursor),
                type=llir.DataType.INT,
            )

        def dimension_var() -> llir.Var:
            return llir.Var(name=dimension_name, type=llir.DataType.INT)

        def aligned_guard(cursor: SparseCursorDecl) -> llir.Expr:
            return llir.BinOp(
                op="==", left=coordinate_var(cursor), right=dimension_var()
            )

        def position_cond(cursor: SparseCursorDecl) -> llir.Expr:
            return llir.BinOp(
                op="<",
                left=llir.Var(
                    name=self._cursor_position_name(cursor),
                    type=llir.DataType.INT,
                ),
                right=llir.Var(
                    name=f"{self._cursor_position_name(cursor)}_end",
                    type=llir.DataType.INT,
                ),
            )

        def merge_loop_over(
            point: Tuple[SparseCursorDecl, ...],
        ) -> Optional[llir.WhileLoop]:
            """The merge loop over the cursors of one lattice point.

            The loop runs while every cursor of ``point`` has entries; the
            loop's other cursors are exhausted there, so their alignment is
            known to be false in every case and below.
            """

            saved_outer = getattr(self, "_alignment_override", {})
            self._alignment_override = {
                **saved_outer,
                **{cursor.cursor: False for cursor in cursors if cursor not in point},
            }
            try:
                return merge_point_loop(point)
            finally:
                self._alignment_override = saved_outer

        def merge_point_loop(
            point: Tuple[SparseCursorDecl, ...],
        ) -> Optional[llir.WhileLoop]:
            # Alignment cases in the legacy lattice order: all cursors aligned
            # first, then each single-cursor case for UNION merges.
            cases: List[Tuple[Set[CursorId], llir.Expr]] = []
            # An intersection may merge more than two cursors (one coordinate
            # several operands store); every cursor sits at the minimum when the
            # case fires.  Two cursors give the one ``&&`` the legacy emits.
            both_guard = _conjunction([aligned_guard(cursor) for cursor in point])
            cases.append(({cursor.cursor for cursor in point}, both_guard))
            if node.mode is MergeMode.UNION:
                # Every proper subset, larger first: the if-chain reaches a
                # subset's case only when no larger aligned subset fired.  Two
                # cursors give the legacy pair of single-cursor cases.
                for size in range(len(point) - 1, 0, -1):
                    for chosen in itertools.combinations(point, size):
                        cases.append(
                            (
                                {cursor.cursor for cursor in chosen},
                                _conjunction([aligned_guard(c) for c in chosen]),
                            )
                        )

            cond_list: List[llir.Expr] = []
            then_body_list: List[List[llir.Stmt]] = []
            for aligned, guard in cases if not descends else ():
                # Inside one case the alignment of this merge's cursors is known,
                # so a child stream hanging from one of them is either the
                # parent's segment or nothing; no runtime test is emitted for it.
                saved_override = getattr(self, "_alignment_override", {})
                self._alignment_override = {
                    **saved_override,
                    **{cursor.cursor: cursor.cursor in aligned for cursor in point},
                }
                try:
                    case_stmts = self._merged_case_stmts(loop, aligned)
                finally:
                    self._alignment_override = saved_override
                if case_stmts is None:
                    continue
                cond_list.append(guard)
                then_body_list.append(case_stmts)
            if not cond_list and not descends:
                if len(point) < len(cursors):
                    # A tail merge none of whose cases emits anything.
                    return None
                _fail(
                    "unsupported_program_shape",
                    "a merged loop must emit at least one alignment case",
                )

            while_body: List[llir.Stmt] = [
                *coordinate_loads(point),
                llir.BlankLine(),
                llir.Comment("Resolve coordinates"),
                llir.VarInit(
                    var=llir.Var(name=dimension_name, type=llir.DataType.INT),
                    value=llir.FunctionCall(
                        name="std::min",
                        args=[
                            llir.Array(
                                values=tuple(
                                    coordinate_var(cursor) for cursor in point
                                ),
                                data_type=llir.DataType.INT,
                            )
                        ],
                    ),
                ),
                llir.BlankLine(),
            ]
            scanned = False
            for cursor in point:
                if not self._cursor_is_coordinate(cursor):
                    continue
                # The run of entries that share the merged coordinate: the
                # segment of the level below, and how far an aligned cursor
                # advances.  At a cursor that is not aligned the scan stops at
                # once, and neither the child nor the advance reads it.  The
                # legacy lowering heads the scans of one merge with one comment.
                scan = self._coordinate_run_scan(
                    cursor,
                    dimension_var(),
                    aligned_guard(cursor) if node.mode is MergeMode.UNION else None,
                )
                while_body.extend(scan[1:] if scanned else scan)
                scanned = scanned or bool(scan)
            input_resolves = self._input_resolves_at(loop)
            if input_resolves:
                while_body.append(llir.Comment("Resolve dense coordinates"))
                while_body.extend(input_resolves)
            if result_resolves:
                while_body.append(
                    llir.Comment("Resolve index into dense level of values array")
                )
                while_body.extend(result_resolves)
            while_body.append(llir.Comment("Inner loops over child regions"))
            if descends:
                while_body.extend(self._loop_children(position))
            else:
                while_body.append(
                    llir.IfThenElse(
                        cond_list=cond_list,
                        then_body_list=then_body_list,
                        make_last_case_else=False,
                    )
                )
            while_body.append(llir.BlankLine())
            while_body.append(llir.Comment("Advance iterators"))
            for cursor in point:
                run_end = (
                    self._coordinate_run_end(cursor)
                    if self._cursor_is_coordinate(cursor)
                    else None
                )
                if run_end is not None:
                    # An aligned coordinate cursor steps over its whole run.
                    while_body.append(
                        llir.IfThenElse(
                            cond=aligned_guard(cursor),
                            then_body=[
                                llir.Assign(
                                    var=llir.Var(
                                        name=self._cursor_position_name(cursor),
                                        type=llir.DataType.INT,
                                    ),
                                    value=run_end,
                                )
                            ],
                        )
                    )
                    continue
                while_body.append(
                    llir.Assign(
                        var=llir.Var(
                            name=self._cursor_position_name(cursor),
                            type=llir.DataType.INT,
                        ),
                        value=llir.BinOp(
                            op="==",
                            left=coordinate_var(cursor),
                            right=dimension_var(),
                        ),
                        op=llir.AssignOp.ADD_ASSIGN,
                        cast=True,
                    )
                )

            merge_loop = llir.WhileLoop(
                cond=_conjunction([position_cond(cursor) for cursor in point]),
                body=while_body,
            )
            merge_loop.scorch_index_var = dimension_name
            return merge_loop

        def exhausted_runs(point: Sequence[SparseCursorDecl]) -> List[llir.Stmt]:
            """Empty the run of every coordinate cursor outside ``point``.

            A loop over a lattice point runs after the cursors outside it
            are exhausted; the run end the last merge iteration left behind
            belongs to an earlier coordinate, so a child stream hanging from
            such a cursor is made the empty segment at its position.
            """

            stmts: List[llir.Stmt] = []
            for cursor in cursors:
                run_end = (
                    self._coordinate_run_end(cursor)
                    if self._cursor_is_coordinate(cursor)
                    else None
                )
                if cursor in point or run_end is None:
                    continue
                stmts.append(
                    llir.Assign(
                        var=run_end,
                        value=llir.Var(
                            name=self._cursor_position_name(cursor),
                            type=llir.DataType.INT,
                        ),
                    )
                )
            return stmts

        full_loop = merge_loop_over(tuple(cursors))
        assert full_loop is not None
        stmts: List[llir.Stmt] = [
            llir.Comment("Initialize iterators"),
            *self._iterator_inits(loop),
            llir.BlankLine(),
            full_loop,
        ]

        if node.mode is MergeMode.UNION:
            # After the full merge some cursor is exhausted.  The lattice
            # points below it run in order, larger first, each while all of
            # its cursors have entries (at most one point of each size does);
            # the single-cursor points are the tails below.
            for size in range(len(cursors) - 1, 1, -1):
                for point in itertools.combinations(cursors, size):
                    tail_merge = merge_loop_over(point)
                    if tail_merge is not None:
                        stmts.extend(exhausted_runs(point))
                        stmts.append(tail_merge)
            for cursor in cursors:
                tail_case: Optional[List[llir.Stmt]]
                if descends:
                    # After the merge only this cursor has entries left: it
                    # is aligned at every tail coordinate and the others are
                    # exhausted, so their child streams are empty.
                    saved = getattr(self, "_alignment_override", {})
                    self._alignment_override = {
                        **saved,
                        **{
                            other.cursor: other.cursor == cursor.cursor
                            for other in cursors
                        },
                    }
                    try:
                        tail_case = self._loop_children(position)
                    finally:
                        self._alignment_override = saved
                else:
                    # The same one-cursor case as the merge body's, with the
                    # exhausted cursors' alignment known to be false.
                    saved = getattr(self, "_alignment_override", {})
                    self._alignment_override = {
                        **saved,
                        **{
                            other.cursor: other.cursor == cursor.cursor
                            for other in cursors
                        },
                    }
                    try:
                        tail_case = self._merged_case_stmts(loop, {cursor.cursor})
                    finally:
                        self._alignment_override = saved
                if tail_case is None:
                    continue
                tail_body: List[llir.Stmt] = [
                    llir.Comment("Resolve coordinates"),
                    llir.VarInit(
                        var=llir.Var(name=dimension_name, type=llir.DataType.INT),
                        value=llir.ArrayAccess(
                            array=self._cursor_crd_array(cursor),
                            index=llir.Var(
                                name=self._cursor_position_name(cursor),
                                type=llir.DataType.INT,
                            ),
                        ),
                    ),
                    llir.BlankLine(),
                ]
                tail_input_resolves = self._input_resolves_at(loop)
                if tail_input_resolves:
                    tail_body.append(llir.Comment("Resolve dense coordinates"))
                    tail_body.extend(tail_input_resolves)
                tail_resolves = self._result_resolves_at(loop)
                if tail_resolves:
                    tail_body.append(
                        llir.Comment("Resolve index into dense level of values array")
                    )
                    tail_body.extend(tail_resolves)
                tail_run_end = (
                    self._coordinate_run_end(cursor)
                    if self._cursor_is_coordinate(cursor)
                    else None
                )
                if tail_run_end is not None:
                    # Each tail coordinate is this cursor's own, so its run
                    # is scanned unguarded and the cursor steps over it.
                    tail_body[3:3] = self._coordinate_run_scan(
                        cursor, llir.Var(name=dimension_name, type=llir.DataType.INT)
                    )
                tail_body.extend(tail_case)
                tail_body.append(llir.Comment("Advance iterator"))
                tail_position = llir.Var(
                    name=self._cursor_position_name(cursor),
                    type=llir.DataType.INT,
                )
                tail_body.append(
                    llir.Increment(var=tail_position)
                    if tail_run_end is None
                    else llir.Assign(var=tail_position, value=tail_run_end)
                )
                stmts.extend(exhausted_runs((cursor,)))
                stmts.append(llir.WhileLoop(cond=position_cond(cursor), body=tail_body))
        return stmts

    def _dense_union_splits_cases(self, position: int) -> bool:
        """Whether a DENSE_UNION loop splits its body by alignment.

        The innermost loop splits the leaf; a dense result's loop above it
        descends once at every coordinate instead (``_segment_bound`` makes
        an unaligned cursor's child stream empty) -- unless the leaf reads a
        dense level guarded by one of this loop's cursors.  Then each case
        descends with that cursor's alignment known, so the guarded read is
        a plain load or drops out, with no test per inner cell.
        """

        if position == len(self.loops) - 1:
            return True
        leaf_value = getattr(getattr(self, "leaf", None), "value", None)
        if leaf_value is None:
            return False
        guards = _guarded_load_cursors(leaf_value)
        return any(cursor.cursor in guards for cursor in self.loops[position].cursors)

    def _dense_union_bound(self, loop: _Loop) -> llir.Expr:
        """The extent a DENSE_UNION loop counts to.

        A dense input level or a dense result level usually declares it; a
        union with an invariant term may have neither (a compressed result
        level declares no size), and then the first cursor's tensor shape
        names it (the extent of the level the cursor walks).
        """

        bound = self._input_bound_var(loop)
        if bound is not None:
            return bound
        lookup = self._loop_logical_index(loop)
        for level, index in enumerate(self._result_storage_indices()):
            # Only a dense result level declares ``{C}{level}_size``.
            if (
                self._index_of(index, "store index") == lookup
                and self.result_decl.levels[level].kind is LevelKind.DENSE
            ):
                return llir.Var(
                    name=f"{self.result_decl.name}{level}_size",
                    type=llir.DataType.INT64,
                )
        first = loop.cursors[0]
        return llir.ArrayAccess(
            array=llir.Var(
                name=f"{self.decls[first.tensor].name}_shape",
                type=llir.DataType.INT64_SPAN,
            ),
            index=llir.Literal(first.level, llir.DataType.INT),
        )

    def _lower_dense_union(self, position: int) -> List[llir.Stmt]:
        """Every coordinate of the dimension, the cursors' streams followed.

        ``x_T`` is the cursor's current stored coordinate, or ``-1`` once its
        segment is exhausted, so ``x_T == x`` is exactly the cursor's
        alignment.  The innermost loop splits the leaf by alignment, most
        cursors first and the dense-only case last; a loop above the
        innermost one descends at every coordinate, its cursors' child
        streams chained through ``_segment_bound``.  Aligned cursors advance
        after the body.  The loop is serial: the cursors carry state from
        one coordinate to the next.
        """

        loop = self.loops[position]
        cursors = loop.cursors
        name = self._loop_var_name(loop)

        def coordinate_var(cursor: SparseCursorDecl) -> llir.Var:
            return llir.Var(
                name=self._merged_coordinate_name(loop, cursor),
                type=llir.DataType.INT,
            )

        def position_var(cursor: SparseCursorDecl) -> llir.Var:
            return llir.Var(
                name=self._cursor_position_name(cursor), type=llir.DataType.INT
            )

        loop_var = llir.Var(name=name, type=llir.DataType.INT64)

        def aligned_guard(cursor: SparseCursorDecl) -> llir.Expr:
            return llir.BinOp(op="==", left=coordinate_var(cursor), right=loop_var)

        body: List[llir.Stmt] = [llir.Comment("Load coordinates")]
        for cursor in cursors:
            body.append(
                llir.VarInit(
                    var=coordinate_var(cursor),
                    value=llir.Select(
                        cond=llir.BinOp(
                            op="<",
                            left=position_var(cursor),
                            right=llir.Var(
                                name=f"{self._cursor_position_name(cursor)}_end",
                                type=llir.DataType.INT,
                            ),
                        ),
                        when_true=llir.ArrayAccess(
                            array=self._cursor_crd_array(cursor),
                            index=position_var(cursor),
                        ),
                        when_false=llir.Literal(-1, llir.DataType.INT),
                    ),
                )
            )
        scanned = False
        for cursor in cursors:
            if not self._cursor_is_coordinate(cursor):
                continue
            # A coordinate cursor's run at this coordinate: empty unless it
            # aligned (``_coordinate_run_scan``), and how far it advances.
            scan = self._coordinate_run_scan(cursor, loop_var, aligned_guard(cursor))
            body.extend(scan[1:] if scanned else scan)
            scanned = scanned or bool(scan)
        input_resolves = self._input_resolves_at(loop)
        if input_resolves:
            body.append(llir.Comment("Resolve dense coordinates"))
            body.extend(input_resolves)
        result_resolves = self._result_resolves_at(loop)
        if result_resolves:
            body.append(llir.Comment("Resolve index into dense level of values array"))
            body.extend(result_resolves)
        if self._dense_union_splits_cases(position):
            cond_list: List[llir.Expr] = []
            then_body_list: List[List[llir.Stmt]] = []
            subsets = [
                frozenset(cursor.cursor for cursor in chosen)
                for size in range(len(cursors), -1, -1)
                for chosen in itertools.combinations(cursors, size)
            ]
            dense_only_emitted = False
            for aligned in subsets:
                # As in ``_lower_merged``: inside a case the alignment of this
                # loop's cursors is known, so their child streams fold.
                saved_override = getattr(self, "_alignment_override", {})
                self._alignment_override = {
                    **saved_override,
                    **{cursor.cursor: cursor.cursor in aligned for cursor in cursors},
                }
                try:
                    case_stmts = self._merged_case_stmts(loop, set(aligned))
                finally:
                    self._alignment_override = saved_override
                if case_stmts is None:
                    continue
                if aligned:
                    cond_list.append(
                        _conjunction(
                            [
                                aligned_guard(cursor)
                                for cursor in cursors
                                if cursor.cursor in aligned
                            ]
                        )
                    )
                else:
                    cond_list.append(llir.Literal(1, llir.DataType.INT))
                    dense_only_emitted = True
                then_body_list.append(case_stmts)
            if cond_list:
                body.append(
                    llir.IfThenElse(
                        cond_list=cond_list,
                        then_body_list=then_body_list,
                        make_last_case_else=dense_only_emitted,
                    )
                )
        else:
            body.extend(self._loop_children(position))
        body.append(llir.Comment("Advance iterators"))
        for cursor in cursors:
            run_end = (
                self._coordinate_run_end(cursor)
                if self._cursor_is_coordinate(cursor)
                else None
            )
            if run_end is not None:
                # An aligned coordinate cursor steps over its whole run.
                body.append(
                    llir.IfThenElse(
                        cond=aligned_guard(cursor),
                        then_body=[
                            llir.Assign(var=position_var(cursor), value=run_end)
                        ],
                    )
                )
                continue
            body.append(
                llir.Assign(
                    var=position_var(cursor),
                    value=aligned_guard(cursor),
                    op=llir.AssignOp.ADD_ASSIGN,
                    cast=True,
                )
            )
        for_loop = llir.ForLoop(
            init=llir.VarInit(var=loop_var, value=llir.Literal(0)),
            cond=llir.BinOp(op="<", left=loop_var, right=self._dense_union_bound(loop)),
            update=llir.Increment(var=loop_var),
            body=body,
        )
        return [
            llir.Comment("Initialize iterators"),
            *self._iterator_inits(loop),
            llir.BlankLine(),
            for_loop,
        ]

    def _lower_sparse(self, position: int) -> List[llir.Stmt]:
        loop = self.loops[position]
        cursor = loop.cursors[0]
        dimension_name = self._loop_var_name(loop)
        position_name = self._cursor_position_name(cursor)

        body: List[llir.Stmt] = [
            llir.Comment("Resolve coordinates"),
            llir.VarInit(
                var=llir.Var(name=dimension_name, type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_crd_array(cursor),
                    index=llir.Var(name=position_name, type=llir.DataType.INT),
                ),
            ),
            llir.BlankLine(),
        ]
        if loop.kind is _SPARSE_WINDOW and self.relayout is not None:
            # The relayout completion inserts the compatibility range guard
            # directly after exactly this declaration on the assembled
            # function.  Snapshot its complete local skeleton so an
            # unchanged declaration moved after a dependent statement is
            # rejected instead of being accepted by content alone.
            context_snapshot = LLIRRewriter(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="snapshot_relayout_window_coord",
                )
            ).rewrite(tuple(body))
            if (
                type(context_snapshot) is not tuple
                or len(context_snapshot) != 3
                or type(context_snapshot[0]) is not llir.Comment
                or type(context_snapshot[1]) is not llir.VarInit
                or type(context_snapshot[2]) is not llir.BlankLine
            ):
                _fail(
                    "unsupported_program_shape",
                    "the staged relayout coordinate context could not be "
                    "snapshotted",
                )
            self._window_coord_snapshot = cast(
                Tuple[llir.Comment, llir.VarInit, llir.BlankLine],
                context_snapshot,
            )
        coordinate = self._cursor_is_coordinate(cursor)
        if not self._run_scan_follows_catch_up(position):
            body.extend(self._coordinate_run_scan_at(position))
        input_resolves = self._input_resolves_at(loop)
        result_resolves = self._result_resolves_at(loop)
        if input_resolves:
            body.append(llir.Comment("Resolve dense coordinates"))
            body.extend(input_resolves)
        if result_resolves:
            body.append(llir.Comment("Resolve index into dense level of values array"))
            body.extend(result_resolves)
        body.extend(self._loop_children(position))

        position_var = llir.Var(name=position_name, type=llir.DataType.INT)
        start: llir.Expr
        update: Union[llir.Increment, llir.Assign]
        if coordinate:
            # Level 0 starts at the first stored entry; a later level starts
            # where its parent stands, at the first entry of the parent's
            # run.  A level with a level below it steps to the end of the
            # run it just descended; the last level steps one entry.
            start = (
                llir.Literal(0)
                if cursor.level == 0
                else self._cursor_parent_var(cursor)
            )
            run_end = self._coordinate_run_end(cursor)
            update = (
                llir.Increment(var=position_var)
                if run_end is None
                else llir.Assign(var=position_var, value=run_end)
            )
        else:
            start = self._segment_bound(cursor, 0)
            update = llir.Increment(
                var=llir.Var(name=position_name, type=llir.DataType.INT)
            )
        for_loop = llir.ForLoop(
            init=llir.VarInit(
                var=llir.Var(name=position_name, type=llir.DataType.INT),
                value=start,
            ),
            cond=llir.BinOp(
                op="<",
                left=position_var,
                right=llir.Var(name=f"{position_name}_end", type=llir.DataType.INT),
            ),
            update=update,
            body=body,
        )
        for_loop.scorch_index_var = dimension_name
        self._record_emitted_loop(position, for_loop)
        inits = self._iterator_inits(loop)
        if coordinate and not inits:
            # Its end was declared with level 0's and assigned by the run
            # scan of the level above, so the legacy group is empty: no
            # comment, only the blank line that closes it.
            return [llir.BlankLine(), for_loop]
        return [
            llir.Comment("Initialize iterators"),
            *inits,
            llir.BlankLine(),
            for_loop,
        ]

    def _loop_children(self, position: int) -> List[llir.Stmt]:
        """Child-loop or leaf statements appended inside one loop's body."""

        if self.region is not None and position + 1 == self.region_start:
            return self._lower_workspace_region(position)
        if position + 1 < len(self.loops):
            child = self.loops[position + 1]
            if child.kind is _PANEL_OUTER:
                # The panel origin is applied to the assembled function by
                # complete_panel, exactly where the legacy schedule
                # lowering wraps it; the raw statements stay unpaneled so
                # every managed pass sees the same trees it sees on the
                # legacy path.
                return self._loop_children(position + 1)
            if child.kind is _DENSE:
                return [llir.BlankLine(), self._lower_dense(position + 1)]
            if child.kind is _TILE_OUTER:
                return [llir.BlankLine(), self._lower_tile_outer(position + 1)]
            if child.kind is _TILE_INNER:
                return [llir.BlankLine(), self._lower_tile_inner(position + 1)]
            if child.kind in (_SPARSE, _SPARSE_WINDOW):
                return self._lower_sparse(position + 1)
            return self._lower_merged(position + 1)
        return self._lower_leaf()

    def _lower_workspace_region(self, position: int) -> List[llir.Stmt]:
        """The legacy ``lower_Where`` stack shape at the region's position.

        ``// Initialize workspaces`` + the tile-width stack array declaration
        (allocation and zero-reset in one statement — the region's intrinsic
        entry semantics), then the producer chain with the workspace
        reduction as its leaf, then the synthesized consumer copy-out loop.
        """

        assert self.region is not None
        assert self.consumer_point is not None
        decl = self.region.workspace
        name = self.dimension_names[self.consumer_point.dimension]
        torch_dtype = _SCALAR_TO_TORCH[decl.dtype]
        element_type = dtype_to_c_datatype(torch_dtype)
        stmts: List[llir.Stmt] = [
            llir.Comment("Initialize workspaces"),
            llir.FixedStackArrayDecl(
                name=decl.name,
                element_type=element_type,
                extent=llir.Var(
                    name=f"kTile_{name}",
                    type=llir.DataType.CONSTEXPR_INT,
                ),
                initializer=llir.Array(values=[], data_type=element_type),
            ),
        ]
        producer = self.loops[position + 1]
        if producer.kind is _DENSE:
            stmts.extend([llir.BlankLine(), self._lower_dense(position + 1)])
        elif producer.kind is _SPARSE:
            stmts.extend(self._lower_sparse(position + 1))
        elif producer.kind is _MERGED:
            stmts.extend(self._lower_merged(position + 1))
        elif producer.kind is _TILE_INNER:
            # The reduce-out family opens its producer with the strip-mined
            # reduction point loop; its origin loop is on the outer chain.
            stmts.extend([llir.BlankLine(), self._lower_tile_inner(position + 1)])
        else:
            _fail(
                "unsupported_program_shape",
                "a workspace producer must open with a dense, single-cursor "
                "sparse, or strip-mined reduction loop",
            )
        stmts.extend(self._lower_workspace_consumer())
        return stmts

    def _lower_workspace_consumer(self) -> List[llir.Stmt]:
        """The synthesized consumer loop, exactly as legacy emits it.

        ``for (int64_t k_in = 0; k_in < kTile_k; k_in++)`` resolving the
        logical coordinate, breaking past the *result* bound, resolving the
        result position with the consumer's own int64 spelling, and
        ADD-assigning the workspace cell into the result values.
        """

        assert self.region is not None
        assert self.consumer_point is not None
        region = self.region
        point = self.consumer_point
        name = self.dimension_names[point.dimension]
        result_name = self.result_decl.name
        levels = [
            level
            for level, index in enumerate(self._result_storage_indices())
            if self._index_of(index, "store index") == point.index
        ]
        if len(levels) != 1:
            _fail(
                "unsupported_program_shape",
                "the workspace copy-out coordinate must drive exactly one "
                "result level",
            )
        level = levels[0]
        drivers = self.level_drivers[self.result_symbol]
        if any(
            self.loop_positions[drivers[parent]] >= self.region_start
            for parent in range(level)
        ) or any(
            self.loop_positions[drivers[child]] >= self.region_start
            for child in range(level + 1, len(self.result_decl.levels))
        ):
            _fail(
                "unsupported_program_shape",
                "every result coordinate but the copy-out coordinate must be "
                "bound outside the workspace region",
            )
        torch_dtype = _SCALAR_TO_TORCH[region.workspace.dtype]
        loop_var = llir.Var(name=f"{name}_in", type=llir.DataType.INT64)
        body: List[llir.Stmt] = [
            llir.VarInit(
                var=llir.Var(name=name, type=llir.DataType.INT64),
                value=llir.Add(
                    left=llir.Var(name=f"{name}_out", type=llir.DataType.INT64),
                    right=llir.Var(name=f"{name}_in", type=llir.DataType.INT64),
                ),
            ),
            llir.IfThenElse(
                cond=llir.BinOp(
                    op=">=",
                    left=llir.Var(name=name, type=llir.DataType.INT),
                    right=llir.Var(
                        name=f"{result_name}{level}_size",
                        type=llir.DataType.INT,
                    ),
                ),
                then_body=[llir.Break()],
            ),
        ]
        # The copy-out coordinate's level and every level stored below it
        # resolve here; the levels above it resolved on the outer chain.  A
        # result visited in storage order has the copy-out coordinate on its
        # last level, so this is the one statement legacy emits.
        for chained in range(level, len(self.result_decl.levels)):
            coordinate = (
                name
                if chained == level
                else self._loop_var_name(
                    self.loops[self.loop_positions[drivers[chained]]]
                )
            )
            coordinate_var = llir.Var(name=coordinate, type=llir.DataType.INT64)
            body.append(
                llir.VarInit(
                    var=llir.Var(
                        name=f"p{result_name}{chained}",
                        type=llir.DataType.INT64,
                    ),
                    value=(
                        coordinate_var
                        if chained == 0
                        else llir.Add(
                            left=llir.Mul(
                                left=llir.Var(
                                    name=f"p{result_name}{chained - 1}",
                                    type=llir.DataType.INT64,
                                ),
                                right=llir.Var(
                                    name=f"{result_name}{chained}_size",
                                    type=llir.DataType.INT64,
                                ),
                            ),
                            right=coordinate_var,
                        )
                    ),
                )
            )
        last = len(self.result_decl.levels) - 1
        body.append(
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}_values",
                        type=llir.DataType.NO_TYPE,
                    ),
                    index=llir.Var(
                        name=f"p{result_name}{last}",
                        type=llir.DataType.INT64,
                    ),
                    tensor_access=self._result_metadata(),
                ),
                value=llir.ArrayAccess(
                    array=llir.Var(
                        name=region.workspace.name,
                        type=_value_pointer_type(torch_dtype),
                    ),
                    index=llir.Var(
                        name=loop_var.name,
                        type=loop_var.type,
                    ),
                ),
                op=llir.AssignOp.ADD_ASSIGN,
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
            )
        )
        for_loop = llir.ForLoop(
            init=llir.VarInit(var=loop_var, value=llir.Literal(0)),
            cond=llir.BinOp(
                op="<",
                left=loop_var,
                right=llir.Var(
                    name=f"kTile_{name}",
                    type=llir.DataType.INT64,
                ),
            ),
            update=llir.Increment(var=loop_var),
            body=body,
            unroll=point.unroll,
        )
        return [
            llir.BlankLine(),
            llir.Comment("Lower consumer CIN"),
            for_loop,
        ]

    def _dense_loop_owns_result_assembly(self, position: int, loop: _Loop) -> bool:
        """Whether this dense loop owns the result's catch-up and close.

        The generic lowering gives that ownership to the dense loop driving
        the appended result's outermost coordinate.  Targets whose result
        carries several dense parents above one compressed level own it at
        the innermost dense parent instead, because the child segments are
        numbered by the flattened dense coordinate, which only that loop
        completes.
        """

        return (
            not self.result_is_dense
            and type(self.leaf) is AppendEntry
            and self._index_of(self.leaf.coords[0], "the appended row coordinate")
            == loop.index
        )

    def _lower_dense(self, position: int) -> llir.ForLoop:
        loop = self.loops[position]
        name = self._loop_var_name(loop)
        result_is_csr_row = self._dense_loop_owns_result_assembly(position, loop)
        input_resolves = self._input_resolves_at(loop)
        result_resolves = self._result_resolves_at(loop)
        loop_drives_an_input = any(
            per_tensor.get(level) == loop.index
            for symbol, per_tensor in self.level_drivers.items()
            if symbol != self.result_symbol
            for level in per_tensor
        )
        body: List[llir.Stmt] = []
        if result_is_csr_row:
            body.append(llir.Comment("Assemble COMPRESSED level"))
            body.append(
                self._assembly_catch_up(
                    loop, self._dense_assembly_close_level(position)
                )
            )
        body.append(llir.Comment("Resolve dense coordinates"))
        body.extend(input_resolves)
        if not loop_drives_an_input:
            # A broadcast loop iterates only the result; its position chain
            # is the loop's driving dense iterator, exactly as the legacy
            # dense lattice emits it.
            body.extend(result_resolves)
        elif result_resolves:
            body.append(llir.Comment("Resolve index into dense level of values array"))
            body.extend(result_resolves)
        body.extend(self._loop_children(position))
        if result_is_csr_row:
            body.append(llir.BlankLine())
            body.append(llir.Comment("Assembly compressed _level indices"))
            body.append(
                self._assembly_result_pos_set(
                    self._dense_assembly_close_level(position)
                )
            )
        loop_var = llir.Var(name=name, type=llir.DataType.INT64)
        for_loop = llir.ForLoop(
            init=llir.VarInit(var=loop_var, value=llir.Literal(0)),
            cond=llir.BinOp(op="<", left=loop_var, right=self._loop_bound_var(loop)),
            update=llir.Increment(var=loop_var),
            body=body,
        )
        for_loop.scorch_index_var = name
        self._record_emitted_loop(position, for_loop)
        return for_loop

    def _lower_tile_outer(self, position: int) -> llir.ForLoop:
        """The origin loop of one affine split, exactly as legacy emits it.

        ``for (int64_t k_out = 0; k_out < <bound>; k_out += kTile_k)`` —
        the origin steps by the width constant, the body carries no
        coordinate resolves (the origin is unreadable), and the width
        constant is declared once in the function preamble.
        """

        loop = self.loops[position]
        name = self.dimension_names[loop.dimension]
        bound = self._tile_bound_var(loop)
        loop_var = llir.Var(name=f"{name}_out", type=llir.DataType.INT64)
        for_loop = llir.ForLoop(
            init=llir.VarInit(var=loop_var, value=llir.Literal(0)),
            cond=llir.BinOp(op="<", left=loop_var, right=bound),
            update=llir.Assign(
                var=loop_var,
                value=llir.Var(name=f"kTile_{name}", type=llir.DataType.INT),
                op=llir.AssignOp.ADD_ASSIGN,
            ),
            body=self._loop_children(position),
        )
        for_loop.scorch_index_var = f"{name}_out"
        self._record_emitted_loop(position, for_loop)
        return for_loop

    def _lower_tile_inner(self, position: int) -> llir.ForLoop:
        """The point loop of one affine split, exactly as legacy emits it.

        The body first reconstructs the logical coordinate
        (``int64_t k = k_out + k_in;``), breaks past the ragged tail
        (``if (k >= <bound>) break;``), then continues with the ordinary
        dense-body emission for the logical loop.
        """

        loop = self.loops[position]
        name = self.dimension_names[loop.dimension]
        bound = self._tile_bound_var(loop)
        input_resolves = self._input_resolves_at(loop)
        result_resolves = self._result_resolves_at(loop)
        loop_drives_an_input = any(
            per_tensor.get(level) == loop.index
            for symbol, per_tensor in self.level_drivers.items()
            if symbol != self.result_symbol
            for level in per_tensor
        )
        body: List[llir.Stmt] = [
            llir.Comment("Resolve tiled index var"),
            llir.VarInit(
                var=llir.Var(name=name, type=llir.DataType.INT64),
                value=llir.Add(
                    left=llir.Var(name=f"{name}_out", type=llir.DataType.INT64),
                    right=llir.Var(name=f"{name}_in", type=llir.DataType.INT64),
                ),
            ),
            llir.IfThenElse(
                cond=llir.BinOp(
                    op=">=",
                    left=llir.Var(name=name, type=llir.DataType.INT),
                    right=llir.Var(name=bound.name, type=llir.DataType.INT),
                ),
                then_body=[llir.Break()],
            ),
            llir.Comment("Resolve dense coordinates"),
        ]
        body.extend(input_resolves)
        if not loop_drives_an_input:
            body.extend(result_resolves)
        elif result_resolves:
            body.append(llir.Comment("Resolve index into dense level of values array"))
            body.extend(result_resolves)
        body.extend(self._loop_children(position))
        loop_var = llir.Var(name=f"{name}_in", type=llir.DataType.INT64)
        for_loop = llir.ForLoop(
            init=llir.VarInit(var=loop_var, value=llir.Literal(0)),
            cond=llir.BinOp(
                op="<",
                left=loop_var,
                right=llir.Var(name=f"kTile_{name}", type=llir.DataType.INT),
            ),
            update=llir.Increment(var=loop_var),
            body=body,
            unroll=loop.node.unroll,
        )
        for_loop.scorch_index_var = f"{name}_in"
        self._record_emitted_loop(position, for_loop)
        return for_loop

    def tile_size_inits(self) -> List[llir.Stmt]:
        """Width-constant declarations, one per split, in nest order."""

        tile_loops = [loop for loop in self.loops if loop.kind is _TILE_OUTER]
        if not tile_loops:
            return []
        stmts: List[llir.Stmt] = [
            llir.BlankLine(),
            llir.Comment("Initialize tile sizes"),
        ]
        for loop in tile_loops:
            name = self.dimension_names[loop.dimension]
            stmts.append(
                llir.VarInit(
                    var=llir.Var(
                        name=f"kTile_{name}",
                        type=llir.DataType.CONSTEXPR_INT,
                    ),
                    value=llir.Literal(loop.node.width),
                )
            )
        return stmts

    def raw_loop_statements(self) -> List[llir.Stmt]:
        """The raw pre-pass loop-nest statements, legacy shape included.

        Panel and heap programs emit the *unpaneled, uncompacted* nest with
        no parallel marking: the legacy explicit-parallel route suppresses
        the emission-time auto gate and marks the selected row loop on the
        assembled function, and the panel wrap/windowing and heap
        compaction follow it there — so all of it happens in
        :meth:`complete_panel` / :meth:`complete_result_tile`, after the
        managed passes.
        """

        _TargetLowering._require_value_expression_unchanged(self)

        first_position = 0
        while self.loops[first_position].kind is _PANEL_OUTER:
            first_position += 1
        first = self.loops[first_position]
        stmts: List[llir.Stmt]
        if first.kind is _SPARSE:
            # The root-parent row loop of the mixed dense-leaf operand
            # chain: iterator initialization replaces the pre-loop blank
            # line at function scope, exactly the legacy outer-sparse shape.
            stmts = list(self._lower_sparse(first_position))
            if (
                self._cursor_is_coordinate(first.cursors[0])
                and self._coordinate_run_end(first.cursors[0]) is not None
            ):
                # The loop over a coordinate level with a level below it
                # steps from one run of equal coordinates to the next, so
                # its trip count is not known before it runs and the
                # parallel gate below has no counted loop to mark.  The
                # legacy lowering leaves it serial for a dense result as
                # well.  A rank-1 COO tensor is walked entry by entry, a
                # counted loop the gate treats like any other.
                return stmts
        elif first.kind is _MERGED:
            # A dense result's nest opening with a merge
            # (``_dense_result_merged_nest``).  It is a while loop over the
            # operands' root segments, which the parallel gate below has no
            # counted loop to mark, so it runs serially.
            return list(self._lower_merged(first_position))
        else:
            outer_loop = (
                self._lower_tile_outer(first_position)
                if first.kind is _TILE_OUTER
                else self._lower_dense(first_position)
            )
            stmts = [llir.BlankLine(), outer_loop]
        if self.panel is not None or self.result_tile is not None:
            return stmts
        if self.parallel is not None:
            # The legacy explicit-parallel route suppresses the
            # emission-time auto gate and marks the selected loop on the
            # assembled function; complete_parallel owns that marking.
            return stmts
        leaf_indices = self._leaf_indices()
        outer_index = self._loop_logical_index(first)
        outer_in_result = any(
            self._index_of(index, "store index") == outer_index
            for index in leaf_indices
        )
        if self.result_is_dense and outer_in_result:
            # The legacy gate: parallelize the outer loop only when the
            # result is dense and the outer coordinate addresses it.
            if any(loop.kind is _MERGED for loop in self.loops):
                # Merged nests iterate their cursors through while loops, and
                # the legacy marker runs before its nested statement lists
                # are flattened, so it cannot see the merge's position-array
                # initializers: the applied policy is the row-count-only
                # ``scorch_nthreads(-1, rows)`` form.  Byte parity requires
                # the same policy, so the position-array search is
                # deliberately given no statements to inspect.  The outer
                # loop follows a blank line when it is dense and its iterator
                # initialization when it walks stored coordinates.
                outer_loops = [stmt for stmt in stmts if type(stmt) is llir.ForLoop]
                if not outer_loops:
                    _fail(
                        "unsupported_program_shape",
                        "a dense result over a merged nest needs a counted "
                        "outer loop to parallelize",
                    )
                outer = cast(llir.ForLoop, outer_loops[0])
                outer.omp_parallel_for = True
                apply_parallel_policy(outer, body=())
            else:
                mark_first_for_loop_parallel(stmts, EMPTY_PARALLEL_WORKSPACE_CLUSTER)
        return stmts

    # True on the two classes that lower the all-compressed twin of a program
    # whose result is all-coordinate (COO): ``_CoordinateResultAssemblyLowering``
    # and ``_CoordinateResultOrderedKeyLowering``.  A COO result is assembled as
    # its twin is -- one entry appended per stored cell, in lexicographic order
    # of the storage levels -- so every structural decision of a family is the
    # twin's.  What differs is what an append stores: one coordinate on every
    # level, and no position array.  The emission points that write result
    # levels consult this flag.  It is a class constant, not instance state: a
    # target is sealed when it is constructed, its type included.
    _coordinate_result = False

    def _result_level_types(self) -> Tuple[LevelType, ...]:
        """The level types the result is declared with and assembled as."""

        if self._coordinate_result:
            return (LevelType.COORDINATE,) * len(self.result_decl.levels)
        return tuple(
            _LEVEL_KIND_TO_LEVEL_TYPE[level.kind] for level in self.result_decl.levels
        )

    def _coordinate_entry_appends(
        self, appends: List[llir.Stmt], upper: Sequence[llir.Expr]
    ) -> List[llir.Stmt]:
        """One appended entry of a COO result, from the twin's leaf append.

        ``appends`` is the twin's leaf append -- the value, an optional ``Set
        coordinates`` comment, the leaf level's coordinate, the leaf position
        increment -- and ``upper[level]`` the coordinate the entry has on each
        level above the leaf.  The entry stores all of them, innermost level
        first, which is the order the legacy lowering writes them in.
        """

        if not self._coordinate_result:
            return appends
        if (
            len(appends) not in (3, 4)
            or type(appends[0]) is not llir.FunctionCallStmt
            or (len(appends) == 4 and type(appends[1]) is not llir.Comment)
            or type(appends[-2]) is not llir.FunctionCallStmt
            or type(appends[-1]) is not llir.Increment
            or len(upper) != len(self.result_decl.levels) - 1
        ):
            _fail(
                "unsupported_sparse_output",
                "the leaf append of this family is not the value/coordinate "
                "append a coordinate result extends",
            )
        result_name = self.result_decl.name
        return [
            *appends[:-1],
            *(
                llir.FunctionCallStmt(
                    name=f"{result_name}{level}_crd.emplace_back",
                    args=[upper[level]],
                    result_storage=self._result_storage(
                        (RESULT_CRD, level, STORAGE_WRITE)
                    ),
                )
                for level in reversed(range(len(upper)))
            ),
            appends[-1],
        ]

    def _levels_bounded_in_kernel(self) -> Tuple[int, ...]:
        """The result levels whose dense blocks this target's body checks where
        they open (``torch_cpp_abi.dense_block_check``), so that the entry check
        leaves them to the body.  None, here: a target that emits the checks
        declares its blocks by overriding this.  A method of the class and not a
        record filled during emission, because the target's state is sealed
        after construction; the lowering checks the declaration against the
        finished function (``TorchCppKernelABI.require_bounded_levels_checked``)."""

        return ()

    def kernel_abi(self) -> TorchCppKernelABI:
        """The kernel's ABI.  Its result check declares the dense blocks the
        body bounds (:meth:`_levels_bounded_in_kernel`); its index bindings are
        the declared dimensions, a mode's dimension being the identity its
        extent must share (``DimensionDecl``)."""

        index_names, index_bindings = index_extent_bindings(
            [
                (
                    tuple(level.mode for level in self.decls[symbol].levels),
                    [
                        [
                            (dimension, self.dimension_names[dimension])
                            for dimension in self.decls[symbol].dimensions
                        ]
                    ],
                )
                for symbol in (self.result_symbol, *self._input_symbols)
            ]
        )
        return TorchCppKernelABI(
            index_names=index_names,
            index_bindings=index_bindings,
            result_levels_bounded_in_kernel=self._levels_bounded_in_kernel(),
            result_shape=self.shapes[self.result_symbol],
            result_level_types=self._result_level_types(),
            result_dtype=_SCALAR_TO_TORCH[self.decls[self.result_symbol].dtype],
            input_tensors=tuple(
                KernelTensorABI(
                    name=self.decls[symbol].name,
                    level_types=tuple(
                        _LEVEL_KIND_TO_LEVEL_TYPE[level.kind]
                        for level in self.decls[symbol].levels
                    ),
                    mode_order=tuple(level.mode for level in self.decls[symbol].levels),
                    shape=self.shapes[symbol],
                    dtype=_SCALAR_TO_TORCH[self.decls[symbol].dtype],
                )
                for symbol in self._input_symbols
            ),
        )

    def result_assembler(self) -> ResultTensorAssembler:
        # ``result_id`` is what lets the assembler mark the statements it emits.
        # Rebuilt rather than shared, for ``_result_storage_marker``'s reason: a
        # managed pass owns no program state, so nothing an emitted node can reach
        # aliases the plan's own identity object.
        return ResultTensorAssembler(
            name=self.result_decl.name,
            level_types=self._result_level_types(),
            dtype=_SCALAR_TO_TORCH[self.result_decl.dtype],
            result_id=SymbolId(self.result_symbol.value),
        )

    def result_size_inits(self) -> List[llir.Stmt]:
        stmts: List[llir.Stmt] = []
        for level, level_decl in enumerate(self.result_decl.levels):
            if level_decl.kind is not LevelKind.DENSE:
                continue
            stmts.append(
                llir.VarInit(
                    llir.Var(
                        name=f"{self.result_decl.name}{level}_size",
                        type=llir.DataType.INT64,
                    ),
                    value=llir.ArrayAccess(
                        array=llir.Var(
                            name="result_shape",
                            type=llir.DataType.INT64_SPAN,
                        ),
                        index=llir.Literal(
                            value=level,
                            data_type=llir.DataType.INT64,
                        ),
                    ),
                )
            )
        return stmts

    def value_array_ctypes(self) -> Tuple[Tuple[str, str], ...]:
        return tuple(
            (
                f"{self.decls[symbol].name}_val",
                dtype_to_c_datatype(_SCALAR_TO_TORCH[self.decls[symbol].dtype]).value,
            )
            for symbol in self._input_symbols
        )

    def complete_sparse_workspace(self, function: llir.Function) -> llir.Function:
        """Validate sparse-workspace post-pass effects when this family owns them."""

        return function

    def prepare_result_level_indices(
        self, statements: List[llir.Stmt]
    ) -> List[llir.Stmt]:
        """Prepare result-index initialization owned by this target."""

        return statements

    # -- assembly strategy ----------------------------------------------------

    def supported_assemblies(self) -> Tuple[str, ...]:
        """Every assembly strategy this family can emit.

        Every family emits a single-pass serial builder, so that strategy is
        never refused.  A family that can emit more overrides this.  A requested
        strategy outside the list fails closed with
        ``unsupported_assembly_host`` rather than being silently downgraded --
        insurance for a family added later, and a gate requires it to be
        unreachable over the legal domain.
        """

        return (DEFAULT_SERIAL_STRATEGY,)

    def unrecorded_assembly(self) -> str:
        """What this lowering assumes of a program that records no strategy.

        Not a choice.  Which strategy a sparse result is assembled with is
        decided by the automatic rule (:func:`.assembly_rule.automatic_assembly`)
        and recorded on the program before the lowering that emits its kernel is
        built: by the assembly stage for an automatic plan, by a requested
        schedule, or by the target entry for any other program
        (:func:`with_recorded_assembly`).  A lowering therefore sees a program
        without a strategy in two cases only: the result has dense levels only,
        and nothing is assembled; or the lowering was built to be asked which
        strategies it can emit (:func:`assembly_choices`) and emits no kernel.
        The answer is the serial single pass where the family emits it and the
        family's first strategy otherwise, and it reads no extent.
        """

        supported = self.supported_assemblies()
        if DEFAULT_SERIAL_STRATEGY in supported:
            return DEFAULT_SERIAL_STRATEGY
        return supported[0]

    def assembly_strategy(self) -> str:
        """The strategy this program is assembled with.

        The strategy the program records; :meth:`unrecorded_assembly` for a
        program that records none.  A recorded strategy this family cannot emit
        fails closed; a recorded strategy is never quietly replaced, because a
        caller who asked for one strategy and got another has no way to find
        out.
        """

        requested = self.program.assembly
        if requested is None:
            return self.unrecorded_assembly()
        strategy = requested.value
        if strategy not in self.supported_assemblies():
            _fail(
                UNSUPPORTED_ASSEMBLY_HOST,
                f"assembly strategy {strategy!r} is legal for this result but "
                f"{type(self).__name__} emits only "
                f"{', '.join(self.supported_assemblies())}",
            )
        return strategy

    def emittable_assemblies(self) -> Tuple[str, ...]:
        """Every strategy a plan can record for THIS program and get a kernel.

        :meth:`supported_assemblies` answers for the family.  This answers for
        the program, which is what a scheduler choosing a strategy needs: a
        recorded strategy in this tuple is emitted, and one outside it is
        refused with ``unsupported_assembly_host`` or
        ``unsupported_assembly_strategy``.  The family's list is the exact
        answer for a family whose strategies do not depend on the program.

        A family may have to emit its serial body to answer, so this is asked of
        a lowering built for the question and then discarded
        (:func:`assembly_choices`), never of the one that emits the kernel.
        """

        return self.supported_assemblies()

    def stored_entry_source(self) -> Optional[SymbolId]:
        """The input whose stored entries this lowering stores as the result's.

        ``None``: the result stores the entries its statements write.  A program
        that names an input (``LoopProgram.entries_of``) is lowered only by a
        family that answers with that input (:func:`_select_lowering`).
        """

        return None

    def assembly_split_extent(self) -> Optional[int]:
        """How many parts a parallel assembly of this program is split into, at most.

        The automatic rule (:func:`.assembly_rule.automatic_assembly`) prefers a
        parallel strategy only from a count that can reach two workers.  A
        parallel assembly splits the result's first level, so the count is that
        level's extent, ``None`` for a scalar result.  A family that splits
        something else answers for what it splits.
        """

        return next(iter(self.shapes[self.result_symbol]), None)

    def owns_two_phase_output(self) -> bool:
        """Whether the shared compressed-Where pass owns this result's assembly.

        Answered from the resolved strategy rather than from the class, which is
        the whole point of the change: which assembly a program gets is a
        scheduling decision, and a virtual returning a constant per class cannot
        express one.  The hard coupling in ``lower_loopir_to_llir`` still
        requires this to agree exactly with whether the pass took ownership; only
        the value is now a function of the plan.
        """

        return self.assembly_strategy() in TWO_PASS_STRATEGIES

    # -- accumulation structure -----------------------------------------------

    def supported_accumulators(self) -> Tuple[str, ...]:
        """Every sparse accumulation structure this family can emit.

        Empty by default, and that is the truthful answer for a family with no
        sparse accumulation workspace: there is no structure to choose, so an
        explicit request fails closed with ``unsupported_accumulator_host``
        rather than being accepted and ignored.  A family that has one overrides
        this with what it can actually emit.
        """

        return ()

    def default_accumulator(self) -> Optional[str]:
        """The structure this family chooses when the plan records none.

        ``None``, on every family, and that is today's state stated rather than
        dressed up: no family CHOOSES an accumulation structure.  Where the
        shared two-phase pass fires it substitutes its own, and where it does not
        the family's declaration stands.  ``None`` leaves both of those exactly
        as they are, which is what makes an automatically scheduled program emit
        the kernel it emitted before this field existed.

        Naming a token here instead would mean re-deriving the pass's own trigger
        in this layer, and a scheduling rule living in two layers is the defect
        that cost twelve cells at review section 57.5.  This is the seam a
        selector replaces, and section 67.3's numbers are what it should be built
        on.
        """

        return None

    def accumulator_structure(self) -> Optional[str]:
        """The structure this program accumulates through.

        The plan's recorded structure if it has one, else this family's default.
        A recorded structure this family cannot emit fails closed; it is never
        quietly replaced, because a caller who asked for one structure and got
        another has no way to find out.
        """

        requested = self.program.accumulator
        if requested is None:
            return self.default_accumulator()
        structure = requested.value
        if structure not in self.supported_accumulators():
            supported = ", ".join(self.supported_accumulators()) or "no structure"
            _fail(
                UNSUPPORTED_ACCUMULATOR_HOST,
                f"accumulation structure {structure!r} is legal for this result "
                f"but {type(self).__name__} emits {supported}",
            )
        return structure

    def require_accumulator_without_two_phase(self) -> None:
        """Refuse a structure only the two-phase transform could have produced.

        Called once by the shared driver on every program the transform does NOT
        own, so no family can forget it.  Without the transform the emitted
        structure is whatever the family declared -- the coordinate list -- so a
        request for the chained structure cannot be honoured and is refused here
        rather than accepted and dropped.  A request for the coordinate list is
        honoured, and honouring it happens to change nothing.
        """

        if self.accumulator_structure() == CHAINED_ACCUMULATOR_STRUCTURE:
            _fail(
                UNSUPPORTED_ACCUMULATOR_STRUCTURE,
                f"accumulation structure {CHAINED_ACCUMULATOR_STRUCTURE!r} is "
                "produced by the two-phase assembly transform, and no two-phase "
                "assembly owns this program's output",
            )

    def compressed_where_pass_spec(
        self, compile_options: CompileOptions
    ) -> Optional[CompressedWhereOpenMPPassSpec]:
        """The two-phase pass configuration for families that own one."""

        return None

    def _two_phase_spec(
        self,
        compile_options: CompileOptions,
        workspace_decl: Optional[SparseWorkspaceDecl],
        outer_cell: Optional["OuterCellDomain"] = None,
    ) -> Optional[CompressedWhereOpenMPPassSpec]:
        """The shared two-phase configuration, derived from this receiver.

        ``workspace_decl`` is ``None`` for a loop nest that accumulates through
        no workspace: each result entry is a scalar reduction appended in loop
        order.  The pass then has no declaration to look for, hoist or pool, and
        the value type it allocates the result with is the result's own.

        One definition for every family that can host the strategy.  ``None``
        when the resolved strategy is not a two-pass one, which keeps the hard
        coupling in :func:`lower_loopir_to_llir` exact: the shared pass takes
        ownership if and only if the family claims it, and both answers come
        from the same resolved strategy instead of from the class.

        ``compressed_levels`` is DERIVED from the receiver rather than hardcoded.
        The shared pass validates that it is exactly ``(1, ..., rank-1)`` and is
        generic in the arity throughout -- legacy drives it with two levels on
        these programs already -- so deriving it is what the pass was always
        written to accept.

        ``outer_cell`` states how the outer loop's iterations number the
        receiver's cells, for a family whose outer loop does not iterate the
        dense level itself.  Omitting it -- which every family with a dense outer
        loop does -- leaves the pass deriving both facts from the loop header, so
        the emission is unchanged.

        The resolved accumulation structure travels with it.  ``None`` -- no
        decision -- leaves the pass substituting exactly where it substitutes
        today, which is what keeps this byte-neutral; a recorded structure is
        honoured or refused by the pass, which is the only layer that knows
        whether the emitted body gives it a declaration to substitute.  The
        chained structure additionally needs a single-component key, because its
        chain lives in an array indexed by the key itself, and that fact lives
        here.
        """

        strategy = self.assembly_strategy()
        if strategy not in TWO_PASS_STRATEGIES:
            return None
        from ..compressed_where_openmp_pass import CompressedWhereOpenMPContext

        accumulator = self.accumulator_structure()
        if (
            workspace_decl is not None
            and accumulator == CHAINED_ACCUMULATOR_STRUCTURE
            and not single_coordinate_key(len(workspace_decl.key_dimensions))
        ):
            _fail(
                UNSUPPORTED_ACCUMULATOR_STRUCTURE,
                f"accumulation structure {accumulator!r} chains its occupancy "
                "through an array indexed by the key, so it requires a key of "
                f"exactly one component; {workspace_decl.name!r} has "
                f"{len(workspace_decl.key_dimensions)}",
            )

        if not _partitionable_receiver(self.result_decl):
            _fail(
                UNSUPPORTED_ASSEMBLY_STRATEGY,
                f"assembly strategy {strategy!r} requires a result whose level "
                "zero is dense with every level below it compressed; "
                f"{self.result_decl.name!r} does not have one",
            )
        levels = compressed_levels_of(
            tuple(
                LEVEL_KIND_TO_LEVEL_TYPE[level.kind]
                for level in self.result_decl.levels
            )
        )
        torch_dtype = _SCALAR_TO_TORCH[
            self.result_decl.dtype if workspace_decl is None else workspace_decl.dtype
        ]
        return CompressedWhereOpenMPPassSpec(
            CompressedWhereOpenMPContext(
                result_name=self.result_decl.name,
                # The managed pass must not be able to mutate the SymbolId
                # that keys this lowering's verified program state.
                result_id=SymbolId(self.result_symbol.value),
                compressed_levels=levels,
                result_assembler=self.result_assembler(),
                workspace_name=(
                    None if workspace_decl is None else workspace_decl.name
                ),
                workspace_ctype=dtype_to_c_datatype(torch_dtype).value,
                compile_options=compile_options,
                parallel=strategy == "two_pass_parallel",
                outer_cell=outer_cell,
                accumulator=accumulator,
                bound_position_arrays=self.kernel_abi().bound_position_arrays(),
            )
        )

    def _outer_cell_domain(self) -> "OuterCellDomain":
        """How this program's outermost loop numbers the receiver's cells.

        The cell count is the same dimension extent
        :meth:`_assembly_catch_up_bound` numbers the same segments with, so the
        counting pass and the single pass cannot disagree about how many there
        are.  The cell index is the loop's coordinate: its variable for a dense
        loop, and the coordinate that loop resolves for a stored one -- spelled as
        the subscript into the cursor's coordinate array rather than as the
        variable the body declares, because the fill phase's base loads are the
        body's first statements and an expression has no declaration to wait for.
        """

        from ..compressed_where_openmp_pass import OuterCellDomain

        outer = self.loops[0]
        count = self._loop_bound_var(outer)
        if outer.kind is _DENSE:
            index: llir.Expr = llir.Var(
                name=self._loop_var_name(outer),
                type=llir.DataType.INT64,
            )
        else:
            cursor = outer.cursors[0]
            index = llir.ArrayAccess(
                array=self._cursor_crd_array(cursor),
                index=llir.Var(
                    name=self._cursor_position_name(cursor),
                    type=llir.DataType.INT,
                ),
            )
        return OuterCellDomain(index=index, count=count)

    # -- panel completion ----------------------------------------------------

    def _record_emitted_loop(self, position: int, loop: llir.ForLoop) -> None:
        """Snapshot one chain-loop header before managed passes can touch it."""

        if self.panel is None and self.result_tile is None and self.parallel is None:
            return
        header = llir.ForLoop(
            init=loop.init,
            cond=loop.cond,
            update=loop.update,
            body=[],
            omp_parallel_for=loop.omp_parallel_for,
            omp_schedule=loop.omp_schedule,
            unroll=loop.unroll,
            simd=loop.simd,
            pre_parallel_body=loop.pre_parallel_body,
            post_parallel_body=loop.post_parallel_body,
            omp_num_threads=loop.omp_num_threads,
            omp_chunk_expr=loop.omp_chunk_expr,
            before_parallel_body=loop.before_parallel_body,
        )
        header.scorch_index_var = loop.scorch_index_var
        snapshot = LLIRRewriter(
            LLIRTraversalContext(
                stage="LoopIR target lowering",
                pass_name="snapshot_panel_loop_header",
            )
        ).rewrite(header)
        if type(snapshot) is not llir.ForLoop:
            _fail(
                "panel_completion_lost",
                "the panel loop-header snapshot did not remain a ForLoop",
            )
        self._emitted_loop_headers[position] = snapshot

    @staticmethod
    def _nested_statement_lists(stmt: llir.Stmt) -> List[List[llir.Stmt]]:
        lists: List[List[llir.Stmt]] = []
        if isinstance(stmt, (llir.ForLoop, llir.WhileLoop, llir.ForLoopAuto)):
            state = object.__getattribute__(stmt, "__dict__")
            if type(state) is not dict or type(state.get("body")) is not list:
                _fail(
                    "panel_completion_lost",
                    "a control statement in the completed panel has malformed "
                    "stored body state",
                )
            lists.append(state["body"])
        elif isinstance(stmt, llir.IfThenElse):
            state = object.__getattribute__(stmt, "__dict__")
            required = ("then_body", "else_body", "then_body_list")
            if type(state) is not dict or any(name not in state for name in required):
                _fail(
                    "panel_completion_lost",
                    "a conditional in the completed panel has malformed "
                    "stored branch state",
                )
            for name in ("then_body", "else_body"):
                body = state[name]
                if body is not None:
                    if type(body) is not list:
                        _fail(
                            "panel_completion_lost",
                            "a conditional panel branch is not an owned list",
                        )
                    lists.append(body)
            branches = state["then_body_list"]
            if branches is not None:
                if type(branches) is not list or any(
                    type(branch) is not list for branch in branches
                ):
                    _fail(
                        "panel_completion_lost",
                        "conditional panel branches are not owned lists",
                    )
                lists.extend(branches)
        return lists

    def _locate_statement(
        self, stmts: List[llir.Stmt], target: llir.Stmt
    ) -> Optional[Tuple[List[llir.Stmt], int]]:
        """Find one statement object by identity within nested lists."""

        for index, stmt in enumerate(stmts):
            if stmt is target:
                return stmts, index
            for nested in self._nested_statement_lists(stmt):
                located = self._locate_statement(nested, target)
                if located is not None:
                    return located
        return None

    def _for_loops_with_owners(
        self, stmts: List[llir.Stmt]
    ) -> List[Tuple[llir.ForLoop, Optional[llir.Stmt]]]:
        """Collect loops with the control statement owning their body list."""

        found: List[Tuple[llir.ForLoop, Optional[llir.Stmt]]] = []
        active: Set[int] = set()
        visited: Set[int] = set()

        def enter(value: object) -> None:
            marker = id(value)
            if marker in active:
                _fail(
                    "panel_completion_lost",
                    "the assembled panel loop structure is cyclic",
                )
            if marker in visited:
                _fail(
                    "panel_completion_lost",
                    "the assembled panel loop structure shares statement " "ownership",
                )
            active.add(marker)
            visited.add(marker)

        def walk(
            statements: List[llir.Stmt],
            owner: Optional[llir.Stmt],
            depth: int,
        ) -> None:
            if depth > 256:
                _fail(
                    "panel_completion_lost",
                    "the assembled panel loop structure is excessively deep",
                )
            if type(statements) is not list:
                _fail(
                    "panel_completion_lost",
                    "the assembled panel loop structure is not list-owned",
                )
            enter(statements)
            try:
                for stmt in statements:
                    if type(stmt) not in SUPPORTED_LLIR_STATEMENT_NODE_TYPES:
                        _fail(
                            "panel_completion_lost",
                            "the assembled panel contains an unknown or "
                            "non-statement member",
                        )
                    enter(stmt)
                    try:
                        if isinstance(stmt, llir.ForLoop):
                            found.append((stmt, owner))
                        for nested in self._nested_statement_lists(stmt):
                            walk(nested, stmt, depth + 1)
                    finally:
                        active.discard(id(stmt))
            finally:
                active.discard(id(statements))

        walk(stmts, None, 0)
        return found

    @classmethod
    def _panel_loop_header_matches(
        cls, actual: llir.ForLoop, expected: llir.ForLoop
    ) -> bool:
        """Whether a post-pass loop retains its complete pre-pass header."""

        if type(actual) is not llir.ForLoop or type(expected) is not llir.ForLoop:
            return False
        field_names = (
            "init",
            "cond",
            "update",
            "omp_parallel_for",
            "omp_schedule",
            "unroll",
            "simd",
            "omp_num_threads",
            "omp_chunk_expr",
            "before_parallel_body",
            "pre_parallel_body",
            "post_parallel_body",
            "scorch_index_var",
        )
        compatibility_fields = (
            "_use_atomic_scheduling",
            "_atomic_chunk_var",
            "_atomic_counter_var",
            "_loop_bound",
        )
        actual_state = object.__getattribute__(actual, "__dict__")
        expected_state = object.__getattribute__(expected, "__dict__")
        actual_names = cls._exact_state_field_names(actual_state)
        expected_names = cls._exact_state_field_names(expected_state)
        if actual_names is None or expected_names is None:
            return False
        if any(
            field_name not in actual_names or field_name not in expected_names
            for field_name in (*field_names, "body")
        ):
            return False
        if type(actual_state["body"]) is not list:
            return False
        for field_name in field_names:
            actual_value = actual_state[field_name]
            expected_value = expected_state[field_name]
            if not cls._exact_panel_state_matches(actual_value, expected_value):
                return False
        for field_name in compatibility_fields:
            if (field_name in actual_names) != (field_name in expected_names):
                return False
            if field_name in actual_names:
                actual_value = actual_state[field_name]
                expected_value = expected_state[field_name]
                if not cls._exact_panel_state_matches(actual_value, expected_value):
                    return False
        return True

    @staticmethod
    def _exact_state_field_names(value: object) -> Optional[Tuple[str, ...]]:
        """Return sorted exact-string keys without invoking forged equality."""

        if type(value) is not dict:
            return None
        names = tuple(value)
        if any(type(name) is not str for name in names):
            return None
        return tuple(sorted(cast(Tuple[str, ...], names)))

    @classmethod
    def _panel_var_state_is_valid(cls, value: object) -> bool:
        """Whether an exact Var owns complete, type-correct stored state."""

        if type(value) is not llir.Var:
            return False
        state = object.__getattribute__(value, "__dict__")
        required = ("name", "type", "is_ptr", "is_restrict", "tensor_access")
        state_names = cls._exact_state_field_names(state)
        if state_names is None or any(name not in state_names for name in required):
            return False
        if (
            type(state["name"]) is not str
            or not state["name"].isidentifier()
            or type(state["type"]) is not llir.DataType
            or type(state["is_ptr"]) is not bool
            or type(state["is_restrict"]) is not bool
        ):
            return False
        metadata = state["tensor_access"]
        if metadata is None:
            return True
        if type(metadata) is not llir.TensorAccessMetadata:
            return False
        metadata_state = object.__getattribute__(metadata, "__dict__")
        if type(metadata_state) is not dict:
            return False
        index_ids = metadata_state.get("index_ids")
        return (
            type(metadata_state.get("access_id")) is AccessId
            and type(metadata_state.get("tensor_id")) is SymbolId
            and type(index_ids) is tuple
            and all(type(index_id) is IndexId for index_id in index_ids)
            and type(metadata_state.get("role")) is llir.TensorAccessRole
        )

    @classmethod
    def _exact_panel_state_matches(
        cls,
        actual: object,
        expected: object,
        active: Optional[Set[Tuple[int, int]]] = None,
        depth: int = 0,
    ) -> bool:
        """Compare a captured LLIR subtree without invoking forged ``__eq__``."""

        if type(actual) is not type(expected) or depth > 256:
            return False
        if actual is None:
            return True
        if type(actual) in (bool, int, float, str, llir.DataType):
            return actual == expected
        if isinstance(actual, Enum):
            return actual is expected
        if type(actual) in (AccessId, SymbolId, IndexId):
            actual_state = object.__getattribute__(actual, "__dict__")
            expected_state = object.__getattribute__(expected, "__dict__")
            actual_names = cls._exact_state_field_names(actual_state)
            expected_names = cls._exact_state_field_names(expected_state)
            return bool(
                actual_names == ("value",)
                and expected_names == ("value",)
                and type(actual_state["value"]) is int
                and type(expected_state["value"]) is int
                and actual_state["value"] == expected_state["value"]
            )
        if type(actual) is llir.TensorAccessMetadata:
            actual_state = object.__getattribute__(actual, "__dict__")
            expected_state = object.__getattribute__(expected, "__dict__")
            field_names = ("access_id", "tensor_id", "index_ids", "role")
            expected_field_names = tuple(sorted(field_names))
            if (
                cls._exact_state_field_names(actual_state) != expected_field_names
                or cls._exact_state_field_names(expected_state) != expected_field_names
            ):
                return False
            if active is None:
                active = set()
            pair = (id(actual), id(expected))
            if pair in active:
                return False
            active.add(pair)
            try:
                return all(
                    cls._exact_panel_state_matches(
                        actual_state[field_name],
                        expected_state[field_name],
                        active,
                        depth + 1,
                    )
                    for field_name in field_names
                )
            finally:
                active.remove(pair)
        if type(actual) in (llir.ResultStorageMetadata, llir.ResultStorageReference):
            # The statement-level result-storage marker and one of its references,
            # on exactly the same terms as the access provenance above: frozen
            # value state whose leaves are an identity, two enums, an int and
            # ``None``, compared field by field rather than through ``__eq__``.
            #
            # WITHOUT THESE TWO BRANCHES the fall-through ``return False`` below
            # rejects two structurally identical statements whenever one carries a
            # marker, which turns a program that compiled before the marker
            # existed into a structured refusal at whichever ``_fail`` the caller
            # raises.  That was measured directly: this comparator returned
            # ``False`` for a marked pair and ``True`` for the same pair unmarked,
            # while its sibling ``_exact_sparse_completion_matches`` -- which was
            # given its branch -- returned ``True`` for both.
            #
            # ``references`` is a tuple and the enum, identity, int and ``None``
            # leaves all have branches above, so recursion finishes the job and
            # this adds no new leaf rule.
            actual_state = object.__getattribute__(actual, "__dict__")
            expected_state = object.__getattribute__(expected, "__dict__")
            # A distinct name from the ``field_names`` the metadata branch above
            # binds: reusing it would widen that variable's inferred type and add
            # a mypy finding, and the static baseline is a gate here.
            marker_field_names: Tuple[str, ...] = (
                ("tensor_id", "references")
                if type(actual) is llir.ResultStorageMetadata
                else ("array", "level", "direction")
            )
            expected_marker_names = tuple(sorted(marker_field_names))
            if (
                cls._exact_state_field_names(actual_state) != expected_marker_names
                or cls._exact_state_field_names(expected_state) != expected_marker_names
            ):
                return False
            if active is None:
                active = set()
            pair = (id(actual), id(expected))
            if pair in active:
                return False
            active.add(pair)
            try:
                return all(
                    cls._exact_panel_state_matches(
                        actual_state[field_name],
                        expected_state[field_name],
                        active,
                        depth + 1,
                    )
                    for field_name in marker_field_names
                )
            finally:
                active.remove(pair)
        if isinstance(actual, llir.Node):
            actual_state = object.__getattribute__(actual, "__dict__")
            expected_state = object.__getattribute__(expected, "__dict__")
            actual_names = cls._exact_state_field_names(actual_state)
            expected_names = cls._exact_state_field_names(expected_state)
            if (
                actual_names is None
                or expected_names is None
                or actual_names != expected_names
            ):
                return False
            if active is None:
                active = set()
            pair = (id(actual), id(expected))
            if pair in active:
                return False
            active.add(pair)
            try:
                return all(
                    cls._exact_panel_state_matches(
                        actual_state[name],
                        expected_state[name],
                        active,
                        depth + 1,
                    )
                    for name in actual_names
                )
            finally:
                active.remove(pair)
        if type(actual) in (list, tuple):
            actual_sequence = cast(Any, actual)
            expected_sequence = cast(Any, expected)
            if len(actual_sequence) != len(expected_sequence):
                return False
            if active is None:
                active = set()
            pair = (id(actual), id(expected))
            if pair in active:
                return False
            active.add(pair)
            try:
                return all(
                    cls._exact_panel_state_matches(
                        actual_item,
                        expected_item,
                        active,
                        depth + 1,
                    )
                    for actual_item, expected_item in zip(
                        actual_sequence, expected_sequence
                    )
                )
            finally:
                active.remove(pair)
        return False

    def _completed_panel_chain(
        self, function: llir.Function
    ) -> Dict[int, llir.ForLoop]:
        """Re-identify the exact direct chain represented before the passes."""

        expected_positions = tuple(
            position
            for position, loop in enumerate(self.loops)
            if loop.kind is not _PANEL_OUTER
        )
        found = self._for_loops_with_owners(function.body)
        if len(found) != len(expected_positions):
            _fail(
                "panel_completion_lost",
                "the assembled function does not carry exactly the emitted "
                "chain loops; the structural completion refuses to guess",
            )
        completed: Dict[int, llir.ForLoop] = {}
        prior: Optional[llir.ForLoop] = None
        for position, (actual, owner) in zip(expected_positions, found):
            snapshot = self._emitted_loop_headers.get(position)
            if (
                snapshot is None
                or owner is not prior
                or not self._panel_loop_header_matches(actual, snapshot)
            ):
                _fail(
                    "panel_completion_lost",
                    "the assembled function's direct loop chain disagrees "
                    "with the detached pre-pass headers",
                )
            completed[position] = actual
            prior = actual
        if set(self._emitted_loop_headers) != set(expected_positions):
            _fail(
                "panel_completion_lost",
                "the panel's emitted loop-header snapshots are incomplete",
            )
        return completed

    def complete_panel(self, function: llir.Function) -> llir.Function:
        """Mark, window, and wrap the panel on the assembled function.

        This runs at exactly the legacy pipeline position: the managed
        passes transformed the unpaneled, unmarked statements, the
        function is assembled, and only then does the legacy route mark
        the explicit parallel row loop
        (``CINLowerer._apply_explicit_parallel_schedule``), rewrite the
        compressed loop's bounds to the coordinate window, wrap the panel
        origin loop, and prepend the width constant
        (``schedule_lowerer._apply_panel_tile``).  Rewrite targets are
        located by chain position over the preserved loop skeleton and
        cross-checked against the retained emission records; any
        disagreement fails closed instead of guessing.
        """

        if self.panel is None:
            return function
        end_snapshot = self._window_end_snapshot
        if end_snapshot is None:
            _fail(
                "panel_completion_lost",
                "the panel's emitted statements were never recorded",
            )
        completed = self._completed_panel_chain(function)
        window_loop = completed[self.window_position]
        row_loop = completed[self.panel_row_position]
        wrapped_loop = completed[self.panel_position + 1]
        located_window = self._locate_statement(function.body, window_loop)
        located_wrap = self._locate_statement(function.body, wrapped_loop)
        if located_window is None or located_wrap is None:
            _fail(
                "panel_completion_lost",
                "the verified panel chain cannot be located in the function",
            )
        window_container, window_index = located_window
        end_candidates: List[Tuple[int, llir.VarInit]] = []
        for index, stmt in enumerate(window_container):
            if type(stmt) is not llir.VarInit:
                continue
            state = object.__getattribute__(stmt, "__dict__")
            required = ("var", "value", "op", "cast")
            if (
                type(state) is not dict
                or any(field_name not in state for field_name in required)
                or not self._panel_var_state_is_valid(state.get("var"))
                or not isinstance(state.get("value"), llir.Expr)
                or type(state.get("op")) is not str
                or type(state.get("cast")) is not bool
            ):
                _fail(
                    "panel_completion_lost",
                    "a variable initialization beside the panel window has "
                    "malformed stored state",
                )
            if self._exact_panel_state_matches(state["var"], end_snapshot.var):
                end_candidates.append((index, stmt))
        if (
            len(end_candidates) != 1
            or not self._exact_panel_state_matches(end_candidates[0][1], end_snapshot)
            or end_candidates[0][0] >= window_index
            or any(
                type(statement) is not llir.BlankLine
                for statement in window_container[
                    end_candidates[0][0] + 1 : window_index
                ]
            )
        ):
            _fail(
                "panel_completion_lost",
                "the window's iterator end declaration does not exactly "
                "precede the loop with its detached pre-pass state",
            )
        end_index, located_end_init = end_candidates[0]
        end_container = window_container
        located_end = (end_container, end_index)
        end_init = located_end_init

        # 1. Explicit parallel marking of the row loop, exactly as the
        # legacy explicit-parallel schedule applies it post-assembly (the
        # panel family carries no CIN workspace, so the cluster is empty).
        expected_marked = LLIRRewriter(
            LLIRTraversalContext(
                stage="LoopIR target lowering",
                pass_name="snapshot_panel_parallel_policy",
            )
        ).rewrite(row_loop)
        if type(expected_marked) is not llir.ForLoop:
            _fail(
                "panel_completion_lost",
                "the panel row-loop policy snapshot did not remain a ForLoop",
            )
        if self.parallel is None:
            expected_marked.omp_parallel_for = True
            expected_marked.omp_schedule = "dynamic, 64"
            apply_parallel_policy(expected_marked)
            mark_first_for_loop_parallel(
                [row_loop],
                EMPTY_PARALLEL_WORKSPACE_CLUSTER,
            )
        else:
            policy_spec = self._parallel_work_policy_spec(
                "panel_completion_lost",
            )
            self._apply_expected_parallel_marker(expected_marked)
            mark_first_for_loop_parallel(
                [row_loop],
                EMPTY_PARALLEL_WORKSPACE_CLUSTER,
            )
            if not self._panel_loop_header_matches(row_loop, expected_marked):
                _fail(
                    "panel_completion_lost",
                    "the panel's selected row loop did not acquire the "
                    "unmodified legacy parallel marker state",
                )
            self._apply_selected_parallel_policy(
                expected_marked,
                policy_spec,
                "panel_completion_lost",
                invoke_marker=False,
            )
            self._apply_selected_parallel_policy(
                row_loop,
                policy_spec,
                "panel_completion_lost",
                invoke_marker=False,
            )
        if not self._panel_loop_header_matches(row_loop, expected_marked):
            _fail(
                "panel_completion_lost",
                "the panel's selected row loop did not acquire the required "
                "sparse parallel policy",
            )
        self._panel_parallel_snapshot = expected_marked

        # 2. Window the compressed loop: capture the row end, derive the
        # search-based panel begin/end, and start the loop at the window.
        cursor = self.loops[self.window_position].cursors[0]
        position_name = self._cursor_position_name(cursor)
        dimension_name = self.dimension_names[self.panel.dimension]
        panel_var = f"{dimension_name}_out"
        panel_end_var = f"{panel_var}_end"
        row_end = f"{position_name}_row_end"
        panel_begin = f"{position_name}_panel_begin"
        row_end_value = llir.Var(row_end, end_init.var.type)
        panel_begin_value = llir.Var(panel_begin, end_init.var.type)
        row_begin = llir.ArrayAccess(
            array=self._cursor_pos_array(cursor),
            index=self._cursor_parent_var(cursor),
        )
        lower_value = _panel_bound_expression(
            self._cursor_crd_array(cursor),
            row_begin,
            row_end_value,
            llir.Var(panel_var, llir.DataType.INT64),
        )
        upper_value = _panel_bound_expression(
            self._cursor_crd_array(cursor),
            panel_begin_value,
            row_end_value,
            llir.Var(panel_end_var, llir.DataType.INT64),
        )
        end_container, end_index = located_end
        end_container[end_index : end_index + 1] = [
            llir.VarInit(
                var=llir.Var(row_end, end_init.var.type),
                value=end_init.value,
            ),
            llir.VarInit(
                var=llir.Var(panel_begin, end_init.var.type),
                value=lower_value,
            ),
            llir.VarInit(var=end_init.var, value=upper_value),
        ]
        if type(window_loop.init) is not llir.VarInit:
            _fail(
                "panel_completion_lost",
                "the verified panel window no longer has its iterator " "initializer",
            )
        window_loop.init.value = llir.Var(panel_begin, end_init.var.type)

        # 3. Wrap the loop below the panel's chain position in the origin
        # loop, with the clamped window end declared at its head.
        bound_name = (
            f"{self.decls[self.panel.bound_tensor].name}"
            f"{self.panel.bound_level}_size"
        )
        tile_var = f"kTile_{dimension_name}"
        panel_loop = llir.ForLoop(
            init=llir.VarInit(
                var=llir.Var(panel_var, llir.DataType.INT64),
                value=llir.Literal(0),
            ),
            cond=llir.BinOp(
                op="<",
                left=llir.Var(panel_var, llir.DataType.INT64),
                right=llir.Var(bound_name, llir.DataType.INT64),
            ),
            update=llir.Assign(
                var=llir.Var(panel_var, llir.DataType.INT64),
                value=llir.Var(tile_var, llir.DataType.INT64),
                op=llir.AssignOp.ADD_ASSIGN,
            ),
            body=[
                llir.VarInit(
                    var=llir.Var(panel_end_var, llir.DataType.INT64),
                    value=llir.FunctionCall(
                        name="std::min",
                        args=[
                            llir.Add(
                                llir.Var(panel_var, llir.DataType.INT64),
                                llir.Var(tile_var, llir.DataType.INT64),
                            ),
                            llir.Var(bound_name, llir.DataType.INT64),
                        ],
                    ),
                ),
                wrapped_loop,
            ],
        )
        panel_loop.scorch_index_var = panel_var
        wrap_container, wrap_index = located_wrap
        wrap_container[wrap_index] = panel_loop

        # 4. The width constant at the top of the function body, exactly
        # where the legacy pass prepends it.
        function.body[0:0] = [
            llir.Comment(f"Initialize {dimension_name} panel tile size"),
            llir.VarInit(
                var=llir.Var(tile_var, llir.DataType.CONSTEXPR_INT),
                value=llir.Literal(self.panel.width),
            ),
            llir.BlankLine(),
        ]
        if self.relayout is not None or self.result_tile is not None:
            # The heap and relayout completions run next on this same
            # assembled function and consume the loops this completion has
            # already re-identified and created — retained object identity,
            # never a second discovery pass.  The validated heap/relayout
            # chains place the pack origin at chain position 0.
            self._panel_completion = (
                completed[0],
                panel_loop,
                row_loop,
                window_loop,
            )
        return function

    def complete_relayout(self, function: llir.Function) -> llir.Function:
        """Stage the packed operand on the assembled function.

        A no-op without a validated staging region; otherwise the full
        legacy relayout completion, driven by retained completion objects
        and typed emission spellings (see ``_complete_relayout_impl``).
        """

        if self.relayout is None:
            return function
        return _complete_relayout_impl(self, function)

    def complete_result_tile(self, function: llir.Function) -> llir.Function:
        """Compact the heap result tile on the assembled function.

        A no-op without a validated accumulation region; otherwise the full
        legacy heap completion — parallel row marking for the bare chain,
        the exact-one compact redirection, zero-fill removal, per-strip
        init and copy-out groups, and the reusable storage block — between
        the panel and relayout completions, exactly the legacy
        ``apply_schedule_to_llir`` order (see
        ``_complete_result_tile_impl``).
        """

        if self.result_tile is None:
            return function
        return _complete_result_tile_impl(self, function)

    def complete_parallel(self, function: llir.Function) -> llir.Function:
        """Mark the abstract parallel selection on the assembled function.

        Runs first among the completions — exactly where the legacy route
        applies ``CINLowerer._apply_explicit_parallel_schedule`` before its
        schedule lowering — for direct and stack routes.  Panel (including
        relayout) and heap completions own their corresponding marking after
        assembly.  The complete selected-loop ancestor chain is
        re-identified against detached pre-pass headers, the program and
        primitive selection snapshot are revalidated, and the shared legacy
        marker is checked independently before the exact owned work policy is
        realized.  Exactly one final marking may survive; any disagreement is
        the stage-owned ``parallel_completion_lost``.
        """

        if (
            self.parallel is None
            or self.panel is not None
            or self.result_tile is not None
        ):
            return function
        policy_spec = self._parallel_work_policy_spec(_PARALLEL_LOST)
        try:
            found = self._for_loops_with_owners(function.body)
        except LoopIRTargetError as error:
            _fail(_PARALLEL_LOST, error.defect.message)
        if any(
            loop.omp_parallel_for or getattr(loop, "_use_atomic_scheduling", False)
            for loop, _owner in found
        ):
            _fail(
                _PARALLEL_LOST,
                "an assembled loop acquired a parallel marking before the "
                "explicit selection completion ran",
            )

        # Re-identify the complete ancestor prefix, not merely a matching
        # header anywhere in the function.  Direct chains own every prefix
        # loop; stack chains branch only below the selected race-free prefix.
        # Each header must be unique and each loop must be owned by its
        # immediate predecessor, so relocating the selected loop cannot
        # preserve a superficially matching header.
        prior: Optional[llir.ForLoop] = None
        selected: Optional[llir.ForLoop] = None
        for position in range(self.parallel_position + 1):
            snapshot = self._emitted_loop_headers.get(position)
            if snapshot is None:
                _fail(
                    _PARALLEL_LOST,
                    "a selected-loop ancestor header was never recorded",
                )
            matches = [
                (loop, owner)
                for loop, owner in found
                if self._panel_loop_header_matches(loop, snapshot)
            ]
            if len(matches) != 1 or matches[0][1] is not prior:
                _fail(
                    _PARALLEL_LOST,
                    "the assembled function does not retain the selected "
                    "loop's exact detached ancestor chain",
                )
            selected = matches[0][0]
            prior = selected
        if selected is None:
            _fail(
                _PARALLEL_LOST,
                "the selected loop could not be re-identified",
            )
        try:
            expected_marked = LLIRRewriter(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="snapshot_parallel_selection_policy",
                )
            ).rewrite(selected)
            if type(expected_marked) is not llir.ForLoop:
                _fail(
                    _PARALLEL_LOST,
                    "the selection policy snapshot did not remain a ForLoop",
                )
            self._apply_expected_parallel_marker(expected_marked)
            mark_first_for_loop_parallel(
                [selected],
                EMPTY_PARALLEL_WORKSPACE_CLUSTER,
            )
            if not self._panel_loop_header_matches(selected, expected_marked):
                _fail(
                    _PARALLEL_LOST,
                    "the selected loop did not acquire the unmodified "
                    "legacy parallel marker state",
                )
            self._apply_selected_parallel_policy(
                expected_marked,
                policy_spec,
                _PARALLEL_LOST,
                invoke_marker=False,
            )
            self._apply_selected_parallel_policy(
                selected,
                policy_spec,
                _PARALLEL_LOST,
                invoke_marker=False,
            )
        except (
            LLIRTraversalError,
            AttributeError,
            RecursionError,
            TypeError,
            ValueError,
        ) as error:
            _fail(_PARALLEL_LOST, str(error))
        if not self._panel_loop_header_matches(selected, expected_marked):
            _fail(
                _PARALLEL_LOST,
                "the selected loop did not acquire the required parallel " "policy",
            )
        marked = [
            loop
            for loop, _owner in found
            if loop.omp_parallel_for or getattr(loop, "_use_atomic_scheduling", False)
        ]
        if marked != [selected]:
            _fail(
                _PARALLEL_LOST,
                "the selected loop must own the assembled function's only "
                "parallel marking",
            )
        return function


def _conjunction(terms: Sequence[llir.Expr]) -> llir.Expr:
    """``t0 && t1 && ...`` folded left; two terms give one ``&&`` node."""

    expression = terms[0]
    for term in terms[1:]:
        expression = llir.BinOp(op="&&", left=expression, right=term)
    return expression


def _supported_merge(merge: MergedSparseFor, *, binds_positions: bool = True) -> bool:
    """A merge the shared merged-loop lowering emits.

    A union of two or more cursors (one case per aligned subset, and a tail
    loop per lattice point below the full one), or an intersection of two or
    more: the loop advances every cursor sitting at the minimum coordinate,
    and the one case fires when all of them do.
    With ``binds_positions`` every cursor's aligned position must be bound, as
    a merge with a child loop or a descended level needs; an innermost merge
    over a dense result reads its values through the cursors and binds none.
    """

    cursors = len(merge.cursors)
    return (
        (merge.mode is MergeMode.UNION and cursors >= 2)
        or (merge.mode is MergeMode.INTERSECTION and cursors >= 2)
        or (merge.mode is MergeMode.DENSE_UNION and 1 <= cursors <= 2)
    ) and (
        not binds_positions
        or (
            len(merge.positions) == cursors
            and all(bound is not None for bound in merge.positions)
        )
    )


def _contains_dense_union(node: object) -> bool:
    """Whether a DENSE_UNION merge appears anywhere in a statement tree."""

    if type(node) is MergedSparseFor and (
        cast(MergedSparseFor, node).mode is MergeMode.DENSE_UNION
    ):
        return True
    if isinstance(node, tuple):
        return any(_contains_dense_union(item) for item in node)
    if isinstance(node, Stmt):
        return any(
            _contains_dense_union(getattr(node, field.name))
            for field in dataclass_fields(node)
        )
    return False


def _single_statement(block: object) -> Optional[Stmt]:
    """The one statement of an exact single-statement block, if any."""

    if type(block) is not Block or len(cast(Block, block).statements) != 1:
        return None
    return cast(Block, block).statements[0]


def _rank_one_key_region(outer: object) -> Optional[SparseWorkspaceRegion]:
    """One rank-1-key workspace region directly under ``outer``, if any."""

    inner = _single_statement(getattr(outer, "body", None))
    if type(inner) is not SparseWorkspaceRegion:
        return None
    region = cast(SparseWorkspaceRegion, inner)
    decl = region.workspace
    if type(decl) is not SparseWorkspaceDecl or len(decl.key_dimensions) != 1:
        return None
    return region


def _sparse_workspace_chain(program: LoopProgram) -> bool:
    """Whether the program is the serial B1/row-scope sparse-workspace chain.

    Routing is purely structural over the verified typed tree, and it names
    the family's own identity rather than merely "a region somewhere": one
    outer single-cursor sparse loop, one rank-1 ordered key, and a producer
    opening with the two-cursor merge this family reduces over.  A rank-K
    key, a different producer opening, or any other placement belongs to the
    rank-general ordered-key target instead of being rejected here.
    """

    outer = _single_statement(program.body)
    if type(outer) is not SparseFor:
        return False
    region = _rank_one_key_region(outer)
    if region is None:
        return False
    return type(_single_statement(region.producer)) is MergedSparseFor


def _parallel_sparse_workspace_chain(program: LoopProgram) -> bool:
    """Whether the program is the dense-row parallel sparse-workspace chain.

    Structural identity again: one outer dense row loop, one rank-1 ordered
    key, and a producer whose two nested single-cursor sparse loops descend
    two DIFFERENT operands' dense row/reduction positions — the CSR x CSR
    shape this family owns.  Anything else routes to the rank-general
    ordered-key target.
    """

    outer = _single_statement(program.body)
    if type(outer) is not DenseFor:
        return False
    region = _rank_one_key_region(outer)
    if region is None:
        return False
    reduction = _single_statement(region.producer)
    if type(reduction) is not SparseFor:
        return False
    child = _single_statement(cast(SparseFor, reduction).body)
    if type(child) is not SparseFor:
        return False
    reduction_cursor = cast(SparseFor, reduction).cursor
    child_cursor = cast(SparseFor, child).cursor
    return (
        reduction_cursor.tensor != child_cursor.tensor
        and type(reduction_cursor.parent) is DensePosition
        and type(child_cursor.parent) is DensePosition
    )


def _narrow_family_lowering(
    family: Callable[..., _TargetLowering],
    program: LoopProgram,
    input_shapes: Mapping[SymbolId, Tuple[int, ...]],
    result_shape: Tuple[int, ...],
) -> Optional[_TargetLowering]:
    """The K = 1 workspace family's lowering, or None when it refuses the shape.

    The structural routing predicates above recognize a family by the opening
    of its chain; the family's own constructor validates the whole of it (the
    producer's descent, the cursor parents, the leaf).  A chain that opens like
    a K = 1 family but continues past it -- a deeper reduction nest, a merged
    key, a third operand -- is refused there with ``unsupported_program_shape``
    and belongs to the rank-general region target, which lowers any producer
    nest.  Using the constructor as the predicate keeps the two from drifting
    apart.  Any other refusal code is about the program, not the family, and
    propagates.
    """

    try:
        return family(program, input_shapes, result_shape)
    except LoopIRTargetError as error:
        if error.defect.code != "unsupported_program_shape":
            raise
        return None


def _ordered_key_sparse_workspace_chain(program: LoopProgram) -> bool:
    """Whether the program is a rank-general ordered-key workspace chain.

    A possibly-empty prefix of dense loops, single-cursor sparse loops or
    intersections whose innermost body is one :class:`SparseWorkspaceRegion`.
    ``p == 0`` — the region owning the program root — is admitted here
    precisely because that is the shape a whole-tensor rank-K reduction takes.
    """

    body: object = program.body
    while True:
        only = _single_statement(body)
        if only is None:
            return False
        if type(only) is SparseWorkspaceRegion:
            return True
        if type(only) is DenseFor:
            body = cast(DenseFor, only).body
            continue
        if type(only) is SparseFor:
            body = cast(SparseFor, only).body
            continue
        if (
            type(only) is MergedSparseFor
            and cast(MergedSparseFor, only).mode is MergeMode.INTERSECTION
        ):
            body = cast(MergedSparseFor, only).body
            continue
        return False


def _ordered_key_target_admits(program: LoopProgram) -> bool:
    """Whether the dedicated ordered-key target lowers this region chain.

    It lowers a result whose levels are a dense prefix over compressed levels,
    with every drained level compressed, prefix loops of the two kinds it
    admits, and the key loops nested in key order below a reduction at the
    region's top: the programs it lowered before the multi-compressed assembly
    target took regions, whose C++ therefore does not change.  Every other
    region chain is lowered by the multi-compressed assembly target, which
    assembles any dense/compressed layout around a region.  A chain neither
    target describes stays here, so it keeps this target's refusal.
    """

    result_decl = next(
        (
            decl
            for decl in program.tensors
            if program.outputs and decl.symbol == program.outputs[0]
        ),
        None,
    )
    if result_decl is None:
        return True
    levels = result_decl.levels
    if tuple(level.mode for level in levels) != tuple(range(len(levels))):
        return True
    kinds = [level.kind for level in levels]
    dense_prefix = 0
    while dense_prefix < len(kinds) and kinds[dense_prefix] is LevelKind.DENSE:
        dense_prefix += 1
    if any(kind is not LevelKind.COMPRESSED for kind in kinds[dense_prefix:]):
        return False
    body: object = program.body
    prefix = 0
    while True:
        only = _single_statement(body)
        if type(only) is SparseWorkspaceRegion:
            region = cast(SparseWorkspaceRegion, only)
            break
        if type(only) is MergedSparseFor:
            # An intersection above the region: this target's prefix chain has
            # no merged loop; the multi-compressed target assembles it.
            return False
        if prefix >= len(kinds) or type(only) not in (DenseFor, SparseFor):
            return True
        if type(only) is DenseFor and not (
            kinds[prefix] is LevelKind.DENSE
            or (prefix + 1 < len(kinds) and kinds[prefix + 1] is LevelKind.COMPRESSED)
        ):
            return False
        if type(only) is SparseFor and not (
            kinds[prefix] is LevelKind.COMPRESSED or prefix < dense_prefix
        ):
            return False
        body = cast(Union[DenseFor, SparseFor], only).body
        prefix += 1
    if prefix < dense_prefix:
        # A dense level would be drained.
        return False
    depths: Dict[IndexId, int] = {}
    body = region.producer
    while True:
        only = _single_statement(body)
        if type(only) is SparseWorkspaceInsert:
            insert = cast(SparseWorkspaceInsert, only)
            break
        if type(only) is DenseFor:
            depths[cast(DenseFor, only).index] = len(depths)
        elif type(only) in (SparseFor, MergedSparseFor):
            depths[cast(Union[SparseFor, MergedSparseFor], only).coord_index] = len(
                depths
            )
        else:
            return True
        body = cast(Union[DenseFor, SparseFor, MergedSparseFor], only).body
    key_depths = [
        depths.get(cast(IndexValue, coord).index) if type(coord) is IndexValue else None
        for coord in insert.coords
    ]
    if any(depth is None for depth in key_depths):
        return True
    ordered = cast(List[int], key_depths)
    return ordered[0] > 0 and all(
        earlier < later for earlier, later in zip(ordered, ordered[1:])
    )


def _llir_assignment_root_name(target: llir.Expr) -> Optional[str]:
    """Return the structured root variable of one validated assignment target."""

    current = target
    while type(current) in (llir.ArrayAccess, llir.MemberAccess):
        current = (
            cast(llir.ArrayAccess, current).array
            if type(current) is llir.ArrayAccess
            else cast(llir.MemberAccess, current).base
        )
    return current.name if type(current) is llir.Var else None


def _stored_identity_value(value: object, identity_type: type) -> Optional[int]:
    """Read one exact frozen identity without invoking forged descriptors."""

    if type(value) is not identity_type:
        return None
    state = object.__getattribute__(value, "__dict__")
    if (
        type(state) is not dict
        or len(state) != 1
        or any(type(key) is not str for key in state)
        or "value" not in state
        or type(state["value"]) is not int
    ):
        return None
    return state["value"]


def _detach_tensor_access_metadata(
    metadata: llir.TensorAccessMetadata,
) -> llir.TensorAccessMetadata:
    """Copy every provenance identity so managed passes own no program state."""

    if type(metadata) is not llir.TensorAccessMetadata:
        raise TypeError("tensor access metadata must be exact")
    access_id = _stored_identity_value(metadata.access_id, AccessId)
    tensor_id = _stored_identity_value(metadata.tensor_id, SymbolId)
    if (
        access_id is None
        or tensor_id is None
        or type(metadata.index_ids) is not tuple
        or type(metadata.role) is not llir.TensorAccessRole
    ):
        raise TypeError("tensor access metadata contains malformed identity state")
    index_values = tuple(
        _stored_identity_value(index_id, IndexId) for index_id in metadata.index_ids
    )
    if any(value is None for value in index_values):
        raise TypeError(
            "tensor access metadata contains malformed index identity state"
        )
    return llir.TensorAccessMetadata(
        access_id=AccessId(access_id),
        tensor_id=SymbolId(tensor_id),
        index_ids=tuple(IndexId(cast(int, value)) for value in index_values),
        role=metadata.role,
    )


def _detach_result_storage_metadata(
    metadata: llir.ResultStorageMetadata,
) -> llir.ResultStorageMetadata:
    """Copy a statement's result-storage marker so no managed pass owns it.

    The same discipline ``_detach_tensor_access_metadata`` applies to access
    provenance: the identity is rebuilt as a separate value, so an in-place
    forged mutation of the emitted tree's marker after the managed passes cannot
    also mutate the completion reference's copy.  The two enum members are
    process-wide singletons the comparison side pins against an import-time
    snapshot, so they are shared rather than rebuilt.
    """

    if type(metadata) is not llir.ResultStorageMetadata:
        raise TypeError("result storage metadata must be exact")
    tensor_id = _stored_identity_value(metadata.tensor_id, SymbolId)
    if tensor_id is None or type(metadata.references) is not tuple:
        raise TypeError("result storage metadata contains malformed state")
    references: List[llir.ResultStorageReference] = []
    for reference in metadata.references:
        if type(reference) is not llir.ResultStorageReference:
            raise TypeError("result storage references must be exact")
        if (
            type(reference.array) is not llir.ResultStorageArray
            or type(reference.direction) is not llir.ResultStorageDirection
            or (reference.level is not None and type(reference.level) is not int)
        ):
            raise TypeError("result storage reference contains malformed state")
        references.append(
            llir.ResultStorageReference(
                reference.array,
                reference.level,
                reference.direction,
            )
        )
    return llir.ResultStorageMetadata(
        tensor_id=SymbolId(tensor_id),
        references=tuple(references),
    )


def _capture_sparse_completion_enum_states() -> (
    Dict[Tuple[type, int], Tuple[Tuple[str, object], ...]]
):
    """Snapshot LLIR enum member state before any managed pass can mutate it."""

    snapshots: Dict[Tuple[type, int], Tuple[Tuple[str, object], ...]] = {}
    for enum_type in (
        llir.AssignOp,
        llir.DataType,
        llir.TensorAccessRole,
        llir.ResultStorageArray,
        llir.ResultStorageDirection,
    ):
        for member in enum_type.__members__.values():
            state = object.__getattribute__(member, "__dict__")
            snapshots[(enum_type, id(member))] = tuple(
                (key, state[key]) for key in state
            )
    return snapshots


_SPARSE_COMPLETION_ENUM_STATES = _capture_sparse_completion_enum_states()


def _sparse_completion_enum_state_matches(value: Enum) -> bool:
    """Require one LLIR enum singleton to retain its import-time stored state."""

    expected = _SPARSE_COMPLETION_ENUM_STATES.get((type(value), id(value)))
    if expected is None:
        return False
    state = object.__getattribute__(value, "__dict__")
    if (
        type(state) is not dict
        or len(state) != len(expected)
        or any(type(key) is not str for key in state)
        or tuple(state) != tuple(key for key, _ in expected)
    ):
        return False
    for key, expected_value in expected:
        actual_value = state[key]
        if key == "__objclass__":
            if actual_value is not expected_value:
                return False
        elif (
            type(actual_value) is not type(expected_value)
            or actual_value != expected_value
        ):
            return False
    return True


def _sparse_completion_enum_state_matches_once(
    value: Enum,
    validated_enum_states: Set[Tuple[type, int]],
) -> bool:
    """Validate one enum once during a synchronous completion comparison."""

    key = (type(value), id(value))
    if key in validated_enum_states:
        return True
    if not _sparse_completion_enum_state_matches(value):
        return False
    validated_enum_states.add(key)
    return True


_KERNEL_INTERFACE_FIELDS = tuple(
    field.name for field in dataclass_fields(llir.KernelInterface)
)
_KERNEL_TENSOR_INTERFACE_FIELDS = tuple(
    field.name for field in dataclass_fields(llir.KernelTensorInterface)
)


def _interface_leaf_matches(actual: object, expected: object) -> bool:
    """Exact-type equality of an interface table's values: ``str``, ``int`` (not
    ``bool``), ``None``, tuples of them, and the inputs' ``KernelTensorInterface``."""

    if type(actual) is not type(expected):
        return False
    if actual is None:
        return True
    if type(actual) is str or type(actual) is int:
        return actual == expected
    if type(actual) is tuple:
        actual_items = cast(Tuple[object, ...], actual)
        expected_items = cast(Tuple[object, ...], expected)
        return len(actual_items) == len(expected_items) and all(
            _interface_leaf_matches(actual_items[index], expected_items[index])
            for index in range(len(actual_items))
        )
    if type(actual) is llir.KernelTensorInterface:
        return _interface_state_matches(
            actual, expected, _KERNEL_TENSOR_INTERFACE_FIELDS
        )
    return False


def _interface_state_matches(
    actual: object, expected: object, field_names: Tuple[str, ...]
) -> bool:
    """Compare two frozen interface values field by exact field, every declared
    field and no other, through ``object.__getattribute__``."""

    actual_state = object.__getattribute__(actual, "__dict__")
    expected_state = object.__getattribute__(expected, "__dict__")
    if (
        type(actual_state) is not dict
        or type(expected_state) is not dict
        or len(actual_state) != len(field_names)
        or len(expected_state) != len(field_names)
        or any(type(key) is not str for key in actual_state)
        or any(type(key) is not str for key in expected_state)
        or any(field not in actual_state for field in field_names)
        or any(field not in expected_state for field in field_names)
    ):
        return False
    return all(
        _interface_leaf_matches(actual_state[field], expected_state[field])
        for field in field_names
    )


def _kernel_interface_state_matches(actual: object, expected: object) -> bool:
    """Compare two kernel interface tables (``llir.KernelInterface``) exactly."""

    return _interface_state_matches(actual, expected, _KERNEL_INTERFACE_FIELDS)


def _metadata_state_matches(
    actual: object,
    expected: object,
    validated_enum_states: Set[Tuple[type, int]],
) -> bool:
    """Compare two frozen access-provenance values field by exact field."""

    actual_state = object.__getattribute__(actual, "__dict__")
    expected_state = object.__getattribute__(expected, "__dict__")
    expected_fields = ("access_id", "tensor_id", "index_ids", "role")
    if (
        type(actual_state) is not dict
        or type(expected_state) is not dict
        or len(actual_state) != len(expected_fields)
        or len(expected_state) != len(expected_fields)
        or any(type(key) is not str for key in actual_state)
        or any(type(key) is not str for key in expected_state)
        or any(field not in actual_state for field in expected_fields)
        or any(field not in expected_state for field in expected_fields)
    ):
        return False

    for side in (actual_state, expected_state):
        if (
            _stored_identity_value(side["access_id"], AccessId) is None
            or _stored_identity_value(side["tensor_id"], SymbolId) is None
            or type(side["index_ids"]) is not tuple
            or any(
                _stored_identity_value(index_id, IndexId) is None
                for index_id in side["index_ids"]
            )
            or type(side["role"]) is not llir.TensorAccessRole
            or not _sparse_completion_enum_state_matches_once(
                side["role"], validated_enum_states
            )
        ):
            return False
    return (
        _stored_identity_value(actual_state["access_id"], AccessId)
        == _stored_identity_value(expected_state["access_id"], AccessId)
        and _stored_identity_value(actual_state["tensor_id"], SymbolId)
        == _stored_identity_value(expected_state["tensor_id"], SymbolId)
        and len(actual_state["index_ids"]) == len(expected_state["index_ids"])
        and all(
            _stored_identity_value(actual_index, IndexId)
            == _stored_identity_value(expected_index, IndexId)
            for actual_index, expected_index in zip(
                actual_state["index_ids"], expected_state["index_ids"]
            )
        )
        and actual_state["role"] is expected_state["role"]
    )


def _result_storage_state_matches(
    actual: object,
    expected: object,
    validated_enum_states: Set[Tuple[type, int]],
) -> bool:
    """Compare two frozen statement-level result-storage markers exactly.

    The marker is value state rather than owned tree structure, for the same
    reason ``_metadata_state_matches``'s access provenance is: it is frozen, its
    leaves are an identity and two enums, it cannot be mutated and cannot close
    a cycle, and the production two-phase rewrite legitimately duplicates a work
    body whose detached statements retain the same marker values.  So it is
    compared by stored state and stays outside the fresh-ownership census.

    Without this branch the comparator's final ``return False`` would reject
    every statement carrying a marker, turning a program that compiles today
    into a ``sparse_workspace_completion_lost`` refusal.  Its ``references``
    tuple is compared here rather than pushed onto the work queue, which also
    keeps a legitimately shared non-empty tuple out of the ownership census.
    """

    actual_state = object.__getattribute__(actual, "__dict__")
    expected_state = object.__getattribute__(expected, "__dict__")
    expected_fields = ("tensor_id", "references")
    if (
        type(actual_state) is not dict
        or type(expected_state) is not dict
        or len(actual_state) != len(expected_fields)
        or len(expected_state) != len(expected_fields)
        or any(type(key) is not str for key in actual_state)
        or any(type(key) is not str for key in expected_state)
        or any(field not in actual_state for field in expected_fields)
        or any(field not in expected_state for field in expected_fields)
    ):
        return False
    for side in (actual_state, expected_state):
        if (
            _stored_identity_value(side["tensor_id"], SymbolId) is None
            or type(side["references"]) is not tuple
        ):
            return False
    if _stored_identity_value(
        actual_state["tensor_id"], SymbolId
    ) != _stored_identity_value(expected_state["tensor_id"], SymbolId):
        return False
    actual_references = actual_state["references"]
    expected_references = expected_state["references"]
    if len(actual_references) != len(expected_references):
        return False
    reference_fields = ("array", "level", "direction")
    for actual_reference, expected_reference in zip(
        actual_references, expected_references
    ):
        if (
            type(actual_reference) is not llir.ResultStorageReference
            or type(expected_reference) is not llir.ResultStorageReference
        ):
            return False
        actual_reference_state = object.__getattribute__(actual_reference, "__dict__")
        expected_reference_state = object.__getattribute__(
            expected_reference, "__dict__"
        )
        if (
            type(actual_reference_state) is not dict
            or type(expected_reference_state) is not dict
            or len(actual_reference_state) != len(reference_fields)
            or len(expected_reference_state) != len(reference_fields)
            or any(field not in actual_reference_state for field in reference_fields)
            or any(field not in expected_reference_state for field in reference_fields)
        ):
            return False
        for field in ("array", "direction"):
            actual_enum = actual_reference_state[field]
            expected_enum = expected_reference_state[field]
            if (
                type(actual_enum)
                is not (
                    llir.ResultStorageArray
                    if field == "array"
                    else llir.ResultStorageDirection
                )
                or actual_enum is not expected_enum
                or not _sparse_completion_enum_state_matches_once(
                    cast(Enum, actual_enum), validated_enum_states
                )
            ):
                return False
        actual_level = actual_reference_state["level"]
        expected_level = expected_reference_state["level"]
        if actual_level is None or expected_level is None:
            if actual_level is not None or expected_level is not None:
                return False
        elif (
            type(actual_level) is not int
            or type(expected_level) is not int
            or actual_level != expected_level
        ):
            return False
    return True


_COMPLETION_SCALAR_TYPES = frozenset((bool, int, float, str))
_COMPLETION_ENUM_TYPES = frozenset(
    (llir.AssignOp, llir.DataType, llir.TensorAccessRole)
)
_COMPLETION_IDENTITY_TYPES = frozenset((AccessId, SymbolId, IndexId))
# Exactly the concrete ``llir.Node`` subclasses.  Matching on the exact type
# rather than ``isinstance`` is equivalent here -- the type-equality test at
# the top of the loop already guarantees both sides share one type, and the
# expected side is always target-built -- and it keeps the hot dispatch to
# one set probe.
_COMPLETION_NODE_TYPES = frozenset(SUPPORTED_LLIR_NODE_TYPES)


def _exact_sparse_completion_matches(actual: object, expected: object) -> bool:
    """Compare completed sparse-assembly state with fresh ownership.

    The generic panel comparator is intentionally defensive and recursive
    because it serves several heterogeneous completion boundaries. The sparse
    assembly targets check one large, known LLIR tree on every activating
    compile; this equivalent iterative form avoids recursion and repeated
    field-name sorting on that hot path. The managed LLIR pipeline promises a
    detached tree, so repeated node/container ownership is invalid here; one
    global actual-object census rejects shared aggregates and cycles in the
    same constant-time check.

    Every dispatch is an exact-type set probe and every read goes through
    ``object.__getattribute__``: no forged ``__class__``, ``__eq__`` or
    ``__hash__`` on managed state is consulted.  Nodes are the majority of a
    real body, so they are tested first and their field walk merges the
    key-shape check with the work queue push.
    """

    pending: List[Tuple[object, object, int]] = [(actual, expected, 0)]
    push = pending.append
    pop = pending.pop
    seen_actual: Set[int] = set()
    mark_seen = seen_actual.add
    # Managed passes have returned before this callback-free, exact-type
    # traversal starts.  Validate each global enum singleton on its first
    # occurrence in this comparison; never retain the result across compiles,
    # where a later hostile mutation must be observed.
    validated_enum_states: Set[Tuple[type, int]] = set()
    node_types = _COMPLETION_NODE_TYPES
    scalar_types = _COMPLETION_SCALAR_TYPES
    enum_types = _COMPLETION_ENUM_TYPES
    identity_types = _COMPLETION_IDENTITY_TYPES
    metadata_type = llir.TensorAccessMetadata
    result_storage_type = llir.ResultStorageMetadata
    interface_type = llir.KernelInterface
    read_state = object.__getattribute__
    enum_state_matches = _sparse_completion_enum_state_matches_once
    metadata_matches = _metadata_state_matches
    result_storage_matches = _result_storage_state_matches
    while pending:
        actual_value, expected_value, depth = pop()
        value_type = type(actual_value)
        if value_type is not type(expected_value) or depth > 256:
            return False
        if actual_value is None:
            continue
        depth += 1
        if value_type in node_types:
            actual_state = read_state(actual_value, "__dict__")
            expected_state = read_state(expected_value, "__dict__")
            if (
                type(actual_state) is not dict
                or type(expected_state) is not dict
                or len(actual_state) != len(expected_state)
            ):
                return False
            actual_id = id(actual_value)
            if actual_id in seen_actual:
                return False
            mark_seen(actual_id)
            for field_name, field_value in actual_state.items():
                # The name is type-checked before it indexes the expected
                # state, so a forged key never reaches a hash or equality
                # hook on the other side.
                if type(field_name) is not str or field_name not in expected_state:
                    return False
                push((field_value, expected_state[field_name], depth))
            continue
        if value_type in scalar_types:
            if actual_value != expected_value:
                return False
            continue
        if value_type in enum_types:
            if actual_value is not expected_value or not enum_state_matches(
                cast(Enum, actual_value), validated_enum_states
            ):
                return False
            continue
        if value_type is list or value_type is tuple:
            actual_sequence = cast(Any, actual_value)
            expected_sequence = cast(Any, expected_value)
            if len(actual_sequence) != len(expected_sequence):
                return False
            # CPython interns the empty tuple used by default call/template
            # arguments. It carries no child ownership, cannot form a cycle,
            # and is immutable, so its intentional sharing is outside the
            # detachment invariant enforced for nodes and every other
            # container.  An empty *list* stays censused: it is mutable, so
            # sharing one between two owners is exactly the aliased state
            # this boundary exists to reject.
            if value_type is tuple and not actual_sequence:
                continue
            actual_id = id(actual_value)
            if actual_id in seen_actual:
                return False
            mark_seen(actual_id)
            for index in range(len(actual_sequence)):
                push((actual_sequence[index], expected_sequence[index], depth))
            continue
        if value_type is metadata_type:
            # Frozen immutable access provenance is value state, not owned
            # tree structure: the production two-phase rewrite legitimately
            # duplicates a work body whose detached statements retain the
            # same metadata values, so metadata compares exactly by stored
            # state and stays outside the fresh-ownership census (like the
            # interned empty tuple, it cannot be mutated and cannot close a
            # cycle through its immutable leaf fields).
            if not metadata_matches(
                actual_value, expected_value, validated_enum_states
            ):
                return False
            continue
        if value_type is result_storage_type:
            # The statement-level result-storage marker, for the same reason and
            # on the same terms as the access provenance above.
            if not result_storage_matches(
                actual_value, expected_value, validated_enum_states
            ):
                return False
            continue
        if value_type is interface_type:
            # The function's interface table (ABI assembly attaches it): frozen
            # strings and integers, compared exactly by stored state and, like the
            # access provenance above, outside the ownership census.
            if not _kernel_interface_state_matches(actual_value, expected_value):
                return False
            continue
        if value_type in identity_types:
            actual_state = read_state(actual_value, "__dict__")
            expected_state = read_state(expected_value, "__dict__")
            if (
                type(actual_state) is not dict
                or type(expected_state) is not dict
                or len(actual_state) != 1
                or len(expected_state) != 1
            ):
                return False
            actual_field = next(iter(actual_state))
            expected_field = next(iter(expected_state))
            if (
                type(actual_field) is not str
                or actual_field != "value"
                or type(expected_field) is not str
                or expected_field != "value"
                or type(actual_state[actual_field]) is not int
                or type(expected_state[expected_field]) is not int
                or actual_state[actual_field] != expected_state[expected_field]
            ):
                return False
            continue
        return False
    return True


class _SparseWorkspaceLowering(_TargetLowering):
    """Dedicated target lowering for the serial B1 sparse-workspace family.

    Admits exactly the verified shape ``apply_sparse_workspace`` produces —
    one outer level-0 sparse row loop over a doubly-compressed input, a
    :class:`SparseWorkspaceRegion` whose producer is a two-cursor
    INTERSECTION merge descending through a position-bound child sparse
    loop into a merging ADD insertion, and whose consumer is the one
    ordered drain appending each merged entry to the identity-ordered
    rank-2 doubly-compressed result.  Anything else fails closed with
    ``unsupported_program_shape``.

    The raw emission mirrors the retained serial ``coo_workspace_1d``
    legacy lowering statement-for-statement — workspace allocation inside
    the row loop, the while-merge with bound-position descent, ``sort()``
    plus the range-for drain writing indexed appends the shared
    dynamic-vector pass rewrites to ``emplace_back``, the per-row
    compressed-parent assembly, and the final root position close — so the
    generated C++ is byte-identical to the legacy pipeline's output for
    both automatic policy arms.  The general hierarchical-compressed
    restrictions of :class:`_TargetLowering` are untouched: this class is
    reachable only through the exact structural chain above.
    """

    def __init__(
        self,
        program: LoopProgram,
        input_shapes: Mapping[SymbolId, Tuple[int, ...]],
        result_shape: Tuple[int, ...],
    ) -> None:
        self.program = program
        self._input_symbols, seal_token = self._snapshot_program_inputs(program)
        self.decls = {decl.symbol: decl for decl in program.tensors}
        if len(program.outputs) != 1:
            _fail(
                "unsupported_program_shape",
                "this target lowering supports exactly one output tensor",
            )
        self.result_symbol = program.outputs[0]
        self.result_decl = self.decls[self.result_symbol]
        self.result_is_dense = False
        self.sparse_program = True
        self.dimension_names = {}
        self._access_ids = {}
        # Fields the shared driver surface and inherited helpers read: the
        # family carries no dense-workspace region, panel, staging region,
        # heap tile, split loops, or parallel selection.
        self.loops: List[_Loop] = []
        self.region = None
        self.panel = None
        self.relayout = None
        self.result_tile = None
        self.result_tile_depth = -1
        self._tiled_leaf = None
        self._tiled_view = None
        self.relayout_depth = -1
        if program.parallel is not None:
            _fail(
                "unsupported_program_shape",
                "the serial sparse-workspace family owns no parallel " "selection",
            )
        self.parallel = None
        self._validate_display_names()
        self._reserve_generated_name(
            "coo_workspace_1d",
            "the serial sparse-workspace runtime type",
        )
        self.shapes = self._validate_shapes(input_shapes, result_shape)
        self._validate_family_shape()
        self._reserve_family_names()
        self._seal_target_state(seal_token)

    # -- family-shape validation ---------------------------------------------

    def _admits_result_layout(self) -> bool:
        return (
            len(self.result_decl.levels) == 2
            and tuple(level.kind for level in self.result_decl.levels)
            == (LevelKind.COMPRESSED, LevelKind.COMPRESSED)
            and tuple(level.mode for level in self.result_decl.levels) == (0, 1)
        )

    def _result_layout_requirement(self) -> str:
        return "an identity-ordered doubly-compressed result"

    # -- accumulation structure -----------------------------------------------

    def supported_accumulators(self) -> Tuple[str, ...]:
        """The coordinate list, which is the only structure this family emits.

        The receiver is doubly compressed, so no assembly strategy that could
        substitute anything is legal for it: the two-phase transform never runs
        here, and ``coo_workspace_1d`` declared inside the row loop is the whole
        of what this family and its row-scope subclass emit.  Listing only that
        makes a request for the chained structure name the host rather than
        surface an internal failure somewhere downstream.
        """

        return (DECLARED_ACCUMULATOR_STRUCTURE,)

    def _validate_family_shape(self) -> None:
        def require(condition: bool, what: str) -> None:
            if not condition:
                _fail(
                    "unsupported_program_shape",
                    f"the serial sparse-workspace target requires {what}",
                )

        def doubly_compressed(decl: TensorDecl) -> bool:
            return (
                len(decl.levels) == 2
                and tuple(level.kind for level in decl.levels)
                == (LevelKind.COMPRESSED, LevelKind.COMPRESSED)
                and tuple(level.mode for level in decl.levels) == (0, 1)
            )

        program = self.program
        body = program.body
        require(
            type(body) is Block and len(body.statements) == 1,
            "a single-statement program body",
        )
        outer = body.statements[0]
        require(type(outer) is SparseFor, "an outer sparse row loop")
        outer = cast(SparseFor, outer)
        outer_cursor = outer.cursor
        require(
            outer_cursor.level == 0 and type(outer_cursor.parent) is RootPosition,
            "a root-parented level-0 outer row cursor",
        )
        inner = outer.body
        require(
            type(inner) is Block
            and len(inner.statements) == 1
            and type(inner.statements[0]) is SparseWorkspaceRegion,
            "the sparse workspace region as the row loop's whole body",
        )
        region = cast(SparseWorkspaceRegion, inner.statements[0])
        workspace_decl = region.workspace
        require(
            type(workspace_decl) is SparseWorkspaceDecl,
            "an exact sparse workspace declaration",
        )
        producer = region.producer
        require(
            type(producer) is Block
            and len(producer.statements) == 1
            and type(producer.statements[0]) is MergedSparseFor,
            "a producer opening with the merged reduction loop",
        )
        merge = cast(MergedSparseFor, producer.statements[0])
        require(
            merge.mode is MergeMode.INTERSECTION
            and len(merge.cursors) == 2
            and len(merge.positions) == 2
            and all(type(bound) is PositionId for bound in merge.positions),
            "a two-cursor position-binding INTERSECTION merge",
        )
        descended = [
            (position, cursor)
            for position, cursor in enumerate(merge.cursors)
            if cursor.tensor == outer_cursor.tensor
            and cursor.level == 1
            and type(cursor.parent) is PositionValue
            and cast(PositionValue, cursor.parent).position == outer.position
        ]
        require(
            len(descended) == 1,
            "one merge cursor descending from the outer row position",
        )
        descended_position, descended_cursor = descended[0]
        rooted = [
            (position, cursor)
            for position, cursor in enumerate(merge.cursors)
            if position != descended_position
            and cursor.tensor != descended_cursor.tensor
            and cursor.level == 0
            and type(cursor.parent) is RootPosition
        ]
        require(
            len(rooted) == 1,
            "one root-parented level-0 merge cursor over the second input",
        )
        rooted_position, rooted_cursor = rooted[0]
        merge_body = merge.body
        require(
            type(merge_body) is Block
            and len(merge_body.statements) == 1
            and type(merge_body.statements[0]) is SparseFor,
            "a child sparse loop as the merge body",
        )
        child = cast(SparseFor, merge_body.statements[0])
        child_cursor = child.cursor
        require(
            child_cursor.tensor == rooted_cursor.tensor
            and child_cursor.level == 1
            and type(child_cursor.parent) is PositionValue
            and cast(PositionValue, child_cursor.parent).position
            == merge.positions[rooted_position],
            "a child cursor descending from the root cursor's merge-bound position",
        )
        child_body = child.body
        require(
            type(child_body) is Block
            and len(child_body.statements) == 1
            and type(child_body.statements[0]) is SparseWorkspaceInsert,
            "the merging insertion as the child loop's whole body",
        )
        insert = cast(SparseWorkspaceInsert, child_body.statements[0])
        require(
            insert.workspace == workspace_decl.workspace
            and insert.op is ReduceOp.ADD
            and len(insert.coords) == 1
            and type(insert.coords[0]) is IndexValue
            and cast(IndexValue, insert.coords[0]).index == child.coord_index,
            "an ADD insertion at the child loop coordinate",
        )
        consumer = region.consumer
        require(
            type(consumer) is Block
            and len(consumer.statements) == 1
            and type(consumer.statements[0]) is SparseWorkspaceDrainFor,
            "the one ordered drain as the whole consumer",
        )
        drain = cast(SparseWorkspaceDrainFor, consumer.statements[0])
        require(
            drain.workspace == workspace_decl.workspace,
            "a drain of the region's own workspace",
        )
        drain_body = drain.body
        require(
            type(drain_body) is Block
            and len(drain_body.statements) == 1
            and type(drain_body.statements[0]) is AppendEntry,
            "the ordered append as the drain loop's whole body",
        )
        append = cast(AppendEntry, drain_body.statements[0])
        require(
            append.tensor == self.result_symbol
            and len(append.coords) == 2
            and all(type(coord) is IndexValue for coord in append.coords)
            and cast(IndexValue, append.coords[0]).index == outer.coord_index
            and len(drain.indices) == 1
            and cast(IndexValue, append.coords[1]).index == drain.indices[0]
            and type(append.value) is SparseWorkspaceValue
            and cast(SparseWorkspaceValue, append.value).workspace
            == workspace_decl.workspace,
            "an append of the drained value at the row and drain coordinates",
        )

        descended_decl = self.decls[descended_cursor.tensor]
        rooted_decl = self.decls[rooted_cursor.tensor]
        require(
            len(program.inputs) == 2
            and set(program.inputs) == {descended_cursor.tensor, rooted_cursor.tensor}
            and doubly_compressed(descended_decl)
            and doubly_compressed(rooted_decl),
            "exactly two identity-ordered doubly-compressed inputs",
        )
        require(
            self._admits_result_layout(),
            self._result_layout_requirement(),
        )
        require(
            descended_decl.dtype is rooted_decl.dtype
            and descended_decl.dtype is self.result_decl.dtype
            and workspace_decl.dtype is self.result_decl.dtype
            and self.result_decl.dtype in _SCALAR_TO_TORCH,
            "one shared supported scalar type",
        )
        require(
            self._level_dimension(descended_cursor.tensor, 0)
            == self.result_decl.dimensions[0]
            and self._level_dimension(descended_cursor.tensor, 1)
            == self._level_dimension(rooted_cursor.tensor, 0)
            and self._level_dimension(rooted_cursor.tensor, 1)
            == self.result_decl.dimensions[1]
            and len(workspace_decl.key_dimensions) == 1
            and workspace_decl.key_dimensions[0] == self.result_decl.dimensions[1],
            "row, reduction, and drain dimensions in matmul agreement",
        )
        row_dimension = self._level_dimension(descended_cursor.tensor, 0)
        merge_dimension = self._level_dimension(descended_cursor.tensor, 1)
        drain_dimension = workspace_decl.key_dimensions[0]
        require(
            len({row_dimension, merge_dimension, drain_dimension}) == 3,
            "three distinct loop dimensions",
        )

        self.outer_loop = outer
        self.sparse_region = region
        self.workspace_decl = workspace_decl
        self.merge = merge
        self.child_loop = child
        self.sparse_insert = insert
        self.sparse_drain = drain
        self.sparse_append = append
        self.row_name = self.dimension_names[row_dimension]
        self.merge_name = self.dimension_names[merge_dimension]
        self.drain_name = self.dimension_names[drain_dimension]
        # The value-typed cursors admissible in the insertion value, and
        # the level drivers backing the shared input access metadata.
        self._value_cursors = {
            descended_cursor.cursor: descended_cursor,
            child_cursor.cursor: child_cursor,
        }
        self.level_drivers = {
            descended_cursor.tensor: {
                0: outer.coord_index,
                1: merge.coord_index,
            },
            rooted_cursor.tensor: {
                0: merge.coord_index,
                1: child.coord_index,
            },
        }
        self._validate_insert_value(insert.value)

    def _validate_insert_value(self, expr: Expr) -> None:
        if type(expr) is CursorValue:
            cursor_value = cast(CursorValue, expr)
            if cursor_value.cursor not in self._value_cursors:
                _fail(
                    "unsupported_program_shape",
                    "the insertion value may read only the merge's descended "
                    "cursor and the child cursor",
                )
            return
        if type(expr) is BinaryExpr:
            binary = cast(BinaryExpr, expr)
            if binary.op not in (BinaryOp.ADD, BinaryOp.MUL):
                _fail(
                    "unsupported_program_shape",
                    "the insertion value supports ADD and MUL only",
                )
            self._validate_insert_value(binary.lhs)
            self._validate_insert_value(binary.rhs)
            return
        _fail(
            "unsupported_program_shape",
            f"unsupported insertion value expression {type(expr).__name__}",
        )

    def _reserve_family_names(self) -> None:
        workspace_name = self.workspace_decl.name
        if not _safe_cpp_display_identifier(workspace_name):
            _fail(
                "invalid_display_name",
                f"workspace name {workspace_name!r} is not a safe ASCII C++ "
                "identifier",
            )
        owner = f"workspace {workspace_name!r}"
        self._reserve_generated_name(workspace_name, owner)
        self._reserve_generated_name(f"{workspace_name}_value", owner)
        self._reserve_generated_name("it", "the workspace drain iterator")
        for cursor in self.merge.cursors:
            tensor_name = self.decls[cursor.tensor].name
            self._reserve_generated_name(
                merged_coordinate_name(self.merge_name, tensor_name),
                f"merged coordinate of input tensor {tensor_name!r}",
            )

    # -- emission -------------------------------------------------------------

    def _sparse_value(self, expr: Expr) -> llir.Expr:
        """Lower the insertion value: every admitted cursor is aligned."""

        if type(expr) is CursorValue:
            cursor = self._value_cursors[cast(CursorValue, expr).cursor]
            decl = self.decls[cursor.tensor]
            torch_dtype = _SCALAR_TO_TORCH[decl.dtype]
            return llir.ArrayAccess(
                array=llir.Var(
                    name=f"{decl.name}_val",
                    type=_value_pointer_type(torch_dtype),
                ),
                index=llir.Var(
                    name=self._cursor_position_name(cursor),
                    type=llir.DataType.INT,
                ),
                tensor_access=self._input_metadata(cursor.tensor),
            )
        binary = cast(BinaryExpr, expr)
        return llir.BinOp(
            op=_BINARY_TO_CXX[binary.op],
            left=self._sparse_value(binary.lhs),
            right=self._sparse_value(binary.rhs),
        )

    def _append_metadata(self) -> llir.TensorAccessMetadata:
        return _detach_tensor_access_metadata(
            llir.TensorAccessMetadata(
                access_id=self._access_id(self.result_symbol),
                tensor_id=self.result_symbol,
                index_ids=(
                    self.outer_loop.coord_index,
                    self.sparse_drain.indices[0],
                ),
                role=llir.TensorAccessRole.RESULT_WRITE,
            ),
        )

    def _segment_start(self, cursor: SparseCursorDecl) -> llir.Expr:
        """The pos-array index opening one cursor's segment (level-0 aware)."""

        if cursor.level == 0:
            return llir.Literal(0, llir.DataType.INT)
        return self._cursor_parent_var(cursor)

    def _segment_end(self, cursor: SparseCursorDecl) -> llir.Expr:
        if cursor.level == 0:
            return llir.Literal(1, llir.DataType.INT)
        return llir.Add(
            left=self._cursor_parent_var(cursor),
            right=llir.Literal(1, llir.DataType.INT),
        )

    def _child_loop_statements(self) -> List[llir.Stmt]:
        cursor = self.child_loop.cursor
        position_name = self._cursor_position_name(cursor)
        body: List[llir.Stmt] = [
            llir.Comment("Resolve coordinates"),
            llir.VarInit(
                var=llir.Var(name=self.drain_name, type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_crd_array(cursor),
                    index=llir.Var(name=position_name, type=llir.DataType.INT),
                ),
            ),
            llir.BlankLine(),
            llir.FunctionCallStmt(
                name=f"{self.workspace_decl.name}.insert",
                args=[
                    llir.Array(
                        values=[
                            llir.Var(
                                name=self.drain_name,
                                type=llir.DataType.INT64,
                            )
                        ],
                        data_type=llir.DataType.INT64,
                    ),
                    self._sparse_value(self.sparse_insert.value),
                ],
            ),
        ]
        position_var = llir.Var(name=position_name, type=llir.DataType.INT)
        for_loop = llir.ForLoop(
            init=llir.VarInit(
                var=llir.Var(name=position_name, type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_pos_array(cursor),
                    index=self._segment_start(cursor),
                ),
            ),
            cond=llir.BinOp(
                op="<",
                left=position_var,
                right=llir.Var(name=f"{position_name}_end", type=llir.DataType.INT),
            ),
            update=llir.Increment(
                var=llir.Var(name=position_name, type=llir.DataType.INT)
            ),
            body=body,
        )
        for_loop.scorch_index_var = self.drain_name
        return [
            llir.Comment("Initialize iterators"),
            llir.VarInit(
                var=llir.Var(name=f"{position_name}_end", type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_pos_array(cursor),
                    index=self._segment_end(cursor),
                ),
            ),
            llir.BlankLine(),
            for_loop,
        ]

    def _merge_statements(self) -> List[llir.Stmt]:
        cursors = self.merge.cursors
        dimension_name = self.merge_name

        def coordinate_var(cursor: SparseCursorDecl) -> llir.Var:
            return llir.Var(
                name=merged_coordinate_name(
                    dimension_name, self.decls[cursor.tensor].name
                ),
                type=llir.DataType.INT,
            )

        def dimension_var() -> llir.Var:
            return llir.Var(name=dimension_name, type=llir.DataType.INT)

        iterator_inits: List[llir.Stmt] = []
        for cursor in cursors:
            position_name = self._cursor_position_name(cursor)
            iterator_inits.append(
                llir.VarInit(
                    var=llir.Var(name=position_name, type=llir.DataType.INT),
                    value=llir.ArrayAccess(
                        array=self._cursor_pos_array(cursor),
                        index=self._segment_start(cursor),
                    ),
                )
            )
            iterator_inits.append(
                llir.VarInit(
                    var=llir.Var(name=f"{position_name}_end", type=llir.DataType.INT),
                    value=llir.ArrayAccess(
                        array=self._cursor_pos_array(cursor),
                        index=self._segment_end(cursor),
                    ),
                )
            )

        while_body: List[llir.Stmt] = [llir.Comment("Load coordinates")]
        for cursor in cursors:
            while_body.append(
                llir.VarInit(
                    var=coordinate_var(cursor),
                    value=llir.ArrayAccess(
                        array=self._cursor_crd_array(cursor),
                        index=llir.Var(
                            name=self._cursor_position_name(cursor),
                            type=llir.DataType.INT,
                        ),
                    ),
                )
            )
        while_body.extend(
            [
                llir.BlankLine(),
                llir.Comment("Resolve coordinates"),
                llir.VarInit(
                    var=llir.Var(name=dimension_name, type=llir.DataType.INT),
                    value=llir.FunctionCall(
                        name="std::min",
                        args=[
                            llir.Array(
                                values=tuple(
                                    coordinate_var(cursor) for cursor in cursors
                                ),
                                data_type=llir.DataType.INT,
                            )
                        ],
                    ),
                ),
                llir.BlankLine(),
                llir.Comment("Inner loops over child regions"),
                llir.IfThenElse(
                    cond_list=[
                        llir.BinOp(
                            op="&&",
                            left=llir.BinOp(
                                op="==",
                                left=coordinate_var(cursors[0]),
                                right=dimension_var(),
                            ),
                            right=llir.BinOp(
                                op="==",
                                left=coordinate_var(cursors[1]),
                                right=dimension_var(),
                            ),
                        )
                    ],
                    then_body_list=[self._child_loop_statements()],
                    make_last_case_else=False,
                ),
                llir.BlankLine(),
                llir.Comment("Advance iterators"),
            ]
        )
        for cursor in cursors:
            while_body.append(
                llir.Assign(
                    var=llir.Var(
                        name=self._cursor_position_name(cursor),
                        type=llir.DataType.INT,
                    ),
                    value=llir.BinOp(
                        op="==",
                        left=coordinate_var(cursor),
                        right=dimension_var(),
                    ),
                    op=llir.AssignOp.ADD_ASSIGN,
                    cast=True,
                )
            )

        def position_cond(cursor: SparseCursorDecl) -> llir.Expr:
            return llir.BinOp(
                op="<",
                left=llir.Var(
                    name=self._cursor_position_name(cursor),
                    type=llir.DataType.INT,
                ),
                right=llir.Var(
                    name=f"{self._cursor_position_name(cursor)}_end",
                    type=llir.DataType.INT,
                ),
            )

        merge_loop = llir.WhileLoop(
            cond=llir.BinOp(
                op="&&",
                left=position_cond(cursors[0]),
                right=position_cond(cursors[1]),
            ),
            body=while_body,
        )
        merge_loop.scorch_index_var = dimension_name
        return [
            llir.Comment("Initialize iterators"),
            *iterator_inits,
            llir.BlankLine(),
            merge_loop,
        ]

    def _drain_statements(self) -> List[llir.Stmt]:
        workspace_name = self.workspace_decl.name
        result_name = self.result_decl.name
        torch_dtype = _SCALAR_TO_TORCH[self.workspace_decl.dtype]
        iterator_var = llir.Var(name="it", type=llir.DataType.CONST_AUTO_REF)
        counter_var = llir.Var(name=f"p{result_name}1", type=llir.DataType.INT64)
        drain_body: List[llir.Stmt] = [
            llir.VarInit(
                var=llir.Var(name=self.drain_name, type=llir.DataType.INT64),
                value=llir.MemberAccess(base=iterator_var, member="first"),
            ),
            llir.VarInit(
                var=llir.Var(
                    name=f"{workspace_name}_value",
                    type=dtype_to_c_datatype(torch_dtype),
                ),
                value=llir.MemberAccess(base=iterator_var, member="second"),
            ),
            llir.BlankLine(),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}_values",
                        type=llir.DataType.NO_TYPE,
                    ),
                    index=counter_var,
                    tensor_access=self._append_metadata(),
                ),
                value=llir.Var(
                    name=f"{workspace_name}_value",
                    type=llir.DataType.NO_TYPE,
                ),
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
            ),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}1_crd",
                        type=llir.DataType.NO_TYPE,
                    ),
                    index=counter_var,
                ),
                value=llir.Var(name=self.drain_name, type=llir.DataType.NO_TYPE),
                result_storage=self._result_storage((RESULT_CRD, 1, STORAGE_WRITE)),
            ),
            llir.Increment(var=counter_var),
        ]
        return [
            llir.BlankLine(),
            llir.Comment("Lower consumer CIN"),
            # The sort is on the WORKSPACE, not on the result, so it names no
            # result storage and carries no marker.
            llir.FunctionCallStmt(name=f"{workspace_name}.sort", args=[]),
            llir.ForLoopAuto(
                var=iterator_var,
                array=llir.Var(name=workspace_name, type=llir.DataType.AUTO),
                body=drain_body,
            ),
        ]

    def _row_assembly_statements(self) -> List[llir.Stmt]:
        result_name = self.result_decl.name
        return [
            llir.BlankLine(),
            llir.BlankLine(),
            llir.Comment("Assembly compressed _level indices"),
            llir.IfThenElse(
                cond=llir.BinOp(
                    op="<",
                    left=llir.FunctionCall(name=f"{result_name}1_pos.back", args=[]),
                    right=llir.Var(name=f"p{result_name}1", type=llir.DataType.INT64),
                ),
                then_body=[
                    llir.FunctionCallStmt(
                        name=f"{result_name}0_crd.push_back",
                        args=[llir.Var(name=self.row_name, type=llir.DataType.INT64)],
                        result_storage=self._result_storage(
                            (RESULT_CRD, 0, STORAGE_WRITE)
                        ),
                    ),
                ],
                # The conditional's own marker covers its CONDITION only.  The
                # append in its ``then_body`` is a statement and carries its own.
                result_storage=self._result_storage((RESULT_POS, 1, STORAGE_READ)),
            ),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}1_pos",
                        type=llir.DataType.STD_VECTOR_C_INT,
                    ),
                    index=llir.FunctionCall(name=f"{result_name}0_crd.size", args=[]),
                ),
                value=llir.FunctionCall(name=f"{result_name}1_crd.size", args=[]),
                result_storage=self._result_storage(
                    (RESULT_POS, 1, STORAGE_WRITE),
                    (RESULT_CRD, 0, STORAGE_READ),
                    (RESULT_CRD, 1, STORAGE_READ),
                ),
            ),
        ]

    def _workspace_init_statement(self) -> llir.VarInit:
        workspace = self.workspace_decl
        torch_dtype = _SCALAR_TO_TORCH[workspace.dtype]
        element_type = dtype_to_c_datatype(torch_dtype)
        return llir.VarInit(
            var=llir.Var(name=workspace.name, type=llir.DataType.AUTO),
            value=llir.FunctionCall(
                name=f"coo_workspace_1d<{element_type.value}, 1>",
                args=[llir.Literal(value=1024, data_type=llir.DataType.INT)],
            ),
        )

    def _region_statements(self) -> List[llir.Stmt]:
        return [
            llir.Comment("Initialize workspaces"),
            self._workspace_init_statement(),
            *self._merge_statements(),
            *self._drain_statements(),
            *self._row_assembly_statements(),
        ]

    def _row_prologue_statements(self) -> List[llir.Stmt]:
        """Resolve the row coordinate at the start of the outer sparse loop."""

        cursor = self.outer_loop.cursor
        position_name = self._cursor_position_name(cursor)
        return [
            llir.Comment("Resolve coordinates"),
            llir.VarInit(
                var=llir.Var(name=self.row_name, type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_crd_array(cursor),
                    index=llir.Var(name=position_name, type=llir.DataType.INT),
                ),
            ),
            llir.BlankLine(),
        ]

    def _outer_loop_prefix_statements(self) -> List[llir.Stmt]:
        """Initialize the outer sparse cursor immediately before its loop."""

        cursor = self.outer_loop.cursor
        position_name = self._cursor_position_name(cursor)
        return [
            llir.Comment("Initialize iterators"),
            llir.VarInit(
                var=llir.Var(name=f"{position_name}_end", type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_pos_array(cursor),
                    index=self._segment_end(cursor),
                ),
            ),
            llir.BlankLine(),
        ]

    def _completed_drain_loop(self) -> llir.ForLoopAuto:
        """The exact drain shape the dynamic-vector pass must leave behind."""

        workspace_name = self.workspace_decl.name
        result_name = self.result_decl.name
        iterator_var = llir.Var(name="it", type=llir.DataType.CONST_AUTO_REF)
        workspace_value_name = f"{workspace_name}_value"
        return llir.ForLoopAuto(
            var=iterator_var,
            array=llir.Var(name=workspace_name, type=llir.DataType.AUTO),
            body=[
                llir.VarInit(
                    var=llir.Var(name=self.drain_name, type=llir.DataType.INT64),
                    value=llir.MemberAccess(base=iterator_var, member="first"),
                ),
                llir.VarInit(
                    var=llir.Var(
                        name=workspace_value_name,
                        type=dtype_to_c_datatype(
                            _SCALAR_TO_TORCH[self.workspace_decl.dtype]
                        ),
                    ),
                    value=llir.MemberAccess(base=iterator_var, member="second"),
                ),
                llir.BlankLine(),
                llir.FunctionCallStmt(
                    name=f"{result_name}_values.emplace_back",
                    args=[
                        llir.Var(
                            name=workspace_value_name,
                            type=llir.DataType.NO_TYPE,
                        )
                    ],
                    result_storage=self._result_storage(
                        (RESULT_VALUES, None, STORAGE_WRITE)
                    ),
                ),
                llir.FunctionCallStmt(
                    name=f"{result_name}1_crd.emplace_back",
                    args=[
                        llir.Var(
                            name=self.drain_name,
                            type=llir.DataType.NO_TYPE,
                        )
                    ],
                    result_storage=self._result_storage((RESULT_CRD, 1, STORAGE_WRITE)),
                ),
                llir.Increment(
                    var=llir.Var(
                        name=f"p{result_name}1",
                        type=llir.DataType.INT64,
                    )
                ),
            ],
        )

    def _completed_root_position_statement(self) -> llir.FunctionCallStmt:
        """The exact checked root-position close left by the vector pass."""

        result_name = self.result_decl.name
        return llir.FunctionCallStmt(
            name="scorch_vector_set",
            args=[
                llir.Var(
                    name=f"{result_name}0_pos",
                    type=llir.DataType.NO_TYPE,
                ),
                llir.Add(
                    llir.Var(
                        name=f"{result_name}0_pos_index",
                        type=llir.DataType.INT64,
                    ),
                    llir.Literal(value=1, data_type=llir.DataType.INT32),
                ),
                llir.FunctionCall(name=f"{result_name}0_crd.size", args=[]),
            ],
            # ``scorch_vector_set(vector, index, value)`` WRITES its first
            # argument.  The syntax cannot say that -- an argument position is
            # exactly gap A -- so the direction is declared here rather than
            # derived by the guard.
            result_storage=self._result_storage(
                (RESULT_POS, 0, STORAGE_WRITE),
                (RESULT_CRD, 0, STORAGE_READ),
            ),
            local_callable=False,
        )

    def _completed_position_init_statement(
        self,
        level: int,
    ) -> llir.FunctionCallStmt:
        """One checked position sentinel left by the dynamic-vector pass.

        This is the COMPLETION REFERENCE for a statement whose actual side is
        built by ``ResultTensorAssembler.emit_level_indices_init``: the assembler
        emits ``{R}{L}_pos[0] = 0`` and the dynamic-vector pass rewrites it into
        the ``scorch_vector_set`` spelling this reproduces.

        THE TWO SIDES CARRY THE SAME MARKER, AND THEY HAVE TO.  The comparison is
        for equality, so marking one side and not the other makes them differ and
        turns a program that compiles today into a
        ``sparse_workspace_completion_lost`` refusal.  What made that hard until
        now is that the assembler built its storage names from ``self.name`` and a
        level number, which says which vector a statement touches and not whose it
        is, so it had nothing to put in a marker's ``tensor_id``.  It now takes an
        optional ``result_id`` and marks that ``Assign`` itself, from the identity
        this lowering hands it in :meth:`result_assembler`.

        The reference and the emitted side are therefore spelled from the same
        fact -- one storage array, one level, a write -- rather than from two lists
        that happen to agree, which is the same discipline
        ``_assembly_result_pos_set`` follows by asking its base builder for the
        marker instead of rebuilding one.

        Before this, the statement was the last unmarked result write in
        production and nothing refused it: an unmarked statement is refused only
        when the callee-name match sees this result's storage, and that match
        looks for a DOTTED receiver, so the free function ``scorch_vector_set``
        was structurally invisible to it -- review section 61.4's gap A.
        """

        return llir.FunctionCallStmt(
            name="scorch_vector_set",
            args=[
                llir.Var(
                    name=f"{self.result_decl.name}{level}_pos",
                    type=llir.DataType.NO_TYPE,
                ),
                llir.Literal(value=0, data_type=llir.DataType.INT32),
                llir.Literal(value=0, data_type=llir.DataType.INT32),
            ],
            result_storage=self._result_storage((RESULT_POS, level, STORAGE_WRITE)),
            local_callable=False,
        )

    def _outer_row_loop(self, body: List[llir.Stmt]) -> llir.ForLoop:
        """Construct the outer sparse row loop around one row body.

        Both the emission and the completion reference call this builder, so
        the completion comparand never shares mutable nodes with the tree the
        managed passes see.  A hostile or defective pass that rewrites the
        emitted header in place therefore diverges from this reconstruction
        and fails the exact comparison instead of escaping through a shared
        snapshot.
        """

        cursor = self.outer_loop.cursor
        position_name = self._cursor_position_name(cursor)
        position_var = llir.Var(name=position_name, type=llir.DataType.INT)
        row_loop = llir.ForLoop(
            init=llir.VarInit(
                var=llir.Var(name=position_name, type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_pos_array(cursor),
                    index=self._segment_start(cursor),
                ),
            ),
            cond=llir.BinOp(
                op="<",
                left=position_var,
                right=llir.Var(name=f"{position_name}_end", type=llir.DataType.INT),
            ),
            update=llir.Increment(
                var=llir.Var(name=position_name, type=llir.DataType.INT)
            ),
            body=body,
        )
        row_loop.scorch_index_var = self.row_name
        return row_loop

    def complete_sparse_workspace(self, function: llir.Function) -> llir.Function:
        """Require the exact dynamic-vector rewrite owned by the B1 target.

        B1 emits indexed assignments deliberately so it can share the
        production dynamic-vector pass with the legacy route.  An omitted,
        duplicated, or partial rewrite would otherwise leave unchecked writes
        into empty result vectors.  Validate the assembled tree after all
        managed passes and translate every malformed/cyclic state into the
        target-owned completion diagnostic.
        """

        result_name = self.result_decl.name
        try:
            expected_assembler = self.result_assembler()
            expected_root_close = self._completed_root_position_statement()
            expected_final_assembly = expected_assembler.emit_final_assembly()
            expected_level_indices = expected_assembler.emit_level_indices_init()
            expected_position_levels = {
                f"{result_name}{level}_pos": level for level in (0, 1)
            }
            completed_position_inits: Set[str] = set()
            for index, statement in enumerate(expected_level_indices):
                if type(statement) is not llir.Assign:
                    continue
                root_name = _llir_assignment_root_name(statement.var)
                level = expected_position_levels.get(cast(str, root_name))
                if level is None:
                    continue
                expected_level_indices[index] = self._completed_position_init_statement(
                    level
                )
                completed_position_inits.add(cast(str, root_name))
            if completed_position_inits != set(expected_position_levels):
                _fail(
                    _SPARSE_WORKSPACE_LOST,
                    "the result assembler must own both position sentinels",
                )
            expected_level_index_group: List[llir.Stmt] = [
                llir.Comment("Init result level indices"),
                *expected_level_indices,
            ]
            expected_size_stmts = self.result_size_inits()
            if expected_size_stmts:
                expected_size_stmts = [
                    llir.Comment("Init result tensor level sizes"),
                    *expected_size_stmts,
                ]
            expected_kernel_abi = self.kernel_abi()
            expected_row_tail = self._row_assembly_statements()
            # This is the COMPLETION REFERENCE for the statement the dynamic
            # vector pass rewrites, so its marker must be the one that rewrite
            # carries across -- the marker on the ``Assign`` in
            # ``_row_assembly_statements``, verbatim.  If the two ever disagree
            # the completion comparison fails closed rather than accepting a
            # differently-marked statement, which is why they are spelled from
            # the same three references.
            expected_row_tail[-1] = llir.FunctionCallStmt(
                name="scorch_vector_set",
                args=[
                    llir.Var(
                        name=f"{result_name}1_pos",
                        type=llir.DataType.NO_TYPE,
                    ),
                    llir.FunctionCall(name=f"{result_name}0_crd.size", args=[]),
                    llir.FunctionCall(name=f"{result_name}1_crd.size", args=[]),
                ],
                result_storage=self._result_storage(
                    (RESULT_POS, 1, STORAGE_WRITE),
                    (RESULT_CRD, 0, STORAGE_READ),
                    (RESULT_CRD, 1, STORAGE_READ),
                ),
                local_callable=False,
            )
            expected_row_body: List[llir.Stmt] = [
                *self._row_prologue_statements(),
                llir.Comment("Initialize workspaces"),
                self._workspace_init_statement(),
                *self._merge_statements(),
                llir.BlankLine(),
                llir.Comment("Lower consumer CIN"),
                llir.FunctionCallStmt(
                    name=f"{self.workspace_decl.name}.sort",
                    args=[],
                ),
                self._completed_drain_loop(),
                *expected_row_tail,
            ]
            expected_body: List[llir.Stmt] = [
                *expected_kernel_abi.emit_entry_bindings(),
                *expected_size_stmts,
                *expected_kernel_abi.emit_input_prologue(),
                llir.BlankLine(),
                *expected_level_index_group,
                llir.Comment("Initialize result value array"),
                *expected_assembler.emit_value_array_init(),
                *self.tile_size_inits(),
                llir.BlankLine(),
                *self._outer_loop_prefix_statements(),
                self._outer_row_loop(expected_row_body),
                llir.BlankLine(),
                llir.Comment("Assembly compressed _level indices"),
                expected_root_close,
                *expected_final_assembly,
            ]
            expected_function = expected_kernel_abi.assemble_function(expected_body)
        except (
            LLIRTraversalError,
            AttributeError,
            RecursionError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            _fail(_SPARSE_WORKSPACE_LOST, str(error))
        try:
            completion_matches = _exact_sparse_completion_matches(
                function, expected_function
            )
        except LoopIRTargetError:
            raise
        except Exception as error:
            _fail(_SPARSE_WORKSPACE_LOST, str(error))
        if not completion_matches:
            _fail(
                _SPARSE_WORKSPACE_LOST,
                "the assembled function must exactly match the completed "
                "sparse-workspace target, including both checked position "
                "sentinels, the canonical producer/drain row, and final assembly",
            )
        return function

    def raw_loop_statements(self) -> List[llir.Stmt]:
        _TargetLowering._require_program_graph_unchanged(self)
        result_name = self.result_decl.name
        row_body: List[llir.Stmt] = [
            *self._row_prologue_statements(),
            *self._region_statements(),
        ]
        row_loop = self._outer_row_loop(row_body)
        return [
            *self._outer_loop_prefix_statements(),
            row_loop,
            llir.BlankLine(),
            llir.Comment("Assembly compressed _level indices"),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}0_pos",
                        type=llir.DataType.STD_VECTOR_C_INT,
                    ),
                    index=llir.Add(
                        llir.Var(
                            name=f"{result_name}0_pos_index",
                            type=llir.DataType.INT64,
                        ),
                        llir.Literal(1),
                    ),
                ),
                value=llir.FunctionCall(name=f"{result_name}0_crd.size", args=[]),
                result_storage=self._result_storage(
                    (RESULT_POS, 0, STORAGE_WRITE),
                    (RESULT_CRD, 0, STORAGE_READ),
                ),
            ),
        ]


class _RowScopeSparseWorkspaceLowering(_SparseWorkspaceLowering):
    """The sound dense-row CSR twin of the serial sparse-workspace family.

    Admits exactly the B1 producer/drain chain with an identity-ordered
    dense-row CSR (``ds``) result.  The defective legacy comparand for
    this family sizes ``C1_pos`` by the first operand's stored-row count,
    silently associating later rows' values with earlier rows whenever a
    logical row is empty; this typed route instead sizes and closes
    ``C1_pos`` from the logical result row extent: a per-row positional
    catch-up closes every skipped empty row before the stored row's
    drain, the stored row closes its own entry, and a final catch-up
    after the loop closes through ``C0_size``.  By construction the
    generated source therefore never byte-matches the legacy kernel; the
    family is proven against the production LoopIR oracle and the
    PyTorch dense reference under the established no-parity discipline.
    """

    def _admits_result_layout(self) -> bool:
        return (
            len(self.result_decl.levels) == 2
            and tuple(level.kind for level in self.result_decl.levels)
            == (LevelKind.DENSE, LevelKind.COMPRESSED)
            and tuple(level.mode for level in self.result_decl.levels) == (0, 1)
        )

    def _result_layout_requirement(self) -> str:
        return "an identity-ordered dense-row CSR result"

    def _row_close_statement(self) -> llir.Assign:
        """``C1_pos[C1_pos_index + 1] = C1_crd.size()`` (raw indexed form)."""

        result_name = self.result_decl.name
        return llir.Assign(
            var=llir.ArrayAccess(
                array=llir.Var(
                    name=f"{result_name}1_pos",
                    type=llir.DataType.STD_VECTOR_C_INT,
                ),
                index=llir.Add(
                    llir.Var(
                        name=f"{result_name}1_pos_index",
                        type=llir.DataType.INT64,
                    ),
                    llir.Literal(1),
                ),
            ),
            value=llir.FunctionCall(name=f"{result_name}1_crd.size", args=[]),
            result_storage=self._row_close_result_storage(),
        )

    def _row_close_result_storage(self) -> llir.ResultStorageMetadata:
        """The row close's marker, shared by the raw and the completed spelling.

        The raw indexed assignment and the checked call are the same statement
        before and after the dynamic-vector rewrite, which carries the marker
        across, so the completion reference has to state the identical
        references.  Spelling them once is what keeps the two from drifting.
        """

        return self._result_storage(
            (RESULT_POS, 1, STORAGE_WRITE),
            (RESULT_CRD, 1, STORAGE_READ),
        )

    def _completed_row_close_statement(self) -> llir.FunctionCallStmt:
        """The exact checked row close left by the dynamic-vector pass."""

        result_name = self.result_decl.name
        return llir.FunctionCallStmt(
            name="scorch_vector_set",
            args=[
                llir.Var(
                    name=f"{result_name}1_pos",
                    type=llir.DataType.NO_TYPE,
                ),
                llir.Add(
                    llir.Var(
                        name=f"{result_name}1_pos_index",
                        type=llir.DataType.INT64,
                    ),
                    llir.Literal(value=1, data_type=llir.DataType.INT32),
                ),
                llir.FunctionCall(name=f"{result_name}1_crd.size", args=[]),
            ],
            result_storage=self._row_close_result_storage(),
            local_callable=False,
        )

    def _row_catch_up_loop(self, bound: llir.Expr, *, completed: bool) -> llir.ForLoop:
        """Close every skipped logical row through ``bound`` exclusively."""

        result_name = self.result_decl.name
        pos_index = llir.Var(
            name=f"{result_name}1_pos_index",
            type=llir.DataType.INT64,
        )
        return llir.ForLoop(
            init=None,
            cond=llir.BinOp(op="<", left=pos_index, right=bound),
            update=llir.Increment(
                var=llir.Var(
                    name=f"{result_name}1_pos_index",
                    type=llir.DataType.INT64,
                )
            ),
            body=[
                (
                    self._completed_row_close_statement()
                    if completed
                    else self._row_close_statement()
                )
            ],
        )

    def _row_bound_var(self) -> llir.Var:
        return llir.Var(name=self.row_name, type=llir.DataType.INT64)

    def _extent_bound_var(self) -> llir.Var:
        return llir.Var(
            name=f"{self.result_decl.name}0_size",
            type=llir.DataType.INT64,
        )

    def _row_assembly_statements(self) -> List[llir.Stmt]:
        return [
            llir.BlankLine(),
            llir.BlankLine(),
            llir.Comment("Assembly compressed _level indices"),
            self._row_close_statement(),
        ]

    def raw_loop_statements(self) -> List[llir.Stmt]:
        _TargetLowering._require_program_graph_unchanged(self)
        row_body: List[llir.Stmt] = [
            *self._row_prologue_statements(),
            llir.Comment("Assemble COMPRESSED level"),
            self._row_catch_up_loop(self._row_bound_var(), completed=False),
            *self._region_statements(),
        ]
        row_loop = self._outer_row_loop(row_body)
        return [
            *self._outer_loop_prefix_statements(),
            row_loop,
            llir.BlankLine(),
            llir.Comment("Assembly compressed _level indices"),
            self._row_catch_up_loop(self._extent_bound_var(), completed=False),
        ]

    def complete_sparse_workspace(self, function: llir.Function) -> llir.Function:
        """Require the exact dynamic-vector rewrite owned by this target.

        The reconstruction mirrors the B1 discipline — every expected node
        is locally owned, the managed pass is never consulted — with the
        dense-row CSR differences: one checked position sentinel, the
        per-row and final positional catch-ups, and no compressed-parent
        coordinate assembly.
        """

        result_name = self.result_decl.name
        try:
            expected_assembler = self.result_assembler()
            expected_final_assembly = expected_assembler.emit_final_assembly()
            expected_level_indices = expected_assembler.emit_level_indices_init()
            sentinel_name = f"{result_name}1_pos"
            completed_position_inits: Set[str] = set()
            for index, statement in enumerate(expected_level_indices):
                if type(statement) is not llir.Assign:
                    continue
                root_name = _llir_assignment_root_name(statement.var)
                if root_name != sentinel_name:
                    continue
                expected_level_indices[index] = self._completed_position_init_statement(
                    1
                )
                completed_position_inits.add(cast(str, root_name))
            if completed_position_inits != {sentinel_name}:
                _fail(
                    _SPARSE_WORKSPACE_LOST,
                    "the result assembler must own the row position sentinel",
                )
            expected_level_index_group: List[llir.Stmt] = [
                llir.Comment("Init result level indices"),
                *expected_level_indices,
            ]
            expected_size_stmts = self.result_size_inits()
            if expected_size_stmts:
                expected_size_stmts = [
                    llir.Comment("Init result tensor level sizes"),
                    *expected_size_stmts,
                ]
            expected_kernel_abi = self.kernel_abi()
            expected_row_tail: List[llir.Stmt] = [
                llir.BlankLine(),
                llir.BlankLine(),
                llir.Comment("Assembly compressed _level indices"),
                self._completed_row_close_statement(),
            ]
            expected_row_body: List[llir.Stmt] = [
                *self._row_prologue_statements(),
                llir.Comment("Assemble COMPRESSED level"),
                self._row_catch_up_loop(self._row_bound_var(), completed=True),
                llir.Comment("Initialize workspaces"),
                self._workspace_init_statement(),
                *self._merge_statements(),
                llir.BlankLine(),
                llir.Comment("Lower consumer CIN"),
                llir.FunctionCallStmt(
                    name=f"{self.workspace_decl.name}.sort",
                    args=[],
                ),
                self._completed_drain_loop(),
                *expected_row_tail,
            ]
            expected_body: List[llir.Stmt] = [
                *expected_kernel_abi.emit_entry_bindings(),
                *expected_size_stmts,
                *expected_kernel_abi.emit_input_prologue(),
                llir.BlankLine(),
                *expected_level_index_group,
                llir.Comment("Initialize result value array"),
                *expected_assembler.emit_value_array_init(),
                *self.tile_size_inits(),
                llir.BlankLine(),
                *self._outer_loop_prefix_statements(),
                self._outer_row_loop(expected_row_body),
                llir.BlankLine(),
                llir.Comment("Assembly compressed _level indices"),
                self._row_catch_up_loop(self._extent_bound_var(), completed=True),
                *expected_final_assembly,
            ]
            expected_function = expected_kernel_abi.assemble_function(expected_body)
        except (
            LLIRTraversalError,
            AttributeError,
            RecursionError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            _fail(_SPARSE_WORKSPACE_LOST, str(error))
        try:
            completion_matches = _exact_sparse_completion_matches(
                function, expected_function
            )
        except LoopIRTargetError:
            raise
        except Exception as error:
            _fail(_SPARSE_WORKSPACE_LOST, str(error))
        if not completion_matches:
            _fail(
                _SPARSE_WORKSPACE_LOST,
                "the assembled function must exactly match the completed "
                "row-scope sparse-workspace target, including the checked "
                "position sentinel, both positional catch-ups, and the "
                "canonical producer/drain row",
            )
        return function


def _stored_prefix_positions(
    loops: Sequence[_Loop], dense_prefix: int
) -> Tuple[int, ...]:
    """Which dense result prefix levels this nest drives with a stored stream.

    Read from the collected loop nest and the receiver's own dense prefix length,
    so it is a property of the verified program rather than of any layout string.
    An empty result is the inherited all-dense prefix, whose emission this
    predicate leaves untouched.
    """

    return tuple(
        position
        for position in range(min(dense_prefix, len(loops)))
        if loops[position].kind is _SPARSE or loops[position].kind is _MERGED
    )


def _needs_stored_prefix_final_catch_up(
    lowering: _TargetLowering, dense_prefix: int
) -> bool:
    """Whether this nest owes one final catch-up past its stored prefix.

    Carries the same ``dense_prefix < len(levels)`` guard
    ``_dense_loop_owns_result_assembly`` carries: with no compressed level below
    the prefix there is no position array to close, and no level to name.
    """

    return 0 < dense_prefix < len(lowering.result_decl.levels) and bool(
        _stored_prefix_positions(lowering.loops, dense_prefix)
    )


def _stored_prefix_cell_total(
    lowering: _TargetLowering, dense_prefix: int
) -> llir.Expr:
    """How many cells the dense result prefix has, as one bound expression.

    The first compressed result level owns one segment per prefix cell, numbered
    in the prefix's own lexicographic order, so the index that closes the last
    segment is the PRODUCT of the prefix extents.  Each factor is spelled by the
    same ``_loop_bound_var`` policy ``_assembly_catch_up_bound`` uses for the
    same level, so the total cannot disagree with the per-cell numbering.
    """

    total: Optional[llir.Expr] = None
    for position in range(dense_prefix):
        extent = lowering._loop_bound_var(lowering.loops[position])
        total = extent if total is None else llir.Mul(left=total, right=extent)
    if total is None:
        _fail(
            "unsupported_program_shape",
            "a stored dense result prefix needs at least one prefix level",
        )
        raise AssertionError("unreachable")
    return total


def _stored_prefix_open_statements(
    lowering: _TargetLowering, position: int
) -> List[llir.Stmt]:
    """The catch-up a STORED innermost dense-prefix loop owes before its body.

    This is the same group ``_lower_dense`` emits for the same level when the
    loop is dense; only its position within the body differs, because a stored
    loop must resolve its own coordinate before a bound that reads it.
    """

    return [
        llir.Comment("Assemble COMPRESSED level"),
        lowering._assembly_catch_up(
            lowering.loops[position],
            lowering._dense_assembly_close_level(position),
        ),
    ]


def _stored_prefix_close_statements(
    lowering: _TargetLowering, position: int
) -> List[llir.Stmt]:
    """The close a STORED innermost dense-prefix loop owes after its body."""

    return [
        llir.BlankLine(),
        llir.Comment("Assembly compressed _level indices"),
        lowering._assembly_result_pos_set(
            lowering._dense_assembly_close_level(position)
        ),
    ]


def _stored_prefix_final_statements(
    lowering: _TargetLowering, dense_prefix: int
) -> List[llir.Stmt]:
    """Close every prefix cell a stored prefix never reached.

    A dense prefix loop ends at its own extent, so its last cell's close is the
    level's last segment and nothing is left open.  A stored prefix stops at its
    last stored coordinate, so every cell after it -- and, with more than one
    prefix level, every cell of every skipped outer coordinate -- is still open.
    One catch-up through the prefix's total cell count closes all of them, which
    is exactly what the rank-2 row-scope family does through ``C0_size``.
    """

    return [
        llir.BlankLine(),
        llir.Comment("Assembly compressed _level indices"),
        lowering._assembly_catch_up(
            lowering.loops[dense_prefix - 1],
            lowering._dense_assembly_close_level(dense_prefix - 1),
            bound=_stored_prefix_cell_total(lowering, dense_prefix),
        ),
    ]


class _OrderedKeyRegionEmission(_TargetLowering):
    """The region emission shared by the targets that lower a sparse workspace region.

    A :class:`SparseWorkspaceRegion` lowers the same way whatever assembles the
    result levels around it: one workspace whose type is chosen by the key rank,
    one merging insertion per producer leaf at the key coordinates in key order,
    and a drain that binds each sorted entry's key components and value.  The
    owner sets ``workspace_decl``, ``sparse_insert``, ``sparse_append``,
    ``key_rank``, ``key_loops`` (the producer loops binding the key components,
    in key order) and ``prefix_depth`` (the result levels bound above the
    region) while it validates the chain.
    """

    workspace_decl: SparseWorkspaceDecl
    sparse_insert: SparseWorkspaceInsert
    sparse_append: AppendEntry
    key_rank: int
    key_loops: List[_Loop]
    prefix_depth: int

    def _drain_coordinate_name(self, component: int) -> str:
        """The emitted name of one drained key component.

        It is the key dimension's own display name -- the same name the
        producer loop that inserted that component uses -- so the drain and
        the producer cannot disagree about which coordinate they mean.
        """

        return self.dimension_names[self.workspace_decl.key_dimensions[component]]

    def _workspace_init_statement(self) -> llir.VarInit:
        workspace = self.workspace_decl
        torch_dtype = _SCALAR_TO_TORCH[workspace.dtype]
        element_type = dtype_to_c_datatype(torch_dtype)
        if self.key_rank == 1:
            return llir.VarInit(
                var=llir.Var(name=workspace.name, type=llir.DataType.AUTO),
                value=llir.FunctionCall(
                    name=f"coo_workspace_1d<{element_type.value}, 1>",
                    args=[llir.Literal(value=1024, data_type=llir.DataType.INT)],
                ),
            )
        # The rank-K container's shape vector is the KEY domain's extents,
        # never the result shape: it bounds, dedups and flattens key
        # coordinates, so conflating it with the result rank is exactly what
        # made every insertion of a rank-K key throw.
        return llir.VarInit(
            var=llir.Var(name=workspace.name, type=llir.DataType.AUTO),
            value=llir.FunctionCall(
                name=f"coo_workspace<{element_type.value}, {self.key_rank}>",
                args=[
                    llir.Literal(value=1024, data_type=llir.DataType.INT),
                    llir.Array(
                        values=[
                            self._key_extent_expression(component)
                            for component in range(self.key_rank)
                        ],
                        data_type=llir.DataType.INT64,
                    ),
                ],
            ),
        )

    def _key_extent_expression(self, component: int) -> llir.Expr:
        """The declared extent of one key dimension.

        Every key component drains into its own result level, so the result
        shape entry for that level IS the key domain's extent -- read from
        the runtime result shape, not from any layout assumption.
        """

        return llir.ArrayAccess(
            array=llir.Var(
                name="result_shape",
                type=llir.DataType.INT64_SPAN,
            ),
            index=llir.Literal(
                value=self.prefix_depth + component,
                data_type=llir.DataType.INT,
            ),
        )

    def _innermost_merge_index(self) -> object:
        innermost = None
        for loop in self.loops:
            if loop.kind is _MERGED:
                innermost = loop.index
        return innermost

    def _insert_value(
        self, aligned: Optional[Set[CursorId]] = None
    ) -> Optional[llir.Expr]:
        """The insertion's value expression at its own alignment state.

        Only fully-aligned merge cases descend, so every enclosing merge's
        cursors are aligned where the insertion runs, as is every
        single-cursor loop's own cursor.  When the innermost producer loop is
        itself a merge, ``aligned`` carries that one loop's case instead, and
        an absent operand folds to its declared additive identity.
        """

        expression = self._access_value_expression()
        if not any(loop.kind is _MERGED for loop in self.loops):
            return self._lower_value(expression)
        innermost = self._innermost_merge_index()
        resolved: Set[CursorId] = set()
        for loop in self.loops:
            if aligned is not None and loop.index == innermost:
                resolved |= set(aligned)
                continue
            resolved |= {cursor.cursor for cursor in loop.cursors}
        return self._merged_case_value(expression, resolved)

    def _insert_statement(self, value: Optional[llir.Expr] = None) -> llir.Stmt:
        if value is None:
            lowered = self._insert_value()
            if lowered is None:
                _fail(
                    "unsupported_program_shape",
                    "the workspace insertion value folded away outside a "
                    "merged alignment case",
                )
            value = cast(llir.Expr, lowered)
        return llir.FunctionCallStmt(
            name=f"{self.workspace_decl.name}.insert",
            args=[
                llir.Array(
                    values=[
                        llir.Var(
                            name=self._loop_var_name(loop),
                            type=llir.DataType.INT64,
                        )
                        for loop in self.key_loops
                    ],
                    data_type=llir.DataType.INT64,
                ),
                value,
            ],
        )

    def _drain_entry_bindings(self, iterator_var: llir.Var) -> List[llir.Stmt]:
        """Bind the drained key components and merged value."""

        workspace_name = self.workspace_decl.name
        torch_dtype = _SCALAR_TO_TORCH[self.workspace_decl.dtype]
        stmts: List[llir.Stmt] = []
        key_expr: llir.Expr = llir.MemberAccess(base=iterator_var, member="first")
        for component in range(self.key_rank):
            value: llir.Expr
            if self.key_rank == 1:
                value = key_expr
            else:
                value = llir.ArrayAccess(
                    array=llir.MemberAccess(base=iterator_var, member="first"),
                    index=llir.Literal(value=component, data_type=llir.DataType.INT),
                )
            stmts.append(
                llir.VarInit(
                    var=llir.Var(
                        name=self._drain_coordinate_name(component),
                        type=llir.DataType.INT64,
                    ),
                    value=value,
                )
            )
        stmts.append(
            llir.VarInit(
                var=llir.Var(
                    name=f"{workspace_name}_value",
                    type=dtype_to_c_datatype(torch_dtype),
                ),
                value=llir.MemberAccess(base=iterator_var, member="second"),
            )
        )
        return stmts

    def _region_access_value_expression(self) -> Expr:
        state = object.__getattribute__(self.sparse_insert, "__dict__")
        if type(state) is not dict or "value" not in state:
            _fail(
                "unsupported_program_shape",
                "the workspace insertion has malformed stored value state",
            )
        return cast(Expr, state["value"])

    def _region_target_owner_signature(self) -> Tuple[object, ...]:
        """Seal both owning statements: the insertion and the ordered append.

        The shared builder knows the leaf statement kinds of the streaming
        families; this family's owners are a workspace insertion and an
        append whose value is the drained entry, so their exact stored state
        is validated here with the same discipline.
        """

        def owned_state(statement: object, expected: type, fields: Set[str]) -> dict:
            if type(statement) is not expected:
                _fail(
                    "unsupported_program_shape",
                    "the target value owner is no longer the exact statement "
                    "this family admitted",
                )
            state = object.__getattribute__(statement, "__dict__")
            if (
                type(state) is not dict
                or any(type(key) is not str for key in state)
                or set(state) != fields
            ):
                _fail(
                    "unsupported_program_shape",
                    "the target value owner contains malformed stored state",
                )
            return cast(dict, state)

        def identity(value: object, expected: type, label: str) -> int:
            primitive = _stored_identity_value(value, expected)
            if primitive is None:
                _fail(
                    "unsupported_program_shape",
                    f"the target value owner has a malformed {label}",
                )
            return cast(int, primitive)

        insert_state = owned_state(
            self.sparse_insert,
            SparseWorkspaceInsert,
            {"node_id", "workspace", "coords", "op", "value"},
        )
        if insert_state["op"] is not ReduceOp.ADD:
            _fail(
                "unsupported_program_shape",
                "the workspace insertion has a malformed reduction operator",
            )
        if type(insert_state["coords"]) is not tuple:
            _fail(
                "unsupported_program_shape",
                "the workspace insertion coordinates must remain an owned tuple",
            )
        append_state = owned_state(
            self.sparse_append,
            AppendEntry,
            {"node_id", "tensor", "coords", "value"},
        )
        if type(append_state["coords"]) is not tuple:
            _fail(
                "unsupported_program_shape",
                "the ordered append coordinates must remain an owned tuple",
            )
        drained = append_state["value"]
        if type(drained) is not SparseWorkspaceValue:
            _fail(
                "unsupported_program_shape",
                "the ordered append must write the drained workspace entry",
            )
        return (
            "ordered_key_workspace",
            id(self.sparse_insert),
            identity(insert_state["node_id"], LoopIRNodeId, "insertion node identity"),
            identity(
                insert_state["workspace"], WorkspaceId, "insertion workspace identity"
            ),
            tuple(
                self._validated_value_expression_signature(coord)
                for coord in insert_state["coords"]
            ),
            "add",
            self._validated_value_expression_signature(insert_state["value"]),
            id(self.sparse_append),
            identity(append_state["node_id"], LoopIRNodeId, "append node identity"),
            identity(append_state["tensor"], SymbolId, "append tensor identity"),
            tuple(
                self._validated_value_expression_signature(coord)
                for coord in append_state["coords"]
            ),
            identity(
                object.__getattribute__(drained, "__dict__").get("workspace"),
                WorkspaceId,
                "drained workspace identity",
            ),
        )

    def _region_merged_case_stmts(
        self, loop: _Loop, aligned: Set[CursorId]
    ) -> Optional[List[llir.Stmt]]:
        """One alignment case of a merged producer loop.

        A merge above the innermost producer loop descends into its child
        loop; only the fully-aligned case can, because a one-sided branch
        would have to iterate a child stream the absent operand does not
        carry.  The innermost merge instead inserts, folding the case's own
        absent-operand identity into the value exactly as the shared merged
        value lowering does.
        """

        position = self.loop_positions[loop.index]
        if position != len(self.loops) - 1:
            if aligned != {cursor.cursor for cursor in loop.cursors}:
                _fail(
                    "unsupported_program_shape",
                    "a one-sided merge case above the innermost producer "
                    "loop would need a child stream the absent operand does "
                    "not carry",
                )
            return self._loop_children(position)
        value = self._insert_value(aligned)
        if value is None:
            return None
        return [self._insert_statement(value)]


class _OrderedKeySparseWorkspaceLowering(_OrderedKeyRegionEmission):
    """Rank-general target lowering for the ordered-key sparse workspace.

    This is the structural generalization of the two K = 1 workspace
    targets: the same region semantics over a key domain of ANY rank, over
    ANY producer nest the general loop machinery can already emit, and over
    a result of any rank whose levels split into a bound prefix and a
    drained compressed suffix.  Nothing here is layout- or name-driven:
    admission reads level kinds, declared dimensions, loop node types and
    bound coordinate identities, and the emitted runtime type is chosen by
    the key rank alone.

    The admitted shape, stated once:

    - ``p >= 0`` prefix loops, outermost first, each binding result level
      ``l`` -- a :class:`DenseFor` for a dense level, a single-cursor
      :class:`SparseFor` for a compressed one.  ``p == 0`` means the region
      owns the program root, which is what a whole-tensor rank-K reduction
      needs;
    - one :class:`SparseWorkspaceRegion` whose producer is any nest of
      dense, single-cursor sparse, or two-cursor merged loops descending to
      exactly one merging ADD :class:`SparseWorkspaceInsert` whose ``K``
      coordinates are the ``K`` innermost producer loops' coordinates, in
      key order;
    - a consumer that is the one ordered drain binding ``K`` indices and
      appending the drained value at the prefix coordinates followed by the
      drained key.

    Assembly keeps coordinates strictly distinct from positions.  Each key
    level above the innermost appends a coordinate only when the drained key
    opens a new segment there, and every compressed level's position array
    is written at its own parent's coordinate count -- the parent link -- so
    a rank-3 key assembles three genuinely nested levels rather than three
    zipped coordinate lists.  The drain visits entries in strictly
    increasing lexicographic key order (the region's own contract), which is
    exactly the order those appends require, so no sort appears in the
    assembly.

    ``coo_workspace<T, K>`` is already rank-general; it receives the KEY
    domain's extents, never the result shape, which is what makes its rank
    invariant hold.  ``K == 1`` keeps the retained ``coo_workspace_1d``
    spelling, so the migrated families' generated C++ is unchanged.
    """

    def __init__(
        self,
        program: LoopProgram,
        input_shapes: Mapping[SymbolId, Tuple[int, ...]],
        result_shape: Tuple[int, ...],
    ) -> None:
        self.program = program
        self._input_symbols, seal_token = self._snapshot_program_inputs(program)
        self.decls = {decl.symbol: decl for decl in program.tensors}
        if len(program.outputs) != 1:
            _fail(
                "unsupported_program_shape",
                "this target lowering supports exactly one output tensor",
            )
        self.result_symbol = program.outputs[0]
        self.result_decl = self.decls[self.result_symbol]
        self.result_is_dense = False
        self.sparse_program = True
        self.dimension_names = {}
        self._access_ids = {}
        self.region = None
        self.panel = None
        self.relayout = None
        self.result_tile = None
        self.result_tile_depth = -1
        self._tiled_leaf = None
        self._tiled_view = None
        self.relayout_depth = -1
        self._dense_prefix = 0
        if program.parallel is not None:
            _fail(
                "unsupported_program_shape",
                "the ordered-key sparse-workspace family owns no parallel " "selection",
            )
        self.parallel = None
        self._validate_display_names()
        self._validate_result_layout()
        self.shapes = self._validate_shapes(input_shapes, result_shape)
        self.loops = self._collect_ordered_key_chain()
        self._validate_loop_variable_names()
        self.loop_positions = {
            loop.index: position for position, loop in enumerate(self.loops)
        }
        self.cursor_loops = {}
        for position, loop in enumerate(self.loops):
            for cursor in loop.cursors:
                self.cursor_loops[cursor.cursor] = position
        self._bound_position_snapshot = MappingProxyType(
            self._validated_bound_position_bindings()
        )
        self._position_load_signatures = {}
        self.loads, self.cursor_values = self._collect_accesses()
        self._value_expression_snapshot = self._validated_value_expression_signature(
            self._access_value_expression()
        )
        self._target_owner_snapshot = self._validated_target_owner_signature()
        self.level_drivers = self._compute_level_drivers()
        self._validate_access_orders()
        self._reserve_merge_names()
        self._reserve_family_names()
        self._seal_target_state(seal_token)

    # -- admission ------------------------------------------------------------

    def _validate_result_layout(self) -> None:
        levels = self.result_decl.levels
        if tuple(level.mode for level in levels) != tuple(range(len(levels))):
            _fail(
                "unsupported_program_shape",
                "the ordered-key sparse-workspace target requires an "
                "identity-ordered result",
            )
        dense_prefix = 0
        while (
            dense_prefix < len(levels) and levels[dense_prefix].kind is LevelKind.DENSE
        ):
            dense_prefix += 1
        if any(
            level.kind is not LevelKind.COMPRESSED for level in levels[dense_prefix:]
        ):
            _fail(
                "unsupported_program_shape",
                "the ordered-key sparse-workspace target requires a dense "
                "prefix followed by compressed levels",
            )
        self._dense_prefix = dense_prefix

    def _collect_ordered_key_chain(self) -> List[_Loop]:
        """Validate the whole admitted shape and return the lexical loop nest.

        The returned nest is the prefix loops followed by the producer loops,
        which is exactly the chain the shared loop machinery emits; the drain
        is not a loop node and is emitted by this target directly.
        """

        def require(condition: bool, what: str) -> None:
            if not condition:
                _fail(
                    "unsupported_program_shape",
                    f"the ordered-key sparse-workspace target requires {what}",
                )

        result_levels = self.result_decl.levels
        loops: List[_Loop] = []
        prefix_indices: List[IndexId] = []
        body: Stmt = self.program.body
        region: Optional[SparseWorkspaceRegion] = None
        while region is None:
            require(
                type(body) is Block and len(cast(Block, body).statements) == 1,
                "a single-statement prefix chain",
            )
            only = cast(Block, body).statements[0]
            if type(only) is SparseWorkspaceRegion:
                region = cast(SparseWorkspaceRegion, only)
                break
            level = len(loops)
            require(
                level < len(result_levels),
                "no more prefix loops than result levels",
            )
            if type(only) is DenseFor:
                dense_for = cast(DenseFor, only)
                # A dense loop visits every cell of its level, including cells
                # under which the operands stored nothing.  Above a dense
                # result level that is the level's own storage.  Above a
                # compressed one the coordinate must materialize only when the
                # compressed result level directly below it gained entries --
                # the structural guard ``_parent_append_statements`` emits
                # (``C{l+1}_pos.back() < pC{l+1}``), which is exact for any
                # producer because it asks whether the child appended.  Every
                # level below the bound prefix is a drained compressed level,
                # so that child exists exactly when this level is not the last.
                require(
                    result_levels[level].kind is LevelKind.DENSE
                    or (
                        level + 1 < len(result_levels)
                        and result_levels[level + 1].kind is LevelKind.COMPRESSED
                    ),
                    "a dense prefix loop above a compressed result level only "
                    "when a compressed result level below it guards the append",
                )
                loops.append(
                    _Loop(_DENSE, dense_for.index, dense_for.dimension, dense_for, ())
                )
                prefix_indices.append(dense_for.index)
                body = dense_for.body
                continue
            if type(only) is SparseFor:
                sparse_for = cast(SparseFor, only)
                require(
                    result_levels[level].kind is LevelKind.COMPRESSED
                    or level < self._dense_prefix,
                    "a stored prefix loop only above a compressed result level "
                    "or a dense result prefix level whose skipped cells it "
                    "catches up",
                )
                cursor = sparse_for.cursor
                loops.append(
                    _Loop(
                        _SPARSE,
                        sparse_for.coord_index,
                        self._level_dimension(cursor.tensor, cursor.level),
                        sparse_for,
                        (cursor,),
                    )
                )
                prefix_indices.append(sparse_for.coord_index)
                body = sparse_for.body
                continue
            require(False, "a dense or single-cursor sparse prefix loop")
        assert region is not None
        workspace_decl = region.workspace
        require(
            type(workspace_decl) is SparseWorkspaceDecl,
            "an exact sparse workspace declaration",
        )
        key_rank = len(workspace_decl.key_dimensions)
        prefix = len(loops)
        require(
            prefix + key_rank == len(result_levels),
            "one prefix loop per bound result level and one key dimension "
            "per drained result level",
        )
        require(
            all(level.kind is LevelKind.COMPRESSED for level in result_levels[prefix:]),
            "every drained result level to be compressed",
        )
        require(
            workspace_decl.dtype is self.result_decl.dtype
            and self.result_decl.dtype in _SCALAR_TO_TORCH,
            "one shared supported scalar type for the workspace and result",
        )

        # -- producer -------------------------------------------------------
        producer_body: Stmt = region.producer
        insert: Optional[SparseWorkspaceInsert] = None
        while insert is None:
            require(
                type(producer_body) is Block
                and len(cast(Block, producer_body).statements) == 1,
                "a single-statement producer nest",
            )
            only = cast(Block, producer_body).statements[0]
            if type(only) is SparseWorkspaceInsert:
                insert = cast(SparseWorkspaceInsert, only)
                break
            if type(only) is DenseFor:
                dense_for = cast(DenseFor, only)
                loops.append(
                    _Loop(_DENSE, dense_for.index, dense_for.dimension, dense_for, ())
                )
                producer_body = dense_for.body
                continue
            if type(only) is SparseFor:
                sparse_for = cast(SparseFor, only)
                cursor = sparse_for.cursor
                loops.append(
                    _Loop(
                        _SPARSE,
                        sparse_for.coord_index,
                        self._level_dimension(cursor.tensor, cursor.level),
                        sparse_for,
                        (cursor,),
                    )
                )
                producer_body = sparse_for.body
                continue
            if type(only) is MergedSparseFor:
                merged = cast(MergedSparseFor, only)
                require(
                    _supported_merge(merged),
                    "two-cursor merges, or intersections of more cursors, "
                    "binding every aligned position",
                )
                first = merged.cursors[0]
                loops.append(
                    _Loop(
                        _MERGED,
                        merged.coord_index,
                        self._level_dimension(first.tensor, first.level),
                        merged,
                        tuple(merged.cursors),
                    )
                )
                producer_body = merged.body
                continue
            require(
                False,
                "a dense, single-cursor sparse, or two-cursor merged producer " "loop",
            )
        require(
            insert.workspace == workspace_decl.workspace
            and insert.op is ReduceOp.ADD
            and len(insert.coords) == key_rank
            and all(type(coord) is IndexValue for coord in insert.coords),
            "an ADD insertion of the region's own workspace at plain "
            "coordinates, one per key dimension",
        )
        # The key loops are the producer loops that bind the insertion's
        # coordinates.  They may sit below the innermost reduction or between
        # two reductions: the drain orders keys itself, so only their
        # nesting order (key order) and the reduction at the region's top are
        # structural obligations.
        producer_positions = {
            loop.index: position
            for position, loop in enumerate(loops)
            if position >= prefix
        }
        insert_indices = [cast(IndexValue, coord).index for coord in insert.coords]
        require(
            all(index in producer_positions for index in insert_indices),
            "each insertion coordinate bound by a producer loop",
        )
        key_positions = [producer_positions[index] for index in insert_indices]
        require(
            all(
                earlier < later
                for earlier, later in zip(key_positions, key_positions[1:])
            )
            and key_positions[0] > prefix,
            "key loops nested in key order below a reduction loop at the "
            "region's top",
        )
        key_loops = [loops[position] for position in key_positions]
        require(
            tuple(loop.dimension for loop in key_loops)
            == tuple(workspace_decl.key_dimensions),
            "the declared key dimensions to be exactly the drained loops' "
            "own dimensions",
        )

        # -- consumer -------------------------------------------------------
        consumer = region.consumer
        require(
            type(consumer) is Block
            and len(consumer.statements) == 1
            and type(consumer.statements[0]) is SparseWorkspaceDrainFor,
            "the one ordered drain as the whole consumer",
        )
        drain = cast(SparseWorkspaceDrainFor, consumer.statements[0])
        require(
            drain.workspace == workspace_decl.workspace
            and len(drain.indices) == key_rank,
            "a drain of the region's own workspace binding one index per key "
            "dimension",
        )
        drain_body = drain.body
        require(
            type(drain_body) is Block
            and len(drain_body.statements) == 1
            and type(drain_body.statements[0]) is AppendEntry,
            "the ordered append as the drain loop's whole body",
        )
        append = cast(AppendEntry, drain_body.statements[0])
        require(
            append.tensor == self.result_symbol
            and len(append.coords) == len(result_levels)
            and all(type(coord) is IndexValue for coord in append.coords)
            and [cast(IndexValue, coord).index for coord in append.coords]
            == [*prefix_indices, *drain.indices]
            and type(append.value) is SparseWorkspaceValue
            and cast(SparseWorkspaceValue, append.value).workspace
            == workspace_decl.workspace,
            "an append of the drained value at the prefix and drained " "coordinates",
        )
        require(
            len({loop.dimension for loop in loops}) == len(loops),
            "one distinct declared dimension per loop",
        )

        self.sparse_region = region
        self.workspace_decl = workspace_decl
        self.sparse_insert = insert
        self.sparse_drain = drain
        self.sparse_append = append
        self.key_rank = key_rank
        self.key_loops = key_loops
        self.prefix_depth = prefix
        self.leaf = insert
        return loops

    def _access_value_expression(self) -> Expr:
        return self._region_access_value_expression()

    def _leaf_indices(self) -> Tuple[Expr, ...]:
        """The loop coordinates that drive each result level.

        A prefix level is driven by its own binding loop.  A drained level is
        driven by the producer loop that GENERATED that key component -- the
        drain's own bound index is a consumer-side name for the same
        coordinate and is not a loop variable of the nest, so the shared
        level-driver machinery is told the producer loop, which is the
        coordinate's real source.  The emitted result access keeps the
        drain's own indices.
        """

        return (
            *self.sparse_append.coords[: self.prefix_depth],
            *self.sparse_insert.coords,
        )

    def _validated_target_owner_signature(self) -> Tuple[object, ...]:
        return self._region_target_owner_signature()

    def _reserve_family_names(self) -> None:
        workspace_name = self.workspace_decl.name
        if not _safe_cpp_display_identifier(workspace_name):
            _fail(
                "invalid_display_name",
                f"workspace name {workspace_name!r} is not a safe ASCII C++ "
                "identifier",
            )
        owner = f"workspace {workspace_name!r}"
        self._reserve_generated_name(
            "coo_workspace_1d" if self.key_rank == 1 else "coo_workspace",
            "the ordered-key sparse-workspace runtime type",
        )
        self._reserve_generated_name(workspace_name, owner)
        self._reserve_generated_name(f"{workspace_name}_value", owner)
        self._reserve_generated_name("it", "the workspace drain iterator")
        if self.key_rank > 1:
            self._reserve_generated_name(f"{workspace_name}_opened", owner)
        for level in range(self.prefix_depth, len(self.result_decl.levels) - 1):
            self._reserve_generated_name(
                f"{self.workspace_decl.name}_base{level}",
                owner,
            )
        chunked = self.parallel_chunk_context()
        if chunked is not None:
            assembly_owner = "the parallel chunk assembly"
            for name in (
                *PARALLEL_CHUNK_RUNTIME_SPELLINGS,
                *parallel_chunk_generated_names(chunked),
            ):
                self._reserve_generated_name(name, assembly_owner)

    # -- accumulation structure -----------------------------------------------

    def supported_accumulators(self) -> Tuple[str, ...]:
        """Both, because this family emits one and hosts the pass that emits the
        other.

        Its own emission declares ``coo_workspace_1d`` (rank-1 key) or
        ``coo_workspace`` (rank-K), which is the coordinate list; under a
        two-pass strategy the shared transform can replace a declaration it can
        reach with the chained one.  Whether it CAN reach it depends on the
        emitted body, which is the pass's own fact and its own refusal, and
        whether a two-pass strategy is even selected is checked once by the
        shared driver -- so both halves of the program-side question are answered
        where their inputs live rather than restated here.
        """

        return SPARSE_ACCUMULATOR_STRUCTURES

    # -- assembly strategy ----------------------------------------------------

    def supported_assemblies(self) -> Tuple[str, ...]:
        """All four, with the two-pass pair legal on the programs it is correct on.

        Five obstacles stood between this family and the two-pass strategies, and
        they were measured in order rather than reasoned about.  Two are closed in
        the shared layers:

        1. the count array is sized by the outer loop's trip count and indexed by
           its variable, which for a loop over a STORED level is a position
           rather than a coordinate.  Closed by giving the shared two-phase pass
           an explicit outer-cell domain, which this family states below;
        2. the fill phase advanced its cursor twice per appended coordinate --
           once from the append's own rewrite and once from this family's mirror
           bump ``p{R}{L}++``.  Closed in ``result_write_pass``, which now decides
           from the body which statement carries the advance.

        The remaining three are confined to a drain that assembles more than one
        compressed result level, and :meth:`two_pass_assembly_legal` declines
        exactly that shape with ``unsupported_assembly_strategy``: the drain's
        segment-open conditional reads ``{R}{L}_crd.back()``, and a phase with no
        coordinate vector cannot read it; the position close that conditional
        relies on is dropped by ``result_write_pass`` although only the FIRST
        compressed level's positions come from the prefix sums; and the marker
        truthfulness check refuses that conditional's own truthful marker because
        its direction half reads evidence from nested statement bodies.

        Two earlier obstacles were already closed before this: the pass
        recognized result writes only in legacy's ``push_back``/indexed-assign
        vocabulary, and this family's completion checkpoint refused any body
        change it does not model.
        """

        return SPARSE_ASSEMBLY_STRATEGIES

    def two_pass_assembly_legal(self) -> bool:
        """Whether this program CAN be assembled by counting first.

        Structural, extent-free, and about correctness only -- the same split the
        chunked strategy's own predicate keeps.  What the two-pass needs is
        weaker than what chunking needs in one respect and stronger in another.

        Weaker: chunking requires the outermost loop to cut the dense extent into
        CONTIGUOUS ranges, because concatenating per-chunk buffers in chunk order
        is what reproduces lexicographic order, and a stored stream does not
        partition an extent.  The two-pass needs only that each iteration's cell
        be identifiable and countable, and a stored prefix loop's coordinates are
        distinct and increasing within its one segment, so each cell is visited at
        most once and the prefix sum gives the cells it never visits their equal
        positions for free -- which is exactly the catch-up the single pass emits
        by hand.

        Stronger: every compressed level above the leaf must be closed by a
        prefix loop rather than by the drain.  A prefix loop closes it with the
        position-boundary conditional the shared pass understands in both phases;
        the drain instead compares the drained key against
        ``{R}{L}_crd.back()``, which neither phase has a coordinate vector to
        read.
        """

        levels = self.result_decl.levels
        if self._dense_prefix != 1 or not _partitionable_receiver(self.result_decl):
            return False
        if self.prefix_depth < 1:
            # A region owning the program root leaves the producer's own loops at
            # the top level, and the shared pass replaces the FIRST compatible
            # top-level loop -- which would be a producer loop, not the assembly.
            return False
        if self.prefix_depth != len(levels) - 1:
            return False
        outer = self.loops[0]
        if outer.kind is _SPARSE:
            cursor = outer.cursors[0]
            if (
                self.decls[cursor.tensor].levels[cursor.level].kind
                is not LevelKind.COMPRESSED
            ):
                # Only a compressed cursor level guarantees coordinates that are
                # distinct and increasing, which is what makes one cell one
                # iteration.  No other kind is executable today; checked rather
                # than assumed.
                return False
        elif outer.kind is not _DENSE:
            return False
        if (
            self.panel is not None
            or self.relayout is not None
            or self.result_tile is not None
            or self.parallel is not None
        ):
            # Already None for this family; checked rather than assumed,
            # because each would own part of the same assembly.
            return False
        return True

    def compressed_where_pass_spec(
        self, compile_options: CompileOptions
    ) -> Optional[CompressedWhereOpenMPPassSpec]:
        """The shared two-phase configuration, with this family's cell numbering.

        ``None`` when the resolved strategy is not a two-pass one.  A REQUESTED
        two-pass strategy this program cannot express fails closed with
        ``unsupported_assembly_strategy``, naming the shape -- the same treatment
        :meth:`parallel_chunk_context` gives an illegal chunked request, and for
        the same reason: answering a caller with a different kernel than the one
        they asked for is unobservable to them.  An UNREQUESTED one cannot arrive
        illegal: the automatic rule records a strategy only from
        :meth:`emittable_assemblies`, which lists the two-pass pair exactly
        where :meth:`two_pass_assembly_legal` holds.
        """

        if self.assembly_strategy() not in TWO_PASS_STRATEGIES:
            return None
        if not self.two_pass_assembly_legal():
            _fail(
                UNSUPPORTED_ASSEMBLY_STRATEGY,
                "a two-pass assembly needs a result whose level zero is dense "
                "with every level below it compressed, an outermost loop "
                "binding that dense level, every compressed level above the "
                "leaf closed by a prefix loop rather than by the workspace "
                "drain, and no panel, relayout or result tile attached",
            )
        return self._two_phase_spec(
            compile_options,
            self.workspace_decl,
            self._outer_cell_domain(),
        )

    def emittable_assemblies(self) -> Tuple[str, ...]:
        """The serial single pass, and each other strategy this program admits.

        The chunked single pass needs more than :meth:`chunk_assembly_legal`: its
        parallel arm opens on an estimate of the stored entries under the
        outermost loop, derived from the emitted loop itself, and a body that
        gives no such estimate cannot be gated.  That is asked of the serial body
        this lowering emits, so the answer is the builder's own.
        """

        emittable = [DEFAULT_SERIAL_STRATEGY]
        if self.chunk_assembly_legal() and parallel_chunk_gate_derivable(
            self._serial_loop_statements()
        ):
            emittable.append("single_pass_chunk_parallel")
        if self.two_pass_assembly_legal():
            emittable.extend(TWO_PASS_STRATEGIES)
        return tuple(
            strategy for strategy in SPARSE_ASSEMBLY_STRATEGIES if strategy in emittable
        )

    # -- parallel chunk assembly ----------------------------------------------

    def chunk_assembly_legal(self) -> bool:
        """Whether this program CAN be assembled from per-chunk buffers.

        Structural, extent-free, and about correctness only.  What it needs is a
        dense level 0 driven by the outermost loop with every remaining level
        compressed under it, because that is exactly the correspondence that
        makes "concatenate the chunks in outer-loop order" reproduce the required
        lexicographic assembly.

        A dense prefix DEEPER than one is declined rather than guessed at.  Its
        first compressed level's position array is indexed by a FLATTENED dense
        cell, so the pre-size, the per-chunk starting index and the shift range
        become products of the dense extents.  The mechanism generalizes; that
        index derivation needs its own statement and its own measurement, and
        shipping it unmeasured alongside the family this was built for would make
        the result harder to attribute.
        """

        if self._dense_prefix != 1 or not _partitionable_receiver(self.result_decl):
            return False
        if self.prefix_depth < 1 or self.loops[0].kind is not _DENSE:
            # A STORED loop above a dense result prefix level iterates the
            # operand's stored coordinates, which do not partition the dense
            # extent, so chunking it would not partition the result either.
            return False
        if self._owns_stored_prefix_assembly(0):
            return False
        if _needs_stored_prefix_final_catch_up(self, self._dense_prefix):
            return False
        if (
            self.panel is not None
            or self.relayout is not None
            or self.result_tile is not None
            or self.parallel is not None
        ):
            # Already None for this family; checked rather than assumed,
            # because each would own part of the same assembly.
            return False
        return True

    def parallel_chunk_context(self) -> Optional[ParallelChunkAssemblyContext]:
        """This result's chunked-assembly configuration, or ``None`` to stay serial.

        ``None`` when the resolved strategy is not the chunked one.  A REQUESTED
        chunked strategy that is not legal here fails closed with
        ``unsupported_assembly_strategy`` -- the caller asked for a kernel this
        program cannot express, and answering with a different kernel would be
        unobservable to them.  An UNREQUESTED one simply declines, which is how
        every receiver outside the domain keeps emitting exactly what it emits
        today.
        """

        if self.assembly_strategy() != "single_pass_chunk_parallel":
            return None
        if not self.chunk_assembly_legal():
            if self.program.assembly is None:
                return None
            _fail(
                UNSUPPORTED_ASSEMBLY_STRATEGY,
                "single_pass_chunk_parallel needs the outermost loop to be a "
                "dense loop binding the result's dense level zero, with every "
                "level below it compressed, no stored-prefix assembly, and no "
                "panel, relayout or result tile attached",
            )
        return self._chunk_context()

    def _chunk_context(self) -> ParallelChunkAssemblyContext:
        """The chunked assembly's configuration for this result."""

        levels = self.result_decl.levels
        return ParallelChunkAssemblyContext(
            result_name=self.result_decl.name,
            shared_position_level=1,
            compressed_levels=tuple(range(1, len(levels))),
            value_ctype=dtype_to_c_datatype(
                _SCALAR_TO_TORCH[self.result_decl.dtype]
            ).value,
            index_ctype=llir.DataType.INT.value,
            result_id=SymbolId(self.result_symbol.value),
        )

    # -- names ---------------------------------------------------------------

    # -- emission ------------------------------------------------------------

    def _lower_leaf(self) -> List[llir.Stmt]:
        return [self._insert_statement()]

    def _merged_case_stmts(
        self, loop: _Loop, aligned: Set[CursorId]
    ) -> Optional[List[llir.Stmt]]:
        return self._region_merged_case_stmts(loop, aligned)

    def _drain_statements(self) -> List[llir.Stmt]:
        workspace_name = self.workspace_decl.name
        result_name = self.result_decl.name
        levels = len(self.result_decl.levels)
        leaf_level = levels - 1
        iterator_var = llir.Var(name="it", type=llir.DataType.CONST_AUTO_REF)
        opened_var = llir.Var(name=f"{workspace_name}_opened", type=llir.DataType.BOOL)

        body: List[llir.Stmt] = self._drain_entry_bindings(iterator_var)
        body.append(llir.BlankLine())

        # Key levels above the leaf materialize one coordinate per NEW
        # segment.  ``opened`` cascades: once an outer key component starts a
        # new segment every inner one must too, even when its coordinate
        # repeats the previous entry's.  A coordinate result has no segments:
        # every drained entry stores its coordinate on every level, below.
        intermediate = (
            []
            if self._coordinate_result
            else list(range(self.prefix_depth, leaf_level))
        )
        if intermediate:
            body.append(llir.VarInit(var=opened_var, value=llir.Literal(False)))
        for level in intermediate:
            component = level - self.prefix_depth
            coordinate = llir.Var(
                name=self._drain_coordinate_name(component),
                type=llir.DataType.INT64,
            )
            body.append(
                llir.IfThenElse(
                    cond=llir.BinOp(
                        op="||",
                        left=opened_var,
                        right=llir.BinOp(
                            op="||",
                            left=llir.BinOp(
                                op="==",
                                left=llir.Var(
                                    name=f"p{result_name}{level}",
                                    type=llir.DataType.INT64,
                                ),
                                right=llir.Var(
                                    name=f"{workspace_name}_base{level}",
                                    type=llir.DataType.INT64,
                                ),
                            ),
                            right=llir.BinOp(
                                op="!=",
                                left=llir.FunctionCall(
                                    name=f"{result_name}{level}_crd.back", args=[]
                                ),
                                right=coordinate,
                            ),
                        ),
                    ),
                    then_body=[
                        llir.Assign(var=opened_var, value=llir.Literal(True)),
                        llir.FunctionCallStmt(
                            name=f"{result_name}{level}_crd.push_back",
                            args=[coordinate],
                            result_storage=self._result_storage(
                                (RESULT_CRD, level, STORAGE_WRITE)
                            ),
                        ),
                        llir.Increment(
                            var=llir.Var(
                                name=f"p{result_name}{level}",
                                type=llir.DataType.INT64,
                            )
                        ),
                    ],
                    # The condition reads this level's coordinate array through
                    # ``.back()``; the append inside carries its own marker.
                    result_storage=self._result_storage(
                        (RESULT_CRD, level, STORAGE_READ)
                    ),
                )
            )
        entry: List[llir.Stmt] = [
            # The drained value is a scalar the region owns, not a tensor
            # access, so it carries no access provenance -- the same
            # shape the retained rank-1 drain leaves behind.
            llir.FunctionCallStmt(
                name=f"{result_name}_values.emplace_back",
                args=[
                    llir.Var(
                        name=f"{workspace_name}_value",
                        type=llir.DataType.NO_TYPE,
                    )
                ],
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
            ),
            llir.FunctionCallStmt(
                name=f"{result_name}{leaf_level}_crd.emplace_back",
                args=[
                    llir.Var(
                        name=self._drain_coordinate_name(self.key_rank - 1),
                        type=llir.DataType.NO_TYPE,
                    )
                ],
                result_storage=self._result_storage(
                    (RESULT_CRD, leaf_level, STORAGE_WRITE)
                ),
            ),
            llir.Increment(
                var=llir.Var(
                    name=f"p{result_name}{leaf_level}",
                    type=llir.DataType.INT64,
                )
            ),
        ]
        if self._coordinate_result:
            # The levels above the leaf: the prefix loops' coordinates, then
            # the drained key's components above its last.
            entry = self._coordinate_entry_appends(
                entry,
                [
                    llir.Var(
                        name=(
                            self._loop_var_name(self.loops[level])
                            if level < self.prefix_depth
                            else self._drain_coordinate_name(level - self.prefix_depth)
                        ),
                        type=llir.DataType.INT64,
                    )
                    for level in range(leaf_level)
                ],
            )
        body.extend(entry)
        # Parent-link every intermediate key level: the child's position
        # array is written at the parent's own coordinate count, so a
        # repeated child coordinate under a new parent stays a new segment.
        for level in intermediate:
            body.append(
                llir.FunctionCallStmt(
                    name="scorch_vector_set",
                    args=[
                        llir.Var(
                            name=f"{result_name}{level + 1}_pos",
                            type=llir.DataType.NO_TYPE,
                        ),
                        llir.FunctionCall(
                            name=f"{result_name}{level}_crd.size", args=[]
                        ),
                        llir.FunctionCall(
                            name=f"{result_name}{level + 1}_crd.size", args=[]
                        ),
                    ],
                    result_storage=self._result_storage(
                        (RESULT_POS, level + 1, STORAGE_WRITE),
                        (RESULT_CRD, level, STORAGE_READ),
                        (RESULT_CRD, level + 1, STORAGE_READ),
                    ),
                    local_callable=False,
                )
            )
        return [
            llir.BlankLine(),
            llir.Comment("Lower consumer CIN"),
            llir.FunctionCallStmt(name=f"{workspace_name}.sort", args=[]),
            llir.ForLoopAuto(
                var=iterator_var,
                array=llir.Var(name=workspace_name, type=llir.DataType.AUTO),
                body=body,
            ),
        ]

    def _segment_base_statements(self) -> List[llir.Stmt]:
        """Snapshot each intermediate key level's coordinate count on entry.

        A region that runs once per prefix cell must not merge its first
        drained segment into the previous cell's last one just because the
        two coordinates happen to be equal, so "new segment" is measured
        against this region's own starting count, never against emptiness.
        """

        result_name = self.result_decl.name
        workspace_name = self.workspace_decl.name
        if self._coordinate_result:
            return []
        return [
            llir.VarInit(
                var=llir.Var(
                    name=f"{workspace_name}_base{level}",
                    type=llir.DataType.INT64,
                ),
                value=llir.Var(
                    name=f"p{result_name}{level}",
                    type=llir.DataType.INT64,
                ),
            )
            for level in range(self.prefix_depth, len(self.result_decl.levels) - 1)
        ]

    def _producer_statements(self) -> List[llir.Stmt]:
        producer = self.loops[self.prefix_depth]
        if producer.kind is _DENSE:
            return [llir.BlankLine(), self._lower_dense(self.prefix_depth)]
        if producer.kind is _SPARSE:
            return self._lower_sparse(self.prefix_depth)
        return self._lower_merged(self.prefix_depth)

    def _region_statements(self) -> List[llir.Stmt]:
        return [
            llir.Comment("Initialize workspaces"),
            self._workspace_init_statement(),
            *self._segment_base_statements(),
            *self._producer_statements(),
            *self._drain_statements(),
        ]

    def _loop_children(self, position: int) -> List[llir.Stmt]:
        if position + 1 > self.prefix_depth:
            return _TargetLowering._loop_children(self, position)
        if position + 1 == self.prefix_depth:
            children: List[llir.Stmt] = list(self._region_statements())
        else:
            child = self.loops[position + 1]
            children = (
                [llir.BlankLine(), self._lower_dense(position + 1)]
                if child.kind is _DENSE
                else list(self._lower_sparse(position + 1))
            )
        if self._owns_stored_prefix_assembly(position):
            # A stored innermost dense-prefix loop owns the catch-up and close
            # ``_lower_dense`` owns when that loop is dense.  They belong here,
            # inside the stream loop's body and around its children, because
            # ``_lower_sparse`` resolves this loop's coordinate first and the
            # catch-up bound reads it.
            return [
                *_stored_prefix_open_statements(self, position),
                *children,
                # The shipped lowering leaves one blank line after a drained
                # region and another before the close, as the compressed-level
                # close below also spells; a nested loop leaves only the one
                # ``_stored_prefix_close_statements`` carries.
                *([llir.BlankLine()] if position + 1 == self.prefix_depth else []),
                *_stored_prefix_close_statements(self, position),
            ]
        if position + 1 == self.prefix_depth and (
            self._dense_loop_owns_result_assembly(position, self.loops[position])
        ):
            # The dense twin of the blank line above: ``_lower_dense`` spells
            # the close with one blank line before it, and the drained region
            # leaves its own.
            return [*children, llir.BlankLine()]
        closes = self._level_close_statements(position)
        if not closes:
            if self._coordinate_result and position + 1 == self.prefix_depth:
                # No level to close below a coordinate level; the shipped
                # lowering still leaves its blank line after a drained region.
                return [*children, llir.BlankLine()]
            return children
        return [
            *children,
            llir.BlankLine(),
            llir.BlankLine(),
            llir.Comment("Assembly compressed _level indices"),
            *closes,
        ]

    def _owns_stored_prefix_assembly(self, position: int) -> bool:
        """Whether a STORED loop here completes the first compressed level's cell.

        The dense twin of this predicate is ``_dense_loop_owns_result_assembly``:
        only the innermost dense-prefix loop completes a flattened prefix cell,
        so only it closes the first compressed level, whether it is driven by a
        dense domain or by one stored stream.
        """

        return (
            position == self._dense_prefix - 1
            and self._dense_prefix < len(self.result_decl.levels)
            and self.loops[position].kind is _SPARSE
        )

    def _level_close_statements(self, position: int) -> List[llir.Stmt]:
        """Close result level ``position``'s child after that loop's body.

        A compressed level materializes its coordinate exactly when its child
        gained entries, and then closes the child's position array at its own
        coordinate count.  A dense level owns no close here: ``_lower_dense``
        already emits the flattened catch-up and close for the innermost
        dense parent, which is the only dense loop that completes a cell.
        """

        if self.result_decl.levels[position].kind is not LevelKind.COMPRESSED:
            return []
        if self._coordinate_result:
            # Every drained entry stored this level's coordinate itself.
            return []
        return self._parent_append_statements(position)

    def _dense_loop_owns_result_assembly(self, position: int, loop: _Loop) -> bool:
        """Only the innermost dense prefix loop closes the first compressed level."""

        return (
            loop.kind is _DENSE
            and position == self._dense_prefix - 1
            and self._dense_prefix < len(self.result_decl.levels)
        )

    def _dense_assembly_close_level(self, position: int) -> int:
        return self._dense_prefix

    def _parent_append_statements(self, level: int) -> List[llir.Stmt]:
        result_name = self.result_decl.name
        coord_name = self._loop_var_name(self.loops[level])
        return [
            llir.IfThenElse(
                cond=llir.BinOp(
                    op="<",
                    left=llir.FunctionCall(
                        name=f"{result_name}{level + 1}_pos.back", args=[]
                    ),
                    right=llir.Var(
                        name=f"p{result_name}{level + 1}",
                        type=llir.DataType.INT64,
                    ),
                ),
                then_body=[
                    llir.FunctionCallStmt(
                        name=f"{result_name}{level}_crd.push_back",
                        args=[llir.Var(name=coord_name, type=llir.DataType.INT64)],
                        result_storage=self._result_storage(
                            (RESULT_CRD, level, STORAGE_WRITE)
                        ),
                    ),
                    llir.Increment(
                        var=llir.Var(
                            name=f"p{result_name}{level}",
                            type=llir.DataType.INT64,
                        )
                    ),
                ],
                result_storage=self._result_storage(
                    (RESULT_POS, level + 1, STORAGE_READ)
                ),
            ),
            llir.FunctionCallStmt(
                name="scorch_vector_set",
                args=[
                    llir.Var(
                        name=f"{result_name}{level + 1}_pos",
                        type=llir.DataType.NO_TYPE,
                    ),
                    llir.FunctionCall(name=f"{result_name}{level}_crd.size", args=[]),
                    llir.FunctionCall(
                        name=f"{result_name}{level + 1}_crd.size", args=[]
                    ),
                ],
                result_storage=self._result_storage(
                    (RESULT_POS, level + 1, STORAGE_WRITE),
                    (RESULT_CRD, level, STORAGE_READ),
                    (RESULT_CRD, level + 1, STORAGE_READ),
                ),
                local_callable=False,
            ),
        ]

    def _assembly_catch_up_bound(self, loop: _Loop) -> llir.Expr:
        prefix = self._dense_prefix
        if prefix <= 1:
            return _TargetLowering._assembly_catch_up_bound(self, loop)
        flattened: llir.Expr = llir.Var(
            name=self._loop_var_name(self.loops[0]),
            type=llir.DataType.INT,
        )
        for position in range(1, prefix):
            inner = self.loops[position]
            flattened = llir.Add(
                left=llir.Mul(
                    left=flattened,
                    right=self._loop_bound_var(inner),
                ),
                right=llir.Var(
                    name=self._loop_var_name(inner),
                    type=llir.DataType.INT,
                ),
            )
        return flattened

    def _assembly_result_pos_set(self, level: Optional[int] = None) -> llir.Stmt:
        result_name = self.result_decl.name
        if level is None:
            level = len(self.result_decl.levels) - 1
        return llir.FunctionCallStmt(
            name="scorch_vector_set",
            args=[
                llir.Var(name=f"{result_name}{level}_pos", type=llir.DataType.NO_TYPE),
                llir.Add(
                    llir.Var(
                        name=f"{result_name}{level}_pos_index",
                        type=llir.DataType.INT64,
                    ),
                    llir.Literal(value=1, data_type=llir.DataType.INT32),
                ),
                llir.FunctionCall(name=f"{result_name}{level}_crd.size", args=[]),
            ],
            result_storage=self._result_storage(
                (RESULT_POS, level, STORAGE_WRITE),
                (RESULT_CRD, level, STORAGE_READ),
            ),
            local_callable=False,
        )

    def complete_sparse_workspace(self, function: llir.Function) -> llir.Function:
        """Return after the pipeline-owned immutable effect check.

        The completion reference must be captured before the managed passes:
        rebuilding it here would re-enter the target after its one authorized
        emission and could also share mutable state with a hostile first pass.
        ``_lower_loopir_to_llir_owned`` therefore owns the reference and the
        comparison immediately around the pass-manager call.
        """

        return function

    def raw_loop_statements(self) -> List[llir.Stmt]:
        statements = self._serial_loop_statements()
        chunked = self.parallel_chunk_context()
        if chunked is None:
            return statements
        # The gate is emitted HERE, upstream of the completion checkpoint,
        # rather than as a managed pass.  ``_OrderedKeyExpectedBody`` mirrors
        # this family's body from exactly these statements and models one
        # transformation -- the dynamic-vector rewrite -- so emitting the
        # branch in the target keeps the whole emitted body verified with no
        # new modelling, and leaves the frozen production pass order alone.
        gated = build_parallel_chunk_assembly(statements, chunked)
        if gated is not None:
            return [llir.BlankLine(), *gated]
        if self.program.assembly is not None:
            # A REQUESTED chunked strategy whose gate cannot be built fails
            # closed, as a request this program cannot express does
            # (:meth:`parallel_chunk_context`): the serial kernel returned in
            # its place would be unobservable to the caller.  An unrequested one
            # keeps the serial body, which is what it emitted before.
            _fail(
                UNSUPPORTED_ASSEMBLY_STRATEGY,
                "single_pass_chunk_parallel opens its parallel arm on an "
                "estimate of the stored entries under the outermost loop, read "
                "from the first position array in that loop's body; this "
                "program's body has no position array indexed by the outermost "
                "loop's bound, so the estimate cannot be derived",
            )
        return statements

    def _serial_loop_statements(self) -> List[llir.Stmt]:
        """The single-pass serial loop nest: what every strategy starts from."""

        _TargetLowering._require_value_expression_unchanged(self)
        _TargetLowering._require_program_graph_unchanged(self)
        if self.prefix_depth == 0:
            statements = list(self._region_statements())
        else:
            first = self.loops[0]
            statements = (
                [llir.BlankLine(), self._lower_dense(0)]
                if first.kind is _DENSE
                else list(self._lower_sparse(0))
            )
        if self._coordinate_result:
            # No root segment: a coordinate level has no position array.
            pass
        elif self.result_decl.levels[0].kind is LevelKind.COMPRESSED:
            # One root segment: close level 0 once, after the whole nest.  A
            # dense first level instead had every flattened cell closed by
            # its own innermost dense parent, so it needs nothing here.
            statements.append(llir.BlankLine())
            statements.append(llir.Comment("Assembly compressed _level indices"))
            statements.append(self._assembly_result_pos_set(0))
        elif _needs_stored_prefix_final_catch_up(self, self._dense_prefix):
            # A stored prefix stops at its last stored coordinate instead of at
            # the prefix's extent, so the cells past it are still open.
            statements.extend(_stored_prefix_final_statements(self, self._dense_prefix))
        return statements


class _ParallelSparseWorkspaceLowering(_TargetLowering):
    """Dedicated target lowering for the dense-row parallel workspace family.

    Admits exactly the verified shape ``apply_sparse_workspace`` produces
    for the dense-row CSR SpGEMM family — one outer dense row loop over a
    :class:`SparseWorkspaceRegion` whose producer descends through one
    dense-parented sparse operand loop into a second dense-parented sparse
    operand loop ending in a merging ADD insertion, and whose consumer is
    the one ordered drain appending each merged entry to the identity-
    ordered dense-row CSR result.  Anything else fails closed with
    ``unsupported_program_shape``.

    The raw emission is the exact serial per-row assembly the legacy
    pipeline hands to the shared production compressed-``Where``/OpenMP
    pass, and this lowering supplies that same pass configuration to the
    managed pipeline.  The pass owns the target's runtime composition —
    the per-thread ``linked_list_workspace_1d`` pool sized by the derived
    thread count, the borrowed per-worker ``make_view()`` lifetimes, the
    two-phase count/fill parallel regions with the derived SpGEMM
    work-estimate/chunk policy, exact result-array output allocation, and
    honest final assembly — so the generated C++ is byte-identical to the
    legacy pipeline's output for both automatic policy arms.  All runtime
    spellings live in the target layer; the semantic program carries only
    the format-neutral region.
    """

    def __init__(
        self,
        program: LoopProgram,
        input_shapes: Mapping[SymbolId, Tuple[int, ...]],
        result_shape: Tuple[int, ...],
    ) -> None:
        self.program = program
        self._input_symbols, seal_token = self._snapshot_program_inputs(program)
        self.decls = {decl.symbol: decl for decl in program.tensors}
        if len(program.outputs) != 1:
            _fail(
                "unsupported_program_shape",
                "this target lowering supports exactly one output tensor",
            )
        self.result_symbol = program.outputs[0]
        self.result_decl = self.decls[self.result_symbol]
        self.result_is_dense = False
        self.sparse_program = True
        self.dimension_names = {}
        self._access_ids = {}
        # Fields the shared driver surface and inherited helpers read: the
        # family carries no dense-workspace region, panel, staging region,
        # heap tile, split loops, or parallel selection.
        self.loops: List[_Loop] = []
        self.region = None
        self.panel = None
        self.relayout = None
        self.result_tile = None
        self.result_tile_depth = -1
        self._tiled_leaf = None
        self._tiled_view = None
        self.relayout_depth = -1
        if program.parallel is not None:
            _fail(
                "unsupported_program_shape",
                "the parallel sparse-workspace family derives its policy in "
                "target lowering and owns no program-level selection",
            )
        self.parallel = None
        self._validate_display_names()
        for name, purpose in (
            ("coo_workspace_1d", "the serial sparse-workspace runtime type"),
            ("linked_list_workspace_1d", "the pooled sparse-workspace runtime type"),
            ("omp_get_thread_num", "the OpenMP worker identity call"),
            ("SCORCH_GRAIN_CODEGEN_SPGEMM", "the SpGEMM work-grain policy token"),
        ):
            # scorch_nthreads/scorch_chunk are globally target-reserved
            # already; the names above are family-specific runtime spellings.
            self._reserve_generated_name(name, purpose)
        self.shapes = self._validate_shapes(input_shapes, result_shape)
        self._validate_family_shape()
        self._reserve_family_names()
        self._seal_target_state(seal_token)

    # -- family-shape validation ----------------------------------------------

    def _validate_family_shape(self) -> None:
        def require(condition: bool, what: str) -> None:
            if not condition:
                _fail(
                    "unsupported_program_shape",
                    f"the parallel sparse-workspace target requires {what}",
                )

        def dense_row_csr(decl: TensorDecl) -> bool:
            return (
                len(decl.levels) == 2
                and tuple(level.kind for level in decl.levels)
                == (LevelKind.DENSE, LevelKind.COMPRESSED)
                and tuple(level.mode for level in decl.levels) == (0, 1)
            )

        program = self.program
        body = program.body
        require(
            type(body) is Block and len(body.statements) == 1,
            "a single-statement program body",
        )
        outer = body.statements[0]
        require(type(outer) is DenseFor, "an outer dense row loop")
        outer = cast(DenseFor, outer)
        inner = outer.body
        require(
            type(inner) is Block
            and len(inner.statements) == 1
            and type(inner.statements[0]) is SparseWorkspaceRegion,
            "the sparse workspace region as the row loop's whole body",
        )
        region = cast(SparseWorkspaceRegion, inner.statements[0])
        workspace_decl = region.workspace
        require(
            type(workspace_decl) is SparseWorkspaceDecl,
            "an exact sparse workspace declaration",
        )
        producer = region.producer
        require(
            type(producer) is Block
            and len(producer.statements) == 1
            and type(producer.statements[0]) is SparseFor,
            "a producer opening with one dense-parented sparse operand loop",
        )
        reduction = cast(SparseFor, producer.statements[0])
        reduction_cursor = reduction.cursor

        def dense_parented(cursor: SparseCursorDecl, index: IndexId) -> bool:
            parent = cursor.parent
            return (
                cursor.level == 1
                and type(parent) is DensePosition
                and cast(DensePosition, parent).tensor == cursor.tensor
                and cast(DensePosition, parent).level == 0
                and type(cast(DensePosition, parent).parent) is RootPosition
                and type(cast(DensePosition, parent).coord) is IndexValue
                and cast(IndexValue, cast(DensePosition, parent).coord).index == index
            )

        require(
            dense_parented(reduction_cursor, outer.index),
            "a reduction cursor descending the first operand's dense row " "position",
        )
        reduction_body = reduction.body
        require(
            type(reduction_body) is Block
            and len(reduction_body.statements) == 1
            and type(reduction_body.statements[0]) is SparseFor,
            "a child sparse loop as the reduction loop's whole body",
        )
        child = cast(SparseFor, reduction_body.statements[0])
        child_cursor = child.cursor
        require(
            child_cursor.tensor != reduction_cursor.tensor
            and dense_parented(child_cursor, reduction.coord_index),
            "a child cursor descending the second operand's dense reduction "
            "position",
        )
        child_body = child.body
        require(
            type(child_body) is Block
            and len(child_body.statements) == 1
            and type(child_body.statements[0]) is SparseWorkspaceInsert,
            "the merging insertion as the child loop's whole body",
        )
        insert = cast(SparseWorkspaceInsert, child_body.statements[0])
        require(
            insert.workspace == workspace_decl.workspace
            and insert.op is ReduceOp.ADD
            and len(insert.coords) == 1
            and type(insert.coords[0]) is IndexValue
            and cast(IndexValue, insert.coords[0]).index == child.coord_index,
            "an ADD insertion at the child loop coordinate",
        )
        consumer = region.consumer
        require(
            type(consumer) is Block
            and len(consumer.statements) == 1
            and type(consumer.statements[0]) is SparseWorkspaceDrainFor,
            "the one ordered drain as the whole consumer",
        )
        drain = cast(SparseWorkspaceDrainFor, consumer.statements[0])
        require(
            drain.workspace == workspace_decl.workspace,
            "a drain of the region's own workspace",
        )
        drain_body = drain.body
        require(
            type(drain_body) is Block
            and len(drain_body.statements) == 1
            and type(drain_body.statements[0]) is AppendEntry,
            "the ordered append as the drain loop's whole body",
        )
        append = cast(AppendEntry, drain_body.statements[0])
        require(
            append.tensor == self.result_symbol
            and len(append.coords) == 2
            and all(type(coord) is IndexValue for coord in append.coords)
            and cast(IndexValue, append.coords[0]).index == outer.index
            and len(drain.indices) == 1
            and cast(IndexValue, append.coords[1]).index == drain.indices[0]
            and type(append.value) is SparseWorkspaceValue
            and cast(SparseWorkspaceValue, append.value).workspace
            == workspace_decl.workspace,
            "an append of the drained value at the row and drain coordinates",
        )

        reduction_decl = self.decls[reduction_cursor.tensor]
        child_decl = self.decls[child_cursor.tensor]
        require(
            len(program.inputs) == 2
            and set(program.inputs) == {reduction_cursor.tensor, child_cursor.tensor}
            and dense_row_csr(reduction_decl)
            and dense_row_csr(child_decl)
            and dense_row_csr(self.result_decl),
            "exactly two identity-ordered dense-row CSR inputs and result",
        )
        require(
            reduction_decl.dtype is child_decl.dtype
            and reduction_decl.dtype is self.result_decl.dtype
            and workspace_decl.dtype is self.result_decl.dtype
            and self.result_decl.dtype in _SCALAR_TO_TORCH,
            "one shared supported scalar type",
        )
        require(
            self._level_dimension(reduction_cursor.tensor, 0)
            == self.result_decl.dimensions[0]
            and self._level_dimension(reduction_cursor.tensor, 1)
            == self._level_dimension(child_cursor.tensor, 0)
            and self._level_dimension(child_cursor.tensor, 1)
            == self.result_decl.dimensions[1]
            and outer.dimension == self.result_decl.dimensions[0]
            and len(workspace_decl.key_dimensions) == 1
            and workspace_decl.key_dimensions[0] == self.result_decl.dimensions[1],
            "row, reduction, and drain dimensions in matmul agreement",
        )
        row_dimension = self.result_decl.dimensions[0]
        reduction_dimension = self._level_dimension(reduction_cursor.tensor, 1)
        drain_dimension = workspace_decl.key_dimensions[0]
        require(
            len({row_dimension, reduction_dimension, drain_dimension}) == 3,
            "three distinct loop dimensions",
        )

        self.outer_loop = outer
        self.sparse_region = region
        self.workspace_decl = workspace_decl
        self.reduction_loop = reduction
        self.child_loop = child
        self.sparse_insert = insert
        self.sparse_drain = drain
        self.sparse_append = append
        self.row_name = self.dimension_names[row_dimension]
        self.reduction_name = self.dimension_names[reduction_dimension]
        self.drain_name = self.dimension_names[drain_dimension]
        # The value-typed cursors admissible in the insertion value, and
        # the level drivers backing the shared input access metadata.
        self._value_cursors = {
            reduction_cursor.cursor: reduction_cursor,
            child_cursor.cursor: child_cursor,
        }
        self.level_drivers = {
            reduction_cursor.tensor: {
                0: outer.index,
                1: reduction.coord_index,
            },
            child_cursor.tensor: {
                0: reduction.coord_index,
                1: child.coord_index,
            },
        }
        self._validate_insert_value(insert.value)

    def _validate_insert_value(self, expr: Expr) -> None:
        if type(expr) is CursorValue:
            cursor_value = cast(CursorValue, expr)
            if cursor_value.cursor not in self._value_cursors:
                _fail(
                    "unsupported_program_shape",
                    "the insertion value may read only the reduction cursor "
                    "and the child cursor",
                )
            return
        if type(expr) is BinaryExpr:
            binary = cast(BinaryExpr, expr)
            if binary.op not in (BinaryOp.ADD, BinaryOp.MUL):
                _fail(
                    "unsupported_program_shape",
                    "the insertion value supports ADD and MUL only",
                )
            self._validate_insert_value(binary.lhs)
            self._validate_insert_value(binary.rhs)
            return
        _fail(
            "unsupported_program_shape",
            f"unsupported insertion value expression {type(expr).__name__}",
        )

    def _reserve_family_names(self) -> None:
        workspace_name = self.workspace_decl.name
        if not _safe_cpp_display_identifier(workspace_name):
            _fail(
                "invalid_display_name",
                f"workspace name {workspace_name!r} is not a safe ASCII C++ "
                "identifier",
            )
        owner = f"workspace {workspace_name!r}"
        result_name = self.result_decl.name
        for name in (
            workspace_name,
            f"{workspace_name}_value",
            f"{workspace_name}_pool",
            f"{workspace_name}_thread_count",
        ):
            self._reserve_generated_name(name, owner)
        self._reserve_generated_name("it", "the workspace drain iterator")
        two_phase_owner = "the two-phase count/fill assembly"
        for name in (
            "_worker",
            "_cnt1",
            "_count1",
            "_offset1",
            "_total1",
            "_i",
            "_base1",
            "_pos1",
        ):
            self._reserve_generated_name(name, two_phase_owner)
        for name in (
            f"{result_name}1_pos_data",
            f"{result_name}1_crd_data",
            f"{result_name}_values_data",
        ):
            self._reserve_generated_name(name, two_phase_owner)

    # -- emission ---------------------------------------------------------------

    def supported_assemblies(self) -> Tuple[str, ...]:
        """Two-phase parallel only, and that was measured rather than assumed.

        The obvious claim -- that every family can also emit the single-pass
        serial builder, since that is what it emits before the shared pass takes
        ownership -- is FALSE for this family.  Requesting ``single_pass_serial``
        or ``two_pass_serial`` here fails ``sparse_workspace_completion_lost``:
        this family's own completion validator
        (:meth:`complete_sparse_workspace`) requires the assembled function to
        carry the two-phase parallel shape, so its body is not a standalone
        serial builder that the pass happens to replace.

        ``two_pass_serial`` is rejected by the same validator for the same reason
        -- measured, not assumed: eliding the two regions changes the assembled
        shape and ``complete_sparse_workspace`` refuses it
        ("the assembled function must exactly match ...").

        Listing only what is emittable makes the refusal honest -- a caller gets
        ``unsupported_assembly_host``, naming the host, instead of an internal
        completion failure.  Widening it means teaching that validator the other
        shapes, which is a separate change with its own correctness obligation.
        """

        return ("two_pass_parallel",)

    # -- accumulation structure -----------------------------------------------

    def supported_accumulators(self) -> Tuple[str, ...]:
        """Only the chained structure, because the completion mirror requires it.

        :meth:`complete_sparse_workspace` reconstructs the expected assembled
        function from this family's own facts, and the reconstruction hard-codes
        the per-worker pool, the ``make_view()`` borrow and ``insert_unchecked``.
        Keeping the coordinate list would therefore fail
        ``sparse_workspace_completion_lost`` -- an internal completion failure
        rather than an answer to the caller's question.  Listing only what is
        emittable makes the refusal name the host instead, exactly as this
        family's assembly list does; widening it means teaching that validator
        the other shape, which is a separate change with its own correctness
        obligation.
        """

        return (CHAINED_ACCUMULATOR_STRUCTURE,)

    def compressed_where_pass_spec(
        self, compile_options: CompileOptions
    ) -> Optional[CompressedWhereOpenMPPassSpec]:
        """The shared production two-phase configuration for this family."""

        return self._two_phase_spec(compile_options, self.workspace_decl)

    def _sparse_value(self, expr: Expr) -> llir.Expr:
        """Lower the insertion value: every admitted cursor is aligned."""

        if type(expr) is CursorValue:
            cursor = self._value_cursors[cast(CursorValue, expr).cursor]
            decl = self.decls[cursor.tensor]
            torch_dtype = _SCALAR_TO_TORCH[decl.dtype]
            return llir.ArrayAccess(
                array=llir.Var(
                    name=f"{decl.name}_val",
                    type=_value_pointer_type(torch_dtype),
                ),
                index=llir.Var(
                    name=self._cursor_position_name(cursor),
                    type=llir.DataType.INT,
                ),
                tensor_access=self._input_metadata(cursor.tensor),
            )
        binary = cast(BinaryExpr, expr)
        return llir.BinOp(
            op=_BINARY_TO_CXX[binary.op],
            left=self._sparse_value(binary.lhs),
            right=self._sparse_value(binary.rhs),
        )

    def _append_metadata(self) -> llir.TensorAccessMetadata:
        return _detach_tensor_access_metadata(
            llir.TensorAccessMetadata(
                access_id=self._access_id(self.result_symbol),
                tensor_id=self.result_symbol,
                index_ids=(
                    self.outer_loop.index,
                    self.sparse_drain.indices[0],
                ),
                role=llir.TensorAccessRole.RESULT_WRITE,
            ),
        )

    def _dense_position_resolve(
        self,
        cursor: SparseCursorDecl,
        coordinate_name: str,
    ) -> List[llir.Stmt]:
        """``pX0 = <coordinate>;`` for one dense-parented operand cursor."""

        parent_name = f"p{self.decls[cursor.tensor].name}0"
        return [
            llir.Comment("Resolve dense coordinates"),
            llir.VarInit(
                var=llir.Var(name=parent_name, type=llir.DataType.INT),
                value=llir.Var(name=coordinate_name, type=llir.DataType.INT),
            ),
        ]

    def _sparse_segment_open(self, cursor: SparseCursorDecl) -> List[llir.Stmt]:
        """``Initialize iterators`` + segment-end bound for one child level."""

        position_name = self._cursor_position_name(cursor)
        parent_var = llir.Var(
            name=f"p{self.decls[cursor.tensor].name}0",
            type=llir.DataType.INT,
        )
        return [
            llir.Comment("Initialize iterators"),
            llir.VarInit(
                var=llir.Var(name=f"{position_name}_end", type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_pos_array(cursor),
                    index=llir.Add(
                        left=parent_var,
                        right=llir.Literal(1, llir.DataType.INT),
                    ),
                ),
            ),
            llir.BlankLine(),
        ]

    def _sparse_operand_loop(
        self,
        cursor: SparseCursorDecl,
        coordinate_name: str,
        body_tail: List[llir.Stmt],
    ) -> llir.ForLoop:
        """One dense-parented sparse operand loop resolving its coordinate."""

        position_name = self._cursor_position_name(cursor)
        position_var = llir.Var(name=position_name, type=llir.DataType.INT)
        body: List[llir.Stmt] = [
            llir.Comment("Resolve coordinates"),
            llir.VarInit(
                var=llir.Var(name=coordinate_name, type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_crd_array(cursor),
                    index=llir.Var(name=position_name, type=llir.DataType.INT),
                ),
            ),
            llir.BlankLine(),
            *body_tail,
        ]
        for_loop = llir.ForLoop(
            init=llir.VarInit(
                var=llir.Var(name=position_name, type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_pos_array(cursor),
                    index=llir.Var(
                        name=f"p{self.decls[cursor.tensor].name}0",
                        type=llir.DataType.INT,
                    ),
                ),
            ),
            cond=llir.BinOp(
                op="<",
                left=position_var,
                right=llir.Var(name=f"{position_name}_end", type=llir.DataType.INT),
            ),
            update=llir.Increment(
                var=llir.Var(name=position_name, type=llir.DataType.INT)
            ),
            body=body,
        )
        for_loop.scorch_index_var = coordinate_name
        return for_loop

    def _producer_statements(self, *, unchecked: bool = False) -> List[llir.Stmt]:
        """The workspace producer: reduction descent into the insertion.

        The serial emission inserts through the checked spelling; the
        completed two-phase reference reconstructs the pass-owned
        ``insert_unchecked`` rewrite of the same statement.
        """

        insert_name = (
            f"{self.workspace_decl.name}.insert_unchecked"
            if unchecked
            else f"{self.workspace_decl.name}.insert"
        )
        insert_statement = llir.FunctionCallStmt(
            name=insert_name,
            args=[
                llir.Array(
                    values=[
                        llir.Var(
                            name=self.drain_name,
                            type=llir.DataType.INT64,
                        )
                    ],
                    data_type=llir.DataType.INT64,
                ),
                self._sparse_value(self.sparse_insert.value),
            ],
        )
        child_cursor = self.child_loop.cursor
        child_tail: List[llir.Stmt] = [
            *self._dense_position_resolve(child_cursor, self.reduction_name),
            *self._sparse_segment_open(child_cursor),
            self._sparse_operand_loop(
                child_cursor,
                self.drain_name,
                [insert_statement],
            ),
        ]
        reduction_cursor = self.reduction_loop.cursor
        return [
            *self._sparse_segment_open(reduction_cursor),
            self._sparse_operand_loop(
                reduction_cursor,
                self.reduction_name,
                child_tail,
            ),
        ]

    def _workspace_init_statement(self) -> llir.VarInit:
        workspace = self.workspace_decl
        torch_dtype = _SCALAR_TO_TORCH[workspace.dtype]
        element_type = dtype_to_c_datatype(torch_dtype)
        return llir.VarInit(
            var=llir.Var(name=workspace.name, type=llir.DataType.AUTO),
            value=llir.FunctionCall(
                name=f"coo_workspace_1d<{element_type.value}, 1>",
                args=[llir.Literal(value=1024, data_type=llir.DataType.INT)],
            ),
        )

    def _drain_statements(self) -> List[llir.Stmt]:
        """``sort()`` plus the range-for drain writing indexed appends."""

        workspace_name = self.workspace_decl.name
        result_name = self.result_decl.name
        iterator_var = llir.Var(name="it", type=llir.DataType.CONST_AUTO_REF)
        workspace_value_name = f"{workspace_name}_value"
        counter_name = f"p{result_name}1"
        drain_loop = llir.ForLoopAuto(
            var=iterator_var,
            array=llir.Var(name=workspace_name, type=llir.DataType.AUTO),
            body=[
                llir.VarInit(
                    var=llir.Var(name=self.drain_name, type=llir.DataType.INT64),
                    value=llir.MemberAccess(base=iterator_var, member="first"),
                ),
                llir.VarInit(
                    var=llir.Var(
                        name=workspace_value_name,
                        type=dtype_to_c_datatype(
                            _SCALAR_TO_TORCH[self.workspace_decl.dtype]
                        ),
                    ),
                    value=llir.MemberAccess(base=iterator_var, member="second"),
                ),
                llir.BlankLine(),
                llir.Assign(
                    var=llir.ArrayAccess(
                        array=llir.Var(
                            name=f"{result_name}_values",
                            type=llir.DataType.NO_TYPE,
                        ),
                        index=llir.Var(name=counter_name, type=llir.DataType.INT64),
                        tensor_access=self._append_metadata(),
                    ),
                    value=llir.Var(
                        name=workspace_value_name,
                        type=llir.DataType.NO_TYPE,
                    ),
                    result_storage=self._result_storage(
                        (RESULT_VALUES, None, STORAGE_WRITE)
                    ),
                ),
                llir.Assign(
                    var=llir.ArrayAccess(
                        array=llir.Var(
                            name=f"{result_name}1_crd",
                            type=llir.DataType.NO_TYPE,
                        ),
                        index=llir.Var(name=counter_name, type=llir.DataType.INT64),
                    ),
                    value=llir.Var(name=self.drain_name, type=llir.DataType.NO_TYPE),
                    result_storage=self._result_storage((RESULT_CRD, 1, STORAGE_WRITE)),
                ),
                llir.Increment(
                    var=llir.Var(name=counter_name, type=llir.DataType.NO_TYPE)
                ),
            ],
        )
        return [
            llir.BlankLine(),
            llir.Comment("Lower consumer CIN"),
            llir.FunctionCallStmt(name=f"{workspace_name}.sort", args=[]),
            drain_loop,
        ]

    def raw_loop_statements(self) -> List[llir.Stmt]:
        _TargetLowering._require_program_graph_unchanged(self)
        result_name = self.result_decl.name
        row_name = self.row_name
        pos_index = llir.Var(
            name=f"{result_name}1_pos_index",
            type=llir.DataType.INT,
        )
        catch_up = llir.ForLoop(
            init=None,
            cond=llir.BinOp(
                op="<",
                left=pos_index,
                right=llir.Var(name=row_name, type=llir.DataType.INT),
            ),
            update=llir.Increment(
                var=llir.Var(
                    name=f"{result_name}1_pos_index",
                    type=llir.DataType.INT,
                )
            ),
            body=[self._row_close_statement()],
        )
        row_body: List[llir.Stmt] = [
            llir.Comment("Assemble COMPRESSED level"),
            catch_up,
            *self._dense_position_resolve(self.reduction_loop.cursor, row_name),
            llir.Comment("Resolve index into dense level of values array"),
            llir.VarInit(
                var=llir.Var(name=f"p{result_name}0", type=llir.DataType.INT),
                value=llir.Var(name=row_name, type=llir.DataType.INT),
            ),
            llir.Comment("Initialize workspaces"),
            self._workspace_init_statement(),
            *self._producer_statements(),
            *self._drain_statements(),
            llir.BlankLine(),
            llir.BlankLine(),
            llir.Comment("Assembly compressed _level indices"),
            self._row_close_statement(),
        ]
        row_var = llir.Var(name=row_name, type=llir.DataType.INT64)
        row_loop = llir.ForLoop(
            init=llir.VarInit(var=row_var, value=llir.Literal(0)),
            cond=llir.BinOp(
                op="<",
                left=row_var,
                right=llir.Var(
                    name=f"{self.decls[self.reduction_loop.cursor.tensor].name}0_size",
                    type=llir.DataType.INT,
                ),
            ),
            update=llir.Increment(var=row_var),
            body=row_body,
        )
        row_loop.scorch_index_var = row_name
        return [llir.BlankLine(), row_loop]

    def _row_close_statement(self) -> llir.Assign:
        """``C1_pos[C1_pos_index + 1] = C1_crd.size()`` (legacy spelling)."""

        result_name = self.result_decl.name
        return llir.Assign(
            var=llir.ArrayAccess(
                array=llir.Var(
                    name=f"{result_name}1_pos",
                    type=llir.DataType.STD_VECTOR_C_INT,
                ),
                index=llir.Add(
                    llir.Var(
                        name=f"{result_name}1_pos_index",
                        type=llir.DataType.INT,
                    ),
                    llir.Literal(1, llir.DataType.INT32),
                ),
            ),
            value=llir.FunctionCall(
                name=f"{result_name}1_crd.size",
                args=[],
            ),
            result_storage=self._result_storage(
                (RESULT_POS, 1, STORAGE_WRITE),
                (RESULT_CRD, 1, STORAGE_READ),
            ),
        )

    # -- exact post-pass completion ---------------------------------------------

    def _policy_work_and_rows(self) -> Tuple[str, str, llir.Expr, llir.Var]:
        """The derived SpGEMM policy operands, in string and typed form.

        Both forms are constructed together from the same verified
        structural facts — the reduction operand's stored leaf count and
        the child operand's mean row fanout — so neither is recovered by
        parsing the other.
        """

        reduction_name = self.decls[self.reduction_loop.cursor.tensor].name
        child_name = self.decls[self.child_loop.cursor.tensor].name
        rows_text = f"{reduction_name}0_size"
        work_text = (
            f"(long){reduction_name}1_pos[{rows_text}] * "
            f"({child_name}0_size > 0 ? "
            f"{child_name}1_pos[{child_name}0_size] / {child_name}0_size + 1 : 1)"
        )
        rows_var = llir.Var(name=rows_text, type=llir.DataType.INT)

        def child_rows() -> llir.Var:
            return llir.Var(name=f"{child_name}0_size", type=llir.DataType.INT64)

        work_expr: llir.Expr = llir.Mul(
            llir.Cast(
                expr=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{reduction_name}1_pos",
                        type=llir.DataType.NO_TYPE,
                    ),
                    index=llir.Var(name=rows_text, type=llir.DataType.INT),
                ),
                data_type=llir.DataType.LONG,
            ),
            llir.Select(
                cond=llir.BinOp(
                    op=">",
                    left=child_rows(),
                    right=llir.Literal(0, llir.DataType.INT),
                ),
                when_true=llir.Add(
                    llir.BinOp(
                        op="/",
                        left=llir.ArrayAccess(
                            array=llir.Var(
                                name=f"{child_name}1_pos",
                                type=llir.DataType.NO_TYPE,
                            ),
                            index=child_rows(),
                        ),
                        right=child_rows(),
                    ),
                    llir.Literal(1, llir.DataType.INT),
                ),
                when_false=llir.Literal(1, llir.DataType.INT),
            ),
        )
        return work_text, rows_text, work_expr, rows_var

    def _completed_pool_statements(self) -> List[llir.Stmt]:
        """Pool sizing, reservation, and per-worker construction."""

        workspace_name = self.workspace_decl.name
        torch_dtype = _SCALAR_TO_TORCH[self.workspace_decl.dtype]
        pool_type = llir.DataType.linked_list_workspace_pool_type(
            dtype_to_c_datatype(torch_dtype).value
        )
        _, _, work_expr, rows_var = self._policy_work_and_rows()
        thread_count = llir.Var(
            name=f"{workspace_name}_thread_count",
            type=llir.DataType.INT,
        )
        worker = llir.Var(name="_worker", type=llir.DataType.INT)
        return [
            llir.VarInit(
                var=thread_count,
                value=llir.FunctionCall(
                    name="scorch_nthreads",
                    args=[
                        work_expr,
                        rows_var,
                        llir.Var(
                            name="SCORCH_GRAIN_CODEGEN_SPGEMM",
                            type=llir.DataType.NO_TYPE,
                        ),
                    ],
                    local_callable=False,
                ),
            ),
            llir.VarDecl(var=llir.Var(name=f"{workspace_name}_pool", type=pool_type)),
            llir.MemberCallStmt(
                base=llir.Var(name=f"{workspace_name}_pool", type=pool_type),
                member="reserve",
                args=(
                    llir.Cast(
                        expr=llir.Var(
                            name=f"{workspace_name}_thread_count",
                            type=llir.DataType.INT,
                        ),
                        data_type=llir.DataType.SIZE_T,
                    ),
                ),
            ),
            llir.ForLoop(
                init=llir.VarInit(
                    var=llir.Var(name="_worker", type=llir.DataType.INT),
                    value=llir.Literal(0, llir.DataType.INT),
                ),
                cond=llir.BinOp(
                    op="<",
                    left=worker,
                    right=llir.Var(
                        name=f"{workspace_name}_thread_count",
                        type=llir.DataType.INT,
                    ),
                ),
                update=llir.Increment(
                    var=llir.Var(name="_worker", type=llir.DataType.INT)
                ),
                body=[
                    llir.MemberCallStmt(
                        base=llir.Var(name=f"{workspace_name}_pool", type=pool_type),
                        member="emplace_back",
                        args=(
                            llir.ArrayAccess(
                                array=llir.Var(
                                    name="result_shape",
                                    type=llir.DataType.INT64_SPAN,
                                ),
                                index=llir.Literal(1, llir.DataType.INT64),
                            ),
                            llir.Literal(True, llir.DataType.BOOL),
                        ),
                    )
                ],
            ),
        ]

    def _completed_view_statement(self) -> llir.VarInit:
        """The borrowed per-worker workspace view opening each phase region."""

        workspace_name = self.workspace_decl.name
        torch_dtype = _SCALAR_TO_TORCH[self.workspace_decl.dtype]
        pool_type = llir.DataType.linked_list_workspace_pool_type(
            dtype_to_c_datatype(torch_dtype).value
        )
        return llir.VarInit(
            var=llir.Var(name=workspace_name, type=llir.DataType.AUTO),
            value=llir.MemberCall(
                base=llir.ArrayAccess(
                    array=llir.Var(name=f"{workspace_name}_pool", type=pool_type),
                    index=llir.Cast(
                        expr=llir.FunctionCall(
                            name="omp_get_thread_num", args=(), local_callable=False
                        ),
                        data_type=llir.DataType.SIZE_T,
                    ),
                ),
                member="make_view",
            ),
        )

    def _completed_phase_loop(self, body: List[llir.Stmt]) -> llir.ForLoop:
        """One completed parallel phase loop around one phase body."""

        work_text, rows_text, _, _ = self._policy_work_and_rows()
        grain = "SCORCH_GRAIN_CODEGEN_SPGEMM"
        row_var = llir.Var(name=self.row_name, type=llir.DataType.INT64)
        loop = llir.ForLoop(
            init=llir.VarInit(var=row_var, value=llir.Literal(0)),
            cond=llir.BinOp(
                op="<",
                left=llir.Var(name=self.row_name, type=llir.DataType.INT64),
                right=llir.Var(name=rows_text, type=llir.DataType.INT),
            ),
            update=llir.Increment(
                var=llir.Var(name=self.row_name, type=llir.DataType.INT64)
            ),
            body=body,
            omp_parallel_for=True,
            omp_schedule="dynamic, 64",
            pre_parallel_body=[self._completed_view_statement()],
            # Both phase regions index the pool by omp_get_thread_num(), so their team is
            # the pool's worker count; the two phases' policies are equal here
            # (compressed_where_openmp_pass._teams_within_pool).
            omp_num_threads=f"{self.workspace_decl.name}_thread_count",
            omp_chunk_expr=f"scorch_chunk({rows_text}, {work_text}, {grain})",
        )
        return loop

    def _completed_phase_shared_statements(self) -> List[llir.Stmt]:
        """The row statements both completed phases share."""

        result_name = self.result_decl.name
        return [
            llir.Comment("Assemble COMPRESSED level"),
            *self._dense_position_resolve(self.reduction_loop.cursor, self.row_name),
            llir.Comment("Resolve index into dense level of values array"),
            llir.VarInit(
                var=llir.Var(name=f"p{result_name}0", type=llir.DataType.INT),
                value=llir.Var(name=self.row_name, type=llir.DataType.INT),
            ),
            llir.Comment("Initialize workspaces"),
            *self._producer_statements(unchecked=True),
            llir.BlankLine(),
            llir.Comment("Lower consumer CIN"),
        ]

    def _completed_drain_bindings(self) -> List[llir.Stmt]:
        iterator_var = llir.Var(name="it", type=llir.DataType.CONST_AUTO_REF)
        return [
            llir.VarInit(
                var=llir.Var(name=self.drain_name, type=llir.DataType.INT64),
                value=llir.MemberAccess(base=iterator_var, member="first"),
            ),
            llir.VarInit(
                var=llir.Var(
                    name=f"{self.workspace_decl.name}_value",
                    type=dtype_to_c_datatype(
                        _SCALAR_TO_TORCH[self.workspace_decl.dtype]
                    ),
                ),
                value=llir.MemberAccess(base=iterator_var, member="second"),
            ),
            llir.BlankLine(),
        ]

    def _completed_drain_loop(self, body_tail: List[llir.Stmt]) -> llir.ForLoopAuto:
        return llir.ForLoopAuto(
            var=llir.Var(name="it", type=llir.DataType.CONST_AUTO_REF),
            array=llir.Var(name=self.workspace_decl.name, type=llir.DataType.AUTO),
            body=[*self._completed_drain_bindings(), *body_tail],
        )

    def _completed_clear_statement(self) -> llir.MemberCallStmt:
        return llir.MemberCallStmt(
            base=llir.Var(name=self.workspace_decl.name, type=llir.DataType.NO_TYPE),
            member="clear",
        )

    def _completed_count_loop(self) -> llir.ForLoop:
        counter = llir.Var(name="_cnt1", type=llir.DataType.INT)
        body: List[llir.Stmt] = [
            llir.VarInit(var=counter, value=llir.Literal(0, llir.DataType.INT)),
            *self._completed_phase_shared_statements(),
            self._completed_drain_loop(
                [llir.Increment(var=llir.Var(name="_cnt1", type=llir.DataType.INT))]
            ),
            llir.BlankLine(),
            llir.BlankLine(),
            llir.Comment("Assembly compressed _level indices"),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name="_count1",
                        type=llir.DataType.STD_VECTOR_C_INT,
                    ),
                    index=llir.Var(name=self.row_name, type=llir.DataType.INT64),
                ),
                value=llir.Var(name="_cnt1", type=llir.DataType.INT),
            ),
            self._completed_clear_statement(),
        ]
        return self._completed_phase_loop(body)

    def _completed_fill_loop(self) -> llir.ForLoop:
        result_name = self.result_decl.name

        def offset_index() -> llir.Add:
            return llir.Add(
                llir.Var(name="_base1", type=llir.DataType.INT64),
                llir.Var(name="_pos1", type=llir.DataType.INT),
            )

        body: List[llir.Stmt] = [
            llir.VarInit(
                var=llir.Var(name="_base1", type=llir.DataType.INT64),
                value=llir.ArrayAccess(
                    array=llir.Var(
                        name="_offset1",
                        type=llir.DataType.STD_VECTOR_INT,
                    ),
                    index=llir.Var(name=self.row_name, type=llir.DataType.INT64),
                ),
            ),
            llir.VarInit(
                var=llir.Var(name="_pos1", type=llir.DataType.INT),
                value=llir.Literal(0, llir.DataType.INT),
            ),
            *self._completed_phase_shared_statements(),
            llir.FunctionCallStmt(name=f"{self.workspace_decl.name}.sort", args=[]),
            self._completed_drain_loop(
                [
                    llir.Assign(
                        var=llir.ArrayAccess(
                            array=llir.Var(
                                name=f"{result_name}_values_data",
                                type=_value_pointer_type(
                                    _SCALAR_TO_TORCH[self.result_decl.dtype]
                                ),
                            ),
                            index=offset_index(),
                        ),
                        value=llir.Var(
                            name=f"{self.workspace_decl.name}_value",
                            type=llir.DataType.NO_TYPE,
                        ),
                    ),
                    llir.Assign(
                        var=llir.ArrayAccess(
                            array=llir.Var(
                                name=f"{result_name}1_crd_data",
                                type=llir.DataType.PTR_INT,
                            ),
                            index=offset_index(),
                        ),
                        value=llir.Var(
                            name=self.drain_name,
                            type=llir.DataType.NO_TYPE,
                        ),
                    ),
                    llir.Increment(var=llir.Var(name="_pos1", type=llir.DataType.INT)),
                ]
            ),
            llir.BlankLine(),
            llir.BlankLine(),
            llir.Comment("Assembly compressed _level indices"),
            self._completed_clear_statement(),
        ]
        return self._completed_phase_loop(body)

    def _completed_interlude_statements(self) -> List[llir.Stmt]:
        """The serial prefix sum and exact result-array output allocation."""

        _, rows_text, _, _ = self._policy_work_and_rows()
        rows_int = llir.Var(name=rows_text, type=llir.DataType.INT)
        index = llir.Var(name="_i", type=llir.DataType.INT)
        assembler = self.result_assembler()
        offsets = llir.Var(name="_offset1", type=llir.DataType.STD_VECTOR_INT)
        total = llir.Var(name="_total1", type=llir.DataType.INT64)
        return [
            llir.DirectInit(
                var=offsets,
                args=[
                    llir.Add(
                        llir.Cast(expr=rows_int, data_type=llir.DataType.SIZE_T),
                        llir.Literal(1, llir.DataType.INT),
                    )
                ],
            ),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(name="_offset1", type=llir.DataType.STD_VECTOR_INT),
                    index=llir.Literal(0, llir.DataType.INT),
                ),
                value=llir.Literal(0, llir.DataType.INT),
            ),
            llir.ForLoop(
                init=llir.VarInit(
                    var=llir.Var(name="_i", type=llir.DataType.INT),
                    value=llir.Literal(0, llir.DataType.INT),
                ),
                cond=llir.BinOp(op="<", left=index, right=rows_int),
                update=llir.Increment(var=llir.Var(name="_i", type=llir.DataType.INT)),
                body=[
                    llir.Assign(
                        var=llir.ArrayAccess(
                            array=llir.Var(
                                name="_offset1",
                                type=llir.DataType.STD_VECTOR_INT,
                            ),
                            index=llir.Add(index, llir.Literal(1, llir.DataType.INT)),
                        ),
                        value=llir.Add(
                            llir.ArrayAccess(
                                array=llir.Var(
                                    name="_offset1",
                                    type=llir.DataType.STD_VECTOR_INT,
                                ),
                                index=index,
                            ),
                            llir.ArrayAccess(
                                array=llir.Var(
                                    name="_count1",
                                    type=llir.DataType.STD_VECTOR_C_INT,
                                ),
                                index=index,
                            ),
                        ),
                    )
                ],
            ),
            llir.VarInit(
                var=total,
                value=llir.ArrayAccess(
                    array=llir.Var(name="_offset1", type=llir.DataType.STD_VECTOR_INT),
                    index=rows_int,
                ),
            ),
            # The shared pass holds the total to the 32-bit position bound before
            # anything is allocated (compressed_where_openmp_pass._level_total_checks).
            level_total_check(total, 1, compressed_below=False),
            *assembler.emit_first_compressed_position_allocation(
                llir.Var(name=rows_text, type=llir.DataType.INT),
                llir.Var(name="_offset1", type=llir.DataType.STD_VECTOR_INT),
            ),
            *assembler.emit_compressed_coordinate_allocations(
                (llir.Var(name="_total1", type=llir.DataType.INT64),)
            ),
            *assembler.emit_compressed_value_allocation(
                llir.Var(name="_total1", type=llir.DataType.INT64)
            ),
        ]

    def complete_sparse_workspace(self, function: llir.Function) -> llir.Function:
        """Require the exact two-phase composition owned by the shared pass.

        The completed function is reconstructed from the verified program
        facts using only locally owned constructions and the frozen result
        ABI snapshot — never the managed pass being validated — so a
        missing, duplicated, moved, wrapped, aliased, malformed, or
        cyclically shared state anywhere in the assembled function fails
        closed with the family's stable completion code.
        """

        try:
            assembler = self.result_assembler()
            expected_kernel_abi = self.kernel_abi()
            expected_size_stmts = self.result_size_inits()
            if expected_size_stmts:
                expected_size_stmts = [
                    llir.Comment("Init result tensor level sizes"),
                    *expected_size_stmts,
                ]
            counter_var = llir.Var(name="_count1", type=llir.DataType.STD_VECTOR_C_INT)
            _, rows_text, _, _ = self._policy_work_and_rows()
            expected_body: List[llir.Stmt] = [
                *expected_kernel_abi.emit_entry_bindings(),
                *expected_size_stmts,
                *expected_kernel_abi.emit_input_prologue(),
                llir.BlankLine(),
                *self.tile_size_inits(),
                llir.BlankLine(),
                llir.BlankLine(),
                *self._completed_pool_statements(),
                llir.DirectInit(
                    var=counter_var,
                    args=[
                        llir.Cast(
                            expr=llir.Var(name=rows_text, type=llir.DataType.INT),
                            data_type=llir.DataType.SIZE_T,
                        ),
                        llir.Literal(0, llir.DataType.INT),
                    ],
                ),
                self._completed_count_loop(),
                *self._completed_interlude_statements(),
                self._completed_fill_loop(),
                *assembler.emit_storage_epilogue(),
            ]
            expected_function = expected_kernel_abi.assemble_function(expected_body)
        except (
            LLIRTraversalError,
            AttributeError,
            RecursionError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            _fail(_SPARSE_WORKSPACE_LOST, str(error))
        try:
            completion_matches = _exact_sparse_completion_matches(
                function, expected_function
            )
        except LoopIRTargetError:
            raise
        except Exception as error:
            _fail(_SPARSE_WORKSPACE_LOST, str(error))
        if not completion_matches:
            _fail(
                _SPARSE_WORKSPACE_LOST,
                "the assembled function must exactly match the completed "
                "two-phase parallel sparse-workspace target, including the "
                "derived pool policy, both phase regions, the exact "
                "allocation interlude, and honest final assembly",
            )
        return function


def _dense_domain_mixed_chain(program: LoopProgram) -> bool:
    """Whether the program is the dense-domain mixed dense-leaf chain.

    Routing is purely structural: a nest of single-statement dense loops
    over one :class:`AppendEntry` leaf assembling a compressed-parent/
    dense-suffix result.  Everything else stays on the general target
    lowering and keeps its existing fail-closed boundaries.
    """

    if len(program.outputs) != 1:
        return False
    result_decl = next(
        (decl for decl in program.tensors if decl.symbol == program.outputs[0]),
        None,
    )
    if (
        result_decl is None
        or len(result_decl.levels) < 2
        or result_decl.levels[0].kind is not LevelKind.COMPRESSED
        or any(level.kind is not LevelKind.DENSE for level in result_decl.levels[1:])
    ):
        return False
    body: Stmt = program.body
    depth = 0
    while type(body) is Block and len(body.statements) == 1:
        only = body.statements[0]
        if type(only) is DenseFor:
            body = only.body
            depth += 1
            continue
        return type(only) is AppendEntry and depth > 0
    return False


class _DenseDomainMixedLowering(_TargetLowering):
    """Dedicated target lowering for the B2 mixed dense-leaf family.

    Admits exactly the dense-domain assembly form ``lower_normalized_cin``
    produces for compressed-parent/dense-suffix results: an all-dense
    single-statement nest, one loop per result coordinate in identity
    storage order, appending one value per innermost iteration.  The
    parent coordinate materializes exactly when the dense suffix has
    nonzero extent, matching the canonical level-storage contract for
    zero-extent trailing dense levels; assembly appends the parent
    coordinate once per materialized row and closes the root position
    after the nest.

    The retained legacy comparand for this family produces malformed
    storage: it appends values but never appends their compressed-parent
    coordinates.  There is therefore deliberately no byte-parity gate:
    the family is proven against the production LoopIR oracle and the
    PyTorch dense reference, and the emission is correct-by-construction
    in the established target style (``push_back``/``emplace_back`` call
    statements, ``scorch_vector_set`` position closes).  The separately
    retained sparse-reduction comparand owns the memory-safety failure; it
    is not evidence for this dense-domain family.
    """

    def __init__(
        self,
        program: LoopProgram,
        input_shapes: Mapping[SymbolId, Tuple[int, ...]],
        result_shape: Tuple[int, ...],
    ) -> None:
        self.program = program
        self._input_symbols, seal_token = self._snapshot_program_inputs(program)
        self.decls = {decl.symbol: decl for decl in program.tensors}
        if len(program.outputs) != 1:
            _fail(
                "unsupported_program_shape",
                "this target lowering supports exactly one output tensor",
            )
        self.result_symbol = program.outputs[0]
        self.result_decl = self.decls[self.result_symbol]
        self.result_is_dense = False
        self.sparse_program = True
        self.dimension_names = {}
        self._access_ids = {}
        self.region = None
        self.panel = None
        self.relayout = None
        self.result_tile = None
        self.result_tile_depth = -1
        self._tiled_leaf = None
        self._tiled_view = None
        self.relayout_depth = -1
        if program.parallel is not None:
            _fail(
                "unsupported_program_shape",
                "the mixed dense-leaf family owns no parallel selection",
            )
        self.parallel = None
        self._validate_display_names()
        self.shapes = self._validate_shapes(input_shapes, result_shape)
        self.loops = self._collect_mixed_chain()
        self._validate_loop_variable_names()
        self.loop_positions = {
            loop.index: position for position, loop in enumerate(self.loops)
        }
        self.cursor_loops: Dict[CursorId, int] = {}
        self._bound_position_snapshot = MappingProxyType(
            self._validated_bound_position_bindings()
        )
        self._position_load_signatures = {}
        self.loads, self.cursor_values = self._collect_accesses()
        self._value_expression_snapshot = self._validated_value_expression_signature(
            self._access_value_expression()
        )
        self._target_owner_snapshot = self._validated_target_owner_signature()
        self.level_drivers = self._compute_level_drivers()
        self._validate_access_orders()
        self._seal_target_state(seal_token)

    def _collect_mixed_chain(self) -> List[_Loop]:
        def require(condition: bool, what: str) -> None:
            if not condition:
                _fail(
                    "unsupported_program_shape",
                    f"the mixed dense-leaf target requires {what}",
                )

        result_levels = self.result_decl.levels
        require(
            len(result_levels) >= 2
            and result_levels[0].kind is LevelKind.COMPRESSED
            and all(level.kind is LevelKind.DENSE for level in result_levels[1:])
            and tuple(level.mode for level in result_levels)
            == tuple(range(len(result_levels))),
            "an identity-ordered compressed-parent/dense-suffix result",
        )
        for symbol in self._input_symbols:
            require(
                all(
                    level.kind is LevelKind.DENSE for level in self.decls[symbol].levels
                ),
                "all-dense inputs (mixed dense-leaf operands are a distinct " "gap)",
            )
        loops: List[_Loop] = []
        body: Stmt = self.program.body
        while True:
            require(
                type(body) is Block and len(cast(Block, body).statements) == 1,
                "a single-statement dense loop nest",
            )
            only = cast(Block, body).statements[0]
            if type(only) is DenseFor:
                loops.append(_Loop(_DENSE, only.index, only.dimension, only, ()))
                body = only.body
                continue
            require(type(only) is AppendEntry, "an ordered append leaf")
            append = cast(AppendEntry, only)
            break
        require(
            len(loops) == len(result_levels),
            "one dense loop per result coordinate",
        )
        require(
            append.tensor == self.result_symbol
            and len(append.coords) == len(result_levels)
            and all(type(coord) is IndexValue for coord in append.coords)
            and tuple(cast(IndexValue, coord).index for coord in append.coords)
            == tuple(loop.index for loop in loops),
            "appends of exactly the nest coordinates in order",
        )
        self.leaf = append
        return loops

    def result_size_inits(self) -> List[llir.Stmt]:
        """Initialize every result extent the mixed nest may use as a bound.

        The generic target needs size variables only for dense result levels:
        sparse loops obtain their bounds from position arrays.  B2 is
        different—the compressed parent is intentionally traversed as a dense
        domain before its coordinates are assembled.  A broadcast expression
        may have no input level driving that parent dimension, so omitting its
        result size would leave (for example) ``C0_size`` undeclared in the
        emitted loop header.
        """

        return [
            llir.VarInit(
                llir.Var(
                    name=f"{self.result_decl.name}{level}_size",
                    type=llir.DataType.INT64,
                ),
                value=llir.ArrayAccess(
                    array=llir.Var(
                        name="result_shape",
                        type=llir.DataType.INT64_SPAN,
                    ),
                    index=llir.Literal(
                        value=level,
                        data_type=llir.DataType.INT64,
                    ),
                ),
            )
            for level in range(len(self.result_decl.levels))
        ]

    def _suffix_guard(self) -> llir.Expr:
        """``C1_size > 0 [&& ...]`` over every trailing dense level."""

        result_name = self.result_decl.name
        guards: List[llir.Expr] = [
            llir.BinOp(
                op=">",
                left=llir.Var(
                    name=f"{result_name}{level}_size",
                    type=llir.DataType.INT64,
                ),
                right=llir.Literal(0, llir.DataType.INT),
            )
            for level in range(1, len(self.result_decl.levels))
        ]
        guard = guards[0]
        for clause in guards[1:]:
            guard = llir.BinOp(op="&&", left=guard, right=clause)
        return guard

    def _lower_mixed_dense(self, position: int) -> llir.ForLoop:
        loop = self.loops[position]
        name = self._loop_var_name(loop)
        body: List[llir.Stmt] = []
        input_resolves = self._input_resolves_at(loop)
        if input_resolves:
            body.append(llir.Comment("Resolve dense coordinates"))
            body.extend(input_resolves)
        if position == 0:
            body.append(llir.Comment("Assembly compressed _level indices"))
            body.append(
                llir.IfThenElse(
                    cond=self._suffix_guard(),
                    then_body=[
                        llir.FunctionCallStmt(
                            name=f"{self.result_decl.name}0_crd.push_back",
                            args=[llir.Var(name=name, type=llir.DataType.INT64)],
                            result_storage=self._result_storage(
                                (RESULT_CRD, 0, STORAGE_WRITE)
                            ),
                        ),
                    ],
                    # The guard is over trailing dense LEVEL SIZES, not over any
                    # result storage vector, so the conditional itself names none
                    # and carries no marker.
                )
            )
        if position + 1 < len(self.loops):
            body.append(llir.BlankLine())
            body.append(self._lower_mixed_dense(position + 1))
        else:
            body.append(
                llir.FunctionCallStmt(
                    name=f"{self.result_decl.name}_values.emplace_back",
                    args=[self._lower_value(cast(AppendEntry, self.leaf).value)],
                    # The argument's own leaves carry INPUT_READ access
                    # provenance for the operands they load.  A recognizer that
                    # asked only "does a child carry tensor_access" would see a
                    # false positive here, which is why the statement marker is
                    # its own field and the role is checked.
                    result_storage=self._result_storage(
                        (RESULT_VALUES, None, STORAGE_WRITE)
                    ),
                )
            )
        loop_var = llir.Var(name=name, type=llir.DataType.INT64)
        for_loop = llir.ForLoop(
            init=llir.VarInit(var=loop_var, value=llir.Literal(0)),
            cond=llir.BinOp(op="<", left=loop_var, right=self._loop_bound_var(loop)),
            update=llir.Increment(var=loop_var),
            body=body,
        )
        for_loop.scorch_index_var = name
        return for_loop

    def raw_loop_statements(self) -> List[llir.Stmt]:
        _TargetLowering._require_value_expression_unchanged(self)
        result_name = self.result_decl.name
        return [
            llir.BlankLine(),
            self._lower_mixed_dense(0),
            llir.BlankLine(),
            llir.Comment("Assembly compressed _level indices"),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}0_pos",
                        type=llir.DataType.STD_VECTOR_C_INT,
                    ),
                    index=llir.Add(
                        llir.Var(
                            name=f"{result_name}0_pos_index",
                            type=llir.DataType.INT64,
                        ),
                        llir.Literal(1),
                    ),
                ),
                value=llir.FunctionCall(name=f"{result_name}0_crd.size", args=[]),
                result_storage=self._result_storage(
                    (RESULT_POS, 0, STORAGE_WRITE),
                    (RESULT_CRD, 0, STORAGE_READ),
                ),
            ),
        ]


#: The structured refusal of :class:`_RelabelledCopyAssemblyLowering` for a
#: relabelled copy it does not emit.  ``operand_conversion`` recognizes it and
#: emits the sparse-workspace copy instead.
UNSUPPORTED_RELABELLED_ASSEMBLY = "unsupported_relabelled_assembly"

#: The widest digit, in bits, of the radix sort a relabelled copy into two or
#: more compressed levels runs.  A pass's digit is ``bit_width(entries)`` bits,
#: so its count array is never larger than the records it distributes, and at
#: most this many, so the count array (``8 << 11`` bytes) stays in a core's
#: first-level cache while the scatter writes.  Not yet measured: it is kept in
#: this one place so the conversion grid can compare widths.
RELABELLED_COPY_DIGIT_BITS_MAX = 11

#: Entries per thread of the parallel relabelled copy (the counting sort into
#: one compressed level): ``scorch_nthreads(entries, entries, this, 1, 1)``
#: threads, then at most ``entries / segments`` so the per-thread counts are
#: never larger than the entries.  Not yet measured: a placeholder for the
#: conversion grid, kept in this one place.
RELABELLED_COPY_ENTRIES_PER_THREAD = 1 << 15

# The element vector of a relabelled copy's value records.
_SCALAR_TO_VECTOR: Dict[ScalarType, llir.DataType] = {
    ScalarType.FLOAT32: llir.DataType.STD_VECTOR_FLOAT32,
    ScalarType.FLOAT64: llir.DataType.STD_VECTOR_FLOAT64,
    ScalarType.INT64: llir.DataType.STD_VECTOR_INT,
    ScalarType.INT32: llir.DataType.STD_VECTOR_INT32,
    ScalarType.INT8: llir.DataType.STD_VECTOR_INT8,
    ScalarType.UINT8: llir.DataType.STD_VECTOR_UINT8,
}


def _relabelled_copy_chain(program: LoopProgram) -> bool:
    """Whether the program appends entries out of its result's storage order.

    Routing is purely structural: a single-statement nest of dense and
    single-cursor sparse loops over one append whose coordinates, read in the
    result's storage order, are bound by loops that are not nested in that
    order.  No other family emits such an append: each of them builds a
    compressed level by appending in order.  The verifier admits one only as a
    relabelled copy of one input under a two-pass record
    (``verifier._check_append_entry``); the target re-checks every condition it
    relies on and refuses the rest with a code.
    """

    if len(program.outputs) != 1:
        return False
    result_decl = next(
        (decl for decl in program.tensors if decl.symbol == program.outputs[0]),
        None,
    )
    if result_decl is None:
        return False
    depth: Dict[IndexId, int] = {}
    body: Stmt = program.body
    while type(body) is Block and len(body.statements) == 1:
        only = body.statements[0]
        if type(only) is DenseFor:
            depth[only.index] = len(depth)
            body = only.body
            continue
        if type(only) is SparseFor:
            depth[only.coord_index] = len(depth)
            body = only.body
            continue
        if (
            type(only) is not AppendEntry
            or only.tensor != result_decl.symbol
            or len(only.coords) != len(result_decl.levels)
        ):
            return False
        bound: List[int] = []
        for level in result_decl.levels:
            coord = only.coords[level.mode]
            if type(coord) is not IndexValue or coord.index not in depth:
                return False
            bound.append(depth[coord.index])
        return bound != sorted(bound)
    return False


class _RelabelledCopyAssemblyLowering(_TargetLowering):
    """Two-pass assembly of a result that relabels one input's stored entries.

    Admits the copy an operand conversion emits (``operand_conversion``): one
    loop per level of a single input, in that input's storage order, appending
    each stored entry at a permutation of its coordinates.  The result is
    visited out of its storage order, so the ordered append every other family
    emits cannot build it.  It is built by counting sort instead, the standard
    construction for sparse transposition and format conversion (Chou,
    Kjolstad and Amarasinghe, PLDI 2020):

    1. walk the input and count the entries in each segment of the result's
       compressed level -- one segment per cell of the dense levels above it --
       into ``pos[segment + 2]``;
    2. prefix-sum ``pos``, which leaves ``pos[segment + 1]`` the first position
       of each segment;
    3. walk the input again and store each entry at ``pos[segment + 1]``,
       advancing it, which leaves ``pos[0 .. segments]`` the level's positions;
       the one slot past them is dropped.

    Linear in the entries plus the segments, with no hashing and no comparison
    sort.  The entries of one segment agree on every coordinate but the
    compressed one and the input is walked in its storage order, so they
    arrive with that coordinate increasing: the level comes out sorted.

    A result with two or more compressed levels (``d...dss...s``) cannot be
    placed entry by entry: a level's positions depend on how many distinct
    coordinates the levels above it hold.  Its entries are sorted into the
    result's lexicographic order first, by the same counting passes
    (:meth:`_sorted_statements`):

    1. walk the input once, writing each entry's record -- its flattened dense
       coordinates, its compressed coordinates and its value -- and the largest
       value of every sort key;
    2. a stable least-significant-digit radix sort over the result levels the
       walk leaves out of order, one counting pass per digit; trailing levels
       already in the input's relative order and a leading run of levels the
       walk keeps need no pass of their own (:meth:`_sort_keys`);
    3. one sweep over the sorted records writes every compressed level's
       positions and coordinates, and the values.

    Linear in the entries times the passes, plus the segments; still no
    hashing and no comparison sort.

    The result holds dense levels over compressed levels.  Its entry count is
    the input's value count, which the kernel ABI validates against the input's
    positions, so the values, coordinates and records are sized once before
    the walk.  Any other result layout, an input or nest that is not a
    relabelled copy, a parallel selection and a strategy other than
    ``two_pass_serial`` are refused with :data:`UNSUPPORTED_RELABELLED_ASSEMBLY`
    or ``unsupported_assembly_host``.  The family never takes the shared
    two-phase pass: it owns both of its passes.
    """

    def _validate_loop_kinds(self, loops: List[_Loop], leaf: Stmt) -> None:
        """Dense and single-cursor loops over one append, nothing else.

        In place of the shared rule, whose ordered append needs a merged
        innermost loop; the rest of the nest is checked with the access orders.
        """

        if type(leaf) is not AppendEntry or any(
            loop.kind not in (_DENSE, _SPARSE) for loop in loops
        ):
            _fail(
                UNSUPPORTED_RELABELLED_ASSEMBLY,
                "the relabelled-copy assembly requires dense and single-cursor "
                "loops over one append",
            )

    def _validate_access_orders(self) -> None:
        """Every structural fact the emission relies on, checked before sealing.

        Called by the base constructor in place of the ordered-assembly rule,
        which an out-of-order append fails by definition.  Nothing is stored:
        the emission re-derives what it needs from the sealed declarations.
        """

        def refuse(what: str) -> NoReturn:
            _fail(
                UNSUPPORTED_RELABELLED_ASSEMBLY,
                f"the relabelled-copy assembly requires {what}",
            )

        if len(self._input_symbols) != 1:
            refuse("exactly one input")
        source = self._input_symbols[0]
        source_decl = self.decls[source]
        if any(
            level.kind not in (LevelKind.DENSE, LevelKind.COMPRESSED)
            for level in source_decl.levels
        ):
            refuse("an input of dense and compressed levels")
        if len(self.loops) != len(source_decl.levels) or any(
            loop.kind not in (_DENSE, _SPARSE) for loop in self.loops
        ):
            refuse("one dense or single-cursor loop per input level")
        drivers = self.level_drivers.get(source, {})
        if [drivers.get(level) for level in range(len(source_decl.levels))] != [
            loop.index for loop in self.loops
        ]:
            refuse("the loops to walk the input's levels in its storage order")
        for loop in self.loops:
            if loop.kind is _SPARSE and loop.cursors[0].tensor != source:
                refuse("every sparse loop to walk the input")
        if type(self.leaf) is not AppendEntry:
            refuse("an append leaf")
        appended = [
            self._index_of(index, "an appended coordinate")
            for index in self._result_storage_indices()
        ]
        if len(set(appended)) != len(appended) or set(appended) != {
            loop.index for loop in self.loops
        }:
            refuse("the appended coordinates to be a permutation of the loops'")
        value = cast(AppendEntry, self.leaf).value
        last = self.loops[-1]
        reads_leaf = (
            type(value) is CursorValue
            and last.kind is _SPARSE
            and cast(CursorValue, value).cursor == last.cursors[0].cursor
        ) or (
            type(value) is PositionLoad
            and cast(PositionLoad, value).tensor == source
            and source_decl.levels[-1].kind is LevelKind.DENSE
        )
        if not reads_leaf:
            refuse("the appended value to be the input's stored value")
        kinds = [level.kind for level in self.result_decl.levels]
        dense = 0
        while dense < len(kinds) and kinds[dense] is LevelKind.DENSE:
            dense += 1
        if (
            len(kinds) < 2
            or dense == len(kinds)
            or any(kind is not LevelKind.COMPRESSED for kind in kinds[dense:])
        ):
            refuse("a result of dense levels over compressed levels")
        if self.program.parallel is not None:
            refuse("no parallel selection")

    # -- assembly strategy ----------------------------------------------------

    def supported_assemblies(self) -> Tuple[str, ...]:
        return (
            AssemblyStrategy.TWO_PASS_SERIAL.value,
            AssemblyStrategy.TWO_PASS_PARALLEL.value,
        )

    def emittable_assemblies(self) -> Tuple[str, ...]:
        """Both strategies, into one compressed level or more."""

        return self.supported_assemblies()

    def _parallel(self) -> bool:
        """Whether the program records the parallel two-pass strategy.

        Fails closed for a strategy :meth:`emittable_assemblies` leaves out.
        """

        strategy = self.assembly_strategy()
        if strategy not in self.emittable_assemblies():
            _fail(
                UNSUPPORTED_ASSEMBLY_HOST,
                f"assembly strategy {strategy!r} is not emitted for a relabelled copy",
            )
        return strategy == AssemblyStrategy.TWO_PASS_PARALLEL.value

    def owns_two_phase_output(self) -> bool:
        # Both passes are this family's own statements; the shared two-phase
        # transform never sees the program.  The strategy is still checked.
        self._parallel()
        return False

    # -- emission ---------------------------------------------------------------

    def _dense_loop_owns_result_assembly(self, position: int, loop: _Loop) -> bool:
        return False

    def _result_resolves_at(self, loop: _Loop) -> List[llir.Stmt]:
        return []

    def _compressed_level(self) -> int:
        return len(self.result_decl.levels) - 1

    def _entry_count_name(self) -> str:
        return f"{self.result_decl.name}_nnz"

    def _segment_count(self) -> llir.Expr:
        """The number of segments: the product of the dense levels' extents."""

        result_name = self.result_decl.name
        count: llir.Expr = llir.Var(
            name=f"{result_name}0_size", type=llir.DataType.INT64
        )
        for level in range(1, self._compressed_level()):
            count = llir.Mul(
                count,
                llir.Var(name=f"{result_name}{level}_size", type=llir.DataType.INT64),
            )
        return count

    def _appended_names(self) -> List[str]:
        """The loop variable holding each result level's coordinate."""

        return [
            self._loop_var_name(
                self.loops[
                    self.loop_positions[self._index_of(index, "an appended coordinate")]
                ]
            )
            for index in self._result_storage_indices()
        ]

    def _segment(self) -> llir.Expr:
        """The entry's segment: its dense coordinates, flattened row-major."""

        result_name = self.result_decl.name
        names = self._appended_names()
        segment: llir.Expr = llir.Var(name=names[0], type=llir.DataType.INT64)
        for level in range(1, self._compressed_level()):
            segment = llir.Add(
                llir.Mul(
                    segment,
                    llir.Var(
                        name=f"{result_name}{level}_size", type=llir.DataType.INT64
                    ),
                ),
                llir.Var(name=names[level], type=llir.DataType.INT64),
            )
        return segment

    def _positions(self) -> llir.Var:
        return llir.Var(
            name=f"{self.result_decl.name}{self._compressed_level()}_pos",
            type=llir.DataType.STD_VECTOR_C_INT,
        )

    def _position_storage(
        self, *directions: llir.ResultStorageDirection
    ) -> llir.ResultStorageMetadata:
        level = self._compressed_level()
        return self._result_storage(
            *((RESULT_POS, level, direction) for direction in directions)
        )

    def result_size_inits(self) -> List[llir.Stmt]:
        """The dense extents, and the entry count the result is sized with."""

        source_name = self.decls[self._input_symbols[0]].name
        return [
            *super().result_size_inits(),
            llir.VarInit(
                llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64),
                value=self.kernel_abi().input_values_length(source_name),
            ),
        ]

    def result_assembler(self) -> ResultTensorAssembler:
        # The values are a result array of the known entry count, written by
        # position; an append-built vector would turn every indexed store into
        # an append (the dynamic-vector pass), which a scatter cannot be.
        return ResultTensorAssembler(
            name=self.result_decl.name,
            level_types=self._result_level_types(),
            dtype=_SCALAR_TO_TORCH[self.result_decl.dtype],
            known_nnz_var=self._entry_count_name(),
            result_id=SymbolId(self.result_symbol.value),
        )

    def prepare_result_level_indices(
        self, statements: List[llir.Stmt]
    ) -> List[llir.Stmt]:
        """The compressed level's arrays, sized before the walk.

        Declared with their sizes rather than empty, so the dynamic-vector pass,
        which rewrites indexed stores into empty-declared vectors as appends,
        leaves the scatter's stores alone.  ``pos`` has two slots past the
        segments for the counting sort; the last is dropped after the fill.
        """

        if self._sorts():
            return self._sorted_level_indices()
        result_name = self.result_decl.name
        level = self._compressed_level()
        return [
            llir.DirectInit(
                var=self._positions(),
                args=(
                    llir.Add(
                        llir.Cast(
                            expr=self._segment_count(), data_type=llir.DataType.SIZE_T
                        ),
                        llir.Literal(value=2, data_type=llir.DataType.INT),
                    ),
                    llir.Literal(value=0, data_type=llir.DataType.INT),
                ),
            ),
            llir.DirectInit(
                var=llir.Var(
                    name=f"{result_name}{level}_crd",
                    type=llir.DataType.STD_VECTOR_C_INT,
                ),
                args=(
                    llir.Cast(
                        expr=llir.Var(
                            name=self._entry_count_name(), type=llir.DataType.INT64
                        ),
                        data_type=llir.DataType.SIZE_T,
                    ),
                ),
            ),
        ]

    def _count_leaf(self) -> List[llir.Stmt]:
        """``pos[segment + 2] += 1``."""

        return [
            llir.Assign(
                var=llir.ArrayAccess(
                    array=self._positions(),
                    index=llir.Add(self._segment(), llir.Literal(2)),
                ),
                value=llir.Literal(1),
                op=llir.AssignOp.ADD_ASSIGN,
                result_storage=self._position_storage(STORAGE_WRITE, STORAGE_READ),
            )
        ]

    def _lower_leaf(self) -> List[llir.Stmt]:
        """Store the entry at its segment's next free position, then advance it."""

        if self._sorts():
            return self._record_leaf()
        result_name = self.result_decl.name
        level = self._compressed_level()
        slot = llir.Var(name=f"{result_name}{level}_slot", type=llir.DataType.INT64)
        position = llir.Var(name=f"p{result_name}{level}", type=llir.DataType.INT64)
        return [
            llir.VarInit(var=slot, value=llir.Add(self._segment(), llir.Literal(1))),
            llir.VarInit(
                var=position,
                value=llir.ArrayAccess(array=self._positions(), index=slot),
                result_storage=self._position_storage(STORAGE_READ),
            ),
            llir.Assign(
                var=llir.ArrayAccess(array=self._positions(), index=slot),
                value=llir.Literal(1),
                op=llir.AssignOp.ADD_ASSIGN,
                result_storage=self._position_storage(STORAGE_WRITE, STORAGE_READ),
            ),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}{level}_crd",
                        type=llir.DataType.STD_VECTOR_C_INT,
                    ),
                    index=position,
                ),
                value=llir.Var(
                    name=self._appended_names()[level], type=llir.DataType.INT64
                ),
                result_storage=self._result_storage((RESULT_CRD, level, STORAGE_WRITE)),
            ),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}_values", type=llir.DataType.NO_TYPE
                    ),
                    index=position,
                    tensor_access=self._result_metadata(),
                ),
                value=self._lower_value(cast(AppendEntry, self.leaf).value),
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
            ),
        ]

    def _walk(self) -> List[llir.Stmt]:
        """The input walk, with this lowering's leaf."""

        _TargetLowering._require_value_expression_unchanged(self)
        if self.loops[0].kind is _SPARSE:
            return list(self._lower_sparse(0))
        return [llir.BlankLine(), self._lower_dense(0)]

    def raw_loop_statements(self) -> List[llir.Stmt]:
        if self._sorts():
            if self._parallel():
                return self._parallel_sorted_statements(self._sorted_statements())
            return self._sorted_statements()
        if self._parallel():
            return self._parallel_statements(self._serial_statements())
        return self._serial_statements()

    def _serial_statements(self) -> List[llir.Stmt]:
        """The counting sort on one thread: count, prefix-sum, fill."""

        positions = self._positions()
        index = llir.Var(
            name=f"{self.result_decl.name}{self._compressed_level()}_segment",
            type=llir.DataType.INT64,
        )
        prefix_sum = llir.ForLoop(
            init=llir.VarInit(var=index, value=llir.Literal(1)),
            cond=llir.BinOp(
                op="<",
                left=index,
                right=llir.Add(self._segment_count(), llir.Literal(2)),
            ),
            update=llir.Increment(var=index),
            body=[
                llir.Assign(
                    var=llir.ArrayAccess(array=positions, index=index),
                    value=llir.ArrayAccess(
                        array=positions,
                        index=llir.BinOp(op="-", left=index, right=llir.Literal(1)),
                    ),
                    op=llir.AssignOp.ADD_ASSIGN,
                    result_storage=self._position_storage(STORAGE_WRITE, STORAGE_READ),
                )
            ],
        )
        prefix_sum.scorch_index_var = index.name
        counting = _RelabelledCopyCountPass(
            self.program,
            {symbol: self.shapes[symbol] for symbol in self._input_symbols},
            self.shapes[self.result_symbol],
        )
        count_walk = counting._walk()
        fill_walk = self._walk()
        if self.loops[0].kind is _SPARSE:
            # A compressed outermost level declares its iterator bounds in the
            # function's scope, before its loop.  Both walks read the same
            # bounds, so the fill walk uses the count walk's declarations.

            def declarations(walk: List[llir.Stmt]) -> List[llir.Stmt]:
                return [
                    stmt
                    for stmt in walk[:-1]
                    if type(stmt) not in (llir.Comment, llir.BlankLine)
                ]

            if (
                type(count_walk[-1]) is not llir.ForLoop
                or type(fill_walk[-1]) is not llir.ForLoop
                or declarations(count_walk) != declarations(fill_walk)
            ):
                _fail(
                    UNSUPPORTED_RELABELLED_ASSEMBLY,
                    "the two walks of a relabelled copy declare different "
                    "iterator bounds for its outermost level",
                )
            fill_walk = [llir.BlankLine(), fill_walk[-1]]
        return [
            llir.Comment("Count the entries of each segment of the compressed level"),
            *count_walk,
            llir.BlankLine(),
            llir.Comment("Prefix sum: segment s starts at position s + 1"),
            prefix_sum,
            llir.BlankLine(),
            llir.Comment("Store each entry at the next free position of its segment"),
            *fill_walk,
            llir.BlankLine(),
            llir.FunctionCallStmt(
                name=f"{positions.name}.pop_back",
                args=[],
                result_storage=self._position_storage(STORAGE_WRITE),
            ),
        ]

    # -- one compressed level on several threads -------------------------------

    def _chunk(self) -> llir.Var:
        """The thread's chunk of the walk, in the parallel counting sort."""

        return self._int64("t")

    def _chunk_counts(self) -> llir.Var:
        """Per-chunk counts per segment, row-major by chunk; then per-chunk offsets."""

        return llir.Var(
            name=f"{self.result_decl.name}_counts", type=llir.DataType.STD_VECTOR_C_INT
        )

    def _chunk_cell(self) -> llir.Expr:
        """``chunk * segments + segment``: this entry's count in its chunk's row."""

        return llir.Add(
            llir.Mul(self._chunk(), self._int64("segments")), self._segment()
        )

    def _chunk_count_leaf(self) -> List[llir.Stmt]:
        """``counts[chunk * segments + segment] += 1``."""

        return [
            llir.Assign(
                var=llir.ArrayAccess(
                    array=self._chunk_counts(), index=self._chunk_cell()
                ),
                value=llir.Literal(1),
                op=llir.AssignOp.ADD_ASSIGN,
            )
        ]

    def _chunk_fill_leaf(self) -> List[llir.Stmt]:
        """Store the entry at its segment's start plus its chunk's next offset.

        The chunks are contiguous runs of the walk, in walk order, and a
        chunk's offsets in a segment start after every earlier chunk's entries
        there; so a segment's entries keep the walk's order, and its
        coordinates come out increasing as on one thread.
        """

        result_name = self.result_decl.name
        level = self._compressed_level()
        cell = llir.Var(name=f"{result_name}{level}_cell", type=llir.DataType.INT64)
        position = llir.Var(name=f"p{result_name}{level}", type=llir.DataType.INT64)
        return [
            llir.VarInit(var=cell, value=self._chunk_cell()),
            llir.VarInit(
                var=position,
                value=llir.Add(
                    llir.ArrayAccess(array=self._positions(), index=self._segment()),
                    llir.ArrayAccess(array=self._chunk_counts(), index=cell),
                ),
                result_storage=self._position_storage(STORAGE_READ),
            ),
            llir.Assign(
                var=llir.ArrayAccess(array=self._chunk_counts(), index=cell),
                value=llir.Literal(1),
                op=llir.AssignOp.ADD_ASSIGN,
            ),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}{level}_crd",
                        type=llir.DataType.STD_VECTOR_C_INT,
                    ),
                    index=position,
                ),
                value=llir.Var(
                    name=self._appended_names()[level], type=llir.DataType.INT64
                ),
                result_storage=self._result_storage((RESULT_CRD, level, STORAGE_WRITE)),
            ),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}_values", type=llir.DataType.NO_TYPE
                    ),
                    index=position,
                    tensor_access=self._result_metadata(),
                ),
                value=self._lower_value(cast(AppendEntry, self.leaf).value),
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
            ),
        ]

    def _outer_range(self) -> Tuple[llir.Expr, llir.Expr]:
        """The first and one-past-last iteration of the walk's outermost loop.

        A dense outermost level iterates its coordinates; a compressed one its
        positions.
        """

        source = self.decls[self._input_symbols[0]]
        if source.levels[0].kind is LevelKind.DENSE:
            return (
                llir.Literal(0, data_type=llir.DataType.INT64),
                llir.Var(name=f"{source.name}0_size", type=llir.DataType.INT64),
            )
        positions = llir.Var(
            name=f"{source.name}0_pos", type=llir.DataType.INT, is_ptr=True
        )
        return (
            llir.Cast(
                expr=llir.ArrayAccess(array=positions, index=llir.Literal(0)),
                data_type=llir.DataType.INT64,
            ),
            llir.Cast(
                expr=llir.ArrayAccess(array=positions, index=llir.Literal(1)),
                data_type=llir.DataType.INT64,
            ),
        )

    def _first_entry(self, outer: llir.Expr) -> llir.Expr:
        """The value position of the first entry at or after outermost iteration ``outer``.

        The input's entries are stored in walk order, so each outermost
        iteration owns a contiguous run of value positions; its first is found
        by descending to the first child at every level (``pos[p]`` at a
        compressed level, ``p * size`` at a dense one).  Nondecreasing in
        ``outer``, and the entry count at the loop's end.
        """

        source = self.decls[self._input_symbols[0]]
        position: llir.Expr = outer
        for level in range(1, len(source.levels)):
            if source.levels[level].kind is LevelKind.DENSE:
                position = llir.Mul(
                    position,
                    llir.Var(
                        name=f"{source.name}{level}_size", type=llir.DataType.INT64
                    ),
                )
            else:
                position = llir.Cast(
                    expr=llir.ArrayAccess(
                        array=llir.Var(
                            name=f"{source.name}{level}_pos",
                            type=llir.DataType.INT,
                            is_ptr=True,
                        ),
                        index=position,
                    ),
                    data_type=llir.DataType.INT64,
                )
        return position

    def _restricted(
        self, walk: List[llir.Stmt], low: llir.Expr, high: llir.Expr
    ) -> List[llir.Stmt]:
        """``walk`` with its outermost loop running over iterations ``[low, high)``."""

        *head, loop = walk
        if type(loop) is not llir.ForLoop or type(loop.init) is not llir.VarInit:
            _fail(
                UNSUPPORTED_RELABELLED_ASSEMBLY,
                "the parallel relabelled copy splits the walk's outermost loop, "
                "which must be one counted loop",
            )
        chunk = copy.copy(loop)
        chunk.init = llir.VarInit(var=loop.init.var, value=low)
        chunk.cond = llir.BinOp(op="<", left=loop.init.var, right=high)
        return [*head, chunk]

    def _over(
        self,
        var: llir.Var,
        start: llir.Expr,
        stop: llir.Expr,
        body: List[llir.Stmt],
        threads: Optional[llir.Var] = None,
        schedule: Optional[str] = None,
    ) -> llir.ForLoop:
        """``for (var = start; var < stop; var++)``, an OpenMP loop over ``threads``."""

        parallel = threads is not None
        return llir.ForLoop(
            init=llir.VarInit(var=var, value=start),
            cond=llir.BinOp(op="<", left=var, right=stop),
            update=llir.Increment(var=var),
            body=body,
            omp_parallel_for=parallel,
            omp_num_threads=threads.name if threads is not None else None,
            omp_schedule=schedule if parallel else None,
        )

    def _thread_count(self, cap_by_segments: bool) -> List[llir.Stmt]:
        """``threads``: one per :data:`RELABELLED_COPY_ENTRIES_PER_THREAD` entries.

        ``scorch_nthreads(entries, entries, that, 1, 1)``.  The counting sort
        also caps it at ``entries / segments``, so its per-thread counts are
        never larger than the entries.
        """

        nnz = llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64)
        threads = self._int64("threads")
        one = llir.Literal(1, data_type=llir.DataType.INT64)
        statements: List[llir.Stmt] = [
            llir.VarInit(
                var=threads,
                value=llir.Cast(
                    expr=llir.FunctionCall(
                        name="scorch_nthreads",
                        args=(
                            nnz,
                            nnz,
                            llir.Literal(
                                RELABELLED_COPY_ENTRIES_PER_THREAD,
                                data_type=llir.DataType.INT64,
                            ),
                            llir.Literal(1, data_type=llir.DataType.INT),
                            llir.Literal(1, data_type=llir.DataType.INT64),
                        ),
                        local_callable=False,
                    ),
                    data_type=llir.DataType.INT64,
                ),
            )
        ]
        if cap_by_segments:
            segments = self._int64("segments")
            statements = [
                llir.VarInit(
                    var=segments,
                    value=llir.Cast(
                        expr=self._segment_count(), data_type=llir.DataType.INT64
                    ),
                ),
                *statements,
                llir.IfThenElse(
                    cond=llir.BinOp(
                        op=">", left=llir.Mul(threads, segments), right=nnz
                    ),
                    then_body=[
                        llir.Assign(
                            var=threads,
                            value=llir.FunctionCall(
                                name="std::max<int64_t>",
                                args=(
                                    one,
                                    llir.BinOp(
                                        op="/",
                                        left=nnz,
                                        right=llir.FunctionCall(
                                            name="std::max<int64_t>",
                                            args=(one, segments),
                                        ),
                                    ),
                                ),
                            ),
                        )
                    ],
                ),
            ]
        return statements

    def _chunk_bounds(self) -> List[llir.Stmt]:
        """``bounds[t]``: where chunk ``t`` of the walk's outermost loop starts.

        Chunks of about ``entries / threads`` entries each: chunk ``t`` starts
        at the first outermost iteration whose entries start at or after
        ``t * entries / threads`` (a binary search over
        :meth:`_first_entry`); ``bounds[threads]`` is the loop's end.
        """

        nnz = llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64)
        threads = self._int64("threads")
        bounds = llir.Var(
            name=f"{self.result_decl.name}_bounds", type=llir.DataType.STD_VECTOR_INT
        )
        chunk = self._chunk()
        begin, end = self._outer_range()
        one = llir.Literal(1, data_type=llir.DataType.INT64)
        target = self._int64("target")
        low, high, middle = (
            self._int64("low"),
            self._int64("high"),
            self._int64("middle"),
        )
        search = self._over(
            chunk,
            llir.Literal(0, data_type=llir.DataType.INT64),
            threads,
            [
                llir.VarInit(
                    var=target,
                    value=llir.BinOp(op="/", left=llir.Mul(chunk, nnz), right=threads),
                ),
                llir.VarInit(var=low, value=begin),
                llir.VarInit(var=high, value=end),
                llir.WhileLoop(
                    cond=llir.BinOp(op="<", left=low, right=high),
                    body=[
                        llir.VarInit(
                            var=middle,
                            value=llir.Add(
                                low,
                                llir.BinOp(
                                    op="/",
                                    left=llir.BinOp(op="-", left=high, right=low),
                                    right=llir.Literal(
                                        2, data_type=llir.DataType.INT64
                                    ),
                                ),
                            ),
                        ),
                        llir.IfThenElse(
                            cond=llir.BinOp(
                                op="<", left=self._first_entry(middle), right=target
                            ),
                            then_body=[
                                llir.Assign(var=low, value=llir.Add(middle, one))
                            ],
                            else_body=[llir.Assign(var=high, value=middle)],
                        ),
                    ],
                ),
                llir.Assign(var=llir.ArrayAccess(array=bounds, index=chunk), value=low),
            ],
        )
        return [
            llir.Comment(
                "Chunks of the outermost loop with about entries / threads entries each"
            ),
            llir.DirectInit(
                var=bounds,
                args=(
                    llir.Cast(
                        expr=llir.Add(threads, one), data_type=llir.DataType.SIZE_T
                    ),
                ),
            ),
            search,
            llir.Assign(var=llir.ArrayAccess(array=bounds, index=threads), value=end),
        ]

    def _chunk_walk(self, pass_type: type) -> List[llir.Stmt]:
        """The walk of a separately sealed ``pass_type`` lowering, over chunk ``t``."""

        bounds = llir.Var(
            name=f"{self.result_decl.name}_bounds", type=llir.DataType.STD_VECTOR_INT
        )
        chunk = self._chunk()
        one = llir.Literal(1, data_type=llir.DataType.INT64)
        sealed = pass_type(
            self.program,
            {symbol: self.shapes[symbol] for symbol in self._input_symbols},
            self.shapes[self.result_symbol],
        )
        return self._restricted(
            sealed._walk(),
            llir.ArrayAccess(array=bounds, index=chunk),
            llir.ArrayAccess(array=bounds, index=llir.Add(chunk, one)),
        )

    def _parallel_statements(self, serial: List[llir.Stmt]) -> List[llir.Stmt]:
        """The counting sort on several threads, or ``serial`` when one is chosen.

        The standard parallel transposition by per-thread counts (ScanTrans,
        Wang et al., ICS 2016):

        1. split the walk's outermost loop into one chunk per thread, with
           about the same number of entries each (:meth:`_chunk_bounds`);
        2. each thread counts its chunk's entries per segment into its own row
           of ``counts``;
        3. per segment, turn the rows into each chunk's offset and write the
           segment's total, then prefix-sum the totals into positions;
        4. each thread walks its chunk again and stores each entry at its
           segment's start plus its own next offset.

        The thread count is chosen when the kernel runs
        (:meth:`_thread_count`, capped by the segments).  One thread runs
        ``serial``, the one-thread kernel.
        """

        threads = self._int64("threads")
        segments = self._int64("segments")
        counts = self._chunk_counts()
        positions = self._positions()
        chunk = self._chunk()
        zero = llir.Literal(0, data_type=llir.DataType.INT64)
        one = llir.Literal(1, data_type=llir.DataType.INT64)
        segment = self._int64("segment")
        other = self._int64("u")
        run, cell, here = self._int64("run"), self._int64("cell"), self._int64("here")
        offsets = self._over(
            segment,
            zero,
            segments,
            [
                llir.VarInit(var=run, value=zero),
                self._over(
                    other,
                    zero,
                    threads,
                    [
                        llir.VarInit(
                            var=cell, value=llir.Add(llir.Mul(other, segments), segment)
                        ),
                        llir.VarInit(
                            var=here, value=llir.ArrayAccess(array=counts, index=cell)
                        ),
                        llir.Assign(
                            var=llir.ArrayAccess(array=counts, index=cell), value=run
                        ),
                        llir.Assign(var=run, value=here, op=llir.AssignOp.ADD_ASSIGN),
                    ],
                ),
                llir.Assign(
                    var=llir.ArrayAccess(array=positions, index=llir.Add(segment, one)),
                    value=run,
                    result_storage=self._position_storage(STORAGE_WRITE),
                ),
            ],
            threads=threads,
        )
        offsets.scorch_index_var = segment.name
        prefix_sum = self._over(
            segment,
            one,
            llir.Add(segments, one),
            [
                llir.Assign(
                    var=llir.ArrayAccess(array=positions, index=segment),
                    value=llir.ArrayAccess(
                        array=positions,
                        index=llir.BinOp(op="-", left=segment, right=one),
                    ),
                    op=llir.AssignOp.ADD_ASSIGN,
                    result_storage=self._position_storage(STORAGE_WRITE, STORAGE_READ),
                )
            ],
        )
        prefix_sum.scorch_index_var = segment.name
        several = [
            *self._chunk_bounds(),
            llir.DirectInit(
                var=counts,
                args=(
                    llir.Cast(
                        expr=llir.Mul(threads, segments), data_type=llir.DataType.SIZE_T
                    ),
                    llir.Literal(value=0, data_type=llir.DataType.INT),
                ),
            ),
            llir.Comment("Each thread counts its chunk's entries per segment"),
            self._over(
                chunk,
                zero,
                threads,
                self._chunk_walk(_RelabelledCopyChunkCountPass),
                threads=threads,
                schedule="static, 1",
            ),
            llir.Comment(
                "Each chunk's offset in each segment, and each segment's total"
            ),
            offsets,
            llir.Comment("Prefix sum: the segments' starts"),
            prefix_sum,
            llir.Comment("Each thread stores its chunk's entries"),
            self._over(
                chunk,
                zero,
                threads,
                self._chunk_walk(_RelabelledCopyChunkFillPass),
                threads=threads,
                schedule="static, 1",
            ),
            llir.FunctionCallStmt(
                name=f"{positions.name}.pop_back",
                args=[],
                result_storage=self._position_storage(STORAGE_WRITE),
            ),
        ]
        return [
            llir.Comment(
                f"Threads: one per {RELABELLED_COPY_ENTRIES_PER_THREAD} entries, at most "
                "entries / segments"
            ),
            *self._thread_count(cap_by_segments=True),
            llir.IfThenElse(
                cond=llir.BinOp(op=">", left=threads, right=one),
                then_body=several,
                else_body=serial,
            ),
        ]

    # -- two or more compressed levels on several threads -----------------------

    def _record_chunk(self, number: str) -> Tuple[llir.Var, llir.Var]:
        """``[low, high)``: chunk ``t``'s even share of the records."""

        return self._int64(f"low{number}"), self._int64(f"high{number}")

    def _record_chunk_inits(self, number: str) -> List[llir.Stmt]:
        nnz = llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64)
        threads = self._int64("threads")
        chunk = self._chunk()
        one = llir.Literal(1, data_type=llir.DataType.INT64)
        low, high = self._record_chunk(number)
        return [
            llir.VarInit(
                var=low,
                value=llir.BinOp(op="/", left=llir.Mul(chunk, nnz), right=threads),
            ),
            llir.VarInit(
                var=high,
                value=llir.BinOp(
                    op="/", left=llir.Mul(llir.Add(chunk, one), nnz), right=threads
                ),
            ),
        ]

    def _parallel_radix_passes(
        self,
        number: int,
        label: str,
        largest: llir.Var,
        key: Callable[[llir.Expr], llir.Expr],
    ) -> List[llir.Stmt]:
        """The stable passes over one key on several threads.

        Per digit: each thread counts its even share of the records per bucket
        into its own row of ``histogram``; the rows become offsets bucket by
        bucket and, inside a bucket, chunk by chunk; each thread then moves its
        records to its offsets in order.  A bucket's records keep their order,
        so every pass is stable, as on one thread.
        """

        name = self.result_decl.name
        threads = self._int64("threads")
        chunk = self._chunk()
        bits = self._int64(f"bits{number}")
        shift = self._int64(f"shift{number}")
        digit_bits = self._int64("digit_bits")
        buckets = self._int64(f"buckets{number}")
        mask = self._int64("digit_mask")
        histogram = llir.Var(
            name=f"{name}_histogram", type=llir.DataType.STD_VECTOR_INT
        )
        e = self._int64(f"e{number}")
        held = self._int64(f"d{number}")
        to = self._int64(f"to{number}")
        cell = self._int64(f"cell{number}")
        here = self._int64(f"here{number}")
        offset = self._int64(f"offset{number}")
        bucket = self._int64(f"v{number}")
        other = self._int64(f"u{number}")
        zero = llir.Literal(0, data_type=llir.DataType.INT64)
        one = llir.Literal(1, data_type=llir.DataType.INT64)
        low, high = self._record_chunk(str(number))

        def digit(at: llir.Expr) -> llir.Expr:
            return llir.BinOp(
                op="&",
                left=llir.BinOp(op=">>", left=key(at), right=shift),
                right=mask,
            )

        def chunk_cell() -> llir.Expr:
            return llir.Add(llir.Mul(chunk, buckets), held)

        moves: List[llir.Stmt] = [
            llir.VarInit(var=held, value=digit(e)),
            llir.VarInit(var=cell, value=chunk_cell()),
            llir.VarInit(var=to, value=llir.ArrayAccess(array=histogram, index=cell)),
            llir.Assign(
                var=llir.ArrayAccess(array=histogram, index=cell),
                value=llir.Literal(1),
                op=llir.AssignOp.ADD_ASSIGN,
            ),
        ]
        for field in self._record_fields():
            moves.append(
                llir.Assign(
                    var=llir.ArrayAccess(array=self._rec(field, "b"), index=to),
                    value=llir.ArrayAccess(array=self._rec(field), index=e),
                )
            )
        counting = self._over(
            chunk,
            zero,
            threads,
            [
                *self._record_chunk_inits(str(number)),
                self._over(
                    e,
                    low,
                    high,
                    [
                        llir.VarInit(var=held, value=digit(e)),
                        llir.Assign(
                            var=llir.ArrayAccess(array=histogram, index=chunk_cell()),
                            value=llir.Literal(1),
                            op=llir.AssignOp.ADD_ASSIGN,
                        ),
                    ],
                ),
            ],
            threads=threads,
            schedule="static, 1",
        )
        offsets = [
            llir.VarInit(var=offset, value=zero),
            self._over(
                bucket,
                zero,
                buckets,
                [
                    self._over(
                        other,
                        zero,
                        threads,
                        [
                            llir.VarInit(
                                var=cell,
                                value=llir.Add(llir.Mul(other, buckets), bucket),
                            ),
                            llir.VarInit(
                                var=here,
                                value=llir.ArrayAccess(array=histogram, index=cell),
                            ),
                            llir.Assign(
                                var=llir.ArrayAccess(array=histogram, index=cell),
                                value=offset,
                            ),
                            llir.Assign(
                                var=offset, value=here, op=llir.AssignOp.ADD_ASSIGN
                            ),
                        ],
                    )
                ],
            ),
        ]
        scattering = self._over(
            chunk,
            zero,
            threads,
            [
                *self._record_chunk_inits(str(number)),
                self._over(e, low, high, moves),
            ],
            threads=threads,
            schedule="static, 1",
        )
        swaps: List[llir.Stmt] = [
            llir.FunctionCallStmt(
                name=f"{self._rec(field).name}.swap", args=[self._rec(field, "b")]
            )
            for field in self._record_fields()
        ]
        return [
            llir.Comment(
                f"Sort by {label}: one counting pass per digit, on every thread"
            ),
            llir.VarInit(var=bits, value=zero),
            llir.WhileLoop(
                cond=llir.BinOp(
                    op=">",
                    left=llir.BinOp(op=">>", left=largest, right=bits),
                    right=llir.Literal(0),
                ),
                body=[llir.Increment(var=bits)],
            ),
            llir.ForLoop(
                init=llir.VarInit(var=shift, value=zero),
                cond=llir.BinOp(op="<", left=shift, right=bits),
                update=llir.Assign(
                    var=shift, value=digit_bits, op=llir.AssignOp.ADD_ASSIGN
                ),
                body=[
                    llir.VarInit(
                        var=buckets,
                        value=llir.FunctionCall(
                            name="std::min",
                            args=(
                                llir.Add(mask, one),
                                llir.Add(
                                    llir.BinOp(op=">>", left=largest, right=shift), one
                                ),
                            ),
                        ),
                    ),
                    llir.FunctionCallStmt(
                        name=f"{histogram.name}.assign",
                        args=[
                            llir.Cast(
                                expr=llir.Mul(threads, buckets),
                                data_type=llir.DataType.SIZE_T,
                            ),
                            zero,
                        ],
                    ),
                    counting,
                    *offsets,
                    scattering,
                    *swaps,
                ],
            ),
        ]

    def _parallel_assembly_sweep(self) -> List[llir.Stmt]:
        """Build every compressed level from the sorted records on several threads.

        Two passes over even shares of the records.  The first counts, per
        chunk and level, the records that start a new entry at that level
        (compared with the record before, which may be the previous chunk's
        last); the counts become each chunk's first entry number per level.
        The second recomputes the starts and writes coordinates, the positions
        below each new entry, and the first compressed level's positions: a
        record that starts a segment ``s`` after the previous record's segment
        writes ``pos[s']`` for every segment ``s'`` in between, so every
        segment boundary is written once, by the chunk that crosses it.
        """

        result_name = self.result_decl.name
        dense = self._dense_prefix()
        levels = list(range(dense, len(self.result_decl.levels)))
        threads = self._int64("threads")
        chunk = self._chunk()
        nnz = llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64)
        zero = llir.Literal(0, data_type=llir.DataType.INT64)
        one = llir.Literal(1, data_type=llir.DataType.INT64)
        width = llir.Literal(len(levels), data_type=llir.DataType.INT64)
        starts = llir.Var(
            name=f"{result_name}_level_starts", type=llir.DataType.STD_VECTOR_INT
        )
        e = self._int64("e")
        seg = self._int64("seg")
        low, high = self._record_chunk("s")

        def pos(level: int) -> llir.Var:
            return llir.Var(
                name=f"{result_name}{level}_pos", type=llir.DataType.STD_VECTOR_C_INT
            )

        def crd(level: int) -> llir.Var:
            return llir.Var(
                name=f"{result_name}{level}_crd", type=llir.DataType.STD_VECTOR_C_INT
            )

        def started(level: int) -> llir.Var:
            return llir.Var(
                name=f"{result_name}{level}_starts", type=llir.DataType.BOOL
            )

        def counter(level: int) -> llir.Var:
            return self._int64(f"n{level}")

        def total(level: int) -> llir.Var:
            return self._int64(f"total{level}")

        def coordinate(level: int, at: llir.Expr) -> llir.Expr:
            return llir.ArrayAccess(array=self._rec(str(level)), index=at)

        def segment_of(at: llir.Expr) -> llir.Expr:
            if dense:
                return llir.ArrayAccess(array=self._rec("seg"), index=at)
            return zero

        before = llir.BinOp(op="-", left=e, right=one)
        first = llir.BinOp(op="==", left=e, right=zero)

        def flags() -> List[llir.Stmt]:
            out: List[llir.Stmt] = [llir.VarInit(var=seg, value=segment_of(e))]
            for level in levels:
                differs = llir.BinOp(
                    op="!=", left=coordinate(level, e), right=coordinate(level, before)
                )
                if level == dense:
                    cond: llir.Expr = first
                    if dense:
                        cond = llir.BinOp(
                            op="||",
                            left=cond,
                            right=llir.BinOp(
                                op="!=", left=seg, right=segment_of(before)
                            ),
                        )
                    cond = llir.BinOp(op="||", left=cond, right=differs)
                else:
                    cond = llir.BinOp(op="||", left=started(level - 1), right=differs)
                out.append(llir.VarInit(var=started(level), value=cond))
            return out

        counting_body: List[llir.Stmt] = flags()
        for index, level in enumerate(levels):
            counting_body.append(
                llir.IfThenElse(
                    cond=started(level),
                    then_body=[
                        llir.Assign(
                            var=llir.ArrayAccess(
                                array=starts,
                                index=llir.Add(
                                    llir.Mul(chunk, width),
                                    llir.Literal(index, data_type=llir.DataType.INT64),
                                ),
                            ),
                            value=llir.Literal(1),
                            op=llir.AssignOp.ADD_ASSIGN,
                        )
                    ],
                )
            )
        counting = self._over(
            chunk,
            zero,
            threads,
            [*self._record_chunk_inits("s"), self._over(e, low, high, counting_body)],
            threads=threads,
            schedule="static, 1",
        )
        other = self._int64("u")
        run, cell, here = self._int64("run"), self._int64("cell"), self._int64("here")
        offsets: List[llir.Stmt] = []
        for index, level in enumerate(levels):
            offsets.append(
                llir.VarInit(var=run, value=zero)
                if index == 0
                else llir.Assign(var=run, value=zero)
            )
            offsets.append(
                self._over(
                    other,
                    zero,
                    threads,
                    [
                        llir.VarInit(
                            var=cell,
                            value=llir.Add(
                                llir.Mul(other, width),
                                llir.Literal(index, data_type=llir.DataType.INT64),
                            ),
                        ),
                        llir.VarInit(
                            var=here, value=llir.ArrayAccess(array=starts, index=cell)
                        ),
                        llir.Assign(
                            var=llir.ArrayAccess(array=starts, index=cell), value=run
                        ),
                        llir.Assign(var=run, value=here, op=llir.AssignOp.ADD_ASSIGN),
                    ],
                )
            )
            offsets.append(llir.VarInit(var=total(level), value=run))
        writing_body: List[llir.Stmt] = flags()
        previous_segment = self._int64("prev_seg")
        boundary = self._int64("boundary")
        for level in levels:
            then: List[llir.Stmt] = []
            if level == dense:
                then.append(
                    llir.VarInit(
                        var=previous_segment,
                        value=llir.Select(
                            cond=first,
                            when_true=llir.Literal(-1, data_type=llir.DataType.INT64),
                            when_false=segment_of(before),
                        ),
                    )
                )
                then.append(
                    self._over(
                        boundary,
                        llir.Add(previous_segment, one),
                        llir.Add(seg, one),
                        [
                            llir.Assign(
                                var=llir.ArrayAccess(array=pos(level), index=boundary),
                                value=counter(level),
                                result_storage=self._result_storage(
                                    (RESULT_POS, level, STORAGE_WRITE)
                                ),
                            )
                        ],
                    )
                )
            else:
                then.append(
                    llir.IfThenElse(
                        cond=started(level - 1),
                        then_body=[
                            llir.Assign(
                                var=llir.ArrayAccess(
                                    array=pos(level),
                                    index=llir.BinOp(
                                        op="-", left=counter(level - 1), right=one
                                    ),
                                ),
                                value=counter(level),
                                result_storage=self._result_storage(
                                    (RESULT_POS, level, STORAGE_WRITE)
                                ),
                            )
                        ],
                    )
                )
            then.append(
                llir.Assign(
                    var=llir.ArrayAccess(array=crd(level), index=counter(level)),
                    value=coordinate(level, e),
                    result_storage=self._result_storage(
                        (RESULT_CRD, level, STORAGE_WRITE)
                    ),
                )
            )
            then.append(llir.Increment(var=counter(level)))
            writing_body.append(llir.IfThenElse(cond=started(level), then_body=then))
        writing_body.append(
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}_values", type=llir.DataType.NO_TYPE
                    ),
                    index=e,
                    tensor_access=self._result_metadata(),
                ),
                value=llir.ArrayAccess(array=self._rec("val"), index=e),
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
            )
        )
        counters = [
            llir.VarInit(
                var=counter(level),
                value=llir.ArrayAccess(
                    array=starts,
                    index=llir.Add(
                        llir.Mul(chunk, width),
                        llir.Literal(index, data_type=llir.DataType.INT64),
                    ),
                ),
            )
            for index, level in enumerate(levels)
        ]
        writing = self._over(
            chunk,
            zero,
            threads,
            [
                *self._record_chunk_inits("s"),
                *counters,
                self._over(e, low, high, writing_body),
            ],
            threads=threads,
            schedule="static, 1",
        )
        last_segment = self._int64("last_seg")
        segments = self._extent_product(range(dense))
        closing: List[llir.Stmt] = [
            llir.VarInit(
                var=last_segment,
                value=llir.Select(
                    cond=llir.BinOp(op=">", left=nnz, right=zero),
                    when_true=segment_of(llir.BinOp(op="-", left=nnz, right=one)),
                    when_false=llir.Literal(-1, data_type=llir.DataType.INT64),
                ),
            ),
            self._over(
                boundary,
                llir.Add(last_segment, one),
                llir.Add(segments, one),
                [
                    llir.Assign(
                        var=llir.ArrayAccess(array=pos(dense), index=boundary),
                        value=total(dense),
                        result_storage=self._result_storage(
                            (RESULT_POS, dense, STORAGE_WRITE)
                        ),
                    )
                ],
            ),
        ]
        for level in levels:
            if level > dense:
                closing.append(
                    llir.Assign(
                        var=llir.ArrayAccess(array=pos(level), index=total(level - 1)),
                        value=total(level),
                        result_storage=self._result_storage(
                            (RESULT_POS, level, STORAGE_WRITE)
                        ),
                    )
                )
                closing.append(
                    llir.FunctionCallStmt(
                        name=f"{pos(level).name}.resize",
                        args=[
                            llir.Cast(
                                expr=llir.Add(total(level - 1), one),
                                data_type=llir.DataType.SIZE_T,
                            )
                        ],
                        result_storage=self._result_storage(
                            (RESULT_POS, level, STORAGE_WRITE)
                        ),
                    )
                )
            closing.append(
                llir.FunctionCallStmt(
                    name=f"{crd(level).name}.resize",
                    args=[llir.Cast(expr=total(level), data_type=llir.DataType.SIZE_T)],
                    result_storage=self._result_storage(
                        (RESULT_CRD, level, STORAGE_WRITE)
                    ),
                )
            )
        return [
            llir.Comment(
                "Build each compressed level from the sorted records, on every thread"
            ),
            llir.DirectInit(
                var=starts,
                args=(
                    llir.Cast(
                        expr=llir.Mul(threads, width), data_type=llir.DataType.SIZE_T
                    ),
                    zero,
                ),
            ),
            counting,
            *offsets,
            writing,
            llir.Comment(
                "The first compressed level's positions past the last segment"
            ),
            *closing,
        ]

    def _parallel_sorted_statements(self, serial: List[llir.Stmt]) -> List[llir.Stmt]:
        """The radix sort and sweep on several threads, or ``serial`` on one.

        Steps of :meth:`_sorted_statements`, each on every thread:

        1. the walk, split as in the counting sort (:meth:`_chunk_bounds`),
           writes each entry's record at its own value position (records are
           in walk order, which is storage order) and each chunk's largest key
           values, reduced afterwards;
        2. the radix passes (:meth:`_parallel_radix_passes`);
        3. the sweep (:meth:`_parallel_assembly_sweep`).

        The levels the walk keeps in order are sorted by like the others: the
        one-thread form's run counter is sequential.
        """

        records = _RelabelledCopyChunkRecordPass(
            self.program,
            {symbol: self.shapes[symbol] for symbol in self._input_symbols},
            self.shapes[self.result_symbol],
        )
        name = self.result_decl.name
        nnz = llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64)
        size = llir.Cast(expr=nnz, data_type=llir.DataType.SIZE_T)
        threads = self._int64("threads")
        chunk = self._chunk()
        zero = llir.Literal(0, data_type=llir.DataType.INT64)
        one = llir.Literal(1, data_type=llir.DataType.INT64)
        keys = records._sort_keys()
        bounds = llir.Var(name=f"{name}_bounds", type=llir.DataType.STD_VECTOR_INT)
        maxima = llir.Var(name=f"{name}_maxima", type=llir.DataType.STD_VECTOR_INT)
        width = llir.Literal(len(keys), data_type=llir.DataType.INT64)
        several: List[llir.Stmt] = [*self._chunk_bounds()]
        several.append(
            llir.Comment("Records of the walked entries: current and scratch buffers")
        )
        for field in records._record_fields():
            for buffer in ("a", "b"):
                several.append(
                    llir.DirectInit(var=records._rec(field, buffer), args=(size,))
                )
        several.append(
            llir.DirectInit(
                var=maxima,
                args=(
                    llir.Cast(
                        expr=llir.Mul(threads, width), data_type=llir.DataType.SIZE_T
                    ),
                    zero,
                ),
            )
        )
        walk_body: List[llir.Stmt] = [
            llir.VarInit(
                var=self._int64("entry"),
                value=self._first_entry(llir.ArrayAccess(array=bounds, index=chunk)),
            )
        ]
        for _, largest, _ in keys:
            walk_body.append(llir.VarInit(var=largest, value=zero))
        walk_body.extend(self._chunk_walk(_RelabelledCopyChunkRecordPass))
        for index, (_, largest, _) in enumerate(keys):
            walk_body.append(
                llir.Assign(
                    var=llir.ArrayAccess(
                        array=maxima,
                        index=llir.Add(
                            llir.Mul(chunk, width),
                            llir.Literal(index, data_type=llir.DataType.INT64),
                        ),
                    ),
                    value=largest,
                )
            )
        several.append(llir.Comment("Each thread walks its chunk into records"))
        several.append(
            self._over(
                chunk, zero, threads, walk_body, threads=threads, schedule="static, 1"
            )
        )
        for index, (_, largest, _) in enumerate(keys):
            several.append(llir.VarInit(var=largest, value=zero))
            several.append(
                self._over(
                    chunk,
                    zero,
                    threads,
                    [
                        llir.Assign(
                            var=largest,
                            value=llir.FunctionCall(
                                name="std::max<int64_t>",
                                args=(
                                    largest,
                                    llir.ArrayAccess(
                                        array=maxima,
                                        index=llir.Add(
                                            llir.Mul(chunk, width),
                                            llir.Literal(
                                                index, data_type=llir.DataType.INT64
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        )
                    ],
                )
            )
        several.extend(self._digit_statements())
        several.append(
            llir.DirectInit(
                var=llir.Var(
                    name=f"{name}_histogram", type=llir.DataType.STD_VECTOR_INT
                ),
                args=(llir.Literal(value=0, data_type=llir.DataType.SIZE_T),),
            )
        )
        for number, (label, largest, key) in enumerate(keys):
            several.extend(records._parallel_radix_passes(number, label, largest, key))
        several.extend(records._parallel_assembly_sweep())
        return [
            llir.Comment(
                f"Threads: one per {RELABELLED_COPY_ENTRIES_PER_THREAD} entries"
            ),
            *self._thread_count(cap_by_segments=False),
            llir.IfThenElse(
                cond=llir.BinOp(op=">", left=threads, right=one),
                then_body=several,
                else_body=serial,
            ),
        ]

    # -- two or more compressed levels: radix sort, then one assembly sweep ----

    def _sorts(self) -> bool:
        """Whether the result has more than one compressed level.

        One compressed level is built by the counting sort above, straight into
        the result's arrays.  More need the entries in the result's
        lexicographic order before any level can be assembled; they are sorted
        first (:meth:`_sorted_statements`).
        """

        return self._dense_prefix() < len(self.result_decl.levels) - 1

    def _dense_prefix(self) -> int:
        """``a``: the number of dense result levels above the compressed ones."""

        dense = 0
        for level in self.result_decl.levels:
            if level.kind is not LevelKind.DENSE:
                break
            dense += 1
        return dense

    def _source_levels(self) -> List[int]:
        """For each result level, the input level whose coordinate it holds.

        The loops walk the input's levels in its storage order, so a loop's
        position is the input level it walks.
        """

        return [
            self.loop_positions[self._index_of(index, "an appended coordinate")]
            for index in self._result_storage_indices()
        ]

    def _kept_prefix(self) -> int:
        """``p``: the leading result levels that hold the input's leading levels.

        The walk visits the entries grouped by those coordinates already.
        """

        kept = 0
        for level, source in enumerate(self._source_levels()):
            if source != level:
                break
            kept += 1
        return kept

    def _sorted_suffix_start(self) -> int:
        """``m``: where the trailing result levels in the input's relative order start.

        Entries that agree on the result's coordinates above ``m`` arrive in
        the input's storage order, which orders them by the levels from ``m``
        on: those levels never need a sorting pass, because every pass is
        stable.
        """

        sources = self._source_levels()
        start = len(sources) - 1
        while start > 0 and sources[start - 1] < sources[start]:
            start -= 1
        return start

    def _rec(self, field: str, buffer: str = "a") -> llir.Var:
        """One array of the records' current (``a``) or scratch (``b``) buffer."""

        name = self.result_decl.name
        types = {
            "seg": llir.DataType.STD_VECTOR_INT,
            "run": llir.DataType.STD_VECTOR_INT,
        }
        if field == "val":
            vector = _SCALAR_TO_VECTOR[self.result_decl.dtype]
        else:
            vector = types.get(field, llir.DataType.STD_VECTOR_C_INT)
        return llir.Var(name=f"{name}_rec_{field}_{buffer}", type=vector)

    def _record_fields(self) -> List[str]:
        """The arrays a record is made of.

        The flattened dense coordinates (``seg``) when there are dense levels,
        each compressed level's coordinate, the value, and the index of the run
        of the kept prefix the entry arrived in (``run``) when there is one.
        """

        fields = ["seg"] if self._dense_prefix() > 0 else []
        fields.extend(
            str(level)
            for level in range(self._dense_prefix(), len(self.result_decl.levels))
        )
        fields.append("val")
        if self._kept_prefix() > 0:
            fields.append("run")
        return fields

    def _int64(self, name: str) -> llir.Var:
        return llir.Var(
            name=f"{self.result_decl.name}_{name}", type=llir.DataType.INT64
        )

    def _flattened(self, levels: Sequence[int]) -> llir.Expr:
        """The coordinates of dense result ``levels``, flattened row-major."""

        result_name = self.result_decl.name
        names = self._appended_names()
        flat: llir.Expr = llir.Cast(
            expr=llir.Var(name=names[levels[0]], type=llir.DataType.INT64),
            data_type=llir.DataType.INT64,
        )
        for level in levels[1:]:
            flat = llir.Add(
                llir.Mul(
                    flat,
                    llir.Var(
                        name=f"{result_name}{level}_size", type=llir.DataType.INT64
                    ),
                ),
                llir.Var(name=names[level], type=llir.DataType.INT64),
            )
        return flat

    def _extent_product(self, levels: Sequence[int]) -> llir.Expr:
        result_name = self.result_decl.name
        product: llir.Expr = llir.Literal(1, data_type=llir.DataType.INT64)
        for level in levels:
            product = llir.Mul(
                product,
                llir.Var(name=f"{result_name}{level}_size", type=llir.DataType.INT64),
            )
        return product

    def _sort_keys(
        self,
    ) -> List[Tuple[str, llir.Var, Callable[[llir.Expr], llir.Expr]]]:
        """The keys of the stable radix sort, least significant first.

        Each is ``(label, largest value, key of record e)``.  The keys are the
        result levels from the kept prefix ``p`` to ``m``: each compressed one
        alone, the dense ones together as their flattened coordinates (their
        product is at most the first compressed level's segment count, which
        its positions already hold).  Then, when the walk keeps a prefix, the
        prefix's run index: the passes above regroup the entries, and one
        stable pass on the run restores the walk's grouping.  The run is the
        global form of keeping the prefix; sorting inside each run instead is
        a second form, to be added beside this one where the grid shows it
        faster.
        """

        dense = self._dense_prefix()
        kept = self._kept_prefix()
        start = self._sorted_suffix_start()
        keys: List[Tuple[str, llir.Var, Callable[[llir.Expr], llir.Expr]]] = []
        for level in reversed(range(max(kept, dense), start)):

            def coordinate(e: llir.Expr, level: int = level) -> llir.Expr:
                return llir.Cast(
                    expr=llir.ArrayAccess(array=self._rec(str(level)), index=e),
                    data_type=llir.DataType.INT64,
                )

            keys.append((f"level {level}", self._int64(f"max{level}"), coordinate))
        middle = list(range(kept, min(dense, start)))
        if middle:
            inner = list(range(middle[-1] + 1, dense))
            span = self._extent_product(middle)
            below = self._extent_product(inner)

            def flattened(e: llir.Expr) -> llir.Expr:
                seg: llir.Expr = llir.ArrayAccess(array=self._rec("seg"), index=e)
                if inner:
                    seg = llir.BinOp(op="/", left=seg, right=below)
                return llir.BinOp(op="%", left=seg, right=span)

            keys.append(
                (
                    f"dense levels {middle[0]} to {middle[-1]}",
                    self._int64("maxdense"),
                    flattened,
                )
            )
        if kept:

            def run(e: llir.Expr) -> llir.Expr:
                return llir.ArrayAccess(array=self._rec("run"), index=e)

            keys.append(("the kept prefix's run", self._int64("run"), run))
        return keys

    def _sorted_level_indices(self) -> List[llir.Stmt]:
        """The compressed levels' arrays, sized before the sweep that fills them.

        The first compressed level's positions hold one count per segment, two
        slots for nothing else; every array below it is sized for the largest
        it can be (one entry per record) and cut to its count after the sweep.
        Declared with sizes, so the dynamic-vector pass leaves the indexed
        stores alone.
        """

        result_name = self.result_decl.name
        dense = self._dense_prefix()
        nnz = llir.Cast(
            expr=llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64),
            data_type=llir.DataType.SIZE_T,
        )
        statements: List[llir.Stmt] = []
        for level in range(dense, len(self.result_decl.levels)):
            size: llir.Expr = (
                llir.Cast(
                    expr=self._extent_product(range(dense)),
                    data_type=llir.DataType.SIZE_T,
                )
                if level == dense
                else nnz
            )
            statements.append(
                llir.DirectInit(
                    var=llir.Var(
                        name=f"{result_name}{level}_pos",
                        type=llir.DataType.STD_VECTOR_C_INT,
                    ),
                    args=(
                        llir.Add(
                            size, llir.Literal(value=1, data_type=llir.DataType.INT)
                        ),
                        llir.Literal(value=0, data_type=llir.DataType.INT),
                    ),
                )
            )
            statements.append(
                llir.DirectInit(
                    var=llir.Var(
                        name=f"{result_name}{level}_crd",
                        type=llir.DataType.STD_VECTOR_C_INT,
                    ),
                    args=(nnz,),
                )
            )
        return statements

    def _record_leaf(self) -> List[llir.Stmt]:
        """Write the entry's record at the next free slot, and track the keys' maxima."""

        names = self._appended_names()
        dense = self._dense_prefix()
        kept = self._kept_prefix()
        start = self._sorted_suffix_start()
        entry = self._int64("entry")
        statements: List[llir.Stmt] = []
        if kept:
            differs: llir.Expr = llir.BinOp(op="==", left=entry, right=llir.Literal(0))
            for level in range(kept):
                differs = llir.BinOp(
                    op="||",
                    left=differs,
                    right=llir.BinOp(
                        op="!=",
                        left=llir.Var(name=names[level], type=llir.DataType.INT64),
                        right=self._int64(f"prev{level}"),
                    ),
                )
            statements.append(
                llir.IfThenElse(
                    cond=differs,
                    then_body=[
                        llir.Assign(
                            var=self._int64("run"),
                            value=llir.Literal(1),
                            op=llir.AssignOp.ADD_ASSIGN,
                        ),
                        *(
                            llir.Assign(
                                var=self._int64(f"prev{level}"),
                                value=llir.Var(
                                    name=names[level], type=llir.DataType.INT64
                                ),
                            )
                            for level in range(kept)
                        ),
                    ],
                )
            )
            statements.append(
                llir.Assign(
                    var=llir.ArrayAccess(array=self._rec("run"), index=entry),
                    value=self._int64("run"),
                )
            )
        if dense:
            statements.append(
                llir.Assign(
                    var=llir.ArrayAccess(array=self._rec("seg"), index=entry),
                    value=self._flattened(list(range(dense))),
                )
            )
        for level in range(dense, len(names)):
            statements.append(
                llir.Assign(
                    var=llir.ArrayAccess(array=self._rec(str(level)), index=entry),
                    value=llir.Var(name=names[level], type=llir.DataType.INT64),
                )
            )
            if max(kept, dense) <= level < start:
                largest = self._int64(f"max{level}")
                statements.append(
                    llir.Assign(
                        var=largest,
                        value=llir.FunctionCall(
                            name="std::max",
                            args=(
                                largest,
                                llir.Cast(
                                    expr=llir.Var(
                                        name=names[level], type=llir.DataType.INT64
                                    ),
                                    data_type=llir.DataType.INT64,
                                ),
                            ),
                        ),
                    )
                )
        middle = list(range(kept, min(dense, start)))
        if middle:
            largest = self._int64("maxdense")
            statements.append(
                llir.Assign(
                    var=largest,
                    value=llir.FunctionCall(
                        name="std::max", args=(largest, self._flattened(middle))
                    ),
                )
            )
        statements.append(
            llir.Assign(
                var=llir.ArrayAccess(array=self._rec("val"), index=entry),
                value=self._lower_value(cast(AppendEntry, self.leaf).value),
            )
        )
        statements.append(llir.Increment(var=entry))
        return statements

    def _radix_passes(
        self,
        number: int,
        label: str,
        largest: llir.Var,
        key: Callable[[llir.Expr], llir.Expr],
    ) -> List[llir.Stmt]:
        """The stable passes over one key: one counting pass per digit.

        The key's bit width comes from its largest value, so digits that are
        zero in every record are never passed over; a key no wider than a digit
        is one pass with the whole key as the digit.
        """

        result_name = self.result_decl.name
        bits = self._int64(f"bits{number}")
        shift = self._int64(f"shift{number}")
        digit_bits = self._int64("digit_bits")
        buckets = self._int64(f"buckets{number}")
        count = llir.Var(name=f"{result_name}_count", type=llir.DataType.STD_VECTOR_INT)
        nnz = llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64)
        mask = self._int64("digit_mask")
        e = self._int64(f"e{number}")
        bucket = self._int64(f"v{number}")

        def digit(at: llir.Expr) -> llir.Expr:
            return llir.BinOp(
                op="&",
                left=llir.BinOp(op=">>", left=key(at), right=shift),
                right=mask,
            )

        # The digit is bound to a local first: an index expression may only
        # use arithmetic operators.
        held = self._int64(f"d{number}")
        to = self._int64(f"to{number}")
        moves: List[llir.Stmt] = [
            llir.VarInit(var=held, value=digit(e)),
            llir.VarInit(var=to, value=llir.ArrayAccess(array=count, index=held)),
            llir.Assign(
                var=llir.ArrayAccess(array=count, index=held),
                value=llir.Literal(1),
                op=llir.AssignOp.ADD_ASSIGN,
            ),
        ]
        for field in self._record_fields():
            moves.append(
                llir.Assign(
                    var=llir.ArrayAccess(array=self._rec(field, "b"), index=to),
                    value=llir.ArrayAccess(array=self._rec(field), index=e),
                )
            )
        swaps: List[llir.Stmt] = [
            llir.FunctionCallStmt(
                name=f"{self._rec(field).name}.swap", args=[self._rec(field, "b")]
            )
            for field in self._record_fields()
        ]

        def over_records(var: llir.Var, body: List[llir.Stmt]) -> llir.ForLoop:
            return llir.ForLoop(
                init=llir.VarInit(
                    var=var, value=llir.Literal(0, data_type=llir.DataType.INT64)
                ),
                cond=llir.BinOp(op="<", left=var, right=nnz),
                update=llir.Increment(var=var),
                body=body,
            )

        return [
            llir.Comment(f"Sort by {label}: one counting pass per digit"),
            llir.VarInit(
                var=bits, value=llir.Literal(0, data_type=llir.DataType.INT64)
            ),
            llir.WhileLoop(
                cond=llir.BinOp(
                    op=">",
                    left=llir.BinOp(op=">>", left=largest, right=bits),
                    right=llir.Literal(0),
                ),
                body=[llir.Increment(var=bits)],
            ),
            llir.ForLoop(
                init=llir.VarInit(
                    var=shift, value=llir.Literal(0, data_type=llir.DataType.INT64)
                ),
                cond=llir.BinOp(op="<", left=shift, right=bits),
                update=llir.Assign(
                    var=shift, value=digit_bits, op=llir.AssignOp.ADD_ASSIGN
                ),
                body=[
                    llir.VarInit(
                        var=buckets,
                        value=llir.FunctionCall(
                            name="std::min",
                            args=(
                                llir.Add(
                                    mask, llir.Literal(1, data_type=llir.DataType.INT64)
                                ),
                                llir.Add(
                                    llir.BinOp(op=">>", left=largest, right=shift),
                                    llir.Literal(1, data_type=llir.DataType.INT64),
                                ),
                            ),
                        ),
                    ),
                    llir.FunctionCallStmt(
                        name=f"{count.name}.assign",
                        args=[
                            llir.Cast(
                                expr=llir.Add(buckets, llir.Literal(1)),
                                data_type=llir.DataType.SIZE_T,
                            ),
                            llir.Literal(0, data_type=llir.DataType.INT64),
                        ],
                    ),
                    over_records(
                        e,
                        [
                            llir.VarInit(var=held, value=digit(e)),
                            llir.Assign(
                                var=llir.ArrayAccess(
                                    array=count,
                                    index=llir.Add(held, llir.Literal(1)),
                                ),
                                value=llir.Literal(1),
                                op=llir.AssignOp.ADD_ASSIGN,
                            ),
                        ],
                    ),
                    llir.ForLoop(
                        init=llir.VarInit(
                            var=bucket,
                            value=llir.Literal(1, data_type=llir.DataType.INT64),
                        ),
                        cond=llir.BinOp(
                            op="<",
                            left=bucket,
                            right=llir.Add(buckets, llir.Literal(1)),
                        ),
                        update=llir.Increment(var=bucket),
                        body=[
                            llir.Assign(
                                var=llir.ArrayAccess(array=count, index=bucket),
                                value=llir.ArrayAccess(
                                    array=count,
                                    index=llir.BinOp(
                                        op="-", left=bucket, right=llir.Literal(1)
                                    ),
                                ),
                                op=llir.AssignOp.ADD_ASSIGN,
                            )
                        ],
                    ),
                    over_records(e, moves),
                    *swaps,
                ],
            ),
        ]

    def _assembly_sweep(self) -> List[llir.Stmt]:
        """Build every compressed level from the sorted records in one sweep.

        A record starts a new entry at a compressed level when it differs from
        the record before it at that level or above.  The first compressed
        level counts its entries per segment, prefix-summed afterwards; each
        level below records, when the level above starts an entry, where that
        entry's children begin.  Every record is an entry of the last level.
        """

        result_name = self.result_decl.name
        dense = self._dense_prefix()
        levels = list(range(dense, len(self.result_decl.levels)))
        e = self._int64("e")
        nnz = llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64)
        seg = self._int64("seg")
        prev_seg = self._int64("prev_seg")

        def pos(level: int) -> llir.Var:
            return llir.Var(
                name=f"{result_name}{level}_pos", type=llir.DataType.STD_VECTOR_C_INT
            )

        def crd(level: int) -> llir.Var:
            return llir.Var(
                name=f"{result_name}{level}_crd", type=llir.DataType.STD_VECTOR_C_INT
            )

        def started(level: int) -> llir.Var:
            return llir.Var(
                name=f"{result_name}{level}_starts", type=llir.DataType.BOOL
            )

        def counter(level: int) -> llir.Var:
            return self._int64(f"n{level}")

        def previous(level: int) -> llir.Var:
            return self._int64(f"prev_crd{level}")

        def coordinate(level: int) -> llir.Expr:
            return llir.ArrayAccess(array=self._rec(str(level)), index=e)

        setup: List[llir.Stmt] = [
            llir.VarInit(
                var=prev_seg, value=llir.Literal(-1, data_type=llir.DataType.INT64)
            )
        ]
        for level in levels:
            setup.append(
                llir.VarInit(
                    var=counter(level),
                    value=llir.Literal(0, data_type=llir.DataType.INT64),
                )
            )
            setup.append(
                llir.VarInit(
                    var=previous(level),
                    value=llir.Literal(-1, data_type=llir.DataType.INT64),
                )
            )
        body: List[llir.Stmt] = [
            llir.VarInit(
                var=seg,
                value=(
                    llir.ArrayAccess(array=self._rec("seg"), index=e)
                    if dense
                    else llir.Literal(0, data_type=llir.DataType.INT64)
                ),
            )
        ]
        for level in levels:
            if level == dense:
                starts: llir.Expr = llir.BinOp(
                    op="||",
                    left=llir.BinOp(
                        op="||",
                        left=llir.BinOp(op="==", left=e, right=llir.Literal(0)),
                        right=llir.BinOp(op="!=", left=seg, right=prev_seg),
                    ),
                    right=llir.BinOp(
                        op="!=", left=coordinate(level), right=previous(level)
                    ),
                )
            else:
                starts = llir.BinOp(
                    op="||",
                    left=started(level - 1),
                    right=llir.BinOp(
                        op="!=", left=coordinate(level), right=previous(level)
                    ),
                )
            body.append(llir.VarInit(var=started(level), value=starts))
            then: List[llir.Stmt] = []
            if level == dense:
                then.append(
                    llir.Assign(
                        var=llir.ArrayAccess(
                            array=pos(level), index=llir.Add(seg, llir.Literal(1))
                        ),
                        value=llir.Literal(1),
                        op=llir.AssignOp.ADD_ASSIGN,
                        result_storage=self._result_storage(
                            (RESULT_POS, level, STORAGE_WRITE),
                            (RESULT_POS, level, STORAGE_READ),
                        ),
                    )
                )
            else:
                then.append(
                    llir.IfThenElse(
                        cond=started(level - 1),
                        then_body=[
                            llir.Assign(
                                var=llir.ArrayAccess(
                                    array=pos(level),
                                    index=llir.BinOp(
                                        op="-",
                                        left=counter(level - 1),
                                        right=llir.Literal(1),
                                    ),
                                ),
                                value=counter(level),
                                result_storage=self._result_storage(
                                    (RESULT_POS, level, STORAGE_WRITE)
                                ),
                            )
                        ],
                    )
                )
            then.append(
                llir.Assign(
                    var=llir.ArrayAccess(array=crd(level), index=counter(level)),
                    value=coordinate(level),
                    result_storage=self._result_storage(
                        (RESULT_CRD, level, STORAGE_WRITE)
                    ),
                )
            )
            then.append(llir.Increment(var=counter(level)))
            body.append(llir.IfThenElse(cond=started(level), then_body=then))
        body.append(
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}_values", type=llir.DataType.NO_TYPE
                    ),
                    index=e,
                    tensor_access=self._result_metadata(),
                ),
                value=llir.ArrayAccess(array=self._rec("val"), index=e),
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
            )
        )
        body.append(llir.Assign(var=prev_seg, value=seg))
        for level in levels:
            body.append(
                llir.Assign(
                    var=previous(level),
                    value=llir.Cast(
                        expr=coordinate(level), data_type=llir.DataType.INT64
                    ),
                )
            )
        sweep = llir.ForLoop(
            init=llir.VarInit(
                var=e, value=llir.Literal(0, data_type=llir.DataType.INT64)
            ),
            cond=llir.BinOp(op="<", left=e, right=nnz),
            update=llir.Increment(var=e),
            body=body,
        )
        segment = self._int64("segment")
        segments = self._extent_product(range(dense))
        prefix_sum = llir.ForLoop(
            init=llir.VarInit(
                var=segment, value=llir.Literal(1, data_type=llir.DataType.INT64)
            ),
            cond=llir.BinOp(
                op="<", left=segment, right=llir.Add(segments, llir.Literal(1))
            ),
            update=llir.Increment(var=segment),
            body=[
                llir.Assign(
                    var=llir.ArrayAccess(array=pos(dense), index=segment),
                    value=llir.ArrayAccess(
                        array=pos(dense),
                        index=llir.BinOp(op="-", left=segment, right=llir.Literal(1)),
                    ),
                    op=llir.AssignOp.ADD_ASSIGN,
                    result_storage=self._result_storage(
                        (RESULT_POS, dense, STORAGE_WRITE),
                        (RESULT_POS, dense, STORAGE_READ),
                    ),
                )
            ],
        )
        prefix_sum.scorch_index_var = segment.name
        closing: List[llir.Stmt] = [prefix_sum]
        for level in levels:
            if level > dense:
                closing.append(
                    llir.Assign(
                        var=llir.ArrayAccess(
                            array=pos(level), index=counter(level - 1)
                        ),
                        value=counter(level),
                        result_storage=self._result_storage(
                            (RESULT_POS, level, STORAGE_WRITE)
                        ),
                    )
                )
                closing.append(
                    llir.FunctionCallStmt(
                        name=f"{pos(level).name}.resize",
                        args=[
                            llir.Cast(
                                expr=llir.Add(counter(level - 1), llir.Literal(1)),
                                data_type=llir.DataType.SIZE_T,
                            )
                        ],
                        result_storage=self._result_storage(
                            (RESULT_POS, level, STORAGE_WRITE)
                        ),
                    )
                )
            closing.append(
                llir.FunctionCallStmt(
                    name=f"{crd(level).name}.resize",
                    args=[
                        llir.Cast(expr=counter(level), data_type=llir.DataType.SIZE_T)
                    ],
                    result_storage=self._result_storage(
                        (RESULT_CRD, level, STORAGE_WRITE)
                    ),
                )
            )
        return [
            llir.Comment("Build each compressed level from the sorted records"),
            *setup,
            sweep,
            llir.BlankLine(),
            llir.Comment("Prefix sum: the first compressed level's segment starts"),
            *closing,
        ]

    def _sorted_statements(self) -> List[llir.Stmt]:
        """Walk the input into records, radix-sort them, and assemble the levels.

        1. Walk the input once in its storage order, writing each entry's
           record (:meth:`_record_fields`) and the largest value of every key.
        2. A stable least-significant-digit radix sort over the keys
           (:meth:`_sort_keys`), one counting pass per digit of
           ``bit_width(entries)`` bits, at most
           :data:`RELABELLED_COPY_DIGIT_BITS_MAX`: count, prefix-sum,
           scatter into the scratch buffer, swap.
        3. One sweep over the sorted records builds every compressed level
           (:meth:`_assembly_sweep`).

        Linear in the entries times the passes, plus the segments; no hashing
        and no comparison sort.
        """

        result_name = self.result_decl.name
        nnz = llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64)
        size = llir.Cast(expr=nnz, data_type=llir.DataType.SIZE_T)
        statements: List[llir.Stmt] = [
            llir.Comment("Records of the walked entries: current and scratch buffers")
        ]
        for field in self._record_fields():
            for buffer in ("a", "b"):
                statements.append(
                    llir.DirectInit(var=self._rec(field, buffer), args=(size,))
                )
        statements.append(
            llir.VarInit(
                var=self._int64("entry"),
                value=llir.Literal(0, data_type=llir.DataType.INT64),
            )
        )
        if self._kept_prefix():
            statements.append(
                llir.VarInit(
                    var=self._int64("run"),
                    value=llir.Literal(-1, data_type=llir.DataType.INT64),
                )
            )
            for level in range(self._kept_prefix()):
                statements.append(
                    llir.VarInit(
                        var=self._int64(f"prev{level}"),
                        value=llir.Literal(-1, data_type=llir.DataType.INT64),
                    )
                )
        keys = self._sort_keys()
        for _, largest, _ in keys:
            if largest.name != self._int64("run").name:
                statements.append(
                    llir.VarInit(
                        var=largest,
                        value=llir.Literal(0, data_type=llir.DataType.INT64),
                    )
                )
        statements.append(llir.Comment("Walk the input in its storage order"))
        statements.extend(self._walk())
        statements.append(llir.BlankLine())
        statements.extend(self._digit_statements())
        statements.append(
            llir.DirectInit(
                var=llir.Var(
                    name=f"{result_name}_count", type=llir.DataType.STD_VECTOR_INT
                ),
                args=(llir.Literal(value=0, data_type=llir.DataType.SIZE_T),),
            )
        )
        for number, (label, largest, key) in enumerate(keys):
            statements.extend(self._radix_passes(number, label, largest, key))
        statements.append(llir.BlankLine())
        statements.extend(self._assembly_sweep())
        return statements

    def _digit_statements(self) -> List[llir.Stmt]:
        """``digit_bits`` and ``digit_mask``: digits of ``bit_width(entries)`` bits.

        At most :data:`RELABELLED_COPY_DIGIT_BITS_MAX`.
        """

        nnz = llir.Var(name=self._entry_count_name(), type=llir.DataType.INT64)
        digit_bits = self._int64("digit_bits")
        statements: List[llir.Stmt] = [
            llir.Comment(
                f"Digits of bit_width(entries) bits, at most {RELABELLED_COPY_DIGIT_BITS_MAX}"
            )
        ]
        statements.append(
            llir.VarInit(
                var=digit_bits, value=llir.Literal(1, data_type=llir.DataType.INT64)
            )
        )
        statements.append(
            llir.WhileLoop(
                cond=llir.BinOp(
                    op="&&",
                    left=llir.BinOp(
                        op="<",
                        left=digit_bits,
                        right=llir.Literal(
                            RELABELLED_COPY_DIGIT_BITS_MAX,
                            data_type=llir.DataType.INT64,
                        ),
                    ),
                    right=llir.BinOp(
                        op=">",
                        left=llir.BinOp(op=">>", left=nnz, right=digit_bits),
                        right=llir.Literal(0),
                    ),
                ),
                body=[llir.Increment(var=digit_bits)],
            )
        )
        statements.append(
            llir.VarInit(
                var=self._int64("digit_mask"),
                value=llir.BinOp(
                    op="-",
                    left=llir.BinOp(
                        op="<<",
                        left=llir.Literal(1, data_type=llir.DataType.INT64),
                        right=digit_bits,
                    ),
                    right=llir.Literal(1),
                ),
            )
        )
        return statements


class _RelabelledCopyChunkCountPass(_RelabelledCopyAssemblyLowering):
    """The first walk of the parallel counting sort: each chunk counts into its row."""

    def _lower_leaf(self) -> List[llir.Stmt]:
        return self._chunk_count_leaf()


class _RelabelledCopyChunkFillPass(_RelabelledCopyAssemblyLowering):
    """The second walk of the parallel counting sort: each chunk stores its entries."""

    def _lower_leaf(self) -> List[llir.Stmt]:
        return self._chunk_fill_leaf()


class _RelabelledCopyChunkRecordPass(_RelabelledCopyAssemblyLowering):
    """The records walk of the parallel radix sort, and its sort keys.

    It keeps no prefix: the one-thread form numbers the runs of the kept
    prefix with a counter carried from entry to entry, which chunks walked at
    once cannot share.  The prefix's levels are sorted by like the others.
    """

    def _kept_prefix(self) -> int:
        return 0


class _RelabelledCopyCountPass(_RelabelledCopyAssemblyLowering):
    """The first walk of :class:`_RelabelledCopyAssemblyLowering`: it counts.

    A separate, separately sealed lowering of the same program rather than a
    mode of the first, because a target's state is fixed when it is built; its
    only difference is the leaf.
    """

    def _lower_leaf(self) -> List[llir.Stmt]:
        return self._count_leaf()


def _canonical_csr_copy_leaves_its_route(
    row_loop_is_dense: bool, column_loop_is_merged: bool
) -> bool:
    """Whether a CSR-result assembly takes the multi-compressed target.

    The canonical-CSR route (the generic target) assembles one dense level
    over one compressed level from a dense row loop and a merged column loop:
    its ordered append is defined only below a merge.  Every other driver pair
    is the multi-compressed target's own rules at rank 2: a stored stream or
    an intersection over the row skips rows whose position entries the
    target's row-scope catch-up closes; a single stored stream over the
    column appends the entries it visits; and a dense loop over the column is
    a leaf level that appends every cell, because every operand is dense
    there.  Every assembly the canonical route takes stays on it; routing and
    the target both ask this one function, so they cannot disagree.
    """

    return not (row_loop_is_dense and column_loop_is_merged)


def _dense_level_below_compressed(kinds: Sequence[LevelKind]) -> bool:
    """Whether some dense result level sits below a compressed one.

    Such a level is one cell of a dense block: each stored position of the
    nearest compressed level above it owns the block's cells, so the
    compressed coordinate is committed after its subtree only when the block
    was written, and cells the loops skipped hold zero (values) or close an
    empty segment (a compressed level below the block).
    """

    first = next(
        (level for level, kind in enumerate(kinds) if kind is LevelKind.COMPRESSED),
        None,
    )
    return first is not None and any(
        kind is LevelKind.DENSE for kind in kinds[first + 1 :]
    )


def _multi_compressed_assembly_chain(program: LoopProgram) -> bool:
    """Whether the program is a multi-compressed assembly chain.

    Routing is purely structural: a single-statement nest of dense loops
    over nested stream loops (single-cursor sparse or two-cursor merged)
    appending into a dense-prefix/multi-compressed-suffix result, where the
    suffix is two-or-more compressed levels, the degenerate rank-1
    all-compressed result (one stream, no dense prefix, no parent level), or
    one compressed level below at least two dense parents.  A canonical-CSR
    result joins when its drivers are ones the canonical route does not take
    (``_canonical_csr_copy_leaves_its_route``).  Everything else stays on its
    existing route and keeps its fail-closed boundaries.
    """

    if len(program.outputs) != 1:
        return False
    result_decl = next(
        (decl for decl in program.tensors if decl.symbol == program.outputs[0]),
        None,
    )
    if result_decl is None:
        return False
    kinds = tuple(level.kind for level in result_decl.levels)
    compressed_suffix = 0
    while (
        compressed_suffix < len(kinds)
        and kinds[-1 - compressed_suffix] is LevelKind.COMPRESSED
    ):
        compressed_suffix += 1
    # Two or more compressed suffix levels, or -- degenerately -- a rank-1
    # all-compressed result (the same ordered stream assembly with no dense
    # prefix and no parent level to close), or one compressed level below two
    # or more dense parents.  Exactly one dense parent over exactly one
    # compressed level is canonical CSR and keeps its own route.
    ordered_compressed_suffix = (
        compressed_suffix >= 2
        or len(kinds) == compressed_suffix == 1
        or (compressed_suffix == 1 and len(kinds) - compressed_suffix >= 2)
    )
    canonical_csr = kinds == (LevelKind.DENSE, LevelKind.COMPRESSED)
    # A dense level below a compressed one is admitted in any position: the
    # target commits the compressed coordinate above each dense block only
    # when the block was written.
    if not _dense_level_below_compressed(kinds) and (
        not (ordered_compressed_suffix or canonical_csr)
        or any(
            kind is not LevelKind.DENSE
            for kind in kinds[: len(kinds) - compressed_suffix]
        )
    ):
        return False
    body: Stmt = program.body
    drivers: List[Stmt] = []
    while type(body) is Block and len(body.statements) == 1:
        only = body.statements[0]
        if type(only) in (DenseFor, SparseFor, MergedSparseFor):
            # One loop per result level, each driven by a dense domain, one
            # stored stream, or a two-stream merge.  Which driver a level may
            # take is the target's admission question, not routing's: a dense
            # domain over a compressed level is guarded there by its child's
            # append, and over the leaf appends every cell.
            drivers.append(only)
            body = cast(Union[DenseFor, SparseFor, MergedSparseFor], only).body
            continue
        if type(only) is not AppendEntry or len(drivers) != len(kinds):
            return False
        return not canonical_csr or _canonical_csr_copy_leaves_its_route(
            type(drivers[0]) is DenseFor, type(drivers[1]) is MergedSparseFor
        )
    return False


def _bound_prefix_assembly_chain(program: LoopProgram) -> bool:
    """Whether the program is a bound-prefix accumulation chain.

    Routing is purely structural, and independently re-derives the receiver
    shape CIN's bound-prefix family owns: a dense prefix over an all-compressed
    suffix.  One dense or single-cursor loop per
    result level, binding exactly that level's coordinate, then a non-empty
    sub-nest of dense and single-cursor sparse reduction loops, then one
    ``StoreReduce`` leaf whose coordinates are the assembly loops' own, in
    order.  The doubly-compressed receiver is admitted here exactly when no
    key is drained, which the binding check also states: a drained key is
    bound below a reduction, so its loop is not an assembly loop.  The binding
    check is what keeps a nest whose reduction encloses a
    result loop -- canonical CSR's ``i, k, j`` before its workspace rewrite --
    off this route: counting loops by position alone would read ``k`` as the
    column.  Everything else stays on its existing route and keeps its
    fail-closed boundaries.
    """

    if len(program.outputs) != 1:
        return False
    result_decl = next(
        (decl for decl in program.tensors if decl.symbol == program.outputs[0]),
        None,
    )
    if result_decl is None:
        return False
    kinds = tuple(level.kind for level in result_decl.levels)
    compressed_suffix = 0
    while (
        compressed_suffix < len(kinds)
        and kinds[-1 - compressed_suffix] is LevelKind.COMPRESSED
    ):
        compressed_suffix += 1
    prefix = len(kinds) - compressed_suffix
    # A dense level below a compressed one is admitted in any position, as it
    # is for the assembly without a reduction.
    if not _dense_level_below_compressed(kinds) and (
        compressed_suffix < 1
        or any(kind is not LevelKind.DENSE for kind in kinds[:prefix])
    ):
        return False
    body: Stmt = program.body
    assembly: List[IndexId] = []
    reductions = 0
    while type(body) is Block and len(body.statements) == 1:
        only = body.statements[0]
        if type(only) is DenseFor or type(only) is SparseFor:
            # Any result level admits either driver: over a dense level a
            # stored loop visits a monotone subsequence whose skipped cells the
            # target catches up; over a compressed level a dense loop visits
            # cells the operands may store nothing under, which the target
            # guards structurally.  Loops past the last result level reduce.
            if len(assembly) < len(kinds):
                assembly.append(
                    cast(DenseFor, only).index
                    if type(only) is DenseFor
                    else cast(SparseFor, only).coord_index
                )
            else:
                reductions += 1
            body = only.body
            continue
        if (
            type(only) is MergedSparseFor
            and only.mode is MergeMode.INTERSECTION
            and len(assembly) < len(kinds)
        ):
            # An intersection binds a result level like one stored stream: it
            # visits the coordinates both operands store, once each, in order.
            assembly.append(only.coord_index)
            body = only.body
            continue
        if (
            type(only) is MergedSparseFor
            and _supported_merge(only)
            and len(assembly) == len(kinds)
        ):
            # A merged reduction loop below every assembly loop.
            reductions += 1
            body = only.body
            continue
        return (
            type(only) is StoreReduce
            and reductions >= 1
            and len(assembly) == len(kinds)
            and all(type(coordinate) is IndexValue for coordinate in only.indices)
            and [cast(IndexValue, coordinate).index for coordinate in only.indices]
            == assembly
        )
    return False


class _MultiCompressedAssemblyLowering(_OrderedKeyRegionEmission):
    """Dedicated target lowering for the multi-compressed assembly families.

    Admits exactly the assembly forms ``lower_normalized_cin`` produces for
    dense-prefix/multi-compressed-suffix results — including the degenerate
    rank-1 all-compressed result, which is one stream loop with no dense
    prefix and no parent level to close, and a single compressed level below
    several dense parents: one dense loop per prefix level, then one stream
    loop per compressed result level — a single-cursor :class:`SparseFor`
    over one stored stream (dense co-operands are read at their resolved
    coordinates), or a two-cursor :class:`MergedSparseFor`.
    INTERSECTION binds both aligned cursor positions; UNION additionally
    lowers the aligned, one-sided, and post-exhaustion cases while treating an
    unaligned parent as an empty child stream.  Both forms descend to one
    ordered :class:`AppendEntry` leaf.  Anything else fails closed with
    ``unsupported_program_shape``.

    The raw emission mirrors the legacy generic lowering statement-for-
    statement — per-level ``Initialize iterators`` groups (root-parent
    subscripts folded to exact integers), the while-merge with
    ``std::min`` coordinate resolution, checked leaf appends and position
    writes in the exact form the shared dynamic-vector pass would produce,
    one conditional compressed-parent append plus child position close per
    structural level, the dense-prefix catch-up, and the root position
    close — so the generated C++ is byte-identical to the legacy pipeline's
    output for both automatic policy arms where the legacy assembler is
    sound.  Building those mutations safely at the owning target boundary
    makes correctness independent of that generic rewrite while preserving
    its pipeline stage.  The legacy comparand is honest for the rank-1 and
    multi-compressed-suffix forms (empty child intersections suppress their
    parent coordinates and cascade), so byte parity gates those forms.  For
    several dense parents over one compressed level, legacy closes segments
    against only the innermost coordinate and is malformed; that form is
    instead gated by the LoopIR oracle and compiled reference differentials.

    The third leaf form is a :class:`SparseWorkspaceRegion` below ``p >= 0``
    prefix loops that bind result levels ``0 .. p - 1``, for a result of any
    dense/compressed layout.  The prefix levels are assembled exactly as the
    other two forms assemble theirs -- dense blocks below a compressed level
    included -- with the region where their child loop would be.  The region's
    producer is any nest of dense, single-cursor and two-cursor merged loops
    over one insertion; its key loops may nest in any order and need no
    reduction loop above them, because the drain sorts the entries.  The
    drain then assembles the drained levels ``p .. n - 1`` from the sorted
    entries (see :meth:`_block_drain_statements`).
    """

    # The two operands of a united assembly's sum, in leaf order; set by
    # ``_collect_assembly_chain`` when the receiver is united.
    _united_operands: Tuple[SymbolId, ...] = ()

    def __init__(
        self,
        program: LoopProgram,
        input_shapes: Mapping[SymbolId, Tuple[int, ...]],
        result_shape: Tuple[int, ...],
    ) -> None:
        self.program = program
        self._input_symbols, seal_token = self._snapshot_program_inputs(program)
        self.decls = {decl.symbol: decl for decl in program.tensors}
        if len(program.outputs) != 1:
            _fail(
                "unsupported_program_shape",
                "this target lowering supports exactly one output tensor",
            )
        self.result_symbol = program.outputs[0]
        self.result_decl = self.decls[self.result_symbol]
        self.result_is_dense = False
        self.sparse_program = True
        self.dimension_names = {}
        self._access_ids = {}
        self.region = None
        self.panel = None
        self.relayout = None
        self.result_tile = None
        self.result_tile_depth = -1
        self._tiled_leaf = None
        self._tiled_view = None
        self.relayout_depth = -1
        # Replaced by ``_collect_assembly_chain`` with the result's own dense
        # prefix length, the number of leading loops that assemble result
        # levels, and the depth of the optional reduction sub-nest below them;
        # bound first so no ordering accident can read one before the chain has
        # been validated.
        self._dense_prefix = 0
        self._dense_blocks = False
        self._assembly_depth = 0
        self._reduction_depth = 0
        # Set by ``_collect_region`` when the leaf is a sparse workspace region.
        self._region_form = False
        if program.parallel is not None:
            _fail(
                "unsupported_program_shape",
                "the multi-compressed assembly family owns no parallel " "selection",
            )
        self.parallel = None
        self._validate_display_names()
        self._validate_assembly_layouts()
        self.shapes = self._validate_shapes(input_shapes, result_shape)
        self.loops = self._collect_assembly_chain()
        self._validate_loop_variable_names()
        self.loop_positions = {
            loop.index: position for position, loop in enumerate(self.loops)
        }
        self.cursor_loops: Dict[CursorId, int] = {}
        for position, loop in enumerate(self.loops):
            for cursor in loop.cursors:
                self.cursor_loops[cursor.cursor] = position
        self._bound_position_snapshot = MappingProxyType(
            self._validated_bound_position_bindings()
        )
        self._position_load_signatures = {}
        self.loads, self.cursor_values = self._collect_accesses()
        self._value_expression_snapshot = self._validated_value_expression_signature(
            self._access_value_expression()
        )
        self._target_owner_snapshot = self._validated_target_owner_signature()
        self.level_drivers = self._compute_level_drivers()
        self._validate_access_orders()
        self._driver_entry = self._driver_entry_input()
        self._reserve_merge_names()
        self._reserve_reduction_accumulator_name()
        self._reserve_region_names()
        if self._driver_entry is not None:
            self._reserve_generated_name(
                _KNOWN_ENTRY_COUNT,
                f"entry count of output tensor {self.result_decl.name!r}",
            )
        self._seal_target_state(seal_token)

    def _validate_assembly_layouts(self) -> None:
        for decl in self.program.tensors:
            levels = decl.levels
            if type(levels) is not tuple:
                _fail(
                    "unsupported_mode_order",
                    f"tensor {decl.name!r} has malformed level declarations",
                )
            modes: List[object] = []
            kinds: List[object] = []
            for level in levels:
                if type(level) is not LevelDecl:
                    _fail(
                        "unsupported_mode_order",
                        f"tensor {decl.name!r} has malformed level declarations",
                    )
                state = object.__getattribute__(level, "__dict__")
                if (
                    type(state) is not dict
                    or any(type(key) is not str for key in state)
                    or set(state) != {"node_id", "kind", "mode"}
                    or _stored_identity_value(state["node_id"], LoopIRNodeId) is None
                    or (
                        state["kind"] is not LevelKind.DENSE
                        and state["kind"] is not LevelKind.COMPRESSED
                        and state["kind"] is not LevelKind.COORDINATE
                    )
                ):
                    _fail(
                        "unsupported_mode_order",
                        f"tensor {decl.name!r} has malformed level declarations",
                    )
                modes.append(state["mode"])
                kinds.append(state["kind"])
            if any(type(mode) is not int for mode in modes) or sorted(
                cast(List[int], modes)
            ) != list(range(len(levels))):
                _fail(
                    "unsupported_mode_order",
                    f"tensor {decl.name!r} must use one exact permutation of "
                    "its logical modes",
                )
            if tuple(modes) == tuple(range(len(levels))):
                continue
            if any(kind is not LevelKind.DENSE for kind in kinds):
                _fail(
                    "unsupported_mode_order",
                    f"tensor {decl.name!r} permutes compressed structure, "
                    "which the migrated families do not cover",
                )

    def _collect_assembly_chain(self) -> List[_Loop]:
        def require(condition: bool, what: str) -> None:
            if not condition:
                _fail(
                    "unsupported_program_shape",
                    f"the multi-compressed assembly target requires {what}",
                )

        result_levels = self.result_decl.levels
        compressed_suffix = 0
        while (
            compressed_suffix < len(result_levels)
            and result_levels[-1 - compressed_suffix].kind is LevelKind.COMPRESSED
        ):
            compressed_suffix += 1
        # The dense prefix is the run of dense levels above the first
        # compressed one.  Without a dense level below a compressed one it is
        # every level above the compressed suffix.
        prefix = 0
        while (
            prefix < len(result_levels)
            and result_levels[prefix].kind is LevelKind.DENSE
        ):
            prefix += 1
        dense_blocks = _dense_level_below_compressed(
            tuple(level.kind for level in result_levels)
        )
        # The degenerate rank-1 all-compressed result is one stored stream
        # with no dense prefix and no parent level to close.  Canonical CSR is
        # admitted for the bound-prefix reduction form, and for the assembly
        # form only with drivers the canonical route does not take
        # (``_canonical_csr_copy_leaves_its_route``), which the append leaf
        # below re-checks.
        ordered_compressed_suffix = (
            compressed_suffix >= 2
            or len(result_levels) == compressed_suffix == 1
            or (compressed_suffix == 1 and prefix >= 2)
        )
        canonical_csr = compressed_suffix == 1 and prefix == 1 == len(result_levels) - 1
        require(
            dense_blocks
            or (
                (ordered_compressed_suffix or canonical_csr)
                and prefix == len(result_levels) - compressed_suffix
            ),
            "a dense-prefix/multi-compressed-suffix result, or one with a dense "
            "level below a compressed level",
        )
        self._dense_prefix = prefix
        self._dense_blocks = dense_blocks
        loops: List[_Loop] = []
        body: Stmt = self.program.body
        reduction_loops = 0
        while True:
            require(
                type(body) is Block and len(cast(Block, body).statements) == 1,
                "a single-statement assembly loop nest",
            )
            only = cast(Block, body).statements[0]
            if type(only) is SparseWorkspaceRegion:
                require(
                    reduction_loops == 0,
                    "a workspace region directly below the prefix loops",
                )
                self._collect_region(cast(SparseWorkspaceRegion, only), require, loops)
                return loops
            if len(loops) - reduction_loops == len(result_levels) and (
                type(only) in (DenseFor, SparseFor)
                or (type(only) is MergedSparseFor and _supported_merge(only))
            ):
                # The optional reduction sub-nest of the bound-prefix family.
                # Every result coordinate is already bound, so these loops
                # assemble nothing: they only accumulate, and the shared
                # dense/sparse/merged loop machinery emits them.  A merge
                # above the innermost reduction loop descends only in its
                # fully-aligned case (``_reduction_merged_case_stmts``).
                reduction_loops += 1
                if type(only) is MergedSparseFor:
                    merged = cast(MergedSparseFor, only)
                    first = merged.cursors[0]
                    loops.append(
                        _Loop(
                            _MERGED,
                            merged.coord_index,
                            self._level_dimension(first.tensor, first.level),
                            merged,
                            tuple(merged.cursors),
                        )
                    )
                    body = merged.body
                elif type(only) is DenseFor:
                    loops.append(_Loop(_DENSE, only.index, only.dimension, only, ()))
                    body = only.body
                else:
                    stream = cast(SparseFor, only)
                    cursor = stream.cursor
                    loops.append(
                        _Loop(
                            _SPARSE,
                            stream.coord_index,
                            self._level_dimension(cursor.tensor, cursor.level),
                            stream,
                            (cursor,),
                        )
                    )
                    body = stream.body
                continue
            if type(only) in (DenseFor, SparseFor, MergedSparseFor):
                # Every loop the reduction sub-nest admits was consumed above,
                # so a loop reaching here below it is a merged reduction.
                require(
                    reduction_loops == 0,
                    "the reduction sub-nest to carry only dense and "
                    "single-cursor sparse loops above its accumulating leaf",
                )
            if type(only) is DenseFor:
                require(
                    len(loops) < len(result_levels),
                    "no more assembly loops than result levels",
                )
                # A dense loop over a dense prefix level is that level's own
                # storage.  Over a compressed level it visits every cell,
                # including cells the operands stored nothing under, so the
                # level is guarded structurally: a non-leaf level appends its
                # coordinate only when its compressed child appended (the
                # conditional ``_parent_append_statements`` every compressed
                # level already owns), and a leaf level appends every cell,
                # because a dense domain there means every operand is dense at
                # that level and dense storage holds every cell.  Values never
                # decide structure.  The bound-prefix reduction sub-nest takes
                # its own branch above, so this loop assembles a level.
                loops.append(_Loop(_DENSE, only.index, only.dimension, only, ()))
                body = only.body
                continue
            if type(only) is SparseFor:
                require(
                    len(loops) >= prefix
                    or result_levels[len(loops)].kind is LevelKind.DENSE,
                    "stream loops to follow the dense prefix, or to drive one "
                    "dense result prefix level whose skipped cells the target "
                    "catches up",
                )
                cursor = only.cursor
                loops.append(
                    _Loop(
                        _SPARSE,
                        only.coord_index,
                        self._level_dimension(cursor.tensor, cursor.level),
                        only,
                        (cursor,),
                    )
                )
                body = only.body
                continue
            if type(only) is MergedSparseFor:
                # Any merge may drive a dense level, in the prefix or in a
                # block below a compressed level: the cells it skips are
                # caught up by coordinate, or stay the block's zeros.  A
                # union there is admitted only when every level from the
                # first compressed one down is united, checked once the
                # whole chain is collected.
                require(
                    len(loops) < len(result_levels),
                    "no more assembly loops than result levels",
                )
                require(
                    _supported_merge(only),
                    "two-cursor merges, or intersections of more cursors, "
                    "binding every aligned position",
                )
                first = only.cursors[0]
                loops.append(
                    _Loop(
                        _MERGED,
                        only.coord_index,
                        self._level_dimension(first.tensor, first.level),
                        only,
                        tuple(only.cursors),
                    )
                )
                body = only.body
                continue
            if reduction_loops:
                self._assembly_depth = len(result_levels)
                self._reduction_depth = reduction_loops
                self._require_bound_prefix_leaf(
                    only,
                    require,
                    loops,
                    result_levels,
                    compressed_suffix,
                )
                self.leaf = only
                return loops
            require(
                type(only) is AppendEntry,
                "an ordered append leaf",
            )
            require(
                ordered_compressed_suffix
                or dense_blocks
                or (
                    canonical_csr
                    and len(loops) == 2
                    and _canonical_csr_copy_leaves_its_route(
                        loops[0].kind is _DENSE, loops[1].kind is _MERGED
                    )
                ),
                "an assembly receiver other than a canonical-CSR one the "
                "canonical route takes, which keeps its own family",
            )

            def united(loop: _Loop) -> bool:
                return loop.kind is _MERGED and cast(
                    MergedSparseFor, loop.node
                ).mode in (MergeMode.UNION, MergeMode.DENSE_UNION)

            # A union may drive a dense prefix level of a united assembly: the
            # level's cells are visited in increasing coordinate order, so the
            # cells it skips are caught up exactly as below a stored stream,
            # and each case descends into the operands present there.
            all_suffix_united = bool(loops[prefix:]) and all(
                united(loop) or loop.kind is _DENSE for loop in loops[prefix:]
            )
            require(
                len(loops) == len(result_levels)
                and all(
                    loop.kind is not _MERGED
                    or cast(MergedSparseFor, loop.node).mode is MergeMode.INTERSECTION
                    or (united(loop) and all_suffix_united)
                    for loop in loops[:prefix]
                ),
                "one loop per result level, with a dense domain, one stored "
                "stream, an intersection, or (above united compressed levels) "
                "a union driving each dense prefix level",
            )
            self._assembly_depth = len(loops)

            if any(united(loop) for loop in loops):
                # A dense block below a united compressed level is filled by
                # every case of the levels above it, the one-sided drains
                # included, and committed after; a compressed level below
                # such a block is caught up and closed per cell in those
                # drains as in the merged cases (``_one_sided_level_statements``).
                # The union family's proven envelope is the elementwise sum
                # of two or more operands, each read once: through its cursor
                # at the leaf, or -- an operand dense at the leaf level -- by
                # coordinate, or at its dense leaf position guarded by its
                # united cursor above.  Wider expressions (factors or nested
                # operations other than the sum) stay fail-closed rather than
                # approximated.
                value = cast(AppendEntry, only).value

                def operand_read(read: Expr) -> bool:
                    return type(read) in (CursorValue, Load) or (
                        type(read) is PositionLoad
                        and cast(PositionLoad, read).guard is not None
                    )

                def summed_reads(expr: Expr) -> List[Expr]:
                    if type(expr) is BinaryExpr and expr.op is BinaryOp.ADD:
                        return summed_reads(expr.lhs) + summed_reads(expr.rhs)
                    return [expr]

                reads = summed_reads(value)
                require(
                    len(reads) >= 2 and all(operand_read(read) for read in reads),
                    "a united leaf to append exactly the sum of its united "
                    "operand reads",
                )

                cursor_tensors = {
                    cursor.cursor: cursor.tensor
                    for loop in loops
                    for cursor in loop.cursors
                }

                def read_tensor(read: Expr) -> Optional[SymbolId]:
                    if type(read) is Load:
                        return cast(Load, read).tensor
                    if type(read) is PositionLoad:
                        load = cast(PositionLoad, read)
                        guarded = cursor_tensors.get(cast(CursorId, load.guard))
                        return load.tensor if guarded == load.tensor else None
                    return cursor_tensors.get(cast(CursorValue, read).cursor)

                read_tensors = [read_tensor(read) for read in reads]
                require(
                    all(tensor is not None for tensor in read_tensors)
                    and len(set(read_tensors)) == len(read_tensors),
                    "a united leaf to read different operands through the "
                    "assembly's own cursors or by coordinate",
                )
                operands = tuple(cast(SymbolId, tensor) for tensor in read_tensors)
                # One-sided descent drains a single operand's whole subtree,
                # so every stream level must unite the same two operands in
                # the same order: a UNION merges both streams, a DENSE_UNION
                # follows one stream while the other operand is dense at
                # that level (present at every coordinate).  Mixing united
                # levels with single-cursor or intersected levels has no
                # sound one-sided child iterator.
                for position, loop in enumerate(loops):
                    if position < prefix and not united(loop):
                        continue
                    if loop.kind is _DENSE:
                        # Every operand is dense here.  Above every united
                        # level both are present at each cell; below one, a
                        # one-sided descent visits every cell for the operand
                        # present (``_one_sided_dense_statements``).
                        continue
                    require(
                        united(loop),
                        "united assemblies to unite the same two operands at "
                        "every compressed level",
                    )
                    node = cast(MergedSparseFor, loop.node)
                    streams = tuple(cursor.tensor for cursor in node.cursors)
                    if node.mode is MergeMode.UNION:
                        # Two operands keep their order; more are compared as
                        # a set (each case names its present operands).
                        require(
                            (
                                streams == operands
                                if len(operands) == 2
                                else len(streams) == len(operands)
                                and set(streams) == set(operands)
                            ),
                            "united assemblies to unite the same operands at "
                            "every compressed level",
                        )
                        continue
                    dense_side = [
                        tensor for tensor in operands if tensor not in streams
                    ]
                    require(
                        len(set(streams)) == len(streams)
                        and set(streams) <= set(operands)
                        and len(dense_side) >= 1
                        and all(
                            self._dense_at_dimension(tensor, loop.dimension)
                            for tensor in dense_side
                        ),
                        "a dense union to follow the operands' streams while "
                        "every other operand stores a dense level for its "
                        "coordinate",
                    )
                for read in reads:
                    if (
                        type(read) in (Load, PositionLoad)
                        and loops[-1].kind is not _DENSE
                    ):
                        # Below a dense leaf loop every operand is dense; below
                        # a merged one only the operand a dense union does not
                        # stream is.
                        leaf_loop = cast(MergedSparseFor, loops[-1].node)
                        require(
                            leaf_loop.mode is MergeMode.DENSE_UNION
                            and read_tensor(read)
                            not in {cursor.tensor for cursor in leaf_loop.cursors},
                            "a coordinate read only of the operand dense at the "
                            "leaf level",
                        )
                self._united_operands = operands
            self.leaf = only
            return loops

    def _require_bound_prefix_leaf(
        self,
        leaf: Stmt,
        require: Callable[[bool, str], None],
        loops: List[_Loop],
        result_levels: Tuple[LevelDecl, ...],
        compressed_suffix: int,
    ) -> None:
        """Validate the accumulating leaf of one bound-prefix assembly.

        The reduction sub-nest is admitted only for the family CIN classifies
        as bound-prefix accumulation, re-derived here from the program alone:
        one additive :class:`StoreReduce` into the result, whose coordinates are
        exactly the assembly loops' own coordinates in order -- which is the
        statement that every result coordinate is bound above the outermost
        reduction, so no key is drained.  Any receiver of the dense-prefix/
        compressed-suffix shape qualifies, the doubly-compressed one included:
        its workspace family exists for a drained key, and this form has none.
        """

        require(
            len(loops) == self._assembly_depth + self._reduction_depth,
            "one loop per result level above the reduction sub-nest",
        )
        require(
            all(
                loop.kind is not _MERGED
                or cast(MergedSparseFor, loop.node).mode is MergeMode.INTERSECTION
                for loop in loops[: self._assembly_depth]
            ),
            "single-cursor stream loops or intersections above a reduction " "sub-nest",
        )
        require(
            type(leaf) is StoreReduce
            and cast(StoreReduce, leaf).tensor == self.result_symbol
            and cast(StoreReduce, leaf).op is ReduceOp.ADD,
            "an additive reduction leaf writing the declared result",
        )
        coordinates = cast(StoreReduce, leaf).indices
        require(
            len(coordinates) == self._assembly_depth
            and [
                self._index_of(coordinate, "the reduced result coordinate")
                for coordinate in coordinates
            ]
            == [loop.index for loop in loops[: self._assembly_depth]],
            "the reduced result coordinates to be exactly the assembly loop "
            "coordinates, in order",
        )

    def _collect_region(
        self,
        region: SparseWorkspaceRegion,
        require: Callable[[bool, str], None],
        loops: List[_Loop],
    ) -> None:
        """Validate one workspace-region leaf and append its producer loops.

        ``loops`` holds the prefix loops; each binds the result level at its
        own position.  The producer nest is appended after them, so a loop's
        position is its depth in the emitted nest, but only the prefix loops
        assemble: ``_assembly_depth`` is the prefix length.
        """

        result_levels = self.result_decl.levels
        prefix = len(loops)
        require(
            all(
                loop.kind is not _MERGED
                or cast(MergedSparseFor, loop.node).mode is MergeMode.INTERSECTION
                for loop in loops
            ),
            "dense, single-cursor or intersection prefix loops above a "
            "workspace region",
        )
        workspace_decl = region.workspace
        require(
            type(workspace_decl) is SparseWorkspaceDecl,
            "an exact sparse workspace declaration",
        )
        key_rank = len(workspace_decl.key_dimensions)
        require(
            key_rank >= 1 and prefix + key_rank == len(result_levels),
            "one prefix loop per bound result level and one key dimension per "
            "drained result level",
        )
        require(
            workspace_decl.dtype is self.result_decl.dtype
            and self.result_decl.dtype in _SCALAR_TO_TORCH,
            "one shared supported scalar type for the workspace and result",
        )
        producer_body: Stmt = region.producer
        insert: Optional[SparseWorkspaceInsert] = None
        while insert is None:
            require(
                type(producer_body) is Block
                and len(cast(Block, producer_body).statements) == 1,
                "a single-statement producer nest",
            )
            only = cast(Block, producer_body).statements[0]
            if type(only) is SparseWorkspaceInsert:
                insert = cast(SparseWorkspaceInsert, only)
                break
            if type(only) is DenseFor:
                dense_for = cast(DenseFor, only)
                loops.append(
                    _Loop(_DENSE, dense_for.index, dense_for.dimension, dense_for, ())
                )
                producer_body = dense_for.body
                continue
            if type(only) is SparseFor:
                sparse_for = cast(SparseFor, only)
                cursor = sparse_for.cursor
                loops.append(
                    _Loop(
                        _SPARSE,
                        sparse_for.coord_index,
                        self._level_dimension(cursor.tensor, cursor.level),
                        sparse_for,
                        (cursor,),
                    )
                )
                producer_body = sparse_for.body
                continue
            if type(only) is MergedSparseFor:
                merged = cast(MergedSparseFor, only)
                require(
                    _supported_merge(merged),
                    "two-cursor merges, or intersections of more cursors, "
                    "binding every aligned position",
                )
                first = merged.cursors[0]
                loops.append(
                    _Loop(
                        _MERGED,
                        merged.coord_index,
                        self._level_dimension(first.tensor, first.level),
                        merged,
                        tuple(merged.cursors),
                    )
                )
                producer_body = merged.body
                continue
            require(
                False,
                "a dense, single-cursor sparse, or two-cursor merged producer loop",
            )
        require(
            len(loops) > prefix,
            "at least one producer loop inside the workspace region",
        )
        require(
            insert.workspace == workspace_decl.workspace
            and insert.op is ReduceOp.ADD
            and len(insert.coords) == key_rank
            and all(type(coord) is IndexValue for coord in insert.coords),
            "an ADD insertion of the region's own workspace at plain "
            "coordinates, one per key dimension",
        )
        producer_positions = {
            loop.index: position
            for position, loop in enumerate(loops)
            if position >= prefix
        }
        insert_indices = [cast(IndexValue, coord).index for coord in insert.coords]
        require(
            all(index in producer_positions for index in insert_indices)
            and len(set(insert_indices)) == key_rank,
            "each insertion coordinate bound by its own producer loop",
        )
        # The key loops may nest in any order, with or without reduction loops
        # between or above them: the drain sorts the merged entries, so only
        # the key ORDER -- the insertion's coordinate order, which is result
        # level order -- is structural.
        key_loops = [loops[producer_positions[index]] for index in insert_indices]
        require(
            tuple(loop.dimension for loop in key_loops)
            == tuple(workspace_decl.key_dimensions),
            "the declared key dimensions to be exactly the drained loops' own "
            "dimensions",
        )
        consumer = region.consumer
        require(
            type(consumer) is Block
            and len(consumer.statements) == 1
            and type(consumer.statements[0]) is SparseWorkspaceDrainFor,
            "the one ordered drain as the whole consumer",
        )
        drain = cast(SparseWorkspaceDrainFor, consumer.statements[0])
        require(
            drain.workspace == workspace_decl.workspace
            and len(drain.indices) == key_rank,
            "a drain of the region's own workspace binding one index per key "
            "dimension",
        )
        drain_body = drain.body
        require(
            type(drain_body) is Block
            and len(drain_body.statements) == 1
            and type(drain_body.statements[0]) is AppendEntry,
            "the ordered append as the drain loop's whole body",
        )
        append = cast(AppendEntry, drain_body.statements[0])
        require(
            append.tensor == self.result_symbol
            and len(append.coords) == len(result_levels)
            and all(type(coord) is IndexValue for coord in append.coords)
            and [cast(IndexValue, coord).index for coord in append.coords]
            == [*(loop.index for loop in loops[:prefix]), *drain.indices]
            and type(append.value) is SparseWorkspaceValue
            and cast(SparseWorkspaceValue, append.value).workspace
            == workspace_decl.workspace,
            "an append of the drained value at the prefix and drained coordinates",
        )
        require(
            len({loop.dimension for loop in loops}) == len(loops),
            "one distinct declared dimension per loop",
        )
        self._region_form = True
        self.sparse_region = region
        self.workspace_decl = workspace_decl
        self.sparse_insert = insert
        self.sparse_drain = drain
        self.sparse_append = append
        self.key_rank = key_rank
        self.key_loops = key_loops
        self.prefix_depth = prefix
        self._assembly_depth = prefix
        self.leaf = insert

    def _reserve_region_names(self) -> None:
        if not self._region_form:
            return
        workspace_name = self.workspace_decl.name
        if not _safe_cpp_display_identifier(workspace_name):
            _fail(
                "invalid_display_name",
                f"workspace name {workspace_name!r} is not a safe ASCII C++ "
                "identifier",
            )
        owner = f"workspace {workspace_name!r}"
        self._reserve_generated_name(
            "coo_workspace_1d" if self.key_rank == 1 else "coo_workspace",
            "the ordered-key sparse-workspace runtime type",
        )
        self._reserve_generated_name(workspace_name, owner)
        self._reserve_generated_name(f"{workspace_name}_value", owner)
        self._reserve_generated_name("it", "the workspace drain iterator")
        if self._drain_tracks_openings():
            self._reserve_generated_name(f"{workspace_name}_first", owner)
            self._reserve_generated_name(f"{workspace_name}_opened", owner)

    def _access_value_expression(self) -> Expr:
        if self._region_form:
            return self._region_access_value_expression()
        return _TargetLowering._access_value_expression(self)

    def _validated_target_owner_signature(self) -> Tuple[object, ...]:
        if self._region_form:
            return self._region_target_owner_signature()
        return _TargetLowering._validated_target_owner_signature(self)

    def _leaf_indices(self) -> Tuple[Expr, ...]:
        """With a region, the drained levels are driven by the key loops.

        As in the ordered-key target: the drain's own indices name the same
        coordinates on the consumer side and are not nest loops, so the shared
        level-driver machinery is told the producer loops that generated them.
        """

        if self._region_form:
            return (
                *self.sparse_append.coords[: self.prefix_depth],
                *self.sparse_insert.coords,
            )
        return _TargetLowering._leaf_indices(self)

    def _validate_access_orders(self) -> None:
        """Operands in storage order; with a region, only the prefix in order.

        The drained levels are written in the drain's sorted order, whatever
        order the producer visits their coordinates in, so the result's key
        drivers are exempt from the storage-order rule.  Its prefix levels are
        not: their loops assemble them, outermost first.
        """

        if not self._region_form:
            _TargetLowering._validate_access_orders(self)
            return
        drivers = self.level_drivers
        result_drivers = drivers.get(self.result_symbol, {})
        self.level_drivers = {
            symbol: per_tensor
            for symbol, per_tensor in drivers.items()
            if symbol != self.result_symbol
        }
        try:
            _TargetLowering._validate_access_orders(self)
        finally:
            self.level_drivers = drivers
        levels = len(self.result_decl.levels)
        if sorted(result_drivers) != list(range(levels)) or [
            self.loop_positions[result_drivers[level]]
            for level in range(self.prefix_depth)
        ] != list(range(self.prefix_depth)):
            _fail(
                "unsupported_loop_order",
                f"tensor {self.result_decl.name!r} prefix levels must be bound "
                "by the prefix loops, in storage order",
            )

    def _drain_tracks_openings(self) -> bool:
        """Whether some drained compressed level has drained levels below it.

        Such a level appends a coordinate only when an entry opens a new
        segment there, which the drain decides with a flag that starts set at
        the region's first entry.
        """

        if self._coordinate_result:
            # A coordinate level has no segments: every drained entry stores
            # its coordinate on every level, whatever the entry before stored.
            return False
        levels = self.result_decl.levels
        return any(
            levels[level].kind is LevelKind.COMPRESSED
            for level in range(self.prefix_depth, len(levels) - 1)
        )

    def _drained_position(self, level: int) -> llir.Expr:
        """The position of the current entry at ``level``, inside the drain.

        A prefix level's position is the one its loop resolved -- a dense
        level's resolve, or a compressed level's pending position, whose
        coordinate is committed after the region.  A drained dense level's
        position is the local the drain computed.  A drained compressed level
        appended its coordinate already, so its position is one less than its
        count.
        """

        name = f"p{self.result_decl.name}{level}"
        if level < 0:
            return llir.Literal(value=0, data_type=llir.DataType.INT64)
        if (
            level < self.prefix_depth
            or self.result_decl.levels[level].kind is LevelKind.DENSE
        ):
            return llir.Var(name=name, type=llir.DataType.INT64)
        return llir.BinOp(
            "-",
            llir.Var(name=name, type=llir.DataType.INT64),
            llir.Literal(value=1, data_type=llir.DataType.INT64),
        )

    def _drained_catch_up(self, level: int, bound: llir.Expr) -> llir.ForLoop:
        """Close every segment of compressed ``level`` before position ``bound``."""

        return self._assembly_catch_up(self.loops[0], level, bound=bound)

    def _block_extent(self, first: int, stop: int) -> llir.Expr:
        """The number of cells of dense levels ``first .. stop - 1``."""

        extent: llir.Expr = llir.Var(
            name=f"{self.result_decl.name}{first}_size", type=llir.DataType.INT64
        )
        for level in range(first + 1, stop):
            extent = llir.Mul(
                left=extent,
                right=llir.Var(
                    name=f"{self.result_decl.name}{level}_size",
                    type=llir.DataType.INT64,
                ),
            )
        return extent

    def _block_drain_statements(self) -> List[llir.Stmt]:
        """Sort the workspace and assemble the drained levels from its entries.

        The entries arrive in increasing lexicographic key order, one per
        stored result coordinate, so every drained coordinate an entry names
        has a stored entry below it and nothing is ever rolled back.  For each
        entry, top down:

        - a drained dense level's position is its parent's position times its
          extent plus the coordinate;
        - a drained compressed level with drained levels below appends its
          coordinate when the entry opens a new segment there: the region's
          first entry, a coordinate appended above, a new parent cell (its
          position array has not reached the parent position yet), or a new
          coordinate;
        - the leaf appends the value and coordinate (compressed) or writes the
          value at its position, growing the values with zeros (dense).

        A drained compressed level below a drained dense one has one position
        entry per parent cell; it is caught up to the parent position before
        it appends, which closes the segments of the cells skipped since.  A
        drained compressed level below a drained compressed one closes its
        segment at its parent's coordinate count after each entry.  The first
        drained level keeps the protocol the prefix level above it expects
        (or the root close), exactly as if a loop had assembled it.
        """

        levels = self.result_decl.levels
        count = len(levels)
        prefix = self.prefix_depth
        result_name = self.result_decl.name
        workspace_name = self.workspace_decl.name
        iterator_var = llir.Var(name="it", type=llir.DataType.CONST_AUTO_REF)
        opened = llir.Var(name=f"{workspace_name}_opened", type=llir.DataType.BOOL)
        first = llir.Var(name=f"{workspace_name}_first", type=llir.DataType.BOOL)
        value = llir.Var(name=f"{workspace_name}_value", type=llir.DataType.NO_TYPE)

        def int64(name: str) -> llir.Var:
            return llir.Var(name=name, type=llir.DataType.INT64)

        body: List[llir.Stmt] = self._drain_entry_bindings(iterator_var)
        body.append(llir.BlankLine())
        if self._coordinate_result:
            # One entry per drained key: its value, then its coordinate on
            # every level, innermost first -- the drained key components below
            # the prefix, the prefix loops' own coordinates above.  Nothing is
            # opened, caught up or closed: no level has a position array.
            leaf = count - 1
            body.extend(
                self._coordinate_entry_appends(
                    [
                        llir.FunctionCallStmt(
                            name=f"{result_name}_values.emplace_back",
                            args=[value],
                            result_storage=self._result_storage(
                                (RESULT_VALUES, None, STORAGE_WRITE)
                            ),
                        ),
                        llir.FunctionCallStmt(
                            name=f"{result_name}{leaf}_crd.emplace_back",
                            args=[int64(self._drain_coordinate_name(leaf - prefix))],
                            result_storage=self._result_storage(
                                (RESULT_CRD, leaf, STORAGE_WRITE)
                            ),
                        ),
                        llir.Increment(var=int64(f"p{result_name}{leaf}")),
                    ],
                    [
                        *self._assembly_coordinates(prefix),
                        *(
                            int64(self._drain_coordinate_name(level - prefix))
                            for level in range(prefix, leaf)
                        ),
                    ],
                )
            )
            return [
                llir.BlankLine(),
                llir.Comment("Lower consumer CIN"),
                llir.FunctionCallStmt(name=f"{workspace_name}.sort", args=[]),
                llir.ForLoopAuto(
                    var=iterator_var,
                    array=llir.Var(name=workspace_name, type=llir.DataType.AUTO),
                    body=body,
                ),
                # The shipped compiler's drain ends with this line.
                llir.BlankLine(),
            ]
        if self._drain_tracks_openings():
            body.append(
                llir.VarInit(
                    var=opened, value=llir.Var(name=first.name, type=first.type)
                )
            )
            body.append(llir.Assign(var=first, value=llir.Literal(False)))
        for level in range(prefix, count):
            coordinate = int64(self._drain_coordinate_name(level - prefix))
            if levels[level].kind is LevelKind.DENSE:
                body.append(
                    llir.VarInit(
                        var=int64(f"p{result_name}{level}"),
                        value=llir.Add(
                            llir.Mul(
                                left=self._drained_position(level - 1),
                                right=int64(f"{result_name}{level}_size"),
                            ),
                            coordinate,
                        ),
                    )
                )
                if level == count - 1:
                    body.extend(self._dense_cell_store(value))
                continue
            catch_up: List[llir.Stmt] = []
            parent_is_drained_dense = (
                level > prefix and levels[level - 1].kind is LevelKind.DENSE
            )
            if parent_is_drained_dense:
                catch_up = [
                    self._drained_catch_up(level, self._drained_position(level - 1))
                ]
            if level == count - 1:
                body.extend(
                    [
                        *catch_up,
                        llir.FunctionCallStmt(
                            name=f"{result_name}_values.emplace_back",
                            args=[value],
                            result_storage=self._result_storage(
                                (RESULT_VALUES, None, STORAGE_WRITE)
                            ),
                        ),
                        llir.FunctionCallStmt(
                            name=f"{result_name}{level}_crd.emplace_back",
                            args=[coordinate],
                            result_storage=self._result_storage(
                                (RESULT_CRD, level, STORAGE_WRITE)
                            ),
                        ),
                        llir.Increment(var=int64(f"p{result_name}{level}")),
                    ]
                )
                continue
            new_coordinate: llir.Expr = llir.BinOp(
                "!=",
                llir.FunctionCall(name=f"{result_name}{level}_crd.back", args=[]),
                coordinate,
            )
            if parent_is_drained_dense:
                new_coordinate = llir.BinOp(
                    "||",
                    llir.BinOp(
                        "<",
                        llir.Var(
                            name=f"{result_name}{level}_pos_index",
                            type=llir.DataType.INT,
                        ),
                        self._drained_position(level - 1),
                    ),
                    new_coordinate,
                )
            body.append(
                llir.IfThenElse(
                    cond=llir.BinOp(
                        "||",
                        llir.Var(name=opened.name, type=opened.type),
                        new_coordinate,
                    ),
                    then_body=[
                        llir.Assign(var=opened, value=llir.Literal(True)),
                        *catch_up,
                        llir.FunctionCallStmt(
                            name=f"{result_name}{level}_crd.push_back",
                            args=[coordinate],
                            result_storage=self._result_storage(
                                (RESULT_CRD, level, STORAGE_WRITE)
                            ),
                        ),
                        llir.Increment(var=int64(f"p{result_name}{level}")),
                        # A dense block below opens with the new coordinate.
                        *self._dense_block_open_statements(
                            level, self._drained_position(level)
                        ),
                    ],
                    result_storage=self._result_storage(
                        (RESULT_CRD, level, STORAGE_READ)
                    ),
                )
            )
        for level in range(prefix + 1, count):
            if (
                levels[level].kind is LevelKind.COMPRESSED
                and levels[level - 1].kind is LevelKind.COMPRESSED
            ):
                body.append(
                    llir.FunctionCallStmt(
                        name="scorch_vector_set",
                        args=[
                            llir.Var(
                                name=f"{result_name}{level}_pos",
                                type=llir.DataType.NO_TYPE,
                            ),
                            llir.FunctionCall(
                                name=f"{result_name}{level - 1}_crd.size", args=[]
                            ),
                            llir.FunctionCall(
                                name=f"{result_name}{level}_crd.size", args=[]
                            ),
                        ],
                        result_storage=self._result_storage(
                            (RESULT_POS, level, STORAGE_WRITE),
                            (RESULT_CRD, level - 1, STORAGE_READ),
                            (RESULT_CRD, level, STORAGE_READ),
                        ),
                        local_callable=False,
                    )
                )
        return [
            llir.BlankLine(),
            llir.Comment("Lower consumer CIN"),
            llir.FunctionCallStmt(name=f"{workspace_name}.sort", args=[]),
            llir.ForLoopAuto(
                var=iterator_var,
                array=llir.Var(name=workspace_name, type=llir.DataType.AUTO),
                body=body,
            ),
        ]

    def _drained_block_close_statements(self) -> List[llir.Stmt]:
        """Complete the dense block below the region's last drained coordinates.

        A drained compressed level ``a`` with dense levels below it owns one
        block of those levels' cells per coordinate.  The drain fills a block
        only up to its last entry, and the next block's first write closes the
        rest, so after the drain only the block of the last coordinate is
        open: its values (or the position entries of the compressed level
        below it) are completed to the block's end.  Blocks below prefix levels
        are completed by the prefix's own commit and closes.
        """

        levels = self.result_decl.levels
        count = len(levels)
        result_name = self.result_decl.name
        statements: List[llir.Stmt] = []
        for above in range(self.prefix_depth, count - 1):
            if (
                levels[above].kind is not LevelKind.COMPRESSED
                or levels[above + 1].kind is not LevelKind.DENSE
            ):
                continue
            below = above + 1
            while below < count and levels[below].kind is LevelKind.DENSE:
                below += 1
            stop = llir.Mul(
                left=llir.FunctionCall(name=f"{result_name}{above}_crd.size", args=[]),
                right=self._block_extent(above + 1, below),
            )
            if below == count:
                statements.append(
                    llir.FunctionCallStmt(
                        name=f"{result_name}_values.resize",
                        args=[stop, llir.Literal(0)],
                        result_storage=self._result_storage(
                            (RESULT_CRD, above, STORAGE_READ),
                            (RESULT_VALUES, None, STORAGE_WRITE),
                        ),
                    )
                )
            else:
                statements.append(self._drained_catch_up(below, stop))
        if not statements:
            return []
        return [
            llir.BlankLine(),
            llir.Comment("Complete the block below the last drained coordinate"),
            *statements,
        ]

    def _region_block_statements(self) -> List[llir.Stmt]:
        """The workspace, its producer nest, the drain, and the last block close."""

        position = self.prefix_depth
        producer = self.loops[position]
        produced: List[llir.Stmt]
        if producer.kind is _DENSE:
            produced = [llir.BlankLine(), self._lower_dense(position)]
        elif producer.kind is _SPARSE:
            produced = list(self._lower_sparse(position))
        else:
            produced = list(self._lower_merged(position))
        preamble: List[llir.Stmt] = []
        if self._drain_tracks_openings():
            preamble.append(
                llir.VarInit(
                    var=llir.Var(
                        name=f"{self.workspace_decl.name}_first",
                        type=llir.DataType.BOOL,
                    ),
                    value=llir.Literal(True),
                )
            )
        return [
            llir.Comment("Initialize workspaces"),
            self._workspace_init_statement(),
            *preamble,
            *produced,
            *self._block_drain_statements(),
            *self._drained_block_close_statements(),
        ]

    def _region_raw_loop_statements(self) -> List[llir.Stmt]:
        """The prefix nest (or the region at the root) and the final closes.

        ``_dense_prefix`` is the index of the first compressed level.  When it
        is a drained level below drained dense levels, its position array has
        one entry per cell of every dense level above it, and the drain closes
        it only up to its last entry, so one final catch-up closes the rest --
        the role a dense prefix loop's own close plays when it binds that
        level's parent.
        """

        levels = self.result_decl.levels
        prefix = self.prefix_depth
        first_compressed = self._dense_prefix
        statements: List[llir.Stmt]
        if prefix == 0:
            statements = list(self._region_block_statements())
        elif self.loops[0].kind is _SPARSE:
            statements = list(self._lower_sparse(0))
        elif self.loops[0].kind is _MERGED:
            statements = list(self._lower_merged(0))
        else:
            statements = [llir.BlankLine(), self._lower_dense(0)]
        if self._coordinate_result:
            # No root segment to close and no catch-up: a coordinate level has
            # no position array, and every drained entry stored its own
            # coordinates.
            return statements
        if levels[0].kind is LevelKind.COMPRESSED:
            statements.extend(
                [
                    llir.BlankLine(),
                    llir.Comment("Assembly compressed _level indices"),
                    self._assembly_result_pos_set(0),
                ]
            )
        elif first_compressed > prefix:
            statements.extend(
                [
                    llir.BlankLine(),
                    llir.Comment("Assembly compressed _level indices"),
                    self._drained_catch_up(
                        first_compressed, self._block_extent(0, first_compressed)
                    ),
                ]
            )
        elif _needs_stored_prefix_final_catch_up(self, first_compressed):
            statements.extend(_stored_prefix_final_statements(self, first_compressed))
        return statements

    def _reserve_reduction_accumulator_name(self) -> None:
        """Reserve the scalar this family's reduction sub-nest accumulates in.

        A dense-driven leaf level also reserves the structural flag its append
        is guarded by (see :meth:`_leaf_needs_structural_guard`).
        """

        if not self._reduction_depth:
            return
        self._reserve_generated_name(
            self._reduction_accumulator_name(),
            f"reduction accumulator of output tensor {self.result_decl.name!r}",
        )
        if self._leaf_needs_structural_guard():
            self._reserve_generated_name(
                self._structural_guard_name(),
                f"structural guard of output tensor {self.result_decl.name!r}",
            )

    def _leaf_needs_structural_guard(self) -> bool:
        """Whether the leaf's append waits on the reduction sub-nest having run.

        A result coordinate is stored exactly when the operands store something
        under it.  With a reduction sub-nest below the innermost result level,
        "something" is an entry that sub-nest visits, so the coordinate is
        appended exactly when the sub-nest ran at least once -- whatever drives
        the leaf loop.  A dense domain visits coordinates no operand stores
        anything under.  A stored stream visits only stored coordinates, but a
        stored coordinate may own an empty child segment, or a dense level of
        extent zero, and then stores nothing either.  The flag covers one
        operand's position range, dense levels flattened between stored ones,
        a zero-extent dense level, and coordinate intersections alike, and it
        never inspects a value: a stored zero, or contributions cancelling
        exactly, keep the key.

        A program that names the input whose entries the result stores
        (``LoopProgram.entries_of``, realized by :meth:`_driver_entry_input`)
        stores every entry the result loops visit, so its append is not guarded.
        """

        return self._reduction_depth > 0 and self._driver_entry is None

    def _driver_entry_input(self) -> Optional[SymbolId]:
        """The input whose stored entries are this COO result's entries, if one is.

        ``LoopProgram.entries_of`` names it.  Loop ``l`` binds result level ``l``
        (the chain checks it), and each such loop is a dense loop or walks one
        stored stream.  The result loops must walk the named input's levels in
        order, loop ``l`` its level ``l`` -- a stream loop over its cursor, or a
        dense loop over a dense level -- with a reduction sub-nest below them;
        they then visit its stored entries once each, in its storage order, and
        the result stores one entry for each, unguarded.  The entry at the
        input's leaf position ``p`` is the result's entry ``p``: the JIT entry
        check requires every compressed level to start at position 0 and end at
        its coordinate count, a dense level's positions are ``0 .. count - 1``
        by construction, and a COO input stores each coordinate once.  So the
        result is allocated at that input's entry count and each entry is
        written at that position, as the shipped compiler writes it (scalar
        accumulation).

        A program whose loops this family cannot make store those entries fails
        closed with ``unsupported_entries_of``: the append form would store only
        the entries the reduction reaches.
        """

        source = self.program.entries_of
        if source is None:
            return None
        levels = len(self.result_decl.levels)
        if (
            not self._coordinate_result
            or self._region_form
            or self._dense_blocks
            or not self._reduction_depth
            or len(self.loops) < levels
            or len(self.decls[source].levels) != levels
            or not all(
                self._walks_input_level(self.loops[level], source, level)
                for level in range(levels)
            )
            or any(
                type(node) in _TILE_STATEMENTS
                for node in _walk_declared_schema(self.program.body)
            )
        ):
            _fail(
                UNSUPPORTED_ENTRIES_OF,
                f"output {self.result_decl.name!r} stores the entries of input "
                f"{self.decls[source].name!r}, which needs a coordinate result "
                "whose loops walk that input's levels in order above a reduction "
                "sub-nest, with no tile in the nest",
            )
        return source

    def stored_entry_source(self) -> Optional[SymbolId]:
        return self._driver_entry

    def _walks_input_level(self, loop: _Loop, symbol: SymbolId, level: int) -> bool:
        """Whether ``loop`` visits every stored coordinate of ``symbol``'s ``level``
        once per stored parent, and nothing else."""

        if self._level_dimension(symbol, level) != loop.dimension:
            return False
        if loop.kind is _SPARSE:
            cursor = loop.cursors[0]
            return cursor.tensor == symbol and cursor.level == level
        if loop.kind is _DENSE:
            return self.decls[symbol].levels[level].kind is LevelKind.DENSE
        return False

    def _structural_guard_name(self) -> str:
        return f"{self.result_decl.name}_nonempty"

    def _structural_guard_var(self) -> llir.Var:
        return llir.Var(name=self._structural_guard_name(), type=llir.DataType.BOOL)

    def _reduction_accumulator_name(self) -> str:
        return f"{self.result_decl.name}_reduction"

    def _reduction_accumulator_var(self) -> llir.Var:
        return llir.Var(
            name=self._reduction_accumulator_name(),
            type=_scalar_llir_type(self.result_decl.dtype),
        )

    def _bound_prefix_leaf_statements(self, position: int) -> List[llir.Stmt]:
        """The accumulator, its reduction sub-nest, and the ordered append.

        Emitted inside the innermost assembly loop: one zeroed scalar local,
        the reduction sub-nest the shared loop machinery lowers, then the same
        checked value/coordinate appends every other leaf of this family emits
        -- reading the accumulator instead of an operand.
        """

        accumulator = self._reduction_accumulator_var()
        result_name = self.result_decl.name
        leaf_level = len(self.result_decl.levels) - 1
        position_name = f"p{result_name}{leaf_level}"
        guarded = self._leaf_needs_structural_guard()
        appends: List[llir.Stmt] = [
            llir.FunctionCallStmt(
                name=f"{result_name}_values.emplace_back",
                args=[llir.Var(name=accumulator.name, type=accumulator.type)],
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
            ),
            llir.Comment("Set coordinates"),
            llir.FunctionCallStmt(
                name=f"{result_name}{leaf_level}_crd.emplace_back",
                args=[
                    llir.Var(
                        name=self._loop_var_name(self.loops[position]),
                        type=llir.DataType.INT64,
                    )
                ],
                result_storage=self._result_storage(
                    (RESULT_CRD, leaf_level, STORAGE_WRITE)
                ),
            ),
            llir.Increment(var=llir.Var(name=position_name, type=llir.DataType.INT64)),
        ]
        appends = self._coordinate_entry_appends(
            appends, self._assembly_coordinates(leaf_level)
        )
        if self.result_decl.levels[leaf_level].kind is LevelKind.DENSE:
            # A dense leaf below a compressed level: the accumulator is one
            # cell of the block, written where a copy writes its value.  The
            # compressed coordinate above is committed by the block commit
            # only if a cell was written, so a guarded cell left unwritten
            # leaves it unstored.
            appends = self._dense_block_leaf_statements(
                llir.Var(name=accumulator.name, type=accumulator.type),
                llir.Increment(
                    var=llir.Var(name=position_name, type=llir.DataType.INT64)
                ),
            )
        guard_init: List[llir.Stmt] = []
        if guarded:
            guard = self._structural_guard_var()
            guard_init = [
                llir.VarInit(var=guard, value=llir.Literal(False, llir.DataType.BOOL))
            ]
            appends = [
                llir.IfThenElse(
                    cond=llir.Var(name=guard.name, type=llir.DataType.BOOL),
                    then_body=appends,
                )
            ]
        # The shared child dispatch owns the reduction sub-nest: its loops
        # assemble nothing, so they need this family's assembly overrides no
        # more than the generic target's loops do.  The sub-nest is a sum kept
        # in a register, so a schedule may keep a vector mark on its loops
        # (the shared rule decides which are safe).  With no vector decision
        # recorded the sub-nest carries no mark, as this family has always
        # emitted it.  Nor does it when each inner iteration also writes the
        # flag that records whether the sum ran (``guarded``): the loop
        # then carries two scalars, and the mark (no reduction clause) is
        # shown safe only for the one sum the shipped compiler's marked loops
        # carry.  A schedule naming such a loop is refused
        # (``unsupported_vector_loop``).
        reduction = _TargetLowering._loop_children(self, position)
        if self.program.vector_loops is not None and not guarded:
            mark_simd_on_reduction_loops(reduction)
        return [
            llir.Comment("Initialize the reduction accumulator"),
            llir.VarInit(
                var=accumulator,
                value=llir.Literal(
                    0.0 if self.result_decl.dtype.is_floating else 0,
                    accumulator.type,
                ),
            ),
            *guard_init,
            llir.BlankLine(),
            *reduction,
            llir.BlankLine(),
            *appends,
        ]

    def _lower_leaf(self) -> List[llir.Stmt]:
        """``C_reduction += <value>;`` at the bottom of the reduction sub-nest."""

        if self._region_form:
            return [self._insert_statement()]
        if not self._reduction_depth:
            return _TargetLowering._lower_leaf(self)
        return self._accumulate_statements(
            self._lower_value(cast(StoreReduce, self.leaf).value)
        )

    def _reduction_merged_case_stmts(
        self, loop: _Loop, aligned: Set[CursorId]
    ) -> Optional[List[llir.Stmt]]:
        """One alignment case of a merged loop in the reduction sub-nest.

        The same rule as a merged producer loop of a workspace region: a merge
        above the innermost loop descends into its child only in the
        fully-aligned case, since a one-sided branch would iterate a child
        stream the absent operand does not carry; the innermost merge
        accumulates the case's value, with the absent operand's identity
        folded in by the shared merged value lowering.
        """

        position = self.loop_positions[loop.index]
        if position != len(self.loops) - 1:
            if aligned != {cursor.cursor for cursor in loop.cursors}:
                _fail(
                    "unsupported_program_shape",
                    "a one-sided merge case above the innermost reduction "
                    "loop would need a child stream the absent operand does "
                    "not carry",
                )
            return self._loop_children(position)
        value = self._merged_case_value(cast(StoreReduce, self.leaf).value, aligned)
        if value is None:
            return None
        return self._accumulate_statements(value)

    def _accumulate_statements(self, value: llir.Expr) -> List[llir.Stmt]:
        """``C_reduction += value;`` and the structural flag the append reads."""

        accumulator = self._reduction_accumulator_var()
        stmts: List[llir.Stmt] = [
            llir.Assign(
                var=llir.Var(name=accumulator.name, type=llir.DataType.NO_TYPE),
                value=value,
                op=llir.AssignOp.ADD_ASSIGN,
            )
        ]
        if self._leaf_needs_structural_guard():
            stmts.append(
                llir.Assign(
                    var=llir.Var(
                        name=self._structural_guard_name(),
                        type=llir.DataType.NO_TYPE,
                    ),
                    value=llir.Literal(True, llir.DataType.BOOL),
                )
            )
        return stmts

    def _parent_append_statements(self, level: int) -> List[llir.Stmt]:
        """One conditional parent append plus child position close.

        ``level`` is the parent result level whose coordinate materializes
        exactly when the child level appended entries; the child position
        array then closes at the parent coordinate count — the exact
        legacy conditional-assembly spelling.
        """

        result_name = self.result_decl.name
        coord_name = self._loop_var_name(self.loops[level])
        child_position_index = llir.FunctionCall(
            name=f"{result_name}{level}_crd.size", args=[]
        )
        child_coordinate_count = llir.FunctionCall(
            name=f"{result_name}{level + 1}_crd.size", args=[]
        )
        # The two coordinate reads reach this statement through Python locals
        # rather than being nested in the constructor call, which changes nothing
        # about where the marker goes: it is one keyword on the call below, in
        # this same function.
        child_position_close = llir.FunctionCallStmt(
            name="scorch_vector_set",
            args=[
                llir.Var(
                    name=f"{result_name}{level + 1}_pos",
                    type=llir.DataType.NO_TYPE,
                ),
                child_position_index,
                child_coordinate_count,
            ],
            result_storage=self._result_storage(
                (RESULT_POS, level + 1, STORAGE_WRITE),
                (RESULT_CRD, level, STORAGE_READ),
                (RESULT_CRD, level + 1, STORAGE_READ),
            ),
            local_callable=False,
        )
        return [
            llir.IfThenElse(
                cond=llir.BinOp(
                    op="<",
                    left=llir.FunctionCall(
                        name=f"{result_name}{level + 1}_pos.back", args=[]
                    ),
                    right=llir.Var(
                        name=f"p{result_name}{level + 1}",
                        type=llir.DataType.INT64,
                    ),
                ),
                then_body=[
                    llir.FunctionCallStmt(
                        name=f"{result_name}{level}_crd.push_back",
                        args=[llir.Var(name=coord_name, type=llir.DataType.INT64)],
                        result_storage=self._result_storage(
                            (RESULT_CRD, level, STORAGE_WRITE)
                        ),
                    ),
                    llir.Increment(
                        var=llir.Var(
                            name=f"p{result_name}{level}",
                            type=llir.DataType.INT64,
                        )
                    ),
                ],
                result_storage=self._result_storage(
                    (RESULT_POS, level + 1, STORAGE_READ)
                ),
            ),
            child_position_close,
        ]

    def _cursors_bound_above(self, position: int) -> Set[CursorId]:
        """The cursors every iteration of the loop at ``position`` finds bound.

        A single-cursor loop binds its cursor for its whole body, and an
        intersection runs its body only where both of its cursors align.  A
        union is left out: which of its cursors is aligned depends on the case,
        and its one-sided descent is lowered separately.
        """

        bound: Set[CursorId] = set()
        for enclosing in self.loops[:position]:
            if enclosing.kind is _SPARSE or (
                enclosing.kind is _MERGED
                and cast(MergedSparseFor, enclosing.node).mode is MergeMode.INTERSECTION
            ):
                bound.update(cursor.cursor for cursor in enclosing.cursors)
        return bound

    def _merged_case_stmts(
        self, loop: _Loop, aligned: Set[CursorId]
    ) -> Optional[List[llir.Stmt]]:
        position = self.loop_positions[loop.index]
        if self._region_form and position >= self.prefix_depth:
            # A merged producer loop writes the workspace.  A merged prefix
            # loop (an intersection) assembles its level like any other
            # prefix loop, below.
            return self._region_merged_case_stmts(loop, aligned)
        if self._reduction_depth and position >= self._assembly_depth:
            return self._reduction_merged_case_stmts(loop, aligned)
        if position == self._assembly_depth - 1 and self._reduction_depth:
            # An intersection driving the innermost bound level: its one case
            # holds the accumulator, the reduction sub-nest and the append.
            if not all(cursor.cursor in aligned for cursor in loop.cursors):
                return None
            return self._bound_prefix_leaf_statements(position)
        if position == self._assembly_depth - 1 and not self._region_form:
            # The leaf value may read an operand whose last stored level an
            # enclosing loop iterates (an outer product: ``A[i, j] * B[k, l]``
            # reads A at the ``j`` loop's cursor).  That cursor is bound here
            # whatever this loop's case, so it is aligned, not defaulted.
            leaf_stmts = super()._merged_case_stmts(
                loop, aligned | self._cursors_bound_above(position)
            )
            if leaf_stmts is None:
                return leaf_stmts
            result_name = self.result_decl.name
            leaf_level = len(self.result_decl.levels) - 1
            if (
                len(leaf_stmts) != 4
                or type(leaf_stmts[0]) is not llir.Assign
                or type(leaf_stmts[1]) is not llir.Comment
                or type(leaf_stmts[2]) is not llir.Assign
                or type(leaf_stmts[3]) is not llir.Increment
            ):
                _fail(
                    "unsupported_program_shape",
                    "the multi-compressed leaf no longer has the canonical "
                    "value/coordinate append shape",
                )
            value_store = cast(llir.Assign, leaf_stmts[0])
            coordinate_store = cast(llir.Assign, leaf_stmts[2])
            if self.result_decl.levels[leaf_level].kind is LevelKind.DENSE:
                return self._dense_block_leaf_statements(
                    value_store.value, cast(llir.Increment, leaf_stmts[3])
                )
            # This converts the base class's two indexed stores into appends and
            # keeps only their VALUES, discarding the targets -- including the
            # ``RESULT_WRITE`` access provenance the base class put on the value
            # store's ``ArrayAccess``.  So the statement marker here restates a
            # fact the conversion drops rather than duplicating a surviving one.
            return self._coordinate_entry_appends(
                [
                    llir.FunctionCallStmt(
                        name=f"{result_name}_values.emplace_back",
                        args=[value_store.value],
                        result_storage=self._result_storage(
                            (RESULT_VALUES, None, STORAGE_WRITE)
                        ),
                    ),
                    leaf_stmts[1],
                    llir.FunctionCallStmt(
                        name=f"{result_name}{leaf_level}_crd.emplace_back",
                        args=[coordinate_store.value],
                        result_storage=self._result_storage(
                            (RESULT_CRD, leaf_level, STORAGE_WRITE)
                        ),
                    ),
                    leaf_stmts[3],
                ],
                self._assembly_coordinates(leaf_level),
            )
        aligned_tensors = {
            cursor.tensor for cursor in loop.cursors if cursor.cursor in aligned
        }
        loop_tensors = {cursor.tensor for cursor in loop.cursors}
        if cast(MergedSparseFor, loop.node).mode is MergeMode.DENSE_UNION:
            # An operand dense at this level is present at every coordinate,
            # in every case -- unless the entry its dense level hangs from is
            # absent (``sds`` inside a case of the union over its first level
            # in which it did not align).  Then it stores nothing under this
            # loop and takes no part in any case.
            dense_side = {
                tensor
                for tensor in set(self._united_operands) - loop_tensors
                if not self._operand_absent_here(
                    tensor, self._dense_level_at_dimension(tensor, loop.dimension)
                )
            }
            aligned_tensors |= dense_side
            loop_tensors |= dense_side
        if not aligned_tensors:
            # No operand stores this coordinate, so the case appends nothing.
            return None
        if aligned_tensors == loop_tensors or len(aligned_tensors) > 1:
            # Every operand present, or (three or more operands) several: the
            # child levels merge as they are; an absent operand's child
            # stream is the empty segment (its cursor's alignment is false
            # here), so its merges run only their present operands' points.
            child_stmts = self._child_stream_statements(position)
        else:
            # A one-sided case drains the single present operand's whole
            # subtree in stored order.
            child_stmts = self._one_sided_stream_statements(
                position + 1, next(iter(aligned_tensors))
            )
        if self.result_decl.levels[position].kind is LevelKind.DENSE:
            # An intersection driving a dense level inside a block: the level's
            # position is resolved from the coordinate the two cursors agree
            # on, so the cells it skips are caught up exactly as below a stored
            # stream, and a compressed child is closed per visited cell.
            if self._owns_child_close(position):
                return [
                    *_stored_prefix_open_statements(self, position),
                    *child_stmts,
                    *_stored_prefix_close_statements(self, position),
                ]
            return child_stmts
        return [
            *self._dense_block_open_statements(position),
            *child_stmts,
            *self._compressed_level_close_statements(position),
        ]

    def _assembly_coordinates(self, levels: int) -> List[llir.Expr]:
        """The coordinates the assembly loops bind for result levels ``0 ..
        levels - 1``: loop ``position`` binds result level ``position``."""

        return [
            llir.Var(
                name=self._loop_var_name(self.loops[level]),
                type=llir.DataType.INT64,
            )
            for level in range(levels)
        ]

    def _levels_bounded_in_kernel(self) -> Tuple[int, ...]:
        """Every level of every dense block of the result: each block is checked
        where it opens (:meth:`_dense_block_open_statements`).  A coordinate
        result has no dense block below a compressed level."""

        if self._coordinate_result:
            return ()
        return tuple(
            level
            for first, last in dense_blocks(self._result_level_types())
            for level in range(first, last + 1)
        )

    def _dense_block_open_statements(
        self, position: int, parent_position: Optional[llir.Expr] = None
    ) -> List[llir.Stmt]:
        """What a compressed level's body starts with when a dense block is below.

        The check that the block the coordinate opens ends within the position
        bound (``torch_cpp_abi.dense_block_check``), before the child forms and
        narrows the block's positions; the block's commit
        (:meth:`_dense_block_commit_statements`) ends the same body.
        ``parent_position`` is the coordinate's position where it is not the
        pending one (a drained level's, which is already appended).
        """

        levels = self.result_decl.levels
        if (
            self._coordinate_result
            or position + 1 >= len(levels)
            or levels[position].kind is not LevelKind.COMPRESSED
            or levels[position + 1].kind is not LevelKind.DENSE
        ):
            return []
        level_types = self._result_level_types()
        if all(first != position + 1 for first, _ in dense_blocks(level_types)):
            return []
        return [
            dense_block_check(
                None,
                self.result_decl.name,
                level_types,
                position + 1,
                parent_position,
            )
        ]

    def _compressed_level_close_statements(self, position: int) -> List[llir.Stmt]:
        """What a compressed level's loop body ends with, after its child.

        Below it is either another compressed level, whose appends decide this
        coordinate through the conditional parent append, or a dense block,
        whose writes decide it through the block commit.
        """

        if self._coordinate_result:
            # Every entry stored this level's coordinate with its own append.
            return []
        if self.result_decl.levels[position + 1].kind is LevelKind.DENSE:
            return self._dense_block_commit_statements(position + 1)
        return [
            llir.BlankLine(),
            llir.Comment("Assembly compressed _level indices"),
            *self._parent_append_statements(position),
        ]

    def _resolves_after_catch_up(self, loop: _Loop) -> bool:
        """Whether a stored loop over dense level 0 resolves its result position late.

        The catch-up of the compressed level below a stored level 0 reads only
        the coordinate, so it and the level's own position resolve
        (``int pC0 = i;``) are independent; the shipped compiler emits the
        catch-up first, and so does this target, so the two emit one text.
        """

        return (
            loop.kind is _SPARSE
            and self._dense_prefix == 1
            and self.loop_positions.get(loop.index) == 0
            and self._assembly_depth > 1
        )

    def _result_resolves_at(self, loop: _Loop) -> List[llir.Stmt]:
        if (
            self._region_form
            and self.loop_positions.get(loop.index, -1) >= self.prefix_depth
        ):
            # A producer loop writes the workspace; the drain resolves the
            # drained levels' positions itself.
            return []
        if self._resolves_after_catch_up(loop):
            # Emitted after the catch-up, by ``_loop_children``.
            return []
        return _TargetLowering._result_resolves_at(self, loop)

    def _owns_block_catch_up(self, position: int) -> bool:
        """Whether this loop's dense result level closes a compressed child.

        A dense level below a compressed one owns one position of its
        compressed child per cell, numbered from the pending position of the
        compressed level above (``pC0 * C1_size + j``), so it catches the child
        up before its cell and closes it after, exactly as the dense prefix's
        innermost level does for the first compressed level.
        """

        levels = self.result_decl.levels
        return (
            self._dense_blocks
            and self._dense_prefix < position < len(levels) - 1
            and position < self._assembly_depth
            and levels[position].kind is LevelKind.DENSE
            and levels[position + 1].kind is LevelKind.COMPRESSED
        )

    def _owns_child_close(self, position: int) -> bool:
        """Whether the assembly loop at ``position`` closes a compressed child.

        The innermost dense prefix level closes the first compressed level, and
        a dense level inside a block closes the compressed level below it.  A
        loop past the assembly depth (a reduction or producer loop) closes
        nothing, and neither does one whose child level is dense: with a region,
        the first compressed level can lie below drained dense levels, and the
        drain closes it.
        """

        levels = self.result_decl.levels
        return (
            position < self._assembly_depth
            and position + 1 < len(levels)
            and levels[position + 1].kind is LevelKind.COMPRESSED
            and (
                position == self._dense_prefix - 1
                or self._owns_block_catch_up(position)
            )
        )

    def _dense_block_leaf_statements(
        self, value: llir.Expr, advance: llir.Increment
    ) -> List[llir.Stmt]:
        """Store one cell of a dense block of values below a compressed level.

        The value vector grows with zeros up to the cell first, so cells the
        loops skipped read as zero, then the cell is set in range -- the
        shipped compiler's spelling (``dense_block_leaf_store``), so the two
        emit one text.
        """

        return [*self._dense_cell_store(value), advance]

    def _dense_cell_store(self, value: llir.Expr) -> List[llir.Stmt]:
        """Grow the values with zeros up to the leaf position, then set it."""

        result_name = self.result_decl.name
        values_name = f"{result_name}_values"
        leaf_level = len(self.result_decl.levels) - 1
        position = llir.Var(
            name=f"p{result_name}{leaf_level}", type=llir.DataType.INT64
        )
        write = self._result_storage((RESULT_VALUES, None, STORAGE_WRITE))
        return [
            llir.IfThenElse(
                cond=llir.BinOp(
                    op="<=",
                    left=llir.FunctionCall(name=f"{values_name}.size", args=[]),
                    right=position,
                ),
                then_body=[
                    llir.FunctionCallStmt(
                        name=f"{values_name}.resize",
                        args=[
                            llir.Add(
                                llir.Var(name=position.name, type=position.type),
                                llir.Literal(1),
                            ),
                            llir.Literal(0),
                        ],
                        result_storage=write,
                    )
                ],
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_READ)
                ),
            ),
            llir.FunctionCallStmt(
                name="scorch_vector_set",
                args=[
                    llir.Var(name=values_name, type=llir.DataType.NO_TYPE),
                    llir.Var(name=position.name, type=position.type),
                    value,
                ],
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
                local_callable=False,
            ),
        ]

    def _dense_block_commit_statements(self, level: int) -> List[llir.Stmt]:
        """Commit the compressed coordinate above a dense block, if it was written.

        ``level`` is the dense level directly below compressed level
        ``level - 1``.  The dense levels from there down form one block of
        ``B`` cells (the product of their extents) per stored coordinate, at
        ``q * B`` where ``q`` is the coordinate's pending position.  Below the
        block is either the value vector or a compressed level K.  The subtree
        wrote exactly when the operands store something under the coordinate:
        the value vector grew past the block's start, or K appended since the
        block opened (``K_pos[q * B]`` is K's count at the block's start, because
        every earlier block was padded to its end when it committed).

        Committed: pad the block to its end, append the coordinate, advance
        ``q``.  Not committed: drop the position entries of K the visited
        cells closed.  The shipped compiler's spelling (``dense_block_commit``),
        so the two emit one text.
        """

        levels = self.result_decl.levels
        result_name = self.result_decl.name
        block_end = level
        while block_end < len(levels) and levels[block_end].kind is LevelKind.DENSE:
            block_end += 1

        def int64(name: str) -> llir.Var:
            return llir.Var(name=name, type=llir.DataType.INT64)

        block: llir.Expr = int64(f"{result_name}{level}_size")
        for inner in range(level + 1, block_end):
            block = llir.Mul(left=block, right=int64(f"{result_name}{inner}_size"))
        parent_position = int64(f"p{result_name}{level - 1}")
        block_start = llir.Mul(left=parent_position, right=block)
        block_stop = llir.Mul(
            left=llir.Add(parent_position, llir.Literal(1)), right=block
        )

        rollback: List[llir.Stmt] = []
        if block_end == len(levels):
            values_name = f"{result_name}_values"
            written: llir.Expr = llir.BinOp(
                op=">",
                left=llir.FunctionCall(name=f"{values_name}.size", args=[]),
                right=block_start,
            )
            written_marker = self._result_storage((RESULT_VALUES, None, STORAGE_READ))
            pad: List[llir.Stmt] = [
                llir.FunctionCallStmt(
                    name=f"{values_name}.resize",
                    args=[block_stop, llir.Literal(0)],
                    result_storage=self._result_storage(
                        (RESULT_VALUES, None, STORAGE_WRITE)
                    ),
                )
            ]
        else:
            below = block_end
            pos_name = f"{result_name}{below}_pos"
            crd_size = llir.FunctionCall(name=f"{result_name}{below}_crd.size", args=[])
            pos_index = int64(f"{result_name}{below}_pos_index")
            written = llir.BinOp(
                op=">",
                left=crd_size,
                right=llir.ArrayAccess(
                    array=llir.Var(name=pos_name, type=llir.DataType.STD_VECTOR_C_INT),
                    index=block_start,
                ),
            )
            written_marker = self._result_storage(
                (RESULT_CRD, below, STORAGE_READ), (RESULT_POS, below, STORAGE_READ)
            )
            pad = [
                llir.ForLoop(
                    init=None,
                    cond=llir.BinOp(op="<", left=pos_index, right=block_stop),
                    update=llir.Increment(var=pos_index),
                    body=[
                        llir.Assign(
                            var=llir.ArrayAccess(
                                array=llir.Var(
                                    name=pos_name,
                                    type=llir.DataType.STD_VECTOR_C_INT,
                                ),
                                index=llir.Add(pos_index, llir.Literal(1)),
                            ),
                            value=crd_size,
                            result_storage=self._result_storage(
                                (RESULT_POS, below, STORAGE_WRITE),
                                (RESULT_CRD, below, STORAGE_READ),
                            ),
                        )
                    ],
                )
            ]
            rollback = [
                llir.FunctionCallStmt(
                    name=f"{pos_name}.resize",
                    args=[llir.Add(block_start, llir.Literal(1))],
                    result_storage=self._result_storage(
                        (RESULT_POS, below, STORAGE_WRITE)
                    ),
                ),
                llir.Assign(var=pos_index, value=block_start),
            ]
        return [
            llir.BlankLine(),
            llir.Comment(
                "Commit the compressed coordinate above a written dense block"
            ),
            llir.IfThenElse(
                cond=written,
                then_body=[
                    *pad,
                    llir.FunctionCallStmt(
                        name=f"{result_name}{level - 1}_crd.push_back",
                        args=[
                            llir.Var(
                                name=self._loop_var_name(self.loops[level - 1]),
                                type=llir.DataType.INT,
                            )
                        ],
                        result_storage=self._result_storage(
                            (RESULT_CRD, level - 1, STORAGE_WRITE)
                        ),
                    ),
                    llir.Increment(var=parent_position),
                ],
                else_body=rollback or None,
                result_storage=written_marker,
            ),
        ]

    def _child_stream_statements(self, position: int) -> List[llir.Stmt]:
        """The child loop below one assembly level, by driver kind.

        Every level below the dense prefix nests a stream loop.  A dense
        prefix level that is not the innermost one nests the next dense
        prefix loop instead: it owns no coordinate stream and no conditional
        parent append, because the whole prefix flattens into one segment
        number for the first compressed level.
        """

        if self._region_form and position == self.prefix_depth - 1:
            return self._region_block_statements()
        child = self.loops[position + 1]
        if child.kind is _DENSE:
            # A dense child nests a dense loop: the next prefix loop inside the
            # dense prefix, keyed on the child's own position because a stored
            # prefix level legitimately nests a dense prefix level below it, or
            # a dense-domain compressed level, which ``_loop_children`` guards.
            return [llir.BlankLine(), self._lower_dense(position + 1)]
        if child.kind is _SPARSE:
            return self._lower_sparse(position + 1)
        if child.kind is _MERGED:
            return self._lower_merged(position + 1)
        _fail(
            "unsupported_program_shape",
            "a multi-compressed assembly level must nest a stream loop",
        )
        raise AssertionError("unreachable")

    def _dense_loop_owns_result_assembly(self, position: int, loop: _Loop) -> bool:
        """Only the innermost dense prefix loop closes the first compressed level.

        With one dense parent this is the outermost loop and reduces exactly
        to the generic rule.  With several, the outer dense loops complete no
        child segment on their own -- the segment number is the flattened
        dense coordinate -- so they own neither the catch-up nor the close.
        """

        return loop.kind is _DENSE and self._owns_child_close(position)

    def _assembly_catch_up_bound(self, loop: _Loop) -> llir.Expr:
        """The flattened dense-prefix coordinate this loop has reached.

        The first compressed result level owns one segment per cell of the
        dense prefix, numbered in the prefix's own lexicographic order.  That
        number is ``(((i0 * E1) + i1) * E2 + i2) ...`` over the dense prefix
        loops and their own iteration bounds -- the same bound spellings the
        emitted ``for`` statements use, so the arithmetic cannot disagree with
        the iteration space.  A single dense parent degenerates to ``i0``,
        which is the inherited spelling byte for byte.  A dense level below a
        compressed one numbers its child's segments from the pending position
        of the level above instead.
        """

        position = self.loop_positions[loop.index]
        if position >= self._dense_prefix:
            # A dense level below a compressed one: its cell's position is the
            # pending position of the level above times this level's extent,
            # plus the coordinate -- what its dense position resolve assigns.
            result_name = self.result_decl.name
            return llir.Add(
                llir.Mul(
                    left=llir.Var(
                        name=f"p{result_name}{position - 1}",
                        type=llir.DataType.INT64,
                    ),
                    right=llir.Var(
                        name=f"{result_name}{position}_size",
                        type=llir.DataType.INT64,
                    ),
                ),
                llir.Var(name=self._loop_var_name(loop), type=llir.DataType.INT),
            )
        prefix = self._dense_prefix
        if prefix <= 1:
            return _TargetLowering._assembly_catch_up_bound(self, loop)
        flattened: llir.Expr = llir.Var(
            name=self._loop_var_name(self.loops[0]),
            type=llir.DataType.INT,
        )
        for position in range(1, prefix):
            inner = self.loops[position]
            flattened = llir.Add(
                left=llir.Mul(
                    left=flattened,
                    right=self._loop_bound_var(inner),
                ),
                right=llir.Var(
                    name=self._loop_var_name(inner),
                    type=llir.DataType.INT,
                ),
            )
        return flattened

    def _dense_at_dimension(self, tensor: SymbolId, dimension: DimensionId) -> bool:
        """Whether ``tensor`` stores a dense level for ``dimension``."""

        decl = self.decls[tensor]
        return any(
            decl.dimensions[level.mode] == dimension and level.kind is LevelKind.DENSE
            for level in decl.levels
        )

    def _dense_level_at_dimension(
        self, tensor: SymbolId, dimension: DimensionId
    ) -> int:
        """The storage level at which ``tensor`` stores ``dimension`` densely."""

        decl = self.decls[tensor]
        for number, level in enumerate(decl.levels):
            if (
                decl.dimensions[level.mode] == dimension
                and level.kind is LevelKind.DENSE
            ):
                return number
        _fail(
            "unsupported_program_shape",
            "a dense union's other operands store its coordinate densely",
        )
        raise AssertionError("unreachable")

    def _one_sided_dense_statements(
        self, position: int, tensor: SymbolId
    ) -> List[llir.Stmt]:
        """One operand's drain at a level where it is dense.

        Below a dense-union case in which only the dense operand is present,
        its subtree is drained level by level: at a level the operand stores
        densely (the other operand's stream merged there by a DENSE_UNION)
        every coordinate of the dimension is visited, its dense position
        resolved, and the child drained; the leaf appends the operand's value
        at every coordinate, because dense storage holds every cell.
        """

        loop = self.loops[position]
        dense_union = (
            loop.kind is _MERGED
            and cast(MergedSparseFor, loop.node).mode is MergeMode.DENSE_UNION
        )
        if not (
            (dense_union or loop.kind is _DENSE)
            and self._dense_at_dimension(tensor, loop.dimension)
        ):
            _fail(
                "unsupported_program_shape",
                "a one-sided drain visits every coordinate only where the "
                "operand is dense and the level is a dense union or a dense "
                "loop",
            )
        dimension_name = self._loop_var_name(loop)
        input_resolves = self._input_resolves_at(loop)
        resolves: List[llir.Stmt] = [
            *(
                [llir.Comment("Resolve dense coordinates"), *input_resolves]
                if input_resolves
                else []
            ),
            *self._one_sided_result_resolves(position, loop),
        ]
        body: List[llir.Stmt]
        if position == self._assembly_depth - 1:
            leaf_stmts = self._merged_case_stmts(loop, set())
            if leaf_stmts is None:
                _fail(
                    "unsupported_program_shape",
                    "a dense drain leaf must append the dense operand's value",
                )
            body = [*resolves, *leaf_stmts]
        else:
            body = self._one_sided_level_statements(
                position,
                self._one_sided_stream_statements(position + 1, tensor),
                resolves,
            )
        loop_var = llir.Var(name=dimension_name, type=llir.DataType.INT64)
        for_loop = llir.ForLoop(
            init=llir.VarInit(var=loop_var, value=llir.Literal(0)),
            cond=llir.BinOp(
                op="<",
                left=loop_var,
                right=(
                    self._dense_union_bound(loop)
                    if dense_union
                    else self._loop_bound_var(loop)
                ),
            ),
            update=llir.Increment(var=loop_var),
            body=body,
        )
        for_loop.scorch_index_var = dimension_name
        return [for_loop]

    def _one_sided_level_statements(
        self,
        position: int,
        child: List[llir.Stmt],
        resolves: Sequence[llir.Stmt] = (),
    ) -> List[llir.Stmt]:
        """A one-sided drain's non-leaf level around its drained child.

        A compressed level closes exactly as in a merged case (its conditional
        parent append, or the commit of the dense block below it).  A dense
        level stores no coordinate: when its child is compressed it owns that
        child's segments, caught up before the cell and closed after it, as
        the merged case does (``_owns_child_close``); otherwise the compressed
        level above it commits the block.

        ``resolves`` are the positions a dense drain's loop resolves in its
        body.  They follow the catch-up, the order ``_lower_dense`` and the
        legacy lattice give the same loop when every operand is present.
        """

        if self.result_decl.levels[position].kind is LevelKind.DENSE:
            if self._owns_child_close(position):
                return [
                    *_stored_prefix_open_statements(self, position),
                    *resolves,
                    *child,
                    *_stored_prefix_close_statements(self, position),
                ]
            return [*resolves, *child]
        return [
            *resolves,
            *self._dense_block_open_statements(position),
            *child,
            *self._compressed_level_close_statements(position),
        ]

    def _one_sided_result_resolves(self, position: int, loop: _Loop) -> List[llir.Stmt]:
        """A one-sided drain's result position on a dense block level.

        The drain writes the dense block cell its coordinate names, so it
        resolves that cell's position as the merged loop's body does.  A
        compressed result level is appended, and resolves nothing here.
        """

        if self.result_decl.levels[position].kind is not LevelKind.DENSE:
            return []
        resolves = self._result_resolves_at(loop)
        if not resolves:
            return []
        return [
            llir.Comment("Resolve index into dense level of values array"),
            *resolves,
        ]

    def _dense_union_splits_cases(self, position: int) -> bool:
        # Every assembly level owns its compressed level's append, so a dense
        # union splits by alignment at every depth, each case draining what
        # its present operands store.
        return True

    def _one_sided_cursor(self, position: int, tensor: SymbolId) -> SparseCursorDecl:
        for cursor in self.loops[position].cursors:
            if cursor.tensor == tensor:
                return cursor
        _fail(
            "unsupported_program_shape",
            "a one-sided union drain requires the aligned operand's cursor "
            "at every child level",
        )
        raise AssertionError("unreachable")

    def _one_sided_stream_statements(
        self, position: int, tensor: SymbolId
    ) -> List[llir.Stmt]:
        """``_one_sided_drain_statements`` with this level's alignment fixed.

        In a one-sided drain only ``tensor`` is present: its own cursor at
        this level is aligned at every drained coordinate and every other
        operand's cursor here is not, so a read guarded by one of those
        cursors (a dense level below it) drops out instead of testing a
        coordinate the drain never loads.
        """

        loop = self.loops[position]
        saved = getattr(self, "_alignment_override", {})
        self._alignment_override = {
            **saved,
            **{cursor.cursor: cursor.tensor == tensor for cursor in loop.cursors},
        }
        try:
            return self._one_sided_drain_statements(position, tensor)
        finally:
            self._alignment_override = saved

    def _one_sided_drain_statements(
        self, position: int, tensor: SymbolId
    ) -> List[llir.Stmt]:
        """One operand's ordered subtree drain below a one-sided union case.

        Emits the exact single-cursor stream loop the legacy union lattice
        produces for the aligned operand — the ``_end`` iterator init, the
        stored-order ``for`` over the operand's own child segment, the
        folded leaf appends (the absent operand's default folds away), and
        the same conditional parent append and child close every assembly
        level owns.
        """

        loop = self.loops[position]
        if all(cursor.tensor != tensor for cursor in loop.cursors):
            return self._one_sided_dense_statements(position, tensor)
        cursor = self._one_sided_cursor(position, tensor)
        dimension_name = self._loop_var_name(loop)
        position_name = self._cursor_position_name(cursor)
        if position == self._assembly_depth - 1:
            leaf_stmts = self._merged_case_stmts(loop, {cursor.cursor})
            if leaf_stmts is None:
                _fail(
                    "unsupported_program_shape",
                    "a one-sided union leaf must append its stored entries",
                )
            child_body: List[llir.Stmt] = leaf_stmts
        else:
            # A coordinate result's drained entries stored this level's
            # coordinate themselves (``_compressed_level_close_statements``).
            child_body = self._one_sided_level_statements(
                position, self._one_sided_stream_statements(position + 1, tensor)
            )
        coordinate = self._cursor_is_coordinate(cursor)
        run_end = self._coordinate_run_end(cursor) if coordinate else None
        body: List[llir.Stmt] = [
            llir.Comment("Resolve coordinates"),
            llir.VarInit(
                var=llir.Var(name=dimension_name, type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_crd_array(cursor),
                    index=llir.Var(name=position_name, type=llir.DataType.INT),
                ),
            ),
            llir.BlankLine(),
            *(
                self._coordinate_run_scan(
                    cursor, llir.Var(name=dimension_name, type=llir.DataType.INT)
                )
                if coordinate
                else []
            ),
            *self._one_sided_result_resolves(position, loop),
            *child_body,
        ]
        position_var = llir.Var(name=position_name, type=llir.DataType.INT)
        if coordinate:
            # A coordinate level stores no position array: the drain starts
            # where its parent stands (level 0 at the first entry) and ends
            # where the parent's run ends -- the run scan of the parent's
            # loop, or the stored entry count at level 0 -- and a level with
            # a level below it steps over the run it descended.
            if cursor.level == 0:
                _fail(
                    "unsupported_program_shape",
                    "a one-sided drain of a coordinate tensor's first level "
                    "is lowered by the merged loop's tail",
                )
            for_loop = llir.ForLoop(
                init=llir.VarInit(
                    var=llir.Var(name=position_name, type=llir.DataType.INT),
                    value=self._cursor_parent_var(cursor),
                ),
                cond=llir.BinOp(
                    op="<",
                    left=position_var,
                    right=llir.Var(name=f"{position_name}_end", type=llir.DataType.INT),
                ),
                update=(
                    llir.Increment(var=position_var)
                    if run_end is None
                    else llir.Assign(var=position_var, value=run_end)
                ),
                body=body,
            )
            for_loop.scorch_index_var = dimension_name
            return [llir.Comment("Initialize iterators"), for_loop]
        for_loop = llir.ForLoop(
            init=llir.VarInit(
                var=llir.Var(name=position_name, type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_pos_array(cursor),
                    index=self._cursor_parent_index(cursor, 0),
                ),
            ),
            cond=llir.BinOp(
                op="<",
                left=position_var,
                right=llir.Var(name=f"{position_name}_end", type=llir.DataType.INT),
            ),
            update=llir.Increment(
                var=llir.Var(name=position_name, type=llir.DataType.INT)
            ),
            body=body,
        )
        for_loop.scorch_index_var = dimension_name
        return [
            llir.Comment("Initialize iterators"),
            llir.VarInit(
                var=llir.Var(
                    name=f"{position_name}_end",
                    type=llir.DataType.INT,
                ),
                value=llir.ArrayAccess(
                    array=self._cursor_pos_array(cursor),
                    index=self._cursor_parent_index(cursor, 1),
                ),
            ),
            llir.BlankLine(),
            for_loop,
        ]

    def _loop_children(self, position: int) -> List[llir.Stmt]:
        """Single-cursor levels append the leaf or the child stream.

        A single-cursor stream loop appends its level's entries in stored
        order: the leaf level emits the checked value/coordinate appends,
        and every other level nests its child stream followed by the same
        conditional parent append and child close the merged levels own.

        Below the innermost assembly loop the bound-prefix family nests a
        reduction sub-nest whose loops assemble nothing; those positions are
        dispatched by the shared child machinery unchanged.
        """

        loop = self.loops[position]
        if position >= self._assembly_depth:
            return _TargetLowering._loop_children(self, position)
        if position == self._assembly_depth - 1 and not self._region_form:
            if self._reduction_depth:
                return self._bound_prefix_leaf_statements(position)
            leaf_stmts = self._merged_case_stmts(
                loop, {cursor.cursor for cursor in loop.cursors}
            )
            if leaf_stmts is None:
                _fail(
                    "unsupported_program_shape",
                    "a single-cursor assembly leaf must append its stored " "entries",
                )
            return leaf_stmts
        if self.result_decl.levels[position].kind is LevelKind.DENSE:
            # A dense result level stores no coordinate, so it never emits the
            # conditional parent append.  A dense-driven prefix level closes its
            # child through the catch-up ``_lower_dense`` emits; a stored one
            # owns the same catch-up and close here, for the reason
            # ``_owns_stored_prefix_assembly`` states.  Keyed on the RESULT
            # level rather than the loop's driver: before a stored prefix level
            # existed the two agreed, and only the result level is the fact that
            # decides whether a coordinate is appended.
            children = self._child_stream_statements(position)
            if self._sparse_loop_opens_stored_prefix(position):
                late_resolves: List[llir.Stmt] = []
                if self._resolves_after_catch_up(loop):
                    resolves = _TargetLowering._result_resolves_at(self, loop)
                    if resolves:
                        late_resolves = [
                            llir.Comment(
                                "Resolve index into dense level of values array"
                            ),
                            *resolves,
                        ]
                return [
                    *_stored_prefix_open_statements(self, position),
                    # ``_run_scan_follows_catch_up``: the legacy order.
                    *(
                        self._coordinate_run_scan_at(position)
                        if self._run_scan_follows_catch_up(position)
                        else []
                    ),
                    *late_resolves,
                    *children,
                    *_stored_prefix_close_statements(self, position),
                ]
            return children
        return [
            *self._dense_block_open_statements(position),
            *self._child_stream_statements(position),
            *self._compressed_level_close_statements(position),
        ]

    def _sparse_loop_opens_stored_prefix(self, position: int) -> bool:
        """Whether a sparse loop's children open with the stored prefix's
        catch-up: it drives a dense result level that closes a compressed
        child (the branch of :meth:`_loop_children` that emits it)."""

        return (
            position < self._assembly_depth
            and (position != self._assembly_depth - 1 or self._region_form)
            and self.result_decl.levels[position].kind is LevelKind.DENSE
            and self.loops[position].kind is _SPARSE
            and self._owns_child_close(position)
        )

    def _run_scan_follows_catch_up(self, position: int) -> bool:
        # Only where the catch-up is the first thing the loop does: a level
        # whose result position is resolved before its catch-up (a dense
        # level below the first one) scans before either, in the base order.
        return self._sparse_loop_opens_stored_prefix(
            position
        ) and self._resolves_after_catch_up(self.loops[position])

    def _dense_assembly_close_level(self, position: int) -> int:
        return position + 1

    # -- assembly strategy ----------------------------------------------------

    def supported_assemblies(self) -> Tuple[str, ...]:
        """The serial single pass and the two-pass pair.

        The shipped compiler assembles these programs in two parallel passes
        around a workspace.  This family's nest needs no workspace -- each result
        entry is one reduction appended in loop order -- and the shared two-phase
        pass rewrites that same nest into a count loop and a fill loop, on the
        programs :meth:`two_pass_assembly_legal` admits.  The chunked single
        pass is not emitted by this family.
        """

        return tuple(
            strategy
            for strategy in SPARSE_ASSEMBLY_STRATEGIES
            if strategy == DEFAULT_SERIAL_STRATEGY or strategy in TWO_PASS_STRATEGIES
        )

    def two_pass_assembly_legal(self) -> bool:
        """Whether this program CAN be assembled by counting first.

        Structural, extent-free, and about correctness only.  The shared pass
        replaces the outermost loop with a count loop and a fill loop whose
        iterations are independent, so one iteration must assemble one segment of
        the first compressed level -- one coordinate of the dense level zero --
        and no two iterations the same one:

        * the result is one dense level with every level below it compressed,
          which is the receiver the pass allocates, and not a coordinate result;
        * the outermost loop binds that dense level and is a dense loop or a
          loop over one COMPRESSED operand level, whose coordinates are distinct
          and increasing within its one segment.  A two-cursor merge at the root
          is a ``while`` loop, which the pass does not select, and a coordinate
          level may store one coordinate twice;
        * with a workspace region at the leaf, the region sits below every result
          level but the last, so its drain appends to the last level only.  A
          drain that opens segments of a level above it reads
          ``{R}{L}_crd.back()``, which a phase with no coordinate vector cannot
          (the ordered-key family declines the same shape for the same reason),
          and a region that owns the root leaves a PRODUCER loop as the first
          top-level loop, which is the loop the pass would replace.

        A segment the outermost loop never visits -- a stored loop skips the
        coordinates its operand does not store -- keeps a count of zero, and the
        prefix sum gives it the equal positions the single pass writes with its
        catch-up loops.
        """

        levels = self.result_decl.levels
        if self._coordinate_result or self._dense_blocks:
            return False
        if self._dense_prefix != 1 or not _partitionable_receiver(self.result_decl):
            return False
        outer = self.loops[0]
        if outer.kind is _SPARSE:
            cursor = outer.cursors[0]
            if (
                self.decls[cursor.tensor].levels[cursor.level].kind
                is not LevelKind.COMPRESSED
            ):
                return False
        elif outer.kind is not _DENSE:
            return False
        if self._region_form and self.prefix_depth != len(levels) - 1:
            return False
        driver = self.level_drivers.get(self.result_symbol, {}).get(0)
        if driver is None or self.loop_positions.get(driver) != 0:
            # The chain binds result levels outermost first, so the outermost
            # loop is the dense level's; checked rather than assumed, because a
            # count indexed by any other loop's coordinate numbers no segment.
            return False
        if (
            self.panel is not None
            or self.relayout is not None
            or self.result_tile is not None
            or self.parallel is not None
        ):
            # Already None for this family; checked rather than assumed, because
            # each would own part of the same assembly.
            return False
        return True

    def compressed_where_pass_spec(
        self, compile_options: CompileOptions
    ) -> Optional[CompressedWhereOpenMPPassSpec]:
        """The shared two-phase configuration, with this family's cell numbering.

        ``None`` when the resolved strategy is not a two-pass one.  A REQUESTED
        two-pass strategy this program cannot express fails closed with
        ``unsupported_assembly_strategy``; an unrequested one cannot arrive
        illegal, because the automatic rule records a strategy only from
        :meth:`emittable_assemblies`.  The nest outside a workspace region
        declares no workspace, and the pass is told so.
        """

        if self.assembly_strategy() not in TWO_PASS_STRATEGIES:
            return None
        if not self.two_pass_assembly_legal():
            _fail(
                UNSUPPORTED_ASSEMBLY_STRATEGY,
                "a two-pass assembly needs a result whose level zero is dense "
                "with every level below it compressed, an outermost loop "
                "binding that dense level as a dense loop or a loop over one "
                "compressed operand level, and a workspace region, if there is "
                "one, whose drain appends to the last result level only",
            )
        return self._two_phase_spec(
            compile_options,
            self.workspace_decl if self._region_form else None,
            self._outer_cell_domain(),
        )

    def emittable_assemblies(self) -> Tuple[str, ...]:
        """The serial single pass, and the two-pass pair where it is legal."""

        if not self.two_pass_assembly_legal():
            return (DEFAULT_SERIAL_STRATEGY,)
        return self.supported_assemblies()

    def _exact_dense_parent_positions(self) -> bool:
        """Whether the legacy assembler pre-sizes dense-parent position arrays.

        The legacy lowering sizes a compressed level's position vector from
        its dense parent's extent for single-operand assemblies whose input
        carries compressed structure (and for very large dense conversions,
        which this family's dense-domain seam keeps out).  The choice is a
        structural property of the verified program — operand count, the
        single operand's declared layout, and the statically bound result
        extents — never a runtime-format probe.
        """

        if self._region_form:
            # A drained level's position arrays grow as the drain writes them.
            return False
        if self._dense_prefix >= 2:
            # Several dense parents size the first compressed level at the
            # PRODUCT of their extents.  The pre-sized spelling names exactly
            # one level's ``_size`` variable and therefore cannot express that
            # count; the legacy assembler's identical limitation is what makes
            # its output for this family malformed.  These results are built
            # through the checked growth path instead, which derives the
            # length from the writes the flattened catch-up actually performs.
            return False
        if len(self._input_symbols) != 1:
            return False
        input_decl = self.decls[self._input_symbols[0]]
        if any(level.kind is not LevelKind.DENSE for level in input_decl.levels):
            return True
        result_cells = 1
        for extent in self.shapes[self.result_symbol]:
            result_cells *= extent
        return result_cells >= 1024 * 1024

    def _fixed_position_count(self, level: int) -> bool:
        """Whether one result position vector is pre-sized by a dense parent."""

        # Level 1 under a dense level 0 only, as the shared assembler decides
        # (``ResultTensorAssembler._has_fixed_position_count``): below a
        # compressed ancestor the count is fixed only by assembly.
        return (
            self._exact_dense_parent_positions()
            and level == 1
            and self.result_decl.levels[0].kind is LevelKind.DENSE
        )

    def result_assembler(self) -> ResultTensorAssembler:
        return ResultTensorAssembler(
            name=self.result_decl.name,
            level_types=self._result_level_types(),
            dtype=_SCALAR_TO_TORCH[self.result_decl.dtype],
            exact_dense_parent_positions=self._exact_dense_parent_positions(),
            result_id=SymbolId(self.result_symbol.value),
        )

    def _assembly_result_pos_set(self, level: Optional[int] = None) -> llir.Stmt:
        raw = super()._result_pos_set(level)
        if type(raw.var) is not llir.ArrayAccess or type(raw.var.array) is not llir.Var:
            _fail(
                "unsupported_program_shape",
                "the multi-compressed position close lost its vector target",
            )
        if self._fixed_position_count(
            len(self.result_decl.levels) - 1 if level is None else level
        ):
            # A pre-sized position vector is written in bounds by
            # construction (its dense parent extent is ABI-validated), so
            # the raw indexed close is the safe legacy spelling.
            return raw
        return llir.FunctionCallStmt(
            name="scorch_vector_set",
            args=[
                llir.Var(name=raw.var.array.name, type=llir.DataType.NO_TYPE),
                raw.var.index,
                raw.value,
            ],
            # This is the same statement as ``raw`` in a different spelling, so
            # it carries ``raw``'s marker rather than a rebuilt one.  Asking the
            # base builder for the fact keeps the two spellings from drifting.
            result_storage=raw.result_storage,
            local_callable=False,
        )

    def _checked_position_init_statement(self, level: int) -> llir.FunctionCallStmt:
        """One checked position sentinel owned directly by this target.

        Unlike ``_completed_position_init_statement`` on the serial family, this
        one is the EMITTED statement rather than a completion reference: it
        replaces the assembler's own zero store in ``prepare_result_level_indices``
        before any comparison, so there is no unmarked counterpart for it to
        disagree with.
        """

        return llir.FunctionCallStmt(
            name="scorch_vector_set",
            args=[
                llir.Var(
                    name=f"{self.result_decl.name}{level}_pos",
                    type=llir.DataType.NO_TYPE,
                ),
                llir.Literal(value=0, data_type=llir.DataType.INT32),
                llir.Literal(value=0, data_type=llir.DataType.INT32),
            ],
            result_storage=self._result_storage((RESULT_POS, level, STORAGE_WRITE)),
            local_callable=False,
        )

    def prepare_result_level_indices(
        self, statements: List[llir.Stmt]
    ) -> List[llir.Stmt]:
        """Build every append-owned position sentinel in its checked form.

        Pre-sized dense-parent position vectors are declared at their exact
        extent and carry no zero sentinel, so only the dynamically grown
        levels are converted and required here.
        """

        expected_position_levels = {
            f"{self.result_decl.name}{level}_pos": level
            for level, decl in enumerate(self.result_decl.levels)
            if decl.kind is LevelKind.COMPRESSED
            and not self._fixed_position_count(level)
            # A coordinate level has no position vector to initialize.
            and not self._coordinate_result
        }
        prepared: List[llir.Stmt] = []
        converted: Set[str] = set()
        for statement in statements:
            root_name = (
                _llir_assignment_root_name(statement.var)
                if type(statement) is llir.Assign
                else None
            )
            level = expected_position_levels.get(cast(str, root_name))
            if level is None:
                prepared.append(statement)
                continue
            assignment = cast(llir.Assign, statement)
            target = assignment.var
            if (
                type(target) is not llir.ArrayAccess
                or type(target.array) is not llir.Var
                or type(target.index) is not llir.Literal
                or type(target.index.value) is not int
                or target.index.value != 0
                or type(assignment.value) is not llir.Literal
                or type(assignment.value.value) is not int
                or assignment.value.value != 0
                or cast(str, root_name) in converted
            ):
                _fail(
                    "unsupported_program_shape",
                    "the result assembler must initialize each append-owned "
                    "compressed position vector exactly once at zero",
                )
            prepared.append(self._checked_position_init_statement(level))
            converted.add(cast(str, root_name))
        if converted != set(expected_position_levels):
            _fail(
                "unsupported_program_shape",
                "the result assembler must own every compressed position sentinel",
            )
        return prepared

    def raw_loop_statements(self) -> List[llir.Stmt]:
        _TargetLowering._require_value_expression_unchanged(self)
        if self._region_form:
            return self._region_raw_loop_statements()
        if self._coordinate_result:
            # No root segment to close: a coordinate level has no position
            # array, and every entry stored its own coordinates.
            first = self.loops[0]
            if first.kind is _MERGED:
                return list(self._lower_merged(0))
            if first.kind is _SPARSE:
                return list(self._lower_sparse(0))
            return [llir.BlankLine(), self._lower_dense(0)]
        if self.loops[0].kind in (_MERGED, _SPARSE):
            stmts: List[llir.Stmt] = (
                list(self._lower_merged(0))
                if self.loops[0].kind is _MERGED
                else list(self._lower_sparse(0))
            )
            if self.result_decl.levels[0].kind is LevelKind.COMPRESSED:
                # One root segment for a compressed first level, closed once
                # after the whole nest.  Keyed on the result level, not on the
                # loop's driver: a stored loop above a DENSE first level appends
                # no root coordinate and has no level-0 position array to close.
                stmts.append(llir.BlankLine())
                stmts.append(llir.Comment("Assembly compressed _level indices"))
                stmts.append(self._assembly_result_pos_set(0))
            else:
                stmts.extend(_stored_prefix_final_statements(self, self._dense_prefix))
            return stmts
        if self.result_decl.levels[0].kind is LevelKind.COMPRESSED:
            # A dense domain over a compressed first level: the same one root
            # segment as the stored driver above, closed once after the nest.
            # Each cell's coordinate was appended under its child's guard.
            return [
                llir.BlankLine(),
                self._lower_dense(0),
                llir.BlankLine(),
                llir.Comment("Assembly compressed _level indices"),
                self._assembly_result_pos_set(0),
            ]
        if _needs_stored_prefix_final_catch_up(self, self._dense_prefix):
            # A dense-driven outermost prefix level over a stored inner one:
            # the inner stream still stops short of the prefix's cell count.
            return [
                llir.BlankLine(),
                self._lower_dense(0),
                *_stored_prefix_final_statements(self, self._dense_prefix),
            ]
        return [llir.BlankLine(), self._lower_dense(0)]


class _CoordinateResultOrderedKeyLowering(_OrderedKeySparseWorkspaceLowering):
    """The ordered-key family draining into a coordinate (COO) result.

    Built on the result's all-compressed twin; see
    ``_TargetLowering._coordinate_result``.
    """

    _coordinate_result = True


#: The local holding a COO result's entry count when it is known before the
#: loops run: the shipped compiler's spelling of the same count.
_KNOWN_ENTRY_COUNT = "_known_nnz"

#: A program names the input whose entries its result stores
#: (``LoopProgram.entries_of``) and the lowering cannot build that structure.
UNSUPPORTED_ENTRIES_OF = "unsupported_entries_of"

#: The tile statements a program storing one input's entries may not hold: no
#: lowering is shown to store those entries with a tile in the nest, and plan
#: legality refuses the plan that would place one.
_TILE_STATEMENTS = (TileOuterFor, TileInnerFor, PanelOuterFor, TiledReduce)


class _CoordinateResultAssemblyLowering(_MultiCompressedAssemblyLowering):
    """The ordered-append family assembling a coordinate (COO) result.

    Built on the result's all-compressed twin; see
    ``_TargetLowering._coordinate_result``.

    When one input's stored entries are the result's entries
    (:meth:`_driver_entry_input`), the result's arrays are allocated at that
    input's entry count before the loops run and each entry is written at that
    input's leaf position, as the shipped compiler writes it, instead of being
    appended to growing vectors.  The values are the same; nothing is copied
    out of a vector afterwards.
    """

    _coordinate_result = True

    def supported_assemblies(self) -> Tuple[str, ...]:
        """The serial single pass, and the parallel one for a program that names
        the input whose entries the result stores.

        A coordinate result has no position array to fill from per-segment
        counts, so neither two-pass strategy applies.  The parallel single pass
        needs every entry's position known before the loops run, which only a
        program recording ``entries_of`` has; it is emitted where the result
        loops fold into one loop over that input's entries
        (:meth:`_walks_driver_entries`).
        """

        if self._driver_entry is None:
            return (DEFAULT_SERIAL_STRATEGY,)
        return SINGLE_PASS_STRATEGIES

    def emittable_assemblies(self) -> Tuple[str, ...]:
        """The serial single pass, and the parallel one over a COO driver."""

        if self._walks_driver_entries():
            return SINGLE_PASS_STRATEGIES
        return (DEFAULT_SERIAL_STRATEGY,)

    def assembly_split_extent(self) -> Optional[int]:
        """The driver's entry count, bounded by the product of the result's extents.

        The parallel single pass splits the driving input's stored entries, not
        the result's first level.  Their number is known only when the kernel
        runs; it is at most the number of the result's cells, and below
        :data:`.assembly_rule.PARALLEL_FROM_EXTENT` entries the runtime thread cap
        (``scorch_nthreads``) gives the loop one worker.
        """

        if not self._walks_driver_entries():
            return super().assembly_split_extent()
        cells = 1
        for extent in self.shapes[self.result_symbol]:
            cells *= extent
        return cells

    def _walks_driver_entries(self) -> bool:
        """Whether the result loops can walk the driver as one loop over its entries.

        The driving input (:meth:`_driver_entry_input`, which the program names
        as ``entries_of``) is a COO tensor of two levels or more, and the result
        loops walk its levels in order.  Each driver entry is one result
        entry written at the entry's own position, and nothing in its body
        depends on the entries before it, so the loops over runs of equal
        coordinates fold into one counted loop over the entries, whose
        iterations are independent.  This is the shipped compiler's loop for
        these results, run in parallel.

        A rank-1 COO driver is already walked entry by entry, and a CSR or
        dense driver's levels are counted loops of their own; the shipped
        compiler runs both serially, and so does this family.
        """

        if self._driver_entry is None:
            return False
        # The result loops walk the driver's levels in order
        # (``_driver_entry_input`` refuses the program otherwise), so a COO
        # driver's loops are single-cursor loops over its levels.
        levels = self.decls[self._driver_entry].levels
        return len(levels) >= 2 and all(
            level.kind is LevelKind.COORDINATE for level in levels
        )

    def _parallel_over_driver_entries(self) -> bool:
        """Whether this program records the parallel single pass.

        Fails closed for a recorded strategy :meth:`emittable_assemblies`
        leaves out.
        """

        strategy = self.assembly_strategy()
        if strategy not in self.emittable_assemblies():
            _fail(
                UNSUPPORTED_ASSEMBLY_STRATEGY,
                f"assembly strategy {strategy!r} needs a COO result written at "
                "the positions of one COO input's stored entries, a tensor of "
                "two levels or more whose levels the result loops walk in order",
            )
        return strategy == AssemblyStrategy.SINGLE_PASS_CHUNK_PARALLEL.value

    def _driver_entry_var(self) -> llir.Var:
        """``p{D}{L-1}``: the driver's leaf position, which numbers its entries."""

        driver = self.decls[cast(SymbolId, self._driver_entry)]
        return llir.Var(
            name=f"p{driver.name}{len(driver.levels) - 1}", type=llir.DataType.INT
        )

    def raw_loop_statements(self) -> List[llir.Stmt]:
        if not self._parallel_over_driver_entries():
            return super().raw_loop_statements()
        _TargetLowering._require_value_expression_unchanged(self)
        return self._driver_entry_loop()

    def _driver_entry_loop(self) -> List[llir.Stmt]:
        """One parallel loop over the driver's entries, as the shipped compiler emits it.

        ``for (int64_t pD{L-1} = 0; pD{L-1} < pD0_end; pD{L-1}++)`` reads every
        level's coordinate at the entry (:meth:`_lower_sparse` on the levels
        below the first), resolves the dense positions each coordinate
        addresses, and runs the reduction and the entry's writes.  The loop is
        marked by the shared marking pass, which keeps a loop serial whose
        iterations carry a scalar, and is given the shared thread policy.
        """

        loop = self.loops[0]
        cursor = loop.cursors[0]
        driver = self.decls[cursor.tensor]
        entry = self._driver_entry_var()
        end = llir.Var(
            name=f"{self._cursor_position_name(cursor)}_end", type=llir.DataType.INT
        )
        body: List[llir.Stmt] = [
            llir.Comment("Resolve coordinates"),
            llir.VarInit(
                var=llir.Var(name=self._loop_var_name(loop), type=llir.DataType.INT64),
                value=llir.ArrayAccess(
                    array=self._cursor_crd_array(cursor), index=entry
                ),
            ),
            llir.BlankLine(),
            *self._entry_level_resolves(0),
        ]
        entry_loop = llir.ForLoop(
            init=llir.VarInit(
                var=llir.Var(name=entry.name, type=llir.DataType.INT64),
                value=llir.Literal(0),
            ),
            cond=llir.BinOp(op="<", left=entry, right=end),
            update=llir.Increment(var=entry),
            body=body,
        )
        entry_loop.scorch_index_var = self._loop_var_name(loop)
        self._record_emitted_loop(0, entry_loop)
        if not mark_first_for_loop_parallel(
            [entry_loop], EMPTY_PARALLEL_WORKSPACE_CLUSTER
        ):
            _fail(
                UNSUPPORTED_ASSEMBLY_STRATEGY,
                "the loop over the driving input's entries carries a value "
                "between iterations, so it cannot run in parallel",
            )
        return [
            llir.Comment("Initialize iterators"),
            llir.VarInit(
                var=end,
                value=llir.Var(
                    name=f"{driver.name}0_crd_length", type=llir.DataType.INT64
                ),
            ),
            llir.BlankLine(),
            entry_loop,
        ]

    def _entry_level_resolves(self, position: int) -> List[llir.Stmt]:
        """The dense positions one driver level's coordinate addresses, then the
        statements below that level."""

        loop = self.loops[position]
        stmts: List[llir.Stmt] = []
        input_resolves = self._input_resolves_at(loop)
        result_resolves = self._result_resolves_at(loop)
        if input_resolves:
            stmts.append(llir.Comment("Resolve dense coordinates"))
            stmts.extend(input_resolves)
        if result_resolves:
            stmts.append(llir.Comment("Resolve index into dense level of values array"))
            stmts.extend(result_resolves)
        stmts.extend(self._loop_children(position))
        return stmts

    def _lower_sparse(self, position: int) -> List[llir.Stmt]:
        """A driver level below the first, in the loop over the driver's entries:
        its coordinate read at the entry, with no loop of its own."""

        if (
            position == 0
            or position >= len(self.result_decl.levels)
            or not self._parallel_over_driver_entries()
        ):
            return super()._lower_sparse(position)
        loop = self.loops[position]
        return [
            llir.Comment("Resolve coordinates"),
            llir.VarInit(
                var=llir.Var(name=self._loop_var_name(loop), type=llir.DataType.INT),
                value=llir.ArrayAccess(
                    array=self._cursor_crd_array(loop.cursors[0]),
                    index=self._driver_entry_var(),
                ),
            ),
            llir.BlankLine(),
            *self._entry_level_resolves(position),
        ]

    def result_size_inits(self) -> List[llir.Stmt]:
        statements = super().result_size_inits()
        if self._driver_entry is None:
            return statements
        driver = self.decls[self._driver_entry].name
        return [
            *statements,
            llir.VarInit(
                var=llir.Var(name=_KNOWN_ENTRY_COUNT, type=llir.DataType.INT64),
                value=self.kernel_abi().input_values_length(driver),
            ),
        ]

    def result_assembler(self) -> ResultTensorAssembler:
        if self._driver_entry is None:
            return super().result_assembler()
        # Result arrays of the known entry count, written by position: the
        # shared assembler's known-count spelling, which the shipped compiler
        # uses for the same results.
        return ResultTensorAssembler(
            name=self.result_decl.name,
            level_types=self._result_level_types(),
            dtype=_SCALAR_TO_TORCH[self.result_decl.dtype],
            known_nnz_var=_KNOWN_ENTRY_COUNT,
            result_id=SymbolId(self.result_symbol.value),
        )

    def _coordinate_entry_appends(
        self, appends: List[llir.Stmt], upper: Sequence[llir.Expr]
    ) -> List[llir.Stmt]:
        """One entry of the COO result: appended, or written at its position.

        The base class checks the twin's leaf append and turns it into one
        append per level.  With a driving input the entry is instead written at
        that input's leaf position: the value, then the coordinate of every
        level, outermost first, as the shipped compiler writes them.
        """

        entry = super()._coordinate_entry_appends(appends, upper)
        if self._driver_entry is None:
            return entry
        result_name = self.result_decl.name
        levels = len(self.result_decl.levels)
        driver = self.decls[self._driver_entry].name
        position = llir.Var(name=f"p{driver}{levels - 1}", type=llir.DataType.INT)
        value = cast(llir.FunctionCallStmt, appends[0]).args[0]
        leaf_coordinate = cast(llir.FunctionCallStmt, appends[-2]).args[0]
        writes: List[llir.Stmt] = [
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(
                        name=f"{result_name}_values", type=llir.DataType.NO_TYPE
                    ),
                    index=position,
                    tensor_access=self._result_metadata(),
                ),
                value=value,
                result_storage=self._result_storage(
                    (RESULT_VALUES, None, STORAGE_WRITE)
                ),
            ),
            *(statement for statement in appends[1:-2]),
        ]
        for level, coordinate in enumerate([*upper, leaf_coordinate]):
            writes.append(
                llir.Assign(
                    var=llir.ArrayAccess(
                        array=llir.Var(
                            name=f"{result_name}{level}_crd",
                            type=llir.DataType.NO_TYPE,
                        ),
                        index=position,
                    ),
                    value=coordinate,
                    result_storage=self._result_storage(
                        (RESULT_CRD, level, STORAGE_WRITE)
                    ),
                )
            )
        return writes


_RELAYOUT_LOST = "relayout_completion_lost"
_RESULT_TILE_LOST = "result_tile_completion_lost"
_PARALLEL_LOST = "parallel_completion_lost"
_SPARSE_WORKSPACE_LOST = "sparse_workspace_completion_lost"


def _relayout_access_candidates(
    statements: List[llir.Stmt],
    metadata: llir.TensorAccessMetadata,
) -> List[llir.Expr]:
    """Collect the exact logical access before relayout redirection."""

    class _Collector(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="locate_relayout_operand_access",
                )
            )
            self.matches: List[llir.Expr] = []

        def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            # Match only after the common walker has validated the complete
            # node.  Forged exact TensorAccessMetadata instances can own
            # hostile or missing fields; consulting those fields from
            # enter_node would run before visit_var/visit_array_access can
            # reject them.
            expression: llir.Var | llir.ArrayAccess
            if type(node) is llir.Var:
                expression = cast(llir.Var, node)
            elif type(node) is llir.ArrayAccess:
                expression = cast(llir.ArrayAccess, node)
            else:
                return
            node_metadata = expression.tensor_access
            if (
                node_metadata is not None
                and not _TargetLowering._exact_panel_state_matches(
                    node_metadata, node_metadata
                )
            ):
                raise ValueError(
                    "tensor access metadata does not retain exact stored "
                    "identity state"
                )
            if _TargetLowering._exact_panel_state_matches(node_metadata, metadata):
                self.matches.append(expression)

    collector = _Collector()
    collector.walk(cast(Any, statements))
    return collector.matches


def _result_tile_assign_owners(
    statements: List[llir.Stmt],
    target: llir.Expr,
) -> List[llir.Assign]:
    """Find exact assignments whose lvalue is ``target`` by identity."""

    class _Collector(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="locate_result_tile_write_owner",
                )
            )
            self.matches: List[llir.Assign] = []

        def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            if type(node) is llir.Assign and node.var is target:
                self.matches.append(cast(llir.Assign, node))

    collector = _Collector()
    collector.walk(cast(Any, statements))
    return collector.matches


def _named_var_candidates(
    statements: List[llir.Stmt],
    name: str,
) -> List[llir.Var]:
    """Collect every exact physical occurrence of one validated C++ Var."""

    class _Collector(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="locate_result_tile_physical_accesses",
                )
            )
            self.matches: List[llir.Var] = []

        def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            if type(node) is llir.Var and node.name == name:
                self.matches.append(cast(llir.Var, node))

    collector = _Collector()
    collector.walk(cast(Any, statements))
    return collector.matches


def _named_call_candidates(
    function: llir.Function, call_name: str
) -> List[llir.FunctionCallStmt]:
    """Collect every validated call statement of one exact name recursively."""

    class _Collector(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="locate_result_tile_named_call",
                )
            )
            self.matches: List[llir.FunctionCallStmt] = []

        def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            if type(node) is llir.FunctionCallStmt and node.name == call_name:
                self.matches.append(cast(llir.FunctionCallStmt, node))

    collector = _Collector()
    collector.walk(function)
    return collector.matches


def _dense_zero_candidates(function: llir.Function) -> List[llir.FunctionCallStmt]:
    """Collect every validated dense-zero call recursively."""

    return _named_call_candidates(function, "scorch_zero_dense")


def _require_canonical_entry_bindings(
    lowering: "_TargetLowering", function: llir.Function
) -> None:
    """Pin the complete entry-binding block to its canonical prologue.

    scorch_ops validates the call's shapes before the kernel runs
    (csrc/generated_kernel.cpp); the kernel binds them first, and heap
    completion must not merely census the result-shape binding by name: a
    second binding, or one moved after allocation or compute, would let shape
    state the validation did not see drive writes.  Function assembly owns the
    complete block at offset zero; panel completion is the sole predecessor
    that prepends statements, and owns exactly its comment/width/blank prefix
    at offset three.  The whole freshly reconstructed block is compared
    structurally before any heap mutation.
    """

    expected_bindings = lowering.kernel_abi().emit_entry_bindings()
    offset = 3 if lowering.panel is not None else 0
    if (
        type(function.body) is not list
        or len(function.body) < offset + len(expected_bindings)
        or any(
            not lowering._exact_panel_state_matches(actual, expected)
            for actual, expected in zip(
                function.body[offset : offset + len(expected_bindings)],
                expected_bindings,
            )
        )
    ):
        _fail(
            _RESULT_TILE_LOST,
            "heap accumulation requires the complete canonical entry "
            "binding block before allocation and compute",
        )
    result_shape_bindings = _named_var_init_candidates(function, "result_shape")
    if (
        not expected_bindings
        or len(result_shape_bindings) != 1
        or result_shape_bindings[0] is not function.body[offset]
    ):
        _fail(
            _RESULT_TILE_LOST,
            "heap accumulation requires exactly one canonical result-shape binding",
        )
    # Every read of the call's shapes is one of the block's own: a second read
    # under another name, well formed or not, is shape state the block does not
    # own.
    block = tuple(function.body[offset : offset + len(expected_bindings)])
    owned = {
        id(call)
        for call in _named_call_expression_candidates(block, _ENTRY_SHAPE_READS)
    }
    found = _named_call_expression_candidates(function, _ENTRY_SHAPE_READS)
    if len(owned) != len(expected_bindings) or {id(call) for call in found} != owned:
        _fail(
            _RESULT_TILE_LOST,
            "heap accumulation requires every shape read of the call in the "
            "canonical entry binding block",
        )


# The csrc/kernel_runtime.h helpers that read the call's shapes; the entry
# binding block (KernelABI.emit_entry_bindings) holds one call per binding.
_ENTRY_SHAPE_READS = frozenset({RESULT_SHAPE_HELPER, INPUT_SHAPE_HELPER})


def _named_call_expression_candidates(
    root: Union[llir.Function, Tuple[llir.Stmt, ...]], call_names: FrozenSet[str]
) -> List[llir.FunctionCall]:
    """Collect every call expression under ``root`` whose name is one of
    ``call_names``."""

    class _Collector(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="locate_result_tile_entry_reads",
                )
            )
            self.matches: List[llir.FunctionCall] = []

        def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            if type(node) is llir.FunctionCall and node.name in call_names:
                self.matches.append(cast(llir.FunctionCall, node))

    collector = _Collector()
    collector.walk(root)
    return collector.matches


def _named_var_init_candidates(
    function: llir.Function, var_name: str
) -> List[llir.VarInit]:
    """Collect every initialization of one exact variable name recursively."""

    class _Collector(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="locate_result_tile_named_binding",
                )
            )
            self.matches: List[llir.VarInit] = []

        def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            if (
                type(node) is llir.VarInit
                and type(node.var) is llir.Var
                and node.var.name == var_name
            ):
                self.matches.append(cast(llir.VarInit, node))

    collector = _Collector()
    collector.walk(function)
    return collector.matches


_RESULT_TILE_POLICY_TOKEN = re.compile(
    r"""
    (?P<space>\s+)
    |(?P<identifier>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<integer>[0-9]+)
    |(?P<operator>&&|\|\||==|!=|<=|>=|::|[()[\],+\-*/%?:<>])
    """,
    re.ASCII | re.VERBOSE,
)
_RESULT_TILE_POLICY_MACROS = {"SCORCH_GRAIN_CODEGEN_SPGEMM"}
_RESULT_TILE_NUMERIC_LITERAL = re.compile(
    r"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)" r"(?:[eE][+-]?[0-9]+)?)(?:[fFlLuU]*)\Z",
    re.ASCII,
)
_RESULT_TILE_UNARY_OPERATORS = {"+", "-", "!", "~", "*", "&"}
# ``BinOp.op`` is interpolated into the emitted C++ verbatim, exactly like the
# unary operator above.  Only these non-mutating spellings may separate two
# operands; assignment, compound assignment, comma, and statement punctuation
# would splice a fresh effect between the proven result accesses.
_RESULT_TILE_BINARY_OPERATORS = {
    "||",
    "&&",
    "|",
    "^",
    "&",
    "==",
    "!=",
    "<",
    "<=",
    ">",
    ">=",
    "<<",
    ">>",
    "+",
    "-",
    "*",
    "/",
    "%",
}


def _safe_cpp_qualified_name(name: object) -> bool:
    """Whether ``name`` is one or more exact ASCII C++ identifiers joined by ``::``,
    optionally qualified from the global namespace (a leading ``::``)."""

    if type(name) is not str:
        return False
    parts = (name[2:] if name.startswith("::") else name).split("::")
    return bool(parts) and all(
        _CPP_IDENTIFIER.fullmatch(part) is not None and part not in _CPP_KEYWORDS
        for part in parts
    )


def _result_tile_policy_tokens(value: str) -> List[Tuple[str, str]]:
    """Tokenize one legacy OpenMP policy expression without accepting C++ text."""

    tokens: List[Tuple[str, str]] = []
    position = 0
    while position < len(value):
        match = _RESULT_TILE_POLICY_TOKEN.match(value, position)
        if match is None:
            raise ValueError("heap result-tile policy contains unsupported text")
        position = match.end()
        if match.lastgroup != "space":
            assert match.lastgroup is not None
            tokens.append((match.lastgroup, match.group()))
    return tokens


def _validate_result_tile_policy(
    value: object,
    *,
    helper: str,
    known_names: Set[str],
    protected_names: Set[str],
) -> None:
    """Validate one compiler-owned legacy OpenMP helper expression.

    These fields predate typed pragma expressions and codegen emits them
    verbatim.  Heap completion may therefore reason about result ownership only
    after proving that the retained text is a single helper call over
    non-mutating arithmetic, subscripts, and identifiers already present in the
    structured function.  Nested calls, statement punctuation, member access,
    assignment, increment/decrement, and result-owned identifiers are excluded.
    """

    if type(value) is not str or not value:
        raise ValueError("heap result-tile policy must be a non-empty string")
    if (
        "\n" in value
        or "\r" in value
        or "++" in value
        or "--" in value
        or "//" in value
        or "/*" in value
        or "*/" in value
    ):
        raise ValueError("heap result-tile policy contains effectful text")
    tokens = _result_tile_policy_tokens(value)
    if len(tokens) < 3 or tokens[:2] != [
        ("identifier", helper),
        ("operator", "("),
    ]:
        raise ValueError(f"heap result-tile policy must call {helper}")

    delimiters: List[str] = []
    for index, (kind, token) in enumerate(tokens):
        if token in ("(", "["):
            delimiters.append(token)
        elif token in (")", "]"):
            expected = "(" if token == ")" else "["
            if not delimiters or delimiters.pop() != expected:
                raise ValueError("heap result-tile policy delimiters are unbalanced")
            if not delimiters and index != len(tokens) - 1:
                raise ValueError(
                    "heap result-tile policy contains text after its helper call"
                )
        if kind != "identifier":
            continue
        if token in protected_names:
            raise ValueError("heap result-tile policy references result-owned storage")
        if token in _CPP_KEYWORDS and token != "long":
            raise ValueError("heap result-tile policy contains a C++ keyword")
        if (
            index + 1 < len(tokens)
            and tokens[index + 1] == ("operator", "(")
            and index != 0
        ):
            raise ValueError("heap result-tile policy contains a nested call")
        if (
            token != helper
            and token != "long"
            and token not in known_names
            and token not in _RESULT_TILE_POLICY_MACROS
        ):
            raise ValueError(
                "heap result-tile policy references an undeclared identifier"
            )
    if delimiters:
        raise ValueError("heap result-tile policy delimiters are unbalanced")


def _result_tile_expression_root_name(expr: object) -> Optional[str]:
    """Return the exact C++ root identifier of one structured access."""

    current = expr
    visited: Set[int] = set()
    while type(current) in (llir.ArrayAccess, llir.MemberAccess, llir.AddressOf):
        if id(current) in visited:
            raise ValueError("heap result-tile access root must be acyclic")
        visited.add(id(current))
        if type(current) is llir.ArrayAccess:
            current = cast(llir.ArrayAccess, current).array
        elif type(current) is llir.MemberAccess:
            current = cast(llir.MemberAccess, current).base
        else:
            current = cast(llir.AddressOf, current).operand
    if type(current) is llir.Var:
        name = cast(llir.Var, current).name
        if type(name) is str:
            return name
    return None


def _result_tile_protected_uses(
    value: object,
    protected_names: Set[str],
) -> Set[str]:
    """Collect protected exact-Var uses from one validated LLIR value."""

    class _Collector(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="locate_result_tile_protected_uses",
                )
            )
            self.names: Set[str] = set()

        def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            if type(node) is llir.Var and node.name in protected_names:
                self.names.add(node.name)

    collector = _Collector()
    if type(value) in (list, tuple):
        for item in cast(Any, value):
            collector.walk(item)
    else:
        collector.walk(cast(Any, value))
    return collector.names


def _protected_array_empty_candidates(
    function: llir.Function,
    protected_names: Set[str],
) -> List[llir.FunctionCall]:
    """Collect every ``scorch_array_empty`` expression fed protected result state."""

    class _Collector(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="locate_result_tile_array_allocations",
                )
            )
            self.matches: List[llir.FunctionCall] = []

        def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            if (
                type(node) is llir.FunctionCall
                and node.name == ARRAY_EMPTY_HELPER
                and _result_tile_protected_uses(node.args, protected_names)
            ):
                self.matches.append(cast(llir.FunctionCall, node))

    collector = _Collector()
    collector.walk(function)
    return collector.matches


class _ResultTileTextValidator(LLIRWalker):
    """Reject every verbatim-text route the C++ target emits directly.

    Lifted to module scope so each per-node checker is an independently
    measurable unit; the walked function's result-owned storage names are
    supplied once at construction.
    """

    def __init__(self, protected_names: Set[str]) -> None:
        super().__init__(
            LLIRTraversalContext(
                stage="LoopIR target lowering",
                pass_name="validate_result_tile_rendered_text",
            )
        )
        self.protected_names = protected_names
        self.declared_names: Dict[str, str] = {}
        self.policies: List[Tuple[object, str]] = []

    @staticmethod
    def _identifier(value: object, owner: str) -> str:
        if (
            type(value) is not str
            or _CPP_IDENTIFIER.fullmatch(value) is None
            or value in _CPP_KEYWORDS
        ):
            raise ValueError(f"{owner} must be a safe ASCII C++ identifier")
        return value

    def _declare_name(self, value: object, owner: str) -> str:
        return self._claim(self._identifier(value, owner), owner)

    def _claim(self, name: str, owner: str) -> str:
        previous = self.declared_names.get(name)
        if previous is not None:
            raise ValueError(
                f"{owner} duplicates C++ declaration {name!r} already owned "
                f"by {previous}"
            )
        self.declared_names[name] = owner
        return name

    def _declare_var(self, value: object, owner: str) -> str:
        if type(value) is not llir.Var:
            raise ValueError(f"{owner} must declare an exact Var")
        if _is_kernel_call_var(value):
            return self._claim(llir.KERNEL_CALL, owner)
        return self._declare_name(getattr(value, "name", None), owner)

    def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
        # Exact-type dispatch, never isinstance: a node type with no
        # verbatim-text field of its own is fully pinned by the common
        # walker this validator extends.
        checker = self._CHECKERS.get(type(node))
        if checker is not None:
            checker(self, node)

    def _check_var(self, node: llir.Node) -> None:
        if not _is_kernel_call_var(node):
            self._identifier(getattr(node, "name", None), "Var.name")
        if type(getattr(node, "type", None)) is not llir.DataType:
            raise ValueError("Var.type must be a DataType")
        if type(getattr(node, "is_ptr", None)) is not bool:
            raise ValueError("Var.is_ptr must be a bool")
        if type(getattr(node, "is_restrict", None)) is not bool:
            raise ValueError("Var.is_restrict must be a bool")

    def _check_unary_op(self, node: llir.Node) -> None:
        operator = getattr(node, "op", None)
        if type(operator) is not str or operator not in _RESULT_TILE_UNARY_OPERATORS:
            raise ValueError("UnaryOp.op must be a non-mutating unary operator")

    def _check_binary_op(self, node: llir.Node) -> None:
        operator = getattr(node, "op", None)
        if type(operator) is not str or operator not in _RESULT_TILE_BINARY_OPERATORS:
            raise ValueError(
                "binary expression operators must be non-mutating "
                "C++ binary operators"
            )

    def _check_call_name(self, node: llir.Node) -> None:
        name = getattr(node, "name", None)
        if not _safe_cpp_qualified_name(name):
            raise ValueError(f"{type(node).__name__}.name must be a qualified C++ name")
        if (
            type(node) is llir.FunctionCall
            and _result_tile_protected_uses(
                getattr(node, "args", None),
                self.protected_names,
            )
            and name != ARRAY_EMPTY_HELPER
        ):
            raise ValueError(
                "FunctionCall exposes protected result state to an unowned call"
            )

    def _check_qualified_name(self, node: llir.Node) -> None:
        self._identifier(
            getattr(node, "namespace", None),
            "QualifiedName.namespace",
        )
        self._identifier(getattr(node, "name", None), "QualifiedName.name")

    def _check_member_name(self, node: llir.Node) -> None:
        member = self._identifier(
            getattr(node, "member", None),
            f"{type(node).__name__}.member",
        )
        if type(node) is llir.MemberAccess:
            return
        # A member call is an unknown callee exactly like a free function:
        # protected result state may not escape through its arguments even
        # when the receiver itself is unprotected (a non-const reference
        # parameter could mutate the forwarded state).  The canonical owned
        # ``data`` acquisition carries no arguments, so no production
        # spelling is affected.
        if _result_tile_protected_uses(
            getattr(node, "args", None),
            self.protected_names,
        ):
            raise ValueError(
                f"{type(node).__name__} exposes protected result state to "
                "an unowned call"
            )
        root_name = _result_tile_expression_root_name(getattr(node, "base", None))
        if root_name not in self.protected_names:
            return
        data_pointer_roots = {
            name for name in self.protected_names if name.endswith("_values_array")
        }
        if (
            type(node) is llir.MemberCall
            and member == "data"
            and root_name in data_pointer_roots
        ):
            return
        raise ValueError(
            f"{type(node).__name__} mutates or calls protected result state"
        )

    def _check_address_of(self, node: llir.Node) -> None:
        root_name = _result_tile_expression_root_name(getattr(node, "operand", None))
        if root_name in self.protected_names:
            raise ValueError("AddressOf exposes protected result state")

    def _check_literal(self, node: llir.Node) -> None:
        value = getattr(node, "value", None)
        data_type = getattr(node, "data_type", None)
        if (
            type(value) is str
            and data_type is not llir.DataType.STRING
            and _RESULT_TILE_NUMERIC_LITERAL.fullmatch(value) is None
        ):
            raise ValueError("non-STRING Literal text must be a numeric C++ literal")

    def _check_var_init(self, node: llir.Node) -> None:
        operator = getattr(node, "op", None)
        if type(operator) is not str or operator != "=":
            raise ValueError("VarInit.op must remain '='")
        if type(getattr(node, "cast", None)) is not bool:
            raise ValueError("VarInit.cast must be a bool")
        self._declare_var(getattr(node, "var", None), "VarInit.var")

    def _check_var_decl(self, node: llir.Node) -> None:
        self._declare_var(getattr(node, "var", None), "VarDecl.var")

    def _check_direct_init(self, node: llir.Node) -> None:
        self._declare_var(getattr(node, "var", None), "DirectInit.var")

    def _check_fixed_stack_array_decl(self, node: llir.Node) -> None:
        self._declare_name(
            getattr(node, "name", None),
            "FixedStackArrayDecl.name",
        )

    def _check_for_loop_auto(self, node: llir.Node) -> None:
        self._declare_var(getattr(node, "var", None), "ForLoopAuto.var")

    def _check_comment(self, node: llir.Node) -> None:
        value = getattr(node, "value", None)
        if (
            type(value) is not str
            or "\n" in value
            or "\r" in value
            or "\\" in value
            or "??/" in value
        ):
            raise ValueError("Comment.value must be a single-line string")

    def _check_raw_stmt(self, node: llir.Node) -> None:
        raise ValueError("heap result-tile completion requires fully structured LLIR")

    def _check_if_then_else(self, node: llir.Node) -> None:
        if type(getattr(node, "make_last_case_else", None)) is not bool:
            raise ValueError("IfThenElse.make_last_case_else must be a bool")
        cond = getattr(node, "cond", None)
        then_body = getattr(node, "then_body", None)
        cond_list = getattr(node, "cond_list", None)
        then_body_list = getattr(node, "then_body_list", None)
        if cond_list:
            if not then_body_list:
                raise ValueError("IfThenElse with cond_list requires then_body_list")
            if len(cond_list) != len(then_body_list):
                raise ValueError("IfThenElse condition and body counts must match")
        elif cond is None:
            raise ValueError("IfThenElse requires a condition")
        elif not then_body:
            raise ValueError("IfThenElse requires a then body")

    def _check_function(self, node: llir.Node) -> None:
        self._identifier(getattr(node, "name", None), "Function.name")
        if type(getattr(node, "return_type", None)) is not llir.DataType:
            raise ValueError("Function.return_type must be a DataType")
        args = getattr(node, "args", None)
        if type(args) not in (list, tuple):
            raise ValueError("Function.args must contain exact Var nodes")
        if any(type(arg) is not llir.Var for arg in cast(Any, args)):
            raise ValueError("Function.args must contain exact Var nodes")
        for arg in cast(Any, args):
            self._declare_var(arg, "Function.args")

    def _check_for_loop(self, node: llir.Node) -> None:
        schedule = getattr(node, "omp_schedule", None)
        if schedule is not None and (
            type(schedule) is not str
            or schedule not in ("static", "dynamic", "dynamic, 16", "dynamic, 64")
        ):
            raise ValueError("ForLoop.omp_schedule is not a recognized compiler policy")
        for field in ("omp_parallel_for", "unroll", "simd"):
            if type(getattr(node, field, None)) is not bool:
                raise ValueError(f"ForLoop.{field} must be a bool")
        for field, helper in (
            ("omp_num_threads", "scorch_nthreads"),
            ("omp_chunk_expr", "scorch_chunk"),
        ):
            value = getattr(node, field, None)
            if value is not None:
                self.policies.append((value, helper))
        atomic = getattr(node, "_use_atomic_scheduling", False)
        if type(atomic) is not bool:
            raise ValueError("ForLoop._use_atomic_scheduling must be a bool")
        if not atomic:
            return
        counter_name = self._declare_name(
            getattr(node, "_atomic_counter_var", None),
            "ForLoop._atomic_counter_var",
        )
        if counter_name in self.protected_names:
            raise ValueError(
                "ForLoop._atomic_counter_var references result-owned storage"
            )
        self._declare_name("_start", "atomic codegen _start")
        self._declare_name("_end", "atomic codegen _end")
        if getattr(node, "init", None) is None:
            self._declare_name("i", "atomic codegen fallback loop variable")
        for field in (
            "_atomic_chunk_var",
            "_loop_bound",
        ):
            atomic_name = self._identifier(
                getattr(node, field, None),
                f"ForLoop.{field}",
            )
            if atomic_name in self.protected_names:
                raise ValueError(f"ForLoop.{field} references result-owned storage")

    _CHECKERS = {
        llir.Var: _check_var,
        llir.UnaryOp: _check_unary_op,
        llir.BinOp: _check_binary_op,
        llir.Add: _check_binary_op,
        llir.Mul: _check_binary_op,
        llir.FunctionCall: _check_call_name,
        llir.FunctionCallStmt: _check_call_name,
        llir.QualifiedName: _check_qualified_name,
        llir.MemberAccess: _check_member_name,
        llir.MemberCall: _check_member_name,
        llir.MemberCallStmt: _check_member_name,
        llir.AddressOf: _check_address_of,
        llir.Literal: _check_literal,
        llir.VarInit: _check_var_init,
        llir.VarDecl: _check_var_decl,
        llir.DirectInit: _check_direct_init,
        llir.FixedStackArrayDecl: _check_fixed_stack_array_decl,
        llir.Comment: _check_comment,
        llir.RawStmt: _check_raw_stmt,
        llir.IfThenElse: _check_if_then_else,
        llir.Function: _check_function,
        llir.ForLoop: _check_for_loop,
        llir.ForLoopAuto: _check_for_loop_auto,
    }

    def validate_policies(self) -> None:
        for value, helper in self.policies:
            _validate_result_tile_policy(
                value,
                helper=helper,
                known_names=set(self.declared_names),
                protected_names=self.protected_names,
            )


class _ResultTileVarUseValidator(LLIRWalker):
    """Resolve expression variables against one exact lexical environment."""

    def __init__(self, visible_names: Set[str]) -> None:
        super().__init__(
            LLIRTraversalContext(
                stage="LoopIR target lowering",
                pass_name="validate_result_tile_variable_use",
            )
        )
        self.visible_names = visible_names

    def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
        if type(node) is not llir.Var:
            return
        name = getattr(node, "name", None)
        if type(name) is not str or name not in self.visible_names:
            raise ValueError(f"Var {name!r} is used before a visible declaration")


class _ResultTileBindingValidator:
    """Validate declaration order and lexical scope as emitted by codegen.

    Heap completion relies on one function-wide declaration owner per name,
    which :class:`_ResultTileTextValidator` enforces conservatively.  This
    second pass checks the complementary property: each exact ``Var`` use is
    visible at its C++ emission point.  It intentionally models the legacy
    OpenMP/atomic lowering because those branches synthesize scopes and a few
    declarations that are not explicit statement nodes.
    """

    def __init__(
        self,
        protected_names: Set[str],
        *,
        result_name: Optional[str],
    ) -> None:
        self.protected_names = protected_names
        self.result_name = result_name

    @staticmethod
    def _name(var: object, owner: str) -> str:
        if type(var) is not llir.Var:
            raise ValueError(f"{owner} must be an exact Var")
        if _is_kernel_call_var(var):
            return llir.KERNEL_CALL
        name = getattr(var, "name", None)
        return _ResultTileTextValidator._identifier(name, owner)

    @staticmethod
    def _bind_expression(expr: object, visible_names: Set[str]) -> None:
        if not isinstance(expr, llir.Expr):
            raise ValueError("variable binding requires an exact LLIR expression")
        _ResultTileVarUseValidator(visible_names).walk(expr)

    @classmethod
    def _bind_expressions(cls, expressions: object, visible_names: Set[str]) -> None:
        if type(expressions) not in (list, tuple):
            raise ValueError("expression arguments must be a list or tuple")
        for expression in cast(Any, expressions):
            cls._bind_expression(expression, visible_names)

    @staticmethod
    def _declare_name(name: str, visible_names: Set[str]) -> None:
        # Global uniqueness was already proved by the text validator.
        visible_names.add(name)

    @classmethod
    def _declare_var(cls, var: object, owner: str, visible_names: Set[str]) -> None:
        cls._declare_name(cls._name(var, owner), visible_names)

    def _bind_policy(
        self,
        value: object,
        *,
        helper: str,
        visible_names: Set[str],
    ) -> None:
        _validate_result_tile_policy(
            value,
            helper=helper,
            known_names=visible_names,
            protected_names=self.protected_names,
        )

    def _bind_sequence(
        self,
        statements: object,
        visible_names: Set[str],
        *,
        loop_depth: int,
    ) -> None:
        if type(statements) not in (list, tuple):
            raise ValueError("statement scope must be a list or tuple")
        for statement in cast(Any, statements):
            if type(statement) in (list, tuple):
                # Nested containers emit no braces and therefore share scope.
                self._bind_sequence(
                    statement,
                    visible_names,
                    loop_depth=loop_depth,
                )
            elif isinstance(statement, llir.Stmt):
                self._bind_statement(
                    statement,
                    visible_names,
                    loop_depth=loop_depth,
                )
            else:
                raise ValueError("statement scope contains a non-statement value")

    def _bind_declaration(self, statement: llir.Stmt, visible_names: Set[str]) -> None:
        if type(statement) is llir.VarInit:
            self._bind_expression(statement.value, visible_names)
            self._declare_var(statement.var, "VarInit.var", visible_names)
        elif type(statement) is llir.VarDecl:
            self._declare_var(statement.var, "VarDecl.var", visible_names)
        elif type(statement) is llir.DirectInit:
            self._bind_expressions(statement.args, visible_names)
            self._declare_var(statement.var, "DirectInit.var", visible_names)
        elif type(statement) is llir.FixedStackArrayDecl:
            self._bind_expression(statement.extent, visible_names)
            self._bind_expression(statement.initializer, visible_names)
            self._declare_name(statement.name, visible_names)
        else:
            raise ValueError("expected one exact LLIR declaration")

    def _bind_call_statement(
        self,
        statement: llir.Stmt,
        visible_names: Set[str],
    ) -> None:
        if type(statement) is llir.FunctionCallStmt:
            protected_uses = _result_tile_protected_uses(
                statement.args,
                self.protected_names,
            )
            # The result's hand-off to scorch_ops names its arrays.
            allowed_calls = {
                RESULT_ASSIGN_HELPER,
                "scorch_zero_dense",
            }
            if protected_uses and statement.name not in allowed_calls:
                raise ValueError(
                    "FunctionCallStmt exposes protected result state to an "
                    "unowned call"
                )
            self._bind_expressions(statement.args, visible_names)
            return
        if type(statement) is llir.MemberCallStmt:
            # The text validator rejects protected receivers before binding.
            self._bind_expression(statement.base, visible_names)
            self._bind_expressions(statement.args, visible_names)
            return
        if type(statement) is llir.GuardedCallStmt:
            if _result_tile_protected_uses(
                statement.call.args,
                self.protected_names,
            ):
                raise ValueError("GuardedCallStmt exposes protected result state")
            self._bind_expression(statement.cond, visible_names)
            self._bind_expressions(statement.call.args, visible_names)
            return
        raise ValueError("expected one exact LLIR call statement")

    def _bind_for_loop(
        self,
        loop: llir.ForLoop,
        visible_names: Set[str],
        *,
        loop_depth: int,
    ) -> None:
        before = loop.before_parallel_body
        if before:
            self._bind_sequence(
                before,
                visible_names,
                loop_depth=loop_depth,
            )

        atomic = getattr(loop, "_use_atomic_scheduling", False)
        has_split_region = bool(
            loop.omp_parallel_for
            and (loop.pre_parallel_body or loop.post_parallel_body)
        )
        has_regular_pragma = bool(loop.omp_parallel_for or loop.unroll or loop.simd)
        if before and not atomic and not has_regular_pragma:
            raise ValueError(
                "ForLoop.before_parallel_body would not be emitted by codegen"
            )

        if atomic:
            counter_name = _ResultTileTextValidator._identifier(
                getattr(loop, "_atomic_counter_var", None),
                "ForLoop._atomic_counter_var",
            )
            # Codegen emits the atomic counter after before_parallel_body and
            # before the parallel pragma, so the policy can refer to it.
            self._declare_name(counter_name, visible_names)

        if loop.omp_num_threads is not None:
            if not atomic and not loop.omp_parallel_for:
                raise ValueError(
                    "ForLoop.omp_num_threads would not be emitted by codegen"
                )
            self._bind_policy(
                loop.omp_num_threads,
                helper="scorch_nthreads",
                visible_names=visible_names,
            )

        hidden_pre_or_post = bool(
            (loop.pre_parallel_body or loop.post_parallel_body)
            and not atomic
            and not has_split_region
        )
        if hidden_pre_or_post:
            raise ValueError(
                "ForLoop pre/post parallel statements would not be emitted by codegen"
            )
        if getattr(loop, "_hoisted_ptr_decls", None):
            raise ValueError(
                "ForLoop._hoisted_ptr_decls survived without an emission owner"
            )

        if atomic:
            if loop.omp_chunk_expr is not None:
                raise ValueError(
                    "atomic ForLoop.omp_chunk_expr would not be emitted by codegen"
                )
            parallel_names = set(visible_names)
            if loop.pre_parallel_body:
                self._bind_sequence(
                    loop.pre_parallel_body,
                    parallel_names,
                    loop_depth=loop_depth,
                )
            chunk_name = _ResultTileTextValidator._identifier(
                getattr(loop, "_atomic_chunk_var", None),
                "ForLoop._atomic_chunk_var",
            )
            if chunk_name not in parallel_names:
                raise ValueError(
                    "ForLoop._atomic_chunk_var references "
                    f"{chunk_name!r} before a visible declaration"
                )
            after_start_names = set(parallel_names)
            after_start_names.add("_start")
            bound_name = _ResultTileTextValidator._identifier(
                getattr(loop, "_loop_bound", None),
                "ForLoop._loop_bound",
            )
            if bound_name not in after_start_names:
                raise ValueError(
                    f"ForLoop._loop_bound references {bound_name!r} "
                    "before a visible declaration"
                )
            inner_names = set(after_start_names)
            inner_names.add("_end")
            if loop.init is None:
                loop_name = "i"
            else:
                loop_name = self._name(loop.init.var, "ForLoop.init.var")
            inner_names.add(loop_name)
            self._bind_sequence(
                loop.body,
                inner_names,
                loop_depth=loop_depth + 1,
            )
            if loop.post_parallel_body:
                self._bind_sequence(
                    loop.post_parallel_body,
                    parallel_names,
                    loop_depth=loop_depth,
                )
            return

        if loop.omp_chunk_expr is not None and not loop.omp_parallel_for:
            raise ValueError("ForLoop.omp_chunk_expr would not be emitted by codegen")

        if has_split_region:
            parallel_names = set(visible_names)
            if loop.pre_parallel_body:
                self._bind_sequence(
                    loop.pre_parallel_body,
                    parallel_names,
                    loop_depth=loop_depth,
                )
            if loop.omp_chunk_expr is not None:
                self._bind_policy(
                    loop.omp_chunk_expr,
                    helper="scorch_chunk",
                    visible_names=parallel_names,
                )
            loop_names = set(parallel_names)
            if loop.init is not None:
                self._bind_declaration(loop.init, loop_names)
            self._bind_expression(loop.cond, loop_names)
            if type(loop.update) is llir.FunctionCall:
                self._bind_expression(loop.update, loop_names)
            else:
                self._bind_statement(
                    cast(llir.Stmt, loop.update),
                    loop_names,
                    loop_depth=loop_depth,
                    loop_update_name=(
                        self._name(loop.init.var, "ForLoop.init.var")
                        if loop.init is not None
                        else None
                    ),
                )
            self._bind_sequence(
                loop.body,
                set(loop_names),
                loop_depth=loop_depth + 1,
            )
            if loop.post_parallel_body:
                self._bind_sequence(
                    loop.post_parallel_body,
                    parallel_names,
                    loop_depth=loop_depth,
                )
            return

        if loop.omp_chunk_expr is not None:
            self._bind_policy(
                loop.omp_chunk_expr,
                helper="scorch_chunk",
                visible_names=visible_names,
            )
        loop_names = set(visible_names)
        if loop.init is not None:
            self._bind_declaration(loop.init, loop_names)
        self._bind_expression(loop.cond, loop_names)
        if type(loop.update) is llir.FunctionCall:
            self._bind_expression(loop.update, loop_names)
        else:
            self._bind_statement(
                cast(llir.Stmt, loop.update),
                loop_names,
                loop_depth=loop_depth,
                loop_update_name=(
                    self._name(loop.init.var, "ForLoop.init.var")
                    if loop.init is not None
                    else None
                ),
            )
        self._bind_sequence(
            loop.body,
            set(loop_names),
            loop_depth=loop_depth + 1,
        )

    def _bind_if_then_else(
        self,
        conditional: llir.IfThenElse,
        visible_names: Set[str],
        *,
        loop_depth: int,
    ) -> None:
        if conditional.cond is not None:
            self._bind_expression(conditional.cond, visible_names)
        if conditional.then_body is not None:
            self._bind_sequence(
                conditional.then_body,
                set(visible_names),
                loop_depth=loop_depth,
            )
        if conditional.cond_list is not None:
            self._bind_expressions(conditional.cond_list, visible_names)
        if conditional.then_body_list is not None:
            for branch in conditional.then_body_list:
                self._bind_sequence(
                    branch,
                    set(visible_names),
                    loop_depth=loop_depth,
                )
        if conditional.else_body is not None:
            self._bind_sequence(
                conditional.else_body,
                set(visible_names),
                loop_depth=loop_depth,
            )

    def _bind_statement(
        self,
        statement: llir.Stmt,
        visible_names: Set[str],
        *,
        loop_depth: int,
        loop_update_name: Optional[str] = None,
    ) -> None:
        statement_type = type(statement)
        if statement_type in (
            llir.VarInit,
            llir.VarDecl,
            llir.DirectInit,
            llir.FixedStackArrayDecl,
        ):
            self._bind_declaration(statement, visible_names)
        elif statement_type is llir.Assign:
            assignment = cast(llir.Assign, statement)
            target_root = _result_tile_expression_root_name(assignment.var)
            if target_root in self.protected_names:
                metadata = getattr(assignment.var, "tensor_access", None)
                owns_result_write = bool(
                    type(assignment.var) is llir.ArrayAccess
                    and type(metadata) is llir.TensorAccessMetadata
                    and metadata.role is llir.TensorAccessRole.RESULT_WRITE
                )
                owns_terminal_assembly = bool(
                    type(assignment.var) is llir.MemberAccess
                    and target_root == self.result_name
                )
                owns_position_update = bool(
                    target_root == loop_update_name
                    and self.result_name is not None
                    and target_root is not None
                    and target_root.startswith(f"p{self.result_name}")
                )
                if not (
                    owns_result_write or owns_terminal_assembly or owns_position_update
                ):
                    raise ValueError(
                        f"Assign mutates protected result state {target_root!r}"
                    )
            self._bind_expression(assignment.var, visible_names)
            self._bind_expression(assignment.value, visible_names)
        elif statement_type is llir.Increment:
            increment = cast(llir.Increment, statement)
            target_root = _result_tile_expression_root_name(increment.var)
            owns_position_update = bool(
                target_root == loop_update_name
                and self.result_name is not None
                and target_root is not None
                and target_root.startswith(f"p{self.result_name}")
            )
            if target_root in self.protected_names and not owns_position_update:
                raise ValueError(
                    f"Increment mutates protected result state {target_root!r}"
                )
            self._bind_expression(increment.var, visible_names)
        elif statement_type is llir.Return:
            return_statement = cast(llir.Return, statement)
            if return_statement.value is not None:
                self._bind_expression(return_statement.value, visible_names)
        elif statement_type in (
            llir.FunctionCallStmt,
            llir.MemberCallStmt,
            llir.GuardedCallStmt,
        ):
            self._bind_call_statement(statement, visible_names)
        elif statement_type is llir.ForLoop:
            self._bind_for_loop(
                cast(llir.ForLoop, statement),
                visible_names,
                loop_depth=loop_depth,
            )
        elif statement_type is llir.ForLoopAuto:
            loop = cast(llir.ForLoopAuto, statement)
            self._bind_expression(loop.array, visible_names)
            loop_names = set(visible_names)
            self._declare_var(loop.var, "ForLoopAuto.var", loop_names)
            self._bind_sequence(
                loop.body,
                loop_names,
                loop_depth=loop_depth + 1,
            )
        elif statement_type is llir.WhileLoop:
            while_loop = cast(llir.WhileLoop, statement)
            self._bind_expression(while_loop.cond, visible_names)
            self._bind_sequence(
                while_loop.body,
                set(visible_names),
                loop_depth=loop_depth + 1,
            )
        elif statement_type is llir.IfThenElse:
            self._bind_if_then_else(
                cast(llir.IfThenElse, statement),
                visible_names,
                loop_depth=loop_depth,
            )
        elif statement_type is llir.Function:
            raise ValueError("nested LLIR Function definitions are not supported")
        elif statement_type in (
            llir.Comment,
            llir.BlankLine,
        ):
            return
        elif statement_type in (llir.Continue, llir.Break):
            if loop_depth < 1:
                raise ValueError(
                    f"{statement_type.__name__} requires an enclosing loop"
                )
        elif statement_type is llir.RawStmt:
            # The text validator owns the more specific structured-only error.
            raise ValueError("heap result-tile completion requires structured LLIR")
        else:
            raise ValueError(
                f"heap result-tile binding does not own {statement_type.__name__}"
            )

    def validate(self, function: llir.Function) -> None:
        visible_names: Set[str] = set()
        for argument in function.args:
            self._declare_var(argument, "Function.args", visible_names)
        self._bind_sequence(function.body, visible_names, loop_depth=0)


def _validate_result_tile_rendered_text(
    function: llir.Function,
    *,
    protected_names: Set[str],
    result_name: Optional[str] = None,
) -> Set[str]:
    """Close every verbatim-text route before proving heap result ownership."""

    validator = _ResultTileTextValidator(protected_names)
    validator.walk(function)
    _ResultTileBindingValidator(
        protected_names,
        result_name=result_name,
    ).validate(function)
    validator.validate_policies()
    return set(validator.declared_names)


def _direct_prefetch_targets_array(stmt: llir.Stmt, array_name: str) -> bool:
    """Whether one validated guard directly prefetches ``array_name[...]``."""

    if type(stmt) is not llir.GuardedCallStmt:
        return False
    call = stmt.call
    if (
        type(call) is not llir.FunctionCallStmt
        or type(call.name) is not str
        or call.name != "__builtin_prefetch"
        or type(call.args) is not tuple
        or not call.args
    ):
        return False
    address = call.args[0]
    if type(address) is not llir.AddressOf:
        return False
    operand = address.operand
    if type(operand) is not llir.ArrayAccess:
        return False
    array = operand.array
    return (
        type(array) is llir.Var and type(array.name) is str and array.name == array_name
    )


def _count_direct_prefetches(statements: List[llir.Stmt], array_name: str) -> int:
    """Count direct array prefetches recursively after common validation."""

    class _Collector(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="locate_residual_relayout_prefetches",
                )
            )
            self.count = 0

        def leave_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            if isinstance(node, llir.Stmt) and _direct_prefetch_targets_array(
                node, array_name
            ):
                self.count += 1

    collector = _Collector()
    collector.walk(cast(Any, statements))
    return collector.count


def _complete_result_tile_chain(
    lowering: "_TargetLowering",
    function: llir.Function,
) -> llir.ForLoop:
    """Re-identify the heap chain and own its completion-time row policy."""

    if lowering.panel is not None:
        state = lowering._panel_completion
        if state is None:
            _fail(
                _RESULT_TILE_LOST,
                "the panel completion did not retain the heap chain's loops",
            )
        # Panel completion already realized the policy on the shared row,
        # but heap completion is a distinct mutation boundary and must not
        # trust either the header or the owned selection in between.
        lowering._require_retained_panel_parallel_policy(_RESULT_TILE_LOST)
        return state[0]
    try:
        completed = lowering._completed_panel_chain(function)
    except LoopIRTargetError as error:
        _fail(_RESULT_TILE_LOST, error.defect.message)
    tile_loop = completed[0]
    row_loop = completed[lowering.result_tile_row_position]
    try:
        expected_marked = LLIRRewriter(
            LLIRTraversalContext(
                stage="LoopIR target lowering",
                pass_name="snapshot_result_tile_parallel_policy",
            )
        ).rewrite(row_loop)
        if type(expected_marked) is not llir.ForLoop:
            _fail(
                _RESULT_TILE_LOST,
                "the heap row-loop policy snapshot did not remain a ForLoop",
            )
        if lowering.parallel is None:
            mark_first_for_loop_parallel(
                [expected_marked],
                EMPTY_PARALLEL_WORKSPACE_CLUSTER,
            )
            mark_first_for_loop_parallel(
                [row_loop],
                EMPTY_PARALLEL_WORKSPACE_CLUSTER,
            )
        else:
            policy_spec = lowering._parallel_work_policy_spec(
                _RESULT_TILE_LOST,
            )
            lowering._apply_expected_parallel_marker(expected_marked)
            mark_first_for_loop_parallel(
                [row_loop],
                EMPTY_PARALLEL_WORKSPACE_CLUSTER,
            )
            if not lowering._panel_loop_header_matches(
                row_loop,
                expected_marked,
            ):
                _fail(
                    _RESULT_TILE_LOST,
                    "the heap row loop did not acquire the unmodified "
                    "legacy parallel marker state",
                )
            lowering._apply_selected_parallel_policy(
                expected_marked,
                policy_spec,
                _RESULT_TILE_LOST,
                invoke_marker=False,
            )
            lowering._apply_selected_parallel_policy(
                row_loop,
                policy_spec,
                _RESULT_TILE_LOST,
                invoke_marker=False,
            )
    except (
        LLIRTraversalError,
        AttributeError,
        RecursionError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_RESULT_TILE_LOST, str(error))
    if not lowering._panel_loop_header_matches(row_loop, expected_marked):
        _fail(
            _RESULT_TILE_LOST,
            "the heap chain's selected row loop did not acquire the "
            "required parallel policy",
        )
    return tile_loop


def _complete_result_tile_impl(
    lowering: "_TargetLowering", function: llir.Function
) -> llir.Function:
    """Complete one heap result tile on the assembled function.

    Mirrors the legacy ``_apply_heap_result_tile`` exactly, driven by the
    retained completion objects and the target's own emission-record
    spellings — no name, tag, or ordinal discovery.  Every disagreement
    with the recorded pre-pass state is the stage-owned
    ``result_tile_completion_lost`` diagnostic.
    """

    decl = lowering.result_tile
    assert decl is not None
    write_snapshot = lowering._tiled_write_snapshot
    if write_snapshot is None:
        _fail(
            _RESULT_TILE_LOST,
            "the result tile's emitted statements were never recorded",
        )
    try:
        # Completion runs after the managed pass pipeline and panel
        # completion.  Validate the complete assembled function before any
        # name discovery or mutation so forged top-level state cannot escape
        # the stage-owned diagnostic.
        LLIRWalker(
            LLIRTraversalContext(
                stage="LoopIR target lowering",
                pass_name="validate_result_tile_completion_input",
            )
        ).walk(function)
        result_name = lowering.result_decl.name
        protected_names = {
            result_name,
            "result_shape",
            f"{result_name}_values",
            f"{result_name}_values_array",
            f"{result_name}_capacity",
            f"{result_name}_shape",
        }
        for level in range(len(lowering.result_decl.levels)):
            protected_names.update(
                {
                    f"{result_name}{level}_size",
                    f"{result_name}{level}_pos",
                    f"{result_name}{level}_crd",
                    f"p{result_name}{level}",
                }
            )
        _validate_result_tile_rendered_text(
            function,
            protected_names=protected_names,
            result_name=result_name,
        )
    except (
        LLIRTraversalError,
        AttributeError,
        RecursionError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_RESULT_TILE_LOST, str(error))
    _require_canonical_entry_bindings(lowering, function)

    # 1. Re-identify the chain.  A panel chain hands over the loops its
    # completion already re-identified (retained object identity); the bare
    # heap chain re-identifies its direct loops against the detached
    # pre-pass headers and marks the parallel row exactly as the legacy
    # explicit-parallel schedule does before its heap transformation.
    tile_loop = _complete_result_tile_chain(lowering, function)

    # 2. The target's own spellings for the compact family.
    result_name = lowering.result_decl.name
    last_level = len(lowering.result_decl.levels) - 1
    pack_dimension_name = lowering.dimension_names[lowering.loops[0].node.dimension]
    tile_outer_name = f"{pack_dimension_name}_out"
    tile_inner_name = f"{pack_dimension_name}_in"
    tile_size_name = f"kTile_{pack_dimension_name}"
    torch_dtype = _SCALAR_TO_TORCH[lowering.result_decl.dtype]
    pointer_type = _value_pointer_type(torch_dtype)
    scalar_type = _scalar_llir_type(lowering.result_decl.dtype)
    zero_value = _FLOATING_ZERO_SPELLINGS.get(lowering.result_decl.dtype, "0")
    try:
        (
            compact_name,
            storage_name,
            init_prefix,
            init_inner,
            init_logical,
            copy_prefix,
            copy_inner,
            copy_logical,
        ) = _heap_result_tile_names(
            function,
            result_name,
            pack_dimension_name,
            reserved_names=_validate_result_tile_rendered_text(
                function,
                protected_names=protected_names,
                result_name=result_name,
            ),
        )
    except (
        LLIRTraversalError,
        AttributeError,
        RecursionError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_RESULT_TILE_LOST, str(error))
    trailing_bound = f"{result_name}{last_level}_size"
    prefix_dimension_names = tuple(
        f"{result_name}{level}_size" for level in range(last_level)
    )
    prefix_extent = " * ".join(prefix_dimension_names)

    # 3. Redirect the emitted result write to compact storage: exactly one
    # metadata candidate whose entire physical subtree matches the detached
    # pre-pass snapshot, then the exact-one rewrite with a residual
    # re-check — the reviewed relayout boundary's discipline.
    metadata = lowering._result_metadata()
    try:
        write_candidates = _relayout_access_candidates(tile_loop.body, metadata)
        result_vars = _named_var_candidates(
            tile_loop.body,
            f"{result_name}_values",
        )
    except (
        LLIRTraversalError,
        AttributeError,
        RecursionError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_RESULT_TILE_LOST, str(error))
    if (
        len(write_candidates) != 1
        or type(write_candidates[0]) is not llir.ArrayAccess
        or not lowering._exact_panel_state_matches(write_candidates[0], write_snapshot)
    ):
        _fail(
            _RESULT_TILE_LOST,
            "the compacted result's physical emitted write does not retain "
            "exactly its detached pre-pass state",
        )
    write_candidate = write_candidates[0]
    try:
        owners = _result_tile_assign_owners(tile_loop.body, write_candidate)
    except (
        LLIRTraversalError,
        AttributeError,
        RecursionError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_RESULT_TILE_LOST, str(error))
    candidate_array = write_candidate.array
    if (
        len(owners) != 1
        or owners[0].op is not llir.AssignOp.ADD_ASSIGN
        or type(candidate_array) is not llir.Var
        or len(result_vars) != 1
        or result_vars[0] is not candidate_array
    ):
        _fail(
            _RESULT_TILE_LOST,
            "the compacted result access must remain the sole physical "
            "result occurrence and the lvalue of one additive assignment",
        )
    compact_access = _heap_compact_access(
        compact_name=compact_name,
        pointer_type=pointer_type,
        prefix_position_name=f"p{result_name}{last_level - 1}",
        tile_size_name=tile_size_name,
        tile_inner_name=tile_inner_name,
    )
    try:
        rewritten_body, rewritten = _rewrite_stmt_access_sequence(
            cast(Any, tile_loop.body),
            lowering.result_symbol,
            metadata.index_ids,
            llir.TensorAccessRole.RESULT_WRITE,
            compact_access,
        )
        tile_loop.body = cast(List[llir.Stmt], rewritten_body)
        residual = _contains_tensor_access(
            tile_loop.body,
            lowering.result_symbol,
            metadata.index_ids,
            llir.TensorAccessRole.RESULT_WRITE,
        )
        physical_residual = _named_var_candidates(
            tile_loop.body,
            f"{result_name}_values",
        )
    except (
        LLIRTraversalError,
        AttributeError,
        RecursionError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_RESULT_TILE_LOST, str(error))
    if rewritten != 1 or residual or physical_residual:
        _fail(
            _RESULT_TILE_LOST,
            "the compacted result's emitted write was not redirected "
            "exactly once or an unowned physical result access survived",
        )

    # 4. The exactly-once copy-out coverage replaces the whole-result zero
    # fill.  Require the one exact ABI-generated top-level call and reject
    # every nested or altered physical zero effect before invoking the
    # unchanged legacy compatibility remover.
    # The completion reference for a statement the ABI emits, so it carries the
    # marker the ABI puts on it -- ``scorch_zero_dense`` takes the result's value
    # vector as an ARGUMENT, which the callee-name match cannot see, and writes
    # it, which the syntax cannot say.  Both sides move together: mark one and
    # the equality comparison below refuses a program that compiles today.  The
    # identity comes from the same lowering that hands it to the assembler in
    # ``result_assembler``.
    expected_zero = llir.FunctionCallStmt(
        name="scorch_zero_dense",
        args=(
            llir.Var(f"{result_name}_values", pointer_type),
            llir.Var(f"{result_name}_capacity", llir.DataType.INT64),
        ),
        result_storage=_result_storage_marker(
            lowering.result_symbol,
            (RESULT_VALUES, None, STORAGE_WRITE),
        ),
        local_callable=False,
    )
    # DELIBERATELY UNMARKED, matching the emitted side.  This DECLARES
    # ``{R}_values`` as a pointer rather than reading or writing the storage's
    # contents, and its value expression names ``{R}_values_array``, a different
    # thing; ``ResultStorageArray``'s docstring excludes the two-phase pass's
    # ``_data`` pointers and the ``p{R}{L}`` cursor on the same ground.  The
    # reason for the emitted side is at ``ResultTensorAssembler``'s own
    # construction of it; both sides stay silent, because the comparison below is
    # for equality and marking one alone would refuse a program that compiles.
    expected_result_pointer_init = llir.VarInit(
        var=llir.Var(
            f"{result_name}_values",
            pointer_type,
            is_restrict=True,
        ),
        value=llir.MemberCall(
            base=llir.Var(
                f"{result_name}_values_array",
                llir.DataType.SCORCH_ARRAY,
            ),
            member="data",
            template_args=(scalar_type,),
        ),
    )
    try:
        expected_value_init = lowering.result_assembler().emit_value_array_init()
        expected_result_tensor_inits = [
            stmt
            for stmt in expected_value_init
            if type(stmt) is llir.VarInit
            and type(stmt.var) is llir.Var
            and stmt.var.name == f"{result_name}_values_array"
        ]
        expected_final_assembly = lowering.result_assembler().emit_final_assembly()
        # The hand-off names the values array as its last argument
        # (``ResultTensorAssembler.emit_storage_epilogue``).
        expected_storage_positions = [
            index
            for index, stmt in enumerate(expected_final_assembly)
            if type(stmt) is llir.FunctionCallStmt
            and stmt.name == RESULT_ASSIGN_HELPER
            and type(stmt.args[-1]) is llir.Var
            and stmt.args[-1].name == f"{result_name}_values_array"
        ]
        if (
            len(expected_result_tensor_inits) != 1
            or len(expected_storage_positions) != 1
            or len(function.body) < len(expected_final_assembly)
        ):
            _fail(
                _RESULT_TILE_LOST,
                "the dense result assembler no longer has one canonical "
                "result-array allocation and final storage owner",
            )
        actual_final_assembly = function.body[-len(expected_final_assembly) :]
        if not lowering._exact_panel_state_matches(
            actual_final_assembly,
            expected_final_assembly,
        ):
            _fail(
                _RESULT_TILE_LOST,
                "the dense result's final assembly no longer retains its "
                "canonical terminal state",
            )
        actual_storage_assign = actual_final_assembly[expected_storage_positions[0]]
        assert type(actual_storage_assign) is llir.FunctionCallStmt
        actual_storage_values = actual_storage_assign.args[-1]
        assert type(actual_storage_values) is llir.Var
        result_tensor_inits = [
            stmt
            for stmt in function.body
            if type(stmt) is llir.VarInit
            and type(stmt.var) is llir.Var
            and stmt.var.name == f"{result_name}_values_array"
        ]
        if len(result_tensor_inits) != 1 or not lowering._exact_panel_state_matches(
            result_tensor_inits[0],
            expected_result_tensor_inits[0],
        ):
            _fail(
                _RESULT_TILE_LOST,
                "heap accumulation requires exactly one canonical generated "
                "dense-result array allocation",
            )
        canonical_allocation = result_tensor_inits[0].value
        protected_allocations = _protected_array_empty_candidates(
            function,
            protected_names,
        )
        if (
            type(canonical_allocation) is not llir.FunctionCall
            or len(protected_allocations) != 1
            or protected_allocations[0] is not canonical_allocation
        ):
            _fail(
                _RESULT_TILE_LOST,
                "protected result shape state may reach only the one "
                "canonical dense-result array allocation",
            )
        result_pointer_inits = [
            stmt
            for stmt in function.body
            if type(stmt) is llir.VarInit
            and type(stmt.var) is llir.Var
            and stmt.var.name == f"{result_name}_values"
        ]
        if len(result_pointer_inits) != 1 or not lowering._exact_panel_state_matches(
            result_pointer_inits[0],
            expected_result_pointer_init,
        ):
            _fail(
                _RESULT_TILE_LOST,
                "heap accumulation requires exactly one canonical generated "
                "dense-result pointer declaration",
            )
        pointer_value = result_pointer_inits[0].value
        if (
            type(pointer_value) is not llir.MemberCall
            or type(pointer_value.base) is not llir.Var
        ):
            _fail(
                _RESULT_TILE_LOST,
                "the canonical dense-result pointer lost its result array",
            )
        result_tensor_vars = _named_var_candidates(
            function.body,
            f"{result_name}_values_array",
        )
        owned_result_tensor_vars = (
            result_tensor_inits[0].var,
            pointer_value.base,
            actual_storage_values,
        )
        if (
            len(result_tensor_vars) != 3
            or len({id(value) for value in owned_result_tensor_vars}) != 3
            or {id(value) for value in result_tensor_vars}
            != {id(value) for value in owned_result_tensor_vars}
        ):
            _fail(
                _RESULT_TILE_LOST,
                "an unowned use of the dense result's array "
                "survived heap completion",
            )
        zero_candidates = _dense_zero_candidates(function)
        if len(zero_candidates) != 1 or not lowering._exact_panel_state_matches(
            zero_candidates[0], expected_zero
        ):
            _fail(
                _RESULT_TILE_LOST,
                "heap accumulation requires exactly one canonical generated "
                "dense-result zero at function scope",
            )
        physical_before_zero_removal = _named_var_candidates(
            function.body,
            f"{result_name}_values",
        )
        if len(physical_before_zero_removal) != 2 or {
            id(value) for value in physical_before_zero_removal
        } != {
            id(result_pointer_inits[0].var),
            id(zero_candidates[0].args[0]),
        }:
            _fail(
                _RESULT_TILE_LOST,
                "an unowned physical result access survived compact-write "
                "redirection",
            )
        located_zero = lowering._locate_statement(function.body, zero_candidates[0])
        if located_zero is None or located_zero[0] is not function.body:
            _fail(
                _RESULT_TILE_LOST,
                "the canonical generated dense-result zero moved out of "
                "function scope",
            )
        _remove_dense_result_zero(function, result_name)
        remaining_physical = _named_var_candidates(
            function.body,
            f"{result_name}_values",
        )
        if (
            _dense_zero_candidates(function)
            or len(remaining_physical) != 1
            or remaining_physical[0] is not result_pointer_inits[0].var
        ):
            _fail(
                _RESULT_TILE_LOST,
                "a dense-result zero or unowned physical result effect "
                "survived heap completion",
            )
    except (
        LLIRTraversalError,
        NotImplementedError,
        AttributeError,
        RecursionError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_RESULT_TILE_LOST, str(error))

    # 5. The per-strip init and copy-out groups inside the pack origin, and
    # the reusable storage block directly above it at function scope.
    tile_loop.body[0:0] = _heap_result_init_group(
        result=result_name,
        compact_name=compact_name,
        pointer_type=pointer_type,
        scalar_type=scalar_type,
        zero_value=zero_value,
        tile_outer_name=tile_outer_name,
        tile_size_name=tile_size_name,
        trailing_bound=trailing_bound,
        prefix_extent=prefix_extent,
        init_prefix=init_prefix,
        init_inner=init_inner,
        init_logical=init_logical,
    )
    tile_loop.body.extend(
        _heap_result_copy_group(
            result=result_name,
            result_values=f"{result_name}_values",
            compact_name=compact_name,
            pointer_type=pointer_type,
            tile_outer_name=tile_outer_name,
            tile_size_name=tile_size_name,
            trailing_bound=trailing_bound,
            prefix_extent=prefix_extent,
            copy_prefix=copy_prefix,
            copy_inner=copy_inner,
            copy_logical=copy_logical,
        )
    )
    located = lowering._locate_statement(function.body, tile_loop)
    if located is None or located[0] is not function.body:
        _fail(
            _RESULT_TILE_LOST,
            "the pack origin loop cannot be located at function scope",
        )
    tile_container, tile_index = located
    tile_container[tile_index:tile_index] = _heap_result_storage_statements(
        result=result_name,
        storage_name=storage_name,
        compact_name=compact_name,
        pointer_type=pointer_type,
        scalar_type=scalar_type,
        prefix_dimension_names=prefix_dimension_names,
        tile_size_name=tile_size_name,
    )
    return function


def _complete_relayout_impl(
    lowering: "_TargetLowering", function: llir.Function
) -> llir.Function:
    """Stage the packed operand on the assembled, panel-completed function.

    Runs immediately after :meth:`_TargetLowering.complete_panel` — the
    legacy ``apply_schedule_to_llir`` order — consuming the panel
    completion's retained, already re-identified loop objects.  Every
    spelling comes from this lowering's own typed emission records or the
    schedule lowerer's shared constructors (one source per spelling); no
    rendered-name discovery, regexes, dynamic tags, or bare ordinals are
    consulted, and every re-identified auxiliary statement is cross-checked
    against its detached pre-pass snapshot, failing closed as
    ``relayout_completion_lost``.
    """

    decl = lowering.relayout
    assert decl is not None
    state = lowering._panel_completion
    coord_snapshot = lowering._window_coord_snapshot
    access_snapshot = lowering._staged_access_snapshot
    if (
        state is None
        or coord_snapshot is None
        or access_snapshot is None
        or lowering.panel is None
    ):
        _fail(
            _RELAYOUT_LOST,
            "the relayout's emitted statements were never recorded",
        )
    pack_loop, panel_loop, row_loop, window_loop = state
    lowering._require_retained_panel_parallel_policy(_RELAYOUT_LOST)
    operand_decl = lowering.decls[decl.operand]
    operand_name = operand_decl.name
    panel_dim_name = lowering.dimension_names[lowering.panel.dimension]
    pack_dim_name = lowering.dimension_names[lowering.loops[0].dimension]
    panel_outer_name = f"{panel_dim_name}_out"
    panel_end = f"{panel_outer_name}_end"
    pack_outer_name = f"{pack_dim_name}_out"
    pack_inner_name = f"{pack_dim_name}_in"
    pack_tile_var = f"kTile_{pack_dim_name}"
    panel_tile_var = f"kTile_{panel_dim_name}"
    operand_value_array = f"{operand_name}_val"
    # The validated relayout family stores the panel dimension on level 0
    # and the pack dimension on the contiguous level 1 of the operand.
    panel_axis_bound = f"{operand_name}0_size"
    pack_axis_bound = f"{operand_name}1_size"
    torch_dtype = _SCALAR_TO_TORCH[operand_decl.dtype]
    pointer_type = _value_pointer_type(torch_dtype)
    scalar_type = _scalar_llir_type(operand_decl.dtype)
    panel_scoped = decl.scope is RelayoutScope.PANEL
    used_names = _declared_names(function)
    packed_name = _unique_name(f"packed_{operand_name}", used_names)
    storage_name = _unique_name(f"{packed_name}_storage", used_names)
    stage_row_origin = panel_outer_name if panel_scoped else None

    # 1. Redirect the emitted operand read to packed storage — the same
    # typed (tensor, index identities, role) metadata triple the legacy
    # rewriter consumes, made unambiguous by the pass-level single-
    # occurrence proof.
    staged_read_row: llir.Expr = (
        llir.BinOp(
            op="-",
            left=llir.Var(panel_dim_name, llir.DataType.INT64),
            right=llir.Var(panel_outer_name, llir.DataType.INT64),
        )
        if panel_scoped
        else llir.Var(panel_dim_name, llir.DataType.INT64)
    )
    packed_read = llir.ArrayAccess(
        array=llir.Var(packed_name, pointer_type),
        index=llir.Add(
            llir.Mul(
                staged_read_row,
                llir.Var(pack_tile_var, llir.DataType.INT64),
            ),
            llir.Var(pack_inner_name, llir.DataType.INT64),
        ),
    )
    metadata = lowering._input_metadata(decl.operand)
    try:
        access_candidates = _relayout_access_candidates(row_loop.body, metadata)
    except (
        LLIRTraversalError,
        AttributeError,
        RecursionError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_RELAYOUT_LOST, str(error))
    if len(access_candidates) != 1 or not lowering._exact_panel_state_matches(
        access_candidates[0], access_snapshot
    ):
        _fail(
            _RELAYOUT_LOST,
            "the staged operand's physical emitted access does not retain "
            "exactly its detached pre-pass state",
        )
    try:
        rewritten_body, rewritten = _rewrite_stmt_access_sequence(
            cast(Any, row_loop.body),
            decl.operand,
            metadata.index_ids,
            llir.TensorAccessRole.INPUT_READ,
            packed_read,
        )
        row_loop.body = cast(List[llir.Stmt], rewritten_body)
        residual = _contains_tensor_access(
            row_loop.body,
            decl.operand,
            metadata.index_ids,
            llir.TensorAccessRole.INPUT_READ,
        )
    except (
        LLIRTraversalError,
        AttributeError,
        RecursionError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_RELAYOUT_LOST, str(error))
    if rewritten != 1 or residual:
        _fail(
            _RELAYOUT_LOST,
            "the staged operand's emitted read was not redirected exactly once",
        )

    # 2. Adapt the sparse prefetch to the packed storage, passing this
    # lowering's own coordinate-array spelling so the legacy name scan
    # never runs.
    cursor = lowering.loops[lowering.window_position].cursors[0]
    try:
        redirected_prefetches = _redirect_sparse_prefetch(
            window_loop,
            operand_value_array,
            packed_name,
            panel_outer_name,
            panel_end,
            pack_tile_var,
            stage_row_origin,
            coordinate_array_name=lowering._cursor_crd_array(cursor).name,
        )
    except NotImplementedError as error:
        _fail(_RELAYOUT_LOST, str(error))
    if redirected_prefetches != 1:
        _fail(
            _RELAYOUT_LOST,
            "the staged operand requires exactly one canonical sparse "
            "prefetch guard",
        )
    try:
        residual_operand_prefetches = _count_direct_prefetches(
            window_loop.body, operand_value_array
        )
    except (
        LLIRTraversalError,
        AttributeError,
        RecursionError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_RELAYOUT_LOST, str(error))
    if residual_operand_prefetches:
        _fail(
            _RELAYOUT_LOST,
            "the staged operand retains a noncanonical sparse prefetch guard",
        )

    # 3. Insert the compatibility range guard directly after the window's
    # complete resolved-coordinate skeleton, re-identified against its
    # detached pre-pass snapshot at the canonical lexical position directly
    # after the rewritten prefetch.  Content equality alone is insufficient:
    # moving either the declaration or its whole context below a use must fail
    # closed.
    coord_candidates = [
        index + 1
        for index in range(len(window_loop.body) - 2)
        if all(
            lowering._exact_panel_state_matches(actual, expected)
            for actual, expected in zip(
                window_loop.body[index : index + 3],
                coord_snapshot,
            )
        )
    ]
    if coord_candidates != [2]:
        _fail(
            _RELAYOUT_LOST,
            "the window's resolved coordinate does not retain its exact "
            "contiguous pre-pass context and lexical position",
        )
    coord_index = coord_candidates[0]
    window_loop.body.insert(
        coord_index + 1,
        _panel_range_guard(panel_dim_name, panel_outer_name, panel_end),
    )

    # 4. Build and place the staging (pack) loop at the scope position.
    pack_row = _unique_name(f"{panel_dim_name}_pack", used_names)
    pack_col = _unique_name(f"{pack_dim_name}_pack", used_names)
    logical_pack_col = _unique_name(f"{pack_dim_name}_packed", used_names)
    pack_outer = _relayout_pack_loop(
        panel_scoped=panel_scoped,
        pack_row=pack_row,
        pack_col=pack_col,
        logical_pack_col=logical_pack_col,
        packed_name=packed_name,
        pointer_type=pointer_type,
        operand_value_array=operand_value_array,
        pack_outer_name=pack_outer_name,
        pack_tile_var=pack_tile_var,
        pack_axis_bound=pack_axis_bound,
        panel_axis_bound=panel_axis_bound,
        panel_outer_name=panel_outer_name,
        panel_end=panel_end,
    )
    pack_outer.scorch_index_var = f"pack:{operand_name}"
    scope_description = (
        f"{panel_dim_name} panel" if panel_scoped else f"full {panel_dim_name} axis"
    )
    stage_statements: List[llir.Stmt] = [
        llir.Comment(
            f"Pack {operand_name} {scope_description} into contiguous "
            f"{panel_dim_name}-major storage"
        ),
        pack_outer,
        llir.BlankLine(),
    ]
    if panel_scoped:
        stage_container = panel_loop.body
        stage_positions = [
            index for index, stmt in enumerate(stage_container) if stmt is row_loop
        ]
        if len(stage_positions) != 1:
            _fail(
                _RELAYOUT_LOST,
                "the completed panel no longer owns its row loop; the "
                "staging region cannot be placed",
            )
        stage_index = stage_positions[0]
    else:
        stage_container = pack_loop.body
        stage_index = 0
    stage_container[stage_index:stage_index] = stage_statements

    # 5. Allocate the reusable packed storage directly above the pack
    # origin loop, located by retained object identity.
    located_pack = lowering._locate_statement(function.body, pack_loop)
    if located_pack is None:
        _fail(
            _RELAYOUT_LOST,
            "the retained pack origin loop cannot be located in the "
            "assembled function",
        )
    pack_container, pack_index = located_pack
    stage_rows = panel_tile_var if panel_scoped else panel_axis_bound
    stage_rows_type = (
        llir.DataType.CONSTEXPR_INT if panel_scoped else llir.DataType.INT64
    )
    pack_container[pack_index:pack_index] = _relayout_storage_statements(
        operand=operand_name,
        storage_name=storage_name,
        packed_name=packed_name,
        pointer_type=pointer_type,
        scalar_type=scalar_type,
        stage_rows=stage_rows,
        stage_rows_type=stage_rows_type,
        pack_tile_var=pack_tile_var,
    )
    return function


_CHECKPOINT_NODE_TYPES = frozenset(SUPPORTED_LLIR_NODE_TYPES)
_CHECKPOINT_ENUM_TYPES = frozenset(
    (llir.AssignOp, llir.DataType, llir.TensorAccessRole)
)
# Immutable leaves plus the three pinned LLIR enum singleton types: everything
# a detached checkpoint may keep by reference rather than by copy.
_CHECKPOINT_PASSTHROUGH_TYPES = frozenset(
    (bool, int, float, str, *_CHECKPOINT_ENUM_TYPES)
)
_CHECKPOINT_IDENTITY_FACTORIES: Dict[type, Callable[[int], object]] = {
    AccessId: AccessId,
    SymbolId: SymbolId,
    IndexId: IndexId,
}
_CHECKPOINT_MAX_DEPTH = 256


class _OrderedKeyCheckpointError(Exception):
    """State the ordered-key target's own emission cannot contain."""


class _OrderedKeyExpectedBody:
    """One-traversal detaching mirror of the ordered-key target's own body.

    The completion boundary needs the exact statement list the managed
    pipeline must hand back, captured *before* any managed pass runs.  Building
    that reference by re-running the shared dynamic-vector pass was right in
    structure and wrong in ownership: the shared rewriter deliberately carries
    ``TensorAccessMetadata`` across by reference, so the reference body and the
    pipeline body pointed at one frozen provenance object and a hostile
    post-pass ``metadata.__dict__`` write moved both sides at once — the
    comparison then accepted its own corruption.

    This builder detaches instead.  Every node, every mutable container and
    every access-provenance identity in the reference is freshly owned, so the
    only objects it still shares with the pipeline input are immutable scalars
    and the three LLIR enum singletons, whose stored state
    ``_exact_sparse_completion_matches`` independently pins against an
    import-time snapshot.

    It is also the cheaper construction.  One traversal replaces the shared
    pass's declaration walk plus rewrite walk, and it mirrors exactly the three
    transformations the ordered-key target's own emission can undergo: the
    consecutive coordinate-store deduplication, the appending result-vector
    store, and the checked position store.  The policy is read from the shared
    pass's own frozen configuration rather than restated here, so the mirror
    cannot silently drift from the pass it mirrors.

    Anything the target never emits is refused rather than guessed at: a
    dynamic-vector declaration below the body root, and an indexed variable
    *spelling* — both are handled in the shared pass by machinery (a nested
    declaration scan, a pattern-substituted name) this boundary deliberately
    does not carry.  Refusing is safe in the direction that matters: it fails
    the compile closed with the completion defect code instead of comparing
    against a reference that does not describe the pipeline's contract.

    Every read is a ``type()`` test or an ``object.__getattribute__``: nothing
    here can be steered by a forged ``__class__``, ``__eq__``, ``__hash__`` or
    ``__reduce_ex__``.  Managed state never reaches this builder at all, since
    it runs before the pass manager is called.
    """

    def __init__(self, statements: List[llir.Stmt]) -> None:
        config = DYNAMIC_VECTOR_ACCESS_CONTEXT.config
        self._vector_type_prefix = config.vector_type_prefix
        self._append_suffixes = config.append_suffixes
        self._deduplicate_suffixes = config.deduplicate_suffixes
        self._append_method = config.append_method
        self._checked_set_function = config.checked_set_function
        self._source = statements
        self._vector_names = self._root_vector_names(statements)

    def _root_vector_names(self, statements: List[llir.Stmt]) -> frozenset:
        """Name the dynamic result vectors the body declares at its root."""

        names: Set[str] = set()
        for statement in statements:
            if type(statement) is not llir.VarDecl:
                continue
            variable = cast(llir.VarDecl, statement).var
            if (
                type(variable) is llir.Var
                and type(variable.type) is llir.DataType
                and variable.type.value.startswith(self._vector_type_prefix)
                and type(variable.name) is str
            ):
                names.add(variable.name)
        return frozenset(names)

    def build(self) -> List[llir.Stmt]:
        """Return the fully detached body the managed pipeline must produce."""

        return cast(List[llir.Stmt], self._sequence(self._source, 0))

    def _store_target(self, expression: object) -> Optional[Tuple[str, object]]:
        """Match one indexed store into a declared dynamic result vector."""

        if type(expression) is not llir.ArrayAccess:
            return None
        access = cast(llir.ArrayAccess, expression)
        array = access.array
        if type(array) is not llir.Var:
            return None
        name = cast(llir.Var, array).name
        if type(name) is not str or name not in self._vector_names:
            return None
        return name, access.index

    def _sequence(self, values: Sequence[object], depth: int) -> object:
        """Mirror one statement or expression sequence, deduplicating stores.

        Only an ``Assign`` can be deduplicated or converted, and an expression
        sequence cannot hold one, so both kinds of sequence take this one path
        without needing to be told apart.
        """

        if depth > _CHECKPOINT_MAX_DEPTH:
            raise _OrderedKeyCheckpointError(
                "the ordered workspace body exceeds the supported nesting depth"
            )
        assign_type = llir.Assign
        prepared: List[object] = []
        for candidate in values:
            if type(candidate) is assign_type:
                matched = self._store_target(cast(llir.Assign, candidate).var)
                if (
                    matched is not None
                    and cast(llir.Assign, candidate).op == llir.AssignOp.ASSIGN
                    and matched[0].endswith(self._deduplicate_suffixes)
                    and prepared
                    and type(prepared[-1]) is assign_type
                    and candidate == prepared[-1]
                ):
                    continue
            prepared.append(candidate)

        depth += 1
        value_of = self._value
        passthrough = _CHECKPOINT_PASSTHROUGH_TYPES
        built: List[object] = []
        for member in prepared:
            member_type = type(member)
            if member is None or member_type in passthrough:
                built.append(member)
            elif member_type is assign_type:
                built.append(self._store_statement(cast(llir.Assign, member), depth))
            else:
                built.append(value_of(member, depth))
        if type(values) is list:
            return built
        return tuple(built)

    def _store_statement(self, assignment: llir.Assign, depth: int) -> object:
        """Mirror one ``Assign``, converting a dynamic-vector store in place."""

        matched = self._store_target(assignment.var)
        if matched is None or assignment.op != llir.AssignOp.ASSIGN:
            return self._node(assignment, llir.Assign, depth)
        name, position = matched
        value = cast(llir.Expr, self._value(assignment.value, depth + 1))
        # This mirrors the conversion ``dynamic_vector_access_pass`` performs, so
        # it has to carry the statement's marker across exactly as that pass
        # does, or the reference and the emitted statement differ in the one
        # field neither of them reads.
        marker = assignment.result_storage
        detached_marker = (
            None if marker is None else _detach_result_storage_metadata(marker)
        )
        if name.endswith(self._append_suffixes):
            return llir.FunctionCallStmt(
                name=f"{name}.{self._append_method}",
                args=[value],
                result_storage=detached_marker,
            )
        return llir.FunctionCallStmt(
            name=self._checked_set_function,
            args=[
                llir.Var(name=name, type=llir.DataType.NO_TYPE),
                cast(llir.Expr, self._value(position, depth + 1)),
                value,
            ],
            result_storage=detached_marker,
            local_callable=False,
        )

    def _value(self, value: object, depth: int) -> object:
        value_type = type(value)
        # Immutable leaves dominate an emitted body, and enum members are
        # process-wide singletons the comparison side pins against an
        # import-time snapshot, so sharing them is required rather than
        # merely allowed.  One set test covers both.
        if value_type in _CHECKPOINT_PASSTHROUGH_TYPES or value is None:
            return value
        if value_type in _CHECKPOINT_NODE_TYPES:
            return self._node(value, value_type, depth)
        if value_type is list or value_type is tuple:
            return self._sequence(cast(Sequence[object], value), depth)
        if value_type is llir.TensorAccessMetadata:
            return _detach_tensor_access_metadata(
                cast(llir.TensorAccessMetadata, value)
            )
        if value_type is llir.ResultStorageMetadata:
            return _detach_result_storage_metadata(
                cast(llir.ResultStorageMetadata, value)
            )
        if value_type in _CHECKPOINT_IDENTITY_FACTORIES:
            stored = _stored_identity_value(value, value_type)
            if stored is None:
                raise _OrderedKeyCheckpointError(
                    "the ordered workspace body carries a malformed identity"
                )
            return _CHECKPOINT_IDENTITY_FACTORIES[value_type](stored)
        raise _OrderedKeyCheckpointError(
            "the ordered workspace body carries an unsupported value of type "
            f"'{value_type.__name__}'"
        )

    def _node(self, node: object, node_type: type, depth: int) -> object:
        if depth > _CHECKPOINT_MAX_DEPTH:
            raise _OrderedKeyCheckpointError(
                "the ordered workspace body exceeds the supported nesting depth"
            )
        state = object.__getattribute__(node, "__dict__")
        if type(state) is not dict:
            raise _OrderedKeyCheckpointError(
                f"an emitted '{node_type.__name__}' lost its stored field state"
            )
        if node_type is llir.Var:
            self._require_plain_variable(state)
        elif node_type is llir.VarDecl:
            self._require_root_declared_vector(state)
        clone: object = object.__new__(node_type)
        cloned_state = object.__getattribute__(clone, "__dict__")
        depth += 1
        value_of = self._value
        passthrough = _CHECKPOINT_PASSTHROUGH_TYPES
        for field_name, field_value in state.items():
            if type(field_name) is not str:
                raise _OrderedKeyCheckpointError(
                    f"an emitted '{node_type.__name__}' carries a non-string field"
                )
            if field_value is None or type(field_value) in passthrough:
                cloned_state[field_name] = field_value
            else:
                cloned_state[field_name] = value_of(field_value, depth)
        return clone

    def _require_plain_variable(self, state: Dict[str, object]) -> None:
        name = state.get("name")
        if type(name) is not str:
            raise _OrderedKeyCheckpointError("an emitted variable lost its name")
        if "[" in name:
            raise _OrderedKeyCheckpointError(
                "the ordered workspace target emits no subscripted variable "
                "spelling, so no name substitution is mirrored here"
            )

    def _require_root_declared_vector(self, state: Dict[str, object]) -> None:
        variable = state.get("var")
        if type(variable) is not llir.Var:
            return
        typed = cast(llir.Var, variable)
        if (
            type(typed.type) is llir.DataType
            and typed.type.value.startswith(self._vector_type_prefix)
            and typed.name not in self._vector_names
        ):
            raise _OrderedKeyCheckpointError(
                "the ordered workspace target declares every dynamic result "
                "vector at the body root"
            )


@dataclass(frozen=True)
class _OrderedKeyCompletionReference:
    """Everything the function this family returns is required to carry.

    The body is the detaching mirror's output.  The other four members are the
    ``llir.Function`` fields a body-only reference leaves unverified, and
    leaving them unverified was measured rather than supposed: after the
    reference is captured, dropping one argument, renaming the function, or
    rewriting the return type each reaches the emitted C++ with a corrupted
    public signature.  Every completion stage hands back the object it was
    given, so no identity requirement in the window observes any of them, and
    the body comparison never reads them.  The interface table, which scorch_ops
    validates every call with, is the fourth: captured from the same frozen ABI
    metadata as the signature.

    The signature is a pure function of the frozen ABI metadata, so it is
    captured from that same authority before the pass manager runs and compared
    on the far side of the completion window -- which covers ABI assembly
    itself, not only the four stages after it.  It costs a handful of argument
    nodes against a body of some hundreds of statements, and it is folded into
    the single existing traversal rather than added beside it, so the comparator
    is still entered exactly once per ordered-key compile.
    """

    body: List[llir.Stmt]
    return_type: llir.DataType
    name: str
    args: List[llir.Var]
    interface: llir.KernelInterface


def _ordered_key_expected_checkpoint(
    lowering: _TargetLowering,
    kernel_abi: TorchCppKernelABI,
    body: List[llir.Stmt],
) -> Optional[_OrderedKeyCompletionReference]:
    """Build the detached exact post-pipeline body before callbacks can run."""

    if type(lowering) not in (
        _OrderedKeySparseWorkspaceLowering,
        _CoordinateResultOrderedKeyLowering,
    ):
        return None
    if lowering.owns_two_phase_output():
        # The checkpoint's contract is "the managed pipeline did not change this
        # family's body beyond the one transformation the mirror models" -- the
        # dynamic-vector rewrite.  When the plan selects a two-pass strategy the
        # pipeline is SUPPOSED to change the body: the shared pass takes
        # ownership of allocation, both phase loops, final assembly and the
        # return, and its own ownership contract is the one in force -- the hard
        # coupling below plus the pass's ``applied`` bit, which fail closed
        # together if ownership is ambiguous in either direction.
        #
        # This is a scoping of two owners' two contracts, keyed on the same bit
        # the coupling already keys on, not a loosening of either.  Teaching the
        # mirror to re-derive the two-phase transformation instead would be a
        # second implementation of the shared pass whose only job is to agree
        # with the first, which is more code and strictly less verification.
        return None
    try:
        expected = _OrderedKeyExpectedBody(body).build()
    except (
        _OrderedKeyCheckpointError,
        AttributeError,
        RecursionError,
        TypeError,
        ValueError,
    ) as error:
        _fail(_SPARSE_WORKSPACE_LOST, str(error))
    if type(expected) is not list:
        _fail(
            _SPARSE_WORKSPACE_LOST,
            "the ordered workspace checkpoint did not remain a statement list",
        )
    try:
        signature = kernel_abi.signature()
        interface = kernel_abi.interface()
    except (AttributeError, TypeError, ValueError) as error:
        _fail(_SPARSE_WORKSPACE_LOST, str(error))
    if (
        type(signature) is not tuple
        or len(signature) != 3
        or type(signature[1]) is not str
        or type(signature[2]) is not list
        or type(interface) is not llir.KernelInterface
    ):
        _fail(
            _SPARSE_WORKSPACE_LOST,
            "the ordered workspace checkpoint could not capture an exact ABI "
            "signature and interface table to require of the assembled function",
        )
    return_type, name, args = signature
    return _OrderedKeyCompletionReference(
        body=expected,
        return_type=return_type,
        name=name,
        args=args,
        interface=interface,
    )


def _require_ordered_key_completion_checkpoint(
    actual: List[object],
    expected: Optional[_OrderedKeyCompletionReference],
) -> None:
    """Require exact final structure and fresh managed-pass ownership.

    ``actual`` is the assembled function's five stored fields in the reference's
    own order.  Wrapping them in one sequence keeps this a **single** comparator
    entry -- the property §51.7 measured as free and a committed test locks --
    and the comparator pops from the tail, so the O(#args) signature members are
    settled before the body traversal starts.
    """

    if expected is None:
        return
    try:
        matches = _exact_sparse_completion_matches(
            actual,
            [
                expected.body,
                expected.return_type,
                expected.name,
                expected.args,
                expected.interface,
            ],
        )
    except Exception as error:  # noqa: BLE001
        _fail(_SPARSE_WORKSPACE_LOST, str(error))
    if not matches:
        _fail(
            _SPARSE_WORKSPACE_LOST,
            "the managed pipeline or a completion stage changed the ordered "
            "workspace body, its ABI signature or interface table, or returned "
            "shared ownership",
        )


def _require_ordered_key_completed_body(
    returned: llir.Function,
    assembled: llir.Function,
    pipeline_body: List[llir.Stmt],
    expected: Optional[_OrderedKeyCompletionReference],
) -> None:
    """Verify the completion boundary on the body the CALLER actually receives.

    Four stages sit between the pipeline's statement list and the function this
    lowering returns -- ABI assembly, then the parallel, panel, result-tile and
    relayout completions.  Checking the pipeline's list and then carrying that
    verification across the window by object identity leaves one class open: an
    in-place mutation *inside* an already-verified statement preserves every
    identity, so a nested rewrite or a duplicated statement one level down is
    invisible.  That was measured, not supposed -- a comment rewritten inside a
    verified statement reaches the emitted source, and a statement duplicated
    inside the ordered drain compiles.

    The single structural comparison is therefore performed **here**, against
    the assembled function's stored state, rather than before assembly.  That is
    the same one traversal at the same cost, moved to the far side of the
    window, so the whole window is covered by structure rather than by a
    reachability argument about what happens to run inside it.

    What the comparison covers is the function's **whole** stored state, not
    only its body.  A body-only reference leaves ``return_type``, ``name``,
    ``args`` and ``interface`` verified by nothing, and that gap is measured rather than
    hypothetical: after the reference is captured, renaming the function,
    rewriting the return type, or dropping one argument each compiles, with the
    corrupted public signature in the emitted C++.  Codegen type-checks the
    argument *elements* but never which arguments they are, so it is not a
    backstop for content.  The exact root field set is required for the same
    reason -- an added stored field would otherwise ride along unread.

    Three cheap requirements bound the root before the traversal starts.

    *The returned function is the assembled function.*  This is a real
    invariant, and it is worth stating exactly what it does and does not prove.
    All four completion stages return the object they were given -- none
    constructs a new ``llir.Function`` -- so this requirement cannot detect that
    a stage *ran*; a fused workspace-plus-tile contract would satisfy it.  What
    fails closed for such a plan is the structural comparison below, because
    result-tile completion rewrites nested loop bodies the reference does not
    contain.  That comparison is therefore the gate a future fused contract has
    to extend deliberately, and this requirement is the cheaper, narrower one:
    no stage substituted a different function object.

    *The root is an exact ``llir.Function``.*  A hostile assembler returning a
    ``Function`` subclass carrying identical state satisfies every identity test
    here.  Codegen does independently refuse it, for every family, on exact-type
    dispatch -- so this is not the only barrier -- but it refuses as a generic
    unknown-node ``CodegenError``, and this family owns its own diagnosis.

    *Assembly preserved the verified statements as objects.*  ``list(body)``
    keeps every statement, so per-index identity against the pipeline's own list
    additionally pins that assembly substituted no value-equal twin -- a
    detachment property the structural compare alone would accept -- and names
    the offending index.
    """

    if expected is None:
        return
    if returned is not assembled:
        _fail(
            _SPARSE_WORKSPACE_LOST,
            "an ordered workspace plan reached a post-assembly completion "
            "stage, which has no replay contract with the verified body",
        )
    if type(assembled) is not llir.Function:
        _fail(
            _SPARSE_WORKSPACE_LOST,
            "ABI assembly did not return an exact LLIR function for an "
            "ordered workspace plan",
        )
    try:
        state = object.__getattribute__(assembled, "__dict__")
        if type(state) is not dict or len(state) != 5:
            _fail(
                _SPARSE_WORKSPACE_LOST,
                "an ordered workspace plan's assembled function does not carry "
                "exactly the five declared LLIR function fields",
            )
        body = state["body"]
        return_type = state["return_type"]
        name = state["name"]
        args = state["args"]
        interface = state["interface"]
    except (AttributeError, KeyError, TypeError) as error:
        _fail(_SPARSE_WORKSPACE_LOST, str(error))
    if type(body) is not list or len(body) != len(pipeline_body):
        _fail(
            _SPARSE_WORKSPACE_LOST,
            "ABI assembly did not carry the ordered workspace body forward as "
            "one statement list of the same length",
        )
    for index, statement in enumerate(pipeline_body):
        if body[index] is not statement:
            _fail(
                _SPARSE_WORKSPACE_LOST,
                "ABI assembly replaced, reordered or duplicated ordered "
                f"workspace statement {index}",
            )
    _require_ordered_key_completion_checkpoint(
        [body, return_type, name, args, interface], expected
    )


def _has_coordinate_result(program: LoopProgram) -> bool:
    """Whether the program's one output is stored in coordinate (COO) levels."""

    if len(program.outputs) != 1:
        return False
    for decl in program.tensors:
        if decl.symbol == program.outputs[0]:
            return bool(decl.levels) and all(
                level.kind is LevelKind.COORDINATE for level in decl.levels
            )
    return False


def _compressed_result_twin(program: LoopProgram) -> LoopProgram:
    """``program`` with every level of its coordinate result compressed.

    Nothing else changes: the level nodes keep their identities and modes,
    and no statement of a program names a level's kind.  The twin is verified
    here, so a family built on it starts from a verified program as every
    other one does.
    """

    twin = replace(
        program,
        tensors=tuple(
            (
                replace(
                    decl,
                    levels=tuple(
                        replace(level, kind=LevelKind.COMPRESSED)
                        for level in decl.levels
                    ),
                )
                if decl.symbol == program.outputs[0]
                else decl
            )
            for decl in program.tensors
        ),
    )
    # The recorded assembly strategy belongs to the coordinate receiver and was
    # verified against it with the program (``_owned_input_shapes``).  The
    # parallel single pass is legal for a COO result that stores one input's
    # entries (``entries_of``) and for no all-compressed receiver without a
    # dense level zero, so a twin of such a program is verified without the
    # strategy and keeps it: the coordinate-result families read it from the
    # twin.  Every other twin is verified as it is.
    verify_program(twin if program.entries_of is None else replace(twin, assembly=None))
    return twin


def _require_no_coordinate_operand_positions(
    lowering: "_TargetLowering", statements: List[llir.Stmt]
) -> None:
    """Fail closed if a loop nest names a position array of a COO operand.

    A coordinate level stores no position array and the kernel declares none
    for it, so a nest that reads one was lowered by code written for a
    compressed level, and the kernel holding it would not build.  The shared
    single-cursor loop and the intersection merge read none; this is the
    independent check that no other emission path was reached with one.
    """

    forbidden = tuple(
        f"{decl.name}{level}_pos"
        for symbol in lowering._input_symbols
        for decl in (lowering.decls[symbol],)
        if any(kind.kind is LevelKind.COORDINATE for kind in decl.levels)
        for level in range(len(decl.levels) + 1)
    )
    if not forbidden:
        return

    class _Names(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="check_coordinate_operand_reads",
                )
            )
            self.positions: List[str] = []

        def enter_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            name = getattr(node, "name", None)
            if type(name) is str and any(
                name == array or name.startswith(array + ".") for array in forbidden
            ):
                self.positions.append(name)

    names = _Names()
    names.walk(cast(Any, statements))
    if names.positions:
        _fail(
            "unsupported_level_kind",
            f"the loop nest names the position array {names.positions[0]!r} "
            "of an operand whose levels are coordinate levels, which store "
            "none",
        )


def _require_coordinate_result_assembly(
    lowering: "_TargetLowering",
    statements: List[llir.Stmt],
    stored_entry_source: Optional[SymbolId] = None,
) -> None:
    """Fail closed unless every appended entry of a coordinate result is whole.

    Two properties of the emitted assembly, checked on the statements
    themselves.  No statement names a position array of the result: a
    coordinate level stores none, so a statement of the all-compressed twin
    that reads or writes one was not converted and the kernel holding it would
    not build.  And every statement list appends as many coordinates to each
    level as it appends values: an entry stores one coordinate per level, so
    a list that appends a value without one of them leaves that level's array
    shorter than the values array.
    """

    result_name = lowering.result_decl.name
    levels = len(lowering.result_decl.levels)
    forbidden = tuple(f"{result_name}{level}_pos" for level in range(levels + 1))
    value_append = f"{result_name}_values.emplace_back"
    value_array = f"{result_name}_values"
    # Only a program that names the input whose entries the result stores
    # (``entries_of``, passed here as ``stored_entry_source``) writes an entry
    # at a known position; every other one is checked on its appends alone.
    written_arrays = (
        {
            value_array,
            *(f"{result_name}{level}_crd" for level in range(levels)),
        }
        if stored_entry_source is not None
        else set()
    )
    coordinate_appends = tuple(
        (
            f"{result_name}{level}_crd.emplace_back",
            f"{result_name}{level}_crd.push_back",
        )
        for level in range(levels)
    )

    class _Assembly(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(
                LLIRTraversalContext(
                    stage="LoopIR target lowering",
                    pass_name="check_coordinate_result_assembly",
                )
            )
            self.positions: List[str] = []
            self.partial: List[int] = []
            self.scattered: List[List[str]] = []
            self.entries = 0

        def enter_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            name = getattr(node, "name", None)
            if type(name) is str and any(
                name == array or name.startswith(array + ".") for array in forbidden
            ):
                self.positions.append(name)

        def enter_statement_sequence(
            self, statements: Sequence[object], path: Tuple[str, ...]
        ) -> None:
            calls = [
                statement.name
                for statement in statements
                if type(statement) is llir.FunctionCallStmt
            ]
            # An entry written at a known position (the result allocated at a
            # driving input's entry count) writes the values array and every
            # level's coordinate array at that one position.
            writes = [
                (
                    cast(llir.Var, statement.var.array).name,
                    statement.var.index,
                )
                for statement in statements
                if type(statement) is llir.Assign
                and type(statement.var) is llir.ArrayAccess
                and type(statement.var.array) is llir.Var
                and cast(llir.Var, statement.var.array).name in written_arrays
            ]
            written = [name for name, _ in writes]
            values = calls.count(value_append) + written.count(value_array)
            self.entries += values
            for level, spellings in enumerate(coordinate_appends):
                stored = sum(calls.count(spelling) for spelling in spellings)
                stored += written.count(f"{result_name}{level}_crd")
                if stored != values:
                    self.partial.append(level)
            positions = {
                index.name if type(index) is llir.Var else repr(index)
                for _, index in writes
            }
            if len(positions) > 1 or any(
                type(index) is not llir.Var for _, index in writes
            ):
                self.scattered.append(sorted(positions))

    assembly = _Assembly()
    assembly.walk(cast(Any, statements))
    if assembly.positions:
        _fail(
            "unsupported_sparse_output",
            f"the assembly of coordinate result {result_name!r} names the "
            f"position array {assembly.positions[0]!r}, which a coordinate "
            "level does not store",
        )
    if assembly.partial:
        _fail(
            "unsupported_sparse_output",
            f"the assembly of coordinate result {result_name!r} appends a "
            f"value without a coordinate on level {assembly.partial[0]}",
        )
    if assembly.scattered:
        _fail(
            "unsupported_sparse_output",
            f"the assembly of coordinate result {result_name!r} writes one "
            f"entry's arrays at different positions {assembly.scattered[0]}",
        )
    if not assembly.entries:
        _fail(
            "unsupported_sparse_output",
            f"the assembly of coordinate result {result_name!r} appends no entry",
        )


def _require_reads_in_scope(function: llir.Function) -> None:
    """Refuse a kernel that reads a variable outside the block declaring it.

    Such a kernel is a defect of this lowering, and the C++ compiler would
    reject it at JIT time with an error that names no program.  Until
    2026-10-12 three four-dimensional sums reached it that way: a union case
    that drains one operand computed a dense position of the operand it does
    not iterate.
    """

    found = reads_out_of_scope(function)
    if not found:
        return
    names = ", ".join(sorted({name for name, _ in found}))
    _fail(
        "variable_read_out_of_scope",
        f"the lowered kernel reads {names} outside the block that declares "
        f"it (first at {'/'.join(found[0][1])})",
    )


def _owned_input_shapes(
    program: LoopProgram,
    input_shapes: Mapping[SymbolId, Tuple[int, ...]],
) -> Dict[SymbolId, Tuple[int, ...]]:
    """Verify the program and snapshot its shape bindings into an exact dict."""

    # Preserve the target's cheap malformed-program boundary before invoking
    # caller-controlled Mapping code. A second verification below closes the
    # mutation window after every callback from a custom mapping has returned;
    # an exact dict over exact SymbolId keys executes no caller code here.
    verify_program(program)
    mapping_callbacks_possible = type(input_shapes) is not dict
    try:
        shape_keys = tuple(input_shapes)
    except Exception as error:
        raise LoopIRTargetError(
            LoopIRTargetDefect(
                "invalid_shape_binding",
                "input shapes could not be snapshotted",
            )
        ) from error
    shape_key_values: List[int] = []
    for key in shape_keys:
        if type(key) is not SymbolId or type(getattr(key, "value", None)) is not int:
            _fail(
                "invalid_shape_binding",
                "input shape keys must be exact int-valued SymbolId values",
            )
        shape_key_values.append(key.value)
    if len(set(shape_key_values)) != len(shape_key_values):
        _fail(
            "invalid_shape_binding",
            "input shape keys must be unique SymbolId values",
        )
    owned_input_shapes: Dict[SymbolId, Tuple[int, ...]] = {}
    for key, key_value in zip(shape_keys, shape_key_values):
        try:
            shape = input_shapes[key]
        except Exception as error:
            raise LoopIRTargetError(
                LoopIRTargetDefect(
                    "invalid_shape_binding",
                    "input shapes could not be snapshotted",
                )
            ) from error
        if (
            type(key) is not SymbolId
            or type(getattr(key, "value", None)) is not int
            or key.value != key_value
        ):
            _fail(
                "invalid_shape_binding",
                "input shape keys changed while values were being snapshotted",
            )
        owned_input_shapes[SymbolId(key_value)] = shape

    # Mapping iteration and lookup can execute caller-controlled code. Own
    # every binding and reverify after custom callbacks so they cannot leave
    # a frozen program in untrusted state.
    if mapping_callbacks_possible:
        verify_program(program)
    return owned_input_shapes


def _select_lowering(
    program: LoopProgram,
    owned_input_shapes: Dict[SymbolId, Tuple[int, ...]],
    result_shape: Tuple[int, ...],
) -> Tuple[_TargetLowering, bool]:
    """Build the target family's lowering for a verified program.

    Returns it with whether the result is a coordinate (COO) result, which is
    lowered on its all-compressed twin.
    """

    # An append out of its result's storage order is a relabelled copy of one
    # input (an operand conversion).  Only the two-pass relabelled-copy target
    # builds one; every other family appends in order, so the program goes
    # there or nowhere, and that target refuses with a code what it does not
    # emit.
    if _relabelled_copy_chain(program):
        return (
            _RelabelledCopyAssemblyLowering(program, owned_input_shapes, result_shape),
            False,
        )

    # A coordinate level has no position array.  The generic, ordered-key
    # and multi-compressed families walk every operand through the shared
    # single-cursor loop (``_TargetLowering._lower_sparse``), which lowers
    # one.  The two narrow workspace families and the dense-domain family
    # spell their own loops over an operand's position arrays: the narrow
    # ones are skipped, so the program falls to the families below exactly as
    # one they decline does, and the dense-domain one fails closed.
    coordinate_tensors = [
        decl.name
        for decl in program.tensors
        if any(level.kind is LevelKind.COORDINATE for level in decl.levels)
    ]

    # A coordinate (COO) result is lowered on its all-compressed twin: the
    # same program with every result level compressed.  The twin's entries
    # are appended one per stored cell in lexicographic order of the storage
    # levels, which is the order a COO result stores them in, so the family
    # chosen for the twin, its loop nest, its workspace and its drain are the
    # COO program's too.  The chosen lowering is then told the result is
    # coordinate by its class (``_coordinate_result``), which changes only what
    # an append stores.  ``coordinate_tensors`` above still names the result,
    # so the families that spell their own result assembly are not chosen for
    # it.
    coordinate_result = _has_coordinate_result(program)
    if coordinate_result:
        program = _compressed_result_twin(program)
    ordered_key_family: Type[_TargetLowering] = (
        _CoordinateResultOrderedKeyLowering
        if coordinate_result
        else _OrderedKeySparseWorkspaceLowering
    )
    assembly_family: Type[_TargetLowering] = (
        _CoordinateResultAssemblyLowering
        if coordinate_result
        else _MultiCompressedAssemblyLowering
    )

    lowering: _TargetLowering
    narrow: Optional[_TargetLowering] = None
    dense_union = _contains_dense_union(program.body)
    # A loop that visits every coordinate of a dimension while following
    # sorted streams is lowered by the generic target (dense results) and by
    # the united assembly (an elementwise sum into compressed levels); no
    # other family target has its iteration.
    dense_union_assembly = (
        dense_union
        and any(
            level.kind is LevelKind.COMPRESSED
            for decl in program.tensors
            if program.outputs and decl.symbol == program.outputs[0]
            for level in decl.levels
        )
        and _multi_compressed_assembly_chain(program)
    )
    if dense_union and not dense_union_assembly:
        lowering = _TargetLowering(program, owned_input_shapes, result_shape)
    elif coordinate_tensors:
        pass
    elif _sparse_workspace_chain(program):
        result_decl = next(
            (
                decl
                for decl in program.tensors
                if program.outputs and decl.symbol == program.outputs[0]
            ),
            None,
        )
        row_scope = result_decl is not None and tuple(
            level.kind for level in result_decl.levels
        ) == (LevelKind.DENSE, LevelKind.COMPRESSED)
        narrow = _narrow_family_lowering(
            (
                _RowScopeSparseWorkspaceLowering
                if row_scope
                else _SparseWorkspaceLowering
            ),
            program,
            owned_input_shapes,
            result_shape,
        )
    elif _parallel_sparse_workspace_chain(program):
        narrow = _narrow_family_lowering(
            _ParallelSparseWorkspaceLowering,
            program,
            owned_input_shapes,
            result_shape,
        )
    if dense_union and not dense_union_assembly:
        pass
    elif dense_union_assembly:
        lowering = assembly_family(program, owned_input_shapes, result_shape)
    elif narrow is not None:
        lowering = narrow
    elif _ordered_key_sparse_workspace_chain(program):
        if _ordered_key_target_admits(program):
            lowering = ordered_key_family(program, owned_input_shapes, result_shape)
        else:
            lowering = assembly_family(program, owned_input_shapes, result_shape)
    elif _dense_domain_mixed_chain(program):
        if coordinate_tensors:
            _fail(
                "unsupported_level_kind",
                f"tensor {coordinate_tensors[0]!r} has coordinate levels, "
                "which the dense-domain target family does not lower",
            )
        lowering = _DenseDomainMixedLowering(program, owned_input_shapes, result_shape)
    elif _multi_compressed_assembly_chain(program) or _bound_prefix_assembly_chain(
        program
    ):
        lowering = assembly_family(program, owned_input_shapes, result_shape)
    elif coordinate_result:
        # No family that assembles a coordinate result admits the twin.  The
        # generic family states why it refuses the twin, which is why this
        # program is refused; were it to admit the twin, it would assemble
        # compressed levels, so that fails closed too.
        _TargetLowering(program, owned_input_shapes, result_shape)
        _fail(
            "unsupported_sparse_output",
            "a coordinate result is assembled by the ordered-key and "
            "ordered-append target families only, and neither admits this "
            "program",
        )
    else:
        lowering = _TargetLowering(program, owned_input_shapes, result_shape)
    if (
        program.entries_of is not None
        and lowering.stored_entry_source() != program.entries_of
    ):
        # Every other family stores the entries its statements write, which
        # are fewer: storing them would quietly change the result's structure.
        _fail(
            UNSUPPORTED_ENTRIES_OF,
            f"{type(lowering).__name__} stores the entries its statements write, "
            "not every stored entry of the input the program names",
        )
    return lowering, coordinate_result


def assembles_sparse_result(program: LoopProgram) -> bool:
    """Whether a result of ``program`` has a level that is not dense.

    Only such a program assembles anything an assembly strategy describes: a
    result with dense levels only is written by coordinate.
    """

    return any(
        level.kind is not LevelKind.DENSE
        for decl in program.tensors
        if decl.symbol in program.outputs
        for level in decl.levels
    )


@dataclass(frozen=True)
class AssemblyChoices:
    """The sparse-assembly strategies one program can be emitted with.

    ``host`` names the target family that lowers the program.  ``emittable`` is
    every strategy a plan can record for it and get a kernel, in the order
    :data:`SPARSE_ASSEMBLY_STRATEGIES` lists them; a recorded strategy outside
    it is refused.  ``split_extent`` is the most parts a parallel assembly of
    it is split into, as the target reads it
    (:meth:`_TargetLowering.assembly_split_extent`): the extent of the result's
    first level, or, for a loop over one input's stored entries, the product of
    the result's extents (``None`` for a scalar result).  ``sparse_result`` says
    whether the result has a level
    that is not dense: only then does the program assemble anything a strategy
    describes.  Nothing here weighs that extent, a density or a thread count:
    which emittable strategy to use is the scheduler's decision.
    """

    host: str
    emittable: Tuple[str, ...]
    split_extent: Optional[int]
    sparse_result: bool


def assembly_choices(
    program: LoopProgram,
    *,
    input_shapes: Mapping[SymbolId, Tuple[int, ...]],
    result_shape: Tuple[int, ...],
) -> AssemblyChoices:
    """Which assembly strategies the target can emit ``program`` with.

    Asked of a scheduled program that records no strategy yet, by the layer that
    is about to choose one.  The answer comes from a lowering built for the
    question and discarded, because a family may have to emit its serial body to
    give it; the lowering that emits the kernel is built afterwards, from the
    program that records the choice.
    """

    owned_input_shapes = _owned_input_shapes(program, input_shapes)
    if program.assembly is not None:
        _fail(
            INVALID_SCHEDULE_ASSEMBLY,
            "the program already records an assembly strategy; the strategies "
            "it can be emitted with are asked before one is recorded",
        )
    lowering, _ = _select_lowering(program, owned_input_shapes, result_shape)
    return AssemblyChoices(
        host=type(lowering).__name__,
        emittable=lowering.emittable_assemblies(),
        split_extent=lowering.assembly_split_extent(),
        sparse_result=assembles_sparse_result(program),
    )


def with_recorded_assembly(
    program: LoopProgram,
    *,
    input_shapes: Mapping[SymbolId, Tuple[int, ...]],
    result_shape: Tuple[int, ...],
) -> Tuple[LoopProgram, Optional[AssemblyChoices]]:
    """``program`` with an assembly strategy recorded, if it assembles a sparse result.

    A program reaches target lowering without a strategy when no automatic plan
    was completed for it: it was not scheduled, or its plan was written by a
    caller who named none.  The strategy is then the automatic rule's, from
    the same two facts the assembly stage reads for an automatic plan (the
    strategies this program can be emitted with, and its result's first
    extent), so the kernel does not depend on which route compiled the program.
    The strategy is recorded on the returned copy; the caller's program is not
    changed.  A program that already records a strategy, and one whose result
    has dense levels only, are returned as they are, with ``None`` for the
    choices that were not asked.
    """

    if program.assembly is not None or not assembles_sparse_result(program):
        return program, None
    choices = assembly_choices(
        program, input_shapes=input_shapes, result_shape=result_shape
    )
    if not choices.emittable:
        _fail(
            UNSUPPORTED_ASSEMBLY_HOST,
            f"{choices.host} reports no assembly strategy for a result with a "
            "level that is not dense",
        )
    recorded = replace(
        program,
        assembly=AssemblyStrategy(
            automatic_assembly(choices.emittable, choices.split_extent)
        ),
    )
    return recorded, choices


#: A schedule keeps a vector mark on a loop the target does not mark
#: (``LoopProgram.vector_loops``).
UNSUPPORTED_VECTOR_LOOP = "unsupported_vector_loop"

_VECTOR_LOOP_SUFFIX = {
    VectorLoopPart.LOGICAL: "",
    VectorLoopPart.OUTER: "_out",
    VectorLoopPart.INNER: "_in",
}


def _vector_loop_identity_names(program: LoopProgram) -> Optional[Tuple[str, ...]]:
    """The loop identity names a program's recorded vector marks name.

    ``None`` when the program records no vector decision.  The target names
    each loop it emits (``llir.ForLoop.scorch_index_var``) by its dimension's
    display name, with ``_out`` for the origin loop of a split or panel and
    ``_in`` for a split's point loop: the spelling the shipped compiler's
    schedule lowering reads (``scheduler._render_loop_ref``), so one request
    names the same loops in both compilers.
    """

    marks = program.vector_loops
    if marks is None:
        return None
    dimension_names = {decl.dimension: decl.name for decl in program.dimensions}
    tensors = {decl.symbol: decl for decl in program.tensors}
    statements = [
        node for node in _walk_declared_schema(program.body) if isinstance(node, Stmt)
    ]
    names: List[str] = []
    for mark in marks:
        node = next(
            (
                statement
                for statement in statements
                if _vector_target_matches(statement, mark.index, mark.part)
            ),
            None,
        )
        if node is None:
            _fail(
                UNSUPPORTED_VECTOR_LOOP,
                "a vector mark names a loop the program does not bind",
            )
        if type(node) is SparseFor or type(node) is MergedSparseFor:
            cursor = (
                cast(SparseFor, node).cursor
                if type(node) is SparseFor
                else cast(MergedSparseFor, node).cursors[0]
            )
            decl = tensors[cursor.tensor]
            dimension = decl.dimensions[decl.levels[cursor.level].mode]
        else:
            # DenseFor, TileOuterFor, TileInnerFor and PanelOuterFor each name
            # the dimension they iterate.
            dimension = cast(DenseFor, node).dimension
        names.append(dimension_names[dimension] + _VECTOR_LOOP_SUFFIX[mark.part])
    return tuple(names)


def _lower_loopir_to_llir_owned(
    program: LoopProgram,
    *,
    input_shapes: Mapping[SymbolId, Tuple[int, ...]],
    result_shape: Tuple[int, ...],
    compile_options: CompileOptions,
    compilation_context: Optional[CompilationContext],
) -> llir.Function:
    """Execute target lowering under an already-owned timing boundary."""

    # A direct caller may hand over a program with no strategy; the pipeline's
    # assembly stage has already recorded one.
    program, _ = with_recorded_assembly(
        program, input_shapes=input_shapes, result_shape=result_shape
    )
    owned_input_shapes = _owned_input_shapes(program, input_shapes)
    lowering, coordinate_result = _select_lowering(
        program, owned_input_shapes, result_shape
    )
    raw_statements = lowering.raw_loop_statements()
    unmarkable = select_vector_marks(
        raw_statements, _vector_loop_identity_names(program)
    )
    if unmarkable:
        _fail(
            UNSUPPORTED_VECTOR_LOOP,
            f"the schedule keeps {', '.join(map(repr, unmarkable))} marked for "
            "vector instructions, and this kernel does not mark them: a mark is "
            "placed only on a loop of a sum kept in a register, not parallel or "
            "unrolled, with no early exit and no loop over a compressed level's "
            "positions in its body",
        )
    kernel_abi = lowering.kernel_abi()
    assembler = lowering.result_assembler()
    if coordinate_result:
        _require_coordinate_result_assembly(
            lowering,
            raw_statements,
            stored_entry_source=lowering.stored_entry_source(),
        )
    _require_no_coordinate_operand_positions(lowering, raw_statements)

    entry_stmts = kernel_abi.emit_entry_bindings()
    size_stmts = lowering.result_size_inits()
    if size_stmts:
        # An all-compressed result has no dense level sizes; the legacy
        # pipeline emits neither the initializers nor their comment.
        size_stmts = [
            llir.Comment("Init result tensor level sizes"),
            *size_stmts,
        ]
    prologue_stmts = kernel_abi.emit_input_prologue()
    value_init_stmts = assembler.emit_value_array_init()
    tile_size_stmts = lowering.tile_size_inits()
    level_indices_stmts = lowering.prepare_result_level_indices(
        assembler.emit_level_indices_init()
    )
    if level_indices_stmts:
        level_indices_stmts = [
            llir.Comment("Init result level indices"),
            *level_indices_stmts,
        ]
    final_assembly_stmts = assembler.emit_final_assembly()
    ordered_key_completion_reference = _ordered_key_expected_checkpoint(
        lowering,
        kernel_abi,
        [
            *entry_stmts,
            *size_stmts,
            *prologue_stmts,
            llir.BlankLine(),
            *level_indices_stmts,
            llir.Comment("Initialize result value array"),
            *value_init_stmts,
            *tile_size_stmts,
            llir.BlankLine(),
            *raw_statements,
            *final_assembly_stmts,
        ],
    )

    def assemble_body(
        transformed_body: LLIRStatementListArtifact,
        compressed_output_parallel: bool,
    ) -> LLIRRewriteArtifact:
        if compressed_output_parallel != lowering.owns_two_phase_output():
            # Families outside the parallel workspace target never produce
            # two-phase output; the owning family conversely requires the
            # shared pass to have taken ownership, so a silently detached
            # no-op cannot degrade it to an unallocated serial assembly.
            raise LoopIRTargetError(
                LoopIRTargetDefect(
                    (
                        "unsupported_program_shape"
                        if compressed_output_parallel
                        else _SPARSE_WORKSPACE_LOST
                    ),
                    (
                        "LoopIR lowering never produces compressed "
                        "two-phase output assembly"
                        if compressed_output_parallel
                        else "the shared compressed-Where pass did not take "
                        "ownership of the two-phase parallel assembly"
                    ),
                )
            )
        if compressed_output_parallel:
            # The pass owns output allocation, both phase loops, final
            # assembly, and the return; mirror the legacy applied-branch
            # composition exactly.
            return LLIRRewriteArtifact(
                [
                    *entry_stmts,
                    *size_stmts,
                    *prologue_stmts,
                    llir.BlankLine(),
                    *tile_size_stmts,
                    llir.BlankLine(),
                    *transformed_body.statements,
                ]
            )
        body_stmts: List[llir.Stmt] = [
            *entry_stmts,
            *size_stmts,
            *prologue_stmts,
            llir.BlankLine(),
            *level_indices_stmts,
            llir.Comment("Initialize result value array"),
            *value_init_stmts,
            *tile_size_stmts,
            llir.BlankLine(),
            *transformed_body.statements,
            *final_assembly_stmts,
        ]
        return LLIRRewriteArtifact(body_stmts)

    manager = LLIRPassManager.from_compile_options(compile_options)
    compressed_where_pass_spec = lowering.compressed_where_pass_spec(compile_options)
    if compressed_where_pass_spec is None:
        # The one place every lowering passes through, so no family can forget
        # it: with no two-phase transform owning this output, the emitted
        # accumulation structure is whatever the family declared, and a request
        # for the one only that transform produces has to be refused rather than
        # accepted and dropped.
        lowering.require_accumulator_without_two_phase()
    try:
        pipeline_result = manager.run_production_pipeline(
            LLIRStatementListArtifact(raw_statements),
            compressed_where_pass_spec=compressed_where_pass_spec,
            dense_pointer_pass_spec=DensePointerHoistPassSpec(
                DensePointerHoistContext(
                    value_array_ctypes=lowering.value_array_ctypes()
                )
            ),
            body_assembler=assemble_body,
        )
    except LLIRPassPartialFailure as failure:
        if compilation_context is not None:
            compilation_context.record_llir_pass_runs(
                failure.completed_run_records,
                compile_options=compile_options,
                stage_id=CompilerStageId.LOOPIR_TO_LLIR_LOWERING,
            )
        raise failure.failure from None
    if compilation_context is not None:
        compilation_context.record_llir_pass_runs(
            pipeline_result.run_records,
            compile_options=compile_options,
            stage_id=CompilerStageId.LOOPIR_TO_LLIR_LOWERING,
        )
    assembled = kernel_abi.assemble_function(pipeline_result.artifact.value)
    completed_sparse_workspace = lowering.complete_sparse_workspace(assembled)
    returned = lowering.complete_relayout(
        lowering.complete_result_tile(
            lowering.complete_panel(
                lowering.complete_parallel(completed_sparse_workspace)
            )
        )
    )
    # The one structural comparison runs on the far side of the completion
    # window, so ABI assembly and all four completion stages are covered by
    # structure rather than by identity plus a reachability argument.
    _require_ordered_key_completed_body(
        returned,
        assembled,
        pipeline_result.artifact.value,
        ordered_key_completion_reference,
    )
    _require_reads_in_scope(returned)
    # The result check's dense blocks and the body's block checks, after every
    # pass and completion stage.
    kernel_abi.require_bounded_levels_checked(returned)
    return returned


def lower_loopir_to_llir(
    program: LoopProgram,
    *,
    input_shapes: Mapping[SymbolId, Tuple[int, ...]],
    result_shape: Tuple[int, ...],
    compile_options: Optional[CompileOptions] = None,
    compilation_context: Optional[CompilationContext] = None,
) -> llir.Function:
    """Lower one verified LoopIR program to a complete LLIR function.

    Runtime shapes are bound and cross-checked here; the returned function is
    the same structured-LLIR artifact the legacy path produces, ready for the
    exhaustive C++ emitter.  When a compilation context is supplied, this
    boundary owns the complete ``LOOPIR_TO_LLIR_LOWERING`` stage and its
    managed-pass records; callers do not pre-open that stage.
    """

    if (
        compilation_context is not None
        and type(compilation_context) is not CompilationContext
    ):
        raise TypeError("compilation_context must be a CompilationContext")
    if compile_options is None:
        compile_options = (
            compilation_context.compile_options
            if compilation_context is not None
            else CompileOptions.from_environment()
        )
    elif type(compile_options) is not CompileOptions:
        raise TypeError("compile_options must be a CompileOptions snapshot")
    if compilation_context is None:
        return _lower_loopir_to_llir_owned(
            program,
            input_shapes=input_shapes,
            result_shape=result_shape,
            compile_options=compile_options,
            compilation_context=None,
        )

    compilation_context.require_compile_options(
        compile_options,
        stage_id=CompilerStageId.LOOPIR_TO_LLIR_LOWERING,
    )
    token = compilation_context.begin_stage(
        CompilerStageId.LOOPIR_TO_LLIR_LOWERING,
        compile_options=compile_options,
    )
    try:
        lowered = _lower_loopir_to_llir_owned(
            program,
            input_shapes=input_shapes,
            result_shape=result_shape,
            compile_options=compile_options,
            compilation_context=compilation_context,
        )
    except Exception:
        compilation_context.fail_stage(token)
        raise
    compilation_context.complete_stage(token)
    return lowered
