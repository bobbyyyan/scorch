from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Any, Tuple, Callable, Union, Sequence

import torch

from . import llir
from .identity import (
    AccessId,
    IndexId,
    NodeId,
    SymbolId,
    new_access_id,
    new_index_id,
    new_node_id,
    new_symbol_id,
)
from ..format import TensorFormat, LevelType
from ..utils import parse_format
from ...exceptions import (
    ScorchAssertionError,
    ScorchError,
    ScorchNotImplementedError,
    ScorchTypeError,
)

# Type aliases for type hints
_UnaryOp = Callable[[Any], Any]
_BinaryOp = Callable[[Any, Any], Any]


class CIN:
    node_id: NodeId
    inserted_workspace: bool
    no_tile_list: List[IndexVar]

    def __init__(self) -> None:
        self.node_id = new_node_id()
        self.inserted_workspace = False
        self.no_tile_list = []

    def accept(self, visitor: CINVisitor) -> None:
        visitor.visit(self)

    @property
    def index_vars(self) -> List[IndexVar]:
        """
        Returns a list of all index variables in the CIN.
        """
        cin_ivar_getter = CINIndexVariablesGetter()
        cin_ivar_getter.visit(self)
        all_vars = cin_ivar_getter.free_vars + cin_ivar_getter.input_vars
        seen = set()
        ordered = []
        for index_var in all_vars:
            if index_var.index_id in seen:
                continue
            seen.add(index_var.index_id)
            ordered.append(index_var)
        return ordered

    @property
    def tensor_accesses(self, omit_workspace=True) -> List[TensorAccess]:
        """
        Returns a list of all tensor accesses in the CIN.

        For example, if the CIN is:
            ForAll(
                i,
                Where(
                    producer=ForAll(
                        j,
                        ForAll(
                            k,
                            TensorAssign(
                                accum_c[k],
                                A[i, j] * B[j, k],
                                op=Operation.ADD
                            )
                        )
                    ),
                    consumer=ForAll(
                        k,
                        TensorAssign(
                            C[i, k],
                            accum_c[k],
                        )
                    )
                )
            )

        Then, the tensor accesses are:
            [A[i, j], B[j, k], accum_c[k], C[i, k]]

        If omit_workspace is True, then workspace accesses are omitted:
            [A[i, j], B[j, k], C[i, k]]
        """

        class TensorAccessGetter(CINVisitorAccept):
            def __init__(self) -> None:
                self.tensor_accesses: List[TensorAccess] = []

            def visit_TensorAccess(self, node: TensorAccess) -> None:
                self.tensor_accesses.append(node)

            def visit_TensorAssign(self, node: TensorAssign) -> None:
                self.visit(node.lhs)
                self.visit(node.rhs)

            def visit_Where(self, node: Where) -> None:
                self.visit(node.producer)
                self.visit(node.consumer)

            def visit_ForAll(self, node: ForAll) -> None:
                self.visit(node.stmt)

        visitor = TensorAccessGetter()
        visitor.visit(self)
        if omit_workspace:
            return [ta for ta in visitor.tensor_accesses if not ta.is_workspace()]
        return visitor.tensor_accesses

    @property
    def loop_order(self) -> List[IndexVar]:
        """
        Returns a list of index variables in the order that they are looped over.
        """

        class LoopOrderGetter(CINVisitor):
            index_vars_ordered: List[IndexVar]
            free_vars: List[IndexVar]

            def __init__(self, stmt: Optional[CIN] = None):
                self.index_vars_ordered = []
                self.free_vars = []
                if stmt is not None:
                    self.visit(stmt)

            def visit_TensorAssign(self, node: TensorAssign) -> None:
                for var in node.get_lhs().get_index_vars():
                    self.free_vars.append(var)

            def visit_ForAll(self, node: ForAll) -> None:
                self.index_vars_ordered.append(node.index_var)
                self.visit(node.stmt)

            def visit_Where(self, node: Where) -> None:
                self.index_vars_ordered.append(
                    [node.producer.loop_order, node.consumer.loop_order]
                )

        loop_order_getter = LoopOrderGetter(self)
        return loop_order_getter.index_vars_ordered


class IndexExpr(CIN):
    """
    An expression in the taco IR.
    """

    def __mul__(self, other) -> "BinaryOp":
        return BinaryOp(Operation.MUL, self, other)

    def __add__(self, other) -> "BinaryOp":
        return BinaryOp(Operation.ADD, self, other)

    def __sub__(self, other) -> "BinaryOp":
        return BinaryOp(Operation.SUB, self, other)


class IndexStmt(CIN):
    """A statement is a list of tensor operations.
    e.g. A(i) = B(i) + C(i)
    """

    def __init__(self, lhs: Optional[IndexExpr], rhs: Optional[IndexExpr]):
        super().__init__()
        self.lhs = lhs
        self.rhs = rhs
        self.parent: Optional[IndexStmt] = None

    def __str__(self):
        return f"IndexStmt(lhs={self.lhs}, rhs={self.rhs})"

    def __repr__(self):
        return f"IndexStmt(lhs={self.lhs}, rhs={self.rhs})"

    def get_result_tensor_accesses(self) -> List["TensorAccess"]:
        class ResultTensorAccessCollector(CINVisitorAccept):
            def __init__(self):
                self.result_tensor_accesses: List[TensorAccess] = []

            def get_result_tensor_accesses(self):
                return self.result_tensor_accesses

            def visit_TensorAssign(self, node: TensorAssign):
                self.result_tensor_accesses.append(node.lhs)

        collector = ResultTensorAccessCollector()
        collector.visit(self)
        # self.accept(collector)
        return collector.get_result_tensor_accesses()

    def get_result_tensor_vars(self) -> List[TensorVar]:
        result_tensor_vars = []
        result_tensor_accesses: List[TensorAccess] = self.get_result_tensor_accesses()
        for tensor_access in result_tensor_accesses:
            if isinstance(tensor_access, TensorAccess):
                result_tensor_vars.append(tensor_access.get_tensor())
        return result_tensor_vars

    def get_rhs_tensor_accesses(self) -> List[TensorAccess]:
        class RHSAccessCollector(CINVisitorAccept):
            def __init__(self):
                self.rhs_tensor_accesses: List[TensorAccess] = []

            def get_rhs_tensor_accesses(self):
                return self.rhs_tensor_accesses

            def visit_TensorAccess(self, node: TensorAccess):
                self.rhs_tensor_accesses.append(node)

            def visit_TensorAssign(self, node: TensorAssign):
                self.visit(node.rhs)

            def visit_Where(self, node: Where):
                # Only want to visit the producer, because visiting the consumer
                # would add the workspace to the list of RHS accesses, which we
                # don't want.
                self.visit(node.producer)

        collector = RHSAccessCollector()
        collector.visit(self)
        return collector.get_rhs_tensor_accesses()

    def get_rhs_tensor_vars(self) -> List["TensorVar"]:
        rhs_tensor_vars = []
        rhs_tensor_accesses: List[TensorAccess] = self.get_rhs_tensor_accesses()
        for tensor_access in rhs_tensor_accesses:
            rhs_tensor_vars.append(tensor_access.get_tensor())
        return rhs_tensor_vars

    def get_rhs_workspaces(self) -> List[Workspace]:
        class WorkspaceGetter(CINVisitorAccept):
            def __init__(self) -> None:
                self.workspaces: List[Workspace] = []

            def visit_Workspace(self, node: Workspace) -> None:
                self.workspaces.append(node)

            def visit_TensorAssign(self, node: TensorAssign) -> None:
                self.visit(node.rhs)

            def visit_Where(self, node: Where) -> None:
                self.visit(node.producer)

            def visit_ForAll(self, node: ForAll) -> None:
                self.visit(node.stmt)

        visitor = WorkspaceGetter()
        visitor.visit(self)
        return visitor.workspaces

    def get_lhs_workspaces(self) -> List[Workspace]:
        class WorkspaceGetter(CINVisitorAccept):
            def __init__(self) -> None:
                self.workspaces: List[Workspace] = []

            def visit_Workspace(self, node: Workspace) -> None:
                self.workspaces.append(node)

            def visit_TensorAssign(self, node: TensorAssign) -> None:
                self.visit(node.lhs)

            def visit_Where(self, node: Where) -> None:
                self.visit(node.consumer)

            def visit_ForAll(self, node: ForAll) -> None:
                self.visit(node.stmt)

        visitor = WorkspaceGetter()
        visitor.visit(self)
        return visitor.workspaces

    def get_workspaces(self) -> List[Workspace]:
        workspaces = self.get_lhs_workspaces() + self.get_rhs_workspaces()
        seen = set()
        unique = []
        for workspace in workspaces:
            if workspace.symbol_id in seen:
                continue
            seen.add(workspace.symbol_id)
            unique.append(workspace)
        return unique

    def get_workspace_accesses(self) -> List[WorkspaceAccess]:
        class WorkspaceAccessGetter(CINVisitorAccept):
            def __init__(self) -> None:
                self.workspace_accesses: List[WorkspaceAccess] = []

            def visit_WorkspaceAccess(self, node: WorkspaceAccess) -> None:
                self.workspace_accesses.append(node)

            def visit_TensorAssign(self, node: TensorAssign) -> None:
                self.visit(node.lhs)
                self.visit(node.rhs)

            def visit_Where(self, node: Where) -> None:
                self.visit(node.producer)
                self.visit(node.consumer)

            def visit_ForAll(self, node: ForAll) -> None:
                self.visit(node.stmt)

        visitor = WorkspaceAccessGetter()
        visitor.visit(self)
        return visitor.workspace_accesses

    def get_index_vars(self) -> List[IndexVar]:
        class IndexVarCollector(CINVisitorAccept):
            def __init__(self) -> None:
                self.index_vars: List[IndexVar] = []

            def visit_IndexVar(self, node: IndexVar) -> None:
                if node not in self.index_vars:
                    self.index_vars.append(node)

        visitor = IndexVarCollector()
        visitor.visit(self)
        return visitor.index_vars

    def get_tile_size_vars(self) -> List[TileSizeVar]:
        index_vars = self.get_index_vars()
        tile_size_vars = []
        for index_var in index_vars:
            if (
                index_var.tile_size_var
                and index_var.tile_size_var not in tile_size_vars
            ):
                tile_size_vars.append(index_var.tile_size_var)

        return tile_size_vars

    def set_parent(self, parent: IndexStmt) -> None:
        self.parent = parent


class IndexVar(IndexExpr):
    """A tensor index variable.
    e.g. i, j, k, ...
    An index variable is bound to a set of coordinates by a forall statement.
    """

    is_tiled: bool
    is_outer: bool
    is_inner: bool
    tile_size_var: Optional[TileSizeVar]
    _legacy_tensor_accesses: List[TensorAccess]

    def __init__(
        self,
        name: str,
        expr: Optional[IndexVarExpr] = None,
        parent: Optional[IndexVar] = None,
    ):
        super().__init__()
        self.index_id: IndexId = new_index_id()
        self._name = name
        self._expr = expr
        self._parent = parent
        self.is_tiled = False
        self.is_outer = False
        self.is_inner = False
        self.tile_size_var = None
        self._legacy_tensor_accesses = []
        # if expr, then set parent of expr to self
        if expr:
            expr.set_parent(self)

    @property
    def name(self) -> str:
        if self._name is None:
            raise ScorchAssertionError(
                "IndexVar name is None", code="cin_node_state_missing"
            )
        return self._name

    @property
    def expr(self) -> IndexVarExpr:
        assert self._expr is not None, "IndexVar expr is None"
        return self._expr

    @expr.setter
    def expr(self, expr: IndexVarExpr) -> None:
        self._expr = expr
        expr.set_parent(self)

    def get_resolve_llir_stmts(self) -> List[llir.Stmt]:
        if isinstance(self.expr, IndexVarAdd):
            # int self.name = lhs.name + rhs.name
            return [
                llir.VarInit(
                    var=llir.Var(self.name, llir.DataType.INT64),
                    value=llir.Add(
                        left=llir.Var(self.expr.lhs.name, llir.DataType.INT64),
                        right=llir.Var(self.expr.rhs.name, llir.DataType.INT64),
                    ),
                )
            ]
        raise ScorchNotImplementedError(
            f"Resolve LLIR stmts for {self.expr} not implemented",
            code="index_expression_resolution_unsupported",
        )

    @property
    def parent(self) -> IndexVar:
        assert self._parent is not None, "IndexVar parent is None"
        return self._parent

    @parent.setter
    def parent(self, parent: IndexVar) -> None:
        self._parent = parent

    @property
    def has_parent(self) -> bool:
        return self._parent is not None

    def set_tile_size_var(
        self,
        tile_size_var: TileSizeVar,
        is_outer: Optional[bool] = None,
        is_inner: Optional[bool] = None,
    ) -> None:
        self.tile_size_var = tile_size_var
        self.parent.is_tiled = True
        if is_outer is not None:
            self.is_outer = is_outer
        if is_inner is not None:
            self.is_inner = is_inner

    def add_tensor_access(self, tensor_access: TensorAccess) -> None:
        if self not in tensor_access.indices:
            raise ScorchAssertionError(
                f"{self} not in {tensor_access}", code="cin_node_state_missing"
            )
        if tensor_access not in self.tensor_accesses:
            self.tensor_accesses.append(tensor_access)

    @property
    def tensor_accesses(self, omit_workspace: bool = True) -> List[TensorAccess]:
        del omit_workspace
        return self._legacy_tensor_accesses

    @tensor_accesses.setter
    def tensor_accesses(self, accesses: List[TensorAccess]) -> None:
        self._legacy_tensor_accesses = accesses

    @property
    def size_llir_var(self) -> llir.Var:
        # Get the size of the index variable from the dense tensor accesses
        dense_tensor_accesses = [
            ta for ta in self.tensor_accesses if ta.is_dense() and self in ta.indices
        ]
        if not (len(dense_tensor_accesses) > 0):
            raise ScorchAssertionError(
                "No dense tensor accesses", code="cin_node_state_missing"
            )
        # Pick one
        tensor_access = dense_tensor_accesses[0]
        level = tensor_access.level_of_index_var(self)
        # <tensor name>{level}_size
        return llir.Var(
            name=f"{tensor_access.tensor.name}{level}_size",
            type=llir.DataType.INT64,
        )

    def __str__(self):
        return str(self.name)

    def __repr__(self):
        return f"ivar_{self.name}"

    def __eq__(self, other):
        if isinstance(other, IndexVar):
            return self.index_id == other.index_id
        return False

    def __copy__(self):
        return IndexVar(deepcopy(self.name))

    def accept(self, visitor: "CINVisitor") -> None:
        return

    def __hash__(self):
        return hash(self.index_id)

    def __add__(self, other) -> IndexVarExpr:
        return IndexVarAdd(self, other)


@dataclass(frozen=False)
class TileSizeVar(IndexExpr):
    outer_index_var: IndexVar
    inner_index_var: IndexVar
    size: int
    _name: Optional[str] = None
    _index_var: Optional[IndexVar] = None
    unroll: bool = True

    @property
    def name(self) -> str:
        assert self._name is not None, "TileSizeVar name is None"
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        self._name = name

    @property
    def index_var(self) -> IndexVar:
        return (
            self._index_var
            or self.inner_index_var.parent
            or self.outer_index_var.parent
        )

    @index_var.setter
    def index_var(self, index_var: IndexVar) -> None:
        self._index_var = index_var

    @property
    def llir_var(self) -> llir.Var:
        return llir.Var(self.name, llir.DataType.CONSTEXPR_INT)

    @property
    def llir_var_init(self) -> llir.VarInit:
        return llir.VarInit(var=self.llir_var, value=llir.Literal(self.size))

    def __post_init__(self):
        CIN.__init__(self)
        # if _name is not given, set it to f"kTile_{index_var.name}"
        if self._name is None:
            self._name = f"kTile_{self.index_var.name}"
        self.outer_index_var.set_tile_size_var(self, is_outer=True)
        self.inner_index_var.set_tile_size_var(self, is_inner=True)


class IndexVarExpr(IndexExpr):
    """An expression involving index variables.
    e.g. 2 * i + j
    """

    def set_parent(self, parent: IndexVar) -> None:
        raise ScorchNotImplementedError(code="cin_node_method_abstract")


class IndexVarAdd(IndexVarExpr):
    """A sum of two index variables.
    e.g. i + j
    """

    def __init__(self, lhs: IndexVar, rhs: IndexVar):
        super().__init__()
        self.lhs = lhs
        self.rhs = rhs

    def get_lhs(self) -> IndexVar:
        return self.lhs

    def get_rhs(self) -> IndexVar:
        return self.rhs

    def set_parent(self, parent: IndexVar) -> None:
        self.lhs.parent = parent
        self.rhs.parent = parent

    def __str__(self):
        return f"{self.lhs} + {self.rhs}"

    def __repr__(self):
        return f"ivar_add_{self.lhs}_{self.rhs}"

    def __eq__(self, other):
        if isinstance(other, IndexVarAdd):
            return self.lhs == other.lhs and self.rhs == other.rhs
        return False

    def __copy__(self):
        return IndexVarAdd(deepcopy(self.lhs), deepcopy(self.rhs))

    def __hash__(self):
        return hash((self.lhs, self.rhs))


class TensorVar(IndexExpr):
    """A tensor variable.
    Tensors are maps from coordinates to scalar values.
    Tensors are only ever used in access expressions, where they are indexed by
    an index variable at each mode.
    Can be either an operand or a result.
    e.g. A, B, C, ...
    """

    _name: Optional[str]
    _format: Optional[TensorFormat]
    _assignment: Optional[TensorAssign]
    shape: Optional[Tuple[int, ...]]
    dtype: torch.dtype
    mode_order: Optional[List[int]]

    def __init__(
        self,
        name: Optional[str] = None,
        shape: Optional[Tuple[int, ...]] = None,
        fmt: Optional[Union[TensorFormat, str, List[str]]] = None,
        dtype: torch.dtype = torch.float32,
        mode_order: Optional[List[int]] = None,
    ):
        super().__init__()
        self.symbol_id: SymbolId = new_symbol_id()
        self._name = name
        self._format = None
        self._assignment = None
        self.shape = tuple(shape) if shape is not None else None

        # ``None`` is the absent format.  An empty string or list is the format
        # of a rank-0 tensor -- ``parse_format("")`` is ``TensorFormat('')`` --
        # and testing truth here dropped it, leaving a scalar with no format and
        # no mode order.
        if fmt is not None:
            self._format = parse_format(fmt)

        self.dtype = dtype

        if mode_order:
            self.mode_order = list(mode_order)
        elif self.shape:
            self.mode_order = list(range(len(self.shape)))
        elif self.format:
            self.mode_order = list(range(self.format.get_order()))
        else:
            self.mode_order = None

    @property
    def format(self) -> Optional[TensorFormat]:
        return self._format

    @format.setter
    def format(self, value: Optional[TensorFormat]) -> None:
        self._format = value

    @property
    def name(self) -> str:
        assert self._name is not None, "TensorVar name is None"
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        self._name = name

    def get_name(self) -> str:
        if self.name is None:
            raise ScorchAssertionError(
                "TensorVar name is None", code="cin_node_state_missing"
            )
        return self.name

    def get_format(self) -> TensorFormat:
        tensor_format = self.format
        if tensor_format is None:
            raise ScorchAssertionError(
                "TensorVar format is None", code="cin_node_state_missing"
            )
        return tensor_format

    def get_mode_order(self) -> Optional[List[int]]:
        return self.mode_order

    def get_level_types(self) -> List[LevelType]:
        return self.get_format().get_level_types()

    @property
    def levels(self) -> int:
        return len(self.get_level_types())

    def is_dense(self) -> bool:
        return self.get_format().is_dense()

    def get_level_size_cpp(self, level: int) -> str:
        return f"(int) ({self.name}._shape[{level}])"

    def __getitem__(self, item) -> TensorAccess:
        return TensorAccess(self, item)

    def __setitem__(self, key, value) -> None:
        """Compatibility-only assignment DSL.

        Finalized compiler paths construct :class:`TensorAssign` directly. This
        mutating shim remains temporarily for existing internal/test callers and
        is stripped by ``normalize_cin``.
        """
        self._assignment = TensorAssign(TensorAccess(self, key), value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TensorVar) and self.symbol_id == other.symbol_id

    def __hash__(self) -> int:
        return hash(self.symbol_id)

    def __str__(self):
        return f"{self.name}:{self.format}"
        # return f'TensorVar("{self.name}", fmt={self.format})'
        # return f"TensorVar(name={self.name}, shape={self.shape}, format={self.format})"

    def __repr__(self):
        return f"tensor_{self.name}:{self.format}"

    def accept(self, visitor: CINVisitor) -> None:
        return


class Workspace(TensorVar):
    """A temporary tensor that a ``Where`` producer fills and its consumer reads.

    ``dtype`` is required: it is the element type the workspace is emitted
    with, and a default would silently narrow every workspace whose program
    computes in another type. A consumer that assigns the workspace into a
    tensor of a different type fails the structural CIN preflight with
    ``workspace_type_mismatch``.
    """

    dim: int
    workspace_accesses: List[WorkspaceAccess]

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        dim: int = 1,
        dtype: torch.dtype,
        dense: bool = False,
        tile_size_var: Optional[TileSizeVar] = None,
        mode_order: Optional[List[int]] = None,
    ):
        if type(dtype) is not torch.dtype:
            raise ScorchTypeError(
                f"Workspace dtype must be a torch.dtype, got {type(dtype).__name__}",
                code="internal_argument_type_invalid",
            )
        # dim and dense must be set before super().__init__() because
        # TensorVar derives default mode_order from format, which for
        # Workspace depends on these attributes.
        self.dim = dim
        self.dense = dense

        super().__init__()

        self._name = name
        self.dtype = dtype
        self._tile_size_var = tile_size_var
        self.workspace_accesses = []
        self.mode_order = list(mode_order) if mode_order is not None else None

        if not self.mode_order:
            self.mode_order = [i for i in range(self.dim)]

    @property
    def is_tiled(self) -> bool:
        return self._tile_size_var is not None

    @property
    def tile_size_var(self) -> TileSizeVar:
        assert self._tile_size_var is not None, "Workspace is not tiled"
        return self._tile_size_var

    @tile_size_var.setter
    def tile_size_var(self, tile_size_var: TileSizeVar) -> None:
        self._tile_size_var = tile_size_var

    @property
    def size_llir_var(self) -> llir.Var:
        if not (len(self.workspace_accesses) > 0):
            raise ScorchAssertionError(
                "No workspace accesses", code="cin_node_state_missing"
            )
        wksp_accesses = [
            wa for wa in self.workspace_accesses if wa.indices and len(wa.indices) == 1
        ]
        wksp_access = wksp_accesses[0]
        index_var = wksp_access.indices[0]
        return index_var.size_llir_var

    @property
    def format(self) -> TensorFormat:
        if self.dense:
            return parse_format(["d"] * self.dim)
        return parse_format(["o"] * self.dim)

    @format.setter
    def format(self, value: Optional[TensorFormat]) -> None:
        # Workspace layout is derived from ``dense`` and ``dim``. Keep the
        # inherited writeable property contract for legacy callers without
        # making that derived layout authoritative instance state.
        self._format = value

    def add_workspace_access(self, workspace_access: WorkspaceAccess) -> None:
        if workspace_access not in self.workspace_accesses:
            self.workspace_accesses.append(workspace_access)

    def is_dense(self) -> bool:
        return self.dense

    def __str__(self):
        return f"{self.name}:{self.format}(dim={self.dim})"

    def __repr__(self):
        return str(self)

    def __getitem__(self, item) -> WorkspaceAccess:
        return WorkspaceAccess(self, item)

    # Default workspace access for a 0-dimensional/scalar workspace
    def get_default_access(self) -> WorkspaceAccess:
        return WorkspaceAccess(self)


class TensorAccess(IndexExpr):
    """
    A tensor access in the taco IR.
    e.g. A[i, j]
    Access expressions are returned when calling the overloaded
    __getitem__ method on a Tensor.
    Access expressions can be assigned an expression using the overloaded
    __setitem__ method, which happens when they are on the left hand side
    of an assignment.
    """

    def __init__(
        self,
        tensor: TensorVar,
        indices: Optional[Union[IndexVar, Sequence[IndexVar]]],
    ):
        super(TensorAccess, self).__init__()

        self.access_id: AccessId = new_access_id()
        self.tensor = tensor
        self.tensor_id = tensor.symbol_id
        if isinstance(indices, IndexVar):
            indices = [indices]
        self.indices = list(indices) if indices is not None else []
        self.index_ids = tuple(index_var.index_id for index_var in self.indices)

    def update_indices(self, indices: Sequence[IndexVar]) -> None:
        """Update legacy working-copy indices and their stable references."""

        self.indices = list(indices)
        self.index_ids = tuple(index_var.index_id for index_var in self.indices)

    def is_dense(self) -> bool:
        return self.tensor.is_dense()

    def is_workspace(self) -> bool:
        return isinstance(self.tensor, Workspace)

    def get_tensor(self) -> TensorVar:
        return self.tensor

    def get_index_vars(self) -> List[IndexVar]:
        return self.indices

    def get_sorted_index_vars(self) -> List[IndexVar]:
        indices = self.get_index_vars()
        return [indices[i] for i in self.tensor.mode_order]

    def has_index_var(self, index_var: IndexVar) -> bool:
        return self.indices and index_var in self.indices

    def get_parent_index_var(self, index_var: IndexVar) -> Optional[IndexVar]:
        sorted_index_vars = self.get_sorted_index_vars()
        mode = sorted_index_vars.index(index_var)
        return None if mode == 0 else sorted_index_vars[mode - 1]

    def level_of_index_var(self, index: IndexVar) -> int:
        sorted_index_vars = self.get_sorted_index_vars()
        return sorted_index_vars.index(index)

    def level_type_of_index_var(self, index: IndexVar) -> LevelType:
        return self.tensor.get_level_types()[self.level_of_index_var(index)]

    def parent_level_type_of_index_var(self, index: IndexVar) -> Optional[LevelType]:
        parent_index = self.get_parent_index_var(index)
        if parent_index is None:
            return None
        return self.level_type_of_index_var(parent_index)

    def child_level_type_of_index_var(self, index: IndexVar) -> Optional[LevelType]:
        index_level = self.level_of_index_var(index)
        if index_level == self.tensor.levels - 1:
            return None
        return self.tensor.get_level_types()[index_level + 1]

    def level_types(self) -> List[LevelType]:
        return self.tensor.get_level_types()

    @property
    def num_levels(self) -> int:
        return len(self.indices)

    def get_level_iterator_resolve_stmts(
        self,
        level: Optional[int] = None,
        index_var: Optional[IndexVar] = None,
    ) -> List[llir.Stmt]:
        if not (level is not None or index_var is not None):
            raise ScorchAssertionError(
                "Either level or index_var must be specified",
                code="cin_node_state_missing",
            )
        if index_var:
            level = self.level_of_index_var(index_var)
        elif level is not None:
            # ``level`` is a physical storage level.  Access indices are kept
            # in logical mode order, so a permuted dense result must select
            # the coordinate stored at this level before constructing its
            # flattened position.  Identity layouts retain the historical
            # spelling exactly.
            index_var = self.get_sorted_index_vars()[level]

        level_type = self.level_type_of_index_var(index_var)
        tensor_name = self.tensor.name

        if level_type == LevelType.DENSE:
            if level > 0:
                parent_level = level - 1
                coord_var_llir = llir.Var(
                    name=f"p{tensor_name}{level}",
                    type=llir.DataType.INT64,
                )
                return [
                    llir.VarInit(
                        var=coord_var_llir,
                        value=llir.Add(
                            left=llir.Mul(
                                left=llir.Var(
                                    name=f"p{tensor_name}{parent_level}",
                                    type=llir.DataType.INT64,
                                ),
                                right=llir.Var(
                                    name=f"{tensor_name}{level}_size",
                                    type=llir.DataType.INT64,
                                ),
                            ),
                            right=llir.Var(
                                name=index_var.name, type=llir.DataType.INT64
                            ),
                        ),
                    )
                ]

    def __getitem__(self, index) -> TensorAccess:
        return TensorAccess(self.tensor, self.indices + [index])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TensorAccess) and self.access_id == other.access_id

    def __hash__(self) -> int:
        return hash(self.access_id)

    def __str__(self):
        return (
            f"{self.tensor}[{', '.join([str(i) for i in self.tensor.mode_order])}]"
            f"[{', '.join([str(i) for i in self.indices])}]"
        )

    def __repr__(self):
        return str(self)

    def accept(self, visitor: CINVisitor) -> None:
        visitor.visit(self.tensor)
        for index in self.indices:
            visitor.visit(index)


class WorkspaceAccess(TensorAccess):
    def __init__(
        self,
        wksp: Workspace,
        indices: Optional[Union[IndexVar, Sequence[IndexVar]]] = None,
    ):
        super().__init__(wksp, indices)
        self.wksp: Workspace = wksp

    def update_indices(self, indices: Union[IndexVar, Sequence[IndexVar]]) -> None:
        normalized = [indices] if isinstance(indices, IndexVar) else list(indices)
        super().update_indices(normalized)

    def is_dense(self) -> bool:
        return self.wksp.is_dense()

    def accept(self, visitor: CINVisitor) -> None:
        visitor.visit(self.tensor)

    def __str__(self):
        return f"{self.tensor}{self.tensor.mode_order}[{self.indices}]"
        # return f"TensorAccess(tensor={self.tensor}, indices={self.indices})"


class Operation(Enum):
    """
    All operations supported by taco.
    e.g. +, -, *, /
    """

    ADD = "+"
    SUB = "-"
    MUL = "*"
    DIV = "/"

    def __str__(self):
        return self.value

    def __repr__(self):
        return str(self)


@dataclass(frozen=True)
class OpExpr(IndexExpr):
    """
    An operation in the taco IR.
    e.g. A[i, j] = B[i, j] + C[i, j]
    We may have UnaryOp, BinaryOp, TernaryOperation, etc.
    """

    op: Operation
    node_id: NodeId = field(
        default_factory=new_node_id, init=False, compare=False, repr=False
    )
    inserted_workspace: bool = field(
        default=False, init=False, compare=False, repr=False
    )
    no_tile_list: List[IndexVar] = field(
        default_factory=list, init=False, compare=False, repr=False
    )


@dataclass(frozen=True)
class UnaryOp(OpExpr):
    """
    A unary expression in the taco IR.
    """

    expr: IndexExpr

    def __str__(self):
        return f"{self.op}({self.expr})"

    def __repr__(self):
        return str(self)

    def accept(self, visitor: "CINVisitor") -> None:
        """Descend for visitors that do not specialize unary expressions."""

        visitor.visit(self.expr)


@dataclass(frozen=True)
class BinaryOp(OpExpr):
    """
    A binary expression in the taco IR.
    """

    op: Operation
    left: IndexExpr
    right: IndexExpr

    def __str__(self):
        return f"({self.left} {self.op} {self.right})"

    def __repr__(self):
        return str(self)

    def accept(self, visitor: "CINVisitor") -> None:
        visitor.visit(self.left)
        visitor.visit(self.right)


def coordinate_result_driver(
    result_access: TensorAccess, rhs: IndexExpr
) -> Optional[TensorAccess]:
    """The input whose stored entries are the entries of an all-coordinate result.

    A reduction into an all-coordinate result can be lowered with one scalar
    accumulator per result entry, the entry appended when its reduction ends,
    only if the loops over the result's indices visit every result coordinate
    exactly once and the number of visits is known before they run.  Both hold
    when one input has exactly the result's indices and no other input is
    stored sparsely along any of them: the loops over the result's indices then
    walk that input's stored entries, one result entry each, and every other
    input is read by position.  SDDMM is the case in point --
    ``S[i,j] * Q[i,k] * K[j,k]`` into ``D[i,j]`` with dense ``Q`` and ``K``.
    That input's access is returned.

    ``None`` when no input qualifies.  Having the result's indices is not
    enough: in ``x[a] * B[a,b]`` into ``C[a]`` the vector ``x`` has them, but
    the loop over ``a`` walks the stored entries of ``B``, which name each
    ``a`` once per stored ``b``.  ``None`` also for a right-hand side that is
    not a product of tensor accesses: a sum visits the union of its operands'
    entries, not one operand's.
    """

    accesses: List[TensorAccess] = []

    def collect(expr: object) -> bool:
        if isinstance(expr, TensorAccess):
            accesses.append(expr)
            return True
        if isinstance(expr, BinaryOp) and expr.op is Operation.MUL:
            return collect(expr.left) and collect(expr.right)
        return False

    if not collect(rhs) or any(access.is_workspace() for access in accesses):
        return None
    result_names = {index_var.name for index_var in result_access.get_index_vars()}
    for candidate in accesses:
        names = {index_var.name for index_var in candidate.get_index_vars()}
        if names != result_names:
            continue
        if all(
            other.level_type_of_index_var(index_var) == LevelType.DENSE
            for other in accesses
            if other is not candidate
            for index_var in other.get_index_vars()
            if index_var.name in result_names
        ):
            return candidate
    return None


class TensorAssign(IndexStmt):
    """
    TensorAssign :=
        | TensorAccess = IndexExpr
        | TensorAccess `op`= IndexExpr
    Can specify an optional operation `op` that turns the assignment
    into an update / compound assignment, e.g. A[i, j] += B[i, j]
    """

    lhs: TensorAccess
    rhs: IndexExpr
    op: Optional[Operation]

    def __init__(
        self,
        lhs: TensorAccess,
        rhs: IndexExpr,
        op: Optional[Operation] = None,
    ):
        super(TensorAssign, self).__init__(lhs, rhs)
        self.op = op

    def get_lhs(self) -> TensorAccess:
        return self.lhs

    def get_lhs_tensor(self) -> TensorVar:
        return self.lhs.get_tensor()

    def get_rhs(self) -> IndexExpr:
        return self.rhs

    def __str__(self):
        return f"{self.lhs} {self.op or ''}= {self.rhs}"
        # return f"TensorAssign(lhs={self.lhs}, rhs={self.rhs})"

    def __repr__(self):
        return f"{self.lhs} {self.op or ''}= {self.rhs}"

    def accept(self, visitor: "CINVisitor") -> None:
        visitor.visit(self.lhs)
        visitor.visit(self.rhs)


class ForAll(IndexStmt):
    """
    A forall statement binds an index variable to a set of index values
    (its range) and executes a statement for each index value in the range.

    The range can be inferred from the tensor modes indexed by the index
    variable, and therefore can be omitted.

    A forall statement does not define an execution order.

    ForAll := ForAll_{IndexVar} IndexStmt

    e.g. forall_(i) A[i] = B[i] * C[i]
    """

    def __init__(
        self,
        index_var: IndexVar,
        stmt: IndexStmt,
        parallel: Optional[bool] = None,
    ):
        super(ForAll, self).__init__(None, None)
        self.index_var = index_var
        self.stmt = stmt
        # None preserves automatic outer-loop parallelization. Explicit
        # schedules can select a particular (including nested) loop with True.
        self.parallel = parallel

    def get_index_var(self) -> IndexVar:
        return self.index_var

    def __str__(self):
        return f"∀{{{self.index_var}}} ({self.stmt})"

    def __repr__(self):
        return f"ForAll_{{{self.index_var}}} ({self.stmt})"

    def accept(self, visitor: "CINVisitor") -> None:
        visitor.visit(self.index_var)
        visitor.visit(self.stmt)


@dataclass(frozen=False)
class Where(IndexStmt):
    """
    A where statement involves a producer statement and a consumer statement.
    The producer statement binds a tensor variable in the environment of the
    consumer statement.
    """

    producer: IndexStmt
    consumer: IndexStmt

    def __post_init__(self):
        IndexStmt.__init__(self, None, None)

    def __str__(self):
        return f"Where(\n\tproducer={self.producer}, \n\tconsumer={self.consumer}\n)"

    def __repr__(self):
        return str(self)

    def accept(self, visitor: CINVisitor) -> None:
        visitor.visit(self.consumer)
        visitor.visit(self.producer)

    def get_workspaces(self) -> List[Workspace]:
        class WorkspaceGetter(CINVisitorAccept):
            def __init__(self) -> None:
                self.workspaces: List[Workspace] = []

            def visit_Workspace(self, node: Workspace) -> None:
                self.workspaces.append(node)

            def visit_Where(self, node: Where) -> None:
                self.visit(node.producer)

            def visit_ForAll(self, node: ForAll) -> None:
                self.visit(node.stmt)

        visitor = WorkspaceGetter()
        visitor.visit(self)
        return visitor.workspaces


def copy_statement(stmt: IndexStmt) -> IndexStmt:
    """Copy a statement's syntax and share its index variables and tensors.

    Every statement and expression node of the copy is a new object with a
    fresh ``node_id``.  The ``IndexVar``, ``TensorVar``, ``Workspace`` and
    ``TileSizeVar`` objects are the source's own, so a copy placed beside its
    source names each index variable and tensor through one object, as
    hand-built CIN does.  ``copy.deepcopy`` of a subtree instead duplicates
    those objects and keeps every ``node_id``, which the structure check
    refuses once the copy and its source share a tree.

    An access keeps its ``access_id``: the copy stands in for its source, and
    the legacy lowering orders an index variable's accesses by that id.  So
    each access may stay in the source or in the copy, not in both; the
    structure check refuses a tree that keeps both.  Statement parent links
    are left unset, as ``_materialize_legacy_backreferences`` rebuilds them.
    """

    def keep_flags(source: CIN, clone: CIN) -> None:
        # Set only what differs from a new node's defaults, so a frozen
        # operation keeps reading its class default for the workspace flag.
        if source.inserted_workspace:
            object.__setattr__(clone, "inserted_workspace", True)
        if source.no_tile_list:
            object.__setattr__(clone, "no_tile_list", list(source.no_tile_list))

    def copy_access(access: TensorAccess) -> TensorAccess:
        clone: TensorAccess
        if type(access) is WorkspaceAccess:
            clone = WorkspaceAccess(access.wksp, access.indices)
        elif type(access) is TensorAccess:
            clone = TensorAccess(access.tensor, access.indices)
        else:
            raise ScorchTypeError(
                f"cannot copy an access of type {type(access).__name__}",
                code="internal_argument_type_invalid",
            )
        clone.access_id = access.access_id
        keep_flags(access, clone)
        return clone

    def copy_expr(expr: IndexExpr) -> IndexExpr:
        clone: IndexExpr
        if isinstance(expr, TensorAccess):
            return copy_access(expr)
        if type(expr) is BinaryOp:
            clone = BinaryOp(expr.op, copy_expr(expr.left), copy_expr(expr.right))
        elif type(expr) is UnaryOp:
            clone = UnaryOp(expr.op, copy_expr(expr.expr))
        else:
            raise ScorchTypeError(
                f"cannot copy an expression of type {type(expr).__name__}",
                code="internal_argument_type_invalid",
            )
        keep_flags(expr, clone)
        return clone

    def copy_stmt(node: IndexStmt) -> IndexStmt:
        clone: IndexStmt
        if type(node) is ForAll:
            clone = ForAll(node.index_var, copy_stmt(node.stmt), parallel=node.parallel)
        elif type(node) is Where:
            clone = Where(
                producer=copy_stmt(node.producer), consumer=copy_stmt(node.consumer)
            )
        elif type(node) is TensorAssign:
            clone = TensorAssign(copy_access(node.lhs), copy_expr(node.rhs), node.op)
        else:
            raise ScorchTypeError(
                f"cannot copy a statement of type {type(node).__name__}",
                code="internal_argument_type_invalid",
            )
        keep_flags(node, clone)
        return clone

    return copy_stmt(stmt)


class CINVisitor:
    def visit(self, node: CIN) -> None:
        method_name = "visit_" + node.__class__.__name__
        visitor: Callable[[CIN], None] = getattr(self, method_name, self.generic_visit)
        visitor(node)

    def generic_visit(self, node: CIN) -> None:
        raise ScorchError(
            f"No visit_{node.__class__.__name__} method",
            code="cin_visitor_method_missing",
        )


class CINVisitorAccept(CINVisitor):
    # A CIN visitor that make non-implemented nodes call their accept method
    # with the visitor as an argument.
    def generic_visit(self, node: CIN) -> None:
        node.accept(self)


class CINIndexVariablesGetter(CINVisitorAccept):
    # free variables are index variables of the result tensor
    free_vars: List[IndexVar]
    # input variables are index variables of the input tensors
    input_vars: List[IndexVar]

    def __init__(self, stmt: Optional[IndexStmt] = None):
        self.free_vars = []
        self.input_vars = []
        if stmt is not None:
            self.visit(stmt)

    def visit_TensorAssign(self, node: TensorAssign) -> None:
        lhs_index_vars = node.get_lhs().get_index_vars()
        if lhs_index_vars:
            for var in node.get_lhs().get_index_vars():
                self.free_vars.append(var)
        self.visit(node.get_rhs())

    def visit_ForAll(self, node: ForAll) -> None:
        ivar = node.get_index_var()
        if ivar not in self.input_vars:
            self.input_vars.append(ivar)
        self.visit(node.stmt)

    def visit_BinaryOp(self, node: BinaryOp) -> None:
        self.visit(node.left)
        self.visit(node.right)

    def visit_TensorAccess(self, node: TensorAccess) -> None:
        for var in node.get_index_vars():
            if var not in self.input_vars:
                self.input_vars.append(var)

    def get_reduction_vars(self) -> List[IndexVar]:
        return [var for var in self.input_vars if var not in self.free_vars]

    def get_free_vars(self) -> List[IndexVar]:
        return self.free_vars


@dataclass
class PostOp:
    """A single post-operation to fuse after a contraction."""

    kind: str  # "add", "mul", "relu", "gelu", "tanh", "sigmoid"
    tensor_name: Optional[str] = None  # for "add"/"mul": name of extra tensor arg


@dataclass
class PostOps:
    """Sequence of post-operations with metadata about extra tensor arguments."""

    ops: List[PostOp]
    extra_tensors: List[str]  # tensor names needing extra kernel args

    def __str__(self) -> str:
        return ",".join(
            f"{op.kind}({op.tensor_name})" if op.tensor_name else op.kind
            for op in self.ops
        )

    def __hash__(self) -> int:
        return hash(str(self))

    def __eq__(self, other) -> bool:
        if not isinstance(other, PostOps):
            return False
        return str(self) == str(other)


class LoopOrderGetter(CINVisitor):
    index_vars_ordered: List[IndexVar]
    free_vars: List[IndexVar]

    def __init__(self, stmt: Optional[CIN] = None):
        self.index_vars_ordered = []
        self.free_vars = []
        if stmt is not None:
            self.visit(stmt)

    def visit_TensorAssign(self, node: TensorAssign) -> None:
        for var in node.get_lhs().get_index_vars():
            self.free_vars.append(var)

    def visit_ForAll(self, node: ForAll) -> None:
        self.index_vars_ordered.append(node.index_var)
        self.visit(node.stmt)


def all_free_var_loops_before_reduction_loops(stmt: IndexStmt) -> bool:
    """
    Free variables are index variables that index into the result tensor.

    This function returns true if all ForAll loops over free variables come
    before the reduction loops.
    """
    loop_order_getter = LoopOrderGetter(stmt)
    index_vars_ordered = loop_order_getter.index_vars_ordered
    free_vars = loop_order_getter.free_vars
    free_var_loops = [var for var in index_vars_ordered if var in free_vars]
    return free_var_loops == index_vars_ordered[: len(free_var_loops)]


def _is_exact_index_stmt(value: object) -> bool:
    """Recognize the closed CIN statement family without invoking descriptors."""

    value_type = type(value)
    return value_type is ForAll or value_type is Where or value_type is TensorAssign


def _is_index_stmt_instance(value: object) -> bool:
    """Check the CIN statement ancestry without reading ``value.__class__``."""

    value_type = type(value)
    value_mro = type.__getattribute__(value_type, "__mro__")
    return any(base is IndexStmt for base in value_mro)


def _is_index_expr_instance(value: object) -> bool:
    """Check the CIN expression ancestry without reading ``value.__class__``."""

    value_type = type(value)
    value_mro = type.__getattribute__(value_type, "__mro__")
    return any(base is IndexExpr for base in value_mro)
