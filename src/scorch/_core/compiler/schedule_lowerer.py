"""Post-CIN lowering for schedule operations that need concrete iterators.

Affine strip-mining is represented directly in CIN. Sparse coordinate panels are
different: their inner bounds depend on both the containing sparse row and the
outer coordinate panel. This pass lowers that explicit schedule after the CSR
position/coordinate iterators exist in LLIR.
"""

from typing import Dict, List, Optional, Sequence, Tuple, cast

from . import llir
from .identity import IndexId, SymbolId
from .llir_traversal import (
    LLIRRewriter,
    LLIRStatementSequence,
    LLIRStatementValue,
    LLIRTraversalContext,
    LLIRValue,
    LLIRWalker,
)
from .scheduler import Schedule, TileSpec, _RelayoutPlan, _ResultTilePlan
from .iterator import match_mode_position_bounds
from ...exceptions import (
    ScorchAssertionError,
    ScorchLookupError,
    ScorchNotImplementedError,
    ScorchTypeError,
    ScorchValueError,
)

LoopLocation = Tuple[List[llir.Stmt], int, llir.ForLoop]

_ACCESS_REWRITE_CONTEXT = LLIRTraversalContext(
    stage="schedule lowering",
    pass_name="redirect_tensor_access",
)
_PANEL_WINDOW_CONTEXT = LLIRTraversalContext(
    stage="schedule lowering",
    pass_name="window_sparse_loop",
)
_PACKED_STORAGE_CONTEXT = LLIRTraversalContext(
    stage="schedule lowering",
    pass_name="build_packed_storage",
)
_HEAP_RESULT_STORAGE_CONTEXT = LLIRTraversalContext(
    stage="schedule lowering",
    pass_name="build_heap_result_storage",
)


def _nested_bodies(stmt: llir.Stmt) -> List[List[llir.Stmt]]:
    bodies: List[List[llir.Stmt]] = []
    if isinstance(stmt, (llir.ForLoop, llir.WhileLoop, llir.ForLoopAuto)):
        bodies.append(stmt.body)
    elif isinstance(stmt, llir.IfThenElse):
        if stmt.then_body:
            bodies.append(stmt.then_body)
        if stmt.else_body:
            bodies.append(stmt.else_body)
        if stmt.then_body_list:
            bodies.extend(stmt.then_body_list)
    return bodies


def _find_tagged_loop(
    stmts: List[llir.Stmt],
    name: str,
    ancestors: Optional[List[LoopLocation]] = None,
) -> Tuple[LoopLocation, List[LoopLocation]]:
    ancestors = ancestors or []
    for index, stmt in enumerate(stmts):
        if isinstance(stmt, llir.ForLoop):
            location = (stmts, index, stmt)
            if getattr(stmt, "scorch_index_var", None) == name:
                return location, ancestors
            try:
                return _find_tagged_loop(stmt.body, name, ancestors + [location])
            except LookupError:
                pass
        else:
            for body in _nested_bodies(stmt):
                try:
                    return _find_tagged_loop(body, name, ancestors)
                except LookupError:
                    pass
    raise ScorchLookupError(
        f"No generated loop is tagged for index variable {name!r}",
        code="generated_llir_not_found",
    )


def _find_coordinate_array(stmts: List[llir.Stmt], position: str) -> llir.Var:
    for stmt in stmts:
        if type(stmt) is llir.VarInit and type(stmt.value) is llir.ArrayAccess:
            access = cast(llir.ArrayAccess, stmt.value)
            if type(access.array) is llir.Var and type(access.index) is llir.Var:
                array = cast(llir.Var, access.array)
                index = cast(llir.Var, access.index)
                if (
                    access.tensor_access is None
                    and array.type is llir.DataType.PTR_INT
                    and array.is_ptr is False
                    and array.is_restrict is False
                    and array.tensor_access is None
                    and type(array.name) is str
                    and array.name.isidentifier()
                    and array.name.endswith("_crd")
                    and index.type is llir.DataType.INT
                    and index.is_ptr is False
                    and index.is_restrict is False
                    and index.tensor_access is None
                    and type(index.name) is str
                    and index.name.isidentifier()
                    and index.name == position
                ):
                    return llir.Var(array.name, llir.DataType.PTR_INT)
        for body in _nested_bodies(stmt):
            try:
                return _find_coordinate_array(body, position)
            except LookupError:
                pass
    raise ScorchLookupError(
        f"Cannot find a coordinate array indexed by sparse position {position!r}",
        code="generated_llir_not_found",
    )


def _panel_bound_expression(
    coordinate_array: llir.Var,
    begin: llir.Expr,
    end: llir.Expr,
    value: llir.Expr,
) -> llir.Cast:
    """Build one detached typed ``lower_bound`` position expression."""

    if not (
        type(coordinate_array) is llir.Var
        and type(coordinate_array.name) is str
        and coordinate_array.name.isidentifier()
        and coordinate_array.name.endswith("_crd")
        and coordinate_array.type is llir.DataType.PTR_INT
        and coordinate_array.is_ptr is False
        and coordinate_array.is_restrict is False
        and coordinate_array.tensor_access is None
    ):
        raise ScorchTypeError(
            "panel coordinate array must be a plain PTR_INT Var",
            code="panel_bound_array_invalid",
        )

    rewriter = LLIRRewriter(_PANEL_WINDOW_CONTEXT)

    def detach(expression: llir.Expr) -> llir.Expr:
        detached = rewriter.rewrite(expression)
        if not isinstance(detached, llir.Expr):
            raise ScorchAssertionError(
                "a panel bound child must remain an expression",
                code="llir_rewrite_kind_changed",
            )
        return detached

    expression = llir.Cast(
        expr=llir.BinOp(
            op="-",
            left=llir.FunctionCall(
                name="std::lower_bound",
                args=[
                    llir.Add(detach(coordinate_array), detach(begin)),
                    llir.Add(detach(coordinate_array), detach(end)),
                    detach(value),
                ],
            ),
            right=detach(coordinate_array),
        ),
        data_type=llir.DataType.INT,
    )
    LLIRWalker(_PANEL_WINDOW_CONTEXT).walk(expression)
    return expression


def _find_end_init(
    container: List[llir.Stmt],
    loop_index: int,
    end_name: str,
) -> Tuple[int, llir.VarInit]:
    for index in range(loop_index - 1, -1, -1):
        stmt = container[index]
        if isinstance(stmt, llir.VarInit) and stmt.var.name == end_name:
            return index, stmt
    raise ScorchLookupError(
        f"Cannot find sparse iterator end declaration {end_name!r}",
        code="generated_llir_not_found",
    )


def _window_sparse_loop(
    location: LoopLocation,
    panel_var: str,
    panel_end_var: str,
) -> None:
    container, loop_index, sparse_loop = location
    if not isinstance(sparse_loop.init, llir.VarInit):
        raise ScorchNotImplementedError(
            "Panel tiling requires a canonical sparse for-loop",
            code="panel_tiling_lowering_unsupported",
        )
    if not isinstance(sparse_loop.cond, llir.BinOp):
        raise ScorchNotImplementedError(
            "Panel tiling requires a canonical sparse bound",
            code="panel_tiling_lowering_unsupported",
        )
    if not isinstance(sparse_loop.cond.right, llir.Var):
        raise ScorchNotImplementedError(
            "Panel tiling requires a named CSR row end",
            code="panel_tiling_lowering_unsupported",
        )

    position = sparse_loop.init.var.name
    end_name = sparse_loop.cond.right.name
    end_index, end_init = _find_end_init(container, loop_index, end_name)
    if not (
        type(end_init.var) is llir.Var
        and end_init.var.type is llir.DataType.INT
        and end_init.var.is_ptr is False
        and end_init.var.is_restrict is False
        and end_init.var.tensor_access is None
    ):
        raise ScorchNotImplementedError(
            "Panel tiling requires a plain INT sparse iterator end",
            code="panel_tiling_lowering_unsupported",
        )
    row_begin = match_mode_position_bounds(
        sparse_loop.init.value,
        end_init.value,
    )
    if row_begin is None:
        raise ScorchNotImplementedError(
            "Panel tiling requires matching structured CSR row bounds",
            code="panel_tiling_lowering_unsupported",
        )
    coordinate_array = _find_coordinate_array(sparse_loop.body, position)

    row_end = f"{position}_row_end"
    panel_begin = f"{position}_panel_begin"
    row_end_value = llir.Var(row_end, end_init.var.type)
    panel_begin_value = llir.Var(panel_begin, end_init.var.type)
    lower_value = _panel_bound_expression(
        coordinate_array,
        row_begin,
        row_end_value,
        llir.Var(panel_var, llir.DataType.INT64),
    )
    upper_value = _panel_bound_expression(
        coordinate_array,
        panel_begin_value,
        row_end_value,
        llir.Var(panel_end_var, llir.DataType.INT64),
    )

    replacements: List[llir.Stmt] = [
        llir.VarInit(
            var=llir.Var(row_end, end_init.var.type),
            value=end_init.value,
        ),
        llir.VarInit(
            var=llir.Var(panel_begin, end_init.var.type),
            value=lower_value,
        ),
        llir.VarInit(
            var=end_init.var,
            value=upper_value,
        ),
    ]
    container[end_index : end_index + 1] = replacements
    sparse_loop.init.value = llir.Var(panel_begin, end_init.var.type)


def _parallel_ancestor(ancestors: List[LoopLocation]) -> LoopLocation:
    for location in reversed(ancestors):
        loop = location[2]
        if loop.omp_parallel_for or getattr(loop, "_use_atomic_scheduling", False):
            return location
    raise ScorchNotImplementedError(
        "Sparse panel tiling requires a parallel row loop surrounding the "
        "compressed iterator",
        code="panel_tiling_lowering_unsupported",
    )


def _apply_panel_tile(
    function: llir.Function,
    tile: TileSpec,
    panel_bound: str,
) -> None:
    target_location, ancestors = _find_tagged_loop(function.body, tile.index_var)
    row_location = _parallel_ancestor(ancestors)
    row_loop = row_location[2]
    row_position = next(
        index for index, location in enumerate(ancestors) if location[2] is row_loop
    )

    if tile.placement.startswith("child_of:"):
        requested_parent = tile.placement.split(":", 1)[1]
        parent_position = next(
            (
                index
                for index, location in enumerate(ancestors)
                if getattr(location[2], "scorch_index_var", None) == requested_parent
            ),
            None,
        )
        if parent_position is None:
            raise ScorchValueError(
                f"Panel placement parent {requested_parent!r} is not a generated "
                "ancestor loop",
                code="panel_placement_invalid",
            )
        if parent_position >= row_position:
            raise ScorchValueError(
                "A sparse panel loop must surround the selected parallel loop; "
                f"it cannot be placed inside {requested_parent!r}",
                code="panel_placement_invalid",
            )
        insertion_location = ancestors[parent_position + 1]
    elif tile.placement == "outermost":
        insertion_location = ancestors[0]
    elif tile.placement != "outermost":
        raise ScorchNotImplementedError(
            "Sparse panel tiles support outermost or child_of:<generated-loop> "
            "placement",
            code="panel_tiling_lowering_unsupported",
        )

    panel_var = f"{tile.index_var}_out"
    panel_end = f"{panel_var}_end"
    tile_var = f"kTile_{tile.index_var}"
    _window_sparse_loop(target_location, panel_var, panel_end)

    insertion_container, insertion_index, wrapped_loop = insertion_location

    panel_loop = llir.ForLoop(
        init=llir.VarInit(
            var=llir.Var(panel_var, llir.DataType.INT64),
            value=llir.Literal(0),
        ),
        cond=llir.BinOp(
            op="<",
            left=llir.Var(panel_var, llir.DataType.INT64),
            right=llir.Var(panel_bound, llir.DataType.INT64),
        ),
        update=llir.Assign(
            var=llir.Var(panel_var, llir.DataType.INT64),
            value=llir.Var(tile_var, llir.DataType.INT64),
            op=llir.AssignOp.ADD_ASSIGN,
        ),
        body=[
            llir.VarInit(
                var=llir.Var(panel_end, llir.DataType.INT64),
                value=llir.FunctionCall(
                    name="std::min",
                    args=[
                        llir.Add(
                            llir.Var(panel_var, llir.DataType.INT64),
                            llir.Var(tile_var, llir.DataType.INT64),
                        ),
                        llir.Var(panel_bound, llir.DataType.INT64),
                    ],
                ),
            ),
            wrapped_loop,
        ],
    )
    panel_loop.scorch_index_var = panel_var
    insertion_container[insertion_index] = panel_loop

    function.body[0:0] = [
        llir.Comment(f"Initialize {tile.index_var} panel tile size"),
        llir.VarInit(
            var=llir.Var(tile_var, llir.DataType.CONSTEXPR_INT),
            value=llir.Literal(tile.width),
        ),
        llir.BlankLine(),
    ]


def _find_var_init(stmts: List[llir.Stmt], name: str) -> llir.VarInit:
    for stmt in stmts:
        if isinstance(stmt, llir.VarInit) and stmt.var.name == name:
            return stmt
        for body in _nested_bodies(stmt):
            try:
                return _find_var_init(body, name)
            except LookupError:
                pass
    raise ScorchLookupError(
        f"Cannot find generated declaration for {name!r}",
        code="generated_llir_not_found",
    )


def _declared_names(function: llir.Function) -> set[str]:
    names = {arg.name for arg in function.args if isinstance(arg, llir.Var)}

    def collect(stmts: List[llir.Stmt]) -> None:
        for stmt in stmts:
            if type(stmt) is llir.FixedStackArrayDecl:
                names.add(stmt.name)
            elif isinstance(stmt, (llir.VarInit, llir.DirectInit, llir.VarDecl)):
                names.add(stmt.var.name)
            elif isinstance(stmt, llir.ForLoop) and stmt.init is not None:
                names.add(stmt.init.var.name)
            elif isinstance(stmt, llir.ForLoopAuto):
                names.add(stmt.var.name)
            for body in _nested_bodies(stmt):
                collect(body)

    collect(function.body)
    return names


def _unique_name(base: str, used: set[str]) -> str:
    candidate = base
    suffix = 1
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _matches_tensor_access(
    expr: llir.Expr,
    tensor_id: SymbolId,
    index_ids: Tuple[IndexId, ...],
    role: llir.TensorAccessRole,
) -> bool:
    if type(expr) is llir.Var:
        metadata = expr.tensor_access
    elif type(expr) is llir.ArrayAccess:
        metadata = expr.tensor_access
    else:
        return False
    if type(metadata) is not llir.TensorAccessMetadata:
        return False
    return (
        metadata.tensor_id == tensor_id
        and metadata.index_ids == index_ids
        and metadata.role == role
    )


class _TensorAccessRewriter(LLIRRewriter):
    """Detach an expression while replacing selected logical accesses."""

    def __init__(
        self,
        tensor_id: SymbolId,
        index_ids: Tuple[IndexId, ...],
        role: llir.TensorAccessRole,
        replacement: llir.Expr,
    ) -> None:
        super().__init__(_ACCESS_REWRITE_CONTEXT)
        self.tensor_id = tensor_id
        self.index_ids = index_ids
        self.role = role
        self.replacement = replacement
        self.rewrite_count = 0

    def _rewrite_expr(self, node: llir.Expr, path: Tuple[str, ...]) -> llir.Expr:
        rewritten = super()._rewrite_expr(node, path)
        if _matches_tensor_access(
            rewritten,
            self.tensor_id,
            self.index_ids,
            self.role,
        ):
            self.rewrite_count += 1
            cloned = LLIRRewriter(self.context).rewrite(self.replacement)
            if not isinstance(cloned, llir.Expr):
                raise ScorchAssertionError(
                    "an expression replacement must remain an expression",
                    code="llir_rewrite_kind_changed",
                )
            return cloned
        return rewritten


class _TensorAccessRewritePreflight(LLIRWalker):
    """Validate a replacement everywhere it would become an lvalue."""

    def __init__(
        self,
        tensor_id: SymbolId,
        index_ids: Tuple[IndexId, ...],
        role: llir.TensorAccessRole,
        replacement: llir.Expr,
    ) -> None:
        super().__init__(_ACCESS_REWRITE_CONTEXT)
        self.tensor_id = tensor_id
        self.index_ids = index_ids
        self.role = role
        self.replacement = replacement

    def visit_assign(self, node: llir.Assign, path: Tuple[str, ...]) -> None:
        rewritten_target, _ = _rewrite_expr_access(
            node.var,
            self.tensor_id,
            self.index_ids,
            self.role,
            self.replacement,
        )
        self._walk_assignment_target(rewritten_target, path + ("var",))
        super().visit_assign(node, path)


def _rewrite_expr_access(
    expr: llir.Expr,
    tensor_id: SymbolId,
    index_ids: Tuple[IndexId, ...],
    role: llir.TensorAccessRole,
    replacement: llir.Expr,
) -> Tuple[llir.Expr, int]:
    """Redirect one CIN tensor access in a detached expression tree."""
    rewriter = _TensorAccessRewriter(
        tensor_id,
        index_ids,
        role,
        replacement,
    )
    rewritten = rewriter.rewrite(expr)
    if not isinstance(rewritten, llir.Expr):
        raise ScorchAssertionError(
            "an expression rewrite must remain an expression",
            code="llir_rewrite_kind_changed",
        )
    return rewritten, rewriter.rewrite_count


def _rewrite_stmt_access_sequence(
    stmts: LLIRStatementSequence,
    tensor_id: SymbolId,
    index_ids: Tuple[IndexId, ...],
    role: llir.TensorAccessRole,
    replacement: llir.Expr,
    *,
    _validated: bool = False,
) -> Tuple[LLIRStatementSequence, int]:
    """Rewrite matching tensor accesses without parsing rendered C++ names.

    The three call branches reconstruct their statement, so each threads
    ``result_storage``, the statement-level result-storage marker
    ``result_write_pass`` reads.  ``Assign``, ``VarInit`` and ``IfThenElse`` are
    mutated in place here and keep theirs without help.
    """
    if not _validated:
        LLIRWalker(_ACCESS_REWRITE_CONTEXT).walk(replacement)
        _TensorAccessRewritePreflight(
            tensor_id,
            index_ids,
            role,
            replacement,
        ).walk(cast(LLIRValue, stmts))
    count = 0
    rewritten_stmts: List[LLIRStatementValue] = []
    for stmt in stmts:
        rewritten_stmt = stmt
        if isinstance(stmt, llir.VarInit):
            stmt.value, rewritten = _rewrite_expr_access(
                stmt.value, tensor_id, index_ids, role, replacement
            )
            count += rewritten
        elif isinstance(stmt, llir.Assign):
            rewritten_target, lhs_count = _rewrite_expr_access(
                stmt.var, tensor_id, index_ids, role, replacement
            )
            stmt.var = cast(llir.AssignmentTarget, rewritten_target)
            stmt.value, rhs_count = _rewrite_expr_access(
                stmt.value, tensor_id, index_ids, role, replacement
            )
            count += lhs_count + rhs_count
        elif isinstance(stmt, llir.ForLoop):
            if stmt.init is not None:
                rewritten_init, init_count = _rewrite_stmt_access_sequence(
                    [stmt.init],
                    tensor_id,
                    index_ids,
                    role,
                    replacement,
                    _validated=True,
                )
                stmt.init = cast(llir.VarInit, rewritten_init[0])
                count += init_count
            stmt.cond, cond_count = _rewrite_expr_access(
                stmt.cond, tensor_id, index_ids, role, replacement
            )
            count += cond_count
            if isinstance(stmt.update, llir.Assign):
                rewritten_update, update_count = _rewrite_stmt_access_sequence(
                    [stmt.update],
                    tensor_id,
                    index_ids,
                    role,
                    replacement,
                    _validated=True,
                )
                stmt.update = cast(llir.Assign, rewritten_update[0])
                count += update_count
            rewritten_body, body_count = _rewrite_stmt_access_sequence(
                cast(LLIRStatementSequence, stmt.body),
                tensor_id,
                index_ids,
                role,
                replacement,
                _validated=True,
            )
            stmt.body = cast(List[llir.Stmt], rewritten_body)
            count += body_count
        elif isinstance(stmt, llir.WhileLoop):
            stmt.cond, cond_count = _rewrite_expr_access(
                stmt.cond, tensor_id, index_ids, role, replacement
            )
            count += cond_count
            rewritten_body, body_count = _rewrite_stmt_access_sequence(
                cast(LLIRStatementSequence, stmt.body),
                tensor_id,
                index_ids,
                role,
                replacement,
                _validated=True,
            )
            stmt.body = cast(List[llir.Stmt], rewritten_body)
            count += body_count
        elif isinstance(stmt, llir.IfThenElse):
            if stmt.cond is not None:
                stmt.cond, cond_count = _rewrite_expr_access(
                    stmt.cond, tensor_id, index_ids, role, replacement
                )
                count += cond_count
            if stmt.cond_list:
                rewritten_conditions = []
                for condition in stmt.cond_list:
                    condition, cond_count = _rewrite_expr_access(
                        condition, tensor_id, index_ids, role, replacement
                    )
                    rewritten_conditions.append(condition)
                    count += cond_count
                stmt.cond_list = rewritten_conditions
            if stmt.then_body is not None:
                rewritten_body, body_count = _rewrite_stmt_access_sequence(
                    cast(LLIRStatementSequence, stmt.then_body),
                    tensor_id,
                    index_ids,
                    role,
                    replacement,
                    _validated=True,
                )
                stmt.then_body = cast(List[llir.Stmt], rewritten_body)
                count += body_count
            if stmt.else_body is not None:
                rewritten_body, body_count = _rewrite_stmt_access_sequence(
                    cast(LLIRStatementSequence, stmt.else_body),
                    tensor_id,
                    index_ids,
                    role,
                    replacement,
                    _validated=True,
                )
                stmt.else_body = cast(List[llir.Stmt], rewritten_body)
                count += body_count
            if stmt.then_body_list is not None:
                rewritten_branches: List[LLIRStatementSequence] = []
                for branch in stmt.then_body_list:
                    rewritten_branch, branch_count = _rewrite_stmt_access_sequence(
                        cast(LLIRStatementSequence, branch),
                        tensor_id,
                        index_ids,
                        role,
                        replacement,
                        _validated=True,
                    )
                    rewritten_branches.append(rewritten_branch)
                    count += branch_count
                stmt.then_body_list = cast(
                    List[List[llir.Stmt]],
                    (
                        tuple(rewritten_branches)
                        if type(stmt.then_body_list) is tuple
                        else rewritten_branches
                    ),
                )
        elif isinstance(stmt, llir.FunctionCallStmt):
            rewritten_args = []
            for arg in stmt.args:
                arg, arg_count = _rewrite_expr_access(
                    arg, tensor_id, index_ids, role, replacement
                )
                rewritten_args.append(arg)
                count += arg_count
            rewritten_stmt = llir.FunctionCallStmt(
                name=stmt.name,
                template_args=stmt.template_args,
                args=rewritten_args,
                result_storage=stmt.result_storage,
                local_callable=stmt.local_callable,
            )
        elif isinstance(stmt, llir.MemberCallStmt):
            rewritten_base, base_count = _rewrite_expr_access(
                stmt.base,
                tensor_id,
                index_ids,
                role,
                replacement,
            )
            count += base_count
            rewritten_args = []
            for arg in stmt.args:
                arg, arg_count = _rewrite_expr_access(
                    arg, tensor_id, index_ids, role, replacement
                )
                rewritten_args.append(arg)
                count += arg_count
            rewritten_stmt = llir.MemberCallStmt(
                base=rewritten_base,
                member=stmt.member,
                template_args=stmt.template_args,
                args=rewritten_args,
                result_storage=stmt.result_storage,
            )
        elif isinstance(stmt, llir.GuardedCallStmt):
            rewritten_cond, cond_count = _rewrite_expr_access(
                stmt.cond, tensor_id, index_ids, role, replacement
            )
            count += cond_count
            rewritten_args = []
            for arg in stmt.call.args:
                arg, arg_count = _rewrite_expr_access(
                    arg, tensor_id, index_ids, role, replacement
                )
                rewritten_args.append(arg)
                count += arg_count
            rewritten_stmt = llir.GuardedCallStmt(
                cond=rewritten_cond,
                call=llir.FunctionCallStmt(
                    name=stmt.call.name,
                    template_args=stmt.call.template_args,
                    args=rewritten_args,
                    result_storage=stmt.call.result_storage,
                    local_callable=stmt.call.local_callable,
                ),
            )
        rewritten_stmts.append(rewritten_stmt)
    rewritten_sequence: LLIRStatementSequence = (
        tuple(rewritten_stmts) if type(stmts) is tuple else rewritten_stmts
    )
    if not _validated:
        LLIRWalker(_ACCESS_REWRITE_CONTEXT).walk(cast(LLIRValue, rewritten_sequence))
    return rewritten_sequence, count


def _rewrite_stmt_accesses(
    stmts: List[llir.Stmt],
    tensor_id: SymbolId,
    index_ids: Tuple[IndexId, ...],
    role: llir.TensorAccessRole,
    replacement: llir.Expr,
    *,
    _validated: bool = False,
) -> int:
    """Rewrite a mutable statement list and retain the legacy count result."""
    rewritten, count = _rewrite_stmt_access_sequence(
        cast(LLIRStatementSequence, stmts),
        tensor_id,
        index_ids,
        role,
        replacement,
        _validated=_validated,
    )
    stmts[:] = cast(List[llir.Stmt], rewritten)
    return count


def _contains_tensor_access(
    stmts: Sequence[llir.Stmt],
    tensor_id: SymbolId,
    index_ids: Tuple[IndexId, ...],
    role: llir.TensorAccessRole,
) -> bool:
    """Whether structured LLIR still contains a selected logical access."""

    class _TensorAccessMatchWalker(LLIRWalker):
        def __init__(self) -> None:
            super().__init__(_ACCESS_REWRITE_CONTEXT)
            self.found = False

        def enter_node(self, node: llir.Node, path: Tuple[str, ...]) -> None:
            if isinstance(node, llir.Expr) and _matches_tensor_access(
                node,
                tensor_id,
                index_ids,
                role,
            ):
                self.found = True

    walker = _TensorAccessMatchWalker()
    walker.walk(cast(LLIRValue, stmts))
    return walker.found


def _is_plain_prefetch_reference(
    value: object, expected_name: str | None = None
) -> bool:
    """Whether ``value`` is one exact metadata-free P1 reference."""

    if type(value) is not llir.Var:
        return False
    fields = vars(value)
    name = fields.get("name")
    return bool(
        type(name) is str
        and (expected_name is None or name == expected_name)
        and fields.get("type") is llir.DataType.NO_TYPE
        and fields.get("is_ptr") is False
        and fields.get("is_restrict") is False
        and fields.get("tensor_access", False) is None
    )


def _is_prefetch_int_literal(value: object, expected: int) -> bool:
    if type(value) is not llir.Literal:
        return False
    fields = vars(value)
    return bool(
        type(fields.get("value")) is int
        and fields["value"] == expected
        and fields.get("data_type") is llir.DataType.INT
    )


def _prefetch_next_position(value: object) -> str | None:
    if type(value) is not llir.Add or value.op != "+":
        return None
    if not _is_plain_prefetch_reference(value.left):
        return None
    if not _is_prefetch_int_literal(value.right, 1):
        return None
    return cast(llir.Var, value.left).name


def _is_operand_prefetch_guard(
    stmt: llir.Stmt,
    operand_value_array: str,
    *,
    iterator: str | None = None,
    end: str | None = None,
    coordinate_array: str | None = None,
) -> bool:
    """Exactly recognize one typed P1 guard addressing one operand value array.

    Recognition is structural, not textual: the statement must be the exact
    guarded ``__builtin_prefetch`` call whose first argument borrows the
    selected operand value array.  Raw statements that merely spell similar
    text are decoys and stay untouched.
    """

    if type(stmt) is not llir.GuardedCallStmt:
        return False
    try:
        llir._validate_guarded_call_fields(stmt)
    except TypeError:
        return False

    condition = stmt.cond
    if type(condition) is not llir.BinOp or condition.op != "<":
        return False
    matched_iterator = _prefetch_next_position(condition.left)
    if matched_iterator is None or not _is_plain_prefetch_reference(
        condition.right, end
    ):
        return False
    if iterator is not None and matched_iterator != iterator:
        return False

    call = stmt.call
    if (
        type(call) is not llir.FunctionCallStmt
        or type(call.name) is not str
        or call.name != "__builtin_prefetch"
        or call.template_args
    ):
        return False
    if type(call.args) is not tuple or len(call.args) != 3:
        return False
    if not _is_prefetch_int_literal(call.args[1], 0) or not _is_prefetch_int_literal(
        call.args[2], 1
    ):
        return False
    address = call.args[0]
    if type(address) is not llir.AddressOf:
        return False
    operand = address.operand
    if type(operand) is not llir.ArrayAccess or operand.tensor_access is not None:
        return False
    if not _is_plain_prefetch_reference(operand.array, operand_value_array):
        return False
    product = operand.index
    if type(product) is not llir.Mul or product.op != "*":
        return False
    coordinate = product.left
    if type(coordinate) is not llir.ArrayAccess or coordinate.tensor_access is not None:
        return False
    if not _is_plain_prefetch_reference(coordinate.array, coordinate_array):
        return False
    if _prefetch_next_position(coordinate.index) != matched_iterator:
        return False
    return _is_plain_prefetch_reference(product.right)


def _redirect_sparse_prefetch(
    sparse_loop: llir.ForLoop,
    operand_value_array: str,
    packed_name: str,
    panel_var: str,
    panel_end: str,
    panel_tile_var: str,
    stage_row_origin: Optional[str],
    coordinate_array_name: Optional[str] = None,
) -> int:
    """Replace the operand prefetch guard with its packed-storage twin.

    The legacy caller leaves ``coordinate_array_name`` unset and the
    coordinate array is discovered by the compatibility name scan; the
    typed LoopIR completion passes its own emission-record spelling so no
    name discovery runs on that path.  The number of removed canonical
    guards is returned so typed callers can enforce exact cardinality;
    the compatibility caller deliberately preserves its historical
    best-effort behavior by ignoring the result.
    """

    if not isinstance(sparse_loop.init, llir.VarInit):
        raise ScorchNotImplementedError(
            "Packed relayout requires a canonical compressed iterator",
            code="relayout_lowering_unsupported",
        )
    if not isinstance(sparse_loop.cond, llir.BinOp) or not isinstance(
        sparse_loop.cond.right, llir.Var
    ):
        raise ScorchNotImplementedError(
            "Packed relayout requires a named compressed iterator end",
            code="relayout_lowering_unsupported",
        )
    position = sparse_loop.init.var.name
    coordinate_name = (
        coordinate_array_name
        if coordinate_array_name is not None
        else _find_coordinate_array(sparse_loop.body, position).name
    )
    end_name = sparse_loop.cond.right.name
    removed = 0
    retained: List[llir.Stmt] = []
    for stmt in sparse_loop.body:
        if _is_operand_prefetch_guard(
            stmt,
            operand_value_array,
            iterator=position,
            end=end_name,
            coordinate_array=coordinate_name,
        ):
            removed += 1
            continue
        retained.append(stmt)
    if not removed:
        return 0

    staged_names = [
        position,
        end_name,
        coordinate_name,
        packed_name,
        panel_var,
        panel_end,
    ]
    staged_names.append(panel_tile_var)
    if stage_row_origin is not None:
        staged_names.append(stage_row_origin)
    if any(type(name) is not str or not name.isidentifier() for name in staged_names):
        raise ScorchNotImplementedError(
            "Packed relayout requires identifier spellings for the staged "
            "prefetch guard",
            code="relayout_lowering_unsupported",
        )

    def _reference(name: str) -> llir.Var:
        return llir.Var(name=name, type=llir.DataType.NO_TYPE)

    def _next_coordinate() -> llir.ArrayAccess:
        return llir.ArrayAccess(
            array=_reference(coordinate_name),
            index=llir.Add(
                _reference(position),
                llir.Literal(1, llir.DataType.INT),
            ),
        )

    staged_row: llir.Expr = _next_coordinate()
    if stage_row_origin is not None:
        staged_row = llir.BinOp("-", staged_row, _reference(stage_row_origin))
    replacement = llir.GuardedCallStmt(
        cond=llir.BinOp(
            "&&",
            llir.BinOp(
                "&&",
                llir.BinOp(
                    "<",
                    llir.Add(
                        _reference(position),
                        llir.Literal(1, llir.DataType.INT),
                    ),
                    _reference(end_name),
                ),
                llir.BinOp(">=", _next_coordinate(), _reference(panel_var)),
            ),
            llir.BinOp("<", _next_coordinate(), _reference(panel_end)),
        ),
        call=llir.FunctionCallStmt(
            "__builtin_prefetch",
            (
                llir.AddressOf(
                    operand=llir.ArrayAccess(
                        array=_reference(packed_name),
                        index=llir.Mul(
                            staged_row,
                            _reference(panel_tile_var),
                        ),
                    )
                ),
                llir.Literal(0, llir.DataType.INT),
                llir.Literal(1, llir.DataType.INT),
            ),
            local_callable=False,
        ),
    )
    sparse_loop.body = [replacement, *retained]
    return removed


def _remove_dense_result_zero(function: llir.Function, result: str) -> None:
    """Remove the default whole-result zero after copy-out coverage is proven."""
    value_name = f"{result}_values"
    matches = [
        index
        for index, stmt in enumerate(function.body)
        if isinstance(stmt, llir.FunctionCallStmt)
        and stmt.name == "scorch_zero_dense"
        and stmt.args
        and isinstance(stmt.args[0], llir.Var)
        and stmt.args[0].name == value_name
    ]
    if len(matches) != 1:
        raise ScorchNotImplementedError(
            "Heap accumulation requires exactly one generated dense-result zero",
            code="heap_accumulation_lowering_unsupported",
        )
    del function.body[matches[0]]


def _heap_result_storage_declaration(
    *,
    storage_name: str,
    scalar_type: llir.DataType,
    prefix_dimension_names: Tuple[str, ...],
    tile_size_name: str,
) -> llir.DirectInit:
    """Build one detached typed owner for reusable heap-result storage."""

    if not prefix_dimension_names:
        raise ScorchValueError(
            "heap-result storage requires a nonempty dense prefix",
            code="schedule_metadata_missing",
        )
    prefix_dimensions = tuple(
        llir.Var(prefix_dimension_name, llir.DataType.INT64)
        for prefix_dimension_name in prefix_dimension_names
    )
    prefix_product: llir.Expr = prefix_dimensions[0]
    for dimension in prefix_dimensions[1:]:
        prefix_product = llir.Mul(prefix_product, dimension)

    return llir.DirectInit(
        var=llir.Var(
            storage_name,
            llir.DataType.std_vector_type(scalar_type),
        ),
        args=(
            llir.Mul(
                llir.Cast(prefix_product, llir.DataType.SIZE_T),
                llir.Cast(
                    llir.Var(tile_size_name, llir.DataType.CONSTEXPR_INT),
                    llir.DataType.SIZE_T,
                ),
            ),
        ),
    )


def _heap_result_tile_names(
    function: llir.Function,
    result: str,
    tile_var: str,
    *,
    reserved_names: Optional[set[str]] = None,
) -> Tuple[str, str, str, str, str, str, str, str]:
    """The deterministic generated-name family of one compact result tile."""

    used_names = _declared_names(function)
    if reserved_names is not None:
        used_names.update(reserved_names)
    compact_name = _unique_name(f"tiled_{result}", used_names)
    storage_name = _unique_name(f"{compact_name}_storage", used_names)
    init_prefix = _unique_name(f"{result}_tile_init", used_names)
    init_inner = _unique_name(f"{tile_var}_tile_init", used_names)
    init_logical = _unique_name(f"{tile_var}_tile_logical", used_names)
    copy_prefix = _unique_name(f"{result}_tile_copy", used_names)
    copy_inner = _unique_name(f"{tile_var}_tile_copy", used_names)
    copy_logical = _unique_name(f"{tile_var}_copy_logical", used_names)
    return (
        compact_name,
        storage_name,
        init_prefix,
        init_inner,
        init_logical,
        copy_prefix,
        copy_inner,
        copy_logical,
    )


def _heap_compact_access(
    *,
    compact_name: str,
    pointer_type: llir.DataType,
    prefix_position_name: str,
    tile_size_name: str,
    tile_inner_name: str,
) -> llir.ArrayAccess:
    """The compact-storage twin of the redirected dense result write."""

    return llir.ArrayAccess(
        array=llir.Var(
            name=compact_name,
            type=pointer_type,
        ),
        index=llir.Add(
            llir.Mul(
                llir.Var(
                    name=prefix_position_name,
                    type=llir.DataType.INT64,
                ),
                llir.Var(name=tile_size_name, type=llir.DataType.INT64),
            ),
            llir.Var(name=tile_inner_name, type=llir.DataType.INT64),
        ),
    )


def _heap_result_init_group(
    *,
    result: str,
    compact_name: str,
    pointer_type: llir.DataType,
    scalar_type: llir.DataType,
    zero_value: str,
    tile_outer_name: str,
    tile_size_name: str,
    trailing_bound: str,
    prefix_extent: str,
    init_prefix: str,
    init_inner: str,
    init_logical: str,
) -> List[llir.Stmt]:
    """The per-strip compact-tile zero-initialization group."""

    init_inner_loop = llir.ForLoop(
        init=llir.VarInit(
            var=llir.Var(init_inner, llir.DataType.INT64),
            value=llir.Literal(0),
        ),
        cond=llir.BinOp(
            op="<",
            left=llir.Var(init_inner, llir.DataType.INT64),
            right=llir.Var(tile_size_name, llir.DataType.INT64),
        ),
        update=llir.Increment(llir.Var(init_inner, llir.DataType.INT64)),
        body=[
            llir.VarInit(
                var=llir.Var(init_logical, llir.DataType.INT64),
                value=llir.Add(
                    llir.Var(tile_outer_name, llir.DataType.INT64),
                    llir.Var(init_inner, llir.DataType.INT64),
                ),
            ),
            llir.IfThenElse(
                cond=llir.BinOp(
                    op=">=",
                    left=llir.Var(init_logical, llir.DataType.INT64),
                    right=llir.Var(trailing_bound, llir.DataType.INT64),
                ),
                then_body=[llir.Break()],
            ),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(compact_name, pointer_type),
                    index=llir.Add(
                        llir.Mul(
                            llir.Var(init_prefix, llir.DataType.INT64),
                            llir.Var(tile_size_name, llir.DataType.INT64),
                        ),
                        llir.Var(init_inner, llir.DataType.INT64),
                    ),
                ),
                value=llir.Var(zero_value, scalar_type),
            ),
        ],
    )
    init_loop = llir.ForLoop(
        init=llir.VarInit(
            var=llir.Var(init_prefix, llir.DataType.INT64),
            value=llir.Literal(0),
        ),
        cond=llir.BinOp(
            op="<",
            left=llir.Var(init_prefix, llir.DataType.INT64),
            right=llir.Var(prefix_extent, llir.DataType.INT64),
        ),
        update=llir.Increment(llir.Var(init_prefix, llir.DataType.INT64)),
        body=[init_inner_loop],
        omp_parallel_for=True,
        omp_schedule="static",
        omp_num_threads=(
            f"scorch_nthreads(({prefix_extent}) * {tile_size_name}, "
            f"({prefix_extent}))"
        ),
    )
    init_loop.scorch_index_var = f"init:{result}"
    return [
        llir.Comment(f"Initialize compact result tile for {result}"),
        init_loop,
        llir.BlankLine(),
    ]


def _heap_result_copy_group(
    *,
    result: str,
    result_values: str,
    compact_name: str,
    pointer_type: llir.DataType,
    tile_outer_name: str,
    tile_size_name: str,
    trailing_bound: str,
    prefix_extent: str,
    copy_prefix: str,
    copy_inner: str,
    copy_logical: str,
) -> List[llir.Stmt]:
    """The exactly-once strip copy-out group at pack-origin exit."""

    copy_inner_loop = llir.ForLoop(
        init=llir.VarInit(
            var=llir.Var(copy_inner, llir.DataType.INT64),
            value=llir.Literal(0),
        ),
        cond=llir.BinOp(
            op="<",
            left=llir.Var(copy_inner, llir.DataType.INT64),
            right=llir.Var(tile_size_name, llir.DataType.INT64),
        ),
        update=llir.Increment(llir.Var(copy_inner, llir.DataType.INT64)),
        body=[
            llir.VarInit(
                var=llir.Var(copy_logical, llir.DataType.INT64),
                value=llir.Add(
                    llir.Var(tile_outer_name, llir.DataType.INT64),
                    llir.Var(copy_inner, llir.DataType.INT64),
                ),
            ),
            llir.IfThenElse(
                cond=llir.BinOp(
                    op=">=",
                    left=llir.Var(copy_logical, llir.DataType.INT64),
                    right=llir.Var(trailing_bound, llir.DataType.INT64),
                ),
                then_body=[llir.Break()],
            ),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(result_values, pointer_type),
                    index=llir.Add(
                        llir.Mul(
                            llir.Var(copy_prefix, llir.DataType.INT64),
                            llir.Var(trailing_bound, llir.DataType.INT64),
                        ),
                        llir.Var(copy_logical, llir.DataType.INT64),
                    ),
                ),
                value=llir.ArrayAccess(
                    array=llir.Var(compact_name, pointer_type),
                    index=llir.Add(
                        llir.Mul(
                            llir.Var(copy_prefix, llir.DataType.INT64),
                            llir.Var(tile_size_name, llir.DataType.INT64),
                        ),
                        llir.Var(copy_inner, llir.DataType.INT64),
                    ),
                ),
            ),
        ],
    )
    copy_loop = llir.ForLoop(
        init=llir.VarInit(
            var=llir.Var(copy_prefix, llir.DataType.INT64),
            value=llir.Literal(0),
        ),
        cond=llir.BinOp(
            op="<",
            left=llir.Var(copy_prefix, llir.DataType.INT64),
            right=llir.Var(prefix_extent, llir.DataType.INT64),
        ),
        update=llir.Increment(llir.Var(copy_prefix, llir.DataType.INT64)),
        body=[copy_inner_loop],
        omp_parallel_for=True,
        omp_schedule="static",
        omp_num_threads=(
            f"scorch_nthreads(({prefix_extent}) * {tile_size_name}, "
            f"({prefix_extent}))"
        ),
    )
    copy_loop.scorch_index_var = f"copy:{result}"
    return [
        llir.BlankLine(),
        llir.Comment(f"Copy compact result tile to {result}"),
        copy_loop,
    ]


def _heap_result_storage_statements(
    *,
    result: str,
    storage_name: str,
    compact_name: str,
    pointer_type: llir.DataType,
    scalar_type: llir.DataType,
    prefix_dimension_names: Tuple[str, ...],
    tile_size_name: str,
) -> List[llir.Stmt]:
    """The reusable compact-storage declaration block above the pack origin."""

    storage_declaration = _heap_result_storage_declaration(
        storage_name=storage_name,
        scalar_type=scalar_type,
        prefix_dimension_names=prefix_dimension_names,
        tile_size_name=tile_size_name,
    )
    LLIRWalker(_HEAP_RESULT_STORAGE_CONTEXT).walk(storage_declaration)
    return [
        llir.Comment(f"Allocate reusable compact result tile for {result}"),
        storage_declaration,
        llir.VarInit(
            var=llir.Var(compact_name, pointer_type, is_restrict=True),
            value=llir.MemberCall(
                base=llir.Var(
                    storage_name,
                    llir.DataType.std_vector_type(scalar_type),
                ),
                member="data",
            ),
        ),
        llir.BlankLine(),
    ]


def _apply_heap_result_tile(
    function: llir.Function,
    schedule: Schedule,
    plan: _ResultTilePlan,
) -> None:
    """Redirect a dense result tile to compact storage and copy it out once."""
    tile = next(
        (
            candidate
            for candidate in schedule.tiles
            if candidate.index_var == plan.tile_var
            and candidate.kind == "affine"
            and candidate.accum == "heap"
        ),
        None,
    )
    if tile is None:
        raise ScorchValueError(
            "Missing heap TileSpec for a derived result-tile plan",
            code="schedule_metadata_missing",
        )

    tile_outer_name = f"{plan.tile_var}_out"
    tile_inner_name = f"{plan.tile_var}_in"
    tile_size_name = f"kTile_{plan.tile_var}"
    tile_location, tile_ancestors = _find_tagged_loop(function.body, tile_outer_name)
    if tile_ancestors or tile_location[0] is not function.body:
        raise ScorchNotImplementedError(
            "Heap accumulation requires the affine result tile to be outermost",
            code="heap_accumulation_lowering_unsupported",
        )
    tile_loop = tile_location[2]

    result_values = f"{plan.result}_values"
    result_value_init = _find_var_init(function.body, result_values)
    pointer_type = result_value_init.var.type
    if pointer_type.value == "float*":
        scalar_type = llir.DataType.FLOAT32
        zero_value = "0.0f"
    elif pointer_type.value == "double*":
        scalar_type = llir.DataType.FLOAT64
        zero_value = "0.0"
    else:
        raise ScorchNotImplementedError(
            "Heap accumulation supports generated float or double result pointers",
            code="heap_accumulation_lowering_unsupported",
        )

    (
        compact_name,
        storage_name,
        init_prefix,
        init_inner,
        init_logical,
        copy_prefix,
        copy_inner,
        copy_logical,
    ) = _heap_result_tile_names(function, plan.result, plan.tile_var)

    trailing_bound = f"{plan.result}{plan.result_level}_size"
    prefix_dimension_names = tuple(
        f"{plan.result}{level}_size" for level in range(plan.result_level)
    )
    prefix_extent = " * ".join(prefix_dimension_names)
    if not prefix_extent:
        raise ScorchNotImplementedError(
            "Heap accumulation requires at least one dense result prefix level",
            code="heap_accumulation_lowering_unsupported",
        )

    compact_access = _heap_compact_access(
        compact_name=compact_name,
        pointer_type=pointer_type,
        prefix_position_name=f"p{plan.result}{plan.result_level - 1}",
        tile_size_name=tile_size_name,
        tile_inner_name=tile_inner_name,
    )
    rewritten_body, rewritten = _rewrite_stmt_access_sequence(
        cast(LLIRStatementSequence, tile_loop.body),
        plan.result_id,
        plan.access_index_ids,
        llir.TensorAccessRole.RESULT_WRITE,
        compact_access,
    )
    tile_loop.body = cast(List[llir.Stmt], rewritten_body)
    if rewritten == 0:
        raise ScorchNotImplementedError(
            "Cannot redirect the selected logical result access to compact storage",
            code="heap_accumulation_lowering_unsupported",
        )
    if _contains_tensor_access(
        tile_loop.body,
        plan.result_id,
        plan.access_index_ids,
        llir.TensorAccessRole.RESULT_WRITE,
    ):
        raise ScorchNotImplementedError(
            "Heap accumulation left a direct result write in the compute region",
            code="heap_accumulation_lowering_unsupported",
        )

    _remove_dense_result_zero(function, plan.result)
    tile_loop.body[0:0] = _heap_result_init_group(
        result=plan.result,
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
            result=plan.result,
            result_values=result_values,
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

    # Removing the default zero shifts top-level positions, so resolve the tagged
    # tile location again before inserting its reusable allocation.
    (tile_container, tile_index, _), _ = _find_tagged_loop(
        function.body, tile_outer_name
    )
    tile_container[tile_index:tile_index] = _heap_result_storage_statements(
        result=plan.result,
        storage_name=storage_name,
        compact_name=compact_name,
        pointer_type=pointer_type,
        scalar_type=scalar_type,
        prefix_dimension_names=prefix_dimension_names,
        tile_size_name=tile_size_name,
    )


def _packed_storage_declaration(
    *,
    storage_name: str,
    scalar_type: llir.DataType,
    stage_rows: str,
    stage_rows_type: llir.DataType,
    pack_tile_var: str,
) -> llir.DirectInit:
    """Build one detached typed owner for reusable packed operand storage."""

    return llir.DirectInit(
        var=llir.Var(
            storage_name,
            llir.DataType.std_vector_type(scalar_type),
        ),
        args=(
            llir.Mul(
                llir.Cast(
                    llir.Var(stage_rows, stage_rows_type),
                    llir.DataType.SIZE_T,
                ),
                llir.Cast(
                    llir.Var(pack_tile_var, llir.DataType.CONSTEXPR_INT),
                    llir.DataType.SIZE_T,
                ),
            ),
        ),
    )


def _panel_range_guard(
    panel_var: str,
    panel_outer_name: str,
    panel_end: str,
) -> llir.IfThenElse:
    """The compatibility continue-guard the packed compute loop retains."""

    return llir.IfThenElse(
        cond=llir.BinOp(
            op="||",
            left=llir.BinOp(
                op="<",
                left=llir.Var(panel_var, llir.DataType.INT64),
                right=llir.Var(panel_outer_name, llir.DataType.INT64),
            ),
            right=llir.BinOp(
                op=">=",
                left=llir.Var(panel_var, llir.DataType.INT64),
                right=llir.Var(panel_end, llir.DataType.INT64),
            ),
        ),
        then_body=[llir.Continue()],
    )


def _relayout_pack_loop(
    *,
    panel_scoped: bool,
    pack_row: str,
    pack_col: str,
    logical_pack_col: str,
    packed_name: str,
    pointer_type: llir.DataType,
    operand_value_array: str,
    pack_outer_name: str,
    pack_tile_var: str,
    pack_axis_bound: str,
    panel_axis_bound: str,
    panel_outer_name: str,
    panel_end: str,
) -> llir.ForLoop:
    """Build the parallel staging (pack) loop for one relayout scope."""

    destination_row: llir.Expr = (
        llir.BinOp(
            op="-",
            left=llir.Var(pack_row, llir.DataType.INT64),
            right=llir.Var(panel_outer_name, llir.DataType.INT64),
        )
        if panel_scoped
        else llir.Var(pack_row, llir.DataType.INT64)
    )
    destination_index = llir.Add(
        llir.Mul(
            destination_row,
            llir.Var(pack_tile_var, llir.DataType.INT64),
        ),
        llir.Var(pack_col, llir.DataType.INT64),
    )
    pack_inner = llir.ForLoop(
        init=llir.VarInit(
            var=llir.Var(pack_col, llir.DataType.INT64),
            value=llir.Literal(0),
        ),
        cond=llir.BinOp(
            op="<",
            left=llir.Var(pack_col, llir.DataType.INT64),
            right=llir.Var(pack_tile_var, llir.DataType.INT64),
        ),
        update=llir.Increment(llir.Var(pack_col, llir.DataType.INT64)),
        body=[
            llir.VarInit(
                var=llir.Var(logical_pack_col, llir.DataType.INT64),
                value=llir.Add(
                    llir.Var(pack_outer_name, llir.DataType.INT64),
                    llir.Var(pack_col, llir.DataType.INT64),
                ),
            ),
            llir.IfThenElse(
                cond=llir.BinOp(
                    op=">=",
                    left=llir.Var(logical_pack_col, llir.DataType.INT64),
                    right=llir.Var(pack_axis_bound, llir.DataType.INT64),
                ),
                then_body=[llir.Break()],
            ),
            llir.Assign(
                var=llir.ArrayAccess(
                    array=llir.Var(packed_name, pointer_type),
                    index=destination_index,
                ),
                value=llir.ArrayAccess(
                    array=llir.Var(operand_value_array, pointer_type),
                    index=llir.Add(
                        llir.Mul(
                            llir.Var(pack_row, llir.DataType.INT64),
                            llir.Var(pack_axis_bound, llir.DataType.INT64),
                        ),
                        llir.Var(logical_pack_col, llir.DataType.INT64),
                    ),
                ),
            ),
        ],
    )
    return llir.ForLoop(
        init=llir.VarInit(
            var=llir.Var(pack_row, llir.DataType.INT64),
            value=(
                llir.Var(panel_outer_name, llir.DataType.INT64)
                if panel_scoped
                else llir.Literal(0)
            ),
        ),
        cond=llir.BinOp(
            op="<",
            left=llir.Var(pack_row, llir.DataType.INT64),
            right=llir.Var(
                panel_end if panel_scoped else panel_axis_bound,
                llir.DataType.INT64,
            ),
        ),
        update=llir.Increment(llir.Var(pack_row, llir.DataType.INT64)),
        body=[pack_inner],
        omp_parallel_for=True,
        omp_schedule="static",
        omp_num_threads=(
            "scorch_nthreads("
            + (
                f"({panel_end} - {panel_outer_name}) * {pack_tile_var}, "
                f"({panel_end} - {panel_outer_name})"
                if panel_scoped
                else f"{panel_axis_bound} * {pack_tile_var}, {panel_axis_bound}"
            )
            + ")"
        ),
    )


def _relayout_storage_statements(
    *,
    operand: str,
    storage_name: str,
    packed_name: str,
    pointer_type: llir.DataType,
    scalar_type: llir.DataType,
    stage_rows: str,
    stage_rows_type: llir.DataType,
    pack_tile_var: str,
) -> List[llir.Stmt]:
    """The reusable packed-storage declaration block above the pack origin."""

    packed_storage = _packed_storage_declaration(
        storage_name=storage_name,
        scalar_type=scalar_type,
        stage_rows=stage_rows,
        stage_rows_type=stage_rows_type,
        pack_tile_var=pack_tile_var,
    )
    LLIRWalker(_PACKED_STORAGE_CONTEXT).walk(packed_storage)
    return [
        llir.Comment(f"Allocate reusable packed storage for {operand}"),
        packed_storage,
        llir.VarInit(
            var=llir.Var(packed_name, pointer_type, is_restrict=True),
            value=llir.MemberCall(
                base=llir.Var(
                    storage_name,
                    llir.DataType.std_vector_type(scalar_type),
                ),
                member="data",
            ),
        ),
        llir.BlankLine(),
    ]


def _apply_relayout(
    function: llir.Function,
    schedule: Schedule,
    plan: _RelayoutPlan,
) -> None:
    relayout = schedule.relayout
    if relayout is None:
        raise ScorchValueError(
            "Missing RelayoutSpec for a derived relayout plan",
            code="schedule_metadata_missing",
        )

    pack_outer_name = f"{plan.pack_var}_out"
    pack_inner_name = f"{plan.pack_var}_in"
    panel_outer_name = f"{plan.panel_var}_out"
    pack_location, pack_ancestors = _find_tagged_loop(function.body, pack_outer_name)
    if pack_ancestors or pack_location[0] is not function.body:
        raise ScorchNotImplementedError(
            "Packed relayout requires the affine pack tile to be outermost",
            code="relayout_lowering_unsupported",
        )
    panel_location, panel_ancestors = _find_tagged_loop(function.body, panel_outer_name)
    if not panel_ancestors or panel_ancestors[-1][2] is not pack_location[2]:
        raise ScorchNotImplementedError(
            "Packed relayout requires the panel loop directly inside the pack tile",
            code="relayout_lowering_unsupported",
        )
    row_location, row_ancestors = _find_tagged_loop(function.body, plan.row_var)
    if not row_ancestors or row_ancestors[-1][2] is not panel_location[2]:
        raise ScorchNotImplementedError(
            "Packed relayout requires the parallel CSR row loop directly inside "
            "the panel loop",
            code="relayout_lowering_unsupported",
        )
    row_loop = row_location[2]
    if not row_loop.omp_parallel_for and not getattr(
        row_loop, "_use_atomic_scheduling", False
    ):
        raise ScorchNotImplementedError(
            "Packed relayout requires a generated parallel CSR row loop",
            code="relayout_lowering_unsupported",
        )
    sparse_location, _ = _find_tagged_loop(row_loop.body, plan.panel_var)
    sparse_loop = sparse_location[2]
    _find_tagged_loop(sparse_loop.body, pack_inner_name)

    operand_value_array = f"{plan.operand}_val"
    operand_value_init = _find_var_init(function.body, operand_value_array)
    pointer_type = operand_value_init.var.type
    if pointer_type.value == "float*":
        scalar_type = llir.DataType.FLOAT32
    elif pointer_type.value == "double*":
        scalar_type = llir.DataType.FLOAT64
    else:
        raise ScorchNotImplementedError(
            "Packed relayout supports generated float or double operand pointers",
            code="relayout_lowering_unsupported",
        )

    used_names = _declared_names(function)
    packed_name = _unique_name(f"packed_{plan.operand}", used_names)
    storage_name = _unique_name(f"{packed_name}_storage", used_names)
    pack_tile_var = f"kTile_{plan.pack_var}"
    panel_tile_var = f"kTile_{plan.panel_var}"
    panel_end = f"{panel_outer_name}_end"
    pack_axis_bound = f"{plan.operand}{plan.operand_pack_level}_size"
    panel_axis_bound = f"{plan.operand}{plan.operand_panel_level}_size"
    panel_scoped = plan.scope_var == plan.panel_var
    stage_row_origin = panel_outer_name if panel_scoped else None
    staged_read_row: llir.Expr = (
        llir.BinOp(
            op="-",
            left=llir.Var(plan.panel_var, llir.DataType.INT64),
            right=llir.Var(panel_outer_name, llir.DataType.INT64),
        )
        if panel_scoped
        else llir.Var(plan.panel_var, llir.DataType.INT64)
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
    rewritten_body, rewritten = _rewrite_stmt_access_sequence(
        cast(LLIRStatementSequence, row_loop.body),
        plan.operand_id,
        plan.access_index_ids,
        llir.TensorAccessRole.INPUT_READ,
        packed_read,
    )
    row_loop.body = cast(List[llir.Stmt], rewritten_body)
    if rewritten == 0:
        raise ScorchNotImplementedError(
            "Cannot redirect the selected logical operand access to packed storage",
            code="relayout_lowering_unsupported",
        )
    _redirect_sparse_prefetch(
        sparse_loop,
        operand_value_array,
        packed_name,
        panel_outer_name,
        panel_end,
        pack_tile_var,
        stage_row_origin,
    )
    panel_coordinate_index = next(
        (
            index
            for index, stmt in enumerate(sparse_loop.body)
            if isinstance(stmt, llir.VarInit) and stmt.var.name == plan.panel_var
        ),
        None,
    )
    if panel_coordinate_index is None:
        raise ScorchLookupError(
            "Cannot find the resolved sparse panel coordinate for packed access",
            code="generated_llir_not_found",
        )
    sparse_loop.body.insert(
        panel_coordinate_index + 1,
        _panel_range_guard(plan.panel_var, panel_outer_name, panel_end),
    )
    if _contains_tensor_access(
        row_loop.body,
        plan.operand_id,
        plan.access_index_ids,
        llir.TensorAccessRole.INPUT_READ,
    ):
        raise ScorchNotImplementedError(
            "Packed relayout left an unpacked operand read in the compute region",
            code="relayout_lowering_unsupported",
        )

    pack_row = _unique_name(f"{plan.panel_var}_pack", used_names)
    pack_col = _unique_name(f"{plan.pack_var}_pack", used_names)
    logical_pack_col = _unique_name(f"{plan.pack_var}_packed", used_names)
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
    pack_outer.scorch_index_var = f"pack:{plan.operand}"

    if panel_scoped:
        stage_container = panel_location[2].body
        stage_index = next(
            (index for index, stmt in enumerate(stage_container) if stmt is row_loop),
            None,
        )
        scope_description = f"{plan.panel_var} panel"
    else:
        stage_container = pack_location[2].body
        # A full-access stage depends only on the enclosing affine tile.  Place
        # it at tile entry so it is realized once before result initialization
        # and before every enclosed reduction panel.
        stage_index = 0
        scope_description = f"full {plan.panel_var} axis"
    if stage_index is None:
        raise ScorchLookupError(
            "Cannot place packed operand at its requested loop scope",
            code="generated_llir_not_found",
        )
    stage_container[stage_index:stage_index] = [
        llir.Comment(
            f"Pack {plan.operand} {scope_description} into contiguous "
            f"{plan.panel_var}-major storage"
        ),
        pack_outer,
        llir.BlankLine(),
    ]

    pack_container, pack_index, _ = pack_location
    stage_rows = panel_tile_var if panel_scoped else panel_axis_bound
    stage_rows_type = (
        llir.DataType.CONSTEXPR_INT if panel_scoped else llir.DataType.INT64
    )
    pack_container[pack_index:pack_index] = _relayout_storage_statements(
        operand=plan.operand,
        storage_name=storage_name,
        packed_name=packed_name,
        pointer_type=pointer_type,
        scalar_type=scalar_type,
        stage_rows=stage_rows,
        stage_rows_type=stage_rows_type,
        pack_tile_var=pack_tile_var,
    )


def apply_schedule_to_llir(
    function: llir.Function,
    schedule: Schedule,
    panel_bounds: Dict[str, str],
    relayout_plan: Optional[_RelayoutPlan] = None,
    result_tile_plan: Optional[_ResultTilePlan] = None,
) -> llir.Function:
    """Apply schedule operations that require concrete LLIR iterator bounds."""
    panel_tiles = [tile for tile in schedule.tiles if tile.kind == "panel"]
    for tile in panel_tiles:
        bound = panel_bounds.get(tile.index_var)
        if bound is None:
            raise ScorchValueError(
                f"Missing dense bound for panel {tile.index_var!r}",
                code="schedule_metadata_missing",
            )
        _apply_panel_tile(function, tile, bound)
    if any(tile.accum == "heap" for tile in schedule.tiles):
        if result_tile_plan is None:
            raise ScorchValueError(
                "Missing CIN-derived metadata for heap result tile",
                code="schedule_metadata_missing",
            )
        _apply_heap_result_tile(function, schedule, result_tile_plan)
    if schedule.relayout is not None:
        if relayout_plan is None:
            raise ScorchValueError(
                "Missing CIN-derived metadata for packed relayout",
                code="schedule_metadata_missing",
            )
        _apply_relayout(function, schedule, relayout_plan)
    return function
