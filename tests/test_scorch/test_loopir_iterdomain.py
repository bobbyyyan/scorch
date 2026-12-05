"""Pure iteration-domain / merge-lattice analysis coverage.

The analysis consumes normalized CIN plus its verified LoopPlan and returns
an immutable domain table; it never calls the legacy lowerer, never mutates
its inputs, and fails closed with stable codes on every combination outside
the migrated families.
"""

import copy

import pytest
import torch

from scorch._core.compiler.cin import (
    BinaryOp,
    ForAll,
    IndexVar,
    Operation,
    TensorAssign,
    TensorVar,
)
from scorch._core.compiler.loop_plan import LoopPlan, verify_loop_plan
from scorch._core.compiler.loopir.iterdomain import (
    DomainKind,
    IterationDomainError,
    analyze_iteration_domains,
)


def analyzed(cin):
    loop_ids = []
    current = cin
    while isinstance(current, ForAll):
        loop_ids.append(current.index_var.index_id)
        current = current.stmt
    plan = verify_loop_plan(cin, LoopPlan(loop_order=tuple(loop_ids)))
    return analyze_iteration_domains(cin, plan)


def expect_defect(code, cin):
    loop_ids = []
    current = cin
    while isinstance(current, ForAll):
        loop_ids.append(current.index_var.index_id)
        current = current.stmt
    plan = verify_loop_plan(cin, LoopPlan(loop_order=tuple(loop_ids)))
    with pytest.raises(IterationDomainError) as error:
        analyze_iteration_domains(cin, plan)
    assert error.value.defect.code == code, error.value.defect
    return error.value.defect


def spmv_cin():
    i, j = IndexVar("i"), IndexVar("j")
    y = TensorVar("y", fmt="d", dtype=torch.float32)
    A = TensorVar("A", fmt="ds", dtype=torch.float32)
    x = TensorVar("x", fmt="d", dtype=torch.float32)
    return ForAll(i, ForAll(j, TensorAssign(y[i], A[i, j] * x[j], op=Operation.ADD)))


def elementwise_cin(op, fmt_a="ds", fmt_b="ds", fmt_out="ds"):
    i, j = IndexVar("i"), IndexVar("j")
    C = TensorVar("C", fmt=fmt_out, dtype=torch.float32)
    A = TensorVar("A", fmt=fmt_a, dtype=torch.float32)
    B = TensorVar("B", fmt=fmt_b, dtype=torch.float32)
    if op is Operation.ADD:
        expr = A[i, j] + B[i, j]
    elif op is Operation.SUB:
        expr = A[i, j] - B[i, j]
    else:
        expr = A[i, j] * B[i, j]
    return ForAll(i, ForAll(j, TensorAssign(C[i, j], expr)))


def test_spmv_domains():
    table = analyzed(spmv_cin())
    dense_row, sparse_col = table.domains
    assert dense_row.kind is DomainKind.DENSE
    assert dense_row.cursors == ()
    assert sparse_col.kind is DomainKind.SPARSE
    assert len(sparse_col.cursors) == 1
    assert sparse_col.cursors[0].level == 1


def test_union_and_intersection_classification():
    union = analyzed(elementwise_cin(Operation.ADD)).domains[1]
    assert union.kind is DomainKind.UNION
    assert [ref.level for ref in union.cursors] == [1, 1]
    intersection = analyzed(elementwise_cin(Operation.MUL)).domains[1]
    assert intersection.kind is DomainKind.INTERSECTION
    assert len(intersection.cursors) == 2


@pytest.mark.parametrize("operation", (Operation.ADD, Operation.MUL))
def test_repeated_sparse_operand_collapses_to_one_sparse_domain(operation):
    """Pure support analysis never publishes a one-cursor merge."""

    i, j = IndexVar("i"), IndexVar("j")
    C = TensorVar("C", fmt="dd", dtype=torch.float32)
    A = TensorVar("A", fmt="ds", dtype=torch.float32)
    expression = A[i, j] + A[i, j] if operation is Operation.ADD else A[i, j] * A[i, j]
    domain = analyzed(ForAll(i, ForAll(j, TensorAssign(C[i, j], expression)))).domains[
        1
    ]

    assert domain.kind is DomainKind.SPARSE
    assert len(domain.cursors) == 1


def test_cursor_order_is_rhs_occurrence_order():
    cin = elementwise_cin(Operation.ADD)
    assign = cin.stmt.stmt
    first_symbol = assign.rhs.left.tensor.symbol_id
    table = analyzed(cin)
    assert table.domains[1].cursors[0].tensor == first_symbol


def test_dense_beside_intersection_defers_to_the_sparse_side():
    """(A + B) * D keeps the union domain; the dense operand is loadable."""

    i, j = IndexVar("i"), IndexVar("j")
    C = TensorVar("C", fmt="dd", dtype=torch.float32)
    A = TensorVar("A", fmt="ds", dtype=torch.float32)
    B = TensorVar("B", fmt="ds", dtype=torch.float32)
    D = TensorVar("D", fmt="dd", dtype=torch.float32)
    cin = ForAll(i, ForAll(j, TensorAssign(C[i, j], (A[i, j] + B[i, j]) * D[i, j])))
    domain = analyzed(cin).domains[1]
    assert domain.kind is DomainKind.UNION
    assert len(domain.cursors) == 2


def test_broadcast_variable_resolves_dense():
    i, j = IndexVar("i"), IndexVar("j")
    C = TensorVar("C", fmt="dd", dtype=torch.float32)
    x = TensorVar("x", fmt="d", dtype=torch.float32)
    cin = ForAll(i, ForAll(j, TensorAssign(C[i, j], x[i])))
    table = analyzed(cin)
    assert table.domains[1].kind is DomainKind.DENSE


def test_union_with_dense_visits_every_coordinate():
    """``A + B`` with ``B`` dense: every coordinate of ``j`` is a candidate,
    and ``A``'s stored stream is followed in order (DENSE_UNION)."""

    table = analyzed(elementwise_cin(Operation.ADD, fmt_b="dd", fmt_out="dd"))
    assert table.domains[0].kind is DomainKind.DENSE
    domain = table.domains[1]
    assert domain.kind is DomainKind.DENSE_UNION
    assert [ref.level for ref in domain.cursors] == [1]


def test_union_with_a_dense_invariant_visits_every_coordinate():
    i, j = IndexVar("i"), IndexVar("j")
    C = TensorVar("C", fmt="dd", dtype=torch.float32)
    A = TensorVar("A", fmt="ds", dtype=torch.float32)
    x = TensorVar("x", fmt="d", dtype=torch.float32)
    cin = ForAll(i, ForAll(j, TensorAssign(C[i, j], A[i, j] + x[i])))
    domain = analyzed(cin).domains[1]
    assert domain.kind is DomainKind.DENSE_UNION
    assert len(domain.cursors) == 1


def test_union_with_a_sparse_invariant_fails_closed():
    """``x[i]`` stored compressed covers every ``j`` only where it stores
    ``i``, so the candidate set would change with the enclosing coordinate."""

    i, j = IndexVar("i"), IndexVar("j")
    C = TensorVar("C", fmt="dd", dtype=torch.float32)
    A = TensorVar("A", fmt="ds", dtype=torch.float32)
    x = TensorVar("x", fmt="s", dtype=torch.float32)
    cin = ForAll(i, ForAll(j, TensorAssign(C[i, j], A[i, j] + x[i])))
    expect_defect("unsupported_union_operand", cin)


def test_product_of_dense_unions_is_a_dense_union():
    i, j = IndexVar("i"), IndexVar("j")
    C = TensorVar("C", fmt="dd", dtype=torch.float32)
    A = TensorVar("A", fmt="ds", dtype=torch.float32)
    B = TensorVar("B", fmt="ds", dtype=torch.float32)
    D = TensorVar("D", fmt="dd", dtype=torch.float32)
    E = TensorVar("E", fmt="dd", dtype=torch.float32)
    cin = ForAll(
        i, ForAll(j, TensorAssign(C[i, j], (A[i, j] + D[i, j]) * (B[i, j] + E[i, j])))
    )
    domain = analyzed(cin).domains[1]
    assert domain.kind is DomainKind.DENSE_UNION
    assert len(domain.cursors) == 2


def test_dense_union_inside_an_intersection_fails_closed():
    i, j = IndexVar("i"), IndexVar("j")
    C = TensorVar("C", fmt="dd", dtype=torch.float32)
    A = TensorVar("A", fmt="ds", dtype=torch.float32)
    B = TensorVar("B", fmt="ds", dtype=torch.float32)
    D = TensorVar("D", fmt="dd", dtype=torch.float32)
    cin = ForAll(i, ForAll(j, TensorAssign(C[i, j], (A[i, j] + D[i, j]) * B[i, j])))
    expect_defect("unsupported_nested_merge", cin)


def test_sparse_subtraction_fails_closed():
    expect_defect("unsupported_sparse_subtraction", elementwise_cin(Operation.SUB))


def test_nested_merge_fails_closed():
    i, j = IndexVar("i"), IndexVar("j")
    C = TensorVar("C", fmt="ds", dtype=torch.float32)
    A = TensorVar("A", fmt="ds", dtype=torch.float32)
    B = TensorVar("B", fmt="ds", dtype=torch.float32)
    D = TensorVar("D", fmt="ds", dtype=torch.float32)
    cin = ForAll(i, ForAll(j, TensorAssign(C[i, j], (A[i, j] * B[i, j]) + D[i, j])))
    expect_defect("unsupported_nested_merge", cin)


@pytest.mark.parametrize("fmt", ["do", "od", "so", "os"])
def test_a_coordinate_level_beside_another_kind_fails_closed(fmt):
    expect_defect(
        "unsupported_mixed_coordinate_hierarchy",
        elementwise_cin(Operation.MUL, fmt_a=fmt, fmt_b="dd", fmt_out="dd"),
    )


def test_an_all_coordinate_operand_has_a_sparse_domain_per_level():
    table = analyzed(
        elementwise_cin(Operation.MUL, fmt_a="oo", fmt_b="dd", fmt_out="dd")
    )
    for level, domain in enumerate(table.domains):
        assert domain.kind is DomainKind.SPARSE
        assert [cursor.level for cursor in domain.cursors] == [level]


def test_plan_mismatch_fails_closed():
    cin = spmv_cin()
    loop_ids = [cin.index_var.index_id, cin.stmt.index_var.index_id]
    plan = verify_loop_plan(cin, LoopPlan(loop_order=tuple(loop_ids)))
    reversed_plan = LoopPlan(loop_order=tuple(reversed(loop_ids)))
    with pytest.raises(IterationDomainError) as error:
        analyze_iteration_domains(cin, reversed_plan)
    assert error.value.defect.code == "plan_mismatch"
    del plan


def test_analysis_is_pure_and_deterministic():
    cin = elementwise_cin(Operation.ADD)
    before = repr(cin)
    first = analyzed(cin)
    second = analyzed(cin)
    assert first == second
    assert repr(cin) == before


def test_analysis_rejects_wrong_types():
    with pytest.raises(TypeError):
        analyze_iteration_domains(object(), LoopPlan(loop_order=()))
    cin = spmv_cin()
    with pytest.raises(TypeError):
        analyze_iteration_domains(cin, object())


def test_domain_table_is_immutable():
    table = analyzed(spmv_cin())
    with pytest.raises(Exception):
        table.domains = ()
    snapshot = copy.deepcopy(table)
    assert snapshot == table


def test_analysis_rejects_cyclic_forall_nest():
    """A self-referential ForAll previously looped without bound."""

    i = IndexVar("i")
    result = TensorVar("C", fmt="d", shape=(4,))
    source = TensorVar("A", fmt="d", shape=(4,))
    nest = ForAll(i, TensorAssign(result[i], source[i], op=Operation.ADD))
    nest.stmt = nest

    with pytest.raises(IterationDomainError) as error:
        analyze_iteration_domains(nest, LoopPlan(loop_order=()))

    assert error.value.defect.code == "malformed_cin"


def test_analysis_preflights_cyclic_and_overdeep_expressions():
    index = IndexVar("i")
    result = TensorVar("C", fmt="d", shape=(4,))
    source = TensorVar("A", fmt="d", shape=(4,))
    access = source[index]
    cyclic = BinaryOp(Operation.ADD, access, source[index])
    object.__setattr__(cyclic, "left", cyclic)
    cyclic_program = ForAll(index, TensorAssign(result[index], cyclic))

    with pytest.raises(IterationDomainError) as error:
        analyze_iteration_domains(
            cyclic_program,
            LoopPlan(loop_order=(index.index_id,)),
        )
    assert error.value.defect.code == "malformed_cin"

    deep_index = IndexVar("j")
    deep_result = TensorVar("D", fmt="d", shape=(4,))
    deep_source = TensorVar("B", fmt="d", shape=(4,))
    expression = deep_source[deep_index]
    for _ in range(300):
        expression = BinaryOp(
            Operation.ADD,
            expression,
            deep_source[deep_index],
        )
    deep_program = ForAll(
        deep_index,
        TensorAssign(deep_result[deep_index], expression),
    )
    with pytest.raises(IterationDomainError) as error:
        analyze_iteration_domains(
            deep_program,
            LoopPlan(loop_order=(deep_index.index_id,)),
        )
    assert error.value.defect.code == "malformed_cin"


def test_analysis_preflights_malformed_forall_binders():
    index = IndexVar("i")
    result = TensorVar("C", fmt="d", shape=(4,))
    source = TensorVar("A", fmt="d", shape=(4,))
    program = ForAll(
        index,
        TensorAssign(result[index], source[index]),
    )
    program.index_var = object()  # type: ignore[assignment]

    with pytest.raises(IterationDomainError) as error:
        analyze_iteration_domains(program, LoopPlan(loop_order=()))
    assert error.value.defect.code == "malformed_cin"
