"""A sum whose addends do not share a loop variable is computed over the whole extent.

In ``C[i,j] = A[i,j] + x[j]`` the vector has no ``i``: it is constant along ``i``, so it
is defined at every ``i`` and so is the sum.  This is the sum a broadcast addend makes.
The merge lattice of the loop over ``i`` gives ``x``'s side the full domain (a point
with no iterator, as TACO's merge lattice builds it from the dimension iterator), so the
loop runs over the whole extent of ``i`` and merges ``A``'s iterator; where ``A`` stores
nothing in a row the body computes ``x`` alone.

Before, the lowering built the loop over ``i`` from ``A`` alone and dropped ``x`` from
its body as an operand that had run out of values (the kernel returned ``A``); then it
refused every such sum with ``unsupported_sum_addend_without_loop_variable``.  The
lattice point also dropped an access without the loop's variable inside a product, so
``A[i,j] * x[j] + B[i,j]`` lost ``A * x`` wherever ``B`` stored nothing in a row; it
was computed wrong and nothing was refused.  Each program here is computed on the
developer entry and checked cell by cell against PyTorch in float64; programs that
lowered before emit the same C++ as before.
"""

from dataclasses import replace
from typing import Optional, Sequence, Tuple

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
from scorch._core.compiler.compile_options import CompileOptions
from scorch._core.compiler.loopir.pipeline import legacy_generated_cpp
from scorch._core.compiler.scheduler import Schedule
from scorch._core.ops import lower_and_exec_cin
from tests.test_scorch.level_array_support import logical_dense, stored

EXTENTS = {"i": 3, "j": 4, "k": 2}
# 16 rows per worker: several workers wherever a loop is parallel.
LARGE = {"i": 300, "j": 9, "k": 7}

# (operand indices, operand formats, result indices, result format)
MISSING = [
    (("ij", "j"), ("ds", "d"), "ij", "dd"),
    (("ij", "j"), ("ds", "d"), "ij", "ds"),
    (("ij", "j"), ("dd", "d"), "ij", "dd"),
    (("ij", "j"), ("ss", "s"), "ij", "ss"),
    (("ij", "j"), ("ss", "s"), "ij", "ds"),
    (("ij", "j"), ("ds", "s"), "ij", "ds"),
    (("j", "ij"), ("d", "ds"), "ij", "dd"),
    (("j", "ij"), ("s", "ss"), "ij", "ss"),
    (("ij", "i"), ("ds", "d"), "ij", "dd"),
    (("ij", "i"), ("ss", "s"), "ij", "ss"),
    (("ij", "i"), ("ds", "s"), "ij", "ds"),
    (("ijk", "jk"), ("dss", "ds"), "ijk", "ddd"),
    (("ijk", "jk"), ("sss", "ss"), "ijk", "sss"),
    (("ijk", "ij"), ("dss", "dd"), "ijk", "ddd"),
    (("ijk", "ik"), ("sss", "ds"), "ijk", "sss"),
    (("ijk", "j"), ("sss", "s"), "ijk", "sss"),
    (("ij", "ij", "j"), ("ss", "ds", "d"), "ij", "ss"),
    (("ij", "j", "i"), ("ss", "s", "s"), "ij", "ss"),
    # No addend has every variable: the outer sum of two vectors.
    (("j", "i"), ("s", "s"), "ij", "ss"),
    (("j", "i"), ("s", "s"), "ij", "dd"),
    # A coordinate (COO) operand or result.
    (("ij", "j"), ("oo", "s"), "ij", "ss"),
    (("ij", "j"), ("ds", "o"), "ij", "ds"),
    (("ij", "j"), ("ss", "s"), "ij", "oo"),
]
ROUTES = {
    "as given": CompileOptions.from_environment(environ={}),
    "scheduled": replace(
        CompileOptions.from_environment(environ={}), requested_schedule=Schedule()
    ),
}


def access(name, fmt, indices, ivars, mode_order=None):
    key = tuple(ivars[index] for index in indices)
    tensor = (
        TensorVar(name, fmt=fmt, dtype=torch.float64)
        if mode_order is None
        else TensorVar(name, fmt=fmt, dtype=torch.float64, mode_order=mode_order)
    )
    return tensor[key[0] if len(key) == 1 else key]


def program(
    terms,
    formats,
    result_indices,
    result_format,
    operation=Operation.ADD,
    loops: Optional[str] = None,
):
    """``C[result] = A[t0] (op) B[t1] (op) D[t2]`` under loops ``loops`` (default the
    result's indices; any other loop is a reduction)."""

    loops = loops or result_indices
    ivars = {index: IndexVar(index) for index in loops}
    rhs = access("A", formats[0], terms[0], ivars)
    for name, fmt, indices in zip("BD", formats[1:], terms[1:]):
        rhs = BinaryOp(operation, rhs, access(name, fmt, indices, ivars))
    stmt = TensorAssign(
        access("C", result_format, result_indices, ivars),
        rhs,
        op=Operation.ADD if loops != result_indices else None,
    )
    for index in reversed(loops):
        stmt = ForAll(ivars[index], stmt)
    return stmt


def emitted(terms, formats, result_indices, result_format, options, **kwargs):
    return legacy_generated_cpp(
        program(terms, formats, result_indices, result_format, **kwargs),
        tuple(EXTENTS[index] for index in result_indices),
        tuple(
            (tuple(EXTENTS[index] for index in term), torch.float64) for term in terms
        ),
        compile_options=options,
    )


def operands(terms, extents, seed, empty: Sequence[int] = ()):
    """Dense operands; a sparse one stores about two thirds of its cells, and some
    rows of every operand of rank two or more store nothing."""

    generator = torch.Generator().manual_seed(seed)
    dense = []
    for position, term in enumerate(terms):
        shape = tuple(extents[index] for index in term)
        values = 0.5 + torch.rand(shape, generator=generator, dtype=torch.float64)
        keep = torch.rand(shape, generator=generator) < 0.65
        if len(shape) > 1:
            rows = torch.rand(shape[0], generator=generator) < 0.6
            keep = keep & rows.reshape((-1,) + (1,) * (len(shape) - 1))
        if position in empty:
            keep = torch.zeros(shape, dtype=torch.bool)
        dense.append(values * keep)
    return dense


def reference(expression, terms, dense, loops, result_indices):
    """``expression`` over the operands broadcast to every loop, reduced to the result."""

    def broadcast(term, tensor):
        # The tensor's modes in loop order, with an extent-1 mode for each loop the
        # term lacks.
        tensor = tensor.permute([term.index(index) for index in loops if index in term])
        kept = iter(tensor.shape)
        return tensor.reshape([next(kept) if index in term else 1 for index in loops])

    operands = [broadcast(t, d) for t, d in zip(terms, dense)]
    total = expression(operands)
    total = total.expand([max(x.shape[n] for x in operands) for n in range(len(loops))])
    reduced = [n for n, index in enumerate(loops) if index not in result_indices]
    if reduced:
        total = total.sum(dim=reduced)
    order = [index for index in loops if index in result_indices]
    return total.permute([order.index(index) for index in result_indices])


def computed(terms, formats, result_indices, result_format, dense, extents, **kwargs):
    return lower_and_exec_cin(
        program(terms, formats, result_indices, result_format, **kwargs),
        tuple(extents[index] for index in result_indices),
        *(stored(d, f, name) for d, f, name in zip(dense, formats, "ABD")),
    )


def _sum(tensors):
    total = tensors[0]
    for tensor in tensors[1:]:
        total = total + tensor
    return total


@pytest.mark.parametrize("extents", [EXTENTS, LARGE], ids=["small", "large"])
@pytest.mark.parametrize(("terms", "formats", "result_indices", "result_format"), MISSING)
def test_a_sum_with_an_addend_missing_a_loop_variable_is_computed(
    terms, formats, result_indices, result_format, extents
):
    dense = operands(terms, extents, seed=7)
    result = computed(terms, formats, result_indices, result_format, dense, extents)
    expected = reference(_sum, terms, dense, result_indices, result_indices)
    torch.testing.assert_close(logical_dense(result), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("empty", [(0,), (1,), (0, 1)], ids=["A", "x", "both"])
@pytest.mark.parametrize(
    ("terms", "formats", "result_format"),
    [(("ij", "j"), ("ss", "s"), "ss"), (("ij", "j"), ("ds", "s"), "ds")],
)
def test_an_addend_that_stores_nothing(terms, formats, result_format, empty):
    dense = operands(terms, EXTENTS, seed=3, empty=empty)
    result = computed(terms, formats, "ij", result_format, dense, EXTENTS)
    expected = reference(_sum, terms, dense, "ij", "ij")
    torch.testing.assert_close(logical_dense(result), expected, rtol=1e-12, atol=1e-12)


def test_a_sparse_result_stores_the_broadcast_addends_coordinates_in_every_row():
    """A stored ``x[j]`` is added at every ``i``, so the compressed result stores
    column ``j`` in every row, the rows ``A`` stores nothing in included."""

    a = torch.zeros((3, 4), dtype=torch.float64)
    a[1, 2] = 5.0
    x = torch.tensor([0.0, 1.0, 0.0, 2.0], dtype=torch.float64)
    result = lower_and_exec_cin(
        program(("ij", "j"), ("ss", "s"), "ij", "ss"),
        (3, 4),
        stored(a, "ss", "A"),
        stored(x, "s", "B"),
    )
    pos, crd = (array.tolist() for array in result.storage.index.mode_indices[1])
    assert result.storage.index.mode_indices[0][1].tolist() == [0, 1, 2]
    assert pos == [0, 2, 5, 7]
    assert crd == [1, 3, 1, 2, 3, 1, 3]


@pytest.mark.parametrize(
    ("terms", "formats", "result_indices", "loops"),
    [
        (("ij", "j"), ("ss", "s"), "j", "ij"),
        (("ij", "i"), ("ds", "d"), "i", "ij"),
        (("ij", "j"), ("ds", "s"), "i", "ij"),
    ],
)
def test_a_reduction_adds_the_constant_addend_once_per_reduced_coordinate(
    terms, formats, result_indices, loops
):
    """``c[j] = sum_i (A[i,j] + x[j])`` is ``sum_i A[i,j] + n * x[j]``."""

    dense = operands(terms, EXTENTS, seed=5)
    result = computed(
        terms, formats, result_indices, "d", dense, EXTENTS, loops=loops
    )
    expected = reference(_sum, terms, dense, loops, result_indices)
    torch.testing.assert_close(logical_dense(result), expected, rtol=1e-12, atol=1e-12)


# (operand names, operand indices, operand formats, result format, expression)
PRODUCTS_IN_SUMS: Sequence[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, str]] = [
    ("AxB", ("ij", "j", "ij"), ("ss", "d", "ss"), "ss", "A * x + B"),
    ("AxB", ("ij", "j", "ij"), ("ds", "s", "ds"), "ds", "A * x + B"),
    ("AxB", ("ij", "i", "ij"), ("ss", "s", "ds"), "dd", "A * x + B"),
    ("AxB", ("ij", "j", "ij"), ("ss", "s", "ss"), "ss", "(A + x) * B"),
    ("xAy", ("j", "ij", "j"), ("s", "ss", "d"), "ss", "x * (A + y)"),
]


class _Term:
    """An expression over CIN accesses written with Python's ``+`` and ``*``."""

    def __init__(self, expr):
        self.expr = expr

    def __add__(self, other):
        return _Term(BinaryOp(Operation.ADD, self.expr, other.expr))

    def __mul__(self, other):
        return _Term(BinaryOp(Operation.MUL, self.expr, other.expr))


@pytest.mark.parametrize(
    ("names", "terms", "formats", "result_format", "text"), PRODUCTS_IN_SUMS
)
def test_a_product_with_a_broadcast_factor_inside_a_sum(
    names, terms, formats, result_format, text
):
    """A factor without the loop's variable is kept at every lattice point: dropping it
    zeroed ``A * x`` wherever ``B`` stored nothing in the row."""

    ivars = {index: IndexVar(index) for index in "ij"}
    accesses = {
        name: _Term(access(tensor, fmt, term, ivars))
        for name, tensor, fmt, term in zip(names, "ABD", formats, terms)
    }
    rhs = eval(text, {}, accesses).expr
    stmt = ForAll(
        ivars["i"],
        ForAll(ivars["j"], TensorAssign(access("C", result_format, "ij", ivars), rhs)),
    )
    dense = operands(terms, EXTENTS, seed=11)
    result = lower_and_exec_cin(
        stmt,
        (EXTENTS["i"], EXTENTS["j"]),
        *(stored(d, f, name) for d, f, name in zip(dense, formats, "ABD")),
    )
    expected = reference(
        lambda tensors: eval(text, {}, dict(zip(names, tensors))), terms, dense, "ij", "ij"
    )
    torch.testing.assert_close(logical_dense(result), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize(("terms", "formats", "result_indices", "result_format"), MISSING)
def test_every_route_lowers_the_sum(terms, formats, result_indices, result_format, route):
    source = emitted(terms, formats, result_indices, result_format, ROUTES[route])
    assert "evaluate(" in source


def test_a_loop_bounded_by_a_sparse_level_declares_its_extent():
    """Where every tensor indexed by the loop's variable is sparse along it, the loop
    over the whole extent reads the extent from the shape the kernel is called with."""

    source = emitted(("ij", "j"), ("ss", "s"), "ij", "ss", ROUTES["as given"])
    assert "int64_t C0_size = result_shape[0];" in source
    assert "i < C0_size" in source


def test_an_index_only_the_result_has_declares_its_extent():
    """``C[i,j] = x[j]`` with ``C`` compressed along ``i``: its loop runs to the
    result's extent, which is now declared (the kernel named an undeclared variable)."""

    ivars = {index: IndexVar(index) for index in "ij"}
    stmt = ForAll(
        ivars["i"],
        ForAll(
            ivars["j"],
            TensorAssign(access("C", "ss", "ij", ivars), access("A", "d", "j", ivars)),
        ),
    )
    source = legacy_generated_cpp(
        stmt,
        (EXTENTS["i"], EXTENTS["j"]),
        (((EXTENTS["j"],), torch.float64),),
        compile_options=ROUTES["as given"],
    )
    assert "int64_t C0_size = result_shape[0];" in source
    x = torch.tensor([0.0, 1.5, 0.0, 2.5], dtype=torch.float64)
    result = lower_and_exec_cin(stmt, (3, 4), stored(x, "d", "A"))
    torch.testing.assert_close(logical_dense(result), x.expand(3, 4))


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_product_with_a_factor_missing_a_loop_variable_still_lowers(route):
    source = emitted(
        ("ij", "j"), ("ds", "d"), "ij", "ds", ROUTES[route], operation=Operation.MUL
    )
    assert "A_val[pA1] * " in source

