"""``scorch.einsum`` takes every form ``torch.einsum`` takes and broadcasts as it does.

``scorch._core.broadcasting`` writes a call in the compiler's form: an explicit expression of
letters whose labels do not broadcast.  A broadcast mode is squeezed where that moves no
value (a strided or COO torch tensor, an STensor mode at a dense level or at a level of a
leading coordinate run that keeps another level) and otherwise takes a label of its own.

The first part checks the rewrite without building a kernel, each form against
``torch.einsum`` on the same tensors.  The second computes, with sparse operands of every
kind, results in several formats (each call names its result format), against
``torch.einsum`` on dense float64 copies; then gradients, ``compile_only`` and the
refusals that remain.
"""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple

import pytest
import torch

import scorch
from scorch._core import broadcasting
from scorch.exceptions import (
    EinsumFormError,
    EinsumLabelSpaceError,
    IndexExtentMismatchError,
    OperandRankMismatchError,
    defect_code,
)
from scorch._core.layout import TensorSpec
from scorch._core.stensor import STensor
from tests.test_scorch.level_array_support import logical_dense, stored

F64 = torch.float64


def _random(shape: Sequence[int], density: float = 0.5, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    values = torch.rand(tuple(shape), generator=g, dtype=F64) + 0.5
    return values * (torch.rand(tuple(shape), generator=g) < density)


def _as_kind(dense: torch.Tensor, kind: str, name: str = "T") -> Any:
    """``dense`` as an operand of ``kind``: "torch" (strided), "coo" / "csr" (torch
    sparse), or an STensor format, optionally ``"fmt@order"`` with a mode order."""

    if kind == "torch":
        return dense.clone()
    if kind == "coo":
        return dense.to_sparse()
    if kind == "csr":
        return dense.to_sparse_csr()
    fmt, _, order = kind.partition("@")
    mode_order = [int(c) for c in order] if order else None
    return stored(dense, fmt.replace(",", ""), name, mode_order)


def _dense(result: Any) -> torch.Tensor:
    if isinstance(result, STensor):
        return logical_dense(result)
    if result.layout != torch.strided:
        result = result.to_dense()
    return result.to(F64)


# -- the forms, without a kernel ---------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "shapes", "written"),
    [
        ("ij,jk->ik", [(2, 3), (3, 4)], "ij,jk->ik"),
        ("ij,jk", [(2, 3), (3, 4)], "ij,jk->ik"),
        ("ba", [(2, 3)], "ba->ab"),
        ("zA", [(2, 3)], "zA->Az"),
        ("ij,ij", [(2, 3), (2, 3)], "ij,ij->"),
        ("i j , j k -> i k", [(2, 3), (3, 4)], "ij,jk->ik"),
        ("...ij,jk->...ik", [(5, 2, 3), (3, 4)], "Aij,jk->Aik"),
        ("...ij", [(5, 6, 2, 3)], "ABij->ABij"),
        ("...ij->ij", [(5, 2, 3)], "Aij->ij"),
        ("i...j->j...i", [(2, 5, 6, 3)], "iABj->jABi"),
        ("...i,...i->...i", [(1, 3), (4, 5, 3)], "Bi,ABi->ABi"),
        ("...ij,...jk", [(2, 1, 3, 4), (5, 4, 6)], "ABij,Bjk->ABik"),
        ("ij->...ij", [(2, 3)], "ij->ij"),
        ("...,...->...", [(2, 3), (3,)], "AB,B->AB"),
        ("aAbB,Bc", [(1, 2, 3, 4), (4, 5)], "aAbB,Bc->Aabc"),
    ],
)
def test_each_form_is_written_explicitly_as_torch_reads_it(expression, shapes, written):
    assert broadcasting.explicit_expression(expression, [len(s) for s in shapes]) == written
    tensors = [_random(shape, 1.0, seed) for seed, shape in enumerate(shapes)]
    expected = torch.einsum(expression, *tensors)
    got = torch.einsum(written, *tensors)
    assert got.shape == expected.shape
    torch.testing.assert_close(got, expected)


def test_the_sublist_form_reads_integers_in_torchs_subscript_order():
    a, b = _random((2, 3), 1.0), _random((3, 4), 1.0, 1)
    text, operands = broadcasting.string_form(a, ([0, 1], b, [1, 2], [0, 2]))
    assert text == "AB,BC->AC" and operands[0] is a and operands[1] is b
    text, _ = broadcasting.string_form(a, ([27, 3],))
    assert text == "bD"
    assert broadcasting.explicit_expression("bD", [2]) == "bD->Db"
    torch.testing.assert_close(torch.einsum("bD->Db", a), torch.einsum(a, [27, 3]))
    x = _random((5, 2, 3), 1.0)
    text, _ = broadcasting.string_form(x, ([..., 0, 1], b, [1, 2], [..., 0, 2]))
    assert text == "...AB,BC->...AC"


@pytest.mark.parametrize(
    ("call", "code"),
    [
        (lambda: broadcasting.explicit_expression("......", [2]), "einsum_ellipsis_invalid"),
        (lambda: broadcasting.explicit_expression("i.j->ij", [2]), "einsum_ellipsis_invalid"),
        (lambda: broadcasting.explicit_expression("ij->i->j", [2]), "einsum_expression_invalid"),
        (lambda: broadcasting.string_form(torch.ones(2), ([52],)), "einsum_sublist_invalid"),
        (lambda: broadcasting.string_form(torch.ones(2), ([-1],)), "einsum_sublist_invalid"),
        (lambda: broadcasting.string_form(torch.ones(2), ([True],)), "einsum_sublist_invalid"),
        (lambda: broadcasting.string_form(torch.ones(2), ("ab",)), "einsum_sublist_invalid"),
    ],
)
def test_what_torch_refuses_is_refused_with_a_code(call, code):
    with pytest.raises(EinsumFormError) as caught:
        call()
    assert defect_code(caught.value) == code


def test_an_ellipsis_longer_than_the_operand_is_refused():
    with pytest.raises(OperandRankMismatchError):
        broadcasting.explicit_expression("...ijk", [2])


# -- which broadcast modes are squeezed --------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "shape", "written", "squeezed_shape"),
    [
        # Squeezed: no value moves.
        ("torch", (1, 6), "ij,j->ij", (6,)),
        ("coo", (1, 6), "ij,j->ij", (6,)),
        ("d,s", (1, 6), "ij,j->ij", (6,)),
        ("o,o", (1, 6), "ij,j->ij", (6,)),
        ("o,o", (5, 1), "ij,i->ij", (5,)),
        ("d,d", (5, 1), "ij,i->ij", (5,)),
        # A label of its own: squeezing would move values.
        ("csr", (1, 6), "ij,Aj->ij", (1, 6)),
        ("d,s", (5, 1), "ij,iA->ij", (5, 1)),
        ("s,s", (1, 6), "ij,Aj->ij", (1, 6)),
        # Mode order [1, 0]: the broadcast mode 1 is stored at level 0.
        ("d,s@10", (5, 1), "ij,i->ij", (5,)),
        ("s,d@10", (5, 1), "ij,iA->ij", (5, 1)),
    ],
)
def test_a_broadcast_mode_is_squeezed_only_where_no_value_moves(
    kind, shape, written, squeezed_shape
):
    operand = _as_kind(_random(shape, 1.0), kind)
    a = _as_kind(_random((5, 6)), "d,s")
    expression, (first, second) = broadcasting.broadcast("ij,ij->ij", (a, operand))
    assert expression == written and first is a
    shape_of = second.logical_shape if isinstance(second, STensor) else second.shape
    assert tuple(shape_of) == squeezed_shape


def test_a_coordinate_run_keeps_one_level():
    operand = _as_kind(_random((1, 1), 1.0), "o,o")
    a = _as_kind(_random((5, 6)), "d,s")
    expression, (_, second) = broadcasting.broadcast("ij,ij->ij", (a, operand))
    # Mode 0's level is dropped; mode 1 keeps the run's last level, under a label of
    # its own.
    assert expression == "ij,A->ij"
    assert tuple(second.logical_shape) == (1,) and str(second.format) == "o"


def test_a_compile_only_spec_is_squeezed_as_its_stensor_is():
    spec = TensorSpec("d,s", (1, 6), dtype=F64)
    a = TensorSpec("d,s", (5, 6), dtype=F64)
    expression, (_, second) = broadcasting.broadcast("ij,ij->ij", (a, spec))
    assert expression == "ij,j->ij"
    assert tuple(second.metadata.layout.logical_shape) == (6,)
    assert str(second.metadata.layout.format) == "s"


def test_extents_that_do_not_broadcast_are_left_for_the_checks_to_refuse():
    a, b = _as_kind(_random((5, 6)), "d,s"), _random((5, 4))
    assert broadcasting.broadcast("ij,ij->ij", (a, b)) == ("ij,ij->ij", (a, b))


def test_too_few_unused_letters_is_refused_with_a_code():
    # "ab" broadcasts in a torch CSR operand, which needs a label of its own; the third
    # operand's 50 modes of extent 1 use every other letter.
    rest = "".join(c for c in broadcasting.SUBSCRIPTS if c not in "ab")
    operands = (
        _as_kind(_random((5, 6)), "d,s"),
        _as_kind(_random((1, 6), 1.0), "csr"),
        torch.ones((1,) * len(rest), dtype=F64),
    )
    with pytest.raises(EinsumLabelSpaceError) as caught:
        broadcasting.broadcast(f"ab,ab,{rest}->ab", operands)
    assert defect_code(caught.value) == "einsum_label_space_exhausted"


# -- computed, against torch.einsum ------------------------------------------------------

# (expression, operand shapes, operand kinds, result formats)
_GRID: List[Tuple[str, Sequence[Tuple[int, ...]], Sequence[str], Sequence[str]]] = [
    ("ij,ij->ij", [(5, 6), (1, 6)], ["d,s", "torch"], ["d,s", "d,d", "s,s"]),
    ("ij,ij->ij", [(5, 6), (5, 1)], ["d,s", "torch"], ["d,s", "d,d"]),
    ("ij,ij->ij", [(5, 6), (1, 6)], ["o,o", "coo"], ["o,o", "d,d", "d,s"]),
    ("ij,ij->ij", [(5, 6), (1, 6)], ["d,s", "csr"], ["d,s", "d,d"]),
    ("ij,ij->ij", [(5, 1), (5, 6)], ["d,s", "d,s"], ["d,s", "d,d"]),
    ("ij,ij->ij", [(5, 1), (1, 6)], ["o,o", "torch"], ["d,d", "s,s"]),
    ("ij,ij->ij", [(5, 6), (1, 1)], ["d,s@10", "torch"], ["d,s", "d,d"]),
    ("ij,jk->ik", [(5, 1), (6, 4)], ["d,s", "torch"], ["d,d", "d,s"]),
    ("ijk,ijk->ijk", [(4, 5, 6), (1, 5, 1)], ["o,o,o", "torch"], ["o,o,o", "d,d,d"]),
    ("ijk,ijk->ik", [(4, 5, 6), (4, 1, 6)], ["d,s,s", "o,o,o"], ["d,d", "d,s"]),
    ("ijk,jr,kr->ir", [(4, 5, 6), (5, 3), (1, 3)], ["o,o,o", "torch", "torch"], ["d,d"]),
    ("ij,jk,ik->ik", [(1, 6), (6, 1), (5, 3)], ["torch", "torch", "d,s"], ["d,s", "d,d"]),
    ("...ij,jk->...ik", [(3, 5, 6), (6, 4)], ["o,o,o", "torch"], ["d,d,d", "o,o,o"]),
    ("...ij,...jk->...ik", [(3, 5, 6), (1, 6, 4)], ["o,o,o", "torch"], ["d,d,d"]),
    ("...ij->ij", [(3, 5, 6)], ["d,s,s"], ["d,d", "d,s"]),
    ("ij,jk", [(5, 6), (6, 4)], ["d,s", "torch"], ["d,d", "d,s"]),
    ("ij,ij->ij", [(5, 1), (5, 0)], ["d,s", "torch"], ["d,d"]),
]


def _grid_cases():
    for expression, shapes, kinds, formats in _GRID:
        for fmt in formats:
            yield pytest.param(
                expression, shapes, kinds, fmt, id=f"{expression}|{'+'.join(kinds)}|{fmt}"
            )


@pytest.mark.parametrize(("expression", "shapes", "kinds", "result_format"), list(_grid_cases()))
def test_broadcast_products_match_torch(expression, shapes, kinds, result_format):
    dense = [_random(shape, 0.5, seed) for seed, shape in enumerate(shapes)]
    operands = [_as_kind(d, kind, f"T{n}") for n, (d, kind) in enumerate(zip(dense, kinds))]
    result = scorch.einsum(expression, *operands, format=result_format)
    expected = torch.einsum(expression, *dense)
    got = _dense(result)
    assert tuple(got.shape) == tuple(expected.shape)
    torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)


def test_the_sublist_and_list_forms_reach_the_compiler():
    a, b = _random((5, 6)), _random((6, 4), 1.0, 1)
    sa = _as_kind(a, "d,s")
    torch.testing.assert_close(
        _dense(scorch.einsum(sa, [0, 1], b, [1, 2], [0, 2])), a @ b, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        _dense(scorch.einsum("ij,jk->ik", [sa, b], format="d,d")), a @ b, rtol=1e-12, atol=1e-12
    )
    x = _random((3, 5, 6))
    sx = _as_kind(x, "o,o,o")
    torch.testing.assert_close(
        _dense(scorch.einsum(sx, [..., 0, 1], b, [1, 2])),
        torch.einsum(x, [..., 0, 1], b, [1, 2]),
        rtol=1e-12,
        atol=1e-12,
    )


def test_dense_operands_with_a_result_keyword_broadcast_as_torch_does():
    a, row = _random((5, 6), 1.0), _random((1, 6), 1.0, 1)
    result = scorch.einsum("ij,ij->ij", a, row, format="d,d")
    assert isinstance(result, STensor)
    torch.testing.assert_close(_dense(result), a * row)
    result = scorch.einsum("...j,...j", a, row, format="d")
    torch.testing.assert_close(_dense(result), torch.einsum("...j,...j", a, row))


def test_compile_only_broadcasts_its_specs():
    a = TensorSpec("d,s", (5, 6), dtype=F64)
    row = TensorSpec("d,d", (1, 6), dtype=F64)
    spec = scorch.einsum("ij,ij->ij", a, row, compile_only=True, format="d,s")
    assert tuple(spec.metadata.layout.logical_shape) == (5, 6)


# -- gradients ---------------------------------------------------------------------------


def _loss(result: Any, weights: torch.Tensor) -> torch.Tensor:
    if isinstance(result, STensor):
        result = result.to_torch(in_place=False)
    if result.layout != torch.strided:
        result = result.to_dense()
    return (result * weights).sum()


@pytest.mark.parametrize("kind", ["torch", "coo", "csr", "d,d", "d,s", "o,o"])
@pytest.mark.parametrize("shape", [(1, 6), (5, 1)])
def test_the_gradient_of_a_broadcast_operand_sums_over_its_broadcast_modes(kind, shape):
    """Each route (a view, a squeezed COO tensor, a squeezed STensor, a label of its
    own) gives the gradient the operand gets from torch on dense copies: everywhere for
    a torch operand and a dense STensor, at the stored coordinates for a sparse STensor.
    The result is dense, so a torch sparse operand's gradient is its whole gradient."""

    a = _random((5, 6), 0.6)
    small = _random(shape, 0.7, 1)
    weights = _random((5, 6), 1.0, 2)
    operand = _as_kind(small, kind)
    operand.requires_grad_(True)
    sa = _as_kind(a, "d,s")
    _loss(scorch.einsum("ij,ij->ij", sa, operand, format="d,d"), weights).backward()
    reference = small.clone().requires_grad_(True)
    (a * reference * weights).sum().backward()
    expected = reference.grad
    if isinstance(operand, STensor) and not operand.format.is_dense():
        expected = expected * (small != 0)
    torch.testing.assert_close(_dense(operand.grad), expected, rtol=1e-12, atol=1e-12)


def test_gradients_through_an_ellipsis_and_an_implicit_result():
    x = _random((3, 5, 6), 0.4)
    b = _random((6, 2), 1.0, 1).requires_grad_(True)
    reference = b.detach().clone().requires_grad_(True)
    out = scorch.einsum("...ij,jk", _as_kind(x, "o,o,o"), b, format="d,d,d")
    (_dense(out) ** 2).sum().backward()
    (torch.einsum("...ij,jk", x, reference) ** 2).sum().backward()
    torch.testing.assert_close(b.grad, reference.grad, rtol=1e-12, atol=1e-12)


# -- the refusals that remain ------------------------------------------------------------


def test_extents_that_do_not_broadcast_are_refused_with_their_code():
    a, b = _as_kind(_random((5, 6)), "d,s"), _random((5, 4))
    with pytest.raises(IndexExtentMismatchError) as caught:
        scorch.einsum("ij,ij->ij", a, b, format="d,d")
    assert defect_code(caught.value) == "einsum_index_extent_mismatch"


@pytest.mark.parametrize(
    ("expression", "code"),
    [("i..j->ij", "einsum_ellipsis_invalid"), ("ij->i->j", "einsum_expression_invalid")],
)
def test_a_form_torch_refuses_is_refused_by_the_compiler_path(expression, code):
    with pytest.raises(EinsumFormError) as caught:
        scorch.einsum(expression, _as_kind(_random((5, 6)), "d,s"))
    assert defect_code(caught.value) == code


def test_a_call_already_in_the_compilers_form_is_not_rewritten():
    a, b = _as_kind(_random((5, 6)), "d,s"), _random((6, 4))
    assert broadcasting.normalized_call("ij,jk->ik", (a, b)) is None

