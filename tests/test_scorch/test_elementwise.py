"""Element-wise arithmetic with torch's broadcasting (``scorch._core.elementwise``).

Each result is checked against torch on dense float64 copies of the operands, whose
stored values are positive (0.5 to 1.5), so no sum cancels to an explicit zero.

1. Sums (``add``, ``sub``, ``rsub`` and the operators): every way an operand broadcasts
   (a missing leading mode, a mode of extent 1 against ``n``, extent 1 against extent 1),
   with operands of every kind -- STensors in dense, compressed and coordinate formats
   and mode orders, torch strided, COO, CSR and CSC tensors, numbers and 0-d tensors --
   into the default result and into results the call names (``format=``,
   ``output_mode_order=``).
2. Products (``mul``), the maps of stored values (a number or 0-d factor or divisor,
   ``neg``), and the value dtype (torch's promotion).
3. The result's type and format: an STensor operand's, or torch's layout for a call with
   torch operands only.
4. Gradients: backward against torch's on dense copies, ``gradcheck`` and
   ``gradgradcheck`` with forward mode.
5. ``add_``, ``sub_``, ``mul_`` and ``div_``.
6. The refusals, each with its code.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import pytest
import torch
import torch.autograd.forward_ad as fwad

import scorch
from scorch.exceptions import (
    BroadcastShapeError,
    DivisorNotScalarError,
    ElementwiseAlphaError,
    ElementwiseLayoutError,
    ElementwiseOperandTypeError,
    ElementwiseOutError,
    InplaceDtypeError,
    InplaceLeafError,
    KeywordArgumentError,
    SparseDivisorError,
    STensorForwardTangentError,
    TensorValidationError,
    UnsupportedDtypePromotionError,
    defect_code,
)
from scorch._core import elementwise
from scorch._core.stensor import STensor
from tests.test_scorch.level_array_support import logical_dense, stored

F64 = torch.float64
EXACT = {"rtol": 1e-12, "atol": 1e-12}


def _random(shape: Sequence[int], density: float = 0.5, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    values = torch.rand(tuple(shape), generator=g, dtype=F64) + 0.5
    return values * (torch.rand(tuple(shape), generator=g) < density)


def _operand(dense: torch.Tensor, kind: str, name: str = "T") -> Any:
    """``dense`` as an operand of ``kind``: "torch" (strided), "coo", "csr", "csc", or an
    STensor format (``"d,s"``), optionally ``"fmt@order"`` with a mode order."""

    if kind == "torch":
        return dense.clone()
    if kind == "coo":
        return dense.to_sparse().coalesce()
    if kind == "csr":
        return dense.to_sparse_csr()
    if kind == "csc":
        return dense.to_sparse_csc()
    fmt, _, order = kind.partition("@")
    mode_order = [int(c) for c in order] if order else None
    return stored(dense, fmt.replace(",", ""), name, mode_order)


def _leaf(x: Any) -> Any:
    """``x`` with values that require grad."""

    x.requires_grad_(True)
    return x


def _shape(x: Any) -> Tuple[int, ...]:
    return tuple(x.logical_shape) if isinstance(x, STensor) else tuple(x.shape)


def _dense(x: Any) -> torch.Tensor:
    """A result as a dense float64 tensor in logical mode order."""

    if isinstance(x, STensor):
        if not _shape(x):
            return x._storage._value.reshape(()).to(F64)
        return logical_dense(x)
    if x.layout is not torch.strided:
        x = x.to_dense()
    return x.to(F64)


def _stored_at(dense: torch.Tensor, kind: str) -> torch.Tensor:
    """Where an operand of ``kind`` takes a gradient: everywhere, or for a sparse
    STensor at its stored coordinates."""

    if kind in ("torch", "coo", "csr", "csc") or set(kind.split("@")[0]) <= {"d", ","}:
        return torch.ones_like(dense)
    return (dense != 0).to(F64)


# --------------------------------------------------------------------------------------
# 1. Sums
# --------------------------------------------------------------------------------------

# (shape of a, kind of a, shape of b, kind of b); a or b is an STensor in each.
_SUMS: List[Tuple[Tuple[int, ...], str, Tuple[int, ...], str]] = [
    ((5, 6), "d,s", (5, 6), "d,s"),
    ((5, 6), "d,s", (5, 6), "s,s"),
    ((5, 6), "o,o", (5, 6), "d,d"),
    ((5, 6), "d,s@10", (5, 6), "d,s"),
    ((5, 6), "d,s", (5, 6), "csc"),
    ((5, 6), "s,s", (5, 6), "coo"),
    ((5, 6), "d,s", (6,), "torch"),
    ((5, 6), "d,s", (6,), "s"),
    ((5, 6), "o,o", (6,), "coo"),
    ((5, 6), "s,s", (1, 6), "d,s"),
    ((5, 6), "d,s", (5, 1), "d,s"),
    ((5, 6), "o,o", (5, 1), "o,o"),
    ((5, 6), "s,d@10", (5, 1), "csr"),
    ((5, 6), "d,s", (1, 1), "s,s"),
    ((5, 1), "d,s", (1, 6), "s,s"),
    ((5, 1), "torch", (1, 6), "d,s"),
    ((6,), "s", (5, 6), "o,o"),
    ((3, 5, 6), "d,s,s", (5, 6), "d,s"),
    ((3, 5, 6), "o,o,o", (3, 1, 6), "torch"),
    ((5, 6), "d,s", (3, 5, 6), "o,o,o"),
    ((3, 1, 6), "s,s,s", (5, 1), "d,s"),
]
_FORMATS = {
    1: ["d", "s"],
    2: ["d,d", "d,s", "s,s", "o,o"],
    3: ["d,d,d", "d,s,s", "o,o,o"],
}


def _sum_ids(case):
    shape_a, kind_a, shape_b, kind_b = case
    return f"{kind_a}{list(shape_a)}+{kind_b}{list(shape_b)}"


@pytest.mark.parametrize("case", _SUMS, ids=[_sum_ids(c) for c in _SUMS])
def test_a_sum_broadcasts_as_torch_does_into_each_result_format(case):
    shape_a, kind_a, shape_b, kind_b = case
    da, db = _random(shape_a, 0.5, 1), _random(shape_b, 0.5, 2)
    a, b = _operand(da, kind_a, "A"), _operand(db, kind_b, "B")
    expected = da + db
    rank = expected.dim()
    calls: List[Dict[str, Any]] = [{}] + [{"format": f} for f in _FORMATS[rank]]
    calls.append({"output_mode_order": list(reversed(range(rank)))})
    for kwargs in calls:
        got = elementwise.add(a, b, **kwargs)
        assert isinstance(got, STensor), kwargs
        assert _shape(got) == tuple(expected.shape), kwargs
        torch.testing.assert_close(_dense(got), expected, **EXACT, msg=str(kwargs))
        if "format" in kwargs:
            assert str(got.format) == kwargs["format"]
        if "output_mode_order" in kwargs:
            assert list(got.mode_order) == kwargs["output_mode_order"]
    sparse_format = _FORMATS[rank][-1]
    got = elementwise.sub(a, b, alpha=2.5, format=sparse_format)
    torch.testing.assert_close(_dense(got), da - 2.5 * db, **EXACT)
    got = elementwise.rsub(a, b, alpha=0.5)
    torch.testing.assert_close(_dense(got), db - 0.5 * da, **EXACT)


def test_the_operators_are_the_functions():
    da, db = _random((5, 6), 0.5, 1), _random((6,), 0.5, 2)
    a, b = _operand(da, "d,s", "A"), _operand(db, "s", "B")
    torch.testing.assert_close(_dense(a + b), da + db, **EXACT)
    torch.testing.assert_close(_dense(b + a), da + db, **EXACT)
    torch.testing.assert_close(_dense(a - b), da - db, **EXACT)
    torch.testing.assert_close(_dense(b - a), db - da, **EXACT)
    torch.testing.assert_close(_dense(a.add(b, alpha=3)), da + 3 * db, **EXACT)
    torch.testing.assert_close(_dense(a.sub(b, alpha=3)), da - 3 * db, **EXACT)
    torch.testing.assert_close(_dense(a.subtract(b)), da - db, **EXACT)
    torch.testing.assert_close(_dense(elementwise.subtract(a, b)), da - db, **EXACT)
    # A torch tensor on the left: torch's operator defers to the STensor's.
    x = _random((6,), 1.0, 3)
    torch.testing.assert_close(_dense(x + a), da + x, **EXACT)
    torch.testing.assert_close(_dense(x - a), x - da, **EXACT)


def test_augmented_assignment_rebinds_to_a_new_tensor():
    da, db = _random((5, 6), 0.5, 1), _random((5, 6), 0.5, 2)
    a, b = _operand(da, "d,s", "A"), _operand(db, "d,s", "B")
    original = a
    a += b
    assert a is not original
    torch.testing.assert_close(_dense(original), da, **EXACT)
    torch.testing.assert_close(_dense(a), da + db, **EXACT)


def _index_buffers(tensor: STensor) -> set:
    """Every distinct storage an STensor's index arrays sit in."""

    return {
        array.untyped_storage().data_ptr()
        for level in tensor._storage._mode_indices
        for array in level
    }


@pytest.mark.parametrize("case", ["same shape", "row", "broadcast_to", "alpha"])
@pytest.mark.parametrize("fmt", ["d,s", "s,s", "o,o", "s,d"])
def test_a_sums_index_arrays_are_its_own(fmt, case):
    """A sum's result adopts the index arrays its generated kernel allocated
    (``_wrap_generated_result``), which is sound only while none of them is an
    operand's: a write through one would reach the other."""

    a = _operand(_random((5, 6), 0.4, 11), fmt)
    b = _operand(_random((5, 6), 0.4, 12), fmt)
    row = _operand(_random((1, 6), 0.6, 13), fmt)
    if case == "same shape":
        result = a + b
    elif case == "row":
        result = a - row
    elif case == "broadcast_to":
        result = elementwise.broadcast_to(row, (5, 6))
    else:
        result = elementwise.add(a, b, alpha=2)
    assert isinstance(result, STensor)
    operands = _index_buffers(a) | _index_buffers(b) | _index_buffers(row)
    assert not _index_buffers(result) & operands


@pytest.mark.parametrize("kind", ["d,s", "s,s", "o,o", "d,d", "d,s@10"])
def test_a_number_or_a_0d_tensor_is_added_at_every_coordinate(kind):
    d = _random((5, 6), 0.5, 4)
    a = _operand(d, kind, "A")
    for other in (
        2.5,
        3,
        torch.tensor(1.5, dtype=F64),
        scorch.from_torch(torch.tensor(0.25, dtype=F64)),
    ):
        value = float(other) if not isinstance(other, STensor) else 0.25
        torch.testing.assert_close(_dense(a + other), d + value, **EXACT)
        torch.testing.assert_close(_dense(other + a), d + value, **EXACT)
        torch.testing.assert_close(_dense(a - other), d - value, **EXACT)
        torch.testing.assert_close(_dense(other - a), value - d, **EXACT)
        torch.testing.assert_close(
            _dense(elementwise.add(a, other, alpha=-2)), d - 2 * value, **EXACT
        )
    result = a + 1.0
    # A sum with a number stores every coordinate; the format is the operand's.
    assert str(result.format) == str(a.format)
    assert list(result.mode_order) == list(a.mode_order)


def test_two_rank_0_operands_sum_to_a_rank_0_result():
    a = scorch.from_torch(torch.tensor(1.5, dtype=F64))
    got = a + torch.tensor(2.0, dtype=F64)
    assert isinstance(got, STensor) and _shape(got) == ()
    torch.testing.assert_close(_dense(got), torch.tensor(3.5, dtype=F64))
    got = elementwise.sub(a, 0.5, alpha=3)
    torch.testing.assert_close(_dense(got), torch.tensor(0.0, dtype=F64))


@pytest.mark.parametrize(
    ("kind_a", "kind_b", "format", "order"),
    [
        # Two STensors of one shape: the left operand's format and mode order, as ``+``.
        ("d,s", "s,s", "d,s", [0, 1]),
        ("s,s", "d,s", "s,s", [0, 1]),
        ("d,s@10", "d,s", "d,s", [1, 0]),
        ("o,o", "d,d", "o,o", [0, 1]),
        # The first operand of the result's shape, a torch one read in its own format.
        ("torch", "d,s", "d,d", [0, 1]),
        ("csc", "s,s", "d,s", [1, 0]),
        ("coo", "d,s", "o,o", [0, 1]),
    ],
)
def test_the_default_result_is_the_first_operand_of_the_results_shape(
    kind_a, kind_b, format, order
):
    da, db = _random((5, 6), 0.5, 1), _random((5, 6), 0.5, 2)
    got = elementwise.add(_operand(da, kind_a, "A"), _operand(db, kind_b, "B"))
    assert str(got.format) == format and list(got.mode_order) == order
    torch.testing.assert_close(_dense(got), da + db, **EXACT)


def test_without_an_operand_of_the_results_shape_the_first_of_its_rank_is_taken():
    da, db = _random((5, 1), 0.7, 1), _random((1, 6), 0.7, 2)
    got = _operand(da, "d,s@10", "A") + _operand(db, "s,s", "B")
    assert str(got.format) == "d,s" and list(got.mode_order) == [1, 0]
    torch.testing.assert_close(_dense(got), da + db, **EXACT)
    dv, dm = _random((6,), 0.7, 3), _random((5, 6), 0.5, 4)
    got = _operand(dv, "s", "V") + _operand(dm, "o,o", "M")
    assert str(got.format) == "o,o"


# --------------------------------------------------------------------------------------
# 2. Products, maps of the stored values, dtypes
# --------------------------------------------------------------------------------------

_PRODUCTS = [
    ((5, 6), "d,s", (5, 6), "s,s"),
    ((5, 6), "d,s", (5, 6), "torch"),
    ((5, 6), "o,o", (6,), "torch"),
    ((5, 6), "d,s", (1, 6), "d,s"),
    ((5, 6), "s,d@10", (5, 1), "csr"),
    ((5, 1), "d,s", (1, 6), "s,s"),
    ((3, 5, 6), "d,s,s", (5, 6), "torch"),
    ((5, 6), "d,s", (3, 1, 6), "torch"),
]


@pytest.mark.parametrize(
    "case", _PRODUCTS, ids=[_sum_ids(c).replace("+", "*") for c in _PRODUCTS]
)
def test_a_product_broadcasts_as_torch_does_into_each_result_format(case):
    shape_a, kind_a, shape_b, kind_b = case
    da, db = _random(shape_a, 0.5, 1), _random(shape_b, 0.5, 2)
    a, b = _operand(da, kind_a, "A"), _operand(db, kind_b, "B")
    expected = da * db
    rank = expected.dim()
    for kwargs in [{}] + [{"format": f} for f in _FORMATS[rank]]:
        got = elementwise.mul(a, b, **kwargs)
        assert isinstance(got, STensor)
        torch.testing.assert_close(_dense(got), expected, **EXACT, msg=str(kwargs))
    torch.testing.assert_close(_dense(a * b), expected, **EXACT)
    torch.testing.assert_close(_dense(b * a), expected, **EXACT)


def test_a_products_default_result_is_a_sparse_operands_format():
    da, db = _random((5, 6), 0.5, 1), _random((5, 6), 1.0, 2)
    got = elementwise.mul(_operand(db, "torch"), _operand(da, "d,s@10", "A"))
    assert str(got.format) == "d,s" and list(got.mode_order) == [1, 0]
    # The sparse operand lacks the leading mode: dense levels outermost for it, and
    # coordinate levels in front of a coordinate format.
    dc = _random((3, 5, 6), 1.0, 3)
    got = elementwise.mul(_operand(da, "d,s", "A"), dc)
    assert str(got.format) == "d,d,s" and list(got.mode_order) == [0, 1, 2]
    torch.testing.assert_close(_dense(got), da * dc, **EXACT)
    got = elementwise.mul(_operand(da, "o,o", "A"), dc)
    assert str(got.format) == "o,o,o"
    torch.testing.assert_close(_dense(got), da * dc, **EXACT)
    got = elementwise.mul(_operand(da, "d,s@10", "A"), dc)
    assert list(got.mode_order) == [0, 2, 1]


@pytest.mark.parametrize("kind", ["d,s", "s,s", "o,o", "d,d", "d,s@10"])
def test_a_number_factor_or_divisor_maps_the_stored_values(kind):
    d = _random((5, 6), 0.5, 5)
    a = _operand(d, kind, "A")
    for got, expected in (
        (a * 3, d * 3),
        (2.5 * a, d * 2.5),
        (a * torch.tensor(-2.0, dtype=F64), d * -2.0),
        (a / 4, d / 4),
        (a // 0.5, d // 0.5),
        (elementwise.true_divide(a, 2), d / 2),
        (
            elementwise.div(a, 3, rounding_mode="trunc"),
            torch.div(d, 3, rounding_mode="trunc"),
        ),
        (-a, -d),
        (elementwise.neg(a), -d),
        (elementwise.negative(a), -d),
    ):
        assert str(got.format) == str(a.format)
        assert list(got.mode_order) == list(a.mode_order)
        # The structure is kept: one value per stored entry of ``a``.
        assert got.values.numel() == a.values.numel()
        torch.testing.assert_close(_dense(got), expected, **EXACT)
    assert +a is a


def test_the_value_dtype_is_torchs_promotion():
    d = _random((5, 6), 0.5, 6)
    ints = scorch.from_torch((d * 4).to(torch.int64)).to_sparse("ds")
    f32 = _operand(d.float(), "d,s", "F")
    f64 = _operand(d, "s,s", "D")
    assert (ints + 2).dtype == torch.int64
    assert (ints + 0.5).dtype == torch.get_default_dtype()
    assert (ints * 2).dtype == torch.int64
    assert (ints / 2).dtype == torch.get_default_dtype()
    assert (ints // 2).dtype == torch.int64
    assert (f32 + f64).dtype == torch.float64
    # A 0-d tensor of the same category does not promote a tensor of rank one or more.
    assert (f32 + torch.tensor(1.0, dtype=F64)).dtype == torch.float32
    assert (f32 * torch.tensor(2.0, dtype=F64)).dtype == torch.float32
    i32 = scorch.from_torch((d * 4).to(torch.int32)).to_sparse("ds")
    assert (i32 + torch.tensor(1.5, dtype=F64)).dtype == torch.float64
    torch.testing.assert_close(
        _dense(ints + 0.5), (d * 4).to(torch.int64).to(F64) + 0.5, **EXACT
    )


# --------------------------------------------------------------------------------------
# 3. Calls with torch operands only: torch's result types
# --------------------------------------------------------------------------------------


def _torch_operands(kind_a: str, kind_b: Any, shape_a, shape_b):
    da, db = _random(shape_a, 0.5, 7), _random(shape_b, 0.5, 8)
    a = _operand(da, kind_a)
    b = kind_b if not isinstance(kind_b, str) else _operand(db, kind_b)
    other = db if isinstance(kind_b, str) else kind_b
    return a, b, da, other


@pytest.mark.parametrize(
    ("function", "kind_a", "shape_a", "kind_b", "shape_b", "layout"),
    [
        # torch computes these and gives these layouts (torch 2.13).
        ("add", "coo", (5, 6), "coo", (5, 6), torch.sparse_coo),
        ("add", "csr", (5, 6), "csr", (5, 6), torch.sparse_csr),
        ("add", "torch", (5, 6), "coo", (5, 6), torch.strided),
        ("mul", "coo", (5, 6), "coo", (5, 6), torch.sparse_coo),
        ("mul", "coo", (5, 6), "torch", (5, 6), torch.sparse_coo),
        ("mul", "csr", (5, 6), "csr", (5, 6), torch.sparse_csr),
        # torch refuses these; Scorch gives them the type torch gives its own cases.
        ("add", "coo", (5, 6), "torch", (5, 6), torch.strided),
        ("add", "csr", (5, 6), "torch", (6,), torch.strided),
        ("add", "coo", (5, 6), "coo", (1, 6), torch.sparse_coo),
        ("add", "csc", (5, 6), "csc", (5, 1), torch.sparse_csc),
        ("sub", "csr", (5, 6), "csr", (5, 6), torch.sparse_csr),
        ("add", "csr", (5, 6), "coo", (3, 5, 6), torch.sparse_coo),
        ("mul", "csr", (5, 6), "torch", (6,), torch.sparse_csr),
        ("mul", "torch", (6,), "csc", (5, 6), torch.sparse_csc),
        ("mul", "csc", (5, 6), "csr", (5, 6), torch.sparse_csc),
        ("mul", "coo", (3, 5, 6), "csr", (5, 6), torch.sparse_coo),
    ],
)
def test_a_call_with_torch_operands_returns_torchs_type(
    function, kind_a, shape_a, kind_b, shape_b, layout
):
    a, b, da, db = _torch_operands(kind_a, kind_b, shape_a, shape_b)
    got = getattr(elementwise, function)(a, b)
    assert isinstance(got, torch.Tensor) and got.layout is layout
    expected = {"add": da + db, "sub": da - db, "mul": da * db}[function]
    torch.testing.assert_close(_dense(got), expected, **EXACT)
    if layout is torch.sparse_coo:
        assert got.is_coalesced()


def test_a_number_with_a_torch_sparse_tensor():
    d = _random((5, 6), 0.5, 9)
    coo, csr, csc = d.to_sparse(), d.to_sparse_csr(), d.to_sparse_csc()
    got = elementwise.add(coo, 1.5)
    assert got.layout is torch.strided
    torch.testing.assert_close(got, d + 1.5, **EXACT)
    for tensor in (coo, csr, csc):
        for got, expected in (
            (elementwise.mul(tensor, 2), d * 2),
            (elementwise.mul(3, tensor), d * 3),
            (elementwise.div(tensor, 4), d / 4),
            (elementwise.floor_divide(tensor, 0.5), d // 0.5),
            (elementwise.neg(tensor), -d),
        ):
            assert got.layout is tensor.layout
            torch.testing.assert_close(_dense(got), expected, **EXACT)


def test_a_dense_call_is_torchs_own():
    a, b = _random((5, 6), 1.0, 1), _random((6,), 1.0, 2)
    assert torch.equal(elementwise.add(a, b, alpha=2), torch.add(a, b, alpha=2))
    assert torch.equal(elementwise.mul(a, b), torch.mul(a, b))
    assert torch.equal(elementwise.div(a, b), torch.div(a, b))
    assert torch.equal(elementwise.neg(a), torch.neg(a))
    out = torch.empty(5, 6, dtype=F64)
    assert elementwise.sub(a, b, out=out) is out
    assert torch.equal(out, a - b)


# --------------------------------------------------------------------------------------
# 4. Gradients
# --------------------------------------------------------------------------------------

_GRAD_KINDS = {
    1: ["torch", "coo", "d", "s"],
    2: ["torch", "coo", "csr", "csc", "d,d", "d,s", "s,s", "o,o"],
}


def _grad_cases():
    for shape in ((5, 6), (1, 6), (5, 1), (1, 1), (6,)):
        for kind in _GRAD_KINDS[len(shape)]:
            yield pytest.param(shape, kind, id=f"{kind}{list(shape)}")


@pytest.mark.parametrize(("shape", "kind"), list(_grad_cases()))
@pytest.mark.parametrize("result_format", ["d,d", "d,s"])
def test_a_summands_gradient_is_summed_over_its_broadcast_modes(
    shape, kind, result_format
):
    a = _random((5, 6), 0.6, 1)
    small = _random(shape, 0.7, 2)
    weights = _random((5, 6), 1.0, 3)
    sa = _leaf(_operand(a, "d,s", "A"))
    operand = _leaf(_operand(small, kind, "B"))
    result = elementwise.sub(sa, operand, alpha=1.5, format=result_format)
    (result.to_torch(layout=torch.strided) * weights).sum().backward()
    reference_a = a.clone().requires_grad_(True)
    reference = small.clone().requires_grad_(True)
    ((reference_a - 1.5 * reference) * weights).sum().backward()
    if result_format == "d,d":
        stored_at = torch.ones_like(a)
    else:
        # A sparse result stores the union of the structures, each broadcast.
        stored_at = ((a != 0) | torch.broadcast_to(small != 0, a.shape)).to(F64)
        if kind in ("torch", "d", "d,d"):
            stored_at = torch.ones_like(a)
    expected_a = reference_a.grad * stored_at * _stored_at(a, "d,s")
    torch.testing.assert_close(_dense(sa.grad), expected_a, **EXACT)
    # The other operand's gradient, from the gradient at the result's stored entries.
    reference_b = small.clone().requires_grad_(True)
    ((a - 1.5 * reference_b) * weights * stored_at).sum().backward()
    expected = reference_b.grad * _stored_at(small, kind)
    torch.testing.assert_close(_dense(operand.grad), expected, **EXACT)


@pytest.mark.parametrize("layout", ["coo", "csr"])
def test_a_sum_of_torch_sparse_tensors_takes_the_unmasked_gradient(layout):
    da, db = _random((5, 6), 0.4, 1), _random((5, 6), 0.4, 2)
    weights = _random((5, 6), 1.0, 3)
    a = _leaf(_operand(da, layout))
    b = _leaf(_operand(db, layout))
    result = elementwise.add(a, b, alpha=2.0)
    assert result.layout is a.layout
    (result.to_dense() * weights).sum().backward()
    union = ((da != 0) | (db != 0)).to(F64)
    torch.testing.assert_close(_dense(a.grad), weights * union, **EXACT)
    torch.testing.assert_close(_dense(b.grad), 2.0 * weights * union, **EXACT)
    if layout == "coo":
        # torch's own sum of two COO tensors gives the same gradients.
        ra = _leaf(_operand(da, layout))
        rb = _leaf(_operand(db, layout))
        (torch.add(ra, rb, alpha=2.0).to_dense() * weights).sum().backward()
        torch.testing.assert_close(_dense(a.grad), _dense(ra.grad), **EXACT)
        torch.testing.assert_close(_dense(b.grad), _dense(rb.grad), **EXACT)


def _values_function(entry, base_a, base_b, result_format, **kwargs):
    def function(va, vb):
        a = base_a._over_structure(va)
        b = base_b._over_structure(vb)
        result = entry(a, b, format=result_format, **kwargs)
        return result.to_torch(layout=torch.strided)

    return function


@pytest.mark.parametrize(
    ("shape_a", "fmt_a", "shape_b", "fmt_b"),
    [
        ((4, 3), "ds", (3,), "s"),
        ((4, 3), "ss", (4, 1), "ds"),
        ((4, 3), "oo", (1, 3), "dd"),
        ((2, 4, 3), "dss", (4, 3), "ds"),
    ],
)
@pytest.mark.parametrize("result_sparse", [False, True])
def test_sums_and_products_pass_gradcheck_and_gradgradcheck(
    shape_a, fmt_a, shape_b, fmt_b, result_sparse
):
    # gradcheck's forward-mode check gives its inputs tangents without history, which an
    # STensor does not carry (einsum_grad's rule, kept here); forward mode is checked
    # below with values that have both.
    rank = len(shape_a)
    result_format = ("d" + "s" * (rank - 1)) if result_sparse else "d" * rank
    base_a = stored(_random(shape_a, 0.6, 1), fmt_a, "A")
    base_b = stored(_random(shape_b, 0.6, 2), fmt_b, "B")
    va = base_a._storage._value.clone().requires_grad_(True)
    vb = base_b._storage._value.clone().requires_grad_(True)
    for entry, kwargs in ((elementwise.add, {"alpha": 0.5}), (elementwise.mul, {})):
        function = _values_function(entry, base_a, base_b, result_format, **kwargs)
        assert torch.autograd.gradcheck(function, (va, vb))
        assert torch.autograd.gradgradcheck(function, (va, vb))


@pytest.mark.parametrize("kind", ["coo", "csr", "csc"])
@pytest.mark.parametrize("other_shape", [(5, 6), (6,), (5, 1), ()])
def test_a_torch_sum_with_a_dense_result_passes_gradcheck_in_forward_mode(
    kind, other_shape
):
    constant = _operand(_random((5, 6), 0.5, 1), kind)
    x = _random(other_shape, 1.0, 2).requires_grad_(True)
    for function in (
        lambda x_: elementwise.add(constant, x_, alpha=0.5),
        lambda x_: elementwise.sub(x_, constant),
        lambda x_: elementwise.rsub(constant, x_, alpha=2.0),
    ):
        assert function(x).layout is torch.strided
        assert torch.autograd.gradcheck(function, (x,), check_forward_ad=True)


@pytest.mark.parametrize("result_format", ["d,d", "d,s", None])
def test_a_forward_mode_tangent_is_the_operands_tangents_summed_and_broadcast(
    result_format,
):
    da, db = _random((5, 6), 0.5, 1), _random((6,), 0.7, 2)
    base_a, base_b = stored(da, "ds", "A"), stored(db, "s", "B")
    ta = torch.rand(base_a.values.numel(), dtype=F64)
    tb = torch.rand(base_b.values.numel(), dtype=F64)
    kwargs = {} if result_format is None else {"format": result_format}
    dense_ta = logical_dense(base_a._over_structure(ta))
    dense_tb = logical_dense(base_b._over_structure(tb))
    with fwad.dual_level():
        # An STensor carries a tangent with the history of its values.
        va = fwad.make_dual(base_a._storage._value.clone().requires_grad_(True), ta)
        vb = fwad.make_dual(base_b._storage._value.clone().requires_grad_(True), tb)
        a, b = base_a._over_structure(va), base_b._over_structure(vb)
        total = elementwise.add(a, b, alpha=3.0, **kwargs)
        product = elementwise.mul(a, b, **kwargs)
        sum_tangent = fwad.unpack_dual(total.to_torch(layout=torch.strided)).tangent
        product_tangent = fwad.unpack_dual(product.to_torch(layout=torch.strided)).tangent
    stored_sum = ((da != 0) | (db != 0)).to(F64)
    torch.testing.assert_close(
        sum_tangent, (dense_ta + 3.0 * dense_tb) * stored_sum, **EXACT
    )
    torch.testing.assert_close(product_tangent, dense_ta * db + da * dense_tb, **EXACT)


def test_a_tangent_without_history_through_an_stensor_result_is_refused():
    base = stored(_random((5, 6), 0.5, 1), "ds", "A")
    with fwad.dual_level():
        x = fwad.make_dual(_random((6,), 1.0, 2), torch.ones(6, dtype=F64))
        for call in (lambda: base + x, lambda: elementwise.add(x, base, format="d,s")):
            with pytest.raises(STensorForwardTangentError) as caught:
                call()
            assert defect_code(caught.value) == "stensor_forward_tangent_unsupported"
        factor = fwad.make_dual(
            torch.tensor(2.0, dtype=F64), torch.tensor(1.0, dtype=F64)
        )
        with pytest.raises(STensorForwardTangentError):
            base * factor


# --------------------------------------------------------------------------------------
# 5. In place
# --------------------------------------------------------------------------------------


def test_an_optimizer_step_writes_a_leafs_values_in_place():
    d = _random((5, 6), 0.5, 1)
    w = _leaf(_operand(d, "d,s", "W"))
    values = w._storage._value
    step = _operand(d * 0.5, "d,s", "G")
    with torch.no_grad():
        assert w.sub_(step, alpha=0.1) is w
        assert w.mul_(2) is w
    assert w._storage._value.data_ptr() == values.data_ptr()
    assert w.requires_grad and w.is_leaf
    torch.testing.assert_close(_dense(w), (d - 0.05 * d) * 2, **EXACT)


def test_an_in_place_sum_that_adds_coordinates_replaces_the_storage():
    d = _random((5, 6), 0.3, 1)
    w = _leaf(_operand(d, "d,s", "W"))
    other = _random((5, 6), 0.3, 2)
    with torch.no_grad():
        w.add_(_operand(other, "s,s", "O"))
    assert str(w.format) == "d,s" and w.requires_grad and w.is_leaf
    torch.testing.assert_close(_dense(w), d + other, **EXACT)
    # The new leaf takes gradients over its new structure.
    (w.to_torch(layout=torch.strided).sum()).backward()
    assert w.grad.values.numel() == w.values.numel()


def test_in_place_operations_record_their_history_in_grad_mode():
    da, db = _random((5, 6), 0.5, 1), _random((6,), 0.7, 2)
    a = _leaf(_operand(da, "d,s", "A"))
    b = _leaf(_operand(db, "s", "B"))
    c = a * 2.0
    c.add_(b)
    c.mul_(3.0)
    c.sub_(a, alpha=0.5)
    weights = _random((5, 6), 1.0, 3)
    (c.to_torch(layout=torch.strided) * weights).sum().backward()
    ra = da.clone().requires_grad_(True)
    rb = db.clone().requires_grad_(True)
    (((ra * 2.0 + rb) * 3.0 - 0.5 * ra) * weights).sum().backward()
    stored_c = ((da != 0) | (db != 0)).to(F64)
    torch.testing.assert_close(_dense(a.grad), ra.grad * (da != 0), **EXACT)
    reference_b = db.clone().requires_grad_(True)
    ((3.0 * reference_b) * weights * stored_c).sum().backward()
    torch.testing.assert_close(_dense(b.grad), reference_b.grad * (db != 0), **EXACT)


def test_in_place_refusals():
    d = _random((5, 6), 0.5, 1)
    leaf = _leaf(_operand(d, "d,s", "W"))
    with pytest.raises(InplaceLeafError) as caught:
        leaf.add_(1.0)
    assert defect_code(caught.value) == "stensor_inplace_leaf_requires_grad"
    ints = scorch.from_torch((d * 4).to(torch.int64)).to_sparse("ds")
    with pytest.raises(InplaceDtypeError) as caught:
        ints.add_(0.5)
    assert defect_code(caught.value) == "stensor_inplace_result_dtype_uncastable"
    with pytest.raises(DivisorNotScalarError):
        _operand(d, "d,s").div_(_random((6,), 1.0, 2))
    # An in-place result cannot take a larger shape (torch: "output with shape [1, 6]
    # doesn't match the broadcast shape [5, 6]"); a smaller operand broadcasts.
    row = _operand(_random((1, 6), 0.5, 3), "d,s", "R")
    with pytest.raises(BroadcastShapeError) as caught:
        row.add_(_operand(d, "d,s"))
    assert defect_code(caught.value) == "broadcast_shapes_incompatible"
    assert tuple(row.logical_shape) == (1, 6)
    grown = _operand(d, "d,s", "G")
    grown.add_(_operand(_random((1, 6), 0.5, 3), "s,s", "S"))
    torch.testing.assert_close(_dense(grown), d + _random((1, 6), 0.5, 3), **EXACT)


def test_an_in_place_result_of_a_wider_dtype_is_cast_back():
    d = _random((5, 6), 0.5, 1)
    f32 = _operand(d.float(), "d,s", "F")
    f32.add_(_operand(d, "d,s", "D"))
    assert f32.dtype == torch.float32
    # Computed in float64 (the promoted dtype), then cast, as torch's in-place add.
    expected = (d.float().to(F64) + d).float().to(F64)
    torch.testing.assert_close(_dense(f32), expected, **EXACT)


# --------------------------------------------------------------------------------------
# 6. Refusals
# --------------------------------------------------------------------------------------


def _sparse(shape=(5, 6)):
    fmt = "d," + ",".join("s" * (len(shape) - 1)) if len(shape) > 1 else "s"
    return _operand(_random(shape, 0.5, 1), fmt, "A")


@pytest.mark.parametrize(
    ("call", "error", "code"),
    [
        (
            lambda: _sparse() + _sparse((5, 4)),
            BroadcastShapeError,
            "broadcast_shapes_incompatible",
        ),
        (
            lambda: _sparse() * _sparse((4,)),
            BroadcastShapeError,
            "broadcast_shapes_incompatible",
        ),
        (
            lambda: _sparse() + "x",
            ElementwiseOperandTypeError,
            "elementwise_operand_type_invalid",
        ),
        (
            lambda: elementwise.add(_sparse(), [1.0]),
            ElementwiseOperandTypeError,
            "elementwise_operand_type_invalid",
        ),
        (
            lambda: _sparse() + torch.ones(4, 6, dtype=F64).to_sparse_bsr((2, 2)),
            ElementwiseLayoutError,
            "elementwise_operand_layout_unsupported",
        ),
        (
            lambda: elementwise.add(_sparse(), _sparse(), alpha=True),
            ElementwiseAlphaError,
            "elementwise_alpha_invalid",
        ),
        (
            lambda: elementwise.add(_sparse(), _sparse(), alpha=1j),
            ElementwiseAlphaError,
            "elementwise_alpha_invalid",
        ),
        (
            lambda: scorch.from_torch(torch.ones(2, 2, dtype=torch.int64))
            .to_sparse("ds")
            .add(
                scorch.from_torch(torch.ones(2, 2, dtype=torch.int64)).to_sparse("ds"),
                alpha=0.5,
            ),
            ElementwiseAlphaError,
            "elementwise_alpha_invalid",
        ),
        (
            lambda: elementwise.add(_sparse(), 1.0, out=torch.empty(5, 6)),
            ElementwiseOutError,
            "elementwise_out_unsupported",
        ),
        (
            lambda: elementwise.mul(_sparse(), 2.0, out=torch.empty(5, 6)),
            ElementwiseOutError,
            "elementwise_out_unsupported",
        ),
        (
            lambda: _sparse() / torch.ones(6, dtype=F64),
            DivisorNotScalarError,
            "elementwise_divisor_not_scalar",
        ),
        (
            lambda: torch.ones(5, 6, dtype=F64) / _sparse(),
            SparseDivisorError,
            "elementwise_sparse_divisor",
        ),
        (lambda: 1.0 / _sparse(), SparseDivisorError, "elementwise_sparse_divisor"),
        (
            lambda: _sparse() // _sparse(),
            SparseDivisorError,
            "elementwise_sparse_divisor",
        ),
        (
            lambda: scorch.from_torch(torch.ones(2, 2, dtype=torch.int8)).to_sparse(
                "ds"
            )
            + scorch.from_torch(torch.ones(2, 2, dtype=torch.uint8)).to_sparse("ds"),
            UnsupportedDtypePromotionError,
            "unsupported_dtype_promotion",
        ),
        (
            # torch's type of float16 values plus a complex number is complex32
            lambda: _sparse().half() + 1j,
            UnsupportedDtypePromotionError,
            "unsupported_dtype_promotion",
        ),
        (
            lambda: elementwise.add(_sparse(), _sparse(), schedule=1),
            KeywordArgumentError,
            "unknown_keyword_argument",
        ),
        (
            lambda: elementwise.add(_sparse(), _sparse(), format="s"),
            TensorValidationError,
            "einsum_output_format_rank_mismatch",
        ),
        (
            lambda: elementwise.add(_sparse(), _sparse(), output_mode_order=[0, 0]),
            TensorValidationError,
            "output_mode_order_not_permutation",
        ),
    ],
)
def test_each_refusal_has_its_code(call, error, code):
    with pytest.raises(error) as caught:
        call()
    assert defect_code(caught.value) == code


def test_a_shape_refusal_is_a_runtime_error_as_torchs():
    with pytest.raises(RuntimeError):
        _sparse() + _sparse((5, 4))
