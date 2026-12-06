"""The shape functions broadcasting is made of: ``squeeze``, ``unsqueeze``,
``broadcast_to`` (``expand``, ``expand_as``) and ``broadcast_tensors``.

``unsqueeze`` is checked as ``squeeze`` is (``test_broadcast_squeeze.py``): over every
format of rank 0 to 2 built from ``d`` and ``s`` levels and the coordinate format, in
every mode order, at every position, the result equals torch's ``unsqueeze`` of the dense
copy, its values are the operand's own tensor, its arrays pass the storage's full check,
a ``TensorSpec`` gives the same format and mode order, and ``squeeze`` takes the mode
back out.  ``broadcast_to`` computes a new tensor, checked against torch's ``expand`` of
the dense copy, with its gradient.  Refusals carry their codes.
"""

from __future__ import annotations

import itertools
from typing import Any, Sequence

import pytest
import torch

import scorch
from scorch._core import broadcasting
from scorch.exceptions import (
    BroadcastShapeError,
    DimensionOutOfRangeError,
    DimensionRepeatedError,
    DimensionTypeError,
    ElementwiseOperandTypeError,
    ExpandSizeError,
    defect_code,
)
from scorch._core.layout import TensorSpec
from scorch._core import elementwise
from scorch._core.stensor import STensor
from tests.test_scorch.level_array_support import logical_dense, stored

F64 = torch.float64
EXACT = {"rtol": 1e-12, "atol": 1e-12}

_FORMATS = {
    1: ["d", "s", "o"],
    2: ["dd", "ds", "sd", "ss", "oo"],
}


def _random(shape: Sequence[int], density: float = 0.5, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    values = torch.rand(tuple(shape), generator=g, dtype=F64) + 0.5
    return values * (torch.rand(tuple(shape), generator=g) < density)


def _dense(x: Any) -> torch.Tensor:
    if isinstance(x, STensor):
        if not tuple(x.logical_shape):
            return x._storage._value.reshape(()).to(F64)
        return logical_dense(x)
    if x.layout is not torch.strided:
        x = x.to_dense()
    return x.to(F64)


def _leaf(x: Any) -> Any:
    x.requires_grad_(True)
    return x


# -- unsqueeze ---------------------------------------------------------------------------


def _unsqueeze_cases():
    for rank, formats in _FORMATS.items():
        for fmt in formats:
            for order in itertools.permutations(range(rank)):
                yield pytest.param(fmt, order, id=f"{fmt}@{''.join(map(str, order))}")


@pytest.mark.parametrize(("fmt", "order"), list(_unsqueeze_cases()))
def test_unsqueezing_moves_no_value_and_squeeze_takes_it_back(fmt, order):
    rank = len(fmt)
    for seed, density in enumerate((0.0, 0.5, 1.0)):
        dense = _random((3, 4)[:rank] if rank == 2 else (4,), density, seed)
        tensor = stored(dense, fmt, "T", list(order))
        for dim in range(-rank - 1, rank + 1):
            out = tensor.unsqueeze(dim)
            expected = dense.unsqueeze(dim)
            assert tuple(out.logical_shape) == tuple(expected.shape), dim
            assert torch.equal(_dense(out), expected), dim
            values = out._storage._value
            assert values.data_ptr() == tensor._storage._value.data_ptr()
            assert values.numel() == tensor._storage._value.numel()
            STensor._from_parts(
                None,
                out.layout.physical_shape,
                out.format,
                out._storage._mode_indices,
                values.clone(),
                mode_order=list(out.mode_order),
            )
            spec = TensorSpec(
                tensor.format,
                tuple(tensor.logical_shape),
                dtype=F64,
                mode_order=list(tensor.mode_order),
            )
            unsqueezed_spec = broadcasting.unsqueeze(spec, dim % (rank + 1))
            assert unsqueezed_spec.metadata.layout.format == out.format
            assert tuple(unsqueezed_spec.metadata.layout.permutation) == tuple(
                out.mode_order
            )
            back = out.squeeze(dim)
            assert str(back.format) == str(tensor.format)
            assert list(back.mode_order) == list(tensor.mode_order)
            assert torch.equal(_dense(back), dense)


def test_a_rank_0_stensor_unsqueezes_to_one_dense_level():
    scalar = scorch.from_torch(torch.tensor(2.5, dtype=F64))
    out = scalar.unsqueeze(0)
    assert tuple(out.logical_shape) == (1,) and str(out.format) == "d"
    assert torch.equal(_dense(out), torch.tensor([2.5], dtype=F64))
    assert elementwise.unsqueeze(scalar, -1).logical_shape == (1,)


def test_a_new_mode_keeps_a_coordinate_run_a_run():
    dense = _random((3, 4), 0.5, 1)
    coo = stored(dense, "oo", "T")
    for dim in range(3):
        assert str(coo.unsqueeze(dim).format) == "o,o,o"
    # A dense or compressed neighbourhood takes a dense level, in the modes' order.
    csr = stored(dense, "ds", "T")
    assert str(csr.unsqueeze(0).format) == "d,d,s"
    assert str(csr.unsqueeze(1).format) == "d,d,s"
    assert str(csr.unsqueeze(2).format) == "d,s,d"
    assert all(list(csr.unsqueeze(d).mode_order) == [0, 1, 2] for d in range(3))


def test_unsqueeze_and_squeeze_keep_the_values_history():
    dense = _random((3, 4), 0.6, 2)
    tensor = _leaf(stored(dense, "ds", "T"))
    weights = _random((3, 1, 4), 1.0, 3)
    out = tensor.unsqueeze(1)
    (out.to_torch(layout=torch.strided) * weights).sum().backward()
    torch.testing.assert_close(
        _dense(tensor.grad), weights.squeeze(1) * (dense != 0), **EXACT
    )
    tensor.grad = None
    (out.squeeze().to_torch(layout=torch.strided) * weights.squeeze(1)).sum().backward()
    torch.testing.assert_close(
        _dense(tensor.grad), weights.squeeze(1) * (dense != 0), **EXACT
    )


def test_a_torch_compressed_matrix_unsqueezes_to_coo():
    dense = _random((3, 4), 0.5, 4)
    for tensor in (dense.to_sparse_csr(), dense.to_sparse_csc()):
        out = elementwise.unsqueeze(tensor, 1)
        assert out.layout is torch.sparse_coo
        assert torch.equal(out.to_dense(), dense.unsqueeze(1))
    coo = dense.to_sparse()
    assert torch.equal(elementwise.unsqueeze(coo, 0).to_dense(), dense.unsqueeze(0))
    assert torch.equal(elementwise.unsqueeze(dense, 2), dense.unsqueeze(2))


# -- squeeze -----------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["ddd", "dss", "ooo", "sss"])
def test_squeeze_takes_torchs_dim_forms(fmt):
    dense = _random((1, 4, 1), 1.0, 5)
    tensor = stored(dense, fmt, "T")
    for dim in (None, 0, -1, 2, (0, 2), [2, 0], 1, (1, 2)):
        out = tensor.squeeze(dim) if dim is not None else tensor.squeeze()
        expected = dense.squeeze(tuple(dim)) if isinstance(dim, list) else (
            dense.squeeze() if dim is None else dense.squeeze(dim)
        )
        assert tuple(out.logical_shape) == tuple(expected.shape), dim
        assert torch.equal(_dense(out), expected), dim
    # No mode of extent 1 named: the tensor itself.
    assert tensor.squeeze(1) is tensor
    assert elementwise.squeeze(tensor, 0).logical_shape == (4, 1)


def test_squeeze_of_torch_tensors():
    dense = _random((1, 4), 0.5, 6)
    assert torch.equal(elementwise.squeeze(dense), dense.squeeze())
    for tensor in (dense.to_sparse(), dense.to_sparse_csr(), dense.to_sparse_csc()):
        out = elementwise.squeeze(tensor, 0)
        assert torch.equal(_dense(out), dense.squeeze(0))


# -- broadcast_to, expand, expand_as ------------------------------------------------------

_EXPANSIONS = [
    ((1, 4), "ds", (3, 4)),
    ((1, 4), "ss", (3, 4)),
    ((1, 4), "oo", (3, 4)),
    ((3, 1), "ds", (3, 4)),
    ((3, 1), "dd", (3, 4)),
    ((1, 1), "ss", (3, 4)),
    ((4,), "s", (3, 4)),
    ((4,), "o", (2, 3, 4)),
    ((3, 4), "ds", (2, 3, 4)),
    ((3, 1), "oo", (2, 3, 5)),
    ((3, 4), "ds", (3, 4)),
]


@pytest.mark.parametrize(("shape", "fmt", "target"), _EXPANSIONS)
def test_broadcast_to_stores_each_entry_once_per_coordinate(shape, fmt, target):
    dense = _random(shape, 0.6, 7)
    tensor = stored(dense, fmt, "T")
    expected = dense.expand(target)
    for out in (
        tensor.broadcast_to(target),
        tensor.expand(*target),
        tensor.expand(target),
        tensor.expand_as(torch.empty(target)),
        elementwise.broadcast_to(tensor, target),
    ):
        assert isinstance(out, STensor)
        assert tuple(out.logical_shape) == tuple(target)
        torch.testing.assert_close(_dense(out), expected, **EXACT)
    if tuple(shape) == tuple(target):
        assert tensor.broadcast_to(target) is tensor
    lead = len(target) - len(shape)
    out = tensor.broadcast_to(target)
    kinds = [str(level) for level in out.format.get_level_formats()][:lead]
    padding = "o" if fmt.startswith("o") else "d"
    assert all(kind.startswith(padding) for kind in kinds)
    # -1 keeps an extent.
    sizes = list(target)
    sizes[-1] = -1 if shape[-1] == target[-1] else sizes[-1]
    torch.testing.assert_close(_dense(tensor.expand(*sizes)), expected, **EXACT)


@pytest.mark.parametrize("result_format", [None, "d,d,d", "d,s,s"])
def test_broadcast_to_takes_the_result_format_and_its_gradient_is_a_sum(result_format):
    dense = _random((3, 1), 0.7, 8)
    tensor = _leaf(stored(dense, "ds", "T"))
    kwargs = {} if result_format is None else {"format": result_format}
    out = elementwise.broadcast_to(tensor, (2, 3, 4), **kwargs)
    if result_format is not None:
        assert str(out.format) == result_format
    weights = _random((2, 3, 4), 1.0, 9)
    (out.to_torch(layout=torch.strided) * weights).sum().backward()
    expected = weights.sum((0, 2)).reshape(3, 1) * (dense != 0)
    torch.testing.assert_close(_dense(tensor.grad), expected, **EXACT)


def test_broadcast_to_of_torch_tensors():
    dense = _random((1, 4), 0.6, 10)
    view = elementwise.broadcast_to(dense, (3, 4))
    assert view.data_ptr() == dense.data_ptr()  # torch's own view
    for tensor, layout in (
        (dense.to_sparse(), torch.sparse_coo),
        (dense.to_sparse_csr(), torch.sparse_csr),
        (dense.to_sparse_csc(), torch.sparse_csc),
    ):
        out = elementwise.broadcast_to(tensor, (3, 4))
        assert out.layout is layout
        torch.testing.assert_close(_dense(out), dense.expand(3, 4), **EXACT)
        out = elementwise.broadcast_to(tensor, (2, 3, 4))
        assert out.layout is torch.sparse_coo
        torch.testing.assert_close(_dense(out), dense.expand(2, 3, 4), **EXACT)
    leaf = _leaf(dense.to_sparse().coalesce())
    weights = _random((3, 4), 1.0, 11)
    (elementwise.broadcast_to(leaf, (3, 4)).to_dense() * weights).sum().backward()
    torch.testing.assert_close(
        _dense(leaf.grad) * (dense != 0),
        weights.sum(0, keepdim=True) * (dense != 0),
        **EXACT,
    )


def test_broadcast_tensors_gives_each_the_common_shape():
    a = stored(_random((3, 1), 0.6, 12), "ds", "A")
    b = _random((1, 4), 1.0, 13)
    c = _random((4,), 0.5, 14).to_sparse()
    out_a, out_b, out_c = elementwise.broadcast_tensors(a, b, c)
    assert isinstance(out_a, STensor) and tuple(out_a.logical_shape) == (3, 4)
    assert out_b.shape == (3, 4) and out_b.data_ptr() == b.data_ptr()
    assert out_c.layout is torch.sparse_coo and out_c.shape == (3, 4)
    torch.testing.assert_close(_dense(out_a), _dense(a).expand(3, 4), **EXACT)
    torch.testing.assert_close(_dense(out_c), c.to_dense().expand(3, 4), **EXACT)
    dense = elementwise.broadcast_tensors(b, torch.ones(3, 1, dtype=F64))
    assert all(t.shape == (3, 4) for t in dense)


# -- refusals ----------------------------------------------------------------------------


def _t():
    return stored(_random((3, 1), 0.6, 15), "ds", "T")


@pytest.mark.parametrize(
    ("call", "error", "code"),
    [
        (lambda: _t().expand(3, 4, 5), BroadcastShapeError, "broadcast_shapes_incompatible"),
        (lambda: _t().expand(2, 4), BroadcastShapeError, "broadcast_shapes_incompatible"),
        (lambda: _t().expand(4), ExpandSizeError, "expand_size_invalid"),
        (lambda: _t().expand(-1, 3, 4), ExpandSizeError, "expand_size_invalid"),
        (lambda: _t().expand(3, -2), ExpandSizeError, "expand_size_invalid"),
        (lambda: _t().expand(3, 4.0), DimensionTypeError, "dimension_type_invalid"),
        (lambda: elementwise.broadcast_to(2.0, (3,), format="d"), ElementwiseOperandTypeError, "elementwise_operand_type_invalid"),
        (lambda: elementwise.broadcast_tensors(_t(), 2.0), ElementwiseOperandTypeError, "elementwise_operand_type_invalid"),
        (lambda: elementwise.broadcast_tensors(_t(), torch.ones(4, 5)), BroadcastShapeError, "broadcast_shapes_incompatible"),
        (lambda: _t().squeeze(2), DimensionOutOfRangeError, "dimension_out_of_range"),
        (lambda: _t().squeeze(-3), DimensionOutOfRangeError, "dimension_out_of_range"),
        (lambda: _t().squeeze((1, -1)), DimensionRepeatedError, "dimension_repeated"),
        (lambda: _t().squeeze("1"), DimensionTypeError, "dimension_type_invalid"),
        (lambda: _t().unsqueeze(3), DimensionOutOfRangeError, "dimension_out_of_range"),
        (lambda: _t().unsqueeze(-4), DimensionOutOfRangeError, "dimension_out_of_range"),
    ],
)
def test_each_refusal_has_its_code(call, error, code):
    with pytest.raises(error) as caught:
        call()
    assert defect_code(caught.value) == code


def test_the_index_refusals_are_index_errors_as_torchs():
    with pytest.raises(IndexError):
        _t().unsqueeze(5)


def test_a_call_without_a_tensor_of_scorchs_is_torchs_own():
    # torch's own refusal of a number, as ``import scorch as torch`` must give.
    with pytest.raises(TypeError):
        elementwise.broadcast_to(2.0, (3,))
    assert elementwise.squeeze(torch.ones(1, 3)).shape == (3,)
    assert elementwise.unsqueeze(torch.ones(3), 0).shape == (1, 3)
