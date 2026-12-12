"""``STensor.to_torch`` returns the torch layout of the tensor's format.

Every mode dense -> strided; CSR (``"ds"`` in mode order ``[0, 1]``) -> ``sparse_csr``;
``"ds"`` in ``[1, 0]`` -> ``sparse_csc``; every other sparse format -> ``sparse_coo``, one
entry per stored value, explicitly stored zeros included.  The receiver is never changed
(unless ``layout=torch.strided`` with ``in_place=True`` asks for it), the dense, CSR and CSC
results and the values of a COO result in the identity mode order share memory with the
storage, and values that require grad carry their history into the result.

Sources are built from level arrays in PyTorch (``level_array_support.stored``), so no
generated kernel takes part in any conversion tested here except the strided one.
"""

import itertools

import pytest
import torch

from scorch.exceptions import TensorLayoutError
from scorch import STensor
from tests.test_scorch.level_array_support import logical_dense, stored

F64 = torch.float64
SHAPES = {1: (11,), 2: (9, 7), 3: (6, 5, 4)}


def _dense(rank, seed, dtype=F64):
    generator = torch.Generator().manual_seed(seed)
    shape = SHAPES[rank]
    values = 0.5 + torch.rand(shape, generator=generator, dtype=F64)
    keep = torch.rand(shape, generator=generator, dtype=F64) < 0.4
    return (values * keep).to(dtype)


def _formats(rank):
    return ["".join(kinds) for kinds in itertools.product("ds", repeat=rank)] + [
        "o" * rank
    ]


def _orders(rank):
    return [list(order) for order in itertools.permutations(range(rank))]


def _expected_layout(fmt, order):
    if set(fmt) == {"d"}:
        return torch.strided
    if fmt == "ds":
        return {(0, 1): torch.sparse_csr, (1, 0): torch.sparse_csc}[tuple(order)]
    return torch.sparse_coo


def _arrays(tensor):
    """Every index array and the values of ``tensor``'s storage, for identity checks."""

    arrays = [array for level in tensor._native_mode_indices() for array in level]
    return arrays + [tensor._storage._value]


CASES = [
    (fmt, order)
    for rank in (1, 2, 3)
    for fmt in _formats(rank)
    for order in _orders(rank)
]


@pytest.mark.parametrize(("fmt", "order"), CASES, ids=lambda v: str(v).replace(" ", ""))
def test_layout_and_values(fmt, order):
    dense = _dense(len(fmt), 3)
    tensor = stored(dense, fmt, "A", mode_order=order)
    result = tensor.to_torch()
    assert result.layout is _expected_layout(fmt, order)
    assert tuple(result.shape) == tuple(dense.shape)
    assert result.dtype == dense.dtype
    assert torch.equal(result.to_dense(), dense)
    if result.layout is torch.sparse_coo:
        assert result.is_coalesced()
        # One entry per stored value: what a compressed or coordinate level stores.
        assert result._nnz() == tensor._storage._value.numel()


@pytest.mark.parametrize(("fmt", "order"), CASES, ids=lambda v: str(v).replace(" ", ""))
def test_receiver_unchanged(fmt, order):
    dense = _dense(len(fmt), 5)
    tensor = stored(dense, fmt, "A", mode_order=order)
    before_format, before_order = tensor.format, list(tensor.mode_order)
    before = [array.clone() for array in _arrays(tensor)]
    identities = [id(array) for array in _arrays(tensor)]
    tensor.to_torch()
    tensor.to_torch(layout=torch.strided)
    tensor.to_torch(layout=torch.sparse_coo)
    assert tensor.format == before_format and list(tensor.mode_order) == before_order
    assert [id(array) for array in _arrays(tensor)] == identities
    assert all(torch.equal(a, b) for a, b in zip(_arrays(tensor), before))


def test_strided_in_place_densifies_the_receiver():
    dense = _dense(2, 7)
    tensor = stored(dense, "ss", "A")
    result = tensor.to_torch(in_place=True, layout=torch.strided)
    assert torch.equal(result, dense)
    assert tensor.format.is_dense()


@pytest.mark.parametrize("fmt", ["dd", "ds"])
@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_dense_csr_and_csc_share_the_storage(fmt, order):
    dense = _dense(2, 9)
    tensor = stored(dense, fmt, "A", mode_order=order)
    result = tensor.to_torch()
    values = result if result.layout is torch.strided else result.values()
    assert values.data_ptr() == tensor._storage._value.data_ptr()
    if result.layout is not torch.strided:
        positions, coordinates = tensor._native_mode_indices()[1]
        compressed = (
            result.crow_indices()
            if result.layout is torch.sparse_csr
            else result.ccol_indices()
        )
        plain = (
            result.col_indices()
            if result.layout is torch.sparse_csr
            else result.row_indices()
        )
        assert compressed.data_ptr() == positions.data_ptr()
        assert plain.data_ptr() == coordinates.data_ptr()


def test_dense_result_is_a_view():
    dense = _dense(2, 11)
    tensor = stored(dense, "dd", "A")
    result = tensor.to_torch()
    result[0, 0] = 123.0
    assert tensor.to_torch()[0, 0].item() == 123.0


@pytest.mark.parametrize("fmt", ["oo", "ss", "sd", "ooo", "sss"])
def test_coo_in_identity_order_shares_the_values(fmt):
    dense = _dense(len(fmt), 13)
    tensor = stored(dense, fmt, "A")
    result = tensor.to_torch()
    assert result.is_coalesced()
    assert result._values().data_ptr() == tensor._storage._value.data_ptr()


@pytest.mark.parametrize(
    ("fmt", "order"),
    [
        ("ds", [0, 1]),
        ("ds", [1, 0]),
        ("oo", [0, 1]),
        ("ss", [1, 0]),
        ("sss", [2, 0, 1]),
    ],
)
def test_explicit_zeros_are_kept(fmt, order):
    dense = _dense(len(fmt), 17)
    tensor = stored(dense, fmt, "A", mode_order=order)
    # Zero the stored values in place: the entries stay stored.
    tensor._storage._value[::2] = 0
    result = tensor.to_torch()
    stored_count = tensor._storage._value.numel()
    count = (
        result._nnz() if result.layout is torch.sparse_coo else result.values().numel()
    )
    assert count == stored_count
    assert torch.equal(result.to_dense(), tensor.to_torch(layout=torch.strided))


@pytest.mark.parametrize(
    ("fmt", "order"),
    [
        ("ds", [0, 1]),
        ("ds", [1, 0]),
        ("oo", [0, 1]),
        ("ss", [0, 1]),
        ("sss", [1, 2, 0]),
    ],
)
def test_empty(fmt, order):
    dense = torch.zeros(SHAPES[len(fmt)], dtype=F64)
    result = stored(dense, fmt, "A", mode_order=order).to_torch()
    assert result.layout is _expected_layout(fmt, order)
    assert torch.equal(result.to_dense(), dense)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
@pytest.mark.parametrize(
    "layout", [torch.sparse_csr, torch.sparse_csc, torch.sparse_coo]
)
def test_round_trip_through_from_torch(dtype, layout):
    dense = _dense(2, 19, dtype)
    source = dense.to_sparse(layout=layout)
    tensor = STensor.from_torch(source)
    result = tensor.to_torch()
    assert result.layout is layout
    assert result.dtype == dtype
    assert torch.equal(result.to_dense(), dense)


@pytest.mark.parametrize(
    ("fmt", "order", "layout"),
    [
        ("ds", [0, 1], torch.sparse_coo),
        ("ds", [0, 1], torch.sparse_csc),
        ("ds", [1, 0], torch.sparse_csr),
        ("ds", [1, 0], torch.sparse_coo),
        ("oo", [0, 1], torch.sparse_csr),
        ("ss", [0, 1], torch.sparse_csc),
        ("dd", [0, 1], torch.sparse_csr),
        ("dd", [0, 1], torch.sparse_coo),
        ("oo", [0, 1], torch.strided),
        ("sss", [2, 1, 0], torch.strided),
    ],
)
def test_layout_keyword(fmt, order, layout):
    dense = _dense(len(fmt), 23)
    tensor = stored(dense, fmt, "A", mode_order=order)
    result = tensor.to_torch(layout=layout)
    assert result.layout is layout
    assert torch.equal(result.to_dense(), dense)


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
@pytest.mark.parametrize(
    "layout", [torch.sparse_coo, torch.sparse_csr, torch.sparse_csc]
)
def test_sparse_layout_of_a_dense_format_keeps_every_entry(order, layout):
    # A dense format stores its zeros: each one is an entry of the result, as an
    # explicitly stored zero of a sparse format is.
    dense = _dense(2, 41)
    tensor = stored(dense, "dd", "A", mode_order=order)
    result = tensor.to_torch(layout=layout)
    assert result.layout is layout
    assert result._nnz() == dense.numel()
    assert torch.equal(result.to_dense(), dense)


@pytest.mark.parametrize(
    ("fmt", "layout", "code"),
    [
        ("sss", torch.sparse_csr, "torch_layout_rank_unsupported"),
        ("s", torch.sparse_csc, "torch_layout_rank_unsupported"),
        ("ds", torch.sparse_bsr, "torch_layout_unsupported"),
        ("ds", "csr", "torch_layout_type_invalid"),
    ],
)
def test_layout_keyword_refusals(fmt, layout, code):
    tensor = stored(_dense(len(fmt), 29), fmt, "A")
    with pytest.raises(TensorLayoutError) as caught:
        tensor.to_torch(layout=layout)
    assert caught.value.code == code


@pytest.mark.parametrize(
    ("fmt", "order"),
    [
        ("ds", [0, 1]),
        ("ds", [1, 0]),
        ("oo", [0, 1]),
        ("ss", [1, 0]),
        ("sds", [0, 2, 1]),
        ("dd", [1, 0]),
    ],
)
@pytest.mark.parametrize(
    "layout",
    [None, torch.strided, torch.sparse_coo, torch.sparse_csr, torch.sparse_csc],
)
def test_values_gradient(fmt, order, layout):
    if layout in (torch.sparse_csr, torch.sparse_csc) and len(fmt) != 2:
        pytest.skip("torch.sparse_csr and torch.sparse_csc hold matrices only")
    dense = _dense(len(fmt), 31)
    template = stored(dense, fmt, "A", mode_order=order)
    weights = torch.rand(
        dense.shape, generator=torch.Generator().manual_seed(37), dtype=F64
    )

    def tracked():
        values = template._raw_values.clone().requires_grad_()
        return values, STensor.from_components(
            tuple(template.shape),
            template.format,
            [list(arrays) for arrays in template._native_mode_indices()],
            values,
            mode_order=list(template.mode_order),
        )

    values, tensor = tracked()
    result = tensor.to_torch(layout=layout)
    assert result.requires_grad
    full = result if result.layout is torch.strided else result.to_dense()
    (full * weights).sum().backward()
    # The reference decodes the level arrays in PyTorch (logical_dense): each stored
    # value's gradient is the weight at its logical coordinate.
    reference_values, reference = tracked()
    (logical_dense(reference) * weights).sum().backward()
    assert torch.allclose(values.grad, reference_values.grad)
