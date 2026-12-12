"""``broadcasting.squeeze``: an operand without some of its modes of extent 1, no value
moved.

Every format of rank 1 to 3 built from ``d`` and ``s`` levels, and the coordinate format,
is built in PyTorch (``stored``), in every mode order, and every set of its extent-1 modes
is squeezed.  The squeezed tensor equals torch's ``squeeze`` of the dense copy; its values
are the operand's own tensor (one value per stored entry, in their order), so a squeeze
moves none; its arrays pass the storage's full check; and a ``TensorSpec`` of the operand
squeezes to the same format and mode order.  Each case runs with no entry, about half and
every entry stored, and with the other extents 3 or 0.

Torch COO, CSR and CSC matrices squeeze with a gradient in a layout torch accepts, and an
STensor with history keeps it.
"""

from __future__ import annotations

import itertools
from typing import Sequence, Tuple

import pytest
import torch

from scorch._core import broadcasting
from scorch._core.layout import TensorSpec
from scorch._core.stensor import STensor
from tests.test_scorch.level_array_support import logical_dense, stored

F64 = torch.float64

_FORMATS = {
    1: ["d", "s", "o"],
    2: ["dd", "ds", "sd", "ss", "oo"],
    3: ["ddd", "dds", "dsd", "dss", "sdd", "sds", "ssd", "sss", "ooo"],
}


def _random(shape: Sequence[int], density: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    values = torch.rand(tuple(shape), generator=g, dtype=F64) + 0.5
    return values * (torch.rand(tuple(shape), generator=g) < density)


def _read(tensor: STensor) -> torch.Tensor:
    """A squeezed STensor as a dense float64 tensor in logical mode order."""

    if not tuple(tensor.logical_shape):
        values = tensor._storage._value
        return values.sum().to(F64) if values.numel() else torch.zeros((), dtype=F64)
    return logical_dense(tensor)


def _subsets(modes: Sequence[int]):
    for k in range(1, len(modes) + 1):
        yield from itertools.combinations(modes, k)


def _cases():
    for rank, formats in _FORMATS.items():
        for fmt in formats:
            for order in itertools.permutations(range(rank)):
                yield pytest.param(fmt, order, id=f"{fmt}@{''.join(map(str, order))}")


def _check(tensor: STensor, dense: torch.Tensor, modes: Tuple[int, ...]) -> None:
    squeezed = broadcasting.squeeze(tensor, list(modes))
    expected = dense.squeeze(modes)
    assert tuple(squeezed.logical_shape) == tuple(expected.shape)
    assert torch.equal(_read(squeezed), expected)
    values, own = squeezed._storage._value, tensor._storage._value
    if expected.dim() or own.numel():
        # A rank-0 result of an operand that stores nothing is a new zero.
        assert values.data_ptr() == own.data_ptr() and values.numel() == own.numel()
    # The storage's full check of the arrays, which a squeeze builds as trusted.
    STensor._from_parts(
        None,
        squeezed.layout.physical_shape,
        squeezed.format,
        squeezed._storage._mode_indices,
        values.clone(),
        mode_order=list(squeezed.mode_order),
    )
    spec = TensorSpec(
        tensor.format,
        tuple(tensor.logical_shape),
        dtype=tensor.dtype,
        mode_order=list(tensor.mode_order),
    )
    squeezed_spec = broadcasting.squeeze(spec, list(modes))
    assert squeezed_spec.metadata.layout.format == squeezed.format
    assert tuple(squeezed_spec.metadata.layout.permutation) == tuple(squeezed.mode_order)


@pytest.mark.parametrize(("fmt", "order"), list(_cases()))
def test_squeezing_moves_no_value_and_keeps_every_entry(fmt, order):
    rank = len(fmt)
    seed = 0
    for ones in itertools.product([False, True], repeat=rank):
        if not any(ones):
            continue
        for other in (3, 0) if rank > 1 else (3,):
            shape = tuple(1 if one else other for one in ones)
            for density in (0.0, 0.5, 1.0):
                seed += 1
                dense = _random(shape, density, seed)
                tensor = stored(dense, fmt, "T", list(order))
                for modes in _subsets([mode for mode in range(rank) if ones[mode]]):
                    _check(tensor, dense, modes)


def _torch_sparse(dense: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "coo":
        return dense.to_sparse().coalesce()
    if layout == "csr":
        return dense.to_sparse_csr()
    return dense.to_sparse_csc()


@pytest.mark.parametrize("density", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("shape", [(1, 5), (5, 1), (1, 1)])
@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
def test_a_torch_sparse_matrix_squeezes_with_a_gradient_torch_accepts(
    layout, shape, density
):
    dense = _random(shape, density, 7)
    weights_seed = 8
    for modes in _subsets([mode for mode in range(2) if shape[mode] == 1]):
        leaf = _torch_sparse(dense, layout).requires_grad_(True)
        out = broadcasting.squeeze(leaf, list(modes))
        got = out.to_dense() if out.layout is not torch.strided else out
        assert torch.equal(got.detach(), dense.squeeze(modes))
        weights_seed += 1
        weights = _random(tuple(out.shape), 1.0, weights_seed)
        (got * weights).sum().backward()
        grad = leaf.grad
        if grad.layout is not torch.strided:
            grad = grad.to_dense()
        assert tuple(grad.shape) == shape
        stored_at = dense != 0
        torch.testing.assert_close(
            grad * stored_at, weights.reshape(shape) * stored_at, rtol=0, atol=0
        )


@pytest.mark.parametrize("shape", [(1, 6), (5, 1)])
@pytest.mark.parametrize("fmt", ["dd", "ds", "sd", "ss", "oo"])
def test_a_squeezed_stensor_keeps_its_values_history(fmt, shape):
    dense = _random(shape, 0.6, 11)
    tensor = stored(dense, fmt, "T")
    tensor.requires_grad_(True)
    modes = [mode for mode in range(2) if shape[mode] == 1]
    out = broadcasting.squeeze(tensor, modes)
    weights = _random(tuple(out.logical_shape), 1.0, 12)
    (out.to_torch(layout=torch.strided) * weights).sum().backward()
    # An STensor's gradient is on its stored coordinates, which include the explicit
    # zeros a dense level stores (``sd`` keeps a stored row whole).
    pattern = tensor.detach()._over_structure(
        torch.ones(tensor._storage._value.numel(), dtype=dense.dtype)
    )
    expected = weights.reshape(shape) * logical_dense(pattern)
    torch.testing.assert_close(logical_dense(tensor.grad), expected, rtol=0, atol=0)
