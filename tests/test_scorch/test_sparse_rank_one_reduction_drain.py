"""A one-dimensional sparse workspace drain reads a scalar key.

``coo_workspace_1d`` (``src/scorch/csrc/header.h``) dereferences to
``std::pair<int64_t, T>``: its key IS the coordinate, not an indexable
container.  Every other workspace is ``coo_workspace<T, N>``, whose key is a
``std::vector<int64_t>`` and is subscripted per level.

The result drain subscripted the key unconditionally, so every reduction into
a sparse rank-1 result emitted C++ that did not compile --
``scorch_vector_set(T0_crd_vec, pT, it.first[0])`` -> *subscripted value is
not an array, pointer, or vector*.  Public ``scorch.einsum('ij->i')`` over a
compressed matrix failed at build time.  A third reader in the same file
already spelled the rule correctly; the drain now agrees with it.
"""

import pytest
import torch

import scorch
from scorch._core.stensor import STensor


def sparse(dense, name, fmt):
    tensor = STensor.from_torch(dense.clone(), name)
    if not all(character == "d" for character in fmt):
        tensor.to_sparse(fmt)
    return tensor


@pytest.mark.parametrize("fmt", ["ss", "ds"])
def test_matrix_row_reduction_into_a_sparse_vector_compiles_and_matches(fmt):
    torch.manual_seed(3)
    dense = (torch.rand(4, 5) < 0.4) * torch.randn(4, 5)
    result = scorch.einsum("ij->i", sparse(dense, "A", fmt))
    assert torch.allclose(result.to_torch(layout=torch.strided), dense.sum(dim=1), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("fmt", ["ss", "ds"])
def test_column_reduction_into_a_sparse_vector_matches(fmt):
    torch.manual_seed(4)
    dense = (torch.rand(4, 5) < 0.4) * torch.randn(4, 5)
    result = scorch.einsum("ij->j", sparse(dense, "A", fmt))
    assert torch.allclose(result.to_torch(layout=torch.strided), dense.sum(dim=0), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("subscripts", "summed"), [("ijk->i", (1, 2)), ("ijk->j", (0, 2))]
)
def test_two_contraction_reduction_into_a_vector_matches(subscripts, summed):
    """A reduction over TWO indices into a rank-1 sparse vector is correct.

    This was characterized here as a second, distinct legacy defect: the
    workspace was rebuilt inside the second contraction loop, so the drain
    emitted one entry per (surviving coordinate, outer contracted coordinate)
    pair and storage validation rejected the result.  The workspace now
    wraps every reduction loop below the result prefix and drains once (the
    sparse-result workspace placement fix, swept over every order-preserving
    reduction in ``test_sparse_output_reduction_sweep.py``); the suite
    validates the result's storage, and its values must match PyTorch.
    """

    torch.manual_seed(5)
    dense = (torch.rand(3, 4, 5) < 0.4) * torch.randn(3, 4, 5)
    result = scorch.einsum(subscripts, sparse(dense, "A", "sss"))
    assert torch.allclose(
        result.to_torch(layout=torch.strided), dense.sum(dim=summed), atol=1e-5, rtol=1e-5
    )


def test_float64_reduction_into_a_sparse_vector_matches():
    torch.manual_seed(6)
    dense = ((torch.rand(4, 5) < 0.4) * torch.randn(4, 5)).to(torch.float64)
    result = scorch.einsum("ij->i", sparse(dense, "A", "ss"))
    assert torch.allclose(result.to_torch(layout=torch.strided), dense.sum(dim=1), atol=1e-12, rtol=1e-12)


def test_all_empty_reduction_into_a_sparse_vector_is_zero():
    dense = torch.zeros(4, 5)
    result = scorch.einsum("ij->i", sparse(dense, "A", "ss"))
    assert torch.allclose(result.to_torch(layout=torch.strided), torch.zeros(4), atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(4, 5), (4, 0), (0, 5)])
def test_direct_coordinate_result_drain_matches(dtype, shape):
    """The changed scalar-key branch also owns direct ``o`` assembly."""

    torch.manual_seed(17)
    dense = ((torch.rand(shape) < 0.4) * torch.randn(shape)).to(dtype)
    result = scorch.einsum(
        "ij->i",
        sparse(dense, "A", "ss"),
        format="o",
    )
    expected = dense.sum(dim=1)
    assert str(result.format) == "o"
    assert torch.allclose(
        result.to_torch(layout=torch.strided),
        expected,
        atol=1e-12 if dtype is torch.float64 else 1e-6,
        rtol=1e-12 if dtype is torch.float64 else 1e-6,
    )


def test_ragged_reduction_into_a_sparse_vector_matches():
    dense = torch.zeros(4, 5)
    dense[1] = torch.arange(1.0, 6.0)
    dense[3, 4] = 7.0
    result = scorch.einsum("ij->i", sparse(dense, "A", "ss"))
    assert torch.allclose(result.to_torch(layout=torch.strided), dense.sum(dim=1), atol=1e-6)


def test_coordinate_result_drain_preserves_noncontiguous_output_coordinates():
    """The scalar workspace key is the actual output coordinate, not an ordinal."""

    dense = torch.zeros(6, 4)
    dense[1, 2] = 3.0
    dense[4, 0] = 7.0
    result = scorch.einsum("ij->i", sparse(dense, "A", "ss"), format="o")
    assert result.storage.index.mode_indices[0][0].tolist() == [1, 4]
    assert result.storage.value.tolist() == [3.0, 7.0]
    assert torch.equal(result.to_torch(layout=torch.strided), dense.sum(dim=1))


def test_repeated_reduction_is_stable():
    torch.manual_seed(7)
    dense = (torch.rand(4, 5) < 0.4) * torch.randn(4, 5)
    first = scorch.einsum("ij->i", sparse(dense, "A", "ss")).to_torch(layout=torch.strided)
    second = scorch.einsum("ij->i", sparse(dense, "A", "ss")).to_torch(layout=torch.strided)
    assert torch.equal(first, second)


def test_multi_level_workspace_keys_stay_subscripted():
    """The N>1 workspace key is a vector and must keep its per-level index.

    ``ijk->ij`` drains a two-dimensional workspace, so the generated reader
    must still address ``it.first[0]`` and ``it.first[1]``.
    """

    torch.manual_seed(8)
    dense = (torch.rand(3, 4, 5) < 0.4) * torch.randn(3, 4, 5)
    result = scorch.einsum("ijk->ij", sparse(dense, "A", "sss"))
    assert torch.allclose(result.to_torch(layout=torch.strided), dense.sum(dim=2), atol=1e-5, rtol=1e-5)
