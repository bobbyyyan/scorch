"""The v2 SpMM reads int64 index arrays as they are (spmm_int64.cpp; native_abi.h,
abi_csr_reads_wide): a torch CSR tensor's own int64 arrays reach the kernels with no int32 copy.

The kernels at an int64 index type are the int32 kernels with a wider load of each index, so each
product here must equal the int32 pair's product bit for bit, over every row kernel the v2 SpMM
chooses among: widths that pick the narrow, gather, register-block and register-tile kernels,
rows that are empty in runs, one row that holds most entries, rows out of order, and both dtypes.
"""

import pytest
import torch

import scorch
import scorch_ops

# Widths around every lane count and kernel boundary of float32 and float64 on AVX2 and NEON.
WIDTHS = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 128, 256, 300]


def structure(kind, rows, cols, generator):
    if kind == "uniform":
        mask = torch.rand((rows, cols), generator=generator) < 0.03
    elif kind == "empty_runs":
        mask = torch.rand((rows, cols), generator=generator) < 0.05
        mask[10:60] = False
        mask[100:103] = False
        mask[rows - 20 :] = False
    elif kind == "one_long_row":
        mask = torch.rand((rows, cols), generator=generator) < 0.005
        mask[rows // 3] = torch.rand(cols, generator=generator) < 0.95
    elif kind == "degree_one":
        mask = torch.zeros((rows, cols), dtype=torch.bool)
        mask[
            torch.arange(rows), torch.randint(0, cols, (rows,), generator=generator)
        ] = True
    elif kind == "no_entries":
        mask = torch.zeros((rows, cols), dtype=torch.bool)
    else:
        raise AssertionError(kind)
    return mask


def operands(kind, dtype, rows=257, cols=400, seed=0):
    generator = torch.Generator().manual_seed(seed)
    mask = structure(kind, rows, cols, generator)
    dense = (torch.randn((rows, cols), generator=generator) * mask).to(dtype)
    a = dense.to_sparse_csr()
    return a.crow_indices(), a.col_indices(), a.values(), dense


def csr(crow, col, values, shape):
    return torch.sparse_csr_tensor(crow, col, values, size=shape)


def assert_matches_float64_reference(got, a_dense, b):
    """Against the float64 product: one row of 380 entries summed in float32 is off by more than
    torch's default float32 tolerance in any summation order."""
    want = (a_dense.double() @ b.double()).to(got.dtype)
    tol = 1e-4 if got.dtype == torch.float32 else 1e-10
    torch.testing.assert_close(got, want, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "kind", ["uniform", "empty_runs", "one_long_row", "degree_one", "no_entries"]
)
@pytest.mark.parametrize("k", WIDTHS)
def test_an_int64_operand_gives_the_int32_operands_product(dtype, kind, k):
    crow, col, values, dense = operands(kind, dtype)
    b = torch.randn(dense.shape[1], k, dtype=dtype)
    wide = csr(crow.long().clone(), col.long().clone(), values, dense.shape)
    narrow = csr(crow.int(), col.int(), values, dense.shape)
    got = scorch.matmul(wide, b)
    assert torch.equal(got, scorch.matmul(narrow, b))
    assert_matches_float64_reference(got, dense, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("k", [1, 3, 8, 33, 256])
def test_rows_out_of_order_read_in_place_give_the_sorted_rows_product(dtype, k):
    """Rows unique in some other order (torch.topk's indices) at int64, read with no copy."""
    rows, cols, per_row = 300, 1000, 24
    generator = torch.Generator().manual_seed(1)
    scores = torch.rand((rows, cols), generator=generator)
    col = scores.topk(per_row, dim=1).indices.reshape(-1)
    crow = torch.arange(rows + 1, dtype=torch.int64) * per_row
    values = torch.randn(rows * per_row, generator=generator, dtype=dtype)
    a = csr(crow, col, values, (rows, cols))
    b = torch.randn(cols, k, dtype=dtype, generator=generator)
    before = scorch_ops.abi_narrow_held()
    got = scorch.matmul(a, b)
    assert scorch_ops.abi_narrow_held() == before
    torch.testing.assert_close(got, a.to_dense() @ b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_new_operand_every_call_keeps_no_copy(dtype):
    """A sparse autoencoder's decode: new indices each call, over one weight matrix."""
    tokens, features, d_model, per_token = 64, 4096, 96, 32
    weight = torch.randn(features, d_model, dtype=dtype)
    scorch_ops.abi_memo_clear()
    held = scorch_ops.abi_narrow_held()
    for seed in range(5):
        generator = torch.Generator().manual_seed(seed)
        scores = torch.rand((tokens, features), generator=generator)
        top = scores.topk(per_token, dim=1)
        a = csr(
            torch.arange(tokens + 1) * per_token,
            top.indices.reshape(-1),
            top.values.reshape(-1).to(dtype),
            (tokens, features),
        )
        torch.testing.assert_close(scorch.matmul(a, weight), a.to_dense() @ weight)
        assert scorch_ops.abi_narrow_held() == held


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_repeated_coordinate_at_int64_is_summed_as_torch_sums_it(dtype):
    """A row that holds a coordinate twice is not a v2 operand; the Python function sums it."""
    crow = torch.tensor([0, 3, 4, 6])
    col = torch.tensor([1, 1, 3, 0, 2, 2])
    values = torch.arange(1.0, 7.0, dtype=dtype)
    a = csr(crow, col, values, (3, 4))
    b = torch.randn(4, 5, dtype=dtype)
    torch.testing.assert_close(scorch.matmul(a, b), a.to_dense() @ b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_reused_operand_is_narrowed_on_its_second_call(dtype):
    """The drop-in on one torch CSR operand, three calls: the first reads it in place, and from the
    second it is read through int32 copies (or a plan's), with the same bits every time.
    """
    crow, col, values, dense = operands("uniform", dtype, seed=3)
    a = csr(crow.long().clone(), col.long().clone(), values, dense.shape)
    b = torch.randn(dense.shape[1], 8, dtype=dtype)
    scorch_ops.abi_memo_clear()
    held = scorch_ops.abi_narrow_held()
    first = scorch.matmul(a, b)
    assert scorch_ops.abi_narrow_held() == held
    second = scorch.matmul(a, b)
    third = scorch.matmul(a, b)
    assert torch.equal(first, second) and torch.equal(second, third)
    assert_matches_float64_reference(first, dense, b)


def test_the_binding_reads_an_int64_pair_in_place():
    """The binding Python calls for a CSR x dense product: the same answer at either width, and
    no copy of the int64 pair."""
    crow, col, values, dense = operands("uniform", torch.float32)
    rows, cols = dense.shape
    b = torch.randn(cols, 16)

    def call(p, c):
        return scorch_ops.spmm_csr_float_v2(
            [rows, 16],
            [rows, cols],
            [[], [p, c]],
            values,
            [cols, 16],
            [[], []],
            b.reshape(-1),
        ).storage.value.reshape(rows, 16)

    scorch_ops.abi_memo_clear()
    held = scorch_ops.abi_narrow_held()
    wide = call(crow.long().clone(), col.long().clone())
    assert scorch_ops.abi_narrow_held() == held
    assert torch.equal(wide, call(crow.int(), col.int()))
