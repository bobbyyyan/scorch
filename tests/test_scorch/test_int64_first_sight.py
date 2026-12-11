"""A new int64 CSR pair at the native boundary: checked and narrowed in one pass for a kernel that
reads int32 index arrays (native_abi.h, abi_narrow_csr_first_sight), or checked and read where it is
by the v2 SpMM, whose kernels take int64 index arrays as they are (abi_csr_reads_wide).

An int64 pair a narrowing kernel had not seen used to be read four times: a range pass and a copy
per array (checked_index_tensor), then a structural scan of the copies (checked_csr_view). Now one
pass checks the structure and writes the copies, and leaves the memos as those checks would have
left them, so the checks find their answers there. The v2 SpMM makes no copy at all. These tests
pin that both are only that: the same products as the int32 pair's, the same messages for every
malformed pair, and the memo contents each leaves.
"""

import pytest
import torch

import scorch_ops

# Kernels that read int32 index arrays, so the boundary narrows an int64 pair for them.
NARROWING = [("spmm_csr_float", torch.float32), ("spmm_csr_double", torch.float64)]
# The v2 SpMM, which reads an int64 pair as it is.
IN_PLACE = [("spmm_csr_float_v2", torch.float32), ("spmm_csr_double_v2", torch.float64)]
KERNELS = NARROWING + IN_PLACE


def parts(rows, cols, density, dtype, seed=0):
    generator = torch.Generator().manual_seed(seed)
    mask = torch.rand((rows, cols), generator=generator) < density
    dense = (torch.rand((rows, cols), generator=generator) * mask).to(dtype)
    if rows > 2:
        dense[rows // 2] = 0
    a = dense.to_sparse_csr()
    return a.crow_indices(), a.col_indices(), a.values(), dense


def call(kernel, crow, col, values, rows, cols, b):
    k = b.shape[1]
    return getattr(scorch_ops, kernel)(
        [rows, k],
        [rows, cols],
        [[], [crow, col]],
        values,
        [cols, k],
        [[], []],
        b.reshape(-1),
    ).storage.value.reshape(rows, k)


@pytest.mark.parametrize("kernel, dtype", KERNELS)
@pytest.mark.parametrize(
    "rows, cols, density, k",
    [(1, 1, 1.0, 1), (9, 7, 0.4, 3), (64, 80, 0.0, 2), (700, 650, 0.02, 16)],
)
def test_a_new_int64_pair_gives_the_int32_pairs_product(
    kernel, dtype, rows, cols, density, k
):
    crow, col, values, dense = parts(rows, cols, density, dtype)
    b = torch.rand(cols, k, dtype=dtype)
    want = call(kernel, crow.int(), col.int(), values, rows, cols, b)
    got = call(kernel, crow.long().clone(), col.long().clone(), values, rows, cols, b)
    assert torch.equal(got, want)
    torch.testing.assert_close(got, dense @ b)


def test_it_leaves_one_copy_per_array_and_finds_them_again():
    rows, cols = 300, 200
    crow, col, values, _ = parts(rows, cols, 0.05, torch.float32)
    b = torch.rand(cols, 4)
    crow, col = crow.long().clone(), col.long().clone()
    # From empty memos, so that no sweep of earlier tests' dead entries falls due in between.
    scorch_ops.abi_memo_clear()
    entries, held = scorch_ops.abi_narrow_held()
    first = call("spmm_csr_float", crow, col, values, rows, cols, b)
    after_entries, after_held = scorch_ops.abi_narrow_held()
    assert after_entries - entries == 2
    assert after_held - held == 4 * (rows + 1) + 4 * col.numel()
    size = scorch_ops.abi_memo_size()
    again = call("spmm_csr_float", crow, col, values, rows, cols, b)
    assert scorch_ops.abi_memo_size() == size
    assert scorch_ops.abi_narrow_held() == (after_entries, after_held)
    assert torch.equal(first, again)


@pytest.mark.parametrize("kernel, dtype", IN_PLACE)
def test_v2_reads_a_new_int64_pair_in_place_and_narrows_it_when_it_comes_back(
    kernel, dtype
):
    """First sighting: no copy, one verdict for the int64 pair. Second: the pair has shown it is
    reused, so it is narrowed (without a second scan). After that, nothing more is kept.
    """
    rows, cols = 300, 200
    crow, col, values, dense = parts(rows, cols, 0.05, dtype)
    b = torch.rand(cols, 4, dtype=dtype)
    crow, col = crow.long().clone(), col.long().clone()
    scorch_ops.abi_memo_clear()
    entries, held = scorch_ops.abi_narrow_held()
    size = scorch_ops.abi_memo_size()
    first = call(kernel, crow, col, values, rows, cols, b)
    assert scorch_ops.abi_narrow_held() == (entries, held)
    assert scorch_ops.abi_memo_size() == size + 1
    second = call(kernel, crow, col, values, rows, cols, b)
    after = scorch_ops.abi_narrow_held()
    assert after[0] - entries == 2
    assert after[1] - held == 4 * (rows + 1) + 4 * col.numel()
    size = scorch_ops.abi_memo_size()
    third = call(kernel, crow, col, values, rows, cols, b)
    assert scorch_ops.abi_narrow_held() == after
    assert scorch_ops.abi_memo_size() == size
    # The int64 and int32 instances of the kernel give the same bits.
    assert torch.equal(first, second) and torch.equal(second, third)
    torch.testing.assert_close(first, dense @ b)


@pytest.mark.parametrize("kernel, dtype", IN_PLACE)
def test_v2_reads_the_int32_copies_a_narrowing_kernel_made(kernel, dtype):
    """Copies that exist are read: an int32 read takes half the index bytes."""
    rows, cols = 120, 90
    crow, col, values, dense = parts(rows, cols, 0.1, dtype)
    b = torch.rand(cols, 3, dtype=dtype)
    crow, col = crow.long().clone(), col.long().clone()
    scorch_ops.abi_memo_clear()
    narrowing = "spmm_csr_float" if dtype == torch.float32 else "spmm_csr_double"
    want = call(narrowing, crow, col, values, rows, cols, b)
    held = scorch_ops.abi_narrow_held()
    assert held[0] == 2
    got = call(kernel, crow, col, values, rows, cols, b)
    assert scorch_ops.abi_narrow_held() == held
    torch.testing.assert_close(got, want)
    torch.testing.assert_close(got, dense @ b)


@pytest.mark.parametrize("kernel", ["spmm_csr_float", "spmm_csr_float_v2"])
def test_a_write_to_the_arrays_is_seen_on_the_next_call(kernel):
    rows, cols = 50, 40
    crow, col, values, _ = parts(rows, cols, 0.1, torch.float32)
    crow, col = crow.long().clone(), col.long().clone()
    b = torch.rand(cols, 3)
    call(kernel, crow, col, values, rows, cols, b)
    starts = crow[:-1].repeat_interleave(crow[1:] - crow[:-1])
    col.sub_(col[starts].clone())
    got = call(kernel, crow, col, values, rows, cols, b)
    want = torch.sparse_csr_tensor(crow, col, values, size=(rows, cols)).to_dense() @ b
    torch.testing.assert_close(got, want)


def malformed(case):
    crow = [0, 2, 3, 5]
    col = [0, 2, 1, 0, 3]
    if case == "repeated":
        col = [2, 2, 1, 0, 3]
    elif case == "column_past_the_end":
        col = [0, 2, 1, 0, 4]
    elif case == "negative_column":
        col = [0, 2, -1, 0, 3]
    elif case == "decreasing_positions":
        crow = [0, 3, 2, 5]
    elif case == "first_position":
        crow = [1, 2, 3, 5]
    elif case == "position_past_nnz":
        crow = [0, 2, 6, 5]
    return crow, col


# A row whose columns are out of order is not among them: the v2 SpMM sums a row's entries
# wherever they sit, so its binding takes such rows (checked_csr_view, AbiSpanUnique); a
# column held twice in one row it refuses.
CASES = [
    "repeated",
    "column_past_the_end",
    "negative_column",
    "decreasing_positions",
    "first_position",
    "position_past_nnz",
]


@pytest.mark.parametrize("kernel", ["spmm_csr_float", "spmm_csr_float_v2"])
@pytest.mark.parametrize("case", CASES)
def test_a_malformed_int64_pair_is_reported_as_the_int32_pair_is(kernel, case):
    """Narrowing an in-range array changes no value, and the checks of a pair read in place are
    the int32 pair's checks at int64, so the report is the int32 pair's."""
    crow, col = malformed(case)
    values = torch.rand(5)
    b = torch.rand(4, 2)
    with pytest.raises(RuntimeError) as narrow:
        call(
            kernel,
            torch.tensor(crow, dtype=torch.int32),
            torch.tensor(col, dtype=torch.int32),
            values,
            3,
            4,
            b,
        )
    with pytest.raises(RuntimeError) as wide:
        call(
            kernel,
            torch.tensor(crow, dtype=torch.int64),
            torch.tensor(col, dtype=torch.int64),
            values,
            3,
            4,
            b,
        )
    assert str(wide.value).splitlines()[0] == str(narrow.value).splitlines()[0]


def test_rows_out_of_order_give_the_int32_pairs_product():
    crow = [0, 2, 3, 5]
    col = [2, 0, 1, 3, 0]
    values = torch.rand(5)
    b = torch.rand(4, 2)
    narrow = call(
        "spmm_csr_float_v2",
        torch.tensor(crow, dtype=torch.int32),
        torch.tensor(col, dtype=torch.int32),
        values,
        3,
        4,
        b,
    )
    wide = call(
        "spmm_csr_float_v2", torch.tensor(crow), torch.tensor(col), values, 3, 4, b
    )
    assert torch.equal(narrow, wide)
    want = (
        torch.sparse_csr_tensor(
            torch.tensor(crow), torch.tensor(col), values, size=(3, 4)
        ).to_dense()
        @ b
    )
    torch.testing.assert_close(wide, want)


# A repeated column is not malformed storage -- torch sums it, and so does Scorch's Python
# function -- so the pass records its class (native_abi.h, AbiSpanRepeats), which answers only an
# order-free question, and keeps the copies it made: the C entry point then finds the class
# without a scan on the next call. Only a pair whose spans or bounds are wrong leaves nothing.
@pytest.mark.parametrize("kernel", ["spmm_csr_float", "spmm_csr_float_v2"])
@pytest.mark.parametrize("case", [c for c in CASES if c != "repeated"])
def test_a_malformed_pair_is_not_remembered(kernel, case):
    crow, col = malformed(case)
    crow, col = torch.tensor(crow), torch.tensor(col)
    scorch_ops.abi_memo_clear()
    entries, _ = scorch_ops.abi_narrow_held()
    size = scorch_ops.abi_memo_size()
    with pytest.raises(RuntimeError):
        call(kernel, crow, col, torch.rand(5), 3, 4, torch.rand(4, 2))
    # The old checks keep a copy of an array that narrows cleanly before the structure is
    # found wrong; the one pass keeps nothing for a pair it does not clear. Neither keeps a
    # verdict for it.
    assert scorch_ops.abi_narrow_held()[0] - entries <= 2
    assert scorch_ops.abi_memo_size() - size <= 2


def test_a_value_past_int32_is_reported_by_the_narrowing():
    crow = torch.tensor([0, 1, 2], dtype=torch.int64)
    col = torch.tensor([0, 2**31], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="cannot be represented as int32"):
        call("spmm_csr_float", crow, col, torch.rand(2), 2, 4, torch.rand(4, 2))


@pytest.mark.parametrize(
    "crow, col, message",
    [
        (
            [0, 1, 2],
            [0, 2**31],
            r"coordinate 2147483648 at position 1 is outside \[0, 4\)",
        ),
        ([0, 2**33, 2], [0, 1], "invalid CSR span for row 0"),
        ([0, 1, 2], [0, -(2**40)], "is outside"),
    ],
)
def test_a_value_past_int32_in_a_pair_read_in_place_is_reported_by_its_check(
    crow, col, message
):
    """No narrowing reads the pair, so its own check reports what is out of range."""
    crow = torch.tensor(crow, dtype=torch.int64)
    col = torch.tensor(col, dtype=torch.int64)
    with pytest.raises(RuntimeError, match=message):
        call("spmm_csr_float_v2", crow, col, torch.rand(2), 2, 4, torch.rand(4, 2))


@pytest.mark.parametrize("index", [torch.int32, torch.int64])
@pytest.mark.parametrize("extent", [0, -1])
def test_a_limit_that_is_not_positive_leaves_no_coordinate_in_range(index, extent):
    """The screen tests the range with one unsigned comparison, under which a negative limit
    would admit every coordinate; it must answer as the signed test did."""
    crow = torch.tensor([0, 1, 2], dtype=index)
    col = torch.tensor([0, 0], dtype=index)
    assert (
        scorch_ops.abi_screen_compressed_level(crow, col, extent, True, 1 << 16) is True
    )
    assert (
        scorch_ops.abi_screen_compressed_level(crow, col, extent, False, 1 << 16)
        is True
    )


@pytest.fixture
def four_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize(
    "defect", [None, "unsorted", "repeated", "column_past_the_end"]
)
def test_a_pair_past_the_boundary_grain_is_narrowed_by_split_scans(
    four_threads, defect
):
    """1.2M nonzeros, past the boundary's 1M-element grain, so the pass that checks and narrows
    the pair splits across workers: its positions scan, and its coordinate scan with the
    boundary walk. A defect in the last worker's range is reported as for the int32 pair.
    """
    rows, cols, deg = 150000, 1000, 8
    generator = torch.Generator().manual_seed(0)
    crow = torch.arange(rows + 1, dtype=torch.int64) * deg
    # strictly increasing within each row: cumulative gaps of 1..cols // deg
    gaps = torch.randint(1, cols // deg + 1, (rows, deg), generator=generator)
    col = gaps.cumsum(dim=1) - 1
    if defect == "unsorted":
        col[140001] = col[140001].flip(0)
    elif defect == "repeated":
        col[140001, 3] = col[140001, 2]
    elif defect == "column_past_the_end":
        col[140001, 5] = cols
    col = col.reshape(-1)
    values = torch.rand(rows * deg, generator=generator)
    b = torch.rand(cols, 2, generator=generator)
    scorch_ops.abi_memo_clear()
    if defect in (None, "unsorted"):  # rows out of order are legal operands of v2
        want = call("spmm_csr_float_v2", crow.int(), col.int(), values, rows, cols, b)
        got = call(
            "spmm_csr_float_v2", crow.clone(), col.clone(), values, rows, cols, b
        )
        assert torch.equal(got, want)
        return
    with pytest.raises(RuntimeError) as narrow:
        call("spmm_csr_float_v2", crow.int(), col.int(), values, rows, cols, b)
    with pytest.raises(RuntimeError) as wide:
        call("spmm_csr_float_v2", crow.clone(), col.clone(), values, rows, cols, b)
    assert str(wide.value).splitlines()[0] == str(narrow.value).splitlines()[0]
