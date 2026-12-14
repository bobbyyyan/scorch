"""CSR rows whose columns are out of order, served as the caller gave them.

A compressed level is ordered when each row's coordinates ascend and unique when no row holds a
coordinate twice (Chou, Kjolstad and Amarasinghe, "Format Abstraction for Sparse Tensor Algebra
Compilers", 2018, Section 3.3). ``torch.topk``'s indices, read as the columns of a CSR matrix
with one row per token, are unique and not ordered; so is torch's own CSR x CSR product.

The drop-in SpMM's row kernel (v2) sums a row's entries wherever they sit, so it needs the rows
unique and not ordered. Its column-panel kernels (tilej, tileijk) find each panel's slice of a row
by binary search, so they need them ordered. Which a level is gets checked per call and kept with
its arrays (``csrc/native_abi.h``, ``abi_csr_screen_class``); a write to the arrays is seen.

These tests pin: rows out of order are served by the C entry point as they are, with v2, and the
product matches a float64 reference at one and several threads; rows that repeat a coordinate
still go to the Python function, which sums the repeats as torch does; the class is checked again
after a write; v2's own binding takes rows in any order and refuses a repeat; the column-panel
bindings still refuse rows out of order; and the classification itself, including the path for an
extent too large for a bitset.
"""

import warnings

import pytest
import torch

import scorch
import scorch_ops
from scorch._core import plan as plan_mod

warnings.filterwarnings("ignore", message=".*Sparse.*")

STRICT, UNIQUE, REPEATS, MALFORMED = 0, 1, 2, 3


def served():
    return scorch_ops.planned_matmul_ordinary_served()


@pytest.fixture
def plans_on():
    enabled = plan_mod.enabled()
    plan_mod.set_enabled(True)
    yield
    plan_mod.set_enabled(enabled)


@pytest.fixture(params=[1, 4], ids=["1thread", "4threads"])
def threads(request):
    before = torch.get_num_threads()
    torch.set_num_threads(request.param)
    yield request.param
    torch.set_num_threads(before)


def topk_rows(rows, cols, k, dtype=torch.float32, index=torch.int64, seed=0):
    """(crow, col, values) of a CSR matrix whose rows are topk's indices: k distinct columns per
    row, in order of the scores, not of the columns."""
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand((rows, cols), generator=g)
    values, columns = torch.topk(scores, k, dim=1)
    crow = torch.arange(0, rows * k + 1, k, dtype=index)
    return crow, columns.reshape(-1).to(index), values.reshape(-1).to(dtype)


def csr(crow, col, values, rows, cols):
    with torch.sparse.check_sparse_tensor_invariants(False):
        return torch.sparse_csr_tensor(crow, col, values, size=(rows, cols))


def reference(crow, col, values, rows, cols, b):
    """The product in float64, by scattering each stored entry; repeats add."""
    dense = torch.zeros(rows, cols, dtype=torch.float64)
    row_of = torch.repeat_interleave(torch.arange(rows), (crow[1:] - crow[:-1]).long())
    dense.index_put_((row_of, col.long()), values.double(), accumulate=True)
    return dense @ b.double()


def assert_matches(got, want):
    torch.testing.assert_close(got.double(), want, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("index", [torch.int64, torch.int32])
@pytest.mark.parametrize("rows, cols, k, n", [(1, 50, 7, 3), (64, 2048, 32, 16), (300, 4096, 32, 1),
                                              (1024, 32768, 32, 64)])
def test_rows_out_of_order_are_served_as_given(plans_on, threads, dtype, index, rows, cols, k, n):
    crow, col, values = topk_rows(rows, cols, k, dtype, index)
    assert scorch_ops.abi_classify_compressed_level(crow, col, cols) == UNIQUE
    b = torch.rand(cols, n, generator=torch.Generator().manual_seed(1)).to(dtype)
    before = served()
    got = scorch.matmul(csr(crow.clone(), col.clone(), values, rows, cols), b)
    assert served() == before + 1
    assert_matches(got, reference(crow, col, values, rows, cols, b))


def test_new_arrays_every_call_are_served_every_call(plans_on):
    crow, col, values = topk_rows(256, 4096, 32)
    b = torch.rand(4096, 8)
    before = served()
    for _ in range(4):
        got = scorch.matmul(csr(crow.clone(), col.clone(), values, 256, 4096), b)
    assert served() == before + 4
    assert_matches(got, reference(crow, col, values, 256, 4096, b))


@pytest.mark.parametrize("index", [torch.int64, torch.int32])
def test_a_repeated_coordinate_goes_to_the_python_function(plans_on, index):
    crow, col, values = topk_rows(16, 200, 5, index=index)
    col = col.clone()
    col[7] = col[6]  # row 1 now holds one column twice, out of order
    assert scorch_ops.abi_classify_compressed_level(crow, col, 200) == REPEATS
    b = torch.rand(200, 4)
    before = served()
    got = scorch.matmul(csr(crow, col, values, 16, 200), b)
    assert served() == before
    assert_matches(got, reference(crow, col, values, 16, 200, b))


def test_a_write_that_reorders_or_repeats_is_seen(plans_on):
    """The column array is written in place between calls; each call passes new row offsets, so
    that it is a first sighting the C entry point makes itself rather than a second one, which
    goes to the Python function to install a plan whatever the rows' class."""
    rows, cols, k = 40, 300, 6
    crow, col, values = topk_rows(rows, cols, k)
    col = col.view(rows, k).sort(dim=1).values.reshape(-1).contiguous()
    b = torch.rand(cols, 5)
    assert scorch_ops.abi_classify_compressed_level(crow, col, cols) == STRICT
    before = served()
    got = scorch.matmul(csr(crow.clone(), col, values, rows, cols), b)
    assert served() == before + 1
    assert_matches(got, reference(crow, col, values, rows, cols, b))
    # In place: every row reversed, so unique and out of order.
    with torch.no_grad():
        col.copy_(col.view(rows, k).flip(1).reshape(-1))
    before = served()
    got = scorch.matmul(csr(crow.clone(), col, values, rows, cols), b)
    assert served() == before + 1
    assert_matches(got, reference(crow, col, values, rows, cols, b))
    # In place: a repeat in row 3.
    with torch.no_grad():
        col[3 * k + 1] = col[3 * k]
    before = served()
    got = scorch.matmul(csr(crow.clone(), col, values, rows, cols), b)
    assert served() == before
    assert_matches(got, reference(crow, col, values, rows, cols, b))


def test_the_tiling_gate_keeps_a_product_it_admits(plans_on):
    """A float32 shape the tiling selector's gate admits goes to the Python function at either
    class: the selector decides, and its column-panel kernels need ordered rows."""

    def admit(J, N, nnz):
        return True

    from scorch._core import storage as storage_mod
    from scorch._core import tiling

    scorch_ops.set_planned_matmul_ordinary(admit, True, True, storage_mod._WRAP_GRAIN)
    try:
        crow, col, values = topk_rows(64, 1024, 16)
        b = torch.rand(1024, 8)
        before = served()
        got = scorch.matmul(csr(crow, col, values, 64, 1024), b)
        assert served() == before
        assert_matches(got, reference(crow, col, values, 64, 1024, b))
    finally:
        scorch_ops.set_planned_matmul_ordinary(
            tiling.shape_is_candidate, True, True, storage_mod._WRAP_GRAIN
        )


def _binding_args(crow, col, values, rows, cols, b):
    return ([rows, b.shape[1]], [rows, cols], [[], [crow, col]], values,
            [cols, b.shape[1]], [[], []], b.reshape(-1))


@pytest.mark.parametrize("index", [torch.int64, torch.int32])
def test_the_v2_binding_takes_rows_in_any_order_and_refuses_a_repeat(index):
    crow, col, values = topk_rows(32, 500, 8, index=index)
    b = torch.rand(500, 6)
    got = scorch_ops.spmm_csr_float_v2(*_binding_args(crow, col, values, 32, 500, b))
    got = got.storage.value.view(32, 6)
    assert_matches(got, reference(crow, col, values, 32, 500, b))
    col = col.clone()
    col[9] = col[8]
    with pytest.raises(RuntimeError, match="must be distinct within each CSR row; row 1"):
        scorch_ops.spmm_csr_float_v2(*_binding_args(crow, col, values, 32, 500, b))


@pytest.mark.skipif(not hasattr(scorch_ops, "spmm_csr_float_tilej"), reason="no tilej")
def test_the_column_panel_binding_still_refuses_rows_out_of_order():
    crow, col, values = topk_rows(32, 500, 8, index=torch.int32)
    b = torch.rand(500, 6)
    with pytest.raises(RuntimeError, match="strictly increasing within each CSR row"):
        scorch_ops.spmm_csr_float_tilej(*_binding_args(crow, col, values, 32, 500, b), 64)


@pytest.mark.parametrize("index", [torch.int64, torch.int32])
@pytest.mark.parametrize("extent", [64, 1 << 23, (1 << 23) + 1, 1 << 30])
def test_classification(index, extent):
    """Both uniqueness checks: the bitset, and above 2^23 columns the sort of each row's copy."""
    g = torch.Generator().manual_seed(extent % 1000)
    rows, k = 50, 9
    col = torch.stack([torch.randperm(min(extent, 1 << 16), generator=g)[:k] for _ in range(rows)])
    col = (col * max(1, extent // (1 << 16))).clamp_max(extent - 1).to(index)
    crow = torch.arange(0, rows * k + 1, k, dtype=index)
    flat = col.reshape(-1).contiguous()
    ordered = col.sort(dim=1).values.reshape(-1).contiguous()
    assert scorch_ops.abi_classify_compressed_level(crow, ordered, extent) == STRICT
    unordered = col.flip(1).reshape(-1).contiguous()
    assert scorch_ops.abi_classify_compressed_level(crow, unordered, extent) == UNIQUE
    repeated = flat.clone()
    repeated[5 * k + 4] = repeated[5 * k + 2]
    assert scorch_ops.abi_classify_compressed_level(crow, repeated, extent) == REPEATS
    sorted_repeat = ordered.clone()
    sorted_repeat[2 * k + 1] = sorted_repeat[2 * k]
    assert scorch_ops.abi_classify_compressed_level(crow, sorted_repeat, extent) == REPEATS
    out_of_range = unordered.clone()
    out_of_range[0] = extent
    assert scorch_ops.abi_classify_compressed_level(crow, out_of_range, extent) == MALFORMED
    # A row of one entry and an empty row are unique whatever they hold.
    crow2 = torch.tensor([0, 1, 1, 3], dtype=index)
    col2 = torch.tensor([extent - 1, 2, 0], dtype=index)
    assert scorch_ops.abi_classify_compressed_level(crow2, col2, extent) == UNIQUE


def test_the_class_is_kept_and_a_write_is_seen():
    crow, col, _ = topk_rows(20, 100, 4, index=torch.int32)
    assert scorch_ops.abi_classify_compressed_level(crow, col, 100) == UNIQUE
    assert scorch_ops.abi_classify_compressed_level(crow, col, 100) == UNIQUE
    with torch.no_grad():
        col[1] = col[0]
    assert scorch_ops.abi_classify_compressed_level(crow, col, 100) == REPEATS


# -- autograd ---------------------------------------------------------------------------------


def _trained(matmul, crow, col, values, rows, cols, w, upstream):
    """One training step's gradients: the latents' values and W both require grad; the CSR
    tensor is built from the values, as ``Latents.to_csr`` builds it. The values' gradient
    comes from torch's backward through that construction, given the operand's gradient,
    so it is compared with torch.matmul's (as in test_unordered_compressed_inputs.py)."""
    v = values.clone().requires_grad_(True)
    w1 = w.clone().requires_grad_(True)
    out = matmul(csr(crow, col, v, rows, cols), w1)
    try:
        out.backward(upstream)
    except RuntimeError as error:
        return out.detach(), ("raises", str(error).splitlines()[0]), None
    return out.detach(), ("gradient", v.grad), w1.grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rows, cols, k, n", [(16, 300, 5, 4), (512, 8192, 32, 64)])
def test_gradients_through_rows_out_of_order(threads, dtype, rows, cols, k, n):
    """A TopK decode in training. The structure autograd keeps holds the rows as given (no
    sorted copy); the product and W's gradient match a float64 reference, and the values'
    gradient is torch.matmul's."""
    from scorch._core import autograd as ag

    crow, col, values = topk_rows(rows, cols, k, dtype)
    w = torch.rand(cols, n, generator=torch.Generator().manual_seed(3)).to(dtype)
    upstream = torch.rand(rows, n, generator=torch.Generator().manual_seed(4)).to(dtype)
    out, gv, gw = _trained(scorch.matmul, crow, col, values, rows, cols, w, upstream)
    _, gv_torch, _ = _trained(torch.matmul, crow, col, values, rows, cols, w, upstream)

    dense = torch.zeros(rows, cols, dtype=torch.float64)
    dense[torch.repeat_interleave(torch.arange(rows), k), col.long()] = values.double()
    assert_matches(out, dense @ w.double())
    torch.testing.assert_close(gw.double(), dense.t() @ upstream.double(), atol=1e-3, rtol=1e-3)
    assert gv[0] == gv_torch[0]
    if gv[0] == "gradient":
        torch.testing.assert_close(gv[1], gv_torch[1], atol=1e-4, rtol=1e-4)
    else:
        assert gv[1] == gv_torch[1]

    structure = ag._Structure(crow, col, rows, cols)
    assert structure.ordered is False and structure.destination is None
    assert torch.equal(structure.coordinates, col)


def test_gradients_through_a_repeated_column_are_torchs():
    """A row that repeats a column is put in canonical form, as before: the product sums the
    repeats, W's gradient is the reference's, and the values' gradient (or torch's own error
    for it) is torch.matmul's."""
    from scorch._core import autograd as ag

    rows, cols = 8, 100
    crow, col, values = topk_rows(rows, cols, 4, torch.float64)
    col = col.clone()
    col[5] = col[4]
    w = torch.rand(cols, 3, dtype=torch.float64)
    upstream = torch.rand(rows, 3, dtype=torch.float64)
    out, gv, gw = _trained(scorch.matmul, crow, col, values, rows, cols, w, upstream)
    _, gv_torch, _ = _trained(torch.matmul, crow, col, values, rows, cols, w, upstream)
    assert_matches(out, reference(crow, col, values, rows, cols, w))
    assert gv[0] == gv_torch[0]
    if gv[0] == "gradient":
        torch.testing.assert_close(gv[1], gv_torch[1], rtol=1e-12, atol=1e-12)
        dense = torch.zeros(rows, cols, dtype=torch.float64)
        dense.index_put_((torch.repeat_interleave(torch.arange(rows), 4), col.long()), values,
                         accumulate=True)
        torch.testing.assert_close(gw, dense.t() @ upstream)
    else:
        assert gv[1] == gv_torch[1]
    assert ag._Structure(crow, col, rows, cols).destination is not None


# -- an STensor over rows out of order ---------------------------------------------------------


def _stensor(crow, col, values, rows, cols):
    return scorch.STensor.from_torch(csr(crow, col, values, rows, cols))


def test_an_stensor_keeps_rows_out_of_order_as_given_until_read():
    crow, col, values = topk_rows(64, 2048, 16)
    a = _stensor(crow, col, values, 64, 2048)
    storage = a.storage
    assert storage.unordered_levels == (1,)
    modes, held = storage._any_order()
    # A private copy in the caller's order, not the caller's arrays.
    assert torch.equal(modes[1][1], col) and modes[1][1].data_ptr() != col.data_ptr()
    assert torch.equal(held, values) and held.data_ptr() != values.data_ptr()
    # Read the ordinary way: the canonical form, each row sorted, from then on.
    canonical = a._native_mode_indices()[1][1]
    assert bool((canonical.view(64, 16).diff(dim=1) > 0).all())
    assert storage.unordered_levels == ()
    torch.testing.assert_close(a.to_torch().to_dense(), csr(crow, col, values, 64, 2048).to_dense())


def test_the_python_route_reads_rows_out_of_order_as_given(plans_on):
    """A product the C entry point hands to the Python function (here: plans off) runs the
    drop-in SpMM on the rows as given; nothing builds the sorted copy."""
    crow, col, values = topk_rows(128, 4096, 32)
    b = torch.rand(4096, 16)
    a = _stensor(crow, col, values, 128, 4096)
    got = scorch.matmul(a, b)
    assert a.storage.unordered_levels == (1,)  # still as given
    assert_matches(got, reference(crow, col, values, 128, 4096, b))


def test_the_tiling_statistics_read_rows_out_of_order_as_given():
    from scorch._core import tiling

    crow, col, values = topk_rows(256, 4096, 16)
    a = _stensor(crow, col, values, 256, 4096)
    ratio = tiling._locality_ratio(a, 4096)
    assert a.storage.unordered_levels == (1,)
    order = col.view(256, 16).argsort(dim=1)
    ordered = _stensor(crow, col.view(256, 16).gather(1, order).reshape(-1).contiguous(),
                       values.view(256, 16).gather(1, order).reshape(-1).contiguous(), 256,
                       4096)
    assert tiling._locality_ratio(ordered, 4096) == pytest.approx(ratio)
    assert tiling._signature(a, 8)[:4] == tiling._signature(ordered, 8)[:4]


def test_a_repeated_column_is_put_in_canonical_form_at_once():
    crow, col, values = topk_rows(10, 300, 6)
    col = col.clone()
    col[7] = col[6]
    a = _stensor(crow, col, values, 10, 300)
    assert a.storage.unordered_levels == ()
    assert a._native_mode_indices()[1][1].numel() == 59  # the repeat summed into one entry
    torch.testing.assert_close(a.to_torch().to_dense(), csr(crow, col, values, 10, 300).to_dense())


def test_a_write_to_the_callers_arrays_does_not_reach_the_operand():
    crow, col, values = topk_rows(10, 300, 6)
    col = col.clone()
    want = csr(crow, col.clone(), values.clone(), 10, 300).to_dense()
    a = _stensor(crow, col, values, 10, 300)
    assert a.storage.unordered_levels == (1,)
    with torch.no_grad():
        col[7] = col[6]
        values.mul_(5)
    a.storage.validate_unless_already_checked()
    assert a.storage.unordered_levels == (1,)
    torch.testing.assert_close(a.to_torch().to_dense(), want)


def test_a_write_through_the_operands_values_is_seen_once_sorted(plans_on):
    """Reading ``values`` puts the rows in canonical form; a write through it reaches every
    later product, and the plan built over the rows as held is replaced, not kept
    declining (plan.py, PINNED_ATTR)."""
    crow, col, values = topk_rows(96, 3000, 12)
    b = torch.rand(3000, 8)
    a = _stensor(crow, col, values, 96, 3000)
    want = reference(crow, col, values, 96, 3000, b)
    for _ in range(3):
        scorch.matmul(a, b)
    assert len(plan_mod.plans_of(a)) == 1
    with torch.no_grad():
        a.values.mul_(2)
    assert a.storage.unordered_levels == ()
    for _ in range(4):
        assert_matches(scorch.matmul(a, b), 2 * want)
    plans = plan_mod.plans_of(a)
    assert len(plans) == 1
    assert not a.__dict__.get(plan_mod.PINNED_ATTR)  # the new plan is over the sorted rows
    assert plan_mod.refused_of(a) == set()


def test_pickling_and_the_storage_audit_keep_the_values():
    import pickle

    from scorch._core.storage import _owned_sparse_storage

    crow, col, values = topk_rows(20, 500, 8)
    a = _stensor(crow, col, values, 20, 500)
    rebuilt = _owned_sparse_storage(a.storage)
    assert rebuilt.unordered_levels == (1,)
    want = csr(crow, col, values, 20, 500).to_dense()
    torch.testing.assert_close(scorch.STensor(storage=rebuilt).to_torch().to_dense(), want)
    restored = pickle.loads(pickle.dumps(a))
    assert a.storage.unordered_levels == (1,)  # pickling leaves the original as it was
    assert restored.storage.unordered_levels == ()
    assert a.storage == restored.storage
    # to_torch() last: it converts the STensor it is called on to dense, in place.
    torch.testing.assert_close(restored.to_torch().to_dense(), want)


# -- the per-row sort -----------------------------------------------------------------------


def _sort_rows(crow, col, extent):
    return scorch_ops.abi_sort_compressed_level(crow, col, extent)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("extent", [300, 2**31 - 1, 2**33])
def test_the_per_row_sort_is_argsort_within_each_row(index_dtype, extent):
    if extent > 2**31 - 1 and index_dtype == torch.int32:
        pytest.skip("an int32 coordinate cannot reach the extent")
    g = torch.Generator().manual_seed(11)
    lengths = torch.randint(0, 40, (500,), generator=g)
    lengths[::7] = 0
    crow = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)]).to(index_dtype)
    col = torch.cat(
        [torch.randperm(min(extent, 300), generator=g)[: int(n)] * (extent // 300) for n in lengths]
    ).to(index_dtype)
    got_col, perm, status = _sort_rows(crow, col, extent)
    assert status == 0
    for r in range(0, 500, 13):
        lo, hi = int(crow[r]), int(crow[r + 1])
        want, order = col[lo:hi].sort()
        assert torch.equal(got_col[lo:hi], want)
        assert torch.equal(perm[lo:hi], order + lo)


def test_the_per_row_sort_reports_a_repeat_and_bad_arrays():
    crow = torch.tensor([0, 3, 5])
    assert _sort_rows(crow, torch.tensor([2, 0, 2, 4, 1]), 10)[2] == 1
    assert _sort_rows(crow, torch.tensor([2, 0, 1, 4, 10]), 10)[2] == 2  # past the extent
    assert _sort_rows(torch.tensor([0, 3, 4]), torch.tensor([2, 0, 1, 4, 1]), 10)[2] == 2
    assert _sort_rows(torch.tensor([0, 3, 2, 5]), torch.tensor([2, 0, 1, 4, 1]), 10)[2] == 2
    assert _sort_rows(torch.tensor([0, 0]), torch.zeros(0, dtype=torch.long), 10)[2] == 0
    assert _sort_rows(crow, torch.tensor([2, 0, 1], dtype=torch.int32), 10) is None


@pytest.mark.parametrize("value_dtype", [torch.float32, torch.float64, torch.int64])
def test_the_canonical_form_by_rows_is_the_general_one(value_dtype):
    from scorch._core import storage as S

    crow, col, values = topk_rows(200, 3000, 24)
    values = (values * 100).to(value_dtype)
    a = _stensor(crow, col, values, 200, 3000)
    layout = a.storage.layout
    modes, held = a.storage._any_order()
    fast = S._spans_sorted(layout, modes, held)
    assert fast is not None
    general_index, count, destination = S._canonical_index(layout, modes, held.numel())
    general_values = torch.zeros(count, dtype=held.dtype).index_add_(0, destination, held)
    for (fast_arrays, general_arrays) in zip(fast[0], general_index):
        for x, y in zip(fast_arrays, general_arrays):
            assert torch.equal(x, y)
    assert torch.equal(fast[1], general_values)


# -- plans over rows held as given -----------------------------------------------------------


def _spy_canonical(monkeypatch):
    from scorch._core import storage as S

    made = []
    original = S.SparseStorage._make_canonical

    def spy(self, given):
        made.append(self)
        return original(self, given)

    monkeypatch.setattr(S.SparseStorage, "_make_canonical", spy)
    return made


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_an_stensors_plan_serves_its_rows_as_given(plans_on, monkeypatch, dtype):
    made = _spy_canonical(monkeypatch)
    crow, col, values = topk_rows(96, 3000, 12, dtype)
    b = torch.rand(3000, 8, dtype=dtype)
    a = _stensor(crow, col, values, 96, 3000)
    want = reference(crow, col, values, 96, 3000, b)
    for _ in range(4):
        assert_matches(scorch.matmul(a, b), want)
    plans = plan_mod.plans_of(a)
    assert len(plans) == 1 and made == []
    # The operand holds its own copy: a write through the caller's values does not reach
    # it, before or after it sorts its rows, as with any operand whose rows are out of
    # order.
    with torch.no_grad():
        values.mul_(2)
    assert_matches(scorch.matmul(a, b), want)


@pytest.mark.parametrize("vector", [False, True])
def test_a_plan_over_rows_as_given_declines_once_they_are_sorted(plans_on, vector):
    crow, col, values = topk_rows(96, 3000, 12)
    b = torch.rand(3000, 1 if vector else 8)
    a = _stensor(crow, col, values, 96, 3000)
    want = reference(crow, col, values, 96, 3000, b)
    if vector:
        b, want = b.squeeze(1), want.squeeze(1)
    for _ in range(3):
        scorch.matmul(a, b)
    plan = next(iter(plan_mod.plans_of(a).values()))
    a._native_mode_indices()  # the canonical form, sorted, from here on
    assert a.storage.unordered_levels == ()
    # The plan was built over the rows as given and their values: it declines the sorted
    # copy's values, and every call still gets the right product.
    assert plan.run(a._raw_values, b, -1, False) is None
    for _ in range(4):
        assert_matches(scorch.matmul(a, b), want)
    # Values written in place through the operand reach the product.
    with torch.no_grad():
        a.values.mul_(3)
    assert_matches(scorch.matmul(a, b), 3 * want)


def test_a_torch_operands_plan_takes_rows_out_of_order(plans_on):
    crow, col, values = topk_rows(96, 3000, 12)
    b = torch.rand(3000, 8)
    a = csr(crow, col, values, 96, 3000)
    want = reference(crow, col, values, 96, 3000, b)
    for _ in range(3):
        assert_matches(scorch.matmul(a, b), want)
    state = plan_mod.torch_operand_state(a)
    plans = state.get(plan_mod.PLANS_ATTR) if state is not None else None
    assert plans and all(p is not None for p in plans.values())
    before = served()
    assert_matches(scorch.matmul(a, b), want)
    assert served() == before  # served by the plan, not the ordinary path


# -- the tiling selector on rows held as given ------------------------------------------------


def test_the_selector_keeps_rows_out_of_order_apart_and_charges_their_sort():
    from scorch._core import tiling

    crow, col, values = topk_rows(64, 4096, 16)
    a = _stensor(crow, col, values, 64, 4096)
    order = col.view(64, 16).argsort(dim=1)
    ordered = _stensor(crow, col.view(64, 16).gather(1, order).reshape(-1).contiguous(),
                       values.view(64, 16).gather(1, order).reshape(-1).contiguous(), 64, 4096)
    assert len(tiling._signature(ordered, 32)) == 8
    assert len(tiling._signature(a, 32)) == 9 and tiling._signature(a, 32)[-1] == 1
    # A timed candidate sorts a fresh copy and leaves the operand as given; the dispatch of a
    # verdict sorts the operand's own rows once.
    modes, held = tiling._sorted_operand(a, timed=True)
    assert a.storage.unordered_levels == (1,)
    assert bool((modes[1][1].view(64, 16).diff(dim=1) > 0).all())
    torch.testing.assert_close(held.view(64, 16), values.view(64, 16).gather(1, order))
    tiling._sorted_operand(a, timed=False)
    assert a.storage.unordered_levels == ()


# -- SpMV and the typed SpMMs on rows held as given -----------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int32, torch.int64])
def test_a_matrix_vector_product_reads_rows_as_given(plans_on, monkeypatch, dtype):
    made = _spy_canonical(monkeypatch)
    crow, col, values = topk_rows(80, 2000, 9)
    values = (values * 50).to(dtype)
    x = (torch.rand(2000, generator=torch.Generator().manual_seed(5)) * 50).to(dtype)
    a = _stensor(crow, col, values, 80, 2000)
    want = reference(crow, col, values, 80, 2000, x.unsqueeze(1)).squeeze(1)
    for _ in range(4):
        assert_matches(scorch.matmul(a, x), want)
    (plan,) = plan_mod.plans_of(a).values()
    assert plan.served == 2
    assert made == [] and a.storage.unordered_levels == (1,)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_an_integer_product_reads_rows_as_given(plans_on, monkeypatch, dtype):
    made = _spy_canonical(monkeypatch)
    crow, col, values = topk_rows(80, 2000, 9)
    values = (values * 50).to(dtype)
    b = (torch.rand(2000, 6, generator=torch.Generator().manual_seed(6)) * 50).to(dtype)
    a = _stensor(crow, col, values, 80, 2000)
    want = reference(crow, col, values, 80, 2000, b).round().long()
    for _ in range(4):
        assert torch.equal(scorch.matmul(a, b).long(), want)
    (plan,) = plan_mod.plans_of(a).values()
    assert plan.served == 2
    assert made == [] and a.storage.unordered_levels == (1,)


@pytest.mark.parametrize("symbol, rhs", [("prebuilt_spmv_csr_f32", (5,)),
                                         ("prebuilt_spmm_csr_f32", (5, 3))])
def test_the_typed_bindings_take_any_order_and_refuse_a_repeat(symbol, rhs):
    fn = getattr(scorch_ops, symbol)
    crow = torch.tensor([0, 3, 5], dtype=torch.int32)
    b = torch.rand(rhs)
    result = [2] + list(rhs[1:])

    def call(col):
        return fn(result, [2, 5], [[], [crow, torch.tensor(col, dtype=torch.int32)]],
                  torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), list(rhs), [[]] * len(rhs),
                  b.reshape(-1))

    dense = torch.zeros(2, 5)
    dense[0, 4], dense[0, 0], dense[0, 2], dense[1, 3], dense[1, 1] = 1, 2, 3, 4, 5
    got = call([4, 0, 2, 3, 1]).storage.value.reshape(2, *rhs[1:])
    torch.testing.assert_close(got, dense @ b)
    with pytest.raises(RuntimeError, match="must be distinct within each CSR row"):
        call([4, 0, 4, 3, 1])


# -- the fused kernels on rows held as given ---------------------------------------------------


@scorch.fuse
def _bias_relu(a, b, bias):
    return torch.relu(scorch.matmul(a, b) + bias)


def test_scorch_fuse_reads_rows_as_given(monkeypatch):
    made = _spy_canonical(monkeypatch)
    crow, col, values = topk_rows(120, 3000, 12)
    b = torch.rand(3000, 16, generator=torch.Generator().manual_seed(8))
    bias = torch.rand(16, generator=torch.Generator().manual_seed(9)) - 0.5
    a = _stensor(crow, col, values, 120, 3000)
    got = _bias_relu(a, b, bias)
    want = torch.relu(reference(crow, col, values, 120, 3000, b) + bias.double())
    assert_matches(got, want)
    assert made == [] and a.storage.unordered_levels == (1,)


@pytest.mark.parametrize("activation", [None, "relu"])
def test_sparse_linear_fm_reads_a_weights_rows_as_given(monkeypatch, activation):
    from scorch._core import ops

    made = _spy_canonical(monkeypatch)
    crow, col, values = topk_rows(200, 900, 10)
    weight = _stensor(crow, col, values, 200, 900)
    x_fm = torch.rand(900, 24, generator=torch.Generator().manual_seed(10))
    bias = torch.rand(200, generator=torch.Generator().manual_seed(11)) - 0.5
    got = ops.sparse_linear_fm(x_fm, weight, bias=bias, activation=activation)
    want = reference(crow, col, values, 200, 900, x_fm) + bias.double()[:, None]
    if activation == "relu":
        want = torch.relu(want)
    assert_matches(got, want)
    assert made == [] and weight.storage.unordered_levels == (1,)
