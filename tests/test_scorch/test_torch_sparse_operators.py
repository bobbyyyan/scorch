"""torch's own ``+`` and ``-`` of sparse tensors, served by Scorch's kernels
(scorch._core.torch_operators, csrc/torch_sparse_operators.cpp).

The merge must return torch's result exactly -- coordinates in torch's order, values bit
for bit (signed zeros included), dtype, coalesced flag, nnz -- so most tests compute each
call twice, with Scorch's kernels and inside ``torch_operators.torch_kernels()``, and compare.
CSR and CSC sums are compared with a dense reference here, since torch computes them only when
built with MKL; test_torch_sparse_rounding.py compares them with torch's kernel where it does,
and every rounding of ``y + alpha * x`` with values that are not integers."""

import pytest
import torch

import scorch
from scorch._core import elementwise
from scorch._core import torch_operators as T
from scorch._core._native import load_torch_sparse

FLOATS = [torch.float32, torch.float64, torch.float16, torch.bfloat16]
INTEGERS = [torch.int8, torch.int32, torch.int64]
COMPLEX = [torch.complex64, torch.complex128]


def _values(n, dense, dtype, g):
    shape = (n,) + tuple(dense)
    if dtype is torch.bool:
        return torch.rand(shape, generator=g) < 0.5
    if dtype.is_complex:
        real = torch.rand(shape, generator=g, dtype=torch.float64) * 2 - 1
        imag = torch.rand(shape, generator=g, dtype=torch.float64) * 2 - 1
        return torch.complex(real, imag).to(dtype)
    if dtype.is_floating_point:
        values = (torch.rand(shape, generator=g, dtype=torch.float64) * 2 - 1).to(dtype)
        # A stored -0.0 and +0.0 now and then: torch's result turns -0 into +0.
        values[torch.rand(shape, generator=g) < 0.05] = -0.0
        values[torch.rand(shape, generator=g) < 0.05] = 0.0
        return values
    return torch.randint(-5, 6, shape, generator=g).to(dtype)


def coo(
    shape, density, dtype=torch.float64, seed=0, coalesced=True, dense=(), rows=None
):
    """A random torch COO tensor; not coalesced: entries shuffled and some repeated.
    rows: keep only entries whose first coordinate is in this range."""
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(shape, generator=g) < density
    if rows is not None:
        keep = torch.zeros(shape, dtype=torch.bool)
        keep[rows[0] : rows[1]] = True
        mask &= keep
    indices = mask.nonzero().t().contiguous()
    if not coalesced and indices.shape[1]:
        n = indices.shape[1]
        extra = torch.randint(0, n, (max(1, n // 3),), generator=g)
        order = torch.cat([torch.randperm(n, generator=g), extra])
        indices = indices[:, order]
    values = _values(indices.shape[1], dense, dtype, g)
    tensor = torch.sparse_coo_tensor(indices, values, tuple(shape) + tuple(dense))
    return tensor.coalesce() if coalesced else tensor


def torch_answer(fn):
    with T.torch_kernels():
        return fn()


# Value dtypes torch's COO + COO kernel is not built for (torch 2.13: "cadd_sparse" not
# implemented for 'Half' and 'Bool'): torch refuses those sums and Scorch's merge computes them.
TORCH_REFUSES_COO_SUM = (torch.float16, torch.bool)


def coo_sum_reference(op, a, b, alpha):
    """torch's answer for OPS[op](a, b, alpha). For a dtype torch refuses (both operands
    storing values), after checking that it refuses: torch's answer with the values widened
    (float16 to float32, bool to uint8) and converted back. With alpha one that is the value
    torch's arithmetic gives in the narrow dtype: a float16 sum is computed in float and
    rounded once, and a bool sum is a logical or."""
    dtype = torch.promote_types(a.dtype, b.dtype)
    if dtype not in TORCH_REFUSES_COO_SUM or a._nnz() == 0 or b._nnz() == 0:
        return torch_answer(lambda: OPS[op](a, b, alpha))
    assert alpha is True or alpha == 1
    with pytest.raises(NotImplementedError, match="cadd_sparse"):
        torch_answer(lambda: OPS[op](a, b, alpha))
    wide = torch.float32 if dtype is torch.float16 else torch.uint8
    r = torch_answer(lambda: OPS[op](a.to(wide), b.to(wide), 1))
    return torch.sparse_coo_tensor(
        r._indices(),
        r._values().to(dtype),
        r.shape,
        is_coalesced=a.is_coalesced() and b.is_coalesced(),
    )


def assert_torchs(ours, theirs):
    assert ours.layout == theirs.layout
    assert ours.dtype == theirs.dtype
    assert ours.shape == theirs.shape
    if ours.layout is torch.sparse_coo:
        assert ours.is_coalesced() == theirs.is_coalesced()
        assert ours._nnz() == theirs._nnz()
        assert torch.equal(ours._indices(), theirs._indices())
        ours_values, theirs_values = ours._values(), theirs._values()
    else:
        ours_values, theirs_values = ours, theirs
    assert torch.equal(ours_values, theirs_values)
    if ours_values.dtype.is_floating_point:
        assert torch.equal(torch.signbit(ours_values), torch.signbit(theirs_values))


@pytest.fixture(autouse=True)
def _installed():
    assert T.installed(), "import scorch installs the kernels"
    T.reset_counts()
    yield


SHAPES = [(60,), (30, 40), (6, 7, 8)]
OPS = {
    "add": lambda a, b, alpha: torch.add(a, b, alpha=alpha),
    "sub": lambda a, b, alpha: torch.sub(a, b, alpha=alpha),
    "+": lambda a, b, alpha: a + b,
    "-": lambda a, b, alpha: a - b,
}


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("dtype", FLOATS + INTEGERS + COMPLEX + [torch.bool], ids=str)
@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("coalesced", [True, False], ids=["coalesced", "uncoalesced"])
def test_a_coo_sum_is_torchs(shape, dtype, op, coalesced):
    if dtype is torch.bool and op in ("sub", "-"):
        pytest.skip("torch refuses bool subtraction (test_torchs_errors_stand)")
    a = coo(shape, 0.3, dtype, seed=1, coalesced=coalesced)
    b = coo(shape, 0.3, dtype, seed=2, coalesced=coalesced)
    alpha = True if dtype is torch.bool else 1
    T.reset_counts()
    ours = OPS[op](a, b, alpha)
    assert T.counts()["native"] == 1
    assert_torchs(ours, coo_sum_reference(op, a, b, alpha))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("alpha", [0.1, 3.3])
def test_a_half_precision_alpha_is_torchs(dtype, alpha):
    # torch rounds alpha to the half type, scales in float (at::opmath_type) and rounds to the
    # half type once per step; an alpha a half type cannot hold shows where the rounding
    # happens. torch refuses float16 (TORCH_REFUSES_COO_SUM): Scorch's sum is compared with
    # the float64 one, to the half type's precision.
    a = coo((30, 40), 0.3, dtype, seed=37)
    b = coo((30, 40), 0.3, dtype, seed=38)
    ours = torch.add(a, b, alpha=alpha)
    if dtype in TORCH_REFUSES_COO_SUM:
        with pytest.raises(NotImplementedError, match="cadd_sparse"):
            torch_answer(lambda: torch.add(a, b, alpha=alpha))
        exact = torch_answer(lambda: torch.add(a.double(), b.double(), alpha=alpha))
        assert torch.equal(ours._indices(), exact._indices())
        assert torch.allclose(
            ours._values().double(), exact._values(), rtol=2e-3, atol=1e-3
        )
    else:
        assert_torchs(ours, torch_answer(lambda: torch.add(a, b, alpha=alpha)))


def test_a_complex_infinity_is_torchs():
    # torch multiplies each value by one; 1 * (inf + 1j) is nan + inf j, not inf + 1j.
    a = coo((10, 10), 0.3, torch.complex128, seed=39)
    b = coo((10, 10), 0.3, torch.complex128, seed=40)
    a._values()[0] = complex(float("inf"), 1.0)
    b._values()[1] = complex(2.0, float("-inf"))
    ours, theirs = a + b, torch_answer(lambda: a + b)
    assert torch.equal(ours._indices(), theirs._indices())
    assert torch.equal(ours._values().isnan(), theirs._values().isnan())
    finite = ~theirs._values().isnan()
    assert torch.equal(ours._values()[finite], theirs._values()[finite])


# float16 with alpha other than one: test_a_half_precision_alpha_is_torchs.
@pytest.mark.parametrize(
    "dtype", [d for d in FLOATS if d is not torch.float16] + INTEGERS + COMPLEX, ids=str
)
@pytest.mark.parametrize("alpha", [2, -3])
@pytest.mark.parametrize("op", ["add", "sub"])
def test_alpha_is_torchs(dtype, alpha, op):
    a = coo((30, 40), 0.3, dtype, seed=3)
    b = coo((30, 40), 0.3, dtype, seed=4)
    assert_torchs(OPS[op](a, b, alpha), torch_answer(lambda: OPS[op](a, b, alpha)))


@pytest.mark.parametrize("alpha", [0.5, 2.5])
def test_a_floating_alpha_is_torchs(alpha):
    a = coo((30, 40), 0.3, torch.float32, seed=5)
    b = coo((30, 40), 0.3, torch.float32, seed=6)
    assert_torchs(
        torch.add(a, b, alpha=alpha), torch_answer(lambda: torch.add(a, b, alpha=alpha))
    )


@pytest.mark.parametrize(
    "left, right",
    [
        (torch.int32, torch.float32),
        (torch.float32, torch.float64),
        (torch.int64, torch.bool),
        (torch.bool, torch.float16),
        (torch.int8, torch.int64),
        (torch.float32, torch.complex64),
    ],
    ids=str,
)
def test_mixed_dtypes_are_torchs(left, right):
    a = coo((30, 40), 0.3, left, seed=7)
    b = coo((30, 40), 0.3, right, seed=8)
    assert_torchs(a + b, coo_sum_reference("+", a, b, 1))


@pytest.mark.parametrize("coalesced", [True, False], ids=["coalesced", "uncoalesced"])
def test_dense_modes_are_torchs(coalesced):
    a = coo((20, 30), 0.3, seed=9, coalesced=coalesced, dense=(3, 2))
    b = coo((20, 30), 0.3, seed=10, coalesced=coalesced, dense=(3, 2))
    assert_torchs(a - b, torch_answer(lambda: a - b))
    assert T.counts()["native"] == 1


@pytest.mark.parametrize("empty", ["left", "right", "both"])
@pytest.mark.parametrize(
    "left, right, alpha",
    [
        (torch.float64, torch.float64, 1),
        (torch.int64, torch.float32, 2.5),
        (torch.float32, torch.int64, 2.5),
        (torch.float64, torch.int64, 2.5),
    ],
    ids=str,
)
@pytest.mark.parametrize("coalesced", [True, False], ids=["coalesced", "uncoalesced"])
def test_an_empty_operand_is_torchs(empty, left, right, alpha, coalesced):
    a = coo((30, 40), 0.0 if empty in ("left", "both") else 0.3, left, 11, coalesced)
    b = coo((30, 40), 0.0 if empty in ("right", "both") else 0.3, right, 12, coalesced)
    for op in ("add", "sub"):
        T.reset_counts()
        ours = OPS[op](a, b, alpha)
        assert T.counts()["native"] == 1
        assert_torchs(ours, torch_answer(lambda: OPS[op](a, b, alpha)))


def test_an_empty_operand_with_another_split_is_torchs():
    # An operand that stores nothing may split the modes differently: torch returns the other
    # operand (or alpha times it) before it compares the splits.
    shape = (6, 7, 3)
    hybrid = coo((6, 7), 0.4, seed=41, dense=(3,))
    empty = torch.sparse_coo_tensor(
        torch.empty(3, 0, dtype=torch.long), torch.empty(0), shape
    )
    for x, y in ((hybrid, empty), (empty, hybrid)):
        assert_torchs(x + y, torch_answer(lambda: x + y))
        assert_torchs(
            torch.sub(x, y, alpha=2), torch_answer(lambda: torch.sub(x, y, alpha=2))
        )
    ours, theirs = empty.clone(), empty.clone()
    ours += hybrid
    with T.torch_kernels():
        theirs += hybrid
    assert (ours.sparse_dim(), ours.dense_dim()) == (
        theirs.sparse_dim(),
        theirs.dense_dim(),
    )
    assert_torchs(ours, theirs)


def test_repeated_coordinates_past_the_element_count_are_torchs():
    # Not coalesced, with more stored entries between them than the tensor has elements:
    # torch (2.13) leaves its result as merged, not coalesced.
    indices = torch.tensor([[0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 1]])
    a = torch.sparse_coo_tensor(indices, torch.arange(6.0), (2, 2))
    b = torch.sparse_coo_tensor(indices.flip(1), torch.arange(6.0) * 10, (2, 2))
    assert_torchs(a + b, torch_answer(lambda: a + b))


@pytest.mark.parametrize(
    "case", ["independent", "same pattern", "disjoint rows", "one inside the other"]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_parallel_merge_is_torchs(case, dtype):
    # Past the parallel threshold, with patterns that move the chunks' split points.
    shape = (500, 500)
    if case == "independent":
        a, b = coo(shape, 0.2, dtype, seed=13), coo(shape, 0.2, dtype, seed=14)
    elif case == "same pattern":
        a = coo(shape, 0.2, dtype, seed=13)
        b = torch.sparse_coo_tensor(a._indices(), a._values() * 3, shape).coalesce()
    elif case == "disjoint rows":
        a = coo(shape, 0.4, dtype, seed=13, rows=(0, 250))
        b = coo(shape, 0.4, dtype, seed=14, rows=(250, 500))
    else:
        a = coo(shape, 0.4, dtype, seed=13)
        b = coo(shape, 0.4, dtype, seed=14, rows=(200, 210))
    assert a._nnz() + b._nnz() >= 2 * parallel_minimum("MERGE_MIN_PART")
    theirs = torch_answer(lambda: a + b)
    assert_torchs(a + b, theirs)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        assert_torchs(a + b, theirs)
    finally:
        torch.set_num_threads(threads)


def parallel_minimum(name):
    """The work a part of a parallel loop gets at least (scorch_torch_sparse's loop_parts):
    a loop runs in parallel from twice this much."""
    return getattr(load_torch_sparse(), name)


def _random_values(t, seed):
    """t with values that are not integers (each product rounded), both signs."""
    g = torch.Generator().manual_seed(seed)
    v = (torch.rand(t._values().shape, generator=g, dtype=torch.float64) * 4 - 2).to(t.dtype)
    return torch.sparse_coo_tensor(t._indices(), v, t.shape).coalesce()


def _with_index_layout(t, layout):
    """t (coalesced) with its indices narrowed from a larger array, as torch's coalesce leaves
    them, or transposed (an entry's coordinates not adjacent)."""
    indices = t._indices()
    if layout == "narrowed":
        wide = torch.zeros(indices.shape[0], indices.shape[1] + 7, dtype=torch.int64)
        wide[:, : indices.shape[1]] = indices
        indices = wide[:, : indices.shape[1]]
        assert not indices.is_contiguous() and indices.stride(1) == 1
    else:
        indices = indices.t().contiguous().t()
        assert indices.stride(1) != 1
    u = torch.sparse_coo_tensor(indices, t._values(), t.shape, is_coalesced=True)
    assert u._indices().stride() == indices.stride()
    return u


@pytest.mark.parametrize("op", ["coo + coo", "strided + coo", "strided += coo", "to_dense"])
@pytest.mark.parametrize("index_layout", ["narrowed", "transposed"])
@pytest.mark.parametrize("shape", [(300, 400), (20, 30, 40)], ids=str)
def test_indices_are_read_in_place(op, index_layout, shape):
    # Scorch reads a COO tensor's indices where they are (copied only when an entry's
    # coordinates are not adjacent); the result is torch's bit for bit either way.
    a = _with_index_layout(_random_values(coo(shape, 0.2, torch.float64, 71), 72), index_layout)
    b = _with_index_layout(_random_values(coo(shape, 0.2, torch.float64, 73), 74), index_layout)
    strided = torch.rand(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(75))
    call = {
        "coo + coo": lambda: a + b,
        "strided + coo": lambda: strided + b,
        "strided += coo": lambda: strided.clone().add_(b),
        "to_dense": lambda: a.to_dense(),
    }[op]
    theirs = torch_answer(call)
    T.reset_counts()
    ours = call()
    assert T.counts()["native"] == 1
    assert_torchs(ours, theirs)


# The pieces of the parallel loops (scorch_torch_sparse's parallel_loop): a strided result cut
# into ranges of elements that cross rows (few rows), of value blocks (dense modes), or of rows
# (a fill that converts the strided operand, or reads one that is not contiguous); stored
# entries cut at row boundaries (in place into a strided tensor, CSR + CSR); the COO merge's
# chunks. Each is compared with torch's kernel bit for bit at several thread counts, so with
# the work cut into different parts and pieces.
PARALLEL_CASES = {
    "strided + coo, few rows": ("+", (3, 50_000), "coo", 0.05, ()),
    "strided + coo with dense modes, few rows": ("+", (3, 20_000), "coo", 0.05, (4,)),
    "strided + csr, few rows": ("+", (3, 50_000), "csr", 0.05, ()),
    "strided + csr": ("+", (600, 600), "csr", 0.05, ()),
    "float32 strided + float64 coo": ("+ converted", (300, 400), "coo", 0.05, ()),
    "strided not contiguous + csr": ("+ transposed", (400, 300), "csr", 0.05, ()),
    "to_dense, few rows": ("to_dense", (3, 50_000), "coo", 0.05, ()),
    "to_dense with dense modes, few rows": ("to_dense", (2, 30_000), "coo", 0.05, (3,)),
    "strided += coo": ("+=", (600, 600), "coo", 0.05, ()),
    "strided += csr": ("+=", (600, 600), "csr", 0.05, ()),
    "strided += csc": ("+=", (600, 600), "csc", 0.05, ()),
    "coo + coo": ("sparse +", (600, 600), "coo", 0.02, ()),
    "csr + csr": ("sparse +", (600, 600), "csr", 0.02, ()),
}


@pytest.mark.parametrize("case", PARALLEL_CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
@pytest.mark.parametrize("threads", [1, 2, 3, None], ids=str)
def test_parallel_pieces_are_torchs(case, dtype, threads):
    op, shape, layout, density, dense_modes = PARALLEL_CASES[case]
    a = _random_values(coo(shape, density, dtype, 61, dense=dense_modes), 62)
    b = _random_values(coo(shape, density, dtype, 63, dense=dense_modes), 64)
    if layout == "csr":
        a, b = a.to_sparse_csr(), b.to_sparse_csr()
    elif layout == "csc":
        a, b = a.to_sparse_csc(), b.to_sparse_csc()
    g = torch.Generator().manual_seed(65)
    full = tuple(shape) + dense_modes
    strided = (torch.rand(full, generator=g, dtype=torch.float64) * 4 - 2).to(dtype)
    if op == "+ converted":
        strided = strided.float()
        a = a.double()
    elif op == "+ transposed":
        strided = strided.reshape(shape[1], shape[0]).t()
        assert not strided.is_contiguous()
    if op == "to_dense":
        work, minimum = strided.numel(), "FILL_MIN_PART"
        call = lambda: a.to_dense()  # noqa: E731
    elif op == "+=":
        work, minimum = b._nnz(), "SCATTER_MIN_PART"
        call = lambda: strided.clone().add_(b)  # noqa: E731
    elif op == "sparse +":
        work, minimum = a._nnz() + b._nnz(), "MERGE_MIN_PART"
        call = lambda: a + b  # noqa: E731
    else:
        work, minimum = strided.numel(), "FILL_MIN_PART"
        call = lambda: strided + a  # noqa: E731
    assert work >= 2 * parallel_minimum(minimum)  # parallel at two threads or more
    if op == "sparse +" and layout == "csr" and not torch.backends.mkl.is_available():
        theirs = (a.to_dense() + b.to_dense()).to_sparse_csr()  # torch refuses without MKL
    else:
        theirs = torch_answer(call)
    saved = torch.get_num_threads()
    torch.set_num_threads(threads or saved)
    try:
        T.reset_counts()
        ours = call()
        assert T.counts()["native"] == 1
    finally:
        torch.set_num_threads(saved)
    if ours.layout is torch.sparse_csr:
        assert theirs.layout is torch.sparse_csr
        assert torch.equal(ours.crow_indices(), theirs.crow_indices())
        assert torch.equal(ours.col_indices(), theirs.col_indices())
        ours, theirs = ours.values(), theirs.values()
        if not torch.backends.mkl.is_available():  # compared with a dense sum, not MKL's
            assert torch.allclose(ours, theirs)
            return
    assert_torchs(ours, theirs)


@pytest.mark.parametrize("op", ["+=", "-=", "add_", "sub_"])
@pytest.mark.parametrize("layout", ["coo", "csr"])
def test_in_place_keeps_the_tensor(op, layout):
    def make(seed):
        t = coo((30, 40), 0.3, seed=seed)
        return t.to_sparse_csr() if layout == "csr" else t

    a, b = make(15), make(16)
    reference = a.to_dense()
    expected = (
        reference + b.to_dense() if op in ("+=", "add_") else reference - b.to_dense()
    )
    if op in ("add_", "sub_"):
        expected = reference + (2 if op == "add_" else -2) * b.to_dense()
    target = a
    if op == "+=":
        target += b
    elif op == "-=":
        target -= b
    elif op == "add_":
        target.add_(b, alpha=2)
    else:
        target.sub_(b, alpha=2)
    assert target is a
    assert torch.equal(a.to_dense(), expected)
    if layout == "coo":
        theirs = torch_answer(lambda: _inplace(make(15), make(16), op))
        assert_torchs(a, theirs)


def _inplace(a, b, op):
    if op == "+=":
        a += b
    elif op == "-=":
        a -= b
    elif op == "add_":
        a.add_(b, alpha=2)
    else:
        a.sub_(b, alpha=2)
    return a


def test_in_place_promotion_is_refused_as_torch_refuses():
    a = coo((10, 10), 0.3, torch.int64, seed=17)
    b = coo((10, 10), 0.3, torch.float32, seed=18)
    with pytest.raises(RuntimeError) as ours:
        a.add_(b)
    with pytest.raises(RuntimeError) as theirs:
        torch_answer(lambda: a.add_(b))
    assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize("layout", [torch.sparse_csr, torch.sparse_csc], ids=str)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=str)
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.int64, torch.complex64], ids=str
)
@pytest.mark.parametrize("op", ["+", "-", "add alpha"])
@pytest.mark.parametrize(
    "shape, density", [((30, 40), 0.3), ((400, 300), 0.3)], ids=str
)
def test_a_compressed_sum(layout, index_dtype, dtype, op, shape, density):
    def make(seed):
        dense = coo(shape, density, dtype, seed=seed).to_dense()
        if layout is torch.sparse_csr:
            sparse = dense.to_sparse_csr()
            return (
                torch.sparse_csr_tensor(
                    sparse.crow_indices().to(index_dtype),
                    sparse.col_indices().to(index_dtype),
                    sparse.values(),
                    shape,
                ),
                dense,
            )
        sparse = dense.to_sparse_csc()
        return (
            torch.sparse_csc_tensor(
                sparse.ccol_indices().to(index_dtype),
                sparse.row_indices().to(index_dtype),
                sparse.values(),
                shape,
            ),
            dense,
        )

    (a, da), (b, db) = make(19), make(20)
    # Complex values with alpha other than one, where torch has MKL: torch's kernel computes
    # the sum (MKL's rounding of a complex product, which Scorch does not reproduce), so the
    # result is torch's and is compared with torch's (test_torch_sparse_rounding.py too).
    left_to_torch = (
        op == "add alpha"
        and dtype.is_complex
        and torch.backends.mkl.is_available()
        and layout is torch.sparse_csr
    )
    T.reset_counts()
    if op == "+":
        ours, expected = a + b, da + db
    elif op == "-":
        ours, expected = a - b, da - db
    else:
        T.reset_counts()
        # torch's dense sum with alpha, which (like the merge, and torch's COO kernel) rounds
        # t + 3 * s once for float and double values.
        ours, expected = torch.add(a, b, alpha=3), torch.add(da, db, alpha=3)
    assert T.counts()["torch" if left_to_torch else "native"] == 1
    assert ours.layout is layout
    assert ours.dtype == dtype
    if left_to_torch:
        theirs = torch_answer(lambda: torch.add(a, b, alpha=3))
        assert torch.equal(ours.to_dense(), theirs.to_dense())
        assert torch.allclose(ours.to_dense(), expected)
    else:
        assert torch.equal(ours.to_dense(), expected)
    compressed, plain = (
        (ours.crow_indices(), ours.col_indices())
        if layout is torch.sparse_csr
        else (ours.ccol_indices(), ours.row_indices())
    )
    assert compressed.dtype == index_dtype and plain.dtype == index_dtype
    # The union of the operands' structures, each row's plain indices increasing.
    union = (da != 0) | (db != 0)
    assert int(compressed[-1]) == int(union.sum())
    for row in range(compressed.numel() - 1):
        segment = plain[compressed[row] : compressed[row + 1]]
        assert bool((segment[1:] > segment[:-1]).all())


ROUTED = {
    "coo + broadcast coo": (
        lambda: coo((4, 5), 0.5, seed=21),
        lambda: coo((1, 5), 0.8, seed=22),
    ),
    "coo + lower-rank coo": (
        lambda: coo((4, 5), 0.5, seed=21),
        lambda: coo((5,), 0.8, seed=23),
    ),
    "both broadcast": (
        lambda: coo((4, 1), 0.8, seed=24),
        lambda: coo((1, 5), 0.8, seed=25),
    ),
    "coo + strided row": (
        lambda: coo((4, 5), 0.5, seed=21),
        lambda: torch.rand(5, dtype=torch.float64),
    ),
    "strided + broadcast coo": (
        lambda: torch.rand(4, 5, dtype=torch.float64),
        lambda: coo((1, 5), 0.8, seed=22),
    ),
    "coo + csr": (
        lambda: coo((4, 5), 0.5, seed=21),
        lambda: coo((4, 5), 0.5, seed=26).to_sparse_csr(),
    ),
    "csr + coo": (
        lambda: coo((4, 5), 0.5, seed=21).to_sparse_csr(),
        lambda: coo((4, 5), 0.5, seed=26),
    ),
    "csr + csc": (
        lambda: coo((4, 5), 0.5, seed=21).to_sparse_csr(),
        lambda: coo((4, 5), 0.5, seed=26).to_sparse_csc(),
    ),
    "csr + broadcast csr": (
        lambda: coo((4, 5), 0.5, seed=21).to_sparse_csr(),
        lambda: coo((1, 5), 0.8, seed=22).to_sparse_csr(),
    ),
}


@pytest.mark.parametrize("case", list(ROUTED))
@pytest.mark.parametrize("op", ["+", "-"])
def test_a_call_torch_refuses_is_scorchs(case, op):
    make_a, make_b = ROUTED[case]
    a, b = make_a(), make_b()
    with pytest.raises(RuntimeError):
        torch_answer(lambda: a + b if op == "+" else a - b)
    ours = a + b if op == "+" else a - b
    expected = elementwise.add(a, b) if op == "+" else elementwise.sub(a, b)
    dense = lambda x: x.to_dense() if x.layout is not torch.strided else x  # noqa: E731
    reference = dense(a) + dense(b) if op == "+" else dense(a) - dense(b)
    assert T.counts()["routed"] == 1
    assert ours.layout == expected.layout
    assert torch.allclose(dense(ours), reference)


@pytest.mark.parametrize("number", [2, 1.5])
def test_a_number_is_scorchs(number):
    a = coo((4, 5), 0.5, seed=27)
    for ours, reference in (
        (a + number, a.to_dense() + number),
        (number + a, number + a.to_dense()),
        (a - number, a.to_dense() - number),
        (number - a, number - a.to_dense()),
    ):
        assert ours.layout is torch.strided
        assert torch.allclose(ours, reference)


def test_in_place_with_a_broadcast_operand():
    a = coo((4, 5), 0.5, seed=28)
    b = coo((5,), 0.8, seed=29)
    expected = a.to_dense() + b.to_dense()
    target = a
    target += b
    assert target is a and a.layout is torch.sparse_coo
    assert torch.allclose(a.to_dense(), expected)


@pytest.mark.parametrize(
    "make",
    [
        lambda: (coo((4, 5), 0.5, seed=30), coo((3, 5), 0.5, seed=31)),
        lambda: (
            coo((4, 5), 0.5, torch.bool, seed=30),
            coo((4, 5), 0.5, torch.bool, seed=31),
        ),
    ],
    ids=["shapes that do not broadcast", "bool minus bool"],
)
def test_torchs_errors_stand(make):
    a, b = make()
    with pytest.raises(RuntimeError) as ours:
        a - b
    with pytest.raises(RuntimeError) as theirs:
        torch_answer(lambda: a - b)
    assert str(ours.value) == str(theirs.value)


def test_dense_calls_never_reach_the_kernels():
    x, y = torch.rand(3, 4), torch.rand(3, 4)
    x + y
    x - y
    x += y
    assert T.counts() == {"native": 0, "routed": 0, "torch": 0}


def _integral_values(dtype, shape, seed):
    # Small integers, held exactly in every dtype here: a sum of them, or alpha times one,
    # does not depend on the order repeated coordinates are added in or on whether a multiply
    # and an add are fused.
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-8, 9, shape, generator=g).to(dtype)


def _sparse(
    layout, shape, density, dtype, seed, coalesced=True, dense=(), integral=True
):
    t = coo(shape, density, dtype, seed=seed, coalesced=coalesced, dense=dense)
    if integral:
        values = _integral_values(dtype, t._values().shape, seed + 1000)
        t = torch.sparse_coo_tensor(t._indices(), values, t.shape)
        t = t.coalesce() if coalesced else t
    if layout == "csr":
        return t.to_sparse_csr()
    if layout == "csc":
        return t.to_sparse_csc()
    return t


STRIDED_LAYOUTS = ["coo", "coo uncoalesced", "coo hybrid", "csr", "csc"]


@pytest.mark.parametrize("layout", STRIDED_LAYOUTS)
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.int64, torch.complex64], ids=str
)
@pytest.mark.parametrize("op", ["add", "sub"])
@pytest.mark.parametrize("alpha", [1, 3])
@pytest.mark.parametrize("shape", [(30, 40), (400, 300)], ids=str)
def test_strided_plus_sparse(layout, dtype, op, alpha, shape):
    base = layout.split()[0]
    dense_modes = (3,) if layout == "coo hybrid" else ()
    sparse = _sparse(
        base, shape, 0.3, dtype, 42, layout != "coo uncoalesced", dense_modes
    )
    strided = _integral_values(dtype, tuple(shape) + dense_modes, 44)
    expected = OPS[op](strided, sparse.to_dense(), alpha)
    T.reset_counts()
    ours = OPS[op](strided, sparse, alpha)
    assert T.counts()["native"] == 1
    assert ours.layout is torch.strided and ours.dtype == dtype
    assert torch.equal(ours, expected)
    if op == "add" or base == "coo":  # torch refuses CSR and CSC subtraction
        assert torch.equal(ours, torch_answer(lambda: OPS[op](strided, sparse, alpha)))


@pytest.mark.parametrize("layout", ["coo", "coo hybrid", "csr", "csc"])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
)
def test_strided_plus_sparse_rounds_as_torch(layout, dtype):
    # Values that are not integers, alpha 1: each element rounded once, as torch rounds it.
    base = layout.split()[0]
    dense_modes = (3,) if layout == "coo hybrid" else ()
    sparse = _sparse(
        base, (300, 200), 0.3, dtype, 50, True, dense_modes, integral=False
    )
    strided = torch.rand((300, 200) + dense_modes, dtype=torch.float64).to(dtype)
    assert_torchs(strided + sparse, torch_answer(lambda: strided + sparse))


@pytest.mark.parametrize("layout", STRIDED_LAYOUTS)
@pytest.mark.parametrize("op", ["add", "sub"])
@pytest.mark.parametrize("alpha", [1, 3])
def test_sparse_plus_strided(layout, op, alpha):
    # torch refuses COO first (CSR and CSC first it computes): compared with the dense sum.
    shape, dtype = (30, 40), torch.float64
    base = layout.split()[0]
    dense_modes = (3,) if layout == "coo hybrid" else ()
    sparse = _sparse(
        base, shape, 0.3, dtype, 45, layout != "coo uncoalesced", dense_modes
    )
    strided = _integral_values(dtype, tuple(shape) + dense_modes, 46)
    T.reset_counts()
    ours = OPS[op](sparse, strided, alpha)
    assert T.counts()["native"] == 1
    assert ours.layout is torch.strided
    assert torch.equal(ours, OPS[op](sparse.to_dense(), strided, alpha))


@pytest.mark.parametrize("layout", STRIDED_LAYOUTS)
@pytest.mark.parametrize("op", ["+=", "-=", "add_", "sub_"])
def test_in_place_into_strided(layout, op):
    shape, dtype = (300, 200), torch.float64
    base = layout.split()[0]
    dense_modes = (3,) if layout == "coo hybrid" else ()
    sparse = _sparse(
        base, shape, 0.3, dtype, 47, layout != "coo uncoalesced", dense_modes
    )
    start = _integral_values(dtype, tuple(shape) + dense_modes, 48)
    ours = start.clone()
    keep = ours.data_ptr()
    T.reset_counts()
    _inplace(ours, sparse, op)
    assert T.counts()["native"] == 1
    assert ours.data_ptr() == keep
    assert torch.equal(ours, _inplace(start.clone(), sparse.to_dense(), op))
    if op in ("+=", "add_") or base == "coo":
        assert torch.equal(
            ours, torch_answer(lambda: _inplace(start.clone(), sparse, op))
        )


def test_in_place_into_strided_that_is_not_contiguous_is_torchs():
    sparse = coo((20, 30), 0.3, seed=49)
    target = torch.zeros(30, 20, dtype=torch.float64).t()
    expected = target + sparse.to_dense()
    T.reset_counts()
    target += sparse
    assert T.counts() == {"native": 0, "routed": 0, "torch": 1}
    assert torch.equal(target, expected)


def test_torch_kernels_gives_torch_back():
    a, b = coo((4, 5), 0.5, seed=32), coo((5,), 0.5, seed=33)
    with T.torch_kernels():
        assert not T.installed()
        with pytest.raises(RuntimeError):
            a + b
    assert T.installed()
    assert torch.allclose((a + b).to_dense(), a.to_dense() + b.to_dense())


@pytest.mark.parametrize("op", ["+", "-", "alpha"])
def test_gradients_are_torchs(op):
    def run():
        a = coo((20, 30), 0.3, seed=34).requires_grad_()
        b = coo((20, 30), 0.3, seed=35).requires_grad_()
        if op == "+":
            out = a + b
        elif op == "-":
            out = a - b
        else:
            out = torch.add(a, b, alpha=2.5)
        weights = torch.arange(600, dtype=torch.float64).reshape(20, 30)
        (out.to_dense() * weights).sum().backward()
        return a.grad, b.grad

    ours, theirs = run(), torch_answer(run)
    for g_ours, g_theirs in zip(ours, theirs):
        assert g_ours.layout == g_theirs.layout
        assert torch.equal(g_ours.to_dense(), g_theirs.to_dense())


def test_a_routed_sum_has_gradients():
    a = coo((4, 5), 0.5, seed=36).requires_grad_()
    b = torch.rand(5, dtype=torch.float64, requires_grad=True)
    out = a + b
    weights = torch.arange(20, dtype=torch.float64).reshape(4, 5)
    (out * weights).sum().backward()
    assert torch.allclose(a.grad.to_dense(), weights)
    assert torch.allclose(b.grad, weights.sum(0))


@pytest.mark.parametrize("layout", ["coo", "csr", "csc"])
def test_in_place_into_a_view_with_an_offset(layout):
    # A contiguous view that starts past its storage's first element. torch 2.13's COO kernel
    # adds the storage offset to a pointer that already includes it, so it writes the sum
    # that many elements too far (rows 2-3 here instead of 1-2); Scorch's writes the view.
    sparse = _sparse(layout, (2, 3), 0.6, torch.float64, 51)
    base = torch.zeros(4, 3, dtype=torch.float64)
    view = base[1:3]
    assert view.is_contiguous() and view.storage_offset() == 3
    T.reset_counts()
    view += sparse
    assert T.counts()["native"] == 1
    expected = torch.zeros(4, 3, dtype=torch.float64)
    expected[1:3] = sparse.to_dense()
    assert torch.equal(base, expected)


# torch's COO to_dense (2.13) is zeros(...).add_(coo), so after `import scorch` its add_ is
# Scorch's; Scorch serves aten::_to_dense for COO as well, fusing the zero fill into the
# additions. The result must be torch's bit for bit: a stored -0.0 becomes +0.0 (0 + -0.0),
# and repeated coordinates are added in stored order.
TO_DENSE_CASES = {
    "2-D": dict(shape=(300, 200), density=0.3),
    "2-D, parallel blocks": dict(shape=(600, 600), density=0.2),
    "1-D": dict(shape=(5000,), density=0.3),
    "3-D": dict(shape=(20, 30, 40), density=0.3),
    "hybrid": dict(shape=(300, 200), density=0.3, dense=(3,)),
    "one row": dict(shape=(1, 700), density=0.5),
    "nothing stored": dict(shape=(30, 40), density=0.0),
    "no rows": dict(shape=(0, 40), density=0.3),
}


@pytest.mark.parametrize("case", TO_DENSE_CASES)
@pytest.mark.parametrize("dtype", FLOATS + INTEGERS + COMPLEX + [torch.bool], ids=str)
@pytest.mark.parametrize("coalesced", [True, False])
def test_to_dense_is_torchs(case, dtype, coalesced):
    c = TO_DENSE_CASES[case]
    t = coo(
        c["shape"],
        c["density"],
        dtype,
        52,
        coalesced=coalesced,
        dense=c.get("dense", ()),
    )
    theirs = torch_answer(lambda: t.to_dense())
    # With torch's kernels back, the reference ran none of Scorch's.
    assert T.counts() == {"native": 0, "routed": 0, "torch": 0}
    ours = t.to_dense()
    assert T.counts() == {"native": 1, "routed": 0, "torch": 0}
    assert ours.is_contiguous()
    assert_torchs(ours, theirs)


def test_to_dense_with_a_dtype_is_refused_as_torch_refuses():
    t = coo((4, 5), 0.5, seed=53)
    with pytest.raises(RuntimeError, match="dtype argument is not supported"):
        torch_answer(lambda: t._to_dense(dtype=torch.float32))
    T.reset_counts()
    with pytest.raises(RuntimeError, match="dtype argument is not supported"):
        t._to_dense(dtype=torch.float32)
    assert T.counts()["torch"] == 1


@pytest.mark.parametrize("masked_grad", [None, True, False])
def test_to_dense_gradients_are_torchs(masked_grad):
    def run():
        a = coo((20, 30), 0.3, seed=54).requires_grad_()
        weights = torch.arange(600, dtype=torch.float64).reshape(20, 30)
        dense = (
            a.to_dense() if masked_grad is None else a.to_dense(masked_grad=masked_grad)
        )
        (dense * weights).sum().backward()
        return a.grad

    ours, theirs = run(), torch_answer(run)
    assert ours.layout == theirs.layout
    assert torch.equal(ours.to_dense(), theirs.to_dense())


def _rows_out_of_order(shape, per_row, dtype, seed):
    """A torch CSR matrix whose rows hold `per_row` distinct columns each, in an order that is
    not ascending (torch.topk's order). Legal in torch: its invariant checks are off by
    default, and its own CSR x CSR product returns rows like these."""
    g = torch.Generator().manual_seed(seed)
    rows, cols = shape
    columns = torch.topk(torch.rand(rows, cols, generator=g), per_row, dim=1).indices
    crow = torch.arange(0, rows * per_row + 1, per_row)
    values = (torch.rand(rows * per_row, generator=g, dtype=torch.float64) * 2 - 1).to(dtype)
    with torch.sparse.check_sparse_tensor_invariants(False):
        return torch.sparse_csr_tensor(crow, columns.reshape(-1), values, size=shape)


@pytest.mark.parametrize(
    "shape, per_row", [((3, 50_000), 400), ((600, 600), 30), ((2, 200_000), 64)], ids=str
)
@pytest.mark.parametrize("op", ["strided + csr", "csr + strided", "add alpha=2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
@pytest.mark.parametrize("threads", [1, 2, 3, None], ids=str)
def test_strided_plus_csr_with_rows_out_of_order_is_torchs(shape, per_row, op, dtype, threads):
    """The fill finds the part of a row a piece cuts by binary search, which is right only on a
    row whose columns ascend; a row out of order is read whole instead (fill_and_accumulate).
    Before that, rows of 50,000 columns cut by pieces of 2^15 elements dropped and doubled
    entries (max abs error 5 against torch)."""
    a = _rows_out_of_order(shape, per_row, dtype, 71)
    g = torch.Generator().manual_seed(72)
    strided = (torch.rand(shape, generator=g, dtype=torch.float64) * 4 - 2).to(dtype)
    call = {
        "strided + csr": lambda: strided + a,
        "csr + strided": lambda: a + strided,
        "add alpha=2": lambda: torch.add(strided, a, alpha=2),
    }[op]
    theirs = torch_answer(call)
    saved = torch.get_num_threads()
    torch.set_num_threads(threads or saved)
    try:
        T.reset_counts()
        ours = call()
        assert T.counts()["native"] == 1
    finally:
        torch.set_num_threads(saved)
    assert_torchs(ours, theirs)


@pytest.mark.parametrize("layout", [torch.sparse_csr, torch.sparse_csc], ids=str)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=str)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64], ids=str)
@pytest.mark.parametrize("op", ["+", "-", "add alpha"])
@pytest.mark.parametrize("shape, per_row", [((5, 9), 4), ((400, 3000), 40)], ids=str)
def test_a_compressed_sum_of_rows_out_of_order_stores_each_index_once(
    layout, index_dtype, dtype, op, shape, per_row
):
    """The merge reads two rows in step, which unites them only when both ascend: on rows
    [4, 0, 2] and [2, 4, 1] it stored column 2 twice (right as a dense sum, not as a CSR
    tensor). Rows out of order are sorted first, so each row of the sum ascends and holds each
    index once, and the dense sum is the operands'."""
    outer, inner = shape if layout is torch.sparse_csr else shape[::-1]

    def make(seed):
        g = torch.Generator().manual_seed(seed)
        plain = torch.topk(torch.rand(outer, inner, generator=g), per_row, dim=1).indices
        compressed = torch.arange(0, outer * per_row + 1, per_row)
        values = (torch.rand(outer * per_row, generator=g, dtype=torch.float64) * 8 - 4)
        values = values.to(dtype) if dtype.is_floating_point else (values * 10).to(dtype)
        build = torch.sparse_csr_tensor if layout is torch.sparse_csr else torch.sparse_csc_tensor
        return build(compressed.to(index_dtype), plain.reshape(-1).to(index_dtype), values,
                     shape, check_invariants=False)

    a, b = make(31), make(32)
    da, db = a.to_dense(), b.to_dense()
    T.reset_counts()
    if op == "+":
        ours, expected = a + b, da + db
    elif op == "-":
        ours, expected = a - b, da - db
    else:
        ours, expected = torch.add(a, b, alpha=3), torch.add(da, db, alpha=3)
    assert T.counts()["native"] == 1
    assert ours.layout is layout and ours.dtype == dtype
    assert torch.equal(ours.to_dense(), expected)
    compressed, plain = (
        (ours.crow_indices(), ours.col_indices())
        if layout is torch.sparse_csr
        else (ours.ccol_indices(), ours.row_indices())
    )
    assert compressed.dtype == index_dtype and plain.dtype == index_dtype
    for r in range(outer):
        row = plain[int(compressed[r]) : int(compressed[r + 1])]
        assert bool((row[1:] > row[:-1]).all()), f"row {r} does not ascend: {row.tolist()}"
