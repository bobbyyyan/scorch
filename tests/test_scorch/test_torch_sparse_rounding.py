"""torch's own ``+`` and ``-`` of sparse tensors, served by Scorch, against torch's kernel bit
for bit wherever torch's kernels round ``y + alpha * x`` their own way ("Values" in
csrc/torch_sparse_operators.cpp):

- torch's cpublas axpy: the COO + COO merge, and a strided tensor plus a COO operand that has
  dense modes or is not coalesced;
- torch's own loop: a strided tensor plus a coalesced COO operand without dense modes, or plus
  a CSR or CSC operand;
- MKL's sparse add: CSR + CSR, where torch has MKL;

and the calls Scorch leaves to torch's kernel because torch's result there depends on how a
BLAS rounds or on a path Scorch does not take (values that are not contiguous, a complex alpha
handed to a BLAS, a CSR matrix added to itself).

The values are not integers, so ``alpha * x`` is not exact, and include +0 and -0 (in each
part of a complex value). A call torch's kernel refuses is skipped here:
test_torch_sparse_operators.py covers what Scorch computes then."""

import pytest
import torch

import scorch  # noqa: F401
from scorch._core import torch_operators as T

FLOATING = [torch.float16, torch.bfloat16, torch.float32, torch.float64]
COMPLEX = [torch.complex64, torch.complex128]
DTYPES = FLOATING + COMPLEX + [torch.int64, torch.bool]


def _alphas(dtype):
    if dtype is torch.bool:
        return [True, False]
    if not (dtype.is_floating_point or dtype.is_complex):
        return [1, -1, 3, 0]
    alphas = [1, -1, 0.3, 3, -2.5, 0]
    if dtype.is_complex:
        alphas += [complex(0.3, 0.7), complex(-1.5, 2.25)]
    return alphas


def _values(shape, dtype, g):
    if dtype is torch.bool:
        return torch.rand(shape, generator=g) < 0.5
    if not (dtype.is_floating_point or dtype.is_complex):
        return torch.randint(-50, 51, shape, generator=g).to(dtype)

    def part():
        x = torch.rand(shape, generator=g, dtype=torch.float64) * 4 - 2
        x[torch.rand(shape, generator=g) < 0.05] = 0.0
        x[torch.rand(shape, generator=g) < 0.05] = -0.0
        return x

    if dtype.is_complex:
        return torch.complex(part(), part()).to(dtype)
    return part().to(dtype)


def _coo(shape, density, dtype, seed, coalesced=True, dense=(), contiguous_values=True):
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(shape, generator=g) < density
    indices = mask.nonzero().t().contiguous()
    n = indices.shape[1]
    if not coalesced and n:
        order = torch.cat(
            [
                torch.randperm(n, generator=g),
                torch.randint(0, n, (max(1, n // 3),), generator=g),
            ]
        )
        indices = indices[:, order].contiguous()
    values = _values((indices.shape[1],) + tuple(dense), dtype, g)
    if not contiguous_values:
        values = torch.stack([values, torch.zeros_like(values)], -1)[..., 0]
        assert not values.is_contiguous()
    t = torch.sparse_coo_tensor(
        indices, values, tuple(shape) + tuple(dense), is_coalesced=coalesced
    )
    if not contiguous_values:
        assert not t._values().is_contiguous()
    return t


def _one_entry(shape, dtype, seed):
    """A COO tensor with one stored entry, not marked coalesced."""
    values = _values((1,), dtype, torch.Generator().manual_seed(seed))
    t = torch.sparse_coo_tensor([[5], [7]], values, shape, is_coalesced=False)
    assert not t.is_coalesced() and t._nnz() == 1
    return t


def _compressed(layout, shape, density, dtype, seed, index_dtype=torch.int64):
    t = _coo(shape, density, dtype, seed)
    c = t.to_sparse_csr() if layout == "csr" else t.to_sparse_csc()
    if layout == "csr":
        p, i = c.crow_indices(), c.col_indices()
        return torch.sparse_csr_tensor(
            p.to(index_dtype), i.to(index_dtype), c.values(), c.shape
        )
    p, i = c.ccol_indices(), c.row_indices()
    return torch.sparse_csc_tensor(
        p.to(index_dtype), i.to(index_dtype), c.values(), c.shape
    )


def _strided(shape, dtype, seed):
    return _values(tuple(shape), dtype, torch.Generator().manual_seed(seed))


# LARGE: past every minimum of scorch_torch_sparse's parallel loops (MERGE_MIN_PART and the
# rest), so the parallel kernels.
SMALL, LARGE = (30, 40), (600, 600)

# case -> (make(dtype) -> (first, second), operations). "add_"/"sub_" write into first.
CASES = {
    "coo + coo": (
        lambda d: (_coo(SMALL, 0.3, d, 1), _coo(SMALL, 0.3, d, 2)),
        "add sub add_",
    ),
    "coo + coo not coalesced": (
        lambda d: (_coo(SMALL, 0.3, d, 1, False), _coo(SMALL, 0.3, d, 2, False)),
        "add sub add_",
    ),
    "coo + coo dense modes": (
        lambda d: (
            _coo(SMALL, 0.3, d, 1, dense=(3,)),
            _coo(SMALL, 0.3, d, 2, dense=(3,)),
        ),
        "add sub",
    ),
    "coo + coo 3-D": (
        lambda d: (_coo((6, 7, 8), 0.3, d, 1), _coo((6, 7, 8), 0.3, d, 2)),
        "add",
    ),
    "coo + coo parallel": (
        lambda d: (_coo(LARGE, 0.1, d, 1), _coo(LARGE, 0.1, d, 2)),
        "add sub",
    ),
    "coo + coo values not contiguous": (
        lambda d: (
            _coo(SMALL, 0.3, d, 1),
            _coo(SMALL, 0.3, d, 2, contiguous_values=False),
        ),
        "add add_",
    ),
    "coo + coo first empty": (
        lambda d: (_coo(SMALL, 0.0, d, 1), _coo(SMALL, 0.3, d, 2)),
        "add",
    ),
    "strided + coo": (
        lambda d: (_strided(SMALL, d, 3), _coo(SMALL, 0.3, d, 2)),
        "add sub add_ sub_",
    ),
    "strided + coo not coalesced": (
        lambda d: (_strided(SMALL, d, 3), _coo(SMALL, 0.3, d, 2, False)),
        "add sub add_",
    ),
    "strided + coo one entry not coalesced": (
        lambda d: (_strided(SMALL, d, 3), _one_entry(SMALL, d, 7)),
        "add add_",
    ),
    "strided + coo dense modes": (
        lambda d: (_strided(SMALL + (3,), d, 3), _coo(SMALL, 0.3, d, 2, dense=(3,))),
        "add sub add_",
    ),
    "strided + coo dense modes not coalesced": (
        lambda d: (
            _strided(SMALL + (3,), d, 3),
            _coo(SMALL, 0.3, d, 2, False, dense=(3,)),
        ),
        "add add_",
    ),
    "strided + coo values not contiguous": (
        lambda d: (
            _strided(SMALL, d, 3),
            _coo(SMALL, 0.3, d, 2, contiguous_values=False),
        ),
        "add add_",
    ),
    "strided + coo parallel": (
        lambda d: (_strided(LARGE, d, 3), _coo(LARGE, 0.2, d, 2)),
        "add add_",
    ),
    "strided + coo parallel not coalesced": (
        lambda d: (_strided(LARGE, d, 3), _coo(LARGE, 0.2, d, 2, False)),
        "add add_",
    ),
    "strided + csr": (
        lambda d: (_strided(SMALL, d, 3), _compressed("csr", SMALL, 0.3, d, 2)),
        "add add_",
    ),
    "strided + csc": (
        lambda d: (_strided(SMALL, d, 3), _compressed("csc", SMALL, 0.3, d, 2)),
        "add add_",
    ),
    "strided + csr parallel": (
        lambda d: (_strided(LARGE, d, 3), _compressed("csr", LARGE, 0.2, d, 2)),
        "add add_",
    ),
    "csr + strided": (
        lambda d: (_compressed("csr", SMALL, 0.3, d, 2), _strided(SMALL, d, 3)),
        "add1",
    ),
    "csr + csr": (
        lambda d: (
            _compressed("csr", SMALL, 0.3, d, 1),
            _compressed("csr", SMALL, 0.3, d, 2),
        ),
        "add add_",
    ),
    "csr + csr int32 indices": (
        lambda d: (
            _compressed("csr", SMALL, 0.3, d, 1, torch.int32),
            _compressed("csr", SMALL, 0.3, d, 2, torch.int32),
        ),
        "add",
    ),
    "csr + csr int32 and int64 indices": (
        lambda d: (
            _compressed("csr", SMALL, 0.3, d, 1, torch.int32),
            _compressed("csr", SMALL, 0.3, d, 2, torch.int64),
        ),
        "add add_",
    ),
    "csr + csr int64 and int32 indices": (
        lambda d: (
            _compressed("csr", SMALL, 0.3, d, 1, torch.int64),
            _compressed("csr", SMALL, 0.3, d, 2, torch.int32),
        ),
        "add",
    ),
    "csr + csr parallel": (
        lambda d: (
            _compressed("csr", LARGE, 0.1, d, 1),
            _compressed("csr", LARGE, 0.1, d, 2),
        ),
        "add",
    ),
    "csr + csr first empty": (
        lambda d: (
            _compressed("csr", SMALL, 0.0, d, 1),
            _compressed("csr", SMALL, 0.3, d, 2),
        ),
        "add",
    ),
    "csr + csr second empty": (
        lambda d: (
            _compressed("csr", SMALL, 0.3, d, 1),
            _compressed("csr", SMALL, 0.0, d, 2),
        ),
        "add",
    ),
    "csc + csc": (
        lambda d: (
            _compressed("csc", SMALL, 0.3, d, 1),
            _compressed("csc", SMALL, 0.3, d, 2),
        ),
        "add add_",
    ),
    "csc + csc first empty": (
        lambda d: (
            _compressed("csc", SMALL, 0.0, d, 1),
            _compressed("csc", SMALL, 0.3, d, 2),
        ),
        "add",
    ),
    "csc + itself": (lambda d: (_compressed("csc", SMALL, 0.3, d, 1),) * 2, "add"),
    "csr + itself": (lambda d: (_compressed("csr", SMALL, 0.3, d, 1),) * 2, "add add_"),
}


def _call(op, a, b, alpha):
    if op == "add_":
        return a.add_(b, alpha=alpha)
    if op == "sub_":
        return a.sub_(b, alpha=alpha)
    if op == "sub":
        return torch.sub(a, b, alpha=alpha)
    return torch.add(a, b, alpha=alpha)


def _bits(v):
    if v.dtype.is_complex:
        # A copy: torch's view_as_real refuses the values of a CSR matrix as a view of it.
        v = torch.view_as_real(v.clone())
    return v


def assert_same(ours, theirs):
    assert (ours.layout, ours.dtype, ours.shape) == (
        theirs.layout,
        theirs.dtype,
        theirs.shape,
    )
    if ours.layout is torch.sparse_coo:
        assert ours.is_coalesced() == theirs.is_coalesced()
        assert ours._nnz() == theirs._nnz()
        assert torch.equal(ours._indices(), theirs._indices())
        ov, tv = ours._values(), theirs._values()
    elif ours.layout in (torch.sparse_csr, torch.sparse_csc):
        if ours.layout is torch.sparse_csr:
            pairs = [
                (ours.crow_indices(), theirs.crow_indices()),
                (ours.col_indices(), theirs.col_indices()),
            ]
        else:
            pairs = [
                (ours.ccol_indices(), theirs.ccol_indices()),
                (ours.row_indices(), theirs.row_indices()),
            ]
        for x, y in pairs:
            assert x.dtype == y.dtype
            assert torch.equal(x, y)
        ov, tv = ours.values(), theirs.values()
    else:
        ov, tv = ours, theirs
    ov, tv = _bits(ov), _bits(tv)
    assert torch.equal(ov, tv)
    if ov.dtype.is_floating_point:
        assert torch.equal(torch.signbit(ov), torch.signbit(tv))


# Calls Scorch leaves to torch's kernel (csrc/torch_sparse_operators.cpp, "left_to_torch").
def _left_to_torch(case, op, dtype, alpha):
    complex_alpha = isinstance(alpha, complex) and alpha.imag != 0
    if "values not contiguous" in case:
        return True
    if case in ("csr + itself", "csc + itself"):
        return True
    if case.startswith(("csr + csr", "csc + csc")):
        if not (dtype.is_complex and torch.backends.mkl.is_available() and alpha != 1):
            return False
        return case.startswith("csr") or "empty" in case
    if not (dtype.is_complex and complex_alpha):
        return False
    if case.startswith("coo + coo"):
        return "empty" not in case
    if case.startswith("strided + coo"):
        return ("dense modes" in case) or (
            "not coalesced" in case and "one entry" not in case
        )
    return False


PARAMS = [
    pytest.param(case, op, dtype, alpha, id=f"{case}-{op}-{dtype}-{alpha}")
    for case, (_, ops) in CASES.items()
    for op in ops.split()
    for dtype in DTYPES
    for alpha in ([1] if op == "add1" else _alphas(dtype))
    if not (op == "add1" and dtype is torch.bool)
]


@pytest.mark.parametrize("case, op, dtype, alpha", PARAMS)
def test_values_are_torchs(case, op, dtype, alpha):
    make, _ = CASES[case]
    op = "add" if op == "add1" else op
    first, second = make(dtype)
    in_place = op.endswith("_")

    def run():
        a = first.clone() if in_place else first
        b = a if case.endswith("itself") else second
        return _call(op, a, b, alpha)

    try:
        with T.torch_kernels():
            theirs = run()
    except (RuntimeError, NotImplementedError) as error:
        pytest.skip(f"torch's kernel refuses: {str(error).splitlines()[0][:80]}")
    T.reset_counts()
    ours = run()
    counts = T.counts()
    assert_same(ours, theirs)
    if _left_to_torch(case, op, dtype, alpha):
        assert counts == {"native": 0, "routed": 0, "torch": 1}
    else:
        assert counts == {"native": 1, "routed": 0, "torch": 0}
