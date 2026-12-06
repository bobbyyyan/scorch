"""Gradients of ``scorch.sparse_attention`` and ``scorch.sparse_softmax_csr``.

The float32 path of both functions runs a native kernel. Until these gradients existed it
returned a tensor with no ``grad_fn``: a training loop through either function got no
gradient for anything below it, and no error at the call (``backward`` on a loss built only
from the result raised torch's "element 0 of tensors does not require grad"). The float64
attention ran on torch operations, whose CSR product takes each mask row's columns as
sorted and distinct: on an unsorted row its dQ and dK were wrong by about 2, with no error.
Both dtypes of the attention now run native kernels.

Each gradient is compared with the gradient torch computes for a float64 reference built
from torch operations over the stored entries of the mask, one entry at a time, so a row
whose columns are unsorted or repeated is attended to exactly as stored. The float32
results must agree to 1e-5 of the reference's largest entry; their measured error is about
3e-7 of it, float32 rounding. Every case runs with the kernels split over torch's thread
pool and with them run serially (``SCORCH_MATCH_HOST_THREADS``), and the two must agree
bit for bit: the split assigns whole rows, and each kernel's rows run through one compiled
copy of its body, so the split changes no arithmetic.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import pytest
import torch
import torch.autograd.forward_ad as fwAD

import scorch  # type: ignore[import-untyped]
import scorch._core.autograd as scorch_autograd  # type: ignore[import-untyped]
import scorch._core.ops as ops  # type: ignore[import-untyped]
import scorch_ops  # type: ignore[import-not-found]
from scorch.exceptions import (  # type: ignore[import-untyped]
    SparseAttentionDerivativeError,
    SparseSoftmaxDerivativeError,
)

F32 = torch.float32
F64 = torch.float64
RELATIVE_BOUND = {F32: 1e-5, F64: 1e-12}
ARMS = ["pool", "serial"]
INDEX_DTYPES = [torch.int32, torch.int64]

Mask = Tuple[torch.Tensor, torch.Tensor]


@pytest.fixture(params=ARMS)
def arm(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """The kernels split over torch's pool (the default) or run serially."""
    monkeypatch.setattr(ops, "_MATCH_HOST_THREADS", request.param == "pool")
    return str(request.param)


# --------------------------------------------------------------------------- #
# Masks
# --------------------------------------------------------------------------- #

EMPTY_ROW = 2
UNATTENDED_COLUMN = 5


def _from_dense(mask: torch.Tensor) -> Mask:
    csr = mask.to(F32).to_sparse_csr()
    return csr.crow_indices(), csr.col_indices()


def _random_mask(size: int, seed: int) -> Mask:
    """Diagonal set, row 2 empty, and no row attending to column 5."""
    generator = torch.Generator().manual_seed(seed)
    mask = torch.rand(size, size, generator=generator) < 0.3
    mask.fill_diagonal_(True)
    mask[EMPTY_ROW] = False
    mask[:, UNATTENDED_COLUMN] = False
    return _from_dense(mask)


def _window_global_mask(size: int, window: int, global_tokens: Tuple[int, ...]) -> Mask:
    """A sliding window with global tokens (Longformer's pattern): rows and columns of a
    global token are full, so a few rows and columns are much longer than the rest."""
    i = torch.arange(size)
    mask = (i[:, None] - i[None, :]).abs() <= window
    for g in global_tokens:
        mask[g, :] = True
        mask[:, g] = True
    return _from_dense(mask)


def _unsorted_repeated_mask(
    size: int, seed: int, unsorted: bool = True, repeated: bool = True
) -> Mask:
    """Each row's columns in random order (``unsorted``), and one column stored twice in
    row 0 and in the last row (``repeated``): the kernels attend to every stored entry as
    it is stored."""
    crow, col = _random_mask(size, seed)
    generator = torch.Generator().manual_seed(seed + 1)
    rows = []
    for r in range(size):
        span = col[crow[r] : crow[r + 1]]
        if unsorted:
            span = span[torch.randperm(span.numel(), generator=generator)]
        if repeated and r in (0, size - 1) and span.numel() > 0:
            span = torch.cat([span, span[:1]])
        rows.append(span)
    counts = torch.tensor([0] + [s.numel() for s in rows])
    return torch.cumsum(counts, 0), torch.cat(rows)


MASKS: Dict[str, Callable[[], Mask]] = {
    "random": lambda: _random_mask(23, seed=0),
    "window_global": lambda: _window_global_mask(40, window=3, global_tokens=(0, 17)),
    "unsorted_repeated": lambda: _unsorted_repeated_mask(19, seed=2),
    "one_row": lambda: (torch.tensor([0, 1]), torch.tensor([0])),
}


def _mask(name: str, index_dtype: torch.dtype = torch.int64) -> Mask:
    crow, col = MASKS[name]()
    return crow.to(index_dtype), col.to(index_dtype)


def _qkv(size: int, heads: int, dim: int, dtype: torch.dtype, seed: int):
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randn(size, heads, dim, generator=generator, dtype=dtype).requires_grad_()
        for _ in range(3)
    ]


# --------------------------------------------------------------------------- #
# float64 references
# --------------------------------------------------------------------------- #


def _entry_rows(crow: torch.Tensor) -> torch.Tensor:
    crow = crow.long()
    return torch.repeat_interleave(torch.arange(crow.numel() - 1), crow[1:] - crow[:-1])


def _segment_softmax(rows: torch.Tensor, logits: torch.Tensor, nrows: int):
    """Softmax of ``logits`` (entries first) within each row's entries."""
    shape = (nrows,) + tuple(logits.shape[1:])
    peak = torch.full(shape, -1e300, dtype=logits.dtype)
    peak = peak.index_reduce(0, rows, logits.detach(), "amax", include_self=True)
    weights = torch.exp(logits - peak[rows])
    total = torch.zeros(shape, dtype=logits.dtype).index_add(0, rows, weights)
    return weights / total[rows]


def _reference_attention(crow, col, q, k, v, scale):
    rows = _entry_rows(crow)
    cols = col.long()
    logits = (q[rows] * k[cols]).sum(-1) * scale  # [nnz, H]
    p = _segment_softmax(rows, logits, q.shape[0])
    return torch.zeros_like(q).index_add(0, rows, p[..., None] * v[cols])


def _reference_softmax(crow, values, scale):
    return _segment_softmax(_entry_rows(crow), values * scale, crow.numel() - 1)


def _assert_near(result: torch.Tensor, reference: torch.Tensor) -> None:
    """|result - reference| <= bound * max|reference|, the bound by result's dtype."""
    assert result.dtype in RELATIVE_BOUND
    assert torch.isfinite(result).all()
    scale = max(reference.abs().max().item(), 1e-30)
    error = (result.to(F64) - reference).abs().max().item()
    assert error <= RELATIVE_BOUND[result.dtype] * scale, (error, scale)


def _reference_gradients(crow, col, inputs, scale, upstream):
    """The reference output and the gradients of q, k and v for ``upstream``."""
    q, k, v = [t.detach().to(F64).requires_grad_() for t in inputs]
    out = _reference_attention(crow, col, q, k, v, scale)
    return out, torch.autograd.grad(out, (q, k, v), upstream.to(F64))


# --------------------------------------------------------------------------- #
# sparse_attention
# --------------------------------------------------------------------------- #

SHAPES = [(3, 8), (1, 1), (2, 33)]
MASK_DTYPES = [
    pytest.param(name, dtype, id=f"{name}-{str(dtype).replace('torch.', '')}")
    for name in MASKS
    for dtype in (F32, F64)
]


@pytest.mark.parametrize("index_dtype", INDEX_DTYPES, ids=["int32", "int64"])
@pytest.mark.parametrize("heads,dim", SHAPES, ids=["H3D8", "H1D1", "H2D33"])
@pytest.mark.parametrize("mask_name,dtype", MASK_DTYPES)
def test_attention_gradients_match_float64_reference(
    arm, mask_name, dtype, heads, dim, index_dtype
):
    crow, col = _mask(mask_name, index_dtype)
    size = crow.numel() - 1
    q, k, v = _qkv(size, heads, dim, dtype, seed=7)
    scale = dim**-0.5
    with torch.no_grad():
        untracked = scorch.sparse_attention(crow, col, q, k, v, scale)
    out = scorch.sparse_attention(crow, col, q, k, v, scale)
    assert out.requires_grad and out.grad_fn is not None
    # A call that records the derivative runs the kernel that also returns each row's
    # log-sum-exp; for float32 a call that does not runs the inference kernel. The two
    # compute the same sums in the same order, so they agree to float32 rounding.
    torch.testing.assert_close(out.detach(), untracked, rtol=1e-6, atol=1e-7)
    upstream = torch.randn(out.shape, generator=torch.Generator().manual_seed(9))
    upstream = upstream.to(dtype)
    grads = torch.autograd.grad(out, (q, k, v), upstream)
    reference_out, reference_grads = _reference_gradients(
        crow, col, (q, k, v), scale, upstream
    )
    _assert_near(out.detach(), reference_out)
    for grad, reference in zip(grads, reference_grads):
        assert grad.dtype == dtype and grad.shape == reference.shape
        _assert_near(grad, reference)


@pytest.mark.parametrize("heads,dim", SHAPES, ids=["H3D8", "H1D1", "H2D33"])
@pytest.mark.parametrize("mask_name", list(MASKS))
def test_attention_gradients_do_not_depend_on_the_thread_split(
    monkeypatch, mask_name, heads, dim
):
    crow, col = _mask(mask_name)
    q, k, v = _qkv(crow.numel() - 1, heads, dim, F32, seed=3)
    upstream = torch.randn(q.shape, generator=torch.Generator().manual_seed(4))
    results = []
    for pooled in (True, False):
        monkeypatch.setattr(ops, "_MATCH_HOST_THREADS", pooled)
        out = scorch.sparse_attention(crow, col, q, k, v, 0.4)
        results.append((out.detach(),) + torch.autograd.grad(out, (q, k, v), upstream))
    for pooled, serial in zip(*results):
        assert torch.equal(pooled, serial)


def test_attention_empty_row_and_unattended_column_get_zero_gradients(arm):
    crow, col = _mask("random")
    q, k, v = _qkv(crow.numel() - 1, 2, 4, F32, seed=5)
    out = scorch.sparse_attention(crow, col, q, k, v, 0.5)
    assert torch.equal(out[EMPTY_ROW].detach(), torch.zeros(2, 4))
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), torch.ones_like(out))
    assert torch.equal(dq[EMPTY_ROW], torch.zeros(2, 4))
    assert torch.equal(dk[UNATTENDED_COLUMN], torch.zeros(2, 4))
    assert torch.equal(dv[UNATTENDED_COLUMN], torch.zeros(2, 4))
    assert dq.abs().sum() > 0 and dk.abs().sum() > 0 and dv.abs().sum() > 0


@pytest.mark.parametrize(
    "wanted", [(True, False, False), (False, True, False), (False, False, True)]
)
def test_attention_gives_gradients_to_the_inputs_that_ask(wanted):
    crow, col = _mask("window_global")
    q, k, v = [
        t.detach().requires_grad_(w)
        for t, w in zip(_qkv(crow.numel() - 1, 2, 4, F32, seed=6), wanted)
    ]
    out = scorch.sparse_attention(crow, col, q, k, v, 0.5)
    upstream = torch.randn(out.shape, generator=torch.Generator().manual_seed(1))
    out.backward(upstream)
    _, reference = _reference_gradients(crow, col, (q, k, v), 0.5, upstream)
    for tensor, asks, expected in zip((q, k, v), wanted, reference):
        if asks:
            _assert_near(tensor.grad, expected)
        else:
            assert tensor.grad is None


def test_attention_trains_the_layers_below_it():
    """The defect's symptom: a loss through sparse_attention gives the projections that
    produce Q, K and V their gradients (as the float64 reference model does)."""
    crow, col = _mask("window_global")
    size, heads, dim = crow.numel() - 1, 2, 4
    torch.manual_seed(11)
    proj = torch.nn.Linear(16, 3 * heads * dim)
    x = torch.randn(size, 16)

    def loss_of(layer: torch.nn.Linear, attention) -> torch.Tensor:
        q, k, v = layer(x.to(layer.weight.dtype)).view(size, 3, heads, dim).unbind(1)
        return attention(crow, col, q, k, v, dim**-0.5).square().sum()

    loss_of(proj, scorch.sparse_attention).backward()
    proj64 = torch.nn.Linear(16, 3 * heads * dim).to(F64)
    proj64.load_state_dict(
        {n: p.detach().to(F64) for n, p in proj.state_dict().items()}
    )
    loss_of(proj64, _reference_attention).backward()
    assert proj.weight.grad is not None and proj.bias.grad is not None
    _assert_near(proj.weight.grad, proj64.weight.grad)
    _assert_near(proj.bias.grad, proj64.bias.grad)


@pytest.mark.parametrize("form", ["expanded", "negated_view", "transposed"])
def test_attention_reads_any_layout_of_the_incoming_gradient(form):
    crow, col = _mask("random")
    q, k, v = _qkv(crow.numel() - 1, 3, 8, F32, seed=8)
    out = scorch.sparse_attention(crow, col, q, k, v, 0.3)
    dense = torch.randn(out.shape, generator=torch.Generator().manual_seed(2))
    if form == "expanded":
        dense = torch.full(out.shape, 0.7)
        upstream = torch.tensor(0.7).expand(out.shape)
    elif form == "negated_view":
        upstream = torch._neg_view(-dense)
        assert upstream.is_neg()
    else:
        upstream = dense.transpose(0, 2).contiguous().transpose(0, 2)
        assert not upstream.is_contiguous()
    expected = torch.autograd.grad(out, (q, k, v), dense, retain_graph=True)
    for grad, reference in zip(torch.autograd.grad(out, (q, k, v), upstream), expected):
        assert torch.equal(grad, reference)


def test_attention_second_derivative_is_refused_where_it_is_asked():
    crow, col = _mask("random")
    q, k, v = _qkv(crow.numel() - 1, 2, 4, F32, seed=12)
    out = scorch.sparse_attention(crow, col, q, k, v, 0.5)
    first = torch.autograd.grad(out.square().sum(), (q, k, v), retain_graph=True)
    recorded = torch.autograd.grad(out.square().sum(), (q, k, v), create_graph=True)
    for plain, graph in zip(first, recorded):
        assert torch.equal(plain, graph.detach())
        assert graph.requires_grad
    with pytest.raises(SparseAttentionDerivativeError) as raised:
        sum(g.square().sum() for g in recorded).backward()
    assert raised.value.code == "sparse_attention_derivative_unsupported"
    assert isinstance(raised.value, NotImplementedError)


def test_attention_forward_mode_is_refused():
    crow, col = _mask("random")
    q, k, v = [t.detach() for t in _qkv(crow.numel() - 1, 2, 4, F32, seed=13)]
    with fwAD.dual_level():
        dual = fwAD.make_dual(q, torch.ones_like(q))
        with pytest.raises(SparseAttentionDerivativeError) as raised:
            scorch.sparse_attention(crow, col, dual, k, v, 0.5)
    assert raised.value.code == "sparse_attention_derivative_unsupported"
    assert str(raised.value).startswith("(forward mode)")


def test_attention_without_a_gradient_wanted_is_not_recorded():
    crow, col = _mask("random")
    q, k, v = [t.detach() for t in _qkv(crow.numel() - 1, 2, 4, F32, seed=14)]
    assert scorch.sparse_attention(crow, col, q, k, v, 0.5).grad_fn is None
    q.requires_grad_()
    with torch.no_grad():
        assert scorch.sparse_attention(crow, col, q, k, v, 0.5).grad_fn is None


def test_attention_mask_transpose_follows_an_in_place_change(arm):
    """The same index arrays, rewritten in place between two steps (a new mask with as
    many entries): the second step's gradients are the new mask's."""
    crow, col = _mask("window_global")
    crow, col = crow.clone(), col.clone()
    q, k, v = _qkv(crow.numel() - 1, 2, 4, F32, seed=16)
    upstream = torch.randn(q.shape, generator=torch.Generator().manual_seed(3))
    out = scorch.sparse_attention(crow, col, q, k, v, 0.5)
    torch.autograd.grad(out, (q, k, v), upstream)
    # Every row's columns reflected (j -> size - 1 - j), sorted again.
    size = crow.numel() - 1
    for r in range(size):
        span = col[crow[r] : crow[r + 1]]
        span.copy_(torch.sort(size - 1 - span).values)
    out = scorch.sparse_attention(crow, col, q, k, v, 0.5)
    grads = torch.autograd.grad(out, (q, k, v), upstream)
    _, reference = _reference_gradients(crow, col, (q, k, v), 0.5, upstream)
    for grad, expected in zip(grads, reference):
        _assert_near(grad, expected)


# --------------------------------------------------------------------------- #
# sparse_softmax_csr
# --------------------------------------------------------------------------- #


def _softmax_input(index_dtype: torch.dtype, seed: int):
    crow, _ = _random_mask(16, seed)
    generator = torch.Generator().manual_seed(seed + 1)
    values = 3.0 * torch.randn(int(crow[-1]), generator=generator)
    # Row 3's logits near 100 at scale 0.5: exp overflows float32 unless the row's
    # maximum is subtracted first.
    values[crow[3] : crow[4]] += 200.0
    return crow.to(index_dtype), values.requires_grad_()


@pytest.mark.parametrize("index_dtype", INDEX_DTYPES, ids=["int32", "int64"])
def test_softmax_gradient_matches_float64_reference(arm, index_dtype):
    crow, values = _softmax_input(index_dtype, seed=20)
    with torch.no_grad():
        untracked = scorch.sparse_softmax_csr(crow, values, 0.5)
    out = scorch.sparse_softmax_csr(crow, values, 0.5)
    assert out.grad_fn is not None
    assert torch.equal(out.detach(), untracked)
    upstream = torch.randn(out.shape, generator=torch.Generator().manual_seed(21))
    (grad,) = torch.autograd.grad(out, values, upstream)
    values64 = values.detach().to(F64).requires_grad_()
    reference_out = _reference_softmax(crow, values64, 0.5)
    (reference,) = torch.autograd.grad(reference_out, values64, upstream.to(F64))
    _assert_near(out.detach(), reference_out)
    _assert_near(grad, reference)


def test_softmax_gradient_does_not_depend_on_the_thread_split(monkeypatch):
    crow, values = _softmax_input(torch.int64, seed=26)
    upstream = torch.randn(values.shape, generator=torch.Generator().manual_seed(27))
    results = []
    for pooled in (True, False):
        monkeypatch.setattr(ops, "_MATCH_HOST_THREADS", pooled)
        out = scorch.sparse_softmax_csr(crow, values, 0.5)
        results.append((out.detach(),) + torch.autograd.grad(out, values, upstream))
    for pooled, serial in zip(*results):
        assert torch.equal(pooled, serial)


def test_softmax_forward_mode_matches_float64_reference(arm):
    crow, values = _softmax_input(torch.int64, seed=22)
    tangent = torch.randn(values.shape, generator=torch.Generator().manual_seed(23))
    with fwAD.dual_level():
        out = scorch.sparse_softmax_csr(
            crow, fwAD.make_dual(values.detach(), tangent), 0.5
        )
        jvp = fwAD.unpack_dual(out).tangent
    with fwAD.dual_level():
        dual = fwAD.make_dual(values.detach().to(F64), tangent.to(F64))
        reference = fwAD.unpack_dual(_reference_softmax(crow, dual, 0.5)).tangent
    assert jvp is not None
    _assert_near(jvp, reference)


def test_softmax_second_derivative_is_refused_where_it_is_asked():
    crow, values = _softmax_input(torch.int64, seed=24)
    out = scorch.sparse_softmax_csr(crow, values, 0.5)
    (grad,) = torch.autograd.grad(out.square().sum(), values, create_graph=True)
    assert grad.requires_grad
    with pytest.raises(SparseSoftmaxDerivativeError) as raised:
        grad.square().sum().backward()
    assert raised.value.code == "sparse_softmax_derivative_unsupported"


def test_softmax_without_a_gradient_wanted_is_not_recorded():
    crow, values = _softmax_input(torch.int64, seed=25)
    assert scorch.sparse_softmax_csr(crow, values.detach(), 0.5).grad_fn is None
    with torch.no_grad():
        assert scorch.sparse_softmax_csr(crow, values, 0.5).grad_fn is None


def test_refusal_codes_are_registered_for_results_with_no_derivative():
    for error in (SparseAttentionDerivativeError, SparseSoftmaxDerivativeError):
        assert scorch_autograd._DERIVATIVE_REFUSALS[error.code] is error


# --------------------------------------------------------------------------- #
# The backward bindings validate what they read
# --------------------------------------------------------------------------- #


def _backward_args():
    crow = torch.tensor([0, 1, 3], dtype=torch.int32)
    col = torch.tensor([0, 0, 1], dtype=torch.int32)
    q = torch.ones(2, 1, 2)
    out = torch.ones(2, 1, 2)
    lse = torch.zeros(2, 1)
    return [
        crow,
        col,
        q,
        q,
        q,
        out,
        torch.ones(2, 1, 2),
        lse,
        1.0,
        True,
        True,
        True,
        -1,
    ]


def test_attention_backward_binding_accepts_a_valid_call():
    dq, dk, dv = scorch_ops.scorch_sparse_attention_csr_backward(*_backward_args())
    assert dq.shape == dk.shape == dv.shape == (2, 1, 2)


@pytest.mark.parametrize(
    "position,value,message",
    [
        (1, torch.tensor([0, 2, 1], dtype=torch.int32), "column coordinate 2"),
        (0, torch.tensor([0, 1, 2, 3], dtype=torch.int32), "length must be S \\+ 1"),
        (6, torch.ones(2, 1, 3), "must have the \\[S, H, D\\] shape of Q"),
        (6, torch.ones(2, 1, 2, dtype=F64), "must have dtype"),
        (6, torch.ones(2, 1, 4)[:, :, ::2], "must be contiguous"),
        (7, torch.zeros(2, 2), "lse must have shape"),
        (8, float("inf"), "scale cannot be represented as float32"),
    ],
    ids=[
        "column_out_of_bounds",
        "positions_length",
        "grad_shape",
        "grad_dtype",
        "grad_layout",
        "lse_shape",
        "scale",
    ],
)
def test_attention_backward_binding_refuses_bad_arguments(position, value, message):
    args = _backward_args()
    args[position] = value
    with pytest.raises(RuntimeError, match=message):
        scorch_ops.scorch_sparse_attention_csr_backward(*args)


@pytest.mark.parametrize(
    "crow,grad,message",
    [
        ([0, 2, 3], torch.ones(2), "as many entries as out"),
        ([0, 2, 2], torch.ones(3), "terminal crow index"),
        ([0, 2, 3], torch.ones(3, dtype=F64), "must have dtype"),
    ],
    ids=["grad_length", "spans", "grad_dtype"],
)
def test_softmax_backward_binding_refuses_bad_arguments(crow, grad, message):
    with pytest.raises(RuntimeError, match=message):
        scorch_ops.scorch_sparse_softmax_csr_float_backward(
            torch.tensor(crow), torch.ones(3), grad, 1.0, -1
        )


# --------------------------------------------------------------------------- #
# scorch.timing() records the gradient kernels
# --------------------------------------------------------------------------- #


def test_timing_records_the_gradient_kernels():
    crow, col = _mask("window_global")
    q, k, v = _qkv(crow.numel() - 1, 2, 4, F32, seed=21)
    values = torch.randn(col.numel(), generator=torch.Generator().manual_seed(4))
    values.requires_grad_()
    with scorch.timing() as t:
        scorch.sparse_attention(crow, col, q, k, v, 0.5).sum().backward()
        scorch.sparse_softmax_csr(crow, values, 0.5).sum().backward()
    assert [(r.kind, r.name) for r in t.records] == [
        ("prebuilt", "scorch_sparse_attention_csr_forward"),
        ("prebuilt", "scorch_sparse_attention_csr_backward"),
        ("prebuilt", "scorch_sparse_softmax_csr_float"),
        ("prebuilt", "scorch_sparse_softmax_csr_float_backward"),
    ]
