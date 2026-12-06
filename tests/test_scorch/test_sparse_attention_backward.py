"""Gradients of ``scorch.sparse_attention`` with respect to Q, K and V.

The backward pass is native: it recomputes each attention weight from the row's
log-sum-exp that the forward pass returns, computes dQ in a pass over the rows of the
mask and dK, dV in a pass over the rows of its transpose. These tests compare it with
autograd through dense masked attention (``-inf`` outside the mask), run
``torch.autograd.gradcheck`` on the native float64 path, and check that a call that
needs no gradient still runs the float32 inference kernel unchanged.
"""

from __future__ import annotations

from typing import Tuple

import pytest
import torch

import scorch  # type: ignore[import-untyped]
import scorch_ops  # type: ignore[import-not-found]
from scorch.exceptions import (  # type: ignore[import-untyped]
    ScorchRuntimeError,
    ScorchTypeError,
    ScorchValueError,
    SparseAttentionDerivativeError,
)

INFERENCE_KERNEL = "scorch_sparse_attention_csr_float"
FORWARD_KERNEL = "scorch_sparse_attention_csr_forward"
BACKWARD_KERNEL = "scorch_sparse_attention_csr_backward"


def _mask(
    seq: int, kind: str, *, window: int = 2, seed: int = 0, empty_row: int = -1
) -> torch.Tensor:
    """Boolean (seq, seq) attention mask."""
    idx = torch.arange(seq)
    band = (idx[:, None] - idx[None, :]).abs() <= window
    if kind == "window":
        mask = band
    elif kind == "window+global":
        mask = band | (idx[:, None] == 0) | (idx[None, :] == 0)
    elif kind == "random":
        generator = torch.Generator().manual_seed(seed)
        mask = torch.rand(seq, seq, generator=generator) < 0.3
    else:
        raise AssertionError(kind)
    mask = mask.clone()
    if empty_row >= 0:
        mask[empty_row] = False
    return mask


def _csr(
    mask: torch.Tensor, index_dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    csr = mask.to(torch.float32).to_sparse_csr()
    return csr.crow_indices().to(index_dtype), csr.col_indices().to(index_dtype)


def _qkv(
    seq: int, heads: int, dim: int, dtype: torch.dtype, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return tuple(  # type: ignore[return-value]
        torch.randn(seq, heads, dim, generator=generator, dtype=torch.float64).to(dtype)
        for _ in range(3)
    )


def _dense_attention(
    mask: torch.Tensor, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, scale: float
) -> torch.Tensor:
    """Dense masked attention; a row with no attended column gives zeros."""
    logits = torch.einsum("ihd,jhd->hij", Q, K) * scale
    logits = logits.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(logits, dim=-1).nan_to_num(0.0)
    return torch.einsum("hij,jhd->ihd", weights, V)


def _reference_grads(
    mask: torch.Tensor,
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    scale: float,
    grad_out: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    Qd, Kd, Vd = (t.detach().to(torch.float64).requires_grad_() for t in (Q, K, V))
    out = _dense_attention(mask, Qd, Kd, Vd, scale)
    dQ, dK, dV = torch.autograd.grad(out, (Qd, Kd, Vd), grad_out.to(torch.float64))
    return out.detach(), dQ, dK, dV


@pytest.mark.parametrize(
    "kind,empty_row",
    [("window", -1), ("window+global", -1), ("random", -1), ("window+global", 3)],
    ids=["window", "window+global", "random", "empty-row"],
)
def test_gradcheck_float64(kind: str, empty_row: int) -> None:
    seq, heads, dim = 9, 2, 3
    mask = _mask(seq, kind, empty_row=empty_row, seed=11)
    crow, col = _csr(mask, torch.int64)
    Q, K, V = (t.requires_grad_() for t in _qkv(seq, heads, dim, torch.float64, 1))

    def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return scorch.sparse_attention(crow, col, q, k, v, scale=0.7)

    assert torch.autograd.gradcheck(attention, (Q, K, V), eps=1e-6, atol=1e-8)


CASES = [
    # seq, heads, dim, kind, window, index dtype
    (64, 2, 8, "window", 4, torch.int64),
    (257, 3, 13, "window+global", 16, torch.int32),
    (300, 4, 33, "random", 0, torch.int64),
    (1024, 4, 64, "window+global", 64, torch.int32),
    (1500, 2, 7, "window+global", 128, torch.int64),
]


@pytest.mark.parametrize(
    "seq,heads,dim,kind,window,index_dtype",
    CASES,
    ids=[f"S{c[0]}-H{c[1]}-D{c[2]}-{c[3]}-{str(c[5])[6:]}" for c in CASES],
)
def test_float32_gradients_match_dense_attention(
    seq: int, heads: int, dim: int, kind: str, window: int, index_dtype: torch.dtype
) -> None:
    mask = _mask(seq, kind, window=window, seed=seq, empty_row=seq // 3)
    crow, col = _csr(mask, index_dtype)
    Q, K, V = (t.requires_grad_() for t in _qkv(seq, heads, dim, torch.float32, seq))
    scale = dim**-0.5
    grad_out = torch.randn(seq, heads, dim, generator=torch.Generator().manual_seed(7))

    out = scorch.sparse_attention(crow, col, Q, K, V, scale=scale)
    dQ, dK, dV = torch.autograd.grad(out, (Q, K, V), grad_out)
    ref_out, ref_dQ, ref_dK, ref_dV = _reference_grads(mask, Q, K, V, scale, grad_out)

    for got, want in ((out, ref_out), (dQ, ref_dQ), (dK, ref_dK), (dV, ref_dV)):
        assert got.dtype == torch.float32
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got.double(), want, atol=1e-3, rtol=1e-3)
    empty = seq // 3
    assert torch.count_nonzero(out[empty]) == 0
    assert torch.count_nonzero(dQ[empty]) == 0


def test_non_contiguous_inputs() -> None:
    seq, heads, dim = 96, 3, 10
    mask = _mask(seq, "window+global", window=8)
    crow, col = _csr(mask, torch.int64)
    base = [
        t.permute(1, 0, 2).contiguous() for t in _qkv(seq, heads, dim, torch.float32, 5)
    ]
    # (H, S, D) storage viewed as (S, H, D): not contiguous.
    Q, K, V = (t.permute(1, 0, 2).requires_grad_() for t in [b.detach() for b in base])
    assert not Q.is_contiguous()
    grad_out = torch.randn(seq, heads, dim)

    out = scorch.sparse_attention(crow, col, Q, K, V, scale=0.3)
    dQ, dK, dV = torch.autograd.grad(out, (Q, K, V), grad_out)
    _, ref_dQ, ref_dK, ref_dV = _reference_grads(mask, Q, K, V, 0.3, grad_out)

    for got, want in ((dQ, ref_dQ), (dK, ref_dK), (dV, ref_dV)):
        torch.testing.assert_close(got.double(), want, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "wanted", [("Q",), ("K",), ("V",), ("K", "V"), ("Q", "V")], ids="+".join
)
def test_only_requested_gradients_are_computed(
    monkeypatch: pytest.MonkeyPatch, wanted: Tuple[str, ...]
) -> None:
    seq, heads, dim = 80, 2, 6
    mask = _mask(seq, "window+global", window=5)
    crow, col = _csr(mask, torch.int64)
    tensors = dict(zip("QKV", _qkv(seq, heads, dim, torch.float32, 9)))
    for name in wanted:
        tensors[name].requires_grad_()
    grad_out = torch.randn(seq, heads, dim)

    real = getattr(scorch_ops, BACKWARD_KERNEL)
    flags = []

    def spy(*args):  # type: ignore[no-untyped-def]
        flags.append(tuple(args[9:12]))
        return real(*args)

    monkeypatch.setattr(scorch_ops, BACKWARD_KERNEL, spy)
    out = scorch.sparse_attention(
        crow, col, tensors["Q"], tensors["K"], tensors["V"], scale=0.4
    )
    out.backward(grad_out)

    assert flags == [tuple(name in wanted for name in "QKV")]
    _, ref_dQ, ref_dK, ref_dV = _reference_grads(
        mask, tensors["Q"], tensors["K"], tensors["V"], 0.4, grad_out
    )
    for name, want in zip("QKV", (ref_dQ, ref_dK, ref_dV)):
        got = tensors[name].grad
        if name in wanted:
            assert got is not None, name
            torch.testing.assert_close(got.double(), want, atol=1e-3, rtol=1e-3)
        else:
            assert got is None


def test_inference_runs_the_float32_inference_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seq, heads, dim = 200, 4, 16
    mask = _mask(seq, "window+global", window=12)
    crow, col = _csr(mask, torch.int64)
    Q, K, V = _qkv(seq, heads, dim, torch.float32, 3)
    nthreads = torch.get_num_threads()
    direct = getattr(scorch_ops, INFERENCE_KERNEL)(crow, col, Q, K, V, 0.25, nthreads)

    calls = {INFERENCE_KERNEL: 0, FORWARD_KERNEL: 0}
    for name in calls:
        real = getattr(scorch_ops, name)

        def counted(*args, _real=real, _name=name):  # type: ignore[no-untyped-def]
            calls[_name] += 1
            return _real(*args)

        monkeypatch.setattr(scorch_ops, name, counted)

    out = scorch.sparse_attention(crow, col, Q, K, V, scale=0.25)
    assert torch.equal(out, direct)
    # Inputs that require gradients, with gradients turned off, take the same path.
    with torch.no_grad():
        out_no_grad = scorch.sparse_attention(
            crow, col, Q.requires_grad_(), K, V, scale=0.25
        )
    assert torch.equal(out_no_grad, direct)
    assert calls == {INFERENCE_KERNEL: 2, FORWARD_KERNEL: 0}

    out_grad = scorch.sparse_attention(crow, col, Q, K, V, scale=0.25)
    assert calls == {INFERENCE_KERNEL: 2, FORWARD_KERNEL: 1}
    torch.testing.assert_close(out_grad.detach(), direct, rtol=1e-6, atol=1e-7)


def test_gradients_do_not_depend_on_the_thread_count() -> None:
    # nnz above 2 * 65536, so the mask transpose runs in several chunks.
    seq, heads, dim = 2048, 2, 16
    mask = _mask(seq, "window+global", window=48)
    crow, col = _csr(mask, torch.int32)
    grad_out = torch.randn(seq, heads, dim, generator=torch.Generator().manual_seed(2))
    results = []
    previous = torch.get_num_threads()
    try:
        for threads in (1, 2, max(3, previous)):
            torch.set_num_threads(threads)
            Q, K, V = (
                t.requires_grad_() for t in _qkv(seq, heads, dim, torch.float32, 4)
            )
            out = scorch.sparse_attention(crow, col, Q, K, V, scale=0.25)
            results.append(torch.autograd.grad(out, (Q, K, V), grad_out))
    finally:
        torch.set_num_threads(previous)
    for other in results[1:]:
        for got, want in zip(other, results[0]):
            assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_reduced_precision_gradients(dtype: torch.dtype) -> None:
    seq, heads, dim = 64, 2, 8
    mask = _mask(seq, "window+global", window=4)
    crow, col = _csr(mask, torch.int64)
    Q, K, V = (t.requires_grad_() for t in _qkv(seq, heads, dim, dtype, 6))
    grad_out = torch.randn(seq, heads, dim).to(dtype)

    out = scorch.sparse_attention(crow, col, Q, K, V, scale=0.35)
    dQ, dK, dV = torch.autograd.grad(out, (Q, K, V), grad_out)
    _, ref_dQ, ref_dK, ref_dV = _reference_grads(mask, Q, K, V, 0.35, grad_out)

    assert out.dtype == dtype
    for got, want in ((dQ, ref_dQ), (dK, ref_dK), (dV, ref_dV)):
        assert got.dtype == dtype
        torch.testing.assert_close(got.double(), want, atol=3e-2, rtol=3e-2)


def test_training_follows_dense_attention() -> None:
    """Ten Adam steps through Scorch track the same steps through dense attention."""
    seq, heads, dim = 128, 2, 8
    mask = _mask(seq, "window+global", window=6)
    crow, col = _csr(mask, torch.int64)
    target = torch.randn(seq, heads, dim, generator=torch.Generator().manual_seed(1))
    histories = []
    for attention in ("scorch", "dense"):
        Q, K, V = (t.requires_grad_() for t in _qkv(seq, heads, dim, torch.float32, 8))
        optimizer = torch.optim.Adam([Q, K, V], lr=0.05)
        losses = []
        for _ in range(10):
            optimizer.zero_grad()
            if attention == "scorch":
                out = scorch.sparse_attention(crow, col, Q, K, V, scale=0.35)
            else:
                out = _dense_attention(mask, Q, K, V, 0.35)
            loss = (out - target).pow(2).sum() / seq
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        histories.append(losses)
    scorch_losses, dense_losses = histories
    assert scorch_losses[-1] < 0.8 * scorch_losses[0]
    torch.testing.assert_close(
        torch.tensor(scorch_losses), torch.tensor(dense_losses), rtol=1e-3, atol=1e-4
    )


def test_second_derivatives_are_refused() -> None:
    mask = _mask(8, "window")
    crow, col = _csr(mask, torch.int64)
    Q, K, V = (t.requires_grad_() for t in _qkv(8, 1, 2, torch.float64, 0))
    out = scorch.sparse_attention(crow, col, Q, K, V)
    (dQ,) = torch.autograd.grad(out.sum(), (Q,), create_graph=True)
    with pytest.raises(SparseAttentionDerivativeError) as caught:
        dQ.sum().backward()
    assert caught.value.code == "sparse_attention_derivative_unsupported"


def _valid_inputs() -> Tuple[torch.Tensor, ...]:
    mask = _mask(12, "window")
    crow, col = _csr(mask, torch.int64)
    return (crow, col) + _qkv(12, 2, 4, torch.float32, 0)


def test_mixed_dtypes_are_refused() -> None:
    crow, col, Q, K, V = _valid_inputs()
    with pytest.raises(ScorchTypeError, match="same dtype") as caught:
        scorch.sparse_attention(crow, col, Q, K.double(), V)
    assert caught.value.code == "attention_dtype_mismatch"


def test_mismatched_shapes_are_refused() -> None:
    crow, col, Q, K, V = _valid_inputs()
    with pytest.raises(ScorchValueError) as caught:
        scorch.sparse_attention(crow, col, Q, K[:, :1], V)
    assert caught.value.code == "attention_shape_mismatch"


@pytest.mark.parametrize("defect", ["short crow", "2-D crow", "float col"])
def test_bad_mask_is_refused(defect: str) -> None:
    crow, col, Q, K, V = _valid_inputs()
    if defect == "short crow":
        crow = crow[:-1]
    elif defect == "2-D crow":
        crow = crow[None]
    else:
        col = col.to(torch.float32)
    with pytest.raises(ScorchValueError) as caught:
        scorch.sparse_attention(crow, col, Q, K, V)
    assert caught.value.code == "attention_mask_invalid"


def test_out_of_range_column_is_refused_for_gradients() -> None:
    crow, col, Q, K, V = _valid_inputs()
    col = col.clone()
    col[3] = 12
    with pytest.raises(RuntimeError, match="outside"):
        scorch.sparse_attention(crow, col, Q.requires_grad_(), K, V)


@pytest.mark.parametrize("missing", [INFERENCE_KERNEL, FORWARD_KERNEL, BACKWARD_KERNEL])
def test_missing_kernel_fails_closed(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    crow, col, Q, K, V = _valid_inputs()
    monkeypatch.delattr(scorch_ops, missing)
    with pytest.raises(ScorchRuntimeError) as caught:
        if missing == INFERENCE_KERNEL:
            scorch.sparse_attention(crow, col, Q, K, V)
        else:
            out = scorch.sparse_attention(crow, col, Q.requires_grad_(), K, V)
            out.sum().backward()
    assert caught.value.code == "attention_kernel_missing"
