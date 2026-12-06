"""A torch weight through ``sparse_linear`` and ``sparse_linear_fm`` gets ``F.linear``'s gradient.

Both functions convert a ``torch.Tensor`` weight, dense or CSR, to a CSR ``STensor`` on
every call. The conversion used to stay in autograd's graph, so the weight's gradient
reached only the entries the conversion stores: every zero of a dense weight got a zero
gradient, about 3 away from ``F.linear``'s on a 6 x 5 weight, and a CSR weight got a CSR
gradient. The layer is linear in every entry of the weight, so ``F.linear`` gives each
one ``dz @ x^T``, a dense ``(out, in)`` tensor for a dense and for a CSR weight. Each case
here is compared with autograd through ``F.linear`` on the same values in float64.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F

import scorch  # type: ignore[import-untyped]

F32 = torch.float32
F64 = torch.float64
OUT, IN, BATCH = 7, 6, 5
BOUND = {F32: 1e-5, F64: 1e-12}  # relative to the reference's largest entry

ACTIVATIONS = [None, "relu", "sigmoid"]
ACTIVATION_IDS = ["identity", "relu", "sigmoid"]


def _activation(name: Optional[str], z: torch.Tensor) -> torch.Tensor:
    if name == "relu":
        return torch.relu(z)
    if name == "sigmoid":
        return torch.sigmoid(z)
    return z


def _inputs(dtype: torch.dtype, seed: int) -> Tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    dense = torch.randn(OUT, IN, generator=generator, dtype=F64)
    keep = torch.rand(OUT, IN, generator=generator) < 0.4
    weight = torch.where(keep, dense, torch.zeros((), dtype=F64)).to(dtype)
    x = torch.randn(BATCH, IN, generator=generator, dtype=F64).to(dtype)
    bias = torch.randn(OUT, generator=generator, dtype=F64).to(dtype)
    upstream = torch.randn(BATCH, OUT, generator=generator, dtype=F64).to(dtype)
    return weight, x, bias, upstream


def _layer(function: str, x, weight, bias, activation):  # type: ignore[no-untyped-def]
    """The layer as (batch, out), through sparse_linear or sparse_linear_fm."""
    if function == "sparse_linear":
        return scorch.sparse_linear(x, weight, bias, activation)
    return scorch.sparse_linear_fm(x.t().contiguous(), weight, bias, activation).t()


def _assert_near(got: torch.Tensor, want: torch.Tensor, dtype: torch.dtype) -> None:
    assert got.layout == torch.strided and got.shape == want.shape
    scale = max(float(want.abs().max()), 1.0)
    error = float((got.to(F64) - want).abs().max())
    assert error <= BOUND[dtype] * scale, (error, scale)


@pytest.mark.parametrize("activation", ACTIVATIONS, ids=ACTIVATION_IDS)
@pytest.mark.parametrize("layout", ["dense", "csr"])
@pytest.mark.parametrize("dtype", [F32, F64], ids=["float32", "float64"])
@pytest.mark.parametrize("function", ["sparse_linear", "sparse_linear_fm"])
def test_torch_weight_gets_f_linear_gradient(function, dtype, layout, activation):
    weight, x, bias, upstream = _inputs(dtype, seed=3)
    w = weight if layout == "dense" else weight.to_sparse_csr()
    w = w.clone().requires_grad_()
    xs = x.clone().requires_grad_()
    bs = bias.clone().requires_grad_()
    out = _layer(function, xs, w, bs, activation)
    grads = torch.autograd.grad(out, (w, xs, bs), upstream)

    w64, x64, b64 = (t.to(F64).requires_grad_() for t in (weight, x, bias))
    reference = _activation(activation, F.linear(x64, w64, b64))
    want = torch.autograd.grad(reference, (w64, x64, b64), upstream.to(F64))

    _assert_near(out.detach(), reference.detach(), dtype)
    # The positions the conversion drops do get a gradient.
    assert bool((want[0][weight == 0] != 0).any())
    for got, expected in zip(grads, want):
        _assert_near(got, expected, dtype)


@pytest.mark.parametrize("dtype", [F32, F64], ids=["float32", "float64"])
def test_layout_of_a_csr_weight_gradient_is_f_linears(dtype):
    weight, x, bias, upstream = _inputs(dtype, seed=4)
    w = weight.to_sparse_csr().requires_grad_()
    scorch.sparse_linear(x, w, bias).backward(upstream)
    w_torch = weight.to_sparse_csr().requires_grad_()
    F.linear(x, w_torch, bias).backward(upstream)
    assert w.grad.layout == w_torch.grad.layout == torch.strided
    assert w.grad.shape == w_torch.grad.shape == (OUT, IN)


def test_a_weight_that_needs_no_gradient_leaves_the_others_unchanged():
    weight, x, bias, upstream = _inputs(F32, seed=5)
    xs = x.clone().requires_grad_()
    out = scorch.sparse_linear(xs, weight, bias, "relu")
    (gx,) = torch.autograd.grad(out, (xs,), upstream)
    x64 = x.to(F64).requires_grad_()
    reference = torch.relu(F.linear(x64, weight.to(F64), bias.to(F64)))
    (want,) = torch.autograd.grad(reference, (x64,), upstream.to(F64))
    _assert_near(gx, want, F32)
    assert weight.grad is None


@pytest.mark.parametrize("activation", ACTIVATIONS, ids=ACTIVATION_IDS)
def test_forward_mode_through_a_dense_weight(activation):
    weight, x, bias, _ = _inputs(F32, seed=6)
    tangent = torch.randn(OUT, IN, generator=torch.Generator().manual_seed(1))
    with fwAD.dual_level():
        out = scorch.sparse_linear(x, fwAD.make_dual(weight, tangent), bias, activation)
        got = fwAD.unpack_dual(out).tangent
    with fwAD.dual_level():
        reference = _activation(
            activation,
            F.linear(
                x.to(F64), fwAD.make_dual(weight.to(F64), tangent.to(F64)), bias.to(F64)
            ),
        )
        want = fwAD.unpack_dual(reference).tangent
    _assert_near(got, want, F32)


@pytest.mark.parametrize("layout", ["dense", "csr"])
def test_second_derivative_through_a_torch_weight(layout):
    """x's gradient depends on every entry of the weight, zeros included; its derivative
    by the weight is F.linear's."""
    weight, x, bias, upstream = _inputs(F32, seed=7)
    w = weight if layout == "dense" else weight.to_sparse_csr()
    w = w.clone().requires_grad_()
    xs = x.clone().requires_grad_()
    out = scorch.sparse_linear(xs, w, bias, "sigmoid")
    (gx,) = torch.autograd.grad(out, (xs,), upstream, create_graph=True)
    (gw,) = torch.autograd.grad(gx.pow(2).sum(), (w,))

    w64, x64 = weight.to(F64).requires_grad_(), x.to(F64).requires_grad_()
    reference = torch.sigmoid(F.linear(x64, w64, bias.to(F64)))
    (rx,) = torch.autograd.grad(reference, (x64,), upstream.to(F64), create_graph=True)
    (want,) = torch.autograd.grad(rx.pow(2).sum(), (w64,))
    assert bool((want[weight == 0] != 0).any())
    _assert_near(gw.to_dense() if gw.layout != torch.strided else gw, want, F32)


def test_training_a_dense_weight_matches_f_linear():
    """Five SGD steps on a dense weight with zeros follow the steps through F.linear."""
    weight, x, bias, _ = _inputs(F32, seed=8)
    target = torch.randn(BATCH, OUT, generator=torch.Generator().manual_seed(2))
    trained = []
    for layer in ("scorch", "torch"):
        w = weight.clone().requires_grad_()
        optimizer = torch.optim.SGD([w], lr=0.1)
        for _ in range(5):
            optimizer.zero_grad()
            if layer == "scorch":
                out = scorch.sparse_linear(x, w, bias, "relu")
            else:
                out = torch.relu(F.linear(x, w, bias))
            (out - target).pow(2).sum().backward()
            optimizer.step()
        trained.append(w.detach())
    # The zeros of the starting weight moved in both.
    assert bool((trained[1][weight == 0] != 0).any())
    torch.testing.assert_close(trained[0], trained[1], rtol=1e-5, atol=1e-6)
