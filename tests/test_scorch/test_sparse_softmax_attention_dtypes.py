"""``sparse_softmax_csr`` and ``sparse_attention`` accept every floating-point dtype.

``sparse_softmax_csr`` sends any input that is not float32 to a pure-torch fallback.
That fallback used to allocate its per-row maximum and sum buffers in the default
dtype (float32) and then scatter values of the input's dtype into them, which torch
rejects ("scatter(): Expected self.dtype to be equal to src.dtype"): every float64,
float16 and bfloat16 call raised RuntimeError. No test reached the fallback, because
the only tests of these operations called the native float32 kernels directly.
``sparse_attention`` has native kernels for float32 and float64 and computes float16
and bfloat16 in float32; with its kernels removed it fails closed instead of falling
back to PyTorch.

Each result is compared with a float64 reference computed from the same input values
and rounded to the tested dtype. float64 results must agree to a relative 1e-12, so a
fallback that computed in float32 fails. float16 and bfloat16 use torch.testing's
default tolerances for their dtype, which allow one unit in the last place of the
rounded result. Every value compared is positive or exactly zero, so an elementwise
relative bound holds. Each dtype runs with the native kernels present and with them
removed, so the float32 fallback is covered as well. Row 2 of every input is empty.
In the softmax input, row 3 is shifted by +200; with the 0.5 scale its logits are near
100, so exponentials in float32 or narrower overflow unless the row maximum is
subtracted first.
"""

from __future__ import annotations

from typing import Dict, Tuple

import pytest
import torch

import scorch  # type: ignore[import-untyped]
import scorch_ops  # type: ignore[import-not-found]
from scorch.exceptions import ScorchRuntimeError  # type: ignore[import-untyped]

SOFTMAX_KERNEL = "scorch_sparse_softmax_csr_float"
ATTENTION_KERNELS = (
    "scorch_sparse_attention_csr_float",
    "scorch_sparse_attention_csr_forward",
    "scorch_sparse_attention_csr_backward",
)

DTYPES = [torch.float32, torch.float64, torch.float16, torch.bfloat16]
DTYPE_IDS = ["float32", "float64", "float16", "bfloat16"]
KERNEL_STATES = ["kernel present", "kernel removed"]

# (rtol, atol) per result dtype.
TOLERANCES: Dict[torch.dtype, Tuple[float, float]] = {
    torch.float64: (1e-12, 0.0),
    torch.float32: (1e-5, 1e-6),
    torch.float16: (1e-3, 1e-5),
    torch.bfloat16: (1.6e-2, 1e-5),
}

ROWS = 16
EMPTY_ROW = 2
SHIFTED_ROW = 3
SCALE = 0.5


def _set_kernel(monkeypatch: pytest.MonkeyPatch, name: str, state: str) -> None:
    assert hasattr(scorch_ops, name), f"scorch_ops no longer defines {name}"
    if state == "kernel removed":
        monkeypatch.delattr(scorch_ops, name)


def _mask(rows: int, seed: int) -> torch.Tensor:
    """Random boolean [rows, rows] mask with the diagonal set and row 2 empty."""
    generator = torch.Generator().manual_seed(seed)
    mask = torch.rand(rows, rows, generator=generator) < 0.3
    mask.fill_diagonal_(True)
    mask[EMPTY_ROW] = False
    return mask


def _assert_matches(result: torch.Tensor, reference: torch.Tensor) -> None:
    assert result.dtype == reference.dtype
    assert torch.isfinite(result).all()
    rtol, atol = TOLERANCES[result.dtype]
    torch.testing.assert_close(result, reference, rtol=rtol, atol=atol)


def _softmax_input(dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    csr = _mask(ROWS, seed=0).to(torch.float32).to_sparse_csr()
    crow = csr.crow_indices()
    generator = torch.Generator().manual_seed(1)
    values = 3.0 * torch.randn(csr.values().numel(), generator=generator)
    start, end = int(crow[SHIFTED_ROW]), int(crow[SHIFTED_ROW + 1])
    values[start:end] += 200.0
    return crow, values.to(dtype)


def _softmax_reference(
    crow: torch.Tensor, values: torch.Tensor, scale: float
) -> torch.Tensor:
    logits = values.to(torch.float64) * scale
    reference = torch.empty_like(logits)
    for row in range(crow.numel() - 1):
        start, end = int(crow[row]), int(crow[row + 1])
        if end > start:
            reference[start:end] = torch.softmax(logits[start:end], dim=0)
    return reference


@pytest.mark.parametrize("state", KERNEL_STATES)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_sparse_softmax_csr_matches_float64_reference(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, state: str
) -> None:
    crow, values = _softmax_input(dtype)
    assert int(crow[EMPTY_ROW + 1] - crow[EMPTY_ROW]) == 0
    reference = _softmax_reference(crow, values, SCALE).to(dtype)
    _set_kernel(monkeypatch, SOFTMAX_KERNEL, state)

    result = scorch.sparse_softmax_csr(crow, values, SCALE)

    assert result.shape == values.shape
    _assert_matches(result, reference)


def test_sparse_softmax_csr_integer_values_return_float32() -> None:
    crow, values = _softmax_input(torch.float64)
    values = values.round().to(torch.int64)
    reference = _softmax_reference(crow, values, SCALE).to(torch.float32)

    result = scorch.sparse_softmax_csr(crow, values, SCALE)

    _assert_matches(result, reference)


def _attention_inputs(
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = _mask(ROWS, seed=2)
    csr = mask.to(torch.float32).to_sparse_csr()
    generator = torch.Generator().manual_seed(3)
    heads, head_dim = 3, 8
    Q, K, V = (
        torch.rand(ROWS, heads, head_dim, generator=generator).to(dtype)
        for _ in range(3)
    )
    return csr.crow_indices(), csr.col_indices(), Q, K, V


def _attention_reference(
    crow: torch.Tensor,
    col: torch.Tensor,
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Dense masked attention in float64; a row with no attended columns is zero."""
    rows = Q.shape[0]
    mask = (
        torch.sparse_csr_tensor(
            crow, col, torch.ones(col.numel()), (rows, rows), check_invariants=True
        )
        .to_dense()
        .bool()
    )
    Qd, Kd, Vd = (t.to(torch.float64) for t in (Q, K, V))
    reference = torch.empty(Qd.shape, dtype=torch.float64)
    for head in range(Qd.shape[1]):
        scores = scale * (Qd[:, head] @ Kd[:, head].T)
        weights = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=1)
        weights = torch.nan_to_num(weights, nan=0.0)
        reference[:, head] = weights @ Vd[:, head]
    return reference


@pytest.mark.parametrize("state", KERNEL_STATES)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_sparse_attention_matches_float64_reference(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, state: str
) -> None:
    crow, col, Q, K, V = _attention_inputs(dtype)
    reference = _attention_reference(crow, col, Q, K, V, SCALE).to(dtype)
    assert torch.count_nonzero(reference[EMPTY_ROW]) == 0
    for name in ATTENTION_KERNELS:
        _set_kernel(monkeypatch, name, state)

    if state == "kernel removed":
        with pytest.raises(ScorchRuntimeError) as caught:
            scorch.sparse_attention(crow, col, Q, K, V, scale=SCALE)
        assert caught.value.code == "attention_kernel_missing"
        return
    result = scorch.sparse_attention(crow, col, Q, K, V, scale=SCALE)

    assert result.shape == Q.shape
    _assert_matches(result, reference)


@pytest.mark.parametrize("mixed", ["K", "V"])
def test_sparse_attention_rejects_mixed_dtypes(mixed: str) -> None:
    crow, col, Q, K, V = _attention_inputs(torch.float32)
    if mixed == "K":
        K = K.to(torch.float64)
    else:
        V = V.to(torch.float64)

    with pytest.raises(TypeError, match="must have the same dtype"):
        scorch.sparse_attention(crow, col, Q, K, V, scale=SCALE)
