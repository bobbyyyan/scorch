"""Every native binding that takes a ``scale`` refuses one that is not finite.

``scorch_ops`` is compiled with ``-ffast-math``, which lets the compiler assume no value
is NaN or infinite. Under it ``std::isfinite(scale)`` folded to true, so the bindings'
check ``scale must be finite`` never fired: a NaN scale was accepted and every result
was NaN, and an infinite one was refused only by the next check, as a value outside
float32's range. The check now reads the value's bits. ``sparse_softmax_csr`` and
``sparse_attention`` refuse the same scales on every dtype, with code ``scale_invalid``.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, Dict, List

import pytest
import torch

import scorch  # type: ignore[import-untyped]
import scorch_ops  # type: ignore[import-not-found]
from scorch.exceptions import ScorchValueError  # type: ignore[import-untyped]

NOT_FINITE = [math.nan, math.inf, -math.inf]
NOT_FINITE_IDS = ["nan", "inf", "-inf"]
OUT_OF_RANGE = 3.5e38  # finite, above float32's largest value 3.4028e38

CROW = torch.tensor([0, 1, 3], dtype=torch.int32)
COL = torch.tensor([0, 0, 1], dtype=torch.int32)
QKV = torch.ones(2, 1, 2)


def _softmax(scale: float) -> object:
    return scorch_ops.scorch_sparse_softmax_csr_float(CROW, torch.ones(3), scale, -1)


def _softmax_backward(scale: float) -> object:
    return scorch_ops.scorch_sparse_softmax_csr_float_backward(
        CROW, torch.full((3,), 0.5), torch.ones(3), scale, -1
    )


def _attention(scale: float) -> object:
    return scorch_ops.scorch_sparse_attention_csr_float(
        CROW, COL, QKV, QKV, QKV, scale, -1
    )


def _attention_forward(scale: float) -> object:
    return scorch_ops.scorch_sparse_attention_csr_forward(
        CROW, COL, QKV, QKV, QKV, scale, True, -1
    )


def _attention_backward(scale: float) -> object:
    return scorch_ops.scorch_sparse_attention_csr_backward(
        CROW,
        COL,
        QKV,
        QKV,
        QKV,
        QKV,
        QKV,
        torch.zeros(2, 1),
        scale,
        True,
        True,
        True,
        -1,
    )


BINDINGS: Dict[str, Callable[[float], object]] = {
    "scorch_sparse_softmax_csr_float": _softmax,
    "scorch_sparse_softmax_csr_float_backward": _softmax_backward,
    "scorch_sparse_attention_csr_float": _attention,
    "scorch_sparse_attention_csr_forward": _attention_forward,
    "scorch_sparse_attention_csr_backward": _attention_backward,
}


def _bindings_with_a_scale() -> List[str]:
    """The names of the bindings in ops.cpp that declare a ``scale`` argument."""
    source = (Path(scorch.__file__).parent / "csrc" / "ops.cpp").read_text()
    names = []
    for match in re.finditer(r'm\.def\("(\w+)"', source):
        end = source.find("m.def(", match.end())
        body = source[match.end() : end if end >= 0 else len(source)]
        if 'py::arg("scale")' in body:
            names.append(match.group(1))
    return names


def test_every_binding_with_a_scale_is_tested() -> None:
    assert sorted(_bindings_with_a_scale()) == sorted(BINDINGS)


@pytest.mark.parametrize("name", sorted(BINDINGS))
def test_binding_accepts_a_finite_scale(name: str) -> None:
    BINDINGS[name](0.5)
    BINDINGS[name](-2.0)


@pytest.mark.parametrize("scale", NOT_FINITE, ids=NOT_FINITE_IDS)
@pytest.mark.parametrize("name", sorted(BINDINGS))
def test_binding_refuses_a_scale_that_is_not_finite(name: str, scale: float) -> None:
    with pytest.raises(RuntimeError, match="scale must be finite"):
        BINDINGS[name](scale)


@pytest.mark.parametrize("name", sorted(BINDINGS))
def test_binding_refuses_a_scale_outside_float32(name: str) -> None:
    with pytest.raises(RuntimeError, match="cannot be represented as float32"):
        BINDINGS[name](OUT_OF_RANGE)


DTYPES = [torch.float32, torch.float64, torch.float16]
DTYPE_IDS = ["float32", "float64", "float16"]
BAD_SCALES = NOT_FINITE + [OUT_OF_RANGE]
BAD_SCALE_IDS = NOT_FINITE_IDS + ["out_of_float32"]


@pytest.mark.parametrize("scale", BAD_SCALES, ids=BAD_SCALE_IDS)
@pytest.mark.parametrize("requires_grad", [False, True], ids=["no_grad", "grad"])
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_sparse_softmax_csr_refuses_a_bad_scale(
    dtype: torch.dtype, requires_grad: bool, scale: float
) -> None:
    values = torch.ones(3, dtype=dtype, requires_grad=requires_grad)
    with pytest.raises(ScorchValueError, match="scale must be a finite") as caught:
        scorch.sparse_softmax_csr(CROW, values, scale)
    assert caught.value.code == "scale_invalid"


@pytest.mark.parametrize("scale", BAD_SCALES, ids=BAD_SCALE_IDS)
@pytest.mark.parametrize("requires_grad", [False, True], ids=["no_grad", "grad"])
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_sparse_attention_refuses_a_bad_scale(
    dtype: torch.dtype, requires_grad: bool, scale: float
) -> None:
    q = torch.ones(2, 1, 2, dtype=dtype, requires_grad=requires_grad)
    with pytest.raises(ScorchValueError, match="scale must be a finite") as caught:
        scorch.sparse_attention(CROW, COL, q, q, q, scale)
    assert caught.value.code == "scale_invalid"


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_a_finite_scale_still_computes(dtype: torch.dtype) -> None:
    out = scorch.sparse_softmax_csr(CROW, torch.ones(3, dtype=dtype), 0.5)
    assert torch.allclose(
        out.double(), torch.tensor([1.0, 0.5, 0.5], dtype=torch.float64)
    )
    q = torch.ones(2, 1, 2, dtype=dtype)
    assert torch.equal(scorch.sparse_attention(CROW, COL, q, q, q, 0.5), q)
