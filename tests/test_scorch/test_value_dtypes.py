"""float16, bfloat16, complex64 and complex128 values.

PyTorch computes sparse products, sums and element-wise operations in these dtypes
(``torch.mm`` of a COO float16 matrix, ``torch.sparse.mm`` of a CSR complex64 one), and
Scorch stores and computes them as well:

- float16 and bfloat16 are read from their 16 bits, computed and accumulated in float32,
  and each result value is rounded once to the nearest float16 or bfloat16 value, ties to
  even: torch's rule for its dense CPU kernels (``at::opmath_type``). A kernel's result is
  float32 and scorch_ops rounds it after the call (csrc/generated_kernel.cpp,
  ``result_values``).
- complex64 and complex128 are computed in their own precision, with torch's product
  ``(a + bi)(c + di) = (ac - bd) + (ad + bc)i`` (csrc/kernel_support.h,
  ``scorch_complex``).

Each result is compared with a float64 (complex128) reference computed from the same
input values. The bound per entry is the rounding of the result to its dtype, half a unit
in the last place, plus the error a sum of ``k`` products accumulated in the compute
precision can have, ``(k + 2) u S`` with ``S`` the sum of the products' magnitudes
(Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., section 3.1). A
float16 result accumulated in float16 exceeds it at the reductions tested here, and the
sums of ones fail outright (``test_float16_and_bfloat16_accumulate_in_float32``).

For complex values the gradient follows torch's convention: ``dL/dB = A^H G`` for
``C = A @ B`` (torch's ``mm`` backward is ``grad.mm(mat2.mH())``), and
``dL/d(other) = conj(alpha) G`` for ``input + alpha * other``. gradcheck checks both
against finite differences in complex128.
"""

from __future__ import annotations

import warnings
from typing import Callable, Dict, Tuple

import pytest
import torch

import scorch
from scorch import STensor
from scorch.exceptions import (
    ComplexValuesUnsupportedError,
    ImaginaryPartOfRealError,
    OperandDtypeMismatchError,
    TensorValidationError,
)
from tests.test_scorch.generated_kernel_support import (
    build_kernel_library,
    interface_initializer,
)

DTYPES = [torch.float16, torch.bfloat16, torch.complex64, torch.complex128]
DTYPE_IDS = ["float16", "bfloat16", "complex64", "complex128"]

# Per dtype: the unit roundoff of the precision the kernel accumulates in, the relative
# spacing of the result dtype (machine epsilon), and the spacing of its subnormals.
_ACCUMULATION_UNIT = {
    torch.float16: 2.0**-24,
    torch.bfloat16: 2.0**-24,
    torch.complex64: 2.0**-24,
    torch.complex128: 2.0**-53,
}
_EPSILON = {
    torch.float16: 2.0**-10,
    torch.bfloat16: 2.0**-7,
    torch.complex64: 2.0**-23,
    torch.complex128: 2.0**-52,
}
_SUBNORMAL_SPACING = {
    torch.float16: 2.0**-24,
    torch.bfloat16: 2.0**-133,
    torch.complex64: 2.0**-149,
    torch.complex128: 0.0,
}


def wide(dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if dtype.is_complex else torch.float64


def matrix(dtype, shape, density=0.3, seed=0):
    """A matrix of ``dtype`` with about ``density`` of its entries stored, and every
    stored value exactly representable in ``dtype``."""

    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(shape, dtype=torch.float64, generator=generator)
    if dtype.is_complex:
        values = torch.complex(
            values, torch.randn(shape, dtype=torch.float64, generator=generator)
        )
    kept = torch.rand(shape, generator=generator) < density
    return (values * kept).to(dtype)


def dense(dtype, shape, seed=1):
    return matrix(dtype, shape, density=1.1, seed=seed)


def stored(x, fmt):
    """``x`` as an STensor of format ``fmt`` (``"ds"`` is CSR, ``"oo"`` COO)."""

    tensor = STensor.from_torch(x, "A")
    return tensor.to_dense() if set(fmt) == {"d"} else tensor.to_sparse(fmt)


def as_torch(result):
    if isinstance(result, STensor):
        result = result.to_torch(layout=torch.strided)
    if result.layout != torch.strided:
        result = result.to_dense()
    return result


def assert_within_bound(result, reference, magnitude, terms, dtype):
    """Each entry of ``result`` within the bound the module note states of the float64
    ``reference``: half a unit in the last place of ``dtype`` at the reference, plus
    ``(terms + 2) u magnitude``; doubled for complex values, whose product rounds two
    sums of two products."""

    result = as_torch(result)
    assert result.dtype == dtype, (result.dtype, dtype)
    assert result.shape == reference.shape
    error = (result.to(wide(dtype)) - reference).abs()
    factor = 2.0 if dtype.is_complex else 1.0
    bound = factor * (
        0.5 * _EPSILON[dtype] * reference.abs()
        + 0.5 * _SUBNORMAL_SPACING[dtype]
        + (terms + 2) * _ACCUMULATION_UNIT[dtype] * magnitude
    )
    excess = error - bound
    worst = int(excess.reshape(-1).argmax())
    assert bool((excess <= 0).all()), (
        f"entry {worst}: error {error.reshape(-1)[worst].item():.3g} exceeds the bound "
        f"{bound.reshape(-1)[worst].item():.3g} (reference "
        f"{reference.reshape(-1)[worst].item()})"
    )


def W(x):
    return x.to(wide(x.dtype))


# Each case: (scorch call, float64 reference, magnitudes of its terms, terms per entry).
Case = Tuple[object, torch.Tensor, torch.Tensor, int]


def spmm(dtype, fmt: str, result_format: str) -> Case:
    A, B = matrix(dtype, (40, 36)), dense(dtype, (36, 12))
    result = scorch.einsum("ik,kj->ij", stored(A, fmt), B, format=result_format)
    return result, W(A) @ W(B), W(A).abs() @ W(B).abs(), 36


CASES: Dict[str, Callable[[torch.dtype], Case]] = {
    "spmm csr dense result": lambda d: spmm(d, "ds", "dd"),
    "spmm csr sparse result": lambda d: spmm(d, "ds", "ds"),
    "spmm csc": lambda d: spmm(d, "sd", "dd"),
    "spmm dcsr": lambda d: spmm(d, "ss", "dd"),
    "spmm coo": lambda d: spmm(d, "oo", "dd"),
    "spmm dense operand": lambda d: spmm(d, "dd", "dd"),
}


def _spmv(d):
    A, x = matrix(d, (40, 36)), dense(d, (36,))
    result = scorch.matmul(stored(A, "ds"), x)
    return result, W(A) @ W(x), W(A).abs() @ W(x).abs(), 36


def _spgemm(d):
    A, B = matrix(d, (30, 28)), matrix(d, (28, 26), seed=3)
    result = scorch.matmul(stored(A, "ds"), stored(B, "ds"))
    return result, W(A) @ W(B), W(A).abs() @ W(B).abs(), 28


def _dense_times_sparse(d):
    X, A = dense(d, (8, 30)), matrix(d, (30, 26))
    result = scorch.matmul(X, stored(A, "ds"))
    return result, W(X) @ W(A), W(X).abs() @ W(A).abs(), 30


def _batched(d):
    A, B = matrix(d, (3, 14, 12)), dense(d, (3, 12, 5))
    result = scorch.matmul(stored(A, "dds"), B)
    return result, W(A) @ W(B), W(A).abs() @ W(B).abs(), 12


def _row_sums(d):
    A = matrix(d, (40, 36))
    result = scorch.einsum("ij->i", stored(A, "ds"), format="d")
    return result, W(A).sum(1), W(A).abs().sum(1), 36


def _sddmm(d):
    A, X, Y = matrix(d, (30, 26)), dense(d, (30, 6)), dense(d, (6, 26), seed=5)
    result = scorch.einsum("ij,ik,kj->ij", stored(A, "ds"), X, Y, format="ds")
    return (
        result,
        W(A) * (W(X) @ W(Y)),
        W(A).abs() * (W(X).abs() @ W(Y).abs()),
        7,
    )


def _sum(d):
    A, B = matrix(d, (30, 26)), matrix(d, (30, 26), seed=4)
    result = stored(A, "ds") + stored(B, "ds")
    return result, W(A) + W(B), W(A).abs() + W(B).abs(), 2


def _difference_with_alpha(d):
    A, B = matrix(d, (30, 26)), matrix(d, (30, 26), seed=4)
    alpha = 0.5 - 2j if d.is_complex else 1.5
    result = stored(A, "ds").sub(stored(B, "ds"), alpha=alpha)
    return (
        result,
        W(A) - alpha * W(B),
        W(A).abs() + abs(alpha) * W(B).abs(),
        3,
    )


def _product(d):
    A, B = matrix(d, (30, 26)), matrix(d, (30, 26), seed=4)
    result = stored(A, "ds") * stored(B, "ds")
    return result, W(A) * W(B), W(A).abs() * W(B).abs(), 1


def _sparse_plus_dense(d):
    A, B = matrix(d, (30, 26)), dense(d, (30, 26))
    result = stored(A, "ds") + B
    return result, W(A) + W(B), W(A).abs() + W(B).abs(), 2


def _broadcast_sum(d):
    A, b = matrix(d, (30, 26)), dense(d, (26,))
    result = stored(A, "ds").add(b)
    return result, W(A) + W(b), W(A).abs() + W(b).abs(), 2


def _transpose(d):
    A = matrix(d, (30, 26))
    result = scorch.einsum("ij->ji", stored(A, "ds"), format="ds")
    return result, W(A).t(), W(A).abs().t(), 0


def _torch_coo_product(d):
    A, B = matrix(d, (40, 36)), dense(d, (36, 12))
    result = scorch.matmul(A.to_sparse(), B)
    return result, W(A) @ W(B), W(A).abs() @ W(B).abs(), 36


def _torch_csr_product(d):
    A, B = matrix(d, (40, 36)), dense(d, (36, 12))
    result = scorch.matmul(A.to_sparse_csr(), B)
    return result, W(A) @ W(B), W(A).abs() @ W(B).abs(), 36


def _torch_csr_spgemm(d):
    A, B = matrix(d, (30, 28)), matrix(d, (28, 26), seed=3)
    result = scorch.matmul(A.to_sparse_csr(), B.to_sparse_csr())
    return result, W(A) @ W(B), W(A).abs() @ W(B).abs(), 28


CASES.update(
    {
        "spmv": _spmv,
        "spgemm": _spgemm,
        "dense times sparse": _dense_times_sparse,
        "batched": _batched,
        "row sums": _row_sums,
        "sddmm": _sddmm,
        "sum": _sum,
        "difference with alpha": _difference_with_alpha,
        "element-wise product": _product,
        "sparse plus dense": _sparse_plus_dense,
        "broadcast sum": _broadcast_sum,
        "transpose": _transpose,
        "torch coo product": _torch_coo_product,
        "torch csr product": _torch_csr_product,
        "torch csr spgemm": _torch_csr_spgemm,
    }
)


@pytest.mark.parametrize("case", list(CASES), ids=list(CASES))
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_result_within_the_rounding_bound_of_a_float64_reference(dtype, case):
    result, reference, magnitude, terms = CASES[case](dtype)
    assert_within_bound(result, reference, magnitude, terms, dtype)


# --------------------------------------------------------------------------- #
# float16 and bfloat16 accumulate in float32
# --------------------------------------------------------------------------- #

# The number of ones whose sum a 16-bit accumulator cannot reach: past 2048 a float16
# sum of ones stays at 2048 (its spacing there is 2), past 256 a bfloat16 one stays at
# 256. Both counts are exactly representable in the dtype.
_ONES = {torch.float16: 4096, torch.bfloat16: 512}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=DTYPE_IDS[:2])
@pytest.mark.parametrize("program", ["row sum", "spmv", "spmm", "spgemm", "total"])
def test_float16_and_bfloat16_accumulate_in_float32(dtype, program):
    n = _ONES[dtype]
    ones = torch.ones(2, n, dtype=dtype)
    A = stored(ones, "ds")
    if program == "row sum":
        result = scorch.einsum("ij->i", A, format="d")
    elif program == "spmv":
        result = scorch.matmul(A, torch.ones(n, dtype=dtype))
    elif program == "spmm":
        result = scorch.matmul(A, torch.ones(n, 3, dtype=dtype))
    elif program == "spgemm":
        result = scorch.matmul(A, stored(torch.ones(n, 2, dtype=dtype), "ds"))
    else:
        result = scorch.einsum("ij->", A)
    result = as_torch(result)
    assert result.dtype == dtype
    expected = 2 * n if program == "total" else n
    assert bool((result == expected).all()), result


# --------------------------------------------------------------------------- #
# Every float16 and bfloat16 encoding is read exactly
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=DTYPE_IDS[:2])
def test_every_16_bit_encoding_is_read_exactly(dtype):
    """A kernel that copies each stored value into a dense result reads it through
    scorch_float16 or scorch_bfloat16 and writes the float it converts to; scorch_ops
    rounds that float back. The conversion to float is exact, so each stored encoding
    but a NaN comes back bit for bit (subnormals and infinities included), and a NaN
    comes back a NaN. The two zeros are not stored, and the result holds +0 there."""

    encodings = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16)
    values = encodings.view(dtype)
    operand = stored(values, "s")
    result = as_torch(scorch.einsum("i->i", operand, format="d"))
    assert result.dtype == dtype
    nan = torch.isnan(values)
    assert bool(torch.isnan(result[nan]).all())
    # Encodings the sparse operand stores: every one but the two zeros, which a sparse
    # tensor built from dense values does not store, and which the dense result holds.
    kept = ~nan & (values != 0)
    assert torch.equal(result[kept].view(torch.int16), values[kept].view(torch.int16))
    assert bool((result[values == 0] == 0).all())


# --------------------------------------------------------------------------- #
# Conversions and value maps
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("target", DTYPES + [torch.float32, torch.float64])
@pytest.mark.parametrize("source", DTYPES + [torch.float32, torch.float64])
def test_to_converts_the_stored_values_as_torch_converts_them(source, target):
    if source.is_complex and not target.is_complex:
        pytest.skip("torch keeps the real part and warns; tested on its own below")
    A = matrix(source, (12, 9))
    converted = stored(A, "ds").to(target)
    assert converted.dtype == target
    assert torch.equal(as_torch(converted), A.to(target))


def test_to_complex_to_real_keeps_the_real_part():
    """As torch's conversion, which keeps the real part (and warns once per process that
    it discards the imaginary one, so the warning is not checked here)."""

    A = matrix(torch.complex64, (12, 9))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        expected = A.to(torch.float32)
        converted = stored(A, "ds").to(torch.float32)
    assert torch.equal(as_torch(converted), expected)


def test_to_forms_and_shorthands():
    A = matrix(torch.float32, (6, 5))
    S = stored(A, "ds")
    assert S.to(torch.float32) is S
    assert S.to(torch.float32, copy=True) is not S
    assert S.to("cpu") is S
    assert S.to("cpu", torch.float16).dtype == torch.float16
    assert S.to(dtype=torch.bfloat16).dtype == torch.bfloat16
    assert S.to(torch.zeros(1, dtype=torch.complex128)).dtype == torch.complex128
    for method, dtype in (
        ("half", torch.float16),
        ("bfloat16", torch.bfloat16),
        ("float", torch.float32),
        ("double", torch.float64),
        ("cfloat", torch.complex64),
        ("cdouble", torch.complex128),
    ):
        converted = getattr(S, method)()
        assert converted.dtype == dtype
        assert torch.equal(as_torch(converted), A.to(dtype))


@pytest.mark.parametrize(
    "call, code",
    [
        (lambda S: S.to(torch.float64, layout=torch.strided), "to_keyword_unknown"),
        (lambda S: S.to(torch.float64, False, True, True), "to_arguments_invalid"),
        (lambda S: S.to(dtype="float64"), "to_dtype_type_invalid"),
    ],
    ids=["unknown keyword", "too many flags", "dtype not a torch.dtype"],
)
def test_to_refuses_arguments_tensor_to_refuses_with_a_code(call, code):
    """``STensor.to`` takes the forms ``Tensor.to`` takes and refuses the others with a
    ``TypeError``, as torch does, carrying a code."""

    S = stored(matrix(torch.float32, (4, 3)), "ds")
    with pytest.raises(TypeError) as raised:
        call(S)
    assert raised.value.code == code


def test_to_refuses_a_dtype_scorch_does_not_store():
    S = stored(matrix(torch.float32, (6, 5)), "ds")
    with pytest.raises(TensorValidationError) as refusal:
        S.to(torch.int16)
    assert refusal.value.code == "dtype_unsupported"


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_value_maps_match_torch(dtype):
    A = matrix(dtype, (12, 9))
    S = stored(A, "ds")
    assert torch.equal(as_torch(S.conj()), A.conj().resolve_conj())
    assert torch.equal(as_torch(S.conj_physical()), A.conj_physical())
    assert torch.equal(as_torch(S.abs()), A.abs())
    assert torch.equal(as_torch(S.real), A.real)
    if dtype.is_complex:
        assert torch.equal(as_torch(S.imag), A.imag)
    else:
        assert S.conj() is S
        assert S.real is S
        with pytest.raises(ImaginaryPartOfRealError):
            S.imag


# --------------------------------------------------------------------------- #
# Dtypes of mixed operands
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "first, second",
    [
        (torch.float16, torch.float32),
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float64),
        (torch.complex64, torch.float32),
        (torch.complex64, torch.float64),
        (torch.complex64, torch.complex128),
        (torch.float16, torch.complex64),
    ],
)
def test_sums_promote_as_torch_promotes(first, second):
    A, B = matrix(first, (10, 8)), matrix(second, (10, 8), seed=4)
    result = stored(A, "ds") + stored(B, "ds")
    expected = torch.promote_types(first, second)
    assert result.dtype == expected
    torch.testing.assert_close(as_torch(result), A.to(expected) + B.to(expected))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_a_complex_number_promotes_a_real_tensor_as_torch_does(dtype):
    """``A + 1j`` and ``A * (2 - 1j)``: torch's complex dtype of the real one (complex64
    for bfloat16 and float32, complex128 for float64; float16's is complex32, which Scorch
    does not store, test_elementwise.py)."""

    A = matrix(dtype, (10, 8))
    expected = torch.result_type(A, 1j)
    for ours, theirs in (
        (stored(A, "ds") + 1j, A + 1j),
        (stored(A, "ds") * (2 - 1j), A * (2 - 1j)),
    ):
        assert ours.dtype == theirs.dtype == expected
        torch.testing.assert_close(as_torch(ours), theirs)


@pytest.mark.parametrize(
    "first, second", [(torch.float16, torch.float32), (torch.complex64, torch.float32)]
)
def test_products_of_mixed_dtypes_are_refused_as_torch_refuses_them(first, second):
    A, B = matrix(first, (10, 8)), dense(second, (8, 3))
    with pytest.raises(RuntimeError):
        torch.mm(A.to_sparse(), B)
    with pytest.raises(OperandDtypeMismatchError):
        scorch.matmul(stored(A, "ds"), B)


# --------------------------------------------------------------------------- #
# Gradients
# --------------------------------------------------------------------------- #


def _complex_pair(rows=6, inner=5, cols=3, seed=0):
    A = matrix(torch.complex128, (rows, inner), density=0.5, seed=seed)
    B = dense(torch.complex128, (inner, cols), seed=seed + 1)
    return A, B


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("layout", ["csr", "coo"])
def test_complex_product_with_a_torch_sparse_operand_passes_gradcheck(layout, side):
    """The dense operand's gradient, against finite differences (the sparse operand's is
    compared with torch's own below)."""

    A, B = _complex_pair()
    if side == "right":
        # x @ A, with A the transpose of the left case's matrix.
        A, B = A.t().contiguous(), B.t().contiguous()
    sparse = A.to_sparse_csr() if layout == "csr" else A.to_sparse().coalesce()
    B.requires_grad_()

    def product(dense_operand):
        if side == "left":
            return scorch.matmul(sparse, dense_operand)
        return scorch.matmul(dense_operand, sparse)

    assert torch.autograd.gradcheck(product, (B,))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("layout", ["csr", "coo"])
def test_complex_product_gradients_are_torchs(layout, side):
    """torch's gradients of ``A @ B`` (left) and ``x @ A`` (right) for a torch sparse
    complex ``A``: ``G B^H`` and ``A^H G``, ``x^H G`` and ``G A^H``."""

    A, B = _complex_pair()
    G = dense(torch.complex128, (6, 3), seed=9)
    if side == "right":
        A, B, G = A.t().contiguous(), B.t().contiguous(), G.t().contiguous()
    make = (
        (lambda d: d.to_sparse_csr())
        if layout == "csr"
        else (lambda d: d.to_sparse().coalesce())
    )

    def product(f, sparse, other):
        return f(sparse, other) if side == "left" else f(other, sparse)

    ours_a, ours_b = make(A).requires_grad_(), B.clone().requires_grad_()
    product(scorch.matmul, ours_a, ours_b).backward(G)
    theirs_a, theirs_b = make(A).requires_grad_(), B.clone().requires_grad_()
    product(torch.matmul, theirs_a, theirs_b).backward(G)
    torch.testing.assert_close(ours_b.grad, theirs_b.grad)
    torch.testing.assert_close(as_torch(ours_a.grad), as_torch(theirs_a.grad))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("layout", ["csr", "coo"])
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_a_product_with_a_torch_sparse_operand_is_a_dense_tensor(dtype, layout, side):
    """``A @ B`` and ``x @ A`` with a torch sparse ``A`` return a dense torch.Tensor, as
    torch's do (torch refuses the CSR products of float16 and bfloat16; Scorch computes
    them the same way)."""

    A = matrix(dtype, (12, 9))
    sparse = A.to_sparse_csr() if layout == "csr" else A.to_sparse()
    if side == "left":
        other = dense(dtype, (9, 4))
        result = scorch.matmul(sparse, other)
        reference, magnitude = W(A) @ W(other), W(A).abs() @ W(other).abs()
        terms = 9
    else:
        other = dense(dtype, (5, 12))
        result = scorch.matmul(other, sparse)
        reference, magnitude = W(other) @ W(A), W(other).abs() @ W(A).abs()
        terms = 12
    assert type(result) is torch.Tensor and result.layout == torch.strided
    assert_within_bound(result, reference, magnitude, terms, dtype)


_COMPRESSED_VALUE_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.float16,
    torch.bfloat16,
    torch.complex64,
    torch.complex128,
]


def _compressed_operand(dtype, shape, layout, seed):
    if dtype.is_floating_point or dtype.is_complex:
        values = matrix(dtype, shape, seed=seed)
    else:
        generator = torch.Generator().manual_seed(seed)
        kept = torch.rand(shape, generator=generator) < 0.3
        values = (torch.randint(1, 4, shape, generator=generator) * kept).to(dtype)
    return values, values.to_sparse_csc() if layout == "csc" else values.to_sparse_csr()


@pytest.mark.parametrize(
    "dtype",
    _COMPRESSED_VALUE_DTYPES,
    ids=[str(d)[6:] for d in _COMPRESSED_VALUE_DTYPES],
)
@pytest.mark.parametrize("layouts", [("csr", "csr"), ("csc", "csr"), ("csr", "csc")])
@pytest.mark.parametrize("route", ["c_entry", "python"])
def test_two_torch_compressed_operands_give_a_torch_csr_tensor_in_every_dtype(
    dtype, layouts, route
):
    """The product of two torch CSR or CSC matrices is the torch sparse CSR tensor torch
    returns for it at every value dtype, not only at the dtypes the prebuilt CSR x CSR
    kernel serves (float32, float64, int32, int64): the dtype chooses the kernel, not
    the result's type. ``format=`` still asks for an STensor."""

    from scorch._core import ops

    A, a = _compressed_operand(dtype, (14, 11), layouts[0], seed=1)
    B, b = _compressed_operand(dtype, (11, 13), layouts[1], seed=2)
    product = ops.matmul if route == "c_entry" else ops._matmul_python
    result = product(a, b)
    assert type(result) is torch.Tensor and result.layout is torch.sparse_csr
    assert result.dtype is dtype and result.shape == (14, 13)
    index = torch.int64 if ops._SPGEMM_INT64_INDICES else torch.int32
    assert result.crow_indices().dtype is index and result.col_indices().dtype is index
    torch._validate_sparse_csr_tensor_args(
        result.crow_indices(), result.col_indices(), result.values(), result.shape
    )
    if dtype.is_floating_point or dtype.is_complex:
        assert_within_bound(result, W(A) @ W(B), W(A).abs() @ W(B).abs(), 11, dtype)
    else:
        expected = (A.to(torch.int64) @ B.to(torch.int64)).to(dtype)
        assert torch.equal(result.to_dense(), expected)
    assert type(product(a, b, format="ds")) is STensor


@pytest.mark.parametrize(
    "dtype", [torch.complex64, torch.complex128], ids=["complex64", "complex128"]
)
@pytest.mark.parametrize("order", [[0, 1], [1, 0]], ids=["csr", "csc"])
@pytest.mark.parametrize("gradient", ["same", "strided", "coo", "compressed"])
def test_a_complex_product_of_torch_compressed_operands_records_its_gradient(
    dtype, order, gradient
):
    """torch's CSR and CSC constructors refuse to record a gradient of complex values,
    so the complex product of two torch compressed operands is returned through a
    Function whose backward is the constructor's derivative (einsum_grad,
    ``_ComplexCompressedOver``). Its operands' gradients equal those of the dense
    product given the output gradient at the result's stored positions, for an output
    gradient over the result's own arrays, a strided one, a COO one, and a compressed
    one over other arrays."""

    A, a = _compressed_operand(dtype, (9, 7), "csr", seed=1)
    B, b = _compressed_operand(dtype, (7, 8), "csr", seed=2)
    a.requires_grad_()
    b.requires_grad_()
    result = scorch.matmul(a, b, output_mode_order=order)
    layout = torch.sparse_csr if order == [0, 1] else torch.sparse_csc
    assert result.layout is layout and result.requires_grad
    weights = dense(dtype, (9, 8), seed=3)
    stored = result.detach()
    if gradient == "same":
        output_gradient = weights.sparse_mask(stored)
    elif gradient == "strided":
        output_gradient = weights
    elif gradient == "coo":
        output_gradient = weights.to_sparse()
    else:
        kept = torch.rand(9, 8, generator=torch.Generator().manual_seed(4)) < 0.5
        other = weights * kept
        output_gradient = (
            other.to_sparse_csr()
            if layout is torch.sparse_csr
            else other.to_sparse_csc()
        )
    torch.autograd.backward(result, grad_tensors=output_gradient)

    positions = stored.to_sparse_coo().coalesce().indices()
    at_stored = torch.zeros(9, 8, dtype=torch.bool)
    at_stored[positions[0], positions[1]] = True
    given = output_gradient
    given = given if given.layout is torch.strided else given.to_dense()
    A_dense = W(A).requires_grad_()
    B_dense = W(B).requires_grad_()
    torch.autograd.backward(A_dense @ B_dense, grad_tensors=W(given) * at_stored)
    tolerance = 1e-12 if dtype is torch.complex128 else 1e-5
    for got, want in ((a.grad, A_dense.grad), (b.grad, B_dense.grad)):
        error = (W(got.to_dense()) - want).abs().max()
        assert error <= tolerance * max(1.0, want.abs().max().item())


def test_complex_einsum_gradient_of_stored_values_passes_gradcheck():
    A, B = _complex_pair()
    structure = stored(A, "ds")
    values = structure._storage._value.clone().requires_grad_()
    B.requires_grad_()

    def program(stored, dense_operand):
        operand = structure._over_structure(stored)
        return as_torch(scorch.einsum("ik,kj->ij", operand, dense_operand))

    assert torch.autograd.gradcheck(program, (values, B))
    assert torch.autograd.gradgradcheck(program, (values, B))


def test_complex_spgemm_gradients_pass_gradcheck():
    A = matrix(torch.complex128, (5, 4), density=0.6, seed=0)
    B = matrix(torch.complex128, (4, 3), density=0.6, seed=2)
    left, right = stored(A, "ds"), stored(B, "ds")
    a = left._storage._value.clone().requires_grad_()
    b = right._storage._value.clone().requires_grad_()

    def program(a_values, b_values):
        product = scorch.einsum(
            "ik,kj->ij",
            left._over_structure(a_values),
            right._over_structure(b_values),
            format="dd",
        )
        return as_torch(product)

    assert torch.autograd.gradcheck(program, (a, b))


def test_complex_alpha_gradient_is_conjugated():
    A = matrix(torch.complex128, (6, 5), density=0.5, seed=0)
    B = matrix(torch.complex128, (6, 5), density=0.5, seed=1)
    left, right = stored(A, "ds"), stored(B, "ds")
    a = left._storage._value.clone().requires_grad_()
    b = right._storage._value.clone().requires_grad_()
    alpha = 0.25 + 1.5j

    def program(a_values, b_values):
        return as_torch(
            left._over_structure(a_values).add(
                right._over_structure(b_values), alpha=alpha
            )
        )

    assert torch.autograd.gradcheck(program, (a, b))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=DTYPE_IDS[:2])
def test_16_bit_product_gradients_round_float32_results(dtype):
    """A 16-bit gradient is a product like the forward: within its rounding bound of the
    float64 gradient of the same values."""

    A, B = matrix(dtype, (30, 26)), dense(dtype, (26, 7))
    G = dense(dtype, (30, 7), seed=9)
    ours = B.clone().requires_grad_()
    scorch.matmul(A.to_sparse_csr(), ours).backward(G)
    assert_within_bound(
        ours.grad, W(A).t() @ W(G), W(A).abs().t() @ W(G).abs(), 30, dtype
    )


# --------------------------------------------------------------------------- #
# The value types of csrc/kernel_support.h, in hand-written kernel libraries
# --------------------------------------------------------------------------- #


# The table every hand-written library below exports: a dense result of the given rank
# and dtype, no inputs.
def _interface(rank: int, dtype: str) -> str:
    levels = ", ".join(["SCORCH_KERNEL_DENSE"] * rank)
    kinds = ", ".join(["0"] * rank)
    return (
        "\nnamespace {\n"
        f"const int32_t test_level_types[] = {{{levels}}};\n"
        f"const int32_t test_level_kinds[] = {{{kinds}}};\n"
        "}  // namespace\n"
        "SCORCH_KERNEL_EXPORT const ScorchKernelInterface scorch_kernel_interface = "
        + interface_initializer(
            abi_version="SCORCH_KERNEL_ABI_VERSION",
            function_name='"evaluate"',
            result_dtype=dtype,
            result_rank=str(rank),
            result_level_types="test_level_types",
            result_level_kinds="test_level_kinds",
        )
        + ";\n"
        "SCORCH_KERNEL_EXPORT int32_t scorch_kernel_run(const ScorchKernelCall* call) "
        "noexcept {\n"
        "  return scorch_kernel::run<&evaluate>(call);\n"
        "}\n"
    )


# Row 0: scorch_float16_bits_to_float_integer of each of the 65536 encodings, in the
# order of their bits; row 1: scorch_float16's conversion, the one kernels use on this
# host (_Float16, F16C or the integer one); row 2: scorch_bfloat16's.
_CONVERSIONS = (
    "SCORCH_KERNEL_BODY void evaluate(const ScorchKernelCall* scorch_call) {\n"
    "  constexpr int64_t kCodes = 65536;\n"
    "  scorch_array values = scorch_array_empty<float>(scorch_call, 3 * kCodes);\n"
    "  float* out = values.data<float>();\n"
    "  for (int64_t i = 0; i < kCodes; ++i) {\n"
    "    const uint16_t bits = static_cast<uint16_t>(i);\n"
    "    out[i] = scorch_float16_bits_to_float_integer(bits);\n"
    "    out[kCodes + i] = static_cast<float>(scorch_float16{bits});\n"
    "    out[2 * kCodes + i] = static_cast<float>(scorch_bfloat16{bits});\n"
    "  }\n"
    "  scorch_result_assign(scorch_call, {{}, {}}, values);\n"
    "}\n" + _interface(2, "SCORCH_KERNEL_FLOAT32")
)


def test_every_16_bit_encoding_converts_to_torchs_float(tmp_path):
    """Each conversion to float gives torch's float for every encoding (``x.float()``),
    bit for bit; a NaN gives a NaN (a hardware conversion may set a signaling NaN's quiet
    bit). The integer conversion is the one a compiler with neither _Float16 nor F16C
    uses, so it is checked here on every host, as is the one this host's kernels use."""

    kernel = build_kernel_library(str(tmp_path), _CONVERSIONS, "value_conversions")
    result = kernel.evaluate([3, 65536]).storage.value.reshape(3, 65536)
    bits = torch.arange(65536, dtype=torch.int64)
    encodings = torch.where(bits >= 2**15, bits - 2**16, bits).to(torch.int16)
    for row, dtype in ((0, torch.float16), (1, torch.float16), (2, torch.bfloat16)):
        expected = encodings.view(dtype).float()
        got = result[row]
        nan = torch.isnan(expected)
        assert torch.equal(torch.isnan(got), nan), row
        assert torch.equal(
            got[~nan].view(torch.int32), expected[~nan].view(torch.int32)
        ), row


# Quotients of complex64 values whose parts are near 1e30 (even k) or 1e-30 (odd k): the
# squared magnitude of each divisor (near 1e60 or 1e-60) is out of float32's range.
_QUOTIENTS = (
    "SCORCH_KERNEL_BODY void evaluate(const ScorchKernelCall* scorch_call) {\n"
    "  const int64_t count = scorch_result_shape(scorch_call, 1)[0];\n"
    "  scorch_array values = scorch_array_empty<scorch_complex64>(scorch_call, count);\n"
    "  scorch_complex64* out = values.data<scorch_complex64>();\n"
    "  for (int64_t k = 0; k < count; ++k) {\n"
    "    const float scale = k % 2 == 0 ? 1e30f : 1e-30f;\n"
    "    const scorch_complex64 a(scale * (float(k % 7) - 3.5f),\n"
    "                             scale * (0.25f * float(k) - 2.0f));\n"
    "    const scorch_complex64 b(scale * (1.5f * float((k * 5) % 11) - 7.0f),\n"
    "                             scale * (0.75f * float((k * 3) % 13) - 4.5f));\n"
    "    out[k] = a / b;\n"
    "  }\n"
    "  scorch_result_assign(scorch_call, {{}}, values);\n"
    "}\n" + _interface(1, "SCORCH_KERNEL_COMPLEX64")
)


def test_complex_division_scales_by_the_divisor(tmp_path):
    """scorch_complex divides by Smith's method (R. L. Smith, Algorithm 116, CACM 1962),
    as c10::complex and NumPy do: it scales by the divisor's larger part, so each
    quotient is within a few units of complex64's rounding even where ``c^2 + d^2``, the
    textbook formula's divisor, overflows or underflows float32 (the formula then gives
    NaN, infinity or zero)."""

    count = 40
    kernel = build_kernel_library(str(tmp_path), _QUOTIENTS, "complex_quotients")
    got = kernel.evaluate([count]).storage.value
    assert got.dtype == torch.complex64
    k = torch.arange(count)
    scale = torch.where(k % 2 == 0, 1e30, 1e-30).to(torch.float32)

    def part(x):  # x is exact in float32; the product rounds as the kernel's does
        return scale * x.to(torch.float32)

    a = torch.complex(part(k % 7 - 3.5), part(0.25 * k - 2.0))
    b = torch.complex(
        part(1.5 * ((k * 5) % 11) - 7.0), part(0.75 * ((k * 3) % 13) - 4.5)
    )
    reference = a.to(torch.complex128) / b.to(torch.complex128)
    assert bool(torch.isfinite(got).all()), got
    error = (got.to(torch.complex128) - reference).abs()
    assert bool((error <= 16 * 2.0**-24 * reference.abs()).all())


# --------------------------------------------------------------------------- #
# Operations with no complex definition
# --------------------------------------------------------------------------- #


def test_complex_softmax_and_attention_are_refused():
    A = matrix(torch.complex64, (8, 8), density=0.5).to_sparse_csr()
    with pytest.raises(ComplexValuesUnsupportedError):
        scorch.sparse_softmax_csr(A.crow_indices(), A.values())
    Q = dense(torch.complex64, (8, 2, 4))
    with pytest.raises(ComplexValuesUnsupportedError):
        scorch.sparse_attention(A.crow_indices(), A.col_indices(), Q, Q, Q)


def test_complex_relu_layer_is_refused():
    W_ = stored(matrix(torch.complex64, (8, 6), density=0.5), "ds")
    x = dense(torch.complex64, (4, 6))
    with pytest.raises(ComplexValuesUnsupportedError):
        scorch.sparse_linear(x, W_, activation="relu")
