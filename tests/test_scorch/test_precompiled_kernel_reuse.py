"""A kernel built by ``einsum(..., compile_only=True)`` on TensorSpecs is the kernel the
same call runs on STensors of that layout, dtype and device, with no second build.

Series step 31c changed how ``ops._einsum_cache_key`` reads an operand (an STensor's
layout, dtype and device from its metadata; torch's dtypes and devices as objects).
Precompiling on specs and then running on tensors is the workflow a change to that key
could break without any result changing, so these tests count builds.  They hold on the
tree before step 31c as well.  They pin:

* after a compile-only call on specs, the same call on STensors whose layout, dtype and
  device are the specs' builds nothing, and a second such call builds nothing and reads
  the one dispatch entry the first made; the results equal the float64 product;
* specs and STensors of one layout, dtype and device give one dispatch key;
* the same call at another shape loads the kernel the first shape built (its source,
  and so its name, is the same): no extent is compiled into a generated kernel, so a new
  shape lowers again and compiles nothing;
* the kernels ``precompile_kernels`` builds on 1 x 1 specs are the ones the products of
  those formats load at other shapes.
"""

from __future__ import annotations

from typing import Any, List, Tuple

import pytest
import torch

import scorch
import scorch._core.ops as ops  # type: ignore[import-untyped]
from scorch import STensor  # type: ignore[import-untyped]
from scorch._core.layout import TensorSpec  # type: ignore[import-untyped]


def _sparse(rows: int, cols: int) -> STensor:
    generator = torch.Generator().manual_seed(11)
    dense = torch.rand(rows, cols, generator=generator, dtype=torch.float64)
    dense[dense < 0.5] = 0.0
    return STensor.from_torch(dense).to_sparse("ds")


def _dense(*shape: int) -> STensor:
    generator = torch.Generator().manual_seed(12)
    values = torch.rand(*shape, generator=generator, dtype=torch.float64)
    return STensor.from_torch(values)


def _spec_of(tensor: STensor, name: str) -> TensorSpec:
    """A spec with the tensor's format, shape, mode order, both dtypes and device."""
    return TensorSpec(
        tensor.format,
        tuple(tensor.shape),
        dtype=tensor.dtype,
        device=tensor.device,
        mode_order=tuple(tensor.mode_order),
        index_dtype=tensor.index_dtype,
        name=name,
    )


# Each case: expression, output format, operands.
_CASES = {
    "spmm": ("ik,kj->ij", "dd", lambda: (_sparse(6, 5), _dense(5, 4))),
    "spmv": ("ij,j->i", "d", lambda: (_sparse(6, 5), _dense(5))),
}


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch, fresh_kernel_caches: None) -> List[Any]:
    """Every kernel einsum loads, counted; the kernel caches start empty."""
    loaded: List[Any] = []
    real = ops._load_validated_prepared_kernel

    def counted(prepared: Any) -> Any:
        loaded.append(prepared)
        return real(prepared)

    monkeypatch.setattr(ops, "_load_validated_prepared_kernel", counted)
    return loaded


@pytest.mark.parametrize("case", sorted(_CASES))
def test_stensors_run_the_kernel_precompiled_on_their_specs(
    case: str, builds: List[Any]
) -> None:
    expression, output_format, make = _CASES[case]
    tensors: Tuple[STensor, ...] = make()
    specs = [_spec_of(t, f"t{index}") for index, t in enumerate(tensors)]
    spec_result = scorch.einsum(
        expression, *specs, compile_only=True, format=output_format
    )
    assert isinstance(spec_result, TensorSpec)
    assert len(builds) == 1

    # ``to_torch`` densifies the operand's own storage unless asked not to, after which
    # the calls below would be all-dense and torch's (``_dense_einsum``), not the
    # precompiled kernel's.
    want = torch.einsum(expression, *(t.to_torch(layout=torch.strided) for t in tensors))
    assert [t.format for t in tensors] == [spec.format for spec in specs]
    for call in range(2):
        got = scorch.einsum(expression, *tensors, format=output_format)
        assert len(builds) == 1, f"call {call} built a kernel"
        assert len(ops._einsum_dispatch_cache) == 1
        assert torch.allclose(got.to_torch(layout=torch.strided), want, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("case", sorted(_CASES))
def test_specs_and_stensors_of_one_layout_give_one_dispatch_key(case: str) -> None:
    expression, output_format, make = _CASES[case]
    tensors = make()
    specs = tuple(_spec_of(t, f"t{index}") for index, t in enumerate(tensors))
    by_specs = ops._einsum_cache_key(expression, specs, output_format, None, None)
    by_tensors = ops._einsum_cache_key(expression, tensors, output_format, None, None)
    assert by_specs == by_tensors
    assert hash(by_specs) == hash(by_tensors)


def _names(builds: List[Any]) -> List[str]:
    """The kernels loaded, by name: a hash of the kernel's source and build options."""
    return [prepared.request.name for prepared in builds]


# Each case: expression, output format, operands of a given row and column count.
_SIZED_CASES = {
    "spmm": (
        "ik,kj->ij",
        "dd",
        lambda rows, cols: (_sparse(rows, cols), _dense(cols, 4)),
    ),
    "spmv": ("ij,j->i", "d", lambda rows, cols: (_sparse(rows, cols), _dense(cols))),
    "spgemm": (
        "ik,kj->ij",
        "ds",
        lambda rows, cols: (_sparse(rows, cols), _sparse(cols, rows)),
    ),
}


@pytest.mark.parametrize("case", sorted(_SIZED_CASES))
def test_a_new_shape_loads_the_kernel_the_first_shape_built(
    case: str, builds: List[Any]
) -> None:
    expression, output_format, make = _SIZED_CASES[case]
    first: List[str] = []
    for rows, cols in ((6, 5), (40, 30), (1, 1), (3, 200)):
        tensors = make(rows, cols)
        want = torch.einsum(expression, *(t.to_torch(layout=torch.strided) for t in tensors))
        builds.clear()
        got = scorch.einsum(expression, *tensors, format=output_format)
        assert isinstance(got, STensor)
        assert torch.allclose(got.to_torch(layout=torch.strided), want, rtol=1e-12, atol=0.0)
        # A new shape lowers again: one kernel loaded per call.
        assert len(builds) == 1, (rows, cols)
        if not first:
            first = _names(builds)
        assert _names(builds) == first, (rows, cols)


def test_precompile_kernels_builds_the_kernels_products_at_other_shapes_load(
    builds: List[Any],
) -> None:
    scorch.precompile_kernels()
    precompiled = set(_names(builds))
    assert len(precompiled) == 5

    def operand(
        rows: int, cols: int, fmt: str, seed: int
    ) -> Tuple[torch.Tensor, STensor]:
        generator = torch.Generator().manual_seed(seed)
        dense = torch.rand(rows, cols, generator=generator)
        if fmt != "dd":
            dense[dense < 0.8] = 0.0
            return dense, STensor.from_torch(dense).to_sparse(fmt)
        return dense, STensor.from_torch(dense)

    for rows, inner, cols in ((40, 30, 8), (300, 200, 64)):
        for left, right, out in (
            ("ds", "dd", "dd"),
            ("oo", "dd", "dd"),
            ("oo", "ds", "dd"),
            ("ds", "ds", "dd"),
            ("ds", "ds", "ds"),
        ):
            a, a_held = operand(rows, inner, left, 1)
            b, b_held = operand(inner, cols, right, 2)
            assert a_held.dtype == b_held.dtype == torch.float32
            builds.clear()
            got = scorch.einsum("ik,kj->ij", a_held, b_held, format=out)
            assert set(_names(builds)) <= precompiled, (rows, left, right, out)
            assert len(builds) == 1, (rows, left, right, out)
            assert isinstance(got, STensor)
            assert torch.allclose(got.to_torch(layout=torch.strided), a @ b, rtol=1e-5, atol=1e-5)
