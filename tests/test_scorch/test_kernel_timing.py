"""``scorch.timing()`` records each kernel a call runs, and changes nothing about the call.

Every route reports what it ran: the generated kernels of ``einsum``, ``matmul``, ``spmv``
and ``lower_and_exec_cin`` (kind ``generated``, with the library's path, cold and warm),
the prebuilt kernels of ``scorch_ops`` through their bindings and through plans (kind
``prebuilt``, by name), and the products Scorch hands to PyTorch (kind ``torch``).  A timed
call returns the same type and bits as the untimed one, is served by the same plan and
keeps its derivative.  Contexts nest, are per thread, and close when their block raises.
``time_dict=``, the keyword this replaces, is refused by every entry.
"""

from __future__ import annotations

import os
import threading
from typing import Callable, Dict, List

import pytest
import torch

import scorch
import scorch_ops
from scorch import STensor
from scorch._core import kernel_timing
from scorch._core import tiling
from scorch.exceptions import KeywordArgumentError, defect_code
from scorch._core import ops
from scorch._core.ops import lower_and_exec_cin
from scorch._core.plan import plans_of
from tests.test_scorch import test_sparse_workspace_dense_result as direct_cin


@pytest.fixture(autouse=True)
def no_context_left_open():
    assert scorch_ops.timing_open() == 0 and kernel_timing._OPEN[0] == 0
    yield
    assert scorch_ops.timing_open() == 0 and kernel_timing._OPEN[0] == 0


def _csr(rows: int = 9, columns: int = 7, seed: int = 3) -> STensor:
    generator = torch.Generator().manual_seed(seed)
    dense = torch.randn(rows, columns, generator=generator, dtype=torch.float32)
    dense[torch.rand(rows, columns, generator=generator) < 0.6] = 0.0
    dense[2] = 0.0
    return STensor.from_torch(dense).to_sparse("ds")


def _dense(*shape: int, seed: int = 4) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=torch.float32)


def _torch_csr(rows: int, columns: int, seed: int) -> torch.Tensor:
    return _csr(rows, columns, seed).to_torch().to_sparse_csr()


def _sparse(
    tensor_format: str, rows: int = 9, columns: int = 7, seed: int = 3
) -> STensor:
    return STensor.from_torch(_csr(rows, columns, seed).to_torch()).to_sparse(
        tensor_format
    )


def _direct_cin() -> Callable[[], STensor]:
    """``lower_and_exec_cin`` on operands built before the call: building them runs
    conversion kernels of their own."""
    a, b, _ = direct_cin._operands("ds")
    program = direct_cin._program("ds", "dd", False)
    return lambda: lower_and_exec_cin(program, [direct_cin.N, direct_cin.M], a, b)


def _sddmm() -> Callable[[], STensor]:
    """The sampled product ``S * (Q @ K.T)`` of a float32 COO ``S``, which a prebuilt
    kernel of ``scorch_ops`` computes, on operands built before the call."""

    s, q, k = (
        _sparse("oo", 6, 5),
        STensor.from_torch(_dense(6, 4)),
        STensor.from_torch(_dense(5, 4, seed=5)),
    )
    return lambda: scorch.einsum("ij,ik,jk->ij", s, q, k)


# Each call is made on operands built before the context opens: building a sparse operand
# runs a conversion kernel of its own.
GENERATED: Dict[str, Callable[[], Callable[[], object]]] = {
    "matmul csr x dense": lambda: (
        lambda a=_csr(), b=_dense(7, 5): scorch.matmul(a, b, use_cache=False)
    ),
    "matmul csr x vector": lambda: (
        lambda a=_csr(), b=_dense(7): scorch.matmul(a, b, use_cache=False)
    ),
    "spmv": lambda: (
        lambda a=_csr(), b=STensor.from_torch(_dense(7)): ops.spmv(a, b)
    ),
    "einsum csr x dense": lambda: (
        lambda a=_csr(), b=_dense(7, 5): scorch.einsum(
            "ij,jk->ik", a, b, use_cache=False
        )
    ),
    "lower_and_exec_cin": _direct_cin,
    "matmul dcsr x dense": lambda: (
        lambda a=_sparse("ss"), b=_dense(7, 5): scorch.matmul(a, b, use_cache=False)
    ),
    "matmul sd x dense": lambda: (
        lambda a=_sparse("sd"), b=_dense(7, 5): scorch.matmul(a, b, use_cache=False)
    ),
    "einsum sparse result": lambda: (
        lambda a=_csr(), b=_sparse("ds", 7, 6, 8): scorch.einsum(
            "ij,jk->ik", a, b, format="ds"
        )
    ),
}

# (call, the kind and name of the record its product makes)
NOT_GENERATED: Dict[str, Callable[[], tuple]] = {
    "prebuilt csr x dense": lambda: (
        lambda a=_csr(), b=_dense(7, 5): scorch.matmul(a, b),
        ("prebuilt", "spmm_csr_float_v2"),
    ),
    "prebuilt csr x vector": lambda: (
        lambda a=_csr(), b=_dense(7): scorch.matmul(a, b),
        ("prebuilt", "prebuilt_spmv_csr_f32"),
    ),
    "torch dense product": lambda: (
        lambda a=_dense(4, 6), b=_dense(6, 3, seed=5): scorch.matmul(a, b),
        ("torch", "torch.matmul"),
    ),
    "dense einsum": lambda: (
        lambda a=_dense(4, 6), b=_dense(6, 3, seed=5): scorch.einsum("ij,jk->ik", a, b),
        ("torch", "torch.einsum"),
    ),
    "out= product": lambda: (
        lambda a=_dense(4, 6), b=_dense(6, 3, seed=5), out=torch.empty(4, 3): (
            scorch.matmul(a, b, out=out)
        ),
        ("torch", "torch.matmul"),
    ),
    "torch sparse csr product": lambda: (
        lambda a=_torch_csr(9, 7, 3), b=_torch_csr(7, 6, 8): scorch.matmul(a, b),
        ("prebuilt", "prebuilt_spmspm_csr_f32"),
    ),
    "prebuilt sddmm": lambda: (_sddmm(), ("prebuilt", "sddmm_coo_float_prebuilt")),
    "prebuilt csr x csr": lambda: (
        lambda a=_csr(), b=_sparse("ds", 7, 6, 8): scorch.matmul(a, b),
        ("prebuilt", "prebuilt_spmspm_csr_f32"),
    ),
}


def _timed(call: Callable[[], object]) -> scorch.KernelTiming:
    with scorch.timing() as t:
        call()
    return t


def _check_records(records: List[scorch.KernelTime]) -> None:
    assert records, "a call that ran a kernel recorded none"
    for record in records:
        assert record.kind in kernel_timing.KIND_NAMES
        assert isinstance(record.seconds, float) and record.seconds >= 0.0
        assert (record.path is not None) == (record.kind == "generated")
        assert not record.candidate


# 1. What each route records.


@pytest.mark.parametrize("route", sorted(GENERATED))
def test_a_generated_kernel_records_its_library_cold_and_warm(route: str) -> None:
    paths = []
    for _ in range(2):  # the first call may build; the second is served warm
        t = _timed(GENERATED[route]())
        _check_records(t.records)
        generated = [r for r in t.records if r.kind == "generated"]
        assert len(generated) == 1, t.records
        assert os.path.isfile(generated[0].path), generated[0].path
        paths.append(generated[0].path)
    assert paths[0] == paths[1]


@pytest.mark.parametrize("route", sorted(NOT_GENERATED))
def test_a_route_without_a_generated_kernel_records_what_it_ran(route: str) -> None:
    call, (kind, name) = NOT_GENERATED[route]()
    t = _timed(call)
    _check_records(t.records)
    assert [(r.kind, r.name) for r in t.records] == [(kind, name)]
    assert t.seconds == t.records[0].seconds


def test_the_batched_product_records_the_rank_two_product_it_ran() -> None:
    """A sparse matrix times a stack of dense matrices runs one rank-two product."""

    a, b = _csr(), _dense(3, 7, 5)
    t = _timed(lambda: scorch.matmul(a, b))
    _check_records(t.records)
    assert len(t.kernels) == 1


def test_each_context_records_its_own_calls() -> None:
    """A generated call, then a prebuilt one, then a product handed to torch, each timed
    in its own context: each context holds its own call's kernel only."""

    generated = GENERATED["matmul csr x dense"]()
    prebuilt, _ = NOT_GENERATED["prebuilt csr x dense"]()
    dense, _ = NOT_GENERATED["torch dense product"]()
    first = _timed(generated)
    assert [r.kind for r in first.records] == ["generated"]
    assert [r.kind for r in _timed(prebuilt).records] == ["prebuilt"]
    assert [r.kind for r in _timed(dense).records] == ["torch"]
    assert [r.path for r in _timed(generated).records] == [first.records[0].path]


def test_the_prebuilt_sddmm_result_is_the_untimed_one() -> None:
    call = _sddmm()
    with scorch.timing() as t:
        result = call()
    assert [r.name for r in t.records] == ["sddmm_coo_float_prebuilt"]
    sample = _sparse("oo", 6, 5).to_torch()
    expected = sample * (_dense(6, 4) @ _dense(5, 4, seed=5).T)
    torch.testing.assert_close(result.to_torch(), expected)


def test_a_call_refused_before_its_kernel_records_nothing() -> None:
    a, b = _csr(), _dense(6, 5)
    with scorch.timing() as t:
        with pytest.raises(Exception):
            scorch.matmul(a, b)
    assert t.records == []


def test_no_context_keeps_no_records() -> None:
    """Calls made with no context open leave nothing behind: the next context starts at
    the beginning of an empty buffer."""

    call, _ = NOT_GENERATED["prebuilt csr x dense"]()
    for _ in range(3):
        call()
    start = scorch_ops.timing_enter()
    assert start == 0
    assert scorch_ops.timing_exit(start) == []


# 2. Timing changes nothing about the call.


def _matmul_routes() -> Dict[str, tuple]:
    A = _dense(9, 7)
    A[A.abs() < 0.6] = 0.0
    X, v, L = _dense(7, 4, seed=5), _dense(7, seed=7), _dense(4, 9, seed=11)
    B = _dense(7, 4, seed=13)
    B[B.abs() < 0.6] = 0.0
    return {
        "two dense tensors": (A, X),
        "dense STensor pair": (STensor.from_torch(A), STensor.from_torch(X)),
        "prebuilt SpMM": (STensor.from_torch(A).to_sparse("ds"), X),
        "generated SpMM": (STensor.from_torch(A).to_sparse("ss"), X),
        "prebuilt SpMV": (STensor.from_torch(A).to_sparse("ds"), v),
        "torch CSR SpMM": (A.to_sparse_csr(), X),
        "x @ A": (L, STensor.from_torch(A).to_sparse("ds")),
        "x @ torch CSR A": (L, A.to_sparse_csr()),
        "prebuilt SpGEMM": (
            STensor.from_torch(A).to_sparse("ds"),
            STensor.from_torch(B).to_sparse("ds"),
        ),
        "torch CSR SpGEMM": (A.to_sparse_csr(), B.to_sparse_csr()),
        "COO x COO": (A.to_sparse(), B.to_sparse()),
    }


def _same(x, y) -> None:
    assert type(x) is type(y), (type(x), type(y))
    if isinstance(x, STensor):
        assert x.format == y.format and x.mode_order == y.mode_order
        x, y = x.to_torch(False), y.to_torch(False)
    elif x.layout is not torch.strided:
        assert x.layout is y.layout
        x, y = x.to_dense(), y.to_dense()
    else:
        assert x.stride() == y.stride()
    torch.testing.assert_close(x, y, rtol=0, atol=0)


@pytest.mark.parametrize("route", sorted(_matmul_routes()))
def test_a_timed_call_returns_the_untimed_result(route: str) -> None:
    a, b = _matmul_routes()[route]
    plain = scorch.matmul(a, b)
    with scorch.timing() as t:
        timed = scorch.matmul(a, b)
    _same(timed, plain)
    _check_records(t.records)


def test_a_timed_call_is_served_by_the_plan() -> None:
    """The warm CSR x dense product a plan serves is the call a timing context times:
    the plan's counter moves, and the record names the plan's kernel."""

    a = _sparse("ds", 64, 64)
    X = _dense(64, 8, seed=5)
    for _ in range(3):
        scorch.matmul(a, X)
    (plan,) = plans_of(a).values()
    before = plan.served
    with scorch.timing() as t:
        scorch.matmul(a, X)
    assert plan.served == before + 1
    assert [(r.kind, r.name) for r in t.records] == [("prebuilt", "spmm_csr_float_v2")]


def test_a_timed_call_keeps_its_derivative() -> None:
    A = _sparse("ds")
    L = _dense(4, 9, seed=11)
    L1, L2 = L.clone().requires_grad_(True), L.clone().requires_grad_(True)
    with scorch.timing() as t:
        y1 = scorch.matmul(L1, A)
    y2 = scorch.matmul(L2, A)
    g = _dense(4, 7, seed=17)
    (y1 * g).sum().backward()
    (y2 * g).sum().backward()
    torch.testing.assert_close(L1.grad, L2.grad, rtol=0, atol=0)
    _check_records(t.records)


# 3. The context.


def test_contexts_nest() -> None:
    first, _ = NOT_GENERATED["prebuilt csr x dense"]()
    second, _ = NOT_GENERATED["torch dense product"]()
    with scorch.timing() as outer:
        first()
        with scorch.timing() as inner:
            second()
        first()
    assert [r.name for r in inner.records] == ["torch.matmul"]
    assert [r.name for r in outer.records] == [
        "spmm_csr_float_v2",
        "torch.matmul",
        "spmm_csr_float_v2",
    ]


def test_a_context_sees_only_its_own_thread() -> None:
    call, _ = NOT_GENERATED["prebuilt csr x dense"]()
    other_records: List[scorch.KernelTime] = []
    started, release = threading.Event(), threading.Event()

    def other() -> None:
        call()  # no context on this thread: recorded nowhere
        with scorch.timing() as t:
            started.set()
            release.wait(30)
            call()
        other_records.extend(t.records)

    thread = threading.Thread(target=other)
    thread.start()
    started.wait(30)
    try:
        dense, _ = NOT_GENERATED["torch dense product"]()
        with scorch.timing() as mine:
            dense()
    finally:
        release.set()
        thread.join(30)
    assert [r.name for r in mine.records] == ["torch.matmul"]
    assert [r.name for r in other_records] == ["spmm_csr_float_v2"]


def test_a_block_that_raises_closes_its_context() -> None:
    call, _ = NOT_GENERATED["prebuilt csr x dense"]()
    t = scorch.timing()
    with pytest.raises(ZeroDivisionError):
        with t:
            call()
            1 / 0
    assert [r.name for r in t.records] == ["spmm_csr_float_v2"]
    assert scorch_ops.timing_open() == 0


def test_a_context_opens_again_and_not_twice_at_once() -> None:
    call, _ = NOT_GENERATED["prebuilt csr x dense"]()
    t = scorch.timing()
    for _ in range(2):
        with t:
            call()
        assert len(t.records) == 1
    with t:
        with pytest.raises(RuntimeError, match="already open") as refused:
            t.__enter__()
    assert defect_code(refused.value) == "timing_context_already_open"


def test_closing_with_no_context_open_is_refused() -> None:
    with pytest.raises(RuntimeError, match="no timing context is open"):
        scorch_ops.timing_exit(0)


# 4. The tiling selector's candidate runs.


def test_candidate_runs_are_recorded_apart_and_not_counted() -> None:
    """Kernels run while the selector compares candidates are candidate records; the run
    that makes the result is the call's own, and only it counts in ``seconds``."""

    call, _ = NOT_GENERATED["prebuilt csr x dense"]()
    with scorch.timing() as t:
        times, raised = tiling._time_candidates(
            [("v2", None, call), ("v2", None, call)]
        )
        call()
    assert not raised and len(times) == 2
    candidates = [r for r in t.records if r.candidate]
    assert candidates and all(r.name == "spmm_csr_float_v2" for r in candidates)
    assert t.kernels == [t.records[-1]] and not t.records[-1].candidate
    assert t.seconds == t.records[-1].seconds


def test_candidate_marking_costs_nothing_with_no_context() -> None:
    with kernel_timing.candidate_runs():
        assert scorch_ops.timing_set_candidate(False) is False


# 5. time_dict= is gone.


def _matmul_with(**kwargs):
    return scorch.matmul(_csr(), _dense(7, 5), **kwargs)


TIME_DICT_ENTRIES: Dict[str, Callable[[dict], object]] = {
    "matmul": lambda d: _matmul_with(time_dict=d),
    "einsum": lambda d: scorch.einsum("ij,jk->ik", _csr(), _dense(7, 5), time_dict=d),
    "spmv": lambda d: ops.spmv(_csr(), STensor.from_torch(_dense(7)), time_dict=d),
    "lower_and_exec_cin": lambda d: lower_and_exec_cin(
        direct_cin._program("ds", "dd", False),
        [direct_cin.N, direct_cin.M],
        *direct_cin._operands("ds")[:2],
        time_dict=d,
    ),
}


@pytest.mark.parametrize("entry", sorted(TIME_DICT_ENTRIES))
def test_time_dict_is_refused_by_every_entry(entry: str) -> None:
    with pytest.raises(KeywordArgumentError) as refused:
        TIME_DICT_ENTRIES[entry]({})
    assert defect_code(refused.value) == "unknown_keyword_argument"
