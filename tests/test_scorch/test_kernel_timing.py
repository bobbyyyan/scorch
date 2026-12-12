"""``scorch.timing()`` records each kernel a call runs, and changes nothing about the call.

Every route reports what it ran: the generated kernels of ``einsum``, ``matmul``, ``spmv``
and ``lower_and_exec_cin`` (kind ``generated``, with the library's path, cold and warm),
the prebuilt kernels of ``scorch_ops`` through their bindings and through plans (kind
``prebuilt``, by name), and the products Scorch hands to PyTorch (kind ``torch``).  A timed
call returns the same type and bits as the untimed one, is served by the same plan and
keeps its derivative.  Contexts nest, are per thread, and close when their block raises.
``time_dict=``, the keyword this replaces, is refused by every entry.

The same kernel entries put an event named ``scorch::<kernel>`` in ``torch.profiler``'s trace
while it records, with or without a timing context, and change nothing about the call.

PyTorch's own ``+``, ``-`` and COO ``to_dense()`` of sparse tensors, which Scorch serves from a
second extension module (``scorch_torch_sparse``), record and give events the same way, through
the timing state of ``scorch_ops``.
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
    return _csr(rows, columns, seed).to_torch(layout=torch.strided).to_sparse_csr()


def _sparse(
    tensor_format: str, rows: int = 9, columns: int = 7, seed: int = 3
) -> STensor:
    return STensor.from_torch(_csr(rows, columns, seed).to_torch(layout=torch.strided)).to_sparse(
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
    sample = _sparse("oo", 6, 5).to_torch(layout=torch.strided)
    expected = sample * (_dense(6, 4) @ _dense(5, 4, seed=5).T)
    torch.testing.assert_close(result.to_torch(layout=torch.strided), expected)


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
        x, y = x.to_torch(layout=torch.strided), y.to_torch(layout=torch.strided)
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


# 5. torch.profiler events.


def _profiled(call: Callable[[], object]):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        result = call()
    return result, [e.name for e in prof.events() if e.name.startswith("scorch::")]


@pytest.mark.parametrize("route", sorted(NOT_GENERATED))
def test_the_profiler_sees_the_kernel_a_timing_context_records(route: str) -> None:
    """Each prebuilt kernel a call runs is an event of the profiler's trace, under the
    name a timing context records it by; a product handed to PyTorch is PyTorch's own
    event (aten::matmul, aten::einsum) and no Scorch event."""

    call, (kind, name) = NOT_GENERATED[route]()
    _, events = _profiled(call)
    if kind == "torch":
        assert events == []
    else:
        assert f"scorch::{name}" in events, events


@pytest.mark.parametrize("route", sorted(GENERATED))
def test_the_profiler_names_a_generated_kernel_by_its_library(route: str) -> None:
    call = GENERATED[route]()
    call()  # built and loaded before the profiled call
    with scorch.timing() as t:
        call()
    (record,) = [r for r in t.records if r.kind == "generated"]
    assert record.path is not None
    stem = os.path.basename(record.path).split(".")[0]
    _, events = _profiled(call)
    assert f"scorch::{stem}::{record.name}" in events, events


@pytest.mark.parametrize("route", sorted(_matmul_routes()))
def test_a_profiled_call_returns_the_unprofiled_result(route: str) -> None:
    a, b = _matmul_routes()[route]
    plain = scorch.matmul(a, b)
    profiled, _ = _profiled(lambda: scorch.matmul(a, b))
    _same(profiled, plain)


def test_a_profiled_call_is_served_by_the_plan_and_timed_alike() -> None:
    a = _sparse("ds", 64, 64)
    X = _dense(64, 8, seed=5)
    for _ in range(3):
        scorch.matmul(a, X)
    (plan,) = plans_of(a).values()
    before = plan.served
    with scorch.timing() as t:
        _, events = _profiled(lambda: scorch.matmul(a, X))
    assert plan.served == before + 1
    assert events == ["scorch::spmm_csr_float_v2"]
    assert [(r.kind, r.name) for r in t.records] == [("prebuilt", "spmm_csr_float_v2")]


def test_a_kernel_that_raises_under_the_profiler_closes_its_event() -> None:
    """A refused call inside a profiled block raises its own error, and the profiler
    records the calls after it."""

    a, bad, good = _csr(), _dense(6, 5), _dense(7, 5)
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        with pytest.raises(Exception):
            scorch.matmul(a, bad)
        scorch.matmul(a, good)
    names = [e.name for e in prof.events() if e.name.startswith("scorch::")]
    assert "scorch::spmm_csr_float_v2" in names, names


def test_the_entries_ask_for_events_only_while_a_torch_profiler_records() -> None:
    """The native flag follows torch.autograd.profiler._is_profiler_enabled, which both
    profiler APIs set on start and clear on stop; PyTorch's own flag is unchanged."""

    from torch.profiler import ProfilerActivity, profile

    flag = torch.autograd.profiler
    assert flag._is_profiler_enabled is False
    assert scorch_ops.profiler_running() is False
    with profile(activities=[ProfilerActivity.CPU]):
        assert flag._is_profiler_enabled is True
        assert scorch_ops.profiler_running() is True
    assert (flag._is_profiler_enabled, scorch_ops.profiler_running()) == (False, False)
    with torch.autograd.profiler.profile():
        assert scorch_ops.profiler_running() is True
    assert (flag._is_profiler_enabled, scorch_ops.profiler_running()) == (False, False)


def test_following_the_profiler_again_wraps_nothing_twice() -> None:
    from scorch._core.kernel_timing import follow_torch_profiler

    wrapped = torch.autograd.profiler._set_is_profiler_enabled
    assert follow_torch_profiler(torch.autograd.profiler) is True
    assert torch.autograd.profiler._set_is_profiler_enabled is wrapped
    assert scorch_ops.profiler_running() is False


def test_a_torch_without_the_flag_leaves_every_entry_asking_pytorch() -> None:
    """If a PyTorch has no _set_is_profiler_enabled to follow, the flag stays set: every
    kernel entry asks PyTorch, and a profiler still gets Scorch's events."""

    from types import ModuleType

    from scorch._core.kernel_timing import follow_torch_profiler

    try:
        assert follow_torch_profiler(ModuleType("profiler_without_the_flag")) is False
        assert scorch_ops.profiler_running() is True
        a, X = _csr(), _dense(7, 5)
        _, events = _profiled(lambda: scorch.matmul(a, X))
        assert "scorch::spmm_csr_float_v2" in events, events
    finally:
        running = torch.autograd.profiler._is_profiler_enabled
        scorch_ops.profiler_running_set(bool(running))


def test_every_timed_native_entry_gives_the_profiler_an_event() -> None:
    """An entry that opens a bare scorch_timing::Scope is recorded by scorch.timing()
    and missing from the profiler's trace. Every entry opens a KernelScope, which
    holds both."""

    import pathlib
    import re

    csrc = pathlib.Path(scorch.__file__).parent / "csrc"
    sources = [p for p in sorted(csrc.iterdir()) if p.suffix in (".h", ".cpp")]
    assert any(p.name == "ops.cpp" for p in sources), sources
    bare = [
        f"{p.name}:{number}"
        for p in sources
        if p.name not in ("kernel_timing.h", "kernel_profiling.h")
        for number, line in enumerate(p.read_text().splitlines(), 1)
        if re.search(r"\bscorch_timing::Scope\s+\w+\s*\(", line)
    ]
    assert bare == []


def test_the_attention_kernels_and_their_gradients_are_profiler_events() -> None:
    crow = torch.tensor([0, 2, 3, 5])
    col = torch.tensor([0, 2, 1, 0, 2])
    g = torch.Generator().manual_seed(0)
    Q, K, V = (torch.randn(3, 2, 4, generator=g, requires_grad=True) for _ in range(3))
    values = torch.randn(5, generator=g, requires_grad=True)

    def forward_and_backward() -> None:
        out = scorch.sparse_attention(crow, col, Q, K, V)
        soft = scorch.sparse_softmax_csr(crow, values)
        (out.sum() + (soft * torch.arange(5.0)).sum()).backward()

    with scorch.timing() as t:
        _, events = _profiled(forward_and_backward)
    recorded = {r.name for r in t.records}
    for name in (
        "scorch_sparse_attention_csr_forward",
        "scorch_sparse_attention_csr_backward",
        "scorch_sparse_softmax_csr_float_backward",
    ):
        assert name in recorded, recorded
        assert f"scorch::{name}" in events, events


# 6. torch's own + and - of sparse tensors, and COO to_dense, served by Scorch
#    (scorch_torch_sparse, a second extension module, through scorch_ops.timing_api).


def _coo(seed: int) -> torch.Tensor:
    return _csr(seed=seed).to_torch().to_sparse()


def _coo_with_strided_values(seed: int) -> torch.Tensor:
    """A COO tensor whose values are not contiguous: torch's kernel concatenates such
    operands instead of merging them, so Scorch hands the sum to it."""

    a = _coo(seed)
    values = torch.stack([a._values(), a._values()], dim=1)[:, 0]
    assert not values.is_contiguous()
    return torch.sparse_coo_tensor(a._indices(), values, a.shape)


def _in_place(target: torch.Tensor, other: torch.Tensor, negate: bool = False):
    """``target += other`` (``-=``) on a copy made before the call, which returns it."""

    copy = target.clone()
    return lambda: copy.sub_(other) if negate else copy.add_(other)


# Each case: the call, built from operands made before it, and the records it makes.
TORCH_SPARSE_CALLS: Dict[str, Callable[[], tuple]] = {
    "coo + coo": lambda: (
        lambda a=_coo(3), b=_coo(4): a + b,
        [("prebuilt", "coo_sum")],
    ),
    "coo - coo": lambda: (
        lambda a=_coo(3), b=_coo(4): a - b,
        [("prebuilt", "coo_sum")],
    ),
    "coo += coo": lambda: (_in_place(_coo(3), _coo(4)), [("prebuilt", "coo_sum")]),
    "csr + csr": lambda: (
        lambda a=_torch_csr(9, 7, 3), b=_torch_csr(9, 7, 4): a + b,
        [("prebuilt", "compressed_sum")],
    ),
    "csc -= csc": lambda: (
        _in_place(_coo(3).to_sparse_csc(), _coo(4).to_sparse_csc(), negate=True),
        [("prebuilt", "compressed_sum")],
    ),
    "strided + coo": lambda: (
        lambda a=_dense(9, 7), b=_coo(4): a + b,
        [("prebuilt", "dense_sparse_sum")],
    ),
    "coo + strided": lambda: (
        lambda a=_coo(3), b=_dense(9, 7): a + b,
        [("prebuilt", "dense_sparse_sum")],
    ),
    "strided += coo": lambda: (
        _in_place(_dense(9, 7), _coo(4)),
        [("prebuilt", "accumulate")],
    ),
    "coo to_dense": lambda: (
        lambda a=_coo(3): a.to_dense(),
        [("prebuilt", "coo_to_dense")],
    ),
    "csr + itself": lambda: (
        lambda a=_torch_csr(9, 7, 3): a + a,
        [("torch", "at::native::add_sparse_csr")],
    ),
    "coo + coo, values not contiguous": lambda: (
        lambda a=_coo_with_strided_values(3), b=_coo(4): a + b,
        [("torch", "at::native::add_sparse")],
    ),
}


@pytest.mark.parametrize("case", sorted(TORCH_SPARSE_CALLS))
def test_torch_sparse_sums_record_the_kernel_that_ran(case: str) -> None:
    """Scorch's kernel by its name (``prebuilt``), or the torch kernel Scorch handed the
    call to (``torch``): one record a call."""

    call, expected = TORCH_SPARSE_CALLS[case]()
    t = _timed(call)
    _check_records(t.records)
    assert [(r.kind, r.name) for r in t.records] == expected


@pytest.mark.parametrize("case", sorted(TORCH_SPARSE_CALLS))
def test_torch_sparse_sums_are_profiler_events(case: str) -> None:
    """Scorch's kernels are ``scorch::<kernel>`` events; a call handed to torch's own
    kernel is torch's event alone."""

    call, expected = TORCH_SPARSE_CALLS[case]()
    _, events = _profiled(call)
    assert events == [
        f"scorch::{name}" for kind, name in expected if kind == "prebuilt"
    ]


@pytest.mark.parametrize("case", sorted(TORCH_SPARSE_CALLS))
def test_a_timed_torch_sparse_sum_returns_the_untimed_result(case: str) -> None:
    plain = TORCH_SPARSE_CALLS[case]()[0]()
    call = TORCH_SPARSE_CALLS[case]()[0]
    with scorch.timing():
        timed = call()
    _same(timed, plain)


def test_a_sum_torch_refuses_records_what_scorch_ran_for_it() -> None:
    """A sparse tensor plus a number: torch's kernel refuses it, so it is not recorded,
    and Scorch's element-wise sum computes it, recording its own kernels."""

    a = _coo(3)
    t = _timed(lambda: a + 1.5)
    _check_records(t.records)
    assert all(r.kind != "torch" for r in t.records), t.records


def test_a_refused_call_through_torchs_kernel_leaves_the_thread_recording() -> None:
    """torch's COO to_dense of complex32 values adds them into zeros, which reaches
    Scorch's add_ and torch's kernel below it, and raises: neither records, and the next
    call on the thread records as before."""

    a = _coo(3)
    half_complex = torch.sparse_coo_tensor(
        a._indices(), a._values().to(torch.complex32), a.shape
    )
    with scorch.timing() as t:
        with pytest.raises(Exception):
            half_complex.to_dense()
        a.to_dense()
    assert [(r.kind, r.name) for r in t.records] == [("prebuilt", "coo_to_dense")]


def test_a_context_sees_only_its_own_threads_torch_sparse_sums() -> None:
    """The records go to the thread state of scorch_ops, by the thread that runs the
    kernel."""

    a, b = _coo(3), _coo(4)
    ready, done = threading.Event(), threading.Event()
    seen: List[list] = []

    def other_thread() -> None:
        with scorch.timing() as mine:
            ready.set()
            done.wait()
            a + b
        seen.append([(r.kind, r.name) for r in mine.records])

    worker = threading.Thread(target=other_thread)
    worker.start()
    ready.wait()
    with scorch.timing() as t:
        a - b
    done.set()
    worker.join()
    assert [(r.kind, r.name) for r in t.records] == [("prebuilt", "coo_sum")]
    assert seen == [[("prebuilt", "coo_sum")]]


def test_install_refuses_a_timing_api_of_other_sources(monkeypatch) -> None:
    """scorch_torch_sparse reads scorch_ops's timing state through the capsule's
    pointers, so it takes only a capsule of the version and Scope layout it was compiled
    with; a refusal leaves Scorch's kernels installed."""

    import ctypes
    from types import SimpleNamespace

    from scorch._core import _native, torch_operators
    from scorch.exceptions import ScorchImportError

    module = _native.load_torch_sparse()
    assert torch_operators.installed()
    name = b"scorch_ops.timing_api"
    zeros = (ctypes.c_uint64 * 8)()  # version 0
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    for refused in (None, object(), new_capsule(ctypes.addressof(zeros), name, None)):
        with pytest.raises(ValueError, match="timing_api"):
            module.install(torch_operators._route, refused)
    monkeypatch.setattr(torch_operators, "_compiled", SimpleNamespace())
    with pytest.raises(ScorchImportError) as raised:
        torch_operators.install()
    assert defect_code(raised.value) == "native_timing_api_mismatch"
    assert torch_operators.installed()
    t = _timed(lambda: _coo(3) + _coo(4))
    assert [(r.kind, r.name) for r in t.records][-1] == ("prebuilt", "coo_sum")


# 7. time_dict= is gone.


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
