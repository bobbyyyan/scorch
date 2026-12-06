from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import tune_scheduler


def test_normalize_templates_all_alias():
    templates = tune_scheduler._normalize_templates(["all"])
    assert templates == tune_scheduler.SUPPORTED_TEMPLATES


def test_normalize_templates_accepts_commas_and_deduplicates():
    templates = tune_scheduler._normalize_templates(["spmm,spgemm", "spmm"])
    assert templates == ("spmm", "spgemm")


def test_normalize_templates_rejects_unknown_template():
    with pytest.raises(ValueError, match="Unknown templates"):
        tune_scheduler._normalize_templates(["spmm", "unknown_template"])


def test_generate_workload_specs_spmm_spgemm():
    specs = tune_scheduler._generate_workload_specs(
        count=16,
        min_n=16,
        max_n=24,
        seed=7,
        templates=("spmm", "spgemm"),
    )

    templates_seen = {spec.template for spec in specs}
    assert templates_seen == {"spmm", "spgemm"}

    for spec in specs:
        inputs = {inp.name: inp for inp in spec.inputs}
        assert set(inputs) == {"A", "B"}
        if spec.template == "spmm":
            assert inputs["B"].fmt == "dd"
        else:
            assert inputs["B"].fmt in {"ds", "oo"}


def test_required_workload_specs_include_canonical_spmm_spgemm():
    specs = tune_scheduler._required_workload_specs(
        min_n=64,
        max_n=192,
        seed=0,
        templates=("spmm", "spgemm"),
    )

    names = {spec.name for spec in specs}
    assert "required_spmm_csr_dense_n128_0" in names
    assert "required_spmm_csr_dense_n128_1" in names
    assert "required_spgemm_csr_csr_n128_0" in names
    assert "required_spgemm_coord_csr_n128_1" in names


# --- The candidates run through the production path (tools/tune_scheduler.py) -------
#
# The tuner used to build the non-matmul templates' kernels with load_inline, which
# binds evaluate's C++ signature; generated kernels export a C ABI instead, so every
# such candidate failed, the failure was taken for an infinite runtime, and the three
# templates dropped out of the tuning without a report. These tests pin the repaired
# harness: every template's candidates build, run and match float64, each loop order
# times its own kernel, the cost model is scored on production's statement, every
# requested template keeps a workload, and every failure is either the candidate's own
# C++ refused by the compiler, recorded with its cause, or stops the run.

import collections
import dataclasses
import functools
import json
import multiprocessing
import os
import random
import signal
import threading

import torch

import scorch
from scorch._core import ops as scorch_ops
from scorch._core import utils
from scorch._core.compiler.compile_options import CompileOptions
from scorch._core.compiler.cin import (
    ForAll,
    IndexVar,
    Operation,
    TensorAssign,
    TensorVar,
    Where,
    Workspace,
)
from scorch._core.compiler.cin_lowerer import CINLowerer
from scorch._core.compiler.codegen import GeneratedSource, LLIRLowerer
from scorch._core.compiler.scheduler import Scheduler
from scorch.exceptions import KernelBuildError, ScorchRuntimeError


def _spec(
    template: str, n: int = 24, mode_order=(0, 1), output_mode_order=(0, 1)
) -> "tune_scheduler.WorkloadSpec":
    """A workload of ``template`` with CSR sparse operands."""

    spec_inputs = {
        "spmm": (("A", 2, "ds", 0.8), ("B", 2, "dd", 0.0)),
        "spgemm": (("A", 2, "ds", 0.8), ("B", 2, "ds", 0.8)),
        "spmm_transposed_rhs": (("A", 2, "ds", 0.8), ("B", 2, "dd", 0.0)),
        "broadcast_rhs_vec": (("A", 2, "ds", 0.8), ("b", 1, "d", 0.0)),
        "broadcast_lhs_vec": (("a", 1, "d", 0.0), ("B", 2, "ds", 0.8)),
    }[template]
    return tune_scheduler.WorkloadSpec(
        name=f"test_{template}_n{n}_mo{''.join(map(str, mode_order))}",
        template=template,
        n=n,
        fmt_out="dd",
        output_mode_order=tuple(output_mode_order),
        inputs=tuple(
            tune_scheduler.InputTensorSpec(
                name, rank, fmt, zero_frac, tuple(mode_order) if rank == 2 else (0,)
            )
            for name, rank, fmt, zero_frac in spec_inputs
        ),
    )


@pytest.fixture
def as_tuning_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """This test process stands in for a tuning worker: it calls the functions a worker
    runs (``_measure_candidate``, the selector hooks) directly, to replace their parts.
    """

    monkeypatch.setattr(tune_scheduler, "_IN_TUNING_WORKER", True)


@pytest.mark.parametrize("template", tune_scheduler.SUPPORTED_TEMPLATES)
def test_every_template_measures_correct_results_with_finite_runtimes(
    template: str, monkeypatch: pytest.MonkeyPatch, as_tuning_worker
) -> None:
    checks = collections.Counter()
    real_require_close = tune_scheduler._require_close

    def counting(result, reference, terms, what):
        checks[what] += 1
        real_require_close(result, reference, terms, what)

    monkeypatch.setattr(tune_scheduler, "_require_close", counting)
    table, failures = tune_scheduler._build_runtime_table_for_workload(
        spec=_spec(template),
        benchmark_repeats=2,
        benchmark_warmup=1,
        seed=11,
        worker=tune_scheduler._InThisWorker(),
    )
    assert table is not None, failures
    finite = {
        perm: runtime
        for perm, runtime in table.candidate_runtimes.items()
        if runtime != float("inf")
    }
    assert finite, failures
    assert all(0.0 < runtime < float("inf") for runtime in finite.values())
    # Each loop order either has a runtime or a recorded refused build.
    assert set(finite) | set(failures) == set(tune_scheduler.LOOP_PERMUTATIONS)
    assert not set(finite) & set(failures)
    assert {failure.code for failure in failures.values()} <= (
        tune_scheduler.CANDIDATE_FAILURE_CODES
    )
    # Every call's result of every measured candidate (one warmup call, two timed)
    # was checked against float64.
    candidate_checks = {what: n for what, n in checks.items() if "loop order" in what}
    assert len(candidate_checks) == len(finite), checks
    assert set(candidate_checks.values()) == {3}, checks
    assert set(table.kernels) == set(finite)


def test_a_result_off_the_float64_reference_stops_the_run(as_tuning_worker) -> None:
    spec = _spec("broadcast_rhs_vec")
    dense = tune_scheduler._instantiate_dense_inputs(spec, seed=3)
    inputs = tune_scheduler._instantiate_inputs_for_spec(spec, seed=3)
    reference = tune_scheduler._reference_result(spec, dense)
    for perm in tune_scheduler.LOOP_PERMUTATIONS:
        runtime, failure, kernel = tune_scheduler._measure_candidate(
            spec, inputs, reference, perm, repeats=1, warmup=0
        )
        if failure is None:
            break
    assert failure is None and 0.0 < runtime < float("inf") and kernel is not None

    # The control: one entry of the reference moved by one part in 10^4 of its sum of
    # absolute products, about 60 times what float32 rounding allows there.
    assert float(reference.magnitude[3, 5]) > 0.0
    wrong = dataclasses.replace(reference, value=reference.value.clone())
    wrong.value[3, 5] += 1e-4 * reference.magnitude[3, 5]
    with pytest.raises(tune_scheduler.TuningError, match="float64 reference"):
        tune_scheduler._measure_candidate(
            spec, inputs, wrong, perm, repeats=1, warmup=0
        )


def test_the_rounding_bound_is_relative_to_the_sum_of_absolute_products() -> None:
    """Signed inputs: 1 + 2^-25 - 1 is 2^-25 exactly, and float32 summed left
    to right gives 0, an error far above gamma times the value but within gamma times
    the sum of absolute products. Twice the bound is refused."""

    a = torch.tensor([[1.0, 2.0**-25, -1.0]], dtype=torch.float32)
    x = torch.ones(3, dtype=torch.float32)
    a64, x64 = a.double(), x.double()
    reference = tune_scheduler.Reference(a64 @ x64, a64.abs() @ x64.abs())
    assert float(reference.value[0]) == 2.0**-25
    left_to_right = (a[0, 0] + a[0, 1]) + a[0, 2]
    assert float(left_to_right) == 0.0
    tune_scheduler._require_close(left_to_right.reshape(1), reference, 4, "sum")
    scale = (
        tune_scheduler._gamma(4, tune_scheduler.FLOAT32_UNIT_ROUNDOFF)
        + tune_scheduler._gamma(4, tune_scheduler.FLOAT64_UNIT_ROUNDOFF)
    ) / (1.0 - tune_scheduler._gamma(4, tune_scheduler.FLOAT64_UNIT_ROUNDOFF))
    off = reference.value + 2.0 * scale * reference.magnitude
    with pytest.raises(tune_scheduler.TuningError, match="float64 reference"):
        tune_scheduler._require_close(off.float(), reference, 4, "sum")


def test_the_inputs_are_signed() -> None:
    spec = _spec("spmm", n=24)
    dense = tune_scheduler._instantiate_dense_inputs(spec, seed=3)
    assert all(bool((tensor < 0).any()) for tensor in dense)
    assert all(bool((tensor.abs() < 1).all()) for tensor in dense)


# --- Each loop order times its own kernel ------------------------------------------


@pytest.mark.parametrize(
    "template, mode_order",
    (("spmm", (0, 1)), ("spmm", (1, 0)), ("spgemm", (0, 1))),
    ids=("csr_times_dense", "csr_times_dense_mode_order_10", "csr_times_csr"),
)
def test_each_loop_order_times_its_own_kernel_cold_warm_and_reversed(
    template: str, mode_order, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The six loop orders of a matrix product run six kernels (or orders that build
    one kernel are recorded as equivalent), each scheduled in its own order; the same
    six on a cold cache, a warm one, and measured in reverse order."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    spec = _spec(template, n=12, mode_order=mode_order, output_mode_order=mode_order)
    runs = {}
    # One worker: the warm run reuses the process the cold one built its kernels in.
    with tune_scheduler.TuningWorker() as worker:
        for run, orders in (
            ("cold", tune_scheduler.LOOP_PERMUTATIONS),
            ("warm", tune_scheduler.LOOP_PERMUTATIONS),
            ("reversed", tuple(reversed(tune_scheduler.LOOP_PERMUTATIONS))),
        ):
            table, failures = tune_scheduler._build_runtime_table_for_workload(
                spec, 1, 0, seed=5, loop_orders=orders, worker=worker
            )
            assert table is not None and not failures, failures
            runs[run] = {perm: kernel.path for perm, kernel in table.kernels.items()}
            for perm, kernel in table.kernels.items():
                assert kernel.lowered_order == perm
                assert kernel.sha256 == tune_scheduler._library_sha256(kernel.path)
            kernels_of = collections.defaultdict(set)
            for perm, path in runs[run].items():
                kernels_of[path].add(perm)
            shared = [perms for perms in kernels_of.values() if len(perms) > 1]
            assert sorted(map(sorted, shared)) == sorted(
                sorted(group) for group in table.equivalent_perms
            )
            assert len(kernels_of) + sum(len(p) - 1 for p in shared) == 6
    assert runs["cold"] == runs["warm"] == runs["reversed"]
    # These products build six different kernels.
    assert len(set(runs["cold"].values())) == 6


def test_a_first_call_that_does_not_schedule_stops_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control for the check above: with the einsum dispatch cache left full (as an
    earlier version of the tuner left it), the second loop order's first call reuses the first
    order's kernel without scheduling, and the measurement stops."""

    class KeepingCache(dict):
        def clear(self) -> None:  # the tuner empties it; this one keeps its entries
            pass

    monkeypatch.setattr(scorch_ops, "_einsum_dispatch_cache", KeepingCache())
    monkeypatch.setattr(tune_scheduler, "_IN_TUNING_WORKER", True)
    spec = _spec("spmm", n=12)
    with pytest.raises(tune_scheduler.TuningError, match="did not select a loop order"):
        tune_scheduler._build_runtime_table_for_workload(
            spec, 1, 0, seed=5, worker=tune_scheduler._InThisWorker()
        )


def _kernel_identity(path: str) -> tuple:
    """A generated kernel library's path below the kernel cache directory, which the
    build derives from the kernel's source and build options alone: one kernel has one
    identity whichever cache directory holds it. Kernels run in two processes are
    compared by it, not by path. A process keeps every library it has loaded, keyed by
    that content, with the path it was loaded from, so a kernel an earlier test in this
    process loaded under that test's ``TORCH_EXTENSIONS_DIR`` keeps that test's path,
    while a tuning worker builds and loads it under the current one."""

    return Path(path).parts[-3:]


def _ordinary_matmul(spec, inputs) -> str:
    """The kernel library production's own call runs, nothing forced."""

    with scorch.timing() as kernels:
        scorch.matmul(
            *inputs,
            format=spec.fmt_out,
            output_mode_order=list(spec.output_mode_order),
            use_cache=False,
        )
    (record,) = kernels.records
    return str(record.path)


def test_tuning_leaves_ordinary_calls_and_the_scheduler_as_they_were(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ordinary call of a 12x12 CSR-by-dense product runs the kernel of the order
    production chooses before the tuner measures the six orders, forward or reversed,
    and after: the forced calls leave no entry in the einsum dispatch cache, and the
    selector is the class's own static method again."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    spec = _spec("spmm", n=12)
    inputs = tune_scheduler._instantiate_inputs_for_spec(spec, seed=5)
    descriptor = Scheduler.__dict__["select_loop_order"]
    before = _ordinary_matmul(spec, inputs)
    statement = tune_scheduler._build_workload_cin(
        spec, tune_scheduler.LOOP_VARS, with_shapes=True
    )
    for orders in (
        tune_scheduler.LOOP_PERMUTATIONS,
        tuple(reversed(tune_scheduler.LOOP_PERMUTATIONS)),
    ):
        table, failures = tune_scheduler._build_runtime_table_for_workload(
            spec, 1, 0, seed=5, loop_orders=orders
        )
        assert table is not None and not failures, failures
        # The last order measured ran another kernel than the ordinary call's.
        assert _kernel_identity(table.kernels[orders[-1]].path) != _kernel_identity(
            before
        ) or orders[-1] == (table.production_perm)
        assert _ordinary_matmul(spec, inputs) == before
        assert Scheduler.__dict__["select_loop_order"] is descriptor
        assert [v.name for v in Scheduler().select_loop_order(statement)] == list(
            table.production_perm
        )
    scorch_ops._einsum_dispatch_cache.clear()
    assert _ordinary_matmul(spec, inputs) == before


# --- The caller's process is never changed ---------------------------------------
#
# The setup functions below run in a tuning worker process (TuningWorker's ``setup``),
# which imports this module to find them.

# The production order of the 12x12 CSR-by-dense product, and another order to pause in.
_PAUSE_ORDERS = (("i", "j", "k"), ("k", "j", "i"))


def _pause_once(order, paused, resume) -> None:
    """In a worker: hold the first call of ``order``'s first candidate measurement, once,
    after its loop order is forced, until ``resume`` is set."""

    def hook(spec, loop_order, first_call):
        if loop_order == tuple(order) and first_call and not paused.is_set():
            paused.set()
            resume.wait(300)

    tune_scheduler._candidate_call_hook = hook


def _signal_before_call(order, number) -> None:
    """In a worker: the worker sends itself signal ``number`` at ``order``'s first call,
    after its loop order is forced and before the call through the production path."""

    def hook(spec, loop_order, first_call):
        if loop_order == tuple(order):
            os.kill(os.getpid(), number)

    tune_scheduler._candidate_call_hook = hook


def _fault_in_kernel(order) -> None:
    """In a worker: the kernel of ``order``'s first call is given, as its last operand's
    values, memory the process has no access to, so that the kernel's first read of them
    faults (SIGSEGV or SIGBUS), as a kernel that reads outside its arrays does."""

    import mmap
    import warnings

    import scorch_ops as native

    evaluate = native.GeneratedKernel.evaluate
    armed = [False]

    def hook(spec, loop_order, first_call):
        armed[0] = loop_order == tuple(order) and first_call

    def faulting_evaluate(kernel, *args):
        if armed[0]:
            values = args[-1]
            size = max(values.numel() * values.element_size(), mmap.PAGESIZE)
            no_access = mmap.mmap(-1, size, prot=0)
            with warnings.catch_warnings():
                # torch warns that the buffer is not writable; nothing writes it.
                warnings.simplefilter("ignore")
                unreadable = torch.frombuffer(
                    no_access, dtype=values.dtype, count=values.numel()
                )
            args = (*args[:-1], unreadable)
        return evaluate(kernel, *args)

    native.GeneratedKernel.evaluate = faulting_evaluate
    tune_scheduler._candidate_call_hook = hook


def _scheduler_functions() -> dict:
    return {
        name: Scheduler.__dict__[name]
        for name in ("select_loop_order", *tune_scheduler._SCHEDULING_FUNCTIONS)
    }


def test_the_tuner_changes_the_scheduler_and_the_cache_only_in_a_worker() -> None:
    """Forcing the selector, watching the scheduler and emptying the dispatch cache are
    refused in a process that is not a tuning worker, and change nothing there."""

    before = _scheduler_functions()
    for hook in (
        lambda: tune_scheduler._force_select_loop_order(("i", "j", "k")),
        tune_scheduler._observe_select_loop_order,
        tune_scheduler._observe_scheduled_nests,
        tune_scheduler._isolated_dispatch_cache,
    ):
        with pytest.raises(tune_scheduler.TuningError, match="tuning worker"):
            with hook():
                pass
    with pytest.raises(tune_scheduler.TuningError, match="tuning worker"):
        tune_scheduler._InThisWorker()
    assert _scheduler_functions() == before


def test_an_ordinary_call_while_a_candidate_is_held_runs_its_usual_kernel(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a candidate's forced call is held in the worker, an ordinary call of the
    same product in this process runs the kernel of production's order, the selector is
    the class's own, and the candidate records the loop nests an unheld measurement of
    it records: the ordinary call is not among its observations. The dispatch entry the
    ordinary call made is kept after the run."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    spec = _spec("spmm", n=12)
    inputs = tune_scheduler._instantiate_inputs_for_spec(spec, seed=5)
    before = _scheduler_functions()
    usual = _ordinary_matmul(spec, inputs)
    context = multiprocessing.get_context("spawn")
    paused, resume = context.Event(), context.Event()
    tables = []
    with tune_scheduler.TuningWorker(
        functools.partial(_pause_once, _PAUSE_ORDERS[1], paused, resume)
    ) as worker:
        thread = threading.Thread(
            target=lambda: tables.append(
                tune_scheduler._build_runtime_table_for_workload(
                    spec, 1, 0, seed=5, loop_orders=_PAUSE_ORDERS, worker=worker
                )
            )
        )
        thread.start()
        assert paused.wait(300)
        scorch_ops._einsum_dispatch_cache.clear()
        assert _ordinary_matmul(spec, inputs) == usual
        assert _scheduler_functions() == before
        entries = dict(scorch_ops._einsum_dispatch_cache)
        assert entries
        resume.set()
        thread.join(300)
        assert not thread.is_alive() and len(tables) == 1
        held, failures = tables[0]
        assert held is not None and not failures, failures
        # The same candidate again in the same worker, not held this time.
        unheld, failures = tune_scheduler._build_runtime_table_for_workload(
            spec, 1, 0, seed=5, loop_orders=_PAUSE_ORDERS, worker=worker
        )
        assert unheld is not None and not failures, failures
    order = _PAUSE_ORDERS[1]
    assert held.kernels[order].lowered_nests == unheld.kernels[order].lowered_nests
    assert _kernel_identity(held.kernels[order].path) != _kernel_identity(usual)
    assert dict(scorch_ops._einsum_dispatch_cache) == entries
    assert _ordinary_matmul(spec, inputs) == usual


def test_two_overlapping_runs_leave_the_caller_s_scheduler_and_cache_as_they_were(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs A and B overlap: A starts and is held, B starts and is held, A finishes,
    then B. Throughout and after, this process's scheduler functions are the class's
    own, an ordinary call runs production's kernel, and the dispatch entries this
    process made during the runs are kept."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    spec = _spec("spmm", n=12)
    inputs = tune_scheduler._instantiate_inputs_for_spec(spec, seed=5)
    before = _scheduler_functions()
    usual = _ordinary_matmul(spec, inputs)
    context = multiprocessing.get_context("spawn")
    events = {run: (context.Event(), context.Event()) for run in "AB"}
    outcomes: dict = {}

    def run(name: str) -> None:
        paused, resume = events[name]
        setup = functools.partial(_pause_once, _PAUSE_ORDERS[1], paused, resume)
        try:
            with tune_scheduler.TuningWorker(setup) as worker:
                outcomes[name] = tune_scheduler._build_runtime_table_for_workload(
                    spec, 1, 0, seed=5, loop_orders=_PAUSE_ORDERS, worker=worker
                )
        except BaseException as error:  # reported by the assertions below
            outcomes[name] = error

    threads = {name: threading.Thread(target=run, args=(name,)) for name in "AB"}
    threads["A"].start()
    assert events["A"][0].wait(300)
    threads["B"].start()
    assert events["B"][0].wait(300)
    assert _scheduler_functions() == before
    scorch_ops._einsum_dispatch_cache.clear()
    assert _ordinary_matmul(spec, inputs) == usual
    entries = dict(scorch_ops._einsum_dispatch_cache)
    assert entries
    events["A"][1].set()
    threads["A"].join(300)
    assert not threads["A"].is_alive()
    assert _scheduler_functions() == before
    assert _ordinary_matmul(spec, inputs) == usual
    events["B"][1].set()
    threads["B"].join(300)
    assert not threads["B"].is_alive()
    assert _scheduler_functions() == before
    for name, outcome in outcomes.items():
        assert not isinstance(outcome, BaseException), (name, outcome)
        table, failures = outcome
        assert table is not None and not failures, (name, failures)
    assert dict(scorch_ops._einsum_dispatch_cache) == entries
    assert _ordinary_matmul(spec, inputs) == usual


def test_a_candidate_that_crashes_the_worker_is_recorded_and_the_run_goes_on(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A candidate whose kernel faults in its call keeps no runtime and records
    ``candidate_crashed`` with the signal and the call; a new worker builds the control
    kernel and measures the next candidates."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    spec = _spec("spmm", n=12)
    orders = (("i", "j", "k"), ("k", "j", "i"), ("j", "i", "k"))
    with tune_scheduler.TuningWorker(
        functools.partial(_fault_in_kernel, ("k", "j", "i"))
    ) as worker:
        table, failures = tune_scheduler._build_runtime_table_for_workload(
            spec, 1, 0, seed=5, loop_orders=orders, worker=worker
        )
    assert table is not None
    assert set(failures) == {("k", "j", "i")}
    failure = failures[("k", "j", "i")]
    assert failure.code == tune_scheduler.CANDIDATE_CRASHED
    assert "SIGSEGV" in failure.detail or "SIGBUS" in failure.detail, failure
    assert "in the candidate's call 1 of 1" in failure.detail, failure
    assert table.candidate_runtimes[("k", "j", "i")] == float("inf")
    assert set(table.kernels) == {("i", "j", "k"), ("j", "i", "k")}


def test_a_fault_in_the_kernel_of_production_s_order_stops_the_run(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Production's own call ran the kernel of the order it chose; when that order's
    measured call then faults, the order production chooses has no runtime, and the run
    stops with the crash rather than with a missing kernel."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    spec = _spec("spmm", n=12)
    with tune_scheduler.TuningWorker(
        functools.partial(_fault_in_kernel, _PAUSE_ORDERS[0])
    ) as worker:
        with pytest.raises(tune_scheduler.TuningError) as info:
            tune_scheduler._build_runtime_table_for_workload(
                spec, 1, 0, seed=5, loop_orders=_PAUSE_ORDERS, worker=worker
            )
    message = str(info.value)
    assert f"the order it chose, {_PAUSE_ORDERS[0]}" in message, message
    assert tune_scheduler.CANDIDATE_CRASHED in message, message
    assert "SIGSEGV" in message or "SIGBUS" in message, message


def _held_and_terminated(spec, order, orders):
    """Measure ``orders`` of ``spec`` in a worker held before ``order``'s first call
    through the production path; while it is held, send the worker SIGTERM from this
    process. What the measurement returned or raised."""

    context = multiprocessing.get_context("spawn")
    paused, resume = context.Event(), context.Event()
    outcome: list = []
    with tune_scheduler.TuningWorker(
        functools.partial(_pause_once, order, paused, resume)
    ) as worker:

        def measure() -> None:
            try:
                outcome.append(
                    tune_scheduler._build_runtime_table_for_workload(
                        spec, 1, 0, seed=5, loop_orders=orders, worker=worker
                    )
                )
            except BaseException as error:  # reported by the caller's assertions
                outcome.append(error)

        thread = threading.Thread(target=measure)
        thread.start()
        assert paused.wait(300)
        os.kill(worker._process.pid, signal.SIGTERM)
        thread.join(300)
        assert not thread.is_alive()
    assert len(outcome) == 1
    return outcome[0]


@pytest.mark.parametrize("order", _PAUSE_ORDERS, ids=("production_order", "other"))
def test_a_worker_terminated_from_outside_stops_the_run(
    order, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIGTERM sent to the worker before an order's first call says nothing about the
    order: the run stops with the order, the phase and the signal, and no crash is
    recorded, for the order production chooses as for another."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    outcome = _held_and_terminated(_spec("spmm", n=12), order, _PAUSE_ORDERS)
    assert isinstance(outcome, tune_scheduler.TuningError), outcome
    assert getattr(outcome, "signal_number", None) == signal.SIGTERM, outcome
    assert (
        getattr(outcome, "phase", None)
        == getattr(tune_scheduler, "_WorkerPhase").BEFORE_CANDIDATE_CALL
    )
    assert not outcome.candidate_fault
    message = str(outcome)
    assert f"loop order {order}" in message and "SIGTERM" in message, message
    assert "before the candidate's call 1 of 1" in message, message
    assert "measurement is incomplete" in message, message


@pytest.mark.parametrize("order", _PAUSE_ORDERS, ids=("production_order", "other"))
def test_a_fault_signal_outside_a_candidate_s_call_stops_the_run(
    order, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIGSEGV raised in the worker after the order is forced and before its call
    through the production path is not in the candidate's code: the run stops, for the
    order production chooses as for another."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    spec = _spec("spmm", n=12)
    with tune_scheduler.TuningWorker(
        functools.partial(_signal_before_call, order, signal.SIGSEGV)
    ) as worker:
        with pytest.raises(tune_scheduler.TuningError) as info:
            tune_scheduler._build_runtime_table_for_workload(
                spec, 1, 0, seed=5, loop_orders=_PAUSE_ORDERS, worker=worker
            )
    error = info.value
    assert getattr(error, "signal_number", None) == signal.SIGSEGV, error
    assert not error.candidate_fault
    message = str(error)
    assert f"loop order {order}" in message, message
    assert "before the candidate's call 1 of 1" in message, message
    assert "measurement is incomplete" in message, message


def test_a_worker_killed_between_requests_stops_the_next_request() -> None:
    with tune_scheduler.TuningWorker() as worker:
        worker.thread_setting()
        process = worker._process
        os.kill(process.pid, signal.SIGKILL)
        process.join(60)
        with pytest.raises(tune_scheduler.TuningError) as info:
            worker.thread_setting()
    error = info.value
    assert getattr(error, "signal_number", None) == signal.SIGKILL, error
    assert "SIGKILL; it was waiting for a request" in str(error), error
    assert "measurement is incomplete" in str(error), error


# How a worker ended (its exit status as multiprocessing reports it: minus the signal's
# number for a signal, None for a worker that closed its pipe and did not exit), the phase
# it was in, and whether that is the candidate's crash.
_ENDINGS = (
    *(
        (-fault, "CANDIDATE_CALL", True)
        for fault in (
            signal.SIGSEGV,
            signal.SIGBUS,
            signal.SIGILL,
            signal.SIGTRAP,
            signal.SIGFPE,
            signal.SIGABRT,
        )
    ),
    *(
        (-signal.SIGSEGV, phase, False)
        for phase in (
            "STARTING",
            "WAITING",
            "SERVING",
            "BEFORE_CANDIDATE_CALL",
            "AFTER_CANDIDATE_CALL",
        )
    ),
    (-signal.SIGTERM, "CANDIDATE_CALL", False),
    (-signal.SIGKILL, "CANDIDATE_CALL", False),
    (-signal.SIGINT, "CANDIDATE_CALL", False),
    (0, "CANDIDATE_CALL", False),
    (1, "CANDIDATE_CALL", False),
    (None, "CANDIDATE_CALL", False),
)


@pytest.mark.parametrize(
    "exit_code, phase, fault",
    _ENDINGS,
    ids=[
        f"{signal.Signals(-code).name if code is not None and code < 0 else code}"
        f"-{phase}"
        for code, phase, _ in _ENDINGS
    ],
)
def test_only_a_fault_signal_in_a_candidate_s_call_is_its_crash(
    exit_code, phase, fault
) -> None:
    ended = tune_scheduler._WorkerEnded(
        "w loop order ('k', 'j', 'i')",
        exit_code,
        tune_scheduler._WorkerPhase[phase],
        2,
        3,
    )
    assert ended.candidate_fault is fault
    assert ("measurement is incomplete" in str(ended)) is not fault
    assert isinstance(ended, tune_scheduler.TuningError)


# --- SIGINT ends a tuning worker as a signal ----------------------------------------
#
# A worker used to take Python's own action for SIGINT: KeyboardInterrupt unwound its
# stack and it exited with status 1 after printing the traceback, so the caller saw an
# exit status where the worker had been interrupted.


@pytest.fixture
def python_sigint_action():
    """This process takes Python's own action for SIGINT during the test, whatever the
    test runner set, so a worker it starts does not inherit SIGINT ignored."""

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _pause_in_kernel(order, paused, resume) -> None:
    """In a worker: hold ``order``'s first call, once, in its kernel's entry point, in
    the phase ``CANDIDATE_CALL``, until ``resume`` is set."""

    import scorch_ops as native

    evaluate = native.GeneratedKernel.evaluate
    armed = [False]

    def hook(spec, loop_order, first_call):
        armed[0] = loop_order == tuple(order) and first_call and not paused.is_set()

    def held_evaluate(kernel, *args):
        if armed[0]:
            armed[0] = False
            paused.set()
            resume.wait(300)
        return evaluate(kernel, *args)

    native.GeneratedKernel.evaluate = held_evaluate
    tune_scheduler._candidate_call_hook = hook


def _interrupt_this_process() -> None:
    """Send this process SIGINT."""

    os.kill(os.getpid(), signal.SIGINT)


class _InterruptWhileUnpickled:
    """A worker's ``setup`` that sends the worker SIGINT while it unpickles its
    arguments, before ``_worker_main`` runs, and is then None: no setup."""

    def __reduce__(self):
        return (_interrupt_this_process, ())


def _require_ended_by_sigint(error, phase) -> None:
    assert isinstance(error, tune_scheduler.TuningError), error
    assert getattr(error, "signal_number", None) == signal.SIGINT, error
    assert getattr(error, "exit_code", None) == -signal.SIGINT, error
    assert error.phase == tune_scheduler._WorkerPhase[phase], error
    assert not error.candidate_fault
    message = str(error)
    assert "was ended by SIGINT" in message, message
    assert "measurement is incomplete" in message, message


@pytest.mark.parametrize(
    "where, phase",
    (
        ("before_the_call", "BEFORE_CANDIDATE_CALL"),
        ("in_the_kernel", "CANDIDATE_CALL"),
    ),
)
def test_sigint_sent_to_a_held_worker_ends_it_as_sigint(
    where, phase, tmp_path, monkeypatch: pytest.MonkeyPatch, capfd, python_sigint_action
) -> None:
    """SIGINT sent from this process to a worker held before a candidate's call, or
    inside the call's kernel, ends the worker by SIGINT in that phase: the run stops
    with the signal's name, no crash is recorded, and the worker prints no
    traceback."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    spec = _spec("spmm", n=12)
    order = _PAUSE_ORDERS[1]
    hold = {"before_the_call": _pause_once, "in_the_kernel": _pause_in_kernel}[where]
    context = multiprocessing.get_context("spawn")
    paused, resume = context.Event(), context.Event()
    outcome: list = []
    with tune_scheduler.TuningWorker(
        functools.partial(hold, order, paused, resume)
    ) as worker:

        def measure() -> None:
            try:
                outcome.append(
                    tune_scheduler._build_runtime_table_for_workload(
                        spec, 1, 0, seed=5, loop_orders=_PAUSE_ORDERS, worker=worker
                    )
                )
            except BaseException as error:  # reported by the assertions below
                outcome.append(error)

        thread = threading.Thread(target=measure)
        thread.start()
        assert paused.wait(300)
        os.kill(worker._process.pid, signal.SIGINT)
        thread.join(300)
        assert not thread.is_alive()
    assert len(outcome) == 1
    _require_ended_by_sigint(outcome[0], phase)
    assert f"loop order {order}" in str(outcome[0]), outcome[0]
    assert "KeyboardInterrupt" not in capfd.readouterr().err


def test_sigint_sent_to_a_waiting_worker_ends_it_as_sigint(
    capfd, python_sigint_action
) -> None:
    with tune_scheduler.TuningWorker() as worker:
        worker.thread_setting()
        process = worker._process
        os.kill(process.pid, signal.SIGINT)
        process.join(60)
        with pytest.raises(tune_scheduler.TuningError) as info:
            worker.thread_setting()
    _require_ended_by_sigint(info.value, "WAITING")
    assert "KeyboardInterrupt" not in capfd.readouterr().err


@pytest.mark.parametrize(
    "setup",
    (_InterruptWhileUnpickled(), _interrupt_this_process),
    ids=("unpickling_its_arguments", "in_its_setup"),
)
def test_sigint_while_a_worker_starts_ends_it_as_sigint(
    setup, capfd, python_sigint_action
) -> None:
    """SIGINT that reaches a worker while it starts, before ``_worker_main`` runs (as it
    unpickles its arguments, after importing the modules they name) or in its setup,
    ends it by SIGINT once it has set its action for SIGINT: the caller reads the
    signal, and the worker prints no traceback."""

    worker = tune_scheduler.TuningWorker(setup)
    with pytest.raises(tune_scheduler.TuningError) as info:
        worker.start()
    assert worker._process is None
    _require_ended_by_sigint(info.value, "STARTING")
    assert "starting the tuning worker" in str(info.value)
    assert "KeyboardInterrupt" not in capfd.readouterr().err


def test_a_worker_whose_caller_ignores_sigint_ignores_it_too(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker takes its caller's choice to ignore SIGINT: SIGINT sent to it while it
    is held does not end it, and the measurement finishes."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    spec = _spec("spmm", n=12)
    context = multiprocessing.get_context("spawn")
    paused, resume = context.Event(), context.Event()
    tables: list = []
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with tune_scheduler.TuningWorker(
            functools.partial(_pause_once, _PAUSE_ORDERS[1], paused, resume)
        ) as worker:
            thread = threading.Thread(
                target=lambda: tables.append(
                    tune_scheduler._build_runtime_table_for_workload(
                        spec, 1, 0, seed=5, loop_orders=_PAUSE_ORDERS, worker=worker
                    )
                )
            )
            thread.start()
            assert paused.wait(300)
            os.kill(worker._process.pid, signal.SIGINT)
            resume.set()
            thread.join(300)
            assert not thread.is_alive()
    finally:
        signal.signal(signal.SIGINT, previous)
    assert len(tables) == 1
    table, failures = tables[0]
    assert table is not None and not failures, failures


# The command line as a user runs it, with its worker held before the second loop
# order's first call; the test then sends SIGINT to the whole process group, as Ctrl-C
# at a terminal does. Prints the end of the run and the workers not reaped.
_HELD_COMMAND_LINE = r"""
import functools, json, multiprocessing, os, signal, sys, threading
import tune_scheduler
import test_tune_scheduler_harness as harness

signal.signal(signal.SIGINT, signal.default_int_handler)
context = multiprocessing.get_context("spawn")
paused, resume = context.Event(), context.Event()
pids = []


class HeldWorker(tune_scheduler.TuningWorker):
    def __init__(self, *args, **kwargs):
        hold = functools.partial(harness._pause_once, ("i", "k", "j"), paused, resume)
        super().__init__(hold, *args, **kwargs)

    def start(self):
        super().start()
        pids.append(self._process.pid)


def announce():
    if paused.wait(600):
        print("held", flush=True)


tune_scheduler.TuningWorker = HeldWorker
threading.Thread(target=announce, daemon=True).start()
ended = "returned"
try:
    tune_scheduler.main(sys.argv[1:])
except BaseException as error:
    ended = type(error).__name__
    raise
finally:
    unreaped = []
    for pid in pids:
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            continue
        unreaped.append(pid)
    print(json.dumps({"ended": ended, "workers": pids, "unreaped": unreaped}))
"""


def test_sigint_to_the_process_group_stops_the_run_and_reaps_the_worker(
    tmp_path,
) -> None:
    """Ctrl-C at a terminal sends SIGINT to the tuner and its worker at once: the
    tuner stops with KeyboardInterrupt and ends by SIGINT, its worker is reaped, and the
    worker prints no traceback. The command line runs in a session of its own, so the
    signal reaches only the processes this test started."""

    import subprocess

    env = dict(
        os.environ,
        TORCH_EXTENSIONS_DIR=str(tmp_path / "extensions"),
        PYTHONPATH=os.pathsep.join(
            [
                str(TOOLS_DIR),
                str(Path(__file__).resolve().parent),
                *(entry for entry in sys.path if entry),
            ]
        ),
    )
    arguments = (
        "--templates spmm --workloads 1 --trials 1 --min-n 12 --max-n 12 "
        "--benchmark-repeats 1 --benchmark-warmup 0 --threads 1"
    ).split()
    with open(tmp_path / "stderr.txt", "w") as stderr:
        process = subprocess.Popen(
            [sys.executable, "-c", _HELD_COMMAND_LINE, *arguments],
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            assert process.stdout is not None
            lines = []
            for line in process.stdout:
                lines.append(line)
                if line == "held\n":
                    break
            assert lines and lines[-1] == "held\n", (lines, process.wait(300))
            os.killpg(process.pid, signal.SIGINT)
            out, _ = process.communicate(timeout=300)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    err = (tmp_path / "stderr.txt").read_text()
    assert process.returncode == -signal.SIGINT, (process.returncode, err)
    report = json.loads(out.strip().splitlines()[-1])
    assert report["ended"] in ("KeyboardInterrupt", "_WorkerEnded"), report
    assert len(report["workers"]) == 1 and report["unreaped"] == [], report
    assert "Process scorch-tuning-worker" not in err, err


# --- Starting a worker leaves the caller's signals as they were --------------------
#
# Launching multiprocessing's resource tracker unblocks SIGINT and SIGTERM in the thread
# that launches it. The worker used to be started from the caller's thread, so a signal
# the caller blocked and had pending was delivered there, and its handler ran, while the
# worker started; the caller's mask was put back, but the signal was gone.

# A fresh interpreter, whose resource tracker is not running: it blocks the signal named
# by its first argument before anything starts a thread, makes it pending (sent to this
# thread, or to the process, as its second argument says), starts a tuning worker twice
# (the second start finds the tracker running), and prints what had been handled and
# what was pending after each start, and what is handled once the signal is unblocked.
_PENDING_SIGNAL_AT_START = r"""
import json, os, signal, sys, threading

number = signal.Signals[sys.argv[1]]
signal.pthread_sigmask(signal.SIG_BLOCK, {number})
handled = []
signal.signal(number, lambda received, frame: handled.append(int(received)))

from multiprocessing import resource_tracker
import tune_scheduler

# Whether this process has launched a resource tracker (its pipe to the tracker).
report = {"tracker_before": resource_tracker._resource_tracker._fd is not None}
mask = signal.pthread_sigmask(signal.SIG_BLOCK, ())
if sys.argv[2] == "thread":
    signal.pthread_kill(threading.get_ident(), number)
else:
    os.kill(os.getpid(), number)
report["pending_before"] = number in signal.sigpending()
report["starts"] = []
for _ in range(2):
    with tune_scheduler.TuningWorker(threads=1) as worker:
        worker.thread_setting()
    report["starts"].append(
        {
            "handled": list(handled),
            "pending": number in signal.sigpending(),
            "mask_unchanged": signal.pthread_sigmask(signal.SIG_BLOCK, ()) == mask,
        }
    )
report["tracker_after"] = resource_tracker._resource_tracker._fd is not None
signal.pthread_sigmask(signal.SIG_UNBLOCK, {number})
report["handled_after_unblocking"] = list(handled)
print(json.dumps(report))
"""


@pytest.mark.parametrize("direction", ("thread", "process"))
@pytest.mark.parametrize("name", ("SIGINT", "SIGTERM"))
def test_a_signal_pending_before_a_worker_starts_stays_pending(
    name, direction, tmp_path
) -> None:
    """A signal the caller blocks and has pending, sent to its thread or to the
    process, is not handled while a worker starts, with the resource tracker launched
    by that start or already running: it is still pending afterwards, the caller's
    mask is unchanged, and it is handled once, when the caller unblocks it."""

    import subprocess

    env = dict(
        os.environ,
        TORCH_EXTENSIONS_DIR=str(tmp_path / "extensions"),
        PYTHONPATH=os.pathsep.join(
            [str(TOOLS_DIR), *(entry for entry in sys.path if entry)]
        ),
    )
    completed = subprocess.run(
        [sys.executable, "-c", _PENDING_SIGNAL_AT_START, name, direction],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["tracker_before"] is False and report["tracker_after"] is True
    assert report["pending_before"] is True
    assert (
        report["starts"]
        == [{"handled": [], "pending": True, "mask_unchanged": True}] * 2
    ), report
    assert report["handled_after_unblocking"] == [int(signal.Signals[name])]


def _tuning_workers() -> list:
    return [
        child
        for child in multiprocessing.active_children()
        if child.name == "scorch-tuning-worker"
    ]


def _relaunching_getfd(monkeypatch, relaunches):
    """Make ``resource_tracker.getfd``, which ``Process.start`` calls before it spawns
    the process, act on its first ``relaunches`` calls as it does when it relaunches a
    tracker that has ended: unblock SIGINT and SIGTERM in the calling thread. Returns
    the threads it was called in."""

    from multiprocessing import resource_tracker

    getfd = resource_tracker.getfd
    callers: list = []

    def relaunching():
        callers.append(threading.get_ident())
        if len(callers) <= relaunches:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT, signal.SIGTERM})
        return getfd()

    monkeypatch.setattr(resource_tracker, "getfd", relaunching)
    return callers


def test_a_worker_begun_without_sigint_blocked_is_started_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the resource tracker is relaunched as the worker is spawned, the worker
    begins with SIGINT unblocked: it is stopped and another is started, which serves
    requests. The spawns ran in a thread other than the caller's, whose mask is
    unchanged."""

    callers = _relaunching_getfd(monkeypatch, 1)
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, ())
    with tune_scheduler.TuningWorker() as worker:
        worker.thread_setting()
        assert len(_tuning_workers()) == 1
    assert len(callers) == 2 and threading.get_ident() not in callers
    assert signal.pthread_sigmask(signal.SIG_BLOCK, ()) == mask
    assert _tuning_workers() == []


def test_two_workers_begun_without_sigint_blocked_stop_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callers = _relaunching_getfd(monkeypatch, 2)
    worker = tune_scheduler.TuningWorker()
    with pytest.raises(tune_scheduler.TuningError, match="neither began with SIGINT"):
        worker.start()
    assert len(callers) == 2 and worker._process is None
    assert _tuning_workers() == []


def test_an_interrupt_while_a_worker_is_launched_stops_it_once_launched(
    monkeypatch: pytest.MonkeyPatch, python_sigint_action
) -> None:
    """SIGINT reaches the caller while the worker is being spawned in another thread:
    the caller's KeyboardInterrupt is raised once the spawn has finished, and the
    worker it spawned is stopped and reaped rather than left running."""

    import time
    from multiprocessing import resource_tracker

    getfd = resource_tracker.getfd
    caller = threading.get_ident()

    def interrupting():
        signal.pthread_kill(caller, signal.SIGINT)
        time.sleep(0.5)
        return getfd()

    monkeypatch.setattr(resource_tracker, "getfd", interrupting)
    worker = tune_scheduler.TuningWorker()
    with pytest.raises(KeyboardInterrupt):
        worker.start()
    assert worker._process is None
    assert _tuning_workers() == []


def test_the_worker_takes_the_caller_s_thread_setting() -> None:
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        caller = tune_scheduler._ThreadSetting.of_this_process()
        with tune_scheduler.TuningWorker() as worker:
            assert worker.thread_setting() == caller
        assert caller.count == 2 and caller.ceiling <= 2
    finally:
        torch.set_num_threads(previous)


def test_a_wrong_result_between_correct_ones_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, as_tuning_worker
) -> None:
    """Five timed calls: the first and last correct at 1.0 s, the three between them
    wrong at 0.1 s. Their median would be 0.1 s; the measurement stops instead."""

    spec = _spec("spmm", n=12)
    dense = tune_scheduler._instantiate_dense_inputs(spec, seed=3)
    inputs = tune_scheduler._instantiate_inputs_for_spec(spec, seed=3)
    reference = tune_scheduler._reference_result(spec, dense)
    calls = iter(range(5))

    def five_calls(spec_, inputs_, loop_order, first_call):
        call = next(calls)
        correct = call in (0, 4)
        result = reference.value.float() + (0.0 if correct else 1.0)
        lowered = (tuple(loop_order),) if first_call else None
        return result, 1.0 if correct else 0.1, "kernel.so", lowered

    monkeypatch.setattr(tune_scheduler, "_run_candidate_once", five_calls)
    monkeypatch.setattr(tune_scheduler, "_library_sha256", lambda path: "0" * 64)
    with pytest.raises(tune_scheduler.TuningError, match="float64 reference"):
        tune_scheduler._measure_candidate(
            spec, inputs, reference, ("i", "j", "k"), repeats=5, warmup=0
        )
    # The control: five correct results give their median.
    calls = iter([0, 4, 0, 4, 0])
    runtime, failure, _ = tune_scheduler._measure_candidate(
        spec, inputs, reference, ("i", "j", "k"), repeats=5, warmup=0
    )
    assert failure is None and runtime == 1.0


def test_the_selector_hooks_take_the_selector_s_arguments(as_tuning_worker) -> None:
    """The automatic plan passes ``pre_forced_order`` to the selector: it works inside
    both hooks, and the forced selector reports the forced order there."""

    i = IndexVar("i")
    x = TensorVar("x", fmt="d", shape=(5,))
    y = TensorVar("y", fmt="d", shape=(5,))
    copy = ForAll(i, TensorAssign(y[i], x[i]))
    plain = Scheduler.auto_schedule_plan(copy)
    with tune_scheduler._observe_select_loop_order() as seen:
        observed = Scheduler.auto_schedule_plan(copy)
    assert seen and str(observed) == str(plain)
    with tune_scheduler._force_select_loop_order(("i",)) as selections:
        forced = Scheduler.auto_schedule_plan(copy)
        pre_forced: list = []
        Scheduler.select_loop_order(copy, pre_forced_order=pre_forced)
        assert [v.name for v in pre_forced] == ["i"]
    assert selections and str(forced) == str(plain)
    assert type(Scheduler.__dict__["select_loop_order"]) is staticmethod
    assert [v.name for v in Scheduler().select_loop_order(copy)] == ["i"]


def test_the_order_recorded_is_the_order_lowered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative controls: a candidate whose statement or forced selection is another
    order's runs that order's kernel, and the measurement stops instead of recording
    it under the candidate's order. Production's tiles are kept: the CSR-by-dense
    product's kernels tile a loop."""

    monkeypatch.setattr(tune_scheduler, "_IN_TUNING_WORKER", True)
    spec = _spec("broadcast_rhs_vec", n=12)
    dense = tune_scheduler._instantiate_dense_inputs(spec, seed=3)
    inputs = tune_scheduler._instantiate_inputs_for_spec(spec, seed=3)
    reference = tune_scheduler._reference_result(spec, dense)
    real_candidate_cin = tune_scheduler._candidate_cin
    monkeypatch.setattr(
        tune_scheduler,
        "_candidate_cin",
        lambda spec, order: real_candidate_cin(spec, ("i", "k", "j")),
    )
    with pytest.raises(tune_scheduler.TuningError, match="not the candidate's order"):
        tune_scheduler._measure_candidate(
            spec, inputs, reference, ("k", "j", "i"), repeats=1, warmup=0
        )
    monkeypatch.undo()
    monkeypatch.setattr(tune_scheduler, "_IN_TUNING_WORKER", True)

    spec = _spec("spmm", n=12)
    dense = tune_scheduler._instantiate_dense_inputs(spec, seed=3)
    inputs = tune_scheduler._instantiate_inputs_for_spec(spec, seed=3)
    reference = tune_scheduler._reference_result(spec, dense)
    _, failure, kernel = tune_scheduler._measure_candidate(
        spec, inputs, reference, ("i", "j", "k"), repeats=1, warmup=0
    )
    assert failure is None and kernel is not None
    assert any(
        "/" in loop for nest in kernel.lowered_nests for loop in nest
    ), kernel.lowered_nests
    real_force = tune_scheduler._force_select_loop_order
    monkeypatch.setattr(
        tune_scheduler,
        "_force_select_loop_order",
        lambda order: real_force(("i", "k", "j")),
    )
    with pytest.raises(tune_scheduler.TuningError, match="not the candidate's order"):
        tune_scheduler._measure_candidate(
            spec, inputs, reference, ("k", "j", "i"), repeats=1, warmup=0
        )


def test_the_point_loop_order_of_a_tiled_nest() -> None:
    order = tune_scheduler._point_loop_order
    assert order(("i", "k/k_out", "j", "k/k_in")) == ("i", "j", "k")
    assert order(("j/j_out", "k", "j/j_in", "i")) == ("k", "j", "i")
    assert order(("i", "j", "k")) == ("i", "j", "k")


def _one_cost_table(spec) -> "tune_scheduler.WorkloadRuntimeTable":
    """A 12x12 CSR-by-dense table: cost 1 for the order the default constants select,
    10 for every other order."""

    statement = tune_scheduler._build_workload_cin(
        spec, tune_scheduler.LOOP_VARS, with_shapes=True
    )
    default = tuple(
        v.name
        for v in Scheduler.select_loop_order(statement, costs=Scheduler._DEFAULT_COSTS)
    )
    return tune_scheduler.WorkloadRuntimeTable(
        spec=spec,
        scheduling_input=statement,
        candidate_runtimes={
            perm: 1.0 if perm == default else 10.0
            for perm in tune_scheduler.LOOP_PERMUTATIONS
        },
        oracle_perm=default,
        oracle_runtime=1.0,
        production_perm=default,
    )


class _OneTrialOptuna:
    """A stand-in for optuna whose one trial proposes ``params``."""

    def __init__(self, params) -> None:
        values = dataclasses.asdict(params)

        class Trial:
            def suggest_float(self, name, low, high, log=False):
                return values[name]

        class Study:
            def optimize(self, objective, n_trials):
                for _ in range(n_trials):
                    objective(Trial())

        self.samplers = type("samplers", (), {"TPESampler": lambda seed: None})
        self.create_study = lambda direction, sampler: Study()


@pytest.mark.parametrize("method", ("random", "optuna"))
def test_the_default_constants_are_the_incumbent(
    method: str, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One trial with seed 4 draws constants that select another order (cost 10): the
    search reports the defaults (cost 1), and so does the report."""

    spec = _spec("spmm", n=12)
    tables = [_one_cost_table(spec)]
    drawn = tune_scheduler._sample_random_params(random.Random(4))
    # The control: the trial's constants alone score 10.
    assert tune_scheduler._score_params(drawn, tables, "full").ratios == {
        spec.name: 10.0
    }
    if method == "random":
        result = tune_scheduler._run_random_search(tables, 1, 4, "full")
    else:
        monkeypatch.setitem(sys.modules, "optuna", _OneTrialOptuna(drawn))
        result = tune_scheduler._run_optuna_search(tables, 1, 4, "full")
    assert result.best_is_default and result.best_params is Scheduler._DEFAULT_COSTS
    assert result.best_score == result.default_score == 1.0
    report = tmp_path / "report.json"
    tune_scheduler._dump_result_json(result, tables, "full", ("spmm",), report)
    payload = json.loads(report.read_text())
    assert payload["best_is_default"] is True
    assert payload["best_score_mean_runtime_ratio"] == 1.0
    assert payload["default_score_mean_runtime_ratio"] == 1.0
    assert payload["best_params"] == payload["default_params"]
    assert payload["workloads"][0]["default_selected_to_oracle_ratio"] == 1.0
    assert payload["workloads"][0]["default_selected_failure"] is None
    assert payload["scored_workloads"] == [spec.name]


def test_constants_that_score_lower_replace_the_defaults() -> None:
    """The positive case: with the costs swapped, the default order costs 10 and the
    order the drawn constants select costs 1, so the search reports the drawn ones."""

    spec = _spec("spmm", n=12)
    table = _one_cost_table(spec)
    drawn = tune_scheduler._sample_random_params(random.Random(4))
    chosen = tune_scheduler._selected_perm_for_stage(table, drawn, "full")
    table.candidate_runtimes.update(
        {perm: 1.0 if perm == chosen else 10.0 for perm in table.candidate_runtimes}
    )
    result = tune_scheduler._run_random_search([table], 1, 4, "full")
    assert not result.best_is_default and result.best_params == drawn
    assert result.best_score == 1.0 and result.default_score == 10.0


# --- A loop order with no runtime never supplies the recommended constants ------------
#
# A failed loop order used to be scored at a finite penalty (20 times the table's
# slowest runtime) and averaged with the other workloads, so constants whose selected
# order did not build or crashed on one workload could replace the defaults by being
# fast on another.


class _RecordedMeasurer:
    """A stand-in for a tuning worker that builds nothing. Production's selector is
    given ``statement`` and chooses ``chosen``, with no kernel, as for the templates
    whose path has no selector; each loop order in ``outcomes`` returns its runtime in
    seconds, or its ``CandidateFailure`` as a refused build or a crash is recorded."""

    def __init__(self, statement, chosen, outcomes) -> None:
        self.statement, self.chosen, self.outcomes = statement, chosen, outcomes

    def control(self) -> str:
        return "control"

    def production(self, spec, seed):
        return self.statement, self.chosen, None

    def candidate(self, spec, seed, loop_order, repeats, warmup):
        outcome = self.outcomes[loop_order]
        if isinstance(outcome, tune_scheduler.CandidateFailure):
            return float("inf"), outcome, None
        path = f"/kernels/{spec.name}_{''.join(loop_order)}.so"
        return outcome, None, tune_scheduler.CandidateKernel(path, "0" * 64, loop_order)


def _production_and_drawn_orders(spec):
    """The 12x12 CSR-by-dense statement with its shapes, the order the default
    constants select on it, the first constants ``random.Random(4)`` draws, and the
    other order those select."""

    statement = tune_scheduler._build_workload_cin(
        spec, tune_scheduler.LOOP_VARS, with_shapes=True
    )
    drawn = tune_scheduler._sample_random_params(random.Random(4))
    default, challenger = (
        tuple(v.name for v in Scheduler.select_loop_order(statement, costs=costs))
        for costs in (Scheduler._DEFAULT_COSTS, drawn)
    )
    assert default != challenger
    return statement, default, drawn, challenger


def _recorded_tables(first, second):
    """Two runtime tables measured through ``_measure_workload`` on one scheduling
    input: ``first`` and ``second`` map "default" and "challenger" (the orders of
    ``_production_and_drawn_orders``), and "other" (the first order that is neither), to
    a runtime or a failure; an order left out is not measured."""

    spec = _spec("spmm", n=12)
    statement, default, drawn, challenger = _production_and_drawn_orders(spec)
    roles = {
        "default": default,
        "challenger": challenger,
        "other": next(
            perm
            for perm in tune_scheduler.LOOP_PERMUTATIONS
            if perm not in (default, challenger)
        ),
    }
    tables = []
    for index, outcomes in enumerate((first, second)):
        named = dataclasses.replace(spec, name=f"workload_{index}")
        by_order = {roles[role]: outcome for role, outcome in outcomes.items()}
        table, _ = tune_scheduler._measure_workload(
            _RecordedMeasurer(statement, default, by_order),
            named,
            1,
            0,
            0,
            tuple(by_order),
        )
        assert table is not None
        tables.append(table)
    return tables, default, drawn, challenger


_REFUSED = tune_scheduler.CandidateFailure(
    "jit_build_failed", "main.cpp:120:5: error: use of undeclared identifier 'pA0'"
)
_CRASHED = tune_scheduler.CandidateFailure(
    tune_scheduler.CANDIDATE_CRASHED,
    "the worker process was ended by SIGSEGV; it was in the candidate's call 1 of 1",
)


@pytest.mark.parametrize("method", ("random", "optuna"))
@pytest.mark.parametrize(
    "failure",
    (_REFUSED, _CRASHED, None),
    ids=("refused_build", "crashed", "not_measured"),
)
def test_constants_whose_order_has_no_runtime_never_replace_the_defaults(
    failure, method, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Production's order runs both workloads, at ratios 1 and 25. The drawn constants'
    order failed on the first workload (or was not measured there) and is 25 times
    faster on the second: the defaults are kept, the drawn constants' score is
    infinite, and the report gives the failure rather than a ratio. (With a penalty of
    20 for the failure, the drawn constants scored 10.5 against 13 and replaced the
    defaults.)"""

    first = (
        {"default": 1.0} if failure is None else {"default": 1.0, "challenger": failure}
    )
    tables, default, drawn, challenger = _recorded_tables(
        first, {"default": 25.0, "challenger": 1.0}
    )
    if method == "random":
        result = tune_scheduler._run_random_search(tables, 1, 4, "full")
    else:
        monkeypatch.setitem(sys.modules, "optuna", _OneTrialOptuna(drawn))
        result = tune_scheduler._run_optuna_search(tables, 1, 4, "full")
    assert result.best_is_default and result.best_params is Scheduler._DEFAULT_COSTS
    assert result.best_score == result.default_score == 13.0
    assert result.scored_workloads == ("workload_0", "workload_1")

    outcome = tune_scheduler._score_params(drawn, tables, "full")
    code = failure.code if failure else tune_scheduler.NOT_MEASURED
    assert outcome.selected == {"workload_0": challenger, "workload_1": challenger}
    assert outcome.no_runtime == {"workload_0": code}
    assert outcome.ratios == {"workload_1": 1.0}
    assert outcome.mean_ratio(result.scored_workloads) == float("inf")

    report = tmp_path / "report.json"
    tune_scheduler._dump_result_json(result, tables, "full", ("spmm",), report)
    payload = json.loads(report.read_text())
    assert payload["best_is_default"] is True
    assert payload["best_score_mean_runtime_ratio"] == 13.0
    assert "penalty_runtime_sec" not in payload["workloads"][0]
    assert [w["best_selected_perm"] for w in payload["workloads"]] == [
        list(default)
    ] * 2


def test_the_same_tables_with_a_runtime_for_the_drawn_order_replace_the_defaults() -> (
    None
):
    """The control for the test above: the drawn constants' order has a runtime on the
    first workload, 20 times production's (the value the penalty used to give it), and
    the drawn constants now rank first at 10.5 against 13, so the comparison above can
    fail."""

    tables, default, drawn, challenger = _recorded_tables(
        {"default": 1.0, "challenger": 20.0}, {"default": 25.0, "challenger": 1.0}
    )
    result = tune_scheduler._run_random_search(tables, 1, 4, "full")
    assert not result.best_is_default and result.best_params == drawn
    assert result.best_score == 10.5 and result.default_score == 13.0


@pytest.mark.parametrize(
    "second, replaced, best_score",
    (
        ({"default": 2.0, "challenger": 1.0}, True, 1.0),
        ({"default": 1.0, "challenger": 2.0}, False, 1.0),
        ({"default": 1.0, "challenger": 1.0}, True, 1.0),
    ),
    ids=("faster_on_the_scored_workload", "slower", "runs_more_at_an_equal_mean"),
)
def test_constants_are_compared_on_the_workloads_the_defaults_run(
    second, replaced, best_score, tmp_path
) -> None:
    """The defaults' order was refused on the first workload, which is then not scored
    (a third order ran there): constants are ranked by their mean ratio on the second,
    and at an equal mean the constants whose order runs more workloads rank first. The
    drawn constants' order ran on the first workload in the third case and was refused
    there in the others."""

    runs_first = second["default"] == second["challenger"]
    tables, default, drawn, challenger = _recorded_tables(
        {
            "default": _REFUSED,
            "challenger": 3.0 if runs_first else _REFUSED,
            "other": 1.0,
        },
        second,
    )
    result = tune_scheduler._run_random_search(tables, 1, 4, "full")
    assert result.scored_workloads == ("workload_1",)
    assert result.default.no_runtime == {"workload_0": "jit_build_failed"}
    assert result.best_is_default is not replaced
    assert result.best_score == best_score
    report = tmp_path / "report.json"
    tune_scheduler._dump_result_json(result, tables, "full", ("spmm",), report)
    payload = json.loads(report.read_text())
    assert payload["scored_workloads"] == ["workload_1"]
    first = payload["workloads"][0]
    assert first["default_selected_to_oracle_ratio"] is None
    assert first["default_selected_failure"] == "jit_build_failed"


# --- A replacement does no worse than the defaults on any workload -----------------
#
# Only the workloads where the defaults' order has a runtime used to be compared, so
# constants whose order crashed the process where the defaults' order was refused by the
# compiler (an error the application can recover from) could replace them by being fast
# elsewhere.

# How an order did on the first workload: it ran at 1 s, the compiler refused it, it
# crashed the worker, or it was not measured.
_OUTCOMES = {
    "ran": 1.0,
    "refused": _REFUSED,
    "crashed": _CRASHED,
    "not_measured": None,
}
# Whether the drawn constants' order doing the second where the defaults' order did the
# first is no worse: it ran, before the compiler refused it, before it crashed; an
# order not measured may have done anything from crashing to running.
_NO_WORSE = {
    ("ran", "ran"): True,
    ("ran", "refused"): False,
    ("ran", "crashed"): False,
    ("ran", "not_measured"): False,
    ("refused", "ran"): True,
    ("refused", "refused"): True,
    ("refused", "crashed"): False,
    ("refused", "not_measured"): False,
    ("crashed", "ran"): True,
    ("crashed", "refused"): True,
    ("crashed", "crashed"): True,
    ("crashed", "not_measured"): True,
    ("not_measured", "ran"): True,
    ("not_measured", "refused"): False,
    ("not_measured", "crashed"): False,
    ("not_measured", "not_measured"): False,
}


def _search(method, tables, drawn, monkeypatch):
    """The one-trial search with seed 4, whose trial proposes ``drawn``."""

    if method == "optuna":
        monkeypatch.setitem(sys.modules, "optuna", _OneTrialOptuna(drawn))
        return tune_scheduler._run_optuna_search(tables, 1, 4, "full")
    return tune_scheduler._run_random_search(tables, 1, 4, "full")


@pytest.mark.parametrize("method", ("random", "optuna"))
@pytest.mark.parametrize(
    "default, challenger", list(_NO_WORSE), ids=[f"{d}-{c}" for d, c in _NO_WORSE]
)
def test_the_drawn_constants_replace_the_defaults_only_doing_no_worse_anywhere(
    default, challenger, method, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the first workload a third order ran at 1 s, and the defaults' order and the
    drawn constants' order did as the parameters say; on the second the defaults'
    order ran at 2 s and the drawn constants' at 1 s. The drawn constants replace the
    defaults exactly when their order does no worse on the first workload, whether or
    not it is scored (it is when the defaults' order ran there). With the defaults'
    order refused and the drawn constants' crashed there, the drawn constants used to
    be recommended."""

    first = {"other": 1.0}
    for role, outcome in (("default", default), ("challenger", challenger)):
        if _OUTCOMES[outcome] is not None:
            first[role] = _OUTCOMES[outcome]
    tables, _, drawn, _ = _recorded_tables(first, {"default": 2.0, "challenger": 1.0})
    result = _search(method, tables, drawn, monkeypatch)
    replaced = _NO_WORSE[(default, challenger)]
    assert result.best_is_default is not replaced
    assert (result.best_params == drawn) is replaced
    scored_first = default == "ran"
    assert result.scored_workloads == ("workload_0",) * scored_first + ("workload_1",)
    assert result.default_score == (1.5 if scored_first else 2.0)
    assert result.best_score == (1.0 if replaced else result.default_score)


@pytest.mark.parametrize(
    "default, challenger, replaced",
    ((_REFUSED, _CRASHED, False), (_CRASHED, _REFUSED, True)),
    ids=("crash_where_the_defaults_are_refused", "refused_where_the_defaults_crash"),
)
def test_a_workload_on_which_no_order_ran_still_compares_outcomes(
    default, challenger, replaced
) -> None:
    """On the first workload no loop order ran: its table has no fastest order, and it
    is not scored. A crash there where the defaults' order was refused still keeps the
    drawn constants out; a refused build where the defaults' order crashed does not."""

    tables, _, drawn, _ = _recorded_tables(
        {"default": default, "challenger": challenger},
        {"default": 2.0, "challenger": 1.0},
    )
    assert tables[0].oracle_perm is None and tables[0].oracle_runtime is None
    result = tune_scheduler._run_random_search(tables, 1, 4, "full")
    assert result.scored_workloads == ("workload_1",)
    assert result.best_is_default is not replaced


def test_a_trial_worse_than_the_defaults_says_where(capsys) -> None:
    """The trial line of constants disqualified on an unscored workload names the
    workload, the two orders and how each did."""

    tables, default, drawn, challenger = _recorded_tables(
        {"default": _REFUSED, "challenger": _CRASHED, "other": 1.0},
        {"default": 2.0, "challenger": 1.0},
    )
    tune_scheduler._run_random_search(tables, 1, 4, "full")
    out = capsys.readouterr().out
    assert (
        f"score=inf (worse than the defaults: workload_0: {challenger} "
        f"candidate_crashed, the defaults' {default} jit_build_failed)"
    ) in out, out


def test_at_an_equal_mean_the_constants_that_crash_less_rank_first() -> None:
    """The defaults' order crashed on the first workload (a third order ran) and ran
    the second at ratio 1. Constants whose order also crashed on the first and ran the
    second at ratio 1 do not replace them; constants whose order was refused on the
    first instead do, and the first ones do not displace those."""

    tables, _, drawn, challenger = _recorded_tables(
        {"default": _CRASHED, "other": 1.0}, {"default": 1.0, "challenger": 1.0}
    )
    incumbent = tune_scheduler._DefaultIncumbent(tables, "full")

    def outcome(first_code):
        return tune_scheduler.SelectionOutcome(
            selected={"workload_0": challenger, "workload_1": challenger},
            ratios={"workload_1": 1.0},
            no_runtime={"workload_0": first_code},
        )

    crashing, refused = drawn, dataclasses.replace(drawn, alpha=drawn.alpha * 2)
    assert incumbent.offer(crashing, outcome(tune_scheduler.CANDIDATE_CRASHED)) == 1.0
    assert incumbent.params is Scheduler._DEFAULT_COSTS
    assert incumbent.offer(refused, outcome("jit_build_failed")) == 1.0
    assert incumbent.params is refused
    assert incumbent.offer(crashing, outcome(tune_scheduler.CANDIDATE_CRASHED)) == 1.0
    assert incumbent.params is refused


@pytest.mark.parametrize(
    "change",
    (
        {"oracle_runtime": 0.0},
        {"oracle_runtime": float("nan")},
        {"oracle_runtime": None},
        {"candidate_runtimes": "inf"},
        {"candidate_runtimes": "nan"},
        {"candidate_runtimes": "zero"},
    ),
    ids=(
        "fastest_runtime_zero",
        "fastest_runtime_nan",
        "no_fastest_runtime_beside_runtimes",
        "inf_without_a_failure",
        "nan_without_a_failure",
        "zero_without_a_failure",
    ),
)
def test_a_table_that_is_not_a_measurement_stops_the_scoring(change) -> None:
    """A table whose fastest runtime, or whose selected order's runtime without a
    recorded failure, is not a positive finite time stops the run rather than being
    scored with a number in its place."""

    spec = _spec("spmm", n=12)
    table = _one_cost_table(spec)
    if "oracle_runtime" in change:
        table.oracle_runtime = change["oracle_runtime"]
    else:
        value = {"inf": float("inf"), "nan": float("nan"), "zero": 0.0}
        table.candidate_runtimes[table.production_perm] = value[
            change["candidate_runtimes"]
        ]
    with pytest.raises(tune_scheduler.TuningError, match="not a measure"):
        tune_scheduler._score_params(Scheduler._DEFAULT_COSTS, [table], "full")
    with pytest.raises(tune_scheduler.TuningError, match="not a measure"):
        tune_scheduler._run_random_search([table], 1, 4, "full")


def test_defaults_whose_order_has_no_runtime_on_any_workload_stop_the_search() -> None:
    """With no workload on which the defaults' selected order has a runtime, no
    constants can be compared with them, and the search stops rather than rank
    constants by numbers standing in for failures."""

    tables, *_ = _recorded_tables(
        {"default": _REFUSED, "other": 1.0}, {"default": _CRASHED, "other": 1.0}
    )
    with pytest.raises(tune_scheduler.IncompleteComparison) as info:
        tune_scheduler._run_random_search(tables, 1, 4, "full")
    message = str(info.value)
    assert "no constants are recommended" in message, message
    assert "template 'spmm' has no workload on which" in message, message
    assert "workload_0" in message and "jit_build_failed" in message, message
    assert "workload_1" in message and "candidate_crashed" in message, message
    assert info.value.scored == ()


def test_two_tables_with_one_name_stop_the_scoring() -> None:
    table = _one_cost_table(_spec("spmm", n=12))
    with pytest.raises(tune_scheduler.TuningError, match="two runtime tables"):
        tune_scheduler._score_params(Scheduler._DEFAULT_COSTS, [table, table], "full")


@pytest.mark.parametrize("kind", ("refused_build", "native_fault"))
def test_an_order_that_failed_its_measurement_does_not_supply_the_constants(
    kind, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real measurement of the 12x12 CSR-by-dense product, in which the drawn
    constants' order fails: the compiler's refusal of its C++ injected into its build
    in this process, or its kernel faulting in a worker. A second table for the same
    scheduling input times that order 2**20 (about a million) times faster than
    production's: the defaults are kept."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    spec = _spec("spmm", n=12)
    _, default, drawn, challenger = _production_and_drawn_orders(spec)
    orders = (default, challenger)
    if kind == "native_fault":
        with tune_scheduler.TuningWorker(
            functools.partial(_fault_in_kernel, challenger)
        ) as worker:
            table, failures = tune_scheduler._build_runtime_table_for_workload(
                spec, 1, 0, seed=5, loop_orders=orders, worker=worker
            )
        code = tune_scheduler.CANDIDATE_CRASHED
    else:
        monkeypatch.setattr(tune_scheduler, "_IN_TUNING_WORKER", True)
        measured = tune_scheduler._run_candidate_once

        def refused(spec_, inputs, loop_order, first_call):
            if tuple(loop_order) == challenger:
                raise _REFUSED_BUILD
            return measured(spec_, inputs, loop_order, first_call)

        monkeypatch.setattr(tune_scheduler, "_run_candidate_once", refused)
        table, failures = tune_scheduler._measure_workload(
            tune_scheduler._InThisWorker(), spec, 1, 0, 5, orders
        )
        code = "jit_build_failed"
    assert table is not None and set(failures) == {challenger}
    assert failures[challenger].code == code, failures
    assert table.production_perm == default
    assert tune_scheduler._selected_perm_for_stage(table, drawn, "full") == challenger
    runtime = table.candidate_runtimes[default]
    # A power of two, so that the score's ratio (runtime * factor) / runtime is the
    # factor exactly for every measured runtime; with 1e6 the product rounds and the
    # ratio is one ulp off for about a quarter of runtimes.
    factor = 2.0**20
    second = dataclasses.replace(
        table,
        spec=dataclasses.replace(spec, name=f"{spec.name}_second"),
        candidate_runtimes={default: runtime * factor, challenger: runtime},
        failures={},
        oracle_perm=challenger,
        oracle_runtime=runtime,
    )
    result = tune_scheduler._run_random_search([table, second], 1, 4, "full")
    assert result.best_is_default and result.best_params is Scheduler._DEFAULT_COSTS
    assert result.default_score == (1.0 + factor) / 2


# --- The cost model is scored on production's statement (P2) -------------------------


def _production_order(spec, inputs, costs) -> str:
    """The kernel library production's own call runs with ``costs``."""

    options = CompileOptions.from_environment()
    options = dataclasses.replace(
        options, scheduler=dataclasses.replace(options.scheduler, cost_model=costs)
    )
    a, b = inputs
    scorch_ops._einsum_dispatch_cache.clear()
    with scorch.timing() as kernels:
        scorch.matmul(
            a,
            b,
            format=spec.fmt_out,
            output_mode_order=list(spec.output_mode_order),
            use_cache=False,
            _compile_options=options,
        )
    (record,) = kernels.records
    return record.path


@pytest.mark.parametrize(
    "spec",
    (
        tune_scheduler._required_workload_specs(12, 12, 0, ("spmm",))[0],
        tune_scheduler._required_workload_specs(12, 12, 0, ("spmm",))[1],
        _spec("spmm", n=40, mode_order=(1, 0)),
        _spec("spgemm", n=40),
    ),
    ids=(
        "csr_dense_n12",
        "csr_dense_n12_mode_order_10",
        "csr_dense_n40_10",
        "csr_csr_n40",
    ),
)
def test_the_order_scored_is_the_order_production_chooses_with_the_same_costs(
    spec,
) -> None:
    """For each set of cost constants, the order the tuner scores (the selector on the
    statement production's selector receives) is the order whose kernel production's
    own call runs with those constants."""

    table, failures = tune_scheduler._build_runtime_table_for_workload(
        spec, 1, 0, seed=2
    )
    assert table is not None and not failures
    perm_of_kernel = {
        _kernel_identity(kernel.path): perm for perm, kernel in table.kernels.items()
    }
    inputs = tune_scheduler._instantiate_inputs_for_spec(spec, seed=2)
    # Of 400 draws, the default constants, the first four, and the first three that
    # select each order: every order the selector reaches is compared.
    rng = random.Random(1)
    pool = [tune_scheduler._sample_random_params(rng) for _ in range(400)]
    by_order = collections.defaultdict(list)
    for costs in pool:
        by_order[tune_scheduler._selected_perm_for_stage(table, costs, "full")].append(
            costs
        )
    draws = [Scheduler._DEFAULT_COSTS] + pool[:4]
    for chosen in by_order.values():
        draws += chosen[:3]
    scored = set()
    for costs in draws:
        predicted = tune_scheduler._selected_perm_for_stage(table, costs, "full")
        observed = perm_of_kernel[
            _kernel_identity(_production_order(spec, inputs, costs))
        ]
        assert predicted == observed, costs
        scored.add(predicted)
    assert table.production_perm == tune_scheduler._selected_perm_for_stage(
        table, Scheduler._DEFAULT_COSTS, "full"
    )
    if spec.template == "spmm":
        # The draws reach more than one order, so the comparison can fail.
        assert len(scored) > 1, scored


def test_the_eighth_draw_of_seed_1_scores_the_order_production_chooses() -> None:
    """On required_spmm_csr_dense_n12_0 the eighth draw of
    random.Random(1) selects (i, j, k) on the statement without shapes and (i, k, j)
    on production's; the tuner now scores (i, k, j)."""

    spec = tune_scheduler._required_workload_specs(12, 12, 0, ("spmm",))[0]
    rng = random.Random(1)
    costs = [tune_scheduler._sample_random_params(rng) for _ in range(8)][-1]
    shapeless = tune_scheduler._build_workload_cin(spec, tune_scheduler.LOOP_VARS)
    assert tuple(
        v.name for v in Scheduler.select_loop_order(shapeless, costs=costs)
    ) == ("i", "j", "k")
    table, _ = tune_scheduler._build_runtime_table_for_workload(spec, 1, 0, seed=2)
    assert tune_scheduler._selected_perm_for_stage(table, costs, "full") == (
        "i",
        "k",
        "j",
    )


# --- Every requested template keeps a scored workload ------------------------------
#
# A workload counted toward its template when any loop order ran, while the mean left
# out each workload on which the default constants' selected order did not run, so a
# requested template could contribute nothing to the comparison and the run still
# recommended constants. Selection, coverage and the mean now read one rule
# (_scored_workloads); a template's next workload is measured until one is scored, and
# a template whose workloads run out leaves the comparison incomplete: no constants are
# recommended, the report says why, and the run exits with status 3.


def _fake_measure(refused=lambda spec, default: ()):
    """A measurement that builds nothing, through ``_measure_workload`` on the
    workload's statement with its shapes (what production's selector is given): the
    order the default constants select at the full stage runs at 1 s and every other
    order at 2 s, except the orders ``refused(spec, default)`` names, which the compiler
    refused. Records the workloads it was given."""

    measured = []

    def measure(spec, attempt):
        measured.append(spec.name)
        statement = tune_scheduler._build_workload_cin(
            spec, tune_scheduler.LOOP_VARS, with_shapes=True
        )
        default = tuple(
            v.name
            for v in Scheduler.select_loop_order(
                statement, costs=Scheduler._DEFAULT_COSTS
            )
        )
        failed = set(refused(spec, default))
        outcomes = {
            perm: _REFUSED if perm in failed else (1.0 if perm == default else 2.0)
            for perm in tune_scheduler.LOOP_PERMUTATIONS
        }
        return tune_scheduler._measure_workload(
            _RecordedMeasurer(statement, default, outcomes),
            spec,
            1,
            0,
            attempt,
            tune_scheduler.LOOP_PERMUTATIONS,
        )

    return measure, measured


def _refuse_default(names):
    """For ``_fake_measure``: the compiler refused the default constants' order on the
    workloads named in ``names``, and only there."""

    return lambda spec, default: (default,) if spec.name in names else ()


def _refuse_every_order(names):
    """For ``_fake_measure``: the compiler refused every order of the workloads named in
    ``names``, which then have no runtime at all."""

    return lambda spec, default: (
        tune_scheduler.LOOP_PERMUTATIONS if spec.name in names else ()
    )


def _specs(templates, seed=0):
    return tune_scheduler._required_workload_specs(
        16, 16, seed, templates
    ) + tune_scheduler._generate_workload_specs(40, 16, 16, seed, templates)


@pytest.mark.parametrize(
    "templates, budget",
    (
        (tune_scheduler.SUPPORTED_TEMPLATES, 5),
        (tune_scheduler.SUPPORTED_TEMPLATES, 8),
        (("spmm", "broadcast_lhs_vec"), 2),
        (("spmm", "broadcast_lhs_vec"), 7),
    ),
)
def test_every_requested_template_gets_a_workload_before_any_gets_a_second(
    templates, budget
) -> None:
    measure, measured = _fake_measure()
    selection = tune_scheduler._select_workloads(
        _specs(templates), templates, budget, measure, "full"
    )
    counts = collections.Counter(table.spec.template for table in selection.tables)
    assert set(counts) == set(templates)
    assert len(selection.tables) == budget
    assert selection.scored == counts
    assert max(counts.values()) - min(counts.values()) <= 1
    # The canonical workloads come first within their template.
    if "spmm" in templates:
        first_spmm = next(t.spec for t in selection.tables if t.spec.template == "spmm")
        assert first_spmm.name.startswith("required_spmm")


@pytest.mark.parametrize(
    "unscored", (_refuse_default, _refuse_every_order), ids=("default", "every_order")
)
def test_a_template_s_unscored_workloads_are_kept_and_its_next_ones_measured(
    unscored,
) -> None:
    """The first two broadcast workloads are not scored: the default constants' order
    was refused there (another ran), or every order was. The third is measured and
    scored, the first two stay in the tables for the report, and the budget counts the
    scored workloads only."""

    templates = ("spmm", "broadcast_rhs_vec")
    specs = _specs(templates)
    broadcast = [spec.name for spec in specs if spec.template == "broadcast_rhs_vec"]
    measure, measured = _fake_measure(unscored(set(broadcast[:2])))
    selection = tune_scheduler._select_workloads(specs, templates, 2, measure, "full")
    assert [t.spec.name for t in selection.tables][1:] == broadcast[:3]
    assert selection.attempted == {"spmm": 1, "broadcast_rhs_vec": 3}
    assert selection.scored == {"spmm": 1, "broadcast_rhs_vec": 1}
    incumbent = tune_scheduler._DefaultIncumbent(selection.tables, "full", templates)
    assert set(incumbent.scored) == {selection.tables[0].spec.name, broadcast[2]}
    first = selection.tables[1]
    if unscored is _refuse_every_order:
        assert first.oracle_perm is None and first.oracle_runtime is None
    else:
        assert first.oracle_runtime == 2.0


def _stage_selection(table, stage):
    return tune_scheduler._selected_perm_for_stage(
        table, Scheduler._DEFAULT_COSTS, stage
    )


@pytest.mark.parametrize("stage", ("full", "optimize"))
def test_the_workloads_selected_are_the_workloads_the_mean_scores(stage) -> None:
    """Every template, a budget of eight, and the compiler refusing the order the
    default constants select at the full stage on every other workload: at either score
    stage the workloads selection counts as scored, per template, are those the
    defaults' incumbent takes its mean over, and they meet the budget."""

    templates = tune_scheduler.SUPPORTED_TEMPLATES
    specs = _specs(templates)
    every_other = {spec.name for spec in specs[::2]}
    measure, _ = _fake_measure(_refuse_default(every_other))
    selection = tune_scheduler._select_workloads(specs, templates, 8, measure, stage)
    incumbent = tune_scheduler._DefaultIncumbent(selection.tables, stage, templates)
    template_of = {t.spec.name: t.spec.template for t in selection.tables}
    assert selection.scored == collections.Counter(
        template_of[name] for name in incumbent.scored
    )
    assert sum(selection.scored.values()) == 8
    assert len(selection.tables) > 8
    if stage == "optimize":
        # A positive control: on some table the optimize stage's defaults select
        # another order than the full stage's, so the stage reached the selection.
        assert any(
            _stage_selection(table, "optimize") != _stage_selection(table, "full")
            for table in selection.tables
        )


def test_a_template_whose_workloads_run_out_leaves_the_comparison_incomplete() -> None:
    """A budget below the number of templates is refused. A template on none of whose
    workloads the default constants' order runs is measured to its last workload; no
    other template gets a second, and the defaults' incumbent, and so every search,
    refuses the tables as an incomplete comparison naming the template."""

    templates = tune_scheduler.SUPPORTED_TEMPLATES
    measure, _ = _fake_measure()
    with pytest.raises(tune_scheduler.TuningError, match="cannot give each"):
        tune_scheduler._select_workloads(
            _specs(templates), templates, 4, measure, "full"
        )
    specs = _specs(templates)
    lhs = [s.name for s in specs if s.template == "broadcast_lhs_vec"]
    measure, _ = _fake_measure(_refuse_default(set(lhs)))
    selection = tune_scheduler._select_workloads(specs, templates, 8, measure, "full")
    assert selection.attempted["broadcast_lhs_vec"] == len(lhs)
    assert selection.scored == {t: 1 for t in templates if t != "broadcast_lhs_vec"}
    for incomplete in (
        lambda: tune_scheduler._DefaultIncumbent(selection.tables, "full", templates),
        lambda: tune_scheduler._DefaultIncumbent(selection.tables, "full"),
        lambda: tune_scheduler._run_random_search(
            selection.tables, 1, 4, "full", templates
        ),
    ):
        with pytest.raises(tune_scheduler.IncompleteComparison) as info:
            incomplete()
        assert len(info.value.reasons) == 1, info.value.reasons
        assert "template 'broadcast_lhs_vec'" in info.value.reasons[0]
        assert f"of its {len(lhs)} measured" in info.value.reasons[0]
        assert lhs[0] in info.value.reasons[0]


def test_a_short_run_says_how_many_workloads_each_template_got(capsys) -> None:
    """Two workloads, both scored, for a budget of six: the selection keeps both, and
    the comparison is incomplete when it needs three scored workloads."""

    templates = ("spmm", "broadcast_lhs_vec")
    specs = [s for s in _specs(templates) if s.template == "spmm"][:1] + [
        s for s in _specs(templates) if s.template == "broadcast_lhs_vec"
    ][:1]
    measure, _ = _fake_measure()
    selection = tune_scheduler._select_workloads(specs, templates, 6, measure, "full")
    assert len(selection.tables) == 2
    tune_scheduler._DefaultIncumbent(
        selection.tables, "full", templates, minimum_scored=2
    )
    with pytest.raises(tune_scheduler.IncompleteComparison) as info:
        tune_scheduler._DefaultIncumbent(
            selection.tables, "full", templates, minimum_scored=3
        )
    assert info.value.reasons == (
        "2 workload(s) are scored, fewer than the 3 the comparison needs",
    )


class _NoWorker:
    """A stand-in for ``TuningWorker`` in a command-line run whose measurements are
    ``_fake_measure``'s: it starts no process."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self) -> "_NoWorker":
        return self

    def __exit__(self, *exception) -> None:
        pass

    def control(self) -> str:
        return "control"


def _run_main_with(monkeypatch, refused, *arguments) -> int:
    """``main`` with ``arguments``, every workload measured by ``_fake_measure``
    (``refused`` gives the orders the compiler refused) and no worker started."""

    measure, _ = _fake_measure(refused)
    monkeypatch.setattr(tune_scheduler, "TuningWorker", _NoWorker)
    monkeypatch.setattr(
        tune_scheduler,
        "_build_runtime_table_for_workload",
        lambda spec, benchmark_repeats, benchmark_warmup, seed, worker: measure(
            spec, seed
        ),
    )
    return tune_scheduler.main(list(arguments))


def _first_of_template(template, count=1):
    """For ``_fake_measure``: the compiler refused the default constants' order on the
    first ``count`` workloads of ``template`` measured (all of them when None)."""

    seen: list = []

    def refused(spec, default):
        if spec.template != template:
            return ()
        seen.append(spec.name)
        return (default,) if count is None or len(seen) <= count else ()

    return refused


_TWO_FAMILIES = (
    "--templates spmm broadcast_rhs_vec --workloads 2 --seed 4 --min-n 16 "
    "--max-n 16 --trials 1"
).split()


def test_the_command_line_measures_a_template_until_a_workload_is_scored(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SpMM and the right-hand vector broadcast with a budget of two: the default
    constants' order of the first broadcast workload was refused (another order ran),
    so the next broadcast workload is measured, and both templates are scored."""

    report = tmp_path / "report.json"
    status = _run_main_with(
        monkeypatch,
        _first_of_template("broadcast_rhs_vec"),
        *_TWO_FAMILIES,
        "--output-json",
        str(report),
    )
    payload = json.loads(report.read_text())
    template_of = {w["name"]: w["template"] for w in payload["workloads"]}
    assert sorted(template_of[name] for name in payload["scored_workloads"]) == [
        "broadcast_rhs_vec",
        "spmm",
    ]
    assert status == 0
    assert payload["status"] == "complete" and payload["incomplete_reasons"] == []
    assert payload["measured_workloads"] == {"spmm": 1, "broadcast_rhs_vec": 2}
    assert payload["scored_workload_counts"] == {"spmm": 1, "broadcast_rhs_vec": 1}
    unscored = payload["workloads"][1]
    assert unscored["template"] == "broadcast_rhs_vec"
    assert unscored["name"] not in payload["scored_workloads"]
    assert unscored["default_selected_failure"] == "jit_build_failed"
    assert payload["best_params"] is not None


def test_a_command_line_run_whose_template_runs_out_recommends_nothing(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """The default constants' order is refused on every broadcast workload: the run
    measures them all, runs no search, writes a report that recommends no constants and
    says why, and exits with status 3."""

    report = tmp_path / "report.json"
    status = _run_main_with(
        monkeypatch,
        _first_of_template("broadcast_rhs_vec", count=None),
        *_TWO_FAMILIES,
        "--output-json",
        str(report),
    )
    out = capsys.readouterr().out
    assert status == 3, status
    assert tune_scheduler.EXIT_INCOMPLETE == 3
    payload = json.loads(report.read_text())
    assert payload["status"] == "incomplete"
    assert len(payload["incomplete_reasons"]) == 1
    assert "template 'broadcast_rhs_vec'" in payload["incomplete_reasons"][0]
    assert payload["best_params"] is None and payload["best_is_default"] is None
    assert payload["best_score_mean_runtime_ratio"] is None
    assert payload["trials"] == 0 and "[trial" not in out
    assert payload["scored_workload_counts"] == {"spmm": 1, "broadcast_rhs_vec": 0}
    measured = payload["measured_workloads"]["broadcast_rhs_vec"]
    assert measured > 1 and len(payload["workloads"]) == measured + 1
    assert all(w["best_selected_perm"] is None for w in payload["workloads"])
    assert "no constants are recommended" in out


# --- Only the candidate's own C++ refused by the compiler is recorded (P2) ----------


def _build_error(step, exit_status, output, source_lines=((1, 100), (101, 200))):
    (preamble_first, preamble_last), *generated = source_lines
    return KernelBuildError(
        f"Error building kernel 'kernel_0':\n$ c++ -c main.cpp\n{output}",
        step=step,
        exit_status=exit_status,
        output=output,
        source_lines=source_lines,
        source_parts=(("preamble", preamble_first, preamble_last),)
        + tuple(("generated code", first, last) for first, last in generated),
    )


def _scatter_kernel_source() -> GeneratedSource:
    """A CSR product scattered into a dense result through a sparse workspace, whose
    kernel keeps a pool of workspaces: its source holds workspace_pool.h ahead of the
    function, and code generation records that header's lines."""

    i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
    c = TensorVar("C", fmt="dd", shape=(7, 5))
    a = TensorVar("A", fmt="ds", shape=(7, 6))
    b = TensorVar("B", fmt="ds", shape=(6, 5))
    w = Workspace(name="w", dim=1, dtype=torch.float32, dense=False)
    statement = ForAll(
        i,
        Where(
            producer=ForAll(
                k, ForAll(j, TensorAssign(w[j], a[i, k] * b[k, j], op=Operation.ADD))
            ),
            consumer=ForAll(j, TensorAssign(c[i, j], w[j])),
        ),
    )
    return LLIRLowerer().lower_generated_source(CINLowerer().lower_IndexStmt(statement))


_INJECTED = 'static_assert(sizeof(int) == 0, "an error placed here by the test");\n'


@pytest.mark.parametrize("where", ("packaged_header", "generated_function"))
def test_an_error_in_a_shared_header_is_not_the_candidate_s(
    where: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A compile error in workspace_pool.h, which every kernel with a workspace pool
    holds, stops the run; the same error in the kernel's own function is the
    candidate's. The build reports which lines of main.cpp are which."""

    from tests.test_scorch.generated_kernel_support import build_generated_kernel

    real = utils.packaged_header_text
    if where == "packaged_header":

        def broken(name: str) -> str:
            text = real(name)
            if name != "workspace_pool.h":
                return text
            guard = "#define SCORCH_WORKSPACE_POOL_H\n"
            assert guard in text
            return text.replace(guard, guard + _INJECTED, 1)

        monkeypatch.setattr(utils, "packaged_header_text", broken)
    source = _scatter_kernel_source()
    assert [name for name, _, _ in source.packaged_header_lines] == ["workspace_pool.h"]
    if where == "generated_function":
        text = source.text
        body = text.index("{\n", text.index("SCORCH_KERNEL_BODY void evaluate(")) + 2
        # The function follows its headers, so their lines are unchanged.
        source = GeneratedSource(
            text[:body] + _INJECTED + text[body:], source.packaged_header_lines
        )
    with pytest.raises(KernelBuildError) as built:
        build_generated_kernel(source, name=f"provenance_{where}_{os.getpid()}")
    error = built.value
    assert [origin for origin, _, _ in error.source_parts] == [
        "preamble",
        "packaged header workspace_pool.h",
        "generated code",
    ]
    assert error.source_parts[0][1:] == error.source_lines[0]
    assert error.source_parts[-1][2] == error.source_lines[-1][1]
    reason = tune_scheduler._compiler_refused_generated_code(error)
    if where == "packaged_header":
        assert reason is not None and "packaged header workspace_pool.h" in reason
        with pytest.raises(tune_scheduler.TuningError, match="workspace_pool.h"):
            tune_scheduler._candidate_failure(_spec("spmm"), ("i", "j", "k"), error)
    else:
        assert reason is None


_REFUSED_BUILD = _build_error(
    "compile",
    1,
    "main.cpp:120:5: error: use of undeclared identifier 'pA0'\n1 error generated.\n",
)


@pytest.mark.parametrize(
    "error, reason",
    (
        (_REFUSED_BUILD, None),
        (
            _build_error(
                "compile",
                1,
                "main.cpp: In function 'void evaluate()':\n"
                "main.cpp:150:3: error: \u2018pB0\u2019 was not declared in this scope\n",
            ),
            None,
        ),
        (
            _build_error(
                "compile",
                1,
                "".join(f"main.cpp:{120 + i}:3: error: x{i}\n" for i in range(20))
                + "fatal error: too many errors emitted, stopping now "
                "[-ferror-limit=]\n20 errors generated.\n",
            ),
            None,
        ),
        (
            _build_error("write", None, "[Errno 28] No space left on device"),
            "write step",
        ),
        (
            _build_error("compile", None, "[Errno 2] No such file or directory: 'c++'"),
            "did not exit with errors",
        ),
        (
            _build_error("compile", -9, ""),
            "did not exit with errors",
        ),
        (
            _build_error("compile", 1, "main.cpp:40:1: error: unknown type name 'x'\n"),
            "an error in the preamble",
        ),
        (
            _build_error(
                "compile", 1, "/usr/include/omp.h:3:10: fatal error: 'x.h' not found\n"
            ),
            "an error in",
        ),
        (
            _build_error(
                "compile",
                1,
                "error: unable to open output file 'main.o': 'No space left on "
                "device'\n1 error generated.\n",
            ),
            "no position",
        ),
        (
            _build_error(
                "compile",
                1,
                "main.cpp:120:5: error: x\nc++: fatal error: Killed signal terminated "
                "program cc1plus\n",
            ),
            "no position",
        ),
        (_build_error("compile", 1, "1 error generated.\n"), "no error"),
        (_build_error("link", 1, "ld: symbol(s) not found\n"), "link step"),
        (
            ScorchRuntimeError("bad interface", code="jit_kernel_interface_invalid"),
            "not a kernel build error",
        ),
    ),
)
def test_which_build_failures_are_the_candidate_s_c_plus_plus(error, reason) -> None:
    found = tune_scheduler._compiler_refused_generated_code(error)
    if reason is None:
        assert found is None
    else:
        assert found is not None and reason in found, found


@pytest.mark.parametrize(
    "error",
    (
        ScorchRuntimeError("other ABI version", code="jit_kernel_abi_mismatch"),
        ScorchRuntimeError("bad interface", code="jit_kernel_interface_invalid"),
        ScorchRuntimeError("cannot open", code="jit_extension_load_failed"),
        TypeError("evaluate(): incompatible function arguments"),
        _build_error("write", None, "[Errno 28] No space left on device"),
    ),
    ids=lambda error: getattr(error, "step", None)
    or getattr(error, "code", None)
    or type(error).__name__,
)
def test_only_a_refused_build_is_recorded_and_any_other_failure_stops_the_run(
    error: Exception, monkeypatch: pytest.MonkeyPatch, as_tuning_worker
) -> None:
    spec = _spec("broadcast_lhs_vec", n=8)
    dense = tune_scheduler._instantiate_dense_inputs(spec, seed=0)
    inputs = tune_scheduler._instantiate_inputs_for_spec(spec, seed=0)
    reference = tune_scheduler._reference_result(spec, dense)
    controls = []
    real_control = tune_scheduler._require_working_toolchain

    def counted_control():
        controls.append(real_control())
        return controls[-1]

    def failing(*args, **kwargs):
        raise raised

    monkeypatch.setattr(tune_scheduler, "_require_working_toolchain", counted_control)
    monkeypatch.setattr(tune_scheduler, "_run_candidate_once", failing)
    raised = _REFUSED_BUILD
    runtime, failure, kernel = tune_scheduler._measure_candidate(
        spec, inputs, reference, ("k", "j", "i"), repeats=1, warmup=1
    )
    assert runtime == float("inf") and kernel is None
    assert failure == tune_scheduler.CandidateFailure(
        code="jit_build_failed",
        detail="main.cpp:120:5: error: use of undeclared identifier 'pA0'",
    )
    # A new control kernel built after the refusal.
    assert len(controls) == 1

    raised = error
    with pytest.raises(tune_scheduler.TuningError, match="not the compiler") as info:
        tune_scheduler._measure_candidate(
            spec, inputs, reference, ("k", "j", "i"), repeats=1, warmup=1
        )
    assert info.value.__cause__ is error
    assert len(controls) == 1


@pytest.mark.parametrize(
    "injected",
    (
        utils._KernelBuildFailure(
            text="writing main.cpp\n[Errno 28] No space left on device",
            step="write",
            exit_status=None,
            output="[Errno 28] No space left on device",
        ),
        utils._KernelBuildFailure(
            text="cd staging && c++ -c main.cpp\n[Errno 2] No such file or directory",
            step="compile",
            exit_status=None,
            output="[Errno 2] No such file or directory",
        ),
    ),
    ids=("no_space_writing", "compiler_not_started"),
)
def test_a_build_that_could_not_run_stops_the_run_with_its_diagnostic(
    injected, tmp_path, monkeypatch: pytest.MonkeyPatch, as_tuning_worker
) -> None:
    """The control and one candidate are built and kept, then every
    new build fails to write its files (or to start the compiler). The run stops with
    the builder's own message, rather than penalizing the five other loop orders."""

    # Every build here is new: an empty extensions directory, and an empty in-process
    # library cache, which would otherwise serve a kernel another test built for this
    # template at another n (no extent is compiled in, so the two sources are one).
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    monkeypatch.setattr(utils, "_so_cache", {})
    spec = _spec("broadcast_rhs_vec", n=12)
    dense = tune_scheduler._instantiate_dense_inputs(spec, seed=0)
    inputs = tune_scheduler._instantiate_inputs_for_spec(spec, seed=0)
    reference = tune_scheduler._reference_result(spec, dense)
    tune_scheduler._require_working_toolchain()
    _, failure, kernel = tune_scheduler._measure_candidate(
        spec, inputs, reference, ("i", "k", "j"), repeats=1, warmup=0
    )
    assert failure is None and kernel is not None

    monkeypatch.setattr(
        utils, "_compile_generated_kernel", lambda *args, **kwargs: injected
    )
    # The kept candidate still runs: nothing is built for it.
    assert (
        tune_scheduler._measure_candidate(
            spec, inputs, reference, ("i", "k", "j"), repeats=1, warmup=0
        )[1]
        is None
    )
    with pytest.raises(tune_scheduler.TuningError) as info:
        tune_scheduler._measure_candidate(
            spec, inputs, reference, ("j", "i", "k"), repeats=1, warmup=0
        )
    assert injected.output in str(info.value)
    assert isinstance(info.value.__cause__, KernelBuildError)
    # The control builds afresh, so a kept control does not hide the failure either.
    with pytest.raises(tune_scheduler.TuningError, match="control kernel") as info:
        tune_scheduler._require_working_toolchain()
    assert injected.output in str(info.value)


def test_the_control_kernel_is_built_by_each_run_and_its_failure_stops_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tune_scheduler._require_working_toolchain()
    second = tune_scheduler._require_working_toolchain()
    assert first != second and os.path.isfile(first) and os.path.isfile(second)

    def failing(*args, **kwargs):
        raise _REFUSED_BUILD

    monkeypatch.setattr(tune_scheduler, "lower_and_exec_cin", failing)
    with pytest.raises(tune_scheduler.TuningError, match="control kernel"):
        tune_scheduler._require_working_toolchain()


def _run_cli(monkeypatch, report, *arguments):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tune_scheduler.py",
            *arguments,
            "--trials",
            "2",
            "--min-n",
            "16",
            "--max-n",
            "16",
            "--benchmark-repeats",
            "1",
            "--benchmark-warmup",
            "0",
            "--output-json",
            str(report),
        ],
    )
    caller = _caller_state()
    try:
        assert tune_scheduler.main() == 0
    finally:
        after = _caller_state()
        torch.set_num_threads(caller[0].count)
    # The run's thread count and kernel cache were the worker's alone.
    assert after == caller
    return json.loads(report.read_text())


def _caller_state():
    """This process's thread setting and kernel cache directory."""

    return (
        tune_scheduler._ThreadSetting.of_this_process(),
        os.environ.get("TORCH_EXTENSIONS_DIR"),
    )


def _host_processors() -> int:
    """The processors this process may run on, as OpenMP's omp_get_num_procs counts
    them: its CPU affinity where the system has one, else every processor."""

    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return int(os.cpu_count() or 1)


def _host_default_threads() -> int:
    """torch's thread count in a new process with this one's environment: the count a
    tuning worker starts with."""

    import subprocess

    out = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.get_num_threads())"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return int(out.split()[-1])


class _WorkerStarted(Exception):
    """Raised to end a run once its worker has started and built the control kernel."""


@pytest.mark.parametrize("count", ("host_default", "one"))
def test_the_worker_sets_the_thread_count_given_even_when_it_is_the_default(
    count, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--threads`` set to torch's own default count gives the worker that many torch
    threads and a setting scorch records, so no team scorch launches is wider: without
    the record, scorch's teams may use every processor. The caller is unchanged."""

    threads = _host_default_threads() if count == "host_default" else 1
    seen: list = []

    class RecordingWorker(tune_scheduler.TuningWorker):
        def start(self) -> None:
            super().start()
            seen.append(self.thread_setting())

    def stop(args, templates, worker):
        raise _WorkerStarted()

    monkeypatch.setattr(tune_scheduler, "TuningWorker", RecordingWorker)
    monkeypatch.setattr(tune_scheduler, "_measure_selection", stop)
    monkeypatch.setattr(
        sys,
        "argv",
        ["tune_scheduler.py", "--templates", "spmm", "--threads", str(threads)],
    )
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    caller = _caller_state()
    try:
        with pytest.raises(_WorkerStarted):
            tune_scheduler.main()
    finally:
        after = _caller_state()
        torch.set_num_threads(caller[0].count)
    assert after == caller
    assert seen == [
        tune_scheduler._ThreadSetting(
            count=threads, recorded=True, ceiling=min(threads, _host_processors())
        )
    ]


@pytest.mark.parametrize("caller_sets_it", (False, True), ids=("unset", "set"))
def test_the_worker_builds_in_the_directory_given_unless_the_caller_set_one(
    caller_sets_it, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given, callers = tmp_path / "given", tmp_path / "callers"
    if caller_sets_it:
        monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(callers))
    else:
        monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    caller = _caller_state()
    with tune_scheduler.TuningWorker(extensions_dir=str(given)) as worker:
        library = Path(worker.control()).resolve()
    expected = (callers if caller_sets_it else given).resolve()
    assert expected in library.parents, library
    assert _caller_state() == caller


def test_a_thread_count_below_one_is_refused_before_a_worker_starts() -> None:
    for count in (0, -2):
        with pytest.raises(ValueError, match="at least 1"):
            tune_scheduler.TuningWorker(threads=count)


@pytest.mark.parametrize(
    "arguments, refusal",
    (
        (("--templates", "all", "--workloads", "2"), "cannot give each"),
        (("--threads", "0", "--templates", "all", "--workloads", "2"), "--threads"),
        (
            ("--benchmark-repeats", "0", "--templates", "all", "--workloads", "2"),
            "--benchmark-repeats",
        ),
        (
            ("--benchmark-warmup", "-1", "--templates", "all", "--workloads", "2"),
            "--benchmark-warmup",
        ),
        (
            ("--torch-extensions-dir", "", "--templates", "all", "--workloads", "2"),
            "--torch-extensions-dir",
        ),
        (("--min-n", "0"), "dimension bounds"),
        (("--trials", "0"), "trials"),
        (("--templates", "no_such_template"), "Unknown templates"),
    ),
    ids=(
        "workloads",
        "threads",
        "benchmark_repeats",
        "benchmark_warmup",
        "torch_extensions_dir",
        "min_n",
        "trials",
        "templates",
    ),
)
def test_a_refused_argument_leaves_the_caller_as_it_was(
    arguments, refusal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``main`` refuses each invalid argument before it starts a worker or changes the
    calling process: its thread count (3 here, not the tuner's default of 1) and its
    unset ``TORCH_EXTENSIONS_DIR`` are as they were."""

    class NoWorker:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("a refused run started a tuning worker")

    monkeypatch.setattr(tune_scheduler, "TuningWorker", NoWorker)
    monkeypatch.setattr(sys, "argv", ["tune_scheduler.py", *arguments])
    monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        caller = _caller_state()
        with pytest.raises(ValueError, match=refusal):
            tune_scheduler.main()
        after = _caller_state()
    finally:
        torch.set_num_threads(previous)
    assert after == caller
    assert caller[0].count == 3 and caller[1] is None


def _require_every_template_scored(payload, templates, budget) -> None:
    """The report compares the constants on a scored workload of every template in
    ``templates``, ``budget`` in all, and its scored workloads are exactly the measured
    workloads on which the default constants' selected loop order has a runtime."""

    template_of = {w["name"]: w["template"] for w in payload["workloads"]}
    scored = collections.Counter(template_of[n] for n in payload["scored_workloads"])
    assert set(scored) == set(templates), payload["scored_workloads"]
    assert payload["status"] == "complete", payload["incomplete_reasons"]
    assert payload["scored_workload_counts"] == {t: scored[t] for t in templates}
    assert sum(scored.values()) == budget
    assert payload["scored_workloads"] == [
        w["name"] for w in payload["workloads"] if w["default_selected_failure"] is None
    ]
    for template in templates:
        assert payload["measured_workloads"][template] >= scored[template]
    assert len(payload["workloads"]) == sum(payload["measured_workloads"].values())


def test_the_tuner_runs_end_to_end_on_a_non_matmul_template(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One non-matmul template, from the command line to the report: a run an earlier
    version of the tuner did not finish."""

    payload = _run_cli(
        monkeypatch,
        tmp_path / "report.json",
        "--templates",
        "broadcast_rhs_vec",
        "--workloads",
        "2",
    )
    _require_every_template_scored(payload, ("broadcast_rhs_vec",), 2)
    for workload in payload["workloads"]:
        assert workload["template"] == "broadcast_rhs_vec"
        assert len(workload["finite_perms"]) + len(workload["failed_perms"]) == 6
        if workload["finite_perms"]:
            assert workload["oracle_runtime_sec"] > 0.0
        else:
            assert workload["oracle_runtime_sec"] is None
        assert sorted(map(tuple, workload["finite_perms"])) == sorted(
            tuple(kernel["perm"]) for kernel in workload["kernels"]
        )
    for failure in payload["candidate_failures"]:
        assert failure["code"] == "jit_build_failed" and "error:" in failure["detail"]


@pytest.mark.parametrize(
    "templates, seed",
    ((("spmm", "broadcast_lhs_vec"), "0"), (("spmm", "broadcast_rhs_vec"), "4")),
)
def test_the_command_line_measures_each_requested_family(
    templates, seed, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two families and a budget of two give one scored workload each (an earlier
    version of the tuner gave both to the canonical SpMM workloads, and a later one
    counted a workload on which the default constants' order failed, which the mean
    then left out)."""

    payload = _run_cli(
        monkeypatch,
        tmp_path / "report.json",
        "--templates",
        *templates,
        "--workloads",
        "2",
        "--seed",
        seed,
    )
    _require_every_template_scored(payload, templates, 2)
    with pytest.raises(ValueError, match="cannot give each"):
        _run_cli(
            monkeypatch,
            tmp_path / "short.json",
            "--templates",
            "all",
            "--workloads",
            "4",
        )
