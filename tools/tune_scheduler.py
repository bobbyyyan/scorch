#!/usr/bin/env python3
"""
Tune scheduler cost-model constants against measured kernel runtimes.

This harness intentionally generates workloads with different tensor mode orders
and expression templates so loop-order choices are not always fixed by
constraints.

Every candidate loop order runs through the path a user's call takes: ``spmm`` and
``spgemm`` through ``scorch.matmul``, the other templates through
``scorch._core.ops.lower_and_exec_cin`` (the production kernel builder, loader and argument
binding). Each runtime is the kernel's own (its record in ``scorch.timing()``). Every
call's result, each warmup and each timed call, is checked against a float64
reference after the call returns, outside the kernel's timed interval, within the
float32 rounding bound of ``_require_close``; one wrong result stops the run, so no
time of a wrong result enters a median.

Every kernel call runs in a worker process (``TuningWorker``), started for the run with
the caller's thread setting: forcing the selector and emptying the dispatch cache
change state every thread of a process shares, so they are done only in a tuning worker
(``_require_tuning_worker``), and the calling process's scheduler, dispatch cache and
calls are untouched. Two runs at once use two workers. The worker records which phase
it is in (``_WorkerPhase``) in memory it shares with the caller. A candidate whose call
through the production path ends the worker with a fault signal (``_FAULT_SIGNALS``:
SIGSEGV, SIGBUS, SIGILL, SIGTRAP, SIGFPE, SIGABRT) is recorded as a crash
(``CANDIDATE_CRASHED``) and the worker is started again. Any other end of the worker (a
signal sent from outside, such as SIGTERM, SIGKILL or SIGINT; a fault outside a
candidate's call; an exit) leaves the measurement incomplete, and the run stops with the
request, the phase and the signal or exit status (``_WorkerEnded``). SIGINT ends the
worker as a signal, however early it arrives, so the run reports it by name
(``_end_on_interrupt``); Ctrl-C at a terminal reaches the caller too, which stops with
``KeyboardInterrupt`` and stops and reaps the worker. Starting a worker leaves the
calling thread's signal mask, and the signals pending for it or for the process, as they
were (``_start_in_new_thread``).

For ``matmul`` the candidate is the order the loop-order selector returns
(``_force_select_loop_order``): the rest of the compile then decides as it does for the
order it chose itself, so the kernel timed is the one production builds for that order.
(A ``Schedule`` naming only the loop order is not that kernel: it requests no tiles, and
the compiler then tiles nothing, where it tiles ``k`` of a CSR times dense product it
schedules itself.) The einsum dispatch cache keys on the call, not on the selector's
answer, so in the worker it is emptied before each candidate's first call, which must
schedule, and the entries it held before the candidate are put back after it, and only
those. Every timed call reports the kernel library it ran (its record's ``path``), and
all of a candidate's calls must name the one its
first call built. The order recorded for a candidate is the loop order of the statement
sent to lowering, which must be the candidate's. Two orders that build one kernel are
recorded as equivalent. Production's own call, with no order forced, must run the kernel
of the order its selector chose.

The cost model is scored on the statement production's selector receives: for
``matmul``, the one its own call passes (operand shapes and mode orders included); for
the other templates, the candidate statement with its operands' shapes. A set of
constants scores, on each workload, the runtime of the loop order it selects over the
fastest order's. A selected order with no runtime (its build refused, its kernel
crashed, or not measured) gets no number in its place: constants whose selected order
has no runtime on a workload where the defaults' selected order has one are never
reported, however fast their other selections are, and constants are compared by their
mean ratio over the scored workloads, those where the defaults' selected order has a
runtime (``_scored_workloads``, ``_DefaultIncumbent``). On every measured workload,
scored or not, a replacement's selected order must also do at least as well as the
defaults' in the order of what an application gets (``_OrderOutcome``): the kernel ran
and matched the reference, before the compiler refused the C++ (an error the
application can catch), before the kernel ended the process. Constants whose order
crashes where the defaults' order is only refused are never reported, though that
workload has no runtime to compare (``_no_worse_than``).

A control kernel is built and run first, under a name no earlier build had, so the
compiler and linker run; if it fails, the run stops. After it, a candidate may fail in
two ways without stopping the run: its kernel crashes (above), or the compiler refuses
the candidate's own C++: the compile step exited with errors, every one of them in the
generated code, and a new control kernel then builds
(``_compiler_refused_generated_code``). The candidate keeps no runtime, and the failure
is printed with the compiler's first error and written to the report. Any other error (a
file that could not be written, a program that could not start, an error in the
preamble, a failed link, a refused schedule) or a wrong result stops the run
(``TuningError``).

``--workloads`` counts scored workloads. Each requested template is given one scored
workload before any template gets a second (``_select_workloads``, by the rule the mean
uses): a workload on which the defaults' selected order has no runtime is kept in the
report, and the template's next workload is measured. ``--workloads`` below the number
of templates is refused, and a run that scores fewer workloads than requested says how
many each template got. When a template's workloads run out before one is scored, or
fewer than half the requested workloads are scored, the comparison is incomplete
(``IncompleteComparison``): no constants are recommended, since one set of constants
serves every template and none was compared on that template's workloads; the report
says why, and the run exits with status ``EXIT_INCOMPLETE`` (3), apart from a finished
run (0) and an error (1, an uncaught exception).
Every argument is checked before the run starts. The worker builds and caches kernels in
``TORCH_EXTENSIONS_DIR`` when it is set, else in ``--torch-extensions-dir``, and sets
``--threads`` for torch and for scorch's own teams (``scorch.set_num_threads``), even
when it is the default count; the calling process's thread setting and environment are
not changed.

Example:
  TORCH_EXTENSIONS_DIR=/tmp/torch_extensions \
  conda run -n scorch python tools/tune_scheduler.py \
    --method random --trials 40 --workloads 8 --benchmark-repeats 3 \
    --output-json /tmp/scheduler_tuning.json
"""

from __future__ import annotations

import _thread
import argparse
import collections
import contextlib
import copy
import dataclasses
import enum
import functools
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import random
import re
import signal
import statistics
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from multiprocessing import resource_tracker
from pathlib import Path
from typing import (
    Any,
    Callable,
    Counter,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    cast,
)

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scorch import STensor
import scorch
from scorch._core.compiler.cin import (
    ForAll,
    IndexStmt,
    IndexVar,
    Operation,
    TensorAssign,
    TensorVar,
    Where,
)
from scorch._core.compiler.scheduler import Scheduler, _CostModelConstants
from scorch.exceptions import KernelBuildError, defect_code
from scorch._core import ops as scorch_ops
from scorch._core.ops import lower_and_exec_cin

LOOP_VARS: Tuple[str, str, str] = ("i", "j", "k")
LOOP_PERMUTATIONS: Tuple[Tuple[str, str, str], ...] = tuple(
    itertools.permutations(LOOP_VARS)
)

SUPPORTED_TEMPLATES: Tuple[str, ...] = (
    "spmm",
    "spgemm",
    "spmm_transposed_rhs",
    "broadcast_rhs_vec",
    "broadcast_lhs_vec",
)
DEFAULT_TEMPLATES: Tuple[str, ...] = (
    "spmm",
    "spgemm",
    "broadcast_rhs_vec",
    "broadcast_lhs_vec",
)
MODE_ORDERS_2D: Tuple[Tuple[int, int], ...] = ((0, 1), (1, 0))

# Templates timed through scorch.matmul; the others through lower_and_exec_cin.
MATMUL_TEMPLATES = frozenset({"spmm", "spgemm"})

# The one failure a candidate loop order may have without stopping the run: the
# compiler refused the C++ the shipped lowering emitted for it, a code generation
# defect in that candidate (_compiler_refused_generated_code says which build failures
# are that). The control kernel (_require_working_toolchain) builds afresh before any
# candidate and after each such failure, so a toolchain that builds nothing stops the
# run instead of failing every candidate this way.
CANDIDATE_FAILURE_CODES = frozenset({"jit_build_failed"})
# A candidate whose call through the production path ended the worker process with a
# fault signal (a kernel that crashed): recorded as its failure, and the worker is started
# again, where the control kernel must build and run before the run goes on
# (``_measure_workload``).
CANDIDATE_CRASHED = "candidate_crashed"
# The signals a process receives from a fault in the code it runs: an invalid memory
# access (SIGSEGV, SIGBUS), an illegal instruction (SIGILL), a trap instruction (SIGTRAP;
# clang emits ``brk`` for ``__builtin_trap`` on AArch64), an arithmetic fault (SIGFPE),
# and ``abort()`` (SIGABRT). Only one of these, raised while the worker is in a
# candidate's call, is counted as that candidate's crash. A signal such as SIGTERM,
# SIGKILL or SIGINT is sent from outside the process (a user, a batch scheduler, the
# out-of-memory killer) and says nothing about the candidate, and a fault outside the
# candidate's call is not in the candidate's code; either leaves the measurement
# incomplete. A fault signal sent from outside during a candidate's call cannot be told
# from a fault: the exit status gives the signal, not its origin.
_FAULT_SIGNALS = frozenset(
    {
        signal.SIGSEGV,
        signal.SIGBUS,
        signal.SIGILL,
        signal.SIGTRAP,
        signal.SIGFPE,
        signal.SIGABRT,
    }
)

# A compiler message's error at a source position: ``<file>:<line>:<column>: error:``
# (clang and GCC both; ``fatal error:`` too).
_LOCATED_ERROR = re.compile(
    r"^(?P<file>\S+?):(?P<line>\d+):(?P<column>\d+): (?:fatal )?error: "
)
# The one error line clang writes with no position when the code it compiles has many
# errors; every other unlocated error (a driver that could not run a program, an output
# file it could not open, a back end that failed) is not the candidate's C++.
_ERROR_LIMIT_LINE = "fatal error: too many errors emitted, stopping now"

# The unit roundoff of float32 and of float64 (Higham, Accuracy and Stability of
# Numerical Algorithms, 2nd ed., section 2.1).
FLOAT32_UNIT_ROUNDOFF = 2.0**-24
FLOAT64_UNIT_ROUNDOFF = 2.0**-53


class TuningError(RuntimeError):
    """A failure that stops the run: the control kernel did not build or run, a
    candidate failed other than by a refused build, a result differed from the float64
    reference, or (``IncompleteComparison``) the measurements cannot support a comparison
    for every requested template."""


# The exit status of a run whose comparison is incomplete (``IncompleteComparison``),
# which recommends no constants: apart from 0, a run that finished, and 1, a run an
# uncaught exception ended (argparse refuses a command line it cannot parse with 2).
EXIT_INCOMPLETE = 3


# Whether this process is a tuning worker (``_worker_main`` sets it): the one process
# whose scheduler and einsum dispatch cache the tuner changes. Forcing the selector or
# emptying the cache in any other process would change the calls its other threads make
# meanwhile, and the entries they add.
_IN_TUNING_WORKER = False

# Called in each candidate call, after its loop order is forced and right before the
# call (the worker is not yet in the phase ``CANDIDATE_CALL``), with the workload, the
# loop order and whether it is the candidate's first call. None except where a test sets
# it in a worker (``TuningWorker``'s ``setup``) to hold the worker there or end it.
_candidate_call_hook: Optional[Callable[["WorkloadSpec", Tuple[str, ...], bool], None]]
_candidate_call_hook = None


class _WorkerPhase(enum.IntEnum):
    """What a tuning worker is doing, recorded where the process that started it can read
    it after the worker has ended (``TuningWorker``): only a fault signal in the phase
    ``CANDIDATE_CALL`` is counted as the candidate's crash (``_FAULT_SIGNALS``)."""

    # Taking the thread setting and running the worker's ``setup``.
    STARTING = 0
    # Waiting for the next request.
    WAITING = 1
    # Serving a request outside a candidate's calls: building the operands, the control
    # kernel, production's own call, sending the reply.
    SERVING = 2
    # Before a candidate's call: forcing its loop order or building its statement,
    # emptying the dispatch cache.
    BEFORE_CANDIDATE_CALL = 3
    # In a candidate's call through the production path (``scorch.matmul`` or
    # ``lower_and_exec_cin``), which on the candidate's first call also builds and
    # loads its kernel.
    CANDIDATE_CALL = 4
    # After a candidate's call returned or raised: checking its result and kernel.
    AFTER_CANDIDATE_CALL = 5


# In a tuning worker, the memory it shares with the process that started it: three
# integers, the phase (``_WorkerPhase``), and the number of the candidate's call (from 1)
# and the candidate's number of calls, both 0 outside a candidate's calls. None in every
# other process.
_worker_phase: Optional[Any] = None


def _record_phase(phase: _WorkerPhase, call: Optional[Tuple[int, int]] = None) -> None:
    """Record ``phase`` in a tuning worker, with ``call`` (the call's number and the
    number of calls) when given: at most three stores to shared memory and no system
    call, made outside every kernel's timed interval. Nothing in any other process."""

    state = _worker_phase
    if state is None:
        return
    if call is not None:
        state[1], state[2] = call
    state[0] = int(phase)


def _phase_description(phase: int, call: int, calls: int) -> str:
    """``phase`` (a ``_WorkerPhase`` value, as read from the shared memory) in words."""

    try:
        known = _WorkerPhase(phase)
    except ValueError:
        return f"in an unknown phase ({phase})"
    descriptions = {
        _WorkerPhase.STARTING: "starting (taking the thread setting, running its setup)",
        _WorkerPhase.WAITING: "waiting for a request",
        _WorkerPhase.SERVING: "serving the request, outside a candidate's calls",
        _WorkerPhase.BEFORE_CANDIDATE_CALL: (
            f"before the candidate's call {call} of {calls} (setting up its loop order)"
        ),
        _WorkerPhase.CANDIDATE_CALL: (
            f"in the candidate's call {call} of {calls} through the production path "
            "(the first call builds and loads the kernel)"
        ),
        _WorkerPhase.AFTER_CANDIDATE_CALL: (
            f"after the candidate's call {call} of {calls} (checking its result)"
        ),
    }
    return descriptions[known]


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def _require_tuning_worker(what: str) -> None:
    if not _IN_TUNING_WORKER:
        raise TuningError(
            f"{what} changes state that every thread of a process shares, so it runs "
            "only in a tuning worker process (TuningWorker)"
        )


@dataclass(frozen=True)
class CandidateFailure:
    """Why a candidate loop order has no runtime: the structured code of its error and
    the error's most specific line (for a refused build, the compiler's first error)."""

    code: str
    detail: str


@dataclass(frozen=True)
class InputTensorSpec:
    name: str
    rank: int
    fmt: str
    zero_frac: float
    mode_order: Tuple[int, ...]


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    template: str
    n: int
    fmt_out: str
    output_mode_order: Tuple[int, int]
    inputs: Tuple[InputTensorSpec, ...]


@dataclass(frozen=True)
class CandidateKernel:
    """The kernel every timed call of a candidate ran: its library's path and SHA-256,
    the loop order the compile scheduled when its first call built it, and the loop
    nest of each statement it sent to lowering (``_loop_nest``; two for a kernel with
    a register-block arm)."""

    path: str
    sha256: str
    lowered_order: Tuple[str, ...]
    lowered_nests: Tuple[Tuple[str, ...], ...] = ()


@dataclass
class WorkloadRuntimeTable:
    spec: WorkloadSpec
    # The statement production's loop-order selector receives for this workload
    # (_production_scheduling); the cost model is scored on it.
    scheduling_input: IndexStmt
    # Each measured loop order's median kernel runtime in seconds, and ``inf`` for an
    # order that has none, whose failure is in ``failures``. Scoring reads the failure,
    # never a number, for such an order (``_score_params``).
    candidate_runtimes: Dict[Tuple[str, str, str], float]
    # The fastest loop order and its runtime; both None when no loop order has a
    # runtime (every measured order failed), a workload that is never scored but whose
    # failures stay in the report.
    oracle_perm: Optional[Tuple[str, str, str]]
    oracle_runtime: Optional[float]
    failures: Dict[Tuple[str, str, str], CandidateFailure] = dataclasses.field(
        default_factory=dict
    )
    # The order production chooses with the default constants.
    production_perm: Optional[Tuple[str, ...]] = None
    kernels: Dict[Tuple[str, str, str], CandidateKernel] = dataclasses.field(
        default_factory=dict
    )
    # Loop orders whose timed calls ran one kernel, each group in LOOP_PERMUTATIONS order.
    equivalent_perms: List[Tuple[Tuple[str, str, str], ...]] = dataclasses.field(
        default_factory=list
    )


# Why a selected loop order has no runtime when the runtime table has no measurement of
# it (the table was measured for some loop orders only).
NOT_MEASURED = "not_measured"


class _OrderOutcome(enum.IntEnum):
    """What an application gets from the loop order a set of constants selects on a
    workload, worst first: the kernel ended the process (``CANDIDATE_CRASHED``), the
    compiler refused the order's C++ (``CANDIDATE_FAILURE_CODES``), an error the
    application can catch and recover from, or the kernel ran and its result matched
    the float64 reference."""

    CRASHED = 0
    REFUSED = 1
    RAN = 2


@dataclass(frozen=True)
class SelectionOutcome:
    """The loop order a set of cost constants selects on each runtime table
    (``selected``, by workload name), and how each selected order did: its runtime over
    the fastest order's (``ratios``) when it has a runtime, else why it has none
    (``no_runtime``: the code of its failure, a refused build or a crash, or
    ``NOT_MEASURED``). No number stands in for an order that has no runtime."""

    selected: Dict[str, Tuple[str, ...]]
    ratios: Dict[str, float]
    no_runtime: Dict[str, str]

    def mean_ratio(self, workloads: Sequence[str]) -> float:
        """The mean ratio over ``workloads``: infinite when the selected order has no
        runtime on one of them."""

        if not workloads:
            raise ValueError("a mean ratio needs at least one workload")
        if any(name in self.no_runtime for name in workloads):
            return math.inf
        return math.fsum(self.ratios[name] for name in workloads) / len(workloads)

    def outcome(self, name: str) -> Optional[_OrderOutcome]:
        """How the order selected on workload ``name`` did (``_OrderOutcome``), or None
        when that is not known: the order was not measured there, or failed in a way
        the tuner does not record as a refused build or a crash."""

        if name in self.ratios:
            return _OrderOutcome.RAN
        code = self.no_runtime[name]
        if code == CANDIDATE_CRASHED:
            return _OrderOutcome.CRASHED
        if code in CANDIDATE_FAILURE_CODES:
            return _OrderOutcome.REFUSED
        return None

    def describe(self, name: str) -> str:
        """The order selected on workload ``name`` and how it did, in words."""

        how = "ran" if name in self.ratios else self.no_runtime[name]
        return f"{self.selected[name]} {how}"


def _no_worse_than(
    challenger: SelectionOutcome, default: SelectionOutcome, name: str
) -> bool:
    """Whether the order ``challenger`` selects on workload ``name`` is known to do at
    least as well as the order ``default`` selects there: it is the same order, or its
    outcome is not below the defaults' in ``_OrderOutcome``'s order (a crash where the
    defaults' order was refused or ran, or a refused build where it ran, is worse).

    An outcome that is not known (``SelectionOutcome.outcome`` is None) may be anything
    from a crash to a run: a challenger's unknown outcome is no worse only than a
    crash, and a challenger is no worse than the defaults' unknown outcome only when
    its order ran."""

    if challenger.selected[name] == default.selected[name]:
        return True
    lowest = challenger.outcome(name)
    highest = default.outcome(name)
    return (_OrderOutcome.CRASHED if lowest is None else lowest) >= (
        _OrderOutcome.RAN if highest is None else highest
    )


def _scored_workloads(default: SelectionOutcome) -> Tuple[str, ...]:
    """The workloads constants are compared on, given what the default constants select
    (``default``): those where the defaults' selected loop order has a runtime. The one
    rule for it, read both by the objective's mean (``_DefaultIncumbent``) and by the
    choice of the next workload to measure (``_select_workloads``), so the workloads a
    run counts for a template are the workloads it scores."""

    return tuple(name for name in default.selected if name not in default.no_runtime)


class IncompleteComparison(TuningError):
    """The measured workloads cannot support a comparison of constants for every
    requested template (``_DefaultIncumbent``), for the ``reasons`` given. ``default``
    is what the default constants select on each measured workload, and ``scored`` the
    workloads where their selected loop order has a runtime. No constants are
    recommended: one set of constants serves every template, and constants compared
    without a template's workloads carry no evidence for that template."""

    def __init__(
        self,
        reasons: Sequence[str],
        default: SelectionOutcome,
        scored: Tuple[str, ...],
    ) -> None:
        self.reasons = tuple(reasons)
        self.default = default
        self.scored = scored
        super().__init__(
            "the comparison is incomplete, so no constants are recommended: "
            + "; ".join(self.reasons)
        )


@dataclass
class TuneResult:
    """A search's best constants, never worse on the runtime tables than the defaults:
    the defaults are the incumbent, replaced only by constants that rank before them
    (``_DefaultIncumbent``). ``best`` and ``default`` are what each set of constants
    selects and how it did; ``scored_workloads`` are the workloads they are compared on,
    those where the defaults' selected loop order has a runtime. ``best_is_default``
    when no constants ranked before the defaults."""

    best_params: _CostModelConstants
    method: str
    trials: int
    best: SelectionOutcome
    default: SelectionOutcome
    scored_workloads: Tuple[str, ...]
    best_is_default: bool

    @property
    def best_score(self) -> float:
        """The best constants' mean selected-to-fastest runtime ratio over the scored
        workloads."""

        return self.best.mean_ratio(self.scored_workloads)

    @property
    def default_score(self) -> float:
        """The defaults' mean selected-to-fastest runtime ratio over the scored
        workloads."""

        return self.default.mean_ratio(self.scored_workloads)


def _is_dense_format(rank: int, fmt: str) -> bool:
    return (rank == 1 and fmt == "d") or (rank == 2 and fmt == "dd")


def _normalize_templates(raw_templates: Sequence[str]) -> Tuple[str, ...]:
    tokens: List[str] = []
    for raw in raw_templates:
        for token in raw.split(","):
            stripped = token.strip()
            if stripped:
                tokens.append(stripped)

    if not tokens:
        return DEFAULT_TEMPLATES

    if "all" in tokens:
        return SUPPORTED_TEMPLATES

    invalid = [token for token in tokens if token not in SUPPORTED_TEMPLATES]
    if invalid:
        raise ValueError(
            f"Unknown templates: {invalid}. Supported templates: {list(SUPPORTED_TEMPLATES)}"
        )

    # Preserve order while dropping duplicates.
    return tuple(dict.fromkeys(tokens))


def _make_dense_tensor(
    n: int,
    rank: int,
    zero_fraction: float,
    generator: torch.Generator,
) -> torch.Tensor:
    # Signed entries, uniform in [-1, 1), so the sums the kernels compute cancel.
    if rank == 1:
        tensor = torch.rand((n,), generator=generator, dtype=torch.float32)
    elif rank == 2:
        tensor = torch.rand((n, n), generator=generator, dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported rank: {rank}")
    tensor = tensor * 2.0 - 1.0

    if zero_fraction <= 0.0:
        return tensor

    mask = (
        torch.rand(tensor.shape, generator=generator, dtype=torch.float32)
        > zero_fraction
    )
    return tensor * mask


def _to_stensor(tensor: torch.Tensor, spec: InputTensorSpec) -> STensor:
    mode_order = list(spec.mode_order) if spec.rank == 2 else [0]
    stensor = STensor.from_torch(tensor, name=spec.name, mode_order=mode_order)
    if _is_dense_format(spec.rank, spec.fmt):
        return stensor
    return stensor.to_sparse(spec.fmt)


def _build_workload_cin(
    spec: WorkloadSpec, loop_order: Sequence[str], with_shapes: bool = False
) -> ForAll:
    """The workload's statement with its loops in ``loop_order``. ``with_shapes`` gives
    every tensor its extents in storage order, as production declares its operands
    before it selects a loop order (``ops.einsum``); without them the selector assumes
    ``default_dim_size`` for each."""

    i = IndexVar("i")
    j = IndexVar("j")
    k = IndexVar("k")
    ivars = {"i": i, "j": j, "k": k}

    def shape(rank: int) -> Optional[Tuple[int, ...]]:
        # Every operand is n wide in each mode, so its storage order keeps the extents.
        return (spec.n,) * rank if with_shapes else None

    C = TensorVar(
        "C", fmt=spec.fmt_out, shape=shape(2), mode_order=list(spec.output_mode_order)
    )
    tensor_vars = {
        inp.name: TensorVar(
            inp.name,
            fmt=inp.fmt,
            shape=shape(inp.rank),
            mode_order=list(inp.mode_order),
        )
        for inp in spec.inputs
    }

    if spec.template in {"spmm", "spgemm"}:
        # C[i,k] += A[i,j] * B[j,k]
        rhs = tensor_vars["A"][i, j] * tensor_vars["B"][j, k]
    elif spec.template == "spmm_transposed_rhs":
        # C[i,k] += A[i,j] * B[k,j]
        rhs = tensor_vars["A"][i, j] * tensor_vars["B"][k, j]
    elif spec.template == "broadcast_rhs_vec":
        # C[i,k] += A[i,j] * b[j]
        rhs = tensor_vars["A"][i, j] * tensor_vars["b"][j]
    elif spec.template == "broadcast_lhs_vec":
        # C[i,k] += a[i] * B[j,k]
        rhs = tensor_vars["a"][i] * tensor_vars["B"][j, k]
    else:
        raise ValueError(f"Unknown template: {spec.template}")

    stmt = TensorAssign(C[i, k], rhs, op=Operation.ADD)
    for loop_var in reversed(loop_order):
        stmt = ForAll(ivars[loop_var], stmt)
    assert isinstance(stmt, ForAll)
    return stmt


def _candidate_cin(spec: WorkloadSpec, loop_order: Sequence[str]) -> IndexStmt:
    """The statement a candidate loop order runs: the workload's loop nest in that
    order, with the scheduler's workspace where the scheduler would insert one."""

    cin_stmt: IndexStmt = _build_workload_cin(spec, loop_order=loop_order)
    loop_order_vars, _ = Scheduler._extract_loop_chain(cin_stmt)
    if Scheduler.should_insert_workspace(cin_stmt, loop_order_vars):
        cin_stmt = Scheduler.insert_workspace(cin_stmt, allow_dense=True)
    return cin_stmt


@dataclass(frozen=True)
class Reference:
    """A workload's result computed in float64 from its float32 inputs (``value``), and
    the same computation on the inputs' absolute values (``magnitude``): each entry's
    sum of the absolute values of its products, which bounds the rounding error of any
    float32 evaluation of that entry (``_require_close``)."""

    value: torch.Tensor
    magnitude: torch.Tensor


def _reference_result(
    spec: WorkloadSpec, dense_inputs: Sequence[torch.Tensor]
) -> Reference:
    """The workload's ``Reference``, computed from its logical (dense) inputs."""

    operands = [tensor.double() for tensor in dense_inputs]
    return Reference(
        _workload_result(spec, operands),
        _workload_result(spec, [operand.abs() for operand in operands]),
    )


def _workload_result(
    spec: WorkloadSpec, operands: Sequence[torch.Tensor]
) -> torch.Tensor:
    if spec.template in MATMUL_TEMPLATES:
        a, b = operands
        return a @ b  # C[i,k] = A[i,j] B[j,k]
    if spec.template == "spmm_transposed_rhs":
        a, b = operands
        return a @ b.T  # C[i,k] = A[i,j] B[k,j]
    if spec.template == "broadcast_rhs_vec":
        a, b = operands
        return (a @ b).unsqueeze(1).expand(spec.n, spec.n)  # C[i,k] = A[i,j] b[j]
    if spec.template == "broadcast_lhs_vec":
        a, b = operands
        return a.unsqueeze(1) * b.sum(0).unsqueeze(0)  # C[i,k] = a[i] B[j,k]
    raise ValueError(f"Unknown template: {spec.template}")


def _gamma(terms: int, unit_roundoff: float) -> float:
    rounding = terms * unit_roundoff
    return rounding / (1.0 - rounding)


def _require_close(
    result: torch.Tensor, reference: Reference, terms: int, what: str
) -> None:
    """Refuse a float32 ``result`` that is not ``reference.value`` to within float32
    rounding.

    Each entry is a sum of at most ``terms`` products of float32 inputs. In any
    summation order, its float32 value differs from the exact sum by at most
    gamma(terms) = terms*u / (1 - terms*u) times the sum of the products' absolute
    values (Higham, section 3.1, the bound for inner products; the products' own
    rounding is counted), with u float32's unit roundoff; the float64 reference differs
    from it by at most the same with float64's. ``reference.magnitude`` is that sum
    computed in float64 from nonnegative terms, so at least (1 - gamma64) times the
    exact one. A sum of signed terms can cancel: the bound is relative to the
    magnitude, not to the value. An entry whose terms are all zero must be exactly zero.
    """

    if result.layout != torch.strided:
        result = result.to_dense()
    if tuple(result.shape) != tuple(reference.value.shape):
        raise TuningError(
            f"{what}: result shape {tuple(result.shape)}, "
            f"expected {tuple(reference.value.shape)}"
        )
    gamma64 = _gamma(terms, FLOAT64_UNIT_ROUNDOFF)
    scale = (_gamma(terms, FLOAT32_UNIT_ROUNDOFF) + gamma64) / (1.0 - gamma64)
    error = (result.double() - reference.value).abs()
    bound = scale * reference.magnitude
    if not bool(torch.isfinite(result).all()) or not bool((error <= bound).all()):
        worst = int(torch.argmax(error - bound))
        raise TuningError(
            f"{what}: result differs from the float64 reference by "
            f"{error.flatten()[worst].item():.6g} at flat index {worst}, where float32 "
            f"rounding allows at most {bound.flatten()[worst].item():.6g}"
        )


def _require_working_toolchain() -> str:
    """Build and run a control kernel, a CSR matrix times a dense vector, through the
    path the non-matmul candidates take, check its result, and return its library.

    The matrix has a name no earlier build had, which the kernel's source carries, so
    the build writes its files and runs the compiler and the linker: a kernel kept from
    an earlier run would pass without them. If it fails, no candidate can be measured,
    so the run stops. After it has passed, a candidate's refused build can be that
    candidate's C++ (``_compiler_refused_generated_code``).
    """

    what = "the control kernel (a CSR matrix times a dense vector)"
    n = 8
    generator = torch.Generator().manual_seed(0)
    matrix = _make_dense_tensor(n, 2, 0.5, generator)
    vector = _make_dense_tensor(n, 1, 0.0, generator)
    i, j = IndexVar("i"), IndexVar("j")
    a = TensorVar(f"control_{uuid.uuid4().hex}", fmt="ds")
    x, y = TensorVar("x", fmt="d"), TensorVar("y", fmt="d")
    statement = ForAll(
        i, ForAll(j, TensorAssign(y[i], a[i, j] * x[j], op=Operation.ADD))
    )
    operands = (STensor.from_torch(matrix).to_sparse("ds"), STensor.from_torch(vector))
    started = time.time()
    try:
        with scorch.timing() as kernels:
            result = lower_and_exec_cin(statement, (n,), *operands)
    except Exception as error:
        raise TuningError(
            f"{what} did not build or run, so no candidate can be measured: "
            f"{type(error).__name__} (code {defect_code(error)!r}): "
            f"{_failure_detail(error)}"
        ) from error
    matrix64, vector64 = matrix.double(), vector.double()
    reference = Reference(matrix64 @ vector64, matrix64.abs() @ vector64.abs())
    _require_close(result.to_torch(), reference, n + 1, what)
    library = _generated_kernel_run(kernels, what).path
    # Written by this call: no earlier build could have published it.
    if not (os.path.isfile(library) and os.path.getmtime(library) >= started - 1.0):
        raise TuningError(f"{what} ran {library!r}, which this run did not build")
    return library


_COMPILER_ERROR_LINE = re.compile(r"([^\s/]+:\d+:\d+: (?:fatal )?error: [^\n]*)")


def _failure_detail(error: BaseException) -> str:
    """The error's most specific line: the compiler's first error, file name without
    its directory; for a build that failed otherwise, its program's output or the
    ``OSError`` (``KernelBuildError.output``); else the message's first line."""

    message = str(error)
    match = _COMPILER_ERROR_LINE.search(message)
    if match:
        return match.group(1)[:240]
    if isinstance(error, KernelBuildError):
        output = [line for line in error.output.splitlines() if line.strip()]
        if output:
            return f"{error.step} step: {output[0]}"[:240]
    return (message.splitlines() or [""])[0][:240]


def _origin_of_line(error: KernelBuildError, line: int) -> str:
    """The origin ``error.source_parts`` gives line ``line`` of ``main.cpp``."""

    for origin, first, last in error.source_parts:
        if first <= line <= last:
            return origin
    return "lines past the kernel's sources"


def _compiler_refused_generated_code(error: BaseException) -> Optional[str]:
    """Why ``error`` is not the compiler refusing the candidate's own C++, or None when
    it is: the compile step ran and exited with a failing status, and every error it
    reports is at a line of the generated code in ``main.cpp`` (not the preamble, not a
    packaged header placed ahead of the generated function, which other kernels share,
    not another file, not without a position, except clang's error-limit line).

    A file the build could not write, a compiler that could not start or was killed,
    an error in the preamble, a failed link: none of them says anything about the
    candidate's loop order, so none may become its infinite runtime.
    """

    if not isinstance(error, KernelBuildError):
        return f"a {type(error).__name__}, not a kernel build error"
    if error.step != "compile":
        return f"the {error.step} step failed, not the compiler"
    if error.exit_status is None or error.exit_status <= 0:
        status = "no exit" if error.exit_status is None else error.exit_status
        return f"the compiler did not exit with errors ({status})"
    located = 0
    for line in error.output.splitlines():
        match = _LOCATED_ERROR.match(line)
        if match is not None:
            if os.path.basename(match.group("file")) != "main.cpp":
                return f"an error in {match.group('file')}: {line[:200]}"
            origin = _origin_of_line(error, int(match.group("line")))
            if origin != "generated code":
                return f"an error in the {origin}: {line[:200]}"
            located += 1
        elif "error:" in line and not line.startswith(_ERROR_LIMIT_LINE):
            return f"an error at no position in the generated code: {line[:200]}"
    if located == 0:
        return "the compiler reported no error in the generated code"
    return None


def _candidate_failure(
    spec: WorkloadSpec, loop_order: Sequence[str], error: Exception
) -> CandidateFailure:
    """The failure ``error`` records for a candidate, or a ``TuningError`` raised from
    it when it is not one a candidate may have: anything but the compiler refusing the
    candidate's own C++ (``_compiler_refused_generated_code``), and that too unless a
    new control kernel builds and runs right after it."""

    what = f"{spec.name} loop order {tuple(loop_order)}"
    code = defect_code(error)
    reason = (
        _compiler_refused_generated_code(error)
        if code in CANDIDATE_FAILURE_CODES
        else f"code {code!r} is not a refused build"
    )
    if reason is not None:
        raise TuningError(
            f"{what}: {type(error).__name__} (code {code!r}) is not the compiler "
            f"refusing the candidate's C++ ({reason}), so the run stops: "
            f"{_failure_detail(error)}"
        ) from error
    # The toolchain still builds: the refusal is this candidate's.
    _require_working_toolchain()
    return CandidateFailure(code=str(code), detail=_failure_detail(error))


def _as_torch(result: object) -> torch.Tensor:
    """A candidate's result as a torch tensor: ``scorch.matmul`` returns a dense result
    as one, ``lower_and_exec_cin`` returns an ``STensor``."""

    if isinstance(result, torch.Tensor):
        return result
    if isinstance(result, STensor):
        return result.to_torch()
    raise TuningError(f"a candidate returned {type(result).__name__}")


def _generated_kernel_run(kernels: "scorch.KernelTiming", what: str) -> "scorch.KernelTime":
    """The record of the generated kernel a call ran: the last one in ``kernels``, after
    any kernel that converted an operand. A call that ran none is refused."""

    runs = [record for record in kernels.records if record.kind == "generated"]
    if not runs:
        raise TuningError(f"{what}: the call ran no generated kernel")
    return runs[-1]


@contextlib.contextmanager
def _in_candidate_call() -> Iterator[None]:
    """Record the phase ``CANDIDATE_CALL`` for the block, the candidate's call through
    the production path and nothing else, and ``AFTER_CANDIDATE_CALL`` once it returns
    or raises. Both records are outside the kernel's timed interval, which the
    production path takes inside the call (``scorch.timing()``)."""

    _record_phase(_WorkerPhase.CANDIDATE_CALL)
    try:
        yield
    finally:
        _record_phase(_WorkerPhase.AFTER_CANDIDATE_CALL)


def _run_candidate_once(
    spec: WorkloadSpec,
    inputs: Sequence[STensor],
    loop_order: Sequence[str],
    first_call: bool,
) -> Tuple[torch.Tensor, float, str, Optional[Tuple[Tuple[str, ...], ...]]]:
    """One call of the candidate through the production path: its result, the kernel's
    runtime in seconds and the kernel library it ran (``_generated_kernel_run``), and on a
    first call the loop nest of each statement
    sent to lowering (``_loop_nest``).

    For ``matmul`` the selector returns ``loop_order`` (``_force_select_loop_order``),
    and the nests are those of the statements the scheduler hands to lowering
    (``_observe_scheduled_nests``). A first call empties the einsum
    dispatch cache, whose key does not hold the selector's answer, and must reach the
    selector; later calls hit the entry it made. For the other templates the order
    recorded is that of the statement passed to ``lower_and_exec_cin``, which lowers
    the loops in the order the statement gives. In a tuning worker the call itself, and
    only it, is in the phase ``CANDIDATE_CALL`` (``_in_candidate_call``).
    """

    what = f"{spec.name} loop order {tuple(loop_order)}"
    lowered: Optional[Tuple[Tuple[str, ...], ...]] = None
    if spec.template in MATMUL_TEMPLATES:
        a, b = inputs
        with (
            _force_select_loop_order(loop_order) as selections,
            _observe_scheduled_nests() as scheduled,
        ):
            if first_call:
                scorch_ops._einsum_dispatch_cache.clear()
            if _candidate_call_hook is not None:
                _candidate_call_hook(spec, tuple(loop_order), first_call)
            with _in_candidate_call(), scorch.timing() as kernels:
                result = scorch.matmul(
                    a,
                    b,
                    format=spec.fmt_out,
                    output_mode_order=list(spec.output_mode_order),
                    use_cache=False,
                )
        if first_call:
            if not selections or not scheduled:
                raise TuningError(
                    f"{what}: the first call did not select a loop order, so it ran a "
                    "kernel kept for another call"
                )
            lowered = tuple(scheduled)
    else:
        statement = _candidate_cin(spec, loop_order)
        if first_call:
            lowered = (_loop_nest(statement),)
        if _candidate_call_hook is not None:
            _candidate_call_hook(spec, tuple(loop_order), first_call)
        with _in_candidate_call(), scorch.timing() as kernels:
            result = lower_and_exec_cin(statement, (spec.n, spec.n), *inputs)
    run = _generated_kernel_run(kernels, what)
    return _as_torch(result), run.seconds, run.path, lowered


def _library_sha256(path: str) -> str:
    with open(path, "rb") as library:
        return hashlib.sha256(library.read()).hexdigest()


def _measure_candidate(
    spec: WorkloadSpec,
    inputs: Sequence[STensor],
    reference: Reference,
    loop_order: Sequence[str],
    repeats: int,
    warmup: int,
) -> Tuple[float, Optional[CandidateFailure], Optional[CandidateKernel]]:
    """The candidate's median kernel runtime over ``repeats`` calls after ``warmup``
    calls and the kernel they ran, or ``inf`` and its failure when its first call
    (which builds the kernel) fails as a candidate may (``_candidate_failure``).

    Every call's result is checked against ``reference`` after the call returns,
    outside the kernel's timed interval, so a time enters the median only with a
    correct result. Every call must run the kernel the first call built, and the first
    call must schedule ``loop_order``. The einsum dispatch cache holds the entries it
    had before, and only those, afterwards (``_isolated_dispatch_cache``). Runs only in
    a tuning worker process.
    """

    with _isolated_dispatch_cache():
        return _measure_candidate_calls(
            spec, inputs, reference, loop_order, repeats, warmup
        )


def _measure_candidate_calls(
    spec: WorkloadSpec,
    inputs: Sequence[STensor],
    reference: Reference,
    loop_order: Sequence[str],
    repeats: int,
    warmup: int,
) -> Tuple[float, Optional[CandidateFailure], Optional[CandidateKernel]]:
    warmup = max(warmup, 0)
    calls = warmup + max(repeats, 1)
    what = f"{spec.name} loop order {tuple(loop_order)}"
    times: List[float] = []
    kernel: Optional[CandidateKernel] = None
    for call in range(calls):
        _record_phase(_WorkerPhase.BEFORE_CANDIDATE_CALL, (call + 1, calls))
        try:
            result, seconds, path, lowered = _run_candidate_once(
                spec, inputs, loop_order, first_call=call == 0
            )
        except TuningError:
            raise
        except Exception as error:
            if call == 0:
                return float("inf"), _candidate_failure(spec, loop_order, error), None
            raise TuningError(
                f"{what}: call {call + 1} failed after the first succeeded: "
                f"{type(error).__name__} (code {defect_code(error)!r})"
            ) from error
        if call == 0:
            assert lowered is not None
            orders = {_point_loop_order(nest) for nest in lowered}
            if orders != {tuple(loop_order)}:
                raise TuningError(
                    f"{what}: the compile scheduled loop nests {list(lowered)}, in "
                    f"order {sorted(orders)}, not the candidate's order"
                )
            kernel = CandidateKernel(
                path, _library_sha256(path), tuple(loop_order), lowered
            )
        elif kernel is None or path != kernel.path:
            raise TuningError(
                f"{what}: call {call + 1} ran {path}, not the kernel its first call "
                f"built ({kernel.path if kernel else None})"
            )
        # Every call's result, the warmup calls' too, after the call has returned: the
        # runtime is the kernel's own (scorch.timing()), so the check is outside
        # the timed interval, and no time of a wrong result can enter the median.
        _require_close(result, reference, spec.n + 1, what)
        if call >= warmup:
            if not (math.isfinite(seconds) and seconds > 0.0):
                raise TuningError(f"{what}: kernel runtime {seconds!r} s")
            times.append(seconds)
    return statistics.median(times), None, kernel


@contextlib.contextmanager
def _replaced_scheduler_function(name: str, replacement_of: Callable) -> Iterator[None]:
    """Run the block with ``Scheduler.<name>``, a static method, replaced by
    ``replacement_of(original function)``, which is called as the original is: with
    the same positional and keyword arguments, through the class or an instance.
    Afterwards the class holds its own ``staticmethod`` object again, whatever the
    block raised."""

    _require_tuning_worker(f"replacing Scheduler.{name}")
    descriptor = Scheduler.__dict__[name]
    if type(descriptor) is not staticmethod:
        raise TuningError(f"Scheduler.{name} is not a static method")
    original = descriptor.__func__
    replacement = functools.wraps(original)(replacement_of(original))
    setattr(Scheduler, name, staticmethod(replacement))
    try:
        yield
    finally:
        setattr(Scheduler, name, descriptor)


@contextlib.contextmanager
def _force_select_loop_order(
    loop_order_names: Sequence[str],
) -> Iterator[List[Tuple[str, ...]]]:
    """Make the loop-order selector return ``loop_order_names`` (then any other index
    variable in its own order), whatever the statement and the costs; yields the list of
    orders it returned, one per call, so a caller can tell that a call scheduled.

    The selector's own checks of its arguments run first, as in a call that is not
    forced. Its ``pre_forced_order`` (the order before its last, sparse-output reorder,
    which a forced order does not take) receives the forced order.
    """

    selections: List[Tuple[str, ...]] = []

    def replacement_of(original: Callable) -> Callable:
        def forced(cin: ForAll, *args: object, **kwargs: object) -> List[IndexVar]:
            original(cin, *args, **kwargs)
            all_index_vars = Scheduler.get_index_variables(cin)
            by_name = {index_var.name: index_var for index_var in all_index_vars}
            selected: List[IndexVar] = []
            for name in loop_order_names:
                index_var = by_name.get(name)
                if index_var is not None and index_var not in selected:
                    selected.append(index_var)
            for index_var in all_index_vars:
                if index_var not in selected:
                    selected.append(index_var)
            pre_forced = kwargs.get("pre_forced_order")
            if pre_forced is not None:
                cast(List[IndexVar], pre_forced)[:] = selected
            selections.append(tuple(index_var.name for index_var in selected))
            return selected

        return forced

    with _replaced_scheduler_function("select_loop_order", replacement_of):
        yield selections


@contextlib.contextmanager
def _observe_select_loop_order() -> Iterator[List[Tuple[IndexStmt, Tuple[str, ...]]]]:
    """Record each statement the loop-order selector is given (a copy, taken before the
    compile rebinds its tensors) and the order it returns, changing nothing."""

    seen: List[Tuple[IndexStmt, Tuple[str, ...]]] = []

    def replacement_of(original: Callable) -> Callable:
        def observed(cin: IndexStmt, *args: object, **kwargs: object) -> List[IndexVar]:
            given = copy.deepcopy(cin)
            selected = original(cin, *args, **kwargs)
            seen.append((given, tuple(index_var.name for index_var in selected)))
            return selected

        return observed

    with _replaced_scheduler_function("select_loop_order", replacement_of):
        yield seen


# The scheduler's functions whose result the shipped compile lowers: the automatic
# schedule, and each arm of the register-block kernel, which holds two schedules of one
# statement (ops._build_regblock_dual_path).
_SCHEDULING_FUNCTIONS = ("auto_schedule", "_auto_schedule_regblock_arm")


@contextlib.contextmanager
def _observe_scheduled_nests() -> Iterator[List[Tuple[str, ...]]]:
    """Record the loop nest (``_loop_nest``) of each statement the scheduler returns for
    lowering (``_SCHEDULING_FUNCTIONS``), when it returns it, changing nothing."""

    nests: List[Tuple[str, ...]] = []

    def replacement_of(original: Callable) -> Callable:
        def observed(*args: object, **kwargs: object) -> IndexStmt:
            scheduled = original(*args, **kwargs)
            nests.append(_loop_nest(scheduled))
            return scheduled

        return observed

    with contextlib.ExitStack() as stack:
        for name in _SCHEDULING_FUNCTIONS:
            stack.enter_context(_replaced_scheduler_function(name, replacement_of))
        yield nests


def _loop_nest(statement: IndexStmt) -> Tuple[str, ...]:
    """The loops that compute ``statement``'s result, outermost first, through each
    ``Where``'s producer (its consumer copies the workspace out): each loop as
    ``variable``, or ``variable/loop`` for a loop over part of a tiled variable's
    range (``k/k_out``, ``k/k_in``)."""

    loops: List[str] = []
    node: object = statement
    while True:
        if isinstance(node, ForAll):
            index_var = node.index_var
            root = index_var
            while getattr(root, "_parent", None) is not None:
                root = root._parent
            loops.append(
                root.name if root is index_var else f"{root.name}/{index_var.name}"
            )
            node = node.stmt
        elif isinstance(node, Where):
            node = node.producer
        else:
            return tuple(loops)


def _point_loop_order(nest: Sequence[str]) -> Tuple[str, ...]:
    """The order of ``nest``'s variables by their innermost loop. Tiling a variable
    splits its loop into a loop over tiles and a loop within a tile, and may move the
    loop over tiles outward; the loops within tiles keep the order the variables were
    scheduled in (``(i, k/k_out, j, k/k_in)`` is order ``(i, j, k)``, ``k`` tiled)."""

    innermost = {loop.split("/")[0]: position for position, loop in enumerate(nest)}
    return tuple(sorted(innermost, key=innermost.__getitem__))


@contextlib.contextmanager
def _isolated_dispatch_cache() -> Iterator[None]:
    """Run the block with the einsum dispatch cache emptied, and put back exactly the
    entries it had afterwards. The cache's key holds the call, not the loop order its
    selector chose, so an entry a call with a forced order made would run that order's
    kernel for every ordinary call like it after the tuner."""

    _require_tuning_worker("emptying the einsum dispatch cache")
    cache = scorch_ops._einsum_dispatch_cache
    kept = dict(cache)
    cache.clear()
    try:
        yield
    finally:
        cache.clear()
        cache.update(kept)


def _production_scheduling(
    spec: WorkloadSpec, inputs: Sequence[STensor], reference: Reference
) -> Tuple[IndexStmt, Tuple[str, ...], Optional[str]]:
    """What production's selector is given for this workload and what it returns with
    the default constants, and for ``matmul`` the kernel production's own call ran.

    For ``matmul`` that is production's call with nothing forced: the statement its
    selector is first given (operand shapes and mode orders as its call declares them),
    the order it returns, and the library its generated kernel record names. The other templates have
    no selector on their path: the statement is the workload's with its operands'
    shapes, and the order the selector returns for it.
    """

    if spec.template not in MATMUL_TEMPLATES:
        statement = _build_workload_cin(spec, LOOP_VARS, with_shapes=True)
        chosen = Scheduler.select_loop_order(statement, costs=Scheduler._DEFAULT_COSTS)
        return statement, tuple(index_var.name for index_var in chosen), None

    what = f"{spec.name} production's own call"
    a, b = inputs
    with (
        _isolated_dispatch_cache(),
        _observe_select_loop_order() as seen,
        scorch.timing() as kernels,
    ):
        result = scorch.matmul(
            a,
            b,
            format=spec.fmt_out,
            output_mode_order=list(spec.output_mode_order),
            use_cache=False,
        )
    if not seen:
        raise TuningError(f"{what} did not select a loop order")
    orders = {order for _, order in seen}
    if len(orders) != 1:
        raise TuningError(f"{what} selected more than one loop order: {sorted(orders)}")
    _require_close(_as_torch(result), reference, spec.n + 1, what)
    statement, order = seen[0]
    return statement, order, _generated_kernel_run(kernels, what).path


@dataclass
class _Workload:
    """One workload's operands and ``Reference``, built in the process that measures it
    from the workload's spec and seed, so no tensor crosses between processes."""

    spec: WorkloadSpec
    seed: int
    inputs: List[STensor]
    reference: Reference

    @staticmethod
    def build(spec: WorkloadSpec, seed: int) -> "_Workload":
        dense = _instantiate_dense_inputs(spec, seed)
        inputs = [
            _to_stensor(tensor, input_spec)
            for tensor, input_spec in zip(dense, spec.inputs)
        ]
        return _Workload(spec, seed, inputs, _reference_result(spec, dense))


class _Measurer(Protocol):
    """What measuring a workload asks of the process that runs the kernels: a
    ``TuningWorker`` (another process), or ``_InThisWorker`` inside one."""

    def control(self) -> str:
        """Build and run a new control kernel; its library."""

    def production(
        self, spec: WorkloadSpec, seed: int
    ) -> Tuple[IndexStmt, Tuple[str, ...], Optional[str]]:
        """``_production_scheduling`` of the workload."""

    def candidate(
        self,
        spec: WorkloadSpec,
        seed: int,
        loop_order: Tuple[str, str, str],
        repeats: int,
        warmup: int,
    ) -> Tuple[float, Optional[CandidateFailure], Optional[CandidateKernel]]:
        """``_measure_candidate`` of one loop order of the workload."""


class _InThisWorker:
    """The requests a tuning worker serves, run in this process, which must be a tuning
    worker (``_worker_main``, or a test standing in for one): the control kernel
    (``_require_working_toolchain``), production's own call (``_production_scheduling``)
    and a candidate's calls (``_measure_candidate``). The latest workload's operands are
    kept between requests."""

    def __init__(self) -> None:
        _require_tuning_worker("measuring candidates")
        self._workload: Optional[_Workload] = None

    def _of(self, spec: WorkloadSpec, seed: int) -> _Workload:
        if self._workload is None or (self._workload.spec, self._workload.seed) != (
            spec,
            seed,
        ):
            self._workload = _Workload.build(spec, seed)
        return self._workload

    def control(self) -> str:
        return _require_working_toolchain()

    def thread_setting(self) -> "_ThreadSetting":
        return _ThreadSetting.of_this_process()

    def production(
        self, spec: WorkloadSpec, seed: int
    ) -> Tuple[IndexStmt, Tuple[str, ...], Optional[str]]:
        workload = self._of(spec, seed)
        return _production_scheduling(spec, workload.inputs, workload.reference)

    def candidate(
        self,
        spec: WorkloadSpec,
        seed: int,
        loop_order: Tuple[str, str, str],
        repeats: int,
        warmup: int,
    ) -> Tuple[float, Optional[CandidateFailure], Optional[CandidateKernel]]:
        workload = self._of(spec, seed)
        return _measure_candidate(
            spec, workload.inputs, workload.reference, loop_order, repeats, warmup
        )


@dataclass(frozen=True)
class _ThreadSetting:
    """A process's thread setting as scorch reads it: torch's count, whether a count was
    recorded as set (``scorch.set_num_threads``, or OMP/MKL_NUM_THREADS when scorch
    loaded), and the most workers a team scorch launches may have
    (``scorch_ops.thread_ceiling``)."""

    count: int
    recorded: bool
    ceiling: int

    @staticmethod
    def of_this_process() -> "_ThreadSetting":
        import scorch_ops as native  # type: ignore[import-not-found]

        return _ThreadSetting(
            torch.get_num_threads(),
            native.thread_policy_uncapped_at() == -1,
            native.thread_ceiling(),
        )

    def apply(self) -> None:
        """Give this process the same setting, or refuse: kernels timed under another
        thread count than the caller's are not the kernels the caller runs."""

        if self.recorded:
            scorch.set_num_threads(self.count)
        elif torch.get_num_threads() != self.count:
            torch.set_num_threads(self.count)
        here = _ThreadSetting.of_this_process()
        if (here.count, here.ceiling) != (self.count, self.ceiling):
            raise TuningError(
                f"the tuning worker could not take the calling process's thread "
                f"setting ({self}); it has {here}. Set the count with "
                "scorch.set_num_threads before tuning"
            )


@dataclass(frozen=True)
class _ThreadCount:
    """A thread count given for the run (``--threads``), which the worker sets for
    torch and for every team scorch launches (``scorch.set_num_threads``).

    It is set even when it is the worker's count already. ``torch.set_num_threads``
    with the count torch had when scorch loaded leaves no setting scorch can see, and
    scorch's teams then may have as many workers as there are processors (the host's
    default count of torch threads can be fewer, the performance cores of a hybrid
    CPU); ``scorch.set_num_threads`` records the setting whatever the count."""

    count: int

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int):
            raise ValueError(f"a thread count is an int, not {self.count!r}")
        if self.count < 1:
            raise ValueError(f"a thread count is at least 1, not {self.count}")

    def apply(self) -> None:
        """Set the count in this process, or refuse: torch's count must be it, a
        setting must be recorded, and no team scorch launches may be wider."""

        scorch.set_num_threads(self.count)
        here = _ThreadSetting.of_this_process()
        if not (
            here.count == self.count
            and here.recorded
            and 1 <= here.ceiling <= self.count
        ):
            raise TuningError(
                f"the tuning worker could not take {self.count} threads: it has "
                f"{here} after scorch.set_num_threads({self.count})"
            )


def _error_report(error: BaseException) -> Tuple[bool, str, str]:
    """What a worker sends back for an error: whether it is a ``TuningError``, its text,
    and its traceback."""

    text = (
        str(error)
        if isinstance(error, TuningError)
        else (f"{type(error).__name__} (code {defect_code(error)!r}): {error}")
    )
    return isinstance(error, TuningError), text, traceback.format_exc()


def _end_on_interrupt(signal_mask: Iterable[int]) -> None:
    """In a tuning worker, before anything else: make SIGINT end the process as a
    signal, then take ``signal_mask``, the signal mask of the thread that started it.

    Python's own action for SIGINT raises ``KeyboardInterrupt``, which unwinds the
    stack (an ``except`` on the way can catch it, a ``finally`` records another phase,
    and a kernel's native code is not interrupted) and, uncaught in a worker, prints
    its traceback and ends the process with exit status 1: the process that started
    the worker would read an exit status where the worker was interrupted. With the
    default action, SIGINT ends the worker at once, in the phase it found it in, and
    its exit status names SIGINT (``_WorkerEnded``), as it does for SIGTERM. A worker
    whose caller ignores SIGINT inherits that, and keeps ignoring it.

    ``TuningWorker.start`` starts the worker with SIGINT blocked, so a SIGINT that
    arrived while it imported its modules and unpickled its arguments is pending until
    the mask is taken here, and then ends it the same way."""

    if signal.getsignal(signal.SIGINT) != signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_SETMASK, signal_mask)


def _worker_main(
    connection: Any,
    threads: Union[_ThreadSetting, _ThreadCount],
    setup: Optional[Callable[[], None]],
    phase: Any,
    signal_mask: Iterable[int],
    extensions_dir: Optional[str] = None,
) -> None:
    """A tuning worker process: set its action for SIGINT and take ``signal_mask``
    (``_end_on_interrupt``), take its thread setting (the caller's, or the count
    given for the run), make ``extensions_dir`` the kernel cache unless
    ``TORCH_EXTENSIONS_DIR`` is set, run ``setup``, then serve requests
    (``_InThisWorker``'s methods by name) until told to stop or the caller's end of the
    pipe closes. Its phase (``_WorkerPhase``) is kept in ``phase``, memory it shares
    with the process that started it (``_record_phase``)."""

    global _IN_TUNING_WORKER, _worker_phase
    _end_on_interrupt(signal_mask)
    _IN_TUNING_WORKER = True
    _worker_phase = phase
    _record_phase(_WorkerPhase.STARTING, (0, 0))
    try:
        # Before any kernel is built: the builder reads it at each build.
        if extensions_dir is not None:
            os.environ.setdefault("TORCH_EXTENSIONS_DIR", extensions_dir)
        threads.apply()
        if setup is not None:
            setup()
        served = _InThisWorker()
    except BaseException as error:
        connection.send(("error", _error_report(error)))
        return
    _record_phase(_WorkerPhase.WAITING)
    connection.send(("ok", None))
    while True:
        try:
            kind, arguments = connection.recv()
        except EOFError:
            return
        if kind == "stop":
            return
        _record_phase(_WorkerPhase.SERVING, (0, 0))
        try:
            reply: Tuple[str, object] = ("ok", getattr(served, kind)(*arguments))
        except Exception as error:
            reply = ("error", _error_report(error))
        _record_phase(_WorkerPhase.SERVING, (0, 0))
        try:
            connection.send(reply)
        except Exception as error:  # a result that cannot be pickled
            connection.send(("error", _error_report(error)))
        _record_phase(_WorkerPhase.WAITING)


class _WorkerTraceback(Exception):
    """The traceback of an error raised in a tuning worker process."""


class _WorkerEnded(TuningError):
    """The tuning worker process ended while serving the request ``what``.

    ``exit_code`` is its exit status (minus the signal's number when a signal ended it,
    as ``multiprocessing`` reports it; None when it closed its end of the pipe and had
    not exited), ``signal_number`` the signal or None, and ``phase``, ``call`` and
    ``calls`` where it was (``_WorkerPhase``, read from the memory it shared).
    ``candidate_fault`` says whether it is a candidate's crash: a fault signal
    (``_FAULT_SIGNALS``) in a candidate's call. Anything else leaves the measurement
    incomplete, and the message says so.
    """

    def __init__(
        self, what: str, exit_code: Optional[int], phase: int, call: int, calls: int
    ) -> None:
        self.what = what
        self.exit_code = exit_code
        self.signal_number = (
            -exit_code if exit_code is not None and exit_code < 0 else None
        )
        self.phase, self.call, self.calls = phase, call, calls
        self.where = _phase_description(phase, call, calls)
        self.candidate_fault = (
            phase == _WorkerPhase.CANDIDATE_CALL
            and self.signal_number in _FAULT_SIGNALS
        )
        if self.signal_number is not None:
            how = f"was ended by {_signal_name(self.signal_number)}"
        elif exit_code is None:
            how = "closed its end of the pipe without a reply and did not exit"
        else:
            how = f"exited with status {exit_code}"
        self.how = how
        message = f"{what}: the tuning worker process {how}; it was {self.where}"
        if not self.candidate_fault:
            message += (
                "; only a fault signal ("
                + ", ".join(sorted(fault.name for fault in _FAULT_SIGNALS))
                + ") in a candidate's call is that candidate's crash, so the "
                "measurement is incomplete and the run stops"
            )
        super().__init__(message)


# The signals that launching multiprocessing's resource tracker
# (``resource_tracker.ensure_running``, which ``Process.start`` calls for the spawn start
# method) unblocks in the thread that launches it: it blocks them while it spawns the
# tracker, so that they cannot end the tracker before it ignores them, and then unblocks
# them, whatever that thread's signal mask held before (CPython 3.11 does this). One of
# them pending for that thread, or for the process, is delivered at that moment.
_TRACKER_LAUNCH_SIGNALS = frozenset({signal.SIGINT, signal.SIGTERM})


def _take_pending_for_process(numbers: FrozenSet[int]) -> FrozenSet[int]:
    """In a thread that blocks ``numbers`` and has none of them pending for itself,
    take, without waiting, each of them that is pending for the process, so that no
    thread that unblocks it receives it; return those taken, which must be sent again.

    Linux keeps a signal sent to the process while every thread blocks it in a set all
    threads share, and delivers it to the first thread that unblocks it; there, the
    signal is taken with ``sigtimedwait`` and a timeout of zero. macOS has no
    ``sigtimedwait``, and holds such a signal for a thread that existed when it was
    sent: a thread started after it, as this one is, does not receive it when it
    unblocks the signal, so nothing needs to be taken there."""

    if not hasattr(signal, "sigtimedwait"):
        return frozenset()
    taken = set()
    for number in sorted(numbers):
        if number in signal.sigpending() and signal.sigtimedwait({number}, 0):
            taken.add(number)
    return frozenset(taken)


def _launch_worker(process: Any, start_mask: FrozenSet[int]) -> bool:
    """Start ``process``, a spawn-method ``multiprocessing`` process, in this thread,
    one started for it alone (``_start_in_new_thread``), with the signals of
    ``start_mask`` blocked, which the process inherits. Whether the process began with
    them blocked: not when ``process.start`` itself relaunched the resource tracker,
    which had ended since it was launched here, since that unblocks SIGINT and SIGTERM
    (``_TRACKER_LAUNCH_SIGNALS``) before the process is spawned.

    The tracker is launched first, with SIGINT and SIGTERM blocked, after any of them
    pending for the process is taken (``_take_pending_for_process``); whatever was taken
    is sent to the process again at the end, while this thread blocks it, so it is
    pending as it was."""

    signal.pthread_sigmask(signal.SIG_SETMASK, start_mask | _TRACKER_LAUNCH_SIGNALS)
    taken = _take_pending_for_process(_TRACKER_LAUNCH_SIGNALS)
    try:
        resource_tracker.ensure_running()
        signal.pthread_sigmask(signal.SIG_SETMASK, start_mask | taken)
        process.start()
        return start_mask <= set(signal.pthread_sigmask(signal.SIG_BLOCK, ()))
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, start_mask | _TRACKER_LAUNCH_SIGNALS)
        for number in sorted(taken):
            os.kill(os.getpid(), number)


def _start_in_new_thread(process: Any, start_mask: FrozenSet[int]) -> bool:
    """``_launch_worker(process, start_mask)`` in a thread started for it, so that
    neither this thread's signal mask nor the signals pending for it change: the
    tracker's launch unblocks SIGINT and SIGTERM in the thread it runs in, which would
    deliver one this thread blocks and has pending, and run its handler here.

    The thread is started with ``_thread.start_new_thread``, which does not wait for it
    to run, so no signal handler can interrupt this thread between starting it and
    waiting for it. An exception a handler raises while this thread waits (a
    ``KeyboardInterrupt``) is raised once the launch has finished, so the process is
    started, or has failed to start, before the caller stops it; otherwise the launch's
    own exception is raised here."""

    finished = _thread.allocate_lock()
    finished.acquire()
    outcome: List[object] = []

    def launch() -> None:
        try:
            outcome.append(_launch_worker(process, start_mask))
        except BaseException as error:  # raised in the waiting thread
            outcome.append(error)
        finally:
            finished.release()

    _thread.start_new_thread(launch, ())
    interrupted: Optional[BaseException] = None
    while True:
        try:
            finished.acquire()
            break
        except BaseException as error:  # from a signal handler; raised below
            if interrupted is None:
                interrupted = error
    if interrupted is not None:
        raise interrupted
    if isinstance(outcome[0], BaseException):
        raise outcome[0]
    return bool(outcome[0])


class TuningWorker:
    """The process a tuning run's kernels run in.

    The tuner forces the scheduler's loop-order selector, watches what the scheduler
    returns, and empties and restores the einsum dispatch cache: state every thread of a
    process shares. In the caller's process that would change what its other threads'
    calls run and drop the dispatch entries they add, and two runs that overlap would
    restore each other's replacements. So every call the tuner makes, production's own
    included, runs in this worker, a process started for one run (``spawn``: a new
    interpreter, which shares nothing with the caller), with the caller's thread setting
    (``_ThreadSetting``), or with ``threads`` threads when given (``_ThreadCount``). The
    caller's scheduler, dispatch cache, thread setting and environment are never
    changed. A run uses its worker's requests one at a time; two runs use two workers.

    ``extensions_dir``, when given, is where the worker builds and caches kernels
    unless ``TORCH_EXTENSIONS_DIR`` is set. ``setup``, a picklable callable, runs in
    each worker process it starts before any request (tests use it to set
    ``_candidate_call_hook``). Use as a context manager.
    """

    def __init__(
        self,
        setup: Optional[Callable[[], None]] = None,
        *,
        threads: Optional[int] = None,
        extensions_dir: Optional[str] = None,
    ) -> None:
        self._setup = setup
        self._threads: Union[_ThreadSetting, _ThreadCount] = (
            _ThreadSetting.of_this_process()
            if threads is None
            else _ThreadCount(threads)
        )
        self._extensions_dir = extensions_dir
        self._process: Optional[Any] = None
        self._connection: Optional[Any] = None
        self._phase: Optional[Any] = None

    def __enter__(self) -> "TuningWorker":
        self.start()
        return self

    def __exit__(self, kind: object, value: object, trace: object) -> None:
        self.close(wait=kind is None)

    def start(self) -> None:
        """Start the worker and wait until it has taken its thread setting and run its
        setup. The calling thread's signal mask and the signals pending for it, or for
        the process, are as they were before (``_start_in_new_thread``): a signal it
        blocks and has pending stays pending, and is delivered when it unblocks it.

        The worker begins with SIGINT blocked (``_end_on_interrupt``). If it did not,
        because the resource tracker was relaunched while it was spawned, it is stopped
        and started again once; a second such start stops the run."""

        if self._process is not None:
            raise TuningError("the tuning worker is already running")
        for _ in range(2):
            if self._start_once():
                return
            self.close(wait=False)
        raise TuningError(
            "starting the tuning worker: multiprocessing's resource tracker was "
            "relaunched while each of two workers was spawned, which unblocks SIGINT "
            "in the thread that spawns it, so neither began with SIGINT blocked"
        )

    def _start_once(self) -> bool:
        """Start a worker; False, with the worker started and not waited for, when it
        did not begin with SIGINT blocked."""

        context = multiprocessing.get_context("spawn")
        ours, theirs = context.Pipe()
        # The worker's phase, call and number of calls (``_record_phase``), zero
        # (``STARTING``) until it writes them: shared memory, so that what the worker
        # wrote last can be read here after it has ended, however it ended.
        phase = context.RawArray("q", 3)
        # This thread's signal mask, read without a change: the worker begins with it
        # and SIGINT, and takes it once it has set its action for SIGINT
        # (``_end_on_interrupt``).
        signal_mask = signal.pthread_sigmask(signal.SIG_BLOCK, ())
        process = context.Process(
            target=_worker_main,
            args=(
                theirs,
                self._threads,
                self._setup,
                phase,
                signal_mask,
                self._extensions_dir,
            ),
            name="scorch-tuning-worker",
            daemon=True,
        )
        # Kept before the process starts, so that whatever ends this method from here
        # on, a KeyboardInterrupt included, stops the worker (``close``).
        self._process, self._connection, self._phase = process, ours, phase
        try:
            # A new process starts with the signal mask of the thread that started it,
            # so the worker starts with SIGINT blocked: a SIGINT that reaches it before
            # it has set its action for SIGINT (importing its modules takes about a
            # second) waits for that action instead of raising KeyboardInterrupt there.
            # It is started from a thread of its own, since launching multiprocessing's
            # resource tracker, which ``process.start`` does when the tracker is not
            # running, unblocks SIGINT and SIGTERM in the thread that launches it.
            began_blocked = _start_in_new_thread(
                process, frozenset(signal_mask) | {signal.SIGINT}
            )
            theirs.close()
            if not began_blocked:
                return False
            self._reply("starting the tuning worker")
        except BaseException:
            theirs.close()
            self.close(wait=False)
            raise
        return True

    def close(self, wait: bool = True) -> None:
        """Stop the worker: after its current request when ``wait``, else at once."""

        process, connection = self._process, self._connection
        self._process = self._connection = None
        if process is None or connection is None:
            return
        if wait:
            try:
                connection.send(("stop", ()))
            except OSError:
                pass
            process.join(timeout=60)
        if process.is_alive():
            process.kill()
            process.join()
        connection.close()

    def restart(self) -> None:
        self.close(wait=False)
        self.start()

    def _request(self, what: str, kind: str, *arguments: object) -> Any:
        if self._connection is None:
            raise TuningError(f"{what}: the tuning worker is not running")
        try:
            self._connection.send((kind, arguments))
        except OSError:
            raise self._ended(what) from None
        return self._reply(what)

    def _reply(self, what: str) -> Any:
        assert self._connection is not None
        try:
            status, payload = self._connection.recv()
        except (EOFError, OSError):
            raise self._ended(what) from None
        if status == "error":
            is_tuning_error, text, trace = payload
            raise TuningError(
                text if is_tuning_error else f"{what}: {text}"
            ) from _WorkerTraceback(trace)
        return payload

    def _ended(self, what: str) -> _WorkerEnded:
        process = self._process
        exit_code = None
        if process is not None:
            process.join(timeout=60)
            exit_code = process.exitcode
        # Read after the worker has exited (or been given 60 s to): its last record.
        phase, call, calls = self._phase[:] if self._phase is not None else (-1, 0, 0)
        self.close(wait=False)
        return _WorkerEnded(what, exit_code, phase, call, calls)

    def control(self) -> str:
        return self._request("the control kernel", "control")

    def thread_setting(self) -> "_ThreadSetting":
        return self._request("the worker's thread setting", "thread_setting")

    def production(
        self, spec: WorkloadSpec, seed: int
    ) -> Tuple[IndexStmt, Tuple[str, ...], Optional[str]]:
        return self._request(
            f"{spec.name} production's own call", "production", spec, seed
        )

    def candidate(
        self,
        spec: WorkloadSpec,
        seed: int,
        loop_order: Tuple[str, str, str],
        repeats: int,
        warmup: int,
    ) -> Tuple[float, Optional[CandidateFailure], Optional[CandidateKernel]]:
        return self._request(
            f"{spec.name} loop order {loop_order}",
            "candidate",
            spec,
            seed,
            loop_order,
            repeats,
            warmup,
        )


def _build_runtime_table_for_workload(
    spec: WorkloadSpec,
    benchmark_repeats: int,
    benchmark_warmup: int,
    seed: int,
    loop_orders: Sequence[Tuple[str, str, str]] = LOOP_PERMUTATIONS,
    worker: Optional[_Measurer] = None,
) -> Tuple[WorkloadRuntimeTable, Dict[Tuple[str, str, str], CandidateFailure]]:
    """Measure every loop order of ``spec``: its runtime table (with no fastest order
    when no loop order has a runtime) and the failures of the loop orders that have
    none.

    ``loop_orders`` is the order they are measured in; any order gives the same
    kernels. Production's own call must run the kernel measured for the order its
    selector chose. Every call runs in ``worker``, or in a ``TuningWorker`` started for
    this workload alone. A candidate whose call through the production path ends a
    ``TuningWorker`` with a fault signal (``_FAULT_SIGNALS``) is recorded as
    ``CANDIDATE_CRASHED``; the worker is started again and must build and run the
    control kernel before the next candidate. Any other end of the worker stops the run
    (``_WorkerEnded``), as does a failure of the order production's own call chose.
    """

    with contextlib.ExitStack() as stack:
        if worker is None:
            worker = stack.enter_context(TuningWorker())
        return _measure_workload(
            worker, spec, benchmark_repeats, benchmark_warmup, seed, loop_orders
        )


def _measure_workload(
    worker: _Measurer,
    spec: WorkloadSpec,
    benchmark_repeats: int,
    benchmark_warmup: int,
    seed: int,
    loop_orders: Sequence[Tuple[str, str, str]],
) -> Tuple[WorkloadRuntimeTable, Dict[Tuple[str, str, str], CandidateFailure]]:
    scheduling_input, production_perm, production_kernel = worker.production(spec, seed)

    candidate_runtimes: Dict[Tuple[str, str, str], float] = {}
    failures: Dict[Tuple[str, str, str], CandidateFailure] = {}
    kernels: Dict[Tuple[str, str, str], CandidateKernel] = {}
    for perm in loop_orders:
        try:
            runtime, failure, kernel = worker.candidate(
                spec, seed, perm, benchmark_repeats, benchmark_warmup
            )
        except _WorkerEnded as ended:
            # Only a fault signal in the candidate's own call is the candidate's; any
            # other end of the worker (a signal from outside, a fault elsewhere, an
            # exit) leaves this measurement incomplete, whichever order it was.
            if not ended.candidate_fault or not isinstance(worker, TuningWorker):
                raise
            runtime, kernel = float("inf"), None
            failure = CandidateFailure(
                code=CANDIDATE_CRASHED,
                detail=f"the worker process {ended.how}; it was {ended.where}",
            )
            worker.restart()
            worker.control()
        candidate_runtimes[perm] = runtime
        if failure is not None:
            failures[perm] = failure
        if kernel is not None:
            kernels[perm] = kernel
    # Report in one order, whatever order the candidates ran in.
    candidate_runtimes = {
        perm: candidate_runtimes[perm]
        for perm in LOOP_PERMUTATIONS
        if perm in candidate_runtimes
    }

    if production_kernel is not None:
        chosen = cast_perm(production_perm)
        if chosen in failures:
            # Production's own call ran this order's kernel and returned the right
            # result, and the measurement of the same order failed: the order production
            # chooses has no runtime, and the two calls disagree.
            raise TuningError(
                f"{spec.name}: production's own call ran {production_kernel} for the "
                f"order it chose, {chosen}, but measuring that order failed "
                f"({failures[chosen].code}: {failures[chosen].detail})"
            )
        production = kernels.get(chosen)
        if production is None or production.path != production_kernel:
            raise TuningError(
                f"{spec.name}: production's own call ran {production_kernel}, not the "
                f"kernel measured for the order it chose, {production_perm} "
                f"({production.path if production else 'not measured'})"
            )

    by_kernel: Dict[str, List[Tuple[str, str, str]]] = collections.defaultdict(list)
    for perm in LOOP_PERMUTATIONS:
        if perm in kernels:
            by_kernel[kernels[perm].path].append(perm)
    equivalent_perms = [tuple(perms) for perms in by_kernel.values() if len(perms) > 1]

    finite_runtimes = {
        perm: runtime
        for perm, runtime in candidate_runtimes.items()
        if math.isfinite(runtime)
    }
    # A workload on which no loop order ran keeps its table: what each order's failure
    # was is part of the run's evidence, though no runtime is.
    oracle_perm: Optional[Tuple[str, str, str]] = (
        min(finite_runtimes, key=finite_runtimes.__getitem__)
        if finite_runtimes
        else None
    )
    oracle_runtime = None if oracle_perm is None else finite_runtimes[oracle_perm]

    table = WorkloadRuntimeTable(
        spec=spec,
        scheduling_input=scheduling_input,
        candidate_runtimes=candidate_runtimes,
        oracle_perm=oracle_perm,
        oracle_runtime=oracle_runtime,
        failures=failures,
        production_perm=production_perm,
        kernels=kernels,
        equivalent_perms=equivalent_perms,
    )
    return table, failures


def cast_perm(order: Sequence[str]) -> Tuple[str, str, str]:
    """``order`` as a loop permutation of the three index variables."""

    perm = tuple(order)
    if len(perm) != 3:
        raise TuningError(f"loop order {perm} is not a permutation of {LOOP_VARS}")
    return perm  # type: ignore[return-value]


def _generate_workload_specs(
    count: int,
    min_n: int,
    max_n: int,
    seed: int,
    templates: Sequence[str],
) -> List[WorkloadSpec]:
    rng = random.Random(seed)
    specs: List[WorkloadSpec] = []

    def sparse_zero_frac(fmt: str, rank: int) -> float:
        return 0.0 if _is_dense_format(rank, fmt) else rng.uniform(0.75, 0.995)

    template_pool = list(templates)
    rng.shuffle(template_pool)

    for idx in range(count):
        if idx > 0 and idx % len(template_pool) == 0:
            rng.shuffle(template_pool)

        template = template_pool[idx % len(template_pool)]
        n = rng.randint(min_n, max_n)
        output_mode_order = rng.choice(MODE_ORDERS_2D)

        if template == "spmm":
            fmt_out = "dd"
            a_fmt = rng.choice(["ds", "oo"])
            b_fmt = "dd"
            inputs = (
                InputTensorSpec(
                    "A",
                    2,
                    a_fmt,
                    sparse_zero_frac(a_fmt, 2),
                    rng.choice(MODE_ORDERS_2D),
                ),
                InputTensorSpec(
                    "B",
                    2,
                    b_fmt,
                    sparse_zero_frac(b_fmt, 2),
                    rng.choice(MODE_ORDERS_2D),
                ),
            )
        elif template == "spgemm":
            fmt_out = "dd"
            a_fmt = rng.choice(["ds", "oo"])
            b_fmt = rng.choice(["ds", "oo"])
            inputs = (
                InputTensorSpec(
                    "A",
                    2,
                    a_fmt,
                    sparse_zero_frac(a_fmt, 2),
                    rng.choice(MODE_ORDERS_2D),
                ),
                InputTensorSpec(
                    "B",
                    2,
                    b_fmt,
                    sparse_zero_frac(b_fmt, 2),
                    rng.choice(MODE_ORDERS_2D),
                ),
            )
        elif template == "spmm_transposed_rhs":
            fmt_out = "dd"
            a_fmt = rng.choice(["ds", "oo"])
            b_fmt = rng.choice(["dd", "ds", "oo"])
            inputs = (
                InputTensorSpec(
                    "A",
                    2,
                    a_fmt,
                    sparse_zero_frac(a_fmt, 2),
                    rng.choice(MODE_ORDERS_2D),
                ),
                InputTensorSpec(
                    "B",
                    2,
                    b_fmt,
                    sparse_zero_frac(b_fmt, 2),
                    rng.choice(MODE_ORDERS_2D),
                ),
            )
        elif template == "broadcast_rhs_vec":
            fmt_out = "dd"
            a_fmt = rng.choice(["dd", "ds", "oo"])
            b_fmt = rng.choice(["d", "s"])
            inputs = (
                InputTensorSpec(
                    "A",
                    2,
                    a_fmt,
                    sparse_zero_frac(a_fmt, 2),
                    rng.choice(MODE_ORDERS_2D),
                ),
                InputTensorSpec("b", 1, b_fmt, sparse_zero_frac(b_fmt, 1), (0,)),
            )
        elif template == "broadcast_lhs_vec":
            fmt_out = "dd"
            a_fmt = rng.choice(["d", "s"])
            b_fmt = rng.choice(["dd", "ds", "oo"])
            inputs = (
                InputTensorSpec("a", 1, a_fmt, sparse_zero_frac(a_fmt, 1), (0,)),
                InputTensorSpec(
                    "B",
                    2,
                    b_fmt,
                    sparse_zero_frac(b_fmt, 2),
                    rng.choice(MODE_ORDERS_2D),
                ),
            )
        else:
            raise ValueError(f"Unknown template: {template}")

        input_sig = "_".join(
            f"{inp.name}{inp.fmt}_mo{''.join(str(v) for v in inp.mode_order)}"
            for inp in inputs
        )
        name = (
            f"{template}_n{n}_{idx}"
            f"_out{fmt_out}_mo{output_mode_order[0]}{output_mode_order[1]}"
            f"_{input_sig}"
        )

        specs.append(
            WorkloadSpec(
                name=name,
                template=template,
                n=n,
                fmt_out=fmt_out,
                output_mode_order=output_mode_order,
                inputs=inputs,
            )
        )

    return specs


def _required_workload_specs(
    min_n: int,
    max_n: int,
    seed: int,
    templates: Sequence[str],
) -> List[WorkloadSpec]:
    """
    Deterministic calibration cases that should always be present in tuning.
    This keeps tuning data-driven while ensuring canonical kernels are represented.
    """
    rng = random.Random(seed + 1729)
    n = max(min(128, max_n), min_n)
    specs: List[WorkloadSpec] = []

    if "spmm" in templates:
        specs.append(
            WorkloadSpec(
                name=f"required_spmm_csr_dense_n{n}_0",
                template="spmm",
                n=n,
                fmt_out="dd",
                output_mode_order=(0, 1),
                inputs=(
                    InputTensorSpec("A", 2, "ds", rng.uniform(0.75, 0.995), (0, 1)),
                    InputTensorSpec("B", 2, "dd", 0.0, (0, 1)),
                ),
            )
        )
        specs.append(
            WorkloadSpec(
                name=f"required_spmm_csr_dense_n{n}_1",
                template="spmm",
                n=n,
                fmt_out="dd",
                output_mode_order=(1, 0),
                inputs=(
                    InputTensorSpec("A", 2, "ds", rng.uniform(0.75, 0.995), (1, 0)),
                    InputTensorSpec("B", 2, "dd", 0.0, (1, 0)),
                ),
            )
        )

    if "spgemm" in templates:
        specs.append(
            WorkloadSpec(
                name=f"required_spgemm_csr_csr_n{n}_0",
                template="spgemm",
                n=n,
                fmt_out="dd",
                output_mode_order=(0, 1),
                inputs=(
                    InputTensorSpec("A", 2, "ds", rng.uniform(0.75, 0.995), (0, 1)),
                    InputTensorSpec("B", 2, "ds", rng.uniform(0.75, 0.995), (0, 1)),
                ),
            )
        )
        specs.append(
            WorkloadSpec(
                name=f"required_spgemm_coord_csr_n{n}_1",
                template="spgemm",
                n=n,
                fmt_out="dd",
                output_mode_order=(1, 0),
                inputs=(
                    InputTensorSpec("A", 2, "oo", rng.uniform(0.75, 0.995), (1, 0)),
                    InputTensorSpec("B", 2, "ds", rng.uniform(0.75, 0.995), (0, 1)),
                ),
            )
        )

    return specs


def _instantiate_dense_inputs(spec: WorkloadSpec, seed: int) -> List[torch.Tensor]:
    """The workload's inputs as logical dense tensors, entries in [-1, 1)."""

    generator = torch.Generator().manual_seed(seed)
    return [
        _make_dense_tensor(
            n=spec.n,
            rank=input_spec.rank,
            zero_fraction=input_spec.zero_frac,
            generator=generator,
        )
        for input_spec in spec.inputs
    ]


def _instantiate_inputs_for_spec(spec: WorkloadSpec, seed: int) -> List[STensor]:
    return [
        _to_stensor(dense, input_spec)
        for dense, input_spec in zip(_instantiate_dense_inputs(spec, seed), spec.inputs)
    ]


def _failure_summary(
    failures: Sequence[Tuple[WorkloadSpec, Tuple[str, str, str], CandidateFailure]],
) -> List[str]:
    """One line per (template, code, detail) among ``failures``, with its count."""

    counts: Counter[Tuple[str, str, str]] = collections.Counter(
        (spec.template, failure.code, failure.detail) for spec, _, failure in failures
    )
    return [
        f"{count} x {template}: {code}: {detail}"
        for (template, code, detail), count in sorted(counts.items())
    ]


Failures = List[Tuple[WorkloadSpec, Tuple[str, str, str], CandidateFailure]]
Measure = Callable[
    [WorkloadSpec, int],
    Tuple[WorkloadRuntimeTable, Dict[Tuple[str, str, str], CandidateFailure]],
]


@dataclass
class WorkloadSelection:
    """The workloads a run measured: the table of every measured workload in
    measurement order, scored or not, every candidate failure, and per template the
    workloads measured and scored (``_scored_workloads``)."""

    tables: List[WorkloadRuntimeTable]
    failures: Failures
    attempted: Counter[str]
    scored: Counter[str]


def _select_workloads(
    specs: Sequence[WorkloadSpec],
    templates: Sequence[str],
    budget: int,
    measure: Measure,
    score_stage: str,
) -> WorkloadSelection:
    """Measure workloads from ``specs`` until ``budget`` are scored, giving each of
    ``templates`` one scored workload before any template a second.

    A workload is scored when the default constants' selected loop order at
    ``score_stage`` has a runtime on it (``_scored_workloads``), the rule by which the
    objective's mean takes it in (``_DefaultIncumbent``): a template's workload that is
    measured and not scored is kept in ``tables`` for the report, and the template's
    next workload is measured. ``specs`` are taken per template in their own order (the
    canonical ones first). In each round every template, in the order requested,
    measures its workloads until one is scored or none is left; the first round is run
    for every template, a later one until the budget is met. A template whose workloads
    run out in the first round leaves the comparison incomplete, so no later round is
    run, and ``_DefaultIncumbent`` refuses the tables (``IncompleteComparison``).
    ``measure(spec, attempt)`` measures one workload, the attempt counting every workload
    measured before it.
    """

    if budget < len(templates):
        raise TuningError(
            f"a budget of {budget} workloads cannot give each of the {len(templates)} "
            f"requested templates one: {list(templates)}"
        )
    queues: Dict[str, collections.deque] = {
        template: collections.deque() for template in templates
    }
    for spec in specs:
        if spec.template in queues:
            queues[spec.template].append(spec)
    for template in templates:
        if not queues[template]:
            raise TuningError(f"template {template!r} has no workload to measure")
    selection = WorkloadSelection([], [], collections.Counter(), collections.Counter())

    def take(template: str) -> bool:
        """Measure the template's next workload; whether it is scored."""

        spec = queues[template].popleft()
        attempt = sum(selection.attempted.values())
        inputs_desc = ", ".join(
            f"{inp.name}:{inp.fmt}@{list(inp.mode_order)}" for inp in spec.inputs
        )
        print(
            f"[workload {attempt + 1}] {spec.name} template={spec.template} "
            f"out={spec.fmt_out}@{list(spec.output_mode_order)} inputs=[{inputs_desc}]",
            flush=True,
        )
        table, workload_failures = measure(spec, attempt)
        selection.attempted[template] += 1
        for perm, failure in workload_failures.items():
            selection.failures.append((spec, perm, failure))
            print(f"  failed {perm}: {failure.code}: {failure.detail}", flush=True)
        selection.tables.append(table)
        num_finite = sum(math.isfinite(v) for v in table.candidate_runtimes.values())
        if table.oracle_runtime is None:
            print("  no loop order has a runtime", flush=True)
        else:
            print(
                f"  oracle={table.oracle_perm} runtime={table.oracle_runtime:.6f}s "
                f"finite_perms={num_finite}/{len(table.candidate_runtimes)} "
                f"production={table.production_perm}",
                flush=True,
            )
        default = _default_selection([table], score_stage)
        if not _scored_workloads(default):
            print(
                f"  not scored: the default constants select "
                f"{default.selected[spec.name]}, which has no runtime "
                f"({default.no_runtime[spec.name]})",
                flush=True,
            )
            return False
        selection.scored[template] += 1
        return True

    def scored() -> int:
        return sum(selection.scored.values())

    first_round = True
    while True:
        for template in templates:
            if not first_round and scored() >= budget:
                break
            while queues[template] and not take(template):
                pass
        if first_round and not all(selection.scored[t] for t in templates):
            return selection
        first_round = False
        if scored() >= budget or not any(queues.values()):
            return selection


def _selected_perm_for_stage(
    table: WorkloadRuntimeTable,
    params: _CostModelConstants,
    score_stage: str,
) -> Tuple[str, str, str]:
    statement = table.scheduling_input
    if score_stage == "optimize":
        init = Scheduler.init_loop_order(statement, costs=params)
        selected = Scheduler.optimize_loop_order(statement, init, costs=params)
    elif score_stage == "full":
        selected = Scheduler.select_loop_order(statement, costs=params)
    else:
        raise ValueError(f"Unknown score stage: {score_stage}")
    return tuple(index_var.name for index_var in selected)


def _is_time(seconds: float) -> bool:
    """Whether ``seconds`` can be a measured kernel runtime: positive and finite."""

    return math.isfinite(seconds) and seconds > 0.0


def _score_params(
    params: _CostModelConstants,
    runtime_tables: List[WorkloadRuntimeTable],
    score_stage: str,
) -> SelectionOutcome:
    """The loop order ``params`` select on each runtime table and how it did. A selected
    order with a recorded failure, or with no measurement, has no runtime, and the
    outcome says why instead of putting a number in its place. A table whose fastest
    runtime, or whose selected order's runtime without a recorded failure, is not a
    positive finite time is not a measurement, and the run stops (``TuningError``); so
    is a table with no fastest order that has a measured order without a recorded
    failure."""

    selected: Dict[str, Tuple[str, ...]] = {}
    ratios: Dict[str, float] = {}
    no_runtime: Dict[str, str] = {}
    for table in runtime_tables:
        name = table.spec.name
        if name in selected:
            raise TuningError(f"two runtime tables are named {name!r}")
        oracle_runtime = table.oracle_runtime
        if oracle_runtime is None:
            # No loop order ran: every order measured must have failed.
            unexplained = [
                perm for perm in table.candidate_runtimes if perm not in table.failures
            ]
            if table.oracle_perm is not None or unexplained:
                raise TuningError(
                    f"{name}: the table has no fastest runtime, but names fastest "
                    f"order {table.oracle_perm} and orders without a recorded failure "
                    f"{unexplained}, which is not a measurement"
                )
        elif not _is_time(oracle_runtime):
            raise TuningError(
                f"{name}: the fastest loop order's runtime is "
                f"{oracle_runtime!r} s, which is not a measured time"
            )
        perm = cast_perm(_selected_perm_for_stage(table, params, score_stage))
        selected[name] = perm
        failure = table.failures.get(perm)
        runtime = table.candidate_runtimes.get(perm)
        if failure is not None:
            no_runtime[name] = failure.code
        elif runtime is None:
            no_runtime[name] = NOT_MEASURED
        elif not _is_time(runtime):
            raise TuningError(
                f"{name}: loop order {perm} has runtime {runtime!r} s and no recorded "
                "failure, which is not a measurement"
            )
        else:
            # A runtime without a failure: the table has a fastest runtime (above).
            assert oracle_runtime is not None
            ratios[name] = runtime / oracle_runtime
    return SelectionOutcome(selected, ratios, no_runtime)


def _default_selection(
    runtime_tables: List[WorkloadRuntimeTable], score_stage: str
) -> SelectionOutcome:
    """What the default constants (``Scheduler._DEFAULT_COSTS``) select on each of
    ``runtime_tables`` at ``score_stage``, and how each selected order did."""

    return _score_params(Scheduler._DEFAULT_COSTS, runtime_tables, score_stage)


def _describe_no_runtime(outcome: SelectionOutcome, names: Sequence[str]) -> str:
    """The workloads among ``names`` whose selected order has no runtime, each with the
    order and why."""

    return "; ".join(
        f"{name} {outcome.selected[name]}: {outcome.no_runtime[name]}"
        for name in names
        if name in outcome.no_runtime
    )


def _sample_random_params(rng: random.Random) -> _CostModelConstants:
    def log_uniform(lo: float, hi: float) -> float:
        return 10 ** rng.uniform(math.log10(lo), math.log10(hi))

    return _CostModelConstants(
        alpha=log_uniform(1e-2, 1e2),
        beta=log_uniform(1e-2, 1e2),
        gamma=log_uniform(1e-2, 1e2),
        c_insert=log_uniform(1e-2, 1e2),
        c_sort=log_uniform(1e-3, 1e1),
        c_trans=log_uniform(1e-2, 1e2),
        rho=log_uniform(1e-4, 5e-1),
        default_dim_size=Scheduler._DEFAULT_COSTS.default_dim_size,
    )


class _DefaultIncumbent:
    """The best constants a search has scored, starting from the defaults
    (``Scheduler._DEFAULT_COSTS``), on the same runtime tables.

    On every measured workload, scored or not, a replacement's selected order must do
    at least as well as the defaults' (``_no_worse_than``, in ``_OrderOutcome``'s order:
    it ran, before the compiler refused it, before it crashed the process). Constants
    whose order does worse on one workload are never reported, however fast their other
    selections are: where the defaults' order runs, a replacement's runs; where the
    defaults' order is refused, a recoverable error, a replacement's does not crash the
    process, though that workload has no runtime to compare. No time stands in for an
    order that has none, so a failure cannot win through one.

    Among the other constants, the lower mean selected-to-fastest runtime ratio over
    the workloads where the defaults' selected loop order has a runtime (``scored``,
    ``_scored_workloads``) ranks first; at an equal mean, the fewer workloads whose
    selected order may end the process (it crashed, or its outcome is not known), then
    the fewer whose selected order has no runtime.

    The tables must let every template be compared: each of ``templates`` (every
    template of the tables when None) needs a scored workload, and at least
    ``minimum_scored`` workloads must be scored; otherwise the comparison is
    incomplete (``IncompleteComparison``) and no search runs. Coverage is judged on
    ``scored`` itself, the workloads the mean is taken over.
    """

    def __init__(
        self,
        runtime_tables: List[WorkloadRuntimeTable],
        score_stage: str,
        templates: Optional[Sequence[str]] = None,
        minimum_scored: int = 1,
    ):
        self.default = _default_selection(runtime_tables, score_stage)
        self.scored = _scored_workloads(self.default)
        self._require_coverage(runtime_tables, templates, minimum_scored)
        self.params = Scheduler._DEFAULT_COSTS
        self.outcome = self.default
        self.score = self.objective(self.default)

    def _require_coverage(
        self,
        runtime_tables: List[WorkloadRuntimeTable],
        templates: Optional[Sequence[str]],
        minimum_scored: int,
    ) -> None:
        """Refuse (``IncompleteComparison``) tables on which one of ``templates`` has
        no scored workload, or fewer than ``minimum_scored`` workloads are scored."""

        measured: Dict[str, List[str]] = {}
        for table in runtime_tables:
            measured.setdefault(table.spec.template, []).append(table.spec.name)
        scored = set(self.scored)
        reasons = []
        for template in measured if templates is None else templates:
            names = measured.get(template, [])
            if any(name in scored for name in names):
                continue
            reason = (
                f"template {template!r} has no workload on which the default "
                "constants' selected loop order has a runtime"
            )
            if names:
                reason += f": of its {len(names)} measured, " + _describe_no_runtime(
                    self.default, names
                )
            else:
                reason += ": none was measured"
            reasons.append(reason)
        if len(self.scored) < minimum_scored and (self.scored or not reasons):
            reasons.append(
                f"{len(self.scored)} workload(s) are scored, fewer than the "
                f"{minimum_scored} the comparison needs"
            )
        if reasons:
            raise IncompleteComparison(reasons, self.default, self.scored)

    def worse_than_defaults(self, outcome: SelectionOutcome) -> Tuple[str, ...]:
        """The measured workloads, scored or not, on which ``outcome``'s selected order
        is not known to do as well as the defaults' (``_no_worse_than``)."""

        return tuple(
            name
            for name in self.default.selected
            if not _no_worse_than(outcome, self.default, name)
        )

    def objective(self, outcome: SelectionOutcome) -> float:
        """``outcome``'s mean ratio over the scored workloads: infinite when its
        selected order does worse than the defaults' on any measured workload (which
        includes having no runtime on a scored one)."""

        if self.worse_than_defaults(outcome):
            return math.inf
        return outcome.mean_ratio(self.scored)

    def _rank(self, outcome: SelectionOutcome, score: float) -> Tuple[float, int, int]:
        """The key constants are ranked by, lowest first: the objective ``score``, then
        the workloads whose selected order may end the process, then those whose
        selected order has no runtime."""

        may_end_process = sum(
            outcome.outcome(name) in (_OrderOutcome.CRASHED, None)
            for name in outcome.no_runtime
        )
        return score, may_end_process, len(outcome.no_runtime)

    def offer(self, params: _CostModelConstants, outcome: SelectionOutcome) -> float:
        """Make ``params`` the incumbent when ``outcome`` ranks before the incumbent's;
        return ``outcome``'s objective."""

        score = self.objective(outcome)
        if math.isfinite(score) and self._rank(outcome, score) < self._rank(
            self.outcome, self.score
        ):
            self.params, self.outcome, self.score = params, outcome, score
        return score

    def describe(self, outcome: SelectionOutcome) -> str:
        """``outcome``'s objective, and when it is infinite, each workload on which its
        selected order does worse than the defaults' and how each order did."""

        score = self.objective(outcome)
        if math.isfinite(score):
            return f"{score:.6f}"
        return (
            "inf (worse than the defaults: "
            + "; ".join(
                f"{name}: {outcome.describe(name)}, the defaults' "
                f"{self.default.describe(name)}"
                for name in self.worse_than_defaults(outcome)
            )
            + ")"
        )

    def result(self, method: str, trials: int) -> TuneResult:
        return TuneResult(
            best_params=self.params,
            method=method,
            trials=trials,
            best=self.outcome,
            default=self.default,
            scored_workloads=self.scored,
            best_is_default=self.params is Scheduler._DEFAULT_COSTS,
        )


def _run_random_search(
    runtime_tables: List[WorkloadRuntimeTable],
    trials: int,
    seed: int,
    score_stage: str,
    templates: Optional[Sequence[str]] = None,
) -> TuneResult:
    """``trials`` random constants offered to the defaults' incumbent; ``templates``
    are those it must compare on (``_DefaultIncumbent``)."""

    rng = random.Random(seed)
    incumbent = _DefaultIncumbent(runtime_tables, score_stage, templates)

    for trial_idx in range(1, trials + 1):
        params = _sample_random_params(rng)
        outcome = _score_params(params, runtime_tables, score_stage)
        incumbent.offer(params, outcome)
        print(
            f"[trial {trial_idx:03d}] score={incumbent.describe(outcome)} "
            f"best={incumbent.score:.6f}",
            flush=True,
        )

    return incumbent.result("random", trials)


def _run_optuna_search(
    runtime_tables: List[WorkloadRuntimeTable],
    trials: int,
    seed: int,
    score_stage: str,
    templates: Optional[Sequence[str]] = None,
) -> TuneResult:
    """``trials`` constants optuna's TPE sampler proposes, offered to the defaults'
    incumbent; ``templates`` are those it must compare on (``_DefaultIncumbent``)."""

    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError(
            "Optuna is not installed. Re-run with --method random or install optuna."
        ) from exc

    incumbent = _DefaultIncumbent(runtime_tables, score_stage, templates)

    def objective(trial) -> float:
        params = _CostModelConstants(
            alpha=trial.suggest_float("alpha", 1e-2, 1e2, log=True),
            beta=trial.suggest_float("beta", 1e-2, 1e2, log=True),
            gamma=trial.suggest_float("gamma", 1e-2, 1e2, log=True),
            c_insert=trial.suggest_float("c_insert", 1e-2, 1e2, log=True),
            c_sort=trial.suggest_float("c_sort", 1e-3, 1e1, log=True),
            c_trans=trial.suggest_float("c_trans", 1e-2, 1e2, log=True),
            rho=trial.suggest_float("rho", 1e-4, 5e-1, log=True),
            default_dim_size=Scheduler._DEFAULT_COSTS.default_dim_size,
        )
        # Infinite when the selected order does worse than the defaults' on a measured
        # workload (no runtime on a scored one, or a crash where the defaults' order was
        # refused): optuna takes any value but NaN, and such a trial then ranks after
        # every trial with a time, with no finite number standing in for the failure.
        return incumbent.offer(
            params, _score_params(params, runtime_tables, score_stage)
        )

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=trials)
    return incumbent.result("optuna", trials)


def _selection_report(
    prefix: str, outcome: Optional[SelectionOutcome], name: str
) -> Dict[str, object]:
    """``outcome``'s selection on workload ``name`` in the report: the loop order, its
    runtime over the fastest order's (None when it has no runtime), and why it has no
    runtime (None when it has one). All three None when there is no ``outcome`` (an
    incomplete comparison has no best constants)."""

    return {
        f"{prefix}_selected_perm": (
            None if outcome is None else list(outcome.selected[name])
        ),
        f"{prefix}_selected_to_oracle_ratio": (
            None if outcome is None else outcome.ratios.get(name)
        ),
        f"{prefix}_selected_failure": (
            None if outcome is None else outcome.no_runtime.get(name)
        ),
    }


def _dump_result_json(
    result: Union[TuneResult, IncompleteComparison],
    runtime_tables: List[WorkloadRuntimeTable],
    score_stage: str,
    templates: Sequence[str],
    output_path: Path,
    failures: Sequence[
        Tuple[WorkloadSpec, Tuple[str, str, str], CandidateFailure]
    ] = (),
    requested_workloads: Optional[int] = None,
    attempted: Optional[Counter[str]] = None,
) -> None:
    """Write the run's report: a search's ``result``, or the ``IncompleteComparison``
    that stopped the run before any search, which recommends no constants (status
    "incomplete", the best constants' fields null)."""

    best: Optional[TuneResult]
    if isinstance(result, TuneResult):
        best, scored, reasons = result, result.scored_workloads, []
    else:
        best, scored, reasons = None, result.scored, list(result.reasons)
    default = result.default
    template_of = {table.spec.name: table.spec.template for table in runtime_tables}
    scored_by_template = collections.Counter(template_of[name] for name in scored)
    tabled = collections.Counter(table.spec.template for table in runtime_tables)
    payload = {
        # "complete": the constants were compared on a scored workload of every
        # requested template. "incomplete": they could not be (incomplete_reasons), and
        # no constants are recommended.
        "status": "incomplete" if best is None else "complete",
        "incomplete_reasons": reasons,
        "method": None if best is None else best.method,
        "trials": 0 if best is None else best.trials,
        "score_stage": score_stage,
        "templates": list(templates),
        "requested_workloads": requested_workloads,
        "measured_workloads": {
            template: (attempted or tabled)[template] for template in templates
        },
        # Per template, the workloads the constants are compared on.
        "scored_workload_counts": {
            template: scored_by_template[template] for template in templates
        },
        # The workloads the constants are compared on: those where the defaults'
        # selected loop order has a runtime. The best constants' selected order has a
        # runtime on each of them.
        "scored_workloads": list(scored),
        "best_score_mean_runtime_ratio": None if best is None else best.best_score,
        "best_params": (None if best is None else dataclasses.asdict(best.best_params)),
        # The defaults are the incumbent: the best constants are other constants only
        # when they rank before them on these tables (_DefaultIncumbent).
        "default_score_mean_runtime_ratio": (
            default.mean_ratio(scored) if scored else None
        ),
        "default_params": dataclasses.asdict(Scheduler._DEFAULT_COSTS),
        "best_is_default": None if best is None else best.best_is_default,
        "workloads": [
            {
                "name": table.spec.name,
                "template": table.spec.template,
                "n": table.spec.n,
                "fmt_out": table.spec.fmt_out,
                "output_mode_order": list(table.spec.output_mode_order),
                "inputs": [dataclasses.asdict(inp) for inp in table.spec.inputs],
                # Null when no loop order has a runtime.
                "oracle_perm": (
                    None if table.oracle_perm is None else list(table.oracle_perm)
                ),
                "oracle_runtime_sec": table.oracle_runtime,
                "finite_perms": [
                    list(perm)
                    for perm, runtime in table.candidate_runtimes.items()
                    if math.isfinite(runtime)
                ],
                "failed_perms": [
                    {"perm": list(perm), "code": failure.code, "detail": failure.detail}
                    for perm, failure in table.failures.items()
                ],
                "production_perm": (
                    list(table.production_perm) if table.production_perm else None
                ),
                "scheduling_input": str(table.scheduling_input),
                # The kernel each loop order's timed calls ran, and the order the
                # compile scheduled for it.
                "kernels": [
                    {
                        "perm": list(perm),
                        "path": kernel.path,
                        "sha256": kernel.sha256,
                        "lowered_order": list(kernel.lowered_order),
                        "lowered_nests": [list(nest) for nest in kernel.lowered_nests],
                    }
                    for perm, kernel in table.kernels.items()
                ],
                "equivalent_perms": [
                    [list(perm) for perm in group] for group in table.equivalent_perms
                ],
                **_selection_report(
                    "best", None if best is None else best.best, table.spec.name
                ),
                **_selection_report("default", default, table.spec.name),
            }
            for table in runtime_tables
        ],
        # Every measured workload's failed loop orders, the skipped workloads' included.
        "candidate_failures": [
            {
                "workload": spec.name,
                "template": spec.template,
                "perm": list(perm),
                "code": failure.code,
                "detail": failure.detail,
            }
            for spec, perm, failure in failures
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune scheduler cost-model constants",
        epilog=(
            "Exit status: 0 when the constants were compared on every requested "
            f"template; {EXIT_INCOMPLETE} when the comparison is incomplete (a "
            "template's workloads ran out before one was scored, or fewer than half "
            "the requested workloads were scored), which recommends no constants; 1 "
            "on an error."
        ),
    )
    parser.add_argument("--method", choices=["random", "optuna"], default="random")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument(
        "--workloads",
        type=int,
        default=8,
        help=(
            "Workloads to score: workloads where the default constants' selected "
            "loop order has a runtime. Each template gets one before any gets a "
            "second; a workload measured and not scored is reported and does not "
            "count."
        ),
    )
    parser.add_argument(
        "--templates",
        nargs="+",
        default=list(DEFAULT_TEMPLATES),
        help=(
            "Templates to tune over. "
            f"Supported: {', '.join(SUPPORTED_TEMPLATES)}. "
            "Use 'all' to include every supported template. "
            "Comma-separated values are also accepted."
        ),
    )
    parser.add_argument("--min-n", type=int, default=256)
    parser.add_argument("--max-n", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--score-stage",
        choices=["optimize", "full"],
        default="full",
        help=(
            "optimize: tune pre-constraint greedy loop-order model only; "
            "full: tune full selection including mode-order constraints"
        ),
    )
    parser.add_argument("--benchmark-repeats", type=int, default=5)
    parser.add_argument("--benchmark-warmup", type=int, default=1)
    parser.add_argument(
        "--torch-extensions-dir",
        type=str,
        default="/tmp/torch_extensions",
        help="Where kernels are built and cached, unless TORCH_EXTENSIONS_DIR is set.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help=(
            "Threads for torch and for every team scorch launches, set in the tuning "
            "worker (scorch.set_num_threads); the calling process keeps its own."
        ),
    )
    parser.add_argument("--output-json", type=str, default="")
    return parser.parse_args(argv)


def _validated_templates(args: argparse.Namespace) -> Tuple[str, ...]:
    """The run's templates, once every argument is checked: a ``ValueError`` for the
    first that is not valid. It changes nothing, so a refused run leaves the calling
    process as it was."""

    if args.min_n <= 0 or args.max_n < args.min_n:
        raise ValueError("Invalid dimension bounds: require 0 < min_n <= max_n")
    if args.workloads <= 0:
        raise ValueError("workloads must be > 0")
    if args.trials <= 0:
        raise ValueError("trials must be > 0")
    if args.threads < 1:
        raise ValueError(f"--threads must be at least 1, not {args.threads}")
    if args.benchmark_repeats < 1:
        raise ValueError(
            f"--benchmark-repeats must be at least 1, not {args.benchmark_repeats}"
        )
    if args.benchmark_warmup < 0:
        raise ValueError(
            f"--benchmark-warmup must be at least 0, not {args.benchmark_warmup}"
        )
    if not args.torch_extensions_dir:
        raise ValueError("--torch-extensions-dir must name a directory")
    templates = _normalize_templates(args.templates)
    if args.workloads < len(templates):
        raise ValueError(
            f"--workloads {args.workloads} cannot give each of the {len(templates)} "
            f"requested templates a workload: {list(templates)}"
        )
    return templates


def _measure_selection(
    args: argparse.Namespace, templates: Sequence[str], worker: TuningWorker
) -> WorkloadSelection:
    """The run's workloads (the canonical ones, then drawn ones), measured in
    ``worker`` and selected per template (``_select_workloads``)."""

    required_specs = _required_workload_specs(
        min_n=args.min_n,
        max_n=args.max_n,
        seed=args.seed,
        templates=templates,
    )
    random_specs = _generate_workload_specs(
        count=max(args.workloads * max(4, len(templates) * 3), args.workloads),
        min_n=args.min_n,
        max_n=args.max_n,
        seed=args.seed,
        templates=templates,
    )

    def measure(spec: WorkloadSpec, attempt: int):
        return _build_runtime_table_for_workload(
            spec=spec,
            benchmark_repeats=args.benchmark_repeats,
            benchmark_warmup=args.benchmark_warmup,
            seed=args.seed + attempt + 1,
            worker=worker,
        )

    return _select_workloads(
        required_specs + random_specs,
        templates,
        args.workloads,
        measure,
        args.score_stage,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the tuner with the command-line arguments ``argv`` (``sys.argv[1:]`` when
    None); return 0, or ``EXIT_INCOMPLETE`` when the comparison is incomplete
    (``IncompleteComparison``: the report, when one is requested, says why, and no
    constants are recommended). Every argument is checked before anything runs, and
    the thread count and the kernel cache are set in the tuning worker, so the calling
    process's thread setting and environment are the same afterwards, whether the run
    finished, failed or was refused."""

    args = parse_args(argv)
    templates = _validated_templates(args)

    print(f"Tuning templates: {', '.join(templates)}", flush=True)
    with TuningWorker(
        threads=args.threads, extensions_dir=args.torch_extensions_dir
    ) as worker:
        worker.control()
        selection = _measure_selection(args, templates, worker)
    runtime_tables = selection.tables
    failures = selection.failures

    if failures:
        measured = sum(selection.attempted.values()) * len(LOOP_PERMUTATIONS)
        print(
            f"\n{len(failures)} of {measured} candidates have no runtime "
            "(the compiler refused their C++, or their kernel crashed):",
            flush=True,
        )
        for line in _failure_summary(failures):
            print(f"  {line}", flush=True)
    scored = sum(selection.scored.values())
    if scored < args.workloads:
        print(
            f"\nScored {scored} workloads of the {args.workloads} requested: "
            + ", ".join(
                f"{template} {selection.scored[template]} of "
                f"{selection.attempted[template]} measured"
                for template in templates
            ),
            flush=True,
        )

    output_path = Path(args.output_json) if args.output_json else None
    try:
        # Every requested template needs a scored workload, and at least half the
        # requested workloads must be scored, judged on the workloads the mean is
        # taken over.
        baseline = _DefaultIncumbent(
            runtime_tables,
            args.score_stage,
            templates,
            minimum_scored=max(1, args.workloads // 2),
        )
    except IncompleteComparison as incomplete:
        print(
            "\nThe comparison is incomplete, so no constants are recommended:",
            flush=True,
        )
        for reason in incomplete.reasons:
            print(f"  {reason}", flush=True)
        if output_path is not None:
            _dump_result_json(
                incomplete,
                runtime_tables,
                args.score_stage,
                templates,
                output_path,
                failures,
                requested_workloads=args.workloads,
                attempted=selection.attempted,
            )
            print(f"\nWrote tuning report: {output_path}", flush=True)
        return EXIT_INCOMPLETE

    print(
        f"\nBaseline default-constants score "
        f"({args.score_stage} stage): {baseline.score:.6f}"
    )
    unscored = [
        name for name in baseline.default.selected if name not in baseline.scored
    ]
    if unscored:
        print(
            f"The default constants' selected loop order has no runtime on "
            f"{len(unscored)} of {len(runtime_tables)} workloads, which are not "
            "scored; there too, constants whose selected order does worse (crashes "
            "where the defaults' order was refused, or is not known to do as well) "
            "are never reported: " + _describe_no_runtime(baseline.default, unscored),
            flush=True,
        )

    if args.method == "optuna":
        result = _run_optuna_search(
            runtime_tables=runtime_tables,
            trials=args.trials,
            seed=args.seed,
            score_stage=args.score_stage,
            templates=templates,
        )
    else:
        result = _run_random_search(
            runtime_tables=runtime_tables,
            trials=args.trials,
            seed=args.seed,
            score_stage=args.score_stage,
            templates=templates,
        )

    print("\nBest tuning result")
    print(f"method: {result.method}")
    print(f"trials: {result.trials}")
    print(f"mean selected/oracle runtime ratio: {result.best_score:.6f}")
    if result.best_is_default:
        print("no trial ranked before the default constants, which are kept")
    for key, value in dataclasses.asdict(result.best_params).items():
        print(f"{key}: {value}")

    if output_path is not None:
        _dump_result_json(
            result,
            runtime_tables,
            args.score_stage,
            templates,
            output_path,
            failures,
            requested_workloads=args.workloads,
            attempted=selection.attempted,
        )
        print(f"\nWrote tuning report: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
