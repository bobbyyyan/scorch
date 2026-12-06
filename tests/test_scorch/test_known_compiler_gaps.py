import re

import pytest
import torch

import scorch
from scorch import STensor
from scorch._core.compiler.cin import (
    ForAll,
    IndexVar,
    Operation,
    TensorAssign,
    TensorVar,
)
from scorch._core.compiler.cin_analysis import canonical_cin_dump
from scorch._core.compiler.compile_options import CompileOptions
from scorch.exceptions import (
    SparseSolveUnsupportedError,
    TensorIndexError,
    defect_code,
)
from scorch._core.ops import lower_and_exec_cin


def _build_spmm_cin(
    fmt_out: str,
    fmt_a: str,
    fmt_b: str,
    mode_order_out,
    mode_order_a,
    mode_order_b,
):
    i = IndexVar("i")
    j = IndexVar("j")
    k = IndexVar("k")

    C = TensorVar("C", fmt=fmt_out, mode_order=mode_order_out)
    A = TensorVar("A", fmt=fmt_a, mode_order=mode_order_a)
    B = TensorVar("B", fmt=fmt_b, mode_order=mode_order_b)

    stmt = TensorAssign(C[i, k], A[i, j] * B[j, k], op=Operation.ADD)
    return ForAll(i, ForAll(j, ForAll(k, stmt)))


def _build_broadcast_rhs_vec_cin(
    fmt_out: str,
    fmt_a: str,
    fmt_b: str,
    mode_order_out,
    mode_order_a,
):
    i = IndexVar("i")
    j = IndexVar("j")
    k = IndexVar("k")

    C = TensorVar("C", fmt=fmt_out, mode_order=mode_order_out)
    A = TensorVar("A", fmt=fmt_a, mode_order=mode_order_a)
    b = TensorVar("b", fmt=fmt_b, mode_order=[0])

    stmt = TensorAssign(C[i, k], A[i, j] * b[j], op=Operation.ADD)
    return ForAll(i, ForAll(j, ForAll(k, stmt)))


def _build_broadcast_lhs_vec_cin(
    fmt_out: str,
    fmt_a: str,
    fmt_b: str,
    mode_order_out,
    mode_order_b,
):
    i = IndexVar("i")
    j = IndexVar("j")
    k = IndexVar("k")

    C = TensorVar("C", fmt=fmt_out, mode_order=mode_order_out)
    a = TensorVar("a", fmt=fmt_a, mode_order=[0])
    B = TensorVar("B", fmt=fmt_b, mode_order=mode_order_b)

    stmt = TensorAssign(C[i, k], a[i] * B[j, k], op=Operation.ADD)
    return ForAll(i, ForAll(j, ForAll(k, stmt)))


def test_known_gap_spmm_transposed_mode_order():
    torch.manual_seed(0)
    n = 16
    a_torch = torch.rand(n, n)
    b_torch = torch.rand(n, n) * (torch.rand(n, n) > 0.9)

    a = STensor.from_torch(a_torch, "A", mode_order=[1, 0]).to_dense()
    b = STensor.from_torch(b_torch, "B", mode_order=[1, 0]).to_sparse("ds")

    cin_stmt = _build_spmm_cin(
        fmt_out="dd",
        fmt_a="dd",
        fmt_b="ds",
        mode_order_out=[1, 0],
        mode_order_a=[1, 0],
        mode_order_b=[1, 0],
    )
    cin_before = canonical_cin_dump(cin_stmt)
    input_mode_orders = (a.mode_order, b.mode_order)
    result = lower_and_exec_cin(cin_stmt, (n, n), a, b)
    expected = torch.matmul(a_torch, b_torch)
    assert torch.allclose(result.to_torch(layout=torch.strided), expected, atol=1e-4, rtol=1e-4)
    assert canonical_cin_dump(cin_stmt) == cin_before
    assert (a.mode_order, b.mode_order) == input_mode_orders


def test_known_gap_broadcast_rhs_vector():
    torch.manual_seed(1)
    n = 16
    a_torch = torch.rand(n, n) * (torch.rand(n, n) > 0.9)
    b_torch = torch.rand(n) * (torch.rand(n) > 0.9)

    a = STensor.from_torch(a_torch, "A", mode_order=[0, 1]).to_sparse("ds")
    b = STensor.from_torch(b_torch, "b").to_sparse("s")

    cin_stmt = _build_broadcast_rhs_vec_cin(
        fmt_out="dd",
        fmt_a="ds",
        fmt_b="s",
        mode_order_out=[0, 1],
        mode_order_a=[0, 1],
    )
    result = lower_and_exec_cin(cin_stmt, (n, n), a, b)

    row = torch.matmul(a_torch, b_torch).reshape(n, 1)
    expected = row.repeat(1, n)
    assert torch.allclose(result.to_torch(layout=torch.strided), expected, atol=1e-4, rtol=1e-4)


def test_known_gap_broadcast_lhs_vector():
    torch.manual_seed(2)
    n = 16
    a_torch = torch.rand(n) * (torch.rand(n) > 0.9)
    b_torch = torch.rand(n, n)

    a = STensor.from_torch(a_torch, "a").to_sparse("s")
    b = STensor.from_torch(b_torch, "B", mode_order=[1, 0]).to_dense()

    cin_stmt = _build_broadcast_lhs_vec_cin(
        fmt_out="dd",
        fmt_a="s",
        fmt_b="dd",
        mode_order_out=[1, 0],
        mode_order_b=[1, 0],
    )
    result = lower_and_exec_cin(cin_stmt, (n, n), a, b)

    expected = a_torch.reshape(n, 1) * b_torch.sum(dim=0).reshape(1, n)
    assert torch.allclose(result.to_torch(layout=torch.strided), expected, atol=1e-4, rtol=1e-4)


@pytest.mark.xfail(
    raises=TensorIndexError,
    strict=True,
    reason="a result stored sd with a reduction loop between its compressed row level "
    "and its dense leaf appends the row once per iteration of that loop; the "
    "result's validation rejects it (compressed_coordinates_unordered)",
)
@pytest.mark.parametrize("arm", [0, 1])
def test_known_gap_sd_result_with_a_reduction_below_its_compressed_level(
    monkeypatch, arm
):
    """A = B C with A stored sd (compressed rows, dense columns), B and C stored ds,
    the loop order i, k, j and a plain assignment (codegen/test_matmul_operations.py's
    test_spmm_sd_ds_ds, which only lowers it), executed in both automatic arms.  The
    kernel appends row i of A inside the loop over k, once per nonzero B[i, k], so the
    row level holds repeated coordinates.  The lowering refuses a reduction loop
    around the append only when the result's last level is compressed or coordinate
    (unscheduled_sparse_result_reduction); here the last level is dense.  The shipped
    compiler the series starts from fails the same way.  When the lowering computes
    this program, or refuses it with a code, this test fails under strict=True:
    update it then.  Compared with a float64 reference to a relative 1e-12; every
    operand entry is nonnegative, so no sum cancels."""
    n, inner, m = 7, 6, 5
    generator = torch.Generator().manual_seed(16)
    b = torch.rand(n, inner, generator=generator, dtype=torch.float64)
    b[b < 0.5] = 0.0
    b[1] = 0.0
    c = torch.rand(inner, m, generator=generator, dtype=torch.float64)
    c[c < 0.4] = 0.0

    i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
    A = TensorVar("A", fmt=["sparse", "dense"], shape=(n, m), dtype=torch.float64)
    B = TensorVar("B", fmt=["dense", "sparse"], shape=(n, inner), dtype=torch.float64)
    C = TensorVar("C", fmt=["dense", "sparse"], shape=(inner, m), dtype=torch.float64)
    A[i, j] = B[i, k] * C[k, j]
    cin_stmt = ForAll(i, ForAll(k, ForAll(j, A._assignment)))

    monkeypatch.setenv("SCORCH_REGBLOCK", str(arm))
    assert CompileOptions.from_environment().scheduler.regblock_enabled == bool(arm)
    try:
        result = lower_and_exec_cin(
            cin_stmt,
            (n, m),
            STensor.from_torch(b).to_sparse("ds"),
            STensor.from_torch(c).to_sparse("ds"),
        )
    except TensorIndexError as error:
        # Only this rejection is the gap; any other code fails the test (an
        # AssertionError is not the xfail's TensorIndexError).
        assert defect_code(error) == "compressed_coordinates_unordered", error
        raise

    got = result.to_torch(layout=torch.strided)
    got = got if got.layout == torch.strided else got.to_dense()
    assert got.shape == (n, m)
    assert torch.isfinite(got).all(), got
    assert torch.allclose(got, b @ c, rtol=1e-12, atol=0.0), (got, b @ c)


def _spsolve_system():
    """A 6 x 6 float64 matrix with a dominant diagonal, and a right-hand side."""

    generator = torch.Generator().manual_seed(81)
    dense = torch.rand(6, 6, generator=generator, dtype=torch.float64)
    dense = dense + 16 * torch.eye(6, dtype=torch.float64)
    return dense, torch.rand(6, generator=generator, dtype=torch.float64)


@pytest.mark.xfail(
    raises=SparseSolveUnsupportedError,
    strict=True,
    reason="Scorch has no sparse solver: scorch.sparse.spsolve refuses an STensor "
    "system (spsolve_unsupported)",
)
def test_known_gap_spsolve_of_an_stensor_system():
    """scorch.sparse.spsolve of a CSR STensor and a dense right-hand side.  Scorch has
    no sparse solver, and torch has none on CPU, so the call is refused with
    spsolve_unsupported (test_sparse_spsolve_refusal.py).  When Scorch solves it, this
    test passes and strict=True fails it: update it then."""

    dense, rhs = _spsolve_system()
    got = scorch.sparse.spsolve(STensor.from_torch(dense.to_sparse_csr()), rhs)
    torch.testing.assert_close(got, torch.linalg.solve(dense, rhs))


@pytest.mark.xfail(
    raises=TypeError,
    strict=True,
    reason="torch.sparse.spsolve itself (not scorch.sparse.spsolve) given an STensor "
    "raises torch's uncoded TypeError: STensor has no __torch_function__ yet, the "
    "drop-in work of item 81 (j)",
)
def test_known_gap_torch_spsolve_of_an_stensor():
    """torch's own torch.sparse.spsolve given a CSR STensor.  torch's argument parser
    raises "argument 'A' (position 1) must be Tensor, not STensor", a TypeError with no
    code.  Once STensor's __torch_function__ takes the call, it should be refused as
    scorch.sparse.spsolve refuses it; this test then passes and strict=True fails it:
    update it then.  scorch.sparse.spsolve must then check for an STensor operand
    before it asks has_torch_function: otherwise it hands the call to
    torch.sparse.spsolve, whose override protocol calls STensor.__torch_function__,
    which can call scorch.sparse.spsolve again without end."""

    dense, rhs = _spsolve_system()
    with pytest.raises(SparseSolveUnsupportedError) as caught:
        torch.sparse.spsolve(STensor.from_torch(dense.to_sparse_csr()), rhs)
    assert defect_code(caught.value) == "spsolve_unsupported"


def _with_scheduler_workspace(cin_stmt):
    """``cin_stmt`` with the dense workspace the scheduler inserts for its loop order
    (as tools/tune_scheduler.py builds each candidate)."""

    from scorch._core.compiler.scheduler import Scheduler

    loop_order_vars, _ = Scheduler._extract_loop_chain(cin_stmt)
    assert Scheduler.should_insert_workspace(cin_stmt, loop_order_vars)
    return Scheduler.insert_workspace(cin_stmt, allow_dense=True)


def _broadcast_rhs_csr_operands():
    torch.manual_seed(3)
    n = 16
    a_torch = torch.rand(n, n) * (torch.rand(n, n) > 0.8)
    b_torch = torch.rand(n)
    a = STensor.from_torch(a_torch, "A").to_sparse("ds")
    b = STensor.from_torch(b_torch, "b")
    statement = _build_broadcast_rhs_vec_cin(
        fmt_out="dd", fmt_a="ds", fmt_b="d", mode_order_out=[0, 1], mode_order_a=[0, 1]
    )
    return statement, (a, b), n


def _transposed_rhs_operands():
    torch.manual_seed(4)
    n = 16
    a_torch = torch.rand(n, n) * (torch.rand(n, n) > 0.8)
    b_torch = torch.rand(n, n) * (torch.rand(n, n) > 0.8)
    a = STensor.from_torch(a_torch, "A", mode_order=[1, 0]).to_sparse("ds")
    b = STensor.from_torch(b_torch, "B").to_sparse("oo")
    i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
    C = TensorVar("C", fmt="dd", mode_order=[0, 1])
    A = TensorVar("A", fmt="ds", mode_order=[1, 0])
    B = TensorVar("B", fmt="oo", mode_order=[0, 1])
    statement = ForAll(
        i,
        ForAll(
            j, ForAll(k, TensorAssign(C[i, k], A[i, j] * B[k, j], op=Operation.ADD))
        ),
    )
    return statement, (a, b), n


# A name the compiler reports as used and never declared: clang's wording, then GCC's
# (which quotes with ASCII apostrophes in the C locale and with U+2018/U+2019 otherwise).
_UNDECLARED_NAME = re.compile(
    r"use of undeclared identifier '(\w+)'"
    r"|[\u2018'](\w+)[\u2019'] was not declared in this scope"
)


def _undeclared_names(message: str) -> set:
    return {clang or gcc for clang, gcc in _UNDECLARED_NAME.findall(message)}


@pytest.mark.xfail(
    raises=scorch.exceptions.ScorchRuntimeError,
    strict=True,
    reason="the shipped lowering of a statement with the dense workspace "
    "Scheduler.insert_workspace(allow_dense=True) inserts emits C++ that uses position "
    "and size variables it never declares (wksp0_size; pA0, pB0, pB1_end), so the "
    "kernel does not compile (jit_build_failed). "
    "tools/tune_scheduler.py records these loop orders as refused builds",
)
@pytest.mark.parametrize(
    "operands, undeclared",
    (
        (_broadcast_rhs_csr_operands, {"wksp0_size"}),
        (_transposed_rhs_operands, {"pA0", "pB0", "pB1_end"}),
    ),
    ids=("broadcast_rhs_csr_ijk", "transposed_rhs_csr_10_coo_ijk"),
)
def test_known_gap_a_scheduler_inserted_dense_workspace_emits_undeclared_names(
    operands, undeclared
):
    statement, inputs, n = operands()
    try:
        lower_and_exec_cin(_with_scheduler_workspace(statement), (n, n), *inputs)
    except scorch.exceptions.ScorchRuntimeError as error:
        assert defect_code(error) == "jit_build_failed"
        # The compiler names some of the undeclared variables, and nothing else as
        # undeclared, in either compiler's wording.
        named = _undeclared_names(str(error))
        assert named and named <= undeclared, named
        raise
