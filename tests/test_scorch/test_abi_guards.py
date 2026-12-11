"""The native index validator rejects every invalid operand, at both screen sizes.

The screens in ``native_abi.h`` fold every violation into an OR / min / max
accumulator and hand off to the serial loop for the message. They split across
threads only above ``SCORCH_ABI_VALIDATE_GRAIN``, so each battery runs at a size below
the grain (serial) and one above it (parallel): a screen wrong only when parallel
would pass every small case.

Most cases call ``scorch_ops`` directly, so the native validator is what is under
test, not a Python-side narrowing; that covers the prebuilt kernels. The last group
covers generated kernels, which compile the validator from ``native_abi.h``'s text
inside the kernel with the JIT's compiler and flags, so a screen right in
``scorch_ops`` and wrong there would pass every other case.

A kernel states what it needs of each row. One that merges or searches a row needs its
coordinates strictly increasing (ordered and unique: a repeated coordinate would make a merged
kernel miscompute), so its ordering rejections carry "must be strictly increasing"
(``STRICT``, the legacy SpMM binding). The v2 SpMM sums a row's entries wherever they sit, so it
takes a row in any order and refuses only a coordinate held twice, with "must be distinct within
each CSR row" (``ANY_ORDER``). Each sortedness case runs against both. A repeat across a row
boundary is legal for both.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse
import torch

import scorch
import scorch_ops as ops
from scorch import STensor

ORDER_MSG = "must be strictly increasing"
DISTINCT_MSG = "must be distinct within each CSR row"
STRICT = "spmm_csr_float"  # needs each row ordered and unique
ANY_ORDER = "spmm_csr_float_v2"  # needs each row unique, in any order
KERNELS = [STRICT, ANY_ORDER]

SERIAL_AND_PARALLEL = [
    pytest.param(64, 4, id="serial"),
    pytest.param(40000, 16, id="parallel"),
]
SORTEDNESS_SIZES = [
    pytest.param(64, 4, id="serial"),
    pytest.param(20000, 8, id="parallel"),
]


def csr_args(M, J, N, pos, crd, val, idtype=np.int32):
    return dict(
        result_shape=[M, N],
        A_shape=[M, J],
        A_mode_indices=[
            [],
            [
                torch.from_numpy(pos.astype(idtype)),
                torch.from_numpy(crd.astype(idtype)),
            ],
        ],
        A_values=torch.from_numpy(val.astype(np.float32)),
        B_shape=[J, N],
        B_mode_indices=[[], []],
        B_values=torch.zeros((J, N), dtype=torch.float32).reshape(-1),
    )


def spmm(M, pos, crd, val, idtype=np.int32, J=None, N=8, kernel=ANY_ORDER):
    return getattr(ops, kernel)(**csr_args(M, J or M, N, pos, crd, val, idtype))


def descent_is_refused(kernel, call):
    """A row out of order: refused by a kernel that needs order, taken by one that does not."""
    if kernel == STRICT:
        with pytest.raises(Exception, match=ORDER_MSG):
            call()
    else:
        call()


def duplicate_is_refused(kernel, call):
    with pytest.raises(Exception, match=ORDER_MSG if kernel == STRICT else DISTINCT_MSG):
        call()


def banded(M, deg):
    """A valid CSR with ``deg`` sorted columns per row."""
    pos = np.arange(M + 1, dtype=np.int64) * deg
    start = np.arange(M) % max(1, M - deg)
    crd = (start[:, None] + np.arange(deg)[None, :]).reshape(-1)
    return pos, crd.astype(np.int64), np.ones(M * deg)


def restarting(M, deg):
    """Every row holds columns 0..deg-1, so every row boundary is a descent."""
    pos = np.arange(M + 1, dtype=np.int64) * deg
    return pos, np.tile(np.arange(deg, dtype=np.int64), M), np.ones(M * deg)


def every_other_row_empty(M, deg):
    pos = np.zeros(M + 1, dtype=np.int64)
    k = 0
    for i in range(M):
        pos[i] = k
        if i % 2 == 0:
            k += deg
    pos[M] = k
    crd = np.tile(np.arange(deg, dtype=np.int64), (M + 1) // 2)[:k]
    return pos, crd, np.ones(k)


# ---------------------------------------------------------------------------
# CSR: bounds, spans, int32 narrowing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("M,deg", SERIAL_AND_PARALLEL)
@pytest.mark.parametrize("idtype", [np.int32, np.int64])
def test_valid_csr_is_accepted(M, deg, idtype):
    pos, crd, val = banded(M, deg)
    spmm(M, pos, crd, val, idtype)


@pytest.mark.parametrize("M,deg", SERIAL_AND_PARALLEL)
@pytest.mark.parametrize("column", ["past_the_end", "negative"])
def test_column_out_of_range(M, deg, column):
    pos, crd, val = banded(M, deg)
    crd[len(crd) // 2] = M if column == "past_the_end" else -1
    with pytest.raises(Exception, match=r"outside \[0,"):
        spmm(M, pos, crd, val)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("M,deg", SERIAL_AND_PARALLEL)
def test_unsorted_row(M, deg, kernel):
    pos, crd, val = banded(M, deg)
    lo = int(pos[M // 2])
    assert crd[lo] != crd[lo + 1]
    crd[lo], crd[lo + 1] = crd[lo + 1], crd[lo]
    descent_is_refused(kernel, lambda: spmm(M, pos, crd, val, kernel=kernel))


@pytest.mark.parametrize("M,deg", SERIAL_AND_PARALLEL)
def test_first_position_not_zero(M, deg):
    pos, crd, val = banded(M, deg)
    pos[0] = 1
    with pytest.raises(Exception, match=r"positions\[0\] must be 0"):
        spmm(M, pos, crd, val)


@pytest.mark.parametrize("M,deg", SERIAL_AND_PARALLEL)
@pytest.mark.parametrize("where", ["negative_position", "terminal_past_nnz"])
def test_invalid_span(M, deg, where):
    # A negative position is caught by the span check. (A span that merely goes
    # backwards trips the sortedness check first, because the previous row's range
    # then runs into the next row's coordinates.)
    pos, crd, val = banded(M, deg)
    if where == "negative_position":
        pos[M // 2] = -1
    else:
        pos[M] += 5
    with pytest.raises(Exception, match="invalid CSR span"):
        spmm(M, pos, crd, val)


# A kernel that reads int32 index arrays narrows an int64 pair and refuses a coordinate int32
# cannot hold; the v2 SpMM reads the pair as it is, and refuses the same coordinate as one
# outside the operand's columns.
INT64_REFUSAL = {STRICT: "cannot be represented as int32", ANY_ORDER: "is outside"}


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("M,deg", SERIAL_AND_PARALLEL)
@pytest.mark.parametrize("value", [2**31 + 7, -(2**31) - 7])
def test_int64_coordinate_not_representable(M, deg, value, kernel):
    pos, crd, val = banded(M, deg)
    crd[len(crd) // 2] = value
    with pytest.raises(Exception, match=INT64_REFUSAL[kernel]):
        spmm(M, pos, crd, val, np.int64, kernel=kernel)


# ---------------------------------------------------------------------------
# Sortedness: the screen counts non-increases and subtracts those on row boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("M,deg", SORTEDNESS_SIZES)
def test_descent_at_every_boundary_is_legal(M, deg, kernel):
    spmm(M, *restarting(M, deg), kernel=kernel)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("M,deg", SORTEDNESS_SIZES)
@pytest.mark.parametrize("row", ["middle", "first", "last"])
def test_descent_inside_a_row(M, deg, row, kernel):
    pos, crd, val = restarting(M, deg)
    lo = int(pos[{"middle": M // 2, "first": 0, "last": M - 1}[row]])
    crd[lo], crd[lo + 1] = crd[lo + 1], crd[lo]
    descent_is_refused(kernel, lambda: spmm(M, pos, crd, val, kernel=kernel))


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("M,deg", SORTEDNESS_SIZES)
def test_empty_rows(M, deg, kernel):
    # A boundary position shared by two rows must not be counted twice.
    pos, crd, val = every_other_row_empty(M, deg)
    spmm(M, pos, crd, val, kernel=kernel)
    mid = (len(crd) // deg // 2) * deg
    descent = crd.copy()
    descent[mid], descent[mid + 1] = descent[mid + 1], descent[mid]
    descent_is_refused(kernel, lambda: spmm(M, pos, descent, val, kernel=kernel))
    duplicate = crd.copy()
    duplicate[mid + 1] = duplicate[mid]
    duplicate_is_refused(kernel, lambda: spmm(M, pos, duplicate, val, kernel=kernel))


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("M,deg", SORTEDNESS_SIZES)
@pytest.mark.parametrize(
    "row,offset", [("middle", 1), ("middle", 2), ("first", 1), ("last", 1)]
)
def test_duplicate_inside_a_row(M, deg, row, offset, kernel):
    # The cases that separate counting non-increases from counting descents: a screen
    # that counted only descents would accept every one of them.
    pos, crd, val = restarting(M, deg)
    lo = int(pos[{"middle": M // 2, "first": 0, "last": M - 1}[row]])
    crd[lo + offset] = crd[lo + offset - 1]
    duplicate_is_refused(kernel, lambda: spmm(M, pos, crd, val, kernel=kernel))


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("M,deg", SORTEDNESS_SIZES)
def test_duplicate_at_row_boundaries_is_legal(M, deg, kernel):
    # Row i+1 starts on the column row i ended on, so most boundaries carry a repeat,
    # all legal (two rows may share a column). A screen that counted non-increases
    # without subtracting the boundary ones would reject this matrix. The starts
    # advance by deg-1 and wrap, so a few boundaries do not repeat; the count is
    # asserted, so the case cannot degenerate into one with no boundary repeats.
    J = M
    starts = (np.arange(M, dtype=np.int64) * (deg - 1)) % max(1, J - deg + 1)
    pos = np.arange(M + 1, dtype=np.int64) * deg
    crd = (starts[:, None] + np.arange(deg, dtype=np.int64)[None, :]).reshape(-1)
    repeats = int(np.sum(crd[pos[1:M] - 1] == crd[pos[1:M]]))
    assert int(crd.max()) < J and repeats > 0
    val = np.ones(M * deg)
    spmm(M, pos, crd, val, kernel=kernel)
    bad = crd.copy()
    lo = int(pos[M // 2])
    bad[lo + 1] = bad[lo]
    duplicate_is_refused(kernel, lambda: spmm(M, pos, bad, val, kernel=kernel))


# ---------------------------------------------------------------------------
# The validation memo
# ---------------------------------------------------------------------------

MEMO_M, MEMO_DEG = 2000, 8

# A defect each kernel refuses, put in row 1: a descent for the kernel that needs order, a
# repeated coordinate for the one that does not. (kernel, defect, message)
MEMO_CASES = [
    pytest.param(STRICT, "descent", ORDER_MSG, id="strict-descent"),
    pytest.param(ANY_ORDER, "duplicate", DISTINCT_MSG, id="any_order-duplicate"),
]


def plant(crd, defect, at=MEMO_DEG):
    bad = crd.copy()
    if defect == "descent":
        bad[at], bad[at + 1] = bad[at + 1], bad[at]
    else:
        bad[at + 1] = bad[at]
    return bad


@pytest.mark.parametrize("kernel,defect,message", MEMO_CASES)
def test_memo_validates_fresh_tensors_and_reused_ones(kernel, defect, message):
    # Distinct tensors with the same contents are each validated (storage addresses
    # are recycled, so a cached verdict must not carry over), and reused tensors,
    # served by the memo, keep their verdict.
    pos, crd, val = restarting(MEMO_M, MEMO_DEG)
    bad = plant(crd, defect)
    for _ in range(3):
        spmm(MEMO_M, pos, crd, val, kernel=kernel)
        with pytest.raises(Exception, match=message):
            spmm(MEMO_M, pos, bad, val, kernel=kernel)
    good_args = csr_args(MEMO_M, MEMO_M, 8, pos, crd, val)
    bad_args = csr_args(MEMO_M, MEMO_M, 8, pos, bad, val)
    for _ in range(3):
        getattr(ops, kernel)(**good_args)
        with pytest.raises(Exception, match=message):
            getattr(ops, kernel)(**bad_args)


def test_memo_blind_spot_is_only_a_kept_verdict():
    # Documented limit: a write through the NumPy buffer a tensor aliases does not
    # bump torch's version counter, so the memo may keep the earlier verdict. What it
    # must not do is anything other than accept (the kept verdict) or reject.
    pos, crd, val = restarting(MEMO_M, MEMO_DEG)
    shared = crd.astype(np.int32)
    args = csr_args(MEMO_M, MEMO_M, 8, pos, crd, val)
    args["A_mode_indices"][1][1] = torch.from_numpy(shared)
    ops.spmm_csr_float_v2(**args)
    shared[MEMO_DEG], shared[MEMO_DEG + 1] = shared[MEMO_DEG + 1], shared[MEMO_DEG]
    try:
        ops.spmm_csr_float_v2(**args)
    except Exception as exc:  # noqa: BLE001 - a rejection is the other allowed outcome
        assert ORDER_MSG in str(exc) or DISTINCT_MSG in str(exc)


@pytest.mark.parametrize("kernel,defect,message", MEMO_CASES)
def test_memo_keeps_views_of_one_buffer_apart(kernel, defect, message):
    # Two coordinate tensors that view one buffer share a storage, the memo's key;
    # the recorded data pointer keeps their verdicts apart.
    M, deg, N = MEMO_M, MEMO_DEG, 8
    nnz = M * deg
    ok = np.tile(np.arange(deg, dtype=np.int32), M)
    bad = plant(ok, defect, deg)
    buf = torch.from_numpy(np.concatenate([ok, bad]))
    pos = torch.from_numpy(np.arange(M + 1, dtype=np.int32) * deg)
    val = torch.ones(nnz)
    B = torch.zeros(M * N)

    def call(view):
        return getattr(ops, kernel)(
            result_shape=[M, N],
            A_shape=[M, M],
            A_mode_indices=[[], [pos, view]],
            A_values=val,
            B_shape=[M, N],
            B_mode_indices=[[], []],
            B_values=B,
        )

    for _ in range(3):
        call(buf[:nnz])
        with pytest.raises(Exception, match=message):
            call(buf[nnz:])


@pytest.mark.parametrize("kernel,defect,message", MEMO_CASES)
def test_memo_switch_restores_validation_on_every_call(kernel, defect, message):
    # SCORCH_ABI_VALIDATE_MEMO=0 is read once per process, so it is set in a child.
    plant_line = (
        "crd[deg], crd[deg + 1] = crd[deg + 1], crd[deg]\n"
        if defect == "descent"
        else "crd[deg + 1] = crd[deg]\n"
    )
    src = (
        "import numpy as np, torch, scorch, scorch_ops as ops\n"
        f"M, deg = {MEMO_M}, {MEMO_DEG}\n"
        "pos = np.arange(M + 1, dtype=np.int32) * deg\n"
        "crd = np.tile(np.arange(deg, dtype=np.int32), M)\n"
        "a = dict(result_shape=[M, 8], A_shape=[M, M],\n"
        "         A_mode_indices=[[], [torch.from_numpy(pos), torch.from_numpy(crd)]],\n"
        "         A_values=torch.ones(M * deg), B_shape=[M, 8], B_mode_indices=[[], []],\n"
        "         B_values=torch.zeros(M * 8))\n"
        f"ops.{kernel}(**a)\n"
        + plant_line
        + "try:\n"
        f"    ops.{kernel}(**a)\n"
        "    print('ACCEPTED')\n"
        "except Exception as e:\n"
        f"    print('REJECTED' if {message!r} in str(e) else 'OTHER: ' + str(e))\n"
    )
    env = dict(os.environ, SCORCH_ABI_VALIDATE_MEMO="0")
    run = subprocess.run(
        [sys.executable, "-c", src],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().splitlines()[-1] == "REJECTED"


# ---------------------------------------------------------------------------
# int64 -> int32 narrowing, memoized and shared across calls
# ---------------------------------------------------------------------------


def _dense_reference(M, pos, crd, val, N=8):
    a = scipy.sparse.csr_matrix((val, crd, pos), shape=(M, M)).astype(np.float64)
    return a @ np.ones((M, N))


def _result(out, M, N=8):
    return out.storage.value.numpy().reshape(M, N)


def test_narrowed_indices_stay_correct_and_unshared():
    M, deg, N = 512, 8, 8
    pos, crd, val = banded(M, deg)
    p64, c64 = torch.from_numpy(pos.copy()), torch.from_numpy(crd.copy())
    v32 = torch.from_numpy(val.astype(np.float32))

    def call():
        return ops.spmm_csr_float_v2(
            result_shape=[M, N],
            A_shape=[M, M],
            A_mode_indices=[[], [p64, c64]],
            A_values=v32,
            B_shape=[M, N],
            B_mode_indices=[[], []],
            B_values=torch.ones(M * N),
        )

    ref = _dense_reference(M, pos, crd, val)
    for _ in range(3):
        np.testing.assert_allclose(_result(call(), M), ref, rtol=1e-5)
    # The kernel gets the shared narrowed copy; the caller's arrays are untouched.
    assert (p64.numpy() == pos).all() and (c64.numpy() == crd).all()

    # An in-place edit through torch must invalidate the narrowed copy. Moving row 0's
    # last entry up one column keeps the row strictly increasing and changes the
    # product.
    moved = crd.copy()
    moved[int(pos[1]) - 1] += 1
    assert (np.diff(moved[pos[0] : pos[1]]) > 0).all()
    c64.copy_(torch.from_numpy(moved))
    np.testing.assert_allclose(
        _result(call(), M), _dense_reference(M, pos, moved, val), rtol=1e-5
    )

    # Clearing the memo empties it and changes no result.
    assert ops.abi_memo_size() > 0
    ops.abi_memo_clear()
    assert ops.abi_memo_size() == 0
    np.testing.assert_allclose(
        _result(call(), M), _dense_reference(M, pos, moved, val), rtol=1e-5
    )


@pytest.mark.parametrize("kernel", KERNELS)
def test_unnarrowable_indices_are_rejected_on_every_call(kernel):
    # No verdict may be cached for an array that failed to narrow, or failed its bounds check.
    M, deg = 512, 8
    pos, crd, val = banded(M, deg)
    crd[len(crd) // 2] = 2**31
    for _ in range(2):
        with pytest.raises(Exception, match=INT64_REFUSAL[kernel]):
            spmm(M, pos, crd, val, np.int64, kernel=kernel)


# ---------------------------------------------------------------------------
# COO
# ---------------------------------------------------------------------------


def _coo(M=256, nnz=2048):
    rng = np.random.default_rng(11)
    rows = np.sort(rng.integers(0, M, size=nnz))
    cols = np.zeros(nnz, dtype=np.int64)
    for r in range(M):
        idx = np.flatnonzero(rows == r)
        if idx.size:
            cols[idx] = np.sort(rng.choice(M, size=idx.size, replace=False))
    return rows, cols


def _coo_args(rows, cols, M=256):
    val = torch.ones(rows.size)
    r = torch.from_numpy(rows.astype(np.int32))
    c = torch.from_numpy(cols.astype(np.int32))
    return dict(
        result_shape=[M, M],
        A_shape=[M, M],
        A_mode_indices=[[r], [c]],
        A_values=val,
        B_shape=[M, M],
        B_mode_indices=[[r], [c]],
        B_values=val,
    )


def test_coo_screens():
    rows, cols = _coo()
    for _ in range(3):  # cold, then served by the memo
        ops.spmspm_coo_float(**_coo_args(rows, cols))
    oob = cols.copy()
    oob[len(oob) // 2] = 256
    with pytest.raises(Exception, match="is outside"):
        ops.spmspm_coo_float(**_coo_args(rows, oob))
    unordered = rows.copy()
    p = len(rows) // 2
    unordered[p], unordered[p + 1] = unordered[p + 1] + 1, unordered[p]
    with pytest.raises(Exception, match="lexicographically ordered"):
        ops.spmspm_coo_float(**_coo_args(unordered, cols))
    # A descent in the last level only: the row array still ascends, so only the
    # lexicographic check catches it.
    same = np.flatnonzero(np.diff(rows) == 0)
    q = int(same[len(same) // 2])
    inner = cols.copy()
    inner[q], inner[q + 1] = inner[q + 1], inner[q]
    assert inner[q] > inner[q + 1]
    with pytest.raises(Exception, match="lexicographically ordered"):
        ops.spmspm_coo_float(**_coo_args(rows, inner))


# ---------------------------------------------------------------------------
# inference_mode: version counters are disabled, and both memos key on them
# ---------------------------------------------------------------------------


def test_validation_and_narrowing_under_inference_mode():
    M, deg, N = 512, 4, 8
    pos, crd, val = restarting(M, deg)
    with torch.inference_mode():
        for _ in range(3):
            spmm(M, pos, crd, val)
        t = torch.sparse_csr_tensor(
            torch.from_numpy(pos),
            torch.from_numpy(crd),
            torch.from_numpy(val.astype(np.float32)),
            size=(M, M),
            check_invariants=False,
        )
        A = STensor.from_torch(t)
        for _ in range(3):
            out = scorch.matmul(A, torch.ones(M, N))
    np.testing.assert_allclose(
        out.numpy(), _dense_reference(M, pos, crd, val), rtol=1e-5
    )


# ---------------------------------------------------------------------------
# Generated kernels: the validator compiled inside the kernel
# ---------------------------------------------------------------------------


def _vector_route():
    """``einsum('i,i->i')`` over compressed vectors: one compressed level."""
    da = torch.zeros(12)
    da[0::2] = torch.arange(1, 7, dtype=torch.float32)
    db = torch.zeros(12)
    db[0:5] = 2.0
    a = STensor.from_torch(da).to_sparse("s")
    b = STensor.from_torch(db).to_sparse("s")
    # STensor.index and storage.mode_indices return fresh tensors; the arrays the
    # kernel reads are storage.index._mode_indices.
    return (
        a.storage.index._mode_indices[0],
        (lambda: scorch.einsum("i,i->i", a, b, format="s").values.tolist()),
        12,
    )


def _matrix_route():
    """DCSR times dense with a dense result: two levels, so the violation can sit
    under a clean level 0."""
    dense = torch.zeros(6, 8)
    for r in range(6):
        for c in (0, 3, 6):
            dense[r, c] = float(r + c + 1)
    a = STensor.from_torch(dense).to_sparse("ss")
    b = torch.ones(8, 4)
    return (
        a.storage.index._mode_indices[1],
        (lambda: float(scorch.matmul(a, b).to_dense().sum().item())),
        8,
    )


def _interior(pos, nnz):
    starts = set(pos[:-1])
    return [p for p in range(1, nnz) if p not in starts]


def _bad_coordinate(pos, crd, extent):
    crd = list(crd)
    crd[len(crd) // 2] = extent + 7
    return list(pos), crd


def _duplicate(pos, crd, extent):
    p = [i for i in _interior(pos, len(crd)) if crd[i] != crd[i - 1]]
    p = p[len(p) // 2]
    crd = list(crd)
    crd[p] = crd[p - 1]
    return list(pos), crd


def _descent(pos, crd, extent):
    p = [i for i in _interior(pos, len(crd)) if crd[i] > crd[i - 1]]
    p = p[len(p) // 2]
    crd = list(crd)
    crd[p - 1], crd[p] = crd[p], crd[p - 1]
    return list(pos), crd


def _first_position(pos, crd, extent):
    return [1] + list(pos[1:]), list(crd)


def _terminal(pos, crd, extent):
    return list(pos[:-1]) + [pos[-1] + 5], list(crd)


ROUTES = [
    pytest.param(_vector_route, id="vector"),
    pytest.param(_matrix_route, id="matrix"),
]
CASES = [
    pytest.param(_bad_coordinate, r"is outside \[0,", id="coordinate_out_of_range"),
    pytest.param(_duplicate, ORDER_MSG, id="duplicate"),
    pytest.param(_descent, ORDER_MSG, id="descent"),
    pytest.param(_first_position, "must start at position 0", id="first_position"),
    pytest.param(_terminal, "invalid compressed span", id="terminal_past_nnz"),
]


@pytest.mark.parametrize("route", ROUTES)
def test_generated_kernel_accepts_valid_operands(route, fresh_kernel_caches):
    _, call, _ = route()
    call()


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mutate,fragment", CASES)
def test_generated_kernel_rejects(route, mutate, fragment, fresh_kernel_caches):
    (pos_t, crd_t), call, extent = route()
    before = (pos_t.tolist(), crd_t.tolist())
    pos, crd = mutate(*before, extent)
    pos_t.copy_(torch.tensor(pos, dtype=pos_t.dtype))
    crd_t.copy_(torch.tensor(crd, dtype=crd_t.dtype))
    # A write that changed nothing would make the case pass without testing anything.
    assert (pos_t.tolist(), crd_t.tolist()) != before
    with pytest.raises(Exception, match=fragment):
        call()
