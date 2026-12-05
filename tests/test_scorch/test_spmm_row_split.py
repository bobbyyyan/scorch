"""The row-split partition: does it fire where the load-balance ceiling binds, stay away
everywhere else, and give an answer that does not depend on the thread count?

Background, because the gate looks arbitrary without it. Every partition mode in the SpMM hands
out WHOLE ROWS, so no schedule can finish before the widest single row is done. Three matrices in
the benchmark corpus hold a tenth of their nonzeros in ONE row, which caps them at 8.3-10.0 of 24
workers however good the inner loop is, and their cells measured 0.9065 from doubling workers 12
-> 24 where the ceiling permits exactly 1.0000. The split exists for those.

Three properties are worth a test rather than a comment:

  * the probe is the LONGEST RUN OF EQUAL-NONZERO CUTS LANDING IN ONE ROW, not max-degree over
    mean. The two agree on a uniform matrix and disagree on exactly the matrices this is for, so a
    test that only checked uniform matrices would pass on the wrong implementation;
  * the segment width ignores the worker count, so a split result is bit-identical at every thread
    count. A width keyed on the pool would have been the obvious implementation and would have made
    results depend on OMP_NUM_THREADS;
  * a matrix whose widest row is under one segment must come out BIT-IDENTICAL to the unsplit
    kernel, not merely close -- that is what makes the mechanism inert rather than merely small
    where it should not act.
"""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

scorch_ops = pytest.importorskip("scorch_ops")

pytestmark = pytest.mark.skipif(
    not hasattr(scorch_ops, "scorch_spmm_row_imbalance"),
    reason="scorch_ops predates the row-split partition",
)

# Driving the split needs the environment hooks. Guarding on the presence of the exported probe is
# not enough: a release object exports it too, and the arms would then be the same code twice.
_needs_hooks = pytest.mark.skipif(
    not scorch_ops.scorch_tune_hooks(),
    reason="release build: the SCORCH_SPMM_SPLIT_* knobs are compiled out",
)

_REFN = 64


def _csr(degrees, cols=None):
    """A CSR matrix with the given per-row degrees, values all 1.0, indices ascending in a row."""
    degrees = np.asarray(degrees, dtype=np.int64)
    cols = int(cols or max(int(degrees.max(initial=1)), 2))
    assert int(degrees.max(initial=0)) <= cols, "degree exceeds the column count"
    indptr = np.zeros(len(degrees) + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(degrees).astype(np.int32)
    idx = (np.concatenate([np.arange(d, dtype=np.int32) for d in degrees])
           if len(degrees) else np.zeros(0, dtype=np.int32))
    vals = np.ones(int(indptr[-1]), dtype=np.float32)
    return indptr, idx, vals, cols


def _imbalance(indptr, refn=_REFN):
    return scorch_ops.scorch_spmm_row_imbalance(torch.from_numpy(indptr), len(indptr) - 1, refn)


def test_a_uniform_matrix_is_perfectly_balanced():
    indptr, _, _, _ = _csr([64] * 256)
    assert _imbalance(indptr) == 1


def test_one_dominant_row_is_found_and_its_size_is_reported():
    """A row holding a quarter of the nonzeros should read about refn/4 against refn cuts."""
    n = 256
    degrees = [10] * n
    degrees[123] = 10 * n // 3          # ~25% of the total
    indptr, _, _, _ = _csr(degrees, cols=10 * n // 3)
    imb = _imbalance(indptr)
    share = degrees[123] / sum(degrees)
    assert imb >= 2, "a row with a quarter of the nonzeros must be detected"
    # the run length is floor-ish of share*refn; allow one cut either way
    assert abs(imb - share * _REFN) <= 2, (imb, share * _REFN)


def test_the_probe_is_not_max_degree_over_mean():
    """The two statistics disagree, and the ceiling is about the one this returns.

    A power-law matrix can have a large max/mean ratio while no single row is anywhere near a
    fair share of the whole matrix -- that is a matrix a whole-row partition handles fine, and a
    gate written on max/mean would split it for nothing.
    """
    degrees = [1] * 100000 + [2000]     # max/mean is ~1000, but 2000 of 102000 nonzeros is 2%
    indptr, _, _, _ = _csr(degrees, cols=2000)
    mean = sum(degrees) / len(degrees)
    assert max(degrees) / mean > 500, "the decoy statistic is supposed to be large here"
    assert _imbalance(indptr) == 1, "no row is close to a fair share, so nothing should fire"


_REFN, _OVER, _BFOOT = 64, 8, 64 * 1024      # the shipped constants, restated for the bounds below


def test_the_segment_width_obeys_all_three_of_its_bounds():
    """seg is the minimum of two upper bounds, held up by a floor. Each bound has a mechanism.

    Makespan: LPT over units of at most seg nonzeros finishes by nnz/N + seg, so seg IS the excess.
    B footprint: a unit reads one row of B per nonzero, so it touches seg*k*elem bytes of B, and a
    unit that cannot keep that resident streams B from memory -- worth 1.6x at k=64 on a low-degree
    matrix. Floor: a unit has to be worth claiming.
    """
    w = scorch_ops.scorch_spmm_seg_width
    for nnz in (10**5, 10**6, 10**7, 10**8):
        for k, elem in ((1, 4), (4, 4), (16, 4), (64, 4), (256, 8), (1024, 8)):
            seg = w(nnz, k, elem)
            assert seg >= _REFN and seg > 0, (nnz, k, elem, seg)
            if seg > 256:                    # above the floor, both upper bounds must hold
                assert seg <= nnz // (_REFN * _OVER), ("makespan", nnz, k, elem, seg)
                assert seg * k * elem <= _BFOOT, ("footprint", nnz, k, elem, seg)


def test_which_bound_binds_moves_with_k_and_not_with_the_worker_count():
    """At narrow k B is small and the makespan bound decides; at wide k the footprint does."""
    w = scorch_ops.scorch_spmm_seg_width
    nnz = 10**6
    narrow, wide = w(nnz, 1, 4), w(nnz, 256, 4)
    assert narrow == nnz // (_REFN * _OVER), ("makespan should bind at k=1", narrow)
    assert wide == 256, ("the floor should bind at k=256, since 64KB/1KB is 64", wide)
    assert wide < narrow
    # And nothing here reads a thread count: same answer whatever torch's pool is.
    old = torch.get_num_threads()
    try:
        seen = set()
        for pool in (1, 4, 16):
            torch.set_num_threads(pool)
            seen.add(w(nnz, 16, 4))
        assert len(seen) == 1, seen
    finally:
        torch.set_num_threads(old)


_PROBE = r"""
import os, numpy as np, torch, scorch_ops as so
M, deg, big, k, dt, pool = %s
# The override `pool` is a team only if torch's count allows it, and this child inherits the parent's
# environment (MKL_NUM_THREADS=1 holds torch at 1): set the count, capped at the processors.
procs = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
torch.set_num_threads(max(1, min(pool, procs)))
npd = np.float32 if dt == 32 else np.float64
td = torch.float32 if dt == 32 else torch.float64
sym = so.spmm_csr_float_v2 if dt == 32 else so.spmm_csr_double_v2
degrees = np.full(M, deg, dtype=np.int64)
degrees[M // 2] = big
J = int(max(degrees.max(), k, 2))
indptr = np.zeros(M + 1, dtype=np.int32); indptr[1:] = np.cumsum(degrees)
idx = np.concatenate([np.arange(d, dtype=np.int32) for d in degrees])
vals = np.ones(int(indptr[-1]), dtype=npd)
g = torch.Generator().manual_seed(7)
# B at the target dtype, NOT generated in float32 and widened: widening makes every product
# exactly representable in float64, the sums become exact, and no reordering can change them --
# which would make the float64 half of this check unable to fail.
B = torch.rand((J, k), generator=g, dtype=td)
out = sym(result_shape=[M, k], A_shape=[M, J],
          A_mode_indices=[[], [torch.from_numpy(indptr), torch.from_numpy(idx)]],
          A_values=torch.from_numpy(vals), B_shape=[J, k], B_mode_indices=[[], []],
          B_values=B.reshape(-1).contiguous(), nthreads_override=pool, atparallel=False)
v = out.storage.value.reshape(M, k)
print(so.scorch_spmm_row_imbalance(torch.from_numpy(indptr), M, 64))
print(v.numpy().tobytes().hex())
"""


def _run(shape, imbalance, seg_min=256, min_nnz=150000):
    env = dict(os.environ)
    env["SCORCH_SPMM_SPLIT_MIN_IMBALANCE"] = str(imbalance)
    env["SCORCH_SPMM_SPLIT_MIN_NNZ"] = str(min_nnz)
    env["SCORCH_SPMM_SEG_MIN"] = str(seg_min)
    out = subprocess.run([sys.executable, "-c", _PROBE % (shape,)],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr[-3000:]
    imb, payload = out.stdout.split()
    return int(imb), payload


# One shape, used by every test below: 400 rows of degree 400 plus one row of 40000, so the widest
# row holds 20% of the nonzeros and the matrix is well past SPLIT_MIN_NNZ.
_SPLIT_SHAPE = "400, 400, 40000, 4, 32, 4"


@_needs_hooks
def test_the_split_fires_only_where_a_row_dominates():
    imb, _ = _run(_SPLIT_SHAPE, imbalance=2)
    assert imb >= 2, "the fixture is supposed to be imbalanced"
    balanced = "400, 400, 400, 4, 32, 4"
    imb_b, _ = _run(balanced, imbalance=2)
    assert imb_b == 1


@_needs_hooks
def test_splitting_changes_the_answer_only_at_rounding_level():
    _, off = _run(_SPLIT_SHAPE, imbalance=0)
    _, on = _run(_SPLIT_SHAPE, imbalance=2)
    a = np.frombuffer(bytes.fromhex(off), dtype=np.float32)
    b = np.frombuffer(bytes.fromhex(on), dtype=np.float32)
    assert a.shape == b.shape
    assert not np.array_equal(a, b), (
        "the split did not fire, so this test proves nothing -- check the gate")
    rel = np.abs(a - b).max() / max(np.abs(a).max(), 1e-30)
    assert rel < 2e-5, rel


@_needs_hooks
@pytest.mark.parametrize("dt", [32, 64])
def test_a_split_result_is_bit_identical_at_every_thread_count(dt):
    """The property the segment width was designed for. A width keyed on the pool would fail here."""
    shapes = ["400, 400, 40000, 4, %d, %d" % (dt, pool) for pool in (1, 2, 3, 5, 8, 16)]
    payloads = [_run(s, imbalance=2)[1] for s in shapes]
    assert len(set(payloads)) == 1, "the result changed with the worker count"


@_needs_hooks
def test_a_matrix_under_one_segment_wide_is_bit_identical_to_the_unsplit_kernel():
    """Inert by construction, not merely small: with the segment wider than every row the split
    produces exactly the original rows, so the arithmetic is the same arithmetic."""
    _, off = _run(_SPLIT_SHAPE, imbalance=0)
    _, on = _run(_SPLIT_SHAPE, imbalance=2, seg_min=1 << 20)
    assert on == off


@_needs_hooks
def test_the_size_floor_keeps_the_probe_off_small_products():
    """Below SPLIT_MIN_NNZ nothing may change, however imbalanced the matrix is."""
    small = "40, 40, 4000, 4, 32, 4"          # 5600 nonzeros, one row holding 71% of them
    _, off = _run(small, imbalance=0)
    _, on = _run(small, imbalance=2, min_nnz=150000)
    assert on == off


def test_the_gate_is_exported_so_a_harness_asks_it_instead_of_copying_it():
    """scorch_spmm_split_seg answers the whole question -- width, or zero for leave rows whole.

    This exists because the alternative was measured and it failed: a harness that restated the
    four screens put two firing matrices into its inert group and reversed the sign of its own
    conclusion. The export makes the harness and the kernel the same code.
    """
    assert hasattr(scorch_ops, "scorch_spmm_split_seg")
    indptr, _, _, _ = _csr([4] * 200)
    ip = torch.from_numpy(indptr)
    # Under the nonzero floor, so it declines regardless of build, and the answer is exactly 0
    # rather than a truthy width.
    assert scorch_ops.scorch_spmm_split_seg(ip, 200, 4, 4) == 0


@_needs_hooks
def test_the_mean_degree_floor_declines_a_lopsided_matrix_of_short_rows():
    """The floor is about what the wrapper COSTS, not about how lopsided the matrix is.

    The reduction walks every output row once, so it adds work proportional to rows*k against
    arithmetic proportional to nnz*k -- a ratio of one over the mean degree, paid whether the split
    helps or not. This matrix is as lopsided as the ones the split is for (one row holds a large
    share of the nonzeros) but averages far under one segment per row, and on an
    Intel Core i9-14900K, matrices in that regime measured 0.4474 of MKL with the floor removed
    against 1.1843 for the high-degree ones. So the imbalance probe must say yes and the gate must
    still say no.
    """
    deg = np.full(60000, 4, dtype=np.int64)
    deg[0] = 300000                       # 540k nonzeros total, mean degree 9
    indptr, _, _, _ = _csr(deg, cols=300000)
    ip = torch.from_numpy(indptr)
    rows = len(deg)
    assert _imbalance(indptr) >= 2, "the matrix is not lopsided, so the test proves nothing"
    assert int(indptr[-1]) >= 150000, "under the nonzero floor, so the test proves nothing"
    env_on = dict(SCORCH_SPMM_SPLIT_MIN_IMBALANCE="2", SCORCH_SPMM_SPLIT_MIN_DEGREE="256")
    env_no = dict(SCORCH_SPMM_SPLIT_MIN_IMBALANCE="2", SCORCH_SPMM_SPLIT_MIN_DEGREE="0")
    old = {k: os.environ.get(k) for k in env_on}
    try:
        os.environ.update(env_on)
        assert scorch_ops.scorch_spmm_split_seg(ip, rows, 8, 4) == 0
        os.environ.update(env_no)
        assert scorch_ops.scorch_spmm_split_seg(ip, rows, 8, 4) > 0, (
            "the floor is not what declined it -- something else did, so this measures nothing")
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@_needs_hooks
def test_the_floor_still_admits_the_matrices_the_split_is_for():
    """The mirror image: few rows, very high degree, one row over its share. nw14 in the corpus is
    73 rows and 904910 nonzeros, mean degree 12396, and gained 1.1843 of MKL from the split."""
    deg = np.full(73, 8000, dtype=np.int64)
    deg[0] = 300000
    indptr, _, _, _ = _csr(deg, cols=300000)
    ip = torch.from_numpy(indptr)
    os.environ["SCORCH_SPMM_SPLIT_MIN_IMBALANCE"] = "2"
    os.environ["SCORCH_SPMM_SPLIT_MIN_DEGREE"] = "256"
    try:
        assert scorch_ops.scorch_spmm_split_seg(ip, len(deg), 8, 4) > 0
    finally:
        os.environ.pop("SCORCH_SPMM_SPLIT_MIN_IMBALANCE", None)
        os.environ.pop("SCORCH_SPMM_SPLIT_MIN_DEGREE", None)


@_needs_hooks
@pytest.mark.parametrize("wide_at", [0, 1, 5, 6, 99])
def test_the_multirow_kernel_stays_correct_next_to_a_split_row(wide_at, torch_threads):
    """The register-block kernel that takes 2-4 rows at a time must refuse a group containing a
    wide row, and must never index A1_pos by a claim index past the last row.

    It used to be refused outright under a redirection, and that was expensive -- it is the kernel
    that carries matrices with many short rows, which are exactly the ones a split has least to
    offer. On an Intel Core i9-14900K, firing the split with no degree floor read 0.475 on a
    40216-row matrix of mean degree 26 at k=1 where the setup-only arm read 0.948, and the split was
    adding nine units. So it is allowed now, under two conditions, and the wide row is placed at
    several offsets here because which groups straddle it depends on the alignment.
    """
    torch_threads(4, needs_team=False)  # the override of 4 below
    deg = np.full(200, 4, dtype=np.int64)
    deg[wide_at] = 200000                      # 200796 nonzeros, one row far over its share
    indptr, idx, _, cols = _csr(deg, cols=200000)
    ip = torch.from_numpy(indptr)
    ix = torch.from_numpy(idx)
    assert int(indptr[-1]) >= 150000, "under the nonzero floor, so this proves nothing"
    for dt, npd, sym in ((torch.float32, np.float32, scorch_ops.spmm_csr_float_v2),
                         (torch.float64, np.float64, scorch_ops.spmm_csr_double_v2)):
        vals = torch.from_numpy(np.ones(int(indptr[-1]), dtype=npd))
        for k in (1, 2, 4, 8):
            g = torch.Generator().manual_seed(11 + k)
            B = torch.rand((cols, k), generator=g, dtype=torch.float64).to(dt)
            native = dict(result_shape=[len(deg), k], A_shape=[len(deg), cols],
                          A_mode_indices=[[], [ip, ix]], A_values=vals,
                          B_shape=[cols, k], B_mode_indices=[[], []],
                          B_values=B.reshape(-1).contiguous())
            ref = np.zeros((len(deg), k), dtype=np.float64)
            Bd = B.to(torch.float64).numpy()
            for r in range(len(deg)):
                ref[r] = Bd[idx[indptr[r]:indptr[r + 1]]].sum(axis=0)
            old = {kk: os.environ.get(kk) for kk in
                   ("SCORCH_SPMM_SPLIT_MIN_IMBALANCE", "SCORCH_SPMM_SPLIT_MIN_NNZ",
                    "SCORCH_SPMM_SPLIT_MIN_DEGREE")}
            try:
                os.environ.update(SCORCH_SPMM_SPLIT_MIN_IMBALANCE="1",
                                  SCORCH_SPMM_SPLIT_MIN_NNZ="0",
                                  SCORCH_SPMM_SPLIT_MIN_DEGREE="0")
                assert scorch_ops.scorch_spmm_split_seg(ip, len(deg), k,
                                                        4 if dt is torch.float32 else 8) > 0, (
                    "the split did not fire, so this test proves nothing")
                got = sym(nthreads_override=4, atparallel=False,
                          **native).storage.value.reshape(len(deg), k).to(torch.float64).numpy()
            finally:
                for kk, v in old.items():
                    if v is None:
                        os.environ.pop(kk, None)
                    else:
                        os.environ[kk] = v
            rel = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30)
            assert rel < (3e-5 if dt is torch.float32 else 3e-13), (wide_at, dt, k, rel)
