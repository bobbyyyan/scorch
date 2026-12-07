"""bench/kernels/kernels.py: the smoke run, and the rounding-error bound it checks
results against."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse
import torch

from workload_support import bench_module


def kernels():
    return bench_module("kernels", "kernels")


def test_smoke_run(tmp_path):
    k = kernels()
    status = k.main(["run", "--smoke", "--out", str(tmp_path)])
    with open(tmp_path / "results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert status == 0
    bad = [
        (r["dataset"], r["phase"], r["arm"], r["status"], r["detail"])
        for r in rows
        if r["status"] not in ("ok", "unsupported")
    ]
    assert not bad, bad
    timed = {(r["phase"], r["config"], r["arm"]) for r in rows if r["status"] == "ok"}
    for phase, config in (
        ("spmv", ""),
        ("spmm", "k=16"),
        ("spmm", "k=64"),
        ("spmm", "k=256"),
        ("sddmm", "k=64"),
        ("spgemm", ""),
    ):
        for arm in ("pytorch", "scorch_dropin", "scorch_dropin_aa"):
            assert (phase, config, arm) in timed
    # The second smoke matrix is 200 x 350: no A @ A.
    refused = [r for r in rows if r["status"] == "unsupported"]
    assert refused and all(r["phase"] == "spgemm" for r in refused)
    assert all("square" in r["detail"] for r in refused)


def _inputs(op, tmp_path: Path, shape=(60, 60), density=0.1, scale=1.0):
    k = kernels()
    a = scipy.sparse.random(
        *shape, density=density, format="csr", random_state=3, dtype=np.float32
    )
    a.data -= 0.5  # signed values, so |A| differs from A
    a.data *= np.float32(scale)
    path = tmp_path / "a.npz"
    np.savez(
        path, indptr=a.indptr, indices=a.indices, data=a.data, shape=np.array(a.shape)
    )
    k._matrix.cache_clear()
    inputs = k.load_inputs(op, str(path), "a")
    return k, inputs, k.reference(inputs)


@pytest.mark.parametrize("op", ["spmv", "spmm16", "sddmm64", "spgemm"])
def test_bound_accepts_both_arms(op, tmp_path):
    k, inputs, ref = _inputs(op, tmp_path)
    for arm in ("pytorch", "scorch_dropin"):
        ok, err, _, detail = k.check(k.prepare(arm, inputs)(), ref)
        assert ok, (arm, detail)


def test_bound_accepts_another_summation_order(tmp_path):
    k, inputs, ref = _inputs("spmm64", tmp_path)
    A, X = inputs["A"].to_dense(), inputs["X"]
    reversed_sum = (A.flip(1) @ X.flip(0)).contiguous()  # same products, other order
    assert not torch.equal(reversed_sum, A @ X)
    assert k.check(reversed_sum, ref)[0]


@pytest.mark.parametrize("op, scale", [("spmm16", 1e-39), ("spgemm", 1e-20)])
def test_bound_accepts_results_below_the_smallest_normal(
    op, scale, tmp_path, monkeypatch
):
    """Products below the smallest normal float32 (about 1.2e-38) are stored as
    subnormals or as 0; several SuiteSparse matrices reach them. Both arms pass, and
    they fail when the bound leaves out the underflow term."""
    k, inputs, ref = _inputs(op, tmp_path, scale=scale)
    results = [k.prepare(arm, inputs)() for arm in ("pytorch", "scorch_dropin")]
    for y in results:
        ok, _, _, detail = k.check(y, ref)
        assert ok, detail
    rounding_only = lambda absref, n: k.harness.gamma(n) * absref  # noqa: E731
    monkeypatch.setattr(k.harness, "rounding_bound", rounding_only)
    monkeypatch.setattr(k, "rounding_bound", rounding_only)
    assert not any(k.check(y, ref)[0] for y in results)


def test_bound_rejects_a_wrong_result_below_the_smallest_normal(tmp_path):
    k, inputs, ref = _inputs("spmm16", tmp_path, scale=1e-39)
    y = k.prepare("pytorch", inputs)().clone()
    y.view(-1)[int(torch.argmax(y.abs()))] *= 2
    assert not k.check(y, ref)[0]


@pytest.mark.parametrize("op", ["spmv", "spmm16"])
def test_bound_rejects_a_wrong_dense_result(op, tmp_path):
    k, inputs, ref = _inputs(op, tmp_path)
    y = k.prepare("pytorch", inputs)().clone()
    y.view(-1)[int(torch.argmax(y.abs()))] *= 1 + 2e-5  # a few float32 ulps off
    ok, _, _, detail = k.check(y, ref)
    assert not ok, detail


def test_bound_rejects_a_missing_sparse_entry(tmp_path):
    k, inputs, ref = _inputs("sddmm64", tmp_path)
    y = k.prepare("pytorch", inputs)()
    vals = y.values().clone()
    vals[0] = 0.0
    wrong = torch.sparse_csr_tensor(
        y.crow_indices(), y.col_indices(), vals, size=y.shape
    )
    assert not k.check(wrong, ref)[0]


def test_bound_rejects_an_extra_sparse_entry(tmp_path):
    k, inputs, ref = _inputs("spgemm", tmp_path, density=0.03)
    y = k.prepare("pytorch", inputs)().to_dense()
    zero = (y == 0).nonzero()[0]
    y[zero[0], zero[1]] = 1e-3
    assert not k.check(y.to_sparse_csr(), ref)[0]


def test_size_caps_are_unsupported(tmp_path, monkeypatch):
    k = kernels()
    monkeypatch.setattr(k, "SPGEMM_FLOPS_CAP", 1.0)
    with pytest.raises(k.Unsupported, match="multiply-adds"):
        _inputs("spgemm", tmp_path)
    monkeypatch.setattr(k, "DENSE_BYTES_CAP", 1024)
    with pytest.raises(k.Unsupported, match="GiB"):
        _inputs("spmm256", tmp_path)


def test_matrix_set_matches_the_index():
    index = Path("~/.ssgetpy/index.db").expanduser()
    if not index.exists():
        pytest.skip("no SuiteSparse index at ~/.ssgetpy/index.db")
    m = bench_module("matrices", "kernels")
    assert m.select_matrices(index) == m.MATRICES


def test_download_writes_only_the_matrix(tmp_path, monkeypatch):
    import io
    import tarfile

    served = tmp_path / "served" / "G"
    served.mkdir(parents=True)
    with tarfile.open(served / "m.tar.gz", "w:gz") as tar:
        for member, text in (("m/m_b.mtx", b"right-hand side"), ("m/m.mtx", b"A")):
            info = tarfile.TarInfo(member)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text))
    m = bench_module("suitesparse")
    monkeypatch.setattr(
        m, "URL", (tmp_path / "served").as_uri() + "/{group}/{name}.tar.gz"
    )
    root = tmp_path / "matrices"
    entries = [(1, "G", "m", 1, 1, 1), (2, "G", "absent", 1, 1, 1)]
    failed = m.download(entries, root)
    assert (root / "G" / "m" / "m.mtx").read_bytes() == b"A"
    assert sorted(p.name for p in (root / "G").rglob("*") if p.is_file()) == ["m.mtx"]
    assert len(failed) == 1 and failed[0].startswith("G/absent:")
    assert m.download(entries[:1], root) == []  # present: not fetched again


def test_only_selects_named_matrices_and_refuses_unknown_names():
    k = kernels()
    assert [m[2] for m in k._selected(["bcsstk12", "filter2D"])] == [
        m[2] for m in k.MATRICES if m[2] in ("bcsstk12", "filter2D")
    ]
    assert len(k._selected(None)) == len(k.MATRICES)
    with pytest.raises(SystemExit, match="ship_003"):
        k._selected(["filter2D", "ship_003"])
