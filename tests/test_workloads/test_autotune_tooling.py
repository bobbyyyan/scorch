"""bench/autotune: the collector times what the runtime chooses among, the trainer
evaluates the runtime's own decisions, and the three commands run end to end."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import torch

import scorch
import scorch._core.tiling as T
from workload_support import bench_module


def autotune():
    return bench_module("autotune", "autotune")


@pytest.fixture
def smoke_cache(monkeypatch):
    monkeypatch.setattr(T, "_llc_bytes", T._llc_bytes)
    monkeypatch.setattr(T, "_decision", {})
    yield
    T._reset_learned_model_cache()


@pytest.mark.parametrize(
    "M,J,N",
    [(30000, 30000, 64), (30000, 30000, 1024), (4000, 90000, 4096), (100, 100, 8192)],
)
def test_collector_times_every_runtime_candidate(M, J, N):
    autotune()
    collect = bench_module("collect", "autotune")
    C = 16 << 20
    timed = collect.candidates(M, J, N, C)
    assert len(set(timed)) == len(timed)
    assert set(T._learned_candidates(M, J, N, C)) <= set(timed)
    kind, param = T._analytic_choice(M, J, N, M * 50, C)
    wanted = ("tilej", param, 0) if kind == "tilej" else ("tileijk", param[1], param[0])
    assert wanted in timed


def _cell(times, M=30000, J=30000, N=256, nnz=30000 * 200, loc=0.99, C=1 << 20):
    rows = []
    for (kind, jc, nc), t in times.items():
        rows.append(
            dict(
                matrix="m",
                family="f",
                M=M,
                J=J,
                N=N,
                nnz=nnz,
                C_llc=C,
                locality=loc,
                degree_cv=0.0,
                kind=kind,
                cand_Jc=jc,
                cand_Nc=nc,
                time_s=t,
            )
        )
    return rows


def test_trainer_evaluates_the_analytic_decision_with_its_confirm(monkeypatch):
    autotune()
    train = bench_module("train", "autotune")
    C = 1 << 20
    jc = T._panel_width(256, C)
    monkeypatch.setattr(T, "_CONFIRM_TILED", True)
    faster = _cell({("v2", 0, 0): 2.0, ("tilej", jc, 0): 1.0})
    assert train.shipped_time(faster, "analytic", None) == 1.0
    slower = _cell({("v2", 0, 0): 1.0, ("tilej", jc, 0): 3.0})
    assert train.shipped_time(slower, "analytic", None) == 1.0  # the confirm keeps v2
    banded = _cell({("v2", 0, 0): 2.0, ("tilej", jc, 0): 1.0}, loc=0.01)
    assert train.shipped_time(banded, "analytic", None) == 2.0  # locality gate
    monkeypatch.setattr(T, "_CONFIRM_TILED", False)
    assert train.shipped_time(slower, "analytic", None) == 3.0


def test_trainer_refuses_data_missing_a_candidate():
    autotune()
    train = bench_module("train", "autotune")
    cell = _cell({("v2", 0, 0): 1.0, ("tilej", 7, 0): 1.0})
    with pytest.raises(SystemExit, match="collect it again"):
        train.shipped_time(cell, "analytic", None)


def test_collect_drops_a_cell_with_a_wrong_result(tmp_path, smoke_cache, monkeypatch):
    at = autotune()
    real = T._dispatch_decision

    def wrong(a, b, shape, kind, param, nt, epilogue=None):
        out, used = real(a, b, shape, kind, param, nt, epilogue)
        out.storage.value.mul_(1.001)
        return out, used

    monkeypatch.setattr(T, "_dispatch_decision", wrong)
    assert at.main(["collect", "--smoke", "--out", str(tmp_path)]) == 1
    with open(tmp_path / "training.csv", newline="") as f:
        assert list(csv.DictReader(f)) == []


def test_smoke_collect_train_verify(tmp_path, smoke_cache, monkeypatch):
    pytest.importorskip("sklearn")
    at = autotune()
    data, model, timing = tmp_path / "data", tmp_path / "model.json", tmp_path / "v"
    assert at.main(["collect", "--smoke", "--out", str(data)]) == 0
    with open(data / "training.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {(r["matrix"], r["N"]) for r in rows} == {
        (m, n) for m in ("scatter_deg100", "band_bw64") for n in ("64", "256")
    }

    # The features are the runtime's, computed on the same matrix.
    ts = bench_module("training_set", "autotune")
    csr = ts.scatter(3000, 100)
    A = scorch.STensor.from_torch(
        torch.sparse_csr_tensor(
            torch.from_numpy(csr.indptr.astype(np.int64)),
            torch.from_numpy(csr.indices.astype(np.int64)),
            torch.from_numpy(csr.data),
            size=csr.shape,
        )
    )
    row = next(r for r in rows if r["matrix"] == "scatter_deg100")
    assert float(row["locality"]) == T._locality_ratio(A, 3000)
    assert float(row["degree_cv"]) == T._degree_cv(A)

    assert at.main(["train", "--smoke", "--data", str(data), "--out", str(model)]) == 0
    spec = json.loads(model.read_text())
    assert spec["machine_id"] == T._machine_id() and spec["feature_names"] == list(
        T._FEATURES
    )

    monkeypatch.setenv("SCORCH_AUTOTUNE_MODEL", str(model))
    assert at.main(["verify", "--smoke", "--out", str(timing)]) == 0
    with open(timing / "picks.csv", newline="") as f:
        picks = list(csv.DictReader(f))
    assert len(picks) == 4 * 4  # 2 matrices x 2 widths x 4 levels
    assert {p["kernel"] for p in picks if p["level"] == "off"} == {"v2"}


def test_verify_refuses_without_a_model(tmp_path, smoke_cache, monkeypatch):
    monkeypatch.setenv("SCORCH_AUTOTUNE_MODEL", "0")
    at = autotune()
    assert at.main(["verify", "--smoke", "--out", str(tmp_path)]) == 2


def test_verify_records_a_tiled_pick(smoke_cache):
    at = autotune()
    at.smoke_cache()
    verify = bench_module("verify", "autotune")
    ts = bench_module("training_set", "autotune")
    inputs = verify.load(ts.scatter(3000, 100), "m", 256, {})
    T._decision[(inputs["sig"], "analytic", "v2")] = ("tilej", 256)
    out = verify.prepare("analytic", inputs)()
    assert verify.PICKS[("m", 256, 1, "analytic")] == "tilej 256"
    assert verify.check(out, verify.reference(inputs))[0]
