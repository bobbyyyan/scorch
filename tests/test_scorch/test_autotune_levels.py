"""Tests for the autotune optimization-level API (scorch.set_autotune /
scorch.autotune) layered over the SpMM tiling selector (src/scorch/_core/tiling.py).

Covers: the public surface + validation, thread-local context-manager/decorator
semantics, env-var -> level mapping, memo keying by (signature, level), the
persistent on-disk cache used by "max", and — the no-regression contract —
bit-correctness at EVERY level plus the eligibility gate staying byte-neutral on
ineligible shapes. Levels change WHICH kernel/width runs, never the numerics, so
every level must match the same torch reference (CLAUDE.md correctness convention).
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

import scorch
import scorch._core.tiling as T
from scorch import STensor


@pytest.fixture(autouse=True)
def _isolate_autotune(fresh_kernel_caches, tmp_path, monkeypatch):
    """Restore global level + queried LLC around every test, and redirect the
    persistent cache to a per-test tmp file so no test ever touches the user's real
    ~/.cache/scorch/autotune.json (tests exercise the 'max' level). The memo starts
    empty (fresh_kernel_caches)."""
    prev_level = T._global_level
    prev_llc = T._llc_bytes
    monkeypatch.setenv("SCORCH_AUTOTUNE_CACHE", str(tmp_path / "autotune.json"))
    T._cache_loaded = False
    T._persist_cache = None
    yield
    T._global_level = prev_level
    T._llc_bytes = prev_llc
    T._tls.level = None
    T._cache_loaded = False
    T._persist_cache = None


def _make_eligible(M=800, J=800, deg=70, N=64, seed=0):
    """A scattered, high-degree square matrix that the gate will accept once the
    LLC is shrunk (see tests that set T._llc_bytes). Returns (A_stensor, B_stensor,
    reference_dense)."""
    g = torch.Generator().manual_seed(seed)
    A = torch.zeros(M, J, dtype=torch.float32)
    for r in range(M):
        cols = torch.randperm(J, generator=g)[:deg]
        A[r, cols] = torch.randn(deg, generator=g)
    B = torch.randn(J, N, generator=g, dtype=torch.float32)
    Acsr = A.to_sparse_csr()
    A_st = STensor.from_torch(
        torch.sparse_csr_tensor(
            Acsr.crow_indices(), Acsr.col_indices(), Acsr.values(), size=A.shape
        )
    )
    return A_st, STensor.from_torch(B), A @ B


# --------------------------------------------------------------------------- #
# Public API surface + validation
# --------------------------------------------------------------------------- #
def test_default_level_is_off(monkeypatch):
    # With no environment variable set, a fresh process times no kernel: the level is
    # "off". The fixture restores whatever level was set before.
    for name in ("SCORCH_AUTOTUNE", "SCORCH_TILING", "SCORCH_TILING_PROBE"):
        monkeypatch.delenv(name, raising=False)
    assert T._default_level_from_env() == "off"
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("SCORCH_AUTOTUNE", "SCORCH_TILING", "SCORCH_TILING_PROBE")
    }
    out = subprocess.check_output(
        [sys.executable, "-c", "import scorch; print(scorch.get_autotune())"],
        env=env,
        text=True,
    )
    assert out.strip().splitlines()[-1] == "off"


def test_set_get_roundtrip():
    for lvl in ("off", "analytic", "balanced", "max", "learned"):
        scorch.set_autotune(lvl)
        assert scorch.get_autotune() == lvl


def test_set_autotune_normalizes_case_and_space():
    scorch.set_autotune("  MAX ")
    assert scorch.get_autotune() == "max"


def test_set_autotune_rejects_unknown():
    with pytest.raises(ValueError):
        scorch.set_autotune("turbo")


def test_set_autotune_rejects_non_string():
    with pytest.raises(TypeError):
        scorch.set_autotune(3)


def test_autotune_rejects_unknown_level():
    with pytest.raises(ValueError):
        scorch.autotune("nope")


def test_schedule_from_tuner_choice_maps_tileijk_with_explicit_names():
    schedule = scorch.schedule_from_tuner_choice(
        ("tileijk", (32, 17)),
        row_var="row",
        panel_var="reduction",
        free_var="column",
        packed_operand="DenseRhs",
    )

    assert schedule == scorch.Schedule(
        loop_order=("row", "reduction", "column"),
        tiles=(
            scorch.TileSpec(
                "column",
                32,
                placement="outermost",
                accum="direct",
                unroll=False,
            ),
            scorch.TileSpec(
                "reduction",
                17,
                placement="child_of:column_out",
                kind="panel",
                accum="direct",
            ),
        ),
        relayout=scorch.RelayoutSpec(
            operand="DenseRhs",
            pack_var="column",
            strip_width=32,
            scope_var="reduction",
        ),
        tag="tuner-tileijk",
        parallel_loop="row",
    )
    assert T.schedule_from_tuner_choice is scorch.schedule_from_tuner_choice


@pytest.mark.parametrize(
    ("scope_var", "accum"),
    [
        pytest.param("reduction", "direct", id="panel-direct"),
        pytest.param("reduction", "heap", id="panel-heap"),
        pytest.param("column", "direct", id="full-direct"),
        pytest.param("column", "heap", id="full-heap"),
    ],
)
def test_schedule_from_extended_tuner_choice_maps_storage_dimensions(scope_var, accum):
    schedule = scorch.schedule_from_tuner_choice(
        ("tileijk", (32, 17, scope_var, accum)),
        row_var="row",
        panel_var="reduction",
        free_var="column",
        packed_operand="DenseRhs",
    )

    assert schedule is not None
    assert schedule.tiles[0].accum == accum
    assert schedule.tiles[1].accum == "direct"
    assert schedule.relayout is not None
    assert schedule.relayout.scope_var == scope_var


def test_compiler_schedule_search_space_is_complete_immutable_and_deduplicated():
    choices = scorch.compiler_schedule_search_space(
        nc_values=[16, 32, 16],
        jc_values=(4, 8),
        panel_var="reduction",
        free_var="column",
    )

    assert isinstance(choices, tuple)
    assert len(choices) == 16
    assert choices[0] == ("tileijk", (16, 4, "reduction", "direct"))
    assert choices[-1] == ("tileijk", (32, 8, "column", "heap"))
    assert {
        (choice[1][0], choice[1][1], choice[1][2], choice[1][3]) for choice in choices
    } == {
        (nc, jc, scope_var, accum)
        for nc in (16, 32)
        for jc in (4, 8)
        for scope_var in ("reduction", "column")
        for accum in ("direct", "heap")
    }

    schedules = tuple(
        scorch.schedule_from_tuner_choice(
            choice,
            row_var="row",
            panel_var="reduction",
            free_var="column",
            packed_operand="DenseRhs",
        )
        for choice in choices
    )
    assert all(schedule is not None for schedule in schedules)
    assert len({schedule.cache_key for schedule in schedules}) == len(schedules)
    assert T.compiler_schedule_search_space is scorch.compiler_schedule_search_space


def test_compiler_schedule_space_does_not_mutate_native_tuner_state():
    native_choice = ("tileijk", (8, 4))
    T._decision["native-sentinel"] = native_choice
    persistent_sentinel = {"native": ["tileijk", [8, 4]]}
    T._persist_cache = persistent_sentinel
    cache_version = T._CACHE_VERSION
    feature_schema = T._FEATURES

    choices = scorch.compiler_schedule_search_space(
        [8], [4], panel_var="reduction", free_var="column"
    )
    for choice in choices:
        scorch.schedule_from_tuner_choice(
            choice,
            row_var="row",
            panel_var="reduction",
            free_var="column",
            packed_operand="DenseRhs",
        )

    assert T._decision == {"native-sentinel": native_choice}
    assert T._persist_cache is persistent_sentinel
    assert T._CACHE_VERSION == cache_version
    assert T._FEATURES is feature_schema


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"nc_values": 8, "jc_values": [4]}, TypeError, "nc_values"),
        ({"nc_values": "8", "jc_values": [4]}, TypeError, "nc_values"),
        ({"nc_values": [], "jc_values": [4]}, ValueError, "nc_values"),
        ({"nc_values": [True], "jc_values": [4]}, TypeError, "nc_values entry"),
        ({"nc_values": [8], "jc_values": [0]}, ValueError, "jc_values entry"),
        (
            {"nc_values": [8], "jc_values": [4], "panel_var": None},
            TypeError,
            "panel_var",
        ),
        (
            {"nc_values": [8], "jc_values": [4], "free_var": ""},
            ValueError,
            "free_var",
        ),
        (
            {
                "nc_values": [8],
                "jc_values": [4],
                "panel_var": "same",
                "free_var": "same",
            },
            ValueError,
            "distinct",
        ),
    ],
)
def test_compiler_schedule_search_space_rejects_invalid_dimensions(
    kwargs, error, message
):
    complete = {
        "nc_values": [8],
        "jc_values": [4],
        "panel_var": "reduction",
        "free_var": "column",
    }
    complete.update(kwargs)
    with pytest.raises(error, match=message):
        scorch.compiler_schedule_search_space(**complete)


@pytest.mark.parametrize("choice", [("v2", None), ("tilej", 17)])
def test_schedule_from_tuner_choice_returns_none_for_other_valid_choices(choice):
    assert (
        scorch.schedule_from_tuner_choice(
            choice,
            row_var="row",
            panel_var="reduction",
            free_var="column",
            packed_operand="DenseRhs",
        )
        is None
    )


@pytest.mark.parametrize(
    ("choice", "error", "message"),
    [
        (["tileijk", (8, 4)], TypeError, "choice must be"),
        (("tileijk",), ValueError, "exactly"),
        ((1, (8, 4)), TypeError, "kind must be"),
        (("unknown", None), ValueError, "unknown tuner choice"),
        (("v2", 1), ValueError, "parameter None"),
        (("tilej", True), TypeError, "positive integer"),
        (("tilej", 0), ValueError, "positive integer"),
        (("tileijk", [8, 4]), TypeError, r"\(Nc, Jc\).*tuple"),
        (("tileijk", (8,)), ValueError, r"exactly \(Nc, Jc\)"),
        (("tileijk", (8, 4, "column")), ValueError, "scope_var, accum"),
        (("tileijk", (True, 4)), TypeError, "Nc must be"),
        (("tileijk", (8, 0)), ValueError, "Jc must be"),
        (("tileijk", (8, 4, 1, "direct")), TypeError, "scope_var"),
        (("tileijk", (8, 4, "row", "direct")), ValueError, "panel_var or free_var"),
        (("tileijk", (8, 4, "column", 1)), TypeError, "accum must be"),
        (("tileijk", (8, 4, "column", "stack")), ValueError, "direct.*heap"),
    ],
)
def test_schedule_from_tuner_choice_rejects_non_normalized_choices(
    choice, error, message
):
    with pytest.raises(error, match=message):
        scorch.schedule_from_tuner_choice(
            choice,
            row_var="row",
            panel_var="reduction",
            free_var="column",
            packed_operand="DenseRhs",
        )


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("row_var", "", ValueError),
        ("panel_var", None, TypeError),
        ("free_var", "", ValueError),
        ("packed_operand", None, TypeError),
    ],
)
def test_schedule_from_tuner_choice_requires_structural_names(field, value, error):
    names = {
        "row_var": "row",
        "panel_var": "reduction",
        "free_var": "column",
        "packed_operand": "DenseRhs",
    }
    names[field] = value

    with pytest.raises(error, match=field):
        scorch.schedule_from_tuner_choice(("tileijk", (8, 4)), **names)


def test_schedule_adapter_does_not_replace_native_tuner_dispatch(monkeypatch):
    native_result = object()
    calls = []

    def native_tileijk(*args):
        calls.append(args)
        return native_result

    monkeypatch.setattr(
        T,
        "_ops",
        SimpleNamespace(spmm_csr_float_tileijk=native_tileijk),
    )
    monkeypatch.setattr(T, "_tileijk_args", lambda *args: ["native-arguments"])

    schedule = scorch.schedule_from_tuner_choice(
        ("tileijk", (8, 4, "column", "heap")),
        row_var="row",
        panel_var="reduction",
        free_var="column",
        packed_operand="DenseRhs",
    )
    dispatched = T._dispatch_decision(None, None, None, "tileijk", (8, 4), -1)

    assert schedule is not None
    assert schedule.tiles[0].accum == "heap"
    assert schedule.relayout is not None
    assert schedule.relayout.scope_var == "column"
    assert dispatched == (native_result, True)
    assert calls == [("native-arguments",)]


# --------------------------------------------------------------------------- #
# Context manager + decorator (thread-local, like torch.no_grad)
# --------------------------------------------------------------------------- #
def test_context_manager_scopes_and_restores():
    scorch.set_autotune("analytic")
    with scorch.autotune("max"):
        assert scorch.get_autotune() == "max"
    assert scorch.get_autotune() == "analytic"


def test_context_manager_nests():
    scorch.set_autotune("off")
    with scorch.autotune("balanced"):
        assert scorch.get_autotune() == "balanced"
        with scorch.autotune("max"):
            assert scorch.get_autotune() == "max"
        assert scorch.get_autotune() == "balanced"
    assert scorch.get_autotune() == "off"


def test_context_manager_restores_on_exception():
    scorch.set_autotune("analytic")
    with pytest.raises(ValueError):
        with scorch.autotune("max"):
            raise ValueError("boom")
    assert scorch.get_autotune() == "analytic"


def test_decorator_scopes_level():
    scorch.set_autotune("analytic")

    @scorch.autotune("max")
    def f():
        return scorch.get_autotune()

    assert f() == "max"
    assert scorch.get_autotune() == "analytic"


def test_level_override_is_thread_local():
    scorch.set_autotune("analytic")
    seen = {}

    def worker():
        seen["level"] = scorch.get_autotune()

    with scorch.autotune("max"):
        t = threading.Thread(target=worker)
        t.start()
        t.join()
    # The CM override lives on the main thread only; the worker sees the global.
    assert seen["level"] == "analytic"


# --------------------------------------------------------------------------- #
# Env-var -> level mapping (Python API is primary; env is override/CI)
# --------------------------------------------------------------------------- #
def test_env_mapping(monkeypatch):
    monkeypatch.setenv("SCORCH_AUTOTUNE", "balanced")
    assert T._default_level_from_env() == "balanced"

    monkeypatch.delenv("SCORCH_AUTOTUNE", raising=False)
    monkeypatch.setenv("SCORCH_TILING", "0")
    assert T._default_level_from_env() == "off"

    monkeypatch.setenv("SCORCH_TILING", "1")
    monkeypatch.setenv("SCORCH_TILING_PROBE", "0")
    assert T._default_level_from_env() == "analytic"

    monkeypatch.setenv("SCORCH_TILING_PROBE", "1")
    assert T._default_level_from_env() == "balanced"

    # A bad SCORCH_AUTOTUNE value falls through to the legacy/default mapping.
    monkeypatch.setenv("SCORCH_AUTOTUNE", "nonsense")
    monkeypatch.delenv("SCORCH_TILING", raising=False)
    monkeypatch.delenv("SCORCH_TILING_PROBE", raising=False)
    assert T._default_level_from_env() == "off"

    # With no variable set, the built-in default.
    monkeypatch.delenv("SCORCH_AUTOTUNE", raising=False)
    assert T._default_level_from_env() == "off"


# --------------------------------------------------------------------------- #
# Jc ladder
# --------------------------------------------------------------------------- #
def test_jc_ladder_coarse_and_floored():
    assert T._jc_ladder(16384) == [16384, 8192, 4096, 2048]
    # Rungs floor at 16 and dedup when the base is tiny.
    lad = T._jc_ladder(20)
    assert lad[0] == 20 and min(lad) >= 16 and len(lad) == len(set(lad))


# --------------------------------------------------------------------------- #
# Correctness + routing at every level (the no-regression contract)
# --------------------------------------------------------------------------- #
def test_all_levels_bit_correct_on_eligible_shape():
    # Shrink the queried LLC so a small test matrix qualifies for the gate.
    T._llc_bytes = 131072  # 128 KiB
    A_st, B_st, ref = _make_eligible()
    assert T.is_candidate(A_st, B_st, level="analytic") is True

    for lvl in ("off", "analytic", "balanced", "max"):
        T._decision.clear()
        scorch.set_autotune(lvl)
        out = scorch.matmul(A_st, B_st)
        out = out if isinstance(out, torch.Tensor) else out.to_torch(layout=torch.strided)
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3), f"level={lvl}"


def test_analytic_cost_model_picks_tiled(monkeypatch):
    """With the confirm disabled, analytic's COST MODEL must still choose a tiled
    kernel for an eligible scattered shape. Kept separate from the confirm so a change
    to either is attributable: this pins the model, the test below pins the confirm."""
    monkeypatch.setattr(T, "_CONFIRM_TILED", False)
    T._llc_bytes = 131072
    A_st, B_st, _ = _make_eligible()
    T._decision.clear()
    scorch.set_autotune("analytic")
    scorch.matmul(A_st, B_st)
    kinds = {v[0] for v in T._decision.values()}
    assert kinds and kinds <= {"tilej", "tileijk"}, T._decision


def test_analytic_confirms_its_pick_against_v2():
    """analytic must MEASURE its cost-model pick against v2 once and keep the faster.

    On these tiny synthetic shapes v2 wins, so the recorded decision is "v2" — which is
    the whole point of the confirm. Before it existed, analytic committed to the model's
    pick unmeasured and shipped tiled-route regressions up to 0.373x of untiled on a
    236-cell grid. Asserting only "a decision was recorded" would pass even with the
    confirm removed, so this asserts the confirm's OUTCOME differs from the unconfirmed
    cost-model pick on a shape where tiling loses."""
    T._llc_bytes = 131072
    A_st, B_st, _ = _make_eligible()

    T._decision.clear()
    scorch.set_autotune("analytic")
    scorch.matmul(A_st, B_st)
    confirmed = {v[0] for v in T._decision.values()}
    assert confirmed == {"v2"}, T._decision


def test_off_routes_none():
    T._llc_bytes = 131072
    A_st, B_st, _ = _make_eligible()

    # off never even records a decision (short-circuits to pure v2).
    T._decision.clear()
    scorch.set_autotune("off")
    assert T.is_candidate(A_st, B_st, level="off") is False
    scorch.matmul(A_st, B_st)
    assert len(T._decision) == 0


def test_ineligible_shape_never_a_candidate_at_any_level():
    # Realistic LLC; a small low-degree shape must never qualify (byte-neutral v2).
    g = torch.Generator().manual_seed(3)
    A = (torch.rand(64, 64, generator=g) < 0.1).float() * torch.randn(
        64, 64, generator=g
    )
    B = torch.randn(64, 16, generator=g)
    Acsr = A.to_sparse_csr()
    A_st = STensor.from_torch(
        torch.sparse_csr_tensor(
            Acsr.crow_indices(), Acsr.col_indices(), Acsr.values(), size=A.shape
        )
    )
    B_st = STensor.from_torch(B)
    ref = A @ B
    for lvl in ("off", "analytic", "balanced", "max"):
        T._decision.clear()
        scorch.set_autotune(lvl)
        assert T.is_candidate(A_st, B_st, level=lvl) is False
        out = scorch.matmul(A_st, B_st)
        out = out if isinstance(out, torch.Tensor) else out.to_torch(layout=torch.strided)
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3), f"level={lvl}"


def test_memo_keyed_by_level():
    T._llc_bytes = 131072
    A_st, B_st, _ = _make_eligible()
    T._decision.clear()
    with scorch.autotune("analytic"):
        scorch.matmul(A_st, B_st)
    with scorch.autotune("balanced"):
        scorch.matmul(A_st, B_st)
    levels_in_keys = {k[1] for k in T._decision}
    assert {"analytic", "balanced"} <= levels_in_keys


# --------------------------------------------------------------------------- #
# Persistent on-disk cache ("max")
# --------------------------------------------------------------------------- #
def test_persistent_cache_roundtrip(tmp_path, monkeypatch):
    cache_file = tmp_path / "autotune.json"
    monkeypatch.setenv("SCORCH_AUTOTUNE_CACHE", str(cache_file))
    T._cache_loaded = False
    T._persist_cache = None
    T._llc_bytes = 131072
    A_st, B_st, ref = _make_eligible()

    # First "max" run probes + persists to disk.
    T._decision.clear()
    scorch.set_autotune("max")
    scorch.matmul(A_st, B_st)
    assert cache_file.exists()
    data = json.loads(cache_file.read_text())
    assert data["version"] == T._CACHE_VERSION
    assert sum(len(v) for v in data["entries"].values()) >= 1

    # Simulate a fresh process: drop in-memory memo + loaded flag, keep the file.
    T._decision.clear()
    T._cache_loaded = False
    T._persist_cache = None
    sig = T._signature(A_st, int(B_st.shape[1]))
    assert T._persist_get(sig) is not None  # reloaded from disk

    out = scorch.matmul(A_st, B_st)
    out = out if isinstance(out, torch.Tensor) else out.to_torch(layout=torch.strided)
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_cache_disabled_by_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SCORCH_AUTOTUNE_CACHE", "0")
    assert T._cache_path() is None
    T._cache_loaded = False
    T._persist_cache = None
    T._llc_bytes = 131072
    A_st, B_st, ref = _make_eligible()
    scorch.set_autotune("max")
    out = scorch.matmul(A_st, B_st)  # must not crash without a cache
    out = out if isinstance(out, torch.Tensor) else out.to_torch(layout=torch.strided)
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_clear_autotune_cache(tmp_path, monkeypatch):
    cache_file = tmp_path / "autotune.json"
    monkeypatch.setenv("SCORCH_AUTOTUNE_CACHE", str(cache_file))
    T._cache_loaded = False
    T._persist_cache = None
    T._llc_bytes = 131072
    A_st, B_st, _ = _make_eligible()
    scorch.set_autotune("max")
    scorch.matmul(A_st, B_st)
    assert cache_file.exists()
    scorch.clear_autotune_cache()
    assert not cache_file.exists()


# --------------------------------------------------------------------------- #
# The machine id hashes the LLC in force, whatever was looked up first
# --------------------------------------------------------------------------- #
def _first_lookup(llc):
    """As at a process's first lookup: no id hashed yet, ``llc`` in force (None: the
    OS query)."""
    T._machine_id_val = None
    T._llc_bytes = llc


def test_machine_id_follows_the_llc_after_a_forced_first_lookup(monkeypatch):
    # A process whose first lookup ran inside a forced LLC (gate_open, this file's
    # tests) used to keep that LLC's id after the LLC was restored.
    monkeypatch.delenv("SCORCH_LLC_BYTES", raising=False)
    _first_lookup(None)
    unforced = T._machine_id()
    _first_lookup(131072)
    forced = T._machine_id()
    T._llc_bytes = None
    assert T._machine_id() == unforced
    T._llc_bytes = 131072
    assert T._machine_id() == forced


def test_machine_ids_of_two_llcs_differ(monkeypatch):
    # Verdicts and models found under one LLC stay apart from those of another.
    monkeypatch.delenv("SCORCH_LLC_BYTES", raising=False)
    _first_lookup(None)
    unforced = T._machine_id()
    _first_lookup(131072)
    assert T._machine_id() != unforced


def _brand():
    if platform.system() == "Darwin":
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"])
        return out.decode().strip()
    if platform.system() == "Linux" and os.path.isfile("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return ""


def test_machine_id_is_the_hash_of_its_documented_parts(monkeypatch):
    # Every autotune.json entry and model_<id>.json file already written was keyed by
    # this string, so it must not change: system|machine|brand|cpu count|LLC.
    monkeypatch.delenv("SCORCH_LLC_BYTES", raising=False)
    for llc in (None, 131072):
        _first_lookup(llc)
        parts = (
            platform.system(),
            platform.machine(),
            _brand(),
            str(os.cpu_count()),
            str(T.query_llc()),
        )
        want = hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]
        _first_lookup(llc)
        assert T._machine_id() == want


def test_max_verdict_is_found_again_after_a_forced_first_lookup(monkeypatch):
    monkeypatch.delenv("SCORCH_LLC_BYTES", raising=False)
    sig = ("machine-id-test", 1, 2, 3)
    _first_lookup(None)
    T._persist_put(sig, "tilej", 2048)
    _first_lookup(131072)
    assert T._persist_get(sig) is None  # the verdict of another LLC
    T._llc_bytes = None
    assert T._persist_get(sig) == ("tilej", 2048)


def test_learned_model_is_served_only_under_the_llc_its_id_names(tmp_path, monkeypatch):
    monkeypatch.delenv("SCORCH_LLC_BYTES", raising=False)
    _first_lookup(None)
    leaf = dict(feature=[-2], threshold=[-2.0], left=[-1], right=[-1], value=[0.0])
    spec = dict(
        kind="sklearn_gbr",
        version=T._LEARNED_VERSION,
        machine_id=T._machine_id(),
        feature_names=list(T._FEATURES),
        init=0.0,
        learning_rate=1.0,
        trees=[leaf],
    )
    path = tmp_path / "learned_model.json"
    path.write_text(json.dumps(spec))
    monkeypatch.setenv("SCORCH_AUTOTUNE_MODEL", str(path))
    T._reset_learned_model_cache()
    try:
        assert T._load_learned_model() is not None
        # A model loaded under one LLC used to be served under every later one.
        T._llc_bytes = 131072
        assert T._load_learned_model() is None
        T._llc_bytes = None
        assert T._load_learned_model() is not None
    finally:
        T._reset_learned_model_cache()
