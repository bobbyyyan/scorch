"""Teams of the block-sparse elementwise kernels: the per-host tables and block weights in
scorch_policy.h that scorch_blocked_team reads, and tools/autotune_blocked_teams.py, which fits
and writes them.
"""

import math
import platform
import re
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import autotune_blocked_teams as teams  # noqa: E402
import autotune_policy  # noqa: E402

POLICY_TEXT = (REPO_ROOT / "src" / "scorch" / "csrc" / "scorch_policy.h").read_text()


def model_cells(start_cost, works, sizes):
    """Cells timed as work / k + start_cost * k: the best team rises with work."""
    return [(w, {k: w / k + start_cost * k for k in sizes}) for w in works]


class TestFit:
    SIZES = [1, 2, 4, 8, 16, 24]

    def test_recovers_the_best_team_of_each_power_of_two(self):
        works = [2**e for e in range(10, 31)]
        cells = model_cells(4096.0, works, self.SIZES)
        table = teams.fit_table(cells, self.SIZES)
        assert len(table) == teams.ENTRIES
        for w, times in cells:
            assert teams.team_of(table, w) == min(times, key=times.get)

    def test_never_decreases_on_noisy_cells(self):
        cells = model_cells(1024.0, [2**e for e in range(10, 31)], self.SIZES)
        # a cell in the middle whose best team is 1 cannot pull the table down there
        noisy = [(w, dict(t)) for w, t in cells]
        noisy[8][1][1] = min(noisy[8][1].values()) * 0.5
        table = teams.fit_table(noisy, self.SIZES)
        assert all(a <= b for a, b in zip(table, table[1:]))

    def test_extends_the_ends(self):
        cells = model_cells(4096.0, [2**14, 2**15], self.SIZES)
        table = teams.fit_table(cells, self.SIZES)
        assert table[0] == teams.team_of(table, 2**14)
        assert table[-1] == teams.team_of(table, 2**15)

    def test_regret_of_the_fitted_table_is_at_most_that_of_any_table(self):
        cells = model_cells(2048.0, [3 * 2**e for e in range(10, 28)], self.SIZES)
        fitted = teams.fit_table(cells, self.SIZES)
        assert teams.regret(cells, fitted)[0] == pytest.approx(1.0)
        assert teams.regret(cells, [1] * teams.ENTRIES)[0] > 1.5


class TestBlockWeight:
    @staticmethod
    def rows(per_value, per_block, cells):
        """One-thread times 1 us + per_value * work + per_block * blocks (seconds per unit)."""
        return [
            {
                "work": w,
                "blocks": b,
                "times": {"1": 1e-6 + per_value * w + per_block * b},
            }
            for w, b in cells
        ]

    CELLS = [(w, b) for w in (2_000, 30_000, 400_000) for b in (10, 300, 5_000)]

    @pytest.mark.parametrize("weight", [0, 9, 33, 120])
    def test_recovers_the_cost_of_a_block_in_values(self, weight):
        rows = self.rows(1e-10, weight * 1e-10, self.CELLS)
        assert teams.block_weight(rows) == weight

    def test_needs_three_cells_and_a_positive_cost_per_value(self):
        assert teams.block_weight(self.rows(1e-10, 3e-9, self.CELLS[:2])) == 0
        flat = [{"work": w, "blocks": 0, "times": {"1": 1e-6}} for w in (1, 2, 3)]
        assert teams.block_weight(flat) == 0

    def test_only_the_block_kernels_get_a_weight(self):
        rows = [
            dict(r, times={"1": r["times"]["1"], "2": r["times"]["1"] / 2})
            for r in self.rows(1e-10, 3e-9, self.CELLS)
        ]
        for op in teams.OPS:
            weight, table = teams.fit_operation(op, rows, [1, 2])
            assert weight == (30 if op in teams.BLOCK_OPS else 0), op
            assert len(table) == teams.ENTRIES

    def test_the_table_is_fitted_on_the_weighted_work(self):
        rows = [
            {"work": 1_000, "blocks": 1_000, "times": {"1": 9.0, "4": 1.0}},
            {"work": 1_000, "blocks": 0, "times": {"1": 1.0, "4": 9.0}},
        ]
        assert teams.weighted_cells(rows, 64)[0][0] == 65_000
        table = teams.fit_table(teams.weighted_cells(rows, 64), [1, 4])
        assert teams.team_of(table, 1_000) == 1
        assert teams.team_of(table, 65_000) == 4

    def test_measurements_without_block_counts_are_refused(self):
        measured = {
            "meta": {"host": "h", "machine": "m", "ceiling": 4, "sizes": [1, 2]},
            "cells": [{"op": "sum", "work": 1, "times": {"1": 1.0, "2": 1.0}}],
        }
        with pytest.raises(SystemExit, match="no block counts"):
            teams.report(measured, None)


class TestShippedTables:
    def test_each_table_has_every_entry_and_never_decreases(self):
        tables, weights = teams.shipped(POLICY_TEXT, apple_arm64=False)
        assert set(tables) == set(teams.OPS)
        for op, table in tables.items():
            assert len(table) == teams.ENTRIES, op
            assert table[0] >= 1, op
            assert all(a <= b for a, b in zip(table, table[1:])), op

    def test_only_the_block_kernels_weigh_blocks(self):
        _, weights = teams.shipped(POLICY_TEXT, apple_arm64=False)
        assert set(weights) == set(teams.OPS)
        for op, weight in weights.items():
            assert weight >= 0, op
            if op not in teams.BLOCK_OPS:
                assert weight == 0, op

    def test_apple_arm64_keeps_the_thread_rule(self):
        # No table fitted on an Apple M5 has passed the operators' A/B against the rule.
        assert teams.shipped(POLICY_TEXT, apple_arm64=True) is None

    def test_the_entry_count_and_first_power_match_the_header(self):
        entries = re.search(r"#define SCORCH_BLOCKED_TEAM_ENTRIES (\d+)", POLICY_TEXT)
        log2_min = re.search(r"#define SCORCH_BLOCKED_TEAM_LOG2_MIN (\d+)", POLICY_TEXT)
        assert int(entries.group(1)) == teams.ENTRIES
        assert int(log2_min.group(1)) == teams.LOG2_MIN


@pytest.fixture(scope="module")
def module():
    from scorch._core import blocked

    module, ceiling_of = blocked._kernels()
    return module, ceiling_of()


def tuned_tables():
    tuned = REPO_ROOT / "src" / "scorch" / "csrc" / "scorch_policy_tuned.h"
    return tuned.exists() and "SCORCH_BLOCKED_BLOCK_WORK" in tuned.read_text()


def thread_rule(work, rows, ceiling):
    """scorch_nthreads with SCORCH_GRAIN_SPMM (150,000) and one row per thread."""
    return max(1, min(rows, work // 150_000, ceiling))


class TestKernelTeams:
    def test_reads_this_hosts_table(self, module):
        module, ceiling = module
        apple = sys.platform == "darwin" and platform.machine() == "arm64"
        if tuned_tables():
            pytest.skip("this host's tuned header replaces the shipped tables")
        shipped = teams.shipped(POLICY_TEXT, apple_arm64=apple)
        assert module.teams_by_rule == (shipped is None)
        if shipped is None:
            pytest.skip("this host keeps the thread rule (test_keeps_the_thread_rule)")
        tables, weights = shipped
        assert module.block_work == tuple(weights[op] for op in teams.OPS)
        for i, op in enumerate(teams.OPS):
            for e in range(teams.ENTRIES):
                work = 2 ** (teams.LOG2_MIN + e)
                want = min(tables[op][e], ceiling)
                assert module.team(i, work, 1 << 40, ceiling) == want
                # blocks count weights[op] values each: the same entry, reached through blocks
                blocks = 7
                values = work - weights[op] * blocks
                if values >= 0:
                    got = module.team(i, values, 1 << 40, ceiling, blocks=blocks)
                    assert got == want, (op, e)

    def test_keeps_the_thread_rule(self, module):
        module, ceiling = module
        if not module.teams_by_rule:
            pytest.skip("this host reads team tables")
        for op in range(len(teams.OPS)):
            for work in (0, 1, 149_999, 150_000, 449_999, 1_000_000, 10**7, 10**9):
                for rows in (1, 3, 64, 1 << 20):
                    # the table work, blocks and units differ from the rule's: the rule
                    # reads its own
                    got = module.team(
                        op, 7 * work + 1, 1, ceiling, work, rows, blocks=99
                    )
                    assert got == thread_rule(work, rows, ceiling), (op, work, rows)

    def test_never_decreases_with_work_and_respects_both_caps(self, module):
        module, ceiling = module
        for op in range(len(teams.OPS)):
            got = [
                module.team(op, int(1.5 * 2**e), 1 << 40, ceiling) for e in range(0, 40)
            ]
            assert all(a <= b for a, b in zip(got, got[1:]))
            assert all(1 <= k <= ceiling for k in got)
            assert module.team(op, 1 << 40, 3, ceiling) <= 3
            assert module.team(op, 1 << 40, 1 << 40, 2) <= 2
            assert module.team(op, 0, 1 << 40, ceiling) == got[0]

    def test_refuses_an_unknown_operation_and_negative_blocks(self, module):
        module, ceiling = module
        with pytest.raises(RuntimeError, match="op must be"):
            module.team(5, 1 << 20, 1 << 20, ceiling)
        with pytest.raises(RuntimeError, match="blocks must not be negative"):
            module.team(2, 1 << 20, 1 << 20, ceiling, blocks=-1)


class TestTunedHeader:
    TABLES = {op: [1] * 10 + [8] * (teams.ENTRIES - 10) for op in teams.OPS}
    WEIGHTS = {op: (24 if op in teams.BLOCK_OPS else 0) for op in teams.OPS}

    def test_merge_keeps_other_definitions_and_replaces_the_tables(self):
        existing = "\n".join(
            [
                "// GENERATED by tools/autotune_policy.py --adopt",
                "#pragma once",
                "#define SCORCH_CHUNK_MIN 8L",
                "// blocked teams: an earlier run",
                "#define SCORCH_BLOCKED_BLOCK_WORK 0, 0, 1, 1, 1",
                "#define SCORCH_BLOCKED_TEAMS_MAP " + ", ".join(["2"] * teams.ENTRIES),
            ]
        )
        merged = teams.merge_tuned_header(
            existing, self.TABLES, self.WEIGHTS, "this run"
        )
        assert "#define SCORCH_CHUNK_MIN 8L" in merged
        assert "an earlier run" not in merged
        assert merged.count("#define SCORCH_BLOCKED_TEAMS_MAP ") == 1
        assert merged.count("#define SCORCH_BLOCKED_BLOCK_WORK ") == 1
        assert "#define SCORCH_BLOCKED_BLOCK_WORK 0, 0, 24, 24, 24" in merged
        assert "// blocked teams: this run" in merged
        for line in teams.header_lines(self.TABLES, self.WEIGHTS):
            assert line in merged

    def test_a_new_header_is_guarded(self):
        merged = teams.merge_tuned_header("", self.TABLES, self.WEIGHTS, "first run")
        assert "#pragma once" in merged

    def test_the_policy_tool_keeps_the_tables(self, tmp_path, monkeypatch):
        tuned = tmp_path / "scorch_policy_tuned.h"
        tuned.write_text(
            teams.merge_tuned_header("", self.TABLES, self.WEIGHTS, "first run")
        )
        monkeypatch.setattr(autotune_policy, "TUNED_H", tuned)
        knobs = dict(autotune_policy.DEFAULTS)
        knobs["SCORCH_CHUNK_MIN"] = knobs["SCORCH_CHUNK_MIN"] + 1
        meta = {
            "host": "h",
            "hw": 4,
            "tuned_score": 1.1,
            "default_score": 1.0,
            "gain_pct": 10.0,
        }
        autotune_policy.write_tuned_header(knobs, meta)
        text = tuned.read_text()
        assert f"#define SCORCH_CHUNK_MIN {knobs['SCORCH_CHUNK_MIN']}L" in text
        for line in teams.header_lines(self.TABLES, self.WEIGHTS):
            assert line in text


def test_the_grid_spans_the_tables_powers_of_two():
    works = [n * n * d for n, b, d, t in teams.grid(quick=False)]
    assert math.log2(min(works)) < teams.LOG2_MIN + 2
    assert math.log2(max(works)) > teams.LOG2_MIN + 10


def test_a_grid_cell_without_a_stored_block_is_skipped():
    # Seed 7 stores none of the 256 blocks of n = 256, b = 16 at 1%: no kernel sizes a team
    # for it, so the sweep must skip the cell rather than read the previous cell's record.
    assert teams.grid_matrices(256, 16, 0.01, "float32") is None


def test_grid_operands_share_and_differ_in_pattern_as_named():
    a, same, other, dense = teams.grid_matrices(512, 4, 0.05, "float64")
    for m in (a, same, other):
        assert m.layout == torch.sparse_bsr and m.values().shape[1:] == (4, 4)
        assert m.dtype == torch.float64
    assert torch.equal(a.crow_indices(), same.crow_indices())
    assert torch.equal(a.col_indices(), same.col_indices())
    assert not torch.equal(a.col_indices(), other.col_indices())
    assert dense.shape == (512, 512) and dense.layout == torch.strided
