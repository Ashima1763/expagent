"""Tests for running the benchmark over seeds and writing the results."""

import pandas as pd
import pytest

from expagent.agents.orchestrator import AgentModels, PipelineConfig
from expagent.eval import Category, System
from expagent.eval.__main__ import main
from expagent.eval.report import accuracy_by_seed, run_seeds, tables_markdown, write_results

COUNTS = {Category.CLEAN_WIN: 1, Category.SRM: 1}
SYSTEMS = [
    System("baseline", PipelineConfig.baseline(), AgentModels.offline, "naive alone"),
    System("full", PipelineConfig.full(), AgentModels.offline, "everything"),
]


@pytest.fixture(scope="module")
def report():
    return run_seeds([1, 2], SYSTEMS, scale=0.15, counts=COUNTS)


def test_seeds_are_merged_with_unique_ids(report):
    ids = [c.case_id for c in report.cases]
    assert ids == ["s1-clean-win-01", "s1-srm-01", "s2-clean-win-01", "s2-srm-01"]
    assert len(report.scores) == 2 * 4
    assert {s.case_id for s in report.scores} == set(ids)


def test_accuracy_by_seed(report):
    table = accuracy_by_seed(report)
    assert list(table.index) == ["1", "2"] and list(table.columns) == ["baseline", "full"]
    for seed in ("1", "2"):
        prefix = f"s{seed}-"
        mine = [s for s in report.scores if s.system == "full" and s.case_id.startswith(prefix)]
        assert table.loc[seed, "full"] == pytest.approx(sum(s.correct for s in mine) / 2)


def test_tables_markdown(report):
    text = tables_markdown(report, [1, 2])
    for heading in (
        "# Benchmark tables",
        "## Summary",
        "## Decision accuracy by category",
        "## Problem detection recall",
        "## Effect estimates by category",
        "## Decision accuracy by seed",
    ):
        assert heading in text
    assert "seeds 1, 2: 4 cases, 2 systems" in text and "- `full`: everything" in text


def test_write_results(report, tmp_path):
    written = write_results(report, tmp_path / "out", [1, 2])
    names = {p.name for p in written}
    assert {"scores.csv", "tables.md"} <= names
    scores = pd.read_csv(tmp_path / "out" / "scores.csv")
    assert len(scores) == 8 and {"system", "correct", "abs_error"} <= set(scores.columns)


def test_figures(report, tmp_path):
    pytest.importorskip("matplotlib")
    from expagent.eval.report import plot_results

    paths = plot_results(report, tmp_path)
    assert [p.name for p in paths] == ["accuracy_by_category.png", "detection_by_problem.png"]
    assert all(p.stat().st_size > 1_000 for p in paths)


def test_command_line(tmp_path, capsys):
    code = main(
        ["--seeds", "5", "--per-category", "1", "--scale", "0.1", "--out", str(tmp_path)]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "seed 5: 9 cases" in out and "wrote" in out and "decision_accuracy" in out
    assert (tmp_path / "tables.md").exists()
