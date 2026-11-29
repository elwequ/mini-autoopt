"""Offline integration tests for experimental controls and saved benchmark data."""
import csv
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from main import run_research
from experiments.run_benchmark import (make_plan, parse_case, export_results,
                                       numerical_baselines, run_benchmark)
from src.llm import LLMClient
from src.memory import ResearchMemory
from src.schemas import ResearchProblem


def fake_client(steps_list):
    sdk = Mock()
    sdk.chat.completions.create.side_effect = [SimpleNamespace(
        id=f"mock-{i}", model="openai/gpt-oss-120b",
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
            content=json.dumps(dict(title="Test", reasoning="Test", steps=steps))))])
        for i, steps in enumerate(steps_list)]
    return LLMClient(client=sdk), sdk.chat.completions.create


@pytest.mark.parametrize("strategy,parents", [("independent", [None, None, None]),
                                               ("latest", [None, 1, 2]),
                                               ("sequential", [None, 1, 1])])
def test_controls_use_distinct_context(tmp_path, strategy, parents):
    client, calls = fake_client([[0.4, 0.4], [1.0, 1.0], [0.5, 1/3]])
    problem = ResearchProblem(mu=1.0, L=4.0, N=2, objective="anytime_score")
    summary, output = run_research(problem, strategy=strategy, attempts=3,
                                   llm_client=client, output_root=tmp_path)
    records = ResearchMemory(output / "history.jsonl").records
    assert [r.parent_id for r in records] == parents
    assert summary["attempts"] == 3 and summary["status_counts"]["verified"] == 3
    assert summary["best_objective"] == min(r.verification.objective_value for r in records)
    assert calls.call_count == 3
    if strategy == "independent":
        assert len({r.user_prompt for r in records}) == 1
    elif strategy == "latest":
        assert "not independently verified" in records[-1].feedback
        assert "[1.0, 1.0]" in records[-1].feedback
    else:
        assert "independent numerical verification" in records[-1].feedback


def test_plan_balanced_and_reproducible():
    cases = [parse_case("10:5"), parse_case("30:10")]
    strategies = ["independent", "latest", "sequential", "branching"]
    plan = make_plan(cases, strategies, 3, 42)
    assert plan == make_plan(cases, strategies, 3, 42)
    assert len(plan) == 24
    for case in (1, 2):
        for repeat in (1, 2, 3):
            assert {j["strategy"] for j in plan if (j["case_id"], j["repeat"]) == (case, repeat)} == set(strategies)


def config():
    cases = [parse_case("4:2")]
    return dict(cases=cases, plan=make_plan(cases, ["independent", "latest", "sequential", "branching"], 1, 42),
                model="openai/gpt-oss-120b", attempts=2, grid_size=1001,
                random_trials=4, powell_maxfev=20, seed=42)


def test_full_benchmark_and_resume(tmp_path):
    c = config()
    client, calls = fake_client([[0.4, 0.4], [0.5, 1/3]] * 4)
    assert run_benchmark(tmp_path, c, client) == 0
    rows, attempts = export_results(tmp_path, c)
    assert len(rows) == 4 and len(attempts) == 8
    assert all(r["complete"] and r["total_tokens"] == 300 for r in rows)
    assert all(r["verified_objective"] is not None for r in attempts)
    assert calls.call_count == 8
    assert run_benchmark(tmp_path, c, client) == 0
    assert calls.call_count == 8
    assert len(list(csv.DictReader((tmp_path / "attempts.csv").open()))) == 8
    assert json.loads((tmp_path / "progress.json").read_text())["complete_runs"] == 4


def test_numerical_results_saved(tmp_path):
    c = config()
    rows = numerical_baselines(tmp_path, c)
    assert len(rows) == 5
    assert numerical_baselines(tmp_path, c) == rows
    assert (tmp_path / "numerical_baselines.csv").exists()
    assert all(r["J"] >= 1 - 1e-8 for r in rows)


def test_partial_run_not_overwritten(tmp_path):
    c = config()
    client, calls = fake_client([[0.4, 0.4]])
    calls.side_effect = [calls.side_effect.__next__(), KeyboardInterrupt()]
    assert run_benchmark(tmp_path, c, client) == 130
    rows, _ = export_results(tmp_path, c)
    assert len(rows) == 1 and not rows[0]["complete"]
    assert rows[0]["attempts"] == 1
    assert rows[0]["stop_reason"] == "interrupted"
    new_client, new_calls = fake_client([[0.4, 0.4], [0.5, 1/3]] * 3)
    assert run_benchmark(tmp_path, c, new_client) == 0
    assert new_calls.call_count == 6
    rows, _ = export_results(tmp_path, c)
    assert len(rows) == 4 and sum(r["complete"] for r in rows) == 3
