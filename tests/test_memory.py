"""Stage 3: independent numerical verification and journal, no live API."""
import json
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from src.llm import LLMError
from src.memory import ResearchMemory
from src.researcher import Researcher
from src.schemas import AttemptRecord, Hypothesis, ResearchProblem


def problem(objective="anytime_score", **kwargs):
    return ResearchProblem(**({"mu": 1.0, "L": 4.0, "N": 2,
                               "objective": objective} | kwargs))


def hypothesis(steps):
    return Hypothesis(title="Test", reasoning="A candidate", steps=steps)


def researcher_with(*steps):
    client = Mock()
    client.generate.side_effect = [(hypothesis(h), {"total_tokens": 100, "api_attempts": 1})
                                   for h in steps]
    return Researcher(client)


@pytest.mark.parametrize("objective, expected", [("final_error", 0.36), ("anytime_score", 1.64)])
def test_verified_analytic_metrics(objective, expected):
    r = Researcher(Mock())
    result = r.evaluate_hypothesis(problem(objective), hypothesis([0.4, 0.4]))
    v = r.verify_hypothesis(result)
    assert v.passed
    np.testing.assert_allclose(v.prefix_errors, [0.6, 0.36], rtol=1e-12, atol=1e-15)
    assert v.objective_value == pytest.approx(expected)
    assert v.worst_iteration == 2
    assert v.max_relative_difference < 1e-12
    r.llm_client.generate.assert_not_called()


def test_interior_maximum_and_coarse_grid_rejection():
    r = Researcher(Mock())
    p = problem()
    h = hypothesis([1.0, 0.25])
    coarse = r.evaluate_hypothesis(p, h, grid_size=2)
    assert coarse.final_error == 0
    v = r.verify_hypothesis(coarse)
    assert not v.passed
    assert v.final_error == pytest.approx(9 / 16)
    assert "disagree" in v.reason
    fine = r.verify_hypothesis(r.evaluate_hypothesis(p, h))
    assert fine.passed
    assert fine.final_error == pytest.approx(9 / 16)
    with pytest.raises(ValueError):
        r.build_feedback(coarse, v)


def test_corrupted_grid_metrics():
    r = Researcher(Mock())
    result = r.evaluate_hypothesis(problem(), hypothesis([0.4, 0.4]))
    result.objective_value = 0.001
    v = r.verify_hypothesis(result)
    assert not v.passed
    assert v.reason == "Inconsistent grid metrics"


def test_verified_feedback_and_candidate_identity():
    r = Researcher(Mock())
    result = r.evaluate_hypothesis(problem(), hypothesis([0.4, 0.4]))
    v = r.verify_hypothesis(result)
    feedback = r.build_feedback(result, v)
    assert "independent numerical verification; not a formal proof" in feedback
    assert f"Anytime score J: {v.anytime_score!r}" in feedback
    other = r.evaluate_hypothesis(problem(), hypothesis([0.5, 1 / 3]))
    with pytest.raises(ValueError, match="different candidate"):
        r.build_feedback(other, v)


def test_small_errors_high_degree():
    from src.optimizer import QuadraticFunctionOptimizer
    p = problem(L=2.0, N=15, objective="final_error")
    steps = QuadraticFunctionOptimizer(mu=p.mu, L=p.L, N=p.N).chebyshev_steps()
    r = Researcher(Mock())
    v = r.verify_hypothesis(r.evaluate_hypothesis(p, hypothesis(steps.tolist())))
    assert v.passed
    assert v.final_error == pytest.approx(v.optimal_errors[-1], rel=1e-10, abs=0)


def test_two_actual_candidates_and_best_retained(tmp_path):
    p = problem(L=10.0, N=5)
    r = researcher_with([0.81803, 0.34958, 0.18182, 0.12279, 0.10232],
                        [0.9, 0.55, 0.32, 0.18, 0.12])
    path = tmp_path / "run" / "history.jsonl"
    m = ResearchMemory(path, p)
    a = r.run_attempt(p, m.next_attempt_id)
    m.append(a)
    feedback = r.build_feedback(a.result, a.verification)
    b = r.run_attempt(p, m.next_attempt_id, parent_id=a.attempt_id, feedback=feedback)
    m.append(b)
    assert a.status == b.status == "verified"
    assert a.verification.objective_value == pytest.approx(53.320479321851984)
    assert b.verification.objective_value == pytest.approx(437.2815363511662)
    assert m.best_record().attempt_id == 1
    assert b.parent_id == 1 and b.feedback == feedback
    assert feedback in b.user_prompt
    assert b.api_metadata["total_tokens"] == 100
    restored = ResearchMemory(path)
    assert restored.records == [a, b]
    assert restored.problem == p and restored.next_attempt_id == 3
    assert restored.best_record() == a
    assert len(path.read_text().splitlines()) == 2
    for line in path.read_text().splitlines():
        assert isinstance(json.loads(line), dict)


@pytest.mark.parametrize("steps", [[0.4], [0.4, 0.0], [0.4, float('nan')], [0.4, float('inf')]])
def test_invalid_hypothesis_retained(steps, tmp_path):
    p = problem()
    r = researcher_with(steps)
    m = ResearchMemory(tmp_path / "history.jsonl", p)
    a = r.run_attempt(p, 1)
    assert a.status == "rejected" and a.error_stage == "validation"
    assert a.raw_hypothesis is not None and a.api_metadata["total_tokens"] == 100
    m.append(a)
    restored = ResearchMemory(m.path)
    assert restored.records[0] == a
    assert restored.best_record() is None
    if not np.all(np.isfinite(steps)):
        assert isinstance(a.raw_hypothesis["steps"][-1], str)


def test_api_failure_retained(tmp_path):
    p = problem()
    client = Mock()
    client.generate.side_effect = LLMError("Rate limit", {"api_attempts": 1, "total_tokens": None})
    a = Researcher(client).run_attempt(p, 1)
    m = ResearchMemory(tmp_path / "history.jsonl")
    m.append(a)
    assert a.status == "failed" and a.error_stage == "generation"
    assert a.api_metadata["total_tokens"] is None
    assert ResearchMemory(m.path).records[0] == a


def test_verification_mismatch_retained(tmp_path):
    p = problem()
    r = researcher_with([1.0, 0.25])
    a = r.run_attempt(p, 1, grid_size=2)
    m = ResearchMemory(tmp_path / "history.jsonl")
    m.append(a)
    assert a.status == "rejected" and a.error_stage == "verification"
    assert a.result.final_error == 0 and a.verification.final_error == pytest.approx(9 / 16)
    assert m.best_record() is None


@pytest.mark.parametrize("method,stage", [("evaluate_hypothesis", "evaluation"),
                                          ("verify_hypothesis", "verification")])
def test_numerical_failure_retains_metadata(method, stage):
    r = researcher_with([0.4, 0.4])
    setattr(r, method, Mock(side_effect=ValueError("Numerical failure")))
    a = r.run_attempt(problem(), 1)
    assert a.status == "failed" and a.error_stage == stage
    assert a.hypothesis.steps == [0.4, 0.4]
    assert a.api_metadata["total_tokens"] == 100


def test_journal_rejects_bad_ids_and_problem(tmp_path):
    m = ResearchMemory(tmp_path / "history.jsonl", problem())
    r = researcher_with([0.4, 0.4], [0.4, 0.4])
    a = r.run_attempt(problem(), 1)
    m.append(a)
    with pytest.raises(ValueError, match="attempt_id"):
        m.append(a)
    b = r.run_attempt(problem("final_error"), 2)
    with pytest.raises(ValueError, match="same problem"):
        m.append(b)
    with pytest.raises(ValidationError, match="parent_id"):
        AttemptRecord.model_validate(a.model_dump() | {"parent_id": 1})
    assert len(m.records) == 1


def test_rejected_parent_not_allowed(tmp_path):
    p = problem()
    r = researcher_with([0.4], [0.4, 0.4])
    m = ResearchMemory(tmp_path / "history.jsonl")
    m.append(r.run_attempt(p, 1))
    with pytest.raises(ValueError, match="Parent must be"):
        m.append(r.run_attempt(p, 2, parent_id=1))


def test_journal_snapshots_and_malformed_line(tmp_path):
    p = problem()
    r = researcher_with([0.4, 0.4])
    m = ResearchMemory(tmp_path / "history.jsonl")
    a = r.run_attempt(p, 1)
    m.append(a)
    a.hypothesis.steps[0] = 0.9
    best = m.best_record()
    best.hypothesis.steps[0] = 0.8
    assert m.records[0].hypothesis.steps[0] == 0.4
    with m.path.open("a") as f:
        f.write('{broken\n')
    with pytest.raises(ValueError, match="line 2"):
        ResearchMemory(m.path)
