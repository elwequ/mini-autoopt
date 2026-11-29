"""Тесты оценки и обратной связи без сети и ключа Groq."""
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from src.evaluator import QuadraticFunctionEvaluator
from src.researcher import Researcher
from src.schemas import ExperimentResult, Hypothesis, ResearchProblem


def make_problem(objective="anytime_score", **kwargs):
    params = {"mu": 1.0, "L": 4.0, "N": 2, "objective": objective}
    return ResearchProblem(**(params | kwargs))


def hypothesis(steps):
    return Hypothesis(title="Test", reasoning="Analytic example", steps=steps)


@pytest.mark.parametrize("objective, expected", [("final_error", 0.36), ("anytime_score", 1.64)])
def test_analytic_metrics(objective, expected):
    client = Mock()
    researcher = Researcher(client)
    result = researcher.evaluate_hypothesis(make_problem(objective), hypothesis([0.4, 0.4]))
    assert isinstance(result, ExperimentResult)
    np.testing.assert_allclose(result.prefix_errors, [0.6, 0.36], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result.optimal_errors, [0.6, 9 / 41], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result.error_ratios, [1.0, 1.64], rtol=1e-12, atol=1e-15)
    assert result.final_error == pytest.approx(0.36)
    assert result.anytime_score == pytest.approx(1.64)
    assert result.objective_value == pytest.approx(expected)
    assert result.worst_iteration == 2
    assert result.grid_size == 10_001
    client.generate.assert_not_called()


def test_reported_groq_hypothesis():
    researcher = Researcher(Mock())
    problem = make_problem(L=10.0, N=5)
    h = hypothesis([0.8195, 0.3502, 0.1818, 0.1228, 0.1023])
    result = researcher.evaluate_hypothesis(problem, h)
    assert result.final_error == pytest.approx(0.07722076332888043, rel=1e-10)
    assert result.anytime_score == pytest.approx(53.54927640469138, rel=1e-10)
    assert result.worst_iteration == 3


def test_consistency_with_existing_evaluator_and_grid_size():
    researcher = Researcher(Mock())
    problem = make_problem(L=10.0, N=5)
    h = hypothesis([0.12, 0.3, 0.19, 0.8, 0.22])
    result = researcher.evaluate_hypothesis(problem, h, grid_size=123)
    evaluator = QuadraticFunctionEvaluator(steps=h.steps, mu=1, L=10, N=5)
    assert result.grid_size == 123
    assert result.final_error == pytest.approx(evaluator.worst_case_error(123))
    assert result.anytime_score == pytest.approx(evaluator.anytime_score(123))


def test_permutation_and_worst_iteration():
    researcher = Researcher(Mock())
    p = make_problem()
    a = researcher.evaluate_hypothesis(p, hypothesis([0.5, 1 / 3]))
    b = researcher.evaluate_hypothesis(p, hypothesis([1 / 3, 0.5]))
    assert a.final_error == pytest.approx(b.final_error)
    assert a.anytime_score > b.anytime_score
    assert a.worst_iteration == 1
    assert b.worst_iteration == 2


@pytest.mark.parametrize("steps", [[], [0.4], [0.4, 0.0], [0.2, 0.4], [0.4, 1.1],
                                   [0.4, float('nan')], [0.4, float('inf')]])
def test_direct_evaluation_revalidates_steps(steps):
    with pytest.raises(ValueError):
        Researcher(Mock()).evaluate_hypothesis(make_problem(), hypothesis(steps))


@pytest.mark.parametrize("grid_size", [0, 1, 2.5, True])
def test_invalid_grid(grid_size):
    with pytest.raises(ValueError):
        Researcher(Mock()).evaluate_hypothesis(make_problem(), hypothesis([0.4, 0.4]), grid_size)


def test_feedback_for_anytime_and_final():
    client = Mock()
    researcher = Researcher(client)
    for objective, hint in [("anytime_score", "largest bottleneck"),
                            ("final_error", "Reordering the same steps")]:
        result = researcher.evaluate_hypothesis(make_problem(objective), hypothesis([0.4, 0.4]))
        text = researcher.build_feedback(result)
        assert "not independently verified" in text
        assert "Steps (execution order): [0.4, 0.4]" in text
        assert "Worst iteration (largest ratio, 1-based): 2" in text
        assert f"Selected objective ({objective})" in text
        assert "R_k*" in text and "Error ratios" in text and hint in text
    client.generate.assert_not_called()


def test_two_call_integration():
    client = Mock()
    client.generate.side_effect = [(hypothesis([0.5, 1 / 3]), {"total_tokens": 100}),
                                   (hypothesis([1 / 3, 0.5]), {"total_tokens": 120})]
    researcher = Researcher(client)
    p = make_problem()
    first, _ = researcher.generate_hypothesis(p)
    before = researcher.evaluate_hypothesis(p, first)
    feedback = researcher.build_feedback(before)
    second, meta = researcher.generate_hypothesis(p, feedback)
    after = researcher.evaluate_hypothesis(p, second)
    assert after.objective_value < before.objective_value
    assert meta["total_tokens"] == 120
    assert client.generate.call_count == 2
    assert feedback in client.generate.call_args.args[1]


def test_serialization_and_snapshot():
    h = hypothesis([0.4, 0.4])
    result = Researcher(Mock()).evaluate_hypothesis(make_problem(), h)
    h.steps[0] = 0.8
    assert result.hypothesis.steps == [0.4, 0.4]
    assert ExperimentResult.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        ExperimentResult.model_validate(result.model_dump() | {"objective_value": float("inf")})
