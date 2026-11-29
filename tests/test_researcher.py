"""Тесты генерации гипотез без сети и расхода токенов Groq."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from src.evaluator import QuadraticFunctionEvaluator
from src.llm import LLMClient, LLMError
from src.researcher import HypothesisError, Researcher
from src.schemas import Hypothesis, ResearchProblem


def problem():
    return ResearchProblem(mu=1.0, L=4.0, N=2, objective="anytime_score")


def payload(steps=None):
    return {"title": "Test", "reasoning": "Known example",
            "steps": [0.4, 0.4] if steps is None else steps}


def fake_client(content, finish_reason="stop", usage=True):
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        id="test-response", model="openai/gpt-oss-120b",
        choices=[SimpleNamespace(finish_reason=finish_reason,
                                 message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=80, completion_tokens=20,
                              total_tokens=100) if usage else None,
    )
    return client


def test_success_and_integration():
    client = fake_client(json.dumps(payload()))
    researcher = Researcher(LLMClient(client=client, model="openai/gpt-oss-120b"))
    hypothesis, metadata = researcher.generate_hypothesis(problem(), "Previous J = 2")
    assert isinstance(hypothesis, Hypothesis)
    assert hypothesis.steps == [0.4, 0.4]
    assert metadata["total_tokens"] == 100
    assert metadata["runtime"] >= 0
    assert metadata["api_attempts"] == 1
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "openai/gpt-oss-120b"
    assert "Previous J = 2" in kwargs["messages"][1]["content"]
    schema = kwargs["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"]["additionalProperties"] is False
    assert set(schema["schema"]["required"]) == {"title", "reasoning", "steps"}
    ev = QuadraticFunctionEvaluator(steps=hypothesis.steps, mu=1, L=4, N=2)
    assert np.isclose(ev.worst_case_error(), 0.36)
    client.chat.completions.create.assert_called_once()


@pytest.mark.parametrize("steps", [[0.4], [], [0.0, 0.4], [0.2, 0.4],
                                   [0.4, 1.1], [float('nan'), 0.4],
                                   [float('inf'), 0.4]])
def test_invalid_steps(steps):
    client = fake_client(json.dumps(payload(steps)))
    with pytest.raises(HypothesisError) as error:
        Researcher(LLMClient(client=client)).generate_hypothesis(problem())
    assert error.value.metadata["total_tokens"] == 100


@pytest.mark.parametrize("content", [None, "", "bad JSON", '{"title":"Test"}',
    json.dumps(payload([True, 0.4])), json.dumps(payload(["0.4", 0.4])),
    json.dumps({**payload(), "extra": 1})])
def test_invalid_response(content):
    client = fake_client(content)
    with pytest.raises(LLMError) as error:
        LLMClient(client=client).generate("system", "user", Hypothesis)
    assert error.value.metadata["total_tokens"] == 200
    assert error.value.metadata["api_attempts"] == 2
    assert client.chat.completions.create.call_count == 2


def test_truncated_response():
    client = fake_client(json.dumps(payload()), finish_reason="length")
    with pytest.raises(LLMError, match="Incomplete"):
        LLMClient(client=client).generate("system", "user", Hypothesis)


def test_no_usage_is_unknown():
    client = fake_client(json.dumps(payload()), usage=False)
    _, metadata = LLMClient(client=client).generate("system", "user", Hypothesis)
    assert metadata["total_tokens"] is None


def test_api_failure_no_hidden_retry():
    class RateLimit(Exception):
        status_code = 429
    client = Mock()
    client.chat.completions.create.side_effect = RateLimit()
    with pytest.raises(LLMError, match="Rate limit") as error:
        LLMClient(client=client).generate("system", "user", Hypothesis)
    assert error.value.metadata["status_code"] == 429
    client.chat.completions.create.assert_called_once()


@pytest.mark.parametrize("updates", [{"mu": 0}, {"L": 1}, {"N": 0},
                                       {"N": True}, {"objective": "unknown"},
                                       {"mu": float('nan')}])
def test_invalid_problem(updates):
    params = {"mu": 1.0, "L": 4.0, "N": 2, "objective": "anytime_score"}
    with pytest.raises(ValidationError):
        ResearchProblem(**(params | updates))
