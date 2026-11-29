"""Regression tests for Groq 400 and completion-budget failures (offline)."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.llm import LLMClient, LLMError
from src.schemas import Hypothesis


class APIError(Exception):
    def __init__(self, code, message, status=400):
        self.status_code = status
        self.body = {"error": {"code": code, "message": message}}
        self.request_id = "test-request"


def response(finish="stop", tokens=100):
    return SimpleNamespace(
        id="test-response", model="openai/gpt-oss-120b",
        choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(
            content=json.dumps({"title": "Test", "reasoning": "Reason", "steps": [0.4]})))],
        usage=SimpleNamespace(prompt_tokens=80, completion_tokens=tokens - 80,
                              total_tokens=tokens),
    )


def test_generation_400_recovery_preserves_unknown_usage():
    client = Mock()
    client.chat.completions.create.side_effect = [
        APIError("json_validate_failed", "Failed to validate JSON"), response()]
    h, meta = LLMClient(client=client).generate("system", "user", Hypothesis)
    assert h.steps == [0.4]
    assert meta["api_attempts"] == 2
    assert meta["total_tokens"] is None
    assert meta["known_total_tokens"] == 100
    assert meta["attempts"][0]["error_code"] == "json_validate_failed"
    assert meta["attempts"][1]["outcome"] == "success"
    assert client.chat.completions.create.call_count == 2
    for call in client.chat.completions.create.call_args_list:
        assert call.kwargs["max_completion_tokens"] == 4096
        assert call.kwargs["response_format"]["json_schema"]["strict"] is True


def test_length_retry_accounts_for_both_responses():
    client = Mock()
    client.chat.completions.create.side_effect = [response("length", 200), response()]
    _, meta = LLMClient(client=client).generate("system", "user", Hypothesis)
    assert meta["total_tokens"] == 300
    assert meta["api_attempts"] == 2


@pytest.mark.parametrize("status,code", [(400, "invalid_request_error"), (401, "auth"), (429, "rate_limit")])
def test_non_generation_errors_not_retried(status, code):
    client = Mock()
    client.chat.completions.create.side_effect = APIError(code, "Provider explanation", status)
    with pytest.raises(LLMError, match="Provider explanation") as exc:
        LLMClient(client=client).generate("system", "user", Hypothesis)
    assert exc.value.metadata["status_code"] == status
    assert exc.value.metadata["error_code"] == code
    assert client.chat.completions.create.call_count == 1


def test_retry_exhausted_has_two_errors():
    client = Mock()
    client.chat.completions.create.side_effect = APIError("json_validate_failed", "Failed to validate JSON")
    with pytest.raises(LLMError) as exc:
        LLMClient(client=client).generate("system", "user", Hypothesis)
    assert exc.value.metadata["api_attempts"] == 2
    assert len(exc.value.metadata["attempts"]) == 2


def test_single_attempt_mode():
    client = Mock()
    client.chat.completions.create.side_effect = APIError("json_validate_failed", "Failed to validate JSON")
    with pytest.raises(LLMError) as exc:
        LLMClient(client=client, max_attempts=1).generate("system", "user", Hypothesis)
    assert exc.value.metadata["api_attempts"] == 1


def test_api_key_not_logged(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_testsecret")
    client = Mock()
    client.chat.completions.create.side_effect = APIError("auth", "Bad key gsk_testsecret", 401)
    with pytest.raises(LLMError) as exc:
        LLMClient(client=client).generate("system", "user", Hypothesis)
    assert "gsk_testsecret" not in str(exc.value)
    assert "gsk_testsecret" not in json.dumps(exc.value.metadata)
