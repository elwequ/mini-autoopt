"""End-to-end tests, using a mocked HTTP transport and the real research core."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from main import run_research, build_parser
from src.llm import LLMClient, LLMError
from src.memory import ResearchMemory
from src.schemas import Hypothesis, ResearchProblem


class RateError(Exception):
    status_code = 429

    def __init__(self, message, headers=None):
        self.body = {"error": {"message": message, "code": "rate_limit_exceeded"}}
        self.response = SimpleNamespace(headers=headers or {})


def reply(steps=(0.4, 0.4)):
    return SimpleNamespace(
        id="offline", model="openai/gpt-oss-120b",
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
            content=json.dumps({"title": "Candidate", "reasoning": "Test", "steps": steps})))],
    )


def mock_client(responses, **kwargs):
    sdk = Mock()
    sdk.chat.completions.create.side_effect = responses
    return LLMClient(client=sdk, **kwargs), sdk.chat.completions.create


def problem():
    return ResearchProblem(mu=1.0, L=4.0, N=2, objective="anytime_score")


@pytest.mark.parametrize("error,expected", [
    (RateError("TPM exceeded. Please try again in 5.279999999s."), 6.279999999),
    (RateError("Rate limit", {"Retry-After": "2"}), 3.0),
    (RateError("RPM exceeded. Please try again in 4s.", {"retry-after": "2"}), 5.0),
])
def test_rate_limit_retry(monkeypatch, error, expected):
    sleep = Mock()
    monkeypatch.setattr("src.llm.time.sleep", sleep)
    client, calls = mock_client([error, reply()])
    _, meta = client.generate("system", "user", Hypothesis)
    sleep.assert_called_once_with(pytest.approx(expected))
    assert calls.call_count == meta["api_attempts"] == 2
    assert meta["attempts"][0]["retry_delay_seconds"] == pytest.approx(expected)
    assert meta["total_tokens"] is None and meta["known_total_tokens"] == 150
    assert meta["attempts"][1]["outcome"] == "success"


@pytest.mark.parametrize("error", [
    RateError("TPD per day exhausted; try again in 1s.", {"retry-after": "1"}),
    RateError("RPM exceeded; try again in 120s."),
    RateError("Rate limit: no reset provided"),
    RateError("TPM: Limit 8000, Used 0, Requested 9000. Try again in 1s."),
])
def test_rate_limit_stops_when_wait_cannot_help(monkeypatch, error):
    sleep = Mock()
    monkeypatch.setattr("src.llm.time.sleep", sleep)
    client, calls = mock_client([error, reply()])
    with pytest.raises(LLMError) as exc:
        client.generate("system", "user", Hypothesis)
    assert exc.value.metadata["status_code"] == 429
    assert calls.call_count == 1
    sleep.assert_not_called()


def test_rate_limit_retry_cap(monkeypatch):
    monkeypatch.setattr("src.llm.time.sleep", Mock())
    error = RateError("TPM; try again in 1s.")
    client, calls = mock_client([error] * 3, max_attempts=3)
    with pytest.raises(LLMError) as exc:
        client.generate("system", "user", Hypothesis)
    assert calls.call_count == exc.value.metadata["api_attempts"] == 3


def test_no_wait_when_disabled(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr("src.llm.time.sleep", sleep)
    client, calls = mock_client([RateError("TPM; try again in 1s."), reply()], max_rate_wait=0)
    with pytest.raises(LLMError):
        client.generate("system", "user", Hypothesis)
    sleep.assert_not_called()
    assert calls.call_count == 1


@pytest.mark.parametrize("strategy", ["sequential", "branching"])
def test_full_research_with_retry(tmp_path, monkeypatch, strategy):
    monkeypatch.setattr("src.llm.time.sleep", Mock())
    client, calls = mock_client([reply(), RateError("TPM; try again in 1s."),
                                 reply((0.5, 1/3)), reply((0.6, 0.8))], max_attempts=3)
    summary, output = run_research(problem(), strategy=strategy, attempts=3,
                                   llm_client=client, output_root=tmp_path)
    assert summary["attempts"] == 3
    assert summary["status_counts"]["verified"] == 3
    assert summary["api_attempts"] == calls.call_count == 4
    assert summary["max_http_calls"] == 9
    assert summary["known_total_tokens"] == 450 and summary["total_tokens"] is None
    assert summary["stop_reason"] == "attempt_budget_reached"
    assert json.loads((output / "summary.json").read_text()) == summary
    config = json.loads((output / "run_config.json").read_text())
    assert config["strategy"] == strategy and config["max_api_attempts"] == 3
    history = ResearchMemory(output / "history.jsonl", problem())
    assert history.best_record().attempt_id == summary["best_attempt_id"]
    assert history.records[1].api_metadata["api_attempts"] == 2
    assert history.records[1].parent_id == (None if strategy == "branching" else 1)
    curve = [p["best_so_far"] for p in summary["trajectory"]]
    assert curve == sorted(curve, reverse=True)


def test_daily_quota_preserves_partial_research(tmp_path):
    client, calls = mock_client([reply(), RateError("TPD per day exhausted")])
    summary, output = run_research(problem(), attempts=5, llm_client=client, output_root=tmp_path)
    assert summary["stop_reason"] == "api_http_429"
    assert summary["attempts"] == calls.call_count == 2
    assert summary["best_attempt_id"] == 1
    assert ResearchMemory(output / "history.jsonl").records[-1].status == "failed"


def test_interrupt_preserves_previous_records(tmp_path):
    client, _ = mock_client([reply(), KeyboardInterrupt()])
    summary, output = run_research(problem(), attempts=5, llm_client=client, output_root=tmp_path)
    assert summary["stop_reason"] == "interrupted"
    assert summary["unrecorded_inflight_usage_possible"] is True
    assert summary["attempts"] == 1
    assert len(ResearchMemory(output / "history.jsonl").records) == 1


def test_separate_run_directories(tmp_path):
    client, _ = mock_client([reply(), reply()])
    _, first = run_research(problem(), attempts=1, llm_client=client, output_root=tmp_path)
    _, second = run_research(problem(), attempts=1, llm_client=client, output_root=tmp_path)
    assert first != second
    assert len(ResearchMemory(first / "history.jsonl").records) == 1
    assert len(ResearchMemory(second / "history.jsonl").records) == 1


def test_cli_defaults():
    args = build_parser().parse_args([])
    assert args.max_api_attempts == 3 and args.attempts == 5
    assert args.max_rate_wait == 60 and args.strategy == "sequential"


def test_cli_runs_complete_pipeline(tmp_path, monkeypatch, capsys):
    import main as entry
    client, calls = mock_client([reply(), reply((0.5, 1/3))], max_attempts=3)
    monkeypatch.setattr(entry, "LLMClient", lambda **kwargs: client)
    code = entry.main(["--mu", "1", "--L", "4", "--N", "2", "--attempts", "2",
                       "--strategy", "branching", "--output-root", str(tmp_path)])
    assert code == 0 and calls.call_count == 2
    output = next(tmp_path.iterdir())
    assert json.loads((output / "summary.json").read_text())["attempts"] == 2
    assert "at most 6 HTTP calls" in capsys.readouterr().out


def test_wait_budget_is_cumulative(monkeypatch):
    # Simulate the passage of time without slowing down the test suite.
    clock = [0.0]
    monkeypatch.setattr("src.llm.time.perf_counter", lambda: clock[0])
    monkeypatch.setattr("src.llm.time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    error = RateError("TPM; try again in 3s.")
    client, calls = mock_client([error, error, reply()], max_attempts=3, max_rate_wait=6)
    with pytest.raises(LLMError) as exc:
        client.generate("system", "user", Hypothesis)
    assert calls.call_count == 2
    assert exc.value.metadata["rate_limit_wait_seconds"] == 4.0
