"""Stage 4: end-to-end research with mocked LLM, real numerical modules."""
import json
from unittest.mock import Mock

import pytest

from src.llm import LLMError
from src.memory import ResearchMemory
from src.pipeline import ResearchPipeline, save_summary
from src.researcher import Researcher
from src.schemas import Hypothesis, ResearchProblem


def problem(objective="anytime_score"):
    return ResearchProblem(mu=1.0, L=4.0, N=2, objective=objective)


def candidate(steps, tokens=100, calls=1):
    return (Hypothesis(title="Candidate", reasoning="Test motivation", steps=steps),
            {"total_tokens": tokens, "prompt_tokens": tokens // 2,
             "completion_tokens": tokens - tokens // 2, "api_attempts": calls})


def make_pipeline(tmp_path, responses, p=None, grid_size=10_001):
    p = p or problem()
    client = Mock()
    client.generate.side_effect = responses
    researcher = Researcher(client)
    memory = ResearchMemory(tmp_path / "history.jsonl", p)
    return ResearchPipeline(researcher, memory, p, grid_size=grid_size), client


def test_first_and_followup_context(tmp_path):
    pipeline, client = make_pipeline(tmp_path, [candidate([0.4, 0.4]), candidate([1/3, 0.5])])
    summary = pipeline.run(2)
    a, b = pipeline.memory.records
    assert a.parent_id is None and a.feedback is None
    assert b.parent_id == 1 and "independent numerical verification" in b.feedback
    assert "Best verified candidate so far" in b.user_prompt
    assert client.generate.call_count == 2
    assert summary["best_attempt_id"] == 2
    assert summary["status_counts"] == {"verified": 2, "rejected": 0, "failed": 0}


def test_worse_candidate_does_not_replace_incumbent(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [candidate([0.4, 0.4]), candidate([1., 1.]),
                                          candidate([1/3, 0.5])])
    summary = pipeline.run(3)
    a, b, c = pipeline.memory.records
    assert b.verification.objective_value > a.verification.objective_value
    assert c.parent_id == 1
    assert "Most recent alternative (attempt 2) was not better" in c.feedback
    assert summary["best_attempt_id"] == 3
    values = [row["best_so_far"] for row in summary["trajectory"]]
    assert values[0] == values[1] and values[2] < values[1]


def test_failed_and_rejected_attempts_count_and_recover(tmp_path):
    failure = LLMError("output failure", {"api_attempts": 2, "total_tokens": None,
                                         "known_total_tokens": 30})
    pipeline, client = make_pipeline(tmp_path, [failure, candidate([0.4]), candidate([0.4, 0.4])])
    summary = pipeline.run(3)
    a,b,c = pipeline.memory.records
    assert [r.status for r in (a,b,c)] == ["failed", "rejected", "verified"]
    assert a.parent_id is b.parent_id is c.parent_id is None
    assert "Rejected steps" in c.feedback
    assert summary["api_attempts"] == 4
    assert summary["total_tokens"] is None
    assert summary["known_total_tokens"] == 230
    assert summary["records_with_unknown_total_tokens"] == 1
    assert client.generate.call_count == 3


@pytest.mark.parametrize("status", [401, 403, 404, 429])
def test_terminal_api_error_stops_after_logging(tmp_path, status):
    failure = LLMError("API error", {"status_code": status, "api_attempts": 1})
    pipeline, client = make_pipeline(tmp_path, [candidate([0.4,0.4]), failure])
    summary = pipeline.run(5)
    assert summary["stop_reason"] == f"api_http_{status}"
    assert summary["attempts"] == client.generate.call_count == 2
    assert ResearchMemory(pipeline.memory.path).records[-1].status == "failed"
    assert summary["best_attempt_id"] == 1


def test_verifier_rejection_cannot_be_parent(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [candidate([1.,0.25]), candidate([0.4,0.4])], grid_size=2)
    summary = pipeline.run(2)
    a,b = pipeline.memory.records
    assert a.status == "rejected" and a.error_stage == "verification"
    assert b.status == "verified" and b.parent_id is None
    assert summary["best_attempt_id"] == 2


def test_no_verified_result(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [candidate([0.4]), candidate([0.4, -1.])])
    summary = pipeline.run(2)
    assert summary["best_attempt_id"] is None and summary["best_objective"] is None
    assert summary["best_steps"] is None
    assert all(row["best_so_far"] is None for row in summary["trajectory"])
    path = tmp_path / "summary.json"
    save_summary(summary, path)
    assert json.loads(path.read_text()) == summary


def test_resume_uses_total_budget_and_persists_before_callback(tmp_path):
    pipeline, client = make_pipeline(tmp_path, [candidate([0.4,0.4]), candidate([1/3,0.5])])
    def check_saved(record):
        assert ResearchMemory(pipeline.memory.path).records[-1] == record
    pipeline.run(1, on_attempt=check_saved)
    restored = ResearchMemory(pipeline.memory.path)
    second = ResearchPipeline(pipeline.researcher, restored, pipeline.problem)
    summary = second.run(2, on_attempt=check_saved)
    assert summary["attempts"] == 2 and client.generate.call_count == 2
    assert second.run(2)["attempts"] == 2 and client.generate.call_count == 2
    assert restored.records[-1].parent_id == 1
    with pytest.raises(ValueError, match="grid_size"):
        ResearchPipeline(pipeline.researcher, restored, pipeline.problem, grid_size=100)


def test_final_error_objective(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [candidate([0.4,0.4]), candidate([0.5,1/3])],
                                p=problem("final_error"))
    summary = pipeline.run(2)
    assert summary["best_objective"] == pytest.approx(1/3)
    assert summary["best_final_error"] == summary["best_objective"]
    assert summary["best_attempt_id"] == 2


@pytest.mark.parametrize("budget", [0, -1, 1.5, True])
def test_invalid_budget(tmp_path, budget):
    pipeline, client = make_pipeline(tmp_path, [])
    with pytest.raises(ValueError, match="max_attempts"):
        pipeline.run(budget)
    client.generate.assert_not_called()


def test_problem_mismatch(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [])
    with pytest.raises(ValueError, match="same problem"):
        ResearchPipeline(pipeline.researcher, pipeline.memory, problem("final_error"))
