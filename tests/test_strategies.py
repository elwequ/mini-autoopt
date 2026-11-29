"""Branch selection and complete runs with a mock LLM and real mathematics."""
import json
from unittest.mock import Mock

import pytest

from src.llm import LLMError
from src.memory import ResearchMemory
from src.pipeline import BranchingResearchPipeline, ResearchPipeline, save_summary
from src.researcher import Researcher
from src.schemas import Hypothesis, ResearchProblem
from src.strategies import BranchingStrategy


def candidate(steps):
    return (Hypothesis(title="Candidate", reasoning="Test motivation", steps=steps),
            {"total_tokens": 100, "prompt_tokens": 50, "completion_tokens": 50,
             "api_attempts": 1})


def make_pipeline(tmp_path, responses, *, strategy=None, objective="anytime_score"):
    problem = ResearchProblem(mu=1.0, L=4.0, N=2, objective=objective)
    client = Mock()
    client.generate.side_effect = responses
    researcher = Researcher(client)
    memory = ResearchMemory(tmp_path / "history.jsonl", problem)
    return BranchingResearchPipeline(researcher, memory, problem, strategy=strategy), client


def test_two_roots_exploit_explore_exploit(tmp_path):
    pipeline, client = make_pipeline(tmp_path, [candidate([0.4, 0.4]), candidate([1/3, 0.5]),
        candidate([1., 1.]), candidate([0.5, 1/3]), candidate([0.4, 0.4])])
    summary = pipeline.run(5)
    a,b,c,d,e = pipeline.memory.records
    assert [r.parent_id for r in (a,b,c,d,e)] == [None,None,2,1,2]
    assert a.feedback is None
    assert "fresh research branch" in b.feedback
    assert "Search mode: exploit" in c.feedback
    assert "Search mode: explore" in d.feedback and "Selected parent (attempt 1)" in d.feedback
    assert "Global best (comparison target)" in d.feedback
    assert "Previous expansion of this parent: Attempt 3" in e.feedback
    assert summary["root_attempt_ids"] == [1,2]
    assert summary["parent_expansions"] == {"1":1,"2":2}
    assert summary["search_mode_counts"] == {"restart":2,"exploit":2,"explore":1}
    assert summary["best_attempt_id"] == 2
    assert summary["attempts"] == client.generate.call_count == 5
    assert summary["total_tokens"] == 500
    assert summary["strategy"] == "branching_explore_exploit"
    assert all(r.status == "verified" for r in pipeline.memory.records)
    save_summary(summary, tmp_path / "summary.json")
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


def test_same_first_request_as_sequential(tmp_path):
    pipeline, client = make_pipeline(tmp_path, [candidate([0.4,0.4])])
    pipeline.run(1)
    baseline_client = Mock()
    baseline_client.generate.return_value = candidate([0.4,0.4])
    baseline = ResearchPipeline(Researcher(baseline_client),
        ResearchMemory(tmp_path / "baseline.jsonl", pipeline.problem), pipeline.problem)
    baseline.run(1)
    assert client.generate.call_args == baseline_client.generate.call_args


def test_periodic_restart(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [candidate([0.4,0.4]), candidate([1/3,0.5]),
        candidate([0.5,1/3]), candidate([0.45,0.45])],
        strategy=BranchingStrategy(restart_interval=2))
    summary = pipeline.run(4)
    assert summary["root_attempt_ids"] == [1,2,4]
    assert pipeline.memory.records[-1].feedback.startswith("Search mode: restart")


def test_duplicate_roots_force_fresh_direction(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [candidate([0.4,0.4]), candidate([0.400001,0.4]),
        candidate([0.4,0.4]), candidate([1/3,0.5])])
    pipeline.run(4)
    assert [r.parent_id for r in pipeline.memory.records] == [None,None,1,None]
    assert "fresh research branch" in pipeline.memory.records[-1].feedback


def test_no_verified_parents_then_recovery(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [LLMError("generation error", {"api_attempts":2}),
        candidate([0.4]), candidate([0.4,0.4]), candidate([1/3,0.5])])
    summary = pipeline.run(4)
    assert [r.status for r in pipeline.memory.records] == ["failed","rejected","verified","verified"]
    assert [r.parent_id for r in pipeline.memory.records] == [None,None,None,3]
    assert summary["api_attempts"] == 5
    assert summary["total_tokens"] is None


def test_failed_expansion_counts_for_policy(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [candidate([0.4,0.4]), candidate([1/3,0.5]),
        LLMError("output failure", {"api_attempts":1}), candidate([0.5,1/3])])
    summary = pipeline.run(4)
    assert [r.parent_id for r in pipeline.memory.records] == [None,None,2,1]
    assert summary["parent_expansions"] == {"1":1,"2":1}


def test_terminal_error_stops_and_persists(tmp_path):
    pipeline, client = make_pipeline(tmp_path, [candidate([0.4,0.4]),
        LLMError("rate limit", {"status_code":429,"api_attempts":1})])
    summary = pipeline.run(5)
    assert summary["stop_reason"] == "api_http_429"
    assert client.generate.call_count == 2
    assert ResearchMemory(pipeline.memory.path).records[-1].status == "failed"
    assert summary["best_attempt_id"] == 1


def test_resume_same_policy(tmp_path):
    pipeline, client = make_pipeline(tmp_path, [candidate([0.4,0.4]), candidate([1/3,0.5]),
        candidate([1.,1.]), candidate([0.5,1/3])])
    pipeline.run(3)
    restored = ResearchMemory(pipeline.memory.path)
    second = BranchingResearchPipeline(pipeline.researcher, restored, pipeline.problem)
    summary = second.run(4)
    assert restored.records[-1].parent_id == 1
    assert summary["attempts"] == client.generate.call_count == 4
    assert second.run(4)["attempts"] == 4


def test_reject_sequential_journal(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [candidate([0.4,0.4]), candidate([1/3,0.5])])
    baseline = ResearchPipeline(pipeline.researcher, pipeline.memory, pipeline.problem)
    baseline.run(2)
    with pytest.raises(ValueError, match="branching journal"):
        BranchingResearchPipeline(pipeline.researcher, pipeline.memory, pipeline.problem)


def test_final_error(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [candidate([0.4,0.4]), candidate([0.5,1/3]),
        candidate([1.,1.])], objective="final_error")
    summary = pipeline.run(3)
    assert pipeline.memory.records[-1].parent_id == 2
    assert summary["best_objective"] == pytest.approx(1/3)


@pytest.mark.parametrize("params", [{"initial_roots":1},{"restart_interval":0},
    {"top_k":1},{"top_k":True},{"initial_roots":2.5}])
def test_invalid_strategy_parameters(params):
    with pytest.raises(ValueError):
        BranchingStrategy(**params)


def test_explore_respects_top_k_and_prefers_less_expanded(tmp_path):
    pipeline, _ = make_pipeline(tmp_path, [candidate([1/3,0.5]),
        candidate([0.4,0.4]), candidate([0.5,1/3]), candidate([1.,1.])])
    # Construct a controlled tree using actual verified records, not fake scores.
    for i, parent in enumerate([None, None, None, 2], 1):
        record = pipeline.researcher.run_attempt(pipeline.problem, i, parent_id=parent)
        pipeline.memory.append(record)
    records = pipeline.memory.records
    ranked = sorted(records, key=lambda r: r.verification.objective_value)
    assert [r.attempt_id for r in ranked] == [1, 2, 3, 4]
    narrow = BranchingStrategy(top_k=2).select(records)
    wide = BranchingStrategy(top_k=3).select(records)
    assert narrow.mode == wide.mode == "explore"
    assert narrow.parent.attempt_id == 2  # only top alternative eligible
    assert wide.parent.attempt_id == 3  # still unexpanded
