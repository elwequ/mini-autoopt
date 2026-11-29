"""One real Groq attempt, independent verification, then save and reload.

Run from the project root: python -m experiments.check_memory
"""
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.llm import LLMClient
from src.memory import ResearchMemory
from src.researcher import Researcher
from src.schemas import ResearchProblem


def main():
    problem = ResearchProblem(mu=1.0, L=10.0, N=5, objective="anytime_score")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    path = Path(__file__).resolve().parents[1] / "results" / "research" / run_id / "history.jsonl"
    memory = ResearchMemory(path, problem)
    researcher = Researcher(LLMClient())
    record = researcher.run_attempt(problem, memory.next_attempt_id)
    memory.append(record)
    print(record.model_dump_json(indent=2))

    # Read the journal from disk instead of trusting the in-memory object.
    restored = ResearchMemory(path, problem)
    best = restored.best_record()
    print(f"\nJournal: {path}")
    print(f"Restored attempts: {len(restored.records)}")
    print(f"Status: {record.status}")
    if best is None:
        print(f"No verified candidate: {record.error}")
        raise SystemExit(1)
    print(f"Grid objective: {best.result.objective_value:.12g}")
    print(f"Verified objective: {best.verification.objective_value:.12g}")
    print(f"Max relative difference: {best.verification.max_relative_difference:.3g}")
    print("\nFeedback for future research:")
    print(researcher.build_feedback(best.result, best.verification))


if __name__ == "__main__":
    main()
