"""Ручной smoke test с настоящим Groq API. Запуск из корня проекта."""
import json

from src.evaluator import QuadraticFunctionEvaluator
from src.llm import LLMClient, LLMError
from src.researcher import HypothesisError, Researcher
from src.schemas import ResearchProblem


def main():
    problem = ResearchProblem(mu=1.0, L=10.0, N=5, objective="anytime_score")
    researcher = Researcher(LLMClient())
    try:
        hypothesis, metadata = researcher.generate_hypothesis(problem)
    except (LLMError, HypothesisError) as exc:
        print(f"Request failed: {exc}")
        print(json.dumps(exc.metadata, indent=2))
        if isinstance(exc, HypothesisError):
            print(exc.hypothesis.model_dump_json(indent=2))
        raise SystemExit(1) from None
    print(hypothesis.model_dump_json(indent=2))
    print(json.dumps(metadata, indent=2))
    evaluator = QuadraticFunctionEvaluator(
        steps=hypothesis.steps, mu=problem.mu, L=problem.L, N=problem.N
    )
    print("R_N (grid) =", evaluator.worst_case_error())
    print("J (grid) =", evaluator.anytime_score())


if __name__ == "__main__":
    main()
