"""Ручной smoke test обратной связи: ровно две попытки генерации.

Запуск: python -m experiments.check_feedback
"""
import json

from src.llm import LLMClient, LLMError
from src.researcher import HypothesisError, Researcher
from src.schemas import ResearchProblem


def print_result(result, metadata):
    print(result.model_dump_json(indent=2))
    print("API metadata:")
    print(json.dumps(metadata, indent=2))


def main():
    problem = ResearchProblem(mu=1.0, L=10.0, N=5, objective="anytime_score")
    researcher = Researcher(LLMClient())
    try:
        first, first_meta = researcher.generate_hypothesis(problem)
        first_result = researcher.evaluate_hypothesis(problem, first)
        print("=== First hypothesis ===")
        print_result(first_result, first_meta)

        feedback = researcher.build_feedback(first_result)
        print("\n=== Feedback sent to the model ===")
        print(feedback)

        second, second_meta = researcher.generate_hypothesis(problem, feedback=feedback)
        second_result = researcher.evaluate_hypothesis(problem, second)
        print("\n=== Second hypothesis ===")
        print_result(second_result, second_meta)
    except (LLMError, HypothesisError) as exc:
        print(f"Request failed: {exc}")
        print(json.dumps(exc.metadata, indent=2))
        if isinstance(exc, HypothesisError):
            print(exc.hypothesis.model_dump_json(indent=2))
        raise SystemExit(1) from None
    except ValueError as exc:
        print(f"Evaluation failed: {exc}")
        raise SystemExit(1) from None

    before, after = first_result.objective_value, second_result.objective_value
    print(f"\nObjective ({problem.objective}, lower is better): {before:.12g} -> {after:.12g}")
    print("Improved" if after < before else "Not improved (a valid experimental outcome)")
    # Это проверка двух запросов, а не сравнение исследовательских стратегий.


if __name__ == "__main__":
    main()
