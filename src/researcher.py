"""Генерация, численная оценка гипотез и обратная связь."""
import json
import math
from pathlib import Path

import numpy as np

from src.evaluator import QuadraticFunctionEvaluator
from src.llm import LLMClient, LLMError
from src.schemas import (AttemptRecord, ExperimentResult, Hypothesis, ResearchProblem,
                         VerificationResult)
from src.verifier import QuadraticFunctionVerifier
from src.validation import require_finite, validate_grid_size, validate_steps


class HypothesisError(ValueError):
    """LLM вернула структурно корректную, но недопустимую гипотезу."""

    def __init__(self, message, hypothesis, metadata):
        super().__init__(message)
        self.hypothesis = hypothesis
        self.metadata = metadata


class Researcher:
    def __init__(self, llm_client: LLMClient, prompt_path=None):
        self.llm_client = llm_client
        if prompt_path is None:
            prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "researcher.txt"
        self.system_prompt = Path(prompt_path).read_text(encoding="utf-8")

    def build_user_prompt(self, problem: ResearchProblem, feedback: str | None = None):
        """Формирует задачу и, опционально, результаты предыдущих экспериментов."""
        context = feedback.strip() if feedback else ""
        return (
            f"Research problem:\nmu = {problem.mu}\nL = {problem.L}\n"
            f"N = {problem.N}\nobjective = {problem.objective}\n"
            f"Allowed step interval: [{1 / problem.L:.17g}, {1 / problem.mu:.17g}]\n\n"
            + (f"Previous experimental feedback:\n{context}\n\n"
               if context else "No previous experiments are available.\n\n")
            + "Propose one hypothesis for this problem."
        )

    @staticmethod
    def _validate_hypothesis(problem: ResearchProblem, hypothesis: Hypothesis):
        """Общая проверка для генерации и оценки внешних гипотез."""
        steps = validate_steps(hypothesis.steps, problem.N)
        if not hypothesis.title.strip() or not hypothesis.reasoning.strip():
            raise ValueError("Title and reasoning must not be empty")
        lower, upper = 1 / problem.L, 1 / problem.mu
        if np.any(steps < lower) or np.any(steps > upper):
            raise ValueError(f"All steps must belong to [{lower}, {upper}]")
        return steps

    def generate_hypothesis(self, problem: ResearchProblem, feedback: str | None = None
                            ) -> tuple[Hypothesis, dict]:
        hypothesis, metadata = self.llm_client.generate(
            self.system_prompt, self.build_user_prompt(problem, feedback), Hypothesis
        )
        try:
            self._validate_hypothesis(problem, hypothesis)
        except ValueError as exc:
            # Сохраняем неудачную гипотезу и затраченные токены для будущей памяти.
            raise HypothesisError(str(exc), hypothesis, metadata) from exc
        return hypothesis, metadata

    def evaluate_hypothesis(self, problem: ResearchProblem, hypothesis: Hypothesis,
                            grid_size: int = 10_001) -> ExperimentResult:
        """Вычисляет все метрики за один проход по сетке, без вызова LLM."""
        steps = self._validate_hypothesis(problem, hypothesis)
        grid_size = validate_grid_size(grid_size)
        evaluator = QuadraticFunctionEvaluator(
            steps=steps, mu=problem.mu, L=problem.L, N=problem.N
        )
        prefix_errors = evaluator.prefix_errors(grid_size)
        optimal_errors = evaluator.optimal_errors()
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ratios = require_finite(prefix_errors / optimal_errors)
        worst_idx = int(np.argmax(ratios))
        final_error = float(prefix_errors[-1])
        anytime_score = float(ratios[worst_idx])
        objective_value = (final_error if problem.objective == "final_error"
                           else anytime_score)
        return ExperimentResult(
            problem=problem,
            hypothesis=hypothesis.model_copy(deep=True),
            grid_size=grid_size,
            prefix_errors=prefix_errors.tolist(),
            optimal_errors=optimal_errors.tolist(),
            error_ratios=ratios.tolist(),
            final_error=final_error,
            anytime_score=anytime_score,
            worst_iteration=worst_idx + 1,
            objective_value=objective_value,
        )

    def verify_hypothesis(self, result: ExperimentResult, *, rtol: float = 1e-4,
                          atol: float = 1e-10) -> VerificationResult:
        """Recalculate every prefix off-grid and check the reported metrics.

        Tolerances apply to R_k/R_k*, so tiny R_k are not hidden by an absolute
        tolerance on the unnormalised error. A coarse grid can legitimately fail.
        """
        if not (math.isfinite(rtol) and math.isfinite(atol) and rtol >= 0 and atol >= 0):
            raise ValueError("Verification tolerances must be finite and nonnegative")
        p = result.problem
        steps = self._validate_hypothesis(p, result.hypothesis)
        validate_grid_size(result.grid_size)
        verifier = QuadraticFunctionVerifier(steps=steps, mu=p.mu, L=p.L, N=p.N)
        errors = require_finite(verifier.verified_prefix_errors())
        optimal = QuadraticFunctionEvaluator(mu=p.mu, L=p.L, N=p.N).optimal_errors()
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ratios = require_finite(errors / optimal)
        if errors.shape != (p.N,) or np.any(errors < 0):
            raise ValueError("Verifier returned invalid prefix errors")
        idx = int(np.argmax(ratios))
        final, score = float(errors[-1]), float(ratios[idx])
        objective = final if p.objective == "final_error" else score

        grid = np.asarray(result.prefix_errors, dtype=float)
        grid_optimal = np.asarray(result.optimal_errors, dtype=float)
        reported_ratios = np.asarray(result.error_ratios, dtype=float)
        if any(a.shape != (p.N,) for a in (grid, grid_optimal, reported_ratios)):
            raise ValueError("Grid metric arrays must contain N values")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            grid_ratios = require_finite(grid / optimal)
            delta = require_finite(np.abs(grid_ratios - ratios) /
                                   np.maximum(np.abs(ratios), np.finfo(float).tiny))
        max_difference = float(np.max(delta))
        # Validate the original report as well as agreement of the two numerical methods.
        grid_idx = int(np.argmax(grid_ratios))
        grid_objective = grid[-1] if p.objective == "final_error" else grid_ratios[grid_idx]
        consistent = (
            np.all(grid >= 0)
            and np.allclose(grid_optimal / optimal, 1, rtol=1e-10, atol=0)
            and np.allclose(reported_ratios, grid_ratios, rtol=1e-10, atol=0)
            and math.isclose(result.final_error, float(grid[-1]), rel_tol=1e-10)
            and math.isclose(result.anytime_score, float(grid_ratios[grid_idx]), rel_tol=1e-10)
            and math.isclose(result.objective_value, float(grid_objective), rel_tol=1e-10)
            and result.worst_iteration == grid_idx + 1
        )
        if not consistent:
            reason = "Inconsistent grid metrics"
        elif np.any(ratios < 1 - rtol - atol):
            reason = "Verified error is below the theoretical lower bound"
        elif not np.allclose(grid_ratios, ratios, rtol=rtol, atol=atol):
            reason = "Grid and verifier disagree beyond tolerance"
        else:
            reason = "Grid and independent numerical verification agree"
        return VerificationResult(
            problem=p, steps=steps.tolist(),
            passed=reason == "Grid and independent numerical verification agree",
            reason=reason, prefix_errors=errors.tolist(), optimal_errors=optimal.tolist(),
            error_ratios=ratios.tolist(), final_error=final, anytime_score=score,
            worst_iteration=idx + 1, objective_value=objective,
            max_relative_difference=max_difference, rtol=rtol, atol=atol,
        )

    def run_attempt(self, problem: ResearchProblem, attempt_id: int, *,
                    parent_id: int | None = None, feedback: str | None = None,
                    grid_size: int = 10_001) -> AttemptRecord:
        """One complete attempt; no search loop, no file I/O.

        Expected failures are returned as records, not discarded. Unexpected
        programming errors are deliberately not swallowed.
        """
        grid_size = validate_grid_size(grid_size)
        fields = dict(attempt_id=attempt_id, parent_id=parent_id, problem=problem,
                      feedback=feedback, system_prompt=self.system_prompt,
                      user_prompt=self.build_user_prompt(problem, feedback))
        try:
            hypothesis, metadata = self.generate_hypothesis(problem, feedback)
        except LLMError as exc:
            return AttemptRecord(**fields, status="failed", error_stage="generation",
                                 error=str(exc), api_metadata=exc.metadata)
        except HypothesisError as exc:
            raw = exc.hypothesis.model_dump()
            # Keep malformed numerical values readable and JSON-compatible.
            raw["steps"] = [v if math.isfinite(v) else str(v) for v in raw["steps"]]
            return AttemptRecord(**fields, status="rejected", error_stage="validation",
                                 error=str(exc), raw_hypothesis=raw, api_metadata=exc.metadata)
        fields.update(hypothesis=hypothesis, api_metadata=metadata)
        try:
            result = self.evaluate_hypothesis(problem, hypothesis, grid_size)
        except (ValueError, ArithmeticError) as exc:
            return AttemptRecord(**fields, status="failed", error_stage="evaluation", error=str(exc))
        fields["result"] = result
        try:
            verification = self.verify_hypothesis(result)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            return AttemptRecord(**fields, status="failed", error_stage="verification", error=str(exc))
        if not verification.passed:
            return AttemptRecord(**fields, status="rejected", error_stage="verification",
                                 error=verification.reason, verification=verification)
        return AttemptRecord(**fields, status="verified", verification=verification)

    @staticmethod
    def build_feedback(result: ExperimentResult,
                       verification: VerificationResult | None = None) -> str:
        """Формирует контекст для следующего запроса; не вызывает API."""
        hypothesis = result.hypothesis
        if verification is not None:
            if not verification.passed:
                raise ValueError("Cannot use a rejected verification as verified feedback")
            if (verification.problem != result.problem
                    or verification.steps != hypothesis.steps):
                raise ValueError("Verification refers to a different candidate")
        metrics = verification if verification is not None else result
        source = ("independent numerical verification; not a formal proof"
                  if verification is not None else
                  f"grid estimates; {result.grid_size} points, not independently verified")
        # repr/json.dumps сохраняют точность float, в том числе малых ошибок.
        lines = [
            "Previous hypothesis:",
            f"Title: {hypothesis.title}",
            f"Reasoning: {hypothesis.reasoning}",
            f"Steps (execution order): {json.dumps(hypothesis.steps)}",
            "",
            f"Experimental results ({source}):",
            f"R_k: {json.dumps(metrics.prefix_errors)}",
            f"R_k*: {json.dumps(metrics.optimal_errors)}",
            f"Error ratios R_k/R_k*: {json.dumps(metrics.error_ratios)}",
            f"Final error R_N: {metrics.final_error!r}",
            f"Anytime score J: {metrics.anytime_score!r}",
            f"Worst iteration (largest ratio, 1-based): {metrics.worst_iteration}",
            f"Selected objective ({result.problem.objective}): {metrics.objective_value!r}",
            "",
        ]
        if result.problem.objective == "anytime_score":
            lines.append("Use the prefix ratios to identify and reduce the largest bottleneck. "
                         "A smaller final error alone does not imply a better anytime score.")
        else:
            lines.append("Focus on reducing R_N; intermediate ratios are diagnostic only. "
                         "Reordering the same steps does not change the final polynomial.")
        lines.append("Propose a new sequence aiming to improve the selected objective. "
                     "Explain what you changed and why; do not claim unmeasured improvement.")
        return "\n".join(lines)
