"""Схемы данных исследовательского пайплайна."""
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from src.validation import validate_bounds, validate_horizon


class ResearchProblem(BaseModel):
    """Параметры фиксированной задачи оптимизации."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    mu: float
    L: float
    N: int
    objective: Literal["final_error", "anytime_score"]

    @model_validator(mode="after")
    def check_parameters(self):
        validate_bounds(self.mu, self.L)
        validate_horizon(self.N)
        return self


class Hypothesis(BaseModel):
    """Одна последовательность шагов и её исследовательская мотивация.

    Здесь проверяется структура ответа; допустимость шагов относительно
    конкретной задачи проверяется в Researcher.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    title: str
    reasoning: str
    steps: list[float]


class ExperimentResult(BaseModel):
    """Результат одной оценки на сетке, ещё не проверенный verifier.

    problem и grid_size фиксируют постановку и точность дискретизации;
    worst_iteration нумеруется с 1, даже для objective='final_error'.
    """

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    problem: ResearchProblem
    hypothesis: Hypothesis
    grid_size: int
    prefix_errors: list[float]
    optimal_errors: list[float]
    error_ratios: list[float]
    final_error: float
    anytime_score: float
    worst_iteration: int
    objective_value: float


class VerificationResult(BaseModel):
    """Independent numerical check; agreement is not a formal proof."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    problem: ResearchProblem
    steps: list[float]
    passed: bool
    reason: str
    prefix_errors: list[float]
    optimal_errors: list[float]
    error_ratios: list[float]
    final_error: float
    anytime_score: float
    worst_iteration: int
    objective_value: float
    max_relative_difference: float
    rtol: float
    atol: float  # absolute tolerance on dimensionless ratios, not on R_k


class AttemptRecord(BaseModel):
    """One research attempt (one logical generation, possibly several API calls)."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    attempt_id: int = Field(gt=0)
    parent_id: int | None = Field(default=None, gt=0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    problem: ResearchProblem
    status: Literal["verified", "rejected", "failed"]
    hypothesis: Hypothesis | None = None
    # Invalid hypotheses may contain NaN/Inf; store those values as strings.
    raw_hypothesis: dict[str, JsonValue] | None = None
    result: ExperimentResult | None = None
    verification: VerificationResult | None = None
    api_metadata: dict[str, JsonValue] = Field(default_factory=dict)
    system_prompt: str = ""
    user_prompt: str = ""
    feedback: str | None = None
    error_stage: Literal["generation", "validation", "evaluation", "verification"] | None = None
    error: str | None = None

    @model_validator(mode="after")
    def check_consistency(self):
        if self.parent_id is not None and self.parent_id >= self.attempt_id:
            raise ValueError("parent_id must precede attempt_id")
        if self.result is not None:
            if self.result.problem != self.problem or self.result.hypothesis != self.hypothesis:
                raise ValueError("Result must match the attempt's problem and hypothesis")
        if self.verification is not None:
            if self.result is None:
                raise ValueError("Verification requires an experiment result")
            if (self.verification.problem != self.problem
                    or self.verification.steps != self.result.hypothesis.steps):
                raise ValueError("Verification must refer to the same candidate")
        if self.status == "verified":
            if (self.result is None or self.verification is None
                    or not self.verification.passed or self.error is not None
                    or self.error_stage is not None):
                raise ValueError("A verified attempt needs a passed verification and no error")
        else:
            if not self.error or self.error_stage is None:
                raise ValueError("Rejected/failed attempts require an error and stage")
            if self.verification is not None and self.verification.passed:
                raise ValueError("A non-verified attempt cannot have a passed verification")
        return self
