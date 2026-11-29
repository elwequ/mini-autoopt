"""Controls for the research benchmark, sharing the same proposal and scoring code.

Verification is performed for external scoring for both controls, but the
controls never receive verifier results or select parents by verified quality.
"""
from src.pipeline import ResearchPipeline


class IndependentResearchPipeline(ResearchPipeline):
    """Best of independent proposals; no experimental feedback to the model."""

    def _next_context(self):
        return None, None

    def summary(self, max_attempts, stop_reason):
        summary = super().summary(max_attempts, stop_reason)
        summary["strategy"] = "independent_llm"
        return summary


class LatestFeedbackPipeline(ResearchPipeline):
    """Minimal fixed-tool LLM loop: refine the latest grid-evaluated proposal.

    This is not a general-purpose code-executing agent. The model gets the
    same evaluator as the other strategies, without verifier feedback or
    incumbent-based selection. All candidates are externally verified.
    """

    def _next_context(self):
        records = self.memory.records
        if not records:
            return None, None
        last = records[-1]
        if last.result is not None:
            # Even a failed verifier does not suppress grid feedback here.
            feedback = self.researcher.build_feedback(last.result)
            # The journal only permits verified parent links. A missing link
            # is bookkeeping, not a decision to withhold grid feedback.
            return (last.attempt_id if last.status == "verified" else None,
                    feedback)
        return None, ("The previous proposal produced no numerical result. "
                      "Return one admissible candidate for evaluation.")

    def summary(self, max_attempts, stop_reason):
        summary = super().summary(max_attempts, stop_reason)
        summary["strategy"] = "latest_grid_feedback"
        return summary
