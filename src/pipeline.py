"""Sequential, best-so-far research loop (stage 4). No API-specific logic here."""
from collections import Counter
from pathlib import Path
import json
from typing import Callable

from src.memory import ResearchMemory
from src.researcher import Researcher
from src.schemas import AttemptRecord, ResearchProblem
from src.strategies import BranchingStrategy
from src.validation import validate_grid_size


def _sum_usage(records, field):
    """Unknown usage is not zero; retain a lower bound separately."""
    values = [r.api_metadata.get(field) for r in records]
    known = sum(
        value if value is not None else r.api_metadata.get(f"known_{field}", 0) or 0
        for r, value in zip(records, values)
    )
    missing = sum(value is None for value in values)
    return (known if not missing else None), known, missing


class ResearchPipeline:
    """One proposal at a time; always refine the best verified candidate.

    max_attempts counts logical research attempts, including failed/rejected
    ones, over the whole journal. LLMClient has its own bounded HTTP retry budget per attempt. No parallelism, autonomous strategy selection or code execution.
    """

    def __init__(self, researcher: Researcher, memory: ResearchMemory,
                 problem: ResearchProblem, *, grid_size: int = 10_001):
        if memory.problem is not None and memory.problem != problem:
            raise ValueError("Journal and pipeline must use the same problem")
        self.researcher = researcher
        self.memory = memory
        self.problem = problem
        self.grid_size = validate_grid_size(grid_size)
        if any(r.result is not None and r.result.grid_size != self.grid_size
               for r in memory.records):
            raise ValueError("Cannot change grid_size in an existing run")

    def _next_context(self):
        """Keep the best candidate plus one recent unsuccessful attempt.

        Bounded context avoids sending the entire growing journal to Groq.
        An unsuccessful attempt can mean worse quality, rejection or failure.
        Only a verified candidate can be a parent.
        """
        best = self.memory.best_record()
        records = self.memory.records
        last = records[-1] if records else None
        parts = []
        if best is not None:
            parts.append(f"Best verified candidate so far (attempt {best.attempt_id}).")
            parts.append(self.researcher.build_feedback(best.result, best.verification))
        if last is not None and (best is None or last.attempt_id != best.attempt_id):
            if last.status == "verified":
                parts.append(
                    f"Most recent alternative (attempt {last.attempt_id}) was not better. "
                    f"Steps: {json.dumps(last.hypothesis.steps)}; "
                    f"verified objective: {last.verification.objective_value!r}. "
                    "Do not simply repeat this candidate."
                )
            elif last.error_stage != "generation":
                # Avoid feeding provider errors or internal diagnostics to the model.
                parts.append(f"Most recent attempt was {last.status} during "
                             f"{last.error_stage}. Recheck the mathematical constraints.")
                if last.raw_hypothesis is not None:
                    parts.append(f"Rejected steps: {json.dumps(last.raw_hypothesis.get('steps'))}")
                elif last.hypothesis is not None:
                    parts.append(f"Unsuccessful steps: {json.dumps(last.hypothesis.steps)}")
            else:
                parts.append("The previous generation failed; no experimental result is available for it.")
        if parts:
            parts.append("Return one new candidate. The best verified objective must be the reference for improvement, if available.")
        return (best.attempt_id if best is not None else None,
                "\n\n".join(parts) if parts else None)

    def run(self, max_attempts: int = 5, *,
            on_attempt: Callable[[AttemptRecord], None] | None = None) -> dict:
        """Run to a total logical-attempt budget; persist before reporting.

        Stop early on authentication/access/rate-limit failures. The failed
        request remains in the journal. Unexpected code errors propagate.
        """
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        stop_reason = "attempt_budget_reached"
        while self.memory.next_attempt_id <= max_attempts:
            parent_id, feedback = self._next_context()
            record = self.researcher.run_attempt(
                self.problem, self.memory.next_attempt_id,
                parent_id=parent_id, feedback=feedback, grid_size=self.grid_size,
            )
            self.memory.append(record)
            if on_attempt is not None:
                on_attempt(record)
            if record.status == "failed" and record.error_stage == "generation":
                status = record.api_metadata.get("status_code")
                if status in (401, 403, 404, 429):
                    stop_reason = f"api_http_{status}"
                    break
        return self.summary(max_attempts, stop_reason)

    def summary(self, max_attempts: int, stop_reason: str) -> dict:
        """Derive statistics exclusively from the persisted research records."""
        records = self.memory.records
        best = self.memory.best_record()
        counts = Counter(r.status for r in records)
        curve = []
        incumbent = None
        for record in records:
            value = (record.verification.objective_value
                     if record.status == "verified" else None)
            if value is not None:
                incumbent = value if incumbent is None else min(incumbent, value)
            curve.append({"attempt_id": record.attempt_id, "parent_id": record.parent_id,
                          "status": record.status, "objective_value": value,
                          "best_so_far": incumbent})
        summary = {
            "strategy": "sequential_best_so_far",
            "problem": self.problem.model_dump(mode="json"),
            "grid_size": self.grid_size,
            "max_attempts": max_attempts,
            "stop_reason": stop_reason,
            "attempts": len(records),
            "status_counts": {s: counts[s] for s in ("verified", "rejected", "failed")},
            "best_attempt_id": best.attempt_id if best else None,
            "best_objective": best.verification.objective_value if best else None,
            "best_steps": best.hypothesis.steps if best else None,
            "best_final_error": best.verification.final_error if best else None,
            "best_anytime_score": best.verification.anytime_score if best else None,
            "trajectory": curve,
            "rate_limit_wait_seconds": sum(r.api_metadata.get("rate_limit_wait_seconds", 0.0) or 0.0 for r in records),
            "api_runtime_seconds": sum(r.api_metadata.get("runtime", 0.0) or 0.0 for r in records),
        }
        for field in ("api_attempts", "prompt_tokens", "completion_tokens", "total_tokens"):
            total, known, missing = _sum_usage(records, field)
            summary[field] = total
            summary[f"known_{field}"] = known
            summary[f"records_with_unknown_{field}"] = missing
        return summary


def save_summary(summary: dict, path: str | Path) -> None:
    """Atomic replacement of a derived summary; the JSONL remains authoritative."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class BranchingResearchPipeline(ResearchPipeline):
    """Reuse the stage-4 loop; change only context/parent selection and summary."""

    def __init__(self, researcher: Researcher, memory: ResearchMemory,
                 problem: ResearchProblem, *, grid_size: int = 10_001,
                 strategy: BranchingStrategy | None = None):
        super().__init__(researcher, memory, problem, grid_size=grid_size)
        self.strategy = BranchingStrategy() if strategy is None else strategy
        # A journal is one run of one policy. Prevent accidental mixing on resume.
        for i, record in enumerate(memory.records):
            if i == 0 and record.parent_id is None and record.feedback is None:
                continue  # identical first request in both search modes
            if not (record.feedback or "").startswith("Search mode: "):
                raise ValueError("Branching pipeline requires a branching journal or a new journal")

    @staticmethod
    def _describe(record: AttemptRecord) -> str:
        return (f"Attempt {record.attempt_id}: steps={json.dumps(record.hypothesis.steps)}; "
                f"verified objective={record.verification.objective_value!r}.")

    def _next_context(self):
        records = self.memory.records
        if not records:
            return None, None  # identical initial request to the sequential baseline
        decision = self.strategy.select(records)
        parent = decision.parent
        best = self.memory.best_record()
        parts = [f"Search mode: {decision.mode}"]
        if parent is None:
            parts.append("Start a fresh research branch. Propose a genuinely different "
                         "step-size schedule, not a minor rounding change of a known one.")
            if best is not None:
                parts.append("Best verified candidate so far (reference, not a parent): "
                             + self._describe(best))
            # At most one extra root: bounded context, and do not repeat it.
            previous = next((r for r in reversed(records) if r.status == "verified"
                             and r.parent_id is None and (best is None or r.attempt_id != best.attempt_id)), None)
            if previous is not None:
                parts.append("Previous root: " + self._describe(previous))
            last = records[-1]
            if last.status != "verified":
                parts.append(f"Most recent attempt was {last.status} during "
                             f"{last.error_stage}. Recheck the mathematical constraints.")
        else:
            parts.append(f"Selected parent (attempt {parent.attempt_id}).")
            if decision.mode == "explore":
                parts.append("Explore a promising alternative direction rather than "
                             "copying the current global best.")
            parts.append(self.researcher.build_feedback(parent.result, parent.verification))
            if best is not None and best.attempt_id != parent.attempt_id:
                parts.append("Global best (comparison target): " + self._describe(best))
            last_child = next((r for r in reversed(records) if r.parent_id == parent.attempt_id), None)
            if last_child is not None:
                if last_child.status == "verified":
                    parts.append("Previous expansion of this parent: " + self._describe(last_child))
                else:
                    parts.append(f"Previous expansion of this parent was {last_child.status} "
                                 f"during {last_child.error_stage}. Recheck the constraints.")
        parts.append("Return one new candidate. Do not repeat the listed schedules. "
                     "Only the selected objective determines improvement.")
        return (parent.attempt_id if parent is not None else None, "\n\n".join(parts))

    def summary(self, max_attempts: int, stop_reason: str) -> dict:
        summary = super().summary(max_attempts, stop_reason)
        records = self.memory.records
        roots = [r.attempt_id for r in records if r.parent_id is None]
        counts = Counter(r.parent_id for r in records if r.parent_id is not None)
        modes = Counter("restart" if r.parent_id is None else
                        (r.feedback or "").split("\n", 1)[0].removeprefix("Search mode: ")
                        for r in records)
        summary.update(
            strategy="branching_explore_exploit",
            strategy_parameters={"initial_roots": self.strategy.initial_roots,
                                 "restart_interval": self.strategy.restart_interval,
                                 "top_k": self.strategy.top_k},
            root_attempt_ids=roots,
            parent_expansions={str(k): v for k, v in sorted(counts.items())},
            search_mode_counts={mode: modes[mode] for mode in ("restart", "exploit", "explore")},
        )
        return summary
