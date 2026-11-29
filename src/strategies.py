"""Deterministic exploration/exploitation policy over a journal of attempts.

A root is a new proposal, not necessarily a statistically independent sample.
All verified nodes remain eligible; rejected/failed nodes cannot be parents.
"""
from collections import Counter
from dataclasses import dataclass
from math import isclose
from typing import Literal, Sequence

from src.schemas import AttemptRecord


@dataclass(frozen=True)
class SearchDecision:
    mode: Literal["restart", "exploit", "explore"]
    parent: AttemptRecord | None = None


@dataclass(frozen=True)
class BranchingStrategy:
    """Two initial roots, periodic restarts, alternating branch expansions.

    On exploitation, expand the best verified candidate. On exploration,
    select a different promising candidate (among the top_k distinct schedules)
    with the fewest previous expansions. Every attempted expansion counts,
    even if generation or verification failed. Ties are deterministic.
    """
    initial_roots: int = 2
    restart_interval: int = 5
    top_k: int = 3

    def __post_init__(self):
        for name in ("initial_roots", "restart_interval", "top_k"):
            value = getattr(self, name)
            if type(value) is not int or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")

    @staticmethod
    def _quality(record: AttemptRecord):
        return record.verification.objective_value, record.attempt_id

    @staticmethod
    def _same_schedule(a: AttemptRecord, b: AttemptRecord) -> bool:
        # Avoid treating nearly identical rounded LLM outputs as new branches.
        # The comparison preserves execution order, important for anytime score.
        x, y = a.hypothesis.steps, b.hypothesis.steps
        return len(x) == len(y) and all(
            isclose(u, v, rel_tol=1e-4, abs_tol=0.0) for u, v in zip(x, y)
        )

    def select(self, records: Sequence[AttemptRecord]) -> SearchDecision:
        """Only use completed records; no LLM calls and no future information."""
        next_id = len(records) + 1
        ranked = sorted((r for r in records if r.status == "verified"),
                        key=self._quality)
        if (not ranked or next_id <= self.initial_roots
                or (next_id - self.initial_roots) % self.restart_interval == 0):
            return SearchDecision("restart")

        best = ranked[0]
        expansions = Counter(r.parent_id for r in records if r.parent_id is not None)
        if sum(expansions.values()) % 2 == 0:
            return SearchDecision("exploit", best)

        distinct = []
        for record in ranked:
            if not any(self._same_schedule(record, old) for old in distinct):
                distinct.append(record)
            if len(distinct) == self.top_k:
                break
        alternatives = distinct[1:]  # exploration must differ from the incumbent
        if not alternatives:
            return SearchDecision("restart")
        parent = min(alternatives, key=lambda r: (expansions[r.attempt_id], *self._quality(r)))
        return SearchDecision("explore", parent)
