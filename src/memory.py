"""Append-only JSONL journal for one problem and one research run.

One writer per file. A new ResearchMemory(path) reloads existing records.
Malformed records are reported, never silently skipped.
"""
import json
import os
from pathlib import Path

from src.schemas import AttemptRecord, ResearchProblem


class ResearchMemory:
    def __init__(self, path: str | Path, problem: ResearchProblem | None = None):
        self.path = Path(path)
        self.problem = problem
        self._records: list[AttemptRecord] = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    try:
                        record = AttemptRecord.model_validate_json(line)
                        self._check_record(record)
                    except ValueError as exc:
                        raise ValueError(f"Invalid journal {self.path}, line {line_number}: {exc}") from exc
                    self._records.append(record)
                    self.problem = record.problem

    @property
    def next_attempt_id(self) -> int:
        return len(self._records) + 1

    @property
    def records(self) -> list[AttemptRecord]:
        """Snapshots; modifying a returned record cannot change the journal."""
        return [record.model_copy(deep=True) for record in self._records]

    def _check_record(self, record: AttemptRecord):
        if record.attempt_id != self.next_attempt_id:
            raise ValueError(f"Expected attempt_id={self.next_attempt_id}")
        if self.problem is not None and record.problem != self.problem:
            raise ValueError("All attempts in a journal must use the same problem")
        if record.parent_id is not None:
            if record.parent_id >= self.next_attempt_id:
                raise ValueError("Parent attempt does not exist")
            if self._records[record.parent_id - 1].status != "verified":
                raise ValueError("Parent must be a verified attempt")

    def append(self, record: AttemptRecord) -> None:
        """Write a complete record before updating in-memory state."""
        # JSON round trip validates even a model modified after construction.
        line = json.dumps(record.model_dump(mode="json"), ensure_ascii=False,
                          allow_nan=False, separators=(",", ":"))
        snapshot = AttemptRecord.model_validate_json(line)
        self._check_record(snapshot)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")
            file.flush()
            os.fsync(file.fileno())
        self._records.append(snapshot)
        self.problem = snapshot.problem

    def best_record(self) -> AttemptRecord | None:
        """Return the best independently checked candidate, not the latest one."""
        verified = [r for r in self._records if r.status == "verified"]
        if not verified:
            return None
        best = min(verified, key=lambda r: r.verification.objective_value)
        return best.model_copy(deep=True)
