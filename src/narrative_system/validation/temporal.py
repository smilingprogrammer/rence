"""Temporal + symbolic validation leveraging GraphMemory."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from narrative_system.memory.entity_memory import EntityMemory


@dataclass
class TemporalIssue:
    description: str
    severity: str
    details: dict


class TemporalValidator:
    def __init__(self, entity_memory: EntityMemory) -> None:
        self.entity_memory = entity_memory

    def validate(self) -> List[TemporalIssue]:
        conflicts = self.entity_memory.conflict_report()
        return [
            TemporalIssue(description=conflict["reason"], severity="high", details=conflict)
            for conflict in conflicts
        ]
