from __future__ import annotations

from typing import Dict, List

from narrative_system.memory.entity_memory import EntityMemory
from narrative_system.validation.minicheck import MiniCheck
from narrative_system.validation.temporal import TemporalValidator


class ValidatorAgent:
    def __init__(self, entity_memory: EntityMemory) -> None:
        self.minicheck = MiniCheck(entity_memory)
        self.temporal = TemporalValidator(entity_memory)

    def validate(self, text: str) -> Dict[str, List[dict]]:
        entailment = [assessment.__dict__ for assessment in self.minicheck.validate(text)]
        temporal = [issue.__dict__ for issue in self.temporal.validate()]
        return {"entailment": entailment, "temporal": temporal}
