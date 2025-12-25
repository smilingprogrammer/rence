from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate

from narrative_system.agents.base import AgentResponse, BaseAgent
from narrative_system.sampling.entropy import EntropyController


class WriterAgent(BaseAgent):
    def __init__(self) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Write vivid prose while respecting entity state, temporal order, and genre tone. Maintain continuity with prior chapter." ,
                ),
                (
                    "human",
                    "Scenes: {scenes}\nActive entities: {entities}\nPrevious chapter: {previous}\nConstraints: {constraints}",
                ),
            ]
        )
        super().__init__(prompt, temperature=0.65)
        self.entropy = EntropyController(window=30)

    def write(
        self,
        *,
        scenes: List[Dict[str, Any]],
        entities: Dict,
        previous: Optional[str],
        constraints: Optional[Dict],
    ) -> AgentResponse:
        params = self.entropy.adjust_parameters()
        response = self.invoke({"scenes": scenes, "entities": entities, "previous": previous or "", "constraints": constraints or {}})
        metadata = {**response.metadata, **params}
        return AgentResponse(content=response.content, metadata=metadata)
