from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate

from narrative_system.agents.base import AgentResponse, BaseAgent


class ExpanderAgent(BaseAgent):
    def __init__(self) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Expand outline beats into detailed scene plans referencing retrieved context."),
                (
                    "human",
                    "Outline: {outline}\nCurrent chapter: {chapter}\nRetrieved context: {context}\nKnown entities: {entities}\nReturn JSON with scenes[].",
                ),
            ]
        )
        super().__init__(prompt, temperature=0.35)

    def expand(self, *, outline: Dict, chapter: int, context: List[Dict[str, Any]], entities: Dict) -> AgentResponse:
        return self.invoke({"outline": outline, "chapter": chapter, "context": context, "entities": entities})
