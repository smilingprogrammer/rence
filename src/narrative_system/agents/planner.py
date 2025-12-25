from __future__ import annotations

from typing import Dict

from langchain_core.prompts import ChatPromptTemplate

from narrative_system.agents.base import AgentResponse, BaseAgent


class PlannerAgent(BaseAgent):
    def __init__(self) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a narrative planner. Create adaptive outlines with beats, conflicts, and temporal notes.",
                ),
                (
                    "human",
                    "Premise: {premise}\nCurrent chapter: {chapter}\nPrevious outline: {outline}\nProvide JSON with outline and micro_plan.",
                ),
            ]
        )
        super().__init__(prompt, temperature=0.3)

    def plan(self, premise: str, outline: Dict, chapter: int) -> AgentResponse:
        return self.invoke({"premise": premise, "outline": outline, "chapter": chapter})
