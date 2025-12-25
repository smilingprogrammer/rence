from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from narrative_system.agents.base import AgentResponse, BaseAgent


class ReviewerAgent(BaseAgent):
    def __init__(self) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a narrative reviewer. Polish prose, enforce style, and summarize changes."),
                ("human", "Chapter text: {text}\nKnown issues: {issues}\nProvide JSON with revision and summary."),
            ]
        )
        super().__init__(prompt, temperature=0.4)

    def review(self, text: str, issues: list[dict]) -> AgentResponse:
        return self.invoke({"text": text, "issues": issues})
