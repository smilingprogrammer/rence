"""Agent abstractions for LangGraph nodes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from narrative_system.config import get_settings


def _default_llm(model: str = "gpt-4o-mini", temperature: float = 0.2) -> ChatOpenAI:
    settings = get_settings()
    return ChatOpenAI(model=model, temperature=temperature, api_key=settings.openai_api_key, base_url=settings.openai_base_url)


@dataclass
class AgentResponse:
    content: str
    metadata: Dict[str, Any]


class BaseAgent:
    def __init__(self, prompt: ChatPromptTemplate, *, model: str = "gpt-4o-mini", temperature: float = 0.2):
        self.prompt = prompt
        self.llm = _default_llm(model=model, temperature=temperature)

    def invoke(self, data: Mapping[str, Any]) -> AgentResponse:
        chain = self.prompt | self.llm
        message = chain.invoke(data)
        return AgentResponse(content=message.content, metadata=getattr(message, "response_metadata", {}))
