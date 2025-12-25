"""MiniCheck-inspired lightweight factual validation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List
import json

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from narrative_system.config import get_settings
from narrative_system.memory.entity_memory import EntityMemory


@dataclass
class ClaimAssessment:
    claim: str
    verdict: str
    confidence: float
    rationale: str


class MiniCheck:
    def __init__(self, entity_memory: EntityMemory) -> None:
        settings = get_settings()
        self.entity_memory = entity_memory
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.0,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a factuality checker. Given story state snapshot and a claim, classify as support/refute/neutral with confidence (0-1).",
                ),
                ("human", "State: {state}\nClaim: {claim}\nRespond as JSON with verdict, confidence, rationale."),
            ]
        )

    def _split_claims(self, text: str) -> List[str]:
        sentences = [sentence.strip() for sentence in text.split(".") if sentence.strip()]
        return sentences[:20]

    def validate(self, text: str) -> List[ClaimAssessment]:
        snapshot = self.entity_memory.snapshot()
        claims = self._split_claims(text)
        results: List[ClaimAssessment] = []
        chain = self.prompt | self.llm
        for claim in claims:
            raw = chain.invoke({"state": snapshot, "claim": claim}).content
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = {"verdict": raw, "confidence": 0.5, "rationale": raw}
            results.append(
                ClaimAssessment(
                    claim=claim,
                    verdict=str(data.get("verdict", "unknown")),
                    confidence=float(data.get("confidence", 0.5)),
                    rationale=str(data.get("rationale", "")),
                )
            )
        return results
