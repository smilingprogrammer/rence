"""High-level entity memory bridging vector + graph stores."""
from __future__ import annotations

from typing import Dict, List, Optional

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from narrative_system.config import get_settings
from narrative_system.memory.graph_store import Entity, Event, GraphMemory
from narrative_system.memory.vector_store import VectorDocument, VectorMemory


class EntityExtractor:
    """LLM-powered entity/event extraction helper."""

    def __init__(self) -> None:
        settings = get_settings()
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0, api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Extract entities, locations, items, and events with timestamps from the passage."),
                (
                    "human",
                    "Return JSON with fields entities[], events[] given chapter index {index} and outline {outline}. Passage: {text}",
                ),
            ]
        )
        self.parser = JsonOutputParser()

    async def aextract(self, *, text: str, index: int, outline: str) -> Dict:
        chain = self.prompt | self.llm | self.parser
        return await chain.ainvoke({"text": text, "index": index, "outline": outline})

    def extract(self, *, text: str, index: int, outline: str) -> Dict:
        chain = self.prompt | self.llm | self.parser
        return chain.invoke({"text": text, "index": index, "outline": outline})


class EntityMemory:
    def __init__(self, vector_memory: Optional[VectorMemory] = None, graph_memory: Optional[GraphMemory] = None) -> None:
        self.vector_memory = vector_memory or VectorMemory()
        self.graph_memory = graph_memory or GraphMemory()
        self.extractor = EntityExtractor()

    def ingest_chapter(self, *, chapter_index: int, outline: str, text: str) -> None:
        result = self.extractor.extract(text=text, index=chapter_index, outline=outline)
        entities = [
            Entity(entity_id=item["id"], entity_type=item.get("type", "Entity"), properties=item)
            for item in result.get("entities", [])
        ]
        events = [
            Event(event_id=item["id"], timestamp=item.get("timestamp", "1970-01-01T00:00:00Z"), properties=item)
            for item in result.get("events", [])
        ]
        if entities:
            self.graph_memory.upsert_entities(entities)
        if events:
            self.graph_memory.upsert_events(events)
        self.vector_memory.upsert(
            [
                VectorDocument(
                    doc_id=f"chapter-{chapter_index}-summary",
                    text=text,
                    metadata={"chapter": chapter_index, "outline": outline, "type": "chapter"},
                )
            ]
        )

    def relevant_context(self, *, query: str, limit: int = 5) -> List[VectorDocument]:
        return self.vector_memory.search(query=query, k=limit)

    def conflict_report(self) -> List[dict]:
        return self.graph_memory.check_temporal_conflicts()

    def snapshot(self) -> List[dict]:
        return self.graph_memory.latest_state_snapshot()
