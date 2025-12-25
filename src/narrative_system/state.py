"""Typed state definitions shared across the workflow."""
from __future__ import annotations

from typing import Annotated, List, Literal, Optional, TypedDict

from langgraph.graph import add_messages


class ConsistencyIssue(TypedDict, total=False):
    issue_id: str
    description: str
    severity: Literal["low", "medium", "high"]
    status: Literal["open", "resolved"]
    evidence: Optional[str]


class ChapterMessage(TypedDict, total=False):
    role: Literal["planner", "expander", "writer", "validator", "reviewer"]
    content: str
    chapter_index: int
    entropy: Optional[float]


class NarrativeState(TypedDict, total=False):
    premise: str
    outline: dict
    active_plan: dict
    chapters: Annotated[List[ChapterMessage], add_messages]
    entities: dict
    consistency_issues: List[ConsistencyIssue]
    current_chapter: int
    conflict_payload: Optional[dict]
    metadata: dict


INITIAL_STATE: NarrativeState = {
    "premise": "",
    "outline": {},
    "active_plan": {},
    "chapters": [],
    "entities": {},
    "consistency_issues": [],
    "current_chapter": 0,
    "metadata": {},
}
