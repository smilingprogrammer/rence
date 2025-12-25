"""LangGraph workflow wiring for the production system."""
from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Dict

from langgraph.graph import END, START, StateGraph

from narrative_system.agents.expander import ExpanderAgent
from narrative_system.agents.planner import PlannerAgent
from narrative_system.agents.reviewer import ReviewerAgent
from narrative_system.agents.validator import ValidatorAgent
from narrative_system.agents.writer import WriterAgent
from narrative_system.memory.entity_memory import EntityMemory
from narrative_system.state import NarrativeState


def _parse_json(payload: str) -> Dict[str, Any]:
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return {"raw": payload}


def build_workflow(entity_memory: EntityMemory) -> StateGraph:
    planner = PlannerAgent()
    expander = ExpanderAgent()
    writer = WriterAgent()
    validator = ValidatorAgent(entity_memory)
    reviewer = ReviewerAgent()

    def plan_node(state: NarrativeState) -> NarrativeState:
        chapter = state.get("current_chapter", 0)
        response = planner.plan(state.get("premise", ""), state.get("outline", {}), chapter)
        data = _parse_json(response.content)
        new_state = deepcopy(state)
        if "outline" in data:
            new_state["outline"] = data["outline"]
        new_state["active_plan"] = data.get("micro_plan", data)
        return new_state

    def expand_node(state: NarrativeState) -> NarrativeState:
        chapter = state.get("current_chapter", 0)
        query = f"chapter {chapter} {state.get('premise','')}"
        context_docs = entity_memory.relevant_context(query=query, limit=5)
        context = [doc.__dict__ for doc in context_docs]
        response = expander.expand(
            outline=state.get("active_plan", {}),
            chapter=chapter,
            context=context,
            entities=state.get("entities", {}),
        )
        data = _parse_json(response.content)
        new_state = deepcopy(state)
        new_state["active_plan"]["scenes"] = data.get("scenes", [])
        return new_state

    def write_node(state: NarrativeState) -> NarrativeState:
        chapter = state.get("current_chapter", 0)
        scenes = state.get("active_plan", {}).get("scenes", [])
        entities = state.get("entities", {})
        previous = None
        if state.get("chapters"):
            previous = state["chapters"][-1]["content"]
        response = writer.write(
            scenes=scenes,
            entities=entities,
            previous=previous,
            constraints=state.get("conflict_payload"),
        )
        new_state = deepcopy(state)
        message = {
            "role": "writer",
            "content": response.content,
            "chapter_index": chapter,
            "entropy": response.metadata.get("entropy"),
        }
        new_state.setdefault("chapters", []).append(message)
        entity_memory.ingest_chapter(
            chapter_index=chapter,
            outline=json.dumps(state.get("active_plan", {})),
            text=response.content,
        )
        return new_state

    def validate_node(state: NarrativeState) -> NarrativeState:
        chapter_text = state.get("chapters", [])[-1]["content"] if state.get("chapters") else ""
        result = validator.validate(chapter_text)
        new_state = deepcopy(state)
        issues = []
        for assessment in result["entailment"]:
            if assessment["verdict"].lower() == "refute":
                issues.append(
                    {
                        "issue_id": f"entailment-{len(new_state.get('consistency_issues', []))}",
                        "description": assessment["claim"],
                        "severity": "medium",
                        "status": "open",
                        "evidence": assessment["rationale"],
                    }
                )
        for temporal_issue in result["temporal"]:
            issues.append(
                {
                    "issue_id": f"temporal-{len(new_state.get('consistency_issues', []))}",
                    "description": temporal_issue["description"],
                    "severity": temporal_issue["severity"],
                    "status": "open",
                    "evidence": temporal_issue["details"],
                }
            )
        if issues:
            new_state.setdefault("consistency_issues", []).extend(issues)
            new_state["conflict_payload"] = {"issues": issues}
        else:
            new_state["conflict_payload"] = None
        return new_state

    def review_node(state: NarrativeState) -> NarrativeState:
        chapter = state.get("current_chapter", 0)
        text = state.get("chapters", [])[-1]["content"] if state.get("chapters") else ""
        open_issues = [issue for issue in state.get("consistency_issues", []) if issue["status"] == "open"]
        response = reviewer.review(text=text, issues=open_issues)
        data = _parse_json(response.content)
        revised_text = data.get("revision", text)
        summary = data.get("summary", "")
        new_state = deepcopy(state)
        new_state["chapters"][-1]["content"] = revised_text
        new_state["chapters"].append({"role": "reviewer", "content": summary, "chapter_index": chapter})
        for issue in new_state.get("consistency_issues", []):
            issue["status"] = "resolved"
        new_state["current_chapter"] = chapter + 1
        new_state["conflict_payload"] = None
        return new_state

    workflow = StateGraph(NarrativeState)
    workflow.add_node("plan", plan_node)
    workflow.add_node("expand", expand_node)
    workflow.add_node("write", write_node)
    workflow.add_node("validate", validate_node)
    workflow.add_node("review", review_node)

    workflow.add_edge(START, "plan")
    workflow.add_edge("plan", "expand")
    workflow.add_edge("expand", "write")
    workflow.add_edge("write", "validate")

    def should_regenerate(state: NarrativeState) -> str:
        issues = [issue for issue in state.get("consistency_issues", []) if issue["status"] == "open"]
        return "expand" if issues else "review"

    workflow.add_conditional_edges("validate", should_regenerate, {"expand": "expand", "review": "review"})
    workflow.add_edge("review", END)

    return workflow
