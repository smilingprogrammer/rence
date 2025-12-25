"""Prefect deployment wiring for scheduled generation."""
from __future__ import annotations

from prefect import flow, get_run_logger, task

from narrative_system.config import get_settings
from narrative_system.memory.entity_memory import EntityMemory
from narrative_system.orchestration.workflow import build_workflow
from narrative_system.state import INITIAL_STATE


@task
def run_story(premise: str, target_length: int) -> dict:
    logger = get_run_logger()
    entity_memory = EntityMemory()
    workflow = build_workflow(entity_memory).compile()
    state = dict(INITIAL_STATE)
    state["premise"] = premise
    final_state = workflow.invoke(state)
    logger.info("Generated story for premise '%s'", premise)
    return {"premise": premise, "chapters": final_state.get("chapters", [])}


@flow(name="narrative-system")
def narrative_flow(premise: str, target_length: int = 20000) -> dict:
    settings = get_settings()
    return run_story.submit(premise, target_length).result()


if __name__ == "__main__":
    narrative_flow(premise="Demo heist mystery")
