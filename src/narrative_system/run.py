"""CLI runner for the narrative system."""
from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy

from langgraph.graph import CompiledGraph

from narrative_system.config import get_settings
from narrative_system.memory.entity_memory import EntityMemory
from narrative_system.orchestration.workflow import build_workflow
from narrative_system.state import INITIAL_STATE, NarrativeState


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate long-form narratives with structured coherence.")
    parser.add_argument("--premise", required=True, help="Story premise or logline.")
    parser.add_argument("--target-length", type=int, default=20000, help="Target word count for the full narrative.")
    parser.add_argument("--chapter-target", type=int, default=3500, help="Approximate words per chapter.")
    parser.add_argument("--dry-run", action="store_true", help="Run planning/validation without making LLM calls.")
    return parser


def _estimate_chapters(total_words: int, chapter_words: int) -> int:
    return max(1, math.ceil(total_words / max(1, chapter_words)))


def run_workflow(app: CompiledGraph, state: NarrativeState, chapters: int, dry_run: bool) -> NarrativeState:
    current_state = deepcopy(state)
    for _ in range(chapters):
        if dry_run:
            break
        current_state = app.invoke(current_state)
    return current_state


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    settings = get_settings()
    state = deepcopy(INITIAL_STATE)
    state["premise"] = args.premise

    entity_memory = EntityMemory()
    workflow = build_workflow(entity_memory)
    app = workflow.compile()

    chapters = _estimate_chapters(args.target_length, args.chapter_target)
    final_state = run_workflow(app, state, chapters, args.dry_run)

    output = {
        "premise": args.premise,
        "chapters": final_state.get("chapters", []),
        "consistency_issues": final_state.get("consistency_issues", []),
        "metadata": final_state.get("metadata", {}),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
