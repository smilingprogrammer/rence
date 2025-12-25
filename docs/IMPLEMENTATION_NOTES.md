# Implementation Notes

## Memory Stack
- **Graph store (Neo4j)** keeps canonical truth. `GraphMemory` enforces schema: `Character`, `Location`, `Event`, `Fact` nodes with temporal properties and typed relationships. Temporal queries detect impossible transitions before generation.
- **Vector store (Chroma/Qdrant)** holds embeddings for scene summaries, lore, style guides. `HybridRetriever` seeds with semantic matches, expands via graph neighbors (GraphRAG pattern in paper).
- **EntityMemory** merges both stores plus Redis cache for hot entries.

## Workflow (LangGraph)
1. `planner_node`: builds coarse outline + adaptive micro-plan for active chapter.
2. `expander_node`: drafts beats using retrieved context + entity state.
3. `writer_node`: produces prose via GPT-4 (batch capable) and updates memory writes.
4. `validator_node`: runs symbolic + LLM MiniCheck, triggers constrained regen when needed.
5. `review_node`: final polish, style enforcement, entropy trending.

Conditional edges route failures back to expansion with constraint payloads.

## Sampling + Entropy Controls
- `EntropyController` keeps moving avg of token entropy; calls `schedule_parameters()` to adjust temperature/top_p/repetition penalty.
- REAL/Mirostat-inspired heuristics implemented with pluggable calculators.

## Deployment Steps
- Prefect deployments defined in `infrastructure/prefect_flow.py` and `prefect-deployment.yaml`.
- Docker Compose spins up dev Neo4j/Qdrant/Redis/Chroma.
- Production uses managed services; config toggles via env vars.

## TODO Backlog
- [ ] Implement LMQL constraint templates for action/location validity.
- [ ] Integrate DOMINO once released (placeholder interface ready).
- [ ] Add genre-specific evaluation metrics (OpenMEVA-style) for automated QA.
- [ ] Expand tests to cover Prefect flow orchestration.
