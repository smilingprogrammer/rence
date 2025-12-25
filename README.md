# Narrative System

Production-grade long-form narrative generation stack derived from `paper.md`. It combines LangGraph-based multi-agent workflows, hierarchical memory, hybrid retrieval (vector + temporal knowledge graph), automated conflict detection, and entropy-aware decoding so stories stay coherent over 100k+ tokens.

## Architecture At A Glance
- **Coordinator workflow (LangGraph):** planner -> expander -> writer -> validator -> reviewer nodes with typed `NarrativeState`.
- **State separation:** canonical truth in Neo4j (temporal knowledge graph) plus semantic context in Chroma/Qdrant; Redis caches hot facts.
- **Multi-tier memory:** always-on bible, conditional lorebook triggers, retrieval-augmented chapter context, archival summaries.
- **Validation + constraints:** symbolic state transitions, temporal queries, MiniCheck-style entailment, LMQL-compatible constraint hooks.
- **Entropy-aware generation:** dynamic sampling + pattern collapse monitoring via `EntropyController`.
- **Observability + cost controls:** Prefect/ControlFlow scheduling, LangSmith tracing, prompt caching, batch orchestration.

## Getting Started
1. **Install deps** (requires Python 3.10+):
   ```bash
   pip install -e .[dev]
   ```
2. **Copy env template** and fill provider keys/URLs:
   ```bash
   cp .env.example .env
   ```
3. **Start services** (dev defaults use Docker):
   ```bash
   docker compose up -d  # Neo4j, Qdrant, Redis, Chroma persistence
   ```
4. **Run orchestration**:
   ```bash
   python -m narrative_system.run --premise "Interstellar political thriller" --target-length 60000
   ```

## Repository Layout
- `src/narrative_system/config.py` - settings & service clients.
- `src/narrative_system/state.py` - `NarrativeState` TypedDict + helper reducers.
- `src/narrative_system/memory/` - entity store, vector + graph backends, retrieval mixers.
- `src/narrative_system/agents/` - planner, expander, writer, validator, reviewer agents built on LangChain.
- `src/narrative_system/orchestration/workflow.py` - LangGraph graph definition + routing.
- `src/narrative_system/validation/` - temporal, semantic, symbolic checkers + MiniCheck pipeline.
- `src/narrative_system/sampling/entropy.py` - entropy monitor + sampling schedule utilities.
- `src/narrative_system/run.py` - CLI entry tying everything together.
- `infrastructure/` - docker compose, Prefect deployment manifests, cost dashboards.

## Production Checklist
- Configure LangSmith + Prefect tokens in `.env`.
- Adjust `config.py` to point to managed Qdrant/Neo4j or cloud services.
- Set up Prefect deployment via `prefect deploy narrative_system/prefect_flow.py`.
- Enable OpenAI batch endpoints for overnight chapter generation (see `batching.py`).

## Tests
Run targeted unit tests plus smoke workflow:
```bash
pytest
python -m narrative_system.run --premise "Test" --target-length 200 --dry-run
```

See `docs/IMPLEMENTATION_NOTES.md` for deeper dives into each subsystem and open TODOs.
