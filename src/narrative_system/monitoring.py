"""Monitoring and telemetry integration helpers."""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.tracers import LangChainTracer

from narrative_system.config import get_settings


def configure_callbacks() -> CallbackManager | None:
    settings = get_settings()
    if not settings.langsmith_api_key:
        return None
    tracer = LangChainTracer(project_name=settings.langsmith_project)
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
    os.environ.setdefault("LANGCHAIN_API_KEY", settings.langsmith_api_key)
    return CallbackManager([tracer])


@contextmanager
def tracing() -> Iterator[None]:
    manager = configure_callbacks()
    try:
        if manager:
            manager.on_chain_start({"name": "narrative-system"}, {})
        yield
    finally:
        if manager:
            manager.on_chain_end({"status": "completed"})
