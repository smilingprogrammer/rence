"""Helpers for OpenAI batch jobs + prompt caching strategies."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Iterable, List

from openai import OpenAI

from narrative_system.config import get_settings


class BatchManager:
    def __init__(self) -> None:
        settings = get_settings()
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self.project = settings.openai_batch_project or "narrative"

    def create_batch(self, requests: Iterable[dict], output_dir: Path) -> str:
        payload = "\n".join(json.dumps(request) for request in requests)
        buffer = io.BytesIO(payload.encode("utf-8"))
        upload = self.client.files.create(file=("batch.jsonl", buffer), purpose="batch")
        response = self.client.batches.create(
            input_file_id=upload.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"project": self.project},
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"batch-{response.id}.json").write_text(payload, encoding="utf-8")
        return response.id

    def list_batches(self) -> List[dict]:
        result = self.client.batches.list()
        return [batch.model_dump() for batch in result.data]
