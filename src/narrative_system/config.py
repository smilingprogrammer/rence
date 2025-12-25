"""Runtime configuration objects and helpers."""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration derived from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM providers
    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")
    openai_base_url: AnyHttpUrl = Field("https://api.openai.com/v1", alias="OPENAI_BASE_URL")
    openai_batch_project: Optional[str] = Field(None, alias="OPENAI_BATCH_PROJECT")

    # Monitoring
    langsmith_api_key: Optional[str] = Field(None, alias="LANGSMITH_API_KEY")
    langsmith_project: Optional[str] = Field("narrative-system", alias="LANGSMITH_PROJECT")

    # Vector + cache services
    qdrant_url: AnyHttpUrl = Field("http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: Optional[str] = Field(None, alias="QDRANT_API_KEY")
    chroma_persist_dir: str = Field(".chroma", alias="CHROMA_PERSIST_DIR")
    redis_url: str = Field("redis://localhost:6379/0", alias="REDIS_URL")

    # Graph database
    neo4j_uri: AnyHttpUrl = Field("bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field("neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field("neo4j_password", alias="NEO4J_PASSWORD")

    # Prefect / orchestration
    prefect_api_url: Optional[AnyHttpUrl] = Field(None, alias="PREFECT_API_URL")
    prefect_api_key: Optional[str] = Field(None, alias="PREFECT_API_KEY")

    # Cost controls / generation knobs
    use_prompt_cache: bool = Field(True, alias="USE_PROMPT_CACHE")
    batch_mode: bool = Field(False, alias="BATCH_MODE")
    max_tokens_per_chapter: int = Field(4500, alias="MAX_TOKENS_PER_CHAPTER")

    # Sampling defaults
    base_temperature: float = 0.6
    max_temperature: float = 0.9
    min_entropy: float = 2.5
    max_entropy: float = 5.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return memoized settings instance."""

    return Settings()  # type: ignore[arg-type]


def reset_settings_cache() -> None:
    """Clear the cached settings (useful for tests)."""

    get_settings.cache_clear()
