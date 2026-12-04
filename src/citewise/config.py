"""Runtime settings, read from environment variables or a local `.env` file.

Every setting has a working local default, so `citewise` runs with no
configuration at all (offline, extractive answers). Add an API key to get
written answers from an LLM.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CITEWISE_", env_file=".env", extra="ignore"
    )

    # Storage
    database_url: str = (
        "postgresql://citewise:citewise_local_only@127.0.0.1:5433/citewise"
    )
    data_dir: Path = Path("data")

    # Embeddings (run locally, no API key)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: Path = Path.home() / ".cache" / "citewise" / "models"

    # Answer generation: auto | anthropic | gemini | extractive
    llm_provider: str = "auto"
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: str = "low"  # short grounded answers; raise if eval shows a gain
    gemini_models: str = "gemini-3.8-flash,gemini-flash-latest,gemini-2.5-flash"

    # Keys use their conventional names, without the CITEWISE_ prefix.
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias="ANTHROPIC_API_KEY"
    )
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias="GEMINI_API_KEY"
    )

    # Uploads
    max_upload_mb: int = 25


@lru_cache
def get_settings() -> Settings:
    return Settings()
